"""Embedding / LM head / greedy-sampling regions for the Sim L1 profiler (inputs as bench/bench_head.py).

Kinds (Sim table names) and args (the Sim table's args minus backend; vocab-parallel shapes are per rank):

- embedding_row_gather(num_tokens, num_heads, head_dim, table_rows, residency, weight_dtype):
  num_heads=1, head_dim=2560, table_rows = 248320/tp -> token embed (`embed_torch`, rank 0's vocab rows of a
  seeded random [248320, 2560] * 0.02 table, as bench `embed`); num_heads=16, head_dim=160 -> the PLE local
  gather (see ple.py). residency must be "device".
- gemm_fp32_output(m, n, k, input_dtype): lm_head logits [m, n] fp32 (`lm_head_torch`, bench `lm_head`), n =
  248320/tp, k = 2560.
- vocab_argmax(num_tokens, vocab_size, dtype): `argmax_local` (torch | nki) on fp32 logits [num_tokens,
  vocab_size] (bench `argmax_local`; nki needs num_tokens <= 256).
- lm_head_argmax(num_tokens, hidden_size, vocab_size, dtype): fused lm_head + local argmax (torch | nki).
- single_gemm(m, n, k, dtype): the MTP fc (bf16 F.linear [m, k] x [n, k]^T -> [m, n] bf16; n 2560, k 5120).
"""

from __future__ import annotations

import os
import tempfile

# NKI cache hygiene for Sim workers (one container per chunk, sharing HOME across containers):
# libtorch_neuronx_lite caches each NKI kernel's compile result in HOME (~/.cache/neuron_libtorch/.../nki/*.json),
# and that record names the kernel binary in NKI's BIR cache, NKI_COMPILE_CACHE_URL, whose default /var/tmp dies
# with the container. A later container then hits the record and neuronx-cc fails with NCC_EVRF059 ("Kernel
# file '/var/tmp/nki-intermediate-cache/...colz' ... does not exist"). Keep the BIR cache in the persistent HOME.
# NKI_ARTIFACTS_DIR must be clean per compilation, so each worker process also gets its own.
if os.environ.get("NKI_ARTIFACTS_DIR") and not os.environ.get("FLASHNEXT_SIM_NKI_ENV"):
    os.environ["FLASHNEXT_SIM_NKI_ENV"] = "1"
    os.environ["NKI_ARTIFACTS_DIR"] = tempfile.mkdtemp(prefix="nki-artifacts-", dir=os.environ.get("TMPDIR"))
    if not os.environ.get("NKI_COMPILE_CACHE_URL") and os.environ.get("HOME"):
        os.environ["NKI_COMPILE_CACHE_URL"] = os.path.join(os.environ["HOME"], ".cache", "nki-intermediate-cache")

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as Hd

from . import Region, builder

V, H = Hd.VOCAB, Hd.HIDDEN


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _rows(n, k, seed=0):
    """Rank 0's slice of the bench's random table: (randn(V, H) * 0.02)[:n] has the same distribution as this."""
    return (torch.randn(n, k, generator=_gen(seed)) * 0.02).to(torch.bfloat16).to(rt.device(0))


def _vocab_start():
    return torch.tensor([0], dtype=torch.int32).to(rt.device(0))


def _tp(vocab_rows):
    if V % vocab_rows:
        raise ValueError(f"vocab rows {vocab_rows} is not 248320 / tp")
    return V // vocab_rows


@builder("embedding_row_gather")
def embedding_row_gather(impl, num_tokens, num_heads, head_dim, table_rows, residency="device",
                         weight_dtype="bf16"):
    if impl != "torch":
        raise ValueError(impl)
    if residency != "device":
        raise ValueError("Neuron tables are device-resident (a host table cannot be read from a region)")
    if (num_heads, head_dim) == (16, 160):
        from .ple import ple_gather

        return ple_gather(impl, num_tokens, table_rows)
    if (num_heads, head_dim) != (1, H):
        raise ValueError("embedding_row_gather is built for the token embed (1 x 2560) or PLE (16 x 160)")
    _tp(table_rows)
    ids = torch.randint(0, V, (num_tokens,), generator=_gen(1)).int().to(rt.device(0))
    return Region(Hd.embed_torch, (ids, _rows(table_rows, H), _vocab_start()), bytes=2.0 * 2 * num_tokens * H)


@builder("gemm_fp32_output")
def gemm_fp32_output(impl, m, n, k, input_dtype="bf16"):
    if impl != "torch":
        raise ValueError(impl)
    x = torch.randn(m, k, generator=_gen(1)).to(torch.bfloat16).to(rt.device(0))
    return Region(Hd.lm_head_torch, (x, _rows(n, k)), flops=2.0 * m * n * k,
                  bytes=2.0 * (m * k + n * k) + 4.0 * m * n)


@builder("vocab_argmax")
def vocab_argmax(impl, num_tokens, vocab_size, dtype="bf16"):
    if impl == "nki" and num_tokens > 256:
        raise ValueError("nkilib cascaded_max takes at most 128 * LNC = 256 rows")
    lg = torch.randn(num_tokens, vocab_size, generator=_gen(1)).to(rt.device(0))
    return Region(Hd.IMPLS["argmax_local"][impl], (lg, _vocab_start()), bytes=4.0 * num_tokens * vocab_size)


@builder("lm_head_argmax")
def lm_head_argmax(impl, num_tokens, hidden_size, vocab_size, dtype="bf16"):
    if impl == "nki" and num_tokens > 256:
        raise ValueError("nkilib cascaded_max takes at most 128 * LNC = 256 rows")
    x = torch.randn(num_tokens, hidden_size, generator=_gen(1)).to(torch.bfloat16).to(rt.device(0))
    return Region(Hd.IMPLS["lm_head_argmax"][impl], (x, _rows(vocab_size, hidden_size), _vocab_start()),
                  flops=2.0 * num_tokens * vocab_size * hidden_size)


def _linear(x, w):
    return F.linear(x, w)


@builder("single_gemm")
def single_gemm(impl, m, n, k, dtype="bf16"):
    if impl != "torch":
        raise ValueError(impl)
    x = torch.randn(m, k, generator=_gen(1)).to(torch.bfloat16).to(rt.device(0))
    w = (torch.randn(n, k, generator=_gen(0)) * 0.02).to(torch.bfloat16).to(rt.device(0))
    return Region(_linear, (x, w), flops=2.0 * m * n * k, bytes=2.0 * (m * k + n * k + m * n))
