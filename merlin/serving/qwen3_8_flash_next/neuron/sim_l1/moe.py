"""MoE regions for the Sim L1 profiler (inputs and weights exactly as bench/bench_moe.py builds them).

Kinds (Sim table names) and args (the Sim table's args minus backend; all shapes per rank):

- moe_router(num_tokens, hidden_size, num_experts, top_k, dtype): impls torch, torch_topk_first, torch_bf16,
  nki_topk; the real layer-0 router weight (replicated).
- moe_routed_experts(num_tokens, hidden_size, num_experts, top_k, local_experts, intermediate_size, dtype):
  ep = num_experts / local_experts, tp = 640 / intermediate_size; the real layer-0 expert weights sharded with
  `shard_moe_weights`, real layer-0 routing (the CPU reference router on the real layer-0 MoE input) and the
  critical-path rank (the EP rank with the most local assignments), as bench `routing == "real"`.
- moe_shared_expert(num_tokens, hidden_size, intermediate_size, dtype): split = 640 / intermediate_size; the
  real shared expert sliced like bench `shared_expert` (shard(1, split, rank 0), shared="split").
- moe_block(num_tokens, hidden_size, num_experts, top_k, local_experts, intermediate_size,
  shared_intermediate_size, dtype): router torch_topk_first + routed <impl> + shared torch (bench impl
  "torch_topk_first/<impl>/torch"); the shared expert is split over all ep*tp ranks (bench default), so
  shared_intermediate_size must be 640 / (ep * tp).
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

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

from . import Region, builder

H = M.HIDDEN


def _bench():
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_moe as B  # imports the test helpers (real weights, cached shards)

    return B


def _check(hidden_size, num_experts=M.N_EXPERTS, top_k=M.TOP_K):
    if (hidden_size, num_experts, top_k) != (M.HIDDEN, M.N_EXPERTS, M.TOP_K):
        raise ValueError(f"MoE ops are built for hidden={M.HIDDEN}, experts={M.N_EXPERTS}, top_k={M.TOP_K}")


def _layout(num_experts, local_experts, intermediate_size):
    if num_experts % local_experts or M.INTER % intermediate_size:
        raise ValueError(f"local_experts {local_experts} / intermediate {intermediate_size} do not shard "
                         f"{num_experts} experts x {M.INTER}")
    return num_experts // local_experts, M.INTER // intermediate_size


def _x(T):
    from merlin.serving.qwen3_8_flash_next.neuron.tests.moe_data import layer0_moe_inputs

    return layer0_moe_inputs(T)["x"].to(torch.bfloat16).to(rt.device(0))


def _routed_flops(T, top_k, inter):
    return 2.0 * T * top_k * 3 * H * inter


@builder("moe_router")
def moe_router(impl, num_tokens, hidden_size, num_experts, top_k, dtype="bf16"):
    _check(hidden_size, num_experts, top_k)
    # bench: TM.shard(1, 1, 0)["gate"]; only the (replicated) gate goes to the device here
    gate = M.to_device({"gate": _bench().TM.layer_weights()["gate"].contiguous()}, rt.device(0))["gate"]
    fn = M.IMPLS["moe_router"][impl]
    return Region(fn, (_x(num_tokens), gate), flops=2.0 * num_tokens * H * num_experts)


@builder("moe_routed_experts")
def moe_routed_experts(impl, num_tokens, hidden_size, num_experts, top_k, local_experts, intermediate_size,
                       dtype="bf16"):
    _check(hidden_size, num_experts, top_k)
    ep, tp = _layout(num_experts, local_experts, intermediate_size)
    B = _bench()
    T = num_tokens
    tw_c, tid_c = B.routing_for(T, "real")
    rank, _ = B.critical_rank(tid_c, ep, tp)
    s = B.TM.shard(ep, tp, rank)
    dev = rt.device(0)
    fn = M.IMPLS["routed_experts"][impl]
    kw = {}
    if impl in ("torch_gather", "torch_onehot"):  # static per-expert capacity = exact max expert load (as bench)
        kw["capacity"] = B.TM.exact_capacity(tid_c, ep)

    def region(x, tw, tid, a, b, es):
        return fn(x, tw, tid, a, b, es, **kw)

    return Region(region, (_x(T), tw_c.to(dev), tid_c.to(dev), s["w_gu"], s["w_down"], s["expert_start_t"]),
                  flops=_routed_flops(T, top_k, intermediate_size))


@builder("moe_shared_expert")
def moe_shared_expert(impl, num_tokens, hidden_size, intermediate_size, dtype="bf16"):
    _check(hidden_size)
    if M.SHARED_INTER % intermediate_size:
        raise ValueError(f"shared intermediate {intermediate_size} does not split {M.SHARED_INTER}")
    split = M.SHARED_INTER // intermediate_size
    # bench: TM.shard(1, split, 0) (shared="split"); only the shared-expert slice goes to the device here
    full = M.shard_moe_weights(_bench().TM.layer_weights(), 0, split, 1, "split")
    s = M.to_device({k: full[k] for k in ("sh_gate", "sh_up", "sh_down", "sh_gate_w")}, rt.device(0))
    fn = M.IMPLS["shared_expert"][impl]
    return Region(fn, (_x(num_tokens), s["sh_gate"], s["sh_up"], s["sh_down"], s["sh_gate_w"]),
                  flops=2.0 * num_tokens * 3 * H * intermediate_size)


@builder("moe_block")
def moe_block(impl, num_tokens, hidden_size, num_experts, top_k, local_experts, intermediate_size,
              shared_intermediate_size, dtype="bf16"):
    _check(hidden_size, num_experts, top_k)
    ep, tp = _layout(num_experts, local_experts, intermediate_size)
    if shared_intermediate_size * ep * tp != M.SHARED_INTER:
        raise ValueError(f"moe_block splits the shared expert over all ep*tp = {ep * tp} ranks: "
                         f"shared_intermediate_size must be {M.SHARED_INTER // (ep * tp)}")
    if impl not in M.IMPLS["routed_experts"]:
        raise ValueError(impl)
    B = _bench()
    T = num_tokens
    _, tid_c = B.routing_for(T, "real")
    rank, _ = B.critical_rank(tid_c, ep, tp)
    s = B.TM.shard(ep, tp, rank)
    w = {k: v for k, v in s.items() if k != "expert_start_t"}
    w["expert_start"] = s["expert_start_t"]

    def region(x, w):
        return M.moe_block(x, w, "torch_topk_first", impl, "torch")

    return Region(region, (_x(T), w),
                  flops=2.0 * T * H * num_experts + _routed_flops(T, top_k, intermediate_size)
                  + 2.0 * T * 3 * H * shared_intermediate_size)
