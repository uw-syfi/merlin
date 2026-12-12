"""FP8 checkpoint loading on the host (no device): routed experts re-encoded for Trainium and dequantized as the
in-graph path does, against the checkpoint's own dequantization; the host n-gram table against direct reads.

The weightless tests run anywhere; the rest read the real Qwen3.8-Flash-Next-FP8 checkpoint (skipped without it):
  pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_fp8_checkpoint.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open

from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W
from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable, ngram_ids
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as F8
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.reference.model import load_layer_weights
from merlin.serving.qwen3_8_flash_next.reference.ops import ple as ref_ple
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX

FP8_DIR = Path("/scratch/models/Qwen3.8-Flash-Next-FP8")
needs_ckpt = pytest.mark.skipif(not (FP8_DIR / "config.json").exists(), reason="needs the FP8 checkpoint")
EOS = 248044


def _subnormal_odd(b: torch.Tensor) -> torch.Tensor:
    """e4m3fn bytes whose halving rounds: |w| < 2^-5 (exponent field 0 or 1) with an odd mantissa."""
    return ((b & 0x70) == 0) & ((b & 1) == 1)


def _halving_bound(s: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Per-element bound of the halving's rounding: 2^-9 s (half a step of the halved subnormal grid, in checkpoint
    units), plus the BF16 rounding of the two dequantized values (each <= 2^-8 relative of a value < 2^-5 s)."""
    b = (s.float() * (2.0 ** -9 + 2 * 2.0 ** -13)).repeat_interleave(128, 0).repeat_interleave(128, 1)
    return b.t() if transpose else b


def _check_trn_bytes(w: torch.Tensor):
    """Every stored byte must mean the same in Trainium's IEEE-style e4m3: no exponent field 15."""
    b = w.view(torch.uint8)
    assert not bool(((b & 0x78) == 0x78).any()), "a re-encoded FP8 byte has exponent 15 (inf/nan on Trainium)"


# --------------------------------------------------------------------------------------------- weightless
def test_reencode_dequant_matches_reference_random():
    g = torch.Generator().manual_seed(0)
    raw = torch.randint(0, 256, (256, 384), dtype=torch.uint8, generator=g)
    raw[raw == 0x7F] = 0x7E  # no NaN codes (the checkpoint has none)
    raw[raw == 0xFF] = 0xFE
    s = (torch.rand(2, 3, generator=g) * 1e-3 + 1e-4).to(torch.bfloat16)
    ref = F8.dequant_reference(raw, s)
    w2, s2 = F8.to_trn_e4m3(raw, s)
    _check_trn_bytes(w2)
    got = F8.dequant(w2, s2)
    odd = _subnormal_odd(raw)
    assert torch.equal(got[~odd], ref[~odd])
    assert bool(((got.float() - ref.float()).abs() <= _halving_bound(s))[odd].all())


def test_dequant_layouts():
    """`dequant` broadcasts scales over any layout whose dims are equal or 128-blocked (the device layouts)."""
    w = torch.randint(0, 0x70, (2, 256, 2, 128), dtype=torch.uint8).view(F8.FP8)
    s = torch.rand(2, 2, 2, 1).to(torch.bfloat16).float()
    got = F8.dequant(w, s, torch.float32)
    exp = w.float() * s.repeat_interleave(128, 1).repeat_interleave(128, 3)
    assert torch.equal(got, exp)
    with pytest.raises(ValueError):
        F8.dequant(w, torch.rand(2, 3, 2, 1))


def test_ngram_ids_match_reference_and_device_hash():
    g = np.random.default_rng(1)
    mult = np.array([1, 1_000_003, 2_147_483_659], dtype=np.int64) * 7919 % (1 << 44) + 1
    sizes = g.integers(1_000_000, 20_000_000, 16).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    toks = g.integers(0, 248320, (3, 40)).astype(np.int64)
    toks[0, 5] = toks[1, 0] = toks[2, 39] = toks[2, 17] = EOS
    ctx = np.array([[EOS, EOS], [11, 12], [EOS, 7]], dtype=np.int64)
    got = ngram_ids(toks, ctx, mult, sizes, offsets, EOS)
    for b in range(3):
        ref = ref_ple.ple_ngram_ids(torch.from_numpy(toks[b]), torch.from_numpy(ctx[b]), torch.from_numpy(mult),
                                    torch.from_numpy(sizes), torch.from_numpy(offsets), EOS, 3, 8)
        assert np.array_equal(got[b], ref.numpy())
    dev = ple_ops.ple_ngram_ids_torch(torch.from_numpy(toks).int(), torch.from_numpy(ctx).int(),
                                      ple_ops.mult_limbs(torch.from_numpy(mult)), torch.from_numpy(sizes).int(),
                                      torch.from_numpy(offsets).int(), EOS)
    assert np.array_equal(got, dev.long().numpy())
    # decode rows (T = 1, each with its own context) equal the chunked ids
    rows = np.stack([np.concatenate([ctx[1], toks[1]])[t: t + 2] for t in range(40)])
    one = ngram_ids(toks[1][:, None], rows, mult, sizes, offsets, EOS)
    assert np.array_equal(one[:, 0], got[1])


# --------------------------------------------------------------------------------------------- real checkpoint
@needs_ckpt
def test_checkpoint_format():
    assert W.checkpoint_format(FP8_DIR) == "fp8"


@needs_ckpt
def test_layer_experts_dequant_match_checkpoint():
    """One real layer through the engine's load path (EP rank 3 of 8, its placed experts), dequantized as in-graph,
    against the checkpoint's own dequantization of every expert's bytes."""
    layer, ep, ep_rank = 0, 8, 3
    cfg = TextConfig.from_model_dir(FP8_DIR)
    EL = cfg.num_experts // ep
    rows = W.moe_placement(layer)[ep_rank * EL:(ep_rank + 1) * EL]
    ck = W.Fp8Checkpoint(FP8_DIR)
    ck.expert_rows = rows
    lw = load_layer_weights(ck, cfg, f"{TEXT_PREFIX}layers.{layer}", cfg.is_attention(layer), torch.bfloat16, False)
    loc = W.shard_moe_sliced(lw["moe"], ep_rank, ep, ep)
    H, I = cfg.hidden_size, cfg.moe_intermediate_size
    assert loc["w_gu"].dtype == F8.FP8 and tuple(loc["w_gu"].shape) == (EL, H, 2, I)
    assert loc["w_down"].dtype == F8.FP8 and tuple(loc["w_down"].shape) == (EL, I, H)
    assert tuple(loc["w_gu_s"].shape) == (EL, H // 128, 2, I // 128) and loc["w_gu_s"].dtype == torch.bfloat16
    assert tuple(loc["w_down_s"].shape) == (EL, I // 128, H // 128)
    assert loc["expert_start"] == ep_rank * EL and loc["gate"].dtype == torch.bfloat16
    _check_trn_bytes(loc["w_gu"])
    _check_trn_bytes(loc["w_down"])
    dev = moe_ops.to_device(loc, "cpu")
    assert dev["w_gu"].dtype == F8.FP8 and dev["w_gu_s"].dtype == torch.bfloat16
    gu, dn = moe_ops.expert_weights(dev)
    assert gu.dtype == dn.dtype == torch.bfloat16

    idx = json.loads((FP8_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict = {}

    def raw(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(str(FP8_DIR / f), framework="pt")
        return handles[f].get_tensor(name)

    p = f"{TEXT_PREFIX}layers.{layer}.mlp.experts"
    n_odd = n_all = 0
    for j, e in enumerate(rows):
        for got, proj in ((gu[j, :, 0, :], "gate_proj"), (gu[j, :, 1, :], "up_proj"), (dn[j], "down_proj")):
            wb = raw(f"{p}.{e}.{proj}.weight").view(torch.uint8)
            s = raw(f"{p}.{e}.{proj}.weight_scale_inv")
            ref = F8.dequant_reference(wb, s).t()  # device layouts are input-major
            odd = _subnormal_odd(wb).t()
            assert torch.equal(got[~odd], ref[~odd]), (e, proj)
            if odd.any():
                bound = _halving_bound(s, transpose=True)
                assert bool(((got.float() - ref.float()).abs() <= bound)[odd].all()), (e, proj)
            n_odd += int(odd.sum())
            n_all += odd.numel()
    assert n_odd < 1e-3 * n_all, (n_odd, n_all)  # the halving's only inexact case is rare


def writable_checkpoint_maps(model_dir) -> list[str]:
    """This process's writable mappings of files under model_dir (/proc/self/maps): a tensor kept as a view of a
    safetensors pt handle maps its whole shard private and writable (the contract's checkpoint mapping audit)."""
    root = os.path.realpath(model_dir) + os.sep
    out = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        f = line.split(maxsplit=5)
        if len(f) == 6 and f[5].startswith(root) and "w" in f[1]:
            out.append(f"{os.path.basename(f[5])}:{f[1]}")
    return out


@needs_ckpt
def test_host_ngram_table_maps_no_checkpoint_file_writable():
    """Check j113's audit: HostNgramTable kept its I64 tensors (layer_multipliers, ngram_heads_*) as views of the
    safetensors handle, i.e. rw-p private mappings of model-00005 / model-00037 for the table's whole life."""
    cfg = TextConfig.from_model_dir(FP8_DIR)
    t = HostNgramTable(FP8_DIR, cfg, cfg.ple_layer_ids[0])
    assert t.multipliers.size and t.sizes.size and t.offsets.size
    assert writable_checkpoint_maps(FP8_DIR) == []


@needs_ckpt
def test_host_ngram_table_rows():
    cfg = TextConfig.from_model_dir(FP8_DIR)
    layer = cfg.ple_layer_ids[0]
    t = HostNgramTable(FP8_DIR, cfg, layer)
    assert len(t.shards) == cfg.split_ngram_parts and t.dim == 160
    assert all(s.mode == "r" for s in t.shards)  # shared read-only page-cache mappings, no private copy
    R = t.shard_rows
    ids = np.array([[0, 1, R - 1, R, 5 * R + 17, t.num_rows - 1, 3, 3, 64 * R + 99, 127 * R, 2, 1, 0, R + 1, 9, 8]])
    got = t.rows(ids)
    assert got.dtype == torch.bfloat16 and tuple(got.shape) == (1, 16 * 160)
    idx = json.loads((FP8_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    p = f"{TEXT_PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding"
    with safe_open(str(FP8_DIR / idx[f"{p}.weight_scale"]), framework="pt") as f:
        scale = f.get_tensor(f"{p}.weight_scale").float()
    for h, i in enumerate(ids[0]):
        name = f"{p}.shard_{i // R}.weight"
        with safe_open(str(FP8_DIR / idx[name]), framework="pt") as f:
            row = f.get_slice(name)[int(i % R): int(i % R) + 1]
        ref = (row.float() * scale).to(torch.bfloat16).reshape(-1)
        assert torch.equal(got[0, h * 160:(h + 1) * 160], ref), (h, i)
    with pytest.raises(IndexError):
        t.rows(np.array([[t.num_rows]]))
    # the step embedding: ids of a real chunk, then their rows, [B*T, 2560]
    toks = np.array([[9707, 11, 1879, EOS, 13, 151643 % 248320, 7]])
    ctx = np.array([[EOS, EOS]])
    e = t.embed(toks, ctx)
    assert tuple(e.shape) == (7, 2560)
    assert torch.equal(e, t.rows(t.ids(toks, ctx))[0])
