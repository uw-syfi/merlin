"""1-core silicon A/B microbenchmark for F3 (decode slot-contiguous `comp_slot` K_F vs paged `K_F` V2.1).

Measures exact `device_us` on 1 Trainium2 LNC2 logical core via `runtime.device_bench` (both single-call `k1` and
in-block 4-chained `(k4 - k1) / 3`), comparing:
  - Paged `K_F` V2.1 (`qsa_dec_front_l{4,1}`: 128/256 SWDGE gathers from `[26000, 8, 128]` FP8 `comp_pool`),
  - Contiguous `K_F` `k16` (`qsa_dec_front_contig_l{4,1}`: 1x 2 MiB HW-DGE burst/seq at 131k, 2x at 262k),
  - Contiguous `K_F` `k4` (`qsa_dec_front_contig_k4_l{4,1}`: 4x 512 KiB fast-start HW-DGE bursts/seq at 131k),
  - Scores-only ablations (`paged_scores` vs `contig_scores_k16` vs `contig_scores_k4` vs `contig_scores_k1`),
  - Select-only (`qsa_dec_front_sel`) to confirm `scores + select ~= full K_F`.

Runs S1 bit-exact verification (0 bit mismatches on `masked [R, NL]` and exact `cand [2, R, 512]` sets across all
`seq_inputs` edge classes + duplicate/non-monotonic slot ids + dirty unwritten tail blocks) BEFORE any timing.

Usage (1 core, ~60s):
    NEURON_RT_VISIBLE_CORES=0 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_kf_contig
    NEURON_RT_VISIBLE_CORES=0 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_kf_contig --quick
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_kf_contig --dry-cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import torch

try:
    import nki.language as nl
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as _PAGED_KF_MOD
except ImportError:
    nl = None
    _PAGED_KF_MOD = None

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH


# Top-level B03-safe scores-only wrappers for paged `_scores` (zero edits to qsa_decode_front_pd_nki.py)
def _paged_l4_scores(q_idx, comp, lbt, gid, pos):
    R, NLB = lbt.shape
    nprog, pid = _PAGED_KF_MOD._prog()
    Rp = R // nprog
    masked = nl.ndarray((R, NLB * _PAGED_KF_MOD.GPB), dtype=nl.float32, buffer=nl.shared_hbm)
    _PAGED_KF_MOD._scores(q_idx, comp, lbt, gid, pos, 4, masked, pid * Rp, None, pid * Rp, Rp)
    return masked


def _paged_l1_scores(q_idx, comp, lbt, gid, pos):
    R, NLB = lbt.shape
    nprog, pid = _PAGED_KF_MOD._prog()
    Rp = R // nprog
    masked = nl.ndarray((R, NLB * _PAGED_KF_MOD.GPB), dtype=nl.float32, buffer=nl.shared_hbm)
    _PAGED_KF_MOD._scores(q_idx, comp, lbt, gid, pos, 1, masked, pid * Rp, None, pid * Rp, Rp)
    return masked


def _paged_l3_scores(q_idx, comp, lbt, gid, pos):
    R, NLB = lbt.shape
    nprog, pid = _PAGED_KF_MOD._prog()
    Rp = R // nprog
    masked = nl.ndarray((R, NLB * _PAGED_KF_MOD.GPB), dtype=nl.float32, buffer=nl.shared_hbm)
    _PAGED_KF_MOD._scores(q_idx, comp, lbt, gid, pos, 3, masked, pid * Rp, None, pid * Rp, Rp)
    return masked


DEFAULT_SHAPES = (
    (64, 4, 131072),   # B16 K=3 verify & MTP pass 1 (13x/step)
    (16, 1, 131072),   # B16 K=3 MTP pass 2 & 3 (2x/step)
    (64, 4, 262144),   # B16 K=3 at 262k
    (16, 1, 262144),   # B16 MTP pass 2..3 at 262k
    (96, 4, 131072),   # B24 K=3 verify & MTP pass 1
    (24, 1, 131072),   # B24 K=3 MTP pass 2..3
)

S1_SHAPES = (
    (64, 4, 16384),
    (64, 4, 131072),
    (16, 1, 131072),
    (64, 4, 262144),
    (16, 1, 262144),
)


def parse_shapes(spec: str) -> list[tuple[int, int, int]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        r_s, l_s, c_s = part.lower().split("x")
        out.append((int(r_s), int(l_s), int(c_s)))
    return out


def make_pools_and_inputs(
    R: int, L: int, C: int, *, nblk: int, num_slots: int, max_nlb: int, dtype: torch.dtype, seed: int,
    shard: int = 1, cls=None,
):
    """Build matched paged (`comp_pool`, `lbt`) and contiguous (`comp_slot`, `seq_slots`) inputs for S1 & timing.

    - `comp_pool [nblk, 8, 128]` has random finite values (clamped <= 240 for FP8) and an all-zero block 5.
    - `comp_slot [num_slots, max_nlb, 8, 128]` is pre-seeded with dirty non-zero values everywhere (except slot 0),
      then populated strictly on `[slot_s, 0:NLB]` from `comp_pool[lbt[s*L]]` — testing dirty unwritten tail blocks
      `[NLB:max_nlb]` and non-monotonic / duplicate slot ids (all `pad` sequences share slot 0!).
    """
    nseq = R // L
    NLB = C // SH.TOK_PER_SB
    assert NLB <= max_nlb, (NLB, max_nlb)
    assert nseq + 1 <= num_slots, (nseq, num_slots)

    g = torch.Generator().manual_seed(seed)
    raw_pool = (torch.randn(nblk, SH.GPB, Q.IDX_DIM, generator=g) * 0.5).to(torch.bfloat16)
    raw_pool[5].zero_()
    raw_pool[0].zero_()
    comp_pool = Q.to_pool_dtype(raw_pool, dtype)

    q_idx, lbt, pos = FP.seq_inputs(R, L, C, nblk, seed=seed + 17, cls=cls)
    gid_full = SH.gid_table(max_nlb * SH.GPB, shard)
    gid_bucket = gid_full[:NLB * SH.GPB].contiguous()

    # Non-monotonic slot permutation for live sequences; `pad` sequences share slot 0 (with SINK block 1)
    perm = (torch.randperm(num_slots - 1, generator=g) + 1).to(torch.int32)
    seq_slots = torch.empty(nseq, dtype=torch.int32)
    for s in range(nseq):
        is_pad = bool((lbt[s * L] == 1).all() and pos[s * L] == 0)
        seq_slots[s] = 0 if is_pad else int(perm[s])

    # Pre-seed comp_slot with dirty finite values everywhere to verify unwritten tail isolation
    dirty = (torch.rand(num_slots, max_nlb, SH.GPB, Q.IDX_DIM, generator=g) * 1.5 - 0.75).to(torch.bfloat16)
    comp_slot = Q.to_pool_dtype(dirty, dtype)
    comp_slot[0, :NLB].copy_(comp_pool[1].unsqueeze(0).expand(NLB, -1, -1))
    for s in range(nseq):
        sl = int(seq_slots[s])
        if sl != 0:
            comp_slot[sl, :NLB].copy_(comp_pool[lbt[s * L].long()])

    return dict(
        q_idx=q_idx.contiguous(),
        comp_pool=comp_pool.contiguous(),
        comp_slot=comp_slot.contiguous(),
        lbt=lbt.to(torch.int32).contiguous(),
        seq_slots=seq_slots.contiguous(),
        gid_bucket=gid_bucket,
        pos=pos.to(torch.int32).contiguous(),
    )


def make_fast_path_inputs(
    R: int, L: int, C: int, *, nblk: int, num_slots: int, max_nlb: int, dtype: torch.dtype, seed: int,
    shard: int = 1,
):
    """Build a clean 100%-fast-path (`ok == R/R`, zero `_exact_select` fallback!) timing batch:
    every sequence uses distinct random blocks from `[6, nblk)` (no block-5 zeros, no repeated-block ties)
    and realistic near-end positions (`C - 4096 .. C - L - 1`) with non-zero random `q_idx`."""
    nseq = R // L
    NLB = C // SH.TOK_PER_SB
    assert NLB <= max_nlb and nseq + 1 <= num_slots and nblk - 6 >= NLB, (NLB, max_nlb, nseq, num_slots, nblk)
    g = torch.Generator().manual_seed(seed)
    raw_pool = (torch.randn(nblk, SH.GPB, Q.IDX_DIM, generator=g) * 0.5).to(torch.bfloat16)
    raw_pool[0].zero_()
    raw_pool[5].zero_()
    comp_pool = Q.to_pool_dtype(raw_pool, dtype)

    q_idx = (torch.randn(R, Q.IDX_HEADS, Q.IDX_DIM, generator=g) * 0.5).to(torch.bfloat16)
    lbt = torch.empty(R, NLB, dtype=torch.int32)
    pos = torch.empty(R, dtype=torch.int32)
    perm = (torch.randperm(num_slots - 1, generator=g) + 1).to(torch.int32)
    seq_slots = perm[:nseq].contiguous()
    dirty = (torch.rand(num_slots, max_nlb, SH.GPB, Q.IDX_DIM, generator=g) * 1.5 - 0.75).to(torch.bfloat16)
    comp_slot = Q.to_pool_dtype(dirty, dtype)
    for s in range(nseq):
        row = (torch.randperm(nblk - 6, generator=g)[:NLB] + 6).to(torch.int32)
        p0 = C - L - 4 - int(torch.randint(0, 2048, (1,), generator=g))
        for j in range(L):
            lbt[s * L + j] = row
            pos[s * L + j] = p0 + j
        comp_slot[int(seq_slots[s]), :NLB].copy_(comp_pool[row.long()])
    gid_bucket = SH.gid_table(max_nlb * SH.GPB, shard)[:NLB * SH.GPB].contiguous()
    return dict(
        q_idx=q_idx.contiguous(),
        comp_pool=comp_pool.contiguous(),
        comp_slot=comp_slot.contiguous(),
        lbt=lbt.contiguous(),
        seq_slots=seq_slots,
        gid_bucket=gid_bucket,
        pos=pos.contiguous(),
    )


def _zero_of(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1)[:1].float().abs() > 3.0e38


def _chain4(fn, dep_arg: int = 0):
    """4 chained back-to-back calls inside one compiled region (k4 in-block timing)."""
    def wrapped(*args):
        cur = list(args)
        outs = []
        for _ in range(4):
            o = fn(*cur)
            o_t = o if isinstance(o, tuple) else (o,)
            outs.extend(o_t)
            a = cur[dep_arg]
            cur[dep_arg] = a + _zero_of(o_t[0]).to(a.dtype)
        return tuple(outs)
    return wrapped


def _measure_us(rt, fn, args, *, iters: int, warm: int) -> dict:
    """Measure both single-call k1 and in-block `(k4 - k1) / 3` median device time in microseconds."""
    c1 = rt.compile(fn)
    r1 = rt.device_bench(c1, *args, iters=iters, warm=warm)
    shutil.rmtree(r1["prof_dir"], ignore_errors=True)
    k1_us = r1["total_median_ms"] * 1e3

    c4 = rt.compile(_chain4(fn, dep_arg=0))
    r4 = rt.device_bench(c4, *args, iters=iters, warm=warm)
    shutil.rmtree(r4["prof_dir"], ignore_errors=True)
    k4_us = r4["total_median_ms"] * 1e3
    inblock_us = (k4_us - k1_us) / 3.0
    return dict(
        inblock_us=round(inblock_us, 2),
        k1_us=round(k1_us, 2),
        k4_us=round(k4_us, 2),
        p90_k1_us=round(r1["p90_ms"] * 1e3, 2),
    )


def _load_device_kernels():
    global _PAGED_KF_MOD
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_scores_contig_nki as KC

    _PAGED_KF_MOD = KF
    entries = {
        "paged_l4": KF.qsa_dec_front_l4,
        "paged_l4_dbg": KF.qsa_dec_front_l4_dbg,
        "paged_l4_v4": KF.qsa_dec_front_l4_v4_nosb_576,
        "paged_l4_v4_dbg": KF.qsa_dec_front_l4_v4_nosb_576_dbg,
        "paged_l3": KF.qsa_dec_front_l3,
        "paged_l3_dbg": KF.qsa_dec_front_l3_dbg,
        "paged_l3_v4": KF.qsa_dec_front_l3_v4_nosb_576,
        "paged_l3_v4_dbg": KF.qsa_dec_front_l3_v4_nosb_576_dbg,
        "paged_l1": KF.qsa_dec_front_l1,
        "paged_l1_dbg": KF.qsa_dec_front_l1_dbg,
        "paged_l1_v4": KF.qsa_dec_front_l1_v4_nosb_576,
        "paged_l1_v4_dbg": KF.qsa_dec_front_l1_v4_nosb_576_dbg,
        "paged_l4_scores": _paged_l4_scores,
        "paged_l3_scores": _paged_l3_scores,
        "paged_l1_scores": _paged_l1_scores,
        "select_only": KF.qsa_dec_front_sel,
        "select_v4": KF.qsa_dec_front_sel_v4_nosb_576,
        "select_v4_probe": KF.qsa_dec_front_sel_v4_nosb_576_probe,
        "contig_k16_l4": KC.qsa_dec_front_contig_l4,
        "contig_k16_l4_dbg": KC.qsa_dec_front_contig_l4_dbg,
        "contig_k16_l4_v3": KC.qsa_dec_front_contig_l4_v3,
        "contig_k16_l3": KC.qsa_dec_front_contig_l3,
        "contig_k16_l3_dbg": KC.qsa_dec_front_contig_l3_dbg,
        "contig_k16_l1": KC.qsa_dec_front_contig_l1,
        "contig_k16_l1_dbg": KC.qsa_dec_front_contig_l1_dbg,
        "contig_k16_l1_v3": KC.qsa_dec_front_contig_l1_v3,
        "contig_k4_l4": KC.qsa_dec_front_contig_k4_l4,
        "contig_k4_l1": KC.qsa_dec_front_contig_k4_l1,
        "contig_l4_scores_k16": KC.qsa_dec_front_contig_l4_scores_k16,
        "contig_l4_scores_k4": KC.qsa_dec_front_contig_l4_scores_k4,
        "contig_l4_scores_k1": KC.qsa_dec_front_contig_l4_scores_k1,
        "contig_l3_scores_k16": KC.qsa_dec_front_contig_l3_scores_k16,
        "contig_l1_scores_k16": KC.qsa_dec_front_contig_l1_scores_k16,
        "contig_l1_scores_k4": KC.qsa_dec_front_contig_l1_scores_k4,
    }
    return {k: wrap_nki(nki.jit(fn))[2] for k, fn in entries.items()}




