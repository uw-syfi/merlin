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


def _run_dry_cpu(dtype: torch.dtype) -> None:
    """CPU dry-run of S1 bit-exactness using `_nki_cpu_verifier.py` (no Neuron device required)."""
    global nl, _PAGED_KF_MOD
    from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver

    nki_pkg, nisa_m, nl_m = ver._build_mock_nki_modules()
    nl = nl_m
    orig_ap = ver.SimTensor.ap

    def _ap_with_dtype(self, pattern, offset=0, scalar_offset=None, vector_offset=None, indirect_dim=0, dtype=None):
        if dtype is not None and dtype is not self.dtype:
            t_view = ver.SimTensor(self._raw.view(dtype.torch_dtype), dtype, self.buffer, self._loop_depth)
            return orig_ap(t_view, pattern, offset=offset, scalar_offset=scalar_offset,
                           vector_offset=vector_offset, indirect_dim=indirect_dim)
        return orig_ap(self, pattern, offset=offset, scalar_offset=scalar_offset,
                       vector_offset=vector_offset, indirect_dim=indirect_dim)

    def _tensor_scalar_cumulative(dst, src, op0, op1, imm0, reverse0=False, engine=None):
        d, _ = ver._read_val(src)
        o0 = ver._unwrap_scalar_or_vec(imm0, d.shape, require_f32_sbuf=True)
        t = ver._apply_op(op0, o0, d) if reverse0 else ver._apply_op(op0, d, o0)
        assert op1 == "add", op1
        ver._write_val(dst, torch.cumsum(t.to(torch.float32), dim=-1))

    ver.SimTensor.ap = _ap_with_dtype
    nisa_m.tensor_scalar_cumulative = _tensor_scalar_cumulative
    sys.modules["nki"] = nki_pkg
    sys.modules["nki.isa"] = nisa_m
    sys.modules["nki.language"] = nl_m
    if "nkilib.core.utils.kernel_assert" not in sys.modules:
        ka = types.ModuleType("nkilib.core.utils.kernel_assert")
        ka.kernel_assert = lambda c, m="": (_ for _ in ()).throw(AssertionError(m)) if not c else None
        for mod_n in ("nkilib", "nkilib.core", "nkilib.core.utils"):
            sys.modules[mod_n] = types.ModuleType(mod_n)
        sys.modules["nkilib.core.utils.kernel_assert"] = ka

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_scores_contig_nki as KC

    _PAGED_KF_MOD = KF
    SH.configure(2, sink=True)
    for R, L, C in ((16, 4, 16384), (16, 1, 16384)):
        d = make_pools_and_inputs(R, L, C, nblk=512, num_slots=24, max_nlb=512, dtype=dtype, seed=400 + R + C)
        c_p, m_p = ver.run_nki_lnc2(KF.KF_DBG_ENTRIES[L], d["q_idx"], d["comp_pool"], d["lbt"], d["gid_bucket"],
                                    d["pos"], nprog=2)
        c_c, m_c = ver.run_nki_lnc2(KC.KF_CONTIG_DBG_ENTRIES[L], d["q_idx"], d["comp_slot"], d["seq_slots"],
                                    d["gid_bucket"], d["pos"], nprog=2)
        bad_m = int((m_p.view(torch.int32) != m_c.view(torch.int32)).sum())
        bad_v, bad_g = FP.cand_set_bad(c_c, c_p[0], c_p[1])
        assert bad_m == 0 and bad_v is None and bad_g is None, (R, L, C, bad_m, bad_v, bad_g)
        print(f"DRY-CPU S1 PASS: R={R} L={L} C={C} dtype={dtype}: masked_diff=0 cand_set_bad=(None, None)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="1-core silicon A/B bench for F3 contiguous comp_slot K_F")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    ap.add_argument("--nblk", type=int, default=26000, help="Paged comp_pool local blocks per shard (52000 / 2)")
    ap.add_argument("--num-slots", type=int, default=32, help="Decode slots in comp_slot (S_SLOTS)")
    ap.add_argument("--max-ctx", type=int, default=262144, help="Max context allocated in comp_slot (131072 or 262144)")
    ap.add_argument("--shapes", type=str, default="", help="Comma-separated RxLxC list (overrides defaults)")
    ap.add_argument("--quick", action="store_true", help="Only run 64x4x131072 and 16x1x131072")
    ap.add_argument("--skip-s1", action="store_true")
    ap.add_argument("--dry-cpu", action="store_true", help="Verify S1 bit-exactness on CPU verifier")
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    dtype = Q.FP8 if args.dtype == "fp8" else torch.bfloat16
    if args.dry_cpu:
        _run_dry_cpu(dtype)
        return

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    SH.configure(2, sink=True)
    dev = rt.device(0)
    max_nlb = args.max_ctx // SH.TOK_PER_SB
    shapes = (
        parse_shapes(args.shapes) if args.shapes
        else [(64, 4, 131072), (16, 1, 131072)] if args.quick
        else [sh for sh in DEFAULT_SHAPES if sh[2] <= args.max_ctx]
    )
    eff_slots = max(args.num_slots, max((r // l for r, l, _ in shapes), default=1) + 1)
    kerns = _load_device_kernels()

    print(
        f"=== bench_kf_contig (core={os.environ.get('NEURON_RT_VISIBLE_CORES', '0')}, dtype={args.dtype}, "
        f"nblk={args.nblk}, S_SLOTS={eff_slots}, MAX_NLB={max_nlb} [{args.max_ctx // 1024}k]) ===",
        flush=True,
    )

    # ------------------------------------------------------------------ S1: Bit-exact correctness gate
    s1_results = []
    if not args.skip_s1:
        s1_list = [sh for sh in S1_SHAPES if sh[2] <= args.max_ctx]
        if args.quick:
            s1_list = [(64, 4, 16384), (64, 4, 131072), (16, 1, 131072)]
        for R, L, C in s1_list:
            t0 = time.time()
            d = make_pools_and_inputs(R, L, C, nblk=args.nblk, num_slots=eff_slots, max_nlb=max_nlb,
                                      dtype=dtype, seed=1000 + R + L + C)
            q_d = d["q_idx"].to(dev)
            cp_d = d["comp_pool"].to(dev)
            cs_d = d["comp_slot"].to(dev)
            lbt_d = d["lbt"].to(dev)
            sl_d = d["seq_slots"].to(dev)
            gid_d = d["gid_bucket"].to(dev)
            pos_d = d["pos"].to(dev)

            c_p, m_p = [t.cpu() for t in rt.compile(kerns[f"paged_l{L}_v4_dbg"])(q_d, cp_d, lbt_d, gid_d, pos_d)]
            c_c, m_c = [t.cpu() for t in rt.compile(kerns[f"contig_k16_l{L}_dbg"])(q_d, cs_d, sl_d, gid_d, pos_d)]
            c_k4 = rt.compile(kerns[f"contig_k4_l{L}"])(q_d, cs_d, sl_d, gid_d, pos_d).cpu()
            m_s16 = rt.compile(kerns[f"contig_l{L}_scores_k16"])(q_d, cs_d, sl_d, gid_d, pos_d).cpu()
            m_s4 = rt.compile(kerns[f"contig_l{L}_scores_k4"])(q_d, cs_d, sl_d, gid_d, pos_d).cpu()

            bad_m = int((m_p.view(torch.int32) != m_c.view(torch.int32)).sum())
            bad_s16 = int((m_p.view(torch.int32) != m_s16.view(torch.int32)).sum())
            bad_s4 = int((m_p.view(torch.int32) != m_s4.view(torch.int32)).sum())
            bad_v16, bad_g16 = FP.cand_set_bad(c_c, c_p[0], c_p[1])
            bad_v4, bad_g4 = FP.cand_set_bad(c_k4, c_p[0], c_p[1])
            bad_s1 = 0
            if L == 4:
                m_s1 = rt.compile(kerns["contig_l4_scores_k1"])(q_d, cs_d, sl_d, gid_d, pos_d).cpu()
                bad_s1 = int((m_p.view(torch.int32) != m_s1.view(torch.int32)).sum())
            ok = (bad_m == 0 and bad_s16 == 0 and bad_s4 == 0 and bad_s1 == 0
                  and bad_v16 is None and bad_g16 is None and bad_v4 is None and bad_g4 is None)
            row = dict(R=R, L=L, C=C, ok=ok, bad_m=bad_m, bad_s16=bad_s16, bad_s4=bad_s4, bad_s1=bad_s1,
                       bad_v16=bad_v16, bad_g16=bad_g16, bad_v4=bad_v4, bad_g4=bad_g4,
                       wall_s=round(time.time() - t0, 1))
            s1_results.append(row)
            print(f"S1 R={R:3d} L={L} C={C // 1024:3d}k: {'PASS' if ok else 'FAIL'} {json.dumps(row)}", flush=True)
            if not ok:
                raise SystemExit(1)

        # Also verify S1 mirror scatter (`qsa_dec_post_proj_write_kvrc_cs_s2`) + `matmul_wt` parity on silicon
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write as DW
        dw_res = DW.post_proj_self_test(
            dev, num_blocks=512, rows=64, lb=2048, ring=8, kv_shards=2, sink_block=1, shard=1,
            kv_dtype=dtype, comp_dtype=dtype, write_comp=True, hwdge=False,
            test_qkv_gemm=False, test_comp_slot=True, compile_fn=rt.compile,
        )
        s1_results.append(dict(kind="post_proj_write_cs", **dw_res))

    # ------------------------------------------------------------------ Timing: 1-core silicon A/B (100% fast-path!)
    timings = {}
    for R, L, C in shapes:
        key = f"{R}x{L}x{C // 1024}k"
        d = make_fast_path_inputs(R, L, C, nblk=args.nblk, num_slots=eff_slots, max_nlb=max_nlb,
                                  dtype=dtype, seed=2000 + R + L + C)
        q_d = d["q_idx"].to(dev)
        cp_d = d["comp_pool"].to(dev)
        cs_d = d["comp_slot"].to(dev)
        lbt_d = d["lbt"].to(dev)
        sl_d = d["seq_slots"].to(dev)
        gid_d = d["gid_bucket"].to(dev)
        pos_d = d["pos"].to(dev)

        paged_args = (q_d, cp_d, lbt_d, gid_d, pos_d)
        contig_args = (q_d, cs_d, sl_d, gid_d, pos_d)

        # Verify ok == R/R (0 fallback rows) before timing!
        masked_d = rt.compile(kerns[f"contig_l{L}_scores_k16"])(*contig_args)
        _, ok_d = rt.compile(kerns["select_v4_probe"])(masked_d, gid_d)
        ok_n = int((ok_d.cpu() > 0.5).sum().item())
        assert ok_n == R, f"Timing batch {key} fell back on {R - ok_n}/{R} rows!"

        rec = {"fast_path_ok": f"{ok_n}/{R}"}
        rec["paged_kf_v21"] = _measure_us(rt, kerns[f"paged_l{L}"], paged_args, iters=args.iters, warm=args.warm)
        rec["paged_kf"] = _measure_us(rt, kerns[f"paged_l{L}_v4"], paged_args, iters=args.iters, warm=args.warm)
        if f"contig_k16_l{L}_v3" in kerns:
            rec["contig_k16_v3"] = _measure_us(rt, kerns[f"contig_k16_l{L}_v3"], contig_args,
                                               iters=args.iters, warm=args.warm)
        rec["contig_k16"] = _measure_us(rt, kerns[f"contig_k16_l{L}"], contig_args, iters=args.iters, warm=args.warm)
        if f"contig_k4_l{L}" in kerns:
            rec["contig_k4"] = _measure_us(rt, kerns[f"contig_k4_l{L}"], contig_args, iters=args.iters, warm=args.warm)
        rec["paged_scores"] = _measure_us(rt, kerns[f"paged_l{L}_scores"], paged_args, iters=args.iters, warm=args.warm)
        rec["contig_scores_k16"] = _measure_us(rt, kerns[f"contig_l{L}_scores_k16"], contig_args,
                                               iters=args.iters, warm=args.warm)
        if f"contig_l{L}_scores_k4" in kerns:
            rec["contig_scores_k4"] = _measure_us(rt, kerns[f"contig_l{L}_scores_k4"], contig_args,
                                                  iters=args.iters, warm=args.warm)
        if L == 4:
            rec["contig_scores_k1"] = _measure_us(rt, kerns["contig_l4_scores_k1"], contig_args,
                                                  iters=args.iters, warm=args.warm)
        rec["select_only"] = _measure_us(rt, kerns["select_v4"], (masked_d, gid_d),
                                         iters=args.iters, warm=args.warm)

        timings[key] = rec
        p_v21 = rec["paged_kf_v21"]["inblock_us"]
        p_kf = rec["paged_kf"]["inblock_us"]
        c16_kf = rec["contig_k16"]["inblock_us"]
        c3_str = (f"  k16_v3={rec['contig_k16_v3']['inblock_us']:6.1f}us"
                  if "contig_k16_v3" in rec else "")
        p_sc = rec["paged_scores"]["inblock_us"]
        c16_sc = rec["contig_scores_k16"]["inblock_us"]
        sel_us = rec["select_only"]["inblock_us"]
        print(
            f"TIME {key:11s} [ok={ok_n}/{R}] | K_F: paged_v21={p_v21:5.1f}  paged_v4={p_kf:5.1f}  "
            f"contig_v4={c16_kf:5.1f}us ({c16_kf - p_kf:+5.1f}us vs v4, {c16_kf - p_v21:+5.1f}us vs v21)"
            f"{c3_str} | _scores: {p_sc:5.1f}->{c16_sc:5.1f}us ({c16_sc - p_sc:+5.1f}us) | _select_v4={sel_us:5.1f}us",
            flush=True,
        )

    # Mirror-scatter overhead A/B: `post_proj_write_kvrc_s2` vs `post_proj_write_kvrc_cs_s2` + `F.linear` vs `matmul_wt`
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write as DW
    g_w = torch.Generator().manual_seed(4242)
    R_w, H_w, W_w, NBLK_w, LB_w = 64, 2560, 4224, 512, 2048
    x_w = (torch.randn(R_w, H_w, generator=g_w) * 0.5).to(torch.bfloat16).to(dev)
    w_proj = (torch.randn(W_w, H_w, generator=g_w) * 0.02).to(torch.bfloat16).to(dev)
    w_proj_t = w_proj.cpu().t().contiguous().to(w_proj.device)
    t_flin = _measure_us(rt, lambda x_, wp_: torch.nn.functional.linear(x_, wp_), (x_w, w_proj),
                         iters=args.iters, warm=args.warm)
    t_mwt = _measure_us(rt, lambda x_, wt_: torch.matmul(x_, wt_), (x_w, w_proj_t),
                        iters=args.iters, warm=args.warm)
    ao_w = torch.matmul(x_w, w_proj_t)
    rt.wait(ao_w)
    c_w = Q.new_cache(NBLK_w, 1, device=dev, dtype=dtype, ring=8, comp_dtype=dtype)
    c_w["comp_slot"] = torch.zeros(eff_slots, max_nlb, SH.GPB, Q.IDX_DIM, dtype=dtype, device=dev)
    rt_w = Q.make_rope_table(131072 + 64).to(dev)
    lbt_w = torch.randint(2, NBLK_w, (R_w, LB_w), generator=g_w, dtype=torch.int32).to(dev)
    pos_w = torch.tensor([(b * 64 + 32 + 3 + j) for b in range(R_w // 4) for j in range(4)], dtype=torch.int64).to(dev)
    sh_w = torch.tensor([1], dtype=torch.int64).to(dev)
    cs_w = torch.arange(1, R_w // 4 + 1, dtype=torch.int32, device=dev)
    norms_w = {
        "q_norm": torch.zeros(Q.HEAD_DIM, dtype=torch.bfloat16, device=dev),
        "k_norm": torch.zeros(Q.HEAD_DIM, dtype=torch.bfloat16, device=dev),
        "idx_q_ln": torch.zeros(Q.IDX_DIM, dtype=torch.bfloat16, device=dev),
        "idx_k_ln": torch.zeros(Q.IDX_DIM, dtype=torch.bfloat16, device=dev),
    }

    def _run_ppw_base(ao_, rt_, lbt_, pos_, sh_, qn_, kn_, iq_, ik_, kp_, vp_, rp_, cp_):
        return DW.post_proj_write(
            ao_, {"q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_},
            {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_}, rt_, pos_, lbt_, sh_,
            kv_shards=2, sink_block=1, write_comp=True, hwdge=False,
        )

    def _run_ppw_cs(ao_, rt_, lbt_, pos_, sh_, qn_, kn_, iq_, ik_, kp_, vp_, rp_, cp_, cs_, csl_):
        return DW.post_proj_write(
            ao_, {"q_norm": qn_, "k_norm": kn_, "idx_q_ln": iq_, "idx_k_ln": ik_},
            {"k": kp_, "v": vp_, "raw": rp_, "comp": cp_, "comp_slot": cs_}, rt_, pos_, lbt_, sh_,
            kv_shards=2, sink_block=1, write_comp=True, hwdge=False, comp_slots=csl_,
        )

    ppw_base_args = (ao_w, rt_w, lbt_w, pos_w, sh_w, norms_w["q_norm"], norms_w["k_norm"],
                     norms_w["idx_q_ln"], norms_w["idx_k_ln"], c_w["k"], c_w["v"], c_w["raw"], c_w["comp"])
    t_ppw_base = _measure_us(rt, _run_ppw_base, ppw_base_args, iters=args.iters, warm=args.warm)
    t_ppw_cs = _measure_us(rt, _run_ppw_cs, ppw_base_args + (c_w["comp_slot"], cs_w),
                           iters=args.iters, warm=args.warm)
    timings["qkv_gemm_R64"] = dict(flin=t_flin, matmul_wt=t_mwt,
                                   delta_us=round(t_mwt["inblock_us"] - t_flin["inblock_us"], 2))
    timings["post_proj_write_R64"] = dict(base=t_ppw_base, cs=t_ppw_cs,
                                          delta_us=round(t_ppw_cs["inblock_us"] - t_ppw_base["inblock_us"], 2))
    print(
        f"TIME qkv_gemm R64   | flin={t_flin['inblock_us']:5.1f}us  matmul_wt={t_mwt['inblock_us']:5.1f}us "
        f"({t_mwt['inblock_us'] - t_flin['inblock_us']:+5.1f}us)",
        flush=True,
    )
    print(
        f"TIME post_proj R64  | base={t_ppw_base['inblock_us']:5.1f}us  cs_mirror={t_ppw_cs['inblock_us']:5.1f}us "
        f"({t_ppw_cs['inblock_us'] - t_ppw_base['inblock_us']:+5.1f}us)",
        flush=True,
    )

    # Projected decode-step savings (12 main QSA + 1 MTP pass-1 compacted + 2x MTP pass 2..3 = 12x L=4 + 3x L=1)
    summary = dict(s1=s1_results, timings=timings, projected_step_savings_ms={})
    for label, k_l4, k_l1 in (
        ("B16_K3_131k", "64x4x131k", "16x1x131k"),
        ("B16_K3_262k", "64x4x262k", "16x1x262k"),
        ("B24_K3_131k", "96x4x131k", "24x1x131k"),
    ):
        if k_l4 in timings and k_l1 in timings:
            for variant in ("contig_k16", "contig_k4"):
                d_l4 = timings[k_l4]["paged_kf"]["inblock_us"] - timings[k_l4][variant]["inblock_us"]
                d_l1 = timings[k_l1]["paged_kf"]["inblock_us"] - timings[k_l1][variant]["inblock_us"]
                step_ms = (12.0 * d_l4 + 3.0 * d_l1) / 1e3
                summary["projected_step_savings_ms"][f"{label}_{variant}_vs_v4"] = round(step_ms, 3)
                d_l4_v21 = timings[k_l4]["paged_kf_v21"]["inblock_us"] - timings[k_l4][variant]["inblock_us"]
                d_l1_v21 = timings[k_l1]["paged_kf_v21"]["inblock_us"] - timings[k_l1][variant]["inblock_us"]
                step_ms_v21 = (12.0 * d_l4_v21 + 3.0 * d_l1_v21) / 1e3
                summary["projected_step_savings_ms"][f"{label}_{variant}_vs_v21"] = round(step_ms_v21, 3)
                print(
                    f"STEP SAVING {label} ({variant}): vs paged_v4 = 12x {d_l4:+.1f} + 3x {d_l1:+.1f} = {step_ms:+.3f} ms/step"
                    f" | vs paged_v21 = {step_ms_v21:+.3f} ms/step",
                    flush=True,
                )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
