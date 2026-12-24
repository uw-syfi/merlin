"""CPU tests of plan 54's expert-split FP8 prefill experts (ops/moe_esplit_nki.py, ops/moe_esplit.py).

- The tables (host), by a replay of the kernel's loops over both programs: every (token, local expert) assignment
  is computed exactly once, with the expert its slot holds, and written once as its kind (S: its out row in the
  chunk-tail layout of world 1 or 16; M: its token-major stage row from the token table); pad entries (x row 0,
  affinity 0) write only into the program's own junk rows / junk stage block; every multi-expert token's phase-2
  entry reads exactly its stage rows; the zero tiles cover the rows with no local expert; every index is in bounds
  (no DMA relies on oob skip); a hot expert is split. The loops' trip counts come from the count row only.
- BIRSim (neuronx-cc's simulator of the compiled NEFF, both LNC2 programs with their cross-core barriers): the
  kernel completes and matches the emulation on routings whose per-program schedules differ (j207's failure:
  NCC_ISIM264 when the programs' loops run different trip counts); a two-loop probe with unequal per-program trip
  counts fails there (the positive control).
- The NKI simulator: es_dr / es_dr_sa / es_when against the x8pc emulation and es_p16 against the p16 emulation
  (uniform / skewed / hot-expert / engine-padded routings, 10 local experts per token, no local expert, sparse, an
  odd trip count); the ablations trace and run.
- Lowering (neuronx-cc, trn2 LNC2, a fresh temp dir) at the J1 shape (T = 8192, E_L = 32): every variant compiles,
  with the expected MATMUL counts (es_pe's equal es_dr's: the same engine work); the ablations keep their DMAs
  (rule D1); no DMA in any variant is lowered with oob_is_err=false.
None of this shows the kernels are right on the device: bench_moe_esplit's startup self-tests do.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_moe_esplit.py
"""

from __future__ import annotations

import os
import re
import tempfile

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as F8
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts

NPROG = 2
EL_T, ES_T = 8, 16
PMAX = 128


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _np_args(args):
    np = pytest.importorskip("numpy")
    ml_dtypes = pytest.importorskip("ml_dtypes")

    def to_np(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == F8.FP8:
            return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.contiguous().numpy()

    return np, [to_np(a) for a in args]


def _trn_fp8(np, a):
    """The FP8 weights as Trainium's e4m3 (the standalone flow rejects an e4m3fn input viewed as e4m3 in-kernel,
    NCC_EOCP001; the torch path on the device does not)."""
    import ml_dtypes

    return [v.view(np.uint8).view(ml_dtypes.float8_e4m3) if v.dtype == ml_dtypes.float8_e4m3fn else v for v in a]


def _sim(fn, args):
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    nki = pytest.importorskip("nki")
    np, a = _np_args(args)
    o = nki.simulate(nki.jit(fn))[NPROG](*a)
    return tuple(torch.from_numpy(np.asarray(v, dtype=np.float32)) for v in o)


def _case(T, case, seed, EL=EL_T):
    x = torch.randn(T, M.HIDDEN, generator=torch.Generator().manual_seed(seed)).bfloat16()
    tw, tid = E.self_test_routing(T, EL, ES_T, case, seed=seed)
    return x, tw, tid


def _pc(seed):
    w = _fp8_experts(EL_T, M.HIDDEN, M.INTER, seed=seed)
    return w, FD.pc_weights(w)


# ---------------------------------------------------------------------------------------------------- tables
def _replay(tabs, st, aff, world=1):
    """Replay the kernel's loop for both programs on the host (the DMAs and what they carry, not the numbers) ->
    {(token, expert): (kind, stage row or None, program)}, the out rows each program writes, the phase-2 rows."""
    T, EL = aff.shape
    m = aff != 0
    nloc = m.sum(1)
    multi = nloc >= 2
    mn = torch.where(multi, nloc, torch.zeros_like(nloc))
    moff = torch.cumsum(mn, 0) - mn
    cpos = torch.cumsum(m.long(), 1) - m.long()
    cnt = tabs["cnt"]
    KX = E.k_max(EL)
    assert tuple(cnt.shape) == (1, 3 + KX)
    NMB = tabs["sdim"].shape[1]
    ZR = (NPROG + NMB) * PMAX
    TT = T * (EL + 1)
    jr = E.junk_rows(T, world)
    orow = E.out_rows(torch.arange(T), T, world)
    tt = tabs["tt"]
    assert tuple(tt.shape) == (TT + NPROG * PMAX + 1, 2) and tt.dtype == torch.int32
    assert int(cnt[0, 2]) == int(mn.sum())
    for r in range(NPROG * PMAX):
        assert tt[TT + r].tolist() == [0, r]
    assert tt[TT + NPROG * PMAX].tolist() == [ZR, 0]
    seen, out_w = {}, {}

    def write_out(r, p, what):
        jp = set(jr[p].tolist())
        if r in jp:
            return
        assert r not in set(jr.flatten().tolist()), "a write into another program's junk rows"
        assert r in orow_inv, r
        out_w.setdefault(orow_inv[r], set()).add((p, what))

    orow_inv = {int(v): t for t, v in enumerate(orow.tolist())}
    hdr, idx = tabs["hdr"], tabs["idx"]
    U = hdr.shape[0] // NPROG
    assert tuple(hdr.shape) == (NPROG * U, E.HD) and tuple(idx.shape) == (NPROG * U, PMAX, E.IDXC)
    n_pos = 2 * (int(cnt[0, 0]) + 1)  # the loop's trips + the last trip after it
    assert n_pos <= U
    for u in range(U):
        for p in range(NPROG):
            r = p * U + u
            e = int(hdr[r, 0])
            assert 0 <= e < EL
            for j, kind in enumerate(("S", "M")):
                xs, ts = idx[r, :, j], idx[r, :, 3 + j]
                real = ts < TT
                k = int(real.sum())
                assert bool(real[:k].all()), "pads after the block's rows"
                assert bool((xs[k:] == 0).all()) and bool((ts[k:] == TT + p * PMAX + torch.arange(k, PMAX)).all())
                if kind == "S":
                    assert bool((idx[r, k:, 2] == jr[p][k:]).all())
                if u >= n_pos:
                    assert k == 0 and e == 0, "a unit past the loop's positions"
                    continue
                for q in range(PMAX):
                    if q >= k:
                        if kind == "S":
                            write_out(int(idx[r, q, 2]), p, "junk")
                        else:
                            assert int(tt[int(ts[q]), 1]) == p * PMAX + q, "a junk stage write outside the junk block"
                        continue
                    t = int(xs[q])
                    assert int(ts[q]) == t * (EL + 1) + e
                    a_ = tt[int(ts[q]), 0:1].view(torch.float32)
                    assert float(a_) == float(aff[t, e]) != 0
                    assert (t, e) not in seen, "an assignment computed twice"
                    assert (int(nloc[t]) == 1) == (kind == "S"), "a row of the wrong kind"
                    if kind == "S":
                        assert int(idx[r, q, 2]) == int(orow[t])
                        write_out(int(idx[r, q, 2]), p, ("S", t, e))
                        seen[(t, e)] = ("S", None, p)
                    else:
                        sl = int(tt[int(ts[q]), 1])
                        assert sl == NPROG * PMAX + int(moff[t]) + int(cpos[t, e]) and sl + KX <= ZR
                        seen[(t, e)] = ("M", sl, p)
    # zero tiles: one per position, then cnt[0, 1] more, per program
    zt = tabs["zt"]
    NZR = zt.shape[0] // NPROG
    nz = n_pos + int(cnt[0, 1])
    assert nz <= NZR
    zero = set((nloc == 0).nonzero().flatten().tolist())
    zw = set()
    for p in range(NPROG):
        for i in range(NZR):
            for q, r in enumerate(zt[p * NZR + i].tolist()):
                if i >= nz:
                    assert r == int(jr[p][q]), "a zero tile past the loop's"
                    continue
                if r in orow_inv:
                    assert orow_inv[r] in zero
                    zw.add(orow_inv[r])
                write_out(r, p, "zero")
    assert zw == zero
    # phase 2: per class, cnt tiles in each program's static region
    mt = tabs["mt"]
    sz = E.table_rows(T, EL)
    NG, NMTG = sz["NG"], sz["NMTG"]
    assert tuple(mt.shape) == (NPROG * NG * NMTG, PMAX, 2)
    got = {}
    lo = 1
    for g, kg in enumerate(E.k_groups(KX)):
        for p in range(NPROG):
            for c in range(NMTG):
                row = (p * NG + g) * NMTG + c
                for q in range(PMAX):
                    o, ti = int(mt[row, q, 0]), int(mt[row, q, 1])
                    if c >= int(cnt[0, 3 + g]) or ti == TT + NPROG * PMAX:
                        assert o == int(jr[p][q]) and ti == TT + NPROG * PMAX
                        if c < int(cnt[0, 3 + g]):
                            write_out(o, p, "p2")
                        continue
                    t, rem = divmod(ti, EL + 1)
                    assert rem == EL and o == int(orow[t])
                    s0, n = tt[ti].tolist()
                    assert lo < n <= kg and n == int(nloc[t])
                    assert s0 == NPROG * PMAX + int(moff[t])
                    assert t not in got
                    got[t] = (p, list(range(s0, s0 + n)))
                    write_out(o, p, "p2")
        lo = kg
    return seen, out_w, got


@pytest.mark.parametrize("T,case,world", [(512, "uniform", 1), (1024, "skew", 1), (1024, "hot", 1), (512, "all", 1),
                                          (512, "padded", 1), (256, "none", 1), (256, "sparse3", 1),
                                          (2048, "uniform", 16), (8192, "uniform", 1), (8192, "skew", 16),
                                          (2048, "hot", 16), (512, "all", 16), (1024, "padded", 16)])
def test_tables(T, case, world):
    EL = 32
    x, tw, tid = _case(T, case, 7, EL=EL)
    aff = E.local_affinities(tw, tid, ES_T, EL)
    tabs, st = E.esplit_tables(aff, world=world)
    seen, out_w, got = _replay(tabs, st, aff, world)
    m = aff != 0
    nloc = m.sum(1)
    assert set(seen) == {(int(t), int(e)) for t, e in m.nonzero().tolist()}
    slots = [s for kind, s, _ in seen.values() if kind == "M"]
    assert len(set(slots)) == len(slots)
    want_m = {t: sorted(s for (tt, e), (kind, s, _) in seen.items() if tt == t and kind == "M")
              for t in (nloc >= 2).nonzero().flatten().tolist()}
    assert {t: sl for t, (_, sl) in got.items()} == want_m
    # every out row is written by exactly one program, as exactly one thing: its S write, its phase-2 sum or zeros
    for t in range(T):
        w = out_w.get(t, set())
        assert len({p for p, _ in w}) == 1, (t, w)
        kinds = {what if isinstance(what, str) else what[0] for _, what in w}
        n = int(nloc[t])
        assert kinds == ({"zero"} if n == 0 else {"S"} if n == 1 else {"p2"}), (t, kinds)
    # balance: both programs run the same positions, null units only to round the last trip up
    U = sum(st["units"])
    assert st["positions"] == max(2, 2 * -(-U // (2 * NPROG))) == 2 * (int(tabs["cnt"][0, 0]) + 1)
    assert sum(st["null_units"]) == NPROG * st["positions"] - U
    assert abs(st["units"][0] - st["units"][1]) <= 1
    if case == "hot":
        assert st["split_experts"] >= 1


def test_out_layout():
    """The chunk-tail layout: a reduce-scatter of out [T + 256, H] over W ranks hands rank c its C = T / W token rows
    first, then J = 256 / W junk rows; W = 1 keeps out[:T] in token order."""
    T = 8192
    for W in (1, 2, 16):
        C, J = E.out_layout(T, W)
        rows = E.out_rows(torch.arange(T), T, W)
        assert len(set(rows.tolist())) == T and int(rows.max()) < T + 256
        jr = set(E.junk_rows(T, W).flatten().tolist())
        assert len(jr) == 256 and not jr & set(rows.tolist())
        for c in (0, W - 1):
            blk = torch.arange(c * (C + J), (c + 1) * (C + J))
            assert rows[c * C:(c + 1) * C].tolist() == blk[:C].tolist() and set(blk[C:].tolist()) <= jr
    with pytest.raises(ValueError):
        E.out_layout(8192, 3)
    order = E.row_order(T)
    assert sorted(order.tolist()) == list(range(T))


def test_tables_bytes_j1_shape():
    """At T = 8192 uniform, E_L = 32: about T * 10 / 512 rows per expert, one or two units each; the derived bytes
    per program (`stats_bytes`) as the hand count."""
    EL, T = 32, 8192
    x, tw, tid = _case(T, "uniform", 5, EL=EL)
    tabs, st = E.esplit_tables(E.local_affinities(tw, tid, ES_T, EL))
    b = E.stats_bytes(st, M.HIDDEN, M.INTER)
    n = st["positions"]
    assert b[0]["weights"] == n * 3 * M.HIDDEN * M.INTER and b[0]["x_rows"] == n * 2 * PMAX * 2 * M.HIDDEN
    assert 16 <= n <= 28, st


# ---------------------------------------------------------------------------------------------------- simulator
def _run_sim(variant, T, case, seed, world=1):
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K

    w, pc = _pc(seed)
    x, tw, tid = _case(T, case, seed)
    x[min(5, T - 1)] = 0  # a zero row (A = 0): exactly 0 out if it is routed
    tabs, st = E.esplit_tables(E.local_affinities(tw, tid, ES_T, EL_T), world=world)
    out = _sim(K.ESPLIT_VARIANTS[variant], (x, *E.pc_forms(pc), *E.table_args(variant, tabs)))
    return out, x, tw, tid, w, pc, st


@pytest.mark.parametrize("variant,T,case,world", [("es_dr", 256, "uniform", 1), ("es_dr", 512, "skew", 1),
                                                  ("es_dr", 512, "hot", 1), ("es_dr", 256, "all", 1),
                                                  ("es_dr", 512, "padded", 16), ("es_dr", 256, "none", 1),
                                                  ("es_dr", 256, "sparse3", 1), ("es_dr_sa", 256, "uniform", 1),
                                                  ("es_when", 512, "skew", 1), ("es_p16", 256, "uniform", 1),
                                                  ("es_p16", 512, "hot", 16)])
def test_esplit_simulator(variant, T, case, world):
    out, x, tw, tid, w, pc, st = _run_sim(variant, T, case, T + 54, world)
    assert out[0].shape == (T + NPROG * PMAX, M.HIDDEN)
    got = E.routed_rows(out[0], T, world)
    ref = E.routed_pc_reference(x, tw, tid, pc, ES_T, E.MODE[variant])
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    if bool(dead.all()):
        return
    assert _rel(got, ref.bfloat16()) < 5e-3, (_rel(got, ref), st["ntrip"])
    yc = M.routed_fp8_reference(x, tw, tid, w, ES_T)
    assert _rel(got, yc) < 0.08



@pytest.mark.parametrize("variant", ["es_dma", "es_dma_w", "es_pe"])
def test_esplit_ablations_simulator(variant):
    out, *_ = _run_sim(variant, 256, "uniform", 9)
    assert out[0].shape == (256 + NPROG * PMAX, M.HIDDEN)


# ---------------------------------------------------------------------------------------------------- lowering
# MATMUL instructions in the NEFF (static; PE transposes count as MATMUL). es_dr: the prologue's 40 x^T transposes,
# the loop body (2 units x 2 blocks x (gate/up 3 x 10 double_row + h^T 5 + down 5 x 3) + 2 x 40 x^T) = 280 and the
# last trip after the loop (the same without the last unit's x^T) = 240: 560; p16: gate/up 3 x 20, down 5 x 5 per
# block: 880. es_pe / es_when run the engines' work of es_dr (rule D1).
NEFF_MATMULS = {"es_dr": 560, "es_dr_sa": 560, "es_p16": 880, "es_pe": 560, "es_when": 560, "es_dma": 0,
                "es_dma_w": 0}
# DRAIN instructions (static): 4 per register loop (its entry, back-edge, exit and the block after it); es_dr's loops:
# the unit loop, the zero tiles after it and the 4 phase-2 groups (k <= 2, 3, 5, 10); es_when adds 12 loops in the
# trip body and 12 in the last trip (the j207 version's count: 96).
BLOCK_DRAINS = {"es_dr": 4 * (2 + 4), "es_when": 4 * (2 + 4 + 24)}


def _j1_tables(variant, T=8192, EL=32, seed=1):
    tw, tid = E.self_test_routing(T, EL, 0, "uniform", seed=seed)
    tabs, _ = E.esplit_tables(E.local_affinities(tw, tid, 0, EL))
    return tabs


def _j1_args(np, variant, T=8192, EL=32):
    ml_dtypes = pytest.importorskip("ml_dtypes")

    H, I = M.HIDDEN, M.INTER
    x = np.zeros((T, H), ml_dtypes.bfloat16)
    wg = np.zeros((EL, H * 2 * I), np.uint8).view(ml_dtypes.float8_e4m3)
    wd = np.zeros((EL, I * H), np.uint8).view(ml_dtypes.float8_e4m3)
    cg = np.ones((EL, 2 * I // PMAX), np.float32)
    cd = np.ones((EL, H // PMAX), np.float32)
    tabs = _j1_tables(variant, T, EL)
    return [x, wg, cg, wd, cd] + [v.numpy() for v in E.table_args(variant, tabs)]


def _lower(fn, args, tmp_path, monkeypatch):
    """neuronx-cc (trn2, LNC2) in tmp_path, its cwd too -> (instruction counts, the lowered MLIR)."""
    import shutil

    nki = pytest.importorskip("nki")
    try:
        from nki.framework.compiled import StandaloneKernel
    except ImportError:
        pytest.skip("no nki StandaloneKernel")
    if shutil.which("neuronx-cc") is None:
        pytest.skip("neuronx-cc not installed")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[NPROG](*args)
    st = (tmp_path / "nc00/sg00/instruction_stats.txt").read_text()
    counts = {k_: int(v) for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st)}
    return counts, (tmp_path / "module.mlir").read_text()


@pytest.mark.parametrize("variant", list(E.VARIANTS))
def test_lowering_j1_shape(variant, tmp_path, monkeypatch):
    """Compiles at T = 8192, E_L = 32; MATMUL counts; no DMA with oob skip (plan 45: they fault the device)."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K

    counts, mlir = _lower(K.ESPLIT_VARIANTS[variant], _trn_fp8(np, _j1_args(np, variant)), tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0, "a DMA lowered with oob skip"
    assert counts.get("MATMUL", 0) == NEFF_MATMULS[variant], counts
    if variant in ("es_dma", "es_dr"):  # es_dma keeps every load of es_dr (the sinks read each region)
        assert counts.get("PSEUDO_TENSOR_LOAD", 0) == 87, counts  # 95 before the token table (plan 55 format)
    if variant in BLOCK_DRAINS:  # one basic block per trip: 4 drains (entry, back-edge, exit, after) per loop
        assert counts.get("DRAIN", 0) == BLOCK_DRAINS[variant], counts
    if variant == "es_pe":  # no DMA in the loops: the resident weights, cnt, the sink
        assert counts.get("PSEUDO_TENSOR_LOAD", 0) <= 8, counts


def _birsim(fn, args, timeout_s=1500):
    """Compile fn to a trn2 LNC2 NEFF and run it in BIRSim (both programs, their cross-core barriers), cwd and
    artifacts in a fresh temp dir -> the outputs (numpy)."""
    pytest.importorskip("nki")
    import shutil

    try:
        from nki.framework.compiled import StandaloneKernel
    except ImportError:
        pytest.skip("no nki StandaloneKernel")
    if shutil.which("neuronx-cc") is None:
        pytest.skip("neuronx-cc not installed")
    import nki

    d = tempfile.mkdtemp(prefix="esplit_birsim_")
    old = {k: os.environ.get(k) for k in ("NEURON_LOGICAL_NC_CONFIG", "NEURON_PLATFORM_TARGET_OVERRIDE")}
    os.environ.update(NEURON_LOGICAL_NC_CONFIG="2", NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=True, artifacts_dir=d)
        return k[NPROG](*args)
    finally:
        os.chdir(cwd)
        for k_, v in old.items():
            if v is None:
                os.environ.pop(k_, None)
            else:
                os.environ[k_] = v
        shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("variant,T,case", [("es_dr", 256, "uniform"), ("es_dr", 512, "skew"),
                                            ("es_dr", 512, "hot"), ("es_dr", 256, "padded")])
def test_esplit_birsim_lockstep(variant, T, case):
    """j207: the old tables' per-program loop counts (BIRSim NCC_ISIM264 at T=256 uniform: program 0 ran the
    k = 4 phase-2 loop, program 1 the k = 5 one; skew / hot also diverge in the unit loop). These cases' own
    schedules differ between the programs (asserted), the kernel must still complete and match the emulation."""
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K

    seed = T + 54
    w, pc = _pc(seed)
    x, tw, tid = _case(T, case, seed)
    tabs, st = E.esplit_tables(E.local_affinities(tw, tid, ES_T, EL_T))
    own = [tuple(st[k][p] for k in ("units", "s_blocks", "m_blocks", "null_blocks", "phase2_tokens", "zero_rows"))
           for p in range(NPROG)]
    junk = sum(sum(st[k]) for k in ("null_units", "junk_s_writes", "junk_m_writes", "junk_phase2_tiles",
                                    "junk_zero_tiles"))
    assert own[0] != own[1] or junk > 0, "the programs' own schedules are the same: not a lockstep case"
    np, a = _np_args((x, *E.pc_forms(pc), *E.table_args(variant, tabs)))
    o = _birsim(K.ESPLIT_VARIANTS[variant], _trn_fp8(np, a))
    got = torch.from_numpy(np.asarray(o[0], dtype=np.float32))[:T]
    ref = E.routed_pc_reference(x, tw, tid, pc, ES_T, E.MODE[variant])
    dead = ref.norm(dim=1) == 0
    assert bool(torch.isfinite(got).all()) and bool((got[dead] == 0).all())
    assert _rel(got, ref.bfloat16()) < 5e-3


def _unequal_loops(x, cnt):
    """Positive control of the BIRSim check: each program runs two register loops with its own trip counts."""
    import nki.isa as nisa
    import nki.language as nl

    p = nl.program_id(0)
    out = nl.ndarray((2 * PMAX, x.shape[1]), dtype=nl.float32, buffer=nl.shared_hbm)
    c = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=c, src=cnt[p:p + 1, 0:2])
    r0, r1 = nisa.register_alloc(), nisa.register_alloc()
    nisa.register_load(dst=r0, src=c[0:1, 0:1])
    nisa.register_load(dst=r1, src=c[0:1, 1:2])
    t = nl.ndarray((PMAX, x.shape[1]), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=x[p * PMAX:(p + 1) * PMAX, :])

    def body(_):
        nisa.tensor_scalar(dst=t, data=t, op0=nl.add, operand0=1.0, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[p * PMAX:(p + 1) * PMAX, :], src=t)

    nl.fori_loop(0, r0, body)
    nl.fori_loop(0, r1, body)
    nisa.dma_copy(dst=out[p * PMAX:(p + 1) * PMAX, :], src=t)
    return out


@pytest.mark.parametrize("cnt,ok", [(((1, 0), (1, 0)), True), (((1, 0), (0, 1)), False)])
def test_birsim_unequal_trip_counts_control(cnt, ok):
    np = pytest.importorskip("numpy")
    x = np.zeros((2 * PMAX, 512), np.float32)
    c = np.array(cnt, np.int32)
    if ok:
        o = _birsim(_unequal_loops, [x, c])
        assert float(np.asarray(o)[0, 0]) == 1.0
    else:
        with pytest.raises(Exception, match="NCC_ISIM264"):
            _birsim(_unequal_loops, [x, c])


def _oob_probe(x, idx):
    """A row gather with oob skip: the positive control of the MLIR check."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode

    out = nl.ndarray((PMAX, x.shape[1]), dtype=x.dtype, buffer=nl.shared_hbm)
    ix = nl.ndarray((PMAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    t = nl.ndarray((PMAX, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    nisa.memset(dst=t, value=0.0)
    nisa.dma_copy(dst=t, src=x.ap(pattern=[[x.shape[1], PMAX], [1, x.shape[1]]], offset=0, vector_offset=ix,
                                  indirect_dim=0), oob_mode=oob_mode.skip)
    nisa.dma_copy(dst=out, src=t)
    return out


def test_lowering_oob_check_control(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")

    x = np.zeros((256, 512), ml_dtypes.bfloat16)
    idx = np.arange(PMAX, dtype=np.int32).reshape(PMAX, 1) * 3
    _, mlir = _lower(_oob_probe, [x, idx], tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=false") >= 1  # the check sees a skip DMA when there is one
