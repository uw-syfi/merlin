"""CPU tests of plan 65's one-launch decode MoE v2 (ops/moe_decode_fused_v2_nki.py) and its stage-1 bench
(bench/probe_pd/p65.py): the kernel in the NKI simulator against the host emulation (gu numerics) at small and EP32
shapes for T = 2..512, with the in-kernel router (ids equal to the fp32 torch router), given routes (uniform, none
local, concentrated: the overflow trips), the per-program row counts and trips of the debug entry equal on both
programs and to the host model, and live rows bitwise independent of the batch composition (shifted behind other
rows, garbage or NaN pad rows, copies of a live row, rows rolled between the main pass and the overflow trips); the
neuronx-cc compile at the bench's shapes with every lowered DMA at oob_mode error (task image); the host operand
layout and the bench's chain / glue / summary helpers."""

from __future__ import annotations

import json
import re
import shutil

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p65
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_decode_fused import (_layer, _np, _routes, _rows,
                                                                                 _sim_ready)

SMALL = (64, 8, 512, 384, 8)  # E, E_L, H, I (odd I-tile count), expert_start
EP32 = (512, 16, 2560, 640, 32)
_CACHE = {}


def _op(shape):
    if shape not in _CACHE:
        E, EL, H, I, es = shape
        w = _layer(E, EL, H, I, es)
        op = MF.fused_operands(w)
        _CACHE[shape] = (w, op, MF.v2_operands(op), MF.pc_from_operands(op))
    return _CACHE[shape]


def _sim(entry, args):
    import os

    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import nki
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2

    out = nki.simulate(nki.jit(K2.ENTRIES[entry]))[2](*_np(args))
    y = torch.from_numpy(np.asarray(out[0]).astype(np.float32)).bfloat16()
    rest = [torch.from_numpy(np.asarray(o).astype(np.int64)) for o in out[1:]]
    return (y, *rest)


def _bits(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def test_v2_operands_roundtrip():
    """v2_operands re-lays the same bytes (pc_from_v2 inverts it) and keeps gate_t / e0 / the scales."""
    w, op, op2, pc = _op(SMALL)
    pc2 = MF.pc_from_v2(op2)
    for k in pc:
        a, b = pc[k], pc2[k]
        if a.dtype == torch.float8_e4m3fn:
            a, b = a.view(torch.uint8), b.view(torch.uint8)
        assert torch.equal(a, b), k
    for k in ("gate_t", "e0", "c_gu", "c_dn"):
        assert op2[k] is op[k]
    EL, KH = op["c_dn"].shape
    I = op["w_dn"].shape[1] // (KH * 128)
    # partition q of expert e holds rows q, 128 + q, ... of [gate | up] contiguously
    g = op2["w_gu"].view(torch.uint8).view(EL, 128, KH, 2 * I)
    ref = pc["w_gu_pc"].view(torch.uint8).view(EL, KH, 128, 2 * I)
    assert torch.equal(g[3, 5, 2], ref[3, 2, 5])


def test_v2_overflow_trips_host():
    T, es, EL = 384, 32, 16
    tw, ti = p65.hot_routes(T, es)
    assert MF.v2_overflow_trips(ti, es, EL) == ([T, T], 2)
    assert MF.v2_overflow_trips(ti[:128], es, EL) == ([128, 128], 0)
    assert MF.v2_overflow_trips(ti[:130], es, EL) == ([130, 130], 1)
    none = torch.full((T, 10), 0)
    assert MF.v2_overflow_trips(none, es, EL) == ([0, 0], 0)
    assert torch.allclose(tw.sum(1), torch.ones(T))


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T", [(SMALL, 2), (SMALL, 64), (SMALL, 130), (SMALL, 256), (SMALL, 384), (SMALL, 512),
                                     (EP32, 192), (EP32, 384)])
def test_v2_router_sim(shape, T):
    E, EL, H, I, es = shape
    w, op, op2, pc = _op(shape)
    x = _rows(T, H, seed=T)
    y, ids, dbg = _sim("v2_dbg", MF.v2_args(x, op2))
    tw, ti, _ = M.moe_router_torch_topk_first(x, w["gate"])
    assert torch.equal(ids, ti.long())
    ye = MF.routed_emulation(x, tw, ti, pc, es, "gu")
    assert MF.rel_err(y, ye.bfloat16()) < 1e-2
    assert bool((y[ye.abs().amax(1) == 0] == 0).all())  # rows with no local expert are exactly 0
    assert MF.rel_err(y, M.routed_fp8_reference(x, tw, ti, w, es)) < 0.08
    n, trips = MF.v2_overflow_trips(ti, es, EL)
    assert dbg.tolist() == [[n[0], n[1], -1, trips]] * 2  # both programs: the same counts and trips
    y2, ids2 = _sim("v2", MF.v2_args(x, op2))
    assert _bits(y2, y) == 0 and torch.equal(ids2, ids)


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,case,T", [(SMALL, "hot", 512), (SMALL, "hot", 130), (SMALL, "uniform", 256),
                                          (SMALL, "none", 128), (SMALL, "t9", 256), (EP32, "hot", 384)])
def test_v2_routes_sim(shape, case, T):
    """Given routes: every token on one local expert (lists past 128 rows: the overflow trips), uniform, none local,
    9 synthetic 32-row tiles; the debug entry's trips on both programs."""
    E, EL, H, I, es = shape
    w, op, op2, pc = _op(shape)
    x = _rows(T, H, seed=3 * T)
    tw, ti = _routes(case, T, E, EL, es)
    y, ids, dbg = _sim("v2_dbg_routes", MF.v2_args(x, op2, tw, ti))
    assert torch.equal(ids, ti.long())
    ye = MF.routed_emulation(x, tw, ti, pc, es, "gu")
    assert MF.rel_err(y, ye.bfloat16()) < 1e-2
    assert bool((y[ye.abs().amax(1) == 0] == 0).all())
    n, trips = MF.v2_overflow_trips(ti, es, EL)
    assert dbg.tolist() == [[n[0], n[1], -1, trips]] * 2
    if case == "hot":
        assert trips == -(-T // 128) - 1


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,case,T", [(SMALL, "router", 384), (SMALL, "hot", 256), (SMALL, "hot", 512),
                                          (EP32, "hot", 384)])
def test_v2_ntu2_sim(shape, case, T):
    """ntu 2: 256 list entries per expert pass (each expert's weights serve two token tiles), overflow trips past
    256; the same outputs as ntu 1 (bitwise: a row's sum is its own row of one tile, in the same expert order)."""
    E, EL, H, I, es = shape
    w, op, op2, pc = _op(shape)
    x = _rows(T, H, seed=5 * T)
    if case == "router":
        y, ids, dbg = _sim("v2n2_dbg", MF.v2_args(x, op2))
        y1, _ = _sim("v2", MF.v2_args(x, op2))
        tw, ti, _ = M.moe_router_torch_topk_first(x, w["gate"])
    else:
        tw, ti = _routes(case, T, E, EL, es)
        y, ids, dbg = _sim("v2n2_dbg_routes", MF.v2_args(x, op2, tw, ti))
        y1, _ = _sim("v2_routes", MF.v2_args(x, op2, tw, ti))
    assert torch.equal(ids, ti.long()) and _bits(y, y1) == 0
    assert MF.rel_err(y, MF.routed_emulation(x, tw, ti, pc, es, "gu").bfloat16()) < 1e-2
    n, trips = MF.v2_overflow_trips(ti, es, EL, ntu=2)
    assert dbg.tolist() == [[n[0], n[1], -1, trips]] * 2
    if case == "hot":
        assert trips == -(-T // 256) - 1


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T", [(SMALL, 384), (EP32, 192), (EP32, 288), (EP32, 128)])
def test_v2_r1_layout_sim(shape, T):
    """wlay "r1": the same kernel reading round 1's operands (fused_operands, row-major [H, 2I] / [I, H] per expert)
    gives bitwise the v2-layout result (the layout only changes the weight DMAs' access patterns)."""
    E, EL, H, I, es = shape
    w, op, op2, pc = _op(shape)
    x = _rows(T, H, seed=7 * T)
    y, ids, dbg = _sim("v2r1_dbg", MF.v2_args(x, op))
    y2, ids2, dbg2 = _sim("v2_dbg", MF.v2_args(x, op2))
    assert _bits(y, y2) == 0 and torch.equal(ids, ids2) and torch.equal(dbg, dbg2)


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T", [(SMALL, 384), (EP32, 256)])
def test_v2_batch_composition_sim(shape, T):
    """A live row's output and ids are bitwise independent of the other rows: shifted behind other rows, with
    garbage / NaN / copied pad rows, and (given concentrated routes) rolled so rows move between the main pass and
    the overflow trips."""
    E, EL, H, I, es = shape
    w, op, op2, pc = _op(shape)
    xa = _rows(T, H, seed=11)
    ya, ia = _sim("v2", MF.v2_args(xa, op2))
    S = (T // 3) // 2 * 2
    xs = torch.cat([_rows(S, H, seed=12), xa[:T - S]])
    ys, is_ = _sim("v2", MF.v2_args(xs, op2))
    assert _bits(ys[S:], ya[:T - S]) == 0 and torch.equal(is_[S:], ia[:T - S])
    n = T - 37
    for fill in ("garbage", "nan", "copies"):
        xg = xa.clone()
        if fill == "garbage":
            xg[n:] = (torch.randn(37, H, generator=torch.Generator().manual_seed(5)) * 3e4).bfloat16()
        elif fill == "nan":
            xg[n:] = float("nan")
        else:
            xg[n:] = xa[0]
        yg, ig = _sim("v2", MF.v2_args(xg, op2))
        assert _bits(yg[:n], ya[:n]) == 0 and torch.equal(ig[:n], ia[:n]), fill
    tw, ti = p65.hot_routes(T, es, seed=1)
    yh, _ = _sim("v2_routes", MF.v2_args(xa, op2, tw, ti))
    r = 165
    yr, _ = _sim("v2_routes", MF.v2_args(xa.roll(r, 0), op2, tw.roll(r, 0), ti.roll(r, 0)))
    assert _bits(yr.roll(-r, 0), yh) == 0
    assert MF.rel_err(yh, MF.routed_emulation(xa, tw, ti, pc, es, "gu").bfloat16()) < 1e-2


@pytest.mark.skipif(not _sim_ready() or shutil.which("neuronx-cc") is None, reason="needs nki + neuronx-cc")
@pytest.mark.parametrize("T,entry", [(64, "v2"), (192, "v2"), (288, "v2"), (384, "v2"), (384, "v2_routes"),
                                     (256, "v2n2"), (384, "v2n2"), (192, "v2r1"), (384, "v2_dbg"),
                                     (288, "v2r1@i3"), (384, "v2r1@i0"), (96, "v2r1@m1"), (128, "v2r1@m2")])
def test_v2_compiles(T, entry, tmp_path, monkeypatch):
    """The entries compile with neuronx-cc at EP32, no lowered DMA skips out of bounds (`oob_is_err=false` in the
    MLIR), both programs have the same control flow (one register loop each, the overflow trips, at T > 128 ntu,
    none below) and the same matmuls, and the NEFF gives both cores one buffer per shared scratch. "v2r1@t": the
    engine's instance t (moe_decode_fused._make_kernels' qualname) at the B12 / B16 row counts (plan 65 stage 2)."""
    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes into its cwd
    E, EL, H, I, es = EP32
    w, op, op2, pc = _op(EP32)
    x = _rows(T, H)
    entry, _, tag = entry.partition("@")
    fn = K2.make_entry("router", f"moe_dec_v2r1_{tag}_{MF.v2_source_hash()}", wlay="r1") if tag else K2.ENTRIES[entry]
    args = MF.v2_args(x, op if entry == "v2r1" else op2,
                      *(_routes("uniform", T, E, EL, es) if entry == "v2_routes" else ()))
    args = [v.view(np.uint8).view(ml_dtypes.float8_e4m3) if v.dtype == ml_dtypes.float8_e4m3fn else v
            for v in _np(args)]
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                                 _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[MF.NPROG](*args)
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0
    ru = 128 * (2 if entry.startswith("v2n2") else 1)
    assert mlir.count("func.func") == 2 and mlir.count("scf.for") == (2 if T > ru else 0)
    cnt = []
    for nc in ("nc00", "nc01"):
        st = (tmp_path / f"{nc}/sg00/instruction_stats.txt").read_text()
        cnt.append({k_: int(v) for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st)})
    assert cnt[0]["MATMUL"] > 0 and cnt[0]["MATMUL"] == cnt[1]["MATMUL"], cnt
    # one buffer per shared scratch for both cores (j247 / j251: with program-dependent immediates neuronx-cc gave
    # core 1 its own affd / ctab): core 1's program (NEFF sg01) defines no internal var of its own beyond the private
    # list (the same name as core 0's), and the shared ones (xq_h, affd, ctab) only core 0's program defines
    shared, own = _neff_internal_vars(tmp_path)
    assert own == [] and len(shared) == 3, (shared, own)
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP

    v = DP.neff_core_vars(sorted(tmp_path.rglob("*.neff"))[0])  # the engine's region-NEFF check agrees
    assert v["sgs"] == ["sg00", "sg01"] and v["core1_only"] == {} and len(v["core0_only"]) == 3, v


def _neff_internal_vars(art):
    """(internal vars defined by core 0's program only, vars core 1's program defines that core 0's does not) of the
    NEFF compiled into `art`; names as in the NEFF's per-core def.json ("virtual" vars)."""
    import io
    import json
    import tarfile

    neffs = sorted(art.rglob("*.neff"))
    assert neffs, list(art.iterdir())
    t = tarfile.open(fileobj=io.BytesIO(neffs[0].read_bytes()[1024:]), mode="r:*")
    names = []
    for sg in ("sg00", "sg01"):
        d = json.load(t.extractfile(f"{sg}/def.json"))
        names.append({k for k, v in d["var"].items() if v["type"] == "virtual"})
    return sorted(names[0] - names[1]), sorted(names[1] - names[0])


def test_p65_chain_inputs():
    """make_chain's launch inputs: x_j = X_j + 2^-100 y_{j-1} (bitwise X_j for nonzero rows), the host replay
    chain_inputs, ret_all's stacked outputs."""
    xs = _rows(4 * 8, 16).view(4, 8, 16)

    def layer(x, j):
        return x * 0.5 + j, torch.full((x.shape[0], 10), j, dtype=torch.int32)

    h, ys, ids = p65.make_chain(4, layer, ret_all=True)(xs)
    assert ys.shape == (4, 8, 16) and ids.shape == (4, 8, 10) and torch.equal(h, ys[-1])
    for j, xj in enumerate(p65.chain_inputs(xs, ys)):
        assert torch.equal(xj, xs[j])
        assert torch.equal(layer(xj, j)[0], ys[j])
    assert torch.equal(p65.make_chain(4, layer)(xs), h)


@pytest.mark.parametrize("N", [24, 30])
def test_p65_glue_layer(N):
    """The glue stand-in at B8 (24 rows, sliced) / B10 (30 -> 32 rows, padded): this rank's rows of the filled world
    block through the MoE, its TP group's N rows back; padded rows are filled with their group's first row."""
    H = 16
    layer, T = p65.glue_layer(lambda g, j: g * (1.0 / p65.EP), N)
    assert T == {24: 192, 30: 256}[N]
    live = p65.glue_live(N)
    assert live.shape == (T,) and int(live.sum()) == p65.DP * N
    epr = 13
    tp_t, rank_t = p65.rank_index(epr)
    x = _rows(N, H, seed=2)
    xf = _rows(T, H, seed=3)
    y = layer(x, 0, xf, live, tp_t, rank_t)
    assert y.shape == (N, H)
    s = T // p65.EP
    from merlin.serving.qwen3_8_flash_next.neuron.engine.decode_pd import fill_padded

    g = fill_padded(xf, live, p65.DP)  # 2^-100 x the slice leaves these rows bitwise unchanged
    want = (g[epr * s:(epr + 1) * s] * (1.0 / p65.EP)).repeat(p65.TP, 1)[:N]
    assert torch.equal(y, want)
    if N == 30:  # rank 13's slice is group 3's rows 8..15 (no pad); group 0's rows 30, 31 are filled
        assert torch.equal(g[30], xf[0]) and torch.equal(g[31], xf[0])
    f = p65.make_glue_chain(4, layer)
    out = f(_rows(4 * N, H, seed=4).view(4, N, H), _rows(4 * T, H, seed=5).view(4, T, H), live, tp_t, rank_t)
    assert out.shape == (N, H) and bool(torch.isfinite(out.float()).all())


def test_p65_summarize(tmp_path):
    def pt(name, t1, t4, kind="v2", T=192):
        return dict(name=name, part="time", t_ms={"1": t1, "4": t4}, kind=kind, T=T)

    rows = [dict(name="selftest_v2_router", part="selftest", ok=True, key="T 384 block 0"),
            dict(name="routing_stats", part="selftest", max_trips={"384": 0}, rank0_trips={"384": [0, 0, 0, 0]}),
            pt("v2_T192", 0.25, 0.92), pt("v2_T384", 0.26, 0.98, T=384), pt("r1_T192", 0.32, 1.2, "r1"),
            pt("r1_T256", 0.35, 1.32, "r1", 256), pt("glue_T192", 0.02, 0.04, "glue"),
            pt("glue_T256", 0.02, 0.05, "glue", 256), pt("v2rt_text_T384", 0.24, 0.90, T=384),
            pt("v2rt_hot_T384", 0.5, 2.1, T=384), dict(name="r1glue_T192", part="time", error="boom")]
    (tmp_path / p65.ROWS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    S = p65.summarize(tmp_path)
    assert S["selftest_ok"] and S["routing"]["max_trips"] == {"384": 0}
    assert abs(S["points"]["v2_T192"]["per_launch_us"] - 230.0) < 1e-6
    assert abs(S["points"]["v2_T192"]["slope_us"] - (920 - 250) / 3) < 1e-6
    d, v = S["derived"], S["verdict"]
    assert abs(d["v2_384_over_192"] - 245.0 / 230.0) < 1e-9
    assert abs(d["glue_256_minus_192_us"] - 2.5) < 1e-6
    assert abs(d["v2_overflow_trip_us_384"] - (525.0 - 225.0) / 2) < 1e-6
    assert v["v2_192_in_pred"] and v["v2_flat_in_pred"] and not v["killed"]
    assert not v["b10_kernel_cause"] and not v["b10_glue_alone_cause"]
    assert S["errors"] == [dict(name="r1glue_T192", error="boom")]
