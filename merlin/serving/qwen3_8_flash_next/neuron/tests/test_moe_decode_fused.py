"""CPU tests of plan 50's fused decode MoE layer (ops/moe_decode_fused*.py, round 2 and the frozen round-1 control)
and its bench (probe_pd/p50.py): the NKI kernels in the simulator against the host emulation at small and full
(T = 192, EP32 / EP16) shapes, with the in-kernel router (top-10 ids equal to the fp32 torch router), with padded rows
(valid = 0: output rows exactly 0, ids -1, live rows unchanged whatever the padded rows hold) and with given routes
(uniform, every token on one expert: lists longer than a tile, no local expert, 1 / 3 / 9 / 28 tiles: every tail of
the tile loop, odd tile counts with program 1's pad tile; j199 hung at A = 9 when the programs' trip counts
differed); the neuronx-cc compile of every entry with its matmul count (task image); the bench's pad, synthetic-route
and summary helpers. Every lowered DMA of every entry stays at oob_mode error (plan 45's j198 / j200
finding: stores that skip out of bounds fault the sequencer after enough kernels in a process)."""

from __future__ import annotations

import json
import os
import re
import shutil

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p50
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF

F8 = torch.float8_e4m3fn


def _layer(E, EL, H, I, es, seed=0):
    """Random FP8 experts in the device layout (load_moe's keys) with block scales and a router."""
    g = torch.Generator().manual_seed(seed)
    return dict(w_gu=(torch.randn(EL, H, 2, I, generator=g) * 60).clamp(-224, 224).to(F8),
                w_gu_s=torch.rand(EL, H // 128, 2, I // 128, generator=g) * 2e-4 + 1e-4,
                w_down=(torch.randn(EL, I, H, generator=g) * 60).clamp(-224, 224).to(F8),
                w_down_s=torch.rand(EL, I // 128, H // 128, generator=g) * 2e-4 + 1e-4,
                gate=(torch.randn(E, H, generator=g) * 0.05).to(torch.bfloat16), expert_start=es)


def _rows(T, H, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(T, H, generator=g) * (1 + 3 * torch.rand(T, 1, generator=g))).to(torch.bfloat16)


def _routes(case, T, E, EL, es, seed=7):
    g = torch.Generator().manual_seed(seed)
    if case == "uniform":
        ids = torch.stack([torch.randperm(E, generator=g)[:10] for _ in range(T)])
    elif case == "hot":  # every token on local expert es
        ids = torch.stack([torch.cat([torch.tensor([es]), (es + 1 + torch.randperm(E - 1, generator=g)[:9]) % E])
                           for _ in range(T)])
    elif case == "none":  # none local
        ids = torch.stack([(es + EL + torch.randperm(E - EL, generator=g)[:10]) % E for _ in range(T)])
    else:  # "tN": exactly N tiles on this rank (the bench's synthetic routes)
        return p50.tile_routes(int(case[1:]), es, EL, E, T, seed=seed)
    return torch.softmax(torch.randn(T, 10, generator=g), -1), ids


def _sim_ready():
    try:
        import ml_dtypes  # noqa: F401
        import nki  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def _np(args):
    import ml_dtypes

    def one(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == F8:
            return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.contiguous().numpy()

    return [one(a) for a in args]


def _sim(fn, args):
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import nki
    import numpy as np

    y, ids = nki.simulate(nki.jit(fn))[2](*_np(args))
    return torch.from_numpy(np.asarray(y).astype(np.float32)), torch.from_numpy(np.asarray(ids).astype(np.int64))


SMALL = (64, 64, 8, 512, 384, 8)  # T, E, E_L, H, I (odd I-tile count), expert_start
EP32 = (192, 512, 16, 2560, 640, 32)
EP16 = (192, 512, 32, 2560, 640, 64)


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,entry", [(SMALL, "gu"), (SMALL, "r1"), (EP32, "gu"), (EP16, "gu")])
def test_fused_router_sim(shape, entry):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K

    T, E, EL, H, I, es = shape
    w = _layer(E, EL, H, I, es)
    op = MF.fused_operands(w)
    x = _rows(T, H)
    if entry == "r1":
        y, ids = _sim(MF.K1.moe_decode_r1_fused_gu, MF.r1_args(x, op))
    else:
        y, ids = _sim(K.FUSED[entry], MF.kernel_args(x, op))
    ye, ide = MF.fused_emulation(x, w["gate"], MF.pc_from_operands(op), es, "gu")
    assert torch.equal(ids, ide)
    assert MF.rel_err(y, ye.bfloat16()) < 1e-2
    assert bool((y[ye.abs().amax(1) == 0] == 0).all())  # rows with no local expert are exactly 0
    assert MF.rel_err(y, M.routed_fp8_reference(x, *M.moe_router_torch_topk_first(x, w["gate"])[:2], w, es)) < 0.08


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape", [SMALL, EP32])
def test_fused_padded_rows_sim(shape):
    """Padded decode rows (valid = 0) holding NaN / huge values: their output rows exactly 0 and ids -1, every live
    row bitwise equal to the run with the padded rows zeroed, live ids equal to the router's (nothing can leak into
    the reduce-scatter)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K

    T, E, EL, H, I, es = shape
    w = _layer(E, EL, H, I, es)
    op = MF.fused_operands(w)
    x = _rows(T, H)
    n = T - 37
    xg = x.clone()
    xg[n:] = float("nan")
    xg[n + 5:] = 1e4
    x0 = x.clone()
    x0[n:] = 0
    v = MF.valid_rows(T, n)
    y, ids = _sim(K.FUSED["gu"], MF.kernel_args(xg, op, valid=v))
    y0, _ = _sim(K.FUSED["gu"], MF.kernel_args(x0, op, valid=v))
    ye, ide = MF.fused_emulation(x[:n], w["gate"], MF.pc_from_operands(op), es, "gu")
    assert bool((y[n:] == 0).all()) and bool((ids[n:] == -1).all())
    assert torch.equal(y[:n], y0[:n]) and torch.equal(ids[:n], ide)
    assert MF.rel_err(y[:n], ye.bfloat16()) < 1e-2


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,case", [(SMALL, "uniform"), (SMALL, "none"), (SMALL, "hot"), (SMALL, "t1"),
                                        (SMALL, "t3"), (EP32, "hot"), (EP32, "uniform"), (EP32, "t9"),
                                        (EP32, "t28"), (EP16, "uniform")])
def test_fused_routes_sim(shape, case):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K

    T, E, EL, H, I, es = shape
    w = _layer(E, EL, H, I, es)
    op = MF.fused_operands(w)
    x = _rows(T, H)
    tw, ti = _routes(case, T, E, EL, es)
    y, ids = _sim(K.ROUTES["gu"], MF.kernel_args(x, op, tw, ti))
    ye = MF.routed_emulation(x, tw, ti, MF.pc_from_operands(op), es, "gu")
    assert torch.equal(ids, ti)
    if case == "none":
        assert bool((y == 0).all())
    else:
        assert MF.rel_err(y, ye.bfloat16()) < 1e-2
        assert bool((y[ye.abs().amax(1) == 0] == 0).all())


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("entry", ["route_only", "route_p1", "null", "nozero", "routes_dma", "routes_pe"])
def test_diagnostic_entries_sim(entry):
    """The timed diagnostics and ablations run (wrong results by design) and leave column 0 finite."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K

    T, E, EL, H, I, es = SMALL
    w = _layer(E, EL, H, I, es)
    op = MF.fused_operands(w)
    x = _rows(T, H)
    if entry.startswith("routes_"):
        y, _ = _sim(K.ROUTES[entry[7:]], MF.kernel_args(x, op, *_routes("t3", T, E, EL, es)))
    else:
        y, _ = _sim(K.FUSED[entry], MF.kernel_args(x, op))
    assert bool(torch.isfinite(y[:, 0]).all())


@pytest.mark.skipif(not _sim_ready() or shutil.which("neuronx-cc") is None, reason="needs nki + neuronx-cc")
@pytest.mark.parametrize("shape,entry", [(EP32, "gu"), (EP32, "nozero"), (EP32, "route_only"), (EP32, "route_p1"),
                                         (EP32, "null"), (EP32, "routes_gu"), (EP32, "routes_dma"),
                                         (EP32, "routes_pe"), (EP32, "r1"), (EP16, "gu"), (EP16, "route_only"),
                                         (EP16, "r1")])
def test_fused_compiles(shape, entry, tmp_path, monkeypatch):
    """Every entry compiles with neuronx-cc at the bench's shapes with its expected matmul count, and no lowered DMA
    skips out of bounds (`oob_is_err=false` in the MLIR)."""
    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes into its cwd
    T, E, EL, H, I, es = shape
    w = _layer(E, EL, H, I, es)
    op = MF.fused_operands(w)
    x = _rows(T, H)
    if entry == "r1":
        fn, args = MF.K1.moe_decode_r1_fused_gu, MF.r1_args(x, op)
    elif entry.startswith("routes_"):
        fn, args = K.ROUTES[entry[7:]], MF.kernel_args(x, op, *_routes("uniform", T, E, EL, es))
    else:
        fn, args = K.FUSED[entry], MF.kernel_args(x, op)
    # the standalone flow takes the FP8 weights as Trainium's e4m3 (NCC_EOCP001 on an e4m3fn input viewed in-kernel)
    args = [v.view(np.uint8).view(ml_dtypes.float8_e4m3) if v.dtype == ml_dtypes.float8_e4m3fn else v
            for v in _np(args)]
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[MF.NPROG](*args)
    # plan 45 (j198 / j200): DMAs that rely on oob_mode.skip fault the sequencer after enough earlier kernels in a
    # process; every DMA of these kernels stays at oob_mode error (pads index sink rows)
    mlir = (tmp_path / "module.mlir").read_text()
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0, entry
    st = (tmp_path / "nc00/sg00/instruction_stats.txt").read_text()
    cnt = {k_: int(v) for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st)}
    KH, KD = H // 128, I // 128
    NT, G = -(-T // 128), EL // 8
    if entry == "r1":  # round 1: router 2 KH + schedule 2 E_L/8 + 6, 4 tiles of KH + 3 KH/2 + KD + 5 KD
        assert cnt.get("MATMUL", 0) == 2 * KH + 2 * G + 6 + 4 * (KH + 3 * KH // 2 + KD + 5 * KD), cnt
        return
    # round 2: x^T transposes KH NT + the 1 / A broadcasts NT (+ logits KH NT with the router); schedule G NT mask
    # transposes + NT counts + 4; per tile 3 KH/2 gate/up + KD h transposes + 5 KD down, 5 tile instances (the loop
    # body's two, the odd tail's one, the even tail's two); every stage live
    head = 0 if entry == "null" else KH * NT + NT + (0 if entry.startswith("routes_") else KH * NT)
    sched = 0 if entry in ("route_p1", "null") else G * NT + NT + 4
    tile = 0 if entry in K.DIAG or entry == "routes_dma" else 5 * (3 * KH // 2 + KD + 5 * KD)
    assert cnt.get("MATMUL", 0) == head + sched + tile, cnt


def test_pad_rows_and_stats():
    x = torch.randn(192, 8).bfloat16()
    tw = torch.rand(192, 10)
    ids = torch.randint(0, 512, (192, 10))
    xp, twp, idp = p50.pad_rows(x, tw, ids)
    assert xp.shape == (256, 8) and twp.shape == (256, 10) and idp.shape == (256, 10)
    assert torch.equal(xp[:192], x) and bool((xp[192:] == 0).all()) and bool((twp[192:] == 0).all())
    assert bool((idp[192:] == -1).all())
    assert p50.pad_rows(xp, twp, idp)[0] is xp
    ids = torch.tensor([[32, 33, 1], [32, 40, 47], [5, 6, 7]])
    assert p50.routing_stats(ids, 32, 16) == dict(active=4, max_rows=2, pairs=5)
    for n in (1, 3, 4, 28):  # synthetic routes: exactly n tiles of 32 rows on the rank, distinct ids per token
        tw, ti = p50.tile_routes(n, 32, 16, 512, 192, seed=n)
        lid = ti - 32
        loc = (lid >= 0) & (lid < 16)
        cnt = torch.bincount(lid[loc], minlength=16)
        assert int((-(-cnt // 32)).sum()) == n and bool((ti.sort(1).values.diff(1) > 0).all())
        assert torch.allclose(tw.sum(1), torch.ones(192))


def test_x8_metrics():
    g = torch.Generator().manual_seed(3)
    ref = torch.randn(6, 32, generator=g)
    ref[2] = 0
    y = ref * 1.004
    m = p50.x8_metrics(y, ref, ref)
    assert m["live_rows"] == 5 and m["dead_rows_nonzero"] == 0 and m["nonfinite"] == 0
    assert abs(m["rel_emu"] - 0.004) < 1e-6 and abs(m["row_max_ref"] - 0.004) < 1e-6 and p50.x8_ok(m)
    y[2, 0] = 1e-3  # a dead row that is not exactly 0
    assert not p50.x8_ok(p50.x8_metrics(y, ref, ref))
    y = ref.clone()
    y[0] *= 1.2  # one row 20% off: under the reference's whole-tensor bound, over its per-row bound (0.16)
    m = p50.x8_metrics(y, ref, ref)
    assert m["rel_ref"] < 0.16 and m["row_max_ref"] > 0.16 and not p50.x8_ok(m)


def test_summarize(tmp_path):
    def pt(name, t1, t17, kind="fused:gu", real=False):
        return dict(world=32, part="time", name=name, t_ms={"1": t1, "17": t17}, kind=kind, collectives=real)

    rows = [dict(world=32, part="selftest", name="selftest_router", ok=True),
            pt("coll", 0.3, 2.38, "coll", True),  # 130 us
            pt("fused_gu", 0.5, 5.62, real=True),  # 320 us
            pt("r1_gu", 0.6, 7.86, "r1", True),  # 453.75 us
            pt("ctl_xmajor", 0.9, 9.7, "ctl_xmajor", True),  # 550 us
            pt("fused_gu_id", 0.2, 3.24),  # 190
            pt("nozero_id", 0.2, 3.16),  # 185
            pt("route_only_id", 0.1, 1.38),  # 80
            pt("null_id", 0.05, 0.69),  # 40
            pt("routes_gu_text_id", 0.2, 2.76, "routes:gu:text"),  # 160
            pt("routes_gu_t4_id", 0.1, 1.86, "routes:gu:t4"),  # 110
            pt("routes_gu_t28_id", 0.4, 8.0, "routes:gu:t28"),  # 475 -> (475 - 110) / 12 = 30.4167 per tile
            pt("routes_dma_t4_id", 0.1, 1.38, "routes:dma:t4"),  # 80
            pt("routes_dma_t28_id", 0.2, 4.36, "routes:dma:t28"),  # 260 -> 15
            pt("routes_pe_t4_id", 0.1, 1.7, "routes:pe:t4"),  # 100
            pt("routes_pe_t28_id", 0.3, 6.62, "routes:pe:t28"),  # 395 -> 24.583
            dict(world=16, part="time", name="fused_gu", error="profile: boom")]
    (tmp_path / p50.ROWS_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    S = p50.summarize(tmp_path)
    w = S["worlds"]["32"]
    assert w["selftest_ok"] and abs(w["points"]["coll"]["per_layer_us"] - 130.0) < 1e-6
    assert w["fused_gu"]["verdict"] == "go" and abs(w["fused_gu"]["per_layer_us"] - 320.0) < 1e-6
    d = w["derived"]
    assert abs(d["fused_minus_coll_us"] - 190.0) < 1e-6 and abs(d["fused_minus_r1_us"] + 133.75) < 1e-6
    assert abs(d["router_us"] - 30.0) < 1e-6 and abs(d["zero_fill_us"] - 5.0) < 1e-6
    assert abs(d["tile_gu_us"] - 365 / 12) < 1e-6 and abs(d["tile_dma_us"] - 15.0) < 1e-6
    assert d["tile_bound"] == "pe" and abs(d["trip_gu_us"] - 2 * 365 / 12) < 1e-6
    assert S["worlds"]["16"]["errors"] == [dict(name="fused_gu", error="profile: boom")]


def _chain_worker(rank, world, port, q):
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0b

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        tp, S, K, Hs = 4, 3, 2, 16
        T = S * world
        # nonzero integer-valued blocks, the same on every rank: every sum below is exact and the 2^-100 s link
        # vanishes in the rounding
        g = torch.Generator().manual_seed(9)
        sign = 2 * torch.randint(0, 2, (K, T, Hs), generator=g) - 1
        X = (torch.randint(1, 16, (K, T, Hs), generator=g) * sign).float()
        ctx = dict(world=world, S=S, tp=tp, wg=dist.group.WORLD, tpg=p0b.tp_groups(world, tp, rank),
                   tp_t=torch.tensor([rank % tp]), rank_t=torch.tensor([rank]),
                   onehot=(torch.arange(tp) == rank % tp).float())
        g0 = rank // tp
        h0 = X[0, g0 * tp * S:(g0 + 1) * tp * S].clone()
        res = []
        for real in (True, False):
            seg = p50.make_segment(lambda g: g * (1.0 / world), real, ctx)
            h = p50.make_chain(K, seg, real, ctx)(h0, X[:, rank * S:(rank + 1) * S], X, None, None)
            want = (X[K - 1, g0 * tp * S:(g0 + 1) * tp * S] if real
                    else (X[K - 1, rank * S:(rank + 1) * S] / world).repeat(tp, 1))
            res.append(bool(torch.equal(h, want)))
        q.put((rank, res))
    finally:
        dist.destroy_process_group()


def test_layer_chain_over_gloo():
    """The timed layer (AR_tp4 -> TP slice -> AG -> moe -> RS -> one-hot AR_tp4) with moe = g / world returns the TP
    group's rows of the last block exactly; the identity-collective variant returns the rank's rows / world."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    world = 8
    port = 33000 + os.getpid() % 2000
    procs = [ctx.Process(target=_chain_worker, args=(r, world, port, q)) for r in range(world)]
    for p in procs:
        p.start()
    res = [q.get(timeout=180) for _ in procs]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert all(all(r) for _, r in res), res
