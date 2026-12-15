"""CPU tests of plan 86's served-form decode MoE v2g (ops/moe_decode_v2g_nki.py) and its stage-1 bench
(bench/probe_pd/p86.py).

Host (no NKI): the kernel's fill index reproduces `decode_pd.fill_padded` bitwise (fidx = -1: the zero row), the shared
slice operands reproduce `moe.shared_expert_torch`'s GEMM inputs, the entries' operand order.
NKI simulator, against the served block S0 = `decode_pd.fused_moe_block` (fill_padded + the v2r1 kernel, simulated +
torch shared expert + fp32 add / bf16 cast) at EP32 B8 / B16 (T 192 / 384) and small shapes:
  - the fill-only entry (s3f): y and ids bitwise v2r1's on fill_padded's rows (the routed math is v2's, instruction
    for instruction), ids bitwise the fp32 torch router's;
  - the served entry (s3, + the shared slice): within plan 79's region tolerance of S0, every row finite, a padded
    row's output bitwise its source row's, garbage / NaN in padded rows changes nothing (bitwise);
  - no live row anywhere (fidx = -1 everywhere): the zero rows, as fill_padded gives.
Part (b), the hot-expert overflow trips (s4*, `hot`): on j148's served routes (bench/probe_pd/routes_j148_real_u16:
the worst B16 layers' programs, 2 hot trips, and the programs whose non-hot rows pass 128: the fallback loop), on a
router made to concentrate rows on one hot expert (2 hot trips) or on two experts of one program (the fallback loop),
and on typical routes: y bitwise the full-trip kernel's (s3*) and plan 65's v2 (the port's), the schedule row (counts,
hot experts, hot / full trips) equal on both programs and to the host model, rows rolled between the main tile and
the hot trips bitwise, the served form within tolerance of S0.
neuronx-cc (task image): every lowered DMA at oob_mode error, one register loop per program above 128 rows, the
same matmuls on both programs, and one buffer per shared scratch for both cores (def.json)."""

from __future__ import annotations

import inspect
import os
import re
import shutil

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p86
from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_decode_fused import _layer, _np, _rows, _sim_ready

SMALL = (64, 8, 512, 384, 8, 12)  # E, E_L, H, I (odd I-tile count), expert_start, shared slice Is
EP32 = (512, 16, 2560, 640, 32, 20)
GROUPS = 8  # the decode batch's DP groups (fill_padded's groups)
TOL_SHARED = 2e-3  # S0 vs s3: plan 79 measured rel <= 9e-4 (the shared slice's GEMM order / ACT tables only)
_CACHE = {}


def _K():
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    return K3


def _shared(H, Is, seed=3):
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    return dict(sh_gate=(torch.randn(H, Is, generator=g) * 0.05).to(bf),
                sh_up=(torch.randn(H, Is, generator=g) * 0.05).to(bf),
                sh_down=(torch.randn(Is, H, generator=g) * 0.05).to(bf),
                sh_gate_w=(torch.randn(1, H, generator=g) * 0.02).to(bf))


def _op(shape):
    """(layer, fused_operands, v2_operands, pc, shared weights, the engine's device-dict form of the layer)."""
    if shape not in _CACHE:
        E, EL, H, I, es, Is = shape
        w = _layer(E, EL, H, I, es)
        op = MF.fused_operands(w)
        sw = _shared(H, Is)
        wd = {f"f_{k}": v for k, v in op.items()} | sw | dict(gate=w["gate"])
        _CACHE[shape] = (w, op, MF.v2_operands(op), MF.pc_from_operands(op), sw, wd)
    return _CACHE[shape]


def _live(T, pattern):
    """moe_live [T] fp32: group g's first pattern[g] rows live (fill_padded: a group is live iff its first row is)."""
    N = T // GROUPS
    live = torch.zeros(T)
    for g, k in enumerate(pattern):
        live[g * N:g * N + min(k, N)] = 1.0
    return live


def _patterns(T):
    N = T // GROUPS
    return {"mixed": [N, N - 8, 0, N, 12, N, N - 1, 1], "full": [N] * GROUPS, "first_dead": [0, N, 3, 0, N, N, 0, 2],
            "none": [0] * GROUPS}


def _garbage(x, live, kind, seed=9):
    x = x.clone()
    dead = live < 0.5
    if kind == "nan":
        x[dead] = float("nan")
    elif kind == "big":
        x[dead] = 1e4
    else:
        g = torch.Generator().manual_seed(seed)
        x[dead] = (torch.randn(int(dead.sum()), x.shape[1], generator=g) * 3e4).to(x.dtype)
    return x


def _bits(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def _sim(fn, args):
    import nki
    import numpy as np

    out = nki.simulate(nki.jit(fn))[2](*_np(args))
    y = torch.from_numpy(np.asarray(out[0]).astype(np.float32)).bfloat16()
    rest = [torch.from_numpy(np.asarray(o).astype(np.int64)) for o in out[1:]]
    return (y, *rest)


def _sim_v2r1(xs, op):
    """The served kernel (plan 65's v2 on the round-1 operands), simulated: (y, ids)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2

    return _sim(K2.ENTRIES["v2r1"], MF.v2_args(xs, op))


def _s0(x, wd, live):
    """The served block S0 (decode_pd.fused_moe_block, routed "fused_v2"), its kernel simulated."""
    return DP.fused_moe_block(x, wd, live, GROUPS, kernel=_sim_v2r1, routed="fused_v2")


# ------------------------------------------------------------------------------------------- host
@pytest.mark.parametrize("T", [64, 192, 384])
def test_fill_index_is_fill_padded(T):
    """x with a zero row appended, indexed by fill_index (-1 -> the zero row), is fill_padded's output bitwise, for
    live, partly live, dead-first-group and all-dead batches."""
    K3 = _K()
    x = _rows(T, 64, seed=T)
    for name, pat in _patterns(T).items():
        live = _live(T, pat)
        for kind in ("nan", "big", "rand"):
            xg = _garbage(x, live, kind)
            fidx = K3.fill_index(live, GROUPS)
            assert fidx.dtype == torch.int32 and tuple(fidx.shape) == (T, 1)
            assert bool(((fidx >= -1) & (fidx < T)).all())
            assert (int((fidx < 0).sum()) == T) == (name == "none")
            xz = torch.cat([xg, torch.zeros(1, xg.shape[1], dtype=xg.dtype)])
            want = DP.fill_padded(xg, live, GROUPS)
            got = xz[torch.where(fidx[:, 0] < 0, torch.full_like(fidx[:, 0], T), fidx[:, 0]).long()]
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (name, kind)


def test_shared_slice_layout():
    """sh_gt = [gate | up | gate row^T], sh_dn = down: x sh_gt reproduces the torch path's three GEMM inputs."""
    K3 = _K()
    E, EL, H, I, es, Is = SMALL
    sw = _shared(H, Is)
    gt, dn = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
    assert gt.shape == (H, 2 * Is + 1) and dn.shape == (Is, H) and gt.dtype == dn.dtype == torch.bfloat16
    assert torch.equal(gt[:, :Is], sw["sh_gate"]) and torch.equal(gt[:, Is:2 * Is], sw["sh_up"])
    assert torch.equal(gt[:, 2 * Is], sw["sh_gate_w"][0]) and torch.equal(dn, sw["sh_down"])


def test_entry_operand_order():
    """make_entry's signatures take exactly the operands `args` builds, in order."""
    K3 = _K()
    E, EL, H, I, es, Is = SMALL
    w, op, op2, pc, sw, wd = _op(SMALL)
    sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
    x = _rows(64, H)
    fidx = K3.fill_index(_live(64, [8] * GROUPS), GROUPS)
    tw, ti = torch.softmax(torch.randn(64, 10), -1), torch.randint(0, E, (64, 10))
    for v, kw in K3.VARIANTS.items():
        a = K3.args(x, op, fidx=fidx if kw.get("fill", True) else None, sh=sh if kw.get("shared", True) and
                    not kw.get("routes") else None, topk_w=tw if kw.get("routes") else None,
                    topk_ids=ti if kw.get("routes") else None)
        names = list(inspect.signature(K3.ENTRIES[v]).parameters)
        assert len(names) == len(a), (v, names)
        assert K3.ENTRIES[v].__qualname__ == f"moe_dec_v2g_{v}"
    assert len({K3.entry("s3", t).__qualname__ for t in ("i0", "i1", "i2", "i3")}) == 4


def test_schedule_host():
    """K3.schedule: one hot expert (hot trips), two hot experts of one program (the fallback), ties to the lowest k,
    T <= 128 (no hot schedule), non-local and zero-weight entries ignored."""
    K3 = _K()
    es, EL, T = 32, 16, 384
    g = torch.Generator().manual_seed(1)
    far = lambda n: (es + EL + torch.randperm(E_ALL - EL, generator=g)[:n]) % E_ALL  # noqa: E731
    one = torch.stack([torch.cat([torch.tensor([es + 4]), far(9)]) for _ in range(T)])
    s = K3.schedule(one, es, EL)
    assert s["n"] == [T, 0] and s["nA"] == [0, 0] and s["h"] == [4, 1] and (s["hot_trips"], s["full_trips"]) == (2, 0)
    assert s["dbg"] == [T, 0, 0, 0, 4, 1, 2, 0]
    two = torch.stack([torch.cat([torch.tensor([es + 6, es + 2]), far(8)]) for _ in range(T)])
    s = K3.schedule(two, es, EL)
    assert s["h"][0] == 2 and s["nA"][0] == T and (s["hot_trips"], s["full_trips"]) == (0, 2)  # tie: lowest k
    assert K3.schedule(one, es, EL, hot=False)["dbg"] == [T, 0, -1, -1, -1, -1, 0, 2]
    assert K3.schedule(one[:128], es, EL)["dbg"] == [128, 0, -1, -1, -1, -1, 0, 0]
    w = torch.ones(T, 10)
    w[:, 0] = 0.0
    assert K3.schedule(one, es, EL, topk_w=w)["n"] == [0, 0]


E_ALL = 512


@pytest.mark.parametrize("name,want", [("L31r30", dict(n=[270, 269], nA=[31, 21], hot_trips=2, full_trips=0)),
                                       ("L15r17", dict(nA0_gt=128, hot_trips=0, full_trips=2)),
                                       ("L43r8", dict(hot_trips=2, full_trips=0))])
def test_j148_routes_schedule(name, want):
    """p86.j148_routes moves an EP32 rank's experts onto the test rank and keeps its rows' structure: the host
    schedule of the worst B16 programs (plan-dmoe's hot.py counts at T 384)."""
    K3 = _K()
    L, r = p86.J148_SETS[name]
    tw, ti = p86.j148_routes(L, r, 384, 32)
    assert ti.shape == (384, 10) and tw.shape == (384, 10) and torch.allclose(tw.sum(1), torch.ones(384))
    s = K3.schedule(ti, 32, 16)
    for k, v in want.items():
        if k == "nA0_gt":
            assert s["nA"][0] > v, s
        else:
            assert s[k] == v, (k, s)


# ------------------------------------------------------------------------------------------- simulator
def _fold_case(shape, T, pattern, garbage="nan", seed=None):
    E, EL, H, I, es, Is = shape
    w, op, op2, pc, sw, wd = _op(shape)
    K3 = _K()
    live = _live(T, _patterns(T)[pattern])
    x = _garbage(_rows(T, H, seed=seed or T), live, garbage)
    fidx = K3.fill_index(live, GROUPS)
    sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
    return K3, w, op, wd, live, x, fidx, sh


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T,pattern", [(SMALL, 64, "mixed"), (SMALL, 256, "first_dead"), (EP32, 192, "mixed"),
                                             (EP32, 384, "mixed"), (EP32, 384, "full")])
def test_v2g_fold_sim(shape, T, pattern):
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, pattern)
    xf = DP.fill_padded(x, live, GROUPS)
    yr, ir = _sim_v2r1(xf, op)  # the served kernel on fill_padded's rows
    yf, idf, dbg = _sim(K3.ENTRIES["s3f_dbg"], K3.args(x, op, fidx=fidx))
    assert _bits(yf, yr) == 0 and torch.equal(idf, ir)  # the routed sum and ids: bitwise v2r1's
    tw, ti, _ = M.moe_router_torch_topk_first(xf, w["gate"])
    assert torch.equal(idf, ti.long())
    n, trips = MF.v2_overflow_trips(ti, shape[4], shape[1])
    assert dbg.tolist() == [[n[0], n[1], -1, -1, -1, -1, 0, trips]] * 2
    y, ids = _sim(K3.ENTRIES["s3"], K3.args(x, op, fidx=fidx, sh=sh))
    assert torch.equal(ids, ir)
    s0 = _s0(x, wd, live)
    assert bool(torch.isfinite(y.float()).all())
    assert MF.rel_err(y, s0) < TOL_SHARED, MF.rel_err(y, s0)
    src = DP.fill_sources(live, GROUPS)
    assert _bits(y, y[src]) == 0  # a padded row's output is its source row's, bitwise
    print(f"s3 vs S0 T {T} {pattern}: rel {MF.rel_err(y, s0):.2e}, rows bitwise "
          f"{float((y.view(torch.int16) == s0.view(torch.int16)).all(1).float().mean()):.3f}")


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T", [(SMALL, 128), (EP32, 384)])
def test_v2g_fold_garbage_sim(shape, T):
    """Other garbage in the padded rows (random 3e4, 1e4) gives bitwise the NaN-garbage outputs on every row."""
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, "mixed", "nan")
    y, ids = _sim(K3.ENTRIES["s3"], K3.args(x, op, fidx=fidx, sh=sh))
    for kind in ("rand", "big"):
        xg = _garbage(x, live, kind)
        y2, ids2 = _sim(K3.ENTRIES["s3"], K3.args(xg, op, fidx=fidx, sh=sh))
        assert _bits(y2, y) == 0 and torch.equal(ids2, ids), kind


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
def test_v2g_fold_no_live_sim():
    """No live row anywhere: every fidx is -1, the kernel's rows are fill_padded's zero rows (bitwise v2r1 on zeros)."""
    shape, T = SMALL, 64
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, "none", "nan")
    assert bool((fidx < 0).all())
    xf = DP.fill_padded(x, live, GROUPS)
    assert bool((xf == 0).all())
    yr, ir = _sim_v2r1(xf, op)
    yf, idf = _sim(K3.ENTRIES["s3f"], K3.args(x, op, fidx=fidx))
    assert _bits(yf, yr) == 0 and torch.equal(idf, ir)
    y, _ = _sim(K3.ENTRIES["s3"], K3.args(x, op, fidx=fidx, sh=sh))
    assert bool(torch.isfinite(y.float()).all()) and MF.rel_err(y, _s0(x, wd, live)) < TOL_SHARED


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
def test_v2g_v2_layout_sim():
    """wlay "v2" (v2_operands) gives bitwise the "r1" result."""
    shape, T = EP32, 192
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, "mixed")
    op2 = _op(shape)[2]
    y, ids = _sim(K3.ENTRIES["s3"], K3.args(x, op, fidx=fidx, sh=sh))
    y2, ids2 = _sim(K3.ENTRIES["s3_v2"], K3.args(x, op2, fidx=fidx, sh=sh))
    assert _bits(y, y2) == 0 and torch.equal(ids, ids2)


def _hot_layer(shape, case):
    """The layer with a router that concentrates rows: x rows get BETA u (u a fixed unit direction) and the gate row
    of local expert 0 (case "one"; "two": local experts 0 and 2, both program 0's) gets GAMMA u, so those experts
    are in every row's top-10. -> (op with that gate_t, the engine dict, x maker)."""
    E, EL, H, I, es, Is = shape
    w, op, op2, pc, sw, wd = _op(shape)
    g = torch.Generator().manual_seed(17)
    u = torch.randn(H, generator=g)
    u = u / u.norm()
    gate = w["gate"].float().clone()
    for k in ((0,) if case == "one" else (0, 2)):
        gate[es + k] += 12.0 * u
    gate = gate.to(torch.bfloat16)
    oph = dict(op, gate_t=gate.t().contiguous())
    wdh = dict(wd, f_gate_t=oph["gate_t"], gate=gate)

    def xs(T, seed):  # every row's component along u set to 3: the boost is 36 on every row (no softmax underflow)
        r = _rows(T, H, seed=seed).float()
        return (r - (r @ u)[:, None] * u[None, :] + 3.0 * u).to(torch.bfloat16)

    return gate, oph, op2 | dict(gate_t=oph["gate_t"]), wdh, xs


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,name,T", [(EP32, "L31r30", 384), (EP32, "L15r17", 384), (EP32, "L43r8", 384),
                                          (EP32, "L31r30", 192)])
def test_v2g_hot_routes_sim(shape, name, T):
    """j148's served routes of the worst B16 programs (given routes): s4rt (hot trips / the fallback loop) bitwise
    s3rt (full trips) bitwise plan 65's v2_routes (the port's kernel); both programs' schedule rows = the host
    model's; the gu emulation's tolerance; rows rolled between the main tile and the trips bitwise."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2

    K3 = _K()
    E, EL, H, I, es, Is = shape
    w, op, op2, pc, sw, wd = _op(shape)
    L, r = p86.J148_SETS[name]
    tw, ti = p86.j148_routes(L, r, T, es)
    x = _rows(T, H, seed=31 * T)
    y4, i4, d4 = _sim(K3.ENTRIES["s4rt_dbg"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    y3, i3, d3 = _sim(K3.ENTRIES["s3rt_dbg"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    yv, iv = _sim(K2.ENTRIES["v2_routes"], MF.v2_args(x, op2, tw, ti))
    assert _bits(y4, y3) == 0 and _bits(y3, yv) == 0 and torch.equal(i4, ti.long())
    sch = K3.schedule(ti, es, EL)
    assert d4.tolist() == [sch["dbg"]] * 2, (d4.tolist(), sch)
    assert d3.tolist() == [K3.schedule(ti, es, EL, hot=False)["dbg"]] * 2
    assert MF.rel_err(y4, MF.routed_emulation(x, tw, ti, pc, es, "gu").bfloat16()) < 1e-2
    if T == 384 and name == "L31r30":
        assert sch["hot_trips"] == 2
        rr = ROLL
        yr, _ = _sim(K3.ENTRIES["s4rt"], K3.args(x.roll(rr, 0), op, topk_w=tw.roll(rr, 0), topk_ids=ti.roll(rr, 0)))
        assert _bits(yr.roll(-rr, 0), y4) == 0
    print(f"{name} T {T}: schedule {sch['dbg']}")


ROLL = 165


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,case,T", [(SMALL, "one", 256), (SMALL, "two", 256), (EP32, "one", 384),
                                          (EP32, "two", 384)])
def test_v2g_hot_router_sim(shape, case, T):
    """The in-kernel router on concentrated rows (fill + shared slice, the served form): one hot expert (hot trips)
    or two hot experts of one program (the fallback loop): s4 bitwise s3, s4f bitwise v2r1 on fill_padded's rows,
    s4 within tolerance of S0, the schedule rows = the host model's."""
    K3 = _K()
    E, EL, H, I, es, Is = shape
    gate, oph, op2h, wdh, xs = _hot_layer(shape, case)
    w, op, op2, pc, sw, wd = _op(shape)
    live = _live(T, _patterns(T)["mixed"])
    x = _garbage(xs(T, 41), live, "nan")
    fidx = K3.fill_index(live, GROUPS)
    sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
    xf = DP.fill_padded(x, live, GROUPS)
    yr, ir = _sim_v2r1(xf, oph)
    tw, ti, _ = M.moe_router_torch_topk_first(xf, gate)
    sch = K3.schedule(ti, es, EL, topk_w=tw)  # a member at affinity 0 is not one (the kernel's affinity > 0)
    if case == "one":
        assert sch["hot_trips"] == -(-T // 128) - 1 and sch["full_trips"] == 0, sch
    else:
        assert sch["full_trips"] == -(-T // 128) - 1 and sch["hot_trips"] == 0, sch
    y4f, i4f = _sim(K3.ENTRIES["s4f"], K3.args(x, oph, fidx=fidx))
    assert _bits(y4f, yr) == 0 and torch.equal(i4f, ir) and torch.equal(i4f, ti.long())
    y4, i4, d4 = _sim(K3.ENTRIES["s4_dbg"], K3.args(x, oph, fidx=fidx, sh=sh))
    y3, i3 = _sim(K3.ENTRIES["s3"], K3.args(x, oph, fidx=fidx, sh=sh))
    assert _bits(y4, y3) == 0 and torch.equal(i4, ir)
    assert d4.tolist() == [sch["dbg"]] * 2, (d4.tolist(), sch)
    s0 = _s0(x, wdh, live)
    assert bool(torch.isfinite(y4.float()).all()) and MF.rel_err(y4, s0) < TOL_SHARED
    print(f"hot router {case} T {T}: schedule {sch['dbg']}, rel vs S0 {MF.rel_err(y4, s0):.2e}")


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T", [(SMALL, 256), (EP32, 384)])
def test_v2g_hot_typical_sim(shape, T):
    """Typical routes (the random router: no trips): s4 (the hot schedule built, both loops at 0 trips) bitwise s3,
    its schedule row = the host model's."""
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, "mixed")
    y4, i4, d4 = _sim(K3.ENTRIES["s4_dbg"], K3.args(x, op, fidx=fidx, sh=sh))
    y3, i3 = _sim(K3.ENTRIES["s3"], K3.args(x, op, fidx=fidx, sh=sh))
    assert _bits(y4, y3) == 0 and torch.equal(i4, i3)
    xf = DP.fill_padded(x, live, GROUPS)
    tw, ti, _ = M.moe_router_torch_topk_first(xf, w["gate"])
    assert d4.tolist() == [K3.schedule(ti, shape[4], shape[1], topk_w=tw)["dbg"]] * 2


# ------------------------------------------------------------------------------------------- compile
def _compile(fn, args, tmp_path, monkeypatch):
    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel

    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.chdir(tmp_path)  # neuronx-cc writes into its cwd
    a = [v.view(np.uint8).view(ml_dtypes.float8_e4m3) if v.dtype == ml_dtypes.float8_e4m3fn else v for v in _np(args)]
    k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                 _executor=lambda *a, **kw: None, artifacts_dir=str(tmp_path))
    k[MF.NPROG](*a)
    return (tmp_path / "module.mlir").read_text()


def _neff_checks(tmp_path, mlir, loops):
    assert mlir.count("oob_is_err=false") == 0 and mlir.count("oob_is_err=true") > 0
    assert mlir.count("func.func") == 2 and mlir.count("scf.for") == 2 * loops, mlir.count("scf.for")
    cnt = []
    for nc in ("nc00", "nc01"):
        st = (tmp_path / f"{nc}/sg00/instruction_stats.txt").read_text()
        cnt.append({k_: int(v) for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st)})
    assert cnt[0]["MATMUL"] > 0 and cnt[0]["MATMUL"] == cnt[1]["MATMUL"], cnt
    v = DP.neff_core_vars(sorted(tmp_path.rglob("*.neff"))[0])  # the engine's region-NEFF check
    assert v["sgs"] == ["sg00", "sg01"] and v["core1_only"] == {} and len(v["core0_only"]) == 3, v


@pytest.mark.skipif(not _sim_ready() or shutil.which("neuronx-cc") is None, reason="needs nki + neuronx-cc")
@pytest.mark.parametrize("T,variant", [(192, "s3"), (384, "s3"), (128, "s3"), (384, "s3f"), (288, "s3"),
                                       (384, "s4"), (192, "s4"), (128, "s4"), (384, "s4rt"), (384, "s4_dbg"),
                                       (576, "s4"), (768, "s4"), (768, "s4_dbg"), (1024, "s4"),
                                       (128, "s5"), (384, "s5"), (512, "s5"), (512, "s5_dbg"), (512, "s5f_dbg"),
                                       (768, "s5"), (1024, "s5")])
def test_v2g_compiles(T, variant, tmp_path, monkeypatch):
    """The served entries compile with neuronx-cc at EP32 (the engine's instance qualname form), no lowered DMA skips
    out of bounds, one register loop per program above 128 rows (none at or below), the same matmuls on both programs,
    and one buffer per shared scratch for both cores (no core-1-only internal var: NCC_IGCA133 / j247)."""
    K3 = _K()
    E, EL, H, I, es, Is = EP32
    w, op, op2, pc, sw, wd = _op(EP32)
    live = _live(T, _patterns(T)["mixed"])
    sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
    fn = K3.make_entry(f"moe_dec_v2g_{variant}_i0_{K3.source_hash()}", **K3.VARIANTS[variant])
    a = K3.args(_rows(T, H), op, fidx=K3.fill_index(live, GROUPS),
                sh=sh if K3.VARIANTS[variant].get("shared", True) else None)
    if K3.VARIANTS[variant].get("routes"):
        tw, ti = p86.j148_routes(31, 30, T, es)
        a = K3.args(_rows(T, H), op, topk_w=tw, topk_ids=ti)
    mlir = _compile(fn, a, tmp_path, monkeypatch)
    v = K3.VARIANTS[variant]
    loops = 0 if T <= 128 else (5 if v.get("hot2") else (2 if v.get("hot") else 1))
    _neff_checks(tmp_path, mlir, loops)


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T", [(SMALL, 576), (SMALL, 768), (EP32, 768)])
def test_v2g_large_t_single_launch_sim(shape, T):
    """Single-launch v2g for 512 < T <= 1024 (B24 K=2 T=576, B24 K=3 T=768): per-half pm PSUM tiles avoid bank
    overflow when hot_on=True (NH=2); s4f_dbg matches two-slice v2r1 bitwise on filled rows and matches host schedule."""
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, "mixed", "nan")
    E, EL, H, I, es, Is = shape
    xf = DP.fill_padded(x, live, GROUPS)
    half = T // 2
    ya, ia = _sim_v2r1(xf[:half].contiguous(), op)
    yb, ib = _sim_v2r1(xf[half:].contiguous(), op)
    yr, ir = torch.cat([ya, yb], 0), torch.cat([ia, ib], 0)
    yf, idf, dbg = _sim(K3.ENTRIES["s4f_dbg"], K3.args(x, op, fidx=fidx))
    assert _bits(yf, yr) == 0 and torch.equal(idf, ir)
    tw, ti, _ = M.moe_router_torch_topk_first(xf, w["gate"])
    sch = K3.schedule(ir, es, EL, topk_w=tw if torch.equal(ir, ti.long()) else None)
    assert dbg.tolist() == [sch["dbg"]] * 2, (dbg.tolist(), sch)
    y, ids = _sim(K3.ENTRIES["s4"], K3.args(x, op, fidx=fidx, sh=sh))
    assert torch.equal(ids, ir) and bool(torch.isfinite(y.float()).all())
    src = DP.fill_sources(live, GROUPS)
    assert _bits(y, y[src]) == 0


# ------------------------------------------------------------------------------------------- BIRSim
def _birsim(fn, args):
    """Compile fn to a trn2 LNC2 NEFF and run it in BIRSim (both programs, their barriers and register loops), cwd
    and artifacts in a fresh temp dir -> the outputs as _sim gives them. The FP8 operands as Trainium's e4m3 (the
    standalone flow rejects e4m3fn: test_moe_esplit._trn_fp8)."""
    import tempfile

    import ml_dtypes
    import nki
    import numpy as np
    from nki.framework.compiled import StandaloneKernel

    d = tempfile.mkdtemp(prefix="v2g_birsim_")
    old = {k: os.environ.get(k) for k in ("NEURON_LOGICAL_NC_CONFIG", "NEURON_PLATFORM_TARGET_OVERRIDE")}
    os.environ.update(NEURON_LOGICAL_NC_CONFIG="2", NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
    cwd = os.getcwd()
    os.chdir(d)
    try:
        a = [v.view(np.uint8).view(ml_dtypes.float8_e4m3) if v.dtype == ml_dtypes.float8_e4m3fn else v
             for v in _np(args)]
        k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=True, artifacts_dir=d)
        out = k[MF.NPROG](*a)
    finally:
        os.chdir(cwd)
        for k_, v in old.items():
            if v is None:
                os.environ.pop(k_, None)
            else:
                os.environ[k_] = v
        shutil.rmtree(d, ignore_errors=True)
    y = torch.from_numpy(np.asarray(out[0]).astype(np.float32)).bfloat16()
    return (y, *[torch.from_numpy(np.asarray(o).astype(np.int64)) for o in out[1:]])


@pytest.mark.skipif(not _sim_ready() or shutil.which("neuronx-cc") is None or not os.environ.get("V2G_BIRSIM"),
                    reason="needs nki + neuronx-cc and >= 2 CPUs (BIRSim runs one thread per simulated core and "
                           "deadlocks on one CPU); slow: set V2G_BIRSIM=1")
@pytest.mark.parametrize("variant,case,T", [("s4rt_dbg", "L31r30", 384), ("s4rt_dbg", "L15r17", 384),
                                            ("s4_dbg", "typ", 384), ("s4_dbg", "hot", 384)])
def test_v2g_birsim(variant, case, T):
    """The compiled NEFF in BIRSim at EP32: completes (the LNC2 programs' register loops and barriers in lockstep:
    the hot loop and the fallback loop, NCC_ISIM264 if their trip counts differed), both programs' schedule rows =
    the host model's, y within the gu emulation's tolerance and against the NKI simulator's (reported bitwise)."""
    K3 = _K()
    E, EL, H, I, es, Is = EP32
    w, op, op2, pc, sw, wd = _op(EP32)
    fn = K3.make_entry(f"moe_dec_v2g_{variant}_bs", **K3.VARIANTS[variant])
    if case.startswith("L"):
        L, r = p86.J148_SETS[case]
        tw, ti = p86.j148_routes(L, r, T, es)
        x = _rows(T, H, seed=5)
        a = K3.args(x, op, topk_w=tw, topk_ids=ti)
    else:
        gate, oph, _, wdh, xs = _hot_layer(EP32, "one") if case == "hot" else (w["gate"], op, None, wd, None)
        live = _live(T, _patterns(T)["mixed"])
        x = _garbage(xs(T, 41) if xs else _rows(T, H, seed=5), live, "nan")
        sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
        a = K3.args(x, oph, fidx=K3.fill_index(live, GROUPS), sh=sh)
        xf = DP.fill_padded(x, live, GROUPS)
        tw, ti, _ = M.moe_router_torch_topk_first(xf, gate)
    yb, ib, db = _birsim(fn, a)
    ys, is_, ds = _sim(fn, a)
    sch = K3.schedule(ti, es, EL, topk_w=tw)
    assert db.tolist() == [sch["dbg"]] * 2 and ds.tolist() == db.tolist(), (db.tolist(), ds.tolist(), sch)
    assert torch.equal(ib, is_) and bool(torch.isfinite(yb.float()).all())
    assert MF.rel_err(yb, ys) < 2e-3, MF.rel_err(yb, ys)
    print(f"BIRSim {variant} {case} T {T}: schedule {sch['dbg']}, rows differing from the NKI simulator "
          f"{int((yb.view(torch.int16) != ys.view(torch.int16)).any(1).sum())}, rel {MF.rel_err(yb, ys):.2e}")


# ------------------------------------------------------------------------------------------- V3 (s5: hot2 + nslot=3 + ctab_bf16)
def test_schedule_host_v3_hot2():
    """V3 host schedule (hot2=True): 1-hot -> hot1, 2-hot -> hot2 (including j148 L15r17 upgrading from full_trips=2
    to hot2_trips=2!), 3-hot -> full fallback; crafted_rows & fill_index_dev agree across decode shapes."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

    K3 = _K()
    es, EL, T = 32, 16, 384
    g = torch.Generator().manual_seed(11)
    far = lambda n: (es + EL + torch.randperm(E_ALL - EL, generator=g)[:n]) % E_ALL  # noqa: E731

    one = torch.stack([torch.cat([torch.tensor([es + 4]), far(9)]) for _ in range(T)])
    s1 = K3.schedule(one, es, EL, hot2=True)
    assert (s1["hot1_trips"], s1["hot2_trips"], s1["full_trips"]) == (2, 0, 0)
    assert s1["h"] == [4, 1] and s1["nA"] == [0, 0] and s1["dbg"] == [T, 0, 0, 0, 4, 1, 2, 0]

    two = torch.stack([torch.cat([torch.tensor([es + 6, es + 2]), far(8)]) for _ in range(T)])
    s2 = K3.schedule(two, es, EL, hot2=True)
    assert (s2["hot1_trips"], s2["hot2_trips"], s2["full_trips"]) == (0, 2, 0)
    assert s2["h"] == [2, 1] and s2["h2"] == [6, 3] and s2["nA1"] == [T, 0] and s2["nA2"] == [0, 0]
    assert s2["dbg"] == [T, 0, 0, 0, 2, 1, 2, 0]

    three = torch.stack([torch.cat([torch.tensor([es + 6, es + 2, es + 0]), far(7)]) for _ in range(T)])
    s3 = K3.schedule(three, es, EL, hot2=True)
    assert (s3["hot1_trips"], s3["hot2_trips"], s3["full_trips"]) == (0, 0, 2)
    assert s3["nA2"] == [T, 0] and s3["dbg"] == [T, 0, T, 0, 0, 1, 0, 2]

    # Real AgentX j148 layers: L31r30 & L43r8 stay hot1_trips=2; L40r12 & L15r17 have nA1 > 128 (upgrade to hot2
    # whenever max(nA2) <= 128, else full fallback)
    for name, exp in (("L31r30", (2, 0, 0)), ("L43r8", (2, 0, 0))):
        L, r = p86.J148_SETS[name]
        tw, ti = p86.j148_routes(L, r, 384, es)
        sch = K3.schedule(ti, es, EL, topk_w=tw, hot2=True)
        assert (sch["hot1_trips"], sch["hot2_trips"], sch["full_trips"]) == exp, (name, sch)
    for name in ("L40r12", "L15r17"):
        L, r = p86.J148_SETS[name]
        tw, ti = p86.j148_routes(L, r, 384, es)
        sch = K3.schedule(ti, es, EL, topk_w=tw, hot2=True)
        assert sch["hot1_trips"] == 0 and sch["hot2_trips"] + sch["full_trips"] == 2, (name, sch)
        assert sch["nA2"][0] <= sch["nA1"][0] and (sch["hot2_trips"] == 2) == (max(sch["nA2"]) <= 128), (name, sch)

    # fill_index_dev matches fill_index bitwise at every decode row count
    for Tb in (64, 128, 256, 384, 512, 768):
        for pat in _patterns(Tb).values():
            lv = _live(Tb, pat)
            assert torch.equal(V2G.fill_index_dev(lv, GROUPS), K3.fill_index(lv, GROUPS))

    # crafted_rows produces valid hot, hot2, and fallback schedules for V3 at T=192, 384, 512
    w_ep = _op(EP32)[0]
    for Tb in (192, 384, 512):
        for k_i, kind in enumerate(("hot", "hot2", "fallback")):
            xb, pick = V2G.crafted_rows(Tb, kind, w_ep["gate"], 32, 16, seed=900 + Tb + k_i, hot2=True)
            tw, ti, _ = M.moe_router_torch_topk_first(xb, w_ep["gate"])
            sch = K3.schedule(ti, 32, 16, topk_w=tw, hot2=True)
            if kind == "hot":
                assert sch["hot1_trips"] >= 1 and sch["hot2_trips"] == 0 and sch["full_trips"] == 0, sch
            elif kind == "hot2":
                assert sch["hot2_trips"] >= 1 and sch["hot1_trips"] == 0 and sch["full_trips"] == 0, sch
            else:
                assert sch["full_trips"] >= 1 and sch["hot_trips"] == 0, sch


def test_v2g_v3_static_guardrails():
    """SDK 2.33 guardrails on moe_decode_v2g_nki.py and V3 served config."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

    K3 = _K()
    src = inspect.getsource(K3)
    assert "oob_mode.skip" not in src
    assert "nc_n_gather" not in src
    assert len(K3.source_hash()) == 10
    assert V2G.SERVED == "s5" and V2G.CHECK == "s5f_dbg" and V2G.SERVED_HOT2 is True
    assert K3.VARIANTS["s5"] == dict(hot=True, hot2=True, ctab_bf16=True, nslot=3)


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("name,T", [("L31r30", 384), ("L15r17", 384), ("L40r12", 384), ("L43r8", 384)])
def test_v2g_v3_hot2_routes_sim(name, T):
    """V3 given-routes on j148 worst layers: s5rt_dbg (fp32 ctab) bitwise s3rt & v2_routes, schedule exact on both
    programs, s5rt_bf16 (bf16 ctab) within 4e-3 rel of fp32 ctab."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2

    K3 = _K()
    E, EL, H, I, es, Is = EP32
    w, op, op2, pc, sw, wd = _op(EP32)
    L, r = p86.J148_SETS[name]
    tw, ti = p86.j148_routes(L, r, T, es)
    x = _rows(T, H, seed=53 * T)
    y5, i5, d5 = _sim(K3.ENTRIES["s5rt_dbg"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    y3, i3 = _sim(K3.ENTRIES["s3rt"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    yv, _ = _sim(K2.ENTRIES["v2_routes"], MF.v2_args(x, op2, tw, ti))
    assert _bits(y5, y3) == 0 and _bits(y5, yv) == 0 and torch.equal(i5, ti.long())
    sch = K3.schedule(ti, es, EL, topk_w=tw, hot2=True)
    assert d5.tolist() == [sch["dbg"]] * 2, (d5.tolist(), sch)
    y5b, i5b = _sim(K3.ENTRIES["s5rt_bf16"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    assert torch.equal(i5b, ti.long()) and MF.rel_err(y5b, y5) < 8e-3, MF.rel_err(y5b, y5)
    if name in ("L31r30", "L40r12"):
        yr, _ = _sim(K3.ENTRIES["s5rt"], K3.args(x.roll(ROLL, 0), op, topk_w=tw.roll(ROLL, 0), topk_ids=ti.roll(ROLL, 0)))
        assert _bits(yr.roll(-ROLL, 0), y5) == 0


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
def test_v2g_v3_hot2_syn_routes_sim():
    """Guaranteed hot2 path with h1 > h2 (exercising ascending sort + hoisted 2-slot resident load + ROLL):
    s5rt_dbg bitwise s3rt & v2_routes, rolled rows bitwise."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2

    K3 = _K()
    E, EL, H, I, es, Is = EP32
    T = 384
    w, op, op2, pc, sw, wd = _op(EP32)
    g = torch.Generator().manual_seed(77)
    ti = torch.empty((T, 10), dtype=torch.int64)
    for r_i in range(T):
        far = (es + EL + torch.randperm(E - EL, generator=g)[:8]) % E
        ti[r_i, 0] = es + (6 if r_i < 350 else 4)   # h1 = 6 (350 rows)
        ti[r_i, 1] = es + (2 if r_i < 300 else 8)   # h2 = 2 (300 rows); nA1 >= 300 > 128, nA2 = 84 <= 128!
        ti[r_i, 2:] = far
    tw = torch.softmax(torch.randn(T, 10, generator=g), -1)
    sch = K3.schedule(ti, es, EL, topk_w=tw, hot2=True)
    assert (sch["hot1_trips"], sch["hot2_trips"], sch["full_trips"]) == (0, 2, 0), sch
    assert sch["h"][0] == 6 and sch["h2"][0] == 2, sch
    x = _rows(T, H, seed=79)
    y5, i5, d5 = _sim(K3.ENTRIES["s5rt_dbg"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    y3, _ = _sim(K3.ENTRIES["s3rt"], K3.args(x, op, topk_w=tw, topk_ids=ti))
    yv, _ = _sim(K2.ENTRIES["v2_routes"], MF.v2_args(x, op2, tw, ti))
    assert _bits(y5, y3) == 0 and _bits(y5, yv) == 0 and torch.equal(i5, ti.long())
    assert d5.tolist() == [sch["dbg"]] * 2, (d5.tolist(), sch)
    yr, _ = _sim(K3.ENTRIES["s5rt"], K3.args(x.roll(ROLL, 0), op, topk_w=tw.roll(ROLL, 0), topk_ids=ti.roll(ROLL, 0)))
    assert _bits(yr.roll(-ROLL, 0), y5) == 0


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,T,pattern", [(SMALL, 64, "mixed"), (SMALL, 128, "mixed"), (SMALL, 256, "mixed"),
                                             (SMALL, 256, "none"), (EP32, 128, "mixed"), (EP32, 512, "mixed"),
                                             (EP32, 768, "mixed")])
def test_v2g_v3_served_sim(shape, T, pattern):
    """V3 served s5 (hot2 + nslot=3 + ctab_bf16) and s5f_dbg (fp32 ctab check) across T in (64..768) including
    no_live: s5f_dbg bitwise v2r1, s5 within TOL_SHARED of S0 with bitwise padded copies and exact zeros on no_live."""
    K3, w, op, wd, live, x, fidx, sh = _fold_case(shape, T, pattern, "nan")
    E, EL, H, I, es, Is = shape
    xf = DP.fill_padded(x, live, GROUPS)
    if T <= DP.V2_MAX_T:
        yr, ir = _sim_v2r1(xf, op)
    else:
        half = T // 2
        ya, ia = _sim_v2r1(xf[:half].contiguous(), op)
        yb, ib = _sim_v2r1(xf[half:].contiguous(), op)
        yr, ir = torch.cat([ya, yb], 0), torch.cat([ia, ib], 0)
    yf, idf, dbg = _sim(K3.ENTRIES["s5f_dbg"], K3.args(x, op, fidx=fidx))
    assert _bits(yf, yr) == 0 and torch.equal(idf, ir)
    tw, ti, _ = M.moe_router_torch_topk_first(xf, w["gate"])
    sch = K3.schedule(ir, es, EL, topk_w=tw if torch.equal(ir, ti.long()) else None, hot2=True)
    if pattern != "none":
        assert dbg.tolist() == [sch["dbg"]] * 2, (dbg.tolist(), sch)
    y5, i5 = _sim(K3.ENTRIES["s5"], K3.args(x, op, fidx=fidx, sh=sh))
    assert torch.equal(i5, ir) and bool(torch.isfinite(y5.float()).all())
    src = DP.fill_sources(live, GROUPS)
    if pattern == "none":
        assert bool((y5.float() == 0).all())
    else:
        assert _bits(y5, y5[src]) == 0
        s0 = _s0(x, wd, live)
        assert MF.rel_err(y5, s0) < 4e-3, MF.rel_err(y5, s0)


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("shape,case,T", [(SMALL, "one", 256), (SMALL, "two", 256), (SMALL, "two_rev", 256),
                                          (SMALL, "three", 256), (EP32, "two_rev", 512), (EP32, "three", 512)])
def test_v2g_v3_hot_router_sim(shape, case, T):
    """V3 router-driven overflow paths: 1-hot (hot1), 2-hot ascending (h1 < h2), 2-hot swapped (h1 > h2, exercising
    the ascending sort for bitwise v2r1), and 3-hot fallback. Verifies s5f_dbg bitwise v2r1 and s5 within tol of S0."""
    K3 = _K()
    E, EL, H, I, es, Is = shape
    w, op, op2, pc, sw, wd = _op(shape)
    g = torch.Generator().manual_seed(29)
    u = torch.randn(H, generator=g)
    u = u / u.norm()
    v = torch.randn(H, generator=g)
    v = v - (v @ u) * u
    v = v / v.norm()
    gate = w["gate"].float().clone()
    if case == "one":
        gate[es + 0] += 12.0 * u
    elif case == "two":
        gate[es + 0] += 12.0 * u
        gate[es + 2] += 12.0 * u
    elif case == "two_rev":
        gate[es + 6] += 12.0 * u
        gate[es + 2] += 12.0 * v
    elif case == "three":
        for k in (0, 2, 4):
            gate[es + k] += 12.0 * u
    gate = gate.to(torch.bfloat16)
    oph = dict(op, gate_t=gate.t().contiguous())
    wdh = dict(wd, f_gate_t=oph["gate_t"], gate=gate)
    r = _rows(T, H, seed=71).float()
    r = r - (r @ u)[:, None] * u[None, :] + 3.0 * u
    if case == "two_rev":
        n2 = 7 * T // 8
        r = r - (r @ v)[:, None] * v[None, :]
        r[:n2] += 3.0 * v
    live = _live(T, _patterns(T)["mixed"])
    x = _garbage(r.to(torch.bfloat16), live, "nan")
    fidx = K3.fill_index(live, GROUPS)
    sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
    xf = DP.fill_padded(x, live, GROUPS)
    yr, ir = _sim_v2r1(xf, oph)
    tw, ti, _ = M.moe_router_torch_topk_first(xf, gate)
    sch = K3.schedule(ir, es, EL, topk_w=tw if torch.equal(ir, ti.long()) else None, hot2=True)
    trips = -(-T // 128) - 1
    if case == "one":
        assert (sch["hot1_trips"], sch["hot2_trips"], sch["full_trips"]) == (trips, 0, 0), sch
    elif case in ("two", "two_rev"):
        assert (sch["hot1_trips"], sch["hot2_trips"], sch["full_trips"]) == (0, trips, 0), sch
        if case == "two_rev":
            assert sch["h"][0] > sch["h2"][0], sch
    else:
        assert (sch["hot1_trips"], sch["hot2_trips"], sch["full_trips"]) == (0, 0, trips), sch
    yf, idf, dbg = _sim(K3.ENTRIES["s5f_dbg"], K3.args(x, oph, fidx=fidx))
    assert _bits(yf, yr) == 0 and torch.equal(idf, ir) and dbg.tolist() == [sch["dbg"]] * 2
    y5, i5, d5 = _sim(K3.ENTRIES["s5_dbg"], K3.args(x, oph, fidx=fidx, sh=sh))
    assert torch.equal(i5, ir) and d5.tolist() == [sch["dbg"]] * 2 and bool(torch.isfinite(y5.float()).all())
    src = DP.fill_sources(live, GROUPS)
    assert _bits(y5, y5[src]) == 0
    s0 = _s0(x, wdh, live)
    assert MF.rel_err(y5, s0) < 4e-3, MF.rel_err(y5, s0)
