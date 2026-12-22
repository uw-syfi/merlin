"""Plan 55: the device table prep (ops/moe_prep*.py). CPU: the host emulation of K2 against plan 54's table builder;
the NKI simulator: K2 / K1 against it and the torch router; neuronx-cc: instruction counts, no oob-skip DMA; BIRSim:
K2's two programs and their barrier."""

from __future__ import annotations

import os
import re
import shutil
import tempfile

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P

NPROG = 2
PMAX = 128
CASES = [(256, 32, "none", 1, 16), (256, 32, "sparse3", 1, 16), (512, 32, "all", 1, 16), (512, 32, "padded", 16, 16),
         (1024, 32, "uniform", 1, 16), (1024, 32, "skew", 16, 16), (2048, 32, "hot", 16, 0),
         (1024, 32, "padded", 16, 480), (4096, 8, "uniform", 16, 16), (8192, 32, "uniform", 16, 256),
         (8192, 32, "skew", 1, 0), (8192, 32, "hot", 16, 64), (8192, 32, "all", 16, 480), (8192, 32, "sparse3", 16, 32)]


def _routes(T, EL, case, es, seed=5):
    return E.self_test_routing(T, EL, es, case, seed=seed)


@pytest.mark.parametrize("T,EL,case,world,es", CASES)
def test_ref_equals_esplit_tables(T, EL, case, world, es):
    tw, tid = _routes(T, EL, case, es)
    tabs, st = E.esplit_tables(E.local_affinities(tw, tid, es, EL), world=world)
    ref = P.prep_tables_ref(P.pack_records(tw, tid), es, EL, world=world, nmb=st["stage_nmb"])
    assert all(v is None for v in P.tables_equal(tabs, ref).values()), P.tables_equal(tabs, ref)


def test_ref_text_like_router():
    """Real-router-shaped routes: the fp32 torch router on random rows with a skewed gate."""
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2048, 256, generator=g)
    gate = torch.randn(M.N_EXPERTS, 256, generator=g) * (1 + 3 * (torch.arange(M.N_EXPERTS) < 40).float()).view(-1, 1)
    tw, tid, _ = M.moe_router_torch_topk_first(x, gate)
    for es in (0, 256):
        tabs, st = E.esplit_tables(E.local_affinities(tw, tid, es, 32), world=16)
        ref = P.prep_tables_ref(P.pack_records(tw, tid), es, 32, world=16, nmb=st["stage_nmb"])
        assert all(v is None for v in P.tables_equal(tabs, ref).values())


def test_records_roundtrip():
    tw, tid = _routes(512, 32, "uniform", 16)
    rec = P.pack_records(tw, tid)
    assert rec.shape == (512, 20) and rec.dtype == torch.float32
    w2, i2 = P.unpack_records(rec)
    assert torch.equal(i2, tid.long()) and torch.equal(w2, tw.float())


def test_layout_asserts():
    with pytest.raises(ValueError):
        P.layout(8192, 32, world=3)
    with pytest.raises(ValueError):
        P.layout(8192, 32, world=512)
    L = P.layout(8192, 32, world=16)
    assert (L["C"], L["J"], L["NL"], L["NGRP"]) == (512, 16, 69, 9)
    # every element gather stays inside LH (offsets clamp to the pads around each half-list row)
    assert L["LHN"] < 2 ** 24 and 2 * PMAX <= P.FP


# ---------------------------------------------------------------------------------------------------- simulator
def _np():
    np = pytest.importorskip("numpy")
    pytest.importorskip("nki")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    return np


def _k2_args(np, T, EL, case, world, es, nmb=None):
    tw, tid = _routes(T, EL, case, es)
    rec = P.pack_records(tw, tid)
    _, st = E.esplit_tables(E.local_affinities(tw, tid, es, EL), world=world)
    nmb = nmb or st["stage_nmb"]
    L = P.layout(T, EL, world, nmb)
    sdim, wd = P.shape_args(L)
    return rec, nmb, [rec.numpy(), np.array([[es]], np.int32), sdim.numpy(), wd.numpy()]


def _as_tables(np, o, nmb):
    got = dict(zip(("hdr", "idx", "tt", "zt", "mt", "cnt", "LH"), [torch.from_numpy(np.asarray(v)) for v in o]))
    got["sdim"] = torch.zeros(1, nmb, dtype=torch.int32)
    return got


@pytest.mark.parametrize("T,EL,case,world,es", [(256, 32, "none", 1, 16), (512, 32, "all", 1, 16),
                                                (1024, 32, "skew", 16, 16), (2048, 32, "hot", 16, 0),
                                                (4096, 8, "uniform", 16, 16), (8192, 32, "uniform", 16, 256),
                                                (8192, 32, "all", 16, 480)])
def test_k2_simulator(T, EL, case, world, es):
    np = _np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    rec, nmb, a = _k2_args(np, T, EL, case, world, es)
    got = _as_tables(np, nki.simulate(nki.jit(K.PREP_VARIANTS["k2"]))[NPROG](*a), nmb)
    ref, aux = P.prep_tables_ref(rec, es, EL, world=world, nmb=nmb, aux=True)
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)
    assert torch.equal(got["LH"].flatten().long(), aux["LH"])


@pytest.mark.parametrize("variant", ["k2_A", "k2_AB", "k2_nonz"])
def test_k2_ablations_simulator(variant):
    """The ablations run and keep their live outputs: k2_A the token table, k2_AB also the half-lists."""
    np = _np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    rec, nmb, a = _k2_args(np, 1024, 32, "uniform", 16, 16)
    got = _as_tables(np, nki.simulate(nki.jit(K.PREP_VARIANTS[variant]))[NPROG](*a), nmb)
    ref, aux = P.prep_tables_ref(rec, 16, 32, world=16, nmb=nmb, aux=True)
    assert torch.equal(got["tt"], ref["tt"])
    if variant == "k2_AB":
        assert torch.equal(got["LH"].flatten().long(), aux["LH"])


@pytest.mark.parametrize("variant", ["k2_b0", "k2_d", "k2_db0"])
def test_k2_handoff_variants_simulator(variant):
    """Plan 62: K2 without its hand-off barriers (cnt, tt) and with program 0's count row delayed (test-only) writes
    the same tables (the simulator runs the programs in turn: the race itself is the device's)."""
    np = _np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    assert K.HANDOFF_BARRIER is True
    rec, nmb, a = _k2_args(np, 1024, 32, "skew", 16, 16)
    kw = dict(K.PREP_SPECS[variant], **({"delay": 8} if "delay" in K.PREP_SPECS[variant] else {}))  # a short skew
    got = _as_tables(np, nki.simulate(nki.jit(K._prep_variant(variant + "_t", **kw)))[NPROG](*a), nmb)
    ref, aux = P.prep_tables_ref(rec, 16, 32, world=16, nmb=nmb, aux=True)
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)


def _bf(np, t):
    ml_dtypes = pytest.importorskip("ml_dtypes")

    return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)


def _router_case(R, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, M.HIDDEN, generator=g).bfloat16()
    gate = (torch.randn(M.N_EXPERTS, M.HIDDEN, generator=g) * 0.02).bfloat16()
    return x, gate


def ties_only(x, gate, tid, rid) -> bool:
    """Rows whose ids differ from the torch router's: every difference is an exact fp32 tie of the logits (same
    multiset of logit values at the 10 positions, the 10th value also present outside both id sets' union)."""
    lg = x.float() @ gate.float().t()
    for r in (tid != rid).any(1).nonzero().flatten().tolist():
        a, b = lg[r, tid[r]], lg[r, rid[r]]
        if not torch.equal(a.sort().values, b.sort().values):
            return False
    return True


def test_k1_simulator():
    np = _np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    x, gate = _router_case(512)
    o = nki.simulate(nki.jit(K.ROUTE_VARIANTS["k1"]))[NPROG](_bf(np, x), _bf(np, P.gate_t(gate)))
    tw, tid = P.unpack_records(torch.from_numpy(np.asarray(o, dtype=np.float32)))
    rw, rid, _ = M.moe_router_torch_topk_first(x, gate)
    assert ties_only(x, gate, tid, rid)
    assert float((tw.sort(1).values - rw.sort(1).values).abs().max()) < 1e-5


# ---------------------------------------------------------------------------------------------------- lowering
def _lower(fn, args, tmp_path, monkeypatch):
    """neuronx-cc (trn2, LNC2) in tmp_path, its cwd too -> (instruction counts, the lowered MLIR)."""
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
    counts = {}
    for st in tmp_path.glob("nc0*/sg00/instruction_stats.txt"):
        for k_, v in re.findall(r"│ (\S+)\s*│ (\d+)", st.read_text()):
            counts.setdefault(st.parts[-3], {})[k_] = int(v)
    return counts, (tmp_path / "module.mlir").read_text()


# MATMUL instructions per program (PE transposes count as MATMUL). K2 at T = 8192: the two fp32 prefix / total
# matmuls (2 instructions each), 32 list-mask transposes and 32 count matmuls (rule D1: the ablations keep them); K1
# per 128-row tile: 20 x^T transposes and 20 logit matmuls.
K2_MATMULS = {"k2": 68, "k2_nonz": 68, "k2_AB": 68, "k2_A": 4, "k2_b0": 68, "k2_d": 68, "k2_db0": 68,
              "k2v2": 300, "k2v2_d": 300}  # K2 v2 (plan 72): test_moe_x8.test_lowering_k2v2's count
K1_TILES = {512: 2, 8192: 32}  # 128-row tiles per program


@pytest.mark.parametrize("variant,nmb", [(v, 72) for v in (P.K.PREP_VARIANTS if P.K else ["k2"])] + [("k2", 648)])
def test_lowering_k2(variant, nmb, tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    _, _, a = _k2_args(np, 8192, 32, "uniform", 16, 256, nmb=nmb)
    counts, mlir = _lower(K.PREP_VARIANTS[variant], a, tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0, "a DMA lowered with oob skip"
    c0 = counts["nc00"]
    assert c0.get("MATMUL", 0) == K2_MATMULS[variant], counts


@pytest.mark.parametrize("R", [512, 8192])
def test_lowering_k1(R, tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("nki")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    x, gate = _router_case(R)
    counts, mlir = _lower(K.ROUTE_VARIANTS["k1"], [_bf(np, x), _bf(np, P.gate_t(gate))], tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0, "a DMA lowered with oob skip"
    assert counts["nc00"].get("MATMUL", 0) == K1_TILES[R] * 40, counts


# ---------------------------------------------------------------------------------------------------- BIRSim
@pytest.mark.parametrize("T,case,es", [(1024, "skew", 16), (8192, "hot", 64)])
def test_k2_birsim(T, case, es):
    """K2's NEFF in BIRSim (both programs, the core barrier) equals the host emulation."""
    np = _np()
    try:
        from nki.framework.compiled import StandaloneKernel
    except ImportError:
        pytest.skip("no nki StandaloneKernel")
    if shutil.which("neuronx-cc") is None:
        pytest.skip("neuronx-cc not installed")
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    rec, nmb, a = _k2_args(np, T, 32, case, 16, es)
    d = tempfile.mkdtemp(prefix="prep_birsim_")
    old = {k: os.environ.get(k) for k in ("NEURON_LOGICAL_NC_CONFIG", "NEURON_PLATFORM_TARGET_OVERRIDE")}
    os.environ.update(NEURON_LOGICAL_NC_CONFIG="2", NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
    cwd = os.getcwd()
    os.chdir(d)
    try:
        k = nki.jit(K.PREP_VARIANTS["k2"])._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=True,
                                                        artifacts_dir=d)
        o = k[NPROG](*a)
    finally:
        os.chdir(cwd)
        for k_, v in old.items():
            if v is None:
                os.environ.pop(k_, None)
            else:
                os.environ[k_] = v
        shutil.rmtree(d, ignore_errors=True)
    got = _as_tables(np, o, nmb)
    ref = P.prep_tables_ref(rec, es, 32, world=16, nmb=nmb)
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)
