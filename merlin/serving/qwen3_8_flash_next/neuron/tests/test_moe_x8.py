"""CPU tests of plan 72's FP8 dispatch (ops/moe_prep_nki.py "k1x8", ops/moe_esplit_nki.py "es_dr8").

- The payload (host): `moe_prep.x8_payload_ref` packs each row's E4M3 bytes of x / A and A's fp32 bits as a BF16
  view of H / 2 + 2 columns; `x8_decode` returns them; the bytes are es_dr's x-side quantization (`fp8_dynamic`
  token_scale / q8), a BF16 round trip (what a collective does) keeps them.
- The NKI simulator: K1 v2 writes K1's route records bit for bit and the payload `x8_payload_ref` computes (zero rows,
  large and tiny rows included); es_dr8 on that payload writes es_dr's output bytes on BF16 rows, bit for bit, at the
  esplit tests' routings (uniform, skew, hot, all, padded world 16, none, sparse).
- Lowering (neuronx-cc, trn2 LNC2): K1 v2 and es_dr8 at the served shapes, no DMA with oob skip.
None of this shows the kernels are right on the device: moe_esplit_pd's x8 startup self-test compares them with
K1 / es_dr on every rank.
"""

from __future__ import annotations

import os

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit as TE
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_prep as TP

NPROG = 2
H = M.HIDDEN


def _rows(R, seed=3):
    """BF16 rows with a zero row, a tiny row (A at the bottom of fp32's range), a large row and outliers."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, H, generator=g)
    x[1] = 0
    x[2] *= 1e-30
    x[3] *= 3e4
    x[4, 7] = 900.0
    x[5] = torch.where(torch.rand(H, generator=g) < 0.5, 1e-3, -2.0)
    return x.bfloat16()


# ---------------------------------------------------------------------------------------------------- host
def test_payload_ref_roundtrip():
    x = _rows(256)
    pay = P.x8_payload_ref(x)
    assert pay.dtype == torch.bfloat16 and tuple(pay.shape) == (256, P.x8_cols(H)) == (256, 1282)
    q, A = P.x8_decode(pay, H)
    xf = x.float()
    A_ref, iA = FD.token_scale(xf.abs().amax(-1, keepdim=True))
    assert torch.equal(A, A_ref[:, 0])
    assert torch.equal(q, FD.q8(xf * iA))
    assert bool((q.abs() <= 240).all())
    assert float(A[1]) == 0.0 and bool((q[1] == 0).all())
    # x8pc's x operand: q A = the dequantized row (A a power of two)
    assert float(((q * A[:, None]) - xf).abs().max() / xf.abs().max()) < 0.07
    # a collective moves bytes: the BF16 view through a BF16 copy and a world-concat keeps them
    two = torch.cat([pay, pay.clone()])
    assert torch.equal(two.view(torch.int16)[:256], pay.view(torch.int16))


def test_payload_no_nan_patterns():
    """No payload column is a BF16 NaN / inf pattern (a collective or a cast never canonicalizes it): E4M3 bytes
    of |v| <= 240 have high byte & 0x7F < 0x78, and A = 2^k > 0 or 0."""
    pay = P.x8_payload_ref(_rows(512, seed=8))
    b = pay.view(torch.int16).int() & 0xFFFF
    assert not bool(((b & 0x7F80) == 0x7F80).any())


# ---------------------------------------------------------------------------------------------------- simulator
def _bf(np, t):
    import ml_dtypes

    return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)


@pytest.mark.parametrize("R", [256, 512])
def test_k1x8_simulator(R):
    np = TP._np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    x = _rows(R, seed=R)
    _, gate = TP._router_case(R)
    args = (_bf(np, x), _bf(np, P.gate_t(gate)))
    rec0 = np.asarray(nki.simulate(nki.jit(K.ROUTE_VARIANTS["k1"]))[NPROG](*args), dtype=np.float32)
    rec, pay = nki.simulate(nki.jit(K.ROUTE_VARIANTS["k1x8"]))[NPROG](*args)
    assert np.array_equal(np.asarray(rec, dtype=np.float32).view(np.uint32), rec0.view(np.uint32))
    got = torch.from_numpy(np.asarray(pay).view(np.int16).copy())
    want = P.x8_payload_ref(x).view(torch.int16)
    bad = (got != want).any(1).nonzero().flatten().tolist()
    assert not bad, (bad[:8], len(bad))


def _dr8_case(T, case, world, seed):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K

    w, pc = TE._pc(seed)
    x, tw, tid = TE._case(T, case, seed)
    x[min(5, T - 1)] = 0
    x[min(6, T - 1)] *= 1e3
    tabs, _ = E.esplit_tables(E.local_affinities(tw, tid, TE.ES_T, TE.EL_T), world=world)
    a = (*E.pc_forms(pc), *E.table_args("es_dr", tabs))
    o_dr = TE._sim(K.ESPLIT_VARIANTS["es_dr"], (x, *a))
    o_8 = TE._sim(K.ESPLIT_VARIANTS["es_dr8"], (P.x8_payload_ref(x), *a))
    return o_dr, o_8, x, tw, tid, pc


@pytest.mark.parametrize("T,case,world", [(256, "uniform", 1), (512, "skew", 1), (512, "hot", 1), (256, "all", 1),
                                          (512, "padded", 16), (256, "none", 1), (256, "sparse3", 1)])
def test_es_dr8_simulator(T, case, world):
    """es_dr8 on the payload == es_dr on the BF16 rows, every output byte (out and the stage)."""
    o_dr, o_8, x, tw, tid, pc = _dr8_case(T, case, world, T + 61)
    assert o_8[0].shape == o_dr[0].shape == (T + NPROG * 128, H)
    assert torch.equal(o_8[0].view(torch.int32), o_dr[0].view(torch.int32))
    got = E.routed_rows(o_8[0], T, world)
    ref = E.routed_pc_reference(x, tw, tid, pc, TE.ES_T, "dr8")
    if bool((ref.norm(dim=1) > 0).any()):
        assert TE._rel(got, ref.bfloat16()) < 5e-3


K2_CASES = [(256, 32, "none", 1, 16), (512, 32, "all", 1, 16), (1024, 32, "skew", 16, 16), (2048, 32, "hot", 16, 0),
            (4096, 8, "uniform", 16, 16), (8192, 32, "uniform", 16, 256), (8192, 32, "all", 16, 480),
            (8192, 32, "skew", 16, 64), (8192, 32, "hot", 16, 96)]


@pytest.mark.parametrize("T,EL,case,world,es", K2_CASES)
def test_k2v2_simulator(T, EL, case, world, es):
    """K2 v2's tables == prep_tables_ref (== K2's), every byte; its M half-lists == K2's."""
    np = TP._np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    rec, nmb, a = TP._k2_args(np, T, EL, case, world, es)
    got = TP._as_tables(np, nki.simulate(nki.jit(K.PREP_VARIANTS["k2v2"]))[NPROG](*a), nmb)
    ref, aux = P.prep_tables_ref(rec, es, EL, world=world, nmb=nmb, aux=True)
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)
    LHW = T // NPROG + 2 * 256
    m0, m1 = EL * NPROG * LHW, 2 * EL * NPROG * LHW  # the M lists' half-list rows (K2's layout, pads included)
    assert torch.equal(got["LH"].flatten().long()[m0:m1], aux["LH"][m0:m1])


def test_k2v2_dead_tail_simulator():
    """The self-test's form: a text-like router's records with a dead tail (weights 0: moe_live 0 rows)."""
    np = TP._np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    T, EL, es = 2048, 32, 32
    x, gate = TP._router_case(T, seed=4)
    tw, tid, _ = M.IMPLS["moe_router"]["torch_topk_first"](x.float(), gate.float())
    tw = tw.float() * (torch.arange(T) < T // 4 + 17).float()[:, None]
    rec = P.pack_records(tw, tid)
    _, st = E.esplit_tables(E.local_affinities(tw, tid, es, EL), world=16)
    L = P.layout(T, EL, 16, st["stage_nmb"])
    sdim, wd = P.shape_args(L)
    a = [rec.numpy(), np.array([[es]], np.int32), sdim.numpy(), wd.numpy()]
    got = TP._as_tables(np, nki.simulate(nki.jit(K.PREP_VARIANTS["k2v2"]))[NPROG](*a), st["stage_nmb"])
    ref = P.prep_tables_ref(rec, es, EL, world=16, nmb=st["stage_nmb"])
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)


@pytest.mark.parametrize("variant", ["k2v2_t"])
def test_k2v2_delay_simulator(variant):
    """k2v2 with program 0's count row delayed (the self-test's skew check, a short skew here): the same tables."""
    np = TP._np()
    import nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    rec, nmb, a = TP._k2_args(np, 1024, 32, "skew", 16, 16)
    got = TP._as_tables(np, nki.simulate(nki.jit(K._prep_variant(variant, v2=True, delay=8)))[NPROG](*a), nmb)
    ref = P.prep_tables_ref(rec, 16, 32, world=16, nmb=nmb)
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)


# ---------------------------------------------------------------------------------------------------- lowering
def test_lowering_k1x8(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    x, gate = TP._router_case(512)
    counts, mlir = TP._lower(K.ROUTE_VARIANTS["k1x8"], [_bf(np, x), _bf(np, P.gate_t(gate))], tmp_path,
                             monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0, "a DMA lowered with oob skip"
    assert counts["nc00"].get("MATMUL", 0) == TP.K1_TILES[512] * 40, counts


def test_lowering_k2v2(tmp_path, monkeypatch):
    """K2 v2 at T = 8192, E_L = 32: no oob-skip DMA; MATMUL = phase A's 4 + the 32 count matmuls + the M groups' 4 x 32
    shifted transposes + 2 x 4 position matmuls (8 c a matmul, along c and along q) + 2 families x 2 parts x 32
    one-hot matmuls."""
    np = pytest.importorskip("numpy")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    _, _, a = TP._k2_args(np, 8192, 32, "uniform", 16, 256, nmb=264)
    counts, mlir = TP._lower(K.PREP_VARIANTS["k2v2"], a, tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0, "a DMA lowered with oob skip"
    for nc in ("nc00", "nc01"):
        assert counts[nc].get("MATMUL", 0) == 4 + 32 + 128 + 8 + 128, counts


def test_lowering_es_dr8(tmp_path, monkeypatch):
    """es_dr8 at the served shape (T = 8192, E_L = 32): compiles, es_dr's MATMUL count, no oob-skip DMA."""
    np = pytest.importorskip("numpy")
    import ml_dtypes

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K

    a = TE._j1_args(np, "es_dr")
    a[0] = np.zeros((8192, P.x8_cols(H)), ml_dtypes.bfloat16)
    counts, mlir = TE._lower(K.ESPLIT_VARIANTS["es_dr8"], TE._trn_fp8(np, a), tmp_path, monkeypatch)
    assert mlir.count("oob_is_err=true") > 0 and mlir.count("oob_is_err=false") == 0, "a DMA lowered with oob skip"
    assert counts.get("MATMUL", 0) == TE.NEFF_MATMULS["es_dr"], counts
    assert counts.get("DRAIN", 0) == TE.BLOCK_DRAINS["es_dr"], counts  # one basic block per trip, as es_dr
    assert counts.get("PSEUDO_TENSOR_LOAD", 0) == 87, counts  # es_dr's loads (the payload rows in place of x's)


# ---------------------------------------------------------------------------------------------------- BIRSim
# The compiled NEFF (trn2 LNC2) in BIRSim: both programs and their core barriers, in lockstep (unequal per-program
# trip counts fail as NCC_ISIM264, test_moe_esplit's j207 cases).
@pytest.mark.parametrize("T,case,es,v", [(1024, "skew", 16, "k2v2"), (8192, "hot", 64, "k2v2"),
                                         (8192, "uniform", 256, "k2v2"), (8192, "skew", 64, "k2v2"),
                                         (8192, "all", 480, "k2v2"), (2048, "none", 16, "k2v2"),
                                         (8192, "hot", 64, "k2v2_d")])
def test_k2v2_birsim(T, case, es, v):
    """K2 v2's NEFF in BIRSim == prep_tables_ref (== K2's), every table. (This caught what the NKI simulator did not:
    two matmuls accumulating into one slice of a PSUM tile beside other slices' groups lost the overwrite term.)"""
    np = TP._np()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    rec, nmb, a = TP._k2_args(np, T, 32, case, 16, es)
    got = TP._as_tables(np, TE._birsim(K.PREP_VARIANTS[v], a), nmb)
    ref = P.prep_tables_ref(rec, es, 32, world=16, nmb=nmb)
    assert all(v is None for v in P.tables_equal(got, ref).values()), P.tables_equal(got, ref)


@pytest.mark.parametrize("T,case", [(256, "uniform"), (512, "skew"), (512, "hot")])
def test_es_dr8_birsim(T, case):
    """es_dr8's NEFF in BIRSim == es_dr's NEFF in BIRSim (the BF16 rows; same tables), every output byte; skew / hot:
    the programs' own schedules differ (lockstep cases). (BIRSim and the NKI simulator differ in a few rows of es_dr
    itself at skew / hot: the compiled NEFFs are what must agree.)"""
    np = TP._np()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_nki as K

    _, _, x, tw, tid, pc = _dr8_case(T, case, 1, T + 61)
    tabs, _ = E.esplit_tables(E.local_affinities(tw, tid, TE.ES_T, TE.EL_T), world=1)
    rest = (*E.pc_forms(pc), *E.table_args("es_dr", tabs))
    outs = []
    for v, x_ in (("es_dr8", P.x8_payload_ref(x)), ("es_dr", x)):
        _, a = TE._np_args((x_, *rest))
        outs.append(torch.from_numpy(np.asarray(TE._birsim(K.ESPLIT_VARIANTS[v], TE._trn_fp8(np, a))[0],
                                                dtype=np.float32)))
    assert torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32))
    ref = E.routed_pc_reference(x, tw, tid, pc, TE.ES_T, "dr8")
    assert TE._rel(outs[0][:T], ref.bfloat16()) < 5e-3


def test_k1x8_birsim():
    np = TP._np()
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep_nki as K

    x = _rows(512, seed=512)
    _, gate = TP._router_case(512)
    rec, pay = TE._birsim(K.ROUTE_VARIANTS["k1x8"], [_bf(np, x), _bf(np, P.gate_t(gate))])
    got = torch.from_numpy(np.asarray(pay).view(np.int16).copy())
    assert torch.equal(got, P.x8_payload_ref(x).view(torch.int16))


# ---------------------------------------------------------------------------------------------------- the arm (CPU)
def test_after_records_bitwise():
    """The payload made to follow the records' gather keeps every byte (negative-zero / denormal BF16 patterns too)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A

    pay = P.x8_payload_ref(_rows(256, seed=5))
    pay.view(torch.int16)[0, :4] = torch.tensor([-32768, 1, -32767, 0x7F7F], dtype=torch.int16)
    tw, tid = torch.rand(512, 10), torch.randint(0, 512, (512, 10))
    tid[0, 0] = 0  # id 0.0: sign bit 0
    rec = P.pack_records(tw, tid)
    out = A.after_records(pay, rec)
    assert out.dtype == torch.bfloat16 and torch.equal(out.view(torch.int16), pay.view(torch.int16))


def _x8_ecfg(impl):
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit_pd as TPD

    e = TPD._ecfg()
    e.impls["moe_routed"] = impl
    return e


X8_ARM = ["moe_router", "all_gather", "all_gather", "moe_map", "moe_experts", "reduce_scatter", "moe_shared",
          "moe_epilogue"]


def test_x8_stages_take_a_region_of_their_own():
    """IMPL8's block: K1 v2, the records' gather, the payload's gather (after the records'), K2 v2, es_dr8, the
    reduce-scatter; one region per layer at "layer" granularity (one layer's three kernels: K1 v2 / K2 v2 / es_dr8
    replace K1 / K2 / es_dr one for one), one template; refused at "step"."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as PG
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit_pd as TPD

    e = _x8_ecfg(A.IMPL8)
    assert A.uses(e) and A.uses_x8(e) and not A.uses_x8(_x8_ecfg(A.IMPL))
    b = PG._Builder(e, TPD.CFG, "prefill")
    b.moe_prefill("L0", 0, 1)
    b.moe_prefill("L1", 1, 1)
    assert [s.kind for s in b.st] == X8_ARM * 2
    names = [s.name for s in b.st[:6]]
    assert names == [f"L0.moe.{k}" for k in ("router", "rec_ag", "ag", "map", "experts", "rs")], names
    st = {s.name: s for s in b.st}
    assert "L0.moe.rec_g" in st["L0.moe.ag"].reads and "L0.moe.rows8" in st["L0.moe.experts"].reads
    assert "L0.moe.rows8" not in st["L0.moe.map"].reads  # K2 v2 needs only the records
    regs = PG.group_regions(b.st, "layer", final_outputs=("L0.my", "L1.my"))
    assert [len(r.stages) for r in regs] == [len(X8_ARM)] * 2 and regs[0].sig == regs[1].sig
    assert sum(s.kind in ("moe_router", "moe_map", "moe_experts") for s in regs[0].stages) == 3
    A.check_regions(regs)
    with pytest.raises(ValueError, match="esplit kernels"):
        A.check_regions(PG.group_regions(b.st, "step", final_outputs=("L1.my",)))


def test_x8_world_block_threads_bitwise(monkeypatch):
    """8 ranks in threads, program stages as the engine runs them: IMPL8's block (K1 v2 = the XLA router's records +
    x8_payload_ref; K2 v2 = the records passed through; es_dr8 = the x8pc emulation on the gathered payload's
    decoded rows) == IMPL's block (es_dr = the same emulation on x8_payload_ref of its gathered BF16 rows), each
    rank's {L}.my bit for bit; the gathered payload == x8_payload_ref of the gathered rows."""
    import threading

    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as PG
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit_pd as TPD
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_prefill_seq_parallel import Group

    W, S, T, EL, Hs = TPD.WORLD, TPD.S, TPD.T, TPD.EL, TPD.H
    gate = TPD._gate()
    ws = [TPD._rank_weights(r, gate) for r in range(W)]
    wpc_of = {r * EL: ws[r][1] for r in range(W)}

    def emu(q, Asc, tabs, w):  # the rank's routed experts from the decoded payload (q, A): x = q A exactly
        tw, tid = P.unpack_records(tabs[0])
        es = int(w["f_e0"].reshape(-1)[0])
        y = E.routed_pc_reference((q * Asc[:, None]).to(torch.bfloat16), tw, tid, wpc_of[es], es).to(torch.bfloat16)
        out = torch.full((T + 2 * 128, Hs), 7.0, dtype=torch.bfloat16)
        out[E.out_rows(torch.arange(T), T, W)] = y
        return out

    def route(x_own, w):
        tw, tid, _ = TPD._router(x_own, w["f_gate_t"].t())
        return P.pack_records(tw, tid)

    monkeypatch.setattr(A, "route", route)
    monkeypatch.setattr(A, "route8", lambda x_own, w: (route(x_own, w), P.x8_payload_ref(x_own)))
    monkeypatch.setattr(A, "tables", lambda rec, w, world, variant="k2": (rec,) + tuple(torch.zeros(1) for _ in range(6)))
    monkeypatch.setattr(A, "experts", lambda rows, w, tabs: emu(*P.x8_decode(P.x8_payload_ref(rows), Hs), tabs, w))
    monkeypatch.setattr(A, "experts8", lambda rows8, w, tabs: emu(*P.x8_decode(rows8, Hs), tabs, w))

    x = torch.randn(T, Hs, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    x[3] = 0
    live = torch.ones(T)
    live[T - S:] = 0.0
    outs = {}
    for impl in (A.IMPL, A.IMPL8):
        world = Group(range(W))
        tls = threading.local()
        monkeypatch.setattr(PG, "_all_gather", lambda t, scope="tp": world.all_gather(tls.rank, t))
        monkeypatch.setattr(PG, "_reduce_scatter", lambda t, scope="world": world.reduce_scatter(tls.rank, t))
        b = PG._Builder(_x8_ecfg(impl), TPD.CFG, "prefill")
        b.moe_prefill("L0", 0, 1)
        out, errs = {}, []

        def rank_main(r):
            tls.rank = r
            try:
                env = {"L0.mx": x[r * S:(r + 1) * S].clone(), "w.L0.moe": ws[r][0], "moe_live": live.clone(),
                       "positions": torch.arange(S * TPD.TP), "tp_rank": torch.tensor([r % TPD.TP])}
                for s in b.st:
                    assert all(k in env for k in s.reads), (s.name, [k for k in s.reads if k not in env])
                    s.fn(env)
                    assert all(k in env for k in s.writes), s.name
                out[r] = env
            except Exception as e:  # noqa: BLE001 - reported below
                errs.append((r, repr(e)))
                world.bar.abort()

        th = [threading.Thread(target=rank_main, args=(r,)) for r in range(W)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        assert not errs, (impl, errs)
        outs[impl] = out
    for r in range(W):
        assert torch.equal(outs[A.IMPL8][r]["L0.my"].view(torch.int16), outs[A.IMPL][r]["L0.my"].view(torch.int16)), r
        assert torch.equal(outs[A.IMPL8][r]["L0.moe.rows8"].view(torch.int16), P.x8_payload_ref(x).view(torch.int16))
        assert torch.equal(outs[A.IMPL8][r]["L0.moe.rec"], outs[A.IMPL][r]["L0.moe.rec"])
    assert float(outs[A.IMPL8][0]["L0.my"].float().abs().mean()) > 0


@pytest.mark.parametrize("bad", [None, "k1x8", "k2v2", "es_dr8", "layer8"])
def test_self_test_x8_glue(monkeypatch, bad):
    """world 1, T 256: the kernels and compile stood in (bitwise consistent); bad: one piece off by one bit -> the
    self-test raises naming that check (a bad K1 v2 payload also fails the block check; every rank agrees through
    the all-reduce)."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_esplit_pd as TPD
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts

    Tw, EL, Hs = 256, TPD.EL, TPD.H
    gate = TPD._gate()
    w, wpc = TPD._rank_weights(0, gate)
    m = _fp8_experts(EL, Hs, TPD.I, seed=100)
    monkeypatch.setattr(decode_pd, "_HOST_TEST", dict(wpc=wpc, ref={k: m[k] for k in decode_pd.DROP_KEYS},
                                                      gate=gate, es=0))
    monkeypatch.setattr(rt, "compile", lambda fn, **kw: lambda *a: TPD._device_out(fn(*a)))

    def flip(t):
        t = t.clone()
        t.view(torch.int16 if t.element_size() == 2 else torch.int32).view(-1)[0] ^= 1
        return t

    def route(x_own, w_):
        tw, tid, _ = TPD._router(x_own, gate)
        return P.pack_records(tw, tid)

    def route8(x_own, w_):
        pay = P.x8_payload_ref(x_own)
        return route(x_own, w_), (flip(pay) if bad == "k1x8" else pay)

    def tables(rec, w_, world, variant="k2"):
        ref = P.prep_tables_ref(rec, 0, EL, world, A.nmb(rec.shape[0], EL))
        o = tuple(ref[n] for n in A.TABLES)
        return (flip(o[0]),) + o[1:] if (bad == "k2v2" and variant == A.X8_PREP) else o

    def emu(q, Asc, tabs):
        return torch.cat([(q * Asc[:, None]).to(torch.bfloat16)[:, :Hs], torch.zeros(256, Hs, dtype=torch.bfloat16)])

    monkeypatch.setattr(A, "route", route)
    monkeypatch.setattr(A, "route8", route8)
    monkeypatch.setattr(A, "tables", tables)
    monkeypatch.setattr(A, "experts", lambda rows, w_, tabs: emu(*P.x8_decode(P.x8_payload_ref(rows), Hs), tabs))
    calls = []

    def experts8(rows8, w_, tabs):
        calls.append(rows8.shape[0])
        y = emu(*P.x8_decode(rows8, Hs), tabs)
        return flip(y) if (bad == "es_dr8" or (bad == "layer8" and len(calls) > 1)) else y

    monkeypatch.setattr(A, "experts8", experts8)
    ident = lambda t: t  # noqa: E731
    run = lambda: A.self_test_x8(w, "cpu", 1, 0, Tw, ag=ident, rs=ident, ar=ident, log=lambda m_: None)  # noqa: E731
    if bad is None:
        res = run()
        assert res["fails"] == [] and res["k1x8"]["pay_rows_differ"] == 0 and res["es_dr8"]["out_rows_differ"] == 0
        assert [r["vs_k2"] for r in res["k2v2"]] == [{}, {}] and res["layer8"]["rows_differ"] == 0
        assert res["layer8"]["skew_rows_differ"] == 0
        return
    with pytest.raises(RuntimeError, match=r"self-test failed on \d check") as ei:
        run()
    assert f"'{bad}': {{'error'" in str(ei.value) or (bad == "k2v2" and "K2 v2 vs K2" in str(ei.value)), str(ei.value)
