"""CPU: the PD prefill engine's routed arm "fp8_esplit_pd" (ops/moe_esplit_pd.py; plan 55) in program.py's world
block, with its three kernels stood in on the host.

1. Stages and regions: the arm's block (all-gather, K1 router, the records' all-gather, K2 map, es_dr experts,
   reduce-scatter, then the own-row shared expert and epilogue) takes a segment of its own, so at "layer" granularity
   each layer's block is one region holding one layer's kernels (`check_regions`); a region with two layers' kernels
   (e.g. "step") is refused.
2. The world block over 8 ranks in threads (program stages as the engine runs them, thread collectives): K1 = the
   XLA router's records, K2 = a pass-through of the gathered records, es_dr = the x8pc host emulation of the rank's
   experts written in the chunk-tail layout with junk in the tail rows. Each rank's `{L}.my` equals the reference
   (every rank's BF16 partial of the gathered rows, summed in rank order, the rank's rows, + its own-row shared expert)
   bit for bit; rows with moe_live 0.0 get no routed output.
3. The engine-start self-test's glue (world 1, kernels and compile stubbed): passes on consistent stand-ins, raises on
   a layer check off by more than LAYER_TOL.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as A
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as MP
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_active_fp8 import _fp8_experts
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_prefill_seq_parallel import Group

CFG = SimpleNamespace(hidden_size=256, hc_count=4, rms_norm_eps=1e-6)
WORLD, TP, EL, H, I, IS, S = 8, 4, 8, 256, 128, 128, 32
T = WORLD * S
BF = torch.bfloat16
ARM = ["all_gather", "moe_router", "all_gather", "moe_map", "moe_experts", "reduce_scatter", "moe_shared",
       "moe_epilogue"]


def _ecfg(gran="layer"):
    return EngineConfig(layers=(0, 1), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                        tp_collective="reduce_scatter_all_gather", prefill_buckets=(S * TP,),
                        context_buckets=(2048,), granularity=gran,
                        impls=dict(DEFAULT_IMPLS, moe_routed=A.IMPL, moe_shared="torch_own"))


def _gate():
    g = torch.randn(M.N_EXPERTS, H, generator=torch.Generator().manual_seed(12)).to(BF)
    g[:WORLD * EL] *= 4  # most rows routed to the 8 ranks' experts
    return g


def _rank_weights(rank, gate):
    """One rank's arm weights as weights.py loads them (decode_pd.fused_device_weights on the host): f_* operands,
    the router gate, the shared expert; plus its x8pc host forms for the emulation."""
    m = _fp8_experts(EL, H, I, seed=100 + rank)
    g = torch.Generator().manual_seed(13)  # the shared expert: the same on every rank (replicated)
    m.update(gate=gate, expert_start=rank * EL, sh_gate=(torch.randn(H, IS, generator=g) / H ** 0.5).to(BF),
             sh_up=(torch.randn(H, IS, generator=g) / H ** 0.5).to(BF),
             sh_down=(torch.randn(IS, H, generator=g) / IS ** 0.5).to(BF),
             sh_gate_w=torch.randn(1, H, generator=g).to(BF))
    h = decode_pd.fused_host_operands(m)
    w = {k: v for k, v in m.items() if k not in decode_pd.DROP_KEYS}
    w.update({f"f_{k}": v for k, v in h["op"].items()})
    return w, h["wpc"]


def _router(x, gate):
    return M.IMPLS["moe_router"]["torch_topk_first"](x, gate)


def test_arm_registered_and_moe_block_refuses():
    assert A.uses(SimpleNamespace(impls={"moe_routed": A.IMPL}))
    fn = M.IMPLS["routed_experts"][A.IMPL]
    assert fn.esplit_pd and fn.fp8_native
    with pytest.raises(NotImplementedError):
        fn(torch.zeros(4, H), torch.zeros(4, 10), torch.zeros(4, 10, dtype=torch.long), {})
    assert A.nmb(8192, 32) == 264  # the stage's skewed bucket at PD_PREFILL_4C (T 8192, E_L 32)
    A.check_layout(8192, 16, 32)
    with pytest.raises(Exception):
        A.check_layout(8192 + 256, 16, 32)


def test_stages_take_a_region_of_their_own():
    b = P._Builder(_ecfg(), CFG, "prefill")
    assert b.rsag and b.moe_own and not b.moe_split
    assert b.moe_prefill("L0", 0, 1) == 2 and b.moe_prefill("L1", 1, 1) == 2
    assert [s.kind for s in b.st] == ARM * 2
    assert {s.seg for s in b.st} == {2}
    regs = P.group_regions(b.st, "layer", final_outputs=("L0.my", "L1.my"))
    assert [len(r.stages) for r in regs] == [len(ARM)] * 2
    assert sum(s.kind in ("moe_router", "moe_map", "moe_experts") for s in regs[0].stages) == 3
    assert regs[0].sig == regs[1].sig  # one compiled template for every layer's block
    assert "L0.my" in regs[0].outputs and not any(".es_" in o for o in regs[0].outputs)
    A.check_regions(regs)
    with pytest.raises(ValueError, match="esplit kernels"):
        A.check_regions(P.group_regions(b.st, "step", final_outputs=("L1.my",)))


def _stub_kernels(monkeypatch, wpc_of):
    """K1: the XLA router's records; K2: the gathered records passed through (+ six dummies); es_dr: the rank's x8pc
    emulation on the routes the records carry, in the chunk-tail layout of the world, junk 7.0 in the tail rows."""
    def route(x_own, w):
        tw, tid, _ = _router(x_own, w["f_gate_t"].t())
        return MP.pack_records(tw, tid)

    def tables(rec, w, world):
        assert world == WORLD and rec.shape == (T, 20)
        return (rec,) + tuple(torch.zeros(1) for _ in range(6))

    def experts(rows, w, tabs):
        tw, tid = MP.unpack_records(tabs[0])
        es = int(w["f_e0"].reshape(-1)[0])
        y = E.routed_pc_reference(rows, tw, tid, wpc_of[es], es).to(BF)
        out = torch.full((T + 2 * 128, H), 7.0, dtype=BF)
        out[E.out_rows(torch.arange(T), T, WORLD)] = y
        return out

    monkeypatch.setattr(A, "route", route)
    monkeypatch.setattr(A, "tables", tables)
    monkeypatch.setattr(A, "experts", experts)


def test_world_block_threads_match_reference(monkeypatch):
    gate = _gate()
    ws = [_rank_weights(r, gate) for r in range(WORLD)]
    _stub_kernels(monkeypatch, {r * EL: ws[r][1] for r in range(WORLD)})
    g = torch.Generator().manual_seed(5)
    x = torch.randn(T, H, generator=g).to(BF)
    live = torch.ones(T)
    live[T - 3 * S // 2:] = 0.0  # the last group's rows and half the one before: idle / a pad tail

    world = Group(range(WORLD))
    tls = threading.local()
    monkeypatch.setattr(P, "_all_gather", lambda t, scope="tp": world.all_gather(tls.rank, t))
    monkeypatch.setattr(P, "_reduce_scatter", lambda t, scope="world": world.reduce_scatter(tls.rank, t))
    b = P._Builder(_ecfg(), CFG, "prefill")
    b.moe_prefill("L0", 0, 1)
    out, errs = {}, []

    def rank_main(r):
        tls.rank = r
        try:
            env = {"L0.mx": x[r * S:(r + 1) * S].clone(), "w.L0.moe": ws[r][0], "moe_live": live.clone(),
                   "positions": torch.arange(S * TP), "tp_rank": torch.tensor([r % TP])}
            for s in b.st:
                assert all(k in env for k in s.reads), (s.name, [k for k in s.reads if k not in env])
                s.fn(env)
                assert all(k in env for k in s.writes), s.name
            out[r] = env
        except Exception as e:  # noqa: BLE001 - reported below
            errs.append((r, repr(e)))
            world.bar.abort()

    th = [threading.Thread(target=rank_main, args=(r,)) for r in range(WORLD)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errs, errs

    tw, tid, _ = _router(x, gate)
    tw = tw * live[:, None]
    parts = [E.routed_pc_reference(x, tw, tid, ws[r][1], r * EL).to(BF) for r in range(WORLD)]
    routed = parts[0].clone()
    for p in parts[1:]:
        routed = routed + p
    sh = M.IMPLS["shared_expert"]["torch_own"]
    for r in range(WORLD):
        rows = slice(r * S, (r + 1) * S)
        w = ws[r][0]
        assert out[r]["L0.my_r"].shape == (S, H)
        assert torch.equal(out[r]["L0.my_r"], routed[rows]), r
        s_ = sh(x[rows], w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"])
        assert torch.equal(out[r]["L0.my"], (routed[rows].float() + s_.float()).to(BF)), r
        assert torch.equal(out[r]["L0.moe.rec"][:, 10:], (MP.pack_records(*_router(x, gate)[:2])[:, 10:]
                                                         * live[:, None]))
    dead = (live == 0).nonzero().flatten()
    assert len(dead) and float(routed[dead].float().abs().max()) == 0.0
    assert float(routed.float().abs().mean()) > 0


class _DevTensor:
    """A compiled region's output as the host sees it: only .cpu() (j245: an eager .float() of a device tensor raised
    on the device)."""

    def __init__(self, t):
        self._t = t

    def cpu(self):
        return self._t


def _device_out(o):
    return _DevTensor(o) if isinstance(o, torch.Tensor) else tuple(_device_out(x) for x in o)


@pytest.mark.parametrize("off", [0.0, 0.2])
def test_self_test_glue(monkeypatch, off):
    """world 1, T 256: K1 / K2 / es_dr / the arm and fp8_ws_dq's layer stood in; the k1 / k2 / layer comparisons and
    the failure agreement run as on the device. off: the base layer's relative offset (0.2 > LAYER_TOL fails)."""
    pytest.importorskip("libtorch_neuronx_lite")
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as WS

    Tw = 256
    gate = _gate()
    w, wpc = _rank_weights(0, gate)
    m = _fp8_experts(EL, H, I, seed=100)
    monkeypatch.setattr(decode_pd, "_HOST_TEST", dict(wpc=wpc, ref={k: m[k] for k in decode_pd.DROP_KEYS},
                                                      gate=gate, es=0))
    monkeypatch.setattr(rt, "compile", lambda fn, **kw: lambda *a: _device_out(fn(*a)))
    monkeypatch.setattr(MP, "route_records", lambda x, gt, variant="k1": MP.pack_records(*_router(x, gt.t())[:2]))

    preps = []

    def prep(rec, e0, sdim, wd, variant="k2"):
        preps.append(variant)
        ref = MP.prep_tables_ref(rec, int(e0.reshape(-1)[0]), EL, 1, sdim.shape[1])
        return dict(ref, LH=torch.zeros(1), sdim=sdim)

    monkeypatch.setattr(MP, "prep_tables", prep)
    es_calls = []
    monkeypatch.setattr(E, "es_self_test", lambda *a, **k: es_calls.append(k) or [
        dict(T=Tw, case="uniform", rel=1e-3, row_rel_max=1e-2, rel_fp32=0.05)])

    def emu(rows, gate_):
        tw, tid, _ = _router(rows, gate_)
        return E.routed_pc_reference(rows, tw, tid, wpc, 0).to(BF)

    monkeypatch.setattr(A, "experts",
                        lambda rows, w_, tabs: torch.cat([emu(rows, gate), torch.zeros(256, H, dtype=BF)]))
    monkeypatch.setattr(WS, "routed_fp8_ws_dq", lambda rows, tw, tid, w_, wd, es: emu(rows, gate) * (1 + off))
    ident = lambda t: t  # noqa: E731
    run = lambda: A.self_test(w, "cpu", 1, 0, Tw, ag=ident, rs=ident, ar=ident, log=lambda m_: None)  # noqa: E731
    if off > A.LAYER_TOL:
        with pytest.raises(RuntimeError, match="self-test failed on 1 check"):
            run()
        return
    res = run()
    assert res["fails"] == [] and res["k2"]["tables_differ"] == {} and res["k1"]["non_tie"] == 0
    assert res["layer"]["rel"] == 0.0 and res["layer"]["rows"] == Tw and res["nmb"] == A.nmb(Tw, EL)
    assert A.SKEW_SELF_TEST and res["layer"]["skew_bitwise"] is True and preps.count("k2_d") == 1  # plan 62
    assert es_calls[0]["tol_emul"] == A.ES_TOL and es_calls[0]["row_tol_emul"] == A.ES_ROW_TOL


def test_self_test_skew_mismatch_fails(monkeypatch):
    """Plan 62: a skewed K2 ("k2_d") whose block differs from the served one fails the self-test (the skew check)."""
    pytest.importorskip("libtorch_neuronx_lite")
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as WS

    Tw = 256
    gate = _gate()
    w, wpc = _rank_weights(0, gate)
    m = _fp8_experts(EL, H, I, seed=100)
    monkeypatch.setattr(decode_pd, "_HOST_TEST", dict(wpc=wpc, ref={k: m[k] for k in decode_pd.DROP_KEYS},
                                                      gate=gate, es=0))
    monkeypatch.setattr(rt, "compile", lambda fn, **kw: lambda *a: _device_out(fn(*a)))
    monkeypatch.setattr(MP, "route_records", lambda x, gt, variant="k1": MP.pack_records(*_router(x, gt.t())[:2]))

    last = []

    def prep(rec, e0, sdim, wd, variant="k2"):
        last.append(variant)
        return dict(MP.prep_tables_ref(rec, int(e0.reshape(-1)[0]), EL, 1, sdim.shape[1]), LH=torch.zeros(1),
                    sdim=sdim)

    monkeypatch.setattr(MP, "prep_tables", prep)
    monkeypatch.setattr(E, "es_self_test", lambda *a, **k: [
        dict(T=Tw, case="uniform", rel=1e-3, row_rel_max=1e-2, rel_fp32=0.05)])

    def emu(rows, gate_):
        tw, tid, _ = _router(rows, gate_)
        return E.routed_pc_reference(rows, tw, tid, wpc, 0).to(BF)

    def experts(rows, w_, tabs):  # the skewed K2's tables read stale: other rows
        y = torch.cat([emu(rows, gate), torch.zeros(256, H, dtype=BF)])
        return y * 2 if last[-1] == "k2_d" else y

    monkeypatch.setattr(A, "experts", experts)
    monkeypatch.setattr(WS, "routed_fp8_ws_dq", lambda rows, tw, tid, w_, wd, es: emu(rows, gate))
    ident = lambda t: t  # noqa: E731
    with pytest.raises(RuntimeError, match="self-test failed on 1 check"):
        A.self_test(w, "cpu", 1, 0, Tw, ag=ident, rs=ident, ar=ident, log=lambda m_: None)


def test_served_profiles_group_one_block_per_region(tmp_path):
    """PD_PREFILL_4C and the served pools' PD_PREFILL_4C_MTP, which serve the arm (the checkpoint's config, no weights):
    the window prefill and the MTP window step at "layer" granularity hold every MoE block in a region of its own (one
    layer's three kernels), all of one template; the step before the arm (fp8_ws_dq) had the same layers' stages."""
    import json

    from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as SC
    from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_granularity import _weights

    (tmp_path / "config.json").write_text(json.dumps({"text_config": SC.TEXT_CONFIG}))
    cfg = TextConfig.from_model_dir(tmp_path)
    for prof, phases in (("PD_PREFILL_4C", ("prefill",)), ("PD_PREFILL_4C_MTP", ("prefill", "mtp_prefill"))):
        kw = PROFILES[prof].engine_kwargs()
        on = EngineConfig(**kw)  # served since plan 57's Job D
        off = EngineConfig(**dict(kw, impls=dict(kw["impls"], moe_routed="fp8_ws_dq")))  # the step before the arm
        assert on.impls["moe_routed"] == A.IMPL and A.uses(on) and not A.uses(off), prof
        for ph in phases:
            w = _weights(cfg)
            if ph == "mtp_prefill":
                w["mtp"] = {"kind": "qsa"}
            st_on, st_off = P.build_stages(on, cfg, w, ph, 1), P.build_stages(off, cfg, w, ph, 1)
            regs = P.group_regions(st_on, on.granularity_for(ph), ("next_ids",))
            A.check_regions(regs)
            moe = [r for r in regs if any(s.kind == "moe_experts" for s in r.stages)]
            n_moe = sum(s.kind == "moe_block" for s in st_off)
            assert len(moe) == n_moe > 0, (prof, ph, len(moe), n_moe)
            # the block's stages, then at most a flushed HC combine (no fused next-layer mix: L0 before L1's PLE)
            kinds = {tuple(s.kind for s in r.stages) for r in moe}
            assert all(k[:len(ARM)] == tuple(ARM) and set(k[len(ARM):]) <= {"hc_combine"} for k in kinds), kinds
            assert len({r.sig for r in moe}) <= 3, (prof, ph)
            assert {s.name.split(".")[0] for s in st_on} == {s.name.split(".")[0] for s in st_off}
