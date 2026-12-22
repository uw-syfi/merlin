"""CPU tests of plan 86 stage 2: the v2g decode MoE block in the engine (moe_routed "fused_decode_v2g",
ops/moe_decode_v2g.py; the kernel's own tests: tests/test_moe_decode_v2g.py).

Host:
  - the in-graph fill index (`fill_index_dev`) is decode_pd.fill_sources on every live pattern;
  - the impl helpers and profile PD_DECODE_8C_B16_V2G: PD_DECODE_8C_B16 except the decode MoE; the deployments keep
    their pools;
  - `fused_device_weights(v2g=True)`: the shared slice in the kernel's layout, the host copy for the self-test;
  - `fused_moe_block` routed "fused_v2g": ONE launch of instance `tag` with the fill index, the f_* operands and the
    slice (a host stand-in of the kernel gives bitwise the v2 block);
  - `fused_self_test(v2=True, v2g=True)` on host stand-ins of the kernels: every case (random rows with garbage
    padding, crafted hot / hot2 / fallback rows taking the trips they are for, no live row) and the in-region form
    pass, and a wrong fill, a wrong schedule row or a launch off its single launch fails, naming the case;
  - the bench's p86 summary (--main-b 16, --v2-control).
NKI simulator: the engine hook with the served entry simulated (its fill index built by fill_index_dev) against the
same entry on the host fill index (bitwise) and against S0 (the v2 block); the v2g self-test itself as the engine runs
it, every kernel simulated on the v2 layout: the served pair, the check build and the control pair (crafted hot / hot2
/ fallback rows coverage on the check build's own schedule rows)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.tests.test_pd_decode import DP, MF, PROFILES, _fake_rank, _layer, \
    _v2_fake
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3
from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_decode_fused import _sim_ready

GROUPS = 8


def _live(T, pattern):
    N = T // GROUPS
    live = torch.zeros(T)
    for g, k in enumerate(pattern):
        live[g * N:g * N + min(k, N)] = 1.0
    return live


@pytest.mark.parametrize("T", [64, 128, 192, 384])
def test_fill_index_dev_is_fill_sources(T):
    N = T // GROUPS
    pats = [[N] * GROUPS, [0] * GROUPS, [0, N, 3, 0, N, N, 0, 2], [N, N - 8, 0, N, 12, N, N - 1, 1],
            [0] * (GROUPS - 1) + [1], [1] + [0] * (GROUPS - 1)]
    g = torch.Generator().manual_seed(T)
    pats += [torch.randint(0, N + 1, (GROUPS,), generator=g).tolist() for _ in range(20)]
    for p in pats:
        live = _live(T, p)
        got = V2G.fill_index_dev(live, GROUPS)
        assert got.dtype == torch.int32 and got.shape == (T, 1)
        assert torch.equal(got.view(-1).long(), DP.fill_sources(live, GROUPS)), p
        assert torch.equal(got, K3.fill_index(live, GROUPS)), p
    # a live row inside a group whose first row is padded: the group counts as idle (fill_padded's rule)
    live = _live(T, [N] * GROUPS)
    live[N] = 0.0
    assert torch.equal(V2G.fill_index_dev(live, GROUPS).view(-1).long(), DP.fill_sources(live, GROUPS))


def test_impl_helpers_and_profile():
    for impl, fused, v2, v2g, routed in ((DP.FUSED_IMPL, True, False, False, "fused"),
                                         (DP.FUSED_V2_IMPL, True, True, False, "fused_v2"),
                                         (DP.FUSED_V2G_IMPL, True, True, True, "fused_v2g"),
                                         ("fp8", False, False, False, "fused")):
        e = SimpleNamespace(impls={"moe_routed": impl})
        assert (DP.uses_fused(e), DP.uses_v2(e), DP.uses_v2g(e), DP.routed_of(impl)) == (fused, v2, v2g, routed)
    a, b = PROFILES["PD_DECODE_8C_B16"], PROFILES["PD_DECODE_8C_B16_V2G"]
    assert (a.decode_moe, b.decode_moe) == ("fused_decode_v2", "fused_decode_v2g")
    ka, kb = a.engine_kwargs(), b.engine_kwargs()
    assert kb["impls"] == dict(ka["impls"], moe_routed="fused_decode_v2g")
    assert {k: v for k, v in kb.items() if k != "impls"} == {k: v for k, v in ka.items() if k != "impls"}
    assert {f: getattr(b, f) for f in vars(b) if f not in ("name", "decode_moe")} == \
        {f: getattr(a, f) for f in vars(a) if f not in ("name", "decode_moe")}
    # the deployments do not name it: Job G's switch keeps the v2 pool
    bases = {ps.base for n in ("AGENTX_PD16", "AGENTX_PD16_B16") for ps in PROFILES[n].pool_specs}
    assert "PD_DECODE_8C_B16_V2G" not in bases and "PD_DECODE_8C_B16" in bases


def test_v2g_weights():
    m = _layer()
    DP.release_host_test()
    d = DP.fused_device_weights(m, "cpu", keep_host=True, v2g=True)
    gt, dn = K3.shared_slice(m["sh_gate"], m["sh_up"], m["sh_down"], m["sh_gate_w"])
    assert torch.equal(d["f_sh_gt"], gt) and torch.equal(d["f_sh_dn"], dn) and d["f_sh_gt"].shape == (512, 65)
    assert all(k in d for k in V2G.SH_KEYS)  # the prefill-like forwards' dense path keeps reading them
    assert set(DP._HOST_TEST["sh"]) == set(V2G.SH_KEYS)
    assert DP.release_host_test() > 0 and not DP._HOST_TEST
    d = DP.fused_device_weights(m, "cpu", keep_host=True)
    assert "f_sh_gt" not in d and "sh" not in DP._HOST_TEST
    DP.release_host_test()


def _emu(d):
    """Host stand-ins of the kernels on the layer's f_* operands (the round-1 numerics emulation: router + top-10 + gu
    experts; row-local, so a schedule cannot change a row): the served v2g launch (rows gathered by fidx, -1 a zero
    row; + the torch shared slice; bf16 add: bitwise the v2 block) and the check build (routed sum, ids, the host
    schedule row on both programs: the served check build's, with hot2 trips when the served variant has them)."""
    op = DP.fused_op(d)
    wpc = MF.pc_from_operands({k: v for k, v in op.items()})
    es, EL = int(op["e0"].item()), op["w_gu"].shape[0]

    def filled(x, fidx):
        f = fidx.view(-1).long()
        xf = x[f.clamp_min(0)].clone()
        xf[f < 0] = 0
        return xf

    def routed(xf, o):
        tw, ids, _ = M.moe_router_torch_topk_first(xf, o["gate_t"].t())
        return MF.routed_emulation(xf, tw, ids, wpc, es, "gu").bfloat16(), ids.to(torch.int32), tw

    def run(x, fidx, o, sh, tag="i0"):
        xf = filled(x, fidx)
        y, ids, _ = routed(xf, o)
        shy = M.shared_expert_torch(xf, d["sh_gate"], d["sh_up"], d["sh_down"], d["sh_gate_w"])
        return (y.float() + shy.float()).to(torch.bfloat16), ids

    def run_check(x, fidx, o):
        y, ids, tw = routed(filled(x, fidx), o)
        row = K3.schedule(ids, es, EL, topk_w=tw, hot2=V2G.SERVED_HOT2)["dbg"]
        return y, ids, torch.tensor([row, row], dtype=torch.int32)

    return run, run_check


def test_block_hook_one_launch(monkeypatch):
    m = _layer()
    d = DP.fused_device_weights(m, "cpu", v2g=True)
    run, _ = _emu(d)
    seen = []

    def spy(x, fidx, op, sh, tag="i0"):
        seen.append((x.shape[0], tag, fidx.clone(), sorted(op), sh[0] is d["f_sh_gt"] and sh[1] is d["f_sh_dn"]))
        return run(x, fidx, op, sh, tag)

    monkeypatch.setattr(V2G, "run", spy)
    _v2_fake(monkeypatch, d)
    T = 128
    live = _live(T, [16, 9, 0, 16, 2, 16, 0, 1])
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(T, 512, generator=g) * 2).to(torch.bfloat16)
    x[live < 0.5] = float("nan")
    y = DP.fused_moe_block(x, d, live, GROUPS, routed="fused_v2g", tag="m1")
    assert len(seen) == 1 and seen[0][:2] == (T, "m1") and seen[0][3] == sorted(k[2:] for k in DP.FUSED_KEYS)
    assert seen[0][4] and torch.equal(seen[0][2], K3.fill_index(live, GROUPS))
    s0 = DP.fused_moe_block(x, d, live, GROUPS, routed="fused_v2", tag="m1")
    assert y.dtype == torch.bfloat16 and torch.equal(y.view(torch.int16), s0.view(torch.int16))
    # T=768 (B24 K=3) also runs in ONE single v2g launch (MAX_T = 1024)
    seen.clear()
    T768 = 768
    live768 = _live(T768, [96, 48, 0, 96, 12, 96, 0, 4])
    x768 = (torch.randn(T768, 512, generator=g) * 2).to(torch.bfloat16)
    x768[live768 < 0.5] = float("nan")
    y768 = DP.fused_moe_block(x768, d, live768, GROUPS, routed="fused_v2g", tag="i2")
    assert len(seen) == 1 and seen[0][:2] == (T768, "i2")
    s0_768 = DP.fused_moe_block(x768, d, live768, GROUPS, routed="fused_v2", tag="i2")
    assert torch.equal(y768.view(torch.int16), s0_768.view(torch.int16))
    # 1024 < T <= 2048 (e.g. B32 K=4 -> T=1280): 2-slice fallback with distinct tags i2/i2b, even when first half is all-padded
    seen.clear()
    T1280 = 1280
    live1280 = _live(T1280, [0, 0, 0, 0, 160, 80, 0, 4])
    x1280 = (torch.randn(T1280, 512, generator=g) * 2).to(torch.bfloat16)
    x1280[live1280 < 0.5] = float("nan")
    y1280 = DP.fused_moe_block(x1280, d, live1280, GROUPS, routed="fused_v2g", tag="i2")
    assert [(s[0], s[1], s[2].shape) for s in seen] == [(640, "i2", (640, 1)), (640, "i2b", (640, 1))]
    assert bool(torch.isfinite(y1280.float()).all())
    assert torch.equal(y1280[:640].view(torch.int16), y1280[640:641].expand(640, -1).view(torch.int16))
    with pytest.raises(ValueError, match="1026 rows > 1024"):
        DP.fused_moe_block(torch.zeros(1026, 512, dtype=torch.bfloat16), d, torch.ones(1026), 2, routed="fused_v2g")


def test_engine_stages_launch_v2g(monkeypatch, tmp_path):
    """The engine's stage lists on PD_DECODE_8C_B16_V2G (the synthetic config, no weights): every decode-like MoE
    block launches its own instance (i(layer mod 4), m1 / m2 for the MTP passes; no "block" region holds a qualname
    twice), and a stage's compute goes to the v2g launch with that tag (program.py -> decode_pd.fused_moe_block ->
    moe_decode_v2g.block), the prefill-like forwards to the dense form."""
    import inspect

    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import _moe_tag, _weights
    from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig

    (tmp_path / "config.json").write_text(json.dumps({"text_config": S.TEXT_CONFIG}))
    cfg = TextConfig.from_model_dir(tmp_path)
    ecfg = EngineConfig(**dict(PROFILES["PD_DECODE_8C_B16_V2G"].engine_kwargs(), decode_chain="block"))
    st = prog.build_chain_stages(ecfg, cfg, _weights(cfg), 3)
    moe = {s.name: s.fn for s in st if s.kind == "moe_block"}
    tags = {k: _moe_tag(f) for k, f in moe.items()}
    n = cfg.num_hidden_layers
    assert tags == {f"L{i}.moe": f"i{i % 4}" for i in range(n)} | {"Lmtp.moe": "m1", "p2.Lmtp.moe": "m2"}
    for r in prog.group_regions(st, "block", ("chain.out",)):
        t = [tags[s.name] for s in r.stages if s.name in tags]
        assert len(t) == len(set(t)), (r.name, t)

    def inner(fn):
        cv = dict(inspect.getclosurevars(fn).nonlocals)
        cv.update({k: p.default for k, p in inspect.signature(fn).parameters.items() if p.default is not p.empty})
        return next((inner(cv[k]) for k in ("fn0", "compute") if k in cv), fn)

    d = DP.fused_device_weights(_layer(), "cpu", v2g=True)
    seen = []
    monkeypatch.setattr(V2G, "run", lambda x, fidx, op, sh, tag="i0": (seen.append((x.shape[0], tag)), (x, None))[1])
    T = 48
    for name in ("L5.moe", "p2.Lmtp.moe"):
        f = inner(moe[name])
        L = inspect.signature(f).parameters["L"].default
        f({f"w.{L}.moe": d, "moe_live": torch.ones(T)}, torch.zeros(T, 512, dtype=torch.bfloat16))
    assert seen == [(T, "i1"), (T, "m2")]
    pre = prog.build_stages(ecfg, cfg, _weights(cfg), "prefill", 1)
    assert all("dense" in inspect.getsource(inner(s.fn)) for s in pre if s.kind == "moe_block")


def _self_test_setup(monkeypatch, bad=None):
    m = _layer()
    DP.release_host_test()
    d = DP.fused_device_weights(m, "cpu", keep_host=True, v2g=True)
    run, run_check = _emu(d)
    calls = []

    def run_(x, fidx, o, sh, tag="i0"):
        calls.append((x.shape[0], tag))
        if bad == "fill":  # the padded rows' own memory reaches the kernel
            fidx = torch.arange(x.shape[0], dtype=torch.int32).view(-1, 1)
        y, ids = run(x, fidx, o, sh, tag)
        if bad == tag:
            y.view(torch.int16)[3, 0] += 1
        if bad == "row":  # one live row 5% off (a defect the norms average away)
            y[1] = (y[1].float() * 1.05).to(y.dtype)
        return y, ids

    def check_(x, fidx, o):
        y, ids, dbg = run_check(x, fidx, o)
        if bad == "dbg" and int(dbg[0, 6]) > 0:  # one hot trip too many
            dbg[:, 6] += 1
        return y, ids, dbg

    def control_(x, fidx, o, sh):  # the served pair pipelines (s13_v2 / s13a_v2): today's kernel, instance "ct"
        return run(x, fidx, o, sh, "ct")

    monkeypatch.setattr(V2G, "run", run_)
    monkeypatch.setattr(V2G, "run_check", check_)
    monkeypatch.setattr(V2G, "run_control", control_)
    _v2_fake(monkeypatch, d)
    return d, calls


def _runner(fn, *a):
    return list(fn(*a))


def test_self_test_on_host_stand_ins(monkeypatch):
    d, calls = _self_test_setup(monkeypatch)
    out = DP.fused_self_test(d, "cpu", rows=(128, 256), groups=GROUPS, run=_runner, log=lambda *a: None, v2=True,
                             decode_rows=(128, 256), v2g=True)
    g = [o for o in out if str(o.get("case", "")).startswith(("random", "hot", "fallback", "no_live", "v2g"))]
    regions = [("v2g_region", 128)] * 2 + [("v2g_region", 256)] * 2  # every decode row count
    assert V2G.SERVED_HOT2  # the served pair's overflow has hot2 trips: the self-test adds the hot2 case
    assert [(o["case"], o["T"]) for o in g] == [("random", 128), ("random", 256), ("hot", 256), ("hot2", 256),
                                                ("fallback", 256), ("no_live", 256)] + regions
    hot, hot2, fb = g[2], g[3], g[4]
    assert hot["coverage"] and hot["hot1_trips"] >= 1 and hot2["coverage"] and hot2["hot2_trips"] >= 1
    assert fb["coverage"] and fb["full_trips"] >= 1
    for o in g[:5]:
        assert o["rel_s0"] == 0.0 and o["ref_excess"] == 0.0 and o["ref_delta"] == 0.0
        assert o["fidx_differ"] == 0
        assert o["row_excess_ref"] == 0.0 and o["rel_ref"] == o["rel_ref_s0"] > 0
        assert o["pad_rows_not_source"] == 0 and o["repeat_rows_differ"] == 0
    assert g[0]["garbage_rows_differ"] == 0 and g[0]["live_rows"] < 128
    assert g[5]["rows_bitwise_s0"] == 256 and g[5]["zero_rows_nonzero"] == 0
    assert {t for _, t in calls} == set(V2G.TAGS)
    assert "sh" in DP._HOST_TEST  # released by the engine after the self-test (release_host_test)
    DP.release_host_test()


def test_self_test_large_t_on_host_stand_ins(monkeypatch):
    """Startup self-test for B24 K=3 (T=768 > V2_MAX_T=512): v2 checks run at T<=512 while v2g runs single-launch
    T=768 against 2-slice v2r1 inside f_ref."""
    d, calls = _self_test_setup(monkeypatch)
    r1_orig = MF.run_v2r1
    r1_seen = []

    def spy_r1(x, op, tag="i0"):
        assert x.shape[0] <= DP.V2_MAX_T, f"v2r1 must stay <= 512, got {x.shape[0]}"
        r1_seen.append((x.shape[0], tag))
        return r1_orig(x, op, tag)

    monkeypatch.setattr(MF, "run_v2r1", spy_r1)
    out = DP.fused_self_test(d, "cpu", rows=(192, 384), groups=GROUPS, run=_runner, log=lambda *a: None, v2=True,
                             decode_rows=(192, 384), v2g=True, v2g_rows=(192, 768))
    g = [o for o in out if str(o.get("case", "")).startswith(("random", "hot", "fallback", "no_live", "v2g"))]
    assert ("random", 768) in [(o["case"], o["T"]) for o in g]
    assert ("v2g_region", 768) in [(o["case"], o["T"]) for o in g]
    assert any(n == 768 for n, _ in calls)
    assert any(n == 384 and tag == "i0b" for n, tag in r1_seen)
    DP.release_host_test()


@pytest.mark.parametrize("bad,match", [("fill", "case random: .*'nonfinite': 1"),
                                       ("dbg", "case (random|hot): .*'dbg_vs_host': 1"),
                                       ("i2", "v2g: fused decode MoE v2 in-region self-test failed at T=128")])
def test_self_test_catches(monkeypatch, bad, match):
    d, _ = _self_test_setup(monkeypatch, bad)
    with pytest.raises(RuntimeError, match=match):
        V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
    DP.release_host_test()


def test_self_test_catches_one_row(monkeypatch):
    """One live row 5% off in the served launch: the per-row excess over v2's error against the fp32 reference fails
    the first case."""
    d, _ = _self_test_setup(monkeypatch, "row")
    with pytest.raises(RuntimeError, match="case random") as e:
        V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
    m = ast.literal_eval(re.search(r"case random: (\{.*?\}); schedule", str(e.value)).group(1))
    assert m["row_excess_ref"] > V2G.ROW_EXCESS_REF and m["fidx_differ"] == 0 and m["ids_vs_v2"] == 0
    DP.release_host_test()


def test_ref_metrics_criterion():
    """The served criterion on synthetic rows (module docstring of moe_decode_v2g)."""
    g = torch.Generator().manual_seed(1)
    ref = torch.randn(256, 512, generator=g)
    rows = torch.ones(256, dtype=torch.bool)
    v2 = ref + 5e-3 * torch.randn(256, 512, generator=g)
    # j313's T 64 shape: two independent ~5e-3 errors. Their distance (~7e-3) is past stage 1's 6e-3 bar, but v2g
    # adds nothing to v2's error, so it passes
    m = V2G.ref_metrics(ref + 5e-3 * torch.randn(256, 512, generator=g), v2, ref, rows)
    assert m["rel_s0"] > 6e-3 and m["s0_vs_indep"] == pytest.approx(1.0, abs=0.05)
    assert m["ref_delta"] < 1e-3 and m["row_excess_ref"] < V2G.ROW_EXCESS_REF
    # one row 5% off: below the aggregate bar, caught per row
    y = v2.clone()
    y[7] *= 1.05
    m = V2G.ref_metrics(y, v2, ref, rows)
    assert m["ref_delta"] < V2G.TOL_REF_DELTA and m["row_excess_ref"] > V2G.ROW_EXCESS_REF
    # a 1.2e-2 error everywhere on top of v2's: the aggregate
    m = V2G.ref_metrics(v2 + 1.2e-2 * torch.randn(256, 512, generator=g), v2, ref, rows)
    assert m["ref_delta"] > V2G.TOL_REF_DELTA
    # a near-zero reference row with rounding-size errors on both paths: against its own norm its excess would be
    # ~20, against the median row norm it is a rounding
    ref[3] *= 1e-4
    v2[3] = ref[3] + 5e-3 * torch.randn(512, generator=g)
    y = v2 + 5e-3 * torch.randn(256, 512, generator=g)
    own = float(((y[3] - ref[3]).norm() - (v2[3] - ref[3]).norm()) / ref[3].norm())
    m = V2G.ref_metrics(y, v2, ref, rows)
    assert own > 1.0 and m["row_excess_ref"] < V2G.ROW_EXCESS_REF
    assert V2G.ref_metrics(ref * 0, ref * 0, ref * 0, rows)["ref_delta"] == 0.0  # no non-zero reference row


@pytest.mark.parametrize("tie", [False, True])
def test_self_test_router_flip_graded_unless_near_tie(monkeypatch, tie):
    """v2r1's ids against the XLA router: a flip on a clear row fails the case, and the same flip on a near-tie row is
    reported (j308 rank 8: one near-tie row of the crafted fallback rows flipped between the kernel and XLA)."""
    d, _ = _self_test_setup(monkeypatch)
    real = M.moe_router_torch_topk_first

    def flipped(x, gate, *a, **k):  # the reference router with row 0's first two ids (and weights) swapped
        tw, ids, lg = real(x, gate, *a, **k)
        tw, ids = tw.clone(), ids.clone()
        tw[0, [0, 1]], ids[0, [0, 1]] = tw[0, [1, 0]], ids[0, [1, 0]]
        return tw, ids, lg

    class _Ops:  # moe_decode_v2g's moe_ops with the flipped reference router (the kernels' stand-ins keep theirs)
        moe_router_torch_topk_first = staticmethod(flipped)

        def __getattr__(self, k):
            return getattr(M, k)

    monkeypatch.setattr(V2G, "moe_ops", _Ops())
    if tie:
        monkeypatch.setattr(V2G, "near_tie_rows", lambda x, gate: torch.arange(x.shape[0]) == 0)
        out = V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
        live = [o for o in out if o["case"] in ("random", "hot", "hot2", "fallback")]
        assert len(live) == 5
        assert all(o["v2_ids_vs_router"] == 0 and o["near_tie_flips"] == 1 and o["near_tie_rows"] == 1 for o in live)
    else:
        flip = r"case random: .*'v2_ids_vs_router': 1, 'near_tie_rows': \d+, 'near_tie_flips': 0"
        with pytest.raises(RuntimeError, match=flip):
            V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
    DP.release_host_test()


def test_near_tie_rows():
    g = torch.Generator().manual_seed(0)
    gate = torch.linalg.qr(torch.randn(16, 12, generator=g)).Q.t()  # orthonormal rows: a move along one moves one logit
    x = torch.randn(4, 16, generator=g)
    v, ids = (x @ gate.t()).topk(11, dim=1)
    x[2] += (v[2, 10] + 3e-4 - v[2, 9]) * gate[ids[2, 9]]  # the 10th logit 3e-4 above the 11th
    tie = V2G.near_tie_rows(x, gate)
    v = (x @ gate.t()).topk(11, dim=1).values
    gap = (v[:, :-1] - v[:, 1:]).min(1).values
    assert bool(tie[2]) and float(gap[2]) == pytest.approx(3e-4, abs=1e-5)
    assert torch.equal(tie, gap < V2G.TIE_GAP) and not bool(tie.all())


def test_crafted_rows_route_as_planned():
    m = _layer()
    es, EL = 8, 8
    for T in (192, 256, 384):
        for kind in ("hot", "fallback"):
            x, pick = V2G.crafted_rows(T, kind, m["gate"], es, EL, seed=T)
            tw, ids, _ = M.moe_router_torch_topk_first(x, m["gate"])
            s = K3.schedule(ids, es, EL, topk_w=tw)
            if kind == "hot":
                assert s["hot_trips"] >= 1 and s["full_trips"] == 0 and max(s["nA"]) <= V2G.HOT_NA_MAX, (T, s)
                assert len(pick) == 2 and pick[0] % 2 == 0 and pick[1] == pick[0] + 1
            else:
                assert s["full_trips"] >= 1 and max(s["nA"]) >= V2G.FALLBACK_NA_MIN, (T, s)
                assert pick in ((0, 2, 4, 6), (1, 3, 5, 7))
            assert float(tw.min()) > 1e-30  # no softmax underflow: every routed pair is a member
    with pytest.raises(RuntimeError, match="no crafted hot rows"):
        V2G.crafted_rows(192, "hot", m["gate"], es, EL, seed=1, rounds=0)


def test_served_decode_rows_and_bench_construction():
    """The decode row counts PD_DECODE_8C_B16_V2G launches v2g at, and so self-tests (engine.py: slice_rows(B x n) x
    groups for every decode bucket B and n in (k + 1, 1)): T 192 / 384 for the verify forward and MTP pass 1 (B8 /
    B16), T 64 / 128 for MTP pass 2. bench_pd_decode --main-b 16 builds the engine with the same buckets, so its S1
    runs all four (j309 / j311 ran (16,): T 128 / 384 only)."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    P = PROFILES["PD_DECODE_8C_B16_V2G"]
    ecfg = EngineConfig(**P.engine_kwargs())
    lay = prog.layout_of(ecfg)
    G = ecfg.dp if lay.split else 1

    def rows(buckets):
        return sorted({lay.slice_rows(b * n) * G for b in buckets for n in (ecfg.mtp_k + 1, 1)})

    assert ecfg.decode_buckets == (8, 16) and G == 8 and ecfg.mtp_k == 2
    assert rows(ecfg.decode_buckets) == [64, 128, 192, 384]
    built, B = BD.main_buckets(SimpleNamespace(main_b=16), ecfg.decode_buckets)
    assert (built, B) == ((8, 16), 16) and rows(built) == [64, 128, 192, 384]
    assert BD.main_buckets(SimpleNamespace(main_b=0), ecfg.decode_buckets) == ((8, 16), 8)
    assert all(T <= K3.MAX_T for T in rows(built))
    # B24 K=3 (T=768) also fits in ONE single v2g launch (MAX_T = 1024)
    for prof_name, want_max_t in (("PD_DECODE_8C_B24_V2G_K3", 768),):
        ec2 = EngineConfig(**PROFILES[prof_name].engine_kwargs())
        lay2 = prog.layout_of(ec2)
        G2 = ec2.dp if lay2.split else 1
        rs2 = sorted({lay2.slice_rows(b * n) * G2 for b in ec2.decode_buckets for n in (ec2.mtp_k + 1, 1)})
        assert max(rs2) == want_max_t and all(T <= K3.MAX_T for T in rs2)


def test_bench_p86_summary(tmp_path):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    for r in range(32):
        row = _fake_rank(r, wall=84.0)
        ctl = _fake_rank(r, wall=93.0)
        row["timing"]["131072.v2"] = ctl["timing"]["131072"]
        row["profiles"]["131072.v2"] = ctl["profiles"]["131072"]
        (tmp_path / f"pd_rank{r}.json").write_text(json.dumps(row))
    (tmp_path / "pd_suites.json").write_text(json.dumps(dict(dd=dict(equal=True, diffs={}))))
    a = SimpleNamespace(cores=list(range(32)), model_dir="/nonexistent", main_b=16, v2_control=True, suites=("dd",))
    S = BD.summarize(tmp_path, 0, a)
    assert not S["kills"], S["kills"]  # no B8 price at B16: 93 ms is not kill line 5
    t = S["timing"]
    assert t["131072"]["batch"] == 16 and t["131072.v2"]["batch"] == 16 and t["131072"]["price_ms"] is None
    assert t["131072"]["tok_s_chip"] == pytest.approx(16 * 2.06 / 84.0 * 1e3)
    (r,) = S["p86"]["rows"]
    assert r["delta_wall_ms"] == pytest.approx(-9.0) and r["in_range"] and r["delta_busy_ms"] == pytest.approx(0.0)
    assert [f["phase"] for f in r["delta_forward_ms"]] == ["decode", "mtp_decode", "mtp_decode"]
    assert BD.arm_batch("v2", 16) == 16 and BD.arm_batch("b16.block") == 16 and BD.arm_batch("") == 8


# ------------------------------------------------------------------- plan 127: a pipelined served variant's checks
def _pipe_setup(monkeypatch, bad=None):
    """The host stand-ins with a pipelined served variant (s13_v2 at every T): today's kernel (the control) is the
    same stand-in, instance "ct"; bad "ct" flips one bit of the control, "i1" one of the second NEFF."""
    d, calls = _self_test_setup(monkeypatch, "i1" if bad == "i1" else None)
    run_emu, _ = _emu(d)
    ctl = []

    def control(x, fidx, o, sh):
        ctl.append(fidx.shape[0])
        y, ids = run_emu(x, fidx, o, sh, "ct")
        if bad == "ct":
            y.view(torch.int16)[3, 0] += 1
        return y, ids

    monkeypatch.setattr(V2G, "SERVED_HOT2", False)  # no hot2 case: the case lists below
    monkeypatch.setattr(V2G, "PIPE_UNI", True)
    monkeypatch.setattr(V2G, "SERVED", "s13_v2")
    monkeypatch.setattr(V2G, "_KERNELS_LARGE", {})
    monkeypatch.setattr(V2G, "PIPE_CONTROL", ("s11_sc_sty_v2", "s12c_v2"))
    monkeypatch.setattr(V2G, "run_control", control)
    return d, calls, ctl


def test_self_test_pipe_control_and_second_neff(monkeypatch):
    """Every case of a pipelined served variant runs today's kernel and the served launch on a second NEFF (instance
    i1): both bit for bit the served launch; the bench's per-rank digest of them."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    d, calls, ctl = _pipe_setup(monkeypatch)
    out = V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
    g = [o for o in out if o.get("case") in ("random", "hot", "hot2", "fallback", "no_live")]
    assert [(o["case"], o["T"]) for o in g] == [("random", 128), ("random", 256), ("hot", 256), ("fallback", 256),
                                                ("no_live", 256)]
    for o in g:
        assert o["pipe"] == "s13_v2" and o["control"] == "s11_sc_sty_v2", o
        assert o["ctl_rows_differ"] == o["ctl_ids_differ"] == o["neff2_rows_differ"] == o["neff2_ids_differ"] == 0
    assert ctl == [128, 256, 256, 256, 256]
    assert [t for t, tag in calls if tag == "i1" and t in (128, 256)][:2] == [128, 256]
    dg = BD.v2g_pipe_self_test(out)
    assert dg["cases"] == 5 and dg["rows"] == [128, 256] and dg["neff2_rows"] == [128, 256]
    assert dg["variants"] == ["s13_v2=s11_sc_sty_v2"] and not dg["ok"]  # no >= 2-trip hot case at these T
    dg2 = BD.v2g_pipe_self_test(out + [dict(g[0], case="hot_x2", T=512)])
    assert dg2["ok"] and dg2["hot_x2_rows"] == [512]
    assert not BD.v2g_pipe_self_test(out + [dict(g[0], case="hot_x2", T=512, neff2_ids_differ=1)])["ok"]
    assert BD.v2g_pipe_self_test([o for o in out if "ctl_rows_differ" not in o]) is None
    DP.release_host_test()


@pytest.mark.parametrize("bad,match", [("ct", "case random: .*'ctl_rows_differ': 1"),
                                       ("i1", "case random: .*'neff2_rows_differ': 1")])
def test_self_test_pipe_catches(monkeypatch, bad, match):
    d, _, _ = _pipe_setup(monkeypatch, bad)
    with pytest.raises(RuntimeError, match=match):
        V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
    DP.release_host_test()


def test_self_test_unpipelined_runs_no_control(monkeypatch):
    """Today's served variant (PIPE_UNI off): no control, no second NEFF, the case records as before."""
    d, calls = _self_test_setup(monkeypatch)
    monkeypatch.setattr(V2G, "SERVED_HOT2", False)
    monkeypatch.setattr(V2G, "PIPE_UNI", False)
    monkeypatch.setattr(V2G, "run_control", lambda *a: pytest.fail("control run without a pipelined variant"))
    out = V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=lambda *a: None)
    assert not any("ctl_rows_differ" in o or "neff2_rows_differ" in o for o in out)
    DP.release_host_test()


def test_pipe_control_spec():
    assert V2G.pipe_control_spec("s13_v2") == ("s11_sc_sty_v2", "s12c_v2") == V2G.PIPE_CONTROL_DEFAULT
    assert V2G.pipe_control_spec("s13a_v2", ("s11_sc_sty_v2", "s11_sc_sty_v2")) == ("s11_sc_sty_v2", "s11_sc_sty_v2")
    for bad in (("s13_v2", "s12c_v2"), ("s11_sc_sty", "s12c_v2"), ("s11_sc_sty_v2",), ("nope", "s12c_v2")):
        with pytest.raises(ValueError, match="control pair"):
            V2G.pipe_control_spec("s13_v2", bad)


def test_select_swaps_the_served_pair(monkeypatch):
    """The bench's --v2g-ab switch: the next trace's kernels are the selected pair's, each pair's tables built once
    (the check build kept), and a pair of another weight layout refused."""
    made = []

    def mk(variant=None):
        made.append(variant)
        return {"i0": (variant, "i0")}
    k13, k13a = {"i0": ("s13_v2", "i0"), V2G.CHECK: "CHK"}, {"i0": ("s13a_v2", "i0")}
    for k, v in dict(SERVED="s13_v2", SERVED_LARGE="s13a_v2", SERVED_HOT2=True, PIPE_UNI=True, SERVED_LARGE_MIN_T=576,
                     SERVED_V2_LAYOUT=True, _KERNELS=k13, _KERNELS_LARGE=k13a,
                     _SELECTED={("s13_v2", "s13a_v2"): (k13, k13a)}, _make_kernels=mk).items():
        monkeypatch.setattr(V2G, k, v)
    prev = V2G.select("s11_sc_sty_v2", "s12c_v2")
    assert prev == dict(served="s13_v2", large="s13a_v2", large_min_t=576, pipe_uni=True)
    assert V2G.selection() == dict(served="s11_sc_sty_v2", large="s12c_v2", large_min_t=576, pipe_uni=False)
    assert V2G._kernel_for(512, "i0") == ("s11_sc_sty_v2", "i0") and V2G._kernel_for(768, "i0") == ("s12c_v2", "i0")
    assert V2G.served_at(512) == "s11_sc_sty_v2" and V2G.served_at(768) == "s12c_v2"
    assert V2G._KERNELS[V2G.CHECK] == "CHK" and made == ["s11_sc_sty_v2", "s12c_v2"]
    V2G.select("s13_v2", "s13a_v2")
    assert V2G._KERNELS is k13 and V2G._KERNELS_LARGE is k13a and V2G.PIPE_UNI
    assert V2G._kernel_for(768, "i0") == ("s13a_v2", "i0") and V2G.served_at(192) == "s13_v2"
    V2G.select("s11_sc_sty_v2", "s12c_v2")
    assert made == ["s11_sc_sty_v2", "s12c_v2"]  # built once
    with pytest.raises(ValueError, match="layout"):
        V2G.select("s11_sc_sty", "")
    with pytest.raises(ValueError, match="wlay"):
        V2G.select("s11_sc_sty_v2", "s11_sc_sty")


def _v2g_ab_ranks(busy, st_ok=True, sw=None, dig=lambda k: ["x", "y"], suites_equal=True):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    case = dict(case="random", T=768, pipe="s13a_v2", control="s12c_v2", ctl_rows_differ=0, ctl_ids_differ=0,
                neff2_rows_differ=0, neff2_ids_differ=int(not st_ok), secs=3.0)
    cases = [dict(case="v2_region", T=128), dict(case, T=192, pipe="s13_v2", control="s11_sc_sty_v2"), case,
             dict(case, case="hot_x2")]
    pairs = {"1": ["s13_v2", "s13a_v2"], "0": ["s11_sc_sty_v2", "s12c_v2"]}
    if sw is None:
        sw = [dict(flag=f, ok=True, restored=i > 1, front_reads_tp_rank=dict(
            v2g=dict(served=pairs[str(f)][0], large=pairs[str(f)][1], large_min_t=576, pipe_uni=f == 1), compiles=9))
            for i, f in enumerate((0, 1, 0, 1))]
    suites = dict(equal=suites_equal, cmp={"oracle_logits": dict(equal=suites_equal, steps=[9, 9])})
    return [dict(rank=r, fused_moe_self_test=cases, v2g_ab=dict(pairs=pairs, built={}),
                 rs_ab=dict(suites=suites, switches=sw), timing={k: dict(ids_digest=dig(k)) for k in busy})
            for r in range(BD.WORLD)]


def test_bench_v2g_ab_summary_verdicts():
    """Plan 127's --v2g-ab summary: the frozen lines, GO / KILL, the self-test digest per rank, the switches' pairs."""
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    a = SimpleNamespace(main_b=24, rs_b=16, chain=("block12_fast0",), chain_buckets=(262144,), ab_kind="v2g")
    busy = {"262144.rs0.block12_fast0": 78.20, "262144.rs1.block12_fast0": 77.50, "262144.rs0b.block12_fast0": 78.10,
            "262144.rs1b.block12_fast0": 77.42, "262144.b16.rs0.block12_fast0": 61.00,
            "262144.b16.rs1.block12_fast0": 60.68, "262144.b16.rs0b.block12_fast0": 61.02,
            "262144.b16.rs1b.block12_fast0": 60.70}
    T = {k: dict(busy_ms_med=v, wall_ms_med=v + 4, wall_ms_rank0=v + 4, span_ms_med=v + 1, ranks_ok=32)
         for k, v in busy.items()}
    S = BD.rs_summary(dict(timing=T), _v2g_ab_ranks(busy), a)
    assert S["kind"] == "v2g" and S["verdict"] == "GO" and not S["bit_differences"], S
    assert S["predictions"]["busy_saved_ms"] == {"24": [0.45, 0.90], "16": [0.25, 0.40]}
    assert S["predictions"]["central_ms"] == {24: 0.69, 16: 0.33} and S["predictions"]["kill_b24_saved_ms"] == 0.20
    b24, b16 = S["batches"]["262144.b24"], S["batches"]["262144.b16"]
    assert b24["busy_ms_saved"] == pytest.approx(0.69) and b16["busy_ms_saved"] == pytest.approx(0.32)
    assert b24["in_pred"] and b16["in_pred"] and S["self_test"]["passed"] == BD.WORLD
    assert S["self_test"]["hot_x2_rows"] == [768] and S["self_test"]["neff2_rows"] == [192, 768]
    assert [x["served"] for x in S["switches"]] == ["s11_sc_sty_v2", "s13_v2", "s11_sc_sty_v2", "s13_v2"]
    assert S["verdict_inputs"]["switches_ok"]
    # a rank whose second NEFF differed: not GO, a bit difference
    S = BD.rs_summary(dict(timing=T), _v2g_ab_ranks(busy, st_ok=False), a)
    assert S["verdict"] == "KILL" and "start-up self-test passed on 0 of 32 ranks" in S["bit_differences"]
    # the timed ids of a flag-1 arm differ
    S = BD.rs_summary(dict(timing=T), _v2g_ab_ranks(busy, dig=lambda k: ["x", "z"] if ".rs1." in k else ["x"]), a)
    assert S["verdict"] == "KILL" and S["bit_differences"]
    # B24 saved below the kill line
    T2 = {k: dict(v, busy_ms_med=v["busy_ms_med"] + (0.55 if ".rs1" in k else 0)) for k, v in T.items()}
    assert BD.rs_summary(dict(timing=T2), _v2g_ab_ranks(busy), a)["verdict"] == "KILL"  # B24 saved 0.14 < 0.20
    # between the lines (B24 0.30 saved): neither GO nor KILL
    T3 = {k: dict(v, busy_ms_med=v["busy_ms_med"] + (0.39 if ".rs1" in k and ".b16" not in k else 0))
          for k, v in T.items()}
    assert BD.rs_summary(dict(timing=T3), _v2g_ab_ranks(busy), a)["verdict"] not in ("GO", "KILL")
    # a switch left the other pair in force: invalid, whatever the numbers
    sw = _v2g_ab_ranks(busy)[0]["rs_ab"]["switches"]
    sw[2]["front_reads_tp_rank"]["v2g"]["served"] = "s13_v2"
    S = BD.rs_summary(dict(timing=T), _v2g_ab_ranks(busy, sw=sw), a)
    assert S["verdict"].startswith("INVALID") and not S["verdict_inputs"]["switches_ok"]


def test_bench_v2g_ab_pairs_and_args(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_pd_decode as BD

    env = {}
    assert BD.v2g_ab_pairs(env) == {1: ("s13_v2", "s13a_v2"), 0: ("s11_sc_sty_v2", "s12c_v2")}
    assert BD.v2g_ab_pairs(dict(env, FLASHNEXT_V2G_AB_BASE="s11_sc_sty_v2,s11_sc_sty_v2"))[0] == ("s11_sc_sty_v2",
                                                                                                  "s11_sc_sty_v2")
    assert BD.ab_lines("v2g")["go"] == {24: 0.45, 16: 0.20} and BD.ab_lines("ranksplit")["go"] is BD.RS_GO_MS
    src = (Path(BD.__file__)).read_text()
    assert '"--v2g-ab"' in src and "a.rs_ab = a.v2g_ab" in src


# ------------------------------------------------------------------------------------------- NKI simulator
SMALL = (64, 8, 512, 384, 8, 12)  # E, E_L, H, I, expert_start, shared slice Is (tests/test_moe_decode_v2g.py)


def _small(monkeypatch, served: bool = False):
    """SMALL's layer, its kernels simulated. Default: the round-1 operands and entry s4 (the hook's fill index test).
    served: the v2 layout and the kernels the engine's self-test launches: the served pair at the launch's T
    (`served_at`), the check build (CHECK), the control pair (PIPE_CONTROL) and the v2 reference (run_v2)."""
    import os

    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_moe_decode_v2g as TV

    E, EL, H, I, es, Is = SMALL
    w = TV._layer(E, EL, H, I, es)
    m = dict(w, **TV._shared(H, Is))
    DP.release_host_test()
    d = DP.fused_device_weights(m, "cpu", keep_host=True, v2g=True, v2_layout=served)

    def rows(x, fidx):
        return x.shape[0] if fidx is None else fidx.shape[0]

    if served:
        def run(x, fidx, op, sh, tag="i0"):
            return TV._sim(K3.ENTRIES[V2G.served_at(rows(x, fidx))], K3.args(x, op, fidx=fidx, sh=sh))

        def run_check(x, fidx, op):
            return TV._sim(K3.ENTRIES[V2G.CHECK], K3.args(x, op, fidx=fidx))

        def run_control(x, fidx, op, sh):
            ctl = V2G.PIPE_CONTROL[int(bool(V2G._KERNELS_LARGE) and rows(x, fidx) >= V2G.SERVED_LARGE_MIN_T)]
            return TV._sim(K3.ENTRIES[ctl], K3.args(x, op, fidx=fidx, sh=sh))

        monkeypatch.setattr(V2G, "run_control", run_control)
        monkeypatch.setattr(MF, "run_v2", lambda xs, o, tag="i0", ntu=1: TV._sim(K2.ENTRIES["v2"], MF.v2_args(xs, o)))
    else:
        def run(x, fidx, op, sh, tag="i0"):
            return TV._sim(K3.ENTRIES["s4"], K3.args(x, op, fidx=fidx, sh=sh))

        def run_check(x, fidx, op):
            return TV._sim(K3.ENTRIES["s4f_dbg"], K3.args(x, op, fidx=fidx))

        monkeypatch.setattr(MF, "run_v2r1", lambda xs, o, tag="i0", dbg=False: TV._sim_v2r1(xs, o))
    monkeypatch.setattr(V2G, "run", run)
    monkeypatch.setattr(V2G, "run_check", run_check)
    return TV, d


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
@pytest.mark.parametrize("T,pattern", [(64, [8, 5, 0, 8, 2, 8, 0, 1]), (256, [0, 32, 3, 0, 32, 32, 0, 2]),
                                       (128, [0] * GROUPS)])
def test_block_hook_sim(monkeypatch, T, pattern):
    """fused_moe_block routed "fused_v2g" with the served entry simulated: its fill index built in the graph's ops
    (fill_index_dev), bitwise the entry on the host fill index, within the shared slice's tolerance of S0."""
    TV, d = _small(monkeypatch)
    live = _live(T, pattern)
    x = TV._garbage(TV._rows(T, SMALL[2], seed=T), live, "nan")
    y = DP.fused_moe_block(x, d, live, GROUPS, routed="fused_v2g", tag="i1")
    sh = (d["f_sh_gt"], d["f_sh_dn"])
    y_host = TV._sim(K3.ENTRIES["s4"], K3.args(x, DP.fused_op(d), fidx=K3.fill_index(live, GROUPS), sh=sh))[0]
    assert TV._bits(y, y_host) == 0 and bool(torch.isfinite(y.float()).all())
    s0 = DP.fused_moe_block(x, d, live, GROUPS, kernel=TV._sim_v2r1, routed="fused_v2")
    assert MF.rel_err(y, s0) < TV.TOL_SHARED, MF.rel_err(y, s0)
    DP.release_host_test()


@pytest.mark.skipif(not _sim_ready(), reason="needs nki + numpy + ml_dtypes (the task image)")
def test_self_test_sim(monkeypatch):
    """The v2g self-test as the engine runs it, every kernel simulated (SMALL in the v2 layout, decode rows 128 / 256):
    the served pair, the check build and the control pair. Every case passes: the crafted rows take hot1 / hot2 / full
    trips on the check build's own schedule rows, the served launch is bitwise the control and a second launch, and
    the in-region form matches single launches."""
    TV, d = _small(monkeypatch, served=True)
    out = V2G.self_test(d, "cpu", (128, 256), GROUPS, _runner, DP._HOST_TEST, log=print)
    cases = {(o["case"], o["T"]): o for o in out}
    assert [c for c, T in cases if T == 256 and c != "v2g_region"] == ["random", "hot", "hot2", "fallback", "no_live"]
    for c, trips in (("hot", "hot1_trips"), ("hot2", "hot2_trips"), ("fallback", "full_trips")):
        assert cases[(c, 256)]["coverage"] and cases[(c, 256)][trips] >= 1 and cases[(c, 256)]["dbg_vs_host"] == 0
    assert all(o["pipe"] == V2G.SERVED and o["ctl_rows_differ"] == o["neff2_rows_differ"] == 0
               for o in out if o["case"] != "v2g_region")
    graded = [o for o in out if "ref_delta" in o]
    assert graded and all(o["ref_delta"] < V2G.TOL_REF_DELTA and o["row_excess_ref"] < V2G.ROW_EXCESS_REF
                          for o in graded)
    assert [(o["case"], o["T"]) for o in out if o["case"] == "v2g_region"] == [("v2g_region", 128)] * 2 + [
        ("v2g_region", 256)] * 2  # every decode row count
    DP.release_host_test()
