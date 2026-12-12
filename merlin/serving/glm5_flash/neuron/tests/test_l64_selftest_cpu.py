"""CPU emulation (no device) of the latency layout's startup self-test cases (`selftest.l64_cases`, `l64_mhc_cases`):
the same case builders, references and rules, the regions run eagerly on CPU (the packed slice MoE, the Hl-2 KDA and
the l64 mHC kernels under the NKI simulator; the simulator's communicator is a 1-rank world) on rank 0's latency shards
of layers 3 / 4 (`L64Decode` in the fake world).

  l64_moe  1 row (3 seeds) and R 2 / 4: pass far below TOL; the rows are isolated; a kernel that drops the shared
           slice, or an R-row path that mixes rows, FAILs with the test's code (93)
  l64_kda  B 1 / 2 / 4 / 8 pass against the compiled-torch stand-in (`kda_compiled_torch.gate32`); a partial off by
           1% FAILs (96); the pools are read back after the launch completes (`runtime.wait`; modelled: pool writes
           that have not landed FAIL, naming the unwritten rows)
  l64_mhc  attn / ffn boundaries pass (streams bitwise hc_post on comb20's coefficients); a Sinkhorn that differs from
           the kernels' FAILs (105); comb20 is bitwise fused20's coefficients
  l64_dsa  1 row at C 4096 / 9216, 2 and 4 rows at C 9216 (the served buckets) pass against the fp32 reference; the
           kernel each row count runs is l64's (`l64.dsa_decode_kernel`); a front whose scores lose a pool (the 512
           kept are not the top 512) or an attention output off by 3% FAILs (111)

Needs the checkpoint (GLM_MODEL_DIR, default /model); importorskip-gated on nki and libtorch_neuronx_lite.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_l64_selftest_cpu.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
    pytest.skip(f"no checkpoint at {MODEL_DIR}", allow_module_level=True)

from types import SimpleNamespace  # noqa: E402

from merlin.serving.glm5_flash.neuron.engine import l64 as L  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import mhc  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.kda_compiled_torch import gate32  # noqa: E402
from merlin.serving.glm5_flash.service import selftest  # noqa: E402

IDENT = lambda f: f  # noqa: E731


@pytest.fixture(scope="module")
def env():
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    mp = pytest.MonkeyPatch()
    mp.setitem(L._W, "fake", True)
    mp.setattr(L.rt, "device", lambda i=0: torch.device("cpu"))
    cfg = TextConfig.from_model_dir(MODEL_DIR)
    ck = Checkpoint(cfg.model_dir)
    d = L.L64Decode(0, L.WORLD, slots=3, cmax=9216, layers=(3, 4), log=lambda *a: None, cfg=cfg, ck=ck)
    eng = SimpleNamespace(l64=d, cfg=cfg, ecfg=SimpleNamespace(l64_rows=1))
    logs = []
    cases = selftest.l64_cases(eng, logs.append, compile_fn=IDENT, ck=ck)
    yield SimpleNamespace(eng=eng, ck=ck, cases=cases, logs=logs)
    mp.undo()


def _run(cases, **kw):
    lines = []
    return selftest.run(cases, lines.append, exit=False, **kw), lines


def test_case_list(env):
    names = [c.name for c in env.cases]
    assert names == ["l64_moe_s11", "l64_moe_s12", "l64_moe_s13", "l64_moe_r2", "l64_moe_r4", "l64_kda_b1",
                     "l64_kda_b2", "l64_kda_b4", "l64_kda_b8", "l64_dsa_b1_c4096", "l64_dsa_b1_c9216",
                     "l64_dsa_b2_c9216", "l64_dsa_b4_c9216"]  # fake world: no in-kernel-sum mHC case
    assert {c.test for c in env.cases} == {"l64_moe", "l64_kda", "l64_dsa"}


def test_moe_cases_pass(env):
    recs, _ = _run([c for c in env.cases if c.test == "l64_moe"])
    assert all(r["ok"] for r in recs) and max(r["rel_err"] for r in recs) <= 2e-3, recs
    assert sum("rows isolated (rolled, mates replaced): True" in ln for ln in env.logs) == 2


@pytest.mark.parametrize("fault", ["no_shared", "mixed_rows"])
def test_broken_moe_is_caught(env, monkeypatch, fault):
    from merlin.serving.glm5_flash.neuron.ops import moe_slice as MS

    if fault == "no_shared":  # the shared slice's item dropped (its affinity 0)
        real = MS.route_slice64_partial
        tab0 = env.eng.l64.w[3]["ffn"]["tab"]
        E = tab0.shape[0] - 2
        tab = tab0.clone()
        tab[E] = 0
        monkeypatch.setattr(MS, "route_slice64_partial", lambda x, g, b, t: real(x, g, b, tab))
        cases = [env.cases[0]]
    else:  # an R-row path whose rows read their batch mates
        real = L._ffn_partial
        monkeypatch.setattr(L, "_ffn_partial", lambda x, w: real(x + 0.01 * x.roll(1, 0), w))
        cases = [c for c in env.cases if c.name == "l64_moe_r2"]
    with pytest.raises(selftest.SelfTestExit) as ex:
        _run(cases)
    assert ex.value.code == selftest.exit_code("l64_moe", "fail") == 93


def test_kda_cases_pass(env):
    with gate32():
        recs, _ = _run([c for c in env.cases if c.test == "l64_kda"])
    assert all(r["ok"] for r in recs) and max(r["rel_err"] for r in recs) <= 0.5, recs
    assert sum("slots outside the batch unchanged True" in ln for ln in env.logs) >= 4


def test_broken_kda_is_caught(env, monkeypatch):
    real = selftest._l64_kda_region

    def off(*a):
        part, yin = real(*a)
        return part * 1.01, yin

    monkeypatch.setattr(selftest, "_l64_kda_region", off)
    from merlin.serving.glm5_flash.reference.weights import Checkpoint  # noqa: F401 (the fixture's)

    cases = selftest.l64_cases(env.eng, lambda *a: None, compile_fn=IDENT, ck=env.ck)
    with gate32(), pytest.raises(selftest.SelfTestExit) as ex:
        _run([c for c in cases if c.name == "l64_kda_b2"])
    assert ex.value.code == selftest.exit_code("l64_kda", "fail") == 96


def test_kda_pools_are_read_after_the_launch_completes(env, monkeypatch):
    """The device runs a region asynchronously and the Hl-2 kernel's pool writes are hidden from torch, so a read of
    the pools does not wait for the launch (glm-8k1k-c1 j4: read before the outputs, l64_kda_b8 saw unwritten conv
    slots on 23 / 64 ranks). Model: a launch's pool writes land at `runtime.wait`; the case passes, and a case whose
    pools are read before them FAILs with the unwritten rows named."""
    from merlin.serving.glm5_flash.neuron import runtime as rt

    pending = []

    def deferred(f):  # the l64 KDA region's pool writes held back until its launch is waited on
        if f is not selftest._l64_kda_region:
            return f

        def launch(x, w, conv, ssm, slots):
            c, s = conv.clone(), ssm.clone()
            out = f(x, w, c, s, slots)
            pending.append(lambda: (conv.copy_(c), ssm.copy_(s)))
            return out
        return launch

    def wait(out):
        while pending:
            pending.pop(0)()

    logs = []
    cases = [c for c in selftest.l64_cases(env.eng, logs.append, compile_fn=deferred, ck=env.ck)
             if c.name == "l64_kda_b2"]
    monkeypatch.setattr(rt, "wait", wait)
    with gate32():
        recs, _ = _run(cases)
    assert recs[0]["ok"] and not pending, recs
    monkeypatch.setattr(rt, "wait", lambda out: None)  # the writes not landed when the pools are read
    with gate32(), pytest.raises(selftest.SelfTestExit) as ex:
        _run(cases)
    assert ex.value.code == selftest.exit_code("l64_kda", "fail") == 96
    assert "'conv_rows_differ': [0, 1], 'conv_rows_old': [0, 1]" in logs[-1], logs[-1]


@pytest.fixture
def world1(monkeypatch):
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)


def test_mhc_cases_pass(env, world1):
    hcd = env.eng.l64.w[selftest.LAYER]["hc"]
    logs = []
    cases = selftest.l64_mhc_cases(hcd, logs.append, compile_fn=IDENT, w_cpu=hcd, dev=torch.device("cpu"))
    assert [c.name for c in cases] == ["l64_mhc_n1_attn", "l64_mhc_n1_ffn"]
    recs, _ = _run(cases)
    assert all(r["ok"] for r in recs) and max(r["rel_err"] for r in recs) <= 1e-2, recs
    assert all("streams bitwise True" in ln for ln in logs), logs


def test_broken_mhc_sinkhorn_is_caught(env, world1, monkeypatch):
    real = ML.comb20
    monkeypatch.setattr(ML, "comb20", lambda z: real(z) * torch.tensor([1.0] * 8 + [1.001] * 16))
    hcd = env.eng.l64.w[selftest.LAYER]["hc"]
    cases = selftest.l64_mhc_cases(hcd, lambda *a: None, compile_fn=IDENT, w_cpu=hcd, dev=torch.device("cpu"))
    with pytest.raises(selftest.SelfTestExit) as ex:
        _run(cases[:1])
    assert ex.value.code == selftest.exit_code("l64_mhc", "fail") == 105


@pytest.mark.parametrize("N", [1, 2, 4])
def test_comb20_is_fused20s_coefficients(env, N):
    w = env.eng.l64.w[selftest.LAYER]["hc"]
    s, _ = selftest.mhc_case_inputs(N, seed=500 + N)
    _, c0 = mhc.hc_pre_norm20_fused(s, w["attn"], w["in_norm"])
    _, z = ML.pre_norm_z(s, w["attn"], w["in_norm"])
    assert torch.equal(ML.comb20(z).view(torch.int32), c0.contiguous().view(torch.int32))


def test_dsa_cases_pass(env, monkeypatch):
    """l64_dsa on rank 0's TP32 shard (Hl 2) under the NKI simulator: every served shape within TOL (dsa_b8's rule),
    each running the kernel l64 serves its row count with (1 row: the default; R > 1: the iso kernel)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    used = []
    real = L.dsa_decode_kernel
    monkeypatch.setattr(L, "dsa_decode_kernel", lambda B: used.append((B, real(B))) or real(B))
    cases = [c for c in env.cases if c.test == "l64_dsa"]
    recs, _ = _run(cases)
    assert all(r["ok"] for r in recs) and max(r["rel_err"] for r in recs) <= 1e-2, recs
    assert {B for B, _ in used} == {1, 2, 4} and all((k is None) == (B == 1) for B, k in used), used
    assert all(k is dsa.decode_iso_kernel() for B, k in used if B > 1)
    assert sum(ln.startswith("l64_dsa B 1 C 4096 positions [2930]: selected pools [512]") for ln in env.logs) == 1


@pytest.mark.parametrize("fault", ["lost_pool", "y_off"])
def test_broken_dsa_is_caught(env, monkeypatch, fault):
    """A front whose selection is not the top 512 of its scores (the best visible pool dropped for the 513th), or an
    attention output 3% off, FAILs l64_dsa with its code."""
    real = selftest._l64_dsa_region

    def broken(x, w, lat, ik, ig, pk, slots, start, n_valid, C):
        y, sc, sel = real(x, w, lat, ik, ig, pk, slots, start, n_valid, C)
        if fault == "y_off":
            return y * 1.03, sc, sel
        sel = sel.clone()
        for b in range(sel.shape[0]):
            s = sc[b].view(-1).float().masked_fill(sel[b].view(-1) == 0, float("-inf"))
            out = sc[b].view(-1).float().masked_fill(sel[b].view(-1) > 0, float("-inf"))
            if bool((sel[b] > 0).sum() == 512):
                sel[b].view(-1)[int(s.argmax())] = 0
                sel[b].view(-1)[int(out.argmax())] = 1
        return y, sc, sel

    monkeypatch.setattr(selftest, "_l64_dsa_region", broken)
    cases = [c for c in selftest.l64_cases(env.eng, lambda *a: None, compile_fn=IDENT, ck=env.ck)
             if c.name == "l64_dsa_b1_c4096"]
    with pytest.raises(selftest.SelfTestExit) as ex:
        _run(cases)
    assert ex.value.code == selftest.exit_code("l64_dsa", "fail") == 111


# ------------------------------------------------------------------------------------------- MTP (C1): mtp_kda, N 4
def _mtp_cases(env, monkeypatch, log, **kw):
    monkeypatch.setattr(env.eng.l64, "mtp", True)
    monkeypatch.setattr(env.eng.l64, "k", 3)
    return selftest.l64_cases(env.eng, log, compile_fn=kw.get("compile_fn", IDENT), ck=env.ck)


def test_mtp_kda_case(env, monkeypatch):
    """mtp_kda (an MTP decoder: the case list ends with the verify's chain at k + 1 = 4 rows): the chain vs 4 sequential
    1-row in-place calls. The simulator's numpy matmuls depend on the moving width (the NON-chain kernel at B 4 vs B 1
    differs by ~1e-7 rel too), so here: every row within 1e-6 rel and the input slot kept; the device checks bitwise."""
    logs = []
    cases = _mtp_cases(env, monkeypatch, logs.append)
    assert cases[-1].name == "mtp_kda_chain_b4" and cases[-1].test == "mtp_kda"
    val = cases[-1].fn()
    line = next(ln for ln in logs if ln.startswith("mtp_kda B 4:"))
    rel = float(line.split("max partial rel ")[1].split(",")[0])
    assert rel <= 1e-6 and line.endswith("input slot kept True") and val <= 4, line


@pytest.mark.parametrize("fault", ["snapshots_swapped", "input_slot_written"])
def test_broken_mtp_kda_is_caught(env, monkeypatch, fault):
    """A chain that stores rows 0 / 1's snapshots in each other's slots, or writes its input slot, FAILs (114)."""
    real = selftest._l64_kda_chain_region

    def broken(x, w, conv, ssm, slot_in, slots_out):
        if fault == "snapshots_swapped":
            return real(x, w, conv, ssm, slot_in, slots_out[[1, 0, 2, 3]])
        return real(x, w, conv, ssm, slot_in, torch.cat([slot_in, slots_out[1:]]))

    monkeypatch.setattr(selftest, "_l64_kda_chain_region", broken)
    logs = []
    case = _mtp_cases(env, monkeypatch, logs.append)[-1]
    assert case.fn() >= 2, logs[-1]
    with pytest.raises(selftest.SelfTestExit) as ex:
        _run([case])
    assert ex.value.code == selftest.exit_code("mtp_kda", "fail") == 114


def test_mhc_cases_at_the_verify_rows(env, world1):
    """l64_mhc with MTP: the gather kernels at N 1 and at the verify's N = k + 1 = 4 rows (the column-block-major
    all-reduce buffer, the spread Sinkhorn) pass the same checks."""
    hcd = env.eng.l64.w[selftest.LAYER]["hc"]
    logs = []
    cases = selftest.l64_mhc_cases(hcd, logs.append, compile_fn=IDENT, w_cpu=hcd, dev=torch.device("cpu"), ns=(1, 4))
    assert [c.name for c in cases] == ["l64_mhc_n1_attn", "l64_mhc_n1_ffn", "l64_mhc_n4_attn", "l64_mhc_n4_ffn"]
    recs, _ = _run(cases[2:])
    assert all(r["ok"] for r in recs) and max(r["rel_err"] for r in recs) <= 1e-2, recs
    assert sum("N 4" in ln and "streams bitwise True" in ln for ln in logs) == 2, logs


def test_mtp_moe_rows_cases(env, monkeypatch):
    """With MTP: l64_moe adds the fused rows kernel the verify runs, every row bitwise the 1-row kernel's (R 2, 4, a
    zero-padded R 4); a rows kernel whose rows read their mates FAILs (93)."""
    cases = [c for c in _mtp_cases(env, monkeypatch, lambda *a: None) if c.name.startswith("l64_moe_rows")]
    assert [c.name for c in cases] == ["l64_moe_rows_r2_31", "l64_moe_rows_r4_32", "l64_moe_rows_r4_33",
                                       "l64_moe_rows_r4_zero"]
    recs, _ = _run(cases)
    assert all(r["ok"] and r["rel_err"] == 0.0 for r in recs), recs
    real = selftest._l64_moe_route_rows_region
    monkeypatch.setattr(selftest, "_l64_moe_route_rows_region",
                        lambda x, g, b, t: real(x + 0.01 * x.roll(1, 0), g, b, t))
    cases = [c for c in _mtp_cases(env, monkeypatch, lambda *a: None) if c.name == "l64_moe_rows_r4_32"]
    with pytest.raises(selftest.SelfTestExit) as ex:
        _run(cases)
    assert ex.value.code == selftest.exit_code("l64_moe", "fail") == 93
