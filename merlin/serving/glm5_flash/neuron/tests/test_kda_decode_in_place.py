"""Plan 20: the in-place KDA decode (`kda.kda_decode_in_place`: the fused kernel stores the new conv / ssm state into
the pools itself, hidden from torch).

(a) the consumed-pools contract, from the source: in the engine's decode region (`engine._attn_kda_decode`, its
    DECODE_IN_PLACE branch) and the self-test's region (`selftest._kda_decode_in_place_region`) nothing after the
    `kda_decode_in_place(...)` call reads or passes on `conv_pool` / `ssm_pool` (XLA does not know the kernel wrote
    them, so a later read in the same region may see the old values); the checker itself flags a planted read;
(b) NKI CPU simulator: two chained steps at B 8 (layer 4, rank 0 and 7 shards) and B 16 (rank 0), plan 8's stage A
    in-place kernel (`retained="a"`) against plan 9's copy path (`kda_decode` + `pool[slots] = new`) and plan 20's retained in-place
    kernel: the partial, yin and the whole pools bitwise after each step, the slots outside the batch unchanged; the
    engine's default is the in-place path.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_decode_in_place.py
"""

from __future__ import annotations

import ast
import inspect
import os
import textwrap

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402

POOLS = ("conv_pool", "ssm_pool")


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def pool_uses_after_in_place(src: str) -> list:
    """Lines (relative to the function) that use a pool after a `kda_decode_in_place(...)` call in the same block, or
    after the if statement holding it. [] when the contract holds; raises if there is no such call."""
    fn = ast.parse(textwrap.dedent(src)).body[0]
    bad, found = [], False

    def scan(stmts, outer_rest):
        nonlocal found
        for i, st in enumerate(stmts):
            calls = [c for c in ast.walk(st) if isinstance(c, ast.Call) and getattr(c.func, "attr", getattr(
                c.func, "id", "")) == "kda_decode_in_place"]
            if calls and not isinstance(st, (ast.If, ast.For, ast.While, ast.With)):
                found = True
                for later in stmts[i + 1:] + outer_rest:
                    if _names(later) & set(POOLS):
                        bad.append(later.lineno)
            for blk in ("body", "orelse"):
                sub = getattr(st, blk, None)
                if isinstance(st, ast.If) and sub:
                    scan(sub, stmts[i + 1:] + outer_rest)
    scan(fn.body, [])
    if not found:
        raise AssertionError("no kda_decode_in_place call in the region")
    return bad


def test_engine_and_selftest_regions_keep_the_contract():
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.service import selftest as ST

    for fn in (E._attn_kda_decode, ST._kda_decode_in_place_region):
        # the copy branch (`else:`) may write the pools; only the in-place branch and what follows the if count
        bad = pool_uses_after_in_place(inspect.getsource(fn))
        assert bad == [], (fn.__name__, bad)
    assert K.DECODE_IN_PLACE is True  # the engine's default
    call = 'kda.kda_decode_in_place(h, w["attn"], conv_pool, ssm_pool, slots, slots_clamped=KDA_SLOTS_CHECKED)'
    assert call in inspect.getsource(E._attn_kda_decode)


def test_the_contract_checker_catches_a_read_after_the_kernel():
    planted = '''
def region(x, w, conv_pool, ssm_pool, slots):
    part = kda.kda_decode_in_place(x, w, conv_pool, ssm_pool, slots)
    stale = ssm_pool[slots]
    return part, stale
'''
    assert pool_uses_after_in_place(planted) == [4]
    branched = '''
def region(x, w, conv_pool, ssm_pool, slots):
    if kda.DECODE_IN_PLACE:
        part = kda.kda_decode_in_place(x, w, conv_pool, ssm_pool, slots)
    else:
        part, c, s = kda.kda_decode(x, w, conv_pool, ssm_pool, slots)
        conv_pool[slots] = c
    return part, conv_pool.sum()
'''
    assert pool_uses_after_in_place(branched) == [8]


# --------------------------------------------------------------------------------------------- (b) CPU simulator


@pytest.mark.parametrize("rank,B", [(0, 8), (7, 8), (0, 16)])
def test_in_place_equals_the_copy_path_over_two_steps(rank, B):
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    if K._FUSED_K_IP is None:
        pytest.skip("nki not importable")
    ck = checkpoint()
    layer, S = 4, 17
    w = K.shard_kda(ck, layer, rank, 8)
    nw = ck.get(f"layers.{layer}.input_layernorm.weight")
    x0, cp, sp, sl = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=70 + rank, norm_w=nw)
    x1 = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=80 + rank, norm_w=nw)[0]
    rest = [s for s in range(S) if s not in set(sl.tolist())]
    cpc, spc, cpi, spi = cp.clone(), sp.clone(), cp.clone(), sp.clone()
    cpr, spr = cp.clone(), sp.clone()  # plan 8: plan 20's retained in-place kernel
    with torch.no_grad():
        for step, x in enumerate((x0, x1)):
            p, c2, s2, yin = K.kda_decode(x, w, cpc, spc, sl, with_yin=True)
            cpc[sl.long()], spc[sl.long()] = c2, s2
            pi, yi = K.kda_decode_in_place(x, w, cpi, spi, sl, with_yin=True, retained="a")  # plan 8 stage A
            pr, yr = K.kda_decode_in_place(x, w, cpr, spr, sl, with_yin=True, retained=True)
            d = dict(step=step, partial=ST.bits_equal(pi, p), yin=ST.bits_equal(yi, yin),
                     conv=ST.bits_equal(cpi, cpc), ssm=ST.bits_equal(spi, spc),
                     retained=ST.bits_equal(pr, pi) and ST.bits_equal(yr, yi) and ST.bits_equal(cpr, cpi)
                     and ST.bits_equal(spr, spi),
                     untouched=ST.bits_equal(cpi[rest], cp[rest]) and ST.bits_equal(spi[rest], sp[rest]),
                     changed=not ST.bits_equal(spi[sl.long()], sp[sl.long()]))
            print(d)
            assert all(d[k] for k in ("partial", "yin", "conv", "ssm", "retained", "untouched", "changed")), d


@pytest.mark.parametrize("rank,B", [(0, 8), (7, 16), (0, 32)])
def test_stage_b_within_tolerance_of_stage_a_over_two_steps(rank, B):
    """Plan 8 stage B (batched heads, the production `kda_decode_fused_tkg_ip`) against stage A (bitwise plan 20's,
    `kda_decode_fused_tkg_ip_a`) on the same
    pools over two chained steps: the conv pool and yin bitwise (the in-projection / conv path is unchanged), the
    state <= 5e-8 rel, the partial <= 4e-4 rel, the slots outside the batch unchanged, deterministic."""
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    if K._FUSED_K_IP_A is None:
        pytest.skip("nki not importable")
    ck = checkpoint()
    layer, S = 4, max(17, B + 1)
    w = K.shard_kda(ck, layer, rank, 8)
    nw = ck.get(f"layers.{layer}.input_layernorm.weight")
    x0, cp, sp, sl = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=70 + rank, norm_w=nw)
    x1 = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=80 + rank, norm_w=nw)[0]
    rest = [s for s in range(S) if s not in set(sl.tolist())]
    cpa, spa, cpb, spb, cpc, spc = cp.clone(), sp.clone(), cp.clone(), sp.clone(), cp.clone(), sp.clone()
    with torch.no_grad():
        for step, x in enumerate((x0, x1)):
            pa, ya = K.kda_decode_in_place(x, w, cpa, spa, sl, with_yin=True, retained="a")
            pb, yb = K.kda_decode_in_place(x, w, cpb, spb, sl, with_yin=True)
            pc, yc = K.kda_decode_in_place(x, w, cpc, spc, sl, with_yin=True)
            d = dict(step=step, B=B, conv=ST.bits_equal(cpb, cpa), yin=ST.bits_equal(yb, ya),
                     ssm_rel=float((spb - spa).norm() / spa.norm()),
                     part_rel=float((pb.float() - pa.float()).norm() / pa.float().norm()),
                     part_finite=bool(pa.isfinite().all()),
                     ssm_bitwise=ST.bits_equal(spb, spa), part_bitwise=ST.bits_equal(pb, pa),
                     untouched=ST.bits_equal(cpb[rest], cp[rest]) and ST.bits_equal(spb[rest], sp[rest]),
                     deterministic=ST.bits_equal(pc, pb) and ST.bits_equal(spc, spb) and ST.bits_equal(cpc, cpb))
            print(d)
            assert d["conv"] and d["yin"] and d["untouched"] and d["deterministic"] and d["part_finite"], d
            assert d["ssm_rel"] <= 5e-8 and d["part_rel"] <= 4e-4, d


# plan 7 (glm-gpu-01): the queue re-plan and its arms
Q_ARMS = ("ip_q", "ip_q_t", "ip_q_ts", "ip_q_tc", "ip_q_c", "ip_q_tg", "ip_q_tcg")


@pytest.mark.parametrize("B", [8, 16, 32])
def test_plan7_queue_arms_bitwise_stage_b_over_four_steps(B):
    """Plan 7: `kda_decode_fused_tkg_ip_q` and its arms (T, T+S, T+C, C, T+G, T+C+G) change only DMA queues and issue
    order: over 4 chained steps on the same pools, part, yq, yinx and both whole pools bitwise the served stage B
    (`kda_decode_fused_tkg_ip`); the slots outside the batch unchanged. Each arm is its own entry point (distinct
    qualname)."""
    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    if K._FUSED_K_IP is None:
        pytest.skip("nki not importable")
    names = {f"kda_decode_fused_tkg_{n}" for n in Q_ARMS}
    assert {getattr(KF, n).__qualname__ for n in names} == names
    ck = checkpoint()
    layer, S = 4, max(17, B + 1)
    w = K.shard_kda(ck, layer, 0, 8)
    nw = ck.get(f"layers.{layer}.input_layernorm.weight")
    x0, cp, sp, sl = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=90 + B, norm_w=nw)
    xs = [x0] + [ST.kda_decode_vs_torch_inputs(B, 8, S, seed=91 + B + i, norm_w=nw)[0] for i in range(3)]
    rest = [s for s in range(S) if s not in set(sl.tolist())]
    kern = {n: K.ip_kernel(n) for n in ("ip",) + Q_ARMS}
    pools = {n: (cp.clone(), sp.clone()) for n in kern}
    with torch.no_grad():
        for step, x in enumerate(xs):
            out = {}
            for n, k in kern.items():
                c_, s_ = pools[n]
                out[n] = k[K.DECODE_PROGS](*K.decode_fused_args(x, w, c_, s_, sl))
            ref = out["ip"]
            for n in Q_ARMS:
                (c_, s_), (c0, s0) = pools[n], pools["ip"]
                d = dict(step=step, B=B, arm=n, outs=all(ST.bits_equal(u, v) for u, v in zip(out[n], ref)),
                         conv=ST.bits_equal(c_, c0), ssm=ST.bits_equal(s_, s0),
                         untouched=ST.bits_equal(c_[rest], cp[rest]) and ST.bits_equal(s_[rest], sp[rest]))
                assert all(v for k_, v in d.items() if k_ not in ("step", "B", "arm")), d
            assert not ST.bits_equal(pools["ip"][1][sl.long()], sp[sl.long()])  # the state did change


def test_plan7_served_kernel_switch(monkeypatch):
    """Plan 7: `kda.DECODE_IP_KERNEL` picks the kernel `kda_decode_in_place` serves ("ip": stage B, "ip_q": plan 7)."""
    seen = []

    def fake(tag):
        return {K.DECODE_PROGS: lambda *a: seen.append(tag) or (torch.zeros(2, 1, 4096),) * 3}
    monkeypatch.setattr(K, "_FUSED_K_IP", fake("ip"))
    monkeypatch.setattr(K, "_FUSED_K_IP_Q", fake("ip_q"))
    monkeypatch.setattr(K, "decode_fused_args", lambda *a: ())
    for name in ("ip", "ip_q"):
        monkeypatch.setattr(K, "DECODE_IP_KERNEL", name)
        K.kda_decode_in_place(None, None, None, None, None)
    assert seen == ["ip", "ip_q"]


def test_plan10_serves_ip_q_and_self_test_runs_it(monkeypatch):
    """Plan 10: production serves plan 7's ip_q, and the self-test's in-place region (the engine's call) runs the
    served kernel, not a pinned one."""
    from merlin.serving.glm5_flash.service import selftest as ST

    assert K.DECODE_IP_KERNEL == "ip_q"
    seen = []

    def fake(tag):
        return {K.DECODE_PROGS: lambda *a: seen.append(tag) or (torch.zeros(2, 1, 4096),) * 3}
    monkeypatch.setattr(K, "_FUSED_K_IP", fake("ip"))
    monkeypatch.setattr(K, "_FUSED_K_IP_Q", fake("ip_q"))
    monkeypatch.setattr(K, "decode_fused_args", lambda *a: ())
    ST._kda_decode_in_place_region(None, None, None, None, None)
    assert seen == ["ip_q"]


def test_self_test_in_place_check_bitwise_and_tolerance_modes():
    """Plan 8: `selftest.kda_in_place_check` is bitwise by default (stage A) and, with `kda.DECODE_IN_PLACE_TOL`
    (stage B), bounds the batch slots' state and the partial while yin / the conv pool / the untouched slots stay
    bitwise."""
    from merlin.serving.glm5_flash.service import selftest as ST

    g = torch.Generator().manual_seed(3)
    S, B = 6, 3
    cp0 = torch.randn(S, 3, 8, generator=g).to(torch.bfloat16)
    sp0 = torch.randn(S, 2, 4, 4, generator=g)
    sl = torch.tensor([1, 4, 2], dtype=torch.int32)
    part, yin = torch.randn(B, 16, generator=g), torch.randn(B, 8, generator=g).to(torch.bfloat16)
    cpc, spc = cp0.clone(), sp0.clone()
    spc[sl.long()] += 1.0
    copy_out = (part, None, None, yin)
    tol = {"ssm": 5e-8, "partial": 4e-4}
    same = ST.kda_in_place_check((part, yin), copy_out, (cpc, spc), (cpc, spc), (cp0, sp0), sl)
    assert same["ok"]
    near = spc.clone()
    near[1, 0, 0, 0] = torch.nextafter(near[1, 0, 0, 0], torch.tensor(1e9))
    assert not ST.kda_in_place_check((part, yin), copy_out, (cpc, near), (cpc, spc), (cp0, sp0), sl)["ok"]
    assert ST.kda_in_place_check((part, yin), copy_out, (cpc, near), (cpc, spc), (cp0, sp0), sl, tol=tol)["ok"]
    far = spc.clone()
    far[1] *= 1.001
    assert not ST.kda_in_place_check((part, yin), copy_out, (cpc, far), (cpc, spc), (cp0, sp0), sl, tol=tol)["ok"]
    touched = near.clone()
    touched[0, 0, 0, 0] += 1.0  # slot 0 is outside the batch
    assert not ST.kda_in_place_check((part, yin), copy_out, (cpc, touched), (cpc, spc), (cp0, sp0), sl, tol=tol)["ok"]
