"""bench/k1_ladder.py's host-side parts (glm-agentx-uc-c64 plan 1 step 1; the device run is the job's): the arms' engine
configs on one set of pools, the k = 1 iteration plan, the self-test cases both arms need, the frozen lines."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench import dpool as DPL
from merlin.serving.glm5_flash.bench import k1_ladder as KL
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import selftest as ST
from merlin.serving.glm5_flash.service import settings as S

STRIPED_ARENA = True  # conftest.py: keep the served AGENTX profiles (arena_cp 8) here


@pytest.fixture()
def arms(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)  # (FL.launch: GLM_MTP = the profile's k)
    return KL.configs(S.engine_config(prof=S.PROFILES[KL.PROFILE]))


def test_arm_configs(arms):
    k1, k3 = arms["k1"], arms["k3"]
    assert (k1.spec_n, k1.spec_slots, k1.kda_slots) == (2, 12, 25)
    assert (k3.spec_n, k3.spec_slots, k3.kda_slots) == (4, 6, 25)
    assert k1.arena_tokens == k3.arena_tokens == 150 * 2048 and k1.dsa_cp_fuse == k3.dsa_cp_fuse == 2
    assert k1.spec_rows == k3.spec_rows == (16, 24) and k1.moe_local == k3.moe_local == "a"
    assert len(S.warm_shapes(k1)) == 16 and all(("spec", B, C) in S.warm_shapes(k1) for B, C in KL.SHAPES)


def test_level_2_serves_every_timed_block(arms, monkeypatch):
    """Both arms' blocks run level 2 (in-kernel scores) at the timed shapes, with whole requests per select call."""
    for k in ("CP_FUSE", "CP_FUSE_ROWS", "arena_scores"):
        monkeypatch.setattr(dsa, k, getattr(dsa, k))  # (restored after the test)
    monkeypatch.setattr(dsa, "cp_fuse_kernels", lambda: (None,) * 8)
    KL.apply_switches(arms)
    assert dsa.CP_FUSE_ROWS == {(16, 2), (24, 2), (16, 4), (24, 4)}
    for B, C in KL.SHAPES:
        Pl = dsa.cp_local_pages(C, 8) * dsa.PK_PAGE
        for e in arms.values():
            assert dsa._fuse_level(KL.FUSE, dsa.cp_select_uses_kernel(B, Pl, 8), B, e.spec_n, Pl) == 2
            assert all(i % e.spec_n == j % e.spec_n == 0 for i, j in dsa.cp_select_row_chunks(B))


@pytest.mark.parametrize("n", [2, 4])
def test_pair_scores_by_row(monkeypatch, n):
    """The 1-row form gives the served scores bit for bit; other row groups run the served form."""
    served = dsa.arena_scores
    monkeypatch.setattr(dsa, "arena_scores", served)  # (restored after the test)
    g = torch.Generator().manual_seed(n)
    pk = torch.randn(4 * KL.PAIR_SCORES_POOLS, 128, generator=g).to(torch.bfloat16)
    base = torch.tensor([KL.PAIR_SCORES_POOLS * 4 * (b // n) for b in range(8)], dtype=torch.int32)
    args = (torch.randn(8, 32, 128, generator=g), torch.randn(8, 32, generator=g), pk, base, KL.PAIR_SCORES_POOLS, n)
    want = served(*args)
    KL.pair_scores_by_row(dsa)
    assert torch.equal(dsa.arena_scores(*args), want)


def test_visit_order_is_balanced():
    orders = [KL.visit_order(r) for r in range(3)]
    for o in orders:  # a linear drift cancels in every round
        assert {sum(i for i, a in enumerate(o) if a == arm) for arm in KL.ARMS} == {5}
    for pos in range(6):  # every arm holds every position once per three rounds
        assert {o[pos] for o in orders} == set(KL.ARMS)
    assert KL.visit_order(3) == orders[0] and KL.ROUNDS % 3 == KL.MAX_ROUNDS % 3 == 0


def test_split_is_off_unless_the_arm_sets_it(arms, monkeypatch):
    assert dsa.CP_PK_SPLIT is False
    monkeypatch.setattr(dsa, "CP_PK_SPLIT", False)  # (restored after the test)
    eng, got = SimpleNamespace(), []
    for arm in KL.ARMS:
        KL.set_arm(eng, arms, arm)
        got.append((arm, eng.ecfg.spec_n, dsa.CP_PK_SPLIT))
    assert got == [("k3", 4, False), ("k1", 2, False), ("k1s", 2, True)]


def test_split_selftest_cases(arms, monkeypatch):
    """Every 24-row fused case of k1, run with the split on and restored after (also when the case raises)."""
    monkeypatch.setattr(dsa, "CP_PK_SPLIT", False)
    k1, seen = arms["k1"], []

    def fail():
        seen.append(dsa.CP_PK_SPLIT)
        raise RuntimeError("x")

    cases = [ST.Case(ST.cp_decode_fuse_case_name(B, C, 2), "dsa_arena", fail) for B, C in ST.cp_decode_fuse_cases(k1)]
    monkeypatch.setattr(ST, "device_cases", lambda *a: cases)
    got = KL.split_cases(ST, SimpleNamespace(ecfg=k1), 0, 32, print)
    assert [c.name for c in got] == [f"dsa_cp_decode_fuse_n2_b24_{131072 * i}_split" for i in range(2, 9)]
    with pytest.raises(RuntimeError):
        got[0].fn()
    assert seen == [True] and dsa.CP_PK_SPLIT is False
    monkeypatch.setattr(ST, "device_cases", lambda *a: cases[:-1])
    with pytest.raises(RuntimeError, match="split self-test"):
        KL.split_cases(ST, SimpleNamespace(ecfg=k1), 0, 32, print)


def test_k1_iteration_plan(arms):
    for arm, a in (("k3", 2), ("k1", 1)):
        e = arms[arm]
        sp = DPL.iter_plan(e, 24, 786432, "warm").spec
        P = 24 // e.spec_n
        assert sp["a_in"] == [(a,) * P] * e.dp and all(len(r) == e.spec_n + 2 for g in sp["fresh"] for r in g)
        # 1 + 21 chained iterations stay inside the bucket
        assert -DPL.START_BACK + (FL.ITERS + 1) * (a + 1) + e.spec_n <= 0


def test_selftest_cases(arms):
    names = lambda e: {ST.cp_decode_fuse_case_name(B, C, e.spec_n) for B, C in ST.cp_decode_fuse_cases(e)}  # noqa: E731
    k1, k3 = names(arms["k1"]), names(arms["k3"])
    assert len(k1) == len(k3) == 14 and not k1 & k3
    assert {ST.cp_decode_fuse_case_name(B, C, 2) for B, C in KL.SHAPES} <= k1
    assert {ST.cp_decode_fuse_case_name(B, C) for B, C in KL.SHAPES} <= k3
    assert ST.cp_site_cases(arms["k1"]) == ()


def _run(d24, n=5, counts=True, k1=7.0):
    vs = []
    for r in range(n):
        for B, C in KL.SHAPES:
            for i, arm in enumerate(KL.visit_order(r)):
                ms = 70.0 + 3.0 * i + dict(k3=0.0, k1=k1, k1s=d24)[arm]  # a linear drift: the mirror cancels it
                vs.append(dict(round=r, B=B, C=C, arm=arm, chain_ms=ms, rr_med_ms=ms))
    return vs, [dict(round=r, counts=counts) for r in range(n)]


LB = dict(stage="main", min_gib=2.0)


@pytest.mark.parametrize("d,hbm,want", [
    (-3.8, LB, "GO"), (-1.0, LB, "GO"), (-0.9, LB, "REPRICE"), (1.9, LB, "REPRICE"), (2.0, LB, "KILL"),
    (-3.8, None, "INCOMPLETE"), (-3.8, dict(stage="main", min_gib=0.4), "INCOMPLETE"),
    (-3.8, dict(stage="hbm", min_gib=0.4), "KILL"), (-3.8, dict(stage="hbm", min_gib=0.5), "GO"),
    (-3.8, dict(stage="hbm", min_gib=None), "INCOMPLETE")])
def test_frozen_lines(d, hbm, want):
    s = KL.summarize(*_run(d), hbm)
    v = s["shapes"]["24x786432"]
    assert v["d_k1_ms"] == pytest.approx(7.0)  # information: it does not move the verdict
    assert v["d_ms"] == pytest.approx(d) and s["verdict"].startswith(want), s["verdict"]


def test_invalid_below_five_rounds():
    assert KL.summarize(*_run(-3.8, n=4), LB)["verdict"] == "INVALID"
    assert KL.summarize(*_run(-3.8, counts=False), LB)["verdict"] == "INVALID"


@pytest.mark.parametrize("main_gib,hbm_gib,stages,want", [(2.0, None, ["main"], "GO"),
                                                          (0.3, 0.9, ["main", "hbm"], "GO"),
                                                          (None, 0.2, ["main", "hbm"], "KILL")])
def test_launch_stages(tmp_path, monkeypatch, main_gib, hbm_gib, stages, want):
    ran = []

    def launch(a):
        assert FL.MOD == KL.MOD and a.extra_argv == ("--stage", a.stage)
        ran.append(a.stage)
        if a.stage == "main":
            hbm = None if main_gib is None else dict(stage="main", min_gib=main_gib)
            KL.write_result(tmp_path, *_run(-3.8), True, hbm)
            return 0 if main_gib else 4
        (tmp_path / "hbm").mkdir()
        (tmp_path / "hbm" / "hbm.json").write_text(json.dumps(dict(stage="hbm", min_gib=hbm_gib)))
        return 0

    monkeypatch.setattr(FL, "launch", launch)
    mod = FL.MOD
    assert KL.launch(SimpleNamespace(out=str(tmp_path), stage="main", hbm_timeout_s=1.0)) == 0
    assert ran == stages and FL.MOD == mod
    assert json.loads((tmp_path / "result.json").read_text())["summary"]["verdict"].startswith(want)


def test_failed_selftest_or_no_timing_runs_no_second_stage(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(FL, "launch", lambda a: ran.append(a.stage) or 4)
    a = SimpleNamespace(out=str(tmp_path), stage="main", hbm_timeout_s=1.0)
    assert KL.launch(a) == 4 and ran == ["main"]
    KL.write_result(tmp_path, *_run(-3.8), True, None)
    (tmp_path / "selftest_fail.json").write_text("[]")
    assert KL.launch(a) == 4 and ran == ["main"] * 2
    assert DP.MIN_ROUNDS == 5


# ------------------------------------------------------------------------------- --level 4 (the served configs)


@pytest.fixture()
def l4(monkeypatch):
    """`KL.configure(4)`, undone after the test."""
    for k in ("FUSE", "PROFILE", "SHAPES", "ARMS", "GOV_ARM", "ROUNDS", "MAX_ROUNDS", "LEVEL_ARGV"):
        monkeypatch.setattr(KL, k, getattr(KL, k))
    monkeypatch.setattr(FL, "PROFILE", FL.PROFILE)
    monkeypatch.setattr(S, "MTP_K", 3)
    KL.configure(4)
    return KL.configs(S.engine_config(prof=S.PROFILES[KL.PROFILE]))


def test_l4_arms_are_the_served_configs(l4, monkeypatch):
    k3, k1 = l4["k3"], l4["k1"]
    assert FL.PROFILE == KL.PROFILE == "AGENTX_UC_C64_PD_D" and tuple(l4) == tuple(KL.ARMS) == ("k3", "k1")
    assert S.MTP_K == 3 and k3 == dataclasses.replace(S.engine_config(prof=S.PROFILES[KL.PROFILE]),
                                                      arena_tokens=150 * 2048)
    monkeypatch.setattr(S, "MTP_K", 1)
    assert k1 == S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_K1_PD_D"])
    assert (k1.spec_n, k1.dsa_cp_fuse, k3.spec_n, k3.dsa_cp_fuse) == (2, 4, 4, 4)
    assert KL.SHAPES[0] == KL.GOV and all(("spec", B, C) in S.warm_shapes(k1) for B, C in KL.SHAPES)


def test_l4_every_timed_block_runs_level_4(l4, monkeypatch):
    for k in ("CP_FUSE", "CP_FUSE_ROWS", "CP_SITE_WORLD", "CP_COMBINE", "CP_COMBINE_BUCKETS", "arena_scores"):
        monkeypatch.setattr(dsa, k, getattr(dsa, k))  # (restored after the test)
    for k in ("cp_fuse_kernels", "cp_site_kernels", "cp_site_kernel", "cp_combine_kernel"):
        monkeypatch.setattr(dsa, k, lambda *a: (None,) * 8)
    dsa.CP_SITE_WORLD = 32
    served = dsa.arena_scores
    KL.apply_switches(l4)
    assert dsa.arena_scores is served  # (no patch: the served self-test has its own reference form)
    eng = SimpleNamespace()
    for arm, e in l4.items():
        KL.set_arm(eng, l4, arm)
        assert eng.ecfg is e and dsa.CP_COMBINE_BUCKETS == set(e.dsa_cp_combine_buckets)
        for B, C in KL.SHAPES:
            Pl = dsa.cp_local_pages(C, 8) * dsa.PK_PAGE
            assert dsa._fuse_level(4, dsa.cp_select_uses_kernel(B, Pl, 8), B, e.spec_n, Pl) == 4


def test_l4_orders_and_lines(l4):
    assert [KL.visit_order(r) for r in (0, 1)] == [("k3", "k1", "k1", "k3"), ("k1", "k3", "k3", "k1")]
    assert KL.ROUNDS % 2 == KL.MAX_ROUNDS % 2 == 0

    def run(d, **other):
        vs = [dict(round=r, B=B, C=C, arm=arm, chain_ms=v, rr_med_ms=v) for r in range(6) for B, C in KL.SHAPES
              for i, arm in enumerate(KL.visit_order(r))
              for v in [70.0 + 3.0 * i + (other.get(f"s{B}x{C}", d) if arm == "k1" else 0.0)]]
        return KL.summarize(vs, [dict(round=r, counts=True) for r in range(6)], LB)

    assert run(-3.0)["verdict"] == "GO" and run(2.0)["verdict"].startswith("KILL")
    assert run(-0.5)["verdict"].startswith("REPRICE") and run(-3.0, s24x524288=1.9)["verdict"] == "GO"
    assert run(-3.0, s16x786432=2.0)["verdict"].startswith("REPRICE")


def test_l4_selftest_cases(l4, r2_table):
    """The k3 cases the ladder adds exist in k3's own start-up list; k1's cover every served site."""
    k3, k1 = l4["k3"], l4["k1"]
    assert {(B, C) for B, C in ST.cp_site_r2_cases(k3)} & set(KL.SHAPES) and ST.cp_combine_cases(k3)
    from merlin.serving.glm5_flash.service import selftest_k1 as K1

    assert set(KL.SHAPES) <= set(K1.cp_site_n2_cases(k1))


# ------------------------------------------------------------------------- --level 4 --arm k2 (plan 14 step 2)


@pytest.fixture()
def k2(monkeypatch):
    """`KL.configure(4, "k2")`, undone after the test."""
    for k in ("FUSE", "PROFILE", "SHAPES", "ARMS", "GOV_ARM", "ROUNDS", "MAX_ROUNDS", "LEVEL_ARGV", "NEW", "PROFILE_NEW",
              "ARENA_PAGES", "KILL_MS", "GO_MS"):
        monkeypatch.setattr(KL, k, getattr(KL, k))
    monkeypatch.setattr(FL, "PROFILE", FL.PROFILE)
    monkeypatch.setattr(S, "MTP_K", 3)
    KL.configure(4, "k2")
    return KL.configs(S.engine_config(prof=S.PROFILES[KL.PROFILE]))


def test_k2_arms_are_the_served_configs(k2, monkeypatch):
    e3, e2 = k2["k3"], k2["k2"]
    assert tuple(k2) == tuple(KL.ARMS) == ("k3", "k2") and KL.LEVEL_ARGV == ("--level", "4", "--arm", "k2")
    assert S.MTP_K == 3 and e3 == dataclasses.replace(S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_PD_D"]),
                                                      arena_tokens=130 * 2048)
    monkeypatch.setattr(S, "MTP_K", 2)
    assert e2 == S.engine_config(prof=S.PROFILES["AGENTX_UC_C64_K2_PD_D"])
    assert (e2.spec_n, e2.spec_slots, e2.kda_slots) == (3, 8, 25) and e3.lm_head_vp == e2.lm_head_vp == 1
    assert KL.SHAPES[0] == KL.GOV and all(("spec", B, C) in S.warm_shapes(e2) for B, C in KL.SHAPES)
    with pytest.raises(SystemExit):
        KL.configure(2, "k2")


def test_k2_every_timed_block_runs_level_4(k2, monkeypatch):
    for k in ("CP_FUSE", "CP_FUSE_ROWS", "CP_SITE_WORLD", "CP_COMBINE", "CP_COMBINE_BUCKETS", "arena_scores"):
        monkeypatch.setattr(dsa, k, getattr(dsa, k))  # (restored after the test)
    for k in ("cp_fuse_kernels", "cp_site_kernels", "cp_site_kernel", "cp_combine_kernel"):
        monkeypatch.setattr(dsa, k, lambda *a: (None,) * 8)
    dsa.CP_SITE_WORLD = 32
    KL.apply_switches(k2)
    assert dsa.CP_FUSE_ROWS == {(24, 3), (16, 4), (24, 4)}
    eng = SimpleNamespace()
    for arm, e in k2.items():
        KL.set_arm(eng, k2, arm)
        assert eng.ecfg is e and dsa.CP_COMBINE_BUCKETS == set(e.dsa_cp_combine_buckets)
        for B, C in KL.SHAPES:
            Pl = dsa.cp_local_pages(C, 8) * dsa.PK_PAGE
            assert dsa._fuse_level(4, dsa.cp_select_uses_kernel(B, Pl, 8), B, e.spec_n, Pl) == 4
        a = min(DPL.ACCEPT, e.mtp_k)
        assert DPL.iter_plan(e, 24, 262144, "warm").spec["a_in"] == [(a,) * (24 // e.spec_n)] * e.dp
        assert -DPL.START_BACK + (FL.ITERS + 1) * (a + 1) + e.spec_n <= 0


def test_k2_lines(k2):
    def run(d, hbm=LB, **other):
        vs = [dict(round=r, B=B, C=C, arm=arm, chain_ms=v, rr_med_ms=v) for r in range(6) for B, C in KL.SHAPES
              for i, arm in enumerate(KL.visit_order(r))
              for v in [70.0 + 3.0 * i + (other.get(f"s{B}x{C}", d) if arm == "k2" else 0.0)]]
        return KL.summarize(vs, [dict(round=r, counts=True) for r in range(6)], hbm)["verdict"]

    assert KL.visit_order(0) == ("k3", "k2", "k2", "k3")
    assert (KL.GO_MS, KL.KILL_MS, KL.SLOW_MS, KL.HBM_KILL_GIB) == (0.5, 2.5, 2.0, 0.5)
    assert run(0.49) == "GO" and run(0.51).startswith("REPRICE") and run(2.49, s24x262144=0.0).startswith("REPRICE")
    assert run(2.51).startswith("KILL") and run(-2.0, s24x262144=2.01).startswith("REPRICE")
    assert run(-2.0, s24x524288=1.99) == "GO"
    assert run(-2.0, dict(stage="hbm", min_gib=0.49)).startswith("KILL (130 pages")
    assert run(-2.0, None).startswith("INCOMPLETE")


def test_k2_selftest_cases(k2, monkeypatch, r2_table):
    """The cases the ladder insists on are in the k 2 pool's own start-up list; k3's are in k3's."""
    from merlin.serving.glm5_flash.service import selftest_k2 as K2

    e2 = k2["k2"]
    monkeypatch.setattr(dsa, "CP_FUSE", 0)
    with pytest.raises(RuntimeError, match="k2 site self-test cases missing"):
        KL.new_cases(ST, e2)  # (an engine that serves no one-program site)
    for k, v in dict(CP_FUSE=4, CP_FUSE_ROWS=frozenset({(24, 3)}), CP_SITE_WORLD=32).items():
        monkeypatch.setattr(dsa, k, v)
    need = KL.new_cases(ST, e2)
    assert {"kda_chain3_b24"} | {K2.cp_site_n3_case_name(B, C) for B, C in KL.SHAPES} <= need and len(need) == 7
    # (k3's own start-up list holds its site at two of the three buckets)
    assert set(ST.cp_site_r2_cases(k2["k3"])) & set(KL.SHAPES) == {(24, 262144), (24, 786432)}
    assert ST.cp_combine_cases(k2["k3"])
