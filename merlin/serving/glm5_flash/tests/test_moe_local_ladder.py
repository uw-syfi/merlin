"""bench/moe_local_ladder.py's host-side parts (glm-agentx-uc-c32 plan 38 step 2; the device run is the job's): its
shapes against the decode pool's profile, the arms against the item-local switch, the statistic and the PROPOSED lines,
the greedy-id comparison (with its d1 control) and the launcher's reuse of pd_fuse_ladder's."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench import moe_local_ladder as LL
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL
from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.service import settings as S


def test_shapes_and_arms(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)
    e = S.engine_config(prof=S.PROFILES[LL.PROFILE])
    assert e.moe_local == LL.ARMS["loc"] == "a" and LL.ARMS["d1"] == ""
    assert all(B in e.spec_rows and C in e.spec_buckets for B, C in LL.SHAPES)
    assert LL.GOV in LL.SHAPES and LL.CONTROL in LL.SHAPES
    assert e.dp * LL.GOV[0] == 96 and moe.BLOCK_MAX_M < 96 <= moe.ACTIVE_MAX_M  # the item-local width
    assert e.dp * LL.CONTROL[0] == moe.BLOCK_MAX_M  # the control: the M <= 64 kernel in both arms
    assert sorted(LL.ABBA) == ["d1", "d1", "loc", "loc"] and LL.ABBA[0] == LL.ABBA[-1]
    assert all(f in ("",) + moe.LOC_FORMS for f in LL.ARMS.values())


def _visits(rnd, d1, loc, shapes=LL.SHAPES):
    out = []
    for B, C in shapes:
        for i, arm in enumerate(LL.ABBA):
            v = {"d1": d1, "loc": loc}[arm](B, C) + 0.01 * (i % 2)
            out.append(dict(round=rnd, B=B, C=C, arm=arm, chain_ms=v))
    return out


def _ids(eq=True, **over):
    ids = {f"{B}x{C}": dict(equal=eq, blocks_differ=0 if eq else 1, tokens_differ=0 if eq else 2, groups=4, blocks=6)
           for B, C in LL.SHAPES}
    ids.update(over)
    return ids


def test_statistic_and_proposed_lines():
    d1 = lambda B, C: 80.0 if B == 24 else 65.0  # noqa: E731
    vs, rounds = [], []
    for r, gain in enumerate((5.0, 6.0, 5.5, 4.0, 7.0)):
        vs += _visits(r, d1, lambda B, C, g=gain: d1(B, C) - (g if B == 24 else 0.0))
        rounds.append(dict(round=r, counts=True))
    s = LL.summarize(vs, rounds, _ids())
    g = s["shapes"]["24x786432"]
    assert s["counting_rounds"] == 5 and g["rounds"] == 5 and g["improve_ms"] == pytest.approx(5.5)
    assert s["shapes"]["16x786432"]["improve_ms"] == pytest.approx(0.0)
    assert s["verdict"] == "GO" and s["conditions"]["control_16_786k"] == pytest.approx(0.0)
    s = LL.summarize(vs, rounds, _ids(eq=False))  # form a is bitwise: any id difference KILLs
    assert s["verdict"].startswith("KILL (the arms' greedy ids differ")
    s = LL.summarize(vs, rounds, _ids(eq=None))  # the d1 control disagreed: not comparable, never GO
    assert s["verdict"] == "PARTIAL (greedy ids not comparable)"
    s = LL.summarize(vs, rounds, _ids(), selftest_ok=False)
    assert s["verdict"].startswith("KILL (a startup self-test failed")
    small = []
    for r in range(5):
        small += _visits(r, d1, lambda B, C: d1(B, C) - (1.0 if B == 24 else 0.0))
    assert LL.summarize(small, rounds, _ids())["verdict"].startswith("KILL (24-row 786k improvement 1.00 ms")
    mid = []
    for r in range(5):
        mid += _visits(r, d1, lambda B, C: d1(B, C) - (3.0 if B == 24 else 0.0))
    assert LL.summarize(mid, rounds, _ids())["verdict"] == "PARTIAL"
    few = [dict(round=r, counts=r < DP.MIN_ROUNDS - 1) for r in range(5)]  # below MIN_ROUNDS counting rounds
    assert LL.summarize(vs, few, _ids())["verdict"] == "INVALID"


def test_compare_and_ids_equal():
    a = [[(2, 11, 12, 13, 14), (3, 21, 22, 23, 24)], [(1, 31, 32, 33, 34), (2, 41, 42, 43, 44)]]
    assert LL.compare_ids(a, [list(g) for g in a]) == dict(equal=True, blocks_differ=0, tokens_differ=0, groups=2,
                                                         blocks=4)
    b = [list(g) for g in a]
    b[1][0] = (1, 31, 99, 33, 98)
    c = LL.compare_ids(a, b)
    assert not c["equal"] and c["blocks_differ"] == 1 and c["tokens_differ"] == 2
    assert not LL.compare_ids(a, a[:1])["equal"]  # a missing group is not equal
    assert LL.ids_equal(_ids()) is True and LL.ids_equal(_ids(eq=False)) is False
    assert LL.ids_equal({}) is None and LL.ids_equal(_ids(eq=None)) is None
    mixed = _ids(**{"24x131072": dict(equal=None), "24x786432": dict(equal=False)})
    assert LL.ids_equal(mixed) is False  # a difference wins over a shape that was not comparable


def test_launcher_reuses_the_fused_ladders(monkeypatch):
    seen = {}

    def fake_spawn(a, out, comm_port):
        seen["mod"] = FL.MOD
        return {"rc": [0], "stopped": None, "seconds": 0.0, "selftest_fail": []}

    monkeypatch.setattr(LL, "_FL_SPAWN", fake_spawn)
    assert LL.spawn(SimpleNamespace(), None, 0)["rc"] == [0]
    assert seen["mod"] == LL.MOD and FL.MOD == LL._FL_MOD  # its ranks run this module; FL's name restored
    assert FL.PROFILE == LL.PROFILE and FL.spawn is not LL.spawn  # FL's launcher is only rerouted inside launch()


# ---------------------------------------------------- the greedy-id geometry (plan 25 step 1e's served-like layout)


def test_served_like_layout(monkeypatch):
    """Every shape's id layout (`layout`, plan 25's bench/dcheck.py): block i in request slot i + 1, extents disjoint,
    past the scratch stripe, each holding its positions start .. start + 7, all inside D's arena; the deep buckets one
    deep block beside 1-stripe shallow blocks, 131k six 8-stripe extents (dcheck's documented bases)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    monkeypatch.setattr(S, "MTP_K", 3)
    e = S.engine_config(prof=S.PROFILES[LL.PROFILE])
    cp, St = e.arena_cp, dsa.stripe(e.arena_cp)
    assert cp == 8 and St == 16384
    for B, C in LL.SHAPES:
        P = B // e.spec_n
        lay = LL.layout(C, P, cp)
        assert len(lay) == P and lay[0][0] == St  # nothing on the scratch stripe
        for (b, ext, s) in lay:
            assert b % St == 0 and ext % St == 0 and 0 <= s and s + 8 <= ext
        for (b0, e0, _), (b1, _, _) in zip(lay, lay[1:]):
            assert b0 + e0 <= b1  # disjoint
        assert lay[-1][0] + lay[-1][1] <= e.arena_tokens * cp  # inside the 90-stripe logical arena
        if C >= 393216:
            assert lay[0] == (St, -(-C // St) * St, C - 72)
            assert all(x == (lay[0][0] + lay[0][1] + i * St, St, LL.SHALLOW_POS) for i, x in enumerate(lay[1:]))
        else:
            assert [b // St for b, _, _ in lay] == [1, 9, 17, 25, 33, 41] and all(s == C - 72 for _, _, s in lay)
    assert LL.SHALLOW_POS % 8 == 0 and (C - 72) % 8 == 0


def test_served_plan_fields(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 3)
    e = S.engine_config(prof=S.PROFILES[LL.PROFILE])
    B, C = LL.GOV
    lay = LL.layout(C, B // e.spec_n, e.arena_cp)
    p = LL.served_plan(e, B, C, lay)
    sp, P = p.spec, B // e.spec_n
    assert p.shape == ("spec", B, C) and len(sp["slots"]) == e.dp
    assert all(sl == tuple(range(1, P + 1)) for sl in sp["slots"])  # block i in request slot i + 1
    assert all(k == tuple(tuple(e.kslot(s, j) for j in range(e.kda_ring)) for s in range(1, P + 1)) for k in sp["kall"])
    assert all(b == tuple(x[0] for x in lay) for b in sp["base"])
    assert all(tuple(f[0] for f in g) == tuple(x[2] for x in lay) for g in sp["fresh"])  # each block's own position
    assert all(len(f) == e.spec_n + 2 for g in sp["fresh"] for f in g)
    q = LL.served_plan(e, B, C, lay)
    assert q.spec["fresh"] == sp["fresh"]  # fixed tokens: every arm verifies the same ids


def test_touched_rows_cover_every_written_row():
    """Over the cp ranks the touched rows hold each block's positions start .. start + 7 exactly once (their owner) and
    its pools q0, q0 + 1, plus every rank's scratch page and pools."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    cp = 8
    for B, C in LL.SHAPES:
        lay = LL.layout(C, B // 4, cp)
        per = [LL.touched_rows(lay, cp, r) for r in range(cp)]
        for lr, pr in per:
            assert set(range(dsa.ARENA_PAGE)) <= set(lr) and set(range(dsa.PK_PAGE)) <= set(pr)
        for b, _, s in lay:
            for k in range(8):
                L = b + s + k
                owners = [r for r in range(cp) if LL._phys(L, cp, r, dsa.ARENA_PAGE) in per[r][0]]
                assert owners == [(L // dsa.ARENA_PAGE) % cp], (B, C, L, owners)


def test_save_and_restore_regions_round_trip():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(1)
    arenas = [(torch.randn(64, 8, generator=g), torch.randn(4, 8, generator=g), torch.randn(4, 8, generator=g),
               torch.randn(16, 8, generator=g)) for _ in range(2)]
    lr, pr = torch.tensor([0, 3, 9], dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32)
    ref = [tuple(t.clone() for t in a) for a in arenas]
    saved = LL.r_save(arenas, lr, pr)
    for lat, rik, rig, pk in arenas:  # an iteration's writes
        lat[lr.long()] += 1.0
        rik.zero_()
        rig.fill_(7.0)
        pk[pr.long()] -= 2.0
    LL.r_load(arenas, saved, lr, pr)
    assert all(torch.equal(x, y) for a, b in zip(arenas, ref) for x, y in zip(a, b))
    convs, ssms = [torch.randn(3, 4, generator=g)], [torch.randn(3, 2, 2, 2, generator=g)]
    c0, s0 = LL.r_kclone(convs, ssms)
    keep = (convs[0].clone(), ssms[0].clone())
    convs[0].mul_(3.0)
    ssms[0].zero_()
    LL.r_kload(convs, ssms, c0, s0)
    assert torch.equal(convs[0], keep[0]) and torch.equal(ssms[0], keep[1])


def test_ids_record_reset_control():
    a = [[(2, 11, 12, 13, 14), (3, 21, 22, 23, 24)]]
    b = [[(2, 11, 12, 13, 14), (3, 21, 99, 23, 24)]]
    r = LL.ids_record([a, a, a], True, True)
    assert r["equal"] is True and r["control_equal"] and r["outputs_bitwise_all_ranks"]
    r = LL.ids_record([a, b, a], False, True)  # the arms differ, the control holds: a real difference (KILL)
    assert r["equal"] is False and r["control_equal"] and r["tokens_differ"] == 1
    r = LL.ids_record([a, b, b], False, False)  # the two d1 iterations disagree: NOT COMPARABLE, never KILL
    assert r["equal"] is None and not r["control_equal"]
    r = LL.ids_record([a, a, a], True, False)  # same ids but a rank's d1 outputs differ: the reset is not trusted
    assert r["equal"] is None and r["control_ids_equal"] and not r["control_outputs_all_ranks"]
    assert LL.IDS_ARMS == ("d1", "loc", "d1")
