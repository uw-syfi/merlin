"""bench/m96_probe.py's host-side parts (the device run is the job's). glm-agentx-uc-c32 plan 34 step 1 (j84) and plan
38 step 1: the generic-text owner tables of the critical rank (j62's steps and item counts), the synthetic sweep's item
counts, plan 38's round order, form (b)'s frozen numerics lines, the frozen timing statistic and lines per form, and
the brief's device health table."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.bench import m96_probe as P  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402


@pytest.fixture(scope="module")
def gen():
    z = np.load(P.DATA)
    return {int(L): torch.from_numpy(z["ids"][:, i].astype(np.int64).reshape(-1, moe.TOP_K))
            for i, L in enumerate(z["layers"])}


# j62 (plan 21 step 1, 32 ranks): the served kernel's critical items per step on these generic rows
J62_ITEMS = {(3, 64): [8, 8, 8, 8, 8, 9, 8, 8], (3, 96): [9] * 8, (44, 64): [8] * 8, (44, 96): [9, 9, 9, 9, 8, 9, 8, 8]}


@pytest.mark.parametrize("L,M", sorted(J62_ITEMS))
def test_owner_tables_are_j62s_critical_steps(gen, L, M):
    items = []
    for b in range(P.STEPS):
        x, wts, ids = P.step_rows(L, M, b, None, gen[L])
        assert x.shape == (M, moe.HIDDEN) and x.dtype == torch.bfloat16 and ids.shape == (M, moe.TOP_K)
        s = P.owner_tables(ids, wts, L, M)
        assert s["load"][s["rank"]] == max(s["load"]) == s["items"]  # the critical rank's tables
        assert s["rank"] == min(r for r in range(P.WORLD) if s["load"][r] == max(s["load"]))
        G, GT, affR, item_e, n, e_first = s["tables"]
        Tb = moe.item_rows(M)
        assert G.shape[1] == M * Tb and GT.shape[1] == Tb * M and int(n) == s["items"]
        assert s["aff12"].shape == (M, 12)
        items.append(s["items"])
    assert items == J62_ITEMS[(L, M)]


@pytest.mark.parametrize("k", P.SWEEP_ITEMS)
def test_sweep_tables_have_k_full_items(k):
    t = P.sweep_tables(k)
    G, GT, affR, item_e, n, e_first = t["tables"]
    assert int(n) == k == t["items"]
    Gv = G[:k].view(k, P.M_NAT, moe.item_rows(P.M_NAT))
    assert (Gv.sum((1, 2)) == 16).all()  # every item holds 16 rows


def test_round_order():
    assert P.round_order(P.FORMS, 0) == ["N64", "N96", "L96a", "L96b", "L96b", "L96a", "N96", "N64"]
    assert P.round_order(P.FORMS, 1) == ["N64", "L96b", "L96a", "N96", "N96", "L96a", "L96b", "N64"]
    for forms in (["L96a"], ["L96b"]):  # one form left: j84's ABBA shape
        f = forms[0]
        assert P.round_order(forms, 0) == ["N64", "N96", f, f, "N96", "N64"]
        assert P.round_order(forms, 3) == ["N64", f, "N96", "N96", f, "N64"]
    for rnd in range(4):  # every arm twice per round and layer
        o = P.round_order(P.FORMS, rnd)
        assert sorted(o) == sorted(list(P.ARMS) * 2)


def test_numerics_b_lines():
    def step(d, en, eb):
        return dict(b_maxrel_y=d, n96_vs_fp32=en, l96b_vs_fp32=eb)

    ok = P.numerics_b([step(2e-7, 3e-5, 3e-5), step(9.9e-7, 2e-5, 2e-5 * 1.01 + 0.9e-7)])
    assert ok["ok"] and ok["maxrel"] == 9.9e-7 and ok["ref_margin_min"] > 0
    assert not P.numerics_b([step(1.1e-6, 3e-5, 3e-5)])["maxrel_ok"]  # above 1e-6: KILL (b)
    bad = P.numerics_b([step(1e-7, 3e-5, 3e-5), step(1e-7, 2e-5, 2e-5 * 1.01 + 1.1e-7)])
    assert bad["maxrel_ok"] and not bad["ref_ok"] and not bad["ok"]  # one step above N96's x 1.01 + 1e-7


def _win(rnd, L, arm, pos, chain, valid=True, best=None):
    return dict(round=rnd, layer=L, arm=arm, pos=pos, valid=valid, chain_ms=chain,
                best_ms=best or [c + 0.4 for c in chain])


def _round(rnd, n96, la, lb, n64=0.45, valid=True, steps=P.STEPS, forms=P.FORMS):
    """One round's windows: per layer the order's arms, the two reps of an arm at v and v + 0.01 (the better one, v,
    is the statistic's)."""
    out = []
    for L in P.LAYERS:
        seen = {}
        for pos, arm in enumerate(P.round_order(forms, rnd)):
            v = {"N96": n96, "L96a": la, "L96b": lb, "N64": n64}[arm] + 0.01 * seen.get(arm, 0)
            seen[arm] = seen.get(arm, 0) + 1
            out.append(_win(rnd, L, arm, pos, [v] * steps, valid))
    return out


def test_statistic_and_lines():
    w = _round(0, 0.72, 0.60, 0.59) + _round(1, 0.72, 0.62, 0.61) + _round(2, 0.72, 0.61, 0.60)
    rounds = P.per_round(w, P.FORMS)
    assert [r["valid"] for r in rounds] == [True] * 3
    assert rounds[0]["layers"]["3"]["N96_chain_ms"] == 0.72 and rounds[0]["layers"]["3"]["L96a_chain_ms"] == 0.60
    assert [r["delta_L96a_chain_us"] for r in rounds] == [120.0, 100.0, 110.0]
    assert [r["delta_L96b_chain_us"] for r in rounds] == [130.0, 110.0, 120.0]
    va, vb = P.verdict(rounds, "L96a", True), P.verdict(rounds, "L96b", True)
    assert va["verdict"] == "GO" and va["governing_us"] == 110.0 and va["valid_rounds"] == [0, 1, 2]
    assert vb["verdict"] == "GO" and vb["governing_us"] == 120.0
    assert va["per_iteration_ms_42"] == round(110.0 * 42 / 1e3, 3)
    assert va["per_iteration_ms_45"] == round(110.0 * 45 / 1e3, 3)
    assert va["per_layer_median"]["44"]["N64_chain_ms"] == 0.45
    two = lambda n96, x: P.per_round(_round(0, n96, x, x) + _round(1, n96, x, x), P.FORMS)  # noqa: E731
    assert P.verdict(two(0.72, 0.65), "L96a", True)["verdict"] == "PARTIAL"
    assert P.verdict(two(0.72, 0.68), "L96b", True)["verdict"] == "KILL"
    assert P.verdict(two(0.72, 0.60), "L96a", False)["verdict"] == "KILL (numerics)"
    assert P.verdict(P.per_round(_round(0, 0.72, 0.6, 0.6), P.FORMS), "L96a", True)["verdict"].startswith(
        "NOT EVALUATED")
    assert P.verdict(two(0.72, 0.60), "L96b", None)["verdict"].startswith("NOT EVALUATED")
    # a round with one INVALID window does not count; nor does an incomplete one
    bad = _round(1, 0.72, 0.40, 0.40)
    bad[3]["valid"] = False
    r = P.per_round(_round(0, 0.72, 0.62, 0.62) + bad + _round(2, 0.72, 0.60, 0.60)
                    + _round(3, 0.72, 0.61, 0.61)[:-1], P.FORMS)
    assert [x["valid"] for x in r] == [True, False, True, False]
    v = P.verdict(r, "L96a", True)
    assert v["valid_rounds"] == [0, 2] and v["governing_us"] == 110.0 and v["verdict"] == "GO"
    # the lines' edges: 100 us is GO, 50 us PARTIAL, below 50 KILL
    for la, want in ((0.62, "GO"), (0.67, "PARTIAL"), (0.6701, "KILL")):
        assert P.verdict(two(0.72, la), "L96a", True)["verdict"] == want, la
    # one form killed by its numerics: the other's rounds are complete with its own order
    one = P.per_round(_round(0, 0.72, 0, 0.60, forms=["L96b"]) + _round(1, 0.72, 0, 0.61, forms=["L96b"]), ["L96b"])
    assert [x["valid"] for x in one] == [True, True]
    assert P.verdict(one, "L96b", True)["governing_us"] == 115.0


def test_sweep_fit():
    arms = [("N96", 0.060), ("L96a", 0.047), ("L96b", 0.046), ("L96b", 0.046), ("L96a", 0.047), ("N96", 0.060)]
    sw = [dict(arm=arm, pos=i, valid=True, items=list(P.SWEEP_ITEMS),
               chain_ms=[0.17 + k * s + 0.001 * (i % 2) for k in P.SWEEP_ITEMS]) for i, (arm, s) in enumerate(arms)]
    fit = P.sweep_fit(sw, ["N96", "L96a", "L96b"])
    assert fit["N96"]["slope_ms"] == pytest.approx(0.060) and fit["L96b"]["slope_ms"] == pytest.approx(0.046)
    assert fit["delta_slope_L96a_us_per_item"] == pytest.approx(13.0)
    assert fit["delta_slope_L96b_us_per_item"] == pytest.approx(14.0)
    assert fit["N96"]["intercept_ms"] == pytest.approx(0.17, abs=1e-4)


def test_health_table():
    h = {f"neuron{d}": {"hw_error_event": P.expected_health(d)["hw_error_event"],
                        "unhealthy_components": P.expected_health(d)["unhealthy_components"]} for d in range(16)}
    assert P.health_deviations(h) == {}
    assert h["neuron0"] == {"hw_error_event": "5", "unhealthy_components": "fabric_error"}
    assert h["neuron10"]["hw_error_event"] == "2"
    assert h["neuron7"] == {"hw_error_event": "1", "unhealthy_components": ""}
    h["neuron9"] = {"hw_error_event": "2", "unhealthy_components": ""}
    assert list(P.health_deviations(h)) == ["neuron9"] and P.health_deviations(h, [8]) == {}
