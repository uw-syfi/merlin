"""glm-agentx-uc-c32 plan 34: bench/m96_probe.py's host-side parts (the device run is the job's): the generic-text owner
tables of the critical rank (j62's steps and item counts), the padded control's tables, the synthetic sweep's item
counts, the frozen statistic and lines, and the brief's device health table."""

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
    items, ranks = [], []
    for b in range(P.STEPS):
        x, wts, ids = P.step_rows(L, M, b, None, gen[L])
        assert x.shape == (M, moe.HIDDEN) and x.dtype == torch.bfloat16 and ids.shape == (M, moe.TOP_K)
        s = P.owner_tables(ids, wts, L, M)
        assert s["load"][s["rank"]] == max(s["load"]) == s["items"]  # the critical rank's tables
        assert s["rank"] == min(r for r in range(P.WORLD) if s["load"][r] == max(s["load"]))
        G, GT, affR, item_e, n, e_first = s["tables"]
        Tb = moe.item_rows(M)
        assert G.shape[1] == M * Tb and int(n) == s["items"]
        if M == P.M_NAT:  # the padded control: the same items, zero gather / scatter columns for rows 96 .. 127
            Gp, GTp, affRp, item_ep, n_p, e_first_p = s["tables_pad"]
            W = G.shape[0] - 1
            assert Gp.shape == (W + 1, moe.PAD_ROWS * Tb) and GTp.shape == (W, Tb * moe.PAD_ROWS)
            Gv = Gp.view(W + 1, moe.PAD_ROWS, Tb)
            assert torch.equal(Gv[:, :M], G.view(W + 1, M, Tb)) and not Gv[:, M:].any()
            assert torch.equal(GTp.view(W, Tb, moe.PAD_ROWS)[..., :M], GT.view(W, Tb, M))
            assert torch.equal(affRp, affR) and torch.equal(item_ep, item_e) and torch.equal(n_p, n)
            assert torch.equal(e_first_p, e_first)
        else:
            assert s["tables_pad"] is None
        items.append(s["items"])
        ranks.append(s["rank"])
    assert items == J62_ITEMS[(L, M)]


@pytest.mark.parametrize("k", P.SWEEP_ITEMS)
def test_sweep_tables_have_k_full_items(k):
    t = P.sweep_tables(k)
    G, GT, affR, item_e, n, e_first = t["tables"]
    assert int(n) == k == t["items"]
    Gv = G[:k].view(k, P.M_NAT, moe.item_rows(P.M_NAT))
    assert (Gv.sum((1, 2)) == 16).all()  # every item holds 16 rows
    assert int(t["tables_pad"][4]) == k


def _win(rnd, L, arm, pos, chain, valid=True, best=None):
    return dict(round=rnd, layer=L, arm=arm, pos=pos, valid=valid, chain_ms=chain,
                best_ms=best or [c + 0.4 for c in chain])


def _round(rnd, p128, n96, n64=0.45, valid=True, steps=P.STEPS):
    """One round's 12 windows: per layer the order's six, with the two reps of an arm at v and v + 0.01 (the better
    one, v, is the statistic's)."""
    out = []
    for L in P.LAYERS:
        seen = {}
        for pos, arm in enumerate(P.ROUND_ORDER[rnd % 2]):
            v = {"P128": p128, "N96": n96, "N64": n64}[arm] + 0.01 * seen.get(arm, 0)
            seen[arm] = seen.get(arm, 0) + 1
            out.append(_win(rnd, L, arm, pos, [v] * steps, valid))
    return out


def test_statistic_and_lines():
    w = _round(0, 0.80, 0.68) + _round(1, 0.80, 0.70) + _round(2, 0.80, 0.69)
    rounds = P.per_round(w)
    assert [r["valid"] for r in rounds] == [True] * 3
    assert rounds[0]["layers"]["3"]["P128_chain_ms"] == 0.80 and rounds[0]["layers"]["3"]["N96_chain_ms"] == 0.68
    assert [r["delta_chain_us"] for r in rounds] == [120.0, 100.0, 110.0]
    v = P.verdict(rounds, True)
    assert v["verdict"] == "GO" and v["governing_us"] == 110.0 and v["valid_rounds"] == [0, 1, 2]
    assert v["per_iteration_ms_42"] == round(110.0 * 42 / 1e3, 3)
    assert v["per_layer_median"]["44"]["N64_chain_ms"] == 0.45
    assert P.verdict(P.per_round(_round(0, 0.80, 0.74) + _round(1, 0.80, 0.74)), True)["verdict"] == "PARTIAL"
    assert P.verdict(P.per_round(_round(0, 0.80, 0.77) + _round(1, 0.80, 0.77)), True)["verdict"] == "KILL"
    assert P.verdict(P.per_round(_round(0, 0.80, 0.70) + _round(1, 0.80, 0.70)), False)["verdict"] == "KILL (bitwise)"
    assert P.verdict(P.per_round(_round(0, 0.80, 0.70)), True)["verdict"].startswith("NOT EVALUATED")
    assert P.verdict(P.per_round(_round(0, 0.80, 0.70) + _round(1, 0.80, 0.70)), None)["verdict"].startswith(
        "NOT EVALUATED")
    # a round with one INVALID window does not count; nor does an incomplete one
    bad = _round(1, 0.80, 0.50)
    bad[3]["valid"] = False
    r = P.per_round(_round(0, 0.80, 0.70) + bad + _round(2, 0.80, 0.68) + _round(3, 0.80, 0.69)[:-1])
    assert [x["valid"] for x in r] == [True, False, True, False]
    v = P.verdict(r, True)
    assert v["valid_rounds"] == [0, 2] and v["governing_us"] == 110.0 and v["verdict"] == "GO"
    # the lines' edges: 90 us is GO, 45 us PARTIAL, below 45 KILL
    for n96, want in ((0.71, "GO"), (0.755, "PARTIAL"), (0.7551, "KILL")):
        assert P.verdict(P.per_round(_round(0, 0.80, n96) + _round(1, 0.80, n96)), True)["verdict"] == want, n96


def test_sweep_fit():
    sw = [dict(arm=arm, pos=i, valid=True, items=list(P.SWEEP_ITEMS),
               chain_ms=[0.065 + k * s + 0.001 * (i % 2) for k in P.SWEEP_ITEMS])
          for i, (arm, s) in enumerate([("P128", 0.072), ("N96", 0.058), ("N96", 0.058), ("P128", 0.072)])]
    fit = P.sweep_fit(sw)
    assert fit["P128"]["slope_ms"] == pytest.approx(0.072) and fit["N96"]["slope_ms"] == pytest.approx(0.058)
    assert fit["delta_slope_us_per_item"] == pytest.approx(14.0)
    assert fit["N96"]["intercept_ms"] == pytest.approx(0.065, abs=1e-4)


def test_health_table():
    h = {f"neuron{d}": {"hw_error_event": P.expected_health(d)["hw_error_event"],
                        "unhealthy_components": P.expected_health(d)["unhealthy_components"]} for d in range(16)}
    assert P.health_deviations(h) == {}
    assert h["neuron0"] == {"hw_error_event": "5", "unhealthy_components": "fabric_error"}
    assert h["neuron10"]["hw_error_event"] == "2"
    assert h["neuron7"] == {"hw_error_event": "1", "unhealthy_components": ""}
    h["neuron9"] = {"hw_error_event": "2", "unhealthy_components": ""}
    assert list(P.health_deviations(h)) == ["neuron9"] and P.health_deviations(h, [8]) == {}
