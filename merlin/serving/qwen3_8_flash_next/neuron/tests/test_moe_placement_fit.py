"""CPU: the static EP placement fit (bench/moe_placement_fit.py, plan 69).

1. The cost model: E[ceil(n / 256)] for n ~ Poisson(lam) against closed forms and a seeded Monte Carlo.
2. The fit: deterministic, every expert placed exactly once, E / ranks experts per rank, experts sorted by id within a
   rank; the swaps never raise the most loaded rank.
3. On synthetic skewed counts (hot experts packed into a few of today's EP16 ranks), the fit beats today's table
   (engine/moe_placement.json) in-sample and on a held-out sample of the same routing.
4. Counts: physical ids under a table map back to the logical counts; the bench dump and raw-id loaders; the CLI
   writes a table in the engine's format.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from merlin.serving.qwen3_8_flash_next.neuron.bench import moe_placement_fit as F

E, R = F.E, F.RANKS


def _skewed_shares(seed=0):
    """A skewed routing: Zipf-like shares (the hottest expert ~3.5%, under a rank's 1/16), the 48 hottest experts
    packed into today's slots of 3 EP16 ranks."""
    rng = np.random.default_rng(seed)
    served = F.load_table("moe_placement.json")[0]
    p = 1.0 / np.arange(1, E + 1) ** 0.6
    hot_slots = np.concatenate([np.arange(32 * r, 32 * r + 16) for r in (2, 7, 11)])  # 48 slots on ranks 2, 7, 11
    order = np.concatenate([served[hot_slots], np.setdiff1d(served, served[hot_slots])])
    shares = np.zeros(E)
    shares[order] = p
    shares *= rng.uniform(0.8, 1.2, E)
    return shares / shares.sum()


def _sample(shares, n, seed):
    return np.random.default_rng(seed).multinomial(n, shares).astype(np.float64)


def test_poisson_ceil_mean():
    lam = np.array([0.0, 1e-3, 0.5, 256.0, 2560.0, 9000.0])
    got = F.poisson_ceil_mean(lam, 256)
    assert got[0] == 0.0
    assert got[1] == pytest.approx(1 - np.exp(-1e-3), rel=1e-6)  # ceil(n / 256) = 1 for 1 <= n <= 256
    assert got[2] == pytest.approx(1 - np.exp(-0.5), rel=1e-9)
    rng = np.random.default_rng(1)
    for x, g in zip(lam[3:], got[3:]):
        mc = np.ceil(rng.poisson(x, 400_000) / 256).mean()
        assert g == pytest.approx(mc, abs=4e-3), x
    assert np.all(np.diff(got) > 0)
    # a cold expert pays its pad unit: E[ceil(n / 256)] ~ 1 at lam = 5, not lam / 256
    c = np.full(E, 5.0)
    c[0] = 5.0 * (F.STEP_ROWS * F.TOP_K - 5.0 * (E - 1)) / 5.0  # every other expert at lam = 5
    u = F.expected_units(c, prior=0.0)
    assert u[1] == pytest.approx(1 - np.exp(-5.0), rel=1e-9) and u[1] > 40 * 5.0 / 256


def test_fit_is_deterministic_and_a_capacity_respecting_permutation():
    c = _sample(_skewed_shares(), 400_000, 3)
    a = F.fit_layer(c)
    b = F.fit_layer(c.copy())
    assert np.array_equal(a, b)
    assert sorted(a.tolist()) == list(range(E))
    blocks = a.reshape(R, E // R)
    assert all(np.all(np.diff(x) > 0) for x in blocks)  # sorted by id within a rank
    rank_of = F.lpt(F.expected_units(c))
    assert np.array_equal(np.bincount(rank_of, minlength=R), np.full(R, E // R))
    # tables of several layers: the same per layer whatever the dict order
    t1 = F.fit_table({0: c, 5: c[::-1].copy()})
    t2 = F.fit_table({5: c[::-1].copy(), 0: c})
    assert all(np.array_equal(t1[k], t2[k]) for k in (0, 5))
    with pytest.raises(AssertionError):
        F.lpt(np.ones(E), ranks=R, per_rank=E // R - 1)


def test_refine_never_raises_the_max():
    rng = np.random.default_rng(4)
    for seed in range(5):
        cost = rng.gamma(0.6, 2.0, E)
        start = rng.permutation(np.repeat(np.arange(R), E // R))
        out = F.refine(cost, start)
        before = np.bincount(start, weights=cost, minlength=R)
        after = np.bincount(out, weights=cost, minlength=R)
        assert after.max() <= before.max() + 1e-9
        assert np.array_equal(np.bincount(out, minlength=R), np.full(R, E // R))
        u = np.sort(cost)
        lb = max(u.sum() / R, u[-1] + u[:E // R - 1].sum()) / (u.sum() / R)
        assert after.max() / after.mean() < lb + 0.03, (seed, lb)  # swaps alone reach near the bound
        lp = F.refine(cost, F.lpt(cost))
        assert np.bincount(lp, weights=cost, minlength=R).max() <= after.max() + cost.max()


def test_fit_beats_todays_table_in_sample_and_held_out():
    shares = _skewed_shares()
    served = F.load_table("moe_placement.json")
    fit_c = {L: _sample(shares, 80_000, 10 + L) for L in range(4)}
    eval_c = {L: _sample(shares, 80_000, 100 + L) for L in range(4)}
    fit, rep = F.cross_validate(fit_c, eval_c, served)
    for s in ("fit_set", "eval_set"):
        sv, ft = rep["served"][s], rep["fit"][s]
        assert sv["units_max_mean"] > 1.3 and sv["rows_max_mean"] > 1.5, sv  # the hot ranks
        assert ft["units_excess"] < 0.35 * sv["units_excess"] and ft["rows_max_mean"] < 1.2, (sv, ft)
    # in-sample, within 1% of a lower bound: every expert costs >= its own units, so the rank holding the costliest
    # expert holds at least it + the E / R - 1 cheapest others (a cold expert pays its unit)
    for L, c in fit_c.items():
        u = np.sort(F.expected_units(c))
        lb = max(u.sum() / R, u[-1] + u[:E // R - 1].sum()) / (u.sum() / R)
        assert rep["fit"]["fit_set"]["per_layer_units_max_mean"][L] <= lb + 0.01, (L, lb)
    # the oracle (fitted on the evaluation set) bounds the held-out fit from below, up to sampling noise
    assert rep["oracle"]["eval_set"]["units_max_mean"] <= rep["fit"]["eval_set"]["units_max_mean"] + 0.01
    assert 1.0 < rep["fit"]["eval_set"]["rows_noise_floor"] < 1.04  # 80k assignments per layer


def test_counts_from_ids_and_dump_map_physical_to_logical():
    served = F.load_table("moe_placement.json")
    rng = np.random.default_rng(7)
    logical = rng.integers(0, E, size=(6, 3, 8, F.TOP_K))  # [step][layer][row][k] logical ids
    inv = {L: np.argsort(served[L]) for L in range(3)}       # logical -> physical slot
    phys = np.stack([inv[L][logical[:, L]] for L in range(3)], 1)
    c = F.counts_from_ids(phys.tolist(), served, cv="rows")
    for L in range(3):
        assert np.array_equal(c["all"][L], np.bincount(logical[:, L].ravel(), minlength=E))
        assert np.array_equal(c["fit"][L], np.bincount(logical[:, L, :4].ravel(), minlength=E))
        assert np.array_equal(c["eval"][L], np.bincount(logical[:, L, 4:].ravel(), minlength=E))
    s = F.counts_from_ids(phys.tolist(), served, cv="steps")
    assert np.array_equal(s["fit"][1], np.bincount(logical[0::2, 1].ravel(), minlength=E))
    doc = dict(format=F.COUNTS_FORMAT, table="moe_placement.json",
               sets={"A": dict(rows=48, phys={str(L): np.bincount(phys[:, L].ravel(), minlength=E).tolist()
                                              for L in range(3)})})
    d = F.counts_from_dump(doc)
    assert all(np.array_equal(d["A"][L], c["all"][L]) for L in range(3))
    # under the identity table physical == logical
    ident = F.identity_table(range(3))
    assert np.array_equal(F.counts_from_ids(logical.tolist(), ident)["all"][2],
                          np.bincount(logical[:, 2].ravel(), minlength=E))


def test_cli_writes_an_engine_table(tmp_path):
    shares = _skewed_shares(1)
    served = F.load_table("moe_placement.json")
    inv = np.argsort(served[0])

    def phys_counts(seed):  # physical counts under today's table
        return np.bincount(inv[np.repeat(np.arange(E), _sample(shares, 50_000, seed).astype(int))],
                           minlength=E).tolist()

    dump = dict(format=F.COUNTS_FORMAT, table="moe_placement.json",
                sets={s: dict(rows=5000, phys={str(L): phys_counts(10 * L + k) for L in (0, 1)})
                      for k, s in enumerate("AB")})
    (tmp_path / "dump.json").write_text(json.dumps(dump))
    out, rep = tmp_path / "t.json", tmp_path / "r.json"
    assert F.main(["--counts", str(tmp_path / "dump.json"), "--out", str(out), "--report", str(rep),
                   "--description", "test"]) == 0
    doc = json.loads(out.read_text())
    assert doc["format"] == F.FORMAT and doc["experts"] == E and doc["ranks"] == R and doc["per_rank"] == E // R
    assert sorted(doc["phys_to_global"]) == ["0", "1"]
    assert doc["fit"]["pred_units_max_mean"]["0"] < 1.15
    t = F.load_table(out)
    assert all(sorted(v.tolist()) == list(range(E)) for v in t.values())
    r = json.loads(rep.read_text())
    assert r["fit"]["eval_set"]["units_max_mean"] < r["served"]["eval_set"]["units_max_mean"]
