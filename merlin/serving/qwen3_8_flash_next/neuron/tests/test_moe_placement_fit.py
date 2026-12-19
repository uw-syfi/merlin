"""CPU: the static EP placement fit (bench/moe_placement_fit.py, plan 69).

1. The cost model: E[ceil(n / 256)] for n ~ Poisson(lam) against closed forms and a seeded Monte Carlo.
2. The fit: deterministic, every expert placed exactly once, E / ranks experts per rank, experts sorted by id within a
   rank; the swaps never raise the most loaded rank.
3. On synthetic skewed counts (hot experts packed into a few of today's EP16 ranks), the fit beats today's table
   (engine/moe_placement.json) in-sample and on a held-out sample of the same routing.
4. Counts: physical ids under a table map back to the logical counts; the bench dump and raw-id loaders (JSON and
   .npz); the CLI writes a table in the engine's format.
5. The shipped decode table (engine/moe_placement_decode_repo64.json, plan 158): its format, permutations and the
   fit's recorded non-corpus source; the engine loads it through the profile slot.
"""

from __future__ import annotations

import json
from dataclasses import replace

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


def test_parity64_interleave_and_cli_null_table(tmp_path):
    """`--parity64` emits exact bijections interleaved `[p0[0], p1[0], ...]` per EP32 rank, places the 64 hottest
    experts into 64 distinct `(rank, parity)` buckets, beats sorted-32 on `max_n`/`max_nA1`, and handles
    `table: null` dumps via `--served-table` (plus optional `"mtp"` layer)."""
    # Strong Zipf-like counts: 64 hottest experts clearly separated from the rest; put hottest on even ids to hurt sorted-32
    p = np.zeros(E)
    hot = np.arange(0, 128, 2)  # 64 even ids -> collide on parity 0 when sorted within rank
    cold = np.setdiff1d(np.arange(E), hot)
    p[hot] = 100.0 / (np.arange(1, 65) ** 0.35)
    p[cold] = 5.0 / (np.arange(1, len(cold) + 1) ** 0.5)
    c = _sample(p / p.sum(), 800_000, 19)

    pl64 = F.fit_layer_parity(c, ranks=32, nprog=2)
    assert np.array_equal(pl64, F.fit_layer_parity(c.copy(), ranks=32, nprog=2))
    assert sorted(pl64.tolist()) == list(range(E))
    # 64 hottest experts sit in 64 distinct (rank, parity) slots (rank = pos // 16, parity = pos % 2)
    pos = np.argsort(pl64)
    top64 = np.argsort(-c)[:64]
    assert len({(int(pos[e]) // 16, int(pos[e]) % 2) for e in top64}) == 64

    # Refine monotonicity: never raises max_n, and never raises max_nA1 vs refine-only
    cost = F.shares(c, F.PRIOR)
    r_n = F.refine(cost, F.lpt(cost, 64), 64)
    r_p = F.refine_parity(cost, F.lpt(cost, 64), 64)
    ln = np.bincount(r_n, weights=cost, minlength=64)
    lp = np.bincount(r_p, weights=cost, minlength=64)
    assert lp.max() <= ln.max() + 1e-10 * max(float(ln.max()), 1.0)
    a1_n = max(ln[b] - cost[r_n == b].max() for b in range(64))
    a1_p = max(lp[b] - cost[r_p == b].max() for b in range(64))
    assert a1_p <= a1_n + 1e-10 * max(float(a1_n), 1.0)

    # Beats sorted-32 on max_n and max_nA1
    pl32 = F.placement_of(F.refine(cost, F.lpt(cost, 32), 32), 32)
    ev32 = F.evaluate_parity({0: pl32}, {0: c}, ranks=32, nprog=2, rows=768)
    ev64 = F.evaluate_parity({0: pl64}, {0: c}, ranks=32, nprog=2, rows=768)
    assert ev64["mean_max_n"] < ev32["mean_max_n"]
    assert ev64["mean_max_nA1"] < ev32["mean_max_nA1"]

    # CLI with table=null (like j298/routes_E128k.json) + --served-table + optional "mtp" (contiguous source)
    served = F.load_table("moe_placement.json")
    inv0 = np.argsort(served[0])
    c_phys0 = c[served[0]].tolist()  # logical c mapped to physical slots under served[0]
    assert np.array_equal(c_phys0, c[np.argsort(inv0)])
    dump = dict(format=F.COUNTS_FORMAT, table=None,
                sets={"A": dict(rows=1000, phys={"0": c_phys0, "mtp": c.tolist()}),
                      "B": dict(rows=1000, phys={"0": c_phys0, "mtp": c.tolist()})})
    (tmp_path / "j298.json").write_text(json.dumps(dump))
    out = tmp_path / "dec64.json"
    assert F.main(["--parity64", "--counts", str(tmp_path / "j298.json"), "--served-table", "moe_placement.json",
                   "--fit-all", "--out", str(out), "--description", "parity64 test"]) == 0
    doc = json.loads(out.read_text())
    assert doc["ranks"] == 32 and doc["per_rank"] == 16 and doc["fit"]["mode"] == "parity64"
    assert set(doc["phys_to_global"]) == {"0", "mtp"}
    pl64_all = F.fit_layer_parity(2 * c, ranks=32, nprog=2)
    assert np.array_equal(np.asarray(doc["phys_to_global"]["0"]), pl64_all)
    assert np.array_equal(np.asarray(doc["phys_to_global"]["mtp"]), pl64_all)


def test_weights_placement_slot_and_mtp(tmp_path):
    """The engine config's `moe_placement` (a profile's slot, PDDecodeProfile.moe_placement) picks the routed
    experts' table, an explicit path (a bench arm's) wins over it, an engine without one keeps `moe_placement.json`;
    a table may place the MTP layer ("mtp"), and a table that is not a permutation is refused."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    assert W.moe_placement("mtp") is None
    default0 = W.moe_placement(0)
    custom0 = list(reversed(range(E)))
    rng = np.random.default_rng(11)
    custom_mtp = rng.permutation(E).tolist()
    tab = dict(format=F.FORMAT, experts=E, ranks=32, per_rank=16,
               phys_to_global={"0": custom0, "mtp": custom_mtp})
    p = tmp_path / "moe_dec.json"
    p.write_text(json.dumps(tab))

    pre = SimpleNamespace(impls={"moe_routed": "fp8_prefill_v24"}, moe_placement=None)
    dec = SimpleNamespace(impls={"moe_routed": "fused_decode_v2g"}, moe_placement=str(p))
    assert W.placement_for(pre) == W.PLACEMENT_FILE
    assert W.placement_for(SimpleNamespace(impls={})) == W.PLACEMENT_FILE  # no slot at all
    assert W.placement_for(dec) == p
    assert W.placement_for(dec, W.PLACEMENT_FILE) == W.PLACEMENT_FILE  # an explicit table wins
    assert W.moe_placement(0) == default0
    assert W.moe_placement(0, W.placement_for(dec)) == custom0
    assert W.moe_placement("mtp", W.placement_for(dec)) == custom_mtp
    assert W.placement_path("moe_placement.json") == W.PLACEMENT_FILE  # a file name resolves in neuron/engine/

    # the engine profiles' slot: unset in every PROFILES entry (moe_placement.json) and passed to EngineConfig only
    # when set; a deployment's PoolSpec sets it (the served decode pool: test_profiles)
    for name, prof in PROFILES.items():
        if hasattr(prof, "engine_kwargs"):
            assert "moe_placement" not in prof.engine_kwargs(), name
    slot = replace(PROFILES["PD_DECODE_8C_B24_V2G_K3_FP8KV_LA"], moe_placement=str(p))
    assert slot.engine_kwargs()["moe_placement"] == str(p)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(format=F.FORMAT, experts=E, phys_to_global={"0": [0] * E})))
    with pytest.raises(AssertionError):
        W.moe_placement(0, bad)


def test_ids_npz_loader(tmp_path):
    """`--ids PATH.npz:KEY` (a decode route log's .npz, key default "ids") reads the same raw physical ids as the JSON
    form."""
    rng = np.random.default_rng(3)
    ids = rng.integers(0, E, size=(2, 3, 8, F.TOP_K)).astype(np.int16)
    np.savez_compressed(tmp_path / "routes.npz", ids=ids, layers=np.arange(3))
    (tmp_path / "routes.json").write_text(json.dumps(dict(real=ids.tolist())))
    assert np.array_equal(F.load_ids(str(tmp_path / "routes.npz")), ids)
    assert np.array_equal(F.load_ids(str(tmp_path / "routes.npz"), "ids"), ids)
    assert np.array_equal(F.load_ids(str(tmp_path / "routes.json")), ids)


def test_repo64_is_a_noncorpus_parity64_table():
    """engine/moe_placement_decode_repo64.json (plan 158; the served deployment's decode pool's table,
    profiles.PD_200M_DECODE_PLACEMENT) is fitted on non-corpus routes: a decode bench's route log over this
    repository's own sources (job j701). Pinned: the engine's format with 32 ranks of 16 experts; every one of the 48
    layers a permutation of the 512 experts, none equal to moe_placement.json's; no "mtp" entry (the MTP layer keeps
    the contiguous layout); the parity-64 fit's metadata; a recorded source that names none of the AgentX corpus, its
    traces, the harness pool or a served run's routes; the held-out gain over the table the routes were recorded
    under; and the engine's load of it through the profile slot (EngineConfig.moe_placement)."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine import weights as W

    path = F.table_path("moe_placement_decode_repo64.json")
    assert path == W.placement_path(path.name) == W.PLACEMENT_FILE.with_name(path.name)
    doc = json.loads(path.read_text())
    assert doc["format"] == F.FORMAT and doc["experts"] == E and doc["ranks"] == 32 and doc["per_rank"] == 16
    pt = doc["phys_to_global"]
    assert set(pt) == {str(i) for i in range(48)}  # no "mtp": contiguous MTP experts
    tab, dflt = F.load_table(path.name), F.load_table("moe_placement.json")  # every layer a permutation
    assert all(not np.array_equal(tab[i], dflt[i]) for i in range(48))
    fit = doc["fit"]
    assert fit["mode"] == "parity64" and fit["ranks"] == 32 and fit["nprog"] == 2 and fit["rows"] == 768
    src = fit["source"]
    assert src["ids"].endswith("/j701/01-command/a/routes_op16384.npz:ids"), src["ids"]
    assert src["cv"] == "rows" and "repository" in src["note"]
    banned = ("j298", "j295", "j148", "routes_e128k", "agentx_text", "weka", "cc-traces", "coding_pool", "pool_source")
    for field in (src["ids"], src["ids_table"], src["note"], fit["served"]):
        assert not any(b in field.lower() for b in banned), field
    # held out (DP groups 4-7), the fit beats the table the routes were recorded under on the busiest program's rows
    assert fit["cv"]["fit"]["eval_set"]["mean_max_n"] < fit["cv"]["served"]["eval_set"]["mean_max_n"]

    dec = SimpleNamespace(impls={"moe_routed": "fused_decode_v2g"}, moe_placement=path.name)
    assert W.placement_for(dec) == path
    assert W.moe_placement(7, W.placement_for(dec)) == pt["7"]
    assert W.moe_placement("mtp", W.placement_for(dec)) is None
