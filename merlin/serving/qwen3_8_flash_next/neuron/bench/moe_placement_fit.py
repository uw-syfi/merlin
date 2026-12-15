"""Static EP expert placement fitted to routing counts (plan 69): es_dr unit-cost LPT, pairwise swaps, held-out
cross-validation, written in the engine's table format (engine/moe_placement*.json; weights.moe_placement).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.moe_placement_fit --counts dump.json --fit-set A \
        --eval-set B --out table.json
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.moe_placement_fit --ids routes.json:real \
        --ids-table moe_placement.json --cv rows --out table.json        # j148's raw router ids

Cost (ops/moe_esplit.py): es_dr's time on a rank follows its units, (expert, S block of <= 128 rows, M block of <= 128
rows), each one load of the expert's x8pc weights (~4.9 MB) or its PE work, whichever bounds it. Per expert e with an
assignment share p_e, the step's n_e ~ Poisson(p_e x 8192 rows x 10) and its cost is u_e = E[ceil(n_e / 256)]: the
expectation over steps (not ceil of the mean), so a cold expert still pays its pad unit. p_e = (c_e + prior) / sum
from the counts c_e (logical expert ids), with a pseudo-count prior per expert so that an unseen expert is not free.

Fit, per layer: LPT over `ranks` ranks of E / ranks experts each (experts by decreasing u_e, ties by id, each to the
least-loaded rank with room, ties by rank), then pairwise swaps (an expert of the most loaded rank against one of
another rank) while a swap lowers that rank below its load and keeps the other below it, best swap first. Every
choice is ordered, so the fit is deterministic. EP rank r owns physical slots [r E / ranks, (r + 1) E / ranks) and
holds its experts sorted by id (SlicedCheckpoint reads runs of consecutive ids).

Counts: logical (global) expert ids per layer. The router emits physical ids (weights.py permutes the gate rows by the
served table), so physical counts are mapped through the table they were taken under (phys_to_global).
- The bench dump (bench_pd_prefill --routes-dump): {"format": COUNTS_FORMAT, "table": name, "sets": {set: {"rows": n,
  "phys": {layer: [E counts]}}}}.
- Raw ids (gap_probe's routes.json): key -> [step][layer][row][k] physical ids under --ids-table.

Report (per table: the served one, the fit, and an oracle fitted on the evaluation set itself), on the fit set and on
the held-out set:
- rows_max_mean: per layer the rank-load max / mean in assignments (the planner's j148 metric), averaged over layers;
- units_max_mean: the same for the expected es_dr units (the fit's objective) at the set's own shares;
- *_excess: sum over layers of (max - mean) / sum of mean: the share of the MoE stage every rank waits for the
  slowest, the straggler term plan 69 targets;
- rows_noise_floor: the rows_max_mean of a perfectly balanced placement at the set's sample size (uniform draws).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

E = 512
TOP_K = 10
STEP_ROWS = 8192  # PD_PREFILL_4C: world-gathered MoE rows per prefill step (4 chips x 4 windows x 512)
UNIT_ROWS = 256   # one es_dr unit: an S block and an M block of <= 128 rows each (moe_esplit.PMAX)
RANKS = 16        # PD_PREFILL_4C's EP16
PRIOR = 1.0
FORMAT = "flashnext MoE expert placement v1"
COUNTS_FORMAT = "flashnext MoE route counts v1"
ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
_EPS = 1e-9


# ------------------------------------------------------------------------------------------- tables
def table_path(name) -> Path:
    """A placement table: an absolute path, a file name in engine/ (weights.placement_path's rule), else a path
    relative to the working directory."""
    p = Path(name)
    return p if p.is_absolute() or not (ENGINE_DIR / p).is_file() else ENGINE_DIR / p


def load_table(name) -> dict[int, np.ndarray]:
    """{layer: phys_to_global [E]} of a table file; every layer a permutation of 0..E-1."""
    tab = json.loads(table_path(name).read_text())
    out = {int(k): np.asarray(v, dtype=np.int64) for k, v in tab["phys_to_global"].items()}
    for k, v in out.items():
        assert sorted(v.tolist()) == list(range(tab["experts"])), (name, k)
    return out


def identity_table(layers=range(48)) -> dict[int, np.ndarray]:
    return {int(i): np.arange(E) for i in layers}


def table_doc(pls: dict, ranks: int, description: str, fit: dict | None = None) -> dict:
    """The engine's table format (weights._placement_table reads phys_to_global and experts)."""
    for k, pl in pls.items():
        assert sorted(int(x) for x in pl) == list(range(E)), k
    doc = dict(format=FORMAT, experts=E, ranks=ranks, per_rank=E // ranks, description=description,
               phys_to_global={str(k): [int(x) for x in pls[k]] for k in sorted(pls)})
    if fit is not None:
        doc["fit"] = fit
    return doc


# ------------------------------------------------------------------------------------------- cost model
_LG = np.zeros(0)


def _lgamma1(nmax: int) -> np.ndarray:
    """lgamma(n + 1) for n = 0..nmax (cached, grown on demand)."""
    global _LG
    if len(_LG) <= nmax:
        _LG = np.array([math.lgamma(k + 1.0) for k in range(max(nmax + 1, 2 * len(_LG)))])
    return _LG


def poisson_ceil_mean(lam, unit: int = UNIT_ROWS) -> np.ndarray:
    """E[ceil(n / unit)] for n ~ Poisson(lam), per entry (a window of +-12 sigma; the mass outside is < 1e-30)."""
    lam = np.asarray(lam, dtype=np.float64)
    out = np.zeros(lam.shape)
    for i, x in enumerate(lam.flat):
        if x <= 0:
            continue
        s = math.sqrt(x)
        lo, hi = max(0, int(x - 12 * s) - 1), int(x + 12 * s) + unit + 1
        n = np.arange(lo, hi + 1)
        p = np.exp(n * math.log(x) - x - _lgamma1(hi)[lo:hi + 1])
        out.flat[i] = float((p * np.ceil(n / unit)).sum() / p.sum())
    return out


def shares(counts, prior: float = PRIOR) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64) + prior
    return c / c.sum()


def expected_units(counts, prior: float = PRIOR, rows: int = STEP_ROWS, unit: int = UNIT_ROWS) -> np.ndarray:
    """u_e = E[ceil(n_e / unit)], n_e ~ Poisson(p_e x rows x TOP_K): one prefill step's es_dr units per expert."""
    return poisson_ceil_mean(shares(counts, prior) * rows * TOP_K, unit)


# ------------------------------------------------------------------------------------------- fit
def lpt(cost, ranks: int = RANKS, per_rank: int | None = None) -> np.ndarray:
    """rank_of [E]: experts by decreasing cost (ties by id), each to the least-loaded rank with room (ties: the
    lowest rank)."""
    cost = np.asarray(cost, dtype=np.float64)
    n_e = len(cost)
    per_rank = per_rank or n_e // ranks
    assert per_rank * ranks == n_e, (n_e, ranks, per_rank)
    order = np.lexsort((np.arange(n_e), -cost))
    load, n, rank_of = np.zeros(ranks), np.zeros(ranks, dtype=np.int64), np.full(n_e, -1, dtype=np.int64)
    for e in order:
        room = np.flatnonzero(n < per_rank)
        r = int(room[np.argmin(load[room])])
        rank_of[e] = r
        load[r] += cost[e]
        n[r] += 1
    return rank_of


def refine(cost, rank_of, ranks: int = RANKS, max_iter: int = 100_000) -> np.ndarray:
    """Pairwise swaps: while the most loaded rank r can trade an expert a for an expert b of another rank so that
    both end below r's load, take the swap with the lowest resulting max of the pair (first in (a, b) order). The
    sorted load vector falls lexicographically at every swap, so it terminates; ranks keep their sizes."""
    cost = np.asarray(cost, dtype=np.float64)
    rank_of = np.array(rank_of, dtype=np.int64)
    load = np.bincount(rank_of, weights=cost, minlength=ranks)
    for _ in range(max_iter):
        r = int(np.argmax(load))
        top = load[r]
        a = np.flatnonzero(rank_of == r)
        b = np.flatnonzero(rank_of != r)
        d = cost[a][:, None] - cost[b][None, :]
        worst = np.maximum(top - d, load[rank_of[b]][None, :] + d)
        ok = worst < top - _EPS * max(top, 1.0)
        if not ok.any():
            break
        i, j = divmod(int(np.argmin(np.where(ok, worst, np.inf))), len(b))
        ea, eb = int(a[i]), int(b[j])
        ro = int(rank_of[eb])
        rank_of[ea], rank_of[eb] = ro, r
        load[r] -= d[i, j]
        load[ro] += d[i, j]
    return rank_of


def placement_of(rank_of, ranks: int = RANKS) -> np.ndarray:
    """phys_to_global [E]: rank r's experts, sorted by id, at slots [r E / ranks, (r + 1) E / ranks)."""
    rank_of = np.asarray(rank_of)
    pl = np.concatenate([np.flatnonzero(rank_of == r) for r in range(ranks)])
    assert len(pl) == len(rank_of) and sorted(pl.tolist()) == list(range(len(rank_of)))
    return pl


def fit_layer(counts, ranks: int = RANKS, prior: float = PRIOR, rows: int = STEP_ROWS) -> np.ndarray:
    """phys_to_global [E] of one layer from its logical expert counts."""
    cost = expected_units(counts, prior, rows)
    return placement_of(refine(cost, lpt(cost, ranks), ranks), ranks)


def fit_table(counts_by_layer: dict, ranks: int = RANKS, prior: float = PRIOR, rows: int = STEP_ROWS) -> dict:
    return {int(k): fit_layer(c, ranks, prior, rows) for k, c in sorted(counts_by_layer.items())}


# ------------------------------------------------------------------------------------------- evaluation
def rank_sums(values, pl, ranks: int = RANKS) -> np.ndarray:
    """Per EP rank the sum of a per-expert value (logical ids) under phys_to_global pl (rank = slot // (E / ranks))."""
    v = np.asarray(values, dtype=np.float64)[np.asarray(pl)]
    return v.reshape(ranks, -1).sum(1)


def balance(values, pl, ranks: int = RANKS) -> float:
    s = rank_sums(values, pl, ranks)
    return float(s.max() / s.mean()) if s.mean() > 0 else 1.0


def noise_floor(n: int, ranks: int = RANKS, draws: int = 64) -> float:
    """E[max / mean] of the rank loads of n assignments spread uniformly at random over the ranks (fixed seed): the
    rows_max_mean a perfectly balanced placement still shows at that sample size."""
    if n <= 0:
        return 1.0
    x = np.random.default_rng(0).multinomial(n, [1.0 / ranks] * ranks, size=draws)
    return float((x.max(1) / (n / ranks)).mean())


def evaluate(table: dict, counts_by_layer: dict, ranks: int = RANKS, prior: float = PRIOR,
             rows: int = STEP_ROWS) -> dict:
    """Balance of `table` on a counts set (module docstring, Report); per_layer: unit max / mean by layer."""
    out = dict(layers=0, rows_max_mean=0.0, units_max_mean=0.0, rows_noise_floor=0.0)
    ex = dict(rows=[0.0, 0.0], units=[0.0, 0.0])
    per_layer = {}
    for k, c in sorted(counts_by_layer.items()):
        pl = table[int(k)]
        out["rows_noise_floor"] += noise_floor(int(round(float(np.sum(c)))), ranks)
        u = expected_units(c, prior, rows)
        for name, v in (("rows", np.asarray(c, dtype=np.float64)), ("units", u)):
            s = rank_sums(v, pl, ranks)
            m = s.max() / s.mean() if s.mean() > 0 else 1.0
            out[f"{name}_max_mean"] += m
            ex[name][0] += s.max() - s.mean()
            ex[name][1] += s.mean()
            if name == "units":
                per_layer[int(k)] = round(float(m), 4)
        out["layers"] += 1
    n = max(out["layers"], 1)
    out["rows_noise_floor"] = round(out["rows_noise_floor"] / n, 4)
    for name in ("rows", "units"):
        out[f"{name}_max_mean"] = round(out[f"{name}_max_mean"] / n, 4)
        out[f"{name}_excess"] = round(ex[name][0] / ex[name][1], 4) if ex[name][1] else 0.0
    out["units_per_step_mean_rank"] = round(ex["units"][1] / n, 2)  # mean rank's units per layer and step
    out["per_layer_units_max_mean"] = per_layer
    return out


def cross_validate(fit_counts: dict, eval_counts: dict, served: dict, ranks: int = RANKS, prior: float = PRIOR,
                   rows: int = STEP_ROWS) -> tuple[dict, dict]:
    """(the table fitted on fit_counts, report): served / fit / oracle (fitted on eval_counts) on both sets."""
    fit = fit_table(fit_counts, ranks, prior, rows)
    oracle = fit_table(eval_counts, ranks, prior, rows)
    rep = {}
    for name, tab in (("served", served), ("fit", fit), ("oracle", oracle)):
        rep[name] = dict(fit_set=evaluate(tab, fit_counts, ranks, prior, rows),
                         eval_set=evaluate(tab, eval_counts, ranks, prior, rows))
    return fit, rep


# ------------------------------------------------------------------------------------------- counts
def to_logical(phys_counts, pl) -> np.ndarray:
    """Physical-id counts under phys_to_global pl -> logical counts (logical pl[p] gets physical p's)."""
    out = np.zeros(E, dtype=np.float64)
    out[np.asarray(pl)] = np.asarray(phys_counts, dtype=np.float64)
    return out


def counts_from_dump(doc: dict, table: dict | None = None) -> dict:
    """{set: {layer: logical counts}} of a bench dump (its "table" names the table the physical ids are under)."""
    assert doc.get("format") == COUNTS_FORMAT, doc.get("format")
    table = table if table is not None else load_table(doc["table"])
    return {s: {int(k): to_logical(v, table[int(k)]) for k, v in d["phys"].items()} for s, d in doc["sets"].items()}


def counts_from_ids(ids, table: dict, cv: str = "rows") -> dict:
    """Raw physical ids [step][layer][row][k] under `table` -> {"all", "fit", "eval": {layer: logical counts}}.
    cv "rows": fit on row slots [0, R/2), evaluate on [R/2, R) (different sequences in every step); "steps": even /
    odd steps."""
    a = np.asarray(ids, dtype=np.int64)
    n_step, n_layer, n_row = a.shape[:3]
    if cv == "rows":
        fit_sel, eval_sel = (slice(None), slice(None), slice(0, n_row // 2)), \
            (slice(None), slice(None), slice(n_row // 2, None))
    elif cv == "steps":
        fit_sel, eval_sel = (slice(0, None, 2),), (slice(1, None, 2),)
    else:
        raise ValueError(cv)
    out = {"all": {}, "fit": {}, "eval": {}}
    for L in range(n_layer):
        for name, sel in (("all", (slice(None),)), ("fit", fit_sel), ("eval", eval_sel)):
            x = a[sel][:, L] if len(sel) == 1 else a[sel[0], L, sel[2]]
            out[name][L] = to_logical(np.bincount(x.ravel(), minlength=E), table[L])
    return out


def n_assign(counts_by_layer: dict) -> int:
    return int(sum(np.asarray(c).sum() for c in counts_by_layer.values()))


# ------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--counts", help="bench_pd_prefill --routes-dump file (COUNTS_FORMAT)")
    src.add_argument("--ids", help="PATH:KEY raw physical ids [step][layer][row][k] (gap_probe routes.json)")
    ap.add_argument("--ids-table", default="moe_placement.json", help="--ids: the table the ids were taken under")
    ap.add_argument("--cv", default="rows", choices=("rows", "steps"), help="--ids: the held-out split")
    ap.add_argument("--fit-set", default="A")
    ap.add_argument("--eval-set", default="B")
    ap.add_argument("--served", default="moe_placement.json", help="the table compared against")
    ap.add_argument("--ranks", type=int, default=RANKS)
    ap.add_argument("--prior", type=float, default=PRIOR)
    ap.add_argument("--rows", type=int, default=STEP_ROWS, help="MoE rows per step of the cost model")
    ap.add_argument("--fit-all", action="store_true", help="write the table fitted on fit + eval (--ids: all rows)")
    ap.add_argument("--out", help="the fitted table (engine format)")
    ap.add_argument("--report", help="the cross-validation report (JSON)")
    ap.add_argument("--description", default="")
    a = ap.parse_args(argv)
    served = load_table(a.served)
    if a.counts:
        sets = counts_from_dump(json.loads(Path(a.counts).read_text()))
        fit_c, eval_c = sets[a.fit_set], sets[a.eval_set]
        all_c = {k: fit_c[k] + eval_c[k] for k in fit_c}
        source = dict(counts=a.counts, fit_set=a.fit_set, eval_set=a.eval_set)
    else:
        path, _, key = a.ids.partition(":")
        sets = counts_from_ids(json.loads(Path(path).read_text())[key or "real"], load_table(a.ids_table), a.cv)
        fit_c, eval_c, all_c = sets["fit"], sets["eval"], sets["all"]
        source = dict(ids=a.ids, ids_table=a.ids_table, cv=a.cv)
    fit, rep = cross_validate(fit_c, eval_c, served, a.ranks, a.prior, a.rows)
    final = fit_table(all_c, a.ranks, a.prior, a.rows) if a.fit_all else fit
    final_c = all_c if a.fit_all else fit_c
    rep["final"] = dict(fitted_on="fit+eval" if a.fit_all else "fit", in_sample=evaluate(final, final_c, a.ranks,
                                                                                          a.prior, a.rows),
                        served_on_same=evaluate(served, final_c, a.ranks, a.prior, a.rows))
    meta = dict(source=source, served=a.served, ranks=a.ranks, prior=a.prior, rows=a.rows, unit_rows=UNIT_ROWS,
                assignments=dict(fit=n_assign(fit_c), eval=n_assign(eval_c), final=n_assign(final_c)))
    report = dict(meta=meta, **rep)
    brief = {t: {s: {m: v[s][m] for m in ("rows_max_mean", "units_max_mean", "rows_excess", "units_excess",
                                          "rows_noise_floor")}
                 for s in ("fit_set", "eval_set")} for t, v in rep.items() if t != "final"}
    print("FIT " + json.dumps(dict(meta=meta, cv=brief, final={k: {m: v[m] for m in (
        "rows_max_mean", "units_max_mean", "rows_excess", "units_excess")} for k, v in rep["final"].items()
        if isinstance(v, dict)})), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))
    if a.out:
        fit_doc = dict(meta, cv=brief, pred_units_max_mean=rep["final"]["in_sample"]["per_layer_units_max_mean"])
        Path(a.out).write_text(json.dumps(table_doc(final, a.ranks, a.description, fit_doc)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
