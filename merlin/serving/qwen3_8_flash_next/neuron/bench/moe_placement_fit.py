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

Plan 158's table, engine/moe_placement_decode_repo64.json (the served deployment's decode pool's:
profiles.PD_200M_DECODE_PLACEMENT), is a parity-64 fit on decode routes over non-corpus text: a decode bench's route
log over this repository's own .py / .md sources (job j701, plan 115's route-log probe). No AgentX corpus, trace or
served run's routes are an input. Its "fit" block records the source, the options and the cross-validation. j701's
physical ids were taken under a decode table that does not ship, so a refit records a new log over non-corpus text
under a table in engine/ (--ids-table; the log: physical ids [step][layer][row][k], .npz key "ids") and runs

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.moe_placement_fit --ids routes.npz:ids \
        --ids-table TABLE --served TABLE --cv rows --parity64 --fit-all --source-note NOTE --out table.json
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


def _layer_key(k):
    return "mtp" if str(k) == "mtp" else int(k)


def _layer_sort(k):
    return (1, 0) if str(k) == "mtp" else (0, int(k))


def load_table(name) -> dict:
    """{layer: phys_to_global [E]} of a table file; every layer a permutation of 0..E-1."""
    tab = json.loads(table_path(name).read_text())
    out = {_layer_key(k): np.asarray(v, dtype=np.int64) for k, v in tab["phys_to_global"].items()}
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
               phys_to_global={str(k): [int(x) for x in pls[k]] for k in sorted(pls, key=_layer_sort)})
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
    return {_layer_key(k): fit_layer(c, ranks, prior, rows) for k, c in sorted(counts_by_layer.items(), key=lambda x: _layer_sort(x[0]))}


def placement_parity(rank_of, ranks: int = 32, nprog: int = 2) -> np.ndarray:
    """phys_to_global [E]: interleave `ranks * nprog` program buckets into rank blocks `[r*EL, (r+1)*EL)` so local slot
    `nprog * j + p` holds program `p`'s `j`-th expert (sorted by global id within each program; `v2g` parity split)."""
    rank_of = np.asarray(rank_of)
    nb = ranks * nprog
    per = len(rank_of) // nb
    assert nb * per == len(rank_of), (len(rank_of), ranks, nprog)
    pl = np.empty(len(rank_of), dtype=np.int64)
    for r in range(ranks):
        base = r * nprog * per
        for p in range(nprog):
            es = np.flatnonzero(rank_of == r * nprog + p)
            assert len(es) == per, (r, p, len(es), per)
            pl[base + p:base + nprog * per:nprog] = es
    assert sorted(pl.tolist()) == list(range(len(rank_of)))
    return pl


def refine_parity(cost, rank_of, buckets: int = 64, max_iter: int = 10_000) -> np.ndarray:
    """Lexicographic pairwise-swap refinement over `buckets` equal-size program buckets minimizing
    `(max_p n_p, max_p n_A1,p, sum_p n_p^2)` where `n_p = sum(cost)` and `n_A1,p = n_p - max(cost)`."""
    cost = np.asarray(cost, dtype=np.float64)
    rank_of = refine(cost, rank_of, buckets, max_iter=max_iter)
    load = np.bincount(rank_of, weights=cost, minlength=buckets)
    top1 = np.zeros(buckets)
    top2 = np.zeros(buckets)
    for b in range(buckets):
        s = np.sort(cost[rank_of == b])
        top1[b], top2[b] = s[-1], (s[-2] if len(s) >= 2 else 0.0)
    na1 = load - top1
    cap_n = float(load.max())
    eps_n = 1e-12 * max(cap_n, 1e-30)
    eps_a = _EPS * max(float(na1.max()), 1e-30)
    for _ in range(max_iter):
        r = int(np.argmax(na1))
        top_a = float(na1[r])
        a = np.flatnonzero(rank_of == r)
        b = np.flatnonzero(rank_of != r)
        ro = rank_of[b]
        ca, cb = cost[a][:, None], cost[b][None, :]
        nl_r = load[r] - ca + cb
        nl_o = load[ro][None, :] - cb + ca
        nt_r = np.maximum(np.where(ca == top1[r], top2[r], top1[r]), cb)
        nt_o = np.maximum(np.where(cb == top1[ro][None, :], top2[ro][None, :], top1[ro][None, :]), ca)
        nl_w = np.maximum(nl_r, nl_o)
        na_w = np.maximum(nl_r - nt_r, nl_o - nt_o)
        ok = (nl_w <= cap_n + eps_n) & (na_w < top_a - eps_a)
        if not ok.any():
            break
        vi, vj = np.nonzero(ok)
        dss = (nl_r[vi, vj] ** 2 + nl_o[vi, vj] ** 2) - (load[r] ** 2 + load[ro[vj]] ** 2)
        pick = int(np.lexsort((dss, nl_w[vi, vj], na_w[vi, vj]))[0])
        i, j = int(vi[pick]), int(vj[pick])
        ea, eb, r_other = int(a[i]), int(b[j]), int(ro[j])
        rank_of[ea], rank_of[eb] = r_other, r
        for bk in (r, r_other):
            sv = np.sort(cost[rank_of == bk])
            load[bk], top1[bk], top2[bk] = float(sv.sum()), sv[-1], (sv[-2] if len(sv) >= 2 else 0.0)
            na1[bk] = load[bk] - top1[bk]
    return rank_of


def fit_layer_parity(counts, ranks: int = 32, nprog: int = 2, prior: float = PRIOR) -> np.ndarray:
    """phys_to_global [E] minimizing LNC2 program-parity `(max_p n_p, max_p n_A1,p)` for `v2g` decode."""
    cost = shares(counts, prior)
    nb = ranks * nprog
    return placement_parity(refine_parity(cost, lpt(cost, nb), nb), ranks=ranks, nprog=nprog)


def fit_table_parity(counts_by_layer: dict, ranks: int = 32, nprog: int = 2, prior: float = PRIOR) -> dict:
    return {_layer_key(k): fit_layer_parity(c, ranks=ranks, nprog=nprog, prior=prior)
            for k, c in sorted(counts_by_layer.items(), key=lambda x: _layer_sort(x[0]))}


def evaluate_parity(table: dict, counts_by_layer: dict, ranks: int = 32, nprog: int = 2,
                    prior: float = PRIOR, rows: int = 768) -> dict:
    """LNC2 program-parity additive decode metrics scaled to `rows * TOP_K` step assignments."""
    nb = ranks * nprog
    per = E // nb
    tot = dict(n=0.0, a1=0.0, a2=0.0, rmm=0.0, ex0=0.0, ex1=0.0)
    gt1 = gt2 = n_lay = 0
    per_n, per_a1 = {}, {}
    for k, c in sorted(counts_by_layer.items(), key=lambda x: _layer_sort(x[0])):
        lk = _layer_key(k)
        pl = np.asarray(table[lk]) if lk in table else np.arange(E)
        v = shares(c, prior)[pl] * (rows * TOP_K)
        progs = v.reshape(ranks, nprog * per).reshape(ranks, per, nprog).transpose(0, 2, 1).reshape(nb, per)
        s = progs.sum(1)
        a1 = s - progs.max(1)
        a2 = s - (np.partition(progs, -2, axis=1)[:, -2:].sum(1) if per >= 2 else s)
        mn, ma1, ma2, mu = float(s.max()), float(a1.max()), float(a2.max()), float(s.mean())
        tot["n"] += mn
        tot["a1"] += ma1
        tot["a2"] += ma2
        tot["rmm"] += mn / mu if mu > 0 else 1.0
        tot["ex0"] += mn - mu
        tot["ex1"] += mu
        gt1 += int(ma1 > 128.0)
        gt2 += int(ma2 > 128.0)
        per_n[str(lk)], per_a1[str(lk)] = round(mn, 2), round(ma1, 2)
        n_lay += 1
    d = max(n_lay, 1)
    return dict(layers=n_lay, ranks=ranks, nprog=nprog, rows=rows,
                mean_max_n=round(tot["n"] / d, 2), mean_max_nA1=round(tot["a1"] / d, 2),
                mean_max_nA2=round(tot["a2"] / d, 2), nA1_gt128=gt1, nA2_gt128=gt2,
                rows_max_mean=round(tot["rmm"] / d, 4),
                rows_excess=round(tot["ex0"] / tot["ex1"], 4) if tot["ex1"] else 0.0,
                per_layer_max_n=per_n, per_layer_max_nA1=per_a1)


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
    out = {}
    for s, d in doc["sets"].items():
        out[s] = {}
        for k, v in d["phys"].items():
            lk = _layer_key(k)
            pl = table[lk] if lk in table else (np.arange(E) if lk == "mtp" else table[lk])
            out[s][lk] = to_logical(v, pl)
    return out


def load_ids(path: str, key: str = "") -> np.ndarray:
    """--ids PATH:KEY -> raw physical ids [step][layer][row][k]: a JSON file (gap_probe routes.json; KEY default
    "real") or an .npz (a decode route log; KEY default "ids")."""
    if str(path).endswith(".npz"):
        with np.load(path) as z:
            return np.asarray(z[key or "ids"])
    return np.asarray(json.loads(Path(path).read_text())[key or "real"])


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
    ap.add_argument("--served-table", default=None,
                    help="override the dump's 'table' field (for dumps where table is null, e.g. moe_placement.json)")
    ap.add_argument("--parity64", action="store_true",
                    help="decode-only LNC2 parity-aware fit (64 buckets of 8 interleaved [p0[0], p1[0], ...] per EP32 rank)")
    ap.add_argument("--ranks", type=int, default=None, help="EP ranks (default 16, or 32 with --parity64)")
    ap.add_argument("--prior", type=float, default=PRIOR)
    ap.add_argument("--rows", type=int, default=None, help="MoE rows per step (default 8192, or 768 with --parity64)")
    ap.add_argument("--fit-all", action="store_true", help="write the table fitted on fit + eval (--ids: all rows)")
    ap.add_argument("--out", help="the fitted table (engine format)")
    ap.add_argument("--report", help="the cross-validation report (JSON)")
    ap.add_argument("--description", default="")
    ap.add_argument("--source-note", default="",
                    help="where the routes' text came from (recorded as fit.source.note in the table)")
    a = ap.parse_args(argv)
    ranks = (32 if a.parity64 else RANKS) if a.ranks is None else a.ranks
    rows = (768 if a.parity64 else STEP_ROWS) if a.rows is None else a.rows
    served = load_table(a.served)
    if a.counts:
        doc = json.loads(Path(a.counts).read_text())
        src_table = load_table(a.served_table) if a.served_table else (served if doc.get("table") is None else None)
        sets = counts_from_dump(doc, table=src_table)
        fit_c = sets[a.fit_set]
        has_eval = a.eval_set in sets and a.eval_set != a.fit_set
        eval_c = sets[a.eval_set] if has_eval else fit_c
        all_c = {k: fit_c[k] + eval_c[k] for k in fit_c} if has_eval else fit_c
        source = dict(counts=a.counts, table=a.served_table or doc.get("table") or a.served,
                      fit_set=a.fit_set, eval_set=a.eval_set if has_eval else None)
    else:
        path, _, key = a.ids.partition(":")
        sets = counts_from_ids(load_ids(path, key), load_table(a.ids_table), a.cv)
        fit_c, eval_c, all_c = sets["fit"], sets["eval"], sets["all"]
        source = dict(ids=a.ids, ids_table=a.ids_table, cv=a.cv)
    if a.source_note:
        source["note"] = a.source_note
    if a.parity64:
        fit = fit_table_parity(fit_c, ranks=ranks, nprog=2, prior=a.prior)
        oracle = fit_table_parity(eval_c, ranks=ranks, nprog=2, prior=a.prior)
        rep = {name: dict(fit_set=evaluate_parity(tab, fit_c, ranks=ranks, nprog=2, prior=a.prior, rows=rows),
                          eval_set=evaluate_parity(tab, eval_c, ranks=ranks, nprog=2, prior=a.prior, rows=rows))
               for name, tab in (("served", served), ("fit", fit), ("oracle", oracle))}
        final = fit_table_parity(all_c, ranks=ranks, nprog=2, prior=a.prior) if a.fit_all else fit
        final_c = all_c if a.fit_all else fit_c
        rep["final"] = dict(fitted_on="fit+eval" if a.fit_all else "fit",
                            in_sample=evaluate_parity(final, final_c, ranks=ranks, nprog=2, prior=a.prior, rows=rows),
                            served_on_same=evaluate_parity(served, final_c, ranks=ranks, nprog=2, prior=a.prior, rows=rows))
        meta = dict(source=source, served=a.served, mode="parity64", ranks=ranks, nprog=2, prior=a.prior, rows=rows,
                    assignments=dict(fit=n_assign(fit_c), eval=n_assign(eval_c), final=n_assign(final_c)))
        mkeys = ("mean_max_n", "mean_max_nA1", "mean_max_nA2", "nA1_gt128", "nA2_gt128", "rows_max_mean", "rows_excess")
    else:
        fit, rep = cross_validate(fit_c, eval_c, served, ranks, a.prior, rows)
        final = fit_table(all_c, ranks, a.prior, rows) if a.fit_all else fit
        final_c = all_c if a.fit_all else fit_c
        rep["final"] = dict(fitted_on="fit+eval" if a.fit_all else "fit", in_sample=evaluate(final, final_c, ranks,
                                                                                              a.prior, rows),
                            served_on_same=evaluate(served, final_c, ranks, a.prior, rows))
        meta = dict(source=source, served=a.served, ranks=ranks, prior=a.prior, rows=rows, unit_rows=UNIT_ROWS,
                    assignments=dict(fit=n_assign(fit_c), eval=n_assign(eval_c), final=n_assign(final_c)))
        mkeys = ("rows_max_mean", "units_max_mean", "rows_excess", "units_excess", "rows_noise_floor")
    report = dict(meta=meta, **rep)
    brief = {t: {s: {m: v[s][m] for m in mkeys} for s in ("fit_set", "eval_set")} for t, v in rep.items() if t != "final"}
    fkeys = tuple(m for m in mkeys if m != "rows_noise_floor")
    print("FIT " + json.dumps(dict(meta=meta, cv=brief, final={k: {m: v[m] for m in fkeys} for k, v in rep["final"].items()
        if isinstance(v, dict)})), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))
    if a.out:
        pred_key = "per_layer_max_n" if a.parity64 else "per_layer_units_max_mean"
        fit_doc = dict(meta, cv=brief, pred=rep["final"]["in_sample"][pred_key])
        if not a.parity64:
            fit_doc["pred_units_max_mean"] = fit_doc.pop("pred")
        Path(a.out).write_text(json.dumps(table_doc(final, ranks, a.description, fit_doc)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
