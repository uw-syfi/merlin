"""Markdown tables from logs/bench/moe.jsonl and logs/moe/correctness*.jsonl (for ops/moe.md).

    python -m flashnext.neuron.bench.summarize_moe [--metric device_ms] [--routing real]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]


def load(p):
    p = ROOT / p
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def timing_tables(metric: str, routing: str):
    rows = load("logs/bench/moe.jsonl")
    best = {}
    for r in rows:
        if r.get("routing") not in (routing, "none"):
            continue
        key = (r["kind"], r["impl"], r["ep"], r["tp"], r["tokens"])
        v = r.get(metric)
        if v is not None:
            best[key] = v  # latest row wins
    by = defaultdict(dict)
    toks = sorted({k[4] for k in best})
    for (kind, impl, ep, tp, T), v in best.items():
        by[(kind, impl, ep, tp)][T] = v
    out = [f"{metric}, routing={routing} (router/shared rows are routing-independent)", ""]
    out.append("| kind | impl | ep x tp | " + " | ".join(str(t) for t in toks) + " |")
    out.append("|" + "---|" * (3 + len(toks)))
    for (kind, impl, ep, tp) in sorted(by):
        d = by[(kind, impl, ep, tp)]
        cells = [f"{d[t]:.3f}" if t in d else "" for t in toks]
        out.append(f"| {kind} | {impl} | {ep}x{tp} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def correctness_table():
    rows = load("logs/moe/correctness.jsonl") + load("logs/moe/shard_probe.jsonl") + load("logs/moe/probe.jsonl")
    best = {}
    for r in rows:
        best[(r["op"], r["impl"], r["ep"], r["tp"], r["routing"], r["tokens"])] = r
    out = ["| op | impl | ep x tp | routing | tokens | rel_err / result |", "|---|---|---|---|---|---|"]
    for k in sorted(best):
        r = best[k]
        res = f"{r['rel_err']:.2e}" if "rel_err" in r else "FAIL " + r.get("error", "")[:80].replace("|", "/")
        if r["op"] == "moe_router" and "ids_exact_frac" in r:
            res += f" ids={r['ids_exact_frac']:.3f}"
        out.append(f"| {k[0]} | {k[1]} | {k[2]}x{k[3]} | {k[4]} | {k[5]} | {res} |")
    return "\n".join(out)


def correctness_compact():
    """One row per (op, impl, ep x tp, routing): tokens tested, max rel err, failures."""
    rows = load("logs/moe/correctness.jsonl") + load("logs/moe/shard_probe.jsonl")
    best = {}
    for r in rows:
        best[(r["op"], r["impl"], r["ep"], r["tp"], r["routing"], r["tokens"])] = r
    grp = defaultdict(list)
    for k, r in best.items():
        grp[k[:5]].append(r)
    out = ["| op | impl | ep x tp | routing | tokens ok | max rel err | not ok |", "|---|---|---|---|---|---|---|"]
    for k in sorted(grp):
        rs = sorted(grp[k], key=lambda r: r["tokens"])
        ok = [r for r in rs if r.get("ok")]
        bad = [r for r in rs if not r.get("ok")]
        mx = max((r["rel_err"] for r in ok), default=None)
        extra = ""
        if k[0] == "moe_router" and ok:
            extra = f" (ids exact >= {min(r.get('ids_exact_frac', 1) for r in ok):.3f})"
        badtxt = "; ".join(f"T={r['tokens']}: " + (f"rel {r['rel_err']:.2f}" if "rel_err" in r else
                                                   r.get("error", "")[:100].replace("|", "/").replace("\n", " "))
                           for r in bad)
        out.append(f"| {k[0]} | {k[1]} | {k[2]}x{k[3]} | {k[4]} | {','.join(str(r['tokens']) for r in ok)} | "
                   + (f"{mx:.1e}{extra}" if mx is not None else "") + f" | {badtxt} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="device_ms")
    ap.add_argument("--routing", default="real")
    ap.add_argument("--correctness", action="store_true")
    ap.add_argument("--compact", action="store_true")
    a = ap.parse_args()
    if a.compact:
        print(correctness_compact())
    else:
        print(correctness_table() if a.correctness else timing_tables(a.metric, a.routing))
