"""Tables from serving timelines (logs/engine/serve_*.jsonl).

    .cpuenv/bin/python -m flashnext.neuron.engine.summarize_serve logs/engine/serve_*.jsonl [--md out.md]

Per run: layout / knobs, throughput, TTFT / TPOT / ITL percentiles, MTP acceptance, and where the step time goes:
for decode-only steps the per-forward launch (host dispatch) vs wait (device tail) split, regions and collective
regions per forward, and device ms for steps inside the profiled window.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict


def load(path):
    rows = [json.loads(l) for l in open(path)]
    h = next(r for r in rows if r["type"] == "header")
    s = next((r for r in rows if r["type"] == "summary"), None)
    steps = [r for r in rows if r["type"] == "step"]
    reqs = [r for r in rows if r["type"] == "request"]
    return h, s, steps, reqs


def med(v):
    return statistics.median(v) if v else float("nan")


def fmt(x, n=1):
    return "-" if x is None or x != x else f"{x:.{n}f}"


def merge(files):
    """Combined metrics of data-parallel replicas (same workload split by rid, common start instant)."""
    reqs, heads = [], []
    for f in files:
        h, _, _, rq = load(f)
        heads.append(h)
        reqs += rq
    ttft = sorted(r["ttft_ms"] for r in reqs)
    tpot = sorted(r["tpot_ms"] for r in reqs if r["tpot_ms"] is not None)
    itl = sorted(x for r in reqs for x in r["itl_ms"])
    dur = max(r["finish_s"] for r in reqs)

    def p(v, q):
        return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]

    out = sum(r["output_len"] for r in reqs)
    return dict(type="summary_merged", runs=[h["name"] for h in heads], replicas=len(files), requests=len(reqs),
                duration_s=dur, output_tok_per_s=out / dur, ttft_ms_p50=p(ttft, 0.5), ttft_ms_p90=p(ttft, 0.9),
                tpot_ms_p50=p(tpot, 0.5), tpot_ms_p90=p(tpot, 0.9), itl_ms_p50=p(itl, 0.5), itl_ms_p99=p(itl, 0.99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--md", default="")
    ap.add_argument("--merge", action="store_true", help="files are replicas of one run: print combined metrics")
    a = ap.parse_args()
    if a.merge:
        print(json.dumps(merge(a.files)))
        return
    out = []
    out.append("| run | attn_dp x tp, ep | gran | k | reqs | in/out | arrival | dur s | out tok/s | TTFT p50/p90 ms "
               "| TPOT p50/p90 ms | ITL p50/p99 ms | accept | steps (dec/pre/mix) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    detail = []
    for f in a.files:
        h, s, steps, reqs = load(f)
        if s is None:
            continue
        w = h["workload"]
        acc = s["mtp"].get("acceptance")
        sk = s["step_kinds"]
        out.append(f"| {h['name']} | {h['attn_dp']}x{h['attn_tp']}, {h['moe_ep']} | {h['region_granularity']} | "
                   f"{h['draft_tokens']} | {s['requests']} | {w['input']}/{w['output']} | {w['arrival']} | "
                   f"{fmt(s['duration_s'])} | {fmt(s['output_tok_per_s'])} | {fmt(s['ttft_ms_p50'], 0)}/"
                   f"{fmt(s['ttft_ms_p90'], 0)} | {fmt(s['tpot_ms_p50'])}/{fmt(s['tpot_ms_p90'])} | "
                   f"{fmt(s['itl_ms_p50'])}/{fmt(s['itl_ms_p99'])} | {fmt(acc, 2) if acc is not None else '-'} | "
                   f"{sk['decode']}/{sk['prefill']}/{sk['mixed']} |")
        # where the time goes, per step kind and shape
        by = defaultdict(list)
        for r in steps:
            key = (r["kind"], r["decode_B"], r["prefill_T"], r["C"])
            by[key].append(r)
        detail.append(f"\n### {h['name']}\n")
        detail.append("| kind | B | T | C | n | wall ms p50 | exec ms | sched ms | fwd: phase regions(coll) launch/wait ms "
                      "| device ms (profiled) | device span ms |")
        detail.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for key in sorted(by, key=lambda k: (k[0], k[1], k[2], k[3])):
            rs = by[key]
            fw = defaultdict(lambda: [[], [], 0, 0])
            for r in rs:
                for f_ in r["forwards"]:
                    d = fw[f_["phase"]]
                    d[0].append(f_["launch_ms"])
                    d[1].append(f_["wait_ms"])
                    d[2], d[3] = f_["n_regions"], f_["n_coll_regions"]
            fws = "; ".join(f"{p} {d[2]}({d[3]}) {med(d[0]):.1f}/{med(d[1]):.1f}" for p, d in fw.items())
            dev = [r["device_ms"] for r in rs if r.get("device_ms") is not None]
            span = [r["device_span_ms"] for r in rs if r.get("device_span_ms") is not None]
            detail.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(rs)} | {med([r['wall_ms'] for r in rs]):.1f} "
                          f"| {med([r['exec_ms'] for r in rs]):.1f} | {med([r['sched_ms'] for r in rs]):.2f} | {fws} | "
                          f"{fmt(med(dev)) if dev else '-'} | {fmt(med(span)) if span else '-'} |")
    text = "\n".join(out + detail)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
