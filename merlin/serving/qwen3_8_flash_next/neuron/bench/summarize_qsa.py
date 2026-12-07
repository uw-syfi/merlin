"""Merge QSA bench files into logs/bench/qsa.jsonl and print markdown tables (device ms, NRT trace).

  .cpuenv/bin/python -m flashnext.neuron.bench.summarize_qsa [--no-merge]

Sources: logs/bench/qsa.{shard,rerun,missing,v2shard}*.jsonl. A successful row supersedes an errored one with the
same key (kind, impl, phase, tokens, context, tp, select_impl).
"""

from __future__ import annotations

import glob
import json
import sys


def key(r):
    kind = r["kind"]
    for ph in ("_prefill", "_decode"):
        if kind.startswith("qsa_mixer") and kind.endswith(ph):
            kind = kind[: -len(ph)]
    sel = r.get("select_impl", "torch") if kind.startswith("qsa_mixer") else "-"
    return (kind, r["impl"], r["phase"], r["tokens"], r["context"], r["tp"], sel)


def load():
    rows = {}
    files = []
    for pat in ("shard", "rerun", "missing", "v2shard"):
        files += sorted(glob.glob(f"logs/bench/qsa.{pat}*.jsonl"))
    for f in files:
        for line in open(f):
            r = json.loads(line)
            k = key(r)
            if k not in rows or "error" in rows[k] or "error" not in r:
                rows[k] = r
    return rows


def fmt(r):
    if r is None:
        return "-"
    if "error" in r:
        return "ERR"
    if r.get("note"):
        return "skip"
    d = r.get("device_ms")
    return f"{d:.2f}" if d else f"({r['latency_ms']:.2f})"


def main():
    rows = load()
    if "--no-merge" not in sys.argv:
        with open("logs/bench/qsa.jsonl", "w") as f:
            for r in sorted(rows.values(), key=lambda r: tuple(map(str, key(r)))):
                f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} rows; errors: {sum('error' in r for r in rows.values())}; "
          f"skipped: {sum(bool(r.get('note')) for r in rows.values())}")

    def g(kind, impl, phase, n, C, tp=1, sel="-"):
        return rows.get((kind, impl, phase, n, C, tp, sel))

    def any_n(kind, phase, n, tp=1):
        c = [r for k, r in rows.items() if k[0] == kind and k[2] == phase and k[3] == n and k[5] == tp]
        return c[0] if c else None

    for phase in ("prefill", "decode"):
        pts = sorted({(k[3], k[4]) for k in rows if k[2] == phase and k[5] == 1})
        print(f"\n### {phase}, tp=1: whole mixer (device ms)")
        print("mixer = one region; mixer2 = front+back regions. sel=nki unless noted; v1 = torch.topk select.\n")
        print("| tokens | context | mixer sparse | mixer nki | mixer2 sparse | mixer2 nki | v1 mixer dense | v1 mixer sparse | v1 mixer nki |")
        print("|---|---|---|---|---|---|---|---|---|")
        for n, C in pts:
            print(f"| {n} | {C} | {fmt(g('qsa_mixer', 'torch_sparse', phase, n, C, sel='nki'))} | "
                  f"{fmt(g('qsa_mixer', 'nki', phase, n, C, sel='nki'))} | "
                  f"{fmt(g('qsa_mixer2', 'torch_sparse', phase, n, C, sel='nki'))} | "
                  f"{fmt(g('qsa_mixer2', 'nki', phase, n, C, sel='nki'))} | "
                  f"{fmt(g('qsa_mixer', 'torch_dense', phase, n, C, sel='torch'))} | "
                  f"{fmt(g('qsa_mixer', 'torch_sparse', phase, n, C, sel='torch'))} | "
                  f"{fmt(g('qsa_mixer', 'nki', phase, n, C, sel='torch'))} |")
        print(f"\n### {phase}, tp=1: one op per region (device ms)\n")
        print("| tokens | context | project | idx_project | cache_write | compress | scores fp32 | scores bf16 | "
              "select torch | select nki | attn dense | attn sparse | attn nki | output |")
        print("|" + "---|" * 14)
        for n, C in pts:
            print(f"| {n} | {C} | {fmt(any_n('qsa_project', phase, n))} | {fmt(any_n('indexer_project', phase, n))} | "
                  f"{fmt(any_n('qsa_cache_write', phase, n))} | {fmt(any_n('indexer_compress', phase, n))} | "
                  f"{fmt(g('indexer_scores', 'torch', phase, n, C))} | {fmt(g('indexer_scores', 'torch_bf16', phase, n, C))} | "
                  f"{fmt(g('indexer_select', 'torch', phase, n, C))} | {fmt(g('indexer_select', 'nki', phase, n, C))} | "
                  f"{fmt(g('qsa_attention', 'torch_dense', phase, n, C))} | {fmt(g('qsa_attention', 'torch_sparse', phase, n, C))} | "
                  f"{fmt(g('qsa_attention', 'nki', phase, n, C))} | {fmt(any_n('qsa_output', phase, n))} |")
        print(f"\n### {phase}, tp>1 (per rank, device ms)\n")
        print("| tokens | context | tp | project | output | mixer sparse | mixer nki | mixer2 sparse | mixer2 nki |")
        print("|---|---|---|---|---|---|---|---|---|")
        tpts = sorted({(k[3], k[4], k[5]) for k in rows if k[2] == phase and k[5] > 1})
        for n, C, tp in tpts:
            print(f"| {n} | {C} | {tp} | {fmt(g('qsa_project', 'torch', phase, n, C, tp))} | "
                  f"{fmt(g('qsa_output', 'torch', phase, n, C, tp))} | "
                  f"{fmt(g('qsa_mixer', 'torch_sparse', phase, n, C, tp, 'nki'))} | {fmt(g('qsa_mixer', 'nki', phase, n, C, tp, 'nki'))} | "
                  f"{fmt(g('qsa_mixer2', 'torch_sparse', phase, n, C, tp, 'nki'))} | {fmt(g('qsa_mixer2', 'nki', phase, n, C, tp, 'nki'))} |")
    errs = [r for r in rows.values() if "error" in r]
    skips = [r for r in rows.values() if r.get("note")]
    if errs or skips:
        print("\n### errors / skips\n")
        for r in errs:
            print("-", key(r), r["error"][:240].replace("\n", " "))
        for r in skips:
            print("-", key(r), r["note"])


if __name__ == "__main__":
    main()
