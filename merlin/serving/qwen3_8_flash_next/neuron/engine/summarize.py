"""Summarize logs/bench/engine_slice.jsonl: step vs sum-of-isolated-ops, and a fitted composition rule.

    python3 -m flashnext.neuron.engine.summarize [--in logs/bench/engine_slice.jsonl]

Composition model fitted over all rows (least squares, no intercept per granularity):
    step_wall ~= sum_isolated_ops + a * n_regions + b * n_collective_regions + c
and the device-side ratio step_device / sum_isolated_ops per granularity and phase.
"""

from __future__ import annotations

import argparse
import json
import statistics as st

COLL = ("all_reduce", "all_gather")


def load(path):
    rows = [json.loads(l) for l in open(path)]
    out = {}
    for r in rows:  # latest row per key
        out[(r["granularity"], r["phase"], r["tokens"], r["batch"], r["context"])] = r
    rows = list(out.values())
    iso = {(r["phase"], r["tokens"], r["batch"], r["context"]): r["sum_of_isolated_ops_ms"] for r in rows
           if r.get("sum_of_isolated_ops_ms")}
    iso_c = {(r["phase"], r["tokens"], r["batch"], r["context"]): r["collective_device_ms"] for r in rows
             if r.get("collective_device_ms") is not None}
    for r in rows:
        k = (r["phase"], r["tokens"], r["batch"], r["context"])
        r["iso"] = r.get("sum_of_isolated_ops_ms") or iso.get(k)
        r["iso_coll"] = r.get("collective_device_ms") if r.get("collective_device_ms") is not None else iso_c.get(k)
        r["n_coll"] = sum(1 for ks in r["region_kinds"].values() if any(k in COLL for k in ks))
    return rows


def lstsq(X, y):
    import numpy as np

    X, y = np.asarray(X, float), np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, X @ coef


def _lane_index():
    idx = {}
    for fn in ("gdn", "qsa", "moe"):
        try:
            for l in open(f"logs/bench/{fn}.jsonl"):
                r = json.loads(l)
                if r.get("device_ms") is None:
                    continue
                idx[(r.get("kind"), r.get("impl"), r.get("tp"), r.get("ep"), r.get("tokens"), r.get("batch"),
                     r.get("context"))] = r["device_ms"]
        except FileNotFoundError:
            pass
    return idx


def lane_crosscheck(rows):
    """Engine isolated op time vs the lane benchmark row at the same per-rank shape (where one exists)."""
    idx = _lane_index()
    print("\n| phase | T | B | ctx | op | engine isolated ms | lane ms | ratio |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["granularity"] != "op" or not r.get("isolated_ops"):
            continue
        iso = r["isolated_ops"]
        ph, T, B, C = r["phase"], r["tokens"], r["batch"], r["context_bucket"]
        n = T if ph == "prefill" else B
        checks = []
        if ph == "prefill":
            checks.append(("gdn_prefill (L0)", iso.get("L0.gdn"), ("gdn_prefill_mixer", "nki", 8, 1, T, 1, 0)))
            attn = "nki" if C <= 2048 else "torch_sparse"
            checks.append(("qsa mixer2 (L3)", (iso.get("L3.qsa_front") or 0) + (iso.get("L3.qsa_back") or 0),
                           ("qsa_mixer2_prefill", attn, 8, 1, T, 1, r["context"])))
        else:
            checks.append(("gdn_decode (L0)", iso.get("L0.gdn"), ("gdn_decode_mixer", "torch", 8, 1, 1, B, 0)))
            checks.append(("qsa mixer2 (L3)", (iso.get("L3.qsa_front") or 0) + (iso.get("L3.qsa_back") or 0),
                           ("qsa_mixer2_decode", "torch_sparse", 8, 1, B, B, C)))
        for tb in ((n, 1), (n, n)):
            k = ("moe_block", "torch_topk_first/auto/torch", 1, 8, tb[0], tb[1], None)
            if k in idx:
                checks.append(("moe_block (L0)", iso.get("L0.moe"), k))
                break
        for name, mine, k in checks:
            lane = idx.get(k)
            if mine is None:
                continue
            ratio = f"{mine / lane:.2f}" if lane else "-"
            print(f"| {ph} | {T} | {B} | {r['context']} | {name} | {mine:.3f} | "
                  f"{(f'{lane:.3f}' if lane else '-')} | {ratio} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="logs/bench/engine_slice.jsonl")
    ap.add_argument("--lane", action="store_true", help="print the lane-benchmark cross-check only")
    a = ap.parse_args()
    rows = [r for r in load(a.inp) if r.get("step_device_ms") and r.get("iso")]
    if a.lane:
        lane_crosscheck(sorted(rows, key=lambda r: (r["phase"], r["tokens"], r["batch"], r["context"])))
        return
    rows.sort(key=lambda r: (r["phase"], r["tokens"], r["batch"], r["context"], r["granularity"]))
    print("| granularity | phase | T | B | ctx | regions (coll) | iso ops ms | step device ms | dev/iso | "
          "device span ms | wall ms | wall/iso | host dispatch ms | coll iso ms | coll in-step ms |")
    print("|" + "---|" * 15)
    for r in rows:
        print(f"| {r['granularity']} | {r['phase']} | {r['tokens']} | {r['batch']} | {r['context']} | "
              f"{r['n_regions']} ({r['n_coll']}) | {r['iso']:.2f} | {r['step_device_ms']:.2f} | "
              f"{r['step_device_ms'] / r['iso']:.2f} | {r['step_span_ms']:.2f} | {r['step_wall_ms']:.2f} | "
              f"{r['step_wall_ms'] / r['iso']:.2f} | {r['host_dispatch_total_ms']:.2f} | "
              f"{(r['iso_coll'] or 0):.2f} | "
              f"{r['collective_device_ms_step'] if r['collective_device_ms_step'] is not None else float('nan'):.2f} |")
    print()
    for g in sorted({r["granularity"] for r in rows}):
        for ph in ("prefill", "decode"):
            sub = [r for r in rows if r["granularity"] == g and r["phase"] == ph]
            if sub:
                rat = [r["step_device_ms"] / r["iso"] for r in sub]
                wr = [r["step_wall_ms"] / r["iso"] for r in sub]
                print(f"{g:6s} {ph:8s} device/iso median {st.median(rat):.2f} [{min(rat):.2f}, {max(rat):.2f}]  "
                      f"wall/iso median {st.median(wr):.2f} [{min(wr):.2f}, {max(wr):.2f}]")
    # composition fit on wall clock: wall - iso = a*n_regions + b*n_coll + c
    X = [[r["n_regions"] - r["n_coll"], r["n_coll"], 1.0] for r in rows]
    y = [r["step_wall_ms"] - r["iso"] for r in rows]
    coef, pred = lstsq(X, y)
    err = [((r["iso"] + p) - r["step_wall_ms"]) / r["step_wall_ms"] for r, p in zip(rows, pred)]
    print(f"\nwall ~= iso + {coef[0]:.3f}*n_plain_regions + {coef[1]:.3f}*n_coll_regions + {coef[2]:.3f} ms; "
          f"rel residual median |{st.median(abs(e) for e in err):.3f}| max |{max(abs(e) for e in err):.3f}|")
    # max(device, host) form
    X2 = [[r["n_regions"] - r["n_coll"], r["n_coll"], 1.0] for r in rows]
    y2 = [r["host_dispatch_total_ms"] for r in rows]
    c2, p2 = lstsq(X2, y2)
    print(f"host dispatch ~= {c2[0]:.3f}*n_plain + {c2[1]:.3f}*n_coll + {c2[2]:.3f} ms")
    err2 = []
    for r, hp in zip(rows, p2):
        dev = r["iso"]
        pred_w = max(dev, hp) + 0.0
        err2.append((pred_w - r["step_wall_ms"]) / r["step_wall_ms"])
    print(f"wall ~= max(iso, host_dispatch_fit): rel residual median |{st.median(abs(e) for e in err2):.3f}| "
          f"max |{max(abs(e) for e in err2):.3f}|")
    for r, e, e2 in zip(rows, err, err2):
        print(f"  {r['granularity']:6s} {r['phase']:8s} T={r['tokens']:5d} B={r['batch']:3d} ctx={r['context']:6d} "
              f"wall {r['step_wall_ms']:8.2f} additive err {e:+.3f}  max-form err {e2:+.3f}")
    for r in rows:
        smp = sorted(r.get("step_wall_samples") or [r["step_wall_ms"]])
        r["step_wall_p10_ms"] = smp[int(0.1 * (len(smp) - 1))]
    region_rule(rows, target="step_wall_ms")
    region_rule(rows, target="step_wall_p10_ms")
    X = [[r["n_regions"] - r["n_coll"], r["n_coll"], 1.0] for r in rows]
    y = [r["step_wall_p10_ms"] - r["iso"] for r in rows]
    coef, pred = lstsq(X, y)
    err = [((r["iso"] + p) - r["step_wall_p10_ms"]) / r["step_wall_p10_ms"] for r, p in zip(rows, pred)]
    print(f"\nadditive [p10]: wall_p10 ~= iso + {coef[0]:.3f}*n_plain + {coef[1]:.3f}*n_coll + {coef[2]:.3f} ms; "
          f"rel residual median {st.median(abs(e) for e in err):.3f} max {max(abs(e) for e in err):.3f}")
    print("\n| granularity | phase | T | B | ctx | wall p10 | wall median | device |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['granularity']} | {r['phase']} | {r['tokens']} | {r['batch']} | {r['context']} | "
              f"{r['step_wall_p10_ms']:.2f} | {r['step_wall_ms']:.2f} | {r['step_device_ms']:.2f} |")


def region_rule(rows, out=print, target="step_wall_ms"):
    """Recommended rule: wall = sum over launched regions of max(device_r, L_r) + c0, where device_r is the sum of the
    isolated op rows the region contains (times the granularity's fusion factor) and L_r the host launch cost
    (L_coll for regions holding a collective, L_plain otherwise). Grid-fitted on all rows."""
    io = {(r["phase"], r["tokens"], r["batch"], r["context"]): r["isolated_ops"] for r in rows
          if r["granularity"] == "op" and r.get("isolated_ops")}
    fac = {}
    for g in {r["granularity"] for r in rows}:
        fac[g] = st.median(r["step_device_ms"] / r["iso"] for r in rows if r["granularity"] == g)

    def pred(r, Lc, Lp, c0):
        iso = io[(r["phase"], r["tokens"], r["batch"], r["context"])]
        names = list(iso)
        tot = 0.0
        for name, ks in r["region_kinds"].items():
            st_ = name.split("..")
            d = sum(iso[n] for n in names[names.index(st_[0]) : names.index(st_[-1]) + 1]) * fac[r["granularity"]]
            tot += max(d, Lc if any(k in COLL for k in ks) else Lp)
        return tot + c0

    best = None
    for Lc in [x / 20 for x in range(10, 50)]:
        for Lp in (0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4):
            for c0 in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
                e = [(pred(r, Lc, Lp, c0) - r[target]) / r[target] for r in rows]
                m = st.median(abs(x) for x in e)
                if best is None or m < best[0]:
                    best = (m, Lc, Lp, c0, e)
    m, Lc, Lp, c0, e = best
    out(f"\nregion rule [{target}]: wall = sum_r max(f_g * iso_r, L_r) + c0 with L_coll={Lc:.2f} L_plain={Lp:.2f} c0={c0:.1f} ms, "
        f"f = {{{', '.join(f'{k}: {v:.2f}' for k, v in sorted(fac.items()))}}}; rel residual median {m:.3f}, "
        f"max {max(abs(x) for x in e):.3f}")
    for g in sorted(fac):
        for ph in ("prefill", "decode"):
            ee = [x for r, x in zip(rows, e) if r["granularity"] == g and r["phase"] == ph]
            if ee:
                out(f"  {g:6s} {ph:8s} median {st.median(ee):+.3f} range [{min(ee):+.3f}, {max(ee):+.3f}]")
    return best


if __name__ == "__main__":
    main()
