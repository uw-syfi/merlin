"""Why does the C32 service answer one request, sent alone at temperature 0, with two texts? One launch, no served code changed.

    ulimit -c 0; python merlin/serving/ergo/tools/determinism_probe.py --out $VIBESYS_ARTIFACTS_DIR

The request is the evaluator's determinism request (reference/oracle/code_fib.json: 71 prompt tokens, so it is never cached; 256
output tokens). tools/determinism_hook records every step's fed tokens, pages, drafter slot, and per-shard top logits.
Arms, in order (n = repeats):
  fresh   3  after one /admin/reset; pages and drafter slots move between repeats, stale content is the request's own
  used   10  after 24 long concurrent and 24 short lone requests: dirty pages, recycled drafter slots (as in the check)
  reset  10  /admin/reset before EACH repeat: same pages, slot, request id, zeroed KV pools and draft ring
  n3      3  3-draft verify blocks, no reset        } same tokens in, other row alignment: what alignment alone does
  plain   3  one row per step (no speculation)      }
  lused   3  as used,  with every layer's output read back (locates the first differing layer)
  lreset  3  as reset, with every layer's output read back

Meanings, fixed before the run (VERDICTS): a bit difference is a difference of any recorded value while the fed rows are equal.
  reset differs in bits          -> the device is not repeatable on equal inputs and equal zeroed state (B06 class). The first
                                    differing layer in lreset names the kernel. Rounding if small (below), else wrong data.
  reset same, used/fresh differs -> the output depends on leftover state (stale page, drafter slot, page ids). This is a BUG
                                    whatever its size: nkiv and the masks are bit-invariant to these in the simulator.
                                    fresh same + used differs: stale content or slot reuse. fresh differs: page or slot ids.
  no bit differs in any arm      -> not reproduced: the trigger is outside this sequence; nothing is settled.
  only drafts differ (target values equal while the fed rows were equal)
                                 -> the drafter is the origin, the target only follows the other alignment.
Size: "small" = first difference < 1 % (L2 of the row, relative) and a top-2 gap <= 1.5 where the token flips; "large" = first
difference > 10 % or gap >= 5 (the evaluator's calibration: no correct engine flips at 5). Anything between is "unclear".
The gap is top-1 minus the best of the OTHER 63 vocab shards: a runner-up in the same shard is not seen.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HOOK = Path(__file__).resolve().parent / "determinism_hook"
REF = ROOT / ".vibesys/evaluators/ergo/reference/oracle/code_fib.json"
MODEL = "Amazon-FMR/Ergo"
#        name, repeats, reset before each, layers, scheduling
ARMS = [("fresh", 3, False, False, "served"), ("used", 10, False, False, "served"), ("reset", 10, True, False, "served"),
        ("n3", 3, False, False, "n3"), ("plain", 3, False, False, "plain"), ("lused", 3, False, True, "served"),
        ("lreset", 3, True, True, "served")]
SMALL_REL, SMALL_GAP, LARGE_REL, LARGE_GAP = 0.01, 1.5, 0.1, 5.0


# ------------------------------------------------------------------------------------------------ analysis (pure)
def fed(step):
    """The step's fed rows without the request id: (group, start, tokens or count)."""
    return [r[1:] for r in step["rows"]]


def compare(a, b):
    """An arm's first run a and a later run b (b's layer records hold the difference from a). Two runs' step records -> the first bit difference on equal inputs, the first step fed differently, the first token
    flip. After the first token flip or other feed the runs are not comparable step by step, so the walk stops there."""
    out = dict(bits=None, feed=None, max_top_delta=0.0)
    for t, (x, y) in enumerate(zip(a, b)):
        if fed(x) != fed(y):
            sx, sy = fed(x), fed(y)
            out["feed"] = dict(step=t, start=[sx[0][1], sy[0][1]], rows=[len(sx), len(sy)],
                               same_anchor=sx[0] == sy[0])  # equal anchor: only the drafts differ
            break
        if out["bits"] is None:
            for lx, ly in zip(x.get("layers") or [], y.get("layers") or []):
                bad = [r for r, (p, q) in enumerate(zip(lx["x"], ly["x"])) if p != q]
                if bad:
                    out["bits"] = dict(step=t, layer=lx["i"], kind=lx.get("kind"), rows=bad,
                                       attention_differs=lx.get("attn") != ly.get("attn"),
                                       rel=max(ly["rel"][r] for r in bad), peak=max(ly["peak"][r] for r in bad))
                    break
        for hx, hy in zip(x["head"], y["head"]):
            out["max_top_delta"] = max(out["max_top_delta"], abs(hx[3] - hy[3]))
            if out["bits"] is None and hx[6] != hy[6]:
                out["bits"] = dict(step=t, layer="head", pos=hx[1], rel=abs(hx[3] - hy[3]) / max(abs(hx[3]), 1e-30))
    if len(a) != len(b) and out["feed"] is None:
        out["feed"] = dict(step=min(len(a), len(b)), lengths=[len(a), len(b)], same_anchor=False)
    return out


def emitted(steps):
    """position -> (token, runner-up gap) of the emitted tokens: the last record of a position is the one that was used (a
    rejected draft's rows are fed again)."""
    return {h[1]: (h[2], round(h[3] - h[5], 4), h[4]) for s in steps for h in s["head"]}


def flip(ids_a, ids_b, sa, sb, L):
    """The first differing output token, with both runs' gaps there."""
    k = next((i for i, (p, q) in enumerate(zip(ids_a, ids_b)) if p != q), None)
    if k is None:
        return None
    ga, gb = emitted(sa).get(L - 1 + k), emitted(sb).get(L - 1 + k)
    return dict(output_index=k, tokens=[ids_a[k], ids_b[k]], gap=[ga and ga[1], gb and gb[1]],
                runner_up=[ga and ga[2], gb and gb[2]])


def arm_summary(runs, L):
    base, res = runs[0], []
    for r in runs[1:]:
        res.append(dict(compare(base["steps"], r["steps"]), flip=flip(base["ids"], r["ids"], base["steps"], r["steps"], L)))
    drafts_only = [c for c in res if c["bits"] is None and c["feed"] and c["feed"].get("same_anchor")]
    return dict(n=len(runs), texts=len({tuple(r["ids"]) for r in runs}), bits=sum(c["bits"] is not None for c in res),
                drafts_first=len(drafts_only), flips=[c["flip"] for c in res if c["flip"]], pairs=res)


def size(arms):
    rels = [c["bits"]["rel"] for a in arms for c in a["pairs"] if c["bits"]]
    gaps = [g for a in arms for f in a["flips"] for g in f["gap"] if g is not None]
    if (rels and max(rels) > LARGE_REL) or (gaps and max(gaps) >= LARGE_GAP):
        return "large"
    if rels and max(rels) < SMALL_REL and (not gaps or max(gaps) <= SMALL_GAP):
        return "small"
    return "unclear"


def verdict(S):
    def differs(*names):
        return any(S[n]["bits"] or S[n]["drafts_first"] or S[n]["texts"] > 1 for n in names if n in S)

    for n in ("reset", "used", "fresh"):
        if n not in S:
            return dict(verdict="incomplete", missing=n)
    if differs("reset", "lreset"):
        arms = [S[n] for n in ("reset", "lreset") if n in S]
        if not any(a["bits"] for a in arms):
            return dict(verdict="drafter not repeatable on equal state; target values equal", size=None)
        z = size(arms)
        return dict(verdict={"small": "device rounding differs on equal inputs and state",
                             "large": "wrong data on equal inputs and state (race or clobbered buffer)"}.get(
                                 z, "device not repeatable on equal state; size unclear"), size=z)
    if differs("fresh", "used", "lused"):
        return dict(verdict="BUG: output depends on leftover state",
                    where="page or slot ids" if differs("fresh") else "stale content or slot reuse",
                    size=size([S[n] for n in ("fresh", "used", "lused") if n in S]))
    return dict(verdict="not reproduced: nothing settled", size=None)


# ------------------------------------------------------------------------------------------------ the service
def post(base, path, body, timeout=1800):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def ask(base, prompt, n):
    t = time.time()
    r = post(base, "/v1/completions", dict(model=MODEL, prompt=prompt, max_tokens=n, temperature=0, ignore_eos=True,
                                           return_token_ids=True))
    c = r["choices"][0]
    return dict(ids=c["token_ids"], text=c["text"], cached=r["usage"]["prompt_tokens_details"]["cached_tokens"],
                s=round(time.time() - t, 2))


def filler(i, words):
    return f"Inventory list {i}.\n" + "\n".join(f"Item {i * 977 + j}: {(i * 31 + j * 17) % 1009} units." for j in range(words))


def main() -> int:
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/determinism"))
    ap.add_argument("--ckpt", default="/scratch/models/ergo/fp8-row-kn")
    ap.add_argument("--dspark", default="/scratch/models/ergo/dspark")
    ap.add_argument("--arms", default=",".join(a[0] for a in ARMS))
    ap.add_argument("--ready-timeout", type=float, default=2400)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads(REF.read_text())
    prompt, n, L = ref["prompt_text"], len(ref["output_ids"]), len(ref["prompt_ids"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=f"{HOOK}:{ROOT}", ERGO_DET_DIR=str(out), ERGO_CHECKPOINT=a.ckpt, ERGO_MODEL_DIR=a.ckpt,
               ERGO_META_DIR=a.ckpt, ERGO_DSPARK_DIR=a.dspark)
    log = open(out / "service.log", "wb")
    proc = subprocess.Popen([sys.executable, "-m", "merlin.serving.ergo.service", "--profile", "C32", "--host", "127.0.0.1",
                             "--port", str(port), "--log-dir", str(out / "service"), "--meta-dir", a.ckpt],
                            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    res = dict(arms={}, seconds={})

    def ctl(tag, layers=False, sched="served"):
        tmp = out / "ctl.tmp"
        tmp.write_text(json.dumps(dict(tag=tag, layers=layers, sched=sched)))
        tmp.replace(out / "ctl.json")

    def save():
        (out / "verdict.json").write_text(json.dumps(res, indent=1))

    steps_f, seen = out / "steps.jsonl", 0

    def steps(tag):
        nonlocal seen
        with open(steps_f) as f:
            f.seek(seen)
            recs = [json.loads(x) for x in f]
            seen = f.tell()
        return [r for r in recs if r["tag"] == tag]

    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"service exited {proc.returncode} during start-up; see service.log")
            if time.time() - t0 > a.ready_timeout:
                raise TimeoutError("service not ready")
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(5)
        res["ready_s"] = round(time.time() - t0, 1)
        print("ready", res["ready_s"], flush=True)
        ctl(None)
        ask(base, prompt, n)  # compiles what a lone request needs beyond the warm-up
        for name, reps, reset, layers, sched in [x for x in ARMS if x[0] in a.arms.split(",")]:
            t1 = time.time()
            if name == "fresh":
                assert post(base, "/admin/reset", {})["reset"]
            if name == "used":
                ctl(None)
                with cf.ThreadPoolExecutor(24) as ex:
                    list(ex.map(lambda i: ask(base, filler(i, 400), 24), range(24)))
                for i in range(24):
                    ask(base, filler(1000 + i, 3), 4)
            runs = []
            for k in range(reps):
                if reset:
                    assert post(base, "/admin/reset", {})["reset"]
                tag = f"{name}/{k}"
                ctl(tag, layers, sched)
                r = ask(base, prompt, n)
                r["steps"] = steps(tag)
                ctl(None)
                if r["cached"] or not r["steps"]:
                    raise RuntimeError(f"{tag}: cached {r['cached']}, {len(r['steps'])} recorded steps")
                if layers and not any(s["layers"] for s in r["steps"]):
                    raise RuntimeError(f"{tag}: no layer was recorded (multi-layer regions?)")
                runs.append(r)
                first = r["steps"][0]
                print(tag, "s", r["s"], "steps", len(r["steps"]), "slot", first["slot_before"], "lpages", first["lpages"],
                      "gpages", first["gpages"], "same text as first", r["ids"] == runs[0]["ids"], flush=True)
            S = arm_summary(runs, L)
            S["ids"], S["texts_first"] = [r["ids"] for r in runs], runs[0]["text"]
            S["placement"] = [[r["steps"][-1][k] for k in ("lpages", "gpages", "slot_before")] for r in runs]
            res["arms"][name], res["seconds"][name] = S, round(time.time() - t1, 1)
            print("ARM", name, json.dumps({k: S[k] for k in ("n", "texts", "bits", "drafts_first", "flips")}), flush=True)
            for c in S["pairs"]:
                print("   ", json.dumps({k: c[k] for k in ("bits", "feed", "max_top_delta")}), flush=True)
            save()
        # alignment alone: do the first texts of the served / n3 / plain arms differ, and where
        A = res["arms"]
        if "used" in A:
            for m in ("reset", "n3", "plain"):
                if m in A:
                    p, q = A["used"]["ids"][0], A[m]["ids"][0]
                    res[f"used_vs_{m}"] = next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), None)
        res["verdict"] = verdict(A)
        save()
        print("VERDICT", json.dumps(res["verdict"]), {k: v for k, v in res.items() if k.startswith("used_vs")}, flush=True)
        return 0
    finally:
        save()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(180)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        print("service exit", proc.returncode, flush=True)


if __name__ == "__main__":
    sys.exit(main())
