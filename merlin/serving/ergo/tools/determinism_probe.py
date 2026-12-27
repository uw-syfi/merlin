"""Why does the C32 service answer one request, sent alone at temperature 0, with two texts? One launch, no served code changed.

    ulimit -c 0; python merlin/serving/ergo/tools/determinism_probe.py --out $VIBESYS_ARTIFACTS_DIR

The request is the evaluator's determinism request (reference/oracle/code_fib.json: 71 prompt tokens, so it is never cached; 256
output tokens). tools/determinism_hook records every step's fed tokens, pages, drafter slot, and per-shard top logits.
By default the four arms of DEFAULT run, which show whether a lone request repeats and why its proposals may not (j5: they
followed the drafter slot, and the slot was the number of requests served before). Arms (n = repeats):
  fresh   6  after one /admin/reset; pages and drafter slots move between repeats, stale content is the request's own
  used   10  after 16 long concurrent and 8 short lone requests: dirty pages and rings (as in the check)
  reset  10  /admin/reset before EACH repeat: same pages, slot, request id, zeroed KV pools and draft ring
  n3      6  3-draft verify blocks, no reset        } same tokens in, other row alignment: what alignment alone does
  plain   3  one row per step (no speculation)      }
  lused   6  as used, with every target layer and the draft layers read back (locates the first differing layer)
  slots   6  drafter slots 0 .. 5 forced, draft layers read back: what the slot alone does to the proposals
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
  slots: expected to differ, not a fault by itself. The first differing record names the origin: ring entries -> the context
         write; "noar" -> the first layer's matmuls / ring attention; "one" but not "noar" -> its attn_tp all-reduces;
         "full" only -> a later layer; none of them but other drafts -> the LM head / Markov steps.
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
#        name, repeats, reset before each, layers (target and draft), scheduling
ARMS = [("fresh", 6, False, False, "served"), ("n3", 6, False, False, "n3"), ("used", 10, False, False, "served"),
        ("reset", 10, True, False, "served"), ("plain", 3, False, False, "plain"), ("lused", 6, False, True, "served"),
        ("lreset", 3, True, True, "served"), ("slots", 6, False, False, "served")]
DEFAULT = "fresh,n3,lused,slots"
SMALL_REL, SMALL_GAP, LARGE_REL, LARGE_GAP = 0.01, 1.5, 0.1, 5.0


# ------------------------------------------------------------------------------------------------ analysis (pure)
def fed(step):
    """The step's fed rows without the request id: (group, start, tokens or count)."""
    return [r[1:] for r in step["rows"]]


def compare(a, b):
    """An arm's first run a and a later run b (b's layer records hold the difference from a). Two runs' step records -> the first bit difference on equal inputs, the first step fed differently, the first token
    flip. After the first token flip or other feed the runs are not comparable step by step, so the walk stops there."""
    out = dict(bits=None, feed=None, max_top_delta=0.0, draft=None)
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
        if out["draft"] is None:
            bad = [ly["i"] for lx, ly in zip(x.get("draft") or [], y.get("draft") or []) if lx["x"] != ly["x"]]
            ring = x.get("ring") != y.get("ring")
            if bad or ring:
                out["draft"] = dict(step=t, ring_differs=ring, differs=bad,
                                    rel={ly["i"]: max(ly["rel"]) for ly in y["draft"] if ly["i"] in bad})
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


def draft_origin(arm):
    """Where the draft layers first differ between an arm's repeats (DOC: slots)."""
    ds = [c["draft"] for c in arm["pairs"] if c.get("draft")]
    if not ds:
        return "LM head / Markov steps" if arm["drafts_first"] else None
    d = min(ds, key=lambda d: d["step"])
    if d["ring_differs"]:
        return "context write (ring entries)"
    return {"noar": "first layer before its all-reduce", "one": "first layer's all-reduce"}.get(d["differs"][0], "a later layer")


def verdict(S):
    def differs(names):
        return [n for n in names if n in S and (S[n]["bits"] or S[n]["drafts_first"] or S[n]["texts"] > 1)]

    out = dict(slot_origin=draft_origin(S["slots"])) if "slots" in S else {}
    bad = differs(("reset", "lreset"))
    if bad:
        arms = [S[n] for n in bad]
        if not any(a["bits"] for a in arms):
            return dict(out, verdict="drafter not repeatable on equal state; target values equal", size=None)
        z = size(arms)
        return dict(out, verdict={"small": "device rounding differs on equal inputs and state",
                                  "large": "wrong data on equal inputs and state (race or clobbered buffer)"}.get(
                                      z, "device not repeatable on equal state; size unclear"), size=z)
    seen = [n for n in ("fresh", "used", "lused", "n3", "plain") if n in S]
    bad = differs(seen)
    if bad:
        by = "target" if any(S[n]["bits"] for n in bad) else "drafter proposals"
        return dict(out, verdict="BUG: output depends on leftover state", arms=bad, origin=by, size=size([S[n] for n in bad]))
    if not seen:
        return dict(out, verdict="incomplete", size=None)
    return dict(out, verdict="repeatable: every repeat equal in " + ", ".join(seen), size=None)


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
    ap.add_argument("--arms", default=DEFAULT)
    ap.add_argument("--ready-timeout", type=float, default=3000)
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
    res, loaded = dict(arms={}, seconds={}), False

    def ctl(tag, layers=False, sched="served", draft=False, slot=None):
        tmp = out / "ctl.tmp"
        tmp.write_text(json.dumps(dict(tag=tag, layers=layers, sched=sched, draft=draft, slot=slot)))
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
            if name in ("used", "lused") and not loaded:
                loaded = True
                ctl(None)
                with cf.ThreadPoolExecutor(16) as ex:
                    list(ex.map(lambda i: ask(base, filler(i, 200), 16), range(16)))
                for i in range(8):
                    ask(base, filler(1000 + i, 3), 4)
            runs = []
            for k in range(reps):
                if reset:
                    assert post(base, "/admin/reset", {})["reset"]
                tag = f"{name}/{k}"
                ctl(tag, layers, sched, draft=layers or name == "slots", slot=k if name == "slots" else None)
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
            S["draft_origin"] = draft_origin(S)
            S["placement"] = [[r["steps"][-1][k] for k in ("lpages", "gpages", "slot_before")] for r in runs]
            res["arms"][name], res["seconds"][name] = S, round(time.time() - t1, 1)
            print("ARM", name, json.dumps({k: S[k] for k in ("n", "texts", "bits", "drafts_first", "flips",
                                                                    "draft_origin")}), flush=True)
            for c in S["pairs"]:
                print("   ", json.dumps({k: c[k] for k in ("bits", "feed", "draft", "max_top_delta")}), flush=True)
            res["verdict"] = verdict(res["arms"])
            save()  # (the read-back regions of the later arms take device memory: keep what is known so far)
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
