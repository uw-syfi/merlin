"""glm-agentx-uc-c32 plan 9 step 3: the fused CP decode site (level 2, the indexer scores in the select kernel) on the
P/D decode pool, on device: its verify-iteration ladder fused against unfused, after its startup self-test.

    python -m merlin.serving.glm5_flash.bench.pd_fuse_ladder --out DIR       (32 cores: NEURON_RT_VISIBLE_CORES)

One 32-rank replica of AGENTX_UC_C32_PD_D (the 8P:8D deployment's decode pool: TP8 x DP4 x EP32, MTP k = 3 verify rows
16 / 24 = 4 / 6 requests x 4, the profile's dsa_cp_fuse 2 on those rows). Every rank, in order:
  1. builds the engine (`worker.build_engine`) and runs the served startup self-test (`selftest.run_engine`: the D
     pool's verify-path cases, with the fused site's cases, one per fused (B, n, Pl) shape: 16 / 24 rows at every verify
     bucket from 262,144, fused against unfused with the real TP collectives); any failure exits the rank non-zero, and
     the launcher reports the frozen KILL;
  2. allocates the request pools;
  3. warms the ladder (SHAPES: 16 / 24 rows x 262k / 393k / 786k / 1M, plan 11's "warm" iteration form,
     `dpool.iter_plan`) in both arms: "u" (dsa.CP_FUSE 0: today's unfused decode pool) and "f2" (the profile's level 2;
     CP_FUSE_ROWS stays the profile's). The arm is the module level the traced regions read, which Dynamo guards: each
     arm keeps its own graphs. The run stops unless switching to f2 compiled new graphs (the DSA-bearing regions), and
     records any recompile after the warm-up. During each shape's pass 0 a CPU barrier follows every region launch
     (the probe's `SyncAfter`), so no rank waits inside a collective for a peer's compile;
  4. times rounds behind the quiet gate (plan 9 step 2's: the 10 s pre-window outside load, host /proc/stat busy minus
     this job's cgroup usage over the launcher's 1 s samples with every rank idle, <= 1.0 core; polls every 10 s, waits
     <= 10 min, after which the round runs and does not count): per round every shape, its arms in ABBA order (u, f2,
     f2, u); a visit = one fresh iteration, then a chain of ITERS pipelined iterations in the served order (launch the
     next from the in-flight one, the gloo exchange, read the in-flight one); its statistic = the chain's time per
     iteration (first launch to last read / (ITERS + 1); the read-to-read median beside it).
Statistic (rank 0): per shape, the median over counting rounds of the per-round improvement mean(u) - mean(f2) (ms per
verify iteration). Frozen lines (the lead's, before data): GO if the 1M step improves >= 8 ms at 16 rows and >= 10 ms
at 24 rows, every self-test having passed; KILL if a self-test fails or the 16-row 1M improvement is < 3 ms; else
PARTIAL; INVALID below 5 counting rounds. Rounds run until 8 count (at most 14, none past --time-end-s).

The launcher (`deep_premium_probe`'s): Neuron health before (exit 2 without running when neuron8-15 or this job's
chips report an unhealthy component) and after, the 1 s load sampler, the rank processes off the agents' CPU cap in
fresh temp working directories with the service's rank environment (GLM_PROFILE, GLM_MTP = the profile's k, one
NEURON_RT_ROOT_COMM_ID, NEURON_RT_EXEC_TIMEOUT from the job), and its watchdogs (a shape's pass 0 past --warm-stall-s,
no rank output for --stall-s while no neuronx-cc runs, --timeout-s, a failed rank). Writes DIR/result.json (rank 0).
With GLM_SERVICE_TEST_STUB=1 and --world 8: the CPU plumbing only (stub engine and self-test, no arms).

glm-agentx-uc-c32 plan 40 step 2 (`--ab f2f3`): the same ladder with arms "f2" (dsa.CP_FUSE 2: D1's served level-2
site) and "f3" (level 3, the profile's: the one-program site with its in-kernel TP all-gather), ABBA (f2, f3, f3, f2),
SHAPES 24 x 786,432 (the frozen shape) and 16 x 786,432 (information); the self-test is the served one (with the site's
level 3 vs 2 bitwise cases). Statistic: per shape the median over counting rounds of mean(f2) - mean(f3) ms per
verify iteration. Frozen lines (plan 40, before data): GO if the 24 x 786k iteration improves >= 8 ms with every
self-test passed; KILL if a self-test fails or it improves < 8 ms; INVALID below 5 counting rounds.

glm-agentx-uc-c32 plan 53 step 2 (`--ab f3f4`): arms "f3" (dsa.CP_FUSE 3: E2's level-3 site) and "f4" (level 4, the
profile's: the re-pipelined site), ABBA (f3, f4, f4, f3), SHAPES 24 x 786k, 16 x 262k, 24 x 262k and 16 x 786k, plus
an A/A null control at 24 x 786k (f3 against "f3a", level 3 again: f3's graphs) visited after them in every round; the
self-test is the served one (with the level 4 vs 3 cases). After the warm-up, the arms' greedy ids per shape on plan
38's served-like geometry (`moe_local_ladder.ids_shape`: a full restore before each of f3, f4, f3 again; the repeated
f3 is the reset control). Statistic: per shape the median over counting rounds of mean(f3) - mean(f4) of the visits'
chain times (the pipelined iterations; the post-idle fresh iteration is excluded); S = the four shapes' sum. Frozen
lines (the lead, 12-23, before any build or data): GO if S >= 3.5 ms with every shape > 0, every self-test passed and
the ids equal; KILL if a self-test fails, the ids differ or S < 1.75 ms; else PARTIAL; NOT COMPARABLE if the A/A control
reads |mean(f3) - mean(f3a)| > 0.75 ms or the reset control disagrees; INVALID below 5 counting rounds. Each round's
pre-window and in-window outside load is recorded, with the Pearson r of each shape's per-round difference (and of the
round's sum) against them.

glm-agentx-uc-c32 plan 56 step 2 (`--ab xnki`): the same paired ladder on the CP decode combine, the site at E2 + 53's
level 4 in both arms: "xla" (dsa.CP_COMBINE "xla": fbed4a0e's XLA ops) and "nki" (the profile's: the combine as one
NKI program, `dsa_cp_combine_nki`, at the buckets it serves, Profile.dsa_cp_combine_buckets), ABBA (xla, nki, nki,
xla) at the primary shapes P56_PRIMARY (24 x 786k, 24 x 524k, 16 x 262k and the largest-context 16-row bucket the
program serves) and the information shapes P56_INFO (24 x 262k, 16 x 786k: XLA buckets, both arms the XLA ops, a null
control), the A/A null control at 24 x 786k (xla against "xlaa", "xla" again: xla's graphs); the self-test is the
served one (with the dsa_cp_combine cases); greedy ids per shape xla, nki, xla again (the reset control). Statistic:
per shape the median over counting rounds of mean(xla) - mean(nki) of the visits' chain times (the 20 pipelined
iterations; the post-idle fresh iteration excluded); S = the primary shapes' sum. Frozen lines (the lead, 2026-12-24
03:32Z, before any build or data; the primary set re-stated by the lead before any ladder data when the program came
to serve only its gated buckets): GO if S >= 2.5 ms with every primary shape > 0, the ids equal, every self-test
bitwise and the reset control bitwise; KILL if S < 1.5 ms, or any bitwise or self-test failure (a self-test, greedy ids
that differ, or any rank's g_all / streams differing bit for bit between the arms); else PARTIAL; NOT COMPARABLE if the
A/A control reads |mean(xla) - mean(xlaa)| > 0.75 ms or the reset control disagrees; INVALID below 5 counting rounds
(at most 14). The information shapes are reported, outside the verdict.

glm-agentx-uc-c64 plan 5 (`--ab c64p5`): plans 53 and 56 together on AGENTX_UC_C64_PD_D, the C64 decode pool: arms "b"
(dsa.CP_FUSE 3 and the XLA combine: the C64 base's pool, AGENTX_UC_C32_PD_D's graphs) and "n" (the profile: level 4,
and the NKI combine at the buckets it serves), ABBA (b, n, n, b) at the primary shape 24 x 786k and the information
shapes 24 x 524k, 16 x 262k and 16 x 786k (16 x 786k: the XLA combine in both arms, so plan 53 alone), the A/A control
at 24 x 786k (b against "ba", b again), greedy ids b, n, b per shape, the served self-test. Statistic: the median over
counting rounds of mean(b) - mean(n) of the visits' chain times at 24 x 786k. One ABBA per round left a per-round
spread of -1.4 .. 3.0 ms there (j123), so the primary shape and the A/A control run the ABBA order 4 times a round.
Frozen lines (plan 5, before any device data): GO at >= 2.0 ms; KILL below 1.0 ms or on any self-test or bitwise
failure (greedy ids, or a rank's g_all / streams between the arms); else PARTIAL; NOT COMPARABLE if the A/A control
reads more than 0.75 ms or the reset control disagrees; INVALID below 5 counting rounds.

The modes f3f4, xnki and c64p5 run AGENTX_UC_C64_PD_D, the profile that serves level 4 and the NKI combine; uf2 and f2f3
run AGENTX_UC_C32_PD_D."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench.oob_watch import OobWatch
from merlin.serving.glm5_flash.bench.oob_watch import text as oob_text

MOD = "merlin.serving.glm5_flash.bench.pd_fuse_ladder"
ROOT = DP.ROOT
PROFILE = "AGENTX_UC_C32_PD_D"
ROWS = (16, 24)
BUCKETS = (262144, 393216, 786432, 1048576)
SHAPES = tuple((B, C) for B in ROWS for C in BUCKETS)
ARMS = {"u": 0, "f2": 2}
ABBA = ("u", "f2", "f2", "u")
BASE, NEW = "u", "f2"  # the arms the statistic compares (mean(BASE) - mean(NEW))
MODE = "uf2"
# plan 56 step 2 (re-stated by the lead, 2026-12-24, before any ladder data, when the program came to serve only its
# gated buckets): the primary shapes, S's terms (24 x 786k, 24 x 524k, 16 x 262k and the largest-context 16-row bucket
# that serves the program: 16 x 1M if its gate is equal, else 16 x 524k, else 16 x 131k), and the information shapes:
# the XLA buckets 24 x 262k and 16 x 786k (both arms serve the XLA ops there: d must read ~0)
P56_PRIMARY = ((24, 786432), (24, 524288), (16, 262144), (16, 1048576))
P56_INFO = ((24, 262144), (16, 786432))
PRIMARY = SHAPES  # the shapes S sums (`configure`: the mode's primary shapes, else all of them)
AB_MODES = {  # --ab: plan 9's ladder (u vs f2) or plan 40 step 2's (f2 vs f3)
    "uf2": dict(arms={"u": 0, "f2": 2}, abba=("u", "f2", "f2", "u"), shapes=SHAPES, base="u", new="f2"),
    "f2f3": dict(arms={"f2": 2, "f3": 3}, abba=("f2", "f3", "f3", "f2"), shapes=((24, 786432), (16, 786432)),
                 base="f2", new="f3"),
    "f3f4": dict(arms={"f3": 3, "f4": 4}, abba=("f3", "f4", "f4", "f3"),
                 shapes=((24, 786432), (16, 262144), (24, 262144), (16, 786432)), base="f3", new="f4"),
    # plan 56 step 2: the arms are dsa.CP_COMBINE (the site at the profile's level 4 in both); S sums the primary
    # shapes (the program's served buckets), the information shapes serve the XLA ops in both arms (d ~ 0 by
    # construction: a null control)
    "xnki": dict(arms={"xla": "xla", "nki": "nki"}, abba=("xla", "nki", "nki", "xla"),
                 shapes=P56_PRIMARY + P56_INFO, primary=P56_PRIMARY, base="xla", new="nki"),
    # glm-agentx-uc-c64 plan 5: an arm is (dsa.CP_FUSE, dsa.CP_COMBINE)
    "c64p5": dict(arms={"b": (3, "xla"), "n": (4, "nki")}, abba=("b", "n", "n", "b"),
                  shapes=((24, 786432), (24, 524288), (16, 262144), (16, 786432)), primary=((24, 786432),), base="b",
                  new="n"),
}
C64_MODES = ("f3f4", "xnki", "c64p5")  # the modes that need level 4 or the NKI combine: AGENTX_UC_C64_PD_D
P40_GO_24 = 8.0  # plan 40 step 2's line: >= 8 ms saved per 24 x 786k verify iteration (f2 - f3); --go-ms sets it
# plan 53 step 2 (--ab f3f4): the A/A null control (shape, its ABBA order: f3 against f3a, both level 3), the id arms
# (f3, f4, f3 again: the reset control) and the frozen lines (the lead, 12-23, before any build or data)
P53_AA = ((24, 786432), ("f3", "f3a", "f3a", "f3"))
P53_AA_KEY = "24x786432_aa"
P53_EXTRA_ARMS = {"f3a": 3}
P53_IDS_ARMS = ("f3", "f4", "f3")
P53_GO_SUM, P53_KILL_SUM, P53_AA_MAX = 3.5, 1.75, 0.75  # ms per verify iteration: S lines, |A/A| bound
# plan 56 step 2 (--ab xnki): the same paired form on the combine (the lead's frozen lines, 2026-12-24 03:32Z): the A/A
# control (xla against xlaa = "xla" again), the id arms, S's lines; bitwise: any rank's g_all / streams differing
# between the arms is a bitwise failure (KILL)
P56_AA = ((24, 786432), ("xla", "xlaa", "xlaa", "xla"))
P56_EXTRA_ARMS = {"xlaa": "xla"}
P56_IDS_ARMS = ("xla", "nki", "xla")
P56_GO_SUM, P56_KILL_SUM, P56_AA_MAX = 2.5, 1.5, 0.75  # ms per verify iteration
# the paired modes (an A/A control, greedy ids, S): their control, extra arms, id arms, lines and whether a rank's
# outputs differing between the arms is a KILL
PAIRED = {"f3f4": dict(aa=P53_AA, aa_key=P53_AA_KEY, extra=P53_EXTRA_ARMS, ids=P53_IDS_ARMS, go=P53_GO_SUM,
                       kill=P53_KILL_SUM, aa_max=P53_AA_MAX, outputs_kill=False, frozen="lead 2026-12-23"),
          "xnki": dict(aa=P56_AA, aa_key=P53_AA_KEY, extra=P56_EXTRA_ARMS, ids=P56_IDS_ARMS, go=P56_GO_SUM,
                       kill=P56_KILL_SUM, aa_max=P56_AA_MAX, outputs_kill=True, frozen="lead 2026-12-24 03:32Z",
                       restated="lead 2026-12-24 (served buckets only): S over the primary shapes"),
          "c64p5": dict(aa=((24, 786432), ("b", "ba", "ba", "b")), aa_key=P53_AA_KEY, extra={"ba": (3, "xla")},
                        ids=("b", "n", "b"), go=2.0, kill=1.0, aa_max=0.75, outputs_kill=True, reps=4,
                        frozen="glm-agentx-uc-c64 plan 5, 2026-12-24")}
ITERS = 20
GO_16, GO_24, KILL_16 = 8.0, 10.0, 3.0  # ms per verify iteration at 1M (the lead's frozen lines)
SALT = 1
T0 = time.time()


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def configure(ab: str, go_ms: float | None = None) -> None:
    """Select the ladder's arms, ABBA order, shapes and compared pair (`AB_MODES`); go_ms: f2f3's GO line."""
    global ARMS, ABBA, SHAPES, BASE, NEW, MODE, P40_GO_24, PRIMARY, PROFILE
    if go_ms is not None:
        P40_GO_24 = float(go_ms)
    m = AB_MODES[ab]
    ARMS, ABBA, SHAPES, BASE, NEW, MODE = dict(m["arms"]), tuple(m["abba"]), tuple(m["shapes"]), m["base"], m["new"], ab
    PRIMARY = tuple(m.get("primary", m["shapes"]))
    PROFILE = "AGENTX_UC_C64_PD_D" if ab in C64_MODES else "AGENTX_UC_C32_PD_D"


def _key(v: dict) -> str:
    """A visit's shape key: "<B>x<C>", or its own ("24x786432_aa": plan 53's A/A control)."""
    return v.get("key") or f"{v['B']}x{v['C']}"


def _shape_stat(visits: list[dict], counting: list[int], key: str, base: str, new: str) -> tuple[dict, dict]:
    """One key's per-round improvement mean(base) - mean(new) over the counting rounds -> (its summary, {round: diff})."""
    diffs, bs, ns, by_round = [], [], [], {}
    for r in counting:
        b = [v["chain_ms"] for v in visits if v["round"] == r and _key(v) == key and v["arm"] == base]
        n = [v["chain_ms"] for v in visits if v["round"] == r and _key(v) == key and v["arm"] == new]
        if b and n:
            by_round[r] = sum(b) / len(b) - sum(n) / len(n)
            diffs.append(by_round[r])
            bs += b
            ns += n
    return dict(rounds=len(diffs), improve_ms=statistics.median(diffs) if diffs else None,
                improve_min=min(diffs) if diffs else None, improve_max=max(diffs) if diffs else None,
                **{f"{base}_ms": statistics.median(bs) if bs else None,
                   f"{new}_ms": statistics.median(ns) if ns else None}), by_round


def pearson(xs: list, ys: list) -> float | None:
    """Pearson r of the pairs where both are known (None below 3 pairs or without spread)."""
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 3:
        return None
    mx, my = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    syy = sum((y - my) ** 2 for _, y in pts)
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    return None if sxx <= 0 or syy <= 0 else round(sxy / (sxx * syy) ** 0.5, 4)


def summarize(visits: list[dict], rounds: list[dict], ids: dict | None = None, selftest_ok: bool = True) -> dict:
    """Per shape: the per-round improvement mean(u) - mean(f2) over counting rounds, its median (the statistic), the
    arms' medians; the frozen reading. --ab f3f4 (plan 53): also the A/A control, S (the shapes' sum), the greedy ids
    and the Pearson r of each shape's (and the sum's) per-round difference against the round's outside load."""
    counting = sorted(r["round"] for r in rounds if r.get("counts"))
    per, by_round = {}, {}
    for B, C in SHAPES:
        k = f"{B}x{C}"
        st, by_round[k] = _shape_stat(visits, counting, k, BASE, NEW)
        per[k] = dict(B=B, C=C, **st)
    s = dict(counting_rounds=len(counting), rounds=len(rounds), shapes=per)
    if MODE in PAIRED:  # plan 53's f3f4, plan 56's xnki
        (B, C), abba = PAIRED[MODE]["aa"]
        st, aa_rounds = _shape_stat(visits, counting, PAIRED[MODE]["aa_key"], abba[0], abba[1])
        s["control"] = dict(B=B, C=C, **st)
        prim = [f"{B}x{C}" for B, C in PRIMARY]  # plan 56: S sums the primary shapes (f3f4: all of them)
        vals = [per[k]["improve_ms"] for k in prim]
        s["sum_ms"] = None if any(v is None for v in vals) else round(sum(vals), 4)
        s["primary"] = prim
        s["information"] = [k for k in per if k not in prim]
        s["ids"] = ids or {}
        load = {r["round"]: r for r in rounds}
        pre = [(load[r].get("pre") or {}).get("outside_cores") for r in counting]
        inw = [(load[r].get("in_window") or {}).get("outside_cores") for r in counting]
        sums = [sum(by_round[k][r] for k in prim) if all(r in by_round[k] for k in prim) else None for r in counting]
        s["pearson"] = {k: dict(pre=pearson([by_round[k].get(r) for r in counting], pre),
                                in_window=pearson([by_round[k].get(r) for r in counting], inw)) for k in per}
        s["pearson"]["sum"] = dict(pre=pearson(sums, pre), in_window=pearson(sums, inw))
        s["pearson"]["aa"] = dict(pre=pearson([aa_rounds.get(r) for r in counting], pre),
                                  in_window=pearson([aa_rounds.get(r) for r in counting], inw))
        s["per_round"] = [dict(round=r, pre_outside=p, in_window_outside=i, sum_ms=sm,
                               **{k: by_round[k].get(r) for k in per}, aa=aa_rounds.get(r))
                          for r, p, i, sm in zip(counting, pre, inw, sums)]
    s["verdict"], s["conditions"] = verdict(s, selftest_ok)
    return s


def verdict(s: dict, selftest_ok: bool = True) -> tuple[str, dict]:
    """The lead's frozen lines on the 1M improvements (16 and 24 rows); --ab f2f3: plan 40's on 24 x 786k; --ab f3f4:
    plan 53's on S, the A/A control, the reset control and the greedy ids; --ab xnki: plan 56's, the same form with its
    lines, and a rank's g_all / streams differing between the arms (where the reset control holds) a KILL."""
    if MODE in PAIRED:
        from merlin.serving.glm5_flash.bench import moe_local_ladder as ML

        P = PAIRED[MODE]
        prim = s.get("primary") or list(s["shapes"])
        per = {k: s["shapes"][k]["improve_ms"] for k in prim}
        S, aa, eq = s.get("sum_ms"), (s.get("control") or {}).get("improve_ms"), ML.ids_equal(s.get("ids"))
        outs = [v.get("outputs_bitwise_all_ranks") for v in (s.get("ids") or {}).values() if v.get("control_equal")]
        c = dict(counting_rounds=s["counting_rounds"], sum_ms=S, per_shape=per, aa_ms=aa, ids_equal=eq,
                 selftest_ok=selftest_ok,
                 information={k: s["shapes"][k]["improve_ms"] for k in s.get("information") or ()})
        if P["outputs_kill"]:
            c["outputs_bitwise_all_ranks"] = all(outs) if outs else None
        if not selftest_ok:
            return "KILL (a startup self-test failed)", c
        if eq is False:
            return "KILL (the arms' greedy ids differ)", c
        if P["outputs_kill"] and any(o is False for o in outs):
            return "KILL (a rank's g_all / streams differ bit for bit between the arms)", c
        if s["counting_rounds"] < DP.MIN_ROUNDS or S is None or aa is None:
            return "INVALID", c
        if abs(aa) > P["aa_max"]:
            return f"NOT COMPARABLE (A/A control {aa:.3f} ms, |diff| > {P['aa_max']:g})", c
        if eq is None:
            return "NOT COMPARABLE (the reset control disagrees, or no ids were compared)", c
        if S < P["kill"]:
            return f"KILL (S {S:.3f} ms < {P['kill']:g})", c
        if S >= P["go"] and all(v > 0 for v in per.values()):
            return "GO", c
        return "PARTIAL", c
    if MODE == "f2f3":
        i24 = s["shapes"].get("24x786432", {}).get("improve_ms")
        c = dict(counting_rounds=s["counting_rounds"], improve_24_786k=i24, selftest_ok=selftest_ok)
        if not selftest_ok:
            return "KILL (a startup self-test failed)", c
        if s["counting_rounds"] < DP.MIN_ROUNDS or i24 is None:
            return "INVALID", c
        return ("GO", c) if i24 >= P40_GO_24 else (f"KILL (24 x 786k improvement {i24:.2f} ms < {P40_GO_24:g})", c)
    i16 = s["shapes"].get(f"16x{BUCKETS[-1]}", {}).get("improve_ms")
    i24 = s["shapes"].get(f"24x{BUCKETS[-1]}", {}).get("improve_ms")
    c = dict(counting_rounds=s["counting_rounds"], improve_16_1M=i16, improve_24_1M=i24, selftest_ok=selftest_ok)
    if not selftest_ok:
        return "KILL (a startup self-test failed)", c
    if s["counting_rounds"] < DP.MIN_ROUNDS or i16 is None or i24 is None:
        return "INVALID", c
    if i16 < KILL_16:
        return f"KILL (16-row 1M improvement {i16:.2f} ms < {KILL_16:g})", c
    if i16 >= GO_16 and i24 >= GO_24:
        return "GO", c
    return "PARTIAL", c


# ------------------------------------------------------------------------------------------------------- launcher


def spawn(a, out: Path, comm_port: int) -> dict:
    """`deep_premium_probe.spawn`'s launcher for this module's ranks -> {"rc", "stopped", "seconds"}."""
    port = DP._free_port()
    procs, logs = [], []
    cores = DP._cores(a.world)
    extra = a.extra_argv if hasattr(a, "extra_argv") else ("--ab", a.ab, "--go-ms", str(a.go_ms))
    for r, core in enumerate(cores):
        env = dict(os.environ)
        env.update(GLM_PROFILE=PROFILE, NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), RANK=str(r),
                   WORLD_SIZE=str(a.world), LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(a.world), MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(port), NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm_port}", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
        if os.environ.get("GLM_EXEC_BARRIER", "0") != "1":  # (the service's rank environment: frontend.py)
            env["NEURON_RT_DISABLE_EXECUTION_BARRIER"] = "1"
        env.setdefault("NEURON_RT_EXEC_TIMEOUT", "3600")  # (the job's value when it sets one)
        env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
        env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
        env.setdefault("OMP_NUM_THREADS", "4")
        wd = tempfile.mkdtemp(prefix=f"ladder_r{r}_")
        lp = out / f"ladder_r{r:02d}.log"
        argv = [sys.executable, "-m", MOD, "--worker", "--out", str(out), "--rank", str(r), "--world", str(a.world),
                "--port", str(port), "--t0", str(a.t0), "--time-end-s", str(a.time_end_s), "--rounds", str(a.rounds),
                "--max-rounds", str(a.max_rounds), "--gate-line", str(a.gate_line), "--gate-max-wait-s",
                str(a.gate_max_wait_s), *extra]
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen(argv, env=env, cwd=wd, stdin=subprocess.DEVNULL, stdout=fh,
                                          stderr=subprocess.STDOUT))
        logs.append(lp)
    DP.say0(f"{a.world} ranks on cores {cores[0]}-{cores[-1]} (gloo {port}, NEURON_RT_ROOT_COMM_ID 127.0.0.1:"
            f"{comm_port}, NEURON_RT_EXEC_TIMEOUT {os.environ.get('NEURON_RT_EXEC_TIMEOUT', '3600 (default)')})")
    t0 = last = time.time()
    sizes, stopped, failed_at, echo_at, warm = None, None, None, 0, None
    watch, phase, oob = OobWatch(logs), None, None
    while any(p.poll() is None for p in procs):
        time.sleep(2)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        lines, echo_at = DP.echo_lines(logs[0], echo_at)
        for ln in lines:
            print(f"[{time.time() - DP.T0:8.1f}s] r0 {ln}", flush=True)
            if "WARM-BEGIN" in ln:
                warm = (ln.split("WARM-BEGIN", 1)[1].strip(), time.time())
                phase = f"warm-up {warm[0]}"
            elif "timed phase" in ln:
                phase = "the timed phase"
            elif "WARM-END" in ln:
                warm = None
        bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
        if bad and failed_at is None:
            failed_at = time.time()
        if watch.poll():
            time.sleep(1)  # (the rest of the report)
            stopped = oob_text(watch.poll(), phase)
        elif failed_at is not None and time.time() - failed_at > 120:
            stopped = f"rank(s) {bad} exited non-zero"
        elif warm is not None and time.time() - warm[1] > a.warm_stall_s:
            stopped = f"warm-up stall: {warm[0]} pass 0 past {a.warm_stall_s:.0f} s (neuronx-cc: {DP.compiling()})"
        elif time.time() - last > a.stall_s and not DP.compiling():
            stopped = f"stall: no rank printed for {a.stall_s:.0f} s and no neuronx-cc runs"
        elif time.time() - a.t0 > a.timeout_s:
            stopped = f"timeout: {a.timeout_s:.0f} s from the job start"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    for ln in DP.echo_lines(logs[0], echo_at)[0]:
        print(f"[{time.time() - DP.T0:8.1f}s] r0 {ln}", flush=True)
    hit = watch.poll()  # (also a report in the last seconds of a run that ended by itself)
    oob = hit and oob_text(hit, phase)
    secs = round(time.time() - t0, 1)
    DP.say0(f"ranks done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}")
    st_fail = []
    for r, lp in enumerate(logs):
        st_fail += [f"r{r}: {ln.strip()[:240]}" for ln in DP._tail(lp, 4000) if "SELFTEST FAIL" in ln or "MISMATCH" in ln]
    if stopped or any(rc):
        for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
            print(f"  rank {r} last lines:", *[f"\n    {ln}" for ln in DP._tail(logs[r])], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs, "selftest_fail": st_fail[:40], "oob": oob}


def launch(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cores = DP._cores(a.world)
    chips = sorted({c // 4 for c in cores})
    h0 = DP.read_health()
    DP.say0(f"head {os.popen(f'git -C {ROOT} rev-parse HEAD 2>/dev/null').read().strip()} cores "
            f"{os.environ.get('NEURON_RT_VISIBLE_CORES')} chips {chips}; health before: "
            + " ".join(f"neuron{d}=[{t}]" for d, t in h0.items()))
    stub = os.environ.get("GLM_SERVICE_TEST_STUB") == "1"
    bad = [] if stub else DP.health_bad(h0, set(DP.HEALTH_GATE) | set(chips))
    (out / "health_before.json").write_text(json.dumps({str(k): v for k, v in h0.items()}, indent=1))
    if bad:
        DP.say0(f"NOT RUNNING: unhealthy device(s) {bad} among neuron8-15 and this job's chips {chips}")
        return 2
    from merlin.serving.glm5_flash.service import settings as S

    mtp = S.apply_profile_mtp(PROFILE)  # the frontend's: GLM_MTP = the profile's k unless set; the ranks inherit it
    comm = a.comm_port or S.COMM_PORTS[0]
    DP.say0(f"job CPUs (off the cap): {len(DP.pin_off_cap())}; GLM_MTP {mtp}")
    smp = DP.Sampler(out / "hostload_1s.tsv")
    smp.start()
    try:
        run = spawn(a, out, comm)
    finally:
        smp.stop_ev.set()
    h1 = DP.read_health()
    (out / "health_after.json").write_text(json.dumps({str(k): v for k, v in h1.items()}, indent=1))
    changed = {d: (h0.get(d), t) for d, t in h1.items() if h0.get(d) != t}
    DP.say0("health after: " + " ".join(f"neuron{d}=[{t}]" for d, t in h1.items())
            + f"; changed: {changed if changed else 'none'}")
    res = out / "result.json"
    if run.get("oob"):  # plan 14 (j25): no number of this run counts
        DP.say0(f"VERDICT INVALID: {run['oob']}")
        (out / "oob.json").write_text(json.dumps(run["oob"], indent=1))
        return 4
    if run["selftest_fail"]:
        DP.say0(f"VERDICT KILL (a startup self-test failed): {run['selftest_fail'][:6]}")
        (out / "selftest_fail.json").write_text(json.dumps(run["selftest_fail"], indent=1))
    elif res.exists():
        s = json.loads(res.read_text()).get("summary") or {}
        DP.say0(f"RESULT counting rounds {s.get('counting_rounds')} of {s.get('rounds')}; VERDICT {s.get('verdict')}")
    else:
        DP.say0("RESULT none (rank 0 wrote no result.json)")
    return 4 if run["stopped"] or any(run["rc"]) else 0


# ---------------------------------------------------------------------------------------------------- rank side


def graphs() -> int:
    """Dynamo's compiled-graph count in this process."""
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


def set_arm(arm: str) -> None:
    from merlin.serving.glm5_flash.neuron.ops import dsa

    # (the site kernels and their world are built by the engine at the profile's level: 3 for f2f3, 4 for f3f4; plan
    # 56's xnki: the combine's kernel is built by the engine at the profile's "nki", the site at its level 4)
    v = ARMS[arm] if arm in ARMS else PAIRED.get(MODE, PAIRED["f3f4"])["extra"][arm]
    if MODE == "c64p5":
        dsa.CP_FUSE, dsa.CP_COMBINE = v
    elif MODE == "xnki":
        dsa.CP_COMBINE = v
    else:
        dsa.CP_FUSE = v


def visit_plan() -> list[tuple[int, int, tuple, str]]:
    """A timed round's visits in order: (B, C, ABBA order, key) per shape; --ab f3f4 (plan 53) / xnki (plan 56): then
    the A/A control."""
    reps = PAIRED[MODE].get("reps", 1) if MODE in PAIRED else 1  # c64p5: the primary shape and the control repeat ABBA
    out = [(B, C, ABBA * (reps if (B, C) in PRIMARY else 1), f"{B}x{C}") for B, C in SHAPES]
    if MODE in PAIRED:
        (B, C), abba = PAIRED[MODE]["aa"]
        out.append((B, C, abba * reps, PAIRED[MODE]["aa_key"]))
    return out


def chain(eng, ecfg, B: int, C: int, xch) -> dict:
    """One fresh iteration, then ITERS pipelined ones in the served order (`dpool.timed_case`'s) -> the chain's time per
    iteration (first launch to last read / (ITERS + 1)), the read-to-read median, the first fresh iteration, the blocks'
    distinct acceptances over the chain."""
    from merlin.serving.glm5_flash.bench import dpool as DPL

    t1 = time.perf_counter()
    eng.spec_read(eng.spec_launch(DPL.iter_plan(ecfg, B, C, "warm", salt=SALT)))
    fresh = (time.perf_counter() - t1) * 1e3
    plan = DPL.iter_plan(ecfg, B, C, "warm", salt=SALT + 7)
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        t1 = time.perf_counter()
        h = eng.spec_launch(plan)
        reads, infos = [], []
        for _ in range(ITERS):
            h2 = eng.spec_launch(plan, h)
            xch(None)
            infos.append(eng.spec_read(h))
            reads.append(time.perf_counter())
            h = h2
        infos.append(eng.spec_read(h))
        reads.append(time.perf_counter())
    finally:
        gc.enable()
        gc.unfreeze()
    rr = [(reads[i] - reads[i - 1]) * 1e3 for i in range(1, len(reads))]
    return dict(chain_ms=round((reads[-1] - t1) * 1e3 / (ITERS + 1), 4), rr_med_ms=round(statistics.median(rr), 4),
                fresh_ms=round(fresh, 3), accepts=sorted({blk[0] for info in infos for grp in info for blk in grp}))


def worker(a) -> None:
    import functools

    import torch
    import torch.distributed as dist

    log = DP._init(a)
    out = Path(a.out)
    rec = DP.Records(out, a.rank)
    from merlin.serving.glm5_flash.bench import dpool as DPL
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W

    def say(*x):
        log(DP.ECHO_TAG, *x)

    stub = S.stub_enabled()
    ecfg = S.engine_config(world=a.world) if stub else S.engine_config()
    assert S.profile().name == PROFILE and ecfg.world == a.world and ecfg.spec_n == 4, (S.profile().name, ecfg.world)
    assert all(B in ecfg.spec_rows and C in ecfg.spec_buckets for B, C in SHAPES), (ecfg.spec_rows, ecfg.spec_buckets)
    if not stub and MODE == "xnki":  # plan 56: E2 + 53's site (level 4, its rows) in both arms; the profile serves
        # "nki" at the primary shapes' buckets and the XLA ops at the information shapes'
        served = {tuple(bc) for bc in (getattr(ecfg, "dsa_cp_combine_buckets", ()) or ())}
        assert ecfg.dsa_cp_fuse == 4 and tuple(ecfg.dsa_cp_fuse_rows) == ROWS and ecfg.dsa_cp_combine == "nki", (
            ecfg.dsa_cp_fuse, ecfg.dsa_cp_fuse_rows, getattr(ecfg, "dsa_cp_combine", None))
        assert all(bc in served for bc in PRIMARY) and not any(bc in served for bc in SHAPES if bc not in PRIMARY), (
            PRIMARY, SHAPES, sorted(served))
    elif not stub and MODE == "c64p5":  # the new arm is the profile
        served = {tuple(bc) for bc in ecfg.dsa_cp_combine_buckets}
        assert (ecfg.dsa_cp_fuse, ecfg.dsa_cp_combine) == ARMS[NEW] and tuple(ecfg.dsa_cp_fuse_rows) == ROWS and all(
            bc in served for bc in PRIMARY), (ecfg.dsa_cp_fuse, ecfg.dsa_cp_combine, sorted(served))
    elif not stub:  # the profile's level serves the ladder's highest arm (plan 40: level 3, so f2 / f3 both trace)
        assert ecfg.dsa_cp_fuse >= max(ARMS.values()) and tuple(ecfg.dsa_cp_fuse_rows) == ROWS, (
            ecfg.dsa_cp_fuse, ecfg.dsa_cp_fuse_rows, ARMS)
    rec("config", profile=PROFILE, ecfg=ecfg.to_dict() if hasattr(ecfg, "to_dict") else {}, stub=stub)
    t0 = time.time()
    eng = W.build_engine(ecfg, a.rank, a.world, log)
    if a.rank == 0:
        say(f"profile {PROFILE}: world {ecfg.world} tp {ecfg.tp} dp {ecfg.dp}, rows {ecfg.spec_rows}, buckets "
            f"{ecfg.spec_buckets[0]}..{ecfg.spec_buckets[-1]}, dsa_cp_fuse {ecfg.dsa_cp_fuse} rows "
            f"{ecfg.dsa_cp_fuse_rows}; engine in {time.time() - t0:.0f} s{' (STUB)' if stub else ''}")
    # 1. the served startup self-test (exits the rank non-zero on any failure)
    t0 = time.time()
    res = ST.run_engine(eng, a.rank, a.world, say if a.rank == 0 else log, stub=stub,
                        release=None if stub else W._release_quiet)
    rec("selftest", seconds=round(time.time() - t0, 1), cases=res)
    if a.rank == 0:
        fused = [c for c in res if "dsa_cp_decode_fuse" in str(c.get("name", c)) or "dsa_cp_site" in str(c.get("name", c))]
        say(f"SELFTEST passed: {len(res)} cases in {time.time() - t0:.0f} s, {len(fused)} fused-site cases")
    W._release(log, "self-test")
    # 2. the request pools
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")
    # 3. warm-up: every shape in each arm (u first: today's graphs), pass 0 then pass 1
    xch = W.Exchange(a.rank)
    arms = tuple(ARMS) if not stub else (BASE,)
    g_before = {}
    for arm in arms:
        if not stub:
            set_arm(arm)
            g_before[arm] = graphs()
        for rep in (0, 1):
            for B, C in sorted(SHAPES, key=lambda s: (-s[1], -s[0])):
                if rep == 0 and not stub:
                    W._release_quiet()
                if rep == 0 and a.rank == 0:
                    say(f"WARM-BEGIN {arm} spec {B}x{C}")
                t1 = time.perf_counter()
                DP.sync_launches(eng, functools.partial(DP._barrier, dist, torch), rep == 0)
                try:
                    h = eng.spec_launch(DPL.iter_plan(ecfg, B, C, "warm", salt=rep))
                finally:
                    DP.sync_launches(eng, None, False)
                eng.spec_read(h)
                dt = (time.perf_counter() - t1) * 1e3
                rec("warm", arm=arm, B=B, C=C, rep=rep, ms=round(dt, 2))
                if a.rank == 0:
                    say(f"{'WARM-END ' if rep == 0 else 'warm '}{arm} spec {B}x{C} pass {rep}: {dt:.1f} ms")
        if not stub:
            new = graphs() - g_before[arm]
            rec("graphs", arm=arm, new=new)
            if a.rank == 0:
                say(f"arm {arm}: {new} graphs compiled in its warm-up")
            if arm == NEW and new <= 0:
                raise RuntimeError(f"switching to arm {arm} ({ARMS[arm]}) compiled no new graph: the arms would "
                                   "share graphs")
    # 3b. plan 53 (--ab f3f4) / plan 56 (--ab xnki): the arms' greedy ids per shape on plan 38's served-like geometry, a
    #     full restore before each of A, B, A again (f3 f4 f3 / xla nki xla); the two A iterations must agree on the ids
    #     and on every rank's g_all / streams (the reset control; else that shape's ids are NOT COMPARABLE: equal None)
    ids = {}
    if MODE in PAIRED and not stub:
        from merlin.serving.glm5_flash.bench import moe_local_ladder as ML

        for B, C in SHAPES:
            W._release_quiet()
            r_ids = ML.ids_shape(eng, ecfg, B, C, lambda: DP._barrier(dist, torch), arms=PAIRED[MODE]["ids"],
                                 arm_fn=set_arm)
            flags = torch.tensor([int(r_ids["local_d1_loc"]), int(r_ids["local_d1_d1"])], dtype=torch.int32)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)  # every rank's outputs bit for bit
            o3, o4, o3b = r_ids["outs"]
            cmp_ = ML.ids_record(r_ids["outs"], bool(flags[0]), bool(flags[1]))
            cmp_["layout"] = r_ids["layout"]
            ids[f"{B}x{C}"] = cmp_
            ia = PAIRED[MODE]["ids"]  # (A, B, A again)
            rec("ids", B=B, C=C, **{ia[0]: o3, ia[1]: o4, f"{ia[0]}_again": o3b}, **cmp_)
            if a.rank == 0:
                say(f"greedy ids {B}x{C} (served-like layout {r_ids['layout']}): arms equal {cmp_['equal']} "
                    f"({cmp_['blocks_differ']} of {cmp_['blocks']} blocks, {cmp_['tokens_differ']} tokens differ; "
                    f"g_all / streams bitwise on every rank {cmp_['outputs_bitwise_all_ranks']}); {ia[0]} vs {ia[0]} "
                    f"reset control {cmp_['control_equal']} (ids {cmp_['control_ids_equal']}, outputs "
                    f"{cmp_['control_outputs_all_ranks']})")
        set_arm(NEW)
    g_timed = graphs() if not stub else 0
    W._release(log, "warm-up")
    # 4. the timed rounds
    hl1 = out / "hostload_1s.tsv"
    visits, rounds = [], []
    n_count, r = 0, 0
    plan_v = visit_plan()
    if a.rank == 0:
        say(f"timed phase: rounds over {[(k, ab if not stub else (BASE,)) for _, _, ab, k in plan_v]} (shape, arms) x "
            f"(1 fresh + {ITERS} pipelined iterations); gate: pre-window {DP.GATE_WIN_S:g} s outside <= "
            f"{a.gate_line:g} core (wait <= {a.gate_max_wait_s:g} s); until {a.rounds} count (max {a.max_rounds}, none "
            f"past {a.time_end_s:.0f} s)")
    idle_from = time.time()
    while True:
        stop = DP._bcast(a, dist, n_count >= a.rounds or r >= a.max_rounds or time.time() - a.t0 > a.time_end_s)
        if stop:
            break
        g = DP.gate(a, hl1, dist, say, idle_from)
        tr0 = time.time()
        for B, C, abba, key in plan_v:
            for arm in (abba if not stub else (BASE,)):
                if not stub:
                    set_arm(arm)
                DP._barrier(dist, torch)
                v = chain(eng, ecfg, B, C, xch)
                v.update(round=r, B=B, C=C, arm=arm, key=key)
                rec("visit", **v)
                if a.rank == 0:
                    visits.append(v)
            if a.rank == 0:
                vs = [v for v in visits if v["round"] == r and _key(v) == key]
                say(f"round {r} {key}: " + " ".join(f"{v['arm']} {v['chain_ms']:.2f}" for v in vs))
        tr1 = time.time()
        idle_from = time.time()
        rr = None
        if a.rank == 0:
            hz, rows = DP.read_hostload(hl1, tail_bytes=1 << 16)
            inwin = DP.window_load(rows, hz, tr0, tr1)
            rr = dict(round=r, counts=bool(g["quiet"]), gate_wait_s=g["waited_s"], pre=g["pre"], in_window=inwin,
                      recompiles=(graphs() - g_timed) if not stub else 0)
            rounds.append(rr)
            say(f"round {r}: {'COUNTS' if rr['counts'] else 'does NOT count'} (pre-window outside "
                f"{(g['pre'] or {}).get('outside_cores')} cores after {g['waited_s']:.0f} s; in-window outside "
                f"{(inwin or {}).get('outside_cores')}; recompiles {rr['recompiles']}); {tr1 - tr0:.0f} s")
            write_result(out, visits, rounds, final=False, ids=ids)
        rr = DP._bcast(a, dist, rr)
        rec("round", **rr)
        n_count += int(rr["counts"])
        r += 1
    if not stub:
        from merlin.serving.glm5_flash.neuron.ops import dsa

        dsa.CP_FUSE = ecfg.dsa_cp_fuse  # (the profile's level)
        if MODE in ("xnki", "c64p5"):
            dsa.CP_COMBINE = ecfg.dsa_cp_combine  # (the profile's combine)
    if a.rank == 0:
        s = write_result(out, visits, rounds, final=True, ids=ids)
        for key, v in s["shapes"].items():
            role = "" if key not in (s.get("information") or ()) else " (information)"
            say(f"RESULT {key}{role}: improvement {_f(v['improve_ms'])} ms per iteration (rounds {v['rounds']}, "
                f"range {_f(v['improve_min'])}..{_f(v['improve_max'])}); {BASE} {_f(v[BASE + '_ms'])}, {NEW} "
                f"{_f(v[NEW + '_ms'])}")
        if MODE in PAIRED:
            v, (_, aa) = s["control"], PAIRED[MODE]["aa"]
            say(f"RESULT A/A control {PAIRED[MODE]['aa_key']}: {aa[0]} - {aa[1]} {_f(v['improve_ms'])} ms (rounds "
                f"{v['rounds']}, range {_f(v['improve_min'])}..{_f(v['improve_max'])}); S {_f(s['sum_ms'])} ms over "
                f"{s.get('primary')}; Pearson r vs outside load {json.dumps(s['pearson'])}")
        say(f"VERDICT {s['verdict']}: {json.dumps(s['conditions'])}")
    DP._barrier(dist, torch)
    rec("done")
    if a.rank == 0:
        say("done")


def _f(x) -> str:
    return "None" if x is None else f"{x:.3f}"


def write_result(out: Path, visits: list, rounds: list, final: bool, ids: dict | None = None) -> dict:
    s = summarize(visits, rounds, ids)
    lines = dict(go_24_786k=P40_GO_24) if MODE == "f2f3" else dict(go_16=GO_16, go_24=GO_24, kill_16=KILL_16)
    if MODE in PAIRED:
        P = PAIRED[MODE]
        lines = dict(go_sum=P["go"], kill_sum=P["kill"], aa_max=P["aa_max"], min_rounds=DP.MIN_ROUNDS,
                     control=[list(P["aa"][0]), list(P["aa"][1])], ids_arms=list(P["ids"]), frozen=P["frozen"],
                     primary=[list(x) for x in PRIMARY],
                     **({"outputs_bitwise_kill": True} if P["outputs_kill"] else {}),
                     **({"restated": P["restated"]} if P.get("restated") else {}))
    res = dict(final=final, profile=PROFILE, mode=MODE, shapes=[list(x) for x in SHAPES], arms=ARMS, abba=ABBA,
               iters=ITERS, lines=lines, summary=s, rounds=rounds, visits=visits)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=DP.TARGET_ROUNDS)
    ap.add_argument("--max-rounds", type=int, default=DP.MAX_ROUNDS)
    ap.add_argument("--time-end-s", type=float, default=7800.0, help="no round starts past this (s from --t0)")
    ap.add_argument("--timeout-s", type=float, default=8700.0)
    ap.add_argument("--warm-stall-s", type=float, default=2400.0, help="a shape's warm-up pass 0 bound (cold compiles)")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--comm-port", type=int, default=None)
    ap.add_argument("--gate-line", type=float, default=DP.GATE_LINE)
    ap.add_argument("--gate-max-wait-s", type=float, default=DP.GATE_MAX_WAIT_S)
    ap.add_argument("--ab", choices=sorted(AB_MODES), default="uf2",
                    help="arms: uf2 = plan 9's (u vs f2), f2f3 = plan 40 step 2's (f2 vs f3), f3f4 = plan 53 step 2's "
                         "(f3 vs f4, with the A/A control and the greedy ids), xnki = plan 56 step 2's (the combine: "
                         "xla vs nki, the same form)")
    ap.add_argument("--go-ms", type=float, default=P40_GO_24,
                    help="--ab f2f3: GO when the 24 x 786k iteration improves by at least this (ms), else KILL")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or T0
    configure(a.ab, a.go_ms)
    if a.worker:
        worker(a)
        return 0
    return launch(a)


if __name__ == "__main__":
    sys.exit(main())
