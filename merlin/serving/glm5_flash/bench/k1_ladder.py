"""glm-agentx-uc-c64 plan 1 step 1 (feasibility, no profile changes): on the P/D decode pool, at the same verify rows, a
k = 1 iteration (12 requests x 2 rows) against a k = 3 one (6 x 4), and the free HBM of a 150-page k = 1 replica.

    python -m merlin.serving.glm5_flash.bench.k1_ladder --out DIR       (32 cores: NEURON_RT_VISIBLE_CORES)

One 32-rank replica on AGENTX_UC_C32_PD_D's layout (TP8 x DP4 x EP32, verify rows 16 / 24, its bucket ladder and
item-local MoE) with two changes in `configs`: the arena at ARENA_PAGES = 150 pages (the profile: 90) and the CP decode
sites at dsa_cp_fuse 2 in EVERY arm (the profile's level 3, one program per site, serves 4 rows per request only). The
arms are engine configs on the same weights and pools:
  k3   mtp_k 3, 7 slots (6 requests x 4 rows at 24 rows)     k1   mtp_k 1, 13 slots (12 requests x 2 rows)
  k1s  k1 with the pooled keys gathered per select call (`dsa.set_cp_pk_split`, off in every profile; at 16 rows, one
       select call, k1s runs k1's graphs: a null control)
All need 25 KDA slots; the pools are k1's. Every rank, in order (--stage main):
  1. builds the engine and runs the served startup self-test on the k1 config (KDA pairs; the fused site at n = 2
     against the unfused one, every row bucket x context bucket from 262,144), then the k3 cases of the timed shapes it
     lacks (KDA quads, the fused site at n = 4) and the fused site at n = 2 and 24 rows with the split gather; any
     failure exits the rank non-zero;
  2. allocates the pools; warms SHAPES in every arm (the run stops unless each compiled graphs of its own);
  3. times rounds behind the quiet gate (`deep_premium_probe.gate`: 10 s pre-window outside load <= --gate-line, 1 s
     sampler): per round every shape in `visit_order` (an order and its mirror; the order rotates by round); a visit =
     `pd_fuse_ladder.chain`: one fresh iteration (excluded: the post-idle one), then 21 pipelined ones; its statistic =
     the chain's time per iteration. Every block must commit the synthetic target (k3: 3 tokens, k1 / k1s: 2) every
     iteration;
  4. loads the rest of k1s's 16 verify shapes and the 24 -> 16 row transition, and measures every rank's free HBM
     (allocate until refused). The other arms' shapes are still loaded, so this is a LOWER bound for a k1 replica.
If step 4 fails or reads under HBM_KILL_GIB, the launcher runs --stage hbm: a fresh k1s-only replica (self-test, pools,
all its shapes, the probe), whose reading governs.

Statistic, per shape: d' = the median over counting rounds of mean(k1s) - mean(k3), ms per pipelined iteration; d = the
same of k1 - k3, for information.
Frozen lines (the lead, 2026-12-24, before data), on d' at 24 x 786,432: KILL if d' >= +2.0 ms, or a rank has < 0.5 GiB
free at 150 pages, or a self-test fails; GO if d' <= -1.0 ms; between: REPRICE; INVALID below 5 counting rounds.
--level 4 (step 2; `configure`): the same method on the SERVED configs, the CP decode sites at dsa_cp_fuse 4: k3 =
AGENTX_UC_C64_PD_D's engine config, k1 = AGENTX_UC_C64_K1_PD_D's (each with its own NKI combine buckets), at k1's arena
and pools; no split arm (level 4's site reads the pooled keys itself). SHAPES_L4, 24 x 786,432 first and governing; the
orders are k3 k1 k1 k3 and k1 k3 k3 k1 by turns. Self-test: the k1 profile's start-up list as it is (the 2-row site bit
for bit against level 2 at every served shape, the NKI combine at 2 rows), then k3's cases of the timed shapes.
Lines at level 4 (worker-p1, 2026-12-24, before any level-4 device data; the values are step 1's), on d = k1 - k3 per
pipelined iteration at 24 x 786,432: KILL if d >= +2.0 ms, or a rank has < 0.5 GiB free with every k1 shape loaded, or
a self-test fails; GO if d <= -1.0 ms and no other shape reads d >= +2.0 ms; else REPRICE; INVALID below 5 counting
rounds.
--level 4 --arm k2 (glm-agentx-uc-c64 plan 14 step 2; `configure`): the same method with k2 = AGENTX_UC_C64_K2_PD_D's
engine config (8 requests x 3 rows, 24 rows only) in k1's place, at its arena (130 pages); SHAPES_K2; every k2 shape
loaded for the free HBM. Self-test: the k2 profile's start-up list as it is (the 3-row site bit for bit against level 2
at every served shape, the NKI combine, the KDA chain of 3), then k3's cases of the timed shapes.
Lines (the lead, 2026-12-24, before any k 2 device data), on d = k2 - k3 per pipelined iteration at 24 x 786,432: KILL
if d >= +2.5 ms, or a rank has < 0.5 GiB free with every k2 shape loaded, or a self-test fails; GO if d <= +0.5 ms and
no other shape reads d >= +2.0 ms; else REPRICE; INVALID below 5 counting rounds.
With GLM_SERVICE_TEST_STUB=1 and --world 8: the CPU plumbing (stub engine and self-test; no graphs, no HBM)."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import json
import os
import statistics
import sys
import time
from pathlib import Path

from merlin.serving.glm5_flash.bench import deep_premium_probe as DP
from merlin.serving.glm5_flash.bench import pd_fuse_ladder as FL

MOD = "merlin.serving.glm5_flash.bench.k1_ladder"
PROFILE = FL.PROFILE  # the decode pool whose layout both arms run
SHAPES = ((24, 786432), (24, 262144), (16, 786432))
GOV = (24, 786432)
ARMS = {"k3": (3, False), "k1": (1, False), "k1s": (1, True)}  # (mtp_k, the split gather)
BASE, GOV_ARM = "k3", "k1s"
ROUNDS, MAX_ROUNDS = 9, 15  # multiples of the three orders
FUSE = 2
FUSE_ROWS = (16, 24)
ARENA_PAGES = 150
SEATS_K1 = 12
# neuronx-cc fails ([NCC_ISCH907]) on the self-test's unfused reference region at 2 rows per request and C 262,144 (Pl
# 8192, `dsa.arena_scores`); its 1-row form compiles, same values (`pair_scores_by_row`). The timed and loaded shapes
# never take it: at Pl 8192 they run level 2, and at Pl 4096 the served region compiles as it is.
PAIR_SCORES_POOLS = 8192
KILL_MS, GO_MS, HBM_KILL_GIB = 2.0, -1.0, 0.5  # FROZEN (the lead, 2026-12-24)
SLOW_MS = 2.0  # --level 4: no other shape at or past it for a GO
# --level 4: the served profiles' configs
PROFILE_L4, PROFILE_K1_L4 = "AGENTX_UC_C64_PD_D", "AGENTX_UC_C64_K1_PD_D"
SHAPES_L4 = ((24, 786432), (24, 524288), (16, 786432))
ROUNDS_L4, MAX_ROUNDS_L4 = 10, 16  # multiples of the two orders
LEVEL_ARGV = ()  # the ranks' --level and --arm (`configure`)
NEW, PROFILE_NEW = "k1", PROFILE_K1_L4  # the arm under test besides BASE, and its served profile (--level 4)
# --arm k2 (plan 14 step 2)
PROFILE_K2, ARENA_PAGES_K2 = "AGENTX_UC_C64_K2_PD_D", 130
SHAPES_K2 = ((24, 786432), (24, 524288), (24, 262144))
KILL_MS_K2, GO_MS_K2 = 2.5, 0.5  # FROZEN (the lead, 2026-12-24)
T0 = time.time()


def configure(level: int, arm: str = "k1") -> None:
    """Select step 1's ladder (2) or the served level-4 configs' (4), there k 1 or k 2 against k 3: the module's arms,
    shapes, profiles, rounds and lines."""
    global FUSE, PROFILE, SHAPES, ARMS, GOV_ARM, ROUNDS, MAX_ROUNDS, LEVEL_ARGV
    global NEW, PROFILE_NEW, ARENA_PAGES, KILL_MS, GO_MS
    if arm == "k2" and level != 4:
        raise SystemExit("--arm k2 runs at --level 4 only")
    if level == FUSE:
        return
    assert (FUSE, level) == (2, 4), (FUSE, level)
    FUSE, PROFILE, SHAPES, GOV_ARM = 4, PROFILE_L4, SHAPES_L4, "k1"
    ARMS = {arm: ARMS[arm] for arm in ("k3", "k1")}
    ROUNDS, MAX_ROUNDS = ROUNDS_L4, MAX_ROUNDS_L4
    LEVEL_ARGV = ("--level", "4")
    FL.PROFILE = PROFILE  # (the ranks' GLM_PROFILE)
    if arm == "k2":
        NEW = GOV_ARM = "k2"
        ARMS = {"k3": ARMS["k3"], "k2": (2, False)}
        PROFILE_NEW, SHAPES, ARENA_PAGES, KILL_MS, GO_MS = PROFILE_K2, SHAPES_K2, ARENA_PAGES_K2, KILL_MS_K2, GO_MS_K2
        LEVEL_ARGV += ("--arm", "k2")


# ---------------------------------------------------------------------------------------------- pure (CPU-tested)


def configs(base) -> dict:
    """The arms' engine configs from the decode pool's (`settings.engine_config` of PROFILE)."""
    if FUSE == 4:
        return configs_l4(base)
    k1 = dataclasses.replace(base, mtp_k=1, slots=SEATS_K1 + 1, arena_tokens=ARENA_PAGES * 2048, dsa_cp_fuse=FUSE,
                             dsa_cp_fuse_rows=FUSE_ROWS)
    k3 = dataclasses.replace(k1, mtp_k=3, slots=max(base.spec_rows) // 4 + 1)
    assert k1.kda_slots == k3.kda_slots and k3.slots <= k1.slots, (k1.kda_slots, k3.kda_slots)  # one set of pools
    return {"k3": k3, "k1": k1, "k1s": k1}


def configs_l4(base) -> dict:
    """--level 4: `base` (the k 3 pool's served config) on the NEW pool's arena, and the NEW pool's served config."""
    from merlin.serving.glm5_flash.service import settings as S

    k = ARMS[NEW][0]
    mtp, S.MTP_K = S.MTP_K, k  # (`engine_config` reads the deployment's k: GLM_MTP is the k 3 profile's here)
    try:
        new = S.engine_config(world=base.world, prof=S.PROFILES[PROFILE_NEW])
    finally:
        S.MTP_K = mtp
    k3 = dataclasses.replace(base, arena_tokens=new.arena_tokens)
    assert (new.spec_n, k3.spec_n) == (k + 1, 4) and new.arena_tokens == ARENA_PAGES * 2048, (new, k3)
    assert new.kda_slots == k3.kda_slots and k3.slots <= new.slots, (new, k3)
    return {"k3": k3, NEW: new}


def visit_order(r: int) -> tuple:
    """Round r's visits of a shape: the arms rotated by r, then mirrored. Every arm's mean position in a round is the
    same (a linear drift cancels), and over three rounds every arm holds every position equally often."""
    a = tuple(ARMS)
    a = a[r % len(a):] + a[:r % len(a)]
    return a + a[::-1]


def apply_switches(ecfgs: dict) -> None:
    """The process-wide op settings of every arm (after the engine is built: it sets its own config's only)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    dsa.set_cp_fuse(FUSE, rows=tuple((B, e.spec_n) for e in ecfgs.values() for B in e.dsa_cp_fuse_rows))
    if FUSE == 4:  # (the served self-test's own reference form: selftest_k1.reference_by_row)
        return
    pair_scores_by_row(dsa)


def set_arm(eng, ecfgs: dict, arm: str) -> None:
    """The next iterations run `arm`: its engine config and its gather form (the compiled graphs are guarded on it)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    eng.ecfg = ecfgs[arm]
    dsa.set_cp_pk_split(ARMS[arm][1])
    if FUSE == 4:  # the arm's own buckets of the NKI combine
        dsa.set_cp_combine_of(ecfgs[arm], int(ecfgs[arm].arena_cp))


def pair_scores_by_row(dsa) -> None:
    """`dsa.arena_scores` at n 2 and PAIR_SCORES_POOLS as its n 1 form (each row reads its request's keys itself)."""
    served = dsa.arena_scores
    if getattr(served, "by_row", False):
        return

    def arena_scores(q_idx, wts, pk, base, P, n=1):
        return served(q_idx, wts, pk, base, P, 1 if n == 2 and P == PAIR_SCORES_POOLS else n)

    arena_scores.by_row = True
    dsa.arena_scores = arena_scores


def summarize(visits: list[dict], rounds: list[dict], hbm: dict | None) -> dict:
    counting = sorted(r["round"] for r in rounds if r.get("counts"))
    per = {}
    for B, C in SHAPES:
        by, info, rr = {}, {}, {}
        ms = {arm: [] for arm in ARMS}
        for r in counting:
            v = {arm: [x for x in visits if x["round"] == r and (x["B"], x["C"], x["arm"]) == (B, C, arm)]
                 for arm in ARMS}
            if all(v.values()):
                m = {arm: statistics.mean(x["chain_ms"] for x in v[arm]) for arm in ARMS}
                by[r], info[r] = m[GOV_ARM] - m[BASE], m[NEW] - m[BASE]
                rr[r] = (statistics.mean(x["rr_med_ms"] for x in v[GOV_ARM])
                         - statistics.mean(x["rr_med_ms"] for x in v[BASE]))
                for arm in ARMS:
                    ms[arm] += [x["chain_ms"] for x in v[arm]]
        d = list(by.values())
        per[f"{B}x{C}"] = dict(B=B, C=C, rounds=len(d), d_ms=statistics.median(d) if d else None,
                               d_min=min(d, default=None), d_max=max(d, default=None), d_by_round=by,
                               **{f"d_{NEW}_ms": statistics.median(info.values()) if info else None,
                                  f"d_{NEW}_by_round": info},
                               d_read_to_read_ms=statistics.median(rr.values()) if rr else None,
                               **{f"{arm}_ms": statistics.median(x) if x else None for arm, x in ms.items()})
    s = dict(counting_rounds=len(counting), rounds=len(rounds), shapes=per, hbm=hbm)
    s["verdict"], s["conditions"] = verdict(s)
    return s


def verdict(s: dict) -> tuple[str, dict]:
    """The frozen lines (module doc). A reading with the other arms still loaded only bounds the free HBM from below: under
    the line it does not kill, the k1s-only stage decides. d is d' (k1s - k3)."""
    d = s["shapes"][f"{GOV[0]}x{GOV[1]}"]["d_ms"]
    h = s.get("hbm") or {}
    free = h.get("min_gib")
    c = dict(counting_rounds=s["counting_rounds"], d_24_786k=d, free_hbm_min_gib=free, hbm_stage=h.get("stage"))
    if h.get("stage") == "hbm" and free is not None and free < HBM_KILL_GIB:
        return f"KILL ({ARENA_PAGES} pages: {free:.3f} GiB free)", c
    if s["counting_rounds"] < DP.MIN_ROUNDS or d is None:
        return "INVALID", c
    if d >= KILL_MS:
        return f"KILL (d {d:+.3f} ms >= {KILL_MS:+g})", c
    slow = {k: v["d_ms"] for k, v in s["shapes"].items() if FUSE == 4 and (v["d_ms"] or 0.0) >= SLOW_MS}
    if free is None or free < HBM_KILL_GIB:
        return f"INCOMPLETE (no {GOV_ARM}-only free-HBM reading: read the ranks' logs for a refused allocation)", c
    if slow:
        return f"REPRICE (shapes at or past {SLOW_MS:+g} ms: {slow})", c
    return ("GO" if d <= GO_MS else f"REPRICE (d {d:+.3f} ms between the lines)"), c


def needs_hbm_stage(res: dict | None) -> bool:
    """After --stage main: were the rounds timed, and is the free HBM missing or under the line with k3 loaded?"""
    if not res or not res.get("timed"):
        return False
    free = (res["summary"].get("hbm") or {}).get("min_gib")
    return free is None or free < HBM_KILL_GIB


def write_result(out: Path, visits: list, rounds: list, timed: bool, hbm: dict | None) -> dict:
    s = summarize(visits, rounds, hbm)
    (out / "result.json").write_text(json.dumps(dict(
        timed=timed, profile=PROFILE, arms=ARMS, orders=[visit_order(r) for r in range(len(ARMS))],
        shapes=SHAPES, iters=FL.ITERS, fuse=FUSE,
        arena_pages=ARENA_PAGES, lines=dict(kill_ms=KILL_MS, go_ms=GO_MS, slow_ms=SLOW_MS, hbm_kill_gib=HBM_KILL_GIB,
                                            min_rounds=DP.MIN_ROUNDS),
        summary=s, rounds=rounds, visits=visits), indent=1, default=str))
    return s


# ------------------------------------------------------------------------------------------------------- launcher


def launch(a) -> int:
    """`pd_fuse_ladder.launch` (health, the 1 s sampler, the watchdogs) with this module's ranks: --stage main, then
    --stage hbm in DIR/hbm when `needs_hbm_stage`."""
    out = Path(a.out)
    mod, FL.MOD = FL.MOD, MOD  # (the ranks' argv names FL.MOD)
    try:
        a.extra_argv = ("--stage", a.stage) + LEVEL_ARGV
        rc = FL.launch(a)
        res = out / "result.json"
        r = json.loads(res.read_text()) if res.exists() else None
        if (out / "oob.json").exists() or a.stage == "main" and (out / "selftest_fail.json").exists():
            return rc or 4
        if a.stage != "main" or not needs_hbm_stage(r):
            return rc
        DP.say0(f"free HBM missing or under the line with every arm's shapes loaded: a fresh {GOV_ARM}-only replica")
        b = copy.copy(a)
        b.stage, b.out, b.extra_argv = "hbm", str(out / "hbm"), ("--stage", "hbm") + LEVEL_ARGV
        b.timeout_s = a.hbm_timeout_s
        rc = FL.launch(b)
        if (out / "hbm" / "oob.json").exists():
            return rc
        f = out / "hbm" / "hbm.json"
        hbm = json.loads(f.read_text()) if f.exists() else dict(stage="hbm", min_gib=None)
        s = write_result(out, r["visits"], r["rounds"], True, hbm)
        DP.say0(f"VERDICT {s['verdict']}: {json.dumps(s['conditions'])}")
        return rc
    finally:
        FL.MOD = mod


# ---------------------------------------------------------------------------------------------------- rank side


def k3_cases(ST, eng, rank: int, world: int, log, done: set) -> list:
    """The k3 self-test cases of the timed shapes that the k1 list lacks (eng.ecfg = the k3 config)."""
    want = ({f"kda_chain4_b{B}" for B, _ in SHAPES} | {ST.cp_decode_fuse_case_name(B, C) for B, C in SHAPES}) - done
    if FUSE == 4:  # the site against level 3 and the NKI combine against the XLA ops, as k3's own start-up runs them
        want |= {ST.cp_site_r2_case_name(B, C) for B, C in ST.cp_site_r2_cases(eng.ecfg) if (B, C) in SHAPES}
        want |= {ST.cp_combine_case_name(B, lv) for B, lv, _ in ST.cp_combine_cases(eng.ecfg)}
    cases = [c for c in ST.device_cases(eng, rank, world, log) if c.name in want]
    if {c.name for c in cases} != want:
        raise RuntimeError(f"k3 self-test cases missing: {sorted(want - {c.name for c in cases})}")
    return cases


def new_cases(ST, e) -> set:
    """The start-up cases the NEW arm's own list must have run for the timed shapes (e: its config), or raise when its
    one-program sites are not all covered at level 4."""
    n = e.spec_n
    need = {f"kda_pair_b{B}" if n == 2 else f"kda_chain{n}_b{B}" for B, _ in SHAPES}
    need |= {ST.cp_decode_fuse_case_name(B, C, n) for B, C in SHAPES}
    if FUSE == 4:
        from merlin.serving.glm5_flash.service import selftest_k1 as K1
        from merlin.serving.glm5_flash.service import selftest_k2 as K2

        served, cases, name = ((K1.served_sites, K1.cp_site_n2_cases, K1.cp_site_n2_case_name) if n == 2 else
                               (K2.served_sites, K2.cp_site_n3_cases, K2.cp_site_n3_case_name))
        if tuple(x[::2] for x in served(e)) != cases(e):
            raise RuntimeError(f"{NEW} site self-test cases missing: {served(e)}, {cases(e)}")
        need |= {name(B, C) for B, C in SHAPES}
    return need


def split_cases(ST, eng, rank: int, world: int, log) -> list:
    """The k1 list's fused-site cases with several select calls (24 rows, every fused bucket), run with the split
    gather: against the unfused site, as the served cases (eng.ecfg = the k1 config)."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    def split(fn):
        def run():
            prev = dsa.set_cp_pk_split(True)
            try:
                return fn()
            finally:
                dsa.set_cp_pk_split(prev)
        return run

    names = {ST.cp_decode_fuse_case_name(B, C, eng.ecfg.spec_n) for B, C in ST.cp_decode_fuse_cases(eng.ecfg)
             if len(dsa.cp_select_row_chunks(B)) > 1}
    cases = [c._replace(name=c.name + "_split", fn=split(c.fn))
             for c in ST.device_cases(eng, rank, world, log) if c.name in names]
    if not names or len(cases) != len(names):
        raise RuntimeError(f"split self-test cases: {len(cases)} of {sorted(names)}")
    return cases


def worker(a) -> None:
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
        if a.rank == 0:
            log(DP.ECHO_TAG, *x)

    stub, main_stage = S.stub_enabled(), a.stage == "main"
    base = S.engine_config(world=a.world) if stub else S.engine_config()
    assert S.profile().name == PROFILE and base.world == a.world, (S.profile().name, base.world)
    ecfgs = configs(base)
    k1 = ecfgs[NEW]  # (or k2: --arm)
    assert all(B in k1.spec_rows and C in k1.spec_buckets for B, C in SHAPES), (k1.spec_rows, k1.spec_buckets)
    rec("config", stage=a.stage, stub=stub, **{arm: e.to_dict() for arm, e in ecfgs.items() if arm in (NEW, "k3")})
    release = (lambda: None) if stub else W._release_quiet
    barrier = functools.partial(DP._barrier, dist, torch)
    t0 = time.time()
    eng = W.build_engine(k1, a.rank, a.world, log)
    if not stub:
        apply_switches(ecfgs)
    say(f"stage {a.stage}: {PROFILE}'s layout, arena {ARENA_PAGES} pages, dsa_cp_fuse {FUSE}, rows {k1.spec_rows}; "
        f"{NEW} {k1.spec_slots} requests x {k1.spec_n}, k3 {ecfgs['k3'].spec_slots} x {ecfgs['k3'].spec_n}; engine in "
        f"{time.time() - t0:.0f} s{' (STUB)' if stub else ''}")

    # 1. the startup self-test (exits the rank non-zero on any failure)
    t0 = time.time()
    slog = functools.partial(log, DP.ECHO_TAG) if a.rank == 0 else log
    res = ST.run_engine(eng, a.rank, a.world, slog, stub=stub, release=None if stub else release)
    if not stub:
        have = {c["name"] for c in res}
        need = new_cases(ST, k1)
        if need - have:
            raise RuntimeError(f"{NEW} self-test cases missing: {sorted(need - have)}")
        if FUSE == 2:
            res += ST.run(split_cases(ST, eng, a.rank, a.world, log), slog, release=release)
        if main_stage:
            set_arm(eng, ecfgs, "k3")
            res += ST.run(k3_cases(ST, eng, a.rank, a.world, log, have), slog, release=release)
            set_arm(eng, ecfgs, NEW)
    rec("selftest", seconds=round(time.time() - t0, 1), cases=res)
    say(f"SELFTEST passed: {len(res)} cases in {time.time() - t0:.0f} s")
    W._release(log, "self-test")

    # 2. the pools and the warm-up
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "pools")
    rec("pools", pool_bytes=getattr(eng, "pool_bytes", None), page_bytes=0 if stub else DPL.arena_page_bytes(eng))

    def warm(arm: str, B: int, C: int, rep: int) -> None:
        set_arm(eng, ecfgs, arm)
        e = ecfgs[arm]
        if rep == 0:
            release()
            say(f"WARM-BEGIN {arm} spec {B}x{C}")
        t1 = time.perf_counter()
        DP.sync_launches(eng, barrier, rep == 0)
        try:
            h = eng.spec_launch(DPL.iter_plan(e, B, C, "warm", salt=rep))
        finally:
            DP.sync_launches(eng, None, False)
        eng.spec_read(h)
        ms = (time.perf_counter() - t1) * 1e3
        rec("warm", arm=arm, B=B, C=C, rep=rep, ms=round(ms, 2))
        say(f"{'WARM-END ' if rep == 0 else 'warm '}{arm} spec {B}x{C} pass {rep}: {ms:.1f} ms")

    visits, rounds = [], []
    if main_stage:
        for arm in ARMS:
            g0 = 0 if stub else FL.graphs()
            for rep in (0, 1):
                for B, C in SHAPES:
                    warm(arm, B, C, rep)
            if not stub:
                new = FL.graphs() - g0
                say(f"arm {arm}: {new} graphs compiled in its warm-up")
                if new <= 0:
                    raise RuntimeError(f"arm {arm} compiled no graph of its own")
        W._release(log, "warm-up")
        timed_rounds(a, eng, ecfgs, out, visits, rounds, rec, say, barrier, dist, W.Exchange(a.rank), stub)
        if a.rank == 0:
            s = write_result(out, visits, rounds, True, None)
            for key, v in s["shapes"].items():
                say(f"RESULT {key}: d' = {GOV_ARM} - k3 = {FL._f(v['d_ms'])} ms per pipelined iteration (rounds "
                    f"{v['rounds']}, range {FL._f(v['d_min'])}..{FL._f(v['d_max'])}; read-to-read "
                    f"{FL._f(v['d_read_to_read_ms'])}); "
                    f"{NEW} - k3 = {FL._f(v[f'd_{NEW}_ms'])} (information); k3 {FL._f(v['k3_ms'])}, {NEW} "
                    f"{FL._f(v[f'{NEW}_ms'])}, "
                    f"{GOV_ARM} {FL._f(v[GOV_ARM + '_ms'])}")

    # 3. every k1 shape loaded, then the free HBM of every rank
    left = [(B, C) for _, B, C in S.warm_shapes(k1) if not (main_stage and (B, C) in SHAPES)]
    for B, C in left:
        warm(GOV_ARM, B, C, 0)
    set_arm(eng, ecfgs, GOV_ARM)
    Ctop, (lo, hi) = max(k1.spec_buckets), (min(k1.spec_rows), max(k1.spec_rows))
    release()
    h = eng.spec_launch(DPL.iter_plan(k1, hi, Ctop, "warm"))
    h2 = eng.spec_launch(DPL.iter_plan(k1, lo, Ctop, "warm"), h)
    eng.spec_read(h)
    eng.spec_read(h2)
    say(f"every {NEW} shape loaded: {len(S.warm_shapes(k1))} (+ the pipelined {hi} -> {lo} row transition)")
    if not stub:
        n, why = DPL.free_hbm_bytes(eng)
        rec("free_hbm", bytes=n, refusals=why)
        free = torch.zeros(a.world, dtype=torch.float64)
        free[a.rank] = n / 2**30
        dist.all_reduce(free)
        per = [round(x, 3) for x in free.tolist()]
        hbm = dict(stage=a.stage, other_arms_loaded=main_stage, arena_pages=ARENA_PAGES,
                   k1_shapes=len(S.warm_shapes(k1)), min_gib=min(per), max_gib=max(per), per_rank_gib=per)
        say(f"RESULT free HBM at {ARENA_PAGES} pages, {hbm['k1_shapes']} {NEW} shapes"
            f"{' + the other arms (a lower bound)' if main_stage else ''} loaded: min "
            f"{min(per):.3f}, max {max(per):.3f} GiB; per rank {per}")
        if a.rank == 0:
            (out / "hbm.json").write_text(json.dumps(hbm))
            if main_stage:
                s = write_result(out, visits, rounds, True, hbm)
                say(f"VERDICT {s['verdict']}: {json.dumps(s['conditions'])}")
    barrier()
    rec("done")
    say("done")


def timed_rounds(a, eng, ecfgs, out, visits, rounds, rec, say, barrier, dist, xch, stub) -> None:
    hl1 = out / "hostload_1s.tsv"
    g_timed = 0 if stub else FL.graphs()
    say(f"timed phase: rounds over {SHAPES} x {visit_order(0)} (rotating), a visit = 1 fresh + {FL.ITERS + 1} chained "
        f"iterations; gate: pre-window {DP.GATE_WIN_S:g} s outside <= {a.gate_line:g} cores (wait <= {a.gate_max_wait_s:g} s); until "
        f"{a.rounds} count (max {a.max_rounds}, none past {a.time_end_s:.0f} s)")
    idle_from, n_count, r = time.time(), 0, 0
    while not DP._bcast(a, dist, n_count >= a.rounds or r >= a.max_rounds or time.time() - a.t0 > a.time_end_s):
        g = DP.gate(a, hl1, dist, say, idle_from)
        tr0 = time.time()
        for B, C in SHAPES:
            line = []
            for arm in visit_order(r):
                set_arm(eng, ecfgs, arm)
                barrier()
                v = FL.chain(eng, ecfgs[arm], B, C, xch)
                v.update(round=r, B=B, C=C, arm=arm)
                rec("visit", **v)
                visits.append(v)
                line.append(f"{arm} {v['chain_ms']:.2f}")
                want = min(2, ecfgs[arm].mtp_k)  # dpool.ACCEPT, at most k
                if not stub and v["accepts"] != [want]:
                    raise RuntimeError(f"{arm} {B}x{C}: accepted {v['accepts']}, the synthetic target is {want}")
            say(f"round {r} {B}x{C}: " + " ".join(line))
        idle_from = time.time()
        rr = None
        if a.rank == 0:
            hz, rows = DP.read_hostload(hl1, tail_bytes=1 << 16)
            inwin = DP.window_load(rows, hz, tr0, idle_from)
            rr = dict(round=r, counts=bool(g["quiet"]), gate_wait_s=g["waited_s"], pre=g["pre"], in_window=inwin,
                      recompiles=0 if stub else FL.graphs() - g_timed)
            rounds.append(rr)
            say(f"round {r}: {'COUNTS' if rr['counts'] else 'does NOT count'} (pre-window outside "
                f"{(g['pre'] or {}).get('outside_cores')} cores after {g['waited_s']:.0f} s; in-window outside "
                f"{(inwin or {}).get('outside_cores')}; recompiles {rr['recompiles']}); {idle_from - tr0:.0f} s")
            write_result(out, visits, rounds, False, None)
        rr = DP._bcast(a, dist, rr)
        rec("round", **rr)
        n_count += int(rr["counts"])
        r += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--stage", choices=("main", "hbm"), default="main")
    ap.add_argument("--world", type=int, default=32)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=None, help="counting rounds wanted (the level's)")
    ap.add_argument("--max-rounds", type=int, default=None)
    ap.add_argument("--level", type=int, choices=(2, 4), default=2, help="dsa_cp_fuse: 4 = the served configs")
    ap.add_argument("--arm", choices=("k1", "k2"), default="k1", help="the arm against k3 (k2: --level 4 only)")
    ap.add_argument("--time-end-s", type=float, default=5400.0, help="no round starts past this (s from --t0)")
    ap.add_argument("--timeout-s", type=float, default=7800.0, help="--stage main's ranks are killed past this")
    ap.add_argument("--hbm-timeout-s", type=float, default=11400.0, help="the k1s-only stage's, from the same start")
    ap.add_argument("--warm-stall-s", type=float, default=1200.0, help="a shape's warm-up pass 0 bound (cold compiles)")
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--comm-port", type=int, default=None)
    ap.add_argument("--gate-line", type=float, default=4.0)
    ap.add_argument("--gate-max-wait-s", type=float, default=DP.GATE_MAX_WAIT_S)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or T0
    configure(a.level, a.arm)
    a.rounds, a.max_rounds = a.rounds or ROUNDS, a.max_rounds or MAX_ROUNDS
    if a.worker:
        worker(a)
        return 0
    return launch(a)


if __name__ == "__main__":
    sys.exit(main())
