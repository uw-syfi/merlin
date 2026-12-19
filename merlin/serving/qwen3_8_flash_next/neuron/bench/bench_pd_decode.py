"""Standalone benchmark and on-device correctness suites of the 8-chip disaggregated decode engine (plan 56): profile
PD_DECODE_8C (32 ranks: attention TP4 x DP8, one DP group per chip, MoE EP32 with plan 50's fused decode MoE kernel,
kv_shards 2 with the SINK block, MTP k = 2 on the sharded QSA path, block decode regions) on the real FP8 checkpoint.
No scheduler, no service, no task benchmark: a --gpus 32 command job.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_decode

One process group of 32 ranks under a progress watchdog (probe_2chip.common.spawn_watched: no progress for --stall-s
kills the group with every rank's last beat; a warm-up past --cold-max-s is a kill line), every rank in a fresh temp
working directory, topology checked (chip = core // 4, DP group g = chip g):
  S1   the engine's startup self-tests at the run's largest shapes (Engine.__init__: plan 50's fused MoE at T = 192 /
       64 / 256 with garbage padded rows, HC at 24 rows, the fused GDN decode at B8 x L3, the sharded QSA decode
       kernels + radix select + counting at 24 rows x the largest bucket (262k: column-chunked scores), the ks2
       masked prefill back); any error -> exit non-zero (kill line 1);
  warm-up  prefill (512, C) and decode (B8, C) at every --buckets C (16k / 64k / 131k / 262k), each with its MTP
       forwards; then (--pool-check) the opt-in whole-pool check (Engine.decode_pool_check: every block of every
       QSA layer's k / v pools read by the decode kernel), priced (summary pool_check);
  MTP  the MTP protocol self-test (decode_pd.mtp_self_test: forced acceptance accept= and the short [y1, d1] first
       verify against exact acceptance, copy prompts, all groups); a failure is kill line 1;
  NUM  --numerics-probe (report only): decode_pd.numerics_probe, teacher-forced decode runs (compositions solo /
       mirror / full x modes exact / all / rej / rej_good) against the teacher-forced prefill logits, per position;
  S3'/S4  the task's oracle sequences, identical on all 8 DP groups: the prefill path's logits at the graded rows
       (S3' control: top-1 and its margin) and the decode path (the prompt prefilled, the output teacher-forced
       through verify steps of 3 rows, accept-all, the verify rows' own logits from the held last-layer streams):
       EVERY group's decode top-1 graded at the contract's bar (0 strong misses at margin >= 4, clear agreement >=
       0.95), decode vs prefill top-1 agreement with both margins of every disagreement, and every position where
       the groups' top-1 differ with each group's decode margin (the margin protocol's data; a difference with a
       margin >= 4 in some group is flagged);
  AL   sampled decoding (T 1.0, top-k 20, top-p 0.95, one uniform per verify row keyed by (seed, rid, position)) of
       plan 51's natural control (6 thinking-on coding questions, chat template; 4 requests per chip) x --al-tokens
       tokens, and the same greedy: acceptance length 1 + accepted / verify rows (band 1.85-2.27 flagged outside;
       greedy < 1.5 is kill line 6); the same on job 1's oracle prompts (report only);
  D1/D2  greedy decoding of 8 prompts per chip x --dd-tokens tokens, twice per arm: D1 on zeroed pools, D2 with every
       KV block but NULL, and every state slot, filled with garbage before the arm (no request live), plus a ragged
       arm (5 live of B8) in each; per step and request the emitted ids, the MTP drafts and a digest of the verify
       rows' final streams must be bitwise equal across all passes of the same composition (kill line 3). The verify,
       MTP pass-1 / pass-2 and MTP prefill masks all run here;
  passkeys  64k (chips 0-3) and 131k (chips 4-7), greedy, --passkey-tokens (64), the text must contain the key;
  timing  one real-text session per chip to the deepest bucket's depth with state snapshots at 15,872 / 65,024 / 130,048
       / 261,120; per bucket 8 forks per chip of the snapshot (shared prefix blocks), primed by a 32-token chunk, then
       --warm-steps + --steps synced decode steps (verify + host acceptance + MTP pass 1 + pass 2) under every rank's
       NRT system profile (system_profile only, never device / DGE-notification captures): wall ms per step, device busy
       per region and per forward, wall - busy (syncs + host); a mixed batch (forks at 16k / 64k / 131k in the 131k
       bucket) by wall clock; then the 131k step at "op" granularity (the attribution pass: per region device time
       mapped to the sim's terms), skipped when the job is past --op-after-s; --op-b10 (with 131072 in --b10-buckets):
       the 131k B10 step too at "op" granularity (key "op131072.b10": where B10's padded rows cost their time).
Job 2 arms (off by default; the served engine's knobs, each against the host step above):
  chain  --chain block,step: EngineConfig.decode_chain (program.build_chain_stages: verify + device-side acceptance
       + MTP passes 1..k in one forward, one host read per step) at "block" (block-queued: the chain's block regions,
       no mid-step sync) and "step" (one region). Warmed at 16k and --chain-buckets. Suite (after D1/D2): per arm
       the MTP protocol self-test on the chain (forced acceptance accept= through the device's acc_force), then
       bitwise ids equality against the host step on plan 51's coding prompts (greedy and sampled, same uniforms)
       and on the oracle prompts (greedy), --eq-tokens per request, and a chain D1/D2 (zeroed vs garbage pools: ids
       and drafts bitwise, and equal to the host D1's ids). Timing: per --chain-buckets bucket and arm, fresh
       forks of the same snapshot, --steps steps, keys "<C>.<arm>";
  G1   --g1: gdn_decode "g1" (plan 46's gdn_core_tkg: in_proj + deferred MTP commit + core + out_proj, one kernel
       per GDN layer; engine/decode_pd.py) for the whole run, every suite and arm; its startup self-test joins S1;
       --qsa-front-pd: qsa_decode_scores "fused_pd_v4" (plan 58's fused QSA decode front, ops/qsa_decode_front_pd.py;
       its device self-test runs in the engine's QSA decode self-test at kv_shards 2) for the whole run;
       --single-slot adds the PLE window (EngineConfig.ple_window): one state slot per request; --drop-classic
       drops the classic GDN in / out layouts (EngineConfig.g1_drop_classic: -1.04 GB per rank);
  FAB  --front-ab (with --qsa-front-pd): last (after the op pass), the 131k B8 and B10 host steps again with the
       nki front on the same engine (decode regions rebuilt and warmed); summary front_ab: the fused front's in-block
       saving per step, per forward (verify, MTP pass 1 at B x 3 rows, pass 2 at B rows) and per verify block region
       (one QSA layer each); its NEFFs sit outside the served HBM peak (hbm_front_ab);
  B10  --b10-buckets: decode bucket 10 (30 verify rows per chip padded to 32 for the MoE: EngineConfig.moe_pad_rows,
       T = 256), 10 forks per chip, the host step, keys "<C>.b10" (40 state slots: 10 x 3 + the session's 3 + its
       snapshots + scratch; the forks share the session's blocks, so 131k fits the bench but not the served pool).
       B10 is an experiment, not a served shape: compiled after the served ones and the chain arms, a B10 shape that
       fails on any rank drops the B10 arm on every rank (j221: neuronx-cc exit 70 INTERNAL at the first B10 decode
       block region, s.embed..L3.qsa_front, on all ranks); --front-ab then warms B10 with the nki front on its own
       (not fatal to the B8 A/B): whether the fused front at 30 rows is the region's cause.
  P65  plan 65 stage 2: --moe-v2 runs the whole job (S1, suites, timing) on moe_routed "fused_decode_v2" (one v2
       launch per MoE block, T <= 512; its S1 self-test at every decode row count plus the in-region form and the
       region NEFF check); --decode-b 12,16 adds those decode buckets (36 / 48 verify rows per chip, no padding),
       compiled after the served shapes like B10 (a failed shape drops that bucket's arm on every rank), timed per
       --decode-b-buckets context as the host step ("<C>.b<n>") and per chain arm at --chain-buckets ("<C>.b<n>.<arm>"),
       n forks per chip of the same snapshot; --r1-control (with --moe-v2): after the op pass, the same engine on
       round 1's kernel (moe_routed "fused_decode", decode regions rebuilt), B8 on the same forks: "<C>.r1" and
       "<C>.r1.<arm>" at --r1-buckets. Summary p65: B x context x (host, chain), wall / busy / tok/s per chip, each
       step / the B8 step at the same context and arm (B10's cliff: 2.10 at 131k in j230; flagged above CLIFF_RATIO),
       r1 vs v2 at B8, plan 65's frozen 131k chain predictions and its kill line (B16 > 1.5 x B8);
  P86  plan 86 stage 2: --profile PD_DECODE_8C_B16_V2G runs the job on moe_routed "fused_decode_v2g" (the whole MoE
       block in one launch; its S1 self-test checks it against v2 at every decode row count); --main-b 16 makes B16
       the main host step: warm-up, the suites, D1/D2 and the "<C>" keys at B16, with no B8 timing. The engine keeps
       the profile's decode buckets (8, 16), so construction and S1 run every row count the service runs (j313: T 64
       / 192 had never run on the device: `main_buckets`). --warm-extra B:C adds served decode shapes to the fatal
       warm-up, e.g. 8:131072 compiles and runs the B8 decode region holding v2g. --v2-control (with the V2G
       profile): after everything served is saved, the same engine and forks back on
       v2 (decode regions rebuilt), the main step at --v2-buckets: "<C>.v2". Summary p86: per context v2g - v2 wall /
       busy / per forward, per MoE launch, against plan 86's frozen step delta (P86_DELTA_MS);
  NCC  a failed neuronx-cc compile's workdir (log, command line, module.mlir, NKI kernels) is kept in the outputs,
       ncc_failed/rank<r>/<hash>/ (ranks 0-3), its first ERROR lines in pd_rank<r>.json / summary ncc_failed. No
       workdir is deleted during the run (j228: deleting passed ones raced the backend's NEFF read).
  IMP  plan 98, --import-arms (with --chain and --lookahead): after the timing is saved, the served hand-off's start-up
       self-test (pd_rank.selftest_import: a staged import exported back bitwise), then per arm the first chain arm's
       lookahead loop on --import-forks forks of the deepest chain bucket's snapshot with the async hand-off's import
       rounds of synthetic records at X MB per step (pool), in pd_decode_lookahead's host order (IMPORT_MODES' comment);
       modes full / copy / put split a round into its H2D staging copies and its put regions. Per rank and step the
       host timers, launches and round (IMPORT_ROW), under the NRT system profile; summary import_load
       (analyze_import): period per arm and step class, host split per round, launch skew, put device time, and the
       attribution against plan 98's predictions (IMPORT_PRED_98) and kill (IMPORT_KILL_MS).
Profile analysis (parent): each rank's executions are mapped to its launches in launch order after a count check
(executions == launches == host records) and an offset check (device start - host launch of every step's first
region constant within 1 ms). summary.json: the kill lines of plan 56 job 1 (S1 error; S4 below the bar; D1 != D2;
HBM peak > 24.6 GB, watchdog stall or cold warm-up > --cold-max-s; the 131k step > 1.5 x 59.6 ms (flag < 0.75 x);
greedy AL < 1.5) and the frozen predictions (50.5 / 54.4 / 59.6 ms at 16k / 64k / 131k).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import time
from pathlib import Path

from .bench_pd_prefill import ORACLE_DIR, ORACLE_NAMES, PASSKEY, FILLER, Progress, _barrier, _corpus, _engine_log, \
    grade, rows_logits, top2
from .probe_2chip.common import CORES_PER_CHIP, chip_layout, env_meta, flashnext_env, fresh_tmp, job_cores, \
    main_guard, out_dir, spawn_watched

WORLD, TP, G = 32, 4, 8
HBM_KILL = 24.6e9
HBM_TARGET = 23.5e9  # the rebalance's peak target: num_blocks_at_target sizes the KV pool to it
BUCKETS = (16384, 65536, 131072, 262144)
DEPTHS = {16384: 15872, 65536: 65024, 131072: 130048, 262144: 261120}  # snapshots: + 32 primed + steps x 3 < bucket
PRICE = {16384: 50.5, 65536: 54.4, 131072: 59.6, 262144: 64.4}  # plan 56 job 1 matched sim price (ms per step)
PRICE_JOB2 = {65536: 48.5, 131072: 53.7}  # plan 56 job 2 (G1, one collective NEFF per step, no mid-step syncs)
PRICE_B10 = {131072: 62.0}  # plan 56: job 1 knobs at B10 (131k)
CHAIN_ARMS = ("block", "step", "block12_fast0")
SUITES = ("mtp", "numerics", "oracle", "al", "dd", "chain", "passkey")
B10 = 10
# plan 65 stage 2 (frozen in plan 65): the 131k chain step with the v2 MoE, ms: (central, low, high) per batch
P65_CHAIN_131K = {8: (61.5, 60.0, 63.0), 12: (66.5, 63.0, 72.0), 16: (72.0, 67.0, 80.0)}
P65_KILL_RATIO = 1.5  # plan 65's kill: the B16 131k chain step > 1.5 x the B8 one (unattributed by an op pass)
CLIFF_RATIO = 1.5  # a bucket's step / the B8 step (same context and arm) above this: B10's cliff (j230: 2.10)
# plan 86 stage 2 (frozen in plan 86): the B16 host step, v2g - v2, ms per step: (central, low, high). MoE launches per
# B16 step: 48 verify layers + MTP pass 1 at T 384, MTP pass 2 at T 128; j304's per-launch saving on typical routes
# (102.5 us at T 384, ~80 at T 128: 84.9 at T 192) -> -5.10 (0.8-1.1x: -4.1 to -5.6), plus the hot trips' share of
# the overflow on real routes (j293 / plan-dmoe ~6.45 ms per B16 step; stage 1 on j148's routes: 0.54-0.68 of it
# removed -> -3.5 to -4.4, central -3.9; low end -2.5 if distinct forks overflow less than j148)
P86_DELTA_MS = (-9.0, -10.0, -6.6)
P86_LAUNCHES = {384: 49, 128: 1}  # MoE launches per B16 step by world rows
KILL_RATIO, FLAG_RATIO = 1.5, 0.75
AL_BAND, AL_GREEDY_KILL = (1.85, 2.27), 1.5
# the sim's job-1 central split at 131k (plan 56 Evidence), ms per step, against the op pass's terms
SIM_TERMS_131K = {"gdn": 9.15, "hc": 4.95, "qsa": 13.4 - 4.8, "moe": 15.6 + 0.69 + 1.53, "coll": 6.24,
                  "head": 1.40 + 2.51, "draft": 4.14, "entry_host": 1.61 + 2.68}
SAMP = (1.0, 20, 0.95)
STRONG_M = 4.0  # the contract's strong margin (logits): a cross-group top-1 difference above it is not a near-tie
# plan 51's natural control (bench_mtp_al_2chip.CODING on 52cf878): 6 short thinking-on coding questions, rendered by
# the checkpoint's chat template as the service's frontend does; plan 51 measured their sampled AL_2 at 1.96-2.16
# (AgentX turns 2.10, golden 2.06)
CODING = (
    "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation.",
    "Implement binary search in Python and explain its time complexity.",
    "Write a JavaScript function that debounces another function.",
    "How do I reverse a singly linked list in C? Show the code.",
    "Write a SQL query that returns the second highest salary from an Employees table.",
    "Write a Python class for an LRU cache with O(1) get and put.",
)


def decode_bucket(buckets, live: int) -> int:
    """The decode bucket a host step of `live` requests per group runs at: the smallest compiled bucket that holds
    them (j302: D1/D2 at 16 live requests ran decode_step at B8 and failed its [8, 3] reshape on every rank)."""
    return min(b for b in buckets if b >= live)


FORK_STRIDE = 4099  # prime: distinct chunk starts for the forks of one depth (--distinct-forks)


def fork_chunk(tokens, depth: int, i: int, distinct: bool):
    """The 32-token chunk that primes fork i of a session snapshot at `depth`: the session's own next 32 tokens
    (every fork alike: a B16 batch is 16 copies of the same 3 verify rows, so the routed MoE sees 24 distinct rows
    per world step, concentrated: v2 overflow trips that real traffic does not take), or with distinct, fork i > 0
    primed by 32 tokens from earlier in the session (start i x FORK_STRIDE mod (depth - 64)): the same context
    length and blocks, 3 distinct verify rows per fork."""
    if not distinct or i == 0:
        return tokens[depth:depth + 32]
    st = (i * FORK_STRIDE) % (depth - 64)
    return tokens[st:st + 32]


# ------------------------------------------------------------------------------------------- plan 98: import load
# --import-arms: the served decode loop's P->D import rounds under the bench's lookahead loop. Per arm, --import-forks
# forks per chip of the deepest chain bucket's snapshot (bucket B stays the main one: free comp slots for the imports)
# run --import-warm + --import-steps steps of the chain in pd_decode_lookahead's host order: launch; serial (release
# the imports whose final round ran two steps before: their puts were read back with the step in between); late
# (arrivals, FIFO admission while the chip has a comp slot: ImportStager.begin on every rank, then
# PDDecodeScheduler._plan_round / _prefetch_round); exch (RecordExchange's per-step header broadcast); book (_issue /
# _prefetch_next: the importing chip's H2D staging copies and put regions, queued behind the step); prep (the next
# step's decode_prepare); bg (pd_rank.SyncGc's young collection, the automatic collector off); the read-back. The
# imports are synthetic records (pd_rank.synthetic_record) over [--import-c0, --import-c1), the retained prefix c0 the
# session's blocks (19 chunks + a final at the defaults, j672's mean import: 18.6 chunks), arriving at a fixed rate of
# X MB per step: pool bytes in `_issue`'s accounting (chunks x chunk_bytes + finals x final_bytes, summed over chips;
# j672 87 MB), one import per whole unit of the accumulated rate, on chips in turn. Modes (ImportStager.issue's
# diagnostics switches): full (today's round), copy (the H2D staging copies only, no put region), put (the put regions
# only: the index rows still go, the payload copies do not, so the regions write the staging set's previous bytes).
# Host placement of an arm (plan 98 stage 1 after j676's kill: the rounds cost the bench 1.0 ms at 90 MB per step, so
# the served excess is host contention), "<mode>@<MB>:<place>": free (the bench as it is: every thread of the rank on
# the job's CPUs), split (the served launch's: every thread on its node's decode share, numa_place._split_node_cpus at
# FLASHNEXT_NUMA_DECODE_CPU_FRAC, as place_rank pins a decode rank under FLASHNEXT_NUMA_SPLIT_ROLES), iso (in that
# share, the rank's main thread alone on one hyperthread of its own physical core: the k-th rank of the node by core id
# takes the share's k-th core; every other thread on the share's remaining hyperthreads). Per arm and rank the CPU time
# of the main thread and of the others (by thread name) from /proc/self/task.
IMPORT_MODES = ("full", "copy", "put")
IMPORT_PLACES = ("free", "split", "iso")
IMPORT_STRIDE = 3  # arrivals take chips 0, 3, 6, 1, 4, 7, 2, 5 in turn (coprime to G)
IMPORT_ROW = ("t0", "t1", "n_dec", "serial", "n_serial", "released", "late", "n_late", "arrivals", "admitted",
              "deferred", "exch", "book", "n_put", "pool", "own", "chips", "copy", "launch", "pack", "prep", "n_prep",
              "bg", "wait", "t_r1", "importing", "miss", "dead", "staged", "wfence", "wcopy", "r0")
# plan 98's frozen stage-0 predictions: the period (ms) under today's rounds at X MB per step (pool), (low, high)
IMPORT_PRED_98 = {0: (83.0, 83.0), 30: (None, 84.0), 90: (88.0, 92.0), 220: (95.0, None)}
IMPORT_KILL_MS = 2.0  # plan 98's kill for stage-1 branches (a) / (b): 90 MB per step costs < 2 ms on the bench


def parse_import_arms(spec: str) -> list:
    """--import-arms "full@0,full@90,copy@90,put@90,full@90:split,full@0" -> [(key, mode, MB per step, place)]: key
    "imp.<mode>.<MB>" (+ ".<place>" unless free), a repeated arm's ".r<n>" (n: its occurrence)."""
    out, seen = [], {}
    for x in (s.strip() for s in (spec or "").split(",") if s.strip()):
        arm, _, place = x.partition(":")
        mode, _, mb = arm.partition("@")
        place = place or "free"
        if mode not in IMPORT_MODES or not mb or place not in IMPORT_PLACES:
            raise ValueError(f"--import-arms {x!r}: <mode>@<MB per step>[:<place>], mode one of {IMPORT_MODES}, "
                             f"place one of {IMPORT_PLACES}")
        v = float(mb)
        if v < 0:
            raise ValueError(f"--import-arms {x!r}: negative load")
        base = f"imp.{mode}.{mb}" + ("" if place == "free" else f".{place}")
        n = seen[base] = seen.get(base, 0) + 1
        out.append((base if n == 1 else f"{base}.r{n}", mode, v, place))
    return out


def proc_rss(path: str = "/proc/self/status") -> dict:
    """This process's VmRSS / VmHWM / RssAnon / RssFile / RssShmem in bytes (plan 100's served-grid warm-up)."""
    out = {}
    try:
        for ln in open(path):
            k, _, v = ln.partition(":")
            if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"):
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def parse_rung_switch(spec: str):
    """--rung-switch '24,16,12,16:8' -> ((24, 16, 12, 16), 8): the cycle of rungs and the steps at each; '' -> None."""
    if not (spec or "").strip():
        return None
    r, _, n = spec.partition(":")
    rungs = tuple(int(x) for x in r.split(",") if x.strip())
    hold = int(n) if n.strip() else 8
    if len(set(rungs)) < 2 or hold < 1 or any(b <= 0 for b in rungs):
        raise ValueError(f"--rung-switch {spec!r}: <rung>,<rung>[,...]:<steps per rung>, at least two rungs")
    return rungs, hold


def decode_share(node_cpus, frac: float) -> tuple:
    """A node's decode CPU share as the served launch gives it under FLASHNEXT_NUMA_SPLIT_ROLES
    (numa_place._split_node_cpus: SMT siblings split alike)."""
    from merlin.serving.qwen3_8_flash_next.service.numa_place import _split_node_cpus

    return _split_node_cpus(list(node_cpus), frac)[1]


def iso_cpus(share, k: int, n_ranks: int) -> tuple:
    """(main, others) of the k-th of n_ranks ranks on a node, in its decode share (two equal runs of SMT siblings, as
    _split_node_cpus cuts them): main = the first hyperthread of the share's k-th physical core; others = the share
    without the n_ranks main hyperthreads. Raises when the share has fewer physical cores than ranks."""
    cs = sorted(set(share))
    runs = []
    for c in cs:
        if runs and c == runs[-1][-1] + 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    first = runs[0] if len(runs) == 2 and len(runs[0]) == len(runs[1]) else cs
    if n_ranks > len(first) or not 0 <= k < n_ranks:
        raise ValueError(f"iso: {n_ranks} ranks on {len(first)} physical cores of share {cs}")
    mains = set(first[:n_ranks])
    others = tuple(c for c in cs if c not in mains)
    if not others:
        raise ValueError(f"iso: no hyperthread left for the other threads in share {cs}")
    return (first[k],), others


def thread_ids() -> list:
    return sorted(int(t) for t in os.listdir("/proc/self/task"))


def place_threads(main_tid: int, main_cpus, other_cpus) -> dict:
    """Every thread of this process on other_cpus, main_tid's on main_cpus -> {tid: its previous affinity} (a thread
    that exits meanwhile is skipped)."""
    prev = {}
    for tid in thread_ids():
        try:
            prev[tid] = os.sched_getaffinity(tid)
            os.sched_setaffinity(tid, set(main_cpus if tid == main_tid else other_cpus))
        except OSError:
            prev.pop(tid, None)
    return prev


def restore_threads(prev: dict, default) -> None:
    """The arm's threads back to their previous affinity; threads created during it to `default`."""
    for tid in thread_ids():
        try:
            os.sched_setaffinity(tid, prev.get(tid, default))
        except OSError:
            pass


def thread_cpu() -> dict:
    """{tid: (name, CPU seconds: utime + stime)} of this process's threads (/proc/self/task/<tid>/stat)."""
    tck = os.sysconf("SC_CLK_TCK")
    out = {}
    for tid in thread_ids():
        try:
            with open(f"/proc/self/task/{tid}/stat") as f:
                st = f.read()
        except OSError:
            continue
        name = st[st.index("(") + 1:st.rindex(")")]
        f_ = st[st.rindex(")") + 2:].split()
        out[tid] = (name, (int(f_[11]) + int(f_[12])) / tck)
    return out


def thread_cpu_delta(a: dict, b: dict, main_tid: int, wall_s: float) -> dict:
    """Per-thread CPU between two thread_cpu() snapshots over wall_s -> main thread's CPU fraction, the others' summed
    fraction and by thread name (top 8), and the thread counts."""
    d = {tid: (nm, c - a.get(tid, (nm, 0.0))[1]) for tid, (nm, c) in b.items()}
    by = {}
    for tid, (nm, c) in d.items():
        if tid != main_tid:
            by[nm] = by.get(nm, 0.0) + c
    w = max(wall_s, 1e-9)
    return dict(wall_s=round(wall_s, 3), main=round(d.get(main_tid, ("", 0.0))[1] / w, 3),
                others=round(sum(by.values()) / w, 3),
                by_name={k: round(v / w, 3) for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:8]},
                threads=len(b), new_threads=len(set(b) - set(a)))


class ImportArrivals:
    """One import-load arm's arrivals (the same on every rank): per step the rate X MB / one import's pool bytes is
    accumulated, and each whole unit is one import on the next chip in turn (stride IMPORT_STRIDE)."""

    def __init__(self, mb_per_step: float, bytes_per_import: int, groups: int, stride: int = IMPORT_STRIDE):
        self.rate = mb_per_step * 1e6 / bytes_per_import if bytes_per_import and mb_per_step else 0.0
        self.acc, self.chip, self.G, self.stride = 0.0, 0, groups, stride

    def step(self) -> list:
        self.acc += self.rate
        out = []
        while self.acc >= 1.0 - 1e-9:
            self.acc -= 1.0
            out.append(self.chip)
            self.chip = (self.chip + self.stride) % self.G
        return out


def import_pool_bytes(c0: int, c1: int, S: int, chunk: int, chunk_bytes: int, final_bytes: int, has_cs: bool) -> tuple:
    """(chunks, pool bytes) of one import under ImportStager (its begin's chunk count: the delta's, plus the retained
    prefix's comp-slot fills when the engine has them and c0 > 0) in `_issue`'s accounting."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

    n = import_chunks(c0, c1, S, chunk) + (import_chunks(0, c0, S, chunk) if has_cs and c0 > 0 else 0)
    return n, n * chunk_bytes + final_bytes


def round_scheduler(eng, groups: int, stager):
    """A PDDecodeScheduler holding only what its round methods read (_plan_round, _peek_next_round, _prefetch_round,
    _prefetch_next, _issue): the served round plan, parity, host slots and pool accounting over `stager`."""
    from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as PDS

    sc = PDS.PDDecodeScheduler.__new__(PDS.PDDecodeScheduler)
    sc.eng, sc.G, sc.stager, sc.step_no, sc._round = eng, groups, stager, 0, None
    sc.importing = [[] for _ in range(groups)]
    sc.counters = dict(async_rounds=0, async_chunks=0, async_finals=0, async_bytes=0)
    return sc


def import_loop(eng, sch, st, reqs, B, n_total: int, arrivals, begin, exchange, slots_per_request: int,
                young_gc=None, clock=time.perf_counter, rows: list | None = None, comp=None,
                digests: list | None = None, trace_r0: bool = False) -> list:
    """One import-load arm's steps (IMPORT_MODES' comment) on the lookahead halves, in pd_decode_lookahead's host
    order: per step si launched, serial (release the imports whose final round was booked at si - 2 or before:
    join_at = that step + 1), late (arrivals into per-chip FIFO queues, admission while the chip has a comp slot and
    state slots: begin(g) -> the importing entry; sch._plan_round / _prefetch_round), exch (exchange()), book
    (sch._issue / _prefetch_next: the stager's round on this rank's chip), prep (the next step's decode_prepare), bg
    (young_gc), the read-back, the next launch. sch: round_scheduler over the stager; st: its ImportStager (last_issue:
    this rank's round split). Appends one IMPORT_ROW list per step to `rows` (times in ms, t0 / t1 / t_r1 in s of
    `clock`; a step that raises leaves the steps before it) and returns it. B: the decode bucket, or a function of the
    step index (plan 100's rung-switch arm: step si is prepared and launched at B(si), as pd_decode_lookahead does).
    Plan 118: comp (LaReplay) composes each step (`compose` before its prepare: cancels and admits) and drops the
    rows that finished at the read-back of the step before (`finish`: dead rows of the prepared step at its launch);
    None: `reqs` every step. Rows add the launch's prepared-step miss and dead rows, and this rank's round's early
    staging (staged, the worker's fence wait and copy ms). digests: each step's ids digest (la_ids_digest of
    decode_complete's result), appended after the next launch (off the step's critical path). trace_r0: the engine's
    region trace on during each launch: r0 = ms from the launch call to its first region's launch (pre-R0 host
    work; None otherwise)."""
    Bof = B if callable(B) else (lambda si, _b=B: _b)
    G = sch.G
    own = eng.own
    queue = [[] for _ in range(G)]
    pend = {id(r) for rs in reqs for r in rs} if comp is None else None
    rows = [] if rows is None else rows

    def n_miss():
        return (getattr(eng, "lookahead_stats", None) or {}).get("prep_miss", 0)

    def launch(batches, prep_, b_):
        nl_, m0_ = eng.launches, n_miss()
        if trace_r0:
            eng.region_trace = []
        p0 = time.perf_counter()
        t0_ = clock()
        h_ = eng.decode_launch(batches, prep=prep_, B=b_)
        t1_ = clock()
        r0_ = None
        if trace_r0:
            tr, eng.region_trace = eng.region_trace, None
            r0_ = next((1e3 * (x_[4] - p0) for x_ in tr or () if x_[0] == "R" and x_[2] == 0), None)
        return h_, t0_, t1_, eng.launches - nl_, n_miss() - m0_, r0_

    live = comp.compose() if comp is not None else reqs
    dead = 0
    prep = eng.decode_prepare(live, B=Bof(0))
    h, t_0, t_1, n_dec, miss, r0 = launch(live, prep, Bof(0))
    for si in range(n_total):
        sch.step_no = si
        x = dict(t0=t_0, t1=t_1, n_dec=n_dec, miss=miss, dead=dead, r0=r0)
        ta, na = clock(), eng.launches
        rel = 0
        for g in range(G):
            keep = []
            for e in sch.importing[g]:
                if e.join_at is not None and e.join_at + 1 <= si:
                    eng.release(e.job.r)
                    rel += 1
                else:
                    keep.append(e)
            sch.importing[g] = keep
        tb, nb = clock(), eng.launches
        new = arrivals.step()
        for g in new:
            queue[g].append(si)
        adm = 0
        for g in range(G):
            al = eng.state.allocs[g]
            while queue[g] and al.free_comp_slots and len(al.free_slots) >= slots_per_request:
                queue[g].pop(0)
                sch.importing[g].append(begin(g))
                adm += 1
        rnd = sch._plan_round()
        sch._prefetch_round(rnd, step_no=si)
        tc, nc = clock(), eng.launches
        exchange()
        td = clock()
        sch._issue(rnd, step_no=si)
        sch._prefetch_next(step_no=si + 1)
        te, ne = clock(), eng.launches
        w_, f_ = rnd[own]
        li = (st.last_issue or {}) if (w_ or f_) else {}
        if si + 1 < n_total:
            if comp is None:
                prep = eng.decode_prepare(reqs, B=Bof(si + 1), pending=pend)
            else:
                prep = eng.decode_prepare(comp.compose(), B=Bof(si + 1), pending={id(r) for rs in live for r in rs})
        tf, nf = clock(), eng.launches
        if young_gc is not None:
            young_gc()
        tg = clock()
        outs = eng.decode_complete(h)
        th = clock()
        x.update(serial=1e3 * (tb - ta), n_serial=nb - na, released=rel, late=1e3 * (tc - tb), n_late=nc - nb,
                 arrivals=len(new), admitted=adm, deferred=sum(map(len, queue)), exch=1e3 * (td - tc),
                 book=1e3 * (te - td), n_put=ne - nc, pool=sch._round["pool_bytes"], own=sch._round["own_bytes"],
                 chips=sum(1 << g for g, (w, f) in enumerate(rnd) if w or f), copy=li.get("copy_ms", 0.0),
                 launch=li.get("launch_ms", 0.0), pack=li.get("pack_wait_ms", 0.0), prep=1e3 * (tf - te),
                 n_prep=nf - ne, bg=1e3 * (tg - tf), wait=1e3 * (th - tg), t_r1=th,
                 importing=sum(map(len, sch.importing)), staged=int(bool(li.get("staged"))),
                 wfence=li.get("wfence_ms", 0.0), wcopy=li.get("wcopy_ms", 0.0))
        rows.append([x[k] for k in IMPORT_ROW])
        if si + 1 < n_total:
            if comp is not None:
                live, dead = comp.finish({id(r) for rs in live for r in rs})
            h, t_0, t_1, n_dec, miss, r0 = launch(live, prep, Bof(si + 1))
        if digests is not None:
            digests.append(la_ids_digest(outs))
    return rows


# ------------------------------------------------------------------------------------------- plan 118: --la-ab
# The decode launch-path cuts, switched together per flag arm (all on / all off): the prepare patcher
# (decode_lookahead.set_prep_patch) and the decode ranks' msgspec record parse (pd_rank.pd_record_parser: the
# profile's record_msgspec); item 2, FLASHNEXT_PD_STAGE_EARLY (the pack worker staging the predicted round a step
# early), was dropped. Per --la-b batch and --la-ab flag one fork set of the deepest chain bucket runs LA_ARMS in
# order in import_loop (the served lookahead order): (name, import MB per step over the pool, replay composition,
# timed steps); LA_WARM untimed steps first.
LA_ARMS = (("plain", 0, False, 32), ("replay", 0, True, 64), ("replay90", 90, True, 64), ("imp180", 180, False, 48))
LA_WARM = 3
# per batch: forks per chip, composed at the start, composed at most (comp slots: 25 per chip, the session holds one,
# the imports need some). A fork set's steps stay under the bucket's headroom (DEPTHS: 1,024 tokens, L per step)
LA_GEOM = {16: (18, 15, 16), 24: (21, 19, 21)}
LA_RATES = dict(finish=0.355, admit=0.358, cancel=0.020)  # j685's loaded window: events per step over the pool
LA_PARSE_EVERY = 5  # j685: 0.203 decode payloads per step (~650 KB): every rank parses one in every 5th exchange
LA_PARSE_REPS = 8  # the per-flag parse microbench: repeats per payload
# plan 118's frozen stage-1 predictions (B16 x 262k, the replay + 90 MB arm, flag 1 vs flag 0) and its kill lines
LA_PRED = dict(prep_ms=(0.3, 0.6), prep_ms_flag0=(1.6, 1.9), rebuild_share_flag0=(0.26, 0.30),
               own_patch_share=(0.04, 0.06), mask_only_share=(0.20, 0.26), launch_ms_delta=(-0.9, -0.5),
               miss_launch_ms_delta=(-1.1, -0.8), copy_ms_flag0=6.9, copy_ms_staged=1.0, staged_share=0.70,
               worker_gbs_within=0.20, busy_within_ms=0.4, parse_650_ms=(6.0, 8.0), parse_650_ms_flag0=15.0,
               wall_plain_within_ms=0.5, wall_replay90_delta=(-3.0, -1.0), leader_host_delta=(-6.9, -4.2))
LA_KILL = dict(wall_cut_ms=0.5, leader_cut_ms=3.0, overlap_rise_ms=0.5, gbs_drop=0.20)
LA_HOST = ("serial", "late", "exch", "book", "prep", "bg")  # + launch: the main thread's host ms per step


class LaReplay:
    """Plan 118's replay composition over one fork set, the same on every rank and in every flag arm (a seeded RNG
    over the composition only): per chip the forks in order, `n_run` composed at the start. While `active` (the
    replay arms), at each schedule (`compose`, before the next step's prepare) a composed request is cancelled with
    p_can (it leaves the composition: no dead row) and each chip admits its first parked fork with p_adm while it
    holds fewer than `cap`; at each read-back (`finish`) a request that ran in the step finishes with p_fin (a dead
    row of the prepared step: its launch drops it). p_fin / p_can: LA_RATES over the requests composed at the start;
    p_adm: per chip. Finished and cancelled forks are parked and may rejoin (their own sequence continues).
    Inactive: the composition stays as it is."""

    def __init__(self, forks, n_run: int, cap: int, seed: int, rates=None):
        r = dict(LA_RATES, **(rates or {}))
        self.G = len(forks)
        self.composed = [list(f[:n_run]) for f in forks]
        self.parked = [list(f[n_run:]) for f in forks]
        self.cap = cap
        pool = max(1, sum(map(len, self.composed)))
        self.p_fin, self.p_can, self.p_adm = r["finish"] / pool, r["cancel"] / pool, r["admit"] / self.G
        self.rng = random.Random(seed)
        self.active = False
        self.counts = dict(finished=0, admitted=0, cancelled=0, dead_steps=0, steps=0)

    def compose(self) -> list:
        """The next step's composition (its prepare's batches)."""
        if self.active:
            for g in range(self.G):
                keep = []
                for r in self.composed[g]:
                    if self.rng.random() < self.p_can:
                        self.parked[g].append(r)
                        self.counts["cancelled"] += 1
                    else:
                        keep.append(r)
                if self.parked[g] and len(keep) < self.cap and self.rng.random() < self.p_adm:
                    keep.append(self.parked[g].pop(0))
                    self.counts["admitted"] += 1
                self.composed[g] = keep
        return [list(b) for b in self.composed]

    def finish(self, ran) -> tuple:
        """ran: ids of the requests of the step just read back -> (the next launch's live rows, its dead rows)."""
        dead = 0
        if self.active:
            for g in range(self.G):
                live = []
                for r in self.composed[g]:
                    if id(r) in ran and self.rng.random() < self.p_fin:
                        self.parked[g].append(r)
                        dead += 1
                    else:
                        live.append(r)
                self.composed[g] = live
            self.counts["finished"] += dead
            self.counts["dead_steps"] += dead > 0
            self.counts["steps"] += 1
        return [list(b) for b in self.composed], dead


def la_ids_digest(outs) -> str:
    """SHA-256 (16 hex) of a decode step's emitted ids (per group, per request)."""
    return hashlib.sha256(json.dumps(outs, default=int).encode()).hexdigest()[:16]


def decode_payloads(seed: int = 118, sizes_kb=(300, 355, 480, 650)) -> list:
    """j685-shaped decode-pool exchange payloads (plan 118's parse checks): per payload mostly chat `new` records
    carrying the prompt (the decode trie keeps it), two imports, a cancel, a hint and a host cap, joined as the leader
    joins them (protocol.join_records)."""
    from merlin.serving.qwen3_8_flash_next.service.protocol import ChatRequest, cancel_record, chat_record, join_records

    rng = random.Random(seed)
    out = []
    rid = 1000
    for kb in sizes_kb:
        raws = []
        budget = kb * 1000
        while budget > 2000:
            rid += 1
            n = min(max(64, budget // 7), rng.randrange(8_000, 60_000))  # ~6.9 bytes per prompt id in JSON
            req = ChatRequest([], None, {}, None, rng.random() < 0.5, rng.choice([0.0, 0.6, 0.95, 1.0]),
                              rng.choice([0, 1, 20]), rng.choice([1.0, 0.95]), rng.choice([None, 0, 7, 2 ** 40]),
                              True, False)
            r = chat_record(rid, f"chatcmpl-{rid:032x}", [rng.randrange(0, 151_000) for _ in range(n)],
                            rng.randrange(1, 2048), req, rng.choice([None, f"conv-{rid}", "café \" \\"]))
            raws.append(r)
            budget -= len(r)
        for k in range(2):
            c0 = rng.randrange(0, 40_000) // 32 * 32
            raws.append(json.dumps(dict(op="import", rid=rid - k, c0=c0, c1=c0 + rng.randrange(1, 9000),
                                        offset=rng.randrange(0, 1 << 34), nbytes=rng.randrange(1 << 20, 1 << 28),
                                        y1=rng.randrange(0, 151_000), drafts=[rng.randrange(0, 151_000)] * 3,
                                        ngram_ctx=[1, 2], emit_y1=bool(k)), separators=(",", ":")).encode())
        raws.append(cancel_record(rid - 2))
        raws.append(json.dumps(dict(op="hint", rid=rid - 3, chip=rng.randrange(8), c_d=4096),
                               separators=(",", ":")).encode())
        raws.append(json.dumps(dict(op="host_cap", rid=0, free=[1.5, 0.0, -0.0, 3e9]), separators=(",", ":")).encode())
        out.append(join_records(raws))
    return out


def la_parse_bench(payloads, flag: int, reps: int = LA_PARSE_REPS, clock=time.perf_counter) -> dict:
    """The decode rank's record parser with record_msgspec = flag on `payloads`: per payload KB the median ms over
    reps, and whether it returned parse_pd_records' records (equal values)."""
    from merlin.serving.qwen3_8_flash_next.service import pd_rank as PDR

    parse = PDR.pd_record_parser("decode", bool(flag))
    out = dict(flag=int(flag), msgspec=parse is not PDR.parse_pd_records, payloads=[])
    for p in payloads:
        ts = []
        for _ in range(reps):
            t0 = clock()
            got = parse(p)
            ts.append(1e3 * (clock() - t0))
        out["payloads"].append(dict(kb=round(len(p) / 1e3, 1), ms=_r3(statistics.median(ts)),
                                    equal=got == PDR.parse_pd_records(p)))
    return out


def _la_mean(v):
    v = [x for x in v if x is not None]
    return _r3(sum(v) / len(v)) if v else None


def la_arm_stats(per: dict, warm: int) -> dict:
    """One (fork set, arm) over the ranks (per: rank -> its arm entry: rows, digests, lookahead, ...) -> rank 0's
    period, host split, launch on miss steps; the importing ranks' rounds (main-thread copy, early-staged share, the
    worker's copy and fence, GB/s); every rank's launch; device busy per step from the profiles."""
    rows = {r: [dict(zip(IMPORT_ROW, x)) for x in v["rows"]] for r, v in per.items() if v.get("rows")}
    if not rows:
        return dict(error="no rows")
    n = min(len(x) for x in rows.values())
    r0 = min(rows)
    lead = rows[r0]
    T = range(warm, n)
    e = dict(steps=len(T), ranks=len(rows))
    e["period_ms"] = _stats([1e3 * (lead[i + 1]["t1"] - lead[i]["t1"]) for i in range(warm, n - 1)])
    host = {k: _la_mean([lead[i][k] for i in T]) for k in LA_HOST}
    host["launch"] = _la_mean([1e3 * (lead[i]["t1"] - lead[i]["t0"]) for i in T])
    host["wait"] = _la_mean([lead[i]["wait"] for i in T])
    host["host"] = _r3(sum(host[k] or 0.0 for k in LA_HOST + ("launch",)))
    e["leader"] = host
    miss = [i for i in T if lead[i]["miss"]]
    hit = [i for i in T if not lead[i]["miss"]]
    e["leader"].update(miss_steps=len(miss), miss_share=_r3(len(miss) / max(len(T), 1)),
                       launch_miss=_la_mean([1e3 * (lead[i]["t1"] - lead[i]["t0"]) for i in miss]),
                       launch_hit=_la_mean([1e3 * (lead[i]["t1"] - lead[i]["t0"]) for i in hit]),
                       r0=_la_mean([lead[i]["r0"] for i in T]), r0_miss=_la_mean([lead[i]["r0"] for i in miss]),
                       r0_hit=_la_mean([lead[i]["r0"] for i in hit]), dead_rows=sum(lead[i]["dead"] for i in T))
    e["launch_all"] = _la_mean([1e3 * (x[i]["t1"] - x[i]["t0"]) for x in rows.values() for i in T])
    e["wait_all"] = _la_mean([x[i]["wait"] for x in rows.values() for i in T])
    e["host_all"] = _la_mean([sum(x[i][k] for k in LA_HOST) + 1e3 * (x[i]["t1"] - x[i]["t0"])
                              for x in rows.values() for i in T])
    rnd = [(r, i) for r, x in rows.items() for i in T if x[i]["own"]]
    if rnd:
        st_ = [(r, i) for r, i in rnd if rows[r][i]["staged"]]
        cp = [(r, i) for r, i in rnd if not rows[r][i]["staged"]]

        def gbs(pairs, k):
            b = sum(rows[r][i]["own"] for r, i in pairs)
            ms = sum(rows[r][i][k] for r, i in pairs)
            return _r3(b / ms / 1e6) if ms > 0 else None

        e["rounds"] = dict(n=len(rnd), staged=len(st_), staged_share=_r3(len(st_) / len(rnd)),
                           copy_ms=_la_mean([rows[r][i]["copy"] for r, i in rnd]),
                           copy_ms_staged=_la_mean([rows[r][i]["copy"] for r, i in st_]),
                           copy_ms_main=_la_mean([rows[r][i]["copy"] for r, i in cp]),
                           book_ms=_la_mean([rows[r][i]["book"] for r, i in rnd]),
                           own_mb=_la_mean([rows[r][i]["own"] / 1e6 for r, i in rnd]),
                           wcopy_ms=_la_mean([rows[r][i]["wcopy"] for r, i in st_]),
                           wfence_ms=_la_mean([rows[r][i]["wfence"] for r, i in st_]),
                           main_gbs=gbs(cp, "copy"), worker_gbs=gbs(st_, "wcopy"))
        # what the worker's copy of round i overlaps on its rank (flag 1; flag 0 the same steps): the read-back
        # wait of step i - 1 (the copy starts at its book) and the launch of step i (row i's t0 / t1)
        e["rounds"].update(launch_imp=_la_mean([1e3 * (rows[r][i]["t1"] - rows[r][i]["t0"]) for r, i in rnd]),
                           wait_imp=_la_mean([rows[r][i - 1]["wait"] for r, i in rnd if i > 0]))
    dev = {}
    for r, v in per.items():
        if v.get("executions") is not None and r in rows:
            d = import_device(rows[r], v["executions"])
            if "error" not in d:
                dev[r] = d
            else:
                e.setdefault("device_errors", {})[r] = d["error"]
    if dev:
        busy = [statistics.median(d["steps"][i]["dec_busy"] for d in dev.values()) for i in T]
        e["device"] = dict(ranks=len(dev), dec_busy_ms=_stats(busy))
    a0 = per[r0]
    e.update(digests=a0.get("digests"), lookahead=a0.get("lookahead"), replay=a0.get("replay"),
             issue_stats=a0.get("issue_stats"), errors={r: v["error"] for r, v in per.items() if v.get("error")})
    return e


def _la_get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _la_in(x, band) -> bool | None:
    if x is None:
        return None
    lo, hi = band
    return (lo is None or x >= lo - 1e-9) and (hi is None or x <= hi + 1e-9)


def la_summary(have: list, a) -> dict:
    """Plan 118's --la-ab arms over every rank -> self-tests and suites; per fork set and arm la_arm_stats; per
    batch and arm the flag means (flag 1 - flag 0), the ids digests across every flag arm; the frozen predictions
    (B16 replay90) and the kill lines."""
    labs = {d["rank"]: d["la_ab"] for d in have if isinstance(d.get("la_ab"), dict)}
    if not labs:
        return dict(error="no rank ran the --la-ab arms")
    r0 = labs[min(labs)]
    out = dict(flags=r0.get("flags"), batches=r0.get("batches"), chain=r0.get("chain"), bucket=r0.get("bucket"),
               errors={r: v.get("error") for r, v in labs.items() if v.get("error")})
    out["selftest"] = dict(passed=all(all(x.get("passed") for x in (v.get("selftest") or {}).values())
                                      for v in labs.values()),
                           rank0=r0.get("selftest"))
    # the host-ids suites: per case its step digests across the flags (rank 0), and per flag whether every rank's
    # lookahead ids equal the host step's; a flag-1 regression is a case equal at flag 0 and not at flag 1
    sd, host_eq = {}, {}
    for f_ in (r0.get("suites") or {}).values():
        for k, x in (f_.get("cases") or {}).items():
            sd.setdefault(k, []).append(json.dumps(x.get("digests")))
    for v in labs.values():
        for f_ in (v.get("suites") or {}).values():
            for k, x in (f_.get("cases") or {}).items():
                host_eq.setdefault(k, {}).setdefault(f_.get("flag"), []).append(bool(x.get("equal")))
    out["suite_digests_equal"] = {k: len(v) > 1 and len(set(v)) == 1 for k, v in sd.items()}
    out["suites_host_equal"] = {k: {fl: all(x) for fl, x in d.items()} for k, d in host_eq.items()}
    worse = [k for k, d in out["suites_host_equal"].items() if d.get(0) and d.get(1) is False]
    out["suites_equal"] = bool(sd) and all(out["suite_digests_equal"].values()) and not worse
    out["suites"] = {i: dict(flag=f_.get("flag"), cases={k: {kk: vv for kk, vv in x.items() if kk != "digests"}
                                                        for k, x in (f_.get("cases") or {}).items()})
                     for i, f_ in (r0.get("suites") or {}).items()}
    out["parse"] = r0.get("parse")
    seqs = {}
    for k in r0.get("seqs") or {}:
        per_arm = {}
        for name, *_ in LA_ARMS:
            per = {r: v["seqs"][k]["arms"][name] for r, v in labs.items()
                   if name in ((v.get("seqs") or {}).get(k) or {}).get("arms", {})}
            if per:
                per_arm[name] = la_arm_stats(per, r0.get("warm", LA_WARM))
        s0 = r0["seqs"][k]
        seqs[k] = dict(flag=s0.get("flag"), b=s0.get("b"), check=s0.get("check"), error=s0.get("error"),
                       arms=per_arm)
    out["seqs"] = {k: {kk: vv for kk, vv in v.items() if kk != "arms"} | {
        "arms": {n: {kk: vv for kk, vv in x.items() if kk != "digests"} for n, x in v["arms"].items()}}
        for k, v in seqs.items()}
    # per batch and arm: flag 0 vs flag 1 (the mean over the flag's fork sets), digests over every set
    metrics = (("period_ms", "period_ms.mean"), ("leader_host", "leader.host"), ("leader_prep", "leader.prep"),
               ("leader_launch", "leader.launch"), ("leader_launch_miss", "leader.launch_miss"),
               ("leader_r0", "leader.r0"), ("leader_r0_miss", "leader.r0_miss"),
               ("leader_book", "leader.book"), ("leader_exch", "leader.exch"), ("leader_wait", "leader.wait"),
               ("miss_share", "leader.miss_share"), ("launch_all", "launch_all"), ("host_all", "host_all"),
               ("wait_all", "wait_all"), ("copy_ms", "rounds.copy_ms"), ("copy_ms_staged", "rounds.copy_ms_staged"),
               ("staged_share", "rounds.staged_share"), ("main_gbs", "rounds.main_gbs"),
               ("worker_gbs", "rounds.worker_gbs"), ("wcopy_ms", "rounds.wcopy_ms"),
               ("wfence_ms", "rounds.wfence_ms"), ("launch_imp", "rounds.launch_imp"),
               ("wait_imp", "rounds.wait_imp"), ("dec_busy", "device.dec_busy_ms.mean"))
    comp = {}
    bad_digests = []
    for b in out["batches"] or ():
        for name, *_ in LA_ARMS:
            sets = [(k, v) for k, v in seqs.items() if v["b"] == b and not v.get("check") and name in v["arms"]]
            if not sets:
                continue
            c = comp.setdefault(f"b{b}.{name}", dict(sets=[k for k, _ in sets]))
            for m, path in metrics:
                f = {fl: _la_mean([_la_get(v["arms"][name], path) for _, v in sets if v["flag"] == fl])
                     for fl in (0, 1)}
                c[m] = dict(f0=f[0], f1=f[1], delta=_r3(f[1] - f[0]) if None not in (f[0], f[1]) else None)
            dg = {k: v["arms"][name].get("digests") for k, v in sets}
            ref = next(iter(dg.values()))
            c["digests_equal"] = all(x == ref and x for x in dg.values())
            c["digests_same_flag_equal"] = all(
                len({json.dumps(dg[k]) for k, v in sets if v["flag"] == fl}) <= 1 for fl in (0, 1))
            # the first set starts from the device memory the arms found, the others from the set before (the
            # allocator restored: the same blocks): equal from the second set on is exact under a memory effect
            later = [dg[k] for k, _ in sets[1:]]
            c["digests_equal_from_second"] = bool(later) and all(x == later[0] and x for x in later)
            c["digests_first_diff"] = {k: next((i for i, (u, w) in enumerate(zip(ref or (), x or ())) if u != w),
                                               None if len(ref or ()) == len(x or ()) else "len")
                                       for k, x in dg.items()}
            c["steps"] = {k: len(x or ()) for k, x in dg.items()}
            fl_later = {v["flag"] for _, v in sets[1:]}
            c["exact"] = c["digests_equal"] or (c["digests_equal_from_second"] and fl_later == {0, 1})
            c["memory_effect"] = not c["digests_equal"] and c["exact"]
            if not c["exact"]:
                bad_digests.append(f"b{b}.{name}")
            la = [v["arms"][name].get("lookahead") or {} for _, v in sets if v["flag"] == 1]
            launches = sum(x.get("launches", 0) for x in la)
            c["classes_f1"] = {k: _r3(sum(x.get(f"pp_{k}", 0) for x in la) / max(launches, 1))
                               for k in ("mask_only", "own_patch", "b_shift", "rebuild")}
            c["classes_f1"]["launches"] = launches
    out["by_arm"] = comp
    chk = [v for v in seqs.values() if v.get("check")]
    out["check_pass"] = [dict(b=v["b"], error=v.get("error"),
                              checks={n: (x.get("lookahead") or {}).get("pp_checks") for n, x in v["arms"].items()},
                              fails={n: (x.get("lookahead") or {}).get("pp_check_fail") for n, x in v["arms"].items()},
                              errors={n: x.get("errors") for n, x in v["arms"].items() if x.get("errors")})
                         for v in chk]
    # the frozen predictions (B16, replay90) and the kill lines
    x = comp.get("b16.replay90") or {}
    pl = comp.get("b16.plain") or {}
    p650 = {}
    for fl in (0, 1):
        ms = [p["ms"] for v in (out["parse"] or {}).values() if v.get("flag") == fl for p in v.get("payloads", ())
              if p["kb"] >= 600]
        p650[fl] = _la_mean(ms)
    P = LA_PRED

    def g(m, k="delta"):
        return (x.get(m) or {}).get(k)

    checks = dict(
        prep_ms=dict(f0=g("leader_prep", "f0"), f1=g("leader_prep", "f1"), pred=P["prep_ms"],
                     pred_f0=P["prep_ms_flag0"], ok=_la_in(g("leader_prep", "f1"), P["prep_ms"])),
        rebuild_share_f0=dict(got=g("miss_share", "f0"), pred=P["rebuild_share_flag0"],
                              ok=_la_in(g("miss_share", "f0"), P["rebuild_share_flag0"])),
        classes_f1=dict(got=x.get("classes_f1"), own_patch=P["own_patch_share"], mask_only=P["mask_only_share"],
                        rebuild_zero=(x.get("classes_f1") or {}).get("rebuild") == 0),
        launch_ms=dict(delta=g("leader_launch"), pred=P["launch_ms_delta"], ok=_la_in(g("leader_launch"),
                                                                                     P["launch_ms_delta"])),
        miss_pre_r0_ms=dict(delta=g("leader_r0_miss"), launch_delta=g("leader_launch_miss"),
                            pred=P["miss_launch_ms_delta"], ok=_la_in(g("leader_r0_miss"), P["miss_launch_ms_delta"])),
        copy_ms=dict(f0=g("copy_ms", "f0"), f1_staged=g("copy_ms_staged", "f1"), pred_f0=P["copy_ms_flag0"],
                     pred_staged_max=P["copy_ms_staged"],
                     ok=None if g("copy_ms_staged", "f1") is None else
                     g("copy_ms_staged", "f1") <= P["copy_ms_staged"]),
        staged_share=dict(f1=g("staged_share", "f1"), pred_min=P["staged_share"],
                          ok=None if g("staged_share", "f1") is None else g("staged_share", "f1") >= P["staged_share"]),
        worker_gbs=dict(f0_main=g("main_gbs", "f0"), f1_worker=g("worker_gbs", "f1"), within=P["worker_gbs_within"],
                        ok=None if None in (g("main_gbs", "f0"), g("worker_gbs", "f1")) else
                        g("worker_gbs", "f1") >= (1 - P["worker_gbs_within"]) * g("main_gbs", "f0")),
        dec_busy=dict(delta=g("dec_busy"), within=P["busy_within_ms"],
                      ok=None if g("dec_busy") is None else abs(g("dec_busy")) <= P["busy_within_ms"]),
        parse_650=dict(f0=p650[0], f1=p650[1], pred=P["parse_650_ms"], pred_f0=P["parse_650_ms_flag0"],
                       ok=_la_in(p650[1], P["parse_650_ms"])),
        wall_plain=dict(delta=(pl.get("period_ms") or {}).get("delta"), within=P["wall_plain_within_ms"],
                        ok=None if (pl.get("period_ms") or {}).get("delta") is None else
                        abs(pl["period_ms"]["delta"]) <= P["wall_plain_within_ms"]),
        wall_replay90=dict(delta=g("period_ms"), pred=P["wall_replay90_delta"],
                           ok=_la_in(g("period_ms"), P["wall_replay90_delta"])),
        leader_host=dict(delta=g("leader_host"), pred=P["leader_host_delta"],
                         ok=_la_in(g("leader_host"), P["leader_host_delta"])))
    out["predictions"] = checks
    K = LA_KILL
    kills = []
    if bad_digests:
        kills.append(f"ids digests differ across flag arms: {bad_digests}")
    if not out["suites_equal"]:
        kills.append("a host-ids suite differs across the flags")
    if not out["selftest"]["passed"]:
        kills.append("a plan 118 start-up self-test failed")
    if any(c.get("error") or any(c.get("fails", {}).values()) for c in out["check_pass"]):
        kills.append("PREP_PATCH_CHECK=1 pass failed")
    wc, hc = g("period_ms"), g("leader_host")
    close12 = wc is not None and hc is not None and -wc < K["wall_cut_ms"] and -hc < K["leader_cut_ms"]
    rise = [m for m in ("launch_imp", "wait_imp") if g(m) is not None and g(m) >= K["overlap_rise_ms"]]
    gbs_fall = (None not in (g("main_gbs", "f0"), g("worker_gbs", "f1"))
                and g("worker_gbs", "f1") < (1 - K["gbs_drop"]) * g("main_gbs", "f0"))
    out["kill"] = dict(stop=kills, close_items_1_2=close12, drop_item_2=bool(rise) or gbs_fall,
                       overlap_rise=rise, gbs_fall=gbs_fall, wall_cut_ms=None if wc is None else _r3(-wc),
                       leader_host_cut_ms=None if hc is None else _r3(-hc))
    out["verdict"] = ("KILL: " + "; ".join(kills) if kills else
                      "close items 1-2 (wall cut < 0.5 ms and leader host cut < 3 ms); item 3 stands if clean"
                      if close12 else "drop item 2 (the worker copy does not overlap)" if out["kill"]["drop_item_2"]
                      else "keep")
    return out


LA_BRIEF = ("period_ms", "leader_host", "leader_prep", "leader_launch", "leader_r0_miss", "leader_exch", "copy_ms",
            "copy_ms_staged", "staged_share", "main_gbs", "worker_gbs", "launch_imp", "wait_imp", "dec_busy")


def la_brief(ls: dict | None) -> dict | None:
    """The SUMMARY line's view of la_summary: the verdict, kill lines, self-tests, suites, the predictions' checks
    and per batch and arm the flag 1 - flag 0 deltas."""
    if not ls:
        return None
    if ls.get("error"):
        return dict(error=ls["error"])
    return dict(verdict=ls.get("verdict"), kill=ls.get("kill"), selftest=(ls.get("selftest") or {}).get("passed"),
                suites_equal=ls.get("suites_equal"), suite_digests_equal=ls.get("suite_digests_equal"),
                suites_host_equal=ls.get("suites_host_equal"),
                check_pass=ls.get("check_pass"),
                predictions={k: v.get("ok") for k, v in (ls.get("predictions") or {}).items()},
                parse_650=(ls.get("predictions") or {}).get("parse_650"),
                by_arm={k: dict(exact=v.get("exact"), digests_equal=v.get("digests_equal"),
                                **{m: (v.get(m) or {}).get("delta") for m in LA_BRIEF})
                        for k, v in (ls.get("by_arm") or {}).items()},
                errors=dict(list((ls.get("errors") or {}).items())[:2]))


# ------------------------------------------------------------------------------------------- plan 141: --ple-ab
# The decode step boundary per arm: name -> (sys.setswitchinterval in us, None: the interpreter's 5 ms;
# ple_native.set_native: True, inline after Region 0's launch; ple_native.set_own_first),
# switched between fork sets on every rank alike. Per --ple-b batch
# and --ple-ab arm one fresh fork set of the deepest chain bucket from the same allocator state (LA_GEOM's n_run forks
# per chip, composed throughout: plan 118's plain arm), PLE_WARM untimed steps then --ple-steps through ple_loop (the
# served lookahead order) under the NRT system profile. FLASHNEXT_DECODE_PREP_PATCH stays off.
PLE_ARMS = {"off": (None, False, False), "si1000": (1000.0, False, False), "si500": (500.0, False, False),
            "native": (None, True, False), "native_own": (None, True, True)}
PLE_WARM = 3
# a step's row: t0 / t1 / t_r1 perf_counter s (the launch call, decode_complete's return); r0s .. rest1 ms from t0:
# the launch calls of regions 0, 1, 2 and the last (start / end; engine region_trace), the PLE worker's submit, job
# start / end, the main thread's result() wait (start / end), the ple_emb H2D's end, the native embed (start / end) and
# the deferred commits of the step before (own-first: inside this launch, after its regions); exch .. commit ms of the
# step's read-back iteration (the exchange, the next prepare and its launches, the young gc, decode_complete, inside
# it the chain.out read and the commit)
PLE_ROW = ("t0", "t1", "n_dec", "r0s", "r0e", "r1s", "r1e", "r2s", "rls", "rle", "sub", "job0", "job1", "wait0",
           "wait1", "h2d1", "nat0", "nat1", "rest0", "rest1", "exch", "prep", "n_prep", "bg", "wait", "rb", "commit",
           "t_r1")
_PLE_TM = (("sub", "ple_submit"), ("job0", "ple_job0"), ("job1", "ple_job1"), ("wait0", "ple_wait0"),
           ("wait1", "ple_wait1"), ("h2d1", "ple_h2d1"), ("nat0", "ple_native0"), ("nat1", "ple_native1"),
           ("rest0", "rest0"), ("rest1", "rest1"))
# plan 141's frozen predictions (stages 1 + 2: native_own against off in the same job; j703's plain arm the base) and
# its kill lines (stage 1: off's median result() wait before R1, native's B16 period cut, any digest; stage 2: the
# last rank's R0 start, native_own against native)
PLE_BASE = {16: dict(loss=4.40, period=64.7, r1_dur_med=1.87), 24: dict(loss=4.77, period=82.4)}
PLE_PRED = {16: dict(loss=(1.9, 2.9), period=(62.2, 63.4), r1_dur_med=(None, 1.5)),
            24: dict(loss=(2.1, 3.2), period=(79.8, 81.0))}
PLE_KILL = dict(wait_ms=0.3, period_cut_ms=0.8, r0_fall_ms=0.2, si_share=0.5)


def ple_loop(eng, reqs, B: int, n_total: int, exchange, young_gc=None, rows: list | None = None,
             digests: list | None = None, clock=time.perf_counter) -> dict:
    """One plan 141 arm's steps on `reqs` (per group, composed throughout) in pd_decode_lookahead's host order: per
    step the exchange, the next step's prepare (pending: this step's rows), the young gc, the read-back
    (decode_complete), the next launch; the engine's bench timers (Engine.dec_tm) and region trace on around each
    launch and read-back. Appends one PLE_ROW list per step to `rows`; digests: each step's ids digest, after the next
    launch (own-first fills the other groups' ids there). Returns dict(rows, pre: the launches of the first prepare)."""
    rows = [] if rows is None else rows
    pend = {id(r) for rs in reqs for r in rs}

    def launch(prep_):
        tm = eng.dec_tm = {}
        eng.region_trace = []
        nl = eng.launches
        t0 = clock()
        h_ = eng.decode_launch(reqs, prep=prep_, B=B)
        t1 = clock()
        tr, eng.region_trace = eng.region_trace, None
        reg = {x[2]: (x[4], x[5]) for x in tr or () if x[0] == "R"}
        last = max(reg) if reg else None

        def ms(t):
            return None if t is None else round(1e3 * (t - t0), 4)

        x = dict(t0=t0, t1=t1, n_dec=eng.launches - nl)
        for k, (s_, e_) in ((0, ("r0s", "r0e")), (1, ("r1s", "r1e")), (2, ("r2s", None)), (last, ("rls", "rle"))):
            if k in reg:
                x[s_] = ms(reg[k][0])
                if e_:
                    x[e_] = ms(reg[k][1])
        for f, k in _PLE_TM:
            x[f] = ms(tm.get(k))
        return h_, x

    try:
        nl0 = eng.launches
        prep = eng.decode_prepare(reqs, B=B)
        pre = eng.launches - nl0
        h, x = launch(prep)
        for si in range(n_total):
            ta = clock()
            exchange()
            tb, nb = clock(), eng.launches
            if si + 1 < n_total:
                prep = eng.decode_prepare(reqs, B=B, pending=pend)
            tc, nc = clock(), eng.launches
            if young_gc is not None:
                young_gc()
            td = clock()
            tm = eng.dec_tm = {}
            outs = eng.decode_complete(h)
            te = clock()
            rb0, rb1, c1 = tm.get("rb0"), tm.get("rb1"), tm.get("commit1")
            x.update(exch=1e3 * (tb - ta), prep=1e3 * (tc - tb), n_prep=nc - nb, bg=1e3 * (td - tc),
                     wait=1e3 * (te - td), rb=None if rb0 is None else 1e3 * (rb1 - rb0),
                     commit=None if c1 is None else 1e3 * (c1 - rb1), t_r1=te)
            rows.append([round(v, 4) if isinstance(v, float) and k not in ("t0", "t1", "t_r1") else v
                         for k, v in ((k, x.get(k)) for k in PLE_ROW)])
            if si + 1 < n_total:
                h, x = launch(prep)
            else:
                eng.commit_rest()
            if digests is not None:
                digests.append(la_ids_digest(outs))
    finally:
        eng.dec_tm = None
        eng.region_trace = None
    return dict(rows=rows, pre=pre)


def ple_device(rows: list, ex: list, pre: int = 0) -> dict:
    """One rank's profiled plan 141 arm (rows: dicts of PLE_ROW; ex: its executions in launch order, (start, end, busy)
    ms) -> per step the decode regions' (start, end, busy) after a count check (the first prepare's launches, then per
    step n_dec regions and the next prepare's n_prep launches)."""
    seq = [None] * pre
    for i, r in enumerate(rows):
        seq += [i] * r["n_dec"] + [None] * r["n_prep"]
    if len(seq) != len(ex):
        return dict(error=f"count check: {len(ex)} executions, {len(seq)} launches")
    steps = [[] for _ in rows]
    for i, x in zip(seq, ex):
        if i is not None:
            steps[i].append((x[0], x[1], x[2]))
    return dict(steps=steps)


def ple_boundary(dev: dict, warm: int) -> dict:
    """The world's step boundary per step N > max(warm, 1) - 1 (dev: rank -> ple_device's steps; each rank aligned at its
    own R11(N-1) end, the world gather: every rank's clock differs) -> per step the median rank's and the last rank's
    R0(N) / R1(N) starts, the fastest rank's R0 / R1 (end - start: pure, no waiting), the loss (the last rank's R1
    start - the fastest R0), the median rank's R1 duration, each rank's device period (R11 end to R11 end) and busy."""
    n = min(len(v) for v in dev.values())
    out = dict(r0_med=[], r0_last=[], r1_med=[], r1_last=[], r0_pure=[], r1_pure=[], loss=[], r0r1_last=[],
               r1_dur_med=[], period=[], busy=[], idle=[])
    for i in range(max(warm, 1), n):
        a0, a1, d0, d1, per, busy = [], [], [], [], [], []
        for st in dev.values():
            p, c = st[i - 1], st[i]
            if not p or len(c) < 2:
                continue
            ref = p[-1][1]
            a0.append(c[0][0] - ref)
            a1.append(c[1][0] - ref)
            d0.append(c[0][1] - c[0][0])
            d1.append(c[1][1] - c[1][0])
            per.append(c[-1][1] - ref)
            busy.append(sum(x[2] for x in c))
        if not a1:
            continue
        out["r0_med"].append(statistics.median(a0))
        out["r0_last"].append(max(a0))
        out["r1_med"].append(statistics.median(a1))
        out["r1_last"].append(max(a1))
        out["r0_pure"].append(min(d0))
        out["r1_pure"].append(min(d1))
        out["loss"].append(max(a1) - min(d0))
        out["r0r1_last"].append(max(a1) - max(a0))
        out["r1_dur_med"].append(statistics.median(d1))
        out["period"].append(statistics.median(per))
        out["busy"].append(statistics.median(busy))
        out["idle"].append(statistics.median(per) - statistics.median(busy))
    return {k: _stats(v) for k, v in out.items()}


_PLE_HOST = (("launch", "t0", "t1"), ("pre_r0", None, "r0s"), ("r0_call", "r0s", "r0e"), ("r1_sub", None, "r1s"),
             ("r1_call", "r1s", "r1e"), ("r0e_r1s", "r0e", "r1s"), ("queued", None, "rle"), ("ple_lag", "sub", "job0"),
             ("ple_job", "job0", "job1"), ("ple_wait", "wait0", "wait1"), ("ple_wait_end_r1s", "wait1", "r1s"),
             ("native", "nat0", "nat1"), ("native_end_r1s", "nat1", "r1s"), ("rest", "rest0", "rest1"))


def ple_host(rows: list, warm: int) -> dict:
    """One rank's host split per step (PLE_ROW dicts) after `warm` steps: _PLE_HOST spans (ms) and the read-back's."""
    T = rows[warm:]
    out = {}
    for name, a_, b_ in _PLE_HOST:
        if a_ == "t0":
            v = [1e3 * (r["t1"] - r["t0"]) for r in T]
        else:
            v = [r[b_] - (0.0 if a_ is None else r[a_]) for r in T
                 if r.get(b_) is not None and (a_ is None or r.get(a_) is not None)]
        out[name] = v
    for k in ("exch", "prep", "bg", "wait", "rb", "commit"):
        out[k] = [r[k] for r in T if r.get(k) is not None]
    return out


def ple_arm_stats(per: dict, warm: int) -> dict:
    """One (batch, arm) over the ranks (per: rank -> dict(rows, pre, digests, executions)) -> rank 0's host period
    (launch return to launch return, la_arm_stats'), the host split (rank 0 and every rank: _stats over steps), the
    result() wait's per-step max over ranks, the world boundary (ple_boundary) and the digests."""
    rows = {r: [dict(zip(PLE_ROW, x)) for x in v["rows"]] for r, v in per.items() if v.get("rows")}
    if not rows:
        return dict(error="no rows")
    r0 = min(rows)
    lead = rows[r0]
    n = min(len(x) for x in rows.values())
    e = dict(steps=n - warm, ranks=len(rows))
    e["period_ms"] = _stats([1e3 * (lead[i + 1]["t1"] - lead[i]["t1"]) for i in range(warm, n - 1)])
    hs = {r: ple_host(x[:n], warm) for r, x in rows.items()}
    e["rank0"] = {k: _stats(v) for k, v in hs[r0].items()}
    e["all"] = {k: _stats([y for h in hs.values() for y in h[k]]) for k in hs[r0]}
    waits = [[x[i]["wait1"] - x[i]["wait0"] for x in rows.values()
              if x[i].get("wait1") is not None and x[i].get("wait0") is not None] for i in range(warm, n)]
    e["ple_wait_max_ms"] = _stats([max(w) for w in waits if w])
    dev, errs = {}, {}
    for r, v in per.items():
        if v.get("executions") is not None and r in rows:
            d = ple_device(rows[r], v["executions"], v.get("pre", 0))
            if "error" in d:
                errs[r] = d["error"]
            else:
                dev[r] = d["steps"]
    if errs:
        e["device_errors"] = dict(n=len(errs), first=next(iter(errs.values())))
    if dev:
        e["device"] = ple_boundary(dev, warm)
        e["device"]["ranks"] = len(dev)
    dg = {r: v.get("digests") for r, v in per.items()}
    e["digests"] = dg.get(r0)
    e["digests_ranks_equal"] = all(x == e["digests"] for x in dg.values())
    e["errors"] = {r: v["error"] for r, v in per.items() if v.get("error")}
    return e


def _ple_stat(e: dict | None, path: str):
    """path's median (p50), or the mean for the period (la_arm_stats' period_ms.mean: j703's 64.7 / 82.4 ms)."""
    return _la_get(e or {}, path + (".mean" if path == "period_ms" else ".p50"))


def ple_summary(have: list, a=None) -> dict:
    """Plan 141's --ple-ab arms over every rank -> the native start-up self-test; per batch and arm ple_arm_stats;
    the ids digests across the arms (la_summary's memory-effect rule: equal from the second fork set on); per batch the
    arms against off (the mean of the off sets); the frozen predictions (native_own) and the kill lines."""
    labs = {d["rank"]: d["ple_ab"] for d in have if isinstance(d.get("ple_ab"), dict)}
    if not labs:
        return dict(error="no rank ran the --ple-ab arms")
    r0 = labs[min(labs)]
    out = dict(arms=r0.get("arms"), batches=r0.get("batches"), chain=r0.get("chain"), bucket=r0.get("bucket"),
               steps=r0.get("steps"), native=r0.get("native"), skipped=r0.get("skipped"),
               errors={r: v.get("error") for r, v in labs.items() if v.get("error")})
    out["selftest"] = dict(passed=all((v.get("native") or {}).get("ok") for v in labs.values()),
                           failed=[r for r, v in labs.items() if not (v.get("native") or {}).get("ok")][:4])
    if any("stage2" in v for v in labs.values()):  # stage 2's served start-up checks (chain rows, own-first)
        out["stage2_selftest"] = dict(passed=all((v.get("stage2") or {}).get("ok") for v in labs.values()),
                                      failed=[r for r, v in labs.items() if not (v.get("stage2") or {}).get("ok")][:4],
                                      rank0=r0.get("stage2"))
    warm = r0.get("warm", PLE_WARM)
    sets = {}
    for k, s0 in (r0.get("sets") or {}).items():
        per = {r: v["sets"][k] for r, v in labs.items() if k in (v.get("sets") or {})}
        st = ple_arm_stats(per, warm)
        # a set that raised on any rank, or left no rows, is reported and left out of the comparisons (its digests
        # and timings are partial)
        no_rows = st.pop("error", None)
        errs = st.get("errors") or {}
        err = s0.get("error") or (f"rank {min(errs)}: {errs[min(errs)]}" if errs else None) or no_rows
        sets[k] = dict(arm=s0.get("arm"), b=s0.get("b"), error=err, alloc=s0.get("alloc"), **st)
    out["sets"] = {k: {kk: vv for kk, vv in v.items() if kk != "digests"} for k, v in sets.items()}
    out["set_errors"] = {k: str(v["error"])[:300] for k, v in sets.items() if v.get("error")}
    metrics = (("period", "period_ms"), ("loss", "device.loss"), ("r0_last", "device.r0_last"),
               ("r0_med", "device.r0_med"), ("r1_last", "device.r1_last"), ("r1_med", "device.r1_med"),
               ("r0r1_last", "device.r0r1_last"), ("r1_dur_med", "device.r1_dur_med"),
               ("dev_period", "device.period"), ("busy", "device.busy"), ("idle", "device.idle"),
               ("ple_wait", "all.ple_wait"), ("ple_wait_max", "ple_wait_max_ms"), ("ple_lag", "all.ple_lag"),
               ("ple_job", "all.ple_job"), ("native", "all.native"), ("pre_r0", "all.pre_r0"),
               ("r0_call", "all.r0_call"), ("r1_sub", "all.r1_sub"), ("r1_call", "all.r1_call"),
               ("r0e_r1s", "all.r0e_r1s"), ("queued", "all.queued"), ("launch", "all.launch"),
               ("rb", "all.rb"), ("commit", "all.commit"), ("rest", "all.rest"), ("wait", "all.wait"),
               ("exch", "all.exch"), ("prep", "all.prep"), ("bg", "all.bg"))
    by_b, bad, kills = {}, [], []
    for b in out["batches"] or ():
        ks = [k for k, v in sets.items() if v["b"] == b and not v.get("error")]
        if not ks:
            continue
        arms = {}
        for k in ks:
            arms.setdefault(sets[k]["arm"], []).append(k)
        m = {name: {mm: _la_mean([_ple_stat(sets[k], p) for k in kk]) for mm, p in metrics}
             for name, kk in arms.items()}
        base = m.get("off") or {}
        rec = dict(sets={name: kk for name, kk in arms.items()}, arms=m,
                   delta={name: {mm: (_r3(v - base[mm]) if v is not None and base.get(mm) is not None else None)
                                 for mm, v in x.items()} for name, x in m.items() if name != "off"})
        dg = {k: sets[k].get("digests") for k in ks}
        ref = dg[ks[0]]
        later = [dg[k] for k in ks[1:]]
        rec["digests_equal"] = all(x == ref and x for x in dg.values())
        rec["digests_equal_from_second"] = bool(later) and all(x == later[0] and x for x in later)
        rec["digests_ranks_equal"] = all(sets[k].get("digests_ranks_equal") for k in ks)
        rec["digests_first_diff"] = {k: next((i for i, (u, w) in enumerate(zip(ref or (), x or ())) if u != w),
                                             None if len(ref or ()) == len(x or ()) else "len") for k, x in dg.items()}
        rec["exact"] = (rec["digests_equal"] or rec["digests_equal_from_second"]) and rec["digests_ranks_equal"]
        rec["memory_effect"] = rec["exact"] and not rec["digests_equal"]
        if not rec["exact"]:
            bad.append(f"b{b}")
        by_b[f"b{b}"] = rec
    out["by_b"] = by_b

    def arm(b, name, mm):
        return ((by_b.get(f"b{b}") or {}).get("arms") or {}).get(name, {}).get(mm)

    def dl(b, name, mm):
        return ((by_b.get(f"b{b}") or {}).get("delta") or {}).get(name, {}).get(mm)

    def dl_native(b, mm):  # native's delta against off (inline after Region 0's launch)
        return dl(b, "native", mm)

    pred = {}
    for b, P in PLE_PRED.items():
        if f"b{b}" not in by_b:
            continue
        B0 = PLE_BASE[b]
        p = pred[f"b{b}"] = {}
        for mm in P:
            got, d = arm(b, "native_own", mm), dl(b, "native_own", mm)
            lo, hi = P[mm]
            band = (None if lo is None else _r3(lo - B0[mm]), None if hi is None else _r3(hi - B0[mm]))
            p[mm] = dict(off=arm(b, "off", mm), got=got, delta=d, pred=P[mm], pred_delta=band,
                         ok_abs=_la_in(got, P[mm]), ok_delta=_la_in(d, band))
    out["predictions"] = pred
    K = PLE_KILL
    if bad:
        kills.append(f"ids digests differ across the arms: {bad}")
    if not out["selftest"]["passed"]:
        kills.append("the native PLE start-up self-test failed on some rank")
    if not (out.get("stage2_selftest") or {}).get("passed", True):
        kills.append("a stage 2 served start-up self-test (chain rows, own-first) failed on some rank")
    w16 = arm(16, "off", "ple_wait")
    if w16 is not None and w16 < K["wait_ms"]:
        kills.append(f"stage 1: off's median result() wait before R1 {w16:.3f} ms < {K['wait_ms']} ms at B16")
    pc = dl_native(16, "period")
    if pc is not None and -pc < K["period_cut_ms"]:
        kills.append(f"stage 1: native's B16 period cut {-pc:.3f} ms < {K['period_cut_ms']} ms")
    s2 = {}
    for b in out["batches"] or ():
        n0, n1 = arm(b, "native", "r0_last"), arm(b, "native_own", "r0_last")
        s2[f"b{b}"] = None if None in (n0, n1) else _r3(n0 - n1)
    out["stage2_r0_last_fall"] = s2
    # native_own's deferred commits inside the next launch (ms; None: own-first never deferred a commit)
    out["own_first_rest_ms"] = {f"b{b}": arm(b, "native_own", "rest") for b in out["batches"] or ()}
    stage2_kill = s2.get("b16") is not None and s2["b16"] < K["r0_fall_ms"]
    # sys.setswitchinterval against native: the share of native's R0 -> R1 cut (the last rank's) and loss cut each
    # switch-interval arm recovers (>= PLE_KILL si_share: native is not justified), and what it costs the main thread
    si = {}
    for b in out["batches"] or ():
        for name in ("si1000", "si500"):
            if arm(b, name, "loss") is None:
                continue
            r = {}
            for mm in ("r0r1_last", "loss", "period"):
                dn, ds = dl_native(b, mm), dl(b, name, mm)
                r[mm] = dict(si=ds, native=dn, share=None if None in (dn, ds) or dn >= 0 else _r3(ds / dn))
            r["cost"] = {mm: dl(b, name, mm) for mm in ("pre_r0", "r0_call", "r0_last", "launch", "commit", "exch",
                                                         "prep", "bg", "wait")}
            si[f"b{b}.{name}"] = r
    out["switch_interval"] = si
    si_most = [k for k, r in si.items() if k.startswith("b16") and (r["loss"]["share"] or 0) >= K["si_share"]]
    # a kill line whose inputs are missing (a skipped or failed arm, no device profile) is not passed: the verdict
    # names it instead of keeping the stage
    untested = [x for x, v in (("B16 off result() wait", w16), ("B16 native period", pc)) if v is None]
    stage2_untested = s2.get("b16") is None
    out["kill"] = dict(stop=kills, stage2=stage2_kill, si_recovers_most=si_most, untested=untested,
                       stage2_untested=stage2_untested)
    s1v = "INCOMPLETE stage 1 (no " + ", no ".join(untested) + ")" if untested else "keep stage 1"
    s2v = ("stage 2 untested (no B16 native and native_own device R0 starts)" if stage2_untested else
           f"KILL stage 2 (own-first: the last rank's R0 start falls < {K['r0_fall_ms']} ms)" if stage2_kill
           else "keep stage 2")
    out["verdict"] = ("KILL: " + "; ".join(kills) if kills else
                      f"native not justified: {si_most} recover >= {K['si_share']} of native's loss cut" if si_most
                      else f"{s1v}; {s2v}")
    return out


PLE_BRIEF = ("period", "loss", "r0_last", "r1_last", "r0r1_last", "r1_dur_med", "ple_wait", "native", "pre_r0",
             "r1_sub", "commit", "rest")


def ple_brief(ps: dict | None) -> dict | None:
    """The SUMMARY line's view of ple_summary: the verdict, kills, self-test, per batch the digests and the arms'
    deltas against off, the predictions and the switch-interval shares."""
    if not ps:
        return None
    if ps.get("error"):
        return dict(error=ps["error"])
    return dict(verdict=ps.get("verdict"), kill=ps.get("kill"), selftest=(ps.get("selftest") or {}).get("passed"),
                stage2_selftest=(ps.get("stage2_selftest") or {}).get("passed"),
                by_b={k: dict(exact=v.get("exact"), memory_effect=v.get("memory_effect"),
                              off={m: (v.get("arms") or {}).get("off", {}).get(m) for m in PLE_BRIEF},
                              delta={n: {m: x.get(m) for m in PLE_BRIEF} for n, x in (v.get("delta") or {}).items()})
                      for k, v in (ps.get("by_b") or {}).items()},
                predictions={b: {m: dict(got=x.get("got"), delta=x.get("delta"), ok_abs=x.get("ok_abs"),
                                         ok_delta=x.get("ok_delta")) for m, x in p.items()}
                             for b, p in (ps.get("predictions") or {}).items()},
                stage2_r0_last_fall=ps.get("stage2_r0_last_fall"), own_first_rest_ms=ps.get("own_first_rest_ms"),
                switch_interval={k: {m: (x.get(m) or {}).get("share") for m in ("r0r1_last", "loss", "period")}
                                 for k, x in (ps.get("switch_interval") or {}).items()},
                skipped=ps.get("skipped"), set_errors=dict(list((ps.get("set_errors") or {}).items())[:3]),
                errors=dict(list((ps.get("errors") or {}).items())[:2]))


def _pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return v[min(len(v) - 1, int(q * len(v)))]


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def _r3(x):
    return round(x, 3) if isinstance(x, (int, float)) else x


def _stats(v) -> dict:
    v = [x for x in v if x is not None]
    return dict(n=len(v), mean=_r3(_mean(v)), p50=_r3(_pct(v, 0.5)), p90=_r3(_pct(v, 0.9)),
                max=_r3(max(v, default=None)))


def import_device(rows: list, ex: list) -> dict:
    """One rank's profiled import arm (rows: dicts of IMPORT_ROW): its executions in launch order -> per step the
    decode regions (n_dec), the launches before its round (serial, late), the round's put regions (n_put) and the next
    step's prepare launches. Per step: decode busy and span, the round's put busy, the device gap from the step's last
    decode region to the next step's first (the round's puts run in it) and the puts' tail past the step."""
    seq = []
    for i, r in enumerate(rows):
        seq += [(i, 0)] * r["n_dec"] + [(i, 1)] * (r["n_serial"] + r["n_late"]) + [(i, 2)] * r["n_put"] + \
            [(i, 1)] * r["n_prep"]
    if len(seq) != len(ex):
        return dict(error=f"count check: {len(ex)} executions, {len(seq)} launches")
    n = len(rows)
    acc = [dict(db=0.0, ds=None, de=None, pb=0.0, ps=None, pe=None, other=0) for _ in range(n)]
    for (i, k), x in zip(seq, ex):
        s, e, b = x[0], x[1], x[2]
        a_ = acc[i]
        if k == 1:
            a_["other"] += 1
            continue
        p = "d" if k == 0 else "p"
        a_[p + "b"] += b
        a_[p + "s"] = s if a_[p + "s"] is None else min(a_[p + "s"], s)
        a_[p + "e"] = e if a_[p + "e"] is None else max(a_[p + "e"], e)
    order_bad = sum(1 for a_ in acc if a_["ps"] is not None and a_["de"] is not None and a_["ps"] < a_["de"] - 0.05)
    steps = []
    for i, a_ in enumerate(acc):
        nxt = acc[i + 1]["ds"] if i + 1 < n else None
        de = a_["de"]
        steps.append(dict(
            dec_busy=a_["db"], dec_span=(de - a_["ds"]) if de is not None else None,
            put_busy=a_["pb"], put_n=rows[i]["n_put"],
            gap=(nxt - de) if nxt is not None and de is not None else None,
            put_tail=(a_["pe"] - de) if a_["pe"] is not None and de is not None else None,
            other=a_["other"]))
    return dict(steps=steps, order_violations=order_bad)


def analyze_import(have: list) -> dict:
    """The import-load arms of every rank (row "import_load": info, arms {key: mode, mb, warm, rows, executions}) ->
    per arm: the realized pool MB per step; the period (rank 0's launch to launch, pd_decode_lookahead's period_ms:
    after decode_launch returns) over the timed steps, and by step class ("booked": a round was booked in the step,
    its H2D copies overlap the step's device time; "after": a round was booked in the step before, its puts ran
    between the two steps on the importing chip; both; none); the importing ranks' host time per round (book: copy_ /
    put launches / pre-pack wait) and the other ranks'; the launch skew over ranks (the last rank: importing in the
    step before; host-bound: its read-back waited < 1 ms); and from the NRT profiles the round's put regions' device
    time and the device gap after a step on the importing chip against the others. `attribution`: per load X, each
    mode's period mean minus the 0 MB arm's (full@0; the repeated one bounds the drift), against plan 98's
    predictions and its kill."""
    ranks = {d["rank"]: d["import_load"] for d in have if isinstance(d.get("import_load"), dict)}
    if not ranks:
        return {}
    r0 = ranks[min(ranks)]
    out = dict(info=r0.get("info"), arms={}, errors={r: v.get("error") for r, v in ranks.items() if v.get("error")})
    keys = list((r0.get("arms") or {}).keys())
    for key in keys:
        per = {r: v["arms"][key] for r, v in ranks.items() if key in (v.get("arms") or {})}
        a0 = per[min(per)]
        if a0.get("error"):
            out["arms"][key] = dict(mode=a0.get("mode"), mb=a0.get("mb"), place=a0.get("place", "free"),
                                    error={r: x.get("error") for r, x in per.items() if x.get("error")})
            continue
        warm = a0["warm"]
        rows = {r: [dict(zip(IMPORT_ROW, x)) for x in v["rows"]] for r, v in per.items()}
        n = min(len(x) for x in rows.values())
        lead = rows[min(rows)]
        T = range(warm, n)
        per_ms = [1e3 * (lead[i + 1]["t1"] - lead[i]["t1"]) for i in range(warm, n - 1)]
        cls = {}
        for i in range(warm, n - 1):
            c = "+".join(x for x, f in (("booked", lead[i]["pool"]), ("after", lead[i - 1]["pool"])) if f) or "none"
            cls.setdefault(c, []).append(1e3 * (lead[i + 1]["t1"] - lead[i]["t1"]))
        e = dict(mode=a0["mode"], mb=a0["mb"], place=a0.get("place", "free"), steps=len(T), ranks=len(rows),
                 realized_mb=_r3(_mean([lead[i]["pool"] for i in T]) / 1e6),
                 round_steps=sum(1 for i in T if lead[i]["pool"]),
                 imports=sum(lead[i]["admitted"] for i in T), deferred_max=max(lead[i]["deferred"] for i in T),
                 period_ms=_stats(per_ms), period_by_class={k: _stats(v) for k, v in sorted(cls.items())},
                 wait_ms_rank0=_stats([lead[i]["wait"] for i in T]))
        imp = [(r, i) for r, x in rows.items() for i in T if x[i]["n_put"] or x[i]["copy"] or x[i]["own"]]
        oth = [(r, i) for r, x in rows.items() for i in T if not (x[i]["n_put"] or x[i]["copy"] or x[i]["own"])]
        e["host_importing"] = dict(rounds=len(imp), **{k: _stats([rows[r][i][k] for r, i in imp])
                                                       for k in ("book", "copy", "launch", "pack", "late", "wait")})
        e["host_importing"]["put_launches"] = _stats([rows[r][i]["n_put"] for r, i in imp])
        e["host_other"] = {k: _stats([rows[r][i][k] for r, i in oth]) for k in ("book", "late", "wait")}
        skew, last_imp, last_hb = [], 0, 0
        for i in range(max(warm, 1), n):
            t = {r: x[i]["t0"] for r, x in rows.items()}
            last = max(t, key=t.get)
            skew.append(1e3 * (t[last] - statistics.median(t.values())))
            px = rows[last][i - 1]
            last_imp += bool(px["n_put"] or px["copy"] or px["own"])
            last_hb += px["wait"] < 1.0
        e["launch_skew_ms"] = dict(_stats(skew), last_rank_imported_before=last_imp, last_rank_host_bound=last_hb)
        dev, derr = {}, {}
        for r, v in per.items():
            ex = v.get("executions")
            if ex is None:
                if v.get("export_error"):
                    derr[r] = v["export_error"]
                continue
            d = import_device(rows[r], ex)
            if "error" in d:
                derr[r] = d["error"]
            else:
                dev[r] = d
        if dev:
            pb = [s["put_busy"] for d in dev.values() for i, s in enumerate(d["steps"]) if i in T and s["put_n"]]
            pc = [s["put_busy"] / s["put_n"] for d in dev.values() for i, s in enumerate(d["steps"])
                  if i in T and s["put_n"]]
            gi = [s["gap"] for d in dev.values() for i, s in enumerate(d["steps"]) if i in T and s["put_n"]]
            go = [s["gap"] for d in dev.values() for i, s in enumerate(d["steps"]) if i in T and not s["put_n"]]
            tail = [s["put_tail"] for d in dev.values() for i, s in enumerate(d["steps"]) if i in T and s["put_n"]]
            busy_c, busy_n = [], []
            for i in T:
                b = statistics.median(d["steps"][i]["dec_busy"] for d in dev.values())
                (busy_c if lead[i]["pool"] else busy_n).append(b)
            e["device"] = dict(ranks=len(dev), order_violations=sum(d["order_violations"] for d in dev.values()),
                               put_busy_ms_round=_stats(pb), put_busy_ms_launch=_stats(pc),
                               put_tail_ms=_stats(tail), gap_ms_after_puts=_stats(gi), gap_ms_no_puts=_stats(go),
                               dec_busy_ms_copy_steps=_stats(busy_c), dec_busy_ms_other_steps=_stats(busy_n))
        if derr:
            e["device_errors"] = dict(list(derr.items())[:4], n=len(derr))
        # the main thread's host time per step over every rank: its launch, and the CPU the threads used (placement)
        e["launch_ms"] = _stats([1e3 * (x[i]["t1"] - x[i]["t0"]) for x in rows.values() for i in T])
        th = [v["threads"] for v in per.values() if v.get("threads")]
        if th:
            names = {}
            for t in th:
                for k_, v_ in t["by_name"].items():
                    names[k_] = names.get(k_, 0.0) + v_ / len(th)
            top = sorted(names.items(), key=lambda kv: -kv[1])[:8]
            e["threads"] = dict(ranks=len(th), main_cpu=_stats([t["main"] for t in th]),
                                others_cpu=_stats([t["others"] for t in th]),
                                by_name={k_: round(v_, 3) for k_, v_ in top},
                                threads=_stats([t["threads"] for t in th]),
                                new_threads=sum(t["new_threads"] for t in th))
        e["counters"] = a0.get("counters")
        e["issue_stats"] = a0.get("issue_stats")
        e["lookahead"] = a0.get("lookahead")
        out["arms"][key] = e
    zero = [k for k, v in out["arms"].items() if v.get("mode") == "full" and v.get("mb") == 0 and v.get("period_ms")
            and v.get("place", "free") == "free"]
    if zero:
        base = out["arms"][zero[0]]["period_ms"]["mean"]
        att = dict(base_key=zero[0], base_ms=base,
                   drift_ms=_r3(out["arms"][zero[-1]]["period_ms"]["mean"] - base) if len(zero) > 1 else None,
                   by_load={})
        for k, v in out["arms"].items():
            if not v.get("period_ms") or v["period_ms"]["mean"] is None or v.get("place", "free") != "free":
                continue
            mb = v["mb"]
            x = att["by_load"].setdefault(str(int(mb) if float(mb).is_integer() else mb), {})
            x.setdefault(v["mode"], _r3(v["period_ms"]["mean"] - base))
            if v["mode"] == "full" and "full_ms" not in x:
                lo, hi = IMPORT_PRED_98.get(int(mb), (None, None)) if float(mb).is_integer() else (None, None)
                x.update(full_ms=v["period_ms"]["mean"], pred_ms=[lo, hi], realized_mb=v["realized_mb"])
        f90 = (att["by_load"].get("90") or {}).get("full")
        att["kill_ab"] = None if f90 is None else f90 < IMPORT_KILL_MS
        # placed arms (full mode): the period against the free arm at the same load and against the free 0 MB base
        free = {}
        for v in out["arms"].values():
            if v.get("place", "free") == "free" and v.get("mode") == "full" and (v.get("period_ms") or {}).get("mean"):
                free.setdefault(v["mb"], v["period_ms"]["mean"])
        by_place = {}
        for k, v in out["arms"].items():
            pl = v.get("place", "free")
            if pl == "free" or v.get("mode") != "full" or not (v.get("period_ms") or {}).get("mean"):
                continue
            mbk = str(int(v["mb"]) if float(v["mb"]).is_integer() else v["mb"])
            pm = v["period_ms"]["mean"]
            by_place.setdefault(pl, {}).setdefault(mbk, dict(
                key=k, period_ms=pm, vs_free_same_load=_r3(pm - free[v["mb"]]) if v["mb"] in free else None,
                vs_free_base=_r3(pm - base), launch_ms=(v.get("launch_ms") or {}).get("mean"),
                main_cpu=((v.get("threads") or {}).get("main_cpu") or {}).get("mean"),
                others_cpu=((v.get("threads") or {}).get("others_cpu") or {}).get("mean")))
        if by_place:
            att["by_place"] = by_place
        out["attribution"] = att
    return out


# ------------------------------------------------------------------------------------------- inputs (parent)
def prepare(a) -> dict:
    from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

    tok = load_tokenizer(a.model_dir)
    dmax = max(DEPTHS[C] for C in a.buckets)
    nd = max(8, getattr(a, "dd_b", 0) or 0, getattr(a, "main_b", 0) or 0)  # D1/D2 prompts per group (B16: 16)
    need = G * (dmax + 8192) + G * nd * (700 + 157 * nd + 31 * G) + 4096
    corpus = _corpus(tok, need)
    off = 0
    sessions = []
    for _ in range(G):
        sessions.append(corpus[off:off + dmax + 64])
        off += dmax + 8192
    dd = []
    for g in range(G):
        row = []
        for i in range(nd):
            n = 600 + 157 * i + 31 * g
            row.append(corpus[off:off + n])
            off += n + 97
        dd.append(row)
    oracle = {}
    for name in ORACLE_NAMES:
        d = json.loads((ORACLE_DIR / f"{name}.json").read_text())
        oracle[name] = dict(ids=d["prompt_ids"] + d["output_ids"][:-1], n_prompt=len(d["prompt_ids"]),
                            want=d["output_ids"], margins=d["margins"])
    fill = tok.encode(FILLER).ids
    key = tok.encode(f" The pass key is {PASSKEY}. Remember it. {PASSKEY} is the pass key.").ids
    q = tok.encode(" What is the pass key? The pass key is").ids
    passkeys = {}
    for ctx in (65536, 131072):
        n_fill = ctx - 1024 - len(key) - len(q)
        body = (fill * (n_fill // len(fill) + 1))[:n_fill]
        passkeys[str(ctx)] = body[:n_fill // 2] + key + body[n_fill // 2:] + q
    al_oracle = [oracle[ORACLE_NAMES[i % len(ORACLE_NAMES)]]["ids"][:oracle[ORACLE_NAMES[i % len(ORACLE_NAMES)]]
                                                                     ["n_prompt"]] for i in range(4 * G)]
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(a.model_dir)

    def render(q):  # service/frontend.py's rendering (plan 51's controls: thinking on, the template's default)
        out = hf.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True)
        if isinstance(out, dict) or hasattr(out, "keys"):
            out = out["input_ids"]
        ids = list(out)
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    coding = [render(q) for q in CODING]
    al = [coding[i % len(coding)] for i in range(4 * G)]  # 4 per chip; per-request uniforms differ
    pack = dict(sessions=sessions, dd=dd, oracle=oracle, passkeys=passkeys, al=al, al_oracle=al_oracle)
    (Path(a.work) / "pack.json").write_text(json.dumps(pack))
    return pack


def _drop_decode_regions(eng):
    """Forget the engine's decode-like stage lists, compiled regions, templates and release schedules (after an impl
    change: the next warm-up builds and compiles them again)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    def dec(key):
        return key[0] in ("decode", "mtp_decode", prog.CHAIN_PHASE)

    for k in [k for k in eng._stages if dec(k)]:
        del eng._stages[k]
    for c in (eng._region_cache, eng._release, eng._templates):
        for k in [k for k in c if dec(k[1])]:
            del c[k]


def ecfg_impl(eng, name: str):
    return eng.ecfg.impls.get(name)


def _g1_brief(r):
    """The G1 self-test report without its per-step lists (max of each)."""
    if not r:
        return r
    return {k: (max(v) if v and all(isinstance(x, (int, float)) for x in v) else v) if isinstance(v, list) else v
            for k, v in r.items()}


def uniform(seed: int, rid, pos: int) -> float:
    """The verify row's sampling uniform, keyed by (seed, request, position)."""
    return random.Random(f"{seed}:{rid}:{pos}").random()


def digest(t) -> str:
    import torch

    return hashlib.sha1(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]


def raw_digest(t) -> str:
    """SHA-256 (16 hex) of a CPU tensor's raw bytes (fp32 / bf16 / ints: bit for bit)."""
    import torch

    t = t.detach().cpu().contiguous()
    raw = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}.get(t.dtype)
    return hashlib.sha256((t.view(raw) if raw is not None else t).numpy().tobytes()).hexdigest()[:16]


def ids_digest(outs) -> str:
    """SHA-256 (16 hex) of a decode step's emitted ids (per group, per request)."""
    return hashlib.sha256(json.dumps(outs, default=int).encode()).hexdigest()[:16]


# plan 106 (--rs-ab): impl qsa_front_split "rank" (1) / "off" (0) arms; frozen predictions (busy ms saved per step,
# flag 0 - flag 1) and the GO / KILL lines
RS_PRED_BUSY_MS = {24: (3.7, 3.9), 16: (2.25, 2.41)}
RS_GO_MS = {24: 3.0, 16: 1.8}
RS_KILL_B24_MS = 2.5
# plan 127 (--v2g-ab): the same arms over the decode v2g served pair. Flag 1 = the served pipelined pair
# (moe_decode_v2g.SERVED_DEFAULT / SERVED_LARGE_DEFAULT, s13_v2 / s13a_v2: the engine is built with it, its start-up
# self-test against the unpipelined kernels on two NEFFs), flag 0 = FLASHNEXT_V2G_AB_BASE (default s11_sc_sty_v2 /
# s12c_v2), switched by moe_decode_v2g.select. Frozen (plan 127's re-triage, 12-17): busy ms saved per step (flag 0 -
# flag 1) B24 0.69 (0.45 .. 0.90), B16 0.33 (0.25 .. 0.40); GO: B24 >= 0.45 and B16 >= 0.20 saved, bit for bit;
# KILL: B24 < 0.20 saved, or any bit difference (the job then exits non-zero)
V2G_AB_BASE_ENV = "FLASHNEXT_V2G_AB_BASE"
V2G_PRED_BUSY_MS = {24: (0.45, 0.90), 16: (0.25, 0.40)}
V2G_PRED_CENTRAL_MS = {24: 0.69, 16: 0.33}
V2G_GO_MS = {24: 0.45, 16: 0.20}
V2G_KILL_B24_MS = 0.20


def v2g_ab_pairs(env=None) -> dict:
    """--v2g-ab's served pairs: {1: the served pair (moe_decode_v2g's defaults), 0: FLASHNEXT_V2G_AB_BASE}."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

    e = os.environ if env is None else env
    base = tuple(x.strip() for x in (e.get(V2G_AB_BASE_ENV, "") or "s11_sc_sty_v2,s12c_v2").split(","))
    assert len(base) == 2 and all(base), f"{V2G_AB_BASE_ENV}: <served>,<large>"
    return {1: (V2G.SERVED_DEFAULT, V2G.SERVED_LARGE_DEFAULT), 0: base}


def ab_lines(kind: str, built: str | None = None) -> dict:
    """The --rs-ab / --v2g-ab frozen lines: predictions, GO and KILL (busy ms saved per step, flag 0 - flag 1).
    built (--rowsel-ab): the row select flag 1 runs (ROWSEL_BUILT); no prediction band in code for it (route c's is
    frozen in plan 165 from stage 2c, before stage 3), the GO / KILL lines."""
    if kind == "v2g":
        return dict(pred=V2G_PRED_BUSY_MS, central=V2G_PRED_CENTRAL_MS, go=V2G_GO_MS, kill_b24=V2G_KILL_B24_MS)
    if kind == "rowsel":
        return dict(pred={}, central=None, go=ROWSEL_GO_MS, kill_b24=ROWSEL_KILL_MS[24])
    return dict(pred=RS_PRED_BUSY_MS, central=None, go=RS_GO_MS, kill_b24=RS_KILL_B24_MS)


# plan 165 (--rowsel-ab): the same arms over the decode MoE world row gather's rank slice (EngineConfig.row_select,
# program.world_gather_rows): the engine is built with "dma" (FLASHNEXT_ROW_SELECT=dma: its static tp_index and its
# start-up rank_select self-test on every rank); flag 0 = "index" (today's index_select(0, tp_rank)), flag 1 = "dma"
# (route c: rank_select.rank_block on tp_index), switched through ecfg.row_select. Frozen (plan 165, before any device
# job): ms/step saved = the median over a flag's arms of the chain's busy ms per step, flag 0 - flag 1; GO: B16 >= 1.2
# and B24 >= 0.9, the ids digests equal on all 32 ranks in every arm, the self-tests passing, HBM at ready <= +0.02
# GB; KILL: any bit difference, a nonfinite value, a hang or a self-test failure, HBM > +0.05 GB, or B16 < 0.5 and
# B24 < 0.3 (both). HBM at ready over index, per rank: the device bytes the start-up self-test leaves allocated + the
# bytes flag 1's chain regions add over flag 0's (rowsel_hbm, after the timed arms: each flag's chain built fresh
# alone); the largest rank. In between: neither. Route c's prediction band is frozen in plan 165 from stage 2c's
# read-out before stage 3 (none here: no in_pred).
ROWSEL_BUILT = ("dma",)  # the row select flag 1 runs (the engine's build: FLASHNEXT_ROW_SELECT)


def rowsel_modes(built: str = "dma") -> tuple:
    """(flag 0, flag 1) of --rowsel-ab: today's "index", then the build's row select."""
    if built not in ROWSEL_BUILT:
        raise ValueError(f"--rowsel-ab: FLASHNEXT_ROW_SELECT one of {ROWSEL_BUILT}, got {built!r}")
    return ("index", built)


ROWSEL_MODES = rowsel_modes("dma")
# the static input each row select's MoE row gathers read (program.ROW_SELECT_INPUT)
ROWSEL_INPUT = {"index": "tp_rank", "dma": "tp_index"}
ROWSEL_GO_MS = {24: 0.9, 16: 1.2}
ROWSEL_KILL_MS = {24: 0.3, 16: 0.5}  # a speed KILL needs both batches below
ROWSEL_HBM_GO_GB, ROWSEL_HBM_KILL_GB = 0.02, 0.05
ROWSEL_MIN_ARMS = 5  # complete arms per flag and batch for a speed reading (of the x10 interleaved; else INVALID)


def _hbm_total(hbm):
    """The logical core's device-memory total now (HbmPeak.read), or None (no core; a counter read mid-update)."""
    if hbm is None:
        return None
    try:
        return int(hbm.read()[0])
    except (OSError, ValueError, IndexError):
        return None


def _neffs(core):
    """The NEFFs loaded on the logical core's first physical core now (dryrun.counters' neffs_present), or None."""
    if core is None:
        return None
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import counters

    try:
        return counters(core).get("neffs_present")
    except (OSError, ValueError, IndexError):
        return None


def rowsel_reads(eng, L: int) -> dict:
    """Plan 165: evidence of the slice in force in the built programs: per decode-like stage list (host step, chain),
    its MoE row gathers (".moe.ag" stages) and how many read tp_index (dma) / tp_rank (index)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog

    out = dict(row_select=getattr(eng.ecfg, "row_select", "index"))
    for nm, key in (("decode", ("decode", L)), ("chain", (prog.CHAIN_PHASE, L))):
        ag = [x for x in (eng._stages.get(key) or ()) if str(x.name).endswith(".moe.ag")]
        out[nm] = dict(ag=len(ag), **{k: sum(k in x.reads for x in ag) for k in ("tp_index", "tp_rank")})
    return out


def rowsel_switch_ok(rec: dict, built: str = "dma") -> bool:
    """Plan 165: a switch record (flag, front_reads_tp_rank = rowsel_reads) left flag f's slice in force: the field
    (rowsel_modes(built)[f]), and every MoE row gather of the chain reading that mode's input (tp_rank for index,
    tp_index for dma) and none the others'."""
    f = int(rec.get("flag", -1))
    fr = rec.get("front_reads_tp_rank") or {}
    ch = fr.get("chain") or {}
    if f not in (0, 1) or built not in ROWSEL_BUILT or fr.get("row_select") != rowsel_modes(built)[f] \
            or not ch.get("ag"):
        return False
    want = ROWSEL_INPUT[rowsel_modes(built)[f]]
    return ch.get(want) == ch["ag"] and all(not ch.get(k) for k in set(ROWSEL_INPUT.values()) - {want})


def rowsel_verdict(out: dict, S: dict, have: list, switch_ok: bool) -> dict:
    """Plan 165's frozen stage-3 lines on rs_summary's batches (out). Evidence is told from missing evidence: a KILL
    needs a failed self-test (a report not ok, or a construct error naming it), a difference between two present ids
    digests or suites comparisons, a nonfinite verify logit, a hang (rc 124), HBM over the line, or both batches below
    the speed lines; a GO needs every piece present. Sets out["verdict"] (GO / KILL: ... / NEITHER: ... / INVALID:
    ...) and out["verdict_inputs"]; returns out."""
    kills, missing = [], []
    # the start-up self-test on every rank
    st = {d["rank"]: d.get("row_select_self_test") for d in have}
    st_err = [d["rank"] for d in have if "rank_select self-test" in str(d.get("s1_error") or "")]
    st_bad = sorted({r for r, x in st.items() if isinstance(x, dict) and not x.get("ok")} | set(st_err))
    st_ok = [r for r, x in st.items() if isinstance(x, dict) and x.get("ok")]
    if st_bad:
        kills.append(f"start-up self-test failed on ranks {st_bad[:8]}")
    elif len(st_ok) != WORLD:
        missing.append(f"self-test passed on {len(st_ok)} of {WORLD} ranks (the others reported nothing)")
    # the suites across the flags (oracle verify logits, host ids), every rank's own comparison; a flag whose oracle
    # raised compares nothing (missing, not a difference)
    su = {d["rank"]: (d.get("rs_ab") or {}).get("suites") for d in have}

    def cmp_eq(x):
        eq = {k: (v or {}).get("equal") for k, v in ((x or {}).get("cmp") or {}).items()}
        if "oracle_logits" in eq and any("oracle_error" in ((x or {}).get(fl) or {}) for fl in ("flag0", "flag1")):
            eq["oracle_logits"] = None
        return eq

    su_bad = sorted(r for r, x in su.items() if any(e is False for e in cmp_eq(x).values()))
    su_none = sorted(r for r, x in su.items() if not cmp_eq(x) or any(e is None for e in cmp_eq(x).values()))
    if su_bad:
        kills.append(f"suites differ across the flags on ranks {su_bad[:8]}")
    n_su = len([r for r in su if r not in su_none])
    if n_su != WORLD:
        missing.append(f"suites compared on {n_su} of {WORLD} ranks")
    nonfinite = {r: [((x or {}).get(fl) or {}).get("oracle_nonfinite") for fl in ("flag0", "flag1")]
                 for r, x in su.items()}
    nf = sorted(r for r, v in nonfinite.items() if any(n for n in v if n))
    if nf:
        kills.append(f"nonfinite verify logits on ranks {nf[:8]}: {[nonfinite[r] for r in nf[:4]]} (flag 0, 1)")
    if S.get("rc") == 124:
        kills.append("hang: the watchdog stopped the group (no progress for --stall-s)")
    # the timed steps' ids digests: every arm of a batch against its first complete arm, rank by rank. An arm is
    # complete when all 32 ranks hold its digests and its busy time counts every rank; an incomplete arm is dropped
    # (listed) and the medians stand on the complete ones, at least ROWSEL_MIN_ARMS per flag and batch
    by_rank = {d["rank"]: d for d in have}

    def dig(r, key):
        return (((by_rank.get(r) or {}).get("timing") or {}).get(key) or {}).get("ids_digest")

    saved, med, n_arms, ids_diff, dropped = {}, {}, {}, [], []
    for row in out.get("batches", {}).values():
        b, arms = row["batch"], row.get("arms") or {}
        full = {nm: x for nm, x in arms.items()
                if all(dig(r, x["key"]) for r in range(WORLD)) and x.get("ranks_ok") in (None, WORLD)
                and x.get("busy_ms") is not None}
        dropped += [(b, nm) for nm in arms if nm not in full]
        ref = next(iter(full.values()), {}).get("key")
        for nm, x in full.items():
            ids_diff += [(b, nm, r) for r in range(WORLD) if dig(r, x["key"]) != dig(r, ref)]
        for f in (0, 1):
            v = [x["busy_ms"] for x in full.values() if x["flag"] == f]
            med[(b, f)] = statistics.median(v) if v else None
            n_arms[(b, f)] = len(v)
        saved[b] = (med[(b, 0)] - med[(b, 1)]) if med[(b, 0)] is not None and med[(b, 1)] is not None else None
    if ids_diff:
        kills.append(f"timed ids digests differ (batch, arm, rank): {ids_diff[:4]}")
    # HBM at ready over index, per rank: what the start-up self-test leaves allocated (its report's hbm_bytes) + flag
    # 1's chain regions over flag 0's (rowsel_hbm: each built fresh alone after the timed arms); the largest rank. A
    # fresh build is a reading only when it loaded programs: each flag's build added bytes (within 2x of the other's)
    # and NEFFs where counted (a build that loaded nothing new would read as a saving)
    dd, d_chain, d_st, unloaded = [], [], [], []
    skips = sorted({str(((d.get("rowsel_ab") or {}).get("hbm") or {}).get("skipped")) for d in have
                    if ((d.get("rowsel_ab") or {}).get("hbm") or {}).get("skipped")})
    for d in have:
        h = (d.get("rowsel_ab") or {}).get("hbm") or {}
        x = d.get("row_select_self_test")
        stb = x.get("hbm_bytes") if isinstance(x, dict) else None
        if not (all("chain_bytes" in (h.get(k) or {}) for k in ("0", "1")) and stb is not None):
            continue
        c0, c1 = h["0"]["chain_bytes"], h["1"]["chain_bytes"]
        nn = [(h[k].get("neffs") or [None, None]) for k in ("0", "1")]
        if min(c0, c1) <= 0 or min(c0, c1) < 0.5 * max(c0, c1) or any(
                None not in n and n[1] - n[0] <= 0 for n in nn):
            unloaded.append((d["rank"], c0, c1, nn))
            continue
        d_chain.append(c1 - c0)
        d_st.append(stb)
        dd.append(d_chain[-1] + stb)
    hbm_gb = round(max(dd) / 1e9, 4) if dd else None
    if hbm_gb is not None and hbm_gb > ROWSEL_HBM_KILL_GB:
        kills.append(f"HBM at ready +{hbm_gb} GB > {ROWSEL_HBM_KILL_GB} GB")
    if unloaded:
        missing.append(f"HBM: a fresh chain build loaded nothing comparable on ranks {[u[0] for u in unloaded][:8]} "
                       f"(rank, flag 0 / 1 bytes, NEFFs before / after): {unloaded[:2]}")
    elif hbm_gb is None:
        missing.append("HBM at ready not measured (the self-test's bytes and each flag's fresh chain build)"
                       + (f": {skips[:2]}" if skips else ""))
    elif len(dd) != WORLD:
        missing.append(f"HBM at ready measured on {len(dd)} of {WORLD} ranks")
    enough = all(n_arms.get((b, f), 0) >= ROWSEL_MIN_ARMS for b in (16, 24) for f in (0, 1))
    s16, s24 = saved.get(16), saved.get(24)
    if switch_ok and enough and s16 < ROWSEL_KILL_MS[16] and s24 < ROWSEL_KILL_MS[24]:
        kills.append(f"saved B16 {s16:.3f} < {ROWSEL_KILL_MS[16]} and B24 {s24:.3f} < {ROWSEL_KILL_MS[24]} ms/step")
    sw = out.get("switches") or []
    if not sw:
        missing.append("no switch records (rank 0)")
    elif not switch_ok:
        missing.append("a switch left the other slice in force: "
                       + str([(x.get("flag"), x.get("reads")) for x in sw if x.get("slice_ok") is False][:2]))
    for b in (16, 24):
        for f in (0, 1):
            if n_arms.get((b, f), 0) < ROWSEL_MIN_ARMS:
                missing.append(f"{n_arms.get((b, f), 0)} complete flag-{f} arms at B{b} (< {ROWSEL_MIN_ARMS})")
    if kills:
        verdict = "KILL: " + "; ".join(kills)
    elif missing:
        verdict = "INVALID: " + "; ".join(missing)
    elif s16 >= ROWSEL_GO_MS[16] and s24 >= ROWSEL_GO_MS[24] and hbm_gb <= ROWSEL_HBM_GO_GB:
        verdict = (f"GO: saved B16 {s16:.3f} >= {ROWSEL_GO_MS[16]} and B24 {s24:.3f} >= {ROWSEL_GO_MS[24]} ms/step, "
                   f"bit for bit, HBM +{hbm_gb} GB <= {ROWSEL_HBM_GO_GB}")
    else:
        verdict = (f"NEITHER: saved B16 {s16:.3f} (GO >= {ROWSEL_GO_MS[16]}), B24 {s24:.3f} (GO >= "
                   f"{ROWSEL_GO_MS[24]}) ms/step, bit for bit, HBM +{hbm_gb} GB (GO <= {ROWSEL_HBM_GO_GB})")
    out["verdict"] = verdict
    out["verdict_inputs"] = dict(
        b16_busy_saved_ms=s16, b24_busy_saved_ms=s24, busy_ms_median={f"B{b}.flag{f}": v for (b, f), v in med.items()},
        arms_timed={f"B{b}.flag{f}": v for (b, f), v in n_arms.items()}, arms_dropped=dropped[:20],
        wall_saved_ms={str(r_["batch"]): r_.get("wall_ms_saved") for r_ in out.get("batches", {}).values()},
        self_test_passed=len(st_ok), self_test_failed=st_bad, suites_differ=su_bad, suites_missing=su_none[:8],
        ids_differ=ids_diff[:8], nonfinite_ranks=nf, hang=S.get("rc") == 124,
        hbm_ready_delta_gb=hbm_gb, hbm_chain_delta_gb=round(max(d_chain) / 1e9, 4) if d_chain else None,
        hbm_selftest_gb=round(max(d_st) / 1e9, 4) if d_st else None, hbm_ranks=len(dd), switches_ok=switch_ok,
        kills=kills, missing=missing)
    return out


def rowsel_kills(R_: dict) -> list:
    """Plan 165's lines that end the job non-zero (summarize's kills): a correctness KILL (self-test, bits, nonfinite,
    hang, HBM) and an INVALID verdict; the speed-only KILL is the verdict line alone."""
    v = str(R_.get("verdict", ""))
    ks = (R_.get("verdict_inputs") or {}).get("kills") or []
    out = [dict(line="rowsel-ab", why=k) for k in ks if not k.startswith("saved ")]
    if v.startswith("INVALID"):
        out.append(dict(line="rowsel-ab", why=v[:400]))
    return out


# ------------------------------------------------------------------------------- failed compiles' workdirs
# The lite backend deletes neuronx-cc's workdir after every compile, a failed one included (j221 kept only
# "exit code 70: [INTERNAL_"). The bench preserves them (TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS) and the first
# NCC_KEEP_RANKS ranks copy a failed one to the outputs (ncc_failed/rank<r>/<hash>/: the log, compiler.txt's command
# line, module.mlir and the NKI kernels: neuronx-cc reruns it offline). Nothing is deleted: the 32 ranks share the
# workdirs (/tmp/neuron_backend/neuronx-cc/<hash>) and the native backend reads module.neff after the log's "Compiler
# status PASS" (j228: a keeper deleting passed workdirs failed rank 31's S1 with "Failed to read file .../module.neff").
# A workdir is ~1-2 MB (host compile of the 48-layer B10 verify + MTP passes: 12 MB in all).
NCC_KEEP_RANKS = 4
NCC_KEEP_MAX = 4               # failed workdirs kept per rank
NCC_KEEP_FILE_MAX = 8 << 20    # larger files are not copied
NCC_SCAN_S = 10.0


def ncc_root() -> Path:
    return Path(os.environ.get("TORCH_NEURONX_DEBUG_DIR", "/tmp/neuron_backend"))


def ncc_status(d: Path):
    """'pass' / 'fail' of a finished neuronx-cc workdir (its log's tail), None while it runs or without a log (a
    passing log ends "Compiler status PASS", then "exitcode=0")."""
    try:
        with open(d / "log-neuron-cc.txt", "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read()
    except OSError:
        return None
    if b"Compiler status PASS" in tail:
        return "pass"
    if re.search(rb"exitcode=[1-9]", tail) or b"Internal Compiler Error" in tail or b"Compiler status FAIL" in tail:
        return "fail"
    return None


def ncc_errors(d: Path, n: int = 3) -> list:
    """The first n ERROR lines of a failed workdir's log (timestamp and pid dropped)."""
    out = []
    try:
        with open(d / "log-neuron-cc.txt", errors="replace") as f:
            for line in f:
                msg = line.split("]: ", 1)[-1].strip()
                if " ERROR " in line and msg.strip("*").strip():  # not the banner's rows of asterisks
                    out.append(msg[:400])
                    if len(out) >= n:
                        break
    except OSError:
        pass
    return out


class NccKeeper:
    """Copies failed neuronx-cc workdirs under `dst` (at most NCC_KEEP_MAX; every NCC_SCAN_S on a daemon thread, and
    on each `sweep()`); deletes nothing. Without `dst` it does nothing. `kept`: [{hash, errors}]."""

    def __init__(self, dst, root=None):
        import threading

        self.dst, self.root = (Path(dst) if dst else None), Path(root) if root else ncc_root()
        self.kept, self._seen = [], set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        if self.dst is not None:
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self.sweep()

    def _run(self):
        while not self._stop.wait(NCC_SCAN_S):
            self.sweep()

    def sweep(self):
        if self.dst is None:
            return
        with self._lock:
            try:
                for d in sorted((self.root / "neuronx-cc").iterdir()):
                    if d.name in self._seen or len(self.kept) >= NCC_KEEP_MAX or not d.is_dir():
                        continue
                    if ncc_status(d) == "fail":
                        self._seen.add(d.name)
                        self._copy(d)
            except OSError:
                pass

    def _copy(self, d: Path):
        import shutil

        to = self.dst / d.name
        for p in d.rglob("*"):
            try:
                if p.is_file() and p.stat().st_size <= NCC_KEEP_FILE_MAX:
                    (to / p.relative_to(d)).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, to / p.relative_to(d))
            except OSError:
                pass
        self.kept.append(dict(hash=d.name, errors=ncc_errors(d)))


# ------------------------------------------------------------------------------------------- rank
def pd_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"pdd_r{rank}_"))
    os.environ.setdefault("TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS", "1")  # NccKeeper copies failed ones
    prog_ = Progress(Path(a.hb_dir) / "pd", rank)
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, counters, detect_core
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    log = _engine_log(rank)
    out = Path(a.out)
    row = dict(rank=rank, core=a.cores[rank], chip=a.cores[rank] // CORES_PER_CHIP)
    fails = []
    keeper = NccKeeper(out / "ncc_failed" / f"rank{rank}" if rank < NCC_KEEP_RANKS else None).start()

    def save():
        if keeper.kept:
            row["ncc_failed"] = keeper.kept
        (out / f"pd_rank{rank}.json").write_text(json.dumps(row, default=str))

    if a.cores[rank] // CORES_PER_CHIP != a.cores[TP * (rank // TP)] // CORES_PER_CHIP:
        raise SystemExit(f"rank {rank}: core {a.cores[rank]} is not on its TP group's chip")
    dev = rt.device(0)
    core = detect_core(dev, rank, world, _barrier)
    hbm = HbmPeak(core) if core is not None else None
    row["sysfs_core"] = core
    pack = json.loads((Path(a.work) / "pack.json").read_text())
    P = PROFILES[a.profile]  # PD_DECODE_8C (Job F's B8) or PD_DECODE_8C_B16 (Job G's switch)
    # the host step for the suites and the main timing (the profile serves the block chain: the --chain arms set it)
    kw = dict(P.engine_kwargs(), model_dir=a.model_dir, decode_chain=None)
    # the profile's B8 bucket (--main-b: that bucket, the engine built with the profile's buckets as served): every
    # suite and the main timing (the combine's profile also offers B10: the B10 arm)
    kw["decode_buckets"], B = main_buckets(a, kw["decode_buckets"])
    if a.g1:  # job 2's G1 GDN decode core for the whole run
        kw["impls"] = dict(kw["impls"], gdn_decode=DP.G1_IMPL)
    if a.qsa_front_pd:  # plan 58's fused QSA decode front (K_F + kv all-gather + K_S; S1: decode_self_test at ks2)
        kw["impls"] = dict(kw["impls"], qsa_decode_scores="fused_pd_v4", qsa_decode_attn="nki_fast",
                           qsa_decode_write="fused", qsa_proj="packed")  # its pairing (PD_DECODE_200M_IMPLS)
    if a.pool_check:  # the opt-in whole-pool check after warm-up (EngineConfig.decode_pool_check)
        kw["decode_pool_check"] = True
    if a.single_slot:  # the PLE window too: one state slot per request (slots_per_request 1)
        kw["ple_window"] = True
    if a.drop_classic:  # G1 only: the classic qkvzba / out layouts dropped (the prefill rebuilds them in-graph)
        kw["g1_drop_classic"] = True
    # the KV pool's local blocks: the served profile's (the pool shape the service runs and its self-tests prove);
    # --num-blocks is an experiment, flagged in every rank row and the summary (j233: the bench proved 24,000 while
    # the profile served 24,577, whose decode self-test failed)
    row["profile_num_blocks"] = kw["num_blocks"]
    if a.num_blocks and a.num_blocks != kw["num_blocks"]:
        row["num_blocks_override"] = a.num_blocks
        kw["num_blocks"] = a.num_blocks
    if a.moe_v2:  # plan 65: the v2 decode MoE for the whole run (the r1 control switches back at the end)
        kw["impls"] = dict(kw["impls"], moe_routed=DP.FUSED_V2_IMPL)
    if a.main_b:  # ensure num_slots fits main_b forks + session + snapshots + scratch (no-op on B24/B32 profiles)
        spr = 1 if a.single_slot or kw.get("ple_window") else kw["mtp_k"] + 1
        kw["num_slots"] = max(kw["num_slots"], spr * a.main_b + spr + len(a.buckets) + 1 + 3)
    if a.decode_b:  # plan 65's buckets (B12 / B16): n forks x slots per request + session + snapshots + scratch
        spr = 1 if a.single_slot or kw.get("ple_window") else kw["mtp_k"] + 1
        kw["decode_buckets"] = tuple(sorted(set(kw["decode_buckets"]) | set(a.decode_b)))
        kw["num_slots"] = max(kw["num_slots"], spr * max(a.decode_b) + spr + len(a.buckets) + 1 + 3)
    if a.b10_buckets:  # job 2's B10 arm: one more decode bucket; 10 forks x 3 slots (1 with --single-slot) + session +
        # snapshots + scratch
        spr = 1 if a.single_slot or kw.get("ple_window") else kw["mtp_k"] + 1
        kw["decode_buckets"] = tuple(sorted(set(kw["decode_buckets"]) | {B10}))
        kw["num_slots"] = max(kw["num_slots"], spr * B10 + spr + len(a.buckets) + 1 + 3)
    v2g_pairs = None
    rowsel = bool(a.rs_ab) and getattr(a, "ab_kind", "") == "rowsel"
    rs_modes = None
    if rowsel:  # plan 165: built with "dma" (its static input and start-up self-test on every rank); the
        # arms switch the decode MoE row gather's slice (ecfg.row_select: index / the build's); FLASHNEXT_QSA_FRONT_
        # RANKSPLIT stays as the job set it
        assert kw.get("row_select") in ROWSEL_BUILT, ("--rowsel-ab: FLASHNEXT_ROW_SELECT", kw.get("row_select"))
        rs_modes = rowsel_modes(kw["row_select"])
        row["rowsel_ab"] = dict(built=kw["row_select"], hbm={})
    if a.rs_ab and a.ab_kind == "v2g":  # plan 127: built with the job's pipelined pair (its start-up self-test checks
        # it against today's kernels); the arms switch the pair (moe_decode_v2g.select)
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

        v2g_pairs = v2g_ab_pairs()
        sel = V2G.selection()
        assert (sel["served"], sel["large"]) == v2g_pairs[1] and sel["pipe_uni"], (sel, v2g_pairs)
        row["v2g_ab"] = dict(pairs={str(k): list(v) for k, v in v2g_pairs.items()}, built=sel)
    elif a.rs_ab and not rowsel:  # plan 106: built with the rank split on (its start-up self-test); the arms switch it
        kw["impls"] = dict(kw["impls"], qsa_front_split="rank")
    prog_("pd: construct + S1 self-tests")
    rsel_st = None
    if rowsel:  # plan 165: the device bytes the engine's start-up rank_select self-test leaves allocated (its report)
        from merlin.serving.qwen3_8_flash_next.neuron.ops import rank_select as RSEL

        rsel_st = RSEL.self_test

        def _rsel_st_hbm(*args_, **kw_):
            h0 = _hbm_total(hbm)
            rep_ = rsel_st(*args_, **kw_)
            h1 = _hbm_total(hbm)
            return dict(rep_, hbm_before=h0, hbm_after=h1, hbm_bytes=None if None in (h0, h1) else h1 - h0)

        RSEL.self_test = _rsel_st_hbm
    t0 = time.time()
    try:
        eng = Engine(EngineConfig(**kw), rank, world, log=log)
    except Exception as e:  # noqa: BLE001 - kill line 1: report and stop
        row["s1_error"] = f"{type(e).__name__}: {str(e)[:3000]}"
        save()
        raise
    finally:
        if rsel_st is not None:
            RSEL.self_test = rsel_st
    eng.progress = prog_.region
    row.update(construct_s=round(time.time() - t0, 1), weight_bytes=eng.weight_bytes, kv_pool_bytes=eng.kv_pool_bytes,
               num_blocks=eng.ecfg.num_blocks, num_slots=eng.ecfg.num_slots, s1="pass",
               fused_moe_self_test=eng.fused_moe_self_test,
               qsa_decode_self_test=eng.qsa_decode_self_test, gdn_decode=ecfg_impl(eng, "gdn_decode"),
               qsa_ranksplit_self_test=getattr(eng, "qsa_ranksplit_self_test", None),
               qsa_decode_scores=ecfg_impl(eng, "qsa_decode_scores"), moe_routed=ecfg_impl(eng, "moe_routed"),
               decode_buckets=list(eng.ecfg.decode_buckets),
               g1_self_test=_g1_brief(getattr(eng, "g1_self_test", None)),
               direct_aot_enabled=bool(getattr(eng.ecfg, "direct_aot", False)),
               flashnext_env=flashnext_env())
    if hbm is not None:
        row["hbm_constructed"] = hbm.take()
    row["row_select_self_test"] = getattr(eng, "row_select_self_test", None)  # plan 165 (None: built with "index")
    save()
    ecfg = eng.ecfg
    L = ecfg.mtp_k + 1
    T = max(ecfg.prefill_buckets)
    warm_failed = []

    def wlog(msg):  # Engine.warmup logs a shape that raised and goes on; here a failed served shape is fatal
        log(msg)
        if "FAILED" in msg:
            warm_failed.append(msg[-400:])
            keeper.sweep()  # its neuronx-cc workdir into the outputs (ranks < NCC_KEEP_RANKS)

    if a.served_grid:  # plan 100: the decode pool's own warm-up grid first (pd_rank.role_shapes: the profile's grid,
        # decode rungs restrict the lower rungs), with the served chain; per shape: s, HBM, this rank's RSS
        from merlin.serving.qwen3_8_flash_next.service import pd_rank as PDR

        prog_("pd: served-grid warm-up")
        shapes = PDR.role_shapes(P, "decode", 32)
        chain_ = getattr(P, "decode_chain", None)
        sg = row["served_grid"] = dict(chain=chain_, shapes=[], rss_constructed=proc_rss())
        t0 = time.time()
        ecfg.decode_chain = chain_
        try:
            for sh in shapes:
                t_ = time.time()
                eng.warmup([sh], log=wlog)
                sg["shapes"].append(dict(shape=list(sh), s=round(time.time() - t_, 1),
                                         hbm=hbm.take() if hbm is not None else None, rss=proc_rss()))
                save()
        finally:
            ecfg.decode_chain = None
        sg.update(s=round(time.time() - t0, 1), hbm_ready=hbm.take() if hbm is not None else None, rss=proc_rss())
        allr = [None] * world
        dist.all_gather_object(allr, (sg["rss"], list(warm_failed)))
        sg["rss_ranks_gb"] = {k: round(sum(x[0].get(k, 0) for x in allr) / 2 ** 30, 2) for k in sg["rss"]}
        bad = [r for r, x in enumerate(allr) if x[1]]
        if bad:  # every rank stops (a served shape that fails to warm is fatal, as in the warm-up below)
            row.update(warmup_failed=list(warm_failed), phase="served-grid warm-up failed")
            save()
            raise SystemExit(f"rank {rank}: served-grid warm-up failed on ranks {bad[:8]}: {allr[bad[0]][1][0]}")
        save()
    prog_("pd: warm-up")
    t0 = time.time()
    eng.warmup([("prefill", T, C) for C in a.buckets]
               + [("decode", B, C) for C in a.buckets if not a.rs_ab or C == 16384]
               + [("decode", b, C) for b, C in a.warm_extra], log=wlog)
    row["warmup_s"] = round(time.time() - t0, 1)
    if warm_failed:
        row.update(warmup_failed=warm_failed, phase="warm-up failed")
        save()
        raise SystemExit(f"rank {rank}: {len(warm_failed)} warm-up shapes failed: {warm_failed[0]}")
    if row["warmup_s"] > a.cold_max_s:
        fails.append(f"warm-up {row['warmup_s']} s > {a.cold_max_s} s")
    def agreed_warmup(name, shapes):
        """Experiment shapes (not served): warm them, agree over every rank; any failure drops the arm everywhere
        (row `<name>_warmup_failed`, a flag), the job goes on. Returns whether the arm runs."""
        t0 = time.time()
        prog_(f"pd: {name} warm-up")
        warm_failed.clear()
        try:
            eng.warmup(shapes, log=wlog)
        except Exception as e:  # noqa: BLE001
            warm_failed.append(f"{type(e).__name__}: {str(e)[:400]}")
        row[f"{name}_warmup_s"] = round(time.time() - t0, 1)
        allr = [None] * world
        dist.all_gather_object(allr, list(warm_failed))
        bad = [r for r, x in enumerate(allr) if x]
        if bad:
            row[f"{name}_warmup_failed"] = dict(ranks=bad, first=next(x for x in allr if x)[:2])
            fails.append(f"{name} warm-up failed on {len(bad)} ranks (arm dropped): "
                         f"{next(x for x in allr if x)[0][:200]}")
        return not bad

    # job 2's device chain arms: compiled after the served shapes (a chain shape that fails drops its arm on every
    # rank, the job goes on); 16k always (the chain suites), plus the timed buckets
    rs_bs = tuple(dict.fromkeys(b for b in (B, a.rs_b) if b))  # plan 106: the --rs-ab batches (main B, --rs-b)
    chain_arms = []
    row["chain_warmup_s"] = {}
    for arm in a.chain:
        t0 = time.time()
        prog_(f"pd: chain warm-up {arm}")
        warm_failed.clear()
        ecfg.decode_chain = arm
        try:  # plan 118's --la-b batches other than B: at the chain buckets (its arms and self-tests)
            eng.warmup(([("decode", b, C) for C in sorted(a.chain_buckets) for b in rs_bs] if a.rs_ab else
                        [("decode", B, C) for C in sorted({16384} | set(a.chain_buckets))])
                       + [("decode", b, C) for b in (a.la_b if a.la_ab else a.ple_b if a.ple_ab else ()) if b != B
                          for C in a.chain_buckets],
                       log=wlog)
        except Exception as e:  # noqa: BLE001
            warm_failed.append(f"{type(e).__name__}: {str(e)[:400]}")
        finally:
            ecfg.decode_chain = None
        row["chain_warmup_s"][arm] = round(time.time() - t0, 1)
        allr = [None] * world
        dist.all_gather_object(allr, list(warm_failed))
        if any(allr):
            row.setdefault("chain_warmup_failed", {})[arm] = next(x for x in allr if x)[:2]
            fails.append(f"chain {arm} warm-up failed: {next(x for x in allr if x)[0][:200]}")
        else:
            chain_arms.append(arm)
    b10_ok = agreed_warmup("b10", [("decode", B10, C) for C in a.b10_buckets]) if a.b10_buckets else False

    def arm_warmup(name, shapes, arm):
        """agreed_warmup with ecfg.decode_chain = arm (None: the host step)."""
        ecfg.decode_chain = arm
        try:
            return agreed_warmup(name, shapes)
        finally:
            ecfg.decode_chain = None

    # plan 65's buckets: the host step at every --decode-b-buckets context, then each chain arm at its timed contexts
    bx_ok = {}
    for b in a.decode_b:
        bx_ok[b, None] = arm_warmup(f"b{b}", [("decode", b, C) for C in a.decode_b_buckets], None)
        for arm in chain_arms:
            cs = [C for C in a.decode_b_buckets if C in a.chain_buckets]
            if bx_ok[b, None] and cs:
                bx_ok[b, arm] = arm_warmup(f"b{b}.{arm}", [("decode", b, C) for C in cs], arm)
    if hbm is not None:
        row["hbm_warm"] = hbm.take()
    if a.pool_check:  # the opt-in whole-pool check at ready (EngineConfig.decode_pool_check), priced
        prog_("pd: decode pool check")
        try:
            rep = eng.decode_pool_check(log=lambda *x: print(f"[rank {rank}]", *x, flush=True))
            row["pool_check"] = None if rep is None else dict(ok=True, s=rep["s"], rows=rep["rows"], layers={
                n: dict(s=r["s"], fill_s=r["fill_s"], clean_max=r["clean_max"]) for n, r in rep["layers"].items()})
        except Exception as e:  # noqa: BLE001
            rep = getattr(e, "pool_check_report", None) or {}
            row["pool_check"] = dict(ok=False, error=f"{type(e).__name__}: {str(e)[:600]}", s=rep.get("s"),
                                     layers={n: dict(bad_blocks=r["bad_blocks"][:64], bad_chunks=r["bad_chunks"][:64])
                                             for n, r in (rep.get("layers") or {}).items() if r["bad_chunks"]})
            fails.append(f"decode pool check failed: {str(e)[:300]}")
        save()
    row["phase"] = "warm"
    save()
    _barrier()
    res = {}
    own = eng.own
    live_reqs = {}
    _new_req, _rel_req = eng.new_request, eng.release

    def _track_new(*args, **kw_):
        r = _new_req(*args, **kw_)
        live_reqs[id(r)] = r
        return r

    def _track_rel(r):
        live_reqs.pop(id(r), None)
        _rel_req(r)

    eng.new_request, eng.release = _track_new, _track_rel

    def release_all():
        for r in list(live_reqs.values()):
            _track_rel(r)

    # ---- host helpers
    def prefill(reqs, toks, hold_rows=None):
        """Prefill toks[g] into reqs[g] (None: idle group) in chunks of T with the MTP follow token. hold_rows: per
        group absolute positions whose logits to return (this rank's group). Returns {pos: logits}."""
        got = {}
        n = max(len(t) for t in toks if t is not None)
        for s in range(0, n, T):
            items, follow, here = [], [], []
            for g in range(G):
                tg = toks[g]
                if tg is None or s >= len(tg):
                    items.append(None)
                    follow.append(None)
                    continue
                items.append((reqs[g], tg[s:s + T]))
                follow.append(tg[s + T] if s + T < len(tg) else None)
            if hold_rows is not None and toks[own] is not None and s < len(toks[own]):
                here = [p - s for p in hold_rows if s <= p < s + T]
            # every rank of a TP group reads logits together (gloo); groups decide alike (same plan on all groups)
            want = hold_rows is not None and any(s <= p < s + T for p in hold_rows)
            eng.prefill_step(items, follow=follow, hold=(eng.last_layer,) if want else ())
            if want:
                lg = rows_logits(eng, eng.last_env, here, T)
                for p, x in zip(here, lg):
                    got[p + s] = x
        return got

    def tf_verify(reqs, toks, logits=False):
        """One teacher-forced verify step: reqs[g] (None: idle) with tokens toks[g] (L each) at r.seq_len ..;
        accept-all (the request advances by L, its state continues from the last row's slot). Returns this group's
        ids [n_own_reqs * L] (row j predicts position seq_len + j + 1); logits: (ids, full-vocab fp32 logits of those
        rows) from the held last-layer streams (`rows_logits`: the decode path's own margins)."""
        eng._hold = []  # the previous step's ids were read: its input copies are complete (as decode_step)
        live_rows = []
        for g in range(G):
            n = 0
            for r in reqs[g]:
                al_ = eng.state.allocs[g]
                al_.ensure_blocks(r, r.seq_len + L)
                al_.assert_writable(r, r.seq_len, r.seq_len + L)
                n += 1
            live_rows.append(n * L)
        C = eng._ctx_bucket(max(r.seq_len + L for rs in reqs for r in rs))
        rows = [(r, list(t)) for r, t in zip(reqs[own], toks[own])]
        env = eng.run_regions(("decode", L), eng._decode_inputs(rows, B, L, C) |
                              {"moe_live": eng._moe_live(live_rows, B * L, "decode")},
                              hold=(eng.last_layer,) if logits else ())
        ids = eng._group_ids(eng._finish(env, "next_ids", B=B, rows=B * L, C=C))
        lg = rows_logits(eng, env, list(range(len(reqs[own]) * L)), B * L) if logits else None
        for g in range(G):
            for r, t in zip(reqs[g], toks[g]):
                eng.state.allocs[g].advance(r, list(t))
                if len(r.slots) > 1:  # candidate slots (one windowed slot stays put)
                    r.slot = r.slots[L - 1]
                r.g1_acc = L  # G1 / PLE window: all L rows committed
        own_ids = ids[own][:len(reqs[own]) * L]
        return (own_ids, lg) if logits else own_ids

    rs_rec = {}  # plan 106: suite_oracle's logits digests while a --rs-ab flag's suites run

    # ---- S3' / S4: the oracle sequences, identical on all groups
    def suite_oracle():
        prog_("pd: S3'/S4 oracle")
        rows_d, rows_p, agree = [], [], []
        for name, o in pack["oracle"].items():
            n0 = o["n_prompt"] - 1
            graded = list(range(n0, n0 + len(o["want"])))
            ids = o["ids"]
            # prefill path (S3' control)
            rp = [eng.new_request(group=g) for g in range(G)]
            gotp = prefill(rp, [ids] * G, hold_rows=graded)
            for r in rp:
                eng.release(r)
            # decode path: prompt[:n0] prefilled, then verify steps teacher-forced from position n0
            rd = [eng.new_request(group=g) for g in range(G)]
            prefill(rd, [ids[:n0]] * G)
            dec, dmar = {}, {}
            p = n0
            last = n0 + len(o["want"])
            while p < last:
                tk = [ids[min(p + j, len(ids) - 1)] for j in range(L)]
                y, lg = tf_verify([[rd[g]] for g in range(G)], [[tk] for _ in range(G)], logits=True)
                if rs_rec.get("dig") is not None:  # plan 106: this group's verify logits, bit for bit
                    rs_rec["dig"].append(raw_digest(lg) if hasattr(lg, "contiguous") else
                                         hashlib.sha256(json.dumps(lg, default=float).encode()).hexdigest()[:16])
                    if hasattr(lg, "contiguous"):  # plan 165: nonfinite verify logits, counted per flag
                        nf_ = int((~torch.isfinite(lg.detach().cpu())).sum())
                        rs_rec["nonfinite"] = rs_rec.get("nonfinite", 0) + nf_
                _, mg = top2(lg)
                for j in range(L):
                    if p + j < last:
                        dec[p + j] = y[j]
                        dmar[p + j] = float(mg[j])
                p += L
            for r in rd:
                eng.release(r)
            for i, pp in enumerate(graded):
                t1, m = top2(gotp[pp])
                rows_p.append(dict(name=name, i=i, want=o["want"][i], got=int(t1), margin=o["margins"][i],
                                   own_margin=float(m)))
                rows_d.append(dict(name=name, i=i, want=o["want"][i], got=int(dec[pp]), margin=o["margins"][i],
                                   dec_margin=dmar[pp], prefill_top1=int(t1), prefill_margin=float(m)))
                agree.append(int(dec[pp]) == int(t1))
        # every group graded (identical prompts on all groups): each rank's rows of its own group
        allr = [None] * world
        dist.all_gather_object(allr, dict(d=rows_d, p=rows_p))
        per = [allr[g * TP] for g in range(G)]
        ids_g = [[x["got"] for x in pg["d"]] for pg in per]
        differ = []
        for i in range(len(ids_g[0])):
            if len({ig[i] for ig in ids_g}) > 1:
                x0 = per[0]["d"][i]
                mg = [round(pg["d"][i]["dec_margin"], 3) for pg in per]
                differ.append(dict(name=x0["name"], i=x0["i"], ids=[ig[i] for ig in ids_g], dec_margins=mg,
                                   max_margin=max(mg), want=x0["want"], oracle_margin=x0["margin"],
                                   prefill_margins=[round(pg["p"][i]["own_margin"], 3) for pg in per]))
        res["oracle"] = dict(
            decode=grade(rows_d), prefill=grade(rows_p),
            per_group=[dict(decode=grade(pg["d"]), prefill=grade(pg["p"]),
                            decode_vs_prefill_top1=sum(x["got"] == x["prefill_top1"] for x in pg["d"]) /
                            max(len(pg["d"]), 1)) for pg in per],
            decode_vs_prefill_top1=sum(agree) / max(len(agree), 1),
            disagreements=[dict(name=x["name"], i=x["i"], decode=x["got"], prefill=x["prefill_top1"],
                                prefill_margin=round(x["prefill_margin"], 3), dec_margin=round(x["dec_margin"], 3),
                                oracle_margin=x["margin"], want=x["want"])
                           for x in rows_d if x["got"] != x["prefill_top1"]][:40],
            groups_identical=not differ, groups_differ_positions=len(differ),
            groups_differ=differ[:64],
            groups_differ_strong=sum(d["max_margin"] >= STRONG_M for d in differ))
        if rank == 0:
            log("S4 " + json.dumps(dict(decode=[x["decode"] for x in res["oracle"]["per_group"]],
                                        agree=res["oracle"]["decode_vs_prefill_top1"],
                                        groups_differ=len(differ),
                                        groups_differ_strong=res["oracle"]["groups_differ_strong"])))
        _barrier()

    # ---- decode loop (MTP, host acceptance)
    def decode_run(reqs, n_tokens, sampled=False, seed=0, on_step=None, max_steps=None, bsz=None):
        """decode_step until every request emitted n_tokens (or max_steps). Returns per group per request the emitted
        ids and the step count; AL counters from eng.stats. bsz: the decode bucket (default the smallest that holds
        the live requests)."""
        emitted = [[[] for _ in reqs[g]] for g in range(G)]
        a0, v0 = eng.stats["accepted"], eng.stats["verify_rows"]
        steps = 0
        while min((len(e) for eg in emitted for e in eg), default=n_tokens) < n_tokens:
            samp = None
            if sampled:
                samp = [[[SAMP + (uniform(seed, f"{g}.{b}", r.seq_len + j),) for j in range(L)]
                         for b, r in enumerate(reqs[g])]
                        for g in range(G)]
            outs = eng.decode_step(reqs, B=bsz or decode_bucket(ecfg.decode_buckets, max(len(r) for r in reqs)),
                                   sampling=samp)
            for g in range(G):
                for b, o in enumerate(outs[g]):
                    emitted[g][b] += o
            steps += 1
            if on_step is not None:
                on_step(outs)
            if max_steps and steps >= max_steps:
                break
        acc, ver = eng.stats["accepted"] - a0, eng.stats["verify_rows"] - v0
        return emitted, steps, 1.0 + acc / max(ver, 1)

    def start(reqs_toks):
        """New requests: per group a list of prompts -> per group the requests, prefilled (one request per group per
        prefill step), with next_tok and drafts set."""
        reqs = [[eng.new_request(group=g) for _ in reqs_toks[g]] for g in range(G)]
        for i in range(max(len(x) for x in reqs_toks)):
            prefill([reqs[g][i] if i < len(reqs[g]) else None for g in range(G)],
                    [reqs_toks[g][i] if i < len(reqs_toks[g]) else None for g in range(G)])
        return reqs

    def suite_al():
        """AL on plan 51's natural control (the 6 coding questions, thinking on: `pack["al"]`, graded) and on the
        oracle prompts (job 1's AL prompts, `al_oracle`: report only)."""
        prog_("pd: AL")
        for key, prompts, n_tok in (("al", pack["al"], a.al_tokens), ("al_oracle", pack["al_oracle"], 256)):
            out_al = {}
            for mode in ("sampled", "greedy"):
                reqs = start([prompts[4 * g:4 * g + 4] for g in range(G)])
                em, steps, al = decode_run(reqs, n_tok, sampled=mode == "sampled", seed=56)
                out_al[mode] = dict(al=al, steps=steps, tokens=n_tok, ids_head=em[own][0][:24])
                for rs in reqs:
                    for r in rs:
                        eng.release(r)
            res[key] = out_al
            if rank == 0:
                log(f"{key} " + json.dumps({k: round(v["al"], 3) for k, v in out_al.items()}))
            _barrier()

    def suite_mtp():
        """The MTP protocol self-test (decode_pd.mtp_self_test: forced acceptance and the short first verify against
        exact acceptance); a failure is kill line 1 (a self-test)."""
        prog_("pd: MTP protocol self-test")
        try:
            res["mtp_self_test"] = DP.mtp_self_test(eng, B=B, log=lambda m: log(m) if rank == 0 else None)
        except RuntimeError as e:
            res["mtp_self_test"] = getattr(e, "self_test_report", None) or dict(passed=False, problems=[str(e)[:500]])
            raise
        finally:
            _barrier()

    def suite_numerics():
        """--numerics-probe (report only): decode_pd.numerics_probe, the decode path's teacher-forced logits against
        the prefill path's across batch compositions and MTP modes (exact / all / rej / rej_good)."""
        if not a.numerics_probe:
            return
        prog_("pd: decode numerics probe")
        try:
            res["numerics_probe"] = DP.numerics_probe(eng, B=B, log=lambda m: log(m) if rank == 0 else None)
        finally:
            _barrier()

    # ---- D1 / D2
    fill_kv = rt.compile(qsa_sh._pool_rows)

    def _dirty_slot(pools: dict, slot):
        for i, p in enumerate(pools.values()):
            n = p[0].numel()
            c = torch.arange(n, dtype=torch.float32, device=p.device)
            v = torch.remainder(c * 37.0 + slot.to(torch.float32) * 101.0 + float(i) * 13.0, 251.0) / 251.0 - 0.5
            p[slot] = v.view(1, *p.shape[1:]).to(p.dtype)
        return slot + 0

    dirty_slot = rt.compile(_dirty_slot)

    def fill_pools(zero: bool):
        """No request live: every QSA pool row of every block but NULL (block 0) zero or garbage (`_pool_rows`), and
        every state slot zero (the engine's reset) or garbage."""
        assert not live_reqs, len(live_reqs)
        n = 0
        last = None
        for k, c in eng.state.pools.items():
            if not k.startswith("qsa_cache."):
                continue
            for name, salt in (("k", 1.0), ("v", 2.0), ("raw", 3.0), ("comp", 4.0), ("comp_slot", 5.0)):
                if name not in c:
                    continue
                t = c[name]
                sd = torch.tensor([salt + 0.37 * n], dtype=torch.float32).to(dev)
                for r0 in range(t.shape[1], t.shape[0] * t.shape[1], qsa_sh.FILL_ROWS):
                    last = fill_kv(t, torch.tensor([r0], dtype=torch.int64).to(dev), sd, zero, False)
                    n += 1
                    if n % qsa_sh.FILL_WAIT == 0:
                        last.reshape(-1)[:1].cpu()
        if last is not None:
            last.reshape(-1)[:1].cpu()
        if zero:  # the engine's reset graph at its compiled shape (slots_per_request indices per launch)
            n_s = ecfg.slots_per_request
            for i in range(0, ecfg.num_slots, n_s):
                ch = list(range(i, min(i + n_s, ecfg.num_slots)))
                o = eng._reset(eng._slot_pools, eng._h2d(torch.tensor(ch + ch[-1:] * (n_s - len(ch)),
                                                                       dtype=torch.int64)))
            rt.wait(o)
        else:
            for s in range(ecfg.num_slots):
                o = dirty_slot(eng._slot_pools, eng._h2d(torch.tensor([s], dtype=torch.int64)))
                if s % qsa_sh.FILL_WAIT == 0:
                    rt.wait(o)
            rt.wait(o)

    def dd_pass(n_live: int):
        """Greedy decoding of the D1/D2 prompts (n_live per group) -> per step: per group per request (ids, drafts)
        and the digest of this group's live verify rows' final streams."""
        reqs = start([pack["dd"][g][:n_live] for g in range(G)])
        trace = []
        orig = eng.run_regions

        def rr(key, inputs, keep=False, hold=()):
            env = orig(key, inputs, keep=keep, hold=hold)
            if key[0] == "decode":
                trace.append(("streams", digest(env[eng.last_layer].cpu()[:n_live * L])))
            return env

        eng.run_regions = rr
        try:
            def on_step(outs):
                trace.append(("ids", [[list(o) for o in og] for og in outs],
                              [[list(r.drafts) for r in rs] for rs in reqs]))

            decode_run(reqs, a.dd_tokens, on_step=on_step)
        finally:
            eng.run_regions = orig
        for rs in reqs:
            for r in rs:
                eng.release(r)
        return trace

    dd_ref = {}  # the host D1 full pass's per-step ids and drafts (the chain D1/D2's reference)

    def first_diff(x, y):
        for i, (u, v) in enumerate(zip(x, y)):
            if u != v:
                return i, str(u)[:200], str(v)[:200]
        return None if len(x) == len(y) else (min(len(x), len(y)), "len", "len")

    def suite_dd():
        prog_("pd: D1/D2")
        traces = {}
        nb = a.dd_b or B  # --dd-b: the full passes at another warmed bucket (B16: 16 live requests per group)
        if nb != B and not bx_ok.get((nb, None)):
            raise RuntimeError(f"--dd-b {nb}: the B{nb} warm-up failed")
        res["dd_b"] = nb
        for arm, zero in (("D1", True), ("D2", False)):
            release_all()
            fill_pools(zero)
            for p in range(2):
                traces[f"{arm}.full.{p}"] = dd_pass(nb)
            traces[f"{arm}.ragged"] = dd_pass(5)
        full = [k for k in traces if ".full." in k]
        rag = [k for k in traces if k.endswith("ragged")]
        dd_ref["D1"] = [x for x in traces["D1.full.0"] if x[0] == "ids"]
        diffs = {}
        for keys in (full, rag):
            for k in keys[1:]:
                d = first_diff(traces[keys[0]], traces[k])
                if d is not None:
                    diffs[f"{keys[0]} vs {k}"] = d
        allr = [None] * world
        dist.all_gather_object(allr, diffs)
        res["dd"] = dict(equal=not any(allr), diffs={r: d for r, d in enumerate(allr) if d},
                         steps={k: sum(1 for x in v if x[0] == "ids") for k, v in traces.items()})
        if rank == 0:
            log("D1D2 " + json.dumps(dict(equal=res["dd"]["equal"], steps=res["dd"]["steps"])))
        release_all()
        fill_pools(True)
        _barrier()

    def suite_chain():
        """Job 2's device chain against the host step (both on this engine, same requests): per arm the MTP
        protocol self-test through the chain, then bitwise ids equality on plan 51's coding prompts (greedy,
        sampled) and the oracle prompts (greedy), then a chain D1/D2 (zeroed vs garbage pools) against each other
        and against the host D1's ids and drafts. Every rank sees every group's ids, so ranks decide alike."""
        if not chain_arms:
            return
        prog_("pd: chain suites (host references)")
        cases = (("al", "greedy", pack["al"]), ("al", "sampled", pack["al"]), ("oracle", "greedy", pack["al_oracle"]))

        def run_case(mode, prompts):
            reqs = start([prompts[4 * g:4 * g + 4] for g in range(G)])
            em, steps, al = decode_run(reqs, a.eq_tokens, sampled=mode == "sampled", seed=56)
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            return em, steps, al

        ref = {f"{p}.{m}": run_case(m, pr) for p, m, pr in cases}
        out_c = {}
        for arm in chain_arms:
            prog_(f"pd: chain suites {arm}")
            r_ = {}
            ecfg.decode_chain = arm
            try:
                try:
                    r_["mtp_self_test"] = DP.mtp_self_test(eng, B=B, log=lambda m: log(f"[chain {arm}] {m}")
                                                           if rank == 0 else None)
                except RuntimeError as e:
                    r_["mtp_self_test"] = (getattr(e, "self_test_report", None)
                                           or dict(passed=False, problems=[str(e)[:500]]))
                for p, m, pr in cases:
                    em, steps, al = run_case(m, pr)
                    e0, s0, a0 = ref[f"{p}.{m}"]
                    fd = [(g, b, first_diff(e0[g][b], em[g][b])) for g in range(G) for b in range(len(em[g]))
                          if em[g][b] != e0[g][b]]
                    r_[f"{p}.{m}"] = dict(equal=not fd, steps=steps, steps_host=s0, al=al, al_host=a0,
                                          first_diffs=fd[:4])
                release_all()
                tr = {}
                for arm_dd, zero in (("D1", True), ("D2", False)):
                    fill_pools(zero)
                    tr[arm_dd] = [x for x in dd_pass(B) if x[0] == "ids"]
                    release_all()
                r_["dd"] = dict(d1_vs_d2=first_diff(tr["D1"], tr["D2"]),
                                vs_host_d1=first_diff(dd_ref.get("D1", []), tr["D1"]) if dd_ref else "no host D1",
                                steps=len(tr["D1"]))
                r_["dd"]["equal"] = r_["dd"]["d1_vs_d2"] is None and r_["dd"]["vs_host_d1"] is None
            except Exception as e:  # noqa: BLE001 - the arm failed (every rank alike): record, go on
                import traceback

                r_["error"] = f"{type(e).__name__}: {str(e)[:500]}"
                r_["where"] = traceback.format_exc()[-1200:]
                release_all()
            finally:
                ecfg.decode_chain = None
            r_["passed"] = (not r_.get("error") and bool((r_.get("mtp_self_test") or {}).get("passed"))
                            and all(r_.get(f"{p}.{m}", {}).get("equal") for p, m, _ in cases)
                            and bool((r_.get("dd") or {}).get("equal")))
            out_c[arm] = r_
            if rank == 0:
                log(f"chain {arm} " + json.dumps({k: (v.get("equal") if isinstance(v, dict) and "equal" in v
                                                      else v.get("passed") if isinstance(v, dict) else v)
                                                  for k, v in r_.items() if k != "where"}, default=str))
            _barrier()
        allr = [None] * world
        dist.all_gather_object(allr, {k: v["passed"] for k, v in out_c.items()})
        res["chain"] = dict(arms=out_c, ref={k: dict(steps=v[1], al=v[2]) for k, v in ref.items()},
                            ranks_agree=all(x == allr[0] for x in allr), eq_tokens=a.eq_tokens)
        fill_pools(True)
        _barrier()

    def suite_passkey():
        prog_("pd: passkeys")
        toks = [pack["passkeys"]["65536" if g < 4 else "131072"] for g in range(G)]
        reqs = [eng.new_request(group=g) for g in range(G)]
        prefill(reqs, toks)
        em, steps, _ = decode_run([[r] for r in reqs], a.passkey_tokens)
        allr = [None] * world
        dist.all_gather_object(allr, em[own][0])
        res["passkey"] = {str(g): dict(ctx=65536 if g < 4 else 131072, ids=allr[g * TP]) for g in range(G)}
        for r in reqs:
            eng.release(r)
        _barrier()

    suites = [(n, f) for n, f in (("mtp", suite_mtp), ("numerics", suite_numerics), ("oracle", suite_oracle),
                                  ("al", suite_al), ("dd", suite_dd), ("chain", suite_chain),
                                  ("passkey", suite_passkey)) if n in a.suites]  # --suites
    row["suites_run"] = [n for n, _ in suites]
    row["distinct_forks"] = bool(getattr(a, "distinct_forks", False))
    for name, fn in suites:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - a suite that raises is a failed suite; timing still runs
            import traceback

            res[f"{name}_error"] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                        where=traceback.format_exc()[-1500:])
            fails.append(f"suite {name} raised: {type(e).__name__}: {str(e)[:200]}")
            log(f"SUITE_ERROR {name} {type(e).__name__}: {str(e)[:300]}")
            release_all()
            _barrier()
        if rank == 0:
            (out / "pd_suites.json").write_text(json.dumps(res, default=str))

    if (res.get("dd") or {}).get("equal") is False and not a.time_after_dd_fail:
        # kill line 3 (plan 56): stop timing, localize the region with plan 49's harness
        row.update(timing_skipped="kill line 3: D1 != D2", fails=fails, phase="done")
        if hbm is not None:
            row["hbm_suites"] = hbm.take()
            row["hbm_peak_bytes"] = max(row.get(k, (0,))[0] for k in ("hbm_constructed", "hbm_warm", "hbm_suites"))
        save()
        _barrier()
        prog_("pd: done (timing skipped: D1 != D2)")
        return

    # ---- plan 106 (--rs-ab): the suites per qsa_front_split flag (built and warmed with 1: its suites
    # first, then 0's after the switch), compared across the flags bit for bit: the oracle's verify logits (every
    # teacher-forced step, this rank's group) and the host step's ids on the chain suite's cases (al greedy / sampled,
    # oracle greedy; --eq-tokens) at the main B (the timing's verify rows, R = B x L)
    rs_arm = chain_arms[0] if (a.rs_ab and chain_arms) else None
    rs_cs = list(a.chain_buckets)
    rs_state = dict(flag=1 if a.rs_ab else None, n=0)
    rs_row = row.setdefault("rs_ab", {}) if a.rs_ab else {}

    rs_store = {}  # flag -> its chain stage lists, compiled regions, release schedules and templates (the host
    # step's are dropped at a switch: the timing runs the chain; HBM holds one host step at a time)

    def _rs_entries():
        from merlin.serving.qwen3_8_flash_next.neuron.engine import program as PROG

        def dec(key):
            return key[0] == PROG.CHAIN_PHASE
        return dict(stages={k: v for k, v in eng._stages.items() if dec(k)},
                    regions={k: v for k, v in eng._region_cache.items() if dec(k[1])},
                    release={k: v for k, v in eng._release.items() if dec(k[1])},
                    templates={k: v for k, v in eng._templates.items() if dec(k[1])})

    def _rs_front_reads():
        """Evidence of the flag in the built programs: the verify fronts (host step and chain) that read tp_rank;
        --v2g-ab: the v2g served pair the next traces launch, and the direct-AOT compiles so far."""
        if v2g_pairs is not None:
            from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

            da = eng.direct_aot_stats() if hasattr(eng, "direct_aot_stats") else None
            return dict(v2g=V2G.selection(), compiles=(da or {}).get("compiles"))
        if rowsel:  # plan 165: the field and the MoE row gathers' slice input in the host step and the chain
            return rowsel_reads(eng, L)
        from merlin.serving.qwen3_8_flash_next.neuron.engine import program as PROG

        n_rs = {}
        for key in (("decode", L), (PROG.CHAIN_PHASE, L)):
            st_ = eng._stages.get(key) or ()
            fr = [x for x in st_ if str(x.name).endswith(".qsa_front")]
            n_rs[key[0]] = [sum("tp_rank" in x.reads for x in fr), len(fr)]
        return n_rs

    def rs_switch(f, host=False):
        """qsa_front_split "rank" (f 1) / "off" (f 0) for the decode-like forwards: the current flag's stage lists
        and compiled regions are kept (no recompile when it comes back); f's kept ones restored, else built (the
        program builder reads the impl) and warmed: the host step at 16k (host) and the --rs-ab chain shapes.
        Returns whether every warm-up passed on every rank."""
        import gc

        rs_store[rs_state["flag"]] = _rs_entries()
        if v2g_pairs is not None:  # plan 127: the pair the decode programs built from here on launch
            from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

            V2G.select(*v2g_pairs[f])
        elif rowsel:  # plan 165: the slice the decode-like programs built from here on take
            ecfg.row_select = rs_modes[f]
        else:
            eng.ecfg.impls["qsa_front_split"] = "rank" if f else "off"
        _drop_decode_regions(eng)
        gc.collect()
        rs_state.update(flag=f, n=rs_state["n"] + 1)
        kept = rs_store.pop(f, None)
        ok = True
        if kept is not None:
            eng._stages.update(kept["stages"])
            eng._region_cache.update(kept["regions"])
            eng._release.update(kept["release"])
            eng._templates.update(kept["templates"])
        else:
            if host:
                ok = arm_warmup(f"rs{rs_state['n']}_f{f}_host", [("decode", B, 16384)], None) and ok
            if rs_arm is not None:
                h0 = _hbm_total(hbm) if rowsel else None
                n0 = _neffs(core) if h0 is not None else None
                ok = arm_warmup(f"rs{rs_state['n']}_f{f}_chain", [("decode", b, C) for C in rs_cs for b in rs_bs],
                                rs_arm) and ok
                h1 = _hbm_total(hbm) if h0 is not None and ok else None
                if h1 is not None:  # plan 165: what flag f's first build adds (the other flag's set kept): the size
                    # rowsel_hbm checks the drop of both sets against
                    row["rowsel_ab"]["hbm"].setdefault(f"switch{f}", dict(before=h0, after=h1, chain_bytes=h1 - h0,
                                                                          neffs=[n0, _neffs(core)]))
        rs_row.setdefault("switches", []).append(dict(flag=f, ok=ok, restored=kept is not None,
                                                      t_s=round(time.time() - a.t_start, 1),
                                                      front_reads_tp_rank=_rs_front_reads()))
        save()
        return ok

    rs_cases = (("al", "greedy", "al"), ("al", "sampled", "al"), ("oracle", "greedy", "al_oracle"))

    def rs_suites(f):
        """The current flag's suites: (summary, per case the emitted ids of every group)."""
        prog_(f"pd: rs suites (flag {f})")
        out_s, ids = dict(flag=f), {}
        rs_rec["dig"] = []
        rs_rec["nonfinite"] = 0
        try:
            suite_oracle()
            o = res.pop("oracle", None) or {}
            out_s["oracle"] = {k: o.get(k) for k in ("decode", "prefill", "decode_vs_prefill_top1", "groups_identical",
                                                     "groups_differ_positions", "groups_differ_strong")}
            out_s["oracle_logits"] = list(rs_rec["dig"])
            out_s["oracle_nonfinite"] = rs_rec["nonfinite"]
        except Exception as e:  # noqa: BLE001 - recorded: a missing comparison is not a pass
            out_s["oracle_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            release_all()
            _barrier()
        finally:
            rs_rec["dig"] = None
        for p_, m_, pk in rs_cases:
            k = f"{p_}.{m_}"
            try:
                reqs = start([pack[pk][4 * g:4 * g + 4] for g in range(G)])
                em, steps, al_ = decode_run(reqs, a.eq_tokens, sampled=m_ == "sampled", seed=56, bsz=B)
                release_all()
                ids[k] = em
                out_s[k] = dict(steps=steps, al=al_, ids_digest=ids_digest(em))
            except Exception as e:  # noqa: BLE001
                out_s[k] = dict(error=f"{type(e).__name__}: {str(e)[:400]}")
                release_all()
            _barrier()
        return out_s, ids

    if rs_arm is not None:
        rs_row["built_flag1"] = _rs_front_reads()
        try:
            s1_, i1_ = rs_suites(1)
            s0_, i0_ = (rs_suites(0) if rs_switch(0, host=True) else (None, None))
            cmp = {}
            if s0_ is not None:
                l0, l1 = s0_.get("oracle_logits") or [], s1_.get("oracle_logits") or []
                cmp["oracle_logits"] = dict(equal=bool(l0) and l0 == l1, steps=[len(l0), len(l1)],
                                            first_diff=first_diff(l0, l1))
                for p_, m_, _ in rs_cases:
                    k = f"{p_}.{m_}"
                    e0, e1 = i0_.get(k), i1_.get(k)
                    if e0 is None or e1 is None:
                        cmp[k] = dict(equal=None, why="a flag's run raised")
                        continue
                    fd = [(g, b_, first_diff(e0[g][b_], e1[g][b_])) for g in range(G) for b_ in range(len(e0[g]))
                          if e0[g][b_] != e1[g][b_]]
                    cmp[k] = dict(equal=not fd, first_diffs=fd[:4])
            allr = [None] * world
            dist.all_gather_object(allr, {k: v.get("equal") for k, v in cmp.items()})
            rs_row["suites"] = dict(flag1=s1_ | {"oracle_logits": len(s1_.get("oracle_logits") or [])},
                                    flag0=(s0_ | {"oracle_logits": len(s0_.get("oracle_logits") or [])})
                                    if s0_ is not None else None,
                                    cmp=cmp, ranks_cmp=allr,
                                    equal=bool(cmp) and all(all(v is True for v in x.values()) for x in allr))
            log(f"rs suites: flag 1 vs 0 bit for bit: {rs_row['suites']['equal']} "
                + json.dumps({k: v.get("equal") for k, v in cmp.items()}))
        except Exception as e:  # noqa: BLE001
            import traceback

            rs_row["suites_error"] = dict(error=f"{type(e).__name__}: {str(e)[:500]}",
                                          where=traceback.format_exc()[-1500:])
            fails.append(f"rs suites raised: {type(e).__name__}: {str(e)[:200]}")
            release_all()
        save()
        _barrier()
        if rs_state["flag"] != 0:  # the flag-0 switch failed: the timing starts from flag 0 anyway
            rs_switch(0, host=False)
    elif a.rs_ab:
        rs_row["error"] = "no chain arm warmed (the --rs-ab arms time the first --chain arm)"
        fails.append(rs_row["error"])

    # ---- sessions (one per chip to 130,048 tokens) with snapshots at the bucket depths
    prog_("pd: sessions")
    t0 = time.time()
    sess = [eng.new_request(group=g) for g in range(G)]
    snaps = {}
    depth_max = max(DEPTHS[C] for C in a.buckets)
    d2 = sorted(DEPTHS[C] for C in a.buckets)[-2] if len(a.buckets) > 1 else depth_max
    dropped = []
    for s in range(0, depth_max, T):
        if a.big_after_s and s >= d2:  # --big-after-s: past the second-largest bucket's snapshot, a late job drops
            # the largest bucket (every rank alike) so the others are still timed and saved before --deadline-s
            allr = [None] * world
            dist.all_gather_object(allr, time.time() - a.t_start > a.big_after_s)
            if any(allr):
                dropped = [C for C in a.buckets if DEPTHS[C] > s]
                break
        items = [(sess[g], pack["sessions"][g][s:s + T]) for g in range(G)]
        follow = [pack["sessions"][g][s + T] for g in range(G)]
        eng.prefill_step(items, follow=follow)
        d = s + T
        for C, dp in DEPTHS.items():
            if d == dp and C in a.buckets:
                snaps[dp] = [eng.snapshot(sess[g]) for g in range(G)]
    row["session_build_s"] = round(time.time() - t0, 1)
    row["dropped_buckets"] = dropped
    save()
    _barrier()

    from types import SimpleNamespace

    def forks(depths_per_row):
        """len(depths_per_row) requests per group forking the session at the given snapshot depths, each primed by a
        32-token chunk (sets next_tok and drafts)."""
        reqs = [[] for _ in range(G)]
        for d in depths_per_row:
            for g in range(G):
                pre = SimpleNamespace(depth=d, blocks=list(sess[g].blocks[:d // 32]), slot=snaps[d][g],
                                      ngram_ctx=pack["sessions"][g][d - 2:d])
                reqs[g].append(eng.new_request(group=g, prefix=pre))
        for i, d in enumerate(depths_per_row):
            # --distinct-forks: fork i of a depth primed by its own chunk (distinct verify rows per request)
            k = sum(1 for x in depths_per_row[:i] if x == d)
            prefill([reqs[g][i] for g in range(G)],
                    [fork_chunk(pack["sessions"][g], d, k, a.distinct_forks) for g in range(G)])
        return reqs

    timing, profs = {}, {}
    prof_root = Path(fresh_tmp(f"pddprof_r{rank}_"))

    def timed(key, reqs, steps, warm, profile=True, bsz=None):
        bsz = bsz or B
        timing_ = dict(wall_ms=[], fwd=[])
        ids_dig = timing_.setdefault("ids_digest", []) if a.rs_ab else None
        orig_rr, orig_fin = eng.run_regions, eng._finish
        rec_fwd = []

        def rr(k, inputs, keep=False, hold=(), **kw):
            t = time.monotonic_ns()
            env = orig_rr(k, inputs, keep=keep, hold=hold, **kw)
            rec_fwd.append((k[0], t, time.monotonic_ns(), eng._fwd["n_regions"]))
            return env

        rr._is_engine_run_regions = True

        def fin(env, name, **shape):
            t = time.monotonic_ns()
            x = orig_fin(env, name, **shape)
            rec_fwd.append(("sync", t, time.monotonic_ns(), 0))
            return x

        use_la = bool(getattr(a, "lookahead", False) and ecfg.decode_chain)
        if use_la:
            # Mirror served P/D admission (pd_decode_sched.py:608/631), which reserves each request's output blocks
            # upfront so r.blocks stays fixed across steady-state decode steps (100% prep_hit, ~95%+ prep_cache_hit).
            reserve_extra = (warm + steps + 4) * L + max(L, 2 * ecfg.mtp_k)
            for g, rs in enumerate(reqs):
                al = eng.state.allocs[g]
                for r in rs:
                    c_lim = eng._ctx_bucket(r.seq_len + L)
                    al.ensure_blocks(r, min(c_lim, r.seq_len + reserve_extra))
            for _ in range(warm):
                p0 = eng.decode_prepare(reqs, B=bsz)
                h0 = eng.decode_launch(reqs, prep=p0, B=bsz)
                eng.decode_complete(h0)
        else:
            for _ in range(warm):
                eng.decode_step(reqs, B=bsz)
        eng.run_regions, eng._finish = rr, fin
        prof = None
        root = prof_root / key
        da0 = eng.direct_aot_stats() if hasattr(eng, "direct_aot_stats") else None
        if profile:
            root.mkdir()
            prof = torch.classes.neuron.Runtime()
            prof.start_profiling(str(root), ["system_profile"], [0], None, None)
        n0 = eng.launches
        prog_.rec = [] if profile else None
        try:
            if use_la:
                la0 = dict(getattr(eng, "lookahead_stats", None) or {})
                prep = eng.decode_prepare(reqs, B=bsz)  # prepared ahead before timed step 0 (as served)
                t = time.monotonic_ns()
                rec_fwd.clear()
                h = eng.decode_launch(reqs, prep=prep, B=bsz)
                for si in range(steps):
                    if si + 1 < steps:
                        prep_next = eng.decode_prepare(reqs, B=bsz, pending={id(r) for rs in reqs for r in rs})
                    outs = eng.decode_complete(h)
                    t_done = time.monotonic_ns()
                    if a.rs_ab:
                        ids_dig.append(ids_digest(outs))
                    timing_["wall_ms"].append((t_done - t) / 1e6)
                    timing_["fwd"].append([(k, (b - t) / 1e6, (e - t) / 1e6, n) for k, b, e, n in rec_fwd])
                    if si + 1 < steps:
                        t = t_done
                        rec_fwd.clear()
                        h = eng.decode_launch(reqs, prep=prep_next, B=bsz)
                la1 = getattr(eng, "lookahead_stats", None) or {}
                timing_["lookahead"] = {k: la1.get(k, 0) - la0.get(k, 0) for k in la1}
            else:
                for _ in range(steps):
                    rec_fwd.clear()
                    t = time.monotonic_ns()
                    outs = eng.decode_step(reqs, B=bsz)
                    timing_["wall_ms"].append((time.monotonic_ns() - t) / 1e6)
                    if a.rs_ab:
                        ids_dig.append(ids_digest(outs))
                    timing_["fwd"].append([(k, (b - t) / 1e6, (e - t) / 1e6, n) for k, b, e, n in rec_fwd])
        finally:
            eng.run_regions, eng._finish = orig_rr, orig_fin
            if prof is not None:
                prof.stop_profiling()
        launches = eng.launches - n0
        da1 = eng.direct_aot_stats() if hasattr(eng, "direct_aot_stats") else None
        da_delta = _direct_aot_delta(da0, da1)
        if da_delta is not None:
            timing_["direct_aot"] = da_delta
        rec, prog_.rec = prog_.rec, None
        timing[key] = timing_
        if profile:
            profs[key] = dict(root=str(root), launches=launches, rec=rec, reps=steps)

    def timed_arm(key, n, arm=None):
        """Job 2 arms: fresh forks (n per group) of bucket key's snapshot, timed with ecfg.decode_chain = arm; a
        failure (every rank alike: the chain's ids are world-gathered) is recorded and the next arm runs."""
        C = int(key.split(".")[0])
        prog_(f"pd: timing {key}")
        ecfg.decode_chain = arm
        try:
            reqs = forks([DEPTHS[C]] * n)
            timed(key, reqs, a.steps, a.warm_steps, bsz=n)
        except Exception as e:  # noqa: BLE001
            import traceback

            res.setdefault("timing_arm_errors", {})[key] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                                                where=traceback.format_exc()[-1200:])
            fails.append(f"timing {key} raised: {type(e).__name__}: {str(e)[:200]}")
        finally:
            ecfg.decode_chain = None
            release_all_but(sess)
        _barrier()

    def release_all_but(keep):
        for r in list(live_reqs.values()):
            if all(r is not k for k in keep):
                _track_rel(r)

    def rs_go(what):
        """Every rank alike: whether the job is before --rs-arm-after-s (else `what` is skipped and recorded)."""
        allr_ = [None] * world
        dist.all_gather_object(allr_, time.time() - a.t_start < a.rs_arm_after_s)
        if not all(allr_):
            rs_row.setdefault("skipped", []).append(f"{what}: past --rs-arm-after-s")
        return all(allr_)

    def rs_time(f, sfx, arm):
        from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

        for C in rs_cs:
            if C in dropped:
                continue
            for b in rs_bs:
                k = f"{C}{'' if b == B else f'.b{b}'}.rs{f}{sfx}.{arm}"
                timed_arm(k, b, arm)
                p = profs.get(k)
                if p is not None and "executions" not in p:  # exported now: a deadline keeps what was timed
                    try:
                        p["executions"] = export_executions(p["root"])
                    except Exception as e:  # noqa: BLE001
                        p["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        row.update(timing=timing, profiles=profs, fails=fails)
        save()

    def rs_timing():
        """plan 106: the --rs-ab arms in order (flag f; a flag's second arm "b"), each the first --chain arm at
        --chain-buckets at the main B then --rs-b: <C>.rs<f>[b].<arm>, <C>.b<n>.rs<f>[b].<arm>. An arm started past
        --rs-arm-after-s is skipped (every rank alike)."""
        seen = {}
        for i, f in enumerate(a.rs_ab):
            if not rs_go(f"arm {i} (flag {f})"):
                continue
            if rs_state["flag"] != f and not rs_switch(f):
                rs_row.setdefault("skipped", []).append(f"arm {i} (flag {f}): warm-up failed")
                continue
            sfx = "b" * seen.get(f, 0)
            seen[f] = seen.get(f, 0) + 1
            rs_time(f, sfx, rs_arm)

    def rowsel_hbm():
        """plan 165: HBM at ready per flag, after the timed arms. Both chain sets (the engine's, rs_store's) are
        dropped; when that freed at least half of what flag 0's first build added on every rank (else a fresh build
        would stack another set: skipped, recorded), each flag's chain is built fresh alone at the --rs-ab shapes and
        dropped, flag 0 then flag 1: the device bytes and NEFFs each build adds."""
        import gc

        rec = row["rowsel_ab"]["hbm"]
        if not rs_go("rowsel HBM", a.deadline_s - 900):
            rec["skipped"] = "past --deadline-s - 900 s"
            return
        prog_("pd: rowsel HBM")
        rec.update(both=_hbm_total(hbm), neffs_both=_neffs(core))
        rs_store.clear()
        _drop_decode_regions(eng)
        gc.collect()
        rec.update(none=_hbm_total(hbm), neffs_none=_neffs(core))
        first = (rec.get("switch0") or {}).get("chain_bytes")
        freed = None if None in (rec["both"], rec["none"]) else rec["both"] - rec["none"]
        allr = [None] * world
        dist.all_gather_object(allr, bool(first and freed is not None and freed >= 0.5 * first))
        if not all(allr):  # every rank alike
            rec["skipped"] = (f"dropping both chain sets freed {freed} B here (flag 0's first build added {first}); "
                              f"ranks that freed: {sum(map(bool, allr))} of {world}")
            save()
            return
        for f in (0, 1):
            ecfg.row_select = rs_modes[f]
            h0, n0 = _hbm_total(hbm), _neffs(core)
            ok = arm_warmup(f"rowsel_hbm_f{f}", [("decode", b, C) for C in rs_cs for b in rs_bs], rs_arm)
            h1, n1 = _hbm_total(hbm), _neffs(core)
            rec[str(f)] = dict(before=h0, after=h1, neffs=[n0, n1], ok=ok)
            if ok and None not in (h0, h1):
                rec[str(f)]["chain_bytes"] = h1 - h0
            _drop_decode_regions(eng)
            gc.collect()
        save()

    try:
        for C in (() if a.rs_ab or a.la_ab or a.ple_ab else a.buckets):  # plans 106 / 118 / 141: their own arms
            if C in dropped:
                continue
            prog_(f"pd: timing {C}")
            reqs = forks([DEPTHS[C]] * B)
            timed(str(C), reqs, a.steps, a.warm_steps)
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            _barrier()
            for arm in (chain_arms if C in a.chain_buckets else ()):
                timed_arm(f"{C}.{arm}", B, arm)
            if C in a.b10_buckets and b10_ok:
                timed_arm(f"{C}.b10", B10)
            for b in (a.decode_b if C in a.decode_b_buckets else ()):  # plan 65: B12 / B16 next to B8
                if bx_ok.get((b, None)):
                    timed_arm(f"{C}.b{b}", b)
                for arm in (chain_arms if C in a.chain_buckets else ()):
                    if bx_ok.get((b, arm)):
                        timed_arm(f"{C}.b{b}.{arm}", b, arm)
        if a.rs_ab and rs_arm is not None:
            rs_timing()
            if rowsel:  # plan 165: each flag's chain HBM, built fresh alone after the timed arms
                rowsel_hbm()
        if hbm is not None:
            row["hbm_timing"] = hbm.take()
        if {16384, 65536, 131072} <= set(a.buckets) and not (a.la_ab or a.ple_ab):
            prog_("pd: mixed")
            mix = [DEPTHS[16384]] * 3 + [DEPTHS[65536]] * 3 + [DEPTHS[131072]] * 2
            reqs = forks(mix)
            timed("mixed", reqs, a.mixed_steps, 3, profile=False)
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            _barrier()
    except Exception as e:  # noqa: BLE001
        import traceback

        res["timing_error"] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                   where=traceback.format_exc()[-1500:])
        fails.append(f"timing raised: {type(e).__name__}: {str(e)[:200]}")
        release_all()
        _barrier()

    from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions

    def export_and_save(keys, served=True):
        """served False (the op pass, the front A/B: their own NEFFs on top): the served peak is not re-sampled."""
        prog_("pd: profile export")
        for k in keys:
            p = profs[k]
            try:
                p["executions"] = export_executions(p["root"])
            except Exception as e:  # noqa: BLE001
                p["export_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        if hbm is not None and served:
            row["hbm_after_timing"] = hbm.take()
            # the served engine's peak (construct, warm-up, suites, block-granularity timing); the op pass loads its
            # own NEFFs on top and is reported apart (hbm_op)
            peak = max(row.get(k, (0,))[0] for k in ("hbm_constructed", "hbm_warm", "hbm_timing", "hbm_after_timing"))
            row["hbm_peak_bytes"] = peak
            if peak > HBM_KILL and not any(f.startswith("HBM") for f in fails):
                fails.append(f"HBM peak {peak / 1e9:.2f} GB > 24.6 GB")
        if hasattr(eng, "direct_aot_stats"):
            row["direct_aot_stats"] = eng.direct_aot_stats()
        row.update(timing=timing, profiles=profs, fails=fails, phase="timed")
        save()
        if rank == 0:
            (out / "pd_suites.json").write_text(json.dumps(res, default=str))

    export_and_save([k for k, p in profs.items() if "executions" not in p and "export_error" not in p])
    _barrier()

    # ---- plan 98's import-load arms (--import-arms; IMPORT_MODES' comment): after everything above is saved
    def import_load_arms():
        import gc

        from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as PDS
        from merlin.serving.qwen3_8_flash_next.service import pd_rank as PDR

        cs = [C for C in a.chain_buckets if C not in dropped]
        if not (chain_arms and cs and getattr(a, "lookahead", False)):
            row["import_load"] = dict(error="needs a --chain arm, --lookahead and an undropped --chain-buckets bucket")
            return
        arm, C = chain_arms[0], max(cs)

        class ArmImport(PDR.AsyncImport):
            """pd_rank.AsyncImport with the arm's ImportStager.issue switches (payload / launch)."""
            payload = launch = True

            def issue(self, group, work, finals, parity, hslot=None):
                if group != self.eng.own:
                    return None, 0
                t_ = time.perf_counter()
                o_, n_ = self.st.issue(work, finals, parity, hslot=hslot, payload=self.payload, launch=self.launch)
                c_ = self.io.counters
                c_["staged_bytes"] += n_
                c_["issue_s"] += time.perf_counter() - t_
                c_["rounds"] += 1
                return o_, n_

        io = PDR.ArenaIO(eng, SimpleNamespace(arenas=None), log=log)
        # the profile's import chunks per step, the staging sets allocated once (pd_rank.serve_pd)
        aimp = ArmImport(io, per_step=getattr(P, "import_chunks_per_step", PDR.IMPORT_CHUNKS_PER_STEP))
        st = aimp.st
        c0, c1 = a.import_c0, a.import_c1
        assert c0 % 32 == 0 and 0 <= c0 < c1 and c0 <= DEPTHS[C], (c0, c1)
        n_ch, per_import = import_pool_bytes(c0, c1, eng.kv_shards, st.chunk, aimp.chunk_bytes, aimp.final_bytes,
                                             bool(st.has_cs))
        info = dict(chain=arm, bucket=C, batch=B, forks=a.import_forks, per_step=aimp.per_step,
                    chunk_bytes=aimp.chunk_bytes, final_bytes=aimp.final_bytes, staging_bytes=aimp.staging_bytes,
                    bulk=bool(st.bulk), c0=c0, c1=c1,
                    chunks_per_import=n_ch, pool_bytes_per_import=per_import, steps=a.import_steps,
                    warm=a.import_warm, profiled=not a.import_no_profile)
        imp = row["import_load"] = dict(info=info, arms={})
        save()
        # host placement (IMPORT_PLACES' comment): the node's decode share and this rank's iso CPUs, from neuron-ls
        import threading

        from merlin.serving.qwen3_8_flash_next.service import numa_place as NP

        arms_ = parse_import_arms(a.import_arms)
        allowed0 = os.sched_getaffinity(0)
        main_tid = threading.get_native_id()
        plc = info["placement"] = dict(allowed=NP.fmt_cpulist(allowed0), main_tid=main_tid)
        cpus_of = dict(free=None)
        if any(x[3] != "free" for x in arms_):
            obj = [None]
            if rank == 0:
                try:
                    obj[0] = NP.core_table()
                except Exception as ex_:  # noqa: BLE001 - recorded: the placed arms are skipped
                    obj[0] = dict(error=f"{type(ex_).__name__}: {str(ex_)[:300]}")
            dist.broadcast_object_list(obj, src=0)
            table = obj[0]
            try:
                if "error" in table:
                    raise RuntimeError(f"neuron-ls: {table['error']}")
                core_ = a.cores[rank]
                node = table[core_]["node"]
                ncpus = [c for c in table[core_]["cpus"] if c in allowed0]
                frac = NP.decode_cpu_frac()
                share = decode_share(ncpus, frac)
                peers = sorted(c for c in a.cores[:world] if table[c]["node"] == node)
                k = peers.index(core_)
                im, io_ = iso_cpus(share, k, len(peers))
                cpus_of.update(split=(share, share), iso=(im, io_))
                plc.update(node=node, frac=frac, share=NP.fmt_cpulist(share), k=k, n_node=len(peers),
                           iso_main=NP.fmt_cpulist(im), iso_others=NP.fmt_cpulist(io_))
            except Exception as ex_:  # noqa: BLE001
                plc["error"] = f"{type(ex_).__name__}: {str(ex_)[:300]}"
        # the served start-up check of the staged import (bitwise round trip through the staging rounds); it also
        # compiles the put regions
        prog_("pd: import self-test")
        t0 = time.time()
        try:
            info["selftest"] = PDR.selftest_import(eng, io, log if rank == 0 else (lambda *_: None), aimp)
        except Exception as ex_:  # noqa: BLE001 - agreed below: every rank skips the arms
            info["selftest"] = dict(ok=False, error=f"{type(ex_).__name__}: {str(ex_)[:500]}")
        info["selftest_s"] = round(time.time() - t0, 1)
        allr = [None] * world
        dist.all_gather_object(allr, bool(info["selftest"].get("ok")))
        if not all(allr):
            info["skipped"] = f"hand-off self-test failed on ranks {[r for r, x in enumerate(allr) if not x][:8]}"
            fails.append(f"import-load arms skipped: {info['skipped']} ({info['selftest'].get('error')})")
            aimp.close()
            return
        meta, arrays = PDR.synthetic_record(io, eng.tp_rank, c0, c1, 98000 + rank, -98000)
        rid = [-98100]

        def begin(g):
            rid[0] -= 1
            pre = PDS.Prefix(c0, list(sess[g].blocks[:c0 // 32]), pack["sessions"][g][c0 - 2:c0]) if c0 else None
            mine = g == own
            m = dict(meta, rid=rid[0]) if mine else dict(meta, rid=rid[0], tp_rank=None)
            return SimpleNamespace(job=st.begin(m, arrays if mine else None, g, rid=rid[0], prefix=pre), issued=0,
                                   join_at=None)

        def release_imports(sch):
            aimp.flush_prefetch()
            aimp.drain()
            for g in range(G):
                for e_ in sch.importing[g]:
                    eng.release(e_.job.r)
                sch.importing[g] = []

        # one import per chip at once through the rounds (no decode step), each round completed: the retained-prefix
        # fill (cs_fill_idx3) compiled and run before any timed step
        prog_("pd: import warm-up")
        t0 = time.time()
        sch = round_scheduler(eng, G, aimp)
        try:
            for g in range(G):
                sch.importing[g].append(begin(g))
            for si in range(4 * n_ch + 8):
                sch.step_no = si
                rnd = sch._plan_round()
                if not any(w or f for w, f in rnd):
                    break
                sch._prefetch_round(rnd, step_no=si)
                sch._issue(rnd, step_no=si)
                aimp.drain()
        finally:
            release_imports(sch)
        info["warm_import_s"] = round(time.time() - t0, 1)
        _barrier()

        def run_arm(key, mode, mb, place="free", bsched=None, n_forks=None):
            """bsched: plan 100's rung-switch arm (a function of the step index: each step's B), n_forks per chip."""
            prog_(f"pd: import arm {key}")
            e = imp["arms"][key] = dict(mode=mode, mb=mb, warm=a.import_warm, place=place)
            prev_aff = None
            aimp.payload, aimp.launch = mode != "put", mode != "copy"
            ecfg.decode_chain = arm
            sch = round_scheduler(eng, G, aimp)
            arr = ImportArrivals(mb, per_import, G)
            n_total = a.import_warm + a.import_steps
            hdr = torch.zeros(1, dtype=torch.int64)
            rows_, prof = [], None
            s0, p0 = dict(st.issue_stats), dict(getattr(st, "pack_stats", None) or {})
            la0 = dict(getattr(eng, "lookahead_stats", None) or {})
            try:
                reqs = forks([DEPTHS[C]] * (n_forks or a.import_forks))
                if bsched is not None:
                    e.update(forks=n_forks, B=[bsched(si) for si in range(n_total)])
                reserve_extra = (n_total + 4) * L + max(L, 2 * ecfg.mtp_k)  # timed(): fixed blocks, prepare hits
                for g, rs in enumerate(reqs):
                    al = eng.state.allocs[g]
                    for r in rs:
                        al.ensure_blocks(r, min(eng._ctx_bucket(r.seq_len + L), r.seq_len + reserve_extra))
                e["free_comp_slots"] = [len(eng.state.allocs[g].free_comp_slots) for g in range(G)]
                if mb and not all(e["free_comp_slots"]):
                    raise RuntimeError(f"no free comp slot for imports on some chip: {e['free_comp_slots']} "
                                       f"(--import-forks {a.import_forks})")
                gc.collect()
                gc.disable()  # pd_rank.SyncGc: no automatic collection, a young one per step (bg)
                if place != "free":
                    if place not in cpus_of:
                        raise RuntimeError(f"placement {place}: {plc.get('error')}")
                    prev_aff = place_threads(main_tid, *cpus_of[place])
                if not a.import_no_profile:
                    root = prof_root / key
                    root.mkdir()
                    e["root"] = str(root)
                    prof = torch.classes.neuron.Runtime()
                    prof.start_profiling(str(root), ["system_profile"], [0], None, None)
                c0_, w0_ = thread_cpu(), time.perf_counter()
                import_loop(eng, sch, st, reqs, bsched or B, n_total, arr, begin, lambda: dist.broadcast(hdr, 0),
                            ecfg.slots_per_request, young_gc=lambda: gc.collect(0), rows=rows_)
                e["threads"] = thread_cpu_delta(c0_, thread_cpu(), main_tid, time.perf_counter() - w0_)
            except Exception as ex_:  # noqa: BLE001 - every rank alike (replicated plan): recorded, the next arm runs
                import traceback

                e["error"] = f"{type(ex_).__name__}: {str(ex_)[:500]}"
                e["where"] = traceback.format_exc()[-1200:]
                fails.append(f"import arm {key} raised: {type(ex_).__name__}: {str(ex_)[:200]}")
            finally:
                gc.enable()
                try:  # the last round's puts (queued behind the last step) complete inside the profiled window
                    aimp.drain()
                finally:
                    if prof is not None:
                        prof.stop_profiling()
                    if prev_aff is not None:
                        restore_threads(prev_aff, allowed0)
                release_imports(sch)
                ecfg.decode_chain = None
                release_all_but(sess)
            la1 = getattr(eng, "lookahead_stats", None) or {}
            e.update(rows=rows_, counters=dict(sch.counters),
                     lookahead={k: la1.get(k, 0) - la0.get(k, 0) for k in la1},
                     issue_stats={k: (round(v - s0.get(k, 0), 4) if isinstance(v, float) else v - s0.get(k, 0))
                                  for k, v in st.issue_stats.items()},
                     pack_stats={k: (round(v - p0.get(k, 0), 4) if isinstance(v, float) else v - p0.get(k, 0))
                                 for k, v in (getattr(st, "pack_stats", None) or {}).items()})
            save()
            _barrier()

        for key, mode, mb, place in arms_:
            run_arm(key, mode, mb, place)
        if a.rung_switch:  # plan 100: the served loop at no import load, its B switching between rungs (bsched)
            rungs, hold = a.rung_switch
            if arm_warmup("rungs", [("decode", b, C) for b in sorted(set(rungs))], arm):
                n_total = a.import_warm + a.import_steps
                imp["rung_switch"] = dict(rungs=list(rungs), hold=hold, bucket=C, forks=min(rungs),
                                          switches=sum(1 for si in range(1, n_total)
                                                       if rungs[(si // hold) % len(rungs)] !=
                                                       rungs[((si - 1) // hold) % len(rungs)]))
                run_arm("rungs", "full", 0.0, bsched=lambda si: rungs[(si // hold) % len(rungs)],
                        n_forks=min(rungs))
        aimp.close()
        for key, e in imp["arms"].items():
            if e.get("root"):
                prog_(f"pd: import profile export {key}")  # a beat per export (the watchdog's --stall-s)
                try:
                    e["executions"] = export_executions(e["root"])
                except Exception as ex_:  # noqa: BLE001
                    e["export_error"] = f"{type(ex_).__name__}: {str(ex_)[:300]}"
        save()

    if a.import_arms:
        try:
            import_load_arms()
        except Exception as e:  # noqa: BLE001 - the arms are telemetry for plan 98: recorded, the job goes on
            import traceback

            row.setdefault("import_load", {})["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            row["import_load"]["where"] = traceback.format_exc()[-1500:]
            fails.append(f"import-load arms raised: {type(e).__name__}: {str(e)[:200]}")
            release_all_but(sess)
        if hbm is not None:
            row["hbm_import"] = hbm.take()
        save()
        _barrier()

    # ---- plan 118 (--la-ab, LA_ARMS' comment): after everything above is saved
    def la_ab_run():
        import gc

        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
        from merlin.serving.qwen3_8_flash_next.service import pd_decode_sched as PDS
        from merlin.serving.qwen3_8_flash_next.service import pd_rank as PDR

        cs = [C for C in a.chain_buckets if C not in dropped]
        lab = row["la_ab"] = dict(flags=list(a.la_ab), batches=list(a.la_b), warm=LA_WARM,
                                  arms=[list(x) for x in LA_ARMS], geom={str(b): list(LA_GEOM[b]) for b in a.la_b},
                                  selftest={}, suites={}, parse={}, seqs={}, skipped=[])
        if not (chain_arms and cs):
            lab["error"] = "needs a --chain arm and an undropped --chain-buckets bucket"
            return
        arm, C = chain_arms[0], max(cs)
        lab.update(chain=arm, bucket=C)
        log0 = log if rank == 0 else (lambda *_: None)

        def agree(ok) -> bool:
            allr = [None] * world
            dist.all_gather_object(allr, bool(ok))
            return all(allr)

        def past(limit) -> bool:  # every rank alike
            allr = [None] * world
            dist.all_gather_object(allr, time.time() - a.t_start > limit)
            return any(allr)

        # 1. the start-up self-tests with every flag on; a mismatch on any rank refuses the arms on every rank: the
        # lookahead order with the patcher at each batch at the deepest bucket (decode_lookahead.self_test: sync vs
        # lookahead inputs and ids, then patch_self_test) ...
        ok = True
        for b in a.la_b:
            prog_(f"pd: plan 118 lookahead + patcher self-test B{b}")
            LA.set_prep_patch(eng, True, check=0)
            ecfg.decode_chain = arm
            t0 = time.time()
            try:
                rep = eng.lookahead_self_test(log=log0, B=b, C=C)
                lab["selftest"][f"b{b}"] = dict(passed=True, s=round(time.time() - t0, 1), steps=rep.get("steps"),
                                                prep=rep.get("prep"), patch=rep.get("patch"))
            except Exception as e:  # noqa: BLE001 - agreed below
                ok = False
                lab["selftest"][f"b{b}"] = dict(passed=False, error=f"{type(e).__name__}: {str(e)[:500]}",
                                                report=str(getattr(e, "self_test_report", None))[:3000])
            finally:
                ecfg.decode_chain = None
                LA.set_prep_patch(eng, False)
                release_all_but(sess)
        io = PDR.ArenaIO(eng, SimpleNamespace(arenas=None), log=log)
        aimp = PDR.AsyncImport(io)
        st = aimp.st
        save()
        if not agree(ok):
            lab["refused"] = True
            fails.append("plan 118: a start-up self-test failed on some rank (the arms did not run)")
            aimp.close()
            return
        c0, c1 = a.import_c0, a.import_c1
        n_ch, per_import = import_pool_bytes(c0, c1, eng.kv_shards, st.chunk, aimp.chunk_bytes, aimp.final_bytes,
                                             bool(st.has_cs))
        lab["import"] = dict(c0=c0, c1=c1, chunks_per_import=n_ch, pool_bytes_per_import=per_import,
                             per_step=aimp.per_step, chunk_bytes=aimp.chunk_bytes, final_bytes=aimp.final_bytes,
                             bulk=bool(st.bulk))
        meta, arrays = PDR.synthetic_record(io, eng.tp_rank, c0, c1, 118000 + rank, -118000)
        rid = [-118100]

        def begin(g):
            rid[0] -= 1
            pre = PDS.Prefix(c0, list(sess[g].blocks[:c0 // 32]), pack["sessions"][g][c0 - 2:c0]) if c0 else None
            mine = g == own
            m = dict(meta, rid=rid[0]) if mine else dict(meta, rid=rid[0], tp_rank=None)
            return SimpleNamespace(job=st.begin(m, arrays if mine else None, g, rid=rid[0], prefix=pre), issued=0,
                                   join_at=None)

        def release_imports(sch):
            aimp.flush_prefetch()
            aimp.drain()
            for g in range(G):
                for e_ in sch.importing[g]:
                    eng.release(e_.job.r)
                sch.importing[g] = []

        # one import per chip through the rounds, each completed (the retained-prefix fill compiled before any arm)
        prog_("pd: plan 118 import warm-up")
        sch = round_scheduler(eng, G, aimp)
        try:
            for g in range(G):
                sch.importing[g].append(begin(g))
            for si in range(4 * n_ch + 8):
                sch.step_no = si
                rnd = sch._plan_round()
                if not any(w or f for w, f in rnd):
                    break
                sch._prefetch_round(rnd, step_no=si)
                sch._issue(rnd, step_no=si)
                aimp.drain()
        finally:
            release_imports(sch)
        _barrier()
        payloads = decode_payloads()
        big = max(payloads, key=len)
        par = dict(fn=PDR.parse_pd_records)

        def set_flags(f, check=0):
            """Every item at flag f (between steps, nothing in flight)."""
            aimp.flush_prefetch()
            aimp.drain()
            LA.set_prep_patch(eng, bool(f), check=check)
            try:
                par["fn"] = PDR.pd_record_parser("decode", bool(f))
            except ImportError as e:  # recorded: item 3 is not measured, the arms go on with json
                lab["msgspec_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                par["fn"] = PDR.parse_pd_records

        hdr = torch.zeros(1, dtype=torch.int64)
        n_ex = [0]

        def exchange():  # the header barrier, and every LA_PARSE_EVERY-th one a ~650 KB decode payload parsed
            dist.broadcast(hdr, 0)
            n_ex[0] += 1
            if n_ex[0] % LA_PARSE_EVERY == 0:
                par["fn"](big)

        # 2. the host-ids suite per flag: plan 51's coding prompts (greedy, sampled) and the oracle prompts
        # (greedy), 4 requests per chip at the main batch, through the lookahead halves with per-request quotas
        # (requests stop at different steps: dead rows at launch, the own group's too) against the host step
        # (decode_chain None) to --eq-tokens: every emitted id equal (each request's prefix)
        cases = (("al", "greedy", pack["al"]), ("al", "sampled", pack["al"]), ("oracle", "greedy", pack["al_oracle"]))
        quotas = [[a.eq_tokens - 6 * ((i + g) % 4) for i in range(4)] for g in range(G)]

        def samp_rows(idx, reqs_, sampled):
            if not sampled:
                return None
            return [[[SAMP + (uniform(56, f"{g}.{i}", reqs_[g][i].seq_len + j),) for j in range(L)] for i in idx[g]]
                    for g in range(G)]

        def host_ref(prompts, sampled):
            reqs_ = start([prompts[4 * g:4 * g + 4] for g in range(G)])
            em = [[[] for _ in reqs_[g]] for g in range(G)]
            idx = [list(range(len(reqs_[g]))) for g in range(G)]
            try:
                while min(len(e) for eg in em for e in eg) < a.eq_tokens:
                    outs = eng.decode_step(reqs_, B=B, sampling=samp_rows(idx, reqs_, sampled))
                    for g in range(G):
                        for i, o in enumerate(outs[g]):
                            em[g][i] += o
            finally:
                for rs in reqs_:
                    for r in rs:
                        eng.release(r)
            return em

        def la_run(prompts, sampled):
            reqs_ = start([prompts[4 * g:4 * g + 4] for g in range(G)])
            em = [[[] for _ in reqs_[g]] for g in range(G)]
            idx = [list(range(len(reqs_[g]))) for g in range(G)]

            def bat(ix):
                return [[reqs_[g][i] for i in ix[g]] for g in range(G)]

            la0 = dict(LA.stats(eng))
            dig = []
            ecfg.decode_chain = arm
            try:
                prep = eng.decode_prepare(bat(idx), B=B)
                h = eng.decode_launch(bat(idx), prep=prep, B=B, sampling=samp_rows(idx, reqs_, sampled))
                while True:
                    comp_ = [list(x) for x in idx]  # the next composition, before this step's read-back
                    prep = eng.decode_prepare(bat(comp_), B=B, pending={id(r) for rs in bat(idx) for r in rs})
                    outs = eng.decode_complete(h)
                    dig.append(la_ids_digest(outs))
                    for g in range(G):
                        for k, i in enumerate(idx[g]):
                            em[g][i] += outs[g][k]
                    idx = [[i for i in comp_[g] if len(em[g][i]) < quotas[g][i]] for g in range(G)]
                    if not any(idx):
                        break
                    h = eng.decode_launch(bat(idx), prep=prep, B=B, sampling=samp_rows(idx, reqs_, sampled))
            finally:
                ecfg.decode_chain = None
                for rs in reqs_:
                    for r in rs:
                        eng.release(r)
            la1 = LA.stats(eng)
            return em, dig, {k: v - la0.get(k, 0) for k, v in la1.items() if isinstance(v, (int, float))}

        prog_("pd: plan 118 host references")
        refs = {}
        try:
            for p_, m_, pr in cases:
                refs[f"{p_}.{m_}"] = host_ref(pr, m_ == "sampled")
        except Exception as e:  # noqa: BLE001 - every rank alike: recorded, the suites are skipped
            lab["suites_error"] = f"{type(e).__name__}: {str(e)[:500]}"
            fails.append(f"plan 118 host references raised: {lab['suites_error'][:200]}")
            release_all_but(sess)
        _barrier()
        for f in dict.fromkeys(a.la_ab):  # each flag once
            if not refs:
                break
            prog_(f"pd: plan 118 suites, flag {f}")
            set_flags(f)
            out_s = lab["suites"][f"f{f}"] = dict(flag=f, cases={})
            for p_, m_, pr in cases:
                k = f"{p_}.{m_}"
                try:
                    em, dig, st_ = la_run(pr, m_ == "sampled")
                    ref = refs[k]
                    n_ = [[min(len(em[g][i_]), len(ref[g][i_])) for i_ in range(len(em[g]))] for g in range(G)]
                    fd = [(g, i_, first_diff(ref[g][i_][:n_[g][i_]], em[g][i_][:n_[g][i_]])) for g in range(G)
                          for i_ in range(len(em[g])) if em[g][i_][:n_[g][i_]] != ref[g][i_][:n_[g][i_]]]
                    short = [(g, i_) for g in range(G) for i_ in range(len(em[g])) if n_[g][i_] < quotas[g][i_]]
                    out_s["cases"][k] = dict(equal=not fd and not short, first_diffs=fd[:4], short=short[:4],
                                             compared=sum(map(sum, n_)), steps=len(dig), digests=dig, lookahead=st_)
                except Exception as e:  # noqa: BLE001 - every rank alike: a failed case is a mismatch
                    out_s["cases"][k] = dict(equal=False, error=f"{type(e).__name__}: {str(e)[:500]}")
                    release_all_but(sess)
            if rank == 0:
                log("plan 118 suites " + json.dumps({k: v.get("equal") for k, v in out_s["cases"].items()}))
            save()
            _barrier()

        # 3. per batch, per flag arm: one fork set through LA_ARMS (LaReplay: the same composition sequence in every
        # flag arm, so the per-step ids digests compare across them), under the NRT system profile
        def delta(now, then):
            return {k: (round(v - then.get(k, 0), 4) if isinstance(v, float) else v - then.get(k, 0))
                    for k, v in (now or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

        def alloc_sig():
            return [(tuple(tuple(sorted(f)) for f in al._free), tuple(sorted(al.free_comp_slots)),
                     tuple(sorted(al.free_slots)), tuple(sorted(al.free_bank)), tuple(sorted(al.refs.items())),
                     tuple(sorted(al.requests))) for al in eng.state.allocs]

        alloc0 = {}

        def seq_run(key, f, b, check=0):
            n_forks, n_run, cap = LA_GEOM[b]
            rec = lab["seqs"][key] = dict(flag=f, b=b, check=check, arms={})
            prog_(f"pd: plan 118 {key} (flag {f})")
            set_flags(f, check)
            try:
                lab["parse"][key] = la_parse_bench(payloads, f)
            except Exception as e:  # noqa: BLE001 - recorded, the arms go on with json
                lab["parse"][key] = dict(flag=f, error=f"{type(e).__name__}: {str(e)[:300]}")
                par["fn"] = PDR.parse_pd_records
            # every fork set from the same allocator state (the same blocks and slots in the same order, as the
            # lookahead self-test's passes): restored when the free lists hold what they held at the first set's
            # start (nothing leaked); every rank decides alike (replicated bookkeeping)
            sig = alloc_sig()
            if "sig" not in alloc0:
                alloc0.update(sig=sig, saved=LA._alloc_saved(eng))
                rec["alloc"] = "saved"
            elif sig == alloc0["sig"]:
                LA._alloc_restore(eng, alloc0["saved"])
                rec["alloc"] = "restored"
            else:
                rec["alloc"] = "differs: not restored"
            ecfg.decode_chain = arm
            try:
                fk = forks([DEPTHS[C]] * n_forks)
                reserve = (sum(LA_WARM + n_ for *_, n_ in LA_ARMS) + 4) * L + max(L, 2 * ecfg.mtp_k)
                for g, rs in enumerate(fk):
                    al = eng.state.allocs[g]
                    for r in rs:
                        al.ensure_blocks(r, min(eng._ctx_bucket(r.seq_len + L), r.seq_len + reserve))
                rec["free_comp_slots"] = [len(eng.state.allocs[g].free_comp_slots) for g in range(G)]
                rp = LaReplay(fk, n_run, cap, seed=118 + b)
                for name, mb, replay, steps in LA_ARMS:
                    prog_(f"pd: plan 118 {key}.{name}")
                    e = rec["arms"][name] = dict(mb=mb, replay=replay, steps=steps)
                    sch = round_scheduler(eng, G, aimp)
                    rp.active = replay
                    rc0 = dict(rp.counts)
                    rows_, dig = [], []
                    la0, s0 = dict(LA.stats(eng)), dict(st.issue_stats)
                    p0, g0 = dict(getattr(st, "pack_stats", None) or {}), dict(getattr(st, "stage_stats", None) or {})
                    prof = None
                    gc.collect()
                    gc.disable()  # pd_rank.SyncGc: a young collection per step (bg)
                    try:
                        root = prof_root / f"la_{key}_{name}"
                        root.mkdir()
                        e["root"] = str(root)
                        prof = torch.classes.neuron.Runtime()
                        prof.start_profiling(str(root), ["system_profile"], [0], None, None)
                        import_loop(eng, sch, st, None, b, LA_WARM + steps, ImportArrivals(mb, per_import, G), begin,
                                    exchange, ecfg.slots_per_request, young_gc=lambda: gc.collect(0), rows=rows_,
                                    comp=rp, digests=dig, trace_r0=True)
                    finally:
                        gc.enable()
                        try:
                            aimp.drain()
                        finally:
                            if prof is not None:
                                prof.stop_profiling()
                        release_imports(sch)
                        e.update(rows=rows_, digests=dig, counters=dict(sch.counters),
                                 lookahead=delta(LA.stats(eng), la0), replay=delta(rp.counts, rc0),
                                 issue_stats=delta(st.issue_stats, s0),
                                 pack_stats=delta(getattr(st, "pack_stats", None), p0),
                                 stage_stats=delta(getattr(st, "stage_stats", None), g0))
                    save()
                    _barrier()
            except Exception as ex_:  # noqa: BLE001 - every rank alike (replicated plan): recorded, the next set runs
                import traceback

                rec["error"] = f"{type(ex_).__name__}: {str(ex_)[:500]}"
                rec["where"] = traceback.format_exc()[-1200:]
                fails.append(f"plan 118 {key} raised: {type(ex_).__name__}: {str(ex_)[:200]}")
            finally:
                ecfg.decode_chain = None
                release_all_but(sess)
            save()
            _barrier()

        def export_profiles():
            for key, rec in lab["seqs"].items():
                for name, e in rec["arms"].items():
                    if e.get("root") and "executions" not in e and "export_error" not in e:
                        prog_(f"pd: plan 118 profile export {key}.{name}")  # a beat per export (--stall-s)
                        try:  # (start, end, busy) ms: import_device's fields (the region names dropped: size)
                            e["executions"] = [[round(x[0], 4), round(x[1], 4), round(x[2], 4)]
                                               for x in export_executions(e["root"])]
                        except Exception as ex_:  # noqa: BLE001
                            e["export_error"] = f"{type(ex_).__name__}: {str(ex_)[:300]}"
            save()

        for b in a.la_b:
            for i, f in enumerate(a.la_ab):
                if past(a.la_after_s):
                    lab["skipped"].append(f"b{b}.{i}")
                    continue
                seq_run(f"b{b}.{i}", f, b)
        export_profiles()  # before the check pass (a patcher check mismatch raises on its rank alone)
        _barrier()
        if a.la_check:  # FLASHNEXT_DECODE_PREP_PATCH_CHECK=1: every patched input set rebuilt fresh and compared
            b = a.la_b[0]
            if past(a.la_after_s):
                lab["skipped"].append(f"b{b}.check")
            else:
                seq_run(f"b{b}.check", 1, b, check=1)
                export_profiles()
        set_flags(0)
        aimp.close()
        save()

    if a.la_ab:
        try:
            la_ab_run()
        except Exception as e:  # noqa: BLE001 - recorded, the job goes on to its summary
            import traceback

            row.setdefault("la_ab", {})["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            row["la_ab"]["where"] = traceback.format_exc()[-1500:]
            fails.append(f"plan 118 arms raised: {type(e).__name__}: {str(e)[:200]}")
            release_all_but(sess)
        if hbm is not None:
            row["hbm_la_ab"] = hbm.take()
        row.update(fails=fails)
        save()
        _barrier()

    def ple_ab_run():
        import gc
        import sys

        from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
        from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native as PN

        cs = [C for C in a.chain_buckets if C not in dropped]
        lab = row["ple_ab"] = dict(arms=list(a.ple_ab), batches=list(a.ple_b), warm=PLE_WARM, steps=a.ple_steps,
                                   geom={str(b): list(LA_GEOM[b]) for b in a.ple_b}, sets={}, skipped=[],
                                   switch_default=sys.getswitchinterval())
        if not (chain_arms and cs):
            lab["error"] = "needs a --chain arm and an undropped --chain-buckets bucket"
            return
        arm, C = chain_arms[0], max(cs)
        lab.update(chain=arm, bucket=C, prep_patch=LA.patch_on(eng))
        log0 = log if rank == 0 else (lambda *_: None)

        def agree(ok) -> bool:
            allr = [None] * world
            dist.all_gather_object(allr, bool(ok))
            return all(allr)

        def past(limit) -> bool:  # every rank alike
            allr = [None] * world
            dist.all_gather_object(allr, time.time() - a.t_start > limit)
            return any(allr)

        # 1. the native embed's build, load and start-up self-test (bitwise HostNgramTable._embed on fixed batches of
        # the real table); a failure on any rank drops the native arms on every rank
        prog_("pd: plan 141 native PLE self-test")
        nat = lab["native"] = {}
        t0 = time.time()
        try:
            PN.set_native(eng, True, log=log0)
            nat.update(ok=True, s=round(time.time() - t0, 2), self_test=eng._ple_native.self_test_report,
                       lib=PN.info())
        except Exception as e:  # noqa: BLE001 - agreed below
            nat.update(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")
        finally:
            PN.set_native(eng, False)
        native_ok = agree(nat.get("ok"))
        if not native_ok:
            fails.append("plan 141: the native PLE self-test failed on some rank (its arms are skipped)")
        save()
        # 1b. stage 2's served start-up checks (pd_rank's, on this engine): the served chain's PLE rows on every
        # decode bucket (ple_native.chain_self_test: the native call against the Python worker's job, byte for
        # byte), own-first's host self-test (every served bucket, the in-order commits), then the lookahead
        # self-test on the device with own-first on at each --ple-b batch, at the deepest bucket (its lookahead pass
        # runs own-first; inputs and ids bitwise against the synchronous passes); a failure on any rank drops the
        # own-first arms on every rank
        prog_("pd: plan 141 stage 2 self-tests")
        s2 = lab["stage2"] = {}
        t0 = time.time()
        try:
            if native_ok:
                s2["chain"] = PN.chain_self_test(eng._ple_native, eng.ple_host, ecfg.decode_buckets, L,
                                                 ecfg.pad_token)
            s2["own_first_host"] = PN.own_first_self_test(eng)
            for b in a.ple_b:  # the served combination: native (when its self-test passed) + own-first
                prog_(f"pd: plan 141 lookahead self-test B{b} (own-first, native {native_ok})")
                PN.set_native(eng, native_ok)
                PN.set_own_first(eng, True)
                ecfg.decode_chain = arm
                t1 = time.time()
                try:
                    rep = eng.lookahead_self_test(log=log0, B=b, C=C)
                    s2[f"lookahead_b{b}"] = dict(passed=True, s=round(time.time() - t1, 1), steps=rep.get("steps"),
                                                 own_first=rep.get("own_first"), native=native_ok,
                                                 deferred=rep.get("own_first_deferred"),
                                                 sync_equal=rep.get("sync_equal"))
                    if not rep.get("own_first_deferred"):
                        raise RuntimeError(f"B{b}: own-first never deferred in the lookahead self-test ({rep})")
                finally:
                    ecfg.decode_chain = None
                    eng.__dict__.pop("_own_first_rest", None)
                    PN.set_own_first(eng, False)
                    PN.set_native(eng, False)
                    release_all_but(sess)
            s2.update(ok=True, s=round(time.time() - t0, 1))
        except Exception as e:  # noqa: BLE001 - agreed below
            s2.update(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}",
                      report=str(getattr(e, "self_test_report", None))[:3000])
        own_ok = agree(s2.get("ok"))
        if not own_ok:
            fails.append("plan 141 stage 2: a served start-up self-test failed on some rank (own-first arms skipped)")
        save()
        hdr = torch.zeros(1, dtype=torch.int64)

        def exchange():  # every decode step's header barrier (pd_decode_lookahead's exchange)
            dist.broadcast(hdr, 0)

        def set_arm(name):
            si_us, native, own_first = PLE_ARMS[name]
            sys.setswitchinterval(lab["switch_default"] if si_us is None else si_us / 1e6)
            PN.set_native(eng, native, log=log0)
            PN.set_own_first(eng, own_first)

        def alloc_sig():
            return [(tuple(tuple(sorted(f)) for f in al._free), tuple(sorted(al.free_comp_slots)),
                     tuple(sorted(al.free_slots)), tuple(sorted(al.free_bank)), tuple(sorted(al.refs.items())),
                     tuple(sorted(al.requests))) for al in eng.state.allocs]

        alloc0 = {}

        def run_set(key, name, b):
            n_forks, n_run, cap = LA_GEOM[b]
            rec = lab["sets"][key] = dict(arm=name, b=b)
            prog_(f"pd: plan 141 {key} ({name})")
            # every fork set from the same allocator state (la_ab_run's rule: restored when nothing leaked)
            sig = alloc_sig()
            if "sig" not in alloc0:
                alloc0.update(sig=sig, saved=LA._alloc_saved(eng))
                rec["alloc"] = "saved"
            elif sig == alloc0["sig"]:
                LA._alloc_restore(eng, alloc0["saved"])
                rec["alloc"] = "restored"
            else:
                rec["alloc"] = "differs: not restored"
            ecfg.decode_chain = arm
            try:
                fk = forks([DEPTHS[C]] * n_run)
                reserve = (PLE_WARM + a.ple_steps + 4) * L + max(L, 2 * ecfg.mtp_k)
                for g, rs in enumerate(fk):
                    al = eng.state.allocs[g]
                    for r in rs:
                        al.ensure_blocks(r, min(eng._ctx_bucket(r.seq_len + L), r.seq_len + reserve))
                set_arm(name)
                rec["switch_interval"] = sys.getswitchinterval()
                rows_, dig = [], []
                prof = None
                gc.collect()
                gc.disable()  # pd_rank.SyncGc: a young collection per step (bg)
                try:
                    root = prof_root / f"ple_{key}"
                    root.mkdir()
                    rec["root"] = str(root)
                    prof = torch.classes.neuron.Runtime()
                    prof.start_profiling(str(root), ["system_profile"], [0], None, None)
                    res = ple_loop(eng, fk, b, PLE_WARM + a.ple_steps, exchange, young_gc=lambda: gc.collect(0),
                                   rows=rows_, digests=dig)
                    rec["pre"] = res["pre"]
                finally:
                    gc.enable()
                    if prof is not None:
                        prof.stop_profiling()
                    rec.update(rows=rows_, digests=dig)
            except Exception as ex_:  # noqa: BLE001 - every rank alike (replicated plan): recorded, the next set runs
                import traceback

                rec["error"] = f"{type(ex_).__name__}: {str(ex_)[:500]}"
                rec["where"] = traceback.format_exc()[-1200:]
                fails.append(f"plan 141 {key} raised: {type(ex_).__name__}: {str(ex_)[:200]}")
            finally:
                try:
                    set_arm("off")  # own-first: the last step's deferred commits first
                except Exception as ex2:  # noqa: BLE001 - a deferred commit raised: recorded, dropped
                    eng.__dict__.pop("_own_first_rest", None)
                    rec.setdefault("error", f"leaving the arm raised {type(ex2).__name__}: {str(ex2)[:300]}")
                    fails.append(f"plan 141 {key}: leaving the arm raised {type(ex2).__name__}: {str(ex2)[:200]}")
                    set_arm("off")
                ecfg.decode_chain = None
                release_all_but(sess)
            save()
            _barrier()

        def export_profiles():
            for key, rec in lab["sets"].items():
                if rec.get("root") and "executions" not in rec and "export_error" not in rec:
                    prog_(f"pd: plan 141 profile export {key}")  # a beat per export (--stall-s)
                    try:  # (start, end, busy) ms in launch order
                        rec["executions"] = [[round(x[0], 4), round(x[1], 4), round(x[2], 4)]
                                             for x in export_executions(rec["root"])]
                    except Exception as ex_:  # noqa: BLE001
                        rec["export_error"] = f"{type(ex_).__name__}: {str(ex_)[:300]}"
            save()

        try:
            for b in a.ple_b:
                for i, name in enumerate(a.ple_ab):
                    key = f"b{b}.{i}"
                    if PLE_ARMS[name][1] and not native_ok:
                        lab["skipped"].append(f"{key}: {name} (the native self-test failed)")
                    elif PLE_ARMS[name][2] and not own_ok:
                        lab["skipped"].append(f"{key}: {name} (a stage 2 self-test failed)")
                    elif past(a.ple_after_s):
                        lab["skipped"].append(f"{key}: {name} past --ple-after-s")
                    else:
                        run_set(key, name, b)
            export_profiles()
        finally:
            set_arm("off")
        save()

    if a.ple_ab:
        try:
            ple_ab_run()
        except Exception as e:  # noqa: BLE001 - recorded, the job goes on to its summary
            import traceback

            row.setdefault("ple_ab", {})["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            row["ple_ab"]["where"] = traceback.format_exc()[-1500:]
            fails.append(f"plan 141 arms raised: {type(e).__name__}: {str(e)[:200]}")
            release_all_but(sess)
        if hbm is not None:
            row["hbm_ple_ab"] = hbm.take()
        row.update(fails=fails)
        save()
        _barrier()

    # ---- the attribution pass: the 131k step at "op" granularity (after everything else is saved: a partial failure
    # of its warm-up can leave ranks out of step until the watchdog)
    go = [time.time() - a.t_start < a.op_after_s]
    allr = [None] * world
    dist.all_gather_object(allr, go[0])
    if all(allr) and not a.no_op and 131072 in a.buckets:
        prog_("pd: op pass warm-up")
        try:
            ecfg.decode_granularity = "op"
            t0 = time.time()
            warm_failed.clear()
            op_b10 = a.op_b10 and b10_ok
            eng.warmup([("decode", B, 131072)] + [("decode", B10, 131072)] * op_b10, log=wlog)
            row["op_warmup_s"] = round(time.time() - t0, 1)
            if warm_failed:
                raise RuntimeError(f"op-granularity warm-up failed: {warm_failed[0]}")
            reqs = forks([DEPTHS[131072]] * B)
            prog_("pd: op pass")
            timed("op131072", reqs, a.op_steps, 2)
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            if op_b10:  # B10's padded path (30 rows -> 32 per group, T = 256 / 96) op by op
                _barrier()
                reqs = forks([DEPTHS[131072]] * B10)
                prog_("pd: op pass B10")
                timed("op131072.b10", reqs, a.op_steps, 2, bsz=B10)
                for rs in reqs:
                    for r in rs:
                        eng.release(r)
            row["op_regions"] = {ph: [[r.name, list(r.kinds)] for r in eng.regions(key, "op")]
                                 for ph, key in (("decode", ("decode", L)), ("mtp_decode", ("mtp_decode", 1)))}
        except Exception as e:  # noqa: BLE001
            import traceback

            res["op_error"] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                   where=traceback.format_exc()[-1500:])
            release_all()
        finally:
            ecfg.decode_granularity = "block"
        _barrier()
    else:
        row["op_skipped"] = "past --op-after-s" if not all(allr) else "--no-op or no 131k bucket"
    # ---- plan 65's r1 control (--r1-control, after everything served is saved): the same engine and forks on round
    # 1's kernel at B8, host step and chain arms; r1 vs v2 inside one job
    go = [time.time() - a.t_start < a.r1_after_s]
    allr = [None] * world
    dist.all_gather_object(allr, go[0])
    r1_keys = []
    if a.r1_control and all(allr):
        prog_("pd: r1 control warm-up")
        try:
            ecfg.impls["moe_routed"] = DP.FUSED_IMPL
            _drop_decode_regions(eng)
            r1_ok = {None: arm_warmup("r1", [("decode", B, C) for C in a.r1_buckets], None)}
            for arm in chain_arms:
                cs = [C for C in a.r1_buckets if C in a.chain_buckets]
                if r1_ok[None] and cs:
                    r1_ok[arm] = arm_warmup(f"r1.{arm}", [("decode", B, C) for C in cs], arm)
            for C in a.r1_buckets:
                if r1_ok[None]:
                    timed_arm(f"{C}.r1", B)
                    r1_keys.append(f"{C}.r1")
                for arm in (chain_arms if C in a.chain_buckets else ()):
                    if r1_ok.get(arm):
                        timed_arm(f"{C}.r1.{arm}", B, arm)
                        r1_keys.append(f"{C}.r1.{arm}")
        except Exception as e:  # noqa: BLE001
            import traceback

            res["r1_control_error"] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                           where=traceback.format_exc()[-1500:])
            release_all_but(sess)
        finally:
            ecfg.impls["moe_routed"] = DP.FUSED_V2_IMPL
            _drop_decode_regions(eng)
        _barrier()
        if hbm is not None:
            row["hbm_r1_control"] = hbm.take()
    elif a.r1_control:
        row["r1_control_skipped"] = "past --r1-after-s"
    # ---- plan 86's v2 control (--v2-control, after everything served is saved): the same engine and forks with
    # moe_routed back on plan 65's v2 (decode regions rebuilt), the main host step: v2g vs v2 inside one job
    go = [time.time() - a.t_start < a.v2_after_s]
    allr = [None] * world
    dist.all_gather_object(allr, go[0])
    v2_keys = []
    if a.v2_control and all(allr):
        try:
            ecfg.impls["moe_routed"] = DP.FUSED_V2_IMPL
            _drop_decode_regions(eng)
            cs = [C for C in a.v2_buckets if C not in dropped]
            if cs and arm_warmup("v2", [("decode", B, C) for C in cs], None):
                for C in cs:
                    timed_arm(f"{C}.v2", B)
                    v2_keys.append(f"{C}.v2")
        except Exception as e:  # noqa: BLE001
            import traceback

            row["v2_control_error"] = dict(error=f"{type(e).__name__}: {str(e)[:500]}",
                                           where=traceback.format_exc()[-1500:])  # the rank row: saved at the end
            release_all_but(sess)
        finally:
            ecfg.impls["moe_routed"] = DP.FUSED_V2G_IMPL
            _drop_decode_regions(eng)
        _barrier()
        if hbm is not None:
            row["hbm_v2_control"] = hbm.take()
    elif a.v2_control:
        row["v2_control_skipped"] = "past --v2-after-s"
    # ---- the fused QSA front's in-block A/B (--front-ab, after everything else, like the op pass): the same engine
    # with qsa_decode_scores "nki" (job 1's front) at 131k, B8 and B10; per forward / block region minus the fused
    # front's ("131072" / "131072.b10"): the front's in-block saving at 24 / 8 rows and 30 / 10 rows
    go = [time.time() - a.t_start < a.front_ab_after_s]
    allr = [None] * world
    dist.all_gather_object(allr, go[0])
    if a.front_ab and all(allr) and 131072 in a.buckets:
        prog_("pd: front A/B warm-up")
        front0 = ecfg.impls["qsa_decode_scores"]  # the run's fused front, restored below
        try:
            ecfg.impls["qsa_decode_scores"] = "nki"
            _drop_decode_regions(eng)  # compiled templates are keyed by signature, not by stage function
            t0 = time.time()
            warm_failed.clear()
            eng.warmup([("decode", B, 131072)], log=wlog)
            row["front_ab_warmup_s"] = round(time.time() - t0, 1)
            allr = [None] * world
            dist.all_gather_object(allr, list(warm_failed))
            if any(allr):
                raise RuntimeError(f"front A/B warm-up failed: {next(x for x in allr if x)[0]}")
            timed_arm("131072.nki", B)
            # B10 with the nki front on its own (not fatal to the B8 pair): after a failed fused B10 warm-up, whether
            # the fused front at 30 rows is the cause
            if 131072 in a.b10_buckets and agreed_warmup("b10nki", [("decode", B10, 131072)]):
                timed_arm("131072.b10nki", B10)
        except Exception as e:  # noqa: BLE001
            import traceback

            res["front_ab_error"] = dict(rank=rank, error=f"{type(e).__name__}: {str(e)[:500]}",
                                         where=traceback.format_exc()[-1500:])
            release_all_but(sess)
        finally:
            ecfg.impls["qsa_decode_scores"] = front0
            _drop_decode_regions(eng)
        _barrier()
        if hbm is not None:
            row["hbm_front_ab"] = hbm.take()
    elif a.front_ab:
        row["front_ab_skipped"] = "past --front-ab-after-s" if not all(allr) else "no 131k bucket"
    row["block_regions"] = {ph: [[r.name, list(r.kinds)] for r in eng.regions(key, "block")]
                            for ph, key in (("decode", ("decode", L)), ("mtp_decode", ("mtp_decode", 1)))}
    for r in sess:
        eng.release(r)
    ab = [k for k in ("131072.nki", "131072.b10nki") if k in profs] + [k for k in r1_keys + v2_keys if k in profs]
    if "op131072" in profs or ab:
        export_and_save((["op131072"] if "op131072" in profs else []) + ab, served=False)
    if hbm is not None:
        row.update(hbm_op=hbm.take(), hbm_counters=counters(core))
    if hasattr(eng, "direct_aot_stats"):
        row["direct_aot_stats"] = eng.direct_aot_stats()
    row["phase"] = "done"
    keeper.stop()
    save()
    _barrier()
    prog_("pd: done")


_DIRECT_AOT_COUNTERS = ("hits", "fast_hits", "template_hits", "dynamo_calls", "compiles", "fallbacks")


def _direct_aot_delta(a0: dict | None, a1: dict | None) -> dict | None:
    if a0 is None or a1 is None or not a1.get("templates"):
        return None
    out: dict = {k: a1.get(k, 0) - a0.get(k, 0) for k in _DIRECT_AOT_COUNTERS}
    r0 = a0.get("fallback_reasons") or {}
    r1 = a1.get("fallback_reasons") or {}
    out["fallback_reasons"] = {rk: rv - r0.get(rk, 0) for rk, rv in r1.items() if rv - r0.get(rk, 0)}
    out["templates"] = a1.get("templates", 0)
    out["regions"] = a1.get("regions", 0)
    return out


# ------------------------------------------------------------------------------------------- analysis (parent)
def _med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


COLL_KINDS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")  # program.COLLECTIVE_KINDS


def decode_term(name: str, kinds, forward: str) -> str:
    """The sim term of one region of a decode step at op granularity: every MTP forward's region is "draft"; a
    region of collectives only is "coll"; otherwise its first compute kind decides (moe_* incl. the fused block's
    router and shared expert, gdn_*, qsa_*, hc_* but the final mix; the rest - embed, PLE, norms, the final mix, the
    head, sampling - is "head")."""
    if forward == "mtp_decode":
        return "draft"
    ks = [k for k in kinds if k not in COLL_KINDS]
    if not ks:
        return "coll"
    k = ks[0]
    for pre, term in (("moe", "moe"), ("gdn", "gdn"), ("qsa", "qsa")):
        if k.startswith(pre):
            return term
    if k.startswith("hc_") and k != "hc_mix_final":
        return "hc"
    return "head"


def main_buckets(a, buckets) -> tuple:
    """(the engine's decode buckets, the main host step's bucket). Without --main-b: the profile's buckets and their
    smallest (B8). With --main-b n: the main step at n only, but the engine is built with the profile's buckets plus
    n, so construction and its self-tests run every decode row count the service runs (PD_DECODE_8C_B16_V2G: T 64 /
    128 / 192 / 384)."""
    if getattr(a, "main_b", 0):
        return tuple(sorted(set(buckets) | {a.main_b})), a.main_b
    return tuple(buckets), min(buckets)


def arm_batch(arm: str, main: int = 8) -> int:
    """Requests per chip of a timing key's arm: "b<n>..." -> n (B10, plan 65's B12 / B16), else the main step (B8;
    --main-b's bucket)."""
    m = re.match(r"b(\d+)", arm or "")
    return int(m.group(1)) if m else main


def arm_chain(arm: str):
    """The device-chain arm of a timing key's arm ("block" / "step", last component), None for the host step."""
    last = (arm or "").split(".")[-1]
    return last if last in CHAIN_ARMS else None


def arm_price(arm: str, C: int):
    """The frozen per-step price of an arm: B10 (plan 56), the chain at B8 (plan 56 job 2, r1 control included), the
    host step at B8 (plan 56 job 1, r1 control included); plan 65's buckets are graded in summary p65 instead."""
    if arm in ("b10", "b10nki"):
        return PRICE_B10.get(C)
    if arm_batch(arm) != 8:
        return None
    return PRICE_JOB2.get(C) if arm_chain(arm) else PRICE.get(C)


def p65_table(t: dict) -> dict:
    """Plan 65 stage 2's table from the analyzed timing keys: per context x batch x path (host step / chain arm) the
    wall / busy / tok/s per chip and the step over the B8 step of the same context and path (B10's cliff: j230 2.10
    at 131k; above CLIFF_RATIO flagged); r1 vs v2 at B8 (the r1 control); plan 65's frozen 131k chain predictions and
    its kill line (B16 > 1.5 x B8)."""
    rows, flags = [], []
    main = {}
    for k, e in t.items():
        if k.startswith("op") or "wall_ms_med" not in e or e.get("arm") in ("b10nki", "nki"):
            continue
        arm = e["arm"]
        moe = "r1" if arm.startswith("r1") else "run"
        path = e.get("chain") or "host"
        main[(e["bucket"], e["batch"], path, moe)] = (k, e)
    for (C, b, path, moe), (k, e) in sorted(main.items()):
        b8 = main.get((C, 8, path, moe))
        r = dict(key=k, bucket=C, batch=b, path=path, moe=moe, wall_ms=e["wall_ms_med"], busy_ms=e.get("busy_ms_med"),
                 tok_s_chip=e.get("tok_s_chip"))
        if b8 and b != 8 and b8[1].get("wall_ms_med"):
            r["vs_b8"] = e["wall_ms_med"] / b8[1]["wall_ms_med"]
            r["per_extra_seq_ms"] = (e["wall_ms_med"] - b8[1]["wall_ms_med"]) / (b - 8)
            if r["vs_b8"] > CLIFF_RATIO:
                flags.append(f"p65: {k} = {r['vs_b8']:.2f} x the B8 step ({b8[0]}): B10's cliff")
        if moe == "run" and b == 8:
            r1 = main.get((C, 8, path, "r1"))
            if r1 and r1[1].get("wall_ms_med"):
                r["r1_wall_ms"] = r1[1]["wall_ms_med"]
                r["v2_minus_r1_ms"] = e["wall_ms_med"] - r1[1]["wall_ms_med"]
        if path != "host" and C == 131072 and moe == "run" and b in P65_CHAIN_131K:
            c, lo, hi = P65_CHAIN_131K[b]
            r.update(pred_ms=c, pred_range=[lo, hi], in_range=lo <= e["wall_ms_med"] <= hi)
        rows.append(r)
    kill = None
    b16, b8 = main.get((131072, 16, "block", "run")), main.get((131072, 8, "block", "run"))
    if b16 and b8 and b8[1].get("wall_ms_med"):
        ratio = b16[1]["wall_ms_med"] / b8[1]["wall_ms_med"]
        kill = dict(ratio=ratio, limit=P65_KILL_RATIO, hit=ratio > P65_KILL_RATIO)
        if kill["hit"]:
            flags.append(f"p65 kill line: the 131k B16 chain step is {ratio:.2f} x B8 (> {P65_KILL_RATIO}; attribute "
                         f"it from the per-region profile before calling it)")
    return dict(rows=rows, kill=kill, flags=flags, predictions_131k_chain=P65_CHAIN_131K, cliff_ratio=CLIFF_RATIO)


def p86_table(t: dict) -> dict:
    """Plan 86 stage 2's table: per context the main host step on v2g ("<C>") against the same step on v2
    ("<C>.v2", the control on the same forks): wall / busy / per forward deltas (ms per step; medians over ranks),
    the busy delta per MoE launch (P86_LAUNCHES), and plan 86's frozen step delta (P86_DELTA_MS)."""
    rows, flags = [], []
    c, lo, hi = P86_DELTA_MS
    nl = sum(P86_LAUNCHES.values())
    for k, e in sorted(t.items()):
        g = t.get(k[:-3]) if k.endswith(".v2") else None
        if not g or e.get("wall_ms_med") is None or g.get("wall_ms_med") is None:
            continue
        r = dict(bucket=e["bucket"], batch=e["batch"], v2g_key=k[:-3], v2_key=k, v2g_wall_ms=g["wall_ms_med"],
                 v2_wall_ms=e["wall_ms_med"], delta_wall_ms=g["wall_ms_med"] - e["wall_ms_med"],
                 v2g_busy_ms=g.get("busy_ms_med"), v2_busy_ms=e.get("busy_ms_med"),
                 v2g_tok_s_chip=g.get("tok_s_chip"), v2_tok_s_chip=e.get("tok_s_chip"),
                 pred_ms=c, pred_range=[lo, hi])
        if g.get("busy_ms_med") is not None and e.get("busy_ms_med") is not None:
            r["delta_busy_ms"] = g["busy_ms_med"] - e["busy_ms_med"]
            r["delta_busy_us_per_launch"] = r["delta_busy_ms"] * 1e3 / nl
        fg, fv = g.get("forwards") or [], e.get("forwards") or []
        if [f["phase"] for f in fg] == [f["phase"] for f in fv]:
            r["delta_forward_ms"] = [dict(phase=a_["phase"], delta_ms=(a_["device_ms_med"] - b_["device_ms_med"])
                                          if a_.get("device_ms_med") is not None and b_.get("device_ms_med")
                                          is not None else None) for a_, b_ in zip(fg, fv)]
        r["in_range"] = lo <= r["delta_wall_ms"] <= hi
        if not r["in_range"]:
            flags.append(f"p86: {k[:-3]} v2g - v2 = {r['delta_wall_ms']:+.2f} ms per step, outside the frozen "
                         f"[{lo}, {hi}] (central {c})")
        rows.append(r)
    if not rows:
        flags.append("p86: no v2g / v2 pair timed (--v2-control skipped or failed)")
    return dict(rows=rows, flags=flags, pred_ms=P86_DELTA_MS, launches_per_step=P86_LAUNCHES)


def analyze_decode(d: dict, key: str) -> dict:
    """One rank's profiled decode section: executions mapped to launches in launch order (count check: executions ==
    launches == host records == steps x launches per step; offset check), per step device busy, per region device ms,
    per forward device ms (verify / MTP pass 1 / pass 2, from the host's per-forward region counts), wall - busy."""
    p = d["profiles"][key]
    if p.get("export_error"):
        return dict(error=p["export_error"])
    if "executions" not in p:
        return dict(error="profile not exported (the deadline stopped the group first)")
    ex, rec, reps = p["executions"], p["rec"], p["reps"]
    fw = d["timing"][key]["fwd"]
    per_step = [sum(f[3] for f in s if f[0] != "sync") for s in fw]
    if len(set(per_step)) != 1:
        return dict(error=f"launches per step vary: {sorted(set(per_step))}")
    n = per_step[0]
    if not (len(ex) == p["launches"] == len(rec) == reps * n):
        return dict(error=f"count check: {len(ex)} executions, {p['launches']} launches, {len(rec)} host records, "
                          f"expected {reps * n} (= {reps} steps x {n})")
    names = [x[2] for x in rec]
    if names[:n] * reps != names:
        return dict(error="launch-order check: region names do not repeat per step")
    steps = [ex[i * n:(i + 1) * n] for i in range(reps)]
    hosts = [rec[i * n:(i + 1) * n] for i in range(reps)]
    best = None
    for ci in (0, 1):
        off = [s[0][0] - h[0][ci] / 1e6 for s, h in zip(steps, hosts)]
        m = statistics.median(off)
        dv = max(abs(o - m) for o in off[1:]) if len(off) > 1 else 0.0
        if best is None or dv < best[0]:
            best = (dv, ci)
    if best[0] > 1.0:
        return dict(error=f"offset check: device-start - host-launch varies by {best[0]:.3f} ms")
    bounds, i0 = [], 0
    for f in fw[0]:
        if f[0] != "sync":
            bounds.append((f[0], i0, i0 + f[3]))
            i0 += f[3]
    walls = d["timing"][key]["wall_ms"]
    busy = [sum(x[2] for x in s) for s in steps]
    fwd_dev = [[sum(x[2] for x in s[b:e]) for _, b, e in bounds] for s in steps]
    syncs = [sum(f[2] - f[1] for f in s if f[0] == "sync") for s in fw]
    gaps = [s[1][0] - s[0][1] for s in steps[1:]] if n > 1 else []  # device: region 1's start - region 0's end
    subm = [sum(f[2] - f[1] for f in s if f[0] != "sync") for s in fw[1:]]  # host: the step's run_regions calls
    return dict(r0_r1_gap_ms=_med(gaps), r0_r1_gap_ms_max=max(gaps) if gaps else None, submit_ms=_med(subm),
        n_per_step=n, offset_check_ms=round(best[0], 3), wall_ms=_med(walls[1:]), busy_ms=_med(busy[1:]),
        wall_minus_busy_ms=_med([w - b for w, b in zip(walls[1:], busy[1:])]), sync_wait_ms=_med(syncs[1:]),
        span_ms=_med([s[-1][1] - s[0][0] for s in steps[1:]]),
        forwards=[dict(phase=ph, regions=e - b, device_ms=_med([f[k] for f in fwd_dev[1:]]))
                  for k, (ph, b, e) in enumerate(bounds)],
        region_ms=[_med([s[k][2] for s in steps[1:]]) for k in range(n)], region_names=names[:n],
        forward_of_region=[ph for ph, b, e in bounds for _ in range(b, e)])


def import_brief(il: dict | None) -> dict | None:
    """The SUMMARY line's view of analyze_import: per arm the realized load, period mean / p90, the importing ranks'
    copy_ / launch ms per round and the put regions' device ms per round; the attribution."""
    if not il:
        return None
    arms = {}
    for k, v in (il.get("arms") or {}).items():
        if v.get("error"):
            arms[k] = dict(error=str(v["error"])[:200])
            continue
        hi, dv = v.get("host_importing") or {}, v.get("device") or {}
        arms[k] = dict(mb=v.get("realized_mb"), period=(v.get("period_ms") or {}).get("mean"),
                       p90=(v.get("period_ms") or {}).get("p90"), copy=(hi.get("copy") or {}).get("mean"),
                       launch=(hi.get("launch") or {}).get("mean"), book=(hi.get("book") or {}).get("mean"),
                       put_dev=(dv.get("put_busy_ms_round") or {}).get("mean"),
                       skew=(v.get("launch_skew_ms") or {}).get("mean"), place=v.get("place", "free"),
                       launch_ms=(v.get("launch_ms") or {}).get("mean"),
                       main_cpu=((v.get("threads") or {}).get("main_cpu") or {}).get("mean"),
                       others_cpu=((v.get("threads") or {}).get("others_cpu") or {}).get("mean"))
    return dict(arms=arms, attribution=il.get("attribution"), placement=(il.get("info") or {}).get("placement"),
                errors=il.get("errors") or None)


def front_ab(timing: dict) -> dict:
    """--front-ab: the fused QSA front's in-block saving, nki minus fused, per pair (B8 "131072" vs "131072.nki", B10
    "131072.b10" vs "131072.b10nki"): wall / busy per step, per forward (verify: 12 QSA layers at B x 3 rows; MTP
    pass 1: the MTP layer at B x 3; pass 2: the MTP layer at B rows), and per block region of the verify forward (one
    QSA layer each: the median is the per-layer in-block saving at B x 3 rows)."""
    out = {}
    for fk, nk, rows in (("131072", "131072.nki", (24, 8)), ("131072.b10", "131072.b10nki", (30, 10))):
        f, n = timing.get(fk) or {}, timing.get(nk) or {}
        if not f.get("forwards") or not n.get("forwards"):
            continue

        def d(x, y):
            return round(y - x, 3) if x is not None and y is not None else None

        e = dict(rows_verify=rows[0], rows_pass2=rows[1], wall_ms=d(f.get("wall_ms_med"), n.get("wall_ms_med")),
                 busy_ms=d(f.get("busy_ms_med"), n.get("busy_ms_med")),
                 forwards=[dict(phase=a_["phase"], fused_ms=a_["device_ms_med"], nki_ms=b_["device_ms_med"],
                                saving_ms=d(a_["device_ms_med"], b_["device_ms_med"]))
                           for a_, b_ in zip(f["forwards"], n["forwards"])])
        fr = [r for r in f.get("regions") or [] if r["forward"] == "decode"]
        nr = [r for r in n.get("regions") or [] if r["forward"] == "decode"]
        if fr and len(fr) == len(nr):
            sv = [d(a_["device_ms_med"], b_["device_ms_med"]) for a_, b_ in zip(fr, nr)]
            e["verify_region_saving_ms"] = sv
            e["verify_region_saving_ms_med"] = _med(sv)
        out[fk] = e
    return out


def v2g_pipe_self_test(cases) -> dict | None:
    """Plan 127: a rank's start-up self-test cases of the pipelined v2g variants (moe_decode_v2g.self_test: every case
    bit for bit today's kernel and on a second NEFF, a >= 2-trip hot case); None without any."""
    pc = [m for m in (cases or []) if isinstance(m, dict) and "ctl_rows_differ" in m]
    if not pc:
        return None
    keys = ("ctl_rows_differ", "ctl_ids_differ", "neff2_rows_differ", "neff2_ids_differ")
    return dict(ok=(all(m.get(k) == 0 for m in pc for k in keys) and any(m.get("case") == "hot_x2" for m in pc)),
                rows=sorted({m["T"] for m in pc}), cases=len(pc), s=round(sum(m.get("secs") or 0 for m in pc), 1),
                neff2_rows=sorted({m["T"] for m in pc if "neff2_rows_differ" in m}),
                hot_x2_rows=sorted({m["T"] for m in pc if m.get("case") == "hot_x2"}),
                variants=sorted({f"{m.get('pipe')}={m.get('control')}" for m in pc}))


def rs_summary(S: dict, have: list, a) -> dict:
    """plan 106 (--rs-ab) / plan 127 (--v2g-ab): per batch the busy / wall per step of each arm, flag 0 - flag 1 (each
    flag's arms averaged) against the frozen predictions, GO / KILL, and the bit-for-bit evidence: the start-up
    self-test, the suites across the flags (oracle verify logits, host ids), the timed steps' emitted ids across every
    arm of a batch."""
    T, B, arm = S.get("timing") or {}, a.main_b, (a.chain[0] if a.chain else None)
    kind = getattr(a, "ab_kind", "ranksplit")
    built = (((have[0].get("rowsel_ab") or {}).get("built") if have else None) or "dma") if kind == "rowsel" \
        else None
    AL = ab_lines(kind, built)
    out = dict(kind=kind, predictions=dict(busy_saved_ms={str(k): list(v) for k, v in AL["pred"].items()},
                                           central_ms=AL["central"],
                                           go_saved_ms={str(k): v for k, v in AL["go"].items()},
                                           kill_b24_saved_ms=AL["kill_b24"]),
               batches={}, bit_differences=[])
    if kind == "v2g":
        st = [v2g_pipe_self_test(d.get("fused_moe_self_test")) for d in have]
        out["pairs"] = (have[0].get("v2g_ab") or {}).get("pairs") if have else None
    else:
        st = [d.get("row_select_self_test" if kind == "rowsel" else "qsa_ranksplit_self_test") for d in have]
    ok_st = [x for x in st if isinstance(x, dict) and x.get("ok")]
    x0 = next((x for x in st if isinstance(x, dict)), None)
    out["self_test"] = dict(ranks=len([x for x in st if x]), passed=len(ok_st), rows=(x0 or {}).get("rows"),
                            C=(x0 or {}).get("C"), s_max=max((x.get("s") or 0 for x in ok_st), default=None),
                            per_rows={k: v for k, v in (x0 or {}).items() if k.startswith("R")})
    if len(ok_st) != WORLD:
        out["bit_differences"].append(f"start-up self-test passed on {len(ok_st)} of {WORLD} ranks")
    switch_ok = True
    if kind == "v2g":  # plan 127: the checks per rank, and the pair each switch left in force (rank 0's record)
        out["self_test"].update({k: (x0 or {}).get(k) for k in ("cases", "neff2_rows", "hot_x2_rows", "variants")})
        pairs = out.get("pairs") or {}
        sw = ((have[0].get("rs_ab") or {}).get("switches") or []) if have else []
        out["switches"] = [dict(flag=x.get("flag"), ok=x.get("ok"), restored=x.get("restored"),
                                **((x.get("front_reads_tp_rank") or {}).get("v2g") or {}),
                                compiles=(x.get("front_reads_tp_rank") or {}).get("compiles")) for x in sw]
        switch_ok = all([x.get("served"), x.get("large") or ""] == list(pairs.get(str(x["flag"])) or [])
                        for x in out["switches"])
    elif kind == "rowsel":  # plan 165: the slice each switch left in force (rank 0's records, the build's first)
        r0 = (have[0].get("rs_ab") or {}) if have else {}
        recs = ([dict(flag=1, ok=True, restored=None, front_reads_tp_rank=r0["built_flag1"])]
                if r0.get("built_flag1") else []) + list(r0.get("switches") or [])
        out["switches"] = [dict(flag=x.get("flag"), ok=x.get("ok"), restored=x.get("restored"),
                                reads=x.get("front_reads_tp_rank"),
                                slice_ok=rowsel_switch_ok(x, built) if x.get("ok") else None) for x in recs]
        switch_ok = bool(r0.get("built_flag1")) and all(x["slice_ok"] for x in out["switches"] if x.get("ok"))
    su = [(d.get("rs_ab") or {}).get("suites") for d in have]
    s0 = next((x for x in su if x), None)
    out["suites"] = None if s0 is None else dict(equal=s0.get("equal"), cmp={k: v.get("equal") for k, v in
                                                                            (s0.get("cmp") or {}).items()},
                                                 flag1_oracle=(s0.get("flag1") or {}).get("oracle"),
                                                 flag0_oracle=((s0.get("flag0") or {}) or {}).get("oracle"),
                                                 logits_steps=(s0.get("cmp") or {}).get("oracle_logits", {}).get("steps"))
    if s0 is None or not s0.get("equal"):
        out["bit_differences"].append(f"suites across the flags: {None if s0 is None else s0.get('cmp')}")
    by_rank = {d["rank"]: d for d in have}
    for C in a.chain_buckets:
        for b in tuple(dict.fromkeys(x for x in (B, a.rs_b) if x)):
            tag = "" if b == B else f".b{b}"
            arms = {}
            for k in sorted(T):
                m = re.fullmatch(rf"{C}{re.escape(tag)}\.rs([01])(b*)\.{re.escape(arm or '')}", k)
                if m:
                    e = T[k]
                    arms[f"rs{m.group(1)}{m.group(2)}"] = dict(key=k, flag=int(m.group(1)), busy_ms=e.get("busy_ms_med"),
                                                               wall_ms=e.get("wall_ms_med"),
                                                               wall_ms_rank0=e.get("wall_ms_rank0"),
                                                               span_ms=e.get("span_ms_med"), ranks_ok=e.get("ranks_ok"))
            row = dict(bucket=C, batch=b, arms=arms)

            def mean_of(f, fld):
                v = [x[fld] for x in arms.values() if x["flag"] == f and x.get(fld) is not None]
                return sum(v) / len(v) if v else None
            for fld in ("busy_ms", "wall_ms"):
                f0, f1 = mean_of(0, fld), mean_of(1, fld)
                row[f"{fld}_flag0"], row[f"{fld}_flag1"] = f0, f1
                row[f"{fld}_saved"] = (f0 - f1) if f0 is not None and f1 is not None else None
            # the timed steps' emitted ids: every arm of this batch against the first, rank by rank
            ref = next(iter(arms.values()), {}).get("key")
            neq = []
            for nm, x in arms.items():
                for r, d in by_rank.items():
                    t0_ = ((d.get("timing") or {}).get(ref) or {}).get("ids_digest")
                    t1_ = ((d.get("timing") or {}).get(x["key"]) or {}).get("ids_digest")
                    if not t0_ or t0_ != t1_:
                        neq.append((nm, r))
            row["ids_equal"] = bool(arms) and not neq
            row["ids_differ"] = neq[:8]
            if arms and neq:
                out["bit_differences"].append(f"{C}{tag}: timed ids differ from {ref} on {neq[:4]}")
            pr = AL["pred"].get(b)
            if pr and row["busy_ms_saved"] is not None:
                row["pred_busy_saved_ms"] = list(pr)
                row["in_pred"] = pr[0] <= row["busy_ms_saved"] <= pr[1]
            out["batches"][f"{C}.b{b}"] = row
    b24 = next((r for r in out["batches"].values() if r["batch"] == B), None)
    b16 = next((r for r in out["batches"].values() if r["batch"] == a.rs_b), None)
    bits = not out["bit_differences"]
    s24 = (b24 or {}).get("busy_ms_saved")
    s16 = (b16 or {}).get("busy_ms_saved")
    if not switch_ok:
        out["verdict"] = "INVALID (a --v2g-ab switch left another served pair in force)"
    elif not bits or (s24 is not None and s24 < AL["kill_b24"]):
        out["verdict"] = "KILL"
    elif bits and s24 is not None and s16 is not None and s24 >= AL["go"][24] and s16 >= AL["go"][16]:
        out["verdict"] = "GO"
    else:
        out["verdict"] = "neither (incomplete or between the lines)"
    out["verdict_inputs"] = dict(b24_busy_saved_ms=s24, b16_busy_saved_ms=s16, bitwise=bits, switches_ok=switch_ok)
    if kind == "rowsel":  # plan 165's own lines (medians over a flag's arms; evidence told from missing evidence)
        rowsel_verdict(out, S, have, switch_ok)
    return out


def summarize(out: Path, rc: int, a) -> dict:
    ranks = []
    for r in range(WORLD):
        f = out / f"pd_rank{r}.json"
        ranks.append(json.loads(f.read_text()) if f.is_file() else None)
    S = dict(rc=rc, env=env_meta(), args={k: v for k, v in vars(a).items() if k != "cores"}, cores=a.cores,
             predictions=dict(step_ms=PRICE, kill_131k_ms=KILL_RATIO * PRICE[131072],
                              flag_131k_ms=FLAG_RATIO * PRICE[131072], al_band=AL_BAND, sim_terms_131k=SIM_TERMS_131K),
             kills=[], flags=[])
    suites = json.loads((out / "pd_suites.json").read_text()) if (out / "pd_suites.json").is_file() else {}
    S["suites"] = suites
    have = [d for d in ranks if d]
    s1_err = [(d["rank"], d["s1_error"][:600]) for d in have if d.get("s1_error")]
    if s1_err or len(have) < WORLD:
        S["kills"].append(dict(line=1, why="S1 error" if s1_err else f"{WORLD - len(have)} ranks wrote nothing",
                               detail=s1_err[:4]))
    wf = [(d["rank"], d["warmup_failed"][:3]) for d in have if d.get("warmup_failed")]
    if wf:
        S["kills"].append(dict(line=1, why=f"warm-up compile error on {len(wf)} ranks (a served shape)",
                               detail=wf[:2]))
    if have:
        d0 = have[0]
        S["ncc_failed"] = {d["rank"]: d["ncc_failed"] for d in have if d.get("ncc_failed")}  # outputs ncc_failed/
        S["experiment_warmups"] = {k: d0.get(k) for k in ("chain_warmup_s", "chain_warmup_failed", "b10_warmup_s",
                                                          "b10_warmup_failed", "b10nki_warmup_s",
                                                          "b10nki_warmup_failed") if d0.get(k) is not None}
        S["experiment_warmups"].update({k: v for k, v in d0.items()  # plan 65's buckets and the r1 control
                                        if re.match(r"(b\d+|r1)(\.\w+)?_warmup_(s|failed)$", k)})
        fpd = (d0.get("qsa_decode_self_test") or {}).get("front_pd")
        pcs = [d.get("pool_check") for d in have if d.get("pool_check")]
        S["pool_check"] = dict(ranks=len(pcs), ok=sum(bool(p["ok"]) for p in pcs),
                               s_max=max((p.get("s") or 0.0) for p in pcs),
                               bad={d["rank"]: d["pool_check"].get("layers") for d in have
                                    if d.get("pool_check") and not d["pool_check"]["ok"]}) if pcs else None
        S["direct_aot_enabled"] = d0.get("direct_aot_enabled")
        S["direct_aot_stats"] = d0.get("direct_aot_stats")
        S["s1"] = dict(fused_moe=d0.get("fused_moe_self_test"), gdn_decode=d0.get("gdn_decode"),
                       g1=d0.get("g1_self_test"), qsa_decode_scores=d0.get("qsa_decode_scores"),
                       qsa_decode={k: v for k, v in (d0.get("qsa_decode_self_test") or {}).items()
                                   if not isinstance(v, (list, dict))},
                       qsa_front_pd={k: v for k, v in fpd.items() if not isinstance(v, (list, dict))}
                       if isinstance(fpd, dict) else fpd)
    for d in have:  # a rank stopped before its export: the peak of the samples it saved
        if "hbm_peak_bytes" not in d:
            d["hbm_peak_bytes"] = max([d[k][0] for k in d if k.startswith("hbm_") and isinstance(d[k], list)
                                       and d[k]] or [0])
    S["per_rank"] = [dict(rank=d["rank"], core=d["core"], chip=d["chip"], construct_s=d.get("construct_s"),
                          warmup_s=d.get("warmup_s"), op_warmup_s=d.get("op_warmup_s"),
                          session_build_s=d.get("session_build_s"),
                          hbm_peak_gb=round(d.get("hbm_peak_bytes", 0) / 1e9, 3),
                          hbm_op_pass_gb=round(d["hbm_op"][0] / 1e9, 3) if d.get("hbm_op") else None,
                          weight_gb=round(d.get("weight_bytes", 0) / 1e9, 3), phase=d.get("phase"),
                          fails=d.get("fails")) for d in have]
    S["hbm_peak_gb_max"] = max((x["hbm_peak_gb"] for x in S["per_rank"]), default=None)
    # per phase, the max over ranks (op: the operator pass's own NEFFs, outside the peak), and the KV pool that would
    # put the peak at HBM_TARGET (the pool's bytes scale with num_blocks; everything else is held fixed)
    S["hbm_phase_gb_max"] = {k[4:]: round(max(d[k][0] for d in have if d.get(k)) / 1e9, 3)
                             for k in ("hbm_constructed", "hbm_warm", "hbm_suites", "hbm_timing", "hbm_after_timing",
                                       "hbm_op", "hbm_front_ab", "hbm_import") if any(d.get(k) for d in have)}
    nb = next((d for d in have if d.get("num_blocks") and d.get("kv_pool_bytes")), None)
    if nb is not None and any(d.get("hbm_peak_bytes") for d in have):
        blk = nb["kv_pool_bytes"] / nb["num_blocks"]
        peak = max(d["hbm_peak_bytes"] for d in have)
        if nb.get("num_blocks_override"):
            S["flags"].append(f"KV pool {nb['num_blocks']} blocks (--num-blocks), not the served profile's "
                              f"{nb.get('profile_num_blocks')}: the served pool shape is not what this run proved")
        S["kv_pool"] = dict(num_blocks=nb["num_blocks"], num_slots=nb.get("num_slots"), block_bytes=round(blk),
                            target_gb=HBM_TARGET / 1e9,
                            num_blocks_at_target=nb["num_blocks"] + int((HBM_TARGET - peak) // blk))
    S["cold_warmup_s_max"] = max((x["warmup_s"] or 0 for x in S["per_rank"]), default=None)
    S["construct_s_max"] = max((x["construct_s"] or 0 for x in S["per_rank"]), default=None)
    for d in have:
        if d["hbm_peak_bytes"] > HBM_KILL and not any(str(f).startswith("HBM") for f in d.get("fails") or []):
            d.setdefault("fails", []).append(f"HBM peak {d['hbm_peak_bytes'] / 1e9:.2f} GB > 24.6 GB")
        for f in d.get("fails") or []:
            if f.startswith(("HBM", "warm-up")):
                S["kills"].append(dict(line=4, rank=d["rank"], why=f))
            else:
                S["flags"].append(f"rank {d['rank']}: {f}")
    late = [d["rank"] for d in have if d.get("s1") == "pass" and d.get("phase") not in ("timed", "done")]
    if late:
        S["flags"].append(f"ranks {late[:8]} stopped before timing completed (rank logs have the traceback)")
    if rc == 124:
        S["kills"].append(dict(line=4, why="watchdog stall (no progress for --stall-s)"))
    elif rc == 125:
        S["flags"].append(f"deadline: the group was stopped {a.deadline_s:.0f} s after the spawn; sections not saved "
                          f"by then are missing (phase per rank in per_rank)")
    S["forks"] = "distinct" if any(d.get("distinct_forks") for d in have) else "copies"  # --distinct-forks
    drop = sorted({C for d in have for C in d.get("dropped_buckets") or ()})
    if drop:
        S["flags"].append(f"--big-after-s: buckets {drop} dropped (sessions not built past the next bucket in time)")
    ran = set(getattr(a, "suites", SUITES))  # --suites: a suite not asked for is not missing
    mt = suites.get("mtp_self_test")
    if mt is not None and not mt.get("passed"):
        S["kills"].append(dict(line=1, why=f"MTP protocol self-test failed: {mt.get('problems')}"))
    elif mt is None and suites and "mtp" in ran:
        S["kills"].append(dict(line=1, why=f"MTP protocol self-test did not complete: {suites.get('mtp_error')}"))
    o = suites.get("oracle")
    if o:
        below = [(g, x["decode"]) for g, x in enumerate(o.get("per_group") or [dict(decode=o["decode"])])
                 if x["decode"]["strong_misses"] or x["decode"]["clear_agreement"] < 0.95]
        if below:
            S["kills"].append(dict(line=2, why=f"S4 below the bar in groups {[g for g, _ in below]}: {below[:2]} "
                                               f"(prefill control: {o['prefill']}; run the margin protocol before any "
                                               f"kernel change)"))
        if o.get("groups_differ_strong"):
            S["flags"].append(f"{o['groups_differ_strong']} of {o.get('groups_differ_positions')} cross-group top-1 "
                              f"differences have a decode margin >= {STRONG_M} in some group (not near-ties)")
    elif suites and "oracle" in ran:
        S["kills"].append(dict(line=2, why=f"S4 did not complete: {suites.get('oracle_error')}"))
    dd = suites.get("dd")
    if dd is not None and not dd["equal"]:
        S["kills"].append(dict(line=3, why="D1 != D2", detail=dd["diffs"]))
    elif dd is None and suites and "dd" in ran:
        S["flags"].append(f"D1/D2 did not complete: {suites.get('dd_error')}")
    al = suites.get("al")  # plan 51's natural control (al_oracle: job 1's prompts, report only)
    if al:
        if al["greedy"]["al"] < AL_GREEDY_KILL:
            S["kills"].append(dict(line=6, why=f"greedy AL {al['greedy']['al']:.3f} < {AL_GREEDY_KILL}"))
        if not AL_BAND[0] <= al["sampled"]["al"] <= AL_BAND[1]:
            S["flags"].append(f"sampled AL {al['sampled']['al']:.3f} outside {AL_BAND}")
    try:  # the reference's MTP top-1 acceptance on the oracle sequences (context for the AL suite)
        S["oracle_ref_mtp_top1_acceptance"] = {
            n: json.loads((ORACLE_DIR / f"{n}.json").read_text()).get("mtp_top1_acceptance") for n in ORACLE_NAMES}
    except (OSError, ValueError):
        pass
    S["timing"] = {}
    keys = sorted({k for d in have for k in d.get("profiles", {})})
    al_s = al["sampled"]["al"] if al else 2.06
    for key in keys:
        per = {d["rank"]: analyze_decode(d, key) for d in have if key in d.get("profiles", {})}
        ok = {r: v for r, v in per.items() if "error" not in v}
        e = dict(ranks_ok=len(ok), problems={r: v["error"] for r, v in per.items() if "error" in v})
        base, _, arm = key.partition(".")  # "<C>" / "op<C>": the host step at B8; "<C>.<arm>": job 2's arms
        nb = arm_batch(arm, getattr(a, "main_b", 0) or 8)
        if ok:
            r0 = ok[min(ok)]
            n = r0["n_per_step"]
            C = int(base[2:]) if base.startswith("op") else int(base)
            wall = r0["wall_ms"]
            price = arm_price(arm, C) if not getattr(a, "main_b", 0) else None  # the prices are B8 steps
            e.update(bucket=C, arm=arm or ("op" if base.startswith("op") else "host"), batch=nb, price_ms=price,
                     chain=arm_chain(arm),
                     wall_ms_rank0=wall,
                     wall_ms_med=_med([v["wall_ms"] for v in ok.values()]),
                     busy_ms_max=max(v["busy_ms"] for v in ok.values()),
                     busy_ms_min=min(v["busy_ms"] for v in ok.values()),
                     busy_ms_med=_med([v["busy_ms"] for v in ok.values()]),
                     wall_minus_busy_ms_med=_med([v["wall_minus_busy_ms"] for v in ok.values()]),
                     sync_wait_ms_rank0=r0["sync_wait_ms"],
                     span_ms_med=_med([v["span_ms"] for v in ok.values()]),
                     r0_r1_gap_ms_med=_med([v.get("r0_r1_gap_ms") for v in ok.values()]),
                     r0_r1_gap_ms_max=max((v["r0_r1_gap_ms_max"] for v in ok.values()
                                           if v.get("r0_r1_gap_ms_max") is not None), default=None),
                     submit_ms_rank0=r0.get("submit_ms"),
                     forwards=[dict(f, device_ms_med=_med([v["forwards"][k]["device_ms"] for v in ok.values()]))
                               for k, f in enumerate(r0["forwards"])],
                     tok_s_chip=nb * al_s / wall * 1e3 if wall else None, al_used=al_s,
                     regions=[dict(name=r0["region_names"][k], forward=r0["forward_of_region"][k],
                                   device_ms_med=_med([v["region_ms"][k] for v in ok.values()]),
                                   device_ms_min=min(v["region_ms"][k] for v in ok.values()),
                                   device_ms_max=max(v["region_ms"][k] for v in ok.values())) for k in range(n)])
            if key.startswith("op"):
                kinds = {}
                for ph, lst in (have[0].get("op_regions") or {}).items():
                    for nm, kd in lst:
                        kinds[(ph, nm)] = kd
                terms = {}
                for rg in e["regions"]:
                    kd = kinds.get((rg["forward"], rg["name"]), [rg["name"]])
                    t = decode_term(rg["name"], kd, rg["forward"])
                    terms[t] = terms.get(t, 0.0) + (rg["device_ms_med"] or 0.0)
                terms["entry_host"] = (e["wall_ms_med"] or 0) - (e["busy_ms_med"] or 0)
                e["terms_ms"] = terms
                e["vs_sim"] = {t: dict(measured=round(terms.get(t, 0.0), 3), sim=s) for t, s in SIM_TERMS_131K.items()}
            elif price and wall:
                e["ratio_vs_price"] = wall / price
            if arm in CHAIN_ARMS:  # the job-2 price includes G1 (not in the chain alone: ~ +3.4 ms at 36 GDN layers)
                e["price_note"] = "job 2 price (G1 included)"
            la_r0 = (have[0].get("timing") or {}).get(key, {}).get("lookahead")
            if la_r0 is not None:
                e["lookahead"] = la_r0
            da_r0 = (have[0].get("timing") or {}).get(key, {}).get("direct_aot")
            if da_r0 is not None:
                e["direct_aot"] = da_r0
        S["timing"][key] = e
    S["front_ab"] = front_ab(S["timing"])
    if getattr(a, "decode_b", ()) or getattr(a, "r1_control", False) or getattr(a, "moe_v2", False):
        S["p65"] = p65_table(S["timing"])
        S["flags"] += S["p65"]["flags"]
    if getattr(a, "v2_control", False):
        S["p86"] = p86_table(S["timing"])
        S["p86"]["control"] = dict(
            warmup_s=max((d.get("v2_warmup_s") or 0 for d in have), default=None),
            warmup_failed=next((d["v2_warmup_failed"] for d in have if d.get("v2_warmup_failed")), None),
            skipped=next((d["v2_control_skipped"] for d in have if d.get("v2_control_skipped")), None),
            errors={d["rank"]: d["v2_control_error"]["error"] for d in have if d.get("v2_control_error")})
        if S["p86"]["control"]["errors"]:
            S["flags"].append(f"p86: the v2 control raised on ranks {sorted(S['p86']['control']['errors'])[:8]}")
        S["flags"] += S["p86"]["flags"]
    host = {k: v.get("wall_ms_med") for k, v in S["timing"].items() if v.get("arm") == "host"}
    S["chain_vs_host"] = {k: dict(wall_ms_med=v.get("wall_ms_med"), host_wall_ms_med=host.get(k.split(".")[0]),
                                  ratio=(v["wall_ms_med"] / host[k.split(".")[0]]
                                         if v.get("wall_ms_med") and host.get(k.split(".")[0]) else None),
                                  busy_ms_med=v.get("busy_ms_med"), sync_wait_ms_rank0=v.get("sync_wait_ms_rank0"))
                          for k, v in S["timing"].items() if v.get("arm") in CHAIN_ARMS + ("b10",)}
    ch = suites.get("chain")
    if ch:  # plan 56 job 2's bar: device acceptance gives bitwise the host path's ids (S4 / AL prompts), D1 == D2
        for arm, r_ in ch["arms"].items():
            if not r_.get("passed"):
                bad = {k: v for k, v in r_.items() if isinstance(v, dict) and v.get("equal") is False}
                S["flags"].append(f"chain {arm} failed its suite: error {r_.get('error')}, MTP self-test "
                                  f"{(r_.get('mtp_self_test') or {}).get('passed')}, unequal {sorted(bad)}")
    elif suites.get("chain_error"):
        S["flags"].append(f"chain suite raised: {suites['chain_error']}")
    for k, v in (suites.get("timing_arm_errors") or {}).items():
        S["flags"].append(f"timing arm {k} raised: {v.get('error')}")
    if any(d.get("import_load") for d in have):  # plan 98's import-load arms
        S["import_load"] = analyze_import(have)
        for k, v in (S["import_load"].get("arms") or {}).items():
            if v.get("error"):
                S["flags"].append(f"import arm {k} raised: {str(v['error'])[:300]}")
            elif v.get("device_errors"):
                S["flags"].append(f"import arm {k}: device attribution failed on {v['device_errors'].get('n')} ranks")
        if S["import_load"].get("errors"):
            S["flags"].append(f"import-load arms raised: {list(S['import_load']['errors'].values())[0]}")
    if any(d.get("la_ab") for d in have):  # plan 118's --la-ab arms (raw rows stay in pd_rank<r>.json)
        try:
            S["la_ab"] = la_summary(have, a)
        except Exception as e:  # noqa: BLE001 - the summary of the other parts still prints
            S["la_ab"] = dict(error=f"la_summary raised {type(e).__name__}: {str(e)[:300]}")
        S["flags"] += [f"plan 118 KILL: {x}" for x in (S["la_ab"].get("kill") or {}).get("stop") or ()]
        if S["la_ab"].get("errors"):
            S["flags"].append(f"plan 118 arms raised: {str(list(S['la_ab']['errors'].values())[0])[:300]}")
    if any(d.get("ple_ab") for d in have):  # plan 141's --ple-ab arms (raw rows stay in pd_rank<r>.json)
        try:
            S["ple_ab"] = ple_summary(have, a)
        except Exception as e:  # noqa: BLE001 - the summary of the other parts still prints
            S["ple_ab"] = dict(error=f"ple_summary raised {type(e).__name__}: {str(e)[:300]}")
        S["flags"] += [f"plan 141 KILL: {x}" for x in (S["ple_ab"].get("kill") or {}).get("stop") or ()]
        if S["ple_ab"].get("errors"):
            S["flags"].append(f"plan 141 arms raised: {str(list(S['ple_ab']['errors'].values())[0])[:300]}")
    h = S["timing"].get("131072")
    if h and h.get("ratio_vs_price"):
        if h["ratio_vs_price"] > KILL_RATIO:
            S["kills"].append(dict(line=5, why=f"131k step {h['wall_ms_rank0']:.1f} ms = {h['ratio_vs_price']:.2f}x "
                                               f"the matched price {PRICE[131072]} ms; check the op pass's "
                                               f"attribution (timing.op131072.vs_sim) before calling it a sim gap"))
        elif h["ratio_vs_price"] < FLAG_RATIO:
            S["flags"].append(f"131k step below {FLAG_RATIO}x the price ({h['ratio_vs_price']:.2f}x)")
    if have and have[0].get("timing", {}).get("mixed"):
        m = have[0]["timing"]["mixed"]["wall_ms"]
        S["mixed"] = dict(wall_ms_med=_med(m), steps=len(m), depths="3 x 15872, 3 x 65024, 2 x 130048 (131k bucket)")
    pk = suites.get("passkey")
    if pk:
        try:
            from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

            tok = load_tokenizer(a.model_dir)
            for g, v in pk.items():
                v["text"] = tok.decode(v["ids"])
                v["found"] = PASSKEY in v["text"]
            if not all(v["found"] for v in pk.values()):
                S["flags"].append("passkey missing in groups " + ",".join(g for g, v in pk.items() if not v["found"]))
        except Exception as e:  # noqa: BLE001
            S["flags"].append(f"passkey decode failed: {e}")
    if getattr(a, "rs_ab", ()):  # plan 106
        try:
            S["rs_ab"] = rs_summary(S, have, a)
            S["rs_ab"]["warmups_s"] = {k: v for k, v in (have[0] if have else {}).items()
                                       if re.match(r"rs\d+_f\d_(host|chain)_warmup_(s|failed)$", k)}
            S["rs_ab"]["rank0"] = {k: v for k, v in ((have[0] if have else {}).get("rs_ab") or {}).items()
                                   if k in ("switches", "skipped", "error", "suites_error")}
            if S["rs_ab"]["bit_differences"]:
                S["flags"].append(f"plan 106: bit differences: {S['rs_ab']['bit_differences'][:3]}")
                if getattr(a, "ab_kind", "") == "v2g":  # plan 127's kill line: any bit difference
                    S["kills"].append(dict(line="v2g-ab", why="bit differences",
                                           detail=S["rs_ab"]["bit_differences"][:4]))
            if getattr(a, "ab_kind", "") == "rowsel":  # plan 165's correctness / HBM kills and INVALID exit non-zero
                S["kills"] += rowsel_kills(S["rs_ab"])
        except Exception as e:  # noqa: BLE001
            S["rs_ab"] = dict(error=f"{type(e).__name__}: {str(e)[:400]}")
            if getattr(a, "ab_kind", "") == "rowsel":
                S["rs_ab"]["verdict"] = f"INVALID: the summary raised {S['rs_ab']['error'][:300]}"
                S["kills"].append(dict(line="rowsel-ab", why=S["rs_ab"]["verdict"]))
    return S


# ------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warm-steps", type=int, default=5)
    ap.add_argument("--mixed-steps", type=int, default=20)
    ap.add_argument("--op-steps", type=int, default=8)
    ap.add_argument("--al-tokens", type=int, default=512, help="AL tokens per request on plan 51's prompts")
    ap.add_argument("--dd-tokens", type=int, default=128)
    ap.add_argument("--passkey-tokens", type=int, default=64)
    ap.add_argument("--buckets", default=",".join(map(str, BUCKETS)), help="context buckets warmed and timed")
    ap.add_argument("--stall-s", type=float, default=1200.0, help="watchdog: no progress for this long kills the group")
    ap.add_argument("--cold-max-s", type=float, default=7200.0, help="warm-up longer than this is a kill line")
    ap.add_argument("--op-after-s", type=float, default=6000.0, help="skip the op pass when the job is past this")
    ap.add_argument("--deadline-s", type=float, default=8400.0,
                    help="stop the rank group this long after the spawn and summarize what was saved (job timeout 150 min)")
    ap.add_argument("--no-op", action="store_true")
    ap.add_argument("--pool-check", action="store_true", help="the opt-in decode whole-pool check after warm-up")
    ap.add_argument("--op-b10", action="store_true", help="the op pass times the 131k B10 step too (--b10-buckets)")
    ap.add_argument("--time-after-dd-fail", action="store_true", help="time even when D1 != D2 (kill line 3)")
    ap.add_argument("--chain", default="", help="job 2: device-chain arms (comma list of block, step)")
    ap.add_argument("--chain-buckets", default="65536,131072", help="buckets the chain arms are timed at (and 16k)")
    ap.add_argument("--lookahead", action="store_true",
                    help="time chain arms using served decode_prepare/decode_launch/decode_complete overlap")
    ap.add_argument("--b10-buckets", default="", help="job 2: B10 timing (host step) at these buckets")
    ap.add_argument("--eq-tokens", type=int, default=128, help="tokens per request of the chain ids-equality suite")
    ap.add_argument("--g1", action="store_true", help="job 2: plan 46's G1 GDN decode core (gdn_decode g1)")
    ap.add_argument("--qsa-front-pd", action="store_true",
                    help="job 2: plan 58's fused QSA decode front (qsa_decode_scores fused_pd_v4)")
    ap.add_argument("--front-ab", action="store_true",
                    help="with --qsa-front-pd: last, the 131k B8 / B10 steps again with the nki front (in-block A/B)")
    ap.add_argument("--front-ab-after-s", type=float, default=7200.0, help="skip the front A/B past this")
    ap.add_argument("--single-slot", action="store_true", help="with --g1: the PLE window, one state slot per request")
    ap.add_argument("--drop-classic", action="store_true", help="with --g1: drop the classic GDN in / out layouts")
    ap.add_argument("--num-blocks", type=int, default=0,
                    help="KV pool local blocks (default: the served profile's; another value is flagged)")
    ap.add_argument("--profile", default="PD_DECODE_8C",
                    help="the decode engine profile: PD_DECODE_8C (B8), PD_DECODE_8C_B16 (buckets 8 / 16, v2 MoE) or "
                         "PD_DECODE_8C_B16_V2G (plan 86: the v2g MoE)")
    ap.add_argument("--distinct-forks", action="store_true",
                    help="timing forks primed by distinct chunks (B16: 48 distinct verify rows per group, not 16 "
                         "copies of 3; real-traffic MoE routing)")
    ap.add_argument("--dd-b", type=int, default=0,
                    help="D1/D2's full passes at this decode bucket (one of --decode-b, warmed at 16k; default B8)")
    ap.add_argument("--big-after-s", type=float, default=0.0,
                    help="drop the largest bucket when the session build passes the next one after this (0: never)")
    ap.add_argument("--suites", default="all",
                    help=f"the suites to run (comma list of {', '.join(SUITES)}; 'all' or 'none')")
    ap.add_argument("--moe-v2", action="store_true", help="plan 65: moe_routed fused_decode_v2 for the whole run")
    ap.add_argument("--main-b", "--batch", dest="main_b", type=int, default=0,
                    help="plan 86: the main host step at this decode bucket only (16/24/32: no smaller-B timing; the "
                         "engine keeps the profile's buckets: S1 at every served row count)")
    ap.add_argument("--warm-extra", default="",
                    help="plan 86: served decode shapes B:C added to the fatal warm-up (comma list, e.g. 8:131072)")
    ap.add_argument("--v2-control", action="store_true",
                    help="plan 86 (V2G profile): last, the main step again on moe_routed fused_decode_v2: <C>.v2")
    ap.add_argument("--v2-buckets", default="", help="contexts of the v2 control (default all --buckets but 16k)")
    ap.add_argument("--v2-after-s", type=float, default=6600.0, help="skip the v2 control when the job is past this")
    ap.add_argument("--decode-b", default="", help="plan 65: more decode buckets (e.g. 12,16): host step + chain arms")
    ap.add_argument("--decode-b-buckets", default="", help="contexts --decode-b is warmed and timed at (default all)")
    ap.add_argument("--r1-control", action="store_true",
                    help="with --moe-v2: last, B8 on round 1's kernel on the same engine and forks (--r1-buckets)")
    ap.add_argument("--r1-buckets", default="", help="contexts of the r1 control (default all --buckets)")
    ap.add_argument("--r1-after-s", type=float, default=6600.0, help="skip the r1 control when the job is past this")
    ap.add_argument("--numerics-probe", action="store_true",
                    help="report only: decode_pd.numerics_probe after the MTP self-test (decode vs prefill logits)")
    ap.add_argument("--import-arms", default="",
                    help="plan 98: import-load arms after the timing, comma list of <mode>@<MB per step (pool)>"
                         "[:<place>], mode full / copy / put, place free (default) / split / iso (IMPORT_PLACES) "
                         "(e.g. full@0,full@30,full@90,full@220,copy@90,put@90,full@90:split,full@0)")
    ap.add_argument("--import-steps", type=int, default=96, help="timed steps per import-load arm")
    ap.add_argument("--import-warm", type=int, default=8, help="untimed steps before them (the same loop and load)")
    ap.add_argument("--import-forks", type=int, default=21,
                    help="decode forks per chip in the import-load arms (the main bucket's comp slots left free)")
    ap.add_argument("--import-c0", type=int, default=36864,
                    help="synthetic import: the retained prefix (tokens, 32-aligned)")
    ap.add_argument("--import-c1", type=int, default=77794, help="synthetic import: the record's end (tokens)")
    ap.add_argument("--import-no-profile", action="store_true", help="the import-load arms without the NRT profile")
    ap.add_argument("--served-grid", action="store_true",
                    help="plan 100: warm the decode pool's served grid (pd_rank.role_shapes) with the served chain "
                         "first; per shape s / HBM / RSS, the 32-rank RSS sum")
    ap.add_argument("--rung-switch", default="",
                    help="plan 100: after the import arms, the served loop at 0 MB switching B over a cycle of rungs "
                         "every n steps, '24,16,12,16:8' (forks per chip: the smallest rung)")
    ap.add_argument("--rs-ab", default="",
                    help="plan 106: qsa_front_split arms in this order (comma list of 0 / 1, e.g. 0,1,0,1):"
                         " built with 1 (its start-up self-test); the oracle suite and the host ids cases per flag "
                         "(compared across the flags bit for bit); then the first --chain arm timed at --chain-buckets "
                         "per arm at --main-b and --rs-b: <C>[.b<n>].rs<f>[b].<arm> (replaces the main timing)")
    ap.add_argument("--rs-b", type=int, default=0, help="plan 106: the --rs-ab arms' second batch (16)")
    ap.add_argument("--v2g-ab", default="",
                    help="plan 127: --rs-ab's arms (comma list of 0 / 1, e.g. 0,1,0,1; the suites per flag, the first "
                         "--chain arm timed per arm at --main-b and --rs-b, --rs-arm-after-s) over the decode v2g "
                         "served pair instead of the QSA rank split: built with the served pair (flag 1, s13_v2 / "
                         "s13a_v2, pipelined: its start-up self-test), flag 0 = FLASHNEXT_V2G_AB_BASE "
                         "(default s11_sc_sty_v2,s12c_v2); a bit difference exits non-zero")
    ap.add_argument("--rowsel-ab", default="",
                    help="plan 165: --rs-ab's arms (comma list of 0 / 1, e.g. 0,1 x 10; the suites at flags 1 and 0, "
                         "the first --chain arm timed per arm at --main-b and --rs-b, --rs-arm-after-s) over the "
                         "decode MoE row gather's rank slice instead of the QSA rank split: built with "
                         "FLASHNEXT_ROW_SELECT=dma (flag 1: rank_select.rank_block on tp_index), its start-up "
                         "self-test; flag 0 = index (today's index_select); after the arms each flag's chain built "
                         "fresh alone (its HBM); a bit difference, a nonfinite logit, a self-test failure, the HBM "
                         "kill or INVALID exit 1")
    ap.add_argument("--rs-arm-after-s", type=float, default=3900.0,
                    help="with --rs-ab: an arm (its switch, warm-up and timing) not started by this is skipped")
    ap.add_argument("--la-ab", default="",
                    help="plan 118: flag arms, a comma list of 0 / 1 (e.g. 0,1,0,1): per --la-b batch one fork set "
                         "per arm through LA_ARMS with the three launch-path items off / on (in place of the main "
                         "timing), after their start-up self-tests and the host-ids suites per arm")
    ap.add_argument("--la-b", default="16,24", help="plan 118: the batches of the --la-ab arms (LA_GEOM)")
    ap.add_argument("--la-after-s", type=float, default=4200.0,
                    help="plan 118: no fork set starts past this many seconds from the start (every rank alike)")
    ap.add_argument("--la-check", action="store_true",
                    help="plan 118: last, one fork set at the first --la-b with FLASHNEXT_DECODE_PREP_PATCH_CHECK=1")
    ap.add_argument("--ple-ab", default="",
                    help="plan 141: the decode step-boundary arms in order (PLE_ARMS names, e.g. off,si1000,si500,"
                         "native,native_own,off): per --ple-b batch one fresh fork set per arm through ple_loop under "
                         "the NRT system profile, after the native PLE start-up self-test (in place of the main timing)")
    ap.add_argument("--ple-b", default="16,24", help="plan 141: the batches of the --ple-ab arms (LA_GEOM)")
    ap.add_argument("--ple-steps", type=int, default=64, help="plan 141: timed steps per arm (after PLE_WARM)")
    ap.add_argument("--ple-after-s", type=float, default=4200.0,
                    help="plan 141: no fork set starts past this many seconds from the start (every rank alike)")
    a = ap.parse_args()

    def ints(s):
        return tuple(int(x) for x in s.split(",") if x.strip())

    a.buckets, a.chain_buckets, a.b10_buckets = ints(a.buckets), ints(a.chain_buckets), ints(a.b10_buckets)
    a.rs_ab, a.v2g_ab = ints(a.rs_ab), ints(a.v2g_ab)
    assert not (a.rs_ab and a.v2g_ab), "--rs-ab or --v2g-ab"
    a.ab_kind = "v2g" if a.v2g_ab else "ranksplit"
    a.rowsel_ab = ints(a.rowsel_ab)
    if a.rowsel_ab:  # plan 165: --rs-ab's machinery, the flag switching the decode MoE row gather's slice
        from merlin.serving.qwen3_8_flash_next.neuron.engine.config import ROW_SELECT_ENV

        assert not (a.rs_ab or a.v2g_ab), "--rowsel-ab runs alone (not with --rs-ab / --v2g-ab)"
        assert os.environ.get(ROW_SELECT_ENV, "").strip() in ROWSEL_BUILT, \
            f"--rowsel-ab: {ROW_SELECT_ENV} one of {ROWSEL_BUILT}"
        assert set(a.rowsel_ab) == {0, 1}, a.rowsel_ab
        a.rs_ab, a.ab_kind = a.rowsel_ab, "rowsel"
    if a.v2g_ab:  # plan 127: --rs-ab's machinery, the flag switching the v2g served pair
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

        a.rs_ab = a.v2g_ab
        pairs = v2g_ab_pairs()
        names = [v for pr in pairs.values() for v in pr if v]
        assert all(v in K3.VARIANTS for v in names), ("--v2g-ab: unknown variant", pairs)
        assert len({K3.VARIANTS[v].get("wlay", "r1") for v in names}) == 1, ("--v2g-ab: one weight layout", pairs)
        assert any(K3.VARIANTS[v].get("pipe_uni") for v in pairs[1] if v), ("--v2g-ab: flag 1 pipelines", pairs)
        assert not any(K3.VARIANTS[v].get("pipe_uni") for v in pairs[0] if v), ("--v2g-ab: flag 0 is today's", pairs)
    a.chain = tuple(x.strip() for x in a.chain.split(",") if x.strip())
    a.decode_b = ints(a.decode_b)
    a.la_ab, a.la_b = ints(a.la_ab), ints(a.la_b)
    a.ple_ab, a.ple_b = tuple(x.strip() for x in a.ple_ab.split(",") if x.strip()), ints(a.ple_b)
    assert not a.ple_ab or (set(a.ple_ab) <= set(PLE_ARMS) and a.ple_b and set(a.ple_b) <= set(LA_GEOM) and a.chain
                            and a.chain_buckets and not a.la_ab and 0 < a.ple_steps <= 160), \
        "--ple-ab: PLE_ARMS names, --ple-b in LA_GEOM, a --chain arm and bucket, 1-160 --ple-steps, not with --la-ab"
    assert not a.la_ab or (set(a.la_ab) <= {0, 1} and a.la_b and set(a.la_b) <= set(LA_GEOM) and a.chain
                           and a.chain_buckets), "--la-ab: flags 0 / 1, --la-b in LA_GEOM, a --chain arm and bucket"
    a.decode_b_buckets = ints(a.decode_b_buckets) or (a.buckets if a.decode_b else ())
    a.r1_buckets = ints(a.r1_buckets) or (a.buckets if a.r1_control else ())
    a.v2_buckets = ints(a.v2_buckets) or (tuple(C for C in a.buckets if C != 16384) if a.v2_control else ())
    a.warm_extra = tuple(tuple(int(v) for v in x.split(":")) for x in a.warm_extra.split(",") if x.strip())
    a.suites = SUITES if a.suites == "all" else () if a.suites == "none" else tuple(
        x.strip() for x in a.suites.split(",") if x.strip())
    assert set(a.suites) <= set(SUITES), a.suites
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
    assert a.profile in PROFILES and PROFILES[a.profile].world == WORLD, a.profile
    assert not a.v2_control or "V2G" in a.profile, "--v2-control needs a V2G profile"
    assert not a.main_b or a.main_b in (8, 12, 16, 24, 32) and not (a.decode_b or a.b10_buckets or a.dd_b
                                                                    or a.r1_control), "--main-b runs the main step alone"
    assert set(a.v2_buckets) <= set(a.buckets), a.v2_buckets
    P = PROFILES[a.profile]  # --warm-extra: served shapes of the engine (its decode and context buckets)
    assert all(len(x) == 2 and x[0] in main_buckets(a, P.decode_buckets)[0] and x[1] in P.context_buckets
               for x in a.warm_extra), a.warm_extra
    assert not a.dd_b or (a.dd_b in a.decode_b and 16384 in a.decode_b_buckets), "--dd-b needs --decode-b, 16k"
    assert all(b % TP == 0 and b not in (8, B10) for b in a.decode_b), a.decode_b  # unpadded rows (B x 3 / TP)
    assert set(a.decode_b_buckets) <= set(a.buckets) and set(a.r1_buckets) <= set(a.buckets)
    assert a.moe_v2 or not a.r1_control, "--r1-control needs --moe-v2"
    assert set(a.buckets) <= set(DEPTHS) and 16384 in a.buckets, a.buckets  # the MTP self-test runs at 16k
    assert set(a.chain) <= set(CHAIN_ARMS), a.chain
    assert a.g1 or not (a.single_slot or a.drop_classic), "--single-slot / --drop-classic need --g1"
    a.rung_switch = parse_rung_switch(a.rung_switch)
    if a.rung_switch:  # plan 100: every rung is an engine bucket (the profile's decode buckets and --main-b)
        bs_ = main_buckets(a, P.decode_buckets)[0]
        assert a.import_arms and set(a.rung_switch[0]) <= set(bs_), (
            "--rung-switch needs --import-arms and rungs among the engine's buckets", a.rung_switch, bs_)
    if a.import_arms:  # plan 98: the arms' keys and loads parse; the forks leave the main bucket's rows
        parse_import_arms(a.import_arms)
        assert a.chain and a.lookahead, "--import-arms runs the lookahead loop of the first --chain arm"
        assert 1 <= a.import_forks <= (a.main_b or 8) and a.import_warm >= 1 and a.import_steps >= 2, (
            a.import_forks, a.import_warm, a.import_steps)
    assert a.qsa_front_pd or not a.front_ab, "--front-ab needs --qsa-front-pd"
    if a.rs_ab:  # plan 106: the chain timing per flag (and the suites per flag) replace the main timing
        assert set(a.rs_ab) <= {0, 1} and 0 in a.rs_ab and 1 in a.rs_ab, a.rs_ab
        assert a.main_b and a.chain and a.lookahead and a.chain_buckets, "--rs-ab: --main-b, --chain, --lookahead"
        assert not a.rs_b or a.rs_b in main_buckets(a, PROFILES[a.profile].decode_buckets)[0], a.rs_b
        assert not (a.import_arms or a.v2_control or a.front_ab or a.r1_control or a.decode_b or a.b10_buckets), (
            "--rs-ab runs alone")
    assert 131072 in a.b10_buckets or not a.op_b10, "--op-b10 needs 131072 in --b10-buckets"
    assert set(a.chain_buckets) <= set(a.buckets) and set(a.b10_buckets) <= set(a.buckets), (a.chain_buckets,
                                                                                            a.b10_buckets)
    a.t_start = time.time()
    out = out_dir()
    a.out = str(out)
    a.hb_dir = str(out / "hb")
    a.work = fresh_tmp("pddbench_work_")
    cores = job_cores(WORLD)
    lay = chip_layout(cores)
    if len(lay) != G or any(v != CORES_PER_CHIP for v in lay.values()):
        print(f"TOPOLOGY: cores {cores} are not {G} whole chips ({lay})", flush=True)
        return 3
    a.cores = cores
    print("META " + json.dumps(dict(cores=cores, chips=lay, env=env_meta())), flush=True)
    prepare(a)
    rc = spawn_watched(pd_rank, cores, a, Path(a.hb_dir) / "pd", a.stall_s, "pd", deadline_s=a.deadline_s)
    print(f"PD rc={rc} after {time.time() - a.t_start:.0f} s", flush=True)
    S = summarize(out, rc, a)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    brief = dict(kills=S["kills"], flags=S["flags"], hbm_peak_gb_max=S.get("hbm_peak_gb_max"),
                 cold_warmup_s_max=S.get("cold_warmup_s_max"), construct_s_max=S.get("construct_s_max"),
                 direct_aot_enabled=S.get("direct_aot_enabled"), direct_aot_stats=S.get("direct_aot_stats"),
                 oracle={k: S["suites"].get("oracle", {}).get(k) for k in ("decode", "prefill",
                                                                          "decode_vs_prefill_top1",
                                                                          "groups_identical")},
                 al={k: v.get("al") for k, v in (S["suites"].get("al") or {}).items()},
                 al_oracle={k: v.get("al") for k, v in (S["suites"].get("al_oracle") or {}).items()},
                 mtp_self_test=(S["suites"].get("mtp_self_test") or {}).get("passed"),
                 groups_differ=(S["suites"].get("oracle") or {}).get("groups_differ_positions"),
                 groups_differ_strong=(S["suites"].get("oracle") or {}).get("groups_differ_strong"),
                 dd_equal=(S["suites"].get("dd") or {}).get("equal"),
                 chain={arm: dict(passed=r_.get("passed"), error=r_.get("error"),
                                  **{k: v.get("equal") for k, v in r_.items() if isinstance(v, dict) and "equal" in v})
                        for arm, r_ in ((S["suites"].get("chain") or {}).get("arms") or {}).items()},
                 chain_vs_host=S.get("chain_vs_host"), p65=S.get("p65"), p86=S.get("p86"),
                 passkey={g: v.get("found") for g, v in (S["suites"].get("passkey") or {}).items()},
                 timing={k: {kk: v.get(kk) for kk in ("wall_ms_rank0", "price_ms", "ratio_vs_price", "busy_ms_med",
                                                       "wall_minus_busy_ms_med", "sync_wait_ms_rank0", "tok_s_chip",
                                                       "ranks_ok", "direct_aot", "terms_ms")}
                         for k, v in S["timing"].items()}, mixed=S.get("mixed"),
                 import_load=import_brief(S.get("import_load")),
                 rs_ab={k: (S.get("rs_ab") or {}).get(k) for k in ("kind", "verdict", "verdict_inputs",
                                                                     "bit_differences", "self_test", "suites",
                                                                     "batches", "error")}
                 if S.get("rs_ab") else None,
                 la_ab=la_brief(S.get("la_ab")), ple_ab=ple_brief(S.get("ple_ab")))
    print("SUMMARY " + json.dumps(brief, default=str), flush=True)
    return 1 if (S["kills"] or rc) else 0


if __name__ == "__main__":
    main_guard(main)
