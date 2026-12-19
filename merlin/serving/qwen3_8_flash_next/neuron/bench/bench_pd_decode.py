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








def _la_get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _la_in(x, band) -> bool | None:
    if x is None:
        return None
    lo, hi = band
    return (lo is None or x >= lo - 1e-9) and (hi is None or x <= hi + 1e-9)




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


def ab_lines(kind: str) -> dict:
    """The --rs-ab / --v2g-ab frozen lines: predictions, GO and KILL (busy ms saved per step, flag 0 - flag 1)."""
    if kind == "v2g":
        return dict(pred=V2G_PRED_BUSY_MS, central=V2G_PRED_CENTRAL_MS, go=V2G_GO_MS, kill_b24=V2G_KILL_B24_MS)
    return dict(pred=RS_PRED_BUSY_MS, central=None, go=RS_GO_MS, kill_b24=RS_KILL_B24_MS)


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
    if a.rs_ab and a.ab_kind == "v2g":  # plan 127: built with the job's pipelined pair (its start-up self-test checks
        # it against today's kernels); the arms switch the pair (moe_decode_v2g.select)
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G

        v2g_pairs = v2g_ab_pairs()
        sel = V2G.selection()
        assert (sel["served"], sel["large"]) == v2g_pairs[1] and sel["pipe_uni"], (sel, v2g_pairs)
        row["v2g_ab"] = dict(pairs={str(k): list(v) for k, v in v2g_pairs.items()}, built=sel)
    elif a.rs_ab:  # plan 106: built with the rank split on (its start-up self-test); the arms switch it
        kw["impls"] = dict(kw["impls"], qsa_front_split="rank")
    prog_("pd: construct + S1 self-tests")
    t0 = time.time()
    try:
        eng = Engine(EngineConfig(**kw), rank, world, log=log)
    except Exception as e:  # noqa: BLE001 - kill line 1: report and stop
        row["s1_error"] = f"{type(e).__name__}: {str(e)[:3000]}"
        save()
        raise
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
                       + [("decode", b, C) for b in (a.la_b if a.la_ab else ()) if b != B for C in a.chain_buckets],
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
                ok = arm_warmup(f"rs{rs_state['n']}_f{f}_chain", [("decode", b, C) for C in rs_cs for b in rs_bs],
                                rs_arm) and ok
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
        try:
            suite_oracle()
            o = res.pop("oracle", None) or {}
            out_s["oracle"] = {k: o.get(k) for k in ("decode", "prefill", "decode_vs_prefill_top1", "groups_identical",
                                                     "groups_differ_positions", "groups_differ_strong")}
            out_s["oracle_logits"] = list(rs_rec["dig"])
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

    try:
        for C in (() if a.rs_ab or a.la_ab else a.buckets):  # plan 106's --rs-ab / plan 118's --la-ab: their own arms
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
        if hbm is not None:
            row["hbm_timing"] = hbm.take()
        if {16384, 65536, 131072} <= set(a.buckets) and not a.la_ab:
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
    AL = ab_lines(kind)
    out = dict(kind=kind, predictions=dict(busy_saved_ms={str(k): list(v) for k, v in AL["pred"].items()},
                                           central_ms=AL["central"],
                                           go_saved_ms={str(k): v for k, v in AL["go"].items()},
                                           kill_b24_saved_ms=AL["kill_b24"]),
               batches={}, bit_differences=[])
    if kind == "v2g":
        st = [v2g_pipe_self_test(d.get("fused_moe_self_test")) for d in have]
        out["pairs"] = (have[0].get("v2g_ab") or {}).get("pairs") if have else None
    else:
        st = [d.get("qsa_ranksplit_self_test") for d in have]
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
                                       "hbm_op", "hbm_front_ab") if any(d.get(k) for d in have)}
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
        except Exception as e:  # noqa: BLE001
            S["rs_ab"] = dict(error=f"{type(e).__name__}: {str(e)[:400]}")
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
    a = ap.parse_args()

    def ints(s):
        return tuple(int(x) for x in s.split(",") if x.strip())

    a.buckets, a.chain_buckets, a.b10_buckets = ints(a.buckets), ints(a.chain_buckets), ints(a.b10_buckets)
    a.rs_ab, a.v2g_ab = ints(a.rs_ab), ints(a.v2g_ab)
    assert not (a.rs_ab and a.v2g_ab), "--rs-ab or --v2g-ab"
    a.ab_kind = "v2g" if a.v2g_ab else "ranksplit"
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
    assert a.qsa_front_pd or not a.front_ab, "--front-ab needs --qsa-front-pd"
    if a.rs_ab:  # plan 106: the chain timing per flag (and the suites per flag) replace the main timing
        assert set(a.rs_ab) <= {0, 1} and 0 in a.rs_ab and 1 in a.rs_ab, a.rs_ab
        assert a.main_b and a.chain and a.lookahead and a.chain_buckets, "--rs-ab: --main-b, --chain, --lookahead"
        assert not a.rs_b or a.rs_b in main_buckets(a, PROFILES[a.profile].decode_buckets)[0], a.rs_b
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
                 chain_vs_host=S.get("chain_vs_host"),
                 passkey={g: v.get("found") for g, v in (S["suites"].get("passkey") or {}).items()},
                 timing={k: {kk: v.get(kk) for kk in ("wall_ms_rank0", "price_ms", "ratio_vs_price", "busy_ms_med",
                                                       "wall_minus_busy_ms_med", "sync_wait_ms_rank0", "tok_s_chip",
                                                       "ranks_ok", "terms_ms")}
                         for k, v in S["timing"].items()}, mixed=S.get("mixed"))
    print("SUMMARY " + json.dumps(brief, default=str), flush=True)
    return 1 if (S["kills"] or rc) else 0


if __name__ == "__main__":
    main_guard(main)
