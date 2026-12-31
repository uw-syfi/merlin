"""The prefill pools' replicated scheduler (plan 57, `PDPrefillScheduler`): AgentXScheduler's admission, prefix trie,
snapshots, host tier and isolation fan-out logic, unchanged (subclass), on plan 48's window engine
(PD_PREFILL_4C_MTP), with no decode.

- **Records** (broadcast by the leader, applied by every rank at the step boundary, pd_runtime.py): `new` (the
  frontend's record, forwarded unchanged by the router: the prefill reserves the prompt only, max_new is the decode
  pool's), `cancel`, and `export(rid, c0, offset, nbytes)` (the router's order: write the request's hand-off record
  of [c0, c1) into arena extent `offset` of every TP rank's arena).
- **Composition** (`compose_windows`): per DP group (chip) W = T / prefill_window windows (4 x 512 rows); the running
  prefilling requests in admission (FIFO) order fill them with segments: a segment is min(rows left in the step,
  tokens to the request's next cut point) and spans consecutive windows (full windows except its last: plan 48's
  chaining rule for nki_wy). A segment never crosses a cut point, so the snapshot candidates of AgentXScheduler
  (S, S - 2,048, S - 512) are taken exactly as in the colocated replica. `follow[rid]` = the next prompt token of a
  request whose prompt continues after the step (EngineConfig.pd_mtp: its MTP row takes it), `sampling[rid]` = the
  output-0 sampling tuple of a request whose prompt ends in the step (y1 is sampled on device; the decode pool
  continues the request's uniforms at output index 1). One `Engine.prefill_windows` call per step.
- **Ready.** A request whose prompt is done holds its slot and blocks (it stays in `running`, so max_num_seqs and the
  slot accounting see it) and the leader emits `prefilled` [(rid, group, c1, y1, drafts, cached)]: y1 = r.next_tok, drafts
  = r.drafts ([d1] with pd_mtp). It never decodes here.
- **Export** at the next step boundary after the router's `export` record, before admission: every rank calls
  `exporter(seq, record)` (pd_rank.py: the request's group's cores run Engine.export_request and pack the pd_record
  into their arena at the extent), then `sync()` (the pool's gloo barrier: every core's bytes are in its arena), then
  the request is released (its snapshot entries stay in the trie: the session's home) and the leader emits
  `exported` [(rid, ok, bytes)]. A cancelled ready request drops its pending export (the leader acks `cancelled`; the
  router frees the extent on that ack, never earlier).
- **Async export** (FLASHNEXT_PD_ASYNC_HANDOFF=1: `exporter_async`, pd_rank.AsyncExport): at the boundary the export
  orders only launch their gathers (Engine.export_request_begin; while at most exporter_async.max_chunks 64-block
  chunks per core are in flight in the step: the rest run synchronously as above); the readback and the arena pack
  run inside this step's prefill_windows (between=: after its launches, before its readback), or alone without a
  step. The requests keep their blocks and slot through the step; after its readback `sync()`, then they are released
  and the leader emits `exported` (one step later than the synchronous export's, off the pool's critical path).
- **Idle.** With only ready requests waiting for their export orders the scheduler is idle (the leader then waits on
  its inbox instead of spinning on empty steps).
- **Step trace** (stats `step_trace`: the last TRACE_STATS of a TRACE_KEEP ring, one dict per carrying step, keys in
  TRACE_FIELDS; new keys may be added): rows, segments, distinct requests and windows used; the deepest and shallowest
  segment end (ctx_max / ctx_min) and the step's context bucket (one per step, from ctx_max: Engine.prefill_windows);
  step_ms (prefill_windows), sched_ms (the boundary's host work: records, admission, composition) and export_ms (the
  boundary's exports: sync, or the async launches) apart; the host tier's spill / restore blocks and tokens over the
  boundary (admission evicts and restores). The job driver persists every /state sample, so the trace survives a
  cancelled or hung job. wall["sched"] excludes the export wall (it used to include it). Also per step: the engine's
  bucket C and per chip [segments, live rows, deepest end]; prefill_windows' wall split into the input build before
  the first launch, the target and MTP forwards' launch and readback wait (Engine.forwards) and the async export's
  in-step work; the after-chunk bookkeeping and its snapshots' duplicate check / eviction (host spill included) /
  engine snapshot / trie insert; the boundary's synchronous host-tier restores and admission evictions (restore_ms,
  admit_evict_ms: inside sched_ms); the rank's process CPU and GC pauses (gc.callbacks).
- **Rank spread** (stats `rank_spread`): every RANK_GATHER_EVERY carrying steps one gloo all_gather of every rank's
  per-step rows (prefill_windows wall, step wall, CPU, GC): per step the min / median / max wall over the pool's ranks
  and the slowest rank. With the pool profile's spill_carry, one more row of every rank's deferral counters
  (DEFER_RANK_FIELDS): stats `spill_defer.ranks`, per field the ranks' values at the last gather, and `inactive`, the
  ranks whose deferral is off or has queued no chunk (a pool with the carry asked and an inactive rank tested nothing).
  Every rank's per-step row also carries the step's launch-thread wall in launches of queued chunks
  (spill_launch_ms) and its exposed part (spill_exposed_ms), and each step's spread has, for each, the max over the
  ranks, the rank, and the median (carry_launch_max_ms / _rank / _med_ms, carry_exposed_max_ms / _rank / _med_ms).
- **Region timeline** (stats `region_trace`, one step in `REGION_TRACE_EVERY`): the
  leader's per-region launch start / end and wait start / end in ms from the prefill_windows call (Engine.
  region_trace).
- **Host cap** (record op `host_cap`, sent once by the router before the first request: the supervisor's RAM guard,
  service/host_budget.py): every rank drops host entries down to `cap_units` per rank and takes it as the tier's
  budget (HostTier.set_cap per DP group, Engine.host_set_cap).
- **Coded host tier** (plan 71, EngineConfig.host_codec, host_codec_ctl.py): `host_cap` carries the physical budget
  and the logical cap (the RAM guard's record: physical units, logical = physical x r); every RANK_GATHER_EVERY
  carrying steps one more all_gather of every rank's (physical, logical, overflow, raw records) bytes, and the leader
  asks the router (event `host_cap_req`) for a new cap when the worst rank's coded fraction moves r.
- **Profile** (record op `profile`, sent once by the router on the driver's trigger: pd_runtime.PROFILE_TRIGGER_ENV):
  every rank starts its NRT system profile (pd_rank.NrtProfiler: system_profile only) at the same carrying step, runs
  `steps` steps, stops it (also when a profiled step raises) and writes its launch record and step marks
  (analyze_rank's `rec` / `marks`) beside the profile; once per lifetime, a failure is logged, never raised. The pool
  stalls for the start and the stop (trace: the profiled steps' fields `profile`; stats `profile`: start_ms /
  stop_ms).
- **Host census** (plan 99, FLASHNEXT_HOST_CENSUS=1, default off; prefix_cache.HostCensus): observation of the host
  tiers that no decision reads (`_census_setup`): duplicate lineages, drops by cause with ages, spills by cause, and
  sampled byte comparisons of duplicate blocks with their twins on each group's ranks' host-plane workers, whose
  results ride the rank gather (one more row) to the leader. Stats `prefix_cache.host.census` (the leader's, every
  group; one row per group at most every CENSUS_PERIOD_S).
- **Own restore marks** (plan 111, `own_marks`, on; it acts on a restore stager only): the step-end drain of a rank's
  restore stager goes to the largest mark among the due batches whose slices that stager holds (RestoreStager.added_by:
  its own DP group's on a split layout), not among every group's due batches (which made every rank issue its own
  group's not-yet-due slices whenever any group had a batch due, and wait for them before the step's agree). Every
  replicated decision (ready steps, batches, held entries, compositions) is unchanged. Diagnostics (own marks on a
  stager, FLASHNEXT_PD_KV_DIAG or FLASHNEXT_CPU_DIAG only): RESTORE_RANK_FIELDS in the rank rows, rank_spread's
  restore_* fields, async_restore's forced_slices / forced_steps (slices drained before their batch was due).
- **Agreed restore readiness** (plan 173, the pool profile's restore_agree, off: main's; the served prefill pools'
  PD_200M_RESTORE_AGREE; refused, logged, without a restore stager with multi-step restores, own marks, the coded
  host tier or a pool agree): a step with rows drains its stager at most restore_agree_wait_ms (X; the served pools':
  0, the slices the worker has finished) toward its own marks of the restores due at the next step, then sends one
  flag per DP group with a due batch (1: this rank issued every slice it holds of the group's due batches) through the
  pool's agree (MIN over its ranks: `_sx_restore_agree`, after the exports' retire). A group whose flag comes back 0
  has its due batches postponed one step on every rank (ready step, `restoring`), their host entries held; the next
  step's pieces issue what the worker finishes and its boundary asks again. A step without rows keeps the full
  drain. Counters (async_restore, replicated): agrees, postponed_batches / requests / steps; stats
  `restore_agree.rank` (this rank's agrees, zeros sent, capped drains, postponed batches) and `restore_agree.ranks`:
  every rank's at the last rank gather (RESTORE_AGREE_RANK_FIELDS in the rank rows). Start-up self-test (pd_rank,
  before the serving barrier; FLASHNEXT_PD_RESTORE_AGREE_SELFTEST=off skips it): a forced postponement read back
  bit for bit, fatal on a difference. restore_agree_verify=n (the served pools': 64): the first n postponed batches a
  rank holds are read back at their ready step and compared with the host bytes (their last chunk and state; a
  mismatch raises). FLASHNEXT_PD_RESTORE_AGREE_FORCE=n: every n-th agree postpones every due group (tests).
- **Host relink** (plan 167, FLASHNEXT_HOST_RELINK=1, default off; prefix_cache module docstring "Relink"): a
  snapshot's new nodes link the live host copies of its request's own evicted entries' blocks. With the census and
  FLASHNEXT_HOST_RELINK_VERIFY_EVERY=N, every Nth relink is a byte-compared sample whose results ride the census row
  (each once, ahead of the census'); every rank merges them from the same gathered rows (`_verify_merge`), and the
  first mismatch logs one loud line (HOST RELINK VERIFY FAILED) and turns the relink off for the rest of the run on
  every rank (with the verify on, a failed gather fails the pool). Stats `relink`: mode, kill, the trie counters
  (relinks, conflicts, verify samples / pairs / resolved / equal / mismatch / void, open), computed blocks and the
  censuses' duplicate and spilled blocks (the leader's).
- **Spill carry** (plans 126 / 172, the pool profile's spill_carry, off: main's; the served prefill pools'
  PD_200M_SPILL_CARRY; host_kv's spill carry note; refused, logged, without the spill worker of a restore stager): the
  host tiers' proactive and evict spills queue their KV gathers on this rank's store, and a queued chunk carries
  across steps. The step's launch-loop pieces launch the oldest at SPILL_CARRY_BLOCKS local blocks per step, one chunk
  per piece at most, spread over the step (`_carry_pump`, paced by the forward's region count); above SPILL_CARRY_MAX
  queued blocks a piece launches the excess too; above twice that the step's end launches the oldest down to it,
  waiting (the valve, `_sx_book`). A step without rows launches its budget, the whole queue when the pool is idle.
  Fences keep every byte: the forward's writes (`_spill_fence_segs`, before the step's launch), the restore scatters'
  and the readers' (the store's: HostKV.fence_write / fence_read), and a free cancels its queued blocks. Trace:
  spill_deferred / spill_pumped / spill_ended (chunks queued, launched by the pieces, by the valve), the fence and
  valve waits for the in-flight cap, spill_queued (local blocks queued after the step's book), spill_fenced (chunks the
  fences launched), spill_launch_ms; stats `spill_defer` (HostKV.defer_stats) and `spill_defer.carry`
  (HostKV.carry_stats: ages at launch, the queue's peak). The gate: a launch-loop piece launches within the budget
  only right after a lagged wait that blocked (> 0.5 ms; the engine's run_regions counts them: host_kv.LagWaits,
  installed as eng.wait_meter with the carry only), a wait no earlier piece saw (pieces without one defer:
  spill_gate_deferred); above the cap the excess launches as before (spill_max_forced). Exposed carry time
  (spill_exposed_ms, per rank and step): every launch of queued chunks outside the pieces (fences, valve, idle drain)
  in full, plus each piece's wall unless one of the next prefill_wait_lag lagged waits blocks (host_kv.CarryExposure:
  the device was busy past every launch the piece delayed); a piece the step's end leaves unresolved counts in full.
  The yield: the puts of the chunks the pieces and the valve launch go to the host-plane worker at normal priority,
  behind the restore slices queued before them (a decision's and a fence's puts stay urgent; spill_defer.ranks
  `yielded`, stats spill_defer.carry `yield_puts`). Start-up self-test (pd_rank, before the serving barrier;
  `run_spill_carry_self_test`): carried chunks come back bit for bit through every launch path, fatal on a difference.
"""

from __future__ import annotations

import bisect
import collections
import gc
import json
import os
import resource
import statistics
import time
from pathlib import Path

from . import cpu_diag, host_budget, host_codec_ctl, place_census
from .agentx_scheduler import AgentXScheduler, snapshot_depth
from . import prefix_cache as PC
from .prefix_cache import BLOCK, StepClock, host_census_of, host_relink_verify_of
from .pd_decode_sched import _pcts
from .protocol import kv_diag_enabled
from .scheduler import StepInfo

TRACE_KEEP = 512   # carrying steps kept by the scheduler
TRACE_STATS = 128  # the last of them in each stats() (the leader pushes stats every 0.5 s; /state is read every 10 s)
TRACE_FIELDS = ("step", "t", "rows", "segs", "reqs", "windows", "ctx_max", "ctx_min", "bucket", "step_ms", "sched_ms",
                "export_ms", "exports", "admitted", "ready", "spill_blocks", "spill_tokens", "restores",
                "restore_tokens",
                # the engine's context bucket C; per chip (DP group) [segments, live rows, deepest segment end]; the
                # target forward's key label (region_key_label: "prefill", or "prefill.h2" for plan 60's split back)
                "C", "chips", "fwd_key",
                # prefill_windows wall, its input build before the first launch, the target and MTP forwards' launch
                # and readback wait (Engine.forwards), the async export's in-step read / pack (between=)
                "pw_ms", "build_ms", "tgt_launch_ms", "tgt_wait_ms", "mtp_launch_ms", "mtp_wait_ms", "between_ms",
                # the step's after-chunk bookkeeping and its snapshots' parts (AgentXScheduler.chunk_wall)
                "ac_ms", "ac_find_ms", "ac_evict_ms", "ac_snapshot_ms", "ac_insert_ms",
                # this rank's process CPU over the step (boundary included) and its GC pauses since the last step
                "cpu_ms", "gc_n", "gc_ms", "gc_max_ms",
                # the one-shot NRT system profile's state at this step (None outside it)
                "profile",
                # the boundary's synchronous host-tier restores (eng.new_request_host) and admission evictions (host
                # spills included): part of sched_ms (AgentXScheduler.admit_wall)
                "restore_ms", "admit_evict_ms",
                # plan 87 (async restores): the stager's drain after the step's launches (the wait for what the
                # host-plane worker had not finished), the slices issued in the step, the main thread's waits for
                # the worker inside them, the worker's busy time over the step (None without a stager)
                "restore_issue_ms", "restore_slices", "plane_wait_ms", "plane_busy_ms", "spill_wait_ms",
                # j314: of those, the slices issued by that drain and the worker's busy time during it (the worker's
                # ms per slice inside the step vs after its launches; None without a stager)
                "restore_tail_slices", "plane_tail_ms",
                # plan 173 (the pool profile's restore_agree; None when off): the due batches the step's restore agree
                # postponed (every rank's), the agree stage's wall on this rank (the agree, the postponement, the
                # release), and whether this rank's bounded drain stopped at its deadline (1) or issued its due slices
                "restore_postponed", "restore_agree_ms", "restore_capped",
                # plan 57 Job E: inside build_ms the PLE rows (the shared ring's wait for TP peers inside them) split
                # into n-gram ids / table gather / E4M3 decode, and the host -> device copy calls; the rank process's
                # minor / major page faults over the step (NUMA hint faults are minor faults); this rank's async
                # export bytes written into its arena and export host time over the step
                "build_ple_ms", "build_ple_wait_ms", "build_h2d_ms", "ple_ids_ms", "ple_gather_ms", "ple_decode_ms",
                # the PLE prefetch (Engine.ple_next): its job's wait inside build_ple_ms, windows reused / embedded
                "ple_pf_wait_ms", "ple_pf_hits", "ple_pf_misses",
                "minflt", "majflt", "export_mb", "export_host_ms",
                # plan 81: the step's MTP window step ran the front-only key (Engine.mtp_front_last; None: no MTP
                # step or an engine without it)
                "mtp_front",
                # plan 105 (AgentXScheduler.boundary, since the previous row): waiting requests' device re-walks (count
                # and ms), the change-log filter that skips them (the profile's sched_rematch), prefix hashes and block
                # keys built, arrivals' placement (all of _place) and admission's KV-path walks; the records' parse
                # (pd_rank.timed_parse: the payloads parsed since the previous row, this step's included)
                "rewalk_n", "rewalk_ms", "rematch_ms", "phash_ms", "keys_ms", "place_ms", "path_ms", "parse_ms",
                # plans 126 / 172 (the pool profile's spill_carry; None when off): this rank's spill KV chunks queued
                # in the step, those launched by its between pieces and by the valve at its end, and the launch
                # thread's waits for the in-flight cap at a fence and at the valve
                "spill_deferred", "spill_pumped", "spill_ended", "spill_fence_wait_ms", "spill_end_wait_ms",
                # the local blocks queued after the step's book, the chunks the fences launched in the step (the
                # forward's, the restore scatters', the readers'), and the launch thread's wall in the step's launches
                # of queued chunks (pump, fences, valve, idle drain; waits for room included: the carry's own host
                # cost, HostKV.defer_stats launch_s)
                "spill_queued", "spill_fenced", "spill_launch_ms",
                # the gate and the exposure: the step's launch-thread wall in launches of queued chunks that no
                # blocking lagged wait hid (host_kv.CarryExposure), the pieces the gate deferred and those the cap
                # forced
                "spill_exposed_ms", "spill_gate_deferred", "spill_max_forced")
# one step in REGION_TRACE_EVERY (0: never): the leader's per-region launch start / end and wait start / end
REGION_TRACE_EVERY = 50
RANK_GATHER_EVERY = 16  # carrying steps per gather of every rank's rows (one gloo all_gather of 16 x 25 floats)
# gc_full: the rank's full collections since start (GcMeter), equal on every rank when they collect in step
# (pd_rank.SyncGc): rank_spread's gc_full_agree. build_ms: prefill_windows' host input build before the first target
# launch; pre_ms: the step's host time before prefill_windows (records, admission with its synchronous host-tier
# restores on the admitting chip's ranks, export launches): rank_spread's pre_max / pre_med show one chip's restore
# that the other ranks then wait out at their first collective (inside their target launch)
RANK_FIELDS = ("step", "pw_ms", "step_ms", "cpu_ms", "gc_n", "gc_ms", "gc_max_ms", "gc_full", "build_ms", "pre_ms",
               # plan 57 Job E: the rank's host ops of the step, to attribute the cross-rank skew. between_ms: the
               # async export's pieces inside prefill_windows; restore_ms / spill_ms: the boundary's synchronous
               # host-tier restores / admission evictions (host spills), inside pre_ms; export_ms: the boundary's
               # export reads and launches (run_exports + begin_exports), inside pre_ms; build_ple_ms /
               # build_h2d_ms: prefill_windows' PLE rows (shared ring wait included) and H2D calls, inside build_ms;
               # ac_ms: the after-chunk bookkeeping (snapshots, their host spills) after prefill_windows;
               # ple_wait_ms: the shared ring's wait for TP peers, inside build_ple_ms
               "between_ms", "restore_ms", "spill_ms", "export_ms", "build_ple_ms", "build_h2d_ms", "ac_ms",
               "ple_wait_ms",
               # inside build_ple_ms: the n-gram ids, the table gather and the E4M3 decode (HostNgramTable.embed);
               # the rank process's minor / major page faults over the step (getrusage: NUMA hint faults are minor
               # faults); the async export's bytes this rank wrote into its arena over the step and its export host
               # time (launches + readback pieces + finish: AsyncExport's counters), so rank_spread names the
               # exporting ranks
               "ple_ids_ms", "ple_gather_ms", "ple_decode_ms", "minflt", "majflt", "export_mb", "export_host_ms")
# plan 111: appended to every rank's row only with the scheduler's restore_diag (own marks on a restore stager,
# FLASHNEXT_PD_KV_DIAG or FLASHNEXT_CPU_DIAG; else the rows stay RANK_FIELDS wide): the step's _restores_issued wall on
# this rank (its stager's drain: the restore wait before the step's retire / agree) and the slices that drain issued
# before their batch was due (forced by another group's due batch: today's rule on a group-local stager)
RESTORE_RANK_FIELDS = ("restore_issue_ms", "restore_forced")
# plan 172 (the pool profile's spill_carry; else the rows stay as they were): the step's launch-thread wall in launches
# of queued spill chunks and its exposed part (the trace's spill_launch_ms, spill_exposed_ms), at the end of the row
CARRY_RANK_FIELDS = ("spill_launch_ms", "spill_exposed_ms")
# plans 126 / 172 (the pool profile's spill_carry): one more row of the gather, every rank's deferral counters since
# start (Engine.host_spill_defer_stats; on: 0 when the rank's deferral is off, e.g. no spill worker), zero-padded to
# the rows' width: stats spill_defer.ranks (j784's arms deferred nothing on any rank and only per-rank files showed it)
DEFER_RANK_FIELDS = ("on", "chunks", "blocks", "pumped", "fenced_w", "fenced_r", "ended", "flushed", "cancelled_blocks",
                     "queued",
                     # (-1 for an age before any launch) the valve's launches, the chunks launched a step or more
                     # after their decision, the queue's local blocks now and at its peak, the launches' p99 and
                     # largest age in steps
                     "valve", "carried", "queued_blocks", "queued_blocks_max", "age_p99", "age_max",
                     # the launch thread's wall in launches of queued chunks since start, ms
                     "launch_ms",
                     # the pieces the gate deferred, those the cap forced, the exposed wall (ms), the puts that yielded
                     # to restore slices (normal priority: the pump's and the valve's)
                     "gate_deferred", "max_forced", "exposed_ms", "yielded")
# the host ops a rank's skew is attributed to (rank_spread slow_op): each one's excess over the pool's median that
# step; pre_other = pre - restore - spill - export (records, admission bookkeeping, window composition), build_other =
# build - ple - h2d (block tables, lists)
SKEW_OPS = ("restore", "spill", "export_begin", "pre_other", "build_ple", "build_h2d", "build_other", "between", "ac")
# plan 173 (restore_agree in force; after RESTORE_RANK_FIELDS): whether the step's bounded drain stopped at its deadline
# on this rank, then this rank's switch counters since start: the restore agrees it took part in (the rule's switch: 0
# on any rank of an arm with the rule on means the rank never ran it), the 0 flags it sent, its drains stopped at the
# deadline, the due batches the agrees postponed (every rank's count)
RESTORE_AGREE_RANK_FIELDS = ("restore_capped", "agree_n", "agree_zeros", "agree_capped", "agree_postponed")
PROFILE_STEPS_MAX = 64
NUMA_KEEP = 64  # numa_balance intervals kept (stats)
# Proactive keep-on-device host pre-spill (the profile's proactive_spill_free_blocks, 0: off, main's): when
# sum(alloc.free_counts()) < that watermark for a DP group, spill LRU unspilled entries (shallowest unspilled ancestor
# first) up to proactive_spill_budget_blocks global blocks per group per step without evicting them from PrefixCache
# (later eviction hits j0 == len(path) -> 0 I/O). Plan 99: such a copy takes only free host units or those of other
# proactive copies whose device entry is still resident, never a host-only entry's (prefix_cache "No-drop copies");
# else it is skipped.


# Plan 96 (the pool profile's host_export, False: main's): host-tier-sourced P->D exports in export2's final form
# with a host tier. An export whose request was restored from the host tier (Seq.host_path) packs the own blocks of
# [c0, c_h) from the rank's host units on a host-plane worker of its own (pd_export.ExportPacker's host job) and
# gathers only [c_h, c1), the state and the open keys from the device; c_h = 32 x the restore path's leading nodes
# still in the trie (a dropped node: the rest from the device). The record stays byte-identical; export2's plan counts
# the device chunks only.
# Plan 149: fenced completion of those exports. A final host-sourced export whose host job outlasts its step is
# deferred at the step's retire (the agree finds its rank not done); plan 96's rule joins the job in the next step's
# drain, where the exporting group's ranks wait in the join while the pool's other ranks wait for them at the agree.
# The drain joins it only after HOST_EXPORT_FENCE more deferrals; until then the job runs on in the background, the
# rank reports the export not done and the agree releases it at the first retire every rank has written its record
# (the same bytes; the release step is the agree's, the same on every rank). A step without rows still joins every
# job (liveness). 4: the served value (E2E11b j754).
HOST_EXPORT_FENCE = 4


def restore_diag_of(env=None) -> bool:
    """Plan 111's restore-drain diagnostics (RESTORE_RANK_FIELDS in the rank rows, rank_spread's restore_* fields,
    async_restore's forced_* counters) by their switches: FLASHNEXT_PD_KV_DIAG=1 or FLASHNEXT_CPU_DIAG=1. A scheduler
    whose own marks act (a restore stager) also has them (PDPrefillScheduler.restore_diag); the state samples of a
    run without either are unchanged."""
    return kv_diag_enabled(env) or cpu_diag.enabled(env)


# Plan 173 (the pool profile's restore_agree, off: main's): agreed restore readiness (module docstring). The pool
# profile gives the drain's cap X in ms (restore_agree_wait_ms) and the verify mode (restore_agree_verify: the first n
# postponed batches per rank read back at their ready step); the environment gives the forced postponements (every
# n-th agree; tests) and the start-up self-test ("gate", on with the rule; "off" skips it)
RESTORE_AGREE_FORCE_ENV = "FLASHNEXT_PD_RESTORE_AGREE_FORCE"
RESTORE_AGREE_SELFTEST_ENV = "FLASHNEXT_PD_RESTORE_AGREE_SELFTEST"
RESTORE_AGREE_WAIT_MS = 10.0  # PDPrefillProfile.restore_agree_wait_ms's default (the served prefill pools': 0)


def restore_agree_of(profile, env=None) -> dict | None:
    """Plan 173's settings: None when the pool profile's restore_agree is off (or the profile has none); else
    dict(wait_ms, force, verify, selftest). Raises ValueError on a malformed value."""
    if not getattr(profile, "restore_agree", False):
        return None
    e = os.environ if env is None else env
    wait_ms = float(getattr(profile, "restore_agree_wait_ms", RESTORE_AGREE_WAIT_MS))
    if not 0.0 <= wait_ms <= 1000.0:
        raise ValueError(f"restore_agree_wait_ms {wait_ms}: expected 0 .. 1000 ms")
    verify = int(getattr(profile, "restore_agree_verify", 0))
    if verify < 0:
        raise ValueError(f"restore_agree_verify {verify}: expected a non-negative int")
    f = e.get(RESTORE_AGREE_FORCE_ENV, "").strip()
    if f and not f.isdigit():
        raise ValueError(f"{RESTORE_AGREE_FORCE_ENV}={f!r}: expected a non-negative int")
    test = e.get(RESTORE_AGREE_SELFTEST_ENV, "").strip() or "gate"
    if test not in ("gate", "off"):
        raise ValueError(f"{RESTORE_AGREE_SELFTEST_ENV}={test!r}: expected gate or off")
    return dict(wait_ms=wait_ms, force=int(f) if f else 0, verify=verify, selftest=test)


def restore_agree_refusal(stager=None, agree=True, max_steps=None, own_marks=True, coded=True) -> str | None:
    """Why plan 173's rule cannot run on this rank (None: it can). The launch it was measured under (E2E14's async
    restores, own marks, plane spill and coded tier), as the stack carries it: a restore stager (the deployment's
    async_restore with a host tier on the window engine; its host-plane worker always takes the spills too), own
    restore marks (PDPrefillScheduler.own_marks), the coded host tier (the pool profile's host_codec), multi-step
    restores (host_kv.RESTORE_MAX_STEPS > 1) and a pool agree. Every input is the pool's (the deployment, the pool
    profile, the engine kind, the pool's transport): every rank of a pool decides alike, so the agrees stay paired."""
    if stager is None:
        return "no restore stager (the deployment's async_restore with a host tier on the window engine)"
    if not own_marks:
        return "own restore marks off (PDPrefillScheduler.own_marks)"
    if not coded:
        return "a raw host tier (the rule runs on the coded tier: the pool profile's host_codec)"
    if max_steps is None:
        from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

        max_steps = int(H.RESTORE_MAX_STEPS)
    if max_steps <= 1:
        return f"single-step restores (RESTORE_MAX_STEPS {max_steps})"
    if not agree:
        return "no pool agree (a single-process pool keeps the full drain)"
    return None


def run_restore_agree_self_test(eng, profile, log=print) -> dict | None:
    """Plan 173's start-up self-test on a prefill rank (pd_rank's, before the serving barrier: a failure raises and
    the rank refuses to serve; host_kv.restore_agree_self_test): a postponed restore through the served stager, read
    back bit for bit at its agreed ready step. None when the pool profile's restore_agree is off or
    FLASHNEXT_PD_RESTORE_AGREE_SELFTEST=off; dict(skipped=why) when the rule is refused here (the scheduler logs the
    refusal and runs the full drain)."""
    cfg = restore_agree_of(profile)
    if cfg is None or cfg["selftest"] == "off":
        return None
    mk = getattr(eng, "host_stager", None)
    stager = mk() if (mk is not None and getattr(eng, "host", None) is not None) else None
    why = restore_agree_refusal(stager=stager, own_marks=PDPrefillScheduler.own_marks,
                                coded=bool(getattr(profile, "host_codec", False)))
    if why is not None:
        log(f"restore agree self-test skipped: {why}")
        return dict(skipped=why)
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    h, a = eng.host, eng.state.allocs[eng.own]
    if a.requests or a.free_counts() != [eng.ecfg.num_blocks - 1] * eng.kv_shards:
        raise RuntimeError("restore agree self-test: it runs before any request (blocks 1.. and slot 1 free)")
    C = h.chunk
    free_local = list(range(1, (H.RESTORE_BUFS + 2) * C - C // 2 + C + 1))
    rep = H.restore_agree_self_test(h, stager, eng.prefill_wait_lag, free_local, 1, group=eng.own,
                                    wait_ms=cfg["wait_ms"], log=log)
    log(f"restore agree self-test passed: {rep}")
    return rep


def run_spill_carry_self_test(eng, profile, log=print) -> dict | None:
    """Plan 172's start-up self-test on a prefill rank (pd_rank's, before the serving barrier: a failure raises and
    the rank refuses to serve; Engine.host_carry_self_test): carried spill chunks come back bit for bit through every
    launch path (the fences, the pump, the valve) with the yield. None when the pool profile's spill_carry is off;
    dict(skipped=why) when the carry is refused here (no spill worker: the scheduler logs the refusal and launches
    every gather at its decision)."""
    if not getattr(profile, "spill_carry", False):
        return None
    fn = getattr(eng, "host_carry_self_test", None)
    rep = fn() if fn is not None and getattr(eng, "host", None) is not None else None
    if rep is None:
        why = "no spill worker (a restore stager: the deployment's async_restore with a host tier on the window engine)"
        log(f"spill carry self-test skipped: {why}")
        return dict(skipped=why)
    log(f"spill carry self-test passed: {rep}")
    return rep


def skew_ops(v) -> dict:
    """One rank's row (RANK_FIELDS) -> its host ops (SKEW_OPS) and `host`: pre + build + between + ac."""
    build, pre = v[8], v[9]
    between, restore, spill, export, ple, h2d, ac = v[10], v[11], v[12], v[13], v[14], v[15], v[16]
    return dict(restore=restore, spill=spill, export_begin=export, pre_other=max(0.0, pre - restore - spill - export),
                build_ple=ple, build_h2d=h2d, build_other=max(0.0, build - ple - h2d), between=between, ac=ac,
                host=pre + build + between + ac)


def rank_skew(vals: list) -> dict:
    """The pool's ranks' rows of one step -> the skew fields of its rank_spread entry: between_med / between_max,
    build_ple_max, build_h2d_max, ple_wait_max; host_med / host_max and the slowest rank by host time (host_slow_rank)
    with the op that made it slow (slow_op: its largest excess over that op's median; slow_op_ms); `skew`: per op
    max - median (ms)."""
    ops = [skew_ops(v) for v in vals]
    med = {k: statistics.median(o[k] for o in ops) for k in SKEW_OPS + ("host",)}
    hs = max(range(len(ops)), key=lambda r: ops[r]["host"])
    ex = {k: ops[hs][k] - med[k] for k in SKEW_OPS}
    op = max(ex, key=ex.get)
    out = dict(between_med=round(med["between"], 3), between_max=max(o["between"] for o in ops),
               build_ple_max=max(o["build_ple"] for o in ops), build_h2d_max=max(o["build_h2d"] for o in ops),
               ple_wait_max=max(v[17] for v in vals), host_med=round(med["host"], 3),
               host_max=round(ops[hs]["host"], 3), host_slow_rank=hs, slow_op=op, slow_op_ms=round(ex[op], 3),
               skew={k: round(max(o[k] for o in ops) - med[k], 3) for k in SKEW_OPS})
    if len(vals[0]) >= 25:
        out.update(rank_lists(vals))
    return out


def restore_spread(vals: list) -> dict:
    """Plan 111: the pool's ranks' restore drains of one step (RESTORE_RANK_FIELDS, after RANK_FIELDS): the median and
    largest _restores_issued wall, the rank with the largest, and the largest count of slices a rank drained before
    they were due."""
    k = len(RANK_FIELDS)
    ms = [float(v[k]) for v in vals]
    slow = max(range(len(vals)), key=lambda r: ms[r])
    out = dict(restore_issue_med=round(statistics.median(ms), 3), restore_issue_max=ms[slow], restore_slow_rank=slow,
               restore_forced_max=int(max(v[k + 1] for v in vals)))
    a = k + len(RESTORE_RANK_FIELDS)
    if len(vals[0]) >= a + len(RESTORE_AGREE_RANK_FIELDS):  # plan 173: the ranks whose bounded drain was capped
        out["restore_capped_ranks"] = [r for r, v in enumerate(vals) if v[a] > 0]
    return out


def restore_agree_ranks(vals: list) -> dict | None:
    """Plan 173: every rank's switch counters from its row of one step (RESTORE_AGREE_RANK_FIELDS after
    RESTORE_RANK_FIELDS; None when the rows are narrower): per counter the ranks' values in rank order, and `inactive`,
    the ranks that never took part in a restore agree (the rule off on that rank: an arm with one is INVALID)."""
    a = len(RANK_FIELDS) + len(RESTORE_RANK_FIELDS)
    if not vals or len(vals[0]) < a + len(RESTORE_AGREE_RANK_FIELDS):
        return None
    out = {f: [int(v[a + i]) for v in vals] for i, f in enumerate(RESTORE_AGREE_RANK_FIELDS) if i}
    out["inactive"] = [r for r, n in enumerate(out["agree_n"]) if n <= 0]
    return out


def rank_lists(vals: list) -> dict:
    """Per-rank detail of one step (prof-258's ask: the build spikes and the exporter, rank by rank): `per_rank`
    lists in rank order (build / pre / between / host / PLE ids / gather / decode ms, minor faults), the step's fault
    maxima, and `exporters`: the ranks with export work this step ([rank, MB written, export host ms], largest
    host time first)."""
    ops = [skew_ops(v) for v in vals]
    r1 = lambda x: round(float(x), 1)  # noqa: E731
    flt = [int(v[21]) for v in vals]
    exp = sorted(([r, r1(v[23]), r1(v[24])] for r, v in enumerate(vals) if v[23] > 0 or v[24] > 0),
                 key=lambda e: -e[2])
    return dict(per_rank=dict(build=[r1(v[8]) for v in vals], pre=[r1(v[9]) for v in vals],
                              between=[r1(v[10]) for v in vals], host=[r1(o["host"]) for o in ops],
                              ple_ids=[r1(v[18]) for v in vals], ple_gather=[r1(v[19]) for v in vals],
                              ple_decode=[r1(v[20]) for v in vals], minflt=flt),
                minflt_max=max(flt), minflt_med=int(statistics.median(flt)), majflt_max=max(int(v[22]) for v in vals),
                exporters=exp, export_mb_max=max(r1(v[23]) for v in vals))


GC_BINS_MS = (1, 10, 50, 100, 250, 500)  # GcMeter.summary's pause histogram: upper edges (ms) of all but the last bin
GC_BIN_NAMES = ("lt1", "lt10", "lt50", "lt100", "lt250", "lt500", "ge500")


class GcMeter:
    """The process's GC pauses (gc.callbacks): count, total and max seconds since the last take(); and since start
    (summary()): every pause in GC_BINS_MS's bins and the full (generation 2) collections apart. One per process."""

    _inst = None
    # gc.get_freeze_count() once, right after replica.warm_rank's gc.freeze() (nothing freezes or unfreezes later; 0:
    # never frozen). summary() reads this: on CPython 3.14 get_freeze_count walks the permanent generation (~1.07 M
    # objects on a rank, ~142 ms per prefill step boundary and ~30 ms per decode step through the leaders' 0.5 s stats
    # emit while the other ranks wait at the next broadcast: plan 66)
    frozen = 0

    @classmethod
    def note_frozen(cls, n: int) -> None:
        cls.frozen = int(n)

    def __init__(self):
        self.n, self.total, self.max, self.t = 0, 0.0, 0.0, None
        self.hist = [0] * (len(GC_BINS_MS) + 1)
        self.cum = [0, 0.0]  # pauses, seconds
        self.full = [0, 0.0, 0.0]  # full collections: count, seconds, max seconds
        gc.callbacks.append(self._cb)

    @classmethod
    def get(cls) -> "GcMeter":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def _cb(self, phase, info) -> None:
        if phase == "start":
            self.t = time.perf_counter()
        elif self.t is not None:
            d, self.t = time.perf_counter() - self.t, None
            self.n += 1
            self.total += d
            self.max = max(self.max, d)
            self.hist[bisect.bisect_right(GC_BINS_MS, 1e3 * d)] += 1
            self.cum[0] += 1
            self.cum[1] += d
            if info.get("generation") == 2:
                self.full[0] += 1
                self.full[1] += d
                self.full[2] = max(self.full[2], d)

    def take(self) -> tuple:
        out = (self.n, self.total, self.max)
        self.n, self.total, self.max = 0, 0.0, 0.0
        return out

    def summary(self) -> dict:
        return dict(n=self.cum[0], s=round(self.cum[1], 3), hist=dict(zip(GC_BIN_NAMES, self.hist)),
                    full_n=self.full[0], full_s=round(self.full[1], 3), full_max_ms=round(1e3 * self.full[2], 3),
                    frozen=GcMeter.frozen, auto=gc.isenabled())


def _ms(t: float) -> float:
    return round(1e3 * t, 3)


def _r(x):
    return None if x is None else round(x, 3)


def _fwd_key(eng, C) -> str | None:
    """The label of the target prefill forward's key at bucket C (None without C)."""
    if C is None:
        return None
    pk = getattr(eng, "prefill_key", None)
    return region_key_label(pk(C) if callable(pk) else ("prefill", 1))


def region_key_label(key) -> str:
    """A forward key's label in the profile's region-name map: ("prefill", 1) -> "prefill", ("prefill", 1, "h2") ->
    "prefill.h2" (plan 60's split back at 262k), ("mtp_prefill", 1) -> "mtp_prefill", ("mtp_prefill", 1, "h2") ->
    "mtp_prefill.h2" (the MTP window step at 262k: its QSA back split as the target's), ("mtp_prefill", 1, "front")
    -> "mtp_prefill.front" (plan 81's front-only MTP step)."""
    return ".".join([str(key[0])] + ([f"L{key[1]}"] if key[1] != 1 else []) + [str(x) for x in key[2:]])


def profiled_region_keys(eng, mtp: bool) -> list:
    """The prefill pool's forward keys whose regions a profiled step may launch: the target's at every context bucket
    (Engine.prefill_key: ("prefill", 1), and ("prefill", 1, "h2") where the union back is split), and the MTP's
    (Engine.mtp_prefill_key: ("mtp_prefill", 1), and ("mtp_prefill", 1, "h2") at the split buckets; plan 81's
    front-only ("mtp_prefill", 1, "front") with Engine.mtp_front_only). Only keys whose
    regions the engine has compiled (Engine.regions compiles on a miss: never at profile stop)."""
    pk, mk = getattr(eng, "prefill_key", None), getattr(eng, "mtp_prefill_key", None)
    keys = {pk(C) for C in eng.ecfg.context_buckets} if callable(pk) else set()
    keys.add(("prefill", 1))
    if mtp:
        keys |= {mk(C) for C in eng.ecfg.context_buckets} if callable(mk) else set()
        keys.add(("mtp_prefill", 1))
        if getattr(eng, "mtp_front_only", False):  # plan 81: the non-final steps' front-only MTP step
            keys.add(("mtp_prefill", 1, "front"))  # program.MTP_FRONT_KEY (this module imports no torch)
    cache = getattr(eng, "_region_cache", None)
    if cache is not None:
        built = {ck[1] for ck in cache if len(ck) == 2 and ck[0] == eng.ecfg.granularity_for(ck[1][0])}
        keys = {k for k in keys if k in built}
    return sorted(keys, key=lambda k: (k[0] != "prefill", k))


class _Export:
    """One async export (pd_rank.AsyncExport): `launched` of its `n` KV chunks are out after `rounds` rounds; `final`:
    this step's round ends it (read back, packed, released after the step's barrier)."""

    __slots__ = ("s", "rec", "b", "n", "launched", "rounds", "nbytes", "final", "plan", "local", "todo", "fresh",
                 "done", "deferred", "host", "hold", "t_plan", "step_plan", "t_skip", "hj")

    def __init__(self, s, rec, n: int):
        self.s, self.rec, self.n, self.b, self.launched, self.rounds, self.nbytes, self.final = s, rec, n, None, 0, 0, \
            None, False
        # export2's final form (AsyncExport.piece_s): `plan` chunks of this step's round (replicated), `local`: this
        # rank's group exports it, `todo`: its planned launches not done yet on this rank, `fresh`: its begin (state
        # slot, open keys) not launched yet, `done`: read back and its header written on this rank, `deferred`: the
        # steps its release waited past its last round (the agreement found a rank not done)
        self.plan, self.local, self.todo, self.fresh, self.done, self.deferred = 0, False, 0, False, False, 0
        # plan 96 (host_export): the host-sourced span {"c_h", "hbs"} or None, the export hold (host tier, entry) or
        # None; the plan's time and step (hold time at the release)
        self.host, self.hold, self.t_plan, self.step_plan = None, None, 0.0, 0
        # plan 149 (fence): the time the drain first let its host job run on instead of joining it (0.0: never) and
        # that job (its t_end: the wait the join would have had)
        self.t_skip, self.hj = 0.0, None


class _Sx:
    """One step's context across PDPrefillScheduler's phases (step: begin, launch, drain, restores, retire, book,
    finish)."""

    def __init__(self):
        self.between = None
        self.rf0 = 0
        self.dq0 = self.dq1 = None  # plan 126: the host store's deferral counters (None when off)
        self.cq1 = None  # plan 172: the local blocks queued after the step's book (carry only)
        self.carry = None  # plan 172: the carry pump's [launch-loop calls, local blocks launched, gate-deferred
        # pieces, cap-forced pieces] of the step
        self.expo = None  # plan 172: the step's pieces, hidden or exposed (host_kv.CarryExposure; None: no meter)


class PDPrefillScheduler(AgentXScheduler):
    host_export = None  # plan 96's mode (__init__); off here too, so a scheduler built without __init__ runs base's path
    # plan 111: at the step's end a rank drains its restore stager only to the marks of the due batches whose slices
    # that stager holds (its own DP group's on a split layout: RestoreStager.added_by), not to every due batch's (which
    # drained this rank's own not-yet-due restores whenever any group's batch was due). It acts only on a restore
    # stager (FLASHNEXT_PD_ASYNC_RESTORE: the served deployment's prefill pools); False: every due batch's marks
    own_marks = True
    # plan 173 (the pool profile's restore_agree, `_restore_agree_setup`): the rule's settings (None: the full drain)
    # and its refusal, the step's pending decision (`_restores_issued` -> `_sx_restore_agree`), every rank's switch
    # counters at the last gather, the clock of the drain's deadline (time.perf_counter; a replay's model clock)
    restore_agree = restore_agree_refused = None
    _ra_pending = None
    restore_agree_ranks = None
    _ra_clock = staticmethod(time.perf_counter)
    # plans 126 / 172 (the pool profile's spill_carry, `_spill_defer_setup`): the deferral in force ("carry"; None:
    # off), the one the profile asks for (the same on every rank: the gather's deferral row), every rank's deferral
    # counters at the last gather (_defer_merge), the queued chunks a piece launches at most above the cap
    spill_defer = spill_defer_asked = None
    spill_defer_ranks = None
    spill_defer_piece = 2
    spill_carry_blocks = spill_carry_max = None  # plan 172: local blocks per step; the queue cap (None: off)
    spill_carry_gate = False  # plan 172: budget pieces launch only after a blocking lagged wait (host_kv.LagWaits)
    spill_carry_yield = False  # plan 172: the pump's and the valve's puts behind restore slices (host_kv's yield)
    # plan 172: the gate and the yield as served (j796's defaults); tests turn them off here
    carry_gate = True
    carry_yield = True
    carry_tot = None  # plan 172: this rank's gate-deferred and cap-forced pieces and exposed seconds since start
    carry_rows = None  # plan 172: the carrying steps' CARRY_RANK_FIELDS since the last rank gather (carry only)
    _carry_calls = 72  # plan 172: the pacing's between calls of a step without the engine's region count

    def __init__(self, eng, ecfg, *, profile, max_num_seqs: int, max_batch_tokens: int, block: int = BLOCK,
                 emit=None, trace: bool = False, clock=time.time, near_end=None, exporter=None, sync=None,
                 exporter_async=None, gather=None, profiler=None, rank: int = 0, log=None, agree=None):
        super().__init__(eng, ecfg, profile=profile, max_num_seqs=max_num_seqs, max_batch_tokens=max_batch_tokens,
                         block=block, emit=emit, trace=trace, clock=clock, near_end=near_end)
        assert ecfg.prefill_varlen == "window", "the P/D prefill pool runs plan 48's window engine"
        self.max_seqs = max_num_seqs  # no decode batch here: the decode buckets do not bound the running set
        self.window = ecfg.prefill_window
        self.T = max(profile.prefill_buckets)
        self.W = self.T // self.window
        assert self.W * self.window == self.T, (self.T, self.window)
        self.mtp = bool(getattr(ecfg, "pd_mtp", False))
        self.exporter, self.sync = exporter, sync
        self.exporter_async = exporter_async
        # export2's final form: agree(flags) -> every rank's flags AND-ed (one all_reduce MIN over the pool's ranks;
        # replaces the release barrier); _xtick: between calls so far (launch ticks); _xstart: the tick at this step's
        # boundary (what was launched by then precedes this step's regions on the device)
        self.agree = agree
        self._xtick, self._xstart, self._xc = 0, 0, dict(launches=0, max_launch_s=0.0, read_s=0.0, launch_s=0.0)
        self._async_restore_setup()
        self.async_export = None
        if exporter_async is not None:  # per prefill step with async exports: the read/pack inside it vs its time
            self.async_export = dict(samples={k: collections.deque(maxlen=4096) for k in (
                "launch_ms", "finish_ms", "step_ms", "barrier_ms", "exposed_ms", "pieces", "max_launch_ms",
                "hold_ms", "hold_steps")},
                trace=collections.deque(maxlen=512), exports=0, sync_exports=0, rounds=0, spilled=0, max_rounds=0,
                pieces=0, max_piece_ms=0.0, exposed_s=0.0)
        self.exporting: list[_Export] = []  # async exports with chunks still to launch (spill: the next steps' rounds)
        # the async export's unit budget (begin_exports, _xplan): max_chunks per DP group with the pool profile's
        # export_per_group (each rank launches only its own group's exports), else max_chunks shared by the G groups
        # (main's)
        self.export_per_group = bool(getattr(self.profile, "export_per_group", False))
        # plan 96 (the pool profile's host_export): host-sourced exports in export2's final form with a host tier
        # ("served": the plan counts the device chunks only); `hx`: their counters (replicated plan: exports, host /
        # device / lost tokens; this rank: joins)
        self.host_export = ("served" if getattr(self.profile, "host_export", False) and exporter_async is not None
                            and getattr(exporter_async, "piece_s", 0.0) and self.host_layout is not None else None)
        self.hx = dict(mode=self.host_export, exports=0, host_exports=0, host_tokens=0, record_tokens=0,
                       lost_tokens=0, short=0, cancelled=0, joins=0, join_s=0.0, max_join_s=0.0, plan_sig=0)
        # plan 149 (HOST_EXPORT_FENCE): the deferrals past the first a host job may run before the drain joins it;
        # `hxf`: this rank's fence counters (None without plan 96). deferrals: final
        # host-sourced exports the agree deferred (export x retire; replicated); skips: drains that let such a job run
        # on instead of joining it; waits_avoided: the exports released after skips without a join (plan 96's rule
        # would have joined each); waits_avoided_s: from each first skip to its job's end, or to its forced join (the
        # wait plan 96's joins would have had); forced_joins / forced_join_s: the joins at the fence that waited;
        # alone_joins / alone_join_s: those in steps without rows; cj_* / other_*: carrying steps whose drain had a
        # deferred host-sourced export (plan 96's rule joins there) or not, their count and summed ms from the step's
        # launch to its retire's end (the agree wait included); fenced / max_deferred: the host-sourced exports released
        # after more than one deferral, the most deferrals of one (replicated). The release lag of every export:
        # async_export samples "defer_steps";
        # rows per carrying step (the rows kill line): stats' fence prefill_tokens / carrying_steps
        self.hx_fence = HOST_EXPORT_FENCE if self.host_export is not None else 0
        self.hxf = None if self.host_export is None else dict(
            fence=self.hx_fence, deferrals=0, fenced=0, max_deferred=0, skips=0, waits_avoided=0, waits_avoided_s=0.0,
            forced_joins=0, forced_join_s=0.0,
            alone_joins=0, alone_join_s=0.0, cj_steps=0, cj_ms=0.0, other_steps=0, other_ms=0.0)
        if self.hxf is not None:
            self.async_export["samples"]["defer_steps"] = collections.deque(maxlen=4096)
        self.ready: dict[int, object] = {}  # rid -> Seq: prompt done, held for its export
        self.exports: list[dict] = []  # export records waiting for the step boundary
        self.counters.update(ready=0, exports=0, export_bytes=0, export_steps=0, windows=0, windows_used=0,
                             window_rows=0, proactive_spills=0, proactive_spill_blocks=0)
        self.wall.update(export=0.0)
        self.step_trace = collections.deque(maxlen=TRACE_KEEP)
        self.rank, self.log = rank, log or (lambda *_: None)
        self._spill_defer_setup()  # plans 126 / 172 (after _async_restore_setup: the spill worker is attached by then)
        # plan 102: the leader's placement census (FLASHNEXT_PLACE_CENSUS=1, place_census.py; read-only, off by default)
        self.place_census = (place_census.PlaceCensus(self.G, self.T, self.max_seqs)
                             if rank == 0 and place_census.census_enabled() else None)
        self.gc = GcMeter.get()
        # every rank's RANK_FIELDS rows, gathered every RANK_GATHER_EVERY carrying steps: gather(rows) -> one list of
        # rows per rank (pd_rank: the pool's gloo all_gather); None: this rank's rows only
        self.gather = gather
        self.rank_rows: list = []
        self.numa_balance = collections.deque(maxlen=NUMA_KEEP)  # rank 0: /proc/vmstat NUMA counters per gather
        self.rank_spread = collections.deque(maxlen=TRACE_KEEP)
        self.region_every = REGION_TRACE_EVERY
        self.region_trace = None  # the latest sampled step's region timeline
        # the one NRT system profile of this lifetime (record op "profile"): profiler.start(root) / stop()
        self.profiler = profiler
        self.prof = None
        self._prof_rec = self._prof_marks = None
        self._progress_saved = None
        # plan 71: the coded tier's cap controller (leader decisions; every rank's last gathered usage)
        self.codec_ctl = dict(usage=None, requests=collections.deque(maxlen=64), applied=collections.deque(maxlen=64),
                              pending=None, gathers=0)
        self._census_setup()
        self._relink_verify_setup()
        self._restore_agree_setup()  # plan 173 (after _async_restore_setup and the log)
        self._bmark = dict(self.boundary)  # plan 105's timers at the previous step-trace row

    def _boundary_delta(self) -> dict:
        """Step trace: plan 105's boundary timers (AgentXScheduler.boundary) since the previous row."""
        b, m = self.boundary, self._bmark
        self._bmark = dict(b)
        return dict(rewalk_n=b["rewalk_n"] - m["rewalk_n"], rewalk_ms=_ms(b["rewalk_s"] - m["rewalk_s"]),
                    rematch_ms=_ms(b["rematch_s"] - m["rematch_s"]), phash_ms=_ms(b["phash_s"] - m["phash_s"]),
                    keys_ms=_ms(b["keys_s"] - m["keys_s"]), place_ms=_ms(b["place_s"] - m["place_s"]),
                    path_ms=_ms(b["path_s"] - m["path_s"]), parse_ms=_ms(b["parse_s"] - m["parse_s"]))

    def _export_counts(self) -> tuple:
        """(bytes this rank wrote into its arena, its export host seconds) so far: the async exporter's counters
        (launches + readback pieces + finish), else the synchronous exporter's (ArenaIO.export_to_arena); (0, 0)
        without either (stubs)."""
        io = getattr(self.exporter_async, "io", None)
        if io is not None:
            c = io.counters
            return c.get("export_bytes", 0), c.get("export_launch_s", 0.0) + c.get("export_read_s", 0.0)
        c = getattr(getattr(self.exporter, "__self__", None), "counters", None)
        if isinstance(c, dict):
            return c.get("export_bytes", 0), c.get("export_s", 0.0)
        return 0, 0.0

    def _stager_snap(self):
        if self.stager is None:
            return None
        s = dict(self.stager.stats)
        plane = getattr(self.stager, "plane", None)
        if plane is not None:
            # Sync plane busy_s directly so spill-only steps (with no pending restore drain) report worker activity.
            s["worker_busy_s"] = plane.stats.get("busy_s", 0.0)
        h = getattr(self.eng, "host", None)
        if h is not None and isinstance(getattr(h, "stats", None), dict):
            s["spill_wait_s"] = h.stats.get("spill_wait_s", 0.0)
            s["spill_worker_s"] = h.stats.get("spill_worker_s", 0.0)
        return s

    def _stager_delta(self, s0) -> dict:
        """Step trace: the stager's slices, waits for the worker and the worker's busy time since snapshot s0."""
        if s0 is None:
            return dict(restore_slices=None, plane_wait_ms=None, plane_busy_ms=None, spill_wait_ms=None)
        s1 = self._stager_snap()
        d = {k: s1.get(k, 0) - s0.get(k, 0)
             for k in ("slices", "ready_wait_s", "worker_busy_s", "spill_wait_s")}
        thr = "worker_busy_s" in s1
        has_sw = "spill_wait_s" in s1
        return dict(restore_slices=d["slices"], plane_wait_ms=_ms(d["ready_wait_s"]) if thr else None,
                    plane_busy_ms=_ms(d["worker_busy_s"]) if thr else None,
                    spill_wait_ms=_ms(d["spill_wait_s"]) if has_sw else None)

    def _tail_delta(self, s0, t0) -> dict:
        """Step trace (j314): the slices the step's drain issued after its launches and the worker's busy time during
        it, since snapshot t0 (None without a stager)."""
        if s0 is None:
            return dict(restore_tail_slices=None, plane_tail_ms=None)
        return dict(restore_tail_slices=self.restore_tail[0] - t0[0], plane_tail_ms=_ms(self.restore_tail[1] - t0[1]))

    def _defer_counts(self):
        """Plans 126 / 172: (queued, pumped, ended, fence wait s, end wait s, fenced, launch s) of this rank's host
        store (None when off); ended counts the valve's launches."""
        if self.spill_defer is None:
            return None
        d = self.eng.host_spill_defer_stats()
        return (d.get("chunks", 0), d.get("pumped", 0), d.get("ended", 0) + d.get("valve", 0),
                d.get("fence_wait_s", 0.0), d.get("end_wait_s", 0.0), d.get("fenced_w", 0) + d.get("fenced_r", 0),
                d.get("launch_s", 0.0))

    def _defer_delta(self, st) -> dict:
        d0 = st.dq0
        if d0 is None:
            return dict(spill_deferred=None, spill_pumped=None, spill_ended=None, spill_fence_wait_ms=None,
                        spill_end_wait_ms=None, spill_queued=None, spill_fenced=None, spill_launch_ms=None,
                        spill_exposed_ms=None, spill_gate_deferred=None, spill_max_forced=None)
        d1 = st.dq1 if st.dq1 is not None else self._defer_counts()
        carry = self.spill_defer == "carry"
        out = dict(spill_deferred=d1[0] - d0[0], spill_pumped=d1[1] - d0[1], spill_ended=d1[2] - d0[2],
                   spill_fence_wait_ms=_ms(d1[3] - d0[3]), spill_end_wait_ms=_ms(d1[4] - d0[4]),
                   spill_queued=st.cq1 if carry else None, spill_fenced=d1[5] - d0[5] if carry else None,
                   spill_launch_ms=_ms(d1[6] - d0[6]) if carry else None, spill_exposed_ms=None,
                   spill_gate_deferred=None, spill_max_forced=None)
        if carry:
            out.update(self._carry_exposed(st, d1[6] - d0[6]))
        return out

    def _carry_exposed(self, st, launch_s: float) -> dict:
        """Plan 172: the step's exposed carry wall (once per step, at its trace): the launches outside the pump's
        pieces in full (the step's launch wall less the pieces' share), plus the pieces no blocking lagged wait hid
        (host_kv.CarryExposure, resolved now: one the step's end leaves open counts); without a meter every launch
        counts. Adds to this rank's total (carry_tot)."""
        ex = getattr(st, "expo", None)
        if ex is not None:
            ex.resolve(end=True)
            s = max(0.0, launch_s - ex.launch_s) + ex.exposed_s
        else:
            s = launch_s
        tot = self.carry_tot
        if tot is not None:
            tot["exposed_s"] = tot.get("exposed_s", 0.0) + s
        c = getattr(st, "carry", None)
        return dict(spill_exposed_ms=_ms(s), spill_gate_deferred=c[2] if c is not None and len(c) > 2 else 0,
                    spill_max_forced=c[3] if c is not None and len(c) > 3 else 0)

    def _host_counts(self) -> tuple:
        """(spilled blocks, spilled tokens, restores, restored tokens) over the groups' host tiers."""
        out = [0, 0, 0, 0]
        for tr in self.tries:
            h = getattr(tr, "host", None)
            if h is not None:
                c = h.counters
                out[0] += c["host_spilled_blocks"]
                out[1] += c["host_spilled_tokens"]
                out[2] += c["host_restores"]
                out[3] += c["host_restored_tokens"]
        return tuple(out)

    # ------------------------------------------------------------------------------------------ records
    def apply(self, records) -> list[int]:
        base = []
        for rec in records:
            op = rec["op"]
            if op == "export":
                self.exports.append(rec)
            elif op == "new":
                base.append(dict(rec, max_new=0))  # the prefill reserves the prompt only
            elif op == "cancel":
                base.append(rec)
            elif op == "profile":
                self._profile_request(rec)
            elif op == "host_cap":  # the supervisor's RAM guard at ready (plan 62, host_budget.py); plan 71's r
                r = host_codec_ctl.apply_cap(self, rec)
                if self.rank == 0 and r is not None:
                    hl = self.host_layout
                    self.log(f"host tier cap: {r['cap_units']} units of {hl['unit_bytes']} B = "
                             f"{r['cap_units'] * hl['unit_bytes'] / 2**30:.2f} GiB per rank (reservation "
                             f"{hl.get('reserve_units', hl['cap_units'])} units, raw rows {hl.get('raw', True)}"
                             + (f"; coded: {r['phys_units']} physical units, r {r['r']}" if "phys_units" in r else "")
                             + f"); {r['drops']} host entries dropped")
                    if "phys_units" in r:
                        self.codec_ctl["applied"].append(dict(step=self.step_no, **r))
            else:
                raise ValueError(f"prefill pool: unexpected record op {op!r}")
        # If any cancelled request still has queued async-restore slices in the stager, drain the stager
        # before releasing its device KV blocks and state slot so queued scatters cannot overwrite a
        # newly admitted request that reuses those blocks/slot in the same step.
        if self.stager is not None and self.restoring:
            cancelling = {rec["rid"] for rec in base if rec["op"] == "cancel"}
            if cancelling & self.restoring.keys():
                self.stager.drain()
                for rid in cancelling:
                    self.restoring.pop(rid, None)
        cancelled = super().apply(base)
        if cancelled:
            gone = set(cancelled)
            for rid in gone:
                self.ready.pop(rid, None)
            self.exports = [e for e in self.exports if e["rid"] not in gone]
            if self.host_export is not None:
                # plan 96: stop their host jobs, end their holds (the router frees the extents)
                self._xcancel([e for e in self.exporting if e.s.rid in gone])
            self.exporting = [e for e in self.exporting if e.s.rid not in gone]  # no record written yet: dropped
        return cancelled

    def _spill_defer_setup(self) -> None:
        """Plans 126 / 172 (the pool profile's spill_carry, default off; module docstring "Spill carry"): the host
        tiers' proactive and evict spills queue their KV gathers on this rank's store, launched by the step's pieces
        at a paced budget (`_carry_pump`), behind the forward's fence (`_sx_launch`), by the valve at the step's end
        (`_sx_book`); the store keeps the restore and reader fences. Needs the spill worker (plan 87 stage 2, a
        restore stager's): else off, logged."""
        from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

        mode = "carry" if getattr(self.profile, "spill_carry", False) else None
        self.spill_defer_asked = mode
        ok = getattr(self.eng, "host_spill_deferrable", None)
        self.spill_defer = mode if mode is not None and ok is not None and ok() else None
        self.spill_defer_piece = H.SPILL_DEFER_PIECE
        if self.spill_defer == "carry":  # plan 172: queued chunks carried across steps (`_carry_pump`, `_sx_book`)
            self.spill_carry_blocks, self.spill_carry_max = H.SPILL_CARRY_BLOCKS, H.SPILL_CARRY_MAX
            chunk = int((self.host_layout or {}).get("chunk") or H.CHUNK)
            self._carry_chunks = max(1, -(-self.spill_carry_blocks // chunk))  # a step's budget in whole chunks
            self.carry_tot = dict(gate_deferred=0, max_forced=0, exposed_s=0.0)
            self.carry_rows = []  # each carrying step's CARRY_RANK_FIELDS until the rank gather
            # the lagged waits' meter (Engine.run_regions; engines without region launches have none: no gate, every
            # piece exposed) and the gate
            if callable(getattr(self.eng, "run_regions", None)):
                self.eng.wait_meter = H.LagWaits()
            self.spill_carry_gate = bool(self.carry_gate) and getattr(self.eng, "wait_meter", None) is not None
            self.spill_carry_yield = bool(self.carry_yield)  # the pump's and the valve's puts behind restore slices
        else:
            self.spill_carry_blocks = self.spill_carry_max = self.carry_rows = None
            if getattr(self.eng, "wait_meter", None) is not None:  # an engine reused across schedulers
                self.eng.wait_meter = None
        if mode is not None and self.spill_defer is None:
            self.log(f"prefill rank {self.rank}: the pool profile's spill_carry needs the spill worker (a restore "
                     f"stager: the deployment's async_restore with a host tier on the window engine): spill gathers "
                     f"launch at the decision")
        fy = getattr(self.eng, "host_spill_yield", None)
        if self.spill_defer is None:
            if ok is not None and ok():  # an engine reused across schedulers: this one's mode
                self.eng.host_spill_defer(False)
                if fy is not None:
                    fy(False)
            return
        causes = frozenset(("proactive", "evict"))
        for tr in self.tries:
            if tr.host is not None:
                tr.host.defer_causes = causes
        self.eng.host_spill_defer(True)
        if fy is not None:
            fy(self.spill_carry_yield)

    def _carry_pump(self, inner, calls: int):
        """Plan 172 (carry): the step's between with the carry's pump after the rank's own pieces (`inner`, None
        without exports or restores; called until it returns non-True, as Engine.HostPieces does). Its launch-loop
        calls (`calls` expected) launch the oldest queued chunk at most once a call, while the step's launched local
        blocks stay below spill_carry_blocks x (calls so far / calls): the budget spread over the step; with more
        than spill_carry_max blocks queued a call launches up to spill_defer_piece chunks (the excess). Never waits
        (no room: nothing launched). It asks for more calls only while it has more to launch this step, never in the
        post-launch loop (no region launch since the previous call): the queue carries to the next steps. The gate
        (spill_carry_gate): a budget launch only right after a lagged wait that blocked and that no earlier call saw
        (eng.wait_meter, host_kv.LagWaits); else the call defers (counted). Each call's wall goes to the step's
        CarryExposure (`between.expo`; None without a meter)."""
        eng, B, M, k = self.eng, self.spill_carry_blocks, self.spill_carry_max, self.spill_defer_piece
        P = max(1, int(calls))
        alive = [inner is not None]
        last = [None]
        got = [0, 0, 0, 0]  # launch-loop calls, local blocks launched, gate-deferred calls, cap-forced calls
        meter = getattr(eng, "wait_meter", None)
        gate = bool(getattr(self, "spill_carry_gate", False)) and meter is not None
        tot = getattr(self, "carry_tot", None)
        if tot is None:
            tot = {"gate_deferred": 0, "max_forced": 0}
        expo = None
        if meter is not None:
            from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

            expo = H.CarryExposure(meter, int(getattr(eng, "prefill_wait_lag", 0) or 0))
        launch_s = getattr(eng, "host_spill_launch_s", None) if expo is not None else None
        seen = [meter.n if meter is not None else 0]  # the meter's wait count at the previous call
        clock = time.perf_counter

        def between():
            more = False
            if alive[0]:
                more = inner() is True
                alive[0] = more
            n = getattr(eng, "launches", None)
            post = n is not None and n == last[0]
            last[0] = n
            if post:
                return more
            t0 = clock()
            l0 = launch_s() if launch_s is not None else 0.0
            got[0] += 1
            fresh = meter is not None and meter.n != seen[0] and meter.last_blocked
            if meter is not None:
                seen[0] = meter.n
            q = eng.host_spill_queued_blocks()
            if q > M:
                got[1] += eng.host_spill_carry(k)
                got[3] += 1
                tot["max_forced"] += 1
            elif q and got[1] < B * got[0] / P:
                if gate and not fresh:
                    got[2] += 1
                    tot["gate_deferred"] += 1
                else:
                    got[1] += eng.host_spill_carry(1)
            q = eng.host_spill_queued_blocks()
            if expo is not None:
                expo.call(meter.n, clock() - t0, (launch_s() - l0) if launch_s is not None else 0.0)
            return more or (q > M or (q > 0 and got[1] < B))

        between.carry = got
        between.expo = expo
        return between

    def _carry_calls_of(self, segs) -> int:
        """Plan 172's pacing: the step's between calls, its region launches from region prefill_wait_lag on
        (Engine.prefill_region_count at the step's bucket); an engine without the region count: _carry_calls."""
        eng = self.eng
        f = getattr(eng, "prefill_region_count", None)
        if f is None or not segs:
            return self._carry_calls
        ends: dict = {}
        for sq, _, n in segs:
            ends[sq.rid] = ends.get(sq.rid, sq.req.seq_len) + n
        try:
            n = f(eng._ctx_bucket(max(ends.values()))) - int(getattr(eng, "prefill_wait_lag", 0) or 0)
        except Exception:  # noqa: BLE001 - pacing only
            return self._carry_calls
        return max(1, n)

    def _spill_fence_segs(self, segs) -> None:
        """Plan 126's forward fence (the carry's): before the step's launch, the queued spill gathers of the blocks
        its own-group segments write launch first: positions [seq_len, seq_len + n) (the target's KV, and the MTP
        layer's at the same positions: Engine._mtp_window_inputs reuses the target's), and one block after them as
        margin. Never a block before seq_len // 32: a block the request shares is never written (Alloc.
        assert_writable's owner-only rule) and one it owns alone was written, so fenced, in an earlier step. A
        segment whose blocks are not all allocated yet (never with AgentX's eager admission: Engine.prefill_windows
        would allocate them at the launch) launches every queued chunk."""
        eng = self.eng
        own = eng.own
        gbs = []
        for s, g, n in segs:
            if g != own:
                continue
            r = s.req
            bl = r.blocks
            a, b = r.seq_len, r.seq_len + n
            if len(bl) < -(-b // BLOCK):
                eng.host_spill_drain()
                return
            gbs.extend(bl[a // BLOCK:-(-b // BLOCK) + 1])
        if gbs:
            eng.host_spill_fence_write(own, gbs)

    def _async_restore_setup(self) -> None:
        """Plan 62, FLASHNEXT_PD_ASYNC_RESTORE=1 (Engine.host_stager): admission queues each host restore's fill on
        the engine's RestoreStager; the step's between pieces issue it while the regions run (after the async
        exports), the rest right after the launches. A restored request computes from the next step (in-order
        execution lands its scatters before that step's regions), and its host entry stays until the step's end."""
        mk = getattr(self.eng, "host_stager", None)
        self.stager = mk() if (mk is not None and self.host_layout is not None) else None
        self.restoring: dict = {}  # rid -> ready step: admitted with a host restore, no window before that step
        self.restore_issue_s = 0.0  # _restores_issued's time (the stager's drain after the step's launches)
        self.restore_tail = [0, 0.0]  # the drains' slices and the worker's busy seconds during them (j314)
        from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

        # plan 87 multi-step restores (H.RESTORE_MAX_STEPS, H.RESTORE_STEP_SLICES): per group the replicated model of
        # its restore backlog (slices) and its batches [ready step, own stager's slice mark or None, slices, {trie:
        # held host entries}], oldest first; `restoring` maps each restoring rid to its ready step
        self.restore_max_steps, self.restore_step_slices = int(H.RESTORE_MAX_STEPS), int(H.RESTORE_STEP_SLICES)
        self._rq_backlog = collections.defaultdict(int)
        self._rq_batches = collections.defaultdict(collections.deque)
        self.restoring = {}
        self.restore_counters = dict(batches=0, multi_step=0, forced=0, max_steps=0, carried_slices=0)
        # plan 111 (own_marks, on a restore stager only): the step-end drain counts only the due batches whose slices
        # this rank's stager holds (each batch's 5th field, from the stager's per-group tally RestoreStager.added_by);
        # restore_diag: the per-rank drain fields and the forced-slice counters (with own marks on a stager, or their
        # switches). _rq_seen: the tally at the last planning (None: no tally kept or read, so every batch counts: own
        # marks and the diagnostics off, or a stager without one, e.g. the CPU fakes, which queue every group's
        # restores on one stager). No stager (main's profiles): nothing here acts and no plan 111 field appears
        own = bool(self.own_marks) and self.stager is not None
        self.restore_own, self.restore_diag = own, own or restore_diag_of()
        tally = getattr(self.stager, "added_by", None)
        self._rq_seen = dict(tally) if tally is not None and self.restore_diag else None
        if self.restore_diag:
            self.restore_counters.update(forced_slices=0, forced_steps=0, own_marks=own, own_marks_off=0)
        if self.stager is not None and hasattr(self.stager, "attach_spills"):  # plan 87 stage 2: spills on its worker
            self.stager.attach_spills()
        if self.stager is not None:
            for tr in self.tries:
                tr.host.hold_restores = True
        # the proactive pre-spill (_proactive_spill): the profile's watermark (0: off) and budget (0: the host
        # plane's SPILL_INFLIGHT chunks per shard)
        free, budget = (int(getattr(self.profile, f"proactive_spill_{k}_blocks", 0)) for k in ("free", "budget"))
        if free < 0 or budget < 0:
            raise ValueError(f"proactive_spill_free_blocks {free}, proactive_spill_budget_blocks {budget}: expected "
                             "non-negative ints")
        self.proactive_spill_free = free
        hl = self.host_layout or {}
        chunk = int(hl.get("chunk") or getattr(getattr(self.eng, "host", None), "chunk", H.CHUNK))
        shards = max(1, int(hl.get("shards") or getattr(self.eng, "kv_shards", 1) or 1))
        self.proactive_spill_budget = budget or max(1, H.SPILL_INFLIGHT * chunk * shards)
        self._proactive_idle: list = [None] * self.G

    def _restore_slices(self, s) -> int:
        """A host restore's slices on the busiest shard of its group: 64-block chunks (the host tier's) plus its
        state (replicated: from the request's restored blocks)."""
        C = getattr(getattr(self.eng, "host", None), "chunk", 64)
        S = max(1, int(getattr(self.eng, "kv_shards", 1) or 1))
        n = (s.adm.get("host") or 0) // BLOCK
        per = [0] * S
        for gb in s.req.blocks[:n]:
            per[gb % S] += 1
        return max(-(-c // C) for c in per) + 1

    def _plan_restores(self, rids: list, held0: dict) -> None:
        """This step's host restores (replicated on every rank): per group one batch, ready at the step after the
        group's modelled backlog (RESTORE_STEP_SLICES per step) is through, at most RESTORE_MAX_STEPS steps on; its
        held host entries (touched this step: past held0's lengths) are released once it is issued."""
        t = self.step_no
        by: dict = collections.defaultdict(list)
        for rid in rids:
            by[self.live[rid].req.group].append(rid)
        mine = self._restores_mine(by)
        kept = self._ra_take_kept() if self.restore_agree is not None else None
        for g, rs in sorted(by.items()):
            n = sum(self._restore_slices(self.live[rid]) for rid in rs)
            self._rq_backlog[g] += n
            k = max(1, min(self.restore_max_steps, -(-self._rq_backlog[g] // max(1, self.restore_step_slices))))
            q = self._rq_batches[g]
            ready = max(t + k, q[-1][0] if q else 0)
            # the stager's slice count after this admission: the end of every restore queued so far (an engine
            # queues only its own group's; the CPU fakes every group's)
            mark = self.stager.added if (self.stager is not None and hasattr(self.stager, "added")) else None
            # plan 111: [ready step, mark, slices, held entries, this rank's stager holds slices of the batch (True:
            # unknown, it may)]; the 5th is per rank (as the mark), the rest replicated. Plan 173: + its requests (a
            # postponement moves their ready step), its postponements so far, and (verify mode, per rank) this
            # stager's restores of it [(pairs, state)]
            q.append([ready, mark, n, {}, mine is None or g in mine, list(rs), 0, kept.get(g) if kept else None])
            for rid in rs:
                self.restoring[rid] = ready
            c = self.restore_counters
            c["batches"] += 1
            c["multi_step"] += ready - t > 1
            c["max_steps"] = max(c["max_steps"], ready - t)
            if self.restore_agree is not None:
                c["restored_requests"] += len(rs)
        for g, n0 in held0.items():  # the entries touched this step (trie g is group g's): its newest batch
            new = self.tries[g].host.restoring[n0:]
            q = self._rq_batches[g]
            if new and q and q[-1][0] > t:
                q[-1][3][g] = q[-1][3].get(g, []) + list(new)

    def _restores_mine(self, by: dict) -> set | None:
        """Plan 111: the DP groups whose host restores this step's admission queued on this rank's stager (the groups
        whose RestoreStager.added_by entry moved since the last planning), or None when every batch is to count as
        this stager's (no tally kept: own marks and the diagnostics off, or a stager without one). A tally that does
        not account for its slices (slices queued without a group, or for a group with no batch this step) turns the
        rule off for good (today's rule from then on, logged: own_marks_off)."""
        if self._rq_seen is None:
            return None
        tally = self.stager.added_by
        adv = {g for g, v in tally.items() if self._rq_seen.get(g) != v}
        self._rq_seen = dict(tally)
        if None in adv or not adv <= set(by):
            self._rq_seen, self.restore_own = None, False
            self.restore_counters["own_marks_off"] += 1
            self.log(f"prefill rank {self.rank}: restore stager slices of groups {sorted(adv, key=str)} with batches "
                     f"of {sorted(by)} at step {self.step_no}: own restore marks off, every due batch drains")
            return None
        return adv

    def _restores_issued(self, segs=None) -> None:
        """The step-end restore drain (what is due at the next step), then the release of the held host entries of
        the batches it issued. Plan 173 (restore_agree; `segs`: the step's segments, from _sx_restores): a bounded
        drain and the step's flags (`_restores_bounded`); the release follows the agree (`_sx_restore_agree`). A step
        without rows (segs None: _sx_begin) keeps the full drain."""
        t = time.perf_counter()
        nxt = self.step_no + 1
        agreed = self.restore_agree is not None and segs is not None
        if self.stager is not None:
            # plan 87: what the worker has not finished of the restores due at the next step (the rest go on in the
            # next step's pieces), waited for here (the step's exposed restore time, step trace restore_issue_ms)
            due = [b for q in self._rq_batches.values() for b in q if b[0] <= nxt and b[1] is not None]
            # Plan 111 (restore_own) invariant: before step nxt's forward, every slice this rank's stager holds of a
            # batch due at nxt is issued. A batch's mark is this stager's `added` right after its planning step's
            # admission, so every slice the stager holds of it lies below its mark (slices issue in add order), and
            # draining to the largest mark among the due batches this stager holds (b[4]: its tally moved for the
            # batch's group in that step; an engine's split-layout stager holds only its own group's, a pooled
            # store's may hold others') issues them all. A batch with no slice on this stager needs no wait here:
            # the ranks whose stagers hold it drain it by the same rule. Batches not due keep going in the next
            # steps' pieces, as their own ready step requires. Without restore_own (or for a stager whose holdings
            # are unknown: b[4] True) every due batch's mark counts: today's rule, which also issues this rank's
            # not-yet-due slices whenever another group's batch is due (forced: counted with restore_diag)
            marks = [b[1] for b in due if b[4] or not self.restore_own]
            plane = getattr(self.stager, "plane", None)
            n0, b0 = self.stager.stats.get("slices", 0), plane.stats["busy_s"] if plane is not None else 0.0
            i0 = getattr(self.stager, "issued", None) if self.restore_diag else None
            if self.restore_max_steps <= 1:
                self.stager.drain()
            elif agreed:  # plan 173: the capped wait, then this rank's flags (the agree decides the ready steps)
                self._restores_bounded(nxt)
            elif marks:
                self.stager.drain(max(marks))
            if i0 is not None:  # the slices this drain issued past the end of the due batches this stager holds
                f = max(0, self.stager.issued - max([i0] + [b[1] for b in due if b[4]]))
                self.restore_counters["forced_slices"] += f
                self.restore_counters["forced_steps"] += f > 0
            if plane is not None:
                self.restore_tail[0] += self.stager.stats.get("slices", 0) - n0
                self.restore_tail[1] += plane.stats["busy_s"] - b0
            if hasattr(self.stager, "added"):
                self.restore_counters["carried_slices"] += self.stager.added - self.stager.issued
        if agreed:  # plan 173: the release after the step's agree (_sx_restore_agree)
            assert self._ra_pending is not None and self._ra_pending[0] == nxt, (self._ra_pending, nxt)
        elif self.stager is not None:
            self._restores_release(nxt)
        self.restore_issue_s += time.perf_counter() - t

    def _restores_release(self, nxt: int) -> None:
        """The batches due at step nxt leave the model (their slices are issued on every rank); every held host entry
        is released, those of the batches left (not issued yet) held again; the modelled backlog moves one step on."""
        for tr in self.tries:
            if tr.host is not None:
                tr.host.release_restores()
        for g, q in self._rq_batches.items():
            while q and q[0][0] <= nxt:
                b = q.popleft()
                if self.restore_agree is not None and b[6]:  # plan 173: a batch postponed b[6] times, now ready
                    self._ra_released(b)
            left = sum(b[2] for b in q)
            self._rq_backlog[g] = min(max(0, self._rq_backlog[g] - self.restore_step_slices), left)
            if self.tries[g].host is not None:  # the entries of restores not issued yet stay held
                self.tries[g].host.restoring.extend(he for b in q for he in b[3].get(g, ()))

    # ------------------------------------------------------------------------------------------ plan 173
    def _restore_agree_setup(self) -> None:
        """Plan 173 (the pool profile's restore_agree): the agreed rule's settings, or a logged refusal (the full
        drain: restore_agree_refusal). Its counters join restore_counters (async_restore) only when it runs."""
        cfg = restore_agree_of(self.profile)
        self.restore_agree = self.restore_agree_refused = None
        if cfg is None:
            return
        why = restore_agree_refusal(stager=self.stager, agree=self.agree is not None,
                                    max_steps=self.restore_max_steps, own_marks=self.own_marks,
                                    coded=bool(getattr(self.profile, "host_codec", False)))
        if why is not None:
            self.log(f"prefill rank {self.rank}: restore_agree refused ({why}): the full restore drain")
            self.restore_agree_refused = why
            return
        self.restore_agree = cfg
        self._ra_rank = dict(agree_n=0, agree_zeros=0, agree_capped=0, agree_postponed=0)
        self._ra_kept = 0  # verify mode: the postponed batches read back so far (this rank)
        # replicated (the same on every rank) but verified_*: this rank's read-backs
        self.restore_counters.update(agrees=0, postponed_batches=0, postponed_requests=0, postponed_steps=0,
                                     forced_postpones=0, restored_requests=0, released_postponed=0,
                                     postponed_distinct=0, postponed_extra_steps=0, chained_batches=0,
                                     max_postponed=0, verified_batches=0, verified_blocks=0)
        if cfg["verify"] and hasattr(self.stager, "keep_adds"):
            self.stager.keep_adds()
        self.log(f"prefill rank {self.rank}: agreed restore readiness on: {cfg}")

    def _restores_bounded(self, nxt: int) -> None:
        """Plan 173: the step-end drain under the agreed rule. The DP groups with a batch due at nxt are replicated;
        this rank's own slices of each one's due batches (plan 111's marks: the due batches this stager holds) are
        issued while the wait cap lasts (the slices the worker finished at once, then waits up to the deadline, in
        mark order: slices issue in add order); its flag is 1 when every one is issued (or the stager holds none),
        else 0. `_sx_restore_agree` sends the flags (the agree decides; the cap only shapes this rank's flag)."""
        st = self.stager
        groups = sorted(g for g, q in self._rq_batches.items() if any(b[0] <= nxt for b in q))
        own = {}
        for g in groups:
            ms = [b[1] for b in self._rq_batches[g]
                  if b[0] <= nxt and b[1] is not None and (b[4] or not self.restore_own)]
            if ms:
                own[g] = max(ms)
        flags = [1] * len(groups)
        if own:
            deadline = self._ra_clock() + self.restore_agree["wait_ms"] / 1e3
            for g in sorted(own, key=own.get):
                if st.issued < own[g]:
                    st.drain(own[g], deadline=deadline)
            flags = [int(g not in own or st.issued >= own[g]) for g in groups]
        capped = 0 in flags
        if capped:  # per rank (its own flags): not in the replicated restore_counters
            self._ra_rank["agree_capped"] += 1
        self._ra_pending = (nxt, groups, flags, capped)

    def _sx_restore_agree(self, st) -> None:
        """Plan 173 (after the exports' retire): the step's restore flags through the pool's agree (once, when a
        group has a batch due at the next step: the same steps on every rank); every due batch of a group whose flag
        came back 0 is postponed one step (its ready step and its requests' `restoring` move on; its held entries
        stay held: it stays in the model); then the release of what is issued on every rank (`_restores_release`)."""
        p, self._ra_pending = self._ra_pending, None
        st.ra = None
        if p is None:
            return
        t0 = time.perf_counter()
        nxt, groups, flags, capped = p
        c, ra, rk = self.restore_counters, self.restore_agree, self._ra_rank
        moved = 0
        if groups:
            if ra["force"] and (c["agrees"] + 1) % ra["force"] == 0:  # replicated: the same agrees on every rank
                flags = [0] * len(groups)
                c["forced_postpones"] += 1
            got = [int(x) for x in self.agree(list(flags))]
            if len(got) != len(groups):
                raise RuntimeError(f"restore agree: {len(got)} flags back for {len(groups)} groups")
            c["agrees"] += 1
            rk["agree_n"] += 1
            rk["agree_zeros"] += flags.count(0)
            for g, f in zip(groups, got):
                if f:
                    continue
                for b in self._rq_batches[g]:
                    if b[0] > nxt:
                        break
                    b[0] = nxt + 1
                    b[6] += 1
                    moved += 1
                    c["postponed_requests"] += len(b[5])
                    for rid in b[5]:
                        if rid in self.restoring:
                            self.restoring[rid] = nxt + 1
            c["postponed_batches"] += moved
            c["postponed_steps"] += moved > 0
            rk["agree_postponed"] += moved
        self._restores_release(nxt)
        st.ra = (moved, _ms(time.perf_counter() - t0), int(capped))

    def _ra_released(self, b) -> None:
        """Plan 173: a batch released after b[6] postponements (replicated counters: its requests, their extra
        steps, the chained ones); verify mode: this rank's restores of it read back first (`_ra_verify`)."""
        c = self.restore_counters
        c["released_postponed"] += 1
        c["postponed_distinct"] += len(b[5])
        c["postponed_extra_steps"] += b[6] * len(b[5])
        c["chained_batches"] += b[6] > 1
        c["max_postponed"] = max(c["max_postponed"], b[6])
        if len(b) > 7 and b[7] and self._ra_kept < self.restore_agree["verify"]:
            self._ra_verify(b)

    def _ra_verify(self, b) -> None:
        """Plan 173 verify mode: this rank's restores of a postponed batch, at its agreed ready step (their slices
        issued, their host entries still held), read back from the device and compared bit for bit with the host
        tier's bytes: each restore's last chunk of this rank's blocks and its state slot (HostKV.verify_restored). A
        difference raises: a rank never serves a restore it read wrong."""
        h = getattr(self.eng, "host", None)
        fn = getattr(h, "verify_restored", None)
        if fn is None:
            return
        self._ra_kept += 1
        c = self.restore_counters
        for pairs, state in b[7]:
            res = fn(pairs, state, last=getattr(h, "chunk", 64))
            c["verified_blocks"] += res["blocks"]
            if res["kv_bad"] or res["state_bad"]:
                self.log(f"prefill rank {self.rank}: RESTORE AGREE VERIFY FAILED at step {self.step_no}: {res}")
                raise RuntimeError(f"plan 173 verify: a postponed restore's bytes differ from the host tier's: {res}")
        c["verified_batches"] += 1

    def _ra_take_kept(self) -> dict | None:
        """Plan 173 verify mode: this step's restores on this rank's stager by DP group {group: [(pairs, state)]}
        (RestoreStager.keep_adds), while postponed batches are still to be read back; None otherwise."""
        take = getattr(self.stager, "take_kept", None)
        if not self.restore_agree["verify"] or take is None:
            return None
        recs = take()
        if self._ra_kept >= self.restore_agree["verify"]:
            self.stager.keep_adds(False)
            return None
        out: dict = collections.defaultdict(list)
        for grp, pairs, state in recs:
            out[grp].append((pairs, state))
        return out

    def _ra_trace(self, st) -> dict:
        """Plan 173's step-trace fields (None when off)."""
        ra = getattr(st, "ra", None)
        if ra is None:
            return dict(restore_postponed=None, restore_agree_ms=None, restore_capped=None)
        return dict(restore_postponed=ra[0], restore_agree_ms=ra[1], restore_capped=ra[2])

    def _ra_row(self, st) -> list:
        """Plan 173: RESTORE_AGREE_RANK_FIELDS of this rank's row (the step's capped bit, then its switch counters)."""
        ra, rk = getattr(st, "ra", None), self._ra_rank
        return [float(ra[2] if ra is not None else 0), float(rk["agree_n"]), float(rk["agree_zeros"]),
                float(rk["agree_capped"]), float(rk["agree_postponed"])]

    def _restore_spread(self, vals: list) -> dict:
        """restore_spread of one step's rows; plan 173: every rank's switch counters kept from them (the last step
        of the gather wins: stats restore_agree.ranks)."""
        out = restore_spread(vals)
        if self.restore_agree is not None:
            rk = restore_agree_ranks(vals)
            if rk is not None:
                self.restore_agree_ranks = dict(rk, step=int(vals[0][0]))
        return out

    def _proactive_spill(self, admit_spilled: list[bool]) -> None:
        """SPMD-deterministic keep-on-device pre-spill: for each DP group below `proactive_spill_free` total free
        blocks (with no admission spill and no pending restore backlog this step), spill the shallowest unspilled
        ancestor entry (or the leaf itself) of LRU unspilled leaves up to `proactive_spill_budget` global blocks
        without evicting from `PrefixCache`. A copy takes only free host units or other redundant copies' (plan 99,
        HostTier.spill no_drop): the first one skipped ends the group's copies for the step."""
        watermark, budget = self.proactive_spill_free, self.proactive_spill_budget
        if watermark <= 0 or budget <= 0:
            return
        for g in range(self.G):
            tr = self.tries[g]
            h = tr.host
            if h is None or admit_spilled[g] or self._rq_backlog.get(g, 0) > 0:
                continue
            if sum(self.eng.alloc(g).free_counts()) >= watermark:
                continue
            idle = self.__dict__.get("_proactive_idle")
            if idle is None:
                idle = self._proactive_idle = [None] * self.G
            sig = (tr.version, h.version, h.cap_units, tuple(he.seq for he in h.restoring),
                   tuple(s.rid for s in self.waiting))
            if idle[g] == sig:
                continue
            # Check `node.twin() is None` (not just `twin().entry is None`): under host_prune=True a pruned ancestor
            # still holds live KV blocks on host (`twin()` alive, `entry` None), so re-spilling would ping-pong
            # state-only writes with 0 new KV blocks. Compute `_targets` / `_host_targets` lazily so empty or idle
            # scans never walk `self.waiting`. (The node reads are the trie's methods: PrefixCache.spill_candidates,
            # twinned, untwinned_walk, entry_path, so the native tier, plan 114, runs them on its own nodes.)
            cand = tr.spill_candidates(h.host_min)
            if not cand:
                idle[g] = sig
                continue
            keep = self._targets(g)
            leaves = sorted((e for e in cand if e not in keep), key=lambda e: (e.last_used, e.seq))
            if not leaves:
                idle[g] = sig
                continue
            hkeep = None
            used = 0
            stop = False
            for e in leaves:
                if used >= budget or stop:
                    break
                while used < budget and not tr.twinned(e):
                    # Walk upward from `e.node` to the first host-twinned ancestor (or root) and track the shallowest
                    # eligible entry without allocating the full root path unless it actually fits within `budget`.
                    anc, steps, anc_steps = tr.untwinned_walk(e, h.host_min)
                    if anc is None:
                        break
                    delta = steps - anc_steps + 1
                    if delta <= 0 or used + delta > budget:
                        break
                    if hkeep is None:
                        hkeep = self._host_targets(g)
                    b0 = h.counters["host_spilled_blocks"]
                    if h.spill(tr.entry_path(anc), anc, protect=hkeep, cause="proactive", no_drop=True) is None:
                        stop = True  # no room without a host-only entry's: none more this step
                        break
                    spilled = h.counters["host_spilled_blocks"] - b0
                    used += max(delta, spilled)
                    self.counters["proactive_spills"] += 1
                    self.counters["proactive_spill_blocks"] += spilled
            if used == 0:
                idle[g] = sig
            else:
                idle[g] = None

    def idle(self) -> bool:
        return (not self.waiting and not self.exports and not self.exporting
                and not any(s.in_prefill for run in self.running for s in run))

    # ------------------------------------------------------------------------------------------ exports
    def _take_ready(self, rec):
        s = self.ready.pop(rec["rid"], None)
        if s is None:
            raise ValueError(f"export order for request {rec['rid']}, which is not ready on this pool")
        if not 0 <= rec["c0"] < len(s.prompt) or rec["c0"] % BLOCK:
            raise ValueError(f"export of request {s.rid} from c0={rec['c0']} (prompt {len(s.prompt)})")
        return s

    def run_exports(self) -> list:
        """Execute the pending export orders (every rank), then release the requests. Returns [(rid, ok, bytes)].
        With exporter_async: only the orders beyond its chunk budget (the rest: begin_exports)."""
        if not self.exports:
            return []
        recs = self.exports
        if self.exporter_async is not None and self.exporter_async.spill:
            return []  # every order goes async: begin_exports' rounds
        if self.exporter_async is not None:
            ax, budget, recs, rest = self.exporter_async, self.exporter_async.max_chunks, [], []
            for rec in self.exports:  # the replicated order: every rank splits the same way
                n = ax.chunks(rec["c0"], len(self.live[rec["rid"]].prompt)) if rec["rid"] in self.live else 0
                if n <= budget:
                    budget -= n
                    rest.append(rec)
                else:
                    recs.append(rec)
            self.exports = rest
            self.async_export["sync_exports"] += len(recs)
            if not recs:
                return []
        t0 = time.perf_counter()
        done = []
        for rec in recs:
            s = self._take_ready(rec)
            n = self.exporter(s, rec) if self.exporter is not None else None
            done.append((s, n))
        if self.exporter_async is None:
            self.exports = []
        if self.sync is not None:
            self.sync()  # every core of the pool has written its record
        out = self._release_exported(done)
        self.wall["export"] += time.perf_counter() - t0
        return out

    def _release_exported(self, done) -> list:
        out = []
        for s, n in done:
            self.running[s.group].remove(s)
            self.eng.release(s.req)
            del self.live[s.rid]
            out.append((s.rid, True, n))
        c = self.counters
        c["exports"] += len(done)
        c["export_steps"] += 1
        c["finished"] += len(done)
        c["export_bytes"] += sum(n or 0 for _, n in done)
        return out

    def begin_exports(self) -> list:
        """Async: launch this step's export rounds (every rank, the same replicated split: the exporting group's cores
        launch). Spill (AsyncExport.spill): at most max_chunks units per core per step (per DP group with the pool
        profile's export_per_group), a 64-block KV chunk one and a new export's state slot one; the exports in flight
        continue first (FIFO), then new orders; an export larger than what is left continues in the next steps'
        rounds, and an order waits for the next step only when not even its state and one chunk fit. Without spill:
        every remaining order in one round (run_exports took those over the chunk budget synchronously)."""
        if not self.exports and not self.exporting:
            return []
        ax = self.exporter_async
        assert ax.max_chunks >= 2 or not ax.spill, "export rounds need a state slot and a chunk per step"
        if getattr(ax, "piece_s", 0.0):
            return self._xplan()
        t0 = time.perf_counter()
        begun = []
        if self.export_per_group and ax.spill:  # max_chunks units per DP group (each rank launches its own group's)
            units_g = [ax.max_chunks] * self.G
            for e in self.exporting:
                g = e.s.req.group
                k = min(units_g[g], e.n - e.launched)
                if k <= 0:
                    continue
                ax.more(e.b, k)
                e.launched, e.rounds, units_g[g] = e.launched + k, e.rounds + 1, units_g[g] - k
                begun.append(e)
            rest = []
            for rec in self.exports:
                s0 = self.ready.get(rec["rid"])
                if s0 is not None and units_g[s0.req.group] < 2:
                    rest.append(rec)
                    continue
                s = self._take_ready(rec)
                g = s.req.group
                e = _Export(s, rec, max(1, ax.chunks(rec["c0"], s.req.seq_len)))  # the record's [c0, c1)
                k = min(units_g[g] - 1, e.n)
                e.b = ax.begin(s, rec, k)
                e.launched, e.rounds, units_g[g] = k, 1, units_g[g] - k - 1
                begun.append(e)
                if k < e.n:
                    self.exporting.append(e)
            self.exports = rest
            used_units = self.G * ax.max_chunks - sum(units_g)
            max_g_units = max(ax.max_chunks - u for u in units_g)
        else:
            units = ax.max_chunks
            for e in self.exporting:
                k = min(units, e.n - e.launched)
                if k <= 0:
                    break
                ax.more(e.b, k)
                e.launched, e.rounds, units = e.launched + k, e.rounds + 1, units - k
                begun.append(e)
            while self.exports and (units >= 2 or not ax.spill):
                rec = self.exports.pop(0)
                s = self._take_ready(rec)
                e = _Export(s, rec, max(1, ax.chunks(rec["c0"], s.req.seq_len)))  # the record's [c0, c1)
                k = min(units - 1, e.n) if ax.spill else e.n
                e.b = ax.begin(s, rec, k if ax.spill else None)
                e.launched, e.rounds, units = k, 1, units - k - 1
                begun.append(e)
                if k < e.n:
                    self.exporting.append(e)
            used_units = max_g_units = ax.max_chunks - units
        for e in begun:
            e.final = e.launched == e.n
        ms = 1e3 * (time.perf_counter() - t0)
        self.wall["export"] += ms / 1e3
        self.async_export["samples"]["launch_ms"].append(ms)
        self._ax = dict(step=self.step_no, exports=sum(e.final for e in begun), rounds=len(begun),
                        units=used_units, launch_ms=round(ms, 3))
        if self.export_per_group and ax.spill:
            self._ax["units_max_group"] = max_g_units
        return begun

    # ---- export2's final form (AsyncExport.piece_s > 0, plan 57 Job E): no export device work at the boundary; the
    # exporting group's ranks begin, launch and read back in time-boxed pieces between the step's region launches
    def _xplan(self) -> list:
        """The boundary's replicated plan, no launch: this step's round of each export in flight (FIFO), then new
        orders, at most max_chunks units (a 64-block chunk one, a new export's state slot one). With the pool
        profile's export_per_group the budget is max_chunks units per DP group (an order whose group has fewer than 2
        units left waits for the next step, and later orders of other groups go on). Every unreleased export is in
        self.exporting until released, and in the returned list (its reads, finish and release run in this step's
        pieces and retire)."""
        ax = self.exporter_async
        t0 = time.perf_counter()
        own = getattr(ax.eng, "own", 0)
        for e in self.exporting:
            e.plan = 0
        if self.export_per_group:
            units_g = [ax.max_chunks] * self.G
            for e in self.exporting:
                if e.final:
                    continue
                g = e.s.req.group
                k = min(units_g[g], e.n - e.launched)
                if k <= 0:
                    continue
                e.plan, e.launched, e.rounds, units_g[g] = k, e.launched + k, e.rounds + 1, units_g[g] - k
                e.todo = k if e.local else 0
            rest = []
            for rec in self.exports:
                s0 = self.ready.get(rec["rid"])
                if s0 is not None and units_g[s0.req.group] < 2:
                    rest.append(rec)
                    continue
                s = self._take_ready(rec)
                g = s.req.group
                e = self._xnew(s, rec)  # the record's [c0, c1) (plan 96: its device chunks)
                k = min(units_g[g] - 1, e.n)
                e.plan, e.launched, e.rounds, units_g[g] = k, k, 1, units_g[g] - k - 1
                e.local = g == own
                e.fresh, e.todo = e.local, k if e.local else 0
                self.exporting.append(e)
            self.exports = rest
            used_units = self.G * ax.max_chunks - sum(units_g)
            max_g_units = max(ax.max_chunks - u for u in units_g)
        else:
            units = ax.max_chunks
            for e in self.exporting:
                if e.final:
                    continue
                k = min(units, e.n - e.launched)
                if k <= 0:
                    break
                e.plan, e.launched, e.rounds, units = k, e.launched + k, e.rounds + 1, units - k
                e.todo = k if e.local else 0
            while self.exports and units >= 2:
                rec = self.exports.pop(0)
                s = self._take_ready(rec)
                e = self._xnew(s, rec)  # the record's [c0, c1) (plan 96: its device chunks)
                k = min(units - 1, e.n)
                e.plan, e.launched, e.rounds, units = k, k, 1, units - k - 1
                e.local = s.req.group == own
                e.fresh, e.todo = e.local, k if e.local else 0
                self.exporting.append(e)
            used_units = max_g_units = ax.max_chunks - units
        for e in self.exporting:
            e.final = e.launched == e.n
        ms = 1e3 * (time.perf_counter() - t0)
        self.wall["export"] += ms / 1e3
        self.async_export["samples"]["launch_ms"].append(ms)
        self._ax = dict(step=self.step_no, exports=sum(e.final and e.plan > 0 for e in self.exporting),
                        rounds=sum(e.plan > 0 for e in self.exporting), units=used_units,
                        launch_ms=round(ms, 3), in_flight=len(self.exporting))
        if self.export_per_group:
            self._ax["units_max_group"] = max_g_units
        if self.host_export is not None:
            self._ax["host_exports"] = sum(e.host is not None and e.rounds == 1 and e.plan > 0 for e in self.exporting)
        self._xstart = self._xtick  # launches at ticks <= this one precede this step's regions on the device
        self._xc = dict(launches=0, max_launch_s=0.0, read_s=0.0, launch_s=0.0, skips=0, join_s=0.0)
        return list(self.exporting)

    def _xlaunch_one(self, begun) -> bool:
        """One planned launch of this step on this rank (a begin: the state slot and open keys; else a KV chunk);
        False when none is left."""
        ax = self.exporter_async
        for e in begun:
            if e.fresh or e.todo:
                t0 = time.perf_counter()
                if e.fresh and e.host is not None:  # plan 96: the begin starts the host rows' job too
                    e.b, e.fresh = ax.begin(e.s, e.rec, 0, self._xtick, host=e.host), False
                elif e.fresh:
                    e.b, e.fresh = ax.begin(e.s, e.rec, 0, self._xtick), False
                else:
                    ax.launch(e.b, 1, self._xtick)
                    e.todo -= 1
                d = time.perf_counter() - t0
                c = self._xc
                c["launches"] += 1
                c["launch_s"] += d
                c["max_launch_s"] = max(c["max_launch_s"], d)
                return True
        return False

    def _xread(self, begun, upto: float, t0: float, budget_s: float, did: bool) -> tuple[bool, bool]:
        """Reads of items launched at ticks <= upto, export by export (FIFO), until budget_s since t0 is spent (at
        least one item when nothing was done yet). Returns (did anything, budget left)."""
        ax = self.exporter_async
        for e in begun:
            if e.local and e.b is not None and ax.ready(e.b, upto):
                left = budget_s - (time.perf_counter() - t0)
                if did and left <= 0:
                    return did, False
                t1 = time.perf_counter()
                ax.piece(e.b, max(left, 0.0), upto)
                self._xc["read_s"] += time.perf_counter() - t1
                did = True
                if getattr(e.b.get("packer"), "bulk", False) and budget_s < float("inf"):
                    return did, False  # cap synchronous bulk D2H at 1 chunk/state per between() hook (<= ~1.5 ms)
                if time.perf_counter() - t0 >= budget_s:
                    return did, False
        return did, True

    # ---- plan 96: host-sourced exports. Every decision here is replicated (the plan, the holds and their release);
    # only the host job (begin .. join) is this rank's
    def _xnew(self, s, rec) -> _Export:
        """A new export of request s's [c0, c1). With host_export and a host restore whose leading c_h // 32 path
        nodes are still in the trie (c_h > c0): the own blocks of [c0, c_h) come from those nodes' host units, the
        entry `export_hold_of` names is held until the release (or a cancel), and in "served" mode the plan counts
        the device chunks [c_h, c1) only."""
        ax = self.exporter_async
        c0, c1 = rec["c0"], s.req.seq_len
        mode = self.host_export
        path = getattr(s, "host_path", None) if mode is not None else None
        if not path:
            e = _Export(s, rec, max(1, ax.chunks(c0, c1)))  # the record's [c0, c1)
            if mode is not None:
                self._xcount(e, c0, c1, 0, 0)
            e.t_plan, e.step_plan = time.perf_counter(), self.step_no
            return e
        tier = self.tries[s.req.group].host
        k = tier.alive_prefix(path)
        c_h = min(k * BLOCK, c1 // 4 * 4)  # c_h <= depth < c1 always (a restore leaves a token to compute)
        lost = max(0, len(path) * BLOCK - max(c0, k * BLOCK))  # restored tokens of the span whose nodes went
        if c_h > c0 and c0 % BLOCK == 0 and c_h % BLOCK == 0:
            hold = tier.export_hold_of(path, k)
            tier.hold_export(hold)
            e = _Export(s, rec, max(1, ax.chunks(c_h, c1)))  # the device chunks [c_h, c1)
            e.host, e.hold = dict(c_h=c_h, hbs=tier.path_hbs(path, c0 // BLOCK, c_h // BLOCK)), (tier, hold)
            self._xcount(e, c0, c1, c_h - c0, lost)
        else:
            e = _Export(s, rec, max(1, ax.chunks(c0, c1)))
            self._xcount(e, c0, c1, 0, lost)
        e.t_plan, e.step_plan = time.perf_counter(), self.step_no
        return e

    def _xcount(self, e, c0: int, c1: int, host_tokens: int, lost: int) -> None:
        """Plan 96's replicated counters, and the plan's running signature (the same on every rank of the pool)."""
        hx = self.hx
        h = e.host
        hx["plan_sig"] = hash((hx["plan_sig"], e.s.rid, c0, c1, e.n, 0 if h is None else h["c_h"],
                               () if h is None else tuple(h["hbs"])))
        hx["exports"] += 1
        hx["record_tokens"] += c1 - c0
        if host_tokens:
            hx["host_exports"] += 1
            hx["host_tokens"] += host_tokens
        if lost:  # restored tokens of the record's span whose host nodes went before the export (device path)
            hx["short"] += 1
            hx["lost_tokens"] += lost

    # plan 149: the fence (__init__: HOST_EXPORT_FENCE, 0 without plan 96), its counters (None without plan 96) and
    # the kind of the join _xdue just found due ("forced", "alone" or None: plan 96's rule), for _xjoin's counters
    hx_fence = 0
    hxf = None
    _xjk = None

    def _xjoin(self, e) -> None:
        """Wait for e's host job (this rank's; exposed: the caller's step waits). Plan 149: the join's kind (_xdue) in
        hxf's counters; a forced join ends the wait its skips avoided."""
        ax = self.exporter_async
        if e.b is None or not ax.host_busy(e.b):
            return
        t0 = time.perf_counter()
        ax.host_join(e.b)
        d = time.perf_counter() - t0
        hx = self.hx
        hx["joins"] += 1
        hx["join_s"] += d
        hx["max_join_s"] = max(hx["max_join_s"], d)
        self._xc["read_s"] += d
        f = self.hxf
        if f is not None:
            self._xc["join_s"] += d
            if self._xjk is not None:
                f[self._xjk + "_joins"] += 1
                f[self._xjk + "_join_s"] += d
            if e.t_skip:  # its skips let the step go on until this join
                f["waits_avoided_s"] += t0 - e.t_skip
                e.t_skip, e.hj = 0.0, None

    def _xfence(self) -> int:
        """Plan 149's fence in force: hx_fence with an agree; 0 without one (a single-process pool's deterministic
        rule releases a final export at the step after its last round, so its host job is due there: plan 96's)."""
        return self.hx_fence if self.agree is not None else 0

    def _xdue(self, e, all_items: bool) -> bool:
        """Plan 96: a final host-sourced export's host job is due (this drain joins it) when its record is: in a step
        without rows (all_items), or in the step after its last round (the agree deferred it once). Plan 149 (fence
        n = _xfence() > 0): only after n more deferrals; until then a running job runs on (hxf skips) and the agree
        releases the export at the first retire every rank has written its record. Fence 0: plan 96's rule."""
        self._xjk = "alone" if all_items else None
        if all_items:
            return True
        if not e.deferred:
            return False
        n = self._xfence()
        if e.deferred > n:
            if n:
                self._xjk = "forced"
            return True
        if self.hxf is not None and self.exporter_async.host_busy(e.b):
            self.hxf["skips"] += 1
            self._xc["skips"] += 1
            if not e.t_skip:  # the wait plan 96's rule would start here ends at its job's end (t_end)
                e.t_skip, e.hj = time.perf_counter(), getattr(e.b.get("packer"), "hjob", None)
        return False

    def _xfence_book(self, cand, done, cj: int, step_ms, agree_ms: float) -> None:
        """Plan 149's counters at a retire (hxf): the host-sourced exports deferred, each release's deferrals (the
        release lag in steps: samples "defer_steps"), the wait the skips avoided up to the job's end, and the carrying
        step's class (cj: a deferred host-sourced export was due at its drain under plan 96's rule) with its time from
        the launch to the retire's end; this step's trace row: can_join, fence_skips, join_ms."""
        f = self.hxf
        if f is None:
            return
        gone = {id(e) for e in done}
        f["deferrals"] += sum(1 for e in cand if e.host is not None and id(e) not in gone)
        t = time.perf_counter()
        lag = self.async_export["samples"]["defer_steps"]
        for e in done:
            lag.append(e.deferred)
            if e.host is not None:
                f["fenced"] += e.deferred > 1
                f["max_deferred"] = max(f["max_deferred"], e.deferred)
            if e.t_skip:  # skipped and never joined: its job ended by itself (t_end; the fake's: now)
                f["waits_avoided"] += 1
                f["waits_avoided_s"] += max(0.0, (getattr(e.hj, "t_end", 0.0) or t) - e.t_skip)
                e.t_skip, e.hj = 0.0, None
        if step_ms is not None:
            k = "cj" if cj else "other"
            f[k + "_steps"] += 1
            f[k + "_ms"] += step_ms + agree_ms
        self._ax.update(can_join=cj, fence_skips=self._xc["skips"], join_ms=round(1e3 * self._xc["join_s"], 3))

    def _fence_stats(self) -> dict | None:
        """Plan 149's counters (hxf) with the two step classes' mean ms (launch -> retire end) and their gap, and
        the rows per carrying step (prefill_tokens / carrying_steps: the rows kill line)."""
        f = self.hxf
        if f is None:
            return None
        out = {k: round(v, 4) if isinstance(v, float) else v for k, v in f.items()}
        c = self.counters
        rows, steps = c.get("prefill_tokens", 0), c.get("prefill_carrying_steps", 0)
        out.update(prefill_tokens=rows, carrying_steps=steps, rows_per_step=round(rows / steps, 3) if steps else None)
        cj = f["cj_ms"] / f["cj_steps"] if f["cj_steps"] else None
        ot = f["other_ms"] / f["other_steps"] if f["other_steps"] else None
        out.update(cj_mean_ms=None if cj is None else round(cj, 3), other_mean_ms=None if ot is None else round(ot, 3),
                   gap_ms=None if cj is None or ot is None else round(cj - ot, 3))
        return out

    def _xreleased(self, done) -> None:
        """The released exports: plan 96's holds end (every rank, the same step); hold time samples (plan -> release)
        of every export."""
        if not done:
            return
        t = time.perf_counter()
        sm = self.async_export["samples"]
        hm, hs = sm.get("hold_ms"), sm.get("hold_steps")
        for e in done:
            if e.hold is not None:
                tier, he = e.hold
                tier.release_export(he)
                e.hold = None
            if hm is not None and hs is not None:
                hm.append(1e3 * (t - e.t_plan))
                hs.append(self.step_no - e.step_plan)

    def _xcancel(self, drop) -> None:
        """Cancelled exports (apply): stop and wait for this rank's host jobs (nothing reads their host units or
        writes their extents afterwards), then end their holds (every rank)."""
        ax = self.exporter_async
        for e in drop:
            if e.local and e.b is not None and e.host is not None:
                ax.cancel(e.b)
            if e.hold is not None:
                tier, he = e.hold
                tier.release_export(he)
                e.hold = None
                self.hx["cancelled"] += 1

    def _xbusy(self, e) -> bool:
        """e's packer has launched items not read yet."""
        return bool(e.b["packer"].pending())

    def _xpending(self, begun) -> bool:
        return any(e.local and (e.fresh or e.todo or (e.b is not None and "packer" in e.b and self._xbusy(e)))
                   for e in begun)

    def _xpiece(self, begun, budget_s: float) -> bool:
        """One between piece: at most one planned launch first, then reads for the rest of budget_s: the items
        carried from earlier steps (they must be read in this step), then this step's whose launch a waited region
        follows (lag + 1 between calls later: the region waited at each call is lag regions back). True while this
        rank has export work left in the step (ready or not).

        The reads run on the launch thread, so a piece never combines a launch tick (~0.2 ms) with a D2H read: early
        ticks L3..L23 stay purely async launches so `prefill_wait_lag` never drains and NeuronCores are never starved,
        and subsequent read ticks each perform at most one bulk D2H item (<= ~1.5 ms < layer device time)."""
        self._xtick += 1
        t0 = time.perf_counter()
        did = self._xlaunch_one(begun)
        if not did:
            did, left = self._xread(begun, self._xstart, t0, budget_s, did)
            if left:
                lag = getattr(self.eng, "prefill_wait_lag", 0) or 0
                self._xread(begun, max(self._xstart, self._xtick - lag - 1), t0, budget_s, did)
        self._xfinish(begun)
        return self._xpending(begun)

    def _xdrain(self, begun, all_items: bool = False) -> None:
        """After the step's regions (exposed): this step's planned launches not done yet and the reads carried
        from earlier steps (both due in this step); all_items (a step without rows): every read too."""
        while self._xlaunch_one(begun):
            pass
        ax = self.exporter_async
        upto = float("inf") if all_items else self._xstart
        for e in begun:
            if e.local and e.b is not None:
                t1 = time.perf_counter()
                while ax.ready(e.b, upto):
                    ax.piece(e.b, float("inf"), upto)
                self._xc["read_s"] += time.perf_counter() - t1
                if e.host is not None and e.final and self._xdue(e, all_items):  # plan 96: its host rows are due
                    self._xjoin(e)  # when its record is: the step after its last round (or a step without rows)
        self._xfinish(begun)

    def _xfinish(self, begun) -> None:
        """Write the header of each final export of this rank's group whose items are all read (AsyncExport.finish:
        the bytes, the counters)."""
        ax = self.exporter_async
        for e in begun:
            if (e.final and e.local and not e.done and not e.fresh and not e.todo and e.b is not None
                    and not self._xbusy(e) and not (e.host is not None and ax.host_busy(e.b))):
                e.nbytes = ax.finish(e.s, e.rec, e.b)
                e.b, e.done = None, True

    def _xretire(self, begun, step_ms, alone: bool = False) -> list:
        """After the step: the final exports whose every rank read back and wrote its record (one all_reduce of
        flags over the pool's ranks: `agree`, which replaces the barrier) are released; the others are released at the
        next step's retire (their reads are due in that step). Without `agree` (a single-process pool: its ranks step
        one after another) the rule is deterministic instead: a final export is released at the step after its last
        round, or at once after a step without rows (alone: everything was read)."""
        if self._xfence():  # plan 149: a host job done since the drain writes its record now (no wait): released here
            self._xfinish(begun)
        t0 = time.perf_counter()
        cand = [e for e in begun if e.final]
        cj = 0 if self.hxf is None else sum(1 for e in cand if e.host is not None and e.deferred)  # plan 149's class
        mine = [1 if (e.done or not e.local) else 0 for e in cand]
        flags = mine
        if cand:
            if self.agree is not None:
                flags = self.agree(mine)
            else:
                flags = [1 if (alone or e.deferred) else 0 for e in cand]
                if self.sync is not None:
                    self.sync()
        ms = 1e3 * (time.perf_counter() - t0)
        bad = [e.s.rid for e, f, m in zip(cand, flags, mine) if f and not m]
        if bad:  # the agreement (or the deadline) says released, this rank has not written the record: never ack it
            raise RuntimeError(f"export2: requests {bad} released before this rank wrote their records")
        done = [e for e, f in zip(cand, flags) if f]
        for e in cand:
            if not any(e is d for d in done):
                e.deferred += 1
        self._xfence_book(cand, done, cj, step_ms, ms)  # plan 149's counters (with plan 96 on)
        self._xreleased(done)  # plan 96's holds end; every export's hold time
        out = self._release_exported([(e.s, e.nbytes) for e in done])
        gone = {id(e) for e in done}
        self.exporting = [e for e in self.exporting if id(e) not in gone]
        self.wall["export"] += time.perf_counter() - t0
        ax = self.async_export
        ax["exports"] += len(done)
        ax["rounds"] += sum(e.plan > 0 for e in begun)
        ax["spilled"] += sum(e.rounds > 1 for e in done)
        ax["max_rounds"] = max([ax["max_rounds"]] + [e.rounds for e in done])
        ax["deferred"] = ax.get("deferred", 0) + sum(e.deferred > 0 for e in done)
        ax["samples"]["barrier_ms"].append(ms)
        if step_ms is not None:
            ax["samples"]["step_ms"].append(step_ms)
        c = self._xc
        carried = sum(self._xbusy(e) for e in self.exporting if e.local and e.b is not None and "packer" in e.b)
        self._ax.update(barrier_ms=round(ms, 3), step_ms=None if step_ms is None else round(step_ms, 3),
                        bytes=sum(e.nbytes or 0 for e in done), released=len(done), deferred=len(cand) - len(done),
                        finish_ms=round(1e3 * (c["launch_s"] + c["read_s"]), 3),
                        launches=c["launches"], max_launch_ms=round(1e3 * c["max_launch_s"], 3),
                        launch_ms_in_step=round(1e3 * c["launch_s"], 3), read_ms=round(1e3 * c["read_s"], 3),
                        carried_items=carried)
        ax["samples"]["finish_ms"].append(1e3 * (c["launch_s"] + c["read_s"]))
        ax["samples"]["max_launch_ms"].append(1e3 * c["max_launch_s"])
        ax["trace"].append(self._ax)
        return out

    def finish_exports(self, begun) -> None:
        """Async: read the gathers back and pack the records (alone: a step without prefill rows)."""
        t0 = time.perf_counter()
        for i in range(len(begun)):
            self.finish_export_piece(begun, i)
        self._finished_exports(begun, time.perf_counter() - t0)

    def finish_export_piece(self, begun, i: int) -> None:
        """Async: read round i's gathers back; its export's final round also packs the record (one piece of the
        step's between)."""
        e = begun[i]
        if e.final:
            e.nbytes = self.exporter_async.finish(e.s, e.rec, e.b)
            e.b = None
        else:
            self.exporter_async.read(e.b)

    def export_piece(self, begun, nxt: list, budget_s: float) -> None:
        """export2 (AsyncExport.piece_s): one time-boxed piece of this step's export readback, from round nxt[0] on:
        each round's launched tensors read back into its record's arena extent (AsyncExport.piece) until budget_s is
        spent; a round whose launched items are all read moves nxt[0] on, its export's final round packed first
        (AsyncExport.finish: what is left and the header)."""
        ax = self.exporter_async
        t0 = time.perf_counter()
        first = True
        while nxt[0] < len(begun):
            left = budget_s - (time.perf_counter() - t0)
            if left <= 0 and not first:  # every call reads at least one tensor (or moves past an empty round)
                return
            first = False
            e = begun[nxt[0]]
            if ax.piece(e.b, left):
                return
            if e.final:
                e.nbytes = ax.finish(e.s, e.rec, e.b)
                e.b = None
            nxt[0] += 1

    def _finished_exports(self, begun, seconds: float) -> None:
        ms = 1e3 * seconds
        self._ax.update(finish_ms=round(ms, 3), bytes=sum(e.nbytes or 0 for e in begun if e.final))
        self.async_export["samples"]["finish_ms"].append(ms)

    def retire_exports(self, begun, step_ms) -> list:
        """Async: after the step's readback, barrier, then release the requests whose final round this was (the
        others keep their blocks and slot for their next round)."""
        t0 = time.perf_counter()
        done = [e for e in begun if e.final]
        if self.sync is not None and done:
            self.sync()  # every core of the pool has written its record
        ms = 1e3 * (time.perf_counter() - t0)
        out = self._release_exported([(e.s, e.nbytes) for e in done])
        self.exporting = [e for e in self.exporting if not e.final]
        self.wall["export"] += time.perf_counter() - t0
        ax = self.async_export
        ax["exports"] += len(done)
        ax["rounds"] += len(begun)
        ax["spilled"] += sum(e.rounds > 1 for e in done)
        ax["max_rounds"] = max([ax["max_rounds"]] + [e.rounds for e in done])
        ax["samples"]["barrier_ms"].append(ms)
        if step_ms is not None:
            ax["samples"]["step_ms"].append(step_ms)
        self._ax.update(barrier_ms=round(ms, 3), step_ms=None if step_ms is None else round(step_ms, 3))
        ax["trace"].append(self._ax)
        return out

    # ------------------------------------------------------------------------------------------ composition
    def compose_windows(self):
        """(windows per group, follow {rid: token}, sampling {rid: tuple}, segments [(seq, group, n)])."""
        W, Tw = self.W, self.window
        windows = [[None] * W for _ in range(self.G)]
        follow, sampling, segs = {}, {}, []
        for g in range(self.G):
            w = 0
            for s in self.running[g]:
                if w >= W:
                    break
                if not s.in_prefill or s.rid in self.restoring:  # restoring: its fill lands during this step
                    continue
                d = s.done_prompt
                end = s.cuts[0] if s.cuts else len(s.prompt)
                n = min(end - d, (W - w) * Tw)
                assert n > 0, (s.rid, d, end)
                for a in range(d, d + n, Tw):
                    windows[g][w] = (s.req, s.prompt[a:min(a + Tw, d + n)])
                    w += 1
                if d + n < len(s.prompt):
                    follow[s.rid] = s.prompt[d + n]
                else:
                    sampling[s.rid] = self.sampling(s, 0)
                segs.append((s, g, n))
        return windows, follow, sampling, segs

    def predict_windows(self, segs, g: int) -> list:
        """Group g's next window step as compose_windows would build it if nothing but this step's progress changed
        (no admission, finish or restore in between): [(window, tokens, n-gram ctx)], the PLE prefetch's input. Each
        running request in prefill advances by its rows of this step (segs); one whose prompt ends here leaves. A
        wrong guess costs only its embed (the rows are reused only on an exact tokens + context match)."""
        W, Tw = self.W, self.window
        k, eos = self.eng.cfg.ngram_size - 1, self.eng.cfg.eos_token_id
        adv = {id(s): n for s, gg, n in segs if gg == g}
        nxt_step = self.step_no + 1
        out, w = [], 0
        for s in self.running[g]:
            if w >= W:
                break
            if not s.in_prefill or self.restoring.get(s.rid, 0) > nxt_step:
                continue
            d = s.done_prompt + adv.get(id(s), 0)
            if d >= len(s.prompt):
                continue
            cuts = [c for c in s.cuts if c > d]
            end = cuts[0] if cuts else len(s.prompt)
            n = min(end - d, (W - w) * Tw)
            for a in range(d, d + n, Tw):
                ctx = ([eos] * k + list(s.prompt[max(0, a - k):a]))[-k:]
                out.append((w, s.prompt[a:min(a + Tw, d + n)], ctx))
                w += 1
        if w < W and self.waiting:
            defer = self.stager is not None
            for s in self.waiting:
                if w >= W:
                    break
                if s.target != g:
                    continue
                m = s.memo.get(g)
                d_dev = m[1].depth if (m is not None and m[1] is not None) else 0
                d_host = m[3].depth if (m is not None and m[3] is not None) else 0
                use_host = d_host > 0 and self.host_gain_ok(d_host, d_dev)
                if defer and use_host:  # host restore admitted on nxt_step computes on nxt_step + 1 or later
                    continue
                d = d_host if use_host else d_dev
                if d >= len(s.prompt):
                    continue
                S = snapshot_depth(len(s.prompt))
                end = S if (S > d and S - d >= self.min_snapshot_gain) else len(s.prompt)
                n = min(end - d, (W - w) * Tw)
                for a in range(d, d + n, Tw):
                    ctx = ([eos] * k + list(s.prompt[max(0, a - k):a]))[-k:]
                    out.append((w, s.prompt[a:min(a + Tw, d + n)], ctx))
                    w += 1
        return out

    # ------------------------------------------------------------------------------------------ one step
    def step(self, records) -> StepInfo | None:
        """One boundary and one window step, in order: records, exports, admission and composition (`_sx_begin`),
        the step (`_sx_launch`: Engine.prefill_windows, its async exports and restores in the between pieces), the
        export drain, the restore drain, the export retire, the after-chunk bookkeeping (`_sx_book`) and the step's
        trace (`_sx_finish`)."""
        st = self._sx_begin(records)
        if st is None:
            return None
        self._sx_launch(st)
        self._sx_drain(st)
        self._sx_restores(st)
        self._sx_retire(st)
        self._sx_restore_agree(st)  # plan 173 (off: nothing pending)
        self._sx_book(st)
        return self._sx_finish(st)

    def _sx_begin(self, records):
        """The boundary up to the composition: apply the records, the exports (sync and async plans), admission, the
        restores' plan, the proactive spill, the leader's events, the windows. A step without
        rows ends here (its exports drained alone, its restores issued): None. Else the step's context."""
        eng, emit = self.eng, self.emit
        st = _Sx()
        st.t_start = time.perf_counter()
        st.cpu0 = time.process_time()
        st.aw0 = dict(self.admit_wall)
        st.host0 = self._host_counts()
        st.dq0 = self._defer_counts()
        st.ri0, st.rs0 = self.restore_issue_s, self._stager_snap()
        st.rf0 = self.restore_counters.get("forced_slices", 0)
        st.rt0 = list(self.restore_tail)
        st.ru0 = resource.getrusage(resource.RUSAGE_SELF)
        st.ex0 = self._export_counts()
        self.step_no += 1
        st.step_no = self.step_no
        if self.census_clock is not None:
            self.census_clock.mark(self.step_no)
        fl = st.fl = getattr(eng, "flight", None)  # the rank's flight record (service/flight.py), None without one
        if fl is not None:
            fl.step(self.step_no, "apply")
        cancelled = st.cancelled = self.apply(records)
        t_x0 = time.perf_counter()
        if fl is not None:
            fl.stage("exports")
        exported = self.run_exports()
        begun = st.begun = self.begin_exports() if self.exporter_async is not None else []
        st.export_s = time.perf_counter() - t_x0
        st.n_exports = len(exported) + len(begun)
        if self.stager is not None:
            self.stager.new_step()
        if self.spill_carry_blocks is not None:  # plan 172: the carried chunks' age clock (before this step's spills)
            eng.host_spill_carry_step()
        if fl is not None:
            fl.stage("admit")
        if self.stager is not None:  # restores ready from this step on compute now
            self.restoring = {rid: r for rid, r in self.restoring.items() if r > self.step_no and rid in self.live}
        held0 = {g: len(tr.host.restoring) for g, tr in enumerate(self.tries)
                 if tr.host is not None and self.stager is not None}
        spills0 = ([tr.host.counters["host_spills"] if tr.host is not None else 0 for tr in self.tries]
                   if self.proactive_spill_free else None)
        admitted = st.admitted = self.admit()
        if self.stager is not None:  # replicated: every rank defers the same requests
            self._plan_restores([rid for rid, _, _ in admitted if self.live[rid].adm["host"]], held0)
        if spills0 is not None:
            self._proactive_spill([
                tr.host is not None and tr.host.counters["host_spills"] > spills0[g]
                for g, tr in enumerate(self.tries)
            ])
        if emit is not None:
            t = self.clock()
            if cancelled:
                emit("cancelled", cancelled, t)
            if exported:
                emit("exported", exported, t)
            if admitted:  # (rid, group, cached, admission detail: Seq.adm) -> the router -> requests.jsonl `place`
                emit("admit", [(rid, g, d, self.live[rid].adm) for rid, g, d in admitted], t)
        st.exported = exported
        st.windows, st.follow, st.sampling, st.segs = self.compose_windows()
        st.xmode = xmode = bool(begun) and bool(getattr(self.exporter_async, "piece_s", 0.0))  # export2's final form
        if not st.segs:
            if begun:  # no step to overlap: read back and pack now (all of it exposed; not a step's sample)
                if xmode:
                    t_d = time.perf_counter()
                    self._xdrain(begun, all_items=True)
                    ms = round(1e3 * (time.perf_counter() - t_d), 3)
                    self._ax.update(pieces=0, max_piece_ms=0.0, exposed_ms=ms, finish_ms=ms, alone=True)
                    done = self._xretire(begun, None, alone=True)
                else:
                    self.finish_exports(begun)
                    self._ax.update(pieces=0, max_piece_ms=0.0, exposed_ms=self._ax.get("finish_ms"), alone=True)
                    done = self.retire_exports(begun, None)
                if emit is not None and done:  # none: rounds of exports that continue in the next steps
                    emit("exported", done, self.clock())
            if self.spill_carry_blocks is not None:  # plan 172: no launch loop: the step's budget (never waiting),
                if self.idle():  # the whole queue when the pool is idle (nothing waits, nothing to hide it behind)
                    eng.host_spill_drain()
                else:
                    eng.host_spill_carry(self._carry_chunks)
            self._restores_issued()
            return None
        return st

    def _sx_launch(self, st) -> None:
        """The step: Engine.prefill_windows, with the async exports' and restores' pieces between its region
        launches."""
        eng = self.eng
        c = self.counters
        c["steps"] += 1
        fl, begun, segs, windows, follow, sampling = st.fl, st.begun, st.segs, st.windows, st.follow, st.sampling
        xmode = st.xmode
        if fl is not None:
            fl.stage("prefill", f"segs {len(segs)} reqs {len({id(x[0]) for x in segs})}")
        info = st.info = StepInfo()
        info.t_exec = time.perf_counter()
        st.launches0 = eng.launches if self.trace else 0
        eng.forwards = []
        for s, g, n in segs:
            eng.alloc(g).assert_writable(s.req, s.req.seq_len, s.req.seq_len + n)
        pump = self.spill_defer is not None and eng.host_spill_queued() > 0
        if pump:  # plan 126: the queued gathers of blocks this step writes launch before it
            self._spill_fence_segs(segs)
            pump = eng.host_spill_queued() > 0
        kw = dict(follow=follow, sampling=sampling) if self.mtp or sampling else {}
        between_s = st.between_s = [0.0]
        between = None
        rs = st.rs = self.stager if self.stager is not None and self.stager.pending else None
        xp = st.xp = dict(pieces=0, max_s=0.0, exposed_s=0.0, after=False, post=False)  # export2 pieces of this step
        if begun or rs is not None:  # the gathers launched at the boundary are read back and packed while this step
            nxt = [0]  # runs, between the step's region launches (Engine.HostPieces: True while work remains): one
            # export per piece, or (export2: AsyncExport.piece_s) time-boxed pieces at tensor granularity; then the
            # step's async host restores, one slice per piece (RestoreStager pacing)
            piece_s = getattr(self.exporter_async, "piece_s", 0.0) if begun else 0.0
            xmore = [xmode]  # export2's final form: this rank's export pieces (launches and reads) of the step
            # plan 87: the stager (host-plane worker) costs a piece only its scatter launches and never waits for the
            # worker, so it runs at the head of every piece and takes no turn from the exports

            last_n = [None]  # Engine.launches at the previous call

            def rs_more() -> bool:  # restores keep the pieces coming while the step runs, not after its launches
                return rs is not None and rs.pending and not (xp["after"] or xp["post"])

            def between():
                if rs is not None:
                    # j314: Engine.prefill_windows calls between() in a loop after its launches while it returns
                    # True; no launch since the previous call = that loop. The stager then stops asking for pieces
                    # (rs_more): polling it there took the GIL from its worker (~200 ms per slice instead of ~15)
                    # and held the step open for seconds; _restores_issued drains instead, blocking on the worker
                    n = getattr(eng, "launches", None)
                    xp["post"] = n is not None and n == last_n[0]
                    last_n[0] = n
                    rs.tick()
                    if rs.pending:
                        rs.piece()
                t_b = time.perf_counter()
                if xmore[0]:
                    xmore[0] = self._xpiece(begun, piece_s)
                    d = time.perf_counter() - t_b
                    between_s[0] += d
                    xp["pieces"] += 1
                    xp["max_s"] = max(xp["max_s"], d)
                    if xp["after"]:
                        xp["exposed_s"] += d
                    return True
                if xmode:
                    return xmore[0] or rs_more()
                if nxt[0] < len(begun):
                    if piece_s:
                        self.export_piece(begun, nxt, piece_s)
                    else:
                        self.finish_export_piece(begun, nxt[0])
                        nxt[0] += 1
                    d = time.perf_counter() - t_b
                    between_s[0] += d
                    xp["pieces"] += 1
                    xp["max_s"] = max(xp["max_s"], d)
                    if xp["after"]:  # after the step's last launch and its readback: nothing hides it
                        xp["exposed_s"] += d
                    if nxt[0] == len(begun):
                        self._finished_exports(begun, between_s[0])
                        nxt[0] += 1  # recorded once
                return nxt[0] < len(begun) or rs_more()
            kw["between"] = between
        st.between = between
        if pump:  # plan 172: the carry's paced pump after the rank's pieces (st.between stays theirs: _sx_drain)
            between = kw["between"] = self._carry_pump(between, self._carry_calls_of(segs))
        st.carry = getattr(between, "carry", None)
        st.expo = getattr(between, "expo", None)
        prof = st.prof = self.prof if self.prof is not None and self.prof["state"] in ("pending", "on") else None
        if prof is not None and prof["state"] == "pending":
            self._profile_start(prof)
        prof_on = st.prof_on = prof is not None and prof["state"] == "on"
        regions = st.regions = self.region_every > 0 and (c["prefill_carrying_steps"] + 1) % self.region_every == 0
        if regions:
            eng.region_trace = []
        if getattr(eng, "ple_prefetch_on", False):  # the engine embeds them while this step runs (PLE prefetch)
            eng.ple_next = self.predict_windows(segs, eng.own)
        st.t_pw, st.ns_pw = time.perf_counter(), time.monotonic_ns()
        try:
            eng.prefill_windows(windows, **kw)
        except BaseException:
            if prof_on:  # never leave the profiler running behind a failed step
                self._profile_stop(prof, error="the profiled step raised")
            raise
        finally:
            st.rtr = eng.region_trace if regions else None
            if regions:
                eng.region_trace = None
        st.fwd_recs = eng.forwards
        st.bs = getattr(eng, "build_split", None) or {}  # Engine.prefill_windows' input-build split (stubs: none)
        st.mtp_front = getattr(eng, "mtp_front_last", None)

    def _sx_drain(self, st) -> None:
        """After the step's launches: export2's drain (the launches and reads due in this step), or the rest of the
        older export pieces."""
        between, xmode, begun, between_s, xp = st.between, st.xmode, st.begun, st.between_s, st.xp
        if between is not None and xmode:  # export2's final form: what is due in this step (exposed), then restores
            t_d = time.perf_counter()
            self._xdrain(begun)
            d = time.perf_counter() - t_d
            between_s[0] += d
            xp["exposed_s"] += d
            # the restores left go in _restores_issued's drain (unpaced)
        elif between is not None:  # an engine that called it once (or not at all): the rest now, before the release
            xp["after"] = True
            while between():
                pass

    def _sx_restores(self, st) -> None:
        """The restore drain (RestoreStager: what is due at the next step) and the held host entries' release (plan
        173: the bounded drain; the release after the agree)."""
        self._restores_issued(st.segs)
        st.t_pw1 = time.perf_counter()
        self.counters["prefill_steps"] += 1

    def _sx_retire(self, st) -> None:
        """The exports' retire (export2: one agree of flags over the pool's ranks; then the releases)."""
        begun, xp, emit = st.begun, st.xp, self.emit
        if not begun:
            return
        self._ax.update(pieces=xp["pieces"], max_piece_ms=round(1e3 * xp["max_s"], 3),
                        exposed_ms=round(1e3 * xp["exposed_s"], 3))
        ax = self.async_export
        ax["pieces"] += xp["pieces"]
        ax["max_piece_ms"] = max(ax["max_piece_ms"], 1e3 * xp["max_s"])
        ax["exposed_s"] += xp["exposed_s"]
        ax["samples"]["exposed_ms"].append(1e3 * xp["exposed_s"])
        ax["samples"]["pieces"].append(xp["pieces"])
        step_ms_x = 1e3 * (time.perf_counter() - st.info.t_exec)
        done = self._xretire(begun, step_ms_x) if st.xmode else self.retire_exports(begun, step_ms_x)
        st.exported = st.exported + done
        if emit is not None and done:
            emit("exported", done, self.clock())

    def _sx_book(self, st) -> None:
        """The after-chunk bookkeeping: each segment's progress, its cut points and snapshots (their device copies
        launch here, behind the step), and the requests whose prompt is done become ready."""
        if self.spill_carry_blocks is not None:  # plan 172: the valve above twice the queue cap
            if self.eng.host_spill_queued_blocks() > 2 * self.spill_carry_max:
                self.eng.host_spill_valve(self.spill_carry_max)
        st.t = self.clock()
        st.cw0 = dict(self.chunk_wall)
        t_ac = time.perf_counter()
        st.ready_seqs = []
        for s, g, n in st.segs:
            s.done_prompt += n
            self._after_chunk(s)
            if not s.in_prefill:
                r = s.req
                assert r.seq_len == len(s.prompt), (s.rid, r.seq_len, len(s.prompt))
                self.ready[s.rid] = s
                st.ready_seqs.append((s, g))
        st.ac_s = time.perf_counter() - t_ac
        if self.spill_carry_blocks is not None:  # plan 172: what carries into the next steps (after-chunk spills in)
            st.cq1 = self.eng.host_spill_queued_blocks()

    def _sx_finish(self, st) -> StepInfo:
        """The leader's `prefilled` event (y1 / d1: the step's read-back), the step trace row, the region timeline,
        the profile's stop, the rank rows (and every RANK_GATHER_EVERY carrying steps their all_gather)."""
        eng, emit, c = self.eng, self.emit, self.counters
        segs, windows, info = st.segs, st.windows, st.info
        ready = []
        for s, g in st.ready_seqs:
            r = s.req
            ready.append((s.rid, g, len(s.prompt), int(r.next_tok), [int(x) for x in (r.drafts or [])], s.depth))
        if ready and emit is not None:
            emit("prefilled", ready, st.t)
        info.t_end = time.perf_counter()
        c["ready"] += len(ready)
        c["prefill_carrying_steps"] += 1
        rows = sum(n for _, _, n in segs)
        used = sum(it is not None for wins in windows for it in wins)
        c["prefill_tokens"] += rows
        c["window_rows"] += rows
        c["windows"] += self.G * self.W
        c["windows_used"] += used
        self.wall["prefill_carrying"] += info.t_end - info.t_exec
        self.wall["sched"] += info.t_exec - st.t_start - st.export_s
        ends = [s.done_prompt for s, _, _ in segs]  # advanced above: each segment's end
        bucket = getattr(eng, "_ctx_bucket", None)
        host0 = st.host0
        host1 = self._host_counts()
        chips = [[0, 0, 0] for _ in range(self.G)]
        for s, g, n in segs:
            ch = chips[g]
            ch[0] += 1
            ch[1] += n
            ch[2] = max(ch[2], s.done_prompt)
        fw = {f.get("phase"): f for f in st.fwd_recs or []}
        tgt, mtp = fw.get("prefill") or {}, fw.get("mtp_prefill") or {}
        bs = st.bs
        ru0, ru1 = st.ru0, resource.getrusage(resource.RUSAGE_SELF)
        flt, mflt = ru1.ru_minflt - ru0.ru_minflt, ru1.ru_majflt - ru0.ru_majflt
        ex0, ex1 = st.ex0, self._export_counts()
        ex_mb, ex_ms = (ex1[0] - ex0[0]) / 1e6, 1e3 * (ex1[1] - ex0[1])
        cw, cw0 = self.chunk_wall, st.cw0
        aw0, aw1 = st.aw0, self.admit_wall
        n_gc, gc_s, gc_max = self.gc.take()
        cpu_s = time.process_time() - st.cpu0
        ri1 = self.restore_issue_s
        t_pw, t_pw1, t_start, export_s = st.t_pw, st.t_pw1, st.t_start, st.export_s
        between_s, prof, prof_on = st.between_s, st.prof, st.prof_on
        step_ms, pw_ms = _ms(info.t_end - info.t_exec), _ms(t_pw1 - t_pw)  # one rounding: pw_ms <= step_ms
        self.step_trace.append(dict(
            step=st.step_no, t=round(st.t, 3), rows=rows, segs=len(segs), reqs=len({s.rid for s, _, _ in segs}),
            windows=used, ctx_max=max(ends), ctx_min=min(ends), bucket=bucket(max(ends)) if bucket else None,
            step_ms=step_ms,
            sched_ms=round(1e3 * (info.t_exec - t_start - export_s), 2), export_ms=round(1e3 * export_s, 2),
            exports=st.n_exports, admitted=len(st.admitted), ready=len(ready), spill_blocks=host1[0] - host0[0],
            spill_tokens=host1[1] - host0[1], restores=host1[2] - host0[2], restore_tokens=host1[3] - host0[3],
            C=tgt.get("C"), chips=chips, fwd_key=_fwd_key(eng, tgt.get("C")), pw_ms=pw_ms,
            build_ms=_ms(tgt["t0"] - t_pw) if "t0" in tgt else None, build_ple_ms=_r(bs.get("ple_ms")),
            build_ple_wait_ms=_r(bs.get("ple_wait_ms")), build_h2d_ms=_r(bs.get("h2d_ms")),
            ple_ids_ms=_r(bs.get("ple_ids_ms")), ple_gather_ms=_r(bs.get("ple_gather_ms")),
            ple_decode_ms=_r(bs.get("ple_decode_ms")), ple_pf_wait_ms=_r(bs.get("ple_pf_wait_ms")),
            ple_pf_hits=bs.get("ple_pf_hits"), ple_pf_misses=bs.get("ple_pf_misses"),
            minflt=flt, majflt=mflt, export_mb=round(ex_mb, 3),
            export_host_ms=round(ex_ms, 3),
            tgt_launch_ms=_r(tgt.get("launch_ms")), tgt_wait_ms=_r(tgt.get("wait_ms")),
            mtp_launch_ms=_r(mtp.get("launch_ms")), mtp_wait_ms=_r(mtp.get("wait_ms")), between_ms=_ms(between_s[0]),
            ac_ms=_ms(st.ac_s), ac_find_ms=_ms(cw["find"] - cw0["find"]), ac_evict_ms=_ms(cw["evict"] - cw0["evict"]),
            ac_snapshot_ms=_ms(cw["snapshot"] - cw0["snapshot"]), ac_insert_ms=_ms(cw["insert"] - cw0["insert"]),
            cpu_ms=_ms(cpu_s), gc_n=n_gc, gc_ms=_ms(gc_s), gc_max_ms=_ms(gc_max),
            profile=prof["state"] if prof is not None else None,
            restore_ms=_ms(aw1["host_restore"] - aw0["host_restore"]),
            admit_evict_ms=_ms(aw1["evict"] - aw0["evict"]),
            mtp_front=st.mtp_front, restore_issue_ms=_ms(ri1 - st.ri0), **self._ra_trace(st), **self._defer_delta(st),
            **self._stager_delta(st.rs0), **self._tail_delta(st.rs0, st.rt0), **self._boundary_delta()))
        if self.place_census is not None:  # plan 102: the work bound to each group beside the rows it ran (the row)
            self.place_census.step(self, self.step_trace[-1])
        rtr = st.rtr
        if rtr is not None:
            self.region_trace = dict(step=st.step_no, pw_ms=pw_ms, C=tgt.get("C"),
                                     fwd_key=_fwd_key(eng, tgt.get("C")), events=[
                (e[0], e[1], e[2], e[3], _ms(e[4] - t_pw), _ms(e[5] - t_pw)) if e[0] == "R"
                else (e[0], e[1], _ms(e[2] - t_pw), _ms(e[3] - t_pw)) for e in rtr])
        if prof_on and prof["state"] == "on":
            self._prof_marks.append(("step", st.ns_pw, time.monotonic_ns(), st.step_no))
            prof["done"] += 1
            if prof["done"] >= prof["steps"]:
                self._profile_stop(prof)
        self.rank_rows.append([st.step_no, pw_ms, step_ms, _ms(cpu_s), n_gc, _ms(gc_s), _ms(gc_max),
                               self.gc.full[0], _ms(tgt["t0"] - t_pw) if "t0" in tgt else 0.0,
                               _ms(t_pw - t_start), _ms(between_s[0]),
                               _ms(aw1["host_restore"] - aw0["host_restore"]),
                               _ms(aw1["evict"] - aw0["evict"]), _ms(export_s),
                               _r(bs.get("ple_ms")) or 0.0, _r(bs.get("h2d_ms")) or 0.0, _ms(st.ac_s),
                               _r(bs.get("ple_wait_ms")) or 0.0, _r(bs.get("ple_ids_ms")) or 0.0,
                               _r(bs.get("ple_gather_ms")) or 0.0, _r(bs.get("ple_decode_ms")) or 0.0, flt or 0,
                               mflt or 0,
                               round(ex_mb, 3), round(ex_ms, 3)])
        if self.carry_rows is not None:  # plan 172: the step's launches of queued chunks (CARRY_RANK_FIELDS; the
            # gather puts them at the end of the step's row and splits them off again before the spreads)
            self.carry_rows.append([float(self.step_trace[-1].get(k) or 0.0) for k in CARRY_RANK_FIELDS])
        if self.restore_diag:  # plan 111: RESTORE_RANK_FIELDS
            rf1 = self.restore_counters.get("forced_slices", 0)
            self.rank_rows[-1] += [_ms(ri1 - st.ri0), float(rf1 - st.rf0)]
            if self.restore_agree is not None:  # plan 173: RESTORE_AGREE_RANK_FIELDS (the rule's switch counters)
                self.rank_rows[-1] += self._ra_row(st)
        if c["prefill_carrying_steps"] % RANK_GATHER_EVERY == 0:
            self._gather_ranks()
        info.n_dec = [0] * self.G
        info.n_pre = [sum(n for s, gg, n in segs if gg == g) for g in range(self.G)]
        info.emitted = 0
        info.admitted = len(st.admitted)
        info.cancelled = len(st.cancelled)
        info.finished = len(st.exported)
        if self.trace:
            info.launches = eng.launches - st.launches0
            info.forwards = st.fwd_recs
        else:
            info.launches, info.forwards = 0, None
        return info

    # ------------------------------------------------------------------------------------------ coded host tier
    def _codec_gather(self) -> None:
        """Every rank's coded-store usage (one all_gather, every rank at the same carrying step); the leader asks the
        router for a new cap when the controller wants one (host_codec_ctl.want_cap). Coded records only: raw ones
        not yet encoded (a spill burst's backlog) are left out of both bytes."""
        u = self.eng.host_codec_usage() or {}
        row = [[float(u.get("phys_bytes", 0) - u.get("raw_phys_bytes", 0)),
                float(u.get("logical_bytes", 0) - u.get("raw_bytes", 0)), float(u.get("overflow_bytes", 0)),
                float(u.get("raw_records", 0))]]
        per = [p[0] for p in (self.gather(row) if self.gather is not None else [row])]
        cc = self.codec_ctl
        cc["gathers"] += 1
        cc["usage"] = dict(step=self.step_no, ranks=per)
        if self.emit is None:
            return
        hl = self.host_layout
        if cc["pending"] is not None and cc["pending"] != hl["cap_units"] and cc["gathers"] - cc["pending_at"] < 8:
            return  # a request in flight (the router's record lands at a later boundary)
        cc["pending"] = None
        want = host_codec_ctl.want_cap(hl, per)
        if want is not None:
            cc["pending"], cc["pending_at"] = want["cap_units"], cc["gathers"]
            cc["requests"].append(dict(step=self.step_no, cur=hl["cap_units"], **want))
            self.emit("host_cap_req", [dict(cap_units=want["cap_units"], phys_units=want["phys_units"])],
                      self.clock())

    # ------------------------------------------------------------------------------------------ rank spread
    def _carry_spread(self, cvals: list) -> dict:
        """Plan 172: one step's launch-thread wall in launches of queued chunks over the pool's ranks, and its exposed
        part (every rank's CARRY_RANK_FIELDS of the step, split off its gathered row): each one's max over the ranks,
        the rank, the median."""
        out = {}
        for j, name in enumerate(("launch", "exposed")):
            ms = [v[j] for v in cvals]
            top = max(range(len(ms)), key=lambda r: ms[r])
            out.update({f"carry_{name}_max_ms": round(ms[top], 3), f"carry_{name}_rank": top,
                        f"carry_{name}_med_ms": round(statistics.median(ms), 3)})
        return out

    def _defer_row(self, width: int) -> list:
        """This rank's deferral counters for the gather (DEFER_RANK_FIELDS: on = 0 when this rank's deferral is off),
        zero-padded to `width`."""
        d = self.eng.host_spill_defer_stats() if self.spill_defer is not None else None
        if d is not None and self.spill_carry_blocks is not None:  # plan 172: the carry's queue and ages
            fn = getattr(self.eng, "host_spill_carry_stats", None)
            d = dict(d, **((fn() if fn is not None else None) or {}))
        if d is not None:
            d = dict(d, launch_ms=1e3 * float(d.get("launch_s") or 0.0))
            tot = self.carry_tot
            if tot is not None:  # plan 172: the gate's and the cap's pieces, the exposed wall
                d.update(gate_deferred=tot.get("gate_deferred", 0), max_forced=tot.get("max_forced", 0),
                         exposed_ms=1e3 * float(tot.get("exposed_s") or 0.0))
        vals = [(d or {}).get(k, 0) for k in DEFER_RANK_FIELDS[1:]]
        row = [1.0 if d is not None else 0.0] + [float(-1 if v is None else v) for v in vals]
        return row + [0.0] * (width - len(row))

    def _defer_merge(self, drows: list) -> None:
        """Every rank's deferral row -> spill_defer_ranks: per field the ranks' values in rank order, the step, and
        `inactive`: the ranks whose deferral is off or has queued no chunk yet."""
        out = {k: [int(r[i]) for r in drows] for i, k in enumerate(DEFER_RANK_FIELDS)}
        out["inactive"] = [r for r, (on, n) in enumerate(zip(out["on"], out["chunks"])) if not on or n <= 0]
        out["step"] = self.step_no
        self.spill_defer_ranks = out

    def _gather_ranks(self) -> None:
        """Every rank's rows of the last RANK_GATHER_EVERY carrying steps (one collective, every rank at the same
        carrying step) -> per step the spread of prefill_windows wall over the pool's ranks, the slowest rank, and
        the worst CPU and GC. Telemetry: a failure is logged and the rows dropped, never raised."""
        rows, self.rank_rows = self.rank_rows, []
        cr = None
        if self.carry_rows is not None:  # plan 172: each step's carry fields at the end of its row, for the gather
            cr, self.carry_rows = self.carry_rows, []
            rows = [r + x for r, x in zip(rows, cr)]
        if self.rank == 0:  # the host's NUMA balancing over the gather interval (global counters: the leader reads)
            self._numa_sample()
        # plan 99: with the census, one more row of this width rides the gather (this rank's byte comparisons)
        width = len(rows[0]) if rows else len(RANK_FIELDS)
        cen = self._census_row(width) if self.census_clock is not None else None
        # plans 126 / 172: with the carry asked (every rank), the last row: this rank's deferral counters
        dfr = self._defer_row(width) if self.spill_defer_asked is not None else None
        try:
            ext = [r for r in (cen, dfr) if r is not None]
            per = self.gather(rows + ext) if self.gather is not None else [rows + ext]
            if dfr is not None:
                per, drows = [p[:-1] for p in per], [p[-1] for p in per]
            if cen is not None:
                per, crows = [p[:-1] for p in per], [p[-1] for p in per]
            if host_codec_ctl.coded(self):
                self._codec_gather()
        except Exception as e:  # noqa: BLE001
            if self.relink_verify:  # plan 167: every rank must merge the same verify rows (the relink's kill switch)
                raise RuntimeError(f"prefill rank gather failed with the relink's verify on: {type(e).__name__}: "
                                   f"{e}") from e
            self.log(f"prefill rank gather failed: {type(e).__name__}: {e}")
            return
        if dfr is not None:
            self._defer_merge(drows)
        pc = None
        if cr is not None:  # plan 172: every rank's carry fields off its rows (the spreads below read the rest)
            n = len(CARRY_RANK_FIELDS)
            pc, per = [[r[-n:] for r in p] for p in per], [[r[:-n] for r in p] for p in per]
        if cen is not None:
            if self._verify_sent:  # plan 167: delivered to every rank
                del self._verify_out[:self._verify_sent]
                self._verify_sent = 0
            try:
                self._census_merge(crows)
            except Exception as e:  # noqa: BLE001 - telemetry never fails the pool
                self.log(f"host census merge failed: {type(e).__name__}: {e}")
            if self.relink_verify:
                self._verify_merge(crows)
        for i, row in enumerate(rows):
            vals = [p[i] for p in per]
            walls = [v[1] for v in vals]
            slow = max(range(len(vals)), key=lambda r: walls[r])
            carry = self._carry_spread([q[i] for q in pc]) if pc is not None else {}  # plan 172
            self.rank_spread.append(dict(
                step=int(row[0]), ranks=len(vals), steps_agree=all(int(v[0]) == int(row[0]) for v in vals),
                **carry,
                pw_min=min(walls), pw_med=round(statistics.median(walls), 3), pw_max=walls[slow], slow_rank=slow,
                cpu_med=round(statistics.median(v[3] for v in vals), 3), cpu_max=max(v[3] for v in vals),
                gc_ms_max=max(v[5] for v in vals), gc_pause_max=max(v[6] for v in vals),
                gc_n=int(sum(v[4] for v in vals)), gc_full=int(max(v[7] for v in vals)),
                gc_full_agree=all(int(v[7]) == int(row[7]) for v in vals),
                build_max=max(v[8] for v in vals), pre_med=round(statistics.median(v[9] for v in vals), 3),
                pre_max=max(v[9] for v in vals), pre_slow_rank=max(range(len(vals)), key=lambda r: vals[r][9]),
                **(rank_skew(vals) if len(vals[0]) >= len(RANK_FIELDS) else {}),
                **(self._restore_spread(vals) if len(vals[0]) >= len(RANK_FIELDS) + len(RESTORE_RANK_FIELDS) else {})))

    def _numa_sample(self) -> None:
        """/proc/vmstat's NUMA balancing counters (host-wide) -> numa_balance: per gather interval the hint faults
        (local share) and migrated pages per second, last NUMA_KEEP intervals. ~0.3 ms, once per RANK_GATHER_EVERY
        carrying steps on rank 0; telemetry, never raised."""
        try:
            v = {}
            with open("/proc/vmstat", "rb") as fh:
                for line in fh:
                    if line.startswith(b"numa_"):
                        k, x = line.split()
                        v[k.decode()] = int(x)
        except (OSError, ValueError):
            return
        now = time.time()
        prev, self._numa_prev = getattr(self, "_numa_prev", None), (now, v)
        if prev is None or now <= prev[0]:
            return
        dt, p = now - prev[0], prev[1]
        d = {k: v.get(k, 0) - p.get(k, 0) for k in ("numa_hint_faults", "numa_hint_faults_local",
                                                     "numa_pages_migrated", "numa_pte_updates")}
        self.numa_balance.append(dict(t=round(now, 3), s=round(dt, 3),
                                      hint_faults_per_s=round(d["numa_hint_faults"] / dt),
                                      hint_local_share=round(d["numa_hint_faults_local"] / d["numa_hint_faults"], 4)
                                      if d["numa_hint_faults"] else None,
                                      migrated_per_s=round(d["numa_pages_migrated"] / dt),
                                      pte_updates_per_s=round(d["numa_pte_updates"] / dt)))

    # ------------------------------------------------------------------------------------------ host census (plan 99)
    def _census_setup(self) -> None:
        """FLASHNEXT_HOST_CENSUS=1 (prefix_cache.HostCensus; default off): observation of the host tiers, no decision
        reads it. The leader keeps every group's census (it reports them in stats: prefix_cache.host.census); every
        other rank only its own group's (its host-plane worker byte-compares that group's sampled duplicate spills).
        `census_clock` maps steps to seconds for the ages; the byte comparisons ride the rank gather."""
        self.census_clock = None
        if not host_census_of() or self.host_layout is None:
            return
        self.census_clock = StepClock()
        own = getattr(self.eng, "own", None)
        for g, tr in enumerate(self.tries):
            if tr.host is not None and (self.rank == 0 or own is None or g == own):
                tr.host.census_on(self.census_clock)
        self._census_recent = collections.deque(maxlen=16)  # this rank's newest results (group, sid, n, eq, diff)
        self._census_pend = collections.defaultdict(dict)  # leader: group -> sid -> {rank: (n, eq, diff)}
        self._census_done = collections.defaultdict(set)  # leader: group -> resolved sids

    def _census_row(self, width: int) -> list:
        """This rank's census row for the gather: [own group (-1: every group, a CPU stand-in), results, then per
        result (group, sample id, blocks compared or a code: -1 no host-plane worker, -2 the compare failed, -3 a
        block was freed first; of them bit-identical, differing bytes)]: the newest (width - 2) // 5 byte comparisons
        its engine finished (each is sent at every gather while it is among them; the leader takes it once),
        zero-padded to `width`."""
        drain = getattr(self.eng, "host_census_drain", None)
        if drain is not None:
            got = drain()
            if self.relink_verify:  # plan 167: verify results (sample ids < 0) go once each, ahead of the census'
                self._verify_out.extend(r for r in got if r[1] < 0)
                got = [r for r in got if r[1] >= 0]
            self._census_recent.extend(got)
        own = getattr(self.eng, "own", None)
        k = (width - 2) // 5 if width >= 7 else 0
        ver = self._verify_out[:k]
        self._verify_sent = len(ver)
        recent = ver + (list(self._census_recent)[-(k - len(ver)):] if k > len(ver) else [])
        row = [float(-1 if own is None else own), float(len(recent))]
        for r in recent:
            row.extend(float(x) for x in r)
        return row + [0.0] * (width - len(row))

    def _census_merge(self, rows: list) -> None:
        """Leader: every rank's census row -> each sample that every rank of its group has reported, summed over the
        ranks (blocks compared, bit-identical, differing bytes), into that group's census (HostCensus.resolved)."""
        if self.rank != 0:
            return
        members = collections.Counter()
        for r in rows:
            own = int(r[0])
            for g in (range(self.G) if own < 0 else (own,)):
                members[g] += 1
        pend, done = self._census_pend, self._census_done
        for i, r in enumerate(rows):
            for j in range(int(r[1])):
                g, sid, n, eq, diff = (int(x) for x in r[2 + 5 * j:7 + 5 * j])
                if sid >= 0 and sid not in done[g]:  # (sid < 0: plan 167's verify samples, _verify_merge)
                    pend[g].setdefault(sid, {})[i] = (n, eq, diff)
        for g, ps in pend.items():
            h = self.tries[g].host if 0 <= g < len(self.tries) else None
            cen = None if h is None else h.census
            for sid in sorted(ps):
                got = ps[sid]
                if len(got) < members[g]:
                    continue
                del ps[sid]
                done[g].add(sid)
                if cen is not None:
                    vals = list(got.values())
                    codes = {n for n, _, _ in vals if n < 0}
                    void = ("errors" if -2 in codes else "stale" if -3 in codes else "skipped" if codes else None)
                    cen.resolved(sum(max(0, n) for n, _, _ in vals), sum(e for _, e, _ in vals),
                                 sum(d for _, _, d in vals), void=void)

    # ------------------------------------------------------------------------------------------ relink (plan 167)
    def _relink_verify_setup(self) -> None:
        """Plan 167: FLASHNEXT_HOST_RELINK_VERIFY_EVERY=N with the relink and the census on: every Nth relink is a
        verify sample (prefix_cache module docstring "Relink"). Each rank sends each of its verify results once on
        its census row, ahead of the census' own (`_census_row`), and every rank merges the gathered rows alike
        (`_verify_merge`): a mismatch turns the relink off on every rank at the same gather, and with the verify on a
        failed gather fails the pool (a rank cannot know what the others merged)."""
        self.relink_verify = 0
        self.relink_kill = None
        self._verify_out: list = []  # this rank's verify results not yet gathered (group, sid, n, eq, diff)
        self._verify_sent = 0  # of them on the row being gathered
        self._verify_pend = collections.defaultdict(dict)  # group -> sid -> {row: (n, eq, diff)} (every rank)
        self._verify_done = collections.defaultdict(set)
        n = host_relink_verify_of()
        if self.relink_mode == "on" and n > 0 and self.census_clock is not None:
            self.relink_verify = n
            for tr in self.tries:
                tr.relink_on(n)

    def _verify_merge(self, rows: list) -> None:
        """Every rank, from the gathered census rows: any verify result (sample id < 0) with a differing block turns
        the relink off (_relink_off); a sample every rank of its group reported is summed into the group's relink
        counters (verify_resolved / _blocks / _equal / _mismatch; a rank's code: verify_void). A failed merge turns
        the relink off too (never a silent fallback)."""
        try:
            members = collections.Counter()
            for r in rows:
                own = int(r[0])
                for g in (range(self.G) if own < 0 else (own,)):
                    members[g] += 1
            pend, done = self._verify_pend, self._verify_done
            bad = None
            for i, r in enumerate(rows):
                for j in range(int(r[1])):
                    g, sid, n, eq, diff = (int(x) for x in r[2 + 5 * j:7 + 5 * j])
                    if sid >= 0:
                        continue
                    if n > 0 and eq < n and bad is None:
                        bad = dict(group=g, sample=-1 - sid, row=i, blocks=n, equal=eq, diff_bytes=diff)
                    if sid not in done[g]:
                        pend[g].setdefault(sid, {})[i] = (n, eq, diff)
            for g in sorted(pend):
                ps = pend[g]
                st = self.tries[g].relink
                for sid in sorted(ps, reverse=True):  # -1, -2, ...: in issue order
                    got = ps[sid]
                    if len(got) < members[g]:
                        continue
                    del ps[sid]
                    done[g].add(sid)
                    vals = list(got.values())
                    if any(n < 0 for n, _, _ in vals):
                        st["verify_void"] += 1
                        continue
                    n, eq = sum(v[0] for v in vals), sum(v[1] for v in vals)
                    st["verify_resolved"] += 1
                    st["verify_blocks"] += n
                    st["verify_equal"] += eq
                    st["verify_mismatch"] += eq < n
        except Exception as e:  # noqa: BLE001 - a failed check never leaves the relink on silently
            bad = dict(error=f"{type(e).__name__}: {e}"[:300])
        if bad is not None:
            self._relink_off(bad)

    def _relink_off(self, why: dict) -> None:
        """Plan 167: a verify mismatch (or a failed merge): the relink is off for the rest of the run on every
        rank (the same gathered rows), with one loud line in the leader's log and `relink_kill` in stats."""
        if self.relink_mode != "on":
            return
        self.relink_mode = "off"
        self.relink_kill = dict(why, step=self.step_no)
        if self.rank == 0:
            self.log(f"HOST RELINK VERIFY FAILED at step {self.step_no}: {why}: the relink is off for the rest of "
                     f"the run")

    def _relink_stats(self) -> dict:
        """stats' `relink` (plan 167): the mode, the verify period, the kill (None while on), the pool's computed
        blocks (prefill_tokens / 32) and, with the census, every group's duplicate and spilled host blocks (the
        leader's censuses: dups per computed block over a window), and the groups' relink counters summed."""
        tot: collections.Counter = collections.Counter()
        for tr in self.tries:
            for k, v in (tr.relink or {}).items():
                if k != "verify_every":
                    tot[k] += v
            tot["verify_open"] += len(getattr(tr.host, "verify", None) or ())
        out = dict(mode=self.relink_mode, verify_every=self.relink_verify, kill=self.relink_kill,
                   computed_blocks=self.counters["prefill_tokens"] // BLOCK, **tot)
        cens = [tr.host.census for tr in self.tries if tr.host is not None and tr.host.census is not None]
        if self.census_clock is not None and len(cens) == self.G:
            out["dup_blocks"] = sum(c.spills[k][2] for c in cens for k in c.spills)
            out["spilled_blocks"] = sum(c.spills[k][1] for c in cens for k in c.spills)
        return out

    def _census_stats(self) -> dict:
        """stats' prefix_cache.host.census: the census settings, each group's newest rows (HostCensus.row, one at
        most every CENSUS_PERIOD_S) and the byte comparisons still waiting for a rank's result (`pending`)."""
        groups = {}
        for g, tr in enumerate(self.tries):
            cen = tr.host.census if tr.host is not None else None
            if cen is not None:
                cen.row()
                groups[str(g)] = list(cen.rows)
        return dict(period_s=PC.CENSUS_PERIOD_S, cmp_every=PC.CENSUS_CMP_EVERY, cmp_blocks=PC.CENSUS_CMP_BLOCKS,
                    age_edges_s=list(PC.CENSUS_AGE_EDGES_S), groups=groups,
                    pending={str(g): len(p) for g, p in self._census_pend.items() if p})

    # ------------------------------------------------------------------------------------------ profile
    def _profile_request(self, rec) -> None:
        if self.prof is not None:
            self.log(f"prefill profile: request ignored ({self.prof['state']}; one per lifetime)")
            return
        steps = max(1, min(int(rec.get("steps") or 10), PROFILE_STEPS_MAX))
        self.prof = dict(state="pending", steps=steps, dir=rec.get("dir"), done=0, error=None, requested_step=self.step_no,
                         start_step=None, stop_step=None, start_ms=None, stop_ms=None, launches=None, root=None)

    def _profile_start(self, prof) -> None:
        """Every rank, at the same carrying step: start this rank's NRT system profile (pd_rank.NrtProfiler:
        system_profile only) under dir/r<rank> and record each region launch as analyze_rank's `rec`."""
        t = time.perf_counter()
        try:
            if self.profiler is None or not prof["dir"]:
                raise RuntimeError("no profiler on this rank" if self.profiler is None else "no profile dir")
            root = Path(prof["dir"]) / f"r{self.rank}"
            root.mkdir(parents=True, exist_ok=True)
            self.profiler.start(str(root))
        except Exception as e:  # noqa: BLE001 - telemetry never fails the pool
            prof.update(state="failed", error=f"start: {type(e).__name__}: {e}"[:300])
            self.log(f"prefill profile: {prof['error']}; serving continues")
            return
        eng = self.eng
        rec = self._prof_rec = []
        self._prof_marks = []
        self._progress_saved = getattr(eng, "progress", None)
        eng.progress = lambda name: rec.append((time.monotonic_ns(), time.time_ns(), name))
        prof.update(state="on", root=str(root), start_step=self.step_no, start_ms=_ms(time.perf_counter() - t),
                    launches0=getattr(eng, "launches", 0))
        self.log(f"prefill profile: started at step {self.step_no} for {prof['steps']} steps ({prof['start_ms']} ms)")

    def _profile_stop(self, prof, error=None) -> None:
        eng = self.eng
        eng.progress = self._progress_saved
        t = time.perf_counter()
        try:
            self.profiler.stop()
        except Exception as e:  # noqa: BLE001
            error = error or f"stop: {type(e).__name__}: {e}"[:300]
        prof.update(state="failed" if error else "done", error=error, stop_step=self.step_no,
                    stop_ms=_ms(time.perf_counter() - t),
                    launches=getattr(eng, "launches", 0) - prof.pop("launches0", 0))
        try:
            names = {region_key_label(k): [[r.name, list(getattr(r, "kinds", ()))] for r in eng.regions(k)]
                     for k in profiled_region_keys(eng, self.mtp)}
        except Exception as e:  # noqa: BLE001 - the fake engines have no region lists
            names = dict(error=f"{type(e).__name__}: {e}"[:200])
        try:
            Path(prof["root"]).with_suffix(".json").write_text(json.dumps(dict(
                rank=self.rank, profile={k: v for k, v in prof.items()}, rec=self._prof_rec, marks=self._prof_marks,
                regions=names), default=str))
        except Exception as e:  # noqa: BLE001
            prof["error"] = prof["error"] or f"write: {type(e).__name__}: {e}"[:300]
        self._prof_rec = self._prof_marks = None
        self.log(f"prefill profile: {prof['state']} after {prof['done']} steps (stop {prof['stop_ms']} ms, "
                 f"{prof['launches']} launches{', ' + prof['error'] if prof['error'] else ''})")

    def stats(self) -> dict:
        out = super().stats()
        c = self.counters
        if self.census_clock is not None and (out.get("prefix_cache") or {}).get("host") is not None:
            out["prefix_cache"]["host"]["census"] = self._census_stats()
        if self.relink_mode is not None:  # plan 167
            out["relink"] = self._relink_stats()
        if self.spill_defer is not None:  # plans 126 / 172
            out["spill_defer"] = dict(mode=self.spill_defer, piece=self.spill_defer_piece,
                                      **(self.eng.host_spill_defer_stats() or {}))
            if self.spill_carry_blocks is not None:  # plan 172: the budget, the cap and the carry's own counters
                fn = getattr(self.eng, "host_spill_carry_stats", None)
                out["spill_defer"]["carry"] = dict(blocks=self.spill_carry_blocks, max=self.spill_carry_max,
                                                   **((fn() if fn is not None else None) or {}))
                wm = getattr(self.eng, "wait_meter", None)
                out["spill_defer"]["carry"].update(  # the gate, the yield, this rank's counters and the lagged waits
                    gate=self.spill_carry_gate, yield_puts=self.spill_carry_yield,
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in (self.carry_tot or {}).items()},
                    lag_waits=None if wm is None else wm.n, lag_waits_blocking=None if wm is None else wm.blocking)
        if self.spill_defer_asked is not None:  # every rank's counters (None before the first gather)
            out.setdefault("spill_defer", dict(mode=None, asked=self.spill_defer_asked))["ranks"] = \
                self.spill_defer_ranks
        if self.stager is not None:
            h = getattr(self.eng, "host", None)
            out["async_restore"] = dict(self.stager.stats, issue_s=round(self.restore_issue_s, 3),
                                        max_steps_limit=self.restore_max_steps, step_slices=self.restore_step_slices,
                                        **self.restore_counters, spill_plane=getattr(h, "plane", None) is not None)
        if self.restore_agree is not None or self.restore_agree_refused is not None:  # plan 173
            out["restore_agree"] = dict(self.restore_agree or {}, refused=self.restore_agree_refused,
                                        rank=dict(getattr(self, "_ra_rank", None) or {}),
                                        ranks=self.restore_agree_ranks)
        if self.async_export is not None:
            ax = self.async_export
            out["async_export"] = dict(max_chunks=self.exporter_async.max_chunks, spill=self.exporter_async.spill,
                                       exports=ax["exports"], sync_exports=ax["sync_exports"], rounds=ax["rounds"],
                                       spilled=ax["spilled"], max_rounds=ax["max_rounds"],
                                       in_flight=len(self.exporting), trace=list(ax["trace"])[-64:],
                                       piece_ms=round(1e3 * getattr(self.exporter_async, "piece_s", 0.0), 3),
                                       pieces=ax["pieces"], max_piece_ms=round(ax["max_piece_ms"], 3),
                                       exposed_s=round(ax["exposed_s"], 3),
                                       # export2's final form: releases that waited a step past their last round
                                       # (the TTFT cost), the copy mode
                                       deferred=ax.get("deferred", 0),
                                       copy_into=bool(getattr(self.exporter_async, "copy_into", False)),
                                       latency_ms={k: _pcts(list(v)) for k, v in ax["samples"].items()})
            if self.host_export is not None:  # plan 96
                hc = getattr(getattr(self.exporter_async, "io", None), "counters", None) or {}
                plane = getattr(self.exporter_async, "hplane", None)
                out["async_export"]["host_export"] = dict(
                    {k: round(v, 4) if isinstance(v, float) else v for k, v in self.hx.items()},
                    held=sum(len(tr.host.exporting) for tr in self.tries if tr.host is not None),
                    rank={k: round(v, 4) if isinstance(v, float) else v for k, v in hc.items()
                          if k.startswith(("export_host", "export_dev"))},
                    plane=None if plane is None else {k: round(v, 4) if isinstance(v, float) else v
                                                      for k, v in plane.stats.items()},
                    fence=dict(self._fence_stats(), active=self._xfence() > 0))  # plan 149
        tbl = getattr(self.eng, "ple_host", None)
        if getattr(tbl, "pf_stats", None) is not None:  # PLE prefetch: jobs, windows, reused / embedded, waits
            out["ple_prefetch"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in tbl.pf_stats.items()}
        if host_codec_ctl.coded(self):
            cc = self.codec_ctl
            out["host_codec"] = dict(layout=self.host_layout.get("codec"), store=self.eng.host_codec_stats(),
                                     usage=self.eng.host_codec_usage(), ranks=cc["usage"],
                                     requests=list(cc["requests"]), applied=list(cc["applied"]))
        out["step_trace"] = list(self.step_trace)[-TRACE_STATS:]
        out["rank_spread"] = list(self.rank_spread)[-TRACE_STATS:]
        out["numa_balance"] = list(self.numa_balance)
        out["region_trace"] = self.region_trace
        out["profile"] = None if self.prof is None else {k: v for k, v in self.prof.items() if k != "launches0"}
        out["chunk_wall_s"] = {k: round(v, 3) for k, v in self.chunk_wall.items()}
        out["admit_wall_s"] = {k: round(v, 3) for k, v in self.admit_wall.items()}
        out["pd"] = dict(role="prefill", ready_held=len(self.ready), exports_pending=len(self.exports),
                         prefilling=sum(s.in_prefill for run in self.running for s in run), prefilled=c["ready"],
                         exports=c["exports"], export_bytes=c["export_bytes"], export_steps=c["export_steps"],
                         windows=c["windows"], windows_used=c["windows_used"])
        if self.place_census is not None:  # plan 102: the census summed over carrying steps (state samples carry pd)
            out["pd"]["census"] = self.place_census.summary()
        return out
