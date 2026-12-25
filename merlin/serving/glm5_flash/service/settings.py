"""Service profile R1: two data-parallel replicas of the seed engine behind one OpenAI-compatible frontend (round 3:
decode buckets 8 / 16 with a measured per-group row cap, lockstep first token, startup self-test; round 4: the
routed-row decode-MoE kernel and fused decode mHC kernels, and a 62 ms limit for the 16-row step; round 11: the
limit is 55 ms, consistent with the 17.5 tok/s/user target; round 13: prefill chunk 4096 and the determinism
self-test; round 14: the limit is 49 ms, consistent with the 20 tok/s/user target).

Pure constants plus the engine configuration builder; importing this module never imports torch or the Neuron runtime
(the frontend uses it).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace

PROFILE = "R1"  # the default profile (round 3 onwards); `--profile` picks one of PROFILES (plan 27)
MODEL_ID = "zai-org/GLM-5.3-Flash"
LAYERS = 45
REPLICAS = 2
WORLD = 32  # ranks per replica, one per LNC2 logical core: replica r owns cores [32r, 32r + 32)
CORES_PER_CHIP = 4  # LNC2: 4 logical NeuronCores per Trainium2 chip (/config chips = cores / 4)
TP = 8
SLOTS = 17  # per DP group; slot 0 is scratch (seed serve-run pool shapes, so the compile cache is reused)
CMAX = 9216  # per-slot DSA cache length = max_context
MAX_CONTEXT = CMAX
# Prefill chunk rows per DP group (round 13: 4096, was 2048; round 12 measured -12 to -15% prefill time per token on
# device and its Probe found the two chunkings equivalent). i15 plan 41: 8192 (was 4096): every 8k1k prefill
# (prompt[:L-1], 6552-8191 tokens) is ONE chunk, so the per-step and per-call fixed costs (launches, the prefill MoE
# map + kernel prologue and weight phases, collective barriers) are paid once per request instead of twice; the
# prefill FFN gathers M = 4 x 8192 = 32768 rows (moe.PREFILL_LARGE_M), mHC runs 1024 rows per rank. The warm-up
# prefill shapes are 8192 x {8192, 9216} (a prompt longer than 8192 tokens takes a second chunk at start 8192).
CHUNK = 8192
PREFILL_BUCKETS = (CHUNK,)
DECODE_BUCKETS = (8, 16)  # rows per DP group (TP-divisible buckets; padded when fewer); 16 only under the row cap 16
# 8k1k decode contexts are 6554..9216: a 512-token ladder there; 2048/4096/6144 serve prefill chunks and short prompts.
CONTEXT_BUCKETS = (2048, 4096, 6144) + tuple(range(6656, CMAX + 1, 512))
EOS_IDS = (154820, 154827, 154829)  # generation_config.json
# /config.dtype per Profile.expert_scales (`dtype`): the text after the weights' description is the same for both
_DTYPE_REST = ("decode mHC (<= 16 rows per rank) as fused NKI kernels (fp32 norm / Sinkhorn, bf16 mix inputs with "
               "fp32 accumulation); bf16 DSA pooled-key cache (fp32 means of 4 bf16 index keys, rounded once) and bf16 "
               "decode indexer operands (fp32 sums and scores, exact top-512); fp32 cross-rank partials (round 13: the "
               "world and TP reduce-scatters sum fp32, one bf16 rounding in hc_post) except the prefill MoE partial "
               "(i15 plan 30: born bf16, world reduce-scatter in bf16); MTP k = 1 or 3 by profile (checkpoint layer 45, "
               "same numerics)")
DTYPES = {
    "block": ("bf16 activations, fp8 e4m3 weights (128x128 block scales: dequantized to bf16 in-graph, except the "
              "decode MoE (<= 128 gathered rows), whose NKI kernel streams the active experts' fp8 bytes once per work "
              "item of <= 16 routed rows, gathers / scatters the rows exactly on TensorE and applies the block scales to "
              "fp32 partial products); " + _DTYPE_REST),
    "channel": ("bf16 activations, fp8 e4m3 weights (128x128 block scales, dequantized to bf16 in-graph, except the "
                "routed experts: re-encoded once at load to one fp32 scale per output channel (i15-gpu plan 1: the "
                "fp32 product of each byte and its block / channel scale ratio, rounded once to e4m3), one fp8 copy, no "
                "block scales; their prefill and decode NKI kernels feed the fp8 bytes to TensorE against bf16 rows "
                "(fp32 PSUM sums over all of K, scaled per channel on the evacuation), the decode kernel streaming the "
                "active experts' fp8 bytes once per work item of <= 16 routed rows); " + _DTYPE_REST),
}

# Per-DP-group row cap (round 3): after warm-up each replica's rank 0 times CAP_PROBE_STEPS steady full-width decode
# steps of each CAP_PROBE_SHAPES shape; if both medians are <= C128_MAX_STEP_MS the replica serves up to 16 rows per
# group, else 8, and bench_concurrency = replicas x dp x min(row cap over replicas) (128 or 64).
# Round 4: 62 ms (was 80): the in-service TPOT is the step plus ~4.4 ms (round-3 measure: 63.9 ms step, 66.3 ms TPOT),
# so a step <= 62 ms keeps the median TPOT <= ~66.7 ms (15 tok/s/user); a slower 16-row step keeps 8 rows (C 64).
# Round 11: 55 ms (was 62). The target is 17.5 tok/s/user (median TPOT <= 57.1 ms) and round 10 measured only ~1-2 ms
# between the decode step and the in-service TPOT (52.3 ms step, 54.1 ms TPOT at C 64), so 16 rows serve only if their
# step leaves that margin; a ~60 ms 16-row step keeps 8 rows (C 64) instead of serving C 128 below the target.
# Round 14: 49 ms (was 55). The target is 20 tok/s/user (median TPOT <= 50 ms) and round 13 measured ~1 ms between the
# step and the in-service TPOT, so 16 rows serve only if their step leaves that margin.
# Plan 37: 70 ms (was 49). Operator-requested C 128 operating point ("try C 128 too. no need to strictly follow the
# 20 tok/s/user gate"): the head's 16-row probe reads ~53 ms, so 49 kept it at C 64. At 70 ms the 16-row step serves
# C 128 as a throughput data point; its interactivity may fall below 20 tok/s/user (median TPOT > 50 ms), in which case
# the protected evaluator scores the headline 0. Set GLM_C128_MAX_STEP_MS=49 to restore the round-14 gate.
ROW_CAPS = (8, 16)
C128_MAX_STEP_MS = float(os.environ.get("GLM_C128_MAX_STEP_MS", "70"))
# gpu-mtp plan 4: with MTP (GLM_MTP, default on) the probe times the full-width k = 1 spec ITERATION (32 verify rows
# per group: verify + acceptance + MTP draft, launch to info read, synchronous) instead of the 16-row decode step: the
# row cap 16 serves if one iteration (~1.86 tokens per request) stays under the same limit.
CAP_PROBE_SHAPES = ((("spec", 32, 8704), ("spec", 32, 9216)) if os.environ.get("GLM_MTP", "1") != "0"
                    else (("decode", 16, 8704), ("decode", 16, 9216)))
CAP_PROBE_STEPS = max(5, int(os.environ.get("GLM_CAP_PROBE_STEPS", "7")))
CAP_RULE = (f"per replica: rank 0 times {CAP_PROBE_STEPS} steady full-width decode steps of each of "
            + ", ".join(f"{k}_{b}x{c}" for k, b, c in CAP_PROBE_SHAPES)
            + " after warm-up (launch to ids, wall ms); row cap 16 per DP group if both medians <= GLM_C128_MAX_STEP_MS"
            f" ({C128_MAX_STEP_MS:g} ms), else 8; bench_concurrency = replicas x dp x min(row cap)")


def row_cap(medians_ms) -> int:
    """The per-group row cap from the probe medians (one per CAP_PROBE_SHAPES shape)."""
    ok = len(medians_ms) == len(CAP_PROBE_SHAPES) and all(m is not None and m <= C128_MAX_STEP_MS for m in medians_ms)
    return ROW_CAPS[1] if ok else ROW_CAPS[0]


def bench_concurrency(caps, dp: int) -> int:
    """`/config.bench_concurrency`: every DP group of every replica at the smallest replica row cap."""
    return REPLICAS * dp * min(caps)


# Plan 27 (i15): service profiles. R1 (the default) is the C 64 / 128 service whose per-group row cap and
# bench_concurrency come from the startup cap probe. C<N> (N in 1..128) pins bench_concurrency N on the same layout
# (2 replicas x 4 DP groups x TP8, EP32 MoE) and the same kernels: rows per DP group = ceil(N / (replicas x dp)), the
# decode buckets are the existing buckets up to the smallest one >= that (TP-divisible: 8 is the smallest), so only
# those decode shapes are warmed; no cap probe (it would time a bucket the profile never launches and must not override
# N); a replica's wave starts at once with ceil(N / replicas) requests (the frontend splits a closed loop of N evenly
# over the replicas). Requests go to the replica with the fewest active requests, then to its least-loaded DP group
# (ties to the lowest index): for N < 8 some groups (and at C1 the whole of replica 1) hold no row and run padded
# rows in the lockstep step. Profiles are data: a later plan may give one its own buckets / kernels here.
@dataclass(frozen=True)
class Profile:
    name: str
    concurrency: int | None  # /config.bench_concurrency; None: replicas x dp x the cap probe's row cap (R1)
    decode_buckets: tuple[int, ...]  # warmed / served decode row buckets per DP group
    rows_per_group: int | None  # the scheduler's per-group row cap; None: from the cap probe (R1)
    # Layout (plan 27: today's for every profile; a later plan may give a profile its own; replicas x world = 64 cores)
    replicas: int = REPLICAS
    world: int = WORLD  # ranks per replica (= EP of the MoE)
    tp: int = TP  # dp = world / tp
    slots: int = SLOTS
    # "l64" (C1): one replica of all 64 ranks that prefills on two 32-rank halves of the layout above and decodes on the
    # 64-rank latency layout (neuron/engine/l64.py; `l64_config`), its concurrency in its one decode bucket, MTP k =
    # mtp_k there (neuron/engine/l64_spec.py); "dp": decode on the prefill layout
    decode_layout: str = "dp"
    # c64-mtp plan 1: the MTP verify row buckets per DP group (k + 1 rows per request; used when MTP_K): R1 / C128
    # serve 16 requests per group at k = 1 (32 rows: the gpu-mtp C 128 service), C64 8 (16 rows: routed MoE M 64, the
    # block-scaled served kernel's limit); at k = 3 C32 serves 4 requests (16 rows, c32r1 plan 2), C16 2 and C8 1 (the
    # 8-row bucket: c16-mtp-r1 / c8-mtp-r1 plan 2). C2 / C4 (k = 1) pad to the 16-row bucket. Unused by C1 (decode_layout
    # "l64": its verify is the k + 1 rows of its one request).
    spec_rows: tuple[int, ...] = (16,)
    # c16-mtp-r1 plan 2: the profile's MTP draft length when GLM_MTP is unset (frontend.main sets it for the ranks)
    mtp_k: int = 1
    # AgentX stage 0 (design study 001): the long-context layout. cmax = max_context (prompt + output), chunk = the
    # prefill chunk (the only prefill row bucket), the prefill / plain-decode and the verify context buckets, the DSA
    # token arena per layer and rank (0: the 8k1k per-slot [slots, cmax] caches), and continuous admission (requests
    # join a running replica whenever a slot and arena room are free; prefill chunks and decode iterations alternate)
    # instead of decode-protected waves.
    cmax: int = CMAX
    chunk: int = CHUNK
    context_buckets: tuple[int, ...] = CONTEXT_BUCKETS
    spec_context_buckets: tuple[int, ...] = ()  # () = the module's SPEC_CONTEXT_BUCKETS
    arena_tokens: int = 0
    arena_cp: int = 1  # AgentX stage 3a: the arena's CP stripe width (EngineConfig.arena_cp; 1: replicated)
    continuous: bool = False
    warmup_stall_s: float | None = None  # None: WARMUP_STALL_S (AgentX: one long-context region compiles for minutes)
    long_chunk: int = 0  # AgentX stage 0: the small prefill chunk past long_from (EngineConfig.long_chunk_from)
    long_from: int = 0
    long_bucketed: bool = False  # AgentX stage 3a: the long chunk at its own context bucket (1M profiles)
    huge_chunk: int = 0  # AgentX stage 3a: the chunk past huge_from (EngineConfig.huge_chunk_from; 0: none)
    huge_from: int = 0
    greedy_default: bool = False  # AgentX: a request without a temperature is served greedy (the harness sends none);
    #   the 8k1k contracts refuse it (HTTP 400)
    # AgentX stage 1: prefix reuse inside each DP group's arena (prefix_cache.py) with this many KDA snapshot slots per
    # DP group (18.4 MB per slot and rank at TP8); 0: no reuse. GLM_PREFIX_CACHE=0 turns it off.
    kda_snaps: int = 0
    # AgentX stage 1b: small prefill row buckets at context buckets >= 32768 (EngineConfig.small_prefill); GLM_SMALL_PREFILL
    # overrides them ("256,512"; "" / "0": none)
    small_prefill: tuple[int, ...] = ()
    small_from_ctx: int = 32768
    # glm-agentx-uc-c32 plan 2: the prefix cache's host-DRAM tier, GiB per rank (0: off; GLM_HOST_TIER_GB overrides)
    host_tier_gb: float = 0.0
    # glm-agentx-uc-c32 plan 44: one host-tier budget for every DP group of the replica together, GiB of host DRAM over
    # all its ranks (`host_pool_bytes`; the LRU then drops the least recently used host entry of any group), with
    # host_tier_gb each group's cap per rank. None: each group's own host_tier_gb per rank (plan 2's rule).
    host_pool_gb: float | None = None
    # glm-agentx-uc-c64 plan 2: GiB of MemAvailable that must stay free with host_pool_gb full. The tier is allocated as
    # it fills, on a node without swap: without a check a short node starts and runs out mid-run (j26). Two checks, tier
    # empty at both (`host_memory_check`), and a node without the room stops the start-up there:
    # - host_reserve_gb: rank 0's, after its device self-test. It includes what the rest of the start-up allocates.
    # - host_ready_gb (plan 17): the frontend's, when every pool is ready: what the client takes and the floor.
    # None: no check.
    host_reserve_gb: float | None = None
    host_ready_gb: float | None = None
    # plan 17: one host-tier budget per NUMA node, GiB of host DRAM for the DP groups whose ranks run on it
    # (`host_node_budget`; host_pool_gb is then their sum). None: nothing bounds a node's share of the pool budget.
    host_node_gb: float | None = None
    # glm-agentx-c22 plan 5: cross-group prefill coalescing (G, H) of a continuous profile (scheduler.py): while a
    # request decodes, a prefill step waits for >= G DP groups with a pending chunk or a chunk held H decode iterations.
    # H 0: off (the plain prefill / decode alternation).
    coalesce: tuple[int, int] = (2, 0)
    # uc-c1 plan 4: the smallest verify bucket's solo form (EngineConfig.spec_solo: only block 0 live in every group ->
    # the attention sites on its rows only; on the per-slot caches the KDA sites only, glm-8k1k-c1 plan 2)
    spec_solo: bool = False
    # glm-agentx-c1-p90 plan 3: decode priority (ReplicaScheduler defer_steps): while a request streams, other requests'
    # prefill chunks wait, up to prefill_defer_steps() decode iterations, instead of alternating 1:1 with decode
    decode_priority: bool = False
    # issue #21: the CP-8 DSA decode site fusion level (EngineConfig.dsa_cp_fuse -> dsa.CP_FUSE; ops/dsa.md "CP decode
    # site fusion"): 0 the unfused site; 2 on the AgentX C1 profiles, whose every verify step is solo (14 one-request
    # sites per step). It applies to one-request sites on the CP-striped arena only. 3 / 4 (glm-agentx-uc-c32 plans
    # 40 / 53: AGENTX_UC_C32_PD_D / AGENTX_UC_C64_PD_D): the multi-request sites as one NKI program (dsa.cp_site_call
    # rev 1 / 2).
    dsa_cp_fuse: int = 0
    # glm-agentx-uc-c32 plan 9 step 3: the verify row buckets whose multi-request sites (spec_n rows per request) also
    # run level 2 with the indexer scores in the select kernel, at local pool counts >= dsa.CP_FUSE_SCORES_MIN_POOLS
    # (unfused below); each has startup self-test cases (`selftest.cp_decode_fuse_cases`). Empty: one-request sites
    # only.
    dsa_cp_fuse_rows: tuple = ()
    # glm-agentx-uc-c32 plan 56: the CP decode combine's implementation (EngineConfig.dsa_cp_combine -> dsa.CP_COMBINE,
    # `dsa.set_cp_combine`; CP-striped arenas only): "xla" the torch ops of `dsa._cp_combine`; "nki" the lse merge, the
    # fp32 weighting of the partials and the reduce-scatter's layout as ONE NKI program (`dsa_cp_combine_nki`, bitwise
    # the XLA ops; start-up self-test cases dsa_cp_combine_b<B>_l<level>, `selftest.cp_combine_cases`).
    dsa_cp_combine: str = "xla"
    # glm-agentx-uc-c32 plan 56: the (verify rows, context bucket) pairs where "nki" runs the program
    # (EngineConfig.dsa_cp_combine_buckets -> dsa.CP_COMBINE_BUCKETS): the buckets that passed the CPU compile gate of
    # the served regions (ops/dsa.md has the rule and the tables); every other bucket keeps the XLA ops. Empty: none.
    dsa_cp_combine_buckets: tuple = ()
    # glm-agentx-uc-c64 plan 6 (C32 plan 49): 1 = the verify iteration's LM head passes (the verify's and the k MTP draft
    # passes') run vocab-parallel over the pool's 32 ranks instead of the TP group's 8 (EngineConfig.lm_head_vp ->
    # `spec_vp`): the same ids. At MTP k = 1 and 3 on a token arena; startup self-test `selftest_vp.lm_head_vp_cases`.
    lm_head_vp: int = 0
    # The routed experts' FP8 weight scales (EngineConfig.expert_scales -> `moe.shard_ffn`; /config.expert_scales and
    # /config.dtype report it): "block" = the checkpoint's 128x128 block scales; "channel" = re-encoded once at load to
    # one fp32 scale per output channel (i15-gpu plan 1, the routed_expert_weight_reencoding allowance), run by the
    # per-channel prefill (`moe_fp8_prefill_iprbw`) and decode (`moe_fp8_rows_tkg_m128_pc`) kernels
    expert_scales: str = "block"
    # glm-agentx-uc-c32 plan 38: the routed decode MoE's item-local down projection at 64 < M <= 128 gathered rows
    # (EngineConfig.moe_local -> moe.DECODE_LOCAL; `moe_fp8_loc_nki`): "a" = bitwise the M <= 128 body (each work item's
    # down matmuls and scale-accumulates on its <= 16 rows instead of all M; acc_y's values at the item's rows gathered
    # first, accumulated in the served order, written back); "" = the M <= 128 body. Startup self-test cases
    # moe_m<M>_local check it against that body (selftest.py).
    moe_local: str = ""
    # glm-agentx-uc-c64 plan 7: the prefill MoE partial at 4096 < M <= 8192 gathered rows (4 DP groups x a 2048-row chunk)
    # born BF16 by kernel iprbh, as every M > 8192 already is, in place of ipz on an fp32 partial + one cast
    # (EngineConfig.moe_prefill_m8192_bf16 -> moe.PREFILL_BY_M). One bf16 rounding per expert touch instead of one in all.
    # Startup self-test cases moe_prefill_m8192_bf16 / _bf16_pad check it against the path it replaces.
    moe_prefill_m8192_bf16: bool = False
    # glm-agentx-uc-c32 plan 15: a two-pool P/D deployment (service/pd_router.py): the PROFILES names of its prefill
    # pool's and its decode pool's engine profiles, each one `world`-rank pool (replicas = 2 pools); () = colocated
    pd: tuple[str, ...] = ()
    # plan 15: a pool rank's NUMA placement (pd_roles, Qwen's numa_place convention): pinned to its device's node's CPUs
    # minus `cpu_exclude` (a cpulist kept free for other host work; "" none), memory preferred there
    numa_place: bool = False
    cpu_exclude: str = ""
    # glm-agentx-uc-c32 plan 41: a P/D decode pool's admission rule (pd_sched.DecodeScheduler `admit`): "fifo" (a queued
    # request that fits no group's contiguous arena room holds the queue) | "backfill" (EASY backfilling: that request
    # reserves the group that clears first for it, the requests behind it are seated wherever they fit without moving
    # that clearance later). Scheduling only: no kernel, shape or launch depends on it.
    decode_admit: str = "fifo"
    # plan 15 (plan 19's j57): the dsa_union_t / dsa_union_seg startup self-tests' DEBUG sub-runs (the debug-output
    # instantiations of the union regions and the torch front's): opt-in diagnostics only, off in every profile (their
    # graphs crash or return wrong y on some chips, and pin ~4.1 GiB of scratchpad). Off, plan 30's strict check gates
    # the served region on every profile: the served y against the fp32 reference over the device's own selection,
    # taken from a front-only selection graph (selftest.union_strict_case, UNION_STRICT_TESTS)
    union_debug: bool = False
    # glm-agentx-uc-c64 plan 11: the start-up self-test case of the CP-striped scan prefill with the TP row split and
    # the fused front (the 32,768 bucket; `selftest_scan_cp`). No kernel, shape or launch depends on it.
    scan_cp_selftest: bool = False
    # glm-agentx-uc-c32 plan 42 step 3: a P/D prefill pool's late exchange (worker.serve; LATE_* below); on in the
    # AgentX P/D prefill profile only (`late_exchange()`)
    late_exchange: bool = False
    # glm-agentx-uc-c64 plan 10: a P/D prefill pool's host-tier copies (spills, reloads) run on each rank's helper thread
    # beside its prefill steps (pd_sched.PrefillScheduler `host_waves`, host_tier.HostTier); off: on the main thread,
    # before the step (Engine.run_ops). The bytes, the tier and every decision of the prefix cache are the same.
    host_threads: bool = False
    # c64 plan 10: the least HBM (GiB) a rank may have free after warm-up: measured and logged on every rank at start-up,
    # and a pool with a rank below it does not start (worker.check_free_hbm). None: not read.
    min_free_hbm_gb: float | None = None

    def wave_capacity(self, dp: int, rows: int) -> int:
        """Requests that start a replica's wave at once (held adds >= this release it without the quiet window)."""
        full = dp * rows
        return full if self.concurrency is None else min(full, -(-self.concurrency // self.replicas))


PROFILES = {
    "R1": Profile("R1", None, DECODE_BUCKETS, None, spec_rows=(16, 32)),
    # glm-8k1k-c1 plan 4: the one request on the latency layout (its one-row decode bucket, MTP k = 3 there: AL 3.00 on
    # glm-8k1k-c1-mtp; the cross-half prefill of a two-chunk prompt, `EngineConfig.prefill_xhalf`), 3 request slots per
    # prefill group, the 4096-row chunk
    "C1": Profile("C1", 1, (1,), 1, replicas=1, world=64, slots=3, mtp_k=3, chunk=4096, decode_layout="l64"),
    "C2": Profile("C2", 2, (8,), 1),
    "C4": Profile("C4", 4, (8,), 1),
    # c8-mtp-r1 plan 2 / c16-mtp-r1 plan 2: MTP k = 3 (AL 3.00) in the 8-row verify bucket: 1 (C8) / 2 (C16) requests x
    # 4 verify rows per DP group (routed MoE M 32, block-scaled), quad KDA chain, 3 chained drafts, device prefix
    # acceptance; 350.3 / 605.1 tok/s/chip (4b2aa1c2 / 5eb50b7b). k = 3's verify rows sit on other owner ranks than
    # k = 1's (order-sensitive world RS sums), so passkey isolation may slip one digit (c8-mtp j4: 62 / 64 placement
    # cells): the r1 contracts accept the own key or a one-digit slip of it, never another request's key (as C32).
    "C8": Profile("C8", 8, (8,), 1, spec_rows=(8,), mtp_k=3),
    "C16": Profile("C16", 16, (8,), 2, spec_rows=(8,), mtp_k=3),
    # c32r1 plan 2: MTP k = 3 on the c16-mtp-r1 k-generic path: 4 requests x 4 verify rows = 16 per DP group (routed
    # MoE M 64, block-scaled), quad KDA chain, 3 chained drafts, device prefix acceptance
    "C32": Profile("C32", 32, (8,), 4, spec_rows=(16,), mtp_k=3),
    "C64": Profile("C64", 64, (8,), 8),
    # glm-8k1k-i15-gpu-mtp (1,351.8 tok/s/chip, b023585e / j21): MTP k = 1, 16 requests x 2 verify rows per DP group,
    # routed experts per output channel. That task launched R1, whose cap probe gave row cap 16 (C 128); here C128 pins
    # it and carries the per-channel experts. R1 keeps block scales: it is also the C 64 service (row cap 8), whose
    # contract allows only the checkpoint's block-scaled FP8 weights (c64-mtp plan 1). The per-channel re-encode (about
    # 2.4% RMS weight change against the block scales) is allowed for 8k1k C128 by the operator ruling of 2026-12-10.
    "C128":Profile("C128", 128, (8, 16), 16, spec_rows=(16, 32), expert_scales="channel"),
}

# AgentX stage 0 (design study 001; tasks glm-agentx-c1 / glm-agentx-c22): contexts up to 262,144 tokens on the 2 x 32
# layout (TP8 x DP4 per replica, EP32 MoE), MTP k = 3 (4 requests x 4 verify rows = 16 per DP group, the C32 path), no
# prefix reuse. Per DP group 4 request slots (+ scratch 0) and one DSA token arena of AGENTX_ARENA_TOKENS per layer and
# rank (13.1 KB per token over the 12 DSA layers: one 262,144-token request plus slack); prefill chunks of 2048 rows
# (study: the [T, C / 4] pool mask stays <= 128 MiB at 256k); the verify reads a coarser context ladder than prefill
# (each verify bucket loads its own decode-block / MTP NEFFs).
AGENTX_CMAX = 262144
AGENTX_CHUNK = 2048
# j14: with the 12-bucket prefill ladder and 6 verify buckets the 12th prefill DSA NEFF (2048 x 262144) failed to load
# (HBM). The prefill attention follows the chunk's real start (runtime trip count), so a bucket only sets the indexer
# front's width; the decode layer costs 4.3 / 5.7 ms at 135k / 256k (j12): coarse ladders cost little.
# AgentX stage 1b (j23): the 8192 bucket is gone: its 2048-row prefill step cost the 32768 bucket's (759 vs 760 ms), and
# its NEFFs' HBM is needed by the small prefill buckets (free HBM 0.39-0.47 GiB with 512 rows at every bucket >= 32k)
AGENTX_CONTEXT_BUCKETS = (32768, 65536, 131072, 196608, 262144)
AGENTX_SPEC_BUCKETS = (32768, 131072, 262144)
# AgentX stage 1b (j24): 130 pages, the least that holds one 262,144-token request (+ the scratch page): 29 MB per rank
# back for the 512-row prefill NEFFs (free HBM 0.406-0.422 GiB with them at 131 pages and 6 snapshot slots)
# AgentX stage 3a (plan 2 of glm-agentx-c22): the arena striped over the TP group. The arena tokens are then each
# rank's PHYSICAL stripe; a DP group addresses 8 x as many (104 pages: 1,703,936 logical tokens per group, 6.4 x the
# replicated 266,240, in 2.71 GB per rank instead of 3.47: 0.76 GB back for the prefill's transient context gather,
# 268 MB + its logical-order copy at the 262,144 bucket)
AGENTX_ARENA_CP = 8
AGENTX_ARENA_TOKENS = 104 * 2048
# AgentX stage 1: KDA snapshot slots per DP group (18.4 MB each per rank: j19 left 0.84-0.92 GiB free)
# j24: 3 (was 6) on the replicated arena (~2 sessions at 135k per group, so 3 slots rarely bound). Plan 4 of
# glm-agentx-c22: 12. On the CP-8 arena (1.7M logical tokens per group, ~82% idle at j25) the 3 slots were the
# retention cap (entries 3 and snap_free 0 in every group, 162 / 214 snapshot evictions per replica, cache read 79.7%);
# 9 more slots cost 166 MB per rank
AGENTX_KDA_SNAPS = 12
# AgentX stage 1b: small prefill buckets (rows per DP group) for short suffixes / prompt tails at long contexts
AGENTX_SMALL_PREFILL = (512,)  # j23: 256 rows (M 1024 gathered) would route the MoE to dense_local (not this layout)
# j24: the 512-row NEFFs cost ~0.3 GiB per rank, ~16 MB of it per context bucket: from 131k (where a 2048-row step costs
# 1.16-1.56 s) the cheapest set that keeps the gain
AGENTX_SMALL_FROM_CTX = 131072
# glm-agentx-c22 plan 5: AGENTX_C22 coalesces prefill chunks of >= 2 DP groups, holding a lone chunk up to 8 decode
# iterations; AGENTX_C1: off
AGENTX_C22_COALESCE = (2, 8)
_AGENTX = dict(decode_buckets=(8,), rows_per_group=4, slots=5, mtp_k=3, cmax=AGENTX_CMAX, chunk=AGENTX_CHUNK,
               context_buckets=AGENTX_CONTEXT_BUCKETS, spec_context_buckets=AGENTX_SPEC_BUCKETS,
               arena_tokens=AGENTX_ARENA_TOKENS, arena_cp=AGENTX_ARENA_CP, continuous=True, warmup_stall_s=3600.0,
               greedy_default=True, long_chunk=1024, long_from=196608, kda_snaps=AGENTX_KDA_SNAPS,
               small_prefill=AGENTX_SMALL_PREFILL, small_from_ctx=AGENTX_SMALL_FROM_CTX)
PROFILES["AGENTX_C22"] = Profile("AGENTX_C22", 22, spec_rows=(16,), coalesce=AGENTX_C22_COALESCE, **_AGENTX)
# AGENTX_C1 (one request): the 8-row verify bucket beside 16, its solo form (spec_solo), decode priority and the fused
# CP decode site (dsa_cp_fuse 2)
PROFILES["AGENTX_C1"] = Profile("AGENTX_C1", 1, spec_rows=(8, 16), spec_solo=True, decode_priority=True,
                                dsa_cp_fuse=2, **_AGENTX)
# AgentX stage 3a (operator scope change 2026-11-28): the uncapped corpus (prompts up to ~336k, mean ~219k) with
# max_context 1,048,576. Only the CP-striped arena holds it (13.1 KB per token replicated = 13.7 GB per rank for one
# 1M session; striped 1.7 GB): 104 physical pages per rank = 1,703,936 logical tokens per DP group. Prefill above
# 262,144 tokens of context runs its attention per 131,072-token segment (dsa.CP_SEG_TOKENS); the 1024-row long chunk
# past 196,608 runs at its own bucket (EngineConfig.long_chunk_bucketed).
AGENTX_UC_CMAX = 1048576
AGENTX_UC_ARENA_CP = 8  # its stripe width (the attention TP group: 8 now)
# j21 (71df1cf0): with 9 prefill buckets (17 shapes, 1024 rows to the 1M bucket) and spec buckets to 1M, the third
# prefill NEFF (after 1024 x 1M and 512 x 1M ran) failed to load (HBM, NRT_RESOURCE): past 262,144 the chunk is 512
# rows (one shape per bucket: no small-bucket family there), no 786,432 bucket, the 393,216 verify bucket (the corpus
# reaches ~336k) instead of 524,288, and 96 physical arena pages (1,572,864 logical tokens per group)
AGENTX_UC_CONTEXT_BUCKETS = (32768, 65536, 131072, 196608, 262144, 393216, 524288, 1048576)
AGENTX_UC_SPEC_BUCKETS = (32768, 131072, 262144, 393216, 1048576)
# uc bring-up: 90 physical pages (was 96; 1,474,560 logical tokens per group, still > one 1,048,576 session): the 6
# pages (~160 MB per rank) pay for 5 more KDA snapshot slots (5 x 18.4 MB) with margin (j3 min free HBM 0.656 GiB)
AGENTX_UC_ARENA_TOKENS = 90 * 2048
# the uncapped profiles' own KDA snapshot slots per DP group, so their HBM is traded apart from AGENTX_C22's (3 until
# their ladder loads)
AGENTX_UC_KDA_SNAPS = 8  # uc bring-up: 8 (was 3), paid by 6 arena pages
# glm-agentx-uc-c32 plan 2: evicted prefix entries (>= 16k tokens) spill to host DRAM (pages + KDA snapshot) and reload
# on a hit instead of re-prefilling (prefix_cache.py "Host tier"): 8 GiB per rank (512 GiB for 64 ranks of the 2 TB
# host; ~5.2M logical tokens per DP group). The CPU replay of j5's requests: cache read 83.7% -> 91.3%.
AGENTX_UC_HOST_TIER_GB = 8.0
# glm-agentx-uc-c32 plan 3: AGENTX_UC_C32 coalesces prefill chunks across DP groups (glm-agentx-c22 plan 5's
# mechanism); AGENTX_UC_C1 (one lane): off. glm-uc32-r1 plan 3: all 4 groups, holding a chunk up to 64 decode iterations
# (was (3, 8)). A deep step costs about the same with 1 busy group as with 4 (check j7: 512 x 1M 2013 ms with 4, ~1966
# alone), and at (3, 8) the window's prefill steps carried 2.40 busy groups of 4 (idle groups 31.9% of busy time). The
# calibration-001 replay (agentx-uc, seeds 42-49): 3.43 groups per step, +26.7% tok/s/chip paired; the hold's plateau
# is H 48-128 (~4-5 s of verify iterations, about the corpus's p50 think time), G 3 tops out at +13.9%.
# glm-agentx-uc-c32 integration plan 7: H 32, the hold of the final runs (the lead's choice, which the calibration-003
# replay confirms; was (4, 64)). AGENTX_UC_C16 keeps (3, 8).
AGENTX_UC_C32_COALESCE = (4, 32)
_AGENTX_UC = dict(decode_buckets=(8,), rows_per_group=4, slots=5, mtp_k=3, cmax=AGENTX_UC_CMAX, chunk=AGENTX_CHUNK,
                  context_buckets=AGENTX_UC_CONTEXT_BUCKETS, spec_context_buckets=AGENTX_UC_SPEC_BUCKETS,
                  arena_tokens=AGENTX_UC_ARENA_TOKENS, arena_cp=AGENTX_UC_ARENA_CP, continuous=True,
                  warmup_stall_s=3600.0, greedy_default=True, long_chunk=1024, long_from=196608, long_bucketed=True,
                  huge_chunk=512, huge_from=262144, kda_snaps=AGENTX_UC_KDA_SNAPS, small_prefill=AGENTX_SMALL_PREFILL,
                  small_from_ctx=AGENTX_SMALL_FROM_CTX, host_tier_gb=AGENTX_UC_HOST_TIER_GB)
PROFILES["AGENTX_UC_C32"] = Profile("AGENTX_UC_C32", 32, spec_rows=(16,), coalesce=AGENTX_UC_C32_COALESCE,
                                    **_AGENTX_UC)
# AGENTX_UC_C16 (the operator's full-hour C16 run): AGENTX_UC_C32's layout, buckets and verify rows (so the same warm-up
# shapes and NEFFs) at bench_concurrency 16, 2 requests per DP group on average (the row cap stays 4; a wave is 8 per
# replica). Coalescing holds a chunk for 3 busy groups up to 8 decode iterations: C32's (4, 64) (since integration
# plan 7 (4, 32)) waits for a 4th group that half as many lanes rarely supply. The calibration-001 replay (agentx-uc
# --lanes 16, 3600 s, seeds 42-49, paired against (4, 64)): (3, 8) +2.1% tok/s/chip (6 of 8 seeds) at half the TTFT
# (p50 21 s vs 41 s), (2, 8) -5.9%, none -12.1%; (4, 64) keeps the better interactivity (P90 21.8 vs 8.1 tok/s/user).
AGENTX_UC_C16_COALESCE = (3, 8)
PROFILES["AGENTX_UC_C16"] = Profile("AGENTX_UC_C16", 16, spec_rows=(16,), coalesce=AGENTX_UC_C16_COALESCE,
                                    **_AGENTX_UC)
# AGENTX_UC_C1 (one request): the 8-row verify bucket beside 16, its solo form (spec_solo) and the fused CP decode
# site (dsa_cp_fuse 2)
PROFILES["AGENTX_UC_C1"] = Profile("AGENTX_UC_C1", 1, spec_rows=(8, 16), spec_solo=True, dsa_cp_fuse=2, **_AGENTX_UC)
# glm-agentx-uc-c32 plan 10: the prefill-only replica of an 8P:8D P/D layout of AGENTX_UC_C32 (decode_layout
# "pd_prefill", EngineConfig.pd_prefill): one 32-rank replica (TP8 x DP4, EP32, the CP-8 arena: the decode replica's
# rank t holds the same stripe) that prefills every lane's prompts and never decodes: no decode buckets, no MoE decode
# copy slots (3.19 GB per rank), no verify KDA ring; the MTP layer's caches are filled per chunk (MTP k 3, the decode
# replica's). Every chunk runs 2048 rows at every depth (j31: 512 / 1024-row steps past 196k cost 203-516 us per row
# against 122-148 at 2048; their cut was a colocated limit, decode-resident HBM and decode stalls), the 512-row bucket
# for tails from 131k; each DP group serves its pending prefills shortest-remaining-first (scheduler.py) over 8 request
# slots; 16 KDA snapshot slots per group. The arena stays at 90 pages until a device probe measures the HBM the layout
# frees (bench/pd_prefill_probe.py). Workload dependence: the 32 lanes' prefixes on one replica (concurrency 32).
AGENTX_UC_PD_PREFILL_SLOTS = 9  # 8 request slots per DP group + scratch 0
AGENTX_UC_PD_PREFILL_KDA_SNAPS = 16
PROFILES["AGENTX_UC_PD_PREFILL"] = Profile(
    "AGENTX_UC_PD_PREFILL", 32, (), AGENTX_UC_PD_PREFILL_SLOTS - 1, replicas=1, slots=AGENTX_UC_PD_PREFILL_SLOTS,
    decode_layout="pd_prefill", spec_rows=(16,), mtp_k=3, cmax=AGENTX_UC_CMAX, chunk=AGENTX_CHUNK,
    context_buckets=AGENTX_UC_CONTEXT_BUCKETS, spec_context_buckets=AGENTX_UC_SPEC_BUCKETS,
    arena_tokens=AGENTX_UC_ARENA_TOKENS, arena_cp=AGENTX_UC_ARENA_CP, continuous=True, warmup_stall_s=3600.0,
    greedy_default=True, kda_snaps=AGENTX_UC_PD_PREFILL_KDA_SNAPS, small_prefill=AGENTX_SMALL_PREFILL,
    small_from_ctx=AGENTX_SMALL_FROM_CTX, host_tier_gb=AGENTX_UC_HOST_TIER_GB, late_exchange=True)
# glm-agentx-uc-c32 plan 11: AGENTX_UC_C32_D, the P/D design's decode-only replica (decode_layout "pd_decode"; one
# 32-rank replica, TP8 x DP4 x EP32 as AGENTX_UC_C32's): up to 8 requests per DP group (slots 9) in the 16 / 24 /
# 32-row MTP k = 3 verify buckets (routed MoE M 64 / 96 / 128; plan 34: M 96 runs natively on the M 128 kernel's
# split structure, moe.kernel_rows), over an 8-bucket 131,072-token step verify ladder (a step's cost follows its
# bucket, not the corpus's deepest context: ~1.4 us per row per 1k tokens of bucket); no KDA snapshot pool and no host
# tier (prefix reuse lives on the prefill replicas), the 90-page arena. Its warm shapes and startup self-tests are the
# verify path's only (`warm_shapes`, selftest.pd_decode_case). The bucket ladder is a workload-shape choice (AgentX
# C32's decoders sit at 131k-1M of context), not a property of the model.
AGENTX_UC_D_SPEC_ROWS = (16, 24, 32)
AGENTX_UC_D_SPEC_BUCKETS = tuple(131072 * i for i in range(1, 9))  # 131,072 .. 1,048,576
AGENTX_UC_D_SLOTS = 9  # 8 request slots per DP group + scratch slot 0
PROFILES["AGENTX_UC_C32_D"] = Profile(
    "AGENTX_UC_C32_D", 32, spec_rows=AGENTX_UC_D_SPEC_ROWS, decode_layout="pd_decode", replicas=1,
    **dict(_AGENTX_UC, rows_per_group=AGENTX_UC_D_SLOTS - 1, slots=AGENTX_UC_D_SLOTS,
           spec_context_buckets=AGENTX_UC_D_SPEC_BUCKETS, kda_snaps=0, host_tier_gb=0.0))

# Single Trainium2 chip (trn2.3xlarge, 4 LNC2 cores / 96 GB HBM) dev bring-up profile:
# 1 replica x 4 ranks (tp=2, dp=2, ep=4) exercising real CP-2 striped DSA token arena,
# page-aligned KDA snapshot prefix cache, host-DRAM spill tier, prefill coalescing, and
# MTP k=1 speculative decoding (use truncated layers on 1 chip).
PROFILES["TRN2_1CHIP"] = Profile(
    "TRN2_1CHIP",
    concurrency=8,
    decode_buckets=(4, 8),
    rows_per_group=4,
    replicas=1,
    world=4,
    tp=2,
    slots=5,
    spec_rows=(8,),
    mtp_k=1,
    cmax=16384,
    chunk=2048,
    context_buckets=(2048, 4096, 8192, 16384),
    spec_context_buckets=(4096, 8192, 16384),
    arena_tokens=16 * 2048,
    arena_cp=2,
    continuous=True,
    greedy_default=True,
    kda_snaps=4,
    host_tier_gb=1.0,
    coalesce=(2, 4),
)
# glm-agentx-uc-c32 plan 15 (stage 3, integration B: calibration-005's rung B, pd8_10_11_12_c24): AGENTX_UC_C32 is the
# 8P:8D deployment (service/pd_router.py). One frontend, two 32-rank pools (TP8 x DP4 x EP32 each): the prefill pool
# prefills prompt[:L - 2] (the prefix cache, its host tier and the snapshots live there) and streams each request's
# arena pages, indexer rings and KDA state through host shared memory (pd_xfer.py) to a decode pool group, which
# verifies the prompt-tail pair in its first MTP iteration (the colocated numerics) and streams every token. Pool cores:
# pd_roles.PD_CHIPS (P on chips 0-7, D on 8-15); each rank on its device's NUMA node (numa_place).
# P = plan 10's prefill-only replica with the arena at 156 pages (j40's 2.156 GiB free at 90, its 0.5 GiB margin);
# D = plan 11's decode-only replica with the verify rows capped at 16 | 24, i.e. 6 requests per DP group.
# The deployment's own fields stay the colocated replica's (/config's layout; AGENTX_UC_C32_COLO is that replica).
AGENTX_UC_PD_P_ARENA_PAGES = 156
AGENTX_UC_PD_D_SEATS = 6
# glm-agentx-uc-c32 plan 44: P's host tier is ONE budget over the pool's 32 ranks, 512 GiB (the colocated profile's
# total: 8 GiB per rank x 64 ranks), its LRU over every DP group, each group capped at 32 GiB per rank (Profile
# host_pool_gb; prefix_cache.py "Pool-wide budget"). With 8 GiB per rank and group (256 GiB for the pool), D1's j95
# filled three of the four groups ([7.53, 8.48, 8.39, 2.27] GB per rank; 64 drops) while sessions spread unevenly over
# them, and two idle ~100k-token sessions came back fully cold (TTFT 31.9 s, 50.1 s). The calibration-007 replay of
# this option on an E2-like arm (plan 41's backfill + E2's decode parts as their frozen step deltas; seed 42 v0-v3 +
# seeds 43-49, paired against the per-group 8 GiB rule): +1.54 +- 0.40% tok/s/chip (median +1.67%, 8/11 up, none
# down), host drops 4-80 -> 0-5 per run; on D1's FIFO decode admission it loses (-0.84%: freed prefill becomes decode
# convoys), so it rides plan 41 and E2's decode parts. GLM_HOST_TIER_GB=8 restores the per-group 8 GiB rule (the pool
# then never binds). Scheduling only: no kernel, shape or launch depends on it.
AGENTX_UC_PD_P_HOST_POOL_GB = 512.0
AGENTX_UC_PD_P_HOST_CAP_GB = 32.0
PROFILES["AGENTX_UC_C32_PD_P"] = replace(PROFILES["AGENTX_UC_PD_PREFILL"], name="AGENTX_UC_C32_PD_P", numa_place=True,
                                         arena_tokens=AGENTX_UC_PD_P_ARENA_PAGES * 2048,
                                         host_tier_gb=AGENTX_UC_PD_P_HOST_CAP_GB,
                                         host_pool_gb=AGENTX_UC_PD_P_HOST_POOL_GB)
# glm-agentx-uc-c32 plan 9 step 3: D's 16- and 24-row verify sites (4 / 6 requests x 4 rows) run the fused CP decode
# site with the indexer scores in the select kernel (level 2) from Pl 8192 (the 262,144 bucket) up; j61: the
# colocated 16-row step at 1M 75.6 -> 62.6 ms. Only D: the P pool, the C1 profiles and the plain-decode sites stay as
# they were.
# glm-agentx-uc-c32 plan 40 step 2: level 3, those sites as ONE NKI program each (dsa_cp_site_nki: the candidates' TP
# all-gather in the kernel, the request groups pipelined), bitwise level 2; level 0 below Pl 8192 as before.
AGENTX_UC_PD_D_CP_FUSE = 3
AGENTX_UC_PD_D_CP_FUSE_ROWS = (16, 24)
# glm-agentx-uc-c32 plan 41: D's admission backfills (Profile.decode_admit). D1's FIFO (j95) let a ~700k-token turn,
# which needs 43-44 of a group's 89 free stripes contiguous, hold every request behind it until some group drained such
# a hole: first-token convoys. The calibration-007 replay of the served rule (sim d_admit "backfill"; seed 42 v0-v3 +
# seeds 43-49, paired against D1's FIFO): +1.85 +- 0.39% tok/s/chip (median +1.92%, 11/11 up), TTFT p90 14.3 -> 13.1 s,
# the deep (> 500k) turns' longest decode-queue wait in the window 21.9 -> 12.2 s (medians over the samples).
AGENTX_UC_PD_D_ADMIT = "backfill"
# glm-agentx-uc-c32 plan 38: D's 24-row verify (M 96 gathered rows: 4 DP groups x 6 requests x 4 rows; the MTP layer's
# draft passes too) runs the routed MoE's item-local down projection, form "a" (bitwise the M <= 128 body: startup
# self-test cases moe_m96_local / moe_m128_local); the 16-row verify (M 64) keeps the served M <= 64 kernel. Only D.
AGENTX_UC_PD_D_MOE_LOCAL = "a"
PROFILES["AGENTX_UC_C32_PD_D"] = replace(PROFILES["AGENTX_UC_C32_D"], name="AGENTX_UC_C32_PD_D", numa_place=True,
                                         spec_rows=(16, 24), rows_per_group=AGENTX_UC_PD_D_SEATS,
                                         slots=AGENTX_UC_PD_D_SEATS + 1, dsa_cp_fuse=AGENTX_UC_PD_D_CP_FUSE,
                                         dsa_cp_fuse_rows=AGENTX_UC_PD_D_CP_FUSE_ROWS,
                                         decode_admit=AGENTX_UC_PD_D_ADMIT, moe_local=AGENTX_UC_PD_D_MOE_LOCAL)
PROFILES["AGENTX_UC_C32_COLO"] = replace(PROFILES["AGENTX_UC_C32"], name="AGENTX_UC_C32_COLO")
PROFILES["AGENTX_UC_C32"] = replace(PROFILES["AGENTX_UC_C32"], pd=("AGENTX_UC_C32_PD_P", "AGENTX_UC_C32_PD_D"))
# glm-agentx-uc-c64 plan 2: C64's own prefill pool, C32's with a larger host tier (C32: 512 GiB, 32 per rank as each
# group's cap). Simulated at C64
# (cal-008, 8 paired samples): the 512 GiB tier is full for the whole window; 1,024 GiB +3.14 +- 0.72% tok/s/chip.
# Scheduling only: no kernel, shape or graph depends on it. (The pool's prefill MoE kernel is its own: plan 7.)
# Plan 10: its host-tier copies run on the ranks' helper threads (host_threads), and it runs no late exchange (j3: no frame
# in 7,641 of them).
# Host memory, plan 17: 1,024 GiB did not fit. j26 (this tier at 1,024) was down to 114 GiB MemAvailable, page cache mostly
# reclaimed, when the host stopped responding. The test of the full tier (j29, bench/host_tier_full.py) had 1,406 at ready:
# less 768, what the ranks keep (below) and ~30 for the client, ~585 stays available. Not measured yet with host_buffers.
# - A budget per NUMA node, half each: DP groups 0-1 run on node 1, 2-3 on node 0, and with the pool budget alone two
#   groups could hold all of it (j3's split: 57 / 43%). A group's cap is its node's budget.
# - Each rank also keeps up to HOST_KEEP_GB of freed tier memory (24 GiB on the host); both checks count it. The rest goes
#   back to the host as entries are dropped (host_buffers.py; before it, a rank stayed at its group's largest share: j29).
# - Reserves: j26 had 1,300 at rank 0's check and ~1,088 at ready. 400 after the self-test (~212 for the rest of the
#   start-up, + the ready line's); 200 at ready.
# The size is the next line alone: the node budgets, the cap, both checks and the device test follow from it.
AGENTX_UC_C64_PD_P_HOST_POOL_GB = 768.0
AGENTX_UC_C64_PD_P_HOST_NODE_GB = AGENTX_UC_C64_PD_P_HOST_POOL_GB / 2
AGENTX_UC_C64_PD_P_HOST_CAP_GB = AGENTX_UC_C64_PD_P_HOST_NODE_GB / 8  # (TP 8: per rank)
AGENTX_UC_C64_PD_P_HOST_RESERVE_GB = 400.0
AGENTX_UC_C64_PD_P_HOST_READY_GB = 200.0
PROFILES["AGENTX_UC_C64_PD_P"] = replace(PROFILES["AGENTX_UC_C32_PD_P"], name="AGENTX_UC_C64_PD_P",
                                         host_tier_gb=AGENTX_UC_C64_PD_P_HOST_CAP_GB,
                                         host_pool_gb=AGENTX_UC_C64_PD_P_HOST_POOL_GB,
                                         host_node_gb=AGENTX_UC_C64_PD_P_HOST_NODE_GB,
                                         host_reserve_gb=AGENTX_UC_C64_PD_P_HOST_RESERVE_GB,
                                         host_ready_gb=AGENTX_UC_C64_PD_P_HOST_READY_GB,
                                         moe_prefill_m8192_bf16=True,  # plan 7
                                         scan_cp_selftest=True,  # plan 11
                                         host_threads=True, late_exchange=False, min_free_hbm_gb=0.5)  # plan 10
# glm-agentx-uc-c64 plan 5: C64's decode pool = C32's (AGENTX_UC_C32_PD_D) with its CP decode sites at level 4 (C32
# plan 53: dsa_cp_site_r2_nki.cp_site_cc_r2_tkg, level 3's program re-pipelined; o bitwise level 3's, start-up self-test
# cases dsa_cp_site_r2_b<B>_<C>) and the combine behind them as one NKI program (C32 plan 56:
# dsa_cp_combine_nki.cp_combine_tkg; bitwise the XLA ops, cases dsa_cp_combine_b<B>_l<level>). The combine runs only at
# the (verify rows, context bucket) pairs that passed the CPU compile gate of the served regions (no NCC code, no
# kernel spill, perf-sim's verify iteration not slower than the XLA ops'); the others keep the XLA ops (ops/dsa.md).
# Plan 6: + the vocab-parallel LM head (Profile.lm_head_vp; the same ids).
AGENTX_UC_C64_PD_D_CP_FUSE = 4
AGENTX_UC_C64_PD_D_CP_COMBINE_BUCKETS = ((16, 131072), (16, 262144), (16, 393216), (16, 524288),
                                         (16, 655360), (16, 917504), (16, 1048576),
                                         (24, 131072), (24, 393216), (24, 524288), (24, 655360),
                                         (24, 786432), (24, 917504), (24, 1048576))
PROFILES["AGENTX_UC_C64_PD_D"] = replace(PROFILES["AGENTX_UC_C32_PD_D"], name="AGENTX_UC_C64_PD_D",
                                         dsa_cp_fuse=AGENTX_UC_C64_PD_D_CP_FUSE, dsa_cp_combine="nki",
                                         dsa_cp_combine_buckets=AGENTX_UC_C64_PD_D_CP_COMBINE_BUCKETS,
                                         lm_head_vp=1)  # plan 6
# glm-agentx-uc-c64: AGENTX_UC_C32's deployment at bench_concurrency 64, on a prefill and a decode pool of its own (each
# C32's layout and warm shapes). The pools seat 32 prefills (8 per DP group) and 24 decodes (6 per DP group); the other
# lanes' requests wait in the pools' queues, which have no timeout. MTP k 3: more tok/s per user than AGENTX_UC_C64_K1 and
# AGENTX_UC_C64 below, fewer tok/s per chip (simulated, plans 13 and 14).
PROFILES["AGENTX_UC_C64_K3"] = replace(PROFILES["AGENTX_UC_C32"], name="AGENTX_UC_C64_K3", concurrency=64,
                                       pd=("AGENTX_UC_C64_PD_P", "AGENTX_UC_C64_PD_D"))
# AGENTX_UC_C64_K1 (plans 1 and 13; the task's profile before plan 14): AGENTX_UC_C64_K3 at MTP k 1, 12 decode seats per DP
# group (48 for the pool) in the same 16 / 24 verify rows (8 / 12 requests of 2 rows; the same M 64 / 96 routed MoE).
# Both pools are AGENTX_UC_C64_K3's own (`replace`), so whatever its pools gain is theirs too (plan 2's host tier and its
# reserve, plan 6's lm_head_vp, plan 7's prefill MoE); the fields below are k 1's.
# - The pools' k must agree (pd_router), and GLM_MTP is one value per deployment (`apply_profile_mtp`).
# - D's arena: 150 pages per rank (j5: 1.438 GiB free with it, at site level 2, without import traffic). A
#   rank with less than 0.5 GiB free after warm-up stops the start (plan 10's probe; the hand-off staging is allocated).
# - The NKI combine: at every (rows, bucket): each passed the compile gate on k 1's own regions (no NCC code, no kernel
#   spill, perf-sim over the verify iteration not slower than with the XLA combine; ops/dsa.md has the table).
# - P's host tier: AGENTX_UC_C64_PD_P's (plan 17).
AGENTX_UC_C64_K1_SEATS = 12
AGENTX_UC_C64_K1_ARENA_PAGES = 150
AGENTX_UC_C64_K1_CP_COMBINE_BUCKETS = tuple((B, 131072 * i) for B in (16, 24) for i in range(1, 9))
K1_PROFILES = ("AGENTX_UC_C64_K1", "AGENTX_UC_C64_K1_PD_P", "AGENTX_UC_C64_K1_PD_D")
PROFILES[K1_PROFILES[1]] = replace(PROFILES[PROFILES["AGENTX_UC_C64_K3"].pd[0]], name=K1_PROFILES[1], mtp_k=1)
PROFILES[K1_PROFILES[2]] = replace(PROFILES[PROFILES["AGENTX_UC_C64_K3"].pd[1]], name=K1_PROFILES[2], mtp_k=1,
                                   rows_per_group=AGENTX_UC_C64_K1_SEATS, slots=AGENTX_UC_C64_K1_SEATS + 1,
                                   arena_tokens=AGENTX_UC_C64_K1_ARENA_PAGES * 2048,
                                   dsa_cp_combine_buckets=AGENTX_UC_C64_K1_CP_COMBINE_BUCKETS, min_free_hbm_gb=0.5)
PROFILES[K1_PROFILES[0]] = replace(PROFILES["AGENTX_UC_C64_K3"], name=K1_PROFILES[0], mtp_k=1, pd=K1_PROFILES[1:])
# AGENTX_UC_C64, the profile the task serves (plan 14): AGENTX_UC_C64_K3 at MTP k 2 (3 verify rows per request), 8 decode
# seats per DP group (32 for the pool) in 24 verify rows. As at k 1, both pools are AGENTX_UC_C64_K3's own; the fields
# below are k 2's.
# - 24 rows only: 16 is not a multiple of 3 rows, and 12 rows do not fit the first region (it reduce-scatters the verify
#   rows over TP 8). Fewer live requests run the 24-row iteration with dead rows.
# - D's arena: 130 pages per rank (k 1's 150 hold 12 seats). KDA slots: 9 + 8 x 2 = 25, as at k 1 and k 3.
# - The NKI combine: at every bucket (each passed the compile gate on k 2's own regions: ops/dsa.md).
AGENTX_UC_C64_K2_SEATS = 8
AGENTX_UC_C64_K2_ARENA_PAGES = 130
AGENTX_UC_C64_K2_CP_COMBINE_BUCKETS = tuple((24, 131072 * i) for i in range(1, 9))
K2_PROFILES = ("AGENTX_UC_C64", "AGENTX_UC_C64_K2_PD_P", "AGENTX_UC_C64_K2_PD_D")
PROFILES[K2_PROFILES[1]] = replace(PROFILES[K1_PROFILES[1]], name=K2_PROFILES[1], mtp_k=2)
PROFILES[K2_PROFILES[2]] = replace(PROFILES[PROFILES["AGENTX_UC_C64_K3"].pd[1]], name=K2_PROFILES[2], mtp_k=2,
                                   spec_rows=(24,), dsa_cp_fuse_rows=(24,), rows_per_group=AGENTX_UC_C64_K2_SEATS,
                                   slots=AGENTX_UC_C64_K2_SEATS + 1,
                                   arena_tokens=AGENTX_UC_C64_K2_ARENA_PAGES * 2048,
                                   dsa_cp_combine_buckets=AGENTX_UC_C64_K2_CP_COMBINE_BUCKETS, min_free_hbm_gb=0.5)
PROFILES[K2_PROFILES[0]] = replace(PROFILES["AGENTX_UC_C64_K3"], name=K2_PROFILES[0], mtp_k=2, pd=K2_PROFILES[1:])
PD_ROLES = ("prefill", "decode")  # the pools of a Profile.pd deployment, in order (pool k on the k-th 32 cores' chips)
PROFILE_ENV = "GLM_PROFILE"  # set by the frontend from `--profile` for its rank processes


def profile(name: str | None = None) -> Profile:
    """The named profile, else this process's (GLM_PROFILE, set by the frontend; default R1)."""
    return PROFILES[name or os.environ.get(PROFILE_ENV) or PROFILE]


# glm-agentx-uc-c32 plan 42 step 3: the P/D prefill pool's late exchange (worker.serve, worker.Leader.late_events). A
# busy leader reads its link once per step, right after the launch, and the frames it gets are applied after that
# step's collect: a frame arriving during step n waits for step n + 1's exchange and is planned into step n + 2. Every
# rank of the prefill pool runs a second exchange before collect (the branch: the pool's role and profile and a step
# in flight, the same on every rank); the leader times it at launch + LATE_FRAC x the running-average step time of the
# step's key (its shape and whether it runs prefix-cache ops), so a frame that arrived before then is applied after
# step n. Fail-safe (the late exchange delays collect only if it outlasts the device step), all on the leader:
# - no wait and an empty batch while the key has fewer than LATE_MIN_STEPS steps or averages under LATE_FLOOR_MS:
#   250 ms, under j95's shortest served prefill step (512 x 131072, 311.6 ms warm; the 14 shapes run 311.6-1,262.3 ms)
#   with 20% to spare; its 25% window still carries 0.92 MB at LATE_NS_PER_BYTE, above the corpus's mean add (219k
#   tokens, ~0.68 MB), and the CPU stub's default 40 ms steps never run it;
# - the read at LATE_FRAC x the shorter of the average and the key's shortest recent step (`lo`, of the last 16);
# - the link's pending bytes taken only if LATE_COST_MS + LATE_NS_PER_BYTE each (the leader's read and decode, the
#   broadcast, every rank's decode) ends LATE_GUARD_MS before launch + lo, and no byte that arrives after that check;
#   otherwise they wait for the next step's exchange, as without the late exchange.
# CPU calibration (task image, 4 capped cores; gloo exchanges of 2-8 ranks): an empty exchange 0.3-0.6 ms (p50), a
# frame 18-21 ns/B at 2 ranks, 20-24 at 4, 26-28 at 8 (worst sample 32): LATE_NS_PER_BYTE is twice the 32-rank estimate.
LATE_FRAC = 0.75
LATE_MIN_STEPS = 3  # a key's steps before its late exchange runs (its shortest step is then not a lone sample)
LATE_FLOOR_MS = 250.0
LATE_GUARD_MS = 5.0
LATE_COST_MS = 2.0
LATE_NS_PER_BYTE = 60.0
LATE_HELD_MS = 1.0  # collect waiting less than this after a late exchange: the device step had ended (link.late.held)


def late_exchange(prof: Profile | None = None) -> bool:
    """Plan 42 step 3: whether this profile's prefill pool runs the late exchange (Profile.late_exchange)."""
    return bool((prof or profile()).late_exchange)


# Decode-protected waves: queued requests wait for an empty replica; a full wave (enough requests to fill every DP
# group up to the row cap) starts at once, otherwise after a quiet window (no arrival for WAVE_QUIET_S after the replica
# emptied or the last arrival) once at least as many are held as the previous wave started with, capped at WAVE_CAP_S
# (long enough that a burst of 8k-token requests is not split while tokenized and a closed loop's last replacement can
# arrive).
WAVE_QUIET_S = float(os.environ.get("GLM_WAVE_QUIET_MS", "100")) / 1e3
WAVE_CAP_S = float(os.environ.get("GLM_WAVE_CAP_MS", "2000")) / 1e3

# Plan 4 (i15): pipelined decode steps. The worker launches decode step n+1 (its tokens gathered on device from step n's
# output: glmflash.neuron.engine.pipeline) before it collects step n, so the device queue does not drain between decode
# steps (~1 ms idle per 16-row step on the synchronous loop, j161). Same regions, same inputs, bitwise the same ids.
# GLM_DECODE_PIPELINE=0 restores the synchronous loop (launch, collect, plan, launch).
DECODE_PIPELINE = os.environ.get("GLM_DECODE_PIPELINE", "1") != "0"

# gpu-mtp plan 4 stage 3 (task glm-8k1k-i15-gpu-mtp, CANDIDATE_CONTRACT "MTP"): MTP k = 1 speculative decode, on by
# default (GLM_MTP=0: plain greedy decode, the base engine). The decode phase of a wave runs one verify iteration per
# launch (engine/spec.py): 2 rows per request (bucket 16 / 32 rows per DP group), device acceptance, the MTP layer's
# draft, one iteration in flight. GLM_MTP_ACCEPT "real" (default; exact greedy acceptance) | "synthetic" (the
# measure: a from deterministic error diffusion to GLM_MTP_AL_TABLE[k]); /config reports mtp_draft_tokens / mtp_al,
# /state.spec the counters.
# c16-mtp plan 1: GLM_MTP=<k> (0: the plain engine; 1, the default: k = 1; 3: the k = 3 verify, chains of 4 rows,
# c8-mtp plan 1's KDA chain kernel and chained drafts)
MTP_K = int(os.environ.get("GLM_MTP", "") or "1")
assert MTP_K in (0, 1, 2, 3), ("GLM_MTP: 0, 1, 2 or 3", MTP_K)


def apply_profile_mtp(name: str) -> int:
    """c16-mtp-r1 plan 2: with GLM_MTP unset, serve the profile's own draft length (Profile.mtp_k): set GLM_MTP for
    the rank processes (they inherit the frontend's environment) and this process's MTP_K. Returns MTP_K."""
    global MTP_K
    if not os.environ.get("GLM_MTP", ""):
        os.environ["GLM_MTP"] = str(PROFILES[name].mtp_k)
    MTP_K = int(os.environ["GLM_MTP"])
    assert MTP_K in (0, 1, 2, 3), ("GLM_MTP: 0, 1, 2 or 3", MTP_K)
    return MTP_K
MTP_ACCEPT = os.environ.get("GLM_MTP_ACCEPT", "") or "real"
MTP_AL_TABLE_DEFAULT = {"1": 1.86, "2": 2.52, "3": 3.0, "4": 3.35, "5": 3.6, "6": 3.79, "7": 3.93, "8": 3.99}
SPEC_ROWS = (16, 32)  # verify rows per DP group (2 x 8 / 16 requests); c64-mtp plan 1: per profile (Profile.spec_rows)
# Stage 3d: the verify iteration's context buckets (a 1024-token ladder over the 8k1k decode contexts 6554..9216; a
# shorter context reads the 7680 bucket, its positions beyond the request masked as in every bucket): 6 compiled spec
# shapes instead of 18, ~0.2 GiB of NEFF code / collective rings per rank less (j18: the warm-up's second 8192-row
# prefill ran out of HBM with all 18 loaded). The cap probe shapes (8704, 9216) are buckets of it.
SPEC_CONTEXT_BUCKETS = (7680, 8704, 9216)


def mtp_al() -> float:
    """The frozen acceptance length of MTP_K (GLM_MTP_AL_TABLE, the evaluator's; else the contract's table)."""
    if not MTP_K:
        return 1.0
    raw = os.environ.get("GLM_MTP_AL_TABLE", "")
    table = json.loads(raw) if raw else MTP_AL_TABLE_DEFAULT
    return float(table[str(MTP_K)])


# glm-agentx-c1-p90 plan 3: the decode-priority deferral cap. Every rank of a replica must plan identically from the
# same events, so the cap counts decode iterations, not wall time: GLM_PREFILL_DEFER_S / GLM_PREFILL_DEFER_STEP_MS
# (the j5 solo step at 262k: 34.15 ms) -> 20 s ~ 586 iterations. Past it the pending prefill alternates 1:1 again.
PREFILL_DEFER_S = float(os.environ.get("GLM_PREFILL_DEFER_S", "20"))
PREFILL_DEFER_STEP_MS = float(os.environ.get("GLM_PREFILL_DEFER_STEP_MS", "34.15"))


def prefill_defer_steps(prof: Profile | None = None) -> int:
    """Decode iterations a pending prefill may wait behind streaming requests (0: no decode priority)."""
    prof = prof or profile()
    if not prof.decode_priority or PREFILL_DEFER_S <= 0:
        return 0
    return max(1, int(round(PREFILL_DEFER_S * 1000.0 / PREFILL_DEFER_STEP_MS)))


def spec_config() -> dict | None:
    """The scheduler's spec settings (None without MTP); raises on an unknown accept mode."""
    if not MTP_K:
        return None
    if MTP_ACCEPT not in ("real", "synthetic"):
        raise ValueError(f"GLM_MTP_ACCEPT must be 'real' or 'synthetic', got {MTP_ACCEPT!r}")
    return {"mode": MTP_ACCEPT, "al": mtp_al()}


# NEURON_RT_ROOT_COMM_ID ports per replica: >= 1000 apart (NOTES.md: ~100 apart hung both groups at NEFF load) and
# outside the ephemeral range (32768-60999).
COMM_PORTS = (61500, 63500)
EXEC_TIMEOUT_S = 3600  # NEURON_RT_EXEC_TIMEOUT: ranks wait inside collective NEFFs while others finish compiling
# No warm-up progress (engine constructed, self-test case, warm-up step) for this long stops the service (exit 5). A cold
# compile of the slowest warm-up step took ~150 s (round 1); the round-2 device fault turned a 60-minute limit into an
# hour of dead device time per check.
WARMUP_STALL_S = float(os.environ.get("GLM_WARMUP_STALL_S", "1200"))


def warmup_stall_s(prof: Profile | None = None) -> float:
    """The warm-up stall limit: GLM_WARMUP_STALL_S if set, else the profile's, else WARMUP_STALL_S."""
    env = os.environ.get("GLM_WARMUP_STALL_S", "")
    if env:
        return float(env)
    p = prof or profile()
    return float(p.warmup_stall_s or WARMUP_STALL_S)

# Test-only CPU stub engine (never used unless this flag is set explicitly).
STUB_FLAG = "GLM_SERVICE_TEST_STUB"


def stub_enabled() -> bool:
    return os.environ.get(STUB_FLAG, "") == "1"


def topology(prof: Profile | None = None) -> tuple[int, int]:
    """(ranks per replica, tp) of this launch (the profile's layout; the CPU stub's own)."""
    if stub_enabled():
        return int(os.environ.get("GLM_STUB_WORLD", "4")), int(os.environ.get("GLM_STUB_TP", "1"))
    prof = prof or profile()
    return prof.world, prof.tp


def l64_config(prof: Profile) -> dict:
    """An "l64" profile's EngineConfig fields: two prefill halves of world / 2 ranks each and MTP k = GLM_MTP (as
    `apply_profile_mtp` sets it for the ranks), else the profile's mtp_k. The profile must be one 64-rank replica whose
    one decode bucket is its concurrency (the latency decode's rows; `EngineConfig.l64_rows`); MTP 0, or 3 on one row."""
    from merlin.serving.glm5_flash.neuron.engine.config import L64_WORLD

    k = int(os.environ.get("GLM_MTP", "") or prof.mtp_k)
    if (prof.replicas, prof.world, prof.decode_buckets) != (1, L64_WORLD, (prof.concurrency,)) \
            or k not in ((0, 3) if prof.concurrency == 1 else (0,)):
        raise ValueError(f"profile {prof.name}: decode_layout 'l64' needs one {L64_WORLD}-rank replica whose one decode "
                         f"bucket is its concurrency, and MTP k 0 (or 3 on one row): {prof}, MTP k {k}")
    return {"decode_layout": "l64", "world": prof.world // 2, "mtp_k": k}


def max_context(prof: Profile | None = None) -> int:
    """The served max_context (prompt + output tokens) of the profile."""
    return (prof or profile()).cmax


def chunk(prof: Profile | None = None) -> int:
    """The profile's prefill chunk (its only prefill row bucket)."""
    return (prof or profile()).chunk


def coalesce_config(prof: Profile | None = None) -> tuple[int, int] | None:
    """Plan 5: the scheduler's prefill coalescing (G groups, H decode iterations), None when off (H 0, or a profile
    without continuous admission)."""
    prof = prof or profile()
    g, h = int(prof.coalesce[0]), int(prof.coalesce[1])
    if not prof.continuous or h <= 0:
        return None
    return max(1, g), h


def kda_snaps(prof: Profile | None = None) -> int:
    """AgentX stage 1: the profile's KDA snapshot slots per DP group, 0 when prefix reuse is off (GLM_PREFIX_CACHE=0,
    or no arena / continuous admission)."""
    prof = prof or profile()
    if os.environ.get("GLM_PREFIX_CACHE", "1") == "0" or not (prof.arena_tokens and prof.continuous):
        return 0
    return int(prof.kda_snaps)


# AgentX stage 1 (j22, the same session at the same placement): snapshots on page multiples keep every prefill chunk on
# the 2048 grid, so a reused turn is chunked exactly as its cold run (texts equal: M2, A1-A3 at 137-145k, D2) and no
# chunk is split at the snapshot (a split costs one more prefill step: 1.2 s at 135k, as much as a full chunk); at 64
# the same turns cost the same or ~0.6 s more and 4 of 6 texts differed from the cold run after 12-25 tokens.
SNAP_ALIGN_DEFAULT = 2048


def prefix_config(ecfg, prof: Profile | None = None) -> dict | None:
    """The scheduler's prefix-reuse settings (None: off). GLM_PREFIX_COPY=0: no page copies (in-place reuse only);
    GLM_SNAP_ALIGN: snapshot positions' alignment (SNAP_ALIGN_DEFAULT 2048: every prefill chunk on the 2048 grid; 64,
    the KDA chunk)."""
    n = int(getattr(ecfg, "kda_snaps", 0) or 0)
    if not n:
        return None
    cfg = {"snaps": n, "copy": os.environ.get("GLM_PREFIX_COPY", "1") != "0",
           "snapshots": os.environ.get("GLM_NO_SNAPSHOT", "") != "1",  # (diagnostics: no snapshot is ever taken)
           "align": int(os.environ.get("GLM_SNAP_ALIGN", str(SNAP_ALIGN_DEFAULT))),
           "host_bytes": host_tier_bytes(prof)}
    pool = host_pool_bytes(ecfg, prof)
    if pool is not None:  # plan 44 (only on a profile with host_pool_gb: every other profile's config is unchanged)
        cfg["host_pool_bytes"] = pool
    node = host_node_budget(ecfg, prof)
    if node is not None:  # c64 plan 17 (only on a profile with host_node_gb)
        cfg["host_node_bytes"], cfg["host_nodes"] = node
    return cfg


def host_tier_bytes(prof: Profile | None = None) -> int:
    """Plan 2: the prefix cache's host tier budget per rank in bytes (0: off): the profile's host_tier_gb, or
    GLM_HOST_TIER_GB; only with prefix reuse on."""
    prof = prof or profile()
    if not kda_snaps(prof):
        return 0
    return int(float(os.environ.get("GLM_HOST_TIER_GB", str(prof.host_tier_gb))) * 2 ** 30)


def host_pool_bytes(ecfg, prof: Profile | None = None) -> int | None:
    """Plan 44: the prefix cache's pool-wide host budget (PrefixCache host_pool_bytes; None: off): the profile's
    host_pool_gb of host DRAM over the replica's ranks, in the cache's unit (bytes per rank of a DP group, summed over
    the groups), i.e. divided by the ranks of one scheduler group (ecfg.world // ecfg.pgroups: 8 on a TP8 x DP4 pool,
    512 GiB -> 64 GiB). Only with a host tier."""
    prof = prof or profile()
    if prof.host_pool_gb is None or not host_tier_bytes(prof):
        return None
    return int(float(prof.host_pool_gb) * 2 ** 30) // (int(ecfg.world) // int(ecfg.pgroups))


def host_node_budget(ecfg, prof: Profile | None = None) -> tuple[int, tuple[int, ...]] | None:
    """glm-agentx-uc-c64 plan 17: (the prefix cache's budget per NUMA node in the cache's unit, each DP group's node), None:
    off. The nodes are the P/D layout's table (pd_roles.group_node), the same on every rank; off that layout (the CPU
    stub's small pools) a node budget has no meaning and only the pool's applies."""
    prof = prof or profile()
    if prof.host_node_gb is None or host_pool_bytes(ecfg, prof) is None:
        return None
    from . import pd_roles

    tp = int(ecfg.world) // int(ecfg.pgroups)
    nodes = tuple(pd_roles.group_node("prefill", g, int(ecfg.world), tp) for g in range(int(ecfg.pgroups)))
    if None in nodes:
        return None
    return int(float(prof.host_node_gb) * 2 ** 30) // tp, nodes


def mem_available_bytes(path: str = "/proc/meminfo") -> int:
    """The node's MemAvailable in bytes."""
    with open(path) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError(f"no MemAvailable in {path}")


HOST_KEEP_GB = 0.75  # plan 17: GiB of freed host-tier memory a prefill rank keeps for reuse (host_buffers.HostBuffers)
HOST_NODE_SHARE = 0.375  # plan 17: a NUMA node must keep this share of a whole-host line (half would leave no slack)


def host_memory_check(prof: Profile, available: int, nodes: dict | None = None, ready: bool = False) -> str | None:
    """glm-agentx-uc-c64 plans 2 and 17: the start-up host-memory line of a profile with host_reserve_gb (None: not
    checked). `available` (MemAvailable in bytes, the tier still empty) must hold host_pool_gb and what the ranks keep of
    freed tier memory (HOST_KEEP_GB each, with host_threads), and leave the reserve:
    host_reserve_gb, or host_ready_gb for the check of the ready service. With host_node_gb, each node of `nodes` ({node:
    available bytes}, host_memory.node_available) must hold it and leave HOST_NODE_SHARE of the reserve. Returns the line
    to log; raises RuntimeError with the largest budget that passes otherwise."""
    reserve = prof.host_ready_gb if ready else prof.host_reserve_gb
    if reserve is None or prof.host_pool_gb is None or not host_tier_bytes(prof):
        return None
    from .pd_roles import POOL_WORLD

    kept = HOST_KEEP_GB * POOL_WORLD if prof.host_threads else 0.0  # (half of it on each node)
    room = available / 2 ** 30 - reserve - kept
    text = (f"host memory{' at ready' if ready else ''}: MemAvailable {available / 2 ** 30:.0f} GiB - reserve "
            f"{reserve:.0f} - {kept:.0f} kept for reuse = {room:.0f} GiB for the {prof.host_pool_gb:.0f} GiB host prefix tier of {prof.name}")
    if room < prof.host_pool_gb:
        raise RuntimeError(f"{text}: too little; the largest host_pool_gb that passes on this node now is "
                           f"{max(0, int(room))}")
    if prof.host_node_gb is not None and nodes:
        keep = HOST_NODE_SHARE * reserve + kept / 2
        rooms = {n: v / 2 ** 30 - keep for n, v in sorted(nodes.items())}
        text += "; " + ", ".join(f"node {n}: {v / 2 ** 30:.0f} - {keep:.0f} = {rooms[n]:.0f} GiB for "
                                 f"{prof.host_node_gb:.0f}" for n, v in sorted(nodes.items()))
        if min(rooms.values()) < prof.host_node_gb:
            raise RuntimeError(f"{text}: too little on a NUMA node; the largest host_node_gb that passes on this node now "
                               f"is {max(0, int(min(rooms.values())))}")
    return text


def small_prefill(prof: Profile | None = None) -> tuple[int, ...]:
    """AgentX stage 1b: the profile's small prefill buckets (GLM_SMALL_PREFILL overrides; only with an arena)."""
    prof = prof or profile()
    if not prof.arena_tokens:
        return ()
    env = os.environ.get("GLM_SMALL_PREFILL")
    if env is None:
        return tuple(prof.small_prefill)
    return tuple(sorted(int(x) for x in env.replace(" ", "").split(",") if x and x != "0"))


def engine_config(world: int | None = None, tp: int | None = None, prof: Profile | None = None):
    from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig

    prof = prof or profile()
    w, t = topology(prof)
    l64 = {}
    if prof.decode_layout == "l64":  # (the CPU stub runs it on its own "dp" layout)
        l64 = dict(slots=SLOTS) if stub_enabled() else l64_config(prof)
        w = l64.pop("world", w)
    elif prof.decode_layout == "pd_prefill":  # plan 10: the prefill-only replica (the CPU stub runs it too)
        l64 = dict(decode_layout="pd_prefill")
    if prof.decode_layout == "pd_decode":  # plan 11: the decode-only replica (its own layout name, "dp" decode)
        l64["decode_layout"] = "pd_decode"
    return EngineConfig(world=world or w, tp=tp or t, layers=None, slots=l64.pop("slots", prof.slots), cmax=prof.cmax,
                        prefill_buckets=((prof.huge_chunk,) if prof.huge_chunk else ())
                        + ((prof.long_chunk,) if prof.long_chunk else ()) + (prof.chunk,),
                        huge_chunk_from=prof.huge_from,
                        long_chunk_from=prof.long_from, long_chunk_bucketed=prof.long_bucketed,
                        decode_buckets=prof.decode_buckets,
                        context_buckets=prof.context_buckets, mtp_k=l64.pop("mtp_k", MTP_K), spec_rows=prof.spec_rows,
                        spec_solo=prof.spec_solo,
                        spec_context_buckets=prof.spec_context_buckets or SPEC_CONTEXT_BUCKETS,
                        arena_tokens=prof.arena_tokens,
                        arena_cp=prof.arena_cp if prof.arena_tokens else 1,  # the profile's stripe width
                        dsa_cp_fuse=prof.dsa_cp_fuse if prof.arena_tokens and prof.arena_cp > 1 else 0,
                        dsa_cp_fuse_rows=tuple(prof.dsa_cp_fuse_rows) if prof.arena_tokens and prof.arena_cp > 1
                        and prof.dsa_cp_fuse >= 2 and (MTP_K == 3 or MTP_K == prof.mtp_k in (1, 2)) else (),  # plan 9
                        # plan 56: the NKI combine at its gated buckets (C64_PD_D: "nki"; CP-striped arenas only)
                        dsa_cp_combine=prof.dsa_cp_combine if prof.arena_tokens and prof.arena_cp > 1 else "xla",
                        dsa_cp_combine_buckets=tuple((int(B), int(C)) for B, C in prof.dsa_cp_combine_buckets)
                        if prof.arena_tokens and prof.arena_cp > 1 else (),
                        lm_head_vp=int(prof.lm_head_vp) if prof.arena_tokens and MTP_K in (1, 2, 3) else 0,  # plan 6
                        kda_snaps=kda_snaps(prof), small_prefill=small_prefill(prof),
                        small_from_ctx=prof.small_from_ctx, expert_scales=prof.expert_scales,
                        moe_prefill_m8192_bf16=prof.moe_prefill_m8192_bf16,
                        moe_local=prof.moe_local, **l64)  # plan 38: the item-local decode MoE (PD_D: "a")


def dtype(prof: Profile | None = None) -> str:
    """/config.dtype: the numerics of `prof` (its routed experts' FP8 scales, Profile.expert_scales)."""
    return DTYPES[(prof or profile()).expert_scales]


def warm_shapes(ecfg, chunk: int | None = None) -> list[tuple[str, int, int]]:
    """Exactly the shapes the scheduler can launch. Prefill chunks start at multiples of `chunk`, so a prefill step is
    (T, bucket(min(start + T, cmax))) for a chunk-aligned start; decode is (B, C) for every decode and context bucket
    (every bucket of the profile, whatever the row cap: R1's cap probe runs bucket 16; plan 27: a C<N> profile's
    ecfg holds only the buckets it can launch). Plan 7: a decode shape's step is the
    engine's decode block regions (engine.DECODE_BLOCKS): its first warm-up step compiles the KKK block (per row bucket)
    and the DKKK and DK blocks (per row and context bucket); the shapes themselves are unchanged."""
    if getattr(ecfg, "pd_decode", False):  # plan 11: the decode-only replica launches verify iterations only (no
        # prefill, no plain decode): every (rows, bucket), the deepest bucket first (largest transients load first)
        return [("spec", B, C) for B in ecfg.spec_rows for C in sorted(ecfg.spec_buckets, reverse=True)]
    chunk = chunk or ecfg.prefill_buckets[-1]
    out = []
    if getattr(ecfg, "long_chunk_from", 0):  # AgentX stage 0: full chunks below long_chunk_from, the small chunk at
        # the top bucket past it (EngineConfig.prefill_shape); starts are multiples of the small chunk
        small = min(ecfg.prefill_buckets)
        for start in range(0, ecfg.cmax, small):
            rows = ecfg.chunk_rows([start])  # the step's chunk at this start (full, long or huge)
            shape = ("prefill",) + ecfg.prefill_shape([(start, rows)])
            if shape not in out:
                out.append(shape)
    for T in ecfg.prefill_buckets if not getattr(ecfg, "long_chunk_from", 0) else ():
        for start in range(0, ecfg.cmax, chunk):
            shape = ("prefill",) + ecfg.prefill_shape([(start, T)])
            if shape not in out:
                out.append(shape)
    for T, C in (ecfg.small_shapes() if getattr(ecfg, "small_prefill", ()) else ()):  # AgentX stage 1b
        if ("prefill", T, C) not in out:
            out.append(("prefill", T, C))
    if getattr(ecfg, "arena_tokens", 0):  # AgentX stage 0: the widest (largest-transient) prefill NEFF loads first
        out.sort(key=lambda sh: -sh[2])
    if getattr(ecfg, "dp_spec", False):  # gpu-mtp plan 4: the decode phase runs spec iterations only; the plain decode
        # shapes of the startup determinism cases (B 16 / 8 at the chunk's next position) stay warmed for them
        out += [("spec", B, C) for B in ecfg.spec_rows
                for C in (sorted(ecfg.spec_buckets, reverse=True) if getattr(ecfg, "arena_tokens", 0)
                          else ecfg.spec_buckets)]
        Bs = getattr(ecfg, "spec_solo_rows", 0)  # uc-c1 plan 4: the solo form of the smallest bucket
        if Bs:
            out += [("spec", Bs, C, "solo") for C in (sorted(ecfg.spec_buckets, reverse=True)
                                                      if getattr(ecfg, "arena_tokens", 0) else ecfg.spec_buckets)]
        out += [("decode", B, ecfg.decode_shape(B, chunk)[1]) for B in ecfg.decode_buckets]
    elif not getattr(ecfg, "pd_prefill", False):  # (plan 10: the prefill-only replica launches no decode shape)
        out += [("decode", B, C) for B in ecfg.decode_buckets for C in ecfg.context_buckets]
    return out
