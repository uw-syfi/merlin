"""Service profiles (pure Python: importing this never imports torch or the Neuron runtime).

A profile fixes the runner (`stub`, `ref`, or `neuron`), parallel layout (`ergo.neuron.engine.layout`),
KV pool sizes, scheduler policy, and API defaults.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace

from merlin.serving.ergo.config import EOS_IDS
from merlin.serving.ergo.service import hbm

MODEL_ID = "Amazon-FMR/Ergo"
MAX_CONTEXT = 1048576  # max_position_embeddings


@dataclass(frozen=True)
class Profile:
    name: str
    runner: str = "stub"  # "stub" | "ref" (CPU engine loop, $ERGO_REF_MODEL_DIR) | "neuron"
    layout: str = "stub4"  # layout preset name or JSON path
    max_context: int = 262144  # prompt + output cap served (<= MAX_CONTEXT)
    # KV pools, per attention-DP group (pages of 128 tokens)
    global_pages: int = 4096
    local_pages: int = 1024
    host_pages: int = 0  # host tier budget in pages (0 = off)
    host_local_pages: int = 0  # at most this many of them for local windows (0 = no limit of their own). The slab tier
    #                            reserves both at start-up: a local page is 3 MiB per rank, a global FP8 one 0.52 MiB
    max_seqs: int = 16  # live sequences per DP group
    # scheduler
    prefill_chunk: int = 2048  # prefill tokens per DP group per step
    max_decode_rows: int = 16  # decode rows per DP group per step
    mixed: bool = False  # prefill rows and decode rows in one step (else alternate, decode first)
    prefill_every: int = 1  # decode steps between prefill steps while both are pending
    decode_target_ms: float = 0.0  # > 0: adapt prefill_every from measured step times to protect ITL
    prefix_cache: bool = True
    sticky_tokens: int = 4096  # a hit at least this long waits for its group instead of missing elsewhere
    sp_prefill: bool = False  # split prefill sequence-parallel over all DP groups
    admit_skip_s: float = 0.0  # > 0: skip requests that do not fit until they have waited this long
    admit_dedup: bool = False  # wait for an identical in-flight prefill instead of duplicating work
    admit_age_s: float = 0.0  # > 0: prioritize requests waiting at least this long
    prefill_seqs_per_group: int = 0  # > 0: cap prefill pieces per DP group per step
    preempt_oop: bool = True  # preempt and requeue on page-allocation failure
    admit_age_hits: bool = True  # preserve hit-first order among aged requests
    admit_hit_first: bool = False  # admit waiting cache hits (deepest first) before cold prompts
    admit_least_work: bool = False  # with admit_hit_first: order by fewest uncached prompt tokens, not deepest hit
    sp_resume_min: int = 0  # > 0: run SP prefill for prefix-hit follow-ups with >= N uncached tokens
    sp_oldest: bool = False  # run SP prefill for the oldest prefilling request even when others wait
    # DSPARK speculative decoding
    dspark_n: int = 0  # draft tokens per verify step (0 = off)
    dspark_batch: int = 0  # > 0 (with dspark_n): batched verify for concurrent requests
    dspark_max_track: int = 32  # maximum concurrent tracked requests (global rule when dspark_track_per_group == 0)
    dspark_track_per_group: int = 0  # > 0: DP-local drafter slots per DP group (replaces dspark_max_track; set
    #                                  >= max_seqs so every live sequence stays tracked; propagates
    #                                  ERGO_DSPARK_TRACK_PER_GROUP to workers / BatchDrafter)
    dspark_batch_rows: int = 32  # rows per DP group in a batched verify step (0 = max_decode_rows)
    # API
    greedy_default: bool = True
    reasoning_parser: bool = True  # split <ctrl1>reasoning<ctrl2> into delta.reasoning_content
    tool_parser: bool = True  # <ctrl3>{json}<ctrl4> -> tool_calls
    eos_ids: tuple = EOS_IDS
    bench_concurrency: int = 1  # /config bench_concurrency (env ERGO_BENCH_CONCURRENCY overrides)
    engine_options: str = ""  # "key=value;..." applied to the engine at start-up
    env: str = ""  # "K=V;..." environment defaults for workers (explicit env wins)
    dspark_batch_env: str = ""  # "K=V;..." merged over `env` when dspark_batch > 0 and dspark_n > 0
    dspark_adaptive: bool = False  # batched DSPARK: mix long (dspark_n) and short (n=3) verify blocks per group
    dspark_alloc_time: bool = False  # batched DSPARK (default off): step-time-aware plain -> n=3 -> n=6 split inside
    #                                  dspark_adaptive while expected tokens/ms rises (env ERGO_DSPARK_ALLOC_TIME=1)
    dspark_step_ms: float = 96.6  # _alloc_time step-time model: fixed ms per step (j1048 32-row bucket fit)
    dspark_row_ms: float = 0.761  # _alloc_time step-time model: ms per active decode/verify row across all groups
    dspark_next_n6: tuple = (2.990, 3.070, 3.271, 3.458, 3.699, 3.960, 6.055, 5.25, 4.269)  # expected tokens at n=6
    #   by last block: 0..6 = last accepted k, 7 = full n=3 block, 8 = no block yet (j1033 AgentX hour)
    dspark_next_n3: tuple = (2.463, 2.554, 2.651, 2.751, 2.854, 2.979, 3.728, 3.43, 3.026)  # expected tokens at n=3
    dspark_batch_global_pages: int = 0  # > 0: global_pages override when dspark_batch > 0
    min_kv_context: int = 0  # > 0: refuse startup (exit 6) if per-group KV span (incl. CP stripes) < N tokens

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, Profile] = {
    # CPU tests: stub runner, 2 DP groups
    "STUB": Profile("STUB", runner="stub", layout="stub4", max_context=1048576, global_pages=16384, local_pages=512,
                    host_pages=0, max_seqs=8, prefill_chunk=4096, max_decode_rows=8),
    "STUB_SMALL": Profile("STUB_SMALL", runner="stub", layout="stub4", max_context=16384, global_pages=96,
                          local_pages=96, host_pages=256, max_seqs=4, prefill_chunk=512, max_decode_rows=4),
    # CPU reference loop on a tiny synthetic checkpoint ($ERGO_REF_MODEL_DIR)
    "REF_TINY": Profile("REF_TINY", runner="ref", layout="stub4", max_context=8192, global_pages=256, local_pages=128,
                        max_seqs=4, prefill_chunk=512, max_decode_rows=4, reasoning_parser=False),
    # Small device bring-up profile (4 cores, synthetic weights)
    "BRINGUP4": Profile("BRINGUP4", runner="neuron", layout="bringup4", max_context=8192, global_pages=64,
                        local_pages=64, max_seqs=4, prefill_chunk=1024, max_decode_rows=8, reasoning_parser=False),
    # Single Trainium2 chip (trn2.3xlarge, 4 LNC2 cores / 96 GB HBM) full-feature dev profile:
    # exercises real CP2, DP2 SP prefill, EP4 NKI MoE, FP8 global KV, and batched DSPARK on 4 truncated layers
    # (run with ERGO_WEIGHTS=synth:4:0).
    "TRN2_1CHIP": Profile("TRN2_1CHIP", runner="neuron", layout="1chip-cp2-fp8", bench_concurrency=4,
                          max_context=16384, global_pages=256, local_pages=64, host_pages=1024, max_seqs=4,
                          prefill_chunk=1024, max_decode_rows=8, sp_prefill=True, sp_oldest=True,
                          admit_hit_first=True, prefill_seqs_per_group=1, dspark_n=3, dspark_batch=1,
                          dspark_max_track=8, dspark_batch_rows=16, reasoning_parser=False,
                          engine_options="block=1;cp_fixed_pages=256;moe_decode=nki;moe_prefill=nki2;"
                                         "block_prefill=1;local_attn=torch",
                          env="ERGO_MOE_ONE_COPY=1;ERGO_DECODE_ROWS=8,16,64,256,1024",
                          dspark_batch_env="ERGO_DECODE_ROWS=8,16,64,256,1024;ERGO_MOE_DECODE_1PASS=1;"
                                           "ERGO_MOE_DECODE_MAX_ROWS=16;ERGO_CP_SHARED_S=4"),
    # Throughput profile (concurrency 32, Profile v4 verified j884): FP8 global KV with 256k gated split,
    # host KV tier, NKI decode/prefill MoE, batched CP prefill (cp_prefill_flat=2,
    # FLAT_PAGES=64), warm-up transitions + past-gate warm-up, local_attn=torch (j803: fused breaks batched verify),
    # and batched DSPARK speculative decoding (dspark_n=3, dspark_batch=1, BF16 draft rings, 3600 pages).
    # Plain decode is one override away: ERGO_PROFILE_OVERRIDES=dspark_n=0 (3900 pages, base scheduler).
    "C32": Profile("C32", runner="neuron", layout="v1cpsg8-c32", bench_concurrency=32, max_context=1048576,
                   global_pages=3900, local_pages=128, host_pages=24576, max_seqs=8, prefill_chunk=1024,
                   max_decode_rows=8, sp_prefill=True, prefill_seqs_per_group=1,
                   sp_oldest=True, admit_skip_s=600.0, admit_hit_first=True, admit_dedup=True, decode_target_ms=600.0,
                   # sp_resume_min=2048 (verified j672 on db6363a: halves TTFT for 3-6k uncached tails, fr clean)
                   sp_resume_min=2048, dspark_n=3, dspark_batch=1, dspark_track_per_group=10,
                   engine_options="block=1;cp_fixed_pages=2048;moe_decode=nki;moe_prefill=nki2;"
                                  "block_prefill=1;local_attn=torch;cp_prefill_flat=2",
                   env="ERGO_MOE_ONE_COPY=1;ERGO_DECODE_ROWS=8,64,256,1024;ERGO_CP_FLAT_PAGES=64;"
                       "ERGO_WARMUP_TRANSITIONS=1;ERGO_WARMUP_PAST_GATE=1",
                   dspark_batch_env="ERGO_DECODE_ROWS=8,16,32,64,256,1024;ERGO_MOE_DECODE_1PASS=1;"
                                    "ERGO_MOE_DECODE_MAX_ROWS=32;ERGO_CP_SHARED_S=4",
                   dspark_batch_global_pages=3600,
                   # Context floor: batched DSPARK at 3600 pages holds 741,376 tokens per group
                   # (plain 3900 pages holds ~1.05M; max scored AgentX C32 ISL is 706,300 tokens).
                   min_kv_context=720000),
    # Latency profile (concurrency 1): BF16 CP4 global KV, 16-layer decode blocks, fused local attention,
    # step pipelining, and pipelined DSPARK speculative decoding (n=3, 32k window).
    # global_pages: what fits under the HBM bar at the serving peak (hbm.py; 1,870 pages were measured at 23.382 GiB in
    # j1013 / j1017, before fp32 prefill planes). The frontend caps max_tokens at the KV span.
    "C1": Profile("C1", runner="neuron", layout="v1cp-c32", bench_concurrency=1, max_context=1048576,
                  global_pages=hbm.fit_global_pages("C1", "bf16", 64, 1, 32768), local_pages=64, host_pages=4096,
                  max_seqs=2, prefill_chunk=1024,
                  max_decode_rows=1, sp_prefill=True, dspark_n=3,
                  engine_options="block=16;cp_fixed_pages=2048;moe_decode=nki;moe_prefill=nki2;"
                                 "block_prefill=1;local_attn=fused",
                  env="ERGO_MOE_ONE_COPY=1;ERGO_DECODE_ROWS=1,8,64,256,1024;ERGO_DECODE_ATTN_ROWS=8,64,256,1024;"
                      "ERGO_GATE_PRE=1;ERGO_PIPELINE=1;ERGO_DSPARK_WINDOW=32768;ERGO_DSPARK_AHEAD=1"),
}

# Explicit FP8 C32 fallback name plus pre-packed 6-bit E4M1 profiles (-3.94 GiB/core -> 10,400 global pages/rank;
# verified j1025 prefill x1.010, j1026 decode x1.034 / MoE x0.992, j1027/j1030 fr + needles PASS).
# C32E4 uses 468 split pages/rank; C32E4S uses 2,000 split pages/rank (8,399 rep + 2,000 split = 6.35M global KV tok).
PROFILES["C32F8"] = replace(PROFILES["C32"], name="C32F8")
PROFILES["C32E4"] = replace(PROFILES["C32"], name="C32E4", layout="v1cpsg8-c32-e4m1",
                            global_pages=10400, dspark_batch_global_pages=10400)
PROFILES["C32E4S"] = replace(PROFILES["C32E4"], name="C32E4S", layout="v1cpsg8-c32-e4m1-s2000")
# Previous 8-slot E4M1 bundle (j1030/j1033 anchor, upstream 55ed1fc) preserved as C32B8.
PROFILES["C32B8"] = replace(
    PROFILES["C32E4S"], name="C32B8", dspark_n=6,
    engine_options=PROFILES["C32E4S"].engine_options + ";block_rows=32:2;pre_rowcoll=1",
)
# C32S16 (3fbd8a1 + #105): 16 sequence slots/group + 256 local pages + 16 DP-local drafter slots/group
# (dspark_track_per_group=16 >= max_seqs so 0% of active sequences fall back to untracked plain decode; j1048 had
# 8.3% untracked rows at pg=10). The global pages are what fits under the HBM bar at the serving peak (hbm.py).
C32_LOCAL_PAGES, C32_TRACKS, C32_DRAFT_WINDOW = 256, 16, 32768
C32_GLOBAL_PAGES = hbm.fit_global_pages("C32", "fp8", C32_LOCAL_PAGES, C32_TRACKS, C32_DRAFT_WINDOW)
PROFILES["C32S16"] = replace(
    PROFILES["C32B8"], name="C32S16", max_seqs=16, local_pages=C32_LOCAL_PAGES, dspark_track_per_group=C32_TRACKS,
    global_pages=C32_GLOBAL_PAGES, dspark_batch_global_pages=C32_GLOBAL_PAGES,
    host_pages=20000, host_local_pages=1260,  # 884 GiB of a 2 TB host, not 1,087; j1048's replay loses no fill
)


def _env_set(env: str, **kv) -> str:
    """`env` ("K=V;...") with keys replaced in place or appended if absent."""
    items = [i for i in filter(None, (env or "").split(";"))]
    keys = [i.split("=", 1)[0] for i in items]
    for k, v in kv.items():
        if k in keys:
            items[keys.index(k)] = f"{k}={v}"
        else:
            items.append(f"{k}={v}")
            keys.append(k)
    return ";".join(items)


# Default C32 = j1046 verified s16mixk (upstream fbdaee8) + #105 DP-local tracking fix: C32S16 (16 slots/group,
# 256 local pages, 16 DP-local drafter slots/group) + ERGO_KV_SLAB=1 (windowed v3 on main, PR #98)
# + dspark_adaptive (n=3/n=6 mix) + ERGO_CP_SHARED_S=7 + ERGO_CP_FLAT_BANKS=2 +
# local_attn=nkiv. Verified j1046 (fr A=0/B=2/C=22, needles PASS, 159 warmed graphs, 0 on-demand, 192 NKIV ACTIVE /
# 0 FALLBACK, slab self-check PASS, band-2 hour est. 23.027 GiB vs 23.44 bar); 1-hour AgentX anchor j1048 scored
# 1,414.2 tok/s/chip (pre-slab-v3 LIFO flush fix and pre-pg=16 tracking fix).
_S16 = PROFILES["C32S16"]
PROFILES["C32"] = replace(
    _S16, name="C32", dspark_adaptive=True,
    env=_env_set(_S16.env, ERGO_KV_SLAB=1, ERGO_DSPARK_ADAPTIVE=1),
    dspark_batch_env=_env_set(_S16.dspark_batch_env, ERGO_CP_SHARED_S=7, ERGO_CP_FLAT_BANKS=2),
    engine_options=_env_set(_S16.engine_options, local_attn="nkiv"),
)

# C32 with 4 requests at a time per group: the drafter rings and local pages this frees become global pages. Each
# request decodes faster and longer sessions stay cached, but more requests wait for a slot. So the shortest prefill
# goes first, and a request that has waited 15 minutes goes before all younger ones. Not the default.
C32S4_LOCAL_PAGES, C32S4_SLOTS = 256, 4
C32S4_GLOBAL_PAGES = hbm.fit_global_pages("C32", "fp8", C32S4_LOCAL_PAGES, C32S4_SLOTS, C32_DRAFT_WINDOW)
PROFILES["C32S4"] = replace(
    PROFILES["C32"], name="C32S4", max_seqs=C32S4_SLOTS, dspark_track_per_group=C32S4_SLOTS, local_pages=C32S4_LOCAL_PAGES,
    global_pages=C32S4_GLOBAL_PAGES, dspark_batch_global_pages=C32S4_GLOBAL_PAGES,
    admit_least_work=True, admit_age_s=900.0, admit_age_hits=False,
)


def get(name: str) -> Profile:
    """A profile by name; env ERGO_PROFILE_OVERRIDES="key=value,..." overrides fields (tests, experiments)."""
    p = PROFILES[name]
    over = os.environ.get("ERGO_PROFILE_OVERRIDES", "")
    if over:
        kw = {}
        for item in over.split(","):
            k, _, v = item.partition("=")
            cur = getattr(p, k)
            kw[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
        p = replace(p, **kw)
    if p.dspark_batch > 0 and p.dspark_n > 0 and p.dspark_batch_global_pages > 0:
        p = replace(p, global_pages=p.dspark_batch_global_pages)
    if p.dspark_batch > 0 and p.dspark_n > 0 and p.dspark_track_per_group > 0:
        env = dict(i.split("=", 1) for i in filter(None, (p.env or "").split(";")))
        env["ERGO_DSPARK_TRACK_PER_GROUP"] = str(int(p.dspark_track_per_group))
        p = replace(p, env=";".join(f"{k}={v}" for k, v in env.items()))
    if p.dspark_batch > 0 and p.dspark_n > 0 and p.dspark_batch_env:  # batched DSPARK: its keys replace env's
        env = dict(i.split("=", 1) for i in filter(None, (p.env or "").split(";")))
        env.update(dict(i.split("=", 1) for i in filter(None, p.dspark_batch_env.split(";"))))
        p = replace(p, env=";".join(f"{k}={v}" for k, v in env.items()))
    return p
