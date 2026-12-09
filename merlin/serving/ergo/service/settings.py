"""Service profiles (pure Python: importing this never imports torch or the Neuron runtime).

A profile fixes the runner (`stub`, `ref`, or `neuron`), parallel layout (`ergo.neuron.engine.layout`),
KV pool sizes, scheduler policy, and API defaults.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace

from merlin.serving.ergo.config import EOS_IDS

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
    sp_resume_min: int = 0  # > 0: run SP prefill for prefix-hit follow-ups with >= N uncached tokens
    sp_oldest: bool = False  # run SP prefill for the oldest prefilling request even when others wait
    # DSPARK speculative decoding
    dspark_n: int = 0  # draft tokens per verify step (0 = off)
    dspark_batch: int = 0  # > 0 (with dspark_n): batched verify for concurrent requests
    dspark_max_track: int = 32  # maximum concurrent tracked requests (one draft ring each)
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
    # host KV tier, NKI decode/prefill MoE with bf16 decode reduction, batched CP prefill (cp_prefill_flat=2,
    # FLAT_PAGES=64), warm-up transitions + past-gate warm-up, local_attn=torch (j803: fused breaks batched verify),
    # and batched DSPARK speculative decoding (dspark_n=3, dspark_batch=1, BF16 draft rings, 3600 pages).
    # Plain decode is one override away: ERGO_PROFILE_OVERRIDES=dspark_n=0 (3900 pages, base scheduler).
    "C32": Profile("C32", runner="neuron", layout="v1cpsg8-c32", bench_concurrency=32, max_context=1048576,
                   global_pages=3900, local_pages=128, host_pages=24576, max_seqs=8, prefill_chunk=1024,
                   max_decode_rows=8, sp_prefill=True, prefill_seqs_per_group=1,
                   sp_oldest=True, admit_skip_s=600.0, admit_hit_first=True, admit_dedup=True, decode_target_ms=600.0,
                   # sp_resume_min=2048 (verified j672 on db6363a: halves TTFT for 3-6k uncached tails, fr clean)
                   sp_resume_min=2048, dspark_n=3, dspark_batch=1,
                   engine_options="block=1;cp_fixed_pages=2048;moe_decode=nki;moe_prefill=nki2;"
                                  "block_prefill=1;local_attn=torch;cp_prefill_flat=2",
                   env="ERGO_MOE_ONE_COPY=1;ERGO_DECODE_ROWS=8,64,256,1024;ERGO_CP_FLAT_PAGES=64;"
                       "ERGO_WARMUP_TRANSITIONS=1;ERGO_WARMUP_PAST_GATE=1;ERGO_MOE_DEC_RED_BF16=1",
                   dspark_batch_env="ERGO_DECODE_ROWS=8,16,32,64,256,1024;ERGO_MOE_DECODE_1PASS=1;"
                                    "ERGO_MOE_DECODE_MAX_ROWS=32;ERGO_CP_SHARED_S=4",
                   dspark_batch_global_pages=3600,
                   # Context floor: batched DSPARK at 3600 pages holds 741,376 tokens per group
                   # (plain 3900 pages holds ~1.05M; max scored AgentX C32 ISL is 706,300 tokens).
                   min_kv_context=720000),
    # Latency profile (concurrency 1): BF16 CP4 global KV, 16-layer decode blocks, fused local attention,
    # step pipelining, and pipelined DSPARK speculative decoding (n=3, 32k window).
    # global_pages=1870 (verified j1013/j1017): drops band-2 peak HBM 23.558 -> 23.382 GiB (under 23.44 bar)
    # with decode |delta| <= 0.63 ms and KV span 956,928 tokens (frontend caps max_tokens at the span).
    "C1": Profile("C1", runner="neuron", layout="v1cp-c32", bench_concurrency=1, max_context=1048576,
                  global_pages=1870, local_pages=64, host_pages=4096, max_seqs=2, prefill_chunk=1024,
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
# Default C32 = the j1030 E4M1 production bundle (upstream 55ed1fc): C32E4S (6-bit E4M1 shards, 10,400 pages, 2,000
# split pages/rank) + dspark_n=6 + block_rows=32:2 + pre_rowcoll=1 (WRUN8 and balanced NKI prefill work tables are
# already unconditional defaults). Verified j1030 (all 6 stages PASS, 0 on-demand, fr A 0/B 1/C 19, band-2 22.821 GiB
# vs 23.44 bar, ready 505 s, paging 0.3%). FP8 baseline remains available as C32F8.
PROFILES["C32"] = replace(
    PROFILES["C32E4S"], name="C32", dspark_n=6,
    engine_options=PROFILES["C32E4S"].engine_options + ";block_rows=32:2;pre_rowcoll=1",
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
    if p.dspark_batch > 0 and p.dspark_n > 0 and p.dspark_batch_env:  # batched DSPARK: its keys replace env's
        env = dict(i.split("=", 1) for i in filter(None, (p.env or "").split(";")))
        env.update(dict(i.split("=", 1) for i in filter(None, p.dspark_batch_env.split(";"))))
        p = replace(p, env=";".join(f"{k}={v}" for k, v in env.items()))
    return p
