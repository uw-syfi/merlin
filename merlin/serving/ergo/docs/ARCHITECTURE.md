# Ergo Serving Architecture (`merlin/serving/ergo`)

This document describes the active serving architecture for **Amazon Ergo** (`Amazon-FMR/Ergo`) on a single `trn2.48xlarge` (16 Trainium2 chips / 64 LNC2 logical NeuronCores).

## 1. Model Summary

- **Parameters:** ~1.1T total, ~55B active per token (see [`MODEL.md`](MODEL.md)).
- **Layers:** 64 transformer layers: 1 dense layer (layer 0) + 63 MoE layers (layers 1–63).
- **Attention pattern:** 3:1 local/global (`local` sliding window 512 with interleaved RoPE; `global` full-context NoPE on layers 3, 7, ..., 63). 64 query heads, 8 KV heads, `head_dim = 128`.
- **MoE:** 256 routed experts (top-8, sigmoid + bias routing, `scaling = sqrt(8)`, per-expert RMSNorm, FP8 E4M3 weights with power-of-2 column scales) + 1 BF16 shared expert.
- **Context:** Up to 1,048,576 tokens (page size = 128 tokens).

## 2. Parallelism & Memory Layout

All 64 LNC2 cores form a single replica:

- **Attention:** `TP=16` (16 consecutive cores per group) × `DP=4` groups (`attn_tp`, `attn_dp`). Each rank holds 4 query heads and 1 KV head (replicated across the TP pair).
- **Global layers (CP4):** Context-parallel across the 4 DP groups (`global_cp`, stride 16). Logical global page `j` is striped across DP groups (`j % 4`).
- **Gated KV split + 6-bit E4M1 expert weights (default `C32`, `v1cpsg8-c32-e4m1-s2000`):** Expert weights are 6-bit E4M1 and equal the published MXFP4 weights exactly (`tools/exact_experts.py`: six experts whose output channels span too many binary orders move powers of two from `down` columns into the intermediate activation's scale) (`48` vs `64 MiB`/expert, freeing `3.94 GiB`/core). Freed HBM expands the FP8 global KV pool to `6,943` pages/rank (`service/hbm.py` sums the budget; `4,943` replicated below 256k tokens + `2,000` split across the TP pair past 256k tokens) plus `256` BF16 local pages and `16` DP-local drafter rings/group (`ERGO_DSPARK_TRACK_PER_GROUP=16`) for `16` concurrent sequence slots/group (`64` active sequences across the replica, 0% untracked decode). Previous 8-slot E4M1 (`C32B8`, `10,400` global pages, `pg=10`) and FP8-weight (`C32F8`, `3,600` global pages, `pg=10`) layouts remain available as named profiles.
- **MoE & dense / vocab:** `EP=64` (4 whole routed experts per rank, stored once in NKI kernel layout via `ERGO_MOE_ONE_COPY=1`), `dense_tp=64`, `lm_tp=64`.

## 3. Compute & Kernel Stack

| Component | Active Implementation |
|---|---|
| **Local decode & verify attention** | **C32 batched verify (`local_attn=nkiv`):** `local_verify_attn_kernel` (`neuron/ops/attn_local.py`) reads each verify block's window pages once via HWDGE for its `S` rows, keeps the block's own K/V in SBUF with causal masking, builds index tensors on host once per step in `NeuronOps.begin`, and falls back to `nki` if `B * tq > 128`. **C1 (`local_attn=fused`):** `nkilib` `attention_block_tkg` (interleaved RoPE, in-kernel KV write; `fused_v` for single-request DSPARK verify; its in-kernel write is wrong for several rows of one request, so C1's multi-row steps run `nkiv` on the same weights). |
| **Global CP decode** | `neuron/engine/cp_attn.py` + `neuron/ops/attn_decode_long.py`: single `[Q \| K \| V]` all-gather, `decode_gather_dyn` / `decode_gather`, merged split step (`SPL_MERGE=True`), shared verify-block KV gather (`ERGO_CP_SHARED_S=7` + 2-bank `ERGO_CP_FLAT_BANKS=2` on default C32). |
| **Global CP prefill** | `neuron/engine/cp_attn.py` + `neuron/ops/kv_pages.py` + `attn_prefill_cp.py`: per-chunk all-groups flat attention (`cp_prefill_flat=2`, `ERGO_CP_FLAT_PAGES=64`) with in-kernel FP8 page dequant (`cp_flat_dq=1`) and row-wise prefill collective overlap (`pre_rowcoll=1`). |
| **MoE decode (`moe_decode=nki`)** | `neuron/engine/moe_kl.py` + `neuron/ops/moe_ep_nki.py` + `moe_router_nki.py`: fused NKI router + work tables, column-tiled (`ctile=2`) wide-epilogue EP decode kernel (6-bit E4M1 VectorE/GpSimd split unpack with 8 KiB weight runs + one-pass multi-tile epilogue `ERGO_MOE_DECODE_1PASS=1` up to `ERGO_MOE_DECODE_MAX_ROWS=32`, FP32 world reduction, 2-layer 32-row blocks `block_rows=32:2`). |
| **MoE prefill (`moe_prefill=nki2`)** | `neuron/engine/moe_kl.py` + `neuron/ops/moe_prefill_nki.py`: NKI row router + deterministic device work tables (`det=True`), software-pipelined item loop (`pipe=True` default-on, PR #102), 6-bit E4M1 8 KiB weight runs, FP32 scatter planes, FP32 world reduce-scatter + TP all-gather. |
| **Host KV tier (`ERGO_KV_SLAB=1`)** | `neuron/engine/neuron_ops.py`: contiguous host-memory slab (`HostArena` + `THP_MEM_ALLOC_ENABLE=1`), one slice copy per run of consecutive slots (slots handed out smallest first, issues 80 / 104), with windowed spill/fill batching (`begin_window`/`end_window`, PR #98), snapshotting fill slots at plan time and deferring slot frees until window end to avoid LIFO host-id-reuse flushes. |
| **Speculative decoding (`dspark/`)** | **C1 (`dspark_batch=2`):** one live request runs single-request pipelined DSPARK (`drafter.py`, `ERGO_DSPARK_AHEAD=1`, `N=3`, 32k ring with NKI ring attention `attn_draft.py`); two or more run batched verify blocks (`service/spec_switch.py`, `dspark/switch.py`), one speculating request per DP group, always as 32-row launches in 2-layer regions. One 32k ring per rank serves both modes: every group holds the lone request's context, or each group its own request's; going back to one request broadcasts the ring over the DP groups. **C32 (default):** batched verify (`batch_drafter.py`, `spec_batch.py`, `dspark_n=6`, `dspark_batch=1`, `dspark_adaptive=True` mixing `n=6` and `n=3` blocks per group by row budget, the drafter's own 32,768-token window per slot with an NKI ring attention kernel `ring_b.py`, the draft MLP cut over all ranks, plus opt-in step-time-aware split `ERGO_DSPARK_ALLOC_TIME=1`; disable spec with `ERGO_PROFILE_OVERRIDES=dspark_n=0`). |

## 4. Service Profiles (`service/settings.py`)

| Setting | `C32` (Default Throughput, `s16mixk`) | `C32B8` (8-Slot E4M1 Fallback) | `C1` (Latency) |
|---|---|---|---|
| Layout | `v1cpsg8-c32-e4m1-s2000` (6-bit E4M1 experts, FP8 global KV, 256k gated split) | `v1cpsg8-c32-e4m1-s2000` (6-bit E4M1 experts, FP8 global KV) | `v1cp-c32` (FP8 experts, BF16 global KV) |
| KV Pools (dev / host) | `6943` global, `256` local / `24576` host | `10400` global, `128` local / `24576` host | `1850` global, `64` local / `4096` host |
| Concurrency / Slots | `max_seqs=16`/group (`64` replica), `dspark_track_per_group=16`, `max_decode_rows=8` | `max_seqs=8`/group (`32` replica), `dspark_track_per_group=10`, `max_decode_rows=8` | `max_seqs=2`/group, `max_decode_rows=1` (lone path), `dspark_track_per_group=1` |
| Engine Options | `block=1`, `block_rows=32:2`, `pre_rowcoll=1`, `cp_fixed_pages=2048`, `cp_prefill_flat=2`, `moe_decode=nki`, `moe_prefill=nki2`, `local_attn=nkiv` | Same as `C32` except `local_attn=torch` | `block=16`, `block_rows=32:2`, `cp_fixed_pages=2048`, `moe_decode=nki`, `moe_prefill=nki2`, `local_attn=fused` |
| Scheduler & Spec | `sp_prefill`, `sp_oldest`, `sp_resume_min=2048`, `admit_hit_first`, `admit_dedup`, `admit_skip_s=600`, `decode_target_ms=600`, `prefill_seqs_per_group=1`, `dspark_n=6`, `dspark_batch=1`, `dspark_adaptive=True` | Same as `C32` with `dspark_adaptive=False` (fixed `n=6`) | `sp_prefill`, `sp_resume_min=1024`, `dspark_n=3`, `dspark_batch=2`, `ERGO_PIPELINE=1`, `ERGO_DSPARK_AHEAD=1`, `ERGO_GATE_PRE=1` |
| Key Env Flags | `ERGO_KV_SLAB=1`, `THP_MEM_ALLOC_ENABLE=1`, `ERGO_DSPARK_ADAPTIVE=1`, `ERGO_CP_SHARED_S=7`, `ERGO_CP_FLAT_BANKS=2`, `ERGO_CP_FLAT_PAGES=64`, `ERGO_MOE_DECODE_1PASS=1`, `ERGO_MOE_DECODE_MAX_ROWS=32` | `ERGO_CP_SHARED_S=4`, `ERGO_CP_FLAT_PAGES=64`, `ERGO_MOE_DECODE_1PASS=1`, `ERGO_MOE_DECODE_MAX_ROWS=32` | `ERGO_DECODE_ROWS=1,32,64,256,1024`, `ERGO_DECODE_ATTN_ROWS=8,64,256,1024`, `ERGO_MOE_DECODE_1PASS=1`, `ERGO_MOE_DECODE_MAX_ROWS=32`, `ERGO_CP_SHARED_S=4`, `ERGO_DSPARK_WINDOW=32768`, `ERGO_DSPARK_AHEAD=1` |

`C32F8` preserves the legacy FP8-expert `v1cpsg8-c32` (`3600` global pages, `dspark_n=3`, `local_attn=torch`) profile, and `TRN2_1CHIP` (`1chip-cp2-fp8`) exercises CP2/DP2/EP4 + FP8 KV + batched DSPARK on a single Trainium2 chip (`ERGO_WEIGHTS=synth:4:0`).

## 5. Active Configuration Surface

### Runtime Engine Options (`NeuronOps.OPTIONS`)
`block`, `block_prefill`, `block_rows`, `cp_dyn_flat`, `cp_dyn_flat_shared`, `cp_fixed_pages`, `cp_flat_dq`, `cp_prefill_flat`, `local_attn`, `moe_decode`, `moe_prefill`, `pre_rowcoll`, `profile`.

### Environment Variables
- **Weights & paths:** `ERGO_WEIGHTS`, `ERGO_MODEL_DIR`, `ERGO_META_DIR`, `ERGO_DSPARK_DIR`, `ERGO_REF_MODEL_DIR`.
- **Profile & execution:** `ERGO_PROFILE_OVERRIDES`, `ERGO_ENGINE_OPTIONS`, `ERGO_BENCH_CONCURRENCY`, `ERGO_MOE_ONE_COPY`, `ERGO_DECODE_ROWS`, `ERGO_DECODE_ATTN_ROWS`, `ERGO_GATE_PRE`, `ERGO_PIPELINE`, `ERGO_CP_FLAT_PAGES`, `ERGO_CP_FLAT_BANKS`, `ERGO_KV_SLAB`, `THP_MEM_ALLOC_ENABLE`.
- **DSPARK & batched verify:** `ERGO_DSPARK_WINDOW`, `ERGO_DSPARK_AHEAD`, `ERGO_DSPARK_RING8`, `ERGO_DSPARK_ADAPTIVE`, `ERGO_DSPARK_ALLOC_TIME`, `ERGO_DSPARK_TRACK_PER_GROUP`, `ERGO_CP_SHARED_S`, `ERGO_MOE_DECODE_1PASS`, `ERGO_MOE_DECODE_MAX_ROWS`.
- **Warm-up & runtime threads:** `ERGO_WARMUP_MAX_CTX`, `ERGO_WARMUP_MAX_CASES`, `ERGO_WARMUP_PRECOMPILE`, `ERGO_WARMUP_TRANSITIONS`, `ERGO_WARMUP_PAST_GATE`, `ERGO_RANK_THREADS`, `ERGO_STEP_THREADS`, `ERGO_CPU_SYNC_COLL`.
