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
- **Gated KV split (C32, `v1cpsg8-c32`):** Pages below 256k tokens are replicated across the TP pair (4 stripes); pages beyond 256k tokens are split across the TP pair (8 stripes, `stripes.py`). Global KV is quantized per token to FP8 E4M3 + fp32 scales (`kvquant.py`); local KV remains BF16.
- **MoE & dense / vocab:** `EP=64` (4 whole routed experts per rank, stored once in NKI kernel layout via `ERGO_MOE_ONE_COPY=1`), `dense_tp=64`, `lm_tp=64`.

## 3. Compute & Kernel Stack

| Component | Active Implementation |
|---|---|
| **Local decode attention** | `local_attn=fused` (`neuron/ops/attn_local.py`): `nkilib` `attention_block_tkg` (interleaved RoPE, in-kernel KV write; `fused_v` for gathered DSPARK verify). |
| **Global CP decode** | `neuron/engine/cp_attn.py` + `neuron/ops/attn_decode_long.py`: single `[Q \| K \| V]` all-gather, `decode_gather_dyn` / `decode_gather`, merged split step (`SPL_MERGE=True`), shared verify-block KV gather (`ERGO_CP_SHARED_S=4` for batched DSPARK). |
| **Global CP prefill** | `neuron/engine/cp_attn.py` + `neuron/ops/kv_pages.py` + `attn_prefill_cp.py`: chunked flat attention (`FLAT_PAGES=256`) with in-kernel FP8 page dequant (`cp_flat_dq=1`). |
| **MoE decode (`moe_decode=nki`)** | `neuron/engine/moe_kl.py` + `neuron/ops/moe_ep_nki.py` + `moe_router_nki.py`: fused NKI router + work tables, column-tiled (`ctile=2`) wide-epilogue EP decode kernel (plus one-pass multi-tile epilogue `ERGO_MOE_DECODE_1PASS=1` for batched verify up to `ERGO_MOE_DECODE_MAX_ROWS=32`). |
| **MoE prefill (`moe_prefill=nki2`)** | `neuron/engine/moe_kl.py` + `neuron/ops/moe_prefill_nki.py`: NKI row router + deterministic device work tables (`det=True`), BF16 scatter planes, BF16 world reduce-scatter + TP all-gather. |
| **Speculative decoding (`dspark/`)** | **C1:** single-request pipelined DSPARK (`drafter.py`, `ERGO_DSPARK_AHEAD=1`, `N=3`, 32k ring with NKI ring attention `attn_draft.py`). **C32 (default):** batched verify (`batch_drafter.py`, `spec_batch.py`, `dspark_n=3`, `dspark_batch=1`, BF16 draft rings; disable with `ERGO_PROFILE_OVERRIDES=dspark_n=0`). |

## 4. Service Profiles (`service/settings.py`)

| Setting | `C32` (Throughput) | `C1` (Latency) |
|---|---|---|
| Layout | `v1cpsg8-c32` (FP8 global KV, 256k gated split) | `v1cp-c32` (BF16 global KV) |
| KV Pools (dev / host) | `3600` global (`3900` plain), `128` local / `24576` host | `1870` global, `64` local / `4096` host |
| Engine Options | `block=1`, `cp_fixed_pages=2048`, `moe_decode=nki`, `moe_prefill=nki2`, `local_attn=fused` | `block=16`, `cp_fixed_pages=2048`, `moe_decode=nki`, `moe_prefill=nki2`, `local_attn=fused` |
| Scheduler | `sp_prefill`, `sp_oldest`, `sp_resume_min=6144`, `admit_hit_first`, `admit_dedup`, `admit_skip_s=600`, `decode_target_ms=600`, `prefill_seqs_per_group=1`, `dspark_n=3`, `dspark_batch=1` (`BatchSpecScheduler`) | `sp_prefill`, `dspark_n=3`, `ERGO_PIPELINE=1`, `ERGO_DSPARK_AHEAD=1`, `ERGO_GATE_PRE=1` |
| Row Buckets | `ERGO_DECODE_ROWS=8,16,32,64,256,1024`, `ERGO_MOE_DECODE_1PASS=1`, `ERGO_MOE_DECODE_MAX_ROWS=32`, `ERGO_CP_SHARED_S=4` | `ERGO_DECODE_ROWS=1,8,64,256,1024`, `ERGO_DECODE_ATTN_ROWS=8,64,256,1024` |

## 5. Active Configuration Surface

### Runtime Engine Options (`NeuronOps.OPTIONS`)
`block`, `block_prefill`, `cp_fixed_pages`, `cp_flat_dq`, `local_attn`, `moe_decode`, `moe_prefill`, `profile`.

### Environment Variables
- **Weights & paths:** `ERGO_WEIGHTS`, `ERGO_MODEL_DIR`, `ERGO_META_DIR`, `ERGO_DSPARK_DIR`, `ERGO_REF_MODEL_DIR`.
- **Profile & execution:** `ERGO_PROFILE_OVERRIDES`, `ERGO_ENGINE_OPTIONS`, `ERGO_BENCH_CONCURRENCY`, `ERGO_MOE_ONE_COPY`, `ERGO_DECODE_ROWS`, `ERGO_DECODE_ATTN_ROWS`, `ERGO_GATE_PRE`, `ERGO_PIPELINE`.
- **DSPARK & batched verify:** `ERGO_DSPARK_WINDOW`, `ERGO_DSPARK_AHEAD`, `ERGO_DSPARK_RING8`, `ERGO_CP_SHARED_S`, `ERGO_MOE_DECODE_1PASS`, `ERGO_MOE_DECODE_MAX_ROWS`.
- **Warm-up & runtime threads:** `ERGO_WARMUP_MAX_CTX`, `ERGO_WARMUP_MAX_CASES`, `ERGO_WARMUP_PRECOMPILE`, `ERGO_RANK_THREADS`, `ERGO_STEP_THREADS`, `ERGO_CPU_SYNC_COLL`.
- **Host KV tier (opt-in, default off):** `ERGO_HOST_SAVE_ONCE=1|verify` stores host-tier pages replicated across the TP pair sharing a KV head (local pages + global pages below the split gate) once per pair in a `/dev/shm` slab (`neuron/engine/host_slab.py`): the owner (`tp % 2 == 0`) spills, the partner skips its D2H and fills from the owner's bytes; split pages stay private. `verify` makes the partner also copy and compare each shared page (premise check). `ERGO_HOST_SAVE_ONCE_SLOTS` (pages per pool kind, default 24576 = C32 host_pages; sparse, overflow falls back to the private tier), `ERGO_HOST_SAVE_ONCE_TIMEOUT_S`.
