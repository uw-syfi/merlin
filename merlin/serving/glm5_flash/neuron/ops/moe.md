# FFN / MoE op family (Trainium2, FP8 weights, BF16 activations)

Module `glmflash/neuron/ops/moe.py`; test `glmflash/neuron/tests/test_moe.py` (rows in `logs/moe/correctness.jsonl`,
logs `logs/moe/test_moe*.log`); bench `glmflash/neuron/bench/bench_moe.py` -> `logs/bench/moe.jsonl` (logs
`logs/moe/bench_ep*.log`). Probe logs of the rejected designs: `logs/moe/{probe,bisect,f32,micro,noexp,v3,h,cond}_*.log`
(probe scripts were scratch files under /scratch/tmp/moe_probe, not part of the repo).

## API

```python
shard_ffn(ck, layer, rank, world, cfg=None) -> dict      # CPU; move with common.to_device (round 13: MoE layers at
                                                         # world 32 only, the rank's 9 experts of the placement table)
ffn_partial(x_all, w) -> [M, 4096] fp32                  # = ffn_auto; caller reduce-scatters (sums, fp32) over the
                                                         # world (round 13: fp32 partials; bf16 before)
IMPLS["ffn_partial"] = {"dense_local", "cte_hybrid", "fp8_active", "auto",  # each (x_all, w) -> partial; all exact
                        "fp8_rows_r4",                   # round 7: round 4's kernel, non-default control (bench/tests)
                        "fp8_prefill"}                   # rounds 15-16: the prefill FP8 kernel (auto for M > 1024);
                                                         # cte_hybrid is a non-default control since round 15
routed_fp8_prefill(x, aff, w, sh=None) -> [M, 4096] fp32 # round 15: sh + routed, NKI kernel, 0 < M <= 16384
prefill_tiles(aff) -> (tok [NTr, 128], trips [27, 1])    # round 15: 128-row tile mapping (nkilib kernels), int32
ffn_fp8_prefill(x_all, w) -> [M, 4096] fp32              # round 15: shared + router + mapping + kernel (no `+ sh`)
IMPLS["router"] = {"fp32": router}
router(x, w) -> (weights [M, 8] fp32, ids [M, 8] int32)  # global expert ids, weights incl. x2.5
routed_fp8_active(x, aff, w) -> [M, 4096] fp32           # decode NKI kernel, 0 < M <= 64 (ACTIVE_MAX_M); round 4:
                                                         # the routed-row kernel over row_items work items (round 7:
                                                         # refined, block-interleaved + fused scale-accumulate)
routed_fp8_rows_r4(x, aff, w) -> [M, 4096] fp32          # round 7: round 4's kernel (control; needs round4_scales)
gu_scale_cols(w_gu_s), dn_scale_cols(w_dn_s)             # round 7: per-partition scale columns (load time)
round4_scales(w) -> {w_gu_sr, w_dn_sr}                   # round 7: round 4's replicated rows, for the control only
row_items(aff, Tb) -> (G, GT, affR, item_e, n)           # round 4: work items (one expert, <= Tb = 16 routed rows)
local_affinities_dense(wts, ids, slot_ids) -> aff        # round 4: local_affinities' aff in one compare (decode);
                                                         # round 13: fp32 compare against the rank's table slot ids
local_affinities(wts, ids, slot_ids) -> (aff, sel)       # prefill: one fp32 compare per top-k column
moe_placement.experts(L, r) / slot_ids(L, r)             # round 13: the shipped placement table (9 per EP rank)
moe_placement.python_affinities(wts, ids, L, r) -> aff   # round 13: plain-Python reference of the slot mapping
```

`ffn_with(routed_fn)` builds a partial from a routed impl `routed_fn(x, aff, w)`; `local_affinities` turns global
routing into this rank's fp32 [M, E_L] affinities over its table slots (`slot_ids`).

## Layout and sharding (per rank, `world` ranks, E_L = 288 / world)

| key | shape (world 32) | dtype | what |
|---|---|---|---|
| `sh_gu`, `sh_gu_s` | [2n, 4096], [2n/bo, 32] | fp8, fp32 | shared expert (MoE) / dense FFN: gate rows then up rows of intermediate slice [r*n, (r+1)*n) |
| `sh_dn`, `sh_dn_s` | [4096, n], [32, n/bi] | fp8, fp32 | its down-proj columns |
| `gate`, `bias` | [288, 4096], [288] | bf16, fp32 | router, replicated (MoE only) |
| `w_gu`, `w_gu_s` | [9, 4096(H), 4096(2I)], [9, 32, 32] | fp8, fp32 | local experts, input-major: cols 0..2047 = gate^T, 2048..4095 = up^T; round 13: slot s = expert `moe_placement.experts(L, r)[s]` (the placement table; rounds 1-12: 9r..9r+8) |
| `w_dn`, `w_dn_s` | [9, 2048(I), 4096(H)], [9, 16, 32] | fp8, fp32 | down^T |
| `w_gu_sc`, `w_dn_sc` | [9, 2*128*32*2], [9, 128*16*4] | fp32 | round 7: the same block scales as per-partition columns of the decode kernel's block-interleaved PSUM tiles (`gu_scale_cols`: element (p, q, kb, g) = s_gu[kb, 16g + 8p + q // 16]; `dn_scale_cols`: element (q, ib, G) = s_dn[ib, 8G + q // 16]). They replace round 4's `w_gu_sr` / `w_dn_sr` ([9, 2*128*32*16], [9, 128*16*32]: the scales repeated per partition), which only the control builds (`round4_scales`) |
| `gate_f32` | [288, 4096] | fp32 | round 4: the router weight converted once at load (the decode router; same values as gate.float()) |
| `slot_ids` | [9] | fp32 | round 13: the global id of each local slot, from the placement table (a tensor: all ranks share one graph; it replaces rounds 1-12's `e0` [1] int32, the first id of the contiguous placement) |

- n = 12288 / world for dense layers (384 = 3 FP8 blocks at world 32), 2048 / world for the shared expert.
- **Shared expert at world 32 (n = 64, half an FP8 block).** Chosen option: keep it FP8 and slice on 64-row /
  64-column boundaries; every 64-wide piece keeps its parent 128x128 block's scale, so the shard is FP8 with 64x128
  (gate/up) and 128x64 (down) scale blocks. `dequant_blk` infers the block shape from the weight and scale shapes.
  Every rank holds an equal shard (balanced, one graph for all ranks, no BF16 copy). The alternatives (16 ranks x 128
  rows, or BF16 shards) were not needed.
- Expert FP8 bytes are transposed at load (still FP8, same block scales transposed) into the nkilib moe_cte layout
  `[E, H, 2, I]` / `[E, I, H]`, so the kernel path needs no in-graph transpose; `dense_local` uses the same layout.
- All FP8 tensors use the Trainium e4m3 re-encoding of `common.to_trn_e4m3` (w/2, 2s).

Memory per rank (FP8 weights resident in HBM):

| | world 32 (E_L 9) | world 16 (E_L 18) |
|---|---|---|
| MoE layer: experts + scales | 226.5 MB (+ 0.88 MB scale columns, round 7; round 3-6: 7.1 MB replicated scales) | 453 MB |
| router (bf16 + bias) | 2.36 MB | 2.36 MB |
| shared-expert shard | 0.79 MB | 1.6 MB |
| per MoE layer | ~230 MB | ~457 MB |
| 42 MoE layers | ~9.7 GB | ~19.2 GB (does not fit next to attention weights in 24 GiB) |
| dense layer (3) | 4.7 MB each | 9.4 MB each |
| transient, `cte_hybrid` | BF16 copy of local experts (+1 zero expert at E_L odd): 503 MB | 906 MB |
| transient, `dense_local` | per expert BF16 weights (~25 MB) + [M, 4096] gate/up activations | same x2 experts |

## Numerics and routing

- Router (`router`): fp32 logits `x.float() @ gate.float()^T` (bf16 operands are exact in fp32), sigmoid scores,
  `choice = scores + bias`, `torch.topk(choice, 8)`, weights = scores at those ids / (sum + 1e-20) x 2.5.
  **Tie order:** the reference uses a stable descending sort (ties -> lower id); `torch.topk` leaves the order among
  exactly equal fp32 choice values unspecified. Only an exact fp32 tie between the 8th and 9th choice can change
  the selected set; none occurred (routing agreement 1.000 everywhere below). The order of the 8 ids inside a row is
  not meaningful (compare sets).
- Local routing (`local_affinities`): scatter-free select-sum over the 8 slots (top-k ids are distinct, so each
  (row, expert) gets at most one term: exact). fp32 bookkeeping (see "Device findings": integer compares are slow).
  Round 13: the ids are compared in fp32 with the rank's `slot_ids` (the placement table's global ids).
- Expert math: BF16 matmuls with fp32 accumulation; `silu(clamp(gate, max=10)) * clamp(up, -10, 10)`; the routing
  weight scales h in fp32 before its BF16 rounding (`dense_local`) or the expert output (moe_cte POST_SCALE); the
  per-rank routed sum + shared shard is accumulated in fp32. Rounds 1-12 rounded it once to BF16; round 13 returns
  the fp32 partial (no final cast) and the shared / dense GEMM keeps its fp32 output (`.float()` right after
  F.linear), so the world reduce-scatter sums fp32 partials and `hc_post` rounds once (see "Expert placement
  (round 13)").

## Implementations (all exact: no capacity, no dropped assignments)

| impl | what | cost | constraints |
|---|---|---|---|
| `dense_local` | every local expert over all M rows, routing weight as a mask (0 for unselected rows); per-expert in-graph FP8->BF16 dequant | E_L x M expert rows (+ weight stream) | any M; static shapes |
| `cte_hybrid` | in-graph FP8->BF16 dequant of all local experts (transient copy in kernel layout), Qwen-engine NKI block mapping (`blockwise_mapping_nki`: find_nonzero_indices + indexed_flatten), nkilib `moe_cte` `shard_on_i_hybrid` with `num_static_block=0`: one hardware loop over the A active 256-row blocks of the worst-case expert-contiguous mapping; kernel clamps (gate <= 10, up in [-10, 10]) | ~4.3 ms floor (dequant of 226 MB FP8 -> 503 MB BF16 + mapping + kernel prologue) + ~0.35 ms per active block (EP32: 5.6 ms at 9 blocks, 10.6 ms at 23) | T (padded to 256) <= 16384 (one find_nonzero_indices chunk); E_L odd gets a zero expert appended (the NKI mapping needs even E); kernel asserts B % 256 == 0, I % 16 == 0, 512 <= H <= 8192, LNC2 |
| `fp8_active` (round 4) | NKI kernel `moe_fp8_nki.moe_fp8_rows_tkg` over WORK ITEMS (one active local expert + <= 16 of its routed rows; a runtime trip count): the item's rows gathered and its h scattered exactly on TensorE, the expert's FP8 bytes streamed once per item while the previous item computes, 128x128 block scales on fp32 partial products; no BF16 copy of any expert. The router reads the load-time fp32 gate; one-shot local affinities | weight stream of the items' experts (~12.6 MB per item and LNC program) + per-item gate/up block work on 16 columns | 0 < M <= 64 (`ACTIVE_MAX_M`), H % 128 == 0, I % 256 == 0, LNC2 grid; see "Routed-row decode kernel" |
| `fp8_prefill` (rounds 15-16) | NKI kernel `moe_fp8_prefill_nki.moe_fp8_prefill` over expert-contiguous 128-row tiles (`prefill_tiles`, nkilib find_nonzero_indices + indexed_flatten): each active local expert's FP8 bytes stream once per call, every 128x128 block dequantized once on chip into a 32 KiB BF16 panel slice (4 gate\|up I-slices, 2 down H-slices; 71.6 KiB resident SBUF), every tile through each slice; output starts from the shared partial | TensorE-bound: ~59 + 26 us per 128-row tile (perf-sim, 4 + 2 slices) + ~115 us per active expert of weight phases | 0 < M <= 16384, H % 256 == 0, I % 256 == 0, LNC2; see "Prefill FP8 grouped-GEMM kernel (rounds 15-16)" |
| `auto` (= `ffn_partial`) | `fp8_active` for 0 < M <= 64, `dense_local` for M <= `AUTO_DENSE_MAX_M[E_L]` (9: 1024, 18: 256), else `fp8_prefill` (round 15; `cte_hybrid` before); dense FFN layers: the shard only | | static per shape |

Why `cte_hybrid` is exact: the mapping holds every local assignment (N = worst case ceil((T*k' - (E-1))/256) + E - 1
blocks, k' = min(8, E)); blocks are expert-contiguous and [0, A) are exactly the non-empty blocks, so the dynamic
loop visits every assignment; pads are -1 and skipped by `skip_token`. Argument and edge-case evidence: Qwen
`flashnext/neuron/ops/moe.md` ("Active-block prefill", "Exact NKI routing->block mapping"). Here it is confirmed on
device by the full 32-rank (and 16-rank) sums against the fp32 reference (below).

## Correctness (device, real weights, all ranks run sequentially on one core, partials summed on CPU in fp32)

Reference: `GLMReference.ffn_block` in fp32 on the same BF16-rounded input. Input: post_attention_layernorm of the
embeddings of random tokens (seed 0). Tolerance 2e-2. `route` = fraction of rows whose device top-8 set equals the
reference's (device router of rank 0; the router is replicated); `w err` = rel. err of the routing weights.

| layer | world | impl | M | rel err | max row rel err | route agree | w err | ok |
|---|---|---|---|---|---|---|---|---|
| 0 (dense) | 32 | dense_local | 8 | 3.65e-03 | 4.51e-03 | - | - | True |
| 0 (dense) | 32 | dense_local | 512 | 3.53e-03 | 6.32e-03 | - | - | True |
| 0 (dense) | 32 | dense_local | 4096 | 3.58e-03 | 6.86e-03 | - | - | True |
| 3 | 32 | dense_local | 8 | 3.69e-03 | 5.22e-03 | 1.0 | 8.9e-08 | True |
| 3 | 32 | cte_hybrid | 8 | 3.50e-03 | 3.94e-03 | 1.0 | 8.9e-08 | True |
| 3 | 32 | dense_local | 512 | 3.48e-03 | 7.12e-03 | 1.0 | 8.8e-08 | True |
| 3 | 32 | cte_hybrid | 512 | 3.69e-03 | 6.90e-03 | 1.0 | 8.8e-08 | True |
| 3 | 32 | dense_local | 4096 | 3.42e-03 | 7.12e-03 | 1.0 | 8.7e-08 | True |
| 3 | 32 | cte_hybrid | 4096 | 3.67e-03 | 6.90e-03 | 1.0 | 8.7e-08 | True |
| 44 | 32 | dense_local | 8 | 4.89e-03 | 5.24e-03 | 1.0 | 9.5e-08 | True |
| 44 | 32 | cte_hybrid | 8 | 4.96e-03 | 5.40e-03 | 1.0 | 9.5e-08 | True |
| 44 | 32 | dense_local | 512 | 4.57e-03 | 1.05e-02 | 1.0 | 9.1e-08 | True |
| 44 | 32 | cte_hybrid | 512 | 4.78e-03 | 1.07e-02 | 1.0 | 9.1e-08 | True |
| 44 | 32 | dense_local | 4096 | 4.61e-03 | 1.12e-02 | 1.0 | 9.3e-08 | True |
| 44 | 32 | cte_hybrid | 4096 | 4.77e-03 | 1.08e-02 | 1.0 | 9.3e-08 | True |
| 3 | 16 | dense_local | 512 | 3.49e-03 | 7.17e-03 | 1.0 | 8.8e-08 | True |
| 3 | 16 | cte_hybrid | 512 | 3.72e-03 | 6.80e-03 | 1.0 | 8.8e-08 | True |
| 3 | 16 | dense_local | 4096 | 3.43e-03 | 7.17e-03 | 1.0 | 8.7e-08 | True |
| 3 | 16 | cte_hybrid | 4096 | 3.70e-03 | 6.80e-03 | 1.0 | 8.7e-08 | True |
| 44 | 32 | auto | 1024 | 4.56e-03 | 1.12e-02 | 1.0 | 9.2e-08 | True |
| 44 | 32 | auto | 2048 | 4.73e-03 | 1.08e-02 | 1.0 | 9.3e-08 | True |
| 44 | 32 | auto | 16384 | 4.71e-03 | 1.08e-02 | 1.0 | 9.3e-08 | True |

## Timing (`runtime.device_bench` device time of one region, one LNC2 core, layer 3 / layer 0, critical rank)

`logs/bench/moe.jsonl`. MoE rows time the rank with the most local assignments (reference router on CPU; recorded
as `rank`, `local_load`, `active_blocks`). Inputs as in the test (normed embeddings of random tokens through the
layer's real router; no attention mixing — real hidden states would route somewhat differently; the max expert load
here is 4-5x the mean). `latency_ms` / `pipelined_ms` (wall) are in the rows; the host was loaded by other jobs.
phase = "decode" for M <= 256, "prefill" above (a label only: the op sees gathered rows).

| kind | impl | ep | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_ffn_partial | dense | 16 | 0.103 | 0.104 | 0.104 | 0.092 | 0.114 | 0.134 | 0.177 | 0.293 | 0.504 | 0.909 | 1.762 | 6.601 |
| dense_ffn_partial | dense | 32 | 0.049 | 0.050 | 0.060 | 0.054 | 0.055 | 0.074 | 0.150 | 0.244 | 0.425 | 0.798 | 1.548 | 2.999 |
| moe_partial | cte_hybrid | 16 | 4.438 | 4.899 | 4.814 | 5.252 | 5.732 | 5.632 | 5.865 | 6.033 | 6.307 | 6.549 | 8.900 | 13.431 |
| moe_partial | cte_hybrid | 32 | 4.374 | 4.542 | 4.248 | 4.703 | 4.838 | 4.824 | 4.932 | 5.965 | 5.290 | 5.607 | 7.456 | 10.611 |
| moe_partial | dense_local | 16 | 2.286 | 2.306 | 2.348 | 3.132 | 3.195 | 4.920 | 6.209 | 8.549 | 16.470 | 28.296 | 100.772 | 204.603 |
| moe_partial | dense_local | 32 | 1.163 | 1.170 | 1.195 | 1.315 | 1.462 | 2.544 | 3.108 | 4.483 | 7.853 | 14.548 | 31.385 | 102.323 |
| router | fp32 | 16 | 0.054 | 0.054 | 0.054 | 0.057 | 0.056 | 0.066 | 0.091 | 0.134 | 0.215 | 0.384 | 0.721 | 1.424 |
| router | fp32 | 32 | 0.055 | 0.055 | 0.055 | 0.058 | 0.057 | 0.067 | 0.094 | 0.135 | 0.216 | 0.386 | 0.723 | 1.416 |

Rows: device_ms; columns: M (gathered rows). Critical-rank local assignments / active 256-row blocks for cte_hybrid:

- 16: M=8: 9/9, M=16: 14/12, M=32: 24/12, M=64: 45/15, M=128: 89/18, M=256: 162/17, M=512: 304/18, M=1024: 612/18, M=2048: 1194/18, M=4096: 2398/18, M=8192: 4740/26, M=16384: 9434/44
- 32: M=8: 6/6, M=16: 10/7, M=32: 13/5, M=64: 25/8, M=128: 49/9, M=256: 94/9, M=512: 168/9, M=1024: 322/9, M=2048: 629/9, M=4096: 1226/9, M=8192: 2422/15, M=16384: 4849/23

## Recommendation

- **Rounds 15-16: `fp8_prefill` for M > 1024** (`ffn_auto`; round 16's sliced-panel kernel); the rows below are rounds
  1-14's measurements.
- **EP32 (default layout, rounds 1-14): `dense_local` for M <= 1024, `cte_hybrid` for M > 1024**. Decode
  sizes (M = 8..256) cost 1.2-2.5 ms per MoE layer, dominated by streaming 226 MB of FP8 expert weights. Prefill:
  cte_hybrid is 1.5x faster at M = 2048, 2.6x at 4096, 4.2x at 8192 and 9.6x at 16384 (102 -> 10.6 ms).
- EP16: `dense_local` for M <= 256, `cte_hybrid` above. EP16 is ~2x slower per rank at decode (18 experts to stream)
  and needs ~19 GB of expert weights per rank: not recommended.
- Router: 0.055 ms (M <= 128) .. 1.4 ms (M = 16384), included in the moe_partial rows.
- Dense FFN layers 0-2 (384-wide shard): 0.05 ms (decode) .. 3.0 ms (M = 16384) at EP32.

## Routed-row decode kernel (round 4, `fp8_active`; `moe_fp8_nki.moe_fp8_rows_tkg`)

Round 3's kernel (below) multiplied every active expert by all M gathered rows and scaled / accumulated each 128x128
block partial over all M columns (768 x M per-lane element-ops per expert and program, ~1.3 ns each), while each expert
sees ~1-6 routed rows; and it streamed each expert's weights only after the previous expert's compute: neuronx-cc ends
every `fori_loop` iteration with a barrier on all engines and a DMA drain (`Block1_LoopBody_1-barrier0/1`, `-drain` in
the compiled streams), so loads never overlapped the previous iteration. Probe 3: 0.505 ms at M 32 (5 active), 1.115
ms at M 64 (8 active) on the critical EP32 rank of layer 3.

- **Work items** (`row_items`, in-graph, static shapes, fp32 bookkeeping, no scatter, no host read): experts in
  ascending id order, expert e with n_e routed rows owns ceil(n_e / 16) consecutive items; item c holds e's routed rows
  of rank [16c, 16c + 16) (ascending rows) in slots 0..15. Per item: the one-hot gather matrix G [M, 16] (bf16 0/1), its
  transpose GT, the slot weights (replicated per partition, 0 for an empty slot), the expert id; capacity
  W = 9 * ceil(M / 16) (36 at M 64) + an all-zero G row; the item count n is the trip count. Checked bitwise against a
  torch-indexing construction on random and adversarial routings (`test_moe_fp8.py` (m)).
- **Per item** (program p owns the intermediate half [1024p, 1024p + 1024) as in round 3): gather x_g^T [4096, 16] =
  x^T G on TensorE (stationary: the M rows [M, 128 of H], moving G; one-hot selection of bf16 values into fp32 PSUM is
  exact, copied to bf16 exactly); gate/up block partials with the 16 gathered columns as the moving operand (FP8 block
  stationary, the y^T layout of round 3; the operand swap would put T <= 64 rows on the lanes: more per-lane work);
  SwiGLU x slot weight, one bf16 rounding; the scatter h_full^T [1024, M] = h^T GT (bit-accurate bf16 TensorE transposes,
  then a one-hot matmul: exact); the down projection over the M columns into the fp32 y^T accumulator (all items). An
  expert with > 16 rows gets more items (its weights are streamed once per item); every assignment is computed once.
- **Software pipeline** (the barrier makes it explicit): iteration j enters with item j's gate|up weights and scales in
  SBUF and its rows gathered; its down weights stream during its gate/up phase; each gate|up block row kb of item j+1
  streams into its place as soon as item j's matmuls of block row kb are issued, its scales after the last multiply,
  and item j+1's rows are gathered after item j's scatter. A prologue loads and gathers item 0; the last iteration
  prefetches entry n (a valid id, all-zero gather row), whose result is never used.
- **Per-call work trimmed exactly**: the decode router reads `gate_f32` (no per-call bf16 -> fp32 conversion of the
  [288, 4096] gate), `local_affinities_dense` replaces the 8-slot loop by one compare / where / sum (bitwise the same
  affinities: `test_moe_fp8.py` (b)).
- **DMA forms (device-proven, unchanged rules):** HWDGE `dma_copy` only; runtime offsets only on reads from 2-D HBM
  views [rows, row] with an SBUF `scalar_offset` ([1, 1] int32), `indirect_dim=0` and a two-level pattern with a non-zero
  partition step inside one row: the item list `item_e` read by the SBUF counters `pos` / `pnx` (memset before the loop,
  `tensor_scalar` +1 per iteration), the per-item rows G / GT / affR by the counters, the current item's down weights /
  scales by its expert id `eid` and the next item's gate|up weights / scales by `enx`, both read from the list at the
  top of the iteration (each written once per iteration before any DMA that uses it: every scalar-offset hazard is a
  read-after-write inside the iteration or crosses the loop's barrier, as in round 3); no runtime-offset write, no
  stride-0 partition pattern, no compute at a register offset; every loop-written buffer allocated before the loop. A PSUM tile written both before and inside the loop makes
  neuronx-cc fail (NCC_IBIR092), so the prologue's gather has its own PSUM tile.

### Static per-engine table (per item and LNC program; Tb = 16, I/2 = 1024, H = 4096)

Engine rates (Trainium2 arch guide): TensorE 2.4 GHz, a matmul with a <= 64-column moving operand costs ~the 64-cycle
turnaround (~27 ns); VectorE 0.96 GHz, ~1 fp32 element per lane per cycle (round 3's measured slope: ~1.3 ns per
per-lane element) + ~70 ns per instruction; GpSimd 1.2 GHz; HBM ~360 GB/s per physical core (2.9 TB/s / 8).

| engine | quantity | round 3, M 32 | round 3, M 64 | round 4, M 32 | round 4, M 64 |
|---|---|---|---|---|---|
| TensorE | matmuls (incl. transposes) | 768 | 768 | 816 (512 gate/up + 256 down + 32 gather + 8 transposes + 8 scatter) | 816 |
| | projected | ~20 us | ~20 us | ~22 us | ~22 us |
| VectorE | instructions | 52 | 100 | 55 | 71 |
| | per-lane elements | 25,600 | 51,200 | 18,688 (gate/up 8,192, down 8,192, SwiGLU 512, evacuations 1,792) | 27,136 (down 16,384) |
| | projected (1.04 / 1.3 ns per element) | 30 / 37 us | 60 / 74 us | 23 / 28 us | 33 / 40 us |
| GpSimd | instructions / per-lane elements | 47 / 24,064 | 94 / 48,128 | 47 / 16,128 | 63 / 24,320 |
| | projected (0.83 / 1.3 ns per element) | 23 / 35 us | 47 / 69 us | 17 / 24 us | 25 / 36 us |
| ScalarE | compute instructions | 1 (silu) | 1 | 1 (silu) | 1 |
| DMA | bytes (weights + scales + per-item rows) | 13.2 MB | 13.4 MB | 12.98 MB | 12.98 MB |
| | projected | ~37 us | ~37 us | ~36 us | ~36 us |
| per item | projected (overlap) | DMA + compute serialized: ~70-100 us (measured, all-in: 101 / 139 us per expert) | | max(DMA, VectorE) + ~2 us barrier: ~38 us | ~38-42 us |

Per call on the critical rank (layer 3, Probe-3 routing: M 32 = 5 experts with <= 3 rows each = 5 items; M 64 = 8
experts with <= 6 rows = 8 items): prologue ~25 us (item 0's gate|up stream) + items + router / affinities / items /
shared shard (~0.06-0.1 ms) -> **M 32: ~0.30-0.32 ms** (round 3: 0.505 ms, target <= 0.45), **M 64: ~0.43-0.46 ms**
(round 3: 1.115 ms, target <= 0.66). The projection is a model, not a measurement: the post-round probe runs
`bench_moe.py --kinds moe_partial --impls dense_local,fp8_active --M 8,32,64`.

### Validation (CPU, `glmflash/neuron/tests/test_moe_fp8.py`, rows `logs/moe/fp8_rows.jsonl`; no device)

| check | cases | result |
|---|---|---|
| work items vs a torch-indexing construction | M 8 / 32 / 64 x routings none, partial, all 9, hot, every expert from every row, random 8-of-9, 2 seeds | bitwise equal (G, GT, affR, item_e, n) |
| gather / scatter as the kernel computes them | M 32 / 64, all 9, hot, full | bitwise the indexed rows / columns |
| NKI simulator, synthetic experts | T 8 / 32 / 64 x none, partial, all 9, hot | none: exactly 0; others <= 1e-4 (fp32 summation order) |
| NKI simulator, real weights + router (fp32 gate) + shared shard (bf16 out) | layers 3, 44; M 8 / 32 / 64; critical EP32 rank + fewest / most-active ranks; + a hot expert on the critical rank's experts (M 32 / 64) | see `logs/moe/fp8_rows.jsonl`: bf16-output level (~3-5e-3), routing agreement 1.0 |
| neuronx-cc NEFF + BIRSim | T 8 / 32 / 64; all 9, partial, hot, none | none: exactly 0; others <= 1e-4 |
| DMA rule at trace time (simulator) | T 8 partial, T 32 hot | every runtime-offset DMA of the device-proven forms; count = 2 x (67 + 79 x items) |
| self-test cases emulated on CPU (`test_selftest_cpu.py`) | M 32 / 64 x router, all 9, hot; EP ranks 0 and 16 | <= 1e-4; a dropped work item -> FAIL code 23 |

## Round 7: block-interleaved stationaries, fused scale-accumulate (`moe_fp8_nki.moe_fp8_rows_tkg`, refined)

Hypothesis `r7-blockinterleaved-fused-evac`. Round 6's device profile of round 4's kernel (M 64, 8 active experts,
0.884 ms per call; `campaigns/glm8k1k/round6/probe/r4_moe_kernel_m64_devprof_summary.json`) has GpSimd as the busiest
unit (~0.52 ms of instruction time per core over ~530 adds, ~1 us each) and every unit only 50-66% busy. Each
128x128 block partial has its own fp32 scale and round 4 put 16 blocks side by side in one PSUM tile, so the scale
varied along the free dim: VectorE multiplied the tile by a broadcast scale tile into `tmp`, then GpSimd added `tmp`
into the accumulator, and through the 4-slot PSUM / `tmp` rings that GpSimd leg paced TensorE and the next item's
weight refills.

**Change (one kernel, refined in place; the default 0 < M <= 64 path).**
- *Block-interleaved stationaries.* One stationary takes every 8th column of a 1024-column window (8 consecutive
  128-blocks): stationary(t)[k, q] = W[k, window + 8q + t], t = 0..7, the single-free-dim AP `[[row, 128], [8, 128]]`.
  Output partition q holds feature window + 8q + t, whose block is q // 16, so every block scale is a per-partition
  [128, 1] column of the whole PSUM tile [128, 8 (t), cols]. The handoff's [128, 8, 16] view (16 contiguous columns of
  each block) is rejected by neuronx-cc's BIR verifier ("RHS AP can only have one free dimension"); the stride-8 view
  has the same scale columns and the same 816 matmuls per item, compiles with no inserted copy and is issued at the same
  72 ns interval as a contiguous stationary in the perf-sim. The two-pass fallback (step 7) was NOT used.
- *Per-partition scale columns* built at load time (`gu_scale_cols`: [E_L, 2*128*32*2], element (p, q, kb, g) =
  s_gu[kb, 16g + 8p + q // 16]; `dn_scale_cols`: [E_L, 128*16*4], element (q, ib, G) = s_dn[ib, 8G + q // 16]); the
  kernel reads them per item with round 4's DMA form (`enx` / `eid`, partition step 64), 48 KB per item and program
  instead of round 4's 384 KB of replicated rows. Round 4's rows are built only for the control (`round4_scales`).
- *Fused accumulate.* One VectorE `scalar_tensor_tensor(acc = psum * col + acc)` per (kb, g) tile [128, 8, Tb] and
  per (ib, G) tile [128, 8, M]; the first gate|up block row is a scaled write (`tensor_scalar`, the column); the gate /
  up accumulators alternate and the four down-window accumulators rotate, so no two consecutive instructions
  read-after-write the same tile. The `tmp` ring and all GpSimd partial adds are gone; the arithmetic per partial is
  round 4's (fp32 multiply, then fp32 add; kb / ib ascending; items in list order): simulator and BIRSim outputs are
  bitwise round 4's.
- *Un-permute.* Gate|up: SwiGLU x slot weight runs on the permuted [q, t, s] layout (one bf16 rounding); the bf16
  TensorE transposes give ps_t[s, 128t + q] and the PSUM -> SBUF copy writes it to hs[s, 8q + t] (a strided VectorE
  write), so hs, the scatter and hf are round 4's (natural order). Down: acc_y[q, G, t, m] is y^T of h = 1024G + 8q + t,
  so one static output DMA (`[[8M, 128], [1024M, 4], [1, 8M]]`) writes parts [2, H, M] in natural order; the callers
  and every CPU hook see round 4's output.
- *PSUM ring.* The 4 ring banks rotate as 8 half-bank gate|up slots (TensorE runs up to 8 block rows ahead of the
  evacuation) and 4 (M 64) / 8 (M <= 32) down slots; consecutive tiles sit in different banks.
- *DMA issue.* The down weights are issued at the top, before any refill (round 4's order); GT / affR / the down scale
  columns move to the Scalar queue, so the triggers per item are 40 SP / 39 ACT (round 4: 43 / 36). The next item's
  gather matmuls move to right after the gate|up matmuls (TensorE works during the SwiGLU).
- *Not used.* The handoff's conditional ScalarE route (`activation(copy, scale=col)` + a GpSimd add for a fraction of
  the down tiles) was built and compiled: at M 64 VectorE is modeled at 63.5 us busy, below the item's 69.0 us DMA
  time, and routing the last down window that way lengthened the item (72.0 vs 69.1 us: 8 GpSimd adds at 2.7 us each);
  ScalarE keeps only the silu. SBUF-only SwiGLU pieces stay on VectorE: neuronx-cc rejects `tensor_scalar` on GpSimd
  ("ISA validation failed: opcode_engine_check").
- Unchanged: `row_items` / Tb 16 / the trip count / the prologue / the `fori_loop` and its barrier; weight bytes (12.58
  MB per item and program, only the item's own expert); every runtime-offset DMA form; the self-test cases; the
  service, waves, lockstep and the 62 ms cap probe. Round 4's kernel stays callable as the non-default control
  `moe_fp8_r4_nki.moe_fp8_rows_tkg_r4` (`IMPLS["ffn_partial"]["fp8_rows_r4"]`, `bench_moe.py --impls fp8_rows_r4`).

### Per-item, per-engine table from the compiled NEFFs (round 4 vs round 7; one LNC program, Tb = 16)

Rows from neuronx-cc's perf-sim of the `fori_loop` body (`--enable-perf-sim`, `Block1_LoopBody_1`, core nc00; one
iteration = one work item), `test_moe_fp8.py` (d) inputs (synthetic, all 9 experts active); regenerate with
`GLM_MOE_FP8_ROWS=rows.jsonl pytest glmflash/neuron/tests/test_moe_fp8.py -k neff_compile` then
`python3 -m glmflash.neuron.bench.moe_neff_table rows.jsonl` (the rejected column came from the same compile with the
window enabled, before it was removed). "Modeled busy" is the sum
of the model's instruction durations; the model lists all HWDGE triggers in one serial queue and is pessimistic on
GpSimd (round 4: modeled 96.9 / 138.9 us per item at M 32 / 64 against ~75-80 / ~95-100 us measured in the engine).

| engine | quantity | round 4, M 8 | round 7, M 8 | round 4, M 32 | round 7, M 32 | round 4, M 64 | round 7, M 64 | rejected: round 7, M 64 + ScalarE / GpSimd window |
|---|---|---|---|---|---|---|---|---|
| TensorE | matmuls (incl. transposes) | 816 | 816 | 816 | 816 | 816 | 816 | 816 |
| VectorE | instructions | 47 (TensorTensor 42, TensorScalarPtr 2, TensorCopy 3) | 103 (TensorScalarPtr 98, TensorTensor 2, TensorCopy 3) | 55 (TensorTensor 50, TensorScalarPtr 2, TensorCopy 3) | 103 (TensorScalarPtr 98, TensorTensor 2, TensorCopy 3) | 71 (TensorTensor 66, TensorScalarPtr 2, TensorCopy 3) | 103 (TensorScalarPtr 98, TensorTensor 2, TensorCopy 3) | 95 (TensorScalarPtr 90, TensorTensor 2, TensorCopy 3) |
| | fused scale-accumulates (STT + first-kb tensor_scalar) | 0 | 96 | 0 | 96 | 0 | 96 | 88 |
| | per-lane elements | 7,744 | 7,744 | 18,688 | 18,688 | 27,136 | 27,136 | 23,040 |
| | modeled busy (us) | 15.4 | 43.4 | 27.9 | 54.7 | 39.2 | 63.5 | 56.4 |
| GpSimd | instructions / per-lane elements | 39 / 6,016 | 0 | 47 / 16,128 | 0 | 63 / 24,320 | 0 | 8 / 4,096 |
| | modeled busy (us) | 36.9 | 0 | 88.9 | 0 | 132.6 | 0 | 21.9 |
| ScalarE | compute instructions (silu + 2) | 3 | 3 | 3 | 3 | 3 | 3 | 11 |
| DMA | runtime-offset triggers, SP / ACT | 43 / 36 | 40 / 39 | 43 / 36 | 40 / 39 | 43 / 36 | 40 / 39 | 40 / 39 |
| | bytes (weights + scales + per-item rows) | 12.99 MB | 12.64 MB | 12.99 MB | 12.64 MB | 12.99 MB | 12.64 MB | 12.64 MB |
| | modeled DMA span (us) | 69.9 | 69.0 | 69.9 | 69.0 | 69.9 | 69.0 | 69.0 |
| per item | modeled span (us) | 69.9 | 69.0 | 96.9 | 69.0 | 138.9 | 69.1 | 72.0 |

Whole program (`nc00/sg00/instruction_stats.txt`, M 32 / 64): MATMUL = LDWEIGHTS = 848 (32 prologue gather + 816 per
item) in both kernels; scalar_tensor_tensor (`0x9d`) 94, TENSOR_SCALAR 4, TENSOR_TENSOR 2 (round 4: TENSOR_TENSOR 97 /
129); EVENT_SEMAPHORE 95 (round 4: 148 / 151); COPY 1 / CAST 3 in both (no copy inserted for the strided
stationaries).

Projection (a model, not a measurement): the item drops from GpSimd-bound (round 4: 88.9 / 132.6 us of modeled GpSimd
per item) to bound by its DMA stream (~69 us modeled; round 4's in-engine DMA was active ~62 us per item at M 64), with
VectorE at 54.7 / 63.5 us under it. On the critical rank (5 items at M 32, 8 at M 64, prologue ~25 us, router /
affinities / items / shared shard ~0.06-0.1 ms): **M 32 ~0.38-0.45 ms, M 64 ~0.55-0.65 ms** if the device lands at the
modeled DMA bound (round 4: 0.50 / 0.89 ms; targets 0.40 / 0.50). The post-round probe measures it:
`bench_moe.py --kinds moe_partial --impls dense_local,fp8_active,fp8_rows_r4 --M 8,32,64`.

### Validation (round 7; CPU, `glmflash/neuron/tests/test_moe_fp8.py`, rows `logs/moe/fp8_rows.jsonl`; no device)

| check | cases | result |
|---|---|---|
| scale columns vs explicit loops (`gu_scale_cols`, `dn_scale_cols`) | every (p, q, kb, g) / (q, ib, G) | bitwise; partition q's 8 features all in block q // 16 |
| numpy emulation of the refined dataflow (stride-8 columns, scale columns through the kernel's DMA patterns, fused fp32 order, hs un-permute, output DMA pattern) | T 8 partial, T 32 all 9, T 64 hot | bitwise equal to an emulation of round 4's two-pass dataflow; <= 1e-4 vs the fp32 reference |
| NKI simulator, synthetic experts, refined vs round 4 on identical inputs | T 8 / 32 / 64 x none, partial, all 9, hot | bitwise equal; none: exactly 0; others <= 1e-4 vs the fp32 reference |
| NKI simulator, real weights + router (fp32 gate) + shared shard (bf16 out), refined vs round 4 | layers 3, 44; M 8 / 32 / 64; critical EP32 rank + fewest / most-active ranks; a hot expert on the critical rank (M 32 / 64) | 18 rank cases (0-9 active experts) + 4 hot: bf16 outputs bitwise equal to round 4's; rel err 2.3e-03-4.6e-03 vs the fp32 reference (hot: 2.7e-05-8.9e-05), routing agreement 1.0 |
| neuronx-cc NEFF + BIRSim, refined and round 4 compiled on identical inputs | T 8 all 9; T 32 partial, all 9, none; T 64 all 9, hot | BIRSim outputs bitwise equal; none: exactly 0; others <= 1e-4; loop body: 816 Matmult, 98 TensorScalarPtr (96 fused + 2 clamps), no GpSimd instruction, 3 ScalarE activations |
| DMA rule at trace time (simulator) | T 8 partial, T 32 hot, T 64 hot | every runtime-offset DMA of the device-proven forms; count = 2 x (67 + 79 x items); SP / ACT = 2 x (35 + 40 n) / 2 x (32 + 39 n) |
| default path | `ffn_auto` 0 < M <= 64 -> `ffn_fp8_active` -> `moe._FP8_ACTIVE` (the refined kernel, round 7 scale columns) | the control is reachable only through `fp8_rows_r4` |
| static (`tests/test_round7_static.py`) | scope vs the round-7 contract, imports, DMA forms in source, the control = round 4's file byte for byte, defaults | pass |

## Active-expert decode kernel (round 3, `fp8_active`; replaced in round 4 by the routed-row kernel above)

Decode calls see M = 4 DP groups x decode bucket = 32 (bucket 8) or 64 (bucket 16) gathered rows; `dense_local`
dequantizes all 9 local experts to BF16 on every call (1.16-1.32 ms at M 32 / 64). `ffn_auto` routes 0 < M <= 64 to
`ffn_fp8_active` (router + `local_affinities` as before, then `routed_fp8_active`, + the shared shard); larger M are
unchanged (`dense_local` / `cte_hybrid`: the prefill path is untouched).

- **Wrapper** (`routed_fp8_active`, in-graph, static shapes): `active_list(aff)` builds the ascending list of the
  active local experts (some row's affinity != 0) followed by the inactive ones, and their count n, with fp32
  bookkeeping (clamped to [0, E_L) / [0, E_L] as insurance for the DMA offsets); `kernel_args` passes x^T, 2-D views
  `[E_L, H*2I]` / `[E_L, I*H]` of the FP8 experts (no copy), the replicated scales `w_gu_sr` / `w_dn_sr` and the
  per-call replicated affinities `affR [E_L, 128*M]`; the kernel runs on the LNC2 grid and the two programs' fp32
  partials are summed in fp32.
- **Kernel** (round 2's validated numerics and tiling): program p owns the intermediate half [p*I/2, (p+1)*I/2) of
  every active expert, so both programs run n iterations. Per iteration: gate/up as 128x128 FP8 block (stationary) x
  x^T block (moving) matmuls into fresh fp32 PSUM, each partial times its fp32 block scale (VectorE) and accumulated in
  fp32 (GpSimd); `silu(min(g, 10)) * clamp(u, -10, 10) * aff` in fp32 with ONE bf16 rounding; the down projection by
  the same block-partial scheme into an fp32 y^T accumulator. Inactive experts are never visited and add exactly 0.
- **DMA forms (the round-2 device fault).** Round 2's kernel faulted on its first call with an out-of-bound indirect
  DMA (`campaigns/glm8k1k/round2/DECISION.md`); the CPU simulator and BIRSim did not show it. Suspects: the expert id
  read on chip with `tensor_copy` at the `fori_loop` register offset, and runtime-offset DMAs over 3-D views with a
  stride-0 partition pattern. This kernel uses only the device-proven Qwen round-12 forms:
  - expert id: HWDGE `dma_copy` from the HBM list `act [E_L, 1]` with an SBUF counter `pos` as `scalar_offset`
    (memset 0 before the loop, `tensor_scalar` +1 at the end of the body);
  - weights, scales, affinities: HWDGE `dma_copy` from a 2-D HBM view `[E_L, row]` with `scalar_offset=eid`,
    `indirect_dim=0` and a two-level pattern `[[row_step, partitions], [1, n]]` with a non-zero partition step, inside
    one expert's row; gate and up halves are separate DMAs per 128-row H block (64 + 8 weight DMAs per expert and
    program, Sync / Scalar queues alternating). Scales and affinities are needed on every partition, so they are
    replicated in HBM (scales once at load time: +7.1 MB per MoE layer and rank, ~0.3 GB for 42 layers; affinities
    per call: 37 KB at M 64), never broadcast by a stride-0 partition DMA;
  - trip count: `register_load` + `nl.fori_loop(0, n_reg, body)`; every loop-written buffer is allocated before the
    loop.
  `glmflash/neuron/tests/test_moe_fp8.py::test_runtime_offset_dmas_follow_the_device_proven_forms` records every DMA
  at trace time (simulator) and checks these forms; `tests/test_round3_static.py` checks them in the source.
- **Startup self-test** (`glmflash/service/selftest.py`): every rank runs this kernel at M 32 and 64 on its own layer-3
  shard (the layer's real router routing + all 9 experts active) against the fp32 reference before warm-up and exits
  with a distinct code on a failure (moe_m32 fail/error/timeout 20/21/22, moe_m64 23/24/25), so a device fault costs
  minutes, not the 60-minute warm-up stall of round 2.

CPU validation (`glmflash/neuron/tests/test_moe_fp8.py`, rows `logs/moe/fp8_active.jsonl`; no device):

| check | cases | rel err vs fp32 reference |
|---|---|---|
| NKI simulator, synthetic experts | T 8/32/64 x 0/5/9 active | 0 active: exactly 0; others 1.3e-5 - 7.1e-5 |
| NKI simulator, real weights + router + shared shard (bf16 out) | layers 3, 44; M 8/32/64; critical EP32 rank + fewest/most-active ranks (0-9 active experts) | 2.4e-3 - 4.6e-3 (the bf16 output rounding), routing agreement 1.0 |
| neuronx-cc NEFF + BIRSim | T 8/32/64, 0/4/5/9 active | 0 active: exactly 0; others 5.7e-5 - 1.0e-4 |
| self-test cases emulated on CPU (`test_selftest_cpu.py`) | M 32/64, router / all 9 active, EP ranks 0 and 16 | 5.5e-7 - 9.8e-5 |

Device timing: not measured by the implementer (no device outside the protected evaluator); the post-round probe runs
`bench_moe.py --kinds moe_partial --impls dense_local,fp8_active --M 8,32,64`.

## Device findings (this campaign)

- **`torch.cond` compiles on the lite route but evaluates both branches.** `cond(pred, heavy, light)` costs the
  heavy branch whatever pred is (7.67 ms heavy alone, 8.16 / 8.15 ms with pred true / false;
  `logs/moe/cond_cost.log`). A static-capacity fast path with an exact dense fallback under `torch.cond` therefore
  costs fast + dense (M = 4096: 38.8 ms vs 14.5 dense; M = 16384: 151 vs 104). `torch._higher_order_ops.while_loop`
  fails to lower: `_StableHLOError` in `_lower_fx_to_stablehlo` (`logs/moe/probe_while.log`). Data-dependent work
  skipping needs an NKI kernel with a hardware loop (as `cte_hybrid` does).
- **Integer compares / reductions are ~36x slower than fp32**: the [2048, 4096] `(csum <= i).sum(1)` takes 4.31 ms
  in int32 and 0.12 ms in fp32 (`logs/moe/micro2_4096.log`). Keep index bookkeeping in fp32 (exact below 2^24).
- In composed graphs, dynamic-index ops degrade badly: a per-slot `scatter` of row ids plus `index_add` combine took
  725 ms at M = 4096, a gather-based combine 365 ms, a one-hot-matmul dispatch 356-385 ms, while each primitive alone
  is 0.04-1.9 ms (`logs/moe/{micro,micro3,bisect,f32}_*.log`). `index_add` of 2048 rows: 1.89 ms;
  `index_put` (distinct rows): 0.36 ms; row `index_select`: 0.29 ms per 2048 rows.
- The best static-capacity sorted-slot design (`cap_sorted`: slots sorted by load, capacities from the harmonic
  bound, fp32 compare-based dispatch, `index_put` combine) reached 18.5 ms at M = 4096 (dense 14.5-16.6) and 66.6 ms
  at 16384 (dense 102) *without* any exact fallback; with the only available fallback (`torch.cond`) it lost
  everywhere. It was removed from the module.
- dense_local is superlinear above M = 4096 (EP32 31.4 -> 102.3 ms from 8192 to 16384; EP16 28.3 -> 100.8 ms from 4096 to 8192). The cte_hybrid M = 1024 EP32 point (5.97 ms) is above its M = 2048 point (5.29 ms) with the same 9 active blocks: run-to-run noise on a loaded host.

## Engine integration notes

- One compiled graph serves all ranks (rank-dependent data is `slot_ids`, round 13, and the weights; `e0` before).
  Compile times (first compile,
  loaded host): `dense_local` MoE 12-30 s (M <= 1024), 40-65 s (M >= 4096); `cte_hybrid` 7-12 s at any M; router
  ~3 s; dense FFN ~3 s.
- `cte_hybrid` (round 15: a non-default control) needs `nkilib` / `libtorch_neuronx_lite.nki` (round 15: nkilib's
  `moe_cte` and mapping kernels called directly, built at import; rounds 1-14 imported them through the image's
  vLLM-Neuron helpers) and LNC2. T <= 16384 per call (raise above); rows are padded internally to a multiple of 256.
- `fp8_prefill` (round 15) needs the same packages; 0 < M <= 16384 per call (raise above); any M (no padding of the
  rows: the tile list pads with -1).
- The op contains no collective; the caller reduce-scatters the partial over the world (round 13: fp32 partials, an
  fp32 sum; rounds 1-12: a sum of 32 bf16 partials).
- Pad rows: zero rows route to *some* experts (sigmoid(0) + bias), so they cost real work in `cte_hybrid`
  (active blocks); results for pad rows are garbage-but-finite and must be dropped by the caller. A `live` row mask
  (zero the routing weights of pad rows before `local_affinities`) would remove that work; not implemented.

## Open issues

- `cte_hybrid`'s ~4.3 ms floor is the per-call FP8->BF16 dequant of all local experts (226 MB -> 503 MB) plus the
  kernel's fixed cost; round 15's `fp8_prefill` kernel removes it (block dequant once per active expert on chip).
- Decode (dense_local) streams 226 MB per layer in ~1.16 ms (~195 GB/s); far from HBM bandwidth. Round 3 adds the
  active-expert decode kernel (`fp8_active`, above); its device time is the post-round probe's to measure.
- Routing statistics come from normed embeddings, not real hidden states; real-text skew could raise the critical
  rank's active blocks (cte_hybrid cost grows ~0.35 ms per extra block).
- Load imbalance across ranks: round 13 replaces the contiguous placement by the shipped placement table (9 per rank,
  "Expert placement (round 13)"); round 12's hot-expert replicas (10 slots) were nondeterministic on device and are
  not used.

## Expert placement (round 13)

Plan step 1, done deterministically (HANDOFF round 13; Tick 13, `campaigns/glm8k1k/round13/tick13/`).

- **Table.** `ops/moe_placement.json` is a byte copy of the shipped
  `campaigns/glm8k1k/round13/tick13/placement_r13.json` (fitted on round 12's seed-1 routing dump, validated on seed
  0, the evaluator's prompts), never recomputed.
  `moe_placement.py` loads it once per process and validates the header (version 2, 288 experts, 32 EP ranks, 9 per
  rank, 0 replicas), the layer keys "3".."44" and, per layer, that the 32 lists of 9 ids are a partition of 0..287.
- **Placement.** Per MoE layer L, EP rank r (the rank within the replica, 0..31; both replicas use the same table)
  holds `experts(L, r)` in table order: slot s of `w_gu` / `w_dn` (+ scales) is expert `experts(L, r)[s]`, and
  `slot_ids` [9] fp32 holds those global ids. `shard_ffn` raises for a MoE layer at world != 32 (no contiguous
  fallback). No replica slot: every kernel keeps round 11's shapes (E_L = 9; `row_items`, the routed-row kernel and
  `cte_hybrid` unchanged).
- **Slot -> global id bookkeeping.** `local_affinities_dense` (decode) / `local_affinities` (prefill) compare the
  routing ids, cast to fp32, with `slot_ids` and select the weights with `where`: one nonzero term per (row, slot),
  exact; no integer compare, scatter or host read; one graph for all ranks. The plain-Python reference
  `python_affinities` maps the same routing from the table's lists; the CPU tests and the startup self-test
  (`moe_m32_router` / `moe_m64_router`: the production mapping runs on device in the kernel's region) require the two
  to agree bit for bit.
- **Effect (Tick 13, evaluator prompts, 8 rows / group).** Mean per-rank max of active experts 6.335 -> 5.833 (M 32),
  7.529 -> 7.063 (M 64); modeled wait at the world combine 179 -> 149 us per layer. The CPU replay of the routing dump
  through the production mapping reproduces the table's statistics (`glmflash/neuron/tests/test_moe_placement.py`).
- **fp32 partials.** `ffn_partial` returns fp32: the routed part is fp32 already (kernel / dense_local / cte_hybrid),
  the shared / dense shard keeps its down-projection GEMM output fp32 (`.float()` directly after F.linear: neuronx-cc
  then keeps the product fp32, Tick 10), and the sum has no final cast. The world reduce-scatter sums the 32 fp32
  partials (its order differs by destination rank: fp32 makes the rounded result insensitive to it, round 12's Probe:
  deterministic, the isolation check's marginal prompt passes in every DP group) and `mhc.hc_post` takes the fp32 sum
  with one bf16 rounding at its output.
- **Validation (CPU).** `glmflash/neuron/tests/test_moe_placement.py`: byte identity and integrity of the table (42 x 32
  x 9), corrupted tables rejected, the mapping against the Python reference, the exact split over >= 1000 random
  routings (the 32 ranks' affinities scattered back sum exactly to the full routing), the 32 ranks' fp32 partials
  summing to the full MoE with synthetic experts, `shard_ffn`'s table order on the real checkpoint, world != 32
  raising, one traced graph for all ranks. The device check is the startup self-test.

## Prefill FP8 grouped-GEMM kernel (rounds 15-16, `fp8_prefill`; `moe_fp8_prefill_nki.moe_fp8_prefill`)

Plan step 3 (HANDOFF rounds 15 and 16, Tick 15b `campaigns/glm8k1k/round15/tick15b/`, Tick 16). Round 15's kernel
(candidate `ae8eaca`) did not compile inside its production regions (`campaigns/glm8k1k/round15/DECISION.md`); round 16
keeps its mapping, numerics, DMA forms and LNC2 split and bounds its SBUF (below). The retained prefill path (`cte_hybrid`: the
in-graph transient BF16 copy of all 9 local experts every call, then nkilib's per-256-row-block kernel that re-reads each
block's expert) took 11.97 / 5.9 ms per MoE layer at M 16384 / 4096 on the critical rank. `ffn_auto` now sends every MoE
call with M > `AUTO_DENSE_MAX_M` (1024 at E_L 9; the served M is 4 groups x 4096 = 16384) to `ffn_fp8_prefill`:

    sh  = shared_partial(x)                    # fp32 (unchanged)
    aff = local_affinities(router(x), slot_ids) # fp32 [M, 9] (unchanged)
    tok, trips = prefill_tiles(aff)            # nkilib find_nonzero_indices + indexed_flatten, 128-row tiles
    out = moe_fp8_prefill(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips)   # = sh + routed, fp32

No in-graph dequant of `w_gu` / `w_dn` and no in-graph `+ sh` (the kernel starts its output from `sh`: one HBM->HBM copy
of 134 MB per program instead of reading routed + sh and writing their sum, 805 MB in the graph). The weights are
today's one FP8 copy (`w_gu` [9, 4096, 4096], `w_dn` [9, 2048, 4096] + their natural block scales `w_gu_s` / `w_dn_s`),
shared with the unchanged decode kernel; no new load-time tensor.

### The mapping (`prefill_tiles`)

The same nkilib kernels the inherited helpers wrapped (`nki.jit()` of `find_nonzero_indices` / `indexed_flatten`, built at
import), on the mask (aff != 0) padded to Tm = max(2048, ceil(M / 2048) * 2048) rows and 10 columns (one zero column:
the mapping needs an even count): slot e's routed rows, ascending, fill tiles [first_e, first_e + nt_e) of
`tok` [NTr, 128] int32 (-1 pads), then ONE all -1 sentinel tile (the row loop's last prefetch reads it); `trips` [27, 1]
int32 holds active_e, nt_e = ceil(rows_e / 128) and first_e = sum_{e' < e} (nt_e' + 1) (fp32 bookkeeping: exact
integers). NTr = 9 ceil(M / 128) + 9 holds every affinity matrix (1161 rows at M 16384). Bitwise equal to a plain-Python
construction on every routing class and M 1 .. 16384 (`test_moe_fp8_prefill.py` (m)).

### The kernel (round 16: a sliced 32 KiB panel)

LNC2 split with no cross-program sum: program p computes gate|up for the intermediate half [1024 p, 1024 (p + 1)) of
every routed row of an expert and scatters h (bf16) by row id to a shared-HBM scratch plane; one `core_barrier` per
slot; program p then computes the down projection over the full I for the hidden half [2048 p, 2048 (p + 1)) and
read-modify-writes those output columns (disjoint per program; the accumulation order is fixed, so the output is
bitwise deterministic and independent of how other rows route).

Round 15 dequantized a program's whole gate|up half into one resident BF16 panel [128 h, 32 kb, 2, 1024] (128 KiB per
partition, 176 KiB of buffers in all). Round 16 dequantizes each active expert's FP8 bytes once into a **32 KiB panel
slice** and runs every tile of the slot through each slice: gate|up in four I-slices (k < 4: gate and up columns
[1024 p + 256 k, + 256) side by side, so one tile's gate|up of a slice is ONE 512-wide matmul group in one PSUM bank),
down in two H-slices (k < 2: output columns [2048 p + 1024 k, + 1024)). The slices partition the expert's bytes (every
byte read once per call: the DMA trace below) and change only the loop order: every h element is still one PSUM group
over all 32 kb (ascending), every y element one group over all 16 ib, out = sh then the slots in slot order, so **the
output equals round 15's kernel bit for bit** (the simulator, 7 routings x shapes incl. M 1, 127, 129, 1025).

Per slot s (static loop; sequential, never nested, single-level `fori_loop`s, two `register_load`ed trip registers
reused by all 108 loops):

| loop | trips | what (per program) |
|---|---|---|
| GUw(s, k), k < 4 | active_s (0 / 1) | load tile first_s's ids and rows (the gather overlaps the weight stream); the slice's 128 block scales (partition 0, nkilib's `nc_stream_shuffle` broadcast); stream the slice: 8 static DMAs of 4 kb block rows x (gate 256 \| up 256) FP8 (2.1 MB) through a 4-slot ring; dequantize each 128x128 block once into the panel [128 h, 32 kb, gate 256 \| up 256] (32 KiB / partition): VectorE one `tensor_tensor` per ring slot (16 blocks, stride-0 broadcast of the block scales; 6 of 8 slots), ScalarE one `activation` copy x scale (bias -0.0) per block (2 of 8); then the tile's 32 transposes -> x^T |
| GU(s, k) | nt_s | read ids of tiles j / j+1 (HWDGE scalar-offset `tok` reads by SBUF counters); gather tile j+1's rows (SWDGE, pads skipped); gather tile j's routing weights (address row*9 + s, nkilib's form); 32 matmuls (x^T stationary, the panel's 512-wide gate\|up row of kb moving) into one PSUM bank; SwiGLU in fp32 x the routing weight, ONE bf16 rounding; scatter the slice's 256 h columns to plane s % 3; LAST, tile j+1's 32 transposes -> x^T |
| core_barrier | static | both programs' h of slot s written |
| DNw(s-1, k), k < 2 | active | tile first_{s-1}'s h rows; the slice's scales; stream the slice: 8 DMAs of 2 ib block rows x 1024 (2.1 MB); dequantize into the panel [128 i, 16 ib, 1024] (the same 32 KiB); the tile's 16 transposes -> h^T |
| DN(s-1, k) | nt | ids of tiles j / j+1; gather tile j's old output rows (the slice's 1024 columns, fp32) and tile j+1's h rows; 2 x 16 ib 512-wide matmuls (h^T stationary), old += y (VectorE fp32); 16 transposes of tile j+1; scatter the rows back |

The down phase of slot s-1 runs after the gate|up phase of slot s, so its in-loop prefetch never reads a plane still
being written, and three planes make one barrier per slot enough. The planes are three separate tensors: with one
[3M, I] tensor and a static plane offset, a -1 pad id addressed the previous plane's last row (a valid address, so
`oob_mode.skip` did not skip it; NOTES.md round 15).

**Resident SBUF** (`moe_fp8_prefill_nki.sbuf_plan`; all allocated before the loops, none depends on M): panel 32 KiB,
FP8 ring 8 KiB, rows 8, x^T 8, h rows 4, h^T 4, old 4, SwiGLU 2.5, scales 1, ids / counters / trips < 0.2: **71.6 KiB
per partition** (round 15: 176 KiB; SBUF_BUDGET 96 KiB is the hard cap the tests check). PSUM: 5 banks per row-loop body.

Two allocator rules (both the standalone NKI flow and the region flow run walrus with `--allocator coloring --policy 3
-O2`; NOTES.md round 16):
- **The tiles a row loop reads but only a weight loop writes (panel, x^T, h^T) get one full write before the loops.**
  A weight loop runs 0 or 1 times, so without it the row loops' reads reach the kernel's entry, and the allocator kept
  those tiles live from the start of the enclosing region: in the KDA prefill layer region the panel blocked the
  attention kernels' SBUF and the kernel's scale tile could not be placed ([NCC_IGCA040], as round 15's). With the three
  memsets (~45 KiB per partition once per call) that region compiles with fewer SB spills than the retained code's.
- **The loop-carried x^T is written last in its body.** With the h scatter after the next tile's transposes (round 15's
  order), the coloring allocator placed the scatter's [128, 1] offset tile on x^T's bytes: BIRSim [NCC_ISIM019]
  uninitialized read at H 4096 when an expert has >= 2 tiles (the simulator cannot see it; on device it would corrupt a
  few x^T values of every later tile, an error a rel-err self-test need not catch).

### Region compiles (device-free, `scripts/region_compile_gate.py`)

The lite native backend compiles the production regions on meta tensors (trn2, LNC2; no NRT, every cache under /tmp),
with a debug-level neuronx-cc log for the SBUF allocator's report. Calibration on round 15's candidate reproduces its
device failures exactly: ffn_partial M 4096 [NCC_IGCA040] at the scale broadcast after 8 + 8 SB spills, M 16384
[NCC_INLA001] (a spill save / reload of its panel across loop bodies, 236 + 265 SB spills), the self-test region M 4096
[NCC_IGCA040] at the same instruction as the device log; the retained code's KDA layer region compiles (671 / 628 SB
spills of XLA tensors). Round 16's kernel: see "Evidence".

### Evidence (round 16; CPU: NKI simulator, neuronx-cc + BIRSim, perf-sim, device-free region compiles)

`glmflash/neuron/tests/test_moe_fp8_prefill.py` (101 tests), `scripts/region_compile_gate.py`, the self-test's CPU
emulation (`glmflash/neuron/tests/test_selftest_cpu.py`):

- Simulator vs the compiled torch math (bf16(fp8 x s) weights, fp32 GEMM outputs, h rounded once): rel err <= 5.9e-5 over
  36 cases (M 64 .. 4096 x none / partial / all 9 / hot / full (8 of 9 per row) / random / critical-rank-like at the
  production shapes, and H 1024, I 512 at M 1, 127, 128, 129, 255, 640, 1025); unrouted rows bitwise `sh`; bitwise
  repeatable and independent of other rows' routing; **bitwise equal to round 15's kernel** on identical inputs (M 1,
  127, 129, 1025 small; M 300 hot, 700 random, 1025 partial at the production shapes).
- Stream once (every DMA traced under the simulator, every byte address counted): each active expert's FP8 bytes are
  read **exactly once per call** over both programs and all slices, **12,582,912 B = 12.58 MB per program, 25.2 MB per
  active expert**, inactive experts 0; 1536 blocks dequantized per active expert, into the SBUF panel only.
- Resident SBUF (every allocation traced, both programs): 73,348 B = **71.6 KiB per partition**, the same at M 64 / 300 /
  1025, all before the loops (PSUM only inside the bodies).
- NEFF + BIRSim at M 1025 / 4096 / 16384 (critical-rank-like routing at the last two: 1471 / 5889 rows, 15 / 51 tiles,
  9 active experts): routed rel err 2.4e-5 / 3.1e-5 / 3.5e-5, unrouted rows exact; NKI trace + neuronx-cc + BIRSim 22 /
  24 / 39 s; NKI -> NIR at M 1, 129, 1025, 2048, 3001, 4096, 8192, 16384 in ~3.7 s each.
- neuronx-cc perf-sim, per loop body and program (us; engine = union of its modeled intervals):

| body | span | TensorE | VectorE | ScalarE | DMA (one modeled HWDGE track) |
|---|---|---|---|---|---|
| GUw (one expert's gate\|up slice) | 20.1 | 3.9 (32 transposes) | 10.2 | 11.6 | 15.4 (12 DMAs) |
| GU (one 128-row tile, one slice) | 14.9 | 12.8 (32 matmuls of 512 + 32 transposes) | 3.8 | 3.0 | 9.5 |
| DNw (one expert's down slice) | 17.3 | 2.0 | 9.1 | 10.6 | 14.0 |
| DN (one 128-row tile, one slice) | 13.0 | 10.9 (32 matmuls of 512 + 16 transposes) | 2.9 | 1.6 | 10.5 |

  Per call (sum of trips x span, one program): **M 4096: 2.32 ms** (weight phases 1.03, row loops 1.28), **M 16384:
  5.39 ms** (weights 1.03, gate\|up tiles 3.03, down tiles 1.33; TensorE 3.91, DMA 3.82), plus a prologue the loop model
  does not count (the init copy out <- sh, 128 MB per program at M 16384: 0.38 ms modeled, which round 15 shared; the
  round-16 memsets 4 us). Against round 15's model (1.95 / 4.27 ms) the cost is the slicing's re-transposes: every tile's
  x is transposed once per gate|up slice (96 more transposes per tile) and h once per down slice. The model's DMA is
  ~127 GB/s on one track (Tick 15 measured ~287 GB/s for static descriptors on device) and earlier kernels ran 20-30%
  faster on device than modeled. cte_hybrid measured 5.9 / 11.97 ms on device.
- Region compiles (device-free, debug-level compiler logs): the FFN partial and the self-test region at M 4096 and 16384
  compile with **0 SB spills** (0 kernel spills); the prefill layer bodies at the engine's M 16384 (KDA layer; DSA layer
  at C 4096, 8192, 9216) compile with **0 spills of any NKI kernel memloc** (their XLA tensors spill as the retained
  code's do: KDA region 405 / 392 against the retained 671 / 628). Calibration: round 15's kernel fails these exactly
  as on device.
- Composed-step relevance (round 6's lesson): the dequant work is once per active expert (9 x 12.6 MB per program at
  M 16384), not once per 256-row block (28 blocks), and no transient BF16 copy is written; the in-graph `+ sh` is gone.
  The official measure (warm-up `prefill_4096x8192`, TTFT) is the judge.

## Round 18: on-device profile and the row-loop restructure (`moe_fp8_prefill_nki.moe_fp8_prefill`)

Round 18 is the first round whose implementer measured on the device (SUPERVISOR_GUIDANCE-20261120). Device protocol:
- the shared lock held for every run;
- the cores checked idle before and after;
- `timeout` on every run;
- `NEURON_RT_ROOT_COMM_ID` set;
- after each NTFF capture, one plain run on the same core to release the profiler memory.

The isolated runs use one LNC2 core (24), layer 3 and the critical EP rank (12; 5,889 routed rows over 9 experts, 51
tiles at M 16384).

### What the profile showed (NTFF of round 16's kernel alone, M 16384, 2 calls; `neuron-explorer`)

The kernel alone (its inputs prepared once by the production path) takes **8.93 ms**; `bench_moe`'s whole `ffn_partial`
region takes 11.37 ms. The other 2.4 ms are the shared shard, the fp32 router, the slot mapping and `prefill_tiles`.

**Not PE-bound.** TensorE is active ~3.9 ms per call per physical core (the NTFF `active_time` table). Its matmul and
transpose instructions alone cover 3.66 ms (the union of their intervals). That is 40-43% of the ~9.1 ms span, far
from the plan's 80% PE-bound line. The PE also runs at ~half clock for ~35% of the time (`throttle_activity_1`, 50% util limit).

**Per-iteration latency chains.** A row-loop iteration ends with an engine barrier and a DMA drain:

| phase (core 0, one call) | count | median span | of which matmuls | what ends the iteration |
|---|---|---|---|---|
| gate\|up row iteration | 168 | 20.6 us | 8.9 us | ids read (HWDGE) -> affinity gather -> next rows gather (1 MiB SWDGE, lands at ~13 us) -> 32 transposes -> PSUM evacuation -> h scatter -> barrier |
| down row iteration | 84 | 17.0 us | 9.0 us | matmuls -> old += y -> the 512 KiB output-row scatter -> barrier |
| weight phase (to the first row matmul) | 54 | 37.4 us | | 16 FP8 DMAs issued by GpSimd at ~1 us each (256-byte runs of the I-sliced gate\|up layout) and RING-slot reuse, dequant (VectorE 2.29 us per 16-block unit, ScalarE 0.48 us per block), then ~10 us of loop exit / entry |
| prologue (start -> first weight phase) | 1 | **0.95 ms** | | the 18 trip-count loads queued behind the 128 MiB-per-program `out <- sh` copy on the same DMA queue |

**One DMA queue.** Every DMA of the kernel except the HWDGE tok reads goes through `qGpSimdDynamic`:
- the init copy, the weights, the gathers and the scatters;
- so the init copy's ~0.86 ms is head-of-line for whatever follows it.

### The change (round 18; data movement only, every value-producing instruction unchanged)

- **Row ids carried one tile ahead.**
  - The weight phase reads the slot's first two tiles' ids.
  - Each row iteration copies next -> current and reads the tile after next (counter clamped to `tok`'s last row).
  - So the next tile's rows gather is the iteration's first DMA and lands under the matmuls.
  - The routing-weight gather and the h scatter follow it on the queue.
- **Down phase: deferred write-back.**
  - A tile's `old + y` goes to `olds`; its scatter is issued in the next iteration (an expert's tiles partition its rows,
    so it never meets that iteration's gather).
  - The slice's last tile is written back by one static scatter after the row loop; `idd_old` is -1 before the loop,
    so an inactive slot writes nothing.
  - The next tile's h rows are gathered first: the compiler hoists their transposes between the two matmul chunks.
- **Trip-count loads before the init copy.**
- **Counter steps on VectorE.**
- **Tried and dropped:** the init copy on the ScalarE's HWDGE queue (v1). The ScalarE sequencer stays blocked for the
  copy's duration (~755 us), so the first dequant waited just as long.

The `nisa` instructions that produce values are those of round 16, with the same operands, accumulation groups and
engines: the dequant, the matmuls, the SwiGLU, the adds. Only the add's destination tile (`olds`) is new. Resident
SBUF is 75.6 KiB per partition (round 16: 71.6; `olds` 4 KiB plus three [128, 1] int32 tiles); the cap is 96 KiB.
The DMA forms are round 16's: the HWDGE scalar-offset tok read and nkilib's SWDGE vector-offset gathers / scatters
with oob skip, plus static DMAs.

### On-device results (same session, core 24, `device_ms` = NRT device time per call)

| kernel alone, layer 3, critical rank | round 16 | round 18 | bitwise equal |
|---|---|---|---|
| M 16384, real routing (51 tiles) | 8.93 ms | **8.28 ms** (-7.3%) | yes |
| M 4096, real routing (16 tiles) | 4.28 ms | 4.21 ms (-1.6%) | yes |
| M 16384, the self-test's hot-expert routing (159 tiles) | 21.43 ms | 19.15 ms (-10.6%) | yes |
| M 4096, hot-expert routing (40 tiles) | 7.27 ms | 6.74 ms (-7.3%) | yes |

- Per tile: ~116 -> ~101 us (fit over 51 / 159 tiles).
- The ~3.1 ms intercept at M 16384 is unchanged: the 0.86 ms init copy plus 54 weight phases of ~37 us.
- From the instruction traces (core 0, medians): the gate\|up row iteration 20.6 -> 17.0 us, the down row iteration
  17.0 -> 15.9 us. The h-rows-first order changed the down iteration little (v1: 16.0 us).

NTFF summaries (2 calls, both physical cores; `neuron-explorer view --output-format summary-json`):

| NTFF, M 16384 (2 calls) | round 16 | round 18 |
|---|---|---|
| kernel span per call, core 0 / core 1 (us) | 9,088, 8,976 / 9,088, 8,976 | 8,445, 8,315 / 8,445, 8,315 |
| TensorE matrix busy per call, core 0 (us; share of the span) | 3,656 (40.2%) | 3,474 (41.1%) |
| summary: total_time (ms) | 18.75 | 17.47 |
| summary: engine active, PE (ms) | 9.02 | 8.14 |
| summary: engine active, ACT (ms) | 5.51 | 4.45 |
| summary: engine active, DVE (ms) | 5.73 | 5.55 |
| summary: engine active, Pool / GpSimd (ms) | 6.63 | 6.35 |
| summary: engine active, SP / Sync (ms) | 3.08 | 2.12 |
| summary: DMA active (ms) | 9.01 | 7.44 |
| summary: SWDGE / HWDGE dynamic DMA active (ms) | 7.25 / 1.61 | 7.07 / 1.18 |
| summary: HBM read / write (GB) | 2.464 / 0.804 | 2.463 / 0.842 |
| summary: matmul instructions | 77,568 | 77,568 |
| summary: instructions PE / ACT / DVE / Pool / SP | 185,063 / 43,353 / 46,837 / 56,989 / 37,746 | 178,946 / 40,690 / 49,884 / 57,643 / 32,710 |

The summary's time fields cover the 2-call capture window. The per-call span and TensorE busy time come from the instruction trace (`--output-format json`; the union of the TensorMatrix intervals on physical core 0).

The TensorE share rises only slightly (40.2% -> 41.1%) because the TensorE time per call also fell (3.66 -> 3.47 ms): PE instructions stall less in the restructured loops. The remaining span is the ~3.1 ms intercept, and that intercept is not PE work.

Composed (one replica, 32 cores; `campaigns/glm8k1k/round3/probe/region_probe_r3.py --cases prefill:4096:4096
--prefill-iters 2`, rank 0's NRT device time per region). The plain-merge control ran in the same device session:

| composed prefill step, 4096 tokens, ctx 4096 | retained (`cte_hybrid`, round 16 Probe) | round 16 (Probe) | plain merge: round 17 + round 16's kernel (this session) | round 18 (this session) |
|---|---|---|---|---|
| total over 48 regions | 1,691 ms | 1,711.3 ms | 1,711.4 ms | **1,651.2 ms** (-3.5% vs the plain merge, -2.4% vs retained) |
| KDA+MoE layer region, mean of 31 | 38.52 ms | 38.48 ms | 38.48 ms | **36.95 ms** |
| DSA+MoE layer region, mean of 11 | 38.74 ms | 40.70 ms | 40.70 ms | **39.53 ms** |
| dense layers (3) / embed + head + combine | | 21.9 / 4.9 ms | 22.0 / 5.0 ms | 22.05 / 4.8 ms |

| `bench_moe --kinds moe_partial --impls fp8_prefill` (whole `ffn_partial` region: shared shard, fp32 router, mapping, kernel) | retained `cte_hybrid` (round 16 Probe) | round 16 (this session) | round 18 (this session) |
|---|---|---|---|
| M 4096 (16 tiles) | 5.9 ms | 4.98 ms | 4.96 ms |
| M 16384 (51 tiles) | 11.97 ms | 11.37 ms | **10.86 ms** |

- **The plain merge reproduces round 16 to 0.1 ms.** Round 17's decode change does not touch prefill, so the 60 ms
  composed drop is this kernel's.
- **Per MoE layer the composed drop is ~1.4 ms, more than the isolated critical rank's 0.65 ms.** In the composed
  region each layer waits for its slowest EP rank. With the probe's prompt that rank has more tiles than bench_moe's
  random-token input, and the gain grows with tiles (2.3 ms at 159 tiles).
- **DSA+MoE still runs 0.8 ms above the retained `cte_hybrid` region** (round 16: +2.0 ms). KDA+MoE runs 1.6 ms below
  it.
- **The handoff's targets are not reached.** The `ffn_partial` region is 10.86 ms against ~6 ms. The composed step is
  1,651 ms against ~1.55 s.

### What is left (the measured bound after round 18)

- **The init copy** (`out <- sh`, 128 MiB per program at M 16384, ~0.86 ms).
  - It is head-of-line on the kernel's only DMA queue.
  - The ScalarE or Sync HWDGE queues block their engine instead (measured with the ScalarE).
  - Removing it needs the copy outside the kernel: an aliased in-place output, which `nki_hop` supports through
    `operand_output_aliases`, or a different first-touch scheme.
  - **Measured, not shipped (v4).** The kernel accumulates onto `sh` in place and returns it (no `out` tensor, no init
    copy).
    - Kernel alone: 7.47 ms at M 16384 (this kernel: 8.28) and 4.01 ms at M 4096 (4.21), bitwise equal to this kernel
      on the first call.
    - Not shipped: the lite backend's aliasing analysis logged `Mutated inputs: []` for that region, so torch does not
      know the kernel writes its input.
    - Before it ships, it needs proof of correct aliasing semantics in every production region: the layer bodies
      (an intermediate `sh`) and the self-test region (a graph-input `sh`).
  - Also measured: `dge_mode=none` for the init copy (pre-generated descriptors) changes nothing (8.29 vs 8.28 ms).
- **The weight phases** (~2 ms).
  - GpSimd issues the 16 FP8 DMAs serially, ~1 us each: the I-sliced gate\|up slices are 256-byte runs.
  - Each phase pays ~10 us of loop exit / entry.
  - Splitting the weight DMAs between the GpSimd and the Sync HWDGE queue would halve the issue time (a new DMA form:
    prove it on device).
- **The fp32 router and the mapping** around the kernel in the `ffn_partial` region (~2.4 ms of 11.37).
- The **~6 ms target** for the `ffn_partial` region at M 16384 is not reached.

## Open run, plan 4: the prefill kernel in place onto `sh`, static weight phases, deferred h scatter, two weight queues (`moe_fp8_prefill_ipx`)

`moe.PREFILL_KERNEL` selects the kernel `routed_fp8_prefill` calls (registry `moe._PREFILL`); every variant is
`moe_fp8_prefill_nki.moe_fp8_prefill` with flags, and every one is bitwise round 18's kernel (the same value-producing
instructions in the same order; only data movement and loop structure change):

| registry name | flags | what changes |
|---|---|---|
| `fp8_prefill` | none | round 18's kernel (the retained control) |
| `fp8_prefill_ip` | `in_place` | `out` is `sh` itself: no `out` tensor, no init copy `out <- sh` (128 MiB per program at M 16384, head-of-line on the kernel's one dynamic DMA queue), no `core_barrier(out)` |
| `fp8_prefill_ipw` | + `static_weights` | the 54 weight phases run as static code instead of 0/1-trip `fori_loop`s (no loop exit barrier / DMA drain around each); an inactive slot (no routed row: does not happen at prefill M on this model) streams its weights for nothing and its row loops run no iteration |
| `fp8_prefill_ipd` | + `defer_h` | a gate\|up row iteration scatters the previous tile's h under its own matmuls; the slice's last tile by one static scatter after the loop |
| `fp8_prefill_ipx` (default) | + `split_wdma` | the odd weight DMAs of a phase on the Sync engine's HWDGE queue |

**The in-place contract (aliasing).** The lite backend's NKI HOP takes its aliasing from the NKI compile config
(`operand_output_aliases`), which is empty for this kernel: torch and XLA see a kernel that reads `sh` and returns a
new tensor, while the kernel writes `sh`'s buffer (device job j37, `bench_moe_prefill_kernel --mode alias`):
- A1, a graph-input `sh`: the caller's tensor holds the result after the call (`a1_input_unchanged` false) and a
  second call on the same inputs accumulates again (`a1_repeat_equal` false);
- A2, an in-region `sh` the region also returns after the kernel: the returned `sh` equals the kernel's output;
- A3, the production `moe.ffn_fp8_prefill` region: bitwise round 18's output and bitwise equal to itself on a repeat.
So `sh` is CONSUMED: `routed_fp8_prefill`'s callers hand over a fresh tensor and never read it afterwards. The
production callers do: `ffn_fp8_prefill` (sh = `shared_partial(x)`, used only by the kernel), `routed_fp8_prefill(sh=None)`
(fresh zeros), the self-test region (`sh.to(dev, copy=True)`), the tests (`sh.clone()`), the bench (a fresh device copy
per impl). The round-18 numbers that made v4 "unproven" are this: the analysis logs `Mutated inputs: []` because the
mutation is invisible to torch, which is safe exactly when nothing reads `sh` after the call.

**Device (j37, one core, layer 3, critical rank 12, `device_ms` = NRT device time per call, 10 iters):**

| M, routing (tiles) | round 18 `fp8_prefill` | `fp8_prefill_ip` | `fp8_prefill_ipw` | bitwise equal |
|---|---|---|---|---|
| 16384, real (51) | 8.281 ms | 7.476 ms (x0.90) | **6.853 ms (x0.83)** | yes, both |
| 4096, real (16) | 4.212 ms | 4.015 ms (x0.95) | 3.392 ms (x0.81) | yes, both |
| 16384, hot (159) | 19.226 ms | 18.414 ms (x0.96) | 17.833 ms (x0.93) | yes, both |

The self-test's four MoE prefill cases (M 4096 / 16384 x router / hot, rank 12) pass on every kernel with the same
rel err (1.0e-5 .. 3.9e-5, tol 2e-2) and bitwise equal outputs; the CPU simulator tests pass (99, incl. every registry
kernel bitwise round 18's).

**Composed (j39: region probe `prefill:4096:4096`, 2 iters, one replica on devices 0-31, the kernel switched by
`moe.PREFILL_KERNEL` in each rank before the engine traces; rank 0's NRT device time over the 48 regions):**

| kernel | composed prefill step | vs `fp8_prefill` | streams bitwise round 18's (first launch, 32 ranks) |
|---|---|---|---|
| `fp8_prefill` (round 18) | 1,653.5 ms | | |
| `fp8_prefill_ip` | 1,616.4 ms | **-37.2 ms** | 32 / 32 |

Every one of the 42 MoE layer regions drops by ~0.8-1.0 ms (embed, dense layers, head unchanged): the composed step
keeps ~110% of the isolated critical-rank saving (0.81 ms x 42 = 34 ms), unlike plan 5's ~60% (KDA prefill). The
`fp8_prefill_ipw` run of j39 died at NCCL bootstrap (`Unexpected message type`, rank 17 awaiting root parameters: the
previous run's root-communicator port, reused), before any kernel ran; the next runs use one port per run.

**Iteration 2 (j43, one job: the composed probe on devices 0-31, one root-communicator port per run; the kernel bench,
the self-test cases and the CPU tests on core 40):**

| kernel | composed prefill step | vs `fp8_prefill` | streams bitwise (32 ranks) | kernel alone M 16384 real (51 tiles) | M 4096 real | M 16384 hot (159) |
|---|---|---|---|---|---|---|
| `fp8_prefill` (round 18) | 1,654.5 ms | | | 8.282 ms | 4.215 ms | 19.217 ms |
| `fp8_prefill_ipw` | 1,591.1 ms | -63.4 ms | 32 / 32 | 6.873 ms (x0.83) | 3.401 ms | 17.799 ms |
| `fp8_prefill_ipd` | 1,560.4 ms | -94.1 ms | 32 / 32 | 6.460 ms (x0.78) | 3.260 ms | 16.459 ms |
| **`fp8_prefill_ipx`** | **1,553.9 ms** | **-100.6 ms (-6.1%)** | 32 / 32 | **6.317 ms (x0.76)** | 3.114 ms (x0.74) | 16.302 ms |

- Every kernel's output is bitwise round 18's at all three shapes; the self-test's four MoE prefill cases pass on every
  kernel (identical rel errs).
- Retention: the isolated critical-rank saving of `ipx` is 1.965 ms per call; x 42 MoE layers = 82.5 ms, and the
  composed step drops 100.6 ms (~122%). As in round 18, the composed region waits for each layer's slowest EP rank,
  whose tile count in the probe's prompt exceeds bench_moe's critical rank, and the saving grows with tiles (the hot
  routing's 159 tiles: -2.9 ms per call).
- What the steps cost: the init copy (ip) ~0.8 ms per call; the 54 weight-phase loops (ipw) ~0.6 ms (~11.5 us each);
  the gate\|up scatter at the end of 204 row iterations (ipd) ~0.4 ms (~2 us each); the weight DMAs' issue on one
  queue (ipx) ~0.14 ms.
- Not reached: the plan's isolated target x0.6 (4.97 ms). What is left is per-iteration: a gate\|up iteration is
  still ~1.6x its matmuls (x^T re-transposed per I-slice, the SwiGLU chain, the loop's barrier and DMA drain); the
  weight phases are bound by the dequant (VectorE ~2.3 us per 16-block unit, ScalarE ~0.5 us per block), which a single
  SBUF panel cannot overlap with the row loops.
- The candidate tree (default `fp8_prefill_ipx`, j45): CPU simulator tests 102 passed (every registry kernel bitwise
  round 18's, the SBUF plan per kernel, the DMA forms with static weight streaming), the self-test CPU tests 28 passed,
  `tests/test_round18_static.py` 5 passed / 1 skipped; on device the four self-test MoE prefill cases pass on every
  kernel, the production `ffn_fp8_prefill` region with `ipx` is bitwise round 18's and repeatable (A3), and the kernel
  alone at M 16384 takes 6.301 ms against 8.277 ms (x0.76).

## Open run, plan 16: double-buffered weight panel, x^T kept across the gate|up slices, two row tiles per iteration (`moe_fp8_prefill_ipy` .. `_ipq`)

Every plan-16 kernel is `moe_fp8_prefill_nki.moe_fp8_prefill` with plan 4's `_ipx` flags plus (module docstring
"Plan 16"):

| registry name | flags | what changes |
|---|---|---|
| `fp8_prefill_ipy` | `dbuf="late"` | two 32 KiB panels; each phase's first row tile peeled out of its loop as static code, and the NEXT phase's weight stream + dequant (other panel) issued in that static block; the loop runs max(nt - 1, 0) tiles |
| `fp8_prefill_ipye` | `dbuf="early"` | the same, the next phase's stream first in the block (program order only) |
| `fp8_prefill_ipz` | `dbuf` + `xkeep` | gate\|up slice 0 stores each tile's x^T to an HBM scratch `xs` (HWDGE scalar-offset write); slices 1..3 read it back (one contiguous HWDGE read per tile) instead of a 1 MiB SWDGE rows gather + 32 PE transposes + 4 PSUM evacuations |
| `fp8_prefill_ipp` | + `pair` | two row tiles per loop iteration (a second x^T / h^T buffer: half the loop barriers, a tile's SwiGLU / adds / transposes under the next tile's matmuls) + a 0/1-trip loop for an odd tile |
| `fp8_prefill_ipq` | + `pair="pad"` | no odd-tile loop: (m + 1) >> 1 two-tile iterations, an odd remainder's last second half runs on the slot's sentinel tile (every id -1) |

All are bitwise `_ipx` (and round 18): the same value-producing instructions on the same operands in the same order;
only buffering, loop structure and the x^T data path (the stored x^T bytes are the transposes' own) change. Resident
SBUF: 107.7 KiB per partition (ipy / ipz; cap `SBUF_BUDGET_DBUF` 150 KiB, raised from 96 KiB for these kernels only),
119.8 KiB (ipp / ipq: + the 8 KiB xTb and 4 KiB hTb). HBM scratch `xs` (ipz..): 2 x (ceil(M / 128) + 1) MiB per call
(258 MiB at M 16384), returned as a fifth output.

**Region compiles** (`scripts/region_compile_gate.py` on a copy of the tree with the kernel as default; device-free,
inside device jobs j58 / j61 and locally): ffn_partial M 4096 / 16384, selftest M 4096 / 16384, layer_kda M 16384,
layer_dsa M 16384 C 8192 (and C 4096 locally) compile with ipy, ipz, ipp, ipq (j58 / j61 / j78) with 0 kernel spills and 0 SB
spills in the FFN / self-test regions; the layer regions' XLA SB spills are the retained kernel's (layer_dsa C 8192
1248 = ipx 1248; C 4096 316 vs 318; layer_kda 815-817 vs 804).

CPU (NKI simulator, `tests/test_moe_fp8_prefill.py`): 112 passed on the ipq tree (j78), incl. every plan-16 kernel
bitwise `_ipx` at E_L 9 and 10, the SBUF plans and the DMA forms of the x^T scratch; BIRSim of the compiled ipy / ipye /
ipz / ipp / ipq programs bitwise ipx at M 700 hot and M 1025 random (local).

**Device (one core, layer 3, critical rank 12, `device_ms` = NRT device time per call; retained and new in the same
job; j58, j61 and j78 each ran M 16384 real twice, in reverse impl order the second time):**

| M, routing (tiles) | `ipx` (plan 4) | `ipy` | `ipye` | `ipz` | `ipp` |
|---|---|---|---|---|---|
| 16384 real (51), j58 run 1 / run 2 | 6.331 / 6.339 | 6.068 / 6.068 | 6.067 / 6.070 | 5.876 / 5.874 | |
| 16384 real (51), j61 run 1 / run 2 | 6.311 / 6.323 | 6.044 / 6.057 | | 5.879 / 5.882 | **5.752 / 5.755 (x0.911)** |
| 4096 real (16), j58 / j61 | 3.123 / 3.109 | 2.799 / 2.798 | 2.797 | **2.749 / 2.749 (x0.88)** | 3.123 |
| 16384 hot (159), j58 / j61 | 16.277 / 16.321 | 16.013 / 16.071 | 16.023 | 15.703 / 15.722 | **14.263 (x0.874)** |

- Run-to-run spread of one impl within a job: <= 0.2% (e.g. ipx 6.331 / 6.339, ipz 5.874 / 5.876 / 5.881).
- Every output bitwise `ipx`'s at every shape; the self-test's four MoE prefill cases pass on every kernel with
  identical rel errs, bitwise round 18's (j58, j61).
- The double buffer alone (ipy) saves 0.27 ms per call at M 16384 (~5 us per phase), 0.32 ms at M 4096: the peeled
  tile hides only part of a weight phase. Program order of the stream (ipye) changes nothing: the scheduler
  interleaves the block either way.
- x^T reuse (ipz) saves another 0.19 ms at M 16384 (PE matmul + transpose instructions 77,568 -> 54,528 per 2 calls).
- Two tiles per iteration (ipp) saves 0.13 ms more at M 16384 and 1.46 ms at the hot routing (~3.8 us per removed
  iteration boundary), but its extra 0/1-trip odd-tile loop costs ~7 us per phase: at M 4096 (1-4 tiles per slot) it
  loses ipz's whole gain. ipq removes that loop (j78, below): best at M 16384 (real and hot) and
  M 4096 hot, but at M 4096 real (m = nt - 1 odd in 5 of 9 slots) its 30 sentinel half-iterations (~9 us of matmuls
  each) cost more than the pairing saves.

| j78 (same job) | `ipx` | `ipz` | `ipp` | `ipq` |
|---|---|---|---|---|
| 16384 real (51), run 1 / run 2 | 6.307 / 6.352 | 5.876 / 5.872 | 5.756 / 5.756 | **5.582 / 5.588 (x0.885)** |
| 4096 real (16), run 1 / run 2 | 3.104 / 3.123 | **2.749 / 2.751 (x0.88)** | 3.113 / 3.123 | 3.030 / 3.035 |
| 16384 hot (159) | 16.253 | 15.692 | 14.258 | 14.276 (x0.878) |
| 4096 hot (40) | 5.328 | 4.948 | 4.965 | **4.615 (x0.866)** |

Every output bitwise ipx; the self-test's four MoE prefill cases pass on ipx / ipz / ipq, bitwise round 18's.
- NTFF (2 calls, M 16384 real; per call): TensorE active ipx 3.86 / ipy 3.85 / ipz 3.45 / ipp 3.35 ms; span ~6.3 ->
  ~5.75 ms; the kernel stays latency-bound (PE ~58% of the span with ipp).

## Plan 19: the local experts' gate|up stored in [128 x 4 KiB] tiles (`moe.relayout_gu`, all three FP8 kernels)

`shard_ffn` stores w_gu (plan 14: the 10-slot w_gu10, whose [:9] view w_gu stays) with its FP8 bytes permuted into
tiles: per expert, flat [p, j, k, kk, g, i] = input-major[(2 j + kk) 128 + k, g I + p I/2 + i], i.e. LNC program p's
tile j holds on partition k kb rows 2j, 2j+1 (row k of each 128-row block), gate then up, its I-half: one contiguous
4 KiB run per partition. One copy (a permutation of whole 1 KiB runs; block scales unchanged); the shard carries
`w["gu_tiled"] = GU_TILE_ROWS` (2). Readers:

- decode slot kernel (`_slots2`: plans 12 / 13, M 16-64): one [128 x 4 KiB] DMA per two kb rows (static slots and the
  overflow loop), every weight DMA on SP (`queues = (sync, sync)`; ScalarE issues no weight DMA);
- retained decode kernel (`moe_fp8_rows_tkg`, M < 16): the same tile DMAs per work item, every weight DMA on SP;
- prefill kernel (every variant: one gate|up weight DMA site, `gu_stream`): (kb row kk, gate|up) merge into one
  stride-I/2 dimension, so the SBUF ring receives the same bytes in the same order (same 256 B runs, same queues);
- in-graph readers: `gu_tiles(w)` passes a marked shard's tensor (no copy) and relays an unmarked (input-major) one
  (tests on synthetic weights); `gu_natural` / `untile_gu` undo the tiles (the self-test's CPU references
  `moe_reference` / `moe_prefill_reference`, the cte_hybrid control, the plan-2 / round-4 control kernels);
  `routed_dense_local` (the 64 < M <= 1024 band of `ffn_auto`) raises on a tiled shard. The service's engine never
  calls it: its FFN rows are dp x bucket = 32 / 64 (decode buckets 8 / 16) and 16384 (prefill chunk 4096)
  (`tests/test_plan19_gu_tiles.py`); an engine built with other buckets that reach that band now fails loudly.

Evidence before the change (probes on plan 13's / plan 16's kernels, bitwise): j89 (stream alone 44.4 -> 35.9 us per
slot), j97 (plan 24: ScalarE scaling killed; SP-only weight DMAs + tiles "gu4s" -4.6% at M 64), j104 (decode twin at
M 8-64 router / hot: -2.9% .. -15.5%, prefill ipx / ipz / ipq at M 4096 / 16384, E_L 9 / 10: -0.07% .. +0.05%).
The probes (`bench/moe_gu_stream_probe.py`, `moe_gu_act_probe.py`, `moe_gu4k_prefill_probe.py`) generate their twins
from the pre-tile kernel sources (plan 19's d5d2d101 and earlier) and no longer apply to this tree.

NKI compile-cache hazard (found by j116): libtorch_neuronx_lite keys a compiled NKI kernel by its ENTRY function's
own source (file basename, qualname, `inspect.getsource`), not by the helpers it calls. The slot kernels' entry points
(`moe_fp8_slots2*_tkg` / `moe_fp8_slots3*_tkg`) and the prefill variants (`moe_fp8_prefill_ip*`) are thin wrappers of
`_slots2` / `moe_fp8_prefill`, so with unchanged wrapper text a persistent cache (NEURON_LIBTORCH_CACHE_ROOT; the task
image's /cache/libtorch) serves the pre-plan-19 input-major kernels on the tiled weights. j116 ran the parent and the
candidate with one cache root in one job: the candidate's M 16-64 decode and its prefill outputs were the stale
kernels' (not bitwise, parent timings); M 8 (`moe_fp8_rows_tkg`, a full function whose source changed) was bitwise and
-15%. Every tile-reading entry point now names GU_R in its own source (`tests/test_plan19_gu_tiles.py`).

## i15 plan 6: two-tile peel + whole-phase FP8 ring (`moe_fp8_prefill_ipr`, served above M 8192; `_ipr12`, `_ips`, `_ipsq`)

`fp8_prefill_ipr` = ipq + `peel2` + `ring=16`; `_ipr12` = the same with `ring=12` (module docstring `peel2` / `ring`).
Each phase's static block runs the two-tile body on tiles 0 and 1 (the second tile's ids are read at first_e + active_e:
an inactive slot runs its own sentinel twice, never the next slot's first tile) before the next phase's weight stream,
and the loop runs (max(nt - 2, 0) + 1) >> 1 two-tile iterations; the FP8 ring rotates over phases ((i x 8 + u) % ring).
Resident SBUF 143.7 KiB (ipr) / 135.7 KiB (ipr12) per partition. Served: PREFILL_BY_M = ipz for M <= 8192, ipr above
(the plan's own 0.25 ms bar was missed at -0.17 ms; the lead took it as a small bitwise win after the follow-up below
did not reach 5.20 ms).

Correctness: bitwise ipq under the NKI simulator (E_L 9 / 10, slots of 0..6 tiles, `test_two_tile_peel_equals_ipq_at_every_tile_count`)
and in BIRSim of the compiled programs (M 700 hot, M 1025 random); on device bitwise ipq at every bench shape and
bitwise round 18's in the four self-test MoE prefill cases (j8; that bench mode's own pass check fails for EVERY kernel,
round 18's included: its reference mapping `PL.python_affinities` is the 9-slot one, the region returns plan 14's
10-slot affinities, so `mapping_exact` is false and no rel err is computed). The production regions compile with either as the
M > 8192 kernel (ffn_partial / selftest / layer_kda M 16384, layer_dsa M 16384 C 8192; 0 kernel spills, 0 SB spills in
the FFN / self-test regions).

Device (j8, one core, layer 3, critical rank 12, E_L 9; device ms per call, M 16384 real twice, the second in reverse
impl order):

| M, routing (tiles) | `ipq` | `ipr` | `ipr12` |
|---|---|---|---|
| 16384 real (51), run 1 / run 2 | 5.547 / 5.562 | **5.381 / 5.381 (-0.17)** | 5.388 / 5.386 |
| 4096 real (16), run 1 / run 2 | 3.023 / 3.022 | 2.686 / 2.689 | 2.688 / 2.692 |
| 16384 hot (159) | 14.286 | 13.573 | 13.578 |
| 4096 hot (40) | 4.603 | 4.856 | 4.852 |

Plan 6's kill-first bar (>= 0.25 ms per call at M 16384 real) was missed. Why (NTFF of ipq and ipr, M 16384 real, j8; static block =
from a row loop's exit branch to the next loop's entry branch, PE busy = merged TensorE active time):
- ipq: 54 static blocks, median 42.0 us (gate|up) / 38.4 us (down), PE busy 10-13 us in each: 2.28 ms per call in
  static blocks, 1.64 ms of it without PE work; the next phase's weights (~2.1 MB per program) land 3.3 -> ~30 us
  into the block; VectorE ~19 us, ScalarE ~18 us busy per block. Pair iterations 25.2 us.
- ipr: blocks 45.7 us (gate|up, +3.7) / 53.1 us (down, +14.7) with PE 17 / 23 us; static 2.67-2.71 ms per call,
  uncovered 1.57-1.60 ms (-0.04 .. -0.07 ms only); the loops lose one tile per phase (3.48 -> 2.82-2.87 ms).
  The block stays bound by the weight stream + dequant, not by PE and not by the ring (12 = 16 slots within 0.01 ms):
  the second tile hides under the stream for gate|up but lengthens the down blocks by about its own time.
- The sentinel parity flips: ipr runs a sentinel half when nt is odd (ipq: even). That is most of the M 16384 hot gain
  (8 of 9 slots even there) and the M 4096 hot loss (8 slots with nt = 1 run a sentinel half in each static block).
Next: the stream itself (~26 us per phase at ~85 GB/s per program) is the static block's floor; with a two-phase ring
(ring 16) the FP8 DMAs of phase i + 2 could be issued in phase i's static block (dequant of phase i + 1 only), so the
DMA overlaps the next row loop's first iteration instead of the block.

Follow-up (lead decision): `lookahead` (module docstring), the FP8 weight DMAs two phases ahead and the dequant one
ahead, so a block's stream and dequant no longer chain: `_ips` (ipr + lookahead) and `_ipsq` (ipq + 16-slot ring +
lookahead). Bitwise ipq (NKI simulator, BIRSim of the compiled programs, device j16). j16 (one core, same setup; run 1 /
run 2 in reverse impl order):

| M, routing (tiles) | `ipq` | `ipz` | `ipr` | `ips` | `ipsq` |
|---|---|---|---|---|---|
| 16384 real (51) | 5.560 / 5.578 | 5.865 / 5.877 | **5.383 / 5.395** | 5.433 / 5.445 | 5.484 / 5.502 |
| 4096 real (16) | 3.024 / 3.025 | 2.743 / 2.748 | 2.690 / 2.690 | 2.715 / 2.713 | 2.985 / 2.990 |
| 16384 hot (159) | 14.280 | 15.701 | 13.575 | 13.621 | 14.220 |
| 4096 hot (40) | 4.633 | 4.953 | 4.891 | 4.908 | 4.598 |

- NTFF (M 16384 real): ips's static blocks are ipr's (45.7 / 50.1 us gate|up / down, TensorE 17 / 23 us); ipsq's are
  2 us shorter than ipq's (40.0 / 37.1 us). Taking the DMAs out of the block does not shorten it: the block is not
  bound by the DMA -> dequant chain. Its ~28 us without TensorE work is the dequant itself (VectorE ~19-21 us, ScalarE
  ~16-18 us busy per block, shared with the peeled tiles' SwiGLU / evacuations) plus the scale load / broadcast.
- The self-test's four MoE prefill cases pass on round 18's kernel, ipq, ips, ipsq with identical rel errs (bench mode
  `selftest` now follows plan 14's 10-slot mapping as the service self-test does); every output bitwise round 18's.
- Regions compile with ips / ipsq as the M > 8192 kernel (0 kernel spills; FFN / self-test regions 0 SB spills).
- At M 4096 ipr is also below the served ipz (real 2.690 vs 2.743 / 2.748, hot 4.891 vs 4.953; -2%), not switched
  here: ipz stays served at M <= 8192 (the engine's prefill calls are M 16384).

## i15 plan 35: the h exchange kept as h^T (`moe_fp8_prefill_iprh` / `_iprbh`, flag `hkeep`)

The down side of plan 16's xkeep. Until now every down H-slice gathered each tile's h rows from the [M, I] scratch
plane (a 512 KiB SWDGE gather) and transposed them on TensorE (16 bit-accurate transposes + 2 PSUM evacuations on
VectorE / ScalarE per tile and slice), once per slice. `hkeep` (needs xkeep and pair) instead:
- gate|up, per tile and slice: the tile's h columns `hb` [128 rows, 256] get 2 bit-accurate transposes into one PSUM
  tile and one ScalarE evacuation into the staging tile `hst` [128 i, 2, 128 rows]; the next row iteration (or the
  slice's tail) writes `hst` to the h^T scratch plane by one HWDGE scalar-offset DMA (512 contiguous bytes per
  partition, the xs form). The plane is [NX + 1, 128 x I] bf16 (NX = ceil(M / 128) + 1), shared by both programs:
  row t + 1 holds tile t of the slot in hT's SBUF layout [i % 128, ib, row]; program p writes ib p IB/2 + 2k, + 1 for
  slice k; row 0 takes each slice's first deferred write (nothing pending). No h row scatter.
- down, per tile and slice: one contiguous HWDGE scalar-offset read of the tile's plane row (4 KiB per partition)
  straight into hTb (the pair's first half, issued first) or into the loop-carried hT (second half, last in the body,
  as xkeep's pair path); `dn_first` reads tile 0 statically. No h rows gather, no down transposes, no `hrows`.
- Three planes and one core barrier per slot as before (the barrier now on the h^T plane); 3 x (NX + 1) x 512 KiB
  (~200 MB at M 16384) replace the 3 x [M, I] row planes (~201 MB). SBUF: -4 KiB `hrows`, + 512 B `hst`, two counters.
- Every h value, every transpose and so every matmul operand is the same bytes in the same order (pad rows of a
  tile hold different stale values, which only reach pad rows of the output: their write-back is skipped). Output
  bitwise the parent's: `_iprh` = `_ipr` (fp32 sh), `_iprbh` = `_iprb` (bf16 sh). CPU evidence: NKI simulator at E_L 9
  / 10 (slots of 0, 1, 2, 3, 5, 6 tiles, inactive slots, hot, M 1025 random; `test_hkeep_kernels_equal_their_parents`,
  every-kernel ten-slot and dbuf tests), BIRSim of the compiled programs at M 1025 random and M 16384 crit (iprbh vs
  iprb and iprh vs ipr bitwise), the DMA-form test (the h^T DMAs are HWDGE scalar-offset reads / writes of one plane
  row) and the SBUF plan.
- Registry: `fp8_prefill_iprh` (PREFILL_DBUF / PAIR / PAD / XKEEP, ring 16) and its bf16 twin `fp8_prefill_iprbh`
  (PREFILL_HKEEP). Device step 1: `glmflash/neuron/bench/moe_prefill_hkeep_job.sh` (bench `--sh-dtype bf16`, NTFF
  ingest). Served: PREFILL_BF16 maps the M > 8192 kernel `fp8_prefill_ipr` to `fp8_prefill_iprbh` (the engine's bf16
  prefill MoE partial; the self-test case moe_prefill_m16384_bf16 runs it); the fp32 path keeps ipr (iprh measured
  only -0.02 ms).

j80 (one core, layer 3, critical rank 12; bf16 sh unless noted; NRT device ms per call; run 1 / run 2 in reverse impl
order; every output bitwise its parent's):

| M, routing (tiles) | `iprb` | `iprbh` | delta |
|---|---|---|---|
| 16384 real (51) | 5.459 / 5.456 | **5.193 / 5.192** | -0.265 (-4.9%) |
| 4096 real (16) | 2.681 / 2.680 | 2.595 / 2.594 | -0.086 |
| 16384 hot (159) | 13.623 | 12.934 | -0.689 |
| 4096 hot (40) | 4.864 | 4.677 | -0.187 |
| 16384 real, fp32 sh (`ipr` / `iprh`) | 5.372 | 5.353 | -0.019 |

- NTFF (one call each, M 16384 real; segments between the TensorE loop branches; static block = an interval with
  dequant instructions; per physical core, both cores alike): span 5604 -> 5280 us; TensorE busy 3191 -> 2972 us,
  VectorE 1795 -> 1684, ScalarE 1167 -> 1092. Down static blocks (17) median 51.9 -> 44.5 us, PE 23.0 -> 16.4,
  ScalarE 18.2 -> 13.9 us; gate|up blocks (27) 45.3 -> 43.3 us. Down pair iterations median 30.6 -> 24.6 us (PE 20.6
  -> 16.0, ScalarE 2.1 -> 0.1); gate|up pair iterations 20.9 -> 22.2 us (+2 transposes, one evacuation and the h^T
  write per tile). Static blocks 2642 -> 2493 us, loop iterations 2962 -> 2786 us per call.
- Why the fp32 twin gains little (one run, not profiled): not established; the served path is the bf16 one.
- The self-test's four MoE prefill cases pass on iprh, bitwise round 18's; the regions (ffn_partial / selftest /
  layer_kda M 16384, layer_dsa M 16384 C 8192) compile with iprh / iprbh served, 0 SB spills, 0 kernel spills.

## i15 plan 36: the prefill routing map in one NKI kernel (`moe_prefill_map_nki.prefill_map`, `moe.prefill_map`)

The prefill FFN between the routing all-gather and the routed kernel ran ~12 XLA ops plus two nkilib launches per layer
(`prefill_affinities` = `local_affinities` over the 10 prefill slots + the pf_keep select; `prefill_tiles` = mask, pad,
counts, cumsum, trips + `find_nonzero_indices` + `indexed_flatten`): ~345 us per layer in j63 (14.5 ms per prefill
step). `prefill_map(wts, ids, sid, keep) -> (aff [M*10, 1], tok [NTr, 128], trips [30, 1])` does all of it in one
launch on the LNC2 grid, bit for bit the torch mapping (`MAP_KERNEL = False` keeps the torch path as the control and
the CPU reference; `ffn_fp8_prefill` takes the kernel when MAP_KERNEL is on and `map_kernel_ok(M, w)`: 10 prefill
slots, M % 512 == 0, M <= 16384, pf_keep's period a whole number of partitions' rows).

- Layout: row t = q*n + i on partition q (n = M/128): the wts / ids / pf_keep loads and the aff store are one
  contiguous run per partition.
- Program p takes slots 5p..5p+4: aff per slot = sum_j (ids == sid) * wts (one fused VectorE op + a reduce over the 8
  columns; top-k ids are distinct, so the sum is exactly the selected weight), * pf_keep (0/1); the mask (aff != 0)
  with per-partition counts (fused reduce); the mask goes token-major to HBM (one 512 B run per partition and slot) and
  back onto the GpSimd partitions 16c (no TensorE transposes); `nonzero_with_count` compacts (ascending rows, -1 pads).
- The programs exchange their affinity halves and counts through a shared HBM buffer and a `core_barrier`; each writes
  the aff rows of its partition half (all 10 slots, contiguous), program 0 writes trips. tok is pre-filled with -1 (a
  static half per program, then a barrier) and each program scatters its slots' data tiles (k < nt_s -> row
  first_s + k, the rest out of range and skipped): every tok row is written by exactly one DMA, so the result does not
  depend on DMA order.
- Bookkeeping exact: counts by a bf16 ones matmul of per-partition partial counts (<= 128), nt = (cnt + 127) >> 7
  (int32), first by a VectorE scan.
- CPU evidence: `tests/test_moe_prefill_map.py` (NKI simulator: bitwise vs `prefill_tiles(prefill_affinities(...))`
  and a plain-Python construction at M 2048-16384 on synthetic, hot (nt = 128), all-padded, one-slot, tie and real
  layer-3 routings of three ranks; NEFF compile + BIRSim bitwise at M 16384 / 4096); neuronx-cc perf-sim of the
  standalone kernel at M 16384: ~72 us per call (its `nonzero_with_count` is not modelled).
- Device: `bench/bench_moe_prefill_map.py` / `bench/moe_prefill_map_job.sh` (interleaved A/B of the mapping alone and
  of the composed `ffn_fp8_prefill(bf16=True)`, bitwise, NTFF of the kernel); the self-test runs the kernel at M 16384
  (case `moe_prefill_m16384_map`).
- j81 (cf27e00a, one core, layer 3 critical rank 12, NRT device ms per call, median of 4 interleaved rounds x 20 calls;
  A = torch mapping, B = the kernel; every output bitwise A, 3-call deterministic, self-test map case pass):

  | M, routing (tiles) | map A | map B | composed A | composed B | saving |
  |---|---|---|---|---|---|
  | 16384 real (41) | 0.3188 | 0.1706 | 6.2131 | 6.0683 | 145 us |
  | 4096 real (14) | 0.1451 | 0.0749 | 3.1521 | 3.0845 | 68 us |
  | 16384 hot (213) | 0.3430 | 0.1969 | 19.880 | 19.624 | 256 us |

  NTFF (M 16384 real, one call 160 us): `nonzero_with_count` 84 us (16384 elements per GpSimd core, ~5.1 ns per
  element: the floor of this form), the front 52 us (loads + VectorE affinities / mask ~33 us, then the token-major
  HBM bounce onto the GpSimd partitions ~19 us), the back 24 us (idx -> HBM -> tiles, five 64 KiB row scatters).
  Composed -145 us per layer x 42 MoE layers = ~6.1 ms per prefill step. MAP_KERNEL is on by default after j81.

## i15 plan 34: the last down window on ScalarE scale + GpSimd add at M 64 (`moe_fp8_nki.moe_fp8_rows_tkg`)

Since plan 19's 4 KiB gate|up tiles the M 64 work item is VectorE-bound (round 7's VectorE-only choice was made when
the item was DMA-bound, ~69 us). At M == 64 (`M_MAX`) the down windows in `DN_ACT_POOL_WINDOWS` (default `(-1,)`:
window NGD-1 = 3) are issued first per ib and evacuated by two engines instead of the fused VectorE
`scalar_tensor_tensor`: ScalarE `activation(op=nl.copy, data=psum, scale=col)` into an fp32 SBUF tmp ring
(`DN_TMP_RING` = 4 tiles of [128, 8, 64], 2 KiB per partition each), then a GpSimd `tensor_tensor` add into
`acc_y[:, 3]`. Same fp32 product, same IEEE add, same ib ascending / item order: outputs bitwise the parent's. M 8 / 32
trace exactly as before (empty window set; the window order is unchanged when the set is empty). The forms are plan
24's device-proven ones (ScalarE PSUM scaling, GpSimd fp32 add).

| evidence | result |
| --- | --- |
| NKI simulator, parent kernel (a copy with `DN_ACT_POOL_WINDOWS = ()`) vs this kernel (`test_plan34_act_pool_bitwise_parent`) | raw fp32 bits equal at M 64 all9 (18 items) / hot (10) / full (36) / single (1) / none (0), M 32 all9 / hot, M 8 all9; W2 (windows 2 and 3) bitwise at M 64 all9 / hot |
| neuronx-cc + BIRSim (`test_neff_compile_and_birsim`, op counts now M-aware) | M 64 all9 / hot bitwise round 4's kernel; loop body at M 64: VectorE 90 TensorScalarPtr (98 - 8), GpSimd 8 TensorTensor, ScalarE 11 Activation (3 + 8), 816 matmuls, COPY / CAST as round 4 |
| real weights L3 / L44 M 64 (critical / fewest / most-active ranks + hot) | rel err 2.2e-3 .. 3.5e-3 (hot 1.6e-5 / 5.8e-5), bitwise round 4's |
| perf-sim loop body span at M 64 all9 (pessimistic on GpSimd: 2.7 us per add) | parent 69.08 us, W1 72.01, W2 86.51; VectorE union 57.33 -> 51.77 (W1), 45.41 (W2); GpSimd 21.9 (W1) / 42.3 (W2) |

`tests/test_round7_static.py::test_refined_kernel_fused_scale_accumulate_in_source` asserts round 7's design in the
source (no `gpsimd` in the body, only the silu activation, no `tmp`); it conflicts with this plan by design and needs
an update with it (outside this plan's file scope).

Device A/B, j79 (`bench/moe_p34_ab.py`, job body `bench/moe_p34_job.sh`; one LNC2 core; layer 3, critical rank 5 of
the real routing, real shard; parent tree 2b23ccb0 vs W1 (this kernel) vs W2 (windows 2 and 3), private caches,
interleaved processes, 3 reps parent / W1 and 2 reps W2, `runtime.device_bench` median device ms of 30 calls; every
output raw-fp32-bits equal to the parent's; `ab_compare.json` sha256 b77b4a4c...):

| case | parent ms | W1 ms | W1 vs parent | W2 ms | W2 vs parent |
| --- | --- | --- | --- | --- | --- |
| M 64 k9 (9 items) | 0.6180 | 0.5797 | -6.19% | 0.6131 | -0.80% |
| M 64 k1 (1 item) | 0.2103 | 0.2074 | -1.37% | 0.2086 | -0.78% |
| M 64 hot (overflow items) | 0.7714 | 0.7197 | -6.69% | 0.7646 | -0.88% |
| M 64 router (`ffn_fp8_active`, real routing) | 0.5754 | 0.5417 | -5.87% | 0.5757 | +0.04% |
| M 32 k9 / k1 / hot / router | 0.5613 / 0.1870 / 0.6081 / 0.4380 | 0.5613 / 0.1871 / 0.6083 / 0.4378 | -0.01 / +0.07 / +0.03 / -0.03% | | |

Per-item slope (k9 - k1) / 8: M 64 parent 50.97 us -> W1 46.54 us (-4.43 us; W2 50.56), M 32 46.79 -> 46.77 (unchanged,
as the source predicts: M 32 traces as before). NTFF per-engine active time per item at M 64 ((k9 - k1) / 8, one
profiled call each): parent VectorE 49.71 us (the binder; item total 51.99), TensorE 44.89, DMA 45.10, ScalarE 7.35,
GpSimd 0.71; W1 VectorE 44.60 (-5.1), ScalarE 16.92 (+9.6: ~1.2 us per [128, 512] PSUM scale), GpSimd 13.19 (+12.5:
~1.6 us per fp32 add on device, perf-sim 2.7), TensorE 39.31, DMA 45.31. W2 puts 16 tiles on ScalarE + GpSimd (~19 /
~26 us per item) and that chain, not VectorE, then paces the item: no gain. With W1 the item is near the DMA / stream
floor (DMA active ~45 us per item): the next lever is the stream or the loop, not the evacuation.

## Issue 17 items 1-2: the 2048 < M <= 8192 prefill kernel (not served) and the routing map's ceiling

**Item 1: ipr / iprbh at 2048 < M <= 8192 (the `GLM_MOE_PREFILL_SMALL_M=1` opt-in, deleted in integration plan 7).**
The served dispatch keeps `fp8_prefill_ipz` at every `M <= 8192` (`PREFILL_BY_M`); the measurements below are the
record of the form, which never ran by default.
- The form: `2048 < M <= 8192` uses `fp8_prefill_ipr` on fp32 partials and its bf16 twin `fp8_prefill_iprbh` on bf16 partials (as `M > 8192` already does). That is not bitwise main: it rounds once per expert touch rather than one cast at the end. Rel vs fp32 is 1.8e-3 on crit routing and 3.0e-3 on random routing, the same numerics as M 16384.
- `M <= 2048` kept `ipz` either way.

Device measurements:
- Setup: trn2.3xlarge, one LNC2 core, standalone NKI -> NEFF -> nrt.
- Inputs: synthetic FP8 shard (`test_moe_fp8_prefill.synthetic_weights`) at E_L 10.
- Timing: NRT device us per call, median of 3 interleaved rounds x 10 calls; repeat seeds agree within 0.1 %.
- Every ipr output is bitwise ipz. iprbh rel vs ipz (fp32) is 1.7e-3 to 1.8e-3 (crit), 3.0e-3 (random).
- Routing `crit x s`: CRIT_ROWS (layer 3's critical EP32 rank at M 16384) scaled to M and by s. s 1.6 also fills the copy slot (a skewed layer).
- `+ cast`: ipz plus the bf16 cast of the fp32 partial that the engine runs after it at M <= 8192. Here it is measured as one DMA cast HBM -> HBM: 166.5 us at M 4096, 317.6 us at M 8192. In the engine it is an XLA op that may fuse with its consumer.

| M, routing (tiles) | ipz | ipz + cast | ipr | iprbh | iprbh vs ipz + cast |
|---|---|---|---|---|---|
| 2048 crit (10) | 2542.0 | - | 2907.5 (+14.4 %) | 2742.2 (+7.9 %) | - |
| 4096 crit x 0.5 (10) | 2541.1 | 2707.6 | 2901.8 (+14.2 %) | 2737.4 (+7.7 %) | +1.1 % |
| 8192 crit x 0.25 (10) | 2540.0 | 2857.6 | 2905.2 (+14.4 %) | 2740.0 (+7.9 %) | -4.1 % |
| 4096 crit (15) | 3063.3 | 3229.8 | 3066.4 (+0.1 %) | 2914.9 (-4.8 %) | -9.7 % |
| 8192 crit x 0.5 (15) | 3063.9 | 3381.5 | 3067.3 (+0.1 %) | 2913.0 (-4.9 %) | -13.9 % |
| 8192 crit x 0.75 (22) | 3743.6 | 4061.2 | 3542.7 (-5.4 %) | 3380.9 (-9.7 %) | -16.8 % |
| 4096 crit x 1.6 (25) | 3967.9 | 4134.4 | 3723.3 (-6.2 %) | 3555.6 (-10.4 %) | -14.0 % |
| 8192 crit (27) | 4270.5 | 4588.1 | 3879.5 (-9.2 %) | 3710.1 (-13.1 %) | -19.1 % |
| 8192 crit x 1.6 (46) | 6075.2 | 6392.8 | 5335.9 (-12.2 %) | 5147.8 (-15.3 %) | -19.5 % |
| 2048 random (79) | 9415.4 | - | 7759.4 (-17.6 %) | 7524.0 (-20.1 %) | - |
| 4096 random (150) | 16598.1 | 16764.6 | 14197.8 (-14.5 %) | 13822.2 (-16.7 %) | -17.6 % |

**The kernel time follows the critical rank's tiles, not M.** ipz is 2540-2542 us at 10 tiles for M 2048, 4096 and 8192.
- ipr / iprbh run the row loops two tiles at a time (`pair="pad"`, `peel2`), and an odd remainder's second tile runs on the slot's sentinel, so a one-tile slot costs two.
- The break-even is between 10 and 15 critical-rank tiles: iprbh +7.9 % at 10, -4.8 % at 15, -13 % to -15 % at 27-46. ipr breaks even near 15 and wins from about 20.
- `hkeep` needs the two-tile body (`kernel_assert`: "hkeep runs the two-tile body only"), so there is no unpadded hkeep variant (pair=True + hkeep).
- The kernel is fixed per graph (static in M), so the form picked by M. M <= 2048 always runs ipz.

**Which deployments gain.** A MoE layer waits for its critical rank. AGENTX_UC prefills in 2048-row chunks per DP group, i.e. M 8192 gathered rows; past 196,608 tokens of context the chunk is 1024 rows (M 4096).
- AGENTX_UC_C32 coalesces >= 3 DP groups per prefill step, so its critical rank sees about 22-27 tiles: iprbh -9.7 % to -13 % (-17 % to -19 % with the cast).
- AGENTX_UC_C1 (one lane) fills one DP group of the 8192 rows, so about 10 tiles: iprbh +7.9 % kernel-only, -4.1 % against ipz + cast. Whether that cast costs its standalone 318 us inside the XLA graph is not known here.

**16-chip replay projection** (`sim.replay --compare-cost prefill_moe_scale=...`). The replay's prefill MoE is ~8.1 ms per layer at a 2048-row chunk, so this routed kernel is ~53 % of it: scale = 1 - 0.53 x (1 - r), or with the cast, (8.1 ms - saved) / 8.1 ms.

| profile / trace | assumption | scale | tok/s/chip | TTFT p50 |
|---|---|---|---|---|
| AGENTX_UC_C32 / agentx-long | kernel only (27 tiles, r 0.869) | 0.931 | +2.9 % | -2.7 % |
| AGENTX_UC_C32 / agentx-long | + cast | 0.892 | +4.4 % | -4.2 % |
| AGENTX_UC_C1 / c1-long | kernel only (10 tiles, r 1.079) | 1.042 | -1.3 % | +1.7 % |
| AGENTX_UC_C1 / c1-long | + cast | 0.985 | +0.5 % | -0.6 % |

**Outcome:** the opt-in (recommended for AGENTX_UC_C32 only) was deleted in integration plan 7 with the other opt-in
flags; no full-stack step-time A/B was run. Re-adding the form for AGENTX_UC_C32 needs that A/B, the self-test on real
shards and real per-layer routing (none verified on this host: no torch_xla, checkpoint or routing dumps). See
`docs/KNOWN_DEAD_ENDS.md` "Prefill MoE".

**The exception: C64's prefill pool (glm-agentx-uc-c64 plan 7).** Profile
`AGENTX_UC_C64_PD_P` sets `moe_prefill_m8192_bf16`: the Engine puts `PREFILL_BY_M_M8192_BF16` in place of the default
table, so `4096 < M <= 8192` runs `ipr` and its bf16 twin `iprbh` on a shared partial born bf16 (no fp32 partial, no cast);
`M <= 4096` keeps `ipz`. That pool's steps mostly have 3-4 busy DP groups, above the break-even; a step with one busy
group (about 10 tiles) gains least. Every other profile keeps the default table. The start-up self-test checks the path on
every rank against ipz + cast (`moe_prefill_m8192_bf16`, `moe_prefill_m8192_bf16_pad`). The step A/B this section asked for
(j7, both forms in one process on the 32 ranks, 2048 x 131,072, base 706.1 ms): -42.8 / -35.2 / -25.1 / -15.1 ms with 4 / 3 /
2 / 1 busy DP groups. The HBM cost was not measured.

**Item 2: `moe_prefill_map_nki.prefill_map`, ruled out as low value (not changed).**
- j81 NTFF at M 16384: 160-170 us per layer, of which `nonzero_with_count` is 84 us, the token-major HBM bounce 19 us and the back half 24 us. That is 7.1 ms per prefill step over 42 layers, about 1.1 % of the step's prefill MoE time.
- The replay's ceiling for removing the whole kernel (`prefill_moe_scale=0.989`) is +0.1 % (C64 8k1k) to +0.4 % (AGENTX_UC_C32) tok/s/chip.
- The open lever is balancing the compaction over all 8 GpSimd cores per program: today it uses 5 cores, one per slot, M elements each. Splitting each slot's rows into 8 pieces, with the pieces moved onto partitions 16c by TensorE selection matmuls instead of the HBM bounce, would cut the per-core elements to 5M/8, about -30 us. But the per-piece compacted lists then need an ordered, element-granular merge (dynamic-offset DMAs whose -1 tails overwrite each other in order), and the whole gain is about 0.1 % of a step. Not attempted.

## Latency layout (l64): packed k-64 expert slices (`moe_slice_nki.py`, `moe_slice.py`)

Kernels of the 64-rank latency decode layout (`decode_layout="l64"`, profile C1; wired in a later PR).
Ported from the glm-8k1k-c1 / glm-8k1k-c1-mtp campaigns (glm5-trn2 00974375) with only the served variants.

**Design.** Every expert's (and the shared expert's) 2048-wide intermediate is cut into 64 slices of 32 features;
rank r holds slice r of every expert (5.29 GB of slice tables per rank), the dense layers 0-2 six 32-feature slices.
A rank computes the fp32 partial of the FFN output over its slices for all rows; the cross-rank sum (fixed order,
fp32) gives the output: no token dispatch, and a rank reads one slice per selected expert. A slice is one HBM row of
128 x 3264 bytes (417 KB: gate|up, down, scales), loaded by ONE runtime-offset DMA per item; 26 TensorE instructions
per item (two k-blocks per gate|up stationary, the down quadrants block-diagonal).

| kernel | rows | serves |
|---|---|---|
| `moe_route_slice64_tkg` | 1 | the C1 decode step, the MTP drafts: router fused in, latency-ordered |
| `moe_route_slice64_rows_tkg` | 2..8, even | the MTP verify: each row bitwise the 1-row kernel's |
| `moe_slice64_tkg` | <= 16 | dense layers; routed MoE at R > 1 without MTP behind the torch router (`route` + `pair_items`) |

**Measured (Trn2, campaign jobs).**
- glm-8k1k-c1 j3 -> j4 (one LNC2 core): one contiguous output run per partition instead of a [H, R] scatter in
  4R-byte runs: region 74.6 -> 39.6 us (a trivial region costs 15.5 us).
- j5-j7 (64 ranks, C1 step, ctx ~8700): 15.16 ms with the torch router -> 14.89 ms with the router fused in.
  Device self-test `l64_moe` 1.2e-7 of the CPU reference (j9).
- j46 / j50 (64 ranks, chained C1 step): the latency instruction order -0.32 ms (ids extraction, the static shared /
  pad item under the router logits, the 4 routed items as one batch) and -0.19 ms more (stationary-gate logits, ids
  before the routing weights); outputs bitwise the plain item loop's on all ranks.
- glm-8k1k-c1-mtp j18 (rank 0, isolated regions): MoE R 1 fused 57 us; R 4 through the torch router + 34-item packed
  kernel 129 us -> 80 us with the rows kernel (~-2.0 ms per verify over 42 layers); 4 / 4 rows bitwise the 1-row
  kernel on device, deterministic. perf-sim: after routing the rows kernel is DMA-bound (16 routed 417 KB rows per
  program at ~270 GB/s: 57.5 us vs 35.6 us for the 1-row kernel).

**Dropped.** The generic Is 128 / 256 slice kernel (k 8 / 16 layouts: never served); the plain-order and 22 other
latency orderings of the 1-row kernel (all bitwise equal, slower); routed batches of 4 / 16 in the rows kernel (8
served). Running each verify row through the 1-row kernel made verify-path ids equal to the 1-row step's but cost
+2.04 ms per iteration (glm-8k1k-c1-mtp j10). Not built: deduplicating the rows' shared experts (an item's program
is fixed by the row's own k parity; skipping a load needs a data-dependent trip count; TensorE and the item DMAs are
both near-saturated after routing).

**Tests** (`neuron/tests/test_moe_slice.py`, `test_moe_slice_lat.py`, `test_moe_route_rows.py`; NKI simulator and
BIRSim): the packed row against the weights, the kernel against an fp32 reference, the fused kernel bitwise
`moe_slice64_tkg` on exact routings (simulator and BIRSim), the rows kernel bitwise the 1-row kernel per row.
