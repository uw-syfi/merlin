# DSA (MLA without RoPE + pooled indexer) on Trainium2: `glmflash/neuron/ops/dsa.py`

DSA layers 3, 7, ..., 43 (11 layers). Every layer runs MLA without RoPE (64 heads, qk 256, v 256, latent 512) over
a per-row token selection. A 32-head indexer scores complete 4-token pools, and each row keeps the top 512 pools
plus its causal tail. The CPU oracle is `GLMReference.dsa_block`, with `ops.indexer_*` and
`ops.sparse_mla_attention` in `glmflash/reference`.

- Op: `glmflash/neuron/ops/dsa.py`. Round 8: decode attention is the NKI kernel `glmflash/neuron/ops/dsa_decode_nki.py`
  (see "Sparse decode kernel").
- Device test: `glmflash/neuron/tests/test_dsa.py`. CPU tests of the sparse decode kernel:
  `glmflash/neuron/tests/test_dsa_decode_nki.py`.
- Bench: `glmflash/neuron/bench/bench_dsa.py`, which writes `logs/bench/dsa.jsonl`.
- Logs: `logs/dsa/`. Test rows are in `logs/dsa/test_results.jsonl`. Probe logs are `p*_*.log`; the scripts for
  them are kept outside the repo in `/scratch/tmp/dsa_probes/`.

## API

```python
w = shard_dsa(ck, layer, rank, tp)                # CPU dict; common.to_device(w, dev)
c = new_cache(S, Cmax, dev)                       # {"lat": [S,Cmax,512], "ik": [S,Cmax,128], "ig": [S,Cmax,128]} bf16
c = new_cache(S, Cmax, dev, pooled=True)          # + "pk": [S,Cmax/4,128] fp32 (round 3; the engine: new_pk per layer)
y = dsa_forward(x, w, c["lat"], c["ik"], c["ig"], slots, start, n_valid, C)    # inside one runtime.compile region
y = dsa_forward(..., C, pk=c["pk"])               # round 3 (engine default): decode reads the pooled-key cache
#   x [B,T,4096] bf16; slots/start/n_valid int32 [B]; C python int (static), C % 4 == 0, start+T <= C <= Cmax
#   -> this rank's o_proj partial [B,T,4096] fp32 (round 13: kept fp32 at the source, `lin(o, w["o"]).float()`;
#      the TP reduce-scatter sums fp32 partials = the layer's attention output; bf16 before round 13)
#   options: select="radix"|"topk", attn="auto"|"dense"|"nki"|"sparse", debug=True -> {"y", "scores" [B,T,C/4],
#   "poolsel" [B,T,C/4]}; attn="auto" (default, round 8): decode (T == 1) -> "nki" (the sparse NKI kernel), prefill
#   (T > 1) -> "dense"; attn="dense" is the pre-round-8 decode (the control)
#   front="auto"|"nki"|"torch" (round 14): "auto" (default) runs the NKI decode front (scores, exact top-512 and the
#   gather list in one kernel) at T == 1 with pk and attn "nki", the torch front otherwise; "torch" is the reference
```

### Weights (`shard_dsa`)

| key | shape (tp=8) | dtype | sharding |
|---|---|---|---|
| `q_a`, `q_a_norm` | [1536,4096], [1536] | FP8 `Fp8W`, bf16 | replicated |
| `q_b` | [Hl·256, 1536] | FP8 | rows of heads [r·Hl, (r+1)·Hl) |
| `kv_a`, `kv_a_norm` | [512,4096], [512] | FP8, bf16 | replicated |
| `w_uk`, `w_uv` | [Hl,256,512] each | bf16 | kv_b_proj rows of the rank's heads, split k / v (absorbed form) |
| `o` | [4096, Hl·256] | FP8 | columns of the rank's heads, so the output is a partial sum |
| `idx_wq` | [4096,1536] | bf16 | replicated |
| `idx_kg` | [256,4096] = wk ‖ index_kpool_compress_gate | bf16 | replicated |
| `idx_wp`, `idx_kn_w`, `idx_kn_b`, `idx_ape` | [32,4096], [128], [128], [4,128] fp32 | | replicated |

- The checkpoint has no `wk` bias; `shard_dsa` asserts this. The LayerNorm `k_norm` has weight and bias.
- About 38 MB per rank per layer (0.42 GB for 11 layers).
- The FP8 slices are on 128-row and 128-column boundaries and use the Trainium e4m3 re-encoding (`common.load`).
- `shard_dsa` asserts that the config dimensions match the module constants.
- Plan 10 (`DSA_BF16_WEIGHTS`): `q_a`, `q_b`, `kv_a` and `o` (`FP8_LINEARS`) are loaded as `Fp8W` and, with the flag
  on, returned dequantized to BF16 once at load (`bf16_linears` = `common.dequant`, the op `lin` otherwise runs
  in-graph every call: fp8 -> fp32, times the fp32 block scale, -> bf16). The graphs then read a resident BF16 weight
  and skip the per-step dequant (j6 NTFF: ~98 us of `common.py:42` in the attention phase + ~15 us hoisted per DSA
  layer at decode, row-independent). Cost: +19.9 MB per rank per layer (+219 MB for 11 layers). A/B and bitwise
  checks: `bench_dsa --bf16-ab <dir>` (+ `--bf16-iso`); CPU test `tests/test_dsa_bf16_weights.py`. Default on.
  - Device (j14, one core, layer 3 rank 0, C 8192, one system-profile session, 3 interleaved rounds): decode B 8
    428.6 -> 356.2 us, B 16 529.9 -> 473.8 us, prefill T 4096 @ 4096 15.235 -> 14.523 ms per call. NTFF at B 16: the
    `common.py:42` dequant (97.8 us) is gone, the projection GEMMs `common.py:51` 51.8 -> 34.1 us; the attention
    kernel looks ~30 us longer (the dequant had overlapped it), so ~57 us of the 98 were on the critical path.
    +19.92 MB per rank per layer (projections 19.93 -> 39.85 MB).
  - The load-time BF16 weights equal the device's in-graph dequant bitwise. Outputs are NOT bitwise the Fp8W graphs':
    the compiler tiles the GEMMs differently for a resident weight (B 8 bitwise; B 16 whole y rows differ by ~1e-5
    on 0-2 rows, depending on row content, not position; prefill y rel 7.6e-4, 83 latents 1 ulp, 2 of 8.4 M pool
    selections). Allowed by the contract (BF16 dequant of the checkpoint).
  - Isolation and determinism hold with the flag on (j19): one request at rows 0/7/15/9 of B 16 and rows 3/7 of
    B 8, with different batch-mates and padded rows, gives bitwise the same y row, visible scores, poolsel and slot
    caches; a prefill chunk's first 1000 rows are bitwise the same for n_valid 4096 vs 1000 with random / zero pad
    tails, re-randomized other slots and another slot; every case repeats bitwise.

### Caches, write and read semantics

- **Layout.** Each cache is per layer and per rank, replicated over the TP group: `lat [S,Cmax,512]`,
  `ik [S,Cmax,128]` and `ig [S,Cmax,128]`, all bf16. Each slot is contiguous. Slot 0 is scratch.
- **What is stored.** Position p of a request lives at `[slot, p]`:
  - `lat` holds the `kv_a_layernorm` output;
  - `ik` holds the indexer key after `k_norm`;
  - `ig` holds the raw gate scores. The `ape` is added at pooling time.
  - Round 3: `pk [S, Cmax/4, 128]` fp32 caches the pooled keys (see "Pooled-key cache"); without `pk` they are
    recomputed from `ik`/`ig[:C]` every step.
- **Write.** Row t of group b goes to `[slots[b], start[b]+t]` if `t < n_valid[b]`. Otherwise it goes to scratch
  slot 0, at the same position clamped to `Cmax-1`.
  - The write is one 2-index `cache[slot_idx, pos_idx] = v` (index_put) on the region input itself, with no views.
  - The write happens before the read in the same graph, so the step attends to its own tokens.
  - Padded rows never touch real slots. The test checks this (`padding_rows_untouched`, `other_slots_untouched`).
- **Read.** `cache[slots][:, :C]` (gather the slots, then slice).
- **Visibility.** Rows attend only to positions `<= p` of their own slot. Contents above `start+n_valid` in the
  slot are never read unmasked, so stale data is harmless and slot reuse needs no zeroing.
- **Padding rows** may use any slot. Decode padding should use slot 0. Their outputs are garbage, but finite: every
  row has at least one unmasked key.
- **Memory.** 1536 B per token per layer, i.e. 16.9 KB per token for all 11 DSA layers, replicated on every TP rank.
  - Per slot at Cmax = 16384, that is 277 MB per rank.
  - Example: 32 slots × 16k is 8.9 GB per rank, a large share of the 24 GiB. Size Cmax and S with this in mind.

## Pooled-key cache (round 3, engine default)

Decode used to re-pool `ik`/`ig[:C]` for every row and step: 62% of DSA decode at B 64 (`p3_decode_64_16384_8.log`),
1.04 -> 1.60 ms per layer from B 8 to 16 at C 8192. The engine now keeps one `pk [S, Cmax/4, 128]` fp32 cache per DSA
layer (17 x 2304 x 128 x 4 B = 20 MB per layer and rank, 220 MB for 11 layers) and passes it to `dsa_forward`:

- **Value.** Pool j of a slot is `pool_keys` of its tokens 4j..4j+3 (the same function and fp32 result as the
  recomputation; no new rounding).
- **Prefill (T > 1).** Recomputes the pooled keys over `[:C]` exactly as before (scores unchanged) and stores all C/4
  of them in `pk[slot, :C/4]` (a 2-index put; padded / idle groups -> slot 0). Complete pools get their final value
  (pools of earlier chunks are recomputed identically); a pool spanning the chunk end and future pools get garbage
  that stays masked until a later step rewrites them.
- **Decode (T == 1).** After the token write, pools only its own pool j = pos // 4 from `ik/ig[slot, 4j:4j+4]`
  (`own_pool_keys`), stores it (`pk_write`, padded rows -> slot 0) and scores against `pk[slots][:, :C/4]`
  (`read_ctx`) instead of re-pooling. The pool is complete exactly at pos % 4 == 3, when it becomes visible.
- **Why stale data is never used.** A pool is read unmasked only once 4j+3 <= p, and the step that writes token 4j+3
  (a prefill chunk containing it, or the decode step at 4j+3) writes pool j after that token, in the same graph, before
  the read. Masks, the open pool's tail, the exact top-512 selection and the attention are unchanged.
- **CPU test** (`glmflash/neuron/tests/test_dsa_pk.py`, real layer-3 weights): pk path vs recompute over prefill
  chunks with non-pool-aligned boundaries (1022 / 2045), padded rows, stale random slot contents, and 20 decode steps of
  two slots at different pool phases (exact top-512 live, pools completing every 4 steps) plus a padded row: identical
  selections, scores equal within fp32 rounding (<= 1e-5 rel), outputs equal; afterwards every complete pool in the
  cache equals `pool_keys` of the final `ik`/`ig`; a decode step's scores ignore later edits of `ik`/`ig` of complete
  pools (it reads the cache) and follow edits of `pk`.
- **Startup self-test** (`glmflash/service/selftest.py`, `dsa_b8` / `dsa_b16`): every rank runs the decode with `pk`
  at B 8 (7 rows + a padded row) and B 16 at C = 9216 over contexts of 2100-9100 tokens (half the rows completing a
  pool whose cached value is garbage before the step) against an fp32 recompute: scores over the visible pools, the
  completed pools' scores and the outputs (over the device's own selection, which must be the exact top-512 of its own
  scores), rel err <= 2e-2; codes 26/27/28 (B 8 fail/error/timeout), 29/30/31 (B 16). Round 8: the same region now runs
  the sparse decode kernel (the production default), and each test adds a case `dsa_b8_edge` / `dsa_b16_edge` at
  C = 9216 (a fresh slot at pos 0-2, the first pool at pos 3, < 512 / exactly 512 / 513 visible pools, the last
  position, a padded row; every row's output must be finite) under the same codes.

## Implementation

- **Projections.** Weights are dequantized from FP8 in-graph (`common.lin`), or are already BF16 with
  `DSA_BF16_WEIGHTS` (plan 10). The norms compute in fp32.
  - `q_resid = RMSNorm(q_a x)` in bf16.
  - `q = q_b q_resid`.
  - `latent = RMSNorm(kv_a x)`.
  - `q_idx = wq_b q_resid` in bf16.
  - `[ik_raw | ig] = idx_kg x`, then `ik = LayerNorm(ik_raw)` (fp32 math, rounded to bf16).
  - `wts = weights_proj(x)` in fp32, times 32^-0.5.
- **Pooled keys.** `pk = Σ_i softmax_i(ig_i + ape_i) ⊙ ik_i` over the 4 tokens of each pool, in fp32. The
  softmax over 4 is unrolled with exact max subtraction, about 20% faster than `softmax(dim=2)`. It is computed for
  every pool of `[:C]`; incomplete or future pools are masked by the selection.
- **Scores.** `sc[t,j] = Σ_h wts_h · relu(q_idx_h · pk_j / √128)`. The matmul is fp32 and chunked by rows
  (`SCORE_CHUNK_BYTES` = 256 MB).
- **Selection** (`select_pools`, exact):
  - Pool j is visible iff `j < (p+1)//4`, i.e. 4j+3 <= p.
  - A row with <= 512 visible pools keeps all of them. This is a static shortcut when C/4 <= 512.
  - Otherwise the row keeps the top 512. The method:
    1. `kth` = the exact 512-th largest visible score (invisible pools are set to -inf);
    2. `sel = s > kth`, plus the first `512 - #(s > kth)` pools with `s == kth` in increasing pool index (cumsum).
  - This is exactly the reference's stable descending sort (ties go to the lower pool), including -0.0 == +0.0:
    -0.0 is canonicalised to +0.0 first.
  - The token mask is the pool mask × 4, OR the tail `[4·((p+1)//4), p]`.
- **`kth` methods.**
  - `radix` (default): a radix select over the order-preserving int32 key of the fp32 scores.
    - Sign first, then 31 binary-lifting passes (5 bits per pass for a single row). Each pass is a
      `count(vals >= thr)` over the row.
    - The counts compare **fp32 values** against the candidate's fp32 image, which is 5x faster than int32 compares
      on device.
    - Candidates below -FLT_MAX are NaN and count 0. This only happens for rows with fewer than 512 finite values,
      which are overridden.
  - `topk`: `torch.topk(..).values[..., -1]`. Only the value is used, so the topk tie order does not matter.
  - Both are exact. Device selections equal `ops.indexer_select` run on the device's own scores in 100% of rows,
    in every test case. Radix is 2-3x faster.
- **Attention (absorbed MLA, `mla_attention`).**
  - `q_lat = (q_h @ W_uk_h) · 1/16` → [B,T,Hl,512] (the scale is exact in bf16).
  - Logits `q_lat · lat[:C]` are a bf16 matmul, then fp32. The mask uses -1e30.
  - The softmax is fp32; P is cast to bf16; `o_lat = P @ lat[:C]`; `o = o_lat @ W_uv_hᵀ`; then the o_proj columns.
  - Prefill rows are chunked so that one chunk's fp32 logits are <= `ATTN_CHUNK_BYTES` (1 GiB).
  - The cache stays latent. No per-head K/V is ever materialised.
- **`attn="sparse"`** (`mla_attention_sparse`). It gathers the <= 512 selected pools of each row as 4 KiB rows of
  `lat.view(S, Cmax/4, 2048)`, plus the open pool. The indices are compacted by a `topk` over distinct keys. It is
  exact (decode test below), but **not usable**:
  - decode B=64 is 51 ms vs 7.3 ms dense, because of the in-graph-index gather;
  - prefill T=2048 fails to compile:
    `[NCC_EBVF030] Instructions generated by compiler 8963604 exceeds the typical limit of 5000000`.

## Sparse decode kernel (round 8, engine default at decode)

Before round 8 the decode attention (`attn="dense"`) read each row's whole context `lat[slot, :C]` (8192 tokens x 512
at C 8192), transposed and multiplied all of it, and masked it down to the selection: one-core profile at B 16, C 8192
(`campaigns/glm8k1k/round8/tick8/dsa_devprof_summary.json`): 1.256 ms per call, 339 MB read from HBM, 75 of the 90
GFLOP of TensorE work transposes. Decode now attends only the tokens the mask kept.

- **Path.** `dsa_forward(..., attn="auto")` (the default; the engine's call is unchanged): T == 1 ->
  `mla_attention_decode`; T > 1 -> the dense masked attention as before. Projections, the cache writes, `pk`, scores and
  the exact radix top-512 `select_pools` are the same code; on identical inputs `scores` and `poolsel` equal the dense
  path's bit for bit (`test_dsa_decode_nki.py` (d)). No dense `lat[slots][:, :C]` read is built at decode.
- **Steps** (all in the layer's region):
  1. `q_lat = einsum(q, W_uk) * 1/16` (bf16, as the dense path).
  2. `compact_pools`: nkilib `core.subkernels.find_nonzero_indices` (GpSimd `nonzero_with_count`; imported from nkilib,
     the subkernel the prefill MoE mapping runs) on the [P, B] fp32 pool mask, called as prefill calls it (`col_start_id`
     0, `n_cols` B, one chunk of P; P padded to a multiple of 128, B to even) -> per row the selected pool ids in
     ascending order (-1 after the last) and the counts.
  3. `decode_kernel_args` (fp32 bookkeeping, exact below 2^24): the flat pool rows `slot * Cmax/4 + pool` as
     `idxT [128, B*4]` (entries past the selection -> pool 0 of the row's slot), the open pool's row
     `slot * Cmax/4 + min((pos+1)//4, Cmax/4 - 1)`, the additive key mask `bias [128, B*5]` (0 kept / -1e30 dropped);
     every id clamped into [0, S * Cmax/4). `lat_rows = lat.view(S * Cmax/4, 2048)` is the post-write cache itself.
  4. The kernel `dsa_decode_nki.dsa_decode_tkg` on the LNC2 grid -> `o_lat [B, Hl, 512]` bf16.
  5. `o = o_lat @ W_uv^T`, then the o_proj columns (unchanged).
- **Kernel** (static unroll, rows split over the 2 programs, B even, (B / 2) * Hl <= 128; `mla_attention_decode` pads an
  odd B with one row and splits B > 32 into kernel calls of 32):
  - gathers: per row 4 DMAs of 128 pool rows (4 KiB each, one per partition) with a [128, 1] int32 SBUF vector offset
    (nkilib moe_cte's form) into the row's own token-major buffer [128 pools, 4 tiles, 4 tokens x 512]; all rows of a
    softmax group are issued up front (16 KiB per partition and row: G = min(B/2, 8) buffers);
  - the open pool: one scalar-offset HWDGE read per row ([[512, 4], [1, 512]] inside the 4 KiB row) into partitions
    4b..4b+3 of a shared tail tile;
  - logits key-major (pools on the 128 partitions): per (tile, token) the bit-exact TensorE transposes of the token's
    4 latent chunks are the stationary operand, the row's q^T [128, Hl] the moving one, 4 chunks accumulated in fp32
    PSUM; + the mask; the tail's logits for every (tail token, row) pair from 4 matmuls, masked to the row's own visible
    tokens;
  - one batched softmax chain per group (fp32 statistics): per-partition max over the 17 blocks, the cross-partition
    max by a TensorE transpose + VectorE reduce, broadcast back by a ones matmul; `E = exp(S - max)` (ScalarE, fp32);
    `P = bf16(E)`; the denominators `sum E` in fp32 (per-partition sums, then the partition sum on TensorE over an exact
    3-way bf16 split with a ones column); `reciprocal` on VectorE;
  - P x lat: per row 17 accumulating matmuls into one fp32 PSUM bank [Hl, 512], the stationary P [128 pools, Hl] of
    each (tile, token) block and the gathered token-major rows as the moving operand (no transpose), then the tail;
    `o = PSUM * (1 / sum)` in fp32, one bf16 rounding; one output DMA per program.
- **Token set and numerics.** Exactly today's mask: the selected pools x4 plus the open pool's tokens `<= pos`;
  unselected, incomplete and future pools and stale slot contents get -1e30 added (exp exactly 0). Every row keeps
  >= 1 key (the token `pos` when (pos + 1) % 4 != 0, else the just-completed pool, which is visible and selected), so
  padded rows (slot 0, pos 0: token 0) are finite. Same absorbed MLA (bf16 operands, fp32 accumulation, fp32 softmax
  statistics); the weights are normalised after P x lat (fp32) instead of before rounding P to bf16.
- **DMA forms and DGE.** Runtime offsets only on the HBM source of the two forms above, both from the 2-D
  [S * Cmax/4, 2048] view, `indirect_dim=0`, a two-level pattern with a non-zero partition step inside one row; offset
  tiles are dedicated SBUF int32 tensors written by `tensor_copy`; `oob_mode` error; no dma_transpose, no [128, M > 1]
  offset, no runtime-offset write, no compute at a runtime offset. **The gathers run on the software DGE** (descriptors
  generated by GpSimd; queue `qPoolDynamic`): HWDGE cannot take a vector offset (the NKI front end rejects
  `dge_mode=hwdge` with "dma_copy_indirect only supports SWDGE"), so they use moe_cte's default form (no `dge_mode`).
  The open-pool reads are HWDGE (Sync / Scalar queues).
- **Gather volume.** Per row 512 pool rows + the open pool = 513 x 4 KiB = 2.0 MiB (B 16: 32 MiB per call, against 339 MB
  for the dense read). Padding entries (rows with < 512 selectable pools, padded batch rows) gather pool 0 of their own
  slot; 8k1k decode rows always select 512.
- **CPU verification** (`test_dsa_decode_nki.py`, `test_selftest_cpu.py`): see the table below. The NKI simulator and
  BIRSim agree on the compiled program (output rel diff 1.6e-4).
- **Compile (neuronx-cc 2.28 + BIRSim, perf-sim).** The kernel compiles in ~2-4 s; its perf-sim span per call (one
  program, both identical) is flat in the context length (it always gathers 512 pools): see the table. The compaction
  compiles to a NEFF; BIRSim aborts on nkilib's own kernel (NCC_ISIM019 "Uninitialized read" at
  find_nonzero_indices.py:516: the transpose reads the unwritten columns of its 16-strided staging tile, benign on device
  where the prefill mapping runs it), so its values are checked under the NKI simulator.

| B (rows) | kernel perf-sim span / call | compaction perf-sim span | kernel BIRSim vs fp32 token set |
|---|---|---|---|
| 8 | 83.3 us (C 2048 and 9216) | 11.6 us (C 2048) / 14.5 us (C 9216) | 1.0e-3 - 1.9e-3 |
| 16 | 155.5 us (C 2048 and 9216) | 15.6 us (C 2048) / 21.5 us (C 9216) | 1.1e-3 - 1.9e-3 |
| 32 | 302.4 us (2 softmax groups per program) | 31.1 us (C 9216) | 1.9e-3 |

The plan's per-layer targets at C 8192 are <= 0.45 ms (B 8) and <= 0.65 ms (B 16) for the whole DSA decode (today
0.878 / 1.256 ms); the kernel + compaction estimates are ~0.10 / ~0.18 ms of that. The perf-sim was ~1.0-1.3x the
engine's measured time for round 4's kernel (NOTES.md, round 7); the device time is the post-round probe's to measure:
`bench_dsa.py --grid r8 --impl radix+pk+dense` against `--impl radix+pk+nki`.

| CPU check (real layer-3 weights, TP ranks 0 and 7) | rel err |
|---|---|
| attention vs fp32 dense `mla_attention` / fp32 `mla_attention_sparse` over the same selection, B 1 / 8 / 16, C 2048-9216 | 1.8e-3 - 3.3e-3 |
| layer output vs the dense path (`attn="dense"`, bf16) | 1.5e-3 - 5.8e-3 |
| kernel alone vs the fp32 token set (random data, B 2-32) | 1.2e-3 - 1.4e-3 |
| startup self-test cases (CPU emulation): dsa_b8 / _edge / dsa_b16 / _edge | 4.0e-3 / 4.5e-3 / 4.0e-3 / 3.6e-3 |

Injected kernel faults fail the self-test with the DSA code (`test_selftest_cpu.py`): the open pool's tail dropped
(edge rel err 0.54), the cache read before the step's write (0.68-1.05), one pool tile dropped (0.09-0.28), the next
slot's rows gathered (0.68-1.5).

## Device findings (all device ms from `runtime.device_bench`, one LNC2 core)

- **Cache write is flat in cache size.** The `put2` and flat-view `index_copy_` forms cost the same and are flat:
  - decode B=64, write only: 0.031-0.034 ms at 195 MB, 1.5 GB and 6.2 GB caches;
  - prefill T=2048: 0.08 ms at 12-192 MB;
  - whole decode step: 2.69 / 2.69 / 2.70 ms with 0.4 / 1.6 / 6.2 GB caches (`logs/dsa/p8*.log`).
  - The QSA aliased-view slowdown in NOTES.md did not reproduce in this graph. The 2-index form is used.
- **Read: `cache[:, :C][slots]` copies the [S, C] slice of every slot.** The gather happens after the copy:
  - decode B=64, C=4096: 0.42 ms at S=65, 1.31 ms at Cmax=16384 and 9.6 ms at S=260 (`p10_64_4096.log`);
  - whole step: 2.69 → 9.0 ms (`old/p8b_decode_before_readfix.log`).
  - `cache[slots][:, :C]`, `index_select` and 2-index gathers are flat (0.42 ms). **Fixed**: `read_ctx` gathers
    first.
- **Selection cost.**
  - int32-key radix: 3.1 ms → fp32-compare radix: 0.59 ms (2048 rows × 1024 pools).
  - At 4096 × 4096: 27 → 4.4 ms. `torch.topk` values: 2.4 / 23 ms.
  - The bool/int32 tie step was 1.2 ms; the fp32 form is 0.19 ms.
  - Multi-bit radix passes lose for ≥ 8 rows. For example, at 64 rows bits 1/2/3/4/5 cost 0.30/0.46/0.52/0.70/1.06
    ms. They win only for one row (0.18 → 0.10 ms at bits=5).
- **Attention chunking.** Larger logit chunks are faster at long context: 64 MB / 256 MB / 1 GiB chunks give
  70 / 52 / 44 ms for attention alone (T=4096, C=16384, Hl=16). Whole op: 86.5 / 83.4 ms at 256 MB / 1 GiB, and
  78.0 ms at 2 GiB. The default is 1 GiB (memory headroom). Mask variants make no difference: an additive fp32 or
  bf16 bias, or exp-normalise after PV, each come within ±10%.
- **Pool keys.** softmax(dim=2) 5.7 ms, unrolled 4.7 ms, no-max 3.9 ms (unsafe), bf16 3.8 ms (rel err 1.7e-3).
  These are at decode B=64, C=16384.
- **Compile.** One region per (phase, B/T, C, tp) shape. Bench compile + first call: 6-137 s (median 18 s). The
  largest is prefill T=4096, C=16384, tp4. No compile failures in the default configuration.

### Where the time goes (separate regions per piece, device ms)

| shape | project | write | read+pool keys | scores | select (radix / topk) | attention | o_proj | whole op |
|---|---|---|---|---|---|---|---|---|
| prefill T=2048 C=4096 tp8 | 0.96 | 0.12 | 0.05 | 1.01 | 0.94 / 2.74 | 2.88 | 0.39 | 6.04 |
| prefill T=4096 C=16384 tp4 | 2.19 | 0.22 | 0.11 | 7.88 | 9.96 / 23.0 | 44.4 | 1.80 | 83.3 |
| decode B=64 C=16384 tp8 | 0.16 | 0.03 | 7.72 | 0.34 | 0.56 / 0.90 | 3.63 | 0.09 | 10.8 |
| decode B=1 C=16384 tp8 | 0.14 | 0.02 | 0.11 | 0.03 | 0.46 / 0.91 | 0.15 | 0.08 | 0.79 |

(`logs/dsa/p3_*.log`. "read+pool keys" includes the `lat` gather. "attention" includes the token mask and
`W_uk`/`W_uv`.)

- **Prefill** is dominated by dense masked attention, which does C/2051 times the selected work: 8x at C=16384.
  It is mostly elementwise (fp32 softmax over T·Hl·C logits), not matmul.
- **Decode at large B·C** is dominated by recomputing pooled keys over the whole context and by the dense
  attention.

## Correctness (device vs CPU fp32 reference, real weights, tp=8, 8 ranks run sequentially on one core)

Test setup:

- One synthetic sequence of 4160 tokens: bf16 hidden states, RMS-normalised, times `input_layernorm` weight.
- Steps:
  - A: prefill T=2048, start 0, C=2048 (dense regime);
  - B: prefill T=2048, start 2048, C=4096 (2045 rows select the top 512 of up to 1024 pools);
  - C: prefill T=64, start 4096, C=8192, `n_valid` = 50;
  - D: decode B=4 at positions 2052, 2999, 3500, 4095, C=4096 (slots host-filled from the reference);
  - E: decode B=1 at position 4146, C=8192 (the slot was written on device by A-C).
- Partials of the 8 ranks are summed on CPU.

Columns:

- `y err`: vs the independent fp32 chain.
- `y err (dev sel)`: vs the fp32 chain over the device's own token selection. This is the attention numerics
  without selection flips.
- `sel rows equal`: the fraction of rows whose pool set equals the reference's.
- `overlap`: mean / min fraction of reference pools that were selected.
- `exact`: the device selection vs `ops.indexer_select` on the device's scores.

| layer | select | step | y err | y err (dev sel) | scores err | sel rows equal | overlap mean / min | exact |
|---|---|---|---|---|---|---|---|---|
| 3 | radix | A prefill 2048 @2048 | 4.0e-3 | 4.0e-3 | 2.0e-3 | 1.000 | 1.0000 / 1.0000 | 1.0 |
| 3 | radix | B prefill 2048 @4096 | 1.00e-2 | 4.1e-3 | 2.1e-3 | 0.650 | 0.9993 / 0.9961 | 1.0 |
| 3 | radix | C prefill 64 (50 valid) @8192 | 1.15e-2 | 4.2e-3 | 2.2e-3 | 0.460 | 0.9988 / 0.9961 | 1.0 |
| 3 | radix | D decode B=4 @4096 | 1.15e-2 | 3.7e-3 | 2.4e-3 | 0.250 | 0.9985 / 0.9980 | 1.0 |
| 3 | radix | E decode B=1 @8192 | 4.3e-3 | 4.3e-3 | 2.3e-3 | 1.000 | 1.0000 / 1.0000 | 1.0 |
| 43 | radix | A | 6.5e-3 | 6.5e-3 | 2.6e-3 | 1.000 | 1.0000 / 1.0000 | 1.0 |
| 43 | radix | B | 1.09e-2 | 6.1e-3 | 2.7e-3 | 0.604 | 0.9992 / 0.9922 | 1.0 |
| 43 | radix | C | 1.68e-2 | 6.4e-3 | 3.2e-3 | 0.420 | 0.9984 / 0.9941 | 1.0 |
| 43 | radix | D | 9.1e-3 | 5.6e-3 | 3.1e-3 | 0.500 | 0.9990 / 0.9980 | 1.0 |
| 43 | radix | E | **2.83e-2** | 6.2e-3 | 2.8e-3 | 0.000 | 0.9961 / 0.9961 | 1.0 |
| 3 | topk | A / B / C / D / E | 4.0e-3 / 1.00e-2 / 1.15e-2 / 1.15e-2 / 4.3e-3 | 4.0e-3 / 4.1e-3 / 4.2e-3 / 3.7e-3 / 4.3e-3 | same | same as radix | same | 1.0 |
| 3 | radix, attn=sparse | D decode B=4 @4096 | 1.15e-2 | 3.7e-3 | 2.4e-3 | 0.250 | 0.9985 / 0.9980 | 1.0 |

- **Cache entries written on device** (slot 3, 4147 tokens, vs the fp32 reference):

  | layer | lat | ik | ig |
  |---|---|---|---|
  | 3 | 2.8e-3 | 2.3e-3 | 1.7e-3 |
  | 43 | 2.9e-3 | 2.3e-3 | 1.7e-3 |

  Padding rows (C: rows 50-63) left slot 3 untouched, and unused slots 6 and 7 stayed zero.
- **The selection procedure is exact.** On identical scores it reproduces the reference's stable top-512 in 100%
  of 4107 rows per layer, including ties and -0.0.
- **Pool-set agreement with the independent fp32 chain is 99.6-100% per row.** Only 42-65% of sparse rows have an
  *identical* set: 1-4 of 512 pools near the 512th score flip, because of bf16 rounding.
  - A CPU experiment on layer 3 rows 3000-3255 (`flip_src`) splits the cause:
    - fp32 scores computed from bf16-rounded `ik`/`ig` caches alone: 78% of rows identical;
    - bf16 `q_idx` alone: 69%;
    - both: 65%;
    - the whole bf16 chain: 59%.
  - The bf16 caches are part of the contract, so ~78% is the ceiling without changing the cache dtype. An fp32
    `q_idx` (an fp32 1536×4096 matmul, ~2 ms at T=4096) would buy +6 points. This was not done.
- **The flips dominate the end-to-end error.**
  - On the device's own selection the error is 3.7-6.5e-3 everywhere.
  - Against the independent selection it is up to 1.7e-2 for multi-row steps, and 2.8e-2 for one single decode row
    whose 2 flipped pools carried noticeable weight (layer 43, E).
  - `pytest` therefore asserts `y err (dev sel) < 2e-2`, `y err < 5e-2` (as the QSA family did) and exact = 1.0.
    Result: `2 passed` (layers 3 and 43, 228 s with the cached reference; `logs/dsa/test_pytest.log`).
  - The reference outputs are cached in `/scratch/tmp/dsa_ref` (`DSA_REF_CACHE`). Building them takes 3-7 min of
    CPU per layer.

## Timing (`logs/bench/dsa.jsonl`)

`device_ms` is the NRT device time from `runtime.device_bench` (median of 20). `latency_ms` is the synced wall
time from `runtime.bench`, on a loaded host. Bench setup:

- One region per call; real layer-3 weights of rank 0.
- Caches S = B+1, Cmax = C. The cost is independent of S and Cmax; see the read fix above.
- Prefill = one chunk of T at the end of the context (start = C-T).
- Decode positions are C-1-U[0, C/16).
- The tp column is the MLA head split (Hl = 16 at tp4, 8 at tp8); the indexer is replicated, so its cost is the
  same at every tp.

**prefill, tp=4 (Hl=16)**: device ms / wall latency ms

| T \ C | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|
| 128 | 0.48 / 0.80 | 1.01 / 1.47 | 1.48 / 2.17 | 2.76 / 3.50 |
| 512 | 1.18 / 1.72 | 2.46 / 2.78 | 4.28 / 5.14 | 9.05 / 9.87 |
| 1024 | 2.02 / 2.29 | 4.25 / 5.05 | 7.93 / 8.75 | 17.36 / 18.32 |
| 2048 | 3.91 / 4.46 | 8.42 / 9.20 | 15.39 / 16.61 | 39.50 / 41.13 |
| 4096 | - | 16.57 / 17.39 | 31.43 / 32.59 | 83.29 / 84.51 |

**prefill, tp=8 (Hl=8)**: device ms / wall latency ms

| T \ C | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|
| 128 | 0.34 / 0.90 | 0.82 / 1.21 | 1.15 / 1.69 | 1.95 / 2.97 |
| 512 | 0.76 / 1.29 | 1.80 / 2.54 | 3.04 / 3.67 | 6.27 / 7.23 |
| 1024 | 1.26 / 2.02 | 3.04 / 3.59 | 5.64 / 6.30 | 11.68 / 12.56 |
| 2048 | 2.37 / 2.89 | 6.04 / 6.71 | 10.93 / 12.15 | 23.87 / 25.45 |
| 4096 | - | 11.68 / 12.72 | 21.95 / 23.23 | 52.86 / 54.09 |

**decode, tp=4 (Hl=16)**: device ms / wall latency ms

| B \ C | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|
| 1 | 0.30 / 0.54 | 0.50 / 0.81 | 0.54 / 0.90 | 0.89 / 1.42 |
| 4 | 0.37 / 0.74 | 0.69 / 1.11 | 0.87 / 1.29 | 1.43 / 1.88 |
| 8 | 0.43 / 0.86 | 0.85 / 1.22 | 1.18 / 1.72 | 1.97 / 2.41 |
| 16 | 0.74 / 1.41 | 1.07 / 1.58 | 1.60 / 1.89 | 2.91 / 3.60 |
| 32 | 1.17 / 1.97 | 1.72 / 2.30 | 2.92 / 3.84 | 6.21 / 6.87 |
| 64 | 1.27 / 1.80 | 2.94 / 3.55 | 5.76 / 6.71 | 13.41 / 14.26 |

**decode, tp=8 (Hl=8)**: device ms / wall latency ms

| B \ C | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|
| 1 | 0.20 / 0.47 | 0.39 / 0.79 | 0.46 / 0.83 | 0.79 / 1.24 |
| 4 | 0.26 / 0.88 | 0.60 / 1.11 | 0.75 / 1.25 | 1.31 / 1.92 |
| 8 | 0.33 / 0.75 | 0.73 / 1.12 | 1.04 / 1.58 | 1.90 / 2.54 |
| 16 | 0.32 / 0.84 | 1.01 / 1.78 | 1.59 / 2.31 | 2.88 / 3.57 |
| 32 | 0.70 / 1.20 | 1.45 / 1.92 | 2.58 / 3.37 | 5.00 / 5.68 |
| 64 | 1.13 / 1.49 | 2.69 / 3.37 | 5.31 / 6.12 | 10.77 / 12.14 |

Compile + first call (`compile_s`): 6-137 s, median 18 s.

## Open issues

- **Prefill attention is dense over C.** For the T=4096, C=16384 chunk this is 44 of 83 ms (tp4). Only
  2051 of up to C keys per row are selected.
  - A gathered sparse attention would cut the work by ~C/2051. Doing it with torch gathers does not compile
    at T=2048 (NCC_EBVF030) and is 7x slower at decode.
  - An NKI kernel is needed: a flash-style kernel that streams the selected 4 KiB pool rows into SBUF, or a
    block-sparse union per 128-row tile.
  - The masked softmax is elementwise-bound (~22 G logits/s), not matmul-bound.
- **Decode recomputed pooled keys over the whole context every step:** 7.7 ms of 10.8 at B=64, C=16384. Round 3
  adds the pooled-key cache (above, 128 B per pool = 32 B per token per layer); its device time is the post-round
  probe's to measure (`bench_dsa.py --phase decode --impl radix+pk` vs `--impl radix`).
- **Prefill selection at long C** costs 10 ms at T=4096 × 4096 pools (31 count passes over 16M scores). The NKI
  rotational top-k (`vllm_neuron.functional.topk`, used by QSA) was not tried; its tie order would need the same
  `_topk_exact` post-step.
- **Decode attention** at B=64, C=16384 (3.6 ms + 1.6 ms gather) moved the whole [B, C, 512] latent context. Round 8
  replaces it with the sparse NKI kernel (above): 2 MiB of gathered pool rows per row, whatever C.
- **Selection flips vs fp32** (see above) are inherent to the bf16 cache contract.
- **Not tested:** tp4 correctness (only tp8 was run; the shard code is generic, and tp4 is benched only); C > 16384;
  in-engine composition with collectives.
- **Probes and logs.**
  - `logs/dsa/test_final_busy_core.log`: a run that hit `Logical Neuron Core(s) not available` because a probe
    still held the core.
  - `logs/dsa/test_results_v1_int_radix.jsonl` and `test_results_v2_before_readfix.jsonl`: earlier code
    versions. Their numbers are identical except for the timing-only changes.
  - The `dsa_cache` row of the `--attn sparse --steps D` run reads 1.0 because slot 3 is never written in that
    run. It is meaningless and should be ignored.
  - `bench_v2_before_readfix.jsonl` and `bench_prefill_v1_attnchunk256MB.jsonl`: superseded bench rows.

## fp32 o_proj partial (round 13)

`dsa_forward` returns its o_proj partial in fp32: `y = lin(o, w["o"]).float()`, the `.float()` directly after the GEMM
(neuronx-cc keeps the product fp32, Tick 10; no extra cast op), so the engine's TP reduce-scatter sums fp32 partials and
`mhc.hc_post` rounds once to bf16 after the sum (HANDOFF round 13, fp32 cross-rank combines). Selection, attention and
caches are unchanged; the self-test's DSA cases compare `y` in fp32 against the fp32 reference as before.

## NKI decode front (round 14, engine default at decode)

Before round 14 the decode front between `project()` and round 8's attention kernel was a chain of small compiled torch
ops: the `read_ctx(pk)` gather, the fp32 scores, 31 dependent radix count passes, the cumsum tie step, `compact_pools`
(transpose, pad, nkilib `find_nonzero_indices`) and ~15 ops of `decode_kernel_args`. The region probe on the retained
code put the DSA phase of a decode layer at ~0.82 ms (B 8) / ~0.89 ms (B 16), of which the attention kernel is only
~0.10-0.18 ms (Tick 14). Round 14 runs that chain as one NKI kernel, `ops/dsa_front_nki.dsa_front_tkg`.

- **Path.** `dsa_forward(..., front="auto")` (the default; the engine's call is unchanged, no env flag): T == 1 with `pk`
  and the NKI attention -> front "nki"; everything else (prefill, `attn="dense"`, no `pk`) -> front "torch", today's
  block, which stays the self-test's and the CPU tests' reference (`front="torch"` explicitly). Both fronts run the same
  torch prefix: `project()`, the three `cache_write`s, `own_pool_keys` + `pk_write`, and after the kernels the same
  `q_lat` einsum, `W_uv` and the fp32 o_proj partial. `mla_attention_decode_front` pads an odd B with one row (slot 0,
  pos 0, zero operands) and splits B > 32 into kernel calls of 32, as `mla_attention_decode`; per call the front kernel
  builds (idxT, orow, bias) on device and round 8's kernel (unchanged) attends. `use_front_kernel(fn)` is the test hook
  (as `use_decode_kernel`).
- **Operands (the compiled torch block is the reference).** `score_operands(q_idx, wts, i, j)` is the one expression
  `scores` feeds its matmul (`q_idx[:, i:j].reshape(B, H, D).float()`, `wts[:, i:j]`); the NKI path passes exactly its
  result to the kernel as fp32 inputs (no bf16 kernel input, no fusion barrier, no re-rounding). Whether neuronx-cc keeps
  the bf16 F.linear output q_idx in fp32 (NOTES.md round 10) is unmeasured; with the shared expression both fronts see
  whatever the compiler keeps (`flip_src` above: a bf16/fp32 mismatch would flip ~30% of rows). The self-test logs
  which variant the torch block's device scores are closer to.
- **Scores** in torch's order, all fp32: per row and 128-pool sub-tile an fp32 TensorE transpose of the [128 pools,
  128 d] pk tile, an fp32 matmul with q^T (K = 128 = d) into PSUM [pools, 32 heads], then VectorE `x fp32(128^-0.5)`,
  `max(., 0)`, `x wts_h` and the sum over the 32 heads. CPU simulator / BIRSim against torch fp32 `scores`: <= 2.3e-7
  rel per row (the head sum's order differs). Pool j of a row lives on partition j // NT, free j % NT (NT = C / 512):
  each partition reads NT consecutive pools (one contiguous NT x 512 B run of the slot's pk row).
- **Selection** (`select_pools` exactly): `vals = min(s + 0.0, +-inf)` (-0.0 -> +0.0, invisible pools j >= (pos+1)//4
  -> -inf); P <= 512 is static (the visible pools); otherwise a radix select of the 512-th largest over the order key
  with every row of the program in each pass: the sign pass, then RADIX_BITS key bits per pass (3 at <= 4 rows per
  program, 2 above: perf-sim), each pass = thresholds `L ^ (c << sh)` (int32 bitvec, viewed as fp32; L is the running
  key XOR'ed into its fp32 image, so a candidate's image never needs a sign-dependent step), fp32 compares of every pool
  against every threshold, free-axis counts (bf16, <= NT) and exact partition sums by a ones matmul (fp32 PSUM, on every
  partition), digit = #(count >= 512), `L ^= digit << sh`. Then `s > kth` plus the lowest-index `512 - #(s > kth)` pools
  equal to kth: an inclusive scan of the ties along t (`tensor_tensor_scan`, restarting per row) plus the exclusive
  prefix over partitions by a strictly triangular ones matmul (exact integer counts). Rows with <= 512 visible pools
  keep every visible pool (rows with < 512 finite values may run the passes on NaN images; they are overridden).
  Integer hazard (`nki.api.shared`: arithmetic ALU ops and int <-> int conversions go through fp32): keys and
  thresholds only by xor / shifts on int32 tiles and `.view` bitcasts; counts, ids and rows stay below 2^24.
- **Compaction.** The selection of row r goes to column 16 r of a [128, NT, 128] bf16 tile; NT bf16 TensorE transposes
  put it on partition 16 r in pool order; GpSimd `nonzero_with_count` (one row per GpSimd core, 8 rows per
  instruction, nkilib `find_nonzero_indices`' instruction) lists the selected pools ascending with -1 after the last
  (only partitions 0, 16, ..., 112 are written: the tile is zeroed first); 4 fp32 transposes of the first 512 entries
  (integers < 2^12: exact) give the [128, (row, g)] layout; `rows = clamp(max(id, 0) + slot * P4, 0, S * P4 - 1)`,
  `bias = min(id, 0) * 1e30` and the tail block `(0 <= p - 4 r < (pos + 1) % 4) ? 0 : -1e30`, the open pool's row
  `clamp(slot * P4 + min((pos + 1) >> 2, P4 - 1))`: bitwise `decode_kernel_args(compact_pools(sel))`.
- **Pipelining.** Every engine keeps program order (NOTES.md round 9), so row i + 1's transposes are issued before row
  i's matmuls and the PSUM evictions alternate between ScalarE and VectorE; the pk reads (two 64-partition halves per
  row on the Sync / Scalar HWDGE queues) are all issued up front when B / 2 <= 8 (8 rotating buffers above).
- **DMA forms.** The only runtime-offset DMA is the scalar-offset HWDGE read of the 2-D `[S, Cmax/4 * 128]` pk view
  (`pk.view(S, -1)`: the cache itself, no copy) with `indirect_dim=0` and the two-level pattern `[[NT * 128, 64],
  [1, NT * 128]]` inside one slot row; each offset tile is a dedicated [1, 1] int32 SBUF tensor written by `tensor_copy`
  from the clamped slot (0 <= slot < S). Every other DMA is static; no vector offset, no dma_transpose, no stride-0
  partition pattern, no runtime-offset write, oob_mode error.
- **Why the projections, cache writes and pk update stay torch.** The self-test and the handoff require the caches
  (`lat`, `ik`, `ig`, `pk`) bitwise equal between the two fronts after the step: the compiled torch prefix is the
  reference of their values (its roundings of the FP8-dequantized GEMMs, the RMS / LayerNorm and the pool softmax are
  the compiler's, not the source text's), and a kernel re-implementation would have to reproduce them bit for bit. The
  HBM round trips they cost are small: one 128-float pk row per row is written and read back by the kernel's pk read
  anyway. Folding them in is a later step's (it needs its own bitwise reference case).
- **Why no TP split this round.** The indexer is replicated: every TP rank scores all B rows over all pools, and each
  rank needs the full selection for its heads. Splitting the pools over the 8 ranks needs an all-gather of the scores
  (or of per-rank top-512 candidates) between two kernels inside the DSA region: a new in-graph collective and a
  cross-rank dependency in every decode layer, where round 13 found rank waiting (not collective bytes) to dominate.
  The front is ~64 / ~92 us per call in perf-sim at B 8 / 16 (C 9216); the split would save at most ~50-80 us per layer
  against a collective's ~20-40 us plus skew, a trade for a later round with a device measurement of this one.

| perf-sim span per call (neuronx-cc 2.28, trn2, one program; both identical) | B 8 | B 16 |
|---|---|---|
| C 9216 (P 2304) | 64.0 us (3-bit passes; 66.3 at 2 bits) | 91.8 us (2-bit passes; 94.3 at 3 bits) |
| C 2048 (P 512, the static path) | 15.0 us | 24.5 us |

B 16 at C 9216: the pk reads end at ~37 us (16 reads of 590 KiB on the one modeled HWDGE track), the scores at ~44 us,
the 16 radix passes take ~34 us (~2.1 us each: compare + count ~1.3 us, the rest fixed per-instruction cost of the
serial chain), the tie step and the compaction ~11 us. The guidance was ~70 / ~130 us. Round 8's attention kernel adds
83 / 156 us; the composed DSA phase is the post-round probe's to measure (region probe, DSA+MoE against KDA+MoE).

| CPU check (`glmflash/neuron/tests/test_dsa_front_nki.py`) | result |
|---|---|
| synthetic edges (B 2-32, P 512-2304: ties straddling the 512-th at every partition / tile spread, +-0 scores, negative k-th, 1e-20 / 1e15 magnitudes, 511 / 512 / 513 visible, every pos % 4, pos 0, the last position, padded rows, slots 0 and S - 1) | selection bitwise `select_pools` on its own scores; scores <= 2.3e-7 rel per row; (idxT, orow, bias) bitwise |
| real layer-3 shards (TP 0 / 7), B 1 / 8 / 16 / 32, every context bucket 2048-9216 (58 cases), `dsa_forward` front nki vs torch | sets equal on every valid row, caches bitwise, y bitwise (equal selections: the same attention inputs), scores <= 2.1e-7 |
| NEFF + BIRSim, B 8 / 16 x C 2048 / 9216 | selection exact on its own scores, gather list bitwise, scores <= 3.1e-7 |
| DMA-form trace (B 8 / 16 / 32) | only the scalar-offset pk reads (2 per row) are dynamic |
| `engine._attn_dsa` (round 13's recorder) at B 8 / 16 | the front kernel once per call, no torch front op; NKI vs torch: bitwise caches and fp32 partials |

**Startup self-test** (`selftest.py`, test `dsa_front_vs_torch`, codes 57 / 58 / 59; runs before warm-up after the
KDA tests): the production region (`_dsa_region`, front "nki") against `_dsa_torch_region` (front "torch") on device,
layer 3, this rank's shard, fresh `.to(dev, copy=True)` copies of the same host caches, rank-independent seeds; cases
B 8 / 16 long contexts at every pool phase with garbage in the open and future pk pools and designed exact ties (8 copies
of the pooled key at rank ~508), B 8 / 16 edge rows (pos 0-2, 3, < 512 / = 512 / 513 visible pools, the last position,
the first decode after a prefill chunk ending pool-aligned and mid-pool with pk as prefill leaves it, a padded row) and
the C 2048 bucket. A near-tie guard re-seeds a case (<= 10 times) while the torch block's device scores have
min |s - kth| over s != kth below 1e-5 x the row's max |score| (it never reads the NKI outputs; exact ties stay in).
Limits: selected sets equal on the valid rows, the caches bitwise equal, every row finite, the NKI selection exact on
its own scores, y rel <= 1.5e-3. CPU emulation (`test_selftest_cpu.py`): all five cases pass at score 0, with the
source's bf16 q_idx and under an fp32-q_idx stand-in (`dsa_compiled_torch.qidx32`), and each injected fault fails
with code 57: a bf16-rounded q (against the stand-in), the reversed tie order, the pk read before the own-pool write,
the wrong slot, a NaN row. dsa_b8 / dsa_b16 (+ `_edge`) now run the NKI front (their region is the production path;
codes unchanged).

## NKI prefill attention and selection (plan 6, engine default at prefill)

Prefill (T > 1) before plan 6 ran the selection and the attention in torch: `select_pools` (31 radix count passes
over the [T, C/4] scores), `token_mask` ([T, C] bool) and `mla_attention` (dense masked softmax over all C keys of
cache[slot, :C] in 1 GiB fp32 logit chunks). Plan 6 (`ops/dsa_prefill_nki.py`, `attn="auto"` -> `"nki_prefill"` when
T % 128 == 0 and C % 512 == 0, i.e. every served prefill shape; other shapes keep `"dense"`):

- **Selection** (`dsa_prefill_select`, `prefill_select_bias`; `PREFILL_SELECT = "nki"`): from the torch scores
  (unchanged, so the selection is the retained one bit for bit) one kernel builds the [T, C] bf16 token bias
  (0 kept / -1e30 dropped) = `token_bias(select_pools(sc, pos), pos, C)`: rows on partitions, per row the radix
  select of `_kth_radix(bits=1)` (sign pass + 31 fused compare-and-count passes, `tensor_scalar_reduce`) on the fp32
  order key built with bitvec ops, the `_topk_exact` tie rule (inclusive scan of the ties), every visible pool when
  <= 512 are visible, and the open pool's tail tokens. `PREFILL_SELECT = "torch"` keeps the torch selection (the same
  bias, bit for bit).
- **Attention** (`dsa_prefill_attn`, `mla_attention_prefill`): flash-style absorbed MLA over cache[slot, :C] with the
  bias: per 128-row block (blocks dealt to the two LNC2 programs by key-tile count) and per head, logits in fp32 PSUM
  (the bias by an identity matmul, then 4 bf16 matmuls of qT x latT), online softmax over 2048-key superblocks (fp32
  max / sum, P = exp(S - m) in bf16 with the fused ScalarE row sum), TensorE transposes of P, PV into one fp32 PSUM
  bank, the output normalised in fp32 and rounded once. Key tiles above the chunk's last row are skipped statically
  (`start_max` = C - T below the largest bucket, where the engine guarantees start + T <= C; C - 1 at C == Cmax).
  q_lat / W_uv and the latT transpose stay in torch.
- Numerics: fp32 logits (the dense path's are the compiler's), the same selected token set; y ~4e-3 rel from the CPU
  fp32 reference, closer than the dense path (~4.6e-3) on real layer-3 weights (`tests/test_dsa_prefill_nki.py`).
- Self-test: `selftest.dsa_prefill` (codes 69-71): the production prefill region at T 4096, C 8192 (start 4096) and
  C = cmax (start 8192, 1000 valid rows), exact selection on its own scores, y vs the CPU fp32 reference on sampled rows.
- Bench: `bench_dsa --prefill-cmp OUT` (retained and new on identical inputs in one process: correctness, then the
  device ms of the whole op, the attention alone and the selection alone); `bench_dsa --pieces OUT` times the
  retained pieces.
- CPU-side perf-sim (neuronx-cc `--enable-perf-sim`, one call): attention 4.89 ms at T 4096 / C 8192 (start 4096),
  1.82 ms at C 4096 (start 0), TensorE-bound (bias 1 + QK 4 + PV 4 matmul columns per key per 128 rows, + the
  transposes; 4.43 ms with vec_bias = 1, the default); selection 1.85 ms at C 8192 (VectorE-bound: ~2.3 us per
  2048-pool count pass per block; 4 blocks share each pass's bookkeeping; one [128, C] compare builds the tokens).
- Where the retained prefill time goes (job j49, `bench_dsa --pieces`, one region per piece, device ms, T 4096, tp 8,
  one LNC2 core): C 8192 (start 4096): whole 21.86 = project + cache writes 1.83, pool keys + pk 0.08, scores 3.93,
  select_pools 3.80 (k-th radix 2.62 + top-k mask 1.63 as separate regions), token_mask 2.96, attention 8.68
  (token_mask + attention 11.38 in one region), o_proj 0.92. C 4096 (start 0): whole 11.70 = 1.84 / 0.05 / 1.91 /
  1.73 (1.30 + 0.57) / 1.49 / 4.24 (5.65) / 0.92. The NKI selection replaces select_pools + token_mask (6.76 ms at C
  8192), the NKI attention the dense attention (8.68 ms); scores (3.93 ms) stay torch so that the selection stays
  the retained one bit for bit.
- **Device (job j75, `bench_dsa --prefill-cmp`, one core, T 4096, tp 8, device ms).** C 8192 (start 4096): whole op
  retained 21.87, NKI attention + torch selection 18.46 (0.844x), NKI attention + NKI selection 23.91 (1.09x: slower in
  one graph although the selection kernel alone is 1.98 vs 7.09 ms for select_pools + token_bias); attention alone
  7.47 (vec_bias) / 7.38 (PE bias) vs dense 11.38 (token mask included), far above the perf-sim's 4.43. C 4096
  (start 0): 11.70 / 10.12 (0.865x) / 10.13; attention 3.50 vs 5.65; selection 1.10 vs 3.22. Numerics: y 3.3-3.8e-3
  from the fp32 reference (retained 3.3e-3); the NKI selection is exact on its own scores, but the scores (and the
  latent cache rounding) differ between the compiled graphs, so the selected sets differ from the dense region's on
  some rows. Row chunking of `scores` is bitwise neutral; 1 GiB chunks: 3.82 vs 3.93 ms at C 8192.
  Default since: PREFILL_SELECT = "torch". The plan-6 bar (<= 0.70x per layer) is not met.
- **Iteration 2 (job j83, `bench_dsa --v2`, one core, T 4096, device ms).** j75's 7.47 ms "attention" included the
  torch `token_bias` [T, C] (~3 ms): with the bias built in-kernel from the pool mask (`dsa_prefill_attn_pooled`,
  PREFILL_POOLED = 1, default) the attention region is 4.43 ms at C 8192 (kernel alone 4.04, perf-sim 4.56) and 1.80
  at C 4096 (kernel 1.49), against the dense 11.38 / 5.65. Whole layer (torch selection + pooled kernel, the default):
  15.23 vs 21.86 at C 8192 (0.697x), 8.70 vs 11.71 at C 4096 (0.743x); deterministic; y 3.2e-3 / 3.4e-3 from fp32
  (dense 3.3e-3); the kernel's o_lat 2.19e-3 / 0.62e-3 from the fp32 attention (a bf16 rounding of the exact result
  alone: 1.65e-3 / 0.46e-3); the attention region's output 2.75e-3 (dense 2.77e-3). The NKI selection inside the whole
  region stays slow (24.13 ms with the pool mask, 23.91 with the bias): its NTFF shows ~1.7 GB HBM read and ~0.57 GB
  written per call and ~15 ms of DMA activity, i.e. with the kernel consuming the scores, neuronx-cc no longer fuses the
  scores' [T, 32, C/4] fp32 intermediate (which also changes the score bits); PREFILL_SELECT stays "torch".

## NKI prefill front (plan 14, engine default at prefill)

The torch front of the prefill region (`scores` + `select_pools`: 3.93 + 3.80 ms of the 14.5 ms layer at C 8192,
1.91 + 1.73 of ~8.0 at C 4096, j49 / plan 10) is replaced by one kernel, `dsa_prefill_nki.dsa_prefill_front`
(`dsa.prefill_front`; `PREFILL_FRONT = "nki"`, under attn "nki_prefill", select "radix", front "auto"). It takes the
operands `scores` feeds its matmul (`score_operands`: qf [T * 32, 128] fp32, wf [T, 32]), the pooled keys pkc [C/4,
128] fp32 and `prefill_select_aux(pos)`, and returns the pool mask [T, C/4] bf16 that `dsa_prefill_attn_pooled`
already takes: the [T, 32, C/4] score intermediate exists neither in the graph nor in HBM (plan 6's NKI selection
lost because neuronx-cc stopped fusing it, j83).

- Per 128-row block (rows on partitions; blocks dealt to the two LNC2 programs by their width): pools >= the block's
  visible bound (`front_caps`: (start_max + q1 + 1) // 4 rounded up to 128) are neither scored nor selected (mask 0);
  blocks whose rows all see <= 512 pools (half the chunk at C 4096 / start 0) write the visible pools without scores.
- Scores: per head and 512-pool tile an fp32 matmul (q_h^T x pk^T, exact fp32 transposes) into PSUM, ScalarE
  `relu(x * 128^-0.5)`, then (FRONT_ACC "pe", default) an fp32 matmul with diag(wf[:, h]) accumulating the 32 heads in
  one PSUM bank per tile; FRONT_ACC "vec" keeps torch's VectorE `r * w + s` (perf-sim 2.79 vs 1.67 ms at C 8192).
- Selection: `_select_final`, the radix + tie code of `dsa_prefill_select` factored into a helper both kernels call
  (the plan-6 kernel is unchanged instruction for instruction), over the group's widest cap.
- Overlap: TensorE + ScalarE score while VectorE selects the previous group (software-pipelined program order,
  rotating scoring buffers, double-buffered score tiles; the mask stores on the Sync queue after the next loads).
- Numerics: the selection is the exact top-512 of the kernel's own fp32 scores (`select_pools` of them, bitwise;
  ties to the lower pool); the scores differ from torch's by fp32 rounding only (head-sum order / PE products:
  ~8e-8 rel under the CPU simulator, where the selections also matched torch's on every row). `debug=1` also returns
  the scores (every block scored; pools above a block's cap read 0, all invisible), which `dsa_forward(debug=True)`
  and the self-test `dsa_prefill` (codes 69-71) check: exact on its own scores, scores and y vs the CPU fp32 reference.
- CPU-side perf-sim (T 4096): 1.67 ms at C 8192 / start 4096 (TensorE 1.39 / ScalarE 1.32 / VectorE ~1.45 ms busy),
  against 7.73 ms for the torch front on device (j49).
- **Device (job j37 on 758f2724, `bench_dsa --front-cmp`, one core, layer 3 rank 0, tp 8, T 4096, BF16-at-load
  weights, the service's cache geometry, device ms, median of 20).** Whole region: C 8192 (start 4096) 9.57 vs
  14.53 retained (0.659x), C 4096 (start 0) 4.66 vs 7.94 (0.587x). Front alone (on the region's own operands): 3.45
  vs 7.97 (scores + select_pools) at C 8192, 1.20 vs 3.90 at C 4096: ~2.1x / 1.9x the perf-sim. Wall (plain,
  pipelined): 9.72 vs 14.72 and 4.86 vs 8.13. The selection is exact on the kernel's own scores on every row; the
  scores are 1.6e-7 rel from the retained region's (1 of 4096 rows selects a different set at C 8192, 0 at C 4096);
  y 2.86e-3 / 3.21e-3 from the CPU fp32 reference (retained: the same to 1e-9); 3 calls bitwise; the caches bitwise
  the retained region's; the self-test `dsa_prefill` passes on device (2.86e-3, 2.70e-3 at C 9216 padded);
  isolation: one request's rows / scores / selection / caches bitwise equal across pad tails, co-scheduled slots and
  slot placement. NTFF (front alone + region, one session): TensorE active 85% of the 13.5 ms, ScalarE 53%, VectorE
  57%, DMA 30%, HBM 1.02 GB read / 0.41 GB written for both calls (no [T, 32, C/4] intermediate), PE throttle
  activity flagged 66% of the time: on device the fp32 TensorE matmuls (scores + diag(wf) head sum) bind.
- HBM: no resident buffer; the region's transients shrink (qf [T * 32, 128] fp32 64 MB in, the [T, C/4] fp32 scores
  and the 256 MB score chunks out).
- Tests: `tests/test_dsa_prefill_nki.py` (h): edge rows (ties straddling the 512-th, +-0, 511 / 512 / 513 visible,
  every pos % 4, padded rows past C, loose start bounds), real layer-3 shards against front="torch". Bench:
  `bench_dsa --front-cmp OUT` (correctness, device ms of the whole region and the front alone, new vs retained, the
  self-test cases, isolation), `--front-prof` (NTFF), `--front-plain`.

## Prefill front split over the TP ranks (plan 17, engine default at prefill)

Per DSA prefill layer (one replica, max over ranks, j40): -3.39 ms at C 8192 (12.31 -> 8.92) and -1.01 ms at C 4096
(6.55 -> 5.54) against plan 14's region, the pool mask bitwise plan 14's. `PREFILL_FRONT_SPLIT = False` restores
plan 14's region.

Every rank of a TP8 group runs the DSA prefill op on all T gathered rows (its 8 MLA heads); the indexer is
replicated, so plan 14's front computed the same [T, C/4] pool mask 8 times per group. With `PREFILL_FRONT_SPLIT`
the engine's prefill DSA region (`engine._attn_dsa` with `own_rows`, built per T by `Engine._own_rows`) runs the
front on the rank's own rows and all-gathers the mask (`dsa.prefill_front_split`):

- Rows: interleaved 128-row blocks, local block k of TP rank r = chunk block k * tp + r (`split_rows`), so the causal
  work is balanced. The kernel takes `slot_stride = tp` and bounds each local block by the worst rank's block k * tp
  + tp - 1 (`front_caps(..., slot_stride)`): rank-invariant, one NEFF for every rank. The extra pools are invisible
  to the rank's rows, and a slot is "small" only when every rank's block is, so the mask is bitwise the unsplit
  kernel's rows (the selection code returns the visible pools for rows that see <= 512 either way).
- Operands (`PREFILL_SPLIT_ARM`): "AB" (default) gathers the own rows of q_resid / wts / pos and projects idx_wq for
  them only (`project(idx_rows=...)`); "A" gathers the own rows of the full projection's q_idx. On device "AB" is the
  bitwise arm: plan 14's graph keeps the idx_wq GEMM output in fp32 into the front's `.float()` operand, and so does
  "AB"'s, while "A"'s row gather materialises q_idx in bf16 (scores 1.7e-3 rel, different masks).
- Gather: the kernel writes the mask as uint8 (`PREFILL_SPLIT_U8`), viewed as bf16 pairs for `_ag(.., "tp")` (a
  copy: 8 MiB gathered at C 8192, 4 MiB at C 4096), then un-permuted ((rank, block, row) -> chunk order) and cast to
  the bf16 mask the unchanged `dsa_prefill_attn_pooled` takes. Debug also gathers the scores.
- The self-test `dsa_prefill` runs the split path on device when the flag is on (the case inputs are the same on
  every rank of a group). Decode, `front="torch"` and callers without `own_rows` are unchanged.
- Tests: `tests/test_dsa_prefill_nki.py` (i): caps / rows; 8 emulated ranks (CPU simulator, the all-gather answered by
  the concatenation of every rank's payload) gather to `prefill_front`'s mask bit for bit at C 4096 / 8192 / 9216
  (debug and production, uint8 and bf16 payloads); `dsa_forward` with own_rows on real layer-3 weights: arm A y /
  mask / scores bitwise the unsplit forward, arm AB exact on its own scores (scores 4e-5 rel on CPU: q_idx rounding).
  Device probe: `scripts/i15p17_split_probe.py` (job body `scripts/i15p17_job.sh`).
- **Device (j40 on 1ffafea3, `scripts/i15p17_job.sh`: one replica on cores 0-31, 4 TP groups, layer 3, BF16
  weights, 17 x 9216 caches, T 4096, device ms median of 20 per rank, max over the 32 ranks).** Region `r_attn_dsa`:
  C 8192 / start 4096: plan 14 12.31, A 9.22 (-3.09), AB 8.92 (-3.39); C 4096 / start 0: 6.55, 5.93 (-0.62), 5.54
  (-1.01). Front kernel alone: 3.37 -> 0.62 ms (own rows) at C 8192, 1.03 -> 0.22 at C 4096. Mask AG + un-permute
  alone (8 / 4 MiB gathered): median 0.35 / 0.24 ms, max 0.67 / 0.50 (a standalone collective launch includes rank
  skew; per-group min 0.18 / 0.12). Wall (plain, pipelined, max over ranks): 12.29 -> 9.17 (A) / 8.92 (AB), 6.90 ->
  5.98 / 5.71. AB: mask and scores bitwise plan 14's on every row of every rank, caches and mHC coefficients bitwise,
  y 2.8e-5 / 4.1e-5 rel (other fusions in the changed graph). A: deterministic 3x, isolation across groups bitwise,
  masks not bitwise (above).
- **Engine (j42 on c8917864, `scripts/i15p17_go_job.sh`: one replica, layers 3 + 4 only, plan 27 regions, own_rows
  from `Engine.prefill_launch`, random prompts per DP group, chunk 0 at C 4096 + chunk 1 at C 8192):** split 2x
  bitwise on every rank, isolation (group 0 alone vs every group) bitwise, greedy ids equal to the flag-off run on all
  4 groups x 2 chunks; final streams vs flag off: rank 0 chunk 0 bitwise, max rel 1.1e-2 / 1.8e-2 over ranks (the
  region's 3e-5 y difference passed through two MoE layers' top-8 routing). The self-test `dsa_prefill` did not run
  on j42: the case passed own_rows positionally onto the region's C (fixed: by keyword; CPU test
  `test_selftest_dsa_region_split_call`).

## BF16 indexer operands in the decode front (plan 6 of glm-8k1k-i15-gpu)

`dsa.PK_BF16` (default True): the pooled-key cache `pk` is bf16 (each pooled key, the fp32 softmax-weighted mean of 4
bf16 ik rows, rounded once by `pk_write`; -110 MB per rank at 17 slots x 11 layers x 2304 pools) and the decode front
runs `dsa_front_nki.dsa_front_tkg_b16`: q_idx rounded once to bf16 (`score_operands(..., bf16=True)`), bf16 TensorE
transposes of q and of the pooled keys (1 pass, 8 per PSUM bank), bf16 x bf16 score matmuls into fp32 PSUM; the
epilogue (x 128^-0.5, relu, x wts, head sum), the exact top-512 radix select and the compaction are unchanged (fp32
scores). Every path follows the cache's dtype: `_front` picks the bf16 entry for a bf16 pk, `scores` on a bf16 pk uses
the same bf16 operands with fp32 products and sums (the torch front, the self-test's reference). Prefill recomputes its
pooled keys in fp32 from ik / ig and is unchanged (it only stores them rounded). `dsa_front_tkg` (fp32) stays as the
control; `dsa_front_tkg_t` (fp32, transposes skipped: a bench-only timing diagnostic, not a correct front).
Bench: `glmflash/neuron/bench/bench_dsa_front_b16.py` (arms A fp32 / B bf16 / T, selection overlap, NTFF engine split).

## Flipped P x lat in the decode attention kernel (plan 9 of glm-8k1k-i15-gpu)

`dsa_decode_nki.dsa_decode_tkg` (the production entry) now runs arm K1: the P x lat step with the gathered lat chunk
[128 pools, 128 d] as the stationary and P [128 pools, Hl] as the moving operand, per (row, chunk) the same 17 blocks
accumulated in the same order into o^T [128 d, (c, row, h)] (one fp32 PSUM bank per softmax group); the denominators on
every partition by a [128, 128] ones stationary over the same exact 3-way split; o^T x (1 / sum) in fp32, one bf16
rounding; 4 exact TensorE transposes back to o_lat and one output DMA per group. Interface, HBM and DMA forms
unchanged. Entries (thin wrappers of `_decode`, each naming its arm and impl revision in its own text, the NKI cache
key): `dsa_decode_tkg_k0` (the round-8 loop, the control), `_k1`, `_k2` (K1 + softmax groups of 4 rows over the same
8 gather buffers), `_k3` (K1 + W_uv in the kernel -> o [B, Hl, 256]; bench only).

- CPU: NKI simulator K1 / K2 bitwise K0 on o_lat at B 2 / 8 / 16 / 32 (rows at every (pos + 1) % 4, < 512 selected
  pools, slot reuse; `test_dsa_decode_nki.py` (h)); K3 vs bf16(einsum(K0, W_uv)) 2-5 of 16-32k elements 1 ulp off,
  rel 1.7e-3 vs fp32. BIRSim (`scripts/gpu_p9_perfsim.py`): K1 = K0 bitwise at B 8, 7 of 65536 elements 1 bf16 ulp
  off at B 16; perf-sim spans unchanged (83 / 155 us: it overprices the short matmuls).
- Device (job j27, one LNC2 core, `bench/bench_dsa_decode_pv.py`, layer-3 rank-0 weights, gather lists from the
  production bf16 front, 3 interleaved rounds, device us medians): K1 / K2 bitwise K0 on device at every case, 3x
  repeat bitwise.

| B | C | K0 | K1 | K2 | K3 (incl. W_uv) |
|---|---|---|---|---|---|
| 16 | 8704 | 125.2 | 108.3 (-16.9) | 111.6 | 121.9 |
| 16 | 9216 | 124.8 | 107.4 (-17.5) | 111.5 | 120.7 |
| 8 | 8704 | 74.6 | 69.9 (-4.7) | 69.9 | 80.0 |
| 8 | 9216 | 74.5 | 69.7 (-4.8) | 69.7 | 79.0 |

- NTFF (B 16 / C 9216, physical core 0 = 8 rows): K0's P x lat is 128 512-column matmuls over 32 us (184.6-216.7,
  ~250 ns each), not the ~50 us the plan priced; K1's is 512 + 32 short matmuls (LDWEIGHTS ~104 ns + MATMUL ~168 ns
  each, pipelined) over 15.4 us (206.4-221.8): -17 us, the whole kernel saving. K1's timeline: ~29 us before the
  first logits matmul (gathers: the SWDGE descriptor generation on GpSimd, 39 us per core, gates the logits), logits
  (512 lat transposes + 512 QK matmuls) 64 us, softmax ~10 us, P x lat 15 us, transposes back + DMA ~6 us.
  K2's softmax groups of 4 cost 3-4 us at B 16 (two softmax chains, smaller batched ops) and gain nothing at B 8.
  K3 costs +13 us over K1 (the [128 d, 256] w_uv^T loads + 32 256-column matmuls) for an einsum XLA runs anyway.

## AgentX stage 0: the token arena and contexts to 262,144 tokens (design study 001)

`EngineConfig.arena_tokens` (the AGENTX_C22 / AGENTX_C1 profiles: 268,288 tokens) replaces the per-slot `[slots, Cmax]`
caches of every DSA layer (11 + the MTP layer) by one token arena per layer and rank; `dsa.arena_forward` is the op.

- **Layout.** `lat [NTOK, 512]` bf16, `pk [NTOK / 4, 128]` bf16 (PK_BF16), and per request slot an 8-entry ring of the
  indexer key / gate (`rik` / `rig [S, 8, 128]`, position p at p % 8). A pool's 4 tokens are pooled into `pk` as soon as
  they are known (prefill: the chunk's pools from its own rows; decode: each row's own pool from the ring after its write),
  so the per-token ik / ig are never kept: 1,088 B per token per layer (13.1 KB over 12 layers) instead of 1,600.
  Requests own `[base, base + span)`, base a multiple of `ARENA_PAGE` (2048 tokens), allocated by the scheduler
  (first fit, FIFO, freed at finish / cancel); tokens `[0, 2048)` / pools `[0, 512)` take every padded row's writes.
- **Decode** (T 1, n rows per request: the MTP k = 3 verify block): scores against the request's pooled keys
  `[0, C / 4)` read once per request by a page gather (`arena_pk_ctx`: P / 512 indices), fp32 scores on bf16 operands,
  `select_pools(tie="lift")`, `compact_pools` (chunked `find_nonzero_indices` above 4096 pools) and round 8's sparse
  attention kernel over arena rows (`decode_kernel_args_arena`: row = base / 4 + pool).
- **Prefill** (B 1, T 2048 at a chunk start multiple of 4): the torch front on this rank's interleaved rows (plan 17's
  split, mask all-gathered as uint8), then `dsa_prefill_long_nki.dsa_prefill_attn_arena`: per 128-row block one
  `fori_loop` over 2048-key superblocks with a runtime trip count (up to the block's last row, not the bucket), the
  latent read straight from the arena by a scalar-offset HWDGE read at an SBUF counter (no gather, no latT copy), keys
  transposed in SBUF, the bias built per superblock from the pool mask and the open-pool test against nvis - 512 i.
- **Exact selection at long P.** `_topk_exact`'s length-P cumsum is superlinear on device (j12: 21.7 ms at P 33,792 and
  144 ms at P 65,536 for 16 rows); `_topk_exact_lift` finds the index of the (k - #above)-th tie by binary lifting with
  masked counts (0.75 / 0.38 ms), the same set (CPU: designed ties around the 512-th, +-0, every visible-count regime).

| device ms per layer per rank (j11 / j12, one LNC2 core, layer-3 rank-0 weights) | 32k | 135k | 256k |
|---|---|---|---|
| decode layer, B 16 = 4 requests x 4 rows (j11: per-pool gather + cumsum) | 1.98 | 19.28 | 315.78 |
| decode layer, B 16 (j12: page gather + lift) | | 4.28 | 5.68 |
| prefill attention kernel, T 2048 at the bucket's deepest chunk (512 pools per row) | | 51.45 | 100.23 |
| front pieces at 135k / 256k (j12, 16 rows): page gather 0.22 / 0.22, kth radix 1.47 / 2.73, scores 0.57 / 0.95, compaction 0.57 / 0.97, lift 0.75 / 0.38, cumsum 21.7 / 144.3 | | | |

Prefill attention: 0.19 ns per row-key (2048 rows x 262,144 keys in 100 ms); at C 8192 / start 6144 the loop kernel is
3.28 ms against 2.35 ms for the unrolled `dsa_prefill_attn_pooled` (no prefetch across `fori_loop` iterations, the
in-loop latent transposes) with outputs 5.6e-6 rel apart (bitwise under the CPU simulator).

Tests: `glmflash/neuron/tests/test_dsa_arena.py` (kernel vs fp32 under the simulator and BIRSim, DMA forms, `arena_forward`
on real weights through two prefill chunks and decode / verify steps against `arena_reference`, the cache contents, the
lift rule and the page gather). Self-test `dsa_arena` (codes 81-83, device only, arena engines): a prefill chunk deep in a
32k context and a verify-shaped decode step at the 64k bucket, each exact on its own scores, scores / y / latent writes
against the CPU fp32 reference. Bench: `glmflash/neuron/bench/bench_dsa_long.py` (job body `scripts/agentx_s0_bench_job.sh`).

### Service bring-up (jobs j13-j16 on glm-8k1k-c32-mtp-r1 probe plan 5)

- j13: the startup self-test sized its own synthetic KDA pools by the profile's 5 request slots (B 8 / 16 cases need
  17): fixed (`selftest.device_cases`: at least 17 slots for the test's own host pools).
- j14 (MTP k 3, 12 prefill / 6 verify buckets): every self-test passed on device, `dsa_arena` included (prefill at the
  32k bucket: selection exact on its own scores, y 3.5e-3 / scores 5.0e-3 / latent 3.3e-3 from the CPU fp32 reference;
  verify at 64k: y 3.9e-3); prefill warm-up compiled and ran buckets 2048 .. 229,376 (36-170 s each, first pass), then
  the 2048 x 262,144 prefill DSA NEFF failed to load (NRT allocation failure while staging the NEFF and its collectives).
- j15: neuronx-cc failed (NCC_IBIR243, DMA access pattern out of bounds) on a uint8 bitcast of the TP-gathered bf16 mask
  fed straight to the prefill kernel; cancelled.
- j16 (6 prefill / 3 verify buckets, mask gathered as bf16 values, the 262,144 bucket warmed first): with MTP k 3 the
  262,144 prefill NEFF still failed to load first thing; the probe's relaunch with GLM_MTP=0 (no MTP arena, rings or
  NEFFs: ~0.5 GB per rank less) loaded and ran it (256 s first pass, compile included) before the CLI's 30-minute job
  limit ended the job (the submit lacked --timeout).
- Since then (CPU only, ready for measurement): the TP-gathered mask is bit-packed (`pack_pools`: 8 pools per bf16
  value, 33.5 MB gathered at the 262,144 bucket instead of 268 MB) and unpacked per superblock in the kernel by integer
  shifts; no [T, P] mask exists anywhere. Simulator: bitwise the unpacked kernel in chunk and gathered order; BIRSim
  1.9e-3 from fp32; the production shape compiles (431 KB NEFF).

## AgentX stage 1: prefix reuse in the arena (service/prefix_cache.py)

- A request's arena extent is contiguous (`base + position`), so a reused prefix sits at the start of the reusing
  request's own extent: a follow-up turn takes its session's idle extent over in place (growing it when the pages after
  it are free), or copies the prefix pages into a new extent (`engine.r_page_copy`: every DSA layer's latent + pooled
  keys and the MTP layer's, by row index, 4 pages per launch). The KDA state at the reuse point comes from a snapshot
  pool beside the request pools (`EngineConfig.kda_snaps` + 1 entries per KDA layer, `engine.r_kda_copy`), taken when
  the earlier prompt's prefill reached its safe point; the prefill then starts at the reuse point (KDA continues the
  restored state: `start > 0`). Ops run before the next plan's step (`Engine.run_ops`), in order.
- **Chunks off the 2048 grid need equal trip counts (j20 / j21).** A chunk whose start is not a multiple of
  ARENA_PAGE spans two superblocks, so per-block trip counts differed between its 128-row blocks; on device such a
  chunk (start 16,448 and 135,552) never finished (group 0 inside the attention region, the device idle). Every block
  now runs the chunk's last row's count (`TRIPS_UNIFORM`; bitwise the per-block output on the simulator: the extra
  superblocks are masked). j22: with it, 64-aligned snapshots run on device.
- **Snapshots on page multiples by default (settings.SNAP_ALIGN_DEFAULT 2048).** A reused turn is then chunked exactly
  as its cold run, and no chunk is split at the snapshot (a split tail costs a whole prefill step: ~1.2 s at 135k).
- Measured (j22, 2048-aligned, the cold reference pinned to the same replica and DP group): follow-up turns at 137-145k
  reuse 135,168-141,312 tokens with TTFT 2.9-4.1 s (2-3 prefill steps of 1.2-1.27 s plus the first verify) against
  55-59 s cold, texts equal to the cold runs (A1-A3, a 16k session, a turn diverging inside the previous user message);
  16k follow-ups 0.7-1.3 s against 5.4-6.0 s. At 64-aligned snapshots the same turns cost the same or ~0.6 s more and
  4 of 6 texts left the cold run after 12-25 tokens (moved chunk boundaries). Cold runs in different DP groups differ
  as well (j21), as the task's placement ruling says.

## CP select kernel past 393,216 tokens: chunked compaction (issue #15; its opt-in `GLM_CP_SELECT_CHUNKED` is gone, see "Matmul compaction")

`dsa_cp_select_nki.cp_local_select_tkg` served Pl <= 12288 local pools (the 393,216 bucket at cp 8): its compaction
ran one GpSimd `nonzero_with_count` over a `[128, Pl]` fp32 source and a `[128, Pl + 1]` int32 destination, 256 KiB per
partition at Pl 32768 (NCC_IBIR229, state buffer overflow), so the 1,048,576 bucket (Pl 32768 at cp 8, 16384 at cp 16)
fell back to the torch radix / lift chain + `compact_pools` at every DSA site. The kernel now serves Pl <= 32768
(`NT_MAX` 256); `GLM_CP_SELECT_CHUNKED=1` raises `dsa.CP_SELECT_MAX_POOLS` to it (default 12288 until the device gate).

- Layout: pool l = c Pc + p NTc + t, the nch = Pl / Pc pool-order chunks along the free axis (`compaction_chunks`: the
  fewest of 1 / 2 / 4 with Pc <= 12288; nch = 1 is the old [p, t] layout, so Pl <= 12288 keeps its instruction stream,
  perf-sim span unchanged). The tie rank adds the earlier chunks' tie counts (K = 1 ones matmuls accumulated in PSUM)
  to the per-chunk scan + strictly triangular partition prefix.
- Compaction: per chunk, NTc [128, 128] transposes of the mask tile and one `nonzero_with_count` ([128, Pc] in, ids
  offset by c Pc). A row picks <= 512 pools, so each chunk's first 512 entries are its whole list; the lists go back to
  back into `cat` [128, nch 512 + 1] (-1 pads and a -1 sentinel), a second `nonzero_with_count` lists the valid
  positions (padding = the sentinel's index) and `nc_n_gather` reads the ids: the row's picks ascending. Every DMA
  stays static.
- Dead end: chunking by partition slices (transposing `mw[c Pp:(c + 1) Pp]`) fails in neuronx-cc with NCC_IIGCA117
  (`nc_transpose`'s implicit identity on partitions [0, Pp)); an explicit identity block with `is_transpose` compiles
  but does 4x the transposes (TensorE-bound, perf-sim 313 us vs 263 us at B 8).
- Radix passes on the chunked path count with `tensor_scalar_reduce` (one fused compare + count per row and threshold,
  the threshold a per-partition operand; 1-bit passes once Bp NT >= 1024, `fused_kth_bits`). Device (B 8 / 16 x
  32768): 0.466 / 0.535 -> 0.388 / 0.453 ms. Dead end at Pl <= 12288: perf-sim promised -18%, the device measured
  B 4 / 8 / 16: 0.165 / 0.199 / 0.235 -> 0.161 / 0.189 / 0.243 ms, so that path keeps the tensor_tensor + reduce passes.

Device (`runtime.device_bench`, one LNC2 core of a trn2.3xlarge, compiled region with only the local select,
cp 8, sel bitwise equal to `cp_local_select_ref` in every run):

| B x Pl | torch (`cp_local_select` + `compact_pools`) | NKI chunked | saved / site |
|---|---|---|---|
| 8 x 32768 (C1 solo verify `8s`, 1M) | 1.743 ms | 0.388 ms | 1.36 ms |
| 16 x 32768 (`spec_16`, 1M) | 2.006 ms | 0.453 ms | 1.55 ms |

Projected at 14 DSA sites per decode step: ~19.0 ms (`8sx1048576`) / ~21.7 ms (`spec_16x1048576`) less select time
per step, the size of the gap issue #15 measured against the 393,216 bucket (57.19 vs 35.76 ms; ~97 vs ~64-70 ms); not
yet measured end to end (full node). Perf-sim (B 8 x 32768): 169 us, of
which the radix select ~72 us, compaction ~33 us, the merge gather 27.6 us (GpSimd walks all 16 partitions of each
core for 512 ids: a candidate for a cross-partition spread later). Remaining for the gate: the startup self-test
`dsa_cp_decode_select` at Pl = CP_SELECT_MAX_POOLS and `decode_ms_by_rows_ctx["8sx1048576"]` / `["16x1048576"]`.

### Matmul compaction (default in `cp_local_select_tkg`, up to `Pl = 32768`)

Replaces the chunked GpSimd `nonzero_with_count` path above as the single default implementation of
`cp_local_select_tkg` (removing both `GLM_CP_SELECT_CHUNKED` and `GLM_CP_SELECT_MM`; `dsa.CP_SELECT = "torch"` remains
the torch fallback) and sets `dsa.CP_SELECT_MAX_POOLS = 32768` (serving up to the 1M bucket at cp 8). Same contract and
bits as the reference (`cp_local_select_ref`), strictly faster at every `(B, Pl)` from 393k to 1M.

- Compaction without GpSimd (`_compact_mm`), the same at every Pl: output slot k of a row (k = 4 kp + kt, on partition
  kp) is owned by the partition p whose picks [Cx[p], Cx[p] + cnt[p]) contain k (Cx: the exclusive prefix of the
  per-partition pick counts, the strictly triangular matmul the tie rank already uses). A one-hot [p, k] matmul gathers
  that partition's inclusive pick counts along t (plus Cx, split into 8-bit halves, and p); the pick's column is
  #(t: cum[t] <= k - Cx). Every sum has one non-zero term (counts <= 256 in bf16): exact. Slots past the last pick are
  -1. The output is one static 3-D DMA. A GpSimd `nonzero_with_count` walks every pool of a row on one core at about
  10.5 us per 1000 pools (a row's compaction at Pl 32768: ~340 us), and chunking it (two cores per row, a binary-shift
  join of the chunk lists, or a second `nonzero_with_count` + `nc_n_gather`) only splits that cost; the matmul form
  replaces it by ~30 us of TensorE / VectorE work.
- All the program's rows are selected at once at every Pl (the SBUF row tiles fit at Bp 8, NT 256 once the compaction
  tiles are gone); no mask transposes, no `[128, NT, 128]` mask tile.
- Radix passes: 1 key bit once rows x NT >= 1024, else 2 (device, B 16 x 32768: 308 / 350 us; 3-4 bit passes 449 / 620 us).
  A fused compare + count (`tensor_scalar_reduce`, one instruction per row and threshold) measured no faster than
  `tensor_tensor` + `tensor_reduce` at Pl 12288 and 32768 here (B 4: 399 vs 404 us; B 4 x 12288: 222 vs 203 us).
- Dead ends (device): `nc_transpose` of a partition-offset slice fails in neuronx-cc with NCC_IIGCA117; a strided
  partition slice as a DMA source compiles in the simulator but not on device (`buildStaticOperandFromPattern failed`).

Device (`neuron-bench exec`, the NEFF compiled LNC2 for the local select alone, device time p50 per call, cp 8, sel
bitwise equal to `cp_local_select_ref`; the chunked compaction above measured with the same harness):

| B x Pl | chunked GpSimd compaction | matmul compaction |
|---|---|---|
| 2 x 32768 | 477 us | 90 us |
| 4 x 32768 | 508 us | 127 us |
| 8 x 32768 (C1 solo verify `8s`, 1M) | 558 us | 192 us |
| 16 x 32768 (`spec_16`, 1M) | 651 us | 308 us |
| 4 x 12288 (393k) | 215 us | 87 us |
| 16 x 12288 | 284 us | 188 us |
| 4 x 20480 | 349 us | 103 us |

(`runtime.device_bench`'s absolute numbers above, 0.388 / 0.453 ms for B 8 / 16 x 32768, come from another harness; the
two columns here are the same harness.) Not measured: end to end (`8sx1048576`, `spec_16x1048576`), the startup
self-test `dsa_cp_decode_select` at Pl = CP_SELECT_MAX_POOLS, `decode_ms_by_rows_ctx["8sx1048576"]` / `["16x1048576"]`
(the remaining items of the gate).

## Long-context prefill attention: head software pipeline (issue #16)

`dsa_prefill_long_nki.dsa_prefill_attn_arena` / `_lse` spend their time in the per-head loop of the superblock
iteration. Profile of one 128-row block (trn2.3xlarge, one LNC2 core, Hl 8, `neuron-explorer`): TensorE active 73% of
the time, VectorE 39%, ScalarE 25%, and the PE is power-throttled (`throttle_avg_util_limit` ~0.58). Ablating one piece
at a time (device time per superblock, 240 us): the work before the heads (arena DMA + keys^T transposes + token bias)
49 us, the per-head P^T transposes + copies 68 us, logits 26 us, PV 21 us, the rest the softmax chain. The ~24 us per
head is far above its engines' work: every engine runs its queue in program order, and the per-head chain (logits ->
tile maxima -> exp -> P^T -> PV) has TensorE wait for each head's softmax (P^T transposes need exp) before the next
head's logits can start.

- Software-pipelined head loop (default in `dsa_prefill_long_nki._prefill`):
  head h + 1's logits matmuls (TensorE) are issued before head h's softmax tail, their PSUM evacuation (bias add, tile
  maxima) after head h's exp, and the softmax / P^T / PV buffers alternate by head parity. Same arithmetic, same order
  per element: the output is bitwise the unpipelined loop's (NKI simulator and device, packed and unpacked mask, odd /
  uneven trip counts, `row_tp` 2, the lse variant). SBUF: one more set of the S / P / P^T buffers (~16 KiB per partition).
- Device (`neuron-bench exec`, NEFF compiled LNC2, T 2048 at the deepest chunk, every block runs all n_sb superblocks,
  packed mask, p50 per call, Hl 8 / Hl 4):

| C (n_sb) | unpipelined | head-pipelined | |
|---|---|---|---|
| 8192 (4), Hl 8 | 8.14 ms | 6.32 ms | -22% |
| 65,536 (32), Hl 8 | 63.1 ms | 48.4 ms | -23% |
| 131,072 (64), Hl 8 | 125.9 ms | 96.4 ms | -23% |
| 262,144 (128), Hl 8 | 251.6 ms | 192.6 ms | -23% |
| 135,168 (66), Hl 4 | 78.5 ms | 65.1 ms | -17% |

  TensorE is then active 81% of the time (loop steady state ~89%): the loop is PE-bound, so what is left of the gap to
  the matmul floor is the logits / PV / P^T / keys^T work itself.
- Dead ends (device, same harness, one block per program, per-superblock time from trips 4 vs 8): double-buffering the
  per-head buffers alone (`S`, `P`, `P^T`, maxima) without changing the program order: 238 us per superblock, no change
  (the order is the limit, not the buffers). Interleaving the head loop in program order but evacuating head h + 1's
  logits before head h's softmax: 225 us (the vector queue then waits on the matmuls). Software pipelining across the
  superblock iterations (loop unrolled by 2, ping-pong `l_sb` / `lT_sb` / mask / bias buffers, head h's slot after
  head h interleaving the next superblock's DMA, transposes and bias; an odd trip count's extra superblock dropped by a
  zero bias scale, the counters clamped for the prefetch past the end): 185 us per superblock, the same as the head
  pipeline alone (the loop is already PE-bound), for much more code; not kept. A fused compare is irrelevant here.
- The 4-key pool-union gather of the issue (plan item 1) is the next section (the served path since integration plan 7).


## Long-context prefill attention: pool-union gather (issue #16; served by default since integration plan 7)

**Integration plan 7 (glm-agentx-uc-c32): the union form and the fused long front are the served path, with no flag.**
The opt-in environment flags `GLM_DSA_PREFILL_UNION` and `GLM_DSA_PREFILL_FRONT_NKI` are gone: `dsa.PREFILL_UNION` and
`dsa.PREFILL_FRONT_LONG` are module constants, True, and False only as a test / bench reference selector (no profile or
environment variable sets them; `bench/t512_union.py`'s "off" arm sets them in its rank processes, `select_arm`). Every
AgentX profile (a token arena: AGENTX_C22, AGENTX_C1, AGENTX_UC_C32 / C16 / C1) serves the union form at buckets of at
least `PREFILL_UNION_MIN_C` (65,536) and the fused front at `PREFILL_FRONT_LONG_MIN_C` (32,768) and up; the 8k1k
profiles (no arena, buckets <= 9,216) run `dsa_forward`, which reaches neither.
- Kernel registration: the five kernels (`_ARENA_UNION`, `_PREFILL_FRONT_LONG`, `_ARENA_UNION_T` / `_LSE`,
  `_ARENA_UNION_LSE`) are built by `dsa.prefill_long_kernels()`, which the engine calls once per rank of an engine with
  an arena, before any region is traced. Not at import: a `wrap_nki` kernel's registry index is in the FX graph, so
  registering them at import would renumber every later kernel and invalidate the 8k1k profiles' cached NEFFs. Benches
  that trace arena regions without an Engine call it themselves.
- Startup self-tests on a CP-striped arena at TP = CP (every AgentX profile): `dsa_union_t` (exit codes 108-110) runs the
  TP-split row-packed route of the served T >= 1024 chunks at 2048 x 196,608 and 1024 x 262,144 (own rows from
  `Engine._own_rows`, the fused front with `rows_t`, the mask all-gather, `arena_union_prep_t`, the row-packed union
  attention at row_tp 8), each in its debug instantiation against the CPU fp32 reference and in the served one;
  `dsa_t512_union` (87-89, below) runs the T 512 whole-block layout. `PREFILL_BLOCK_DUP` stays for the bench's "old"
  arm.

The scan above reads every superblock up to the chunk's last row for every 128-row block, although each row keeps only
512 pools (2048 keys). On buckets of at least `dsa.PREFILL_UNION_MIN_C` tokens (a module constant: 131072 here, 65536
since issue #74 below; `PREFILL_UNION` False keeps the scan, the reference) `dsa.arena_prefill_attn` attends, per block,
to the UNION of its rows' selected pools:

- `dsa.arena_union_prep` (torch, static shapes, no host sync): per block the union U of the rows' selected pools plus the
  pool each row's open tail lies in, compacted ascending into 512-pool tiles (`cumsum` + `scatter`, no sort); `ids_t`
  (the union's arena pool rows), `mc` (each row's selected pools as `pack_pools` bits in the union's slot order, the same
  bytes as the scan's packed `sel`), `aux` (the open pool's slot replaces `nvis`: the kernel's open-tail logic is reused),
  `trips` (every block runs the largest block's tile count: the uniform-trips rule above). The tile buffer holds
  `C / ARENA_PAGE` tiles, so the union can never overflow.
- `dsa_prefill_long_nki.dsa_prefill_attn_union`: the same body as the scan (per-row mask from the packed bits, online
  softmax, head pipeline), but a tile's keys are gathered: one HWDGE read of the tile's 512 slot ids, then four SWDGE
  vector-offset gathers of 128 pool rows (4 KiB = 4 tokens x 512) into `[slot % 128, group, (token, r)]`. The softmax
  sees the same keys grouped differently: deterministic and within the scan's tolerance of the fp32 reference, not
  bitwise the scan's.

Device (trn2.3xlarge, one LNC2 core, T 2048, Hl 8, `neuron-bench`, kernel alone, constant-filled inputs): a union tile
takes 1.60 ms (8 tiles 13.0 ms, 16 tiles 25.6 ms, 32 tiles 51.0 ms: linear), a scan superblock 1.51 ms (32: 48.4 ms,
64: 96.4 ms, 128: 192.6 ms): the gather costs ~5%, so the union wins when a block's union fills under ~95% of the
superblocks the scan reads. Correctness on device: rel 2e-3 against the fp32 reference (also with `row_tp` 2),
deterministic.

Real selection (GLM-5.3-Flash weights, CPU reference through layers 0-3, 131,072 tokens of public-domain novels, the
model's own top-512-pools rule at its first sparse layer, layer 3; T 2048 chunks, tiles per chunk = the largest block's):

| context position | scan superblocks | union tiles | union / visible pools | kernel speedup |
|---|---|---|---|---|
| 0-16k | 4.5 | 3.8 | 0.76 | 1.13x |
| 16-32k | 12.5 | 7.2 | 0.51 | 1.63x |
| 32-64k | 24.5 | 8.4 | 0.29 | 2.76x |
| 64-96k | 40.5 | 9.6 | 0.19 | 4.0x |
| 96-128k | 56.5 | 11.3 | 0.16 | 4.7x |

Summed over a 131k prefill the layer's attention is 3.5x faster by this model (890 ms against 3141 ms per layer at the
device per-tile times above). Short contexts gain little, hence the 131072 default threshold (the data suggests ~32k
would already pay).

Not measured / limits: one sparse layer (3) and one text type (the deeper layers need the MoE layers); the torch prep's
on-device cost (no torch_xla here: a per-block `[128, P]` gather and a `cumsum`, instead of a `[T, P]` tensor); an end to
end run through `arena_forward`; the NEFF at the 262k bucket (built and run at 8 / 16 / 32 tiles). The CP-segmented path
(`dsa_prefill_attn_arena_lse`) is untouched.

Dead ends: per-block trip counts (union sizes differ per block) hang the device (j21), so trips stay uniform; the next
tile's gather is not prefetched behind the current tile's compute (exposed, the ~5%).
(Issue #126 revisits both: trip counts paired across the two LNC2 programs run on device, and the next tile's gather
is prefetched; see "Pool-union gather, part 3".)


## Long-context prefill indexer front as one NKI kernel (issue #75 part 1; served by default since integration plan 7)

With the pool-union attention (above) the arena prefill's torch indexer front (`arena_scores` + `select_pools(tie=
"lift")` + `pack_pools` on the rank's own rows, `arena_forward` / `_cp_prefill_segmented`) is the next DSA prefill
piece without a kernel. On buckets of at least `dsa.PREFILL_FRONT_LONG_MIN_C` = 32768 tokens (`PREFILL_FRONT_LONG`
False keeps the torch front, the reference) the front runs `dsa.prefill_front_long` ->
`dsa_prefill_front_long_nki.dsa_prefill_front_long`: the own rows' scores, the exact top-512 and the bit-packed mask
`[nr, P / 8]` in one kernel, the same bytes the mask all-gather and the attention kernel already take.

- Layout. The `[nr, P]` fp32 scores do not fit in SBUF at these contexts (64 MiB at nr 256 x 262k), so each LNC2
  program (its nr / 2 consecutive own rows) runs two phases through an HBM scratch (`private_hbm`, written once and read
  once; DMA is never the bound).
  - phase 1, scores: rows on partitions (128-row blocks; at nr / 2 < 128 the block's pools are split into 128 / R1
    segments side by side on the partitions, the score matmuls placed by `tile_position`), per 1024-pool superchunk
    8 bf16 TensorE transposes of the keys, per head two bf16 matmuls into fp32 PSUM, ScalarE `relu(x * 128^-0.5)`,
    VectorE `s = r * w_h + s` (torch's per-element order, heads summed 0 .. 31).
  - phase 2, selection: row r's pools [seg W, (seg + 1) W) on partition r s2 + seg (W <= 4096, one contiguous DMA per
    group of 128 / s2 rows); `vals = min(s + 0.0, +-inf)`; `_kth_radix(bits=1)` with a fused compare + count per
    partition (`tensor_scalar_reduce`) and the row's count from a block-diagonal ones matmul (exact fp32 count matmul);
    the ties at the k-th value by a free-axis scan plus a strictly triangular same-row matmul (the first
    512 - #above ties in pool order = `_topk_exact_lift`'s set); rows with <= 512 visible pools keep every visible pool;
    packing by a 2^(j % 8) multiply and an 8-wide sum.
  - `aux2` [nr s2, 2] (`front_long_aux`) carries each partition's negated visibility limit and the small-row flag;
    the pooled keys come padded to `Ppad` (`front_long_layout`; the pad pools are invisible) from `arena_pk_ctx`.
- Numerics. The mask is `pack_pools(select_pools(s, pos, tie="lift"))` of the kernel's own fp32 scores s bit for bit
  (simulator: 7 shapes incl. designed exact ties across the 512th, 0.0 / -0.0 ties, small / 512 / 513-visible rows,
  scattered positions, a non-power-of-two P, an arena base > 0, nr 64 / 128 / 256; device: below). s differs from torch
  `arena_scores` by fp32 rounding only (the q . k sum order inside TensorE): 7.8e-8 rel (CPU), 1.3e-7 rel / 2.2e-7 max
  (device, vs CPU torch); on the test inputs 0-1 rows per case select a different set than torch's own scores would
  (near ties), the same effect the plan-14 front had (1 of 4096 rows).
- Tests: `tests/test_dsa_front_long_nki.py` (layout at every bucket, the simulated kernel through
  `dsa.prefill_front_long` against the torch chain, `arena_forward` fused vs torch front with random weights, with and without
  the 2-rank row split: same masks / y where the masks agree, scores 1e-6).

Device (trn2.3xlarge, one LNC2 core, `neuron-bench`, NEFF compiled LNC2, real inputs (tgz), the bucket's deepest
chunk, p50 per call, us):

| nr \ C (P) | 32k (8192) | 64k (16384) | 128k (32768) | 256k (65536) | 512k (131072) | 1M (262144) |
|---|---|---|---|---|---|---|
| 256 | 823 | 1603 | 3168 | 6278 | 12523 | 25023 |
| 128 | 457 | | | 3165 | | 12556 |
| 64 | 272 | | | 1630 | | 6408 |

(Grid measured with `groups=2` and bf16-split count matmuls. The committed defaults, `GROUPS = 4` and `cnt_f32=1`, which
uses one fp32 count matmul, measure 818 / 266.5 / 3053 (was 3143, nr 256 P 32768) / 25085 us at nr 256 P 8192 /
nr 64 P 8192 / nr 256 P 32768 / nr 256 P 262144. That is -0.6..-2.9% at most shapes and +0.25% at 1M. The fp32 count
matmul alone is neutral: 3142.5 vs 3143.)

Device correctness (debug NEFFs, which also write the scores): at nr 256 P 8192 / 32768 / 262144, nr 128 P 32768 and
nr 64 P 65536, the mask equals `pack_pools(select_pools(s_device))` on every row. The device scores are 1.26e-7 rel_l2
and <= 3.1e-7 max rel from CPU torch `arena_scores`. 0 rows select a different set than torch's scores would on these
inputs. Production NEFFs (no score output) are bitwise equal to the debug runs (P 32768, 262144).

Linear in nr x P: ~0.38 ns per (row, pool) at nr >= 128 (0.39-0.42 at nr 64). Profile (nr 256, P 16384): phase 1 is
TensorE / ScalarE bound (bf16 score matmuls ~1 ns per moving column, ScalarE relu ~1 ns per element), phase 2 VectorE
bound (the 32 count passes at ~1.1 ns per element: 0.61 of the 1.6 ms); VectorE is active 99% of the call.

Baseline (not measured here: torch_xla does not import on this host). Cited: the torch prefill front at C 8192, T 4096
(j49, one LNC2 core) took 3.93 ms scores + 3.80 ms select_pools for 4096 x 2048 (row, pool) pairs = ~0.92 ns per pair;
at long P the cumsum tie step was replaced by binary lifting (j12: kth radix 2.73 ms + scores 0.95 + lift 0.38 for only
16 rows x 65536 pools, ~3.9 ns per pair at that row count). Extrapolating j49's 0.92 ns / pair linearly (an assumption)
the torch front costs ~3.9 / 7.7 / 15.4 / 61.7 ms per layer at nr 256 and C 64k / 128k / 256k / 1M against
1.6 / 3.2 / 6.3 / 25.0 ms here (~2.4x). (Measured on device since, through the production compile path with
`pack_rows_t`: 5.5 / 50 / 58 / 330 ms at nr 256 and C 64k / 128k / 256k / 1M; see "Fused long front + row-packed
union mask" below.)

Projection (`sim.replay`, AGENTX_UC_C32, `--cost-preset agentx`): the extrapolated saving is ~11% of the cost model's
prefill DSA time at every bucket from 32k to 262k, i.e. `prefill_dsa_scale=0.89`: agentx-long +1.7% tok/s/chip (TTFT
p50 -2.8%), agentx-mini +1.0%. Below the ~3% bar, and contingent on the unmeasured torch baseline; the issue's own
estimate (front = 25-35% of `dsa_ctx_extra`) would give more (0.83: +3.0% on agentx-long).

Not measured / limits: the torch front on device (needs a torch_xla host), an end-to-end prefill step, a startup
self-test; the CP-segmented 1M path calls the same function on the all-gathered keys (CPU only). Static trip counts:
every call scores all P pools (the torch front does too); a runtime cap at the chunk's last visible pool would halve the
average cost over a prompt. Part 2 of the issue (approximate selection) is not built: it changes the model's numerics
and needs the real-weight recall / margin validation this host cannot run.

Dead end (device, same harness): counting on a bf16 copy of the scores is no faster (`tensor_scalar_reduce`, 32 passes
over [128, 8192]: fp32 308 us, bf16 312 us; bf16 `tensor_scalar` + `tensor_reduce` 386 us), so a 16-bit truncated-key
first half of the radix does not pay. Also ruled out by profile, not built: moving the head sum to GpSimd (phase 1 is
TensorE bound) and overlapping phase 1 of one row block with phase 2 of another. The overlap is worth up to ~20-28% by
the engine split, but it needs cross-phase scheduling within one program.

Part 2 notes (not built). There are two candidate approximate fronts. One is a block-coarse prefilter: max-pool the
pooled keys per 8-16 pools, score the blocks, keep the top blocks, then run the exact top-512 inside them. The other is
a lower-precision radix: stop after 16 key bits and take the boundary bucket's ties in pool order. The radix version
removes up to half of phase 2's count passes, but the bf16 microbenchmark above shows the per-pass cost does not drop.
Both change the selected set and need real-weight recall / logit-margin validation before any flag.

**Padded rows (glm-agentx-uc-c64 plan 15).** The union is shared by a block's 128 rows, so a padded row's selection
reaches the valid rows of its block: not their keys or mask, but the slot order they are summed in. Writes are masked by
`n_valid`, so rows past the valid end hold an earlier request's content; a padded row at its own growing position picked
some of those pools, and the valid rows of that block moved with what was left there. Seen on the device (j35, real
weights): from the first DSA layer whose union changed the KDA state differed, by up to 0.407 relative (per-layer L2
norm) between two contents; with the fix it was bit-equal on 32 of 32 ranks at the three shapes run. `valid_end_pos` puts
every padded row at the last valid row's position on the union buckets; the engine passes that position as a tensor
(`Engine.last_pos` -> `end`), so a test can run the former positions through the same graph. Start-up test:
`service/selftest_pad.py`. The scan buckets keep the growing positions: there each row attends its own mask alone. Test:
`tests/test_dsa_pad_pos.py`; device check: `bench/pad_stale_served.py`. A cut chunk and a whole chunk can still differ
by such a rounding (padded and real rows select different pools); that difference repeats.

## Issue #148: GpSimd topk prefilter for the fused front's radix (bitwise)

`dsa_prefill_front_long(topk=1)`, served by `dsa.prefill_front_long` when `dsa.front_long_topk(P, nr)`:
`PREFILL_FRONT_TOPK` (True) and P >= `PREFILL_FRONT_TOPK_MIN_P` (32768, i.e. C >= 128k) and the topk layout exists
(`front_long_topk_ok`: P <= 516096, so not the 2M bucket). The mask is the same bit for bit; only phase 2 changes.

- What runs. Phase 2's layout takes s2 >= 16 segments per row (W <= 4032 pools per partition), so every 16-partition
  group holds one row (s2 16) or 16 of its segments (s2 32 ..). Per group of rows GpSimd copies the high bf16 half of
  each fp32 val into a packed tile (a 16-bit move: the val truncated toward zero, exact, denormals included) and
  `nisa.topk` (k 512) leaves each 16-partition group's 512 largest truncated values on 16 partitions x 32 slots. The
  radix passes for key bits 30 .. 16 then count those candidates ([128, 32] per group) instead of the W pools; the sign
  pass and bits 15 .. 0 still scan everything: 17 full-width VectorE count passes instead of 32.
- Why it is exact (no certification, no fallback). Truncation is monotone. Every threshold of the passes at bits 30
  .. 16 has its low 16 bits all 0 (positive) or all 1 (negative), so it is the smallest value of its truncation block
  and `x >= thr <=> trunc(x) >= thr` for every val x. The 512 largest truncated values of a group count
  `min(#{x >= thr}, 512)` of it; summed over a row's s2 / 16 groups (the existing same-row count matmul) the candidate
  count reaches 512 exactly when the full count does. So the radix state after bit 16 is the full passes' state. The
  sign pass stays full width: its threshold is +0.0, which a tiny negative's truncation (-0.0) would compare equal to.
  This differs from the issue's sketch (768 candidates, a certification test, an fp32 gather and a 16-pass refinement
  on the candidates): the candidates here only replace the high-bit passes, so every row is exact without a fallback.
- `nisa.topk` on device (one LNC2 core, 8 rows per instruction): n 8192 / 32768 / 65520: 3.75 / 10.6 / 22.8 us
  (~0.34 ns per pool per 8 rows), far below its documented 4 n + k cycles; it needs a packed bf16 source (a strided
  view of the fp32 tile fails ISA validation, `topk_16b_dtype_packed`), hence the copy (GpSimd, ~1.8 us per
  [128, 2048]).
- Device (trn2.3xlarge, one LNC2 core, random inputs incl. small / 512 / 513-visible rows; masks bitwise topk 0 vs 1 at
  every shape, and debug scores bitwise; us):

| nr x P | topk 0 | topk 1 | |
|---|---|---|---|
| 256 x 8192 | 817.3 | 968.0 | +18.4 % |
| 64 x 8192 | 267.3 | 271.8 | +1.7 % |
| 256 x 16384 | 1556.6 | 1585.1 | +1.8 % |
| 128 x 16384 | 816.6 | 812.3 | -0.5 % |
| 64 x 32768 | 833.8 | 757.0 | -9.2 % |
| 128 x 32768 | 1549.0 | 1444.4 | -6.8 % |
| 256 x 32768 | 3054.1 | 2828.8 | -7.4 % |
| 64 x 65536 | 1593.1 | 1459.5 | -8.4 % |
| 128 x 65536 | 3049.1 | 2835.7 | -7.0 % |
| 256 x 65536 | 6204.1 | 5606.9 | -9.6 % |
| 256 x 131072 | 12518.6 | 11182.3 | -10.7 % |
| 64 x 262144 | 6332.6 | 5706.2 | -9.9 % |
| 128 x 262144 | 12487.3 | 11182.9 | -10.4 % |
| 256 x 262144 | 25078.1 | 22267.8 | -11.2 % |

  The row-packed output (`rows_t`, the served form wherever `front_long_t_ok`): bitwise too, 3055.3 -> 2838.1 us
  (-7.1 %) at nr 256 x P 32768, 13954.8 -> 12626.6 us (-9.5 %) at nr 128 x P 262144.
  Below P 32768 the layout's >= 16 partitions per row leave only W = P / 16 pools per partition, so the per-pass
  instruction overhead (16 groups of 512 pools instead of 2 of 4096 at P 8192) outweighs the saved passes: the
  threshold.
- Profile (nr 256, P 32768): VectorE active 99.3 % (topk 0) / 95.9 % (topk 1) of the call, GpSimd 2 % / 10 %, TensorE
  and ScalarE ~50 %. VectorE binds both phases (phase 1's 32 head-sum ops per superchunk), so the issue's item 3
  (overlapping phase 1 of one row block with phase 2 of another) has no idle VectorE time to fill. Measured
  alternatives (bitwise, not kept): every k-th superchunk's head sum on GpSimd (it has no `scalar_tensor_tensor`; two
  fp32 ops) +31 / +40 / +69 % at k 4 / 3 / 2; h = 0's multiply on ScalarE plus all key-transpose copies on ScalarE
  +-0.1 %. The issue's item 4 (the same prefilter in `dsa_prefill_nki`, C <= 16k) is not built: P <= 4096 there, below
  the threshold.
- Tests (`neuron/tests/test_dsa_front_long_nki.py` (b2)): the topk layout at every bucket and row count, the gate,
  and under the simulator topk on vs off bitwise (masks, scores, rows_t bytes) on the random / ties / mixed / zeros
  cases with the threshold lowered.
- Not measured: an end-to-end prefill step and the `sim.replay` projection (the fused front is ~11 % of the cost
  model's prefill DSA time, `prefill_dsa_scale` 0.89 above; -7 to -11 % of it is ~1 % of prefill DSA time).

## Pool-union gather, part 2: segmented CP prefill, row-packed mask, 65k threshold (issue #74)

The same selector (`PREFILL_UNION`; until integration plan 7 the opt-in `GLM_DSA_PREFILL_UNION=1`). With it False every
path is the scan's (device: the C 131,072 scan region's output bitwise origin/main's on the same inputs).

With issue #75's fused front (`PREFILL_FRONT_LONG`) as well, chunks that take the row-packed form (`union_t_on(C)`, no
row split) now get that form from the fused front itself (`rows_t`, next section) wherever `front_long_t_ok`; the
torch front remains only for row layouts the kernel does not take (fewer than 128 own rows per LNC2 program).

- **Segmented CP prefill (C > `CP_SEG_FROM_TOKENS`).** `_cp_prefill_segmented`'s attention is now `cp_segmented_attn`:
  per context segment (131,072 tokens) each block's union of selected pools *inside the segment* is compacted and
  `dsa_prefill_long_nki.dsa_prefill_attn_union_t_lse` (the union body with the LSE statistics; `_prefill` no longer
  forbids `union and lse`) attends to it. A block whose union is empty in a segment runs one all-padding tile: its rows
  come out keyless (max -1e30 / NaN) and get weight 0 in the log-sum-exp combine (the existing guard). A row whose open
  pool lies in another segment gets open slot -1 (no tail keys there). Trips stay uniform within a call (the largest
  block's count; j21); segments are separate calls.
- **Row-packed mask (default when union is enabled).** PR #67's prep (`arena_union_prep`) unpacks each block's `[128, P]` mask,
  gathers its columns into slot order and re-packs it: on device 17.1 ms per 2048-row chunk at C 65,536 (19.3 ms at
  131,072; f955b96's fixes are folded in), more than the kernel saves at 65k. In the row-packed form the front packs its bool
  mask ACROSS each block's 128 rows instead (`pack_rows_t`: per (block, pool) 16 bf16 values of 8 row bits, the same
  bytes as `pack_pools`, one TensorE matmul per block; the TP split all-gathers it as before; the small-chunk row split
  keeps the PR #67 form). The block union is then a max over 16 values, and the kernel (`dsa_prefill_attn_union_t`)
  gathers each tile slot's 16 values with the keys' own SWDGE vector-offset gather (`mid_t`: the slots' mask rows, pad
  slots on an appended zero row), unpacks them to `[slot, row]` bits and transposes them on TensorE (bit-exact) into
  the `[row, slot]` mask the scan body uses. Simulator: bitwise PR #67's union kernel (same keys, same mask, same order).
- **Prep (`arena_union_prep_t`)**, vectorized over the blocks: block union, open-pool flags (one 2048-index
  scatter_add), compaction, and the open pool's slot from a 33-pool window (every union / open pool of a block lies
  below its largest nvis, which is at most its smallest + 32). Compaction uses nkilib
  `find_nonzero_indices` (GpSimd; the decode compaction's call form) when available, falling back to two-level cumsum + one int64 scatter
  per block (without the lite runtime). Device, prep alone, C 65,536, T 2048: union + two-level cumsum
  0.11 ms; + the 16 scatters 8.76 ms (also 8.76 ms at 131,072: the scatters are nearly all of it, independent of P);
  with `find_nonzero_indices` 1.86 ms. The front's packing of its own 256 rows (TP 8): `pack_pools` 0.136 ms,
  `pack_rows_t` 0.097 ms.
- **Threshold**: `PREFILL_UNION_MIN_C` 131072 -> 65536. At 32,768 the deepest chunk gains 1.47x but a shallow chunk of
  that bucket would not (the fixed ~1.9 ms prep against a 6-13 ms scan), so 32k keeps the scan.

Device A/B (trn2.3xlarge, one LNC2 core, the production compile path `runtime.compile` + `runtime.device_bench`,
median of 10 calls; T 2048 at the bucket's deepest chunk, start C - 2048; Hl 8 = TP 8; row_tp 1). Region = what the
flag changes: flat (C <= 262,144) `arena_prefill_attn` (w_uk / w_uv einsums + prep + kernel); segmented
`cp_segmented_attn` (per segment prep + LSE kernel, then the combine; the per-segment latent all-gather is the same in
both arms and not in the region). Inputs: the packed mask as the front leaves it. Selections are synthetic, matched to
the real-weight statistics of the previous section (per block a hot set uniform over the visible pools; each row keeps
its last 64 pools, 8 private ones and the rest of its 512 from the hot set; union / visible sized to that table, x1.25
to match its largest-block tile counts; past 128k, where there is no real data, the union grows at the 32k-128k slope,
+0.0625 pool per visible pool). Parity: rows 0 and 127 of every block against an fp32 reference over the whole
context; every result bitwise repeatable (two calls).

| bucket C | path | tiles / block (per segment) | scan | union, PR #67 prep | union, row-packed | gain | rel vs fp32 scan / union |
|---|---|---|---|---|---|---|---|
| 32,768 | flat | 8 | 12.81 ms | | 8.71 ms | 1.47x | 2.92e-3 / 2.92e-3 |
| 65,536 | flat | 9 | 25.19 ms | 22.50 ms | 9.79 ms | 2.57x | 2.90e-3 / 2.91e-3 |
| 131,072 | flat | 12 | 50.20 ms | 29.29 ms | 12.73 ms | 3.94x | 2.92e-3 / 2.92e-3 |
| 262,144 | flat | 17 | 101.03 ms | | 17.85 ms | 5.66x | 2.89e-3 / 2.90e-3 |
| 393,216 | segmented, 3 | 8 / 8 / 8 | 153.19 ms | | 30.11 ms | 5.09x | 1.57e-3 / 1.58e-3 |
| 524,288 | segmented, 4 | 7 / 7 / 7 / 7 | 204.73 ms | | 36.51 ms | 5.61x | 1.52e-3 / 1.53e-3 |
| 1,048,576 | segmented, 8 | 6 x 8 | 409.61 ms | | 66.85 ms | 6.13x | 1.42e-3 / 1.44e-3 |
| 131,072, union x2.5 | flat | 24 | 50.20 ms | | 22.92 ms | 2.19x | - / 2.90e-3 |
| 524,288, union x2.5 | segmented, 4 | 13 x 4 | 204.29 ms | | 57.04 ms | 3.58x | 1.52e-3 / 1.52e-3 |

(x2.5: twice the calibrated union, the sensitivity bound for the extrapolated long-context union.) Prep alone
(row-packed, nonzero): 1.86 ms at 65,536, 2.22 ms at 131,072 (per segment in the segmented path).

Kernels alone at C 65,536 (prep outputs precomputed): scan 25.19 ms, row-packed union 7.81 ms (9 tiles: 0.87 ms per
tile against the scan's 0.79 ms per superblock).

16-chip projection (`sim.replay`, AGENTX_UC_C32, `agentx-sticky`, seed 42; `prefill_dsa`'s context term
`dsa_ctx_extra` scaled per bucket by the measured union / scan ratio above, nearest measured bucket at or below, 196,608
-> the 131,072 ratio; pos 1.0 = every chunk gets its bucket's deepest-chunk ratio, pos 0.5 = half that gain, for the
shallower chunks of a bucket). Baseline = the flag off (scan everywhere):

| candidate | tok/s/chip | TTFT p50 | interactivity |
|---|---|---|---|
| flag off (scan) | 2698.3 | 21.61 s | 10.06 tok/s/u |
| PR #67 as merged (131k-262k, its prep: ratio 0.583), pos 1.0 | 2984.7 (+10.6%) | 18.30 s | 11.42 |
| this change (>= 65k, flat and segmented), pos 0.5 | 3136.4 (+16.2%) | 18.49 s | 11.55 |
| this change, pos 1.0 | 3764.4 (+39.5%) | 14.88 s | 13.71 |

(Steps re-priced, pos 1.0: 770 at 65,536, 1716 at 131,072, 1881 at 196,608, 3399 at 262,144, 4875 at 393,216. The
model's DSA term also holds the indexer front, which the union does not shorten, so pos 1.0 is an upper bound.)

Not measured / limits: real selections past 131,072 tokens (the union growth there is extrapolated; the x2.5 row bounds
it); deeper layers; row_tp > 1 and the CP all-gathers on device (CPU emulation only: `test_dsa_cp`); an engine run end
to end. Not tried: compacting the union across segments into one call (the issue's bonus item); the segments' latent
all-gathers are unchanged by this work.

## Fused long front + row-packed union mask (issues #75 + #74: the served path since integration plan 7)

With the fused front and the union form both on (then the opt-in flags; the default since integration plan 7), the chunks that take the row-packed union form
(`union_t_on(C)`, C >= 65,536, no small-chunk row split) used to keep the torch front (`arena_scores` +
`select_pools(tie="lift")` + `pack_rows_t`), because the fused front emitted only the pool-packed `[nr, P / 8]` mask.
`dsa_prefill_front_long(..., rows_t=1)` now emits `pack_rows_t`'s layout `[nr / 128 * P, 16]` itself, and
`dsa.prefill_front_long(..., rows_t=True)` serves both places the union form is built: `arena_forward` (TP-split own
rows and the unsplit chunk) and `_cp_prefill_segmented` (the same two, on the all-gathered pooled keys). Either flag
off: unchanged (no new flag; the gate is `front_long_t_ok(nr, C)`: `front_long_ok`, whole 128-row blocks, at least 8
rows per LNC2 program, P % 128 == 0; otherwise the torch front as before).

- Kernel (phase 3, see the module docstring). Phase 2's per-group 0 / 1 mask goes unweighted to an HBM slot of its
  packing unit (a 128-row block, or the program's 64 rows of it when the block is shared by the two LNC2 programs: nr
  128 = TP 8 at T 1024); when a unit is complete, per 4096-pool chunk one DMA reads `[UN rows, 4096]`, 32 TensorE
  matmuls (stationary: pool columns c, c + 32, ... of the mask; moving: `Wr[r, m] = 2^(r % 8) if r // 8 == m`) pack
  across rows into one PSUM bank, ScalarE copies to bf16, and one DMA writes 1 KiB per partition (512 B runs of 8
  values for a shared block). Exact by construction: 0 / 1 x powers of two, sums < 256. The pool-packed weighting and
  8-wide sum of phase 2 are skipped, so the VectorE work drops slightly; phase 3 overlaps phase 2 of the next unit.
- Numerics: the row-packed output equals `pack_rows_t(select_pools(s, pos, tie="lift"))` of the kernel's own fp32
  scores bit for bit (simulator: 8 shapes incl. designed ties, 0.0 / -0.0 ties, small / 512 / 513-visible rows, padding
  rows past the context, Ppad > P, a phase-3 tail chunk, nr 128 / 256 / 512, P 131,072 with 4 rows per phase-2 group;
  device: below), i.e. the same selection as the pool-packed output of the same call. Against the torch front the
  selection differs only where #75's does (its scores' fp32 rounding: near ties).
- Tests (`tests/test_dsa_front_long_nki.py` (d)): the kernel cases above; `arena_forward` unsplit and TP-split (tp 2:
  128 rows per program; tp 4: a block shared by the two programs) and `_cp_prefill_segmented` (2 emulated CP ranks,
  unsplit and split), each with the union form on, fused front vs torch front: the fused path runs (`rows_t`), the
  masks agree except near ties, y is bitwise equal when they agree, and (unsplit) the mask is exactly `select_pools`
  of the kernel's own scores on every row, the padding rows past n_valid included.

Device, production compile path (trn2.3xlarge, one LNC2 core, `runtime.compile` + `runtime.device_bench`, median of 10
calls, ms). Front = one TP-8 rank's front: nr = T / 8 own rows (`split_rows(T, 8, 0)`) at the bucket's deepest chunk
(start C - T), random q / w / keys with exact key ties. Torch = `arena_scores` + `select_pools(tie="lift")` +
`pack_rows_t` (what was served with both flags on before this change); fused = `prefill_front_long(rows_t=True)` (incl. its
`arena_pk_ctx` / aux prep). Front + union = the same front plus the row-packed union attention of the whole chunk in
one region (flat `arena_prefill_attn` at C <= 262,144, segmented `cp_segmented_attn` above; Hl 8, row_tp 1), fed issue
#74's synthetic real-statistics selection (ufac 1.25); the mask all-gather is not in the region.

| C (T) | torch front | fused front (row-packed) | fused, pool-packed (#75) | torch front + union | fused front + union | gain |
|---|---|---|---|---|---|---|
| 65,536 (2048) | 5.48 | 1.57 | 1.58 | 15.20 | 11.31 | 1.34x |
| 131,072 (2048) | 50.22 | 3.09 | 3.10 | 69.51 | 15.76 | 4.41x |
| 196,608 (2048) | 80.67 | 4.69 | | 100.10 | 20.46 | 4.89x |
| 262,144 (2048) | 58.24 | 6.29 | 6.31 | 77.31 | 24.14 | 3.20x |
| 262,144 (1024, nr 128) | 23.61 | 3.48 | | 39.88 | 12.61 | 3.16x |
| 524,288 (2048) | 249.37 | 12.71 | 12.68 | 285.83 | 49.33 | 5.79x |
| 1,048,576 (2048) | 330.11 | 25.38 | 25.28 | 417.00 | 92.54 | 4.51x |

Every output deterministic (two calls bitwise). On device the fused row-packed mask selects exactly the torch front's
pools on every row at all five T 2048 buckets (0 rows differ) and equals the pool-packed output's selection. The torch
front is not linear in P on device (5.5 ms at 65k, 50 ms at 131k, 81 ms at 196k, 58 ms at 262k): its compiled
schedule changes with the shape; the fused front is linear (~0.38 ns per (row, pool)).

Kernel alone (`neuron-bench`, NEFF compiled LNC2, real inputs, p50 us, two interleaved repeats; nr 256 unless noted):

| P | 16,384 | 32,768 | 65,536 | 131,072 | 262,144 | 65,536 at nr 128 |
|---|---|---|---|---|---|---|
| pool-packed | 1557 | 3054.5 | 6205 | 12525 | 25085 | 3049 |
| row-packed | 1540.5 | 3057 | 6203 | 12555 | 25166.5 | 3427.5 |

Phase 3 costs nothing to +0.3% where every program owns whole blocks (it replaces phase 2's packing), +12% when the two
programs share a block (nr 128): each then writes 8 of a pool's 16 values, 16-byte DMA runs. Device correctness
(debug NEFFs, which also write the scores): at nr 256 P 16,384 / 65,536 / 262,144 and nr 128 P 65,536 the output equals
`pack_rows_t(select_pools(s_device, tie="lift"))` on every value, padding rows past the context included; the
production NEFFs are bitwise the debug runs; 0 rows select differently from CPU torch `arena_scores`' selection
(scores 1.26e-7 rel_l2 from it).

16-chip projection (`sim.replay`, AGENTX_UC_C32, `agentx-sticky`, seed 42; method of issue #74's PR body). Baseline =
what was served with both flags on before this change: #74's union scaling (pos 0.5, its ratios) with the torch front, 3136.4
tok/s/chip (#74's +16.2% candidate). Candidate: the steps the fused row-packed front takes (C >= 65,536 and T >= 1024:
at TP 8, T 512 is the small-chunk row split, which keeps PR #67's form and already had the fused front) get their
post-#74 `dsa_ctx_extra` scaled by r(C, T) = (fused front + union) / (torch front + union) from the table above
(nearest measured C at or below, same T; deepest chunk). In this trace those are 65,536 / 131,072 / 196,608 at T 2048
and 262,144 at T 1024 (~7,500 steps); the 393,216 bucket runs T 512 only and is unchanged.

| candidate | tok/s/chip | TTFT p50 | TPOT p50 | interactivity |
|---|---|---|---|---|
| today: union + torch front (#74, pos 0.5) | 3136.4 | 18.49 s | 86.6 ms | 11.55 tok/s/u |
| union + fused row-packed front (ratio) | 3619.8 (+15.4%) | 14.34 s | 74.3 ms | 13.46 |
| the same, half the gain applied (sensitivity) | 3347.7 (+6.7%) | 16.89 s | 80.0 ms | 12.49 |

The absolute form (subtract 11 layers x the measured torch - fused front time) gives +26.5% but is not usable: at
131,072 and 196,608 it drives the model's `prefill_dsa` negative (the model prices a 2048 x 131k step at 1160 ms in
total, j24, which cannot contain 11 x 50 ms of torch front on top of the attention). So the cost model and the isolated
torch-front region disagree; the ratio form keeps the model's scale and is the figure to use. Either way the torch
front measured here is far above the #75 section's j49 extrapolation (5.5 / 50 / 58 ms against 3.9 / 7.7 / 15.4 ms at
65k / 131k / 262k).

Not measured / limits: an engine prefill step (the front inside the full DSA region, where the compiler may schedule
the torch front differently from the isolated region: the cost-model disagreement above); real selections (the
fronts' timings do not depend on the selection; the union part uses #74's synthetic one); the TP all-gather of the mask
(the same bytes in both forms). The shared-block case (nr 128) pays +12% in the kernel for its 16-byte output runs; a
torch-side interleave of two [P, 8] halves would remove that.

## Row-position-independent decode attention for the latency layout (`dsa_decode_tkg_iso`)

The decode attention of the 64-rank latency layout (`decode_layout="l64"`) at R > 1 rows: the C1 MTP verify
and a multi-row decode. The engine passes `dsa_forward(..., decode_kernel=dsa.decode_iso_kernel())` (wired in a later PR); every
other caller keeps the production kernel. Ported from glm5-trn2 00974375 (`ops/dsa_decode_iso.py`, bca2d1d9).

**Why.** Row b's open-pool tail tokens sit on partitions 4 b'..4 b' + 3 of its program (b' = its program-local index).
K1 sums each partition's 17 blocks (16 selection blocks + the tail) before the partition sum, so the rounding of the
fp32 denominator depends on b'. On device (campaign C2 / C4 plan 1, job j13, C4, 4 rows), rows 1 and 3 differed
from the same rows decoded alone; rows 0 and 2 were equal.

**Design.** `_decode(iso=True)`, entry `dsa_decode_tkg_iso` (impl rev iso.1). After P = bf16(E), the tail block of E
is copied out and zeroed (an exact +0.0), so the per-partition sums cover the 16 selection blocks only, with pool p
on partition p for every b'. The tail weights get their own exact 3-way bf16 split. Their partition sums go into
the same PSUM denominators after the selection's. Every value a row's denominator adds is then independent of b'
and of its batch mates. Nothing else changes: o differs from K1's only in the rounding of the denominators.

The campaign built the variant by text replacement of its kernel. That kernel was still the round-8 loop (K0);
merlin's production entry is K1 (plan 9, above), and the replaced lines no longer exist. Here iso is an explicit
arm of `_decode`, like K2 / K3 / lse. There is no generated module, and the NKI cache-key salt covers it like every
arm. Checks of the default paths against the tree before this change:
- every entry (`dsa_decode_tkg`, K0-K3, lse) makes the same nisa / allocation calls, with bitwise outputs, at Hl 8
  B 2 / 8 / 16 / 32, Hl 2 B 2 / 4 / 6, and lse at Hl 64;
- the production NEFF (B 8, Hl 8) differs only in debug info and its output path.

`dsa_forward` and `mla_attention_decode_front` gained only the `decode_kernel` / `kernel` argument (default None).
`decode_iso_kernel()` builds the kernel on first use. Built at import, it would renumber the wrap_nki registry of
the kernels registered after it.

**Measured (campaign, Trn2).**
- j16: with iso, the startup check `l64_rows` finds all 4 C4 rows bitwise equal alone vs joint (C2's 2
  rows too).
- j16 TPOT is unchanged: C4 22.17-22.30 ms (j13 without iso: 22.14), C2 16.81-17.20 ms (16.79-17.25).
- The NKI simulator and BIRSim do not reproduce j13's o_lat difference: the bf16 output rounding absorbs a 1-ulp
  denominator. A one-layer, one-core sweep (j16) showed every op bitwise equal either way.

**CPU checks (this port, `tests/test_dsa_decode_iso.py`).**
- Simulator, Hl 2, B 2 / 4 / 6: bitwise the campaign's served kernel (K0 + iso).
- Each row is bitwise equal at every position and with other batch mates.
- The fp32 denominators (a test-only lse build) are bitwise equal at every position. The production kernel's move:
  2 of 16 (row, position) pairs at B 4, 10 of 36 at B 6.
- Error against the fp32 token-set reference equals the production kernel's (1.8-1.9e-3).
- BIRSim: rows 1 and 3 are bitwise equal alone at other indices.

**Dropped.** The source-replacement module and its K0 base, and the `l64.DSA_ISO` switch. It was served True: the
l64 engine uses this kernel at R > 1, and the production kernel at R 1, where the row is always at index 0.

## CP decode site fusion (issue #21 item 2, `Profile.dsa_cp_fuse`)

A profile setting: `Profile.dsa_cp_fuse` -> `EngineConfig.dsa_cp_fuse` -> `dsa.set_cp_fuse` (the Engine, beside
`ARENA_CP`). Level 2 on AGENTX_C1 and AGENTX_UC_C1, 3 on the P/D decode pool AGENTX_UC_C32_PD_D, 4 on
AGENTX_UC_C64_PD_D, 0 on every other profile. It applies to one-request `cp_decode` calls on the select kernels
(B == n, `_fuse_level`): the C1 solo verify step's 14 CP-8 DSA sites (11 verify layers + 3 MTP draft passes; B 4, n 4, Hl 8). It also applies to the profile's
multi-request verify blocks (`Profile.dsa_cp_fuse_rows`, glm-agentx-uc-c32 plan 9: PD_D's 16- and 24-row blocks of 4 /
6 requests x 4 rows), only where the scores run in the kernel (Pl >= 8192) and at level 2 or 3. Every other call, and
every call at level 0, traces the unfused site's ops unchanged, and the fused kernels are registered only at a level
>= 1 (`cp_fuse_kernels`: registering them at import would renumber the kernels registered after them).

It folds the torch glue between the site's kernels into them: the merge candidates (`gidx`, two gathers, two wheres,
the stack), the open pool's tail (owner / count / row) and `decode_kernel_args_cp` (~15 ops: ids, clamps, transposed
id / mask tiles, the tail mask, a cat).

- **Level 1 (bitwise the unfused site).** `cp_local_select_cand_tkg` also writes the merge candidates [B, 2, 512]
  (score, global index; -inf / 2^24 on the empty slots) in the layout the all-gather takes: the k-th pick's score by
  the compaction's one-hot matmul over an exact bf16 3-way split of the scores and a masked free-axis sum (one non-zero
  term), the global index `id + (id >> 9) (cp - 1) 512 + 512 rank` (contract: `cp_local_select_ref(cand=1)` =
  `cp_candidates`, a zero score's sign aside). `dsa_decode_nki.dsa_decode_tkg_lse_cp(q_lat, lat_rows, sel, keep,
  base_r, start, cp)` builds (idxT, orow, bias) in the kernel (`_cp_args`: int32 bitvec ops for base / rank / page /
  owner, per-row values broadcast to every partition by an exact split and ones matmuls, sel / keep read by a static
  element-strided pattern) and then runs `dsa_decode_tkg_lse`'s instruction stream (contract:
  `decode_lse_cp_reference`). It is a `cpa` arm of `_decode`, never combined with `iso`.
- **Level 2 (not bitwise by construction).** Level 1 plus the rank-local indexer scores in the local select kernel
  (`cp_local_select_qk_tkg`, fed the torch page gather `arena_pk_ctx`): per 128-pool column a TensorE transpose of the
  key tile, a bf16 matmul with q^T (exact products, fp32 PSUM), relu(x 128^-0.5) on ScalarE, x wts and the head sum
  on VectorE. Scores within ~7e-8 rel of `arena_scores` (simulator); the selection is exact on the kernel's own scores
  (round 14's front contract). Only at 8192 <= Pl <= 32768 (`_qk_ok`; below `CP_FUSE_SCORES_MIN_POOLS` the torch
  scores are cheaper, KNOWN_DEAD_ENDS.md), level 1 below.
- **Level 3 (bitwise level 2; glm-agentx-uc-c32 plan 40, `dsa_cp_site_nki.cp_site_cc_tkg`).** On the multi-request
  blocks that level 2 runs (a solo block runs level 2), the whole site from the page gather to the attention is ONE
  NKI program per site:
  - the in-kernel pk gather, level 2's scores, select and compaction, and the merge candidates;
  - the candidates' TP all-gather inside the kernel: one `ncc.all_gather` per request group, over the TP cells of the
    launch's world (`CP_SITE_WORLD`);
  - the merge, and the 64-head attention per row pair;
  - the request groups pipelined, so each collective runs under the next groups' work.

  The q path and `_cp_combine` (the lse combine, reduce-scatter and w_uv) stay as at level 2. The site needs 4 rows
  per request, B % 8 == 0 and Pl % 4096 == 0 (`_site_ok`). Startup self-test `cp_site_cases`: level 3 against level 2
  on every rank with the real collectives, bit for bit on deep rows, exact ties and all-equal scores; it fails closed.
  Device (j110, `bench/pd_fuse_ladder.py --ab f2f3`): 9.873 ms saved per 24 x 786k verify iteration.
- The pk page gather stays in torch up to level 2: reading the request's pages straight from the arena needs a
  scalar-offset DMA spanning several rows, outside the device-proven form (NOTES.md "Device-safety rules"). Level 3
  gathers them in the kernel with the decode attention kernel's vector-offset SWDGE form (one 8 KiB pk row per
  partition).

Per site on device (one LNC2 core, B 4, n 4, Hl 8, cp 8; the whole site as one compiled region, the collectives
replaced by the same local stand-ins in every arm; o bitwise the unfused site in every arm on these inputs), the level
the C1 profiles serve in bold:

| C (Pl) | unfused | level 1 | level 2 | saved |
|---|---|---|---|---|
| 32,768 (1,024) | 319.2 us | **248.9 us** | (scores gated off) | 70.3 us |
| 131,072 (4,096) | 348.4 us | **273.4 us** | (scores gated off) | 75.0 us |
| 262,144 (8,192) | 380.0 us | 309.0 us | **302.8 us** | 77.2 us |
| 393,216 (12,288) | 456.1 us | 376.4 us | **326.0 us** | 130.1 us |
| 1,048,576 (32,768) | 634.4 us | 547.8 us | **437.4 us** | 197.0 us |

Tests: `neuron/tests/test_dsa_cp_fuse.py` (simulator: the candidates and the fused attention bitwise their contracts,
the in-kernel scores within 1e-6 with the selection exact on them; an 8-rank emulation of `cp_decode` and of the
startup self-test, with the contracts and with the simulated kernels); `tests/test_dsa_cp_fuse_profiles.py` (the
profile levels, the engine wiring, the self-test registration, no environment flag). Startup self-test at a level >= 1:
`dsa_cp_decode_fuse_<C>` at the profile's smallest and largest verify buckets (real collectives, fused vs unfused site;
bitwise where the scores stay in torch, rel <= TOL with them in the kernel).

Not measured on device: the real CP-8 collectives (the fusion changes none), a served C1 run, level 2's selection on
real text at near-ties (the kernel's scores differ from the compiled torch scores by fp32 summation order).

## The one-program CP decode site, re-pipelined (glm-agentx-uc-c32 plan 53, `dsa_cp_fuse` 4)

Level 3 (plan 40: `dsa_cp_site_nki.cp_site_cc_tkg`) runs each multi-request CP decode site of AGENTX_UC_C32_PD_D as one
NKI program. Its CPU perf-sim is VectorE-bound (24 x 786k: 808.7 us per LNC2 program, VectorE busy 638.8), with three
losses in the per-request part: each merge's first VectorE instruction waits on its all-gather and stalls the next
request's selection behind it (VectorE runs in program order); each row pair's gathers, transposes and logits wait for
the merge although only the mask needs keep; and all 8 TP ranks merge all 4 rows of every request.

Level 4 (`cp_site_cc_r2_tkg`, impl rev p53s1.1; the module docstring has the contract) keeps level 3's instructions
and changes the schedule and the merge:
- L1: the attention prefix (`_at_pre`: gathers by sel, q^T, tail logits, lat^T transposes, the selection logits copied
  out of PSUM unmasked) runs after the request's local selection, the suffix (`_at_post`: keep, the mask by ScalarE
  activation(copy, bias), softmax, P x lat) after its merge;
- L2: a merge is emitted 6 scheduler rounds after its all-gather;
- L4: rank r merges row r & 3 only (a static one-hot), and a second in-kernel TP8 all-gather (1.5 KiB per program)
  shares (the k-th's bits, the tie threshold, small); each rank applies them to its own 512 candidates per row.
No loop, no runtime trip count, TP8 collectives only (3 -> 6 per program at 24 rows, 2 -> 4 at 16), no new DMA form.
The k-th travels as int32 bits by bitvec ops, DMA and the collective only (an int -> int copy goes through the fp32
ALU: NOTES.md round 14).

Exactness: sel, the candidates, keep and stats are bitwise level 3's. o_lat is bitwise wherever the rank holds a live
key. It differs only on dead cells (no live key on that rank for the row: L1 gathers a dropped candidate's own row
where level 3 gathers pb), whose stats -max is 1e30, so `_cp_combine` weights them by exactly 0. The site's o after the
combine is bitwise level 3's on every rank. NKI multi-rank simulator, 8 ranks with every in-kernel all-gather
(`test_dsa_cp_site.py` R2_CASES): bitwise at 24 x 131k (six input kinds), 16 x 262k (base, short), 24 x 262k (base,
cross-rank ties, dead rows), 16 x 262k cross-rank ties, 24 x 786k and 24 x 1M (base, cross-rank ties, dead rows),
16 x 786k, 16 x 1M.

CPU perf-sim of the served build (us per LNC2 program; `SCHED_R2`: SCHED + fly 4, pre_par 1 / pre 2, me_delay 6,
planner-site10's best of 22 schedules at 24 x 786k; pre_par 2 / pre 1 at 16 x 524k and 16 x 1M; fly 3 at 24 x 786k
and 24 x 1M, the SBUF trim and the bucket scan below, where fly 4 gave 673.9 and 790.5):

| B x C | level 3 | level 4 | saved | x 14 sites |
|---|---|---|---|---|
| 24 x 262k | 656.6 | 515.6 | 141.0 | 1.97 ms |
| 24 x 524k | 718.5 | 585.0 | 133.5 | 1.87 ms |
| 24 x 786k | 808.7 | 695.7 | 113.0 | 1.58 ms |
| 24 x 1M | 892.7 | 791.6 | 101.1 | 1.42 ms |
| 16 x 262k | 480.8 | 343.8 | 137.0 | 1.92 ms |
| 16 x 524k | 542.4 | 405.3 | 137.1 | 1.92 ms |
| 16 x 786k | 594.7 | 493.7 | 101.0 | 1.41 ms |
| 16 x 1M | 664.2 | 576.8 | 87.4 | 1.22 ms |

Start-up self-test at level 4: `dsa_cp_site_r2_b<B>_<C>` at plan 40's site shapes (16 / 24 rows x 262k / 1M) and at
every shape whose schedule is an exception (`SCHED_R2_AT`: 16 x 524k, 24 x 786k; 16 x 1M and 24 x 1M are plan 40's), so
each served schedule is checked (deep, cross-rank ties, equal = dead rows), on every rank: cp_decode's o at level 4 vs
3 bit for bit, and the two site kernels' debug outputs (sel, cand, keep, stats, scores bit for bit; o_lat bit for bit
on every live cell). Plan 40's level 3 vs 2 cases stay.

In-situ ladder (`bench/pd_fuse_ladder.py --ab f3f4`, j123, fly 4 at every shape, ABBA, 8 rounds, 20 iterations per
visit; median level 3 - level 4 per verify iteration): 24 x 786k 1.121 ms, 16 x 262k 1.773, 24 x 262k 1.677,
16 x 786k 0.962 (sum 5.533 ms; the A/A control at 24 x 786k 0.171); greedy ids equal at every shape; GO.

The SBUF trim (24 x 786k, fly 3). With fly 4 the site holds 2 x fly = 8 gather buffers (level 3: 6) and up to fly
held fp32 logits tiles, about 40 KiB per partition more than level 3, and at 24 x 786k the kernel needed the SB
allocator's second pass (170 unsafe locations). In the served decode regions the XLA tensors
around it then spilled on nc01. Fly 3 at that shape compiles in one pass. The kernel alone is slower (673.9 -> 695.7
us; se_par 2 instead kept the second pass, 694.3), but the regions gain. Region-level perf-sim at 24 x 786k
(profiler-p53's block_gate: the served PD_D verify iteration's D blocks and MTP passes, `--enable-perf-sim`; us on
the critical core; per verify iteration = 10 DKKK + DK + MTP):

| region | level 3 | fly 4 | fly 3 | XLA SB spills nc00 / nc01: l3, fly 4, fly 3 |
|---|---|---|---|---|
| DKKK | 3178.2 | 3111.5 | 3045.3 | 0/0, 0/9, 0/0 |
| DK | 2112.7 | 2007.1 | 1986.0 | 0/0, 0/6, 0/0 |
| MTP | 6504.6 | 6114.7 | 6103.1 | 107/96, 112/101, 104/93 |
| level 3 - level 4 per iteration | | 1.163 ms | 1.857 ms | |

On DKKK's critical path (nc00) fly 3's site takes 51 us more than fly 4's, and the XLA ops 242 us less (220.5 vs
462.1; level 3 204.1).

The bucket scan (every site bucket of the decode pool; rules frozen before each bucket's data). At fly 4
the kernel took the SB allocator's second pass at every served (B, Pl) (31 to 201 unsafe locations; level 3: one
pass), and fly 3 removed it at each. Region-level perf-sim of each bucket, same flags (level 3 - level 4 ms per verify
iteration, critical core / per-block max; "site blocks": the fly 4 -> fly 3 change in the static blocks that hold the
site's instructions, per-block max). Fly 3 serves only where both compositions rise >= 0.2 ms over fly 4, the site's
own blocks gain and the new XLA spills fall; level 4 serves a bucket only where both compositions are positive at
its schedule (else level 3, E2's site):

| B x C | fly 4 | fly 3 | site blocks | XLA spills at fly 4 vs level 3 (nc00/nc01) | served |
|---|---|---|---|---|---|
| 24 x 262k | 1.922 / 1.797 | 1.968 / 1.903 | -0.147 | none (MTP -3/-5) | level 4, fly 4 |
| 24 x 384k | 0.170 / 0.266 | 1.353 / 1.286 | +0.004 | DKKK 6/6, DK 2/2, MTP +4/+3 | level 4, fly 3 |
| 24 x 524k | 0.630 / 0.751 | 1.033 / 1.033 | -0.118 | DKKK 6/0, DK 5/0, MTP -2/+3 | level 4, fly 4 |
| 24 x 640k | 0.488 / 0.404 | 1.280 / 1.305 | +0.235 | DKKK 6/6, DK 6/3, MTP 0/-4 | level 4, fly 3 |
| 24 x 786k | 1.163 / 1.199 | 1.857 / 1.816 | +0.310 | DKKK 0/9, DK 0/6, MTP +5/+5 | level 4, fly 3 |
| 24 x 896k | 0.660 / 0.832 | 2.078 / 2.087 | +0.279 | DKKK 7/7, DK 7/7, MTP +6/+6 | level 4, fly 3 |
| 24 x 1M | -0.607 / -0.404 | 1.469 / 1.487 | +0.796 | DKKK 11/13, DK 8/11, MTP +27/+27 | level 4, fly 3 |
| 16 x 262k | 1.570 / 1.590 | 1.698 / 1.689 | -0.189 | MTP +29/+9 | level 4, fly 4 |
| 16 x 384k | 2.069 / 1.753 | - | - | MTP +6/+3 | level 4, fly 4 |
| 16 x 524k | 1.613 / 1.643 | 1.556 / 1.230 | -0.346 | DKKK 0/6, DK 0/5, MTP +7/+3 | level 4, pre_par 2 / pre 1 |
| 16 x 640k | 1.362 / 1.392 | - | - | DKKK 0/6, DK 0/6, MTP +2/-1 | level 4, fly 4 |
| 16 x 786k | 1.142 / 1.172 | 1.392 / 1.004 | -0.051 | DKKK 0/6, DK 0/6, MTP +1/+3 | level 4, fly 4 |
| 16 x 896k | 1.445 / 1.494 | 1.444 / 1.076 | +0.223 | DKKK 6/6, DK 6/6, MTP +5/+2 | level 4, fly 4 |
| 16 x 1M | 1.044 / 1.064 | 1.404 / 1.007 | +0.057 | DKKK 0/6, DK 0/6, MTP +2/+2 | level 4, pre_par 2 / pre 1 |

Where fly 3 raised only the critical-core composition (16 x 786k, 16 x 1M) the rise sat in K-layer blocks that hold
no site (allocator side effects), and the per-block max fell. At 24 x 524k both rose, through the K-layer blocks
returning to level 3's times (their summed |l4 - l3| 60.8 -> 1.2 us in DKKK), but the site's own blocks lost; the
rule as frozen keeps fly 4 there. `test_dsa_cp_site.py::SERVED_SITE_BUCKETS` pins each bucket's served level and
schedule to these numbers.

## The CP decode combine as one NKI program (glm-agentx-uc-c32 plan 56, `Profile.dsa_cp_combine`)

`_cp_combine` merges each CP decode site's 8 stripe partials: `lse_r = log(st[1]) - st[0]`, the TP8 all-gather `la`,
`lse = max + log(sum_j exp(la_j - max))` in stripe order, `w = exp(lse_r - lse)`, `contrib = o.float() * w` permuted to
`[cp, B, Hl, 512]` fp32, then the TP8 reduce-scatter. XLA lowers the merge to many small VectorE / ScalarE instructions
with an HBM round trip per step: in the perf-sim of the served level-4 build, 68-73 us per site at 16 rows and 92-94 us
at 24 sit between the site's last instruction and the reduce-scatter, on the iteration's serial chain (14 sites per
verify iteration: 11 D layers + 3 MTP passes). With `dsa_cp_combine = "nki"` the merge, the weighting and the permuted
fp32 store are one program (`dsa_cp_combine_nki.cp_combine_tkg`, impl rev p56s1.1; LNC2, program p owns destination
stripes [p cp/2, (p + 1) cp/2), partition = (stripe, row)); the all-gather, `lse_r` and the reduce-scatter stay in
torch. Level 0-2's stripe pieces go to the program as produced (no `torch.cat`).

Served on AGENTX_UC_C64_PD_D only (glm-agentx-uc-c64 plan 5), and there only at the (verify rows, context bucket) pairs of
`Profile.dsa_cp_combine_buckets` (`dsa.CP_COMBINE_BUCKETS`): the buckets where the CPU compile gate of the served
regions (DKKK, DK, MTP) shows no NCC code and no kernel spill and perf-sim's whole verify iteration is not slower than
with the XLA combine (the lead's ruling for plan 11, which replaced "XLA SB spills equal on both cores"); every other
bucket traces the XLA ops. Served: 16 x 131k / 262k / 384k / 524k / 640k / 896k / 1M
and 24 x 131k / 384k / 524k / 640k / 786k / 896k / 1M. 24 x 262k and 16 x 786k keep the XLA combine from the older rule,
although perf-sim favors the program there too: DKKK gains 6 / 7 spilled XLA tensors on nc00 (identity / memset /
minimum remat constants, ~1 KiB per partition). The program's footprint is not the cause (four footprints from 7 to 12
KiB per partition give the identical 6): plan 53's site fills nc00 to 228,352 of its 229,376 SBUF bytes there, and with
the XLA combine's 5 hoisted constants gone the HLO renumbers by one, which reorders the SB allocator's tie-breaks
between equal-priority memlocs, so its forward pass fails on a site memloc and the coloring fallback spills.

Exactness: the program issues XLA's operations in XLA's order and fp32 (VectorE max, subtract, adds in stripe order,
multiply; ScalarE Exp / Ln with scale 1.0 and a zero bias), and every served region of both arms loads the same ACT
table set for ln and exp (natural_log_exp_and_others). BIRSim of the compiled program vs the compiled XLA combine
(trn2 LNC2, table-accurate ACT): bit for bit on 5,242,880 of 5,242,880 elements (16 / 24 rows, one piece and level 0's
pieces, two seeds; zero weights, ties, all-equal rows, exp underflow to denormals, signed zeros); the NKI simulator is
bit for bit a numpy fp32 mirror of the XLA ops (`tests/test_dsa_cp_combine.py`).

Start-up self-test `dsa_cp_combine_b<B>_l<level>` (16 / 24 rows x levels 0, 3, 4; each at the smallest served bucket of
its form, else the form's smallest; deep, cross-rank ties, all-equal, short rows), every rank: cp_decode's o and o_lat
with the program vs the XLA combine bit for bit, else both are printed and the start-up fails.

CPU compile gate and region-level perf-sim with the program at the bucket (block_gate's method on E2 + plan 53
against fbed4a0e; ms per verify iteration = 10 DKKK + 1 DK + 1 MTP region, critical core / per-block max; SB spills
DKKK / DK / MTP as nc00 nc01). The served build traces fbed4a0e's graphs at its XLA buckets (24 x 262k and 16 x 786k
compile to the control's to the ns) and the program's at its served ones (24 x 786k: b50ecfee's to the ns):

| B x C | level | SB spills vs fbed4a0e | program vs XLA, ms per iteration | served |
|---|---|---|---|---|
| 24 x 262k | 4 | **6 0 / 0 0 / 105 93** (control 0 0 / 0 0 / 105 93) | +0.487 / +0.626 | xla |
| 24 x 131k | 0 | equal (0 0 / 0 0 / 73 76) | +0.314 / +0.314 | nki |
| 24 x 384k | 4, fly 3 | equal (0 0 / 0 0 / 106 95) | +1.117 / +1.096 | nki |
| 24 x 524k | 4 | equal (6 0 / 5 0 / 108 97) | +0.950 / +0.925 | nki |
| 24 x 640k | 4, fly 3 | equal (0 0 / 0 0 / 101 87) | +1.259 / +1.368 | nki |
| 24 x 786k | 4, fly 4 | equal (0 9 / 0 6 / 112 101) | +1.616 / +1.176 | - |
| 24 x 786k | 4, fly 3 (served) | equal (0 0 / 0 0 / 104 93) | +1.176 / +1.278 | nki |
| 24 x 896k | 4, fly 3 | equal (0 0 / 0 0 / 103 92) | +1.191 / +1.170 | nki |
| 24 x 1M | 4, fly 3 | equal (0 0 / 0 0 / 111 100) | +1.153 / +1.284 | nki |
| 16 x 131k | 0 | equal (0 0 / 0 0 / 81 80) | +0.249 / +0.249 | nki |
| 16 x 262k | 4 | equal (0 0 / 0 0 / 114 84) | +0.688 / +0.666 | nki |
| 16 x 384k | 4 | equal (0 0 / 0 0 / 115 85) | +0.428 / +0.739 | nki |
| 16 x 524k | 4 | equal (0 6 / 0 5 / 116 86) | +0.587 / +0.587 | nki |
| 16 x 640k | 4 | equal (0 6 / 0 6 / 111 82) | +0.691 / +0.691 | nki |
| 16 x 786k | 4 | **7 6 / 0 6 / 116 87** (control 0 6 / 0 6 / 116 87) | +1.040 / +1.040 | xla |
| 16 x 896k | 4 | equal (6 6 / 6 6 / 116 86) | +0.793 / +0.792 | nki |
| 16 x 1M | 4 | equal (0 6 / 0 6 / 116 86) | +0.824 / +0.824 | nki |

With the vocab-parallel LM head (plan 6) merged, the draft region (MTP) is another graph and its spills differ at nine
served buckets, so those were priced again on the merged tree (SIMULATED: perf-sim, ms per verify iteration as above,
critical core / per-block max; no NCC code and no kernel spill at any bucket; DKKK's and DK's spills equal at the nine):

| B x C | MTP SB spills nc00 nc01, program (XLA combine) | program vs XLA, ms per iteration | served |
|---|---|---|---|
| 24 x 131k | equal (67 84) | not priced | nki |
| 24 x 262k | 104 93 (both builds) | - | xla |
| 24 x 384k | 107 104 (xla 105 92) | +1.184 / +1.163 | nki |
| 24 x 524k | 111 101 (xla 111 97) | +0.986 / +0.961 | nki |
| 24 x 640k | equal (111 100) | not priced | nki |
| 24 x 786k | 110 100 (xla 108 96) | +1.164 / +1.267 | nki |
| 24 x 896k | 107 100 (xla 103 100) | +1.213 / +1.206 | nki |
| 24 x 1M | 103 95 (xla 99 91) | +1.158 / +1.297 | nki |
| 16 x 131k | equal (63 61) | not priced | nki |
| 16 x 262k | equal (117 86) | not priced | nki |
| 16 x 384k | equal (114 84) | not priced | nki |
| 16 x 524k | 117 87 (xla 117 91) | +0.569 / +0.569 | nki |
| 16 x 640k | 117 87 (xla 116 87) | +0.696 / +0.696 | nki |
| 16 x 786k | 118 88 (both builds) | - | xla |
| 16 x 896k | 117 87 (xla 115 87) | +0.774 / +0.773 | nki |
| 16 x 1M | 120 87 (xla 119 87) | +0.778 / +0.778 | nki |

At level 0 (131k) the program takes the decode calls' 4-row pieces as produced (no `torch.cat`, 4x its input DMAs):
+17.9 us per DKKK / DK region and +51.7 us per MTP region at 16 x 131k, where planner-crit11's prototype (the pieces
concatenated first, one piece to the program) read +30.3 / +30.3 / +40.3 us (+0.374 ms per iteration against this
form's +0.249).

Device (j11, `bench/pd_fuse_ladder.py --ab c64p5`: level 3 + XLA combine vs the profile), ms saved per iteration:
3.81 at 24 x 786k (region-level perf-sim +3.033 / +3.094), 2.19 at 24 x 524k, 2.83 at 16 x 262k, 0.94 at 16 x 786k.

## Whole-block T 512 chunks for the row-packed union form (glm-agentx-uc-c32 plan 1)

At TP 8 a 512-row chunk (every AgentX UC prefill step past 262,144 tokens, and the small chunks from 131,072) has 4
row blocks of 128, fewer than the ranks: `split_ok(512, 8)` is False, so the engine gave rank k the strided rows k, k +
8, .. (nr 64, `rowsplit`), and with the union form on that chunk fell back to PR #67's union form (`arena_union_prep`
in torch, the pool-packed mask, the per-block union kernel), the slow form #74 replaced for T >= 1024. Where the union
form serves the bucket (`union_t_on(C)`; the default since integration plan 7) the engine now gives each rank one
whole 128-row block instead
(`Engine._own_rows(T, C)` -> `block_dup_rows(T, tp, rank)`: rank k runs block k % 4, so ranks k and k + 4 run the same
block), and the chunk takes the row-packed path of T >= 1024 unchanged: the fused front with `rows_t` output (nr 128,
`front_long_t_ok`; the torch front + `pack_rows_t` with `PREFILL_FRONT_LONG` False), the mask all-gather, `arena_union_prep_t` +
the row-packed union attention (`dsa_prefill_attn_union_t` / `_lse`), flat (C <= 262,144) and segmented
(`_cp_prefill_segmented`, above). The gathered mask holds 8 slabs (rank order) of which the first T / 128 are the 4
blocks in chunk order: `_gather_own` keeps them (the gather is longer than the chunk only in this layout; row_tp 1). The
`PREFILL_UNION` False, T >= 1024, and every other path: the same graphs as before (no slice when the gather equals the chunk).
`dsa.PREFILL_BLOCK_DUP = False` (module constant) restores the strided rows: the A/B control.

- Cost: each block's front runs on two ranks (128 rows per rank instead of 64; the two LNC2 programs share the block:
  the kernel's +12% shared-block output runs, section above), and the mask all-gather carries 8 x P x 16 bf16 values
  (64 MiB at 1M) instead of 8 x 64 x P / 8 (32 MiB). In exchange the torch `arena_union_prep` of every DSA layer goes.
- Numerics: the selection is per row (`select_pools(tie="lift")` of the row's own fp32 scores) and the union attention
  of a block depends only on its rows' masks, so under the CPU simulator and the kernels' fp32 semantics the
  chunk-order mask and y equal the strided split's bit for bit. On device they do not (j12, below): a minority of rows
  differ, both layouts equally close to fp32.
- Tests: `tests/test_dsa_cp.py` (d): `block_dup_rows` / `_gather_own` / `Engine._own_rows` (union on: blocks;
  `PREFILL_UNION` or `PREFILL_BLOCK_DUP` False: strided), and a 512-row chunk on 8 emulated ranks of the CP-8 striped arena (barrier
  collectives), flat and segmented, the deepest chunk and a mid-bucket start, torch front and the fused front under the
  NKI simulator: the whole-block layout runs the row-packed form (`arena_union_prep_t`, front nr 128 `rows_t`) and
  equals the strided split (PR #67's form) on every rank, mask and y bitwise; the selection is exact on each rank's
  own scores; with the reference selectors (the scan, the torch front), the strided split equals the unsplit chunk. `tests/test_dsa_arena.py`: the row-packed union
  kernel at T 512 equals PR #67's union kernel bitwise (simulator; whole chunk, flat, and segmented with the LSE
  output). The startup self-test `dsa_t512_union` (exit codes 87-89; on every profile with a CP arena at TP = CP
  that warms the bucket, since integration plan 7 without a flag; its watchdog is 2 x TIMEOUT_S, `TEST_TIMEOUT_SCALE`) runs layer 3's DSA region (debug) in both layouts on every rank at 512 x 262,144 (flat) and 512 x 1,048,576
  (segmented) and gates each layout as `dsa_arena`'s prefill case does (`arena_case_run`, TOL 2e-2): the selection
  exact on two own rows' scores, max(y rel, 2 x scores rel, latent write rel) against the CPU fp32 reference over the
  device's selection and the post-write context of all ranks (gathered on the TP group's gloo collectives: the
  request's pooled keys, the attended latents from their owners); new vs old is logged, not gated.
  `test_selftest_t512_union_case` emulates it (both layouts 3.3e-3 on CPU; a whole-block path with its slabs in the
  wrong block order is inf on every rank).
- Device A/B: `bench/t512_union.py` (`selftest`: 8 cores, 512 x {131k .. 1M}, new vs old bitwise, both against an
  fp32 reference; `steps`: one 32-rank replica per arm, "off" (the scan and the torch front) / "old" (the union and
  the fused front with the strided rows) / "new" (whole blocks, the served path), warm pass-1 prefill steps at 512 x
  {393k, 524k, 1M}; "off" and "new" also 2048 x {65k, 131k, 196k}, PR #117's T 2048 row-packed path, which this change
  does not touch: `test_t2048_tp8_flags_on_takes_row_packed_union`. Since integration plan 7 the arms are dsa's
  in-process selectors (`bench/t512_union.py` `ARMS` / `select_arm`), not environment flags).
- **Device (j12 on fd12ea0, `bench/t512_union.py selftest`, 8 cores = one TP group, layer 3; per bucket the deepest
  chunk (498 valid rows) and a mid-bucket start (512); ranges over ranks and both starts).** Not bitwise: a minority of
  rows differ (the CPU simulator, where PR #67's and the row-packed union kernels agree bit for bit, does not show
  it). Both layouts deterministic (two calls bitwise), the selection the exact top-512 of their own scores, equally
  close to fp32 (at the 9 sampled rows the two layouts' errors agree to 3e-5):

  | 512 x C | rows differing / rank | max row rel new vs old | y vs fp32 new / old | scores vs fp32 (new) | 1 layer ms new / old |
  |---|---|---|---|---|---|
  | 131k | 75-113 | 4.0e-2 | 5.8e-3 / 5.8e-3 | 4.8e-3 | 16-20 / 19-23 |
  | 262k | 23-40 | 5.4e-2 | 4.0e-3 / 4.0e-3 | 4.3e-3 | 27-30 / 30-33 |
  | 393k | 10-22 | 2.6e-3 | 4.4e-3 / 4.4e-3 | 4.5e-3 | 36-38 / 52-53 |
  | 524k | 6-23 | 4.8e-2 | 4.7e-3 / 4.7e-3 | 4.5e-3 | 43-46 / 65-67 |
  | 1M | 11-23 | 1.9e-3 | 4.3e-3 / 4.3e-3 | 4.6e-3 | 69-71 / 94-96 |

- **Acceptance criterion (lead, plan 1).** For T 512 the bitwise criterion is replaced by #117 / #74's standard:
  deterministic, the selection the exact top-512 of the path's own scores, and accuracy against the fp32 reference no
  worse than the path it replaces (above); the integration's AgentX check (oracle, needles, isolation) stays the
  correctness gate. The startup case's gate is `arena_case_run`'s (`TOL = 2e-2` on max(y, 2 x scores, latent)); the
  served path's own value on device is 1.0e-2 (`dsa_arena_prefill_c32768`, j9: y 3.5e-3, scores 5.0e-3); j12's T 512
  values give <= 9.5e-3 (2 x 4.75e-3) on the new layout.
- **Steps (j13 on a4591e4, `bench/t512_union.py steps`, one 32-core replica, warm pass 1 / median of passes 1-5, ms,
  rank 0).** Arm "old" (flags on, the strided T 512 split): 512 x 1M 1058.4 / 1057.1, 524k 766.8 / 766.5, 393k
  627.5 / 627.5 (j7, flags off: 2013.0 / 1079.0 / 921.0). Arms "off" and "new" did not run: one rank's 32-rank
  collective bootstrap failed at the first collective NEFF (root comm ports 46500 / 48500, inside the host's
  ephemeral range 32768-60999; "old" at 47500 passed). The bench now uses the service's `COMM_PORTS` (61500 / 63500,
  alternating per arm).

## Pool-union gather, part 3: cross-tile prefetch, per-block trips, batched segment prep (issue #126)

Three levers on the row-packed union path (`union_t_on(C)`: the served path at C >= PREFILL_UNION_MIN_C, every
served chunk size since #132). Each one gives bit-for-bit the #74 / #117 output (simulator, and on device below). They
are the only path, with no switch (the port onto main deleted #126's `GLM_DSA_UNION_T_PIPE`,
`GLM_DSA_UNION_BLOCK_TRIPS` and `GLM_DSA_UNION_SEG_BATCH` and the code they selected):

1. the cross-tile prefetch in `dsa_prefill_attn_union_t[_lse]`;
2. per-block trip counts from `arena_union_prep_t` (and `arena_union_prep_t_seg`);
3. one batched prep for every segment in `cp_segmented_attn`.

- **1. Prefetch (the row-packed kernels; PR #67's `dsa_prefill_attn_union[_lse]` keeps the old loop).** Before, each
  tile iteration first read the tile's 512 slot ids (HWDGE), gathered its 2 MiB of keys and its mask rows (8 SWDGE
  gathers), and only then started the head loop, so the gather latency was exposed on every tile. Now the gathers land in a prefetch buffer `l_pf`
  (the mask in `mrd`). The block's first tile is gathered before its loop. Each iteration then does four things in
  order: it copies the tile's mask values to `s_int`; it copies its keys from `l_pf` to the working buffer `l_sb`
  (one SBUF-to-SBUF DMA, 16 KiB per partition); it transposes the keys from `l_pf`; and it issues the next tile's id
  read and gathers into `l_pf` / `mrd`. Those gathers wait only for the copies and transposes, then run behind the
  head loop, which reads only `l_sb`. The prefetch row counter is clamped to the block's last tile row
  (`min(sbc + 1, last)`), so the last iteration's extra prefetch re-reads a valid row and is never used. Keys, mask
  and arithmetic order are unchanged. Cost: one extra 16 KiB-per-partition SBUF buffer.
- **2. Per-block trips (`union_block_trips`).** `trips[b] = ceil(|U_b| / 512)` clamped to [1, UT]. The kernel
  already read `trips[b]`; the prep broadcast the largest block's count to every block. j21's hang (dsa.md "Chunks off
  the 2048 grid") came from the two LNC2 programs running unequal iteration counts. So blocks are paired across the
  programs: chunk blocks 2i and 2i + 1 run as program 0's and program 1's i-th block (`split_blocks_even`), and each
  pair takes its larger count. Both programs then run equal counts loop by loop. The skipped tiles were all-padding
  tiles (every key masked: P = 0 and correction exp(0) = 1), so the output is bitwise the uniform form's. Device: no
  hang in 30+ calls at 65k-1M with heterogeneous counts (e.g. 131k: pair counts 7-16, 85 instead of 128 tiles per
  program). An empty block union still runs one padding tile (trips >= 1; a 0-trip loop was not tried, see below).
- **3. Batched segment prep (`arena_union_prep_t_seg`).** Previously `cp_segmented_attn` ran a full
  `arena_union_prep_t` per 131k segment, plus a copy of the segment's mask slice and of `sel_t + zero row`. The
  batched prep makes one union / open-pool pass over [nblk, C / 4] and one `find_nonzero_indices` call over the
  nseg x nblk (segment, block) rows (128 columns at 1M, T 2048). The window / open-slot step works on the flattened
  rows. A single whole-mask `sel_p` is shared by every segment's call: `mid_t` names rows of the whole mask, so the
  kernel gathers the same 16 values per slot. ids_t / aux / trips equal the per-segment prep's exactly. A first form
  with 4-D broadcasts and `torch.gather` failed to compile (neuronx-cc NCC_IIIV902, InferInitValue); the flattened
  form compiles. `find_nonzero_indices` runs 8 columns per GpSimd round per program, so 128 columns take as many rounds
  as 8 calls of 16. The saving comes from per-call fixed costs and the per-segment copies, and it still halves the
  prep (below).

Tests (`tests/test_dsa_arena.py`, issue #126 block; simulator): `test_union_block_trips` (paired counts at T 512 /
1024 / 2048, row_tp 2, per segment in the batched prep); `test_union_block_trips_equal_per_program_served` (j21's
condition on every AgentX UC bucket at T 512 / 1024 / 2048, flat and per CP-8 segment, row_tp 1 and 8: the two
programs' counts equal at every block step, each block's union covered); `test_union_t_block_trips_bitwise` (the
prefetching kernel at per-block and uniform trips vs PR #67's kernel, bit for bit, LSE statistics included, T 512 /
1024 / 2048, open-pool tails, row_tp 2, heterogeneous unions down to a one-tile block);
`test_union_prep_t_seg_equals_per_segment` (both compactions, heterogeneous and empty segment unions, a shorter last
segment, an open pool on a segment boundary); `test_segmented_union_t_batched_bitwise` (`cp_segmented_attn` batched +
prefetch + per-block trips vs PR #67's per-segment form, bitwise). Before the port the pipe=0 kernel and the uniform
trips were the bitwise references; main's `test_union_t_kernel_bitwise_union` and
`test_segmented_union_t_bitwise_union_t512` (row-packed vs PR #67's form) now cover the served kernels as well.

Device A/B (trn2.3xlarge, one LNC2 core, production compile path `runtime.compile` + `runtime.device_bench`, median of
10 calls, ms; T 2048 at the bucket's deepest chunk unless noted, Hl 8, row_tp 1). The regions are #74's: flat
`arena_prefill_attn` (einsums + prep + kernel), segmented `cp_segmented_attn` (prep + LSE kernels + combine). Every arm
is bitwise the base arm's output (27 compared pairs) and deterministic. rel vs fp32 is unchanged (2.9e-3 flat,
1.4-1.6e-3 segmented).

Inputs "het" (heterogeneous; built by the issue #126 bench harness, not in the repo) use #74's calibrated union sizes
(x ufac). Each block's size is scaled by a log-uniform factor in [0.5, 1.5]. Its hot set is half uniform and half one
cluster of 1/8 of the context. Each block keeps 0 / 4 / 8 private pools per row. Largest / mean block tiles: 1.45-1.67
(flat). "uni" is #74's own homogeneous synthetic set.

| C (T) | path, input | base | 1 pipe | 2 block trips | 3 seg batch | all | gain (all) |
|---|---|---|---|---|---|---|---|
| 65,536 | flat, het | 10.80 | 9.70 | 8.85 | | 8.12 | -24.8% |
| 131,072 | flat, het | 16.55 | 14.67 | 11.61 | | 10.58 | -36.1% |
| 262,144 | flat, het | 23.50 | 20.86 | 18.99 | | 17.07 | -27.3% |
| 262,144 (1024) | flat, het | 11.18 | 9.86 | 8.98 | | 8.17 | -27.0% |
| 524,288 | 4 segments, het | 65.49 | 58.14 | 41.12 | 61.52 | 33.57 | -48.7% |
| 1,048,576 | 8 segments, het | 156.77 | 136.52 | 79.46 | 147.29 | 62.82 | -59.9% |
| 131,072 | flat, uni | 12.80 | | | | 11.61 | -9.3% |
| 1,048,576 | 8 segments, uni | 67.07 | | | | 52.36 | -21.9% |
| 131,072, ufac 2.5 | flat, het | 23.33 | | | | 18.63 | -20.1% |
| 524,288, ufac 2.5 | 4 segments, het | 114.03 | | | | 55.07 | -51.7% |

("all" in the flat rows is pipe + block trips; the batch applies only to the segmented path.) Prep alone:
the flat `arena_union_prep_t` takes 2.23 / 3.01 ms at 131k / 262k, and per-block trips leave
it unchanged (2.23 / 3.02). The segmented prep of every segment, the per-segment loop including its mask slices,
drops from 9.84 to 5.88 ms at 524k (4 segments) and from 19.88 to 9.67 ms at 1M (8 segments) with the batch.

Attribution:
- Pipe: -9 to -13% of every region. It barely depends on the input (uni 131k, where per-block trips change nothing:
  12.80 to 11.61 ms, -9.3%), so it is the floor.
- Per-block trips: the gain scales with block heterogeneity. It is 0 on a homogeneous selection, where every pair has
  the same count. On het it is -18 to -30% flat, and -37% / -49% at 524k / 1M, where the segment unions are very uneven.
- Seg batch: -6% at 524k and at 1M (about 1-1.2 ms per segment).

How heterogeneous real blocks are is not measured past 131k. #74's real-weight table only fixes the largest block,
about 1.25x the typical one, which sits between uni and het.

16-chip projection (`sim.replay`, AGENTX_UC_C32, `agentx-sticky`; #101's method on top of main, i.e. #74 pos 0.5 then
#117's ratio, the baseline being #117's 3619.8 tok/s/chip at seed 42). The steps the row-packed union serves on main
(C >= 65,536 and T >= 1024: 65k / 131k / 196k at T 2048 and 262k at T 1024, ~7,000 steps) get their post-#117
`dsa_ctx_extra` part scaled by r = (fused front + union new) / (fused front + union old). These are the flat het
regions above, with the #117 table's fused front; 196k takes the 131k ratio. Item 3 changed nothing here: on #126's base
every segmented chunk in this trace was T 512, which took the small-chunk row split and not `union_t` (issue #125;
main serves T 512 on `union_t` since #132, so the 393k-1M segmented steps now take all three levers).
The replay's tok/s/chip moves by +-4% from scheduling alone (seeds 42-44; e.g. pipe only: -3.0 / +0.9 / +0.4%), so the
table also gives the deterministic device time saved, as a share of the replicas' baseline wall.

| candidate (r per bucket) | tok/s/chip, seeds 42 / 43 / 44 | mean | device time saved |
|---|---|---|---|
| 1 pipe (0.90-0.91) | -3.0 / +0.9 / +0.4% | -0.6% | 0.43% |
| 2 block trips, het (0.75-0.85) | -1.5 / -1.4 / -0.5% | -1.1% | 0.88% |
| 1 + 2, het (0.70-0.79) | -1.9 / +2.8 / +2.1% | +1.0% | 1.13% |
| 1 + 2, uni (0.925 everywhere) | -4.3 / +2.5 / +0.5% | -0.4% | 0.34% |
| 1 + 2, het, absolute (11 layers x the measured ms saved per layer) | +0.1 / +6.9 / +1.7% | +2.9% | 2.67% |

The ratio form, #101's method, gives about +1% at most: the cost model's post-#74 / #117 DSA context term is only
about a quarter of the measured union region (at 131k: ~57 ms per step against 11 x 19.6 ms). The absolute form uses
the device numbers directly and gives +2.7% of device time, +2.9% mean tok/s/chip. Both are under the ~3% bar for
main. They were kept on under the union flag because they are bitwise and the kernel itself is 9-36% faster, and item 3
opt-in until the segmented `union_t` path was served (#125). On main, where it is (#132), all three are the served path.

Not measured / limits:
- No real selections past 131k and no real per-block heterogeneity (het / uni bound it).
- No engine prefill step, and no end-to-end run.
- row_tp > 1 on device (simulator only).
- A 0-trip (empty-block fast exit) loop: not tried, for the j21 hang risk. Paired trips >= 1 keep one padding tile per
  empty block.
- Cross-block prefetch (the next block's first tile behind the current block's last tile).
- The T 512 row split's PR #67 form (issue #125; served on `union_t` since #132).
- On main (the port): no device run yet. The startup self-tests `dsa_t512_union` (T 512 at 262,144 flat and 1,048,576
  segmented) and `dsa_union_t` (T 2048 x 196,608, T 1024 x 262,144, row_tp 8) run every served variant of the three
  levers against the CPU fp32 reference.

## Level 4's CP decode site at 2 rows per request (glm-agentx-uc-c64 plan 1; served on AGENTX_UC_C64_K1_PD_D only)

`dsa_cp_site_r2n2_nki.cp_site_cc_r2n2_tkg`: two consecutive 2-row requests form one 4-row group and run level 4's 4-row
program; only the score lane (each request's 2 rows against its own pooled keys) and the key-block row indices are new.
CPU evidence only: `cp_decode`'s o bitwise level 2's on 8 simulated ranks (24 x 262k ties, 16 x 262k deep, 24 x 786k deep /
ties, 24 x 262k and 16 x 786k equal, 24 x 384k ties, 24 x 1M deep).

Region-level perf-sim of the decode pool's verify iteration at level 4 (`bench/block_gate.py`, arms k3l4 / k1l4;
SIMULATED ms, static blocks on the critical core, loop bodies left out; use the differences only):

| B x C | k 3 | k 1 | k 1 - k 3 | per-block max | k 1 schedule |
|---|---|---|---|---|---|
| 24 x 786k | 39.35 | 36.00 | -3.35 | -3.33 | fly 3 |
| 24 x 262k | 38.10 | 34.28 | -3.82 | -3.90 | fly 4 |
| 16 x 786k | 33.72 | 30.58 | -3.14 | -2.61 | fly 4 |

The gain is the MTP region's: 1 draft pass instead of 3. Every region compiled without NCC codes or kernel spills.

The schedule of the other site buckets (`SCHED_N2_AT`), by the same rule (fly 3 only where it gains >= 0.2 ms in both
sums): k 1 with the XLA combine and plan 6's vocab-parallel LM head; ms per verify iteration, SIMULATED, critical core /
per-block max; XLA SB spills nc00/nc01 of the DKKK, DK and MTP regions. No NCC code and no kernel spill in any case.

| B x C | fly 4 | fly 3 | fly 3 - fly 4 | spills at fly 4 | at fly 3 | runs |
|---|---|---|---|---|---|---|
| 24 x 384k | 35.12 / 35.22 | 34.28 / 34.44 | -0.83 / -0.79 | 0/6, 0/2, 10/8 | none | fly 3 |
| 24 x 524k | 36.69 / 36.69 | 34.87 / 34.99 | -1.82 / -1.70 | 6/6, 3/3, 9/7 | none | fly 3 |
| 24 x 640k | 37.49 / 37.49 | 35.55 / 35.67 | -1.94 / -1.82 | 6/6, 3/3, 10/8 | none | fly 3 |
| 24 x 896k | 38.19 / 38.27 | 36.48 / 36.56 | -1.71 / -1.71 | 6/7, 7/7, 8/6 | none | fly 3 |
| 24 x 1M | 39.58 / 39.59 | 37.48 / 37.56 | -2.10 / -2.02 | 12/9, 8/12, 22/20 | none | fly 3 |
| 16 x 384k | 28.25 / 28.26 | 28.45 / 28.45 | +0.20 / +0.19 | none | none | fly 4 |
| 16 x 524k | 28.62 / 28.63 | 28.81 / 28.81 | +0.19 / +0.18 | 0/0, 0/0, 0/7 | none | fly 4 |
| 16 x 640k | 28.80 / 28.91 | 29.40 / 29.41 | +0.60 / +0.50 | 6/6, 6/6, 9/7 | none | fly 4 |
| 16 x 896k | 29.84 / 29.87 | 30.46 / 30.47 | +0.62 / +0.61 | 6/6, 6/6, 10/7 | none | fly 4 |
| 16 x 1M | 30.87 / 30.87 | 30.73 / 30.74 | -0.14 / -0.13 | 0/6, 0/7, 12/9 | none | fly 4 |

The NKI combine behind this site (AGENTX_UC_C64_K1_PD_D's `dsa_cp_combine_buckets`): a bucket runs the program when its
compile gate has no NCC code and no kernel spill and its perf-sim over the whole verify iteration is not slower than with
the XLA combine (the lead's rule for plans 1 and 11; equal XLA spills are not required). Every bucket passes. Program -
XLA, ms per verify iteration, SIMULATED (critical core / per-block max), each at its schedule above; the XLA spills are
equal everywhere but at 16 x 524k (MTP 9/7 against 0/7):

| C | 24 rows | 16 rows |
|---|---|---|
| 131k (level 0) | -0.24 / -0.24 | -0.15 / -0.19 |
| 262k | -1.11 / -1.12 | -0.45 / -0.32 |
| 384k | -0.92 / -0.99 | -0.66 / -0.53 |
| 524k | -0.86 / -0.90 | -0.64 / -0.51 |
| 640k | -1.02 / -0.99 | -0.53 / -0.59 |
| 786k | -0.79 / -0.78 | -0.61 / -0.60 |
| 896k | -0.79 / -0.80 | -0.77 / -0.80 |
| 1M | -1.03 / -1.03 | -0.70 / -0.70 |

Start-up self-test: `service/selftest_k1.py` (every served site shape against level 2, the combine's served forms against
the XLA ops, bit for bit; a served shape without a case stops the start).

## Level 4's CP decode site at 3 rows per request (glm-agentx-uc-c64 plan 14; served on AGENTX_UC_C64_K2_PD_D)

`dsa_cp_site_r2n3_nki.cp_site_cc_r2n3_tkg` (MTP k 2: 8 requests x 3 rows = 24 rows): a program's 12 rows are 4 requests:
three 4-row groups {aaab} {bbcc} {cddd}, which run level 4's 4-row program; only the score lane (each request's 3
rows against its own pooled keys) and the key-block row indices are new. The level-2 reference splits 24 rows as 12 + 12
(`cp_select_row_chunks`), so no request is cut. 24 rows only: 16 is no multiple of 3 and 12 is no multiple of the TP
group's 8 ranks, so fewer live seats run the 24-row iteration with dead rows.
CPU evidence only: o, the selection, keep, candidates and scores bitwise level 2's on 8 simulated ranks at every bucket
(`tests/test_dsa_cp_site_n3.py`: 24 x 262k ties / mixed / short / dead, 24 x 786k ties / mixed / dead / short / equal / deep,
24 x 524k ties / mixed / dead, 24 x 384k and 640k mixed, 24 x 896k ties, 24 x 1M mixed / ties).

Region-level perf-sim of the decode pool's verify iteration at level 4 with the vocab-parallel LM head
(`bench/block_gate.py`, arms k3l4 / k2l4; SIMULATED ms, static blocks on the critical core / per-block max, loop bodies
left out; use the differences only), each arm with the combine it is served with (k 3: XLA at 262k, NKI at the others):

| B x C | k 3 | k 2 | k 2 - k 3 |
|---|---|---|---|
| 24 x 786k | 38.37 / 38.45 | 36.81 / 36.92 | -1.56 / -1.53 |
| 24 x 524k | 38.20 / 38.26 | 35.70 / 35.88 | -2.50 / -2.39 |
| 24 x 262k | 37.11 / 37.31 | 34.05 / 34.23 | -3.06 / -3.09 |

At 24 x 786k the gain is the MTP region's (one draft pass fewer, -1.68). The NKI combine passes its gate at every bucket
(no NCC code, no kernel spill, not slower than the XLA combine). Program - XLA, ms per verify iteration, SIMULATED:

| C | 131k (level 0) | 262k | 384k | 524k | 640k | 786k | 896k | 1M |
|---|---|---|---|---|---|---|---|---|
| critical core | -0.26 | -0.91 | -1.09 | -0.99 | -1.11 | -1.08 | -0.92 | -1.01 |
| per-block max | -0.26 | -0.84 | -1.10 | -0.99 | -1.11 | -1.15 | -0.89 | -1.01 |

The schedule per bucket (`SCHED_N3_AT`: fly 3 only where it gains >= 0.2 ms in both sums), with the XLA combine; ms per
verify iteration, SIMULATED, critical core / per-block max:

| 24 rows x C | fly 4 | fly 3 | fly 3 - fly 4 | runs |
|---|---|---|---|---|
| 262k | 34.95 / 35.06 | 35.50 / 35.61 | +0.55 / +0.55 | fly 4 |
| 384k | 37.00 / 37.14 | 36.28 / 36.46 | -0.72 / -0.67 | fly 3 |
| 524k | 36.69 / 36.87 | 36.89 / 37.07 | +0.20 / +0.20 | fly 4 |
| 640k | 38.32 / 38.42 | 37.63 / 37.79 | -0.70 / -0.64 | fly 3 |
| 786k | 39.11 / 39.15 | 37.90 / 38.07 | -1.21 / -1.08 | fly 3 |
| 896k | 39.75 / 39.84 | 38.49 / 38.63 | -1.27 / -1.21 | fly 3 |
| 1M | 40.46 / 40.53 | 39.42 / 39.60 | -1.04 / -0.93 | fly 3 |

Start-up self-test: `service/selftest_k2.py`.
