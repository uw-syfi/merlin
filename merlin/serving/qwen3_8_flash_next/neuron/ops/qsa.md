# QSA (Qwen sparse attention) on Trainium2: `flashnext/neuron/ops/qsa.py`, `qsa_sharded.py`

QSA layers are every 4th layer (12 of 48). Each layer is gated GQA (24 Q / 2 KV heads, head dim 256, NeoX RoPE on
the first 64 channels, Gemma q/k norms, sigmoid output gate). A weight-free block indexer selects, per query row,
the top 512 compressed 4-token groups (2048 tokens) plus the open group's causal tail. The CPU oracle is
`flashnext/reference/ops/qsa.py` (`qsa_block` in `reference/model.py`).

- Tests: `flashnext/neuron/tests/test_qsa.py`, with the harness in `tests/qsa_harness.py`.
- Bench: `flashnext/neuron/bench/bench_qsa.py`; `summarize_qsa.py` merges and prints the tables.
- Probes: `bench/probe_qsa_{kernels,cache,mixer,attn_ctx}.py`.
- Logs: `logs/qsa/`. Bench rows are in `logs/bench/qsa.jsonl`.

## Which path serves which layout

| layout | QSA module | serving profile | cache per rank |
| --- | --- | --- | --- |
| unsharded (`EngineConfig.kv_shards = 1`) | `qsa.py` (this file's sections below) | A (DP8 x TP4, 8k / 1k, MTP-1) and B (DP4 x TP8) | the rank's whole KV head (replicated over its TP ranks) |
| sharded (`kv_shards = 4`, tp 8) | `qsa_sharded.py` ("Sharded QSA cache" below) | X (AgentX: DP4 x TP8, contexts to 262,144, MTP off) | 1/4 of a KV head: every token stored once per KV head |

Both paths share the projections, cache-write, compress and score ops of `qsa.py` and one exact top-k-by-counting
implementation (`kth_largest`, `prefix_count`, `tie_quota_mask`). The unsharded opt-ins of rounds 9 / 9b
(`qsa_prefill_attn="nki_masked"`, `qsa_select="nki_radix"`) need a whole KV head per rank, so `EngineConfig`
rejects them with `kv_shards > 1`; the sharded path takes `qsa_select` "nki" / "torch" and `qsa_prefill_attn`
"auto" (its NKI masked kernel) / "torch" (the kernel's torch reference).

## Ops and implementations (`IMPLS`)

All ops are static-shape and run inside one `runtime.compile` region. There is no `.item()` and no
data-dependent Python control flow. The only Python branches are on static shapes: the context bucket C, the
chunk T and the batch B.

| op | impls | notes |
| --- | --- | --- |
| `qsa_project` | torch | `q_proj` packs `[q_h \| gate_h]` per head. Gemma norm and RoPE are fp32 math, rounded to bf16 at op boundaries. cos/sin come from a host-built fp32 table (`make_rope_table`, bit-identical to the reference) gathered by position. |
| `indexer_project` | torch | 4×128 q (norm + RoPE) and the raw key (no norm). |
| `cache_write` | torch | `index_copy_` into the paged pools via flat slots. The write is in place on the graph input (aliased: "Mutated inputs" in the lite backend). It costs 0.19 ms wall and does not depend on pool size (2 MB to 128 MB pools, `probe_qsa_cache.py`). |
| `indexer_compress` (+ `indexer_compress_write`) | torch | Mean of 4 raw keys (fp32, then bf16), Gemma norm, RoPE at position 4j. The write covers every group that completes in the step. Prefill computes T/4+1 groups from the raw pool, so the open group can straddle chunk boundaries; decode computes one group. Incomplete or padded groups are written to the NULL block. |
| `indexer_scores` | torch (fp32 matmul), torch_bf16 | `sum_h relu(q_h·k)/sqrt(128)`. The fp32 version is the default because ranking is sensitive to rounding of the dot products; the bf16 version runs at the same speed (scores are not a bottleneck). |
| `indexer_select` | torch (`torch.topk`; above 16384 groups, an exact two-stage top-k), **nki** (`vllm_neuron.functional.topk`, the rotational NKI top-k kernel) | Returns `groups [B,Tq,513]` and `valid [B,Tq,2052]`. If C/4 ≤ 512, it skips the top-k: the selection is every visible group, i.e. the reference's dense-causal regime. Exact ties: the score is lowered by `col·1e-30`, so zero-ties break toward the lower group, as the reference's stable sort does. The **default** select impl for the mixers is nki. **nki_radix** (opt-in, `qsa_select="nki_radix"`): the exact radix-select kernel `qsa_decode_select_nki.qsa_topk_radix` for <= 64 query rows (decode), else nki; see "Round 9b" below. |
| `indexer_select_mask` | torch (counting: `kth_largest` + `tie_quota_mask`), nki (`qsa_select_nki`) | Round 9 (opt-in): the same selection as a group mask `[B, Tq, C/4]`, exact top-512, ties to the lower group. The torch form was a 31-pass int32 radix + cumsum; since the AgentX port it uses the counting primitives shared with `qsa_sharded.py` (identical set: `tests/test_qsa_select_exact.py`). |
| `qsa_sparse_attention` | torch_dense, torch_sparse, nki | See below. Round 9 adds `qsa_prefill_attn_masked` (nki: `qsa_prefill_nki`), prefill over the group mask. |
| `qsa_output` | torch | `o_proj(attn·sigmoid(gate))`; a row-parallel partial sum at tp>1. |
| `qsa_prefill` / `qsa_decode` | per attention impl | The whole mixer (project … o_proj, including the cache write, compress, scores and select) as **one region**. |
| `QSAMixer2` (`qsa_{prefill,decode}_{front,back}`) | per attention impl | The same mixer as **two regions**: front = project + write + compress + scores + select; back = attention + output. See the in-graph gather penalty below. |

### Attention impls

- **torch_dense**: masked dense attention over the whole gathered context. The mask (`_dense_mask`) is the
  `[Tq, C/4]` group mask, OR the open-group tail. The group mask is built without a scatter, as the exact
  contraction one-hot(idx // 64) × one-hot(idx % 64) over the 512 selected slots, count > 0
  (`_group_select_mask`, round 8 below). Logits and softmax are fp32; P@V is bf16. Prefill rows run in fixed
  chunks of `DENSE_ROW_CHUNK = 256` rows, so the fp32 logits stay small. It is correct, but its cost is
  O(context). It is skipped when the gathered K+V would exceed 6 GiB (e.g. decode B=256 at 128k) or when
  prefill T·C exceeds 2048·34816. It is the production prefill impl for 2048 < C ≤ 8192 (`prefill_attn_auto`,
  round 7 below): it reads the context once, where torch_sparse gathers the selection separately for every
  query row.
- **torch_sparse**: gathers the 513 selected groups (2052 token slots, each group 4 tokens × Hkv × 256 bf16,
  contiguous 4 KiB) for each query row, then runs the masked softmax over those slots. In the dense regime
  (C ≤ 2048) it is the dense path. It is the production prefill impl above C = 8192 and the decode impl.
- **nki**:
  - *Prefill, dense regime (C ≤ 2048)*: nkilib `attention_cte`, called directly. The vllm `flash_attention`
    wrapper caps head dim at 128 (`MAX_HEAD_DIM = 128`), but the kernel's own limit is `_MAX_HEAD_DIM = 512`.
    It is called with prefix caching: prior = gathered context, `prior_used_len` = chunk start, active =
    this chunk's k/v, causal, GQA folded natively (q batch 24, kv batch 2), q pre-scaled by 1/16 (exact).
  - *Decode (any regime) and prefill sparse regime*: nkilib `attention_tkg`, wrapped in a small `@nki.jit`
    kernel (`_qsa_attention_tkg`) that allocates the SBUF manager and loads q/k_active into the d-tiled SBUF
    layout `[128, 2·B·H]`. KV is flat (gathered): `k_prior [Bf,1,S,256]` with `tp_k_prior`, `strided_mm1=False`
    (required for d>128), and a precomputed uint8 mask `[S,Bf,H,1]`. GQA is folded as batch = rows×Hkv with
    q_head = 12. The kernel overwrites the last prior slot with the "active" token, so the last gathered slot
    is passed as active. The gathered set is the whole context in the dense regime, otherwise the 2052-slot
    selection padded to 2304 (s_prior per LNC program must be a multiple of 128).
  - `vllm_neuron.functional.attention.attention_decode` (the fused `attention_block_tkg`) is not used. It
    fuses its own QKV projection, RMSNorm (not Gemma 1+w) and full-width RoPE, and expects a per-head 3D block
    table for GQA. QSA's packed `[q|gate]` projection, partial rotary and sparse token set do not fit. The
    bare `attention_tkg` core is what fits.
  - `attention_segmented_cte` is not used either. The vllm wrapper routes head dim > 128 to its torch
    fallback (`_can_use_segmented_kernel`: "head_dim must fit in a single SBUF partition (128)"), and the kernel
    attends a contiguous prior, which is not a sparse set.

**Sparse-as-dense measurement.** The selected 2048(+3) tokens per row are passed to `attention_tkg` as a dense
gathered context. This works and is correct (rel err 1.5-2e-3 vs the reference attention on identical
selections). The cost is the gather, not the kernel (tables below).

### Round 7: prefill attention policy `prefill_attn_auto` (torch_dense for 2048 < C ≤ 8192)

Handoff evidence (`rounds/round7/HANDOFF.md`, `rounds/round7/handoff.json` `measurement_evidence`; retained round-6
code, real layer-3 weights). Above C = 2048 the previous auto rule chose torch_sparse, whose per-row gather of the
2052 selected K/V slots is about 1 GB per layer per rank at T=512. The QSA prefill back (attention + o_proj) was the
largest prefill component: 31.4% (A) and 43.6% (B) of prefill-step device time.

- **Policy**: `prefill_attn_auto(context_tokens)` (end of `qsa.py`) returns nki for C ≤ 2048, torch_dense for
  2048 < C ≤ 8192 and torch_sparse above. `program.py` resolves `qsa_prefill_attn="auto"` through it with the
  context-bucket tokens (`block_table` entries × `BLOCK_SIZE`); the MTP draft layer uses the same builder. C is a
  static shape, so the branch is Python on a shape (no tensor predicate, no host read). The impl bodies are unchanged.
- **kbench** (production `qsa_prefill_back` region, one core, canonical shapes; device ms; rel err vs CPU FP32):

  | shape | torch_sparse (before) | torch_dense | nki | dense rel err | sparse rel err |
  |---|---|---|---|---|---|
  | A T=512 tp4 C=4096 | 8.22 | **3.48** | 12.19 | 3.04e-3 | 3.54e-3 |
  | A T=512 tp4 C=8192 | 8.16 | **4.11** | 11.95 | 3.06e-3 | 3.56e-3 |
  | B T=1024 tp8 C=4096 | 15.66 | **6.53** | 20.93 | 3.04e-3 | 3.54e-3 |
  | B T=1024 tp8 C=8192 | 15.61 | **7.61** | 20.85 | 3.07e-3 | 3.57e-3 |
  | C=2048 (A / B) | 0.33 / 0.39 (dense path) | 0.33 / 0.38 | **0.22 / 0.21** (kept) | 3.02e-3 | 3.02e-3 |

- **dbench** (whole engine prefill step, block granularity, `--impl qsa_prefill_attn=torch_dense` vs auto):
  A T=512 C=8192 371.8 → 284.0 ms wall (device 369.3 → 281.4, −24%); B T=1024 C=8192 515.0 → 349.0 ms wall
  (device 510.9 → 344.3, −33%). Decode steps do not use this policy.
- **Numeric policy** (`handoff.json` `numeric_policy`): numerically preserving within the pre-existing QSA operator
  tolerance (`tests/test_qsa.py` TOL_OP = 2e-2, TOL_E2E = 5e-2). C = 4096 / 8192 are **not** bitwise identical to
  round 6: torch_dense attends the same set (`_dense_mask`) with fp32 logits/softmax and bf16 P@V, but accumulates
  in a different order (3.8e-3 rel vs torch_sparse). The unchanged buckets (C = 2048 nki, C = 16384 torch_sparse),
  decode and MoE are **bitwise** identical. No new tolerance. Gate: the protected QSA seam (`seam/seam_qsa.py`,
  10 cases) holds the changed cases to 2e-2 aggregate / 5e-2 per row and the unchanged ones to the retained outputs.

### Round 8: scatter-free exact selection mask and 256-row chunks for torch_dense (C = 4096 / 8192)

Handoff evidence (`rounds/round8/HANDOFF.md`, `rounds/round8/handoff.json` `measurement_evidence`; retained round-7
code 09bef60, real layer-3 weights). In the Tick 8 device profile of an A prefill step (rank 0, 275.5 ms), the QSA
prefill back took 58 ms of the 201 ms busy timeline. The scatter that built the group mask into a `[B, Tq, NG+1]` bool
tensor took 33 ms of that, and the masked fill / token mask another 11 ms. The fp32 logits of one 512-row chunk at
C = 8192 (`[6, 512, 8192]`, 100 MB per QSA layer) spilled to HBM.

- **Mask**: `_dense_mask` keeps its signature, its early return and every other line. Only the group-selection line
  changes: it calls `_group_select_mask(idx, NG)` (end of `qsa.py`).
  - With L = 64 and H = (NG + 64) // 64, `oh_hi` = one-hot(idx // 64) over H and `oh_lo` = one-hot(idx % 64) over L
    are bf16 0/1. `einsum("btkh,btkl->bthl")` counts each group g = h·64 + l over the 512 selected slots, and
    `counts.reshape(B, Tq, H·L)[..., :NG] > 0` is the group mask.
  - Every count is a non-negative integer, so `> 0` is exact for any accumulation order or output dtype.
  - The invalid-slot sentinel idx = NG counts only into column NG, which is dropped, as the scatter's extra
    column was.
  - Widths: C = 4096 gives H = 17 (1088 columns); C = 8192 gives H = 33 (2112).
  - No scatter, index_put or gather. The mask is **bitwise** identical.
- **Row chunks**: `attn_torch_dense` processes prefill query rows in fixed chunks of `DENSE_ROW_CHUNK = 256`
  (`ch = min(Tq, DENSE_ROW_CHUNK)`). Before, `_row_chunk(Tq, Hq * C * 4 * 3)` gave one 512- or 1024-row chunk at
  the canonical shapes. The mask is still built once and sliced per chunk, and the per-chunk math is unchanged.
  T = 512 runs 2 chunks; T = 1024 runs 4.
- **kbench** (production `qsa_prefill_back` region, one core; device ms; rel err vs CPU FP32 of the same selected-set
  attention; `tick8/kqsamask*.json`):

  | shape (one core) | production (scatter mask, 1 GB row budget) | round 8 (one-hot mask + 256-row chunks) | change | rel err vs FP32 (prod / round 8) |
  |---|---|---|---|---|
  | A T=512 tp4 C=8192 | 4.11 | **2.18** | −47% | 3.06e-3 / 3.56e-3 |
  | A T=512 tp4 C=4096 | 3.48 | **1.49** | −57% | 3.04e-3 / 3.54e-3 |
  | B T=1024 tp8 C=8192 | 7.61 | **3.48** | −54% | 3.07e-3 / 3.57e-3 |
  | B T=1024 tp8 C=4096 | 6.52 | **2.50** | −62% | 3.04e-3 / 3.54e-3 |

  - The mask alone: 3.23 → 1.40 ms (A C=8192) and 6.36 → 2.95 ms (B C=8192).
  - The sweep (`kqsamask3.json`) covered 64/128/256/512-row chunks, with the mask built once or per chunk. 256 rows
    with the mask built once is best, or within 2% of best, at every shape.
  - Row chunking alone (scatter mask) is not faster, and 16-row chunks are much slower.
- **Expected effect** (`handoff.json` `expected_effect`): about −20 to −25 ms per A prefill-containing step at
  C ≥ 4096, and −45 to −50 ms per B 1024-token chunk at C ≥ 4096. Decode-only steps are unchanged.
- **Numeric policy** (`handoff.json` `numeric_policy`):
  - The attended token set is exact: the mask is bitwise identical.
  - Attention values stay within the pre-existing QSA operator tolerance (`tests/test_qsa.py` TOL_OP = 2e-2,
    TOL_E2E = 5e-2).
  - The chunked outputs at C = 4096 / 8192 are **not** bitwise identical to round 7, because the compiled
    accumulation order differs. Their rel diff is ~3.8e-3, and their rel err vs FP32 is 3.5-3.6e-3 (3.0-3.1e-3
    before).
  - The unchanged buckets (C = 2048 nki, C = 16384 torch_sparse), decode and MoE are **bitwise** identical. There
    is no new tolerance.
  - Gate: the protected QSA seam (`seam/seam_qsa.py`, round-8 version, 16 cases) runs `_dense_mask` on the
    NeuronCore. It must equal a frozen copy of the round-7 scatter mask bitwise for every masked-dense case and for
    6 mask-only cases (other seeds and shapes, an all-invalid selection, an early-position chunk).
- **Compile-cache hygiene**: the persistent NEFF cache key embeds source line metadata, so a line shift recompiles
  every graph that contains later `qsa.py` code (every block region).
  - The two changed lines are edited in place, and `DENSE_ROW_CHUNK` and `_group_select_mask` are appended at the
    end of `qsa.py`. No other line moves.
  - Only the masked-dense prefill regions recompile: C = 4096 / 8192, including the MTP prefill at those buckets.
  - These keep their cache entries: decode (torch_sparse; at C ≤ 2048 its dense path has Tq = 1, returns before
    the chunk loop, and `_dense_mask` takes its early return), C = 2048 prefill (nki) and C = 16384 prefill
    (torch_sparse).
  - Later edits should follow the same rule: change lines in place and append new code at the end.

### Round 9: masked prefill (group-mask front + NKI masked flash attention back), opt-in

Engine impl `qsa_prefill_attn="nki_masked"` (opt-in; the default stays `"auto"`). It applies to prefill chunks
with 2048 < C ≤ 8192, T a multiple of 256 and one KV head per rank (tp ≥ 2) (`qsa.masked_prefill_ok`); every
other chunk runs the `"auto"` path. T must be a multiple of 256 because the select kernel splits 128-row tiles over
its 2 LNC2 programs and asserts it. Profile A's T = 128 prefill bucket, which warmup compiles at C = 4096 and 8192,
therefore keeps the default path. `program.py` calls `qsa.prefill_front_fn` / `prefill_back_fn`, which return the
unchanged `qsa_prefill_front` / `qsa_prefill_back` unless the rule holds (static on shapes).

- **Front** (`qsa_prefill_front_masked`): the same projections, cache writes, compress and fp32 scores, then the
  selection as a **group mask** `[1, T, C/4]` bf16 instead of group ids. No top-k:
  - `qsa_select_nki.qsa_select_mask` (one NKI kernel, `select_impl="nki"`, the engine's `qsa_select` default)
    finds the exact 512th-largest value per row by radix select on the fp32 order key (a sign pass + 31 binary
    passes; each pass one fused compare + count per 128-row tile), then keeps everything above it plus the first
    `512 - #above` exact ties in group order. It is glmflash `dsa_prefill_front_long_nki`'s phase 2 with one row
    per partition. `indexer_select_mask` is the same algorithm in torch (`select_impl="torch"`; the CPU reference).
  - The values are `_select`'s: `score - col·1e-30` for visible groups (-0.0 → +0.0), -inf for the rest. Rows with
    ≤ 512 visible groups keep all of them.
  - The `groups` / `valid` slots of the region boundary carry the mask and `aux [T, 4]` (nvis, (pos+1) % 4).
- **Back** (`qsa_prefill_back_masked` → `qsa_prefill_nki.qsa_prefill_attn_masked`): glmflash's DSA scan kernel
  (`dsa_prefill_long_nki`, scan form) with QSA's operands. Per 128-row block one `fori_loop` over 2048-key
  superblocks up to the block's last row (`trips`: a chunk early in its bucket does not scan the empty tail); per
  superblock K / V by scalar-offset HWDGE reads of the gathered context, K^T by TensorE transposes, the token bias
  (selected group ×4, or the open group's tail) from the mask, and per head (6 at tp4) logits in fp32 PSUM,
  bias + max, exp with the fused row sum, P^T, P @ V into an fp32 accumulator with online-softmax rescaling.
  P is bf16, as in torch_dense. No [Hq, T, C] fp32 logits in HBM, no one-hot mask.
- **Exactness of the selected set.** The mask is the set of `_select`'s group ids whenever the top-512 boundary has
  no exact non-zero fp32 tie. At such a tie the mask keeps the lower group (the reference's stable sort), while
  the NKI rotational top-k (today's default) and `torch.topk` give no order: on crafted ties (`tests/
  test_qsa_masked.py::_scores`, 11 equal non-zero scores straddling the boundary) the rotational top-k differed from
  the reference set in 2 of 512 rows at C = 8192, the mask in none. Zero ties are ordered by the `col·1e-30`
  lowering in both. On every random-weight case (no exact ties) the device mask equals the default selection
  bitwise.
- **Region A/B** (device, one LNC2 core, profile-A rank shapes: T = 512, tp4 = 6 Q / 1 KV head, random weights and
  caches, the production front / back regions; median device ms of 20 runs, 3 interleaved rounds, spread ≤ 0.005 ms;
  `bench` scratch `ab_qsa.py`; y rel err vs the fp32 attention of the default's own selection, o_proj included):

  | bucket, chunk start | front default → masked (torch radix / **NKI select**) | back default → masked | front + back saved | y rel err default / masked (row max) | mask == default selection |
  |---|---|---|---|---|---|
  | C = 4096, 3584 | 1.589 → 0.893 / **0.807** | 1.524 → **0.375** | 1.93 | 3.29e-3 / 3.26e-3 (3.6e-3 / 3.5e-3) | yes (bitwise) |
  | C = 8192, 7680 (4 superblocks) | 1.925 → 1.197 / **0.950** | 2.238 → **0.623** | 2.59 | 3.31e-3 / 3.28e-3 (3.5e-3 / 3.5e-3) | yes |
  | C = 8192, 4096 (3 superblocks) | 1.929 → 1.197 / **0.950** | 2.240 → **0.505** | 2.71 | 3.31e-3 / 3.27e-3 (3.6e-3 / 3.6e-3) | yes |

  Sub-ops (C = 8192, 7680): fp32 scores 0.32, select = NKI top-k 1.29 → torch radix 0.57 (NKI select: ~0.32 by
  difference); back = K / V gather 0.04 + kernel 0.52 + o_proj; the kernel is TensorE-bound (per superblock and
  head 10k PE columns: logits 4k, P^T 2k, P @ V 4k).
- **Engine step A/B** (device, one core, profile-A engine config with layers 0-7 = 2 QSA layers (3, 7) + the MTP
  layer, random weights, block granularity, one prefill chunk T = 512 at the end of its bucket; device ms per step,
  median of 20; arms in separate processes, interleaved off / nki / off / nki; off = the default `"auto"`, nki =
  the masked path, now `qsa_prefill_attn="nki_masked"`):

  | step | off (r1 / r2) | nki (r1 / r2) | saved | per QSA layer |
  |---|---|---|---|---|
  | prefill C = 4096 | 41.794 / 41.791 | 37.311 / 37.315 | 4.48 | 2.24 |
  | MTP prefill C = 4096 | 7.176 / 7.177 | 5.065 / 5.063 | 2.11 | 2.11 |
  | prefill C = 8192 | 45.503 / 45.516 | 38.160 / 38.167 | 7.35 | 3.67 |
  | MTP prefill C = 8192 | 9.023 / 9.021 | 5.449 / 5.451 | 3.57 | 3.57 |

  The engine saves more than the standalone regions (2.24 vs 1.93 ms per layer at 4k, 3.67 vs 2.59 at 8k): in the
  block regions the default's front / back share a NEFF with the GDN / MoE layers, where the dense back's 100 MB
  fp32 logits and the one-hot mask cost more than alone. (The harness's step outputs are not reproducible across
  processes even for the default arm, rel 1.3 off vs off, so the step A/B is timing only; parity is from the region
  checks above and `tests/test_qsa_masked_device.py`.)
- **Projection** (qwen_ctx convention: prefill step ~225 ms, 25% of device time; 12 QSA layers + MTP per step): an
  8k prompt's 16 chunks are 4 at C = 2048 (unchanged), 4 at 4096 (12 x 2.24 + 2.11 = 29.0 ms saved) and 8 at 8192
  (12 x 3.67 + 3.57 = 47.6 ms, measured at the bucket's end; chunks earlier in the bucket run fewer superblocks).
  Average 31.1 ms per prefill step: 1 / (1 - 0.25 x 31.1 / 225) - 1 = **+3.6%** projected tok/s (+5.6% if every
  prefill step were a C = 8192 chunk). Decode is unchanged.
- **Tests**: `tests/test_qsa_masked.py` (CPU + NKI simulator: select == `_select` without non-zero ties, == the
  reference with ties; both kernels simulated at LNC2; engine dispatch), `tests/test_qsa_masked_device.py` (device
  parity at C = 4096 / 8192 and the select kernel on crafted ties).

### Round 9b: decode radix select (`qsa_select="nki_radix"`, opt-in): exact top-512 for the decode front

The same radix idea as round 9's prefill mask select (`qsa_select_nki.qsa_select_mask`), laid out for a handful of
decode rows and returning group ids instead of a mask (separate kernel: `ops/qsa_decode_select_nki.py`). The code
is appended at the end of `qsa.py` (compile-cache hygiene above); `qsa_prefill_front_masked` treats `"nki_radix"`
as `"nki"`, so the two opt-ins combine.

**Why the default select is slow at decode.** At profile A (8 query rows = B4 x L2, C = 16384, so NG = 4096
groups per row, 512 kept) the select region is 0.280 ms of the 0.440 ms decode front. The rotational NKI top-k
(`vllm_neuron.functional.topk`) extracts 8 values per `max8` + `match_replace` round, so 512 of 4096 is 64
dependent rounds over 8 partitions (one row per partition, 4096 elements each).

**Kernel** (`ops/qsa_decode_select_nki.py`, `qsa_topk_radix`, wrapped as `qsa._RADIX`): rows on 16 partitions each
(8 rows per 128-partition tile), the k-th largest value t found by an MSB-first binary search on the fp32 bit
pattern's order-preserving key (32 rounds of one fp32 compare-and-count over [128, NG/16] + a block-ones matmul
for the row total), then mask = (x > t) + the first (k - count(x > t)) ties x == t in column order, then a GpSimd
`nisa.topk` over the 0/1 mask (exactly k ones) to turn the mask into ids. Full description in the module docstring.

- **Exactness**: the selected SET equals a stable descending sort's top-512 (ties -> lower group ids, the
  reference's rule) for any finite fp32 input, including exact ties across the threshold, rows with < 512
  visible groups (the -1e30 tail) and negative values. The `groups` slot order differs from the rotational
  kernel's (it is unspecified in both); `valid`, the open group and the token tail are unchanged. Every attention
  impl is order-free over the selected slots (softmax over the gathered set), so attention outputs agree to fp
  rounding of the summation order.
- **Envelope**: `_radix_ok`: k = 512, NG / 16 a power of 2 (C = 4k ... 128k buckets), <= 64 query rows
  (`RADIX_MAX_ROWS`); otherwise (prefill chunks) the default rotational kernel runs.
- **Device** (one LNC2 core, profile-A shapes, random-weight indexer scores; interleaved A/B, 3 rounds x 30 iters,
  medians identical to 0.1 us across rounds; `dm/qsa_ab.py`):

| region | nki (default) | nki_radix | parity |
| --- | --- | --- | --- |
| select only (`indexer_select_*`) | 0.2801 ms | 0.0934 ms | 8/8 rows = CPU stable-sort reference (both) |
| decode front (`qsa_decode_front`) | 0.4398 ms | 0.2577 ms | q / gate bitwise equal; selected sets equal 8/8 rows; open group + tail equal |

  Standalone kernel (neuron-bench, real inputs): 56 us at 8 x 4096, 81 us at 8 x 8192 (8 x 4096 profile: ~9 us
  launch + input DMA, 32 rounds x 1.2 us, 2.2 us `nisa.topk`, ~3 us tail). Compaction with
  `nisa.nonzero_with_count` instead (ascending ids) costs 21.8 us of GpSimd + an HBM round trip: 97 us total.
- **Engine level** (profile-A 8-layer slice 0-7 = QSA layers 3 and 7, random weights, `run_ab.py`, interleaved, 3
  rounds x 20 iters, device ms per forward; spread across rounds <= 0.03 ms):

| forward | granularity | nki | nki_radix | delta |
| --- | --- | --- | --- | --- |
| decode (L=2), 8 layers | op | 10.80 | 10.45 | -0.36 (2 QSA fronts) |
| decode (L=2), 8 layers | block | 8.577 | 8.190 | -0.387 (2 QSA fronts) |
| MTP decode | op | 2.394 | 2.212 | -0.182 |
| MTP decode | block | 2.052 | 1.879 | -0.173 |

  Engine parity (op granularity, pools restored before each variant): next_ids and MTP ids identical; final
  hidden stream max |diff| 0.0156 (1 bf16 ulp), rel_l2 3.1e-3 (attention summation order over the reordered
  slots). Ids also repeat bitwise after the interleaved timing runs (target + MTP NEFFs alternating, both
  variants). The engine startup self-test (`qsa.radix_self_test`, 64 rows x the widest decode bucket, ties and
  short rows; `Engine.__init__` when `qsa_select="nki_radix"`) passed in 3 s.
  Re-run on top of round 9 (three random-weight draws, one per process): ids equal in two draws (hidden rel_l2
  1.6e-4 / 3.1e-3); in the third one of the 8 next-token positions flipped (hidden max |diff| 0.023, rel_l2 4.6e-3)
  with MTP ids equal. `torch` and `nki` select are bitwise equal to each other (both emit slots in score order);
  nki_radix keeps the same set (region check 8/8) in a different slot order, so attention sums in a different order.
  Random-weight logits have tiny margins; this was not checked against a real checkpoint.
  Per 48-layer step (12 QSA fronts + 1 MTP front, block): ~0.19 x 12 + 0.17 = 2.5 ms of the ~73 ms decode step;
  projected +2.6 % tok/s with the profile-A convention (decode only; prefill unchanged).
- **Risk**: `nisa.topk` is a GpSimd library op. vllm-neuron disables its own GpSimd top-k for a draft model at
  LNC=2 on trn3 (runtime overwrote device memory after draft executions). The engine A/B above re-checks
  target / MTP ids after many interleaved executions; keep the startup self-test on when enabling.

## Paged KV cache

The cache has four pools per layer and rank. They share one block table per request.

| pool | shape | content |
| --- | --- | --- |
| `k`, `v` | `[num_blocks, 32, Hkv_rank, 256]` bf16 | post norm/RoPE K, and V |
| `raw` | `[num_blocks, 32, 128]` | indexer raw keys |
| `comp` | `[num_blocks, 8, 128]` | compressed keys; group g lives in the block holding tokens 4g..4g+3 |

- **BLOCK_SIZE = 32** (as in vllm-neuron).
  - A block-granular context gather (dense paths, `comp` reads) moves 32 KiB DMA rows (32 × 2 × 256 × 2 B).
  - 32 % 4 == 0, so a compressed group never straddles blocks.
  - Internal fragmentation is ≤ 31 tokens per request.
  - The sparse gather works at group granularity (4 KiB rows at tp1), so it is independent of the block size.
- **Block 0 is the NULL block.** Padded block-table entries point to it, and so do invalid writes: padding
  tokens (`pos >= seq_end`), incomplete groups, and padding requests whose block table is all NULL.
- **Writes** go through slot mapping, computed on device from the block table and positions; there are no
  host slot tensors. **Reads** use block tables: a block gather for the dense context and `comp`, and a group
  gather for the sparse selection.
- **Prefill** = one request chunk of T (bucketed) tokens with prior context; `seq_end` masks the padding rows.
  **Decode** = B requests, one token each, with per-request positions and block tables padded to the context
  bucket.

## Tensor parallel (`shard_qsa_weights`, `qsa_rank_layout`)

Q heads are split; each rank holds the KV head(s) its Q heads use (head h uses KV head h // 12). o_proj is
row-parallel, so the caller must **all-reduce (sum)** the `[N, 2560]` output.

| tp | Q heads / rank | KV heads / rank | KV replication | KV cache / rank |
| --- | --- | --- | --- | --- |
| 1 | 24 (0-23) | 2 | 1x | `[nb,32,2,256]` |
| 2 | 12 (12r..12r+11) | 1 (r) | 1x | `[nb,32,1,256]` |
| 4 | 6 | 1 (r//2) | 2x | `[nb,32,1,256]` |
| 8 | 3 | 1 (r//4) | 4x | `[nb,32,1,256]` |
| 16 | 24/16 is not an integer | - | - | - |

- **tp=16.** `qsa_rank_layout` raises an error unless `pad_heads=True`. Padding gives 32 heads, 2 per rank:
  ranks 0-11 hold the real heads, ranks 12-15 hold zero heads (zero q_proj rows and o_proj columns). That makes
  25% of the QSA compute idle, and the KV cache is replicated 8x. **Recommendation:** run QSA layers as
  attention-DP 2 × tp8. Each DP group serves half of the decode batch / prefill requests with the tp8 layout;
  this avoids the dead heads and halves the per-rank KV replication.
- **Indexer: replicated on every rank.**
  - It has one key head and 4 query heads, and its weights total 3.3 MB.
  - Sharding its 4 heads would need an all-reduce of the partial relu-sums `[T, C/4]` fp32 before the top-k
    (64 MB for a T=2048, 32k prefill; the scores op itself is 1-3 ms).
  - Replication gives every rank an identical selection with no collective. The `raw`/`comp` pools
    (256 + 64 B per token) are replicated too.
- Tested: the shards run on device and the outputs are summed on CPU, which matches the tp1 reference
  (table below).

## Sharded QSA cache (`qsa_sharded.py`, `kv_shards = 4`, profile X)

At tp 8 every TP rank of the unsharded layout stores its KV head's whole cache (4x replication), which caps a DP
group's context at what one rank holds. The sharded layout stores each token's k / v once per KV head: TP rank r
holds KV head r // 4 as shard s = r % 4, and logical block j of a request (tokens 32j .. 32j + 31) lives only on
shard j % 4 (global block id = 4 * local + shard; local block tables of C / 128 entries; host allocator with one
free list per shard and refcounted blocks, `engine/state.py`). The replicated indexer's raw / compressed keys live
on the same owners. Profile X: 8,193 local blocks per rank (3.94 GiB of QSA pools over 12 layers) hold 1,048,576
tokens per DP group. Writes are owner-only (a non-owner writes the NULL block), and a block shared by a prefix-cache
hit is never written (`Alloc.assert_writable`).

**Exact selection.** The indexer scores of a rank cover its C / 16 local groups (unchanged formula; masked value =
score - gid * 1e-30 for visible groups). A global top-512 group has fewer than 512 larger values overall, so it is in
its own shard's local top-512: each rank takes its exact local top-512 with values (NKI top-k), the KV head's 4
ranks all-gather (value, gid), and `count_threshold` finds by exact counting over the 2,048 candidates the 512th
value thr and G*, the need-th smallest tied gid (exact fp32 ties at thr go to the lowest gids: the reference's
stable sort). Every step is a compare-and-count on exact fp32 integers, identical on the 4 ranks.

- Prefill: a group mask over the rank's local groups, `(masked > thr) | (tied & prefix_count(tied) <= quota_s)`.
  `select_split` runs the top-k / gather / threshold on half the rows per KV head (ranks (h, s) and (1 - h, s) hold
  the same keys) and exchanges per-row (thr, on, quota) over the TP group; `select_count` (no split) at T = 128 /
  512 x C = 262,144, where the split cost more (`SPLIT_OFF`). On device (`qsa_select` "nki") the front
  materialises the scores before the selection (`gdn.fusion_barrier`: fused, the T = 2,048 x 262,144 front compiled
  to a 1,176 ms program, 18.6 ms with the copy) and emits the masked kernel's group bias directly
  (`group_bias_nki`, `qsa_sharded_mask_nki.py`: the mask formula's tie scan, the open group and the 0 / 2^22 bias in
  one pass, bit-identical to `group_bias(_mask_from(...))`; 1.8 vs 7.5 ms at T = 2,048 x 262,144, and the back no
  longer builds the bias: its prep 4.2 -> 0.65 ms). The engine self-tests the kernel at startup.
- Decode: group ids + token flags in `qsa.py`'s format. `select_count3` (B = 1, radix-16 counting
  `count_threshold_r16`); `select_count4` (B = 4 / 8: int32 index math, int32-index NKI top-k and the counting
  threshold as one NKI kernel, `qsa_sharded_count_nki.py`). All counting forms return the same bits. Larger decode
  batches: "Sharded QSA decode kernels" below.
- Ties: if one shard holds >= 512 groups >= thr its local top-512 boundary cuts the tie and the NKI top-k's order
  among equal values decides which of its tied groups are candidates; the count stays exactly 512. Otherwise the
  selection equals the reference's stable order (`tests/test_qsa_sharded.py`, forced ties under three top-k orders).
- Dense regime (C <= 2,048): no selection, causal attention over own tokens.

**Attention.** The back all-gathers q over the KV head (12 Q heads); each rank computes fp32 softmax partials
(max m, sum l, unnormalised o, p rounded to bf16 before P.V) over its own selected tokens; the LSE merge
all-gathers m and reduce-scatters [o | l] in fp32 so each rank receives its own 3 heads, then the unchanged gate +
o_proj. Sparse prefill runs masked attention over all own tokens (C / 4) as one NKI kernel per layer
(`qsa_sharded_masked_nki.py`: 128-row tiles, 2,048-key tiles, heads software-pipelined, a runtime trip count that
skips key tiles past the row tile's last position); `attention_masked` is its torch reference
(`qsa_prefill_attn="torch"`). Dense prefill and decode use `attention` (gathered selected slots). Only the order of
the softmax reduction differs from the unsharded path: per-rank y is within BF16 tolerance of `qsa_prefill` /
`qsa_decode`, with identical selections.

### Sharded QSA decode kernels (decode batches of 16 .. 64 rows per KV head)

The ported sharded decode (select "nki") is built for B = 1 / 4 / 8: at other B it runs `select_count3` (the
rotational NKI top-k with int64 index math, the torch bisection count), torch scores over the gathered fp32 context
and torch attention over the 513 gathered groups. Three opt-in pieces replace it for larger decode batches:

- **select "radix"** (`decode_selection(B, "radix")`): `select_count4` with the radix select kernel's values entry
  (`qsa_decode_select_nki.qsa_topk512v`: `qsa_topk512`'s exact SET with lower-id ties, <= 64 rows, plus the values
  x[r, id] gathered bit-exactly in the kernel: the ids spread over the row's 16 partitions by bf16 digit matmuls, a
  GpSimd `nc_n_gather` inside each partition, the owner partition's fp32 pattern moved as 4 bf16-exact bytes by an
  indicator matmul; the `torch.gather` it replaces cost 0.06 ms at 16 rows and 0.39 ms at 64, j70) and the
  NKI counting threshold for B > 1 (`count_threshold_nki`, now in launches of <= 32 rows: the kernel's bf16 partial
  counts are exact up to 256 per partition, i.e. 32 rows; `count_threshold_r16` at B = 1). The same counting math:
  identical selected sets.
- **scores "nki"** (`decode_front(..., scores_impl="nki")` -> `decode_masked_nki` -> `select_masked4`):
  `qsa_sharded_decode_nki.qsa_decode_scores` returns the masked values `_mask4` builds (score - gid * 1e-30 if
  visible else -1e30) straight from the comp pool: per (row, 128-block chunk) one SWDGE gather of 128 block rows,
  8 bit-exact TensorE transposes, 8 single-pass bf16 matmuls into the row's fp32 PSUM tile, the relu / head-sum /
  scale / tie / mask epilogue in separate fp32 VectorE ops (torch's rounding steps). Only the fp32 summation order of
  the 128-term dots differs from torch: values within `scores_tolerance` (2^-20 sum |q| . |k| / sqrt(128)), the
  -1e30 mask identical; the selection runs exactly on the kernel's values.
- **attn "nki"** (`decode_back(..., attn_impl="nki")` -> `attention_nki` -> `decode_partials_nki`):
  `qsa_sharded_decode_nki.qsa_decode_attn(q12, k_pool, v_pool, lbt, groups, vmask)`, glm5_flash's device-proven
  `dsa_decode_nki` K1 design with separate k / v pools: the rank's (m, l, o) over its 512 candidate slots (selected
  ones unmasked) + the open group's tail, then the unchanged LSE merge. It takes the selection as it leaves
  `select_masked4` (local block tables, the 513 local group ids, the token validity as a 0 / 1 bf16 mask) and builds
  the group rows (`group_slots` + clamp: a GpSimd `nc_n_gather` of the block ids) and their slot-major layout (bf16
  TensorE transposes of three 8-bit digits, exact) in the kernel. The first version took prebuilt [128, B * 4] row ids
  and a [128, B * 5] bias: building them with torch in the graph (the block-table gather, a permuted int32 copy,
  strided bool slices, a cat) cost 0.75 ms per call at B = 16, six times the kernel (j70: the kernel alone 0.124 ms,
  with only q12 built in the graph 0.132, with only `orow` built 0.71).

Both kernels run on the LNC2 grid, rows split over the 2 programs; `decode_kernel_rows` pads a launch to an even
count with <= 4 or a multiple of 4 rows per program (copies of row 0, dropped), and B > 64 runs several launches.
`decode_self_test(device, n_local, rows, cache=None)` checks all three on the device at startup on fixed inputs
(exact score ties, rows with < / = / > 512 visible groups, position 0, a row with no key on the rank, a row with all
512 candidates on the rank, block ids up to the pool's last, past 2^16 group rows when it has more than 8,192 blocks;
the radix values bit for bit; attention at all rows and at 3 / 1 rows per program) and raises with both sides on a
mismatch. Compiled regions keep their inputs alive for the process's life (plan 7 j88: a 629 MB self-test temporary
stayed allocated), so the test's only large device tensors are the k / v / comp pools: the engine passes one QSA
layer's own, still empty pools (`cache`; the test runs at the engine's pool shape and zeroes them again after),
`_fill_pools` writes their contents on the device (`cache_write` of in-graph integer hashes, 8,192 rows per launch,
a wait every 16 launches: NRT queues at most 63 executions, j98 failed with "Execution Queue Full" without them),
the pools are read back and every reference (masked scores, CPU top-k and counting, attention partials) runs on the
host. Without `cache` it allocates pools of its own (standalone bench).

Device lessons: the MLIR verifier (not the CPU simulator) requires a bit op (`bitwise_*`, shifts) to write its
source's dtype (j78: `tensor_scalar(dst=uint32, data=int32, op0=bitwise_and)` failed to compile); the kernels compute
in int32 and pass `.view(nl.uint32)` where an instruction needs uint32 (`nc_n_gather` indices). PSUM: one
accumulation group per 2 KiB bank (a whole-bank tile with explicit flags); single-pass matmuls and transposes share
tiles.

Timing (j86; `bench/bench_qsa_sharded_decode.py`, per rank and layer, device ms from the NRT system trace,
`runtime.device_bench`, one LNC2 core; TP8, kv_shards 4, profile X pools, B rows per KV head; ported = select "nki"
+ torch scores + torch attention, new = select "radix" + scores "nki" + attn "nki"; the self-test passed first at
64 rows x 200k: scores and radix values bitwise, selected sets equal, attention rel-L2 8e-8):

| B | ctx | front ported | front new | back ported | back new | front + back ported | front + back new | speedup |
|---|---|---|---|---|---|---|---|---|
| 16 | 16k | 0.623 | 0.361 | 0.646 | 0.178 | 1.270 | 0.539 | 2.36x |
| 16 | 90k | 0.854 | 0.508 | 0.648 | 0.173 | 1.501 | 0.681 | 2.21x |
| 16 | 200k | 1.087 | 0.638 | 0.650 | 0.178 | 1.736 | 0.817 | 2.13x |
| 32 | 16k | 0.669 | 0.468 | 0.895 | 0.278 | 1.564 | 0.746 | 2.10x |
| 32 | 90k | 1.026 | 0.749 | 0.895 | 0.282 | 1.920 | 1.032 | 1.86x |
| 32 | 200k | 1.448 | 0.978 | 0.896 | 0.285 | 2.343 | 1.263 | 1.86x |
| 64 | 16k | 2.260 | 0.825 | 1.907 | 0.562 | 4.168 | 1.387 | 3.00x |
| 64 | 90k | 4.096 | 1.310 | 1.900 | 0.549 | 5.996 | 1.859 | 3.23x |
| 64 | 200k | 7.494 | 1.821 | 1.903 | 0.563 | 9.397 | 2.384 | 3.94x |

Sub-regions at 90k, ported -> new (B = 16 / 32 / 64): scores 0.163 -> 0.134 / 0.359 -> 0.232 / 0.618 -> 0.430;
topk 0.312 -> 0.098 / 0.391 -> 0.180 / 0.571 -> 0.345 (= the radix values kernel alone: the j70 wrapper's torch
gather is gone); count 0.295 -> 0.093 / 0.306 -> 0.146 / 0.306 -> 0.276; attn 0.531 -> 0.148 / 0.677 -> 0.256 /
1.144 -> 0.454 (the attention kernel alone 0.132 / 0.231 / 0.447). The standalone `select` region at B = 16 reads
0.92-1.00 ms (B = 32: 0.32-0.42; j70 with the torch values gather: 0.316) while `front`, which contains the same
selection, is 0.36-0.64 ms: an artifact of that region's own NEFF (its masked values are a graph input), not on the
decode path; unexplained (no NTFF profiles on this platform).

Engine integration (`engine/config.py`; on for AGENTX_2CHIP only, through `AGENTX_2CHIP_IMPLS`):
- decode-only knobs, so the prefill fronts keep `qsa_select` / `qsa_scores` (`Q.SCORES_IMPLS` has no "nki"):
  `qsa_decode_select` ("nki" | "torch" | "radix") and `qsa_decode_scores` ("torch" | "torch_bf16" | "nki", the
  latter only with "radix": `select_masked4` takes the int32 radix top-k, which serves every decode bucket), read by
  the sharded decode front only (`EngineConfig` refuses non-default values without `kv_shards`); `qsa_decode_attn`
  "nki" is allowed with `kv_shards > 1` and goes to `decode_back`'s `attn_impl` (`program.py`). Defaults: the ported
  path (select "nki", scores "torch", attn "torch_sparse"); `AGENTX_2CHIP_IMPLS` = radix / nki / nki.
- startup: when any of the three is on (`EngineConfig.sharded_decode_kernels`), `Engine` runs
  `decode_self_test(dev, max_pos // 16, rows=min(64, max(16, largest decode bucket)), cache=<first QSA layer's
  pools>)` on every rank right after the state pools are allocated (rows >= 9 for the special rows) and fails
  construction on a mismatch; `Engine.qsa_decode_self_test` holds its statistics. Select "radix" needs every decode
  bucket to be 1 or a power of two <= 64 (the radix and counting kernels' row counts; `EngineConfig` refuses others).
- `bench/bench_qsa_decode_engine.py`: the whole AGENTX_2CHIP engine (real checkpoint, 8 ranks), ported vs these
  kernels: the startup self-test and the driver's tensor bytes right before and after it, greedy agreement (short
  prompts at B = 1 / 16, ~4k-token prompts at B = 16, prefill in 512-token chunks, decode forced to C = 16384) and
  per-region decode device ms (system profile) at B16 x 131k.
- call signatures: `decode_front` / `decode_back` / `attention_nki` / `decode_partials_nki` are unchanged; the
  kernel entry `qsa_decode_attn` takes (q12, k_pool, v_pool, lbt, groups, vmask) (`decode_attn_args` builds them);
  `qsa.indexer_select_radix` / `qsa_topk512` (engine "nki_radix", unsharded) are unchanged, the decode front uses the
  values entry `qsa_topk512v` (`_topk_radix_vi32`).

**MTP is not supported** (`EngineConfig` asserts `mtp_k == 0` with `kv_shards > 1`). What it would need:
- an MTP QSA pool: profile X's 8,193-block pools already fill the per-rank budget (12 layers = 3.94 GiB; a 13th
  cache does not fit without fewer blocks);
- prefix reuse: the MTP layer's KV at position d - 1 depends on token d, beyond a matched prefix of depth d, so a
  restored request would need that entry recomputed;
- exact sampling with drafts: one uniform per verify row (the engine now repeats the request's u over its k + 1
  rows; `sample_k > 0` also requires `mtp_k == 0`);
- the AgentX scheduler (`service/agentx_scheduler.py`) has no draft bookkeeping;
- the decode selection tables are keyed by rows per group (MTP-1 doubles them: 2 / 8 / 16).
The engine side (the MTP layer goes through the same sharded QSA branch with local block tables) needs no change.

## Kernel limitations and failures (exact text)

- **vllm `flash_attention`, `segmented_attention`**: head dim 256 > `MAX_HEAD_DIM = 128`, so they silently fall
  back to torch. The nkilib kernels underneath allow d ≤ 512 (`attention_cte`, `attention_segmented_cte`,
  `attention_tkg` with d-tiling). Calling `attention_cte` and `attention_tkg` directly works at d=256.
- **`attention_tkg`**:
  - Without fused RoPE it requires `qk_in_sb=True`: "Currently only suppport skipping fusing RoPE when QK is in
    SBUF (qk_in_sb==True)".
  - It requires `strided_mm1=False` for d>128: "strided_mm1 is not supported with d_head > p_max".
  - It requires s_prior to be a multiple of 128 per program: "Sharded s_prior must be divisible by p_max".
  - The vllm `attention_decode` GQA path needs a 3D per-head block table: `_can_use_attention_block_kernel`
    returns False for a 2D table with kv_heads > 1.
- **Trace-time.** `wrap_nki` on an `@nki.jit` closure built inside the traced function fails with dynamo
  `ObservedAttributeError` (`inspect.signature` → `func.__kwdefaults__`). The kernels must be module-level
  `nki.jit()(fn)` objects, as vllm-neuron does.
- **neuronx-cc 2.28 internal error on `torch.topk` over width 32768** (the 128k context), at prefill
  2048×32768 and decode 256×32768: `[INTERNAL_ERROR] [NCC_INAS001] Error namespace neuronxcc does not exist or
  error code ISGV902 does not exist.` (exit code 70). Fix: an exact two-stage top-k (16384-wide chunks, then top-k
  of the candidates), used for widths > 16384. Tested equal to torch.topk on CPU and on device (d128k).
- **NRT DMA descriptor limit.** The single-region nki prefill mixer at T=8192 (C=8192 and C=40960; 128 unrolled
  64-row `attention_tkg` chunks) compiles but fails to
  load: `TDRV:vring_allocate_next_desc Descriptor limit reached. Descriptors in vring 16777200, Max allowed
  16777200` (ring `qSPSpillReload0_0`), then `RuntimeError: Could not load the model status=1 message=Unknown
  Failure`.
- **Compile cost.** Single-region sparse prefill mixers with T=8192 at 40k context did not finish compiling in
  over 60 min, and the neuronx-cc `walrus_driver` used 112-184 GB of host RAM per compile; they were stopped and
  are recorded as skipped. T=2048 at 34816 compiles in 24-28 min. The row-chunk loops (the 2052-slot gather per
  query row) are unrolled.
- **`nkilib/experimental/sparse_attention_indexer`** is not usable on Trn2 BF16:
  - It is DeepSeek-V3.2 specific: MX (fp8 block-32) `nc_matmul_mx` Q/K/W projections, LayerNorm with beta
    (not Gemma RMS), a learned per-head weights projection, and `start_pos` as a compile-time int.
  - Its top-k uses the hardware `nisa.topk` (GpSimd; gen3 is Trn2, and `qsa_decode_select_nki.py` runs it here),
    so the top-k is not the obstacle.
  - QSA's unit-weight relu-sum over *mean-pooled* compressed keys maps to none of its parts except the BF16
    score matmul.
  - The indexer is therefore torch plus the NKI rotational top-k.
- **In-graph gather penalty** (`probe_qsa_attn_ctx.py`, nki, T=512, C=33280, device ms):
  - attention alone: 31.9;
  - with a pool write earlier in the same graph: 80.7;
  - with top-k indices produced in the graph: 129.5.
  - At T=128 (torch_sparse) the effect is negligible (9.5 → 9.7 → 11.6).
  - In the single-region prefill mixer at T=2048, 34816, attention costs ~490 ms vs 122 ms standalone.
  - The two-region mixer (`QSAMixer2`) avoids this. Whole mixer at T=2048 with a 32k prior: 72-76 ms vs
    508-540 ms single-region. Decode B=64 at 32k: 3.5 ms vs 10.4 ms.
  - **Use `QSAMixer2` in the engine.** It costs one extra launch per QSA layer.

## Correctness (device vs CPU fp32 reference, layer-3 real weights)

Setup:

- Inputs are synthetic bf16 hidden states (`qsa_harness.make_x`: Gaussian plus a slowly varying shared
  component).
- The prior context is host-filled from the reference K/V/raw/comp (bf16), or written by the device (chunked
  test).
- Block tables are shuffled and non-contiguous.

"Op" errors compare each device op with the reference op on the *device's own inputs*. "e2e" compares the mixer
output with the full fp32 reference chain, whose selection is computed independently.

| phase | case | attn impl | select | max op rel err (project_q, project_k, project_v, project_gate, indexer_q, indexer_raw_k, compress_new, scores, attention, output, cache_k_new) | e2e y rel err (max) | selection overlap vs ref (mean / min row) | rows exact |
|---|---|---|---|---|---|---|---|
| prefill | p512 | torch_dense | torch | 2.9e-03 (output) | 2.85e-03 | 1.0000 / 1.0000 | 1.00 |
| decode | d_mixed2k | torch_dense | torch | 2.6e-03 (indexer_q) | 3.55e-03 | 1.0000 / 1.0000 | 1.00 |
| prefill | p512 | torch_sparse | torch | 2.9e-03 (output) | 2.85e-03 | 1.0000 / 1.0000 | 1.00 |
| decode | d_mixed2k | torch_sparse | torch | 2.6e-03 (indexer_q) | 3.55e-03 | 1.0000 / 1.0000 | 1.00 |
| prefill | p512 | nki | torch | 2.4e-03 (project_q) | 3.17e-03 | 1.0000 / 1.0000 | 1.00 |
| decode | d_mixed2k | nki | torch | 2.6e-03 (indexer_q) | 3.53e-03 | 1.0000 / 1.0000 | 1.00 |
| decode | d_mixed4k | torch_dense | torch | 3.0e-03 (output) | 1.72e-02 | 0.9993 / 0.9961 | 0.75 |
| prefill | p_pad1000 | torch_dense | torch | 2.5e-03 (indexer_q) | 3.23e-03 | 1.0000 / 1.0000 | 1.00 |
| decode | d32k | torch_dense | torch | 2.8e-03 (indexer_q) | 1.58e-02 | 0.9961 / 0.9941 | 0.00 |
| decode | d_mixed4k | torch_sparse | torch | 3.0e-03 (output) | 1.72e-02 | 0.9993 / 0.9961 | 0.75 |
| decode | d128k | torch_dense | torch | 2.4e-03 (project_q) | 1.05e-02 | 0.9980 / 0.9980 | 0.00 |
| prefill | p_pad1000 | torch_sparse | torch | 2.5e-03 (indexer_q) | 3.23e-03 | 1.0000 / 1.0000 | 1.00 |
| decode | d32k | torch_sparse | torch | 2.8e-03 (indexer_q) | 1.58e-02 | 0.9961 / 0.9941 | 0.00 |
| decode | d_mixed4k | nki | torch | 2.6e-03 (indexer_q) | 1.73e-02 | 0.9993 / 0.9961 | 0.75 |
| decode | d32k | nki | torch | 2.8e-03 (indexer_q) | 1.57e-02 | 0.9961 / 0.9941 | 0.00 |
| decode | d128k | torch_sparse | torch | 2.4e-03 (project_q) | 1.05e-02 | 0.9980 / 0.9980 | 0.00 |
| prefill | p_pad1000 | nki | torch | 2.5e-03 (indexer_q) | 3.12e-03 | 1.0000 / 1.0000 | 1.00 |
| prefill | p_cross2051 | torch_dense | torch | 2.5e-03 (indexer_q) | 3.30e-03 | 1.0000 / 0.9980 | 1.00 |
| decode | d128k | nki | torch | 2.3e-03 (output) | 1.07e-02 | 0.9980 / 0.9980 | 0.00 |
| prefill | p_cross2051 | torch_sparse | torch | 2.5e-03 (indexer_q) | 3.30e-03 | 1.0000 / 0.9980 | 1.00 |
| prefill | p_cross2051 | nki | torch | 2.5e-03 (indexer_q) | 3.13e-03 | 1.0000 / 0.9980 | 1.00 |
| prefill | p32k | torch_dense | torch | 2.6e-03 (indexer_q) | 1.12e-02 | 0.9970 / 0.9902 | 0.12 |
| prefill | p32k | torch_sparse | torch | 2.6e-03 (indexer_q) | 1.12e-02 | 0.9970 / 0.9902 | 0.12 |
| prefill | p32k | nki | torch | 2.6e-03 (indexer_q) | 1.11e-02 | 0.9970 / 0.9902 | 0.12 |
| decode | d_mixed4k | nki | nki | 2.6e-03 (indexer_q) | 1.73e-02 | 0.9993 / 0.9961 | 0.75 |
| decode | d128k | nki | nki | 2.3e-03 (output) | 1.07e-02 | 0.9980 / 0.9980 | 0.00 |
| prefill | p32k | nki | nki | 2.6e-03 (indexer_q) | 1.11e-02 | 0.9970 / 0.9902 | 0.12 |

| chunked torch_dense | chunk0 y 3.29e-03 | chunk1 y 5.90e-03 | chunk1 overlap 0.9988 (rows exact 0.50) | comp_new 2.2e-03 | cache_k 1.7e-03 |
| chunked torch_sparse | chunk0 y 3.29e-03 | chunk1 y 5.90e-03 | chunk1 overlap 0.9988 (rows exact 0.50) | comp_new 2.2e-03 | cache_k 1.7e-03 |
| chunked nki | chunk0 y 3.16e-03 | chunk1 y 5.81e-03 | chunk1 overlap 0.9988 (rows exact 0.50) | comp_new 2.2e-03 | cache_k 1.7e-03 |
| tp_decode tp=2 torch_sparse | max y 1.72e-02 | median 3.26e-03 |
| tp_decode tp=2 nki | max y 1.72e-02 | median 3.10e-03 |
| tp_decode tp=4 torch_sparse | max y 1.71e-02 | median 2.84e-03 |
| tp_decode tp=4 nki | max y 1.72e-02 | median 3.09e-03 |
| tp_decode tp=8 torch_sparse | max y 1.73e-02 | median 3.34e-03 |
| tp_decode tp=8 nki | max y 1.72e-02 | median 3.14e-03 |
| tp_prefill tp=2 torch_sparse | y 3.28e-03 |
| tp_prefill tp=2 nki | y 3.11e-03 |
| tp_prefill tp=4 torch_sparse | y 3.28e-03 |
| tp_prefill tp=4 nki | y 3.12e-03 |
| tp_prefill tp=8 torch_sparse | y 3.30e-03 |
| tp_prefill tp=8 nki | y 3.13e-03 |
| mixer2 torch_sparse | decode max y 1.72e-02 | prefill y 3.30e-03 |
| mixer2 nki | decode max y 1.73e-02 | prefill y 3.13e-03 |

Reading the table:

- Every op is ≤ 3e-3 relative error.
- With identical inputs, the selection matches exactly (`select_same_input_overlap = 1.0` in every case, for both
  torch and nki top-k, including exact zero-score ties: `test_select_nki_vs_torch`).
- Against the independent fp32 chain, 0.2-1% of the selected groups differ (1-4 of 512 near the top-k
  boundary). These flips dominate the end-to-end error: ≤ 1.7e-2, versus 3e-3 in the dense regime.
- The attention op on identical selections is 1.5-2e-3 for all three impls.

## Timing (device ms from the NRT system trace, `runtime.device_bench`; one LNC2 core; bf16)

The rows are in `logs/bench/qsa.jsonl` (wall-clock `latency_ms`/`pipelined_ms` alongside, plus `device_ms`).

- Pools for long decode contexts are capped at 262k physical tokens: block tables index random blocks, and
  requests may share physical blocks.
- Selections in the attention-only regions are random top-512 sets.
- `v1` mixer rows used `torch.topk`. The other mixer rows use the NKI top-k, which is now the default.

442 rows; errors: 1; skipped: 11

### prefill, tp=1: whole mixer (device ms)
mixer = one region; mixer2 = front+back regions. sel=nki unless noted; v1 = torch.topk select.

| tokens | context | mixer sparse | mixer nki | mixer2 sparse | mixer2 nki | v1 mixer dense | v1 mixer sparse | v1 mixer nki |
|---|---|---|---|---|---|---|---|---|
| 128 | 128 | - | 1.20 | 0.40 | 0.48 | - | 1.07 | 1.21 |
| 128 | 32896 | 70.91 | 31.67 | 5.62 | 4.80 | - | 71.80 | 32.52 |
| 384 | 2084 | - | 104.01 | 19.66 | 17.29 | 6.67 | - | 102.31 |
| 512 | 512 | - | 1.67 | 1.12 | 1.16 | - | 2.46 | 1.67 |
| 512 | 33280 | 150.99 | 120.87 | 21.84 | 17.13 | 88.62 | - | 127.22 |
| 2048 | 2048 | 10.90 | 6.76 | 6.78 | 5.02 | 10.91 | - | 6.77 |
| 2048 | 34816 | 507.92 | 539.37 | 75.87 | 72.40 | 707.31 | 525.21 | 525.97 |
| 2048 | 131072 | 544.25 | 568.69 | 92.26 | 88.79 | skip | 624.87 | 628.96 |
| 8192 | 8192 | - | - | 255.02 | - | 191.08 | - | ERR |
| 8192 | 40960 | - | - | 276.78 | 282.74 | skip | skip | skip |

### prefill, tp=1: one op per region (device ms)

| tokens | context | project | idx_project | cache_write | compress | scores fp32 | scores bf16 | select torch | select nki | attn dense | attn sparse | attn nki | output |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 128 | 0.59 | - | 0.03 | 0.05 | 0.02 | 0.02 | 0.03 | 0.03 | 0.05 | - | 0.19 | 0.09 |
| 128 | 32896 | 0.59 | - | 0.03 | 0.05 | 0.10 | 0.10 | 1.79 | 0.81 | 12.67 | - | 8.09 | 0.09 |
| 384 | 2084 | 10.54 | - | - | - | - | 0.13 | 0.44 | 0.67 | 3.94 | 21.85 | 22.85 | 0.17 |
| 512 | 512 | 1.53 | - | 0.03 | 0.04 | 0.03 | 0.03 | 0.04 | 0.04 | - | 0.60 | 0.36 | 0.22 |
| 512 | 33280 | 1.53 | - | 0.03 | 0.04 | 0.28 | 0.28 | 6.96 | 3.13 | 48.87 | 21.18 | - | 0.22 |
| 2048 | 2048 | 7.11 | 0.16 | 0.07 | 0.06 | 0.09 | 0.09 | 0.10 | 0.10 | 3.94 | 3.94 | 1.82 | 0.61 |
| 2048 | 34816 | 7.11 | 0.16 | 0.07 | 0.06 | 1.07 | 1.07 | 28.94 | 12.82 | 161.99 | 121.97 | 126.24 | 0.61 |
| 2048 | 131072 | 7.11 | 0.16 | 0.07 | 0.06 | 3.49 | 3.49 | 118.25 | 43.25 | skip | 79.71 | 126.24 | 0.61 |
| 8192 | 8192 | 40.73 | 0.50 | 0.22 | 0.13 | 0.89 | 0.89 | 28.67 | 18.44 | 112.62 | 412.71 | 442.86 | 2.16 |
| 8192 | 40960 | 40.73 | 0.50 | 0.22 | 0.13 | 4.37 | 4.37 | 136.13 | 58.39 | skip | 431.96 | 464.52 | 2.16 |

### prefill, tp>1 (per rank, device ms)

| tokens | context | tp | project | output | mixer sparse | mixer nki | mixer2 sparse | mixer2 nki |
|---|---|---|---|---|---|---|---|---|
| 128 | 128 | 2 | 0.34 | 0.05 | - | - | - | - |
| 128 | 128 | 8 | 0.19 | - | - | - | - | - |
| 384 | 2084 | 2 | 5.78 | 0.12 | - | - | - | - |
| 384 | 2084 | 8 | 0.36 | 0.04 | - | - | - | - |
| 512 | 512 | 2 | 0.86 | - | 1.52 | 1.35 | 0.63 | 0.63 |
| 512 | 512 | 8 | 0.46 | 0.04 | - | 0.57 | 0.32 | 0.31 |
| 2048 | 2048 | 2 | 2.29 | 0.31 | 7.31 | 3.35 | 2.41 | 1.84 |
| 2048 | 2048 | 8 | - | 0.09 | 2.31 | 1.99 | 1.24 | 1.03 |
| 2048 | 34816 | 2 | - | - | 182.53 | 261.13 | 28.60 | 39.70 |
| 2048 | 34816 | 8 | - | - | 167.96 | 73.41 | 26.43 | 31.06 |
| 8192 | 8192 | 2 | 22.94 | 1.13 | - | - | - | - |
| 8192 | 8192 | 8 | 6.62 | 0.28 | - | - | - | - |

### decode, tp=1: whole mixer (device ms)
mixer = one region; mixer2 = front+back regions. sel=nki unless noted; v1 = torch.topk select.

| tokens | context | mixer sparse | mixer nki | mixer2 sparse | mixer2 nki | v1 mixer dense | v1 mixer sparse | v1 mixer nki |
|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | - | 1.09 | 0.37 | 0.39 | 0.70 | 0.71 | - |
| 1 | 32768 | - | 1.33 | 0.39 | 0.41 | 2.41 | 2.44 | 2.77 |
| 1 | 131072 | - | 2.12 | 0.54 | 0.56 | 8.88 | 8.41 | - |
| 4 | 2048 | 0.52 | 0.62 | 0.38 | 0.30 | 0.52 | - | 0.62 |
| 8 | 4096 | - | 1.78 | 0.56 | 0.70 | - | 5.40 | 1.85 |
| 8 | 32768 | - | 3.68 | 0.80 | 0.94 | 53.03 | 8.53 | 5.12 |
| 8 | 131072 | 8.95 | 5.42 | 1.58 | 1.72 | 19.16 | - | 11.74 |
| 64 | 4096 | - | 7.34 | 1.98 | 2.63 | 53.84 | 6.71 | 7.41 |
| 64 | 32768 | 9.59 | 10.37 | 3.51 | 4.28 | - | 10.94 | 11.65 |
| 64 | 131072 | 19.75 | 20.65 | 8.79 | 9.56 | skip | 25.61 | 26.13 |
| 256 | 4096 | 26.20 | 20.57 | 6.20 | 9.28 | 24.76 | - | 20.37 |
| 256 | 32768 | 41.11 | 36.33 | 13.73 | 17.00 | skip | 45.27 | 38.98 |
| 256 | 131072 | 93.27 | 94.80 | 40.03 | 43.31 | skip | 112.02 | - |

### decode, tp=1: one op per region (device ms)

| tokens | context | project | idx_project | cache_write | compress | scores fp32 | scores bf16 | select torch | select nki | attn dense | attn sparse | attn nki | output |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 0.24 | 0.05 | 0.03 | 0.05 | - | 0.02 | 0.29 | 0.25 | 0.13 | 0.07 | 0.12 | 0.08 |
| 1 | 32768 | 0.24 | 0.05 | 0.03 | 0.05 | 0.03 | 0.03 | 1.72 | - | 0.38 | 0.08 | 0.11 | 0.08 |
| 1 | 131072 | 0.24 | 0.05 | 0.03 | 0.05 | 0.05 | - | 3.62 | 0.32 | 1.44 | 0.08 | 0.11 | 0.08 |
| 4 | 2048 | - | - | - | - | 0.03 | 0.02 | 0.03 | 0.03 | 0.40 | 0.40 | - | - |
| 8 | 4096 | 0.46 | - | 0.03 | 0.05 | 0.03 | 0.03 | 0.29 | 0.25 | - | 0.19 | 0.48 | 0.08 |
| 8 | 32768 | 0.46 | - | 0.03 | 0.05 | 0.09 | 0.09 | 1.73 | - | 1.66 | 0.19 | 0.50 | 0.08 |
| 8 | 131072 | 0.46 | - | 0.03 | 0.05 | 0.60 | 0.59 | 6.98 | 0.46 | 8.72 | 0.19 | 0.50 | 0.08 |
| 64 | 4096 | - | 0.04 | 0.04 | 0.05 | 0.10 | 0.10 | 0.30 | 0.26 | - | 2.25 | 4.25 | 0.09 |
| 64 | 32768 | - | 0.04 | 0.04 | 0.05 | 0.62 | 0.62 | 1.76 | 0.55 | 44.58 | 2.25 | 4.06 | 0.09 |
| 64 | 131072 | - | 0.04 | 0.04 | 0.05 | 2.40 | 2.40 | 7.09 | 1.46 | skip | 2.26 | 4.26 | 0.09 |
| 256 | 4096 | 0.88 | 0.05 | 0.03 | 0.05 | - | 0.50 | 0.51 | 0.23 | 21.57 | 8.99 | 15.07 | 0.14 |
| 256 | 32768 | 0.88 | 0.05 | 0.03 | 0.05 | 7.13 | 7.13 | 3.45 | 1.28 | - | 9.00 | 14.64 | 0.14 |
| 256 | 131072 | 0.88 | 0.05 | 0.03 | 0.05 | 28.46 | 28.45 | - | 5.60 | skip | 9.00 | 15.21 | 0.14 |

### decode, tp>1 (per rank, device ms)

| tokens | context | tp | project | output | mixer sparse | mixer nki | mixer2 sparse | mixer2 nki |
|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 2 | 0.14 | 0.04 | - | 0.62 | 0.28 | 0.30 |
| 1 | 4096 | 8 | 0.08 | 0.03 | - | 0.48 | 0.23 | 0.24 |
| 1 | 32768 | 2 | - | - | - | 0.76 | 0.33 | 0.34 |
| 1 | 32768 | 8 | - | - | - | 0.65 | 0.27 | 0.28 |
| 1 | 131072 | 2 | - | - | - | 1.26 | 0.44 | 0.45 |
| 1 | 131072 | 8 | - | - | - | 1.17 | 0.38 | 0.39 |
| 8 | 4096 | 2 | 0.15 | - | - | - | - | - |
| 8 | 4096 | 8 | 0.08 | 0.03 | - | - | - | - |
| 64 | 4096 | 2 | 0.25 | 0.05 | - | 4.93 | 1.32 | 1.85 |
| 64 | 4096 | 8 | 0.13 | 0.03 | - | 4.35 | 1.19 | 1.60 |
| 64 | 32768 | 2 | - | - | 7.33 | 8.02 | 2.86 | 3.41 |
| 64 | 32768 | 8 | - | - | 6.60 | 7.30 | 2.74 | 3.16 |
| 64 | 131072 | 2 | - | - | 17.81 | 18.72 | 8.13 | 8.68 |
| 64 | 131072 | 8 | - | - | 17.05 | 17.94 | 7.95 | 8.39 |
| 256 | 4096 | 2 | 0.49 | 0.08 | - | - | - | - |
| 256 | 4096 | 8 | 0.25 | 0.04 | - | - | - | - |

### errors / skips

- ('qsa_mixer', 'nki', 'prefill', 8192, 8192, 1, 'torch') RuntimeError: Could not load the model status=1 message=Unknown Failure
- ('qsa_mixer', 'torch_dense', 'decode', 256, 32768, 1, 'torch') skipped: gathered dense context exceeds 6 GiB
- ('qsa_mixer', 'nki', 'prefill', 8192, 40960, 1, 'torch') skipped: single-region compile > 60 min and > 180 GB host RAM (neuronx-cc walrus); use qsa_mixer2
- ('qsa_attention', 'torch_dense', 'decode', 256, 131072, 1, '-') skipped: gathered dense context exceeds 6 GiB
- ('qsa_mixer', 'torch_dense', 'decode', 256, 131072, 1, 'torch') skipped: gathered dense context exceeds 6 GiB
- ('qsa_attention', 'torch_dense', 'prefill', 8192, 40960, 1, '-') skipped: dense logits too large (T*C > 2048*34816)
- ('qsa_mixer', 'torch_dense', 'prefill', 8192, 40960, 1, 'torch') skipped: dense logits too large (T*C > 2048*34816)
- ('qsa_attention', 'torch_dense', 'decode', 64, 131072, 1, '-') skipped: gathered dense context exceeds 6 GiB
- ('qsa_attention', 'torch_dense', 'prefill', 2048, 131072, 1, '-') skipped: dense logits too large (T*C > 2048*34816)
- ('qsa_mixer', 'torch_sparse', 'prefill', 8192, 40960, 1, 'torch') skipped: single-region compile > 60 min and > 180 GB host RAM (neuronx-cc walrus); use qsa_mixer2
- ('qsa_mixer', 'torch_dense', 'prefill', 2048, 131072, 1, 'torch') skipped: dense logits too large (T*C > 2048*34816)
- ('qsa_mixer', 'torch_dense', 'decode', 64, 131072, 1, 'torch') skipped: gathered dense context exceeds 6 GiB

## Open issues

- **Prefill sparse attention is gather-bound.** At T=2048 with a 32k prior, attention is 80-126 ms standalone,
  versus ~17 ms of ideal dense flops. Each query row gathers its own 2052×Hkv×256 K and V (8.6 GB of HBM
  traffic per chunk). Options:
  - a block-sparse kernel that gathers the union of the selected groups once per 128-row Q tile and masks per
    row (`attention_cte` `position_bias` is per q-batch and would need 24× replication; `bound_min/max` cannot
    express sparsity);
  - or an NKI gather-attention kernel that streams the selected groups straight into SBUF.
- **Decode** is dominated by the indexer and the gather at long contexts:
  - at 128k: scores over 32768 groups, NKI top-k, and the gather of 2052 slots per request;
  - top-k with `torch.topk` was 7 ms at B=8 and 128k, versus 0.46 ms with NKI.
- The **single-region mixer** pays the in-graph gather penalty in prefill and decode, so use `QSAMixer2`. The
  root cause is not isolated (DMA descriptor generation for in-graph indices, or the aliased pool write); it is
  worth a compiler ticket.
- **Decode attention.** `torch_sparse` (gather + torch matmul/softmax) is faster than the `attention_tkg` path:
  2.25 vs 4.25 ms attention-only at B=64, because the tkg path adds a K/V permute to `[Bf, S, D]` and pads to
  2304 slots. nki wins for dense-regime prefill (CTE: 1.82 vs 3.94 ms at T=2048).
- **Recommended defaults:**
  - prefill (`prefill_attn_auto`, the engine's `qsa_prefill_attn="auto"`): C ≤ 2048 nki (CTE); 2048 < C ≤ 8192
    torch_dense (round 7); above 8192 torch_sparse;
  - decode: torch_sparse;
  - select: nki;
  - scores: fp32 torch.
- Standalone attention rows use uniformly random selections. Mixer rows use real top-k selections on random
  data and caches, which share more groups across rows, so a mixer2 row can be below the sum of its standalone
  op rows.
- `qsa_project` at T=384, tp1 measured 10.5 ms vs 1.5 ms at T=512. This looks like a compiler scheduling
  anomaly; it was not investigated.
- **Selection near-ties.** BF16 (versus fp32) q_idx/comp flips 0.2-1% of the selected groups. This is
  inherent; the fork also runs the indexer in BF16/FP8.
- **`runtime.rel_err`** calls `.float()` before `.cpu()`. Eager dtype casts of neuron tensors fail with
  `RuntimeError: Expected self.dtype() == dst.dtype()`, so the tests move tensors to CPU first. Suggested
  change to `runtime.py`: `.cpu().float()`. Not changed here, since that file belongs to another family.
- The pools and indexer caches are replicated across TP ranks for tp>2 (KV 2x/4x at tp4/tp8). Attention-DP
  would reduce this.

## Fused prefill front selection (plan 20: `select_fused`, `qsa_sharded_front_nki.py`)

The sparse prefill front's selection (select "nki", AGENTX_2CHIP: TP8, kv_shards 4) as three NKI launches around the
same two collectives. `qsa_sharded.PREFILL_SELECT` picks it: `"fused"` (the code default) runs `select_fused` at
every sparse shape `fused_ok` takes (T in 128 / 512 / 1024 / 2048, NL = C / 16 in 1,024 .. 16,384) whenever
prefill_front gets tp_rank / ag_tp; `"rotational"` keeps the control (select_split, or select_count for SPLIT_OFF,
with the rotational vllm-neuron top-k, the torch masked values and counting and the plan 9 bias kernel). Nothing is
pinned at launch; the scores and `gdn.fusion_barrier` before the selection are unchanged.

- **K_A `qsa_front_local512`** (per rank, rows R_h = [h T/2, (h + 1) T/2), h = tp_rank // 4 as a runtime DMA row
  offset): the masked values built in SBUF from the scores, `_masked_values`' exact fp32 bits ((s - gid 1e-30) +
  b, b = -0.0 visible / -1e30 not; the visible local groups are the prefix lg < nvl); round 9's fp32-image radix
  (sign pass + 31 `tensor_scalar_reduce` passes, one row per partition, up to 8,192 values per batch sharing each
  pass's bookkeeping); plan 6's stable tie mask (x > t, then the first 512 - #(x > t) ties in local order, running
  count carried over 2,048-column chunks); the mask through a per-program private HBM scratch to plan 6's layout A
  for the GpSimd `nisa.topk` snake compaction; the ids back to one row per partition; the values by in-partition
  `nc_n_gather`s, one per 2,048-column chunk, masked to each id's chunk (bit copies); gids by int32 math. Output
  cand [2, T/2, 512] (values, gids). Deviation from the plan: the radix runs in layout B (one row per partition,
  round 9 / glmflash `_select_final`), not plan 6's layout A with block-ones count matmuls; layout A is used only
  for the compaction.
- **K_B `qsa_front_count`**: each rank counts only its quarter of R_h (rows s T/8 .. (s + 1) T/8, a runtime offset)
  on the "kv" all-gather of the 4 ranks' cand: -0.0 -> +0.0, the radix's 512-th largest (max with -1e30) = thr, on
  = thr > -1e30, need, tied gids (2^17 fill), G* by 16 bisection passes, the 4 shards' quotas. Output [T/8, 8] =
  (thr, on, G*, quota_0..3, 0); the TP all-gather of it is the chunk's [T, 8] in row order (rank 4 h' + s').
- **K_C `qsa_front_bias`**: plan 9's `qsa_group_bias` chunk body (eq, scan rank, kt, ngk, ne on the open column, gb;
  the quota carried across chunks) on K_A's masked values built from the scores, chunk-outer (one tie term per chunk
  for the program's row tiles), gb on VectorE. stats per row: (thr, on, quota of this shard, og, nvl, 8 s).

Exactness: every count, column and gid is an exact fp32 integer, every compare exact. With stable local candidates
the result is the unsharded reference's stable top-512 on every row, the case where one shard holds >= 512 groups
>= thr included (its lowest-gid ties are all candidates, and the needed ties are a prefix of them); the control's
rotational top-k has an unspecified tie order exactly there, and equals it elsewhere.

Checks:
- `front_self_test(device, NL)` (called from `bias_self_test`, which the engine runs at the narrowest and widest
  sparse NL when qsa_select is "nki"): rows 512 and 1,024 (`FRONT_TEST_ROWS`), TP rank 5 (head 1, shard 1: both
  runtime offsets nonzero); one compiled region per shape builds crafted scores in-graph (`front_test_scores`:
  exact ties at the top over a quarter / half of the columns, zero-heavy rows, all-equal rows; positions with 0 /
  511 / 512 / 513 / ~700 / ~3,000 visible groups and open groups on every shard) and runs `_fused_parts` with the
  all-gathers emulated by concatenation; K_A's candidates, K_B's stats and K_C's bias are compared bit for bit with
  host references (stable local top-512, `count_threshold` + quotas, `group_bias(_mask_from(...))`). Raises with
  both sides on a mismatch.
- `tests/test_qsa_front.py` (NKI simulator): each kernel against its torch reference at T 64 .. 1,024 and NL 1,024 ..
  16,384; `select_fused` on the 8 ranks of a TP group (threads) equals `select_split` with the stable local top-k +
  the served bias on the forced-tie rows (and the unsharded stable reference on every row, the tie-cut rows
  included) and on two-chunk rows; `prefill_front` dispatches to it with select "nki" and returns the bias of the
  select "torch" mask; `front_self_test` passes on the simulated kernels.
- `bench/bench_qsa_front_2chip.py`: the self-test, then the arms (A served select, B plan 6's values kernel in
  64-row launches, C fused, each kernel alone, the served front with either PREFILL_SELECT) and a bitwise check of
  the fused kernels run as all 8 ranks would against the served counting on all rows.

Device results (AGENTX_2CHIP layout, rank 0's shard; j123 bench, 4 ranks / one C each; j127 dry run + agreement):

| T @ C | A served select | B plan 6 values kernel | C select_fused | K_A | K_B | K_C | A_front | C_front |
|---|---|---|---|---|---|---|---|---|
| 1024 @ 16k | 1.284 | 2.279 | 0.540 | 0.250 | 0.199 | 0.057 | 2.354 | 1.588 |
| 1024 @ 64k | 2.536 | 3.006 | 0.989 | 0.577 | 0.199 | 0.175 | 3.889 | 2.326 |
| 1024 @ 128k | 4.076 | 4.206 | 1.577 | 1.012 | 0.198 | 0.326 | 5.692 | 3.257 |
| 1024 @ 262k | 7.114 | 5.855 | 2.740 | 1.860 | 0.198 | 0.638 | 9.412 | 5.106 |
| 512 @ 16k | 0.456 | 1.198 | 0.389 | 0.146 | 0.189 | 0.038 | 1.042 | 0.969 |
| 512 @ 64k | 1.061 | 1.517 | 0.619 | 0.319 | 0.189 | 0.100 | 1.801 | 1.353 |
| 512 @ 128k | 1.825 | 2.145 | 0.920 | 0.534 | 0.188 | 0.177 | 2.736 | 1.874 |
| 512 @ 262k | 6.154 | 4.941 | 1.501 | 0.957 | 0.188 | 0.333 | 7.490 | 2.840 |

(device ms, medians of 20.) The self-test passed on every rank at NL 1,024 .. 16,384 (j123) and in the engine
(j127: 8 ranks x NL 1,024 / 16,384, in the dry run and again in the agreement run). The fused kernels run as all 8
ranks would equal the served counting bit for bit on every row at all 8 shapes (same scores). Engine (j127 vs j105,
lag-4 prefill waits, wall ms): 1024@16k 391.2 -> 372.0, 1024@64k 445.8 -> 417.5, 512@262k 480.7 -> 418.3;
1024@64k step device time 452.5 -> 413.7 with the 12 layers' attn_mix..qsa_front template 56.6 -> 30.6 ms
(4.71 -> 2.55 ms a layer); 1024@262k (extra) 585.7 ms; warm-up 1,282 s; tensor peaks unchanged (23,777 MB at
512@262k), peak total +11 MB at every timed shape, decode included (24,841 MB at 512@262k). Greedy ids equal to
8fe9ab3 (816 / 816 tokens, B1 and B16; a 29-token prompt, so no row reaches the top-512 cut).

Open: at T = 512 (every width) the whole fused front (`prefill_front`, C_front) selects one group differently on
14 .. 31 of a rank's 64 quarter rows (~2 bias elements a row), deterministic over calls, while the control front
(A_front) equals the selection on the standalone scores on every row, and at T = 1024 both equal it. The selection
on identical scores is bitwise, and on CPU the two fronts agree on those rows; bf16 dots in `indexer_scores`
(`indexer_scores_bf16`) move 18 / 64 rows (38 elements) at 512@16k and 25 / 64 (54) at 512@64k on CPU, while
summation order or +-64 ulp of noise move none: the fused front's compiled graph most likely computes the
indexer dots at lower precision at T = 512 (a compiler choice upstream of the barrier). Not yet shown on the
device: return the front's scores from both graphs and compare them, then force fp32 dots in that graph.

**K_S (fp32 scores kernel).** The fused branch of `prefill_front` takes its scores from K_S (`qsa_front_scores`,
`front_scores_nki`; no flag): q_idx [T, 512] and the gathered keys [NL, 128] bf16 (exact operands), TensorE
transposes of both, per head and 512 columns one fp32 PSUM bank, ReLU, the head sum ((h0 + h1) + h2) + h3 and the
1 / sqrt(128) multiply in fp32 on VectorE, fp32 out; the torch scores and their barrier leave that path. On CPU
(simulator) K_S is within 2e-7 of the fp64 scores (bf16 dots: 2.7e-3) and bit-identical to the fp32 torch scores on
`front_test_qk`'s exact-dot inputs. `front_self_test` adds the front past the projections at T = 512
(`_front_whole_check`): the fused and the control path compiled apart from the same in-graph queries / keys, K_S's
scores = the host's fp32 scores bit for bit, and on the rank's quarter rows both biases = the host's stable
selection (a bf16-dot K_S fails it: `test_front_whole_check_catches_bf16_dots`).

Device (j134, e18a515 on b07d198; device ms, medians of 20; j123 C_front in brackets):

| T @ C | K_S | C_front |
|---|---|---|
| 1024 @ 16k | 0.043 | 1.546 (1.588) |
| 1024 @ 64k | 0.113 | 2.062 (2.326) |
| 1024 @ 128k | 0.202 | 2.726 (3.257) |
| 1024 @ 262k | 0.388 | 4.069 (5.106) |
| 512 @ 16k | 0.031 | 0.952 (0.969) |
| 512 @ 64k | 0.068 | 1.232 (1.353) |
| 512 @ 128k | 0.114 | 1.603 (1.874) |
| 512 @ 262k | 0.210 | 2.283 (2.840) |

The other pieces repeat j123 within 0.01 ms (A_front 1024@64k 3.887). K_S and the served standalone torch scores are
both within 1.6e-7 .. 2.0e-7 (max error / row max) of the host's fp64 scores and equal each other bit for bit at all
8 shapes (bf16 dots: 2.8e-3 .. 3.5e-3): the served scores are fp32, and so were the dots of the earlier fused graph.
The self-test (whole-front check included) passed on every rank and width, in the bench and in the engine. Greedy
ids equal to b07d198 on B1 / B16 (848 / 848) and on the 89,759- and 198,940-token needle prompts (16 / 16 each:
1,024-row chunks to 131k, 512 above, so the top-512 cut is crossed at both T); last-token margins 8.625 / 9.125
(base) and 8.875 / 8.875.

**T = 512 resolved: numerics (j139).** The fronts differ in q_idx only: the fused branch's q_idx differs from the
control's on ~27% of its elements (1 bf16 ulp), while the compressed keys, q, gate and v writes are bit-identical
(k: 1-2 elements at 128k / 262k). Against a host fp64 reference from the same inputs and weights (`accuracy` piece;
rel-L2, max error / row max, fraction not correctly rounded; selection: quarter rows that differ from the stable
selection on the fp64 scores):

| T=512 @ C | q_idx fused / control | comp (both) | scores fused / control | sel rows fused / control (of 64) |
|---|---|---|---|---|
| 16k | 2.61e-3 / 2.03e-3 (misround 0.32 / 0.15) | 2.65e-3 | 1.97e-3 / 1.59e-3 | 16 / 11 |
| 64k | 2.62e-3 / 2.04e-3 | 2.61e-3 | 1.89e-3 / 1.50e-3 | 25 / 23 |
| 128k | 2.62e-3 / 2.03e-3 | 2.65e-3 | 1.89e-3 / 1.47e-3 | 24 / 26 |
| 262k | 2.61e-3 / 2.04e-3 | 2.60e-3 | 1.87e-3 / 1.47e-3 | 28 / 18 |

The fused q_idx is the served formula exactly (it equals `indexer_project` run on the host on all but 0.01-0.02% of
its elements, and its selection matches the host formula's on 63-64 / 64 rows), as is every front at T = 1024 (both
paths bitwise equal there, q_idx 2.61e-3). The control and the standalone projection at T = 512 are the outliers:
their compiled graph feeds the indexer linear's fp32 accumulator straight into the Gemma norm, skipping the bf16
rounding of `F.linear`'s output (on CPU that variant reproduces the device's 2.028e-3 / 6.333e-3 / 0.1548 to four
digits). That makes them about 22% more accurate than the formula, with no dtype drop on the fused side. The fused
error is 1.28x the control's on q_idx and 1.24-1.28x on the scores, equal on comp; its selection vs fp64 is mixed
(worse at 16k / 64k / 262k, better at 128k), so it is accepted as numerics with no fix.
