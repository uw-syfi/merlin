# GLM-5.3-Flash Neuron engine: design contract (seed)

The seed engine serves `zai-org/GLM-5.3-Flash` (FP8 checkpoint) on one trn2.48xlarge with TorchNeuron's native
"lite" route (Neuron SDK 2.33 image, `scripts/nrun.sh`). It is deliberately simple and correct; VibeSys rounds make it
fast. Read `glmflash/neuron/NOTES.md` (device facts inherited from the Qwen3.8-Flash-Next campaign) before writing
device code.

## Layout (per replica; 2 replicas x 32 logical cores)

- `world = 32` ranks (one process per LNC2 logical core), attention data-parallel `dp = world / tp` groups of `tp`
  contiguous ranks (default `tp = 8`: 4 DP groups of 2 chips). Every DP group serves its own requests.
- **KDA** (34 layers): heads split over the TP group (`Hl = 64 / tp` heads per rank). q/k/v, f_b, g_b, b_proj rows
  and conv channels sharded by head; f_a, g_a replicated; o_proj columns sharded -> partial output (round 13: fp32),
  the caller reduce-scatters it over the TP group. Prefill runs an NKI kernel per token block (round 9; chunk 4096
  since round 13: two token blocks of 2048 rows at tp 8); round 11: decode runs one NKI
  kernel per layer that reads each row's conv / ssm slot from the pools (scalar-offset DMAs) between the torch
  in-projection and o_proj; the region still writes the pools by index_put (`ops/kda.md`, "NKI decode kernel").
  Round 17: decode is ONE fused NKI kernel per layer from the gathered layer input to the fp32 o_proj partials (the
  in-projection and o_proj over load-time weight layouts streamed in-kernel, round 11's recurrence in between; the two
  LNC programs' partials summed in fp32 before the TP reduce-scatter; `ops/kda.md`, "Fused decode kernel").
- **DSA** (11 layers, MLA without RoPE + indexer): MLA heads split over TP (`Hl = 64 / tp`); q_a, kv_a (+ norms),
  the whole indexer replicated (every rank computes the same selection); latent KV cache replicated on every rank of
  the group; o_proj columns sharded -> partial output (round 13: fp32), TP reduce-scatter. Decode: round 8's NKI
  attention kernel over each row's gathered selection; round 14: the decode front (fp32 indexer scores over the pooled
  keys, exact top-512, compaction into the attention kernel's gather list) is one NKI kernel after the torch
  projections and cache writes (`ops/dsa.md`, "NKI decode front"); prefill keeps the torch front.
- **FFN**: MoE layers 3-44 and the dense FFN layers 0-2 are expert/tensor-parallel over the whole world (decode-sized
  MoE calls, 0 < M <= 64 gathered rows, run an NKI kernel over the local experts' FP8 weights: round 3 over the active
  experts and all M rows; round 4 over work items of one active expert and <= 16 of its routed rows, gathered and
  scattered exactly on TensorE, with the next item's weights streamed while the current one computes, `ops/moe.md`
  "Routed-row decode kernel"; round 7 refines it: block-interleaved stride-8 stationaries make every block scale a
  per-partition column, so one fused VectorE scale-accumulate per PSUM tile replaces the VectorE multiply + GpSimd add,
  `ops/moe.md` "Round 7"; rounds 15-16: prefill-sized MoE calls, 1024 < M <= 16384 gathered rows, run an NKI
  grouped-GEMM kernel over expert-contiguous 128-row tiles: each active local expert's FP8 bytes stream once per call
  and every 128x128 block is dequantized once on chip into a 32 KiB BF16 panel slice (round 16: gate|up in four
  I-slices, down in two H-slices, every tile run through each slice, ~72 KiB of resident SBUF so the kernel compiles
  inside its production regions), gate|up per intermediate half with h exchanged through shared HBM and one core barrier
  per expert, down per hidden half, fp32 accumulation onto the shared-expert partial; no BF16 copy of the experts in HBM
  and no vllm-neuron import, `ops/moe.md` "Prefill FP8 grouped-GEMM kernel (rounds 15-16)"). Tokens are
  all-gathered over the world (each TP rank contributes its `1/tp` row slice of its group's rows, so every row appears
  once), every rank computes its local experts (`288 / 32 = 9`; round 13: the 9 experts of the shipped placement
  table, `ops/moe_placement.py`, in table order, the same table for both replicas; rounds 1-12: the contiguous ids
  9r..9r+8) and its `1/32` shard of the shared expert (dense FFN: its `1/32` shard of the 12288 intermediate) over all
  gathered rows, and the partial sums are reduce-scattered over the world back to the row slices, then all-gathered
  over the TP group. Round 13: the slot -> global id bookkeeping is one fp32 compare of the routing ids against the
  rank's `slot_ids` (`ops/moe.md`, "Expert placement (round 13)"); no replica slot, every kernel keeps E_L = 9.
- **mHC**: replicated in the TP group (every rank holds the 4 streams of its group's rows). Round 4: at decode (<= 16
  rows per rank: B / tp = 1 or 2) `hc_pre` / `hc_post` run as fused NKI kernels (`ops/mhc_nki.md`; same numerics, the
  bf16 mix keeps its fp32 accumulation), statically dispatched on the shape; prefill keeps the torch ops. Round 13:
  `hc_post` takes the fp32 sum of the cross-rank partials (one bf16 rounding at its output). Round 17: the block
  norms (input_layernorm, post_attention_layernorm) are folded into the mHC kernels and the attention block's hc_post
  into the FFN block's hc_pre: every layer region is `hc_pre_norm -> all_gather(tp) -> attention -> reduce_scatter(tp)
  -> hc_post_pre_norm -> all_gather(world) -> FFN -> reduce_scatter(world) -> hc_post` (`ops/mhc_nki.md`, "Fused norm
  and block boundary"); at decode sizes the first two are single NKI kernels (no torch rms_norm), at prefill sizes the
  exact torch sequence of before.
- **Head**: embedding and lm_head vocab-parallel over the TP group (154880 / 8 = 19360 rows per rank); embedding
  partials all-reduced; greedy = local (max, argmax) all-gathered and combined; sampling = full-vocab fp32 logits
  gathered to the host (exact top-k / top-p on CPU).
- **Latency decode layout** (`EngineConfig.decode_layout = "l64"`, `engine/l64.py`): the launch's 64 ranks hold two
  engines of the layout above (prefill halves: each prefills its own scheduler groups, `pgroups = dp x 2`) and ONE
  decode replica over all 64 ranks: residual streams replicated on every rank, attention at 2 heads per rank (TP32;
  ranks 32..63 recompute ranks 0..31's partial and stay out of the sums), every MoE / dense FFN as k-64 packed feature
  slices (rank r: features [32 r, 32 r + 32) of every expert and the shared expert, `ops/moe_slice.py`), the head
  vocab-parallel over 64 shards. 1 row: the whole step is one launch and each layer's cross-rank sums run inside the
  mHC boundary kernels (`ops/mhc_l64_nki.py`); R > 1 rows: one fp32 all_reduce per site in a column-block-major
  layout, the row-position-independent DSA kernel and the torch router (an MTP decoder: the fused R-row router +
  slice kernel), so a row's outputs do not depend on its
  position or batch mates. At a request's first decode step its KDA state and DSA caches move from its prefill
  half's pools into the latency pools (`L64Decode.handoff`, exact). MTP (C1, `EngineConfig.mtp_k` = 3,
  `engine/l64_spec.py`): each step is two launches, the verify (`r_vstep`: the k + 1 rows of the request, the KDA
  chain kernel from the request's input KDA slot with a snapshot per row, k + 2 KDA slots per request) and the draft
  (`r_spec_draft`: the acceptance on device, the MTP layer over the verify rows, k - 1 chained one-row steps on
  shared_head.norm(z), the next ids / positions / KDA slots), one iteration in flight and the host reading the
  acceptance one step late. The prefill halves fill the MTP layer's caches over the prompt (`r_mtp_fill`) and hand
  them off with the last hidden (`r_handoff_mtp`). R > 1 rows run without MTP. C1's two-chunk prompts prefill as one
  cross-half wavefront step (`EngineConfig.prefill_xhalf`): chunk 1 on half 0, chunk 2 on half 1 of the same DP group,
  and after each layer's attention region on half 0 one transfer region over the 64-rank launch copies that layer's
  state of the slot to half 1 (`r_xfer_kda` / `r_xfer_dsa`: an all_reduce in which every non-source rank contributes
  -0.0, so the copy is exact; also the MTP caches), which runs the layer one region behind; the handoff then reads
  half 1. The prefill halves never
  decode, so they load no decode-only weights (`EngineConfig.dp_decode`: no MoE decode copy slots): a rank holds
  20.91 GB of weights (14.72 GB prefill layout + 6.19 GB latency shards) of its 24 GiB LNC2 HBM.

## Numerics

BF16 activations; FP8 (e4m3, 128x128 block scales) weights stay FP8 in HBM and are dequantized to BF16 in-graph
(`ops.common.dequant`), except the decode MoE kernel, which applies the block scales to fp32 partial products of the
FP8 bytes (no re-quantization), and the prefill MoE kernel (rounds 15-16), which dequantizes each active expert's blocks
once per call on chip to the same bf16(fp8 x s) values; BF16 checkpoint weights stay BF16. fp32 islands follow the reference: norms, router (fp32
logits, sigmoid, bias), KDA state and recurrence, mHC weights (pre/post/comb, Sinkhorn), softmax statistics, indexer
scores. Exact model semantics: indexer top-512 pools + tail, no budget/window changes, no layer/expert skipping.

Round 13, cross-rank sums in fp32: every cross-rank partial is produced in fp32 at the source (the MoE routed part is
fp32 already; the shared expert / dense FFN shard and the KDA / DSA o_proj GEMMs keep their outputs fp32 by
`.float()` directly after the F.linear, which neuronx-cc compiles as an fp32 GEMM output, Tick 10; no cast op around a
collective), the world and TP reduce-scatters sum fp32 partials, and `hc_post` rounds once to bf16 after the sum. The
embedding's reduce-scatter stays bf16 (one nonzero shard per token: exact). The world reduce-scatter's summation order
differs by destination rank. Outputs are deterministic for one placement (round 12's Probe, with fp32 sums: the isolation
check's marginal prompt passes in every DP group, passkey misses 16 -> 10 of 256), but the same chunk in different DP groups
ends in KDA states that are not bit-equal, and a text can part there (glm-agentx-uc-c64 j45, j51). The prefill MoE layers'
partials are BF16 since i15 plan 30, and so is their world sum. On equal inputs a MoE layer's sum
differs between groups by about 6e-3, with fp32 sums throughout by 1.3e-7, and the runs part in both forms (j49).
A startup self-test after warm-up requires bitwise-deterministic prefill and decode steps
(`glmflash/service/selftest.py`, `run_determinism`).

## Op module conventions (`glmflash/neuron/ops/<family>.py`)

- Pure functions of device tensors with static shapes, traceable inside one `runtime.compile` region (fullgraph: no
  `.item()`, no data-dependent Python control flow, masks instead of dynamic shapes).
- `shard_<family>(ck, layer, rank, size) -> dict[str, Tensor]` builds one rank's weights on CPU from
  `glmflash.reference.weights.Checkpoint` (FP8 weights as `(w_fp8, scale_inv)` pairs, sliced on 128-row/col block
  boundaries; BF16 weights as BF16).
- Every op has a device test (`glmflash/neuron/tests/test_<family>.py`) against `glmflash/reference/ops` /
  `GLMReference` blocks with real weights (TP shards run per rank and combined on CPU), BF16 tolerance ~2e-2 rel.
- Every family has a benchmark (`glmflash/neuron/bench/bench_<family>.py`) writing JSONL rows to
  `logs/bench/<family>.jsonl`: `{kind, impl, phase, tokens, batch, context, tp, ep, dtype, latency_ms, pipelined_ms,
  device_ms, env}` timed with `runtime.device_bench` (NRT device time, one region per call). These rows seed the
  ServingStudioSim trn2 timing database.

## State and caches (per rank, per DP group)

- Slots: `S` request slots; slot 0 is scratch (padding rows write there). Requests own one slot.
- KDA per layer: `conv[S, K-1, 3*Hl*128]` bf16 (last 3 pre-conv q|k|v inputs), `ssm[S, Hl, 128, 128]` fp32.
- DSA per layer: contiguous per-slot caches `lat[S, Cmax, 512]` bf16, `ik[S, Cmax, 128]` bf16 (indexer keys after
  k_norm), `ig[S, Cmax, 128]` bf16 (k-pool gate scores). Position p of a request lives at `[slot, p]`.
  Round 3: `pk[S, Cmax/4, 128]` fp32, the pooled indexer key of pool j (tokens 4j..4j+3) at `[slot, j]`, written by
  the step that writes the pool's last token (prefill stores every pool of its context bucket, decode its own pool)
  and read by decode instead of re-pooling `ik`/`ig` (`ops/dsa.md`, "Pooled-key cache").
- Steps: a forward runs `B` rows-groups of `T` tokens each: prefill `B = 1` chunk of `T` tokens per DP group, decode
  `B` requests x `T = 1`. Inputs `slots[B]`, `start[B]` (absolute position of the first row), `n_valid[B]` (real
  rows; padded rows must not change any state), static context bucket `C >= start + T` (reads `[:C]`).
