# Fused decode mHC kernels (round 4)

Module `glmflash/neuron/ops/mhc_nki.py`; dispatch in `ops/mhc.py`; tests `glmflash/neuron/tests/test_mhc_nki.py`
(rows in `logs/mhc/fused.jsonl`); bench `glmflash/neuron/bench/bench_mhc_head.py --kinds mhc_pre,mhc_post --impls
torch,fused --N 1,2,4,8,16`; startup self-test `mhc_b8` / `mhc_b16` (`glmflash/service/selftest.py`).

## Why

At decode every rank runs `hc_pre` + `hc_post` on its own rows only (N = B / tp = 1 at bucket 8, 2 at bucket 16), four
times per layer: 180 calls per step. As torch ops each call is a chain of tiny instructions (an RMS norm, a
[N, 16384] x [16384, 24] projection, sigmoid / softmax, 39 Sinkhorn normalizations of [N, 4, 4], the collapse; then 4
FMAs) bound by per-op overhead: ~0.13 / ~0.06 ms per call, ~16 ms of every decode step, flat in N (Tick 4 region probe).

## Dispatch (static, no fallback)

`mhc.hc_pre(streams, w, mix_dtype=...)` / `mhc.hc_post(y, streams, post, comb)`:

| rows N per rank | mix_dtype | path |
|---|---|---|
| 1 .. 16 (`DECODE_MAX_N`) | bf16 (the engine's) | `hc_pre_fused` / `hc_post_fused`: one NKI kernel each (`hc_pre_tkg`, `hc_post_tkg`) on the LNC2 grid |
| > 16 (prefill: 256), or the fp32 mix | any | `hc_pre_torch` / `hc_post_torch`: the round-3 torch ops, unchanged |

The kernels are built at import time (`_PRE_K`, `_POST_K`, like `moe._FP8_ACTIVE`); a missing kernel raises (no
silent torch fallback). The constants are the config's (rms_norm_eps 1e-5, hc_eps 1e-6, 20 Sinkhorn iterations);
other values raise.

Load-time weights (`mhc.kernel_layout`, added to every `shard_hc` weight set, same values): `fnT` [128, 4*32*24] bf16
(fnT[part, (j, q, c)] = fn[c, j*4096 + part*32 + q]: the projection's contraction on the partitions) and `cst` [16, 48]
fp32 (every row base [24] | the scale of each coefficient). +0.77 MB per weight set, 69 MB per rank (45 layers x 2).

## Numerics (exactly `ops/mhc.py`, bf16 mix)

- **Layout.** A row's 4096 elements of each stream are spread over the 128 partitions (d = part * 32 + q), so every
  elementwise step uses 128 lanes; the per-row coefficients are computed with the rows on partitions ([N, 6, 4]).
- **RMS norm (fp32).** Per-partition sums of squares (VectorE, fp32), summed over the partitions and replicated on
  every partition by a ones matmul; mean = sum / 16384; rsqrt(mean + eps) on the fp32 ALUs (VectorE multiply-add,
  GpSimd rsqrt: the ScalarE rsqrt table is ~40000 ULP, ~5e-3 relative); normalized streams rounded once to bf16.
- **Mix projection (bf16 inputs, fp32 accumulation).** 128 accumulating matmuls into one fp32 PSUM tile [N, 24]
  (contraction over the partitions, one per (stream, q)). The torch bf16 path (`F.linear` in bf16) additionally rounds
  its output to bf16 before the coefficient math; the kernel keeps the fp32 accumulation (the documented semantics,
  closer to the fp32 reference: post 1-5e-4 vs 3-7e-4 relative to it, `test_mhc_nki`).
- **Coefficients (fp32).** z = mix * scale + base (multiply, then add, as the reference); pre = sigmoid(z) + hc_eps,
  post = 2 * sigmoid(z) (ScalarE sigmoid, 40 ULP); comb = softmax over the last axis (max-shifted like torch.softmax,
  ScalarE exp 400 ULP; x / s as x * reciprocal(s): the engines have no tensor-tensor divide) + hc_eps; then the same
  Sinkhorn sequence: one column normalization and 19 row / column pairs, each comb * reciprocal(sum + hc_eps) with the
  sum over the last axis (rows) or over a permuted view (columns), reciprocal on VectorE (fp32).
- **Collapse / post-mix (fp32, one bf16 rounding).** col = sum_j pre_j * x_j (in j order); hc_post
  out_i = post_i * y + sum_j comb[j, i] * x_j (in that order, as `hc_post_torch`): bitwise equal to the torch FMAs on
  the same coefficients (simulator and BIRSim). Round 13: `hc_post_tkg` loads y in its own dtype (fp32 or bf16); the
  engine passes the fp32 sum of the cross-rank partials, so the only rounding of the block output is the one bf16
  rounding of the result.
- **Exact broadcasts.** Per-row coefficients reach every partition through bf16 matmuls with 0/1 operands: the fp32
  value is split into three bf16 parts x1 + x2 + x3 = x (exact: 24 = 3 x 8 significand bits), each part is selected
  exactly (products with 1 or 0) and the parts are summed in fp32 PSUM, so no result depends on the precision of an
  fp32 matmul. The [N, N] identity that selects each row's coefficients is generated on chip (GpSimd affine_select).

## Device rules followed (and found this round, CPU-side)

- Static DMAs only (no runtime offsets, no loops); no stride-0 partition pattern (broadcasts on TensorE).
- No `nl.divide` (not a hardware ALU op: neuronx-cc BIR verification fails although the simulator accepts it).
- No reshape of a tile with N partitions (N may be 1: the reshape produces a partition step of 0, which the BIR
  verifier rejects): small tiles are allocated in their final shapes.
- Both LNC programs compute the coefficients (the norm needs every element); program p writes the d range
  [p * D / 2, (p + 1) * D / 2) of col / out and its own copy of the coefficients (the caller reads copy 0).

## Cost model (static; device time is the post-round probe's)

| kernel | N | DMA in / out | TensorE | VectorE (dependent chain) | other | projected |
|---|---|---|---|---|---|---|
| hc_pre | 1-2 | 32 KB/row streams + 768 KB fnT + 6 KB cst / 8 KB/row col + 0.2 KB coef | 3 (norm) + 128 (projection) + 3 (broadcast) matmuls | ~175 small instructions: Sinkhorn 39 x 4, softmax 7, norm 6, collapse 7 | ScalarE 2 (sigmoid, exp), GpSimd 2 (rsqrt, identity) | ~20-30 us (latency of the Sinkhorn chain) |
| hc_post | 1-2 | 16 KB/row streams + 4 KB/row y per program / 16 KB/row out per program | 3 matmuls (broadcast) | 9 (+4 split) on [128, N*4*16] | GpSimd 1 (identity) | ~6-10 us |

Today (torch): ~130 / ~60 us per call. Per step (180 calls): ~16 ms -> projected ~2.5-3.5 ms.

## Validation (CPU, `test_mhc_nki.py`; rows in `logs/mhc/fused.jsonl`)

| check | cases | result |
|---|---|---|
| NKI simulator vs fp32 reference (`reference.ops`), real weights | layers 3, 44; attn, ffn; N 1, 2, 4, 8, 16 | col 1.6-1.9e-3, post 1.1-4.5e-4, comb 1.7e-6-3.8e-5, hc_post output 1.6-1.7e-3 (tolerance 2e-2) |
| NKI simulator vs exact emulation of the stated semantics | same 20 cases | post <= 1.0e-7, comb <= 6.7e-8, col bitwise (<= 6e-5: a few bf16 ulps) |
| hc_post vs torch FMAs on the same coefficients | same 20 cases | bitwise equal |
| neuronx-cc NEFF + BIRSim | hc_pre / hc_post at N 1, 2, 16 | hc_pre vs emulation <= 2.8e-5, both program copies equal; hc_post bitwise |
| startup self-test emulated on CPU (`test_selftest_cpu.py`) | mhc_b8 (N 1, 8), mhc_b16 (N 2, 16), attn + ffn | 1.6-1.8e-3; a skipped Sinkhorn or post-mix -> FAIL code 35 |

## fp32 block output (round 13)

The engine's reduce-scatters sum fp32 partials (HANDOFF round 13), so `hc_post` receives an fp32 y. `hc_post_tkg`
allocates its y tile in y's own dtype (`ys = nl.ndarray(..., dtype=y.dtype)`): the same static DMA pattern (element
strides), the same FMA order and the one bf16 rounding at the output; the fp32 y doubles only the y read (4 -> 8 KB per
row and program). `hc_post_torch` already upcasts y. Validation: `test_mhc_nki.py` runs the kernel under the NKI simulator with
an fp32 y (real weights, N 1-16) bitwise against `hc_post_torch`; the startup self-test's mHC cases feed it the fp32 y.

## Fused norm and block boundary (round 17)

Two more kernels fold the block's RMS norm into hc_pre and the attention block's hc_post into the FFN block's hc_pre
(`mhc_nki.hc_pre_norm_tkg`, `hc_post_pre_norm_tkg`; dispatch `mhc.hc_pre_norm` / `mhc.hc_post_pre_norm` /
`mhc.hc_post_cf`). Every layer region body (KDA decode / prefill, DSA, FFN) is now

    hc_pre_norm -> AG(tp) -> attention -> RS(tp) -> hc_post_pre_norm -> AG(world) -> FFN -> RS(world) -> hc_post

| rows N per rank | mix | hc_pre_norm | hc_post_pre_norm | hc_post (the FFN block's) |
|---|---|---|---|---|
| 1 .. 16 (decode: 1 at B 8, 2 at B 16) | bf16 | one kernel: hc_pre + `C.rms_norm(col, w, eps)` in SBUF (col never reaches HBM) | one kernel: the attention block's hc_post over the FULL D in each program (each program writes its half of the new streams) + hc_pre_norm on the new streams held in SBUF | round 4's kernel |
| > 16 (prefill) or the fp32 mix | any | `hc_pre_torch` + `common.rms_norm` (today's sequence) | `hc_post_torch` + `hc_pre_torch` + `common.rms_norm` | `hc_post_torch` |

The coefficient handle `cf` is the kernel's `[P, N, 24]` tensor at decode sizes (pre | post | comb; the next kernel
reads copy 0's post | comb by access pattern) and the `(post, comb)` pair on the torch path. No fallback: a missing
kernel raises; the kernels are built for the config's constants (norm eps 1e-5, hc_eps 1e-6, 20 Sinkhorn iterations)
and other values raise.

**Math: bitwise the unfused kernels'.** The round-4 kernels were refactored into helpers (`_load_pre_consts`,
`_pre_coefficients`, `_collapse`, `_post_mix`) that hc_pre_tkg / hc_post_tkg call in their original order (traced under
the simulator, both programs' instruction streams are identical to round 14's, operand by operand), and the new kernels
call the same helpers; the post-mix is elementwise, so computing it over the full D in the [128, Q = 32] layout of
hc_pre gives the same values as hc_post_tkg's per-program halves. The norm (`_norm_rows`) follows `C.rms_norm`'s order:
xf = col (the bf16 collapse, upcast), fp32 sum of squares (per-partition reduce, then the exact cross-partition sum of
three bf16 parts by a ones matmul on every partition), r = rsqrt(sum / 4096 + 1e-5) on the fp32 ALUs (VectorE
multiply-add, GpSimd rsqrt: the ScalarE rsqrt table is ~5e-3 relative), xn = bf16(xf r), h = bf16(xn w) with the norm
weight read as [128, 32] (d = part * 32 + q: the [4096] weight as is). Only the sum's order differs from the compiled
torch norm (and the compiled torch rsqrt, if it is ScalarE's table, by up to ~5e-3 relative per row).

| check (`test_mhc_nki.py` (e)-(g), `test_selftest_cpu.py`) | cases | result |
|---|---|---|
| simulator: hc_pre_norm vs round 4's hc_pre kernel + torch rms_norm | layers 3, 44; attn / ffn; N 1, 2, 4, 8, 16 | coefficients bitwise; h bitwise (CPU torch norm) |
| simulator: hc_post_pre_norm vs hc_post_torch + round 4's hc_pre + torch rms_norm | the same | streams bitwise, coefficients bitwise, h bitwise |
| neuronx-cc NEFF + BIRSim | N 1, 2, 16, both kernels | bitwise round 4's hc_pre / hc_post kernels run by BIRSim on the same inputs (coefficients, both program copies, new streams); h bitwise the torch norm of round 4's col (BIRSim's ALU models differ slightly from the simulator's, so the comparison is BIRSim against BIRSim) |
| self-test emulation, mhc_norm_vs_torch | N 1, 2, 8, 16 x the engine's boundary / swapped weight sets | pass (rel vs fp32 ~3.3e-3 <= 2e-2, bitwise vs the torch composition on CPU); FAIL (code 60) for a skipped norm weight, a permuted norm weight, a skipped post-mix, a coefficient perturbed by 1e-6 |

**Startup self-test `mhc_norm_vs_torch` (codes 60 / 61 / 62, appended; runs before warm-up after
dsa_front_vs_torch).** The production region (`hc_pre_norm`, `hc_post_pre_norm`) against the compiled torch
composition the kernels replace (round 4's hc_pre kernel -> `common.rms_norm`, round 4's hc_post kernel -> hc_pre ->
`common.rms_norm`) on device, layer 3's weights, N 1 / 2 / 8 / 16, the fp32 block output y: every coefficient and
stream element bitwise equal (inf otherwise), h within rel 1e-2 of the compiled torch norm (its rsqrt precision is the
compiler's; the max ulp difference is logged), value = the max rel err against the fp32 reference (h, post, comb, new
streams, the next block's h, post, comb), passes at <= 2e-2 (CPU: ~3.3e-3).

### Timing: expected device time (and why)

Before (round 4-16 decode layer): hc_pre kernel, torch rms_norm, hc_post kernel, hc_pre kernel, torch rms_norm, hc_post
kernel: 4 kernel launches + 2 torch norm chains (~4-5 small XLA ops each over [1-2, 4096] rows: latency-bound, tens of
us per chain, as round 4 measured the torch mHC ops) and the attention block's new streams written to and read back
from HBM between its hc_post and the FFN's hc_pre. After: 3 kernels, no torch norm.

| per decode layer | expected device time | why |
|---|---|---|
| removed: 2 torch norm chains | ~-20 to -40 us | ~4-5 dependent XLA ops of ~2-5 us each per chain, on 1-2 rows |
| removed: 1 kernel launch + the streams' HBM round trip | ~-5 to -10 us | NKI custom-call overhead (launch + drain ~3-6 us) + N x 32 KiB written and re-read |
| added: the in-kernel norm (x2) | ~+2 to +4 us each | ~8 dependent instructions on [128, N, 32] tiles (one ones-matmul, one GpSimd rsqrt) after the collapse |
| added: hc_post over the full D in each program | < 1 us | [128, N, 4, 32] FMAs instead of [128, N, 4, 16] |
| **per layer** | **~-20 to -45 us** | |
| **per 45-layer decode step** | **~-0.9 to -2.0 ms** | of the ~3 ms the fused mHC costs today (the hypothesis: ~-0.4 to -1.2 ms) |

The Sinkhorn chain (~175 small VectorE instructions per hc_pre, ~20-30 us) stays the dominant mHC cost per kernel; the
fusion removes launches and torch chains, not that latency.

## Short-chain decode kernels (round 19, plan 1)

**Device profile of the retained kernels (job j9, NTFF, N 1, layer 5, one LNC2 core; warm executions).** Spans:
hc_pre_norm_tkg ~57 us, hc_post_pre_norm_tkg ~59 us, hc_post_tkg ~23 us (~139 us per layer at N 1). Inside
hc_pre_norm_tkg: ~8 us fixed preamble (semaphores, instruction loads, ACT table load), the 768 KB fnT load lands ~7 us
after it is issued (the projection waits for it), the 128 projection matmuls take ~3.3 us, the collapse / norm / broadcasts
~6 us, and the **Sinkhorn is the tail: 156 dependent VectorE instructions at ~0.18-0.2 us each = ~28 us** (half the span),
then ~4 us of coefficient store and teardown. Every VectorE instruction on these tiny tiles costs ~0.2 us whatever its
size, so the chain's cost is its instruction count. hc_post_tkg is almost all fixed cost (preamble, DMA, teardown).

**What fused20 changes (`hc_pre_norm20_tkg`, `hc_post_pre_norm20_tkg`, `hc_post20_tkg`; `mhc.DECODE_IMPL = "fused20"`):**
see the module docstring's round-19 block: the projection as K/B block matmuls whose diagonal is kept by a 0/1 mask
and summed by one exact ones-matmul, so the mix (and every coefficient) is replicated on all 128 partitions (no
`_broadcast_rows`); comb in an hc_eps-bordered [., 5, 5] tile so each normalization is reduce + reciprocal + multiply
(3 instead of 4; the DVE has no divide in tensor_tensor / scalar_tensor_tensor / tensor_scalar: ISA validation rejects
all three); the coefficient tensor [128, N, 24] is replicated so hc_post20 loads post | comb with one plain DMA; the
collapse and the block norm run on GpSimd / ScalarE / TensorE so they overlap the Sinkhorn on the Vector engine. All
20 Sinkhorn iterations stay. The math is the round-4 math; the projection's fp32 summation order differs, so the
coefficients differ from round 17's at fp32 rounding level (CPU simulator: <= 1.4e-6 elementwise, floor 1e-2).

**Self-test rebase (`selftest.mhc_norm_vs_torch`).** The production region now also runs block b's `hc_post_cf`;
the reference region runs the round-4 kernels on the production region's own intermediate inputs; exact checks:
coefficients replicated bit for bit, both new streams bitwise the round-4 hc_post kernel on the same coefficients,
coefficients within MHC_COEF_LIMIT = 1e-5 (elementwise, floor 1e-2) of round 4's on the same streams, h within 1e-2
of the torch norm; value = max rel err against the fp32 reference chain (CPU ~3.3e-3 <= 2e-2). The coefficient fault
of the CPU fault test is now 1e-4 relative (round 17's 1e-6 is inside the summation-order difference); the faults
gained a skipped third kernel (post_cf) and one partition's coefficient copy perturbed by 1e-6.
`glmflash/neuron/bench/bench_mhc_selftest.py` runs these cases and faults on device as a command job.

**Bound of what kernel-internal changes can reach.** Fixed preamble + teardown ~12 us per kernel (x3), the fnT DMA
wait, and a Sinkhorn of >= 117 dependent ~0.2 us instructions (x2 kernels) put the three kernels' floor near
~100 us per layer at N 1 against the retained ~139 us: a 0.5x target is out of reach without removing a launch
(folding hc_post into the next hc_pre, plan item 5) or moving the Sinkhorn off the kernel's critical path.

**Measured (job j18, commit 1f3c873, one LNC2 core, layer 5, `bench_mhc_head` device_ms = NRT device time, median of
20; the same seeded inputs for both impls in the same job; outputs mhc.jsonl sha256 d094664e...).**

| N | kind | fused17 (retained) | fused20 | |
|---|---|---|---|---|
| 1 | mhc_pre (hc_pre_norm) | 56.8 us | 54.0 us | |
| 1 | mhc_boundary (hc_post_pre_norm) | 59.0 us | 56.1 us | |
| 1 | mhc_post (hc_post_cf) | 23.1 us | 19.5 us | |
| 1 | **sum** | **138.9 us** | **129.6 us** | **0.933x** |
| 2 | mhc_pre | 63.1 us | 58.7 us | |
| 2 | mhc_boundary | 68.1 us | 64.6 us | |
| 2 | mhc_post | 29.6 us | 21.7 us | |
| 2 | **sum** | **160.8 us** | **145.1 us** | **0.902x** |

On-device self-test (same job, `bench_mhc_selftest`): the 8 mhc_norm_vs_torch cases pass (max rel vs fp32
3.4e-3, coefficients within 7.9e-7 of round 4's, streams bitwise, partitions equal), all 6 faults score inf.
The plan's 0.5x target is not met: the fixed per-kernel cost and the >= 117-instruction Sinkhorn chain bound the
kernel-internal route (see the bound above).

## Decode: the FFN hc_post folded into the next attention entry (glm-gpu-01 plan 5)

`engine.DECODE_FOLD_POST` (default True; decode block regions only): each layer's FFN block ends at its fp32 world sum
y with its streams s and coefficients cf2, and the next layer's attention entry runs `mhc.hc_post_pre_norm(y, s, cf2,
w["hc"]["attn"], w["hc"]["in_norm"])` (at decode sizes `hc_post_pre_norm20_tkg`, the kernel the attention -> FFN seam
already runs) instead of `hc_post20_tkg` and then `hc_pre_norm20_tkg`; across a block seam the region returns (y, s,
cf2) and the next block's first layer runs the fused entry; the last block ends with the last layer's hc_post. 44
fewer mHC launches per 45-layer step; one [N, 4096] fp32 y and one [128, N, 24] cf per seam cross the region
boundary instead of the streams (KBs). CPU: `test_plan5_fold_seam_bitwise_hc_post_then_hc_pre_norm` (the kernel
pair vs the fused kernel: streams, h, coefficients bitwise, layers 3 / 44, N 1-16), tests/test_plan7_decode_blocks.py
(fold on / off bitwise the per-layer regions; one hc_post per step).

Device (j16, both replicas, service-path pipelined decode, ctx 8704, one configuration per launch, head / fold /
head / fold, rank medians of 60 steps): 16 rows 40.986 / 40.621 / 40.996 / 40.608 ms per step (-0.37 to -0.39 ms),
8 rows 33.061 / 32.644 / 33.049 / 32.672 ms (-0.38 to -0.42 ms); device busy per step 40.58 -> 40.24 / 32.94 ->
32.53 ms. Every rank's final streams after 6 sync steps and every timed step's ids are bitwise the head's (64 / 64
ranks, both row counts). j13 (both configurations' regions loaded in one process) ran out of device memory at the pool
reset: one decode configuration per process.

## Prefill kernels (plan 15)

`mhc_prefill_nki.py`: the prefill attention region's three mHC calls (the previous layer's FFN `hc_post_cf`,
`hc_pre_norm`, and `hc_post_pre_norm` after RS(tp)) as NKI kernels at the engine's 512 rows per rank (`mhc.prefill_fused`:
256 <= N <= 512, N % 256 == 0, bf16 mix; `PREFILL_IMPL = "torch"` is the named control, no fallback).

**Layout: rows on partitions.** The decode kernels put d on partitions and N in the free dimension; at N = 512 that
needs N x 32 KB per partition and moves the streams in 64 B descriptors. The prefill kernels give program p (LNC2 grid
2) rows [p N/2, (p + 1) N/2) in 128-row tiles, one row per partition, the 4 x 4096 stream elements of the row in the
free dimension (32 KB contiguous per partition per tile). Every per-row coefficient is then a per-partition scalar
operand ([128, 1]): no broadcast tensors, no cross-partition reductions, and all math is row-local (isolation).

| kernel | per 128-row tile |
|---|---|
| `hc_post_pf(y, streams, coef)` | 2 column chunks of 2048: out_i = post_i * y on ScalarE (activation copy, per-partition scale), then 4 VectorE `scalar_tensor_tensor` (x_j * comb[j, i]) + acc, the last writing bf16 |
| `hc_pre_norm_pf(streams, fnT, cst128, nw)` | sum of squares (ScalarE square + reduce per stream), r = rsqrt (VectorE / GpSimd fp32), xn = bf16(x r) per stream (ScalarE / GpSimd), 128 TensorE transposes of [128 rows, 128 k] blocks read with a stride-32 free-dim pattern so that k = j D + part 32 + q matches the load-time `fnT` layout, 128 accumulating matmuls into one fp32 PSUM tile [128 rows, 24]; z / sigmoid / `_sinkhorn20` with N = 1 (fused20's tiles, one row per partition); collapse (`_collapse20`'s N == 1 form); the block norm in `C.rms_norm`'s order; h and coef [N, 24] (pre / post / comb row-major) out |
| `hc_post_pre_norm_pf(y, streams, coef_in, fnT, cst128, nw)` | hc_post_pf into an SBUF tile (also stored), then hc_pre_norm_pf on it (no HBM round trip) |

Bench-only variants `hc_post_pf_tt` (all VectorE, the decode kernels' tensor_scalar + tensor_tensor form) and
`hc_post_pf_gp` (output stream 3 on GpSimd) compute the same FMAs.

**Numerics.** The new streams are bitwise `mhc.hc_post_torch` on the same coefficients (fp32 product, fp32 sum per
step, one bf16 rounding). The coefficients follow the decode kernels' semantics (bf16 mix inputs, fp32 accumulation);
today's torch prefill path rounds the mix output to bf16, so the coefficients differ from it within tolerance
(simulator, real layer 3 / 44 weights: post / comb within 2e-6 / 2e-7 of the exact emulation; vs the fp32 reference
post 2-4e-4, comb <= 3e-5, h 2.9e-3; the torch bf16-mix path: post 3-5e-4, comb <= 8e-5). Deterministic (static DMAs,
fixed order, no atomics).

**Validation.** `tests/test_mhc_prefill_nki.py` (simulator at N 256 / 512 on real weights; isolation and determinism;
dispatch; NEFF + BIRSim of the three kernels at N 256: post / boundary streams bitwise, coefficients within 1e-4 of the
emulation, BIRSim modelling the hardware activation tables). Startup self-test `mhc_prefill_vs_torch`
(`service/selftest_mhc_prefill.py`, codes 90-92, registered by one appended line in selftest.py; run after the other
device cases): N 512, both weight orders, against the compiled torch composition on the production's intermediate
inputs (streams bitwise, coefficients <= 2e-2 x max(|c|, 1e-2) from the torch path, h <= 1e-2 from the torch norm,
<= TOL vs fp32); `python -m glmflash.service.selftest_mhc_prefill` runs it on one core. The region compile gate
(`scripts/region_compile_gate.py` cases `attn_kda`, `attn_dsa`: plan 27's production prefill attention regions)
compiles them with the kernels (step 2 below).

**Measured (job j39, commit 3c47ddf, one LNC2 core, layer 3, N 512, fp32 y; NRT device ms, median of 30, all arms in
one profile session split into per-arm blocks; mhc_region.json sha256 b2f18190...).**

| op | torch (today) | pf kernels | |
|---|---|---|---|
| hc_post_cf (hc_post) | 0.370 ms | 0.206 ms (tt 0.290, gp 0.345) | 0.56x |
| hc_pre_norm | 0.287 ms | 0.267 ms | 0.93x |
| hc_post_pre_norm | 0.648 ms | 0.407 ms | 0.63x |
| **the three in one region** | **1.306 ms** | **0.858 ms** | **saving 0.448 ms** |

On-device numerics (same job): hc_post_pf (and tt / gp) and the boundary's streams bitwise `hc_post_torch` (CPU) on the
kernels' coefficients, and the compiled torch hc_post bitwise too; the boundary's (h, coef) bitwise hc_pre_norm_pf on
its streams; coefficients vs the exact emulation post 2.2e-5, comb 2e-7, h 1.6e-4; vs fp32 post 3.0e-4 (torch path
3.0e-4), comb 3.1e-6, h 2.9e-3 (torch 1.7e-3); the region equals the op chain bitwise, is deterministic over 3 calls
and row-isolated. Against the plan's own bar (saving >= 0.45 ms, GO <= 0.55 ms) this is a kill by 2 us; the run's
kernel bar (>= 2% of the kernel's own time, composed not slower) is met, so the lead continued the plan.

**Step 2 (job j41, commit de8fcec, same bench + the self-test + the region gate).** `hc_pre_norm_pf2`: the tiles
software-pipelined (every tile's streams loaded and projected before any tile's collapse / norm / Sinkhorn, so one
tile's TensorE / ScalarE work overlaps the other's VectorE chain) and the two GpSimd steps (xn of odd streams, h = xn w)
on VectorE: **0.188 ms vs 0.267 ms**, bitwise equal to hc_pre_norm_pf on device (h and coef). It is now the production
hc_pre_norm_pf (`mhc.hc_pre_norm_pf(variant="pipe")`, the default; "base" is the bench control). j41 repeated j39's
numbers (torch region 1.307, per-tile pf region 0.858 ms) and every numerics check; with the pipelined pre kernel the
region's ops sum to 0.206 + 0.188 + 0.406 = 0.800 ms (expected region ~0.78 ms, saving ~0.53 ms; not re-measured as a
region). The self-test (2 cases) passed on device at 3.3e-3 (fault inf). The region gate compiled plan 27's
production prefill regions with the kernels (attn_kda M 16384: 61.5 s, attn_dsa M 16384 C 8192: 148.6 s), 0 kernel
spills, layer spills 0 (region SB spills: 23 / 1307 tensors, the XLA tensors of the region). The same gate run
device-free on the final tree (hc_pre_norm_pf2 in production): both compile, 0 kernel spills (SB spills 26 / 1302).

## Latency layout (l64) boundary kernels (`mhc_l64_nki.py`)

Decode mHC kernels of the 64-rank latency layout (`decode_layout="l64"`, profiles C1 / C2 / C4; wired in a later PR).
Ported from the glm-8k1k-c1 / glm-8k1k-c1-mtp campaigns (glm5-trn2 00974375) with only the served variants.

**Design.** One mHC launch per site; the cross-rank sum of each attention / FFN partial runs inside the mHC kernel that
consumes it, and the previous site's Sinkhorn runs under that collective:

| kernel | where | does |
|---|---|---|
| `hc_pre_norm20z_tkg` | block entry | fused20's `hc_pre_norm20_tkg` without the Sinkhorn: coefz = pre, post, raw comb logits |
| `gpost_pre_norm20z_tkg` | every seam (attention -> FFN, FFN -> next attention) | all-reduce + deferred Sinkhorn + hc_post + the next block's hc_pre_norm without its Sinkhorn |
| `gpost20_tkg` | block end | all-reduce + deferred Sinkhorn + hc_post |
| `gsum_tkg` | MTP layer | the all-reduce alone |

- The all-reduce is `nki.collectives.all_reduce(add)` over groups of n contiguous ranks: n 32 at attention sites (the
  two TP32 halves hold the same partials), n 64 at FFN sites. At N > 1 rows it reduces a column-block-major copy of
  the partial (16-column blocks), so a row's reduction order does not depend on its position or its batch mates.
- The deferred Sinkhorn has no dependency on the collective's DMAs, so VectorE runs it during the all-reduce. In the
  XLA graph this overlap never happens: neuronx-cc schedules graph work after an all-gather, never inside it. At N 2..4
  the Sinkhorn runs once with row n on partitions 32n..32n+31, then an exact selection matmul broadcasts each row's
  comb to every partition (bitwise the replicated one, whose cost grows with N).
- hc_post computes the four y-independent products first. The next block's projection reads the bf16 post-mix
  streams directly, with the RMS scale folded into z = (mix * rs) * scale + base. The block norm takes
  sum(col^2) = pre^T G pre from the 4 x 4 Gram matrix of the streams, which is built while TensorE runs the
  projection. Only xn = bf16(col * r) and h = bf16(xn * w) follow the collapse. N 1 uses projection block 8 and
  takes rs from trace(G). N > 1 uses block 16 (8 above 8 rows), computes rs per row off VectorE, and extracts the
  diagonal in two stages.

**Numerics.** The new streams and the block-end output are bitwise fused20's on the summed partial. The coefficients
are within ~5e-7 of the fp32 reference, against ~1e-3 for fused20, whose error comes from rounding the normalized
streams to bf16. h is within ~2.9e-3 of the reference, the same as fused20. r comes from the fp32 collapsed row; its
quadratic form loses precision when the streams cancel in the collapse: 1e-4 at |col| / |x| ~ 3e-2. mHC's positive
mixes do not cancel like that.

**Measured (Trn2, campaign jobs; C1 chained step on 64 ranks at ctx ~8700 unless noted).**
- glm-8k1k-c1 j14: folding the FFN hc_post into the next layer's boundary: 14.883 -> 14.675 ms.
- j17: the Sinkhorn as its own kernel between the site kernel and the in-graph all-gather is slower,
  14.678 -> 16.524 ms. The engines idle through every all-gather, so the collective moved into the kernel.
- j25: in-kernel collective. Fold baseline 14.665 ms, HBM all-gather 13.982 ms, all-reduce 12.337 ms; the service
  loop goes 16.40 -> 13.91 ms. Deterministic and rank-equal. The SBUF all-gather crashed with a DGE out-of-bound
  access.
- j19-j24 toolchain findings, both handled in the module:
  - `wrap_nki` reports no collectives, so `install_collective_detection` flags these kernels for lite.
  - Lite's NKI cache key ignores closures. In j23 every factory `gsum` ran the first one compiled, so each n now gets
    its own `__qualname__`.
- j35: post-all-reduce chain on VectorE, 10.959 -> 10.622 ms, ids bitwise. j39: rs folded into z,
  10.622 -> 10.443 ms; coefficients vs fp32 2.5e-7 on device (fused20 7.0e-4). j41: Gram-form norm with trace rs and
  projection block 8, 10.457 -> 10.241 ms.
- glm-8k1k-c1-mtp j10, iteration of the 4-row verify + drafts: the verify's sums moved into these kernels at N 4
  (21.80 -> 18.21 ms; verify 19.34 -> 15.81 ms), then the MTP layer's sums too (`gsum`, -> 17.92 ms).
- j18 NTFF: at N 4 the boundary kernel is VectorE-bound, ~59 us per call against ~37 us at N 1; the replicated
  Sinkhorn alone is 28.9 us against 20.6 us.
- perf-sim only, not yet measured on device: the spread Sinkhorn takes the N 4 boundary call from 54.6 to 48.0 us;
  the N > 1 projection and norm forms then take it from 48.0 to 40.6 us.

**Dropped.**
- The l64 / l64p variants of fused20 (chunked fnT, PSUM Sinkhorn): no change in j12.
- The split Sinkhorn kernel `comb20` and its z-boundary kernel (j17).
- The SBUF / HBM all-gather modes and their tree sum (j25).
- The GpSimd chain and the `_norm_rows` variants (j35).
- The rs-fold add-ons (j39: no gain) and the norm variants without trace or block 8 (j41).
- The replicated Sinkhorn at N 2..4.
- The probe and diagnostic kernels.

**Tests** (`neuron/tests/test_mhc_l64_nki.py`, NKI simulator with a 1-rank all-reduce, plus BIRSim):
- Entry, block end and boundary streams bitwise against fused20.
- Coefficients and h against the fp32 reference over 24 seeds.
- r under cancellation.
- 4 simulated ranks: exact group sums, and the boundary on the in-kernel sum.
- Distinct cache keys and collective detection.
- NEFFs at world 64.
