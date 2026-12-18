# KDA (Kimi Delta Attention) op family

`glmflash/neuron/ops/kda.py` mirrors `GLMReference.kda_block` (glmflash/reference/model.py) for one TP rank.
Tests: `glmflash/neuron/tests/test_kda.py` (results in `logs/kda/test_results.jsonl`, logs `logs/kda/test_L*_tp*.log`).
Benchmarks: `glmflash/neuron/bench/bench_kda.py` -> `logs/bench/kda.jsonl`. Measured 2026-11-16 on trn2, LNC=2,
Neuron SDK 2.33 image (`scripts/nrun.sh`), logical cores 8-15, while other agents were compiling (load avg 50-100).

## API

```python
w = shard_kda(ck, layer, rank, tp)          # CPU tensors; move with ops.common.to_device(w, dev)
partial, conv, ssm = kda_prefill(x, w, conv, ssm, n_valid)       # one region (runtime.compile)
partial, conv, ssm = kda_decode(x, w, conv_pool, ssm_pool, slots) # one region (round 11: pools + slots; the caller
                                                                 # writes conv_pool[slots] = conv, ssm_pool[slots] = ssm)
                                                                 # round 17: one fused kernel from x (impl "nki")
```

| arg | prefill | decode |
|---|---|---|
| x | `[T, 4096]` bf16, T = static bucket, rows >= n_valid are padding | `[B, 4096]` bf16 |
| conv | `[3, 3C]` bf16 | round 11: the pool `conv_pool [S, 3, 3C]` bf16 (before: the gathered `[B, 3, 3C]`) |
| ssm | `[Hl, 128, 128]` fp32 | round 11: the pool `ssm_pool [S, Hl, 128, 128]` fp32 (before: `[B, Hl, 128, 128]`) |
| n_valid / slots | int32 0-d device tensor (0..T) | round 11: `slots` int32 `[B]` (row b's slot) |
| returns | `partial [T, 4096]` fp32 (round 13; bf16 before), new conv, new ssm (same shapes) | `partial [B, 4096]` fp32 (round 13), new conv `[B, 3, 3C]`, new ssm `[B, Hl, 128, 128]` |

`Hl = 64 / tp`, `C = Hl * 128`. `partial` is this rank's o_proj partial sum: the caller reduce-scatters (sums) it over
the TP group; round 13: in fp32 (see "fp32 o_proj partials (round 13)"). Both functions take `barrier=` (default `True`); `IMPLS` documents the implementations. Prefill (round 9):
`impl="nki"` (the default, no flag: the NKI kernel of "NKI prefill kernel (round 9)" below), `impl="torch"` (the
torch chunk-64 path of this document, the named control) and `impl="torch", barrier=False` (`torch_nobarrier`, the
cliff baseline). Decode: round 11 `impl="nki"` (the default, no flag: "NKI decode kernel (round 11)" below), `torch`
(the round-10 block, gathering `pool[slots]`; the control and the self-test reference) and `torch_nobarrier`. Round 10:
the numerical reference of `impl="nki"` is `impl="torch"` as neuronx-cc compiles it ("Numerical reference (round 10)"
below).

### Sharding (`shard_kda`)

Rank r owns heads `[r*Hl, (r+1)*Hl)`. Keys:

- `w_in [3C + Hl + 256, 4096]` bf16: q_proj | k_proj | v_proj rows of the rank's heads, b_proj rows of the rank's
  heads, f_a_proj (replicated, 128 rows), g_a_proj (replicated, 128 rows). One GEMM per token block.
- `f_b [C, 128]`, `g_b [C, 128]` bf16 (rank's rows); `o_proj [4096, C]` bf16 (rank's input columns).
- `conv [4, 3C]` fp32, tap-major (`conv[j, c] = ckpt_weight[c, 0, j]`), channels q | k | v of the rank's heads.
- `A_log [Hl]` fp32, `dt_bias [C]` fp32, `o_norm [128]` bf16.

Valid tp: any divisor of 64 (tested 4, 8, 16). Per-rank weight bytes at tp=8: 27.9 MB w_in + 8.4 MB o_proj + 0.5 MB.

### State layout (= reference `LayerState`, restricted to the rank's heads)

- `conv [3, 3C]` bf16: the last 3 RAW (pre-conv) projection outputs, oldest first, zeros at sequence start;
  channels q heads | k heads | v heads of this rank. The full-model conv `[3, 3*8192]` is
  `stack(rank convs .view(3, 3, Hl, 128), dim=2)`. In the engine's DESIGN.md pool `conv[S, K-1, 3*Hl*128]` this is
  exactly one slot.
- `ssm [Hl, 128 (k), 128 (v)]` fp32 (reference layout; the rank's heads are a contiguous slice of the 64).
- A slot must be zeroed before a request's first prefill chunk (the ops take the state explicitly; they do not
  gather/scatter pools; see "Open issues" for pool I/O advice inherited from GDN).

### Numerics

- In-projection GEMMs bf16 (fp32 accumulate, bf16 out, as the rest of the engine). The conv runs in fp32 on the
  bf16 projections; SiLU, l2norm (eps 1e-6 inside the sqrt), the gate `-5 sigmoid(exp(A_log) (f_b(f_a x) + dt_bias))`,
  `beta = sigmoid(b)`, the whole recurrence/chunk core, and the gated RMSNorm (eps = rms_norm_eps 1e-5) are fp32.
  The core output enters o_proj as bf16; round 13: the o_proj GEMM output is kept fp32 (the partial).
- The gate GEMM products `f_b(f_a)` and `g_b(g_a)` (bf16 operands): the source reads `F.linear(...).float()`, a bf16
  rounding of the product, and CPU torch performs it; the COMPILED region (neuronx-cc, on device) keeps both products
  fp32 (Tick 10). The device path, and with it the engine's validated numerics, is the compiled one: see "Numerical
  reference (round 10)".
- Prefill padding: rows >= n_valid get `g = 0, beta = 0` (`S*exp(0) = S`, update `beta*(...) = 0`: an exact
  identity on the state) and the conv state is the last 3 VALID inputs (`n_valid < 3` mixes in the old state).
  Padded output rows are finite junk.

## Algorithm

**Prefill core (`kda_chunked`)**: chunk-64 WY form, intra-chunk work batched over all chunks, a Python loop over
the T/64 chunks only (unrolled at trace time); no loop over tokens.

- KDA's decay is per channel, so the pair matrices `L_ij = beta_i sum_d k_id k_jd exp(G_id - G_jd)` (i > j) and
  `QK_ij = sum_d q_id k_jd exp(G_id - G_jd)` (i >= j) cannot be a plain scaled matmul: within a chunk `G` spans up
  to 64 * 5 = 320 (g >= -5 per token), so `exp(G_i) exp(-G_j)` overflows fp32. They are built per 16-column
  sub-block J with reference row r_J (first row of J): row factor `exp(min(G_i - G_r, 0)) <= 1`, column factor
  `exp(G_r - G_j)` in `[1, e^75]`. For i >= j the product is the exact decay and both factors are finite, so each pair
  matrix is 4 batched `[64, 128] x [128, 16]` matmuls (entries above the diagonal are masked by `where`). CPU fp64
  check against the token recurrence: rel 1e-6 (o) / 5.5e-6 (S) even with g ~ U(-5, 0) on every channel.
- `(I + L)^-1`: recursive block doubling (Schur merge) `Inv <- Inv - Inv (L o Off_bs) Inv` for bs = 1..32: exact,
  12 batched 64x64 matmuls, no powers of L.
- **The nilpotent power product `(I - L)(I + L^2)(I + L^4)...(I + L^32)` (suggested in the task) is exact on paper
  but numerically unusable on real data**: layer 0, tp=8, T=64 real inputs gave ssm rel err 0.12 on device (head 19:
  1.76 even in fp32 on CPU; with an exact triangular solve the same head is 2e-3). Powers of L grow and cancel. The
  device test log of that version is kept as `logs/kda/test_results_productinverse_FAILED.jsonl` (2/17 passed, every
  continuation failed with ssm rel 2.5-28). It is kept in the module as `unit_lower_inverse_product` for reference
  only.
- State loop per chunk: `v' = U - W S`, `o = (q e^G) S + QK v'`, `S = e^{G_last} o S + (k e^{G_last - G})^T v'`
  (`U = Ainv (beta v)`, `W = Ainv (beta k e^G)`; every exponent <= 0).

**Decode**: `[k e^g; q e^g] @ S` (one batched matmul reads S once), `u = beta (v - k^T S')`,
`o = q^T S' + (q.k) u`, `S <- e^g o S + k u^T`.

## Region structure (performance) and compiler findings

Everything is ONE compiled region, but neuronx-cc 2.28 schedules the naive single region very badly. Findings (all
device ms from `runtime.device_bench`, real layer-0 shard of rank 0; probes in `logs/kda/probe_*.log`,
`logs/kda/policy_search.jsonl`):

- **Cross-stage fusion cliffs.** The stages are cheap in isolation (tp=8, T=2048: in-proj GEMM 0.46, conv 0.33,
  l2norm/gate prep 0.25, chunk core 1.8-2.1, output ~0.3), but the plain single region took 16.7 ms (T=512: 15 ms,
  T=1024: 32 ms; tp=16 T=512 11 ms) and the timings were not monotonic in T. NKI HBM->HBM copies
  (`fusion_barrier`, the GDN trick) between stages fix most of it, but only with barriers at ALL of: after the
  in-projection, after conv+SiLU, around the core (inputs and output). Partial barrier sets were often WORSE than
  none (tp=8 T=2048: core-only barriers 49 ms, conv+core 16.5 ms, conv-only 8.1 ms, in+conv+core 5.8 ms).
- **Head-major core I/O** (`hm`: transposes before the core barriers): 5.8 -> 5.3 ms (tp=8 T=2048).
- **Conv-state index gather** (`full[arange(3) + n_valid]`, a data-dependent gather from the conv input) wrecked
  the tp=4 (Hl=16) schedule: tp=4 T=2048 37-38 ms with all barriers; replaced by a one-hot `[3, 3+T] x [3+T, 3C]`
  matmul (`onehot`; exact, one non-zero term per output): 11.4 ms. At tp=8/16 the two are equal.
- **Size cliff**: with Hl x T >= 32768 (tp=4 T=2048, tp=8 T=4096) the region slowed down 3-7x again (tp=8 T=4096:
  20 ms nobarrier, 130 ms with core-only segmentation). Running the whole pipeline in unrolled token blocks of
  `BLOCK_HT // Hl` rows (`blk`, BLOCK_HT = 16384: 1024 / 2048 / 4096 rows at tp 4 / 8 / 16; conv/ssm state handed
  over through barriers; per-block n_valid = clamp(n_valid - t0, 0, rows)) makes the cost linear in T
  (tp=8 T=4096 11.0 ms = 2 x 5.5). Splitting only the core into segments did not help (tp=4 T=2048 96 ms).
- Decode: the plain region was 2-8x slower than its parts (tp=8 B=1 0.59 ms vs 0.07 GEMM + 0.03 recurrence +
  0.04 output; B=128 8.9 ms). Barriers after the in-projection and around the recurrence: B=1 0.14, B=64 0.74,
  B=128 2.1 ms (tp=8).
- Default = all of the above (`PREFILL_BARRIERS = ("in", "conv", "core", "hm", "onehot", "blk")`). Policy search rows
  for the alternatives are in `logs/kda/policy_search.jsonl`.
- Compile: prefill ~12-20 s at T <= 512, ~20-30 s at T = 1024, ~40-60 s at T = 2048, ~60-90 s at T = 4096 (unrolled
  T/64-step loop; tp-independent to first order); decode ~4-10 s. See the first-call table below (some entries were
  cache hits from the tests).

Errors hit (none of them in the shipped code paths):

- `RuntimeError: Detected non-contiguous slicing for requested Device Tensor. We do not currently support
  non-contiguous slicing for Device Tensors.` (eager slicing of a region output in a probe; slice inside regions).
- `NRT:nrt_allocate_neuron_cores Logical Neuron Core(s) not available - Requested:lnc12-lnc12 Available:0 ...
  (cores busy, ret=-16)` -> `RuntimeError: The PyTorch Neuron Runtime could not be initialized` when two of my
  processes targeted the same core.
- No neuronx-cc compile failure was hit by any KDA region (prefill T in 64..4096, decode B in 1..128, tp 4/8/16).

## Correctness (device vs fp32 CPU reference, real weights)

`python -m glmflash.neuron.tests.test_kda --layers L --tp N` (one logical core, every rank's shard run sequentially,
partials summed on CPU, rank states concatenated by head). Inputs: `rms_norm(embed(random ids))` with the layer's
input_layernorm. 19 cases per (layer, tp):

- seqA fresh: prefill 64 -> 2048 (non-zero state) -> 200 in a 256 bucket -> 2 valid rows in a 64 bucket -> 4
  decode steps (B=1); seqB fresh 200/256; seqC fresh 1500/2048 (at tp=4 the padding starts inside the second
  token block); seqD fresh 64; batch decode B=3 (rows carry seqB, seqD, seqA states) x 2 steps, each row checked
  against its own reference sequence;
- padding: bucket 256 with n_valid 200, padding rows random vs zero -> conv, ssm and valid output rows BITWISE
  equal; n_valid = 0 -> conv and ssm bitwise unchanged;
- conv semantics: after every prefill the conv state equals the CPU bf16 q|k|v projections of the last 3 valid
  inputs (`conv_sem`), and NOT the one-row-shifted version (`conv_shift` > 0.1).

Tolerances: output and ssm rel L2 <= 2e-2, conv rel L2 <= 1e-2. Final code: **95/95 cases pass**. Max rel L2 errors
over the cases:

| layer | tp | prefill out | prefill ssm | decode out | decode ssm | conv (vs fp32 ref) | conv_sem (vs bf16 proj) | padding bitwise |
|---|---|---|---|---|---|---|---|---|
| 0 | 4 | 2.85e-3 | 1.79e-3 | 3.00e-3 | 1.79e-3 | 1.67e-3 | 6e-5 | pass |
| 0 | 8 | 2.86e-3 | 1.82e-3 | 2.99e-3 | 1.81e-3 | 1.67e-3 | 4e-5 | pass |
| 0 | 16 | 3.01e-3 | 1.82e-3 | 2.95e-3 | 1.83e-3 | 1.68e-3 | 5e-5 | pass |
| 4 | 4 | 3.52e-3 | 2.39e-3 | 3.83e-3 | 2.39e-3 | 1.67e-3 | 8e-5 | pass |
| 4 | 8 | 3.55e-3 | 2.38e-3 | 3.80e-3 | 2.37e-3 | 1.67e-3 | 6e-5 | pass |

The conv error vs the fp32 reference is the bf16 rounding of the state (the spec stores it in bf16). Errors do not
grow along the 2048 + 266 + 4 + 2 token sequence. The `conv_sem` residual (~5e-5) is device-vs-CPU bf16 GEMM
rounding of the projections, not a semantic difference.

## Timing

Prefill, device ms (`torch` / `torch_nobarrier`):

| tp (Hl) | T=128 | T=256 | T=512 | T=1024 | T=2048 | T=4096 |
|---|---|---|---|---|---|---|
| 4 (16) | **0.893** / 1.2 | **1.39** / 1.56 | **2.57** / 3.82 | **5.27** / 7.34 | **9.95** / 24.3 | **20** / 31.3 |
| 8 (8) | **0.535** / 2.86 | **0.832** / 2.04 | **1.49** / 14.9 | **2.74** / 31.8 | **5.5** / 16.7 | **10.8** / 20.1 |
| 16 (4) | **0.346** / 1.73 | **0.553** / 0.523 | **0.903** / 11.3 | **1.67** / 21.9 | **3.09** / 4.95 | **6.15** / 6.88 |

Prefill, `torch`, wall ms (runtime.bench synced latency):

| tp | T=128 | T=256 | T=512 | T=1024 | T=2048 | T=4096 |
|---|---|---|---|---|---|---|
| 4 | 1.28 | 1.87 | 3.39 | 6.04 | 11 | 20.9 |
| 8 | 0.981 | 1.27 | 2.1 | 3.38 | 6.31 | 11.4 |
| 16 | 0.578 | 0.976 | 1.29 | 2.19 | 3.87 | 6.68 |

Decode, device ms (`torch` / `torch_nobarrier`):

| tp (Hl) | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 | B=128 |
|---|---|---|---|---|---|---|---|---|
| 4 (16) | **0.213** / 0.474 | **0.265** / 0.545 | **0.38** / 0.595 | **0.426** / 0.789 | **0.446** / 1.33 | **0.721** / 1.78 | **1.15** / 1.88 | **1.77** / 15.4 |
| 8 (8) | **0.139** / 0.585 | **0.167** / 0.737 | **0.225** / 0.805 | **0.285** / 1.19 | **0.369** / 1.69 | **0.459** / 1.59 | **0.748** / 1.69 | **1.29** / 8.89 |
| 16 (4) | **0.102** / 0.133 | **0.124** / 0.151 | **0.161** / 0.407 | **0.191** / 0.549 | **0.291** / 0.354 | **0.4** / 0.556 | **0.499** / 1.31 | **1.09** / 3.51 |

Decode, `torch`, wall ms (synced latency):

| tp | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 | B=128 |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.452 | 0.478 | 0.685 | 0.74 | 1.26 | 1.18 | 1.99 | 2.52 |
| 8 | 0.401 | 0.609 | 0.528 | 0.558 | 0.625 | 0.844 | 1.13 | 1.85 |
| 16 | 0.333 | 0.321 | 0.452 | 0.452 | 0.738 | 0.72 | 0.891 | 1.73 |

First call (trace + compile or cache load + run), s, `torch`:

| tp | T=128 | T=256 | T=512 | T=1024 | T=2048 | T=4096 | B=1 | B=128 |
|---|---|---|---|---|---|---|---|---|
| 4 | 16.5 | 14.1 | 20.5 | 28 | 5.35 | 97 | 0.58 | 6.03 |
| 8 | 16.1 | 13.5 | 15.9 | 23 | 3.9 | 65.1 | 0.67 | 7 |
| 16 | 16.4 | 12 | 14.7 | 19.6 | 4.18 | 59 | 0.69 | 5.79 |

First-call entries of a few seconds are compile-cache hits (the same shapes had been compiled by the tests or probes).

Notes: per-rank block only (no all-reduce); one LNC2 logical core; host loaded by other agents, so wall clock is
noisy and device time is the number to use. Prefill scales linearly in T and in Hl (tp=4 ~ 2x tp=8 ~ 4x tp=16 at
T >= 512). Decode is weight-bandwidth bound at small B (w_in + o_proj = 36 MB at tp=8) and ssm-bandwidth bound at
large B (B x Hl x 64 KB read + write).

## NKI prefill kernel (round 9)

`kda_prefill` impl "nki" (the default since round 9) keeps the torch front and back of every token block and replaces
everything in between with ONE NKI kernel, `kda_prefill_nki.kda_prefill_tkg` (grid 2 = LNC2, heads split by program
id), launched once per token block of BLOCK_HT // Hl rows (one launch at the served T = 2048, tp = 8):

| stage | where |
|---|---|
| in-projection GEMM + "in" barrier, conv + SiLU (fp32) + "conv" barrier, one-hot conv state | torch (`_in_conv`, unchanged) |
| l2norm (q x 128^-0.5), beta x valid, gate `-5 sigmoid(exp(A_log) (f_b f_a + dt_bias))` x valid (fp32 product), cumsum | kernel |
| chunk-64 WY core (pair matrices, (I + L)^-1, U / W, the state recurrence), S in SBUF across the block | kernel |
| gated RMSNorm (`g_b` product kept fp32, eps 1e-5) -> bf16 o_proj input `z` | kernel |
| o_proj GEMM | torch |

Boundary: the recommended one (conv + SiLU output -> o_proj input). Kernel inputs: `y` [T, 3C] fp32 (q | k | v), `yin`
[T, 3C + Hl + 256] bf16 (b | f_a | g_a read by access pattern), `f_b`, `g_b`, `aux` [128, 2 Hl + 129] fp32 (dt_bias
channel-major, exp(A_log), o_norm and n_valid, every column replicated on the 128 partitions by `prefill_kernel_args`:
no stride-0 partition DMA) and the incoming `ssm`; outputs `z` [T, C] bf16 and the new `ssm`. T is padded to a
multiple of 64 (padded rows invalid). n_valid enters as data: the kernel builds its valid masks with iota + compare.

Per program and chunk of 64 tokens, the program's heads (up to 4) step in lockstep: every elementwise instruction covers
all of them (tiles [64, G, 128] token-major, [128, G, 64] channel-major), every matmul is per head.

- **Layouts.** q, k, v are loaded token-major (contiguous 2 KiB rows), l2-normalized along the free axis, and
  transposed to channel-major on TensorE (fp32 transposes are bit-exact on trn2). The gate is computed channel-major
  directly (`f_b^T` stationary, `f_a^T` moving: one matmul of bf16 operands per head; its fp32 PSUM result is kept
  fp32 (`gpb`), as the compiled torch path keeps it; round 9 rounded it to bf16), so the cumulative decay G is one
  `tensor_tensor_scan` along the free axis (fp32), restarting at every head's first token (data0 = 0 there).
- **Pair matrices.** SUB-16 anchors at the first row r_J = 16 J of each 16-column block (as the torch path): row factor
  `exp(min(G_i - G_r, 0)) <= 1` on the stationary (k_i or q_i, channel-major [128 d, 64 i]), column factor
  `exp(G_r - G_j)` in [1, e^75] on the moving k_j [128 d, 16 j]; 8 fp32 matmuls per head give L (x beta_i, strict) and
  QK (inclusive) i-major; fp32 TensorE transposes give L^T and QK^T. Every exp argument is <= 75.
- **Inverse.** B = (I + L)^-T by Schur block doubling (exact; no powers): B_1 = I - L^T o OffT_1, then for bs = 2, 4,
  8, 16, 32: Inv = B^T (fp32 TensorE transpose), Y = (L^T B) o OffT_bs, B <- B - B Y. Masking the product instead of L
  is exact because B is bs-block-diagonal, so `(L o Off_bs)^T B = (L^T B) o OffT_bs`. The masks OffT_bs (the
  upper-right bs block of every 2 bs diagonal block) are built in-kernel as E_bs O_bs^T from 0/1 bf16 indicator tiles
  (affine_select), exact in fp32 PSUM.
- **Chain** (the WY form reorganized, exact on paper): `r = v - (k o e^G) S`, `vn = B^T diag(beta) r = (I + L)^-1
  diag(beta) (v - (k o e^G) S)`, `o = (q o e^G) S + QK vn`, `S <- e^{G_last} o S + (k o e^{G_last - G})^T vn`. The
  S-independent operands (diag(beta) B, q o e^G, k o e^G, k o e^{G_last - G} token-major via an fp32 transpose, the
  decayed S) are precomputed; S never leaves SBUF within a call.
- **Output.** `o * rsqrt(mean(o^2) + 1e-5) * o_norm * sigmoid(g_a g_b^T)` in fp32 (the torch order; the `g_b` product
  `gbb` kept fp32 like the gate's), one bf16 rounding; both rsqrt (l2norm, RMSNorm) on the GpSimd fp32 ALU (as
  `mhc_nki.py`), exp / sigmoid on ScalarE.
- **Numerics.** Every chunk-core matmul operand and the state are fp32 (checked at trace time:
  `test_kda_prefill_nki.py::test_fp32_core_at_trace_time`); bf16 appears only as the gate GEMMs' operands (the bf16
  f_a / g_a and f_b / g_b, as in torch), in z (the one rounding the compiled torch path performs too) and in the exact
  0/1 mask builders: the only fp32 -> bf16 rounding instruction is z's (`test_gate_products_fp32_at_trace_time`).
  Padded rows get g = 0 and beta = 0, so the valid outputs and the states do not depend on the padding content
  (bitwise), and n_valid = 0 leaves ssm and conv bitwise unchanged.
- **DMA forms.** Static `dma_copy` only (HWDGE default): no runtime offset, no dma_transpose, every partition step
  non-zero; checked at trace time (`test_dma_rule_at_trace_time`) and in the source (`tests/test_round9_static.py`).

### Correctness (CPU: NKI simulator, neuronx-cc NEFF + BIRSim)

`glmflash/neuron/tests/test_kda_prefill_nki.py` (rows in `logs/kda/prefill_nki.jsonl`). References:
`kda_prefill_reference` (today's torch prefill math, impl "torch", every weight / input / state fp32, CPU) and (round
10) the CPU stand-in for the compiled torch block (impl "torch" with the gate products kept fp32,
`glmflash/neuron/tests/kda_compiled_torch.py`; see "Numerical reference (round 10)"). Max rel L2 over the cases (round 10's kernel):

| path | cases | partial | ssm | conv |
|---|---|---|---|---|
| simulator vs fp32 | real shards L0 / L4, tp 8, ranks 0 / 7: T 64 / 512 / 2048, non-zero state, n_valid 300 / 256 / 1500 (24 cases) | 3.12e-3 | 1.98e-3 | 1.71e-3 |
| compiled-torch stand-in vs fp32 | the same 24 cases | 3.12e-3 | 1.98e-3 | 1.71e-3 |
| **simulator vs the compiled-torch stand-in** | the same 24 cases (asserted: <= 1e-3 / 1e-5 / bitwise) | **3.82e-4** | **4.0e-7** | 0 (bitwise) |
| simulator vs CPU impl "torch" (bf16 gate products: round 9's reference) | the same 24 cases | 2.60e-3 | 7.3e-4 | 0 (bitwise) |
| simulator vs fp32 (vs the stand-in) | tp 4 (two head groups per program) / tp 16 (2 heads per program), T 128, n_valid 100 | 2.94e-3 (1.42e-4) | 2.17e-3 (5.5e-7) | 1.64e-3 |
| simulator vs fp32 | synthetic, g = -5 on every channel, beta ~ 1, T 64 / 256 | 3.59e-3 | 2.66e-3 | 1.67e-3 |
| BIRSim vs fp32 | T 128 (L0 r0, n_valid 100), 512 (L4 r7, n_valid 300; L0 r7, 512), 2048 (L4 r7, n_valid 1500) | 3.13e-3 | 1.70e-3 | - |
| BIRSim vs simulator | the same (z / ssm) | 5.3e-5 (z) | 2.3e-6 | - |

Round 9's kernel (bf16 gate products) matched CPU impl "torch" instead (2.96e-4 / 6.5e-7) and the stand-in only to
~2.6e-3 / ~7e-4: the rows above are the repair. Bitwise: random vs zero padding rows (n_valid 200 and 192 of 256: valid
partial rows, conv, ssm), n_valid 0 (conv and ssm unchanged), and 1024 + 1024 tokens with the state carried equal one
2048-token call (partial, conv, ssm). The error against the fp32 reference is the bf16 rounding the compiled torch path
has too (the in-projection output, z); the kernel's own fp32 core adds < 4e-4. The startup self-test
(`glmflash/service/selftest.py`) runs kda_prefill (this comparison against the fp32 math: T 2048, layer 4, non-zero
state, n_valid 2048 and 1500) and, since round 10, kda_vs_torch (the kernel against the compiled torch block on device)
on every rank before warm-up.

### Numerical reference (round 10)

Round 9's kernel failed the evaluator's 8-concurrent passkey check. Tick 10 (`campaigns/glm8k1k/round10/tick10/`)
found the cause: the kernel rounded the gate GEMM products `f_b(f_a)` (tile `gpb`) and `g_b(g_a)` (tile `gbb`) to bf16,
as the torch source reads (`F.linear(...).float()`), but the **compiled** torch path keeps both in fp32: on device the
torch block matches the CPU math with fp32 gate products (state rel 3.3e-6), not the source's bf16 rounding (4.3e-4).
The bf16 gate perturbs every channel's decay; over the sequence that doubled passkey misses (15 / 128 against the torch
control's 7 / 128) and flipped the evaluator's 0.81-logit prompt. Since round 10 the kernel keeps `gpb` and `gbb` fp32
(exactly `tick10/diag_gate32.diff`, whose build matched the compiled torch block on device to state 3.6e-6 / output
4.6e-4, passed every isolation variant and restored 7 / 128 misses). **For an NKI port the numerical reference is the
compiled torch path, not its source text.**

Audit of the kernel against the compiled torch block (`impl="torch"`, Tick 10's semantics):

| step | compiled torch block | kernel (round 10) |
|---|---|---|
| in-projection, conv + SiLU, conv state | torch `_in_conv` (bf16 `yin`, fp32 conv / SiLU, one-hot conv state) | the same torch code (shared front) |
| l2norm, q x 128^-0.5 | fp32: `x rsqrt(ss + 1e-6)`, then x 128^-0.5 | fp32: `x rsqrt(128 (ss + 1e-6))` (the scale folded into the rsqrt: an fp32 reassociation, ~1 ulp) |
| gate product `f_b(f_a)` | fp32 (bf16 operands, fp32 accumulation, not rounded) | fp32 PSUM -> fp32 `gpb` (round 9: bf16) |
| gate `-5 sigmoid(exp(A_log) (. + dt_bias))`, x valid; beta `sigmoid(b)` x valid | fp32, same operation order | fp32, same order (`-5 x valid` as one factor: the same single rounding) |
| chunk-64 core: anchored pair matrices, (I + L)^-1 by Schur doubling, state chain | fp32 (WY form: U, W) | fp32 (the chain form `(I + L)^-1 diag(beta) (v - (k e^G) S)`: exact on paper; fp32-exact on device, Tick 10) |
| output gate product `g_b(g_a)` | fp32 | fp32 PSUM -> fp32 `gbb` (round 9: bf16) |
| gated RMSNorm `o rsqrt(mean(o^2) + 1e-5) o_norm sigmoid(.)` | fp32, this order | fp32, this order |
| o_proj input z | one bf16 rounding | one bf16 rounding (the kernel's only fp32 -> bf16 rounding) |
| padding | g = 0, beta = 0 on rows >= n_valid; conv state = last 3 valid raw inputs | the same (n_valid as data) |

The CPU tests check the shipped kernel against a CPU stand-in for the compiled block (impl "torch" with the two
products kept fp32: `glmflash/neuron/tests/kda_compiled_torch.py`, Tick 10's `gate32` variant; on CPU impl "torch"
rounds the products to bf16). Simulator vs the stand-in on the self-test inputs below, all 8 shards of layer 4: state
rel <= 2.3e-6, partial rel <= 2.7e-4, conv bitwise (`test_kda_vs_torch.py`).

**Startup self-test case `kda_vs_torch`** (`glmflash/service/selftest.py`, after kda_prefill; exit codes 42 fail / 43
error / 44 timeout): on every rank the production NKI block (the kda_prefill region, default impl "nki") and a region of
`kda.kda_prefill(..., impl="torch")` run on device on the rank's layer-4 shard and the same inputs: T 2048, a non-zero
incoming conv and ssm, in-projection input rows x5 (`kda_vs_torch_inputs`: kda_prefill's rows scaled), cases
`kda_vs_torch_t2048` (n_valid 2048) and `kda_vs_torch_pad1500` (n_valid 1500, padding inside a chunk). Limits: new ssm
rel <= 1e-4, partial rel over the valid rows <= 1.5e-3, conv bitwise equal; any non-finite output scores inf. The case
logs both rel errs and its score max(ssm rel / 1e-4, partial rel / 1.5e-3), which passes at <= 1. Expected on device:
~3.6e-6 / ~4.6e-4 (Tick 10's repaired build; CPU: <= 2.3e-6 / <= 2.7e-4, score <= 0.18). Round 9's kernel there: state
6.2-24x its limit (CPU).

Input strength (CPU separation, `test_kda_vs_torch.py`): impl "torch" with bf16-rounded gate products against fp32 ones
on the case's inputs, all 8 shards x 2 cases, as multiples of the limits:

| input rows | state (min-max over shards and cases) | partial |
|---|---|---|
| x1 (round 9's self-test inputs) | 0.53-2.43x | 1.21-1.40x |
| x2 | 1.73-7.22x | 1.48-1.77x |
| x4 | 4.49-18.7x | 1.73-1.97x |
| **x5 (shipped)** | **6.17-23.95x** | **1.72-2.03x** |
| x8 | 6.83-23.0x | 1.62-1.89x |

x5 is the weakest integer scale with >= 5x on every shard (x4: 4.49x on rank 3); the test asserts > 3x (and >= 5x) on
the state. The partial does not reach 3x at any scale: it saturates at ~2x (the orchestrator's probe: 1.5-2.2x whole
tensor over layers 0 / 4 / 21 / 40 and scales 1-16; per-64-row chunk <= 2.6x). Each rounding moves the partial by a
fraction of one bf16 ulp of it, and the partial is compared after two bf16 roundings (z, the o_proj output): the
output-gate product enters through a sigmoid, whose relative sensitivity (1 - sigmoid(x)) |x| weighted by sigmoid(x)
stays <= ~0.3 at any scale (x5: 0.28; large positive gates saturate it, large negative ones carry little of z), and the
decay error, which accumulates in the state, shows in the per-token output far less (x5, ranks 0 and 3: output-gate
rounding alone 1.5x, decay rounding alone 1.6-1.8x while the state is at 6-12x). The state limit carries the
discrimination; the partial limit
alone would fail a bf16-gate kernel too (1.7-2.0x), with less margin. CPU harness
(`test_selftest_cpu.py`): with the stand-in both cases pass; round 9's kernel passes kda_prefill but FAILs kda_vs_torch
(code 42), as do a NaN padded row and a differing conv state.

### Timing (neuronx-cc perf-sim, CPU; not a device measurement)

T 2048, Hl 8 (tp 8), one call (both programs simulated, identical): **span 1039 us** per program (round 10, fp32
gate-product tiles: 1054.5 us, +1.5%; `test_neff_perf_sim_T2048`). Engine occupancy
(union of busy intervals): VectorE 651 us (1296 instructions), GpSimd 476 us (253; perf-sim models GpSimd ~2x slower
than the device, NOTES.md round 7), TensorE 474 us (4558 instructions: 2.0k fp32 transposes and matmuls of the
inverse, 1.0k of the pair matrices), ScalarE 298 us, DMA 210 us (~9.3 MB per program). The perf-sim models fp32
matmuls at ~190-220 ns each; fp32 runs at 1/4 of the bf16 rate on trn2, so the device may be slower on TensorE.

Each 64-token chunk takes ~32 us and the chunks do not overlap: the default NKI compile disables neuronx-cc
instruction scheduling (`enable-instruction-scheduling=false`), every engine executes in program order, and with all
heads batched into one instruction stream the next chunk's S-independent work waits behind the current chunk's chain
on every engine. The occupancy bound is ~650 us (VectorE); getting there needs explicit software pipelining
(interleave chunk c+1's S-independent instructions with chunk c's chain at instruction granularity) or two
interleaved head / chunk streams. Not done this round (correctness first; the composed-region target is <= ~5 ms per
layer: torch front + back ~1.2-1.5 ms + the kernel ~1-1.5 ms).

Device timing of the composed region: the round's Probe (`bench_kda.py --phase prefill --T 512 1024 2048 4096 --impls
nki torch`, the region probe at prefill 2048).

## NKI decode kernel (round 11)

`kda_decode` impl "nki" (the default since round 11, no flag) keeps the torch in-projection and o_proj and replaces
everything between them, including the gather of each row's conv / ssm slot, with ONE NKI kernel per layer,
`kda_decode_nki.kda_decode_tkg` (grid 2 = LNC2: program p owns heads `[p Hl/2, (p + 1) Hl/2)` of all B rows; B 1-16,
Hl / 2 <= 4 heads per program, i.e. tp >= 8):

| stage | where |
|---|---|
| in-projection GEMM + "in" barrier (`fusion_barrier`) | torch (`_decode_block_nki`; the same code as impl "torch", so `yin` is identical) |
| each row's conv slot (taps 0..2) and ssm slot (every head), read from the pools | kernel (scalar-offset HWDGE DMAs) |
| 3-tap causal conv (fp32, torch's tap order) + SiLU, l2norm (q x 128^-0.5), gate (fp32 `f_b(f_a)` product), beta, e^g | kernel |
| the recurrence `kqS = [k e^g; q e^g] S, u = beta (v - kS), o = qS + (q.k) u, S <- e^g o S + k u^T` (fp32) | kernel |
| gated RMSNorm (fp32 `g_b(g_a)` product, eps 1e-5) -> bf16 z; new conv `[conv[1:], qkv]`; new ssm | kernel |
| o_proj GEMM | torch |
| `conv_pool[slots] = new_conv`, `ssm_pool[slots] = new_ssm` (index_put) | torch, in the engine region (unchanged) |

Kernel inputs: `yin [B, 3C + Hl + 256]` bf16, the pools viewed 2-D (`conv_pool.view(S, 9C)` bf16, `ssm_pool.view(S,
Hl 128^2)` fp32: no copy), the slots clamped to `[0, S - 1]` as int32 `[1, B]` (the DMA bounds check is oob_mode
error), the conv taps `[4, 3C]` fp32, `f_b`, `g_b`, and `aux [128, 2 Hl + 1]` fp32 (dt_bias channel-major, exp(A_log)
replicated, o_norm channel-major; `kda.decode_kernel_args`). Outputs: `z [B, C]` bf16, `new_conv [B, 3, 3C]` bf16 (exact
copies of the bf16 window), `new_ssm [B, Hl, 128, 128]` fp32.

- **Prologue (channel-major).** Each row's 3 conv-state taps arrive token-major in a staging tile `[(row, tap, q|k|v),
  128 Hp]` (one scalar-offset read per row), the rows' q | k | v projections (tap 3) in a second token-major tile (one
  DMA); bit-exact bf16 TensorE transposes make the window channel-major `[128 ch, Hp, B, (tap, q|k|v)]`. The conv, SiLU,
  the gate and every per-(row, head) quantity are then batched `[128, Hp, B]` instructions. The sums over the 128
  channels (l2norm, q.k, later the RMSNorm) are fp32 ones-matmuls that leave the sum on every partition; beta reaches
  every partition through an exact bf16 broadcast matmul of the b row.
- **The recurrence, rewritten fp32-exactly.** Per (row, head) ONE fp32 matmul with S as the stationary (fast weight
  load; the vector is the moving operand, as the arch guide recommends) and two moving columns `m_u = -beta k e^g`,
  `m_o = q e^g - (q.k) beta k e^g` gives `-beta kS` and `qS - (q.k) beta kS` as columns over v; one VectorE add per row
  adds `beta v` and `(q.k) beta v`: `u = beta (v - kS)`, `o = qS + (q.k) u`. u is written into a zero-padded `[128 v,
  128]` tile at column 32 h, so one fp32 transpose per row puts u_h on partition 32 h, a legal single-partition operand
  start (start partitions 0 / 32 / 64 / 96 only); k_h is spread the same way once per row before the recurrence. The
  outer product `k u^T` is one fp32 K = 1 matmul per (row, head) into PSUM and `S_new = e^g o S + k u^T` ONE VectorE
  scalar_tensor_tensor per (row, head) (e^g a per-partition column). Per (row, head): 2 fp32 matmuls and 1 pass over S.
- **Pipelining.** The default NKI compile keeps program order on every engine, so the rows are interleaved by hand:
  step i issues the S-stationary matmuls and the u/o add of row i + 2, the u transpose + PSUM copy of row i + 1, and the
  outer products, S passes and store of row i. Every row's state load is issued before the prologue's compute (one SBUF
  tile per row, 2 KiB per partition per row; the loads alternate between the SP and ACT HWDGE queues), so the state
  streams in under the prologue. Fresh PSUM tiles per row: a PSUM tile reused for a later row with compiler-inferred
  accumulate flags ADDS onto the earlier row (NOTES.md round 11).
- **Numerics: the compiled torch decode block is the reference.** Audit against `_decode_block_torch` as compiled:

| step | compiled torch decode block | kernel (round 11) |
|---|---|---|
| in-projection + barrier | torch GEMM, bf16 `yin`, NKI HBM copy | the same torch code (shared front) |
| conv state | `full[:, 1:]` of the bf16 window | exact bf16 DMA copies of the window (bitwise equal) |
| conv | fp32 `w0 x0`, then `+ w_t x_t` | fp32, the same order (multiply, then add, per tap) |
| SiLU, l2norm, q x 128^-0.5 | fp32 | SiLU ScalarE; l2norm `x rsqrt(128 (ss + 1e-6))` with the rsqrt on GpSimd (the prefill kernel's fold) |
| gate `-5 sigmoid(exp(A_log) (f_b(f_a) + dt_bias))`, beta `sigmoid(b)`, e^g | fp32, the f_b product fp32 (not rounded) | fp32, `gpb` fp32 (the PSUM product copied fp32) |
| `kqS`, u, o | fp32 matmul, `(v - kS) beta`, `qS + (q.k) u` | fp32 matmul (S stationary), `beta v - beta kS`, `(q.k) beta v + qS - (q.k) beta kS` (exact on paper) |
| S update | `e^g S + k u^T` fp32 | `e^g S + k u^T` fp32 (outer product fp32 matmul, one fp32 multiply-add pass) |
| gated RMSNorm | fp32 `o rsqrt(mean(o^2) + 1e-5) o_norm sigmoid(g_b(g_a))`, the g_b product fp32 | fp32, this order, `gbb` fp32; rsqrt on GpSimd |
| z (o_proj input) | one bf16 rounding | one bf16 rounding (the kernel's only fp32 -> bf16 rounding, checked at trace time) |

- **DMA forms (device-proven only).** Runtime offsets only on HBM sources read by HWDGE `dma_copy` (SP / ACT queues)
  from the two 2-D pool views with `indirect_dim=0`, a dedicated `[1, 1]` int32 SBUF offset tile per row (written by
  `tensor_copy` from the slots tile) and a two-level pattern with a non-zero partition step inside one row: the conv slot
  `[[C, 9], [1, 128 Hp]]` at offset `128 h0`, each head's state `[[128, 128], [1, 128]]` at offset `(h0 + h) 128^2`.
  Every other DMA (yin, the weights, aux, the slots, every store) is a static `dma_copy` of the default form, as in the
  prefill / mHC kernels. Every write goes to the kernel's outputs at static offsets; no vector offset, no
  dma_transpose, no stride-0 partition pattern (trace time: `test_kda_decode_nki.py` (f); source:
  `tests/test_round11_static.py`).

### Correctness (CPU: NKI simulator, neuronx-cc NEFF + BIRSim)

`glmflash/neuron/tests/test_kda_decode_nki.py` (rows in `logs/kda/decode_nki.jsonl`), against the CPU stand-in for the
compiled torch decode block (`kda_compiled_torch.compiled_torch_decode`: impl "torch" with the gate products fp32).
17-slot pools with a non-zero conv and ssm in every slot; distinct slots. Max rel L2:

| path | cases | new ssm | partial | conv |
|---|---|---|---|---|
| simulator vs the stand-in | real shards L0 / L4 tp 8, ranks 0 / 7: B 1, 8, 16 (12 cases) | 7.6e-8 | 4.4e-4 | bitwise |
| simulator vs the stand-in | padded batches (B 8 with 5 rows, B 16 with 13; padded rows on slot 0, as the engine pads): all rows; the valid rows are bitwise the unpadded call's | 6.9e-8 | 2.7e-4 | bitwise |
| simulator vs the stand-in | synthetic shard, g = -5 on every channel, beta ~ 1, B 8 / 16 | 1.2e-7 | 2.9e-6 | bitwise |
| simulator vs the stand-in | the self-test inputs (layer 4, all 8 shards, B 8 / 16, rows x10) | 6.3e-8 | 3.9e-4 (score <= 0.26) | bitwise |
| BIRSim vs simulator | B 8 (L4 r7), B 16 (L0 r0) | 4.4e-7 | 1.4e-4 (z) | bitwise |
| BIRSim vs the stand-in | the same | 4.4e-7 | 2.6e-4 | bitwise |

The state agrees to fp32 rounding; the partial differs only by bf16 rounding flips of z and of the partial itself (both
blocks round both). Frozen self-test limits: state 1e-4, partial 1.5e-3, conv bitwise.

### Self-test case kda_decode_vs_torch (round 11)

`glmflash/service/selftest.py`, after kda_vs_torch (exit codes 45 fail / 46 error / 47 timeout): on every rank a region
of the production decode (`kda.kda_decode` default + the engine's pool writes) and the same region with impl "torch" run
on device on the rank's layer-4 shard, FRESH test pools (17 slots, non-zero conv and ssm in every slot; never the
engine's), distinct slots (a seeded permutation of 1..16) and in-projection input rows x10; cases kda_decode_vs_torch_b8
and _b16. Limits: new ssm rel <= 1e-4, partial rel <= 1.5e-3, conv bitwise equal; score max(ssm / 1e-4, partial /
1.5e-3), inf on a conv mismatch or a non-finite output; passes at <= 1. Expected on device: state ~1e-7, partial
<= ~4e-4 (score <= ~0.3; CPU: <= 0.26).

Input strength (CPU separation, `test_kda_decode_vs_torch.py`): impl "torch" with bf16-rounded gate products against
fp32 ones on the case's inputs, all 8 shards, as multiples of the limits (min-max over shards):

| input rows | state, B 8 | state, B 16 | partial |
|---|---|---|---|
| x1 | 1.50-2.55 | 1.50-2.67 | 1.29-1.50 |
| x3 | 3.91-5.02 | 3.43-4.91 | 1.56-1.77 |
| x5 | 4.94-5.78 | 4.40-5.51 | 1.64-1.82 |
| x9 | 5.72-7.62 | 4.99-6.06 | 1.59-1.84 |
| **x10 (shipped)** | **5.31-7.48** | **5.30-6.29** | **1.57-1.80** |
| x16 | 5.01-7.32 | 5.06-6.87 | 1.45-1.71 |

x10 is the weakest integer scale with >= 5x on every shard at both B (x9: 4.99x at B 16); the test asserts > 3x (the
handoff's bar) and >= 5x. One decode step moves the state only through e^g and u, so the separation saturates at ~5-8x
(prefill's chunked state reached ~24x). The CPU harness (`test_selftest_cpu.py`): with the stand-in both cases pass;
a kernel with bf16 gate products, a NaN in a row of z and a differing conv state each FAIL with code 45, and against
CPU impl "torch" (bf16 products) the production kernel fails too.

### Timing (neuronx-cc perf-sim, CPU; not a device measurement)

Layer-4 shard, Hl 8 (tp 8), one call, both programs identical (`test_neff_perf_sim`):

| B | span per program | TensorE | VectorE | ScalarE | GpSimd | DMA triggers |
|---|---|---|---|---|---|---|
| 8 | **40.7 us** | 24.4 us (126) | 27.2 us (82) | 5.8 us (17) | 4.7 us (7) | 66 |
| 16 | **65.1 us** | 41.1 us (210) | 47.4 us (131) | 9.6 us (27) | 8.1 us (7) | 122 |

The perf-sim issues every HWDGE DMA from ONE serial queue (the SP and ACT queues are merged; ~0.6 us per 64 KiB state
load, ~1.3 us per 256 KiB store): its spans are DMA-paced and the loads alone take 19 / 38 us. On the device the 16 DMA
engines serve both queues; the round-7 calibration read this model 25-40 % slow on a DMA-heavy kernel. The perf-sim
also prices fp32 matmuls like bf16 ones (device: 4x per moving column), so its TensorE time is a lower bound (device
estimate per row: 4 x ~0.1 us S-stationary + 4 x ~0.21 us outer products + 0.21 us transpose ~ 1.4 us). The composed
decode phase per layer adds the in-projection GEMM (27.3 MB of bf16 weights at tp 8), the o_proj (8.4 MB) and the
index_put of the new states (read + write of B x 8 x 64 KiB). Device timing of the composed phase: the round's Probe
(`bench_kda.py --phase decode --B 8 16 --impls nki torch`, the region probe, the warm-up decode shapes).

## Plan 5: the pipelined prefill kernel (`kda_prefill_tkg2`, impl "nki" since plan 5)

Device numbers (vibesys command jobs, one LNC2 core, `bench_kda.py`, tp 8, layer-0 shard of rank 0, T 4096 = the
engine's chunk = two 2048-row token blocks; `device_ms` = NRT device time, median of 30 calls).

**Where the time was (job j10, round 18's path, `--phase prefill_split`):**

| region | ms |
|---|---|
| composed `kda_prefill` (impl "nki", round 10's kernel) | 5.90 |
| the engine's attention body without mHC / collectives (+ slot gather / scatter of conv, ssm) | 6.39 |
| the NKI kernel alone (two blocks; one 4096-row call: 3.71) | 3.69 |
| torch front (in-projection + barrier 1.03; conv + SiLU + barrier + one-hot 1.42 as separate regions) | 2.04 |
| o_proj | 0.27 |
| composed without the "conv" barrier (bitwise the same outputs) | 5.60 |
| composed without token blocks | 5.92 |

The kernel is 63% of the composed region (glue 37%: the front 2.0 ms, o_proj 0.27 ms; the engine's slot gather /
scatter adds 0.48 ms outside `kda_prefill`). The parts add up to the composed time (no composition cliff).
NTFF profile of round 10's kernel (job j13, per call): TensorE active 2.79 ms of 3.72 (75%), VectorE 2.31, GpSimd 1.55,
ScalarE 1.32 ms; ~58 us per 64-token chunk with no overlap between chunks. The device's GpSimd is ~6x slower per
element than VectorE (not 2x faster than the perf-sim, as round 7 read it), and fp32 TensorE work does not shrink with
the instruction count alone (TensorE active time tracks the fp32 matmul volume, M included).

**What tkg2 changes (same math; the state is bitwise round 10's on device):**
- *Software pipeline:* the S-independent work of chunks c + 1 and c + 2 (loads, l2norm, transposes, gate, pair
  matrices, Schur inverse, decayed operands, output gate) is emitted stage by stage between chunk c's dependent chain
  steps (`PIPE_DEPTH` 2), so every in-order engine queue has independent work between the chain's waits.
- *TensorE:* the L and QK pair matrices of a head and anchor block come from ONE M = 128 matmul (stationary [k rows |
  q rows]) and one [128, 64] transpose gives [L^T | QK^T]; the output gate g_a g_b^T is one N = 512 matmul per chunk.
- *No GpSimd on the hot path:* the gate's (product + dt_bias) x exp(A_log) is one VectorE tensor_scalar per head (same
  two roundings); x beta, x exp(G_last) and exp(G_last - G) are per-head ScalarE scale / bias forms (exact multiplies;
  exp(-G + G_last) one rounding as the subtract); the anchored row factors are computed only for rows i >= 16 J into
  zero-padded, rotated buffers (no min clamp, 37% fewer elements); the gate / output-gate products are read from PSUM.
- *Glue:* the torch front drops the "conv" barrier (-0.30 ms, bitwise; the kernel's custom call already separates
  the conv from the core).
- Numerics: identical to round 10 except z = (o rsqrt(.)) (o_norm sigmoid(.)) (one fp32 reassociation before the
  bf16 rounding; z rel 7e-6 vs round 10 on device, the state bitwise).

**Results (T 4096 unless noted; retained = impl "nki_r10", round 10's kernel with its barrier):**

| job | variant | kernel ms | composed ms |
|---|---|---|---|
| j13 | pipelining only (depth 1 / 2 / 4) | 3.49 / 3.48 / 3.46 | 5.44 / 5.50 / 5.46 |
| j14 | + the TensorE / GpSimd changes, o on partitions 64-127, head-paired inverse | 3.04 | 4.79 |
| j14 | the same + the causal conv + SiLU in-kernel (`kda_prefill_tkg3`, impl "nki3") | 3.62 | 5.01 |
| j15 | o on partitions 0-63 | 3.02 | 4.79 |
| j15 | **+ per-head inverse rounds (the shipped tkg2)** | **2.83** | **4.55** |
| j15 | T 2048: retained / shipped | 1.81 / 1.33 | 3.03 / 2.33 |

Composed 0.77x of the retained 5.90 ms at T 4096 (kernel 0.77x). Head pairing in the inverse (one transpose for two
heads, the odd head's L^T B zero-padded to M = 128) and o on partitions 64-127 cost fp32 TensorE volume and were
dropped (kept as the bench variant `kda_prefill_tkg2_hi_pair`). The conv-in-kernel variant removes the torch conv
(~1.1 ms) but adds ~0.6 ms of TensorE (conv-window transposes, l2norm sums, v transposes) and VectorE work to a kernel
that is TensorE-bound, so it lost (kept as impl "nki3", CPU- and BIRSim-tested).

**Correctness:** CPU (`tests/test_kda_prefill_tkg2.py`): simulator vs the compiled-torch stand-in on real shards
(T 512 / 2048 / 4096, padding mid-chunk and inside the second token block): partial <= 1e-3, ssm <= 1e-5, conv bitwise,
and the state bitwise round 10's; padding invisible, n_valid 0 an identity; NEFF + BIRSim at T 128 / 512; trace rules
(static HBM <-> SBUF dma_copy only, bf16 only in the gate GEMMs and 0/1 mask builders, z the only bf16 rounding).
The simulator accepted two programs that BIRSim computed differently: a PSUM tile whose four heads' first matmuls ran
before their accumulating matmuls (only the last head accumulated; keep each head's accumulation pair back to back)
and a matmul stationary with two free dimensions (BIR rejects it). Run BIRSim on every layout change.
Device (job j15, `--phase prefill_selftest`: the startup self-test's kda_prefill and kda_vs_torch checks on the
default path, all 8 tp-8 shards of layer 4, T 2048 n_valid 2048 / 1500 and T 4096 n_valid 4096 / 3096): 32 / 32 pass,
kda_prefill rel <= 2.8e-3 (TOL 2e-2), kda_vs_torch score <= 0.065 (ssm <= 3.3e-6, partial <= 9.7e-5), conv bitwise,
deterministic.

**Profile of tkg2 (j15, per call):** TensorE active ~2.45 ms of 2.85 (86%: the bound), VectorE 1.95, ScalarE 1.68
(of which ~1.5 ms activation-table loads: 54 per chunk against round 10's 18, from interleaving exp / sigmoid / copy /
square across chunks), GpSimd 0.18 ms.

**Next:** TensorE volume is the bound: the Schur inverse is ~45% of the fp32 matmul columns (5 rounds x 3 x 64
columns per head and chunk); within-16-block rounds (bs 2, 4, 8) can run on stacked [64, 16] operands (N = 16
instead of 64). ScalarE's table loads (~1.5 ms) are the next engine to trim (bench variant `kda_prefill_tkg2_vs`: the
per-head scales on VectorE).

## Open issues

- (Round 10) kda_vs_torch requires the two device blocks' conv states to be bitwise equal: both compute the same
  in-projection GEMM and one-hot select in their shared torch front (Tick 10: identical conv errors against the CPU
  in all six device cases). A compiler change that schedules that GEMM differently in the two regions would flip
  bf16 roundings of `yin` (CPU emulation: ~0.02 % of its elements; partial ~5e-4, state up to ~7e-5 at the case's x5
  inputs) and fail the case through the conv check; re-check the case after compiler upgrades.
- (Round 9) The prefill kernel is latency-bound per chunk (see "NKI prefill kernel" timing): cross-chunk software
  pipelining is the next step for it. The torch front (in-projection, conv) and o_proj remain torch ops in the region.
- The barrier/blocks policy is empirical (neuronx-cc 2.28). Re-check `torch_nobarrier` vs `torch` rows after
  compiler upgrades; T not a multiple of 64 is supported (internal pad) but untested on device.
- No pool gather/scatter inside the ops: if the engine adds `pool[slots]` reads and `pool[slots] = x` writes in the
  same region, the GDN findings apply (use index / index_put_, put a `fusion_barrier` on the new ssm before the
  scatter in prefill, and measure). (Round 11: the decode kernel reads the slots itself; the writes stay index_put.)
- (Round 11) The decode kernel's state DMAs move 512 B per partition descriptor (S rows `[k, 128 v]` fp32, k on the
  partitions for the matmuls and the per-k decay). A `[(head, k/4), 4, v]` layout would read 2 KiB contiguous per
  partition (one 256 KiB DMA per row instead of four) at the cost of block-structured matmul operands; consider it if
  the Probe shows the kernel DMA-bound. The kernel supports B <= 16 and <= 4 heads per program (tp >= 8).
- MTP verify (L > 1 tokens per row in decode) is not implemented; run decode L times or use prefill with n_valid.

## fp32 o_proj partials (round 13)

Every path's o_proj partial is fp32, produced at the source: `.float()` directly after the o_proj F.linear in `_output`
(impl "torch", prefill and decode), in `_prefill_block_nki` and in `_decode_block_nki`. neuronx-cc keeps a GEMM product
fp32 when `.float()` follows the F.linear (Tick 10, the same rule as the gate products above), so no bf16 rounding of
the partial and no cast op is added; on CPU F.linear rounds to bf16 before the upcast. The engine's TP reduce-scatter
then sums fp32 partials and `mhc.hc_post` takes the fp32 sum with one bf16 rounding at its output (HANDOFF round 13:
the cross-rank sums in fp32 make the engine's outputs independent of the rounding of the partials; round 12's Probe:
deterministic, the isolation check's marginal prompt passes in every DP group). The kernels are unchanged. The
self-test's KDA cases keep their calibrated T 2048 and limits; their partials are compared in fp32 now (a smaller
error: no bf16 rounding of either side). The served prefill chunk is 4096 (two token blocks of 2048 rows at tp 8,
round 12's measurement: equivalent to two 2048 chunks, -12 to -15% prefill time per token).

## Fused decode kernel (round 17)

`kda_decode` impl "nki" (the default, no flag) is ONE NKI kernel per layer, `kda_decode_fused_nki.kda_decode_fused_tkg`
(grid 2 = LNC2; program p owns heads `[4p, 4p + 4)` of all B rows at tp 8), from the TP all-gather output x `[B, 4096]`
bf16 to the two programs' fp32 o_proj partials `[2, B, 4096]`; torch sums them in fp32 (`parts[0] + parts[1]`) before
the TP reduce-scatter. The production decode path loses the torch in-projection GEMM `F.linear(x, w_in)`, its
`fusion_barrier`, the o_proj GEMM `F.linear(z, o_proj)` and the yin / z HBM round trips; the pool writes stay the
engine's `pool[slots] = new` index_put. impl "torch" stays the named control and reference; round 11's kernel stays
callable as impl "nki_r11" (`_decode_block_nki`, for `bench_kda.py --impls nki nki_r11 torch`).

| stage | where (round 11) | where (round 17) |
|---|---|---|
| in-projection `x w_in^T` -> yin (bf16) | torch GEMM + `fusion_barrier` (yin round trip through HBM) | kernel: weight tile `[128 k, 128 n]` the stationary, x^T `[128 k, B]` the moving, fp32 PSUM over the 32 k-tiles in k order, one bf16 rounding; q / k / v, f_a, g_a come out channel-major (the conv window's tap 3, the gate operands) |
| b rows -> beta on every partition | DMA of yin's b row + bf16 broadcast matmul | the b rows' projection `[Hp, B]` (one rounding) + exact bf16 0/1 selector matmuls |
| slot reads, conv, SiLU, l2norm, gate, beta, recurrence, gated RMSNorm | kernel (round 11) | the same instructions (round 11's code), states in a ring of 8 rows |
| o_proj | torch GEMM (z round trip through HBM) | kernel: z (bf16, channel-major) the stationary `[128 ch, B]`, o_proj^T tiles the moving `[128 ch, 512 out]`, fp32 PSUM over the program's heads (head order) |
| pool writes | engine index_put | engine index_put (unchanged) |

**Load-time layouts** (new `shard_kda` keys, `kda.decode_layouts`; exact copies of the BF16 checkpoint tensors and the
fp32 conv taps, which hold bf16 values; `w_in` / `o_proj` / `f_b` / `g_b` / `conv` stay for prefill, the torch control
and round 11's kernel; no FP8 tensor is copied):
- `w_in_t [2, 14, 128, 32 * 128]` bf16: per program its 14 n-tiles in stream order (f_a, g_a, then q | k | v of each
  of its 4 heads; `kda.decode_tile_names`), each tile k-major: `w_in_t[p, t, k, 128 kt + n] = w_in[row(p, t, n), 128 kt +
  k]`, i.e. each partition's 32 k-tiles of the tile contiguous (8 KiB per partition: one `[128 x 8 KiB]` DMA per
  tile). f_a / g_a are duplicated (both programs need them for the gate and the output gate).
- `w_b_t [2, 128, 32 * 4]` bf16: the b rows of each program's heads, k-major.
- `o_proj_t [8, 128, 4096]` bf16: o_proj^T per head (`o_proj_t[h, c, o] = o_proj[o, 128 h + c]`, 8 KiB per partition).
- `conv_t [128, 8, 12]` fp32, `f_bT` / `g_bT [128, 8, 128]` bf16: the channel-major conv taps and the transposed gate
  weights (round 11 transposed them on chip: 12 transposes and 3 PSUM copies saved, 4 KiB of SBUF staging).
- **Extra HBM per rank: 38.4 MB per KDA layer (w_in_t 29.36 MB, o_proj_t 8.39 MB, the rest 0.6 MB), 1.31 GB over the
  34 KDA layers** (~12 GB of weights + ~3 GB of pools before, of ~24 GB per rank).

**Streams and SBUF.** The in-projection tiles (1 MiB each) stream through a ring of 4 slots `[128, 4096]` bf16 (32 KiB
per partition); x is staged in the last slot for its 32 bit-exact bf16 TensorE transposes before that slot's first
tile, and each tile's DMA is issued right after the matmuls of the tile it replaces. The o_proj^T heads refill the
ring slots as the last four in-projection tiles release them, so they stream under the conv / recurrence. Slot and
state reads keep round 11's forms (scalar-offset HWDGE reads, the first 8 rows' states at the start on alternating SP /
ACT queues, row b >= 8's state read on SP right after row b - 8's store); the S update is in place (no new-state tile);
k rows for the outer products are built 4 rows at a time into a 2-group ring, u rows through a 3-slot ring, o into a
compact `[128, B, Hp]` tile. Static weight and output DMAs use the default `dma_copy` form; no runtime-offset write, no
write to a kernel input (trace-time and source checks: `test_kda_decode_fused_nki.py` (h),
`tests/test_round17_static.py`).

**Resident SBUF** (every allocation of a traced call, `kda_decode_fused_nki.sbuf_plan`, checked against the trace):
**75.1 KiB per partition at B 8, 82.4 KiB at B 16** (the handoff's budget ~90 KiB), 97.0 KiB at B 32 (rows above 16 use
the 8-row state ring; B 32 is not a served bucket). The ring is 32 KiB, the state ring 16 KiB, everything else scales
with B. A standalone NEFF build and the device-free region compiles of every decode region show no spill
(`scripts/region_compile_gate.py`: 0 SB spills, 0 kernel spills, 0 layer spills).

**Kernel DMA bytes per program** (traced, every DMA): reads 21.4 MB at B 8 / 23.7 MB at B 16 (in-projection tiles +
b rows 14.71 MB, o_proj^T 4.19 MB, states B x 256 KiB = 2.10 / 4.19 MB, conv slots, x, small weights); writes 2.30 /
4.61 MB (new states, new conv, the partials B x 16 KiB, yin's b | f_a | g_a). Every byte of a program's weight layouts
is read once per call (f_a / g_a once per program: both programs need them).

### Numerics

From yin on, exactly round 11's kernel (the same instructions: fp32 conv in torch's tap order, SiLU, fp32 l2norm, the
gate products f_b(f_a) / g_b(g_a) kept fp32, the fp32 recurrence and state, the gated RMSNorm, one bf16 rounding of
z). yin is ONE bf16 rounding of the fp32 PSUM sum over the 32 k-tiles (the compiled torch GEMM also accumulates in
fp32 and rounds once; the two differ only in the fp32 accumulation order: a rounding flip on ~0.01-0.03 % of the
elements). The partials stay fp32 end to end; the two programs' partials are summed in fp32 (deterministic). Checked at
trace time (`test_kda_decode_fused_nki.py` (i)): every matmul touching the state, u, k, q or a replicated sum is fp32;
bf16 TensorE operands only for the in-projection, the gate products, the b selectors, the o_proj and bit-exact
transposes; the fp32 -> bf16 roundings are yin's (14 tiles + the b rows) and z's (+ the exact copy of the 0/1
selectors); the bf16-gate variant adds exactly the two gate-product roundings.

**Reference (the self-test's).** The compiled torch decode block run from the kernel's OWN yin
(`kda.kda_decode_from_yin`: impl "torch" from its in-projection output on, with its barriers; compiled, its gate
products stay fp32), so both conv states derive from the same bf16 projections and the conv check stays bitwise; the
kernel's yin is checked separately against the compiled torch GEMM `F.linear(x, w_in)` (`selftest.inproj_check`): every
element within 1 bf16 ulp of the larger magnitude, beyond it only by the fp32 accumulation-order allowance 2^-16 sum_k
|x_k w_k| (a sum that cancels near zero can move by more than its own ulp: on CPU up to 20 ulps on ~0.01 % of the
elements, all within 2^-27.5 sum|x w| of the 1-ulp band: the allowance has a > 2000x margin, and a wrong weight row
moves an element by ~2^-6 sum|x w|), and rel <= 2e-3. The partial is compared at the reference's own output precision:
if the compiled block's partial holds only bf16 values (the compiler rounded its o_proj GEMM output), the kernel's fp32
partial is rounded once to bf16 first (on CPU F.linear rounds, so the CPU tests exercise that branch; on device Tick
10's rule says the compiled GEMM keeps fp32). Limits unchanged: state rel <= 1e-4, partial rel <= 1.5e-3, conv bitwise.

### Correctness (CPU: NKI simulator, neuronx-cc NEFF + BIRSim)

`glmflash/neuron/tests/test_kda_decode_fused_nki.py` (rows in `logs/kda/decode_fused_nki.jsonl`):

| path | cases | result |
|---|---|---|
| simulator vs the stand-in from its yin | real shards L0 / L4, tp 8, ranks 0 / 7, B 1 / 8 / 16 / 32 (16 cases) | state <= 7.6e-8, partial (bf16 on CPU) <= 4.3e-4, conv bitwise, score <= 0.28 (B 1 / 8 / 16 / 32: 0.03 / 0.20 / 0.28 / 0.14); yin vs the CPU GEMM rel <= 7.3e-5, up to 20 ulps at cancellations, excess <= 5.2e-9 sum\|x w\|; state vs the stand-in from x (its own GEMM) <= 3.1e-6 |
| simulator, padded rows on slot 0 | B 8 / 5, 16 / 13, 32 / 29 valid rows, 4 shards | every row finite; the valid rows' partial, conv, state and yin bitwise the unpadded call's |
| simulator, two chained steps on the same slots | B 8, 4 shards | state <= 5.0e-8 after each step, conv bitwise, partial <= 4.0e-4 |
| simulator, g at the lower bound (-5), beta ~ 1 | synthetic shard, B 8 / 16 | state 1.1e-7, partial <= 7.0e-5 |
| BIRSim vs simulator / vs the stand-in from BIRSim's yin | B 8 (L4 r7), B 16 (L0 r0) | partials 3.2e-5 / 3.5e-5, state 3.3e-7 / 4.4e-7, old conv taps bitwise; self-test score 0.15 / 0.27 (state 3.0e-7 / 4.4e-7, partial 2.2e-4 / 4.1e-4); NKI trace + neuronx-cc + BIRSim ~2.5 s |
| self-test CPU emulation (`test_selftest_cpu.py`) | kda_decode_vs_torch_b8 / _b16, ranks 0 / 16 | pass (score 0.06 / 0.17); FAIL (code 45) for bf16 gate products, a NaN row, a wrong conv state, a permuted in-projection layout (q / k tiles swapped: caught only by the in-projection check) and swapped b rows |

### Timing: expected device time per component (and why)

The perf-sim models are not device measurements (rounds 15-16: kernels ran ~2x slower than their perf models; round
8's device profile put TensorE at ~27 ns per short matmul and VectorE ~2.5x faster than the model, while chains,
barriers and DMA queues bound the device time). The expectations below therefore use device rates: **~340 GB/s per
physical core** for static streams of >= 4 KiB contiguous per partition (round 15's DMA probe `c4k` / `c16k`), the
compiled GEMMs' marginal **~480 GB/s per rank** (this file's decode table: tp 8 vs tp 16 at B 1), **~27 ns per TensorE
matmul** with a short moving side, ~0.2-0.4 us per 512-column bf16 matmul and ~0.21 us per 128-column fp32 one.

| component (per program; both programs run in parallel) | B 8 | B 16 | why |
|---|---|---|---|
| in-projection stream (14.7 MB) | ~43 us | ~43 us | 14.7 MB at ~340 GB/s; its 480 matmuls (~13 us at ~27 ns) and 32 x^T transposes hide under it |
| state reads (B x 256 KiB, 512 B per descriptor) | ~6-10 us | ~12-21 us | round 11's form, ~200-340 GB/s, concurrent with the stream (shared bandwidth) |
| conv / gate / l2norm prologue after the last q / k / v tile | ~3-5 us | ~4-6 us | round 11's batched instructions |
| recurrence (round 11's per-row steps) | ~11 us | ~22 us | ~1.3-1.5 us per row: 4 S-stationary fp32 matmuls, 4 fp32 outer products (~0.21 us), 2 fp32 transposes, 4 VectorE passes over S; o_proj^T (4.2 MB, ~12 us) and the state stores stream under it |
| gated RMSNorm + o_proj + partial stores | ~10-14 us | ~10-14 us | 32 matmuls of 512 columns (~7-12 us) after the last row; 8 stores of [B, 512] fp32 |
| **kernel** | **~70-80 us** | **~85-95 us** | DMA floor 23.7 / 28.3 MB per program = ~70 / ~83 us at 340 GB/s; the tail after the stream overlaps the o_proj^T and state stores |
| torch around it: partial sum, aux / slot clamp, index_put of the new states | ~15 us | ~27 us | index_put reads + writes B x 512 KiB per rank (~0.7 TB/s) |
| **composed decode phase** | **~0.09-0.10 ms** | **~0.11-0.12 ms** | round 11: ~0.18 / ~0.19 ms (in-projection 27.3 MB + o_proj 8.4 MB at ~480 GB/s = ~74 us, the barrier copy, the kernel ~40-65 us modeled, two GEMM launches) |

Expected: ~-80 us (B 8) and ~-70 us (B 16) per KDA layer, ~-2.7 / ~-2.4 ms per 8- / 16-row step over the 34 KDA
layers (the hypothesis: ~-70 us per layer, phase ~0.10-0.12 ms). If the step does not move by >= ~1 ms, the bound is
the kernel's own DMA queues (the state reads' 512 B descriptors, the default-form weight DMAs) or the index_put: the
post-round region probe (`bench_kda.py --phase decode --B 8 16 --impls nki nki_r11 torch`) decides.

neuronx-cc perf-sim spans (one call, both programs identical; `test_kda_decode_fused_nki.py` (g), layer 4): **105.0 us
at B 8, 129.9 us at B 16** per program (TensorE 120.9 / 139.1 us of modeled busy time over 657 / 741 instructions,
~0.18 us each; VectorE 34.4 / 56.5 us; ScalarE 8.2 / 12.1 us; GpSimd 3.9 / 5.6 us; the DMA track's transfers 259.7 /
340.8 us, overlapping). The model prices each in-projection matmul at ~0.17 us (6x the device's ~27 ns), so its
in-projection is TensorE-paced (~5.5 us per 1 MiB tile against ~3 us of DMA at 340 GB/s), and it serializes the DMA
triggers on one track (round 11's kernel alone: 40.7 / 65.1 us modeled, without the two GEMMs). With TensorE at the
device rate the same schedule is DMA-paced: the device expectation above.

### Region compiles (device-free, `scripts/region_compile_gate.py`)

The production regions compiled by the engine's own compiler path (lite native backend -> neuronx-cc, trn2, LNC2) on
meta tensors with rank 0's real shards, every new kernel inside its region (debug-level neuronx-cc log for the SBUF
allocator's report):

| region (case) | compile | SB spills (nc00 / nc01) | kernel spills | layer spills |
|---|---|---|---|---|
| `r_layer_kda_decode`, layer 4 (KDA + MoE), B 8 / 16 (`dec_kda`) | 21 / 22 s | 0 / 0 | 0 | 0 |
| `r_layer_kda_decode`, layer 0 (KDA + dense), B 8 / 16 (`dec_kda_dense`) | 11 / 11 s | 0 / 0 | 0 | 0 |
| `r_layer_dsa` at decode, layer 3, B 8 / 16 x C 8192 / 9216 (`dec_dsa`) | 32-35 s | 0 / 0 | 0 | 0 |
| self-test `_kda_decode_region`, B 8 / 16 (`st_kda_dec`) | 7 / 8 s | 0 / 0 | 0 | 0 |
| self-test `_mhc_norm_region` / `_mhc_norm_torch_region`, N 1 / 2 / 8 / 16 (`st_mhc`, `st_mhc_torch`) | 4-6 s | 0 / 0 | 0 | 0 |
| self-test `_kda_decode_torch_region`, B 8 / 16 (`st_kda_dec_torch`, `--cc-flags ""`) | 6 / 5 s | (no report) | - | - |
| `r_layer_kda_prefill`, M 16384 (`layer_kda`) | 179 s | 671 / 628 (the retained code's: unchanged) | 0 | 0 |
| `r_layer_dsa` at prefill, M 16384, C 4096 / 8192 / 9216 (`layer_dsa`) | 167 / 181 / 297 s | 159 / 158, 624 / 623, 1515 / 1396 (XLA tensors of the region; at C 9216 the untouched round-14 tree gives the same 1515 / 1396 and 92 layer spills: prefill unchanged) | 0 | 0 / 0 / 92 |

The torch decode block (`st_kda_dec_torch`, and round 11's reference region, which compiled and ran on device in rounds
11-16) fails neuronx-cc with `[NCC_IMGN901]` only under the gate's debug log level (NOTES.md, round 17); without it, as
the service compiles, both compile.

### Self-test (kda_decode_vs_torch, codes 45 / 46 / 47 unchanged)

Same cases, inputs and limits as round 11 (layer 4, this rank's shard, fresh 17-slot pools with non-zero states,
distinct slots, input rows x10, B 8 and 16); the production region is the fused kernel + the engine's pool writes,
the reference region the compiled torch block from the kernel's yin (+ the compiled in-projection GEMM); the in-proj
check and the partial-precision rule above. Expected on device: state ~1e-7, partial <= ~4e-4 (score <= ~0.3), yin rel
~1e-5 with a few 1-ulp flips.

## Plan 9 (glm-open-01): head-group pipelined fused decode kernel. Measured slower: not for integration

`kda_decode_fused_tkg` on branch `vibesys-work/glm-8k1k/plan-9` splits each program's 4 heads into 2 groups. The first
group's front and recurrence interleave with the second group's weight tiles (ring 6). Round 17's kernel is kept as
`kda_decode_fused_tkg_r17` (impl "nki_r17"). It is correct on device: conv / yin / state bitwise equal to round 17's,
partial rel 5e-8, deterministic, self-test score <= 0.06 at B 8 / 16 / 32 / 64. It is slower. Device time of the kernel
alone, layer 4 tp 8, 3 interleaved rounds (j57):

| B | round 17 (us) | plan 9 (us) | ratio |
|---|---|---|---|
| 8 | 156.9-157.2 | 156.2-157.4 | 1.00 |
| 16 | 208.3-209.8 | 224.1-227.2 | 1.08 |
| 32 | 332.7-333.3 | 356.9-357.4 | 1.07 |
| 64 | (B <= 32) | 623.9-624.4 | - |

Run-to-run spread of one kernel against itself (j53): <= 0.3%.

What the NTFF profiles show (j53 round 17, j57 plan 9, B 16, per physical core):
- **Fixed preamble:** ~16 us of NEFF preamble (semaphores, table loads) come before the first kernel DMA.
- **Weight stream:** 20 -> 91 us for 14.7 MiB, ~250 GB/s with a dip at 30-40 us. The dip is the in-order GpSimd queue:
  the tile DMA triggers (SWDGE) wait behind the gate's GpSimd multiply. That multiply waits on TensorE, and TensorE waits
  in program order on the conv-window transposes, which wait for the 16 rows' conv slot reads (Sync HWDGE, 20 -> 50 us).
  In plan 9 the same stall is longer (DMA idle 30-60 us) and the stream ends at 138 us.
- **Recurrence (round 17):** TensorE-bound, 96 -> 186 us, ~5.3 us per row. Every fp32 matmul runs as 2 x (LDWEIGHTS +
  MATMUL) at ~0.33-0.56 us each: the S-stationary [m_u, m_o] products and the K = 1 outer products, plus the fp32 k / u
  transposes. Splitting the heads in groups doubles the k / u transposes (32 -> 64 each at B 16), which adds ~13 us of
  TensorE.
- **o_proj^T loads:** the compiler issues them late (146-185 us), so the o_proj waits at the end.

Next step: reorder the queues, not the heads. Emit the conv-window transposes after the in-projection tiles. Move the
gate multiply off GpSimd. Keep one head group, or pack two rows per u / k transpose. Then cut the recurrence's fp32
TensorE passes.

### Plan 9 iteration 2: round 17's kernel with its queues reordered. Measured faster, bitwise round 17

Production `kda_decode_fused_tkg` is round 17's kernel again (the head-group form above is dropped), with five switches
(module constants, every instruction and operand unchanged): `RING = 6` in-projection ring slots (round 17: 4);
`DYN_SPLIT` the scalar-offset conv-slot and state reads alternate the SP / ACT HWDGE queues (round 17: SP, ACT only for
the first 8 rows' states); `CONV_LATE` the conv-window transposes and old-tap stores emitted after the in-projection
loop; `OPROJ_EARLY` the o_proj^T heads in 4 ring slots of their own, loaded right after the last in-projection tile;
`GATE_VEC` the gate's exp(A_log) multiply on VectorE. Resident SBUF 130.4 KiB per partition at B 16, 145.0 KiB at B 32
(round 17: 82.4 / 97.0); the region gate (dec_kda M 16, st_kda_dec M 16 / 32) compiles with no spills.

Correct on device (j82): conv, yin, state and the partial bitwise equal to round 17's at B 8 / 16 / 32, deterministic,
self-test PASS (score <= 0.05); the CPU rung (NKI simulator vs round 17, BIRSim, trace checks) passes. Device time of the
kernel alone, layer 4 tp 8, 3 interleaved rounds in the same job (j82):

| B | round 17 (us) | plan 9 it 2 (us) | ratio |
|---|---|---|---|
| 8 | 157.6-157.9 | 141.6-142.3 | 0.90 |
| 16 | 208.2-209.2 | 197.8-198.1 | 0.95 |
| 32 | 333.7-334.2 | 283.1-284.2 | 0.85 |

Composed decode phase (kda_decode + pool writes, device ms): B 8 0.202 -> 0.200, B 16 0.292 -> 0.277, B 32 0.491 ->
0.471. One switch off at a time (j82, 2 rounds): DYN_SPLIT off 0.98x round 17 at B 32 (it carries B 32: SP issues ~1 us
per scalar-offset read and was 81% busy, j76 NTFF), equal at B 8 / 16; RING 4 +7 us at B 16, +6 us at B 32; CONV_LATE off
+2 us at B 16, +16 us at B 32; OPROJ_EARLY off and (j76) GATE_VEC off: no change (neutral: they could be dropped, and
OPROJ_EARLY's 32 KiB with them). The compiler reorders each engine's stream: CONV_LATE's transposes still ran at 49-64
us on TensorE in j76.

What binds now (j82 NTFF, B 16): the weight stream runs at ~550 GB/s from 20 to 80 us (no stall), then TensorE is
~100% busy from 80 to 200 us: the recurrence's fp32 matmuls, per program at B 16 the K = 1 outer products (128
LDWEIGHTS + MATMUL passes, ~100 us of PE) and the S-stationary [m_u, m_o] products (~86 us), the k / u transposes ~23
us. The state stores of the last rows bunch at 170-200 us behind the RMSNorm rsqrt on GpSimd's in-order queue. Packing
two rows per k / u transpose is blocked by the quadrant rule (single-partition matmul operands start at partition 32 h,
and the 4 heads use the 4 quadrants). A larger cut needs fewer fp32 TensorE passes in the recurrence, which changes the
state's arithmetic path (no longer bitwise round 17's).

## Plan 20 step 1 (glm-open-01): in-place pool writes from the fused decode kernel. Correct, too slow: KILL

Switch `IN_PLACE` (off in production) in `kda_decode_fused_nki.py`: the kernel stores each row's new conv taps and state
into the pools at its slot (3 scalar-offset HWDGE writes per row: taps 1-2 from the slot staging, the new tap from yr,
the state from SB; the reads' SP / ACT alternation) and returns (part, yinx); `RETURN_POOLS` also returns the pool
inputs. Probe: `bench/probe_kda_inplace.py` (device job j90, layer 4 tp 8, one core).

Correct everywhere: pools bitwise the copy path's after 2 chained steps at B 8 / 16 (every slot; untouched slots
unchanged), partials bitwise, deterministic; slot 3's state is the same with other batch-mates (isolation, both paths);
the engine's padding (rows on scratch slot 0) leaves the live slots bitwise (slot 0 itself differs from the copy path's
index_put, deterministically). A region reading `ssm_pool[slots]` after the kernel sees the new state.

Aliasing: NKI declares it when the kernel returns its pool inputs (`operand_output_aliases` {3: 1, 4: 2}; empty for
`IN_PLACE` alone), but the lite backend still logs `Mutated inputs: []` for both regions (torch never sees the
mutation; the HOP marks it hidden from autograd).

Too slow (device ms, 3 interleaved rounds):

| B | phase, copy path | phase, in place | phase, kernel without the writes | kernel alone, prod | kernel alone, in place |
|---|---|---|---|---|---|
| 8 | 0.199-0.200 | 0.195-0.196 | 0.176 | 0.140 | 0.159 |
| 16 | 0.275-0.276 | 0.258-0.259 | 0.224-0.225 | 0.196 | 0.238 |

The copy costs 51 us at B 16 (24 us at B 8); the 48 extra scalar-offset writes cost the kernel 42 us (19 us at B 8):
SP and ACT issue each at ~0.9 us and were already the binding queues. Net saving 17 us at B 16, 4 us at B 8: under
the step's 25 us bar. A cheaper write form (the state and conv stores on the idle GpSimd SWDGE queue, or one conv write
per row) is unproven on the device.

### Plan 20 iteration 2 (j93): the writes on GpSimd's software DGE, and the declared-alias form

Switch `IP_QUEUE` (in-place writes on "hw" = SP / ACT HWDGE, j90; "swdge" = GpSimd software DGE; "default" = the
compiler's choice). Every variant is bitwise the copy path (2 chained steps at B 8 / 16, untouched slots, isolation,
padding, read-after-kernel), deterministic. `RETURN_POOLS` gets NKI's `operand_output_aliases` {3: 1, 4: 2}; the lite
backend logs `Mutated inputs: []` for every in-place region either way. Device us, 3 interleaved rounds:

| variant | phase B 8 | phase B 16 | kernel B 8 | kernel B 16 |
|---|---|---|---|---|
| copy path (prod kernel + `pool[slots] = new`) | 200.6-201.2 | 276.6-277.2 | 143.0-144.2 | 199.6-200.9 |
| kernel, no writes (ceiling) | 176.2-177.3 | 225.8-226.2 | | |
| in place, HWDGE (`ip`) | 196.7-197.4 | 260.2-260.6 | 159.2-159.4 | 238.3-238.9 |
| in place, SWDGE (`ip_sw`) | 192.9-193.3 | 260.4-260.6 | 161.1-161.3 | 236.4-236.7 |
| in place, compiler default (`ip_def`) | 193.1-193.6 | 259.3-260.3 | 161.0-161.3 | 236.6-236.8 |
| in place + returned pools, HWDGE (`ipr`) | 256.7-257.6 | 339.9-340.1 | 159.2-159.4 | 238.6-238.9 |
| in place + returned pools, SWDGE (`ipr_sw`) | 256.5-257.0 | 324.7-325.1 | 160.7-161.4 | 236.2-236.6 |

- **The queue barely matters.** The writes cost the kernel ~37-40 us at B 16 on either queue (~17 us at B 8); SWDGE
  saves ~4 us of phase at B 8 and nothing at B 16. The cost is the 48 scalar-offset write descriptors, not the queue.
- **The declared-alias form is slower than the copy path** (+63 / +48-63 us of phase at B 16 / 8): returning the pools
  makes the region carry them out (a full-pool copy), so it cannot be integrated.
- Only the hidden in-place form is faster than the copy path: -16.6 us (-6.0%) at B 16, -4 to -8 us (-2 to -4%) at B 8.

### Plan 20 step 2 (j99): the engine's decode in place (production)

`kda.DECODE_IN_PLACE = True`: `engine._attn_kda_decode` calls `kda.kda_decode_in_place` (kernel
`kda_decode_fused_tkg_ip`: plan 9's body, `_fused_decode(..., in_place=True)`, HWDGE writes; it also stores the current
q | k | v as `yq` for the self-test's yin) and no longer writes `pool[slots] = new`. The copy path stays as
`kda.kda_decode` (plan 9) and `DECODE_IN_PLACE = False`. Contract (consumed pools, as plan 4's `sh`): nothing in the
region reads or passes on the pools after the kernel; `tests/test_kda_decode_in_place.py` checks the engine's and the
self-test's regions from the source (and that the checker flags a planted read). The self-test's kda_decode_vs_torch
cases also run the in-place region and fail unless its partial, yin and whole pools are bitwise the copy region's.

j99 (one core, layer 4 tp 8): CPU tests pass (contract, NKI simulator in place vs copy over 2 steps, self-test CPU
kda decode cases, fused-kernel subset); the engine's decode layer region compiles without spills at M 8 / 16; the
device self-test passes both cases (in-place bitwise the copy region); 4 chained steps at B 8 / 16 bitwise plan 9's
copy path (every slot, deterministic), isolation and padding pass. Device us, 3 interleaved rounds:

| B | phase, plan 9 copy path | phase, in place | phase, no writes | kernel, plan 9 | kernel, in place |
|---|---|---|---|---|---|
| 8 | 199.2-199.9 | 195.7-196.3 | 175.9-176.8 | 139.7-140.5 | 158.9-159.2 |
| 16 | 276.5-276.9 | 261.1-261.9 | 225.7-225.8 | 196.2-196.5 | 238.5-238.7 |

## Plan 8 (glm-i15-01): the in-place decode kernel's pool I/O off the recurrence (stage A), batched heads (stage B)

Production `kda_decode_fused_tkg_ip` is `_fused_decode(..., in_place=True, stage="B")` (`O_SEL = "pe"`). Retained:
stage A as `kda_decode_fused_tkg_ip_a` (impl "ip_a", `kda.kda_decode_in_place(..., retained="a")`) and plan 20's kernel
as `kda_decode_fused_tkg_ip_p20` (impl "ip_p20", `retained=True`); the copy kernel `kda_decode_fused_tkg` (the
self-test's copy region) is unchanged. Stage A changes no compute instruction or operand:

- one scalar-offset conv write per row (taps 1..3 token-major, built by bit-exact bf16 transposes of F's taps 1..3;
  plan 20: two writes per row) on ACT, the state writes on SP only;
- every row's state resident for B <= 16 (`NSB_ALL`; +16 KiB per partition: 149.5 KiB at B 16);
- the recurrence's PSUM->SBUF copies (k rows, u rows) on VectorE (plan 20: ACT, behind the write triggers);
- `READ_ROW`: one state read per row on SP in the state write's own pattern `[[D, D], [D * D, Hp], [1, D]]` (plan 20:
  one per head, alternating SP / ACT); `CONV_EARLY`: every conv write issued as soon as its taps are built.

j13 (one core, layer 4 tp 8; stage A without READ_ROW / CONV_EARLY): the device self-test passes (in place bitwise the
copy region at B 8 / 16), the kernel alone is bitwise plan 20's over 4 chained steps at B 8 / 16 / 32 (part, yq, yinx,
both whole pools; deterministic), 4 chained steps bitwise the copy path, isolation and padding pass, the decode layer
region compiles without spills at M 8 / 16. Device us, 3 interleaved rounds:

| B | kernel, plan 20 (ip_p20) | kernel, stage A | kernel, copy (no pool writes) | phase, plan 20 | phase, stage A | phase, no writes |
|---|---|---|---|---|---|---|
| 8 | 159.2-159.5 | 140.7-140.8 | 142.5-142.8 | 196.2-197.3 | 187.9-188.4 | 176.7-177.0 |
| 16 | 238.2-238.7 | 189.9-190.5 | 198.2-198.7 | 261.1-261.5 | 224.8-226.0 | 225.4-225.8 |
| 32 | 517.8-518.0 | 336.6-337.1 | 283.8-284.3 | 555.6-556.3 | 365.6-365.7 | 325.0-325.0 |

What the j13 NTFF (stage A, B 16, per physical core, 187 us) shows:
- **The state write chain waits on completion.** Per row SP issues TENSOR_LOAD (0.45 us) + DMA_DIRECT2D (0.7-0.8 us,
  512 descriptors of 512 B) and then waits ~2.0 us on a semaphore for the write to complete before the next row's
  write (3.4 us per row: ~60% wait, ~40% issue). The first write starts at 113 us although row 0's update ends at ~90:
  every write waits for all 64 per-head state reads, and ACT's half of them ran 46-110 us behind the prologue's
  activations (SiLU, sigmoid) on the same in-order queue.
- **The conv write chain is issue cost.** ACT issues each row's 9 KiB write at ~2.8-3.4 us (DMA_DIRECT2D 1.3 us of
  descriptor generation); rows 6-15 waited behind the RMSNorm square (ACT, 128 -> 152 us) and ended the kernel at 186
  us, 10 us after the last part store.
- The recurrence now starts 13 us after the first mm1 (73.6 -> 86.6 us; service j6: 69 us) and is TensorE-bound,
  ~5.3 us per row (mm1 + outer product LDWEIGHTS / MATMUL pairs), 86 -> 172 us.

Stage A refined from that NTFF (`READ_ROW`, `CONV_EARLY`; still bitwise) and stage B on top, j22 (one core, layer 4 tp
8): stage B batches each row's 4 heads: ONE fp32 matmul with the row's states as the moving side ([128 k, 4 x 128])
against a 16-row group stationary of [m_u, m_o] columns (output partition 32 h + j: u-part, 32 h + 16 + j: o-part),
the diagonal blocks plus beta v / (q.k) beta v (one fp32 transpose per group) added by 4 quadrant VectorE adds into a
block-diagonal u tile (off-diagonal blocks stay 0), ONE fp32 outer product with that tile as the moving side and row
b's k rows (the group's k transposed once, masked to row b) as the stationary, and (`O_SEL = "pe"`) ONE selector fp32
matmul per row gathering its o rows into the group's PSUM tile (`"vec"`: 4 masked VectorE quadrant ops per row;
neuronx-cc rejects 1-partition accesses that do not start on a quadrant). Every check passes: the device self-test
(stage A' in production, bitwise the copy region), kout (kernels alone, 4 chained steps vs ip_p20: ip_a0 / A' bitwise
everything; ip_b / ip_b_pe: conv pool, yq, yinx bitwise, state <= 1.4e-8 rel, partial <= 6.0e-6 rel (0 at B 8 / 16),
untouched slots unchanged, deterministic), 4 chained steps / padding / isolation vs the copy path (A'), isolation (B).
Device us, 3 interleaved rounds (kernel alone; phase = the composed decode region):

| B | kernel ip_p20 | kernel A (j13) | kernel A' | kernel B vec | kernel B pe | phase ip_p20 | phase A' | phase B vec | phase B pe |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 159.0-159.8 | 141.1 | 129.0-129.6 | 131.1-131.5 | 123.0-123.2 | 195.6-196.0 | 175.3-175.9 | 167.7-168.2 | 162.7-163.0 |
| 16 | 237.3-238.4 | 188.9-189.6 | 178.6-179.3 | 186.8-187.7 | 164.4-164.9 | 261.0-261.2 | 216.6-216.7 | 208.9-209.5 | 214.3-215.2 |
| 32 | 517.9-518.5 | 337.1-337.4 | 316.0-316.2 | 319.9-320.0 | 315.1-316.5 | 555.8-556.5 | 346.7-346.9 | 354.5-355.3 | 354.1-355.7 |

The copy kernel (no pool writes) runs 140.2-141.2 / 195.7-196.5 / 281.5-281.9 us. The j22 NTFFs (B 16): A' starts the
state writes at 92 us (j13: 113) and ends at 171 us, the state writes 3.4-3.9 us apart (TENSOR_LOAD + DMA_DIRECT2D
~1.3 us of issue, then ~2 us waiting on the previous write's completion: the in-place writes to one pool tensor are
completion-serialized), now under the recurrence's ~5 us per row. Stage B (vec) cuts TensorE from 391 to 252 us busy
(recurrence: 2 x 32 LDWEIGHTS / MATMUL pairs instead of 2 x 128) but is VectorE-bound (85 us busy: 4 adds + 4 masked
o ops + 4 updates per row); `"pe"` moves the o gather to TensorE. Stage B is served (B 16 kernel 164.7 us, <= the
plan's 175); at B 32 (not routed by the engine today) its composed phase is ~8 us slower than A'. Phase and kernel
disagree by 22-50 us depending on the variant (B pe +50, A' +38, B vec +22): unexplained; the service step decides.

j28 (the committed served stage B, one core): the decode layer region compiles without spills at M 16 / 8 (168.6 KiB
SBUF per partition at B 16); the device self-test passes in tolerance mode (in place vs the copy region: yin, conv pool,
untouched slots bitwise, state 7.1e-9 / 6.8e-9 rel at B 8 / 16, partial bitwise); kernel alone vs ip_p20 over 4
chained steps: conv / yq / yinx bitwise, state <= 1.4e-8 rel, partial <= 6.0e-6 rel (B 32; 0 at B 8 / 16),
deterministic; vs the copy path (4 steps, every slot) state <= 1.44e-8 rel; padding and isolation pass. Times repeat
j22: kernel 123.3-123.9 / 164.5-165.2 / 316.4-317.2 us at B 8 / 16 / 32 (ip_a 129.5-129.7 / 179.3-180.0 / 316.3-316.8,
ip_p20 159.7-159.9 / 238.5-239.1 / 518.4-519.7); phase 163.1-164.0 / 215.0-216.0 / 355.0-355.9 (ip_a 176.8-177.4 /
216.5-217.0 / 347.1-347.2). NTFF (B 16, 161 us): the recurrence runs 83 -> 132 us (~3.1 us per row; A': ~5.3); the
state writes, 3.4 us apart and completion-serialized, end at ~152 us and now bound the kernel with the o_proj tail
(part stores 149-160 us). Next lever: the state write chain (fewer / larger state writes, e.g. a k-major pool layout).

### glm-gpu-01 plan 5: the conv writes / stage-B setup are not the kernel's bound (killed)

Plan 5 moved stage B's per-row conv writes into the recurrence (after each row's state write, ACT) and hoisted the
constant-only setup (sk4 / so4 / SELK / SELO / eye128 / SELD, the MS / KC / WC / URB memsets) to the kernel start,
bitwise (j12, one core, layer 4 tp 8: kout over 4 chained steps vs stage B, every output and both pools; the device
self-test). Kernel alone, us, 3 interleaved rounds (median): B 8 124.7 vs 122.3 (stage B), B 16 163.5 vs 164.6, B 32
314.2 vs 316.7; variants: setup on VectorE (SELD / memsets / KB) 116.8 / 158.5 / 300.2, conv writes by the GpSimd
SWDGE 134.3 / 185.6 / 309.7, behind the partial stores 124.8 / 163.6 / 314.8. Below the plan's 10 us kill line at B
16: reverted (the code is in the plan-5 branch history, 1d14a530). The NTFFs (B 16, pcore 0) show why: the
recurrence already starts ~7 us after the last in-projection matmul (in-projection 24-89 us, first mm1 96 us), and
the kernel is bound by the per-row in-place state writes on SP (`store_row`): 16 writes 106.6 -> 169.8 us, ~4 us
apart against the recurrence's ~2.8 us per row (updates 104-148 us), 40.6 us of SP semaphore waits; the last part
store follows at ~174 us. The ACT conv-write chain runs under the recurrence wherever it is issued. The in-situ
gap (195 us per call in the service NTFF vs ~165 alone) is not this kernel's instruction order. Next lever: the state
write chain (two queues, or fewer / larger writes).

## Plan 20 (glm-i15-01): the decode phase's glue around the served kernel

(Not glm-open-01's plan 20 above.) The composed decode phase (`kda_decode_in_place`) ran 50 us (B 16) / 40 us (B 8)
over the stage-B kernel alone. Three per-layer-call pieces of torch glue sat around the kernel in every region:

- `_decode_aux` (dt_bias transpose, exp(A_log) broadcast, o_norm, cat into [128, 2 Hl + 1] fp32), computed on the
  device in every call though it depends only on weights;
- `parts[0] + parts[1]` (fp32 [B, 4096]), which neuronx-cc lowered to 64 TensorE LDWEIGHTS / MATMUL pairs (transposes)
  + ACT / DVE copies per core;
- the slot clamp (`.to(int32)` is already a no-op: the engine's slots are int32).

Now: `shard_kda` stores `w["dec_aux"]`, built once at load by `decode_aux_load`: the same torch expression in a one-off
compiled region on neuron:0, read back (exact). The device's exp(A_log) is NOT the CPU's: j44 found all 272 KDA layer x
tp-8 shards differ from the CPU `_decode_aux` in the last ulps (max 1.4e-6 rel), which moved the state ~6.5e-7 rel
over 4 steps (above plan 8's 5e-8 tolerance); the device-built aux is bitwise the region's (j46, 272 / 272). Under a
device-free compile (NEURON_RT_FAKE_INSTANCE_TYPE: the region gate) and on a CPU-only host it falls back to the CPU
`_decode_aux` (the gate sees shapes only). `decode_fused_args` / `decode_kernel_args` pass `w["dec_aux"]` when present
(`decode_aux`), and `sum_parts` adds the two program partials on a [2, 128, B * 32] view (bitwise; the j44 NTFF shows no
TensorE instruction for it). The clamp stays (`decode_slots`: no cast when already int32).

Device jobs (one core, layer 4 tp 8, `probe_kda_inplace` parts auxcheck / gcheck / gtime / prof), us, 3 interleaved
rounds (one process per round), j46 (j44 the same within 1 us):

| B | head phase (ip_head) | new phase (ip_glue0) | aux only | add only | glue0 without clamp | kernel alone |
|---|---|---|---|---|---|---|
| 8 | 162.9-164.1 | 134.1-134.2 | 151.6-152.5 | 147.0-147.4 | 129.1-129.5 | 123.0-124.1 |
| 16 | 214.9-215.3 | 171.9-172.5 | 188.1-188.6 | 198.3-199.0 | 171.3-171.7 | 165.0-166.4 |

The phase-minus-kernel gap falls from 40 / 50 us to 11 / 7 us at B 8 / 16. The clamp costs ~4.7 us at B 8 (0.6 at
B 16) inside the new phase; removing it needs the engine (one clamp per region, or none: the engine's slots are always
in range) and is left for the lead. Checks (j46): every glue arm bitwise the head's phase over 4 chained steps at B 8 /
16 (partial, both whole pools), deterministic, untouched slots unchanged, the engine's padding (rows on scratch slot 0:
live rows' partials and slots 1.. bitwise); vs the copy path within plan 8's tolerance (state <= 1.44e-8 rel, partial
bitwise), isolation; the device self-test passes (kda_decode_vs_torch B 8 / 16: state 1.9e-8 / 1.8e-8 rel vs the torch
block, which also computes exp on the device; it read 3.1e-7 with the CPU aux of j44); the in-place CPU tests pass.
The region gate: j44 (the same region graph, dec_aux an input) compiled dec_kda M 16 / 8 with 0 spills; j46's gate run
segfaulted in the then-unguarded device call inside the device-free compile (now guarded, CPU test
`test_load_time_aux_device_free`).

NTFF at B 16 (j44, one call, per physical core): head phase 227.5 us profiled: the aux transpose / cat 14-41 us (8-10
instructions on TensorE / ACT / DVE / SP queues the kernel shares), the kernel's ACT / DVE / SP queues ending at
203-226 us (kernel alone: 168-177), the partial add 203-223 us (64 TensorE + 4 ACT + 4 DVE + 8 copies, 36.9 us busy per
core). New phase 188.2 us profiled: no aux or add instructions; kernel 14-186 us; kernel alone 178.3 us (kernel
14-177). Next lever: the kernel itself (the state-write chain, plan 8) and the clamp at B 8.

## Plan 22 stage 1 (glm-i15-01): an NKI prefill front kernel (conv + SiLU + conv state), impl "nki_f" (default)

`kda_front_nki.kda_front_tkg` (impl "nki_f", the default since plan 22; impl "nki" stays the control): after the torch in-projection (no "in" barrier) ONE
kernel per token block (grid 2, channels of q | k | v split by program) runs the causal depthwise conv in fp32 in torch's
tap order over blocked tokens (partition p owns tokens [R p, R p + R), R = T / 128, one DMA of [128, R + 3, 512] bf16
with a 3-row halo per slab; partition 0's halo is the incoming state), SiLU on ScalarE, and the new conv state by one
scalar-offset HWDGE read of yin rows max(nv - 3, 0) .. + 2 plus an exact 0/1 select of 3 of [convst; those rows] (no
one-hot over T). The taps reach every partition by K=1 ones matmuls of their three bf16 parts (exact for any fp32 tap).
CPU: simulator and NEFF + BIRSim y within 1e-7 rel of `_in_conv`, new_conv bitwise (nv 0 / 1 / 2 / 3 / mid / T).

j48 (commit 03847578, one LNC2 core, layer 4 real shard rank 0, tp 8, device ms medians of 30, same inputs per T;
outputs kda.jsonl sha256 eb622b39..., bench.log bd04e233...):

| row | T 2048 | T 4096 |
|---|---|---|
| composed `kda_prefill` nki (head) | 2.331 | 4.547 |
| composed `kda_prefill` nki_f | 2.129 (-0.202) | 4.258 (-0.290) |
| composed `kda_prefill` torch | 5.443 | 10.771 |
| front: torch `_in_conv` (GEMM + barrier + conv/SiLU + one-hot) | 0.915 | 1.775 |
| front: `_in_conv_nki` (GEMM + kernel) | 0.767 | 1.450 |
| front kernel alone | 0.263 | 0.634 |

Numerics: nki_f is BITWISE impl "nki" (partial, conv, ssm at nv T and at nv 1500 / 3000): the conv sums in the same
order and ScalarE's SiLU is what the compiled torch front uses. vs torch: partial 3.2e-5 / 3.6e-5, ssm 9.5e-7 / 5.1e-7,
conv bitwise (the head's own numbers). 3 calls bitwise; isolation (two junk fills of rows >= nv) bitwise for all impls.

Verdict: the plan's own kill line was 0.30 ms at T 4096 (measured 0.290); the lead accepted it as the default
(bitwise the head, -6.4% of the block, within the run's kernel bar). The kernel runs 0.26-0.32 ms per 2048-row block on
device against the plan's 0.09-0.15 and perf-sim's 0.19: it is VectorE-bound (perf-sim: 4 bf16 x fp32-broadcast
products at 4.4 us and 3 fp32 adds at 8.7 us per [128, 16 x 512] slab, x 3 slabs per program), the risk the plan named.
GpSimd takes no share (perf-sim 41 us per add). The cheaper form would be channel-major (per-partition taps:
`scalar_tensor_tensor` multiply-add, one product on ScalarE) at the price of bf16 in / fp32 out TensorE transposes.

### Plan 22 iteration 2: the channel-major front kernel, impl "nki_fc" (the default)

`kda_front_nki.kda_front_tkg_cm` (same arguments, outputs and math): per 512-channel slab one token-major DMA, bit-exact
bf16 TensorE transposes to channel-major PSUM copied (ScalarE) behind 3 halo columns (the incoming state, transposed);
per 128-channel tile the taps are per-partition scalars: acc = x0 w0 (ScalarE tensor_scalar), acc = (x_j w_j) + acc
(VectorE scalar_tensor_tensor, in place: the product rounded to fp32, then the add, torch's order); fp32 transposes back
to token-major and SiLU on ScalarE out of PSUM; the new conv state as before. Needs T a multiple of 1024 (the caller
pads; served blocks are 2048). perf-sim per 2048 block 145 us (token-major 191), VectorE 94 / ScalarE 83 / TensorE 87
/ DMA 109 us busy.

j50 (commit 68476de7, same shard / inputs as j48; its "nki" rows ran the then-default nki_f through a bench entry that
called the default impl, fixed since: compare with j48's nki 2.331 / 4.547):

| row | T 2048 | T 4096 |
|---|---|---|
| composed nki_f | 2.131 | 4.257 |
| composed nki_fc | 2.051 (-0.080) | 4.061 (-0.196; -0.486 vs j48 nki) |
| composed torch | 5.450 | 10.769 |
| front kernel alone nki_f | 0.266 | 0.634 |
| front kernel alone nki_fc | 0.160 | 0.406 |

nki_fc is bitwise nki_f (and so impl "nki", j48) at nv T and 1500 / 3000; vs torch partial 3.2e-5 / 3.6e-5, ssm 9.5e-7 /
5.1e-7, conv bitwise; 3 calls bitwise; isolation bitwise. The startup self-test's KDA prefill checks (prefill_selftest,
ranks 0 / 7, T 2048 / 4096, nv full and padded) PASS on the then-default nki_f (score 0.031-0.047 <= 1, conv equal,
deterministic); nki_fc's outputs are bitwise nki_f's on those shapes.

### Plan 22 and the protected isolation check (j55 on integration 5f339155)

j55 failed isolation (request 5 of the check's 8 concurrent ~2931-token passkey prompts, key 19494, answered
' a 5-digit number in digit form'); j59 on the stack without plan 22 passed. `scripts/kda_front_isocheck.py` replays the
check's prompts (its builder and seed) through the engine on one replica (cores 0-31, 4 DP groups, slot 1, start 0, T
4096, n_valid 2929-2931):
- j61: impl nki (torch front) vs nki_fc in fresh processes: every rank's 93 per-layer prefill outputs and every KDA
  layer's new conv / ssm slot rows have equal SHA-1s (0 differences over 32 ranks x 2 passes); first token ' ' for all 8.
- j64: greedy 8-token continuations alone, paired (both row orders) and staggered (the second prompt joins after 3
  decode steps): identical ids across the two impls in every scenario and identical to the alone runs; all 8 prompts
  retrieve their keys (request 5: ' 19494.</think>The pass').
The KDA prefill impl does not change the engine's prefill or decode on these prompts, so j55's miss is not reproduced
by the engine path; what remains is service-level (scheduling / pipelined decode timing, row cap, slot history), to be
checked by re-running the protected check. CPU: `test_service_chunk_zero_state` (n_valid in the second token block,
zero state, token-0 padding): the two front kernels bitwise, conv bitwise impl "nki".

## Plan 7 (glm-gpu-01): stage B's DMA queues and issue order re-planned (`ip_q`), bitwise stage B. Not served yet

`kda_decode_fused_tkg_ip_q` is `_fused_decode(..., stage="B", q="TCG")`: plan 8's stage B with queue placement and
issue order changed only (every compute instruction, operand, PSUM accumulation order and evacuation engine kept):

- **T** the o_proj^T loads on HWDGE (SP / ACT alternating; stage B: GpSimd SWDGE, where heads 1-3 queued behind the
  RMSNorm rsqrt and landed at 157-163 us in the j12 NTFF) and the partial staging ring 2 -> 4 slots (+4 KiB per
  partition: 172.6 KiB at B 16, `sbuf_plan(..., q=...)`); the partial stores stay on the default (GpSimd) queue.
- **C** ACT's conv slot reads issued before its first gate activation: one exact bf16 -> fp32 ACT copy per row half
  from the conv staging into the gate's sigmoid output (overwritten by the sigmoid: WAW). The compiler had put the
  sigmoid's table load and data wait first in ACT's stream.
- **G** the o_proj^T loads issued after the last in-projection tile's matmuls, each gated by one tiny ACT write from
  that tile's PSUM into its slot (overwritten by the load). With T alone the compiler issued head 0's 1 MiB load first
  on SP (15.6 us), so the conv slot reads started at 32.7 us instead of 19.4.

`kda.DECODE_IP_KERNEL` ("ip_q" by default since plan 10; "ip" = stage B) picks the kernel `kda_decode_in_place` serves; "ip_q" or a probe arm name
("ip_q_<letters>", `kda.ip_kernel`) switches it at trace time. Measured and rejected (letters kept, off): **S** the
partial stores on HWDGE SP / ACT (they queue behind the state-write chain on SP); **O** the offset tiles by GpSimd at
the start + the slots load on SP (the conv reads issued 10 us earlier but ended at the same time: ~1.9 us of issue per
read and ACT's half stuck behind the gate); **R** rows >= 4's state reads after the in-projection; **V** the setup's
memsets / masks on VectorE (KB per row now competes with the recurrence's VectorE adds: TensorE waits ~1.6 us per row
on the outer product); **W** the state writes alternating SP / ACT (+10 us at B 16).

Device (one core, layer 4 tp 8, kernel alone; outputs, both whole pools bitwise ip_b over 4 chained steps at B 8 / 16 /
32, deterministic; the device self-test kda_decode_vs_torch passes with each arm served). Medians of 3 interleaved
rounds, us:

| arm | job | kernel B 8 | B 16 | B 32 | phase B 8 | B 16 | B 32 |
|---|---|---|---|---|---|---|---|
| ip_b (stage B) | j18 / j21 / j22 | 122.7 / 122.9 / 122.9 | 164.8 / 164.4 / 164.9 | 315.8 / 316.7 / 316.8 | 152.0 / 152.3 / 152.5 | 188.0 / 188.3 / 188.2 | 352.8 / 352.4 / 352.5 |
| T+S | j18 / j21 | 127.7 / 127.5 | 152.7 / 152.7 | 315.8 / 316.1 | 157.6 / 159.0 | 180.1 / 179.7 | 354.2 / 354.4 |
| T+S+O | j18 | 131.0 | 155.8 | 321.1 | 158.5 | 184.7 | 353.7 |
| T+S+O+R | j18 | 128.2 | 156.3 | 319.4 | 162.0 | 193.1 | 354.7 |
| T+S+O+R+V | j18 | 116.8 | 159.6 | 319.7 | 150.9 | 194.4 | 338.9 |
| W | j18 | 125.1 | 175.3 | 342.5 | 154.4 | 210.5 | 368.6 |
| T | j21 / j22 | 126.4 / 126.4 | 151.7 / 151.4 | 315.7 / 316.3 | 159.4 / 160.8 | 176.7 / 176.8 | 350.5 / 350.7 |
| C | j21 | 122.9 | 163.1 | 318.2 | 152.7 | 187.8 | 352.8 |
| T+C | j21 | 127.5 | 150.5 | 315.8 | 160.6 | 176.8 | 350.1 |
| T+S+C | j21 | 128.0 | 153.6 | 315.3 | 159.5 | 178.6 | 352.9 |
| T+G | j22 | 126.9 | 152.6 | 314.6 | 154.4 | 177.8 | 345.8 |
| **T+C+G (ip_q)** | j22 | 127.2 | 150.0 | 316.3 | 154.5 | 176.9 | 347.0 |

So at 16 rows the kernel is 14.9 us faster and the composed phase 11.3 us; at 8 rows the kernel is 4.3 us slower
(T's HWDGE loads cost SP / ACT issue time the 8-row kernel cannot hide) and the phase 2.0 us. j18's ip_q NTFF (T+S+O+
R+V, B 16): the tail is gone (last o_proj matmul 166.4, last partial store 167.4 us; the o_proj matmuls run back to
back), and TensorE still waits ~13 us on the conv-window transposes inside the in-projection. j21's T+C NTFF (B 16):
TensorE's in-projection waits are now the weight stream's (tiles 9-13 issued at 49-64 us); the recurrence runs ~3.6 us
per row.

Service path (j22, 64 cores, both replicas): ip_q_tcg's 6 synchronous 16-row steps from reset pools give every rank's
final streams and ids bitwise head's (64/64 ranks, both launches). The step timing did not run: the probe's second pool
reset (8 rows) ran out of device memory on every rank, for head as well (re-allocating the pools on d14de0f5; the probe
now zeroes them in place). Plan 10 (glm-gpu-01) serves ip_q (`DECODE_IP_KERNEL = "ip_q"`) together with plans 8
and 9; the startup self-test kda_decode_in_place runs the served kernel (its log line names it).

## Issue 18: small-batch decode dispatch, the hoisted slot clamp, the decode tail and the paired Schur rounds

**Serving defaults vs. opt-in.** The decode wins (`ip_n` at `B <= DECODE_IP_SMALL_B = 8` and stage B + N chains at
`B <= CHAIN_SMALL_B = 4`) are served directly without extra env flags (`DECODE_IP_KERNEL` remains available as a
control). The prefill kernel `kda_prefill_tkg2_bd` is **not served**: `PREFILL_KERNEL` stays plan 5's
`kda_prefill_tkg2`, and tkg2_bd is reachable as impl `"nki2_bd"` only. Bitwise tkg2 in the kernel-alone device runs
below, it still changed the served model's output on device: on the 8k1k C32 service (two replicas of TP8 x DP4),
the isolation probe's request 5 (8 concurrent ~2.9k-token passkey prompts) answered `' a 5-digit number in this
case'` instead of its key in two of two checks, and the same commit with only `PREFILL_KERNEL = "kda_prefill_tkg2"`
answered `' 19494.</think>The pass'` (the pre-issue-18 text). The AgentX C32 service passed its isolation probe with
tkg2_bd, so the divergence depends on the prefill shapes; which of the two changes (the VectorE scales or the
block-diagonal Schur rounds) causes it is open. Only the hoisted
slot clamp stays opt-in (`GLM_KDA_SLOTS_PRECLAMPED=1`, default off), because multi-layer block regions measured a
mixed tradeoff on silicon (issue 18 comment: 16 us slower at B 8, 38 us faster at B 32 in a 4-layer region).

- **Batch-aware served kernel** (`kda.served_ip_kernel_name`): with `DECODE_IP_KERNEL = "ip_q"`, `kda_decode_in_place`
  serves `DECODE_IP_SMALL_B_KERNEL = "ip_n"` (stage B + N, below) at `B <= DECODE_IP_SMALL_B = 8` and ip_q above.
  Basis: the plan 7 table (j22): kernel B 8 122.9 (ip) vs 127.2 (ip_q), B 16 164.4 vs 150.0; composed phase B 8 152.5
  vs 154.5; and N (device below). ip_n and ip_q are bitwise stage B (the arms change only DMA queues, issue order and
  staging slots), so the switch does not change any output. An explicit `DECODE_IP_KERNEL` ("ip", "ip_n" or a probe
  arm) is served as named; `DECODE_IP_SMALL_B = 0` restores ip_q everywhere. The self-test's log line names the kernel
  served at its B. Every served kernel is built at import time (`_FUSED_K_IP_N`, `_FUSED_K_IP_B_CHAIN`): defining an
  nki.jit kernel while dynamo traces fails.
- **Chains** (`kda.chain_kernel`): `kda_decode_fused_tkg_ip_b_pair` / `_ip_b_quad` (the pair / quad kernels on stage
  B's own queues + N) are served at `B <= kda.CHAIN_SMALL_B = 4` (the solo verify's live block, uc-c1 plan 4: drows =
  n). Device (below), before N: bitwise the ip_q chains; quad B 4 / 8 / 16 116.6 / 149.7 / 193.7 us vs 126.6 / 147.6 /
  185.4, pair B 4 / 8 113.0 / 146.8 vs 122.4 / 135.1: a win at B 4 only; with N at B 4: quad 114.5, pair 110.8 (~0.4 ms
  per solo verify step over 34 layers).
- **Slot clamp hoisted** (`engine.KDA_SLOTS_CHECKED`, `engine.check_kda_slots`): the engine checks its KDA slots on
  the host once per step (`decode_meta`: the rows' slots; `spec_launch`: the block rings `kall`, from which the verify's
  device kin / kout are gathered or are 0), and its KDA decode sites pass `slots_clamped=True`, so
  `kda.decode_slots(clamped=True)` hands the int32 slots to the kernel with no clamp op (plan 20 "glue0 without clamp":
  ~4.7 us per layer at B 8, 0.6 at B 16). Callers outside the engine (self-test, probes) keep the clamp.
- **Device runs (issue 18, trn2.3xlarge, one LNC2 core).** No torch_xla on the host (glibc), so the kernels ran
  standalone: `nki.jit(f)[2]` compiled to a NEFF and executed through nrt (`nki.runtime`), inputs from
  `synthetic_shard` (no checkpoint mounted), the in-place pools read back after each call; timings are nrt device
  benchmarks (medians of 3 interleaved rounds). Absolute numbers differ a little from the j-jobs (other shapes of the
  pools, synthetic weights); comparisons are within one run. Decode kernel alone, B 8 / 16: ip 121.4 / 155.3 us,
  ip_q 127.7 / 154.7 (the small-B dispatch holds on device).
- **Decode, the weight stream (item 3).** NTFF (ip_q B 16, ~160 us): setup to 21 us, the in-projection 21-86 us with
  TensorE waiting on the 1 MiB weight tiles (~230 GB/s per program, one SWDGE DMA per tile), the recurrence 86-143 us
  (TensorE-bound), o_proj 145-154. The state-write tail overlaps the o_proj; the conv-window transpose wait of the issue
  shows only in ip at B 16 (TensorE idle 33-46 us; ip_q's C fix removes it). A standalone stream of the same 14 tiles
  per program runs 64.0 us with one DMA per tile and 35.3 us with 4 column chunks per tile (any queue; 8 chunks with
  precomputed descriptors, `dge_mode.none`: 33.7), but in the kernel every split is a loss (letter P,
  `kda_decode_fused_tkg_ip_q_p`, bitwise): B 8 / 16 141.6-145.1 / 166.8-182.3 us vs 127.8 / 154.7. The chunks' DMA
  issue (~0.8 us of GpSimd per SWDGE chunk: GpSimd's DMA busy 18 -> 105 us) or their triggers (`dge_mode.none`: SP
  writes in program order ahead of the state reads) sit in the engines' in-order streams, and the in-projection does
  not end earlier. Overlapping the recurrence with the weight stream is not open either: stage B's recurrence runs
  per row over all the program's heads at once, so it needs every in-projection tile.
- **Decode, the tail (item 3; letter N).** NTFF (ip B 8, ~122 us): in-projection 27-72 us, recurrence 78-100, o_proj
  104-113, then ~9 us until the kernel's end. The tail is the o_proj partial's evacuation: stage B stages each 512-column
  chunk in a 2-slot ring (T: 4), so every PSUM copy waits for the store two chunks back (GpSimd SWDGE, ~0.72 us of
  issue per store, 2 per chunk). N (`Q_LETTERS`) gives every chunk its own slot (8 x 2 KiB per partition): bitwise,
  device B 2 / 4 / 8 / 16 / 32 98.8 / 106.8 / 118.8 / 153.7 / 326.5 us vs stage B 107.5 / 115.7 / 121.4 / 155.9 /
  328.9 (ip_q 107.0 / - / 127.7 / 154.7 / 323.1; ip_q + N at B 2 / 16 / 32: 104.3 / 155.9 / 323.5). Served as "ip_n" at
  B <= 8 and in the B <= 4 chains (B 16 stays ip_q: 1 us here, but j22 measured ip 14.9 us behind ip_q at 16). The
  serialized state writes (one scalar-offset HWDGE write per row, 512 B descriptors, ~53 GB/s, each waiting on the
  previous one's semaphore) end before the partial's stores after N; their queue does not matter (B 8, stage B + N:
  heads split SP / ACT 121.7 vs stage B 121.4; SP / GpSimd SWDGE 130.9; odd rows on SWDGE 129.8; rows alternating SP /
  ACT 119.7 vs 119.8), and fewer, larger partial stores lose (per 4 / 8 chunks: 119.6 / 121.3 vs 118.8). Not kept.
  (Stage B does not compile for B = 1 with this host's compiler (verifier: checkMatmultOutputs), before and after the
  issue's changes.)
- **Decode, the recurrence under the weight stream (measured loss, not kept).** NTFF (ip_n B 8 / ip_q B 16): TensorE
  is idle ~31 / ~46 us of the 59 / 69 us in-projection, VectorE ~44 / ~57 us. Probe (letter "H", not kept): heads
  0, 1's conv, norms and stage B recurrence (`recurrence_b` over a head range, two
  heads per S-moving matmul / outer product on local quadrants) right after their last tile (tile 7 of 14), heads 2,
  3's after the last tile, rows' states resident (B <= 16), not the chains. Bitwise stage B (outputs and both pools
  over 4 steps), but B 8: 141.8 us (stage B + N 118.7), B 16: 196.5 (ip_q 154.7); with the remaining tiles emitted
  between half A's rows (TensorE runs in program order, so they otherwise wait for the whole half): 131.9 / 183.6.
  Why: a stage B row costs about the same with 2 heads as with 4 (the half's recurrence took 23-26 us vs 28 for all
  four at B 8: the per-row chain mm1 -> u / o adds -> outer product -> state update is instruction latency, not
  columns), so the second half adds almost a full recurrence after the in-projection; the half's GpSimd work (KB
  masks) also pushes the SWDGE triggers of the o_proj^T loads (85-126 us vs 77-89). Splitting the recurrence's
  per-row chain itself (fewer instructions per row) comes before any overlap.
- **Decode, fewer instructions per recurrence row (measured losses, not kept).** Stage B row (B 8 NTFF, per core):
  TensorE one mm1, one o_acc and one outer-product fp32 matmul (N = 512 moving columns, ~0.6 us each; the profile's
  "TensorMatrix" rows), VectorE 4 diagonal-block u / o adds ([32, 128] from PSUM, 0.29 us each: a VectorE op costs
  ~0.15 us + ~1-1.5 ns per element per partition, whatever the partition count) and 4 state updates ([128, 128]
  scalar_tensor_tensor, 0.34 us). Both engines are near busy through the recurrence. Probes (all bitwise stage B,
  outputs and both pools over 4 steps):
  - u / o rows of every head in the same 128 columns (one [128, 128] add per row; mm1 as 4 accumulating matmuls with
    the stationary masked to each head's quadrant, the outer product as 4 K = 32 matmuls, o_acc at N = 128, one o
    transpose): VectorE adds 18.3 -> 4.6 us, but every fp32 matmul costs ~0.29 us of weight load whatever N, so 9
    matmuls per row instead of 3: B 8 142.2 us (stage B + N 118.9), B 16 182.4 (ip_q 154.8).
  - mm1 as one matmul plus an identity matmul accumulating the block-diagonal additive terms in its PSUM, the 4
    diagonal blocks copied by ScalarE (exact): VectorE free of the adds, TensorE +1 N = 512 matmul per row: B 8 126.8,
    B 16 162.0.
  - O_SEL "vec" (the o rows by VectorE masked ops, no o_acc matmul): B 8 133.4, B 16 171.1 (j22: 187.0 vs 164.7).
  - Bounds (results wrong, timing only; one class of work removed from every row): 3 of 4 u / o adds: B 8 -4.7 us, B 16
    -8.4; every o_acc matmul but each group's first: B 8 +8.5, B 16 -10.3; 3 of 4 state updates: B 8 +4.3; adds and
    updates: B 8 +2.8. The kernel time does not follow the recurrence's instruction count (the compiler's schedule of
    the state writes, the o_proj^T loads and the tail moves with it): at most ~4 % at B 8 / ~6 % at B 16 is available
    from the per-row ops, and each alternative above puts more on TensorE or ScalarE than it takes off VectorE. A
    cheaper per-row chain needs fewer fp32 PE columns (e.g. a single-pass reduced-precision matmul: not bitwise, a
    precision decision) rather than a re-split of the same work.
- **Decode, the 0 / 1 stationaries (kept: `kda_decode_fused_nki.ONEZERO`).** The l2norm / q.k / RMSNorm sums' `ones`
  and o_acc's SELD are flagged `is_stationary_onezero` (fewer fp32 PE passes). Bitwise on device (outputs and both pools
  over 4 chained steps), us before -> after: ip_n B 2 98.5 -> 98.3, B 8 119.1 -> 117.6; ip_q B 16 154.8 -> 151.6, B
  32 323.6 -> 323.5; quad B 4 (ip_b) 114.8 -> 114.7, B 16 (ip_q) 185.7 -> 182.6; pair B 4 (ip_b) 110.4 -> 111.5.
- **Decode, single-pass reduced-precision recurrence matmuls (bf16: opt-in, its own self-test bound).**
  - tfloat32 (`.view(nl.tfloat32)` of the fp32 operands): this host's compiler rejects it in MLIR verification
    ("'nisa.matmul' op 'stationary' must be a float type, got '!nisa.float32r'"), though the NKI front end accepts it.
  - bf16 (mm1's m and a per-row ScalarE bf16 copy of the state; the u / o rows, the k rows and SELD written bf16;
    the state update stays fp32 over the fp32 PSUM). Relative to the fp32 kernel (L2 / max): partial 3.1e-3 / 2.8e-3,
    state 8.5e-4 / 3.8e-3 at B 16, the same after 32 chained steps (no growth: the gates decay it). The self-test's
    `KDA_DEC_LIMITS` (state rel <= 1e-4, partial rel <= 1.5e-3, vs the compiled torch block) fail by ~8x / ~2x.
    Speed: B 8 122.3 us (onezero too: 121.1) vs 118.8; B 16 140.1 (141.2) vs 154.8 (-9.5 %). bf16 only on the outer
    product and o_acc (mm1 fp32, no state copy): same errors, B 8 124.3.
  - Opt-in (`GLM_KDA_DECODE_BF16_MIN_B=16`; default 0 = off, as for every output-changing kernel since the tkg2_bd
    revert): letter F (`kda_decode_fused_nki.Q_LETTERS`), kernel `kda_decode_fused_tkg_ip_q_bf` (ip_q + F, built at
    import as `kda._FUSED_K_IP_QBF`), served by `kda.served_ip_kernel_name` at B >= `kda.DECODE_BF16_MIN_B`; B <= 8
    stays ip_n, the chain kernels stay fp32 (F is off in chain mode). Device vs ip_q (both with ONEZERO), 32 chained
    steps: inputs x1 B 16 / 32 140.9 / 297.6 us vs 151.5 / 323.9 (-7.0 / -8.1 %), partial rel 3.1e-3, state rel
    8.8e-4; inputs x10 (the self-test's KDA_DEC_SCALE) 140.8 / 297.7 vs 151.8 / 324.0, partial rel 3.2e-3, state rel
    2.3e-3; conv pool and yin bitwise. The self-test's in-place check (`kda_decode_in_place`, served kernel vs the fp32
    copy region) uses `kda.in_place_tol(B)`: `DECODE_IN_PLACE_TOL_BF16` (state rel 6e-3, partial rel 1e-2, ~3x the
    measured) for ip_q_bf, DECODE_IN_PLACE_TOL otherwise; `kda_decode_vs_torch` (the fp32 copy region vs torch,
    KDA_DEC_LIMITS) is unchanged. Real weights (layer 4, rank 0 of the checkpoint, `block_inputs` rows, 8 chained
    steps, vs ip_q): partial rel 3.6-3.8e-3 (max rel <= 4.5e-3), state rel 2.1e-4 / 5.5e-4 (inputs x1 / x10, max rel
    <= 1.9e-3), B 16 / 32 140.4 / 298.4 us vs 151.1 / 324.3: inside DECODE_IN_PLACE_TOL_BF16 (~2.6x margin on the
    partial). The served model's outputs (the 8k1k isolation probe that caught tkg2_bd) decide whether it can be
    served by default; this host cannot run the engine.
- **Prefill (item 4).** `kda_prefill_tkg2_bd` (impl `"nki2_bd"`, not served: see above), bitwise plan 5's tkg2 (z and the state) on device:
  T 2048 / 4096 / 8192 1213.1 / 2387.9 / 4786.4 us vs tkg2_vs 1335.8 / 2636.3 / 5250.2 vs tkg2 1384.5 / 2683.0 / 5479.4
  (-12.4 / -11.0 / -12.6 % vs tkg2). Two changes:
  - "vs" (plan 5's per-head beta scales on VectorE instead of ScalarE: fewer activation-table switches): -3.5 / -1.8 /
    -4.2 %; kept as impl "nki2_vs", plan 5's form as "nki2_as".
  - "bd" (`_tkg2`'s bd_inv): the Schur rounds of each head pair (2p, 2p + 1) on ONE block-diagonal [128, 128] operand,
    BD[(h, r), (h', n)] = [h == h'] B_(2p+h)[r, n]: per pair and round one transpose, one L^T B and one B Y matmul
    (K = M = N = 128) instead of two of each at 64. NTFF (tkg2_vs, T 2048): TensorE active 87 %, the rounds ~78 % of
    it; an fp32 instruction issues every ~85-95 ns at N = 64 and every ~140 ns at N = 128, so the pair's rounds cost
    ~0.75x. The pair blocks are written in place (head 1's L and B_1 into partitions 64-127 of buffers whose
    off-diagonal blocks were zeroed once, rotated as kqr; the L copies on GpSimd) and B per head is read in place (head
    1's from partitions 64-127): engines read / write across the partition halves, no selector matmuls. The off-diagonal
    blocks stay exact +0 (0 - 0), every element sums the per-head round's products in the same partition order plus
    exact zeros: bitwise. Steps (T 2048): pair blocks by [I | I] selector matmuls + masks and B unstacked by an [I ; I]
    matmul 1362.3 (the 3 extra 128-wide instructions per pair cost more than the rounds save); B read in place 1267.8;
    the pair blocks written in place too 1219.5 (L copies on VectorE) / 1220.1 (ScalarE) / 1213.1 (GpSimd, kept).
    PIPE_DEPTH 1 / 2 / 3: 1257.1 / 1213.1 / 1660.0. GpSimd cannot take the rounds' B - B Y (it does not read PSUM).
  - Measured losses: the stacked within-16-block Schur rounds (`kda_prefill_tkg2_s16`, impl "nki2_s16": bs 2 / 4 / 8
    on [64, 16] operands) are bitwise tkg2 but slower (T 2048 1398.5 vs 1384.0, T 4096 2762.6 vs 2683.0): fewer columns
    do not make fp32 instructions cheaper (N 64 -> 16: 318 -> 267 ns latency), while VectorE gains the rebuild of the
    full B. tkg2's PIPE_DEPTH 1 / 2 / 3 at T 2048: 1420.6 / 1384 / 1529.0 us (2 stays). Cross-chunk pipelining itself is
    plan 5's (tkg2).
  - Next on TensorE (not attempted): the anchored L | QK matmul (one M = 128 stationary per head and 16-column block,
    ~145 ns each, ~25 % of TensorE issue time after bd) with the roles swapped (M = 16 stationary) would produce LQ^T
    blocks directly.
- Still to run with the full stack (torch_xla / the engine; not possible on this host): the startup self-test
  (`kda_decode_vs_torch` at B 8 / 16, now ip_n at 8; `kda_prefill` with tkg2_bd) on real shards, and step times: plain
  B 8 decode (expected about -0.25 ms: 34 x (2.6 kernel + 4.7 clamp) us), the solo uc-c1 verify (clamp + the B 4
  quad: about 34 x (4.7 + 12) us = -0.57 ms) and the 8k1k prefill step (the KDA kernel ~12 % faster than tkg2: 34 x
  (5479 - 4786) us = -23.6 ms per 8192-row step, if the step runs the kernel at T 8192 per layer).

## Latency layout (l64): the fused decode kernels at Hl 2 (`kda_hl2.py`) and stage A's chain mode

The KDA decode of the 64-rank latency layout (`decode_layout="l64"`, TP32: 2 heads per rank, one per LNC2 program;
profile C1, wired in a later PR):
- `kda_hl2.ip_kernel()`: stage A in place, every KDA layer;
- `kda_hl2.chain_kernel()` + `chain_args`: the C1 MTP verify, the k + 1 rows of one request.

Ported from glm5-trn2 00974375 (`ops/kda_hl2.py` c5cd3cdf; the chain mode afef5453). Stage B and its pair / quad
chains do not run at Hp 1: their selector matmuls contract over 128 partitions against 32 Hp.

**Hl-2 arm of the production kernel.** At Hp 1 a program has NT = 5 in-projection tiles, fewer than RING = 6.
`_fused_decode` then runs its Hl-2 arm, chosen by the shapes alone (no separate kernel, no flag):
- `NR = min(RING, NT)` ring slots: one per tile, x staged in the last, which its tile refills after the transposes;
- the o_proj^T heads load right behind the last tile (`NT == NR`: no ring refill follows);
- x^T's PSUM columns are padded to even at odd B. neuronx-cc rejects the B 1 transposes otherwise (NCC_INLA001
  "PSUM access must be 4 byte aligned", glm-8k1k-c1 j3 / j4).

Every compute instruction is the one the Hl-8 calls run. For the "dp" layout (Hl 8: NT 14 > RING; even B) none of the
three applies: `NR == RING`, the o_proj^T load stays behind the last ring refill, and the padded PSUM tile has the
same B columns, so its calls are unchanged. The campaign (and the first version of this port) built the Hl-2 variant
by patching the module's source text into a temp-file module; the arm replaces that.

**Chain mode** (`kda_decode_fused_tkg_ip_a_chain`, in `kda_decode_fused_nki.py`). Merlin's pair / quad chain
machinery (stage B) is extended to stage A with one chain of all B rows (2 <= B <= NSB_ALL):
- one SBUF state tile, updated row after row;
- row b > 0's conv old taps are row b - 1's taps 1..3;
- the recurrences run in row order;
- row b's post-row state and taps go to slots_out[b], distinct from the input slot (read once, unchanged).

It makes the campaign chain kernel's calls except the state tile, [128, 1, Hp, 128] instead of B rows of which the
campaign used one. Outputs and pools are bitwise equal at B 2 / 4 / 6. Every existing entry of the module (all 18 at
B 8 / 16, the 14 that build at B 1) makes the same calls as before with bitwise outputs and pools. The NEFFs of the
served ip_n / ip_q / ip_q_quad (B 8) differ only in debug info and their output path.

**Measured (campaign, Trn2, 64 ranks).**
- glm-8k1k-c1 j53: the 4-row verify with the chain kernel takes 19.69 ms, against C4's non-chain 4-row step at
  19.51 ms.
- glm-8k1k-c1-mtp j3 / j4 (service): the device self-test `mtp_kda` (chain vs sequential one-row calls) passes
  bitwise.
- glm-8k1k-c1-mtp j18 NTFF: KDA goes from 1.25 ms in the R1 step to 1.69 ms in the 4-row verify.
- glm-8k1k-c1-mtp j16: R5 costs most of R6 (the chain runs 5 sequential rows).
- Not built: double-buffered chain state tiles (perf-sim 46.8 -> 45.3 us: the state store's WAR is not the chain's
  cost).

**CPU checks (`tests/test_kda_hl2.py`).** Simulator, on synthetic Hl-2 shards and the checkpoint's layer-4 TP32 shards
(ranks 0 / 21):
- `ip_kernel()` at B 1 / 2 / 4 / 8 against the compiled-torch stand-in from its own yin: state <= 1e-5, partial
  <= 5e-4, conv bitwise.
- The chain is bitwise B sequential `ip_kernel()` steps at the same moving width, at B 2 / 4 / 5 / 6. The campaign
  compared it against one-row calls within 1e-6, with an xfail, because the simulator's matmuls depend on B.
- BIRSim: the ip kernel at B 1 and the chain at B 4 against the simulator.

**Dropped.** The Hl-2 copy form (`kernels()`, the stage-1 bench's) and the source-patched variant module.
