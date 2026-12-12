# GDN (Gated DeltaNet) op family

`flashnext/neuron/ops/gdn.py` mirrors `flashnext/reference/ops/gdn.py`. Tests: `flashnext/neuron/tests/test_gdn.py`.
Benchmarks: `flashnext/neuron/bench/bench_gdn.py` -> `logs/bench/gdn.jsonl`. Measured 2026-10-24/25 on trn2,
LNC=2, Neuron SDK 2.33 image (neuronx-cc 2.28.7631, nki 0.7.0, nkilib in the image).

## Geometry, TP, state layout

- Per layer: hidden 2560; 16 K heads and 48 V heads, all of dim 128; conv kernel 4; conv channels
  `C = 2*16*128 + 48*128 = 10240`; scale `128^-0.5`.
- GQA ratio 3: V head `h` reads K head `h // 3`.
- TP (`shard_gdn_weights`) splits heads. Rank r owns K heads `[r*16/tp, (r+1)*16/tp)` and V heads
  `[r*48/tp, (r+1)*48/tp)`.
  - Valid tp: 1, 2, 4, 8, 16. Every one keeps the 3:1 grouping inside the rank (tp=16 gives 1 K head and 3 V
    heads per rank). Verified on device for every tp.
  - Column-parallel weights: `in_proj_qkv`, which is split per q | k | v segment by head
    (`shard_conv_channels`). `conv1d` is split the same way, and so are `z`, `b`, `a`, `A_log` and `dt_bias`.
  - Row-parallel: `out_proj`, whose input columns are split by V head. The op output is therefore a partial
    sum, and the caller must all-reduce (sum) it over the TP group.
  - `norm` (128) is replicated.
- State pools, an engine choice kept in the reference layout:
  - `conv_pool [num_slots, C, 3]` bf16: the last 3 raw (pre-conv) inputs, oldest first.
  - `ssm_pool [num_slots, HV, 128(k), 128(v)]` fp32. This is the reference and nkilib layout; the vLLM fork
    stores `[HV, v, k]`. No transposes are needed for the nkilib kernels.
  - A slot must be zeroed (`gdn_reset_slots`) before a request's first prefill chunk.
- Per-request state at tp=1: 3.15 MB ssm + 61 KB conv per layer. Over 36 GDN layers that is about 115 MB per
  request.

## Ops and implementations (`IMPLS`)

| op | impls | notes |
|---|---|---|
| `gdn_in_proj` | torch, torch_fused | torch_fused does one GEMM over `[qkv; z; b; a]` (weights `qkvzba`); the mixers use it |
| `gdn_causal_conv1d` (prefill) | torch, nki | `n_valid` picks the conv state at the last real token. nki = `gdn_conv1d_prefill` on `[1, C, 3+T]`, with the state prepended because the kernel has no state input |
| `gdn_conv1d_decode` | torch, nki | `[B, L, C]`; optionally returns per-position states for MTP. nki = `gdn_conv1d_decode`, called once per token, with the state padded to its `[B, C, 4]` window |
| `gdn_split_qkv`, `gdn_gating` | torch | `gdn_gating(valid=)` sets g = 0 and beta = 0 for padded tokens |
| `gdn_chunked` (prefill core) | torch, nki | torch: static WY form, chunk 64. Intra-chunk work is batched over all chunks; `(I+L)^-1` comes from a 6-level Schur block-doubling (no powers of L); the inter-chunk loop is unrolled to T/64 steps; fp32 throughout. nki: `gdn_cte` (schur, CHUNK 128) with native GQA, T padded to a multiple of 128 with g = beta = 0, and `recurrent_state` in/out |
| `gdn_recurrent` (decode core) | torch | `[B, L]` tokens; one batched `[k; q] @ S` matmul per step, so S is read once and written once |
| `gdn_decode_core` | torch, nki | split + l2norm + gating + recurrence + gated RMSNorm. nki = `gdn_tkg` |
| `gdn_output` | torch | sigmoid-gated RMSNorm + out_proj |
| `gdn_state_gather` / `gdn_state_scatter` | torch (`pool[slots]` / index_put_), plus the NKI indirect-DMA gather `pool_gather_nki` | see the compiler findings below |
| `gdn_prefill` (whole mixer, one request chunk) | torch, nki | in_proj .. out_proj, with pool gather and scatter, in ONE region |
| `gdn_decode` (whole mixer, B requests x L tokens) | torch, nki, nki_fused, nki_fused2 | pool gather and scatter in the region. L = 1 + k is MTP verify; state j goes to `out_slots[:, j]`. The gather and fusion-barrier choice comes from `decode_region_policy`. nki_fused = `gdn_block_tkg`, which needs LNC=1 (see below) |

**Padding semantics (prefill).** T is padded to a bucket; tokens at index `n_valid` and above are padding.
- They get g = 0 and beta = 0, so `S*exp(0) = S` and the update is `beta*(...) = 0`: the recurrence is an exact
  identity on those tokens.
- They do not enter the conv state, which is gathered at `n_valid-1-2 .. n_valid-1`.
- Their output rows are finite junk that the caller drops.
- `test_prefill_padding_invariance` fills the padding with random non-zero tokens. For (100 in 128), (1 in 128)
  and (1900 in 2048), the padded and exact-length runs agree: rel 0 to 3e-5 (torch) and up to 2e-3 (nki, whose
  bf16 GEMMs at a different M round differently). Both match the reference.

**Output gate.** Flash-Next gates with sigmoid. The nkilib kernels hard-code `silu(z)`:
- `gdn_tkg`: it is fed a constant `z0 = bf16(1.2785)`, the norm weight is divided by `silu(z0)`, and
  `sigmoid(z)` is applied in torch.
- `gdn_block_tkg`: computes z internally. The hidden state gets an extra 128-wide block that is one in its
  first column, so `W_in_z` reduces to the single row z0. The real z is a torch GEMM.

## Correctness (device vs CPU fp32 reference, real layer-0 weights; `logs/gdn/test_results.jsonl`)

All values are rel L2 error. The tolerance is 2e-2 for outputs and SSM state, and 1e-2 for conv state.

| test | torch | nki |
|---|---|---|
| in_proj T=1/127/2048 | 1.8e-3 / 1.7e-3 / 1.7e-3 | (n/a) |
| causal_conv1d T=1..8192 (state exact) | 1.6e-3, state 0 | 1.6e-3, state 0 |
| conv1d_decode B=1/64, B=8 L=3 | pass (state exact) | pass |
| split+gating | 1e-6 | (n/a) |
| chunked core T=1/127/128/512/2048/8192 (o, S) | 1.5e-3 / xfail* / 2.5e-3 / 2.8e-3 / 2.6e-3 / 2.3e-3 (S <= 2.5e-3) | 3.2e-3 / 3.7e-3 / 3.7e-3 / 4.5e-3 / 4.3e-3 / 3.8e-3 (S <= 4.5e-3) |
| decode core B=1..256, L=1/2/4 (y, S) | 1.7e-3, S 1e-7 | 5.0e-3, S 2.3e-3 (S matmuls bf16 in-kernel) |
| output | 2.4e-3 | (n/a) |
| prefill mixer T=1/127/128/512/2048/8192 | y 3.0e-3..4.6e-3, ssm <= 3.5e-3, conv 1.7e-3 | y 4.1e-3..6.4e-3, ssm <= 5.5e-3 |
| padding invariance | pass | pass |
| chunked continuation (700 = 256 + 300/512 + 144/256) | y 4.6e-3, ssm 3.6e-3 | y 6.4e-3, ssm 5.4e-3 |
| decode mixer B=1/3/8/64/256 (pool slots permuted, sources untouched) | y 3.1e-3..3.3e-3, ssm <= 8.7e-4 | y 4.0e-3..4.3e-3, ssm <= 1.2e-3 |
| MTP verify L=2/3/4 (all per-position states) | y 3.5e-3, ssm <= 1.2e-3 | y 4.7e-3, ssm <= 1.5e-3 |
| TP prefill T=512, tp=2/4/8/16 (sum of rank outputs) | y 4.6e-3, ssm <= 3.8e-3 | y 6.2e-3, ssm <= 6.0e-3 |
| TP decode B=8, tp=2/4/8/16 | y 3.3e-3, ssm <= 2.6e-3 | y 4.3e-3, ssm <= 3.3e-3 |

\* The standalone torch chunked-core region with bf16 q/k `[127, 16, 128]` inputs hits a neuronx-cc failure
(below). The same T=127 inside `gdn_prefill`, where q/k are fp32, compiles and passes.

## Kernel limitations and compiler findings (exact errors)

- **`gdn_block_tkg` (nki_fused) cannot run in an LNC=2 process.**
  - With a grid of 2 (or no bracket, which takes the grid from `NEURON_LOGICAL_NC_CONFIG`): `[NCC_INKI016]
    Kernel validation exception: gdn_block_tkg does not support LNC sharding; launch on a single core (grid
    size 1), got program_ndim=1`.
  - With a grid of 1 under LNC=2: `[NCC_EVRF066] NKI kernel '...' is configured with LNC=1, but neuronx-cc is
    using LNC=2`.
  - It compiles and runs at `NEURON_LOGICAL_NC_CONFIG=1` (B=1, 12 s compile). The Flash-Next correctness of the
    constant-z wrapper at LNC=1 was not tested: that needs a physical-core id outside the logical cores 0-7 I
    was allocated. `DECODE_IMPLS` enables it only when LNC=1.
- **The grid must equal the LNC (2) for every nkilib GDN kernel**, including the conv kernels that do not shard.
  Calling them with grid 1 fails with the `NCC_EVRF066` error above. At grid 2, both programs of the conv
  kernels compute everything, which is redundant but correct.
- **`gdn_tkg`** keeps all of a core's head states in SBUF. At LNC2, B*HV per call must be at most 384:
  - B*HV = 768 fails with `[NCC_IBIR229] State buffer allocation failed: total size of tensors that need to be
    allocated in state buffer to execute I-46 exceeds state buffer capacity` (gdn_tkg.py:280).
  - B*HV = 3072 fails with `Matmul moving free dimension 1536 exceeds max 512 for nc_version=nc_version.gen3`.
  - The wrapper splits the batch into calls of at most 384 // HV requests (8 at tp=1, 64 at tp=8).
  - It is slower than the torch decode core. Its matmuls take S in bf16, which gives the 2.3e-3 state error.
  - The gate is SiLU, worked around as described above.
- **`gdn_conv1d_prefill`** has no incoming-state input: it zero-pads on the left, so the wrapper prepends the
  state. Its returned state is the last 4 tokens of the input, which is wrong under padding, so the wrapper
  gathers the state itself.
- **`gdn_conv1d_decode`** uses a `[B, C, 4]` window whose first column is ignored, and it processes one token
  per call. It is slow: one DMA pair per (b, 128-channel tile).
- **`gdn_cte`**:
  - S must be a multiple of 128; the wrapper pads with g = beta = 0.
  - `recurrent_state` is aliased in/out and handled by functionalization.
  - GQA 3:1 works natively at every tp.
  - **The mask pack must be a region input.** Baked in as a constant, neuronx-cc spent more than 15 minutes in
    `Tensorizer/MaskPropagation` on the T=128 region, against about 4 s as an input.
- **neuronx-cc `[NCC_IBIR243] Access pattern out of bounds. Pattern: [[2048,128],[2048,1],[1,2048]]`.** This
  hits the torch `gdn_chunked` run as a standalone region with bf16 q/k of T=127, with either F.pad or a
  zero-cat pad. The test is xfail; the mixer path is unaffected.
- **neuronx-cc `[NCC_ITRF901] TritiumFusion assertion error: Unexpected remat axes`.** This hit the first torch
  decode recurrence (elementwise `(k*S).sum`) at B=64. The `[k; q] @ S` formulation compiles and is faster.
- **State-pool read+write in one region, and cross-op fusion: the major performance finding.** neuronx-cc
  2.28 chooses very different schedules for the whole-mixer regions. All numbers below are device ms; the
  mitigations live in `gdn.py`.
  - **Pool indexing.** `index_select` + `index_copy_` on pools that the region both reads and writes made the
    B=8 tp=1 decode mixer 9.4 ms, against 1.1 ms with `pool[slots]` + `pool[slots] = x` (index_put_). The
    no-pool region is 0.91 ms. The ops always use index / index_put_.
  - **Prefill, one slot.** The gathered state is re-read inside the compute as per-element DMA: T=16 took
    49 ms at tp=1 and 6.3 ms at tp=8, against 0.25 ms without the pool. Routing the new state through an NKI
    HBM->HBM copy (`fusion_barrier`) before the scatter brings it to 1.5 ms and 0.32 ms.
  - **Prefill, torch: the front end is fused into the unrolled chunk loop.** tp=8 T=4096 took 44.6 ms even
    without the pool. With `fusion_barrier` on the core's q/k/v/g/beta inputs and on its output it takes
    3.3 ms (the core alone is 2.4 ms); `gdn_prefill(core_barrier=True)`. torch at T=8192 and tp <= 4 still
    hits a cliff (tp=1 292 ms), while nki does not.
  - **Decode.** The gathered ssm state is fused into its consumers. `decode_region_policy(B*HV)` picks the
    gather (`pool[slots]` or `pool_gather_nki`, an NKI indirect-DMA gather that is bit-exact and moves 200 MB
    in 0.96 ms) and whether to put barriers around the torch core:

    | case | bh | index | NKI | NKI + core barriers |
    |---|---|---|---|---|
    | tp=1 B=8 | 384 | 1.76 | 1.74 | 1.23 |
    | tp=8 B=32 | 192 | 0.51 | 0.52 | 0.34 |
    | tp=1 B=64 | 3072 | 18.2 | 6.46 | 3.78 |
    | tp=8 B=256 | 1536 | 2.26 | 7.54 | 1.84 |
    | tp=1 B=128 | 6144 | 11.8 | 10.9 | 52.3 |
    | tp=1 B=256 | 12288 | 19.2 | 60.0 | 106 |

    The no-pool region is 0.91 / 4.31 / 8.63 ms at tp=1 B=8 / 64 / 256. A barrier before the decode SCATTER
    hurts (B=8 1.74 -> 5.45 ms), so it is off for decode.
  - **MTP verify (L > 1)** uses the plain path. Barriers hit cliffs there (tp=1 L=4 B=5: 46 ms with them,
    4.2 ms without). It still cliffs at B >= 32 (see the timing tables).
  - The robust fix is an NKI decode kernel that reads and writes pool slots directly.
- **Region outputs that are views** (e.g. `x.t()`) fail `.cpu()` with `Expected self.is_contiguous()`. The
  tests make outputs contiguous inside the region.
- **`runtime.rel_err` bug (not fixed; runtime.py is not mine):** `a.detach().float().cpu()` fails for neuron
  bf16 tensors with `Expected self.dtype() == dst.dtype()`. It should be `.cpu().float()`.

## Timing

Device time from `runtime.device_bench`: the NRT system trace, median of 30 calls, one LNC2 logical core,
taken while other agents were compiling. Wall-clock fields are in the JSONL too. The full tables (all kinds,
impls, tp, T and B) are in `logs/gdn/bench_tables.md` (from `python scripts/gdn_bench_summary.py --merge`),
and the rows are in `logs/bench/gdn.jsonl`.

### Prefill: one request chunk of T tokens with the incoming state from the pool (device ms)

The per-op sum is in_proj + conv (torch) + split/gating + core (nki) + output, each its own region. The
whole-mixer region includes the pool gather and scatter.

| tp | T | in_proj | conv torch / nki | split+gating | core torch / nki | output | per-op sum (nki core) | mixer torch | mixer nki |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2048 | 1.38 | 1.01 / 1.66 | 0.21 | 6.59 / 3.37 | 0.81 | 6.78 | 11.5 | **8.06** |
| 1 | 8192 | 5.76 | 5.23 / 6.68 | 0.80 | 34.4 / 14.0 | 3.01 | 28.8 | 292 | **30.7** |
| 8 | 2048 | 0.20 | 0.15 / 0.25 | 0.06 | 1.01 / 0.50 | 0.24 | 1.15 | 1.56 | **0.95** |
| 8 | 8192 | 0.92 | 0.57 / 0.93 | 0.16 | 3.98 / 2.01 | 0.87 | 4.54 | 7.14 | **4.10** |

Whole mixer, nki, over the T grid (device ms):

| tp | 16 | 128 | 512 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|
| 1 | 1.62 | 1.71 | 2.69 | 8.06 | 15.3 | 30.7 |
| 8 | 0.24 | 0.26 | 0.38 | 0.95 | 1.98 | 4.10 |
| 16 | 0.18 | 0.20 | 0.27 | 0.67 | 1.20 | 2.39 |

### Decode: B requests x 1 token, states gathered from and scattered to the pool (device ms)

The per-op sum is in_proj + conv + decode core + output + state I/O (torch), each its own region.

| tp | B | in_proj | conv torch / nki | core torch / nki | output | state I/O | per-op sum | mixer torch | mixer nki |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.19 | 0.03 / 0.43 | 0.08 / 0.15 | 0.08 | 0.28 | 0.66 | **0.36** | 1.24 |
| 1 | 64 | 0.24 | 0.15 / 25.9 | 1.78 / 11.8 | 0.10 | 1.83 | 4.08 | **3.78** | 66.9 |
| 1 | 256 | 0.42 | 0.29 / 266 | 6.84 / 47.4 | 0.15 | 5.85 | 13.6 | 17.6 | 546 |
| 8 | 1 | 0.04 | 0.03 / 0.08 | 0.03 / 0.05 | 0.03 | 0.02 | 0.16 | **0.094** | 0.18 |
| 8 | 64 | 0.05 | 0.07 / 2.89 | 0.29 / 1.46 | 0.05 | 0.16 | 0.61 | **0.57** | 6.92 |
| 8 | 256 | 0.07 | 0.07 / 11.3 | 1.04 / 6.00 | 0.04 | 0.62 | 1.84 | **1.84** | 29.8 |

For MTP verify (torch, L = 1+k tokens per request), tp=8: L=2 takes 0.15 / 0.31 / 0.48 ms at B=1 / 8 / 16,
and L=4 takes 0.15 / 0.49 / 0.83 ms. At tp=1, L=4 takes 1.09 / 7.2 / 13.0 ms at B=1 / 8 / 16. Both cliff at
B >= 32 (tp=8 L=2 B=64: 8.8 ms).

`nki_fused` (`gdn_block_tkg`) has no rows, because it cannot run at LNC=2.

## Fused NKI decode kernel (`gdn_decode` impl `nki_fused2`, opt-in)

`gdn_decode_nki.gdn_decode_fused_tkg` is one LNC2 kernel that covers everything from the in_proj output to the
out_proj input:
- the conv window gathered by slot (one scalar-offset DMA of each request's whole conv-pool row), the causal conv
  in torch's tap order, and SiLU;
- the l2norm of q and k, the gates, and the L-token gated delta recurrence. It reads S0 once: one fp32 matmul per
  (request, head) gives every S0^T k_t and S0^T q_t, and the rest is [v, head, request] vector algebra;
- every per-position state S_t = a_t S_{t-1} + k_t u_t^T;
- the sigmoid-gated RMSNorm.

The in_proj and out_proj GEMMs stay in torch (they are weight-read bound). The kernel stores the B L new ssm states
straight into the pool at `out_slots` (see "In-place state writes" below) and returns the new conv states, which
`_decode_fused2` writes with index_put. Program p owns V heads [p Hp, (p+1) Hp) and their K heads. Select it with
`EngineConfig.impls["gdn_decode"] = "nki_fused2"`; the default stays `torch`, and the 2-chip AgentX replica selects it
(`config.AGENTX_2CHIP_IMPLS`, "2-chip TP8" below). `engine/weights.py` then also builds `conv_cm` / `gdn_aux`, and
`Engine.__init__` runs `gdn.fused2_self_test` on the first GDN layer, after the state pools exist. That test compares
against torch on device at the engine's largest step (B = the largest decode bucket, L = mtp_k + 1) with the conv pool's
dtype, a padded row on scratch slot 0 and one position written over its own read slot, and raises on a mismatch. The
conv pool may be bf16 or fp32 (the kernel reads, convolves and writes back in the pool's dtype).

Numerics match the torch decode path step for step:
- the fp32 conv is rounded to bf16 once, then the fp32 l2norm with eps 1e-6 and the q scale folded in;
- o is rounded to bf16 before the fp32 RMSNorm.

The one deviation is in the outer products k_t u_t^T. Each is one bf16 matmul with K=4 contraction rows: k and u are
each split into bf16 hi + lo, and the four rows are [kh kh kl kl] x [uh ul uh ul]. A K=1 fp32 matmul with 384 moving
columns took about 1 us on PE (fp32 is four passes), and the 24 of them gated the state phase. With the split
(about 17 mantissa bits) the written states differ from torch's by 2.8e-6 rel. That is about 1000x below torch's
own error against the fp32 reference (2.9e-3).

### Device numbers (profile-A rank: TP4, B 4 x L 2, random weights, one LNC2 core)

Measured with the kernel's first form, which returned the new ssm states for an index_put copy ("copy form"). That
form was removed: the in-place form below is bitwise equal to it and faster.

| what | torch | copy form | delta |
|---|---|---|---|
| kernel alone (neuron-bench, real slot ids) | - | 70 us | (v1: 100 us) |
| standalone mixer region, 4 interleaved rounds (median ms) | 0.3260 | 0.1838 | -0.142 |
| layer region L0 / L1 / L2 (GDN layers; ms, 2 interleaved runs) | 0.819 / 2.009 / 0.873 | 0.667 / 1.797 / 0.716 | -0.152 / -0.212 / -0.157 |
| block region `s.embed..L3.qsa_front` (3 GDN layers; ms, 2 runs) | 3.634 | 3.119 | -0.515 (-0.172 / layer) |
| decode step, layers 0-3, gran block (ms) | 5.08 | 4.57 | -0.51 |

Parity on device:
- vs torch: y rel 3.6e-3, written conv states bitwise equal, ssm rel 2.8e-6, slots not written unchanged (also
  with the padded row).
- vs the CPU fp32 reference (`test_decode_fused2_tp4` on device, copy form, all 4 rank shards summed): y rel 4.25e-3 vs
  torch's 3.86e-3, written ssm 2.869e-3 (= torch), conv 1.18e-3 (= torch). With the padded row: 4.16e-3 vs 3.76e-3.

Projection: decode saving 0.172 ms x 36 GDN layers = 6.2 ms per step. With prefill unchanged,
gain = 1/(1 - 0.75 x 6.2/73) - 1 = **+6.8%**. From the standalone-mixer delta (0.142 ms) it is 5.1 ms, +5.5%.

### What the time went to (profiles of the 100 -> 70 us steps), and what did not work

- **SWDGE stores (v1).** Default-mode stores ran as GpSimd DMA_DIRECT2D, about 40 us per core of serial issue at
  the tail. Static transfers now use `dge_mode.none` (descriptors prebuilt, no engine issue cost). Only the
  slot-offset reads use HWDGE.
- **HWDGE issue from ACT.** Each HWDGE DMA costs its queue engine about 0.6-1 us of issue time, and on ACT that
  blocks the activations. The static loads moved to `dge_mode.none` (85 -> 77 us).
- **Conv window gather.** 6-byte chunk DMAs (v1) took 12-34 us. Contiguous token-major row loads plus stride-3
  bf16 TensorE transposes (bit-exact) replace them. One DMA per request for the whole row, rather than three per
  program range, saves the per-DMA register setup.
- **Dead end: `vector_offset` gather of the conv rows** (one DMA per range for all requests). NKI rejects it on
  HWDGE (`dma_copy_indirect only supports SWDGE`), and SWDGE is the slow path above.
- **The b/a gate rows** first went out as 12 DMAs of 2-byte elements. Putting the Hp-element runs innermost made
  that one DMA.
- **Remaining time:**
  - about 11 us of fixed kernel preamble;
  - the state phase is VectorE-bound: one scalar_tensor_tensor (a S + k u^T) of [128, 128] fp32 per (request,
    token, head) at about 0.26 us each;
  - outside the kernel, the index_put pool writes (the kernel's 6.3 MB of new ssm rows copied again; removed by
    the in-place writes below).
- **Not done:** fusing in_proj / out_proj (weight-read bound:
  about 21 MB and 8 MB per rank per call).

### In-place state writes (what `nki_fused2` runs)

`gdn_decode_fused_tkg(..., out_slots)` takes an `out_slots` [1, B L] int32 input. It stores each row's new ssm state
straight into `ssm_pool` at its out slot (one scalar-offset HWDGE write per (row, program) on SP) and returns
(yh, new_conv). `_decode_fused2` still writes the 120 KB of conv rows with index_put, and the copy form's 6.3 MB ssm
copy is gone. The copy form and the in-place form were at first two separate values (`nki_fused2` and
`nki_fused2_ip`). After review the copy form was removed, because the in-place form is bitwise equal to it and faster.
`nki_fused2` now names the in-place form.

**Consumed-pools contract** (as glm5_flash's `kda_decode_in_place`): the kernel writes `ssm_pool` behind torch's back,
so the compiled region does not see the mutation. A region calling it must not read or pass on the pool after the
call (it could see the old values); the next region (next layer or step) sees the new states. In the engine only the
GDN stage of a layer names `gdn_conv.L*` / `gdn_ssm.L*`, and nothing follows the `gdn_decode` call in it;
`test_fused2_region_contract` checks this from the source. Rows write distinct out slots, except padded rows,
which share scratch slot 0 (undefined afterwards, as with index_put). A row may write its own read slot (the engine's
MTP candidate slots include it): every state write depends on all of the kernel's state reads through the batched
recurrence, so the reads come first.

**The NKI trace cache keys on the jitted function's source only** (libtorch_neuronx_lite `nki_cache._hash_kernel_source`).
A first version put the body in a helper called by two thin entry points; after an edit of the helper the device kept
running the old trace (the same failing compile came back from the cache). The kernel is therefore one function.
Module-level switches would not be in the key either, so the measured write choices below (ssm rows only, SP HWDGE)
are hardcoded in it; the experimental switches (`IP_CONV`, `IP_QUEUE`) were removed.

Parity on device, measured before the copy form was removed:
- y and both pools (every slot but scratch slot 0) bitwise equal to the copy form's, with and without the padded row
  and a row writing its read slot (all 4 rank shards);
- 3 chained steps with the engine's MTP slot layout and a different accepted position per step: bitwise, and the
  slot outside the batch unchanged;
- the self-test passes.

The tests now compare against torch instead (`test_decode_fused2_tp4`, `test_fused2_chained_steps`): written conv
states bitwise equal, ssm within 1e-4 rel, slots not written unchanged. On CPU they run through the NKI simulator.

Device ms (profile-A rank, one LNC2 core, interleaved):

| what | copy form | in place (`nki_fused2`) | delta |
|---|---|---|---|
| standalone mixer region (6 rounds, median) | 0.1840 | 0.1745 (conv in place too) | -0.0095 |
| standalone mixer region (4 rounds), conv by index_put (shipped) | 0.1842 | 0.1639 | -0.0203 |
| layer region L0 / L1 / L2 (2 runs each) | 0.667 / 1.793 / 0.717 | 0.651 / 1.786 / 0.701 | -0.016 / -0.007 / -0.016 |
| block region `s.embed..L3.qsa_front` (3 GDN layers, 2 runs) | 3.118 | 3.056 | -0.062 (-0.021 / layer) |
| decode step layers 0-3, gran block | 4.568 | 4.506 | -0.062 |

Projection: 0.021 ms x 36 GDN layers = 0.74 ms per decode step, gain = 1/(1 - 0.75 x 0.74/73) - 1 = **+0.77%** on top of
the copy form. Below the ~3% bar on its own.

What did not help (device, standalone mixer region; the removed `IP_CONV` / `IP_QUEUE` switches): the conv rows
written in place too (3 B L scalar-offset writes per program, one per (row, q | k | v range): 0.1745 vs 0.1639 ms with
index_put); the writes alternating SP / ACT (0.1802) or on GpSimd's SWDGE (0.1867). One q | k write per row (two runs, HK tiles apart) fails neuronx-cc: the
single-partition SBUF source reshaped to [1, 2, n] gets a partition step of 0 (`BIR verification failed: Argument
access pattern illegal partition step`).

### 2-chip TP8 (the AgentX replica: 2 K / 6 V heads per rank, B 16, fp32 conv pool)

`bench/bench_gdn_hc_2chip.py` times one `gdn_decode` region (in_proj GEMM .. out_proj GEMM, both pools read and
written by slot) at the TP8 rank-0 shard, synthetic weights of the real shapes, B = 16 requests x L tokens. Device
microseconds (median of 30 calls, NRT system trace); in parentheses the pipelined wall time. Job j22 (commit de42fb2),
`gdn_hc_2chip_gdn.jsonl` sha256 ac38f352...c797e.

| L | torch, bf16 conv | torch, fp32 conv | nki_fused2, bf16 conv | nki_fused2, fp32 conv | fp32: torch / fused |
|---|---|---|---|---|---|
| 1 | 273.5 (386) | 251.3 (353) | 172.2 (225) | 172.7 (275) | 1.46x |
| 2 | 477.2 (563) | 494.8 (609) | 233.2 (320) | 229.8 (320) | 2.15x |
| 4 | 828.4 (950) | 837.5 (991) | 346.7 (465) | 350.6 (450) | 2.39x |

The AgentX FP8 profile serves without MTP (L = 1): 36 GDN layers take 9.05 -> 6.22 ms per decode step (-2.8 ms).
The engine probe's torch GDN region at TP8 B 16 (j2, op granularity) is 272 us, the same as the bench's.

Device self-test at the largest step this replica could run (B 16 x L 4), both conv dtypes: y rel 3.6e-3 vs torch,
written conv states bitwise equal, ssm rel 3.5e-6, slots not written unchanged, finite.

The fp32 conv pool (the AgentX contract) used to be rejected at engine config ("nki_fused2 reads BF16 conv state
pools"): the kernel now takes the pool's dtype for the gathered window, the conv sums and the written-back state.

## Open issues

- **Large-batch decode cliffs.** At tp=1 B=256 the decode mixer takes 17.6 ms against 13.6 ms per-op. At
  bh = B*HV = 3072..6144 the tp=2/4 B=256 regions take 26-29 ms, and the policy did not find a good schedule
  there. An NKI decode kernel that reads and writes states by slot id (`gdn_tkg` plus an indirect state DMA,
  with the B*HV <= 384 SBUF limit lifted) is the robust fix.
- **MTP verify cliffs** at B >= 32 (L = 2 or 4).
- **The torch prefill mixer cliffs at T=8192 for tp <= 4.** Use nki for prefill: it is faster at every
  measured shape except tiny tp=16 T.
- nki decode (`gdn_tkg`, `gdn_conv1d_decode`) is slower than torch at every measured shape. Use torch for
  decode.
  The fused `nki_fused2` kernel (above) is faster than torch at the profile-A shape (opt-in) and at the 2-chip TP8
  shape (1.46x at L = 1, the AgentX 2-chip default).
- `nki_fused` (`gdn_block_tkg`) is only usable at LNC=1.
- The bench grid is a subset: prefill T in {16, 128, 256, 512, 1024, 2048, 4096, 8192}; decode B 1..8, 16, 32,
  64, 128, 256. tp=2/4/16 only time the mixer and the core kinds.
