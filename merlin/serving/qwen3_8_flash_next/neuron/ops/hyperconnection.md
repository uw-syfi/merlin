# Hyper-connections (HC mix / HC combine)

`hyperconnection.py` holds the torch ops (grouped Gemma RMSNorm, HC mix, HC combine). `hc_nki.py` holds the fused NKI
kernels, which are opt-in (the 2-chip AgentX replica runs them: `config.AGENTX_2CHIP_IMPLS`).

## hc_nki: fused HC mix and HC combine + mix (impl `nki_fused`)

Flags (`EngineConfig.impls["hc_mix"]`; the default stays `torch`):

| Value | What it does |
|---|---|
| `nki_fused` | Fuses every HC combine into the mix that consumes its streams (`hc_combine_mix_kernel`). Within a layer, the attention combine is fused with the MLP mix. Across layers, a layer's MLP combine is fused with the next layer's attention mix. The cross-layer fusion is skipped when a PLE block sits in between: `program._Builder.pending` / `flush`. For 48 layers this is 48 + (47 - PLE) fused stages. Every other HC mix (the first attention mix, the mix after a PLE block, the final mixers) runs the `hc_mix_kernel`. |

A mix-only value (`hc_mix_kernel` everywhere, combines in torch) was dropped: it is a strict subset of `nki_fused`.

With `nki_fused`, `weights._hc` keeps only the kernel layouts (`prep_nki`) and drops the plain down/up/inject GEMM
weights.

One kernel pass per row tile computes the following:
- the combine, `new = streams + y * 2 * sigmoid(inj / 4)` (fused only)
- the per-stream sum of squares in fp32 on the Scalar Engine accumulator
- x^T on the PE
- the down + inject GEMMs, per stream, with `(1 + norm)` folded into the bf16 weights and fp32 PSUM
- `pre = Σ_s r_s P_s`
- `lora = silu(pre / 4)`, computed as `(p / 4) * sigmoid(p / 4)` so the kernel stays on one activation table
- the up GEMM, then `mixed = Σ_s sigmoid(gate_s) * xn_s / 4`

LNC2 splits the hidden half of every stream between the two programs. Two `sendrecv` exchanges add the partials:
- the statistics, early
- `pre`, after the down GEMM

Each program streams its half of the weights (~6.6 MB) once.

Rows sit on partitions at every row count, and the up GEMM is chunked by 512 columns. Every PSUM accumulation group
has its own tile, starting at bank offset 0.

A feature-on-partition decode path for N ≤ 32 was removed (see "2-chip TP8" below). It worked as follows:
- the up^T blocks were stationary and lora^T was moving;
- the sigmoid and mix ran on all 128 partitions;
- the weight DMAs ran in `no_reorder`, and the exchanges went over the GpSimd DMA.

Two things sank it:
- **Wrong results on the SDK 2.33 image.** It packed 16 up-GEMM accumulation groups into one PSUM bank, and the
  output came out wrong.
- **Too little gain.** It saved ~9 µs at 2-4 rows, and was slower than the row path at 8-32 rows.

### Measurements (trn2, LNC2 core 3, Profile A shapes)

Op standalone (`neuron-bench`, real kernel inputs; µs; rel L2 vs fp32 reference with the torch value in parentheses;
the 2-row values are from the removed decode path):

| Op | Rows | torch | hc_nki kernel | rel mixed | rel inj |
|---|---|---|---|---|---|
| mix | 2 | 78.0 | 45.7 | 1.67e-3 (2.36e-3) | 2.26e-3 (2.07e-3) |
| mix | 128 | 373.2 | 66.3 | 2.35e-3 (2.35e-3) | 2.31e-3 (2.30e-3) |
| combine + mix | 2 | 81.9 | 46.4 | 1.66e-3 (1.98e-3) | 2.17e-3 (2.45e-3) |
| combine + mix | 128 | 127.1 | 70.5 | 1.97e-3 (1.97e-3) | 2.36e-3 (2.51e-3) |

At 128 rows inside a combine+mix graph, torch costs 127 µs, not the 373 µs of the op-level profile.

Block regions (profile_a harness, layers 0-7, `--gran block`, interleaved, 2 rounds, median ms):

| Phase | torch | nki_fused | Middle region (4 layers) |
|---|---|---|---|
| decode C=16384, B=4 × 4 | 8.575 / 8.580 | 7.919 / 7.919 | 3.510 → 3.248 |
| prefill C=8192, T=512 | 45.51 / 45.53 | 41.18 / 41.17 | 17.16 → 14.87 |

The projection for 48 layers uses the first region, 11 middle regions and the last region: about 3.3 ms per decode step
and about 27 ms per prefill step. That gives `1/(1-(0.75*3.3/73 + 0.25*27/225)) - 1` ≈ +6.8%, which still needs an
e2e confirmation.

Engine-level parity: one process and one engine with identical weights, pools and inputs; profile_a, layers 0-7,
block regions. Rel L2 of the final streams (`hidden.full`):

| Phase | nki_fused vs torch | torch_cat vs torch | Run-to-run noise (torch / nki) | next_ids agreement |
|---|---|---|---|---|
| decode B=4 x 4, C=16384 | 9.1e-3 | 5.9e-3 | 0 / 0 | 256/256 |
| prefill T=512, C=8192 | 3.5e-2 | 2.2e-2 | 1.1e-2 / 1.1e-2 | 32/32 |

These numbers come from 8 layers with random weights. The prefill stack amplifies small perturbations: even the
run-to-run noise reaches 1.1e-2.

### 2-chip TP8 (the AgentX replica: HC replicated, 16 decode rows per rank)

`bench/bench_gdn_hc_2chip.py`, job j22 (commit de42fb2), `gdn_hc_2chip_hc.jsonl` sha256 2ea6a76d...7f164. Device
microseconds (median of 30 calls), synthetic BF16 weights of the real shapes (13.2 MB per module); nki_fused at
<= 32 rows is the removed decode path (wrong on this image, below):

| rows | combine+mix torch | combine+mix nki_fused | mix torch | mix nki_fused | final mix torch | final mix nki_fused |
|---|---|---|---|---|---|---|
| 2 | 73.2 | 46.9 | 69.3 | 45.5 | 67.5 | 45.4 |
| 4 | 74.8 | 50.6 | 73.6 | 45.6 | 71.5 | 45.8 |
| 8 | 77.5 | 67.2 | 79.2 | 61.6 | 77.8 | 61.2 |
| 16 | 76.0 | 68.9 | 95.9 | 62.8 | 127.3 | 62.5 |
| 32 | 84.7 | 73.6 | 135.7 | 68.3 | 163.8 | 67.8 |
| 64 | 97.4 | 62.9 | 215.7 | 62.7 | 219.8 | 62.6 |

At 16 rows, where C16 decode runs, that combine+mix (96 of the 97 HC mixes per step) was only 1.10x faster than
torch: 7.30 -> 6.61 ms per step. Prefill chunks: 512 rows 276.9 -> 180.7 us, 2048 rows 982.4 -> 575.4 us. The
weight-read slope (the mix at hidden 256..2560, i.e. 1.3..13.2 MB of weights) is t = 28.9 us + 1.25 us/MB at 2 rows
(801 GB/s per LNC2 core) and 32.0 us + 2.32 us/MB at 16 rows: the kernel is far from its weight-read floor, and its
fixed part (~29 us) is most of the time.

**The decode path is wrong on the task image, and the row path replaced it.**

*Symptom.* On the qwen-agentx-2chip image (SDK 2.33 DLC, NKI 0.7.0, the `sendrecv` that needs `pipe_id`),
`nki_self_test` failed at 2, 16 and 32 rows, all on the decode path (N <= 32):

| Output | rel L2 vs torch |
|---|---|
| mixed (mix and final mix) | 2.8-3.0e-2 |
| mixed (combine+mix) | 1.8-2.0e-2 |
| inj and the new streams | 2.4-3.6e-3 (correct) |
| mixed at 64 rows (row path) | 7.8e-4 (correct) |

Two other runs of the same kernel came out correct, at 1.7e-3:
- the host neuron-bench image, whose NKI predates `pipe_id`, at 2 rows;
- the task image's NKI simulator, at 16 rows.

*Localization (job j49).* Commit 3e736f0; `gdn_hc_2chip_hc.jsonl` sha256 64c1d6fa...54ec. The job dumped the
decode-path intermediates of a sliced copy of the tail (removed since) and compared each with CPU values, for both
programs at 2 and 16 rows:

| Intermediate | rel L2 vs CPU |
|---|---|
| rq broadcast | 0 |
| x^T | 0 |
| x^T (1 + norm) | 0 |
| a^T | 0 |
| lora^T | 0 |
| sigmoid(gate)^T | 2.0e-2 |
| mixed^T | 2.0e-2 |

So the fault is the up GEMM. Its PSUM tile `[128, 4 streams, 4 blocks, N]` packs 16 accumulation groups (3 matmuls
each) into one 2 KiB bank, at offsets of N fp32. Plan 2 saw wrong output blocks from the same packing on this image;
there, only "every accumulator at bank offset 0" was exact. The simulator does not model it.

*Fix.* Building a^T from a computed in rows (variant `ar`) kept the packed up GEMM and kept the error (2.8e-2).
Running the row path at every row count (variant `rows`) is exact. Against the fp32 CPU math, at 2, 16, 32 and 64
rows:

| Output | row path | torch |
|---|---|---|
| mixed (mix) | 2.34-2.35e-3 | 2.33-2.35e-3 |
| mixed (combine+mix) | 2.24-2.25e-3 | 2.23-2.25e-3 |

Device µs in j49 (median of 30 calls). "Decode path" is the removed one (wrong at 32 rows and fewer); "row path" is
the kernel now:

| rows | combine+mix torch | decode path | row path | mix torch | row path | final mix torch | row path |
|---|---|---|---|---|---|---|---|
| 2 | 74.0 | 47.0 | 55.9 | 70.0 | 53.3 | 67.9 | 52.2 |
| 4 | 75.9 | 48.6 | 56.6 | 74.8 | 55.9 | 72.9 | 53.7 |
| 8 | 78.2 | 67.4 | 59.4 | 80.1 | 58.2 | 78.4 | 58.5 |
| 16 | 76.2 | 69.4 | 62.0 | 95.7 | 59.8 | 128.1 | 59.8 |
| 32 | 84.5 | 73.4 | 59.5 | 134.9 | 59.6 | 164.9 | 59.6 |
| 64 | 98.5 | 63.2 | 63.0 | 215.7 | 62.8 | 220.4 | 63.0 |

At 16 rows the combine+mix runs 76.2 -> 62.0 µs (1.23x). Over the 96 combine+mixes of a step that is 7.32 -> 5.95 ms;
the final mix is 128.1 -> 59.8 µs.

The kernel now has one layout: `SMALL_N`, the GpSimd exchanges, `no_reorder` and `nki_w1t` are gone.
`AGENTX_2CHIP_IMPLS` runs `hc_mix=nki_fused`.

*Cost.* The kernel layouts take 14.56 MB per module, against 13.21 MB for torch: up^T is zero-padded from 320 to 384
rows. That is +0.13 GB per rank.

*Profile.* In the j49 profile of the row path at 16 rows (`neuron-explorer capture`, which leaked device memory: see
Dead ends), DMA is active 70% of the kernel, so the weight stream bounds it.

### Safeguards

- `weights.load_rank_weights` calls `check_nki_config(eps, hc)` under `nki_fused`. `prep_nki` rejects hidden sizes, lora ranks or inject row counts the kernels do not support.
- `Engine.__init__` runs `nki_self_test` on the device before serving: mix, final mix (no inject) and combine+mix against torch.
  - Rows: the engine's smallest decode bucket, its largest decode step, and its largest prefill bucket (AGENTX_2CHIP: 1, 16 and 2048).
  - It raises if any output is non-finite or exceeds `SELF_TEST_TOL` = 8e-3 rel L2. The bound was 2e-2, which let the broken decode path's combine+mix (1.9e-2) through.
  - Cost: tens of seconds, mostly compiles.

### Dead ends

- The torch restructurings (bf16 stats, folded norm, `torch_cat`) are covered in `docs/KNOWN_DEAD_ENDS.md`.
- One exchange of `[N, 4*RP+4]` after the down GEMM was slower than two exchanges, because the critical path waits for `[2, 1300]` adds.
- `tensor_scalar` with `nl.power` does not compile on the device.
- Loading weights through hardware DGE on the Sync queue is slower than the default.
- `no_reorder` or a GpSimd-DMA `sendrecv` on the row path makes prefill 66 → 71-87 µs.
- Packing several PSUM accumulation groups into one bank (the removed decode path's up GEMM) gives wrong results on the SDK 2.33 image. The simulator stays exact.
- PE transposes into a bf16 PSUM tile at an odd column stride: at N = 1, neuronx-cc's verifier rejects the kernel because a PSUM access is not 4-byte aligned (NCC_INLA001, job j59). The simulator accepts it. The kernel pads the stride to even.
- Instruction-level profiles on this image (the runtime's device-profile inspection, then `neuron-explorer capture` with `NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1`; job j49) leave 2,554,331,136 B of `notifications` device memory on each profiled core after the process exits. No process holds it, and the platform refuses every later job on that device until the device is reset. The 2-chip bench therefore times with the runtime's system profile only.
- An STT that reads PSUM together with an SBUF operand at a different partition base fails to compile (NCC_IBIR297). The kernel evacuates through ACT `scale=` instead.

## Sliced HC weights (option B; built, measured and removed)

HC weights are 1.28 GB per rank at TP8 (97 modules x 13.2 MB, replicated on all 8 ranks). The sliced kernels
(`hc_nki_parts`, removed after this decision; the code is at commit 0837adf: `ops/hc_nki_parts.py`, the `hc_part_*`
functions and `nki_parts_self_test` in `hyperconnection.py`, the "parts" set of the 2-chip bench) stored each module
once per chip: part g of 4 holds every stream's hidden columns [g W, (g + 1) W), W = 640
(`hc_part_weights`, `prep_nki_part`), which frees 0.96 GB per rank. The streams stay replicated, so the statistics
stay local and one mix becomes

    front_g (combine, statistics, down/inject GEMM over part g's features) -> pre_g [N, 324] fp32, r
    all-reduce of pre over the 4 ranks of the chip
    tail_g (silu, part g's gate columns, the sigmoid mix) -> mixed[:, g W:(g + 1) W]
    all-gather of the mixed slices over the 4 ranks.

The part index was a [1, 1] int32 input read by scalar-offset DMAs, so every rank ran one graph. `nki_parts_self_test`
checked every part's front and tail against the torch mix (the all-reduce done on the host) and required the parts'
new streams and r to be bitwise equal; the torch reference ops were `hc_part_front_torch` / `hc_part_tail_torch`.

Per-part kernel time (j22, device us):

| rows | front (combine) | front (no combine) | tail |
|---|---|---|---|
| 2 | 32.8 | 23.8 | 25.4 |
| 16 | 34.1 | 25.1 | 27.5 |
| 32 | 35.5 | 26.2 | 29.8 |
| 64 | 39.2 | 28.7 | 35.1 |
| 512 | 104.3 | 69.8 | 73.7 |

**Decision: keep HC replicated.** At 16 rows one sliced combine+mix is front 34.1 + in-chip all-reduce (~29 us) +
tail 27.5 + in-chip all-gather (~29 us) = ~120 us, against 76.0 us for the replicated torch combine+mix: +44 us per
mix, +4.2 ms per decode step (96 mixes), about 8-10% of a step, paid on every step. Sharding over all 8 ranks (option
A, 1.12 GB freed) puts both collectives across the chips (~46-50 us each): about +6.6 ms per step. The capacity gain
(+0.96 GB per rank, about +240k KV tokens per replica) is worth less since plan 1 frees 1.18 GB per rank and plan 8 adds
a host-DRAM KV tier. Prefill also collides: sequence-parallel HC prefill (plan 9) needs the full weights on every
rank, so sliced weights would cost either a full copy (no capacity gain) or two more collectives per mix per chunk.
The sliced tail's decode path had the same packed-PSUM fault as `hc_nki`'s (above). A revival must use the row
layout.

To wire it (if capacity ever outweighs the step time), restore the code from 0837adf: `weights.py` keeps `prep_nki_part(w, rank % 4, 4)` per module;
`program.py` replaces each HC mix stage with front -> all-reduce of pre over the chip's 4 ranks (fp32, [2, N, 324]
summed over the programs too) -> tail -> all-gather of the mixed slices; prefill needs the full weights (plan 9).
