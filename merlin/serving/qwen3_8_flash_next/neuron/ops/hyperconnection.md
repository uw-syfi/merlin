# Hyper-connections (HC mix / HC combine)

`hyperconnection.py` holds the torch ops (grouped Gemma RMSNorm, HC mix, HC combine). `hc_nki.py` holds the fused NKI
kernels, which are opt-in.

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

Each path has its own layout:
- **Decode (N ≤ `SMALL_N` = 32):** features sit on partitions. The up^T blocks are the stationary operand and lora^T is moving. The sigmoid and mix work on all 128 partitions, then PE transposes bring the result back. The weight DMAs run in `no_reorder`, ahead of the exchange semaphores, and the exchanges use the GpSimd DMA.
- **Prefill:** rows sit on partitions, with the up GEMM chunked by 512 columns. Both scheduling tweaks above cost time here because the exchanges queue behind the weight streams, so the prefill path does not use them.

### Measurements (trn2, LNC2 core 3, Profile A shapes)

Op standalone (`neuron-bench`, real kernel inputs; µs; rel L2 vs fp32 reference with the torch value in parentheses):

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

### Safeguards

- `weights.load_rank_weights` calls `check_nki_config(eps, hc)` under `nki_fused`. `prep_nki` rejects hidden sizes, lora ranks or inject row counts the kernels do not support.
- `Engine.__init__` runs `nki_self_test` on the device before serving. It compares the kernels against torch at 2, 32 and 128 rows: mix, final mix (no inject) and combine+mix. It raises if any output exceeds 2e-2 rel L2 or is non-finite. Measured maximum: 3.6e-3. Cost: ~35 s, mostly compiles.

### Dead ends

- The torch restructurings (bf16 stats, folded norm, `torch_cat`) are covered in `docs/KNOWN_DEAD_ENDS.md`.
- One exchange of `[N, 4*RP+4]` after the down GEMM was slower than two exchanges, because the critical path waits for `[2, 1300]` adds.
- `tensor_scalar` with `nl.power` does not compile on the device.
- Loading weights through hardware DGE on the Sync queue is slower than the default.
- `no_reorder` or a GpSimd-DMA `sendrecv` on the row path makes prefill 66 → 71-87 µs.
- An STT that reads PSUM together with an SBUF operand at a different partition base fails to compile (NCC_IBIR297). The kernel evacuates through ACT `scale=` instead.
