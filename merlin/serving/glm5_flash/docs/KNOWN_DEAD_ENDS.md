# GLM-5.3-Flash on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/glm5_flash`, check this list of ideas already tested on device and
dropped, so they are not repeated without a genuinely new angle. Details and the measurement setup are in the linked
sections of `neuron/ops/kda.md`.

| Area | Idea Tested | Why It Was Dropped |
|---|---|---|
| **KDA prefill** (issue 18) | Stacked within-16-block Schur rounds on `[64, 16]` operands (`kda_prefill_tkg2_s16`, impl `nki2_s16`) | Bitwise tkg2 but slower: T 2048 1398.5 vs 1384.0 us, T 4096 2762.6 vs 2683.0. Fewer columns do not make fp32 TensorE instructions cheaper (N 64 -> 16: 318 -> 267 ns latency), while VectorE has to rebuild the full B. |
| **KDA prefill** (issue 18) | Head-pair block-diagonal Schur rounds built with `[I \| I]` selector matmuls + masks and unstacked by an `[I ; I]` matmul | 1362.3 us vs 1213.1 us for the in-place form (T 2048): the 3 extra 128-wide instructions per pair cost more than the paired rounds save. The in-place form is `kda_prefill_tkg2_bd` (opt-in). |
| **KDA prefill** (issue 18) | `PIPE_DEPTH` 1 / 3 (cross-chunk pipelining depth) | tkg2: 1420.6 / 1529.0 vs 1384 us at depth 2; tkg2_bd: 1257.1 / 1660.0 vs 1213.1 us (T 2048). |
| **KDA prefill** (issue 18) | Neumann-series inverse, bf16 gates | Not retried; ruled out before issue 18 (kept fp32 gates and the Schur formulation). |
| **KDA prefill** (issue 18) | Schur rounds' `B - B Y` on GpSimd | Not possible: GpSimd cannot read PSUM. |
| **KDA decode** (issue 18) | Splitting each 1 MiB in-projection weight tile into 4–8 column-chunk DMAs (letter P, `kda_decode_fused_tkg_ip_q_p`) | Bitwise but slower: B 8 / 16 141.6–145.1 / 166.8–182.3 us vs ip_q 127.8 / 154.7. A standalone stream gets ~2x faster, but in the kernel the per-chunk DMA issue (~0.8 us GpSimd per SWDGE chunk) or the `dge_mode.none` triggers sit in the engines' in-order streams. |
| **KDA decode** (issue 18) | Moving the per-row state writes to other DMA queues (heads split SP/ACT, SP/GpSimd SWDGE, odd rows on SWDGE, rows alternating SP/ACT) | B 8, stage B + N: 121.7 / 130.9 / 129.8 / 119.7 vs 121.4 / 119.8 us: the serialized state writes end before the partial stores once N is applied, so their queue does not matter. |
| **KDA decode** (issue 18) | Fewer, larger o_proj partial stores (one per 4 / 8 chunks) | 119.6 / 121.3 vs 118.8 us (B 8). |
| **KDA decode** (issue 18) | Overlapping the recurrence with the in-projection weight stream | Not open: stage B's recurrence runs per row over all the program's heads at once, so it needs every in-projection tile. |
