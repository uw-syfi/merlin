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
| **Prefill MoE** (issue 17) | `fp8_prefill_ipr` / `_iprbh` when the critical rank has <= ~12 tiles (M <= 2048, or AGENTX_UC_C1's one-group M 8192 chunk) | Slower: at 10 tiles ipz takes 2540 us, ipr 2905 and iprbh 2740 at every M. The paired row loops run an odd remainder on the sentinel tile, so one-tile slots cost two. The opt-in flag (`GLM_MOE_PREFILL_SMALL_M=1`) serves them only at 2048 < M <= 8192 and is recommended for AGENTX_UC_C32 only. See `ops/moe.md` "Issue 17". |
| **Prefill MoE** (issue 17) | Faster `moe_prefill_map_nki.prefill_map` (8-core balanced `nonzero_with_count`, no HBM bounce) | Not attempted: the whole map is ~1.1 % of prefill MoE time. Removing it entirely projects +0.1-0.4 % tok/s/chip in the 16-chip replay, and the balanced form needs an ordered element-granular merge of per-core lists. |
| **DP packing** (issue 19, CPU replay) | xmove (cross-group prefix migration on sticky waits) on top of the TP16 x DP2 layout | `agentx-sticky` seed 42: 3071 vs 3129 tok/s/chip for TP16 x DP2 alone (-1.9%): with 2 groups the free-group wait is already 0.74 s/req, and migrations add host-shm copies. Projections only (`sim/replay.py --compare-option-a`, `--xmove`; see PR for #19). |
| **DP packing** (issue 19, CPU replay) | Spending TP16 x DP2's freed HBM on more KDA snapshot slots (16 -> 32 per group) | Identical replay (3129 tok/s/chip, cache read 91.9%): the slots do not bind on `agentx-sticky`. |
| **DSA prefill front** (issue 75) | bf16 copy of the scores for the radix count passes (16-bit truncated-key first half) | No faster: `tensor_scalar_reduce`, 32 passes over [128, 8192], fp32 308 us vs bf16 312; bf16 `tensor_scalar` + `tensor_reduce` 386 us. See `neuron/ops/dsa.md` "Long-context prefill indexer front". |
