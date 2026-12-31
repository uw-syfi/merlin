# GLM-5.3-Flash on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/glm5_flash`, check this list of ideas already tested on device and
dropped, so they are not repeated without a genuinely new angle. Details and the measurement setup are in the linked
sections of `neuron/ops/kda.md`. The last section holds a study that is mostly simulated.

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
| **Prefill MoE** (issue 17) | `fp8_prefill_ipr` / `_iprbh` when the critical rank has <= ~12 tiles (M <= 2048, or AGENTX_UC_C1's one-group M 8192 chunk) | Slower: at 10 tiles ipz takes 2540 us, ipr 2905 and iprbh 2740 at every M. The paired row loops run an odd remainder on the sentinel tile, so one-tile slots cost two. The opt-in flag that served them at 2048 < M <= 8192 (`GLM_MOE_PREFILL_SMALL_M=1`, recommended for AGENTX_UC_C32 only, never on by default) was deleted in integration plan 7: ipz serves every M <= 8192. Re-adding the form needs a full-stack step-time A/B on AGENTX_UC_C32 (~22-27 critical-rank tiles, where the kernel alone gains). See `ops/moe.md` "Issue 17". |
| **Prefill MoE** (issue 17) | Faster `moe_prefill_map_nki.prefill_map` (8-core balanced `nonzero_with_count`, no HBM bounce) | Not attempted: the whole map is ~1.1 % of prefill MoE time. Removing it entirely projects +0.1-0.4 % tok/s/chip in the 16-chip replay, and the balanced form needs an ordered element-granular merge of per-core lists. |
| **DP packing** (issue 19, CPU replay) | xmove (cross-group prefix migration on sticky waits) on top of the TP16 x DP2 layout | `agentx-sticky` seed 42: 3071 vs 3129 tok/s/chip for TP16 x DP2 alone (-1.9%): with 2 groups the free-group wait is already 0.74 s/req, and migrations add host-shm copies. Projections only (`sim/replay.py --compare-option-a`, `--xmove`; see PR for #19). |
| **DP packing** (issue 19, CPU replay) | Spending TP16 x DP2's freed HBM on more KDA snapshot slots (16 -> 32 per group) | Identical replay (3129 tok/s/chip, cache read 91.9%): the slots do not bind on `agentx-sticky`. |
| **DSA prefill front** (issue 75) | bf16 copy of the scores for the radix count passes (16-bit truncated-key first half) | No faster: `tensor_scalar_reduce`, 32 passes over [128, 8192], fp32 308 us vs bf16 312; bf16 `tensor_scalar` + `tensor_reduce` 386 us. See `neuron/ops/dsa.md` "Long-context prefill indexer front". |
| **DSA arena** (issue 77, CPU study) | FP8 E4M3 token-arena latent `lat` (per-token, per-pool, power-of-two and per-channel scales, with or without a Hadamard rotation or norm-weight fold) | Misses the 5e-3 bar at every scale. Layer 3's attention output on real text (War and Peace 64k, Moby-Dick 32k) is 7.3-8.0e-3 from the BF16 arena's (row p99 1.3-1.4e-2); the BF16 arena itself is 1.66e-3 from fp32. The latent is well-conditioned, so the limit is E4M3's 3 mantissa bits, not the scaling. INT8 with a per-token scale passes (2.6-2.7e-3, p99 <= 4.3e-3); static per-tensor INT8 (5.0e-3) and static per-channel INT8 (p99 ~6e-3, plus per-layer calibration) do not. |
| **DSA arena** (issue 77, device + replay) | INT8 token arena (each pool row: 4 x 512 int8 latents + 4 int8 per-token scale codes, 577 instead of 1,088 B/token/layer, 168 instead of 90 pages in the same HBM on AGENTX_UC_C32) | Accurate, but the decode attention is too slow. TensorE takes no int8, and the per-row-offset gathers run only on the software DGE, where an int8 -> bf16 cast adds ~100 us: 316.7 vs 204.5 us (x1.55, B 32 x 8 heads). Gathering int8 without a cast and converting on GpSimd + ScalarE gives 263.0 us (x1.29), the best variant; the open pool's codes in the bias input would save ~17 us more. Replay (`agentx-sticky`): +3.3% tok/s/chip from capacity alone, break-even at decode x~1.15, -0.6% at x1.55; `agentx-long` +0.0% from capacity. |
| **DSA prefill pool-union prep** (issue 74) | PR #67's torch prep (`arena_union_prep`: per block unpack the `[128, P]` mask, gather its columns into slot order, re-pack), even with f955b96's device fixes | 17.1 ms per 2048-row chunk at C 65,536 (19.3 ms at 131,072) against a 25 ms scan: eats the union's gain below ~131k. Replaced (under the same flag) by the row-packed mask + `arena_union_prep_t` (1.9-2.2 ms). See `neuron/ops/dsa.md` "Pool-union gather, part 2". |
| **DSA prefill pool-union prep** (issue 74) | Compacting the block unions with a two-level cumsum + one int64 `scatter_` per block (torch, lowered by neuronx-cc) | 8.76 ms per chunk at both C 65,536 and 131,072 while union + cumsum alone take 0.11 ms: the 16 scatters are the cost. nkilib `find_nonzero_indices` does the same compaction in ~1.7 ms (default when available; scatter kept only as CPU fallback). One scatter over all blocks at once (`[nblk * 2P]`) does not compile (NCC_INLA001 SBUF allocation out of bound). |
| **DSA prefill pool-union threshold** (issue 74) | `PREFILL_UNION_MIN_C` 32,768 | The deepest chunk of the 32k bucket gains only 1.47x (12.81 -> 8.71 ms) and shallower chunks of that bucket would lose to the ~1.9 ms fixed prep; kept at 65,536. |
| **DSA prefill front, row-packed output** (issues 75 + 74) | Packing across a block's rows inside phase 2 (accumulating the block's `[P, 16]` in PSUM or staging it in SBUF, no HBM round trip) | Does not fit: a block's `[P, 16]` fp32 is P / 2 bytes per partition (PSUM holds 16 KiB: only up to P 32,768) and its bf16 staging P / 4 bytes (64 KiB at 1M) on top of phase 2's 128 KiB of score buffers; phase 2 groups hold 128 / s2 rows (2 at 1M), so no group has a whole block. Built instead: the 0 / 1 mask to an HBM slot + a TensorE packing pass per block (0 to +0.3% of the kernel at nr 256). See `neuron/ops/dsa.md` "Fused long front + row-packed union mask". |
| **DSA prefill front, row-packed output** (issues 75 + 74) | Repacking the fused front's pool-packed output to `pack_rows_t` on device in torch (`unpack_pools` + `pack_rows_t`) | Not built: it materializes the `[nr, P]` mask (67M elements at nr 256 x 1M) to save nothing, since the in-kernel row-packed output costs 0 to +0.3% (nr 256) over the pool-packed one. |
| **DSA CP decode site** (issue 21 item 2) | Rank-local indexer scores inside the CP local select kernel (`dsa_cp_fuse` 2) at Pl <= 4096 (the 32k / 131k buckets) | Slower than level 1 (torch scores, fused glue) on device: +5 us per B 4 site at Pl 1024, +12 us at Pl 4096; it pays from Pl 8192. Gated by `dsa.CP_FUSE_SCORES_MIN_POOLS` = 8192. See `neuron/ops/dsa.md` "CP decode site fusion". |
| **DSA CP decode site** (issue 21 item 2) | Reading the request's local pk pages straight from the arena in the local select kernel (dropping the torch `arena_pk_ctx` gather, ~22-34 us) | Not attempted: the pages are a runtime-offset run of several 128 KiB rows, and a scalar-offset DMA spanning rows is outside the device-proven DMA form (`neuron/NOTES.md` device-safety rules). |
| **MoE prefill hkeep odd tail** (issue 128) | Unpadded odd tail for the `hkeep` kernel (`pair=True`, no sentinel tile, one-tile body on the loop-carried h^T; bit-exact with `iprh` in the simulator) to remove the 10-tile regression of `iprbh` vs `ipz` | Slower than `iprbh` everywhere on device (1 LNC2 core, FP8 shard, E_L 10, median us): 3259 vs 2734 at 10 critical tiles (ipz 2537), 3754 vs 2907 at 15, 4767 vs 3708 at 27, 8929 vs 7515 at 79 random tiles (+19 to +29%). It loses `peel2` (which needs `pair="pad"`) and adds a 0/1-trip odd-tile loop per weight phase (~54 per layer); that per-loop cost exceeds the one wasted sentinel tile. |

## AgentX C32 at H200's interactivity (glm-agentx-uc-c64, 2026-12-25 / 26)

**Question:** can C32 on 8P:8D reach the 8x H200 line at 92.4 or 115 tok/s/user (P90) by running only 8 requests at once on the
decode pool (4 DP groups x TP8, MTP k 3, so 32 rows per step)? **Answer: no route is known.** Marks: (M) measured on the
device in a step-time probe, not a served benchmark; (S) simulated, or estimated from simulated parts.

| Decode step, 8 requests, k 3, 262,144 tokens | ms |
|---|---:|
| today (M) | 37.73 |
| today, expert items spread evenly over the ranks (M) | 34.60 |
| today, no expert items at all (M; not a valid model, a floor) | 26.65 |
| all known improvements to today's layout, at their expected gains (S) | 35.2 |
| TP32 x DP1 decode pool (S) | 44 (38-53) |
| needed for 92.4 tok/s/user (S) | 32 |
| needed for 115 tok/s/user (S) | 25.5 |

- **Expert items are about 11 ms of the step** (8.0 ms of work, 3.1 ms waiting for the busiest rank). Their weight reads bound
  them. Even with none of them, the step is longer than the 25.5 ms that 115 tok/s/user needs.
- **All known improvements together** (refit and extra expert copies, merged decode iteration, NKI DSA front, and others) would
  give about 84 tok/s/user at about 5,050 tok/s/chip (S). H200's next point up (92.4 tok/s/user) equals 7,105.
- **TP32 is slower, not faster.** It removes the wait for the busiest rank, but every rank then runs KDA for all 32 rows and reads
  a slice of every active expert. It wins only up to about 14-16 rows, which is 3-4 requests at k 3. Memory does not block it:
  BF16 KV fits.
- **k 4 and k 5 do not help:** they allow a longer step (35.7 and 38.4 ms for 92.4 tok/s/user, S), but the added rows cost more.
- **Reopen if** a one-core device probe of the 1/32 expert-slice kernel (32 rows, 144 items) plus the 2-head KDA kernel (32 rows)
  takes about 270 us or less in total. They simulate at 517 us.
