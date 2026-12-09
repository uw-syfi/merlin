# Ergo on Trn2 — Known Dead Ends & Ruled-Out Optimizations

Before opening a perf PR on `merlin/serving/ergo`, check this list of ideas already tested and removed from the codebase so we don't repeat them without a genuinely new angle.

| Area | Idea Tested | Why It Was Dropped |
|---|---|---|
| **Decode MoE** | FP8 activations (`FP8_ACT`, `FP8_UP`) | Negligible speedup at ~3–4% numerical error; decode is weight-DMA bound, not TensorE bound. |
| **Decode MoE** | Single-kernel fused router + EP decode (`moe_ep_decode_fused`), `ctc` column tiling | Bitwise identical but flat or slower; single item is already at its HWDGE weight-DMA floor. |
| **Decode MoE** | `EP8×ETP8` and `EP16×ETP4` (`moe_etp`) | Slower than `EP64` whole experts due to extra collective/reduction cost. |
| **Prefill MoE** | All-to-all routed token dispatch (`moe_combine_nki` / Option A), FP8 activation input (`FP8_X`), `XPF` prefetch, `block_prefill=2` | Dense DP all-gather + `nki2` bf16-planes reduction is faster, simpler, and free of overflow/OOM issues. |
| **Global CP Prefill** | Single-region chunk loop (`cp_prefill_flat=1`) | No wall-clock gain and numeric mismatch on device (`cp_prefill_flat=2` per-chunk all-groups regions past 98k is verified and active in C32 v4, j816 / j884). |
| **Local / Global Attention** | Real-rows-only all-reduce (`attn_ar_rows`), FP8 attention projection weights, partition-major local block (`fused_pm`), monolithic global decode (`attn_decode_mega`), `local_attn=fused` with `BatchDrafter` (C32 batched verify) | Flat/slower than active paths, or wrong on C32 batched verify (`j803`: in-kernel K/V write invisible to later rows in same launch, ~100/550 fr flips; refused by `fused_batched_guard`). |
| **Host KV Tier** | Per-page host assembly around batched transfers (`KV_BATCH_OPS`) & `host_write_through` | Per-page host tensor assembly regressed throughput; `host_write_through` hurt hit rate at a full host tier. **Next angle:** contiguous block host-memory store (zero per-page assembly). |
| **Scheduler** | Cross-DP-group follow-up migration & MRU eviction | Cross-group migration deadlocked against shared CP pools; LRU outperformed MRU. |
| **Host IPC** | `DeltaCodec` step diffing & `hostpack` tensor packing | Direct `StepBatch` broadcast + direct tensor transfer is simpler and avoids packing/unpacking overhead. |
| **MoE NKI (#79)** | Removing ScalarE activation-table switches (sigmoid via exp, relu on VectorE, rsqrt by Newton) | Measured on Trn2: `moe_ep_decode` executes 2 `ACT_TABLE_LOAD`s per call (1.28 us each), both hidden (ScalarE waits ~9 us on VectorE after the epilogue load); `ergo_router` needs 1 either way. relu / copy / square / rsqrt / sigmoid / abs / reciprocal share one table set; only exp needs another, so sigmoid via exp would add a switch. |
| **MoE NKI (#79)** | NaN-safe zeroing of padding rows before `nc_transpose` | Not needed: on Trn2 a NaN / Inf row stays in its own column through TensorE `nc_transpose` (other values bit-exact, T 8 / 128), as in the simulator. |
| **MoE NKI (#79)** | `dge_mode=none` on queue-pinned HWDGE DMAs or prefill MoE | Bitwise, but the router's 4 MiB gate stream loses its SP / ACT HWDGE split (`none` takes no trigger queue: 147 -> 161 us for 8 back-to-back calls) and prefill is +0.2%. Enabled directly only on unpinned static DMAs in `moe_ep_nki.py` and `moe_router_nki.py` (decode T=1 -7.2%, T=8 -1.7%, T=32 -0.5%). |
