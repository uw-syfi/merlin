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
