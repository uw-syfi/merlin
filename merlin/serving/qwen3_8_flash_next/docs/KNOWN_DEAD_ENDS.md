# Known Dead Ends & Lessons (`merlin/serving/qwen3_8_flash_next`)

Verified lessons from the 12-round ServingStudio → VibeSys campaign on `trn2.48xlarge`:

1. **Bit-identical gate on scatter-free decode affinities (Round 5 → Round 6):**
   - Eliminating scatter in decode MoE affinities changed floating-point reduction order on 8 of 28 seam cases (causing Round 5 to be rejected under a strict bit-identical gate), while remaining well within BF16 operator tolerance against FP32 reference (accepted in Round 6: `893.2 → 1,057.0 tok/s`, `-6%` TPOT).
2. **Profile A throughput variance from MTP acceptance tail:**
   - Profile A end-to-end throughput varies by ~±8% across identical runs depending on MTP draft acceptance on the final straggler requests; use per-phase latency (`TTFT`, `TPOT`) alongside matched A/B throughput to decide optimizations.
3. **See operator-specific design notes and dead ends in:**
   - [`neuron/ops/gdn.md`](../neuron/ops/gdn.md)
   - [`neuron/ops/moe.md`](../neuron/ops/moe.md)
   - [`neuron/ops/qsa.md`](../neuron/ops/qsa.md)
