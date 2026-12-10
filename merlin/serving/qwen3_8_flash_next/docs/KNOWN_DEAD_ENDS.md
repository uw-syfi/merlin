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
   - [`neuron/ops/hyperconnection.md`](../neuron/ops/hyperconnection.md)
4. **HC mix torch restructurings (perf/qwen-hc-nki, trn2, op level, 2 / 128 rows):**
   - bf16 norm statistics: 0.0781 / 0.370 ms vs base 0.0781 / 0.373 (no gain); folding `(1 + norm)` into down/up and a
     stacked down+inject GEMM (`torch_cat`): 0.150 / 0.454 and 0.175 / 0.505 ms (slower). XLA already fuses the
     elementwise part; the op is weight-streaming (13 MB / module) plus launch-bound.
   - The op-level profile overstates prefill HC mix: inside the combine+mix graph the torch mix costs 0.127 ms at 128
     rows, not 0.373. Measure HC changes at the block region, not per op.
   - NKI on trn2: `tensor_scalar(op=nl.power)` fails device MLIR verification ("unsupported op0 'pow'"); use
     `activation(op=nl.rsqrt)`. Hardware-DGE weight loads on the Sync queue are slower than the default GpSimd SWDGE
     (~1.6 us issue per DMA); ACT-queue DMA issue blocks the Scalar Engine.
