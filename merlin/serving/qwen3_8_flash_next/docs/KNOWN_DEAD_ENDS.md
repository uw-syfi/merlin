# Known Dead Ends & Lessons (`merlin/serving/qwen3_8_flash_next`)

Verified lessons from the 12-round ServingStudio → VibeSys campaign on `trn2.48xlarge`:

1. **Bit-identical gate on scatter-free decode affinities (Round 5 → Round 6):**
   - Eliminating scatter in decode MoE affinities changed floating-point reduction order on 8 of 28 seam cases (causing Round 5 to be rejected under a strict bit-identical gate), while remaining well within BF16 operator tolerance against FP32 reference (accepted in Round 6: `893.2 → 1,057.0 tok/s`, `-6%` TPOT).
2. **Profile A throughput variance from MTP acceptance tail:**
   - Profile A end-to-end throughput varies by ~±8% across identical runs depending on MTP draft acceptance on the final straggler requests; use per-phase latency (`TTFT`, `TPOT`) alongside matched A/B throughput to decide optimizations.
3. **NKI DMA modes in the fused GDN decode kernel (`gdn_decode_nki.py`, `ops/gdn.md`):**
   - A `vector_offset` (per-partition) gather is rejected on HWDGE (`dma_copy_indirect only supports SWDGE`), and
     SWDGE (GpSimd descriptor generation) was the slow path: about 40 us per core of serial store issue in v1.
     Use scalar-offset HWDGE reads per request, and `dge_mode.none` for every static transfer. Each HWDGE DMA costs
     its issuing engine (SP / ACT) about 0.6-1 us; on ACT that blocks activations.
   - K=1 fp32 outer-product matmuls (384 moving columns) take about 1 us each on PE. A bf16 hi/lo split with K=4
     contraction rows does the same work in about 0.2 us (state rel 2.8e-6 vs torch).
4. **In-place pool writes from the fused GDN decode kernel (`nki_fused2`, `ops/gdn.md`):**
   - Writing the conv rows in place too (one scalar-offset write per (row, q | k | v range), 24 per program at B 4 x
     L 2) is slower than the caller's index_put of those 120 KB (mixer 0.1745 vs 0.1639 ms); only the ssm rows go in
     place. Alternating the writes over SP / ACT (0.1802) or moving them to SWDGE (0.1867) is slower than SP alone.
   - libtorch_neuronx_lite's NKI trace cache hashes only the jitted function's source: a kernel body in a helper
     function (or a module-level switch) does not invalidate it, and the device silently runs the stale trace.
5. **HC mix torch restructurings (perf/qwen-hc-nki, trn2, op level, 2 / 128 rows):**
   - bf16 norm statistics: 0.0781 / 0.370 ms vs base 0.0781 / 0.373 (no gain); folding `(1 + norm)` into down/up and a
     stacked down+inject GEMM (`torch_cat`): 0.150 / 0.454 and 0.175 / 0.505 ms (slower). XLA already fuses the
     elementwise part; the op is weight-streaming (13 MB / module) plus launch-bound.
   - The op-level profile overstates prefill HC mix: inside the combine+mix graph the torch mix costs 0.127 ms at 128
     rows, not 0.373. Measure HC changes at the block region, not per op.
   - NKI on trn2: `tensor_scalar(op=nl.power)` fails device MLIR verification ("unsupported op0 'pow'"); use
     `activation(op=nl.rsqrt)`. Hardware-DGE weight loads on the Sync queue are slower than the default GpSimd SWDGE
     (~1.6 us issue per DMA); ACT-queue DMA issue blocks the Scalar Engine.
6. **Step-output parity across processes is not available from the profile-A random-weight step harness:**
   - Two processes of the same default config give prefill hidden states with rel diff ~1.3 (QSA round 9); compare kernels at region level on fixed inputs (`tests/test_qsa_masked_device.py`) and use the step harness for timing only.
7. **Top-k tie order is unspecified on device:** the NKI rotational top-k (and `torch.topk`) keep an arbitrary member of an exact non-zero fp32 tie at the top-512 boundary (2 of 512 rows differed from the reference's stable sort on crafted ties); the round-9 radix mask keeps the lower group, as the reference does.
8. **Decode misc levers at profile A (B4 x L2, TP4, one LNC2 core, interleaved device A/B; Dec 2026):**
   - *QSA decode front small-op fusion* (after `qsa_select=nki_radix`, front 0.258 ms): one concatenated
     q/k/v/indexer projection matmul is slower (0.288 ms, +0.030) and not bitwise (q rel 2.9e-3); gathering the
     compressed indexer keys once per request instead of once per MTP row (`dedup`, bitwise) saves only 0.008 ms
     per front (~0.1 ms/step, ~0.1 %). Not worth a flag.
   - *lm_head + argmax* (0.734 ms, 58 % of HBM floor): pre-transposed `[H, V]` weight 0.691 ms, plus bf16 max
     0.685 ms (-0.049 ms x 2 calls = ~0.1 ms/step, ~0.1 %), argmax ids identical. TensorE and HBM floors coincide
     on LNC2 for this shape; below the merge bar, not landed.
   - *PLE post* (0.83 ms in the engine at decode): routing the new conv state through `gdn.fusion_barrier` before
     the pool scatter (and optionally an NKI pool gather) makes it slower, 1.82-1.86 ms, bitwise-equal output.
     Standalone breakdown: full region 0.487 ms = 0.20 ms math (projection 0.147, gate 0.095, conv 0.074,
     overlapping) + 0.18 ms pool gather/stack/scatter of the [S, 9, 10240] conv state; the extra ~0.35 ms in the
     engine is scheduling inside the fused layer NEFF, not the weights. A rolling (in-place, one-row write) conv
     state layout is the remaining idea; not attempted.
9. **See operator-specific design notes and dead ends in:**
   - [`neuron/ops/gdn.md`](../neuron/ops/gdn.md)
   - [`neuron/ops/moe.md`](../neuron/ops/moe.md)
   - [`neuron/ops/qsa.md`](../neuron/ops/qsa.md)
   - [`neuron/ops/hyperconnection.md`](../neuron/ops/hyperconnection.md)
