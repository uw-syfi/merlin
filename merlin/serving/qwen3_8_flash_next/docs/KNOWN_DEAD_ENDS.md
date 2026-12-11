# Known Dead Ends & Lessons (`merlin/serving/qwen3_8_flash_next`)

Verified lessons from the 12-round ServingStudio → VibeSys campaign on `trn2.48xlarge`:

1. **Bit-identical gate on scatter-free decode affinities (Round 5 → Round 6):**
   - Eliminating scatter in decode MoE affinities changed floating-point reduction order on 8 of 28 seam cases (causing Round 5 to be rejected under a strict bit-identical gate), while remaining well within BF16 operator tolerance against FP32 reference (accepted in Round 6: `893.2 → 1,057.0 tok/s`, `-6%` TPOT).
2. **Profile A throughput variance from MTP acceptance tail:**
   - Profile A end-to-end throughput varies by ~±8% across identical runs depending on MTP draft acceptance on the final straggler requests; use per-phase latency (`TTFT`, `TPOT`) alongside matched A/B throughput to decide optimizations.
3. **Step-output parity across processes is not available from the profile-A random-weight step harness:**
   - Two processes of the same default config give prefill hidden states with rel diff ~1.3 (QSA round 9); compare kernels at region level on fixed inputs (`tests/test_qsa_masked_device.py`) and use the step harness for timing only.
4. **Top-k tie order is unspecified on device:** the NKI rotational top-k (and `torch.topk`) keep an arbitrary member of an exact non-zero fp32 tie at the top-512 boundary (2 of 512 rows differed from the reference's stable sort on crafted ties); the round-9 radix mask keeps the lower group, as the reference does.
5. **Decode misc levers at profile A (B4 x L2, TP4, one LNC2 core, interleaved device A/B; Dec 2026):**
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
6. **See operator-specific design notes and dead ends in:**
   - [`neuron/ops/gdn.md`](../neuron/ops/gdn.md)
   - [`neuron/ops/moe.md`](../neuron/ops/moe.md)
   - [`neuron/ops/qsa.md`](../neuron/ops/qsa.md)
