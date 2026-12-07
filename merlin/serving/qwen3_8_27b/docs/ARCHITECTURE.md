# Qwen3.8-27B Trainium2 Architecture

## Package Layout

```text
merlin/serving/qwen3_8_27b/
├── server.py         # Multi-rank launcher spawning 4 TP workers on 1x trn2.3xlarge
├── main.py           # Continuous batching scheduler, pipelined decode, HTTP server entry
├── api.py            # OpenAI-compatible aiohttp HTTP endpoints (/v1/completions, /health)
├── runtime.py        # TorchNeuron compilation helpers, NEFF caching, distributed primitives
├── model.py          # 64-layer hybrid Qwen3.8-27B TP=4 engine (16 groups x [3 GDN + 1 FullAttn])
├── layers.py         # Pure-PyTorch GDN chunk/recurrent rules, RMSNorm, gated RMSNorm, RoPE, MLP
├── nki_gdn.py        # Single-pass LNC=2 NKI GDN decode recurrence (+ CPU emulation)
├── nki_attn.py       # Single-pass LNC=2 NKI decode attention (+ CPU emulation)
├── nki_gemm.py       # Stationary-activation LNC=2 NKI prefill GEMM (+ CPU emulation)
├── bench/results/    # Validated Merlin leaderboard scorecard
└── tests/            # SDK-free Tier-1 CPU unit tests
```

## Key Trainium2 Design Decisions

1. **4-Layer Group Compilation:** Compiling each `[3× GDN + 1× FullAttn]` group with weights and states passed as arguments compiles once and executes 16 times per step with identical HLO across all 4 TP ranks.
2. **Bit-Identical NKI GDN Decode (`nki_gdn.py`):** Reads and updates each `[128, 128]` FP32 SSM state tile once in place on-chip, fusing the `q`/`k` conv transpose (`qk_fold`) and returning `rstd` directly for `gated_rmsnorm_rstd`.
3. **Partition-Packed NKI Decode Attention (`nki_attn.py`):** Packs 16 slots × 6 query heads (`96` partitions) per PSUM chunk over `[B+1, ctx, hd]` caches (slot `B` as trash slot) to stream each slot's K/V once.
4. **Stationary-Activation NKI Prefill GEMM (`nki_gemm.py`):** Keeps `x^T` resident in SBUF and streams weight column blocks across LNC=2, supporting in-place column ranges `(n0, n)` for split gate/up and down projections without copying weight slices.
