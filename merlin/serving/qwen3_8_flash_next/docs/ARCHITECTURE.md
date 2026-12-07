# Qwen3.8-Flash-Next Trainium2 Architecture

## Package Layout

```text
merlin/serving/qwen3_8_flash_next/
├── reference/        # Pure-PyTorch FP32 reference model, ops (GDN/QSA/MoE/PLE/HC/RoPE/MTP) & tests
├── neuron/
│   ├── runtime.py    # libtorch-neuronx-lite native backend
│   ├── ops/          # GDN, QSA, MoE (+ moe_active_nki.py), PLE, HyperConnection, LM head + op docs
│   ├── engine/       # 48-layer DP/TP/EP engine, block-table KV cache, MTP, balanced moe_placement.json
│   ├── sim_l1/       # L1 kernel benchmark harnesses for ServingStudio calibration
│   ├── bench/        # Operator microbenchmarks and probes
│   └── tests/        # Operator parity tests vs FP32 reference
├── service/          # Live HTTP frontend, scheduler, DP/TP/EP profiles (A/B), supervisor & CPU tests
└── bench/results/    # Validated Merlin leaderboard scorecard
```

## Parallelism Profiles (`trn2.48xlarge`, 64 LNC=2 cores)

- **Profile A (`DP8/TP4`, MTP `k=1`):** 8 attention DP groups × 4 TP ranks, EP over 32 cores per replica (2 replicas on 64 cores), 64 concurrent 8k/1k requests (`403.7 → 1,245.1 tok/s`).
- **Profile B (`DP4/TP8`, no MTP):** 4 attention DP groups × 8 TP ranks, 128 requests arriving over 8 s.
