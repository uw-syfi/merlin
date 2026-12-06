# GLM-5.3-Flash (`merlin/serving/glm5_flash`)

Self-contained AWS Trainium2 (`trn2.48xlarge`) serving stack for **GLM-5.3-Flash** (FP8), unified from the best VibeSys campaign results in [`vibesys-playground/glm5.3-flash-trn2`](https://github.com/vibesys-playground/glm5.3-flash-trn2) (`vibesys/result/glm-agentx-uc-c32` and `vibesys/result/glm-agentx-c1-p90`).

## Architecture & Key Optimizations

- **Parallelism:** 2 replicas x 32 logical NeuronCores (LNC=2), `tp=8` attention data-parallel (`dp=4` groups of 2 chips), expert/tensor-parallel MoE over all 32 ranks with deterministic expert placement (`neuron/ops/moe_placement.json`) and FP32 cross-rank partial sums.
- **Custom NKI Kernels (`neuron/ops/`):**
  - **MoE:** routed-row FP8 block-scaled decode kernel (`moe_fp8_nki.py`) and FP8 grouped-GEMM prefill kernel (`moe_fp8_prefill_nki.py`, zero BF16 weight copy, zero `vllm_neuron` import).
  - **KDA (34 layers):** fused decode kernel from layer input to FP32 `o_proj` partials (`kda_decode_fused_nki.py`) and NKI prefill kernel (`kda_prefill_nki.py`).
  - **DSA (11 layers, MLA + indexer):** NKI decode front (`dsa_front_nki.py`), sparse decode attention (`dsa_decode_nki.py`), long-context prefill (`dsa_prefill_nki.py`, `dsa_prefill_long_nki.py`), and CP-8 local/merge index selection (`dsa_cp_select_nki.py`).
  - **mHC:** fused `hc_pre_norm` / `hc_post_pre_norm` kernels (`mhc_nki.py`, `mhc_prefill_nki.py`).
- **MTP Speculative Decoding (`neuron/engine/spec.py`):** k=1 / k=3 verify blocks with pipelined launches and solo-block row elision (`spec_solo`) for C1 profiles.
- **AgentX Long-Context Serving (`service/`):**
  - CP-8 striped DSA token arena supporting up to 1M context (`AGENTX_UC_C32`, `AGENTX_UC_C1`).
  - Page-aligned KDA snapshot prefix cache (`prefix_cache.py`) with a **host-DRAM spill tier** (`host_tier_gb`) for high-concurrency reuse.
  - **Cross-group prefill coalescing** (`coalesce=(G, H)`) for throughput profiles (`AGENTX_C22`, `AGENTX_UC_C32`) and **decode priority with a deferral cap** (`decode_priority`) for low-latency C1 profiles (`AGENTX_C1`).

## Layout

```text
merlin/serving/glm5_flash/
├── reference/         # FP32 CPU reference model, ops, and checkpoint loader
├── neuron/
│   ├── DESIGN.md      # Engine layout, numerics, and op module contract
│   ├── NOTES.md       # Trainium2 / neuronx-cc / NKI compiler notes
│   ├── runtime.py     # TorchNeuron lite compilation and collectives
│   ├── ops/           # KDA, DSA, MoE, and mHC Torch + NKI kernels
│   ├── engine/        # Multi-rank engine, decode blocks, MTP spec, pipelining
│   └── tests/         # Op parity, NKI simulator, and device tests
├── service/           # HTTP frontend, scheduler, prefix cache, worker, selftest, CPU stub
└── tests/             # CPU unit tests (scheduler, prefix cache, coalescing, CP, spec)
```

## Quickstart

### CPU-only unit tests (no Trainium2 hardware or checkpoint required)

```bash
pytest -q merlin/serving/glm5_flash/tests
```

### Serving on `trn2.48xlarge`

```bash
python -m merlin.serving.glm5_flash.service \
  --profile AGENTX_UC_C32 \
  --host 0.0.0.0 --port 8000
```

See [`neuron/DESIGN.md`](neuron/DESIGN.md) for the full op and cache layout contract.
