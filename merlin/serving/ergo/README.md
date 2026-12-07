# Amazon Ergo on Trainium2 (`merlin/serving/ergo`)

Self-contained serving engine, NKI kernels, FP8 KV cache + host tier, DSPARK speculative decoding, CPU reference, and tests for **Amazon Ergo** (`Amazon-FMR/Ergo`, 1.1T total / 55B active MoE, 64 layers, 48 local window-512 + 16 global layers, 256 routed experts top-8 + 1 shared) on a single `trn2.48xlarge` (16 Trainium2 chips / 64 LNC2 logical NeuronCores).

## Layout

| Path | Responsibility |
|---|---|
| `neuron/ops/` | NKI kernels: FP8 EP decode (`moe_ep_nki.py`), prefill (`moe_prefill_nki.py`), router, CP global decode/prefill attention, local fused attention, draft ring |
| `neuron/engine/` | `NeuronOps`, CP4 global attention (`cp_attn.py`), gated KV split (`stripes.py`), FP8 KV quant (`kvquant.py`), layouts, warm-up, runner, `cp_check` |
| `dspark/` | Single-request pipelined (`drafter.py`) and batched C32 (`batch_drafter.py`) DSPARK speculative decoding + scheduler |
| `service/` | OpenAI-compatible HTTP/SSE frontend (`frontend.py`), scheduler, paged/host KV cache (`kvcache.py`), pipelined `StepLoop`, worker, CPU stub |
| `sim/` | Calibrated `ErgoCostModel`, virtual-clock scheduler replay (`replay.py`), 1-core kernel bench & L1 exporter (`kernel_bench.py`), CPU BIRSim helper (`birsim.py`), ServingStudio profiles & baselines |
| `weights/` | MXFP4 → FP8 E4M3 expert converter, checkpoint loader, sharding, page-cache warming |
| `reference/` | CPU FP32/BF16 reference model, synthetic configs, golden oracle records |
| `tests/`, `neuron/tests/`, `dspark/tests/` | CPU unit, NKI simulator, and multi-rank CPU Gloo emulation tests |
| `tools/`, `scripts/`, `docker/` | Weight/HBM utilities, CPU/AgentX runners, and `ergo-dev:local` Dockerfile |
| `docs/` | [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`MODEL.md`](docs/MODEL.md), and [`KNOWN_DEAD_ENDS.md`](docs/KNOWN_DEAD_ENDS.md) |

## Running Tests (CPU-only, no Trainium required)

```bash
# Inside the ergo-dev:local Docker image (recommended; zero NeuronCores attached):
merlin/serving/ergo/scripts/cpu-tests.sh

# Or directly in a Python environment with PyTorch + test extras installed:
ERGO_CPU_SYNC_COLL=1 pytest -q -m "not device" merlin/serving/ergo
```

## Simulator & Single-Chip Workflows (No Full Node Required)

See [`docs/SIMULATOR_WORKFLOW.md`](../../../docs/SIMULATOR_WORKFLOW.md) for the complete CPU-only, single-chip (`trn2.3xlarge`), and full-node guide:

```bash
# Pure CPU: replay real Ergo Scheduler + BatchSpecScheduler on calibrated step costs (<1 s)
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini \
    --compare-cost decode_a_out_sync_bug=false

# Single Trainium2 chip (1 core): benchmark skewed MoE prefill + export ServingStudio L1 rows
python3 -m merlin.serving.ergo.sim.kernel_bench --op moe_prefill --backend device --skew real --export /tmp/moe.jsonl
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-medium --compare-bench /tmp/moe.jsonl

# Single Trainium2 chip (4 cores / 4 synthetic layers): real CP2 + FP8 KV + batched DSPARK service
ERGO_WEIGHTS=synth:4:0 python3 -m merlin.serving.ergo.service --profile TRN2_1CHIP --host 127.0.0.1 --port 8000
```

## Serving

```bash
# CPU stub server (no device):
python -m merlin.serving.ergo.service --profile STUB --host 127.0.0.1 --port 8000

# Trainium2 C32 / C1 profiles (inside container with model shards mounted):
python -m merlin.serving.ergo.service --profile C32 --host 0.0.0.0 --port 8000
python -m merlin.serving.ergo.service --profile C1  --host 0.0.0.0 --port 8000
```

## Open Workstreams

1. **C32 prefill throughput:** NKI local prefill for larger chunks, multi-layer prefill fusion, and higher effective SP packing.
2. **Multi-row decode block regions (`block=16`):** Minimal `neuronx-cc` collective buffer-clobbering repro for the Neuron toolchain team + shifted `[MoE k + attn k+1]` region path.
3. **Contiguous block host-KV store (`kvcache.py` + `neuron_ops.py`):** Replace per-page host copies to avoid spill/fill stalls on deep sessions.
4. **DSPARK `S=7–8` verify & adaptive `N`:** Wider verify blocks once multi-row decode regions are unblocked.

Before picking up a performance issue, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/KNOWN_DEAD_ENDS.md`](docs/KNOWN_DEAD_ENDS.md).
