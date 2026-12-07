# Merlin

**Merlin** is a public monorepo for high-performance **AWS Trainium2 / NKI** model bring-ups — spanning LLM serving, multimodal serving, RL post-training, and single-launch NKI megakernels — developed by human contributors and autonomous [VibeSys](https://github.com/uw-syfi) agent teams under one shared API and evaluation harness.

## Model Support Table (AWS Trainium2)

| Model | Modality / Arch | Path | Serving Stack | NKI Megakernel | Hardware | Validated Result |
|---|---|---|---|---|---|---|
| **Amazon Ergo** | LLM (1.1T / 55B MoE, FP8) | [`merlin/serving/ergo/`](merlin/serving/ergo/) | Yes (CP4, FP8 KV, DSPARK) | — | `trn2.48xlarge` | **489.9 tok/s/chip** (C32), **35.1 tok/s** P90 (C1) |
| **GLM-5.3-Flash** | LLM (MoE + KDA + DSA, FP8) | [`merlin/serving/glm5_flash/`](merlin/serving/glm5_flash/) | Yes (CP8 1M, MTP, Host KV) | — | `trn2.48xlarge` | **456.1 tok/s/chip** (8k1k C64), AgentX C32/C1 |
| **Qwen3.8-Flash-Next** | LLM (48L GDN + QSA + PLE + HC + MoE, BF16) | [`merlin/serving/qwen3_8_flash_next/`](merlin/serving/qwen3_8_flash_next/) | Yes (DP8/TP4 + MTP-1, NKI MoE routing & decode) | — | `trn2.48xlarge` | **1,245.1 tok/s** total (**77.8 tok/s/chip**, 3.1x over 12 rounds) |
| **Qwen3.8-27B** | LLM (64L GDN + FullAttn hybrid, BF16) | [`merlin/serving/qwen3_8_27b/`](merlin/serving/qwen3_8_27b/) | Yes (TP4, NKI GDN + NKI Attn + NKI prefill GEMM) | — | 1x Trn2 (`trn2.3xlarge`) | **860.7 tok/s** (C64 1k/1k, 4.4x over 37 rounds) |
| **Qwen3-TTS 1.7B** | Streaming TTS | [`merlin/serving/qwen3_tts/`](merlin/serving/qwen3_tts/) | Yes (3 LM + 1 NKI Codec) | — | 1x Trn2 (`trn2.3xlarge`) | **26.54 req/s** VoxServe goodput |
| **Haru-4B** | Full-Duplex S2S (5.27B Qwen3.5 hybrid + VibeVoice, BF16) | [`merlin/serving/haru_4b/`](merlin/serving/haru_4b/) | Yes (WS 24 kHz PCM + browser/CLI demo, NKI GDN + NKI GQA + NKI Codec, DP4 / Pipe 3+1) | — | 1x Trn2 (`trn2.3xlarge`) | **38.1 ms** C1 p50, **192 RT S2S** (DP4 @ `130.3 ms`, zero pipeline latency / 3+1 pipe @ `128.3 ms`), **320 RT LM** (`128.9 ms`, KV OOM @ 352) |
| **Qwen3-0.6B** | Dense LLM (BF16) | [`merlin/serving/qwen3_0_6b/`](merlin/serving/qwen3_0_6b/) | — | Yes ([`megakernel/`](merlin/serving/qwen3_0_6b/megakernel/)) | 1x Trn2 (TP=4) | **2.970 ms** p50 (1.54x vs baseline) |
| **Qwen3-30B-A3B** | MoE LLM (BF16) | [`merlin/serving/qwen3_30b_a3b/`](merlin/serving/qwen3_30b_a3b/) | — | Yes ([`megakernel/`](merlin/serving/qwen3_30b_a3b/megakernel/)) | 1x Trn2 (TP=4) | **16.183 ms** p50 (2.03x vs baseline) |
| **Gemma 3 4B (W8 / W4)** | Quantized LLM (INT8 / INT4) | [`merlin/serving/gemma3_4b/`](merlin/serving/gemma3_4b/) | — | Yes ([`w8/`](merlin/serving/gemma3_4b/megakernel/w8/), [`w4/`](merlin/serving/gemma3_4b/megakernel/w4/)) | 1x Trn2 (TP=4) | **9.058 ms** (1.43x) / **6.449 ms** (2.42x) |
| **CSM-1B** | TTS (BF16) | [`merlin/serving/csm_1b/`](merlin/serving/csm_1b/) | — | Yes ([`megakernel/`](merlin/serving/csm_1b/megakernel/)) | 1 NeuronCore | **26.577 ms** p50 (1.34x vs baseline) |
| **pi0.5** | VLA (BF16) | [`merlin/serving/pi05/`](merlin/serving/pi05/) | — | Yes ([`megakernel/`](merlin/serving/pi05/megakernel/)) | 1 NeuronCore | **27.074 ms** p50 (1.42x vs baseline) |
| **FLUX 3 Action (DROID)** | World Action Model (7B DiT, BF16) | [`merlin/serving/flux3_action/`](merlin/serving/flux3_action/) | Yes (OpenPI/RoboLab websocket, VAE + text cache, 1 replica/core) | Yes ([`megakernel/`](merlin/serving/flux3_action/megakernel/)) | 1 NeuronCore / `trn2.3xlarge` | **2.03 s** e2e p50 per action chunk (DiT step 1748.8 ms, 5.60x vs baseline) |
| **Waypoint-1.5-1B** | World Model (BF16) | [`merlin/serving/waypoint1_5_1b/`](merlin/serving/waypoint1_5_1b/) | — | Yes ([`megakernel/`](merlin/serving/waypoint1_5_1b/megakernel/)) | 1 NeuronCore | **612.899 ms** p50 (0.77x vs baseline) |

## Design Philosophy: Thin Shared Shell, Self-Contained Stacks

Hardware bring-up moves fastest when model-specific NKI kernels, KV cache layouts, schedulers, and megakernels are **not** prematurely abstracted across dissimilar architectures.

- **`merlin/{api,bench,runtime,sim}/`** holds *only* genuinely model-agnostic pieces: the OpenAI-compatible serving contract (`ServingBackend`), standardized benchmark scorecards, minimal Neuron/CPU-emulation plumbing, and the shared simulator / ServingStudio L1 contract (`merlin.sim`).
- **`merlin/serving/<model>/`** and **`merlin/training/<workload>/`** are **self-contained vertical stacks** (each model owns its NKI kernels, engine, KV cache, and/or `megakernel/` subdir). Sibling stacks never import from one another (enforced in CI by [`scripts/check_boundaries.py`](scripts/check_boundaries.py)). Copy-and-adapt is preferred over premature cross-model coupling.
- **`.vibesys/tasks/`** holds reproducible VibeSys task contracts and evaluators at the repo root.

## Repository Map

| Path | Description |
|---|---|
| [`merlin/api/`](merlin/api/) | Model-agnostic OpenAI/SSE schemas & `ServingBackend` protocol |
| [`merlin/bench/`](merlin/bench/) | Standardized benchmark `Scorecard` schema & leaderboard generator |
| [`merlin/runtime/`](merlin/runtime/) | Shared Neuron / CPU-emulation environment helpers |
| [`merlin/sim/`](merlin/sim/) | Shared pure-Python simulator contract (`KernelRow`, `StepCostModel`, `VirtualClock`, ServingStudio bridge, Trn2 fabric baselines) |
| [`merlin/serving/<model>/`](merlin/serving/) | Self-contained model serving stacks and Trainium2 NKI megakernels |
| [`merlin/training/rl/`](merlin/training/rl/) | RL post-training (rollouts, learner weight sync, policy updates) |
| [`.vibesys/tasks/`](.vibesys/tasks/) | VibeSys device-job contracts & evaluators |
| [`docs/SIMULATOR_WORKFLOW.md`](docs/SIMULATOR_WORKFLOW.md) | CPU-only, single-chip (`trn2.3xlarge`), and full-node contributor workflows |
| [`docs/TRN2_PITFALLS.md`](docs/TRN2_PITFALLS.md) | Shared `neuronx-cc` / Trainium2 lessons across all projects |
| [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) | Validated benchmark scorecards across stacks |

## Quickstart (CPU-only — no Trainium2 required)

Most Merlin issues (schedulers, KV stores, NKI simulator tests, and multi-rank CPU Gloo emulation) can be developed and tested on any Linux/macOS CPU machine:

```bash
pip install -e ".[dev,api]"

# 1. Verify package isolation boundaries
python3 scripts/check_boundaries.py

# 2. Run pure-Python shared shell + simulator contract tests
pytest -q merlin/api merlin/bench merlin/sim

# 3. Run CPU scheduler-in-the-loop replay for Ergo (virtual clock, <1 s, no PyTorch needed)
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini

# 4. Run Ergo CPU + NKI simulator tests (requires PyTorch + ergo-dev image or .[ergo] + torch)
merlin/serving/ergo/scripts/cpu-tests.sh
```

## Contributing & Parallel Issues

All changes to `main` go through Pull Requests (direct pushes to `main` are blocked by repository ruleset). See [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Issues are tagged by:
- **Area:** `area:ergo`, `area:glm`, `area:multimodal`, `area:megakernel`, `area:shared`
- **Type:** `type:nki-kernel`, `type:perf`, `type:kv-cache`, `type:spec-decode`, `type:runtime`
- **Hardware / Priority:** `hw:trn2`, `hw-req:cpu-only`, `hw-req:1-chip`, `hw-req:full-node`, `priority:high` (see [`docs/SIMULATOR_WORKFLOW.md`](docs/SIMULATOR_WORKFLOW.md))

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
