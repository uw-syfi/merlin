# Merlin

**Merlin** is a comprehensive open-source infrastructure for **AWS Trainium** — spanning high-performance model serving, single-launch NKI megakernels, simulation-guided kernel development, and RL post-training. Built jointly by human engineers and autonomous [VibeSys](https://github.com/uw-syfi) agent teams, Merlin provides production-grade vertical stacks for frontier LLMs, speech models, robotics policies, and world models under one unified API, simulator, and evaluation framework.

## Highlights

- **Serving to Post-Training on Trainium:** End-to-end serving stacks (`merlin/serving/`), single-launch NKI megakernels, and an emerging RL post-training stack (`merlin/training/rl/`) sharing a clean OpenAI/SSE serving contract (`merlin/api/`), standardized scorecards (`merlin/bench/`), and virtual-clock simulation (`merlin/sim/`).
- **Hardware-Native NKI Performance:** Hand- and agent-crafted NKI kernels for FP8/MXFP4 MoE, GatedDeltaNet (GDN), KDA, DeepSeek Sparse Attention (DSA), context-parallel (CP) attention, speculative decoding (DSPARK & MTP), audio codecs, and DiT action models.
- **CPU-First & Single-Chip Contributor Workflow:** Develop and validate schedulers, KV caches, NKI simulator parity, and 1-chip-to-16-chip performance projections on CPU or a single `trn2.3xlarge` chip before running full `trn2.48xlarge` gates (see [`docs/SIMULATOR_WORKFLOW.md`](docs/SIMULATOR_WORKFLOW.md)).
- **Thin Shared Shell, Self-Contained Stacks:** Each model stack owns its NKI kernels, KV layouts, engine wiring, and tests with strict package isolation enforced in CI by [`scripts/check_boundaries.py`](scripts/check_boundaries.py) — avoiding premature cross-architecture abstraction.

![GLM-5.3-Flash: 16x Trn2 vs. 8x H100 / 8x H200 on 8k/1k and AgentX](docs/assets/glm5_flash_pareto.svg)

*GLM-5.3-Flash tokens per dollar vs. interactivity: 8k/1k at median interactivity (left), AgentX at P90 interactivity (right — 8P:8D prefill/decode disaggregation; C64: **56.8M tok/$**, **9,151 tok/s/chip** at **40.3 tok/s/user**, about level with 8x H200's best tokens per dollar (56.3M; one sample, 3% noise) but at lower interactivity (40.3 vs. 61.5 tok/s/user); C32: **39.7M tok/$**, **6,397 tok/s/chip** at **44.4 tok/s/user**, on a 900 s window against C64's 3,600 s and not re-measured since the fix in [#218](https://github.com/uw-syfi/merlin/pull/218)); 8x H100 / 8x H200 are SemiAnalysis InferenceX baselines.*

![AgentX: Qwen3.8-Flash-Next (left) and Amazon Ergo (right) — 16x Trn2 vs. H100 / H200 (GPU data: SemiAnalysis InferenceX)](docs/assets/agentx_pareto.svg)

*AgentX tokens per dollar vs. interactivity: Qwen3.8-Flash-Next at median interactivity (left — **160.9M tok/$**, **25,929 tok/s/chip** at **29.2 tok/s/user**) and Amazon Ergo at P90 interactivity (right); H100 / H200 are SemiAnalysis InferenceX baselines (Pareto-frontier points).*

---

## Model Support (AWS Trainium2)

Validated benchmark scorecards across all stacks are tracked in [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md).

### Large Language Models (Serving Stacks)

| Model | Architecture / Precision | Path | Key Features | Hardware | Validated Result |
|---|---|---|---|---|---|
| **Amazon Ergo** | 1.1T total / 55B active MoE (64L hybrid local+global, 6-bit E4M1 / FP8) | [`merlin/serving/ergo/`](merlin/serving/ergo/) | CP4 global attention, FP8 KV + windowed host slab (`ERGO_KV_SLAB v3`), `nkiv` local verify, DP-local adaptive batched/pipelined DSPARK, pipelined prefill MoE | `trn2.48xlarge` (16 chips) | **1,414.2 tok/s/chip** (1h C32 meas.), **~1,875 tok/s/chip** (`main` est.), **35.1 tok/s** P90 (C1) |
| **GLM-5.3-Flash** | MoE + KDA + DSA (45L + MTP, FP8) | [`merlin/serving/glm5_flash/`](merlin/serving/glm5_flash/) | Disaggregated 8P:8D P/D for AgentX C32 / C64 (one-program CP-8 decode sites, EASY-backfill decode admission), CP8 1M-context arena, pool-wide host-DRAM prefix tier, MTP `k=1/2/3`, NKI DSA/KDA/MoE/mHC kernels | `trn2.48xlarge` (16 chips) | **1,349 tok/s/chip** (8k/1k C128), **9,151 tok/s/chip** (**56.8M tok/$**, **40.3 tok/s** P90, AgentX C64 8P:8D), **6,397 tok/s/chip** (**39.7M tok/$**, **44.4 tok/s** P90, AgentX C32 8P:8D, before [#218](https://github.com/uw-syfi/merlin/pull/218)) |
| **Qwen3.8-Flash-Next** | 48L GDN + QSA + PLE + HC + 512-expert MoE (BF16 / FP8) | [`merlin/serving/qwen3_8_flash_next/`](merlin/serving/qwen3_8_flash_next/) | Disaggregated 8P:8D P/D (`T=4096` prefill, `B=24` `K=3` MTP decode), FP8 KV/indexer, BF16 GDN SSM, host-DRAM coded prefix tier + relink, NKI QSA + GDN + MoE kernels, native C++ PLE/trie/SHM ring | `trn2.48xlarge` (16 chips) | **25,929 tok/s/chip** (**160.9M tok/$**, AgentX C256, 8P:8D, FP8), **29.2 tok/s** median interactivity |
| **Qwen3.8-27B** | 64L GDN + FullAttn hybrid (BF16) | [`merlin/serving/qwen3_8_27b/`](merlin/serving/qwen3_8_27b/) | TP4, NKI GDN decode, NKI decode attention, NKI prefill GEMM, pipelined async decode | `trn2.3xlarge` (1 chip) | **860.7 tok/s** (C64 1k/1k, 4.4× over 37 rounds) |

### Speech & Audio Models

| Model | Task / Architecture | Path | Key Features | Hardware | Validated Result |
|---|---|---|---|---|---|
| **Haru-4B** | Full-Duplex Speech-to-Speech (5.27B Qwen3.5 hybrid + VibeVoice, BF16) | [`merlin/serving/haru_4b/`](merlin/serving/haru_4b/) | WebSocket 24 kHz PCM + browser/CLI demo, NKI GDN + NKI GQA + NKI Codec, DP4 / Pipe 3+1 | `trn2.3xlarge` (1 chip) | **38.1 ms** C1 p50, **192 RT S2S** sessions (`130.3 ms` DP4 / `128.3 ms` 3+1 pipe), **320 RT LM** |
| **Qwen3-TTS 1.7B** | Streaming Text-to-Speech (BF16) | [`merlin/serving/qwen3_tts/`](merlin/serving/qwen3_tts/) | 3 LM + 1 NKI Codec pipeline, `<200 ms` time-to-first-audio, unquantized checkpoint | `trn2.3xlarge` (1 chip) | **26.54 req/s** VoxServe goodput |
| **CSM-1B** | Text-to-Speech (BF16) | [`merlin/serving/csm_1b/`](merlin/serving/csm_1b/) | Single-launch NKI megakernel | 1 NeuronCore | **26.577 ms** p50 (**1.34×** vs. baseline) |

### Robotics & World Models

| Model | Task / Architecture | Path | Key Features | Hardware | Validated Result |
|---|---|---|---|---|---|
| **FLUX 3 Action (DROID)** | World Action Model (7B DiT, BF16) | [`merlin/serving/flux3_action/`](merlin/serving/flux3_action/) | OpenPI / RoboLab WebSocket server, VAE + text cache, single-launch NKI megakernel with `FLUX3_TP=4` | 1 NeuronCore / `trn2.3xlarge` | **755 ms** e2e p50 (`TP=4`), **2.03 s** e2e p50 (`TP=1`; DiT **5.60×** vs. baseline) |
| **Cosmos3-Nano** | Omnimodal World Model (16B MoT AR + diffusion, BF16) | [`merlin/serving/cosmos3_nano/`](merlin/serving/cosmos3_nano/) | `TP=4` backbone with prompt K/V reuse across denoising steps, diffusers host pipeline (bring-up) | `trn2.3xlarge` | T2I 256p 35-step denoise **2.72 s**, Reasoner decode **11.5 ms/token** (C1) |
| **pi0.5** | Vision-Language-Action Policy (VLA, BF16) | [`merlin/serving/pi05/`](merlin/serving/pi05/) | Single-launch NKI megakernel | 1 NeuronCore | **27.074 ms** p50 (**1.42×** vs. baseline) |
| **Waypoint-1.5-1B** | World Model (BF16) | [`merlin/serving/waypoint1_5_1b/`](merlin/serving/waypoint1_5_1b/) | Single-launch NKI megakernel | 1 NeuronCore | **612.899 ms** p50 |

### Single-Launch NKI Megakernels

Standalone single-launch Trainium2 NKI megakernels spanning dense/MoE/quantized LLMs, speech, robotics, and world models:

| Model | Category / Precision | Megakernel Path | Hardware | Trainium2 p50 | Speedup vs. Baseline |
|---|---|---|---|---:|---:|
| **Qwen3-0.6B** | Dense LLM (BF16) | [`merlin/serving/qwen3_0_6b/megakernel/`](merlin/serving/qwen3_0_6b/megakernel/) | 1× Trn2 (`TP=4`) | **2.970 ms** | **1.54×** |
| **Qwen3-30B-A3B** | MoE LLM (BF16) | [`merlin/serving/qwen3_30b_a3b/megakernel/`](merlin/serving/qwen3_30b_a3b/megakernel/) | 1× Trn2 (`TP=4`) | **16.183 ms** | **2.03×** |
| **Gemma 3 4B (W8)** | Quantized LLM (INT8) | [`merlin/serving/gemma3_4b/megakernel/w8/`](merlin/serving/gemma3_4b/megakernel/w8/) | 1× Trn2 (`TP=4`) | **9.058 ms** | **1.43×** |
| **Gemma 3 4B (W4)** | Quantized LLM (INT4) | [`merlin/serving/gemma3_4b/megakernel/w4/`](merlin/serving/gemma3_4b/megakernel/w4/) | 1× Trn2 (`TP=4`) | **6.449 ms** | **2.42×** |
| **CSM-1B** | Speech / TTS (BF16) | [`merlin/serving/csm_1b/megakernel/`](merlin/serving/csm_1b/megakernel/) | 1 NeuronCore | **26.577 ms** | **1.34×** |
| **pi0.5** | Robotics VLA (BF16) | [`merlin/serving/pi05/megakernel/`](merlin/serving/pi05/megakernel/) | 1 NeuronCore | **27.074 ms** | **1.42×** |
| **FLUX 3 Action (DROID)** | Robotics World Action (7B DiT, BF16) | [`merlin/serving/flux3_action/megakernel/`](merlin/serving/flux3_action/megakernel/) | 1 NeuronCore / `TP=4` | **1,748.8 ms** DiT (`755 ms` e2e `TP=4`) | **5.60×** |
| **Waypoint-1.5-1B** | World Model (BF16) | [`merlin/serving/waypoint1_5_1b/megakernel/`](merlin/serving/waypoint1_5_1b/megakernel/) | 1 NeuronCore | **612.899 ms** | 0.77× |

---

## Roadmap

- **AWS Trainium3 Support:** Port and tune NKI kernels, parallel layouts, FP8/MXFP4 TensorEngine pipelines, and serving/training engines for next-generation Trainium3 hardware.
- **RL Post-Training on Trainium ([`merlin/training/rl/`](merlin/training/rl/)):** Build out end-to-end reinforcement learning post-training (GRPO/PPO policy updates, high-throughput rollout generation talking to serving stacks over `merlin.api`, fast rollout↔learner weight synchronization, fused NKI loss/log-prob kernels, and rollout/learner overlap simulation).
- **Broader Model Support:** Expand coverage across frontier open-weight LLMs (large MoEs, hybrid linear/sparse attention), multimodal vision-language models, real-time speech/audio systems, robotics VLA policies, and world models.
- **Continuous Performance & Kernel Optimization:** Push Trainium throughput and interactivity past GPU Pareto frontiers on long-context and agentic workloads (e.g., AgentX) via native MXFP4/FP8 MoE kernels, sparse long-context attention, multi-layer pipelined decode/prefill blocks, speculative decoding (DSPARK & MTP), and simulator-guided kernel tuning.

---

## Architecture & Repository Map

Hardware bring-up moves fastest when model-specific NKI kernels, KV cache layouts, schedulers, and megakernels are **not** prematurely coupled across dissimilar architectures. Merlin keeps a thin shared shell (`merlin/{api,bench,runtime,sim}/`) and isolates each model serving or training stack as a self-contained vertical package (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

| Path | Description |
|---|---|
| [`merlin/api/`](merlin/api/) | Model-agnostic OpenAI/SSE schemas & `ServingBackend` protocol |
| [`merlin/bench/`](merlin/bench/) | Standardized benchmark `Scorecard` schema & leaderboard generator |
| [`merlin/runtime/`](merlin/runtime/) | Shared Neuron / CPU-emulation environment helpers |
| [`merlin/sim/`](merlin/sim/) | Shared pure-Python simulator contract (`KernelRow`, `StepCostModel`, `VirtualClock`, ServingStudio bridge, Trainium fabric baselines) |
| [`merlin/serving/<model>/`](merlin/serving/) | Self-contained model serving stacks and Trainium NKI megakernels |
| [`merlin/training/rl/`](merlin/training/rl/) | RL post-training workspace (rollouts, learner weight sync, policy updates) |
| [`.vibesys/tasks/`](.vibesys/tasks/) | Reproducible VibeSys device-job contracts & evaluators |
| [`docs/SIMULATOR_WORKFLOW.md`](docs/SIMULATOR_WORKFLOW.md) | CPU-only, single-chip (`trn2.3xlarge`), and full-node contributor workflows |
| [`docs/TRN2_PITFALLS.md`](docs/TRN2_PITFALLS.md) | Shared `neuronx-cc` / Trainium2 lessons across all stacks |
| [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) | Validated benchmark scorecards across stacks |

---

## Quickstart (CPU-Only — No Trainium Hardware Required)

Most Merlin development (schedulers, KV stores, NKI simulator parity tests, virtual-clock replays, and multi-rank CPU Gloo emulation) runs on any Linux/macOS CPU machine:

```bash
pip install -e ".[dev,api]"

# 1. Verify package isolation boundaries
python3 scripts/check_boundaries.py

# 2. Run pure-Python shared shell + simulator contract tests
pytest -q merlin/api merlin/bench merlin/sim

# 3. Run CPU scheduler-in-the-loop replay for Ergo or GLM-5.3-Flash (<1 s, pure Python)
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini
python3 -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-mini

# 4. Run Ergo CPU + NKI simulator tests (requires PyTorch + ergo-dev image or .[ergo] + torch)
merlin/serving/ergo/scripts/cpu-tests.sh
```

---

## Contributing

All changes to `main` go through Pull Requests (direct pushes to `main` are protected). See [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Issues are organized by:

- **Area:** `area:ergo`, `area:glm`, `area:multimodal`, `area:megakernel`, `area:shared`
- **Type:** `type:nki-kernel`, `type:perf`, `type:kv-cache`, `type:spec-decode`, `type:runtime`
- **Hardware / Priority:** `hw:trn2`, `hw-req:cpu-only`, `hw-req:1-chip`, `hw-req:full-node`, `priority:high` (see [`docs/SIMULATOR_WORKFLOW.md`](docs/SIMULATOR_WORKFLOW.md))

---

## Acknowledgements

Merlin builds on the **AWS Trainium & Neuron ecosystem** and autonomous agent-driven systems engineering:

- **AWS Neuron Ecosystem:** [NKI (Neuron Kernel Interface)](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html), [TorchNeuron (`torch-neuronx`)](https://github.com/aws-neuron/torch-neuronx), and [NKI Library (`nki-lib`)](https://github.com/aws-neuron/nki-library) — providing the compiler, kernel programming interface, runtime, and optimized kernel building blocks across all Trainium stacks.
- **[VibeSys](https://github.com/uw-syfi):** The autonomous agent framework powering kernel authoring, model bring-ups, simulator calibration, and multi-round performance optimization throughout Merlin.
- **AWS Compute Credits:** We gratefully thank **Amazon Web Services (AWS)** for generous Trainium compute credits that make our open-source hardware bring-ups, benchmarks, and evaluations possible.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
