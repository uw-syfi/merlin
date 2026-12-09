# Merlin

**Merlin** is a comprehensive open-source infrastructure for **AWS Trainium** — spanning high-performance model serving, single-launch NKI megakernels, simulation-guided kernel development, and RL post-training. Built jointly by human engineers and autonomous [VibeSys](https://github.com/uw-syfi) agent teams, Merlin provides production-grade vertical stacks for frontier LLMs, speech models, robotics policies, and world models under one unified API, simulator, and evaluation framework.

## Highlights

- **Serving to Post-Training on Trainium:** End-to-end serving stacks (`merlin/serving/`), single-launch NKI megakernels, and an emerging RL post-training stack (`merlin/training/rl/`) sharing a clean OpenAI/SSE serving contract (`merlin/api/`), standardized scorecards (`merlin/bench/`), and virtual-clock simulation (`merlin/sim/`).
- **Hardware-Native NKI Performance:** Hand- and agent-crafted NKI kernels for FP8/MXFP4 MoE, GatedDeltaNet (GDN), KDA, DeepSeek Sparse Attention (DSA), context-parallel (CP) attention, speculative decoding (DSPARK & MTP), audio codecs, and DiT action models.
- **CPU-First & Single-Chip Contributor Workflow:** Develop and validate schedulers, KV caches, NKI simulator parity, and 1-chip-to-16-chip performance projections on CPU or a single `trn2.3xlarge` chip before running full `trn2.48xlarge` gates (see [`docs/SIMULATOR_WORKFLOW.md`](docs/SIMULATOR_WORKFLOW.md)).
- **Thin Shared Shell, Self-Contained Stacks:** Each model stack owns its NKI kernels, KV layouts, engine wiring, and tests with strict package isolation enforced in CI by [`scripts/check_boundaries.py`](scripts/check_boundaries.py) — avoiding premature cross-architecture abstraction.

---

## Model Support (AWS Trainium2)

Validated benchmark scorecards across all stacks are tracked in [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md).

### Large Language Models (Serving Stacks)

| Model | Architecture / Precision | Path | Key Features | Hardware | Validated Result |
|---|---|---|---|---|---|
| **Amazon Ergo** | 1.1T total / 55B active MoE (64L hybrid local+global, 6-bit E4M1 / FP8) | [`merlin/serving/ergo/`](merlin/serving/ergo/) | CP4 global attention, FP8 KV + windowed host slab (`ERGO_KV_SLAB v3`), `nkiv` local verify, DP-local adaptive batched/pipelined DSPARK, pipelined prefill MoE | `trn2.48xlarge` (16 chips) | **1,414.2 tok/s/chip** (1h C32 meas.), **~1,875 tok/s/chip** (`main` est.), **35.1 tok/s** P90 (C1) |
| **GLM-5.3-Flash** | MoE + KDA + DSA (45L + MTP, FP8) | [`merlin/serving/glm5_flash/`](merlin/serving/glm5_flash/) | CP8 1M-context arena, host-DRAM prefix tier, MTP `k=1/3`, NKI DSA/KDA/MoE/mHC kernels | `trn2.48xlarge` (16 chips) | **456.1 tok/s/chip** (8k/1k C64), AgentX 1M C32/C1 |
| **Qwen3.8-Flash-Next** | 48L GDN + QSA + PLE + HC + 512-expert MoE (BF16) | [`merlin/serving/qwen3_8_flash_next/`](merlin/serving/qwen3_8_flash_next/) | DP8/TP4 + MTP-1, NKI MoE routing & active-expert decode, exact masked-dense QSA prefill | `trn2.48xlarge` (16 chips) | **1,245.1 tok/s** total (**77.8 tok/s/chip**, 3.1× over 12 rounds) |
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

## AgentX Performance: Amazon Ergo (16× Trainium2 vs. 8× H200)

Comparison of **Amazon Ergo** (`1.1T / 55B` MoE) on AgentX (`semianalysis_cc_traces_weka_062126`) for **16× AWS Trainium2 (`trn2.48xlarge`)** vs. **8× NVIDIA H200 (`p5e.48xlarge`, vLLM Marlin MXFP4 + Ergo-dspark, FP8 KV, `k=8`)**, plotting **P90 interactivity (`tok/s/user`)** against **total tokens per dollar (`M tok / $`)** using the SemiAnalysis InferenceX TCO cost basis (**`$0.58/chip-hr`** Trn2 vs. **`$1.22/chip-hr`** H200, i.e., `47.5%` per-chip cost parity; `Tokens/$ = tok/s/chip × 3,600 ÷ $/chip-hr`):

![Amazon Ergo AgentX Pareto Curve: 16x Trainium2 vs. 8x H200](docs/assets/ergo_agentx_pareto.svg)

| System & Concurrency | P90 / Median Interactivity (`tok/s/user`) | Throughput (`tok/s/chip`) | Total `M tok / $` *(TCO)* | vs. H200 `tok / $` | Notes |
|---|---:|---:|---:|---:|---|
| **8× H200 — C32** *(vLLM MXFP4, FP8 KV)* | **50.1** / 73.6 | 8,551.7 | **25.23 M** | 100% | Short-window eval (194 reqs) |
| **8× H200 — C1** *(vLLM MXFP4, FP8 KV)* | **111.6** / 183.5 | 4,157.7 | **12.27 M** | 100% | Short-window eval (24 reqs) |
| **16× Trn2 — C32 (`main` est.)** | **~4.1** *(3.8–4.5)* / ~6.5 | **~1,875** *(1,700–1,950)* | **11.64 M** *(10.6–12.1 M)* | **46%** | `j1048`-calibrated (`×0.917` refit) with merged `#98` slab v3, `#102` pipelined prefill MoE, `#108` `pg=16` |
| **16× Trn2 — C1 (`main` est., 900 s / single-stream)** | **~35.5** / ~47.5 | **~760** | **4.72 M** | **38%** | `j462` (`35.1` P90, `734/chip`) + `#102` prefill MoE |
| *16× Trn2 — C32 measured (`j1048`, 1 h)* | *2.6 / 5.4* | *1,414.2* | *8.78 M* | *35%* | *Pre-`#98/#102/#108` (~900 s slab v2 LIFO paging overhead)* |
| *16× Trn2 — C1 measured (`j1049`, 1 h full)* | *11.5 / 46.7* | *391.9* | *2.43 M* | *20%* | *Concurrent subagent fan-out (56% plain decode; first 900 s: `33.7` P90); fix tracked in `#103`* |

> **Methodology & next levers:** Under AWS Capacity Block list rates (`~$2.235/chip-hr` Trn2 vs. `~$5.97/GPU-hr` H200 = `37.4%`), Trn2's relative `tok/$` rises by another `1.27×` (to `~59%` of H200 at C32). Remaining open levers to push C32 past `~2,200–2,350 tok/s/chip` (`~13.7–14.6 M tok/$`) and restore full-hour C1 P90 to `~32–36 tok/s/user` are tracked in [#103](https://github.com/uw-syfi/merlin/issues/103), [#104](https://github.com/uw-syfi/merlin/issues/104), and [#105](https://github.com/uw-syfi/merlin/issues/105). Regenerate the figure with `python3 scripts/render_ergo_pareto.py`.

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
