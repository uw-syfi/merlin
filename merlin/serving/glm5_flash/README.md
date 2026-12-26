# GLM-5.3-Flash (`merlin/serving/glm5_flash`)

Self-contained AWS Trainium2 (`trn2.48xlarge`) serving stack for **GLM-5.3-Flash** (FP8), unified from the best VibeSys campaign results in [`vibesys-playground/glm5.3-flash-trn2`](https://github.com/vibesys-playground/glm5.3-flash-trn2) (`vibesys/result/glm-agentx-uc-c32` and `vibesys/result/glm-agentx-c1-p90`), with full simulator-native workflows for CPU-only and single-chip (`trn2.3xlarge`) contributors.

## Architecture & Key Optimizations

- **Parallelism:** 2 replicas x 32 logical NeuronCores (LNC=2), `tp=8` attention data-parallel (`dp=4` groups of 2 chips), expert/tensor-parallel MoE over all 32 ranks with deterministic expert placement (`neuron/ops/moe_placement.json`) and FP32 cross-rank partial sums.
- **Custom NKI Kernels (`neuron/ops/`):**
  - **MoE:** routed-row FP8 block-scaled decode kernel (`moe_fp8_nki.py`; `moe_fp8_m128_nki.py` above 64 gathered rows, and its item-local form `moe_fp8_loc_nki.py`, `Profile.moe_local`) and FP8 grouped-GEMM prefill kernel (`moe_fp8_prefill_nki.py`, zero BF16 weight copy, zero `vllm_neuron` import).
  - **KDA (34 layers):** fused decode kernel from layer input to FP32 `o_proj` partials (`kda_decode_fused_nki.py`) and NKI prefill kernel (`kda_prefill_nki.py`).
  - **DSA (11 layers, MLA + indexer):** NKI decode front (`dsa_front_nki.py`), sparse decode attention (`dsa_decode_nki.py`), long-context prefill (`dsa_prefill_nki.py`, `dsa_prefill_long_nki.py`), CP-8 local/merge index selection (`dsa_cp_select_nki.py`), and the whole multi-request CP-8 decode site as one NKI program with its TP all-gather inside (`dsa_cp_site_nki.py`, `dsa_cp_fuse` 3).
  - **mHC:** fused `hc_pre_norm` / `hc_post_pre_norm` kernels (`mhc_nki.py`, `mhc_prefill_nki.py`).
- **MTP Speculative Decoding (`neuron/engine/spec.py`):** k=1 / k=3 verify blocks with pipelined launches and solo-block row elision (`spec_solo`) for C1 profiles.
- **AgentX Long-Context Serving (`service/`):**
  - CP-8 striped DSA token arena supporting up to 1M context (`AGENTX_UC_C32`, `AGENTX_UC_C1`).
  - Page-aligned KDA snapshot prefix cache (`prefix_cache.py`) with a **host-DRAM spill tier** (`host_tier_gb`) for high-concurrency reuse.
  - **8P:8D prefill/decode disaggregation** for AgentX C32: `AGENTX_UC_C32` is two 32-core pools (`Profile.pd`).
    - `AGENTX_UC_C64` serves the same layout at `bench_concurrency` 64 on pools of its own at MTP k = 2, 8 decode seats per DP group (task `glm-agentx-uc-c64`); `AGENTX_UC_C64_K1` keeps k = 1 and 12 seats, `AGENTX_UC_C64_K3` k = 3 and 6 seats.
    - The prefill pool `AGENTX_UC_C32_PD_P` (chips 0-7) holds the prefix cache, with one pool-wide host tier (`host_pool_gb`).
    - The decode pool `AGENTX_UC_C32_PD_D` (chips 8-15) runs the 16- / 24-row MTP verify. It admits by EASY backfilling (`decode_admit`), fuses its CP decode sites at level 3 and serves the item-local M-96 MoE.
    - Each request's arena pages, indexer rings and KDA state move bit for bit between the pools through host shared memory: a threaded, fail-closed export and a streamed import (`pd_router.py`, `pd_sched.py`, `pd_xfer.py`, `pd_handoff.py`; start-up self-test codes 123-125).
    - `AGENTX_UC_C32_COLO` keeps the colocated two-replica layout. `sim/pd_runner.py` models the P/D deployment (calibrations 005-007).
  - **Cross-group prefill coalescing** (`coalesce=(G, H)`) for colocated throughput profiles (`AGENTX_C22`, `AGENTX_UC_C32_COLO`) and **decode priority with a deferral cap** (`decode_priority`) for low-latency C1 profiles (`AGENTX_C1`).
  - **Fused CP-8 DSA decode sites** (`dsa_cp_fuse`, `neuron/ops/dsa.md` "CP decode site fusion") on the C1 profiles (`AGENTX_C1`, `AGENTX_UC_C1`, level 2) and on the P/D decode pool's multi-request verify blocks (level 3).

## AgentX Results (uncapped corpus, 8P:8D, 16 chips)

Every number in the table is measured, one benchmark sample per row; tok/$ is at $0.58 per chip-hour. P90 is `1000 / p90 TPOT`.

| Task, commit | Decode pool | tok/s/chip | tok/$ | P90 tok/s/user | TTFT p50 / p90 | Note |
|---|---|---:|---:|---:|---:|---|
| `glm-agentx-uc-c64`, `34e6025f` | MTP k 2, 8 seats per DP group | **9,151.47** | 56.8M | 40.29 | 14.0 / 30.2 s | full check passed |
| `glm-agentx-uc-c64`, base `c892a24c` | MTP k 3, 6 seats per DP group | 7,843 | 48.7M | 44.01 | 27.0 / 54.4 s | has the stale padded-rows flaw that #218 fixes |
| `glm-agentx-uc-c32`, `d9af4079` (#215) | MTP k 3, 6 seats per DP group | 6,397.34 | 39.7M | 44.37 | 3.7 / 12.0 s | measured before #218's fix, not re-measured since |

- **Windows differ:** C64 follows SemiAnalysis's published settings (3,600 s, 393 sessions); the C32 task scores 900 s. Do not
  compare the two directly.
- **The trade-off:** against its base, C64 gains 16.7% throughput and loses 8.5% P90. The throughput comes from the whole stack
  (#219 to #222), not from k 2 alone. The P90 loss is the cost of 8 seats at k 2: a step commits fewer tokens per request.
- **MTP acceptance** is the fixed length of SemiAnalysis's protocol. Real acceptance at k 2 was about 0.91 of it, so real
  traffic runs slower than the table.
- **Against 8x H200** (SemiAnalysis InferenceX, best throughput point: 56.3M tok/$, equal to 9,071 tok/s/chip here, at 61.5
  tok/s/user): C64 is about level on tokens per dollar (+0.9%, inside the 3% noise) at lower interactivity, 40.3 against 61.5.
- **Higher interactivity at C32** was studied and not built: see `docs/KNOWN_DEAD_ENDS.md`, "AgentX C32 at H200's interactivity".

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
│   └── tests/         # Op parity, NKI simulator, BIRSim, and device tests
├── service/           # HTTP frontend, scheduler, prefix cache, worker, selftest, CPU stub
├── sim/               # Simulator-native cost model, real-scheduler replay, 1-core bench & ServingStudioSim profiles
│   ├── cost_model.py  # Calibrated R13-R18 / AgentX StepCostModel (+ 1-chip bench override)
│   ├── sim_runner.py  # Multi-replica VirtualClock driver around real ReplicaScheduler
│   ├── replay.py      # CPU replay & A/B CLI (8k1k waves, AgentX 1M, C1 solo, TRN2_1CHIP)
│   ├── kernel_bench.py# 1-core parity & L1 JSONL bench exporter (ref/sim/birsim/device)
│   ├── birsim.py      # CPU neuronx-cc NEFF compile + BIRSim helper
│   ├── baselines/     # Calibrated L1 rows (`l1_rows.jsonl`, `sssim_bench/`) & `alignment.json`
│   └── profiles/      # ServingStudioSim `deployment: unified` YAML configs
├── bench/results/     # Verified leaderboard scorecards
└── tests/             # CPU unit tests (scheduler, prefix cache, coalescing, CP, spec, sim)
```

## Quickstart by Hardware Tier

### Tier 1 — CPU-only (Laptop / CI, no Trainium2 hardware or checkpoint required)

```bash
# Run all pure-Python / CPU unit & simulator tests
pytest -q merlin/serving/glm5_flash/tests

# Replay official R18 C64 8k1k and project R19 decode-MoE 0.8x what-if (<1 s on CPU)
python3 -m merlin.serving.glm5_flash.sim.replay \
  --profile C64 --mtp-k 0 --cost-preset r18 --profile-override chunk=4096 \
  --trace 8k1k-c64 --compare-cost decode_moe_scale=0.8

# Replay AgentX 1M with real PrefixCache, host-DRAM tier, MTP k=3 & prefill coalescing
python3 -m merlin.serving.glm5_flash.sim.replay \
  --profile AGENTX_UC_C32 --trace agentx-long --compare-profile coalesce=2:0

# Issue 19: reproduce AgentX C32's DP prefill-packing gap (~4 min on CPU; prints a `dp_packing:` line with
# groups/prefill step, real/shape rows and the sticky wait, incl. the part with another DP group free)
python3 -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-sticky
# ... and project issue 19 option B (xmove: migrate a sticky prefix to a free DP group; sim-only, no engine ops yet)
python3 -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-sticky --compare-xmove
# ... and option A (TP16 x DP2 per replica, priced with the j41 TP16 / TP8 step ratios)
python3 -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-sticky --compare-option-a

# Verify simulator-vs-silicon calibration checkpoints (16/16 within +-3.5%)
python3 -m merlin.sim align merlin/serving/glm5_flash/sim/baselines/alignment.json --strict

# Inside a Neuron SDK container (CPU-only): compile & run NKI kernels via BIRSim
pytest -q merlin/serving/glm5_flash/neuron/tests/test_birsim_smoke.py
python3 -m merlin.serving.glm5_flash.sim.kernel_bench --op mhc_post --backend birsim --tiny
```

### Tier 2 — Single Trainium2 Chip (`trn2.3xlarge`, 4 LNC2 cores)

1. Measure a single-core NKI kernel at exact production per-rank shapes (`E_L=9, H=4096, I=2048`) and export L1 bench rows:
   ```bash
   python3 -m merlin.serving.glm5_flash.sim.kernel_bench \
     --op moe_decode --backend device --skew real \
     --export /tmp/moe_dec.jsonl --export-glm5-bench /tmp/moe_dec_sssim.jsonl
   ```
2. Project that 1-core speedup onto full 16-chip (`trn2.48xlarge`) serving on CPU:
   ```bash
   python3 -m merlin.serving.glm5_flash.sim.replay \
     --profile C64 --mtp-k 0 --cost-preset r18 --profile-override chunk=4096 \
     --trace 8k1k-c64 --compare-bench /tmp/moe_dec.jsonl
   ```
3. Run the 1-chip `TRN2_1CHIP` bring-up profile (`replicas=1, world=4, tp=2, dp=2, ep=4, arena_cp=2`) in simulator replay or on truncated layers.

### Tier 3 — ServingStudioSim & Full `trn2.48xlarge` (16 chips / 64 LNC2 cores)

Import 1-chip L1 bench rows into ServingStudioSim and validate full-node profiles:

```bash
# Inside ServingStudioSim checkout:
python3 tools/neuron-bench-import/import_bench.py \
  --bench-dir /path/to/merlin/merlin/serving/glm5_flash/sim/baselines/sssim_bench --dry-run

simulator kv-cache /path/to/merlin/merlin/serving/glm5_flash/sim/profiles/r18_8k1k_c64.yaml
simulator dry-run  /path/to/merlin/merlin/serving/glm5_flash/sim/profiles/r18_8k1k_c64.yaml
```

Serve on a full `trn2.48xlarge`:

```bash
python3 -m merlin.serving.glm5_flash.service \
  --profile AGENTX_UC_C32 \
  --host 0.0.0.0 --port 8000
```

Full-hour AgentX runs (C32, C16, C1) go through the tasks' own evaluator with only the window, concurrency, dataset
entries and profile changed, as a `vibesys-cli submit command` job; the runner prints a `PROGRESS` line every 300 s to
compare with the simulator's checkpoints (the job argvs are in its docstring). The simulator replays the harness's own
run from the pinned corpus (`--trace agentx-corpus`: the seeded snapshots, the 10-request-per-lane warm-up, the handoff,
subagent fan-out and the frontend's routing; calibration 002, within 10% of glm5-trn2 j17 / j37 / j40 at their own step
timings), read from the Hugging Face cache or `--corpus`:

```bash
python3 -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C16 --trace agentx-corpus --entries 80 \
  --window 3600 --corpus traces.jsonl
python3 -B -m merlin.serving.glm5_flash.bench.agentx_run --task-dir .vibesys/tasks/glm-agentx-uc-c32 \
  --profile AGENTX_UC_C16 --concurrency 16 --duration-s 3600 --entries 80 --grace-s 30
```

See [`neuron/DESIGN.md`](neuron/DESIGN.md) for the full op and cache layout contract, and [`docs/SIMULATOR_WORKFLOW.md`](../../../docs/SIMULATOR_WORKFLOW.md) for the cross-project hardware-tiered guide.
