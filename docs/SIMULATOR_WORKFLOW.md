# Simulator-Native & Hardware-Tiered Contributor Guide

Merlin is designed so contributors **do not need a full 16-chip `trn2.48xlarge` node** to develop, test, and estimate end-to-end performance impact. Every workflow is organized into three hardware tiers, connected by the shared [`merlin/sim/`](../merlin/sim/) contract and [ServingStudioSim](https://github.com/SyFI-ServingStudio/ServingStudioSim).

---

## 1. Hardware Access Matrix

Filter GitHub issues by the `hw-req:*` label that matches your available hardware:

| Tier & Label | Hardware Needed | What You Can Own & Verify Locally | PR Evidence Before Tier-2 Merge |
|---|---|---|---|
| **Tier 0** (`hw-req:cpu-only`) | Any Linux/macOS CPU (laptop or CI) | Scheduler policies, prefix/host-tier KV cache, `BatchSpecScheduler`, tokenizer/API, engine control flow, simulator calibration, NKI kernel drafting (`nki.simulate` + CPU BIRSim) | Unit & Gloo CPU tests + CPU scheduler-in-the-loop replay A/B (`replay.py`) + BIRSim parity (in `ergo-dev:local`) |
| **Tier 1** (`hw-req:1-chip`) | 1× Trainium2 chip (`trn2.3xlarge`, 4 LNC2 cores / 96 GB HBM) | All single-core NKI kernels (`moe_ep_decode`, `moe_ep_prefill`, `moe_router`, `decode_gather_dyn`/`flat`, `attn_local`, `attn_draft`), `neuron-profile` tuning, 4-layer truncated CP2/CP4 + FP8 KV + DSPARK engine bring-up | 1-core silicon parity & latency (`kernel_bench.py --export rows.jsonl`) + 16-chip ServingStudio/replay projection |
| **Tier 2** (`hw-req:full-node`) | 16× Trainium2 chips (`trn2.48xlarge`, 64 LNC2 cores) | 64-rank collective tuning, full-model HBM/warm-up budgeting, full-model accuracy (`fr`) gates, AgentX C32/C1 scoring, simulator baseline recalibration | Maintainer-triggered `run-device-gate` + updated `sim/baselines/` & `bench/results/` scorecard |

---

## 2. Tier 0 Workflow: Pure CPU (0 Trainium Chips)

### A. Pure-Python install (no PyTorch or Neuron SDK needed)

```bash
pip install -e ".[dev,api]"
python3 scripts/check_boundaries.py
pytest -q merlin/api merlin/bench merlin/sim
```

### B. Scheduler-in-the-loop virtual-clock replay (real Ergo scheduler on CPU)

Instead of duplicating scheduler logic in a separate simulator, [`ErgoSimRunner`](../merlin/serving/ergo/sim/sim_runner.py) plugs directly into Ergo's real `Scheduler`, `BatchSpecScheduler`, and `KVGroup` prefix cache, pricing each real `StepBatch` through [`ErgoCostModel`](../merlin/serving/ergo/sim/cost_model.py) (calibration: section C):

```bash
# 1. Baseline C32 batched DSPARK replay (<1 s on CPU):
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini

# 2. A/B test a scheduler policy change (e.g. decode_target_ms or sp_resume_min):
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-medium \
    --compare-profile decode_target_ms=400

# 3. Price an engine or kernel improvement before touching hardware (with per-component breakdown):
#    e.g., what the flat decode kernel v2 and the 7-way shared CP read are worth (turn them off):
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-long \
    --compare-cost decode_cp_flat_v2=false,decode_cp_shared_s=1

#    You can also pass a ServingStudioSim text-generation-session-execution-v2 .csv trace directly:
python3 -m merlin.serving.ergo.sim.replay --profile C32 --trace /path/to/trace.csv \
    --compare-cost prefill_hot_expert_cap_items=6.0
```

#### One-hour AgentX runs, closed loop

`agentx.py` replays the harness itself (lanes at their seeded start, primers, warm-up, handoff, think times, subagents, joins, recycling) from the pinned corpus against the real scheduler and KV cache, so the cache hit rate, the request gaps, paging and queueing are predicted, not read from a run. One C32 hour takes about two minutes on one core:

```bash
python3 -m merlin.serving.ergo.sim.agentx --profile C32 --seeds 3            # 393 traces, 32 lanes, 3,600 s + 30 s
python3 -m merlin.serving.ergo.sim.agentx --profile C32 --cost host_kv_fill_ms_per_page=0.7,host_kv_spill_ms_per_page=0.7
```

Acceptance is an input: `--accept real` (default, fitted on recorded verify blocks), `--accept forced` (SemiAnalysis's fixed tokens per verify step for each draft length), or your own lengths. `--global-pages N` sets the device KV pool per rank. `--seeds` varies the acceptance only; report the spread, not one seed.

### C. Verify simulator calibration

The served C32 and C1 tables are anchored on step laws fitted on the first half of the one-hour runs j1048 (C32) and j1049 (C1). On the second half:

| Steps | model / measured | median error | before (`--profile C32` / `C1`) |
|---|---|---|---|
| C32 verify, no paging burst | 0.99 | 2.6 % | 4.37 |
| C1 verify / shared plain / prefill | 1.00 / 0.99 / 1.01 | 1.3 / 1.1 / 2.1 % | 1.01 / 0.64 / 1.14 |

Closed loop, whole window, mean of 4 seeds (j1048 replayed with its own scheduler and the `c32_j1048` table):

| Run | tok/s/chip | P90 tok/s/user | hit rate | TTFT p50 / p90 (s) |
|---|---|---|---|---|
| j1048 (C32) measured | 1,414 | 2.62 | 0.950 | 14.8 / 103 |
| j1048 simulated | 1,417 | 2.87 | 0.947 | 10.1 / 84 |
| j1049 (C1) measured | 392 | 11.5 | 0.949 | 2.5 / 21 |
| j1049 simulated | 392 | 11.6 | 0.945 | 2.4 / 20 |

(j1048's and j1049's rows were simulated before the KV pool fix below and were not repeated.)

One-hour task baselines, simulated with the stall taken from another run (j1048) and the prefill step from the baseline's own warm-up; the C32 rows also charge 20 ms per ring sync of a long context. The simulator now splits the KV pool as the server does (two stripes per DP group: contexts below 262k tokens can use 19,768 of the 27,772 C32 pages, not all) and prices the host's memory compaction with j1048's numbers (`ErgoCostConfig.c32_compaction`):

| Run | tok/s/chip | P90 tok/s/user | TTFT p50 / p90 (s) | requests | decode steps |
|---|---|---|---|---|---|
| C32 measured | 1,331 | 5.45 | 33 / 123 | 769 | 8,713 |
| C32 simulated, with compaction (5 seeds) | 1,381 (1,364-1,415) | 6.3 | 27 / 129 | 766 | 9,840 |
| C32 simulated, without (5 seeds) | 1,584 (1,538-1,622) | 7.3 | 17 / 100 | 892 | 11,714 |
| C1 measured | 389 | 12.2 | | | |
| C1 simulated (`prefill_added_ms=20,decode_added_ms=2`, 2 seeds) | 385 | 11.6 | 2.5 / 22 | 130 | |

Still open at C32: the simulator runs 13 % more decode steps than the server did and copies 12 % fewer pages. No step trace of that run exists; set `ERGO_STEP_TRACE=<file>` on the next one. Use `--cost compaction=1` for a host whose free memory is used up by page cache while the host tier grows.

Known limits: C32 paging and prefill steps vary far more than the per-page and per-step means (j1048's first half was slower and its second half faster than simulated: P90 2.18 / 3.36 against 2.9 / 2.8); the sim issues about a quarter fewer page copies than j1048 did.

```bash
python3 -m merlin.sim align merlin/serving/ergo/sim/baselines/alignment.json --strict
python3 -m merlin.sim inspect-rows merlin/serving/ergo/sim/baselines/l1_rows.jsonl
```

### D. Multi-rank CPU Gloo engine tests & NKI simulation

With CPU PyTorch (`pip install -e ".[dev,ergo]"` + CPU `torch`), you can test distributed `ErgoEngine` + `NeuronOps` + `Scheduler` on CPU via Gloo:

```bash
ERGO_CPU_SYNC_COLL=1 pytest -q merlin/serving/ergo/tests/test_ergo_sim.py \
    merlin/serving/ergo/tests/test_scheduler.py \
    merlin/serving/ergo/tests/test_spec_batch.py
```

Inside the `ergo-dev:local` Docker image (which includes `nki` and `neuronx-cc`, **zero Neuron hardware attached**), you can run both NKI functional simulation (`--backend sim`) and real Trainium2 NEFF compilation + CPU BIRSim (`--backend birsim`):

```bash
# Functional NKI simulation (catches math bugs):
python3 -m merlin.serving.ergo.sim.kernel_bench --op moe_prefill --backend sim --skew real --tiny

# Real neuronx-cc compile + CPU BIRSim execution (catches SBUF/PSUM/stride/DGE bugs):
python3 -m merlin.serving.ergo.sim.kernel_bench --op moe_router --backend birsim --skew real --tiny
```

---

## 3. Tier 1 Workflow: Single Trainium2 Chip (`trn2.3xlarge`, 4 LNC2 Cores)

Almost all of Ergo's bottleneck NKI kernels (`moe_ep_prefill`, `moe_ep_decode`, `moe_router_rows`, `decode_gather_dyn`, `attn_local`, `attn_draft`) run on **1 LNC2 core** at exact production per-rank dimensions (`H=8192, I=4096, E_L=4, head_dim=128`).

### Step 1: Benchmark & parity-check your kernel on 1 core (with realistic routing skew)

Always use `--skew real` for MoE kernels so single-core benchmarks reproduce Ergo's real ~13–14 item critical path rather than uniform routing (~4 items):

```bash
python3 -m merlin.serving.ergo.sim.kernel_bench \
    --op moe_prefill --backend device --skew real --iters 10 \
    --export /tmp/my_moe_prefill.jsonl

# Validate exported L1 JSONL rows:
python3 -m merlin.sim inspect-rows /tmp/my_moe_prefill.jsonl
```

### Step 2: Project your 1-chip result to a full 16-chip (`trn2.48xlarge`) node on CPU

**Option A — Merlin built-in scheduler replay (zero extra repos):**
```bash
python3 -m merlin.serving.ergo.sim.replay \
    --profile C32 --trace agentx-medium \
    --compare-bench /tmp/my_moe_prefill.jsonl
```

**Option B — Full ServingStudioSim layout/trace sweep (when you have a local `ServingStudioSim` checkout):**
```bash
# Optional: filter/deduplicate mixed bench outputs so only ServingStudioSim compute kinds remain
# and skew="real" wins over skew="uniform" for identical (kind, args) cells:
python3 -m merlin.sim export-sssim /tmp/my_moe_prefill.jsonl /tmp/my_moe_sssim.jsonl

python3 -m merlin.sim servingstudio-import \
    --sim-repo /path/to/ServingStudioSim \
    --model ergo \
    --bench /tmp/my_moe_sssim.jsonl \
    --db /tmp/ergo_pr_profile.db --run

# Validate or run the checked-in ServingStudioSim unified profiles directly:
cd /path/to/ServingStudioSim
./target/release/simulator kv-cache /path/to/merlin/merlin/serving/ergo/sim/profiles/c32_fp8_dspark.yaml
./target/release/simulator dry-run  /path/to/merlin/merlin/serving/ergo/sim/profiles/c32_fp8_dspark.yaml
```

### Step 3: Multi-rank engine integration on 1 chip (4 LNC2 cores, 4 truncated layers)

Use the `1chip-cp2-fp8` (`TP=2 × DP=2`, `CP2`, `EP=4`, FP8 global KV) or `1chip-cp4-fp8` (`TP=1 × DP=4`, `CP4`, `EP=4`, FP8 global KV) layouts with 4 synthetic layers (`ERGO_WEIGHTS=synth:4:0`, ~16 GiB/core HBM — fits comfortably on a single `trn2.3xlarge`):

```bash
ERGO_WEIGHTS=synth:4:0 python3 -m merlin.serving.ergo.service \
    --profile TRN2_1CHIP --host 127.0.0.1 --port 8000
```

Attach your 1-core parity + latency JSONL and your projected 16-chip replay delta to your PR.

---

## 4. Tier 2 Workflow: Full Node (`trn2.48xlarge`, Maintainer Gate)

External PRs never auto-execute on `trn2.48xlarge`. Once Tier-0/Tier-1 evidence is clean:
1. A maintainer triggers the `run-device-gate` validation on `trn2.48xlarge` (accuracy `fr` gate + AgentX / bench timing).
2. Whenever a major optimization lands, refresh:
   - `merlin/serving/<model>/sim/baselines/l1_rows.jsonl` (new verified L1 kernel timings),
   - `merlin/serving/<model>/sim/baselines/alignment.json` (verify `python3 -m merlin.sim align ... --strict`),
   - `merlin/serving/<model>/bench/results/baselines.json` (include `sim_predicted` alongside measured `primary_value`) and run `python3 scripts/render_leaderboard.py`.

If a hardware run diverges from `sim_predicted` by >10%, treat the mismatch as a **bug detector**: both Ergo's skewed prefill MoE bottleneck (`j540`: 16.4 vs 7.4 ms/layer) and the `block=1` `_timed()` sync stall (`j565`) were surfaced directly by sim-vs-hardware deltas.

---

## 5. Onboarding Another Merlin Model onto `merlin/sim/`

To make any other vertical stack (`glm5_flash`, `flux3_action`, `qwen3_tts`, etc.) simulator-native:

1. Create `merlin/serving/<model>/sim/` with:
   - `cost_model.py` implementing `merlin.sim.StepCostModel` (supporting `.with_bench_rows()`),
   - `kernel_bench.py` exporting `merlin.sim.KernelRow` JSONL (`--backend ref|sim|birsim|device --export`),
   - `baselines/l1_rows.jsonl` and `baselines/alignment.json`.
2. Add a CPU test verifying `alignment.json` tolerance and `kernel_bench.py --backend ref --export`, and add it to `.github/workflows/ci.yml`.
3. Reuse `merlin/sim/fabrics/trn2_48xl.jsonl` for shared 64-core Trainium2 collective baselines rather than re-measuring fabric rows per model.
