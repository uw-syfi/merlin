# Contributing to Merlin

Merlin is structured so many contributors — humans and autonomous agents across multiple machines — can work in parallel with minimal coordination overhead.

## How to Pick Up an Issue (Avoiding Duplicated Work)

1. Filter open issues by hardware tier — **`hw-req:cpu-only`** (no Trainium needed), **`hw-req:1-chip`** (`trn2.3xlarge` / 4 LNC2 cores), or **`hw-req:full-node`** (`trn2.48xlarge` / 64 LNC2 cores) — and by area (`area:ergo`, `area:glm`, `area:multimodal`, `area:megakernel`, `area:shared`).
2. Read [`docs/SIMULATOR_WORKFLOW.md`](SIMULATOR_WORKFLOW.md) for the exact local validation and ServingStudio projection workflow for your hardware tier.
3. Before writing code, check:
   - **Open and recently merged PRs** on `uw-syfi/merlin` so you do not duplicate in-flight work or collide with recent default-on optimizations.
   - **Issue comments** for active claims from other machines or live VibeSys campaigns.
   - The package's `docs/ARCHITECTURE.md` and `docs/KNOWN_DEAD_ENDS.md`, plus [`docs/TRN2_PITFALLS.md`](TRN2_PITFALLS.md).
4. Comment on the issue to claim the specific sub-task or kernel before starting, then open a branch touching **only** the issue's owned paths.

## Adding a New Model or Experiment

1. Create `merlin/serving/<name>/` (or `merlin/training/<name>/`) with its own `README.md`, `tests/`, `bench/results/`, and `docs/` (`ARCHITECTURE.md`, `KNOWN_DEAD_ENDS.md`).
2. Add optional dependencies under `[project.optional-dependencies]` in `pyproject.toml`.
3. Keep all Neuron / NKI SDK imports (`nki`, `neuronxcc`, `libtorch_neuronx_lite`) **lazy** (inside kernel builders or runtime helpers) so Tier-1 CPU tests run cleanly without Neuron packages installed.
4. Add a concise validated scorecard under `merlin/<domain>/<name>/bench/results/*.json` and regenerate `docs/LEADERBOARD.md` via `python3 scripts/render_leaderboard.py`.
5. Add a `CODEOWNERS` entry, a path filter and Tier-1 CPU job in `.github/workflows/ci.yml`, and a row in the root `README.md`.

## Testing & Verification Policy

- **Tier 1 (every PR, automated on GitHub Actions — CPU-only, NO Neuron/NKI SDK):**
  - `python3 scripts/check_boundaries.py` (enforces zero cross-package imports)
  - `ruff check merlin scripts` (syntax & undefined-name checks)
  - `python3 scripts/render_leaderboard.py && git diff --exit-code docs/LEADERBOARD.md`
  - Pure-Python shared tests (`pytest -q merlin/api merlin/bench merlin/sim`)
  - Package-specific CPU unit / Gloo emulation tests (`ERGO_CPU_SYNC_COLL=1`) and CPU scheduler-in-the-loop replay (`merlin/serving/<pkg>/sim/`).
  - **SDK-free rule:** Tests run in GitHub Actions with CPU PyTorch only. Gate any NKI simulator or BIRSim test behind `pytest.importorskip("nki")` / `pytest.importorskip("neuronxcc")`, and do not import Neuron SDK modules at top level in modules imported by CPU tests.
- **Tier 1 NKI Simulator & BIRSim (CPU-only inside `ergo-dev:local` container):**
  - Run functional simulation (`nki.simulate`) and real `neuronx-cc` compile + BIRSim with `NKI_SIMULATOR=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn2` (and zero Neuron devices attached).
  - Parametrize kernel unit tests to exercise **production tiling/blocking regimes** (e.g., `nk > 1`, `nd > 1`, real skew, empty/all-padded launches, non-dense paths) — small toy shapes can hide multi-block indexing bugs.
  - When comparing `torch.equal` on outputs with OOB-skipped dump/padding rows (e.g., row `T` in `planes`), slice to valid rows (`[:, :T]`) before asserting equality: NaN-poisoned SBUF causes `NaN != NaN` on intentionally skipped dump rows.
- **Tier 1.5 (Single Trainium2 chip — `trn2.3xlarge`):**
  - Benchmark at exact production per-rank shapes with realistic routing skew (`--skew real`, not uniform only) and report both standalone kernel time and full-region / block time.
  - Export `KernelRow` JSONL (`kernel_bench.py --backend device --export /tmp/rows.jsonl`) and attach a 16-chip projection (`replay.py --compare-bench` or `--compare-cost`).
  - **Baseline-alignment check:** Before feeding raw `device_ms` into `--compare-bench`, verify the simulator's baseline entry measures the same region/setup. If the simulator's baseline is from a different setup (e.g., legacy whole-layer vs single-core block), apply the measured **relative speedup ratio** via `--compare-cost` instead of raw absolute ms.
  - Compose cleanly with existing default-on optimizations on `main` (do not silently bypass or overwrite existing wins such as `BALANCE` or `FEPI`).
- **Tier 2 (Full-node Trainium2 device gate — maintainer-triggered ONLY):**
  - **CPU/simulator parity is not sufficient for default-path device changes.** Any change affecting a default device path must pass a real Trainium2 device equality check across served bucket shapes (`R=64..1024`, real skew + padded buckets, e.g., `cp_check --scenario fr-restart`) before enabling by default.
  - For security on a public repo, external PRs never auto-execute on Trainium2 runners. After code review, a maintainer adds the `run-device-gate` label (or back-ports an opt-in flag into the live VibeSys verification run) and posts the device parity + perf summary on the PR.
- **Keep new optimizations opt-in behind an env flag** until they pass the full-node device accuracy gate and demonstrate a real end-to-end speedup.

## PR Hygiene & Merge Readiness

- **Rebase onto latest `main` before requesting review:** GitHub Actions `pull_request` CI does **not** run when a PR has merge conflicts (`CONFLICTING`). Rebase or merge `origin/main` first — especially when touching shared files (`docs/LEADERBOARD.md`, `README.md`, `.github/workflows/ci.yml`, `pyproject.toml`, or `kernel_bench.py` `OPS`).
- **Use `Addresses #<num>` vs `Closes #<num>` carefully:** Only use `Closes #<num>` when the PR fully finishes the issue. For partial, single-kernel, or opt-in PRs, use `Addresses #<num>` so the issue remains open for follow-up work.
- **Keep PR descriptions current:** If follow-up commits significantly change the architecture or benchmark numbers, update the PR description so reviewers and merge commits reflect the latest state.

## Public Hygiene Rules (What Must NEVER Be Committed)

- **No raw benchmark outputs or sweep dumps:** Never commit raw sweep JSONs (e.g., `bench/sweeps/*.json`), per-request traces, raw JSONL benchmark exports, profiler captures (`.ntff`, `.pb`), or agent transcripts/logs.
  - **Allowed:** Concise, validated summary scorecards under `merlin/<domain>/<pkg>/bench/results/*.json` (used by `scripts/render_leaderboard.py`) and small calibrated simulator baselines under `sim/baselines/`.
- **No secrets or environment artifacts:** Never commit credentials, private host paths, EC2 hostnames/IPs, model weights, compiled NEFFs, `.vibesys-state/`, raw step pickles/tensors, or proprietary evaluation corpora.
- **Record dead ends:** Update `merlin/<domain>/<pkg>/docs/KNOWN_DEAD_ENDS.md` whenever an experiment is measured on device and ruled out (including exact timings or failure modes) so other contributors and agents save time.
