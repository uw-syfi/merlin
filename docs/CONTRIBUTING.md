# Contributing to Merlin

Merlin is structured so many contributors — humans and autonomous VibeSys agents — can work in parallel with minimal coordination overhead.

## How to Pick Up an Issue

1. Filter open issues by hardware tier — **`hw-req:cpu-only`** (no Trainium needed), **`hw-req:1-chip`** (`trn2.3xlarge` / 4 LNC2 cores), or **`hw-req:full-node`** (`trn2.48xlarge` / 64 LNC2 cores) — and by area (`area:ergo`, `area:glm`, `area:multimodal`, `area:megakernel`, `area:shared`).
2. Read [`docs/SIMULATOR_WORKFLOW.md`](SIMULATOR_WORKFLOW.md) for the exact local validation & ServingStudio projection workflow for your hardware tier.
3. Read the package's `docs/ARCHITECTURE.md` / `docs/KNOWN_DEAD_ENDS.md`, plus [`docs/TRN2_PITFALLS.md`](TRN2_PITFALLS.md).
4. Comment on the issue to claim it so nobody duplicates work, then open a branch touching **only** the issue's owned paths.

## Adding a New Model or Experiment

1. Create `merlin/serving/<name>/` (or `merlin/training/<name>/`) with its own `README.md`, `tests/`, `bench/results/`, and `docs/`.
2. Add optional dependencies under `[project.optional-dependencies]` in `pyproject.toml`.
3. Add matching `.vibesys/tasks/<name>-bringup/` contracts if using VibeSys.
4. Add a `CODEOWNERS` entry and path filter in `.github/workflows/ci.yml`.

## Testing & Verification Policy

- **Tier 1 (every PR, automated on GitHub Actions — CPU-only):**
  - `python3 scripts/check_boundaries.py` (enforces zero cross-package imports)
  - `ruff check` (syntax & undefined-name checks)
  - Pure-Python shared tests (`pytest merlin/api merlin/bench merlin/sim`)
  - Package-specific CPU unit / NKI simulator / CPU Gloo emulation tests (`ERGO_CPU_SYNC_COLL=1`) and CPU scheduler-in-the-loop replay (`merlin/serving/<pkg>/sim/`)
- **Tier 1.5 (Single Trainium2 chip — `trn2.3xlarge`):**
  - Contributors with 1 Trainium2 chip run `kernel_bench.py --backend device --export rows.jsonl` at exact production per-rank shapes, verify silicon parity, and attach a projected 16-chip impact report (`replay.py --compare-bench` or `ServingStudioSim`). See [`docs/SIMULATOR_WORKFLOW.md`](SIMULATOR_WORKFLOW.md).
- **Tier 2 (Trainium2 device gate — maintainer-triggered ONLY):**
  - **CPU/simulator parity is not sufficient for default-path device changes.** Any change affecting a default device path must pass a real Trainium2 device equality check (e.g., 1-core kernel parity or 4-layer `cp_check --scenario fr-restart`) before merging.
  - For security on a public repo, external PRs never auto-execute on Trainium2 runners. After code review, a maintainer adds the `run-device-gate` label (or runs the VibeSys gate job) and posts the device parity + perf summary on the PR.
- **Keep new optimizations opt-in behind an env flag** until they pass the device accuracy gate and show a real end-to-end speedup.

## Public Hygiene Rules

- Never commit credentials, private host paths, model weights, `.vibesys-state/`, raw step pickles, or proprietary evaluation corpora.
- Update `merlin/<domain>/<pkg>/docs/KNOWN_DEAD_ENDS.md` whenever an experiment is tested on device and dropped so future contributors save time.
