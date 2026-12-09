# Merlin Architecture & Isolation Rules

## Layering Model

```text
  merlin/serving/<model>        merlin/training/<workload>
            \                           /
             \   (NEVER cross-import)  /
              v                       v
         merlin/{api, bench, runtime, sim}
```

### Enforced Dependency Rules (`scripts/check_boundaries.py`)
1. **Shared packages (`merlin.api`, `merlin.bench`, `merlin.runtime`, `merlin.sim`)** have zero dependencies on any `merlin.serving.*` or `merlin.training.*` package, and must remain importable without PyTorch or Trainium SDKs installed.
2. **Every vertical stack (`merlin/serving/<P>`, `merlin/training/<P>`)** owns its own:
   - NKI kernels (`kernels/` or `neuron/ops/`),
   - KV cache management & host tier,
   - engine / runtime graph wiring & layouts,
   - analytical / closed-loop simulator plugin (`sim/`),
   - tests, microbenches, Dockerfiles, and `KNOWN_DEAD_ENDS.md`.
3. **Zero sibling cross-imports:** `merlin/serving/A` must never import `merlin/serving/B` or `merlin/training/*`. If `RL` rollouts talk to a serving engine, they interact over `merlin.api` (HTTP or `ServingBackend`).
4. **Copy-and-adapt over premature abstraction:** When starting a new model or experiment, copy the closest working kernel or KV pool into your package and iterate freely. Promote code into `merlin/{api,bench,runtime,sim}/` only when 3+ packages need the exact same stable primitive unchanged.

## VibeSys Integration

- Reproducible task definitions live at repo root in `.vibesys/tasks/<prefix>-<task>/` (matching VibeSys CLI discovery).
- Tasks of one model may share an evaluator in `.vibesys/evaluators/<name>/`. The CLI versions a task by its own directory only, so each such task pins the shared tree by sha256 (`evaluator.lock`, written by the evaluator's `lock.py` and checked by the task's `run.py` before it starts): an edit to the shared evaluator gives every task that uses it a new version.
- Never commit `.vibesys-state/`, raw `.pkl`/`.neff`/`.hlo` artifacts, model weights, or private corpora.
- Commit lightweight JSON scorecards in `merlin/<domain>/<pkg>/bench/results/*.json` and regenerate [`docs/LEADERBOARD.md`](LEADERBOARD.md) via `python3 scripts/render_leaderboard.py`.
