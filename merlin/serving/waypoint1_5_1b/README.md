# Waypoint-1.5-1B (`merlin/serving/waypoint1_5_1b`)

Single-launch AWS Trainium2 NKI megakernel for **Waypoint-1.5-1B** (World model (BF16, 1 NeuronCore)), imported from [`vibesys-playground/vibesys-megakernels`](https://github.com/vibesys-playground/vibesys-megakernels).

- **Trainium2 p50 step latency:** `612.899 ms` vs `470.537 ms` best non-agent baseline (**0.77x**)
- **Layout:** `megakernel/submission.py` (`build(case) -> run(inputs)`), NKI kernel source, `case.json`, `TASK.md`.

```bash
pytest -q merlin/serving/waypoint1_5_1b/tests
```
