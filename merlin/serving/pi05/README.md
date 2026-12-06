# pi0.5 (`merlin/serving/pi05`)

Single-launch AWS Trainium2 NKI megakernel for **pi0.5** (VLA (BF16, 1 NeuronCore)), imported from [`vibesys-playground/vibesys-megakernels`](https://github.com/vibesys-playground/vibesys-megakernels).

- **Trainium2 p50 step latency:** `27.074 ms` vs `38.400 ms` best non-agent baseline (**1.42x**)
- **Layout:** `megakernel/submission.py` (`build(case) -> run(inputs)`), NKI kernel source, `case.json`, `TASK.md`.

```bash
pytest -q merlin/serving/pi05/tests
```
