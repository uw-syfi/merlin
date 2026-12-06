# CSM-1B (`merlin/serving/csm_1b`)

Single-launch AWS Trainium2 NKI megakernel for **CSM-1B** (TTS (BF16, 1 NeuronCore)), imported from [`vibesys-playground/vibesys-megakernels`](https://github.com/vibesys-playground/vibesys-megakernels).

- **Trainium2 p50 step latency:** `26.577 ms` vs `35.612 ms` best non-agent baseline (**1.34x**)
- **Layout:** `megakernel/submission.py` (`build(case) -> run(inputs)`), NKI kernel source, `case.json`, `TASK.md`.

```bash
pytest -q merlin/serving/csm_1b/tests
```
