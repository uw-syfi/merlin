# Qwen3-0.6B (`merlin/serving/qwen3_0_6b`)

Single-launch AWS Trainium2 NKI megakernel for **Qwen3-0.6B** (Dense LLM (BF16, TP=4 on 1 Trn2 chip)), imported from [`vibesys-playground/vibesys-megakernels`](https://github.com/vibesys-playground/vibesys-megakernels).

- **Trainium2 p50 step latency:** `2.970 ms` vs `4.560 ms` best non-agent baseline (**1.54x**)
- **Layout:** `megakernel/submission.py` (`build(case) -> run(inputs)`), NKI kernel source, `case.json`, `TASK.md`.

```bash
pytest -q merlin/serving/qwen3_0_6b/tests
```
