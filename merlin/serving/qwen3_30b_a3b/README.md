# Qwen3-30B-A3B (`merlin/serving/qwen3_30b_a3b`)

Single-launch AWS Trainium2 NKI megakernel for **Qwen3-30B-A3B** (MoE LLM (BF16, TP=4 on 1 Trn2 chip)), imported from [`vibesys-playground/vibesys-megakernels`](https://github.com/vibesys-playground/vibesys-megakernels).

- **Trainium2 p50 step latency:** `16.183 ms` vs `32.813 ms` best non-agent baseline (**2.03x**)
- **Layout:** `megakernel/submission.py` (`build(case) -> run(inputs)`), NKI kernel source, `case.json`, `TASK.md`.

```bash
pytest -q merlin/serving/qwen3_30b_a3b/tests
```
