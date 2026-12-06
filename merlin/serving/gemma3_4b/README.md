# Gemma 3 4B (`merlin/serving/gemma3_4b`)

Single-launch AWS Trainium2 NKI megakernels for **Gemma 3 4B** (INT8 and INT4 weights, TP=4 on 1 Trn2 chip), imported from [`vibesys-playground/vibesys-megakernels`](https://github.com/vibesys-playground/vibesys-megakernels).

| Variant | Path | Trn2 p50 | Best Baseline | Speedup |
|---|---|---:|---:|---:|
| INT8 (W8) | `megakernel/w8/` | 9.058 ms | 12.988 ms | 1.43x |
| INT4 (W4) | `megakernel/w4/` | 6.449 ms | 15.617 ms | 2.42x |

```bash
pytest -q merlin/serving/gemma3_4b/tests
```
