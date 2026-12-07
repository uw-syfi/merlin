# Qwen3.8-27B on AWS Trainium2 (`trn2.3xlarge`)

Self-contained single-chip AWS Trainium2 (`trn2.3xlarge`, 1 chip / 4 LNC=2 NeuronCores / 96 GiB HBM, TP=4) serving engine for **Qwen3.8-27B** (BF16, 64 layers: 16 groups of 3 GatedDeltaNet linear-attention layers + 1 full-attention layer), built from scratch by VibeSys over 37 rounds (**194.8 → 860.7 tok/s** on 64 concurrent 1k/1k requests).

Source blog post & campaign archive: [VibeSys on Trainium: Agents Build and Tune Qwen3.8 Serving Engines on AWS Trainium2](https://syfi.cs.washington.edu/blog/2026-11-04-vibesys-trainium/) (`vibesys-playground/qwen3.8-trainium2-vibesys`, Round 37 final engine).

## Highlights

- **Single-chip TP=4 compiled layer-group graphs (`model.py`, `runtime.py`):** Compiles 4-layer groups (`3× GDN + 1× FullAttn`) so the full 64-layer model reuses one compact set of NEFFs across all 16 groups, with functional GDN SSM state rebinding and pipelined async decode.
- **Custom LNC=2 NKI kernels:**
  - `nki_gdn.py`: Single-pass bit-identical NKI GatedDeltaNet decode kernel (`gdn_decode_nkired` + on-chip `qk_fold` transpose), reading/writing the FP32 recurrent state once in place (`498.5 → 584.4 tok/s`).
  - `nki_attn.py`: Single-pass NKI decode attention streaming `[B+1, ctx, hd]` KV caches with 16-slot partition packing (`584.4 → 740.7 tok/s`, `+27%`).
  - `nki_gemm.py`: Stationary-activation NKI prefill GEMM (`prefill_mm`) supporting in-place column-range slices for split gate/up and down projections (`857.1 → 860.7 tok/s`).
- **Validated Progression (`trn2.3xlarge`, BF16, C=64, 1k/1k, Transformers accuracy gate every round):**

| Milestone | Throughput (`tok/s`) | Key Optimization |
|---|---:|---|
| Round 1 (first working engine) | `194.8` | From-scratch TP=4 TorchNeuron server |
| Round 3 | `425.4` | Dense masked GDN updates + one-pass decode recurrence |
| Round 10 | `461.2` | Dense GDN prefill inverse |
| Round 13 | `584.4` | Bit-identical NKI GDN decode kernel (`nki_gdn.py`) |
| Round 14 | `740.7` | NKI decode attention (`nki_attn.py`, `+27%`) |
| Round 16 | `777.7` | Pipelined decode (non-blocking copy & event wait) |
| Round 23–31 | `857.1` | Bit-exact prefill data movement + AR split + gate/up split |
| **Round 37 (final)** | **`860.7`** | **NKI prefill GEMM (`nki_gemm.py`), wall time `336 s → 76 s` (`4.4×`)** |

## Quickstart

### Tier-1 CPU Unit Tests (no Trainium2 or weights required)

```bash
pip install -e ".[dev,qwen3_8_27b]"
pytest -q merlin/serving/qwen3_8_27b/tests
```

### Serving on `trn2.3xlarge` (4 LNC=2 cores, TP=4)

```bash
python3 -m merlin.serving.qwen3_8_27b.server --model /path/to/Qwen3.8-27B --port 8000
```
