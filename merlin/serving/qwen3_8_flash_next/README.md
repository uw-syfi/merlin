# Qwen3.8-Flash-Next on AWS Trainium2 (`trn2.48xlarge`)

Self-contained 16-chip AWS Trainium2 (`trn2.48xlarge`, 16 chips / 64 LNC=2 NeuronCores, BF16, all 48 layers) serving engine for **Qwen3.8-Flash-Next** (hybrid GatedDeltaNet + QSA sparse attention + PLE n-gram embeddings + HyperConnections + 512-expert MoE + MTP), tuned over 12 rounds by ServingStudio and VibeSys (**403.7 → ~1,245 tok/s, 3.1×** on Profile A).

Source blog post & campaign archive: [VibeSys on Trainium: Agents Build and Tune Qwen3.8 Serving Engines on AWS Trainium2](https://syfi.cs.washington.edu/blog/2026-11-04-vibesys-trainium/) (`vibesys-playground/qwen3.8-trainium2-vibesys`, Round 12 final engine `claude-final`).

## Highlights

- **Profile A (headline, DP8/TP4, MTP-1, C=64, 8k/1k):** **403.7 → 1,245.1 tok/s** (3.1×; Round 11 peaked at 1,263.2 tok/s; two post-Round-12 re-measurements gave `1,245.1` and `1,246.6 tok/s`, or **`77.8 tok/s/chip`** across 16 chips).
- **Profile B (DP4/TP8, 128 reqs over 8 s):** TTFT and TPOT significantly reduced across Rounds 8, 10, and 12 (`-12%` TPOT from NKI active-expert decode MoE).
- **Profile X (AgentX, DP4/TP8, MoE EP32, MTP off, 262k context):** OpenAI streaming chat completions with exact
  token-ID prefix reuse (`service/prefix_cache.py`, `service/agentx_scheduler.py`; near-end snapshots and a 48-entry
  on-device snapshot bank), exact on-device top-k sampling (`neuron/ops/sampling.py`), and the QSA cache stored once
  per TP group (`neuron/ops/qsa_sharded.py`, `kv_shards` 4, exact sparse prefill and decode selection; see
  `neuron/ops/qsa.md`). Measured at BF16 C32: 1,990.8 total tok/s/chip (253.6 output tok/s per instance).
- **Key Optimizations (Rounds 1–12):**
  - Round 1: Live HTTP serving stack (`service/`) on top of the native engine (`neuron/`).
  - Round 2–3: Active-expert prefill MoE blocks + bit-identical on-device NKI routing → block mapping (`403.7 → 809.4 tok/s`).
  - Round 4–6: Expert-layout decode MoE einsums + scatter-free decode affinities (`→ 1,057.0 tok/s`).
  - Round 7–8: Exact masked-dense QSA prefill attention with scatter-free selection mask & query chunking (`→ 1,124.3 tok/s`).
  - Round 9–11: Balanced static MoE expert placement (`moe_placement.json`), idle-DP prefill skip, and chunk-end context bucketing (`→ 1,263.2 tok/s`).
  - Round 12: Custom NKI decode MoE over active local experts (`neuron/ops/moe_active_nki.py`, `-12%` Profile B TPOT).

## Quickstart

### Tier-1 CPU Unit Tests (no Trainium2 or weights required)

```bash
pip install -e ".[dev,qwen3_8_flash_next]"
pytest -q \
  merlin/serving/qwen3_8_flash_next/reference/tests/test_ops_weightless_cpu.py \
  merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_select_exact.py \
  merlin/serving/qwen3_8_flash_next/neuron/tests/test_qsa_sharded.py \
  merlin/serving/qwen3_8_flash_next/neuron/tests/test_sampling.py \
  merlin/serving/qwen3_8_flash_next/neuron/tests/test_state_sharded.py \
  merlin/serving/qwen3_8_flash_next/neuron/tests/test_moe_dedup.py \
  merlin/serving/qwen3_8_flash_next/service/tests
```

### Serving on `trn2.48xlarge` (16 chips / 64 LNC=2 cores)

```bash
export FLASHNEXT_MODEL_DIR=/path/to/Qwen3.8-Flash-Next
python3 -m merlin.serving.qwen3_8_flash_next.service --profile A   # or B, or X (AgentX chat completions)
```
