# Multimodal Serving (`merlin/serving/multimodal`)

Self-contained workspace for multimodal model bring-ups (speech/TTS, vision-encoder + projector + LLM) on AWS Trainium2.

## Projects

| Path | Model | Hardware | Result | Status |
|---|---|---|---|---|
| [`qwen3_tts/`](qwen3_tts/) | **Qwen3-TTS-12Hz-1.7B-CustomVoice** | 1 Trainium2 chip (`trn2.3xlarge`, 4 logical NeuronCores) | **26.54 req/s** VoxServe goodput (TTFA <= 200 ms, stall < 10 ms) | Active |

## CPU Verification

Run weight-free CPU tests for Qwen3-TTS (no Neuron hardware or model checkpoint required):

```bash
pytest -q \
  merlin/serving/multimodal/qwen3_tts/tests/test_admit_cpu.py \
  merlin/serving/multimodal/qwen3_tts/tests/test_async_out_cpu.py \
  merlin/serving/multimodal/qwen3_tts/tests/test_hold_cpu.py \
  merlin/serving/multimodal/qwen3_tts/tests/test_pages_cpu.py
```

## Rules

- Do not import from sibling packages (`merlin.serving.ergo`, `merlin.serving.glm5_flash`, `merlin.serving.megakernel`, `merlin.training.*`); copy-and-adapt kernels/KV primitives locally instead.
- Place VibeSys task contracts at `.vibesys/tasks/mm-*`.
