# Haru-4B Trainium2 Architecture

## Package Layout

```text
merlin/serving/haru_4b/
├── config.py          # HaruConfig, LMConfig, HeadConfig, CodecConfig (+ tiny() for CI)
├── qwen3_5.py         # Pure-PyTorch Qwen3.5-4B hybrid backbone (24 GDN + 8 FullAttn)
├── head.py            # 4-layer AdaLN MeanFlow MLP (1-step guided latent sampling)
├── codec.py           # Causal VibeVoice 24 kHz encoder/decoder (matmul+overlap-add transpose conv)
├── model.py           # HaruModel wrapper & strict safetensors checkpoint loader
├── sampling.py        # Top-k/top-p sampler, DRY repetition penalty, StreamDetokenizer
├── prompt.py          # ChatML character card + voice reference prompt builder
├── session.py         # Reference CPU DuplexSession
├── audio.py           # WAV/PCM16 I/O and resampling helpers
├── server.py          # Async aiohttp full-duplex WebSocket server & batched step-loop
├── cli_client.py      # Offline wav-to-wav harness & concurrent WebSocket load client
├── static/index.html  # Single-file WebAudio full-duplex browser demo client
├── neuron/
│   ├── runtime.py     # libtorch-neuronx-lite native backend + sysfs HBM reader
│   ├── nki_gdn.py     # Fused LNC=2 NKI GatedDeltaNet recurrence (FP16-matmul + FP32 state)
│   ├── nki_attn.py    # Fused LNC=2 NKI Flash-Decoding GQA (quadrant-packed 128x128 softmax)
│   ├── nki_codec.py   # Fused LNC=2 NKI 3-block VibeVoice Codec kernels (128-part packed + C=256)
│   ├── lm.py          # NKI + Split-GDN/Attn static-shape compiled LM + MeanFlow Head
│   ├── codec.py       # Compiled static-shape batched VibeVoice encoder/decoder (NKI Stages 0..3)
│   ├── engine.py      # HaruNeuronEngine (continuous multi-session slot manager)
│   └── dp_pool.py     # HaruDPPool (multi-process 4-core data-parallel pool for trn2.3xlarge)
├── bench/
│   ├── parity_c1.py         # C=1 Trainium2 vs CPU BF16 parity & latency gate
│   ├── sweep_concurrency.py # Subprocess-isolated concurrency sweep to KV-cache OOM
│   ├── bench_4core_chip.py  # Simultaneous 4-core DP4 & 2xLM+2xCodec pipelined benchmark
│   └── results/             # Merlin Scorecard JSON (no raw sweep JSONs committed)
└── tests/
    ├── test_reference_cpu.py
    └── test_server_cpu.py
```

## Key Trainium2 Engineering Decisions

1. **Fused LNC=2 NKI GatedDeltaNet Recurrence (`neuron/nki_gdn.py`):**
   `neuron-explorer` showed PyTorch `gdn_rec` (×24 layers) spilled `361 MB/layer` to HBM (`25%` MBU, `52.0 ms` at `B=48`). Our custom LNC=2 NKI kernel stores `S` as `[B, 2, 128 (Dk), 16*128 (Dv)]` FP32 (one contiguous 1 MiB DMA/row/core, triple-buffered), uses `m_u / m_o` algebraic fusion, exploits GQA key sharing (`Hk=16, Hv=32`), and casts TensorE operands to FP16 (10-bit mantissa, FP32 PSUM accum) while preserving full IEEE FP32 recurrent state. Cuts `gdn_rec` from `52.0 ms → 13.8 ms` at `B=48` and `~87 ms → 20.7 ms` at `B=80` (~4x speedup).
2. **Split FullAttn + Fused LNC=2 NKI Flash-Decoding GQA (`neuron/nki_attn.py`):**
   Splitting `attn_pre` and `attn_post` out of the full-attention graph eliminates `30.5 ms` of fused-layer SBUF spills. Our custom LNC=2 Flash-Decoding GQA kernel streams full-`S` K (`[B, 2, 2, 128, 2*4096]`) and V (`[B, 2, 2, 128, 32*256]`) in two contiguous 2 MiB DMAs (16 KiB/partition, double-buffered in SBUF), and packs the 4 query heads across all 4 × 32-partition quadrants (`[128, 128]`) so causal masking, single-pass FP32 softmax, and probability transpose use 100% of VectorE/ScalarE — reaching `451 GB/s` (`2.30 ms/L` at `B=48`, `2.98 ms/L` at `B=80`).
3. **Fused LNC=2 NKI VibeVoice Codec (`neuron/nki_codec.py`, `neuron/codec.py`, `codec.py`):**
   - Profiling showed Stages 0..3 (`C=32/T=3200`, `C=64/T=1600`, `C=128/T=800`, `C=256/T=200` × 3 blocks × Enc/Dec = 24 blocks) accounted for `74%` (`43.5 / 59.0 ms`) of Codec latency at `B=24`.
   - `codec_stage3_packed_v2_kernel` (`C in {32, 64, 128}`, `T_TILE=400`, `grid=[2]`) packs `G = 128 // C` batch rows onto all 128 partitions simultaneously (`G=4` for `C=32`, `G=2` for `C=64`, `G=1` for `C=128`) using block-diagonal `ones_blk [128, 128]` and zero-padded `[128, 128]` FFN weights (all anchored at partition 0), uses ScalarE `nisa.activation(op=nl.rsqrt)`, and fuses all 3 consecutive `CodecBlock`s in SBUF with zero transposes. `codec_stage3_c256_v2_kernel` fuses Stage 3 (`C=256`, split as `2x128`, `T=200` single tile) in SBUF.
   - Non-NKI stages retain exact `torch.matmul` + overlap-add for `CausalConvTranspose1d` (avoids `[NCC_IDLO901]` crash at `B > 1`), 7-tap shift-mul-add depthwise conv, and `F.linear` + overlap-add strided downsampling.
   - Cuts Stages 0..3 by **`4.15x`** (`43.50 ms → 10.47 ms` at `B=24`) and full Codec by **`3.89x–4.67x`** (`B=48`: `151.1 → 38.9 ms`; `B=64`: `212.5 → 45.5 ms`, `0.71 ms/sess` / `187–200` RT sessions/core) with `41–50 dB` SNR.
4. **NRT Execution Queue Management:**
   Setting `NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=63` and inserting two mid-step `wait(h)` drains (blocks 2 and 5, every 36 ops) keeps queued launches safely under NRT's 63-deep queue cap across 96 ops/step.
5. **Single-Chip Core Allocation (`trn2.3xlarge`, 4 LNC=2 Cores):**
   - `DP4 Combined` (`B=48/core`): **192 real-time full-duplex sessions at `130.3 ms` (`p90=131.1 ms`, `1476.4 fps`)** — zero pipeline latency, **6x baseline DP4**.
   - `Pipe 3x LM (B=64) + 1x NKI Codec (3x64)`: **192 real-time full-duplex sessions at `128.3 ms` (`1496.7 fps`)** (`107.7 ms` LM / `128.3 ms` Codec).
   - `DP4 Combined` (`B=64/core`): **256 max combined sessions at `166.2 ms` (`1544.9 fps`)** (OOM at `C=288`).
   - `DP4 LM-only` (`B=80/core`): **320 real-time LM+Head sessions at `128.9 ms`** (`2542.7 fps`, all HBM-fitting sessions real-time; KV OOM at `C=352`).
