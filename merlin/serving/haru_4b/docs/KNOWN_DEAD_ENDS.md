# Known Dead Ends & Trainium2 Lessons (`merlin/serving/haru_4b`)

Hardware-verified pitfalls discovered during the `higurashi-ai/Haru-4B` bring-up on `trn2.3xlarge` (`neuronx-cc 2.29`, `libtorch-neuronx-lite 2.13`, `nrt 2.36`, LNC=2):

1. **`F.conv_transpose1d` fails `neuronx-cc` at `B > 1` (`[NCC_IDLO901]`):**
   - Compiling VibeVoice `Decoder` with `F.conv_transpose1d` succeeded at `B=1` but failed at `B >= 2` with `DataLocalityOpt assertion error: macro does not contain all axis!`.
   - **Resolution:** Replaced `CausalConvTranspose1d` (`kernel = 2 * stride`) with an exact `torch.matmul` + overlap-add formulation in `codec.py`. Works for all `B >= 1` and improved `B=1` decode from `4.84 ms` to `4.44 ms`.

2. **Fusing GatedDeltaNet recurrence (`[B, 32, 128, 128]` FP32) with BF16 projections/MLP causes a 6x–16x SBUF-spill cliff at `B >= 4`:**
   - A 4-layer fused `HybridBlock4Step` ran in `38.9 ms` (`B=1`) and `57.9 ms` (`B=2`), then collapsed to `386.5 ms` (`B=4`) and `792.4 ms` (`B=8`). Even a single fused GDN layer took `6.09 ms` (`146 ms` ×24) at `B=4`.
   - **Resolution:** Split GDN into `gdn_pre`, `gdn_rec` (VectorE mul-reduce `(s * k).sum(-1)`), and `gdn_post`. Dropped `B=4` LM latency from `386.5 ms` -> **`40.0 ms` (9.65x)** and `B=8` from `792.4 ms` -> **`49.8 ms` (15.9x)**, enabling up to `B=48` real-time LM concurrency on 1 core.

3. **Codec `B=32` spills relative to `2 × B=16` microbatches:**
   - VibeVoice Codec throughput peaks at `B=16` (`46.32 ms` = `2.90 ms/session`, `46.1 sessions / 133 ms`), whereas `B=32` takes `112.26 ms` (`3.51 ms/session`). Microbatching at `codec_microbatch <= 16` is both faster and keeps codec activation HBM bounded so KV cache dominates HBM scaling.

4. **Non-contiguous codec conv state slices force Dynamo recompilation on step 1:**
   - Returning `x[..., -context:]` / `y[..., n:]` without `.contiguous()` caused different strides between step 0 (`init_state`) and step 1, doubling compile time. Always return `.contiguous()` on recurrent states.

5. **Eager dtype casts & indexed writes on `neuron` tensors under `libtorch-neuronx-lite`:**
   - `tensor.to(dev, BF16)` and `neuron_tensor.float().cpu()` fail eager-mode dtype assertions; always cast on host (`tensor.to(BF16).contiguous().to(dev)` and `neuron_tensor.cpu().float()`).
   - Eager `tensor.zero_()` / `tensor[slot] = 0` on inference tensors outside `torch.inference_mode()` fails; use a tiny compiled mask kernel for GDN state resets and skip KV-cache zeroing entirely (`slots < pos` masks old entries).

6. **Sysfs logical-to-physical NeuronCore mapping on `trn2.3xlarge`:**
   - `NEURON_RT_VISIBLE_CORES=0` does not always map to physical cores `0,1` (observed on physical cores `4,5`). Aggregate across all 8 physical cores of `neuron0` for accurate HBM accounting.

7. **NKI FP32 `nc_matmul` expansion & pure-VectorE/GpSimd traps (`neuron/nki_gdn.py`):**
   - On Trainium2, `nc_matmul` with `nl.float32` operands expands ~3.7x on TensorE (`1.04 ms` device time at `B=48`, 96% TensorE active); `nl.tfloat32` is rejected by `nisa.matmul` MLIR verification (`!nisa.float32r`); moving 128×128 contractions to VectorE + GpSimd was 2x slower (`4.0 ms` at `B=80`) because GpSimd has low throughput.
   - **Resolution:** Keep recurrent state `S` in full IEEE FP32 while casting TensorE matmul operands (`S`, `k`, `mv`, `u`) to `nl.float16` (10-bit mantissa, FP32 PSUM accumulation). Hits `0.58 ms` at `B=48` and `0.86 ms` at `B=80` with `s_max_err <= 3.16e-4`.

8. **NKI 4-partition softmax under-utilization (`neuron/nki_attn.py`):**
   - Running GQA (`rep=4`) softmax over `[4, 4096]` used only 4/128 VectorE partitions (3.1%), bottlenecking at `3.86 ms` VectorE time at `B=80` (`226 GB/s`).
   - **Resolution:** Quadrant-pack all 4 query heads into `[128 (4×32 tiles), 128 (s_tile)]` with all reductions/broadcasts anchored at partition 0 (avoiding cross-quadrant AP conflicts `[NCC_IIGCA117]`). Cut `B=80` `nki_attn` from `5.93 ms` → **`2.98 ms` (`451 GB/s`)**.

9. **Channels-last `[B, T, C]` Codec slower than `[B, C, T]` shift-mul-add (`codec.py`):**
   - Rewriting the entire VibeVoice Codec in `[B, T, C]` eliminated per-block transposes but regressed `B=24` from `59.0 ms` to `65.4 ms` because `neuronx-cc` lowers 7-tap depthwise shift-mul-add more efficiently with contiguous `T` (`[B, C, T]`). Keeping `[B, C, T]` and replacing Stages 0..3 with fused LNC=2 NKI kernels (`neuron/nki_codec.py`) cut `B=24` to `25.09 ms` and `B=64` to `45.53 ms`.

10. **NKI Codec GpSimd `rsqrt`, batch-padding multiple of 8, and `B=64 → B=80` spill cliff (`neuron/nki_codec.py`):**
    - Using `engine=nisa.gpsimd_engine` for `rsqrt` and running `C=32`/`C=64` on only 32/64 of 128 partitions left Stages 0..3 at `24.16 ms` at `B=24`. Switching to ScalarE `nisa.activation(op=nl.rsqrt)` + packing `G = 128 // C` batch rows onto all 128 partitions cut Stages 0..3 to `10.47 ms` (`2.31x` faster) with identical `41–43 dB` BF16 SNR.
    - Because Stage 0 (`C=32`) packs `G=4` rows per LNC=2 core (`unit = 2*G = 8`), choose Codec microbatches divisible by 8: in `Pipe 3x LM + 1x Codec`, `3×64=192` (`128.28 ms`, RT) ran **faster** than `3×60=180` (`134.20 ms`, padded to 64 + concat overhead).
    - Non-NKI stages (Stages 4..6 / down / up) hit a compiler spill cliff between `B=64` (`45.53 ms`, `0.71 ms/sess`) and `B=80` (`80.52 ms`, `1.01 ms/sess`), making `B=64` (or `B=48` for DP4) the optimal Codec microbatch size.
