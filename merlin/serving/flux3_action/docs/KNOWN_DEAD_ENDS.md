# Known dead ends (FLUX 3 Action serving)

- **Gather-based neighborhood attention in the VAE encoder** (25 `index_select`s of K/V per layer):
  `torch.compile(backend="neuron")` spent > 20 min in neuronx-cc without finishing. The banded dense form under a
  static mask (`engine/vae.py`) compiles in ~4 min and matches to BF16 rounding.
- **BF16 scores in the banded VAE attention**: no faster than FP32 (5.2 vs 5.3 ms per stage-2 block), less
  accurate. Masked `F.scaled_dot_product_attention` is 25-30 % faster on stages 2-3, not on stage 0; used where the
  band has <= 4k tokens.
- **Encoding BFL's 45-frame repeated clip**: unnecessary; the encoder is causal in time, a single frame gives the
  same latent (3e-7 relative, FP32).
- **The DiT-only kernel's full transposed stacks (`JSTACK = 28`) with the VAE on the same core**: the kernel NEFF
  fails to load ("Failed to allocate resource"). 20 or 24 layers fit; 24 is only 10 ms faster.
- **Async (stream-while-inferring) control at > 1.07 s latency**: the robot moves 3 % of the time at 2.03 s;
  use sync (`select_action`) execution until the latency is below 16 ticks.
