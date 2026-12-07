# Task: FLUX 3 Action DROID action-chunk step (`wam-chunk-step-flux3-action-7b-droid-trn2-nc1`)

MegaBench case run on one logical Trainium2 NeuronCore (LNC=2, 24 GiB). The whole timed step must be ONE
NKI kernel call; correctness is checked against a CPU FP32 oracle on 3 fresh seeds (synthetic weights at
the released geometry). The vendored reference (`reference/megabench/tasks/flux3_action.py`) defines it:

Black Forest Labs FLUX 3 Action (DROID): one action chunk at batch 1.

FLUX 3 Action is a 7B world action model: one DiT denoises the next 2.1 s of
video latents and the 32 robot actions that produce them, jointly, from a text
instruction, the current camera frame and the robot state. This task follows
the released ``black-forest-labs/flux-3-action-droid`` inference path of
https://github.com/black-forest-labs/flux-action (``policy._sample`` with the
``DROID_INFERENCE_SETTINGS``; code Apache-2.0).

Untimed fixture (synthetic): the Qwen3-VL-4B text contexts of the caption and of
the empty CFG-null caption (8 stacked hidden layers, 20,480 wide, padded to a
multiple of 80 tokens), the video-VAE latent of the current DROID camera
composite (96 channels on a 17x20 grid), the normalized robot state, the
initial noise, and BF16 weights at the released geometry. The text encoder,
the VAE and all host-side pre/post-processing (resize, normalization, gripper
flip) are outside the step.

Timed step: ``denoise_steps`` steps of Cosmos UniPC (order 2, bh2, predict-x0)
on a rational-shifted sigma grid. Each step evaluates the DiT twice, with the
caption and with the null caption, and combines the velocities per stream:
``uc + g * (c - uc)`` (video g = 4, action g = 1). One DiT evaluation:

* five token streams: text (L tokens), video (8 future latent frames, 2,720
  tokens), video_cond (the current frame, 340 tokens), action (32 tokens) and
  action_cond (the state, 1 token), each with its own input projection;
* a per-stream timestep condition ``time_in(sincos(1000 t))``: video and action
  use the step's t, the conditioning streams and text use t = 0 (the
  ``vector`` input of the DiT is zero and ``vector_in`` has no bias, so it adds
  nothing and is omitted);
* ``mode_depth`` mode blocks per stream (attention within the stream), then
  ``single_depth`` joint blocks over the concatenation of all five streams,
  every block a pre-LayerNorm adaLN block with parallel attention and gated
  SiLU MLP: ``x + gate * (attn_out(attn) + mlp_out(silu(a) * b))``. adaLN
  shift/scale/gate come from one modulation per stream and stack (early /
  joint), shared by all blocks of the stack. Q and K get per-head RMSNorm,
  then interleaved 4-axis RoPE (t, h, w, l; 32 dims each, theta 10^4) from
  integer position ids. Attention is unmasked;
* an adaLN final layer and output projection for the video and action streams.

The solver state is FP32 and is cast to BF16 at the model boundary, as in
``policy._sample``. Outputs: the action chunk in model units divided by the
action scale (``policy._sample``'s return value) and the denoised video latent
tokens. Precision follows the BF16 reference DiT: BF16 weights and
activations; RMSNorm, RoPE and the softmax reduction in FP32. Attention is
MegaBench's eager form (BF16 scores and probabilities, FP32 softmax) where
upstream calls SDPA.

Grade of this kernel (trusted evaluator, 20 reps): pass, **1748.8 ms** p50 vs 9790.9 ms for the eager
PyTorch reference on the same core (5.60x); see `grade-trn2-nc1.json`. Serving runs it with the VAE
encoder on the same core (`FLUX3_JSTACK=20`, 1917 ms) and with the softmax offset cap that the real
weights need (see the stack README).
