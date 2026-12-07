"""Black Forest Labs FLUX 3 Action (DROID): one action chunk at batch 1.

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
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..cases import Case
from .common import attention, fill_layer_weights, random_norm, random_weight

ROPE_THETA = 10_000
TIME_DIM = 256
TRAIN_TIMESTEPS = 1000
EPS = 1e-6
# Stream order of the joint sequence ([txt, then the DiT's ``sequence`` order]).
CONTENT = ("video", "video_cond", "action", "action_cond")
STREAMS = ("txt",) + CONTENT


# ---- geometry ---------------------------------------------------------------------------------
def _check(case: Case) -> None:
    p = case.params
    if p["batch"] != 1:
        raise ValueError("FLUX 3 Action task is defined at batch 1")
    if p["hidden"] != p["heads"] * p["head_dim"] or p["head_dim"] % 8:
        raise ValueError("head_dim must split into four even RoPE axes")


def stream_tokens(case: Case) -> dict[str, int]:
    p = case.params
    grid = p["latent_height"] * p["latent_width"]
    return {"txt": p["text_tokens"], "video": p["pred_frames"] * grid, "video_cond": grid,
            "action": p["chunk"], "action_cond": 1}


def channels(case: Case) -> dict[str, int]:
    p = case.params
    return {"video": p["latent_channels"], "video_cond": p["latent_channels"],
            "action": p["action_dim"], "action_cond": p["action_dim"]}


def times_to_ids(seconds: torch.Tensor) -> torch.Tensor:
    """``positional.times_to_ids``: FP32 seconds -> centisecond ids (``t * 1000 // 10``)."""
    return (seconds * 1000 // 10).to(torch.int64)


def position_ids(case: Case, text_tokens: int) -> dict[str, torch.Tensor]:
    """``(t, h, w, l)`` ids per stream, as ``positional.prc_*`` and ``packing.*_time_ids`` build them."""
    p = case.params
    fps, hh, ww = float(p["fps"]), p["latent_height"], p["latent_width"]
    zero = torch.zeros(1, dtype=torch.int64)

    def grid(t_ids: torch.Tensor) -> torch.Tensor:
        return torch.cartesian_prod(t_ids, torch.arange(hh), torch.arange(ww), zero)

    # Predicted latent frame i (1-based) sits at video frame 4i: i * 4 / fps seconds.
    video_t = times_to_ids(torch.arange(1, 1 + p["pred_frames"]).float() * 4 / fps)
    # Action k (0-based) produces frame k + 1: (k + 1) / fps seconds.
    action_t = times_to_ids((torch.arange(p["chunk"]).float() + 1) / fps)
    return {
        "txt": torch.cartesian_prod(zero, zero, zero, torch.arange(text_tokens)),
        "video": grid(video_t),
        "video_cond": grid(times_to_ids(torch.zeros(1))),
        "action": torch.cartesian_prod(action_t, zero, zero, zero),
        "action_cond": torch.cartesian_prod(times_to_ids(torch.zeros(1)), zero, zero, zero),
    }


def rope_table(ids: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``EmbedND``: per axis ``ids * theta^(-2j/axis)`` in FP64, cos/sin to FP32: [L, head_dim/2]."""
    axis = head_dim // 4
    omega = 1.0 / (ROPE_THETA ** (torch.arange(0, axis, 2, dtype=torch.float64) / axis))
    phase = torch.cat([ids[:, i].double()[:, None] * omega[None] for i in range(4)], -1)
    return phase.cos().float(), phase.sin().float()


def apply_rope(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate interleaved pairs (2j, 2j+1) of x [L, H, D] in FP32, as ``transformer.apply_rope``."""
    cos, sin = (t.to(x.device)[:, None, :] for t in table)
    pairs = x.float().unflatten(-1, (-1, 2))
    x0, x1 = pairs[..., 0], pairs[..., 1]
    out = torch.stack((cos * x0 - sin * x1, sin * x0 + cos * x1), -1)
    return out.flatten(-2).to(x.dtype)


# ---- sampler ----------------------------------------------------------------------------------
def schedule(steps: int, shift: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``sampling.cosmos_unipc_schedule``: FP32 sigmas (with the final 0) and integer model ticks."""
    sigma_max = np.float32(1.0 - 1.0 / TRAIN_TIMESTEPS).item()
    sigmas = np.linspace(sigma_max, 0.0, steps + 1).copy()[:-1]
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    ticks = torch.from_numpy((sigmas * TRAIN_TIMESTEPS).astype(np.int64))
    return torch.from_numpy(np.concatenate([sigmas, [0.0]]).astype(np.float32)), ticks


def _bh_coefficients(h: torch.Tensor, rks: list[torch.Tensor], order: int, *, corrector: bool):
    """``sampling._bh_coefficients`` (bh2, predict-x0)."""
    hh = -h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1.0
    b_h = torch.expm1(hh)
    rks_t = torch.stack(list(rks) + [torch.ones_like(h)])
    rows, rhs = [], []
    factorial_i = 1
    for i in range(1, order + 1):
        rows.append(torch.pow(rks_t, i - 1))
        rhs.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1.0 / factorial_i
    if corrector:
        rhos = (torch.tensor([0.5]) if order == 1
                else torch.linalg.solve(torch.stack(rows), torch.stack(rhs)).float())
    elif order == 2:
        rhos = torch.tensor([0.5])
    else:
        rhos = None
    return h_phi_1, b_h, rhos


def unipc(samples: dict[str, torch.Tensor], predict, steps: int, shift: float) -> dict[str, torch.Tensor]:
    """``sampling.cosmos_unipc_order2``: UniP predictor plus UniC corrector, one model call per step."""
    keys = list(samples)
    sigmas, ticks = schedule(steps, shift)
    order_max, outputs, lower, last, this_order = 2, [None, None], 0, None, 1

    def lam(s: torch.Tensor) -> torch.Tensor:
        return torch.log(1.0 - s) - torch.log(s)

    for step, tick in enumerate(ticks):
        velocity = predict(samples, int(tick))
        sigma = sigmas[step]
        x0 = {k: samples[k].float() - sigma * velocity[k].float() for k in keys}
        if step > 0 and last is not None:  # corrector with the previous step's order
            sig_t, sig_s0 = sigmas[step], sigmas[step - 1]
            alpha_t, h = 1.0 - sig_t, lam(sig_t) - lam(sig_s0)
            prev, rks, hist = outputs[-1], [], []
            for i in range(1, this_order):
                rk = (lam(sigmas[step - (i + 1)]) - lam(sig_s0)) / h
                rks.append(rk)
                hist.append({k: (outputs[-(i + 1)][k] - prev[k]) / rk for k in keys})
            h_phi_1, b_h, rhos = _bh_coefficients(h, rks, this_order, corrector=True)
            corrected = {}
            for k in keys:
                base = sig_t / sig_s0 * last[k].float() - alpha_t * h_phi_1 * prev[k]
                residual = sum(rhos[i] * d[k] for i, d in enumerate(hist)) if hist else 0.0
                corrected[k] = (base - alpha_t * b_h * (residual + rhos[-1] * (x0[k] - prev[k]))).to(samples[k].dtype)
            samples = corrected
        outputs = [outputs[1], x0]
        this_order = min(order_max, len(ticks) - step, lower + 1)
        last = samples
        sig_t, sig_s0 = sigmas[step + 1], sigmas[step]  # predictor
        alpha_t, h = 1.0 - sig_t, lam(sig_t) - lam(sig_s0)
        latest, rks, hist = outputs[-1], [], []
        for i in range(1, this_order):
            rk = (lam(sigmas[step - i]) - lam(sig_s0)) / h
            rks.append(rk)
            hist.append({k: (outputs[-(i + 1)][k] - latest[k]) / rk for k in keys})
        h_phi_1, b_h, rhos = _bh_coefficients(h, rks, this_order, corrector=False)
        predicted = {}
        for k in keys:
            base = sig_t / sig_s0 * samples[k].float() - alpha_t * h_phi_1 * latest[k]
            if hist:
                base = base - alpha_t * b_h * sum(rhos[i] * d[k] for i, d in enumerate(hist))
            predicted[k] = base.to(samples[k].dtype)
        samples = predicted
        lower = min(lower + 1, order_max)
    return samples


# ---- inputs -----------------------------------------------------------------------------------
def make_weights(case: Case, gen: torch.Generator, device: str) -> dict[str, torch.Tensor]:
    """BF16 DiT weights. Stacks are [stream, depth, ...] (stream order ``STREAMS``) or [depth, ...]."""
    p = case.params
    d, mlp, depth, single, hd = p["hidden"], p["mlp_hidden"], p["mode_depth"], p["single_depth"], p["head_dim"]
    s = len(STREAMS)
    values = {f"emb_{m}": random_weight(gen, device, (d, c), c) for m, c in channels(case).items()}
    values["txt_in"] = random_weight(gen, device, (d, p["context_dim"]), p["context_dim"])
    values["time_in1"] = random_weight(gen, device, (d, TIME_DIM), TIME_DIM)
    values["time_in2"] = random_weight(gen, device, (d, d), d)
    # One adaLN modulation (shift, scale, gate) per stream for the mode stack and the joint stack.
    values["early_mod"] = fill_layer_weights(gen, device, (s, 3 * d, d), d)
    values["single_mod"] = fill_layer_weights(gen, device, (s, 3 * d, d), d)

    def stack(prefix: str, count: int, shape_of) -> None:
        for name, rows, cols in (("wq", d, d), ("wk", d, d), ("wv", d, d), ("wo", d, d),
                                 ("mlp_in", 2 * mlp, d), ("mlp_out", d, mlp)):
            values[f"{prefix}_{name}"] = fill_layer_weights(gen, device, (count, rows, cols), cols).view(
                *shape_of, rows, cols)
        values[f"{prefix}_q_norm"] = random_norm(gen, device, (*shape_of, hd))
        values[f"{prefix}_k_norm"] = random_norm(gen, device, (*shape_of, hd))

    stack("mode", s * depth, (s, depth))
    stack("single", single, (single,))
    for m in ("video", "action"):  # the conditioning streams' heads are discarded upstream
        values[f"final_mod_{m}"] = random_weight(gen, device, (2 * d, d), d)  # shift rows, then scale rows
        values[f"final_{m}"] = random_weight(gen, device, (channels(case)[m], d), d)
    return values


def make_inputs(case: Case, seed: int, device: str) -> dict[str, torch.Tensor]:
    _check(case)
    p = case.params
    tokens = stream_tokens(case)
    with torch.no_grad():
        gen = torch.Generator(device=device).manual_seed(seed)
        values = make_weights(case, gen, device)
        g = torch.Generator(device=device).manual_seed(seed ^ 0xF1A3)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=g, device=device)

        values.update(
            text=randn(p["text_tokens"], p["context_dim"]).to(torch.bfloat16),
            null_text=randn(p["null_text_tokens"], p["context_dim"]).to(torch.bfloat16),
            video_cond=randn(tokens["video_cond"], p["latent_channels"]).to(torch.bfloat16),
            # Normalized, gripper-flipped joint state (radians; gripper in [0, 1]).
            state=0.5 * randn(p["action_dim"]),
            video_noise=randn(tokens["video"], p["latent_channels"]),
            action_noise=randn(p["chunk"], p["action_dim"]),
        )
    return values


# ---- model ------------------------------------------------------------------------------------
def time_condition(values: dict[str, torch.Tensor], t: float, device) -> torch.Tensor:
    """``embed_timesteps``: sincos(1000 t) over 128 FP32 frequencies, BF16 time MLP (no biases)."""
    time = torch.full((1,), t, dtype=torch.float32, device=device) * 1000.0
    half = TIME_DIM // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=device) / half)
    args = time[:, None] * freqs[None]
    emb = torch.cat((torch.cos(args), torch.sin(args)), -1).to(torch.bfloat16)
    return (F.silu(emb @ values["time_in1"].T) @ values["time_in2"].T)[0]


def modulation(weight: torch.Tensor, vec: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (F.silu(vec) @ weight.T).chunk(3, -1)


def block(x: torch.Tensor, mods: list[tuple[torch.Tensor, ...]], lengths: list[int],
          table: tuple[torch.Tensor, torch.Tensor], w: dict[str, torch.Tensor], heads: int) -> torch.Tensor:
    """``ModeBlock`` / ``SingleStreamBlock``: x [L, D] split into segments with their own adaLN."""
    d = x.shape[-1]
    normed = F.layer_norm(x, (d,), eps=EPS)
    xm = torch.cat([(1 + scale) * part + shift
                    for (shift, scale, _), part in zip(mods, normed.split(lengths), strict=True)])
    q, k, v = ((xm @ w[name].T).unflatten(-1, (heads, -1)) for name in ("wq", "wk", "wv"))
    hidden = xm @ w["mlp_in"].T
    q = _qk_norm(q, w["q_norm"])
    k = _qk_norm(k, w["k_norm"])
    mixed = attention(apply_rope(q, table), apply_rope(k, table), v).flatten(-2)
    gate_in, up = hidden.chunk(2, -1)
    out = mixed @ w["wo"].T + (F.silu(gate_in) * up) @ w["mlp_out"].T
    return x + torch.cat([gate * part for (_, _, gate), part in zip(mods, out.split(lengths), strict=True)])


def _qk_norm(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``RMSNorm`` over head_dim in FP32, cast back, then the BF16 learned scale."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)).to(x.dtype) * scale


def final_layer(x: torch.Tensor, vec: torch.Tensor, mod: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    shift_w, scale_w = mod.chunk(2)
    s = F.silu(vec)
    x = F.layer_norm(x, (d,), eps=EPS) * ((s @ scale_w.T) + 1) + s @ shift_w.T
    return x @ proj.T


def velocity(case: Case, values: dict[str, torch.Tensor], context: torch.Tensor,
             content: dict[str, torch.Tensor], t: float) -> dict[str, torch.Tensor]:
    """One DiT evaluation: BF16 velocities of the video and action streams."""
    p = case.params
    heads, device = p["heads"], context.device
    tokens = {"txt": context @ values["txt_in"].T}
    tokens |= {m: content[m] @ values[f"emb_{m}"].T for m in CONTENT}
    noisy = time_condition(values, t, device)
    clean = time_condition(values, 0.0, device)
    vec = {m: noisy if m in ("video", "action") else clean for m in STREAMS}
    early = {m: modulation(values["early_mod"][i], vec[m]) for i, m in enumerate(STREAMS)}
    joint = {m: modulation(values["single_mod"][i], vec[m]) for i, m in enumerate(STREAMS)}
    ids = position_ids(case, context.shape[0])
    tables = {m: rope_table(ids[m], p["head_dim"]) for m in STREAMS}

    for depth in range(p["mode_depth"]):
        for i, m in enumerate(STREAMS):
            w = {k: values[f"mode_{k}"][i, depth] for k in ("wq", "wk", "wv", "wo", "mlp_in", "mlp_out",
                                                           "q_norm", "k_norm")}
            tokens[m] = block(tokens[m], [early[m]], [tokens[m].shape[0]], tables[m], w, heads)

    lengths = [tokens[m].shape[0] for m in STREAMS]
    x = torch.cat([tokens[m] for m in STREAMS])
    table = tuple(torch.cat([tables[m][j] for m in STREAMS]) for j in range(2))
    for layer in range(p["single_depth"]):
        w = {k: values[f"single_{k}"][layer] for k in ("wq", "wk", "wv", "wo", "mlp_in", "mlp_out",
                                                       "q_norm", "k_norm")}
        x = block(x, [joint[m] for m in STREAMS], lengths, table, w, heads)
    parts = dict(zip(STREAMS, x.split(lengths), strict=True))
    return {m: final_layer(parts[m], noisy, values[f"final_mod_{m}"], values[f"final_{m}"])
            for m in ("video", "action")}


def reference(case: Case, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    _check(case)
    p = case.params
    guidance = {"video": float(p["video_guidance"]), "action": float(p["action_guidance"])}
    scale = float(p["action_scale"])
    fixed = {"video_cond": values["video_cond"],
             "action_cond": (values["state"][None] * scale).to(torch.bfloat16)}

    def predict(samples: dict[str, torch.Tensor], tick: int) -> dict[str, torch.Tensor]:
        t = float(tick) / TRAIN_TIMESTEPS
        content = {m: x.to(torch.bfloat16) for m, x in samples.items()} | fixed
        null = velocity(case, values, values["null_text"], content, t)
        cond = velocity(case, values, values["text"], content, t)
        return {m: (null[m] + guidance[m] * (cond[m] - null[m])).float() for m in samples}

    out = unipc({"video": values["video_noise"], "action": values["action_noise"]}, predict,
                p["denoise_steps"], float(p["sampler_shift"]))
    return {"actions": out["action"] / scale, "video_latent": out["video"]}


# ---- work -------------------------------------------------------------------------------------
def step_flops(case: Case) -> dict[str, int]:
    """Matmul FLOPs of one chunk as the reference computes it (two CFG passes per step)."""
    p = case.params
    d, mlp, steps = p["hidden"], p["mlp_hidden"], p["denoise_steps"]
    per_token = 2 * (4 * d * d + 3 * mlp * d)  # q, k, v, out and the gated MLP

    def attn(n: int) -> int:
        return 4 * n * n * d  # QK^T and PV

    mode = joint = attention = 0
    for txt in (p["text_tokens"], p["null_text_tokens"]):
        counts = stream_tokens(case) | {"txt": txt}
        total = sum(counts.values())
        mode += p["mode_depth"] * per_token * total
        attention += p["mode_depth"] * sum(attn(n) for n in counts.values()) + p["single_depth"] * attn(total)
        joint += p["single_depth"] * per_token * total
    return {"mode_blocks": steps * mode, "joint_blocks": steps * joint, "attention": steps * attention}
