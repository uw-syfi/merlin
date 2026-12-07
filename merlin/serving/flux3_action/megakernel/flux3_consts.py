"""Host-side constants of one FLUX-3 action chunk step.

Everything here depends only on the case geometry (never on inputs or
weights): token layouts, the UniPC combination coefficients, the sincos time
features of every model tick, and the RoPE cos/sin tables.  The math mirrors
reference/megabench/tasks/flux3_action.py exactly (it calls its functions).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

STREAMS = ("txt", "video", "video_cond", "action", "action_cond")


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass
class Geometry:
    D: int
    NH: int
    HD: int
    F: int
    CTX: int
    LTXT: int
    C_V: int
    C_A: int
    n: dict            # tokens per stream
    mode_depth: int
    single_depth: int
    steps: int
    g_video: float
    g_action: float
    action_scale: float
    # joint layout: rows of each stream in the concatenated sequence
    joff: dict
    JN: int            # valid joint tokens
    JT: int            # joint tiles
    # mode layout: every stream padded to whole 128-row tiles; txt twice (null ctx, cond ctx)
    moff: dict         # keys: txt0, txt1, video, video_cond, action, action_cond
    R: int             # rows of every activation scratch buffer (both layouts fit)
    VR: int            # padded video rows (tiles of 128)
    AR: int            # padded action rows


def geometry(params: dict) -> Geometry:
    p = params
    grid = p["latent_height"] * p["latent_width"]
    n = {"txt": p["text_tokens"], "video": p["pred_frames"] * grid, "video_cond": grid,
         "action": p["chunk"], "action_cond": 1}
    assert p["null_text_tokens"] == p["text_tokens"]
    joff, r = {}, 0
    for m in STREAMS:
        joff[m] = r
        r += n[m]
    JN = r
    JT = cdiv(JN, 128)
    moff, r = {}, 0
    for key, m in (("txt0", "txt"), ("txt1", "txt"), ("video", "video"), ("video_cond", "video_cond"),
                   ("action", "action"), ("action_cond", "action_cond")):
        moff[key] = r
        r += cdiv(n[m], 128) * 128
    MR = r
    VR = cdiv(n["video"], 128) * 128
    AR = cdiv(n["action"], 128) * 128
    # the final layers read whole tiles starting at the video / action rows of the joint layout
    JR = max(JT * 128, joff["video"] + VR, joff["action"] + AR)
    R = max(MR, cdiv(JR, 128) * 128)
    return Geometry(D=p["hidden"], NH=p["heads"], HD=p["head_dim"], F=p["mlp_hidden"],
                    CTX=p["context_dim"], LTXT=p["text_tokens"], C_V=p["latent_channels"],
                    C_A=p["action_dim"], n=n, mode_depth=p["mode_depth"], single_depth=p["single_depth"],
                    steps=p["denoise_steps"], g_video=float(p["video_guidance"]),
                    g_action=float(p["action_guidance"]), action_scale=float(p["action_scale"]),
                    joff=joff, JN=JN, JT=JT, moff=moff, R=R, VR=VR, AR=AR)


def unipc_coefficients(params: dict, ref) -> torch.Tensor:
    """[steps + 1, 1 + steps] FP32: model input of step s (and the final output, row `steps`) as
    a linear combination of the initial noise and the CFG velocities of the earlier steps.

    The UniPC update in ``ref.unipc`` is linear in the noise and the velocities, so running it on
    basis vectors yields the exact coefficients of each combination."""
    steps = params["denoise_steps"]
    dim = 1 + steps
    rows = []

    def predict(samples, tick):
        s = len(rows)
        rows.append(samples["x"].clone())
        v = torch.zeros(dim, dtype=torch.float32)
        v[1 + s] = 1.0
        return {"x": v}

    e0 = torch.zeros(dim, dtype=torch.float32)
    e0[0] = 1.0
    out = ref.unipc({"x": e0}, predict, steps, float(params["sampler_shift"]))
    rows.append(out["x"].clone())
    return torch.stack(rows)


def time_features(params: dict, ref) -> torch.Tensor:
    """[steps + 1, 256] BF16 sincos(1000 t) features: the ticks of every step, then t = 0."""
    _, ticks = ref.schedule(params["denoise_steps"], float(params["sampler_shift"]))
    ts = [float(int(t)) / ref.TRAIN_TIMESTEPS for t in ticks] + [0.0]
    half = ref.TIME_DIM // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    feats = []
    for t in ts:
        time = torch.full((1,), t, dtype=torch.float32) * 1000.0
        args = time[:, None] * freqs[None]
        feats.append(torch.cat((torch.cos(args), torch.sin(args)), -1).to(torch.bfloat16)[0])
    return torch.stack(feats)


def build_constants(params: dict, ref, case_obj) -> dict:
    g = geometry(params)
    steps = g.steps
    # UniPC coefficients, replicated over the 128 partitions: [(steps+1)*128, 8]
    coef = unipc_coefficients(params, ref)
    assert coef.shape[1] <= 8
    cpad = torch.zeros(steps + 1, 8, dtype=torch.float32)
    cpad[:, : coef.shape[1]] = coef
    coef_rep = cpad[:, None, :].expand(steps + 1, 128, 8).reshape((steps + 1) * 128, 8).contiguous()

    # time features in the transposed-tile ("BT") layout: [128, 2*128], column kt*128 + j = row j
    tf = time_features(params, ref)                     # [steps+1, 256]
    T = tf.shape[0]
    assert T <= 128
    tft = torch.zeros(128, 2 * 128, dtype=torch.bfloat16)
    for kt in range(2):
        tft[:, kt * 128: kt * 128 + T] = tf[:, kt * 128:(kt + 1) * 128].T
    # RoPE tables [R, HD] (cos | sin) for the joint and the mode layouts
    ids = ref.position_ids(case_obj, g.LTXT)
    tabs = {m: ref.rope_table(ids[m], g.HD) for m in STREAMS}
    half = g.HD // 2
    rope_j = torch.zeros(g.R, g.HD, dtype=torch.float32)
    rope_j[:, :half] = 1.0
    rope_m = rope_j.clone()
    for m in STREAMS:
        cos, sin = tabs[m]
        o = g.joff[m]
        rope_j[o:o + g.n[m], :half] = cos
        rope_j[o:o + g.n[m], half:] = sin
        for key in ((("txt0", "txt1") if m == "txt" else (m,))):
            o = g.moff[key]
            rope_m[o:o + g.n[m], :half] = cos
            rope_m[o:o + g.n[m], half:] = sin
    # head-dim-on-partition RoPE tables of the joint sequence (flux3_block.prep_rope_tables form):
    # cosT[2j+e, t] = cos[t, j]; sinS[2j, t] = -sin[t, j]; sinS[2j+1, t] = sin[t, j]
    cos_j = rope_j[:g.JN, :half]
    sin_j = rope_j[:g.JN, half:]
    cosT = cos_j.T.repeat_interleave(2, 0).contiguous()
    sinS = torch.stack((-sin_j.T, sin_j.T), 1).reshape(g.HD, g.JN).contiguous()
    return {"coef": coef_rep, "tft": tft, "rope_j": rope_j, "rope_m": rope_m,
            "cosT": cosT, "sinS": sinS}
