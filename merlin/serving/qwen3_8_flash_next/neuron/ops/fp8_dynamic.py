"""FP8 x FP8 (TensorE double_row) numerics for the routed experts (plan 35): host emulation of the kernels' rounding.

Contract (CONTRACT-agentx.md "Numerics and fairness"): the FP8 checkpoint's routed experts may be re-encoded to
Trainium's e4m3 "with checkpoint-derived rescaling", and the inputs of the FP8-weight matmuls may be quantized at
run time to E4M3 with per-token scales computed from the activation itself (`activation_dtype: "fp8-dynamic"`).

TensorE's double_row mode (nisa.nc_matmul perf_mode=double_row, NeuronCore-v3) contracts K = 256 per instruction
(two 128-row K blocks: operand shape [128, 2, F], k = slot * 128 + partition) at the BF16 instruction's time, but
both operands must be FP8 and the fp32 PSUM accumulation runs over all K blocks of an output tile with no scale in
between. So every PSUM accumulation group needs ONE weight scale per output channel (all its K blocks alike) and ONE
activation scale per token, applied after the matmul:

- activations, `token_scale` / `quant_rows`: one power-of-two scale per token, A = 2^ceil(log2(amax * fl(1/240))),
  computed from the token's own row (x: over H; h: over the expert's I). x / A is exact (an exponent shift), so the
  only rounding is E4M3 round-to-nearest-even of a value |x / A| <= 240: never saturates, and the device's fp32 ->
  e4m3 conversion can be matched bit for bit. The ceil and the reciprocal use the fp32 bits only (`pow2_ceil`,
  `pow2_recip`): the Vector engine's arithmetic runs in fp32, so integer adds on bit patterns would not be exact.
- weights, two forms:
  * `reencode_pc`: per-output-block re-encoding (glm5_flash/neuron/ops/moe_pc.py): c[ob] = max_kb s[ob, kb],
    q' = RNE_e4m3(q s / c), on the device's halved encoding (ops/fp8.py `to_trn_e4m3`: values <= 224, scale 2 s);
  * `fold_ratio` (no re-encoding): the block scale folds into the activation BEFORE its rounding, as the w8a16
    kernels fold it into the BF16 moving rows today: xq[ob] = RNE_e4m3((x / A) * s[ob, kb] / S[ob]) with
    S[ob] = 2^ceil(log2 max_kb s[ob, kb]); (x / A) and s / S are BF16-exact, so their product is exact in fp32
    and rounds once; the weights stay the checkpoint's bytes; output scale A * S[ob].
E4M3FN (torch) and Trainium's e4m3 have the same grid and rounding for |v| <= 240 (exponent fields 0..14).
"""

from __future__ import annotations

import torch

FP8_MAX = 240.0  # Trainium e4m3's largest finite value
INV_MAX = torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)  # fl32(1/240), the kernels' constant
EXPMASK = -0x00800000  # 0xFF800000 as int32: sign and exponent
F8 = torch.float8_e4m3fn


def q8(t: torch.Tensor) -> torch.Tensor:
    """fp32 -> E4M3 (round to nearest even) -> fp32."""
    return t.float().to(F8).float()


def pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2 v) for fp32 v >= 0, exactly as the kernels compute it from the bits (fp8x8_nki `pow2_ceil`):
    F = bits & 0xFF800000 (v with its mantissa cleared), S = F * (1 + (v > F)). 0 and subnormal v give 0."""
    vf = v.float().contiguous()
    f = (vf.view(torch.int32) & EXPMASK).view(torch.float32)
    return f * (1.0 + (vf > f).float())


def pow2_recip(s: torch.Tensor) -> torch.Tensor:
    """1 / s for s a power of two or 0, as the kernels compute it: bits (254 - (bits(s) >> 23)) << 23 (exact for
    normal s; s = 0 gives 2^127, which only ever multiplies zeros)."""
    e = s.float().contiguous().view(torch.int32) >> 23
    return ((254 - e) << 23).view(torch.float32)


def pow2_ceil_bits(v: torch.Tensor) -> torch.Tensor:
    """int32 bits of `pow2_ceil(v)`."""
    return pow2_ceil(v).view(torch.int32)


def token_scale(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token amax (fp32) -> (A, 1/A) fp32, A = 2^ceil(log2(fl(amax * fl(1/240)))) (the kernels' algorithm; an
    all-zero token gets A = 0, so its outputs are exactly 0)."""
    a = pow2_ceil(amax.float() * INV_MAX)
    return a, pow2_recip(a)


def quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [n, K] -> (xq [n, K] fp32 E4M3 values of x / A, A [n, 1]) with one power-of-two scale per row."""
    xf = x.float()
    a, r = token_scale(xf.abs().amax(dim=-1, keepdim=True))
    return q8(xf * r), a


def quant_groups(x: torch.Tensor, group: int = 128, fmax: float = 448.0) -> torch.Tensor:
    """GPU-style per-token-per-group dynamic quantization (DeepGEMM / vLLM per_token_group_quant_fp8, e4m3fn, scale
    amax / 448), returned dequantized: x [n, K] -> fp32."""
    n, K = x.shape
    xg = x.float().reshape(n, K // group, group)
    s = (xg.abs().amax(-1, keepdim=True) / fmax).clamp_min(1e-12)
    return ((xg / s).to(F8).float() * s).reshape(n, K)


def reencode_pc(q: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint values q [O, I] (e4m3fn, <= 448) and block scales s [O/128, I/128] -> (q' [O, I] fp32 E4M3 values
    <= 224, c [O] fp32) with q' c ~= q s: one scale per 128-row output block, c = 2 max over its K blocks."""
    O, I = q.shape
    c = s.float().amax(dim=1) * 2.0  # [O/128]
    ratio = (s.float() / c[:, None]).repeat_interleave(128, 0).repeat_interleave(128, 1)
    return q8(q.float() * ratio), c.repeat_interleave(128)


def fold_ratio(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Device block scales s_h [O/128, I/128] (BF16 values, = 2 x checkpoint) -> (r [O/128, I/128] fp32 = s_h / S,
    S [O/128] fp32 power of two >= max_kb s_h): r <= 1, BF16-exact."""
    S = pow2_ceil(s.float().amax(dim=1))
    return s.float() * pow2_recip(S)[:, None], S


def matmul_fold(xa: torch.Tensor, q_h: torch.Tensor, s_h: torch.Tensor) -> torch.Tensor:
    """sum_kb RNE_e4m3(xa[:, kb] * r[ob, kb]) @ q_h[ob, kb]^T * S[ob] for every output block ob (xa = x / A, the
    per-token scale A is applied by the caller). xa [n, I], q_h [O, I] (device e4m3 values), s_h [O/128, I/128]."""
    r, S = fold_ratio(s_h)
    O = q_h.shape[0]
    out = torch.empty(xa.shape[0], O, dtype=torch.float32)
    xf = xa.float()
    for ob in range(O // 128):
        rr = r[ob].repeat_interleave(128)
        out[:, ob * 128:(ob + 1) * 128] = (q8(xf * rr) @ q_h[ob * 128:(ob + 1) * 128].float().t()) * S[ob]
    return out


def expert_x8(x: torch.Tensor, q_gu: torch.Tensor, s_gu: torch.Tensor, q_dn: torch.Tensor, s_dn: torch.Tensor,
              aff: torch.Tensor, down_dr: bool) -> torch.Tensor:
    """One expert on rows x [n, H] in the double_row kernels' numerics (moe_fp8x8_nki; fp32 elsewhere): device FP8
    values q_gu [H, 2, I] / q_dn [I, H] (fp32) with block scales s_gu [H/128, 2, I/128] / s_dn [I/128, H/128], the
    rows' routing weights aff [n]. x's per-token scale and the gate/up fold (`token_scale`, `fold_ratio`), SwiGLU and
    the affinity in fp32; the down projection either w8a16 as today (h * s_dn rounded once to BF16) or (down_dr)
    double_row with h's per-token scale over I. Returns fp32 [n, H] (affinity applied)."""
    xf = x.float()
    H, _, I = q_gu.shape
    KH, KD = H // 128, I // 128
    A, iA = token_scale(xf.abs().amax(-1, keepdim=True))
    gu = []
    for g in range(2):
        sg = s_gu[:, g, :].float().t()  # [KD (output blocks), KH]
        gu.append(matmul_fold(xf * iA, q_gu[:, g, :].float().t(), sg) * A)
    h = torch.nn.functional.silu(gu[0]) * gu[1] * aff.float().view(-1, 1)
    if not down_dr:
        hs = (h.view(-1, KD, 1, 128) * s_dn.float().view(1, KD, KH, 1)).bfloat16().float()  # [n, it, hb, i]
        return torch.einsum("nabi,aibh->nbh", hs, q_dn.float().view(KD, 128, KH, 128)).reshape(-1, H)
    Ah, iAh = token_scale(h.abs().amax(-1, keepdim=True))
    return matmul_fold(h * iAh, q_dn.float().t(), s_dn.float().t()) * Ah


def routed_x8_reference(x, topk_w, topk_ids, w: dict, expert_start: int, down_dr: bool) -> torch.Tensor:
    """Host emulation of the double_row routed experts (`expert_x8` per routed local expert, only on its rows) on
    the device-layout FP8 weights w (w_gu [E_L, H, 2, I] / w_down [E_L, I, H] e4m3 bytes, scales w_gu_s
    [E_L, H/128, 2, I/128] / w_down_s [E_L, I/128, H/128]). Rows without a local expert are exactly 0. fp32 [T, H]."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    EL, H, _, I = w["w_gu"].shape
    wl, lid, _ = M.local_routing(topk_w, topk_ids, expert_start, EL)
    aff = M.dense_affinities(wl, lid, EL)
    out = torch.zeros(x.shape[0], H)
    for e in (aff != 0).any(0).nonzero().flatten().tolist():
        r = (aff[:, e] != 0).nonzero().flatten()
        out[r] += expert_x8(x[r], w["w_gu"][e].float(), w["w_gu_s"][e].view(H // 128, 2, I // 128),
                            w["w_down"][e].float(), w["w_down_s"][e].view(I // 128, H // 128), aff[r, e], down_dr)
    return out


# ---- x8pc (plan 47): per-output-block re-encoded weights, per-token pow2 E4M3 activations, double_row both matmuls
def reencode_pc_dev(q_h: torch.Tensor, s_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`reencode_pc` on the device form: q_h [O, K] Trainium e4m3 values (<= 224, ops/fp8.py `to_trn_e4m3`) with
    block scales s_h [O/128, K/128] (= 2 x the checkpoint's) -> (q' [O, K] fp32 E4M3 values <= 224, c [O/128] fp32),
    c = max over the K blocks of s_h, q' = RNE_e4m3(q_h s_h / c). Equals `reencode_pc` on the checkpoint form (q = 2
    q_h, s = s_h / 2: c = 2 max s, q s / c = q_h s_h / c) wherever the halving is exact."""
    c = s_h.float().amax(dim=1)
    ratio = (s_h.float() / c[:, None]).repeat_interleave(128, 0).repeat_interleave(128, 1)
    return q8(q_h.float() * ratio), c


def expert_pcb_tok(x: torch.Tensor, qg: torch.Tensor, cg: torch.Tensor, qd: torch.Tensor, cd: torch.Tensor,
                   aff: torch.Tensor) -> torch.Tensor:
    """One expert in the x8pc kernel's numerics (moe_lean_nki mode "pc", J0's "pcb_tok" quantization): x [n, H]
    (BF16 values), re-encoded gate/up q' [2I, H] (rows g I + i) with c [2I / 128], down q' [H, I] with c [H / 128],
    the rows' routing weights aff [n]. x / A and h / A_h per token (`token_scale`, power of two, exact) rounded once
    to E4M3; fp32 products and accumulation; the kernel's order of the scale multiplies: g = (G c) A, silu(g) u,
    y = (D (aff A_h)) c. Returns fp32 [n, H] (affinity applied)."""
    xf = x.float()
    A, iA = token_scale(xf.abs().amax(-1, keepdim=True))
    G = (q8(xf * iA) @ qg.float().t()) * cg.float().repeat_interleave(128) * A
    I = qg.shape[0] // 2
    h = torch.nn.functional.silu(G[:, :I]) * G[:, I:]
    Ah, iAh = token_scale(h.abs().amax(-1, keepdim=True))
    D = q8(h * iAh) @ qd.float().t()
    return D * (aff.float().view(-1, 1) * Ah) * cd.float().repeat_interleave(128)


def pc_weights(w: dict) -> dict:
    """Host x8pc weights of one rank from its device-layout FP8 experts (w_gu [E_L, H, 2, I] / w_down [E_L, I, H]
    Trainium e4m3 values, scales w_gu_s [E_L, H/128, 2, I/128] / w_down_s [E_L, I/128, H/128]): w_gu_pc / w_down_pc
    (same layouts, re-encoded e4m3, float8_e4m3fn) and c_gu [E_L, 2 I/128] (index g I/128 + ib) / c_dn [E_L, H/128]
    fp32 (`reencode_pc_dev` per output block, expert by expert)."""
    EL, H, _, I = w["w_gu"].shape
    KH, KD = H // 128, I // 128
    gq, gc, dq, dc = [], [], [], []
    for e in range(EL):
        q = w["w_gu"][e].float().permute(1, 2, 0).reshape(2 * I, H)  # [g I + i, h]
        s = w["w_gu_s"][e].float().view(KH, 2, KD).permute(1, 2, 0).reshape(2 * KD, KH)
        qp, c = reencode_pc_dev(q, s)
        gq.append(qp.view(2, I, H).permute(2, 0, 1).to(F8))
        gc.append(c)
        q = w["w_down"][e].float().t()  # [h, i]
        s = w["w_down_s"][e].float().view(KD, KH).t()
        qp, c = reencode_pc_dev(q, s)
        dq.append(qp.t().contiguous().to(F8))
        dc.append(c)
    return dict(w_gu_pc=torch.stack(gq).contiguous(), c_gu=torch.stack(gc).contiguous(),
                w_down_pc=torch.stack(dq).contiguous(), c_dn=torch.stack(dc).contiguous())


def routed_pc_reference(x, topk_w, topk_ids, wpc: dict, expert_start: int) -> torch.Tensor:
    """Host emulation of the x8pc routed experts (`expert_pcb_tok` per routed local expert, on its rows) on the
    `pc_weights` forms. Rows without a local expert are exactly 0. fp32 [T, H]."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    EL, H, _, I = wpc["w_gu_pc"].shape
    wl, lid, _ = M.local_routing(topk_w, topk_ids, expert_start, EL)
    aff = M.dense_affinities(wl, lid, EL)
    out = torch.zeros(x.shape[0], H)
    for e in (aff != 0).any(0).nonzero().flatten().tolist():
        r = (aff[:, e] != 0).nonzero().flatten()
        qg = wpc["w_gu_pc"][e].float().permute(1, 2, 0).reshape(2 * I, H)
        out[r] += expert_pcb_tok(x[r], qg, wpc["c_gu"][e], wpc["w_down_pc"][e].float().t(), wpc["c_dn"][e],
                                 aff[r, e])
    return out
