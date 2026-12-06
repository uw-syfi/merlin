"""glm-8k1k-i15-gpu plan 1: routed experts on per-output-channel FP8 weights (W) with per-token-row e4m3 activations
(A) in the prefill kernel. The task's `precision_allowance` (`routed_expert_weight_reencoding`,
`routed_expert_activation_scales`) allows exactly this for the routed experts' gate / up / down; the shared expert, the
dense MLP, attention and everything else are unchanged (ops/moe.md "i15-gpu plan 1").

W (load time, once; `reencode`): the checkpoint's FP8 128x128 block-scaled weights (already in the Trainium e4m3
re-encoding of `common.to_trn_e4m3`: |q| <= 224, scales s doubled) are re-encoded to ONE fp32 scale per output channel,
    c[n]   = max over the K blocks kb of s[kb, n // 128]      (c is constant over each 128-column output block)
    q'[k, n] = RNE_e4m3(fl32(q[k, n] * fl32(s[kb, nb] / c[n])))  (fp32 products, one rounding to e4m3; |q'| <= 224)
so W'[k, n] = q'[k, n] * c[n]. The blocks whose scale is the column's maximum keep their bytes (r = 1). One FP8 copy
replaces the block-scaled one in HBM (no BF16 copy); the block scales are dropped from the shard (`PC_KEYS`).

A (prefill kernel `moe_fp8_prefill_nki` flag pc="wa"): per token row of a 128-row tile, from that row only,
    amax  = max |v|  over the row (x: its H bf16 values; h: its I bf16 values, both programs' halves)
    s     = max(fl32(amax * fl32(1 / FP8_RANGE)), S_FLOOR)     (FP8_RANGE 240: the Trainium e4m3 maximum)
    inv   = fl32(1 / s)                                          (VectorE reciprocal)
    v_q   = RNE_e4m3(fl32(v * inv))                              (|v_q| <= 240)
and the GEMM is fp32 PSUM over all of K of v_q x q' (TensorE double-row FP8 mode), scaled once on evacuation:
    t = fl32(fl32(psum * s[row]) * c[col]).
Gate|up: g, u = t; h = bf16(silu(min(g, 10)) * clamp(u, -10, 10) * aff) (fp32, one rounding, as before); h is quantized
by its own row scale; down: y = fl32(fl32(psum_h * s_h[row]) * c_dn[col]); the routed sum onto the partial as before.
pc="w" (W only, the prefill microbench arm and the decode kernel): BF16 x and h, t = fl32(psum * c[col]).

`emul_rows` is the torch fp32 emulation of those numerics (the reference of the simulator tests, the device self-test
and the bench); fp32 sums are not in the kernel's order (rel ~1e-7 per GEMM), and the ScalarE silu is a table on device.
"""

from __future__ import annotations

import torch

BLOCK = 128
FP8_RANGE = 240.0  # Trainium e4m3 (IEEE-style: exponent 15 = inf / nan) largest finite value
INV_RANGE = float(torch.tensor(1.0 / FP8_RANGE, dtype=torch.float32))  # fl32(1 / 240), the kernel's immediate
S_FLOOR = 2.0 ** -100  # floor of a row scale: an all-zero row (pads, unrouted) quantizes to 0, never 0 * inf
LIMIT = 10.0
PC_KEYS = ("w_gu_c", "w_dn_c")  # per-channel scale keys of a re-encoded shard (fp32 [E, 2I] / [E, H])


def reencode(q: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Input-major FP8 weights q [.., K, N] (float8_e4m3fn bytes, Trainium range) with block scales s [.., K/128, N/128]
    -> (q' [.., K, N] float8_e4m3fn, c [.., N] fp32): module docstring. Per leading index, one fp32 pass per 128-row
    block row (CPU, load time)."""
    *lead, K, N = q.shape
    KB, NB = K // BLOCK, N // BLOCK
    assert tuple(s.shape) == (*lead, KB, NB), (tuple(q.shape), tuple(s.shape))
    s = s.float()
    cb = s.amax(-2)  # [.., NB]
    r = s / cb.unsqueeze(-2)  # [.., KB, NB] fp32, <= 1
    qv = q.reshape(-1, KB, BLOCK, NB, BLOCK)
    rv = r.reshape(-1, KB, NB)
    out = torch.empty_like(qv)
    for i in range(qv.shape[0]):
        out[i] = (qv[i].float() * rv[i][:, None, :, None]).to(torch.float8_e4m3fn)
    c = cb.repeat_interleave(BLOCK, -1).contiguous()
    return out.reshape(q.shape), c


def dequant_pc(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """q' [.., K, N] x c [.., N] -> fp32 W' (exact products)."""
    return q.float() * c.unsqueeze(-2).float()


def row_scale(v: torch.Tensor) -> torch.Tensor:
    """The kernel's per-row scale of v [R, K] (bf16 values): max(fl32(amax * fl32(1/240)), S_FLOOR) -> [R, 1] fp32."""
    amax = v.float().abs().amax(-1, keepdim=True)
    return torch.clamp(amax * torch.tensor(INV_RANGE, dtype=torch.float32), min=S_FLOOR)


def quant_rows(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(v_q [R, K] float8_e4m3fn, s [R, 1] fp32): the kernel's row quantization (module docstring)."""
    s = row_scale(v)
    inv = 1.0 / s  # fp32 IEEE
    return (v.float() * inv).to(torch.float8_e4m3fn), s


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """fp32 product of exact operands, summed in fp64 then rounded once (the kernel's fp32 PSUM sum is within ~1e-7)."""
    return (a.double() @ b.double()).float()


def emul_rows(x: torch.Tensor, aff: torch.Tensor, q_gu: torch.Tensor, c_gu: torch.Tensor, q_dn: torch.Tensor,
              c_dn: torch.Tensor, mode: str = "wa") -> torch.Tensor:
    """One expert over its rows: x [R, H] bf16, aff [R] or [R, 1] fp32 routing weight (incl. x2.5), q_gu [H, 2I]
    (input-major, natural column order: gate 0..I-1, up I..2I-1) with c_gu [2I], q_dn [I, H] with c_dn [H]. mode "wa"
    (A + W: e4m3 rows) or "w" (BF16 rows). -> y [R, H] fp32 (the expert's contribution before the partial's add)."""
    aff = aff.reshape(-1, 1).float()
    I = q_dn.shape[0]
    if mode == "wa":
        xq, sx = quant_rows(x)
        t = (_gemm(xq.float(), q_gu.float()) * sx) * c_gu.float()
    else:
        t = _gemm(x.float(), q_gu.float()) * c_gu.float()
    g, u = t[:, :I], t[:, I:]
    h = (torch.nn.functional.silu(torch.clamp(g, max=LIMIT)) * torch.clamp(u, -LIMIT, LIMIT) * aff).to(torch.bfloat16)
    if mode == "wa":
        hq, sh = quant_rows(h)
        return (_gemm(hq.float(), q_dn.float()) * sh) * c_dn.float()
    return _gemm(h.float(), q_dn.float()) * c_dn.float()


def emul_rows_sim(x: torch.Tensor, aff: torch.Tensor, q_gu: torch.Tensor, c_gu: torch.Tensor, q_dn: torch.Tensor,
                  c_dn: torch.Tensor, mode: str = "wa") -> torch.Tensor:
    """`emul_rows` in the NKI CPU simulator's arithmetic order (the simulator-bitwise reference of the tests): the rows
    in 128-row tiles (zero pads), every TensorE instruction a float32 numpy matmul of the kernel's operand layout
    (double-row: K 256 as [partition, pair] flattened partition-major; "w": K 128), accumulated in fp32 in the kernel's
    instruction order per PSUM tile (gate|up per slice of SG gate + SG up columns per LNC program half, down per 512
    columns); silu as x / (1 + exp(-x)) in float32. Production shapes (SG 256, down chunks 512) or any H, I the kernel
    takes. -> y [R, H] fp32."""
    import numpy as np

    f32 = np.float32
    aff = aff.reshape(-1).float().numpy().astype(f32)
    R, H = x.shape
    I = q_dn.shape[0]
    Ih, Hh = I // 2, H // 2
    SG = min(256, Ih)
    DW = min(512, Hh)
    KB, IB = H // BLOCK, I // BLOCK
    qg = q_gu.float().numpy()
    qd = q_dn.float().numpy()
    cg = c_gu.float().numpy()
    cd = c_dn.float().numpy()
    xb = x.float().numpy()
    out = np.zeros((R, H), dtype=f32)
    inv_r = f32(INV_RANGE)

    def rscale(v):
        s = np.maximum(np.abs(v).max(1, keepdims=True).astype(f32) * inv_r, f32(S_FLOOR)).astype(f32)
        return s, (f32(1.0) / s).astype(f32)

    def q8(v):
        return torch.from_numpy(np.ascontiguousarray(v, dtype=f32)).to(torch.float8_e4m3fn).float().numpy()

    def bf(v):
        return torch.from_numpy(np.ascontiguousarray(v, dtype=f32)).to(torch.bfloat16).float().numpy()

    def gemm(a_rows, w_cols, pair):
        """a_rows [128, K] (the stationary's rows), w_cols [K, N]: the kernel's instruction sequence."""
        acc = None
        step = 2 * BLOCK if pair else BLOCK
        for k0 in range(0, a_rows.shape[1], step):
            if pair:  # [128 p, 2, 128 r] / [128 p, 2, N] flattened (p, j) -> K index (k0 + j 128 + p)
                st = a_rows[:, k0:k0 + step].reshape(-1, 2, BLOCK).transpose(2, 1, 0).reshape(step, -1)
                mv = w_cols[k0:k0 + step].reshape(2, BLOCK, -1).transpose(1, 0, 2).reshape(step, -1)
            else:
                st = a_rows[:, k0:k0 + step].T
                mv = w_cols[k0:k0 + step]
            res = np.matmul(np.ascontiguousarray(st, dtype=f32).T, np.ascontiguousarray(mv, dtype=f32))
            acc = res if acc is None else (acc + res).astype(f32)
        return acc

    for t0 in range(0, R, BLOCK):
        n = min(BLOCK, R - t0)
        xt = np.zeros((BLOCK, H), dtype=f32)
        xt[:n] = xb[t0:t0 + n]
        at = np.zeros((BLOCK, 1), dtype=f32)
        at[:n, 0] = aff[t0:t0 + n]
        if mode == "wa":
            sx, ix = rscale(xt)
            xa = q8((xt * ix).astype(f32))
        else:
            xa = xt
        h = np.zeros((BLOCK, I), dtype=f32)
        for p in range(2):
            for k in range(Ih // SG):
                c0 = p * Ih + k * SG
                cols = np.concatenate([np.arange(c0, c0 + SG), I + np.arange(c0, c0 + SG)])
                ps = gemm(xa, qg[:, cols], mode == "wa")
                t = ((ps * sx).astype(f32) * cg[cols]).astype(f32) if mode == "wa" else (ps * cg[cols]).astype(f32)
                g = np.minimum(t[:, :SG], f32(LIMIT))
                g = (g / (f32(1.0) + np.exp(-g))).astype(f32)
                u = np.minimum(np.maximum(t[:, SG:], f32(-LIMIT)), f32(LIMIT))
                h[:, c0:c0 + SG] = bf(((g * u).astype(f32) * at).astype(f32))
        if mode == "wa":
            shs, ihs = rscale(h)
            ha = q8((h * ihs).astype(f32))
        else:
            ha = h
        for c0 in range(0, H, DW):
            py = gemm(ha, qd[:, c0:c0 + DW], mode == "wa")
            y = ((py * shs).astype(f32) * cd[c0:c0 + DW]).astype(f32) if mode == "wa" else (py * cd[c0:c0 + DW])
            out[t0:t0 + n, c0:c0 + DW] = y[:n]
    return torch.from_numpy(out)


def emul_routed(x: torch.Tensor, aff: torch.Tensor, w: dict, sh: torch.Tensor, mode: str = "wa",
                rows: torch.Tensor | None = None, gu_natural=None, sim: bool = False) -> torch.Tensor:
    """The routed sum onto a partial: out = sh, then per local slot e (slot order) out[r] += y_e[r] for its routed rows,
    each add rounded to sh's dtype (the bf16 in-place kernel: one rounding per (row, slot) touch). w: a per-channel
    shard (w_gu [E, H, 2I] input-major or `gu_natural(w)` given, w_gu_c, w_dn, w_dn_c). rows: restrict to these row
    ids (the self-test's sampled rows; the returned tensor holds those rows only, in order). sim: `emul_rows_sim`
    (the simulator's order; all of the expert's rows in their tiles: rows must be None). -> sh.dtype [R, H]."""
    w_gu = gu_natural(w) if gu_natural is not None else w["w_gu"]
    sel = torch.arange(x.shape[0]) if rows is None else rows.cpu().long()
    out = sh[sel].clone()
    xs, a = x[sel], aff[sel].float()
    for e in range(w_gu.shape[0]):
        r = torch.nonzero(a[:, e] != 0).view(-1)
        if len(r) == 0:
            continue
        y = (emul_rows_sim if sim else emul_rows)(xs[r], a[r, e], w_gu[e], w["w_gu_c"][e], w["w_dn"][e],
                                                   w["w_dn_c"][e], mode)
        out[r] = (out[r].float() + y).to(out.dtype)
    return out


def emul_decode(x: torch.Tensor, aff: torch.Tensor, w: dict, gu_natural=None) -> torch.Tensor:
    """The decode kernel's routed partial (W only: BF16 rows; fp32 sum over the local experts): -> [M, H] fp32."""
    w_gu = gu_natural(w) if gu_natural is not None else w["w_gu"]
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
    for e in range(w_gu.shape[0]):
        r = torch.nonzero(aff[:, e] != 0).view(-1)
        if len(r) == 0:
            continue
        out[r] += emul_rows(x[r], aff[r, e], w_gu[e], w["w_gu_c"][e], w["w_dn"][e], w["w_dn_c"][e], "w")
    return out
