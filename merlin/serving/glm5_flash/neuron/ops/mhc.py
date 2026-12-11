"""mHC (manifold-constrained hyper-connections) and the embedding / LM head for the Neuron engine.

mHC is replicated in the TP group (every rank holds the 4 streams of its group's rows). Numerics follow the reference
(`glmflash.reference.ops.hc_*`): the stream weights pre/post/comb are fp32, the mixing projection runs on the
fp32-normalized flattened streams. `mix_dtype` selects the projection precision: "fp32" (reference) or "bf16"
(BF16 inputs, fp32 accumulation; ~2x cheaper on the TensorEngine).

Round 4: at decode sizes (N <= DECODE_MAX_N rows, mix_dtype "bf16", the engine's default) `hc_pre` / `hc_post` run as
fused NKI kernels (`mhc_nki.py`, same numerics; statically dispatched on the shape, no fallback); larger N (prefill)
keep the torch ops below.

Round 17: the engine's region bodies call the block-boundary API (mhc_nki.md "Fused norm and block boundary"):
    hc_pre_norm(streams, w, norm_w, eps)            -> (h, cf)            hc_pre + the block's RMS norm of col
    hc_post_pre_norm(y, streams, cf, w, norm_w, eps) -> (streams2, h, cf2) the attention block's hc_post + the FFN
                                                                           block's hc_pre_norm on the new streams
    hc_post_cf(y, streams, cf)                       -> streams2           a block's hc_post from its coefficients
At decode sizes (the `fused` rule) the first two are single NKI kernels (`hc_pre_norm_tkg`, `hc_post_pre_norm_tkg`) and
`cf` is the kernel's coefficient tensor [P, N, 24]; otherwise they are exactly today's torch sequence (`hc_pre_torch` +
`common.rms_norm`, `hc_post_torch`) and `cf` is the (post, comb) pair.

Plan 15: at prefill sizes (`prefill_fused`: 256 <= N <= 512 rows per rank, N % 256 == 0, the bf16 mix; the engine's
512 rows per rank at the 4096-token chunk) the three calls run the rows-on-partition NKI kernels of `mhc_prefill_nki`
(hc_pre_norm_pf, hc_post_pre_norm_pf, hc_post_pf; mhc_nki.md "Prefill kernels (plan 15)") and `cf` is their [N, 24]
fp32 coefficient tensor; `PREFILL_IMPL = "torch"` is the named control (the torch sequence above).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import load

DECODE_MAX_N = 16  # rows per rank up to which hc_pre / hc_post run the fused NKI kernels (decode: B / tp = 1 or 2)
HC_EPS, HC_ITERS, HC_NORM_EPS = 1e-6, 20, 1e-5  # the constants the fused kernels are built with (cfg values)
HC_STREAMS = 4  # cfg.hc_mult


def kernel_layout(fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor, nmax: int = DECODE_MAX_N) -> dict:
    """Load-time copies of one mHC weight set in the fused kernels' layout (`mhc_nki`):
    fnT [128, 4*Q*24] bf16 with fnT[part, (j, q, c)] = fn[c, j*D + part*Q + q] (D = 4096, Q = D / 128) and cst [nmax, 48]
    fp32 (every row: base [24] | the scale of each coefficient [24]: scale[0] x4, scale[1] x4, scale[2] x16). Same
    values as fn / base / scale (a permutation and copies)."""
    C, K = fn.shape
    H = 4
    D = K // H
    Q = D // 128
    fnT = fn.to(torch.bfloat16).reshape(C, H, 128, Q).permute(2, 1, 3, 0).reshape(128, H * Q * C).contiguous()
    sc = torch.cat([scale[0].expand(H), scale[1].expand(H), scale[2].expand(H * H)]).float()
    cst = torch.cat([base.float(), sc]).view(1, 2 * C).expand(nmax, 2 * C).contiguous()
    # round 19: the short-chain kernels compute the coefficients on all 128 partitions (cst128: the same row x 128)
    return {"fnT": fnT, "cst": cst, "cst128": cst[:1].expand(128, 2 * C).contiguous()}


def shard_hc(ck, layer: int) -> dict:
    p = f"layers.{layer}."
    out = {}
    for which in ("attn", "ffn"):
        out[which] = {
            "fn": load(ck, p + f"hc_{which}_fn"),  # [24, 16384] bf16
            "base": ck.raw(p + f"hc_{which}_base").float(),  # [24]
            "scale": ck.raw(p + f"hc_{which}_scale").float(),  # [3]
        }
        out[which].update(kernel_layout(out[which]["fn"], out[which]["base"], out[which]["scale"]))  # round 4
    out["in_norm"] = load(ck, p + "input_layernorm.weight")
    out["post_norm"] = load(ck, p + "post_attention_layernorm.weight")
    return out


def _make_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .mhc_nki import (hc_post20_tkg, hc_post_pre_norm20_tkg, hc_post_pre_norm_tkg, hc_post_tkg,
                              hc_pre_norm20_tkg, hc_pre_norm_tkg, hc_pre_tkg)
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return (None,) * 7
    return tuple(wrap_nki(nki.jit(k)) for k in (hc_pre_tkg, hc_post_tkg, hc_pre_norm_tkg, hc_post_pre_norm_tkg,
                                                hc_pre_norm20_tkg, hc_post_pre_norm20_tkg, hc_post20_tkg))


# built at import time: defining an nki.jit kernel while dynamo traces fails; round 17: + the fused norm / boundary;
# round 19: + the short-chain kernels (fused20)
(_PRE_K, _POST_K, _PRE_NORM_K, _POST_PRE_NORM_K, _PRE_NORM20_K, _POST_PRE_NORM20_K,
 _POST20_K) = _make_kernels()
KERNEL_PROGS = 2  # LNC2 grid


def fused(N: int, mix_dtype: str = "bf16") -> bool:
    """The static dispatch rule: the fused kernels serve N <= DECODE_MAX_N rows with the bf16 mix (the engine's)."""
    return 0 < N <= DECODE_MAX_N and mix_dtype == "bf16"


def hc_pre_fused(streams, w, *, eps=HC_NORM_EPS, hc_eps=HC_EPS, iters=HC_ITERS):
    """`hc_pre(.., mix_dtype="bf16")` as one NKI kernel (`mhc_nki.hc_pre_tkg`) for N <= DECODE_MAX_N rows."""
    if (eps, hc_eps, iters) != (HC_NORM_EPS, HC_EPS, HC_ITERS):
        raise ValueError(f"the fused hc_pre is built for eps={HC_NORM_EPS}, hc_eps={HC_EPS}, iters={HC_ITERS}")
    if _PRE_K is None:
        raise RuntimeError("hc_pre_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    N, H, _ = streams.shape
    col, coef = _PRE_K[KERNEL_PROGS](streams.contiguous(), w["fnT"], w["cst"])
    cf = coef[0]  # [N, 24] = pre | post | comb (both programs' copies are identical)
    return col, cf[:, H:2 * H], cf[:, 2 * H:].reshape(N, H, H)


def hc_post_fused(y, streams, post, comb):
    """`hc_post` as one NKI kernel (`mhc_nki.hc_post_tkg`) for N <= DECODE_MAX_N rows; y fp32 or bf16 (the kernel loads
    it in its own dtype; round 13: the engine passes the fp32 reduce-scatter sum)."""
    if _POST_K is None:
        raise RuntimeError("hc_post_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    N, H, _ = streams.shape
    coef = torch.cat([post.float(), comb.float().reshape(N, H * H)], dim=1).contiguous()  # [N, 20] post | comb [j, i]
    return _POST_K[KERNEL_PROGS](y.contiguous(), streams.contiguous(), coef)


def hc_pre_norm_fused(streams, w, norm_w, eps=HC_NORM_EPS):
    """Round 17: `hc_pre` + `common.rms_norm(col, norm_w, eps)` as one NKI kernel (`mhc_nki.hc_pre_norm_tkg`) for
    N <= DECODE_MAX_N rows -> (h [N, D] bf16, coef [P, N, 24] fp32: pre | post | comb, the caller reads copy 0)."""
    if eps != HC_NORM_EPS:
        raise ValueError(f"the fused hc_pre_norm is built for the norm eps {HC_NORM_EPS}, got {eps}")
    if _PRE_NORM_K is None:
        raise RuntimeError("hc_pre_norm_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _PRE_NORM_K[KERNEL_PROGS](streams.contiguous(), w["fnT"], w["cst"], norm_w.contiguous())


def hc_post_pre_norm_fused(y, streams, coef, w, norm_w, eps=HC_NORM_EPS):
    """Round 17: the attention block's `hc_post` (its coefficients `coef` [P, N, 24], the hc_pre_norm output) and the
    FFN block's hc_pre_norm on the new streams, as one NKI kernel (`mhc_nki.hc_post_pre_norm_tkg`) for N <=
    DECODE_MAX_N rows -> (streams2 [N, 4, D] bf16, h [N, D] bf16, coef2 [P, N, 24] fp32)."""
    if eps != HC_NORM_EPS:
        raise ValueError(f"the fused hc_post_pre_norm is built for the norm eps {HC_NORM_EPS}, got {eps}")
    if _POST_PRE_NORM_K is None:
        raise RuntimeError("hc_post_pre_norm_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _POST_PRE_NORM_K[KERNEL_PROGS](y.contiguous(), streams.contiguous(), coef.contiguous(), w["fnT"], w["cst"],
                                          norm_w.contiguous())


def hc_pre_norm20_fused(streams, w, norm_w, eps=HC_NORM_EPS):
    """Round 19: `hc_pre_norm_fused` with the short-chain kernel (`mhc_nki.hc_pre_norm20_tkg`) -> (h [N, D] bf16,
    coef [128, N, 24] fp32: pre | post | comb on every partition; row 0 is the coefficient row)."""
    if eps != HC_NORM_EPS:
        raise ValueError(f"the fused hc_pre_norm is built for the norm eps {HC_NORM_EPS}, got {eps}")
    if _PRE_NORM20_K is None:
        raise RuntimeError("hc_pre_norm20_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _PRE_NORM20_K[KERNEL_PROGS](streams.contiguous(), w["fnT"], w["cst128"], norm_w.contiguous())


def hc_post_pre_norm20_fused(y, streams, coef, w, norm_w, eps=HC_NORM_EPS):
    """Round 19: `hc_post_pre_norm_fused` with the short-chain kernel (`mhc_nki.hc_post_pre_norm20_tkg`); coef [128, N,
    24] from `hc_pre_norm20_fused` -> (streams2 [N, 4, D] bf16, h [N, D] bf16, coef2 [128, N, 24] fp32)."""
    if eps != HC_NORM_EPS:
        raise ValueError(f"the fused hc_post_pre_norm is built for the norm eps {HC_NORM_EPS}, got {eps}")
    if _POST_PRE_NORM20_K is None:
        raise RuntimeError("hc_post_pre_norm20_fused needs the NKI kernel (nki / libtorch_neuronx_lite not "
                           "importable)")
    return _POST_PRE_NORM20_K[KERNEL_PROGS](y.contiguous(), streams.contiguous(), coef.contiguous(), w["fnT"],
                                            w["cst128"], norm_w.contiguous())


def hc_post20_fused(y, streams, coef):
    """Round 19: a block's hc_post from the replicated coefficient tensor coef [128, N, 24] (`mhc_nki.hc_post20_tkg`,
    the same FMAs as `hc_post_fused`; no torch glue)."""
    if _POST20_K is None:
        raise RuntimeError("hc_post20_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _POST20_K[KERNEL_PROGS](y.contiguous(), streams.contiguous(), coef.contiguous())


# ------------------------------------------------------------------------------- plan 15: prefill kernels
# At prefill sizes (PREFILL_MIN_N <= N <= PREFILL_MAX_N rows per rank, N % PREFILL_ROW_ALIGN == 0, the bf16 mix) the
# three block-boundary calls run the rows-on-partition NKI kernels of `mhc_prefill_nki` (mhc_nki.md "Prefill kernels
# (plan 15)"); cf is then the kernels' coefficient tensor [N, 24] fp32 (pre | post | comb row-major), passed between
# regions as an opaque pytree like the decode kernels' [128, N, 24]. PREFILL_IMPL "torch" is the named control (today's
# torch sequence; bench / self-test); no fallback: a missing kernel raises.
# i15 plan 41: PREFILL_MAX_N 1024 (was 512): the served prefill chunk is 8192 rows per DP group = 1024 rows per rank at
# tp 8; the kernels are row-local loops over 128-row tiles (hc_pre_norm_pf2 pipelines tiles in pairs: PF2_GROUP).
PREFILL_MIN_N, PREFILL_MAX_N, PREFILL_ROW_ALIGN = 256, 1024, 256  # 2 programs x 128-row tiles
PREFILL_IMPLS = ("pf", "torch")
PREFILL_IMPL = "pf"


def _make_prefill_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .mhc_prefill_nki import (hc_post_pf, hc_post_pf_gp, hc_post_pf_tt, hc_post_pre_norm_pf,
                                      hc_pre_norm_pf, hc_pre_norm_pf2)
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return (None,) * 6
    return tuple(wrap_nki(nki.jit(k)) for k in (hc_pre_norm_pf, hc_post_pre_norm_pf, hc_post_pf, hc_post_pf_tt,
                                                hc_post_pf_gp, hc_pre_norm_pf2))


(_PRE_NORM_PF_K, _POST_PRE_NORM_PF_K, _POST_PF_K, _POST_PF_TT_K, _POST_PF_GP_K,
 _PRE_NORM_PF2_K) = _make_prefill_kernels()


def prefill_fused(N: int, mix_dtype: str = "bf16", impl: str | None = None) -> bool:
    """Plan 15's static dispatch rule: the prefill kernels serve PREFILL_MIN_N <= N <= PREFILL_MAX_N rows (N a multiple
    of PREFILL_ROW_ALIGN) with the bf16 mix while PREFILL_IMPL (or `impl`) is "pf"."""
    impl = PREFILL_IMPL if impl is None else impl
    return (impl == "pf" and mix_dtype == "bf16" and PREFILL_MIN_N <= N <= PREFILL_MAX_N
            and N % PREFILL_ROW_ALIGN == 0)


def _need(k, name):
    if k is None:
        raise RuntimeError(f"{name} needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return k


def hc_pre_norm_pf(streams, w, norm_w, eps=HC_NORM_EPS, variant: str = "pipe"):
    """Plan 15: `hc_pre_norm` at prefill sizes as one NKI kernel (`mhc_prefill_nki.hc_pre_norm_pf`) -> (h [N, D] bf16,
    coef [N, 24] fp32: pre | post | comb). variant "pipe" (default; j41: 0.188 vs 0.267 ms at N 512, bitwise): the
    two-tile pipelined kernel `hc_pre_norm_pf2`; "base": the per-tile kernel `hc_pre_norm_pf` (bench control)."""
    if eps != HC_NORM_EPS:
        raise ValueError(f"the prefill hc_pre_norm is built for the norm eps {HC_NORM_EPS}, got {eps}")
    k = _need(_PRE_NORM_PF2_K if variant == "pipe" else _PRE_NORM_PF_K, f"hc_pre_norm_pf[{variant}]")
    return k[KERNEL_PROGS](streams.contiguous(), w["fnT"], w["cst128"], norm_w.contiguous())


def hc_post_pre_norm_pf(y, streams, coef, w, norm_w, eps=HC_NORM_EPS):
    """Plan 15: `hc_post_pre_norm` at prefill sizes as one NKI kernel; coef [N, 24] from `hc_pre_norm_pf` -> (streams2
    [N, 4, D] bf16, h [N, D] bf16, coef2 [N, 24] fp32)."""
    if eps != HC_NORM_EPS:
        raise ValueError(f"the prefill hc_post_pre_norm is built for the norm eps {HC_NORM_EPS}, got {eps}")
    k = _need(_POST_PRE_NORM_PF_K, "hc_post_pre_norm_pf")
    return k[KERNEL_PROGS](y.contiguous(), streams.contiguous(), coef.contiguous(), w["fnT"], w["cst128"],
                           norm_w.contiguous())


def hc_post_pf(y, streams, coef, variant: str = "stt"):
    """Plan 15: a block's hc_post at prefill sizes from coef [N, 24] (`mhc_prefill_nki.hc_post_pf`; bitwise
    `hc_post_torch` on the same coefficients). variant "tt" / "gp": the bench-only engine splits (same math)."""
    k = {"stt": _POST_PF_K, "tt": _POST_PF_TT_K, "gp": _POST_PF_GP_K}[variant]
    return _need(k, f"hc_post_pf[{variant}]")[KERNEL_PROGS](y.contiguous(), streams.contiguous(), coef.contiguous())


def coef_pf_post_comb(coef):
    """(post [N, 4], comb [N, 4, 4]) of a prefill kernel's coefficient tensor [N, 24]."""
    N = coef.shape[0]
    return coef[:, HC_STREAMS:2 * HC_STREAMS], coef[:, 2 * HC_STREAMS:].reshape(N, HC_STREAMS, HC_STREAMS)


# Round 19: the engine's three decode mHC kernels per implementation (bench / self-test old-against-new):
# (hc_pre_norm(streams, w, norm_w, eps) -> (h, cf), hc_post_pre_norm(y, streams, cf, w, norm_w, eps) -> (s2, h, cf2),
#  hc_post_cf(y, streams, cf) -> s2), each for N <= DECODE_MAX_N rows with the bf16 mix.
def _post_cf17(y, streams, cf):
    return hc_post_fused(y, streams, *coef_post_comb(cf))


# Entries are function names, resolved at call time (`decode_kernels`), so a wrapper installed on the module (the
# static tests' recorders) is what runs; an entry may also hold callables (the fault-injection tests).
DECODE_IMPLS = {"fused17": ("hc_pre_norm_fused", "hc_post_pre_norm_fused", "_post_cf17"),
                "fused20": ("hc_pre_norm20_fused", "hc_post_pre_norm20_fused", "hc_post20_fused")}
DECODE_IMPL = "fused20"  # what hc_pre_norm / hc_post_pre_norm / hc_post_cf run at decode sizes (round 19)


def decode_kernels(impl: str = DECODE_IMPL):
    """(hc_pre_norm, hc_post_pre_norm, hc_post_cf) callables of a decode implementation (DECODE_IMPLS). Traced by
    dynamo inside the engine's regions: plain global name lookups (no globals())."""
    entry = DECODE_IMPLS[impl]
    if not isinstance(entry[0], str):
        return entry
    table = {"hc_pre_norm_fused": hc_pre_norm_fused, "hc_post_pre_norm_fused": hc_post_pre_norm_fused,
             "_post_cf17": _post_cf17, "hc_pre_norm20_fused": hc_pre_norm20_fused,
             "hc_post_pre_norm20_fused": hc_post_pre_norm20_fused, "hc_post20_fused": hc_post20_fused}
    return tuple(table[f] for f in entry)


def hc_pre_fused_coef(streams, w):
    """The round-4 hc_pre kernel's raw outputs (col [N, D] bf16, coef [P, N, 24] fp32) for N <= DECODE_MAX_N rows (the
    round-17 self-test compares the fused kernels' coefficients with them bit for bit)."""
    if _PRE_K is None:
        raise RuntimeError("hc_pre_fused_coef needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _PRE_K[KERNEL_PROGS](streams.contiguous(), w["fnT"], w["cst"])


def coef_post_comb(coef):
    """(post [N, 4], comb [N, 4, 4]) of a fused kernel's coefficient tensor [P, N, 24] (copy 0)."""
    cf = coef[0]
    N = cf.shape[0]
    return cf[:, HC_STREAMS:2 * HC_STREAMS], cf[:, 2 * HC_STREAMS:].reshape(N, HC_STREAMS, HC_STREAMS)


def hc_pre_norm(streams, w, norm_w, eps, *, mix_dtype="fp32"):
    """Round 17: a block's input from its streams: (h [N, D] bf16 = rms_norm(collapsed, norm_w, eps), cf). N <=
    DECODE_MAX_N with the bf16 mix: the fused kernel (cf = its coefficient tensor [P, N, 24]); otherwise exactly
    today's torch sequence `hc_pre_torch` + `common.rms_norm` (cf = (post, comb))."""
    from .common import rms_norm

    if fused(streams.shape[0], mix_dtype):
        return decode_kernels(DECODE_IMPL)[0](streams, w, norm_w, eps)
    if prefill_fused(streams.shape[0], mix_dtype):  # plan 15
        return hc_pre_norm_pf(streams, w, norm_w, eps)
    col, post, comb = hc_pre_torch(streams, w, mix_dtype=mix_dtype)
    return rms_norm(col, norm_w, eps), (post, comb)


def hc_post_pre_norm(y, streams, cf, w, norm_w, eps, *, mix_dtype="fp32"):
    """Round 17: the attention block's residual update with its coefficients `cf` (from `hc_pre_norm`), then the FFN
    block's input: -> (streams2, h, cf2). The fused kernel at decode sizes; otherwise `hc_post_torch` + `hc_pre_norm`
    (today's torch sequence)."""
    if fused(streams.shape[0], mix_dtype):
        return decode_kernels(DECODE_IMPL)[1](y, streams, cf, w, norm_w, eps)
    if prefill_fused(streams.shape[0], mix_dtype):  # plan 15: cf is hc_pre_norm_pf's [N, 24]
        return hc_post_pre_norm_pf(y, streams, cf, w, norm_w, eps)
    s2 = hc_post_torch(y, streams, *cf)
    h, cf2 = hc_pre_norm(s2, w, norm_w, eps, mix_dtype=mix_dtype)
    return s2, h, cf2


def hc_post_cf(y, streams, cf):
    """Round 17: a block's `hc_post` from its coefficients `cf` (a fused kernel's [P, N, 24] tensor or the torch
    path's (post, comb)): the round-4 fused hc_post at decode sizes, `hc_post_torch` otherwise. Plan 15: a prefill
    kernel's [N, 24] tensor -> `hc_post_pf`."""
    if isinstance(cf, tuple):
        return hc_post(y, streams, *cf)
    if cf.dim() == 2:  # plan 15: a prefill kernel's coefficient tensor [N, 24]
        return hc_post_pf(y, streams, cf)
    return decode_kernels(DECODE_IMPL)[2](y, streams, cf)


def hc_pre(streams, w, *, eps=1e-5, hc_eps=1e-6, iters=20, mix_dtype="fp32"):
    """streams [N, 4, D] bf16 -> (collapsed [N, D] bf16, post [N, 4] fp32, comb [N, 4, 4] fp32).
    N <= DECODE_MAX_N with the bf16 mix: the fused kernel (`hc_pre_fused`); otherwise the torch ops (`hc_pre_torch`)."""
    N = streams.shape[0]
    if fused(N, mix_dtype):
        return hc_pre_fused(streams, w, eps=eps, hc_eps=hc_eps, iters=iters)
    return hc_pre_torch(streams, w, eps=eps, hc_eps=hc_eps, iters=iters, mix_dtype=mix_dtype)


def hc_pre_torch(streams, w, *, eps=1e-5, hc_eps=1e-6, iters=20, mix_dtype="fp32"):
    """`hc_pre` as torch ops (prefill sizes; the round-3 decode path). With mix_dtype "bf16" the F.linear output is
    rounded to bf16 (its output dtype) before the fp32 coefficient math; the fused kernel keeps the fp32 accumulation."""
    N, H, D = streams.shape
    flat = streams.reshape(N, H * D).float()
    flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    if mix_dtype == "fp32":
        mix = F.linear(flat, w["fn"].float())
    else:
        mix = F.linear(flat.to(torch.bfloat16), w["fn"].to(torch.bfloat16)).float()
    pre_w, post_w, comb_w = mix.split([H, H, H * H], dim=-1)
    pre_b, post_b, comb_b = w["base"].split([H, H, H * H])
    s = w["scale"]
    pre = torch.sigmoid(pre_w * s[0] + pre_b) + hc_eps
    post = 2 * torch.sigmoid(post_w * s[1] + post_b)
    comb = torch.softmax(comb_w.view(N, H, H) * s[2] + comb_b.view(H, H), dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    collapsed = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(streams.dtype)
    return collapsed, post, comb


def hc_post(y, streams, post, comb):
    """streams_i <- post_i * y + sum_j comb[j, i] * streams_j, fp32 accumulation, BF16 result.
    y [N, D]: round 13: the fp32 sum of the cross-rank partials (the TP / world reduce-scatter of fp32 partials), taken
    as is: the only rounding is the one to the stream dtype at the output (bf16 y is accepted too).
    N <= DECODE_MAX_N rows: the fused kernel (`hc_post_fused`, the same fp32 order); otherwise the torch ops below.

    Written as 4 broadcast FMAs: the matmul / broadcast-sum forms of this 4x4 mix ran 10.8 ms at N=4096 on device,
    this form 2.8 ms (and the reference's bf16 matmul accumulates in fp32 too)."""
    if fused(streams.shape[0]):
        return hc_post_fused(y, streams, post, comb)
    return hc_post_torch(y, streams, post, comb)


def hc_post_torch(y, streams, post, comb):
    """`hc_post` as torch ops (prefill sizes; the round-3 decode path); y fp32 or bf16 (upcast: exact)."""
    sf = streams.float()
    out = post.unsqueeze(-1) * y.float().unsqueeze(1)
    for j in range(streams.shape[1]):
        out = out + comb[:, j, :].unsqueeze(-1) * sf[:, j].unsqueeze(1)
    return out.to(streams.dtype)


# ------------------------------------------------------------------------------------------- embedding / head


def vocab_range(vocab: int, rank: int, size: int) -> tuple[int, int]:
    per = (vocab + size - 1) // size
    return rank * per, min(vocab, (rank + 1) * per)


def shard_head(ck, rank: int, size: int, vocab: int) -> dict:
    a, b = vocab_range(vocab, rank, size)
    per = (vocab + size - 1) // size
    emb = ck.rows("embed_tokens.weight", a, b).to(torch.bfloat16)
    head = ck.rows("lm_head.weight", a, b).to(torch.bfloat16)
    if b - a < per:  # pad the last shard (padded logits are masked to -inf)
        pad = torch.zeros(per - (b - a), emb.shape[1], dtype=torch.bfloat16)
        emb, head = torch.cat([emb, pad]), torch.cat([head, pad])
    return {"embed": emb, "lm_head": head, "norm": load(ck, "norm.weight"),
            "start": torch.tensor(a, dtype=torch.int32), "valid": torch.tensor(b - a, dtype=torch.int32)}


def embed_partial(ids, w):
    """ids [N] int32 -> this rank's partial embedding [N, D] (rows of other shards are zero); TP all-reduce sums."""
    local = ids - w["start"]
    ok = (local >= 0) & (local < w["valid"])
    rows = w["embed"][local.clamp(0, w["embed"].shape[0] - 1).long()]
    return rows * ok.unsqueeze(-1).to(rows.dtype)


def final_hidden(streams, w, eps=1e-5):
    from .common import rms_norm

    return rms_norm(streams.float().mean(dim=1).to(streams.dtype), w["norm"], eps)


def lm_head_logits(h, w):
    """h [N, D] -> local logits [N, V/tp] fp32 with padded vocab rows at -inf."""
    logits = F.linear(h, w["lm_head"]).float()
    col = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(col < w["valid"], logits, torch.full_like(logits, float("-inf")))


def local_argmax(logits, w):
    """(max value [N] fp32, global token id [N] int32) of this shard; combine across TP by max value, lowest id."""
    v, i = logits.max(dim=-1)
    return v, (i.to(torch.int32) + w["start"])


def combine_argmax(vals, ids):
    """vals/ids [tp, N] from all shards -> greedy ids [N]: max value, ties to the lowest token id (shards are
    ordered by vocab range and max() within a shard returns the first index)."""
    best = vals.max(dim=0, keepdim=True).values
    cand = torch.where(vals == best, ids, torch.full_like(ids, 2**31 - 1))
    return cand.min(dim=0).values


# glm-8k1k-c1 plan 5 (the world-sharded head, `EngineConfig.head_world`): rank (g, t) of a 32-rank replica computes
# the logits of EVERY DP group's rows over quarter g of its TP vocab shard t (154880 = 8 x 19360 = 32 x 4840: no
# padding), so each vocab column is still computed once per row, by the same F.linear at the same precision; one world
# all-gather of the packed local (max value, id) pairs and `combine_argmax` over the 32 shards (lowest id on ties: a
# shard's max() returns its first index and the minimum is taken over token ids, not ranks) give every group's ids.
# Device probe glm-8k1k-c1 j25 (one LNC2 core, the real lm_head): every logit of the 32 quarters on 32 rows is bitwise
# the TP head's matching columns ([8 x 19360] per group), on random, checkpoint-derived and MTP-form hidden and on
# planted ties (duplicated lm_head rows tie bit for bit; the lowest id wins in both forms); lm_head_logits +
# local_argmax 0.3885 ms at [8 x 19360] vs 0.1190-0.1198 ms per [32 x 4840] quarter.


def head_quarter(w: dict, part: int, parts: int) -> dict:
    """The rows [part * Q, (part + 1) * Q) of a TP head shard `w` (`shard_head`; Q = its padded rows / parts) as a head
    shard of its own: a contiguous copy of those lm_head rows, start + part * Q, valid clamped to [0, Q] (the padded
    rows of the last shard stay masked), the final norm. CPU tensors (the engine moves the result to the device)."""
    per = w["lm_head"].shape[0]
    assert per % parts == 0, ("the quarter split needs a divisible shard", per, parts)
    q = per // parts
    valid = torch.clamp(w["valid"] - part * q, 0, q).to(w["valid"].dtype)
    return {"lm_head": w["lm_head"][part * q:(part + 1) * q].clone(), "start": w["start"] + part * q,
            "valid": valid, "norm": w["norm"]}


def pack_argmax(vals, ids):
    """Local (max value [N] fp32, id [N] int32) -> [N, 2] fp32 (ids < 2^24 are exact in fp32): one all-gather."""
    return torch.stack([vals, ids.to(torch.float32)], -1)


def combine_packed(packed):
    """[S, N, 2] packed pairs of S shards -> greedy ids [N] int32 (`combine_argmax`)."""
    return combine_argmax(packed[..., 0], packed[..., 1].to(torch.int32))
