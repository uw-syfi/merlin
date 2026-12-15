"""Torch side of the plan-46 GDN decode core kernel ``gdn_layer_nki.gdn_core_tkg`` ("G1"): weight layouts, the pool
formats of the deferred MTP state commit, the wrapper, a host fold, and the on-device self-test against the torch decode
path (``gdn.gdn_decode(impl="torch")``, every per-position state, the accepted one adopted on the host).

Pools (one slot per request; no MTP candidate slots):
    conv   [S W6, C] (W6 = 3 + L)   the window: rows 0..2 the taps before the previous step, rows 3.. its L raw inputs;
                                    channels program-major (`core_channel_perm`). The next step reads rows [acc, acc+3).
    ssm    [S, HV 128 128] fp32     S_base: the state before the previous step's tokens; row layout "hkv" [HV, k, v]
                                    (G1, the engine's ssm layout) or "pkhv" [P, k, Hp, v] (job-2 DMA variants,
                                    `ssm_layout`)
    pend   [S, P 128 PW] fp32       the previous step's (k, u, e^g) per position (`gdn_layer_nki` docstring)
A request fresh from prefill has acc 0 (its window in rows 0..2, its state in ssm; the record is multiplied by 0).
"""

from __future__ import annotations

import os

import torch

from . import gdn as G

D = 128
NTAP = 3
FP8_MAX = 240.0  # Trainium2 IEEE-style float8_e4m3 max finite normal (zero exp-15 bytes)
GDN_FP8_W_ENV = "FLASHNEXT_GDN_FP8_W"


def gdn_fp8_weights_enabled() -> bool:
    """Opt-in FP8 E4M3 G1 in_proj/out_proj weights (FLASHNEXT_GDN_FP8_W=1): -14.45 MB/L (-520 MB/step & -520 MB HBM)."""
    return os.environ.get(GDN_FP8_W_ENV, "0").strip() == "1"


def _quant_e4m3_rowwise(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel FP8 E4M3 quantization clamped to [-240, 240] (zero Trainium Inf/NaN exponent-15 bytes)."""
    amax = w_f32.abs().amax(dim=-1, keepdim=True)
    scale = (amax / FP8_MAX).clamp_min(1e-30)
    wq = (w_f32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return wq, scale.squeeze(-1)


def core_channel_perm(dims: G.GDNDims, nprog: int = 2) -> torch.Tensor:
    """Rank conv-channel index (q | k | v order of `shard_conv_channels`) of each program-major channel."""
    kd = dims.hk * D
    kp, hp = dims.hk // nprog, dims.hv // nprog
    idx = []
    for p in range(nprog):
        idx.append(torch.arange(p * kp * D, (p + 1) * kp * D))
        idx.append(kd + torch.arange(p * kp * D, (p + 1) * kp * D))
        idx.append(2 * kd + torch.arange(p * hp * D, (p + 1) * hp * D))
    return torch.cat(idx)


def prep_core_weights(w: dict, dims: G.GDNDims, nprog: int = 2, fp8_w: bool | None = None) -> dict:
    """g1_* layouts of gdn_core_tkg from one rank's `shard_gdn_weights` dict (host tensors): wi [P, 128, KH WP],
    wo [P, 128, HV HO], conv_cm [128, C / 128, 4] (program-major), plus `gdn_aux` (as nki_fused2).
    With `fp8_w=True` (or `FLASHNEXT_GDN_FP8_W=1`): quantizes `g1_wi` and `g1_wo` per output channel to Trainium
    FP8 E4M3 (`[-240, 240]`, zero exp-15 bytes) and adds `g1_s_wi [P, WP]` and `g1_s_wo [P, HO]` fp32 scales."""
    if fp8_w is None:
        fp8_w = gdn_fp8_weights_enabled()
    H, hk, hv = dims.hidden, dims.hk, dims.hv
    kp, hp = hk // nprog, hv // nprog
    kd, vd = hk * D, hv * D
    qkv, z, b, a = (w[k].to(torch.bfloat16) for k in ("qkv", "z", "b", "a"))
    wis, s_wis = [], []
    for p in range(nprog):
        rows = [qkv[p * kp * D:(p + 1) * kp * D], qkv[kd + p * kp * D:kd + (p + 1) * kp * D],
                qkv[2 * kd + p * hp * D:2 * kd + (p + 1) * hp * D], z[p * hp * D:(p + 1) * hp * D],
                b[p * hp:(p + 1) * hp], a[p * hp:(p + 1) * hp]]
        wp = torch.cat(rows)  # [WP, H]
        WP = wp.shape[0]
        if fp8_w:
            wp_q, sw = _quant_e4m3_rowwise(wp.float())
            wis.append(wp_q.t().reshape(H // D, D, WP).permute(1, 0, 2).reshape(D, (H // D) * WP))
            s_wis.append(sw)
        else:
            wis.append(wp.t().reshape(H // D, D, WP).permute(1, 0, 2).reshape(D, (H // D) * WP))
    HO = H // nprog
    out = w["out"].to(torch.bfloat16)  # [H, HV 128]
    wos, s_wos = [], []
    for p in range(nprog):
        op = out[p * HO:(p + 1) * HO]
        if fp8_w:
            op_q, so = _quant_e4m3_rowwise(op.float())
            wos.append(op_q.reshape(HO, hv, D).permute(2, 1, 0).reshape(D, hv * HO))
            s_wos.append(so)
        else:
            wos.append(op.reshape(HO, hv, D).permute(2, 1, 0).reshape(D, hv * HO))
    conv = w["conv"].float()[core_channel_perm(dims, nprog)]
    C, K = conv.shape
    cm = conv.reshape(C // D, D, K).permute(1, 0, 2).contiguous()
    aux = torch.cat([w["norm"].float().reshape(D, 1), w["dt_bias"].float().reshape(1, hv).expand(D, hv),
                     (-torch.exp(w["A_log"].float())).reshape(1, hv).expand(D, hv)], dim=1).contiguous()
    assert vd == hv * D
    res = {"g1_wi": torch.stack(wis).contiguous(), "g1_wo": torch.stack(wos).contiguous(), "g1_conv_cm": cm,
           "gdn_aux": aux}
    if fp8_w:
        res["g1_s_wi"] = torch.stack(s_wis).contiguous()
        res["g1_s_wo"] = torch.stack(s_wos).contiguous()
    return res


def pend_width(dims: G.GDNDims, L: int, nprog: int = 2) -> int:
    return (dims.hk // nprog + 2 * (dims.hv // nprog)) * L


def new_core_pools(num_slots: int, dims: G.GDNDims, L: int, device="cpu", conv_dtype=torch.float32, nprog: int = 2,
                   ssm_dtype=torch.float32):
    """Zeroed (conv [S W6, C], ssm [S, HV 128 128], pend [S, P 128 PW])."""
    W6 = NTAP + L
    conv = torch.zeros(num_slots * W6, dims.conv_dim, dtype=conv_dtype, device=device)
    ssm = torch.zeros(num_slots, dims.hv * D * D, dtype=ssm_dtype, device=device)
    pend = torch.zeros(num_slots, nprog * D * pend_width(dims, L, nprog), dtype=torch.float32, device=device)
    return conv, ssm, pend


def ssm_hkv(row: torch.Tensor, dims: G.GDNDims, layout: str = "hkv", nprog: int = 2) -> torch.Tensor:
    """A slot's ssm row as [HV, 128 k, 128 v] (a view for "hkv", a copy for "pkhv")."""
    if layout == "hkv":
        return row.reshape(dims.hv, D, D)
    hp = dims.hv // nprog
    return row.reshape(nprog, D, hp, D).permute(0, 2, 1, 3).reshape(dims.hv, D, D)


def ssm_row(state: torch.Tensor, dims: G.GDNDims, layout: str = "hkv", nprog: int = 2) -> torch.Tensor:
    """[HV, 128, 128] -> a slot's flat ssm row in `layout`."""
    if layout == "hkv":
        return state.reshape(-1)
    hp = dims.hv // nprog
    return state.reshape(nprog, hp, D, D).permute(0, 2, 1, 3).reshape(-1)


def set_slot(conv, ssm, slot: int, conv_state: torch.Tensor, ssm_state: torch.Tensor, dims: G.GDNDims, L: int,
             nprog: int = 2, layout: str = "hkv") -> None:
    """Host: put a request's committed state (torch layouts: conv [C, 3] rank order, ssm [HV, 128, 128]) into a G1
    slot as a fresh-from-prefill request (window rows 0..2; the caller passes acc 0)."""
    W6 = NTAP + L
    perm = core_channel_perm(dims, nprog)
    conv[slot * W6:slot * W6 + NTAP] = conv_state[perm].t().to(conv.dtype)
    ssm[slot] = ssm_row(ssm_state, dims, layout, nprog).to(ssm.dtype)


def window_taps(conv, slot: int, acc: int, dims: G.GDNDims, L: int, nprog: int = 2) -> torch.Tensor:
    """Host: the committed conv state [C, 3] (rank order) of a G1 slot after acc accepted tokens."""
    W6 = NTAP + L
    perm = core_channel_perm(dims, nprog)
    rows = conv[slot * W6 + acc:slot * W6 + acc + NTAP].t()  # [C (program-major), 3]
    out = torch.empty_like(rows)
    out[perm] = rows
    return out


def fold_state(srow: torch.Tensor, pend_row: torch.Tensor, acc: int, dims: G.GDNDims, L: int,
               nprog: int = 2, layout: str = "hkv") -> torch.Tensor:
    """Host fp64: the committed state [HV, 128, 128] after acc of the record's L tokens."""
    hv, hk = dims.hv, dims.hk
    kp, hp = hk // nprog, hv // nprog
    rep = hv // hk
    PW = pend_width(dims, L, nprog)
    S = ssm_hkv(srow, dims, layout, nprog).double().clone()
    pr = pend_row.reshape(nprog, D, PW).double()
    for p in range(nprog):
        k = pr[p, :, 0:kp * L].reshape(D, kp, L)
        u = pr[p, :, kp * L:(kp + hp) * L].reshape(D, hp, L)
        a = pr[p, 0, (kp + hp) * L:].reshape(hp, L)
        for hl in range(hp):
            h = p * hp + hl
            for s in range(acc):
                S[h] = a[hl, s] * S[h] + torch.outer(k[:, hl // rep, s], u[:, hl, s])
    return S


def core_indices(slots: torch.Tensor, acc: torch.Tensor, L: int, num_slots: int):
    """(slots [1, B], crd [1, B], cwr [1, B] int32, sel [1, B (L + 1)] fp32) for gdn_core_tkg (host or device)."""
    W6 = NTAP + L
    sl = slots.reshape(1, -1).clamp(0, num_slots - 1).to(torch.int32)
    ac = acc.reshape(1, -1).clamp(0, L).to(torch.int32)
    sel = torch.nn.functional.one_hot(ac.reshape(-1).long(), L + 1).to(torch.float32).reshape(1, -1)
    return sl, sl * W6 + ac, sl * W6, sel


# Distinct B03 __qualname__ tags per (GDN layer mod stride in a decode block region, sub-batch chunk):
# g0..g2 for stride=4, plus g4..g6 (block8) and g8..g10 (block12) with 'b'/'c' chunk suffixes for B24/B32.
# Pre-built at import time so dynamo never defines nki.jit during tracing.
G1_TAGS = ("", "g0", "g0b", "g0c", "g1", "g1b", "g1c", "g2", "g2b", "g2c", "c1", "c2")
G1_COARSE_TAGS = ("g4", "g4b", "g5", "g5b", "g6", "g6b", "g8", "g8b", "g9", "g9b", "g10", "g10b")
G1_COARSE_VARIANTS = ("g1", "d2h9_ring8", "d2h9_full")
G1_PREBUILD_VARIANTS = ("g1", "d2h", "d2h2", "d2h3a", "d2h3", "d2p",
                        "d2h4_dir", "d2h4_nop", "d2h4", "d2h4_stw",
                        "d2h5_mb8", "d2h5_mb8_s1", "d2h5_mb8_pre", "d2h5_mb8_s1_early",
                        "d2h6_mb4", "d2h6_mb4_s1",
                        "d2h7_stw", "d2h7_rsqrt", "d2h7_pipe", "d2h7_nopool", "d2h7_pkhv",
                        "d2h8_base", "d2h8_commit_ovl", "d2h8_recur_opt", "d2h8_wo_st", "d2h8_full", "d2h8_hw3",
                        "d2h9_fast_conv", "d2h9_mb8_tpipe", "d2h9_ring8", "d2h9_full")
_K: dict = {}


_SSM_LAYOUTS = {
    "g1": "hkv", "d2": "pkhv", "d2e": "pkhv", "d2h": "hkv",
    "d2h2": "hkv", "d2h3a": "hkv", "d2h3": "hkv", "d2h3_stw": "hkv",
    "d2p": "pkhv", "d2p_stw": "pkhv",
    "d2h4_dir": "hkv", "d2h4_nop": "hkv", "d2h4": "hkv", "d2h4_stw": "hkv",
    "d2h5_mb8": "hkv", "d2h5_mb8_s1": "hkv", "d2h5_mb8_pre": "hkv", "d2h5_mb8_s1_early": "hkv",
    "d2h6_mb4": "hkv", "d2h6_mb4_s1": "hkv",
    "d2h7_stw": "hkv", "d2h7_rsqrt": "hkv", "d2h7_pipe": "hkv", "d2h7_nopool": "hkv", "d2h7_pkhv": "pkhv",
    "d2h8_base": "hkv", "d2h8_commit_ovl": "hkv", "d2h8_recur_opt": "hkv",
    "d2h8_wo_st": "hkv", "d2h8_full": "hkv", "d2h8_hw3": "hkv",
    "d2h9_fast_conv": "hkv", "d2h9_mb8_tpipe": "hkv", "d2h9_ring8": "hkv", "d2h9_full": "hkv",
    "d3": "pkhv", "d2r": "pkhv",
}


def ssm_layout(variant: str = "g1") -> str:
    try:
        from . import gdn_layer_nki as K

        return K.CORE_VARIANTS[variant][1]
    except ImportError:
        return _SSM_LAYOUTS[variant]


def _kkey(variant: str, floor: bool, tag: str = "", fp8_w: bool = False, ablate: str | None = None) -> str:
    base = ("f_" if floor else "") + ("k" if variant == "g1" else f"k_{variant}")
    if fp8_w and not floor:
        base += "_fp8"
    if ablate and not floor:
        base += f"_ab_{ablate}"
    return f"{base}@{tag}" if tag else base


def _prebuild_g1_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_layer_nki as K
    except ImportError:
        return {}
    out = {}
    coarse_vs = set(G1_COARSE_VARIANTS)
    env_v = os.environ.get("FLASHNEXT_GDN_G1_VARIANT", "").strip()
    if env_v in G1_PREBUILD_VARIANTS:
        coarse_vs.add(env_v)
    for v in G1_PREBUILD_VARIANTS:
        tags = G1_TAGS + G1_COARSE_TAGS if v in coarse_vs else G1_TAGS
        for fp8_w in (False, True):
            for t in tags:
                if not t:
                    fn = (K.CORE_KERNELS_FP8 if fp8_w else K.CORE_KERNELS)[v]
                else:
                    fn = K.make_core_kernel(v, tag=t, fp8_w=fp8_w)
                out[_kkey(v, False, t, fp8_w=fp8_w)] = wrap_nki(nki.jit(fn))
    for v, fn in K.FLOOR_KERNELS.items():
        out[_kkey(v, True)] = wrap_nki(nki.jit(fn))
    for (v, a), fn in K.ABLATE_KERNELS.items():
        out[_kkey(v, False, ablate=a)] = wrap_nki(nki.jit(fn))
    return out


_K.update(_prebuild_g1_kernels())


def core_kernel(variant: str = "g1", floor: bool = False, tag: str = "", fp8_w: bool = False,
                ablate: str | None = None):
    """wrap_nki(nki.jit(the variant's core kernel, its DMA floor, or an ablation entry)), built outside tracing."""
    key = _kkey(variant, floor, tag, fp8_w=fp8_w, ablate=ablate)
    if key not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_layer_nki as K

        if ablate and not floor:
            fn = K.make_core_kernel(variant, tag=tag, fp8_w=fp8_w, ablate=ablate)
        elif fp8_w and not floor:
            fn = K.CORE_KERNELS_FP8[variant] if not tag else K.make_core_kernel(variant, tag=tag, fp8_w=True)
        else:
            fn = (K.FLOOR_KERNELS if floor else K.CORE_KERNELS)[variant] if not tag else K.make_core_kernel(variant, tag=tag)
        _K[key] = wrap_nki(nki.jit(fn))
    return _K[key]


def gdn_core(x, w, conv, ssm, pend, sl, crd, cwr, sel, variant: str = "g1", floor: bool = False, tag: str = "",
             ablate: str | None = None):
    """x [B, L, H] or [N, H] bf16 -> the rank's out_proj partial [N, H] bf16 (gdn_core_tkg on the LNC2 grid). The
    kernel reads and writes the three pools in place (consumed-pools contract, as gdn.gdn_decode nki_fused2)."""
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    if "g1_s_wi" in w and not floor:
        return core_kernel(variant, False, tag, fp8_w=True, ablate=ablate)[2](
            x2, w["g1_wi"], w["g1_wo"], w["g1_s_wi"], w["g1_s_wo"],
            conv, ssm, pend, w["g1_conv_cm"], w["gdn_aux"], sl, crd, cwr, sel)
    return core_kernel(variant, floor, tag, fp8_w=False, ablate=ablate)[2](
        x2, w["g1_wi"], w["g1_wo"], conv, ssm, pend, w["g1_conv_cm"], w["gdn_aux"], sl, crd, cwr, sel)


# ------------------------------------------------------------------------------------------------- self-test
ACC_PATTERN = (3, 1, 2, 3)
TOL_Y = 1e-2  # partial y and conv window vs the torch path (bf16 activations)
TOL_SSM = 2e-3  # committed state vs the torch path: the in-kernel in_proj GEMM rounds yin in its own fp32 order
TOL_FOLD = 2e-5  # S_in vs the fp64 fold of the kernel's own stored record (the sequential recurrence)


def _ref_step(x, wt, cpool, spool, slots, dims, L):
    """The torch decode path on CPU: per-position states into B L candidate slots appended to the pools."""
    B = slots.numel()
    S = cpool.shape[0]
    cp = torch.cat([cpool, cpool.new_zeros(B * L, *cpool.shape[1:])])
    sp = torch.cat([spool, spool.new_zeros(B * L, *spool.shape[1:])])
    osl = torch.arange(S, S + B * L).reshape(B, L)
    y = G.gdn_decode(x, wt, cp, sp, slots, osl, dims, impl="torch")
    return y.reshape(B * L, -1), cp[S:].reshape(B, L, *cpool.shape[1:]), sp[S:].reshape(B, L, *spool.shape[1:])


def core_self_test(w_host: dict, dims: G.GDNDims, device, B: int = 8, L: int = 3, steps: int = 4,
                   conv_dtype=torch.float32, pad: bool = True, reuse: bool = True, run=None, log=print,
                   seed: int = 4646, variant: str = "g1", ssm_dtype=torch.float32, fp8_w: bool | None = None) -> dict:
    """gdn_core_tkg over `steps` chained steps on the same pools, against the torch decode path and against itself.

    w_host: one rank's `shard_gdn_weights` dict (host). Accepted counts vary per request and step (ACC_PATTERN,
    clipped to L); with `pad` the last request is a padded row on scratch slot 0; with `reuse` request 0's slot is
    re-initialized at step 2 (a new request: fresh state, acc 0, its stale record must be ignored); the initial records
    are random (acc 0 must ignore them). Every step, for every real request:
      fold      the S_in written at entry vs the fp64 sequential recurrence over the kernel's previous S_base and stored
                record at the request's acc (`fold_state`): rel < TOL_FOLD (exact up to fp32 rounding)
      window    the window's entry taps bitwise equal to rows [acc, acc + 3) of the previous window (exact deferral)
      torch     the partial y rel < TOL_Y, S_in rel < TOL_SSM vs the adopted torch state, the entry taps rel < TOL_Y
      pools     every slot outside the batch bitwise unchanged; finite y
    and after the last step the host fold / window at the last acc against the torch path. Raises RuntimeError on a
    mismatch. ``run(fn, *args)`` runs one region and returns its output on CPU, the pools mutated in place
    (default: runtime.compile on `device`). With `fp8_w=True` (or `FLASHNEXT_GDN_FP8_W=1`), builds FP8 E4M3 `g1_wi` /
    `g1_wo` and checks the NKI kernel against the dequantized torch weights at the same tight `TOL_Y` / `tol_ssm`."""
    if fp8_w is None:
        fp8_w = gdn_fp8_weights_enabled()
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            return rt_compile(fn)(*args).cpu()

    g = torch.Generator().manual_seed(seed + 31 * B + L)
    nprog = 2
    lay = ssm_layout(variant)
    wkh = prep_core_weights(w_host, dims, nprog, fp8_w=fp8_w)
    if fp8_w:
        from ..engine.decode_pd import g1_classic_proj

        qkvzba_dq, out_dq = g1_classic_proj(wkh["g1_wi"], wkh["g1_wo"], dims, nprog,
                                            s_wi=wkh["g1_s_wi"], s_wo=wkh["g1_s_wo"])
        qkv_dq, z_dq, b_dq, a_dq = G.in_proj_parts(qkvzba_dq, dims.conv_dim, dims.hv, dims.dv)
        w_ref = dict(w_host, qkv=qkv_dq, z=z_dq, b=b_dq, a=a_dq, out=out_dq)
    else:
        w_ref = w_host
    wt = G.prepare_gdn_weights(w_ref, "cpu")
    wk = {k: v.to(device) for k, v in wkh.items()}
    S = 2 + B  # scratch 0, request slots 1..B, one slot never in the batch
    nreal = B - 1 if (pad and B > 1) else B
    slots = torch.arange(1, B + 1)
    if nreal < B:
        slots[B - 1] = 0
    rc = torch.zeros(S, dims.conv_dim, NTAP, dtype=conv_dtype)  # reference pools (torch layout)
    rs = torch.zeros(S, dims.hv, D, D, dtype=ssm_dtype)
    cv, ss, pd = new_core_pools(S, dims, L, "cpu", conv_dtype, nprog, ssm_dtype=ssm_dtype)

    def fresh(slot, c_pool, s_pool):
        c = torch.randn(dims.conv_dim, NTAP, generator=g).bfloat16().to(conv_dtype)
        s = (torch.randn(dims.hv, D, D, generator=g) * 0.05).to(ssm_dtype)
        rc[slot], rs[slot] = c, s
        set_slot(c_pool, s_pool, slot, c, s, dims, L, nprog, lay)

    for s_ in range(S):
        fresh(s_, cv, ss)
    pd.normal_(generator=g).mul_(0.1)  # stale records: acc 0 must ignore them
    dev = [t.to(device) for t in (cv, ss, pd)]
    acc_prev = torch.zeros(B, dtype=torch.long)
    keys = ("rel_y", "rel_fold", "window_exact", "rel_ssm", "rel_conv", "untouched", "finite")
    res = dict(B=B, L=L, steps=steps, conv=str(conv_dtype).split(".")[-1], ssm=str(ssm_dtype).split(".")[-1],
               **{k: [] for k in keys})
    tol_fold = 5e-3 if ssm_dtype == torch.bfloat16 else TOL_FOLD
    tol_ssm = 8e-3 if ssm_dtype == torch.bfloat16 else TOL_SSM
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))  # noqa: E731
    bad = []
    keep = torch.ones(S, dtype=torch.bool)
    keep[slots] = False
    snap = [t.clone() for t in (cv, ss, pd)]
    real = [int(slots[b]) for b in range(nreal)]
    for step in range(steps):
        if reuse and step == 2:  # request 0's slot handed to a new request (prefill wrote it; acc 0)
            c_, s_, p_ = (t.cpu() for t in dev)
            fresh(real[0], c_, s_)
            dev = [t.to(device) for t in (c_, s_, p_)]
            acc_prev[0] = 0
        prev = [t.cpu().clone() for t in dev]
        x = torch.randn(B, L, dims.hidden, generator=g).bfloat16()
        yr, cc, sc = _ref_step(x, wt, rc, rs, slots, dims, L)
        sl, crd, cwr, sel = core_indices(slots, acc_prev, L, S)

        def fn(x, c, s, p, sl, crd, cwr, sel):
            return gdn_core(x, wk, c, s, p, sl, crd, cwr, sel, variant).contiguous()

        y = run(fn, x.to(device), *dev, sl.to(device), crd.to(device), cwr.to(device), sel.to(device)).float()
        c_, s_, p_ = (t.cpu() for t in dev)
        v = dict(
            rel_y=rel(y[:nreal], yr[:nreal].float()),
            rel_fold=max(rel(ssm_hkv(s_[sl_], dims, lay, nprog),
                             fold_state(prev[1][sl_], prev[2][sl_], int(acc_prev[b]), dims, L, nprog, lay))
                         for b, sl_ in enumerate(real)),
            window_exact=all(torch.equal(window_taps(c_, sl_, 0, dims, L, nprog),
                                         window_taps(prev[0], sl_, int(acc_prev[b]), dims, L, nprog))
                             for b, sl_ in enumerate(real)),
            rel_ssm=max(rel(ssm_hkv(s_[sl_], dims, lay, nprog), rs[sl_]) for sl_ in real),
            rel_conv=max(rel(window_taps(c_, sl_, 0, dims, L, nprog), rc[sl_]) for sl_ in real),
            untouched=all(torch.equal(a.reshape(S, -1)[keep], b_.reshape(S, -1)[keep])
                          for a, b_ in zip((c_, s_, p_), snap)),
            finite=bool(torch.isfinite(y[:nreal]).all()))
        for k_ in keys:
            res[k_].append(v[k_])
        ok = (v["rel_y"] < TOL_Y and v["rel_fold"] < tol_fold and v["window_exact"] and v["rel_ssm"] < tol_ssm
              and v["rel_conv"] < TOL_Y and v["untouched"] and v["finite"])
        if not ok:
            bad.append(step)
            log(f"gdn_core self-test step {step} MISMATCH: {v}\n  y[0,:6] {y[0, :6].tolist()}\n"
                f"  ref[0,:6] {yr[0, :6].float().tolist()}")
        acc = torch.tensor([ACC_PATTERN[(step + b) % len(ACC_PATTERN)] for b in range(B)]).clamp(1, L)
        for b, sl_ in enumerate(real):  # the host adopts the accepted position's state
            rc[sl_] = cc[b, acc[b] - 1]
            rs[sl_] = sc[b, acc[b] - 1]
        acc_prev = acc
    c_, s_, p_ = (t.cpu() for t in dev)
    ef = max(rel(fold_state(s_[sl_], p_[sl_], int(acc_prev[b]), dims, L, nprog, lay), rs[sl_])
             for b, sl_ in enumerate(real))
    cf = max(rel(window_taps(c_, sl_, int(acc_prev[b]), dims, L, nprog), rc[sl_]) for b, sl_ in enumerate(real))
    res.update(rel_ssm_last=ef, rel_conv_last=cf)
    if not (ef < tol_ssm and cf < TOL_Y):
        bad.append("final")
    ok = not bad
    from . import gdn_layer_nki as K

    res["kernel"] = K.kernel_name(variant, fp8_w=fp8_w)
    res["fp8_w"] = bool(fp8_w)
    log(f"{res['kernel']} self-test (B={B} L={L} steps={steps} conv {res['conv']} ssm {res['ssm']} "
        f"w={'fp8' if fp8_w else 'bf16'}) "
        f"{'ok' if ok else 'FAILED'}: "
        f"max rel_y {max(res['rel_y']):.3e} fold {max(res['rel_fold']):.3e} window_exact {all(res['window_exact'])} "
        f"vs torch: ssm {max(res['rel_ssm'] + [ef]):.3e} conv {max(res['rel_conv'] + [cf]):.3e}; "
        f"untouched {all(res['untouched'])} finite {all(res['finite'])}")
    if not ok:
        raise RuntimeError(f"gdn_core self-test failed at {bad}: {res}")
    return res


def _random_core_state(dims, B, L, S, conv_dtype, g, nprog=2):
    """Random pools (hkv layout; finite records with a in (0.6, 1)), batch slots 1..B-1 + scratch 0, varied acc."""
    cv, ss, pd = new_core_pools(S, dims, L, "cpu", conv_dtype, nprog)
    cv.copy_(torch.randn(cv.shape, generator=g).bfloat16().to(conv_dtype))
    ss.normal_(generator=g).mul_(0.05)
    pd.normal_(generator=g).mul_(0.1)
    PW = pend_width(dims, L, nprog)
    kp, hp = dims.hk // nprog, dims.hv // nprog
    pv = pd.view(S, nprog, D, PW)
    pv[:, :, :, (kp + hp) * L:] = (pv[:, :, 0:1, (kp + hp) * L:].abs() * 0.3 + 0.6).expand(-1, -1, D, -1)
    slots = torch.arange(1, B + 1)
    if B > 1:
        slots[B - 1] = 0
    acc = torch.tensor([(1 + b) % (L + 1) for b in range(B)])
    return cv, ss, pd, slots, acc


def relayout_ssm(ss: torch.Tensor, dims: G.GDNDims, src: str, dst: str, nprog: int = 2) -> torch.Tensor:
    """A whole ssm pool [S, HV 128 128] from row layout src to dst."""
    if src == dst:
        return ss.clone()
    return torch.stack([ssm_row(ssm_hkv(r, dims, src, nprog), dims, dst, nprog) for r in ss])


def variant_bitwise_check(w_host: dict, dims: G.GDNDims, device, variant: str, B: int = 8, L: int = 3,
                          steps: int = 2, run=None, seed: int = 4747) -> dict:
    """`steps` chained steps of `variant` and of G1 from the same pools (the variant's ssm in its own layout): the
    partials and the pools (ssm compared in [HV, k, v]) must be bitwise equal (the variants differ only in DMAs).
    Returns the flags; the caller decides."""
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            return rt_compile(fn)(*args).cpu()

    g = torch.Generator().manual_seed(seed)
    S = 2 + B
    lay = ssm_layout(variant)
    wk = {k: v.to(device) for k, v in prep_core_weights(w_host, dims).items()}
    cv, ss, pd, slots, acc = _random_core_state(dims, B, L, S, torch.float32, g)
    pools = {"g1": [cv.clone().to(device), ss.clone().to(device), pd.clone().to(device)],
             variant: [cv.clone().to(device), relayout_ssm(ss, dims, "hkv", lay).to(device), pd.clone().to(device)]}
    res = dict(variant=variant, part_equal=True, pools_equal=True, steps=steps)
    for step in range(steps):
        x = torch.randn(B * L, dims.hidden, generator=g).bfloat16().to(device)
        idx = [t.to(device) for t in core_indices(slots, acc, L, S)]
        outs = {}
        for v in ("g1", variant):
            def fn(x, c, s_, p_, sl, crd, cwr, sel, v=v):
                return gdn_core(x, wk, c, s_, p_, sl, crd, cwr, sel, v).contiguous()

            outs[v] = run(fn, x, *pools[v], *idx)
        a, b_ = ([t.cpu() for t in pools[v]] for v in ("g1", variant))
        b_[1] = relayout_ssm(b_[1], dims, lay, "hkv")
        res["part_equal"] &= torch.equal(outs["g1"].view(torch.int16), outs[variant].view(torch.int16))
        res["pools_equal"] &= all(torch.equal(x_.view(torch.int32), y_.view(torch.int32)) for x_, y_ in zip(a, b_))
        acc = torch.tensor([(2 + b + step) % (L + 1) for b in range(B)])
    return res


def floor_layout(dims: G.GDNDims, B: int, nprog: int = 2) -> dict:
    """Sink columns of gdn_dma_floor_tkg within a program's HO block."""
    KH, HV = dims.hidden // D, dims.hv
    return dict(wi=0, wo=KH, sb=KH + HV, pd=KH + HV + B, cs=KH + HV + 2 * B, sel=KH + HV + 2 * B + 1,
                wc=KH + HV + 2 * B + 2, ax=KH + HV + 2 * B + 3, x=KH + HV + 2 * B + 4)


def floor_check(w_host: dict, dims: G.GDNDims, device, variant: str = "g1", B: int = 8, L: int = 3, run=None,
                seed: int = 4848) -> dict:
    """One call of the variant's DMA floor on random pools: every sink column equals column 0 of its source tile
    (rounded to bf16), the S_base rows and records are unchanged and the batch's windows zeroed. Raises on mismatch."""
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            return rt_compile(fn)(*args).cpu()

    nprog = 2
    g = torch.Generator().manual_seed(seed)
    S = 2 + B
    N = B * L
    W6 = NTAP + L
    lay = ssm_layout(variant)
    wkh = prep_core_weights(w_host, dims, nprog)
    wk = {k: v.to(device) for k, v in wkh.items()}
    cv, ss, pd, slots, acc = _random_core_state(dims, B, L, S, torch.float32, g)
    ss = relayout_ssm(ss, dims, "hkv", lay)
    idx = core_indices(slots, acc, L, S)
    dev = [t.clone().to(device) for t in (cv, ss, pd)]
    x = torch.randn(N, dims.hidden, generator=g).bfloat16()

    def fn(x, c, s_, p_, sl, crd, cwr, sel):
        return gdn_core(x, wk, c, s_, p_, sl, crd, cwr, sel, variant, floor=True).contiguous()

    out = run(fn, x.to(device), *dev, *[t.to(device) for t in idx]).float()
    c2, s2, p2 = (t.cpu() for t in dev)
    H, HO, KH, HV = dims.hidden, dims.hidden // nprog, dims.hidden // D, dims.hv
    kp, hp = dims.hk // nprog, dims.hv // nprog
    NTL = 2 * kp + hp
    CP = NTL * D
    WP = wkh["g1_wi"].shape[2] // KH
    PW = pend_width(dims, L, nprog)
    lo = floor_layout(dims, B, nprog)
    bf = lambda t: t.float().bfloat16().float()  # noqa: E731
    crd = idx[1].reshape(-1)
    bad = []
    for p in range(nprog):
        blk = out[:, p * HO:(p + 1) * HO]
        exp = {}
        for kc in range(KH):
            exp[lo["wi"] + kc] = wkh["g1_wi"][p, 0:N, kc * WP]
        for gg in range(HV):
            exp[lo["wo"] + gg] = wkh["g1_wo"][p, 0:N, gg * HO]
        for b in range(B):
            r = ssm_hkv(ss[slots[b]], dims, lay, nprog)  # [HV, k, v]
            exp[lo["sb"] + b] = r[p * hp, 0:N, 0]
            exp[lo["pd"] + b] = pd[slots[b]].view(nprog, D, PW)[p, 0:N, 0]
        cs = torch.stack([cv[int(crd[b]) + t, p * CP] for b in range(B) for t in range(NTAP)])
        exp[lo["cs"]] = cs[0:N]
        exp[lo["sel"]] = idx[3].reshape(-1)[0].expand(N)
        exp[lo["wc"]] = wkh["g1_conv_cm"][0:N, p * NTL, 0]
        exp[lo["ax"]] = wkh["gdn_aux"][0:N, 0]
        exp[lo["x"]] = x[:, 0]
        for j, e in exp.items():
            r = e.numel()
            if not torch.equal(blk[0:r, j], bf(e)):
                bad.append((p, j))
    real = sorted({int(s_) for s_ in slots})
    ssm_same = torch.equal(s2, ss)
    pend_same = torch.equal(p2, pd)
    win_zero = all(bool((c2[s_ * W6:(s_ + 1) * W6] == 0).all()) for s_ in real)
    res = dict(variant=variant, sink_bad=bad[:8], n_bad=len(bad), ssm_unchanged=ssm_same, pend_unchanged=pend_same,
               windows_zeroed=win_zero)
    if bad or not (ssm_same and pend_same and win_zero):
        raise RuntimeError(f"gdn_dma_floor ({variant}) check failed: {res}")
    return res


# ------------------------------------------------------------------------------------------ fused G1 + S1
_KF: dict = {}


def seam_kernel(n: int, world: int, hcq: bool = False):
    """wrap_nki(nki.jit(gdn_seam_tkg)) for groups of n contiguous ranks of a world-rank collective, built once
    outside any traced region (installs lite's collective detection first)."""
    key = (min(n, world), world, bool(hcq))
    if key not in _KF:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import nki_cc
        from .gdn_seam_nki import make_gdn_seam_kernel

        if world > 1:
            nki_cc.install_collective_detection()
        _KF[key] = wrap_nki(nki.jit(make_gdn_seam_kernel(*key)))
    return _KF[key]


def gdn_seam(x, w, conv, ssm, pend, sl, crd, cwr, sel, streams, inj_prev, hw: dict, n: int, world: int,
             hcq: bool = False):
    """gdn_core then hc_seam in ONE kernel (gdn_seam_nki): -> (new streams, mixed, inj). Pools as gdn_core."""
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    return tuple(seam_kernel(n, world, hcq)[2](x2, w["g1_wi"], w["g1_wo"], conv, ssm, pend, w["g1_conv_cm"], w["gdn_aux"],
                                          sl, crd, cwr, sel, streams.contiguous(), inj_prev.contiguous(), hw["nki_wd"],
                                          hw["nki_up"], hw["nki_w1"]))


def fused_self_test(rank: int, world: int, n: int, w_host: dict, dims: G.GDNDims, hw_dev: dict, device, gather_bytes,
                    B: int = 8, L: int = 3, conv_dtype=torch.float32, hcq: bool = False, log=print) -> dict:
    """On every rank of the group (collective): gdn_seam vs gdn_core then hc_seam (each validated on its own) on the
    same inputs and pools: the three outputs and the three pools bitwise equal, every rank's outputs bitwise equal
    (gather_bytes(t) -> every rank's bytes of t), finite. Accepted counts vary per request, the last request is a
    padded row on scratch slot 0. Raises RuntimeError on a mismatch."""
    from ..runtime import compile as rt_compile
    from .hc_seam import hc_seam

    g = torch.Generator().manual_seed(4747 + rank)
    gs = torch.Generator().manual_seed(4748)
    wk = {k: v.to(device) for k, v in prep_core_weights(w_host, dims).items()}
    S = 2 + B
    cv, ss, pd = new_core_pools(S, dims, L, "cpu", conv_dtype)
    cv.copy_(torch.randn(cv.shape, generator=g).bfloat16().to(conv_dtype))
    ss.normal_(generator=g).mul_(0.05)
    PW = pend_width(dims, L)
    pv = pd.view(S, 2, 128, PW)
    pv.normal_(generator=g).mul_(0.1)
    kp, hp = dims.hk // 2, dims.hv // 2
    pv[:, :, :, (kp + hp) * L:] = (pv[:, :, 0:1, (kp + hp) * L:].abs() * 0.3 + 0.6).expand(-1, -1, 128, -1)
    slots = torch.arange(1, B + 1)
    if B > 1:
        slots[B - 1] = 0
    acc = torch.tensor([(1 + b) % (L + 1) for b in range(B)])
    idx = [t.to(device) for t in core_indices(slots, acc, L, S)]
    x = torch.randn(B * L, dims.hidden, generator=g).bfloat16().to(device)
    st = (torch.randn(B * L, 4 * dims.hidden, generator=gs) * 0.5).bfloat16().to(device)
    ij = torch.randn(B * L, 4, generator=gs).bfloat16().to(device)
    pa = [t.to(device) for t in (cv, ss, pd)]
    pb = [t.to(device) for t in (cv, ss, pd)]

    def two(x, c, s, p, sl, crd, cwr, sel, st, ij):
        part = gdn_core(x, wk, c, s, p, sl, crd, cwr, sel)
        return hc_seam(part, st, ij, hw_dev, n, world)

    def one(x, c, s, p, sl, crd, cwr, sel, st, ij):
        return gdn_seam(x, wk, c, s, p, sl, crd, cwr, sel, st, ij, hw_dev, n, world, hcq)

    ref = [t.cpu() for t in rt_compile(two)(x, *pa, *idx, st, ij) if t is not None]
    got = [t.cpu() for t in rt_compile(one)(x, *pb, *idx, st, ij) if t is not None]
    res = dict(outputs_equal=all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(got, ref)),
               pools_equal=all(torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))
                               for a, b in zip(pa, pb)),
               pools_written=not torch.equal(pb[1].cpu(), ss),
               finite=all(bool(torch.isfinite(t.float()).all()) for t in got))
    res["ranks_bitwise_equal"] = all(all(torch.equal(b, t.contiguous().view(torch.uint8)) for b in gather_bytes(t))
                                     for t in got)
    res["rel_mixed"] = float((got[1].float() - ref[1].float()).norm() / ref[1].float().norm().clamp_min(1e-30))
    res["ok"] = all(res[k] for k in ("outputs_equal", "pools_equal", "pools_written", "finite", "ranks_bitwise_equal"))
    log(f"gdn_seam self-test rank {rank} (B={B} L={L} hcq={hcq}) {'ok' if res['ok'] else 'FAILED'}: {res}")
    if not res["ok"]:
        raise RuntimeError(f"gdn_seam self-test failed on rank {rank}: {res}")
    return res
