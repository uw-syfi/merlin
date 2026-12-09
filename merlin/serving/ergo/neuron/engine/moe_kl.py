"""Single-copy kernel-layout MoE layer paths (EP64 whole experts).

Experts live once in NKI kernel layout (`moe_device.ep_layer_weights`):
  - Decode (`R <= DECODE_MAX_ROWS`, `moe_decode=nki`): fused NKI router+tables + `moe_ep_decode`
    (ctile=2, wide epilogue, or one-pass multi-tile epilogue for batched C32 verify).
  - Prefill (`R > 16`, `moe_prefill=nki2`): NKI router + deterministic device work tables +
    `moe_ep_prefill` (bf16 planes + bf16 world reduction).
  - CPU / torch fallback (`ffn_moe_kl_body`): reconstructs canonical views from the same tensors.
"""

from __future__ import annotations

import math
import os

import torch

from merlin.serving.ergo.neuron.ops import moe_e4m1 as _E4

TABLE_NAMES = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
DECODE_CTILE = 2
DECODE_MAX_ROWS = int(os.environ.get("ERGO_MOE_DECODE_MAX_ROWS", "16"))
# Decode MoE [routed | shared] world reduction in bf16 (half the bytes; verified j815 layer rel 1.4-1.9e-3,
# j884 C32 v4 fr A 0 / B 1 / C 13, verify step p50 108 -> 99 ms, mean 117.5 -> 110.6 ms). Enabled in C32 profile.
DECODE_RED_BF16 = os.environ.get("ERGO_MOE_DEC_RED_BF16", "0") == "1"
# Batched verify (with ERGO_MOE_DECODE_1PASS): keep the fused NKI router + work tables for RC = min(E_L, 8) * T in
# (128, 512] (T = 64..128 gathered rows at E_L 4; RC rounded up to a multiple of 128 as the one-pass EP kernel needs)
# instead of torch topk + `decode_tables`. Opt-in until device-verified in a full region.
ROUTER_MT = os.environ.get("ERGO_MOE_ROUTER_MT", "0") == "1"


def _no():
    from . import neuron_ops as NO
    return NO


def kl_experts(Lk, H: int):
    """Kernel-layout layer weights -> canonical (ups, ups_s, downs, downs_s, enorm) views."""
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    if _E4.packed(Lk):
        raise NotImplementedError(
            "ERGO_MOE_E4M1_6BIT: packed E4M1 expert copies are read by NKI kernels only (no torch MoE fallback)"
        )
    ups = ML.up_canonical(Lk["up"], H)
    I = ups.shape[2]
    us = Lk["up_sc"] if "up_sc" in Lk else ML.up_scale_canonical(Lk["up_s2t"], I)
    return (ups, us, ML.down_canonical(Lk["down"], H, bool(Lk.get("lr"))), Lk["ds"], Lk["nw"])


def _combine(routed, x1, h, n, sh_up_T, sh_down, *, red, eps, bf16: bool = False):
    """Reduce [routed partial | shared expert] over world and add shared RMSNorm."""
    NO = _no()
    Hd = routed.shape[1]
    sh = torch.relu((h @ sh_up_T.T).float()).square().to(NO.MM) @ sh_down
    if bf16:
        both = red(torch.cat([routed.to(torch.bfloat16), sh], dim=-1)).float()
    else:
        both = red(torch.cat([routed.float(), sh.float()], dim=-1))
    return both[:, :Hd] + NO._rms(both[:, Hd:], n["shared_norm"], eps)


def gate_full(gate, L):
    """The router [H, E] bf16 for torch-router paths: `gate` itself, or — when ERGO_MOE_ONE_COPY keeps no device copy
    of it (a 1-element placeholder saving 252 MiB/rank) — rebuilt from the kernel's blocked copy `L["gate_b"]` by one
    permute (`moe.router_gate_blocked` inverted), exact."""
    if gate is not None and gate.dim() == 2 and gate.shape[0] > 1:
        return gate
    gb = L["gate_b"]
    En = L["bias_r"].shape[1]
    KB = gb.shape[1] // En
    return gb.view(gb.shape[0], KB, En).permute(1, 0, 2).reshape(KB * gb.shape[0], En)


def ffn_moe_kl_body(x, a, n, gate, Lk, sh_up_T, sh_down, e0, rmask, *, eps, top_k, scaling, gath, red):
    """Torch reference MoE reading experts from kernel layout."""
    NO = _no()
    gate = gate_full(gate, Lk)
    ups, ups_s, downs, downs_s, enorm = kl_experts(Lk, x.shape[1])
    return NO.ffn_moe_body(
        x, a, n, gate, ups, ups_s, downs, downs_s, enorm, sh_up_T, sh_down, e0, rmask,
        eps=eps, top_k=top_k, scaling=scaling, gath=gath, red=red,
    )


def moe_decode_kl_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, *, top_k: int, scaling: float, gath, red,
                       rm_all=None):
    """NKI EP decode MoE layer in one region (per-layer or inside decode blocks)."""
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    NO = _no()
    MM, eps = NO.MM, NO.eps_g()
    x = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
    hl = NO._rms(x, n["ffn_norm"], eps).to(MM)
    if rm_all is not None:
        h, rm = gath(hl), rm_all
    else:
        Hd = hl.shape[1]
        hr = gath(torch.cat([hl, rmask.to(MM).reshape(-1, 1).expand(-1, 32)], dim=1))
        h, rm = hr[:, :Hd].contiguous(), hr[:, Hd : Hd + 1].float()
    T = h.shape[0]
    E_L = L["local"].shape[0]
    RC = min(E_L, 8) * T
    nki_rt = RC <= 128 or (ROUTER_MT and MD.DECODE_1PASS and T <= 128 and RC <= 512)
    if "gate_b" in L and top_k == 8 and abs(scaling - math.sqrt(8.0)) < 1e-6 and nki_rt:
        RC = -(-RC // 128) * 128 if RC > 128 else RC
        lrep = (
            L["local_rep"]
            if "local_rep" in L
            else L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
        )
        lkw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4) if L.get("lr") else {}
        lkw.update(_E4.kw(L))
        if L.get("lr") and T <= 128 // DECODE_CTILE:
            lkw["ctile"] = DECODE_CTILE
        rmf = rm.float().reshape(T, 1).contiguous()
        tb = dict(zip(TABLE_NAMES, MD._kern("router")[2](h, L["gate_b"], L["bias_r"], local_rep=lrep, RC=RC, rmask=rmf)))
        routed = MD.consume_scratch(
            MD._kern("ep_decode")[2](
                h.contiguous(), L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
                tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"],
                allrows=True, scratch_out=False, x_pad=False, **lkw,
            )
        )[:T].float()
    else:
        sc = torch.sigmoid(h.float() @ gate_full(gate, L).float())
        ids = torch.topk(sc + n["router_bias"], top_k, dim=-1).indices.to(torch.int32)
        w8 = sc.gather(1, ids.long())
        w8 = (w8 / (w8.sum(-1, keepdim=True) + 1e-20) * scaling).to(MM).float()
        ids = torch.where(rm.view(-1, 1) > 0, ids, torch.full_like(ids, -1))
        w8 = w8 * rm.view(-1, 1)
        routed = MD.moe_decode_ep(h, w8, ids, L, tables="torch", ctile=DECODE_CTILE if MD.DECODE_1PASS else 1)[:T].float()
    f = _combine(routed, x, h, n, sh_up_T, sh_down, red=red, eps=eps, bf16=DECODE_RED_BF16)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x, n["post_ffn_residual"])


def prefill_capacity_static(T: int, E_L: int, world: int, n_own: int, K: int = 8) -> tuple[int, int]:
    """Static worst-case work-item capacity W for deterministic dense-combine prefill."""
    from merlin.serving.ergo.neuron.ops import moe
    kl = min(K, E_L)
    U = moe.PREFILL_ITEM_ROWS
    W = E_L + -(-T * kl // U) + 1
    W_det = E_L + -(-2 * min(T * (E_L - E_L // 2), T * kl) // U) + 1
    return max(W, W_det), -(-n_own * kl // 8) * 8


def moe_prefill_dense_body(x, a, n, gate, rmask, L, sh_up_T, sh_down, *, top_k: int, scaling: float, W: int, gath,
                           red, rm_all=None):
    """One-region NKI prefill MoE with deterministic device tables, bf16 planes, and bf16 world reduction."""
    from merlin.serving.ergo.neuron.ops import moe
    from merlin.serving.ergo.neuron.ops import moe_device as MD
    NO = _no()
    MM, eps = NO.MM, NO.eps_g()
    if "gate_b" in L and top_k == 8 and abs(scaling - math.sqrt(8.0)) < 1e-6:
        x1 = NO._gate(NO._rms(a, n["post_attention_norm"], eps), x, n["post_attention_residual"])
        h = gath(NO._rms(x1, n["ffn_norm"], eps).to(MM))
        rm = gath(rmask) if rm_all is None else rm_all
        w8, ids = MD._kern("router_rows")[2](h, L["gate_b"], L["bias_r"])
        w8 = w8 * rm.view(-1, 1)
        ids = torch.where(rm.view(-1, 1) > 0, ids, torch.full_like(ids, -1))
    else:
        x1, h, w8, ids = NO.moe_pre_body(
            x, a, n, None, None, gate_full(gate, L), rmask, kernel_router=False, top_k=top_k, scaling=scaling, gath=gath
        )
    T, Hd = h.shape
    E_L = L["local"].shape[0]
    if E_L <= 16:
        lrep = (
            L["local_rep"]
            if "local_rep" in L
            else L["local"].to(torch.float32).view(1, -1).expand(128, -1).contiguous()
        )
        # In-kernel LNC2 BALANCE (q(t), swap decision, paired scatter; j968 -45 ms/SP step, bitwise 0.0 vs torch).
        ie, isrc, ni, sw = MD._kern("prefill_tables")[2](
            ids.to(torch.int32), w8.float(), lrep, W=W, balance=True,
        )
    else:
        t = moe.prefill_tables_det_balanced(ids, w8, L["local"], W)
        ie, isrc, ni, sw = t["item_e"], t["item_src"], t["n_items"], t["slot_w"]
    planes = MD._kern("ep_prefill")[2](
        h, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], ie, isrc, ni,
        dn_qb=bool(L.get("lr")), slot_w=sw, planes_bf16=True, x_exact=True, fepi=True, **_E4.kw(L),
    )
    pv = planes.view(-1, T + 1, Hd)
    # Sum the two bf16 planes directly in bf16 (avoiding a [T, H] fp32 routed tensor before bf16 world reduction;
    # device-verified bitwise at R=64/256/1024/2048, j665 SP layer 11.10 -> 10.84 ms).
    routed = pv[0, :T] + pv[1, :T]
    f = _combine(routed, x1, h, n, sh_up_T, sh_down, red=red, eps=eps, bf16=True)
    return NO._gate(NO._rms(f, n["post_ffn_norm"], eps), x1, n["post_ffn_residual"])


def block_moe_kl(x, a, Ld, rmask, e0, *, eps, top_k, scaling, ar, gath, red, pre2=None, dec=False, rm_all=None):
    """block_body MoE dispatch when experts are stored in kernel layout."""
    if dec and x.shape[0] <= DECODE_MAX_ROWS:
        return moe_decode_kl_body(
            x, a, Ld["n"], Ld["gate"], rmask, Ld["kl"], Ld["sh_up_T"], Ld["sh_down"],
            top_k=top_k, scaling=scaling, gath=gath, red=red, rm_all=rm_all,
        )
    if pre2 is not None and x.shape[0] > 16:
        return moe_prefill_dense_body(
            x, a, Ld["n"], Ld["gate"], rmask, Ld["kl"], Ld["sh_up_T"], Ld["sh_down"],
            top_k=top_k, scaling=scaling, W=pre2, gath=gath, red=red, rm_all=rm_all,
        )
    return ffn_moe_kl_body(
        x, a, Ld["n"], Ld["gate"], Ld["kl"], Ld["sh_up_T"], Ld["sh_down"], e0, rmask,
        eps=eps, top_k=top_k, scaling=scaling, gath=gath, red=red,
    )


def kl_active(ops) -> bool:
    """True once canonical torch expert copies were dropped (kernel layout only)."""
    return getattr(ops, "_nki_L", None) is not None and any("ups" not in ops.L[i] for i in ops._nki_L)


def kl_layer(ops, i: int, x, a):
    """Per-layer NeuronOps MoE dispatch on kernel-layout weights."""
    c, Ld = ops.cfg, ops.L[i]
    R = x.shape[0]
    if R <= DECODE_MAX_ROWS and ops.options.get("moe_decode") == "nki":
        return ops._timed(
            "moe_dec_kl", ops.r_moe_dec_kl, x, a, Ld["n"], Ld["gate"], ops.rmask, ops._nki_L[i],
            Ld["sh_up_T"], Ld["sh_down"], top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
            gath=ops.coll.gath, red=ops.coll.red, rm_all=ops.rmask_all,
        )
    if R > 16 and ops.options.get("moe_prefill") == "nki2":
        return kl_prefill_dense(ops, i, x, a)
    return ops._timed(
        "ffn_moe_kl", ops.r_moe_kl, x, a, Ld["n"], Ld["gate"], ops._nki_L[i], Ld["sh_up_T"], Ld["sh_down"],
        ops.e0_t, ops.rmask, eps=c.rms_norm_eps, top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor,
        gath=ops.coll.gath, red=ops.coll.red,
    )


def kl_block_args(ops, layers, ws) -> dict:
    """NeuronOps.block kwargs when experts are kernel-layout only."""
    prefill = any(ln["Tq"] > 1 for ln in getattr(ops, "launches", ()))
    kw = ()
    R = ops.a_out.shape[0] - 1
    if ops.options.get("moe_decode") == "nki" and not prefill and R <= DECODE_MAX_ROWS:
        kw = (("dec", True),)
    elif ops.options.get("moe_prefill") == "nki2" and prefill and R > 16:
        W, _ = prefill_capacity_static(ops.dp * R, ops.e_per, ops.layout.moe_ep, 1)
        kw = (("pre2", W),)
    for i, w in zip(layers, ws):
        if i in ops._nki_L:
            w["kl"] = ops._nki_L[i]
    return dict(moe_fn=block_moe_kl, moe_kw=kw)


def kl_prefill_dense(ops, i: int, x, a):
    c, Ld, Lk = ops.cfg, ops.L[i], ops._nki_L[i]
    T = ops.dp * x.shape[0]
    W, _ = prefill_capacity_static(T, ops.e_per, ops.layout.moe_ep, 1)
    return ops._timed(
        "moe_nki_pre2", ops.r_moe_pre2, x, a, Ld["n"], Ld["gate"], ops.rmask, Lk, Ld["sh_up_T"], Ld["sh_down"],
        top_k=c.num_experts_per_tok, scaling=c.moe_routed_scaling_factor, W=W, gath=ops.coll.gath, red=ops.coll.red,
        rm_all=ops.rmask_all,
    )
