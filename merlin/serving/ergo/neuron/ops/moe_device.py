"""Device composition of the EP MoE kernels (`neuron.ops.moe`).

Weights per MoE layer and rank (`ep_layer_weights`): the rank's E_L local experts in NKI
kernel layout + replicated router weights (blocked gate, replicated bias) + canonical up_sc
for the CPU/torch fallback.
"""

from __future__ import annotations

import os

import torch

from . import moe, moe_e4m1, moe_layout

_K: dict = {}

# Batched C32 verify (16-32 rows/group): process up to 128 gathered rows in one weight pass.
DECODE_1PASS = os.environ.get("ERGO_MOE_DECODE_1PASS", "0") == "1"


def _kern(name: str):
    """wrap_nki(nki.jit(kernel)) built once outside any traced region."""
    if name not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        if name == "ep_decode":
            from .moe_ep_nki import moe_ep_decode as f
        elif name == "route_finish":
            from .moe_ep_nki import route_finish as f
        elif name == "ep_prefill":
            from .moe_prefill_nki import moe_ep_prefill as f
        elif name == "router":
            from .moe_router_nki import ergo_router as f
        elif name == "router_rows":
            from .moe_router_nki import ergo_router_rows as f
        elif name == "ep_tables":
            from .moe_tables_nki import ep_tables_kernel as f
        elif name == "prefill_tables":
            from .moe_prefill_tables_nki import prefill_tables_kernel as f
        else:
            raise KeyError(name)
        _K[name] = wrap_nki(nki.jit(f))
    return _K[name]


def build_kernels() -> None:
    """Call once at start-up / warm-up outside any traced region."""
    for n in ("ep_decode", "route_finish", "ep_prefill", "router", "ep_tables", "prefill_tables", "router_rows"):
        _kern(n)


def ep_layer_weights(
    up, up_scale, down, down_scale, expert_norm, gate, bias, local_experts, e4m1_packed=None,
) -> dict:
    """Canonical per-layer arrays -> this rank's kernel-layout tensors (CPU; move with .to(device)).

    When `e4m1_packed=(up_p, down_p, n_rounded, h_scale)` is provided (pre-packed E4M1 int32 copies from
    `tools/pack_e4m1.py`), `up` and `down` may be None and shapes are taken from the scales. `h_scale` [E_L, I] (or
    None): power-of-two factors of the intermediate channels (`tools/exact_experts.py`), applied with up_scale ** 2.
    Rounded copies are refused: the served weights are the checkpoint's.
    """
    if e4m1_packed is not None:
        idx = torch.as_tensor(local_experts, dtype=torch.long)
        us, dsc = up_scale[idx], down_scale[idx]
        (E_L, I), H = us.shape, dsc.shape[1]
        up_p, dn_p, n_rounded, h_scale = e4m1_packed
        if n_rounded:
            raise ValueError(f"E4M1 shards hold {n_rounded} rounded weights: build exact ones (tools/exact_experts.py)")
        n = I * H // moe_e4m1.ROW * moe_e4m1.PWPR
        assert up_p.dtype == dn_p.dtype == torch.int32 and tuple(up_p.shape) == tuple(dn_p.shape) == (E_L, n), (
            up_p.dtype, tuple(up_p.shape), tuple(dn_p.shape), (E_L, n),
        )
        assert I // 2 == moe_e4m1.ROW and H % moe_e4m1.ROW == 0, ("E4M1 requires long-run Ih == 2048", I, H)
        lr = True
        ka = dict(up=up_p.contiguous(), up_s2t=moe_layout.up_s2t(us, 2, h_scale), down=dn_p.contiguous())
    else:
        u, us, d, dsc = moe_layout.ep_shard(up, up_scale, down, down_scale, local_experts)
        lr = u.shape[2] // 2 >= 1024  # whole experts: long-run DMA layouts
        ka = moe_layout.kernel_args(u, us, d, dsc, nprog=2, qblocked=lr)
    out = dict(
        up=ka["up"],
        up_s2t=ka["up_s2t"],
        down=ka["down"],
        ds=dsc.float().contiguous(),
        up_sc=us.float().contiguous(),
        nw=expert_norm[torch.as_tensor(local_experts)].float().contiguous(),
        gate_b=moe.router_gate_blocked(gate),
        bias_r=moe.router_bias_rep(bias),
        local=torch.as_tensor(local_experts, dtype=torch.int64),
        lr=lr,
    )
    if e4m1_packed is not None:
        out["e4m1"], out["e4m1_rounded"] = True, int(e4m1_packed[2])
    elif moe_e4m1.ENABLED and lr and us.shape[1] // 2 == moe_e4m1.ROW:
        out["up"], out["down"] = moe_e4m1.e4m1_weight(out["up"]), moe_e4m1.e4m1_weight(out["down"])
        out["e4m1"], out["e4m1_rounded"] = True, 0
    return out


def route(x, L: dict):
    return _kern("router")[2](x, L["gate_b"], L["bias_r"])


def consume_scratch(res):
    """Keep kernel scratch outputs live using a non-foldable runtime zero."""
    if not isinstance(res, (tuple, list)):
        return res
    out = res[0]
    z = None
    zr = out.reshape(-1)[0:1].float() * 0.0
    for s in res[1:]:
        e = torch.nan_to_num(s.reshape(-1)[0:1].float(), nan=0.0, posinf=0.0, neginf=0.0) * zr
        z = e if z is None else z + e
    return out + z if z is not None else out


def decode_tables(ids, w, local, RC: int, local_rep=None, tables: str = "torch") -> dict:
    """Build ep_tables_dev outputs for the allrows decode kernel."""
    if tables == "nki":
        if local_rep is None:
            local_rep = local.to(torch.float32).view(1, -1).expand(128, -1).contiguous()
        names = ("item_e", "item_src", "item_dst_tok", "n_iter", "row_tok", "row_w", "row_slot")
        out = _kern("ep_tables")[2](ids.to(torch.int32), w.float(), local_rep, RC=RC)
        return dict(zip(names, out))
    return moe.ep_tables_dev(ids.to(torch.int32), w, local.to(torch.int32), RC=RC)


def moe_decode_ep(x_all, w, ids, L: dict, tables: str = "torch", one_pass: bool | None = None, ctile: int = 1):
    """x_all [T, H] bf16 (all-gathered), w / ids [T, 8] -> this rank's routed partial [T, H] fp32."""
    T, H = x_all.shape
    E_L = L["local"].shape[0]
    one_pass = DECODE_1PASS if one_pass is None else one_pass
    step = 128 if one_pass else max(1, 128 // min(E_L, 8))
    if T > step:
        return torch.cat(
            [moe_decode_ep(x_all[i : i + step], w[i : i + step], ids[i : i + step], L, tables, one_pass, ctile)
             for i in range(0, T, step)]
        )
    RC = min(E_L, 8) * T
    if RC > 128:
        RC = -(-RC // 128) * 128
        tables = "torch"
    tb = decode_tables(ids, w, L["local"].to(ids.device), RC, L.get("local_rep"), tables)
    kw = dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4) if L.get("lr") else {}
    kw.update(moe_e4m1.kw(L))
    if ctile > 1 and L.get("lr") and T <= 128 // ctile:
        kw["ctile"] = ctile
    if one_pass:
        xa, kw["x_pad"] = x_all.contiguous(), False
    else:
        xa = torch.cat([x_all, x_all.new_zeros(1, H)])
    out = _kern("ep_decode")[2](
        xa, L["up"], L["up_s2t"], L["down"], L["ds"], L["nw"], tb["item_e"], tb["item_src"],
        tb["item_dst_tok"], tb["n_iter"], tb["row_tok"], tb["row_w"], tb["row_slot"],
        allrows=True, scratch_out=False, **kw,
    )
    return consume_scratch(out)
