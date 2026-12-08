"""Unified 1-core NKI kernel parity & microbenchmark CLI for Ergo (`merlin/serving/ergo/sim`).

Enables both CPU-only and single-chip (`trn2.3xlarge`) contributors to verify and benchmark
Ergo's core single-LNC2-core kernels at exact production per-rank shapes (`H=8192, I=4096,
E_L=4, head_dim=128`) and export `ServingStudioSim`-compatible L1 JSONL rows (`KernelRow`).

Backends:
  - `ref`:    Pure PyTorch CPU reference (runs anywhere without the Neuron SDK).
  - `sim`:    CPU NKI functional simulator (`nki.simulate`, inside `ergo-dev:local`).
  - `birsim`: CPU `neuronx-cc` NEFF compilation + BIRSim (`StandaloneKernel`, no chip needed).
  - `device`: Single Trainium2 LNC2 core (`trn2.3xlarge` or 1 core of `trn2.48xlarge`).

Examples:
    # Pure CPU parity & schema check (laptop / CI):
    python -m merlin.serving.ergo.sim.kernel_bench --op moe_prefill --backend ref --skew real --tiny --export /tmp/rows.jsonl

    # CPU BIRSim compile + execute inside ergo-dev:local:
    python -m merlin.serving.ergo.sim.kernel_bench --op moe_router --backend birsim --tiny

    # Single Trainium2 chip (1 core) real-skew prefill MoE measurement -> project to 16 chips:
    python -m merlin.serving.ergo.sim.kernel_bench --op moe_prefill --backend device --skew real --export /tmp/moe_pre.jsonl
    python -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini --compare-bench /tmp/moe_pre.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, write_jsonl


def generate_routing(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    skew: str = "real",
    seed: int = 0,
):
    """Build deterministic uniform or Ergo-realistic skewed routing `(ids, weights)`.

    Under `skew="real"`, per-expert router bias `~ 0.1 * N(0, 1)` plus sigmoid affinities
    reproduces Ergo's real prefill routing imbalance (~13-14 items on the busiest LNC program
    at T=4096, vs ~4 items under uniform routing).
    """
    import torch

    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, generator=g)
    scores = torch.sigmoid(logits)
    if skew == "real":
        bias = 0.1 * torch.randn(num_experts, generator=g)
        sel = scores + bias.view(1, -1)
    elif skew == "uniform":
        sel = scores
    else:
        raise ValueError(f"Unknown skew preset {skew!r}; choices: 'uniform', 'real'")
    ids = torch.topk(sel, k=top_k, dim=-1).indices
    w = scores.gather(1, ids)
    w = (w / (w.sum(-1, keepdim=True) + 1e-20) * math.sqrt(float(top_k))).to(torch.bfloat16).float()
    return ids, w


def routing_skew_stats(ids, num_experts: int, local_experts: int = 4, item_rows: int = 128) -> dict[str, Any]:
    """Compute max expert tokens and busiest LNC-program item count for a routing draw."""
    import torch

    counts = torch.bincount(ids.reshape(-1), minlength=num_experts)
    items = torch.div(counts + item_rows - 1, item_rows, rounding_mode="floor")
    world = max(1, num_experts // local_experts)
    per = items[: world * local_experts].view(world, local_experts)
    p0 = per[:, 0::2].sum(1)
    p1 = per[:, 1::2].sum(1)
    busiest_prog = int(max(int(p0.max()), int(p1.max())))
    busiest_rank = int(per.sum(1).max())
    return {
        "max_expert_tokens": int(counts.max()),
        "mean_expert_tokens": round(float(counts.float().mean()), 1),
        "busiest_prog_items": busiest_prog,
        "busiest_rank_items": busiest_rank,
    }


def _rand_fp8(g, *shape):
    import torch

    return (torch.randn(*shape, generator=g) * 40.0).clamp(-224, 224).to(torch.float8_e4m3fn)


def _rand_pow2(g, *shape, lo: int = -10, hi: int = -6):
    import torch

    return torch.exp2(torch.randint(lo, hi + 1, shape, generator=g).float())


def _routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw, eps: float = 1e-12):
    import torch

    T, H = x.shape
    out = torch.zeros(T, H, dtype=torch.float32)
    xf = x.float()
    for j, eid in enumerate(local.tolist()):
        wj = (w * (ids == eid).float()).sum(-1, keepdim=True)
        if float(wj.abs().max()) == 0.0:
            continue
        u = up[j].float() * up_s[j].float()
        d = down[j].float() * dn_s[j].float()
        h = torch.relu(xf @ u).square().to(torch.bfloat16).float()
        y = h @ d
        rstd = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        out = out + (y * rstd * nw[j].float()) * wj
    return out


def _np_helpers():
    import ml_dtypes
    import numpy as np
    import torch

    def bf(t):
        return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)

    def f8(t):
        return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)

    def from_bf(arr):
        return torch.from_numpy(np.asarray(arr).view(np.uint16).astype(np.int32)).to(torch.int16).view(torch.bfloat16)

    return bf, f8, from_bf


def _bench_moe_prefill(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import torch

    from merlin.serving.ergo.neuron.ops import moe, moe_layout

    T, H, I, E, E_L, K = (128, 2048, 256, 16, 4, 4) if tiny else (4096, 8192, 4096, 256, 4, 8)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    ids, w = generate_routing(T, E, K, skew=skew, seed=seed)
    skew_info = routing_skew_stats(ids, E, local_experts=E_L)

    # Pick the rank holding the hottest expert so single-core runs reflect the critical-path rank.
    counts = torch.bincount(ids.reshape(-1), minlength=E)
    hot_rank = int(counts.argmax()) // E_L
    local = torch.arange(hot_rank * E_L, (hot_rank + 1) * E_L, dtype=torch.int64)

    up, down = _rand_fp8(g, E_L, H, I), _rand_fp8(g, E_L, I, H)
    up_s, dn_s = _rand_pow2(g, E_L, I, lo=-12, hi=-8), _rand_pow2(g, E_L, H, lo=-10, hi=-6)
    nw = 1.0 + 0.1 * torch.randn(E_L, H, generator=g)
    W = E_L + -(-2 * min(T * (E_L - E_L // 2), T * K) // 128) + 1
    tb = moe.prefill_tables_dev(ids, w, None, None, None, local, 0, 1, W, 0, det=True)
    ka = moe_layout.kernel_args(up, up_s, down, dn_s, nprog=2)

    ref = _routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
    device_ms = 0.0
    rel_l2 = 0.0
    max_abs = 0.0

    if backend == "ref":
        t0 = time.perf_counter()
        _ = _routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)
        device_ms = 0.0  # CPU reference timing is not Trainium device_ms.
        _ = time.perf_counter() - t0
    elif backend in ("sim", "birsim"):
        import nki
        from merlin.serving.ergo.neuron.ops.moe_prefill_nki import moe_ep_prefill

        bf, f8, from_bf = _np_helpers()
        kw = dict(
            x_all=bf(x),
            up=f8(ka["up"]),
            up_s2t=ka["up_s2t"].numpy(),
            down=f8(ka["down"]),
            ds=dn_s.numpy(),
            nw=nw.numpy(),
            item_e=tb["item_e"].numpy(),
            item_src=tb["item_src"].numpy(),
            n_items=tb["n_items"].numpy(),
            slot_w=tb["slot_w"].numpy(),
            planes_bf16=True,
            x_exact=True,
        )
        if backend == "sim":
            out = nki.simulate(nki.jit(moe_ep_prefill))[2](**kw)
        else:
            from .birsim import birsim_run

            out = birsim_run(moe_ep_prefill, 2, kw)
        got = from_bf(out).float().view(2, T + 1, H)[:, :T].sum(0)
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401
        from merlin.serving.ergo.neuron.ops import moe_device as MD

        dev = torch.device("neuron:0")
        fn = MD._kern("ep_prefill")[2]
        args_d = (
            x.to(dev),
            ka["up"].to(dev),
            ka["up_s2t"].to(dev),
            ka["down"].to(dev),
            dn_s.to(dev),
            nw.to(dev),
            tb["item_e"].to(dev),
            tb["item_src"].to(dev),
            tb["n_items"].to(dev),
        )
        kw_d = dict(slot_w=tb["slot_w"].to(dev), planes_bf16=True, x_exact=True)
        out_d = fn(*args_d, **kw_d)
        got = out_d.cpu().float().view(2, T + 1, H)[:, :T].sum(0)
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o = fn(*args_d, **kw_d)
            o.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="moe_partial",
        args={
            "num_tokens": T,
            "hidden_size": H,
            "num_experts": E,
            "top_k": K,
            "local_experts": E_L,
            "intermediate_size": I,
            "shared_intermediate_size": 128,
            "dtype": "bf16",
            "weight_dtype": "fp8_e4m3",
        },
        device_ms=device_ms,
        backend=backend,
        provenance=f"kernel_bench:moe_prefill:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
        meta=skew_info,
    )


def _bench_moe_router(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import numpy as np
    import torch

    from merlin.serving.ergo.neuron.ops import moe

    T = 256 if tiny else 4096
    H, E, K = moe.H, moe.E, 8
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    gate = (torch.randn(H, E, generator=g) * 0.02).to(torch.bfloat16)
    bias = (0.1 * torch.randn(E, generator=g)) if skew == "real" else torch.zeros(E)
    w_ref, ids_ref = moe.router(x, gate, bias)

    device_ms = 0.0
    rel_l2 = 0.0
    max_abs = 0.0
    if backend in ("sim", "birsim"):
        import nki
        from merlin.serving.ergo.neuron.ops.moe_router_nki import ergo_router_rows

        bf, _, _ = _np_helpers()
        kw = dict(x=bf(x), gate=bf(moe.router_gate_blocked(gate)), bias_r=moe.router_bias_rep(bias).numpy())
        if backend == "sim":
            w8, _ids = nki.simulate(nki.jit(ergo_router_rows))[2](**kw)
        else:
            from .birsim import birsim_run

            w8, _ids = birsim_run(ergo_router_rows, 2, kw)
        got = torch.from_numpy(np.asarray(w8, dtype=np.float32))
        diff = (got.sort(dim=-1).values - w_ref.sort(dim=-1).values).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (w_ref.norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401
        from merlin.serving.ergo.neuron.ops import moe_device as MD

        dev = torch.device("neuron:0")
        fn = MD._kern("router_rows")[2]
        args_d = (x.to(dev), moe.router_gate_blocked(gate).to(dev), moe.router_bias_rep(bias).to(dev))
        w8_d, _ = fn(*args_d)
        got = w8_d.cpu().float()
        diff = (got.sort(dim=-1).values - w_ref.sort(dim=-1).values).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (w_ref.norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o, _ = fn(*args_d)
            o.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    elif backend != "ref":
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="moe_router",
        args={"num_tokens": T, "hidden_size": H, "num_experts": E, "top_k": K, "dtype": "bf16"},
        device_ms=device_ms,
        backend=backend,
        provenance=f"kernel_bench:moe_router:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
        meta=routing_skew_stats(ids_ref, E),
    )


def _bench_moe_decode(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import torch

    from merlin.serving.ergo.neuron.ops import moe, moe_device as MD

    T, H, I, E, E_L, K = (8, 2048, 256, 16, 4, 4) if tiny else (32, 8192, 4096, 256, 4, 8)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    ids, w = generate_routing(T, E, K, skew=skew, seed=seed)
    local = torch.arange(E_L, dtype=torch.int64)
    up, down = _rand_fp8(g, E_L, H, I), _rand_fp8(g, E_L, I, H)
    up_s, dn_s = _rand_pow2(g, E_L, I, lo=-12, hi=-8), _rand_pow2(g, E_L, H, lo=-10, hi=-6)
    nw = 1.0 + 0.1 * torch.randn(E_L, H, generator=g)
    L = MD.ep_layer_weights(up, up_s, down, dn_s, nw, torch.zeros(H, E, dtype=torch.bfloat16), torch.zeros(E),
                            local.tolist())
    tb = moe.ep_tables(ids, w, L["local"], RC=E_L * T)
    ref = _routed_ref(x, ids, w, local, up, up_s, down, dn_s, nw)

    device_ms = 0.0
    rel_l2 = 0.0
    max_abs = 0.0
    if backend in ("sim", "birsim"):
        import nki
        import numpy as np
        from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode

        bf, f8, _ = _np_helpers()
        lr_kw: dict[str, Any] = (
            dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=2 if T <= 64 else 1)
            if L.get("lr")
            else {}
        )
        kw = dict(
            x_all=bf(x),
            up=f8(L["up"]),
            up_s2t=L["up_s2t"].numpy(),
            down=f8(L["down"]),
            ds=L["ds"].numpy(),
            nw=L["nw"].numpy(),
            item_e=tb["item_e"].numpy(),
            item_src=tb["item_src"].numpy(),
            item_dst=tb["item_dst_tok"].numpy(),
            n_iter=tb["n_iter"].numpy(),
            row_tok=tb["row_tok"].numpy(),
            row_w=tb["row_w"].numpy(),
            row_slot=tb["row_slot"].numpy(),
            allrows=True,
            x_pad=False,
            **lr_kw,
        )
        if backend == "sim":
            out = nki.simulate(nki.jit(moe_ep_decode))[2](**kw)
        else:
            from .birsim import birsim_run

            out = birsim_run(moe_ep_decode, 2, kw)
        out0 = out[0] if isinstance(out, (tuple, list)) else out
        got = torch.from_numpy(np.asarray(out0, dtype=np.float32))[:T]
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401

        dev = torch.device("neuron:0")
        fn = MD._kern("ep_decode")[2]
        args_d = (
            x.to(dev),
            L["up"].to(dev),
            L["up_s2t"].to(dev),
            L["down"].to(dev),
            L["ds"].to(dev),
            L["nw"].to(dev),
            tb["item_e"].to(dev),
            tb["item_src"].to(dev),
            tb["item_dst_tok"].to(dev),
            tb["n_iter"].to(dev),
            tb["row_tok"].to(dev),
            tb["row_w"].to(dev),
            tb["row_slot"].to(dev),
        )
        lr_kw_d: dict[str, Any] = (
            dict(up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, ctile=2 if T <= 64 else 1)
            if L.get("lr")
            else {}
        )
        kw_d = dict(allrows=True, x_pad=False, scratch_out=False, **lr_kw_d)
        out_d = fn(*args_d, **kw_d)
        out_d0 = out_d[0] if isinstance(out_d, (tuple, list)) else out_d
        got = out_d0.cpu().float()[:T]
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o = fn(*args_d, **kw_d)
            o0 = o[0] if isinstance(o, (tuple, list)) else o
            o0.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    elif backend != "ref":
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="moe_partial",
        args={
            "num_tokens": T,
            "hidden_size": H,
            "num_experts": E,
            "top_k": K,
            "local_experts": E_L,
            "intermediate_size": I,
            "shared_intermediate_size": 128,
            "dtype": "bf16",
            "weight_dtype": "fp8_e4m3",
        },
        device_ms=device_ms,
        backend=backend,
        provenance=f"kernel_bench:moe_decode:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
    )


def _bench_cp_decode(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import torch

    from merlin.serving.ergo.neuron.ops import attn_cp as CP, attn_decode as AD, attn_decode_long as DL

    B, Hq, D = (4, 4, 128) if tiny else (32, 4, 128)
    n_pages = 256 if tiny else 2048  # decode_gather_dyn requires n_pages % 128 == 0
    ctx_pages = 4 if tiny else 256  # per-rank CP4 stripe (256 pages = 32k/rank = 128k global)
    pool_pages = max(ctx_pages, 16) if tiny else n_pages
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, Hq, D, generator=g).to(torch.bfloat16)
    K_pool = torch.randn(pool_pages, 128, D, generator=g).to(torch.bfloat16)
    V_pool = torch.randn(pool_pages, 128, D, generator=g).to(torch.bfloat16)
    table = torch.arange(ctx_pages, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()
    lens = torch.full((B,), ctx_pages * 128, dtype=torch.int32)
    scale = D ** -0.5

    # Exact fp32 reference over the rank's CP stripe.
    K_ctx = K_pool[:ctx_pages].reshape(-1, D).float()
    V_ctx = V_pool[:ctx_pages].reshape(-1, D).float()
    scores = torch.einsum("bhd,sd->bhs", q.float(), K_ctx) * scale
    ref = torch.einsum("bhs,sd->bhd", torch.softmax(scores, dim=-1), V_ctx)

    device_ms = 0.0
    rel_l2 = 0.0
    max_abs = 0.0
    if backend in ("sim", "birsim"):
        import nki

        args = DL.gather_args_dyn(q, K_pool, V_pool, table, lens, n_pages)
        np_args = AD.to_numpy(args)
        if backend == "sim":
            o, m, l_ = nki.simulate(nki.jit(DL.decode_gather_dyn_kernel))[2](**np_args)
        else:
            from .birsim import birsim_run

            o, m, l_ = birsim_run(DL.decode_gather_dyn_kernel, 2, np_args)
        got = CP.merge(DL.unpack(torch.from_numpy(o), torch.from_numpy(m), torch.from_numpy(l_), B, Hq))
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401
        import nki

        dev = torch.device("neuron:0")
        args = DL.gather_args_dyn(q, K_pool, V_pool, table, lens, n_pages)
        args_d = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in args.items()}
        fn = nki.jit(DL.decode_gather_dyn_kernel)[2]
        o_d, m_d, l_d = fn(**args_d)
        got = CP.merge(DL.unpack(o_d.cpu().float(), m_d.cpu().float(), l_d.cpu().float(), B, Hq))
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o_d, _, _ = fn(**args_d)
            o_d.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    elif backend != "ref":
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="gqa_decode",
        args={
            "batch_size": B,
            "context_len": ctx_pages * 128 * 4,
            "num_q_heads": Hq,
            "num_kv_heads": 1,
            "head_dim": D,
            "window": 0,
            "dtype": "bf16",
        },
        device_ms=device_ms,
        backend=backend,
        provenance=f"kernel_bench:cp_decode:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
    )


def _bench_moe_e4m1_probe(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    """6-bit per-channel E4M1 expert probe (issue #46, `docs/E4M1_6BIT_EXPERTS_TRN2.md`): W items of Tb rows through
    one expert each, verified against the exact MXFP4 fp32 oracle."""
    import numpy as np
    import torch

    from merlin.serving.ergo.neuron.ops import moe_e4m1_layout as L

    H, I, Tb, W, E_L = (4096, 4096, 4, 2, 2) if tiny else (8192, 4096, 32, 4, 2)
    rng = np.random.default_rng(seed)
    up_q4 = torch.from_numpy(rng.integers(0, 256, (E_L, I, H // 2), dtype=np.uint8))
    up_s = torch.from_numpy(rng.integers(112, 124, (E_L, I, H // 32), dtype=np.uint8))
    dn_q4 = torch.from_numpy(rng.integers(0, 256, (E_L, H, I // 2), dtype=np.uint8))
    dn_s = torch.from_numpy(rng.integers(112, 124, (E_L, H, I // 32), dtype=np.uint8))

    x_t = torch.from_numpy((rng.standard_normal((W, Tb, H)) * 0.3).astype(np.float32)).to(torch.bfloat16)
    item_e = np.array([[w % E_L] for w in range(W)] + [[0]], dtype=np.int32)
    n_items = np.array([[W]], dtype=np.int32)
    ref = np.stack(
        [
            L.reference_ffn(x_t[w], up_q4[int(item_e[w, 0])], up_s[int(item_e[w, 0])],
                            dn_q4[int(item_e[w, 0])], dn_s[int(item_e[w, 0])]).numpy()
            for w in range(W)
        ]
    )
    args = L.pack_mxfp4_expert_e4m1(up_q4, up_s, dn_q4, dn_s, nprog=2, nk=8, rne=True)
    dns = args["dns"].numpy()

    device_ms = 0.0
    got = None
    if backend == "sim":
        import ml_dtypes
        import nki

        from merlin.serving.ergo.neuron.ops.moe_e4m1_probe_nki import expert_ffn_e4m1_6bit

        xk = x_t.float().numpy().astype(ml_dtypes.bfloat16).reshape(W, Tb * H)
        raw = np.asarray(
            nki.simulate(nki.jit(expert_ffn_e4m1_6bit))[2](
                xk, args["upw"].numpy(), args["dnw"].numpy(), args["ups2"].numpy(), item_e, n_items
            )
        )
        got = raw.reshape(2, W, Tb, H).sum(0)
        for w in range(W):
            got[w] *= dns[int(item_e[w, 0])][None, :]
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401

        from merlin.serving.ergo.neuron.ops import moe_device as MD

        dev = torch.device("neuron:0")
        fn = MD._kern("e4m1_probe")[2]
        args_d = (
            x_t.reshape(W, Tb * H).contiguous().to(dev),
            args["upw"].to(dev),
            args["dnw"].to(dev),
            args["ups2"].to(dev),
            torch.from_numpy(item_e).to(dev),
            torch.from_numpy(n_items).to(dev),
        )
        raw = fn(*args_d).cpu().float().numpy()
        got = raw.reshape(2, W, Tb, H).sum(0)
        for w in range(W):
            got[w] *= dns[int(item_e[w, 0])][None, :]
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            fn(*args_d).reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times) / W, 4)
    elif backend == "birsim":
        raise ValueError("moe_e4m1_probe supports ref, sim and device backends")
    elif backend != "ref":
        raise ValueError(f"Unknown backend {backend!r}")

    max_abs = rel_l2 = 0.0
    if got is not None:
        max_abs = float(np.abs(got - ref).max())
        rel_l2 = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    return KernelRow(
        kind="moe_partial",
        args={
            "num_tokens": Tb,
            "hidden_size": H,
            "intermediate_size": I,
            "local_experts": E_L,
            "items": W,
            "dtype": "bf16",
            "weight_dtype": "e4m1_6bit",
        },
        device_ms=device_ms,
        backend=backend,
        provenance=f"kernel_bench:moe_e4m1_probe:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
    )


OPS = {
    "moe_prefill": _bench_moe_prefill,
    "moe_decode": _bench_moe_decode,
    "moe_router": _bench_moe_router,
    "cp_decode": _bench_cp_decode,
    "moe_e4m1_probe": _bench_moe_e4m1_probe,
}


def run_kernel_bench(
    op: str,
    *,
    backend: str = "ref",
    skew: str = "real",
    tiny: bool = False,
    iters: int = 10,
    seed: int = 0,
) -> KernelRow:
    if op not in OPS:
        raise KeyError(f"Unknown op {op!r}; choices: {sorted(OPS)}")
    row = OPS[op](backend, skew, tiny, iters, seed)
    row.validate()
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ergo 1-core kernel parity & L1 JSONL bench exporter")
    ap.add_argument("--op", required=True, choices=sorted(OPS))
    ap.add_argument("--backend", default="ref", choices=["ref", "sim", "birsim", "device"])
    ap.add_argument("--skew", default="real", choices=["uniform", "real"])
    ap.add_argument("--tiny", action="store_true", help="Use tiny shapes for fast laptop/CI verification")
    ap.add_argument("--iters", type=int, default=10, help="Timed device iterations (--backend device)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export", type=Path, default=None, help="Write KernelRow JSONL for ServingStudio / replay")
    ns = ap.parse_args(argv)

    row = run_kernel_bench(ns.op, backend=ns.backend, skew=ns.skew, tiny=ns.tiny, iters=ns.iters, seed=ns.seed)
    print(json.dumps(row.to_dict(), indent=2, sort_keys=True))
    if ns.export is not None:
        write_jsonl(ns.export, [row])
        print(f"Exported 1 row -> {ns.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
