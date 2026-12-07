"""Unified 1-core NKI kernel parity & microbenchmark CLI for GLM-5.3-Flash.

Enables both CPU-only and single-chip (`trn2.3xlarge`) contributors to verify and benchmark
GLM-5.3-Flash's core single-LNC2-core kernels at exact production per-rank shapes
(`H=4096, I=2048, E_L=9, KDA Hl=8, head_dim=128, hc_mult=4`) with synthetic weights (no
checkpoint required), and export L1 bench JSONL rows in BOTH:
  - Merlin `KernelRow` format (`--export rows.jsonl`), and
  - ServingStudioSim `import_bench.py --bench-dir` flat format (`--export-glm5-bench`).

Backends:
  - `ref`:    Pure PyTorch CPU reference (runs anywhere without `nki` or Neuron SDK).
  - `sim`:    CPU NKI functional simulator (`nki.simulate`, inside `ergo-dev:local`).
  - `birsim`: CPU `neuronx-cc` NEFF compilation + BIRSim (`StandaloneKernel`, no chip needed).
  - `device`: Single Trainium2 LNC2 core (`trn2.3xlarge` or 1 core of `trn2.48xlarge`).

Examples:
    # Pure CPU parity & schema check (laptop / CI, zero `nki` required):
    python -m merlin.serving.glm5_flash.sim.kernel_bench --op mhc_post --backend ref --tiny --export /tmp/row.jsonl

    # CPU BIRSim compile + execute inside ergo-dev:local:
    python -m merlin.serving.glm5_flash.sim.kernel_bench --op mhc_post --backend birsim --tiny

    # Single Trainium2 chip (1 core) decode MoE measurement -> project onto 16-chip C64 / C128:
    python -m merlin.serving.glm5_flash.sim.kernel_bench --op moe_decode --backend device --export /tmp/moe.jsonl
    python -m merlin.serving.glm5_flash.sim.replay --profile C64 --mtp-k 0 --cost-preset r18 --compare-bench /tmp/moe.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, write_jsonl

H = 4096
MOE_INTER = 2048
EXPERTS = 288
TOP_K = 8
EL = 9  # 288 / 32 (EP32)
KDA_HEADS = 64
KDA_DIM = 128
CONV_K = 4
HC_MULT = 4
SINKHORN_ITERS = 20


def kernel_row_to_glm5_bench(row: KernelRow) -> dict[str, Any]:
    """Convert a GLM-5.3-Flash `KernelRow` to ServingStudioSim `import_bench.py` flat JSONL."""
    args = row.args
    kind = row.kind
    phase = "prefill" if kind.endswith("_prefill") or int(args.get("num_tokens", 0)) > 64 else "decode"
    out: dict[str, Any] = {
        "kind": kind,
        "impl": row.impl,
        "phase": phase,
        "dtype": str(args.get("dtype", "bf16")),
        "device_ms": row.device_ms,
        "tp": int(row.meta.get("tp", 8)),
        "ep": int(row.meta.get("ep", 32)),
    }
    if "num_tokens" in args:
        out["tokens"] = int(args["num_tokens"])
    if "batch_size" in args:
        out["batch"] = int(args["batch_size"])
    if "context_len" in args:
        out["context"] = int(args["context_len"])
    if row.provenance:
        out["provenance"] = row.provenance
    return out


def _np_helpers():
    import ml_dtypes
    import numpy as np
    import torch

    def bf(t):
        return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)

    def f8(t):
        return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)

    def from_bf(arr, shape):
        a = np.ascontiguousarray(np.asarray(arr))
        return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).reshape(shape)

    return bf, f8, from_bf


def _streams_like(n: int, seed: int):
    import torch

    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 1, H, generator=g)
    s = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(n, 4, H, generator=g)
    y = 0.3 * torch.randn(n, H, generator=g)  # fp32 RS sum (round 13)
    return s.to(torch.bfloat16), y


def _bench_mhc_pre(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import numpy as np
    import torch

    from merlin.serving.glm5_flash.neuron.ops import mhc

    n = 2 if tiny else 16
    g = torch.Generator().manual_seed(seed)
    fn = (torch.randn(24, 4 * H, generator=g) * 0.02).to(torch.bfloat16)
    w = {"fn": fn, "base": torch.randn(24, generator=g) * 0.5, "scale": torch.rand(3, generator=g) + 0.5}
    w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
    s, _ = _streams_like(n, seed=seed + 1)

    # Exact emulation reference (fp32 RMS norm, bf16 mix with fp32 accumulation, 20 Sinkhorn iters).
    col_ref, post_ref, comb_ref = mhc.hc_pre_torch(s, w, mix_dtype="fp32")
    device_ms = 0.0
    max_abs = 0.0
    rel_l2 = 0.0

    if backend == "ref":
        col_b, _p, _c = mhc.hc_pre_torch(s, w, mix_dtype="bf16")
        diff = (col_b.float() - col_ref.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (col_ref.float().norm() + 1e-12))
    elif backend in ("sim", "birsim"):
        import nki

        from merlin.serving.glm5_flash.neuron.ops.mhc_nki import hc_pre_tkg

        bf, _, from_bf = _np_helpers()
        kw = {"streams": bf(s), "fnT": bf(w["fnT"]), "cst": w["cst"].numpy()}
        if backend == "sim":
            out = nki.simulate(nki.jit(hc_pre_tkg))[2](**kw)
        else:
            from .birsim import birsim_run

            out = birsim_run(hc_pre_tkg, 2, kw)
        col = from_bf(out[0], (n, H)).float()
        coef = torch.from_numpy(np.asarray(out[1], dtype=np.float32)).reshape(2, n, 24)
        diff = (col - col_ref.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = max(
            float(diff.norm() / (col_ref.float().norm() + 1e-12)),
            float((coef[0, :, 4:8] - post_ref).norm() / (post_ref.norm() + 1e-12)),
            float((coef[0, :, 8:].reshape(n, 4, 4) - comb_ref).norm() / (comb_ref.norm() + 1e-12)),
        )
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401

        dev = torch.device("neuron:0")
        s_d = s.to(dev)
        w_d = {k: v.to(dev) for k, v in w.items()}
        col_d, _, _ = mhc.hc_pre_fused(s_d, w_d)
        diff = (col_d.cpu().float() - col_ref.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (col_ref.float().norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o, _, _ = mhc.hc_pre_fused(s_d, w_d)
            o.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="mhc_pre",
        args={"num_tokens": n, "hidden_size": H, "hc_mult": HC_MULT, "sinkhorn_iters": SINKHORN_ITERS, "dtype": "bf16"},
        device_ms=device_ms,
        impl="torch_bf16",
        backend=backend,
        provenance=f"kernel_bench:mhc_pre:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
        meta={"tp": 8, "ep": 32},
    )


def _bench_mhc_post(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import torch

    from merlin.serving.glm5_flash.neuron.ops import mhc

    n = 2 if tiny else 16
    g = torch.Generator().manual_seed(seed)
    s, y = _streams_like(n, seed=seed + 1)
    post = torch.rand(n, 4, generator=g) * 2.0
    comb = torch.rand(n, 4, 4, generator=g) / 4.0
    coef = torch.cat([post.float(), comb.float().reshape(n, 16)], dim=1).contiguous()

    ref = mhc.hc_post_torch(y, s, post, comb)
    device_ms = 0.0
    max_abs = 0.0
    rel_l2 = 0.0

    if backend == "ref":
        got = mhc.hc_post_torch(y, s, post, comb)
        diff = (got.float() - ref.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.float().norm() + 1e-12))
    elif backend in ("sim", "birsim"):
        import nki

        from merlin.serving.glm5_flash.neuron.ops.mhc_nki import hc_post_tkg

        bf, _, from_bf = _np_helpers()
        kw = {"y": y.numpy(), "streams": bf(s), "coef": coef.numpy()}
        if backend == "sim":
            out = nki.simulate(nki.jit(hc_post_tkg))[2](**kw)
        else:
            from .birsim import birsim_run

            out = birsim_run(hc_post_tkg, 2, kw)
        out0 = out[0] if isinstance(out, (tuple, list)) else out
        got = from_bf(out0, (n, 4, H))
        diff = (got.float() - ref.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.float().norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401

        dev = torch.device("neuron:0")
        y_d, s_d, p_d, c_d = y.to(dev), s.to(dev), post.to(dev), comb.to(dev)
        got = mhc.hc_post_fused(y_d, s_d, p_d, c_d).cpu()
        diff = (got.float() - ref.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.float().norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o = mhc.hc_post_fused(y_d, s_d, p_d, c_d)
            o.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="mhc_post",
        args={"num_tokens": n, "hidden_size": H, "hc_mult": HC_MULT, "dtype": "bf16"},
        device_ms=device_ms,
        impl="torch",
        backend=backend,
        provenance=f"kernel_bench:mhc_post:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
        meta={"tp": 8, "ep": 32},
    )


def _deq_blocks(w_fp8, scales):
    import torch

    e, rows, cols = w_fp8.shape
    return (
        w_fp8.float().view(e, rows // 128, 128, cols // 128, 128)
        * scales.float().view(e, rows // 128, 1, cols // 128, 1)
    ).reshape(e, rows, cols)


def _generate_moe_aff(m: int, el: int, skew: str, seed: int):
    import torch

    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(m, el)
    if skew == "real":
        # Critical EP32 rank with hot expert + partial coverage across remaining local experts.
        aff[:, 0] = torch.rand(m, generator=g) + 0.1
        for e in (1, 3, 4, 6, 8):
            if e < el:
                mask = torch.rand(m, generator=g) < 0.4
                mask[(3 * e) % m] = True
                aff[mask, e] = torch.rand(int(mask.sum()), generator=g) + 0.1
    else:
        for t in range(m):
            cols = torch.randperm(el, generator=g)[: min(3, el)]
            aff[t, cols] = torch.rand(len(cols), generator=g) + 0.1
    return aff


def _bench_moe_decode(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import numpy as np
    import torch

    from merlin.serving.glm5_flash.neuron.ops import moe

    m = 8 if tiny else 32
    el, h, inter = EL, H, MOE_INTER
    g = torch.Generator().manual_seed(seed)
    f8 = lambda *s: (torch.randn(*s, generator=g) * 40.0).clamp(-224, 224).to(torch.float8_e4m3fn)  # noqa: E731
    x = torch.randn(m, h, generator=g).to(torch.bfloat16)
    gs = torch.rand(el, h // 128, 2 * inter // 128, generator=g) * 2e-3 + 1e-4
    ds = torch.rand(el, inter // 128, h // 128, generator=g) * 2e-3 + 1e-4
    w = {
        "w_gu": f8(el, h, 2 * inter),
        "w_gu_s": gs,
        "w_dn": f8(el, inter, h),
        "w_dn_s": ds,
        "w_gu_sc": moe.gu_scale_cols(gs),
        "w_dn_sc": moe.dn_scale_cols(ds),
    }
    aff = _generate_moe_aff(m, el, skew=skew, seed=seed + 1)

    gu_f, dn_f = _deq_blocks(w["w_gu"], gs), _deq_blocks(w["w_dn"], ds)
    ref = torch.zeros(m, h, dtype=torch.float32)
    for e in range(el):
        if not bool((aff[:, e] != 0).any()):
            continue
        a = x.float() @ gu_f[e]
        hid = moe.swiglu(a) * aff[:, e : e + 1]
        ref = ref + hid.to(torch.bfloat16).float() @ dn_f[e]

    device_ms = 0.0
    max_abs = 0.0
    rel_l2 = 0.0

    if backend == "ref":
        # Verify work-item metadata generation (`moe.kernel_args`) without requiring `nki`.
        args_t = moe.kernel_args(x, aff, w)
        assert len(args_t) == 11 and int(args_t[9]) > 0
    elif backend in ("sim", "birsim"):
        import nki

        from merlin.serving.glm5_flash.neuron.ops.moe_fp8_nki import moe_fp8_rows_tkg

        bf, f8_np, _ = _np_helpers()
        args_t = moe.kernel_args(x, aff, w)
        kw = {
            "x": bf(args_t[0]),
            "w_gu": f8_np(args_t[1]),
            "w_gu_sc": args_t[2].numpy(),
            "w_dn": f8_np(args_t[3]),
            "w_dn_sc": args_t[4].numpy(),
            "G": bf(args_t[5]),
            "GT": bf(args_t[6]),
            "affR": args_t[7].numpy(),
            "item_e": args_t[8].numpy(),
            "n_items": args_t[9].numpy(),
            "e_first": args_t[10].numpy(),
        }
        if backend == "sim":
            out = nki.simulate(nki.jit(moe_fp8_rows_tkg))[2](**kw)
        else:
            from .birsim import birsim_run

            out = birsim_run(moe_fp8_rows_tkg, 2, kw)
        out0 = out[0] if isinstance(out, (tuple, list)) else out
        got = torch.from_numpy(np.asarray(out0, dtype=np.float32)).reshape(2, h, m).sum(0).t()
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401

        dev = torch.device("neuron:0")
        args_d = tuple(t.to(dev) for t in moe.kernel_args(x, aff, w))
        fn = moe._FP8_ACTIVE[moe.KERNEL_PROGS]
        got = fn(*args_d).cpu().float().reshape(2, h, m).sum(0).t()
        diff = (got - ref).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref.norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o = fn(*args_d)
            o.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="moe_partial",
        args={
            "num_tokens": m,
            "hidden_size": h,
            "num_experts": EXPERTS,
            "top_k": TOP_K,
            "local_experts": el,
            "intermediate_size": inter,
            "shared_intermediate_size": -(-inter // 32),
            "dtype": "bf16",
            "weight_dtype": "fp8_e4m3",
        },
        device_ms=device_ms,
        impl="dense_local",
        backend=backend,
        provenance=f"kernel_bench:moe_decode:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
        meta={"tp": 8, "ep": 32, "active_local_experts": int((aff != 0).any(0).sum())},
    )


def _bench_kda_decode(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    import torch

    from merlin.serving.glm5_flash.neuron.ops import kda as K

    b = 2 if tiny else 8
    tp = 8
    hl = KDA_HEADS // tp
    c_dim = hl * KDA_DIM
    slots_n = 17
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(torch.bfloat16)  # noqa: E731
    w = {
        "w_in": r(3 * c_dim + hl + 256, H).contiguous(),
        "f_b": r(c_dim, 128, sc=0.05),
        "g_b": r(c_dim, 128, sc=0.05),
        "conv": (torch.randn(4, 3 * c_dim, generator=g) * 0.3).float(),
        "A_log": torch.randn(hl, generator=g) * 0.1,
        "dt_bias": torch.randn(c_dim, generator=g) * 0.1,
        "o_norm": (1.0 + 0.1 * torch.randn(128, generator=g)).to(torch.bfloat16),
        "o_proj": r(H, c_dim),
    }
    x = (torch.randn(b, H, generator=g) * 0.5).to(torch.bfloat16)
    conv_pool = (torch.randn(slots_n, 3, 3 * c_dim, generator=g) * 0.3).to(torch.bfloat16)
    ssm_pool = torch.randn(slots_n, hl, KDA_DIM, KDA_DIM, generator=g) * 0.05
    slots = torch.arange(1, b + 1, dtype=torch.int32)

    ref_out, _ref_conv, _ref_ssm = K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="torch")
    device_ms = 0.0
    max_abs = 0.0
    rel_l2 = 0.0

    if backend == "ref":
        got_out, _, _ = K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl="torch")
        diff = (got_out.float() - ref_out.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref_out.float().norm() + 1e-12))
    elif backend in ("sim", "birsim"):
        import nki
        import torch.nn.functional as F

        from merlin.serving.glm5_flash.neuron.ops.kda_decode_nki import kda_decode_tkg

        bf, _, from_bf = _np_helpers()
        yin = F.linear(x, w["w_in"])
        kargs = K.decode_kernel_args(yin, w, conv_pool, ssm_pool, slots)
        kw = {
            "yin": bf(kargs[0]),
            "conv_rows": bf(kargs[1]),
            "ssm_rows": kargs[2].numpy(),
            "slots": kargs[3].numpy(),
            "convw": kargs[4].numpy(),
            "f_b": bf(kargs[5]),
            "g_b": bf(kargs[6]),
            "aux": kargs[7].numpy(),
        }
        if backend == "sim":
            out = nki.simulate(nki.jit(kda_decode_tkg))[2](**kw)
        else:
            from .birsim import birsim_run

            out = birsim_run(kda_decode_tkg, 2, kw)
        z = from_bf(out[0], (b, c_dim))
        got_out = F.linear(z, w["o_proj"])
        diff = (got_out.float() - ref_out.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref_out.float().norm() + 1e-12))
    elif backend == "device":
        import libtorch_neuronx_lite  # noqa: F401

        dev = torch.device("neuron:0")
        x_d = x.to(dev)
        w_d = {k: v.to(dev) for k, v in w.items()}
        cp_d, sp_d, sl_d = conv_pool.to(dev), ssm_pool.to(dev), slots.to(dev)
        got_out, _, _ = K.kda_decode(x_d, w_d, cp_d, sp_d, sl_d, impl="nki_r11")
        diff = (got_out.cpu().float() - ref_out.float()).abs()
        max_abs = float(diff.max())
        rel_l2 = float(diff.norm() / (ref_out.float().norm() + 1e-12))
        times: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            o, _, _ = K.kda_decode(x_d, w_d, cp_d, sp_d, sl_d, impl="nki_r11")
            o.reshape(-1)[:1].cpu()
            times.append((time.perf_counter() - t0) * 1e3)
        device_ms = round(statistics.median(times), 4)
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="kda_decode",
        args={
            "batch_size": b,
            "hidden_size": H,
            "num_heads": hl,
            "head_dim": KDA_DIM,
            "conv_kernel_size": CONV_K,
            "dtype": "bf16",
            "weight_dtype": "bf16",
        },
        device_ms=device_ms,
        impl="torch",
        backend=backend,
        provenance=f"kernel_bench:kda_decode:{backend}",
        skew=skew,
        parity_max_abs=round(max_abs, 6),
        parity_rel_l2=round(rel_l2, 6),
        meta={"tp": tp, "ep": 32},
    )


CP_SELECT_CP = 8  # ARENA_CP of the AgentX C1 / C32 layouts
CP_SELECT_ROWS = 8  # C1 solo verify (`8s`); 16 is spec_16


def _bench_dsa_cp_select(backend: str, skew: str, tiny: bool, iters: int, seed: int) -> KernelRow:
    """The CP decode site's local exact top-512 + compaction (`dsa_cp_select_nki.cp_local_select_tkg`) at the
    1,048,576-token bucket (Pl = 32768 local pools at cp 8, the chunked compaction of issue #15) against the torch route
    it replaces there (`cp_local_select` + `compact_pools`). Parity is bitwise (`parity_max_abs` = mismatching ids);
    device rows time both routes as one compiled region each (`runtime.device_bench`, device-side ms) and carry the torch
    route's time in meta."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    cp = CP_SELECT_CP
    b, pl = (4, 16384) if tiny else (CP_SELECT_ROWS, 32768)
    g = torch.Generator().manual_seed(seed)
    sc = torch.randn(b, pl, generator=g) * 3.0
    sc[:, ::13] = -0.0
    sc[0] = torch.randint(0, 5, (pl,), generator=g).float() * 0.5  # exact ties across every compaction chunk
    rank = torch.arange(b, dtype=torch.int32) % cp
    base_r = ((torch.arange(b, dtype=torch.int32) * 7 + 3) * dsa.stripe(cp) + rank).to(torch.int32)
    nvis = torch.full((b,), pl * cp, dtype=torch.int32)
    nvis[1] = 3000
    start = (4 * nvis - 1).to(torch.int32)
    ref = dsa.cp_local_select_ref(sc, base_r, start, cp)
    device_ms = 0.0
    meta: dict[str, Any] = {"cp": cp, "local_pools": pl, "context_tokens": pl * cp * dsa.KPOOL}

    def mism(sel) -> float:
        return float((sel.cpu() != ref).sum())

    if backend == "ref":
        max_abs = mism(dsa.cp_local_select_ref(sc, base_r, start, cp))
    elif backend == "birsim":
        raise ValueError("dsa_cp_select: BIRSim runs in test_dsa_cp_select_nki.py::test_neff_compile_and_birsim "
                         "(the static cp needs a source-level wrapper)")
    elif backend == "sim":
        import nki
        import numpy as np

        from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import cp_local_select_tkg

        kw = {"sc": sc.numpy(), "base_r": base_r.numpy(), "start": start.numpy()}
        out = nki.simulate(nki.jit(cp_local_select_tkg))[2](**kw, cp=cp)
        out = out[0] if isinstance(out, (tuple, list)) else out
        max_abs = mism(torch.from_numpy(np.asarray(out, dtype=np.int32).reshape(b, -1)))
    elif backend == "device":
        from merlin.serving.glm5_flash.neuron import runtime as RT

        def nki_route(sc, base_r, start):
            return dsa._cp_select_call(0, sc, base_r, start, cp=cp, debug=0)

        def torch_route(sc, base_r, start):
            _, rk = dsa.cp_split_base(base_r, cp)
            gidx = dsa.cp_local_pool_index(pl // dsa.PK_PAGE, rk, cp)
            lsel = dsa.cp_local_select(sc, gidx, torch.div(start + 1, dsa.KPOOL, rounding_mode="floor"))
            return dsa.compact_pools(lsel)[0]

        args = [t.to(RT.device(0)) for t in (sc, base_r, start)]
        max_abs = 0.0
        for name, fn in (("nki", nki_route), ("torch", torch_route)):
            cf = RT.compile(fn)
            max_abs = max(max_abs, mism(cf(*args)))
            ms = round(RT.device_bench(cf, *args, iters=max(1, iters), warm=3)["total_median_ms"], 4)
            if name == "nki":
                device_ms = ms
            else:
                meta["torch_device_ms"] = ms
    else:
        raise ValueError(f"Unknown backend {backend!r}")

    return KernelRow(
        kind="dsa_cp_select",
        args={"batch_size": b, "local_pools": pl, "cp": cp, "topk": dsa.TOPK_POOLS, "dtype": "fp32"},
        device_ms=device_ms,
        impl="nki_chunked",
        backend=backend,
        provenance=f"kernel_bench:dsa_cp_select:{backend}",
        skew=skew,
        parity_max_abs=max_abs,
        parity_rel_l2=0.0 if max_abs == 0 else 1.0,
        meta=meta,
    )


OPS = {
    "mhc_pre": _bench_mhc_pre,
    "mhc_post": _bench_mhc_post,
    "moe_decode": _bench_moe_decode,
    "kda_decode": _bench_kda_decode,
    "dsa_cp_select": _bench_dsa_cp_select,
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
    ap = argparse.ArgumentParser(description="GLM-5.3-Flash 1-core kernel parity & L1 JSONL bench exporter")
    ap.add_argument("--op", required=True, choices=sorted(OPS))
    ap.add_argument("--backend", default="ref", choices=["ref", "sim", "birsim", "device"])
    ap.add_argument("--skew", default="real", choices=["uniform", "real"])
    ap.add_argument("--tiny", action="store_true", help="Use tiny shapes for fast laptop/CI verification")
    ap.add_argument("--iters", type=int, default=10, help="Timed device iterations (--backend device)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export", type=Path, default=None, help="Write Merlin KernelRow JSONL")
    ap.add_argument(
        "--export-glm5-bench",
        type=Path,
        default=None,
        help="Write flat ServingStudioSim import_bench.py JSONL",
    )
    ns = ap.parse_args(argv)

    row = run_kernel_bench(ns.op, backend=ns.backend, skew=ns.skew, tiny=ns.tiny, iters=ns.iters, seed=ns.seed)
    print(json.dumps(row.to_dict(), indent=2, sort_keys=True))
    if ns.export is not None:
        write_jsonl(ns.export, [row])
        print(f"Exported 1 KernelRow -> {ns.export}")
    if ns.export_glm5_bench is not None:
        ns.export_glm5_bench.parent.mkdir(parents=True, exist_ok=True)
        ns.export_glm5_bench.write_text(json.dumps(kernel_row_to_glm5_bench(row), sort_keys=True) + "\n", encoding="utf-8")
        print(f"Exported 1 ServingStudioSim bench row -> {ns.export_glm5_bench}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
