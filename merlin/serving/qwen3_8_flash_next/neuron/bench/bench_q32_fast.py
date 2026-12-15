"""1-core silicon S1 & A/B benchmark for served `Q3.2_fast_setup` (`qsa_decode_attn_q32_fast_nki.py`).

100% self-contained (zero dependency on exploratory probe modules). Compares `q32_gc` (legacy `Q3.2`) against served
`q32_fast_320` (7-arg with `g_count`) and `q32_fast_320_nogc` (6-arg drop-in for `qsa_decode_attn`) on EXISTING
`k_pool` + `v_pool` (`52,000` blocks = `852 MB`, FP8 or BF16), verifying 100% BIT-EXACT parity (`bit_o=0, bit_st=0`)
before timing `k1` and in-block `(k4 - k1) / 3` via `runtime.device_bench`.

Usage (1 core):
    NEURON_RT_VISIBLE_CORES=0 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_q32_fast --quick
    NEURON_RT_VISIBLE_CORES=0 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_q32_fast
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_q32_fast --dry-cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

HQ = 12
HD = 256
KPOOL = 4
NS = 512
GPB = 8

QUICK_SHAPES = (
    (64, 131072, 280),   # B16 K=3 131k <=320 (13x/step)
    (64, 131072, 512),   # B16 K=3 131k full_512
    (16, 131072, 280),   # B16 MTP p2/p3 131k <=320 (2x/step)
    (96, 131072, 280),   # B24 K=3 131k <=320 (fixes Q3.2 tlv_ring cliff)
    (64, 262144, 280),   # B16 K=3 262k <=320
)

DEFAULT_SHAPES = QUICK_SHAPES + (
    (16, 131072, 512),
    (48, 131072, 280),
    (24, 131072, 280),
    (96, 131072, 512),
    (64, 262144, 512),
    (16, 262144, 280),
)

QUICK_S1_CASES = (
    (64, 131072, 280, False),
    (64, 131072, 512, False),
    (64, 131072, 450, True),    # B08 asymmetric LNC2 sendrecv sync
    (16, 131072, 280, False),
    (96, 131072, 280, False),
    (64, 262144, 280, False),
)

DEFAULT_S1_CASES = QUICK_S1_CASES + (
    (16, 131072, 512, False),
    (48, 131072, 280, False),
    (96, 131072, 512, False),
    (64, 262144, 512, False),
)


def parse_shapes(spec: str) -> list[tuple[int, int, int]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        r_s, c_s, g_s = part.lower().split("x")
        out.append((int(r_s), int(c_s), int(g_s)))
    return out


def make_kv_pools(nblk: int, dtype: torch.dtype, seed: int = 101) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate existing separate `(k_pool, v_pool)` `[nblk, 32, 1, 256]` (block 0 zeroed)."""
    g = torch.Generator().manual_seed(seed)
    k_raw = (torch.randn(nblk, Q.BLOCK_SIZE, 1, HD, generator=g) * 0.5).to(torch.bfloat16)
    k_raw[0].zero_()
    k_pool = Q.to_pool_dtype(k_raw, dtype).contiguous()
    del k_raw
    v_raw = (torch.randn(nblk, Q.BLOCK_SIZE, 1, HD, generator=g) * 0.5).to(torch.bfloat16)
    v_raw[0].zero_()
    v_pool = Q.to_pool_dtype(v_raw, dtype).contiguous()
    del v_raw
    return k_pool, v_pool


def make_attn_inputs(
    R: int, C: int, *, nblk: int, g_cap: int, seed: int,
    special_rows: bool = False, asym_lnc2: bool = False,
) -> dict[str, torch.Tensor]:
    """Build front-packed compact decode attention inputs `(q12, lbt, groups, vmask, g_count)`."""
    NLB = C // SH.TOK_PER_SB
    NL = NLB * GPB
    assert 0 <= g_cap <= NS and nblk >= 16, (g_cap, nblk)

    g = torch.Generator().manual_seed(seed)
    q12 = (torch.randn(R, HQ, HD, generator=g) * 0.5).to(torch.bfloat16)
    lbt = torch.randint(2, nblk, (R, NLB), generator=g, dtype=torch.int32)
    lbt[:, ::7] = nblk - 1
    lbt[:, 1::11] = nblk - 2

    groups = torch.zeros(R, NS + 1, dtype=torch.int32)
    vmask = torch.zeros(R, (NS + 1) * KPOOL, dtype=torch.bfloat16)
    g_count = torch.zeros(R, dtype=torch.int32)

    for r in range(R):
        if asym_lnc2:
            nv = min(280, max(1, 220 + (r * 7) % 61)) if r < R // 2 else g_cap
            tail = (r % 3) + 1
        elif special_rows and r == 0:
            nv, tail = 0, 0
        elif special_rows and r == 1:
            nv, tail = 0, 3
        elif special_rows and r == 2:
            nv, tail = min(320, g_cap), 1
        elif special_rows and r == 3 and g_cap > 320:
            nv, tail = min(350, g_cap), 2
        else:
            lo = max(1, g_cap - 40) if g_cap > 40 else max(1, g_cap)
            nv = int(torch.randint(lo, g_cap + 1, (1,), generator=g)) if g_cap > 0 else 0
            tail = int(torch.randint(0, KPOOL, (1,), generator=g))

        if nv > 0:
            sel = torch.randint(0, NL, (nv,), generator=g, dtype=torch.int32)
            groups[r, :nv] = sel
            vmask[r, :nv * KPOOL] = 1.0
        groups[r, NS] = int(torch.randint(0, NL, (1,), generator=g))
        if tail > 0:
            vmask[r, NS * KPOOL:NS * KPOOL + tail] = 1.0
        g_count[r] = nv

    return dict(
        q12=q12.contiguous(),
        lbt=lbt.contiguous(),
        groups=groups.contiguous(),
        vmask=vmask.contiguous(),
        g_count=g_count.contiguous(),
    )


def torch_partial_ref(
    q12: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, lbt: torch.Tensor,
    groups: torch.Tensor, vmask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU FP32/BF16 reference matching `qsa_decode_attn` partials `(o [B, 12, 256], stats [2, B * 12])`."""
    B = q12.shape[0]
    NR = k_pool.shape[0] * GPB
    NLB = lbt.shape[1]
    k_rows = k_pool.to(torch.bfloat16).reshape(NR, KPOOL, HD)
    v_rows = v_pool.to(torch.bfloat16).reshape(NR, KPOOL, HD)

    gc = groups.long().clamp_min(0)
    gi = (gc >> 3).clamp_max(NLB - 1)
    g7 = gc & (GPB - 1)
    blk = torch.gather(lbt.long(), 1, gi)
    rows = ((blk << 3) | g7).clamp(0, NR - 1)

    k_g = k_rows[rows].reshape(B, (NS + 1) * KPOOL, HD).float()
    v_g = v_rows[rows].reshape(B, (NS + 1) * KPOOL, HD).float()
    q_f = q12.float() * (1.0 / 16.0)
    logits = torch.einsum("bhd,btd->bht", q_f, k_g)
    valid = vmask.float()[:, None, :] > 0.5
    logits = torch.where(valid, logits, torch.full_like(logits, -1.0e30))

    m = logits.max(dim=-1).values.clamp_min(-1.0e29)
    e = torch.exp(logits - m[..., None])
    l = e.sum(dim=-1)
    p_bf = e.to(torch.bfloat16).float()
    o = torch.einsum("bht,btd->bhd", p_bf, v_g)
    stats = torch.stack([m.reshape(B * HQ), l.reshape(B * HQ)], dim=0)
    return o, stats


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


def _zero_of(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1)[:1].float().abs() > 3.0e38


def _chain4(fn, dep_arg: int = 0):
    def wrapped(*args):
        cur = list(args)
        outs = []
        for _ in range(4):
            o = fn(*cur)
            o_t = o if isinstance(o, tuple) else (o,)
            outs.extend(o_t)
            a = cur[dep_arg]
            cur[dep_arg] = a + _zero_of(o_t[0]).to(a.dtype)
        return tuple(outs)
    return wrapped


def _measure_us(rt, fn, args, *, iters: int, warm: int) -> dict:
    c1 = rt.compile(fn)
    r1 = rt.device_bench(c1, *args, iters=iters, warm=warm)
    shutil.rmtree(r1["prof_dir"], ignore_errors=True)
    k1_us = r1["total_median_ms"] * 1e3

    c4 = rt.compile(_chain4(fn, dep_arg=0))
    r4 = rt.device_bench(c4, *args, iters=iters, warm=warm)
    shutil.rmtree(r4["prof_dir"], ignore_errors=True)
    k4_us = r4["total_median_ms"] * 1e3
    return dict(
        inblock_us=round((k4_us - k1_us) / 3.0, 2),
        k1_us=round(k1_us, 2),
        k4_us=round(k4_us, 2),
        p90_k1_us=round(r1["p90_ms"] * 1e3, 2),
    )


def _load_device_kernels():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_attn_q32_fast_nki as QF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK

    tag = SH._decode_attn_fast_source_hash()
    entries = {
        "q32_gc": DK.attn_variant("chunk", with_g_count=True, tag="bench_q32_fast"),
        "q32_fast_320": QF.fast_variant(with_g_count=True, tag=f"bench_{tag}"),
        "q32_fast_320_nogc": QF.fast_variant(with_g_count=False, tag=f"bench_{tag}"),
    }
    return {k: wrap_nki(nki.jit(fn))[2] for k, fn in entries.items()}


def _run_dry_cpu(dtype: torch.dtype) -> None:
    from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver

    nki_pkg, nisa_m, nl_m = ver._build_mock_nki_modules()
    sys.modules["nki"] = nki_pkg
    sys.modules["nki.isa"] = nisa_m
    sys.modules["nki.language"] = nl_m
    if "nkilib.core.utils.kernel_assert" not in sys.modules:
        ka = types.ModuleType("nkilib.core.utils.kernel_assert")
        ka.kernel_assert = lambda c, m="": (_ for _ in ()).throw(AssertionError(m)) if not c else None
        for mod_n in ("nkilib", "nkilib.core", "nkilib.core.utils"):
            sys.modules[mod_n] = types.ModuleType(mod_n)
        sys.modules["nkilib.core.utils.kernel_assert"] = ka

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_attn_q32_fast_nki as QF

    SH.configure(2, sink=True)
    k_pool, v_pool = make_kv_pools(256, dtype=dtype, seed=42)

    for R, C, g_cap, asym in ((2, 16384, 280, False), (6, 16384, 420, False),
                              (16, 16384, 280, False), (16, 16384, 512, False), (16, 16384, 450, True)):
        d = make_attn_inputs(R, C, nblk=256, g_cap=g_cap, seed=500 + R + g_cap + int(asym),
                             special_rows=(R >= 16 and not asym), asym_lnc2=asym)
        o_ref, st_ref = torch_partial_ref(d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"])
        o_320, st_320 = ver.run_nki_lnc2(
            QF.qsa_decode_attn_q32_fast_320, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], d["g_count"],
            nprog=2,
        )
        o_ng, st_ng = ver.run_nki_lnc2(
            QF.qsa_decode_attn_q32_fast_320_nogc, d["q12"], k_pool, v_pool, d["lbt"], d["groups"], d["vmask"], nprog=2,
        )
        assert torch.equal(o_320.view(torch.int32), o_ng.view(torch.int32))
        assert torch.equal(st_320.view(torch.int32), st_ng.view(torch.int32))
        r320 = _rel_l2(o_320, o_ref)
        st_e = float((st_320 - st_ref).abs().max())
        assert r320 < 2e-3 and st_e < 5e-3, (R, C, g_cap, asym, r320, st_e)
        print(f"DRY-CPU S1 PASS: R={R:2d} C={C // 1024}k g={g_cap:3d} asym={int(asym)}: "
              f"rel320={r320:.2e} st_err={st_e:.2e} nogc==320=BITEXACT", flush=True)


def main():
    ap = argparse.ArgumentParser(description="1-core silicon S1 & A/B bench for served Q3.2_fast_setup")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    ap.add_argument("--nblk", type=int, default=52000)
    ap.add_argument("--shapes", type=str, default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-s1", action="store_true")
    ap.add_argument("--dry-cpu", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    dtype = Q.FP8 if args.dtype == "fp8" else torch.bfloat16
    if args.dry_cpu:
        _run_dry_cpu(dtype)
        return

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    SH.configure(2, sink=True)
    dev = rt.device(0)
    shapes = (
        parse_shapes(args.shapes) if args.shapes
        else list(QUICK_SHAPES) if args.quick
        else list(DEFAULT_SHAPES)
    )
    kerns = _load_device_kernels()

    print(
        f"=== bench_q32_fast (core={os.environ.get('NEURON_RT_VISIBLE_CORES', '0')}, dtype={args.dtype}, "
        f"nblk={args.nblk}, NR={args.nblk * GPB}) ===",
        flush=True,
    )
    t_pool = time.time()
    k_pool_h, v_pool_h = make_kv_pools(args.nblk, dtype=dtype, seed=101)
    k_pool_d = k_pool_h.to(dev)
    v_pool_d = v_pool_h.to(dev)
    print(f"Allocated pools on device in {time.time() - t_pool:.1f}s", flush=True)

    # ------------------------------------------------------------------ S1: Bit-exact correctness gate
    s1_results = []
    if not args.skip_s1:
        s1_list = list(QUICK_S1_CASES) if args.quick else list(DEFAULT_S1_CASES)
        for R, C, g_cap, asym in s1_list:
            t0 = time.time()
            d = make_attn_inputs(R, C, nblk=args.nblk, g_cap=g_cap, seed=1000 + R + C + g_cap + int(asym),
                                 special_rows=not asym, asym_lnc2=asym)
            q_d, lbt_d, grp_d, vm_d, gc_d = (
                d["q12"].to(dev), d["lbt"].to(dev), d["groups"].to(dev), d["vmask"].to(dev), d["g_count"].to(dev),
            )
            o_q32, st_q32 = [t.cpu() for t in rt.compile(kerns["q32_gc"])(q_d, k_pool_d, v_pool_d, lbt_d, grp_d, vm_d, gc_d)]
            o_320, st_320 = [t.cpu() for t in rt.compile(kerns["q32_fast_320"])(q_d, k_pool_d, v_pool_d, lbt_d, grp_d, vm_d, gc_d)]
            o_ng, st_ng = [t.cpu() for t in rt.compile(kerns["q32_fast_320_nogc"])(q_d, k_pool_d, v_pool_d, lbt_d, grp_d, vm_d)]

            bit_320_o = int((o_q32.view(torch.int32) != o_320.view(torch.int32)).sum())
            bit_320_st = int((st_q32.view(torch.int32) != st_320.view(torch.int32)).sum())
            bit_ng = int((o_q32.view(torch.int32) != o_ng.view(torch.int32)).sum()) + int(
                (st_q32.view(torch.int32) != st_ng.view(torch.int32)).sum()
            )
            rel_320 = _rel_l2(o_320, o_q32)
            o_ref4, _ = torch_partial_ref(d["q12"][:4], k_pool_h, v_pool_h, d["lbt"][:4], d["groups"][:4], d["vmask"][:4])
            rel_ref4 = _rel_l2(o_320[:4], o_ref4)

            ok = (bit_320_o == 0 and bit_320_st == 0 and bit_ng == 0 and rel_ref4 < 2e-3)
            row = dict(
                R=R, C=C, g_cap=g_cap, asym=asym, ok=ok,
                bit_320_o=bit_320_o, bit_320_st=bit_320_st, bit_ng=bit_ng,
                rel_320=round(rel_320, 8), rel_ref4=round(rel_ref4, 6), wall_s=round(time.time() - t0, 1),
            )
            s1_results.append(row)
            print(
                f"S1 R={R:3d} C={C // 1024:3d}k g={g_cap:3d} asym={int(asym)}: "
                f"{'PASS' if ok else 'FAIL'} ({'BITEXACT' if ok else 'MISMATCH'}) {json.dumps(row)}",
                flush=True,
            )
            if not ok:
                raise SystemExit(1)

    # ------------------------------------------------------------------ Timing: 1-core silicon A/B
    timings = {}
    for R, C, g_cap in shapes:
        regime = "le320" if g_cap <= 320 else f"g{g_cap}"
        key = f"{R}x{C // 1024}k_{regime}"
        d = make_attn_inputs(R, C, nblk=args.nblk, g_cap=g_cap, seed=2000 + R + C + g_cap, special_rows=False)
        q_d, lbt_d, grp_d, vm_d, gc_d = (
            d["q12"].to(dev), d["lbt"].to(dev), d["groups"].to(dev), d["vmask"].to(dev), d["g_count"].to(dev),
        )
        rec = {
            "q32_gc": _measure_us(rt, kerns["q32_gc"], (q_d, k_pool_d, v_pool_d, lbt_d, grp_d, vm_d, gc_d),
                                  iters=args.iters, warm=args.warm),
            "q32_fast_320": _measure_us(rt, kerns["q32_fast_320"], (q_d, k_pool_d, v_pool_d, lbt_d, grp_d, vm_d, gc_d),
                                        iters=args.iters, warm=args.warm),
            "q32_fast_320_nogc": _measure_us(rt, kerns["q32_fast_320_nogc"], (q_d, k_pool_d, v_pool_d, lbt_d, grp_d, vm_d),
                                             iters=args.iters, warm=args.warm),
        }
        timings[key] = rec
        q_us = rec["q32_gc"]["inblock_us"]
        f_us = rec["q32_fast_320"]["inblock_us"]
        n_us = rec["q32_fast_320_nogc"]["inblock_us"]
        print(
            f"TIME {key:15s} | q32={q_us:5.1f}  fast320={f_us:5.1f} ({f_us - q_us:+6.1f})"
            f"  fast320_nogc={n_us:5.1f} ({n_us - q_us:+6.1f})",
            flush=True,
        )

    summary = dict(s1=s1_results, timings=timings, projected_step_savings_ms={})
    for label, k_l4, k_l1 in (
        ("B16_K3_131k_le320", "64x128k_le320", "16x128k_le320"),
        ("B16_K3_131k_g512", "64x128k_g512", "16x128k_g512"),
        ("B16_K3_262k_le320", "64x256k_le320", "16x256k_le320"),
        ("B24_K3_131k_le320", "96x128k_le320", "24x128k_le320"),
    ):
        if k_l4 in timings and k_l1 in timings:
            for arm in ("q32_fast_320", "q32_fast_320_nogc"):
                d_l4 = timings[k_l4]["q32_gc"]["inblock_us"] - timings[k_l4][arm]["inblock_us"]
                d_l1 = timings[k_l1]["q32_gc"]["inblock_us"] - timings[k_l1][arm]["inblock_us"]
                step_ms = (13.0 * d_l4 + 2.0 * d_l1) / 1e3
                summary["projected_step_savings_ms"][f"{label}_{arm}"] = round(step_ms, 3)
                print(
                    f"STEP SAVING {label:18s} [{arm:18s}]: 13x {d_l4:+.1f}us + 2x {d_l1:+.1f}us = {step_ms:+.3f} ms/step",
                    flush=True,
                )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
