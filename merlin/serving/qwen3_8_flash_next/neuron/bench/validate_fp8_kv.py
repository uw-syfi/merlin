"""Track 1A Trainium2 device validation & microbench: FP8 E4M3 KV cache + FP8 indexer keys + BF16 GDN SSM state.

Single-core (1 logical LNC2 core = 1/4 chip, zero collective setup) validation of every modified NKI kernel,
HostKV/HostCodec, and P/D hand-off path on Trainium2 before running full 16-chip P/D oracle/passkey gates:

  1. QSA sharded decode (`qsa_sharded.decode_self_test` + `qsa_decode_front_pd.front_pd_self_test`):
     FP8 k/v + FP8 comp pools (kv_shards=2, C=131k/262k, rows=24 & 48, 32 draws + regressions) + BF16 vs FP8 timing.
  2. QSA sharded prefill union + chunk back + chunk front + masked scan:
     - `qsa_sharded.union_pd_self_test` (kv_dtype=fp8, C=65k/131k/262k split, windows=4, pad_rows=True)
     - `qsa_chunk_pd.chunk_back_self_test` (kv_dtype=fp8, T=2048, W=4, C=131k/262k)
     - `qsa_chunk_pd.front_pd_self_test` (comp_dtype=fp8, K_SW/K_B2/K_C2 bitwise vs host fp32)
     - `qsa_sharded.masked_self_test` (kv_dtype=fp8, qsa_masked_attn_s2 with p_sb/pT_sb/t_ps bf16 fix)
     + BF16 vs FP8 timing for union attention & decode scores/attention.
  3. GDN BF16 SSM storage with FP32 recurrence:
     - `gdn.prefill_wy_window_self_test` (ssm_dtype=bf16, T=2048, Tw=512, TP4)
     - `gdn.fused2_self_test` (ssm_dtype=bf16, B=16, L=3, conv_dtype=fp32, TP4)
     - `gdn_layer.core_self_test` (G1 decode, ssm_dtype=bf16, B=16, L=3, conv_dtype=fp32, TP4)
     + FP32 vs BF16 timing for GDN WY prefill & G1 decode.
  4. HostKV + HostCodec + RestoreStager (plane/loop) device round-trip:
     - All-FP8 KV+comp (`host_kv_raw=False`) + BF16 GDN SSM + FP32 GDN conv + BF16 PLE conv (`self_test` + `codec_self_test`).
     - Mixed FP8 KV + BF16 comp A/B config (`self_test`).
  5. P/D export/wire/ExportPacker/import device round-trip (`pd_export` + `pd_wire` + `pd_rank.synthetic_record`)
     verifying exact 2x KV payload reduction and bit-for-bit equality on device tensors.

Usage (1 logical core on trn2, e.g. via vibesys-cli):
    NEURON_RT_VISIBLE_CORES=0 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.validate_fp8_kv \\
        --out /tmp/validate_fp8_kv.json

Use `--sections qsa_decode,qsa_prefill,gdn,host_kv,pd_export` to run a subset, `--skip-timing` for pure
correctness checks, or `--dry-cpu` to verify the script imports and argument parsing on CPU.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
F32 = torch.float32
ALL_SECTIONS = ("gdn", "qsa_decode", "qsa_prefill", "host_kv", "pd_export")


def _bench_ms(rt, fn, args, warm: int = 3, iters: int = 12) -> dict:
    """Measure wall median/p90 ms of a compiled region on device."""
    for _ in range(warm):
        out = fn(*args)
        rt.wait(out[0] if isinstance(out, (tuple, list)) else out)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(*args)
        rt.wait(out[0] if isinstance(out, (tuple, list)) else out)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(median_ms=round(statistics.median(ts), 3), min_ms=round(ts[0], 3),
                p90_ms=round(ts[int(0.9 * (len(ts) - 1))], 3), iters=iters)


def _run_gdn(rt, dev, args, log) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G, gdn_layer as GL

    dims = G.gdn_dims(tp=4)
    g = torch.Generator().manual_seed(17)
    w_cpu = {
        "qkv": (torch.randn(dims.conv_dim, dims.hidden, generator=g) * 0.05).to(BF16),
        "z": (torch.randn(dims.value_dim, dims.hidden, generator=g) * 0.05).to(BF16),
        "b": (torch.randn(dims.hv, dims.hidden, generator=g) * 0.05).to(BF16),
        "a": (torch.randn(dims.hv, dims.hidden, generator=g) * 0.05).to(BF16),
        "conv": (torch.randn(dims.conv_dim, dims.kconv, generator=g) * 0.2).to(F32),
        "A_log": (torch.randn(dims.hv, generator=g) * 0.5 - 1.0).to(F32),
        "dt_bias": (torch.randn(dims.hv, generator=g) * 0.2 - 1.0).to(F32),
        "norm": torch.ones(dims.dv, dtype=F32),
        "out": (torch.randn(dims.hidden, dims.value_dim, generator=g) * 0.05).to(BF16),
    }
    wd = G.prepare_gdn_weights(w_cpu, dev, impls=("nki_wy", "nki_fused2"))

    def run_dev(fn, *a):
        out = rt.compile(lambda *b: fn(*b).contiguous())(*a)
        rt.wait(out)
        return out.cpu()

    res = {}
    log("[gdn] running prefill_wy_window_self_test (ssm=bf16, conv=fp32, T=2048, Tw=512)...")
    res["prefill_wy_bf16"] = G.prefill_wy_window_self_test(
        wd, dims, dev, T=2048, Tw=512, run=run_dev, log=log, conv_dtype=F32, ssm_dtype=BF16,
    )
    log("[gdn] running fused2_self_test (ssm=bf16, conv=fp32, B=8, L=3)...")
    res["decode_fused2_bf16"] = G.fused2_self_test(
        wd, dims, dev, B=8, L=3, conv_dtype=F32, run=run_dev, log=log, ssm_dtype=BF16,
    )
    log("[gdn] running gdn_layer.core_self_test (G1, ssm=bf16, conv=fp32, B=16, L=3)...")
    res["decode_g1_bf16"] = GL.core_self_test(
        w_cpu, dims, dev, B=16, L=3, conv_dtype=F32, run=run_dev, log=log, ssm_dtype=BF16,
    )

    if not args.skip_timing:
        res["timing"] = {}
        wk = {k: v.to(dev) for k, v in GL.prep_core_weights(w_cpu, dims).items()}
        slots = torch.arange(1, 17, dtype=torch.int64)
        acc = torch.ones(16, dtype=torch.int64)
        sl, crd, cwr, sel = (t.to(dev) for t in GL.core_indices(slots, acc, L=3, num_slots=32))
        x = torch.randn(16 * 3, dims.hidden, dtype=BF16).to(dev)
        for label, sdt in (("fp32", F32), ("bf16", BF16)):
            pc, ps, pp = GL.new_core_pools(32, dims, L=3, device=dev, conv_dtype=F32, ssm_dtype=sdt)
            fn = rt.compile(lambda x_, sl_, crd_, cwr_, sel_: GL.gdn_core(x_, wk, pc, ps, pp, sl_, crd_, cwr_, sel_))
            res["timing"][f"g1_decode_b16_l3_{label}"] = _bench_ms(rt, fn, (x, sl, crd, cwr, sel))
            del pc, ps, pp
        del wk, x, sl, crd, cwr, sel
    return res


def _run_qsa_decode(rt, dev, args, log) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import (
        qsa as Q,
        qsa_decode_front_pd as QDF,
        qsa_sharded as QS,
    )

    QS.configure(2, sink=True)
    n_local = args.context // (Q.RATIO * 2)  # 131k -> 16384; 262k -> 32768
    res = {}
    log(f"[qsa_decode] running decode_self_test (kv=fp8, comp=fp8, C={args.context}, rows={args.decode_rows})...")
    res["fp8_kv_fp8_comp"] = QS.decode_self_test(
        dev, n_local, rows=args.decode_rows, compile_fn=rt.compile, log=log,
        draws=args.draws, kv_dtype=F8, comp_dtype=F8,
    )
    log(f"[qsa_decode] running qsa_decode_front_pd.front_pd_self_test (comp=fp8, C={args.context}, rows={args.decode_rows})...")
    res["decode_front_pd_fp8"] = QDF.front_pd_self_test(
        dev, n_local, rows=args.decode_rows, compile_fn=rt.compile, log=log, comp_dtype=F8,
    )
    if not args.skip_timing:
        res["timing"] = {}
        NLB = args.context // (Q.BLOCK_SIZE * 2)
        nblk = max(NLB + 97, 8300)
        R = args.decode_rows
        gid_d = QS.gid_table(n_local, 1).to(dev)
        g = torch.Generator().manual_seed(4321)
        lbt, pos, q_idx, q12 = QS._selftest_draw(g, nblk, R, NLB, args.context)
        lbt_d, pos_d, qi_d, q12_d = lbt.to(dev), pos.to(dev), q_idx.to(dev), q12.to(dev)
        gr = torch.randint(0, n_local, (R, 1, QS.K_SEL + 1), generator=g, dtype=torch.int32).to(dev)
        va = torch.ones(R, 1, (QS.K_SEL + 1) * Q.RATIO, dtype=torch.bool).to(dev)
        for label, kdt, cdt in (("bf16", BF16, BF16), ("fp8", F8, F8)):
            cache = Q.new_cache(nblk, 1, device=dev, dtype=kdt, comp_dtype=cdt)
            QS._fill_pools({k: cache[k] for k in ("k", "v", "comp")}, rt.compile)
            fn_sc = rt.compile(lambda q_, c_, b_, p_, gt_: QS.decode_masked_nki(q_, c_, b_, p_, gt_))
            fn_at = rt.compile(lambda q_, k_, v_, b_, g_, va_: QS.decode_partials_nki(q_, {"k": k_, "v": v_}, b_, g_, va_))
            res["timing"][f"decode_scores_R{R}_C{args.context}_{label}"] = _bench_ms(
                rt, fn_sc, (qi_d, cache["comp"], lbt_d, pos_d, gid_d),
            )
            res["timing"][f"decode_attn_R{R}_C{args.context}_{label}"] = _bench_ms(
                rt, fn_at, (q12_d, cache["k"], cache["v"], lbt_d, gr, va),
            )
            del cache
    return res


def _run_qsa_prefill(rt, dev, args, log) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import (
        qsa as Q,
        qsa_chunk_pd as QCK,
        qsa_sharded as QS,
        qsa_union_pd as QUP,
    )

    QS.configure(2, sink=False)
    res = {}
    contexts = (65536, 131072, 262144) if args.context >= 262144 else (65536, args.context)
    n_local = args.context // (Q.RATIO * 2)

    log(f"[qsa_prefill] running masked_self_test (qsa_masked_attn_s2, kv=fp8, C=65536, T=512)...")
    res["masked_s2_fp8"] = QS.masked_self_test(dev, 65536, T=512, shard=1, compile_fn=rt.compile, log=log, kv_dtype=F8)

    log(f"[qsa_prefill] running front_pd_self_test (K_SW/K_B2/K_C2, comp=fp8, NL={n_local})...")
    res["chunk_front_fp8"] = QCK.front_pd_self_test(
        dev, n_local, T=2048, window=512, shard=1, forms=(QCK.LEAN_BIAS,),
        compile_fn=rt.compile, log=log, strict=True, comp_dtype=F8,
    )

    log(f"[qsa_prefill] running union_pd_self_test (kv=fp8, contexts={contexts}, windows=4)...")
    res["union_pd_fp8"] = QS.union_pd_self_test(
        dev, 512, set(contexts), compile_fn=rt.compile, log=log, windows=4, kv_dtype=F8,
    )

    log(f"[qsa_prefill] running chunk_back_self_test (kv=fp8, T=2048, W=4, contexts={contexts})...")
    res["chunk_back_fp8"] = QCK.chunk_back_self_test(
        dev, 2048, 4, set(contexts), compile_fn=rt.compile, log=log, shard=1,
        reps=4, pad_rows=QS.UNION_PAD_ROWS, kv_dtype=F8,
    )

    if not args.skip_timing:
        res["timing"] = {}
        C_t = min(args.context, 131072)
        T_t = 512
        NL, LB = C_t // (Q.RATIO * 2), C_t // (Q.BLOCK_SIZE * 2)
        nblk = LB + 97
        g = torch.Generator().manual_seed(909)
        lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32).to(dev)
        pos = torch.arange(C_t - T_t, C_t, dtype=torch.int64).view(1, T_t).to(dev)
        sh = torch.tensor([1], dtype=torch.int64).to(dev)
        sel = QUP.fitted_selection(T_t, C_t, 1, 2, NL, seed=11)
        gb = QUP.group_bias_ks(sel, pos.cpu(), torch.tensor([1]), 2).to(dev)
        q12 = (torch.randn(T_t, 12, Q.HEAD_DIM, generator=g) * 2.0).to(BF16).to(dev)
        for label, kdt in (("bf16", BF16), ("fp8", F8)):
            cache = Q.new_cache(nblk, 1, device=dev, dtype=kdt, comp_dtype=kdt)
            QS._fill_pools({k: cache[k] for k in ("k", "v")}, rt.compile, names=("k", "v"))
            fn_u = rt.compile(lambda q_, k_, v_, b_, p_, g_, s_: QUP.union_partials(
                q_, k_, v_, b_, p_, g_, s_, 2, QS.UNION_PD_KT, variant=QS.UNION_PD_VARIANT, oob=QS.UNION_PD_OOB,
            ))
            res["timing"][f"union_back_T{T_t}_C{C_t}_{label}"] = _bench_ms(
                rt, fn_u, (q12, cache["k"], cache["v"], lbt, pos, gb, sh),
            )
            del cache
    return res


def _run_host_kv(rt, dev, args, log) -> dict:
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as HK
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    res = {}
    for label, kv_dt, comp_dt, coded in (
        ("all_fp8_raw", F8, F8, False),
        ("all_fp8_coded", F8, F8, True),
        ("mixed_fp8kv_bf16comp", F8, BF16, False),
    ):
        log(f"[host_kv] running self_test ({label}, ssm=bf16)...")
        caches = [Q.new_cache(160, 1, device=dev, dtype=kv_dt, comp_dtype=comp_dt) for _ in range(4)]
        kv_pools = [c[k] for c in caches for k in HK.HOST_KV_KINDS_NORAW]
        sp = {
            "gdn_conv.L0": torch.zeros(8, 128, 3, dtype=F32, device=dev),
            "gdn_ssm.L0": torch.zeros(8, 12, 128, 128, dtype=BF16, device=dev),
            "ple_conv.L2": torch.zeros(8, 4, 64, dtype=BF16, device=dev),
        }
        bp = {k: torch.zeros_like(v) for k, v in sp.items()}
        unit_b = sum(p[0].numel() * p.element_size() for p in kv_pools)
        h = HK.HostKV(
            kv_pools, sp, bp, shard=0, shards=2, budget_bytes=unit_b * 256,
            device=dev, compile_fn=rt.compile, wait_fn=rt.wait, chunk=32, log=log, coded=coded,
        )
        st = HK.RestoreStager(h, lag=2, nbuf=3, mode="plane")
        try:
            r = h.self_test(list(range(1, 65)), (1, 2), None, fill_b=st.fill_now)
            if coded:
                r["codec"] = h.codec_self_test(list(range(1, 65)), (1, 2), fill_b=st.fill_now)
            res[label] = r
        finally:
            st.close()
            if h.codec is not None:
                h.codec.close()
            del caches, kv_pools, sp, bp
    return res


def _run_pd_export(rt, dev, args, log) -> dict:
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as HK, pd_export as PE, pd_wire as PW
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.service import pd_rank

    log("[pd_export] running device export / ExportPacker(copy_into) / import_record round-trip (kv=fp8, comp=fp8, ssm=bf16)...")

    def _make_shell(ring: int):
        cfg = SimpleNamespace(eos_token_id=7, ngram_size=3, gdn_num_k_heads=8, gdn_num_v_heads=16, gdn_k_dim=32, gdn_v_dim=32)
        ecfg = SimpleNamespace(tp=4, num_slots=8, num_blocks=32, kv_shards=2, snapshot_bank=0,
                               slots_per_request=1, ple_window=False, mtp_k=2)
        pools = {
            "qsa_cache.L3": Q.new_cache(32, 1, device=dev, dtype=F8, comp_dtype=F8, ring=ring),
            "qsa_cache.Lmtp": Q.new_cache(32, 1, device=dev, dtype=F8, comp_dtype=F8, ring=ring),
            "gdn_conv.L0": torch.zeros(8, 2 * 2 * 32 + 4 * 32, 3, dtype=F32, device=dev),
            "gdn_ssm.L0": torch.zeros(8, 4, 32, 32, dtype=BF16, device=dev),
            "ple_conv.L2": torch.zeros(8, 4, 32, dtype=BF16, device=dev),
        }
        return SimpleNamespace(
            ecfg=ecfg, cfg=cfg,
            state=SimpleNamespace(pools=pools, allocs=[Alloc(ecfg, cfg, 0)]),
            own=0, kv_shards=2, kv_shard=1, tp_rank=1, rank=1, world=4, n_groups=1,
            _h2d=lambda t: t.to(dev), launches=0,
        )

    pre = _make_shell(ring=4)
    dec = _make_shell(ring=8)
    geom = PW.geometry(pre)
    assert geom == PW.geometry(dec)

    # Populate prefill device pools with finite random patterns
    gen = torch.Generator().manual_seed(404)
    def _fill_dev(t):
        raw = torch.randint(0, 256, (t.numel() * t.element_size(),), dtype=torch.uint8, generator=gen)
        HK._sanitize_finite_u8(raw, t.dtype)
        t.copy_(raw.view(t.dtype).reshape(t.shape).to(dev))

    for k in ("qsa_cache.L3", "qsa_cache.Lmtp"):
        for sub_t in pre.state.pools[k].values():
            _fill_dev(sub_t)
    for k in ("gdn_conv.L0", "gdn_ssm.L0", "ple_conv.L2"):
        _fill_dev(pre.state.pools[k])

    c0, c1 = 0, 195
    sz = PW.record_nbytes(geom, c0, c1, tp_rank=1)
    alloc = pre.state.allocs[0]
    req = alloc.new_request(rid=7)
    alloc.ensure_blocks(req, c1)
    req.seq_len = c1
    req.tokens = list(range(c1))
    req.next_tok = 42
    req.drafts = [11]
    req.ngram_ctx = [1, 2]

    # Device compiled export_record -> pd_wire.pack -> unpack
    meta, arrays = PE.export_record(pre, req, c0, dict(session=None), compile_fn=rt.compile)
    errs = PW.check(meta, arrays, geom)
    if errs:
        raise RuntimeError(f"export_record schema errors: {errs}")
    buf = bytearray(sz)
    n = PW.pack(memoryview(buf), 0, sz, meta, arrays, geom)
    m2, a2 = PW.unpack(memoryview(buf), 0)
    assert n == sz and m2 == meta and PW.check(m2, a2, geom) == []

    # Device compiled ExportPacker(copy_into=True) -> bitwise match with pd_wire.pack
    buf_ep = bytearray(sz)
    b = PE.export_record_begin(pre, req, c0, dict(session=None), compile_fn=rt.compile)
    pk = PE.ExportPacker(pre, b, memoryview(buf_ep), 0, sz, geom, copy_into=True)
    assert pk.finish() == sz and buf_ep == buf

    # Device compiled import_record (ring 4 -> 8) -> verify bit-exact device pools
    r_dec = PE.import_record(dec, m2, a2, group=0, compile_fn=rt.compile, wait_fn=rt.wait)
    assert torch.equal(dec.state.pools["gdn_ssm.L0"][r_dec.slot].cpu().view(torch.uint8),
                       pre.state.pools["gdn_ssm.L0"][req.slot].cpu().view(torch.uint8))
    for k in ("qsa_cache.L3", "qsa_cache.Lmtp"):
        n_l = k.split(".L")[1]
        for row_i, j in enumerate(a2[f"kv.{n_l}.blocks"].tolist()):
            lb = r_dec.blocks[j] // dec.kv_shards
            for kind in ("k", "v", "comp"):
                assert torch.equal(dec.state.pools[k][kind][lb].cpu().view(torch.uint8),
                                   a2[f"kv.{n_l}.{kind}"][row_i].view(torch.uint8))

    # Also check pd_rank.synthetic_record
    io = type("IO", (), {"wire": PW, "geom": geom, "S": 2, "tp": 4})()
    smeta, sarr = pd_rank.synthetic_record(io, tp_rank=1, c0=c0, c1=c1, seed=77, rid=99)
    assert PW.check(smeta, sarr, geom) == []
    return dict(ok=True, record_nbytes=sz, arrays=len(arrays), copy_into_bitwise=True, import_bitwise=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", default=",".join(ALL_SECTIONS),
                    help=f"comma-separated sections from {ALL_SECTIONS}")
    ap.add_argument("--context", type=int, default=131072, choices=(65536, 131072, 262144),
                    help="max context bucket for QSA tests (default 131072)")
    ap.add_argument("--decode-rows", type=int, default=24, choices=(24, 48),
                    help="decode rows per KV head (24 = B8x3, 48 = B16x3)")
    ap.add_argument("--draws", type=int, default=8, help="decode attention random draws (default 8; engine uses 32)")
    ap.add_argument("--skip-timing", action="store_true", help="run accuracy/self-tests only, skip BF16 vs FP8 timing")
    ap.add_argument("--stall-s", type=int, default=1800, help="per-section stall watchdog timeout (s)")
    ap.add_argument("--dry-cpu", action="store_true", help="verify imports/args on CPU and exit 0")
    ap.add_argument("--out", default="", help="optional JSON summary output path")
    args = ap.parse_args(argv)

    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    for s in sections:
        if s not in ALL_SECTIONS:
            ap.error(f"unknown section {s!r}; expected subset of {ALL_SECTIONS}")

    if args.dry_cpu:
        print(json.dumps(dict(status="dry_cpu_ok", sections=sections, context=args.context,
                              decode_rows=args.decode_rows)))
        return 0

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    dev = rt.device(0)
    report = dict(status="pass", context=args.context, decode_rows=args.decode_rows,
                  cores=os.environ.get("NEURON_RT_VISIBLE_CORES", "unset"), results={})
    runners = {
        "gdn": _run_gdn,
        "qsa_decode": _run_qsa_decode,
        "qsa_prefill": _run_qsa_prefill,
        "host_kv": _run_host_kv,
        "pd_export": _run_pd_export,
    }
    t_all = time.perf_counter()
    for name in sections:
        faulthandler.dump_traceback_later(args.stall_s, exit=True)
        t0 = time.perf_counter()
        print(f"=== Track 1A validation section: {name} ===", flush=True)
        report["results"][name] = runners[name](rt, dev, args, print)
        report["results"][name]["wall_s"] = round(time.perf_counter() - t0, 2)
    faulthandler.cancel_dump_traceback_later()
    report["total_s"] = round(time.perf_counter() - t_all, 2)
    text = json.dumps(report, indent=2, default=str)
    print(text, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
