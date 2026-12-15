"""Standalone 1-core & 4-core (real `kv` collectives) Trainium2 `rt.device_bench` A/B + accuracy self-test
for decode QSA post-attention LSE merge + `sigmoid(gate)` + `o_proj` (`qsa_decode_back_nki.py`).

Measures on real Trainium2 silicon (default: TP4 `hl=6`, `kv_shards=2`, `H=2560`, pure BF16 `o_proj` = 7.86 MB):

1. 1-core mode (`--world 1`, default — compute + HBM DMA attribution without collectives):
   - `xla_post_rs`             XLA post-`rs` `div + bf16 + sigmoid(gate) + F.linear(o_proj)`
   - `xla_full_merge_1c`       XLA pre-`rs` (`amax+exp+mul+cat+permute`) + `xla_post_rs` (all XLA merge+output work)
   - `nki_div_gate_oproj`      fused NKI `qsa_dec_div_gate_oproj` (direct `w["o_proj"]`, 0 weight layout change)
   - `nki_div_gate_oproj_wt`   fused NKI `qsa_dec_div_gate_oproj_wt` (pre-transposed `o_proj_t`)
   - `nki_div_gate_flin`       NKI `qsa_dec_div_gate` + XLA `F.linear(y, o_proj)`
   - `nki_div_gate_matmul_wt`  NKI `qsa_dec_div_gate` + XLA `y @ o_proj_t`
   - `nki_rs_full_1c`          NKI `scale_pack_s2` + NKI `div_gate_oproj` (all 1-core compute of `rs_fused`)
   - `nki_pack_olm`            standalone NKI `qsa_dec_pack_olm_s2`
   - `nki_scale_pack`          standalone NKI `qsa_dec_scale_pack_s2`
   - `nki_merge_gate_oproj_ag1`    1-collective `ag1` fused LSE merge + gate + direct `o_proj`
   - `nki_merge_gate_oproj_wt_ag1` 1-collective `ag1` fused LSE merge + gate + `o_proj_t`
   - `nki_merge_gate_ag1_wt`       1-collective `ag1` NKI merge+gate + XLA `y @ o_proj_t`
   - `nki_merge_gate_oproj_a2a`    1-collective `a2a` fused LSE merge + gate + direct `o_proj`
   - `nki_merge_gate_oproj_wt_a2a` 1-collective `a2a` fused LSE merge + gate + `o_proj_t`
   - `nki_ag1_full_1c`         NKI `pack_olm_s2` + NKI `merge_gate_oproj_s2`
   - `nki_a2a_full_1c`         NKI `pack_olm_s2` + NKI `merge_gate_oproj_a2a_s2`
   - `oproj_xla_flin` / `oproj_xla_matmul_wt` / `oproj_nki_direct` / `oproj_nki_wt` (standalone `o_proj` breakdown)

2. 4-core / 2-core mode (`--world 4` or `--world 2` — end-to-end with REAL intra-chip `kv` collectives!):
   - `base_2coll_xla`          current `ag(m)` + XLA scale/pack + `rs(pack)` + XLA div/gate + `F.linear(o_proj)`
   - `rs_fused` / `rs_fused_wt` / `rs_gate_wt`
   - `ag1_fused` / `ag1_fused_wt` / `ag1_gate_wt`  (1x `ag(olm)`, kills `ag(m)` completely!)
   - `a2a_fused` / `a2a_fused_wt` / `a2a_gate_wt`  (1x `a2a(olm)`, kills `ag(m)` + half wire volume!)

Usage (1 core on Trainium2):
    NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 \\
      python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_decode_back \\
      --world 1 --rows 64,16,48,96

Usage (4 cores / 1 chip with real `kv` collectives, zero-skew chained timing `(T(2+16)-T(2))/16`):
    NEURON_RT_VISIBLE_CORES=0-3 NEURON_LOGICAL_NC_CONFIG=2 \\
      python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_decode_back \\
      --world 4 --rows 64,16,48,96 --chain 16

CPU dry-run rehearsal (`nki.simulate`):
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-dec-proj /home/ec2-user/sim/.venv/bin/python \\
      -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_decode_back \\
      --dry-cpu --rows 16,64
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import traceback
from pathlib import Path

os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_back as DB
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

EFF_LAYERS_PER_STEP = 13.7  # ~12 QSA layers + MTP draft layers per decode step


def _install_sim_kernels():
    import ml_dtypes
    import nki
    import numpy as np

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_back_nki as DBK

    def to_np(t: torch.Tensor):
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.numpy()

    def from_np(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(a))

    class Sim:
        def __init__(self, fn):
            self.sim = nki.simulate(nki.jit(fn))

        def __getitem__(self, grid):
            def call(*args):
                out = self.sim[grid](*[to_np(a) for a in args])
                return tuple(from_np(o) for o in out) if isinstance(out, (tuple, list)) else from_np(out)
            return call

    DB._KERNELS = {name: Sim(getattr(DBK, name)) for name in DB.ENTRIES}


def _time_1c(rt, fn, args, iters: int, warm: int, dry: bool) -> dict:
    if dry:
        for _ in range(min(warm, 1)):
            fn(*args)
        t0 = time.perf_counter()
        n = min(iters, 2)
        for _ in range(n):
            fn(*args)
        us = (time.perf_counter() - t0) * 1e6 / n
        return {"median_us": round(us, 2), "p90_us": round(us, 2), "launches": 0, "dry": True}
    res = rt.device_bench(fn, *args, iters=iters, warm=warm)
    launches = list(res["neffs"].values())
    return {
        "median_us": round(res["total_median_ms"] * 1e3, 2),
        "p90_us": round(res["p90_ms"] * 1e3, 2),
        "launches": len(launches),
        "per_launch_us": [round(x["median_ms"] * 1e3, 2) for x in launches],
    }


def _run_1core(args) -> dict:
    os.chdir(tempfile.mkdtemp(prefix="bench_qsa_dec_back_1c_"))
    row_list = [int(s) for s in args.rows.split(",") if s.strip()]
    hl = Q.NUM_HEADS // args.tp
    H = 2 * hl
    D = Q.HEAD_DIM
    E = DB.E_PACK
    hidden = 2560
    SH.configure(2, sink=True)

    if args.dry_cpu:
        _install_sim_kernels()
        rt = None
        dev = torch.device("cpu")
        cc = lambda f: f
    else:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        dev = rt.device(0)
        cc = rt.compile

    print(f"=== 1-Core Accuracy Self-Test (TP{args.tp}: hl={hl}, kv_shards=2, H={hidden}, v_scale={args.v_scale}) ===",
          flush=True)
    acc_results = []
    for r in row_list[:2]:
        st = DB.back_self_test(dev, rows=r, hl=hl, hidden=hidden, v_scale=args.v_scale,
                               shards=(0, 1), compile_fn=cc, log=print)
        acc_results.append(st)

    print(f"\n=== 1-Core Decode QSA Post-Attention + o_proj A/B (TP{args.tp}: hl={hl}, o_proj={hidden}x{hl*D} = "
          f"{hidden*hl*D*2/1e6:.2f} MB) ===", flush=True)
    all_timings = {}
    vs = float(args.v_scale)
    shard = int(args.shard)

    for rows in row_list:
        m0, l0, o0, m1, l1, o1, gate, o_w = DB.make_test_partials(rows, hl, hidden, seed=2000 + rows)
        o_w_t = o_w.t().contiguous()
        st0 = torch.stack([m0.reshape(-1), l0.reshape(-1)], dim=0)
        st1 = torch.stack([m1.reshape(-1), l1.reshape(-1)], dim=0)
        m_all = torch.cat([m0, m1], dim=0)
        M = m_all.view(2, rows, H).amax(dim=0)
        sc0 = torch.exp(m0 - M)
        sc1 = torch.exp(m1 - M)
        pk0 = torch.cat([o0 * sc0[..., None], (l0 * sc0)[..., None], torch.zeros_like(o0[..., :7])], dim=-1)
        pk0 = pk0.view(rows, 2, hl, E).permute(1, 0, 2, 3).contiguous().view(2 * rows, hl, E)
        pk1 = torch.cat([o1 * sc1[..., None], (l1 * sc1)[..., None], torch.zeros_like(o1[..., :7])], dim=-1)
        pk1 = pk1.view(rows, 2, hl, E).permute(1, 0, 2, 3).contiguous().view(2 * rows, hl, E)
        r_c = (pk0 + pk1)[shard * rows:(shard + 1) * rows].contiguous()
        olm0 = torch.cat([o0.view(rows, 2, hl, D), l0.view(rows, 2, hl, 1), m0.view(rows, 2, hl, 1),
                          torch.zeros(rows, 2, hl, 6)], dim=-1).permute(1, 0, 2, 3).contiguous()
        olm1 = torch.cat([o1.view(rows, 2, hl, D), l1.view(rows, 2, hl, 1), m1.view(rows, 2, hl, 1),
                          torch.zeros(rows, 2, hl, 6)], dim=-1).permute(1, 0, 2, 3).contiguous()
        olm_all_c = torch.cat([olm0, olm1], dim=0).contiguous()
        olm_mine_c = torch.stack([olm0[shard], olm1[shard]], dim=0).contiguous()
        y_ref, _ = DB._ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gate, o_w, shard, v_scale=vs)

        m0_d, l0_d, o0_d, st0_d = m0.to(dev), l0.to(dev), o0.to(dev), st0.to(dev)
        m_all_d = m_all.to(dev)
        r_d = r_c.to(dev)
        gate_d = gate.to(dev)
        ow_d = o_w.to(dev)
        owt_d = o_w_t.to(dev)
        olm_all_d = olm_all_c.to(dev)
        olm_mine_d = olm_mine_c.to(dev)
        sh_d = torch.tensor([shard], dtype=torch.int64, device=dev)
        y_d = y_ref.to(dev)

        def fn_xla_post_rs(r_, g_, w_):
            out_ = r_[..., :D] / r_[..., D:D + 1].clamp_min(1e-30)
            if vs != 1.0:
                out_ = out_ * vs
            return Q.qsa_output(out_.to(g_.dtype), g_, w_)

        def fn_xla_full_1c(ma_, m_, l_, o_, r_, g_, w_):
            M_ = ma_.view(2, rows, H).amax(dim=0)
            sc_ = torch.exp(m_ - M_)
            pk_ = torch.cat([o_ * sc_[..., None], (l_ * sc_)[..., None], torch.zeros_like(o_[..., :7])], dim=-1)
            pk_ = pk_.view(rows, 2, hl, E).permute(1, 0, 2, 3).contiguous().view(2 * rows, hl, E)
            out_ = r_[..., :D] / r_[..., D:D + 1].clamp_min(1e-30)
            if vs != 1.0:
                out_ = out_ * vs
            y_ = Q.qsa_output(out_.to(g_.dtype), g_, w_)
            return y_, pk_[:1, :1, :1]

        def fn_nki_div_gate_oproj(r_, g_, w_):
            return DB.div_gate_oproj(r_, g_, w_, v_scale=vs, wt=False)

        def fn_nki_div_gate_oproj_wt(r_, g_, wt_):
            return DB.div_gate_oproj(r_, g_, wt_, v_scale=vs, wt=True)

        def fn_nki_div_gate_flin(r_, g_, w_):
            return F.linear(DB.div_gate(r_, g_, v_scale=vs), w_)

        def fn_nki_div_gate_matmul_wt(r_, g_, wt_):
            return torch.matmul(DB.div_gate(r_, g_, v_scale=vs), wt_)

        def fn_nki_rs_full_1c(ma_, m_, l_, o_, r_, g_, w_):
            pk_ = DB.scale_pack_s2(ma_, m_, l_, o_)
            y_ = DB.div_gate_oproj(r_, g_, w_, v_scale=vs, wt=False)
            return y_, pk_[:1, :1, :1]

        def fn_nki_pack_olm(o_, st_):
            return DB.pack_olm_s2(o_, st_)

        def fn_nki_scale_pack(ma_, m_, l_, o_):
            return DB.scale_pack_s2(ma_, m_, l_, o_)

        def fn_nki_mgo_ag1(oa_, g_, w_, s_):
            return DB.merge_gate_oproj_s2(oa_, g_, w_, s_, v_scale=vs, wt=False, a2a=False)

        def fn_nki_mgowt_ag1(oa_, g_, wt_, s_):
            return DB.merge_gate_oproj_s2(oa_, g_, wt_, s_, v_scale=vs, wt=True, a2a=False)

        def fn_nki_mg_ag1_wt(oa_, g_, wt_, s_):
            return torch.matmul(DB.merge_gate_s2(oa_, g_, s_, v_scale=vs, a2a=False), wt_)

        def fn_nki_mgo_a2a(om_, g_, w_):
            return DB.merge_gate_oproj_s2(om_, g_, w_, None, v_scale=vs, wt=False, a2a=True)

        def fn_nki_mgowt_a2a(om_, g_, wt_):
            return DB.merge_gate_oproj_s2(om_, g_, wt_, None, v_scale=vs, wt=True, a2a=True)

        def fn_nki_ag1_full_1c(o_, st_, oa_, g_, w_, s_):
            pk_ = DB.pack_olm_s2(o_, st_)
            y_ = DB.merge_gate_oproj_s2(oa_, g_, w_, s_, v_scale=vs, wt=False, a2a=False)
            return y_, pk_[:1, :1, :1, :1]

        def fn_nki_a2a_full_1c(o_, st_, om_, g_, w_):
            pk_ = DB.pack_olm_s2(o_, st_)
            y_ = DB.merge_gate_oproj_s2(om_, g_, w_, None, v_scale=vs, wt=False, a2a=True)
            return y_, pk_[:1, :1, :1, :1]

        def fn_oproj_flin(y_, w_):
            return F.linear(y_, w_)

        def fn_oproj_matmul_wt(y_, wt_):
            return torch.matmul(y_, wt_)

        def fn_oproj_nki(y_, w_):
            return DB.oproj_nki(y_, w_, wt=False)

        def fn_oproj_nki_wt(y_, wt_):
            return DB.oproj_nki(y_, wt_, wt=True)

        cases = [
            ("xla_post_rs", fn_xla_post_rs, (r_d, gate_d, ow_d)),
            ("xla_full_merge_1c", fn_xla_full_1c, (m_all_d, m0_d, l0_d, o0_d, r_d, gate_d, ow_d)),
            ("nki_div_gate_oproj", fn_nki_div_gate_oproj, (r_d, gate_d, ow_d)),
            ("nki_div_gate_oproj_wt", fn_nki_div_gate_oproj_wt, (r_d, gate_d, owt_d)),
            ("nki_div_gate_flin", fn_nki_div_gate_flin, (r_d, gate_d, ow_d)),
            ("nki_div_gate_matmul_wt", fn_nki_div_gate_matmul_wt, (r_d, gate_d, owt_d)),
            ("nki_rs_full_1c", fn_nki_rs_full_1c, (m_all_d, m0_d, l0_d, o0_d, r_d, gate_d, ow_d)),
            ("nki_pack_olm", fn_nki_pack_olm, (o0_d, st0_d)),
            ("nki_scale_pack", fn_nki_scale_pack, (m_all_d, m0_d, l0_d, o0_d)),
            ("nki_merge_gate_oproj_ag1", fn_nki_mgo_ag1, (olm_all_d, gate_d, ow_d, sh_d)),
            ("nki_merge_gate_oproj_wt_ag1", fn_nki_mgowt_ag1, (olm_all_d, gate_d, owt_d, sh_d)),
            ("nki_merge_gate_ag1_wt", fn_nki_mg_ag1_wt, (olm_all_d, gate_d, owt_d, sh_d)),
            ("nki_merge_gate_oproj_a2a", fn_nki_mgo_a2a, (olm_mine_d, gate_d, ow_d)),
            ("nki_merge_gate_oproj_wt_a2a", fn_nki_mgowt_a2a, (olm_mine_d, gate_d, owt_d)),
            ("nki_ag1_full_1c", fn_nki_ag1_full_1c, (o0_d, st0_d, olm_all_d, gate_d, ow_d, sh_d)),
            ("nki_a2a_full_1c", fn_nki_a2a_full_1c, (o0_d, st0_d, olm_mine_d, gate_d, ow_d)),
            ("oproj_xla_flin", fn_oproj_flin, (y_d, ow_d)),
            ("oproj_xla_matmul_wt", fn_oproj_matmul_wt, (y_d, owt_d)),
            ("oproj_nki_direct", fn_oproj_nki, (y_d, ow_d)),
            ("oproj_nki_wt", fn_oproj_nki_wt, (y_d, owt_d)),
        ]

        row_res = {}
        print(f"\n--- R={rows} (hl={hl}, K={hl*D}, N={hidden}) ---", flush=True)
        print(f"  {'Variant':28s} | {'Median us':>9s} | {'p90 us':>8s} | {'vs post':>8s} | {'vs full':>8s} | {'13.7L ms':>8s} | lnch",
              flush=True)
        print("  " + "-" * 90, flush=True)
        post_us = full_us = None
        for name, fn, fn_args in cases:
            if args.dry_cpu and name in ("nki_div_gate_oproj_wt", "nki_merge_gate_oproj_wt_ag1",
                                         "nki_merge_gate_oproj_wt_a2a", "nki_rs_full_1c",
                                         "nki_ag1_full_1c", "nki_a2a_full_1c", "oproj_nki_wt"):
                continue
            r_t = _time_1c(rt, cc(fn), fn_args, args.iters, args.warm, args.dry_cpu)
            row_res[name] = r_t
            us = r_t["median_us"]
            if name == "xla_post_rs":
                post_us = us
            elif name == "xla_full_merge_1c":
                full_us = us
            dp = f"{us - post_us:+7.1f}" if post_us is not None else "      -"
            df = f"{us - full_us:+7.1f}" if full_us is not None else "      -"
            step_ms = us * EFF_LAYERS_PER_STEP / 1e3
            print(f"  {name:28s} | {us:9.2f} | {r_t['p90_us']:8.2f} | {dp:>8s} | {df:>8s} | {step_ms:8.2f} | {r_t['launches']}",
                  flush=True)
        all_timings[f"R{rows}"] = row_res

    return {"mode": "1core", "config": vars(args), "accuracy": acc_results, "timings": all_timings}


# --------------------------------------------------------------------------------------------- Multi-core collective A/B
def _rank_worker(rank: int, world: int, a):
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip.common import Beat, fresh_tmp
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import make_kv_groups
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier

    beat = Beat(a.hb_dir, rank)
    beat("init")
    os.chdir(fresh_tmp(f"bench_qsa_dec_back_r{rank}_"))
    SH.configure(2, sink=True)
    shard = rank % 2
    dev = rt.device(0)
    kv_grp = make_kv_groups(world, 2, rank)
    prog.set_groups(dist.group.WORLD, dist.group.WORLD, kv_grp)
    ag_kv = prog._ag_kv
    rs_kv = prog._rs_kv

    def a2a_kv(x):
        return prog._all_to_all(x, "kv")

    row_list = [int(s) for s in a.rows.split(",") if s.strip()]
    hl = Q.NUM_HEADS // a.tp
    hidden = 2560
    vs = float(a.v_scale)
    out_path = Path(a.out_dir) / f"rank{rank}.json"
    record = {"rank": rank, "shard": shard, "world": world, "rows": {}, "errors": []}

    try:
        modes_to_bench = [
            "rs_fused", "rs_fused_wt", "rs_gate_wt",
            "ag1_fused", "ag1_fused_wt", "ag1_gate_wt",
        ]
        if not a.no_a2a:
            modes_to_bench += ["a2a_fused", "a2a_fused_wt", "a2a_gate_wt"]

        for rows in row_list:
            beat(f"R={rows} build")
            m0, l0, o0, m1, l1, o1, gate0, ow0 = DB.make_test_partials(rows, hl, hidden, seed=3000 + rows)
            _, _, _, _, _, _, gate1, ow1 = DB.make_test_partials(rows, hl, hidden, seed=3001 + rows)
            m_c, l_c, o_c = (m0, l0, o0) if shard == 0 else (m1, l1, o1)
            gate_c, ow_c = (gate0, ow0) if shard == 0 else (gate1, ow1)
            owt_c = ow_c.t().contiguous()
            st_c = torch.stack([m_c.reshape(-1), l_c.reshape(-1)], dim=0)
            _, out_cpu_ref = DB._ref_merge_gate_output(m0, l0, o0, m1, l1, o1, gate_c, ow_c, shard, v_scale=vs)
            _, out_fp64 = DB._ref_merge_gate_output_fp64(m0, l0, o0, m1, l1, o1, gate_c, ow_c, shard, v_scale=vs)

            def rel_err(a_t, b_t):
                return float((a_t.double() - b_t.double()).norm() / b_t.double().norm().clamp_min(1e-30))

            m_d, l_d, o_d, st_d = m_c.to(dev), l_c.to(dev), o_c.to(dev), st_c.to(dev)
            gate_d, ow_d, owt_d = gate_c.to(dev), ow_c.to(dev), owt_c.to(dev)
            sh_d = torch.tensor([shard], dtype=torch.int64, device=dev)

            def _step_base(m_, l_, o_, st_, g_, w_, wt_, s_):
                attn_ = SH._merge(m_, l_, o_, ag_kv, rs_kv)
                if vs != 1.0:
                    attn_ = attn_ * vs
                return Q.qsa_output(attn_.to(g_.dtype), g_, w_)

            def _make_step_fn(m_str: str):
                if m_str == "base_2coll_xla":
                    return _step_base

                def step(m_, l_, o_, st_, g_, w_, wt_, s_):
                    return DB.merge_gate_output(
                        m_, l_, o_, g_, w_, s_, ag=ag_kv, rs=rs_kv, a2a=a2a_kv,
                        stats=st_, v_scale=vs, o_w_t=wt_, kv_shards=2, mode_str=m_str,
                    )
                return step

            def _make_chained_fn(m_str: str, n_rep: int, _rows: int = rows):
                step = _make_step_fn(m_str)

                def fn(m_, l_, o_, st_, g_, w_, wt_, s_):
                    cur_m, cur_st = m_, st_
                    y_ = None
                    for it in range(n_rep):
                        y_ = step(cur_m, l_, o_, cur_st, g_, w_, wt_, s_)
                        if it + 1 < n_rep:
                            # 1-element runtime exact-zero dependency (3-6 KB add): blocks XLA CSE/DCE/reordering
                            # across iterations while keeping all values bit-exact and zero collective outputs live (B05).
                            z = (y_[:1, :1].float().abs() > 3.0e38).to(torch.float32)
                            cur_m = m_ + z
                            cur_st = st_ + z
                    return y_

                fn.__name__ = fn.__qualname__ = f"bench_dback_{m_str}_r{_rows}_c{n_rep}"
                return fn

            fn_args = (m_d, l_d, o_d, st_d, gate_d, ow_d, owt_d, sh_d)
            chain_k = int(a.chain)
            chain_lo = int(a.chain_lo) if chain_k > 1 else 0
            chain_hi = chain_lo + chain_k if chain_k > 1 else 1
            all_names = ["base_2coll_xla"] + modes_to_bench

            arms_hi = [(nm, rt.compile(_make_chained_fn(nm, chain_hi))) for nm in all_names]
            arms_lo = [(nm, rt.compile(_make_chained_fn(nm, chain_lo))) for nm in all_names] if chain_lo > 0 else None
            acc_arms = arms_lo if arms_lo is not None else arms_hi

            # 1. Exact cross-rank accuracy verification vs `base_2coll_xla`, CPU BF16 ref, and FP64 golden
            beat(f"R={rows} acc")
            barrier()
            y_base = acc_arms[0][1](*fn_args).cpu()
            acc = {
                "base_2coll_xla": {
                    "vs_xla": 0.0,
                    "vs_cpu": round(rel_err(y_base, out_cpu_ref), 6),
                    "vs_fp64": round(rel_err(y_base, out_fp64), 6),
                    "cpu_vs_fp64": round(rel_err(out_cpu_ref, out_fp64), 6),
                    "finite": bool(torch.isfinite(y_base).all()),
                    "empty_zero": True if rows < 4 else (float(y_base[3].abs().max()) == 0.0),
                },
            }
            for name, cfn in acc_arms[1:]:
                barrier()
                y_got = cfn(*fn_args).cpu()
                r_xla = rel_err(y_got, y_base)
                r_cpu = rel_err(y_got, out_cpu_ref)
                r_f64 = rel_err(y_got, out_fp64)
                finite = bool(torch.isfinite(y_got).all())
                empty_zero = True if rows < 4 else (float(y_got[3].abs().max()) == 0.0)
                acc[name] = {
                    "vs_xla": round(r_xla, 6), "vs_cpu": round(r_cpu, 6), "vs_fp64": round(r_f64, 6),
                    "finite": finite, "empty_zero": empty_zero,
                }
                if not (finite and empty_zero and r_xla <= 5e-3 and r_cpu <= 5e-3):
                    raise RuntimeError(f"[r{rank}] R={rows} {name} FAILED acc: {acc[name]}")

            # 2. Zero-skew device timing: NO per-iteration Gloo barrier inside `rt.device_bench` (the hardware
            #    ICI collectives synchronize all ranks on every iteration; chain_hi - chain_lo cancels NEFF entry
            #    skew and fixed B13 cc_exec_barrier overhead).
            def _bench_one(label: str, cfn):
                barrier()
                res = rt.device_bench(cfn, *fn_args, iters=a.iters, warm=a.warm,
                                      prof_dir=fresh_tmp(f"nprof_dback_r{rank}_{label}_"))
                barrier()
                launches = list(res["neffs"].values())
                min_us = round(sum(x["min_ms"] for x in launches) * 1e3, 2) if launches else round(
                    res["total_median_ms"] * 1e3, 2)
                return {
                    "median_us": round(res["total_median_ms"] * 1e3, 2),
                    "min_us": min_us,
                    "p90_us": round(res["p90_ms"] * 1e3, 2),
                    "launches": len(launches),
                }

            timings = {}
            lo_map = dict(arms_lo) if arms_lo is not None else {}
            for name, cfn_hi in arms_hi:
                beat(f"R={rows} bench {name} (c={chain_lo}->{chain_hi})")
                t_hi = _bench_one(f"{name}_c{chain_hi}", cfn_hi)
                if chain_lo > 0:
                    t_lo = _bench_one(f"{name}_c{chain_lo}", lo_map[name])
                    per_med = (t_hi["median_us"] - t_lo["median_us"]) / chain_k
                    per_min = (t_hi["min_us"] - t_lo["min_us"]) / chain_k
                    per_p90 = (t_hi["p90_us"] - t_lo["p90_us"]) / chain_k
                    timings[name] = {
                        "median_us": round(per_med, 2),
                        "min_us": round(per_min, 2),
                        "p90_us": round(per_p90, 2),
                        "amort_us": round(t_hi["median_us"] / chain_hi, 2),
                        "lo_us": t_lo["median_us"],
                        "hi_us": t_hi["median_us"],
                        "chain_lo": chain_lo,
                        "chain_hi": chain_hi,
                        "launches": t_hi["launches"],
                    }
                else:
                    timings[name] = {
                        "median_us": round(t_hi["median_us"] / chain_hi, 2),
                        "min_us": round(t_hi["min_us"] / chain_hi, 2),
                        "p90_us": round(t_hi["p90_us"] / chain_hi, 2),
                        "amort_us": round(t_hi["median_us"] / chain_hi, 2),
                        "hi_us": t_hi["median_us"],
                        "chain_lo": 0,
                        "chain_hi": chain_hi,
                        "launches": t_hi["launches"],
                    }

            record["rows"][f"R{rows}"] = {"accuracy": acc, "timings": timings}
            out_path.write_text(json.dumps(record, indent=2, default=str))

            if rank == 0:
                base_us = timings["base_2coll_xla"]["median_us"]
                b_acc = acc["base_2coll_xla"]
                c_tag = f"delta(c={chain_hi}-{chain_lo})/{chain_k}" if chain_lo > 0 else f"c={chain_hi}"
                print(f"\n=== {world}-Core Real-Collective A/B R={rows} (hl={hl}, kv_shards=2, {c_tag}) ===", flush=True)
                print(f"  Ref accuracy: cpu_bf16_vs_fp64={b_acc['cpu_vs_fp64']:.2e} | "
                      f"xla_vs_cpu={b_acc['vs_cpu']:.2e} | xla_vs_fp64={b_acc['vs_fp64']:.2e}", flush=True)
                print(f"  {'Variant':18s} | {'Med us':>8s} | {'Min us':>8s} | {'Amort':>7s} | {'vs base':>8s} | "
                      f"{'13.7L ms':>8s} | {'vs_xla':>8s} | {'vs_cpu':>8s} | {'vs_f64':>8s}", flush=True)
                print("  " + "-" * 102, flush=True)
                for name in all_names:
                    t = timings[name]
                    a_r = acc[name]
                    us = t["median_us"]
                    delta = f"{us - base_us:+7.1f}" if name != "base_2coll_xla" else "      -"
                    print(f"  {name:18s} | {us:8.2f} | {t['min_us']:8.2f} | {t['amort_us']:7.2f} | {delta:>8s} | "
                          f"{us * EFF_LAYERS_PER_STEP / 1e3:8.2f} | {a_r['vs_xla']:8.2e} | "
                          f"{a_r['vs_cpu']:8.2e} | {a_r['vs_fp64']:8.2e}", flush=True)
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"{type(exc).__name__}: {str(exc)[:2000]}")
        out_path.write_text(json.dumps(record, indent=2, default=str))
        traceback.print_exc()
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=1, help="1 = 1-core compute A/B; 2 or 4 = real kv collective A/B")
    ap.add_argument("--rows", default="64,16,48,96", help="Comma-separated decode row counts R")
    ap.add_argument("--tp", type=int, default=4, help="Attention TP (4 -> hl=6, 2 -> hl=12)")
    ap.add_argument("--shard", type=int, default=1, help="Shard index for 1-core mode")
    ap.add_argument("--v-scale", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--chain", type=int, default=16,
                    help="Multi-core chained iterations per NEFF (delta = (T(chain_lo+chain)-T(chain_lo))/chain; 1=off)")
    ap.add_argument("--chain-lo", type=int, default=2,
                    help="Baseline chain length subtracted from chain_lo+chain (0 = divide T(chain)/chain directly)")
    ap.add_argument("--no-a2a", action="store_true", help="Skip a2a variants in multi-core mode")
    ap.add_argument("--dry-cpu", action="store_true")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    if args.world == 1 or args.dry_cpu:
        summary = _run_1core(args)
        if args.out:
            Path(args.out).write_text(json.dumps(summary, indent=2, default=str))
            print(f"\nWrote summary to {args.out}", flush=True)
        return

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip.common import fresh_tmp, job_cores, spawn_watched

    assert args.world in (2, 4), f"--world must be 1, 2, or 4, got {args.world}"
    cores = job_cores(args.world)
    tmp_dir = Path(fresh_tmp("bench_qsa_dec_back_mc_"))
    args.hb_dir = str(tmp_dir / "hb")
    args.out_dir = str(tmp_dir / "out")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    rc = spawn_watched(_rank_worker, cores, args, Path(args.hb_dir), stall_s=300.0, label="bench_qsa_decode_back")
    if rc != 0:
        raise SystemExit(rc)
    if args.out:
        ranks = [json.loads((Path(args.out_dir) / f"rank{r}.json").read_text()) for r in range(args.world)]
        Path(args.out).write_text(json.dumps({"mode": f"{args.world}core", "ranks": ranks}, indent=2))
        print(f"\nWrote summary to {args.out}", flush=True)


if __name__ == "__main__":
    main()
