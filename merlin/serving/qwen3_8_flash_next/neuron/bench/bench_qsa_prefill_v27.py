"""4-core (1-chip, TP4, kv_shards=2) Trainium2 silicon A/B microbenchmark + S1 self-test for QSA Prefill V2.7.

Compares current served V2.6 (`qsa_prefill_v2`: `j506` baseline) against Clean-Slate V2.7 (`qsa_prefill_v27`):
  - `C = 16384`: fast `qsa_pf_sel_to_gb_s2` + single-launch `qsa_pf_masked_chunk_s2` + fused `a2a`/`ag1` merge+gate
  - `C >= 32768` (`65k / 131k / 262k`): single-pass `TR = 32` fused `K_PREP_PLAN_V27` + 3-head-quad `K_ATTN_V27` +
    fused `a2a`/`ag1` merge+gate (plus optional `o_proj_t` matmul arm)
  - Front: `K_SA_V27` (dynamic power-of-2 `n_topk`, double-buffered FP8 cast + `vec` evicts, tie-skip radix-4) +
    optional single-GEMM `fused_idx_gemm` arm!

Evaluates BOTH:
  - `fitted`: exact `UP.fitted_selection` (100% apples-to-apples vs `j368` `bench_qsa_prefill_v2.py`!)
  - `smooth`: smooth sliding-cluster AgentX selection matching real `j94` `U_TR ~= 256 * TR^0.60` (`U_10 ~= 1010`,
    `U_32 ~= 2050`, without `UP.fitted_selection`'s artificial independent random pool reset every 10 rows!)

Device run (1 chip / 4 cores, real "kv" + "tp" collectives, FP8 KV/comp, NRT system_profile):
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_v27 \
        --fp8-kv --pad-last-window --selection-mode both \
        --cases 16384:16384,65536:40960,131072:81920,262144:81920,262144:200704,262144:262144

CPU dry-run rehearsal (no Trainium hardware required, runs real V2.6 & V2.7 NKI kernels via CPU ISA verifier):
    OMP_NUM_THREADS=2 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_v27 \
        --dry-cpu --fp8-kv --pad-last-window --selection-mode both
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
import traceback
from pathlib import Path

# SDK 2.33 B09: never enable DGE notifications during device timing
os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)

from .bench_qsa_prefill_v2 import (
    QSA_LAYERS,
    QSA_LAYERS_MTP,
    block_table_for,
    build_clustered_back_inputs,
    build_positions_and_seq_end,
    check_back_parity,
    make_pool_and_tables,
    parse_cases,
    rank_weights,
)
from .probe_2chip.common import env_meta, fresh_tmp, job_cores, main_guard, out_dir, spawn_watched

T_DEFAULT = 2048
W_DEFAULT = 512
HL, D = 6, 256
DEFAULT_CASES = (
    "16384:16384,65536:40960,131072:81920,"
    "262144:81920,262144:200704,262144:262144"
)
DEFAULT_BREAKDOWN_CASES = "16384:16384,262144:81920,262144:262144"
DRY_CPU_CASES = "16384:16384,65536:40960,262144:81920"


# --------------------------------------------------------------------------------------------- Smooth-Clustered Selection
def build_smooth_back_inputs(C: int, served_ctx: int, shard: int, rank: int, T: int, Tw: int,
                             pad_last_window: bool = False) -> dict:
    """Build smooth sliding-cluster AgentX selection matching real `j94` `U_TR ~= 256 * TR^0.60` (`U_10 ~= 1010`,
    `U_32 ~= 2050`, smooth token-to-token overlap without artificial 10-row pool resets!)."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27

    W = T // Tw
    NL = C // (Q.RATIO * 2)  # kv_shards = 2
    positions, seq_end = build_positions_and_seq_end(C, served_ctx, T, Tw, pad_last_window=pad_last_window)
    pos_w = positions.view(W, Tw)
    sel_gid = torch.full((T, V27.TOPK), V27.INVALID_GID, dtype=torch.int32)

    lg_idx = torch.arange(NL, dtype=torch.int64)
    g0 = lg_idx + (lg_idx & ~7)
    g1 = lg_idx + (lg_idx & ~7) + 8

    for w in range(W):
        gen = torch.Generator().manual_seed(2701 + 53 * w + C // 1024)
        # Shared attention-sink groups (32/shard) + smooth random-walk permutation of visible groups!
        max_p = int(pos_w[w, -1].item())
        n_vis0 = int((((4 * g0 + 3) <= max_p).sum()).item())
        n_vis1 = int((((4 * g1 + 3) <= max_p).sum()).item())
        perm0 = torch.randperm(max(1, n_vis0), generator=gen)
        perm1 = torch.randperm(max(1, n_vis1), generator=gen)
        # Sliding window of 184 groups advancing smoothly by ~58 groups/row + 32 shared sink + 40 recent groups!
        # Yields U_10 ~= 920-1080 and U_32 ~= 1950-2200 (matching real j94 scaling law U_TR = 256 * TR^0.60!)
        step = max(24, min(68, int(round(52 * (served_ctx / 81920.0) ** 0.18))))
        for i in range(Tw):
            p = int(pos_w[w, i].item())
            v0 = int((((4 * g0 + 3) <= p).sum()).item())
            v1 = int((((4 * g1 + 3) <= p).sum()).item())

            def _pick(v_n, perm, g_tab):
                if v_n <= 256:
                    return g_tab[:v_n]
                sink = perm[:32]
                recent = torch.arange(max(0, v_n - 40), v_n, dtype=torch.int64)
                off = (i * step) % max(1, v_n - 256)
                pool = perm[off:off + 240]
                cand = torch.cat([sink, recent, pool], dim=0)
                cand = cand[cand < v_n]
                uniq = torch.unique(cand, sorted=False)[:256]
                return g_tab[uniq]

            s0 = _pick(v0, perm0, g0)
            s1 = _pick(v1, perm1, g1)
            gids = torch.cat([s0, s1], dim=0).to(torch.int32)
            sel_gid[w * Tw + i, :gids.numel()] = gids

    g = torch.Generator().manual_seed(9000 + rank)
    q = (torch.randn(T, HL, D, generator=g) * 1.5).to(torch.bfloat16)
    gate = torch.randn(T, HL, D, generator=g).to(torch.bfloat16)

    gb_m = (V27.sel_to_gb_v27_ref(sel_gid, torch.zeros((W, NL // 8), dtype=torch.int32),
                                  positions.view(T, 1), seq_end.view(W, 1), shard) == 0)
    u10, u32 = [], []
    for w in range(W):
        for t0 in range(0, Tw, 10):
            u10.append(int(gb_m[w * Tw + t0:w * Tw + min(Tw, t0 + 10)].any(0).sum().item()))
        for t0 in range(0, Tw, 32):
            u32.append(int(gb_m[w * Tw + t0:w * Tw + min(Tw, t0 + 32)].any(0).sum().item()))
    return dict(
        q=q, gate=gate, sel_gid=sel_gid.unsqueeze(0).contiguous(),
        positions=positions, seq_end=seq_end, NL=NL,
        u10_mean=round(sum(u10) / max(1, len(u10)), 1),
        u32_mean=round(sum(u32) / max(1, len(u32)), 1),
        u32_max=max(u32) if u32 else 0,
    )


def _compute_u32_stats(sel_gid_3d, positions, seq_end, shard: int, NL: int, Tw: int) -> tuple[float, int]:
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27

    T = positions.shape[0]
    W = T // Tw
    gb_m = (V27.sel_to_gb_v27_ref(sel_gid_3d.reshape(T, V27.TOPK), torch.zeros((W, NL // 8), dtype=torch.int32),
                                  positions.view(T, 1), seq_end.view(W, 1), shard) == 0)
    u32 = []
    for w in range(W):
        for t0 in range(0, Tw, 32):
            u32.append(int(gb_m[w * Tw + t0:w * Tw + min(Tw, t0 + 32)].any(0).sum().item()))
    return round(sum(u32) / max(1, len(u32)), 1), (max(u32) if u32 else 0)


def check_front_v27_parity(q_ref, gate_ref, sel_ref, q_got, gate_got, sel_got, positions, seq_end,
                           exact_sel: bool = True) -> dict:
    """Compare Front V2.7 (`sel_gid [1, T, 512]`) vs Front V2.6 (`sel_gid [1, T, 512]`)."""
    import torch

    T = positions.shape[0]
    W = seq_end.shape[0]
    Tw = T // W
    real = positions.cpu() < seq_end.cpu().repeat_interleave(Tw)
    qf_r, qf_g = q_ref.cpu().float()[real], q_got.cpu().float()[real]
    gf_r, gf_g = gate_ref.cpu().float()[real], gate_got.cpu().float()[real]
    q_rel = float((qf_r - qf_g).norm().item() / max(1e-6, qf_r.norm().item()))
    g_rel = float((gf_r - gf_g).norm().item() / max(1e-6, gf_r.norm().item()))
    sr = sel_ref.cpu()[0]
    sg = sel_got.cpu()[0]
    bad = 0
    jac_sum = 0.0
    n_real = 0
    for r in range(T):
        if not bool(real[r].item()):
            continue
        n_real += 1
        a = set(x for x in sr[r].tolist() if x >= 0)
        b = set(x for x in sg[r].tolist() if x >= 0)
        if a != b:
            bad += 1
        u = len(a | b)
        jac_sum += 1.0 if u == 0 else len(a & b) / u
    jac = jac_sum / max(1, n_real)
    ok = (q_rel < 2e-3 and g_rel < 2e-3 and (bad == 0 if exact_sel else jac > 0.98))
    return dict(q_rel_l2=round(q_rel, 6), gate_rel_l2=round(g_rel, 6), sel_rows_bad=bad,
                sel_jaccard=round(jac, 5), ok=ok)


# --------------------------------------------------------------------------------------------- Device Worker (4 cores)
def run_rank(rank: int, world: int, a):
    hb = Path(a.hb_dir) / f"r{rank}"
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import make_kv_groups
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    def beat(msg: str):
        hb.write_text(f"{time.time():.1f} {msg}\n")

    beat("init")
    S.configure(2)
    shard, tp_rank = rank % 2, rank
    dev = rt.device(0)
    prog.set_groups(dist.group.WORLD, dist.group.WORLD, make_kv_groups(world, 2, rank))
    ag, ag_tp, rs = prog._ag_kv, prog._ag_tp, prog._rs_kv
    a2a = lambda t: prog._all_to_all(t, "kv")

    row = dict(rank=rank, shard=shard, core=a.cores[rank], cases={}, self_test={}, errors=[])
    out_path = Path(a.out) / f"rank{rank}.json"

    def save():
        out_path.write_text(json.dumps(row, indent=1, default=str))

    def agree(ok: bool) -> bool:
        f = torch.tensor([float(not ok)])
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        return not f.item()

    def bench_arms(key: str, arms: dict):
        names = list(arms)
        pdir = fresh_tmp(f"nprof_v27_r{rank}_")

        def call():
            barrier()
            outs = [arms[n][0]() for n in names]
            return outs[::-1]

        try:
            r = rt.device_bench(call, iters=a.iters, warm=a.warm, prof_dir=pdir)
        finally:
            shutil.rmtree(pdir, ignore_errors=True)
        n_l = sum(arms[n][1] for n in names)
        if len(r["neffs"]) != n_l:
            raise RuntimeError(f"{key}: expected {n_l} launches, got {len(r['neffs'])}")
        res, i = {}, 0
        for n in names:
            ls = [r["neffs"][f"launch{i + j}"] for j in range(arms[n][1])]
            i += arms[n][1]
            res[n] = dict(
                median_ms=round(sum(x["median_ms"] for x in ls), 4),
                min_ms=round(sum(x["min_ms"] for x in ls), 4),
                p90_ms=round(sum(x["p90_ms"] for x in ls), 4),
                launches=[round(x["median_ms"], 4) for x in ls],
                mode="device",
            )
        return res

    try:
        cases = parse_cases(a.cases)
        C_max = max(C for C, _ in cases)
        W = a.T // a.window
        kv_dt = torch.float8_e4m3fn if a.fp8_kv else torch.bfloat16
        comp_dt = torch.float8_e4m3fn if a.fp8_kv else torch.bfloat16
        sel_modes = ["fitted", "smooth"] if a.selection_mode == "both" else [a.selection_mode]

        # Phase 0: Production Hybrid V2.7 self-test at BOTH NL = 2048 (16k masked_chunk) AND largest NL!
        if not a.no_self_test:
            for nl_st in sorted({2048, C_max // 8}):
                beat(f"self_test NL={nl_st}")
                st = V27.prefill_v27_self_test(
                    dev, NL=nl_st, T=a.T, window=a.window, shard=shard,
                    compile_fn=rt.compile, log=lambda m: print(f"[r{rank}] {m}", flush=True), strict=True,
                    kv_dtype=kv_dt, comp_dtype=comp_dt, mode="hybrid",
                )
                row["self_test"][str(nl_st)] = st
                save()
        if not agree(True):
            return

        w_cpu = rank_weights(rank, 4)
        w_dev = {k: v.to(dev) for k, v in w_cpu.items()}
        w_packed_cpu = Q.prepare_qsa_weights(w_cpu)
        w_packed_dev = {k: v.to(dev) for k, v in w_packed_cpu.items()}
        ow_t_dev = w_cpu["o_proj"].transpose(0, 1).contiguous().to(dev)

        rope = Q.make_rope_table(C_max + a.T).to(dev)
        x = (torch.randn(a.T, 2560, generator=torch.Generator().manual_seed(17)) * 0.4).to(torch.bfloat16).to(dev)
        shard_t = torch.tensor([shard], dtype=torch.int64).to(dev)
        tpr_t = torch.tensor([tp_rank], dtype=torch.int64).to(dev)
        cache, nblk = make_pool_and_tables(C_max, W, rank, dev, kv_dtype=kv_dt, comp_dtype=comp_dt)
        cache_snap = {k: v.clone() for k, v in cache.items()}

        def restore_fn(c, snap):
            for k in c:
                c[k].copy_(snap[k])
            return c["comp"][:1, :1].clone()

        # ---- Compiled Front & Back Regions (1 distinct def per region!)
        def F_v26(x_, w_, c_, rope_, pos_, se_, bt_, sh_, tp_):
            return V2.prefill_front_v2(
                x_, w_, c_, rope_, pos_, se_, bt_, sh_, ag=ag, ag_tp=ag_tp, tp_rank=tp_, window=a.window, kv_once=True,
            )

        def F_v27(x_, w_, c_, rope_, pos_, se_, bt_, sh_, tp_):
            return V27.prefill_front_v27(
                x_, w_, c_, rope_, pos_, se_, bt_, sh_, ag=ag, ag_tp=ag_tp, tp_rank=tp_, window=a.window,
                fused_idx_gemm=False,
            )

        def F_v27_fproj(x_, wp_, c_, rope_, pos_, se_, bt_, sh_, tp_):
            return V27.prefill_front_v27(
                x_, wp_, c_, rope_, pos_, se_, bt_, sh_, ag=ag, ag_tp=ag_tp, tp_rank=tp_, window=a.window,
                fused_idx_gemm=True,
            )

        def B_v26(q_, gate_, sg_, k_, v_, pos_, se_, bt_, sh_, ow_):
            return V2.prefill_back_v2(
                q_, gate_, sg_, None, {"k": k_, "v": v_}, pos_, bt_, sh_, ow_,
                ag=ag, rs=rs, window=a.window, seq_end=se_,
            )

        def B_v27_a2a(q_, gate_, sg_, k_, v_, pos_, se_, bt_, sh_, ow_):
            return V27.prefill_back_v27(
                q_, gate_, sg_, None, {"k": k_, "v": v_}, pos_, bt_, sh_, ow_,
                ag=ag, rs=rs, a2a=a2a, window=a.window, seq_end=se_, merge_impl="a2a",
            )

        def B_v27_ag1(q_, gate_, sg_, k_, v_, pos_, se_, bt_, sh_, ow_):
            return V27.prefill_back_v27(
                q_, gate_, sg_, None, {"k": k_, "v": v_}, pos_, bt_, sh_, ow_,
                ag=ag, rs=rs, a2a=a2a, window=a.window, seq_end=se_, merge_impl="ag1",
            )

        def B_v27_a2a_wt(q_, gate_, sg_, k_, v_, pos_, se_, bt_, sh_, owt_):
            return V27.prefill_back_v27(
                q_, gate_, sg_, None, {"k": k_, "v": v_}, pos_, bt_, sh_, None,
                ag=ag, rs=rs, a2a=a2a, window=a.window, seq_end=se_, merge_impl="a2a", o_w_t=owt_,
            )

        # ---- Split-stage breakdown regions
        def BD_f_proj_v26(x_, w_, c_, rope_, pos_, se_, bt_, sh_):
            return V2.prefill_front_v2_proj(x_, w_, c_, rope_, pos_, se_, bt_, sh_, window=a.window, kv_once=True)

        def BD_f_proj_fused(x_, wp_, c_, rope_, pos_, se_, bt_, sh_):
            return V27.prefill_front_v27_proj(x_, wp_, c_, rope_, pos_, se_, bt_, sh_, window=a.window,
                                              fused_idx_gemm=True)

        def BD_f_sa_v26(qi_, comp_, lc_, aux_, ro_, wo_, nch_):
            return V2._v2_kernel("scores_topk")(qi_, comp_, lc_, aux_, ro_, wo_, nch_)

        def BD_f_sa_v27(qi_, comp_, lc_, aux_, ro_, wo_, nch_):
            return V27.v27_kernel("scores_topk")(qi_, comp_, lc_, aux_, ro_, wo_, nch_)

        def BD_f_b2(ca_, qoff_):
            return V27.v27_kernel("count_emit")(ca_, qoff_)

        def BD_b_sel_gb(sg_, lb_, pos_, se_, sh_):
            return V27.v27_kernel("sel_to_gb")(sg_, lb_, pos_, se_, sh_)

        def BD_b_masked16k(q12_, kk_, vv_, lb_, gb_, pr_, ntw_):
            return V27.v27_kernel("masked_chunk")(q12_, kk_, vv_, lb_, gb_, pr_, ntw_)

        def BD_b_v2_union(q12_, kk_, vv_, lb_, pos_, se_, sg_, sh_):
            ks = Q.KV_K_SCALE if a.fp8_kv else 1.0
            return V2.union_kernel_outputs_v2(q12_, kk_, vv_, lb_, pos_, se_, sg_, sh_, W, k_scale=ks)

        def BD_b_mrg_a2a(o_, m_, l_, gate_, sh_, ow_):
            vs = Q.KV_V_SCALE if a.fp8_kv else 1.0
            y = V27.prefill_merge_gate_v27(o_, m_, l_, gate_, sh_, ag=ag, rs=rs, a2a=a2a, merge_impl="a2a", v_scale=vs)
            return V27._oproj_apply(y, ow_)

        def BD_b_mrg_rows_a2a(o_, m_, l_, gate_, sh_, ow_, roff_):
            vs = Q.KV_V_SCALE if a.fp8_kv else 1.0
            y = V27.prefill_merge_gate_v27(o_, m_, l_, gate_, sh_, ag=ag, rs=rs, a2a=a2a, merge_impl="a2a",
                                           v_scale=vs, r_off=roff_)
            return V27._oproj_apply(y, ow_)

        def BD_b_mrg_ag1(o_, m_, l_, gate_, sh_, ow_):
            vs = Q.KV_V_SCALE if a.fp8_kv else 1.0
            y = V27.prefill_merge_gate_v27(o_, m_, l_, gate_, sh_, ag=ag, rs=rs, a2a=a2a, merge_impl="ag1", v_scale=vs)
            return V27._oproj_apply(y, ow_)

        def BD_b_mrg_rows_ag1(o_, m_, l_, gate_, sh_, ow_, roff_):
            vs = Q.KV_V_SCALE if a.fp8_kv else 1.0
            y = V27.prefill_merge_gate_v27(o_, m_, l_, gate_, sh_, ag=ag, rs=rs, a2a=a2a, merge_impl="ag1",
                                           v_scale=vs, r_off=roff_)
            return V27._oproj_apply(y, ow_)

        bd_set = set() if a.no_breakdown else set(parse_cases(a.breakdown_cases))

        reg = {
            "restore": rt.compile(restore_fn),
            "F_v26": rt.compile(F_v26),
            "F_v27": rt.compile(F_v27),
            "F_v27_fproj": rt.compile(F_v27_fproj),
            "B_v26": rt.compile(B_v26),
            "B_v27_a2a": rt.compile(B_v27_a2a),
            "B_v27_ag1": rt.compile(B_v27_ag1),
            "B_v27_a2a_wt": rt.compile(B_v27_a2a_wt),
        }
        if bd_set:
            reg.update({
                "BD_f_proj_v26": rt.compile(BD_f_proj_v26),
                "BD_f_proj_fused": rt.compile(BD_f_proj_fused),
                "BD_f_sa_v26": rt.compile(BD_f_sa_v26),
                "BD_f_sa_v27": rt.compile(BD_f_sa_v27),
                "BD_f_b2": rt.compile(BD_f_b2),
                "BD_b_sel_gb": rt.compile(BD_b_sel_gb),
                "BD_b_masked16k": rt.compile(BD_b_masked16k),
                "BD_b_v2_union": rt.compile(BD_b_v2_union),
                "BD_b_mrg_a2a": rt.compile(BD_b_mrg_a2a),
                "BD_b_mrg_rows_a2a": rt.compile(BD_b_mrg_rows_a2a),
                "BD_b_mrg_ag1": rt.compile(BD_b_mrg_ag1),
                "BD_b_mrg_rows_ag1": rt.compile(BD_b_mrg_rows_ag1),
            })

        for C, served_ctx in cases:
            for smode in sel_modes:
                cid = f"{C}:{served_ctx}:{smode}"
                beat(f"case {cid}")
                if smode == "fitted":
                    bi = build_clustered_back_inputs(
                        C, served_ctx, shard, rank, a.T, a.window, pad_last_window=a.pad_last_window
                    )
                    u32_m, u32_x = _compute_u32_stats(bi["sel_gid"], bi["positions"], bi["seq_end"],
                                                      shard, bi["NL"], a.window)
                    bi["u10_mean"] = bi["union_mean"]
                    bi["u32_mean"], bi["u32_max"] = u32_m, u32_x
                else:
                    bi = build_smooth_back_inputs(
                        C, served_ctx, shard, rank, a.T, a.window, pad_last_window=a.pad_last_window
                    )

                bt_cpu = block_table_for(C, W, nblk, "cpu", positions=bi["positions"], Tw=a.window)
                bt = bt_cpu.to(dev)
                pos_d = bi["positions"].to(dev)
                se_d = bi["seq_end"].to(dev)
                q_d, gate_d = bi["q"].to(dev), bi["gate"].to(dev)
                sg_d = bi["sel_gid"].to(dev)
                kk, vv, ow = cache["k"], cache["v"], w_dev["o_proj"]

                # 1. Front accuracy, D1==D2 & timing (once per C:ctx on first smode!)
                if smode == sel_modes[0]:
                    rt.wait(reg["restore"](cache, cache_snap))
                    o_f26 = reg["F_v26"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t)
                    rt.wait(o_f26)
                    rt.wait(reg["restore"](cache, cache_snap))
                    o_f27_1 = reg["F_v27"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t)
                    rt.wait(o_f27_1)
                    rt.wait(reg["restore"](cache, cache_snap))
                    o_f27_2 = reg["F_v27"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t)
                    rt.wait(o_f27_2)
                    f_dd = bool(torch.equal(o_f27_1[2].cpu(), o_f27_2[2].cpu()))
                    f_acc = check_front_v27_parity(o_f26[0], o_f26[1], o_f26[2], o_f27_1[0], o_f27_1[1], o_f27_1[2],
                                                   bi["positions"], bi["seq_end"], exact_sel=True)
                    f_acc["dd_equal"] = f_dd
                    f_acc["ok"] = f_acc["ok"] and f_dd

                    rt.wait(reg["restore"](cache, cache_snap))
                    o_ffp = reg["F_v27_fproj"](x, w_packed_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t)
                    rt.wait(o_ffp)
                    f_fproj_acc = check_front_v27_parity(o_f26[0], o_f26[1], o_f26[2], o_ffp[0], o_ffp[1], o_ffp[2],
                                                         bi["positions"], bi["seq_end"], exact_sel=False)

                    f_time = bench_arms(
                        f"front_{cid}",
                        {
                            "F_v26": (lambda: reg["F_v26"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t), 1),
                            "F_v27": (lambda: reg["F_v27"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t), 1),
                            "F_v27_fproj": (lambda: reg["F_v27_fproj"](x, w_packed_dev, cache, rope, pos_d, se_d, bt,
                                                                       shard_t, tpr_t), 1),
                        },
                    )
                    rt.wait(reg["restore"](cache, cache_snap))
                else:
                    # Reuse front results from smode[0] (front is independent of back's synthetic sel_gid!)
                    prev = row["cases"][f"{C}:{served_ctx}:{sel_modes[0]}"]
                    f_acc, f_fproj_acc, f_time = prev["front_acc"], prev["front_fproj_acc"], prev["front"]

                # 2. Back accuracy, D1==D2 & timing
                y_b26 = reg["B_v26"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
                rt.wait(y_b26)
                y_a2a_1 = reg["B_v27_a2a"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
                rt.wait(y_a2a_1)
                y_a2a_2 = reg["B_v27_a2a"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
                rt.wait(y_a2a_2)
                y_ag1 = reg["B_v27_ag1"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
                rt.wait(y_ag1)
                y_wt = reg["B_v27_a2a_wt"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow_t_dev)
                rt.wait(y_wt)

                b_dd = bool(torch.equal(y_a2a_1.cpu().view(torch.int16), y_a2a_2.cpu().view(torch.int16)))
                b_acc_a2a = check_back_parity(y_b26, y_a2a_1, bi["positions"], bi["seq_end"])
                b_acc_ag1 = check_back_parity(y_b26, y_ag1, bi["positions"], bi["seq_end"])
                b_acc_wt = check_back_parity(y_b26, y_wt, bi["positions"], bi["seq_end"])
                b_acc_a2a["dd_equal"] = b_dd
                b_acc_a2a["ag1_rel_l2"] = b_acc_ag1["rel_l2"]
                b_acc_a2a["wt_rel_l2"] = b_acc_wt["rel_l2"]
                b_acc_a2a["ok"] = b_acc_a2a["ok"] and b_acc_ag1["ok"] and b_acc_wt["ok"] and b_dd

                b_time = bench_arms(
                    f"back_{cid}",
                    {
                        "B_v26": (lambda: reg["B_v26"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow), 1),
                        "B_v27_a2a": (lambda: reg["B_v27_a2a"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow), 1),
                        "B_v27_ag1": (lambda: reg["B_v27_ag1"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow), 1),
                        "B_v27_a2a_wt": (lambda: reg["B_v27_a2a_wt"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t,
                                                                     ow_t_dev), 1),
                    },
                )

                # 3. Optional per-kernel split-stage breakdown
                bd_res = None
                if (C, served_ctx) in bd_set:
                    beat(f"breakdown {cid}")
                    lbt_pad_cpu, NL_bd = V2._pad_lbt_min(bt_cpu)
                    lbt_col_d = V2.build_lbt_col(lbt_pad_cpu).to(dev)
                    sh_cpu = torch.tensor([shard], dtype=torch.int64)
                    aux_cpu, nch_cpu = V2.build_front_v2_aux(bi["positions"], bi["seq_end"], sh_cpu, NL_bd, W)
                    aux_d, nch_d = aux_cpu.to(dev), nch_cpu.to(dev)
                    kv_h = tp_rank // S.KV_SHARDS
                    rowoff_d = torch.tensor([[kv_h * (a.T // 2)]], dtype=torch.int32).to(dev)
                    woff_d = torch.tensor([[(kv_h * (a.T // 2)) // a.window]], dtype=torch.int32).to(dev)
                    qoff_d = torch.tensor([[shard * (a.T // 4)]], dtype=torch.int32).to(dev)

                    rt.wait(reg["restore"](cache, cache_snap))
                    _, _, qi_bd = reg["BD_f_proj_v26"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t)
                    rt.wait(qi_bd)
                    qi_flat_d = qi_bd.cpu().reshape(a.T, 4 * 128).contiguous().to(dev)
                    comp_bd = cache["comp"]
                    cand_bd = reg["BD_f_sa_v27"](qi_flat_d, comp_bd, lbt_col_d, aux_d, rowoff_d, woff_d, nch_d)
                    rt.wait(cand_bd)
                    c_cpu = cand_bd.cpu()
                    ca_d = torch.cat([c_cpu, c_cpu], dim=0).reshape(2 * a.T, V27.TOPK).contiguous().to(dev)

                    lbt_pad_d = lbt_pad_cpu.to(dev)
                    pos_2d_d = bi["positions"].reshape(a.T, 1).to(torch.int32).contiguous().to(dev)
                    se_2d_d = bi["seq_end"].reshape(W, 1).to(torch.int32).contiguous().to(dev)
                    sg_2d_d = bi["sel_gid"].reshape(a.T, V27.TOPK).to(torch.int32).contiguous().to(dev)
                    sh_2d_d = torch.tensor([[shard]], dtype=torch.int32).to(dev)
                    ks = Q.KV_K_SCALE if a.fp8_kv else 1.0
                    q12_s_d = (torch.cat([bi["q"], bi["q"]], dim=1) * (ks / 16.0)).to(torch.bfloat16).contiguous().to(dev)

                    bd_arms = {
                        "F_proj_v26": (lambda: reg["BD_f_proj_v26"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t), 1),
                        "F_proj_fused": (lambda: reg["BD_f_proj_fused"](x, w_packed_dev, cache, rope, pos_d, se_d, bt,
                                                                        shard_t), 1),
                        "F_sa_v26": (lambda: reg["BD_f_sa_v26"](qi_flat_d, comp_bd, lbt_col_d, aux_d, rowoff_d, woff_d,
                                                                nch_d), 1),
                        "F_sa_v27": (lambda: reg["BD_f_sa_v27"](qi_flat_d, comp_bd, lbt_col_d, aux_d, rowoff_d, woff_d,
                                                                nch_d), 1),
                        "F_b2": (lambda: reg["BD_f_b2"](ca_d, qoff_d), 1),
                    }
                    extra_meta = dict(n_chunks=int(nch_cpu.item()))
                    if C < S.UNION_PD_MIN_C:
                        gb_bd = reg["BD_b_sel_gb"](sg_2d_d, bt, pos_2d_d, se_2d_d, sh_2d_d)
                        rt.wait(gb_bd)
                        prel_d = (bi["positions"].to(torch.int32) - shard * 32).to(torch.float32).view(a.T, 1).to(dev)
                        ntw_d = V27.build_v27_ntile_w(bi["positions"], bi["seq_end"], sh_cpu, W,
                                                      bt_cpu.shape[1], KB=2048).to(dev)
                        o_bd, m_bd, l_bd = reg["BD_b_masked16k"](q12_s_d, kk, vv, bt, gb_bd, prel_d, ntw_d)
                        rt.wait((o_bd, m_bd, l_bd))
                        bd_arms.update({
                            "B_sel_gb": (lambda: reg["BD_b_sel_gb"](sg_2d_d, bt, pos_2d_d, se_2d_d, sh_2d_d), 1),
                            "B_masked16k": (lambda: reg["BD_b_masked16k"](q12_s_d, kk, vv, bt, gb_bd, prel_d, ntw_d), 1),
                            "B_mrg_a2a": (lambda: reg["BD_b_mrg_a2a"](o_bd, m_bd, l_bd, gate_d, shard_t, ow), 1),
                            "B_mrg_ag1": (lambda: reg["BD_b_mrg_ag1"](o_bd, m_bd, l_bd, gate_d, shard_t, ow), 1),
                        })
                    else:
                        q12_raw_d = torch.cat([bi["q"], bi["q"]], dim=1).contiguous().to(dev)
                        o_bd, m_bd, l_bd = reg["BD_b_v2_union"](q12_raw_d, kk, vv, bt, pos_d, se_d, sg_d, shard_t)
                        rt.wait((o_bd, m_bd, l_bd))
                        n_v2 = o_bd.shape[0] * V2.TR
                        o3_d = o_bd.reshape(n_v2, V27.HQ, V27.HD)
                        m2_d = m_bd.reshape(n_v2, V27.HQ)
                        l2_d = l_bd.reshape(n_v2, V27.HQ)
                        roff_d = V27.build_v27_pack_r_off(a.T, W, "cpu").to(dev)
                        bd_arms.update({
                            "B_v2_union": (lambda: reg["BD_b_v2_union"](q12_raw_d, kk, vv, bt, pos_d, se_d, sg_d,
                                                                        shard_t), 1),
                            "B_mrg_a2a": (lambda: reg["BD_b_mrg_rows_a2a"](o3_d, m2_d, l2_d, gate_d, shard_t, ow,
                                                                           roff_d), 1),
                            "B_mrg_ag1": (lambda: reg["BD_b_mrg_rows_ag1"](o3_d, m2_d, l2_d, gate_d, shard_t, ow,
                                                                           roff_d), 1),
                        })
                    bd_t = bench_arms(f"bd_{cid}", bd_arms)
                    bd_res = dict(**extra_meta, stages=bd_t)
                    rt.wait(reg["restore"](cache, cache_snap))
                    print(f"[r{rank}] BD {cid} {extra_meta} "
                          + " ".join(f"{k}:{v['median_ms']:.2f}" for k, v in bd_t.items()) + " ms", flush=True)

                row["cases"][cid] = dict(
                    C=C, served_ctx=served_ctx, smode=smode,
                    u10_mean=bi["u10_mean"], u32_mean=bi["u32_mean"], u32_max=bi["u32_max"],
                    front_acc=f_acc, front_fproj_acc=f_fproj_acc, back_acc=b_acc_a2a,
                    front=f_time, back=b_time, breakdown=bd_res,
                )
                save()
                print(
                    f"[r{rank}] {cid} u10={bi['u10_mean']:.0f} u32={bi['u32_mean']:.0f} "
                    f"F:{f_time['F_v26']['median_ms']:.2f}->{f_time['F_v27']['median_ms']:.2f}"
                    f"(fp:{f_time['F_v27_fproj']['median_ms']:.2f}) "
                    f"B:{b_time['B_v26']['median_ms']:.2f}->{b_time['B_v27_a2a']['median_ms']:.2f}"
                    f"(ag1:{b_time['B_v27_ag1']['median_ms']:.2f},wt:{b_time['B_v27_a2a_wt']['median_ms']:.2f}) ms "
                    f"acc=({f_acc['ok']},{b_acc_a2a['ok']})",
                    flush=True,
                )
    except Exception as exc:  # noqa: BLE001
        row["errors"].append(f"{type(exc).__name__}: {str(exc)[:2000]}")
        traceback.print_exc()
        save()
        raise


# --------------------------------------------------------------------------------------------- CPU Dry-Run Rehearsal
def run_dry_cpu(cases: list[tuple[int, int]], T: int, Tw: int, pad_last_window: bool,
                fp8_kv: bool = False, selection_mode: str = "both") -> int:
    """Full 4-rank TP4 CPU dry-run via NkiCpuVerifier rehearsing every V2.7 kernel, collective, and S1 check."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as V27
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
    from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import (
        make_v2_cpu_kernels,
        make_v27_cpu_kernels,
    )
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_prefill_v27 import ThreadGroup, _run_threads

    torch.set_num_threads(2)
    S.configure(2)
    W = T // Tw
    C_max = max(C for C, _ in cases)
    k_v2 = make_v2_cpu_kernels()
    k_v27 = make_v27_cpu_kernels()
    kv_dt = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    comp_dt = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    sel_modes = ["fitted", "smooth"] if selection_mode == "both" else [selection_mode]

    print(f"[dry-cpu] Self-test V2.7 Hybrid kernels (T={T}, Tw={Tw}, NL=2048 & NL=8192, fp8_kv={fp8_kv})...", flush=True)
    V27.prefill_v27_self_test("cpu", NL=2048, T=max(T, 256), window=max(Tw, 128), shard=1, kernels=k_v27, strict=True,
                              kv_dtype=kv_dt, comp_dtype=comp_dt, mode="hybrid")
    V27.prefill_v27_self_test("cpu", NL=8192, T=max(T, 256), window=max(Tw, 128), shard=1, kernels=k_v27, strict=True,
                              kv_dtype=kv_dt, comp_dtype=comp_dt, mode="hybrid")

    rope = Q.make_rope_table(C_max + T)
    x = (torch.randn(T, 2560, generator=torch.Generator().manual_seed(17)) * 0.4).to(torch.bfloat16)
    rank_ws = [rank_weights(r, 4) for r in range(4)]

    print(f"\n{'Case (C:ctx:mode)':>24} {'u10':>5} {'u32':>5} {'F_ok':>5} {'B_ok':>5} {'a2a_L2':>8} {'Status':>7}")
    print("-" * 68)
    all_ok = True
    for C, served_ctx in cases:
        for smode in sel_modes:
            T_c = max(T, 256) if C < S.UNION_PD_MIN_C else T
            Tw_c = max(Tw, 128) if C < S.UNION_PD_MIN_C else Tw
            W_c = T_c // Tw_c
            x_c = (torch.randn(T_c, 2560, generator=torch.Generator().manual_seed(17)) * 0.4).to(torch.bfloat16)
            caches, nblks = [], []
            for r in range(4):
                c_r, nb = make_pool_and_tables(C, W_c, r, "cpu", compact_pool=True, kv_dtype=kv_dt, comp_dtype=comp_dt)
                caches.append(c_r)
                nblks.append(nb)
            pos_case, _ = build_positions_and_seq_end(C, served_ctx, T_c, Tw_c, pad_last_window=pad_last_window)
            bt = block_table_for(C, W_c, nblks[0], "cpu", positions=pos_case, Tw=Tw_c)
            kv_g = [ThreadGroup(2), ThreadGroup(2)]
            tp_g = ThreadGroup(4)

            def worker(r: int):
                h, s = r // 2, r % 2
                ag_kv = lambda t: kv_g[h].all_gather(s, t)
                rs_kv = lambda t: kv_g[h].reduce_scatter(s, t)
                a2a_kv = lambda t: kv_g[h].all_to_all(s, t)
                ag_tp = lambda t: tp_g.all_gather(r, t)
                sh_t = torch.tensor([s], dtype=torch.int64)
                tp_t = torch.tensor([r], dtype=torch.int64)
                if smode == "fitted":
                    bi = build_clustered_back_inputs(C, served_ctx, s, r, T_c, Tw_c, pad_last_window=pad_last_window)
                    u32_m, _ = _compute_u32_stats(bi["sel_gid"], bi["positions"], bi["seq_end"], s, bi["NL"], Tw_c)
                    bi["u10_mean"], bi["u32_mean"] = bi["union_mean"], u32_m
                else:
                    bi = build_smooth_back_inputs(C, served_ctx, s, r, T_c, Tw_c, pad_last_window=pad_last_window)

                c26 = {k: v.clone() for k, v in caches[r].items()}
                c27 = {k: v.clone() for k, v in caches[r].items()}
                q26, g26, s26, _ = V2.prefill_front_v2(
                    x_c, rank_ws[r], c26, rope, bi["positions"], bi["seq_end"], bt, sh_t,
                    ag=ag_kv, ag_tp=ag_tp, tp_rank=tp_t, window=Tw_c, kernels=k_v2,
                )
                q27, g27, s27, _ = V27.prefill_front_v27(
                    x_c, rank_ws[r], c27, rope, bi["positions"], bi["seq_end"], bt, sh_t,
                    ag=ag_kv, ag_tp=ag_tp, tp_rank=tp_t, window=Tw_c, kernels=k_v27, fused_idx_gemm=False,
                )
                f_acc = check_front_v27_parity(q26, g26, s26, q27, g27, s27, bi["positions"], bi["seq_end"],
                                               exact_sel=True)
                y26 = V2.prefill_back_v2(
                    bi["q"], bi["gate"], bi["sel_gid"], None, caches[r], bi["positions"], bt, sh_t,
                    rank_ws[r]["o_proj"], ag=ag_kv, rs=rs_kv, window=Tw_c, seq_end=bi["seq_end"],
                    kernels=k_v2, force_union=True,
                )
                y27_a2a = V27.prefill_back_v27(
                    bi["q"], bi["gate"], bi["sel_gid"], None, caches[r], bi["positions"], bt, sh_t,
                    rank_ws[r]["o_proj"], ag=ag_kv, rs=rs_kv, a2a=a2a_kv, window=Tw_c, seq_end=bi["seq_end"],
                    merge_impl="a2a", kernels=k_v27,
                )
                y27_ag1 = V27.prefill_back_v27(
                    bi["q"], bi["gate"], bi["sel_gid"], None, caches[r], bi["positions"], bt, sh_t,
                    rank_ws[r]["o_proj"], ag=ag_kv, rs=rs_kv, a2a=a2a_kv, window=Tw_c, seq_end=bi["seq_end"],
                    merge_impl="ag1", kernels=k_v27,
                )
                b_acc = check_back_parity(y26, y27_a2a, bi["positions"], bi["seq_end"])
                b_acc["ok"] = b_acc["ok"] and bool(torch.equal(y27_a2a, y27_ag1))
                return dict(u10=bi["u10_mean"], u32=bi["u32_mean"], f_acc=f_acc, b_acc=b_acc)

            res = _run_threads(range(4), worker, kv_g + [tp_g])
            f_ok = all(res[r]["f_acc"]["ok"] for r in range(4))
            b_ok = all(res[r]["b_acc"]["ok"] for r in range(4))
            max_l2 = max(res[r]["b_acc"]["rel_l2"] for r in range(4))
            ok = f_ok and b_ok
            all_ok &= ok
            print(
                f"{f'{C}:{served_ctx}:{smode}':>24} {res[0]['u10']:>5.0f} {res[0]['u32']:>5.0f} "
                f"{str(f_ok):>5} {str(b_ok):>5} {max_l2:>8.5f} {'PASS' if ok else 'FAIL':>7}"
            )
    return 0 if all_ok else 1


# --------------------------------------------------------------------------------------------- Summary & CLI
def summarize_ranks(ranks: list[dict], cases: list[tuple[int, int]], sel_modes: list[str]) -> dict:
    summary = {"cases": {}, "breakdown": {}, "fail": [], "self_test": {}}
    for d in ranks:
        r = d.get("rank")
        if d.get("errors"):
            summary["fail"].append(f"r{r}: {d['errors'][0]}")
        if d.get("self_test"):
            summary["self_test"][f"r{r}"] = d["self_test"]

    print(
        f"\n{'Case (C:ctx:mode)':>22} {'u10':>5} {'u32':>5} | "
        f"{'F_v26':>6} {'F_v27':>6} {'F_fp':>6} | "
        f"{'B_v26':>6} {'B_a2a':>6} {'B_ag1':>6} {'B_wt':>6} | "
        f"{'12L_v26':>7} {'12L_v27':>7} {'Saved':>7} | {'Acc':>4}"
    )
    print("-" * 124)
    for C, ctx in cases:
        for smode in sel_modes:
            cid = f"{C}:{ctx}:{smode}"
            ents = [d["cases"][cid] for d in ranks if cid in (d.get("cases") or {})]
            if len(ents) != len(ranks):
                summary["fail"].append(f"missing case {cid}")
                continue
            med = lambda fn: statistics.median(fn(e) for e in ents)
            f26 = med(lambda e: e["front"]["F_v26"]["median_ms"])
            f27 = med(lambda e: e["front"]["F_v27"]["median_ms"])
            ffp = med(lambda e: e["front"]["F_v27_fproj"]["median_ms"])
            b26 = med(lambda e: e["back"]["B_v26"]["median_ms"])
            ba2a = med(lambda e: e["back"]["B_v27_a2a"]["median_ms"])
            bag1 = med(lambda e: e["back"]["B_v27_ag1"]["median_ms"])
            bwt = med(lambda e: e["back"]["B_v27_a2a_wt"]["median_ms"])
            u10 = med(lambda e: e["u10_mean"])
            u32 = med(lambda e: e["u32_mean"])
            f_ok = all(e["front_acc"]["ok"] for e in ents)
            b_ok = all(e["back_acc"]["ok"] for e in ents)
            acc_ok = f_ok and b_ok
            if not acc_ok:
                summary["fail"].append(f"{cid}: acc fail f_ok={f_ok} b_ok={b_ok}")
            t26_12 = (f26 + b26) * QSA_LAYERS
            t27_12 = (ffp + ba2a) * QSA_LAYERS
            rec = dict(
                C=C, served_ctx=ctx, smode=smode, u10_mean=round(u10, 1), u32_mean=round(u32, 1),
                F_v26_ms=round(f26, 3), F_v27_ms=round(f27, 3), F_v27_fproj_ms=round(ffp, 3),
                B_v26_ms=round(b26, 3), B_v27_a2a_ms=round(ba2a, 3), B_v27_ag1_ms=round(bag1, 3),
                B_v27_a2a_wt_ms=round(bwt, 3),
                step_12L_v26_ms=round(t26_12, 1), step_12L_v27_ms=round(t27_12, 1),
                step_12L_saved_ms=round(t26_12 - t27_12, 1),
                step_13L_saved_ms=round(((f26 + b26) - (ffp + ba2a)) * QSA_LAYERS_MTP, 1),
                acc_ok=acc_ok,
            )
            summary["cases"][cid] = rec
            print(
                f"{cid:>22} {u10:>5.0f} {u32:>5.0f} | "
                f"{f26:>6.2f} {f27:>6.2f} {ffp:>6.2f} | "
                f"{b26:>6.2f} {ba2a:>6.2f} {bag1:>6.2f} {bwt:>6.2f} | "
                f"{t26_12:>7.1f} {t27_12:>7.1f} {t26_12 - t27_12:>+7.1f} | {'PASS' if acc_ok else 'FAIL':>4}"
            )
            if all(e.get("breakdown") for e in ents):
                st_names = list(ents[0]["breakdown"]["stages"].keys())
                bd_med = {k: round(med(lambda e, kk=k: e["breakdown"]["stages"][kk]["median_ms"]), 3)
                          for k in st_names}
                summary["breakdown"][cid] = bd_med

    if summary["breakdown"]:
        print("\nPer-kernel split-stage median ms:")
        for cid, bdm in summary["breakdown"].items():
            print(f"  {cid:>22}: " + "  ".join(f"{k}={v:.2f}" for k, v in bdm.items()))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="4-core Trainium2 A/B benchmark + S1 self-test for QSA Prefill V2.7")
    ap.add_argument("--cases", default=None, help="comma-separated C:served_ctx pairs")
    ap.add_argument("--breakdown-cases", default=DEFAULT_BREAKDOWN_CASES)
    ap.add_argument("--no-breakdown", action="store_true")
    ap.add_argument("--selection-mode", choices=("fitted", "smooth", "both"), default="both")
    ap.add_argument("--T", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--pad-last-window", action="store_true")
    ap.add_argument("--no-self-test", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--dry-cpu", action="store_true")
    ap.add_argument("--fp8-kv", action="store_true")
    a = ap.parse_args()

    if a.dry_cpu:
        cases = parse_cases(a.cases or DRY_CPU_CASES)
        return run_dry_cpu(cases, a.T or 256, a.window or 64, a.pad_last_window,
                           fp8_kv=a.fp8_kv, selection_mode=a.selection_mode)

    a.cases = a.cases or DEFAULT_CASES
    a.T = a.T or T_DEFAULT
    a.window = a.window or W_DEFAULT
    cases = parse_cases(a.cases)
    sel_modes = ["fitted", "smooth"] if a.selection_mode == "both" else [a.selection_mode]
    out = out_dir()
    a.out = str(out)
    a.hb_dir = str(out / "hb")
    a.cores = job_cores(4)
    if len({c // 4 for c in a.cores}) != 1:
        print(f"TOPOLOGY: cores {a.cores} are not one chip", flush=True)
        return 3
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "180")
    print("META " + json.dumps(dict(cores=a.cores, env=env_meta(), args=vars(a)), default=str), flush=True)
    t0 = time.time()
    rc = spawn_watched(run_rank, a.cores, a, Path(a.hb_dir), a.stall_s, "qsa_prefill_v27",
                       deadline_s=a.minutes * 60 + 240)
    print(f"RANKS rc={rc} after {time.time() - t0:.0f} s", flush=True)
    ranks = [
        json.loads((out / f"rank{r}.json").read_text())
        if (out / f"rank{r}.json").is_file()
        else {"rank": r, "errors": ["no rank file"]}
        for r in range(4)
    ]
    summary = summarize_ranks(ranks, cases, sel_modes)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return 1 if (rc or summary["fail"]) else 0


if __name__ == "__main__":
    main_guard(main)
