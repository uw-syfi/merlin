"""4-core (1-chip, TP4, kv_shards=2) Trainium2 microbenchmark + accuracy self-test for Clean-Slate V2 QSA Prefill.

Compares current served QSA Prefill (`j318` chunk front/back with `FLASHNEXT_PAD_MASK_FORM=rows`) against Clean-Slate
V2 (`qsa_prefill_v2`: fused context-true dynamic front + compact `sel_gid` hand-off + single-pass lean union back up to
C = 262,144) on realistic clustered AgentX selections (`qsa_union_pd.fitted_selection`) across context buckets
`C in {16384, 65536, 131072, 262144}` and served mean contexts `{16k, 40k, 82k, 200k, full}`.

Device run (1 chip / 4 cores, real "kv" + "tp" collectives, NRT system_profile):
    FLASHNEXT_PAD_MASK_FORM=rows python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_v2 \
        --cases 262144:81920,262144:200704,262144:262144,131072:81920,131072:131072,65536:40960,65536:65536,16384:16384

CPU dry-run rehearsal (no Trainium hardware required, runs real V2 NKI kernels via CPU ISA verifier):
    OMP_NUM_THREADS=2 python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_v2 --dry-cpu
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
import traceback
from pathlib import Path

# Always benchmark the j318 baseline at its fastest served pad-mask form ("rows"), NEVER slow "wt"!
os.environ.setdefault("FLASHNEXT_PAD_MASK_FORM", "rows")
# SDK 2.33 B09: explicitly never enable DGE notifications during device timing
os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)

from .probe_2chip.common import env_meta, fresh_tmp, job_cores, main_guard, out_dir, spawn_watched

T_DEFAULT = 2048
W_DEFAULT = 512
HL, D = 6, 256
QSA_LAYERS = 12
QSA_LAYERS_MTP = 13
DEFAULT_CASES = (
    "262144:81920,262144:200704,262144:262144,"
    "131072:81920,131072:131072,"
    "65536:40960,65536:65536,"
    "16384:16384"
)
DEFAULT_BREAKDOWN_CASES = "262144:81920,16384:16384"
DRY_CPU_CASES = "16384:16384,65536:40960,262144:81920"


def parse_cases(spec: str) -> list[tuple[int, int]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            c_s, ctx_s = tok.split(":", 1)
            C, ctx = int(c_s), int(ctx_s)
        else:
            C = int(tok)
            ctx = C
        if ctx > C:
            raise ValueError(f"served context {ctx} > bucket {C}")
        out.append((C, ctx))
    return out


# --------------------------------------------------------------------------------------------- Host Input Builders
def rank_weights(rank: int, tp: int = 4) -> dict:
    """Deterministic synthetic BF16 QSA weights sharded identically across all 4 TP ranks."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    g = torch.Generator().manual_seed(4201)
    lin = lambda o, i, s=1.0: (torch.randn(o, i, generator=g) * (s / i ** 0.5)).to(torch.bfloat16)
    ln = lambda n: (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)
    Dm, Hd = 2560, Q.HEAD_DIM
    full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * Hd, Dm),
        "k_proj": lin(Q.NUM_KV_HEADS * Hd, Dm),
        "v_proj": lin(Q.NUM_KV_HEADS * Hd, Dm),
        "o_proj": lin(Dm, Q.NUM_HEADS * Hd),
        "q_norm": ln(Hd),
        "k_norm": ln(Hd),
        "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, Dm, 2.0),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }
    return Q.shard_qsa_weights(full, rank, tp)


def build_positions_and_seq_end(C: int, served_ctx: int, T: int, Tw: int, pad_last_window: bool = False):
    """Build W packed windows ending around `served_ctx` inside bucket `C` (with realistic staggered offsets)."""
    import torch

    W = T // Tw
    pos_list, se_list = [], []
    for w in range(W):
        # Stagger 4 independent requests near `served_ctx` (e.g. 0.7x..1.0x of served_ctx, always >= Tw)
        frac = 1.0 - 0.08 * w
        end_w = max(Tw, min(served_ctx, int(round(served_ctx * frac))))
        start_w = max(0, end_w - Tw)
        # Keep group boundary straddling realistic (start % 4 == 2 when possible)
        if start_w >= 2:
            start_w = (start_w // 4) * 4 + 2
        if start_w + Tw > C:
            start_w = C - Tw
        pos_list.append(torch.arange(start_w, start_w + Tw, dtype=torch.int64))
        valid_w = (Tw // 2) if (pad_last_window and w == W - 1) else Tw
        se_list.append(start_w + valid_w)
    return torch.cat(pos_list, dim=0), torch.tensor(se_list, dtype=torch.int64)


def build_clustered_back_inputs(C: int, served_ctx: int, shard: int, rank: int, T: int, Tw: int,
                                pad_last_window: bool = False) -> dict:
    """Build paired realistic clustered AgentX selection inputs for BOTH `B_j318` (dense `gb [1, T, NL]`) and
    `B_v2` (compact `sel_gid [1, T, 512]`) representing the EXACT SAME selected groups on every row!"""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    W = T // Tw
    NL = C // (Q.RATIO * 2)  # kv_shards = 2
    positions, seq_end = build_positions_and_seq_end(C, served_ctx, T, Tw, pad_last_window=pad_last_window)
    pos_w = positions.view(W, Tw)

    # Generate clustered global top-512 selections per window using `fitted_selection` on BOTH shards consistently!
    sel_gid = torch.full((T, V2.TOPK), V2.INVALID_GID, dtype=torch.int32)
    gb_mine_list = []
    for w in range(W):
        end_w = int(pos_w[w, -1].item()) + 1
        m0 = UP.fitted_selection(Tw, end_w, 0, 2, NL, seed=101 + 37 * w)  # [Tw, NL] bool on shard 0
        m1 = UP.fitted_selection(Tw, end_w, 1, 2, NL, seed=101 + 37 * w)  # [Tw, NL] bool on shard 1
        # Enforce strict causal visibility (complete groups 4*g + 3 <= pos) and <= 512 total global groups/row
        lg_idx = torch.arange(NL, dtype=torch.int64)
        g0 = lg_idx + (lg_idx & ~7)
        g1 = lg_idx + (lg_idx & ~7) + 8
        vis0 = (4 * g0[None, :] + 3) <= pos_w[w][:, None]
        vis1 = (4 * g1[None, :] + 3) <= pos_w[w][:, None]
        m0 = m0 & vis0
        m1 = m1 & vis1
        # Cap total selected groups per row to <= 512 and emit exact compact `sel_gid` + matching `m_mine`
        m0_cap = torch.zeros_like(m0)
        m1_cap = torch.zeros_like(m1)
        for i in range(Tw):
            l0 = m0[i].nonzero(as_tuple=False).flatten()
            l1 = m1[i].nonzero(as_tuple=False).flatten()
            # Keep up to 256 per shard so total <= 512 (matches real kv_shards=2 ~252 mean/shard)
            if l0.numel() > 256:
                l0 = l0[-256:]
            if l1.numel() > 256:
                l1 = l1[-256:]
            m0_cap[i, l0] = True
            m1_cap[i, l1] = True
            gids = torch.cat([g0[l0], g1[l1]], dim=0).to(torch.int32)
            sel_gid[w * Tw + i, :gids.numel()] = gids
        m_mine = m0_cap if shard == 0 else m1_cap
        sh_t = torch.tensor([shard], dtype=torch.int64)
        gb_w = UP.group_bias_ks(m_mine, pos_w[w:w + 1], sh_t, 2)  # [Tw, NL] bf16
        gb_mine_list.append(gb_w)

    gb = torch.cat(gb_mine_list, dim=0).unsqueeze(0).contiguous()  # [1, T, NL] bf16
    g = torch.Generator().manual_seed(9000 + rank)
    q = (torch.randn(T, HL, D, generator=g) * 1.5).to(torch.bfloat16)
    gate = torch.randn(T, HL, D, generator=g).to(torch.bfloat16)
    # Compute actual per-10-row-tile union stats on this shard for diagnostic reporting
    gb_m = (gb[0] == 0)
    u_tiles = []
    for w in range(W):
        for t0 in range(0, Tw, 10):
            u_tiles.append(int(gb_m[w * Tw + t0:w * Tw + min(Tw, t0 + 10)].any(0).sum().item()))
    return dict(
        q=q, gate=gate, gb=gb, sel_gid=sel_gid.unsqueeze(0).contiguous(),
        positions=positions, seq_end=seq_end, NL=NL,
        union_mean=round(sum(u_tiles) / max(1, len(u_tiles)), 1),
        union_max=max(u_tiles) if u_tiles else 0,
    )


TAIL_BLKS = 16  # exclusive per-window written physical blocks (covers up to 1024 tokens/window at kv_shards=2)


def make_pool_and_tables(C_max: int, W: int, rank: int, device, *, compact_pool: bool = False,
                         kv_dtype=None, comp_dtype=None):
    """Allocate rank's sharded KV / comp / raw cache with exclusive tail blocks so windows never alias on writes."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    kv_dt = kv_dtype or torch.bfloat16
    comp_dt = comp_dtype or torch.bfloat16
    LB_max = C_max // (Q.BLOCK_SIZE * 2)  # kv_shards = 2
    tail_tot = W * TAIL_BLKS
    # On device, allocate full unique prefix blocks + exclusive per-window tail blocks; on CPU dry-run, 256 blocks
    nblk = max(256, tail_tot + 64) if compact_pool else (LB_max + tail_tot + 16)
    g = torch.Generator().manual_seed(3000 + (rank % 2))
    cache = {}
    for k_name, shape, dt in (
        ("k", (nblk, Q.BLOCK_SIZE, 1, D), kv_dt),
        ("v", (nblk, Q.BLOCK_SIZE, 1, D), kv_dt),
        ("comp", (nblk, Q.BLOCK_SIZE // Q.RATIO, 128), comp_dt),
        ("raw", (nblk, Q.BLOCK_SIZE, 128), torch.bfloat16),
    ):
        t = Q.to_pool_dtype((torch.randn(*shape, generator=g) * 0.25).to(torch.bfloat16), dt)
        t[0].zero_()
        cache[k_name] = t.to(device)
    return cache, nblk


def block_table_for(C: int, W: int, nblk: int, device, positions=None, Tw: int = 0):
    """Build [W, LB] int32 block tables where every window's written tail blocks map to exclusive physical blocks
    (zero write-after-read aliasing across windows, matching real serving)."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    LB = C // (Q.BLOCK_SIZE * 2)
    tail_tot = W * TAIL_BLKS
    prefix_n = nblk - 1 - tail_tot
    assert prefix_n >= 1, f"nblk {nblk} too small for {W} x {TAIL_BLKS} tail blocks"
    rows = []
    for w in range(W):
        row = ((torch.arange(LB, dtype=torch.int32) + w * 7) % prefix_n) + 1
        if positions is not None and Tw > 0:
            pw = positions[w * Tw:(w + 1) * Tw]
            lb0 = max(0, int(pw.min().item()) // (Q.BLOCK_SIZE * 2))
            lb1 = min(LB - 1, int(pw.max().item()) // (Q.BLOCK_SIZE * 2) + 1)
            for k_idx, lb in enumerate(range(lb0, lb1 + 1)):
                assert k_idx < TAIL_BLKS, f"window {w} spans > {TAIL_BLKS} local blocks"
                row[lb] = 1 + prefix_n + w * TAIL_BLKS + k_idx
        rows.append(row)
    return torch.stack(rows, dim=0).to(device)


# --------------------------------------------------------------------------------------------- Accuracy Helpers
def check_front_parity(q_b, gate_b, gb_b, q_v2, gate_v2, sel_v2, positions, seq_end, shard: int, NL: int) -> dict:
    """Compare F_v2 (`sel_gid [1, T, 512]`) vs F_j318 (`gb [1, T, NL]`):
    1. q and gate bitwise difference count;
    2. exact local selected group set match on every real row (comparing shard's local groups + open group)."""
    import torch

    T = positions.shape[0]
    W = seq_end.shape[0]
    Tw = T // W
    q_b_f, q_v_f = q_b.cpu().float(), q_v2.cpu().float()
    g_b_f, g_v_f = gate_b.cpu().float(), gate_v2.cpu().float()
    q_diff = int((q_b.cpu().view(torch.int16) != q_v2.cpu().view(torch.int16)).sum().item())
    g_diff = int((gate_b.cpu().view(torch.int16) != gate_v2.cpu().view(torch.int16)).sum().item())
    q_rel_l2 = float((q_b_f - q_v_f).norm().item() / max(1e-6, q_b_f.norm().item()))
    g_rel_l2 = float((g_b_f - g_v_f).norm().item() / max(1e-6, g_b_f.norm().item()))
    gb_m = (gb_b.cpu()[0] == 0)       # [T, NL] bool (selected + open group)
    sg = sel_v2.cpu()[0]              # [T, 512] int32
    pos_l = positions.cpu().tolist()
    se_l = seq_end.cpu().tolist()
    set_bad = 0
    bad_win = [0] * W
    sym_sum = 0
    for w in range(W):
        for i in range(Tw):
            r = w * Tw + i
            p = pos_l[r]
            if p >= se_l[w]:
                continue
            ref_lg = set(gb_m[r].nonzero(as_tuple=False).flatten().tolist())
            got_lg = set()
            for gid in sg[r].tolist():
                if gid >= 0 and ((gid >> 3) & 1) == shard:
                    lg = ((gid >> 4) << 3) | (gid & 7)
                    if lg < NL:
                        got_lg.add(lg)
            og = (p + 1) >> 2
            if ((og >> 3) & 1) == shard:
                og_lg = ((og >> 4) << 3) | (og & 7)
                if og_lg < NL:
                    got_lg.add(og_lg)
            if got_lg != ref_lg:
                set_bad += 1
                bad_win[w] += 1
                sym_sum += len(got_lg ^ ref_lg)
    out = dict(q_diff=q_diff, gate_diff=g_diff, q_rel_l2=round(q_rel_l2, 6), gate_rel_l2=round(g_rel_l2, 6),
               sel_rows_bad=set_bad, ok=(q_rel_l2 < 2e-3 and g_rel_l2 < 2e-3 and set_bad == 0))
    if set_bad > 0:
        out["sel_bad_win"] = bad_win
        out["sel_avg_sym_diff"] = round(sym_sum / set_bad, 2)
    return out


def check_back_parity(y_base, y_v2, positions, seq_end) -> dict:
    """Compare B_v2 vs B_j318 per-rank partial output `ay` on all real rows."""
    import torch

    T = positions.shape[0]
    W = seq_end.shape[0]
    Tw = T // W
    real = positions.cpu() < seq_end.cpu().repeat_interleave(Tw)
    a = y_base.cpu().float()[real]
    b = y_v2.cpu().float()[real]
    rel_l2 = float((a - b).norm().item() / max(1e-6, a.norm().item()))
    max_abs = float((a - b).abs().max().item()) if a.numel() else 0.0
    return dict(rel_l2=round(rel_l2, 6), max_abs=round(max_abs, 6), ok=(rel_l2 < 2e-2))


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
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    def beat(msg: str):
        hb.write_text(f"{time.time():.1f} {msg}\n")

    beat("init")
    S.configure(2)
    shard, tp_rank = rank % 2, rank
    dev = rt.device(0)
    prog.set_groups(dist.group.WORLD, dist.group.WORLD, make_kv_groups(world, 2, rank))
    ag, ag_tp, rs = prog._ag_kv, prog._ag_tp, prog._rs_kv

    row = dict(rank=rank, shard=shard, core=a.cores[rank], cases={}, self_test=None, errors=[])
    out_path = Path(a.out) / f"rank{rank}.json"

    def save():
        out_path.write_text(json.dumps(row, indent=1, default=str))

    def agree(ok: bool) -> bool:
        f = torch.tensor([float(not ok)])
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        return not f.item()

    def bench_arms(key: str, arms: dict):
        names = list(arms)

        def call():
            barrier()
            outs = [arms[n][0]() for n in names]
            return outs[::-1]

        r = rt.device_bench(call, iters=a.iters, warm=a.warm, prof_dir=fresh_tmp(f"nprof_v2_r{rank}_"))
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

        kv_dt = torch.float8_e4m3fn if getattr(a, "fp8_kv", False) else torch.bfloat16
        comp_dt = torch.float8_e4m3fn if getattr(a, "fp8_kv", False) else torch.bfloat16

        # Phase 0: V2 startup self-test at largest context bucket
        if not a.no_self_test:
            beat(f"self_test NL={C_max // 8}")
            st = V2.prefill_v2_self_test(
                dev, NL=C_max // 8, T=a.T, window=a.window, shard=shard,
                compile_fn=rt.compile, log=lambda m: print(f"[r{rank}] {m}", flush=True), strict=True,
                kv_dtype=kv_dt, comp_dtype=comp_dt,
            )
            row["self_test"] = st
            save()
        if not agree(True):
            return

        w_cpu = rank_weights(rank, 4)
        w_dev = {k: v.to(dev) for k, v in w_cpu.items()}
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

        # Compiled regions (one distinct Python def per region)
        def F_j318(x_, w_, c_, rope_, pos_, se_, bt_, sh_, tp_):
            return CK.prefill_front_chunk(
                x_, w_, c_, rope_, pos_, se_, bt_, sh_, ag=ag, ag_tp=ag_tp, tp_rank=tp_,
                window=a.window, select_impl="nki_pf", kv_once=True,
            )

        def F_v2(x_, w_, c_, rope_, pos_, se_, bt_, sh_, tp_):
            return V2.prefill_front_v2(
                x_, w_, c_, rope_, pos_, se_, bt_, sh_, ag=ag, ag_tp=ag_tp, tp_rank=tp_,
                window=a.window, kv_once=True,
            )

        def B_j318_1p(q_, gate_, gb_, val_, k_, v_, pos_, se_, bt_, sh_, ow_):
            return CK.prefill_back_chunk(
                q_, gate_, gb_, val_, {"k": k_, "v": v_}, pos_, bt_, sh_, ow_,
                ag=ag, rs=rs, window=a.window, attn_impl="union_pd", seq_end=se_,
            )

        def B_j318_h0(q_, gb_, k_, v_, pos_, se_, bt_, sh_):
            return CK.prefill_back_chunk_h0(
                q_, gb_, {"k": k_, "v": v_}, pos_, bt_, sh_, ag=ag, window=a.window, seq_end=se_,
            )

        def B_j318_h1(q12_, o0_, m0_, l0_, gate_, gb_, k_, v_, pos_, se_, bt_, sh_, ow_):
            return CK.prefill_back_chunk_h1(
                q12_, o0_, m0_, l0_, gate_, gb_, {"k": k_, "v": v_}, pos_, bt_, sh_, ow_,
                ag=ag, rs=rs, window=a.window, seq_end=se_,
            )

        def B_v2(q_, gate_, sg_, k_, v_, pos_, se_, bt_, sh_, ow_):
            return V2.prefill_back_v2(
                q_, gate_, sg_, None, {"k": k_, "v": v_}, pos_, bt_, sh_, ow_,
                ag=ag, rs=rs, window=a.window, seq_end=se_,
            )

        # Split-stage breakdown regions (1 distinct def per stage -> exact per-kernel silicon ms!)
        def BD_f_proj(x_, w_, c_, rope_, pos_, se_, bt_, sh_):
            return V2.prefill_front_v2_proj(
                x_, w_, c_, rope_, pos_, se_, bt_, sh_, window=a.window, kv_once=True,
            )

        def BD_f_sa(qi_, comp_, lbt_col_, aux_, rowoff_, woff_, nch_):
            return V2._v2_kernel("scores_topk")(qi_, comp_, lbt_col_, aux_, rowoff_, woff_, nch_)

        def BD_f_b2(ca_, qoff_):
            return V2._v2_kernel("count_emit")(ca_, qoff_)

        def BD_b_prep(sg_, lbt_, pos_, se_, sh_):
            return V2._v2_kernel("union_prep")(sg_, lbt_, pos_, se_, sh_)

        def BD_b_plan(rec_, ucnt_, pb_):
            return V2._v2_kernel("union_plan")(rec_, ucnt_, pb_)

        def BD_b_attn(qt_, kk_, vv_, recG_, metaF_, Vf_, n_iter_):
            return V2._v2_kernel("union_attn")(qt_, kk_, vv_, recG_, metaF_, Vf_, n_iter_)

        def BD_b_merge(o_raw_, m_raw_, l_raw_, gate_, ow_):
            attn = V2.union_merge_v2(o_raw_, m_raw_, l_raw_, a.T, W, ag, rs, gate_.dtype)
            return Q.qsa_output(attn, gate_, ow_)

        bd_set = set() if a.no_breakdown else set(parse_cases(a.breakdown_cases))

        reg = {
            "restore": rt.compile(restore_fn),
            "F_j318": rt.compile(F_j318),
            "F_v2": rt.compile(F_v2),
            "B_j318_1p": rt.compile(B_j318_1p),
            "B_j318_h0": rt.compile(B_j318_h0),
            "B_j318_h1": rt.compile(B_j318_h1),
            "B_v2": rt.compile(B_v2),
        }
        if bd_set:
            reg.update({
                "BD_f_proj": rt.compile(BD_f_proj),
                "BD_f_sa": rt.compile(BD_f_sa),
                "BD_f_b2": rt.compile(BD_f_b2),
                "BD_b_prep": rt.compile(BD_b_prep),
                "BD_b_plan": rt.compile(BD_b_plan),
                "BD_b_attn": rt.compile(BD_b_attn),
                "BD_b_merge": rt.compile(BD_b_merge),
            })

        for C, served_ctx in cases:
            cid = f"{C}:{served_ctx}"
            beat(f"case {cid}")
            bi = build_clustered_back_inputs(
                C, served_ctx, shard, rank, a.T, a.window, pad_last_window=a.pad_last_window
            )
            bt_cpu = block_table_for(C, W, nblk, "cpu", positions=bi["positions"], Tw=a.window)
            bt = bt_cpu.to(dev)
            pos_d = bi["positions"].to(dev)
            se_d = bi["seq_end"].to(dev)
            q_d, gate_d = bi["q"].to(dev), bi["gate"].to(dev)
            gb_d, sg_d = bi["gb"].to(dev), bi["sel_gid"].to(dev)
            split_base = S.union_pd_split(C)

            # 1. Front accuracy & timing
            rt.wait(reg["restore"](cache, cache_snap))
            o_fb = reg["F_j318"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t)
            rt.wait(o_fb)
            rt.wait(reg["restore"](cache, cache_snap))
            o_fv = reg["F_v2"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t)
            rt.wait(o_fv)
            f_acc = check_front_parity(
                o_fb[0], o_fb[1], o_fb[2], o_fv[0], o_fv[1], o_fv[2],
                bi["positions"], bi["seq_end"], shard, bi["NL"],
            )
            f_time = bench_arms(
                f"front_{cid}",
                {
                    "F_j318": (lambda: reg["F_j318"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t), 1),
                    "F_v2": (lambda: reg["F_v2"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t, tpr_t), 1),
                },
            )
            rt.wait(reg["restore"](cache, cache_snap))

            # 2. Back accuracy & timing
            kk, vv, ow = cache["k"], cache["v"], w_dev["o_proj"]
            val_d = S._dummy_selection(1, a.T, dev)[1]
            if split_base:
                def run_b_base():
                    h0 = reg["B_j318_h0"](q_d, gb_d, kk, vv, pos_d, se_d, bt, shard_t)
                    return reg["B_j318_h1"](*h0, gate_d, gb_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
                b_base_launches = 2
            else:
                def run_b_base():
                    return reg["B_j318_1p"](q_d, gate_d, gb_d, val_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
                b_base_launches = 1

            y_bb = run_b_base()
            rt.wait(y_bb)
            y_bv = reg["B_v2"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow)
            rt.wait(y_bv)
            b_acc = check_back_parity(y_bb, y_bv, bi["positions"], bi["seq_end"])
            b_time = bench_arms(
                f"back_{cid}",
                {
                    "B_j318": (run_b_base, b_base_launches),
                    "B_v2": (lambda: reg["B_v2"](q_d, gate_d, sg_d, kk, vv, pos_d, se_d, bt, shard_t, ow), 1),
                },
            )

            # 3. Optional per-kernel split-stage breakdown (exact silicon ms per NKI kernel!)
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
                _, _, qi_bd = reg["BD_f_proj"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t)
                rt.wait(qi_bd)
                qi_flat_d = qi_bd.cpu().reshape(a.T, 4 * 128).contiguous().to(dev)
                comp_bd = cache["comp"]
                cand_bd = reg["BD_f_sa"](qi_flat_d, comp_bd, lbt_col_d, aux_d, rowoff_d, woff_d, nch_d)
                rt.wait(cand_bd)
                c_cpu = cand_bd.cpu()
                ca_d = torch.cat([c_cpu, c_cpu], dim=0).reshape(2 * a.T, V2.TOPK).contiguous().to(dev)

                lbt_pad_d = lbt_pad_cpu.to(dev)
                pos_2d_d = bi["positions"].reshape(a.T, 1).to(torch.int32).contiguous().to(dev)
                se_2d_d = bi["seq_end"].reshape(W, 1).to(torch.int32).contiguous().to(dev)
                sg_2d_d = bi["sel_gid"].reshape(a.T, V2.TOPK).to(torch.int32).contiguous().to(dev)
                sh_2d_d = torch.tensor([[shard]], dtype=torch.int32).to(dev)
                q12_cpu = torch.cat([bi["q"], bi["q"]], dim=1)
                qt_cpu, pb_cpu = V2.v2_back_glue(q12_cpu, bi["positions"], sh_cpu, W)
                qt_d, pb_d = qt_cpu.to(dev), pb_cpu.to(dev)

                rec_bd, ucnt_bd = reg["BD_b_prep"](sg_2d_d, lbt_pad_d, pos_2d_d, se_2d_d, sh_2d_d)
                rt.wait((rec_bd, ucnt_bd))
                recG_bd, metaF_bd, Vf_bd, n_iter_bd = reg["BD_b_plan"](rec_bd, ucnt_bd, pb_d)
                rt.wait((recG_bd, metaF_bd, Vf_bd, n_iter_bd))
                o_raw_bd, m_raw_bd, l_raw_bd = reg["BD_b_attn"](qt_d, kk, vv, recG_bd, metaF_bd, Vf_bd, n_iter_bd)
                rt.wait((o_raw_bd, m_raw_bd, l_raw_bd))

                bd_t = bench_arms(
                    f"bd_{cid}",
                    {
                        "F_proj": (lambda: reg["BD_f_proj"](x, w_dev, cache, rope, pos_d, se_d, bt, shard_t), 1),
                        "F_sa": (lambda: reg["BD_f_sa"](qi_flat_d, comp_bd, lbt_col_d, aux_d, rowoff_d, woff_d, nch_d), 1),
                        "F_b2": (lambda: reg["BD_f_b2"](ca_d, qoff_d), 1),
                        "B_prep": (lambda: reg["BD_b_prep"](sg_2d_d, lbt_pad_d, pos_2d_d, se_2d_d, sh_2d_d), 1),
                        "B_plan": (lambda: reg["BD_b_plan"](rec_bd, ucnt_bd, pb_d), 1),
                        "B_attn": (lambda: reg["BD_b_attn"](qt_d, kk, vv, recG_bd, metaF_bd, Vf_bd, n_iter_bd), 1),
                        "B_merge_oproj": (lambda: reg["BD_b_merge"](o_raw_bd, m_raw_bd, l_raw_bd, gate_d, ow), 1),
                    },
                )
                bd_res = dict(
                    n_chunks=int(nch_cpu.item()),
                    n_iter=int(n_iter_bd.cpu().item()),
                    stages=bd_t,
                )
                rt.wait(reg["restore"](cache, cache_snap))
                print(
                    f"[r{rank}] BD {cid} (n_ch={bd_res['n_chunks']} n_it={bd_res['n_iter']}) "
                    f"F=[proj:{bd_t['F_proj']['median_ms']:.2f} sa:{bd_t['F_sa']['median_ms']:.2f} "
                    f"b2:{bd_t['F_b2']['median_ms']:.2f}] "
                    f"B=[prep:{bd_t['B_prep']['median_ms']:.2f} plan:{bd_t['B_plan']['median_ms']:.2f} "
                    f"attn:{bd_t['B_attn']['median_ms']:.2f} mrg:{bd_t['B_merge_oproj']['median_ms']:.2f}] ms",
                    flush=True,
                )

            row["cases"][cid] = dict(
                C=C, served_ctx=served_ctx, union_mean=bi["union_mean"], union_max=bi["union_max"],
                front_acc=f_acc, back_acc=b_acc, front=f_time, back=b_time, breakdown=bd_res,
            )
            save()
            print(
                f"[r{rank}] {cid} u={bi['union_mean']:.0f} "
                f"F: {f_time['F_j318']['median_ms']:.2f}->{f_time['F_v2']['median_ms']:.2f} ms "
                f"B: {b_time['B_j318']['median_ms']:.2f}->{b_time['B_v2']['median_ms']:.2f} ms "
                f"acc=({f_acc['ok']},{b_acc['ok']})",
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001
        row["errors"].append(f"{type(exc).__name__}: {str(exc)[:2000]}")
        traceback.print_exc()
        save()
        raise


# --------------------------------------------------------------------------------------------- CPU Dry-Run Rehearsal
def run_dry_cpu(cases: list[tuple[int, int]], T: int, Tw: int, pad_last_window: bool,
                fp8_kv: bool = False) -> int:
    """Rehearse the full 4-rank TP4 benchmark pipeline + accuracy checks on CPU via NkiCpuVerifier."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
    from merlin.serving.qwen3_8_flash_next.neuron.tests._nki_cpu_verifier import make_v2_cpu_kernels
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_qsa_prefill_v2 import ThreadGroup, _run_threads

    torch.set_num_threads(2)
    S.configure(2)
    W = T // Tw
    C_max = max(C for C, _ in cases)
    kernels = make_v2_cpu_kernels()
    kv_dt = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    comp_dt = torch.float8_e4m3fn if fp8_kv else torch.bfloat16

    print(f"[dry-cpu] Self-test V2 kernels (T={T}, W={W}, NL=2048 & NL=8192, fp8_kv={fp8_kv})...", flush=True)
    V2.prefill_v2_self_test("cpu", NL=2048, T=T, window=Tw, shard=1, kernels=kernels, strict=True,
                            kv_dtype=kv_dt, comp_dtype=comp_dt)
    V2.prefill_v2_self_test("cpu", NL=8192, T=T, window=Tw, shard=1, kernels=kernels, strict=True,
                            kv_dtype=kv_dt, comp_dtype=comp_dt)

    rope = Q.make_rope_table(C_max + T)
    x = (torch.randn(T, 2560, generator=torch.Generator().manual_seed(17)) * 0.4).to(torch.bfloat16)
    rank_ws = [rank_weights(r, 4) for r in range(4)]

    print(f"\n{'Case (C:ctx)':>15} {'n_ch':>4} {'u_mean':>7} {'F_acc':>6} {'B_acc':>6} {'B_relL2':>9} {'Status':>8}")
    print("-" * 64)
    all_ok = True
    for C, served_ctx in cases:
        caches, nblks = [], []
        for r in range(4):
            c_r, nb = make_pool_and_tables(C, W, r, "cpu", compact_pool=True, kv_dtype=kv_dt, comp_dtype=comp_dt)
            caches.append(c_r)
            nblks.append(nb)
        pos_case, _ = build_positions_and_seq_end(C, served_ctx, T, Tw, pad_last_window=pad_last_window)
        bt = block_table_for(C, W, nblks[0], "cpu", positions=pos_case, Tw=Tw)
        kv_g = [ThreadGroup(2), ThreadGroup(2)]
        tp_g = ThreadGroup(4)

        def worker(r: int):
            h, s = r // 2, r % 2
            ag_kv = lambda t: kv_g[h].all_gather(s, t)
            rs_kv = lambda t: kv_g[h].reduce_scatter(s, t)
            ag_tp = lambda t: tp_g.all_gather(r, t)
            sh_t = torch.tensor([s], dtype=torch.int64)
            tp_t = torch.tensor([r], dtype=torch.int64)
            bi = build_clustered_back_inputs(C, served_ctx, s, r, T, Tw, pad_last_window=pad_last_window)
            _, nch = V2.build_front_v2_aux(bi["positions"], bi["seq_end"], sh_t, bi["NL"], W)

            # Front V2 vs torch sharded reference (exact same pools copied before write)
            c_v2 = {k: v.clone() for k, v in caches[r].items()}
            c_ref = {k: v.clone() for k, v in caches[r].items()}
            q_v2, gate_v2, sg_v2, _ = V2.prefill_front_v2(
                x, rank_ws[r], c_v2, rope, bi["positions"], bi["seq_end"], bt, sh_t,
                ag=ag_kv, ag_tp=ag_tp, tp_rank=tp_t, window=Tw, kernels=kernels,
            )
            # Torch reference per-window front
            q_rs, g_rs, gb_rs = [], [], []
            for wi in range(W):
                rs_w = slice(wi * Tw, (wi + 1) * Tw)
                o_w = S.prefill_front(
                    x[rs_w], rank_ws[r], c_ref, rope, bi["positions"][rs_w], bi["seq_end"][wi:wi + 1],
                    bt[wi], sh_t, ag=ag_kv, select_impl="torch", scores_impl="torch", tp_rank=tp_t, ag_tp=ag_tp,
                )
                q_rs.append(o_w[0])
                g_rs.append(o_w[1])
                gb_rs.append(S.group_bias(o_w[2], S.open_group_local(bi["positions"][rs_w].view(1, Tw), sh_t)))
            f_acc = check_front_parity(
                torch.cat(q_rs, 0), torch.cat(g_rs, 0), torch.cat(gb_rs, 1),
                q_v2, gate_v2, sg_v2, bi["positions"], bi["seq_end"], s, bi["NL"],
            )

            # Back V2 vs torch sharded reference on identical clustered inputs
            y_v2 = V2.prefill_back_v2(
                bi["q"], bi["gate"], bi["sel_gid"], None, caches[r], bi["positions"], bt, sh_t,
                rank_ws[r]["o_proj"], ag=ag_kv, rs=rs_kv, window=Tw, seq_end=bi["seq_end"], kernels=kernels,
            )
            y_ref_ws = []
            for wi in range(W):
                rs_w = slice(wi * Tw, (wi + 1) * Tw)
                y_ref_ws.append(
                    S.prefill_back(
                        bi["q"][rs_w], bi["gate"][rs_w], bi["gb"][:, rs_w], None, caches[r],
                        bi["positions"][rs_w], bt[wi], sh_t, rank_ws[r]["o_proj"],
                        ag=ag_kv, rs=rs_kv, attn_impl="torch",
                    )
                )
            b_acc = check_back_parity(torch.cat(y_ref_ws, 0), y_v2, bi["positions"], bi["seq_end"])
            # Also rehearse the 7-stage breakdown call sequence on rank 0 of the first case
            if r == 0 and (C, served_ctx) == cases[0]:
                lbt_pad_c, NL_c = V2._pad_lbt_min(bt)
                lbt_col_c = V2.build_lbt_col(lbt_pad_c)
                aux_c, nch_c = V2.build_front_v2_aux(bi["positions"], bi["seq_end"], sh_t, NL_c, W)
                c_bd = {k: v.clone() for k, v in caches[r].items()}
                _, _, qi_c = V2.prefill_front_v2_proj(
                    x, rank_ws[r], c_bd, rope, bi["positions"], bi["seq_end"], bt, sh_t, window=Tw
                )
                cand_c = V2._v2_kernel("scores_topk", kernels)(
                    qi_c.reshape(T, 4 * 128).contiguous(), c_bd["comp"].contiguous(), lbt_col_c, aux_c,
                    torch.tensor([[0]], dtype=torch.int32), torch.tensor([[0]], dtype=torch.int32), nch_c,
                )
                ca_c = torch.cat([cand_c, cand_c], dim=0).reshape(2 * T, V2.TOPK).contiguous()
                _ = V2._v2_kernel("count_emit", kernels)(ca_c, torch.tensor([[0]], dtype=torch.int32))
                rec_c, ucnt_c = V2._v2_kernel("union_prep", kernels)(
                    bi["sel_gid"].reshape(T, V2.TOPK).to(torch.int32).contiguous(),
                    lbt_pad_c, bi["positions"].reshape(T, 1).to(torch.int32).contiguous(),
                    bi["seq_end"].reshape(W, 1).to(torch.int32).contiguous(),
                    torch.tensor([[s]], dtype=torch.int32),
                )
                qt_c, pb_c = V2.v2_back_glue(torch.cat([bi["q"], bi["q"]], dim=1), bi["positions"], sh_t, W)
                recG_c, metaF_c, Vf_c, n_it_c = V2._v2_kernel("union_plan", kernels)(rec_c, ucnt_c, pb_c)
                o_c, m_c, l_c = V2._v2_kernel("union_attn", kernels)(
                    qt_c, caches[r]["k"].contiguous(), caches[r]["v"].contiguous(), recG_c, metaF_c, Vf_c, n_it_c
                )
                assert o_c.shape[0] == qt_c.shape[0] + 2 and int(n_it_c.item()) >= 1
            return dict(nch=int(nch.item()), u_mean=bi["union_mean"], f_acc=f_acc, b_acc=b_acc)

        res = _run_threads(range(4), worker, kv_g + [tp_g])
        f_ok = all(res[r]["f_acc"]["ok"] for r in range(4))
        b_ok = all(res[r]["b_acc"]["ok"] for r in range(4))
        max_l2 = max(res[r]["b_acc"]["rel_l2"] for r in range(4))
        ok = f_ok and b_ok
        all_ok &= ok
        print(
            f"{f'{C}:{served_ctx}':>15} {res[0]['nch']:>4d} {res[0]['u_mean']:>7.1f} "
            f"{str(f_ok):>6} {str(b_ok):>6} {max_l2:>9.6f} {'PASS' if ok else 'FAIL':>8}"
        )
    return 0 if all_ok else 1


# --------------------------------------------------------------------------------------------- Summary & CLI
def summarize_ranks(ranks: list[dict], cases: list[tuple[int, int]]) -> dict:
    summary = {"cases": {}, "fail": [], "self_test": {}}
    for d in ranks:
        r = d.get("rank")
        if d.get("errors"):
            summary["fail"].append(f"r{r}: {d['errors'][0]}")
        if d.get("self_test") is not None:
            summary["self_test"][f"r{r}"] = d["self_test"]

    print(
        f"\n{'Case (C:ctx)':>15} {'u_mean':>6} | {'F_j318':>7} {'F_v2':>7} {'F_x':>5} | "
        f"{'B_j318':>7} {'B_v2':>7} {'B_x':>5} | {'12L_j318':>8} {'12L_v2':>8} {'Saved':>7} | {'Acc':>5}"
    )
    print("-" * 108)
    for C, ctx in cases:
        cid = f"{C}:{ctx}"
        ents = [d["cases"][cid] for d in ranks if cid in (d.get("cases") or {})]
        if len(ents) != len(ranks):
            summary["fail"].append(f"missing case {cid}")
            continue
        med = lambda fn: statistics.median(fn(e) for e in ents)
        f0 = med(lambda e: e["front"]["F_j318"]["median_ms"])
        fv = med(lambda e: e["front"]["F_v2"]["median_ms"])
        b0 = med(lambda e: e["back"]["B_j318"]["median_ms"])
        bv = med(lambda e: e["back"]["B_v2"]["median_ms"])
        u_m = med(lambda e: e["union_mean"])
        f_ok = all(e["front_acc"]["ok"] for e in ents)
        b_ok = all(e["back_acc"]["ok"] for e in ents)
        acc_ok = f_ok and b_ok
        if not acc_ok:
            summary["fail"].append(f"{cid}: acc mismatch f_ok={f_ok} b_ok={b_ok}")
        t0_12 = (f0 + b0) * QSA_LAYERS
        tv_12 = (fv + bv) * QSA_LAYERS
        rec = dict(
            C=C, served_ctx=ctx, union_mean=round(u_m, 1),
            F_j318_ms=round(f0, 3), F_v2_ms=round(fv, 3), F_speedup=round(f0 / max(fv, 1e-6), 2),
            B_j318_ms=round(b0, 3), B_v2_ms=round(bv, 3), B_speedup=round(b0 / max(bv, 1e-6), 2),
            tot_j318_ms=round(f0 + b0, 3), tot_v2_ms=round(fv + bv, 3),
            step_12L_j318_ms=round(t0_12, 1), step_12L_v2_ms=round(tv_12, 1),
            step_12L_saved_ms=round(t0_12 - tv_12, 1),
            step_13L_v2_ms=round((fv + bv) * QSA_LAYERS_MTP, 1),
            acc_ok=acc_ok,
        )
        summary["cases"][cid] = rec
        print(
            f"{cid:>15} {u_m:>6.0f} | {f0:>7.2f} {fv:>7.2f} {rec['F_speedup']:>4.2f}x | "
            f"{b0:>7.2f} {bv:>7.2f} {rec['B_speedup']:>4.2f}x | "
            f"{t0_12:>8.1f} {tv_12:>8.1f} {t0_12 - tv_12:>+7.1f} | {'PASS' if acc_ok else 'FAIL':>5}"
        )

    # Optional split-stage per-kernel breakdown table
    bd_rows = []
    for C, ctx in cases:
        cid = f"{C}:{ctx}"
        ents = [d["cases"][cid] for d in ranks if cid in (d.get("cases") or {}) and d["cases"][cid].get("breakdown")]
        if len(ents) == len(ranks):
            bd_rows.append((cid, ents))
    if bd_rows:
        summary["breakdown"] = {}
        print(
            f"\n{'Breakdown':>15} {'n_ch':>4} {'n_it':>4} | "
            f"{'F_proj':>6} {'F_sa':>6} {'F_b2':>6} {'F_glue':>6} {'F_v2':>6} | "
            f"{'B_prep':>6} {'B_plan':>6} {'B_attn':>6} {'B_mrg':>6} {'B_glue':>6} {'B_v2':>6}"
        )
        print("-" * 112)
        for cid, ents in bd_rows:
            med = lambda fn: statistics.median(fn(e) for e in ents)
            st = lambda k: med(lambda e: e["breakdown"]["stages"][k]["median_ms"])
            fv = med(lambda e: e["front"]["F_v2"]["median_ms"])
            bv = med(lambda e: e["back"]["B_v2"]["median_ms"])
            n_ch = int(med(lambda e: e["breakdown"]["n_chunks"]))
            n_it = int(med(lambda e: e["breakdown"]["n_iter"]))
            fp, fs, fb = st("F_proj"), st("F_sa"), st("F_b2")
            bp, bpl, ba, bm = st("B_prep"), st("B_plan"), st("B_attn"), st("B_merge_oproj")
            fg = fv - (fp + fs + fb)
            bg = bv - (bp + bpl + ba + bm)
            summary["breakdown"][cid] = dict(
                n_chunks=n_ch, n_iter=n_it,
                F_proj=round(fp, 3), F_sa=round(fs, 3), F_b2=round(fb, 3), F_glue=round(fg, 3), F_v2=round(fv, 3),
                B_prep=round(bp, 3), B_plan=round(bpl, 3), B_attn=round(ba, 3), B_merge_oproj=round(bm, 3),
                B_glue=round(bg, 3), B_v2=round(bv, 3),
            )
            print(
                f"{cid:>15} {n_ch:>4d} {n_it:>4d} | "
                f"{fp:>6.2f} {fs:>6.2f} {fb:>6.2f} {fg:>+6.2f} {fv:>6.2f} | "
                f"{bp:>6.2f} {bpl:>6.2f} {ba:>6.2f} {bm:>6.2f} {bg:>+6.2f} {bv:>6.2f}"
            )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="4-core Trainium2 microbenchmark + self-test for V2 QSA Prefill")
    ap.add_argument("--cases", default=None, help="comma-separated C:served_ctx pairs")
    ap.add_argument("--breakdown-cases", default=DEFAULT_BREAKDOWN_CASES,
                    help="comma-separated C:served_ctx subset for per-kernel split-stage timing")
    ap.add_argument("--no-breakdown", action="store_true", help="skip per-kernel split-stage breakdown timing")
    ap.add_argument("--T", type=int, default=None, help="total prefill tokens per step (default 2048; dry-cpu 128)")
    ap.add_argument("--window", type=int, default=None, help="rows per varlen window (default 512; dry-cpu 32)")
    ap.add_argument("--pad-last-window", action="store_true", help="half-pad the 4th window to exercise pad-row mask")
    ap.add_argument("--no-self-test", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--dry-cpu", action="store_true", help="CPU-only rehearsal via NkiCpuVerifier")
    ap.add_argument("--fp8-kv", action="store_true", help="run with FP8 E4M3 KV + comp pools (Track 1A x 2A+2B Seam 2)")
    a = ap.parse_args()

    if a.dry_cpu:
        cases = parse_cases(a.cases or DRY_CPU_CASES)
        return run_dry_cpu(cases, a.T or 128, a.window or 32, a.pad_last_window, fp8_kv=a.fp8_kv)

    a.cases = a.cases or DEFAULT_CASES
    a.T = a.T or T_DEFAULT
    a.window = a.window or W_DEFAULT
    cases = parse_cases(a.cases)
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
    rc = spawn_watched(run_rank, a.cores, a, Path(a.hb_dir), a.stall_s, "qsa_prefill_v2",
                       deadline_s=a.minutes * 60 + 240)
    print(f"RANKS rc={rc} after {time.time() - t0:.0f} s", flush=True)
    ranks = [
        json.loads((out / f"rank{r}.json").read_text())
        if (out / f"rank{r}.json").is_file()
        else {"rank": r, "errors": ["no rank file"]}
        for r in range(4)
    ]
    summary = summarize_ranks(ranks, cases)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return 1 if (rc or summary["fail"]) else 0


if __name__ == "__main__":
    main_guard(main)
