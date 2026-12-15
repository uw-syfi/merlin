"""4-core (1-chip, TP4) Trainium2 silicon correctness gate & zero-skew A/B microbenchmark for TP4 stream-sharded
Layer-1 `ple_post` vs replicated `ple_post`.

Gates & measurements on real Trainium2 silicon (real intra-chip TP4 `_all_gather` + `_all_reduce`):
  1. Standalone correctness (`16:4`, `8:4`, `24:4` with `ple_window`, `num_slots=32, W=13`):
     TP4 stream-sharded `L1.ple_post + ple_ag` vs replicated `L1.ple_post` on BOTH `streams_out` and `ple_conv.L1`
     slices across all 4 ranks (all ranks bit-identical; tight BF16 rel_err vs replicated).
  2. B05 fused-region correctness (`16:4`, `N=64`):
     Runs ONE fused compiled region `ple_post -> ple_ag -> hc_mix_nki -> tp_all_reduce -> hc_combine_torch(s_ple, ar, inj)`
     (mirroring Layer 1 inside block Region 0!) on all 4 ranks vs the replicated equivalent, verifying ZERO B05
     clobbering on rows `1..63` when `L1.s_ple` stays live across `L1.gdn.ar`.
  3. Zero-skew chained device timing (`--chain 16` back-to-back calls inside ONE compiled NEFF, `rt.device_bench`
     divided by `chain`, PLUS single-call `device_bench`):
       - `replicated`       (`key [10240, 2560]`, `ple_conv [32, 13, 10240]`, no collective)
       - `tp4_sharded`      (`key [2560, 2560]`, `ple_conv [32, 13, 2560]`, + intra-chip TP4 `all_gather [N, 2560]`)
       - `tp4_compute_only` (`tp4_sharded` without `all_gather`, isolating compute vs `all_gather` us!)

Uses ONLY `runtime.device_bench` (NRT system profile — NEVER `NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1`).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_ple_tp4 --chain 16 --iters 20
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)

from .probe_2chip.common import CORES_PER_CHIP, Beat, chip_layout, env_meta, fresh_tmp, job_cores, out_dir, spawn_watched

TP = 4
H = 2560
HC = 4
LS = 9
DILATION = 3
EPS = 1e-6


def _parse_shapes(spec: str) -> list[tuple[int, int]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        b, l = tok.split(":")
        out.append((int(b), int(l)))
    return out


def _synth_ple_weights(seed: int = 101) -> dict:
    import torch

    g = torch.Generator().manual_seed(seed)
    D = HC * H
    return {
        "key": (torch.randn(D, H, generator=g) * (H ** -0.5)).bfloat16(),
        "value": (torch.randn(H, H, generator=g) * (H ** -0.5)).bfloat16(),
        "norm_key": (torch.randn(D, generator=g) * 0.1).bfloat16(),
        "norm_query": (torch.randn(D, generator=g) * 0.1).bfloat16(),
        "norm_conv": (torch.randn(D, generator=g) * 0.1).bfloat16(),
        "conv": (torch.randn(D, 4, generator=g) * 0.25).bfloat16(),
    }


def _synth_hc_weights(seed: int = 202) -> dict:
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn

    g = torch.Generator().manual_seed(seed)
    D = HC * H
    w = {
        "norm": (torch.randn(D, generator=g) * 0.1).bfloat16(),
        "down": (torch.randn(hcn.RANK, D, generator=g) * 0.02).bfloat16(),
        "up": (torch.randn(D, hcn.RANK, generator=g) * 0.02).bfloat16(),
        "inject": (torch.randn(HC, D, generator=g) * 0.02).bfloat16(),
    }
    return hcn.shard_hc_weights(w)


def _ple_step_replicated(streams, emb, pool, slots, ple_rows, w, B: int, L: int):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops

    C = streams.shape[-1]
    s3 = streams.view(B, L, C)
    state = DP.ple_window_state(pool, ple_rows, B)
    e3 = emb.to(streams.dtype).view(B, L, H)
    key, value = ple_ops.ple_project_torch(e3, w["key"], w["value"])
    gated, conv_in = ple_ops.ple_gate_torch(key, value, s3, w["norm_key"], w["norm_query"], w["norm_conv"], EPS, HC)
    conv, _ = ple_ops.ple_short_conv_torch(conv_in, w["conv"], state, DILATION)
    DP.ple_window_write(pool, slots, state, conv_in)
    return ple_ops.ple_residual_torch(s3, gated, conv).view(B * L, C)


def _ple_step_sharded_local(streams, emb, pool, slots, ple_rows, w, tp_rank, B: int, L: int):
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops

    s_loc = ple_ops.ple_slice_streams(streams, tp_rank, TP)
    C_loc = s_loc.shape[-1]
    s3 = s_loc.view(B, L, C_loc)
    state = DP.ple_window_state(pool, ple_rows, B)
    e3 = emb.to(s_loc.dtype).view(B, L, H)
    key, value = ple_ops.ple_project_torch(e3, w["key"], w["value"])
    gated, conv_in = ple_ops.ple_gate_torch(
        key, value, s3, w["norm_key"], w["norm_query"], w["norm_conv"], EPS, HC // TP)
    conv, _ = ple_ops.ple_short_conv_torch(conv_in, w["conv"], state, DILATION)
    DP.ple_window_write(pool, slots, state, conv_in)
    return ple_ops.ple_residual_torch(s3, gated, conv).view(B * L, C_loc)


def _ple_step_sharded(streams, emb, pool, slots, ple_rows, w, tp_rank, ag_tp, B: int, L: int):
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops

    local = _ple_step_sharded_local(streams, emb, pool, slots, ple_rows, w, tp_rank, B, L)
    return ple_ops.ple_gather_streams(local, ag_tp, TP)


def _barrier():
    import torch
    import torch.distributed as dist

    dist.all_reduce(torch.zeros(1))


def run_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"ple_tp4_r{rank}_"))
    os.environ.pop("NEURON_RT_ENABLE_DGE_NOTIFICATIONS", None)
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod
    from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
    from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
    from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hcn
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops

    beat = Beat(Path(a.hb_dir), rank)
    beat("init")
    dev = rt.device(0)
    tpg, wg = eng_mod.make_groups(world, world, rank)
    prog.set_groups(tpg, wg)
    ag_tp = prog._ag_tp
    ar_tp = lambda x: prog._all_reduce(x, "tp")

    w_full_cpu = _synth_ple_weights(seed=101)
    w_sh_cpu = ple_ops.shard_ple_dense(w_full_cpu, rank, TP, hc=HC, enabled=True)
    w_full = ple_ops.to_device(w_full_cpu, dev)
    w_sh = ple_ops.to_device(w_sh_cpu, dev)
    tp_rank_d = torch.tensor([rank], dtype=torch.int64).to(dev)

    shapes = _parse_shapes(a.shapes)
    rows_out = []
    num_slots = max(32, max(b for b, _ in shapes) + 8)

    # ------------------------------------------------------------------ 1. Standalone Correctness + Timing
    for B, L in shapes:
        N = B * L
        W_rows = LS + L
        g = torch.Generator().manual_seed(7000 + B * 31 + L)
        streams_cpu = (torch.randn(N, HC * H, generator=g) * 0.5).bfloat16()
        emb_cpu = (torch.randn(N, H, generator=g) * 0.5).bfloat16()
        pool_cpu = (torch.randn(num_slots, W_rows, HC * H, generator=g) * 0.3).bfloat16()
        slots_l = list(range(1, B + 1))
        acc_l = [1 + (b % L) for b in range(B)]
        slots_d = torch.tensor(slots_l, dtype=torch.int64).to(dev)
        ple_rows_d = DP.ple_window_rows(slots_l, acc_l, B, LS, W_rows).to(dev)
        streams_d = streams_cpu.to(dev)
        emb_d = emb_cpu.to(dev)

        # Correctness gate: single step replicated vs TP4 sharded
        beat(f"check {B}:{L}")
        pool_rep = pool_cpu.clone().to(dev)
        pool_sh = pool_cpu[:, :, rank * H:(rank + 1) * H].contiguous().to(dev)

        def fn_rep_1(s, e, p, sl, pr, B=B, L=L):
            return _ple_step_replicated(s, e, p, sl, pr, w_full, B, L).contiguous()

        def fn_sh_1(s, e, p, sl, pr, tr, B=B, L=L):
            return _ple_step_sharded(s, e, p, sl, pr, w_sh, tr, ag_tp, B, L).contiguous()

        def fn_loc_1(s, e, p, sl, pr, tr, B=B, L=L):
            return _ple_step_sharded_local(s, e, p, sl, pr, w_sh, tr, B, L).contiguous()

        c_rep_1 = rt.compile(fn_rep_1)
        c_sh_1 = rt.compile(fn_sh_1)
        c_loc_1 = rt.compile(fn_loc_1)

        _barrier()
        y_rep = c_rep_1(streams_d, emb_d, pool_rep, slots_d, ple_rows_d).cpu()
        y_sh = c_sh_1(streams_d, emb_d, pool_sh, slots_d, ple_rows_d, tp_rank_d).cpu()
        st_rep = pool_rep.cpu()
        st_sh = pool_sh.cpu()
        _barrier()

        rel_y = float(rt.rel_err(y_sh, y_rep))
        max_y = float((y_sh.float() - y_rep.float()).abs().max())
        bit_y = bool(torch.equal(y_sh, y_rep))
        st_slice = st_rep[:, :, rank * H:(rank + 1) * H]
        rel_st = float(rt.rel_err(st_sh, st_slice))
        bit_st = bool(torch.equal(st_sh, st_slice))
        # Verify all 4 ranks produced bit-identical gathered y_sh!
        all_y = [None] * world
        dist.all_gather_object(all_y, y_sh.view(torch.uint16).numpy().tobytes())
        ranks_bit_equal = all(b == all_y[0] for b in all_y)
        ok = (rel_y < 5e-3 and rel_st < 5e-3 and ranks_bit_equal)
        rows_out.append(dict(
            op="check", B=B, L=L, N=N, rank=rank,
            rel_y=round(rel_y, 7), max_abs_y=round(max_y, 6), bit_exact_y=bit_y,
            rel_state=round(rel_st, 7), bit_exact_state=bit_st,
            ranks_bit_equal=ranks_bit_equal, ok=ok,
        ))
        if not ok:
            raise RuntimeError(f"rank {rank} {B}:{L} check failed: {rows_out[-1]}")

        # Chained zero-skew timing (`chain` calls inside ONE NEFF -> pure device us/call!)
        K = a.chain
        beat(f"bench {B}:{L} chain={K}")

        def fn_rep_k(s, e, p, sl, pr, B=B, L=L, K=K):
            x = s
            for _ in range(K):
                # Loop-carried dependency on both `x` and `e_k` prevents XLA CSE from hoisting key_proj/value_proj!
                e_k = e + x[:, :H] * 1e-3
                x = _ple_step_replicated(x, e_k, p, sl, pr, w_full, B, L) * 0.5 + s * 0.5
            return x.contiguous()

        def fn_sh_k(s, e, p, sl, pr, tr, B=B, L=L, K=K):
            x = s
            for _ in range(K):
                e_k = e + x[:, :H] * 1e-3
                x = _ple_step_sharded(x, e_k, p, sl, pr, w_sh, tr, ag_tp, B, L) * 0.5 + s * 0.5
            return x.contiguous()

        def fn_loc_k(s, e, p, sl, pr, tr, B=B, L=L, K=K):
            s_loc0 = ple_ops.ple_slice_streams(s, tr, TP)
            x_loc = s_loc0
            C_loc = x_loc.shape[-1]
            for _ in range(K):
                e_k = e + x_loc * 1e-3
                s3 = x_loc.view(B, L, C_loc)
                state = DP.ple_window_state(p, pr, B)
                key, value = ple_ops.ple_project_torch(e_k.to(x_loc.dtype).view(B, L, H), w_sh["key"], w_sh["value"])
                gated, conv_in = ple_ops.ple_gate_torch(
                    key, value, s3, w_sh["norm_key"], w_sh["norm_query"], w_sh["norm_conv"], EPS, HC // TP)
                conv, _ = ple_ops.ple_short_conv_torch(conv_in, w_sh["conv"], state, DILATION)
                DP.ple_window_write(p, sl, state, conv_in)
                x_loc = ple_ops.ple_residual_torch(s3, gated, conv).view(B * L, C_loc) * 0.5 + s_loc0 * 0.5
            return x_loc.contiguous()

        c_rep_k = rt.compile(fn_rep_k)
        c_sh_k = rt.compile(fn_sh_k)
        c_loc_k = rt.compile(fn_loc_k)

        for arm, fn_1, fn_k, args_call in (
            ("replicated", c_rep_1, c_rep_k, (streams_d, emb_d, pool_rep, slots_d, ple_rows_d)),
            ("tp4_sharded", c_sh_1, c_sh_k, (streams_d, emb_d, pool_sh, slots_d, ple_rows_d, tp_rank_d)),
            ("tp4_compute_only", c_loc_1, c_loc_k, (streams_d, emb_d, pool_sh, slots_d, ple_rows_d, tp_rank_d)),
        ):
            _barrier()
            st_1 = rt.device_bench(fn_1, *args_call, warm=3, iters=a.iters)
            _barrier()
            st_k = rt.device_bench(fn_k, *args_call, warm=3, iters=a.iters)
            _barrier()
            us_1 = st_1["total_median_ms"] * 1000.0
            us_k = st_k["total_median_ms"] * 1000.0 / K
            p90_k = st_k["p90_ms"] * 1000.0 / K
            rows_out.append(dict(
                op="bench", arm=arm, B=B, L=L, N=N, rank=rank, chain=K,
                chain_us=round(us_k, 2), chain_p90_us=round(p90_k, 2), single_us=round(us_1, 2),
            ))

    # ------------------------------------------------------------------ 2. B05 Fused-Region Gate (N=64)
    beat("b05_gate")
    B, L = 16, 4
    N = B * L
    W_rows = LS + L
    g = torch.Generator().manual_seed(9090)
    g_r = torch.Generator().manual_seed(9090 + rank)
    streams_d = (torch.randn(N, HC * H, generator=g) * 0.5).bfloat16().to(dev)
    emb_d = (torch.randn(N, H, generator=g) * 0.5).bfloat16().to(dev)
    ar_part_d = (torch.randn(N, H, generator=g_r) * 0.25).bfloat16().to(dev)
    pool_cpu = (torch.randn(num_slots, W_rows, HC * H, generator=g) * 0.3).bfloat16()
    pool_rep = pool_cpu.clone().to(dev)
    pool_sh = pool_cpu[:, :, rank * H:(rank + 1) * H].contiguous().to(dev)
    slots_l = list(range(1, B + 1))
    acc_l = [1 + (b % L) for b in range(B)]
    slots_d = torch.tensor(slots_l, dtype=torch.int64).to(dev)
    ple_rows_d = DP.ple_window_rows(slots_l, acc_l, B, LS, W_rows).to(dev)
    w_hc = hcn.to_device(hcn.prep_nki(_synth_hc_weights(202), head_ops.lnc()), dev)

    def b05_rep(s, e, p, sl, pr, arp):
        s_ple = _ple_step_replicated(s, e, p, sl, pr, w_full, B, L)
        ax, inj = hcn.hc_mix_nki(s_ple, w_hc, EPS, HC)
        ay = ar_tp(ax * 0.1 + arp)  # collective #1 (replicated) / collective #2 (sharded) while s_ple stays live!
        return hcn.hc_combine_torch(s_ple, ay, inj, HC).contiguous()

    def b05_sh(s, e, p, sl, pr, tr, arp):
        s_ple = _ple_step_sharded(s, e, p, sl, pr, w_sh, tr, ag_tp, B, L)
        ax, inj = hcn.hc_mix_nki(s_ple, w_hc, EPS, HC)
        ay = ar_tp(ax * 0.1 + arp)  # B05 stress: s_ple produced after ple_ag is read AFTER ar_tp!
        return hcn.hc_combine_torch(s_ple, ay, inj, HC).contiguous()

    c_b05_rep = rt.compile(b05_rep)
    c_b05_sh = rt.compile(b05_sh)
    _barrier()
    o_rep = c_b05_rep(streams_d, emb_d, pool_rep, slots_d, ple_rows_d, ar_part_d).cpu()
    o_sh = c_b05_sh(streams_d, emb_d, pool_sh, slots_d, ple_rows_d, tp_rank_d, ar_part_d).cpu()
    _barrier()

    # Check BOTH row 0 and rows 1..63 explicitly (B05 clobbers rows > 0!)
    rel_row0 = float(rt.rel_err(o_sh[:1], o_rep[:1]))
    rel_rows_gt0 = float(rt.rel_err(o_sh[1:], o_rep[1:]))
    all_o = [None] * world
    dist.all_gather_object(all_o, o_sh.view(torch.uint16).numpy().tobytes())
    b05_ranks_eq = all(b == all_o[0] for b in all_o)
    b05_ok = rel_row0 < 5e-3 and rel_rows_gt0 < 5e-3 and b05_ranks_eq
    rows_out.append(dict(
        op="b05_fused_gate", B=B, L=L, N=N, rank=rank,
        rel_row0=round(rel_row0, 7), rel_rows_gt0=round(rel_rows_gt0, 7),
        ranks_bit_equal=b05_ranks_eq, ok=b05_ok,
    ))
    if not b05_ok:
        raise RuntimeError(f"rank {rank} B05 fused gate failed: {rows_out[-1]}")

    Path(a.out, f"rank{rank}.json").write_text(json.dumps(rows_out, indent=1))
    beat("done")
    _barrier()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shapes", default="16:4,8:4,24:4", help="comma list of B:L shapes")
    ap.add_argument("--chain", type=int, default=16, help="chained calls per NEFF for zero-skew timing")
    ap.add_argument("--iters", type=int, default=20, help="device_bench iterations")
    ap.add_argument("--stall-s", type=float, default=300.0)
    a = ap.parse_args()

    out = out_dir()
    a.out = str(out)
    a.hb_dir = str(out / "hb")
    cores = job_cores(TP)
    lay = chip_layout(cores)
    if len(lay) != 1 or next(iter(lay.values())) != CORES_PER_CHIP:
        print(f"WARNING: cores {cores} are not 1 whole chip ({lay})", flush=True)
    print("META " + json.dumps(dict(cores=cores, chips=lay, env=env_meta())), flush=True)
    t0 = time.time()
    rc = spawn_watched(run_rank, cores, a, Path(a.hb_dir), a.stall_s, "ple_tp4")
    print(f"RC={rc} elapsed={time.time() - t0:.1f}s", flush=True)
    if rc != 0:
        return rc

    all_rows = [json.loads((out / f"rank{r}.json").read_text()) for r in range(TP)]
    checks = [r for r in all_rows[0] if r["op"] in ("check", "b05_fused_gate")]
    for c in checks:
        print("CHECK " + json.dumps(c), flush=True)

    # Aggregate timing across all 4 ranks (min / med / max)
    by_key: dict[tuple, list[dict]] = {}
    for rs in all_rows:
        for r in rs:
            if r["op"] == "bench":
                by_key.setdefault((r["B"], r["L"], r["arm"]), []).append(r)

    summary = []
    for B, L in _parse_shapes(a.shapes):
        arms = {}
        for arm in ("replicated", "tp4_sharded", "tp4_compute_only"):
            vals = by_key[(B, L, arm)]
            us = [v["chain_us"] for v in vals]
            s1 = [v["single_us"] for v in vals]
            arms[arm] = dict(
                chain_med_us=round(statistics.median(us), 2),
                chain_min_us=round(min(us), 2),
                chain_max_us=round(max(us), 2),
                single_med_us=round(statistics.median(s1), 2),
            )
            print("ROW " + json.dumps(dict(B=B, L=L, N=B * L, arm=arm, **arms[arm])), flush=True)
        rep_u = arms["replicated"]["chain_med_us"]
        sh_u = arms["tp4_sharded"]["chain_med_us"]
        loc_u = arms["tp4_compute_only"]["chain_med_us"]
        row = dict(
            B=B, L=L, N=B * L,
            replicated_us=rep_u, tp4_sharded_us=sh_u, tp4_compute_us=loc_u,
            ag_overhead_us=round(sh_u - loc_u, 2),
            saved_us=round(rep_u - sh_u, 2),
            speedup=round(rep_u / sh_u, 2) if sh_u else None,
        )
        summary.append(row)
    res = dict(checks=checks, summary=summary)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print("SUMMARY " + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
