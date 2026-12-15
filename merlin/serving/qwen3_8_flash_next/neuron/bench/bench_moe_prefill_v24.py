"""Track B2 Prefill MoE V2.6 Trainium2 benchmark (BOTH EP16 T=8192 AND EP32 T=16384!).

Runs end-to-end self-tests + per-stage & composed A/B timings across all 16 (EP16) or 32 (EP32) cores:
  1. Startup accuracy self-tests on EVERY rank:
     - `k1_v24` (bitwise vs `k1_v2`) & `k1_v24_p1408` (128-col aligned width)
     - `k2_v24_pre`, `k2_v24_m4_pre`, `k2_v24_m4_pre_ct`, `k2_v24_m4_p1408`, `k2_v24_m4_p1408_ct`
       (fused 2-block `build_blk_pair` + tight `MAX_M2 = EL//2 + 4`) bitwise vs CPU ref
     - V2.5/V2.6 1-SWDGE kernels (`v25_base_r1`, `v25_base_pre_r1`, `v25_m4_r1`, `v25_m4_pre_r1`,
       `v25_kouter_pre_r1`, `v25_m4_kouter_pre_r1`) vs `v2_fp8_r1` & `routed_v2_reference` (0 NaN/Inf, exact dead zeros)
     - Composed V2.6 per-world optimal (`EP16`: `k1_v24_p1408 + ag_p1408_flat + k2_v24_m4_p1408_ct +
       v25_m4_kouter_pre_r1 + rs_buf + torch_own`; `EP32`: `k1_v24 + ag_pkt + k2_v24_m4_pre +
       v25_m4_kouter_pre_r1 + rs_exact + torch_own`) vs V2.3 + B05 3-repeat determinism + Plan 62 skew test!
  2. Per-stage & composed timing (`system_profile`, max & median across ranks, projected 48L ms):
     - `k1_v2` vs `k1_v24` vs `k1_v24_p1408`, AG/RS collective sweeps, `sh_torch_own` vs `sh_nki_add`
     - `k2_v2` vs `k2_v24_pre` vs `k2_v24_m4_pre` vs `k2_v24_m4_pre_ct` vs `k2_v24_m4_p1408` vs `k2_v24_m4_p1408_ct`
     - `v2_fp8_r1` vs V2.5/V2.6 1-SWDGE ladder (`v25_base_r1`, `v25_base_pre_r1`, `v25_m4_r1`, `v25_m4_pre_r1`,
       `v25_kouter_pre_r1`, `v25_m4_kouter_pre_r1`, `v25_m4_pre_dma`, `v25_m4_pre_pe`)
     - `composed_v2` vs `composed_v25_pre` vs `composed_v25_m4_pre` (RS A/B control) vs `composed_v25_opt` (all `torch_own`).

Usage:
    # EP16 (4 chips / 16 cores, T=8192, EL=32):
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v24 \\
        --world 16 --layers 1,15,40 --routings uniform,text,hot,j148 --iters 20

    # EP32 (8 chips / 32 cores, T=16384, EL=16):
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_prefill_v24 \\
        --world 32 --layers 1,15 --routings uniform,text,hot,j148 --iters 20 --synthetic
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_moe_prefill_v2 as BV2
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

S_OWN = 512  # sequence-parallel own rows per rank (T_chip=2048 / TP4)
H = 2560
I_SHARED = 640
N_LAYERS = 48
ROWS_FILE = "v24_rows.jsonl"
SUMMARY_FILE = "v24_summary.json"

ONE_SET_REGIONS = (
    "k1_v2", "k1_v24", "k1_v24_p1408",
    "ag_pkt", "ag_pkt_flat", "ag_p1408", "ag_p1408_flat",
    "rs_buf", "rs_exact",
    "sh_torch_own", "sh_nki_add",
)
PER_SET_REGIONS = (
    "k2_v2", "k2_v24_pre", "k2_v24_m4_pre", "k2_v24_m4_pre_ct", "k2_v24_m4_p1408", "k2_v24_m4_p1408_ct",
    "v2_fp8_r1", "v25_base_r1", "v25_base_pre_r1", "v25_m4_r1", "v25_m4_pre_r1",
    "v25_kouter_pre_r1", "v25_m4_kouter_pre_r1",
    "v25_m4_pre_dma", "v25_m4_pre_pe",
    "composed_v2", "composed_v25_pre", "composed_v25_m4_pre", "composed_v25_opt",
)
ALL_REGIONS = ONE_SET_REGIONS + PER_SET_REGIONS


def _add_synthetic_shared(host: dict, layer: int) -> dict:
    import torch

    if "sh_gate" not in host or host["sh_gate"] is None or host["sh_gate"].shape[1] != I_SHARED:
        g = torch.Generator().manual_seed(8000 + layer)
        host = dict(host)
        host["sh_gate"] = (torch.randn(H, I_SHARED, generator=g) / (H ** 0.5)).to(torch.bfloat16)
        host["sh_up"] = (torch.randn(H, I_SHARED, generator=g) / (H ** 0.5)).to(torch.bfloat16)
        host["sh_down"] = (torch.randn(I_SHARED, H, generator=g) / (I_SHARED ** 0.5)).to(torch.bfloat16)
        host["sh_gate_w"] = (torch.randn(1, H, generator=g) / (H ** 0.5)).to(torch.bfloat16)
    return host


def _load_moe_shared_full(model_dir: str, layer: int, rank: int, world: int) -> dict:
    """Load one EP rank's real FP8 experts + FULL (non-sharded, Is=640) BF16 shared expert for `own_rows`."""
    import torch
    from merlin.serving.qwen3_8_flash_next.neuron.engine.weights import Fp8Checkpoint, shard_moe_sliced
    from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX

    ck = Fp8Checkpoint(model_dir)
    el = 512 // world
    e0 = rank * el
    ck.expert_rows = list(range(e0, e0 + el))
    P = f"{TEXT_PREFIX}layers.{layer}."
    bf = torch.bfloat16
    m = {
        "gate": ck.get(P + "mlp.gate.weight", bf),
        "gate_up": ck.get(P + "mlp.experts.gate_up_proj"),
        "down": ck.get(P + "mlp.experts.down_proj"),
        "sh_gate": ck.get(P + "mlp.shared_expert.gate_proj.weight", bf),
        "sh_up": ck.get(P + "mlp.shared_expert.up_proj.weight", bf),
        "sh_down": ck.get(P + "mlp.shared_expert.down_proj.weight", bf),
        "sh_gate_w": ck.get(P + "mlp.shared_expert_gate.weight", bf),
    }
    return shard_moe_sliced(m, rank, world, world, shared_full=True)


def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a

    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "v24moe")
    torch._dynamo.config.cache_size_limit = 4096
    torch._dynamo.config.accumulated_recompile_limit = 1 << 20
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit as E
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as V2
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as P

    T = world * S_OWN
    S = S_OWN
    label = pack["label"]
    B = BV2.Sweep(rank, world, beat, pack["out"], pack["iters"], pack["warm"], label, pack["cores"], pack["prof_ranks"])
    layers = pack["layers"]
    routings = pack["routings"]
    skip = set(pack["skip"])
    want_regions = set(pack["regions"]) if pack["regions"] else set(ALL_REGIONS)
    failures, bad = [], set()

    def check(tag, key, fn, crit, **extra):
        err = None
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            r, err = {}, f"{type(e).__name__}: {str(e)[:900]}"
        keys = sorted(r) if r else []
        names = [None] * world
        dist.all_gather_object(names, keys)
        keys = max(names, key=len)
        vec = torch.tensor([float(r.get(k, float("inf"))) for k in keys] + [0.0 if err is None else 1.0],
                           dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        m = dict(zip(keys, vec[:-1].tolist()))
        ok = bool(vec[-1] == 0) and bool(keys) and crit(m)
        errs = [None] * world
        dist.all_gather_object(errs, err)
        B.row(name=f"selftest_{tag}", part="selftest", key=key, ok=ok, any_rank_raised=bool(vec[-1] > 0),
              errors={str(i): e for i, e in enumerate(errs) if e}, **m, **extra)
        if not ok:
            failures.append(f"{tag} {key}: {m} {[e for e in errs if e][:2]}")
            print(f"SELF-TEST FAILED {tag} {key}: {m} {[e for e in errs if e][:2]}", flush=True)
        return ok

    def device_step(what, fn):
        out, err = None, None
        try:
            out = fn()
            if out is not None:
                rt.wait(out)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:900]}"
            print(f"[r{rank}] {what}: {err}", flush=True)
        ok = B.agree(err is None)
        if not ok:
            errs = [None] * world
            dist.all_gather_object(errs, err)
            err_map = {str(i): e for i, e in enumerate(errs) if e}
            first_err = next(iter(err_map.values()), "another rank failed")
            B.row(name=f"device_step_{what}", part="selftest", ok=False, rank0_error=err, errors=err_map)
            failures.append(f"device step {what}: {first_err}")
        return out if ok else None

    # ---- 1. Load weights (real checkpoint or synthetic)
    Wt = {}
    for L in layers:
        beat(f"load weights L{L}")
        if pack["synthetic"]:
            host = _add_synthetic_shared(BV2.synthetic_moe_host(L, rank, world), L)
        else:
            host = _load_moe_shared_full(pack["model_dir"], L, rank, world)
        r1_dev, pc_host = V2.v2_pc_device(host, dev, wlay="r1")
        gate = host["gate"].to(torch.bfloat16)
        Wt[L] = dict(
            host=host, pc_host=pc_host, r1=r1_dev,
            gate=gate, gate_d=gate.to(dev), gt_d=P.gate_t(gate).to(dev),
            sh_gate_d=host["sh_gate"].to(torch.bfloat16).contiguous().to(dev),
            sh_up_d=host["sh_up"].to(torch.bfloat16).contiguous().to(dev),
            sh_down_d=host["sh_down"].to(torch.bfloat16).contiguous().to(dev),
            sh_gate_w_d=host["sh_gate_w"].to(torch.bfloat16).contiguous().to(dev),
        )

    es, el = int(Wt[layers[0]]["host"]["expert_start"]), Wt[layers[0]]["host"]["w_gu"].shape[0]
    e0_d = torch.tensor([[es]], dtype=torch.int32).to(dev)
    live_all_d = torch.ones((T, 1), dtype=torch.float32, device=dev)
    live_all_h = torch.ones(T, dtype=torch.float32)

    # ---- 2. Inputs & routing sets
    x_rand = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).to(torch.bfloat16)
    if pack["x_path"] and Path(pack["x_path"]).exists():
        x_text = torch.load(pack["x_path"], map_location="cpu").to(torch.bfloat16)
        if x_text.shape[0] < T:
            rep = -(-T // x_text.shape[0])
            x_text = x_text.repeat(rep, 1)[:T].contiguous()
        else:
            x_text = x_text[:T].contiguous()
    else:
        x_text = x_rand

    raw_sets = {}
    need_nmb = V2.nmb(T, el)
    for L in layers:
        for rk in routings:
            key = f"L{L} {rk}"
            xb = x_text if rk in ("text", "j148") else x_rand
            x_s, tw_s, tid_s = BV2.make_routing_set(rk, L, xb, Wt[L]["gate"], es, el)
            pkt_s = V2.pack_x8_routes_ref(x_s, tw_s, tid_s)
            _, _, _, tw_unp = V2.unpack_x8_routes_ref(pkt_s, H)
            aff_s = E.local_affinities(tw_unp, tid_s, es, el)
            need_nmb = max(need_nmb, V2.v2_tables(aff_s, world=world)[1]["stage_nmb"])
            raw_sets[key] = (L, rk, x_s, tw_s, tid_s, tw_unp, pkt_s, aff_s)
    need_t = torch.tensor([float(need_nmb)])
    dist.all_reduce(need_t, op=dist.ReduceOp.MAX)
    nmb_s = int(need_t.item())

    sets = {}
    for key, (L, rk, x_s, tw_s, tid_s, tw_unp, pkt_s, aff_s) in raw_sets.items():
        pkt1408_s = torch.nn.functional.pad(pkt_s, (0, 1408 - pkt_s.shape[1])).contiguous()
        tabs_v2, st_v2 = V2.v2_tables(aff_s, nmb_=nmb_s, world=world)
        tabs_pre, st_pre = V2.v2_tables(aff_s, nmb_=nmb_s, world=world, flat_out=True, skip_zt=True)
        tabs_m4_z, _ = V2.v2_tables(aff_s, nmb_=nmb_s, world=world, flat_out=False, skip_zt=False, m4=True)
        tabs_m4, st_m4 = V2.v2_tables(aff_s, nmb_=nmb_s, world=world, flat_out=True, skip_zt=True, m4=True)
        sets[key] = dict(
            layer=L, kind=rk, x=x_s, tw=tw_s, tid=tid_s, tw_unp=tw_unp, pkt=pkt_s, pkt1408=pkt1408_s,
            tabs_v2=tabs_v2, st_v2=st_v2, tabs_pre=tabs_pre, st_pre=st_pre,
            tabs_m4_z=tabs_m4_z, tabs_m4=tabs_m4, st_m4=st_m4,
            pkt_d=pkt_s.to(dev),
            pkt1408_d=pkt1408_s.to(dev),
            tabs_v2_d=V2.table_args(tabs_v2, dev),
            tabs_pre_d=V2.table_args(tabs_pre, dev),
            tabs_m4_z_d=V2.table_args(tabs_m4_z, dev),
            tabs_m4_d=V2.table_args(tabs_m4, dev),
        )
        if rank == 0:
            B.row(name="routing_stats", part="meta", set=key, T=T, EL=el, nmb=nmb_s,
                  v2_m2=st_v2["n_m2_c"], v2_s1=st_v2["n_s1_c"], v2_wloads=st_v2["weight_loads_per_core"],
                  v2_zt=st_v2["zero_tiles"], v2_p2=st_v2["phase2_tiles"],
                  m4_m4=st_m4["n_m4_c"], m4_m2=st_m4["n_m2_c"], m4_s1=st_m4["n_s1_c"],
                  m4_wloads=st_m4["weight_loads_per_core"],
                  max_exp=st_v2["max_expert_rows"], active_exp=st_v2["active_experts"])

    L0 = layers[0]
    w0 = Wt[L0]
    x_own_d = x_text[rank * S:(rank + 1) * S].contiguous().to(dev)
    pkt_own_d = sets[f"L{L0} {routings[0]}"]["pkt"][rank * S:(rank + 1) * S].contiguous().to(dev)
    pkt1408_own_d = V2.pack_x8_routes_ref(
        sets[f"L{L0} {routings[0]}"]["x"][rank * S:(rank + 1) * S],
        sets[f"L{L0} {routings[0]}"]["tw"][rank * S:(rank + 1) * S],
        sets[f"L{L0} {routings[0]}"]["tid"][rank * S:(rank + 1) * S],
        pw_override=1408,
    ).to(dev)
    sdim_d = torch.zeros(1, nmb_s, dtype=torch.int32, device=dev)
    wd_sh_d = torch.zeros(world, el, dtype=torch.int32, device=dev)
    rs_buf_in_d = torch.randn(T + 256, H, generator=torch.Generator().manual_seed(77 + rank)).to(torch.bfloat16).to(dev)
    rs_exact_in_d = rs_buf_in_d[:T].contiguous()
    routed_own_d = rs_buf_in_d[:S].contiguous()

    def ag_world(t):
        return fc.all_gather_tensor(t.contiguous(), gather_dim=0, group=wg)

    def rs_world(t):
        return fc.reduce_scatter_tensor(t.contiguous(), "sum", scatter_dim=0, group=wg)

    sync_tok = torch.zeros(1, dtype=torch.bfloat16, device=dev)
    sync_fn = rt.compile(lambda z: fc.all_reduce(z, "sum", wg))
    do_sync = lambda: rt.wait(sync_fn(sync_tok))

    # Compiled helpers
    k1_v2_fn = rt.compile(lambda xo, gt: V2._KERNELS["k1_v2"][V2.NPROG](xo, gt))
    k1_v24_fn = rt.compile(lambda xo, gt: V2._KERNELS["k1_v24"][V2.NPROG](xo, gt))
    k1_v24_p1408_fn = rt.compile(lambda xo, gt: V2._KERNELS["k1_v24_p1408"][V2.NPROG](xo, gt))

    k2_fns = {
        k: rt.compile(lambda pk, lv, e0, sd, wd, k=k: V2._KERNELS[k][V2.NPROG](pk, lv, e0, sd, wd)[:8])
        for k in ("k2_v2", "k2_v24_pre", "k2_v24_pre_ct", "k2_v24_pre_ct_d", "k2_v24_m4_pre", "k2_v24_m4_pre_d",
                  "k2_v24_m4_pre_ct", "k2_v24_m4_pre_ct_d", "k2_v24_m4_p1408", "k2_v24_m4_p1408_d",
                  "k2_v24_m4_p1408_ct", "k2_v24_m4_p1408_ct_d")
    }
    exp_fns = {
        k: rt.compile(lambda xi, wg_, cg_, wd_, cd_, *tb, k=k: V2._KERNELS[k][V2.NPROG](xi, wg_, cg_, wd_, cd_, *tb)[:T + 256])
        for k in ("v2_fp8_r1", "v25_base_r1", "v25_base_pre_r1", "v25_m4_r1", "v25_m4_pre_r1",
                  "v25_kouter_pre_r1", "v25_m4_kouter_pre_r1", "v25_m4_pre_dma", "v25_m4_pre_pe")
    }

    def sh_torch_own_fn(xo, ro, sg, su, sd, sgw):
        sh = M.shared_expert_torch(xo, sg, su, sd, sgw)
        return (ro.float() + sh.float()).to(xo.dtype)

    sh_torch_c = rt.compile(sh_torch_own_fn)
    sh_nki_c = rt.compile(lambda xo, ro, sg, su, sd, sgw: V2._KERNELS["shared_own_add"][V2.NPROG](xo, ro, sg, su, sd, sgw))

    # Composed full MoE blocks (single AG -> K2 -> experts -> single RS -> torch_own shared + add)
    def comp_v2_fn(xo, lv, gt, e0, wg_, cg_, wd_, cd_, sg, su, sd, sgw, sdm, wds):
        pk = ag_world(V2._KERNELS["k1_v2"][V2.NPROG](xo, gt))
        tb = tuple(V2._KERNELS["k2_v2"][V2.NPROG](pk, lv, e0, sdm, wds)[:8]) + (sdm,)
        out = V2._KERNELS["v2_fp8_r1"][V2.NPROG](pk, wg_, cg_, wd_, cd_, *tb)[:T + 256]
        r_own = rs_world(out)[:S]
        sh = M.shared_expert_torch(xo, sg, su, sd, sgw)
        return (r_own.float() + sh.float()).to(xo.dtype)

    def make_comp_v25(k1_v, k2_v, exp_v, flat_ag=False, flat_out=True):
        def fn(xo, lv, gt, e0, wg_, cg_, wd_, cd_, sg, su, sd, sgw, sdm, wds):
            po = V2._KERNELS[k1_v][V2.NPROG](xo, gt)
            pk = ag_world(po.reshape(-1)).reshape(T, po.shape[1]) if flat_ag else ag_world(po)
            tb = tuple(V2._KERNELS[k2_v][V2.NPROG](pk, lv, e0, sdm, wds)[:8]) + (sdm,)
            out = V2._KERNELS[exp_v][V2.NPROG](pk, wg_, cg_, wd_, cd_, *tb)[:T if flat_out else T + 256]
            r_own = rs_world(out) if flat_out else rs_world(out)[:S]
            sh = M.shared_expert_torch(xo, sg, su, sd, sgw)
            return (r_own.float() + sh.float()).to(xo.dtype)

        return fn

    use_m4_opt = (world != 16)
    flat_opt = (world != 16)  # EP16 -> rs_buf (flat_out=False); EP32 -> rs_exact (flat_out=True)
    comp_v2_c = rt.compile(comp_v2_fn)
    comp_v25_pre_c = rt.compile(
        make_comp_v25("k1_v24", "k2_v24_pre_ct" if not flat_opt else "k2_v24_pre",
                      "v25_base_pre_r1", flat_ag=False, flat_out=flat_opt))
    comp_v25_m4_pre_c = rt.compile(
        make_comp_v25("k1_v24", "k2_v24_m4_pre_ct" if not flat_opt else "k2_v24_m4_pre",
                      "v25_m4_pre_r1", flat_ag=False, flat_out=flat_opt))
    comp_v25_opt_c = rt.compile(
        make_comp_v25("k1_v24", "k2_v24_m4_pre" if use_m4_opt else "k2_v24_pre_ct",
                      "v25_m4_pre_r1" if use_m4_opt else "v25_base_pre_r1",
                      flat_ag=False, flat_out=flat_opt))
    comp_v25_opt_d_c = rt.compile(
        make_comp_v25("k1_v24", "k2_v24_m4_pre_d" if use_m4_opt else "k2_v24_pre_ct_d",
                      "v25_m4_pre_r1" if use_m4_opt else "v25_base_pre_r1",
                      flat_ag=False, flat_out=flat_opt))

    # ---- 3. Startup self-tests on ALL ranks
    if "selftest" not in skip:
        beat("selftest: k1_v24")

        def st_k1():
            p_old = k1_v2_fn(x_own_d, w0["gt_d"]).cpu()
            p_new = k1_v24_fn(x_own_d, w0["gt_d"]).cpu()
            p_1408 = k1_v24_p1408_fn(x_own_d, w0["gt_d"]).cpu()
            diff_24 = int((p_old.view(torch.uint16) != p_new.view(torch.uint16)).sum())
            diff_1408 = int((p_old.view(torch.uint16) != p_1408[:, :p_old.shape[1]].view(torch.uint16)).sum())
            pad_nz = int((p_1408[:, p_old.shape[1]:].view(torch.uint16) != 0).sum())
            return dict(diff_24=diff_24, diff_1408=diff_1408, pad_nz=pad_nz)

        check("k1_v24", f"L{L0}", st_k1, lambda m: m["diff_24"] == 0 and m["diff_1408"] == 0 and m["pad_nz"] == 0)

        beat("selftest: shared_own_add")

        def st_sh():
            y_ref = sh_torch_c(x_own_d, routed_own_d, w0["sh_gate_d"], w0["sh_up_d"],
                               w0["sh_down_d"], w0["sh_gate_w_d"]).cpu().float()
            y_nki = sh_nki_c(x_own_d, routed_own_d, w0["sh_gate_d"], w0["sh_up_d"],
                             w0["sh_down_d"], w0["sh_gate_w_d"]).cpu().float()
            rel = float((y_nki - y_ref).norm() / y_ref.norm().clamp_min(1e-30))
            nf = int((~torch.isfinite(y_nki)).sum())
            return dict(rel=rel, nonfinite=nf)

        check("shared_own_add", f"L{L0}", st_sh, lambda m: m["nonfinite"] == 0 and m["rel"] < 5e-3)

        k0_key = f"L{L0} {routings[0]}"
        k_hot = f"L{L0} hot" if f"L{L0} hot" in sets else k0_key
        for key in dict.fromkeys([k0_key, k_hot]):
            s = sets[key]
            beat(f"selftest: k2_v25 {key}")
            for k2_name, flat_o, skip_z, use_m4, use_1408 in (
                ("k2_v24_pre", True, True, False, False),
                ("k2_v24_pre_ct", False, True, False, False),
                ("k2_v24_m4_pre", True, True, True, False),
                ("k2_v24_m4_pre_ct", False, True, True, False),
                ("k2_v24_m4_p1408", True, True, True, True),
                ("k2_v24_m4_p1408_ct", False, True, True, True),
            ):
                def st_k2(k2_name=k2_name, flat_o=flat_o, skip_z=skip_z, use_m4=use_m4, use_1408=use_1408):
                    pk_d = s["pkt1408_d"] if use_1408 else s["pkt_d"]
                    pk_h = s["pkt1408"] if use_1408 else s["pkt"]
                    roff = (H // 2 + 2) if use_1408 else None
                    dev_t = k2_fns[k2_name](pk_d, live_all_d, e0_d, sdim_d, wd_sh_d)
                    ref_t = V2.prep_v2_tables_ref(pk_h, live_all_h, es, el, world=world, nmb_=nmb_s,
                                                  packed=True, flat_out=flat_o, skip_zt=skip_z, m4=use_m4,
                                                  route_off=roff)
                    diff = P.tables_equal(dict(zip(V2.TABLE_NAMES[:8], [t.cpu() for t in dev_t])), ref_t,
                                          names=V2.TABLE_NAMES[:8])
                    return dict(n_bad=sum(1 for v in diff.values() if v is not None))

                check(k2_name, key, st_k2, lambda m: m["n_bad"] == 0)

            beat(f"selftest: kernels {key}")

            def st_kerns():
                w = Wt[s["layer"]]
                ref = V2.routed_v2_reference(s["x"], s["tw_unp"], s["tid"], w["pc_host"], es)
                dead = ref.norm(dim=1) == 0
                b_v2 = exp_fns["v2_fp8_r1"](s["pkt_d"], *w["r1"], *s["tabs_v2_d"]).cpu().float()
                y_v2 = E.routed_rows(b_v2, T, world)
                y_base = E.routed_rows(exp_fns["v25_base_r1"](s["pkt_d"], *w["r1"], *s["tabs_v2_d"]).cpu().float(),
                                       T, world)
                y_bpre = exp_fns["v25_base_pre_r1"](s["pkt_d"], *w["r1"], *s["tabs_pre_d"]).cpu().float()[:T]
                y_m4z = E.routed_rows(exp_fns["v25_m4_r1"](s["pkt_d"], *w["r1"], *s["tabs_m4_z_d"]).cpu().float(),
                                      T, world)
                y_m4p = exp_fns["v25_m4_pre_r1"](s["pkt_d"], *w["r1"], *s["tabs_m4_d"]).cpu().float()[:T]
                y_ko = exp_fns["v25_kouter_pre_r1"](s["pkt_d"], *w["r1"], *s["tabs_pre_d"]).cpu().float()[:T]
                y_m4ko = exp_fns["v25_m4_kouter_pre_r1"](s["pkt_d"], *w["r1"], *s["tabs_m4_d"]).cpu().float()[:T]
                ys = (y_base, y_bpre, y_m4z, y_m4p, y_ko, y_m4ko)
                rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))  # noqa: E731
                out = dict(
                    rel_base=rel(y_base, ref), rel_bpre=rel(y_bpre, ref),
                    rel_m4z=rel(y_m4z, ref), rel_m4p=rel(y_m4p, ref),
                    rel_ko=rel(y_ko, ref), rel_m4ko=rel(y_m4ko, ref),
                    vs_v2_base=rel(y_base, y_v2), vs_v2_m4p=rel(y_m4p, y_v2),
                    dead_max=max((float(y_[dead].abs().max()) if dead.any() else 0.0) for y_ in ys),
                    nonfinite=int(sum(int((~torch.isfinite(y_)).sum()) for y_ in ys)),
                )
                return out

            check("v25_kernels", key, st_kerns,
                  lambda m: m["nonfinite"] == 0 and m["dead_max"] == 0.0
                  and max(m["rel_base"], m["rel_bpre"], m["rel_m4z"], m["rel_m4p"], m["rel_ko"], m["rel_m4ko"]) < 1e-2)

        # Composed end-to-end vs V2.3 + B05 3-repeat determinism + Plan 62 skew test
        beat("selftest: composed_v25_opt (B05 + skew)")
        args_c = (x_own_d, live_all_d, w0["gt_d"], e0_d, *w0["r1"],
                  w0["sh_gate_d"], w0["sh_up_d"], w0["sh_down_d"], w0["sh_gate_w_d"], sdim_d, wd_sh_d)
        yc_v2 = device_step("comp_v2", lambda: comp_v2_c(*args_c))
        yc_oa = device_step("comp_v25_opt_1", lambda: comp_v25_opt_c(*args_c))
        yc_ob = device_step("comp_v25_opt_2", lambda: comp_v25_opt_c(*args_c))
        yc_oc = device_step("comp_v25_opt_3", lambda: comp_v25_opt_c(*args_c))
        yc_od = device_step("comp_v25_opt_skew", lambda: comp_v25_opt_d_c(*args_c))
        yc_pr = device_step("comp_v25_pre", lambda: comp_v25_pre_c(*args_c))
        if all(t is not None for t in (yc_v2, yc_oa, yc_ob, yc_oc, yc_od, yc_pr)):
            def st_comp():
                a, b, c_, d_, r_, pr_ = (t.cpu().float() for t in (yc_oa, yc_ob, yc_oc, yc_od, yc_v2, yc_pr))
                rel = lambda u, v: float((u - v).norm() / v.norm().clamp_min(1e-30))  # noqa: E731
                return dict(
                    rel_opt_vs_v2=rel(a, r_), rel_pre_vs_v2=rel(pr_, r_),
                    rep_diff=float(max((a - b).abs().max(), (a - c_).abs().max())),
                    skew_diff=float((a - d_).abs().max()),
                    nonfinite=int((~torch.isfinite(a)).sum() + (~torch.isfinite(pr_)).sum()),
                )

            check("composed_v25_opt", f"L{L0}", st_comp,
                  lambda m: m["nonfinite"] == 0 and m["rep_diff"] == 0.0 and m["skew_diff"] == 0.0
                  and m["rel_opt_vs_v2"] < 1.5e-2 and m["rel_pre_vs_v2"] < 1.5e-2)

    # ---- 4. Timing: 1-set regions (K1, AG variants, RS variants, shared_own)
    all_ranks = list(range(world))

    def maybe(name, fn, arg_sets, labels, prof_ranks=None, sync=None, **meta):
        if name not in want_regions or name in bad:
            return
        B.run(name, fn, arg_sets, labels, prof_ranks=prof_ranks, sync=sync, **meta)

    one = [dict(set="one")]
    maybe("k1_v2", k1_v2_fn, [(x_own_d, w0["gt_d"])], one)
    maybe("k1_v24", k1_v24_fn, [(x_own_d, w0["gt_d"])], one)
    maybe("k1_v24_p1408", k1_v24_p1408_fn, [(x_own_d, w0["gt_d"])], one)

    ag_pkt_c = rt.compile(lambda t: ag_world(t))
    ag_pkt_flat_c = rt.compile(lambda t: ag_world(t.reshape(-1)).reshape(T, t.shape[1]))
    rs_buf_c = rt.compile(lambda t: rs_world(t)[:S])
    rs_exact_c = rt.compile(lambda t: rs_world(t))

    maybe("ag_pkt", ag_pkt_c, [(pkt_own_d,)], one, prof_ranks=all_ranks, sync=do_sync)
    maybe("ag_pkt_flat", ag_pkt_flat_c, [(pkt_own_d,)], one, prof_ranks=all_ranks, sync=do_sync)
    maybe("ag_p1408", ag_pkt_c, [(pkt1408_own_d,)], one, prof_ranks=all_ranks, sync=do_sync)
    maybe("ag_p1408_flat", ag_pkt_flat_c, [(pkt1408_own_d,)], one, prof_ranks=all_ranks, sync=do_sync)
    maybe("rs_buf", rs_buf_c, [(rs_buf_in_d,)], one, prof_ranks=all_ranks, sync=do_sync)
    maybe("rs_exact", rs_exact_c, [(rs_exact_in_d,)], one, prof_ranks=all_ranks, sync=do_sync)

    sh_args = [(x_own_d, routed_own_d, w0["sh_gate_d"], w0["sh_up_d"], w0["sh_down_d"], w0["sh_gate_w_d"])]
    maybe("sh_torch_own", sh_torch_c, sh_args, one)
    maybe("sh_nki_add", sh_nki_c, sh_args, one)

    # ---- 5. Timing: per-set K2, expert kernels, ablations, and composed
    set_keys = list(sets.keys())
    set_labs = [dict(set=k) for k in set_keys]
    k2_args = [(sets[k]["pkt_d"], live_all_d, e0_d, sdim_d, wd_sh_d) for k in set_keys]
    k2_1408_args = [(sets[k]["pkt1408_d"], live_all_d, e0_d, sdim_d, wd_sh_d) for k in set_keys]
    for k2_name in ("k2_v2", "k2_v24_pre", "k2_v24_m4_pre", "k2_v24_m4_pre_ct"):
        maybe(k2_name, k2_fns[k2_name], k2_args, set_labs, prof_ranks=all_ranks)
    for k2_name in ("k2_v24_m4_p1408", "k2_v24_m4_p1408_ct"):
        maybe(k2_name, k2_fns[k2_name], k2_1408_args, set_labs, prof_ranks=all_ranks)

    args_v2 = [(sets[k]["pkt_d"], *Wt[sets[k]["layer"]]["r1"], *sets[k]["tabs_v2_d"]) for k in set_keys]
    args_pre = [(sets[k]["pkt_d"], *Wt[sets[k]["layer"]]["r1"], *sets[k]["tabs_pre_d"]) for k in set_keys]
    args_m4_z = [(sets[k]["pkt_d"], *Wt[sets[k]["layer"]]["r1"], *sets[k]["tabs_m4_z_d"]) for k in set_keys]
    args_m4 = [(sets[k]["pkt_d"], *Wt[sets[k]["layer"]]["r1"], *sets[k]["tabs_m4_d"]) for k in set_keys]

    maybe("v2_fp8_r1", exp_fns["v2_fp8_r1"], args_v2, set_labs, prof_ranks=all_ranks)
    maybe("v25_base_r1", exp_fns["v25_base_r1"], args_v2, set_labs, prof_ranks=all_ranks)
    maybe("v25_base_pre_r1", exp_fns["v25_base_pre_r1"], args_pre, set_labs, prof_ranks=all_ranks)
    maybe("v25_m4_r1", exp_fns["v25_m4_r1"], args_m4_z, set_labs, prof_ranks=all_ranks)
    maybe("v25_m4_pre_r1", exp_fns["v25_m4_pre_r1"], args_m4, set_labs, prof_ranks=all_ranks)
    maybe("v25_kouter_pre_r1", exp_fns["v25_kouter_pre_r1"], args_pre, set_labs, prof_ranks=all_ranks)
    maybe("v25_m4_kouter_pre_r1", exp_fns["v25_m4_kouter_pre_r1"], args_m4, set_labs, prof_ranks=all_ranks)
    maybe("v25_m4_pre_dma", exp_fns["v25_m4_pre_dma"], args_m4, set_labs, prof_ranks=all_ranks)
    maybe("v25_m4_pre_pe", exp_fns["v25_m4_pre_pe"], args_m4, set_labs, prof_ranks=all_ranks)

    # Composed full MoE on text/hot/uniform (real K1->AG->K2->experts->RS->torch_own)
    comp_keys = [f"L{L} {rk}" for L in layers for rk in ("text", "hot") if f"L{L} {rk}" in sets]
    if not comp_keys:
        comp_keys = [set_keys[0]]
    comp_args, comp_labs = [], []
    for k in comp_keys:
        s = sets[k]
        w = Wt[s["layer"]]
        xo = s["x"][rank * S:(rank + 1) * S].contiguous().to(dev)
        comp_args.append((xo, live_all_d, w["gt_d"], e0_d, *w["r1"],
                          w["sh_gate_d"], w["sh_up_d"], w["sh_down_d"], w["sh_gate_w_d"], sdim_d, wd_sh_d))
        comp_labs.append(dict(set=k))
    maybe("composed_v2", comp_v2_c, comp_args, comp_labs, prof_ranks=all_ranks, sync=do_sync)
    maybe("composed_v25_pre", comp_v25_pre_c, comp_args, comp_labs, prof_ranks=all_ranks, sync=do_sync)
    maybe("composed_v25_m4_pre", comp_v25_m4_pre_c, comp_args, comp_labs, prof_ranks=all_ranks, sync=do_sync)
    maybe("composed_v25_opt", comp_v25_opt_c, comp_args, comp_labs, prof_ranks=all_ranks, sync=do_sync)

    beat("done")
    B.barrier()
    if failures and rank == 0:
        print(f"V24 BENCH FAILURES ({len(failures)}): {failures}", flush=True)
    if failures:
        raise SystemExit(1)


def summarize(out_dir: Path) -> dict:
    p = out_dir / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    st_rows = [r for r in rows if r.get("part") == "selftest" and r.get("name", "").startswith("selftest_")]
    S = dict(
        selftest_ok=all(r.get("ok") for r in st_rows) if st_rows else None,
        selftest_count=len(st_rows),
        failed_selftests=[dict(name=r["name"], key=r.get("key"), errors=r.get("errors"))
                          for r in st_rows if not r.get("ok")],
        errors=[dict(name=r.get("name"), set=r.get("set"), error=r.get("error"))
                for r in rows if r.get("error")],
        one_set={},
        per_set={},
    )
    by_name = {}
    for r in rows:
        if r.get("part") == "time" and not r.get("error"):
            by_name.setdefault(r["name"], {})[r.get("set", "one")] = r
    for n in ONE_SET_REGIONS:
        r = by_name.get(n, {}).get("one")
        if r:
            S["one_set"][n] = dict(max_us=r.get("max_us"), med_us=r.get("med_us"))
    all_sets = sorted({st for d in by_name.values() for st in d if st != "one"})
    summary_names = list(dict.fromkeys(
        list(PER_SET_REGIONS) + [n for n in by_name if n not in ONE_SET_REGIONS]
    ))
    for st in all_sets:
        entry = {}
        for n in summary_names:
            r = by_name.get(n, {}).get(st)
            if r and r.get("max_us") is not None:
                entry[n] = dict(max_us=r["max_us"], med_us=r["med_us"])
        if "v2_fp8_r1" in entry:
            for cand in ("v24_r1", "v24_pre_r1", "v24_m4_pre_r1",
                         "v25_base_r1", "v25_base_pre_r1", "v25_m4_r1", "v25_m4_pre_r1",
                         "v25_kouter_pre_r1", "v25_m4_kouter_pre_r1"):
                if cand in entry:
                    entry[f"save_{cand}_48L_ms"] = round(
                        N_LAYERS * (entry["v2_fp8_r1"]["max_us"] - entry[cand]["max_us"]) / 1e3, 2)
        if "composed_v2" in entry:
            for cand in ("composed_v24_pre", "composed_v24_m4_pre",
                         "composed_v25_pre", "composed_v25_m4_pre", "composed_v25_opt"):
                if cand in entry:
                    entry[f"save_{cand}_48L_ms"] = round(
                        N_LAYERS * (entry["composed_v2"]["max_us"] - entry[cand]["max_us"]) / 1e3, 2)
                    entry[f"{cand}_48L_ms"] = round(N_LAYERS * entry[cand]["max_us"] / 1e3, 2)
            entry["composed_v2_48L_ms"] = round(N_LAYERS * entry["composed_v2"]["max_us"] / 1e3, 2)
        S["per_set"][st] = entry
    return S


def print_summary(S: dict) -> None:
    print(f"== Track B2 Prefill MoE V2.5 bench: selftest_ok={S['selftest_ok']} ({S['selftest_count']} checks)",
          flush=True)
    for k, v in S["one_set"].items():
        print(f"   {k:16s}: max={v['max_us']} us, med={v['med_us']} us", flush=True)
    for st, d in S["per_set"].items():
        parts = [f"{k}={d[k]['max_us']}us" for k in PER_SET_REGIONS if k in d]
        for k in ("composed_v2_48L_ms", "composed_v25_pre_48L_ms", "composed_v25_m4_pre_48L_ms",
                  "composed_v25_opt_48L_ms", "save_composed_v25_pre_48L_ms",
                  "save_composed_v25_m4_pre_48L_ms", "save_composed_v25_opt_48L_ms",
                  "composed_v24_pre_48L_ms", "composed_v24_m4_pre_48L_ms",
                  "save_composed_v24_pre_48L_ms", "save_composed_v24_m4_pre_48L_ms"):
            if k in d:
                parts.append(f"{k}={d[k]}")
        print(f"   {st:12s}: " + ", ".join(parts), flush=True)
    for e in S["failed_selftests"] + S["errors"]:
        print(f"   ERROR {e}", flush=True)
    print("V24_MOE_SUMMARY " + json.dumps(S, default=str)[:2000], flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=int, default=16, choices=(16, 32), help="EP degree / core count (16 or 32)")
    ap.add_argument("--layers", default="1,15,40")
    ap.add_argument("--routings", default="uniform,text,hot,j148")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=1500.0)
    ap.add_argument("--deadline", type=float, default=7200.0)
    ap.add_argument("--prof-ranks", default="0,8")
    ap.add_argument("--regions", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--summarize", default=None)
    a = ap.parse_args()

    if a.summarize:
        print_summary(summarize(Path(a.summarize)))
        return 0

    import torch

    T = a.world * S_OWN
    out = common.out_dir()
    cores = common.job_cores(a.world)
    print(json.dumps(dict(probe="trackb2_v24_moe", world=a.world, T=T, cores=cores,
                          chips=common.chip_layout(cores), args=vars(a), env=common.env_meta())), flush=True)

    x_path = None
    if not a.synthetic:
        from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows
        x_path = Path(common.fresh_tmp("v24_x_")) / "x.pt"
        torch.save(text_proxy_rows(a.model_dir, min(T, 8192)).contiguous(), x_path)

    hb = Path(common.fresh_tmp("hb_v24moe_"))
    pack = dict(
        hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, warm=a.warm, label=f"v24_moe_ep{a.world}",
        cores=cores, x_path=str(x_path) if x_path else None, model_dir=a.model_dir, synthetic=a.synthetic,
        layers=[int(v) for v in a.layers.split(",") if v],
        routings=[v.strip() for v in a.routings.split(",") if v.strip()],
        prof_ranks=[int(v) for v in a.prof_ranks.split(",") if v],
        regions=[v.strip() for v in a.regions.split(",") if v.strip()],
        skip=[v.strip() for v in a.skip.split(",") if v.strip()],
    )
    t0 = time.time()
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, f"v24_moe_ep{a.world}", deadline_s=a.deadline)
    print(f"[v24_moe] rc={rc} after {time.time() - t0:.0f} s", flush=True)
    S = summarize(out)
    (out / SUMMARY_FILE).write_text(json.dumps(S, indent=1, default=str))
    print_summary(S)
    print(f"V24_MOE_EXIT {rc}", flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
