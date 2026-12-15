"""Plan 58 feasibility bench: PD_DECODE_8C's sharded QSA decode front today (`qsa_sharded.decode_front`, select
"radix", scores "nki") against the fused front (`ops/qsa_decode_front_pd.py`: K_F + kv all-gather + K_S), on device.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_front_pd [--iters 15] [--minutes 80]

4 ranks on one chip = PD_DECODE_8C's TP4 group: 2 KV heads x 2 shards, the real "kv" all-gather over the rank pairs
{0, 1} and {2, 3} (engine `_cells`, kv_shard = rank % 2), kv_shards 2, SINK block on. One QSA layer's pools per rank
(32,770 blocks: 8 sequences of 4,096 local blocks at 262k; ~1.2 GB, allocated and filled in-graph before any shape:
`qsa_sharded._fill_pools`), synthetic layer weights (probe_2chip.synth, `shard_qsa_weights(w, rank, 4)`).

S1, before any timing; every rank, both shards; any mismatch or error stops every rank (exit 1), printing both sides:
  shapes R 24 (8 x 3) / 8 (8 x 1) / 30 (10 x 3) x C 16k / 131k / 262k (NL 2,048 / 16,384 / 32,768), plus 24 x 16k
  with identical tables on both shards (exact cross-shard ties at every threshold); `seq_inputs`' row classes (exact
  ties, all-relu-zero rows, < 512 visible, position 0, blocks up to the pool's last, all-SINK padding, gaussian);
  one compiled region runs both chains on the same inputs; bitwise:
    P1      K_F's masked values (debug output) == `qsa_decode_scores`' (12 moving columns vs today's 4)
    values / gids  K_F's candidates == `qsa_topk512v`'s values and `select_masked4`'s gids of its ids, slot by slot
    groups / valid K_S's (after the real all-gather) == `select_masked4(radix, count_threshold_nki)`
  today's chain vs torch (its 262k form, 2 score launches + cat, has not run on device before): masked values == the
  host fp32 `_mask4` within `scores_tolerance` (same -1e30 mask), selection == the host stable top-k +
  `count_threshold` over the host all-gather (gloo) of the device's own values (same sets, open groups, tails).
  Then `front_pd_self_test` (the engine startup check of the switch commit) at the engine's 24 rows x 262k.
Whole front, at every timed shape before its timing: T0 and N0 outputs q, gate, groups, valid bit for bit.

Timing (rank 0's NRT system profile, every rank running the same calls; plan 34's k1 / k4: in-block per call =
(k4 - k1) / 3, k4 = 4 calls in one NEFF, each call's input + a data-dependent 0 of the previous call's last output,
every call's outputs returned). Order (deadline --minutes: the remaining regions are skipped, recorded):
  24 x 131k: T0 today's whole front (proj + writes + selection), T1 proj + writes, T2 scores (`decode_masked_nki`),
             T3 radix (24 rows padded to 32), T4 lgid + stack + kv all-gather + unpack, T5 count_pad + count, T6
             selection glue (gvalid, open group, groups, valid); N0 the fused front (`decode_front_pd`), N1 K_F, N2 K_S,
             N1a K_F scores only (live sink: masked values), N1b K_F select only (from HBM masked values)
  T0 / N0 at 24 x 262k / 16k / 64k, 8 x 131k, 30 x 131k; T2 / T3 / N1 / N2 at 24 x 262k; T0 / N0 at 8 and 30 rows
  x 16k / 64k / 262k.
Rule D1 (after the group, in the parent): neuronx-cc instruction counts of N1a + N1b == the full K_F's (MATMUL,
TENSOR_TENSOR, TENSOR_SCALAR, TENSOR_REDUCE, ScalarE COPY, CAST) at 24 x 131k / 262k.
Kill lines / flag / go (plan 58, frozen) and the predictions are evaluated in summary.json. Rows ->
$VIBESYS_ARTIFACTS_DIR/{s1,timing}.jsonl, summary.json. neuronx-cc runs with its working directory in a fresh temp
directory; a rank making no progress for --stall seconds stops the group (exit 124).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

NB = 32770                 # pool blocks per rank: 8 x 4,096 local blocks + NULL + SINK
N_LOCAL = 32768            # gid table entries (max_pos 262,144 / (kv_shards 2 x 4))
WORLD = 4
S1_SHAPES = [(24, 16384, True), (24, 16384, False), (8, 16384, True), (30, 16384, True), (24, 131072, True),
             (8, 131072, True), (30, 131072, True), (24, 262144, True), (8, 262144, True), (30, 262144, True)]
PIECES_131 = ("T0", "T1", "T2", "T3", "T4", "T5", "T6", "N0", "N1", "N2", "N1a", "N1b")
ORDER = ([(p, 24, 131072) for p in PIECES_131]
         + [(p, R, C) for R, C in ((24, 262144), (24, 16384), (24, 65536), (8, 131072), (30, 131072))
            for p in ("T0", "N0")]
         + [(p, 24, 262144) for p in ("T2", "T3", "N1", "N2")]
         + [(p, R, C) for R in (8, 30) for C in (16384, 65536, 262144) for p in ("T0", "N0")])
# plan 58's frozen prediction (ms per layer, in-block) and lines
PRED = dict(front_131k_today=1.81, front_131k_new=(1.08, 1.28), front_262k_today=2.28, front_262k_new=(1.29, 1.49),
            pieces_131k_new=dict(scores=0.13, top512=0.11, count=0.06, glue=0.03),
            pieces_262k_new=dict(scores=0.24, top512=0.21), today_pieces_131k=dict(scores=0.33, radix=0.23, count=0.12))
T0_REF_MS, T0_TOL = 1.81, 0.15
KILL3_MS, GO_131_MS, GO_262_MS = 0.30, 0.45, 0.70


# ------------------------------------------------------------------------------------------ timing
def sweep(rt, torch, fn, args, iters: int, warm: int, profile: bool, dry: bool = False) -> dict | None:
    """Device time of one compiled region (plan 34's device_sweep, one argument set): rank 0 profiles (NRT
    system_profile only), every rank runs the same synced calls (NRT queues at most 63 unsynced executions).
    dry (--dry-cpu): host wall time."""
    for _ in range(warm):
        rt.wait(fn(*args))
    if dry:
        t0 = time.time()
        for _ in range(iters):
            fn(*args)
        return dict(device_us=round(1e6 * (time.time() - t0) / iters, 1), launches=0, dry=True)
    if not profile:
        for _ in range(iters):
            rt.wait(fn(*args))
        return None
    root = Path(tempfile.mkdtemp(prefix="nprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    try:
        for _ in range(iters):
            rt.wait(fn(*args))
    finally:
        runtime.stop_profiling()
    try:
        sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
        if len(sessions) != 1:
            raise RuntimeError(f"expected one profile session under {root}, found {len(sessions)}")
        export = root / "trace.json"
        subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json",
                        "--ignore-device-profile", "--system-trace-filter-event-type", "nc_exec_running",
                        "--output-file", str(export), "--disable-ui", "--force"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=900)
        ex = rt.device_executions(export)
        if not ex or len(ex) % iters:
            raise RuntimeError(f"{len(ex)} executions in the profile is not a multiple of {iters}")
        k = len(ex) // iters
        calls = sorted(sum(ms for _, ms, _ in ex[c * k:(c + 1) * k]) for c in range(iters))
        return dict(device_us=round(1e3 * statistics.median(calls), 2), min_us=round(1e3 * calls[0], 2),
                    p90_us=round(1e3 * calls[int(0.9 * (iters - 1))], 2), launches=k)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------ rank
def _sim_kernels(FP, SH):
    """--dry-cpu: every NKI kernel the bench launches through `nki.simulate` (torch in, torch out)."""
    import ml_dtypes
    import nki
    import numpy as np
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_count_nki as KC
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk512v

    def to_np(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return t.contiguous().numpy()

    def to_t(a):
        a = np.asarray(a)
        if a.dtype == ml_dtypes.bfloat16:
            return torch.from_numpy(a.view(np.uint16).copy()).view(torch.bfloat16)
        return torch.from_numpy(np.ascontiguousarray(a))

    class Sim:
        def __init__(self, k):
            self.k = nki.simulate(nki.jit(k))

        def __getitem__(self, grid):
            def call(*args):
                out = self.k[grid](*[to_np(a) for a in args])
                return tuple(to_t(o) for o in out) if isinstance(out, (tuple, list)) else to_t(out)
            return call

    FP._KERNELS = {n: Sim(getattr(KF, n)) for n in FP.ENTRIES}
    SH._DECODE_NKI = {"scores": Sim(DK.qsa_decode_scores), "topkv": Sim(qsa_topk512v)}
    SH._COUNT_NKI = {b: Sim(KC.KERNELS[b]) for b in SH.NKI_GID_BITS}


def rank_main(rank: int, world: int, pack) -> None:
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_2chip import device_memory
    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import synth
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import _cells
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp(f"qfpd_r{rank}_"))  # neuronx-cc writes its log into the working directory
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):  # every region re-traces the same few functions at new shapes
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    beat = common.Beat(pack["hb"], rank)
    out = Path(pack["out"])
    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    kvg = _cells(world, 2, rank)
    shard = rank % 2
    dry = pack["dry"]
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    NB, N_LOCAL, S1_SHAPES, ORDER = pack["nb"], pack["n_local"], pack["s1_shapes"], pack["order"]
    iters, warm, t_end = pack["iters"], pack["warm"], pack["t_end"]
    if dry:  # CPU rehearsal of the bench's logic: the NKI simulator stands in for every kernel
        _sim_kernels(FP, SH)
    K = SH.K_SEL

    def put(name, row):
        row = dict(row, rank=rank, shard=shard, core=core, t=round(time.time(), 1))
        with open(out / f"{name}.r{rank}.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(f"{name.upper()} r{rank} " + json.dumps(row, default=str)[:1500], flush=True)

    def agree(ok: bool) -> bool:
        t = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return bool(t.item())

    def ag(x):
        return fc.all_gather_tensor(x, 0, kvg)

    def ag_host(x):
        parts = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(parts, x.contiguous(), group=kvg)
        return torch.cat(parts, 0)

    # ---- pools first (HBM sized before any shape), filled in-graph; weights, tables
    beat("pools")
    put("env", dict(stage="before_pools", mem=device_memory(core), kernel_sha256=FP.kernel_sha256(),
                    source_hash=FP.source_hash(), env=common.env_meta()))
    cache = Q.new_cache(NB, 1, device=dev)
    SH._fill_pools({k: cache[k] for k in ("k", "v", "comp")}, cc)
    ck = synth.SyntheticCheckpoint()
    p = "model.language_model.layers.3.self_attn"
    wf = {n: ck.get(f"{p}.{n}.weight", torch.bfloat16) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm",
                                                                  "k_norm")}
    wf["idx_qk"] = ck.get(f"{p}.indexer.index_qk_proj.weight", torch.bfloat16)
    wf["idx_q_ln"] = ck.get(f"{p}.indexer.q_layernorm.weight", torch.bfloat16)
    wf["idx_k_ln"] = ck.get(f"{p}.indexer.k_layernorm.weight", torch.bfloat16)
    w = {k: v.to(dev) for k, v in Q.prepare_qsa_weights(Q.shard_qsa_weights(wf, rank, 4)).items()}
    tab = Q.make_rope_table(262144 + 64).to(dev)
    gid = SH.gid_table(N_LOCAL, shard).to(dev)
    sh_t = torch.tensor([shard], dtype=torch.int64).to(dev)
    comp_host = cache["comp"].cpu()
    put("env", dict(stage="after_pools", mem=device_memory(core)))
    if not agree(True):
        raise SystemExit(1)

    # ================================================================================== S1
    def s1_fn(q, cp, bt, pp, g, s):
        R = q.shape[0]
        NL = bt.shape[-1] * SH.GPB
        new = FP.front_select(q, cp, bt, pp, g, ag, dbg=True)
        masked = SH.decode_masked_nki(q, cp, bt, pp, g[:NL])
        lv, li = SH._topk_radix_vi32(masked, K)
        groups, valid = SH.select_masked4(masked, pp.view(R, 1), s, lambda x, k: (lv, li), ag, SH.count_threshold_nki)
        return new + (groups, valid, masked, lv, li)

    def s1_shape(R, C, roll):
        L = FP.rows_per_seq(R)
        q, lbt, pos = FP.seq_inputs(R, L, C, NB, seed=R + C)
        if roll and shard:
            lbt = torch.roll(lbt, 7, dims=1)
        NL = lbt.shape[1] * SH.GPB
        res = dict(R=R, C=C, L=L, roll=roll)
        t0 = time.time()
        o = [t.cpu() for t in cc(s1_fn)(q.to(dev), cache["comp"], lbt.to(dev), pos.to(dev), gid, sh_t)]
        res["first_call_s"] = round(time.time() - t0, 1)
        groups_n, vmask_n, cand, masked_n, groups_t, valid_t, masked_t, lv, li = o
        bad = FP.compare((groups_n, vmask_n, cand, masked_n), (groups_t, valid_t, masked_t, lv, li), shard)
        res.update({f"bad_row_{k}": v for k, v in bad.items()})
        res["masked_bitwise_mismatch"] = int((masked_n.reshape(R, NL).view(torch.int32)
                                              != masked_t.reshape(R, NL).view(torch.int32)).sum())
        detail = {}
        for what, r in bad.items():
            if r is not None:
                got = {"groups": groups_n, "valid": vmask_n, "values": cand[0], "gids": cand[1],
                       "masked": masked_n}[what].reshape(R, -1)[r]
                want = {"groups": groups_t, "valid": valid_t.to(torch.bfloat16), "values": lv,
                        "gids": FP.lgid_of(li, shard), "masked": masked_t}[what].reshape(R, -1)[r]
                d = (got.float() != want.float()).nonzero().flatten()[:12].tolist()
                detail[what] = dict(row=r, cols=d, kernel=got.flatten()[d].tolist(), today=want.flatten()[d].tolist())
        res["detail"] = detail
        # today's chain vs torch: scores within the fp32 summation-order bound, same mask; selection sets
        want = SH._mask4(Q.indexer_scores(q[:, None], Q.gather_context(comp_host, lbt)), pos.view(R, 1),
                         SH.gid_table(N_LOCAL, shard)[:NL])[:, 0]
        tol = SH.scores_tolerance(q, comp_host, lbt)[:, 0]
        mt = masked_t.reshape(R, NL)
        negw = want == Q._NEG
        res["today_mask_equal"] = bool(torch.equal(negw, mt == Q._NEG))
        res["today_scores_within_tol"] = bool(((mt - want).abs() <= tol).all())
        res["today_scores_bitwise_mismatch_vs_torch"] = int((mt != want).sum())
        gs_c, vs_c = SH.select_masked4(mt.view(R, 1, NL), pos.view(R, 1), torch.tensor([shard]), SH._topk_stable_vi32,
                                       ag_host, SH.count_threshold)
        sd, sc = SH._selected_sets(groups_t, valid_t), SH._selected_sets(gs_c, vs_c)
        res["today_sets_bad_rows"] = [r for r in range(R) if sd[r] != sc[r]][:8]
        res["selected_max"] = max(len(x[0]) for x in sc)
        res["ok"] = (all(v is None for v in bad.values()) and res["today_mask_equal"]
                     and res["today_scores_within_tol"] and not res["today_sets_bad_rows"])
        return res

    s1_ok = True
    for R, C, roll in S1_SHAPES:
        beat(f"S1 R{R} C{C} roll{roll}")
        try:
            res = s1_shape(R, C, roll)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res = dict(R=R, C=C, roll=roll, ok=False, error=f"{type(e).__name__}: {str(e)[-2000:]}")
        put("s1", res)
        if not agree(res["ok"]):
            s1_ok = False
            break
    if s1_ok:
        beat(f"S1 front_pd_self_test 24 x {N_LOCAL * 8}")
        try:
            st = FP.front_pd_self_test(dev, N_LOCAL, rows=24, compile_fn=cc, log=print,
                                       dv={k: cache[k] for k in ("k", "v", "comp")})
            res = dict(check="front_pd_self_test", ok=True, stats=st)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res = dict(check="front_pd_self_test", ok=False, error=f"{type(e).__name__}: {str(e)[-3000:]}")
        put("s1", res)
        s1_ok = agree(res["ok"])
    if not s1_ok:
        beat("S1 FAILED: stopping before timing (kill line 1)")
        raise SystemExit(3)

    # ================================================================================== timing
    def zero_of(t):
        """A [1] tensor equal to 0, data-dependent on t (|t| < 3e38 everywhere here): orders chained calls."""
        return (t.reshape(-1)[:1].float().abs() > 3.0e38)

    def chain(f, dep_arg, last):
        """k4: 4 calls of f in one region; call i + 1's argument dep_arg + a 0 of call i's output `last`."""
        def fn(*args):
            args, outs = list(args), []
            for _ in range(4):
                o = f(*args)
                o = o if isinstance(o, tuple) else (o,)
                outs.extend(o)
                a = args[dep_arg]
                args[dep_arg] = a + zero_of(o[last]).to(a.dtype)
            return tuple(outs)
        return fn

    def sel_tail(lv, li, lgid, thr, on, g_star, pos, s):
        """select_masked4 after its top-k, all-gather and count (T6)."""
        B, Tq, _ = lv.shape
        p1 = pos.view(B, 1).to(torch.int32) + 1
        og = torch.bitwise_right_shift(p1, 2)
        s32 = s.to(torch.int32)
        gvalid = (lv > thr) | ((lv == thr) & on & (lgid <= g_star))
        shf = SH.KV_SHARDS.bit_length() - 1
        og_local = torch.bitwise_and(torch.bitwise_right_shift(og, shf), -SH.GPB) + torch.bitwise_and(og, SH.GPB - 1)
        own = torch.bitwise_and(torch.bitwise_right_shift(og, 3), SH.KV_SHARDS - 1) == s32.view(1, 1)
        tail = torch.where(own, torch.bitwise_and(p1, Q.RATIO - 1), 0)
        groups = torch.cat([torch.where(gvalid, li, 0), og_local[..., None]], dim=-1)
        lim = torch.cat([gvalid.to(torch.int32) * Q.RATIO, tail[..., None]], dim=-1)
        slot = torch.arange(Q.RATIO, device=lv.device, dtype=torch.int32)
        return groups, (slot < lim[..., None]).reshape(B, Tq, (K + 1) * Q.RATIO)

    def lgid_pack(lv, li, s):
        lgid = (li + (SH.KV_SHARDS - 1) * torch.bitwise_and(li, -SH.GPB)
                + s.to(torch.int32).view(1, 1, 1) * SH.GPB).to(torch.float32)
        cv, cg = SH._gather_candidates(lv, lgid, ag)
        return cv, cg, lgid

    def timing_inputs(R, C):
        g = torch.Generator().manual_seed(1000 + R + C)
        L = FP.rows_per_seq(R)
        NLB = C // SH.TOK_PER_SB
        nseq = R // L
        perm = torch.randperm(NB - 6, generator=g) + 6
        lbt = torch.empty(R, NLB, dtype=torch.int32)
        pos = torch.empty(R, dtype=torch.int64)
        for b in range(nseq):
            row = perm[(torch.arange(NLB) + b * NLB) % (NB - 6)].to(torch.int32)
            row = torch.roll(row, 13 * shard)
            p0 = C - 3 - int(torch.randint(0, 2048, (1,), generator=g))
            for j in range(L):
                lbt[b * L + j], pos[b * L + j] = row, p0 + j
        x = (torch.randn(R, 2560, generator=g) * 0.5).to(torch.bfloat16)
        q_idx = torch.randn(R, Q.IDX_HEADS, Q.IDX_DIM, generator=g).to(torch.bfloat16)
        return dict(x=x.to(dev), lbt=lbt.to(dev), pos=pos.to(dev), pos32=pos.to(torch.int32).to(dev),
                    q_idx=q_idx.to(dev), L=L)

    shapes = {}
    fronts = {}

    def shape_state(R, C):
        """Inputs of (R, C) and the intermediate tensors today's pieces read (computed once on the device)."""
        if (R, C) in shapes:
            return shapes[(R, C)]
        d = timing_inputs(R, C)
        NL = C // SH.TOK_PER_SB * SH.GPB

        def mids(q, cp, bt, pp, g, s):
            masked = SH.decode_masked_nki(q, cp, bt, pp, g[:NL])
            lv, li = SH._topk_radix_vi32(masked, K)
            cv, cg, lgid = lgid_pack(lv, li, s)
            thr, on, gs = SH.count_threshold_nki(cv, cg, SH._gid_bits(NL))
            cand = FP.kernel(f"qsa_dec_front_l{d['L']}")[FP.PROGRAMS](*FP.kf_args(q, cp, bt, pp, g))
            return masked, lv, li, cv, cg, lgid, thr, on, gs, cand, ag(cand)

        m = cc(mids)(d["q_idx"], cache["comp"], d["lbt"], d["pos"], gid, sh_t)
        d.update(zip(("masked", "lv", "li", "cv", "cg", "lgid", "thr", "on", "gs", "cand", "cand_all"), m))
        shapes.clear()  # one shape's intermediates at a time
        shapes[(R, C)] = d
        return d

    def piece(name, R, C):
        """(fn, args, dep_arg, last) of a timed piece at (R, C)."""
        d = shape_state(R, C)
        L = d["L"]
        xa = (d["x"], w, cache, tab, d["pos"], d["lbt"], sh_t, gid)
        g_first = lambda pp: ((pp.long() + 1) // Q.RATIO - 1).clamp_min(0)  # noqa: E731
        if name == "T0":
            return (lambda x, ww, c, tb, pp, bt, s, g: SH.decode_front(x, ww, c, tb, pp, bt, s, ag=ag, gid_tab=g,
                                                                       select_impl="radix", scores_impl="nki"),
                    xa, 0, 2)
        if name == "N0":
            return (lambda x, ww, c, tb, pp, bt, s, g: FP.decode_front_pd(x, ww, c, tb, pp, bt, s, ag=ag, gid_tab=g),
                    xa, 0, 2)
        if name == "T1":
            return (lambda x, ww, c, tb, pp, bt, s: SH._project_write(x, ww, c, tb, pp, pp.view(-1, 1), bt, s, None,
                                                                      g_first(pp), 1, pp.long() + 1),
                    xa[:7], 0, 2)
        if name == "T2":
            NL = d["lbt"].shape[1] * SH.GPB
            return (lambda q, cp, bt, pp, g: SH.decode_masked_nki(q, cp, bt, pp, g[:NL]),
                    (d["q_idx"], cache["comp"], d["lbt"], d["pos"], gid), 0, 0)
        if name == "T3":
            return (lambda m: SH._topk_radix_vi32(m, K), (d["masked"],), 0, 1)
        if name == "T4":
            return lgid_pack, (d["lv"], d["li"], sh_t), 0, 1
        if name == "T5":
            NL = d["lbt"].shape[1] * SH.GPB
            return (lambda cv, cg: SH.count_threshold_nki(cv, cg, SH._gid_bits(NL)), (d["cv"], d["cg"]), 0, 0)
        if name == "T6":
            return sel_tail, (d["lv"], d["li"], d["lgid"], d["thr"], d["on"], d["gs"], d["pos"], sh_t), 0, 0
        if name == "N1":
            return (lambda q, cp, bt, g, pp: FP.kernel(f"qsa_dec_front_l{L}")[FP.PROGRAMS](q, cp, bt, g, pp),
                    (d["q_idx"], cache["comp"], d["lbt"], gid, d["pos32"]), 0, 0)
        if name == "N2":
            return (lambda c1, ca, pp, g: FP.kernel("qsa_dec_count_emit")[FP.PROGRAMS](c1, ca, pp, g),
                    (d["cand"], d["cand_all"], d["pos32"], gid), 0, 0)
        if name == "N1a":
            if L != 3:
                return None
            return (lambda q, cp, bt, g, pp: FP.kernel("qsa_dec_front_l3_scores")[FP.PROGRAMS](q, cp, bt, g, pp),
                    (d["q_idx"], cache["comp"], d["lbt"], gid, d["pos32"]), 0, 0)
        if name == "N1b":
            return (lambda m, g: FP.kernel("qsa_dec_front_sel")[FP.PROGRAMS](m.reshape(m.shape[0], -1), g),
                    (d["masked"], gid), 0, 0)
        raise KeyError(name)

    def whole_front_check(R, C, f_t0, f_n0, args):
        """T0 vs N0 outputs: (q, gate) bit for bit, (groups, valid) bit-exact set + exact open group / tail."""
        a = [t.cpu() for t in f_t0(*args)]
        b = [t.cpu() for t in f_n0(*args)]
        res = dict(check="whole_front", R=R, C=C)
        for what, x, y in zip(("q", "gate"), a[:2], b[:2]):
            bf = x.dtype == torch.bfloat16
            same = x.shape == y.shape and x.dtype == y.dtype and (
                torch.equal(x.view(torch.int16), y.view(torch.int16)) if bf else torch.equal(x, y))
            res[what] = bool(same)
        bad_g, bad_v = FP.sel_set_bad(b[2], b[3], a[2], a[3])
        res["groups"] = (a[2].shape == b[2].shape and bad_g is None)
        res["valid"] = (a[3].shape == b[3].shape and b[3].dtype == torch.bfloat16 and bad_v is None)
        res["ok"] = all(res[k] for k in ("q", "gate", "groups", "valid"))
        return res

    for name, R, C in ORDER:
        if not agree(time.time() < t_end):
            put("timing", dict(piece=name, R=R, C=C, skipped="deadline"))
            continue
        for kind in ("k1", "k4"):
            tag = f"{name}_R{R}_C{C}_{kind}"
            beat(f"{tag}: compile + first call")
            row = dict(piece=name, R=R, C=C, kind=kind)
            meas, ok = None, True
            try:
                spec = piece(name, R, C)
                if spec is None:
                    put("timing", dict(row, skipped="n/a"))
                    break
                f0, args, dep, last = spec
                fn = cc(f0 if kind == "k1" else chain(f0, dep, last))
                t0 = time.time()
                rt.wait(fn(*args))
                row["first_call_s"] = round(time.time() - t0, 1)
                if kind == "k1" and name in ("T0", "N0"):
                    fronts[(name, R, C)] = (fn, args)
                    if ("T0", R, C) in fronts and ("N0", R, C) in fronts:
                        chk = whole_front_check(R, C, fronts[("T0", R, C)][0], fronts[("N0", R, C)][0], args)
                        put("s1", chk)
                        ok = chk["ok"]
                        fronts.clear()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                row["error"] = f"{type(e).__name__}: {str(e)[-1500:]}"
                ok = False
            if not agree(ok):
                put("timing", dict(row, error=row.get("error", "another rank failed or whole-front mismatch")))
                if name in ("T0", "N0") and "error" not in row:
                    beat("whole-front mismatch: stopping (kill line 1)")
                    raise SystemExit(3)
                break
            beat(f"{tag}: sweep")
            try:
                meas = sweep(rt, torch, fn, args, iters, warm, profile=rank == 0, dry=dry)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                row["error"] = f"sweep: {type(e).__name__}: {str(e)[-1500:]}"
            agree(True)
            if rank == 0:
                put("timing", dict(row, **(meas or {})))
    put("env", dict(stage="end", mem=device_memory(core)))
    beat("done")


# ------------------------------------------------------------------------------------------ parent
def d1_counts() -> dict:
    """Rule D1: neuronx-cc instruction counts of the full K_F vs its ablations N1a (scores) + N1b (select)."""
    import re

    import ml_dtypes
    import nki
    import numpy as np  # noqa: F401
    import torch
    from nki.framework.compiled import StandaloneKernel

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd_nki as KF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    SH.configure(2, sink=True)
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

    def npy(t):
        return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 \
            else t.contiguous().numpy()

    def counts(fn, args):
        d = common.fresh_tmp("qfpd_d1_")
        cwd = os.getcwd()
        os.chdir(d)
        try:
            k = nki.jit(fn)._to_subclass(StandaloneKernel, target="trn2", _enable_simulation=False,
                                         _executor=lambda *a, **kw: None, artifacts_dir=d)
            k[2](*[npy(a) for a in args])
        finally:
            os.chdir(cwd)
        txt = Path(d, "nc00/sg00/instruction_stats.txt").read_text()
        out = {}
        for name, n in re.findall(r"│\s*([A-Z_0-9()x]+)\s*│\s*(\d+)\s*│", txt):
            out[name] = out.get(name, 0) + int(n)
        return out

    res = {}
    for C in (131072, 262144):
        R = 24
        g = torch.Generator().manual_seed(0)
        NLB = C // SH.TOK_PER_SB
        a = [torch.randn(R, 4, 128, generator=g).to(torch.bfloat16), torch.zeros(NB, 8, 128, dtype=torch.bfloat16),
             torch.randint(2, NB, (R, NLB), generator=g, dtype=torch.int32), SH.gid_table(N_LOCAL, 1),
             torch.randint(0, C, (R,), generator=g).to(torch.int32)]
        full = counts(KF.qsa_dec_front_l3, a)
        sc = counts(KF.qsa_dec_front_l3_scores, a)
        sel = counts(KF.qsa_dec_front_sel, [torch.randn(R, NLB * 8), a[3]])
        ops = ("MATMUL", "TENSOR_TENSOR", "TENSOR_SCALAR", "TENSOR_REDUCE", "COPY", "CAST")  # COPY: ScalarE
        res[str(C)] = dict(full=full, scores=sc, select=sel,
                           ok=all(sc.get(o, 0) + sel.get(o, 0) == full.get(o, 0) for o in ops))
    return res


def _rows(out: Path, name: str) -> list:
    rows = []
    for f in sorted(out.glob(f"{name}.r*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows


def summarize(out: Path, rc: int, d1: dict) -> dict:
    s1 = _rows(out, "s1")
    tim = [r for r in _rows(out, "timing") if r.get("rank") == 0]
    by = {(r["piece"], r["R"], r["C"], r["kind"]): r.get("device_us") for r in tim if "kind" in r}

    def ms(piece, R, C):
        k1, k4 = by.get((piece, R, C, "k1")), by.get((piece, R, C, "k4"))
        return dict(k1_ms=None if k1 is None else round(k1 / 1e3, 4),
                    inblock_ms=None if k1 is None or k4 is None else round((k4 - k1) / 3e3, 4))

    table = {f"{p}_R{R}_C{C}": ms(p, R, C) for p, R, C in ORDER}

    def ib(p, R, C):
        return table.get(f"{p}_R{R}_C{C}", {}).get("inblock_ms")

    s1_ok = bool(s1) and all(r.get("ok") for r in s1) and any(r.get("check") == "front_pd_self_test" for r in s1)
    t0_131, n0_131 = ib("T0", 24, 131072), ib("N0", 24, 131072)
    t0_262, n0_262 = ib("T0", 24, 262144), ib("N0", 24, 262144)
    save_131 = None if t0_131 is None or n0_131 is None else round(t0_131 - n0_131, 4)
    save_262 = None if t0_262 is None or n0_262 is None else round(t0_262 - n0_262, 4)
    t2, n1a = ib("T2", 24, 131072), ib("N1a", 24, 131072)
    split = {p: ib(p, 24, 131072) for p in ("T1", "T2", "T3", "T4", "T5", "T6")}
    known = [v for v in split.values() if v is not None]
    lines = {
        "kill1_s1": "pass" if s1_ok else "FAIL",
        "kill2_t0_reproduces_1.81": None if t0_131 is None else
        ("pass" if abs(t0_131 - T0_REF_MS) <= T0_TOL * T0_REF_MS else "FAIL"),
        "kill3_saving_131k_ge_0.30": None if save_131 is None else ("pass" if save_131 >= KILL3_MS else "FAIL"),
        "kill4_n1a_le_0.6_t2": None if t2 is None or n1a is None else ("pass" if n1a <= 0.6 * t2 else "FAIL"),
        "flag5_n0_262k_gt_t0_131k": None if n0_262 is None or t0_131 is None else bool(n0_262 > t0_131),
        "go": None if save_131 is None or save_262 is None else bool(save_131 >= GO_131_MS and save_262 >= GO_262_MS),
    }
    summ = dict(rc=rc, s1_ok=s1_ok, s1_rows=len(s1), lines=lines, saving_131k_ms=save_131, saving_262k_ms=save_262,
                today_split_131k=dict(split, sum_pieces=round(sum(known), 4) if known else None, T0=t0_131),
                new_131k=dict(N0=n0_131, N1=ib("N1", 24, 131072), N2=ib("N2", 24, 131072), N1a=n1a,
                              N1b=ib("N1b", 24, 131072)),
                new_vs_pred=dict(front_131k=(n0_131, PRED["front_131k_new"]),
                                 front_262k=(n0_262, PRED["front_262k_new"]),
                                 front_16k=ib("N0", 24, 16384), front_64k=ib("N0", 24, 65536)),
                pred=PRED, d1=d1, table=table,
                errors=[r for r in _rows(out, "timing") if r.get("error")][:20],
                skipped=[f"{r['piece']}_R{r['R']}_C{r['C']}" for r in tim if r.get("skipped")])
    return summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=78.0, help="no new timed region after this (from the start)")
    ap.add_argument("--stall", type=float, default=900.0, help="stall timeout (s): no rank progress -> exit 124")
    ap.add_argument("--dry-cpu", action="store_true", help="CPU rehearsal: simulated kernels, 16k shapes, no device")
    a = ap.parse_args()
    t_start = time.time()
    out = common.out_dir()
    hb = Path(common.fresh_tmp("qfpd_hb_"))
    if a.dry_cpu:
        cores = list(range(WORLD))
        order = [(p, R, 16384) for p, R, C in ORDER[:len(PIECES_131) + 2]]
        pack = dict(nb=600, n_local=2048, s1_shapes=[(24, 16384, True), (24, 16384, False), (8, 16384, True)],
                    order=order)
    else:
        cores = common.job_cores(WORLD)
        pack = dict(nb=NB, n_local=N_LOCAL, s1_shapes=S1_SHAPES, order=ORDER)
    pack.update(hb=str(hb), out=str(out), iters=a.iters, warm=a.warm, t_end=t_start + 60 * a.minutes,
                dry=a.dry_cpu)
    print(f"plan 58 bench: cores {cores}, iters {a.iters}, deadline {a.minutes} min, stall {a.stall} s", flush=True)
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, "qsa_front_pd",
                              deadline_s=60 * (a.minutes + 6))
    try:
        d1 = d1_counts()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        d1 = dict(error=f"{type(e).__name__}: {str(e)[-800:]}")
    summ = summarize(out, rc, d1)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print("SUMMARY " + json.dumps({k: summ[k] for k in ("rc", "s1_ok", "lines", "saving_131k_ms", "saving_262k_ms",
                                                         "today_split_131k", "new_131k", "new_vs_pred", "d1")},
                                  default=str), flush=True)
    if not summ["s1_ok"]:
        return 1
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    common.main_guard(main)
