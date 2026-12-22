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
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_scores_contig_nki as KFC
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_count_nki as KC
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_main_nki as DKM
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded_decode_nki as DK
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa_decode_select_nki import qsa_topk512v

    def to_np(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            dt = getattr(ml_dtypes, "float8_e4m3", ml_dtypes.float8_e4m3fn)
            return t.contiguous().view(torch.uint8).numpy().view(dt)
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
    FP._KERNELS.update({n: Sim(getattr(KFC, n)) for n in FP.CONTIG_ENTRIES})
    SH._DECODE_NKI = {"scores": Sim(DK.qsa_decode_scores), "topkv": Sim(qsa_topk512v)}
    SH._DECODE_NKI_MAIN = {"scores": Sim(DKM.qsa_decode_scores)}  # today's chain: qsa_decode_attn "nki"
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


def run_r96_ab(iters: int, warm: int, dry: bool, contexts: tuple[int, ...] = (131072, 262144)) -> int:
    """Fast 1-core silicon A/B for GO #1 (K_F contig `_select_v4`: k2=576/640/768, per-tile fallback, dbl_p1, R3)
    and GO #3 (K_S V3 vs single-pass Radix-3 V4 at R=96, L=4), plus `ok` fallback trigger rate probes."""
    if not dry:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        if "NEURON_RT_VISIBLE_CORES" not in os.environ:
            cores = common.job_cores(1)
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp("qfpd_r96_ab_"))
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    if dry:
        _sim_kernels(FP, SH)
        contexts = (16384,)
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    out = common.out_dir()

    R, L = 96, 4
    nseq = R // L  # 24
    R_l1 = nseq    # 24 (MTP pass 2/3)
    max_c = max(contexts)
    max_nlb = max_c // SH.TOK_PER_SB
    max_nl = max_nlb * SH.GPB
    shard = 1
    gid_full = SH.gid_table(max_nl, shard)

    print(f"=== GO #1 + GO #3 1-Core Silicon A/B (R={R}, L={L}, contexts={contexts}, dry={dry}) ===", flush=True)

    # Build FP8 `comp_slot` slabs on CPU then transfer once (~109 MB at 262k):
    #   - `cs_gauss`: distinct random FP8 keys across all 24 seqs x max_nlb blocks
    #   - `cs_prompt`: realistic repeated-prefix FP8 mix + seq 2 has 450 high-score + 200 tied rank-512 blocks
    #                  (total 650 -> fails k2=576 and k2=640, PASSES k2=768 with 0 fallback trips!)
    #   - `cs_1tile`: identical to `cs_gauss` except seq 20 (rows 80..83 -> prog 1 tile 4 ONLY) has 800 exact ties
    #                 in top-512 -> guaranteed 1-tile fallback on all of 576/640/768 (isolates 6x per-tile speedup!)
    g = torch.Generator().manual_seed(2026)
    q_l4 = (torch.randn(R, 4, 128, generator=g) * 0.6).to(torch.bfloat16)
    q_l1 = q_l4[::L].contiguous()
    seq_slots = torch.arange(1, nseq + 1, dtype=torch.int32)

    base_vocab = (torch.randn(64, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs_gauss = (torch.randn(nseq + 2, max_nlb, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs_gauss[0] = 0
    cs_prompt = cs_gauss.clone()
    rep_mask = torch.rand(nseq, max_nlb, generator=g) < 0.15
    rep_ids = torch.randint(0, 32, (nseq, max_nlb), generator=g)
    for b in range(nseq):
        idx_b = rep_mask[b].nonzero().flatten()
        if idx_b.numel() > 0:
            cs_prompt[b + 1, idx_b] = base_vocab[rep_ids[b, idx_b]]
    # Inject a deterministic 200-way FP8 tie straddling rank 512 on seq 2 (row 8) so 576/640 trigger fallback & 768 stays fast:
    k_s2_dir = q_l4[8, 0].float().sign().clamp(min=-1.0, max=1.0)
    k_s2_dir = torch.where(k_s2_dir == 0, torch.ones_like(k_s2_dir), k_s2_dir)
    # 57 blocks * 8 groups = 456 strictly above (~14.0), followed by 25 blocks * 8 groups = 200 exact ties (~7.0) -> 656
    # Use distinct small noise on the 456 high blocks so they don't tie each other, and identical FP8 on the 200 tied groups.
    k_hi_s2 = (k_s2_dir.view(1, 1, 128) * 2.5 + torch.randn(57, 8, 128, generator=g) * 0.15).clamp(-200.0, 200.0)
    cs_prompt[3, :57] = k_hi_s2.to(torch.float8_e4m3fn)
    cs_prompt[3, 57:82] = (k_s2_dir * 1.25).to(torch.float8_e4m3fn).view(1, 1, 128).expand(25, 8, 128)

    cs_1tile = cs_gauss.clone()
    k_s20_dir = q_l4[83, 0].float().sign().clamp(min=-1.0, max=1.0)
    k_s20_dir = torch.where(k_s20_dir == 0, torch.ones_like(k_s20_dir), k_s20_dir)
    # 100 blocks * 8 groups = 800 exact ties (~11.0) on seq 20 (rows 80..83 -> prog 1 tile 4 only!) -> >768
    cs_1tile[21, :100] = (k_s20_dir * 2.0).to(torch.float8_e4m3fn).view(1, 1, 128).expand(100, 8, 128)

    cs_d = {
        "gauss": cs_gauss.to(dev),
        "prompt_rep": cs_prompt.to(dev),
        "one_tile_tie": cs_1tile.to(dev),
    }
    q4_d = q_l4.to(dev)
    q1_d = q_l1.to(dev)
    ss_d = seq_slots.to(dev)

    def _zero_of(t):
        """XLA-unfoldable zero dependent on `t` (prevents CSE/DCE across chained calls)."""
        return (t.reshape(-1)[:1].float().abs() > 3.0e38)

    def _bench_chain(fn_once, args, dep_arg_idx, dep_fn, label):
        f1 = cc(fn_once)

        def f4(*a):
            cur = list(a)
            outs = []
            for _ in range(4):
                o = fn_once(*cur)
                outs.extend(o if isinstance(o, tuple) else (o,))
                cur[dep_arg_idx] = dep_fn(cur[dep_arg_idx], o)
            return tuple(outs)

        f4_c = cc(f4)
        m1 = sweep(rt, torch, f1, args, iters, warm, profile=not dry, dry=dry)
        m4 = sweep(rt, torch, f4_c, args, iters, warm, profile=not dry, dry=dry)
        ib = round((m4["device_us"] - m1["device_us"]) / 3.0, 2)
        print(f"  {label:<38s} | k1={m1['device_us']:7.2f} us | in_blk={ib:7.2f} us (p90={m1.get('p90_us', 0):7.2f})",
              flush=True)
        return dict(label=label, k1_us=m1["device_us"], k4_us=m4["device_us"], in_blk_us=ib)

    results = dict(s1={}, probes={}, kf={}, sel={}, ks={})

    # ---- [1/4] & [2/4] S1 Bit-Exactness + `ok` Fallback Trigger Rate Probes
    print("\n[1/4] & [2/4] S1 Parity + `ok` Fallback Trigger Rate Probes (R=96, L=4, FP8 comp_slot):", flush=True)
    for C in contexts:
        NL = C // 8
        gid_d = gid_full[:NL].contiguous().to(dev)
        pos4 = torch.tensor([C - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L)], dtype=torch.int32)
        pos4_d = pos4.to(dev)

        # Fallback-OFF `ok` probes on all 3 distributions
        for dist_name, csd in cs_d.items():
            row_p = {}
            for k2_tag in ("576", "640", "768"):
                k_pr = FP.kernel(f"qsa_dec_front_contig_l4_probe_{k2_tag}")[FP.PROGRAMS]
                fn_pr = cc(lambda q_, cs_, ss_, g_, p_, _k=k_pr: _k(q_, cs_, ss_, g_, p_))
                _, ok_t = fn_pr(q4_d, csd, ss_d, gid_d, pos4_d)
                ok_c = ok_t.cpu().flatten()
                n_fail = int((ok_c == 0.0).sum().item())
                row_p[k2_tag] = dict(fail_rows=n_fail, triggers_fb=(n_fail > 0))
            results["probes"][f"C{C}_{dist_name}"] = row_p
            print(f"  probe C={C:6d} {dist_name:<12s} | fail_rows/96: "
                  f"k2=576 -> {row_p['576']['fail_rows']:2d} | "
                  f"k2=640 -> {row_p['640']['fail_rows']:2d} | "
                  f"k2=768 -> {row_p['768']['fail_rows']:2d}", flush=True)

        # S1 bitwise check across all 4 contig arms on `one_tile_tie` (exercises BOTH fast path AND per-tile fallback!)
        ref_k = FP.kernel("qsa_dec_front_contig_l4_576_legacy")[FP.PROGRAMS]
        ref_fn = cc(lambda q_, cs_, ss_, g_, p_, _k=ref_k: _k(q_, cs_, ss_, g_, p_))
        c_ref = ref_fn(q4_d, cs_d["one_tile_tie"], ss_d, gid_d, pos4_d).cpu()
        for nm in ("qsa_dec_front_contig_l4_576", "qsa_dec_front_contig_l4_640", "qsa_dec_front_contig_l4"):
            k_cur = FP.kernel(nm)[FP.PROGRAMS]
            fn_cur = cc(lambda q_, cs_, ss_, g_, p_, _k=k_cur: _k(q_, cs_, ss_, g_, p_))
            c_got = fn_cur(q4_d, cs_d["one_tile_tie"], ss_d, gid_d, pos4_d).cpu()
            bad = FP.cand_set_bad(c_got, c_ref[0], c_ref[1])
            ok_s1 = (bad == (None, None))
            results["s1"][f"C{C}_{nm}"] = dict(ok=ok_s1, bad=bad)
            assert ok_s1, f"S1 MISMATCH for {nm} at C={C}: bad={bad}"
        print(f"  S1 C={C}: 576_new, 640_new, 768_new 100% BIT-EXACT vs 576_legacy (incl. 1-tile fallback)!", flush=True)

    # ---- [3/4] 1-Core K_F Timing A/B
    print("\n[3/4] 1-Core Silicon Timing A/B — K_F Contiguous (R=96 L=4 & R=24 L=1):", flush=True)

    def _dep_q(q_in, c_out):
        return q_in + _zero_of(c_out).to(q_in.dtype).view(1, 1, 1)

    for C in contexts:
        NL = C // 8
        gid_d = gid_full[:NL].contiguous().to(dev)
        pos4 = torch.tensor([C - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L)], dtype=torch.int32)
        pos4_d = pos4.to(dev)
        pos1_d = pos4[::L].contiguous().to(dev)

        for dist_name in ("gauss", "prompt_rep", "one_tile_tie"):
            csd = cs_d[dist_name]
            for tag, kn in (
                ("576_legacy", "qsa_dec_front_contig_l4_576_legacy"),
                ("576_new", "qsa_dec_front_contig_l4_576"),
                ("640_new", "qsa_dec_front_contig_l4_640"),
                ("768_new", "qsa_dec_front_contig_l4"),
            ):
                k_fn = FP.kernel(kn)[FP.PROGRAMS]
                lbl = f"KF_L4 C={C} {dist_name} {tag}"
                results["kf"][lbl] = _bench_chain(
                    lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_),
                    (q4_d, csd, ss_d, gid_d, pos4_d), 0, _dep_q, lbl,
                )
        # MTP pass-2/3 (R=24, L=1)
        for tag, kn in (("576_legacy", "qsa_dec_front_contig_l1_576_legacy"),
                        ("768_new", "qsa_dec_front_contig_l1")):
            k_fn = FP.kernel(kn)[FP.PROGRAMS]
            lbl = f"KF_L1 C={C} gauss {tag}"
            results["kf"][lbl] = _bench_chain(
                lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_),
                (q1_d, cs_d["gauss"], ss_d, gid_d, pos1_d), 0, _dep_q, lbl,
            )

        # Standalone `_select_v4` A/B at R=96 (isolates Radix-3 + dbl_p1 + per-tile fallback!)
        m_gauss_cpu = torch.randn(R, NL, generator=g, dtype=torch.float32) * 0.5 + 1.0
        m_1tile_cpu = m_gauss_cpu.clone()
        m_1tile_cpu[83, :] = -1.0
        m_1tile_cpu[83, :800] = 5.0
        m_gauss, m_1tile = m_gauss_cpu.to(dev), m_1tile_cpu.to(dev)
        for s_tag, m_in in (("gauss", m_gauss), ("one_tile_tie", m_1tile)):
            for tag, kn in (("sel_576_legacy", "qsa_dec_front_sel_v4_nosb_576_legacy"),
                            ("sel_768_new", "qsa_dec_front_sel_v4_nosb_768")):
                k_fn = FP.kernel(kn)[FP.PROGRAMS]
                lbl = f"SEL_R96 C={C} {s_tag} {tag}"
                results["sel"][lbl] = _bench_chain(
                    lambda m_, g_, _k=k_fn: _k(m_, g_),
                    (m_in, gid_d), 0,
                    lambda m_in_, c_out_: m_in_ + _zero_of(c_out_).to(m_in_.dtype).view(1, 1), lbl,
                )

    # ---- [4/4] 1-Core K_S Timing A/B (R=96: V3 compact vs single-pass Radix-3 V4_fori & V4_flat)
    print("\n[4/4] 1-Core Silicon Timing A/B — K_S (R=96: V3 compact vs V4 Radix-3):", flush=True)
    NL_ks = max_nl
    gid_ks = gid_full[:NL_ks].contiguous().to(dev)
    pos_ks = torch.randint(4096, max_c, (R,), generator=g, dtype=torch.int32).to(dev)
    vals_tf = [torch.randn(R, SH.K_SEL, generator=g) * 5.0 for _ in (0, 1)]
    ids_ks = [torch.stack([torch.randperm(NL_ks, generator=g)[:SH.K_SEL] for _ in range(R)]).to(torch.int32)
              for _ in (0, 1)]
    cands_tf = [torch.stack([vals_tf[s], FP.lgid_of(ids_ks[s], s)], 0) for s in (0, 1)]
    c_own_tf = cands_tf[shard].contiguous().to(dev)
    c_all_tf = torch.cat(cands_tf, 0).contiguous().to(dev)
    # With-ties case (row 60 has exact cross-shard ties)
    vals_ti = [v.clone() for v in vals_tf]
    vals_ti[0][60, :300] = 2.5
    vals_ti[1][60, :300] = 2.5
    cands_ti = [torch.stack([vals_ti[s], FP.lgid_of(ids_ks[s], s)], 0) for s in (0, 1)]
    c_own_ti = cands_ti[shard].contiguous().to(dev)
    c_all_ti = torch.cat(cands_ti, 0).contiguous().to(dev)

    # S1 bitwise check for K_S V4 vs V3 on BOTH tie-free and with-ties
    k_v3 = FP.kernel("qsa_dec_count_emit_compact")[FP.PROGRAMS]
    fn_v3 = cc(lambda c_, ca_, p_, g_: k_v3(c_, ca_, p_, g_))
    for ks_case, co, ca in (("tie_free", c_own_tf, c_all_tf), ("with_ties", c_own_ti, c_all_ti)):
        g3, v3 = (t.cpu() for t in fn_v3(co, ca, pos_ks, gid_ks))
        for kn in ("qsa_dec_count_emit_v4_fori", "qsa_dec_count_emit_v4_flat"):
            k_cur = FP.kernel(kn)[FP.PROGRAMS]
            fn_cur = cc(lambda c_, ca_, p_, g_, _k=k_cur: _k(c_, ca_, p_, g_))
            g4, v4 = (t.cpu() for t in fn_cur(co, ca, pos_ks, gid_ks))
            ok_ks = torch.equal(g4, g3) and torch.equal(v4.view(torch.int16), v3.view(torch.int16))
            results["s1"][f"KS_R96_{ks_case}_{kn}"] = dict(ok=ok_ks)
            assert ok_ks, f"K_S S1 MISMATCH for {kn} ({ks_case})!"
    print("  S1 K_S R=96: V4_fori & V4_flat 100% BIT-EXACT vs V3 (tie-free & with-ties)!", flush=True)

    def _dep_ks(c_in, out_pair):
        return c_in + _zero_of(out_pair[0]).to(c_in.dtype).view(1, 1, 1)

    for ks_case, co, ca in (("tie_free", c_own_tf, c_all_tf), ("with_ties", c_own_ti, c_all_ti)):
        for tag, kn in (("v3_compact", "qsa_dec_count_emit_compact"),
                        ("v4_fori", "qsa_dec_count_emit_v4_fori"),
                        ("v4_flat", "qsa_dec_count_emit_v4_flat")):
            k_fn = FP.kernel(kn)[FP.PROGRAMS]
            lbl = f"KS_R96 {ks_case} {tag}"
            results["ks"][lbl] = _bench_chain(
                lambda c_, ca_, p_, g_, _k=k_fn: _k(c_, ca_, p_, g_),
                (co, ca, pos_ks, gid_ks), 0, _dep_ks, lbl,
            )

    # Projected step savings (13 x R=96 L=4 + 2 x R=24 L=1)
    proj = {}
    ks_v3_us = results["ks"]["KS_R96 tie_free v3_compact"]["in_blk_us"]
    ks_v4_us = results["ks"]["KS_R96 tie_free v4_fori"]["in_blk_us"]
    ks_save_ms = round(13.0 * (ks_v3_us - ks_v4_us) / 1000.0, 3)
    for C in contexts:
        kf_old_g = results["kf"][f"KF_L4 C={C} gauss 576_legacy"]["in_blk_us"]
        kf_new_g = results["kf"][f"KF_L4 C={C} gauss 768_new"]["in_blk_us"]
        kf_old_p = results["kf"][f"KF_L4 C={C} prompt_rep 576_legacy"]["in_blk_us"]
        kf_new_p = results["kf"][f"KF_L4 C={C} prompt_rep 768_new"]["in_blk_us"]
        kf_old_1 = results["kf"][f"KF_L4 C={C} one_tile_tie 576_legacy"]["in_blk_us"]
        kf_new_1 = results["kf"][f"KF_L4 C={C} one_tile_tie 768_new"]["in_blk_us"]
        l1_old = results["kf"][f"KF_L1 C={C} gauss 576_legacy"]["in_blk_us"]
        l1_new = results["kf"][f"KF_L1 C={C} gauss 768_new"]["in_blk_us"]
        proj[f"C{C}"] = dict(
            kf_gauss_save_ms=round((13.0 * (kf_old_g - kf_new_g) + 2.0 * (l1_old - l1_new)) / 1000.0, 3),
            kf_prompt_save_ms=round((13.0 * (kf_old_p - kf_new_p) + 2.0 * (l1_old - l1_new)) / 1000.0, 3),
            kf_1tile_save_ms=round(13.0 * (kf_old_1 - kf_new_1) / 1000.0, 3),
            ks_save_ms=ks_save_ms,
            total_gauss_save_ms=round((13.0 * (kf_old_g - kf_new_g) + 2.0 * (l1_old - l1_new)) / 1000.0 + ks_save_ms, 3),
            total_prompt_save_ms=round((13.0 * (kf_old_p - kf_new_p) + 2.0 * (l1_old - l1_new)) / 1000.0 + ks_save_ms, 3),
        )
    results["projected_step_savings_ms"] = proj
    (out / "summary_r96_ab.json").write_text(json.dumps(results, indent=1, default=str))
    print("\n=== PROJECTED STEP SAVINGS (13 x R=96 L=4 + 2 x R=24 L=1) ===", flush=True)
    print(json.dumps(proj, indent=2), flush=True)
    return 0


def run_scores_xray(iters: int, warm: int, dry: bool, C: int = 262144) -> int:
    """Fast (~90-120s) 1-core Trainium2 silicon X-Ray + bit-exact A/B for static 4D `_scores_contig` at C=262,144
    (B=24 -> R=96 L=4 & R=24 L=1, FP8 `comp_slot`, 100.66 MB/core):
      [1/3] S1 bitwise parity gate (0 bit diffs vs baseline `scores_k16` across all L=4 & L=1 candidates)
      [2/3] 4-stage X-Ray waterfall (`dma_only` across queue/k_coal, `dma_cast_only` act/vec, `dma_cast_t`, `no_dma`)
      [3/3] Concrete bit-exact candidate A/B (`L=4` & `L=1`, projected 15-call step savings = 13*L4 + 2*L1)."""
    if not dry:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        if "NEURON_RT_VISIBLE_CORES" not in os.environ:
            cores = common.job_cores(1)
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp("qfpd_scores_xray_"))
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    if dry:
        _sim_kernels(FP, SH)
        C = 16384
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    out = common.out_dir()

    R4, L4 = 96, 4
    nseq = R4 // L4  # 24
    R1, L1 = nseq, 1  # 24
    NLB = C // SH.TOK_PER_SB
    NL = NLB * SH.GPB
    n_items = (nseq // FP.PROGRAMS) * (NLB // 128)  # 384 items/NC at 262k
    comp_bytes = nseq * NL * 128  # 100.66 MB at 262k FP8
    shard = 1

    print(
        f"=== Static 4D _scores_contig X-Ray & A/B (C={C}, R4={R4}/L4, R1={R1}/L1, "
        f"comp={comp_bytes / 1e6:.2f} MB, items/NC={n_items}, iters={iters}, warm={warm}, dry={dry}) ===",
        flush=True,
    )

    g = torch.Generator().manual_seed(202606)
    q4 = (torch.randn(R4, 4, 128, generator=g) * 0.6).to(torch.bfloat16)
    q1 = q4[::L4].contiguous()
    seq_slots = torch.arange(1, nseq + 1, dtype=torch.int32)
    cs = (torch.randn(nseq + 2, NLB, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs[0] = 0
    gid = SH.gid_table(NL, shard)
    pos4 = torch.tensor([C - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L4)], dtype=torch.int32)
    # Include short/zero/pad boundary rows on sequences 0 & 23 so S1 verifies causal mask & tie-break bits too
    pos4[0:L4] = torch.tensor([0, 3, 2047, 2048], dtype=torch.int32)
    pos1 = pos4[::L4].contiguous()

    q4_d, q1_d = q4.to(dev), q1.to(dev)
    cs_d = cs.to(dev)
    ss_d = seq_slots.to(dev)
    gid_d = gid.to(dev)
    pos4_d, pos1_d = pos4.to(dev), pos1.to(dev)

    def _zero_i32_of(t):
        """XLA-unfoldable int32 zero dependent on `t` -> fed into `seq_slots` (read by EVERY ablation & candidate!)."""
        return (t.reshape(-1)[:1].float().abs() > 3.0e38).to(torch.int32)

    def _dep_slots(ss_in, out_t):
        return ss_in + _zero_i32_of(out_t).view(1)

    compiled_k1 = {}

    def _get_k1(kn: str):
        if kn not in compiled_k1:
            k_fn = FP.kernel(kn)[FP.PROGRAMS]
            compiled_k1[kn] = cc(lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_))
        return compiled_k1[kn]

    def _bench_arm(kn: str, args, label: str, bytes_eff: float):
        k_fn = FP.kernel(kn)[FP.PROGRAMS]
        f1 = _get_k1(kn)

        def f4(*a):
            cur = list(a)
            outs = []
            for _ in range(4):
                o = k_fn(*cur)
                outs.append(o)
                cur[2] = _dep_slots(cur[2], o)
            return tuple(outs)

        f4_c = cc(f4)
        m1 = sweep(rt, torch, f1, args, iters, warm, profile=not dry, dry=dry)
        m4 = sweep(rt, torch, f4_c, args, iters, warm, profile=not dry, dry=dry)
        ib = round((m4["device_us"] - m1["device_us"]) / 3.0, 2)
        gbs = round(bytes_eff / (ib * 1e3), 1) if ib > 0 else 0.0
        us_item = round(ib / n_items, 3) if n_items > 0 else 0.0
        print(
            f"  {label:<28s} | k1={m1['device_us']:7.2f} us | in_blk={ib:7.2f} us | "
            f"{gbs:6.1f} GB/s | {us_item:5.3f} us/it (p90={m1.get('p90_us', 0):7.2f})",
            flush=True,
        )
        return dict(
            kernel=kn, label=label, k1_us=m1["device_us"], k4_us=m4["device_us"],
            in_blk_us=ib, eff_gbs=gbs, us_per_item=us_item,
        )

    cands_l4 = (
        ("base_k16", "qsa_dec_front_contig_l4_scores_k16"),
        ("sync_k16", "qsa_dec_front_contig_l4_scores_sync_k16"),
        ("dual_k16", "qsa_dec_front_contig_l4_scores_dual_k16"),
        ("k32_sync", "qsa_dec_front_contig_l4_scores_k32_sync"),
        ("k8_r4", "qsa_dec_front_contig_l4_scores_k8_r4"),
        ("split_evict", "qsa_dec_front_contig_l4_scores_split_evict"),
        ("batch4_opt", "qsa_dec_front_contig_l4_scores_batch4_opt"),
        ("alt_cast_k32", "qsa_dec_front_contig_l4_scores_alt_cast_k32"),
    )
    cands_l1 = (
        ("base_k16", "qsa_dec_front_contig_l1_scores_k16"),
        ("sync_k16", "qsa_dec_front_contig_l1_scores_sync_k16"),
        ("dual_k16", "qsa_dec_front_contig_l1_scores_dual_k16"),
        ("k32_sync", "qsa_dec_front_contig_l1_scores_k32_sync"),
        ("k8_r4", "qsa_dec_front_contig_l1_scores_k8_r4"),
        ("split_evict", "qsa_dec_front_contig_l1_scores_split_evict"),
        ("batch4_opt", "qsa_dec_front_contig_l1_scores_batch4_opt"),
        ("alt_cast_k32", "qsa_dec_front_contig_l1_scores_alt_cast_k32"),
    )
    ablations = (
        ("ab_dma_act_k16", "qsa_dec_front_contig_l4_xray_dma_act_k16", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_dma_sync_k16", "qsa_dec_front_contig_l4_xray_dma_sync_k16", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_dma_dual_k16", "qsa_dec_front_contig_l4_xray_dma_dual_k16", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_dma_sync_k32", "qsa_dec_front_contig_l4_xray_dma_sync_k32", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_dma_sync_k8", "qsa_dec_front_contig_l4_xray_dma_sync_k8", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_dma_sync_k4", "qsa_dec_front_contig_l4_xray_dma_sync_k4", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_cast_act", "qsa_dec_front_contig_l4_xray_cast_act", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_cast_vec", "qsa_dec_front_contig_l4_xray_cast_vec", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_cast_t", "qsa_dec_front_contig_l4_xray_cast_t", (q4_d, cs_d, ss_d, gid_d, pos4_d), comp_bytes),
        ("ab_nodma_l4", "qsa_dec_front_contig_l4_xray_nodma", (q4_d, cs_d, ss_d, gid_d, pos4_d), R4 * NL * 4),
        ("ab_nodma_l1", "qsa_dec_front_contig_l1_xray_nodma", (q1_d, cs_d, ss_d, gid_d, pos1_d), R1 * NL * 4),
    )

    results = dict(C=C, R4=R4, R1=R1, comp_mb=round(comp_bytes / 1e6, 2), items_per_nc=n_items,
                   s1={}, ablations={}, l4={}, l1={})

    # ---- [1/3] S1 Bitwise Parity Gate (reuses compiled k1 NEFFs for [3/3]!)
    print("\n[1/3] S1 Bitwise Parity Gate (0 bit diffs vs baseline `scores_k16`):", flush=True)
    for tag_l, cands, args in (("L4", cands_l4, (q4_d, cs_d, ss_d, gid_d, pos4_d)),
                               ("L1", cands_l1, (q1_d, cs_d, ss_d, gid_d, pos1_d))):
        ref_t = _get_k1(cands[0][1])(*args).cpu()
        ref_i = ref_t.view(torch.int32)
        for lbl, kn in cands[1:]:
            got_t = _get_k1(kn)(*args).cpu()
            diffs = int((got_t.view(torch.int32) != ref_i).sum().item())
            ok = (diffs == 0)
            results["s1"][f"{tag_l}_{lbl}"] = dict(ok=ok, bit_diffs=diffs)
            assert ok, f"S1 BITWISE MISMATCH for {tag_l} {lbl} ({kn}): {diffs} differing fp32 bits!"
        print(f"  S1 {tag_l}: ALL {len(cands) - 1} candidates 100% BIT-EXACT vs {cands[0][1]} (0 bit diffs)!", flush=True)

    # ---- [2/3] X-Ray Ablation Waterfall
    print("\n[2/3] X-Ray Ablation Waterfall (comp_slot read floor, cast, transpose+evict, compute floor):", flush=True)
    for lbl, kn, args, b_eff in ablations:
        results["ablations"][lbl] = _bench_arm(kn, args, lbl, b_eff)

    # ---- [3/3] Bit-Exact Candidate A/B (L=4 & L=1)
    h4_bytes = comp_bytes + R4 * NL * 4
    h1_bytes = comp_bytes + R1 * NL * 4
    print(f"\n[3/3] Bit-Exact Candidate A/B — SCORES_L4 (R={R4}, HBM={h4_bytes / 1e6:.2f} MB):", flush=True)
    for lbl, kn in cands_l4:
        results["l4"][lbl] = _bench_arm(kn, (q4_d, cs_d, ss_d, gid_d, pos4_d), f"L4_{lbl}", h4_bytes)

    print(f"\n[3/3] Bit-Exact Candidate A/B — SCORES_L1 (R={R1}, HBM={h1_bytes / 1e6:.2f} MB):", flush=True)
    for lbl, kn in cands_l1:
        results["l1"][lbl] = _bench_arm(kn, (q1_d, cs_d, ss_d, gid_d, pos1_d), f"L1_{lbl}", h1_bytes)

    base_l4 = results["l4"]["base_k16"]["in_blk_us"]
    base_l1 = results["l1"]["base_k16"]["in_blk_us"]
    step_proj = {}
    print("\n=== SUMMARY: DELTA vs BASELINE & PROJECTED 15-CALL STEP SAVINGS (13 x L4 + 2 x L1) ===", flush=True)
    for lbl, _ in cands_l4:
        u4 = results["l4"][lbl]["in_blk_us"]
        u1 = results["l1"][lbl]["in_blk_us"]
        d4 = round(base_l4 - u4, 2)
        d1 = round(base_l1 - u1, 2)
        save_ms = round((13.0 * d4 + 2.0 * d1) / 1000.0, 3)
        step_proj[lbl] = dict(l4_us=u4, l1_us=u1, save_l4_us=d4, save_l1_us=d1, save_step_ms=save_ms)
        print(f"  {lbl:<14s} | L4={u4:7.2f} us ({-d4:+7.2f}) | L1={u1:7.2f} us ({-d1:+7.2f}) | "
              f"15-call step save = {save_ms:+.3f} ms", flush=True)
    results["step_proj"] = step_proj
    (out / "summary_scores_xray.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


def run_scores_te_ab(iters: int, warm: int, dry: bool, contexts: tuple[int, ...] = (262144, 131072)) -> int:
    """Fast (~2 min) 1-core silicon A/B for zero-cast TensorE FP8 transpose+cast (`te_id_ev50`, `te_id_ev65`,
    `te_id_ev3way`, `te_id_k8`, `te_nt_fp8`) + `alt_cast_clean` vs baseline `scores_k16`, at BOTH C=262,144 and
    C=131,072 (`R=96 L=4` & `R=24 L=1`, FP8 `comp_slot`), plus `xray_te_id_only` ablation.
    Experimental candidates (`te_id_ev3way`, `te_nt_fp8`) and per-arm compiles use graceful try/except so any
    compiler rejection is logged cleanly while all remaining arms benchmark uninterrupted."""
    if not dry:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        if "NEURON_RT_VISIBLE_CORES" not in os.environ:
            cores = common.job_cores(1)
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp("qfpd_scores_te_ab_"))
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    if dry:
        _sim_kernels(FP, SH)
        contexts = (16384,)
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    out = common.out_dir()

    R4, L4 = 96, 4
    nseq = R4 // L4  # 24
    R1, L1 = nseq, 1  # 24
    max_c = max(contexts)
    max_nlb = max_c // SH.TOK_PER_SB
    max_nl = max_nlb * SH.GPB
    shard = 1

    print(
        f"=== TensorE FP8 Identity-Transpose A/B (contexts={contexts}, R4={R4}/L4, R1={R1}/L1, "
        f"iters={iters}, warm={warm}, dry={dry}) ===",
        flush=True,
    )

    g = torch.Generator().manual_seed(202607)
    q4 = (torch.randn(R4, 4, 128, generator=g) * 0.6).to(torch.bfloat16)
    q1 = q4[::L4].contiguous()
    seq_slots = torch.arange(1, nseq + 1, dtype=torch.int32)
    cs = (torch.randn(nseq + 2, max_nlb, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs[0] = 0
    cs[2, 0] = -0.0  # explicit signed-zero FP8 check for S1 bitwise parity
    gid_full = SH.gid_table(max_nl, shard)

    q4_d, q1_d = q4.to(dev), q1.to(dev)
    cs_d = cs.to(dev)
    ss_d = seq_slots.to(dev)

    def _zero_i32_of(t):
        return (t.reshape(-1)[:1].float().abs() > 3.0e38).to(torch.int32)

    def _dep_slots(ss_in, out_t):
        return ss_in + _zero_i32_of(out_t).view(1)

    arm_tags = (
        ("base_k16", "scores_k16", False),
        ("alt_cast_clean", "scores_alt_cast_clean", False),
        ("te_id_ev50", "scores_te_id_ev50", False),
        ("te_id_ev65", "scores_te_id_ev65", False),
        ("te_id_k8", "scores_te_id_k8", False),
        ("te_id_ev3way", "scores_te_id_ev3way", True),
        ("te_nt_fp8", "scores_te_nt_fp8", True),
    )

    results = dict(contexts=list(contexts), R4=R4, R1=R1, by_context={})
    failed_tags = set()  # skip experimental tags at smaller C if they already failed compile at max C

    for C in contexts:
        compiled_k1 = {}

        def _get_k1(kn: str):
            if kn not in compiled_k1:
                k_fn = FP.kernel(kn)[FP.PROGRAMS]
                compiled_k1[kn] = cc(lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_))
            return compiled_k1[kn]

        def _bench_arm(kn: str, args, label: str, bytes_eff: float, n_items: int):
            k_fn = FP.kernel(kn)[FP.PROGRAMS]
            f1 = _get_k1(kn)

            def f4(*a):
                cur = list(a)
                outs = []
                for _ in range(4):
                    o = k_fn(*cur)
                    outs.append(o)
                    cur[2] = _dep_slots(cur[2], o)
                return tuple(outs)

            f4_c = cc(f4)
            m1 = sweep(rt, torch, f1, args, iters, warm, profile=not dry, dry=dry)
            m4 = sweep(rt, torch, f4_c, args, iters, warm, profile=not dry, dry=dry)
            ib = round((m4["device_us"] - m1["device_us"]) / 3.0, 2)
            gbs = round(bytes_eff / (ib * 1e3), 1) if ib > 0 else 0.0
            us_item = round(ib / n_items, 3) if n_items > 0 else 0.0
            print(
                f"  {label:<24s} | k1={m1['device_us']:7.2f} us | in_blk={ib:7.2f} us | "
                f"{gbs:6.1f} GB/s | {us_item:5.3f} us/it (p90={m1.get('p90_us', 0):7.2f})",
                flush=True,
            )
            return dict(
                status="ok", kernel=kn, label=label, k1_us=m1["device_us"], k4_us=m4["device_us"],
                in_blk_us=ib, eff_gbs=gbs, us_per_item=us_item,
            )

        NLB = C // SH.TOK_PER_SB
        NL = NLB * SH.GPB
        n_items = (nseq // FP.PROGRAMS) * (NLB // 128)
        comp_bytes = nseq * NL * 128
        h4_bytes = comp_bytes + R4 * NL * 4
        h1_bytes = comp_bytes + R1 * NL * 4
        gid_d = gid_full[:NL].contiguous().to(dev)
        pos4 = torch.tensor([C - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L4)], dtype=torch.int32)
        pos4[0:L4] = torch.tensor([0, 3, 2047, 2048], dtype=torch.int32)
        pos1 = pos4[::L4].contiguous()
        pos4_d, pos1_d = pos4.to(dev), pos1.to(dev)
        args4 = (q4_d, cs_d, ss_d, gid_d, pos4_d)
        args1 = (q1_d, cs_d, ss_d, gid_d, pos1_d)

        ctx_res = dict(C=C, comp_mb=round(comp_bytes / 1e6, 2), items_per_nc=n_items,
                       s1={}, ablation={}, l4={}, l1={}, step_proj={})
        print(f"\n-------------------- C = {C} (comp={comp_bytes / 1e6:.2f} MB, items/NC={n_items}) --------------------",
              flush=True)

        # [1/3] Ablation: xray_te_id_only (dma + te_id + evict, no score matmul/epilogue)
        print("[1/3] Ablation: xray_te_id_only (sync DMA k16 + I_fp8 TensorE transpose + 50/50 evict):", flush=True)
        try:
            ctx_res["ablation"]["te_id_only"] = _bench_arm(
                "qsa_dec_front_contig_l4_xray_te_id_only", args4, "ab_te_id_only", comp_bytes, n_items
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[-1] if str(exc) else ''}"
            print(f"  [ERROR] ab_te_id_only: {msg}", flush=True)
            ctx_res["ablation"]["te_id_only"] = dict(status="error", error=str(exc)[-600:])

        # [2/3] S1 Bitwise Parity Gate (0 fp32 bit diffs vs base_k16)
        print("[2/3] S1 Bitwise Parity Gate (0 fp32 bit diffs vs base_k16):", flush=True)
        ok_arms = {"L4": ["base_k16"], "L1": ["base_k16"]}
        for tag_l, l_pfx, args in (("L4", "l4", args4), ("L1", "l1", args1)):
            ref_kn = f"qsa_dec_front_contig_{l_pfx}_scores_k16"
            ref_i = _get_k1(ref_kn)(*args).cpu().view(torch.int32)
            for lbl, sfx, is_exp in arm_tags[1:]:
                if lbl in failed_tags:
                    print(f"  [SKIP] {tag_l}_{lbl} (failed at larger C)", flush=True)
                    ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="skipped")
                    continue
                kn = f"qsa_dec_front_contig_{l_pfx}_{sfx}"
                try:
                    got_i = _get_k1(kn)(*args).cpu().view(torch.int32)
                    diffs = int((got_i != ref_i).sum().item())
                    if diffs != 0:
                        msg = f"S1 BITWISE MISMATCH for {tag_l}_{lbl} ({kn}) at C={C}: {diffs} differing fp32 bits!"
                        print(f"  [FAIL] {msg}", flush=True)
                        ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="mismatch", bit_diffs=diffs)
                        if is_exp:
                            failed_tags.add(lbl)
                            continue
                        raise AssertionError(msg)
                    print(f"  [PASS] {tag_l}_{lbl:<16s} | 0 fp32 bit diffs", flush=True)
                    ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="ok", bit_diffs=0)
                    ok_arms[tag_l].append(lbl)
                except AssertionError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                    tag_err = "SKIP (experimental)" if is_exp else "ERROR"
                    print(f"  [{tag_err}] {tag_l}_{lbl}: {type(exc).__name__}: {tail}", flush=True)
                    ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="error", error=str(exc)[-600:])
                    failed_tags.add(lbl)
                    if not is_exp:
                        raise

        # [3/3] Timing A/B (L=4 & L=1)
        sfx_map = {lbl: sfx for lbl, sfx, _ in arm_tags}
        exp_map = {lbl: is_exp for lbl, _, is_exp in arm_tags}
        for tag_l, l_pfx, key_l, args, b_eff in (
            ("L4", "l4", "l4", args4, h4_bytes),
            ("L1", "l1", "l1", args1, h1_bytes),
        ):
            print(f"[3/3] Timing A/B — SCORES_{tag_l} C={C} (HBM={b_eff / 1e6:.2f} MB):", flush=True)
            for lbl in ok_arms[tag_l]:
                kn = f"qsa_dec_front_contig_{l_pfx}_{sfx_map[lbl]}"
                try:
                    ctx_res[key_l][lbl] = _bench_arm(kn, args, f"{tag_l}_{lbl}", b_eff, n_items)
                except Exception as exc:  # noqa: BLE001
                    tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                    print(f"  [ERROR] {tag_l}_{lbl} bench: {type(exc).__name__}: {tail}", flush=True)
                    ctx_res[key_l][lbl] = dict(status="error", error=str(exc)[-600:])
                    if exp_map[lbl]:
                        failed_tags.add(lbl)
                    else:
                        raise

        base_l4 = ctx_res["l4"]["base_k16"]["in_blk_us"]
        base_l1 = ctx_res["l1"]["base_k16"]["in_blk_us"]
        print(f"\n  === C={C} DELTA vs base_k16 & 15-CALL STEP SAVINGS (13 x L4 + 2 x L1) ===", flush=True)
        for lbl, _, _ in arm_tags:
            r4 = ctx_res["l4"].get(lbl)
            r1 = ctx_res["l1"].get(lbl)
            if not (r4 and r1 and r4.get("status") == "ok" and r1.get("status") == "ok"):
                print(f"  {lbl:<16s} | SKIPPED / ERROR", flush=True)
                continue
            u4, u1 = r4["in_blk_us"], r1["in_blk_us"]
            d4, d1 = round(base_l4 - u4, 2), round(base_l1 - u1, 2)
            save_ms = round((13.0 * d4 + 2.0 * d1) / 1000.0, 3)
            ctx_res["step_proj"][lbl] = dict(l4_us=u4, l1_us=u1, save_l4_us=d4, save_l1_us=d1, save_step_ms=save_ms)
            print(f"  {lbl:<16s} | L4={u4:7.2f} us ({-d4:+7.2f}) | L1={u1:7.2f} us ({-d1:+7.2f}) | "
                  f"step save = {save_ms:+.3f} ms", flush=True)
        results["by_context"][str(C)] = ctx_res

    (out / "summary_scores_te_ab.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


def run_scores_te_sweep(iters: int, warm: int, dry: bool, contexts: tuple[int, ...] = (262144, 131072)) -> int:
    """Fast (~90s) 1-core silicon sweep on `te_id` pushing L4 from 505 us -> ~360-410 us & L1 <= 308 us:
      - `L4_xray_te_id_noepi` (te_id + ev100 + k8 + L4 score matmuls, no epilogue -> isolates L4 epilogue!)
      - `ev75` (6/8 act), `ev875` (7/8 act), `ev100` (8/8 act) on k8 (`L=4` & `L=1`), plus `ev100_k16` (`L=4`)
      - `ev100_actcopy` (`nisa.activation(op=nl.copy)` PSUM->SBUF), `ev875_epi` (fused STT `SCALE - tie`),
        `ev875_noreduce` (direct PSUM 4-head ReLU+sum), `ev75_actrelu` / `ev875_actrelu` (ScalarE `nl.relu`).
      All arms verified 0 fp32 bit diffs vs `base_k16`; graceful try/except on experimental arms."""
    if not dry:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        if "NEURON_RT_VISIBLE_CORES" not in os.environ:
            cores = common.job_cores(1)
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp("qfpd_scores_te_sweep_"))
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    if dry:
        _sim_kernels(FP, SH)
        contexts = (16384,)
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    out = common.out_dir()

    R4, L4 = 96, 4
    nseq = R4 // L4
    R1, L1 = nseq, 1
    max_c = max(contexts)
    max_nlb = max_c // SH.TOK_PER_SB
    max_nl = max_nlb * SH.GPB
    shard = 1

    print(
        f"=== TensorE `te_id` Eviction & Epilogue Sweep (contexts={contexts}, R4={R4}/L4, R1={R1}/L1, "
        f"iters={iters}, warm={warm}, dry={dry}) ===",
        flush=True,
    )

    g = torch.Generator().manual_seed(202608)
    q4 = (torch.randn(R4, 4, 128, generator=g) * 0.6).to(torch.bfloat16)
    q1 = q4[::L4].contiguous()
    seq_slots = torch.arange(1, nseq + 1, dtype=torch.int32)
    cs = (torch.randn(nseq + 2, max_nlb, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs[0] = 0
    cs[2, 0] = -0.0
    gid_full = SH.gid_table(max_nl, shard)

    q4_d, q1_d = q4.to(dev), q1.to(dev)
    cs_d = cs.to(dev)
    ss_d = seq_slots.to(dev)

    def _zero_i32_of(t):
        return (t.reshape(-1)[:1].float().abs() > 3.0e38).to(torch.int32)

    def _dep_slots(ss_in, out_t):
        return ss_in + _zero_i32_of(out_t).view(1)

    l4_arms = (
        ("base_k16", "qsa_dec_front_contig_l4_scores_k16", False),
        ("te_id_ev75", "qsa_dec_front_contig_l4_scores_te_id_ev75", False),
        ("te_id_ev875", "qsa_dec_front_contig_l4_scores_te_id_ev875", False),
        ("te_id_ev100", "qsa_dec_front_contig_l4_scores_te_id_ev100", False),
        ("te_id_ev100_k16", "qsa_dec_front_contig_l4_scores_te_id_ev100_k16", False),
        ("te_id_ev875_epi", "qsa_dec_front_contig_l4_scores_te_id_ev875_epi", False),
        ("te_id_ev100_actcopy", "qsa_dec_front_contig_l4_scores_te_id_ev100_actcopy", True),
        ("te_id_ev875_noreduce", "qsa_dec_front_contig_l4_scores_te_id_ev875_noreduce", True),
        ("te_id_ev75_actrelu", "qsa_dec_front_contig_l4_scores_te_id_ev75_actrelu", True),
        ("te_id_ev875_actrelu", "qsa_dec_front_contig_l4_scores_te_id_ev875_actrelu", True),
    )
    l1_arms = (
        ("base_k16", "qsa_dec_front_contig_l1_scores_k16", False),
        ("te_id_ev75", "qsa_dec_front_contig_l1_scores_te_id_ev75", False),
        ("te_id_ev875", "qsa_dec_front_contig_l1_scores_te_id_ev875", False),
        ("te_id_ev100", "qsa_dec_front_contig_l1_scores_te_id_ev100", False),
        ("te_id_ev100_actcopy", "qsa_dec_front_contig_l1_scores_te_id_ev100_actcopy", True),
    )

    results = dict(contexts=list(contexts), R4=R4, R1=R1, by_context={})
    failed_labels = set()

    for C in contexts:
        compiled_k1 = {}

        def _get_k1(kn: str):
            if kn not in compiled_k1:
                k_fn = FP.kernel(kn)[FP.PROGRAMS]
                compiled_k1[kn] = cc(lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_))
            return compiled_k1[kn]

        def _bench_arm(kn: str, args, label: str, bytes_eff: float, n_items: int):
            k_fn = FP.kernel(kn)[FP.PROGRAMS]
            f1 = _get_k1(kn)

            def f4(*a):
                cur = list(a)
                outs = []
                for _ in range(4):
                    o = k_fn(*cur)
                    outs.append(o)
                    cur[2] = _dep_slots(cur[2], o)
                return tuple(outs)

            f4_c = cc(f4)
            m1 = sweep(rt, torch, f1, args, iters, warm, profile=not dry, dry=dry)
            m4 = sweep(rt, torch, f4_c, args, iters, warm, profile=not dry, dry=dry)
            ib = round((m4["device_us"] - m1["device_us"]) / 3.0, 2)
            gbs = round(bytes_eff / (ib * 1e3), 1) if ib > 0 else 0.0
            us_item = round(ib / n_items, 3) if n_items > 0 else 0.0
            print(
                f"  {label:<26s} | k1={m1['device_us']:7.2f} us | in_blk={ib:7.2f} us | "
                f"{gbs:6.1f} GB/s | {us_item:5.3f} us/it (p90={m1.get('p90_us', 0):7.2f})",
                flush=True,
            )
            return dict(
                status="ok", kernel=kn, label=label, k1_us=m1["device_us"], k4_us=m4["device_us"],
                in_blk_us=ib, eff_gbs=gbs, us_per_item=us_item,
            )

        NLB = C // SH.TOK_PER_SB
        NL = NLB * SH.GPB
        n_items = (nseq // FP.PROGRAMS) * (NLB // 128)
        comp_bytes = nseq * NL * 128
        h4_bytes = comp_bytes + R4 * NL * 4
        h1_bytes = comp_bytes + R1 * NL * 4
        gid_d = gid_full[:NL].contiguous().to(dev)
        pos4 = torch.tensor([C - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L4)], dtype=torch.int32)
        pos4[0:L4] = torch.tensor([0, 3, 2047, 2048], dtype=torch.int32)
        pos1 = pos4[::L4].contiguous()
        pos4_d, pos1_d = pos4.to(dev), pos1.to(dev)
        args4 = (q4_d, cs_d, ss_d, gid_d, pos4_d)
        args1 = (q1_d, cs_d, ss_d, gid_d, pos1_d)

        ctx_res = dict(C=C, comp_mb=round(comp_bytes / 1e6, 2), items_per_nc=n_items,
                       s1={}, ablation={}, l4={}, l1={}, summary={})
        print(f"\n-------------------- C = {C} (comp={comp_bytes / 1e6:.2f} MB, items/NC={n_items}) --------------------",
              flush=True)

        # [1/3] Ablation: L4_xray_te_id_noepi (isolates TensorE+ScalarE floor vs L4 VectorE epilogue)
        print("[1/3] Ablation: L4_xray_te_id_noepi (te_id + ev100 + k8 + L4 score matmuls, NO epilogue):", flush=True)
        try:
            ctx_res["ablation"]["te_id_noepi"] = _bench_arm(
                "qsa_dec_front_contig_l4_xray_te_id_noepi", args4, "ab_te_id_noepi", comp_bytes, n_items
            )
        except Exception as exc:  # noqa: BLE001
            tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
            print(f"  [ERROR] ab_te_id_noepi: {type(exc).__name__}: {tail}", flush=True)
            ctx_res["ablation"]["te_id_noepi"] = dict(status="error", error=str(exc)[-600:])

        # [2/3] S1 Bitwise Parity Gate + [3/3] Timing A/B
        for tag_l, key_l, arms, args, b_eff in (
            ("L4", "l4", l4_arms, args4, h4_bytes),
            ("L1", "l1", l1_arms, args1, h1_bytes),
        ):
            print(f"[2/3] S1 Bitwise Parity Gate — {tag_l} (0 fp32 bit diffs vs base_k16):", flush=True)
            ref_i = _get_k1(arms[0][1])(*args).cpu().view(torch.int32)
            ok_list = [arms[0]]
            for lbl, kn, is_exp in arms[1:]:
                if lbl in failed_labels:
                    print(f"  [SKIP] {tag_l}_{lbl} (failed at larger C)", flush=True)
                    ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="skipped")
                    continue
                try:
                    got_i = _get_k1(kn)(*args).cpu().view(torch.int32)
                    diffs = int((got_i != ref_i).sum().item())
                    if diffs != 0:
                        msg = f"S1 BITWISE MISMATCH {tag_l}_{lbl}: {diffs} differing fp32 bits!"
                        print(f"  [{'SKIP (exp mismatch)' if is_exp else 'FAIL'}] {msg}", flush=True)
                        ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="mismatch", bit_diffs=diffs)
                        if is_exp:
                            failed_labels.add(lbl)
                            continue
                        raise AssertionError(msg)
                    print(f"  [PASS] {tag_l}_{lbl:<22s} | 0 fp32 bit diffs", flush=True)
                    ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="ok", bit_diffs=0)
                    ok_list.append((lbl, kn, is_exp))
                except AssertionError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                    print(f"  [{'SKIP (experimental)' if is_exp else 'ERROR'}] {tag_l}_{lbl}: {type(exc).__name__}: {tail}",
                          flush=True)
                    ctx_res["s1"][f"{tag_l}_{lbl}"] = dict(status="error", error=str(exc)[-600:])
                    failed_labels.add(lbl)
                    if not is_exp:
                        raise

            print(f"[3/3] Timing A/B — SCORES_{tag_l} C={C} (HBM={b_eff / 1e6:.2f} MB):", flush=True)
            for lbl, kn, is_exp in ok_list:
                try:
                    ctx_res[key_l][lbl] = _bench_arm(kn, args, f"{tag_l}_{lbl}", b_eff, n_items)
                except Exception as exc:  # noqa: BLE001
                    tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                    print(f"  [ERROR] {tag_l}_{lbl} bench: {type(exc).__name__}: {tail}", flush=True)
                    ctx_res[key_l][lbl] = dict(status="error", error=str(exc)[-600:])
                    if is_exp:
                        failed_labels.add(lbl)
                    else:
                        raise

        base_l4 = ctx_res["l4"]["base_k16"]["in_blk_us"]
        base_l1 = ctx_res["l1"]["base_k16"]["in_blk_us"]
        best_l4 = min((v["in_blk_us"], k) for k, v in ctx_res["l4"].items() if v.get("status") == "ok")
        best_l1 = min((v["in_blk_us"], k) for k, v in ctx_res["l1"].items() if v.get("status") == "ok")
        best_save_ms = round((13.0 * (base_l4 - best_l4[0]) + 2.0 * (base_l1 - best_l1[0])) / 1000.0, 3)
        ctx_res["summary"] = dict(
            base_l4_us=base_l4, best_l4_arm=best_l4[1], best_l4_us=best_l4[0], save_l4_us=round(base_l4 - best_l4[0], 2),
            base_l1_us=base_l1, best_l1_arm=best_l1[1], best_l1_us=best_l1[0], save_l1_us=round(base_l1 - best_l1[0], 2),
            best_15call_step_save_ms=best_save_ms,
        )
        print(f"\n  === C={C} SWEEP SUMMARY ===", flush=True)
        print(f"  L4 base={base_l4:.2f} us -> BEST {best_l4[1]} = {best_l4[0]:.2f} us ({best_l4[0] - base_l4:+.2f} us)", flush=True)
        print(f"  L1 base={base_l1:.2f} us -> BEST {best_l1[1]} = {best_l1[0]:.2f} us ({best_l1[0] - base_l1:+.2f} us)", flush=True)
        print(f"  Combined 15-call step savings (13*L4 + 2*L1) = {best_save_ms:+.3f} ms/step!", flush=True)
        results["by_context"][str(C)] = ctx_res

    (out / "summary_scores_te_sweep.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


def run_kf_te_ab(iters: int, warm: int, dry: bool) -> int:
    """Single-job 1-core silicon polish + full production `K_F` `te_id` verification & A/B:
      [1/2] `scores`-only micro-polish sweep at C=262,144 (`L=4` & `L=1`, `0 fp32 bit diffs` gate, `try/except` on
            experimental `ev875_epi2`).
      [2/2] Full `K_F` (`scores + _select_v4`, `768`) S1 bitwise parity across `C in {16k, 64k, 131k, 262k}`,
            `L in {4, 1}` (gauss + `-0.0` + `all_pad` + 200-way in-candidate tie + 800-way fallback tie, verifying
            `dbg`, `cand`, `K_S` `groups`, `valid`, and `g_count` `0` diffs vs legacy) + full `K_F` timing A/B
            (`k1` & `k4 in_blk`) at `C in {262k, 131k}`."""
    if not dry:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        if "NEURON_RT_VISIBLE_CORES" not in os.environ:
            cores = common.job_cores(1)
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_scores_contig_nki as KFC
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp("qfpd_kf_te_ab_"))
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    if dry:
        _sim_kernels(FP, SH)
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    out = common.out_dir()

    L4, L1 = 4, 1
    R4 = 32 if dry else 96
    nseq = R4 // L4
    R1 = nseq
    polish_c = 16384 if dry else 262144
    parity_cs = (16384,) if dry else (16384, 65536, 131072, 262144)
    bench_cs = (16384,) if dry else (262144, 131072)
    max_c = max(max(parity_cs), polish_c)
    max_nlb = max_c // SH.TOK_PER_SB
    max_nl = max_nlb * SH.GPB
    shard = 1

    print(
        f"=== `te_id` Polish + Full Production K_F A/B (R4={R4}/L4, R1={R1}/L1, "
        f"TE_ID_EVICT_MULTI={KFC.TE_ID_EVICT_MULTI}, TE_ID_EVICT_L1={KFC.TE_ID_EVICT_L1}, "
        f"iters={iters}, warm={warm}, dry={dry}) ===",
        flush=True,
    )

    g = torch.Generator().manual_seed(202609)
    q4 = (torch.randn(R4, 4, 128, generator=g) * 0.6).to(torch.bfloat16)
    q1 = q4[::L4].contiguous()
    # Extra slots: 0 = pad, 1..nseq = gauss, nseq+2 = 200-way tie (in-cand), nseq+3 = 800-way tie (fallback)
    cs = (torch.randn(nseq + 4, max_nlb, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs[0] = 0
    cs[3, 0] = -0.0
    cs[nseq + 2] = 0
    cs[nseq + 2, :50] = 2.0
    cs[nseq + 2, 50:75] = 1.0
    cs[nseq + 3] = 0
    cs[nseq + 3, :50] = 2.0
    cs[nseq + 3, 50:150] = 1.0
    seq_slots = torch.arange(1, nseq + 1, dtype=torch.int32)
    ss_par = seq_slots.clone()
    ss_par[1] = 0
    ss_par[2] = nseq + 2
    ss_par[nseq - 1] = nseq + 3
    q4_par = q4.clone()
    q4_par[2 * L4:3 * L4] = 0.25
    q4_par[(nseq - 1) * L4:nseq * L4] = 0.25
    q1_par = q4_par[::L4].contiguous()
    gid_full = SH.gid_table(max_nl, shard)

    q4_d, q1_d = q4.to(dev), q1.to(dev)
    q4_par_d, q1_par_d = q4_par.to(dev), q1_par.to(dev)
    cs_d = cs.to(dev)
    ss_d, ss_par_d = seq_slots.to(dev), ss_par.to(dev)
    ss_pad_d = torch.zeros(nseq, dtype=torch.int32).to(dev)
    pos4_pad_d = torch.zeros(R4, dtype=torch.int32).to(dev)
    pos1_pad_d = torch.zeros(R1, dtype=torch.int32).to(dev)

    def _dep_slots(ss_in, out_t):
        return ss_in + (out_t.reshape(-1)[:1].float().abs() > 3.0e38).to(torch.int32).view(1)

    compiled_k1 = {}

    def _get_k1(C_k: int, kn: str):
        key = (C_k, kn)
        if key not in compiled_k1:
            k_fn = FP.kernel(kn)[FP.PROGRAMS]
            compiled_k1[key] = cc(lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_))
        return compiled_k1[key]

    ks_fn = FP.kernel("qsa_dec_count_emit_v4_fori")[FP.PROGRAMS]
    compiled_ks = {}

    def _get_ks(C_k: int, L_k: int):
        key = (C_k, L_k)
        if key not in compiled_ks:
            compiled_ks[key] = cc(lambda c_, p_, g_, _k=ks_fn: _k(c_, torch.cat([c_, c_], 0), p_, g_))
        return compiled_ks[key]

    def _bench_arm(C_b: int, kn: str, args, label: str, bytes_eff: float, n_items: int):
        k_fn = FP.kernel(kn)[FP.PROGRAMS]
        f1 = _get_k1(C_b, kn)

        def f4(*a):
            cur = list(a)
            outs = []
            for _ in range(4):
                o = k_fn(*cur)
                outs.append(o)
                cur[2] = _dep_slots(cur[2], o)
            return tuple(outs)

        f4_c = cc(f4)
        m1 = sweep(rt, torch, f1, args, iters, warm, profile=not dry, dry=dry)
        m4 = sweep(rt, torch, f4_c, args, iters, warm, profile=not dry, dry=dry)
        ib = round((m4["device_us"] - m1["device_us"]) / 3.0, 2)
        gbs = round(bytes_eff / (ib * 1e3), 1) if ib > 0 else 0.0
        us_item = round(ib / n_items, 3) if n_items > 0 else 0.0
        print(
            f"  {label:<24s} | k1={m1['device_us']:7.2f} us | in_blk={ib:7.2f} us | "
            f"{gbs:6.1f} GB/s | {us_item:5.3f} us/it (p90={m1.get('p90_us', 0):7.2f})",
            flush=True,
        )
        return dict(
            status="ok", kernel=kn, label=label, k1_us=m1["device_us"], k4_us=m4["device_us"],
            in_blk_us=ib, eff_gbs=gbs, us_per_item=us_item,
        )

    def _ctx_tensors(C_c: int):
        nlb = C_c // SH.TOK_PER_SB
        nl_c = nlb * SH.GPB
        n_it = (nseq // FP.PROGRAMS) * (nlb // 128)
        gid_d = gid_full[:nl_c].contiguous().to(dev)
        p4 = torch.tensor([C_c - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L4)], dtype=torch.int32)
        p4[0:L4] = torch.tensor([0, 3, 2047, 2048], dtype=torch.int32)
        p1 = p4[::L4].contiguous()
        p4_par = p4.clone()
        p4_par[1 * L4:2 * L4] = 0
        p4_par[2 * L4:3 * L4] = C_c - 4
        p4_par[(nseq - 1) * L4:nseq * L4] = C_c - 4
        p1_par = p4_par[::L4].contiguous()
        return nl_c, n_it, gid_d, p4.to(dev), p1.to(dev), p4_par.to(dev), p1_par.to(dev)

    results = dict(
        R4=R4, R1=R1, polish_c=polish_c, parity_cs=list(parity_cs), bench_cs=list(bench_cs),
        evict_multi=KFC.TE_ID_EVICT_MULTI, evict_l1=KFC.TE_ID_EVICT_L1,
        polish=dict(s1={}, l4={}, l1={}, summary={}),
        kf_parity={},
        kf_timing={},
    )

    # ---- [1/2] `scores`-only micro-polish sweep at C = 262,144
    nl_p, nit_p, gid_p, p4_p, p1_p, _, _ = _ctx_tensors(polish_c)
    comp_b_p = nseq * nl_p * 128
    h4_b_p = comp_b_p + R4 * nl_p * 4
    h1_b_p = comp_b_p + R1 * nl_p * 4
    args4_p = (q4_d, cs_d, ss_d, gid_p, p4_p)
    args1_p = (q1_d, cs_d, ss_d, gid_p, p1_p)
    l4_polish = (
        ("base_k16", "qsa_dec_front_contig_l4_scores_k16", False),
        ("ev75_epi", "qsa_dec_front_contig_l4_scores_te_id_ev75_epi", False),
        ("ev8125_epi", "qsa_dec_front_contig_l4_scores_te_id_ev8125_epi", False),
        ("ev875_epi", "qsa_dec_front_contig_l4_scores_te_id_ev875_epi", False),
        ("ev75_epi_nring2", "qsa_dec_front_contig_l4_scores_te_id_ev75_epi_nring2", False),
        ("ev8125_epi_kt6", "qsa_dec_front_contig_l4_scores_te_id_ev8125_epi_kt6", False),
        ("ev875_epi2", "qsa_dec_front_contig_l4_scores_te_id_ev875_epi2", True),
    )
    l1_polish = (
        ("base_k16", "qsa_dec_front_contig_l1_scores_k16", False),
        ("ev50_epi", "qsa_dec_front_contig_l1_scores_te_id_ev50_epi", False),
        ("ev5625_epi", "qsa_dec_front_contig_l1_scores_te_id_ev5625_epi", False),
        ("ev625_epi", "qsa_dec_front_contig_l1_scores_te_id_ev625_epi", False),
        ("ev6875_epi", "qsa_dec_front_contig_l1_scores_te_id_ev6875_epi", False),
        ("ev75_epi", "qsa_dec_front_contig_l1_scores_te_id_ev75_epi", False),
    )
    print(f"\n[1/2] Polish Sweep (`scores`-only) at C={polish_c} (comp={comp_b_p / 1e6:.2f} MB):", flush=True)
    for tag_l, key_l, arms, args, b_eff in (
        ("L4", "l4", l4_polish, args4_p, h4_b_p),
        ("L1", "l1", l1_polish, args1_p, h1_b_p),
    ):
        ref_i = _get_k1(polish_c, arms[0][1])(*args).cpu().view(torch.int32)
        ok_arms = [arms[0]]
        for lbl, kn, is_exp in arms[1:]:
            try:
                got_i = _get_k1(polish_c, kn)(*args).cpu().view(torch.int32)
                diffs = int((got_i != ref_i).sum().item())
                if diffs != 0:
                    msg = f"S1 BITWISE MISMATCH {tag_l}_{lbl}: {diffs} fp32 bit diffs"
                    print(f"  [{'SKIP (exp mismatch)' if is_exp else 'FAIL'}] {msg}", flush=True)
                    results["polish"]["s1"][f"{tag_l}_{lbl}"] = dict(status="mismatch", bit_diffs=diffs)
                    if is_exp:
                        continue
                    raise AssertionError(msg)
                print(f"  [PASS] {tag_l}_{lbl:<18s} | 0 fp32 bit diffs", flush=True)
                results["polish"]["s1"][f"{tag_l}_{lbl}"] = dict(status="ok", bit_diffs=0)
                ok_arms.append((lbl, kn, is_exp))
            except AssertionError:
                raise
            except Exception as exc:  # noqa: BLE001
                tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                print(f"  [{'SKIP (experimental)' if is_exp else 'ERROR'}] {tag_l}_{lbl}: {type(exc).__name__}: {tail}",
                      flush=True)
                results["polish"]["s1"][f"{tag_l}_{lbl}"] = dict(status="error", error=str(exc)[-600:])
                if not is_exp:
                    raise
        print(f"  -- Timing SCORES_{tag_l} C={polish_c} (HBM={b_eff / 1e6:.2f} MB):", flush=True)
        for lbl, kn, is_exp in ok_arms:
            try:
                results["polish"][key_l][lbl] = _bench_arm(polish_c, kn, args, f"{tag_l}_{lbl}", b_eff, nit_p)
            except Exception as exc:  # noqa: BLE001
                tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                print(f"  [ERROR] {tag_l}_{lbl} bench: {type(exc).__name__}: {tail}", flush=True)
                results["polish"][key_l][lbl] = dict(status="error", error=str(exc)[-600:])
                if not is_exp:
                    raise
    b4_p = results["polish"]["l4"]["base_k16"]["in_blk_us"]
    b1_p = results["polish"]["l1"]["base_k16"]["in_blk_us"]
    best4_p = min((v["in_blk_us"], k) for k, v in results["polish"]["l4"].items() if v.get("status") == "ok")
    best1_p = min((v["in_blk_us"], k) for k, v in results["polish"]["l1"].items() if v.get("status") == "ok")
    save_p_ms = round((13.0 * (b4_p - best4_p[0]) + 2.0 * (b1_p - best1_p[0])) / 1000.0, 3)
    results["polish"]["summary"] = dict(
        base_l4_us=b4_p, best_l4_arm=best4_p[1], best_l4_us=best4_p[0], save_l4_us=round(b4_p - best4_p[0], 2),
        base_l1_us=b1_p, best_l1_arm=best1_p[1], best_l1_us=best1_p[0], save_l1_us=round(b1_p - best1_p[0], 2),
        best_15call_step_save_ms=save_p_ms,
    )
    print(f"  => POLISH BEST @ C={polish_c}: L4 {best4_p[1]}={best4_p[0]:.2f} us ({best4_p[0] - b4_p:+.2f}), "
          f"L1 {best1_p[1]}={best1_p[0]:.2f} us ({best1_p[0] - b1_p:+.2f}), "
          f"15-call save={save_p_ms:+.3f} ms/step", flush=True)

    # ---- [2/2] Full K_F (`768`) S1 bitwise parity across all 4 context buckets + `all_pad` + ties
    print(f"\n[2/2] Full K_F (`768`) S1 Bitwise Parity Gate across C={parity_cs}:", flush=True)
    k_sel = SH.K_SEL
    for C in parity_cs:
        _, _, gid_c, _, _, p4_par, p1_par = _ctx_tensors(C)
        for L, R_cur, q_par_d, p_par_d, p_pad_d in (
            (L4, R4, q4_par_d, p4_par, pos4_pad_d),
            (L1, R1, q1_par_d, p1_par, pos1_pad_d),
        ):
            ref_kn = f"qsa_dec_front_contig_l{L}_dbg"
            te_kn = f"qsa_dec_front_contig_te_l{L}_768_dbg"
            for pat, a_kf in (
                ("mix_ties_pad", (q_par_d, cs_d, ss_par_d, gid_c, p_par_d)),
                ("all_pad", (q_par_d, cs_d, ss_pad_d, gid_c, p_pad_d)),
            ):
                cr, dr = _get_k1(C, ref_kn)(*a_kf)
                ct, dt = _get_k1(C, te_kn)(*a_kf)
                gr, vr = _get_ks(C, L)(cr, a_kf[4], a_kf[3])
                gt, vt = _get_ks(C, L)(ct, a_kf[4], a_kf[3])
                dr_c, dt_c = dr.cpu(), dt.cpu()
                cr_c, ct_c = cr.cpu(), ct.cpu()
                gr_c, gt_c = gr.cpu(), gt.cpu()
                vr_c, vt_c = vr.cpu(), vt.cpu()
                dbg_diffs = int((dt_c.view(torch.int32) != dr_c.view(torch.int32)).sum().item())
                cand_bad = FP.cand_set_bad(ct_c, cr_c[0], cr_c[1])
                g_diffs = int((gt_c != gr_c).sum().item())
                v_diffs = int((vt_c.view(torch.int16) != vr_c.view(torch.int16)).sum().item())
                gc_r = (vr_c[:, :k_sel * Q.RATIO].view(R_cur, k_sel, Q.RATIO)[:, :, 0] > 0.5).sum(-1)
                gc_t = (vt_c[:, :k_sel * Q.RATIO].view(R_cur, k_sel, Q.RATIO)[:, :, 0] > 0.5).sum(-1)
                gc_diffs = int((gc_t != gc_r).sum().item())
                rec = dict(
                    dbg_diffs=dbg_diffs, cand_bad=cand_bad, g_diffs=g_diffs, v_diffs=v_diffs,
                    g_count_diffs=gc_diffs, all_pad_zero=(int(gc_t.sum().item()) == 0 if pat == "all_pad" else None),
                )
                key = f"C{C}_L{L}_{pat}"
                results["kf_parity"][key] = rec
                ok = (dbg_diffs == 0 and cand_bad == (None, None) and g_diffs == 0
                      and v_diffs == 0 and gc_diffs == 0 and (pat != "all_pad" or rec["all_pad_zero"]))
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] {key:<22s} | dbg={dbg_diffs} cand_bad={cand_bad} "
                    f"grp={g_diffs} val={v_diffs} gcnt={gc_diffs}",
                    flush=True,
                )
                if not ok:
                    raise AssertionError(f"Full K_F te_id S1 mismatch on {key}: {rec}")

    # Full K_F (`scores + _select_v4`, `768`) timing A/B at C in {262k, 131k}
    print(f"\n[2/2] Full K_F (`768`) Timing A/B (legacy vs te_id) at C={bench_cs}:", flush=True)
    for C in bench_cs:
        nl_b, nit_b, gid_b, p4_b, p1_b, _, _ = _ctx_tensors(C)
        comp_b = nseq * nl_b * 128
        c_rec = dict(C=C, comp_mb=round(comp_b / 1e6, 2), l4={}, l1={}, summary={})
        print(f"  --- C={C} (comp={comp_b / 1e6:.2f} MB, items/NC={nit_b}) ---", flush=True)
        for tag_l, key_l, L, R_cur, q_d, p_d in (
            ("L4", "l4", L4, R4, q4_d, p4_b),
            ("L1", "l1", L1, R1, q1_d, p1_b),
        ):
            b_eff = comp_b + 2 * R_cur * nl_b * 4 + 2 * R_cur * k_sel * 4
            a_kf = (q_d, cs_d, ss_d, gid_b, p_d)
            leg_kn = f"qsa_dec_front_contig_l{L}"
            te_kn = f"qsa_dec_front_contig_te_l{L}_768"
            c_rec[key_l]["legacy"] = _bench_arm(C, leg_kn, a_kf, f"KF_{tag_l}_legacy", b_eff, nit_b)
            c_rec[key_l]["te_id"] = _bench_arm(C, te_kn, a_kf, f"KF_{tag_l}_te_id", b_eff, nit_b)
        d4_ib = round(c_rec["l4"]["legacy"]["in_blk_us"] - c_rec["l4"]["te_id"]["in_blk_us"], 2)
        d1_ib = round(c_rec["l1"]["legacy"]["in_blk_us"] - c_rec["l1"]["te_id"]["in_blk_us"], 2)
        d4_k1 = round(c_rec["l4"]["legacy"]["k1_us"] - c_rec["l4"]["te_id"]["k1_us"], 2)
        d1_k1 = round(c_rec["l1"]["legacy"]["k1_us"] - c_rec["l1"]["te_id"]["k1_us"], 2)
        save_ib = round((13.0 * d4_ib + 2.0 * d1_ib) / 1000.0, 3)
        save_k1 = round((13.0 * d4_k1 + 2.0 * d1_k1) / 1000.0, 3)
        c_rec["summary"] = dict(
            save_l4_in_blk_us=d4_ib, save_l1_in_blk_us=d1_ib, save_15call_in_blk_ms=save_ib,
            save_l4_k1_us=d4_k1, save_l1_k1_us=d1_k1, save_15call_k1_ms=save_k1,
        )
        print(
            f"  => FULL K_F C={C} SAVE: in_blk L4={-d4_ib:+.2f} us, L1={-d1_ib:+.2f} us ({save_ib:+.3f} ms/step) | "
            f"k1 L4={-d4_k1:+.2f} us, L1={-d1_k1:+.2f} us ({save_k1:+.3f} ms/step)",
            flush=True,
        )
        results["kf_timing"][str(C)] = c_rec

    (out / "summary_kf_te_ab.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


def run_kf_l4_fix(iters: int, warm: int, dry: bool, contexts: tuple[int, ...] = (262144, 131072),
                  arm_set: str = "fix") -> int:
    """Fast (~2 min) 1-core silicon A/B isolating j595's +122 us/L fused `KF_L4` `te_id` cliff at C=262k & C=131k:
      - `legacy` (`qsa_dec_front_contig_l4`) vs:
        * `fused_base` (`k8, r4, sync, kt4, ev875`)
        * `fused_k8_r4_act` (isolates `dma_q='act'` vs `'sync'`)
        * `fused_k16_r2_act` (legacy-matched `k16, r2, act, kt3`)
        * `fused_k8_r2_act` (min-SBUF `k8, r2, act, kt3`, -16 KiB/part vs legacy)
        * `fused_ev625_k8_r2_act` (`k8, r2, act, kt3, ev625`)
        * `fused_k8_r2_act_epi2` (`k8, r2, act, kt3, ev875, pred_mask_epi=True`, -7 KiB/part more SBUF)
        * `split2` (2-launch: `l4_scores_te_id_ev875_epi2` -> standalone `qsa_dec_front_sel_v4_nosb_768`)
        * `select_only` (standalone `qsa_dec_front_sel_v4_nosb_768` floor)
      - Plus `KF_L1` (`legacy` vs updated `TE_ID_EVICT_L1` fused vs `split2` `ev6875_epi -> sel_v4_nosb_768`).
      Every arm passes strict `cand_set_bad == (None, None)` S1 gate on `mix_ties_pad` (gauss, `-0.0`, pad, 200/800 ties)
      & `all_pad` vs `legacy` before timing (`k1` & `k4 in_blk`)."""
    if not dry:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        if "NEURON_RT_VISIBLE_CORES" not in os.environ:
            cores = common.job_cores(1)
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[0])
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_front_scores_contig_nki as KFC
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    os.chdir(common.fresh_tmp(f"qfpd_kf_l4_{arm_set}_"))
    for k, v in (("cache_size_limit", 1024), ("recompile_limit", 1024), ("accumulated_recompile_limit", 100000)):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, v)
    SH.configure(2, sink=True)
    if dry:
        _sim_kernels(FP, SH)
        contexts = (16384,)
    dev = torch.device("cpu") if dry else rt.device(0)
    cc = (lambda f: f) if dry else rt.compile
    out = common.out_dir()

    L4, L1 = 4, 1
    R4 = 32 if dry else 96
    nseq = R4 // L4
    R1 = nseq
    max_c = max(contexts)
    max_nlb = max_c // SH.TOK_PER_SB
    max_nl = max_nlb * SH.GPB
    shard = 1
    k_sel = SH.K_SEL

    print(
        f"=== KF_L4 Fusion-Cliff Fix A/B (arm_set={arm_set}, contexts={contexts}, R4={R4}/L4, R1={R1}/L1, "
        f"TE_ID_EVICT_MULTI={KFC.TE_ID_EVICT_MULTI}, TE_ID_EVICT_L1={KFC.TE_ID_EVICT_L1}, "
        f"iters={iters}, warm={warm}, dry={dry}) ===",
        flush=True,
    )

    g = torch.Generator().manual_seed(202610)
    q4 = (torch.randn(R4, 4, 128, generator=g) * 0.6).to(torch.bfloat16)
    q1 = q4[::L4].contiguous()
    cs = (torch.randn(nseq + 4, max_nlb, 8, 128, generator=g) * 0.5).clamp(-200.0, 200.0).to(torch.float8_e4m3fn)
    cs[0] = 0
    cs[3, 0] = -0.0
    cs[nseq + 2] = 0
    cs[nseq + 2, :50] = 2.0
    cs[nseq + 2, 50:75] = 1.0
    cs[nseq + 3] = 0
    cs[nseq + 3, :50] = 2.0
    cs[nseq + 3, 50:150] = 1.0
    seq_slots = torch.arange(1, nseq + 1, dtype=torch.int32)
    ss_par = seq_slots.clone()
    ss_par[1], ss_par[2], ss_par[nseq - 1] = 0, nseq + 2, nseq + 3
    q4_par = q4.clone()
    q4_par[2 * L4:3 * L4] = 0.25
    q4_par[(nseq - 1) * L4:nseq * L4] = 0.25
    q1_par = q4_par[::L4].contiguous()
    gid_full = SH.gid_table(max_nl, shard)

    q4_d, q1_d = q4.to(dev), q1.to(dev)
    q4_par_d, q1_par_d = q4_par.to(dev), q1_par.to(dev)
    cs_d = cs.to(dev)
    ss_d, ss_par_d = seq_slots.to(dev), ss_par.to(dev)
    ss_pad_d = torch.zeros(nseq, dtype=torch.int32).to(dev)
    p4_pad_d = torch.zeros(R4, dtype=torch.int32).to(dev)
    p1_pad_d = torch.zeros(R1, dtype=torch.int32).to(dev)

    def _dep_slots(ss_in, out_t):
        return ss_in + (out_t.reshape(-1)[:1].float().abs() > 3.0e38).to(torch.int32).view(1)

    sel_fn = FP.kernel("qsa_dec_front_sel_v4_nosb_768")[FP.PROGRAMS]
    results = dict(arm_set=arm_set, contexts=list(contexts), R4=R4, R1=R1, evict_multi=KFC.TE_ID_EVICT_MULTI,
                   evict_l1=KFC.TE_ID_EVICT_L1, by_context={})

    for C in contexts:
        nlb = C // SH.TOK_PER_SB
        nl_c = nlb * SH.GPB
        n_it = (nseq // FP.PROGRAMS) * (nlb // 128)
        comp_b = nseq * nl_c * 128
        gid_d = gid_full[:nl_c].contiguous().to(dev)
        p4 = torch.tensor([C - 64 - (b * 13) % 1024 + j for b in range(nseq) for j in range(L4)], dtype=torch.int32)
        p4[0:L4] = torch.tensor([0, 3, 2047, 2048], dtype=torch.int32)
        p1 = p4[::L4].contiguous()
        p4_par = p4.clone()
        p4_par[1 * L4:2 * L4] = 0
        p4_par[2 * L4:3 * L4] = C - 4
        p4_par[(nseq - 1) * L4:nseq * L4] = C - 4
        p1_par = p4_par[::L4].contiguous()
        p4_d, p1_d = p4.to(dev), p1.to(dev)
        p4_par_d, p1_par_d = p4_par.to(dev), p1_par.to(dev)

        def _make_pair(spec):
            """Return `(f1_compiled, f4_compiled)` for either a single fused kernel name or `('split', sc_kn)`."""
            if isinstance(spec, str):
                k_fn = FP.kernel(spec)[FP.PROGRAMS]
                f1 = cc(lambda q_, cs_, ss_, g_, p_, _k=k_fn: _k(q_, cs_, ss_, g_, p_))

                def f4(*a, _k=k_fn):
                    cur = list(a)
                    outs = []
                    for _ in range(4):
                        o = _k(*cur)
                        outs.append(o)
                        cur[2] = _dep_slots(cur[2], o)
                    return tuple(outs)

                return f1, cc(f4)
            _, sc_kn = spec
            sc_fn = FP.kernel(sc_kn)[FP.PROGRAMS]
            f1 = cc(lambda q_, cs_, ss_, g_, p_, _sc=sc_fn, _sl=sel_fn: _sl(_sc(q_, cs_, ss_, g_, p_), g_))

            def f4(*a, _sc=sc_fn, _sl=sel_fn):
                cur = list(a)
                outs = []
                for _ in range(4):
                    o = _sl(_sc(*cur), cur[3])
                    outs.append(o)
                    cur[2] = _dep_slots(cur[2], o)
                return tuple(outs)

            return f1, cc(f4)

        def _bench_pair(f1, f4, args, label: str, b_eff: float, spec_repr: str):
            m1 = sweep(rt, torch, f1, args, iters, warm, profile=not dry, dry=dry)
            m4 = sweep(rt, torch, f4, args, iters, warm, profile=not dry, dry=dry)
            ib = round((m4["device_us"] - m1["device_us"]) / 3.0, 2)
            gbs = round(b_eff / (ib * 1e3), 1) if ib > 0 else 0.0
            print(
                f"  {label:<28s} | k1={m1['device_us']:7.2f} us | in_blk={ib:7.2f} us | "
                f"{gbs:6.1f} GB/s (p90={m1.get('p90_us', 0):7.2f})",
                flush=True,
            )
            return dict(status="ok", spec=spec_repr, label=label, k1_us=m1["device_us"], k4_us=m4["device_us"],
                        in_blk_us=ib, eff_gbs=gbs)

        def _bench_sel_only(sc_kn: str, args_sc, label: str, R_cur: int):
            sc_fn = FP.kernel(sc_kn)[FP.PROGRAMS]
            h_d = cc(lambda q_, cs_, ss_, g_, p_, _k=sc_fn: _k(q_, cs_, ss_, g_, p_))(*args_sc)
            f1 = cc(lambda h_, g_, _sl=sel_fn: _sl(h_, g_))

            def f4(h_, g_, _sl=sel_fn):
                cur_g = g_
                outs = []
                for _ in range(4):
                    o = _sl(h_, cur_g)
                    outs.append(o)
                    cur_g = cur_g + (o.reshape(-1)[:1].abs() > 3.0e38).to(cur_g.dtype).view(1)
                return tuple(outs)

            return _bench_pair(f1, cc(f4), (h_d, gid_d), label, R_cur * nl_c * 4 + 2 * R_cur * k_sel * 4,
                               "qsa_dec_front_sel_v4_nosb_768")

        if arm_set == "ev100":
            l4_arms = (
                ("legacy", "qsa_dec_front_contig_l4", False),
                ("prod_ev875_k8_r2_act_kt3", "qsa_dec_front_contig_te_l4_768", False),
                ("ev100_k8_r2_act_kt3", "qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt3", False),
                ("ev100_k8_r2_act_kt2", "qsa_dec_front_contig_te_l4_fix_ev100_k8_r2_act_kt2", False),
                ("ev875_k8_r2_act_kt2", "qsa_dec_front_contig_te_l4_fix_ev875_k8_r2_act_kt2", False),
                ("ev100_k16_r2_sync_kt2", "qsa_dec_front_contig_te_l4_fix_ev100_k16_r2_sync_kt2", False),
                ("ev875_k16_r2_sync_kt2", "qsa_dec_front_contig_te_l4_fix_ev875_k16_r2_sync_kt2", False),
            )
            l1_arms = (
                ("legacy", "qsa_dec_front_contig_l1", False),
                ("prod_ev6875_k8_r2_act_kt3", "qsa_dec_front_contig_te_l1_768", False),
                ("r2_act_kt2", "qsa_dec_front_contig_te_l1_fix_r2_act_kt2", False),
            )
        else:
            l4_arms = (
                ("legacy", "qsa_dec_front_contig_l4", False),
                ("fused_base", "qsa_dec_front_contig_te_l4_768", False),
                ("fused_k8_r4_act", "qsa_dec_front_contig_te_l4_fix_k8_r4_act", False),
                ("fused_k16_r2_act", "qsa_dec_front_contig_te_l4_fix_k16_r2_act", False),
                ("fused_k8_r2_act", "qsa_dec_front_contig_te_l4_fix_k8_r2_act", False),
                ("fused_ev625_k8_r2_act", "qsa_dec_front_contig_te_l4_fix_ev625_k8_r2_act", False),
                ("fused_k8_r2_act_epi2", "qsa_dec_front_contig_te_l4_fix_k8_r2_act_epi2", True),
                ("split2_epi2", ("split", "qsa_dec_front_contig_l4_scores_te_id_ev875_epi2"), True),
            )
            l1_arms = (
                ("legacy", "qsa_dec_front_contig_l1", False),
                (f"fused_{KFC.TE_ID_EVICT_L1}", "qsa_dec_front_contig_te_l1_768", False),
                ("split2_ev6875", ("split", "qsa_dec_front_contig_l1_scores_te_id_ev6875_epi"), False),
            )

        c_res = dict(C=C, comp_mb=round(comp_b / 1e6, 2), items_per_nc=n_it, s1={}, l4={}, l1={}, summary={})
        print(f"\n-------------------- C = {C} (comp={comp_b / 1e6:.2f} MB, items/NC={n_it}) --------------------",
              flush=True)

        for tag_l, key_l, arms, R_cur, q_d, p_d, qp_d, pp_d, ppad_d, sc_base in (
            ("L4", "l4", l4_arms, R4, q4_d, p4_d, q4_par_d, p4_par_d, p4_pad_d, "qsa_dec_front_contig_l4_scores_k16"),
            ("L1", "l1", l1_arms, R1, q1_d, p1_d, q1_par_d, p1_par_d, p1_pad_d, "qsa_dec_front_contig_l1_scores_k16"),
        ):
            b_eff = comp_b + 2 * R_cur * nl_c * 4 + 2 * R_cur * k_sel * 4
            a_time = (q_d, cs_d, ss_d, gid_d, p_d)
            par_cases = (
                ("mix", (qp_d, cs_d, ss_par_d, gid_d, pp_d)),
                ("pad", (qp_d, cs_d, ss_pad_d, gid_d, ppad_d)),
            )
            print(f"[{tag_l}] S1 Parity + Timing (HBM={b_eff / 1e6:.2f} MB):", flush=True)
            ref_f1, ref_f4 = _make_pair(arms[0][1])
            refs = {pat: ref_f1(*pa).cpu() for pat, pa in par_cases}
            c_res[key_l][arms[0][0]] = _bench_pair(ref_f1, ref_f4, a_time, f"KF_{tag_l}_{arms[0][0]}", b_eff,
                                                   str(arms[0][1]))
            if arm_set == "fix":
                c_res[key_l]["select_only"] = _bench_sel_only(sc_base, a_time, f"SEL_{tag_l}_only", R_cur)

            for lbl, spec, is_exp in arms[1:]:
                try:
                    f1, f4 = _make_pair(spec)
                    s1_info = {}
                    for pat, pa in par_cases:
                        got = f1(*pa).cpu()
                        ref = refs[pat]
                        bad = FP.cand_set_bad(got, ref[0], ref[1])
                        bdiff = int((got.view(torch.int32) != ref.view(torch.int32)).sum().item())
                        s1_info[pat] = dict(cand_bad=bad, bit_diffs=bdiff)
                        if bad != (None, None) or bdiff != 0:
                            raise ValueError(f"S1 mismatch ({pat}): cand_bad={bad}, bit_diffs={bdiff}")
                    c_res["s1"][f"{tag_l}_{lbl}"] = dict(status="ok", **s1_info)
                    c_res[key_l][lbl] = _bench_pair(f1, f4, a_time, f"KF_{tag_l}_{lbl}", b_eff, str(spec))
                except Exception as exc:  # noqa: BLE001
                    tail = str(exc).strip().splitlines()[-1] if str(exc).strip() else repr(exc)
                    print(f"  [{'SKIP (exp)' if is_exp else 'ERROR'}] KF_{tag_l}_{lbl}: {type(exc).__name__}: {tail}",
                          flush=True)
                    c_res["s1"][f"{tag_l}_{lbl}"] = dict(status="error", error=str(exc)[-600:])
                    c_res[key_l][lbl] = dict(status="error", error=str(exc)[-600:])
                    if not is_exp:
                        raise

        leg4 = c_res["l4"]["legacy"]["in_blk_us"]
        leg1 = c_res["l1"]["legacy"]["in_blk_us"]
        best4 = min((v["in_blk_us"], k) for k, v in c_res["l4"].items()
                    if k != "select_only" and v.get("status") == "ok")
        best1 = min((v["in_blk_us"], k) for k, v in c_res["l1"].items()
                    if k != "select_only" and v.get("status") == "ok")
        save_ms = round((13.0 * (leg4 - best4[0]) + 2.0 * (leg1 - best1[0])) / 1000.0, 3)
        c_res["summary"] = dict(
            leg_l4_us=leg4, best_l4_arm=best4[1], best_l4_us=best4[0], save_l4_us=round(leg4 - best4[0], 2),
            leg_l1_us=leg1, best_l1_arm=best1[1], best_l1_us=best1[0], save_l1_us=round(leg1 - best1[0], 2),
            best_15call_step_save_ms=save_ms,
        )
        print(f"  => C={C} WINNER: L4 {best4[1]}={best4[0]:.2f} us ({best4[0] - leg4:+.2f} vs legacy {leg4:.2f}), "
              f"L1 {best1[1]}={best1[0]:.2f} us ({best1[0] - leg1:+.2f} vs legacy {leg1:.2f}), "
              f"15-call save={save_ms:+.3f} ms/step", flush=True)
        results["by_context"][str(C)] = c_res

    (out / f"summary_kf_l4_{arm_set}.json").write_text(json.dumps(results, indent=1, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=78.0, help="no new timed region after this (from the start)")
    ap.add_argument("--stall", type=float, default=900.0, help="stall timeout (s): no rank progress -> exit 124")
    ap.add_argument("--dry-cpu", action="store_true", help="CPU rehearsal: simulated kernels, 16k shapes, no device")
    ap.add_argument("--r96-ab", action="store_true",
                    help="fast 1-core silicon A/B for GO#1 (K_F contig R=96) & GO#3 (K_S V4 R=96) at 131k & 262k")
    ap.add_argument("--scores-xray", action="store_true",
                    help="fast 1-core silicon X-Ray + bit-exact A/B for static 4D `_scores_contig` at C=262,144")
    ap.add_argument("--scores-te-ab", action="store_true",
                    help="fast 1-core silicon A/B for TensorE FP8 `te_id` / `te_nt_fp8` / `alt_cast_clean` at 262k & 131k")
    ap.add_argument("--scores-te-sweep", action="store_true",
                    help="fast 1-core silicon sweep on `te_id` ev75/ev875/ev100/actcopy/epi/noepi at 262k & 131k")
    ap.add_argument("--kf-te-ab", action="store_true",
                    help="1-core silicon `te_id` micro-polish sweep + full production K_F parity (16k..262k) & A/B")
    ap.add_argument("--kf-l4-fix", action="store_true",
                    help="1-core silicon A/B isolating j595 fused KF_L4 te_id cliff (fused knobs vs 2-launch split)")
    ap.add_argument("--kf-l4-ev100", action="store_true",
                    help="1-core silicon final `ev100` + `kt_bufs=2` fused K_F check at 262k & 131k")
    a = ap.parse_args()
    if a.r96_ab:
        return run_r96_ab(a.iters, a.warm, a.dry_cpu)
    if a.scores_xray:
        return run_scores_xray(a.iters, a.warm, a.dry_cpu)
    if a.scores_te_ab:
        return run_scores_te_ab(a.iters, a.warm, a.dry_cpu)
    if a.scores_te_sweep:
        return run_scores_te_sweep(a.iters, a.warm, a.dry_cpu)
    if a.kf_te_ab:
        return run_kf_te_ab(a.iters, a.warm, a.dry_cpu)
    if a.kf_l4_fix:
        return run_kf_l4_fix(a.iters, a.warm, a.dry_cpu)
    if a.kf_l4_ev100:
        return run_kf_l4_fix(a.iters, a.warm, a.dry_cpu, arm_set="ev100")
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
