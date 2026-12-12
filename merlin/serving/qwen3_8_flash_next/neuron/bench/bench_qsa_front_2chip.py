"""The fused sharded QSA prefill front selection (plan 20; ops/qsa.md "Fused prefill front selection") against the
served rotational select, on ONE rank of AGENTX_2CHIP's layout (TP8, kv_shards 4: rank 0 = KV head 0, shard 0),
piece by piece, after the device self-test.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_front_2chip [--ranks 4]

Per rank: `qsa_sharded.front_self_test` at the rank's widths first (rows 512 / 1,024; a failure is recorded and the
timings still run, flagged), then per (T, C) (chunk end = the bucket top), on identical inputs (bench_qsa_prefill_2chip
`Case`: synthetic layer weights, random pools, the served projections and fp32 scores):
  A_select   the served selection from the scores (select "nki": select_split, or select_count for (T, C) in
             SPLIT_OFF, with the rotational NKI top-k, torch masked values and counting, the plan 9 bias kernel)
  B_select   the same with plan 6's radix values kernel (`qsa_topk512v`, unchanged) in 64-row launches as the top-k
  C_select   select_fused (K_A + K_B + K_C and their glue)
  K_A / K_B / K_C   each fused kernel alone (with its glue), on the case's scores / candidates / stats
  K_S        the fused front's indexer scores kernel alone (fp32 dots), on the case's queries and gathered keys
  scores     precision: K_S and the served standalone fp32 scores (the torch matmul as compiled) against the host's
             fp64 scores (max error / row max), their differing entries, and the rows the difference moves in the
             host's stable selection (all T rows)
  A_front / C_front prefill_front as served with PREFILL_SELECT "rotational" / "fused" (projections, then the
             scores, barrier and selection / K_S and select_fused)
  probe      where the fused front's T 512 difference starts (j127 / j134: C_front moved one group on 14-31 of 64
             quarter rows while K_S = the standalone scores bit for bit): prefill_front's fused branch inlined,
             returning its in-graph q_idx, gathered keys, K_S scores and bias, each against the standalone projection
             / keys / scores / served selection (an extra-output graph: also records whether the difference survives
             it); and, without changing any graph, the A_front / C_front outputs q, gate and the comp / k / v cache
             rows each front call wrote (A_front, C_front must run before it)
  probe_a    the same for the control branch (torch scores, barrier, served selection)
  probe_bar  `probe` with q_idx and the gathered keys materialised (`fusion_barrier`) before K_S
  accuracy   which side is more accurate: the standalone projection, both fronts (their cache writes and outputs,
             no graph change) and the probes (q_idx, keys, scores, bias) against a host fp64 reference from the same
             inputs and weights (`_ref64`: no intermediate rounding): bf16 tensors as rel-L2, max error / row max
             and the fraction of elements that are not the correctly rounded fp64 value; scores as rel-L2 and max
             error / row max; selections as quarter rows that differ from the stable selection on the fp64 scores
             (rounded to fp32). After the pieces it reads.
  bitwise    the bias of the served select's counting on all T rows (select_count, rotational top-k, the bias
             kernel) against the fused kernels run as all 8 ranks of the TP group would (K_A for both KV heads, K_B for
             all 8 quarters, K_C), bit for bit on every row; and the A_front / C_front biases on the rows where the
             single-rank stand-ins agree (the first T / 8: this rank's own quarter of R_0)
The collectives are single-rank stand-ins of the right shapes (all-gather = 4 / 8 copies, as bench_qsa_prefill_2chip),
so the 4 shards' candidates are identical copies (exact ties at every threshold). Device time from the NRT system
profile (`rt.device_bench`), driver device-memory counters per piece, kernel SHA-256s with every row (the NKI cache
keys on the entry source only). Rows -> $VIBESYS_ARTIFACTS_DIR/qsa_front_parts.jsonl; the C buckets are spread over
--ranks cores (no collectives).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_2chip import (Case, _weights, device_memory,
                                                                                kernel_sha)
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

TS = (1024, 512)
CS = (16384, 65536, 131072, 262144)
PIECES = ("A_select", "B_select", "C_select", "K_A", "K_B", "K_C", "K_S", "scores", "A_front", "C_front", "probe",
          "probe_a", "probe_bar", "accuracy", "bitwise")
PROBES = ("probe", "probe_a", "probe_bar")


def _fns(T, NL):
    """{piece: compiled fn} of the arms; every tensor a piece reads is an argument."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    C = NL * 16
    split = (T, C) not in S.SPLIT_OFF
    ag = lambda t: torch.cat([t] * S.KV_SHARDS, 0)  # noqa: E731 - single-rank stand-ins (shapes only)
    ag_tp = lambda t: torch.cat([t] * 8, 0)  # noqa: E731

    def topk_radix64(x, k):  # plan 6's values kernel, unchanged, in launches of <= 64 rows
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).float().contiguous()
        vs, ids = [], []
        for r0 in range(0, x2.shape[0], S.DECODE_KERNEL_ROWS):
            idx, val = S._DECODE_NKI["topkv"][2](x2[r0:r0 + S.DECODE_KERNEL_ROWS].contiguous())
            vs.append(val)
            ids.append(idx)
        return torch.cat(vs).reshape(*shp[:-1], k), torch.cat(ids).reshape(*shp[:-1], k)

    def served(sc, pos, shard, tp_rank, topk_fn, use_split):
        out = S.selection_output("nki", pos.view(1, T), shard)
        if use_split:
            return S.select_split(sc, pos.view(1, T), shard, tp_rank, topk_fn, ag, ag_tp, out)
        return S.select_count(sc, pos.view(1, T), shard, topk_fn, ag, out)

    def a_select(sc, pos, shard, tp_rank):
        return served(sc, pos, shard, tp_rank, Q._topk_nki_vi, split)

    def b_select(sc, pos, shard, tp_rank):
        return served(sc, pos, shard, tp_rank, topk_radix64, split)

    def c_select(sc, pos, shard, tp_rank):
        return S.select_fused(sc, pos.view(1, T), shard, tp_rank, ag, ag_tp)

    def k_a(sc, pos, shard, tp_rank):
        nvl, s8 = S.front_aux(pos.view(1, T), shard, NL)
        return S.local_topk512_nki(sc, nvl, s8, tp_rank)

    def k_b(cand, shard):
        return S.count_stats_nki(ag(cand).reshape(S.KV_SHARDS * T, S.K_SEL), shard)

    def k_c(sc, st):
        return S.group_bias_scores_nki(sc, st)

    def k_s(q_idx, ctx):
        return S.front_scores_nki(q_idx, ctx)

    def ctx_of(comp, lbt):
        return Q.gather_context(comp, lbt.view(1, -1))

    def front_a(x, w, c, rope, pos, seq_end, lbt, shard, tp_rank):  # traced with PREFILL_SELECT "rotational"
        return S.prefill_front(x, w, c, rope, pos, seq_end, lbt, shard, ag=ag, tp_rank=tp_rank, ag_tp=ag_tp)

    def front_c(x, w, c, rope, pos, seq_end, lbt, shard, tp_rank):  # traced with PREFILL_SELECT "fused"
        return S.prefill_front(x, w, c, rope, pos, seq_end, lbt, shard, ag=ag, tp_rank=tp_rank, ag_tp=ag_tp)

    def probe_of(kind):  # prefill_front's fused ("probe", "probe_bar") or control ("probe_a") branch, inlined
        def run(x, w, c, rope, pos, seq_end, lbt, shard, tp_rank):
            p, lb = pos.view(1, T), lbt.view(1, -1)
            _, _, q_idx = S._project_write(x, w, c, rope, pos, p, lb, shard, p < seq_end.view(1, 1),
                                           p[:, 0] // Q.RATIO, T // Q.RATIO + 1, seq_end.view(1))
            ctx = Q.gather_context(c["comp"], lb)
            if kind == "probe_a":
                sc = G.fusion_barrier(Q.indexer_scores(q_idx[None], ctx))
                return q_idx, ctx, sc, served(sc, pos, shard, tp_rank, Q._topk_nki_vi, split)
            if kind == "probe_bar":
                q_idx, ctx = G.fusion_barrier(q_idx), G.fusion_barrier(ctx)
            sc = S.front_scores_nki(q_idx, ctx)
            return q_idx, ctx, sc, S.select_fused(sc, p, shard, tp_rank, ag, ag_tp)
        return run

    def a_all(sc, pos, shard):  # the served counting on all T rows (no TP split: no TP stand-in in the result)
        return served(sc, pos, shard, None, Q._topk_nki_vi, False)

    def c_emul(sc, pos, shard):  # the fused kernels as the TP group's 8 ranks run them (identical shards)
        nvl, s8 = S.front_aux(pos.view(1, T), shard, NL)
        stats = []
        for h in (0, 1):
            cand = S.local_topk512_nki(sc, nvl, s8, torch.full((1,), 4 * h, dtype=torch.int64, device=sc.device))
            ca = ag(cand).reshape(S.KV_SHARDS * T, S.K_SEL)
            for s_ in range(S.KV_SHARDS):
                stats.append(S.count_stats_nki(ca, torch.full((1,), s_, dtype=torch.int64, device=sc.device)))
        st_all = torch.cat(stats, 0)                                     # [T, 8], rows in order (h, s)
        og = S.open_group_local(pos.view(1, T), shard).reshape(T, 1)
        z = torch.zeros_like(nvl)
        st = torch.cat([st_all[:, 0:2], st_all[:, 3:4], og, nvl, s8, z, z], dim=-1)  # identical shards: any quota
        return S.group_bias_scores_nki(sc, st)

    return {k: rt.compile(f) for k, f in dict(A_select=a_select, B_select=b_select, C_select=c_select, K_A=k_a,
                                              K_B=k_b, K_C=k_c, K_S=k_s, ctx=ctx_of, A_front=front_a,
                                              C_front=front_c, a_all=a_all, c_emul=c_emul,
                                              **{k: probe_of(k) for k in PROBES}).items()}


def _ref64(T, NL, case, w, comp_ctx):
    """Host fp64 reference of the case's chunk on rank 0 / shard 0 from its own inputs and weights (no intermediate
    rounding; the rope table is the served fp32 one): q_idx [T, 4, 128], q [T, Hq, 256], gate, the compressed keys
    of the chunk's groups the shard owns (comp [n, 128] at local groups lg), and the scores [1, T, NL] over the
    standalone context with those rows replaced (comp_ctx: [1, NL, 128] bf16, the standalone projection's cache)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    pos = case.pos.cpu().long()
    rope = case.rope.cpu()
    xd = case.x.cpu().double()
    cos, sin = (t.double() for t in Q.rope_lookup(rope, pos))

    def norm(v, wl):
        return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + Q.EPS) * (1.0 + wl.double())

    def rope_(v, c, s):  # as Q._rope: NeoX rotation of the first 2 * half channels
        h = c.shape[-1]
        x1, x2 = v[..., :h], v[..., h:2 * h]
        c, s = c[:, None, :], s[:, None, :]
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s, v[..., 2 * h:]), dim=-1)

    qk = xd @ w["idx_qk"].double().T
    HI = Q.IDX_HEADS * Q.IDX_DIM
    q_idx = rope_(norm(qk[:, :HI].reshape(T, Q.IDX_HEADS, Q.IDX_DIM), w["idx_q_ln"]), cos, sin)
    qg = (xd @ w["q_proj"].double().T).view(T, -1, 2 * Q.HEAD_DIM)
    q = rope_(norm(qg[..., :Q.HEAD_DIM], w["q_norm"]), cos, sin)
    g = torch.arange(T // Q.RATIO) + int(pos[0]) // Q.RATIO
    c4, s4 = (t.double() for t in Q.rope_lookup(rope, g * Q.RATIO))
    pooled = qk[:, HI:].reshape(T // Q.RATIO, Q.RATIO, Q.IDX_DIM).mean(1)
    comp = rope_(norm(pooled, w["idx_k_ln"])[:, None, :], c4, s4)[:, 0]
    lg, owner = S.gid_to_local(g)
    own = owner == 0
    ctx = comp_ctx[0].double().clone()
    ctx[lg[own]] = comp[own]
    sc = torch.cat([torch.matmul(q_idx[r:r + 128].reshape(-1, Q.IDX_DIM), ctx.T).view(-1, Q.IDX_HEADS, NL)
                    .clamp_min(0).sum(1) / Q.IDX_DIM ** 0.5 for r in range(0, T, 128)])
    return dict(q_idx=q_idx, q=q, gate=qg[..., Q.HEAD_DIM:], comp=comp[own], lg=lg[own], scores=sc[None])


def _ref_served(T, case, w, comp_ctx, pool_shapes, lg):
    """The served formulas on the host (CPU torch, their bf16 intermediate roundings) from the same inputs: q_idx,
    q, gate, the compressed keys at local groups lg, and the scores over comp_ctx with those rows replaced."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    cache = {k: torch.zeros(shp, dtype=torch.bfloat16) for k, shp in pool_shapes.items()}
    pos = case.pos.cpu()
    p, lbt = pos.view(1, T), case.lbt.cpu().view(1, -1)
    seq_end = case.seq_end.cpu()
    q, gate, q_idx = S._project_write(case.x.cpu(), w, cache, case.rope.cpu(), pos, p, lbt,
                                      torch.zeros(1, dtype=torch.int64), p < seq_end.view(1, 1), p[:, 0] // Q.RATIO,
                                      T // Q.RATIO + 1, seq_end.view(1))
    comp = Q.gather_context(cache["comp"], lbt)[0, lg]
    ctx = comp_ctx.clone()
    ctx[0, lg] = comp
    return dict(q_idx=q_idx, q=q, gate=gate, comp=comp, scores=Q.indexer_scores(q_idx[None], ctx))


def _err(got, ref, bf16=True):
    """got vs the fp64 ref: rel-L2, max |error| / row max |ref| (rows: the last dim), and for bf16 outputs the
    fraction of elements that are not the correctly rounded ref."""
    import torch

    d = got.double() - ref
    out = dict(rel_l2=float(d.norm() / ref.norm()),
               max_rel=float((d.abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)).max()))
    if bf16:
        out["misround"] = float((got.double() != ref.to(torch.bfloat16).double()).double().mean())
    return out


def _differ(got, want) -> dict:
    """got vs the host's served formulas: the fraction of elements that differ, rel-L2 of the difference."""
    d = got.double() - want.double()
    return dict(frac=float((got != want).double().mean()), rel_l2=float(d.norm() / want.double().norm()))


def _accuracy(T, C, NL, case, w, env, a_ref, pool_shapes) -> dict:
    """The accuracy piece (see the module docstring) -> {source: {tensor: errors}}; each source's "host" entry: its
    difference from the served formulas run on the host (`_ref_served`)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    r = _ref64(T, NL, case, w, env["standalone_comp_ctx"])
    h = _ref_served(T, case, w, env["standalone_comp_ctx"], pool_shapes, r["lg"])
    pos = case.pos.cpu().view(1, T).long()
    shard = torch.zeros(1, dtype=torch.int64)
    ag4 = lambda t: torch.cat([t] * S.KV_SHARDS, 0)  # noqa: E731
    sel = S.select_count(r["scores"].float(), pos, shard, S._topk_stable_vi32, ag4)
    g64 = S.group_bias(sel, S.open_group_local(pos, shard))
    q = T // 8

    def sel_rows(bias):
        return int((bias[:, :q] != g64[:, :q]).any(-1).sum())

    hsel = S.group_bias(S.select_count(h["scores"], pos, shard, S._topk_stable_vi32, ag4),
                        S.open_group_local(pos, shard))

    def entry(sel_bias, **ts):
        o = {k: _err(v, r[k], k != "scores") for k, v in ts.items()}
        o["host"] = {k: _differ(v, h[k]) for k, v in ts.items()}
        o["sel64_rows"] = sel_rows(sel_bias)
        o["host_sel_rows"] = int((sel_bias[:, :q] != hsel[:, :q]).any(-1).sum())
        return o

    out = {"ref": dict(quarter_rows=q, comp_rows=int(r["lg"].numel()), host_sel64_rows=sel_rows(hsel),
                       host=dict(q_idx=_err(h["q_idx"], r["q_idx"]), comp=_err(h["comp"], r["comp"]),
                                 scores=_err(h["scores"], r["scores"], False)))}
    out["standalone"] = entry(a_ref, q_idx=env["standalone_q_idx"], comp=env["standalone_comp_ctx"][0, r["lg"]],
                              scores=env["standalone_scores"])
    for nm in ("A_front", "C_front"):
        if f"{nm}_comp" in env:
            ctx = env[f"{nm}_comp"].reshape(-1, env[f"{nm}_comp"].shape[-1])
            out[nm] = entry(env[f"{nm}_groups"], comp=ctx[r["lg"]], q=env[f"{nm}_q"], gate=env[f"{nm}_gate"])
    for nm in PROBES:
        if nm in env:
            e = env[nm]
            out[nm] = entry(e["bias"], q_idx=e["q_idx"], comp=e["ctx"][0, r["lg"]], scores=e["scores"])
    return out


def run_shape(T, C, dev, w, names, iters, core, log, beat):
    """Yield one row per piece of (T, C)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    case = Case(T, C, C, dev, w)
    NL = C // 16
    base = case.pieces()
    fns = _fns(T, NL)
    c = case.cache
    proj = base["project"](case.x, case.w, c, case.rope, case.pos, case.seq_end, case.lbt, case.shard)
    sc = base["scores"](proj[2], c["comp"], case.lbt)
    rt.wait(sc)
    env = {"standalone_q_idx": proj[2].cpu(),  # before any front rewrites the cache
           "standalone_comp_ctx": Q.gather_context(c["comp"].cpu(), case.lbt.cpu().view(1, -1))}

    def a_ref():  # the served selection on the standalone scores, all T rows
        if "a_ref" not in env:
            env["a_ref"] = fns["a_all"](sc, case.pos, case.shard).cpu()
        env["standalone_scores"] = sc.cpu()
        return env["a_ref"]

    def cand():
        if "cand" not in env:
            env["cand"] = fns["K_A"](sc, case.pos, case.shard, case.tp_rank)
            rt.wait(env["cand"])
        return env["cand"]

    def ctx():
        if "ctx" not in env:
            env["ctx"] = fns["ctx"](c["comp"], case.lbt)
            rt.wait(env["ctx"])
        return env["ctx"]

    def st():  # K_C's stats input: the case's own (thr, on, quota) from the fused count, built on the host
        if "st" not in env:
            stq = fns["K_B"](cand(), case.shard).cpu()
            pos = torch.arange(C - T, C).view(1, T)
            shard = torch.zeros(1, dtype=torch.int64)
            nvl, s8 = S.front_aux(pos, shard, NL)
            full = stq.repeat(8, 1)
            og = S.open_group_local(pos, shard).reshape(T, 1)
            z = torch.zeros_like(nvl)
            env["st"] = torch.cat([full[:, 0:2], full[:, 3:4], og, nvl, s8, z, z], dim=-1).to(dev)
        return env["st"]

    args = {
        "A_select": lambda: (sc, case.pos, case.shard, case.tp_rank),
        "B_select": lambda: (sc, case.pos, case.shard, case.tp_rank),
        "C_select": lambda: (sc, case.pos, case.shard, case.tp_rank),
        "K_A": lambda: (sc, case.pos, case.shard, case.tp_rank),
        "K_B": lambda: (cand(), case.shard),
        "K_C": lambda: (sc, st()),
        "K_S": lambda: (proj[2], ctx()),
        "A_front": lambda: (case.x, case.w, c, case.rope, case.pos, case.seq_end, case.lbt, case.shard, case.tp_rank),
        "C_front": lambda: (case.x, case.w, c, case.rope, case.pos, case.seq_end, case.lbt, case.shard, case.tp_rank),
    }
    for name in names:
        row = dict(piece=name, T=T, C=C, NL=NL, split=(T, C) not in S.SPLIT_OFF)
        beat(f"T={T} C={C} {name}")
        mem0 = device_memory(core)
        try:
            if name == "scores":
                t = time.time()
                ks = fns["K_S"](proj[2], ctx()).cpu()
                row["first_call_s"] = time.time() - t
                scd, qh, kh = sc.cpu(), proj[2].cpu(), ctx().cpu()
                d64 = torch.matmul(qh.double().reshape(1, T * 4, 128), kh.double().transpose(1, 2))
                ref = d64.view(1, T, 4, -1).clamp_min(0).sum(dim=2) / 128 ** 0.5   # fp64 (indexer_scores casts)
                del d64
                scale = ref.abs().amax(-1, keepdim=True).clamp_min(1e-30)
                for nm, v in (("ks", ks), ("sc", scd), ("bf16", Q.indexer_scores_bf16(qh[None], kh))):
                    row[f"{nm}_rel_err"] = float(((v.double() - ref).abs() / scale).max())
                row["ks_vs_sc_elems"] = int((ks.view(torch.int32) != scd.view(torch.int32)).sum())
                pos_h, sh_h = case.pos.cpu().view(1, T).long(), torch.zeros(1, dtype=torch.int64)
                ag4 = lambda t_: torch.cat([t_] * S.KV_SHARDS, 0)  # noqa: E731
                sel = [S.select_count(v, pos_h, sh_h, S._topk_stable_vi32, ag4) for v in (ks, scd)]
                row["ks_vs_sc_sel_rows"] = int((sel[0] != sel[1]).any(-1).sum())
                del ref, scale
            elif name in PROBES:
                a = args["C_front"]()
                t = time.time()
                pq, pctx, psc, pb = (o.cpu() for o in fns[name](*a))
                row["first_call_s"] = time.time() - t
                env[name] = dict(q_idx=pq, ctx=pctx, scores=psc, bias=pb)
                q = T // 8
                ref = a_ref()
                row["probe_vs_ref_rows"] = int((pb[:, :q] != ref[:, :q]).any(-1).sum())
                for nm, got, want in (("q_idx", pq, proj[2].cpu()), ("ctx", pctx, env["standalone_comp_ctx"]),
                                      ("scores", psc, sc.cpu())):
                    row[f"probe_{nm}_elems_differ"] = int((got != want).sum())
                    row[f"probe_{nm}_max_abs"] = float((got.float() - want.float()).abs().max())
                for nm in ("q", "gate", "comp", "k", "v"):  # the two served fronts' own outputs / writes
                    fa, fc = env.get(f"A_front_{nm}"), env.get(f"C_front_{nm}")
                    if fa is not None and fc is not None:
                        row[f"front_{nm}_elems_differ"] = int((fa != fc).sum())
                fc = env.get("C_front_groups")
                if fc is not None:
                    row["probe_vs_C_front_rows"] = int((pb[:, :q] != fc[:, :q]).any(-1).sum())
            elif name == "accuracy":
                t = time.time()
                row["acc"] = _accuracy(T, C, NL, case, w, env, a_ref(), {k: tuple(v.shape) for k, v in c.items()})
                row["first_call_s"] = time.time() - t
            elif name == "bitwise":
                t = time.time()
                a = fns["a_all"](sc, case.pos, case.shard).cpu()
                b = fns["c_emul"](sc, case.pos, case.shard).cpu()
                row["first_call_s"] = time.time() - t
                row["bias_equal"] = bool(torch.equal(a, b))
                row["rows_differ"] = int((a != b).any(-1).sum())
                row["selected_per_row"] = [int((a[0] == 0).sum(-1).min()), int((a[0] == 0).sum(-1).max())]
                fa, fc = env.get("A_front_groups"), env.get("C_front_groups")
                if fa is not None and fc is not None:
                    q = T // 8
                    row["front_rows_equal"] = bool(torch.equal(fa[:, :q], fc[:, :q]))
                    # where a difference comes from: each front against the selection on the standalone scores
                    # (a = b on every row above), its elements, and each front's first call against a later one
                    row["front_rows_differ"] = int((fa[:, :q] != fc[:, :q]).any(-1).sum())
                    row["front_elems_differ"] = int((fa[:, :q] != fc[:, :q]).sum())
                    row["A_front_vs_ref_rows"] = int((fa[:, :q] != a[:, :q]).any(-1).sum())
                    row["C_front_vs_ref_rows"] = int((fc[:, :q] != a[:, :q]).any(-1).sum())
                    for nm in ("A_front", "C_front"):
                        f2 = env.get(f"{nm}_groups2")
                        if f2 is not None:
                            row[f"{nm}_repeat_rows"] = int((f2[:, :q] != env[f"{nm}_groups"][:, :q]).any(-1).sum())
            else:
                if name in ("A_front", "C_front"):
                    S.PREFILL_SELECT = "rotational" if name == "A_front" else "fused"
                a = args[name]()
                t = time.time()
                out = fns[name](*a)
                rt.wait(out)
                row["first_call_s"] = time.time() - t
                if name in ("A_front", "C_front"):
                    env[f"{name}_groups"] = out[2].cpu()
                    env[f"{name}_q"], env[f"{name}_gate"] = out[0].cpu(), out[1].cpu()
                    for k_ in ("comp", "k", "v"):  # the pool blocks of the chunk's table (its writes land there)
                        env[f"{name}_{k_}"] = c[k_].cpu()[case.lbt.cpu().view(-1).long()]
                r = rt.device_bench(fns[name], *a, iters=iters, warm=3)
                if name in ("A_front", "C_front"):  # the same call after the timed ones (cache rewritten)
                    out2 = fns[name](*a)
                    rt.wait(out2)
                    env[f"{name}_groups2"] = out2[2].cpu()
                row.update(device_ms=r["total_median_ms"], p90_ms=r["p90_ms"], launches=len(r["neffs"]),
                           per_launch={k: v["median_ms"] for k, v in r["neffs"].items()})
                shutil.rmtree(r["prof_dir"], ignore_errors=True)
        except Exception as e:  # noqa: BLE001 - recorded; the next piece still runs
            row["error"] = f"{type(e).__name__}: {str(e)[:600]}"
            log(f"[{T}x{C} {name}] FAILED {row['error']}\n{traceback.format_exc()[-2000:]}")
        finally:
            S.PREFILL_SELECT = "fused"
        row.update(hbm_before=mem0, hbm_after=device_memory(core))
        yield row


def rank_main(rank: int, world: int, pack) -> None:
    a, hb_dir, out_path = pack
    beat = common.Beat(hb_dir, rank)
    beat("start")
    os.chdir(common.fresh_tmp(f"ncc_qsafront_r{rank}_"))
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    dev = rt.device(0)
    w = _weights()
    names = [p for p in a.pieces.split(",") if p]
    cs = [int(x) for x in a.cs.split(",") if x]
    ts = [int(x) for x in a.ts.split(",") if x]
    mine = [C for i, C in enumerate(cs) if i % world == rank]

    def log(msg):
        print(f"[rank {rank}] {msg}", flush=True)

    def put(row):
        row.update(kind="qsa_front_piece", impl="engine_ops", backend="device", core=core, layout="tp8_ks4_rank0",
                   env=common.env_meta(), kernels=kernel_sha())
        row.setdefault("device_ms", 0.0)
        common.write_row(Path(out_path), row)

    rt.backend()  # NKI cache keys cover helper modules before any kernel compiles
    for C in mine:
        NL = C // 16
        if a.self_test:
            beat(f"self-test NL={NL}")
            row = dict(piece="self_test", C=C, NL=NL, rows=list(S.FRONT_TEST_ROWS), hbm_before=device_memory(core))
            t = time.time()
            try:
                row["stats"] = S.front_self_test(dev, NL, compile_fn=rt.compile, log=log)
                row["self_test"] = "pass"
            except Exception as e:  # noqa: BLE001 - recorded (the timings below are then flagged)
                row["self_test"] = f"FAIL {type(e).__name__}: {str(e)[:1500]}"
                log(f"self-test NL={NL} FAILED\n{traceback.format_exc()[-3000:]}")
            row.update(seconds=time.time() - t, hbm_after=device_memory(core))
            put(row)
            beat(f"self-test NL={NL} {row['self_test'][:40]}")
        for T in ts:
            try:
                for row in run_shape(T, C, dev, w, names, a.iters, core, log, beat):
                    put(row)
                    beat(f"T={T} C={C} {row['piece']} {row.get('device_ms', 0):.3f} ms {row.get('error', '')[:60]}")
            except Exception as e:  # noqa: BLE001
                put(dict(piece="case", T=T, C=C, error=f"{type(e).__name__}: {str(e)[:600]}"))
                log(f"case {T}x{C} FAILED\n{traceback.format_exc()[-2000:]}")
    beat("finished")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", type=int, default=4, help="cores; the C buckets are spread over them")
    ap.add_argument("--pieces", default=",".join(PIECES))
    ap.add_argument("--ts", default=",".join(map(str, TS)))
    ap.add_argument("--cs", default=",".join(map(str, CS)))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--no-self-test", dest="self_test", action="store_false")
    ap.add_argument("--stall", type=float, default=900.0, help="seconds without a rank heartbeat before the group "
                    "is killed (j53's whole 45-piece run took 3 min)")
    a = ap.parse_args()
    if a.ranks not in (1, 2, 4, 8):  # the ranks share a runtime comm root: NRT loads only 1 / 2 / 4 / 8-core worlds
        ap.error(f"--ranks {a.ranks}: use 1, 2, 4 or 8 (j44: 3 ranks failed every load, 'Unsupported topology')")
    cores = common.job_cores(a.ranks)
    out = common.out_dir()
    print(json.dumps(dict(bench="qsa_front_2chip", cores=cores, args=vars(a), env=common.env_meta(),
                          kernels=kernel_sha())), flush=True)
    hb = Path(common.fresh_tmp("hb_qsafront_"))
    out_path = out / "qsa_front_parts.jsonl"
    rc = common.spawn_watched(rank_main, cores, (a, str(hb), str(out_path)), hb, a.stall, "qsa_front")
    if rc:
        common.write_row(out_path, dict(kind="group_exit", impl="engine_ops", args={}, device_ms=0.0,
                                        error=f"rank group exited {rc}" + (" (stall)" if rc == 124 else "")))
    if out_path.exists():  # summary table on stdout (the job log)
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            keep = {k: r.get(k) for k in ("piece", "T", "C", "device_ms", "per_launch", "self_test", "bias_equal",
                                          "rows_differ", "front_rows_equal", "front_rows_differ", "front_elems_differ",
                                          "A_front_vs_ref_rows", "C_front_vs_ref_rows", "A_front_repeat_rows",
                                          "C_front_repeat_rows", "ks_rel_err", "sc_rel_err", "bf16_rel_err",
                                          "ks_vs_sc_elems", "ks_vs_sc_sel_rows", "probe_vs_ref_rows",
                                          "probe_vs_C_front_rows", "probe_q_idx_elems_differ", "probe_ctx_elems_differ",
                                          "probe_scores_elems_differ", "front_q_elems_differ",
                                          "front_gate_elems_differ", "front_comp_elems_differ", "front_k_elems_differ",
                                          "front_v_elems_differ", "acc", "first_call_s", "seconds", "error",
                                          "stats") if k in r}
            print("ROW " + json.dumps(keep), flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
