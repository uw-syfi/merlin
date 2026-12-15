"""Plan 70 job 1: the chunk-major QSA prefill layer of PD_PREFILL_4C (one front and one back per layer over the step's
4 x 512-row windows) against Job D's served window front / back, on ONE chip: 4 ranks (attention TP4, kv_shards 2:
rank r = KV head r // 2, shard r % 2), real collectives (the "kv" rank pairs and the TP group, as the engine builds
them), synthetic BF16 layer weights, random pools. A --gpus 4 command job; system_profile timing only.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_chunk_pd [--ctx 131072,262144,65536]

Per rank, under the parent's progress watchdog (probe_2chip.common.spawn_watched; neuronx-cc activity is progress;
a stall of --stall-s stops the group; the ranks stop starting new phases --minutes after the spawn, so the summary
always runs inside the job):
0. self-test (on by default; neuron-safeguards item 1): `qsa_chunk_pd.front_pd_self_test` at T 2048 = 4 x 512 and
   NL 32,768 (the 262k bucket, the largest the run uses) on the rank's shard: K_SW = K_S per window and the host's
   fp32 scores, K_B2 = the padded K_B and the host count, K_C2 act = K_C, bit for bit on adversarial ties. A failure
   on any rank drops the chunk front everywhere and the job exits non-zero. The chunk back proxy runs today's union
   kernels at a new row count (2080): its device check is arm (c)'s bitwise comparison with the served back.
Pass 1 over the context buckets C (in --ctx order, the GO contexts first; NL = C / 8 local groups): (a), (b), (c),
(e); pass 2: (d) and the q_idx / rank-pair probe of (b) (diagnostics, after every GO context's arms):
 (a) control: F0 = program.py's served window front (4 x `qsa_sharded.prefill_front(defer_kv=True)` with select
     "nki_pf", `write_kv`, the cats: Job D's kv_once front), B0 = the served window back (4 x `prefill_back`
     attn_impl "union_pd" in one region at 64k / 131k; at 262k plan 60's split back: per window `prefill_back_h0` and
     `prefill_back_h1`, a region each, 8 launches).
 (b) F2 = `qsa_chunk_pd.prefill_front_chunk` (plan 53's packed front on Job D's front: kv_once, K_A' by `pf_route`;
     K_SW, K_A' once, ag kv, K_B2, ag_tp, K_C2 act). Bitwise against F0 on q, gate, valid, the group bias and the
     pools (every block but NULL) on two layouts: "chunk" (one request's 4 consecutive windows, groups straddling
     every window boundary) and "segments" (4 requests); and on q_idx at --probe-ctx (regions F0q / F2q returning
     q_idx and the scores, whose per-rank digests also show whether the two ranks of a shard (0 / 2, 1 / 3) compute
     the same indexer scores: plan 53's open j203 item, which K_A''s row-to-head assignment could expose).
 (c) B1 = the chunk back proxy: ONE union kernel set over the 4 windows' rows as one 2080-row call (`prefill_back`
     union_pd at 64k / 131k; `prefill_back_h0` / `_h1` at 262k: 2 launches). The windows are laid out 520 rows apart
     (8 gap rows each: zero q, gate, a group bias of GROUP_BIAS everywhere), so each window starts on a 10-row tile
     boundary and every tile's rows, union and trips are the window back's (a literal 2048-row call would shift the
     tiles of windows 1-3 by 2 / 4 / 6 rows and change their unions); positions run consecutively over the 2080
     rows, so B0's window w sits at P + 520 w. Group biases: `fitted_selection` per window (j94's fitted unions).
     Bitwise against B0: the output rows of every window (ay), and at --dump-ctx per row the union kernels' o / m / l
     and the cross-shard merged attention before gate / o_proj (regions B0d / B1d: glue + prep + plan + attention +
     `union_merge` per window / once, outputs returned; at 262k the h0 regions' half-0 partials and B0h1a / B1h1a,
     `prefill_back_h1` without gate / o_proj). An output difference with the attention bitwise is o_proj's GEMM at
     M 2080 vs 4 x 512 (plan 70's named exception; flagged, not failed).
 (d) at --pieces-ctx: B1's attention alone on B1's operands (glue + prep + plan region `ops`): "pe" (served),
     "nodma" (compute only) and "gather" (K / V DMA only); S2's headroom = nodma - gather.
 (e) at --rep-ctx: --reps runs of F0, F2, B0, B1 (and B0d / B1d where built) on identical inputs (pools restored
     before each front), each output's sha256 per rank per run (the dumps: o / m / l on the NTP tile rows only, the
     sink rows hold garbage); B0's region holds 4 same-shape union kernel sets (plan 62's nondeterminism suspect),
     B1's one.
Timing: `rt.device_bench` (NRT system_profile, launch-order attribution; F0 / F2 in one call, B0 / B1 in another;
an arm's launches summed), ms per QSA layer; per arm also the median span (first launch start -> last launch end) and
gap (span - the arm's device time: the device idle between its launches, e.g. plan 60's 8-region 262k back).

Job 2 (`--pass1 fpieces,back --pass2 '' --fpieces-ctx 262144,131072 --back-ctx 262144`): the fronts cut into one
region per kernel / collective (`front_pieces`): F0p = proj (the 4 windows' projections + one k / v write), then per
window ks (gather + K_S), ka (K_A'), ag, kb (the padded K_B x 2), st (ag_tp + K_C's st), kc (K_C), then cat; F2p =
proj, ksw (the gathers + K_SW), ka, ag, kb2 (K_B2), st (materialised ag_tp + lean st), kc2 (K_C2 act). F2p's group
bias is checked against F0p's bit for bit; the summary's `fpieces` table gives each piece's ms (summed over F0's
windows), F0 - F2 per kernel, and the back arms' gaps.

Per rank -> rank<r>.json; the parent -> summary.json: per C the arms' ms, F0 - F2, B0 - B1, their sum, nodma - gather,
the bitwise and repeatability tables, and plan 70's frozen predictions, kill lines and GO line. Exit 1 on a self-test
failure, a bitwise mismatch, a rank failure or a missing GO context; the perf verdicts are in the summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
import traceback
from pathlib import Path

from .probe_2chip.common import env_meta, fresh_tmp, job_cores, main_guard, out_dir, spawn_watched

T_ROWS, WINDOW, GAP, TR = 2048, 512, 8, 10   # step rows per chip, window rows, gap rows per window, rows per tile
NREQ = 4
HL, D = 6, 256                               # Q heads per rank (TP4), head dim
STEP = 13                                    # QSA layers per step (12 + MTP), plan 70
# plan 70's frozen predictions and lines (ms per QSA layer; job 1)
PRED = {65536: dict(front=(2.3, 2.6), back=(1.8, 2.0)), 131072: dict(front=(3.0, 3.4), back=(1.8, 2.0)),
        262144: dict(front=(3.9, 4.4), back=(3.0, 3.2))}
PRED_D = (1.9, 2.3)          # nodma - gather at the chunk level
KILL_FRONT, KILL_BACK, STOP_SUM, KILL_D = 1.0, 0.8, 2.5, 0.8   # at 131k (KILL_D: any context run)
GO = {131072: 4.0, 262144: 5.5}


# ------------------------------------------------------------------------------------------- inputs (host)
def front_layout(name: str, C: int, T: int = T_ROWS, Tw: int = WINDOW):
    """-> (positions [T] int64, seq_end [W] int64, request of each window), as engine._window_inputs builds them
    (window w = rows [w Tw, (w + 1) Tw)). "chunk": one request's W consecutive windows (start % 4 == 2: a group
    straddles every window boundary), layout (i); "segments": W requests near the bucket top, layout (ii)."""
    import torch

    W = T // Tw
    pos, se, req = [], [], []
    for w in range(W):
        if name == "chunk":
            start = C - T - 2 + w * Tw
            r = 0
        elif name == "segments":
            start = C - 3 - 61 * w - Tw
            r = w
        else:
            raise ValueError(name)
        pos.append(torch.arange(start, start + Tw))
        se.append(start + Tw)
        req.append(r)
    return torch.cat(pos).long(), torch.tensor(se).long(), req


def chunk_rows(W: int = T_ROWS // WINDOW, Tw: int = WINDOW, gap: int = GAP):
    """The real rows of the aligned chunk (window w's row i at w (Tw + gap) + i) -> int64 [W Tw]."""
    import torch

    return torch.cat([torch.arange(w * (Tw + gap), w * (Tw + gap) + Tw) for w in range(W)])


def to_chunk(t_w, gap: int, fill):
    """[W, Tw, ...] -> [W (Tw + gap), ...]: each window followed by `gap` rows of `fill`."""
    import torch

    W, Tw = t_w.shape[:2]
    pad = torch.full((W, gap) + tuple(t_w.shape[2:]), fill, dtype=t_w.dtype)
    return torch.cat([t_w, pad], 1).reshape((W * (Tw + gap),) + tuple(t_w.shape[2:]))


def back_inputs(C: int, shard: int, rank: int, W: int = T_ROWS // WINDOW, Tw: int = WINDOW, gap: int = GAP,
                shards: int = 2, hl: int = HL, d: int = D) -> dict:
    """Host inputs of the back arms on one request's W windows (layout (i)), aligned (`chunk_rows`): positions
    P + arange(W (Tw + gap)) over the chunk, window w at P + w (Tw + gap); per window the group bias of
    `fitted_selection` (j94's per-tile union fit, seeded by window, the same on both KV heads of a shard), random q /
    gate (seeded by rank); the chunk's q / gate (zero gap rows) and bias (GROUP_BIAS gap rows)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    NL = C // (Q.RATIO * shards)
    Tc = W * (Tw + gap)
    P = C - Tc - 3
    pos_c = torch.arange(P, P + Tc, dtype=torch.int64)
    pos_w = pos_c[chunk_rows(W, Tw, gap)].view(W, Tw)
    sh = torch.tensor([shard], dtype=torch.int64)
    gb_w = torch.stack([UP.group_bias_ks(UP.fitted_selection(Tw, int(pos_w[w, -1]) + 1, shard, shards, NL,
                                                             seed=11 + 101 * w), pos_w[w:w + 1], sh, shards)
                        for w in range(W)])                                           # [W, Tw, NL] bf16
    g = torch.Generator().manual_seed(7000 + rank)
    q_w = (torch.randn(W, Tw, hl, d, generator=g) * 2.0).to(torch.bfloat16)
    gate_w = torch.randn(W, Tw, hl, d, generator=g).to(torch.bfloat16)
    return dict(pos_w=pos_w, pos_c=pos_c, gb_w=gb_w, gb_c=to_chunk(gb_w, gap, S.GROUP_BIAS), q_w=q_w,
                q_c=to_chunk(q_w, gap, 0.0), gate_w=gate_w, gate_c=to_chunk(gate_w, gap, 0.0), NL=NL)


# ------------------------------------------------------------------------------------------- arms (traced)
def front_window(x, w, c, rope, pos, se, bt, shard, tpr, *, S, ag, ag_tp, window: int, select: str = "nki_pf"):
    """F0: program.py's window front as Job D serves it (qsa_front "kv_once", qsa_select "nki_pf", scores "torch")."""
    import torch

    W = x.shape[0] // window
    rows = [slice(i * window, (i + 1) * window) for i in range(W)]
    outs = [S.prefill_front(x[rs], w, c, rope, pos[rs], se[i:i + 1], bt[i], shard, ag=ag, select_impl=select,
                            scores_impl="torch", tp_rank=tpr, ag_tp=ag_tp, defer_kv=True) for i, rs in enumerate(rows)]
    S.write_kv(c, [o[4] for o in outs])
    return tuple(torch.cat([o[k] for o in outs], 0 if k < 2 else 1) for k in range(4))


def front_window_probe(x, w, c, rope, pos, se, bt, shard, tpr, *, S, Q, ag, ag_tp, window: int,
                       select: str = "nki_pf"):
    """F0q: F0's fused branch inlined (`prefill_front`'s sparse path), also returning q_idx [T, 4, 128] and the
    scores [1, T, NL] -> (q, gate, groups, valid, q_idx, scores)."""
    import torch

    W = x.shape[0] // window
    qs, gs, grs, qis, scs, kvs = [], [], [], [], [], []
    for i in range(W):
        rs = slice(i * window, (i + 1) * window)
        pw = pos[rs]
        p, lbt, s1 = pw.view(1, window), bt[i].view(1, -1), se[i:i + 1]
        q, gate, q_idx, kv = S._project_write(x[rs], w, c, rope, pw, p, lbt, shard, p < s1.view(1, 1),
                                              p[:, 0] // Q.RATIO, window // Q.RATIO + 1, s1.view(1), defer_kv=True)
        ctx = Q.gather_context(c["comp"], lbt)
        sc = S.front_scores_nki(q_idx, ctx)
        grs.append(S.select_fused(sc, p, shard, tpr, ag, ag_tp, S.pf_route(S.SELECT_LOCAL[select], ctx.shape[-2])))
        qs.append(q)
        gs.append(gate)
        qis.append(q_idx)
        scs.append(sc)
        kvs.append(kv)
    S.write_kv(c, kvs)
    valid = S._dummy_selection(1, x.shape[0], x.device)[1]
    return torch.cat(qs, 0), torch.cat(gs, 0), torch.cat(grs, 1), valid, torch.cat(qis, 0), torch.cat(scs, 1)


def front_chunk(x, w, c, rope, pos, se, bt, shard, tpr, *, CK, ag, ag_tp, window: int, select: str = "nki_pf",
                probe: bool = False):
    """F2 (probe: F2q, + q_idx and the scores)."""
    return CK.prefill_front_chunk(x, w, c, rope, pos, se, bt, shard, ag=ag, ag_tp=ag_tp, tp_rank=tpr, window=window,
                                  select_impl=select, kv_once=True, with_qidx=probe, with_scores=probe)


def back_window(q_w, gate_w, gb_w, k, v, pos_w, bt, shard, o_w, *, S, ag, rs):
    """B0 (one-pass buckets): program.py's window back, 4 x `prefill_back` (attn_impl "union_pd") and the cat."""
    import torch

    c = {"k": k, "v": v}
    return torch.cat([S.prefill_back(q_w[i], gate_w[i], gb_w[i:i + 1], None, c, pos_w[i], bt, shard, o_w, ag=ag,
                                     rs=rs, attn_impl="union_pd") for i in range(q_w.shape[0])], 0)


def back_chunk(q_c, gate_c, gb_c, k, v, pos_c, bt, shard, o_w, *, S, ag, rs):
    """B1 (one-pass buckets): one `prefill_back` over the aligned chunk's rows."""
    return S.prefill_back(q_c, gate_c, gb_c[None], None, {"k": k, "v": v}, pos_c, bt, shard, o_w, ag=ag, rs=rs,
                          attn_impl="union_pd")


def back_h0(q, gb, k, v, pos, bt, shard, *, S, ag):
    """The split back's first region (plan 60) on one window's (B0) or the chunk's (B1) rows."""
    return S.prefill_back_h0(q, gb[None], {"k": k, "v": v}, pos, bt, shard, ag=ag)


def back_h1(q12, o0, m0, l0, gate, gb, k, v, pos, bt, shard, o_w, *, S, ag, rs):
    """The split back's second region."""
    return S.prefill_back_h1(q12, o0, m0, l0, gate, gb[None], {"k": k, "v": v}, pos, bt, shard, o_w, ag=ag, rs=rs)


def kernel_outputs(q, gb, k, v, pos, bt, shard, *, S, ag):
    """One union kernel set as `attention_union_pd` launches it (operands at the prep's width, the q gather, the
    engine's KT / variant / oob) -> the attention's padded o, m, l."""
    T = q.shape[0]
    p = pos.view(1, T)
    g, lbt = S._union_operands(gb[None], bt.view(1, -1), p, shard)
    return S._UPD.union_kernel_outputs(S._gather_q(q, ag), k, v, lbt, p, g, shard, S.KV_SHARDS, S.UNION_PD_KT,
                                       variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB)


def _with_attn(o, m, l, q, S, ag, rs):
    """(o, m, l) + the cross-shard merged attention [Tq, hl, D] (`union_merge` as `attention_union_pd` runs it): the
    back's output before gate / o_proj."""
    return o, m, l, S._UPD.union_merge(o, m, l, q.shape[0], ag, rs, q.dtype).view(q.shape)


def dump_window(q_w, gb_w, k, v, pos_w, bt, shard, *, S, ag, rs):
    """B0d: the window back's 4 kernel sets in one region -> (o, m, l, attn) per window, flattened."""
    return tuple(t for i in range(q_w.shape[0])
                 for t in _with_attn(*kernel_outputs(q_w[i], gb_w[i], k, v, pos_w[i], bt, shard, S=S, ag=ag), q_w[i],
                                     S, ag, rs))


def dump_chunk(q_c, gb_c, k, v, pos_c, bt, shard, *, S, ag, rs):
    """B1d: the chunk's one kernel set -> (o, m, l, attn)."""
    return _with_attn(*kernel_outputs(q_c, gb_c, k, v, pos_c, bt, shard, S=S, ag=ag), q_c, S, ag, rs)


def back_h1_attn(q12, o0, m0, l0, gb, k, v, pos, bt, shard, *, S, ag, rs):
    """The split back's second region (`prefill_back_h1`) up to the cross-shard merge: the attention [Tq, 12 / 2, D]
    before gate / o_proj (B0h1a / B1h1a: the 262k bucket's pre-o_proj check)."""
    Tq = q12.shape[0]
    p = pos.view(1, Tq)
    g, lbt = S._union_operands(gb[None], bt.view(1, -1), p, shard)
    o, m, l = S._UPD.union_half1_merged(q12, k, v, lbt, p, g, shard, o0, m0, l0, S.KV_SHARDS, S.UNION_PD_KT,
                                        variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB)
    return S._UPD.union_merge(o, m, l, Tq, ag, rs, q12.dtype)


def union_ops(q_c, gb_c, pos_c, bt, shard, *, S, ag):
    """(d): B1's glue + prep + plan -> the attention's operands (qx, recG, metaF, Vf, n_iter)."""
    UP = S._UPD
    T = q_c.shape[0]
    p = pos_c.view(1, T)
    g, lbt = S._union_operands(gb_c[None], bt.view(1, -1), p, shard)
    K = UP.union_kernels()
    gbx, lb, qx, pbase = UP.union_glue(S._gather_q(q_c, ag), lbt, p, g, shard, S.KV_SHARDS)
    rec, ucnt = K["qsa_union_prep_pd"](gbx, lb)
    recG, metaF, Vf, n_iter = K["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(S.KV_SHARDS, S.UNION_PD_KT,
                                                                                   q_c.device))
    return qx, recG, metaF, Vf, n_iter


def union_attn(qx, k, v, recG, metaF, Vf, n_iter, *, S, variant: str):
    """(d): the union attention alone in `variant` ("pe" served, "nodma" compute only, "gather" DMA only)."""
    UP = S._UPD
    return UP.union_kernels()["qsa_union_attn_pd"](qx, k, v, recG, metaF, Vf, n_iter,
                                                   UP.variant_arg(variant, qx.device, S.UNION_PD_OOB))


# ------------------------------------------------------------------------------------------- front pieces (job 2)
# Job 2 (--pass1 fpieces): F0 and F2 cut into one region per kernel (and per collective), so the system profile
# times each launch: which piece makes the 262k front saving 2.1 ms (j265) against 3.9-4.4 predicted.
# F0p (the served window front's pieces): proj, then per window ks, ka, ag, kb, st, kc, then cat;
# F2p (the chunk front's): proj, ksw, ka, ag, kb2, st, kc2.
def piece_proj(x, w, c, rope, pos, se, bt, shard, *, S, window: int):
    """Both fronts' projection: per window `prefill_front_proj(defer_kv=True)` in order, then one `write_kv` ->
    (q_idx [W, Tw, 4, 128], q, gate)."""
    import torch

    W = x.shape[0] // window
    qs, gs, qis, kvs = [], [], [], []
    for i in range(W):
        rs = slice(i * window, (i + 1) * window)
        q, gate, q_idx, kv = S.prefill_front_proj(x[rs], w, c, rope, pos[rs], se[i:i + 1], bt[i], shard,
                                                  defer_kv=True)
        qs.append(q), gs.append(gate), qis.append(q_idx), kvs.append(kv)
    S.write_kv(c, kvs)
    return torch.stack(qis), torch.cat(qs, 0), torch.cat(gs, 0)


def piece_ks(q_idx, c, bt, *, S):
    """F0: one window's compressed-key gather and K_S -> scores [1, Tw, NL] fp32."""
    return S.prefill_front_scores(q_idx, c, bt)


def piece_ksw(q_idx_w, c, bt, *, S, Q, CK):
    """F2: the windows' compressed-key gathers and K_SW -> scores [1, T, NL] fp32."""
    import torch

    W = q_idx_w.shape[0]
    ctx = torch.cat([Q.gather_context(c["comp"], bt[i].view(1, -1)) for i in range(W)], 0)
    return CK.front_scores_win_nki(q_idx_w.reshape((-1,) + tuple(q_idx_w.shape[2:])), ctx)


def piece_ka(scores, pos, shard, tpr, *, S, select: str = "nki_pf"):
    """K_A' (the served select's kernel by `pf_route`) on the rows of `scores` -> cand [2, Tq / 2, 512]."""
    _, Tq, NL = scores.shape
    nvl, s8 = S.front_aux(pos.view(1, Tq), shard, NL)
    return S.local_topk512_nki(scores, nvl, s8, tpr, kernel=S.pf_route(S.SELECT_LOCAL[select], NL))


def piece_ag(cand, *, S, ag):
    """The "kv" all-gather of the candidates -> cand_all [2 T, 512]."""
    return ag(cand).reshape(S.KV_SHARDS * 2 * cand.shape[1], S.K_SEL)


def piece_kb(ca, shard, *, S):
    """F0: the served count (`count_stats_nki`: kv_shards 2 pads to 4 slots, K_B twice)."""
    return S.count_stats_nki(ca, shard)


def piece_kb2(ca, shard, *, CK):
    """F2: K_B2, the native kv_shards 2 count (one launch)."""
    return CK.count_stats_ks2_native(ca, shard)


def piece_st(stats_q, scores, pos, shard, *, S, ag_tp):
    """F0: the TP all-gather of the count rows and K_C's st (`_fused_parts`)."""
    import torch

    T, NL = scores.shape[1], scores.shape[-1]
    p = pos.view(1, T)
    nvl, s8 = S.front_aux(p, shard, NL)
    stats = ag_tp(stats_q).reshape(T, 8)
    og = S.open_group_local(p, shard).reshape(T, 1)
    z = torch.zeros_like(nvl)
    return torch.cat([stats[:, 0:2], S._quota_column(stats, shard), og, nvl, s8, z, z], dim=-1)


def piece_st2(stats_q, scores, pos, shard, *, S, CK, ag_tp):
    """F2: the TP all-gather (materialised) and K_C2's st (`select_chunk`)."""
    T, NL = scores.shape[1], scores.shape[-1]
    p = pos.view(1, T)
    nvl, s8 = S.front_aux(p, shard, NL)
    return CK.lean_stats(CK._gathered_stats(stats_q, ag_tp, T), p, shard, nvl, s8)


def piece_kc(scores, st, *, S):
    """F0: K_C -> the group bias [1, Tw, NL] bf16."""
    return S.group_bias_scores_nki(scores, st)


def piece_kc2(scores, st, *, CK):
    """F2: K_C2 act -> the group bias [1, T, NL] bf16."""
    return CK.group_bias_lean(scores, st)


def piece_cat(g0, g1, g2, g3):
    """F0: the windows' group biases -> [1, T, NL]."""
    import torch

    return torch.cat([g0, g1, g2, g3], 1)


F0P = ("ks", "ka", "ag", "kb", "st", "kc")   # F0's per-window pieces, in launch order
F2P = ("ksw", "ka", "ag", "kb2", "st", "kc2")


def piece_names(arm: str, W: int) -> list:
    """The launch names of a pieces arm, in launch order."""
    if arm == "F0p":
        return ["proj"] + [p for _ in range(W) for p in F0P] + ["cat"]
    return ["proj"] + list(F2P)


def front_pieces(fn: dict, arm: str, x, w, c, rope, pos, se, bt, shard, tpr, window: int):
    """Run a pieces arm through `fn` {piece: callable} (compiled regions on the device, the traced functions on CPU)
    -> the group bias [1, T, NL] (its last launch's output)."""
    q_idx_w = fn["proj"](x, w, c, rope, pos, se, bt, shard)[0]
    if arm == "F2p":
        sc = fn["ksw"](q_idx_w, c, bt)
        ca = fn["ag2"](fn["ka2"](sc, pos, shard, tpr))
        return fn["kc2"](sc, fn["st2"](fn["kb2"](ca, shard), sc, pos, shard))
    gbs = []
    for i in range(q_idx_w.shape[0]):
        rs = slice(i * window, (i + 1) * window)
        sc = fn["ks"](q_idx_w[i], c, bt[i])
        ca = fn["ag"](fn["ka"](sc, pos[rs], shard, tpr))
        gbs.append(fn["kc"](sc, fn["st"](fn["kb"](ca, shard), sc, pos[rs], shard)))
    return fn["cat"](*gbs)


def piece_fns(S, Q, CK, ag, ag_tp, window: int) -> dict:
    """{piece: traced function} of `front_pieces` (one def per region: the device compiles each)."""

    def proj(x, w, c, rope, pos, se, bt, shard):
        return piece_proj(x, w, c, rope, pos, se, bt, shard, S=S, window=window)

    def ks(q_idx, c, bt):
        return piece_ks(q_idx, c, bt, S=S)

    def ksw(q_idx_w, c, bt):
        return piece_ksw(q_idx_w, c, bt, S=S, Q=Q, CK=CK)

    def ka(scores, pos, shard, tpr):
        return piece_ka(scores, pos, shard, tpr, S=S)

    def ka2(scores, pos, shard, tpr):
        return piece_ka(scores, pos, shard, tpr, S=S)

    def ag_(cand):
        return piece_ag(cand, S=S, ag=ag)

    def ag2(cand):
        return piece_ag(cand, S=S, ag=ag)

    def kb(ca, shard):
        return piece_kb(ca, shard, S=S)

    def kb2(ca, shard):
        return piece_kb2(ca, shard, CK=CK)

    def st(stats_q, scores, pos, shard):
        return piece_st(stats_q, scores, pos, shard, S=S, ag_tp=ag_tp)

    def st2(stats_q, scores, pos, shard):
        return piece_st2(stats_q, scores, pos, shard, S=S, CK=CK, ag_tp=ag_tp)

    def kc(scores, st_):
        return piece_kc(scores, st_, S=S)

    def kc2(scores, st_):
        return piece_kc2(scores, st_, CK=CK)

    def cat(g0, g1, g2, g3):
        return piece_cat(g0, g1, g2, g3)

    return dict(proj=proj, ks=ks, ksw=ksw, ka=ka, ka2=ka2, ag=ag_, ag2=ag2, kb=kb, kb2=kb2, st=st, st2=st2, kc=kc,
                kc2=kc2, cat=cat)


# ------------------------------------------------------------------------------------------- comparisons (host)
def digest(t) -> str:
    """sha256 (24 hex) of a host tensor's bytes (bf16 as int16; plan 62's `digest`)."""
    import torch

    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    elif t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:24]


def ndiff(got, want) -> int:
    """Entries whose bits differ (-1: shapes differ)."""
    import torch

    if tuple(got.shape) != tuple(want.shape):
        return -1
    if got.dtype == torch.float32:
        return int((got.view(torch.int32) != want.view(torch.int32)).sum())
    if got.dtype == torch.bfloat16:
        return int((got.view(torch.int16) != want.view(torch.int16)).sum())
    return int((got != want).sum())


def row_views(o, m, l):
    """The attention's padded o [N, 120 * 256], m, l [N, 120] -> per row [10 N, 12, 256], [10 N, 12], [10 N, 12]."""
    return o.reshape(-1, 12, D), m.reshape(-1, 12), l.reshape(-1, 12)


def compare_rows(dw: list, dc, Tw: int = WINDOW, gap: int = GAP) -> dict:
    """Per row o / m / l of the window sets dw [(o, m, l) per window] vs the chunk set dc (o, m, l), on every real
    row (window w's row i = chunk row w (Tw + gap) + i) -> {w<i>: {o, m, l: rows whose bits differ, first: the first
    such row, tiles: its window-local tile ids (<= 8)}}, "rows_differ": the total."""
    import torch

    oc, mc, lc = row_views(*dc)
    out, tot = {}, 0
    for w, (o, m, l) in enumerate(dw):
        ow, mw, lw = row_views(o, m, l)
        r0 = w * (Tw + gap)
        bad = {}
        anyb = torch.zeros(Tw, dtype=torch.bool)
        for name, a, b in (("o", ow[:Tw], oc[r0:r0 + Tw]), ("m", mw[:Tw], mc[r0:r0 + Tw]),
                           ("l", lw[:Tw], lc[r0:r0 + Tw])):
            d = (a.view(torch.int32) != b.view(torch.int32)).reshape(Tw, -1).any(-1)
            bad[name] = int(d.sum())
            anyb |= d
        idx = anyb.nonzero().flatten()
        bad["first"] = int(idx[0]) if idx.numel() else None
        bad["tiles"] = sorted({int(i) // TR for i in idx.tolist()})[:8]
        tot += int(anyb.sum())
        out[f"w{w}"] = bad
    out["rows_differ"] = tot
    return out


def compare_ay(ay_w, ay_c, W: int, Tw: int = WINDOW, gap: int = GAP) -> dict:
    """B0's output rows [W Tw, H] vs B1's [W (Tw + gap), H] on the real rows -> {w<i>: entries differing}, total."""
    real = chunk_rows(W, Tw, gap)
    b = ay_c[real]
    out = {f"w{w}": ndiff(ay_w[w * Tw:(w + 1) * Tw], b[w * Tw:(w + 1) * Tw]) for w in range(W)}
    out["total"] = sum(v for v in out.values() if v > 0) if all(v >= 0 for v in out.values()) else -1
    return out


def dump_views(o, m, l, T: int, NL: int) -> dict:
    """(e)'s hashed parts of one kernel set's outputs: o / m / l on the NTP tile rows (the sink rows past them hold
    garbage; plan 62's `stage_views`)."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    NTP = UP.prep_geometry(T, NL)[1]
    return dict(o=o[:NTP], m=m[:NTP], l=l[:NTP])


# ------------------------------------------------------------------------------------------- rank
def rank_weights(rank: int, tp: int):
    """Rank `rank`'s QSA weights (tp) of a synthetic layer."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import synth
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    ck = synth.SyntheticCheckpoint()
    p = "model.language_model.layers.3.self_attn"
    w = {n: ck.get(f"{p}.{n}.weight", torch.bfloat16) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm",
                                                                 "k_norm")}
    w["idx_qk"] = ck.get(f"{p}.indexer.index_qk_proj.weight", torch.bfloat16)
    w["idx_q_ln"] = ck.get(f"{p}.indexer.q_layernorm.weight", torch.bfloat16)
    w["idx_k_ln"] = ck.get(f"{p}.indexer.k_layernorm.weight", torch.bfloat16)
    return Q.shard_qsa_weights(w, rank, tp)


def host_pools(C: int, shard: int, rank: int):
    """Per rank pools of NREQ requests' C-token contexts (+ the NULL block 0): comp / raw by shard (the indexer is
    replicated over the KV heads), k / v by rank; block tables [NREQ, LB] (disjoint, the same on every rank)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    LB = C // S.TOK_PER_SB
    nb = NREQ * LB + 1
    gs, gr = torch.Generator().manual_seed(1000 + shard), torch.Generator().manual_seed(2000 + rank)
    c = Q.new_cache(nb, 1)
    for k, g, sc in (("comp", gs, 1.0), ("raw", gs, 1.0), ("k", gr, 0.5), ("v", gr, 1.0)):
        c[k].copy_((torch.randn(c[k].shape, generator=g) * sc).to(torch.bfloat16))
    tables = (torch.randperm(NREQ * LB, generator=torch.Generator().manual_seed(7)) + 1).view(NREQ, LB).to(torch.int32)
    return c, tables


class Rank:
    def __init__(self, rank, world, a):
        import torch.distributed as dist

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import make_kv_groups
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        self.rank, self.world, self.a = rank, world, a
        self.S = S
        S.configure(2)  # PD_PREFILL_4C: kv_shards 2, no sink block
        self.shard, self.tp_rank = rank % 2, rank
        self.dev = rt.device(0)
        prog.set_groups(dist.group.WORLD, dist.group.WORLD, make_kv_groups(world, 2, rank))
        self.ag, self.ag_tp, self.rs, self.compile = prog._ag_kv, prog._ag_tp, prog._rs_kv, rt.compile
        self.hbm = None
        self.t0 = time.time()
        self.row = dict(rank=rank, shard=self.shard, core=a.cores[rank], hbm={}, neffs={}, errors=[], skipped=[])

    def barrier(self):
        from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier

        barrier()

    def wait(self, out):
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        rt.wait(out)

    def agree(self, ok: bool) -> bool:
        """True iff every rank says ok (the ranks run the same launches: the collectives)."""
        import torch
        import torch.distributed as dist

        f = torch.tensor([float(not ok)])
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        return not f.item()

    def go(self, phase: str, need_s: float) -> bool:
        """Start `phase` only if every rank has need_s seconds left before --minutes."""
        left = self.a.minutes * 60 - (time.time() - self.t0)
        ok = self.agree(left > need_s)
        if not ok:
            self.row["skipped"].append(f"{phase} ({left:.0f} s left < {need_s:.0f})")
            print(f"[r{self.rank}] SKIP {phase}: {left:.0f} s left", flush=True)
        return ok

    def hbm_mark(self, key):
        if self.hbm is not None:
            pk, tot, pt, _ = self.hbm.take()
            self.row["hbm"][key] = dict(peak_gb=round(pk / 1e9, 3), now_gb=round(tot / 1e9, 3),
                                        tensors_peak_gb=round(pt / 1e9, 3))

    def try_first(self, key, fn, *args):
        """The region's first call (compile + run), the ranks agreeing on failure (a region that fails anywhere is
        dropped everywhere) -> the outputs, or None."""
        out, err = None, None
        t0 = time.time()
        try:
            out = fn(*args)
            self.wait(out)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:1500]}"
            self.row["errors"].append(f"{key}: {err}")
            traceback.print_exc()
        self.row["neffs"][key] = round(time.time() - t0, 1)
        if not self.agree(err is None):
            self.row.setdefault("dropped", {})[key] = err or "failed on another rank"
            print(f"[r{self.rank}] DROPPED {key}: {err or 'failed on another rank'}", flush=True)
            return None
        return out

    def bench(self, key, arms: dict):
        """Device time per arm: arms {name: (fn, launches)}, fn() issues the arm's launches and returns its LAST
        launch's outputs first; one call = every arm in order, a barrier first. -> {name: {median_ms (the sum of the
        arm's launch medians), launches: [...]}}."""
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        names = list(arms)

        def call():
            self.barrier()
            outs = [arms[n][0]() for n in names]
            return outs[::-1]  # rt.wait syncs on the first tensor: the last launch's (in-order execution)

        res, err = None, None
        try:
            r = rt.device_bench(call, iters=self.a.iters, warm=self.a.warm, prof_dir=fresh_tmp(f"nprof_r{self.rank}_"))
            n_l = sum(arms[n][1] for n in names)
            if len(r["neffs"]) != n_l:
                raise RuntimeError(f"{len(r['neffs'])} launches per call, expected {n_l}")
            res, i = {}, 0
            for n in names:
                ls = [r["neffs"][f"launch{i + j}"] for j in range(arms[n][1])]
                i += arms[n][1]
                res[n] = dict(median_ms=sum(x["median_ms"] for x in ls), min_ms=sum(x["min_ms"] for x in ls),
                              p90_ms=sum(x["p90_ms"] for x in ls), launches=[round(x["median_ms"], 4) for x in ls],
                              mode="device")
            try:  # per arm and call: first launch start -> last launch end (span), minus the launches (gap)
                ex = rt.device_executions(Path(r["prof_dir"]) / "trace.json")
                for n, v in arm_spans(ex, [arms[m][1] for m in names], self.a.iters).items():
                    res[names[n]].update(v)
            except Exception as e:  # noqa: BLE001
                self.row["errors"].append(f"spans {key}: {type(e).__name__}: {str(e)[:200]}")
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:500]}"
            self.row["errors"].append(f"device_bench {key}: {err}")
        if not self.agree(res is not None):  # host wall per arm, each synced (flagged "wall")
            t = []
            for _ in range(self.a.iters):
                self.barrier()
                ts = []
                for n in names:
                    t0 = time.perf_counter()
                    rt.wait(arms[n][0]())
                    ts.append((time.perf_counter() - t0) * 1e3)
                t.append(ts)
            res = {n: dict(median_ms=statistics.median(x[i] for x in t), min_ms=min(x[i] for x in t),
                           p90_ms=sorted(x[i] for x in t)[int(0.9 * (len(t) - 1))], mode="wall")
                   for i, n in enumerate(names)}
        self.row.setdefault("timing", {})[key] = res
        print(f"[r{self.rank}] TIMING {key}: " + ", ".join(f"{n} {v['median_ms']:.3f}" for n, v in res.items()),
              flush=True)
        return res


def arm_spans(ex: list, launches: list, iters: int) -> dict:
    """`rt.device_executions` rows [(start_ns, device_ms, model)] of `iters` calls, each the arms' launches in order
    (launches[a] per arm a) -> {a: {span_ms: median over calls of (last launch's end - first launch's start), gap_ms:
    median of span - the arm's summed device time}} (the device idle between an arm's launches: the dispatch cost a
    region split pays)."""
    k = sum(launches)
    if len(ex) != k * iters:
        raise ValueError(f"{len(ex)} executions, expected {k} x {iters}")
    out, i0 = {}, 0
    for a, n in enumerate(launches):
        spans, gaps = [], []
        for c in range(iters):
            rows = ex[c * k + i0:c * k + i0 + n]
            span = (rows[-1][0] + rows[-1][1] * 1e6 - rows[0][0]) / 1e6
            spans.append(span)
            gaps.append(span - sum(x[1] for x in rows))
        out[a] = dict(span_ms=round(statistics.median(spans), 4), gap_ms=round(statistics.median(gaps), 4))
        i0 += n
    return out


def make_regions(R: Rank, window: int):
    """{name: compiled region}: every tensor a region reads is an argument; one def (code object) per region."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK

    S, ag, ag_tp, rs = R.S, R.ag, R.ag_tp, R.rs

    def F0(x, w, c, rope, pos, se, bt, shard, tpr):
        return front_window(x, w, c, rope, pos, se, bt, shard, tpr, S=S, ag=ag, ag_tp=ag_tp, window=window)

    def F2(x, w, c, rope, pos, se, bt, shard, tpr):
        return front_chunk(x, w, c, rope, pos, se, bt, shard, tpr, CK=CK, ag=ag, ag_tp=ag_tp, window=window)

    def F0q(x, w, c, rope, pos, se, bt, shard, tpr):
        return front_window_probe(x, w, c, rope, pos, se, bt, shard, tpr, S=S, Q=Q, ag=ag, ag_tp=ag_tp,
                                  window=window)

    def F2q(x, w, c, rope, pos, se, bt, shard, tpr):
        return front_chunk(x, w, c, rope, pos, se, bt, shard, tpr, CK=CK, ag=ag, ag_tp=ag_tp, window=window,
                           probe=True)

    def restore(c, src):
        for k in c:
            c[k].copy_(src[k])
        return c["comp"][:1, :1].clone()  # a live sink that is not a view of an input

    def B0(q_w, gate_w, gb_w, k, v, pos_w, bt, shard, o_w):
        return back_window(q_w, gate_w, gb_w, k, v, pos_w, bt, shard, o_w, S=S, ag=ag, rs=rs)

    def B1(q_c, gate_c, gb_c, k, v, pos_c, bt, shard, o_w):
        return back_chunk(q_c, gate_c, gb_c, k, v, pos_c, bt, shard, o_w, S=S, ag=ag, rs=rs)

    def B0h0(q, gb, k, v, pos, bt, shard):
        return back_h0(q, gb, k, v, pos, bt, shard, S=S, ag=ag)

    def B0h1(q12, o0, m0, l0, gate, gb, k, v, pos, bt, shard, o_w):
        return back_h1(q12, o0, m0, l0, gate, gb, k, v, pos, bt, shard, o_w, S=S, ag=ag, rs=rs)

    def B1h0(q, gb, k, v, pos, bt, shard):
        return back_h0(q, gb, k, v, pos, bt, shard, S=S, ag=ag)

    def B1h1(q12, o0, m0, l0, gate, gb, k, v, pos, bt, shard, o_w):
        return back_h1(q12, o0, m0, l0, gate, gb, k, v, pos, bt, shard, o_w, S=S, ag=ag, rs=rs)

    def B0d(q_w, gb_w, k, v, pos_w, bt, shard):
        return dump_window(q_w, gb_w, k, v, pos_w, bt, shard, S=S, ag=ag, rs=rs)

    def B1d(q_c, gb_c, k, v, pos_c, bt, shard):
        return dump_chunk(q_c, gb_c, k, v, pos_c, bt, shard, S=S, ag=ag, rs=rs)

    def B0h1a(q12, o0, m0, l0, gb, k, v, pos, bt, shard):
        return back_h1_attn(q12, o0, m0, l0, gb, k, v, pos, bt, shard, S=S, ag=ag, rs=rs)

    def B1h1a(q12, o0, m0, l0, gb, k, v, pos, bt, shard):
        return back_h1_attn(q12, o0, m0, l0, gb, k, v, pos, bt, shard, S=S, ag=ag, rs=rs)

    def ops(q_c, gb_c, pos_c, bt, shard):
        return union_ops(q_c, gb_c, pos_c, bt, shard, S=S, ag=ag)

    def attn_pe(qx, k, v, recG, metaF, Vf, n_iter):
        return union_attn(qx, k, v, recG, metaF, Vf, n_iter, S=S, variant="pe")

    def attn_nodma(qx, k, v, recG, metaF, Vf, n_iter):
        return union_attn(qx, k, v, recG, metaF, Vf, n_iter, S=S, variant="nodma")

    def attn_gather(qx, k, v, recG, metaF, Vf, n_iter):
        return union_attn(qx, k, v, recG, metaF, Vf, n_iter, S=S, variant="gather")

    fns = dict(F0=F0, F2=F2, F0q=F0q, F2q=F2q, restore=restore, B0=B0, B1=B1, B0h0=B0h0, B0h1=B0h1, B1h0=B1h0,
               B1h1=B1h1, B0d=B0d, B1d=B1d, B0h1a=B0h1a, B1h1a=B1h1a, ops=ops, attn_pe=attn_pe, attn_nodma=attn_nodma,
               attn_gather=attn_gather)
    fns.update({f"P_{k}": f for k, f in piece_fns(S, Q, CK, ag, ag_tp, window).items()})
    return {k: R.compile(f) for k, f in fns.items()}


def run_rank(rank: int, world: int, a) -> None:
    os.chdir(fresh_tmp(f"chunkpd_r{rank}_"))  # neuronx-cc writes its log into the working directory
    from .bench_pd_prefill import Progress

    beat = Progress(Path(a.hb_dir), rank)
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as CK

    R = Rank(rank, world, a)
    S, dev = R.S, R.dev
    out = Path(a.out)
    row = R.row

    def save():
        (out / f"rank{rank}.json").write_text(json.dumps(row, default=str, indent=0))

    from merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun import HbmPeak, detect_core

    core = detect_core(dev, rank, world, R.barrier)
    row["sysfs_core"] = core
    R.hbm = HbmPeak(core) if core is not None else None
    T, Tw = a.T, a.window
    W = T // Tw
    real = chunk_rows(W, Tw, a.gap)
    st = dict(ok_front=True)

    def self_test():
        beat("self-test")
        ok = True
        for NL in a.st_nl:
            t0 = time.time()
            try:
                res = CK.front_pd_self_test(dev, NL, T=T, window=Tw, shard=R.shard, forms=("act",),
                                            compile_fn=R.compile, strict=False,
                                            log=lambda m: print(f"[r{rank}] {m}", flush=True))
            except Exception as e:  # noqa: BLE001
                res = {k: f"FAIL error {type(e).__name__}: {str(e)[:1500]}" for k in ("K_SW", "K_B2", "K_C2_act")}
                traceback.print_exc()
            row.setdefault("self_test", {})[str(NL)] = dict(res, wall_s=round(time.time() - t0, 1))
            ok = ok and all(res.get(k) == "pass" for k in ("K_SW", "K_B2", "K_C", "K_C2_act"))
            save()
            R.hbm_mark(f"self_test_{NL}")
        return ok

    def run_ctx(C: int, phases: set, reg, x, w, rope, shard_t, tpr_t) -> bool:
        """One context bucket's phases (each agreed by every rank before it starts) -> False to stop the run."""
        NL = C // 8
        res_c = row.setdefault("cases", {}).setdefault(str(C), {})
        if not R.go(f"C={C} {sorted(phases)}", 240):
            return False
        beat(f"C={C} pools")
        pc, tables = host_pools(C, R.shard, rank)
        cache = {k: v.to(dev) for k, v in pc.items()}
        pristine = {k: v.clone().to(dev) for k, v in pc.items()}
        del pc
        split = S.union_pd_split(C)
        reps = {}  # (e): arm -> fn() returning {name: tensor} per run
        fargs = {}
        for lay in ("chunk", "segments"):
            pos, se, req = front_layout(lay, C, T, Tw)
            bt = torch.stack([tables[r] for r in req])
            fargs[lay] = (x, w, cache, rope, pos.to(dev), se.to(dev), bt.to(dev), shard_t, tpr_t)
        farms = ["F0"] + (["F2"] if st["ok_front"] else [])

        def restore():
            R.wait(reg["restore"](cache, pristine))

        # ---------------- (a) / (b) the front, both layouts, then its timing
        if "front" in phases:
            fe = res_c.setdefault("front", {})
            for lay in ("chunk", "segments"):
                ref = None
                for arm in list(farms):
                    beat(f"C={C} front {lay} {arm}")
                    restore()
                    o = R.try_first(f"{arm}_C{C}", reg[arm], *fargs[lay]) if lay == "chunk" else reg[arm](*fargs[lay])
                    if o is None:
                        farms.remove(arm)
                        fe[f"{arm}_dropped"] = True
                        continue
                    o = [t.cpu() for t in o]
                    pools = {k: v.cpu() for k, v in cache.items()}
                    if arm == "F0":
                        ref = (o, pools)
                        sel = (o[2][0] == 0).sum(-1)
                        fe[f"{lay}_F0_sel"] = [int(sel.min()), int(sel.max())]
                        continue
                    if ref is None:
                        continue
                    d = {n: ndiff(o[i], ref[0][i]) for i, n in enumerate(("q", "gate", "groups", "valid"))}
                    d.update({f"pool_{k}": ndiff(pools[k][1:], ref[1][k][1:]) for k in pools})
                    fe[f"{lay}_{arm}"] = d
                    print(f"[r{rank}] BITWISE C={C} {lay} {arm} vs F0: {d}", flush=True)
                ref = o = pools = None
                save()
            if "F0" in farms and R.go(f"C={C} front timing", 60):
                beat(f"C={C} front timing")
                for lay in (("chunk", "segments") if C in a.seg_ctx else ("chunk",)):
                    R.bench(f"front_C{C}_{lay}", {n: ((lambda n=n, lay=lay: reg[n](*fargs[lay])), 1) for n in farms})
                    restore()
                R.hbm_mark(f"C{C}_front")
                save()
            for n in farms:
                def run_f(n=n):
                    restore()
                    o = reg[n](*fargs["chunk"])
                    return dict(q=o[0].cpu(), gate=o[1].cpu(), groups=o[2].cpu())
                reps[n] = run_f

        # ---------------- job 2: the fronts' per-kernel pieces (one region per kernel / collective)
        if "fpieces" in phases and C in a.fpieces_ctx and R.go(f"C={C} fpieces", 240):
            pe = res_c.setdefault("fpieces", {})
            fn = {k[2:]: f for k, f in reg.items() if k.startswith("P_")}
            parms, outs = {}, {}
            for arm, nl_ in (("F0p", len(piece_names("F0p", W))), ("F2p", len(piece_names("F2p", W)))):
                if arm == "F2p" and not st["ok_front"]:
                    continue
                beat(f"C={C} fpieces {arm}")
                restore()
                o = R.try_first(f"{arm}_C{C}", front_pieces, fn, arm, *fargs["chunk"], Tw)
                if o is not None:
                    outs[arm] = o.cpu()
                    parms[arm] = ((lambda arm=arm: front_pieces(fn, arm, *fargs["chunk"], Tw)), nl_)
            if len(outs) == 2:
                pe["F2p_vs_F0p_groups"] = ndiff(outs["F2p"], outs["F0p"])
                print(f"[r{rank}] BITWISE C={C} F2p vs F0p groups: {pe['F2p_vs_F0p_groups']}", flush=True)
            outs = None
            if parms and R.go(f"C={C} fpieces timing", 60):
                beat(f"C={C} fpieces timing")
                R.bench(f"fpieces_C{C}", parms)
                restore()
                R.hbm_mark(f"C{C}_fpieces")
            save()

        # ---------------- (a) / (c) the back
        beat(f"C={C} back inputs")
        bi = back_inputs(C, R.shard, rank, W, Tw, a.gap)
        bd = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in bi.items()}
        bt0 = tables[0].to(dev)
        kk, vv, o_w = cache["k"], cache["v"], w["o_proj"]
        be = res_c.setdefault("back", {})
        be["split"] = split
        be["union_groups"] = [int((bi["gb_w"][i] == 0).any(0).sum()) for i in range(W)]  # groups any row selects
        a0 = (bd["q_w"], bd["gate_w"], bd["gb_w"], kk, vv, bd["pos_w"], bt0, shard_t, o_w)
        a1 = (bd["q_c"], bd["gate_c"], bd["gb_c"], kk, vv, bd["pos_c"], bt0, shard_t, o_w)

        def b0_split():
            outs = []
            for i in range(W):
                h = reg["B0h0"](bd["q_w"][i], bd["gb_w"][i], kk, vv, bd["pos_w"][i], bt0, shard_t)
                outs.append((h, reg["B0h1"](*h, bd["gate_w"][i], bd["gb_w"][i], kk, vv, bd["pos_w"][i], bt0, shard_t,
                                            o_w)))
            return outs

        def b1_split():
            h = reg["B1h0"](bd["q_c"], bd["gb_c"], kk, vv, bd["pos_c"], bt0, shard_t)
            return h, reg["B1h1"](*h, bd["gate_c"], bd["gb_c"], kk, vv, bd["pos_c"], bt0, shard_t, o_w)

        if "back" in phases and C in a.back_ctx and R.go(f"C={C} back", 150):
            if not split:
                beat(f"C={C} back B0")
                y0 = R.try_first(f"B0_C{C}", reg["B0"], *a0)
                beat(f"C={C} back B1")
                y1 = R.try_first(f"B1_C{C}", reg["B1"], *a1)
                if y0 is not None and y1 is not None:
                    be["ay"] = compare_ay(y0.cpu(), y1.cpu(), W, Tw, a.gap)
                barms = {}
                if y0 is not None:
                    barms["B0"] = ((lambda: reg["B0"](*a0)), 1)
                    reps["B0"] = lambda: dict(ay=reg["B0"](*a0).cpu())
                if y1 is not None:
                    barms["B1"] = ((lambda: reg["B1"](*a1)), 1)
                    reps["B1"] = lambda: dict(ay=reg["B1"](*a1).cpu()[real])
            else:
                beat(f"C={C} back B0 split")
                y0 = R.try_first(f"B0split_C{C}", b0_split)
                beat(f"C={C} back B1 split")
                y1 = R.try_first(f"B1split_C{C}", b1_split)
                barms = {}
                if y0 is not None:
                    barms["B0"] = ((lambda: b0_split()[-1][1]), 2 * W)
                    reps["B0"] = lambda: dict(ay=torch.cat([o[1].cpu() for o in b0_split()], 0))
                if y1 is not None:
                    barms["B1"] = ((lambda: b1_split()[1]), 2)
                    reps["B1"] = lambda: dict(ay=b1_split()[1].cpu()[real])
                if y0 is not None and y1 is not None:
                    be["ay"] = compare_ay(torch.cat([o[1].cpu() for o in y0], 0), y1[1].cpu(), W, Tw, a.gap)
                    be["rows_h0"] = compare_rows([tuple(t.cpu() for t in o[0][1:]) for o in y0],
                                                 tuple(t.cpu() for t in y1[0][1:]), Tw, a.gap)
                    be["q12"] = compare_ay(torch.cat([o[0][0].cpu() for o in y0], 0).flatten(1),
                                           y1[0][0].cpu().flatten(1), W, Tw, a.gap)
            if "ay" in be:
                print(f"[r{rank}] BITWISE C={C} B1 vs B0 ay: {be['ay']}" +
                      (f" rows_h0 {be['rows_h0']['rows_differ']}" if "rows_h0" in be else ""), flush=True)
            y0 = y1 = None
            save()
            if barms and R.go(f"C={C} back timing", 60):
                beat(f"C={C} back timing")
                R.bench(f"back_C{C}", barms)
                R.hbm_mark(f"C{C}_back")
                save()

        # ---------------- (c) per-row o / m / l and the merged attention before o_proj
        d0 = (bd["q_w"], bd["gb_w"], kk, vv, bd["pos_w"], bt0, shard_t)
        d1 = (bd["q_c"], bd["gb_c"], kk, vv, bd["pos_c"], bt0, shard_t)
        if "dumps" in phases and not split and C in a.dump_ctx and R.go(f"C={C} dumps", 150):
            beat(f"C={C} dumps")
            z0 = R.try_first(f"B0d_C{C}", reg["B0d"], *d0)
            z1 = R.try_first(f"B1d_C{C}", reg["B1d"], *d1)
            if z0 is not None and z1 is not None:
                z0 = [t.cpu() for t in z0]
                z1 = [t.cpu() for t in z1]
                be["rows"] = compare_rows([tuple(z0[4 * i:4 * i + 3]) for i in range(W)], tuple(z1[:3]), Tw, a.gap)
                be["attn"] = compare_ay(torch.cat([z0[4 * i + 3] for i in range(W)], 0).flatten(1),
                                        z1[3].flatten(1), W, Tw, a.gap)
                be["dump_shapes"] = dict(B0d=[list(t.shape) for t in z0[:4]], B1d=[list(t.shape) for t in z1])
                print(f"[r{rank}] BITWISE C={C} B1d vs B0d rows: {be['rows']} attn: {be['attn']}", flush=True)
                nlp = S.union_pd_width(NL)

                def rep_b0d():
                    z = [t.cpu() for t in reg["B0d"](*d0)]
                    out_ = {f"w{i}.{k}": v for i in range(W) for k, v in dump_views(*z[4 * i:4 * i + 3], Tw,
                                                                                      nlp).items()}
                    out_.update({f"w{i}.attn": z[4 * i + 3] for i in range(W)})
                    return out_

                def rep_b1d():
                    z = [t.cpu() for t in reg["B1d"](*d1)]
                    return dict(dump_views(*z[:3], W * (Tw + a.gap), nlp), attn=z[3][real])
                reps["B0d"], reps["B1d"] = rep_b0d, rep_b1d
            z0 = z1 = None
            save()
        if "dumps" in phases and split and C in a.dump_ctx and R.go(f"C={C} dumps", 150):
            beat(f"C={C} dumps (split)")

            def b0_attn():
                return [reg["B0h1a"](*reg["B0h0"](bd["q_w"][i], bd["gb_w"][i], kk, vv, bd["pos_w"][i], bt0, shard_t),
                                     bd["gb_w"][i], kk, vv, bd["pos_w"][i], bt0, shard_t) for i in range(W)]

            def b1_attn():
                return reg["B1h1a"](*reg["B1h0"](bd["q_c"], bd["gb_c"], kk, vv, bd["pos_c"], bt0, shard_t),
                                    bd["gb_c"], kk, vv, bd["pos_c"], bt0, shard_t)

            z0 = R.try_first(f"B0h1a_C{C}", b0_attn)
            z1 = R.try_first(f"B1h1a_C{C}", b1_attn)
            if z0 is not None and z1 is not None:
                be["attn"] = compare_ay(torch.cat([t.cpu() for t in z0], 0).flatten(1), z1.cpu().flatten(1), W, Tw,
                                        a.gap)
                print(f"[r{rank}] BITWISE C={C} B1h1a vs B0h1a attn: {be['attn']}", flush=True)
            z0 = z1 = None
            save()

        # ---------------- (e) repeatability
        if "reps" in phases and C in a.rep_ctx and reps and R.go(f"C={C} reps", 90):
            beat(f"C={C} reps")
            rep = res_c.setdefault("rep", {})
            first = {}
            for i in range(a.reps):
                for n, fn in reps.items():
                    try:
                        o = {k: t.cpu() for k, t in fn().items()}
                    except Exception as e:  # noqa: BLE001
                        row["errors"].append(f"rep C={C} {n} {i}: {type(e).__name__}: {str(e)[:300]}")
                        continue
                    hs = {k: digest(t) for k, t in o.items()}
                    ent = rep.setdefault(n, [])
                    if n not in first:
                        first[n] = (o, hs)
                        ent.append(dict(run=i, h=hs))
                    else:
                        ent.append(dict(run=i, h=hs, diff={k: ndiff(t, first[n][0][k]) for k, t in o.items()
                                                           if hs[k] != first[n][1][k]}))
                R.barrier()
            first = None
            print(f"[r{rank}] REP C={C}: " + ", ".join(
                f"{n} {len({json.dumps(e['h'], sort_keys=True) for e in v})}/{len(v)} distinct"
                for n, v in rep.items()), flush=True)
            save()

        # ---------------- (d) S2 headroom: B1's attention, compute only vs DMA only
        if "pieces" in phases and not split and C in a.pieces_ctx and R.go(f"C={C} pieces", 300):
            beat(f"C={C} pieces")
            opr = R.try_first(f"ops_C{C}", reg["ops"], bd["q_c"], bd["gb_c"], bd["pos_c"], bt0, shard_t)
            if opr is not None:
                pa = (opr[0], kk, vv) + tuple(opr[1:])
                res_c["n_iter"] = opr[4].cpu().reshape(-1).tolist()[:4]
                parms = {}
                for n in ("attn_pe", "attn_nodma", "attn_gather"):
                    if R.try_first(f"{n}_C{C}", reg[n], *pa) is not None:
                        parms[n] = ((lambda n=n: reg[n](*pa)), 1)
                if parms:
                    R.bench(f"pieces_C{C}", parms)
                pa = opr = parms = None
            save()

        # ---------------- (b) q_idx and the rank pairs' scores
        if "probe" in phases and st["ok_front"] and C in a.probe_ctx and R.go(f"C={C} probe", 150):
            beat(f"C={C} probe")
            po = {}
            for n in ("F0q", "F2q"):
                restore()
                o = R.try_first(f"{n}_C{C}", reg[n], *fargs["chunk"])
                if o is not None:
                    po[n] = [t.cpu() for t in o]
            pe = res_c.setdefault("probe", {})
            if "F0q" in po:
                q_idx, sc = po["F0q"][4], po["F0q"][5]
                pe["digests"] = dict(q_idx=digest(q_idx), scores=digest(sc),
                                     scores_w=[digest(sc[:, i * Tw:(i + 1) * Tw]) for i in range(W)],
                                     q_idx_w=[digest(q_idx[i * Tw:(i + 1) * Tw]) for i in range(W)])
                if "F2q" in po:
                    pe["digests_F2q"] = dict(q_idx=digest(po["F2q"][4]), scores=digest(po["F2q"][5]))
                    pe["F2q_vs_F0q"] = {n: ndiff(po["F2q"][i], po["F0q"][i]) for i, n in enumerate(
                        ("q", "gate", "groups", "valid", "q_idx", "scores"))}
                    print(f"[r{rank}] BITWISE C={C} F2q vs F0q: {pe['F2q_vs_F0q']}", flush=True)
            if "F0q" in po and f"F0_C{C}" not in row.get("dropped", {}):
                restore()  # the probe's own control: F0q's outputs = the served F0's
                o = reg["F0"](*fargs["chunk"])
                pe["F0q_vs_F0"] = {n: ndiff(po["F0q"][i], o[i].cpu()) for i, n in enumerate(("q", "gate", "groups"))}
            po = o = None
            save()
        restore()
        R.hbm_mark(f"C{C}_end")
        save()
        return True

    try:
        st["ok_front"] = R.agree(self_test() if not a.no_self_test else True)
        row["self_test_ok"] = st["ok_front"]
        save()
        w_cpu = rank_weights(rank, 4)
        w = {k: v.to(dev) for k, v in w_cpu.items()}
        rope = Q.make_rope_table(max(a.ctx) + 2048).to(dev)
        x = (torch.randn(T, 2560, generator=torch.Generator().manual_seed(11)) * 0.5).to(torch.bfloat16).to(dev)
        shard_t = torch.tensor([R.shard], dtype=torch.int64).to(dev)
        tpr_t = torch.tensor([R.tp_rank], dtype=torch.int64).to(dev)
        reg = make_regions(R, Tw)
        for C in a.ctx:  # pass 1: the arms at every context (the GO contexts first)
            if not run_ctx(C, set(a.pass1), reg, x, w, rope, shard_t, tpr_t):
                break
        for C in a.ctx:  # pass 2: the diagnostics (S2's pieces, the q_idx / rank-pair probe)
            if a.pass2 and (C in a.pieces_ctx or C in a.probe_ctx) and not run_ctx(C, set(a.pass2), reg, x, w, rope,
                                                                                  shard_t, tpr_t):
                break
    except Exception as e:  # noqa: BLE001
        row["errors"].append(f"{type(e).__name__}: {str(e)[:3000]}")
        traceback.print_exc()
        save()
        raise
    row["wall_s"] = round(time.time() - R.t0, 1)
    save()


# ------------------------------------------------------------------------------------------- summary (parent)
def _med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def _arm_ms(ranks: list, key: str) -> dict:
    """{arm: [per-rank median ms]} of a timing key."""
    out = {}
    for d in ranks:
        for n, v in ((d.get("timing") or {}).get(key) or {}).items():
            out.setdefault(n, []).append(v["median_ms"])
    return out


def _delta(per: dict, a: str, b: str):
    """Per-rank a - b -> (median, min, max) or None."""
    if a not in per or b not in per or len(per[a]) != len(per[b]):
        return None
    d = [x - y for x, y in zip(per[a], per[b])]
    return dict(median=round(_med(d), 3), min=round(min(d), 3), max=round(max(d), 3))


def piece_table(ranks: list, C, W: int) -> dict:
    """Job 2's per-kernel table at C: per pieces arm {piece: ms} (each launch's median over the ranks of the rank
    medians, summed over a kind's launches: F0's per-window pieces add up over the windows), the arms' totals, and
    the front's per-kernel savings F0 - F2 (ks - ksw, ka, ag, kb - kb2, st, kc - kc2, proj, cat)."""
    out = {}
    for arm in ("F0p", "F2p"):
        per = [((d.get("timing") or {}).get(f"fpieces_C{C}") or {}).get(arm) for d in ranks]
        per = [v["launches"] for v in per if v and v.get("launches")]
        names = piece_names(arm, W)
        if not per or any(len(v) != len(names) for v in per):
            continue
        tab = {}
        for j, n in enumerate(names):
            tab[n] = tab.get(n, 0.0) + _med([v[j] for v in per])
        out[arm] = {n: round(v, 3) for n, v in tab.items()}
        out[f"{arm}_total"] = round(sum(tab.values()), 3)
    if "F0p" in out and "F2p" in out:
        f0, f2 = out["F0p"], out["F2p"]
        out["saving"] = {k: round(f0.get(a, 0.0) - f2.get(b, 0.0), 3) for k, a, b in (
            ("proj", "proj", "proj"), ("scores", "ks", "ksw"), ("ka", "ka", "ka"), ("ag", "ag", "ag"),
            ("count", "kb", "kb2"), ("st", "st", "st"), ("bias", "kc", "kc2"), ("cat", "cat", "cat"))}
        out["saving_total"] = round(out["F0p_total"] - out["F2p_total"], 3)
    return out


def summarize(ranks: list, ctx, rc: int = 0, require_go: bool = True, W: int = T_ROWS // WINDOW) -> dict:
    """The job's verdict from the ranks' rows (pure: CPU-tested). require_go False (job 2): no GO verdict, no
    failure for a missing GO context."""
    S = dict(rc=rc, fail=[], kills=[], flags=[], go=None, timing={}, bitwise={}, rep={}, probe={}, fpieces={})
    st = {}
    for d in ranks:
        for nl, res in (d.get("self_test") or {}).items():
            for k, v in res.items():
                if k.startswith("K_"):
                    st.setdefault(k, {})[f"r{d.get('rank')}_NL{nl}"] = v if v == "pass" else str(v)[:300]
    S["self_test"] = {k: ("pass" if all(x == "pass" for x in v.values()) else v) for k, v in st.items()}
    if any(v != "pass" for v in S["self_test"].values()):
        S["fail"].append("self-test failure: " + ", ".join(k for k, v in S["self_test"].items() if v != "pass"))
    if any(d.get("self_test_ok") is False for d in ranks):
        S["flags"].append("the chunk front was not run (self-test)")
    bad_f, bad_b, bad_r, oproj = [], [], [], []
    for d in ranks:
        r = d.get("rank")
        for C, e in (d.get("cases") or {}).items():
            for k, v in (e.get("front") or {}).items():
                if isinstance(v, dict) and any(x != 0 for x in v.values()):
                    bad_f.append(f"r{r} C{C} {k} {v}")
            be = e.get("back") or {}
            n_r = len(bad_r)
            for key in ("rows", "rows_h0"):
                if key in be and be[key].get("rows_differ"):
                    bad_r.append(f"r{r} C{C} {key} {be[key]}")
            attn = be.get("attn")
            if attn is not None and attn.get("total", 0) != 0:
                bad_r.append(f"r{r} C{C} attn {attn}")
            if (be.get("ay") or {}).get("total", 0) != 0:  # after o_proj: the GEMM at M 2080 vs 4 x 512
                ok_before = attn is not None and attn.get("total") == 0 and len(bad_r) == n_r
                (oproj if ok_before else bad_b).append(f"r{r} C{C} ay {be['ay']}")
            pr = e.get("probe") or {}
            for key in ("F2q_vs_F0q", "F0q_vs_F0"):
                if pr.get(key) and any(x != 0 for x in pr[key].values()):
                    (bad_f if key == "F2q_vs_F0q" else S["flags"]).append(f"r{r} C{C} {key} {pr[key]}")
            if pr.get("digests"):
                S["probe"].setdefault(C, {})[f"r{r}"] = pr["digests"]
            for arm, runs in (e.get("rep") or {}).items():
                hs = [json.dumps(x["h"], sort_keys=True) for x in runs]
                ent = S["rep"].setdefault(C, {}).setdefault(arm, {})
                ent[f"r{r}"] = dict(runs=len(hs), distinct=len(set(hs)),
                                    differs=[dict(run=x["run"], diff=x["diff"]) for x in runs if x.get("diff")][:8])
    S["bitwise"] = dict(front=bad_f[:40], back_ay=bad_b[:40], back_rows=bad_r[:40], ay_after_oproj_only=oproj[:40],
                        front_ok=not bad_f, back_ok=not bad_b and not bad_r)
    if oproj:
        S["flags"].append(f"B1's output differs from B0's only after o_proj on {len(oproj)} (rank, C) (the attention "
                          f"before it bitwise): the o_proj GEMM at M 2080 vs 4 x 512, plan 70's named exception (S1 "
                          f"keeps o_proj per window)")
    if bad_f:
        S["fail"].append(f"F2 not bitwise vs F0: {len(bad_f)} entries")
    if bad_b or bad_r:
        S["fail"].append(f"B1 not bitwise vs B0: {len(bad_b)} ay / {len(bad_r)} o/m/l entries")
    # rank pairs (same shard, KV heads 0 / 1): ranks 0 / 2 and 1 / 3
    for C, pr in S["probe"].items():
        S["probe"][C]["pairs_equal"] = {f"r{a}_r{b}": (pr.get(f"r{a}", {}).get("scores") == pr.get(f"r{b}", {}).get(
            "scores") and pr.get(f"r{a}", {}).get("q_idx") == pr.get(f"r{b}", {}).get("q_idx"))
            for a, b in ((0, 2), (1, 3)) if f"r{a}" in pr and f"r{b}" in pr}
    for C, arms in S["rep"].items():
        for arm, per in arms.items():
            per["repeatable"] = all(v["distinct"] == 1 for k, v in per.items() if k.startswith("r"))
    for d in ranks:  # job 2: the pieces arms' outputs agree (F2p vs F0p group bias)
        for C, e in (d.get("cases") or {}).items():
            v = (e.get("fpieces") or {}).get("F2p_vs_F0p_groups")
            if v is not None and v != 0:
                S["fail"].append(f"r{d.get('rank')} C{C}: F2p's group bias differs from F0p's ({v})")
    for C in ctx:
        pt = piece_table(ranks, C, W)
        gaps = {}
        for d in ranks:
            for key, t in (d.get("timing") or {}).items():
                if key.endswith(f"_C{C}") or f"_C{C}_" in key:
                    for n, v in t.items():
                        if "gap_ms" in v:
                            gaps.setdefault(f"{key}.{n}", []).append((v["gap_ms"], v["span_ms"]))
        if gaps:
            pt["gaps"] = {k: dict(gap_ms=round(_med([x[0] for x in v]), 3), span_ms=round(_med([x[1] for x in v]), 3))
                          for k, v in gaps.items()}
        if pt:
            S["fpieces"][str(C)] = pt
    # timing
    for C in ctx:
        fr = _arm_ms(ranks, f"front_C{C}_chunk")
        frs = _arm_ms(ranks, f"front_C{C}_segments")
        bk = _arm_ms(ranks, f"back_C{C}")
        pc = _arm_ms(ranks, f"pieces_C{C}")
        if not (fr or bk or pc):
            continue
        e = dict(ms={n: round(_med(v), 3) for n, v in {**fr, **bk}.items()},
                 ms_rank_max={n: round(max(v), 3) for n, v in {**fr, **bk}.items()},
                 front=_delta(fr, "F0", "F2"), back=_delta(bk, "B0", "B1"),
                 front_segments=_delta(frs, "F0", "F2"), pieces={n: round(_med(v), 3) for n, v in pc.items()},
                 d=_delta(pc, "attn_nodma", "attn_gather"), pred=PRED.get(C))
        if e["front"] and e["back"]:
            e["sum"] = round(e["front"]["median"] + e["back"]["median"], 3)
            e["sum_step_ms"] = round(e["sum"] * STEP, 1)
        modes = {v.get("mode") for d in ranks for k, t in (d.get("timing") or {}).items() if k.endswith(f"_C{C}")
                 or f"_C{C}_" in k for v in t.values()}
        if "wall" in modes:
            S["flags"].append(f"C={C}: some arms timed by host wall clock (device_bench failed)")
        S["timing"][str(C)] = e
    t131, t262 = S["timing"].get("131072"), S["timing"].get("262144")
    lines = []
    if t131 and t131.get("front"):
        f = t131["front"]["median"]
        lines.append(f"front F0 - F2 at 131k {f} (pred 3.0-3.4; kill < {KILL_FRONT})")
        if f < KILL_FRONT:
            S["kills"].append(f"front half: F0 - F2 = {f} < {KILL_FRONT} at 131k (plan 53's verdict stands)")
    if t131 and t131.get("back"):
        b = t131["back"]["median"]
        lines.append(f"back B0 - B1 at 131k {b} (pred 1.8-2.0; kill < {KILL_BACK})")
        if b < KILL_BACK:
            S["kills"].append(f"back half: B0 - B1 = {b} < {KILL_BACK} at 131k")
    if t131 and "sum" in t131:
        lines.append(f"front + back at 131k {t131['sum']} (~5; stop < {STOP_SUM}; GO >= {GO[131072]})")
        if t131["sum"] < STOP_SUM:
            S["kills"].append(f"STOP plan: front + back = {t131['sum']} < {STOP_SUM} at 131k")
    if t262 and "sum" in t262:
        lines.append(f"front + back at 262k {t262['sum']} (GO >= {GO[262144]})")
    dd = [(C, e["d"]["median"]) for C, e in S["timing"].items() if e.get("d")]
    for C, v in dd:
        lines.append(f"nodma - gather at {C} {v} (pred 1.9-2.3; kill < {KILL_D})")
        if v < KILL_D:
            S["kills"].append(f"S2: nodma - gather = {v} < {KILL_D} at {C}")
    S["lines"] = lines
    if t131 and "sum" in t131 and t262 and "sum" in t262:
        S["go"] = bool(t131["sum"] >= GO[131072] and t262["sum"] >= GO[262144] and S["bitwise"]["front_ok"]
                       and S["bitwise"]["back_ok"] and not any(k.startswith("STOP") for k in S["kills"]))
    elif require_go:
        S["fail"].append("a GO context (131072 / 262144) has no front + back timing")
    S["errors"] = {f"r{d.get('rank')}": d.get("errors") for d in ranks if d.get("errors")}
    S["skipped"] = sorted({s for d in ranks for s in (d.get("skipped") or [])})
    S["dropped"] = sorted({k for d in ranks for k in (d.get("dropped") or {})})
    if S["dropped"]:
        S["fail"].append(f"regions dropped (compile / first-call failure): {S['dropped']}")
    S["hbm_peak_gb"] = {f"r{d.get('rank')}": max((v["peak_gb"] for v in (d.get("hbm") or {}).values()), default=None)
                        for d in ranks}
    return S


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ctx", default="131072,262144,65536", help="in run order (the GO contexts first)")
    ap.add_argument("--T", type=int, default=T_ROWS)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--gap", type=int, default=GAP)
    ap.add_argument("--st-nl", default="32768", help="self-test local group counts (the run's largest)")
    ap.add_argument("--no-self-test", action="store_true")
    ap.add_argument("--dump-ctx", default="131072,262144,65536")
    ap.add_argument("--rep-ctx", default="131072,262144")
    ap.add_argument("--pieces-ctx", default="131072")
    ap.add_argument("--probe-ctx", default="131072")
    ap.add_argument("--seg-ctx", default="131072", help="contexts whose front is also timed on layout (ii)")
    ap.add_argument("--pass1", default="front,back,dumps,reps", help="pass 1 phases (job 2: fpieces,back)")
    ap.add_argument("--pass2", default="pieces,probe", help="pass 2 phases ('' none)")
    ap.add_argument("--fpieces-ctx", default="", help="contexts of the fronts' per-kernel pieces (job 2)")
    ap.add_argument("--back-ctx", default="", help="contexts of the back arms ('' every --ctx)")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall-s", type=float, default=900.0)
    ap.add_argument("--minutes", type=float, default=34.0, help="no new phase after this (the summary still runs)")
    a = ap.parse_args()
    ints = lambda s: tuple(int(v) for v in s.split(",") if v)  # noqa: E731
    a.ctx, a.st_nl, a.dump_ctx, a.rep_ctx = ints(a.ctx), ints(a.st_nl), ints(a.dump_ctx), ints(a.rep_ctx)
    a.pieces_ctx, a.probe_ctx, a.seg_ctx = ints(a.pieces_ctx), ints(a.probe_ctx), ints(a.seg_ctx)
    a.fpieces_ctx, a.back_ctx = ints(a.fpieces_ctx), ints(a.back_ctx) or a.ctx
    a.pass1, a.pass2 = tuple(p for p in a.pass1.split(",") if p), tuple(p for p in a.pass2.split(",") if p)
    if (a.window + a.gap) % TR:
        raise SystemExit(f"window {a.window} + gap {a.gap} must be a multiple of {TR} (tile-aligned windows)")
    out = out_dir()
    a.out = str(out)
    a.hb_dir = str(out / "hb")
    a.cores = job_cores(4)
    if len({c // 4 for c in a.cores}) != 1:
        print(f"TOPOLOGY: cores {a.cores} are not one chip", flush=True)
        return 3
    os.environ.setdefault("NEURON_RT_EXEC_TIMEOUT", "180")  # a hung NEFF fails its launch, not the job
    print("META " + json.dumps(dict(cores=a.cores, env=env_meta(), args=vars(a)), default=str), flush=True)
    t0 = time.time()
    rc = spawn_watched(run_rank, a.cores, a, Path(a.hb_dir), a.stall_s, "chunk_pd",
                       deadline_s=a.minutes * 60 + 240)
    print(f"RANKS rc={rc} after {time.time() - t0:.0f} s", flush=True)
    ranks = []
    for r in range(4):
        f = out / f"rank{r}.json"
        ranks.append(json.loads(f.read_text()) if f.is_file() else {"rank": r, "errors": ["no rank file"]})
    S = summarize(ranks, a.ctx, rc, require_go="front" in a.pass1 and "back" in a.pass1, W=a.T // a.window)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("SUMMARY " + json.dumps({k: S.get(k) for k in ("fail", "kills", "flags", "go", "lines", "self_test",
                                                         "skipped")}, default=str), flush=True)
    print("BITWISE " + json.dumps(S["bitwise"], default=str), flush=True)
    print("REP " + json.dumps(S["rep"], default=str), flush=True)
    print("PROBE " + json.dumps({C: v.get("pairs_equal") for C, v in S["probe"].items()}, default=str), flush=True)
    for C, e in S["timing"].items():
        print(f"TIMING C={C} " + json.dumps(e, default=str), flush=True)
    for C, e in S["fpieces"].items():
        print(f"FPIECES C={C} " + json.dumps(e, default=str), flush=True)
    return 1 if (rc or S["fail"]) else 0


if __name__ == "__main__":
    main_guard(main)
