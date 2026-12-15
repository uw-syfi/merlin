"""Plan 70's chunk-major QSA prefill for PD_PREFILL_4C (attention TP4, kv_shards 2, T_chip 2048 = 4 x 512-row
varlen windows): one front and one back per layer over the step's windows instead of one per window. Opt-in impl keys
(engine/config.py): qsa_front "chunk" (`prefill_front_chunk`; op granularity: its proj / scores / select pieces) and
qsa_back "chunk" (`prefill_back_chunk`; split buckets: `prefill_back_chunk_h0` / `_h1`), each self-tested at engine
start; job 1 (bench/bench_qsa_chunk_pd.py, j265) timed them against Job D's served kv_once window front and union
window back and checked them bit for bit. Today's functions (`qsa_sharded.prefill_front`, `write_kv`, the union back)
are imported, never edited.

`prefill_front_chunk` (plan 53's `prefill_front_packed` on Job D's front: kv_once and K_A'):
1. per window w, in order: `qsa_sharded._project_write` (projections, the comp / raw writes; k / v deferred) and the
   compressed-key gather `qsa.gather_context`, exactly as the served window front runs them (j139: the projection
   graph's q_idx numerics are not bitwise across T, so the projections stay per window);
2. one `qsa_sharded.write_kv` for the chunk's k / v (the served kv_once write);
3. K_SW (`qsa_front_pd_nki.qsa_front_scores_win`): the scores of all T rows, each against its own window's keys, K_S's
   instruction sequence per row (bit for bit K_S's);
4. K_A' (`qsa_sharded.local_topk512_nki`, the served select impl's kernel by `pf_route`) once over the T rows, one
   "kv" all-gather, K_B2 (`qsa_front_count_ks2`: the native kv_shards 2 count, one launch for this rank's half of
   R_h; the served `_count_stats_ks2` pads to 4 shard slots and launches K_B twice per window), one TP all-gather
   (materialised: j194's NCC_IBVF027 at T 2048), and K_C2 (`qsa_front_bias_lean_act` / `_dve`: K_C's group bias with
   the tie scan replaced by the column bound `tie_col_bound` of K_B's G*) writing gb [1, T, NL] in place: no
   per-window cat.
Per layer that is 1 K_SW, 1 K_A', 1 K_B2, 1 K_C2 and 2 collectives in place of 4 K_S, 4 K_A', 8 K_B, 4 K_C and 8
collectives (j243: K_B alone 1.64-1.73 ms of wall per layer between two collectives).

Every kernel is row-independent and every row's inputs are its window front's, so q, gate, q_idx, the pools and the
group bias equal the served window front's bit for bit, with one caveat measured by job 1: K_A' and K_B see a row's
scores on the ranks of the KV head that holds the row (R_h = rows [h T / 2, (h + 1) T / 2) of the call). A 512-row
window call gives head h window-local rows [256 h, 256 h + 256); the chunk call gives it windows 2 h, 2 h + 1. If the
two ranks of a shard computed different indexer scores for one row (plan 53's j203 / j208 open item: ranks 0 and 2
on devices 0-3), a tie-boundary selection could then differ; the bench checks the rank pairs' scores.

`front_pd_self_test`: plan 53's device startup check of K_SW / K_B2 / K_C2 against the kernels they replace (K_S,
the padded K_B, K_C), bit for bit, on adversarial ties.

The chunk back (section "chunk back"): the union kernels' window form (`qsa_union_pd_nki` module docstring
"Windows": the prep over W block tables, the plan over W bases) puts window w's rows at tiles [w NTw, (w + 1) NTw), so
every row's tile, union, trips and base are its window back's and its o / m / l are bit for bit; then one cross-shard
merge over the chunk's tile rows (row-wise), the windows' real rows, one barrier copy and one o_proj (CHUNK_OPROJ).
`chunk_back_self_test` checks it against the served window back at engine start, and its run-to-run repeatability.
"""

from __future__ import annotations

import math

import torch

from . import gdn as G
from . import qsa as Q
from . import qsa_sharded as S
from . import qsa_union_pd as UP

LEAN_BIAS = "act"  # K_C2's form: "act" (ScalarE column planes, 5 VectorE passes) or "dve" (8 VectorE passes)


def _make_pd_kernels():
    """{"scores_win": K_SW, "count_ks2": K_B2, "bias_act" / "bias_dve": K_C2} wrap_nki(nki.jit(kernel)) of
    `qsa_front_pd_nki`; {} on a CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import qsa_front_pd_nki as PK
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return {}
    return {"scores_win": wrap_nki(nki.jit(PK.qsa_front_scores_win)),
            "count_ks2": wrap_nki(nki.jit(PK.qsa_front_count_ks2)),
            "bias_act": wrap_nki(nki.jit(PK.qsa_front_bias_lean_act)),
            "bias_dve": wrap_nki(nki.jit(PK.qsa_front_bias_lean_dve))}


_JIT_PD = _make_pd_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def _pd_kernel(name):
    kern = _JIT_PD.get(name)
    if kern is None:
        raise RuntimeError(f"the chunk QSA prefill front kernel {name!r} needs nki / libtorch_neuronx_lite (CPU-only "
                           f"host?)")
    return kern[S.FRONT_PROGRAMS]


def chunk_front_ok(T: int, window: int, NL: int) -> bool:
    """Shapes the chunk front takes: `qsa_sharded.fused_ok(T, NL)` (K_A at the step's T rows), whole windows nesting
    in the LNC2 programs' rows (K_SW) and K_B2's T / 4 counting rows per rank (kv_shards 2) in 128-row tiles."""
    W = T // window if window else 0
    tp, rq = T // S.FRONT_PROGRAMS, T // 4 // S.FRONT_PROGRAMS
    rb = min(128, tp, window) if window else 0
    return (W >= 1 and T == W * window and S.fused_ok(T, NL) and window % rb == 0 and tp % rb == 0
            and (tp % window == 0 or window % tp == 0) and rq % min(128, rq) == 0)


def front_scores_win_nki(q_idx, ctx):
    """K_SW: q_idx [T, 4, 128] bf16 (the windows' indexer queries in row order), ctx [W, NL, 128] bf16 (window w's
    gathered keys) -> scores [1, T, NL] fp32; row r is `qsa_sharded.front_scores_nki(q_idx[window rows], ctx[w])`'s,
    w = r // (T / W), bit for bit."""
    T, Hi, Dk = q_idx.shape
    W, NL = ctx.shape[0], ctx.shape[-2]
    out = _pd_kernel("scores_win")(q_idx.reshape(T, Hi * Dk).contiguous(), ctx.reshape(W, NL, Dk).contiguous())
    return out.view(1, T, NL)


def count_stats_ks2_native(cand_all, shard):
    """K_B2 (kv_shards 2): cand_all [2 T, 512] (the "kv" all-gather of the 2 ranks' K_A cand) -> stats [T / 4, 8] fp32
    of this rank's half of R_h in one launch: `qsa_sharded._count_stats_ks2`'s rows (thr, on, G*, quota_0, quota_1,
    0, 0, 0) bit for bit, without the padding to 4 shard slots and the second launch."""
    assert S.KV_SHARDS == 2, S.KV_SHARDS
    T = cand_all.shape[0] // 2
    qoff = (shard.view(1, 1).long() * (T // 4)).to(torch.int32)
    return _pd_kernel("count_ks2")(cand_all.contiguous(), qoff)


def tie_col_bound(g_star, on, shard):
    """g_star [N, 1] fp32 (K_B's G*, a true gid), on [N, 1] bool -> [N, 1] fp32: the last local column of this shard
    whose true gid is <= G* (local order = gid order within a shard), -1 when not on. K_C2 keeps a tie x == thr iff its
    column is <= this bound: exactly K_C's first `quota` ties (qsa_front_pd_nki). Exact int32 math (gids < 2^17)."""
    g = g_star.to(torch.int32)
    lb = (S.GPB * S.KV_SHARDS).bit_length() - 1
    a = torch.bitwise_right_shift(g, lb)                                 # gid // (8 KV_SHARDS)
    sp = torch.bitwise_and(torch.bitwise_right_shift(g, 3), S.KV_SHARDS - 1)  # G*'s owner shard
    b = torch.bitwise_and(g, S.GPB - 1)
    s = shard.view(1, 1).to(torch.int32)
    tail = torch.where(sp == s, b, torch.where(sp > s, torch.full_like(b, S.GPB - 1), torch.full_like(b, -1)))
    lstar = a * S.GPB + tail
    return torch.where(on, lstar, torch.full_like(lstar, -1)).to(torch.float32)


def group_bias_lean(scores, st, form=None):
    """K_C2: scores [B, Tq, NL] fp32, st [B * Tq, 8] (thr, on, lstar, og, nvl, 8 s, 0, 0) (lstar: `tie_col_bound`) ->
    the masked kernel's group bias [B, Tq, NL] bf16, `qsa_sharded.group_bias_scores_nki`'s output bit for bit. form:
    "act" / "dve" (default LEAN_BIAS)."""
    B, Tq, NL = scores.shape
    out = _pd_kernel(f"bias_{form or LEAN_BIAS}")(scores.reshape(B * Tq, NL).contiguous(), st.contiguous())
    return out.view(B, Tq, NL)


def lean_stats(stats, positions, shard, nvl, s8):
    """K_B's gathered stats [T, 8] (thr, on, G*, quotas ...) -> K_C2's st [T, 8] (thr, on, lstar, og, nvl, 8 s, 0, 0)."""
    T = stats.shape[0]
    lstar = tie_col_bound(stats[:, 2:3], stats[:, 1:2] > 0.5, shard)
    og = S.open_group_local(positions, shard).reshape(T, 1)
    z = torch.zeros_like(nvl)
    return torch.cat([stats[:, 0:2], lstar, og, nvl, s8, z, z], dim=-1)


def _gathered_stats(stats_q, ag_tp, T: int):
    """The TP all-gather of the count rows -> stats [T, 8] (TP rank order = row order), materialised in HBM on the
    device (`gdn.fusion_barrier`, bit for bit): at T 2048 neuronx-cc placed the gathered rows in PSUM and a select read
    two of its columns from PSUM in one instruction (NCC_IBVF027, j194)."""
    stats = ag_tp(stats_q).reshape(T, 8)
    return stats if stats.device.type == "cpu" else G.fusion_barrier(stats)


def select_chunk(scores, positions, shard, tp_rank, ag, ag_tp, local="local", form=None, parts=False):
    """The chunk front's selection from the scores [1, T, NL] of all T rows (positions [1, T]: each row's own): K_A
    (`local`: "local" K_A or "local_pf" K_A') once, the "kv" all-gather, K_B2, the TP all-gather, `lean_stats`, K_C2
    -> the group bias [1, T, NL] bf16 (parts: (cand, this rank's stats, st, gb))."""
    B, Tq, NL = scores.shape
    T = B * Tq
    nvl, s8 = S.front_aux(positions, shard, NL)
    cand = S.local_topk512_nki(scores, nvl, s8, tp_rank, kernel=local)
    ca = ag(cand).reshape(S.KV_SHARDS * T, S.K_SEL)
    stats_q = count_stats_ks2_native(ca, shard)
    stats = _gathered_stats(stats_q, ag_tp, T)
    st = lean_stats(stats, positions, shard, nvl, s8)
    gb = group_bias_lean(scores, st, form)
    return (cand, stats_q, st, gb) if parts else gb


def prefill_front_chunk_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, window: int,
                             kv_once: bool = True):
    """The chunk front's projection piece (step 1 + 2 of the module docstring): per window w, in order,
    `qsa_sharded._project_write` (k / v deferred with kv_once) and the compressed-key gather; then one `write_kv`.
    -> q [T, Hq, D], gate, q_idx [T, 4, 128], ctx [W, NL, 128] (the windows' gathered keys; dense regime: a
    [1, 1, 1] placeholder)."""
    T = x.shape[0]
    W = T // window
    assert T == W * window, (T, window)
    qs, gates, qis, ctxs, kvs = [], [], [], [], []
    C = block_table.shape[-1] * S.TOK_PER_SB
    for wi in range(W):
        rs = slice(wi * window, (wi + 1) * window)
        pw = positions[rs]
        p = pw.view(1, window)
        lbt = block_table[wi].view(1, -1)
        se = seq_end[wi:wi + 1]
        pr = S._project_write(x[rs], w, cache, rope_tab, pw, p, lbt, kv_shard, p < se.view(1, 1), p[:, 0] // Q.RATIO,
                              window // Q.RATIO + 1, se.view(1), defer_kv=kv_once)
        qs.append(pr[0])
        gates.append(pr[1])
        qis.append(pr[2])
        if kv_once:
            kvs.append(pr[3])
        if not S.dense(C):  # gathered right after this window's writes, as the window front gathers it
            ctxs.append(Q.gather_context(cache["comp"], lbt))
    if kv_once:
        S.write_kv(cache, kvs)
    ctx = torch.cat(ctxs, 0) if ctxs else torch.zeros(1, 1, 1, dtype=x.dtype, device=x.device)
    return torch.cat(qs, 0), torch.cat(gates, 0), torch.cat(qis, 0), ctx


def prefill_front_chunk_scores(q_idx, ctx, block_table, *, window: int):
    """K_SW over the chunk's rows (step 3) -> scores [1, T, NL] fp32; dense regime: a [1, T, 1] zero placeholder.
    Needs `chunk_front_ok`."""
    T = q_idx.shape[0]
    if S.dense(block_table.shape[-1] * S.TOK_PER_SB):
        return torch.zeros(1, T, 1, dtype=torch.float32, device=q_idx.device)
    NL = ctx.shape[-2]
    if not chunk_front_ok(T, window, NL):
        raise ValueError(f"prefill_front_chunk: T {T} = {T // window} x {window} rows, NL {NL} is not a chunk front "
                         f"shape")
    return front_scores_win_nki(q_idx, ctx)


def prefill_front_chunk_select(scores, positions, block_table, kv_shard, tp_rank, *, ag, ag_tp,
                               select_impl: str = "nki_pf", form=None):
    """The chunk front's selection (step 4: `select_chunk` with K_A or K_A' by `pf_route`) -> groups [1, T, NL] (the
    group bias; dense regime: the placeholder), valid (placeholder)."""
    T = positions.shape[0]
    groups, valid = S._dummy_selection(1, T, positions.device)
    if S.dense(block_table.shape[-1] * S.TOK_PER_SB):
        return groups, valid
    local = S.pf_route(S.SELECT_LOCAL[select_impl], scores.shape[-1])
    return select_chunk(scores, positions.view(1, T), kv_shard, tp_rank, ag, ag_tp, local, form), valid


def prefill_front_chunk(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, ag_tp, tp_rank,
                        window: int, select_impl: str = "nki_pf", kv_once: bool = True, form=None,
                        with_qidx: bool = False, with_scores: bool = False):
    """The varlen window step's QSA front as one chunk front (module docstring): x [T, 2560], positions [T], seq_end
    [W], block_table [W, C / (32 kv_shards)] (window w = rows [w window, (w + 1) window), program.py's window mode).
    -> q [T, Hq, D], gate, groups [1, T, NL] (the group bias; dense regime: placeholders), valid: the served window
    front's concatenated outputs (program.py's kv_once branch: 4 x `qsa_sharded.prefill_front(defer_kv=True)`,
    `write_kv`, the cats); with_qidx adds q_idx [T, 4, 128]; with_scores adds the scores [1, T, NL] fp32 (the bench's
    rank-pair check). kv_once False: every window writes its own k / v in its projection (the served "window" form).
    select_impl: the engine's qsa_select ("nki" K_A, "nki_pf" K_A'). Needs `chunk_front_ok` (sparse regime). The
    composition of `prefill_front_chunk_proj`, `_scores` and `_select` (program.py's chunk front stages)."""
    q, gate, q_idx, ctx = prefill_front_chunk_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard,
                                                   window=window, kv_once=kv_once)
    scores = prefill_front_chunk_scores(q_idx, ctx, block_table, window=window)
    groups, valid = prefill_front_chunk_select(scores, positions, block_table, kv_shard, tp_rank, ag=ag, ag_tp=ag_tp,
                                               select_impl=select_impl, form=form)
    out = (q, gate, groups, valid)
    if with_qidx:
        out += (q_idx,)
    if with_scores:
        out += (scores,)
    return out


# ----------------------------------------------------------------------------- startup self-test (plan 53)
def _pd_host_case(T: int, NL: int, seed: int = 53):
    """Host inputs of `front_pd_self_test` (kv_shards 2): per shard s the scores [1, T, NL] (`front_test_scores`,
    salt by shard) at `front_test_positions`; K_A's stable local top-512 of both heads' rows with the kernels' gid4
    tags (the "kv" all-gather inputs cand_all [2 T, 512] per head, gids as K_A writes them); the counting reference
    (thr, on, G*, quota_0, quota_1) of all T rows on the true gids."""
    pos = S.front_test_positions(T, NL).view(1, T)
    Th = T // 2
    sc, masked, lv, lg_true, cand = [], [], [], [], []
    for s in range(S.KV_SHARDS):
        st_ = torch.tensor([s])
        x = S.front_test_scores(T, NL, torch.tensor([float(seed + 101 * s)]))
        m = S._masked_values(x, pos, st_, kernel_tags=True)
        heads_v, heads_g, heads_c = [], [], []
        for h in range(2):
            v, li = S._topk_stable_vi32(m[:, h * Th:(h + 1) * Th], S.K_SEL)
            li = li.long()
            gtrue = S.local_group_ids(NL, st_, "cpu")[li].float()
            g4 = S.ka_gids(NL, st_, "cpu")[li].float()
            heads_v.append(v)
            heads_g.append(gtrue)
            heads_c.append(torch.stack([v[0], g4[0]], 0))                # [2, Th, 512]: K_A's cand of head h
        sc.append(x)
        masked.append(m)
        lv.append(torch.cat(heads_v, 1))                                 # [1, T, 512] (rows R_0 then R_1)
        lg_true.append(torch.cat(heads_g, 1))
        cand.append(heads_c)
    cand_all = [torch.cat([cand[s][h].reshape(T, S.K_SEL) for s in range(S.KV_SHARDS)], 0).contiguous()
                for h in range(2)]
    cv, cg = torch.cat(lv, -1), torch.cat(lg_true, -1)                   # [1, T, 2 x 512] shard-major
    thr, on, g_star = S.count_threshold(cv, cg, 16)
    quota = [Q._count((lv[s] == thr) & on & (lg_true[s] <= g_star)) for s in range(S.KV_SHARDS)]
    return dict(pos=pos, scores=sc, masked=masked, cand_all=cand_all, thr=thr, on=on, g_star=g_star, quota=quota)


def front_pd_self_test(device, NL: int, T: int = 2048, window: int = 512, shard: int = 1, forms=("act",),
                       compile_fn=None, log=print, strict: bool = True, comp_dtype=torch.bfloat16) -> dict:
    """Device startup check of the chunk front's new kernels (qsa_front_pd_nki) at T rows (window rows per window) and
    NL local groups, kv_shards 2, against the kernels they replace, bit for bit (plan 53's j194 / j208 check):
      K_SW:  every window's rows = K_S's (`front_scores_nki`) on that window's keys, and the host's fp32
             `indexer_scores` (`front_test_qk`'s exact dots), one region building queries and keys in-graph;
      K_B2:  = `_count_stats_ks2` (the padded K_B, twice) on the same candidates (all 8 columns, both shards, both
             heads), and the host's `count_threshold` / quotas (thr bits, on, G* where on, quota_0 / quota_1);
      K_C2:  each form in `forms` = K_C (`group_bias_scores_nki`) with the row's own stats (K_C: quota, K_C2:
             `tie_col_bound` of G*), shard `shard`, and K_C = the host's `group_bias(_mask_from(...))`.
    Inputs (`_pd_host_case`): `front_test_scores` per shard (exact ties at the top on a quarter / half of the columns,
    all-<=0 rows with exact zeros, all-equal rows), `front_test_positions` (fewer than 512 visible groups, 511 / 512 /
    513, open groups on every shard). -> {kernel: "pass" | "FAIL ..."} (+ "stats"); strict: RuntimeError naming both
    sides on the first failure."""
    import gc

    assert S.KV_SHARDS == 2, S.KV_SHARDS
    cf = compile_fn or (lambda f: f)
    W = T // window
    res, info = {}, {}

    def fail(name, what, got, want):
        msg = f"FAIL {what}:\n  kernel:    {got}\n  reference: {want}"
        res[name] = msg
        log(f"qsa chunk front self-test {name} (rows {T}, groups {NL}) {msg}")
        if strict:
            raise RuntimeError(f"qsa chunk front self-test failed ({name}; rows {T}, groups {NL}): {msg}")

    def section(name, body):  # each check on its own: an error (compile, launch) fails that check only
        try:
            body()
        except Exception as e:  # noqa: BLE001
            if strict and isinstance(e, RuntimeError) and "self-test failed" in str(e):
                raise
            fail(name, f"error {type(e).__name__}: {str(e)[:1500]}", None, None)
        gc.collect()

    # ---- K_SW
    def sw(salt):
        q, _ = S.front_test_qk(T, NL, salt, comp_dtype=comp_dtype)
        ctx = torch.cat([S.front_test_qk(window, NL, salt + float(7 * (wi + 1)), comp_dtype=comp_dtype)[1]
                         for wi in range(W)], 0)
        per = torch.cat([S.front_scores_nki(q[wi * window:(wi + 1) * window], ctx[wi:wi + 1]) for wi in range(W)], 1)
        return q, ctx, front_scores_win_nki(q, ctx), per

    def check_sw():
        outs = cf(sw)(torch.tensor([float(NL % 89 + 3)], dtype=torch.float32).to(device))
        q, ctx, sp, sk = (t.cpu() for t in outs)
        del outs
        bad = sp.view(torch.int32) != sk.view(torch.int32)
        host = torch.cat([Q.indexer_scores(q[None, wi * window:(wi + 1) * window], ctx[wi:wi + 1])
                          for wi in range(W)], 1)
        badh = sp.view(torch.int32) != host.view(torch.int32)
        if bool(bad.any()):
            _, r, c = (int(i) for i in bad.nonzero()[0])
            fail("K_SW", f"vs K_S, {int(bad.sum())} entries differ (row {r}, group {c})", sp[0, r, c].item(),
                 sk[0, r, c].item())
        elif bool(badh.any()):
            _, r, c = (int(i) for i in badh.nonzero()[0])
            fail("K_SW", f"vs the host fp32 scores, {int(badh.sum())} entries differ (row {r}, group {c})",
                 sp[0, r, c].item(), host[0, r, c].item())
        else:
            res["K_SW"] = "pass"

    section("K_SW", check_sw)
    hc = _pd_host_case(T, NL)
    Th, RQ = T // 2, T // 4
    info["on_rows"] = int(hc["on"].sum())
    info["tied_quota_rows"] = int(((hc["quota"][shard] > 0) & hc["on"]).sum())

    # ---- K_B2
    def kb(ca, sh):
        return count_stats_ks2_native(ca, sh), S._count_stats_ks2(ca, sh)

    def check_kb():
        kbf = cf(kb)
        for h in range(2):
            ca = hc["cand_all"][h].to(device)
            for s in range(S.KV_SHARDS):
                a, b = (t.cpu() for t in kbf(ca, torch.tensor([s], dtype=torch.int64).to(device)))
                rows = slice(h * Th + s * RQ, h * Th + (s + 1) * RQ)
                want = torch.cat([hc["thr"][0, rows], hc["on"][0, rows].float(), hc["g_star"][0, rows],
                                  hc["quota"][0][0, rows], hc["quota"][1][0, rows]], dim=-1)
                onr = hc["on"][0, rows, 0]
                d_kb = (a.view(torch.int32) != b.view(torch.int32)).any(-1)
                d_host = ((a[:, 0].view(torch.int32) != want[:, 0].view(torch.int32)) | (a[:, 1] != want[:, 1])
                          | (onr & (a[:, 2] != want[:, 2])) | (a[:, 3:5] != want[:, 3:5]).any(-1)
                          | (a[:, 5:] != 0).any(-1))
                if bool(d_kb.any()):
                    r = int(d_kb.nonzero()[0])
                    return fail("K_B2", f"vs the padded K_B, head {h} shard {s}: {int(d_kb.sum())} rows differ "
                                        f"(row {r})", a[r].tolist(), b[r].tolist())
                if bool(d_host.any()):
                    r = int(d_host.nonzero()[0])
                    return fail("K_B2", f"vs the host count, head {h} shard {s}: {int(d_host.sum())} rows differ "
                                        f"(row {r})", a[r, :5].tolist(), want[r].tolist())
        res["K_B2"] = "pass"

    section("K_B2", check_kb)

    # ---- K_C2 (each form, its own region) vs K_C, the row's own stats
    sh_t = torch.tensor([shard])
    pos = hc["pos"]
    nvl, s8 = S.front_aux(pos, sh_t, NL)
    og = S.open_group_local(pos, sh_t).reshape(T, 1)
    z = torch.zeros_like(nvl)
    thr, on = hc["thr"][0], hc["on"][0]
    st = torch.cat([thr, on.float(), hc["quota"][shard][0], og, nvl, s8, z, z], dim=-1)
    st2 = torch.cat([thr, on.float(), tie_col_bound(hc["g_star"][0], on, sh_t), og, nvl, s8, z, z], dim=-1)
    want = S.group_bias(S._mask_from(hc["masked"][shard], thr[None], on[None], hc["quota"][shard]), og.view(1, T, 1))
    sel = (want == 0).sum(-1)[0]
    info["sel_min"], info["sel_max"] = int(sel.min()), int(sel.max())
    x_d = hc["scores"][shard].to(device)
    ref = {}

    def check_kc():
        gk = cf(S.group_bias_scores_nki)(x_d, st.to(device)).cpu()
        ref["gk"] = gk
        if torch.equal(gk, want):
            res["K_C"] = "pass"
        else:
            rr = (gk != want).any(-1)[0].nonzero().flatten().tolist()
            cols = (gk[0, rr[0]] != want[0, rr[0]]).nonzero().flatten().tolist()
            fail("K_C", f"the reference K_C vs the host bias, rows {rr[:16]} ({int((gk != want).sum())} entries)",
                 (cols[:8], gk[0, rr[0], cols[:8]].tolist()), want[0, rr[0], cols[:8]].tolist())

    def lean_act(x, b2):
        return group_bias_lean(x, b2, "act")

    def lean_dve(x, b2):
        return group_bias_lean(x, b2, "dve")

    def check_lean(f):
        name = f"K_C2_{f}"
        g2 = cf(lean_act if f == "act" else lean_dve)(x_d, st2.to(device)).cpu()
        gk = ref.get("gk", want)  # K_C's output, or the host bias when K_C errored
        if torch.equal(g2, gk):
            res[name] = "pass"
            return
        rr = (g2 != gk).any(-1)[0].nonzero().flatten().tolist()
        cols = (g2[0, rr[0]] != gk[0, rr[0]]).nonzero().flatten().tolist()
        fail(name, f"vs K_C, rows {rr[:16]} ({int((g2 != gk).sum())} entries)",
             (cols[:8], g2[0, rr[0], cols[:8]].tolist()), gk[0, rr[0], cols[:8]].tolist())

    section("K_C", check_kc)
    for f in forms:
        section(f"K_C2_{f}", lambda f=f: check_lean(f))
    ref.clear()
    res["stats"] = info
    log(f"qsa chunk front self-test (rows {T}, window {window}, groups {NL}, shard {shard}): "
        f"{ {k: v if k == 'stats' else v[:4] for k, v in res.items()} }")
    return res


# ----------------------------------------------------------------------------- chunk back (plan 70 S1)
# One union kernel set per layer over the step's W windows (`qsa_union_pd_nki` module docstring "Windows"): window w's
# rows take tiles [w NTw, (w + 1) NTw), so every row's tile, union, trips and their order are the window back's, and
# its o / m / l are bit for bit; then one cross-shard merge on the chunk's rows, one barrier copy and one o_proj.
# The engine's build (qsa_sharded.UNION_PD_KT / _VARIANT / _OOB), kv_shards from qsa_sharded.KV_SHARDS.
CHUNK_OPROJ = "chunk"   # the output projection: "chunk" one o_proj over the T rows (j265: M 2080 bitwise 4 x 512 on
#                         the device), "window" one per window (plan 70's named fallback if a GEMM's K-split moves)


def chunk_geometry(T: int, W: int):
    """(Tw, NTw, NTP): rows per window, its 10-row tiles (the last holds Tw - 10 (NTw - 1) rows), the chunk's tiles
    W NTw (even: the kernels' LNC2 split)."""
    Tw = T // W
    NTw = -(-Tw // UP.TR)
    if T != W * Tw or (W * NTw) % 2:
        raise ValueError(f"chunk back: T {T} = {W} windows of {Tw} rows needs an even number of 10-row tiles")
    return Tw, NTw, W * NTw


def chunk_glue(q12, lbt, positions, gb, shard, W: int, shards: int | None = None, k_scale: float = 1.0):
    """`qsa_union_pd.union_glue` for W windows: q12 [T, 12, D] (window-major rows), lbt [W, LB] (window w's local
    table), positions [T] (window w's rows consecutive), gb [T, NL] (the group bias) -> gb [T, NL] bf16, lbt [W, LB]
    int32, q [NTP, 120 * 256] bf16 (scaled by k_scale/16; window w's rows at tiles w NTw .., its last tile's rows past
    Tw zero), pbase [1, W] fp32 (prel of window w's row 0 - 10 w NTw: exact, |values| < 2^24)."""
    shards = shards or S.KV_SHARDS
    T, H, Dh = q12.shape
    Tw, NTw, NTP = chunk_geometry(T, W)
    qs = (q12 * (k_scale / math.sqrt(Dh))).to(q12.dtype)                 # 1/16: exact in bf16 when k_scale == 1.0
    pad = NTw * UP.TR - Tw
    if pad:
        qs = torch.cat([qs.view(W, Tw, H, Dh), torch.zeros(W, pad, H, Dh, dtype=qs.dtype, device=qs.device)], 1)
    p0 = positions.reshape(W, Tw)[:, 0].to(torch.int32)
    off = torch.arange(W, dtype=torch.int32, device=p0.device) * (UP.TR * NTw)
    pbase = (p0 - shard.reshape(1).to(torch.int32) * Q.BLOCK_SIZE - off).to(torch.float32).view(1, W)
    return (gb.reshape(T, -1).to(torch.bfloat16).contiguous(), lbt.reshape(W, -1).to(torch.int32).contiguous(),
            qs.reshape(NTP, UP.PR * Dh), pbase)


def union_kernel_outputs_chunk(q12, k_pool, v_pool, lbt, positions, gb, shard, W: int, shards: int | None = None,
                               kt: int | None = None, kernels=None, variant: str | None = None,
                               oob: str | None = None, seq_end=None, pad_form: str | None = None,
                               k_scale: float = 1.0):
    """glue + window-aware prep + plan + the attention over the W windows -> the kernel's o [NTP + s, 120 * 256], m, l
    [NTP + s, 120] (fp32; `qsa_union_pd.union_kernel_outputs`'s contract on the chunk's tiles). Defaults: the
    engine's build. seq_end [W] (plan 62 (g), qsa_sharded.UNION_PAD_ROWS): window w's rows at positions >= seq_end[w]
    select nothing (`qsa_union_pd.pad_rows_unselected`, the window back's own helper), so no pad row sets a real row's
    tile union; None: every row as given. pad_form: the mask's form (`qsa_union_pd.PAD_MASK_FORM`, None: its
    value)."""
    shards = shards or S.KV_SHARDS
    kt = kt or S.UNION_PD_KT
    K = kernels or UP.union_kernels()
    g, lb, qx, pbase = chunk_glue(q12, lbt, positions, gb, shard, W, shards, k_scale=k_scale)
    if seq_end is not None:
        g = UP.pad_rows_unselected(g, positions, seq_end, form=pad_form)
    rec, ucnt = K["qsa_union_prep_pd"](g, lb)
    recG, metaF, Vf, n_iter = K["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(shards, kt, q12.device))
    return K["qsa_union_attn_pd"](qx, k_pool, v_pool, recG, metaF, Vf, n_iter,
                                  UP.variant_arg(variant or S.UNION_PD_VARIANT, q12.device, oob or S.UNION_PD_OOB))


def chunk_real_rows(x, T: int, W: int):
    """Rows of the chunk's tiles (row 10 t + r of tile t) [>= 10 NTP, ...] -> the windows' real rows [T, ...]
    (window w's row i at 10 w NTw + i): a strided view."""
    Tw, NTw, NTP = chunk_geometry(T, W)
    return x[:NTP * UP.TR].reshape((W, NTw * UP.TR) + tuple(x.shape[1:]))[:, :Tw].reshape((T,) + tuple(x.shape[1:]))


def union_merge_chunk(o, m, l, T: int, W: int, ag, rs, dtype, out_barrier: bool = UP.PD_OUT_BARRIER,
                      v_scale: float = 1.0):
    """`qsa_union_pd.union_merge` on the chunk: `qsa_sharded._merge` on every row of the kernel's tiles (views; the
    merge is row-wise), the windows' real rows (`chunk_real_rows`) in dtype [T, hl, D], then (device, out_barrier)
    one NKI HBM copy."""
    N = o.shape[0] * UP.TR
    out = S._merge(m.view(N, UP.HQ), l.view(N, UP.HQ), o.view(N, UP.HQ, UP.D), ag, rs)
    out = chunk_real_rows(out, T, W)
    if v_scale != 1.0:
        out = out * v_scale
    out = out.to(dtype)
    if out_barrier and G._HBM_COPY is not None and out.device.type != "cpu":
        out = G.fusion_barrier(out)
    return out


def chunk_operands(gmask, lbt, positions, shard):
    """`qsa_sharded._union_operands` for W windows: gmask [.., T, NL] (the front's group bias, or a bool mask: with
    each row's open group), lbt [W, LB], positions [T] -> gb [T, NLp] bf16, lbt [W, NLp / 8], padded to
    `union_pd_width(NL)` local groups (unselected, the NULL block)."""
    T = positions.numel()
    W, LB = lbt.shape[0], lbt.shape[-1]
    NL = LB * S.GPB
    NLp = S.union_pd_width(NL)
    if gmask.dtype == torch.bool:
        gmask = S.group_bias(gmask.reshape(1, T, NL), UP.open_group_local_ks(positions.view(1, T), shard,
                                                                             S.KV_SHARDS))
    gb = gmask.reshape(T, NL).to(torch.bfloat16)
    lbt = lbt.reshape(W, LB)
    if NLp != NL:
        gb = torch.cat([gb, torch.full((T, NLp - NL), S.GROUP_BIAS, dtype=gb.dtype, device=gb.device)], 1)
        lbt = torch.cat([lbt, torch.zeros(W, NLp // S.GPB - LB, dtype=lbt.dtype, device=lbt.device)], 1)
    return gb, lbt


def chunk_half(lbt, positions, gb, shards: int, half: int):
    """`qsa_union_pd.half_operands` for W windows (plan 60's key halves): lbt [W, LB] -> columns [:, :LB / 2] or
    [:, LB / 2:]; positions [T] (half 1: shifted by 32 shards LB / 2, every window alike); gb [T, NL] -> columns."""
    LBh, NLh = lbt.shape[-1] // 2, gb.shape[-1] // 2
    assert lbt.shape[-1] % 2 == 0 and NLh <= UP.MAX_NL, f"two key halves of {gb.shape[-1]} groups: each <= {UP.MAX_NL}"
    if half == 0:
        return lbt[:, :LBh], positions, gb[:, :NLh]
    return lbt[:, LBh:], positions - Q.BLOCK_SIZE * shards * LBh, gb[:, NLh:]


def chunk_output(attn, gate, o_w, W: int, oproj: str | None = None):
    """gate and o_proj (`qsa.qsa_output`) on the chunk's attention [T, hl, D]: one projection over the T rows
    (CHUNK_OPROJ "chunk") or one per window ("window")."""
    if (oproj or CHUNK_OPROJ) == "chunk":
        return Q.qsa_output(attn, gate, o_w)
    Tw = attn.shape[0] // W
    return torch.cat([Q.qsa_output(attn[i * Tw:(i + 1) * Tw], gate[i * Tw:(i + 1) * Tw], o_w) for i in range(W)], 0)


def chunk_back_ok(C: int, attn_impl: str) -> bool:
    """The chunk back's one-pass kernels serve context bucket C (`qsa_sharded.union_pd_ok`, impl union_pd); elsewhere
    `prefill_back_chunk` runs the window backs (dense and masked-scan buckets) and `union_pd_split` buckets take
    `prefill_back_chunk_h0` / `_h1`."""
    return attn_impl == "union_pd" and S.union_pd_ok(C)


def chunk_back_attn(q, groups, cache, positions, block_table, kv_shard, *, ag, rs, W: int, seq_end=None,
                    pad_form: str | None = None):
    """The chunk back's attention at a one-pass bucket: q [T, hl, D], groups [1, T, NL], positions [T], block_table
    [W, LB] -> [T, hl, D] in q's dtype (the window backs' `attention_union_pd` rows, concatenated; seq_end [W]: each
    window's pad rows masked, `union_kernel_outputs_chunk`, in pad_form)."""
    T = q.shape[0]
    pos = positions.reshape(T)
    gb, lb = chunk_operands(groups, block_table.reshape(W, -1), pos, kv_shard)
    assert gb.shape[-1] <= S.UNION_PD_MAX_NL, f"chunk back: {gb.shape[-1]} groups in one pass (split: h0 / h1)"
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    o, m, l = union_kernel_outputs_chunk(S._gather_q(q, ag), cache["k"], cache["v"], lb, pos, gb, kv_shard, W,
                                         seq_end=None if seq_end is None else seq_end.reshape(W), pad_form=pad_form,
                                         k_scale=ks)
    return union_merge_chunk(o, m, l, T, W, ag, rs, q.dtype, v_scale=vs)


def prefill_back_chunk(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, window: int,
                       attn_impl: str = "union_pd", oproj: str | None = None, seq_end=None,
                       pad_form: str | None = None):
    """The varlen window step's QSA back as one chunk back: q [T, hl, D], gate, groups [1, T, NL] (the front's group
    bias), positions [T], block_table [W, C / (32 kv_shards)] -> [T, 2560], program.py's window back (per window
    `qsa_sharded.prefill_back`, the cat) row for row. At a `chunk_back_ok` bucket: the KV head's q in one gather, one
    union kernel set over the W windows, one merge, one barrier copy, one o_proj (`chunk_output`); elsewhere the
    window backs (the split buckets' chunk back: `prefill_back_chunk_h0` / `_h1`, a region each). seq_end [W] (plan
    62 (g), the engine passes it with qsa_sharded.UNION_PAD_ROWS): the windows' pad rows select nothing, as in the
    window backs (`qsa_sharded.prefill_back`'s seq_end: the union back only); the split halves take it in
    `prefill_back_chunk_h0` / `_h1` (as `qsa_sharded.prefill_back_h0` / `_h1`). pad_form: the chunk back's mask form
    (`qsa_union_pd.PAD_MASK_FORM`, None: its value)."""
    T = q.shape[0]
    W = T // window
    C = block_table.shape[-1] * S.TOK_PER_SB
    if not chunk_back_ok(C, attn_impl):
        return torch.cat([S.prefill_back(q[sl], gate[sl], groups[:, sl], valid[:, sl], cache, positions[sl],
                                         block_table[i], kv_shard, o_w, ag=ag, rs=rs, attn_impl=attn_impl,
                                         **({} if seq_end is None else {"seq_end": seq_end.reshape(W)[i:i + 1]}))
                          for i, sl in ((i, slice(i * window, (i + 1) * window)) for i in range(W))], 0)
    attn = chunk_back_attn(q, groups, cache, positions, block_table, kv_shard, ag=ag, rs=rs, W=W, seq_end=seq_end,
                           pad_form=pad_form)
    return chunk_output(attn, gate, o_w, W, oproj)


def _chunk_pad_mask(gb, pos, seq_end, W: int, form: str | None = None):
    """Plan 62 (g) on the chunk's full-width bias gb [T, NL] at the rows' own positions [T], before any key-half split
    (half 1's positions are shifted): window w's rows at positions >= seq_end[w] select nothing (`qsa_union_pd.
    pad_rows_unselected`, as `union_half_outputs` does for one window, in form); None: gb as given."""
    return gb if seq_end is None else UP.pad_rows_unselected(gb, pos, seq_end.reshape(W), form=form)


def prefill_back_chunk_h0(q, groups, cache, positions, block_table, kv_shard, *, ag, window: int, seq_end=None,
                          pad_form: str | None = None):
    """The chunk back's first region at a `union_pd_split` bucket (plan 60's key halves, one region per half): the KV
    head's q and key half 0's chunk kernels at C / 2's one-pass shapes -> (q12 [T, 12, D], o0, m0, l0: the padded
    partials), each a region output (`qsa_sharded.prefill_back_h0` over the W windows). seq_end [W] (plan 62 (g)):
    the windows' pad rows masked on the full-width bias before the split (`_chunk_pad_mask`, in pad_form)."""
    T = q.shape[0]
    W = T // window
    pos = positions.reshape(T)
    gb, lbt = chunk_operands(groups, block_table.reshape(W, -1), pos, kv_shard)
    gb = _chunk_pad_mask(gb, pos, seq_end, W, pad_form)
    q12 = S._gather_q(q, ag)
    ks = Q.KV_K_SCALE if cache["k"].dtype == Q.FP8 else 1.0
    if ks != 1.0:
        q12 = (q12.float() * ks).to(q12.dtype)
    lb, p, g = chunk_half(lbt, pos, gb, S.KV_SHARDS, 0)
    return (q12,) + tuple(union_kernel_outputs_chunk(q12, cache["k"], cache["v"], lb, p, g, kv_shard, W))


def chunk_h1_attn(q12, o0, m0, l0, groups, cache, positions, block_table, kv_shard, *, ag, rs, W: int,
                  seq_end=None, pad_form: str | None = None):
    """Key half 1's chunk kernels, the exact join with half 0's partials (`qsa_union_pd.merge_halves`) and the merge
    -> the attention [T, hl, D] in q12's dtype. seq_end, pad_form: `prefill_back_chunk_h0`'s (the same rows masked)."""
    T = q12.shape[0]
    pos = positions.reshape(T)
    gb, lbt = chunk_operands(groups, block_table.reshape(W, -1), pos, kv_shard)
    gb = _chunk_pad_mask(gb, pos, seq_end, W, pad_form)
    lb, p, g = chunk_half(lbt, pos, gb, S.KV_SHARDS, 1)
    vs = Q.KV_V_SCALE if cache["v"].dtype == Q.FP8 else 1.0
    o, m, l = UP.merge_halves(o0, m0, l0, *union_kernel_outputs_chunk(q12, cache["k"], cache["v"], lb, p, g,
                                                                     kv_shard, W))
    return union_merge_chunk(o, m, l, T, W, ag, rs, q12.dtype, v_scale=vs)


def prefill_back_chunk_h1(q12, o0, m0, l0, gate, groups, cache, positions, block_table, kv_shard, o_w, *, ag, rs,
                          window: int, oproj: str | None = None, seq_end=None, pad_form: str | None = None):
    """The chunk back's second region (plan 60's split): `chunk_h1_attn`, then the gate and o_proj -> [T, 2560]
    (`qsa_sharded.prefill_back_h1` over the W windows; seq_end, pad_form: `prefill_back_chunk_h0`'s)."""
    W = q12.shape[0] // window
    attn = chunk_h1_attn(q12, o0, m0, l0, groups, cache, positions, block_table, kv_shard, ag=ag, rs=rs, W=W,
                         seq_end=seq_end, pad_form=pad_form)
    return chunk_output(attn, gate, o_w, W, oproj)


# ----------------------------------------------------------------------------- chunk back startup self-test
PAD_ROWS_REAL = (31, 7, 0)  # plan 62 (g): the partial windows' real rows (`chunk_pad_case`)
PAD_SEEDS = (7919, 7927, 7933)  # the partial-window case's picks (`chunk_pad_bits`): real rows, pads A, pads B
CHUNK_REPS = 8           # runs of each chunk region in the repeatability check (plan 62's b83916d: R = 8)
CHUNK_SEED = 7070


def _ibits(t):
    """A tensor's bit patterns (floats as same-width ints: NaN payloads and signed zeros count)."""
    t = t.contiguous()
    if not t.is_floating_point():
        return t
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def bits_equal(a, b) -> bool:
    return tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and torch.equal(_ibits(a), _ibits(b))


def differing_rows(a, b):
    """Row indices (dim 0) where a and b (same shape and dtype) differ in any bit."""
    return (_ibits(a) != _ibits(b)).reshape(a.shape[0], -1).any(-1).nonzero().flatten()


def repeat_check(run, args, reps: int, what: str, first=None) -> int:
    """b83916d's repeatability check: run(*args) `reps` times in all (`first`: run 0's outputs, already made); every
    output (a tensor or a tuple of them) bit for bit run 0's. Raises RuntimeError naming the first differing run,
    output and rows. -> runs compared."""
    def host(o):
        return tuple(t.cpu() for t in (o if isinstance(o, (tuple, list)) else (o,)))

    ref = host(first) if first is not None else host(run(*args))
    for n in range(1, reps):
        for i, (a, b) in enumerate(zip(host(run(*args)), ref)):
            if not bits_equal(a, b):
                bad = differing_rows(a, b) if a.shape == b.shape and a.dtype == b.dtype else torch.tensor([-1])
                raise RuntimeError(f"qsa chunk back self-test failed ({what}): run {n} output {i} differs from run 0 "
                                   f"on {bad.numel()} rows (first {bad[:8].tolist()})")
    return reps


def chunk_cases(T: int, W: int, C: int, split: bool):
    """(name, window starts, one table) of the chunk back self-test at context C. One pass: "segments" (W requests at
    distinct depths near the bucket top, tables of their own: per-window pbase and table) and "chunk" (one request's
    W consecutive windows ending at C - 3, one table). Two halves: "mixed" (window 0 straddling C / 2, 1 shallow, 2
    in half 1, 3 at the bucket top; own tables) and "straddle" (one request's windows across C / 2, one table)."""
    Tw = T // W
    if not split:
        return (("segments", [C - Tw - (W - w) * 1009 for w in range(W)], False),
                ("chunk", [C - T - 3 + w * Tw for w in range(W)], True))
    H = C // 2
    mixed = [H - Tw // 2 + 7, H - Tw - 1003, 11 * C // 16 - Tw, C - Tw][:W]
    mixed += [C - Tw - 3 * w for w in range(len(mixed), W)]
    return (("mixed", mixed, False), ("straddle", [H - T // 2 + w * Tw for w in range(W)], True))


def chunk_pad_case(T: int, W: int, C: int):
    """(window starts, real rows per window) of the partial-window case (plan 62 (g)'s pad mask) at one-pass context
    C: W requests at distinct depths, tables of their own; window 0 full, the others PAD_ROWS_REAL's tails (31: j244's
    request 2; 7; 0: an all-pad window), cycled. W = 1: a 31-row tail."""
    Tw = T // W
    n = ([Tw] + list(PAD_ROWS_REAL) * W)[:W] if W > 1 else [PAD_ROWS_REAL[0]]
    return [C - Tw - (W - w) * 1013 for w in range(W)], n


def chunk_case_bits(T: int, W: int, C: int, starts, shard: int, split: bool, shards: int = 2):
    """Selection bits [W, Tw, NL / 8] uint8 of a case's windows (`union_selection`, two halves `halves_selection`,
    per window)."""
    Tw = T // W
    NL = C // (Q.RATIO * shards)
    sh = torch.tensor([shard], dtype=torch.int64)
    selfn = UP.halves_selection if split else UP.union_selection
    bitss = []
    for w, st in enumerate(starts):
        pos = torch.arange(st, st + Tw, dtype=torch.int64).view(1, Tw)
        sel = selfn(pos, sh, NL, shards, seed=CHUNK_SEED + T + C + 31 * w)
        bitss.append(UP._pack_mask(UP.group_bias_ks(sel, pos, sh, shards) == 0))
    return torch.stack(bitss)


def chunk_pad_bits(T: int, W: int, C: int, starts, shard: int, seed: int, shards: int = 2):
    """Selection bits [W, Tw, NL / 8] uint8 of the partial-window case: per row ~512 random complete visible groups
    (`qsa_union_pd._pad_rows_check`'s pads: groups past the real rows' end included), seeded per window. The case's
    real rows and its two pad selections are such picks: unlike the adversarial `union_selection` windows (an empty
    union on the shard, ...), every real row selects, so two pad picks change the tail tile's union order and trips
    and the real rows' pad invariance is a check with teeth (unmasked, the 31-row tail's last tile moves)."""
    Tw = T // W
    NL = C // (Q.RATIO * shards)
    sh = torch.tensor([shard], dtype=torch.int64)
    gid = UP.local_group_ids_ks(NL, sh, shards).long()
    bitss = []
    for w, st in enumerate(starts):
        pos = torch.arange(st, st + Tw, dtype=torch.int64).view(1, Tw)
        vis = 4 * gid[None, :] + 3 <= pos.view(Tw, 1)                   # complete visible groups per row
        r = torch.rand(Tw, NL, generator=torch.Generator().manual_seed(seed + 31 * w))
        sel = vis & (r < 512.0 / vis.sum(-1, keepdim=True).clamp_min(1))
        bitss.append(UP._pack_mask(UP.group_bias_ks(sel, pos, sh, shards) == 0))
    return torch.stack(bitss)


def chunk_case_inputs(T: int, W: int, C: int, starts, one_table: bool, shard: int, nblk: int, g, split: bool,
                      shards: int = 2):
    """Host inputs of one case: q / gate [T, hl, D] bf16, o_w [2560, hl D] bf16, lbt [W, LB] int32, positions [T],
    selection bits [W, Tw, NL / 8] uint8 (`chunk_case_bits`)."""
    Tw = T // W
    LB = C // (Q.BLOCK_SIZE * shards)
    hl = UP.HQ // shards
    base = torch.randint(1, nblk, (LB,), generator=g, dtype=torch.int32)
    lbts, poss = [], []
    for w, st in enumerate(starts):
        lbt = base.clone() if one_table else torch.randint(1, nblk, (LB,), generator=g, dtype=torch.int32)
        if not one_table:
            lbt[1::7] = lbt[0]                                           # repeated blocks
        lbt[LB // 2 - 1 + (0 if one_table else w)] = nblk - 1           # the pool's last block
        lbts.append(lbt)
        poss.append(torch.arange(st, st + Tw, dtype=torch.int64))
    q = (torch.randn(T, hl, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
    gate = torch.randn(T, hl, Q.HEAD_DIM, generator=g).to(torch.bfloat16)
    o_w = (torch.randn(2560, hl * Q.HEAD_DIM, generator=g) * 0.02).to(torch.bfloat16)
    return (q, gate, o_w, torch.stack(lbts), torch.cat(poss),
            chunk_case_bits(T, W, C, starts, shard, split, shards))


def chunk_back_self_test(device, T: int, W: int, contexts, compile_fn=None, log=print, shard: int = 1,
                         reps: int = CHUNK_REPS, pad_rows: bool = False, kv_dtype=torch.bfloat16) -> dict:
    """Device startup check of the chunk back (the window-aware prep / plan and the chunk glue) at the engine's build,
    T rows = W windows, at the widest one-pass context of `contexts` the union back serves (`union_pd_ok`) and at
    its two-half context (`union_pd_split`, 262,144 at kv_shards 2) when served. On each `chunk_cases` case: the
    chunk regions (one pass: `chunk_back_attn` + `chunk_output` in one region; two halves: `prefill_back_chunk_h0` /
    `chunk_h1_attn` + `chunk_output`, a region each) against the served window back (a region per window:
    `qsa_sharded.prefill_back`'s union path, or `prefill_back_h0` / `_h1`'s), bit for bit: the output [T, 2560] and
    the attention before o_proj; then the chunk regions `reps` times in all on the same inputs, every output bit for
    bit run 0's (b83916d). pad_rows (plan 62 (g), the engine's qsa_sharded.UNION_PAD_ROWS): also the partial-window
    case at each context (`chunk_pad_case`: a full window, 31- / 7-row tails, an all-pad window; the two-half
    context through its two regions), the chunk back with each window's seq_end against the window backs (one-pass,
    or `prefill_back_h0` / `_h1`) with theirs, bit for bit; its real rows bitwise again
    under another pad selection (random picks, `chunk_pad_bits`) and its pad rows' attention zero (the mask makes a
    real row's tile union the real rows' alone); then the repeat. With the row form served (`qsa_union_pd.
    PAD_MASK_FORM` "rows"), pad_rows first runs `qsa_union_pd.pad_mask_self_test` (both mask forms bit for bit the
    host's mask at the widest masked width), then every case above in that form. Single-rank stand-in collectives
    (the merge's arithmetic is the engine's); pools of its own. Raises RuntimeError naming the case, the output and
    the first differing rows; returns the statistics."""
    assert S.KV_SHARDS == 2, S.KV_SHARDS
    shards = S.KV_SHARDS
    cf = compile_fn or (lambda f: f)
    Tw, NTw, NTP = chunk_geometry(T, W)
    per = Q.RATIO * shards
    widths = sorted({S.union_pd_width(C // per) * per for C in contexts if S.union_pd_ok(C) or S.union_pd_split(C)})
    one = [C for C in widths if S.union_pd_ok(C)]
    two = [C for C in widths if S.union_pd_split(C)]
    shapes = ([(max(one), False)] if one else []) + ([(max(two), True)] if two else [])
    if not shapes:
        return {}
    ag = lambda t: torch.cat([t] * shards, 0)  # noqa: E731 - single-rank stand-ins of the KV pair's collectives
    rs = lambda t: t[: t.shape[0] // shards] * 1.0  # noqa: E731
    cache = Q.new_cache(max(C // (Q.BLOCK_SIZE * shards) for C, _ in shapes) + 97, 1, device=device, dtype=kv_dtype)
    dv = {k: cache[k] for k in ("k", "v")}
    nblk = dv["k"].shape[0]
    S._fill_pools(dv, compile_fn, names=("k", "v"))
    g = torch.Generator().manual_seed(CHUNK_SEED)

    def unpack(bits):  # [W', Tw, NL / 8] -> the group bias [1, W' Tw, NL]
        return torch.cat([UP._unpack_bias(bits[w]) for w in range(bits.shape[0])], 0)[None]

    def c_one(q, gate, o_w, k, v, lbt, pos, bits, sh):
        attn = chunk_back_attn(q, unpack(bits), {"k": k, "v": v}, pos, lbt, sh, ag=ag, rs=rs, W=W)
        return chunk_output(attn, gate, o_w, W), attn

    def w_one(q, gate, o_w, k, v, lbt, pos, bits, sh):  # `qsa_sharded.prefill_back`'s union path, one window
        attn = S.attention_union_pd(q[None], {"k": k, "v": v}, lbt.view(1, -1), pos.view(1, -1), unpack(bits[None]),
                                    sh, ag, rs)[0]
        return Q.qsa_output(attn, gate, o_w), attn

    def c_pad(q, gate, o_w, k, v, lbt, pos, bits, sh, seq):  # the chunk back with the windows' pad mask
        attn = chunk_back_attn(q, unpack(bits), {"k": k, "v": v}, pos, lbt, sh, ag=ag, rs=rs, W=W, seq_end=seq)
        return chunk_output(attn, gate, o_w, W), attn

    def w_pad(q, gate, o_w, k, v, lbt, pos, bits, sh, seq):  # the window back's union path with its pad mask
        attn = S.attention_union_pd(q[None], {"k": k, "v": v}, lbt.view(1, -1), pos.view(1, -1), unpack(bits[None]),
                                    sh, ag, rs, seq_end=seq)[0]
        return Q.qsa_output(attn, gate, o_w), attn

    def c_h0(q, k, v, lbt, pos, bits, sh):
        return prefill_back_chunk_h0(q, unpack(bits), {"k": k, "v": v}, pos, lbt, sh, ag=ag, window=Tw)

    def c_h1(q12, o0, m0, l0, gate, o_w, k, v, lbt, pos, bits, sh):
        attn = chunk_h1_attn(q12, o0, m0, l0, unpack(bits), {"k": k, "v": v}, pos, lbt, sh, ag=ag, rs=rs, W=W)
        return chunk_output(attn, gate, o_w, W), attn

    def c_h0p(q, k, v, lbt, pos, bits, sh, seq):  # the split chunk regions with the windows' pad mask
        return prefill_back_chunk_h0(q, unpack(bits), {"k": k, "v": v}, pos, lbt, sh, ag=ag, window=Tw, seq_end=seq)

    def c_h1p(q12, o0, m0, l0, gate, o_w, k, v, lbt, pos, bits, sh, seq):
        attn = chunk_h1_attn(q12, o0, m0, l0, unpack(bits), {"k": k, "v": v}, pos, lbt, sh, ag=ag, rs=rs, W=W,
                             seq_end=seq)
        return chunk_output(attn, gate, o_w, W), attn

    def w_h0p(q, k, v, lbt, pos, bits, sh, seq):  # `qsa_sharded.prefill_back_h0` with its pad mask, one window
        return S.prefill_back_h0(q, unpack(bits[None]), {"k": k, "v": v}, pos, lbt, sh, ag=ag, seq_end=seq)

    def w_h1p(q12, o0, m0, l0, gate, o_w, k, v, lbt, pos, bits, sh, seq):  # `prefill_back_h1`'s body with seq_end
        Tq = q12.shape[0]
        gb, lb = S._union_operands(unpack(bits[None]), lbt.view(1, -1), pos.view(1, Tq), sh)
        o, m, l = UP.union_half1_merged(q12, k, v, lb, pos.view(1, Tq), gb, sh, o0, m0, l0, shards, S.UNION_PD_KT,
                                        variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB, seq_end=seq)
        attn = UP.union_merge(o, m, l, Tq, ag, rs, q12.dtype).view(Tq, -1, q12.shape[-1])
        return Q.qsa_output(attn, gate, o_w), attn

    def w_h0(q, k, v, lbt, pos, bits, sh):
        return S.prefill_back_h0(q, unpack(bits[None]), {"k": k, "v": v}, pos, lbt, sh, ag=ag)

    def w_h1(q12, o0, m0, l0, gate, o_w, k, v, lbt, pos, bits, sh):  # `qsa_sharded.prefill_back_h1`'s body
        Tq = q12.shape[0]
        gb, lb = S._union_operands(unpack(bits[None]), lbt.view(1, -1), pos.view(1, Tq), sh)
        o, m, l = UP.union_half1_merged(q12, k, v, lb, pos.view(1, Tq), gb, sh, o0, m0, l0, shards, S.UNION_PD_KT,
                                        variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB)
        attn = UP.union_merge(o, m, l, Tq, ag, rs, q12.dtype).view(Tq, -1, q12.shape[-1])
        return Q.qsa_output(attn, gate, o_w), attn

    runs, stats = {}, {}

    def compiled(name, fn):
        return runs.setdefault(name, cf(fn))

    sh_d = torch.tensor([shard], dtype=torch.int64).to(device)
    k, v = dv["k"], dv["v"]
    for C, split in shapes:
        for name, starts, one_table in chunk_cases(T, W, C, split):
            what = f"{name}, T {T} = {W} x {Tw}, C {C}, shard {shard}{', two halves' if split else ''}"
            q, gate, o_w, lbt, pos, bits = (t.to(device) for t in chunk_case_inputs(T, W, C, starts, one_table,
                                                                                    shard, nblk, g, split, shards))
            wsl = [slice(i * Tw, (i + 1) * Tw) for i in range(W)]
            if not split:
                rc, rw = compiled("c_one", c_one), compiled("w_one", w_one)
                cargs = (q, gate, o_w, k, v, lbt, pos, bits, sh_d)
                got = tuple(t.cpu() for t in rc(*cargs))
                ws = [tuple(t.cpu() for t in rw(q[sl], gate[sl], o_w, k, v, lbt[i], pos[sl], bits[i], sh_d))
                      for i, sl in enumerate(wsl)]
                run_c = rc
            else:
                c0, c1 = compiled("c_h0", c_h0), compiled("c_h1", c_h1)
                w0, w1 = compiled("w_h0", w_h0), compiled("w_h1", w_h1)

                def run_c(q_, gate_, o_w_, k_, v_, lbt_, pos_, bits_, sh_):
                    return c1(*c0(q_, k_, v_, lbt_, pos_, bits_, sh_), gate_, o_w_, k_, v_, lbt_, pos_, bits_, sh_)
                cargs = (q, gate, o_w, k, v, lbt, pos, bits, sh_d)
                got = tuple(t.cpu() for t in run_c(*cargs))
                ws = [tuple(t.cpu() for t in w1(*w0(q[sl], k, v, lbt[i], pos[sl], bits[i], sh_d), gate[sl], o_w, k, v,
                                                lbt[i], pos[sl], bits[i], sh_d)) for i, sl in enumerate(wsl)]
            st = {}
            for j, nm in ((1, "attn"), (0, "out")):
                a, b = got[j], torch.cat([x[j] for x in ws], 0)
                if not bits_equal(a, b):
                    bad = differing_rows(a, b) if a.shape == b.shape else torch.tensor([-1])
                    hint = (" (the attention is bitwise: o_proj's GEMM over T rows vs W x Tw; CHUNK_OPROJ 'window')"
                            if nm == "out" else "")
                    raise RuntimeError(f"qsa chunk back self-test failed ({what}): {nm} {tuple(a.shape)} vs the window "
                                       f"back's {tuple(b.shape)}: {bad.numel()} rows differ (first {bad[:8].tolist()})"
                                       f"{hint}")
                st[nm] = "bitwise"
            st["reps"] = repeat_check(run_c, cargs, reps, f"{what}, repeatability", first=got)
            stats[f"{C}_{name}"] = st
    if pad_rows and UP.PAD_MASK_FORM != "wt":  # the row form served: both forms bit for bit the host mask first
        stats["pad_mask"] = UP.pad_mask_self_test(device, T, W, max(C for C, _ in shapes) // per,
                                                  compile_fn=compile_fn, log=log)
    for C, split in (shapes if pad_rows else ()):
        starts, n = chunk_pad_case(T, W, C)
        what = (f"partial windows of {n} real rows, T {T} = {W} x {Tw}, C {C}, shard {shard}"
                f"{', two halves' if split else ''}, pad mask")
        q, gate, o_w, lbt, pos, bits = (t.to(device) for t in chunk_case_inputs(T, W, C, starts, False, shard, nblk, g,
                                                                                split, shards))
        real = torch.cat([torch.arange(Tw) < nw for nw in n])          # [T] host: the windows' real rows
        rv = real.view((W, Tw) + (1,) * (bits.dim() - 2)).to(device)
        picks = [chunk_pad_bits(T, W, C, starts, shard, sd, shards).to(device) for sd in PAD_SEEDS]
        bits, bits_b = (torch.where(rv, picks[0], pb) for pb in picks[1:])  # real rows alike, pads A / B
        seq = torch.tensor([s0 + nw for s0, nw in zip(starts, n)], dtype=torch.int64).to(device)
        if not split:
            rc, rw = compiled("c_pad", c_pad), compiled("w_pad", w_pad)
        else:
            c0p, c1p = compiled("c_h0p", c_h0p), compiled("c_h1p", c_h1p)
            w0p, w1p = compiled("w_h0p", w_h0p), compiled("w_h1p", w_h1p)

            def rc(q_, gate_, o_w_, k_, v_, lbt_, pos_, bits_, sh_, seq_, c0p=c0p, c1p=c1p):
                return c1p(*c0p(q_, k_, v_, lbt_, pos_, bits_, sh_, seq_), gate_, o_w_, k_, v_, lbt_, pos_, bits_, sh_,
                           seq_)

            def rw(q_, gate_, o_w_, k_, v_, lbt_, pos_, bits_, sh_, seq_, w0p=w0p, w1p=w1p):
                return w1p(*w0p(q_, k_, v_, lbt_, pos_, bits_, sh_, seq_), gate_, o_w_, k_, v_, lbt_, pos_, bits_, sh_,
                           seq_)
        cargs = (q, gate, o_w, k, v, lbt, pos, bits, sh_d, seq)
        got = tuple(t.cpu() for t in rc(*cargs))
        ws = [tuple(t.cpu() for t in rw(q[sl], gate[sl], o_w, k, v, lbt[i], pos[sl], bits[i], sh_d, seq[i:i + 1]))
              for i, sl in enumerate([slice(i * Tw, (i + 1) * Tw) for i in range(W)])]
        alt_got = tuple(t.cpu() for t in rc(q, gate, o_w, k, v, lbt, pos, bits_b, sh_d, seq))
        st = {"real_rows": n}
        for j, nm in ((1, "attn"), (0, "out")):
            a, b = got[j], torch.cat([x[j] for x in ws], 0)
            if not bits_equal(a, b):
                bad = differing_rows(a, b) if a.shape == b.shape else torch.tensor([-1])
                raise RuntimeError(f"qsa chunk back self-test failed ({what}): {nm} {tuple(a.shape)} vs the window "
                                   f"back's {tuple(b.shape)}: {bad.numel()} rows differ (first {bad[:8].tolist()})")
            if not bits_equal(a[real], alt_got[j][real]):
                bad = real.nonzero().view(-1)[differing_rows(a[real], alt_got[j][real])]
                raise RuntimeError(f"qsa chunk back self-test failed ({what}): the real rows' {nm} differs under "
                                   f"another pad selection on {bad.numel()} rows (first {bad[:8].tolist()}): the pad "
                                   f"mask must make them pad-selection invariant, bit for bit")
            st[nm] = "bitwise, pad-invariant"
        if bool(got[1][~real].any()):
            raise RuntimeError(f"qsa chunk back self-test failed ({what}): pad rows' attention is not zero "
                               f"({int(got[1][~real].reshape(int((~real).sum()), -1).any(-1).sum())} rows)")
        st["reps"] = repeat_check(rc, cargs, reps, f"{what}, repeatability", first=got)
        stats[f"{C}_partial"] = st
    S._fill_pools(dv, compile_fn, zero=True, names=("k", "v"))
    log(f"qsa chunk back self-test passed (T {T} = {W} x {Tw}, shard {shard}, {nblk}-block pools): {stats}")
    return stats
