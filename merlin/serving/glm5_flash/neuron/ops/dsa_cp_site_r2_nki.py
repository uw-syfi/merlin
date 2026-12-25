"""glm-agentx-uc-c64 plan 5: the re-pipelined one-program CP decode site (glm-agentx-uc-c32 plan 53), in a module of its
own beside level 3's `dsa_cp_site_nki`: that file, and so the compile-cache key of level 3's kernel
(`neuron/nki_cache_key.py` hashes the entry's module), stays as it was. The program is `dsa_cp_site_nki._site` with its
scheduler, prologue and selection task replaced (`_site_r2`); every other instruction stream is that module's.

glm-agentx-uc-c32 plan 53 step 1 (`cp_site_cc_r2_tkg`, impl rev p53s1.1; `dsa_cp_fuse` 4): `cp_site_cc_tkg`
re-pipelined by three changes, with no loop and TP collectives only (`_run_r2`, `SCHED_R2`):
  L1  each row pair's attention in two tasks. The keep-independent prefix (`_at_pre`: the qa rows, the open pools' tail
      reads, the selected pools' gathers by sel alone, q^T, the tail logits with their keep-free mask, the lat^T
      transposes and the selection logits, copied out of PSUM unmasked) is admitted once its request's sel is written;
      the suffix (`_at_post`: keep, the served mask by ScalarE activation(copy, bias) on the same fp32 logits, the
      softmax, P x lat, o_lat and stats) once its prefix is emitted and its request's merge is. At most "fly" pairs
      between a prefix's start and its suffix's end (2 gather buffers each).
  L2  a request's merge is admitted "me_delay" scheduler rounds after its candidates' all-gather is emitted: VectorE
      runs in program order, so a merge emitted at once stalls the next request's selection behind the collective.
  L4  the merge runs on ONE row per TP rank (`_me_row`): rank r merges row r & 3 of each request (the request's rows
      loaded as `_me`, the row picked by an exact static one-hot: min with +-inf limits and the max over rows, its
      indices by a 0 / 1 multiply-sum), the served merge stream at n = 1 -> (the k-th's int32 bits, the tie threshold
      lo, small) on every partition. A second in-kernel TP all-gather (`_cc_gather`'s form: core barriers, one
      ncc.all_gather over the same replica groups; 1.5 KiB per program) shares them, and each rank applies rank b's
      thresholds of row b by the served comparisons to its own candidates of row b (`_compact`'s ci, bytewise its slot
      of the gathered candidates). The k-th's bits move by bitvec ops, DMA and the collective only: an int -> int copy
      goes through the fp32 ALU, exact only below 2^24 (neuron/NOTES.md round 14).
Contract (bitwise `cp_site_cc_tkg`): sel, the candidates, keep and stats. L2 and the schedule change only the emission
order; the merge is per row independent, so row b's (k-th, lo, small) are the 4-row merge's, and the apply is its kall
formula on the same values. o_lat is bitwise on every (row, head) where the rank holds a live key (stats -max < 1e30):
L1 gathers a valid candidate the merge drops at its own row instead of pb, and the mask sets its logit to NEG exactly,
so its P is exactly 0. A rank with no live key for a row (every candidate dropped, the tail masked) writes a finite
average of gathered rows with -max = 1e30 in both programs, and `dsa._cp_combine` weights it by exp(-1e30 - lse) = 0
exactly, so the site's o after the combine is bitwise either way. The schedule (`sched_r2`, static per (B, Pl) at trace
time) never changes an output.
"""

import types

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from . import dsa_cp_site_nki as _K3
from .dsa_cp_select_nki import CP_BIG, IDX_BITS, IDX_RADIX
from .dsa_cp_site_nki import AT_ROW_BUFS, CC_CHUNK, HL, LT_BUFS, TIE_OFF, _compact, _kth_t, _lane_sc, _psum_count
from .dsa_decode_nki import KPOOL, NBLK, NCH, NEG, NTOK, ROW, TR_BANK, _gather_dge
from .dsa_decode_nki import NT as DNT
from .dsa_decode_nki import R as RL
from .dsa_front_nki import INF, PMAX, TOPK, _split3, radix_bits


# glm-agentx-uc-c32 plan 53: the re-pipelined site's emission schedule (`_run_r2`): SCHED's steps and limits plus "fly"
# (row pairs between their prefix's start and their suffix's end), "pre_par" / "pre" (prefix tasks in flight / steps
# per turn) and "me_delay" (scheduler rounds between a request's candidate all-gather and its merge). The planner's
# CPU perf-sim (neuronx-cc --enable-perf-sim, trn2, world 32) chose SCHED_R2, the best of 22 schedules at 24 x 786k
# (673.9 us; the others 680.1-759.3), and SCHED_R2_AT the (B, Pl) where its other tested form measured better.
# 24 x 786k (B 24, Pl 24576) runs fly 3, the SBUF trim: there the fly 4 form needed the SB allocator's second pass,
# and in the served decode regions its ~40 KiB / partition more than level 3 spilled XLA tensors; fly 3 keeps level
# 3's 6 gather buffers and at most 3 held logits tiles, in one allocator pass (kernel-level perf-sim 673.9 -> 695.7 us
# per program; se_par 2 kept the second pass). 24 x 384k, 640k, 896k and 1M (Pl 12288, 20480, 28672, 32768)
# run fly 3 too: at fly 4 the regions spilled on both cores (region-level l3 - l4 per verify iteration 0.17, 0.49, 0.66
# and -0.61 ms; fly 3: 1.35, 1.28, 2.08, 1.47).
# Every scanned (B, Pl) took the second pass at fly 4; fly 3 removed it at each, and the other buckets keep fly 4
# because there fly 3's region-level gain failed the scan's frozen rule (ops/dsa.md, the bucket scan).
SCHED_R2 = {"sc": 3, "se": 2, "at": 1, "se_par": 3, "at_par": 3, "fly": 4, "pre_par": 1, "pre": 2, "me_delay": 6}
SCHED_R2_AT = {(16, 16384): {"pre_par": 2, "pre": 1}, (16, 32768): {"pre_par": 2, "pre": 1},  # 16 x 524k, 16 x 1M
               (24, 12288): {"fly": 3}, (24, 20480): {"fly": 3}, (24, 24576): {"fly": 3},  # 24 x 384k, 640k, 786k
               (24, 28672): {"fly": 3}, (24, 32768): {"fly": 3}}  # 24 x 896k, 1M


def sched_r2(B, Pl):
    """The re-pipelined site's schedule at B rows and Pl local pools (static at trace time; no output depends on it)."""
    return {**SCHED_R2, **SCHED_R2_AT.get((int(B), int(Pl)), {})}


def cp_site_cc_r2_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, debug=0):
    """glm-agentx-uc-c32 plan 53 step 1 (impl rev p53s1.1): `cp_site_cc_tkg` re-pipelined (module docstring: L1 the
    attention split at its merge, L2 each merge me_delay rounds after its all-gather, L4 the merge on one row per TP
    rank with its thresholds all-gathered in the kernel), on `sched_r2(B, Pl)`. Bitwise `cp_site_cc_tkg` (sel, cand,
    keep, stats; o_lat where the rank holds a live key). The served level-4 site (`dsa.cp_decode`)."""
    s = sched_r2(q_idx.shape[0], Pl)
    kernel_assert(n <= cp and LT_BUFS > s["pre_par"] * s["pre"],
                  f"plan 53's site needs rank b to merge row b < cp and LT_BUFS {LT_BUFS} > pre_par x pre ({cp}, {s})")
    return _site_r2(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, n, Pl, debug,
                    {**s, "at_par": s["fly"], "at_par_r2": s["at_par"]}, world, CC_CHUNK)


def _run_r2(c, sched):
    """Plan 53: emit the re-pipelined program. `_run`'s score task and per-request selection tasks (`_se`, which issue
    the candidates' all-gather), plus per request a one-row merge task (`_me_row_task`, L4) admitted sched["me_delay"]
    scheduler rounds after its all-gather was emitted (L2; at once when no other task can run), and per row pair an
    attention prefix (`_at_pre`, admitted once its request's sel is written) and an attention suffix (`_at_post`,
    admitted once its prefix is emitted and its request's merge is) (L1): at most sched["fly"] pairs between a prefix's
    start and its suffix's end, sched["se_par"] / sched["pre_par"] / "at_par_r2" selection / prefix / suffix tasks
    in flight, every task stepped round-robin (sched[kind] steps per turn) as in `_run`."""
    se_q = list(range(c.Rp))
    me_q = list(range(c.Rp))
    pre_q = [(jl, qp) for jl in range(c.Rp) for qp in range(c.n // 2)]
    at_q = list(pre_q)
    free = list(range(sched["fly"]))  # the gather buffer slots (2 buffers each)
    gathered_at = {}  # request -> the scheduler round its all-gather was first seen emitted
    rnd = 0
    active = [[_lane_sc(c), sched["sc"], "sc"]]
    while active or se_q or me_q or pre_q or at_q:
        rnd += 1
        n_se = sum(1 for t in active if t[2] == "se")
        while se_q and se_q[0] in c.sc_done and n_se < sched["se_par"]:
            active.append([_se_r2(c, se_q.pop(0)), sched["se"], "se"])
            n_se += 1
        for jl in c.gathered:
            gathered_at.setdefault(jl, rnd)
        while me_q and me_q[0] in c.gathered and (rnd - gathered_at[me_q[0]] >= sched["me_delay"] or not active):
            active.append([_me_row_task(c, me_q.pop(0)), sched["se"], "me"])
        n_pre = sum(1 for t in active if t[2] == "pre")
        while pre_q and pre_q[0][0] in c.sel_done and n_pre < sched["pre_par"] and free:
            jl, qp = pre_q.pop(0)
            active.append([_at_pre(c, jl, qp, free.pop(0)), sched["pre"], "pre"])
            n_pre += 1
        n_at = sum(1 for t in active if t[2] == "at")
        while at_q and at_q[0][0] in c.me_done and at_q[0] in c.pre_done and n_at < sched["at_par_r2"]:
            jl, qp = at_q.pop(0)
            active.append([_at_post(c, jl, qp, free), sched["at"], "at"])
            n_at += 1
        kernel_assert(bool(active), "cp_site_cc_r2_tkg: no task can run (scheduler bug)")
        k_se = 0
        for t in list(active):
            w = t[1]
            if t[2] == "se":
                w = t[1] if k_se == 0 else sched.get("se_lo", t[1])
                k_se += 1
            for _ in range(w):
                try:
                    next(t[0])
                except StopIteration:
                    active.remove(t)
                    break


def _prologue_r2(c):
    """`_prologue`, plus plan 53's row one-hot and `_run_r2`'s bookkeeping."""
    _K3._prologue(c)
    _row_onehot(c)
    c.sel_done, c.ci_keep, c.pre_done, c.pre_state = set(), {}, set(), {}


def _compact_r2(c, final, seg, parts, rbj, brow, n, NT):
    """`_compact`; then sel is written (the attention prefixes may start), and the request's candidates are kept for the
    one-row merge, which applies its thresholds to them."""
    ci = yield from _K3._compact(c, final, seg, parts, rbj, brow, n, NT)
    jl = (brow - c.b0) // n
    c.sel_done.add(jl)
    c.ci_keep[jl] = ci
    return ci


def _row_onehot(c):
    """Plan 53 (L4): the row this rank merges, rank & (n - 1) (every row of the program has the rank: base_r = base +
    tp_rank), as exact static constants on every partition: c.row_oh [128, n] fp32 (1 on that row, 0 else) and
    c.row_lim [128, n] fp32 (+inf on that row, -inf else). Small integers through the fp32 ALU (exact)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    n = c.n
    rk_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rk_i, src=c.rb[:, 0:1], engine=vec)
    nisa.tensor_scalar(dst=rk_i, data=rk_i, op0=nl.bitwise_and, operand0=n - 1, engine=vec)
    rk_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rk_f, src=rk_i, engine=vec)
    bio = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # [., b] = b
    nisa.iota(dst=bio, pattern=[[1, n]], offset=0, channel_multiplier=0)
    c.row_oh = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c.row_oh, data=bio, op0=nl.equal, operand0=rk_f, engine=vec)
    c.row_lim = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c.row_lim, data=c.row_oh, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF,
                       engine=vec)


def _me_row_task(c, jl):
    """Generator (plan 53): request jl's one-row merge (`_me_row`), once its chunk's candidates are gathered."""
    yield from _me_row(c, jl)
    c.me_done.add(jl)


def _me_row(c, jl):
    """Generator (plan 53, L4): request jl's merge on ONE row per TP rank, row rank & 3 (`_row_onehot`), then the
    thresholds' TP all-gather and this rank's keep of every row of the request (module docstring), keep_out rows."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    n, cp = c.n, c.cp
    r0 = jl * n
    brow = c.b0 + r0
    U = TOPK // PMAX  # candidates of one rank per partition (4)
    NT = cp * U
    k, i = c.gathered[jl], jl % c.chunk
    dst = c.cc_dst[k]
    rows_k = dst.shape[1]

    def load(which):  # X[p, b, r, u] = g[r, b, which, 4 p + u]: `_me`'s loads
        t = nl.ndarray((PMAX, n, cp, U), dtype=f32, buffer=nl.sbuf)
        for b in range(n):
            src = dst.ap(pattern=[[U, PMAX], [c.nprog * rows_k * 2 * TOPK, cp], [1, U]],
                         offset=((c.pid * rows_k + i * n + b) * 2 + which) * TOPK)
            nisa.dma_copy(dst=t[:, b, :, :], src=src)
        return t

    csn = load(0).reshape((PMAX, n, NT))
    cjn = load(1).reshape((PMAX, n, NT))
    # the served vals of every row (min(cs + 0.0, +inf valid / -inf not)), -inf off the merged row (min with c.row_lim:
    # +-inf limits), then the max over the rows: the merged row's vals exactly; its indices by a 0 / 1 multiply-sum
    vn = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=vn, data=cjn, op0=nl.less, operand0=CP_BIG, engine=vec)
    nisa.tensor_scalar(dst=vn, data=vn, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    nisa.tensor_tensor(dst=vn, data1=vn, data2=c.row_lim.expand_dim(2).broadcast(2, NT), op=nl.minimum, engine=vec)
    vsn = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=vsn, data=csn, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=vn)
    csf = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=csf[:, 0, :], op=nl.maximum, data=vsn.permute((0, 2, 1)), axis=2)
    cjs = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cjs, data1=cjn, data2=c.row_oh.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
    cjf = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cjf[:, 0, :], op=nl.add, data=cjs.permute((0, 2, 1)), axis=2)
    # ---- `_me`'s merge stream at n = 1 on that row (its per-row values are the 4-row stream's: every count and
    # threshold is per row)
    valid = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)  # cj < 2^24 (an invalid candidate: 2^24)
    nisa.tensor_scalar(dst=valid, data=cjf, op0=nl.less, operand0=CP_BIG, engine=vec)
    cvl = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cvl, op=nl.add, data=valid, axis=2)
    pn = _psum_count(c.ones_b, cvl, (PMAX, 1))
    yield
    small = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # nval <= 512: keep every valid candidate
    nisa.tensor_scalar(dst=small, data=pn, op0=nl.less_equal, operand0=float(TOPK), engine=vec)
    limm = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)  # +inf valid, -inf not
    nisa.tensor_scalar(dst=limm, data=valid, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vals = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)  # min(cs + 0.0, lim)
    nisa.scalar_tensor_tensor(dst=vals, data=csf, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=limm)
    L = yield from _kth_t(c, vals, 1, NT, radix_bits(1))
    kb = L.view(f32).expand_dim(2).broadcast(2, NT)
    gt = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
    eq = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=eq, data1=eq, data2=valid, op=nl.multiply, engine=vec)
    cg = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cg, op=nl.add, data=gt, axis=2)
    pgt = _psum_count(c.ones_b, cg, (PMAX, 1))
    yield
    need = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
    nisa.tensor_scalar(dst=need, data=pgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    cjb = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)  # `_me`'s tie indices: cj on a tie, else cj + 2^21
    nisa.tensor_scalar(dst=cjb, data=cjf, op0=nl.add, operand0=TIE_OFF, engine=vec)
    cjm = nl.ndarray((PMAX, 1, NT), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=cjm, data=eq, op0=nl.multiply, operand0=-TIE_OFF, op1=nl.add, operand1=cjb)
    lo = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # the largest value with #(ties of index < lo) < need
    nisa.memset(dst=lo, value=0.0, engine=pool)
    hi = IDX_BITS
    while hi > 0:
        m = min(IDX_RADIX, hi)
        sh = hi - m
        T = (1 << m) - 1
        cm = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)  # c 2^sh, c = 1 .. T
        nisa.iota(dst=cm, pattern=[[1, T]], offset=1, channel_multiplier=0)
        nisa.tensor_scalar(dst=cm, data=cm, op0=nl.multiply, operand0=float(1 << sh), engine=vec)
        thr = nl.ndarray((PMAX, 1, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=thr, data1=lo.expand_dim(2).broadcast(2, T), data2=cm.expand_dim(1).broadcast(1, 1),
                           op=nl.add, engine=vec)
        lt = nl.ndarray((PMAX, 1, T, NT), dtype=bf16, buffer=nl.sbuf)  # tie & idx < thr
        nisa.tensor_tensor(dst=lt, data1=cjm.expand_dim(2).broadcast(2, T), data2=thr.expand_dim(3).broadcast(3, NT),
                           op=nl.less, engine=vec)
        cnt = nl.ndarray((PMAX, 1, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=lt, axis=3)
        yield
        pc = _psum_count(c.ones_b, cnt, (PMAX, 1, T))
        yield
        ok = nl.ndarray((PMAX, 1, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ok, data1=pc, data2=need.expand_dim(2).broadcast(2, T), op=nl.less, engine=vec)
        dig = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dig, op=nl.add, data=ok, axis=2)
        nisa.scalar_tensor_tensor(dst=lo, data=dig, op0=nl.multiply, operand0=float(1 << sh), op1=nl.add, operand1=lo)
        hi = sh
    # ---- the row's thresholds on every partition: [the k-th's int32 bits (a bitvec copy: xor 0) | lo | small] ->
    # the program's half of a shared source; the TP all-gather (`_cc_gather`'s form)
    th = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=th.view(i32)[:, 0:1], data=L, op0=nl.bitwise_xor, operand0=0, engine=vec)
    nisa.tensor_copy(dst=th[:, 1:2], src=lo, engine=vec)
    nisa.tensor_copy(dst=th[:, 2:3], src=small, engine=vec)
    src2 = nl.ndarray((c.nprog, PMAX, 3), dtype=f32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=src2.ap(pattern=[[3, PMAX], [1, 3]], offset=c.pid * PMAX * 3), src=th)
    nisa.core_barrier(data=src2, cores=(0, 1))
    dst2 = nl.ndarray((cp * c.nprog, PMAX, 3), dtype=f32, buffer=nl.shared_hbm)
    ncc.all_gather(srcs=[src2.reshape((c.nprog * PMAX, 3))], dsts=[dst2.reshape((cp * c.nprog * PMAX, 3))],
                   replica_group=c.grp, collective_dim=0)
    nisa.core_barrier(data=dst2, cores=(0, 1))
    yield
    # ---- row b's thresholds: rank b's slot of this program (rank b merged row b & 3 = b); read as fp32 (the k-th's
    # bits as `_me`'s L.view(f32))
    tb = nl.ndarray((PMAX, n, 3), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tb, src=dst2.ap(pattern=[[3, PMAX], [c.nprog * PMAX * 3, n], [1, 3]], offset=c.pid * PMAX * 3))
    # this rank's keep from its own candidates ci [128, n, 2, U] (bytewise its slot of the gathered candidates): the
    # served comparisons and kall formula on the same values
    ci = c.ci_keep.pop(jl)
    cso = ci[:, :, 0, :]
    cjo = ci[:, :, 1, :]
    vo = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # valid
    nisa.tensor_scalar(dst=vo, data=cjo, op0=nl.less, operand0=CP_BIG, engine=vec)
    lmo = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # +inf valid, -inf not
    nisa.tensor_scalar(dst=lmo, data=vo, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vv = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # vals
    nisa.scalar_tensor_tensor(dst=vv, data=cso, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=lmo)
    kth = tb[:, :, 0:1].broadcast(2, U)
    gto = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # vals > kth
    nisa.tensor_tensor(dst=gto, data1=vv, data2=kth, op=nl.greater, engine=vec)
    eqo = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # vals == kth
    nisa.tensor_tensor(dst=eqo, data1=vv, data2=kth, op=nl.equal, engine=vec)
    tio = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # tie = eq & valid & idx <= lo (`_me`'s cjm <= lo)
    nisa.tensor_tensor(dst=tio, data1=cjo, data2=tb[:, :, 1:2].broadcast(2, U), op=nl.less_equal, engine=vec)
    nisa.tensor_tensor(dst=tio, data1=tio, data2=eqo, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=tio, data1=tio, data2=vo, op=nl.multiply, engine=vec)
    top = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # gt | tie (disjoint)
    nisa.tensor_tensor(dst=top, data1=gto, data2=tio, op=nl.add, engine=vec)
    dv = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)  # valid & (top | small) = top + small (valid - top)
    nisa.tensor_tensor(dst=dv, data1=vo, data2=top, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=dv, data1=dv, data2=tb[:, :, 2:3].broadcast(2, U), op=nl.multiply, engine=vec)
    mine = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mine, data1=top, data2=dv, op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=mine, data1=mine, data2=vo, op=nl.multiply, engine=vec)
    nisa.dma_copy(dst=c.keep_out.ap(pattern=[[U, PMAX], [TOPK, n], [1, U]], offset=brow * TOPK), src=mine)
    yield


def _at_pre(c, jl, qp, slot):
    """Generator (plan 53, L1): the keep-independent prefix of row pair (s, s + 1), s = b0 + jl n + 2 qp: `_at_pair`'s
    instruction streams up to the selection logits, with the gather rows from sel alone (pb + sel for a valid
    candidate, pb else: `_at_pair` gathers pb also for a valid candidate the merge drops, whose logits the mask sets to
    NEG exactly and whose P is 0), the tail logits with their keep-free mask (`_cp_args_rows`' bias column is an exact
    copy of c.att_tail), and each (row, tile) logits block copied out of PSUM unmasked (exact); into the gather
    buffers of `slot`. `_at_post` adds the mask once the request's keep is written."""
    f32, i32, bf16 = nl.float32, nl.int32, nl.bfloat16
    vec, act, ten = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    s = c.b0 + jl * c.n + 2 * qp
    Bp, Hl, R = 2, HL, RL
    BH = Bp * Hl
    T4 = KPOOL * Bp
    last = float(c.NR - 1)
    r = s - c.b0  # the pair's first program row
    q_sb = nl.ndarray((BH, R), dtype=bf16, buffer=nl.sbuf)  # [(b, h), r]
    nisa.dma_copy(dst=q_sb, src=c.qa.ap(pattern=[[R, BH], [1, R]], offset=s * Hl * R))
    sel_sb = nl.ndarray((PMAX, Bp, DNT), dtype=i32, buffer=nl.sbuf)  # [p, b, g] = entry 128 g + p of row s + b
    nisa.dma_copy(dst=sel_sb, src=c.sel_out.ap(pattern=[[1, PMAX], [DNT * PMAX, Bp], [PMAX, DNT]], offset=s * DNT * PMAX))
    sf = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sf, src=sel_sb, engine=vec)
    on = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)  # sel >= 0 (`_at_post` multiplies keep > 0 in)
    nisa.tensor_scalar(dst=on, data=sf, op0=nl.greater_equal, operand0=0.0, engine=vec)
    rows = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)  # pb + on * sel, clamped
    nisa.tensor_tensor(dst=rows, data1=sf, data2=on, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rows, data1=rows, data2=c.att_rb[:, r:r + Bp].expand_dim(2).broadcast(2, DNT), op=nl.add,
                       engine=vec)
    nisa.tensor_scalar(dst=rows, data=rows, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=last, engine=vec)
    idx_sb = nl.ndarray((PMAX, Bp * DNT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_sb, src=rows.reshape((PMAX, Bp * DNT)), engine=vec)
    orow_sb = c.att_orow[0:1, r:r + Bp]
    # ---- the open pools' tokens: one scalar-offset HWDGE read per row (its own [1, 1] id tile)
    tl = nl.ndarray((T4, R), dtype=bf16, buffer=nl.sbuf)
    for b in range(Bp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
        nisa.dma_copy(dst=tl[KPOOL * b:KPOOL * (b + 1), :],
                      src=c.lat_rows.ap(pattern=[[R, KPOOL], [1, R]], offset=0, scalar_offset=ob, indirect_dim=0),
                      dge_mode=hw, engine=queues[b % 2])
    # ---- the selected pools: per row 4 gathers of 128 pool rows (a [128, 1] vector offset each)
    gat = []
    for b in range(Bp):
        g_t = c.gbufs[AT_ROW_BUFS * slot + b]
        for g in range(DNT):
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vi, src=idx_sb[:, b * DNT + g:b * DNT + g + 1], engine=nisa.engine.gpsimd)
            nisa.dma_copy(dst=g_t[:, g, :],
                          src=c.lat_rows.ap(pattern=[[ROW, PMAX], [1, ROW]], offset=0, vector_offset=vi, indirect_dim=0),
                          **_gather_dge())
        gat.append(g_t)
    yield
    # ---- q^T per latent chunk (bit-exact transposes): qT[d, c, (b, h)]
    ps_q = nl.ndarray((PMAX, NCH * BH), dtype=bf16, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_transpose(dst=ps_q[:, ch * BH:(ch + 1) * BH], data=q_sb[:, ch * PMAX:(ch + 1) * PMAX], engine=ten)
    qT = nl.ndarray((PMAX, NCH, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT.reshape((PMAX, NCH * BH)), src=ps_q, engine=act)
    # ---- key-major logits S[pool | tail token, (b, block, h)] fp32; the tail block first, with its mask
    S = nl.ndarray((PMAX, Bp * NBLK * Hl), dtype=f32, buffer=nl.sbuf)
    S4 = S.reshape((PMAX, Bp, NBLK, Hl))
    nisa.memset(dst=S4[:, :, NTOK, :], value=NEG)  # tail partitions >= 4 Bp: no key
    ps_tt = nl.ndarray((PMAX, NCH * T4), dtype=bf16, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_transpose(dst=ps_tt[:, ch * T4:(ch + 1) * T4], data=tl[:, ch * PMAX:(ch + 1) * PMAX], engine=ten)
    tlT = nl.ndarray((PMAX, NCH, T4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tlT.reshape((PMAX, NCH * T4)), src=ps_tt, engine=act)
    ps_ts = nl.ndarray((T4, BH), dtype=f32, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_matmul(dst=ps_ts, stationary=tlT[:, ch, :], moving=qT[:, ch, :], accumulate=ch > 0)
    for b in range(Bp):
        nisa.activation(dst=S4[0:T4, b, NTOK, :], op=nl.copy, data=ps_ts[:, b * Hl:(b + 1) * Hl],
                        bias=c.att_tail[0:T4, r + b:r + b + 1], scale=1.0)
    yield
    # ---- the selection's logits, one half tile (8 lat^T transposes) per step, its 8 matmuls a step later (`_at_pair`)
    halves = [(b, g, h2) for b in range(Bp) for g in range(DNT) for h2 in range(KPOOL * NCH // TR_BANK)]
    pend = None
    ps_tile = {}
    for i in range(len(halves) + 1):
        if i < len(halves):
            b, g, h2 = halves[i]
            pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(TR_BANK):
                tc = h2 * TR_BANK + k
                t, ch = tc // NCH, tc % NCH
                nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                  data=gat[b][:, g, t * R + ch * PMAX:t * R + (ch + 1) * PMAX], engine=ten)
            L = c.lbufs[c.n_half % LT_BUFS]
            c.n_half += 1
            nisa.tensor_copy(dst=L.reshape((PMAX, TR_BANK * PMAX)), src=pt, engine=act)
            cur = (b, g, h2, L)
        else:
            cur = None
        if pend is not None:
            b, g, h2, L = pend
            if h2 == 0:
                ps_tile[(b, g)] = nl.ndarray((PMAX, KPOOL * Hl), dtype=f32, buffer=nl.psum)
            ps_s = ps_tile[(b, g)]
            for tl2 in range(TR_BANK // NCH):  # the half's 2 tokens, 4 chunks each, accumulated in order
                t = h2 * (TR_BANK // NCH) + tl2
                for ch in range(NCH):
                    nisa.nc_matmul(dst=ps_s[:, t * Hl:(t + 1) * Hl], stationary=L[:, tl2 * NCH + ch, :],
                                   moving=qT[:, ch, b * Hl:(b + 1) * Hl])  # flags inferred (several groups)
            if h2 == KPOOL * NCH // TR_BANK - 1:  # the tile's logits complete: copied out of PSUM unmasked (exact)
                d0 = b * NBLK * Hl + g * KPOOL * Hl
                nisa.tensor_copy(dst=S[:, d0:d0 + KPOOL * Hl], src=ps_s, engine=act)
                ps_tile.pop((b, g))
        pend = cur
        yield
    c.pre_state[(jl, qp)] = dict(s=s, slot=slot, S=S, gat=gat, tl=tl, on=on)
    c.pre_done.add((jl, qp))


def _at_post(c, jl, qp, free):
    """Generator (plan 53, L1): the suffix of row pair (s, s + 1) after its prefix (`_at_pre`) and its request's merge:
    keep read back, `_cp_args_rows`' mask (+ 0 kept, + NEG dropped or invalid) added to the unmasked logits by ScalarE
    activation(copy, bias) (x 1.0 + bias on the same fp32 values: `_at_pair`'s mask on its PSUM logits, bit for bit),
    then `_at_pair`'s softmax chain, P x lat and outputs; the pair's gather buffer slot back to `free` at its end."""
    f32, i32, bf16 = nl.float32, nl.int32, nl.bfloat16
    vec, act, ten = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    pst = c.pre_state.pop((jl, qp))
    s, S, gat, tl, on, slot = pst["s"], pst["S"], pst["gat"], pst["tl"], pst["on"], pst["slot"]
    Bp, Hl, R = 2, HL, RL
    G = Bp
    GH = G * Hl
    T4 = KPOOL * Bp
    kp_sb = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=kp_sb, src=c.keep_out.ap(pattern=[[1, PMAX], [DNT * PMAX, Bp], [PMAX, DNT]],
                                              offset=s * DNT * PMAX))
    k1 = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=k1, data=kp_sb, op0=nl.greater, operand0=0.0, engine=vec)
    on2 = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)  # (sel >= 0) & (keep > 0): `_cp_args_rows`' on
    nisa.tensor_tensor(dst=on2, data1=on, data2=k1, op=nl.multiply, engine=vec)
    bias_sb = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)  # `_cp_args_rows`' bias (its first DNT columns)
    nisa.tensor_scalar(dst=bias_sb, data=on2, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG,
                       engine=vec)
    yield
    for b in range(Bp):
        for g in range(DNT):
            d0 = b * NBLK * Hl + g * KPOOL * Hl
            nisa.activation(dst=S[:, d0:d0 + KPOOL * Hl], op=nl.copy, data=S[:, d0:d0 + KPOOL * Hl],
                            bias=bias_sb[:, b, g:g + 1], scale=1.0)
        yield
    # ---- one softmax chain for the pair (fp32 statistics): `_at_pair`'s, a yield at every cross-engine hop
    Sg = S.reshape((PMAX, G, NBLK, Hl))
    pmax = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)  # max over the 17 blocks (exact in any order):
    m8 = nl.ndarray((PMAX, G, NTOK // 2, Hl), dtype=f32, buffer=nl.sbuf)  # a tree over contiguous block slices
    nisa.tensor_tensor(dst=m8, data1=Sg[:, :, 0:8, :], data2=Sg[:, :, 8:16, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=m8[:, :, 0:4, :], data1=m8[:, :, 0:4, :], data2=m8[:, :, 4:8, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=m8[:, :, 0:2, :], data1=m8[:, :, 0:2, :], data2=m8[:, :, 2:4, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=m8[:, :, 0, :], data1=m8[:, :, 0, :], data2=m8[:, :, 1, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=pmax, data1=m8[:, :, 0, :], data2=Sg[:, :, NTOK, :], op=nl.maximum, engine=vec)
    yield
    ps_m = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps_m, data=pmax.reshape((PMAX, GH)), engine=ten)
    yield
    nmax = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=ps_m, axis=1, negate=True)
    yield
    ps_r = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps_r, data=nmax, engine=ten)
    yield
    nrow = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nrow, src=ps_r, engine=vec)
    yield
    ps_b = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)  # -max of every (row, head), on every partition
    nisa.nc_matmul(dst=ps_b, stationary=c.ones_row, moving=nrow, accumulate=False)
    yield
    E = Sg  # S - max, then exp, in place (the same values as a separate tile)
    nisa.tensor_tensor(dst=E, data1=Sg, data2=ps_b.reshape((PMAX, G, Hl)).expand_dim(2).broadcast(2, NBLK),
                       op=nl.add, engine=vec)
    yield
    nisa.activation(dst=E, op=nl.exp, data=E)
    yield
    yield
    P = nl.ndarray((PMAX, G, NBLK, Hl), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=P, src=E, engine=vec)
    rs = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)
    parts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, rs, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))
    yield
    # the denominators of the pair's (row, head) columns on every partition, their reciprocals
    ps_db = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)
    for k in range(3):
        nisa.nc_matmul(dst=ps_db, stationary=c.ones_b, moving=parts[k].reshape((PMAX, GH)), accumulate=k > 0)
    yield
    invb = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=invb, data=ps_db)
    st = nl.ndarray((1, 2, GH), dtype=f32, buffer=nl.sbuf)  # (-max, denominator) per (row, head) column -> stats
    nisa.tensor_copy(dst=st[:, 0, :], src=nrow, engine=vec)
    nisa.tensor_copy(dst=st[:, 1, :], src=ps_db[0:1, :], engine=vec)
    c0 = s * Hl
    nisa.dma_copy(dst=c.stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0), src=st[:, 0, :])
    nisa.dma_copy(dst=c.stats.ap(pattern=[[GH, 1], [1, GH]], offset=c.B * Hl + c0), src=st[:, 1, :])
    # ---- P x lat flipped: per (row, chunk) the 17 blocks accumulated in order, the gathered lat chunk [128 pools,
    # 128 d] stationary, P [pools, Hl] moving -> o^T [d, (c, row, h)] fp32 in one PSUM bank
    ps_o = nl.ndarray((PMAX, NCH, G, Hl), dtype=f32, buffer=nl.psum)
    for i in range(G):
        for ch in range(NCH):
            for g in range(DNT):
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    d0 = t * R + ch * PMAX
                    nisa.nc_matmul(dst=ps_o[:, ch, i, :], stationary=gat[i][:, g, d0:d0 + PMAX],
                                   moving=P[:, i, blk, :])  # flags inferred (several groups)
            nisa.nc_matmul(dst=ps_o[:, ch, i, :], stationary=tl[0:T4, ch * PMAX:(ch + 1) * PMAX],
                           moving=P[0:T4, i, NTOK, :])
        yield
    yield
    oT = nl.ndarray((PMAX, NCH, GH), dtype=bf16, buffer=nl.sbuf)  # o^T normalised in fp32, one bf16 rounding
    nisa.tensor_tensor(dst=oT, data1=ps_o.reshape((PMAX, NCH, GH)), data2=invb.expand_dim(1).broadcast(1, NCH),
                       op=nl.multiply, engine=vec)
    # ---- back to o_lat: 4 exact transposes [128 d, (row, h)] -> [(row, h), 128 d], one DMA
    ps_t = nl.ndarray((GH, R), dtype=bf16, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_transpose(dst=ps_t[:, ch * PMAX:(ch + 1) * PMAX], data=oT[:, ch, :], engine=ten)
    yield
    o_g = nl.ndarray((GH, R), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_g, src=ps_t, engine=act)
    nisa.dma_copy(dst=c.o_lat.ap(pattern=[[R, GH], [1, R]], offset=s * Hl * R), src=o_g)
    yield
    free.append(slot)


def _with(fn, **names):
    """`fn` of `dsa_cp_site_nki` with the module functions `names` replaced in its calls (that module is unchanged)."""
    return types.FunctionType(fn.__code__, {**vars(_K3), **names}, fn.__name__, fn.__defaults__, fn.__closure__)


# level 3's selection task and program builder around plan 53's parts. `_site` allocates 2 gather buffers per "at_par"
# pair: the entry passes "fly" there (the pairs between prefix start and suffix end) and the suffixes' limit as
# "at_par_r2".
_se_r2 = _with(_K3._se, _compact=_compact_r2)
_site_r2 = _with(_K3._site, _prologue=_prologue_r2, _run=_run_r2)
