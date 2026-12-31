"""glm-agentx-uc-c64 plan 1 step 2a: the re-pipelined one-program CP decode site (`dsa_cp_site_r2_nki`, `dsa_cp_fuse` 4)
at 2 verify rows per request (MTP k 1). A module of its own: level 3's and level 4's files, and so their compile-cache
keys, stay as they were. Priced on the CPU only: no profile serves it.

Every stage behind the scores works per row (selection, candidates, all-gathers, merge, attention per row pair: each
row's rank, visible limit, extent and pool offsets come from its own base_r / start). So two consecutive 2-row requests
form one 4-row group, and the program IS level 4's 4-row program (`_K3._site` at n 4) on the groups: one candidate
all-gather and one threshold all-gather per two requests (CC_CHUNK 2 in requests), rank r merging row r & 3 of a group.
Only the score lane differs (`_lane_sc_n2`): the group's rows 0-1 score against the first request's pooled keys, rows
2-3 against the second's, so a group streams 2 NB key blocks, each into matmuls of 64 (row, head) columns.

Contract (rows b, requests of 2 rows): sel, candidates, keep, stats and scores bitwise level 2's at n 2 (the scores are
the same per-element instruction stream: bf16 matmul over the 128 dims into fp32, relu(x 128^-0.5), x wts, the 32-head
sum); o_lat as level 4's (bitwise where the rank holds a live key, weight exactly 0 in the combine elsewhere).
"""

import types

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from . import dsa_cp_site_nki as _K3
from . import dsa_cp_site_r2_nki as _R2
from .dsa_cp_select_nki import _bcast
from .dsa_cp_site_nki import ARENA_SHIFT, CC_CHUNK, IDX_D, IDX_H, KB, LT_BUFS, PK_BUFS, PK_PF, ROWK, RPP, SC_EPI, SC_T
from .dsa_front_nki import PMAX, TOPK

NREQ = 2  # verify rows per request
GRP = 2  # requests per group: 4 rows
# the schedules: level 4's names (`dsa_cp_site_r2_nki.SCHED_R2`), searched for this program on the CPU perf-sim
SCHED_N2 = dict(_R2.SCHED_R2)
# 24 x 786k (Pl 24576): fly 3, as at 4 rows per request. Region-level perf-sim of the middle decode region (DKKK,
# simulated us, the slower core): fly 4 3156.6 with XLA SB spills on both cores; fly 3 2989.4 with none; fly 3 with sc 4
# 2999.9, with sc 2 3025.4. The 4-row site's region: 2959.5.
# 24 x 262k and 16 x 786k (Pl 8192, 24576) keep fly 4 though it spills a few XLA tensors there and fly 3 none: k 3 - k 1
# per verify iteration (level 4, simulated ms; critical core / per-block max) 3.820 / 3.901 at fly 4 against 3.637 /
# 3.717 at fly 3, and 3.141 / 2.607 against 2.889 / 2.879 (fly 3 must gain >= 0.2 ms in both, ops/dsa.md's rule).
# 24 x 384k / 524k / 640k / 896k / 1M (Pl 12288 .. 32768) run fly 3 by the same rule: at fly 4 they spill XLA tensors in
# the DSA and draft regions, at fly 3 none (ops/dsa.md's table). 16 rows keep fly 4 at every bucket.
SCHED_N2_AT = {(24, Pl): {"fly": 3} for Pl in (12288, 16384, 20480, 24576, 28672, 32768)}


def sched_n2(B, Pl):
    """The schedule at B rows and Pl local pools (static at trace time; no output depends on it)."""
    return {**SCHED_N2, **SCHED_N2_AT.get((int(B), int(Pl)), {})}


def cp_site_cc_r2n2_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, debug=0):
    """glm-agentx-uc-c64 plan 1 step 2a (impl rev p1s2.2): `cp_site_cc_r2_tkg` at n 2, B a multiple of 8, on
    `sched_n2(B, Pl)` (module docstring). Outputs as level 3's site."""
    kernel_assert(n == NREQ, f"cp_site_cc_r2n2_tkg runs {NREQ} rows per request, got {n}")
    s = sched_n2(q_idx.shape[0], Pl)
    kernel_assert(LT_BUFS > s["pre_par"] * s["pre"], f"LT_BUFS {LT_BUFS} must exceed pre_par x pre ({s})")
    return _site_n2(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, NREQ * GRP, Pl, debug,
                    {**s, "at_par": s["fly"], "at_par_r2": s["at_par"]}, world, CC_CHUNK)


def _prologue_n2(c):
    """Level 4's prologue on the 4-row groups, plus every request's own key block rows."""
    _R2._prologue_r2(c)
    _req_block_rows(c)


def _req_block_rows(c):
    """c.rows_rq [128, requests of the program, NB] int32: `_prologue`'s gk24 block rows (request j, block kb, partition
    p -> min(b0_j + (l >> 9), npage - 1) x 16 + ((l & 511) >> 5), l = p NT + 32 kb, b0_j = base_r[j NREQ] >> (11 + log2
    cp); fp32 below 2^24: exact), one per request instead of one per group."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    NB, RQ = c.NB, c.Rp * GRP
    sh = ARENA_SHIFT + c.cp.bit_length() - 1
    b_i = nl.ndarray((1, RQ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_i, src=c.base_r.ap(pattern=[[c.B, 1], [NREQ, RQ]], offset=c.b0))
    p_i = nl.ndarray((1, RQ), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=p_i, data=b_i, op0=nl.right_shift, operand0=sh, engine=vec)
    p_f = nl.ndarray((1, RQ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p_f, src=p_i, engine=vec)
    pgb = _bcast(p_f, RQ, c.ones_b)
    lb = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=lb, pattern=[[KB, NB]], offset=0, channel_multiplier=c.NT)
    pg_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg_i, data=lb, op0=nl.right_shift, operand0=9, engine=vec)
    lo_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=lb, op0=nl.bitwise_and, operand0=TOPK - 1, engine=vec)
    ri_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ri_i, data=lo_i, op0=nl.right_shift, operand0=5, engine=vec)
    pg_f = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pg_f, src=pg_i, engine=vec)
    ri_f = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ri_f, src=ri_i, engine=vec)
    rows_f = nl.ndarray((PMAX, RQ, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rows_f, data1=pgb.expand_dim(2).broadcast(2, NB), data2=pg_f.expand_dim(1).broadcast(1, RQ),
                       op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=rows_f, data=rows_f, op0=nl.minimum, operand0=float(c.npage - 1), op1=nl.multiply,
                       operand1=float(RPP), engine=vec)
    nisa.tensor_tensor(dst=rows_f, data1=rows_f, data2=ri_f.expand_dim(1).broadcast(1, RQ), op=nl.add, engine=vec)
    rows_i = nl.ndarray((PMAX, RQ, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_i, src=rows_f, engine=vec)
    c.rows_rq = rows_i


def _lane_sc_n2(c):
    """`dsa_cp_site_nki._lane_sc` with each request's 2 rows scored against its own keys: per step one chunk of 8 key
    columns (8 transposes, 8 matmuls of 64 columns; the 4-row lane: 4 and 4 of 128), the same skew between a chunk's
    stages and the same number of steps per group. A group's scores S [128, 4, NT] are done with its second request."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, ten = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    n, NT, NB, Rp = c.n, c.NT, c.NB, c.Rp
    CH = NREQ * IDX_H  # (row, head) columns of one request
    TB = max(1, min(SC_T, 512 // CH))
    kernel_assert(KB % (TB * SC_EPI) == 0, "an epilogue group must stay inside one key block")
    blocks = [(jl, u, kb) for jl in range(Rp) for u in range(GRP) for kb in range(NB)]
    chunks = [(bi, t0) for bi in range(len(blocks)) for t0 in range(0, KB, TB)]
    pkb = [nl.ndarray((PMAX, KB, IDX_D), dtype=bf16, buffer=nl.sbuf) for _ in range(PK_BUFS)]
    issued = [0]

    def gather_upto(m):  # blocks [issued, m) into their rotating buffers (block i: pkb[i % PK_BUFS])
        while issued[0] < min(m, len(blocks)):
            i = issued[0]
            jl, u, kb = blocks[i]
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # this DMA's own offset tile
            nisa.tensor_copy(dst=vi, src=c.rows_rq[:, jl * GRP + u, kb:kb + 1], engine=nisa.engine.gpsimd)
            nisa.dma_copy(dst=pkb[i % PK_BUFS].reshape((PMAX, ROWK)),
                          src=c.pk_rows.ap(pattern=[[ROWK, PMAX], [1, ROWK]], offset=0, vector_offset=vi,
                                           indirect_dim=0))
            issued[0] += 1

    qT, S, st, epi = {}, {}, {}, {}
    gather_upto(PK_PF)
    for i in range(len(chunks) + 3):
        if i < len(chunks):  # chunk i: its transposes and their PSUM copy
            bi, t0 = chunks[i]
            jl, u, kb = blocks[bi]
            if t0 == 0:
                gather_upto(bi + PK_PF + 1)
            if t0 == 0 and kb == 0 and u == 0:  # the group's q^T and score tile
                ps_q = nl.ndarray((IDX_D, n * IDX_H), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_q, data=c.q_sb[jl], engine=ten)
                qt = nl.ndarray((IDX_D, n * IDX_H), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qt, src=ps_q, engine=act)
                qT[jl] = qt
                S[jl] = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
            pt = nl.ndarray((IDX_D, TB, PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(TB):
                nisa.nc_transpose(dst=pt[:, k, :], data=pkb[bi % PK_BUFS][:, t0 + k, :], engine=ten)
            kT = nl.ndarray((IDX_D, TB, PMAX), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kT, src=pt, engine=act)
            st[i] = dict(kT=kT)
        if 0 <= i - 1 < len(chunks):  # chunk i - 1: the score matmuls [pools, (the request's row, head)]
            e = st[i - 1]
            jl, u, _ = blocks[chunks[i - 1][0]]
            ps = nl.ndarray((PMAX, TB, CH), dtype=f32, buffer=nl.psum)
            for k in range(TB):
                nisa.nc_matmul(dst=ps[:, k, :], stationary=e["kT"][:, k, :], moving=qT[jl][:, u * CH:(u + 1) * CH])
            e["ps"] = ps
        if 0 <= i - 2 < len(chunks):  # chunk i - 2: relu(s 128^-0.5) on ScalarE, into its epilogue group's tile
            g, k0 = (i - 2) // SC_EPI, ((i - 2) % SC_EPI) * TB
            if k0 == 0:
                epi[g] = nl.ndarray((PMAX, SC_EPI * TB, CH), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=epi[g][:, k0:k0 + TB, :], op=nl.relu, data=st[i - 2]["ps"], scale=IDX_D ** -0.5)
        if 0 <= i - 3 < len(chunks) and (i - 3) % SC_EPI == SC_EPI - 1:  # x wts and the 32-head sum over the group's
            # columns at once on VectorE (chunk i - 3 closes its epilogue group)
            g = (i - 3) // SC_EPI
            for i2 in range(g * SC_EPI, i - 2):
                st.pop(i2)
            bi, t0 = chunks[g * SC_EPI]
            jl, u, kb = blocks[bi]
            tn = SC_EPI * TB
            t0 += kb * KB
            r = epi.pop(g)
            w0 = (jl * n + u * NREQ) * IDX_H
            nisa.tensor_tensor(dst=r, data1=r, data2=c.wb[:, w0:w0 + CH].expand_dim(1).broadcast(1, tn),
                               op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=S[jl][:, u * NREQ:(u + 1) * NREQ, t0:t0 + tn].permute((0, 2, 1)),
                               data=r.reshape((PMAX, tn, NREQ, IDX_H)), op=nl.add, axis=3)
            if u == GRP - 1 and t0 + tn == NT:
                if c.debug:
                    nisa.dma_copy(dst=c.sc_out.ap(pattern=[[NT, PMAX], [c.Pl, n], [1, NT]],
                                                  offset=(c.b0 + jl * n) * c.Pl), src=S[jl])
                c.S[jl] = S.pop(jl)
                c.sc_done.add(jl)
        yield


def _rebind(fn, **names):
    """`fn` with the module functions `names` replaced in its calls (its own module is unchanged)."""
    return types.FunctionType(fn.__code__, {**fn.__globals__, **names}, fn.__name__, fn.__defaults__, fn.__closure__)


_run_n2 = _rebind(_R2._run_r2, _lane_sc=_lane_sc_n2)
_site_n2 = _rebind(_K3._site, _prologue=_prologue_n2, _run=_run_n2)
