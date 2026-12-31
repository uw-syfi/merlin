"""glm-agentx-uc-c64 plan 14 step 1: the re-pipelined one-program CP decode site (`dsa_cp_site_r2_nki`, `dsa_cp_fuse`
4) at 3 verify rows per request (MTP k 2). A module of its own: the 4-row and 2-row sites' files, and so their
compile-cache keys, stay as they were.

As at 2 rows per request (`dsa_cp_site_r2n2_nki`), every stage behind the scores works per row, so the program IS
level 4's 4-row program (`_K3._site` at n 4) on groups of 4 consecutive rows, whichever requests they belong to: a
program's 12 rows are requests aaabbbcccddd = groups {aaab} {bbcc} {cddd} (24 rows; B a multiple of 24). Only the score
lane differs (`_lane_sc_n3`): it runs per REQUEST, 4 key streams per program (not one per request and group: 6), each
into matmuls of 96 (row, head) columns whose rows go to the score tiles of the one or two groups that hold them. A
group's selection may start when the last request with a row in it is scored: group g after request g + 1.

Contract (rows b, requests of 3 rows): sel, candidates, keep, stats and scores bitwise level 2's at n 3 (the scores are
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
from .dsa_cp_site_nki import ARENA_SHIFT, CC_CHUNK, IDX_D, IDX_H, KB, LT_BUFS, PK_BUFS, PK_PF, ROWK, RPP, SC_EPI
from .dsa_front_nki import PMAX, TOPK

NREQ = 3  # verify rows per request
GRP_ROWS = 4  # rows per group
SC_TB = 4  # key columns per score step: 4 x 96 (row, head) columns <= one 512-column PSUM bank, KB a multiple of it
# the schedules: level 4's names (`dsa_cp_site_r2_nki.SCHED_R2`), the 2-row site's choice per bucket, checked on this
# program's region-level perf-sim (ops/dsa.md has the table)
SCHED_N3 = dict(_R2.SCHED_R2)
SCHED_N3_AT = {(24, Pl): {"fly": 3} for Pl in (12288, 20480, 24576, 28672, 32768)}


def sched_n3(B, Pl):
    """The schedule at B rows and Pl local pools (static at trace time; no output depends on it)."""
    return {**SCHED_N3, **SCHED_N3_AT.get((int(B), int(Pl)), {})}


def cp_site_cc_r2n3_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, debug=0):
    """glm-agentx-uc-c64 plan 14 step 1 (impl rev p14s1.2): `cp_site_cc_r2_tkg` at n 3, B a multiple of 24, on
    `sched_n3(B, Pl)` (module docstring). Outputs as level 3's site."""
    B = q_idx.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    kernel_assert(n == NREQ, f"cp_site_cc_r2n3_tkg runs {NREQ} rows per request, got {n}")
    kernel_assert(B % (NREQ * GRP_ROWS * nprog) == 0,
                  f"cp_site_cc_r2n3_tkg needs whole requests and whole 4-row groups in each of {nprog} programs: B {B}")
    s = sched_n3(B, Pl)
    kernel_assert(LT_BUFS > s["pre_par"] * s["pre"], f"LT_BUFS {LT_BUFS} must exceed pre_par x pre ({s})")
    return _site_n3(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, GRP_ROWS, Pl, debug,
                    {**s, "at_par": s["fly"], "at_par_r2": s["at_par"]}, world, CC_CHUNK)


def _prologue_n3(c):
    """Level 4's prologue on the 4-row groups, plus every request's own key block rows."""
    _R2._prologue_r2(c)
    _req_block_rows(c)


def _req_block_rows(c):
    """c.rows_rq [128, requests of the program, NB] int32: `_prologue`'s gk24 block rows (request j, block kb, partition
    p -> min(b0_j + (l >> 9), npage - 1) x 16 + ((l & 511) >> 5), l = p NT + 32 kb, b0_j = base_r[j NREQ] >> (11 + log2
    cp); fp32 below 2^24: exact), one per request instead of one per group."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    NB, RQ = c.NB, c.Bp // NREQ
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


def _lane_sc_n3(c):
    """`dsa_cp_site_nki._lane_sc` per request: its 3 rows scored against its own keys, one chunk of SC_TB key columns
    per step (SC_TB transposes and matmuls of 96 columns), the same skew between a chunk's stages. S[g] [128, 4, NT],
    group g's scores, is written by the requests with rows in it and handed over (`c.sc_done`) after the last."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, ten = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    n, NT, NB = c.n, c.NT, c.NB
    CH, TB, RQ = NREQ * IDX_H, SC_TB, c.Bp // NREQ
    kernel_assert(TB * CH <= 512 and KB % (TB * SC_EPI) == 0, "an epilogue group must stay inside one key block")
    blocks = [(u, kb) for u in range(RQ) for kb in range(NB)]
    chunks = [(bi, t0) for bi in range(len(blocks)) for t0 in range(0, KB, TB)]
    pkb = [nl.ndarray((PMAX, KB, IDX_D), dtype=bf16, buffer=nl.sbuf) for _ in range(PK_BUFS)]
    issued = [0]

    def gather_upto(m):  # blocks [issued, m) into their rotating buffers (block i: pkb[i % PK_BUFS])
        while issued[0] < min(m, len(blocks)):
            i = issued[0]
            u, kb = blocks[i]
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # this DMA's own offset tile
            nisa.tensor_copy(dst=vi, src=c.rows_rq[:, u, kb:kb + 1], engine=nisa.engine.gpsimd)
            nisa.dma_copy(dst=pkb[i % PK_BUFS].reshape((PMAX, ROWK)),
                          src=c.pk_rows.ap(pattern=[[ROWK, PMAX], [1, ROWK]], offset=0, vector_offset=vi,
                                           indirect_dim=0))
            issued[0] += 1

    # the program's q^T [d, (row, head)]: request u's 96 columns cross the 4-row q tiles
    qT = nl.ndarray((IDX_D, c.Bp * IDX_H), dtype=bf16, buffer=nl.sbuf)
    for g in range(c.Rp):
        ps_q = nl.ndarray((IDX_D, n * IDX_H), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_q, data=c.q_sb[g], engine=ten)
        nisa.tensor_copy(dst=qT[:, g * n * IDX_H:(g + 1) * n * IDX_H], src=ps_q, engine=act)

    S, st, epi = {}, {}, {}
    gather_upto(PK_PF)
    for i in range(len(chunks) + 3):
        if i < len(chunks):  # chunk i: its transposes and their PSUM copy
            bi, t0 = chunks[i]
            if t0 == 0:
                gather_upto(bi + PK_PF + 1)
            pt = nl.ndarray((IDX_D, TB, PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(TB):
                nisa.nc_transpose(dst=pt[:, k, :], data=pkb[bi % PK_BUFS][:, t0 + k, :], engine=ten)
            kT = nl.ndarray((IDX_D, TB, PMAX), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kT, src=pt, engine=act)
            st[i] = dict(kT=kT)
        if 0 <= i - 1 < len(chunks):  # chunk i - 1: the score matmuls [pools, (the request's row, head)]
            e = st[i - 1]
            u, _ = blocks[chunks[i - 1][0]]
            ps = nl.ndarray((PMAX, TB, CH), dtype=f32, buffer=nl.psum)
            for k in range(TB):
                nisa.nc_matmul(dst=ps[:, k, :], stationary=e["kT"][:, k, :], moving=qT[:, u * CH:(u + 1) * CH])
            e["ps"] = ps
        if 0 <= i - 2 < len(chunks):  # chunk i - 2: relu(s 128^-0.5) on ScalarE, into its epilogue group's tile
            g, k0 = (i - 2) // SC_EPI, ((i - 2) % SC_EPI) * TB
            if k0 == 0:
                epi[g] = nl.ndarray((PMAX, SC_EPI * TB, CH), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=epi[g][:, k0:k0 + TB, :], op=nl.relu, data=st[i - 2]["ps"], scale=IDX_D ** -0.5)
        if 0 <= i - 3 < len(chunks) and (i - 3) % SC_EPI == SC_EPI - 1:  # x wts and the 32-head sums over the epilogue
            # group's columns on VectorE (chunk i - 3 closes it): one sum per row group the request has rows in
            g = (i - 3) // SC_EPI
            for i2 in range(g * SC_EPI, i - 2):
                st.pop(i2)
            bi, t0 = chunks[g * SC_EPI]
            u, kb = blocks[bi]
            tn = SC_EPI * TB
            t0 += kb * KB
            r = epi.pop(g)
            nisa.tensor_tensor(dst=r, data1=r, data2=c.wb[:, u * CH:(u + 1) * CH].expand_dim(1).broadcast(1, tn),
                               op=nl.multiply, engine=vec)
            r4 = r.reshape((PMAX, tn, NREQ, IDX_H))
            b = u * NREQ
            while b < (u + 1) * NREQ:  # rows [b, e) of the request: group b // n's rows b % n ..
                jl = b // n
                e = min((jl + 1) * n, (u + 1) * NREQ)
                if jl not in S:
                    S[jl] = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=S[jl][:, b - jl * n:e - jl * n, t0:t0 + tn].permute((0, 2, 1)),
                                   data=r4[:, :, b - u * NREQ:e - u * NREQ, :], op=nl.add, axis=3)
                if t0 + tn == NT and e == (jl + 1) * n:  # the group's last row is scored
                    if c.debug:
                        nisa.dma_copy(dst=c.sc_out.ap(pattern=[[NT, PMAX], [c.Pl, n], [1, NT]],
                                                      offset=(c.b0 + jl * n) * c.Pl), src=S[jl])
                    c.S[jl] = S.pop(jl)
                    c.sc_done.add(jl)
                b = e
        yield


def _rebind(fn, **names):
    """`fn` with the module functions `names` replaced in its calls (its own module is unchanged)."""
    return types.FunctionType(fn.__code__, {**fn.__globals__, **names}, fn.__name__, fn.__defaults__, fn.__closure__)


_run_n3 = _rebind(_R2._run_r2, _lane_sc=_lane_sc_n3)
_site_n3 = _rebind(_K3._site, _prologue=_prologue_n3, _run=_run_n3)
