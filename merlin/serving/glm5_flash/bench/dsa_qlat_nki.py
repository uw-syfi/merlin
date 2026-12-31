"""The level-4 CP decode site (`dsa_cp_site_r2_nki.cp_site_cc_r2_tkg`) with the q_lat chain inside the program.

Question: does moving q_lat's matmuls and its TP all-gather under the site's scores and selection shorten AgentX C32's
8-row decode iteration? Result, SIMULATED only (perf-sim of rank 0's static time, bench/block_gate.py arms c32n -> c32q):
22.45 -> 21.87 ms at 262,144 tokens, 23.40 -> 23.17 ms at 786,432. Not run on a device, and no profile uses it. On the CPU
(bench/dsa_qlat_sim.py) its outputs are bit for bit the served site's for the same q_lat; its q_lat differs from the served
ops' in 76 of 262,144 bf16 values, at the same distance from fp64.

`dsa.cp_decode` projects q = q_resid q_b^T and q_lat = (q w_uk) / 16 and all-gathers q_lat over the TP group before the
site starts, yet the site reads q_lat only in its attention prefixes, after the first request's selection. Here the site
takes q_resid and the two weights and computes this rank's q_lat (`_ql_task`: one more scheduler task from round 0, each
program half of the rank's heads, all rows), so the weight reads, the matmuls and the all-gather run beside the scores and
the selection, which leave TensorE and the DMA queue mostly idle. `_at_pre` waits for the gathered rows and is unchanged:
it reads them from c.qa in the layout the XLA all-gather + permute produced.

Numerics: q is an fp32 PSUM sum over the 12 k-tiles in order, rounded once to bf16; q_lat an fp32 sum over 2 k-tiles,
rounded once to bf16 with the exact scale 1/16. The design (the attention's collective under independent work of the same
kernel) follows the published description of TrnRT's dsa_satwfc; no code of it is used.

Barriers added: 2, both around the new all-gather, `_cc_gather`'s form: the source after both programs' halves are
written, the destination before either program reads it. The per-row copy c.qa is written and read by one program.
"""

import types

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_nki as _K3
from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_r2_nki as _R2
from merlin.serving.glm5_flash.neuron.ops.dsa_cp_site_nki import CC_CHUNK, HL
from merlin.serving.glm5_flash.neuron.ops.dsa_decode_nki import R as RL
from merlin.serving.glm5_flash.neuron.ops.dsa_front_nki import PMAX

QKD = 256  # dsa.QK_DIM
QRES = 1536  # dsa.Q_LORA
KT, DT, RT = QRES // PMAX, QKD // PMAX, RL // PMAX
SCALE = 1.0 / 16  # dsa.SCALE


class _SelReady(set):
    """`_run_r2` admits an attention prefix once its request is in c.sel_done: here also only once q_lat is gathered."""

    def __init__(self, c):
        super().__init__()
        self.c = c

    def __contains__(self, jl):
        return self.c.ql_done and super().__contains__(jl)


def cp_site_cc_r2q_tkg(q_idx, wts, pk_rows, base_r, start, q_resid, q_bt, w_uk, lat_rows, cp, n, Pl, world, debug=0):
    """q_resid [B, 1536] bf16, q_bt [1536, Hl 256] bf16 (q_b transposed), w_uk [Hl, 256, 512] bf16 in place of level 4's
    qa; every other argument and the outputs are `cp_site_cc_r2_tkg`'s (debug: also the gathered q_lat [B, 64, 512])."""
    B = q_idx.shape[0]
    Hl = HL // cp
    kernel_assert(tuple(q_resid.shape) == (B, QRES) and tuple(q_bt.shape) == (QRES, Hl * QKD)
                  and tuple(w_uk.shape) == (Hl, QKD, RL) and B <= PMAX and B * Hl <= PMAX,
                  f"q_resid {tuple(q_resid.shape)}, q_bt {tuple(q_bt.shape)}, w_uk {tuple(w_uk.shape)} at B {B}, cp {cp}")
    s = dict(_R2.sched_r2(B, Pl))
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    s["fly"] = min(s["fly"], B // nprog // 2)  # no more row pairs than the program has (gather buffers)
    qa = nl.ndarray((B, HL, RL), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # each program writes and reads its own rows

    def prologue(c):
        _R2._prologue_r2(c)
        c.ql_done, c.Hl = False, Hl
        c.sel_done = _SelReady(c)

    def run(c, sched):
        def lane(cc):  # the score lane, one step of the q_lat task after each of its steps, then the task's rest
            ql = _ql_task(cc, q_resid, q_bt, w_uk)
            for _ in _K3._lane_sc(cc):
                next(ql, None)
                yield
            yield from ql

        fn = _R2._run_r2
        types.FunctionType(fn.__code__, {**vars(_R2), "_lane_sc": lane}, fn.__name__)(c, sched)

    site = _R2._with(_K3._site, _prologue=prologue, _run=run)
    outs = site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, n, Pl, debug,
                {**s, "at_par": s["fly"], "at_par_r2": s["at_par"]}, world, CC_CHUNK)
    return outs + (qa,) if debug else outs


def _ql_task(c, q_resid, q_bt, w_uk):
    """Generator: this program's half of the rank's heads of q_lat for all B rows, the TP all-gather, and the program's
    rows of c.qa [row, 64 heads, 512] in global head order; then c.ql_done."""
    f32, bf16 = nl.float32, nl.bfloat16
    act, ten = nisa.engine.scalar, nisa.engine.tensor
    B, cp, Hl = c.B, c.cp, c.Hl
    hp = Hl // c.nprog
    h0 = c.pid * hp
    src = nl.ndarray((B, Hl, RL), dtype=bf16, buffer=nl.shared_hbm)

    def wb(h):  # q_b^T, head h: [128 k, k-tile, 256 out]
        t = nl.ndarray((PMAX, KT, QKD), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=q_bt.ap(pattern=[[Hl * QKD, PMAX], [PMAX * Hl * QKD, KT], [1, QKD]],
                                         offset=(h0 + h) * QKD))
        return t

    def wk(h):  # w_uk, head h: [128 k, k-tile, 512 out]
        t = nl.ndarray((PMAX, DT, RL), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=w_uk.ap(pattern=[[RL, PMAX], [PMAX * RL, DT], [1, RL]], offset=(h0 + h) * QKD * RL))
        return t

    x = nl.ndarray((B, QRES), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=q_resid.ap(pattern=[[QRES, B], [1, QRES]]))
    ahead = (wb(0), wk(0))
    yield
    ps_x = nl.ndarray((PMAX, KT * B), dtype=bf16, buffer=nl.psum)  # exact transposes
    for k in range(KT):
        nisa.nc_transpose(dst=ps_x[:, k * B:(k + 1) * B], data=x[:, k * PMAX:(k + 1) * PMAX], engine=ten)
    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xT.reshape((PMAX, KT * B)), src=ps_x, engine=act)
    yield
    for h in range(hp):
        w1, w2 = ahead
        ahead = (wb(h + 1), wk(h + 1)) if h + 1 < hp else None  # the next head's weights behind this head's matmuls
        ps_q = nl.ndarray((PMAX, DT, B), dtype=f32, buffer=nl.psum)
        for t in range(DT):
            for k in range(KT):
                nisa.nc_matmul(dst=ps_q[:, t, :], stationary=w1[:, k, t * PMAX:(t + 1) * PMAX], moving=xT[:, k, :],
                               accumulate=k > 0)
        yield
        qT = nl.ndarray((PMAX, DT, B), dtype=bf16, buffer=nl.sbuf)  # q, rounded once
        nisa.tensor_copy(dst=qT, src=ps_q, engine=act)
        yield
        ps_l = nl.ndarray((PMAX, RT, B), dtype=f32, buffer=nl.psum)
        for r in range(RT):
            for t in range(DT):
                nisa.nc_matmul(dst=ps_l[:, r, :], stationary=w2[:, t, r * PMAX:(r + 1) * PMAX], moving=qT[:, t, :],
                               accumulate=t > 0)
        yield
        lT = nl.ndarray((PMAX, RT, B), dtype=bf16, buffer=nl.sbuf)  # q_lat, rounded once (1/16 is exact)
        nisa.activation(dst=lT, op=nl.copy, data=ps_l, scale=SCALE)
        yield
        ps_o = nl.ndarray((B, RL), dtype=bf16, buffer=nl.psum)
        for r in range(RT):
            nisa.nc_transpose(dst=ps_o[:, r * PMAX:(r + 1) * PMAX], data=lT[:, r, :], engine=ten)
        o = nl.ndarray((B, RL), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o, src=ps_o, engine=act)
        nisa.dma_copy(dst=src.ap(pattern=[[Hl * RL, B], [1, RL]], offset=(h0 + h) * RL), src=o)
        yield
    nisa.core_barrier(data=src, cores=(0, 1))  # both programs' heads written before the send
    dst = nl.ndarray((cp * B, Hl, RL), dtype=bf16, buffer=nl.shared_hbm)
    ncc.all_gather(srcs=[src.reshape((B * Hl, RL))], dsts=[dst.reshape((cp * B * Hl, RL))], replica_group=c.grp,
                   collective_dim=0)
    nisa.core_barrier(data=dst, cores=(0, 1))  # received before either program reads
    yield
    # rows [b0, b0 + Bp) of every rank, stored row-major by global head r Hl + h
    g = nl.ndarray((c.Bp * Hl, cp, RL), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g, src=dst.ap(pattern=[[RL, c.Bp * Hl], [B * Hl * RL, cp], [1, RL]], offset=c.b0 * Hl * RL))
    for b in range(c.Bp):
        nisa.dma_copy(dst=c.qa.ap(pattern=[[RL, Hl], [Hl * RL, cp], [1, RL]], offset=(c.b0 + b) * cp * Hl * RL),
                      src=g[b * Hl:(b + 1) * Hl, :, :])
    c.ql_done = True
    yield
