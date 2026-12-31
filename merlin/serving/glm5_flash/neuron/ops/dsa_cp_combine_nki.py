"""glm-agentx-uc-c32 plan 56: the CP decode combine of `dsa._cp_combine` as ONE NKI program on the LNC2 grid, in place
of the XLA ops between the attention site (or the decode calls) and the o reduce-scatter: the lse merge over the stripe,
the fp32 weighting of the partials and the reduce-scatter's layout. The lse_r and its TP all-gather before it, and the
reduce-scatter and w_uv after it, stay the served XLA ops (`dsa._cp_combine`). Served on AGENTX_UC_C64_PD_D
(Profile.dsa_cp_combine "nki" -> dsa.CP_COMBINE, `dsa.set_cp_combine`). Plain function: the caller applies `nki.jit`
and launches it on the LNC2 grid (`[2]`).

`cp_combine_tkg(la, lse_r, o0, o1=None, ..., o7=None)` -> contrib [cp, B, Hl, R] fp32 (impl rev p56s1.1)

    la      [cp, B, H] fp32   the TP all-gather of every stripe's lse_r, stripe order (H = cp Hl; identical on every
                              rank of the group)
    lse_r   [B, H] fp32       this rank's lse_r = log(st[1]) - st[0] (XLA, as served: la[tp_rank] bit for bit)
    o0..o7  [B_k, H, R] bf16  the partials normalised over this rank's keys, AS PRODUCED, rows in order: the level-3 / 4
                              site's o_lat (one piece of B rows), or the decode calls' 4-row pieces (levels 0-2), so no
                              XLA concatenation of them runs first. Unused pieces are None.

    contrib[r, b, i, :] = float(o[b, r Hl + i, :]) * wgt[b, r Hl + i], per (row b, head h) with the served fp32 ops in
    the served order: mx = max_s la[s], e_s = exp(la[s] - mx), tot = ((e_0 + e_1) + e_2) ... + e_{cp - 1},
    lse = mx + log(tot), wgt = exp(lse_r - lse). The XLA reduce-scatter takes contrib.view(cp B, Hl R) unchanged.

Instructions, each the one the XLA lowering of `dsa._cp_combine` runs per element (its BIR at fbed4a0e: VectorE
TensorReduce max over the stripes, VectorE TensorTensor subtract, ScalarE Activation Exp / Ln with scale 1.0 and no
bias, VectorE TensorTensor adds in stripe order, VectorE TensorScalarPtr multiply of the bf16 partials by the per-row
fp32 weight), so the program is bitwise the XLA combine where the region's ACT tables are the same (Ln and Exp of
`natural_log_exp_and_others`: the only ln table the served regions load). The start-up self-test
(`selftest.cp_combine_case_run`) checks it on the device against the XLA combine, every rank, and fails closed.

Layout: program p of the 2 owns destination stripes [p NR, (p + 1) NR) (NR = cp / 2); partition q = j B + b holds row
b's Hl heads of destination stripe p NR + j. Its contrib block [Q = NR B, Hl, R] fp32 is contiguous and q-linear in
HBM, so each head chunk is stored by ONE DMA for the whole program. The partials stream in HCH-head chunks through a
ring of NSL slots (bf16 in, fp32 out: (2 + 4) R HCH NSL bytes per partition), the loads of chunk c + 1 issued before
the multiply of chunk c; the lse merge's own tiles are < 1 KiB per partition.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
MAX_PIECES = 8  # o0 .. o7: the decode calls' 4-row pieces of up to 32 rows (B <= 32 at cp 8: NR B <= 128)
HCH = 2  # heads per multiply / store chunk
NSL = 2  # ring slots of the partials (bf16) and of the weighted partials (fp32)


def cp_combine_tkg(la, lse_r, o0, o1=None, o2=None, o3=None, o4=None, o5=None, o6=None, o7=None):
    """glm-agentx-uc-c32 plan 56 (impl rev p56s1.1, HCH / NSL above): the CP decode combine, bitwise the XLA ops of
    `dsa._cp_combine` (module docstring). o0 .. o7: the partials' row pieces in row order (None: unused)."""
    return _combine(la, lse_r, tuple(o for o in (o0, o1, o2, o3, o4, o5, o6, o7) if o is not None))


def _combine(la, lse_r, pieces):
    cp, B, H = la.shape
    R = pieces[0].shape[2]
    Hl = H // cp
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    rows = [int(o.shape[0]) for o in pieces]
    kernel_assert(sum(rows) == B and all(o.shape[1] == H and o.shape[2] == R for o in pieces),
                  "cp_combine_tkg: the pieces must hold B rows of [H, R] in order")
    kernel_assert(cp % nprog == 0 and H == cp * Hl and Hl % HCH == 0, "cp_combine_tkg: cp, H and Hl must split")
    kernel_assert(tuple(lse_r.shape) == (B, H), "cp_combine_tkg: lse_r must be [B, H]")
    NR = cp // nprog
    Q = NR * B
    kernel_assert(Q <= PMAX, f"cp_combine_tkg: {NR} stripes x {B} rows exceed {PMAX} partitions")
    f32, bf16 = nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge

    out = nl.ndarray((cp, B, Hl, R), dtype=f32, buffer=nl.shared_hbm)

    # ---- the lse merge's inputs: per destination stripe j of this program, row b on partition j B + b
    la_sb = nl.ndarray((Q, cp, Hl), dtype=f32, buffer=nl.sbuf)  # [q, stripe s, head i] = la[s, b, h0 + i]
    lr_sb = nl.ndarray((Q, Hl), dtype=f32, buffer=nl.sbuf)
    for j in range(NR):
        h0 = (pid * NR + j) * Hl
        q0 = j * B
        nisa.dma_copy(dst=la_sb[q0:q0 + B, :, :], src=la.ap(pattern=[[H, B], [B * H, cp], [1, Hl]], offset=h0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else aq)
        nisa.dma_copy(dst=lr_sb[q0:q0 + B, :], src=lse_r.ap(pattern=[[H, B], [1, Hl]], offset=h0),
                      dge_mode=hw, engine=aq if j % 2 == 0 else sp)

    # ---- the partials stream through the ring, HCH heads per chunk (each piece's rows straight from its own tensor)
    o_ring = nl.ndarray((Q, NSL, HCH, R), dtype=bf16, buffer=nl.sbuf)
    c_ring = nl.ndarray((Q, NSL, HCH, R), dtype=f32, buffer=nl.sbuf)
    NC = Hl // HCH

    def load_chunk(c):
        k = 0
        for j in range(NR):
            h0 = (pid * NR + j) * Hl + c * HCH
            r0 = 0
            for o, n in zip(pieces, rows):
                q0 = j * B + r0
                nisa.dma_copy(dst=o_ring[q0:q0 + n, c % NSL, :, :],
                              src=o.ap(pattern=[[H * R, n], [R, HCH], [1, R]], offset=h0 * R),
                              dge_mode=hw, engine=sp if (k + c) % 2 == 0 else aq)
                r0 += n
                k += 1

    load_chunk(0)  # the first chunk's loads run under the lse merge

    # ---- the lse merge over the stripes (fixed stripe order), then the weights exp(lse_r - lse)
    mx = nl.ndarray((Q, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=la_sb.permute((0, 2, 1)), axis=2)  # exact in any order
    ee = nl.ndarray((Q, cp, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ee, data1=la_sb, data2=mx.expand_dim(1).broadcast(1, cp), op=nl.subtract, engine=vec)
    nisa.activation(dst=ee, op=nl.exp, data=ee)  # e_s = exp(la[s] - mx)
    tot = nl.ndarray((Q, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=tot, data1=ee[:, 0, :], data2=ee[:, 1, :], op=nl.add, engine=vec)
    for s in range(2, cp):  # ((e_0 + e_1) + e_2) + ...: the served chain's order
        nisa.tensor_tensor(dst=tot, data1=tot, data2=ee[:, s, :], op=nl.add, engine=vec)
    lse = nl.ndarray((Q, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=lse, op=nl.log, data=tot)
    nisa.tensor_tensor(dst=lse, data1=mx, data2=lse, op=nl.add, engine=vec)  # lse = mx + log(tot)
    wgt = nl.ndarray((Q, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=wgt, data1=lr_sb, data2=lse, op=nl.subtract, engine=vec)
    nisa.activation(dst=wgt, op=nl.exp, data=wgt)  # wgt = exp(lse_r - lse)

    # ---- contrib = float(o) * wgt per head (TensorScalarPtr, the XLA multiply's), stored q-linearly per chunk
    base = pid * NR * B * Hl * R
    for c in range(NC):
        if c + 1 < NC and NSL > 1:
            load_chunk(c + 1)  # the next chunk's loads under this chunk's multiply (its slot was stored NSL chunks ago)
        for i in range(HCH):
            h = c * HCH + i
            nisa.tensor_scalar(dst=c_ring[:, c % NSL, i, :], data=o_ring[:, c % NSL, i, :], op0=nl.multiply,
                               operand0=wgt[:, h:h + 1], engine=vec)
        nisa.dma_copy(dst=out.ap(pattern=[[Hl * R, Q], [R, HCH], [1, R]], offset=base + c * HCH * R),
                      src=c_ring[:, c % NSL, :, :], dge_mode=hw, engine=sp if c % 2 == 0 else aq)
        if c + 1 < NC and NSL == 1:
            load_chunk(c + 1)  # one slot: the next chunk's loads after this chunk's multiply read it
    return out
