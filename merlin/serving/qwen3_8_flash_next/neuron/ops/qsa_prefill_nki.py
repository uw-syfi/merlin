"""QSA prefill attention over a group-selection mask, one NKI kernel (qsa.md "Round 9"). Plain function: the caller
applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

`qsa_prefill_attn_masked(q, k_sb, v_sb, sel, aux, trips)` -> o [T, H, 256] bf16, for every row t and head h

    o[t, h] = sum_s softmax_s(q[t, h] . k[s] + bias[t, s]) * v[s]        fp32 logits and statistics, P in bf16

over the keys s of the context (one KV head, the rank's H query heads all use it), with bias 0 for a kept token (its
4-token group selected, or the open group's causal tail: tokens 4 nvis .. pos) and -1e30 otherwise. That is
`qsa.attn_torch_dense`'s attended set (`_dense_mask`) and math (fp32 logits / softmax statistics, P bf16, P @ V
accumulated in fp32), as a flash attention that never writes the [H, T, C] logits to HBM. q carries the 1/16 scale
(exact in bf16).

The body is glmflash's `dsa_prefill_long_nki._prefill` (scan form) with QSA's operands: separate K and V (head dim
256: two 128-row contraction chunks for q . k, V as the 256-wide moving operand of P @ V), a bf16 0/1 group mask.
Per 128-row block, ONE `nl.fori_loop` over the block's 2048-key superblocks with a runtime trip count (`trips[b]`:
the superblocks up to the block's last row, so a chunk early in its context bucket does not scan the bucket's empty
tail); per superblock the keys and values are read by a scalar-offset HWDGE read at an SBUF counter, K is transposed
in SBUF by bit-exact TensorE transposes, the group mask is read at a second counter; per head the logits (one fp32
PSUM bank per 512 keys), bias add + tile maxima (VectorE), exp with the fused row sum (ScalarE), P^T (TensorE
transposes) and P @ V into an fp32 accumulator with the online-softmax rescale. Head h + 1's logits matmuls are
issued before head h's softmax tail (software pipeline, buffers alternate by head parity).

Inputs (HBM):
    q      [T, H, 256] bf16     T a multiple of 128 (query rows; scaled by 1/16)
    k_sb   [NSB, 2048 * 256] bf16  the gathered context keys per 2048-key superblock (C = NSB * 2048)
    v_sb   [NSB, 2048 * 256] bf16  the values, same layout
    sel    [T * NSB, 512] bf16  0 / 1 group mask: row t's groups [512 i, 512 (i + 1)) at row t * NSB + i (the
                                [T, C / 4] mask viewed flat: no copy). Groups >= nvis must be 0.
    aux    [T, 4] fp32          (nvis = (pos + 1) // 4, cnt = (pos + 1) % 4, 0, 0) per row
    trips  [T / 128, 1] int32   superblocks of each 128-row block, 1 <= trips[b] <= NSB
Online softmax: the running max starts at -1e30; a superblock whose keys are all dropped for a row while the row has
no kept key yet gives m = -1e30 and P = 1 that the next real maximum cancels exactly (exp(-1e30 - m) == 0). Every row
keeps at least one key (a visible selected group or a non-empty tail), so the final statistics are real.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
D = 256  # head dim
NCH = D // PMAX  # contraction chunks of q . k
KT = 512  # keys per logits tile (one fp32 PSUM bank)
SB = 2048  # keys per superblock (one loop iteration)
SB_TILES = SB // KT  # 4
NSUB = SB // PMAX  # 16 key sub-tiles of 128
SB_GROUPS = SB // 4  # 512 groups per superblock
TR_BANK = 8  # bf16 [128, 128] transposes per PSUM bank
NEG = -1.0e30
HEAD_BUFS = 2  # per-head SBUF sets (softmax / P^T buffers) alternate by head parity


def split_blocks_even(nblk, nprog):
    """Row blocks of each program: block b to program b % nprog."""
    return [[b for b in range(nblk) if b % nprog == p] for p in range(nprog)]


def qsa_prefill_attn_masked(q, k_sb, v_sb, sel, aux, trips):
    T, H, Dq = q.shape
    NSBA, W = k_sb.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Dq == D and W == SB * D and tuple(v_sb.shape) == (NSBA, W),
                  f"qsa_prefill_attn_masked needs q [T, H, {D}], k_sb / v_sb [NSB, {SB * D}]: {tuple(q.shape)}, "
                  f"{tuple(k_sb.shape)}, {tuple(v_sb.shape)}")
    kernel_assert(T % PMAX == 0 and tuple(sel.shape) == (T * NSBA, SB_GROUPS) and tuple(aux.shape) == (T, 4),
                  f"T % {PMAX} == 0, sel [T * NSB, {SB_GROUPS}], aux [T, 4]: T={T}, sel {tuple(sel.shape)}, "
                  f"aux {tuple(aux.shape)}")
    nblk = T // PMAX
    kernel_assert(tuple(trips.shape) == (nblk, 1), f"trips [{nblk}, 1]: {tuple(trips.shape)}")
    f32, bf16, i32 = nl.float32, q.dtype, nl.int32
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    HD = H * D
    n_sb = NSBA

    o = nl.ndarray((T, H, D), dtype=bf16, buffer=nl.shared_hbm)

    # ---- constants
    jli = nl.ndarray((PMAX, SB_GROUPS), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=jli, pattern=[[1, SB_GROUPS]], offset=0, channel_multiplier=0)
    jl = nl.ndarray((PMAX, SB_GROUPS), dtype=f32, buffer=nl.sbuf)  # group index within the superblock
    nisa.tensor_copy(dst=jl, src=jli, engine=vec)
    ii = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ii, pattern=[[1, 4]], offset=0, channel_multiplier=0)
    i4 = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # token-in-group index
    nisa.tensor_copy(dst=i4, src=ii, engine=vec)

    mine = split_blocks_even(nblk, nprog)
    for prog in range(nprog):
        if nprog > 1 and prog != pid:
            continue
        for blk in mine[prog]:
            q0 = blk * PMAX
            # ---- the block's inputs and loop state (allocated before its loop)
            q_in = nl.ndarray((PMAX, HD), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_in, src=q.ap(pattern=[[HD, PMAX], [1, HD]], offset=q0 * HD),
                          engine=nisa.engine.sync, dge_mode=hw)
            a_sb = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=a_sb, src=aux.ap(pattern=[[4, PMAX], [1, 4]], offset=q0 * 4),
                          engine=nisa.engine.scalar, dge_mode=hw)
            qT = nl.ndarray((PMAX, H * NCH, PMAX), dtype=bf16, buffer=nl.sbuf)  # [d, (h, c), row]
            for g0 in range(0, H * NCH, TR_BANK):
                n = min(TR_BANK, H * NCH - g0)
                pq = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                for kk in range(n):
                    hc = g0 + kk
                    nisa.nc_transpose(dst=pq[:, kk * PMAX:(kk + 1) * PMAX], data=q_in[:, hc * PMAX:(hc + 1) * PMAX],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=qT[:, g0:g0 + n, :].reshape((PMAX, n * PMAX)), src=pq[:, 0:n * PMAX],
                                 engine=vec if (g0 // TR_BANK) % 2 == 0 else act)
            acc = nl.ndarray((PMAX, H, D), dtype=f32, buffer=nl.sbuf)  # unnormalised output
            nisa.memset(dst=acc, value=0.0)
            m_run = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)  # running max
            nisa.memset(dst=m_run, value=NEG)
            l_run = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)  # running sum
            nisa.memset(dst=l_run, value=0.0)
            nvr = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # nvis - 512 * iteration: the open group, relative
            nisa.tensor_copy(dst=nvr, src=a_sb[:, 0:1], engine=vec)
            sbc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # superblock counter (K / V rows)
            nisa.memset(dst=sbc, value=0)
            sc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # the mask row offset of the iteration
            nisa.memset(dst=sc, value=0)
            tr_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tr_sb, src=trips.ap(pattern=[[1, 1], [1, 1]], offset=blk))
            n_reg = nisa.register_alloc()
            nisa.register_load(dst=n_reg, src=tr_sb)
            k_in = nl.ndarray((PMAX, NSUB, D), dtype=bf16, buffer=nl.sbuf)  # keys [key % 128, key // 128, d]
            v_in = nl.ndarray((PMAX, NSUB, D), dtype=bf16, buffer=nl.sbuf)
            kT = nl.ndarray((PMAX, NCH, SB), dtype=bf16, buffer=nl.sbuf)  # keys^T [d % 128, d // 128, key]
            s_sb = nl.ndarray((PMAX, SB_GROUPS), dtype=sel.dtype, buffer=nl.sbuf)
            opc = nl.ndarray((PMAX, SB_GROUPS), dtype=f32, buffer=nl.sbuf)
            code = nl.ndarray((PMAX, SB_GROUPS), dtype=f32, buffer=nl.sbuf)
            keep = nl.ndarray((PMAX, SB_GROUPS, 4), dtype=bf16, buffer=nl.sbuf)
            b_sb = nl.ndarray((PMAX, SB), dtype=bf16, buffer=nl.sbuf)  # 0 kept / -1e30 dropped
            S_ = [[nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.sbuf) for _ in range(SB_TILES)]
                  for _ in range(HEAD_BUFS)]
            mx_ = [nl.ndarray((PMAX, SB_TILES + 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            negm_ = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            P_sb_ = [nl.ndarray((PMAX, SB), dtype=bf16, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            rs_ = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            corr_ = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            PT_ = [nl.ndarray((PMAX, NSUB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]

            def body(_, q0=q0, k_in=k_in, v_in=v_in, kT=kT, s_sb=s_sb, opc=opc, code=code, keep=keep, b_sb=b_sb,
                     S_=S_, mx_=mx_, negm_=negm_, P_sb_=P_sb_, rs_=rs_, corr_=corr_, PT_=PT_, acc=acc, m_run=m_run,
                     l_run=l_run, nvr=nvr, sbc=sbc, sc=sc, qT=qT, a_sb=a_sb):
                # ---- the superblock's keys / values (counter sbc) and the rows' group mask (counter sc)
                nisa.dma_copy(dst=k_in, src=k_sb.ap(pattern=[[D, PMAX], [PMAX * D, NSUB], [1, D]], offset=0,
                                                    scalar_offset=sbc, indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=v_in, src=v_sb.ap(pattern=[[D, PMAX], [PMAX * D, NSUB], [1, D]], offset=0,
                                                    scalar_offset=sbc, indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.sync)
                nisa.dma_copy(dst=s_sb, src=sel.ap(pattern=[[n_sb * SB_GROUPS, PMAX], [1, SB_GROUPS]],
                                                   offset=q0 * n_sb * SB_GROUPS, scalar_offset=sc, indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.scalar)
                nisa.tensor_scalar(dst=sbc, data=sbc, op0=nl.add, operand0=1)
                nisa.tensor_scalar(dst=sc, data=sc, op0=nl.add, operand0=1)
                # ---- keys^T by bit-exact TensorE transposes: kT[d, key] = k[key, d]
                for c in range(NCH):
                    for j0 in range(0, NSUB, TR_BANK):
                        pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                        for kk in range(TR_BANK):
                            j = j0 + kk
                            nisa.nc_transpose(dst=pt[:, kk * PMAX:(kk + 1) * PMAX],
                                              data=k_in[:, j, c * PMAX:(c + 1) * PMAX], engine=nisa.engine.tensor)
                        nisa.tensor_copy(dst=kT[:, c, j0 * PMAX:(j0 + TR_BANK) * PMAX], src=pt,
                                         engine=vec if (c * 2 + j0 // TR_BANK) % 2 == 0 else act)
                # ---- the token bias of the superblock: group selected (x4 tokens) or the open group's tail
                nisa.tensor_scalar(dst=opc, data=jl, op0=nl.equal, operand0=nvr[:, 0:1], op1=nl.multiply,
                                   operand1=a_sb[:, 1:2], engine=vec)
                nisa.scalar_tensor_tensor(dst=code, data=s_sb, op0=nl.multiply, operand0=4.0, op1=nl.add,
                                          operand1=opc)
                nisa.tensor_tensor(dst=keep, data1=code.expand_dim(2).broadcast(2, 4),
                                   data2=i4.expand_dim(1).broadcast(1, SB_GROUPS), op=nl.greater, engine=vec)
                nisa.activation(dst=b_sb, op=nl.copy, data=keep.reshape((PMAX, SB)), bias=-1.0e30, scale=1.0e30)
                nisa.tensor_scalar(dst=nvr, data=nvr, op0=nl.subtract, operand0=float(SB_GROUPS), engine=vec)

                def logits_mm(h):
                    """q . k for the head: one PSUM bank per 512-key tile (all four live until `logits_evac`)."""
                    ps = []
                    for i in range(SB_TILES):
                        s_ps = nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.psum)
                        for c in range(NCH):
                            nisa.nc_matmul(dst=s_ps, stationary=qT[:, h * NCH + c, :],
                                           moving=kT[:, c, i * KT:(i + 1) * KT], accumulate=bool(c > 0))
                        ps.append(s_ps)
                    return ps

                def logits_evac(h, ps):
                    """S = logits + bias (fp32) and the tile maxima."""
                    S, mx = S_[h % HEAD_BUFS], mx_[h % HEAD_BUFS]
                    for i in range(SB_TILES):
                        nisa.tensor_tensor(dst=S[i], data1=ps[i], data2=b_sb[:, i * KT:(i + 1) * KT], op=nl.add,
                                           engine=vec)
                        nisa.tensor_reduce(dst=mx[:, i:i + 1], op=nl.maximum, data=S[i], axis=1)

                def softmax_pv(h, between=None):
                    S, mx, negm, P_sb, rs, corr, PT = (S_[h % HEAD_BUFS], mx_[h % HEAD_BUFS], negm_[h % HEAD_BUFS],
                                                       P_sb_[h % HEAD_BUFS], rs_[h % HEAD_BUFS], corr_[h % HEAD_BUFS],
                                                       PT_[h % HEAD_BUFS])
                    nisa.tensor_copy(dst=mx[:, SB_TILES:SB_TILES + 1], src=m_run[:, h:h + 1], engine=vec)
                    nisa.tensor_reduce(dst=negm, op=nl.maximum, data=mx, axis=1, negate=True)
                    # ---- P = exp(S - m_new) bf16 with the fused row sum; corr = exp(m_old - m_new)
                    for i in range(SB_TILES):
                        nisa.activation(dst=P_sb[:, i * KT:(i + 1) * KT], op=nl.exp, data=S[i], bias=negm,
                                        reduce_op=nl.add,
                                        reduce_cmd=nisa.reduce_cmd.reset_reduce if i == 0 else nisa.reduce_cmd.reduce,
                                        reduce_res=rs if i == SB_TILES - 1 else None)
                    nisa.activation(dst=corr, op=nl.exp, data=m_run[:, h:h + 1], bias=negm)
                    nisa.scalar_tensor_tensor(dst=l_run[:, h:h + 1], data=l_run[:, h:h + 1], op0=nl.multiply,
                                              operand0=corr, op1=nl.add, operand1=rs)
                    nisa.tensor_scalar(dst=m_run[:, h:h + 1], data=negm, op0=nl.multiply, operand0=-1.0, engine=vec)
                    if between is not None:
                        between()
                    # ---- P^T [key, row] (bit-exact transposes)
                    for j0 in range(0, NSUB, TR_BANK):
                        pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                        for kk in range(TR_BANK):
                            j = j0 + kk
                            nisa.nc_transpose(dst=pt[:, kk * PMAX:(kk + 1) * PMAX],
                                              data=P_sb[:, j * PMAX:(j + 1) * PMAX], engine=nisa.engine.tensor)
                        nisa.tensor_copy(dst=PT[:, j0:j0 + TR_BANK, :].reshape((PMAX, TR_BANK * PMAX)), src=pt,
                                         engine=vec if (j0 // TR_BANK) % 2 == 0 else act)
                    # ---- PV: [row, d] += P^T . v; acc = acc * corr + PV
                    o_ps = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
                    for j in range(NSUB):
                        nisa.nc_matmul(dst=o_ps, stationary=PT[:, j, :], moving=v_in[:, j, :], accumulate=j > 0)
                    nisa.scalar_tensor_tensor(dst=acc[:, h, :], data=acc[:, h, :], op0=nl.multiply, operand0=corr,
                                              op1=nl.add, operand1=o_ps)

                logits_evac(0, logits_mm(0))
                for h in range(H):
                    if h + 1 < H:
                        ps_n = logits_mm(h + 1)

                        def between(h=h, ps_n=ps_n):
                            logits_evac(h + 1, ps_n)
                    else:
                        between = None
                    softmax_pv(h, between)

            nl.fori_loop(0, n_reg, body)

            # ---- normalise (fp32) and store the block
            rl = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rl, data=l_run)
            o_out = nl.ndarray((PMAX, H, D), dtype=bf16, buffer=nl.sbuf)
            for h in range(H):
                if h % 2 == 0:
                    nisa.tensor_scalar(dst=o_out[:, h, :], data=acc[:, h, :], op0=nl.multiply,
                                       operand0=rl[:, h:h + 1], engine=vec)
                else:
                    nisa.activation(dst=o_out[:, h, :], op=nl.copy, data=acc[:, h, :], scale=rl[:, h:h + 1])
            nisa.dma_copy(dst=o.ap(pattern=[[HD, PMAX], [1, HD]], offset=q0 * HD),
                          src=o_out.reshape((PMAX, HD)), engine=nisa.engine.sync, dge_mode=hw)
    return o
