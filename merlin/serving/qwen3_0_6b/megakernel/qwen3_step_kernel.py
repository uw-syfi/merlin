"""One Qwen3-0.6B decode step per TP rank as a single NKI kernel (trn2, TP=4, LNC=2).

Layouts (per rank, as sharding.py hands them over):
  wq [L, 512, H]  wk/wv [L, 256, H]  wg/wu [L, 768, H]   (rows = output features)
  wo [L, H, 512]  wd [L, H, 768]                          (cols = this rank's input slice)
  lm_head = embed rows [rank*V/4, (rank+1)*V/4)
  kcache/vcache [L, S=128, 2, D=128]

Activation layouts inside the kernel:
  * "broadcast row": a vector replicated on all 128 partitions, [128, N]. The residual
    stream x lives in this form (fp32, in PSUM); normed activations are bf16 broadcast rows.
  * "columns": a GEMV result, [128, T] where element (p, t) is feature t*128+p.
GEMV: weight tile [128 rows, K] (natural layout, contiguous 2 KB rows) times a broadcast
row, multiply-reduced along the free dim on VectorE -> one column.
Columns -> broadcast row: ones[128,128]^T @ diag(col) on TensorE (diag via VectorE).

Core split (LNC=2, c = nl.program_id(0)): physical core c runs kv group c with its 2 q heads
(QKV 4 of 8 tiles, attention), gate/up rows [384c, 384c+384) and the matching K-halves of
o_proj and down; the two K-partials meet in one gpsimd_dma sendrecv + add before each
all-reduce. The residual stream stays replicated on both cores; the tail splits the vocab
columns between them (phase_tail).

Phases per layer (ranks sync only in the two all-reduces):
  A  rmsnorm(ln1) -> QKV GEMV (8 tiles) -> columns [128, 8]
  B  transpose to rows [8,128]; q/k rmsnorm + RoPE; k_write/v_write
  C  attention for 2 kv heads (4 q heads), 128 cached + 1 new position
  D  o_proj partial GEMV -> all-reduce(add) -> residual
  E  rmsnorm(ln2) -> gate/up GEMV -> silu*up
  F  down partial GEMV -> all-reduce(add) -> residual
Tail (phase_tail): final rmsnorm -> lm_head GEMV in a partition-major vocab layout (1 MB
DMA blocks through an SBUF ring, half the columns per physical core) -> contiguous logits
write; global argmax on-chip (per-partition max/first index, TensorE transpose, core
max/first index), then one core sendrecv + ONE all-reduce(add) of a one-hot slotted
[128, 16] (value, index) tile and a local pick.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

P = 128
H = 1024
D = 128
S = 128
EPS = 1e-6
BIG = 1.0e6
NEG = -1.0e30
F32 = nl.float32
BF16 = nl.bfloat16


def _rms_bcast(x_b, w_hbm, w_off, out_b):
    """out_b[128, H] bf16 = bf16(x * rsqrt(mean(x^2)+eps)) * w.

    x_b: the fp32 broadcast row, as XH = 2 PSUM halves [128, H/2] (one bank each)."""
    XH = len(x_b)
    HW = H // XH
    sq = nl.ndarray((P, H), dtype=F32, buffer=nl.sbuf)
    ssh = nl.ndarray((P, XH), dtype=F32, buffer=nl.sbuf)
    for h in range(XH):
        nisa.activation(dst=sq[0:P, h * HW:(h + 1) * HW], op=nl.square, data=x_b[h],
                        reduce_op=nl.add, reduce_res=ssh[0:P, h:h + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    ss = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=ssh, axis=1)
    var = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=EPS)
    sd = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=sd, op=nl.sqrt, data=var)
    rs = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rs, data=sd)
    nrm = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
    for h in range(XH):
        nisa.tensor_scalar(dst=nrm[0:P, h * HW:(h + 1) * HW], data=x_b[h], op0=nl.multiply,
                           operand0=rs)
    wb = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wb, src=w_hbm.ap(pattern=[[0, P], [1, H]], offset=w_off))
    nisa.tensor_tensor(dst=out_b, data1=nrm, data2=wb, op=nl.multiply)


def _gemv_tile(w_src, rows, k, act_b, col):
    """col[:rows, 0:1] = W[rows, k] . act_b[:, :k] (fp32)."""
    wt = nl.ndarray((P, k), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wt[0:rows, 0:k], src=w_src)
    prod = nl.ndarray((P, k), dtype=F32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=prod[0:rows, 0:k], data=wt[0:rows, 0:k], op0=nl.multiply,
                              operand0=1.0, op1=nl.multiply, operand1=act_b[0:rows, 0:k],
                              reduce_op=nl.add, reduce_res=col)


def _rms_fold_xw(x_b, w_hbm, w_off, xw_out):
    """xw_out[128, H] bf16 = bf16(x * w): the only op ahead of the folded-norm GEMV.

    x_b: the fp32 residual as XH PSUM halves [128, H/XH] (one bank each), as _rms_bcast."""
    XH = len(x_b)
    HW = H // XH
    wb = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wb, src=w_hbm.ap(pattern=[[0, P], [1, H]], offset=w_off))
    for h in range(XH):
        nisa.tensor_tensor(dst=xw_out[0:P, h * HW:(h + 1) * HW], data1=x_b[h],
                           data2=wb[0:P, h * HW:(h + 1) * HW], op=nl.multiply)


def _rms_fold_rs(x_b):
    """rs[128, 1] fp32 = rsqrt(mean(x^2) + eps), sum of squares over both PSUM halves;
    issued after the GEMV tiles so the ScalarE statistic chain overlaps them and the
    DVE reciprocal does not block them."""
    XH = len(x_b)
    HW = H // XH
    sq = nl.ndarray((P, H), dtype=F32, buffer=nl.sbuf)
    ssh = nl.ndarray((P, XH), dtype=F32, buffer=nl.sbuf)
    for h in range(XH):
        nisa.activation(dst=sq[0:P, h * HW:(h + 1) * HW], op=nl.square, data=x_b[h],
                        reduce_op=nl.add, reduce_res=ssh[0:P, h:h + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    ss = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=ssh, axis=1)
    var = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=EPS)
    sd = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=sd, op=nl.sqrt, data=var)
    rs = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rs, data=sd)
    return rs


def _cols_to_bcast(cols, ncols, ones_b, eye_b, ps, accumulate=None):
    """ps[128, ncols*128] (PSUM fp32) = broadcast row of bf16(cols[:, j]).

    accumulate=True adds onto ps instead: ps is then the residual stream x, a list of
    PSUM halves [128, H/2] (each first written by one accumulate=False matmul)."""
    for j in range(ncols):
        dg = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dg, data=eye_b, op0=nl.multiply, operand0=cols[0:P, j:j + 1])
        if accumulate:
            bw = (H // len(ps)) // P          # blocks per half
            dst = ps[j // bw][0:P, (j % bw) * P:(j % bw + 1) * P]
            nisa.nc_matmul(dst=dst, stationary=ones_b, moving=dg, accumulate=True)
        else:
            nisa.nc_matmul(dst=ps[0:P, j * P:(j + 1) * P], stationary=ones_b, moving=dg)


def _col_to_row(col, n, name):
    """[n, 1] SBUF column -> [1, n] SBUF row through a private HBM scratch."""
    scr = nl.ndarray((n,), dtype=F32, buffer=nl.private_hbm, name=name)
    nisa.dma_copy(dst=scr.ap(pattern=[[1, n], [1, 1]], offset=0), src=col)
    row = nl.ndarray((1, n), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=scr.ap(pattern=[[n, 1], [1, n]], offset=0))
    return row


def _scalar_to_bcast(v, name):
    """[1, 1] SBUF -> [128, 8] SBUF (same value everywhere) through private HBM.

    8 columns: the collectives runtime rejected a [128, 1] SBUF all-reduce operand."""
    scr = nl.ndarray((1,), dtype=F32, buffer=nl.private_hbm, name=name)
    nisa.dma_copy(dst=scr.ap(pattern=[[1, 1], [1, 1]], offset=0), src=v)
    out = nl.ndarray((P, 8), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=out, src=scr.ap(pattern=[[0, P], [0, 8]], offset=0))
    return out


def _allreduce_cols(cols, ncols, rg, op, c, nc):
    """Reduce the K-partials of the nc physical cores, then of the ranks.

    Core pair: a plain gpsimd_dma sendrecv of the peer's partial plus one VectorE op
    (op is commutative, so both cores hold bit-identical results)."""
    if nc > 1:
        peer = nl.ndarray((P, ncols), dtype=F32, buffer=nl.sbuf)
        nisa.sendrecv(src=cols, dst=peer, send_to_rank=1 - c, recv_from_rank=1 - c, pipe_id=0,
                      dma_engine=nisa.dma_engine.gpsimd_dma)
        both = nl.ndarray((P, ncols), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=both, data1=cols, data2=peer, op=op)
        cols = both
    red = nl.ndarray((P, ncols), dtype=F32, buffer=nl.sbuf)
    ncc.all_reduce(srcs=[cols], dsts=[red], replica_group=rg, op=op)
    return red

# ---- Tail (final norm + lm_head GEMV + logits + global argmax), self-contained ----
TAIL_KB = 4     # vocab columns per lm_head DMA block: [128, KB*H] bf16 = 1 MB per DMA
TAIL_NBUF = 4   # SBUF ring of DMA blocks so the next blocks stream while VectorE reduces


def _tail_geom(lm_head):
    VR = lm_head.shape[0]     # 37984
    NV = VR // P              # 296
    REM = VR - NV * P         # 96
    ncore = nl.num_programs(0)
    c = nl.program_id(0) if ncore > 1 else 0
    CW = (NV + ncore - 1) // ncore   # 148 columns per physical core
    c0 = c * CW
    c1 = min(NV, c0 + CW)
    NB = (c1 - c0 + TAIL_KB - 1) // TAIL_KB  # 37
    return VR, NV, REM, ncore, c, c0, c1, NB


def _tail_block_load(lm_head, wt, b):
    VR, NV, REM, ncore, c, c0, c1, NB = _tail_geom(lm_head)
    eng = nisa.engine.sync if b % 2 == 0 else nisa.engine.scalar
    j0 = c0 + b * TAIL_KB
    kb = min(TAIL_KB, c1 - j0)
    # each partition reads kb*H contiguous bf16 (8 KB at KB=4)
    nisa.dma_copy(dst=wt[0:P, 0:kb * H],
                  src=lm_head.ap(pattern=[[NV * H, P], [1, kb * H]], offset=j0 * H),
                  dge_mode=nisa.dge_mode.hwdge, engine=eng)


def tail_prefetch(lm_head):
    """Allocate the lm_head SBUF ring and issue its first TAIL_NBUF block loads. No
    dependence on the residual: called during the last layer so the stream starts early."""
    VR, NV, REM, ncore, c, c0, c1, NB = _tail_geom(lm_head)
    bufs = [nl.ndarray((P, TAIL_KB * H), dtype=BF16, buffer=nl.sbuf) for _ in range(TAIL_NBUF)]
    for b in range(min(TAIL_NBUF, NB)):
        _tail_block_load(lm_head, bufs[b], b)
    return bufs


def phase_tail(x_b, fnorm, lm_head, gidx, rg, logits, next_token, bufs):
    """Partition-major vocab layout: partition p owns rows [p*NV, (p+1)*NV) of this rank's
    lm_head shard (NV = VR // 128); the REM = VR - NV*128 leftover rows form column NV on
    partitions 0..REM-1. lg[p, j] = logit of local row p*NV + j; gidx matches this mapping.

    LNC=2: physical core c computes and writes only columns [c*NV/2, (c+1)*NV/2) (core 1 also
    the remainder column); the other columns of its lg stay NEG. Each core finds its (max,
    first index) on-chip; one sendrecv + one all-reduce(add) of a slotted tile gives every
    core of every rank the same 8 pairs, from which each picks the same token.
    bufs: the ring from tail_prefetch, whose first TAIL_NBUF blocks are already loading."""
    VR, NV, REM, ncore, c, c0, c1, NB = _tail_geom(lm_head)
    NC = NV + 1               # 297
    KB = TAIL_KB
    do_rem = c == ncore - 1

    xf = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
    _rms_bcast(x_b, fnorm, 0, xf)
    lg = nl.ndarray((P, NC), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=lg, value=NEG)
    prod = nl.ndarray((P, H), dtype=F32, buffer=nl.sbuf)
    for b in range(NB + (1 if do_rem else 0)):
        wt = bufs[b % TAIL_NBUF]
        eng = nisa.engine.sync if b % 2 == 0 else nisa.engine.scalar
        if b < NB:
            j0 = c0 + b * KB
            kb = min(KB, c1 - j0)
            if b >= TAIL_NBUF:   # blocks 0..NBUF-1 were issued by tail_prefetch
                _tail_block_load(lm_head, wt, b)
            for i in range(kb):
                nisa.scalar_tensor_tensor(dst=prod, data=wt[0:P, i * H:(i + 1) * H],
                                          op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=xf, reduce_op=nl.add,
                                          reduce_res=lg[0:P, j0 + i:j0 + i + 1])
        else:
            # remainder rows [NV*P, VR) -> column NV, partitions 0..REM-1
            nisa.dma_copy(dst=wt[0:REM, 0:H], src=lm_head[NV * P:VR, 0:H],
                          dge_mode=nisa.dge_mode.hwdge, engine=eng)
            nisa.scalar_tensor_tensor(dst=prod[0:REM, 0:H], data=wt[0:REM, 0:H],
                                      op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                      operand1=xf[0:REM, 0:H], reduce_op=nl.add,
                                      reduce_res=lg[0:REM, NV:NC])
    # logits: partition p writes this core's columns, contiguous at [p*NV + c0, p*NV + c1)
    nisa.dma_copy(dst=logits.ap(pattern=[[NV, P], [1, c1 - c0]], offset=c0),
                  src=lg[0:P, c0:c1])
    if do_rem:
        nisa.dma_copy(dst=logits.ap(pattern=[[1, REM], [1, 1]], offset=NV * P),
                      src=lg[0:REM, NV:NC])

    # ---- global argmax: on-chip, one core exchange + ONE all-reduce ----
    # per partition: max value and the first (lowest) global index holding it
    gi = nl.ndarray((P, NC), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gi, src=gidx[0:P, 0:NC])
    # one-hot over the 8 (rank, core) slots, slot 2*rank + c (gidx row 0, cols NC + 8c ..)
    oh = nl.ndarray((1, 8), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oh, src=gidx[0:1, NC + c * 8:NC + c * 8 + 8])
    pmx = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=pmx, op=nl.maximum, data=lg, axis=1)
    eq = nl.ndarray((P, NC), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq, data=lg, op0=nl.equal, operand0=pmx)
    cand = nl.ndarray((P, NC), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cand, data1=eq, data2=gi, op=nl.multiply)
    nisa.tensor_scalar(dst=cand, data=cand, op0=nl.add, operand0=BIG)
    pmn = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=pmn, op=nl.minimum, data=cand, axis=1)
    # partitions -> free axis of partition 0 on TensorE (fp32 transpose is bit-accurate
    # on NeuronCore-v3): row[0, 0:P] = pmx, row[0, P:2P] = pmn
    rps = nl.ndarray((1, 2 * P), dtype=F32, buffer=nl.psum)
    nisa.nc_transpose(dst=rps[0:1, 0:P], data=pmx, engine=nisa.engine.tensor)
    nisa.nc_transpose(dst=rps[0:1, P:2 * P], data=pmn, engine=nisa.engine.tensor)
    row = nl.ndarray((1, 2 * P), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=row, src=rps)
    # this core's max and the lowest index holding it (partition-major interleaves
    # indices, so take the min index among equal values, never the first position)
    lmx = nl.ndarray((1, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=lmx, op=nl.maximum, data=row[0:1, 0:P], axis=1)
    eqr = nl.ndarray((1, P), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eqr, data=row[0:1, 0:P], op0=nl.equal, operand0=lmx)
    ir = nl.ndarray((1, P), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ir, data=row[0:1, P:2 * P], op0=nl.subtract, operand0=BIG)
    cr = nl.ndarray((1, P), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cr, data1=eqr, data2=ir, op=nl.multiply)
    nisa.tensor_scalar(dst=cr, data=cr, op0=nl.add, operand0=BIG)
    lmn = nl.ndarray((1, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=lmn, op=nl.minimum, data=cr, axis=1)
    # (value, index) into this core's slot of a zeroed [128, 16] tile; cores and ranks
    # combine by exact adds of zeros (indices < 2^24 are exact in fp32)
    pair = nl.ndarray((P, 16), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=pair, value=0.0)
    nisa.tensor_scalar(dst=pair[0:1, 0:8], data=oh, op0=nl.multiply, operand0=lmx)
    nisa.tensor_scalar(dst=pair[0:1, 8:16], data=oh, op0=nl.multiply, operand0=lmn)
    red = _allreduce_cols(pair, 16, rg, nl.add, c, ncore)
    # global max over the 8 slots, then the lowest index among slots holding it
    gmx = nl.ndarray((1, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gmx, op=nl.maximum, data=red[0:1, 0:8], axis=1)
    eq8 = nl.ndarray((1, 8), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=eq8, data=red[0:1, 0:8], op0=nl.equal, operand0=gmx)
    i8 = nl.ndarray((1, 8), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=i8, data=red[0:1, 8:16], op0=nl.subtract, operand0=BIG)
    c8 = nl.ndarray((1, 8), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=c8, data1=eq8, data2=i8, op=nl.multiply)
    nisa.tensor_scalar(dst=c8, data=c8, op0=nl.add, operand0=BIG)
    gmn = nl.ndarray((1, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gmn, op=nl.minimum, data=c8, axis=1)
    ti = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ti, src=gmn)
    nisa.dma_copy(dst=next_token.reshape((1, 1)).view(nl.int32)[0:1, 0:1], src=ti)


@nki.jit
def qwen3_step(token, ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd, fnorm, embed, lm_head,
               kcache, vcache, eye, rope, gidx, rg):
    L = ln1.shape[0]
    QR = wq.shape[1]          # 512 (4 q heads)
    KR = wk.shape[1]          # 256 (2 kv heads)
    IR = wg.shape[1]          # 768
    KVH = kcache.shape[2]     # 2
    QH = QR // D              # 4
    GRP = QH // KVH           # 2
    VR = lm_head.shape[0]     # 37984
    NT = (VR + P - 1) // P    # 297
    LAST = VR - (NT - 1) * P  # 96
    NQKV = (QR + 2 * KR) // P  # 8
    NI = IR // P              # 6
    NH = H // P               # 8
    scale = 1.0 / (D ** 0.5)

    # ---- core split: physical core c of the LNC=2 rank owns kv group(s) c (and their q
    # heads), half of the gate/up rows and the matching K-halves of o_proj / down. ----
    NC = nl.num_programs(0)   # 2 under qwen3_step[2]; 1 in an lnc=1 simulation
    c = nl.program_id(0) if NC > 1 else 0
    QHl = QH // NC            # q heads of this core (2)
    KVHl = KVH // NC          # kv heads of this core (1)
    NL = QHl + 2 * KVHl       # QKV tiles of this core (4)
    NIl = NI // NC            # gate/up tiles of this core (3)
    QRl = QHl * D             # o_proj K-slice (256)
    IRl = NIl * P             # down K-slice (384)

    logits = nl.ndarray((VR,), dtype=F32, buffer=nl.shared_hbm)
    next_token = nl.ndarray((1,), dtype=nl.int64, buffer=nl.shared_hbm)
    k_write = nl.ndarray((L, KVH, D), dtype=BF16, buffer=nl.shared_hbm)
    v_write = nl.ndarray((L, KVH, D), dtype=BF16, buffer=nl.shared_hbm)

    # ---- constants ----
    eye_b = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=eye_b, src=eye)
    ones_b = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    # ---- RoPE / q,k-norm constants (columns: d on partitions) ----
    # Per layer l and roped column t (QHl q heads, then KVHl k heads):
    #   A[:, l, t] = w * cos (* scale for q),  B[:, l, t] = swap(w) * sin (* scale for q)
    # with w = qn[l] / kn[l] and swap(w)[d] = w[(d + D/2) % D]; then
    #   roped = rs * (x * A + rot(x) * B),  rot(x) = Rm^T x = rotate_half(x).
    # The softmax scale 1/sqrt(D) is folded into the q columns.
    NR = QHl + KVHl
    H2 = D // 2
    wr = nl.ndarray((L, 4 * D), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wr[0:L, 0:D], src=qn[0:L, 0:D])
    nisa.dma_copy(dst=wr[0:L, D:D + H2], src=qn[0:L, H2:D])
    nisa.dma_copy(dst=wr[0:L, D + H2:2 * D], src=qn[0:L, 0:H2])
    nisa.dma_copy(dst=wr[0:L, 2 * D:3 * D], src=kn[0:L, 0:D])
    nisa.dma_copy(dst=wr[0:L, 3 * D:3 * D + H2], src=kn[0:L, H2:D])
    nisa.dma_copy(dst=wr[0:L, 3 * D + H2:4 * D], src=kn[0:L, 0:H2])
    cs_b = nl.ndarray((P, 2), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs_b, src=rope.ap(pattern=[[1, P], [D, 2]], offset=0))
    cs = nl.ndarray((P, 2), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cs, src=cs_b)
    ropeA = nl.ndarray((P, L, NR), dtype=F32, buffer=nl.sbuf)
    ropeB = nl.ndarray((P, L, NR), dtype=F32, buffer=nl.sbuf)
    for j in range(4):
        wt_ps = nl.ndarray((D, L), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=wt_ps, data=wr[0:L, j * D:(j + 1) * D])
        dstc = ropeA if j % 2 == 0 else ropeB
        csj = cs[0:P, (j % 2):(j % 2) + 1]
        if j < 2:
            for t in range(QHl):
                nisa.tensor_scalar(dst=dstc[0:P, 0:L, t], data=wt_ps, op0=nl.multiply, operand0=csj,
                                   op1=nl.multiply, operand1=scale)
        else:
            for t in range(QHl, NR):
                nisa.tensor_scalar(dst=dstc[0:P, 0:L, t], data=wt_ps, op0=nl.multiply, operand0=csj)
    # Rm[k, d]: rot(x)[d] = sum_k Rm[k, d] x[k] = -x[d + D/2] (d < D/2), x[d - D/2] (d >= D/2)
    rot_m = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=rot_m, value=0.0)
    nisa.tensor_scalar(dst=rot_m[H2:D, 0:H2], data=eye_b[H2:D, H2:D], op0=nl.multiply, operand0=-1.0)
    nisa.tensor_copy(dst=rot_m[0:H2, H2:D], src=eye_b[0:H2, 0:H2])
    eps_c = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=eps_c, value=EPS)

    # ---- embedding: x_b = embed[token] broadcast to all partitions (fp32, PSUM-resident:
    # residual adds accumulate onto it in the broadcast matmuls; it is initialised by an
    # identity matmul because accumulating onto a non-matmul write is undefined on hw. Two
    # [128, 512] halves (one PSUM bank each), each started by ONE accumulate=False matmul:
    # neuronx-cc wants a PSUM tile's matmul flags all explicit or all inferred) ----
    tok = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tok, src=token.reshape((1, 1)).view(nl.int32)[0:1, 0:1])
    erow_b = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
    nisa.dma_copy(dst=erow_b, src=embed.ap(pattern=[[0, P], [1, H]], offset=0,
                                           scalar_offset=tok, indirect_dim=0))
    XH = 2
    HW = H // XH
    x_b = []
    for h in range(XH):
        xh = nl.ndarray((P, HW), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=xh, stationary=eye_b, moving=erow_b[0:P, h * HW:(h + 1) * HW],
                       accumulate=False)
        x_b.append(xh)

    # ---- per-layer phases (phase_* names: tools/timeline.py labels by them) ----
    # ===== Phase A: rmsnorm(ln1) + QKV GEMV =====
    def phase_qkv(l):
        # rmsnorm folded: GEMV on bf16(x*w), rsqrt applied to the fp32 output columns
        xn = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
        _rms_fold_xw(x_b, ln1, l * H, xn)
        # local columns: [q heads c*QHl.., k heads c*KVHl.., v heads c*KVHl..]
        qkv_u = nl.ndarray((P, NL), dtype=F32, buffer=nl.sbuf)
        for t in range(NL):
            if t < QHl:
                t2 = c * QHl + t
                src = wq[l, t2 * P:(t2 + 1) * P, 0:H]
            elif t < QHl + KVHl:
                t2 = c * KVHl + t - QHl
                src = wk[l, t2 * P:(t2 + 1) * P, 0:H]
            else:
                t2 = c * KVHl + t - QHl - KVHl
                src = wv[l, t2 * P:(t2 + 1) * P, 0:H]
            _gemv_tile(src, P, H, xn, qkv_u[0:P, t:t + 1])
        rs = _rms_fold_rs(x_b)
        qkv = nl.ndarray((P, NL), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qkv, data=qkv_u, op0=nl.multiply, operand0=rs)
        return qkv

    # ===== Phase B: q/k rmsnorm + RoPE in column layout; k/v writes =====
    def phase_rope_kv(l, qkv):
        qkv_b = nl.ndarray((P, NL), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qkv_b, src=qkv, engine=nisa.engine.vector)
        # sum of squares per column, broadcast to all partitions; rotate_half per column
        sq = nl.ndarray((P, NR), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=qkv_b[0:P, 0:NR], data2=qkv_b[0:P, 0:NR], op=nl.multiply)
        st_ps = nl.ndarray((P, 2 * NR), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=st_ps[0:P, NR:2 * NR], stationary=rot_m, moving=qkv_b[0:P, 0:NR])
        nisa.nc_matmul(dst=st_ps[0:P, 0:NR], stationary=ones_b, moving=sq)
        ua = nl.ndarray((P, NR), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ua, data1=qkv_b[0:P, 0:NR], data2=ropeA[0:P, l, 0:NR], op=nl.multiply)
        ub = nl.ndarray((P, NR), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ub, data1=st_ps[0:P, NR:2 * NR], data2=ropeB[0:P, l, 0:NR], op=nl.multiply)
        u = nl.ndarray((P, NR), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=u, data1=ua, data2=ub, op=nl.add)
        sd = nl.ndarray((P, NR), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=sd, op=nl.sqrt, data=st_ps[0:P, 0:NR], scale=1.0 / D, bias=eps_c)
        rs = nl.ndarray((P, NR), dtype=F32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=sd)
        qc = nl.ndarray((P, NR), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=qc, data1=u, data2=rs, op=nl.multiply)
        # rows for the k/v writes and the new-token PV term (off the critical path)
        kr_ps = nl.ndarray((KVHl, D), dtype=BF16, buffer=nl.psum)
        nisa.nc_transpose(dst=kr_ps, data=qc[0:P, QHl:NR])
        krow = nl.ndarray((KVHl, D), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=krow, src=kr_ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=k_write[l, c * KVHl:(c + 1) * KVHl, 0:D], src=krow)
        vrow = []
        for gl in range(KVHl):   # one [1, D] row per kv head, on partition 0 (PV stationary)
            vr_ps = nl.ndarray((1, D), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=vr_ps, data=qkv_b[0:P, NR + gl:NR + gl + 1])
            vr = nl.ndarray((1, D), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vr, src=vr_ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=v_write[l, c * KVHl + gl:c * KVHl + gl + 1, 0:D], src=vr)
            vrow.append(vr)
        return vrow, qc

    # ===== Phase C: attention (scores pre-scaled through q; normalise after PV) =====
    def phase_attn(l, vrow, qc):
        o_cols = nl.ndarray((P, QHl), dtype=F32, buffer=nl.sbuf)
        for gl in range(KVHl):   # this core's kv group(s); g is the global group
            g = c * KVHl + gl
            kn_t = nl.ndarray((S, D), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=kn_t, src=kcache.ap(pattern=[[KVH * D, S], [1, D]],
                                                  offset=l * S * KVH * D + g * D))
            vn_t = nl.ndarray((S, D), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=vn_t, src=vcache.ap(pattern=[[KVH * D, S], [1, D]],
                                                  offset=l * S * KVH * D + g * D))
            kt_ps = nl.ndarray((D, S), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=kt_ps, data=kn_t)
            kt = nl.ndarray((D, S + 1), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kt[0:D, 0:S], src=kt_ps)
            nisa.tensor_copy(dst=kt[0:D, S:S + 1], src=qc[0:D, QHl + gl:QHl + gl + 1],
                             engine=nisa.engine.vector)
            sc_ps = nl.ndarray((GRP, S + 1), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=sc_ps, stationary=qc[0:D, gl * GRP:(gl + 1) * GRP], moving=kt)
            nmx = nl.ndarray((GRP, 1), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=sc_ps, axis=1, negate=True)
            ex = nl.ndarray((GRP, S + 1), dtype=BF16, buffer=nl.sbuf)
            nisa.activation(dst=ex, op=nl.exp, data=sc_ps, bias=nmx)
            pt_ps = nl.ndarray((S, GRP), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt_ps, data=ex[0:GRP, 0:S])
            pt = nl.ndarray((S, GRP), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pt, src=pt_ps, engine=nisa.engine.vector)
            pl_ps = nl.ndarray((1, GRP), dtype=BF16, buffer=nl.psum)
            nisa.nc_transpose(dst=pl_ps, data=ex[0:GRP, S:S + 1])
            pl = nl.ndarray((1, GRP), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pl, src=pl_ps, engine=nisa.engine.vector)
            o_ps = nl.ndarray((D, 2 * GRP), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=o_ps[0:D, 0:GRP], stationary=vn_t, moving=pt, accumulate=False)
            nisa.nc_matmul(dst=o_ps[0:D, 0:GRP], stationary=vrow[gl], moving=pl,
                           accumulate=True)
            # softmax denominators (sum of the same bf16 weights), broadcast to all partitions
            nisa.nc_matmul(dst=o_ps[0:D, GRP:2 * GRP], stationary=ones_b[0:S, 0:D], moving=pt,
                           accumulate=False)
            nisa.nc_matmul(dst=o_ps[0:D, GRP:2 * GRP], stationary=ones_b[0:1, 0:D], moving=pl,
                           accumulate=True)
            rden = nl.ndarray((D, GRP), dtype=F32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rden, data=o_ps[0:D, GRP:2 * GRP])
            nisa.tensor_tensor(dst=o_cols[0:D, gl * GRP:(gl + 1) * GRP], data1=o_ps[0:D, 0:GRP],
                               data2=rden, op=nl.multiply)
        return o_cols

    # ===== Phase D: o_proj partial + all-reduce + residual =====
    def phase_oproj(l, o_cols):
        o_ps2 = nl.ndarray((P, QRl), dtype=F32, buffer=nl.psum)
        _cols_to_bcast(o_cols, QHl, ones_b, eye_b, o_ps2)
        o_b = nl.ndarray((P, QRl), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_b, src=o_ps2)
        y1 = nl.ndarray((P, NH), dtype=F32, buffer=nl.sbuf)
        for t in range(NH):
            _gemv_tile(wo[l, t * P:(t + 1) * P, c * QRl:(c + 1) * QRl], P, QRl, o_b, y1[0:P, t:t + 1])
        y1r = _allreduce_cols(y1, NH, rg, nl.add, c, NC)
        _cols_to_bcast(y1r, NH, ones_b, eye_b, x_b, accumulate=True)

    # ===== Phase E: rmsnorm(ln2) + gate/up GEMV + silu*up =====
    def phase_mlp_up(l):
        xn2 = nl.ndarray((P, H), dtype=BF16, buffer=nl.sbuf)
        _rms_fold_xw(x_b, ln2, l * H, xn2)
        gcol = nl.ndarray((P, NIl), dtype=F32, buffer=nl.sbuf)
        ucol = nl.ndarray((P, NIl), dtype=F32, buffer=nl.sbuf)
        for t in range(NIl):
            t2 = c * NIl + t
            _gemv_tile(wg[l, t2 * P:(t2 + 1) * P, 0:H], P, H, xn2, gcol[0:P, t:t + 1])
        for t in range(NIl):
            t2 = c * NIl + t
            _gemv_tile(wu[l, t2 * P:(t2 + 1) * P, 0:H], P, H, xn2, ucol[0:P, t:t + 1])
        rs2 = _rms_fold_rs(x_b)
        gb = nl.ndarray((P, NIl), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gb, data=gcol, op0=nl.multiply, operand0=rs2)
        ub = nl.ndarray((P, NIl), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ub, data=ucol, op0=nl.multiply, operand0=rs2)
        sg = nl.ndarray((P, NIl), dtype=BF16, buffer=nl.sbuf)
        nisa.activation(dst=sg, op=nl.silu, data=gb)
        hcol = nl.ndarray((P, NIl), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=hcol, data1=sg, data2=ub, op=nl.multiply)
        return hcol

    # ===== Phase F: down partial + all-reduce + residual =====
    def phase_down(l, hcol):
        h_ps = nl.ndarray((P, IRl), dtype=F32, buffer=nl.psum)
        _cols_to_bcast(hcol, NIl, ones_b, eye_b, h_ps)
        h_b = nl.ndarray((P, IRl), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=h_b, src=h_ps)
        y2 = nl.ndarray((P, NH), dtype=F32, buffer=nl.sbuf)
        for t in range(NH):
            _gemv_tile(wd[l, t * P:(t + 1) * P, c * IRl:(c + 1) * IRl], P, IRl, h_b, y2[0:P, t:t + 1])
        y2r = _allreduce_cols(y2, NH, rg, nl.add, c, NC)
        _cols_to_bcast(y2r, NH, ones_b, eye_b, x_b, accumulate=True)

    for l in range(L):
        qkv = phase_qkv(l)
        vrow, qc = phase_rope_kv(l, qkv)
        o_cols = phase_attn(l, vrow, qc)
        phase_oproj(l, o_cols)
        hcol = phase_mlp_up(l)
        if l == L - 1:
            tail_bufs = tail_prefetch(lm_head)
        phase_down(l, hcol)

    # ===== Tail: final norm + lm_head + argmax =====
    phase_tail(x_b, fnorm, lm_head, gidx, rg, logits, next_token, tail_bufs)
    return logits, next_token, k_write, v_write
