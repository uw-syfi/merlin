"""The sparse prefill front's selection output as one NKI kernel: the masked attention kernel's group bias, straight
from the masked values (`qsa_sharded._mask_from` + the back's bias build in one pass).

`qsa_group_bias(masked, stats)`: masked [T, NL] fp32 (the rank's masked indexer values of a prefill chunk, local
group order), stats [T, 4] fp32 per row (thr, on as 1.0 / 0.0, quota, og: the row's open group as a local index on
this shard, -1 when another shard owns it) -> gb [T, NL] bf16, the `qsa_sharded_masked_nki` operand:

    sel = (masked > thr) | (tied & (inclusive running count of tied <= quota)) | (column == og),
    tied = (masked == thr) & on,          gb = 0 where sel, else BIG = 2^22

i.e. `_mask_from`'s groups (every group above the row's threshold and its first `quota` tied groups in local order)
plus the open group on its owner, as `attention_masked_nki` builds the bias from a bool mask. The torch form builds
the running count over the whole [T, NL] (bf16 triangular matmuls within 128-wide blocks plus fp32 block offsets) and
the bias in the back, reading and writing several [T, NL] tensors; here each row tile streams its values once and
writes the bias once. Plain function: the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`); program p
takes rows [p T / 2, (p + 1) T / 2).

Per tile of RT = min(128, T / programs) rows on the partitions and per chunk of CW = min(2048, NL) columns (fp32
values): eq = (x == thr) * on and its inclusive scan along the chunk (`tensor_tensor_scan`, initial 0; Vector); kt =
(rank <= lim) * eq, lim = quota - (ties of the row's earlier chunks); ngk = (x <= thr) - kt = 1 - (gt | kt) (a tied
value is not above thr); ne = (column != og) * BIG (independent of the values); gb = ne * ngk (GpSimd). Every count
and column index is an exact fp32 integer below 2^24, every compare an exact fp32 compare and BIG a power of two
(products of 0 / 1 / BIG: no -0.0), so gb equals the torch construction bit for bit.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
CH = 2048  # columns per chunk: 8 KiB fp32 per partition
BIG = 2.0 ** 22  # qsa_sharded.GROUP_BIAS


def qsa_group_bias(masked, stats):
    T, NL = masked.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(T % nprog == 0, f"rows {T} must split over {nprog} programs")
    Tp = T // nprog
    RT = min(PMAX, Tp)
    CW = min(CH, NL)
    kernel_assert(Tp % RT == 0, f"rows per program {Tp} must be a multiple of {RT}")
    kernel_assert(NL % CW == 0, f"groups {NL} must be a multiple of {CW}")
    kernel_assert(tuple(stats.shape) == (T, 4), f"stats shape {tuple(stats.shape)} != {(T, 4)}")
    queues = (nisa.engine.sync, nisa.engine.scalar)
    hw = nisa.dge_mode.hwdge
    gps, vec = nisa.engine.gpsimd, nisa.engine.vector

    out = nl.ndarray((T, NL), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ones = nl.ndarray((RT, CW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ji = nl.ndarray((RT, CW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=ji, pattern=[[1, CW]], offset=0, channel_multiplier=0)
    jf = nl.ndarray((RT, CW), dtype=nl.float32, buffer=nl.sbuf)  # column index within a chunk (exact)
    nisa.tensor_copy(dst=jf, src=ji)
    k = 0
    for t in range(Tp // RT):
        r0 = pid * Tp + t * RT
        st = nl.ndarray((RT, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=stats.ap(pattern=[[4, RT], [1, 4]], offset=r0 * 4), engine=queues[0], dge_mode=hw)
        lim = nl.ndarray((RT, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lim, src=st[:, 2:3])
        for c in range(NL // CW):
            x = nl.ndarray((RT, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=masked.ap(pattern=[[NL, RT], [1, CW]], offset=r0 * NL + c * CW),
                          engine=queues[k % 2], dge_mode=hw)
            eq = nl.ndarray((RT, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=x, op0=nl.equal, operand0=st[:, 0:1], op1=nl.multiply,
                               operand1=st[:, 1:2], engine=vec)
            rank = nl.ndarray((RT, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor_scan(dst=rank, data0=ones, data1=eq, initial=0.0, op0=nl.multiply, op1=nl.add)
            kt = nl.ndarray((RT, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=kt, data=rank, op0=nl.less_equal, operand0=lim, op1=nl.multiply,
                                      operand1=eq)
            ngk = nl.ndarray((RT, CW), dtype=nl.bfloat16, buffer=nl.sbuf)  # 1: neither above thr nor a kept tie
            nisa.scalar_tensor_tensor(dst=ngk, data=x, op0=nl.less_equal, operand0=st[:, 0:1], op1=nl.subtract,
                                      operand1=kt)
            ogc = nl.ndarray((RT, 1), dtype=nl.float32, buffer=nl.sbuf)  # og - c CW: the chunk's open column
            nisa.tensor_scalar(dst=ogc, data=st[:, 3:4], op0=nl.subtract, operand0=float(c * CW), engine=vec)
            ne = nl.ndarray((RT, CW), dtype=nl.bfloat16, buffer=nl.sbuf)  # BIG off the open column, 0 on it
            nisa.tensor_scalar(dst=ne, data=jf, op0=nl.not_equal, operand0=ogc, op1=nl.multiply, operand1=BIG,
                               engine=vec)  # Pool runs no compare against a per-row operand (j50: NCC_IBIR766)
            gb = nl.ndarray((RT, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gb, data1=ne, data2=ngk, op=nl.multiply, engine=gps)
            nisa.dma_copy(dst=out.ap(pattern=[[NL, RT], [1, CW]], offset=r0 * NL + c * CW), src=gb,
                          engine=queues[(k + 1) % 2], dge_mode=hw)
            if c + 1 < NL // CW:  # ties of this chunk count against the row's quota in the next ones
                nisa.tensor_tensor(dst=lim, data1=lim, data2=rank[:, CW - 1:CW], op=nl.subtract, engine=vec)
            k += 1
    return out
