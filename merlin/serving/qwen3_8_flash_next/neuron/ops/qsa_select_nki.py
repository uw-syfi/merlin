"""QSA prefill selection as a group mask, one NKI kernel (qsa.md "Round 9"). Plain function: the caller applies
`nki.jit` and launches it on the LNC2 grid (`[2]`, the 128-row tiles split over the programs).

`qsa_select_mask(vals, small)` -> mask [T, NG] bf16 0 / 1 = `qsa.tie_quota_mask(vals, qsa.kth_largest(vals, 512), 512)`,
with every row whose `small` flag is 1 (at most 512 visible groups) keeping exactly its finite (visible) entries:
`qsa.indexer_select_mask`'s set on the same `vals`.

Inputs (HBM):
    vals   [T, NG] fp32   `indexer_select_mask`'s values: the tie-lowered scores of visible groups (-0.0 made +0.0),
                          -inf for groups the row cannot see. T a multiple of 128, NG <= 4096 (one row per partition).
    small  [T, 1] fp32    1.0 if the row sees at most 512 groups, else 0.0

The body is glmflash `dsa_prefill_front_long_nki`'s phase 2 with one row per partition (no segments):
  - sign pass: L = image of +0.0 if count(vals >= 0) >= 512 else -1 (the image of the order key INT_MIN); then 31
    binary passes in image space: thr = L ^ 2^sh is the fp32 image of the candidate key, the count of vals >= thr is
    one fused compare + add-reduce per tile (`tensor_scalar_reduce`), and L ^= 2^sh when the count is >= 512. L ends at
    the image of the 512-th largest value (exact: fp32 compares; counts <= NG exact in fp32).
  - small rows: k-th forced to -inf (every visible group is above it) and no tie kept.
  - ties: #above (gt) and the ties (eq) at the k-th value, an inclusive scan of eq along the row, and the first
    512 - #above ties kept (the lower group first: the reference's stable sort).
Every tile of the program runs each pass together (the per-pass [128, 1] bookkeeping is shared).
Integer hazard: the images are built with bitwise ops on int32 tiles and `.view` bitcasts; nothing int32 goes through
fp32 arithmetic except 0 / -1 / 2^sh (exact).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
TOPK = 512
NINF_BITS = -8388608  # 0xFF800000: -inf as int32 bits


def qsa_select_mask(vals, small):
    T, NG = vals.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(T % (PMAX * nprog) == 0 and NG <= 4096 and tuple(small.shape) == (T, 1),
                  f"qsa_select_mask needs T a multiple of {PMAX} x programs, NG <= 4096, small [T, 1]: "
                  f"{tuple(vals.shape)}, {tuple(small.shape)}")
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    G = T // PMAX // nprog  # tiles of this program
    r0 = pid * G * PMAX

    out = nl.ndarray((T, NG), dtype=bf16, buffer=nl.shared_hbm)
    v = nl.ndarray((PMAX, G, NG), dtype=f32, buffer=nl.sbuf)
    sm = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)
    for g in range(G):
        nisa.dma_copy(dst=v[:, g, :], src=vals.ap(pattern=[[NG, PMAX], [1, NG]], offset=(r0 + g * PMAX) * NG),
                      engine=nisa.engine.sync if g % 2 == 0 else nisa.engine.scalar, dge_mode=hw)
        nisa.dma_copy(dst=sm[:, g:g + 1], src=small.ap(pattern=[[1, PMAX], [1, 1]], offset=r0 + g * PMAX),
                      engine=nisa.engine.scalar, dge_mode=hw)
    junk = nl.ndarray((PMAX, NG), dtype=bf16, buffer=nl.sbuf)
    ones = nl.ndarray((PMAX, NG), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)

    # ---- sign pass
    cnt = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)
    for g in range(G):
        nisa.tensor_scalar_reduce(dst=junk, data=v[:, g, :], op0=nl.greater_equal, operand0=0.0, reduce_op=nl.add,
                                  reduce_res=cnt[:, g:g + 1])
    L = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=L, data=cnt, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract, operand1=1.0,
                       engine=vec)
    # ---- 31 binary passes over the order key, in image space
    for sh in range(30, -1, -1):
        thr = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=thr, data=L, op0=nl.bitwise_xor, operand0=1 << sh, engine=vec)
        thf = thr.view(f32)
        c = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)
        for g in range(G):
            nisa.tensor_scalar_reduce(dst=junk, data=v[:, g, :], op0=nl.greater_equal, operand0=thf[:, g:g + 1],
                                      reduce_op=nl.add, reduce_res=c[:, g:g + 1])
        dig = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dig, data=c, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.multiply,
                           operand1=float(1 << sh), engine=vec)  # 0 / 2^sh (exact in fp32 and int32)
        nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
    # ---- small rows: k-th = -inf
    msk = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)  # -1 small, 0 not
    nisa.tensor_scalar(dst=msk, data=sm, op0=nl.multiply, operand0=-1.0, engine=vec)
    x = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x, data=L, op0=nl.bitwise_xor, operand0=NINF_BITS, engine=vec)
    nisa.tensor_tensor(dst=x, data1=x, data2=msk, op=nl.bitwise_and, engine=vec)
    nisa.tensor_tensor(dst=L, data1=L, data2=x, op=nl.bitwise_xor, engine=vec)
    kf = L.view(f32)
    # ---- ties at the k-th value: keep the first 512 - #above (none for small rows)
    cnt2 = nl.ndarray((PMAX, 2, G), dtype=f32, buffer=nl.sbuf)
    gts, eqs = [], []
    for g in range(G):
        gt = nl.ndarray((PMAX, NG), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=gt, data=v[:, g, :], op0=nl.greater, operand0=kf[:, g:g + 1], reduce_op=nl.add,
                                  reduce_res=cnt2[:, 0, g:g + 1])
        eq = nl.ndarray((PMAX, NG), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=eq, data=v[:, g, :], op0=nl.equal, operand0=kf[:, g:g + 1], reduce_op=nl.add,
                                  reduce_res=cnt2[:, 1, g:g + 1])
        gts.append(gt)
        eqs.append(eq)
    limt = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)  # 512 - #above, or -1 for small rows
    nisa.tensor_scalar(dst=limt, data=cnt2[:, 0, :], op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    ns = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)  # 1 - small
    nisa.tensor_scalar(dst=ns, data=sm, op0=nl.subtract, operand0=1.0, reverse0=True, engine=vec)
    nisa.scalar_tensor_tensor(dst=limt, data=limt, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=ns)
    nisa.tensor_scalar(dst=limt, data=limt, op0=nl.subtract, operand0=1.0, engine=vec)
    for g in range(G):
        rank = nl.ndarray((PMAX, NG), dtype=f32, buffer=nl.sbuf)  # inclusive tie count along the row
        nisa.tensor_tensor_scan(dst=rank, data0=ones, data1=eqs[g], initial=0.0, op0=nl.multiply, op1=nl.add)
        kt = nl.ndarray((PMAX, NG), dtype=bf16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=kt, data=rank, op0=nl.less_equal, operand0=limt[:, g:g + 1], op1=nl.multiply,
                                  operand1=eqs[g])
        fin = nl.ndarray((PMAX, NG), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=fin, data1=gts[g], data2=kt, op=nl.add, engine=vec)
        nisa.dma_copy(dst=out.ap(pattern=[[NG, PMAX], [1, NG]], offset=(r0 + g * PMAX) * NG), src=fin,
                      engine=nisa.engine.sync, dge_mode=hw)
    return out
