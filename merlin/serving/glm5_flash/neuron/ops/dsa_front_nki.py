"""DSA decode front (round 14): the indexer scores of each row against its pooled-key cache, the exact top-512 pool
selection and the compaction into round 8's attention-kernel arguments, as one NKI kernel (`dsa.dsa_forward` at T == 1,
front "nki"; see dsa.md "NKI decode front (round 14)"). Plain function: the caller applies `nki.jit` and launches it on
the LNC2 grid (`[2]`).

`dsa_front_tkg(q, wts, pk_rows, slots, pos, n_pools, debug)` -> (idxT, orow, bias) (+ scores, sel when debug), for every
row b with P = n_pools pools (the context bucket C / 4):

    s[b, j]   = sum_h wts[b, h] * relu((q[b, h] . pk[slot_b, j]) * 128^-0.5)            fp32, torch's `scores` order
    sel[b, j] = j visible (4 j + 3 <= pos_b) and (all visible if <= 512 are, else the exact top 512 with ties to the
                lower pool index)                                                         = `dsa.select_pools`
    (idxT, orow, bias) = `dsa.decode_kernel_args(q_lat, lat, slots, dsa.compact_pools(sel), pos)` bit for bit

Plan 6: `dsa_front_tkg_b16` (the production entry with the bf16 pooled-key cache, `dsa.PK_BF16`) takes q and pk_rows
in bf16: the same s[b, j] with bf16 operands (exact bf16 x bf16 products, fp32 PSUM accumulation, the fp32 epilogue),
bf16 pk / q transposes (1 TensorE pass, 8 per PSUM bank) and 1-pass bf16 score matmuls; selection and compaction are
unchanged (fp32 S). `dsa_front_tkg` (fp32 operands) stays as the control; `dsa_front_tkg_t` is a bench-only diagnostic.

Inputs (HBM):
    q        [B, 32, 128] fp32   the fp32 operand `dsa.scores` feeds its matmul (`dsa.score_operands`: no re-rounding)
    wts      [B, 32] fp32        weights_proj(x) * 32^-0.5 (`dsa.project`)
    pk_rows  [S, P4 * 128] fp32  the pooled-key cache after the step's own-pool write, viewed 2-D (no copy), P4 = Cmax/4
    slots    [B] int32           cache slot of each row (padded rows: slot 0)
    pos      [B] int32           position of each row's token (padded rows: 0)
    n_pools  static int          P = C / 4, a multiple of 128 with 512 <= P <= P4
    debug    static int          1: also return scores [B, P] fp32 and sel [B, P] fp32 (0 / 1)
Outputs: idxT [128, B * 4] int32, orow [1, B] int32, bias [128, B * 5] fp32 (dsa_decode_nki's inputs; B even, the
attention call's rows: the bias tail block indexes rows within the attention kernel's program, b mod B / 2).

Work split: program p owns rows [p * Bp, (p + 1) * Bp), Bp = B / nprog <= 16; both programs run the same static program.
Pool j of a row lives on partition p = j // NT, free t = j % NT (NT = P / 128): each partition reads NT consecutive
pools, one contiguous run of NT * 512 bytes of the row's slot.

Per program (static unroll, no `fori_loop`; rows software-pipelined because every engine keeps program order):
  inputs    slots / pos on partition 0 -> nvis = (pos + 1) >> 2, cnt = (pos + 1) & 3 (bitvec), base = slot * P4, the
            open pool's row; [nvis | cnt | base] and wts reach every partition by an exact bf16 3-way split + K = 1 ones
            matmuls (fp32 PSUM); q rows by fp32 TensorE transposes -> qT [128 d, (b, h)].
  pk        per row one scalar-offset HWDGE read of [128, NT * 128] (two 64-partition halves on the Sync / Scalar
            queues, every row issued up front when Bp <= 8, else 8 rotating buffers).
  scores    per row: NT fp32 TensorE transposes of the [128 pools, 128 d] sub-tiles (4 per PSUM bank, evicted by ScalarE
            / VectorE in turn); NT fp32 matmuls (stationary pk^T [128 d, 128 pools], moving qT [128 d, 32 heads]) into
            PSUM [pools, heads]; VectorE: x 128^-0.5 then max 0 (one tensor_scalar), x wts, sum over the 32 heads ->
            S[p, b, t]. Row i + 1's transposes are issued before row i's matmuls.
  select    (P > 512) vals = min(S + 0.0, +inf | -inf) (visible | not: -0.0 -> +0.0 and the -inf mask of
            `select_pools`); radix select of the 512-th largest over the order key, all rows of the program in every
            pass: the sign pass (count(vals >= 0) >= 512 -> L = 0, else L = -1: L is the candidate's fp32 image bits
            XOR'ed with the key, so every later candidate's image is L ^ (c << sh)), then RADIX_BITS key bits per pass:
            thresholds L ^ (c << sh) (int32 bitvec, viewed as fp32), fp32 compares of every pool against every
            threshold, free-axis counts (bf16, <= NT), exact partition sums by a ones matmul (fp32 PSUM, on every
            partition), digit = #(count >= 512) (int32), L ^= digit << sh. Then s > kth plus the lowest-index
            512 - #(s > kth) ties: inclusive scan of the ties along t, exclusive prefix over partitions by a strictly
            triangular ones matmul. Rows with <= 512 visible pools keep every visible pool. (P <= 512: static visible
            pools only.)
  compact   the selection of row r goes to column 16 r of a [128, NT, 128] bf16 tile; NT bf16 TensorE transposes put it
            on partition 16 r in pool order; GpSimd `nonzero_with_count` (one row per GpSimd core, 8 rows per
            instruction) lists the selected pools in ascending order (-1 after the last); 4 fp32 transposes of the
            first 512 entries (integers < 2^12: exact) give the [128, (b, g)] layout; rows = max(id, 0) + slot * P4
            (clamped), bias = min(id, 0) * 1e30, the tail block from pos (`decode_kernel_args`'s construction).
Integer hazard (nki.api.shared): arithmetic ALU ops and int <-> int conversions go through fp32, so order keys and
thresholds are built only with bitvec ops (xor / shifts) on int32 tiles and `.view` bitcasts; counts, ids and rows stay
below 2^24.

DMA forms (glmflash/neuron/NOTES.md device-safety rules; trace-time checks in
glmflash/neuron/tests/test_dsa_front_nki.py, source checks in tests/test_round14_static.py): the only runtime-offset
DMA is the scalar-offset HWDGE read of the 2-D [S, P4 * 128] view `pk_rows` with `indirect_dim=0` and a two-level
pattern [[NT * 128, 64], [1, NT * 128]] inside one slot row; every offset tile is a dedicated [1, 1] int32 SBUF tensor
written by a `tensor_copy` from the clamped slot (0 <= slot < S); every other DMA is static; no dma_transpose, no
stride-0 partition pattern, no runtime-offset write, no compute instruction at a runtime offset; oob_mode stays
`error`.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
KPOOL = 4  # tokens per pool
HEADS = 32  # indexer heads
DIM = 128  # indexer head dim
TOPK = 512  # selected pools per row
NT_SEL = TOPK // PMAX  # 128-entry tiles of a row's selection (the attention kernel's gathers)
BMAX = 16  # rows per program (B <= 32 per call)
NEG = -1.0e30  # dropped-key bias (`dsa._NEG`)
BIG = 1.0e30
SCALE = DIM ** -0.5  # torch `s * (IDX_DIM ** -0.5)`: the Python float, applied as an fp32 operand
INF = float("inf")
RADIX_BITS = {4: 3, 16: 2}  # order-key bits per radix pass after the sign pass by rows per program (<= key): perf-sim
GPS = 16  # partitions per GpSimd core: nonzero_with_count reads / writes partitions 0, 16, ..., 112
NZ_ROWS = PMAX // GPS  # rows per nonzero_with_count instruction (one per GpSimd core)
TR_F32 = 4  # fp32 [128, 128] transposes per PSUM bank
TR_BF16 = 8  # bf16 [128, 128] transposes per PSUM bank
SC_BANK = 16  # [128 pools, 32 heads] fp32 score tiles per PSUM bank
PK_BUFS = 8  # pooled-key row buffers when Bp > 8 (rotating); Bp <= 8: one per row, every read issued up front


def radix_bits(rows: int) -> int:
    """Key bits per radix pass for `rows` rows per program (RADIX_BITS)."""
    return next(v for k, v in sorted(RADIX_BITS.items()) if rows <= k)


def radix_passes(bits: int):
    """The (m, sh) of every radix pass after the sign pass: key bits [sh, sh + m), most significant first."""
    out, hi = [], 31
    while hi > 0:
        m = min(bits, hi)
        out.append((m, hi - m))
        hi -= m
    return out


def _split3(dst3, src, tmp):
    """src (fp32) -> dst3[0] + dst3[1] + dst3[2] == src exactly, each a bf16 tile (`mhc_nki._split3`)."""
    a, b, c = dst3
    nisa.tensor_copy(dst=a, src=src, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=tmp, data1=src, data2=a, op=nl.subtract, engine=nisa.engine.vector)
    nisa.tensor_copy(dst=b, src=tmp, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=c, data1=tmp, data2=b, op=nl.subtract, engine=nisa.engine.vector)


def dsa_front_tkg(q, wts, pk_rows, slots, pos, n_pools, debug=0, bits=0):
    """The fp32 front (round 14): q fp32, pk_rows fp32 (the control of plan 6's bf16 front)."""
    return _front_body(q, wts, pk_rows, slots, pos, n_pools, debug, bits, "f32")


def dsa_front_tkg_b16(q, wts, pk_rows, slots, pos, n_pools, debug=0, bits=0):
    """Plan 6: bf16 indexer operands. q [B, 32, 128] bf16 (the bf16-rounded q_idx), pk_rows [S, P4 * 128] bf16 (the
    bf16 pooled-key cache): bf16 TensorE transposes of the pooled keys (1 pass, bf16 PSUM, 8 per bank) and bf16 x bf16
    score matmuls accumulated in fp32 PSUM; the epilogue, the exact top-512 and the compaction are the fp32 front's
    (fp32 scores S)."""
    return _front_body(q, wts, pk_rows, slots, pos, n_pools, debug, bits, "b16")


def dsa_front_tkg_t(q, wts, pk_rows, slots, pos, n_pools, debug=0, bits=0):
    """Plan 6 diagnostic (bench only, NOT a correct front): the fp32 front with the pooled-key transposes skipped; the
    [128, NT * 128] read of each row's slot is used as the stationary operand directly, as a d-major [d, pool] cache
    would be. Its scores / selection are those of that reinterpretation; only its time is meaningful."""
    return _front_body(q, wts, pk_rows, slots, pos, n_pools, debug, bits, "t")


def _front_body(q, wts, pk_rows, slots, pos, n_pools, debug, bits, mode):
    B, H, D = q.shape
    S, W = pk_rows.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(H == HEADS and D == DIM and tuple(wts.shape) == (B, HEADS),
                  f"dsa_front_tkg needs q [B, {HEADS}, {DIM}] and wts [B, {HEADS}]: {tuple(q.shape)}, "
                  f"{tuple(wts.shape)}")
    kernel_assert(tuple(slots.shape) == (B,) and tuple(pos.shape) == (B,),
                  f"dsa_front_tkg slots / pos must be [B]: {tuple(slots.shape)}, {tuple(pos.shape)} (B={B})")
    kernel_assert(W % DIM == 0,
                  f"pk_rows must be the pooled-key cache viewed [S, P4 * {DIM}], got {tuple(pk_rows.shape)}")
    P4 = W // DIM
    P = n_pools
    kernel_assert(P % PMAX == 0 and TOPK <= P <= P4,
                  f"n_pools must be a multiple of {PMAX} in [{TOPK}, {P4}], got {P}")
    kernel_assert(B % nprog == 0 and 0 < B // nprog <= BMAX,
                  f"dsa_front_tkg needs B % {nprog} == 0 and B / {nprog} <= {BMAX}, got B={B}")
    Bp = B // nprog
    b0 = pid * Bp
    NT = P // PMAX
    NQ = Bp * HEADS
    last = float(S * P4 - 1)
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    kernel_assert(mode in ("f32", "b16", "t"), f"unknown front mode {mode!r}")
    opd = bf16 if mode == "b16" else f32  # the indexer operands' dtype (q, pk, pk^T); scores and PSUM stay fp32
    TR_PK = TR_BF16 if mode == "b16" else TR_F32  # pk transposes per PSUM bank
    vec, act, pool, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)

    idxT = nl.ndarray((PMAX, B * NT_SEL), dtype=i32, buffer=nl.shared_hbm)
    orow = nl.ndarray((1, B), dtype=i32, buffer=nl.shared_hbm)
    bias = nl.ndarray((PMAX, B * (NT_SEL + 1)), dtype=f32, buffer=nl.shared_hbm)
    if debug:
        scores_out = nl.ndarray((B, P), dtype=f32, buffer=nl.shared_hbm)
        sel_out = nl.ndarray((B, P), dtype=f32, buffer=nl.shared_hbm)

    # ---- the program's slots and positions on partition 0; the pk read offsets (clamped slots, one [1, 1] tile each)
    sl_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_i, src=slots.ap(pattern=[[B, 1], [1, Bp]], offset=b0))
    po_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=po_i, src=pos.ap(pattern=[[B, 1], [1, Bp]], offset=b0))
    slc = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)  # 0 <= slot < S (exact: small integers)
    nisa.tensor_scalar(dst=slc, data=sl_i, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(S - 1),
                       engine=vec)
    offs = []
    for i in range(Bp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=slc[0:1, i:i + 1])  # the device-proven form (round 8's open-pool reads)
        offs.append(ob)

    # ---- the pooled keys of every row: [128 p, NT, 128 d] (pool p * NT + t), scalar-offset HWDGE reads in two halves
    upfront = Bp <= PK_BUFS
    pk_bufs = [nl.ndarray((PMAX, NT, DIM), dtype=opd, buffer=nl.sbuf) for _ in range(Bp if upfront else PK_BUFS)]
    half = PMAX // 2

    def pk_read(i):
        buf = pk_bufs[i % len(pk_bufs)]
        for h in range(2):
            nisa.dma_copy(dst=buf[h * half:(h + 1) * half, :, :],
                          src=pk_rows.ap(pattern=[[NT * DIM, half], [1, NT * DIM]], offset=h * half * NT * DIM,
                                         scalar_offset=offs[i], indirect_dim=0),
                          dge_mode=hw, engine=queues[h] if upfront else queues[0])

    for i in range(len(pk_bufs)):
        pk_read(i)

    # ---- constants
    ones_b = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # partition sums on every partition
    nisa.memset(dst=ones_b, value=1.0)
    ustrict = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # [p', p] = 1 iff p' < p: exclusive prefix
    nisa.affine_select(dst=ustrict, pattern=[[1, PMAX]], channel_multiplier=-1, on_true_tile=ones_b,
                       on_false_value=0.0, cmp_op=nl.greater, offset=0)
    jidx = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)  # pool index p * NT + t
    nisa.iota(dst=jidx, pattern=[[1, NT]], offset=0, channel_multiplier=NT)
    dtail = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # p - 4 b': tail partition p holds token p - 4 b' of b'
    nisa.iota(dst=dtail, pattern=[[-KPOOL, Bp]], offset=0, channel_multiplier=1)
    n_nz = (Bp + NZ_ROWS - 1) // NZ_ROWS
    mwide = []  # [128 p, NT, 128]: row r of the round in column 16 r (zero elsewhere)
    nz_out = []  # nonzero_with_count results [128, P + 1] (rows on partitions 16 r; zero elsewhere)
    for _ in range(n_nz):
        mw = nl.ndarray((PMAX, NT, PMAX), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=mw, value=0.0, engine=pool)
        mwide.append(mw)
        nz = nl.ndarray((PMAX, P + 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=nz, value=0, engine=pool)
        nz_out.append(nz)

    # ---- per-row values on partition 0, then on every partition (exact bf16 3-way split, K = 1 ones matmuls)
    p1 = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)  # pos + 1 (fp32 ALU: exact below 2^24)
    nisa.tensor_scalar(dst=p1, data=po_i, op0=nl.add, operand0=1.0, engine=vec)
    nv_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)  # visible pools (pos + 1) >> 2
    nisa.tensor_scalar(dst=nv_i, data=p1, op0=nl.right_shift, operand0=2, engine=vec)
    cn_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)  # the open pool's visible tokens (pos + 1) & 3
    nisa.tensor_scalar(dst=cn_i, data=p1, op0=nl.bitwise_and, operand0=KPOOL - 1, engine=vec)
    vrow = nl.ndarray((1, 3 * Bp), dtype=f32, buffer=nl.sbuf)  # [nvis | cnt | base] fp32
    nisa.tensor_copy(dst=vrow[0:1, 0:Bp], src=nv_i, engine=vec)
    nisa.tensor_copy(dst=vrow[0:1, Bp:2 * Bp], src=cn_i, engine=vec)
    nisa.tensor_scalar(dst=vrow[0:1, 2 * Bp:3 * Bp], data=sl_i, op0=nl.multiply, operand0=float(P4), engine=vec)
    # the open pool's row: clamp(slot * P4 + min(nvis, P4 - 1), 0, S * P4 - 1) (`decode_kernel_args`)
    orf = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=orf, data=vrow[0:1, 0:Bp], op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                       operand1=float(P4 - 1), engine=vec)
    nisa.tensor_tensor(dst=orf, data1=orf, data2=vrow[0:1, 2 * Bp:3 * Bp], op=nl.add, engine=vec)
    ori = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ori, data=orf, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=last, engine=vec)
    nisa.dma_copy(dst=orow.ap(pattern=[[B, 1], [1, Bp]], offset=b0), src=ori)

    wrow = nl.ndarray((1, NQ), dtype=f32, buffer=nl.sbuf)  # wts of the program's rows, (b, h) on partition 0
    nisa.dma_copy(dst=wrow, src=wts.ap(pattern=[[B * HEADS, 1], [1, NQ]], offset=b0 * HEADS))

    def bcast(row, n):
        """[1, n] fp32 on partition 0 -> [128, n] fp32 on every partition, exactly."""
        parts = [nl.ndarray((1, n), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(parts, row, nl.ndarray((1, n), dtype=f32, buffer=nl.sbuf))
        ps = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)
        for k in range(3):
            nisa.nc_matmul(dst=ps, stationary=ones_b[0:1, :], moving=parts[k], accumulate=k > 0)
        out = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out, src=ps, engine=vec)
        return out

    vb = bcast(vrow, 3 * Bp)
    nvis_b, cnt_b, base_b = vb[:, 0:Bp], vb[:, Bp:2 * Bp], vb[:, 2 * Bp:3 * Bp]
    wb = bcast(wrow, NQ)  # [128, (b, h)]

    # ---- q^T per row: [128 d, (b, h)] in the operand dtype (exact TensorE transposes, 4 rows per transpose)
    qT = nl.ndarray((PMAX, NQ), dtype=opd, buffer=nl.sbuf)
    for c0 in range(0, NQ, PMAX):
        n = min(PMAX, NQ - c0)
        qs = nl.ndarray((PMAX, DIM), dtype=opd, buffer=nl.sbuf)
        nisa.dma_copy(dst=qs[0:n, :], src=q.ap(pattern=[[DIM, n], [1, DIM]], offset=(b0 * HEADS + c0) * DIM))
        pq = nl.ndarray((PMAX, PMAX), dtype=opd, buffer=nl.psum)
        nisa.nc_transpose(dst=pq[:, 0:n], data=qs[0:n, :], engine=tens)
        nisa.tensor_copy(dst=qT[:, c0:c0 + n], src=pq[:, 0:n], engine=vec)

    # ---- the bias tail block (pos only): partition p of row b' kept iff 0 <= p - 4 b' < (pos + 1) % 4
    bias_sb = nl.ndarray((PMAX, Bp, NT_SEL + 1), dtype=f32, buffer=nl.sbuf)
    k1 = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=k1, data=dtail, op0=nl.greater_equal, operand0=0.0, engine=vec)
    k2 = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=k2, data1=dtail, data2=cnt_b, op=nl.less, engine=vec)
    nisa.tensor_tensor(dst=k1, data1=k1, data2=k2, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=bias_sb[:, :, NT_SEL], data=k1, op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                       operand1=BIG, engine=vec)
    base4 = nl.ndarray((PMAX, Bp, NT_SEL), dtype=f32, buffer=nl.sbuf)  # slot * P4 for every selection entry
    nisa.tensor_copy(dst=base4, src=base_b.expand_dim(2).broadcast(2, NT_SEL), engine=vec)

    # ---- scores S[p, b, t] (pool p * NT + t), rows software-pipelined
    S_sb = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    pkT = [nl.ndarray((PMAX, NT, PMAX), dtype=opd, buffer=nl.sbuf) for _ in range(2)] if mode != "t" else None

    def transposes(i):  # [d, t, pool p]
        if mode == "t":  # diagnostic: no transposes (the read is used as pk^T)
            return
        src, dst = pk_bufs[i % len(pk_bufs)], pkT[i % 2]
        for t0 in range(0, NT, TR_PK):
            n = min(TR_PK, NT - t0)
            pt = nl.ndarray((PMAX, TR_PK, PMAX), dtype=opd, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=pt[:, k, :], data=src[:, t0 + k, :], engine=tens)
            nisa.tensor_copy(dst=dst[:, t0:t0 + n, :], src=pt[:, 0:n, :],
                             engine=act if (t0 // TR_PK) % 2 == 0 else vec)  # PSUM evictions alternate engines
        if not upfront and i + PK_BUFS < Bp:
            pk_read(i + PK_BUFS)  # the buffer is free once its transposes are issued (WAR tracked by the compiler)

    def matmuls(i):
        src = pkT[i % 2] if mode != "t" else pk_bufs[i % len(pk_bufs)]
        groups = []
        for t0 in range(0, NT, SC_BANK):
            n = min(SC_BANK, NT - t0)
            ps = nl.ndarray((PMAX, SC_BANK, HEADS), dtype=f32, buffer=nl.psum)
            for k in range(n):
                nisa.nc_matmul(dst=ps[:, k, :], stationary=src[:, t0 + k, :], moving=qT[:, i * HEADS:(i + 1) * HEADS],
                               accumulate=False)
            groups.append((t0, n, ps))
        if mode == "t" and not upfront and i + PK_BUFS < Bp:
            pk_read(i + PK_BUFS)
        return groups

    def epilogue(i, groups):
        for t0, n, ps in groups:
            r = nl.ndarray((PMAX, SC_BANK, HEADS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=r[:, 0:n, :], data=ps[:, 0:n, :], op0=nl.multiply, operand0=SCALE, op1=nl.maximum,
                               operand1=0.0, engine=vec)
            rw = nl.ndarray((PMAX, SC_BANK, HEADS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rw[:, 0:n, :], data1=r[:, 0:n, :],
                               data2=wb[:, i * HEADS:(i + 1) * HEADS].expand_dim(1).broadcast(1, n), op=nl.multiply,
                               engine=vec)
            nisa.tensor_reduce(dst=S_sb[:, i, t0:t0 + n], op=nl.add, data=rw[:, 0:n, :], axis=2)

    transposes(0)
    for i in range(Bp):
        if i + 1 < Bp:
            transposes(i + 1)
        epilogue(i, matmuls(i))

    # ---- visibility (j < nvis) and the selection
    vis = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=vis, data1=jidx.expand_dim(1).broadcast(1, Bp), data2=nvis_b.expand_dim(2).broadcast(2, NT),
                       op=nl.less, engine=vec)
    final = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # 0 / 1
    if P <= TOPK:  # static: no row can see more than 512 pools
        nisa.tensor_copy(dst=final, src=vis, engine=vec)
    else:
        lim = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # +inf visible, -inf not
        nisa.tensor_scalar(dst=lim, data=vis, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
        vals = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=vals, data=S_sb, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=lim)

        # sign pass: L = 0 if count(vals >= 0) >= 512 (kth >= +0.0) else -1 (the image of key INT_MIN is 0xFFFFFFFF)
        ge0 = nl.ndarray((PMAX, Bp, NT), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge0, data=vals, op0=nl.greater_equal, operand0=0.0, engine=vec)
        c0 = nl.ndarray((PMAX, Bp), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=c0, op=nl.add, data=ge0, axis=2)
        ps0 = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps0, stationary=ones_b, moving=c0, accumulate=False)
        L = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=L, data=ps0, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract, operand1=1.0,
                           engine=vec)

        passes = radix_passes(bits or radix_bits(Bp))
        steps = {}
        for m, sh in passes:  # candidate offsets c << sh, c = 1 .. 2^m - 1 (bitvec shifts of small iota values)
            if m not in steps:
                cm = nl.ndarray((PMAX, (1 << m) - 1), dtype=i32, buffer=nl.sbuf)
                nisa.iota(dst=cm, pattern=[[1, (1 << m) - 1]], offset=1, channel_multiplier=0)
                steps[m] = cm
        for m, sh in passes:
            T = (1 << m) - 1
            st = nl.ndarray((PMAX, T), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=st, data=steps[m], op0=nl.left_shift, operand0=sh, engine=vec)
            thr = nl.ndarray((PMAX, Bp, T), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=thr, data1=L.expand_dim(2).broadcast(2, T), data2=st.expand_dim(1).broadcast(1, Bp),
                               op=nl.bitwise_xor, engine=vec)
            ge = nl.ndarray((PMAX, Bp, T, NT), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ge, data1=vals.expand_dim(2).broadcast(2, T),
                               data2=thr.view(f32).expand_dim(3).broadcast(3, NT), op=nl.greater_equal, engine=vec)
            cnt = nl.ndarray((PMAX, Bp, T), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=cnt, op=nl.add, data=ge, axis=3)
            pc = nl.ndarray((PMAX, Bp, T), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pc, stationary=ones_b, moving=cnt, accumulate=False)
            sat = nl.ndarray((PMAX, Bp, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sat, data=pc, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
            dig = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)  # #(thresholds kept): counts fall with c
            nisa.tensor_reduce(dst=dig, op=nl.add, data=sat, axis=2)
            nisa.tensor_scalar(dst=dig, data=dig, op0=nl.left_shift, operand0=sh, engine=vec)
            nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
        kth = L.view(f32)  # the exact 512-th largest visible score of every row with >= 512 visible pools

        # s > kth, plus the lowest-index 512 - #(s > kth) pools equal to kth
        kb = kth.expand_dim(2).broadcast(2, NT)
        gt = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
        eq = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
        seg = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # 0 at each row's first column: the scan restarts
        nisa.memset(dst=seg, value=1.0, engine=pool)
        nisa.memset(dst=seg[:, :, 0:1], value=0.0, engine=pool)
        eqs = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # inclusive count of ties along t
        nisa.tensor_tensor_scan(dst=eqs.reshape((PMAX, Bp * NT)), data0=seg.reshape((PMAX, Bp * NT)),
                                data1=eq.reshape((PMAX, Bp * NT)), initial=0.0, op0=nl.multiply, op1=nl.add)
        cnts = nl.ndarray((PMAX, 2, Bp), dtype=bf16, buffer=nl.sbuf)  # [#gt | #eq] per partition (<= NT)
        nisa.tensor_reduce(dst=cnts[:, 0, :], op=nl.add, data=gt, axis=2)
        nisa.tensor_copy(dst=cnts[:, 1, :], src=eqs[:, :, NT - 1], engine=vec)
        pg = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.psum)  # #(s > kth) on every partition
        nisa.nc_matmul(dst=pg, stationary=ones_b, moving=cnts[:, 0, :], accumulate=False)
        pe = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.psum)  # ties on the partitions before p
        nisa.nc_matmul(dst=pe, stationary=ustrict, moving=cnts[:, 1, :], accumulate=False)
        need = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
        nisa.tensor_scalar(dst=need, data=pg, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
        rank = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # inclusive rank among the ties (pool order)
        nisa.tensor_tensor(dst=rank, data1=eqs, data2=pe.expand_dim(2).broadcast(2, NT), op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=rank, data1=rank, data2=need.expand_dim(2).broadcast(2, NT), op=nl.less_equal,
                           engine=vec)
        nisa.tensor_tensor(dst=rank, data1=rank, data2=eq, op=nl.multiply, engine=vec)
        sel = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sel, data1=gt, data2=rank, op=nl.add, engine=vec)
        # rows with <= 512 visible pools keep every visible pool: final = sel + small * (vis - sel)
        small = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=small, data=nvis_b, op0=nl.less_equal, operand0=float(TOPK), engine=vec)
        dv = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dv, data1=vis, data2=sel, op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=dv, data1=dv, data2=small.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=final, data1=sel, data2=dv, op=nl.add, engine=vec)

    if debug:  # pool p * NT + t of row b -> [b, p * NT + t]
        nisa.dma_copy(dst=scores_out.ap(pattern=[[NT, PMAX], [P, Bp], [1, NT]], offset=b0 * P), src=S_sb)
        nisa.dma_copy(dst=sel_out.ap(pattern=[[NT, PMAX], [P, Bp], [1, NT]], offset=b0 * P), src=final)

    # ---- compaction: per round of <= 8 rows, the row's mask on partition 16 r in pool order, GpSimd nonzero_with_count
    rows_i = nl.ndarray((PMAX, Bp, NT_SEL), dtype=i32, buffer=nl.sbuf)
    for rd in range(n_nz):
        r0 = rd * NZ_ROWS
        nr = min(NZ_ROWS, Bp - r0)
        mw = mwide[rd]
        nisa.tensor_copy(dst=mw.reshape((PMAX, NT, NZ_ROWS, GPS))[:, :, 0:nr, 0].permute((0, 2, 1)),
                         src=final[:, r0:r0 + nr, :], engine=vec)
        nz_in = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)  # [16 r, p * NT + t]
        nz_v = nz_in.reshape((PMAX, PMAX, NT))
        for t0 in range(0, NT, TR_BF16):
            n = min(TR_BF16, NT - t0)
            pm = nl.ndarray((PMAX, TR_BF16, PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=pm[:, k, :], data=mw[:, t0 + k, :], engine=tens)
            nisa.tensor_copy(dst=nz_v[:, :, t0:t0 + n].permute((0, 2, 1)), src=pm[:, 0:n, :],
                             engine=vec if (t0 // TR_BF16) % 2 == 0 else act)
        nz = nz_out[rd]
        nisa.nonzero_with_count(dst=nz, src=nz_in, index_offset=0, padding_val=-1)
        ef = nl.ndarray((PMAX, TOPK), dtype=f32, buffer=nl.sbuf)  # the first 512 entries (ids < 2^12, -1 padding)
        nisa.tensor_copy(dst=ef, src=nz[:, 0:TOPK], engine=vec)
        pe4 = nl.ndarray((PMAX, NT_SEL, PMAX), dtype=f32, buffer=nl.psum)  # [entry p, g, 16 r]
        for g in range(NT_SEL):
            nisa.nc_transpose(dst=pe4[:, g, :], data=ef[:, g * PMAX:(g + 1) * PMAX], engine=tens)
        ids = pe4.reshape((PMAX, NT_SEL, NZ_ROWS, GPS))[:, :, 0:nr, 0].permute((0, 2, 1))  # [p, r, g]
        rf = nl.ndarray((PMAX, NZ_ROWS, NT_SEL), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=rf[:, 0:nr, :], data=ids, op0=nl.maximum, operand0=0.0, op1=nl.add,
                                  operand1=base4[:, r0:r0 + nr, :])
        nisa.tensor_scalar(dst=rows_i[:, r0:r0 + nr, :], data=rf[:, 0:nr, :], op0=nl.maximum, operand0=0.0,
                           op1=nl.minimum, operand1=last, engine=vec)
        nisa.tensor_scalar(dst=bias_sb[:, r0:r0 + nr, 0:NT_SEL], data=ids, op0=nl.minimum, operand0=0.0,
                           op1=nl.multiply, operand1=BIG, engine=vec)

    nisa.dma_copy(dst=idxT.ap(pattern=[[B * NT_SEL, PMAX], [1, Bp * NT_SEL]], offset=b0 * NT_SEL),
                  src=rows_i.reshape((PMAX, Bp * NT_SEL)))
    nisa.dma_copy(dst=bias.ap(pattern=[[B * (NT_SEL + 1), PMAX], [1, Bp * (NT_SEL + 1)]], offset=b0 * (NT_SEL + 1)),
                  src=bias_sb.reshape((PMAX, Bp * (NT_SEL + 1))))
    if debug:
        return idxT, orow, bias, scores_out, sel_out
    return idxT, orow, bias
