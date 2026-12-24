"""uc-c1 plan 5: the CP decode site's exact selections (`dsa.cp_decode`) as NKI kernels, the same rule as the torch
reference functions `dsa.cp_local_select` (+ `dsa.compact_pools`) and `dsa.cp_merge_select`, bit for bit. Plain functions:
the caller applies `nki.jit` and launches them on the LNC2 grid (`[2]`, rows split over the programs; `[1]` for an odd
row count).

`cp_local_select_tkg(sc, base_r, start, cp)` -> sel [B, 512] int32: rank-local candidates of every row b:

    vis[b, l]  = g0(l) < vlim[b]       g0(l) = l + (l // 512) (cp - 1) 512 = gidx(l) - 512 rank, vlim = nvis - 512 rank,
                                       rank = base_r & (cp - 1), nvis = (start + 1) >> 2 (in-kernel bitvec ops: exact)
    pick[b, l] = vis and (all visible if <= 512 are, else the exact top 512 of the visible scores with -0.0 = +0.0 and
                 ties to the lower local index)                                        = `dsa.cp_local_select`
    sel[b]     = the picked local pool ids in ascending order, -1 after the last       = `dsa.compact_pools(pick)`

    sc     [B, Pl] fp32  this rank's local pool scores (`dsa.arena_scores`), Pl = n_loc * 512, 512 < Pl <= 128 NT_MAX
    base_r [B] int32     the arena keyword base + tp_rank (`dsa.cp_decode`'s base_r; the base a multiple of the stripe)
    start  [B] int32     the rows' positions
    cp     static int    the stripe width (a power of two)

  Layout: pool l of a row on partition l // NT, free l % NT (NT = Pl / 128): every partition reads one contiguous run of
  NT scores per row. The selection is the decode front's (`dsa_front_nki`): -0.0 -> +0.0 and -inf for invisible pools,
  a sign pass then radix passes over the fp32 order key with free-axis counts and ones-matmul partition sums, the
  lowest-index ties at the k-th value by an inclusive scan along the free axis plus a strictly triangular ones matmul
  over partitions; rows with <= 512 visible pools keep every visible pool. Compaction (`_compact_mm`, no GpSimd):
  output slot k of a row (k = 4 kp + kt, on partition kp) is owned by the partition p whose picks
  [Cx[p], Cx[p] + cnt[p]) contain k (Cx = exclusive prefix of the per-partition pick counts, the strictly triangular
  matmul of the ties); a one-hot [p, k] matmul gathers that partition's inclusive pick counts along t (+ Cx and p) and
  the pick's column is #(t: cum[t] <= k - Cx). Every sum has one non-zero term: exact. All rows are selected at once at
  every Pl up to 128 NT_MAX = 32768 (the 1,048,576 bucket at cp 8).

`cp_merge_select_tkg(g, base_r, cp)` -> keep [B, 512] fp32 (0 / 1): this rank's slice of `dsa.cp_merge_select`:

    g    [cp * B * 2 * 512] fp32  the all-gathered candidates of `cp_decode` (rank-major [cp, B, 2 (score, global
                                  index), 512]; 2^24 index = no candidate, viewed flat). Validity comes from the
                                  index alone and an invalid slot's score is forced to -inf in-kernel: compiled, the
                                  -inf filler arrives as -FLT_MAX (j15), so the score cannot be trusted for it
    base_r [B] int32              as above: rank = base_r & (cp - 1)
    keep[b, i] = candidate (rank, i) of row b is in the global top 512 (score desc, ties to the lower global index;
                 every valid candidate when <= 512 are valid)

  Layout: candidate (r, i) on partition i // 4, free (r, i % 4) (NT = 4 cp). The k-th value is the same radix select;
  the ties at it are resolved by a radix search of the need-th smallest global index among them (3-bit passes over 20
  index bits: counts of ties below each threshold), then keep = gt | (eq & idx <= that index). This rank's slice is
  the sum over r of [r == rank] keep[:, r, :] (static per-r multiply-adds of a 0 / 1 tile).

Integer hazard (nki.api.shared): arithmetic ALU ops go through fp32; order keys / thresholds and rank / nvis are built
with bitvec ops on int32 tiles only, every other integer (pool ids, global indices, counts) stays below 2^24. (j13: the
rank / limit computed by XLA in fp32 from base_r / start, `floor(x / cp)`, broke the selection on device: the kernels
take the raw int32 inputs.) DMA forms: every DMA is
static (no runtime offset, no stride-0 partition pattern, no dma_transpose); per-row values reach every partition by
an exact bf16 3-way split and K = 1 ones matmuls.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .dsa_front_nki import INF, PMAX, TOPK, _split3, radix_bits, radix_passes

CP_BIG = float(1 << 24)  # an invalid candidate's global index (`dsa._CP_BIG`; above every pool index, exact)

NT_MAX = 256  # local pools per partition: Pl <= 32768 (the 1,048,576 bucket at cp 8, 524,288 at cp 16)
BMAX = 8  # rows per program

IDX_BITS = 20  # global pool indices < 2^20 (`dsa.cp_merge_select`: contexts up to 4M tokens; 2^24 = no candidate)
IDX_RADIX = 3  # index bits per tie pass in the merge
RADIX_ELEMS = 1024  # local select: rows x NT from which the radix passes take 1 key bit (else 2)


def _programs(B):
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(B % nprog == 0 and 0 < B // nprog <= BMAX,
                  f"cp select kernels need B % {nprog} == 0 and B / {nprog} <= {BMAX}, got B={B}")
    return nprog, pid, B // nprog


def _bcast(row, n, ones_b):
    """[1, n] fp32 on partition 0 -> [128, n] fp32 on every partition, exactly (`dsa_front_nki`'s bcast)."""
    f32, bf16 = nl.float32, nl.bfloat16
    parts = [nl.ndarray((1, n), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, row, nl.ndarray((1, n), dtype=f32, buffer=nl.sbuf))
    ps = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)
    for k in range(3):
        nisa.nc_matmul(dst=ps, stationary=ones_b[0:1, :], moving=parts[k], accumulate=k > 0)
    out = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=ps, engine=nisa.engine.vector)
    return out


def _consts():
    bf16 = nl.bfloat16
    ones_b = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    return ones_b


def _psum_count(ones_b, cnt, shape):
    """Partition sum of the bf16 per-partition counts `cnt` (exact integers <= 256), on every partition (fp32 PSUM)."""
    ps = nl.ndarray(shape, dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=ones_b, moving=cnt, accumulate=False)
    return ps


def _kth(vals, Bp, NT, ones_b, bits):
    """The exact TOPK-th largest of vals [128, Bp, NT] fp32 (no NaN, no -0.0; -inf allowed) per row, as an int32
    [128, Bp] tile holding its fp32 bits on every partition (`dsa._kth_radix`'s result; rows with < TOPK finite values
    get a value <= -inf that the callers override). The decode front's radix select."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    ge0 = nl.ndarray((PMAX, Bp, NT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ge0, data=vals, op0=nl.greater_equal, operand0=0.0, engine=vec)
    c0 = nl.ndarray((PMAX, Bp), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=c0, op=nl.add, data=ge0, axis=2)
    ps0 = _psum_count(ones_b, c0, (PMAX, Bp))
    L = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)  # 0 if count(vals >= 0) >= TOPK else -1 (image of INT_MIN)
    nisa.tensor_scalar(dst=L, data=ps0, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract, operand1=1.0,
                       engine=vec)
    passes = radix_passes(bits)
    steps = {}
    for m, sh in passes:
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
        cnt = nl.ndarray((PMAX, Bp, T), dtype=bf16, buffer=nl.sbuf)
        ge = nl.ndarray((PMAX, Bp, T, NT), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ge, data1=vals.expand_dim(2).broadcast(2, T),
                           data2=thr.view(f32).expand_dim(3).broadcast(3, NT), op=nl.greater_equal, engine=vec)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=ge, axis=3)
        pc = _psum_count(ones_b, cnt, (PMAX, Bp, T))
        sat = nl.ndarray((PMAX, Bp, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sat, data=pc, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
        dig = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dig, op=nl.add, data=sat, axis=2)
        nisa.tensor_scalar(dst=dig, data=dig, op0=nl.left_shift, operand0=sh, engine=vec)
        nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
    return L


def _row_vals(base_r, start, B, Bp, b0, cp):
    """Partition 0: (rank [1, Bp] fp32, vlim [1, Bp] fp32 = ((start + 1) >> 2) - 512 rank, or None without start) of
    the program's rows, from the int32 inputs by bitvec ops (exact)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    b_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_i, src=base_r.ap(pattern=[[B, 1], [1, Bp]], offset=b0))
    r_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r_i, data=b_i, op0=nl.bitwise_and, operand0=cp - 1, engine=vec)
    r_f = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r_f, src=r_i, engine=vec)
    if start is None:
        return r_f, None
    s_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s_i, src=start.ap(pattern=[[B, 1], [1, Bp]], offset=b0))
    p1 = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)  # start + 1 (fp32 ALU: exact below 2^24)
    nisa.tensor_scalar(dst=p1, data=s_i, op0=nl.add, operand0=1.0, engine=vec)
    nv_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nv_i, data=p1, op0=nl.right_shift, operand0=2, engine=vec)
    vl = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vl, src=nv_i, engine=vec)
    off = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off, data=r_f, op0=nl.multiply, operand0=float(TOPK), engine=vec)
    nisa.tensor_tensor(dst=vl, data1=vl, data2=off, op=nl.subtract, engine=vec)
    return r_f, vl


def _compact_mm(final, seg, CUM, kio, kk, ones_b, ustrict, sel_out, brow, r0, n, NT, KT, cand=None):
    """The pick masks `final` [128, n, NT] (0 / 1; pool l on partition l // NT, free l % NT) of n rows -> sel_out[brow ..
    brow + n) = the picked pool ids ascending, -1 after the last, without GpSimd: output slot k (KT kp + kt on
    partition kp, column kt) is owned by the partition p whose picks [Cx[p], Cx[p] + cnt[p]) contain k (Cx: exclusive
    prefix of the per-partition picks, a strictly triangular matmul); a one-hot [p, k] matmul gathers that partition's
    inclusive pick count along t (CUM) and its Cx / p, and the pick's column is #(t: cum[t] <= k - Cx). Every sum has
    one non-zero term: exact.

    cand (issue #21, `cp_local_select_cand_tkg`): dict(parts = the exact bf16 3-way split of the program's scores
    [128, n, NT], rb = the rows' rank on every partition [128, n] fp32, out = the [B, 2, 512] fp32 HBM output, cp) ->
    also writes the rows' merge candidates: out[b, 0, k] = the k-th pick's score (the same one-hot matmul over the
    split, then the pick's column by a masked free-axis sum: one non-zero term, exact; a zero's sign is not kept,
    the merge reads -0.0 as +0.0), -inf after the last pick; out[b, 1, k] = its global pool index g0(id) + 512 rank,
    2^24 after the last pick: `cp_decode`'s (cs, cj) pair, stacked as its all-gather takes it."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    cumf = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # inclusive pick count along t
    nisa.tensor_tensor_scan(dst=cumf.reshape((PMAX, n * NT)), data0=seg.reshape((PMAX, n * NT)),
                            data1=final.reshape((PMAX, n * NT)), initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_copy(dst=CUM[:, r0:r0 + n, 0:NT], src=cumf, engine=vec)
    cnt = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt, src=cumf[:, :, NT - 1], engine=vec)
    px = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=px, stationary=ustrict, moving=cnt, accumulate=False)
    cx = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # exclusive prefix of the picks (<= 512)
    nisa.tensor_copy(dst=cx, src=px, engine=vec)
    ci = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # inclusive
    nisa.tensor_tensor(dst=ci, data1=cx, data2=cnt, op=nl.add, engine=vec)
    cxi = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cxi, src=cx, engine=vec)
    hi_i = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi_i, data=cxi, op0=nl.right_shift, operand0=8, engine=vec)
    lo_i = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=cxi, op0=nl.bitwise_and, operand0=255, engine=vec)
    nisa.tensor_copy(dst=CUM[:, r0:r0 + n, NT + 1], src=hi_i, engine=vec)
    nisa.tensor_copy(dst=CUM[:, r0:r0 + n, NT], src=lo_i, engine=vec)
    # one-hot [p, r, kt, kp] = (k >= Cx[p]) - (k >= Ci[p]), k = KT kp + kt
    k_b = kio.expand_dim(1).broadcast(1, n)
    ge0 = nl.ndarray((PMAX, n, KT, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ge0, data1=k_b, data2=cx.expand_dim(2).expand_dim(3).broadcast(2, KT).broadcast(3, PMAX),
                       op=nl.greater_equal, engine=vec)
    ge1 = nl.ndarray((PMAX, n, KT, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ge1, data1=k_b, data2=ci.expand_dim(2).expand_dim(3).broadcast(2, KT).broadcast(3, PMAX),
                       op=nl.greater_equal, engine=vec)
    oh = nl.ndarray((PMAX, n, KT, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=oh, data1=ge0, data2=ge1, op=nl.subtract, engine=vec)
    # the owner's [Cx lo, Cx hi, p, 1] per slot, then the pick's column
    ex = nl.ndarray((PMAX, KT, n, 4), dtype=f32, buffer=nl.psum)
    for r in range(n):
        for kt in range(KT):
            nisa.nc_matmul(dst=ex[:, kt, r, :], stationary=oh[:, r, kt, :], moving=CUM[:, r0 + r, NT:NT + 4],
                           accumulate=False)
    exs = nl.ndarray((PMAX, KT, n, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=exs, src=ex, engine=vec)
    loc = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)  # k - Cx of the owner
    nisa.scalar_tensor_tensor(dst=loc, data=exs[:, :, :, 1], op0=nl.multiply, operand0=-256.0, op1=nl.subtract,
                              operand1=exs[:, :, :, 0])
    nisa.tensor_tensor(dst=loc, data1=loc, data2=kk.expand_dim(2).broadcast(2, n), op=nl.add, engine=vec)
    tcnt = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)
    for r in range(n):
        for kt in range(KT):
            g_ps = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=g_ps, stationary=oh[:, r, kt, :], moving=CUM[:, r0 + r, 0:NT], accumulate=False)
            junk = nl.ndarray((PMAX, NT), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=junk, data=g_ps, op0=nl.less_equal, operand0=loc[:, kt, r:r + 1],
                                      reduce_op=nl.add, reduce_res=tcnt[:, kt, r:r + 1])
    idf = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)  # (valid ? p NT + t + 1 : 0) - 1
    nisa.scalar_tensor_tensor(dst=idf, data=exs[:, :, :, 2], op0=nl.multiply, operand0=float(NT), op1=nl.add,
                              operand1=tcnt)
    nisa.tensor_scalar(dst=idf, data=idf, op0=nl.add, operand0=1.0, engine=vec)
    nisa.tensor_tensor(dst=idf, data1=idf, data2=exs[:, :, :, 3], op=nl.multiply, engine=vec)
    out_i = nl.ndarray((PMAX, n, KT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=out_i, data=idf.permute((0, 2, 1)), op0=nl.subtract, operand0=1.0, engine=vec)
    nisa.dma_copy(dst=sel_out.ap(pattern=[[KT, PMAX], [TOPK, n], [1, KT]], offset=brow * TOPK), src=out_i)
    if cand is None:
        return
    # ---- issue #21: the merge candidates (score, global index) of every output slot
    parts, rb, cp = cand["parts"], cand["rb"], cand["cp"]
    tio = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)  # [., t] = t
    nisa.iota(dst=tio, pattern=[[1, NT]], offset=0, channel_multiplier=0)
    cs = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)
    for r in range(n):
        for kt in range(KT):
            s_ps = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.psum)  # the owner partition's scores along t
            for k3 in range(3):
                nisa.nc_matmul(dst=s_ps, stationary=oh[:, r, kt, :], moving=parts[k3][:, r0 + r, :],
                               accumulate=k3 > 0)
            prod = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)  # (t == column) * score
            nisa.scalar_tensor_tensor(dst=prod, data=tio, op0=nl.equal, operand0=tcnt[:, kt, r:r + 1],
                                      op1=nl.multiply, operand1=s_ps)
            nisa.tensor_reduce(dst=cs[:, kt, r:r + 1], op=nl.add, data=prod, axis=1)
    valid = exs[:, :, :, 3]  # [128, KT, n] 1 on the slots before the row's last pick
    ci = nl.ndarray((PMAX, n, 2, KT), dtype=f32, buffer=nl.sbuf)
    lim = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)  # +inf valid, -inf not
    nisa.tensor_scalar(dst=lim, data=valid, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    nisa.tensor_tensor(dst=ci[:, :, 0, :], data1=cs.permute((0, 2, 1)), data2=lim.permute((0, 2, 1)), op=nl.minimum,
                       engine=vec)
    # global index g0(id) + 512 rank = id + (id >> 9) (cp - 1) 512 + 512 rank (exact: < 2^24); 2^24 when not valid
    pg = nl.ndarray((PMAX, n, KT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg, data=out_i, op0=nl.right_shift, operand0=9, engine=vec)
    gj = nl.ndarray((PMAX, n, KT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=gj, data=pg, op0=nl.multiply, operand0=float((cp - 1) * TOPK), engine=vec)
    nisa.tensor_tensor(dst=gj, data1=gj, data2=out_i, op=nl.add, engine=vec)
    r512 = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r512, data=rb[:, r0:r0 + n], op0=nl.multiply, operand0=float(TOPK), engine=vec)
    nisa.tensor_tensor(dst=gj, data1=gj, data2=r512.expand_dim(2).broadcast(2, KT), op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=gj, data=gj, op0=nl.subtract, operand0=CP_BIG, engine=vec)  # valid (gj - BIG) + BIG
    nisa.tensor_tensor(dst=gj, data1=gj, data2=valid.permute((0, 2, 1)), op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=ci[:, :, 1, :], data=gj, op0=nl.add, operand0=CP_BIG, engine=vec)
    nisa.dma_copy(dst=cand["out"].ap(pattern=[[KT, PMAX], [2 * TOPK, n], [TOPK, 2], [1, KT]], offset=brow * 2 * TOPK),
                  src=ci)


def cp_local_select_tkg(sc, base_r, start, cp, debug=0):
    """See the module docstring. debug=1 also returns the pick mask [B, Pl] fp32 (0 / 1).

    All the program's rows are selected at once (Pl <= 128 NT_MAX = 32768: the 1M-token bucket at cp 8 fits SBUF at 8
    rows); the compaction is `_compact_mm` (one-hot matmul compaction, no GpSimd)."""
    return _local(sc, base_r, start, cp, debug, 0, None)


def cp_local_select_cand_tkg(sc, base_r, start, cp, debug=0):
    """Issue #21 (`dsa.CP_FUSE` >= 1, impl rev i21.1): `cp_local_select_tkg` that also returns the merge candidates
    [B, 2, 512] fp32 (`_compact_mm`'s cand): (sel, cand[, pick])."""
    return _local(sc, base_r, start, cp, debug, 1, None)


def cp_local_select_qk_tkg(q, wts, pkc, base_r, start, cp, debug=0):
    """Issue #21 (`dsa.CP_FUSE` 2, impl rev i21.2): `cp_local_select_cand_tkg` with the rank-local indexer scores
    computed in the kernel instead of read: q [B, 32, 128] bf16 (the rows' indexer queries, rounded to bf16 as
    `dsa.arena_scores` rounds them), wts [B, 32] fp32, pkc [R, Pl, 128] bf16 the local pooled keys of the call's R
    requests (`dsa.arena_pk_ctx`: request j's keys serve rows j n .. j n + n - 1, n = B / R consecutive rows per
    request: the verify blocks) -> (sel, cand[, sc [B, Pl] fp32, pick]). Scores: per 128-pool column t the
    [128 pools, 128 d] key tile (pool p NT + t on partition p) is transposed on TensorE (bit-exact) and multiplied by
    q^T (bf16 operands: exact products, fp32 PSUM sums over d), then relu(x 128^-0.5) on ScalarE, x wts and the sum
    over the 32 heads on VectorE (fp32): `arena_scores` up to the order of the fp32 sums (not bitwise the compiled
    torch scores); the selection is exact on these scores. i21.2 (glm-agentx-uc-c32 plan 9): R >= 1 requests per call
    (a program scores each request its rows belong to, <= 4 rows of one request per program, `_scores`); a row's
    arithmetic is i21.1's (the one-request calls' outputs are unchanged)."""
    return _local(None, base_r, start, cp, debug, 1, (q, wts, pkc))


IDX_H = 32  # indexer heads
IDX_D = 128  # indexer head dim
SC_T = 8  # score columns t per PSUM bank (8 x 64 <= 512 fp32 at 2 rows of a request; fewer at more rows)
PK_BLOCK = 32  # key columns per streamed block: [128, 32, 128] bf16, 8 KiB per partition (`_scores`)


def _segments(B, R, Bp, b0):
    """The program's rows [b0, b0 + Bp) as runs of one request each: [(request j, first row, end row)], n = B / R
    consecutive rows per request (static)."""
    n = B // R
    out, b = [], b0
    while b < b0 + Bp:
        e = min(b0 + Bp, (b // n + 1) * n)
        out.append((b // n, b, e))
        b = e
    return out


def _scores(q, wts, pkc, B, Bp, b0, NT, ones_b):
    """Issue #21: the program's rows' local scores S [128, Bp, NT] fp32 (pool p NT + t on partition p, column t).

    glm-agentx-uc-c32 plan 9 (i21.2): each request with rows in the program (a run of <= 4 rows, `_segments`; the B 16
    verify block of 4 requests x 4 rows: 2 per program) is scored against its own keys pkc[j], streamed in PK_BLOCK
    column blocks through two buffers (the next block's DMA overlaps this block's transposes) instead of one resident
    [128, NT, 128] tile (64 KiB per partition at NT 256), so 8 rows' select tiles fit SBUF beside them. The per-element
    instructions are i21.1's (one transpose per key tile, the bf16 matmul, relu x 128^-0.5 on ScalarE, x wts and the
    32-head sum on VectorE), and a one-request program's column groups are i21.1's too."""
    f32, bf16 = nl.float32, nl.bfloat16
    vec, act = nisa.engine.vector, nisa.engine.scalar
    R = pkc.shape[0]
    Pl = NT * PMAX
    segs = _segments(B, R, Bp, b0)
    kernel_assert(all((e - s) * IDX_H <= PMAX for _, s, e in segs),
                  f"cp_local_select_qk_tkg needs <= 4 rows of one request per program, got runs "
                  f"{[(s, e) for _, s, e in segs]} (B={B}, R={R})")
    w_row = nl.ndarray((1, Bp * IDX_H), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_row, src=wts.ap(pattern=[[Bp * IDX_H, 1], [1, Bp * IDX_H]], offset=b0 * IDX_H))
    wb = _bcast(w_row, Bp * IDX_H, ones_b)  # [128, (b, h)] on every partition

    S = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    KB = min(PK_BLOCK, NT)
    pk_buf = [nl.ndarray((PMAX, KB, IDX_D), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    h2 = PMAX // 2
    TR = 8  # bf16 [128, 128] transposes per PSUM bank
    n_ev = n_blk = 0
    for j, s0, s1 in segs:
        nb, r0 = s1 - s0, s0 - b0  # the run's rows, its first row in the program
        BH = nb * IDX_H
        q_sb = nl.ndarray((BH, IDX_D), dtype=bf16, buffer=nl.sbuf)  # [(b, h), d]
        nisa.dma_copy(dst=q_sb, src=q.ap(pattern=[[IDX_D, BH], [1, IDX_D]], offset=s0 * IDX_H * IDX_D))
        ps_q = nl.ndarray((IDX_D, BH), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_q, data=q_sb, engine=nisa.engine.tensor)
        qT = nl.ndarray((IDX_D, BH), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qT, src=ps_q, engine=vec)
        wj = wb[:, r0 * IDX_H:(r0 + nb) * IDX_H]
        TB = max(1, min(SC_T, 512 // BH))  # columns per PSUM bank
        for k0 in range(0, NT, KB):
            kn = min(KB, NT - k0)
            pk_sb = pk_buf[n_blk % 2]  # [p, t - k0, d] = pkc[j, p NT + t, d]
            n_blk += 1
            for half in range(2):  # two partition halves on the two HWDGE queues
                nisa.dma_copy(dst=pk_sb[half * h2:(half + 1) * h2, 0:kn, :],
                              src=pkc.ap(pattern=[[NT * IDX_D, h2], [1, kn * IDX_D]],
                                         offset=(j * Pl + half * h2 * NT + k0) * IDX_D),
                              dge_mode=nisa.dge_mode.hwdge, engine=(nisa.engine.sync, nisa.engine.scalar)[half])
            for t0 in range(k0, k0 + kn, TB):
                tn = min(TB, k0 + kn - t0)
                ps_s = nl.ndarray((PMAX, TB, BH), dtype=f32, buffer=nl.psum)
                for c0 in range(t0, t0 + tn, TR):
                    cn = min(TR, t0 + tn - c0)
                    pt = nl.ndarray((IDX_D, TR, PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(cn):
                        nisa.nc_transpose(dst=pt[:, k, :], data=pk_sb[:, c0 - k0 + k, :], engine=nisa.engine.tensor)
                    kT = nl.ndarray((IDX_D, TR, PMAX), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=kT[:, 0:cn, :], src=pt[:, 0:cn, :], engine=act if n_ev % 2 else vec)
                    n_ev += 1
                    for k in range(cn):
                        nisa.nc_matmul(dst=ps_s[:, c0 + k - t0, :], stationary=kT[:, k, :],
                                       moving=qT)  # [pools, (b, h)]
                r = nl.ndarray((PMAX, TB, BH), dtype=f32, buffer=nl.sbuf)  # relu(s 128^-0.5)
                nisa.activation(dst=r[:, 0:tn, :], op=nl.relu, data=ps_s[:, 0:tn, :], scale=IDX_D ** -0.5)
                nisa.tensor_tensor(dst=r[:, 0:tn, :], data1=r[:, 0:tn, :], data2=wj.expand_dim(1).broadcast(1, tn),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=S[:, r0:r0 + nb, t0:t0 + tn].permute((0, 2, 1)),
                                   data=r[:, 0:tn, :].reshape((PMAX, tn, nb, IDX_H)), op=nl.add, axis=3)
    return S


def _local(sc, base_r, start, cp, debug, cand, qk):
    """The local select body (`cp_local_select_tkg`; cand = 1: `cp_local_select_cand_tkg`; qk = (q, wts, pkc):
    `cp_local_select_qk_tkg`)."""
    if qk is None:
        B, Pl = sc.shape
    else:
        B = qk[0].shape[0]
        R, Pl = qk[2].shape[0], qk[2].shape[1]
        kernel_assert(tuple(qk[0].shape) == (B, IDX_H, IDX_D) and tuple(qk[1].shape) == (B, IDX_H)
                      and tuple(qk[2].shape) == (R, Pl, IDX_D) and 0 < R and B % R == 0,
                      f"q [B, 32, 128], wts [B, 32], pkc [R, Pl, 128] with R | B: {tuple(qk[0].shape)}, "
                      f"{tuple(qk[1].shape)}, {tuple(qk[2].shape)}")
    nprog, pid, Bp = _programs(B)
    kernel_assert(tuple(base_r.shape) == (B,) and tuple(start.shape) == (B,),
                  f"base_r / start must be [B], got {tuple(base_r.shape)}, {tuple(start.shape)}")
    kernel_assert(Pl % TOPK == 0 and TOPK < Pl <= PMAX * NT_MAX,
                  f"cp_local_select_tkg needs Pl a multiple of {TOPK} in ({TOPK}, {PMAX * NT_MAX}], got {Pl}")
    kernel_assert(cp > 1 and cp & (cp - 1) == 0, f"cp must be a power of two > 1, got {cp}")
    b0 = pid * Bp
    NT = Pl // PMAX
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd

    sel_out = nl.ndarray((B, TOPK), dtype=i32, buffer=nl.shared_hbm)
    cand_out = nl.ndarray((B, 2, TOPK), dtype=f32, buffer=nl.shared_hbm) if cand else None
    if debug:
        pick_out = nl.ndarray((B, Pl), dtype=f32, buffer=nl.shared_hbm)
        sc_out = nl.ndarray((B, Pl), dtype=f32, buffer=nl.shared_hbm) if qk is not None else None

    ones_b = _consts()
    ustrict = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # [p', p] = 1 iff p' < p: exclusive prefix
    nisa.affine_select(dst=ustrict, pattern=[[1, PMAX]], channel_multiplier=-1, on_true_tile=ones_b,
                       on_false_value=0.0, cmp_op=nl.greater, offset=0)
    KT = TOPK // PMAX  # output slot k = KT kp + kt: KT tiles of 128
    NC = NT + 4  # CUM columns: inclusive pick counts along t | Cx lo | Cx hi | partition | 1
    kio = nl.ndarray((PMAX, KT, PMAX), dtype=f32, buffer=nl.sbuf)  # [., kt, kp] = KT kp + kt
    nisa.iota(dst=kio, pattern=[[1, KT], [KT, PMAX]], offset=0, channel_multiplier=0)
    kk = nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.sbuf)  # [kp, kt] = KT kp + kt
    nisa.iota(dst=kk, pattern=[[1, KT]], offset=0, channel_multiplier=KT)
    pcol = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=pcol, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    CUM = nl.ndarray((PMAX, Bp, NC), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=CUM[:, :, NT + 3:NT + 4], value=1.0, engine=pool)
    nisa.tensor_copy(dst=CUM[:, :, NT + 2:NT + 3], src=pcol.expand_dim(1).broadcast(1, Bp), engine=vec)

    # g0(l) = l + (l >> 9) * (cp - 1) * 512, l = p * NT + t (exact: < 2^24)
    li = nl.ndarray((PMAX, NT), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=li, pattern=[[1, NT]], offset=0, channel_multiplier=NT)
    pg = nl.ndarray((PMAX, NT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg, data=li, op0=nl.right_shift, operand0=9, engine=vec)
    g0 = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g0, data=pg, op0=nl.multiply, operand0=float((cp - 1) * TOPK), engine=vec)
    nisa.tensor_tensor(dst=g0, data1=g0, data2=li, op=nl.add, engine=vec)

    n, r0 = Bp, 0  # all the program's rows at once
    # ---- the scores: S[p, b, t] = sc[b0 + r0 + b, p * NT + t] (one contiguous NT run per partition and row)
    if qk is None:
        S_sb = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=S_sb, src=sc.ap(pattern=[[NT, PMAX], [Pl, n], [1, NT]], offset=(b0 + r0) * Pl))
    else:  # issue #21: the scores in the kernel
        S_sb = _scores(qk[0], qk[1], qk[2], B, n, b0 + r0, NT, ones_b)
        if debug:
            nisa.dma_copy(dst=sc_out.ap(pattern=[[NT, PMAX], [Pl, n], [1, NT]], offset=(b0 + r0) * Pl), src=S_sb)
    rrow, vrow = _row_vals(base_r, start, B, n, b0 + r0, cp)

    vb = _bcast(vrow, n, ones_b)  # [128, n] vlim on every partition
    vis = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=vis, data1=g0.expand_dim(1).broadcast(1, n), data2=vb.expand_dim(2).broadcast(2, NT),
                       op=nl.less, engine=vec)
    cv = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)  # visible pools per partition (<= NT: exact)
    nisa.tensor_reduce(dst=cv, op=nl.add, data=vis, axis=2)
    pn = _psum_count(ones_b, cv, (PMAX, n))  # nloc on every partition
    small = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # nloc <= 512: keep every visible pool
    nisa.tensor_scalar(dst=small, data=pn, op0=nl.less_equal, operand0=float(TOPK), engine=vec)

    lim = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # +inf visible, -inf not
    nisa.tensor_scalar(dst=lim, data=vis, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vals = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # min(S + 0.0, lim): -0.0 -> +0.0, -inf hidden
    nisa.scalar_tensor_tensor(dst=vals, data=S_sb, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=lim)
    L = _kth(vals, n, NT, ones_b, 1 if n * NT >= RADIX_ELEMS else 2)
    kb = L.view(f32).expand_dim(2).broadcast(2, NT)

    gt = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
    eq = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
    seg = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # 0 at each row's first column: the scan restarts
    nisa.memset(dst=seg, value=1.0, engine=pool)
    nisa.memset(dst=seg[:, :, 0:1], value=0.0, engine=pool)
    eqs = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # inclusive count of ties along t
    nisa.tensor_tensor_scan(dst=eqs.reshape((PMAX, n * NT)), data0=seg.reshape((PMAX, n * NT)),
                            data1=eq.reshape((PMAX, n * NT)), initial=0.0, op0=nl.multiply, op1=nl.add)
    cnts = nl.ndarray((PMAX, 2, n), dtype=bf16, buffer=nl.sbuf)  # [#gt | #eq] per partition (<= NT)
    nisa.tensor_reduce(dst=cnts[:, 0, :], op=nl.add, data=gt, axis=2)
    nisa.tensor_copy(dst=cnts[:, 1, :], src=eqs[:, :, NT - 1], engine=vec)
    pgt = _psum_count(ones_b, cnts[:, 0, :], (PMAX, n))  # #(s > kth) on every partition
    pe = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)  # ties on the partitions before p
    nisa.nc_matmul(dst=pe, stationary=ustrict, moving=cnts[:, 1, :], accumulate=False)
    need = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
    nisa.tensor_scalar(dst=need, data=pgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    rank = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rank, data1=eqs, data2=pe.expand_dim(2).broadcast(2, NT), op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=need.expand_dim(2).broadcast(2, NT), op=nl.less_equal,
                       engine=vec)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=eq, op=nl.multiply, engine=vec)
    pick = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pick, data1=gt, data2=rank, op=nl.add, engine=vec)
    dv = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # final = pick + small * (vis - pick)
    nisa.tensor_tensor(dst=dv, data1=vis, data2=pick, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=dv, data1=dv, data2=small.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
    final = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=final, data1=pick, data2=dv, op=nl.add, engine=vec)
    if debug:
        nisa.dma_copy(dst=pick_out.ap(pattern=[[NT, PMAX], [Pl, n], [1, NT]], offset=(b0 + r0) * Pl), src=final)
    cd = None
    if cand:  # issue #21: the scores' exact bf16 split (the candidates' one-hot gather) and the rank on every partition
        parts = [nl.ndarray((PMAX, n, NT), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(parts, S_sb, nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf))
        cd = dict(parts=parts, rb=_bcast(rrow, n, ones_b), out=cand_out, cp=cp)
    _compact_mm(final, seg, CUM, kio, kk, ones_b, ustrict, sel_out, b0 + r0, r0, n, NT, KT, cand=cd)
    outs = (sel_out,) + ((cand_out,) if cand else ()) + ((sc_out,) if debug and qk is not None else ()) + (
        (pick_out,) if debug else ())
    return outs[0] if len(outs) == 1 else outs


def cp_merge_select_tkg(g, base_r, cp, debug=0):
    """See the module docstring. g: the flat all-gather [cp * B * 2 * 512] fp32; base_r [B] int32. debug=1 also
    returns keep_all [B, cp * 512] fp32 (0 / 1, rank-major as `dsa.cp_merge_select`'s)."""
    B = base_r.shape[0]
    nprog, pid, Bp = _programs(B)
    kernel_assert(tuple(g.shape) == (cp * B * 2 * TOPK,),
                  f"g must be the flat [cp * B * 2 * {TOPK}] all-gather, got {tuple(g.shape)} (B={B}, cp={cp})")
    kernel_assert(1 < cp <= 16 and cp & (cp - 1) == 0, f"cp must be a power of two in (1, 16], got {cp}")
    b0 = pid * Bp
    U = TOPK // PMAX  # candidates of one rank per partition (4)
    NT = cp * U
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd

    keep_out = nl.ndarray((B, TOPK), dtype=f32, buffer=nl.shared_hbm)
    if debug:
        all_out = nl.ndarray((B, cp * TOPK), dtype=f32, buffer=nl.shared_hbm)

    # ---- candidates: X[p, b, r, u] = g[r, b0 + b, which, 4 p + u]
    def load(which):
        t = nl.ndarray((PMAX, Bp, cp, U), dtype=f32, buffer=nl.sbuf)
        for b in range(Bp):
            nisa.dma_copy(dst=t[:, b, :, :],
                          src=g.ap(pattern=[[U, PMAX], [B * 2 * TOPK, cp], [1, U]],
                                   offset=((b0 + b) * 2 + which) * TOPK))
        return t

    cs = load(0)
    cj = load(1)
    rrow, _ = _row_vals(base_r, None, B, Bp, b0, cp)
    ones_b = _consts()
    rb = _bcast(rrow, Bp, ones_b)  # [128, Bp] rank on every partition
    csf = cs.reshape((PMAX, Bp, NT))
    cjf = cj.reshape((PMAX, Bp, NT))

    # validity from the index, never from the score: in a compiled graph `cp_decode`'s float("-inf") filler of the
    # empty cs slots reaches the kernel as -FLT_MAX (j15), which `cs > -inf` counted as valid (keep = 0 everywhere
    # whenever a row had < 512 valid candidates, i.e. every context below ~2k tokens)
    valid = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # cj < 2^24 (dsa._CP_BIG: an invalid candidate)
    nisa.tensor_scalar(dst=valid, data=cjf, op0=nl.less, operand0=CP_BIG, engine=vec)
    cvl = nl.ndarray((PMAX, Bp), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cvl, op=nl.add, data=valid, axis=2)
    pn = _psum_count(ones_b, cvl, (PMAX, Bp))
    small = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # nval <= 512: keep every valid candidate
    nisa.tensor_scalar(dst=small, data=pn, op0=nl.less_equal, operand0=float(TOPK), engine=vec)
    limm = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # +inf valid, -inf not (the local kernel's lim)
    nisa.tensor_scalar(dst=limm, data=valid, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vals = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # min(cs + 0.0, lim): -0.0 -> +0.0, invalid -> -inf
    nisa.scalar_tensor_tensor(dst=vals, data=csf, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=limm)
    L = _kth(vals, Bp, NT, ones_b, radix_bits(Bp))
    kb = L.view(f32).expand_dim(2).broadcast(2, NT)
    gt = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
    eq = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=eq, data1=eq, data2=valid, op=nl.multiply, engine=vec)
    cg = nl.ndarray((PMAX, Bp), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cg, op=nl.add, data=gt, axis=2)
    pgt = _psum_count(ones_b, cg, (PMAX, Bp))
    need = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
    nisa.tensor_scalar(dst=need, data=pgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)

    # ---- lo = the largest value with #(ties of index < lo) < need (`cp_merge_select`'s binary lifting), IDX_RADIX
    # bits per pass: thresholds lo + c 2^sh, digit = #(thresholds with count < need) (counts rise with c)
    lo = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=lo, value=0.0, engine=pool)
    hi = IDX_BITS
    while hi > 0:
        m = min(IDX_RADIX, hi)
        sh = hi - m
        T = (1 << m) - 1
        cm = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)  # c 2^sh, c = 1 .. T (iota steps must fit int16)
        nisa.iota(dst=cm, pattern=[[1, T]], offset=1, channel_multiplier=0)
        nisa.tensor_scalar(dst=cm, data=cm, op0=nl.multiply, operand0=float(1 << sh), engine=vec)
        thr = nl.ndarray((PMAX, Bp, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=thr, data1=lo.expand_dim(2).broadcast(2, T), data2=cm.expand_dim(1).broadcast(1, Bp),
                           op=nl.add, engine=vec)
        lt = nl.ndarray((PMAX, Bp, T, NT), dtype=bf16, buffer=nl.sbuf)  # idx < thr
        nisa.tensor_tensor(dst=lt, data1=cjf.expand_dim(2).broadcast(2, T), data2=thr.expand_dim(3).broadcast(3, NT),
                           op=nl.less, engine=vec)
        nisa.tensor_tensor(dst=lt, data1=lt, data2=eq.expand_dim(2).broadcast(2, T), op=nl.multiply, engine=vec)
        cnt = nl.ndarray((PMAX, Bp, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=lt, axis=3)
        pc = _psum_count(ones_b, cnt, (PMAX, Bp, T))
        ok = nl.ndarray((PMAX, Bp, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ok, data1=pc, data2=need.expand_dim(2).broadcast(2, T), op=nl.less, engine=vec)
        dig = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dig, op=nl.add, data=ok, axis=2)
        nisa.scalar_tensor_tensor(dst=lo, data=dig, op0=nl.multiply, operand0=float(1 << sh), op1=nl.add, operand1=lo)
        hi = sh

    tie = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # eq & idx <= lo
    nisa.tensor_tensor(dst=tie, data1=cjf, data2=lo.expand_dim(2).broadcast(2, NT), op=nl.less_equal, engine=vec)
    nisa.tensor_tensor(dst=tie, data1=tie, data2=eq, op=nl.multiply, engine=vec)
    top = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # gt | tie (disjoint)
    nisa.tensor_tensor(dst=top, data1=gt, data2=tie, op=nl.add, engine=vec)
    dv = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # valid & (top | small) = top + small (valid - top)
    nisa.tensor_tensor(dst=dv, data1=valid, data2=top, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=dv, data1=dv, data2=small.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
    kall = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kall, data1=top, data2=dv, op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=kall, data1=kall, data2=valid, op=nl.multiply, engine=vec)
    k4 = kall.reshape((PMAX, Bp, cp, U))
    if debug:
        for b in range(Bp):
            nisa.dma_copy(dst=all_out.ap(pattern=[[U, PMAX], [TOPK, cp], [1, U]], offset=(b0 + b) * cp * TOPK),
                          src=k4[:, b, :, :])

    # ---- this rank's slice: sum_r [r == rank] keep[:, b, r, :]
    mine = nl.ndarray((PMAX, Bp, U), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mine, value=0.0, engine=pool)
    oh = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    term = nl.ndarray((PMAX, Bp, U), dtype=f32, buffer=nl.sbuf)
    for r in range(cp):
        nisa.tensor_scalar(dst=oh, data=rb, op0=nl.equal, operand0=float(r), engine=vec)
        nisa.tensor_tensor(dst=term, data1=k4[:, :, r, :], data2=oh.expand_dim(2).broadcast(2, U), op=nl.multiply,
                           engine=vec)
        nisa.tensor_tensor(dst=mine, data1=mine, data2=term, op=nl.add, engine=vec)
    nisa.dma_copy(dst=keep_out.ap(pattern=[[U, PMAX], [TOPK, Bp], [1, U]], offset=b0 * TOPK), src=mine)
    if debug:
        return keep_out, all_out
    return keep_out
