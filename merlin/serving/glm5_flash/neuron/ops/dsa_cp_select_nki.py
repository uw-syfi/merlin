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
  a sign pass then RADIX_BITS-bit radix passes over the fp32 order key with free-axis counts and ones-matmul partition
  sums, the lowest-index ties at the k-th value by an inclusive scan along the free axis plus a strictly triangular
  ones matmul over partitions; rows with <= 512 visible pools keep every visible pool. Compaction: the row's pick mask
  goes to column 16 r of a [128, NT, 128] bf16 tile, NT bf16 TensorE transposes put it on partition 16 r in pool
  order, GpSimd `nonzero_with_count` lists the picked pools in ascending order with -1 padding; the first 512 entries
  of partition 16 r are row r's sel (int32, no conversion).

  Past CHUNK_MAX pools (issue #15: up to Pl 32768, the 1,048,576 bucket at cp 8) the [128, Pl] nonzero_with_count
  tiles do not fit the state buffer: the row splits into nch pool-order chunks of Pc pools along the free axis (pool
  l = c Pc + p NTc + t, `compaction_chunks`; nch = 1 is the layout above), the tie rank adds the earlier chunks' tie
  counts, each chunk is compacted on its own (ids offset by c Pc, <= 512 per chunk since a row picks <= 512), and the
  chunk lists are merged by a second nonzero_with_count over their valid entries plus a per-partition `nc_n_gather`.
  The radix passes there count with fused compare + count instructions (`_kth` fused, 1-bit passes).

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

from .dsa_front_nki import GPS, INF, NZ_ROWS, PMAX, TOPK, TR_BF16, _split3, radix_bits, radix_passes

CP_BIG = float(1 << 24)  # an invalid candidate's global index (`dsa._CP_BIG`; above every pool index, exact)

NT_MAX = 256  # local pools per partition: Pl <= 32768 (the 1,048,576 bucket at cp 8, 524,288 at cp 16)
CHUNK_MAX = 12288  # pools per compaction chunk: the [128, Pc] fp32 + [128, Pc + 1] int32 nonzero_with_count tiles
#   (96 KiB per partition at 12288); Pl <= CHUNK_MAX compacts in one chunk (the pre-chunking instruction stream)
BMAX = 8  # rows per program (one nonzero_with_count round)

IDX_BITS = 20  # global pool indices < 2^20 (`dsa.cp_merge_select`: contexts up to 4M tokens; 2^24 = no candidate)
IDX_RADIX = 3  # index bits per tie pass in the merge


def fused_kth_bits(Bp: int, NT: int) -> int:
    """Radix bits per pass of the fused `_kth` (perf-sim, trn2: 1-bit passes win once a pass's Bp NT compare columns
    outweigh the per-pass fixed cost; 2 bits below)."""
    return 1 if Bp * NT >= 1024 else 2


def compaction_chunks(Pl: int) -> int:
    """Pool-order compaction chunks of a Pl-pool row: the fewest of 1, 2, 4 (each divides NT = Pl / 128 = 4 n_loc)
    with Pl / n <= CHUNK_MAX."""
    return next(n for n in (1, 2, 4) if Pl // n <= CHUNK_MAX)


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


def _kth(vals, Bp, NT, ones_b, bits, fused=False):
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
        if fused:  # one compare + count instruction per (row, threshold): the threshold is a per-partition operand
            thf = thr.view(f32)
            for b in range(Bp):
                for j in range(T):
                    junk = nl.ndarray((PMAX, NT), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_scalar_reduce(dst=junk, data=vals[:, b, :], op0=nl.greater_equal,
                                              operand0=thf[:, b, j:j + 1], reduce_op=nl.add,
                                              reduce_res=cnt[:, b, j:j + 1])
        else:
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


def cp_local_select_tkg(sc, base_r, start, cp, debug=0):
    """See the module docstring. debug=1 also returns the pick mask [B, Pl] fp32 (0 / 1)."""
    B, Pl = sc.shape
    nprog, pid, Bp = _programs(B)
    kernel_assert(tuple(base_r.shape) == (B,) and tuple(start.shape) == (B,),
                  f"base_r / start must be [B], got {tuple(base_r.shape)}, {tuple(start.shape)}")
    kernel_assert(Pl % TOPK == 0 and TOPK < Pl <= PMAX * NT_MAX,
                  f"cp_local_select_tkg needs Pl a multiple of {TOPK} in ({TOPK}, {PMAX * NT_MAX}], got {Pl}")
    kernel_assert(cp > 1 and cp & (cp - 1) == 0, f"cp must be a power of two > 1, got {cp}")
    b0 = pid * Bp
    NT = Pl // PMAX
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, pool, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd, nisa.engine.tensor

    sel_out = nl.ndarray((B, TOPK), dtype=i32, buffer=nl.shared_hbm)
    if debug:
        pick_out = nl.ndarray((B, Pl), dtype=f32, buffer=nl.shared_hbm)

    # ---- the scores: S[p, b, c, t] = sc[b0 + b, c * Pc + p * NTc + t] (pool-order chunks c of Pc = 128 NTc pools
    # along the free axis; one contiguous NTc run per partition, row and chunk; nch = 1: the plain [p, t] layout)
    nch = compaction_chunks(Pl)
    Pc, NTc = Pl // nch, NT // nch
    S_sb = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=S_sb.reshape((PMAX, Bp, nch, NTc)),
                  src=sc.ap(pattern=[[NTc, PMAX], [Pl, Bp], [Pc, nch], [1, NTc]], offset=b0 * Pl))
    _, vrow = _row_vals(base_r, start, B, Bp, b0, cp)

    ones_b = _consts()
    ustrict = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # [p', p] = 1 iff p' < p: exclusive prefix
    nisa.affine_select(dst=ustrict, pattern=[[1, PMAX]], channel_multiplier=-1, on_true_tile=ones_b,
                       on_false_value=0.0, cmp_op=nl.greater, offset=0)
    mw = nl.ndarray((PMAX, NT, PMAX), dtype=bf16, buffer=nl.sbuf)  # row r's mask in column 16 r (zero elsewhere)
    nisa.memset(dst=mw, value=0.0, engine=pool)
    nz = nl.ndarray((PMAX, Pc + 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=nz, value=0, engine=pool)

    # g0(l) = l + (l >> 9) * (cp - 1) * 512, l = c * Pc + p * NTc + t (exact: < 2^24)
    li = nl.ndarray((PMAX, NT), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=li.reshape((PMAX, nch, NTc)), pattern=[[Pc, nch], [1, NTc]], offset=0, channel_multiplier=NTc)
    pg = nl.ndarray((PMAX, NT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg, data=li, op0=nl.right_shift, operand0=9, engine=vec)
    g0 = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g0, data=pg, op0=nl.multiply, operand0=float((cp - 1) * TOPK), engine=vec)
    nisa.tensor_tensor(dst=g0, data1=g0, data2=li, op=nl.add, engine=vec)

    vb = _bcast(vrow, Bp, ones_b)  # [128, Bp] vlim on every partition
    vis = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=vis, data1=g0.expand_dim(1).broadcast(1, Bp), data2=vb.expand_dim(2).broadcast(2, NT),
                       op=nl.less, engine=vec)
    cv = nl.ndarray((PMAX, Bp), dtype=bf16, buffer=nl.sbuf)  # visible pools per partition (<= NT: exact)
    nisa.tensor_reduce(dst=cv, op=nl.add, data=vis, axis=2)
    pn = _psum_count(ones_b, cv, (PMAX, Bp))  # nloc on every partition
    small = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # nloc <= 512: keep every visible pool
    nisa.tensor_scalar(dst=small, data=pn, op0=nl.less_equal, operand0=float(TOPK), engine=vec)

    lim = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # +inf visible, -inf not
    nisa.tensor_scalar(dst=lim, data=vis, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vals = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # min(S + 0.0, lim): -0.0 -> +0.0, -inf hidden
    nisa.scalar_tensor_tensor(dst=vals, data=S_sb, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=lim)
    fused = nch > 1  # the chunked range: fused compare + count passes (device, B 8 / 16 x 32768: -17% / -15%;
    #   at Pl <= 12288 they measured -3% .. +4%, so that path keeps its instruction stream)
    L = _kth(vals, Bp, NT, ones_b, fused_kth_bits(Bp, NT) if fused else radix_bits(Bp), fused=fused)
    kb = L.view(f32).expand_dim(2).broadcast(2, NT)

    gt = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
    eq = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
    seg = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # 0 at each (row, chunk)'s first column: the scan
    nisa.memset(dst=seg, value=1.0, engine=pool)  # restarts
    nisa.memset(dst=seg.reshape((PMAX, Bp, nch, NTc))[:, :, :, 0:1], value=0.0, engine=pool)
    eqs = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # inclusive count of ties along t (per chunk)
    nisa.tensor_tensor_scan(dst=eqs.reshape((PMAX, Bp * NT)), data0=seg.reshape((PMAX, Bp * NT)),
                            data1=eq.reshape((PMAX, Bp * NT)), initial=0.0, op0=nl.multiply, op1=nl.add)
    cnts = nl.ndarray((PMAX, 1 + nch, Bp), dtype=bf16, buffer=nl.sbuf)  # [#gt | #eq of chunk c] per partition (<= NT)
    nisa.tensor_reduce(dst=cnts[:, 0, :], op=nl.add, data=gt, axis=2)
    nisa.tensor_copy(dst=cnts[:, 1:1 + nch, :].permute((0, 2, 1)),
                     src=eqs.reshape((PMAX, Bp, nch, NTc))[:, :, :, NTc - 1], engine=vec)
    pgt = _psum_count(ones_b, cnts[:, 0, :], (PMAX, Bp))  # #(s > kth) on every partition
    # ties before (p, c): chunk c's ties on the partitions before p, plus every tie of the chunks before c
    pe = nl.ndarray((PMAX, nch, Bp), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pe, stationary=ustrict, moving=cnts[:, 1:1 + nch, :], accumulate=False)
    for c in range(1, nch):
        for c2 in range(c):
            nisa.nc_matmul(dst=pe[:, c, :], stationary=ones_b, moving=cnts[:, 1 + c2, :], accumulate=True)
    need = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
    nisa.tensor_scalar(dst=need, data=pgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    rank = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rank.reshape((PMAX, Bp, nch, NTc)), data1=eqs.reshape((PMAX, Bp, nch, NTc)),
                       data2=pe.permute((0, 2, 1)).expand_dim(3).broadcast(3, NTc), op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=need.expand_dim(2).broadcast(2, NT), op=nl.less_equal, engine=vec)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=eq, op=nl.multiply, engine=vec)
    pick = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pick, data1=gt, data2=rank, op=nl.add, engine=vec)
    dv = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # final = pick + small * (vis - pick)
    nisa.tensor_tensor(dst=dv, data1=vis, data2=pick, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=dv, data1=dv, data2=small.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
    final = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=final, data1=pick, data2=dv, op=nl.add, engine=vec)
    if debug:
        nisa.dma_copy(dst=pick_out.ap(pattern=[[NTc, PMAX], [Pl, Bp], [Pc, nch], [1, NTc]], offset=b0 * Pl),
                      src=final.reshape((PMAX, Bp, nch, NTc)))

    # ---- compaction (one round: Bp <= 8 rows on partitions 0, 16, ..., 16 (Bp - 1))
    nisa.tensor_copy(dst=mw.reshape((PMAX, NT, NZ_ROWS, GPS))[:, :, 0:Bp, 0].permute((0, 2, 1)), src=final,
                     engine=vec)
    # chunk c (free columns [c NTc, (c + 1) NTc), pools [c Pc, (c + 1) Pc)): its transposes put its pools on partition
    # 16 r in pool order, nonzero_with_count lists them (ids offset by c Pc). A row picks <= 512 pools in all, so
    # each chunk's first 512 entries hold its whole list.
    if nch > 1:
        W = nch * TOPK
        cat = nl.ndarray((PMAX, W + 1), dtype=i32, buffer=nl.sbuf)  # the chunk lists back to back, -1 at W
        nisa.memset(dst=cat, value=-1, engine=pool)
    for c in range(nch):
        nz_in = nl.ndarray((PMAX, Pc), dtype=f32, buffer=nl.sbuf)  # [16 r, p * NTc + t]
        nz_v = nz_in.reshape((PMAX, PMAX, NTc))
        for t0 in range(0, NTc, TR_BF16):
            n = min(TR_BF16, NTc - t0)
            pm = nl.ndarray((PMAX, TR_BF16, PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(n):
                nisa.nc_transpose(dst=pm[:, k, :], data=mw[:, c * NTc + t0 + k, :], engine=tens)
            nisa.tensor_copy(dst=nz_v[:, :, t0:t0 + n].permute((0, 2, 1)), src=pm[:, 0:n, :],
                             engine=vec if (t0 // TR_BF16) % 2 == 0 else act)
        nisa.nonzero_with_count(dst=nz, src=nz_in, index_offset=c * Pc, padding_val=-1)
        if nch > 1:
            nisa.tensor_copy(dst=cat[:, c * TOPK:(c + 1) * TOPK], src=nz[:, 0:TOPK], engine=vec)
    out = nz
    if nch > 1:
        # merge: the valid (>= 0) entries of cat, in order, are the row's picks ascending (chunks ascend, each list
        # ascends). Their positions by a second nonzero_with_count (padding -> W, the -1 sentinel), the values by a
        # per-partition gather. Partitions other than 16 r gather position 0 (pos is zeroed; their rows are unused).
        valid = nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=cat[:, 0:W], op0=nl.greater_equal, operand0=0.0, engine=vec)
        pos = nl.ndarray((PMAX, W + 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=pos, value=0, engine=pool)
        nisa.nonzero_with_count(dst=pos, src=valid, index_offset=0, padding_val=W)
        out = nl.ndarray((PMAX, TOPK), dtype=i32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=out, data=cat, indices=pos[:, 0:TOPK].view(nl.uint32))
    for r in range(Bp):
        nisa.dma_copy(dst=sel_out.ap(pattern=[[TOPK, 1], [1, TOPK]], offset=(b0 + r) * TOPK),
                      src=out[GPS * r:GPS * r + 1, 0:TOPK])
    if debug:
        return sel_out, pick_out
    return sel_out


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
