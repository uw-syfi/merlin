"""The sharded QSA prefill front's indexer scores and exact selection as four NKI kernels (plan 20; qsa.md "Fused
prefill front selection"). Plain functions: the caller applies `nki.jit` and launches each on the LNC2 grid (`[2]`).
K_S (`qsa_front_scores`, at the end) computes `qsa.indexer_scores` with fp32 dots by construction; K_A, K_B and K_C
give `qsa_sharded.select_split`'s group bias from those scores (masked values, local top-512, "kv" all-gather,
counting threshold, quota, TP exchange, `group_bias_nki`) bit for bit; `qsa_sharded.select_fused` wires them. No
[T, NL] fp32 masked tensor exists: K_A and K_C build the masked values from the scores in SBUF.

Masked value (`qsa_sharded._masked_values`' fp32 bits): x = (s - gid * 1e-30) + b, b = -0.0 for a visible group,
else -1e30 ((s - tie) + -1e30 rounds to -1e30 for |s| < 3.8e22; + -0.0 keeps every value, -0.0 included); local
group lg of shard s has gid(lg) = lg + 3 (lg & -8) + 8 s (exact in fp32) and is visible iff lg < nvl, the row's
visible local groups (gid < (p + 1) // 4 is a prefix in local order).

K_A `qsa_front_local512(scores, aux, rowoff)` -> cand [2, T / 2, 512] fp32: the rank's exact local top-512 of the
    rows R_h = [h T/2, (h + 1) T/2) of its scores [T, NL] fp32 (rowoff [1, 1] int32 = h T/2, a runtime value),
    values ([0]) and gids ([1]) in the same order (unspecified). aux [T, 4] fp32 per row: (nvl, 8 s, -, -). Per
    program (T / 4 rows), per 128-row tile, one row per partition (layout B):
    1. the masked values in SBUF;
    2. the 512-th largest t: round 9's `qsa_select_mask` radix (a sign pass and 31 binary passes over the fp32
       image, one fused compare-and-count per tile and pass; counts exact in fp32), the tiles of a batch (G x NL <=
       8,192 values) sharing each pass's bookkeeping (glmflash `_select_final`);
    3. the stable mask: x > t, plus the first 512 - #(x > t) ties x == t in local order (running tie count per
       2,048-column chunk, the earlier chunks' ties carried): exactly 512 ones, the set a stable descending sort
       keeps (ties to the lowest gids); bf16 to a per-program private HBM scratch;
    4. compaction (plan 6, `qsa_decode_select_nki._radix`): the mask read back in layout A (row r on partitions
       16 r'..16 r' + 15 of an 8-row tile, NL / 16 columns each), GpSimd `nisa.topk` over each 16-partition snake
       (exactly 512 ones: the top-512 is the ones), snake slot -> column by bit ops; ids via a second scratch back
       to layout B;
    5. values: in-partition GpSimd `nc_n_gather`s of x at the row's 512 ids, one per 2,048-column chunk, masked to
       each id's chunk and OR-ed (bit copies); gids by int32 math.
K_B `qsa_front_count(cand_all, qoff)` -> stats [T / 8, 8] fp32: `count_threshold` and the quotas of this rank's
    quarter of R_h only (rows [qoff, qoff + T / 8) of R_h, qoff [1, 1] int32 = s T / 8 at runtime; before, the 4
    ranks of a KV head counted all T / 2 rows identically). cand_all [4 T, 512] fp32: the "kv" all-gather of the
    4 ranks' cand (shard s' values at rows [s' T, s' T + T / 2), its gids after them). One row per partition, the
    2,048 candidates on the free axis: -0.0 -> +0.0; thr = max(512-th largest, -1e30) (the radix); on = thr > -1e30;
    need = 512 - #(cv > thr); tg = gid for a candidate == thr when on, else 2^17; G* = the largest g < 2^16 with
    #(tg < g) < need (16 bisection passes); quota_s' = #(tg <= G*) over shard s''s 512 candidates. Row: (thr, on,
    G*, quota_0 .. quota_3, 0): `count_threshold`'s thr / on and `select_count`'s quota bit for bit (G* equals
    `count_threshold`'s when on; when not on every quota is 0 and G* is unused).
K_C `qsa_front_bias(scores, stats)` -> gb [T, NL] bf16: plan 9's `qsa_group_bias` chunk body (eq, running tie count,
    kt, ngk, ne on the open column, gb; the quota carried across chunks) on the masked values built in SBUF. stats
    [T, 8] fp32 per row: (thr, on, quota, og, nvl, 8 s, -, -). Chunk-outer: each chunk's tie term is computed once
    for the program's row tiles. gb runs on VectorE (plan 9 had it on GpSimd).

Every count, column index and gid is an exact fp32 integer below 2^24 and every compare an exact fp32 compare, so the
selected set is the reference's; ties never depend on an unspecified order. Device rules kept (qsa.md "Sharded QSA
decode kernels"): bit ops write their source's dtype (int32; `.view(uint32)` where an instruction needs uint32); no
compare against a per-row operand on Pool (j50); the runtime row offsets use the scalar-offset HWDGE form of glmflash
`dsa_front_nki` / ergo `moe_ffn_nki`.
"""

import math

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
PPR = 16  # partitions per row in layout A (one 16-partition snake)
RT8 = PMAX // PPR  # rows per layout-A tile
TOPK = 512  # qsa_sharded.K_SEL
KC = TOPK // PPR  # ids per partition of a layout-A tile
CH = 2048  # columns per chunk (8 KiB fp32 per partition)
NEG = -1.0e30  # qsa._NEG
TIE_EPS = 1.0e-30  # qsa._TIE_EPS
BIG = 2.0 ** 22  # qsa_sharded.GROUP_BIAS
GID_BIG = 2.0 ** 17  # qsa_sharded._GID_BIG
GID_BITS = 16  # G* bisection width (gids < C / 4 <= 65,536)
NCAND = 4 * TOPK  # candidates per row after the "kv" all-gather
BATCH_ELEMS = 8192  # radix batch: tiles whose passes share the bookkeeping (G x NL <= this, G >= 1)


def _queues():
    return (nisa.engine.sync, nisa.engine.scalar)


def _row_offset(rowoff):
    """[1, 1] int32 HBM -> a [1, 1] int32 SBUF tile usable as a DMA scalar_offset (glmflash dsa_front_nki's form)."""
    ro = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ro, src=rowoff[0:1, 0:1])
    ob = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ob, src=ro)
    return ob


def _gid_base(P, CW):
    """-> ([P, CW] fp32 j + 3 (j & -8), [P, CW] fp32 j) for the chunk-local column j, both exact: gid(c CW + j) =
    that + 8 s + 4 c CW (CW is a multiple of 8)."""
    i32, f32 = nl.int32, nl.float32
    vec = nisa.engine.vector
    ji = nl.ndarray((P, CW), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ji, pattern=[[1, CW]], offset=0, channel_multiplier=0)
    jm = nl.ndarray((P, CW), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=jm, data=ji, op0=nl.bitwise_and, operand0=-8, engine=vec)
    jf = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jf, src=ji, engine=vec)
    jmf = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=jmf, src=jm, engine=vec)
    gb = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gb, data=jmf, op0=nl.multiply, operand0=3.0, op1=nl.add, operand1=jf)
    return gb, jf


def _tie(gid0, s8, c, CW):
    """[P, CW] fp32 gid * 1e-30 of chunk c's columns (the exact integer gid, one rounding, as torch)."""
    P = gid0.shape[0]
    g = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g, data=gid0, op0=nl.add, operand0=s8, op1=nl.add, operand1=float(4 * c * CW),
                       engine=nisa.engine.vector)
    tie = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tie, data=g, op0=nl.multiply, operand0=TIE_EPS, engine=nisa.engine.vector)
    return tie


def _mask_values(x, tie, jf, nvl, c, CW):
    """In place: x [P, CW] fp32 scores of chunk c -> the masked values (module docstring). tie: `_tie` of the chunk;
    jf [P, CW]: chunk-local column; nvl [P, 1]: the row's visible local groups."""
    f32 = nl.float32
    vec = nisa.engine.vector
    P = x.shape[0]
    nisa.tensor_tensor(dst=x, data1=x, data2=tie, op=nl.subtract, engine=vec)
    nvc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # nvl - c CW: the chunk's first invisible column
    nisa.tensor_scalar(dst=nvc, data=nvl, op0=nl.subtract, operand0=float(c * CW), engine=vec)
    bias = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)  # -0.0 visible (0 * -1e30), -1e30 not
    nisa.tensor_scalar(dst=bias, data=jf, op0=nl.greater_equal, operand0=nvc, op1=nl.multiply, operand1=NEG,
                       engine=vec)
    nisa.tensor_tensor(dst=x, data1=x, data2=bias, op=nl.add, engine=vec)


def _kth_image(vals, junk, k=TOPK):
    """Round 9's radix (`qsa_select_nki.qsa_select_mask`) over the tiles `vals` (each [P, N] fp32, one row per
    partition) -> L [P, G] int32, the fp32 image of each row's k-th largest value (the largest t with #(v >= t) >=
    k; a zero comes out as +0.0). junk [P, N]: the compares' discarded elementwise output."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    G = len(vals)
    P = vals[0].shape[0]
    cnt = nl.ndarray((P, G), dtype=f32, buffer=nl.sbuf)
    for g in range(G):
        nisa.tensor_scalar_reduce(dst=junk, data=vals[g], op0=nl.greater_equal, operand0=0.0, reduce_op=nl.add,
                                  reduce_res=cnt[:, g:g + 1])
    L = nl.ndarray((P, G), dtype=i32, buffer=nl.sbuf)  # image of +0.0 (#(v >= 0) >= k), else -1 (negative branch)
    nisa.tensor_scalar(dst=L, data=cnt, op0=nl.greater_equal, operand0=float(k), op1=nl.subtract, operand1=1.0,
                       engine=vec)
    for sh in range(30, -1, -1):
        thr = nl.ndarray((P, G), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=thr, data=L, op0=nl.bitwise_xor, operand0=1 << sh, engine=vec)
        thf = thr.view(f32)
        c = nl.ndarray((P, G), dtype=f32, buffer=nl.sbuf)
        for g in range(G):
            nisa.tensor_scalar_reduce(dst=junk, data=vals[g], op0=nl.greater_equal, operand0=thf[:, g:g + 1],
                                      reduce_op=nl.add, reduce_res=c[:, g:g + 1])
        dig = nl.ndarray((P, G), dtype=i32, buffer=nl.sbuf)  # 2^sh where the probe passed (bit sh of L cleared)
        nisa.tensor_scalar(dst=dig, data=c, op0=nl.greater_equal, operand0=float(k), op1=nl.multiply,
                           operand1=float(1 << sh), engine=vec)
        nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
    return L


def _gather_values(x, idb, CW, nch):
    """[P, 512] fp32 x[p, idb[p, j]], bit copies: one in-partition GpSimd `nc_n_gather` per CW-column chunk of x
    (the decode kernels' gathers read <= 2,048 elements per partition), each id's own chunk kept by an all-ones /
    zero int32 mask (plan 6 `_values`' bit masking) and the chunks OR-ed."""
    i32, u32, f32 = nl.int32, nl.uint32, nl.float32
    vec = nisa.engine.vector
    P = x.shape[0]
    if nch == 1:
        vals = nl.ndarray((P, TOPK), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=vals, data=x, indices=idb.view(u32))
        return vals
    lo = nl.ndarray((P, TOPK), dtype=i32, buffer=nl.sbuf)  # column within the id's chunk
    nisa.tensor_scalar(dst=lo, data=idb, op0=nl.bitwise_and, operand0=CW - 1, engine=vec)
    ch = nl.ndarray((P, TOPK), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ch, data=idb, op0=nl.right_shift, operand0=CW.bit_length() - 1, engine=vec)
    chf = nl.ndarray((P, TOPK), dtype=f32, buffer=nl.sbuf)  # the id's chunk (exact)
    nisa.tensor_copy(dst=chf, src=ch, engine=vec)
    acc = nl.ndarray((P, TOPK), dtype=i32, buffer=nl.sbuf)
    for c in range(nch):
        g = nl.ndarray((P, TOPK), dtype=f32, buffer=nl.sbuf)
        nisa.nc_n_gather(dst=g, data=x[:, c * CW:(c + 1) * CW], indices=lo.view(u32))
        m = nl.ndarray((P, TOPK), dtype=i32, buffer=nl.sbuf)  # -1 (all bits) for the ids of chunk c, else 0
        nisa.tensor_scalar(dst=m, data=chf, op0=nl.equal, operand0=float(c), op1=nl.multiply, operand1=-1.0,
                           engine=vec)
        if c == 0:
            nisa.tensor_tensor(dst=acc, data1=g.view(i32), data2=m, op=nl.bitwise_and, engine=vec)
        else:
            gm = nl.ndarray((P, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gm, data1=g.view(i32), data2=m, op=nl.bitwise_and, engine=vec)
            nisa.tensor_tensor(dst=acc, data1=acc, data2=gm, op=nl.bitwise_or, engine=vec)
    return acc.view(f32)


def qsa_front_local512(scores, aux, rowoff):
    T, NL = scores.shape
    Th = T // 2
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(T % (2 * RT8 * nprog) == 0 and tuple(aux.shape) == (T, 4) and tuple(rowoff.shape) == (1, 1),
                  f"qsa_front_local512: scores {tuple(scores.shape)}, aux {tuple(aux.shape)}, rowoff "
                  f"{tuple(rowoff.shape)}")
    n = NL // PPR
    log_n = n.bit_length() - 1
    kernel_assert(NL % PPR == 0 and n == 1 << log_n and NL >= TOPK,
                  f"qsa_front_local512 needs NL / 16 a power of 2 and NL >= 512, got {NL}")
    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    Thp = Th // nprog
    RB = min(PMAX, Thp)
    kernel_assert(Thp % RB == 0, f"rows per program {Thp} must be a multiple of {RB}")
    nbt = Thp // RB
    CW = min(CH, NL)
    nch = NL // CW
    G = max(1, min(nbt, BATCH_ELEMS // NL))
    r0 = pid * Thp  # this program's first row of R_h

    out = nl.ndarray((2, Th, TOPK), dtype=f32, buffer=nl.shared_hbm)
    mask_h = nl.ndarray((Thp, NL), dtype=bf16, buffer=nl.private_hbm)  # per-program scratch, layout B
    ids_h = nl.ndarray((Thp, TOPK), dtype=i32, buffer=nl.private_hbm)
    mask_a = mask_h.reshape((Thp * PPR, n))  # layout A: row r, part c -> row 16 r + c
    ids_a = ids_h.reshape((Thp * PPR, KC))
    ob = _row_offset(rowoff)
    gid0, jf = _gid_base(RB, CW)
    nd = 0

    for b0 in range(0, nbt, G):
        tiles = list(range(b0, min(nbt, b0 + G)))
        xs, aus = [], []
        for b in tiles:
            rb = r0 + b * RB
            au = nl.ndarray((RB, 4), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=au, src=aux.ap(pattern=[[4, RB], [1, 4]], offset=rb * 4, scalar_offset=ob,
                                             indirect_dim=0), engine=q[nd % 2], dge_mode=hw)
            x = nl.ndarray((RB, NL), dtype=f32, buffer=nl.sbuf)
            for c in range(nch):
                nisa.dma_copy(dst=x[:, c * CW:(c + 1) * CW],
                              src=scores.ap(pattern=[[NL, RB], [1, CW]], offset=rb * NL + c * CW, scalar_offset=ob,
                                            indirect_dim=0), engine=q[(nd + 1 + c) % 2], dge_mode=hw)
                tie = _tie(gid0, au[:, 1:2], c, CW)
                _mask_values(x[:, c * CW:(c + 1) * CW], tie, jf, au[:, 0:1], c, CW)
            nd += 1
            xs.append(x)
            aus.append(au)
        junk = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)  # discarded compares, then the tile's x > t
        L = _kth_image(xs, junk)
        tf = L.view(f32)
        for g, b in enumerate(tiles):
            x = xs[g]
            t = tf[:, g:g + 1]
            # ---- the stable mask: x > t, plus the first 512 - #(x > t) ties in local order
            cgt = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=junk, data=x, op0=nl.greater, operand0=t, reduce_op=nl.add,
                                      reduce_res=cgt)
            lim = nl.ndarray((RB, 1), dtype=f32, buffer=nl.sbuf)  # ties still allowed (512 - #above - earlier ties)
            nisa.tensor_scalar(dst=lim, data=cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
            for c in range(nch):
                xc = x[:, c * CW:(c + 1) * CW]
                cum = nl.ndarray((RB, CW), dtype=f32, buffer=nl.sbuf)  # inclusive tie count within the chunk
                nisa.tensor_scalar_cumulative(dst=cum, src=xc, op0=nl.equal, op1=nl.add, imm0=t)
                eq = nl.ndarray((RB, CW), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=eq, data=xc, op0=nl.equal, operand0=t, engine=vec)
                kt = nl.ndarray((RB, CW), dtype=bf16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=kt, data=cum, op0=nl.less_equal, operand0=lim, op1=nl.multiply,
                                          operand1=eq)
                sel = nl.ndarray((RB, CW), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=sel, data1=kt, data2=junk[:, c * CW:(c + 1) * CW], op=nl.add, engine=vec)
                nisa.dma_copy(dst=mask_h.ap(pattern=[[NL, RB], [1, CW]], offset=b * RB * NL + c * CW), src=sel,
                              engine=q[(nd + c) % 2], dge_mode=hw)
                if c + 1 < nch:
                    nisa.tensor_tensor(dst=lim, data1=lim, data2=cum[:, CW - 1:CW], op=nl.subtract, engine=vec)
            # ---- compaction (plan 6): layout A, GpSimd top-k over the 0/1 mask, snake slot -> column id
            for a in range(RB // RT8):
                ra = b * RB + a * RT8  # first row of the 8-row tile (program-local)
                ma = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ma, src=mask_a[ra * PPR:ra * PPR + PMAX, :], engine=q[a % 2], dge_mode=hw)
                tv = nl.ndarray((PMAX, TOPK), dtype=bf16, buffer=nl.sbuf)
                ti = nl.ndarray((PMAX, TOPK), dtype=u32, buffer=nl.sbuf)
                nisa.topk(val_dst=tv, idx_dst=ti, src=ma, n=NL)
                si = ti[:, 0:KC].view(i32)
                hi = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
                lo = nl.ndarray((PMAX, KC), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=hi, data=si, op0=nl.bitwise_and, operand0=PPR - 1, op1=nl.left_shift,
                                   operand1=log_n, engine=vec)
                nisa.tensor_scalar(dst=lo, data=si, op0=nl.right_shift, operand0=4, engine=vec)
                nisa.tensor_tensor(dst=hi, data1=hi, data2=lo, op=nl.bitwise_or, engine=vec)
                nisa.dma_copy(dst=ids_a[ra * PPR:ra * PPR + PMAX, :], src=hi, engine=q[(a + 1) % 2], dge_mode=hw)
            # ---- values (one in-partition gather of x at the row's ids) and gids
            idb = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idb, src=ids_h[b * RB:(b + 1) * RB, :], engine=q[0], dge_mode=hw)
            vals = _gather_values(x, idb, CW, nch)
            m8 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=m8, data=idb, op0=nl.bitwise_and, operand0=-8, engine=vec)
            m8f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=m8f, src=m8, engine=vec)
            idf = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=idf, src=idb, engine=vec)
            gid = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)  # id + 3 (id & -8) + 8 s (exact)
            nisa.scalar_tensor_tensor(dst=gid, data=m8f, op0=nl.multiply, operand0=3.0, op1=nl.add, operand1=idf)
            nisa.tensor_scalar(dst=gid, data=gid, op0=nl.add, operand0=aus[g][:, 1:2], engine=vec)
            rb = r0 + b * RB
            nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=vals, engine=q[0],
                          dge_mode=hw)
            nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                          engine=q[1], dge_mode=hw)
    return out


def qsa_front_count(cand_all, qoff):
    R4, K = cand_all.shape
    T = R4 // 4
    Th = T // 2
    RQ = T // 8
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(K == TOPK and R4 == 4 * T and T % 8 == 0 and RQ % nprog == 0 and RQ // nprog <= PMAX
                  and tuple(qoff.shape) == (1, 1),
                  f"qsa_front_count: cand_all {tuple(cand_all.shape)}, qoff {tuple(qoff.shape)}")
    f32, bf16 = nl.float32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    P = RQ // nprog
    r0 = pid * P  # this program's first row of the quarter

    out = nl.ndarray((RQ, 8), dtype=f32, buffer=nl.shared_hbm)
    ob = _row_offset(qoff)
    cv = nl.ndarray((P, NCAND), dtype=f32, buffer=nl.sbuf)
    cg = nl.ndarray((P, NCAND), dtype=f32, buffer=nl.sbuf)
    for s in range(4):  # shard s's values at rows [s T, s T + Th), its gids at [s T + Th, (s + 1) T)
        for j, dst in enumerate((cv, cg)):
            nisa.dma_copy(dst=dst[:, s * TOPK:(s + 1) * TOPK],
                          src=cand_all.ap(pattern=[[TOPK, P], [1, TOPK]], offset=(s * T + j * Th + r0) * TOPK,
                                          scalar_offset=ob, indirect_dim=0), engine=q[(2 * s + j) % 2], dge_mode=hw)
    nisa.tensor_scalar(dst=cv, data=cv, op0=nl.add, operand0=0.0, engine=vec)  # -0.0 -> +0.0 (one key per zero)
    junk = nl.ndarray((P, NCAND), dtype=bf16, buffer=nl.sbuf)
    L = _kth_image([cv], junk)
    st = nl.ndarray((P, 8), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=st, value=0.0)
    thr = st[:, 0:1]  # count_threshold's thr: max(the 512-th largest (a zero as +0.0), -1e30)
    nisa.tensor_scalar(dst=thr, data=L.view(f32), op0=nl.maximum, operand0=NEG, engine=vec)
    on = st[:, 1:2]
    nisa.tensor_scalar(dst=on, data=thr, op0=nl.greater, operand0=NEG, engine=vec)
    cgt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=junk, data=cv, op0=nl.greater, operand0=thr, reduce_op=nl.add, reduce_res=cgt)
    need = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # 512 - #(cv > thr) >= 1
    nisa.tensor_scalar(dst=need, data=cgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    eqm = nl.ndarray((P, NCAND), dtype=f32, buffer=nl.sbuf)  # tied and on
    nisa.tensor_scalar(dst=eqm, data=cv, op0=nl.equal, operand0=thr, op1=nl.multiply, operand1=on, engine=vec)
    tg = nl.ndarray((P, NCAND), dtype=f32, buffer=nl.sbuf)  # gid if tied, else 2^17: (g - 2^17) * eq + 2^17
    nisa.scalar_tensor_tensor(dst=tg, data=cg, op0=nl.subtract, operand0=GID_BIG, op1=nl.multiply, operand1=eqm)
    nisa.tensor_scalar(dst=tg, data=tg, op0=nl.add, operand0=GID_BIG, engine=vec)
    gs = st[:, 2:3]  # G*: the largest g < 2^16 with #(tg < g) < need (st was zeroed: #(tg < 0) = 0 < need)
    for bit in range(GID_BITS - 1, -1, -1):
        cand = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cand, data=gs, op0=nl.add, operand0=float(1 << bit), engine=vec)
        cnt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=junk, data=tg, op0=nl.less, operand0=cand, reduce_op=nl.add, reduce_res=cnt)
        inc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inc, data=cnt, op0=nl.less, operand0=need, op1=nl.multiply, operand1=float(1 << bit),
                           engine=vec)
        nisa.tensor_tensor(dst=gs, data1=gs, data2=inc, op=nl.add, engine=vec)
    for s in range(4):  # quota of shard s: its tied candidates with gid <= G*
        nisa.tensor_scalar_reduce(dst=junk[:, s * TOPK:(s + 1) * TOPK], data=tg[:, s * TOPK:(s + 1) * TOPK],
                                  op0=nl.less_equal, operand0=gs, reduce_op=nl.add, reduce_res=st[:, 3 + s:4 + s])
    nisa.dma_copy(dst=out.ap(pattern=[[8, P], [1, 8]], offset=r0 * 8), src=st, engine=q[0], dge_mode=hw)
    return out


def qsa_front_bias(scores, stats):
    T, NL = scores.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(T % nprog == 0, f"rows {T} must split over {nprog} programs")
    Tp = T // nprog
    RT = min(PMAX, Tp)
    CW = min(CH, NL)
    kernel_assert(Tp % RT == 0, f"rows per program {Tp} must be a multiple of {RT}")
    kernel_assert(NL % CW == 0, f"groups {NL} must be a multiple of {CW}")
    kernel_assert(tuple(stats.shape) == (T, 8), f"stats shape {tuple(stats.shape)} != {(T, 8)}")
    q = _queues()
    hw = nisa.dge_mode.hwdge
    vec = nisa.engine.vector
    f32, bf16 = nl.float32, nl.bfloat16
    nt = Tp // RT

    out = nl.ndarray((T, NL), dtype=bf16, buffer=nl.shared_hbm)
    ones = nl.ndarray((RT, CW), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    gid0, jf = _gid_base(RT, CW)
    sts, lims = [], []
    for t in range(nt):
        r0 = pid * Tp + t * RT
        st = nl.ndarray((RT, 8), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=stats.ap(pattern=[[8, RT], [1, 8]], offset=r0 * 8), engine=q[t % 2], dge_mode=hw)
        lim = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lim, src=st[:, 2:3], engine=vec)
        sts.append(st)
        lims.append(lim)
    k = 0
    for c in range(NL // CW):
        tie = _tie(gid0, sts[0][:, 5:6], c, CW)  # 8 s is the same on every row (one shard per rank)
        for t in range(nt):
            r0 = pid * Tp + t * RT
            st, lim = sts[t], lims[t]
            x = nl.ndarray((RT, CW), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=scores.ap(pattern=[[NL, RT], [1, CW]], offset=r0 * NL + c * CW),
                          engine=q[k % 2], dge_mode=hw)
            _mask_values(x, tie, jf, st[:, 4:5], c, CW)
            # ---- plan 9's qsa_group_bias chunk body
            eq = nl.ndarray((RT, CW), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=x, op0=nl.equal, operand0=st[:, 0:1], op1=nl.multiply,
                               operand1=st[:, 1:2], engine=vec)
            rank = nl.ndarray((RT, CW), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor_scan(dst=rank, data0=ones, data1=eq, initial=0.0, op0=nl.multiply, op1=nl.add)
            kt = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=kt, data=rank, op0=nl.less_equal, operand0=lim, op1=nl.multiply,
                                      operand1=eq)
            ngk = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # 1: neither above thr nor a kept tie
            nisa.scalar_tensor_tensor(dst=ngk, data=x, op0=nl.less_equal, operand0=st[:, 0:1], op1=nl.subtract,
                                      operand1=kt)
            ogc = nl.ndarray((RT, 1), dtype=f32, buffer=nl.sbuf)  # og - c CW: the chunk's open column
            nisa.tensor_scalar(dst=ogc, data=st[:, 3:4], op0=nl.subtract, operand0=float(c * CW), engine=vec)
            ne = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)  # BIG off the open column, 0 on it
            nisa.tensor_scalar(dst=ne, data=jf, op0=nl.not_equal, operand0=ogc, op1=nl.multiply, operand1=BIG,
                               engine=vec)  # Pool runs no compare against a per-row operand (j50: NCC_IBIR766)
            gb = nl.ndarray((RT, CW), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gb, data1=ne, data2=ngk, op=nl.multiply, engine=vec)
            nisa.dma_copy(dst=out.ap(pattern=[[NL, RT], [1, CW]], offset=r0 * NL + c * CW), src=gb,
                          engine=q[(k + 1) % 2], dge_mode=hw)
            if c + 1 < NL // CW:  # ties of this chunk count against the row's quota in the next ones
                nisa.tensor_tensor(dst=lim, data1=lim, data2=rank[:, CW - 1:CW], op=nl.subtract, engine=vec)
            k += 1
    return out


SCK = 512  # score columns per matmul (one fp32 PSUM bank)
TRB = 8  # bf16 [128, 128] transposes per PSUM bank
IDX_SCALE = 1.0 / math.sqrt(128)  # qsa.indexer_scores' 1 / sqrt(128) (the same Python float)


def qsa_front_scores(q_idx, ctx):
    """K_S: q_idx [T, 4 * 128] bf16 (the rank's indexer queries, head-major), ctx [NL, 128] bf16 (the gathered
    compressed keys, local group order) -> scores [T, NL] fp32 = sum_h relu(q_h . k) / sqrt(128)
    (`qsa.indexer_scores`) with fp32 dots by construction: bf16 operands (exact), TensorE products accumulated in an
    fp32 PSUM bank, ReLU and the head sum ((h0 + h1) + h2) + h3 in fp32 on VectorE, one fp32 multiply. Before it
    the fused front left the torch fp32 matmul to neuronx-cc, and at T = 512 that graph selected a different group
    on a third of the rows (j123, j127), the pattern bf16-rounded dots give on CPU. The programs split the rows;
    each transposes all of ctx (TensorE, bit-exact) once."""
    T, HDk = q_idx.shape
    NL, Dk = ctx.shape
    H = HDk // Dk
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Dk == PMAX and H * Dk == HDk and H * PMAX <= 1024 and NL % SCK == 0 and T % nprog == 0,
                  f"qsa_front_scores: q_idx {tuple(q_idx.shape)}, ctx {tuple(ctx.shape)}")
    Tp = T // nprog
    RB = min(PMAX, Tp)
    kernel_assert(Tp % RB == 0, f"rows per program {Tp} must be a multiple of {RB}")
    f32, bf16 = nl.float32, nl.bfloat16
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    q = _queues()
    r0 = pid * Tp
    out = nl.ndarray((T, NL), dtype=f32, buffer=nl.shared_hbm)
    # ---- ctx^T [d, group] (bf16) by TensorE transposes of 128-group blocks, TRB blocks per PSUM bank
    kT = nl.ndarray((PMAX, NL), dtype=bf16, buffer=nl.sbuf)
    nsub = NL // PMAX
    for j0 in range(0, nsub, TRB):
        n = min(TRB, nsub - j0)
        kin = nl.ndarray((PMAX, n, PMAX), dtype=bf16, buffer=nl.sbuf)  # [group % 128, block, d]
        nisa.dma_copy(dst=kin, src=ctx.ap(pattern=[[PMAX, PMAX], [PMAX * PMAX, n], [1, PMAX]], offset=j0 * PMAX * PMAX),
                      engine=q[(j0 // TRB) % 2], dge_mode=hw)
        pt = nl.ndarray((PMAX, TRB * PMAX), dtype=bf16, buffer=nl.psum)
        for kk in range(n):
            nisa.nc_transpose(dst=pt[:, kk * PMAX:(kk + 1) * PMAX], data=kin[:, kk, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=kT[:, j0 * PMAX:(j0 + n) * PMAX], src=pt[:, 0:n * PMAX],
                         engine=vec if (j0 // TRB) % 2 == 0 else act)
    nd = 0
    for b in range(Tp // RB):
        rb = r0 + b * RB
        q_in = nl.ndarray((RB, HDk), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_in, src=q_idx[rb:rb + RB, 0:HDk], engine=q[b % 2], dge_mode=hw)
        pq = nl.ndarray((PMAX, H * RB), dtype=bf16, buffer=nl.psum)  # q_h^T [d, row] per head
        for h in range(H):
            nisa.nc_transpose(dst=pq[:, h * RB:(h + 1) * RB], data=q_in[:, h * Dk:(h + 1) * Dk],
                              engine=nisa.engine.tensor)
        qT = nl.ndarray((PMAX, H * RB), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qT, src=pq, engine=act)
        for c in range(NL // SCK):
            ps = []
            for h in range(H):
                p_ = nl.ndarray((RB, SCK), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=p_, stationary=qT[:, h * RB:(h + 1) * RB], moving=kT[:, c * SCK:(c + 1) * SCK])
                ps.append(p_)
            acc = nl.ndarray((RB, SCK), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=acc, data=ps[0], op0=nl.maximum, operand0=0.0, engine=vec)
            for h in range(1, H):
                nisa.scalar_tensor_tensor(dst=acc, data=ps[h], op0=nl.maximum, operand0=0.0, op1=nl.add,
                                          operand1=acc)
            o = nl.ndarray((RB, SCK), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=IDX_SCALE, engine=vec)
            nisa.dma_copy(dst=out[rb:rb + RB, c * SCK:(c + 1) * SCK], src=o, engine=q[nd % 2], dge_mode=hw)
            nd += 1
    return out
