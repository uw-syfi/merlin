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

from .qsa_decode_select_nki import K2, pf_candidates, pf_compact, pf_fallback_loops, pf_flag, pf_select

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
# K_A''s candidate gather reads at most this many fp32 per partition per `nc_n_gather` (plan 34 J2, j169): one gather
# over a [128, 16,384] / [128, 32,768] tile returned 0 (or a stray value) for every index in 512 .. 767 on device in
# some tiles (which tiles moved with the surrounding code; BIRSim exact; x itself intact), while 2,048- and
# 8,192-column chunks were exact in every device check (j164 NL 8,192 one-shot; j169 2k / 8k chunks, both row sets)
PF_GATHER_W = 2048  # plan 56 (j249): 8,192 and 2,048 both right on 96 draws per core at NL 8k / 16k / 32k, T 512;
#                    2,048 served (+0.7% K_A' time at NL 32,768): every served GpSimd gather stays <= 2,048 wide
#                    (the decode attention's 4,096-entry gather read column 512 as 0, j246; SDK bug B01)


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


def _mask_values(x, tie, jf, nvl, c, CW, tt=None):
    """In place: x [P, CW] fp32 scores of chunk c -> the masked values (module docstring). tie: `_tie` of the chunk;
    jf [P, CW]: chunk-local column; nvl [P, 1]: the row's visible local groups. tt: the engine of the two plain
    (non-compare, non-broadcast) tensor_tensor ops (VectorE by default; K_C' puts them on GpSimd)."""
    f32 = nl.float32
    vec = nisa.engine.vector
    tt = vec if tt is None else tt
    P = x.shape[0]
    nisa.tensor_tensor(dst=x, data1=x, data2=tie, op=nl.subtract, engine=tt)
    nvc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)  # nvl - c CW: the chunk's first invisible column
    nisa.tensor_scalar(dst=nvc, data=nvl, op0=nl.subtract, operand0=float(c * CW), engine=vec)
    bias = nl.ndarray((P, CW), dtype=f32, buffer=nl.sbuf)  # -0.0 visible (0 * -1e30), -1e30 not
    nisa.tensor_scalar(dst=bias, data=jf, op0=nl.greater_equal, operand0=nvc, op1=nl.multiply, operand1=NEG,
                       engine=vec)
    nisa.tensor_tensor(dst=x, data1=x, data2=bias, op=nl.add, engine=tt)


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
    """[P, W] fp32 x[p, idb[p, j]] (idb [P, W], W = 512 here), bit copies: one in-partition GpSimd `nc_n_gather` per
    CW-column chunk of x (the decode kernels' gathers read <= 2,048 elements per partition), each id's own chunk kept
    by an all-ones / zero int32 mask (plan 6 `_values`' bit masking) and the chunks OR-ed."""
    i32, u32, f32 = nl.int32, nl.uint32, nl.float32
    vec = nisa.engine.vector
    P = x.shape[0]
    TOPK = idb.shape[1]  # noqa: N806 (the width; 512 for K_A)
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
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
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
            _select_tile(xs[g], tf[:, g:g + 1], junk, aus[g], b, r0 + b * RB, RB, NL, CW, nch, Th, mask_h, ids_h,
                         out, nd)
    return out


def _select_tile(x, t, junk, au, b, rb, RB, NL, CW, nch, Th, mask_h, ids_h, out, nd):
    """K_A steps 3-5 for one 128-row tile (program-local tile b, global row rb of R_h): x [RB, NL] the masked values,
    t [RB, 1] their 512-th largest, junk [RB, NL] bf16 scratch; writes the tile's rows of out."""
    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    n = NL // PPR
    log_n = n.bit_length() - 1
    Thp = mask_h.shape[0]
    mask_a = mask_h.reshape((Thp * PPR, n))  # layout A: row r, part c -> row 16 r + c
    ids_a = ids_h.reshape((Thp * PPR, KC))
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
    nisa.tensor_scalar(dst=gid, data=gid, op0=nl.add, operand0=au[:, 1:2], engine=vec)
    nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=vals, engine=q[0],
                  dge_mode=hw)
    nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                  engine=q[1], dge_mode=hw)


def qsa_front_local512pf(scores, aux, rowoff, gather_chunks=True, fallback=True, dump=False, dump_x=False,
                         gw=PF_GATHER_W, keys_vec=False):
    """K_A' (plan 34): `qsa_front_local512`'s contract (the same set per row, values and gids in an unspecified order)
    through the bf16 prefilter of `qsa_decode_select_nki.qsa_topk512pf`. Per 128-row tile (layout B):
    1. the masked values (as K_A) and their high 16 bits (ScalarE copies of the strided bf16 views: truncation) to a
       private HBM scratch;
    2. per 8-row group, read back in layout A: GpSimd `nisa.topk(sorted=True)` keeps the 768 largest keys; column ids
       via a second scratch to layout B (candidate j at column 48 (j % 16) + j // 16); x gathered there (one
       `nc_n_gather` over the row, or per 2,048-column chunk with `gather_chunks`);
    3. `pf_select`: the certificate, the 16 low-bit passes over the 768 candidates and the no-cut check;
    4. compaction: the 0/1 selection through a scratch to layout A' (16 partitions x 48 per row), GpSimd `nisa.topk`
       (n = 768, k = 512: exactly 512 ones), snake slot s -> candidate 48 (s % 16) + s // 16, positions through a
       scratch back to layout B, values and ids gathered from the candidates; gids as K_A;
    5. a tile with any row uncertified or cut reruns K_A's exact radix and steps (`_kth_image`, `_select_tile`, its
       masked values rebuilt from the scores) under a 0/1-trip `nl.fori_loop`, rewriting its rows (`fallback=False`:
       test probe, rows the prefilter did not decide are left wrong). The loops come after every tile's fast path:
       loop bodies are scheduling boundaries, so the fast paths stay one straight-line block (j159).
    gather_chunks (default): step 2's gather per gw-column chunk (`_gather_values`, K_A's device-proven form, each id's
    chunk masked in and OR-ed; gw = `PF_GATHER_W` = 2,048 by default, a power of 2); False: one `nc_n_gather` over
    the whole [128, NL] tile (wrong on device at NL >= 16k: indices 512 .. 767 read 0, j164 / j169; right in BIRSim).
    keys_vec: step 1's keys by VectorE integer ops on the fp32 bits ((bits >> 16) & 0xffff to uint16, no strided bf16
    view) instead of the ScalarE copy.
    dump (diagnostic probe, fallback off): also returns each stage's data, rows of R_h: kd [Th 16, NL / 16] bf16 the
    keys as loaded in layout A (= [Th, NL] in row order), khd [Th, NL] bf16 the key scratch after the last tile, cd
    [Th, 768] int32 the candidate column ids, vd [Th, 768] fp32 x gathered there, od [Th, 1] fp32 the certificate;
    dump_x: and xd [Th, NL] fp32 the masked values read back after the gather (extends x's lifetime)."""
    T, NL = scores.shape
    Th = T // 2
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(T % (2 * RT8 * nprog) == 0 and tuple(aux.shape) == (T, 4) and tuple(rowoff.shape) == (1, 1),
                  f"qsa_front_local512pf: scores {tuple(scores.shape)}, aux {tuple(aux.shape)}, rowoff "
                  f"{tuple(rowoff.shape)}")
    n = NL // PPR
    log_n = n.bit_length() - 1
    kernel_assert(NL % PPR == 0 and n == 1 << log_n and NL >= 2 * TOPK,
                  f"qsa_front_local512pf needs NL / 16 a power of 2 and NL >= 1024, got {NL}")
    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    q = _queues()
    Thp = Th // nprog
    RB = min(PMAX, Thp)
    kernel_assert(Thp % RB == 0 and RB % RT8 == 0, f"rows per program {Thp} must be a multiple of {RB}")
    nbt = Thp // RB
    CW = min(CH, NL)
    nch = NL // CW
    r0 = pid * Thp  # this program's first row of R_h

    out = nl.ndarray((2, Th, TOPK), dtype=f32, buffer=nl.shared_hbm)
    if dump:  # the diagnostic outputs (docstring)
        kernel_assert(not fallback, "qsa_front_local512pf: dump is a probe (fallback=False)")
        kd = nl.ndarray((Th * PPR, n), dtype=bf16, buffer=nl.shared_hbm)
        khd = nl.ndarray((Th, NL), dtype=bf16, buffer=nl.shared_hbm)
        cd = nl.ndarray((Th, K2), dtype=i32, buffer=nl.shared_hbm)
        vd = nl.ndarray((Th, K2), dtype=f32, buffer=nl.shared_hbm)
        od = nl.ndarray((Th, 1), dtype=f32, buffer=nl.shared_hbm)
        xd = nl.ndarray((Th, NL), dtype=f32, buffer=nl.shared_hbm) if dump_x else None
    key_h = nl.ndarray((Thp, NL), dtype=bf16, buffer=nl.private_hbm)  # per-program scratches
    key_a = key_h.reshape((Thp * PPR, n))
    cid_h = nl.ndarray((Thp * PPR, K2 // PPR), dtype=i32, buffer=nl.private_hbm)
    cid_r = cid_h.reshape((Thp, K2))
    sel_h = nl.ndarray((Thp, K2), dtype=bf16, buffer=nl.private_hbm)
    pos_h = nl.ndarray((Thp * PPR, KC), dtype=i32, buffer=nl.private_hbm)
    mask_h = nl.ndarray((Thp, NL), dtype=bf16, buffer=nl.private_hbm)  # the fallback's (K_A's) scratches
    ids_h = nl.ndarray((Thp, TOPK), dtype=i32, buffer=nl.private_hbm)
    ob = _row_offset(rowoff)
    gid0, jf = _gid_base(RB, CW)
    ones = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    nd = 0

    def load(rb, nd):
        """K_A's step 1 for rows rb ..: yields (c, x [RB, NL], au [RB, 4]) once chunk c of x is masked."""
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
            yield c, x, au

    fls, fixes = [], []
    for b in range(nbt):
        rb = r0 + b * RB
        # ---- 1. masked values and their keys
        for c, x, au in load(rb, nd):
            if keys_vec:
                ki = nl.ndarray((RB, CW), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ki, data=x[:, c * CW:(c + 1) * CW].view(i32), op0=nl.right_shift, operand0=16,
                                   op1=nl.bitwise_and, operand1=65535, engine=vec)
                k16 = nl.ndarray((RB, CW), dtype=nl.uint16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=k16, src=ki, engine=vec)  # < 2^16: exact
                kc = k16.view(bf16)
            else:
                kc = nl.ndarray((RB, CW), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=kc, data=x.ap(pattern=[[2 * NL, RB], [2, CW]], offset=2 * c * CW + 1,
                                                  dtype=bf16), op=nl.copy)
            nisa.dma_copy(dst=key_h.ap(pattern=[[NL, RB], [1, CW]], offset=b * RB * NL + c * CW), src=kc,
                          engine=q[(nd + c) % 2], dge_mode=hw)
        nd += 1
        # ---- 2. sorted prefilter top-768 per 8-row group, candidate ids, x at them
        for a in range(RB // RT8):
            ra = b * RB + a * RT8  # first row of the 8-row group (program-local)
            ka = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=ka, src=key_a[ra * PPR:ra * PPR + PMAX, :], engine=q[a % 2], dge_mode=hw)
            if dump:
                nisa.dma_copy(dst=kd[(r0 + ra) * PPR:(r0 + ra) * PPR + PMAX, :], src=ka, engine=q[(a + 1) % 2],
                              dge_mode=hw)
            pf_candidates(ka, RT8, NL, ra, cid_h)
        cb = nl.ndarray((RB, K2), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cb, src=cid_r[b * RB:(b + 1) * RB, :], engine=q[0], dge_mode=hw)
        if gather_chunks:
            GW = min(gw, NL)
            cv = _gather_values(x, cb, GW, NL // GW)
        else:
            cv = nl.ndarray((RB, K2), dtype=f32, buffer=nl.sbuf)
            nisa.nc_n_gather(dst=cv, data=x, indices=cb.view(u32))
        # ---- 3. certificate, low 16 bits, selection; 4. compaction 768 -> 512, values, ids, gids
        if dump_x:
            nisa.dma_copy(dst=xd[rb:rb + RB, :], src=x, engine=q[1], dge_mode=hw)
        sel, ok = pf_select(cv, RB, TOPK, bf16)
        if dump:
            nisa.dma_copy(dst=cd[rb:rb + RB, :], src=cb, engine=q[1], dge_mode=hw)
            nisa.dma_copy(dst=vd[rb:rb + RB, :], src=cv[0:RB, :], engine=q[0], dge_mode=hw)
            nisa.dma_copy(dst=od[rb:rb + RB, :], src=ok[0:RB, 0:1], engine=q[1], dge_mode=hw)
        vals, idb = pf_compact(sel, cv, cb, RB, b * RB, sel_h, pos_h, TOPK)
        m8 = nl.ndarray((RB, TOPK), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m8, data=idb[0:RB, :], op0=nl.bitwise_and, operand0=-8, engine=vec)
        m8f = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=m8f, src=m8, engine=vec)
        idf = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idf, src=idb[0:RB, :], engine=vec)
        gid = nl.ndarray((RB, TOPK), dtype=f32, buffer=nl.sbuf)  # id + 3 (id & -8) + 8 s (exact)
        nisa.scalar_tensor_tensor(dst=gid, data=m8f, op0=nl.multiply, operand0=3.0, op1=nl.add, operand1=idf)
        nisa.tensor_scalar(dst=gid, data=gid, op0=nl.add, operand0=au[:, 1:2], engine=vec)
        nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=rb * TOPK), src=vals[0:RB, :], engine=q[0],
                      dge_mode=hw)
        nisa.dma_copy(dst=out.ap(pattern=[[TOPK, RB], [1, TOPK]], offset=(Th + rb) * TOPK), src=gid,
                      engine=q[1], dge_mode=hw)
        if fallback:  # ---- 5. the tile's fallback flag (any row not ok) and exact rerun
            fls.append(pf_flag(ok, RB, ones))

            def fix(_, b=b, rb=rb, nd=nd):
                for _c, x, au in load(rb, nd):
                    pass
                junk = nl.ndarray((RB, NL), dtype=bf16, buffer=nl.sbuf)
                L = _kth_image([x], junk)
                _select_tile(x, L.view(f32)[:, 0:1], junk, au, b, rb, RB, NL, CW, nch, Th, mask_h, ids_h, out, nd)
            fixes.append(fix)
    if fallback:
        pf_fallback_loops(fls, fixes, nbt)
    if dump:  # the key scratch after the last tile (a DRAM -> DRAM copy ordered after every write)
        nisa.dma_copy(dst=khd[r0:r0 + Thp, :], src=key_h[0:Thp, :], engine=q[0], dge_mode=hw)
        return (out, kd, khd, cd, vd, od) + ((xd,) if dump_x else ())
    return out


def qsa_front_local512pf_g1(scores, aux, rowoff):
    """K_A' with one `nc_n_gather` over the whole tile (j164's form; wrong on device at NL >= 16k)."""
    return qsa_front_local512pf(scores, aux, rowoff, gather_chunks=False)


def qsa_front_local512pf_gw2k(scores, aux, rowoff):
    """K_A' with the candidate gather per 2,048-column chunk (K_A's width, j169's local_pf; 16 gathers at NL 32k)."""
    return qsa_front_local512pf(scores, aux, rowoff, gw=2048)


def qsa_front_local512pf_vkeys(scores, aux, rowoff):
    """K_A' (PF_GATHER_W-column gathers) with step 1's keys by VectorE integer ops (no strided bf16 view on ScalarE)."""
    return qsa_front_local512pf(scores, aux, rowoff, keys_vec=True)


def qsa_front_local512pf_probe(scores, aux, rowoff):
    """K_A' without its fallback loops (test / bench probe: the straight-line fast path, the default chunked gather;
    rows the prefilter did not decide are left wrong)."""
    return qsa_front_local512pf(scores, aux, rowoff, fallback=False)


def qsa_front_local512pf_probe_g1(scores, aux, rowoff):
    """The probe with the one-shot gather (j164's failing `local_pf_probe`)."""
    return qsa_front_local512pf(scores, aux, rowoff, gather_chunks=False, fallback=False)


def qsa_front_local512pf_dump(scores, aux, rowoff):
    """The chunked probe with the stage dumps (`qsa_front_local512pf` dump)."""
    return qsa_front_local512pf(scores, aux, rowoff, fallback=False, dump=True)


def qsa_front_local512pf_dump_g1(scores, aux, rowoff):
    """The one-shot probe with the stage dumps."""
    return qsa_front_local512pf(scores, aux, rowoff, gather_chunks=False, fallback=False, dump=True)


def qsa_front_local512pf_dumpx_g1(scores, aux, rowoff):
    """The one-shot probe with the stage dumps and x read back after the gather."""
    return qsa_front_local512pf(scores, aux, rowoff, gather_chunks=False, fallback=False, dump=True, dump_x=True)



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
    return _front_bias(scores, stats, pool=False)


def qsa_front_bias_pool(scores, stats):
    """K_C' (plan 34): `qsa_front_bias` with its plain SBUF tensor_tensor ops (x - tie, x + bias, ne * ngk) on GpSimd;
    every compare (the per-row ones included, NCC_IBIR766) and the scan stay on VectorE. Bit for bit the same."""
    return _front_bias(scores, stats, pool=True)


def _front_bias(scores, stats, pool):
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
    gps = nisa.engine.gpsimd if pool else vec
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
            _mask_values(x, tie, jf, st[:, 4:5], c, CW, tt=gps)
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
            nisa.tensor_tensor(dst=gb, data1=ne, data2=ngk, op=nl.multiply, engine=gps)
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
    f32, bf16, fp8 = nl.float32, nl.bfloat16, nl.float8_e4m3
    cdt = fp8 if ctx.dtype != bf16 else bf16
    ctx_in = ctx if ctx.dtype in (bf16, fp8) else ctx.view(fp8)  # e4m3fn bytes (<= 240) read as Trainium e4m3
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
        kin = nl.ndarray((PMAX, n, PMAX), dtype=cdt, buffer=nl.sbuf)  # [group % 128, block, d]
        nisa.dma_copy(dst=kin, src=ctx_in.ap(pattern=[[PMAX, PMAX], [PMAX * PMAX, n], [1, PMAX]],
                                             offset=j0 * PMAX * PMAX),
                      engine=q[(j0 // TRB) % 2], dge_mode=hw)
        if cdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
            kin_b = nl.ndarray((PMAX, n, PMAX), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=kin_b.reshape((PMAX, n * PMAX)), op=nl.copy, data=kin.reshape((PMAX, n * PMAX)))
            kin = kin_b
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
