"""glm-agentx-uc-c32 plan 29 step 1 (bench only: no served module imports this file): the in-kernel pooled-key gather
of plan 29's proposed level-3 select entry, alone ("gk24"), so the probe can time it against the select calls it would
have to hide under. Plain function: the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

`cp_site_gather_tkg(pk_rows, base_r, cp, n, Pl, debug=0)`:

    pk_rows [NROW, 4096] bf16  the rank's pooled-key arena pk [32 NROW, 128] viewed as rows of 32 pools (8 KiB each;
                               the free view `pk.view(-1, 4096)`), NROW = 16 npage
    base_r  [B] int32          the site's rows' arena keyword base + tp_rank (`dsa.cp_decode`'s base_r): rows j n ..
                               j n + n - 1 are request j's (B = R n), its base a multiple of the stripe 2048 cp
    cp, n, Pl                  static: stripe width (a power of two), rows per request, local pools per request
                               (Pl = 128 NT with NT a multiple of 32: every bucket from 262,144 up at cp 8)

Program p takes requests [p R / 2, (p + 1) R / 2) (the site's rows split over the programs, as the select kernel splits
them). For each of its requests j and each 32-column block kb (NT / 32 per request) it gathers the [128, 32 x 128]
block that the select kernel's `_scores` streams from `dsa.arena_pk_ctx`'s copy (pool p NT + 32 kb + t of the request's
extent on partition p, column t), straight from the arena: partition p reads pk row

    row(p) = min(b0_j + ((p NT + 32 kb) >> 9), npage - 1) x 16 + (((p NT + 32 kb) & 511) >> 5)
    b0_j   = base_r[j n] >> (11 + log2 cp)              the extent's first local page (base_r = base + rank, rank < cp)

(pages past the arena end clamped exactly as `arena_pk_ctx` clamps them), one 8 KiB row per partition, by the decode
attention kernel's vector-offset SWDGE gather form (`dsa_decode_nki`: `.ap(pattern=[[ROW, 128], [1, ROW]], offset=0,
vector_offset=<a dedicated [128, 1] int32 tile written by tensor_copy>, indirect_dim=0)`, no dge_mode: SWDGE, oob_mode
error with every id clamped), ROW = 4096 instead of 2048. Two SBUF buffers alternate, so a block's gather overlaps the
previous block's read. The ids are exact: base_r >> shift by a bitvec op on int32, the page and row arithmetic in fp32
below 2^24, the per-request page on every partition by `dsa_cp_select_nki._bcast` (exact bf16 3-way split, ones
matmul).

debug=0 -> [2 x 128, NBLK] fp32 (NBLK = R / 2 x NT / 32 blocks per program): per block and partition the sum of the
           block's first and last element (one [128, 1] VectorE op per block: the read that keeps every gather live; no
           other compute), program p's rows at p x 128.
debug=1 -> [R, Pl, 128] bf16: every gathered block written back in `arena_pk_ctx`'s layout (the bytes check against
           `dsa.arena_pk_ctx(pk, base, Pl)`; a static-pattern write per block).

DMA forms (glmflash/neuron NOTES.md device-safety rules, as `dsa_decode_nki`): the only runtime offset is the [128, 1]
int32 vector offset of the gather (a dedicated SBUF tensor per DMA, written by `tensor_copy` right before it), on an HBM
source read by `dma_copy`, indirect_dim 0, a two-level pattern whose partition step is non-zero and which stays inside
one 8 KiB row; every other DMA is static (base_r read with a static element stride; no stride-0 partition pattern, no
dma_transpose, no runtime-offset write). Impl rev p29s1.1.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.glm5_flash.neuron.ops.dsa_cp_select_nki import _bcast, _consts

PMAX = 128  # partitions
IDX_D = 128  # pooled-key width (dsa.IDX_DIM)
KB = 32  # key columns per block (dsa_cp_select_nki.PK_BLOCK): [128, 32, 128] bf16, 8 KiB per partition
ROW = KB * IDX_D  # one pk row of the [NROW, 4096] view: 32 pools, 8 KiB
PK_PAGE = 512  # pools per arena page (dsa.PK_PAGE)
RPP = PK_PAGE // KB  # pk rows per arena page (16)
ARENA_SHIFT = 11  # log2(dsa.ARENA_PAGE): base_r >> (11 + log2 cp) = the extent's first local page


def cp_site_gather_tkg(pk_rows, base_r, cp, n, Pl, debug=0):
    """Plan 29 step 1, bench only (impl rev p29s1.1): see the module docstring. The NKI compile cache keys on this
    entry's text and its module closure (`neuron/nki_cache_key.py`): a bench-only module, no served kernel's key moves."""
    return _gather(pk_rows, base_r, cp, n, Pl, debug)


def _gather(pk_rows, base_r, cp, n, Pl, debug):
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    NROW = pk_rows.shape[0]
    B = base_r.shape[0]
    kernel_assert(tuple(pk_rows.shape) == (NROW, ROW) and NROW % RPP == 0,
                  f"pk_rows must be [16 npage, {ROW}], got {tuple(pk_rows.shape)}")
    kernel_assert(cp > 1 and cp & (cp - 1) == 0, f"cp must be a power of two > 1, got {cp}")
    kernel_assert(n > 0 and B % n == 0, f"B = {B} must be a multiple of n = {n}")
    kernel_assert(Pl % (PMAX * KB) == 0 and 0 < Pl, f"Pl must be a positive multiple of {PMAX * KB}, got {Pl}")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    R = B // n
    kernel_assert(R % nprog == 0, f"R = {R} requests must split evenly over {nprog} programs")
    Rp = R // nprog  # requests per program
    NT = Pl // PMAX  # pool columns per partition
    NB = NT // KB  # blocks per request
    NBLK = Rp * NB  # blocks per program
    npage = NROW // RPP
    sh = ARENA_SHIFT + cp.bit_length() - 1

    out = (nl.ndarray((R, Pl, IDX_D), dtype=bf16, buffer=nl.shared_hbm) if debug else
           nl.ndarray((nprog * PMAX, NBLK), dtype=f32, buffer=nl.shared_hbm))

    # ---- the program's requests' first local page b0_j on every partition (exact)
    b_i = nl.ndarray((1, Rp), dtype=i32, buffer=nl.sbuf)  # base_r[j n] of the program's requests
    nisa.dma_copy(dst=b_i, src=base_r.ap(pattern=[[B, 1], [n, Rp]], offset=pid * Rp * n))
    p_i = nl.ndarray((1, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=p_i, data=b_i, op0=nl.right_shift, operand0=sh, engine=vec)
    p_f = nl.ndarray((1, Rp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p_f, src=p_i, engine=vec)
    ones_b = _consts()
    pgb = _bcast(p_f, Rp, ones_b)  # [128, Rp] fp32

    # ---- the static per-partition part of each block's row: l = p NT + 32 kb -> page l >> 9, row in page (l & 511) >> 5
    li = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=li, pattern=[[KB, NB]], offset=0, channel_multiplier=NT)
    pg_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg_i, data=li, op0=nl.right_shift, operand0=9, engine=vec)
    lo_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=li, op0=nl.bitwise_and, operand0=PK_PAGE - 1, engine=vec)
    ri_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ri_i, data=lo_i, op0=nl.right_shift, operand0=5, engine=vec)
    pg_f = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pg_f, src=pg_i, engine=vec)
    ri_f = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ri_f, src=ri_i, engine=vec)

    # ---- every block's row ids: min(b0_j + page, npage - 1) x 16 + row in page (fp32 below 2^24: exact)
    rows_f = nl.ndarray((PMAX, Rp, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rows_f, data1=pgb.expand_dim(2).broadcast(2, NB), data2=pg_f.expand_dim(1).broadcast(1, Rp),
                       op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=rows_f, data=rows_f, op0=nl.minimum, operand0=float(npage - 1), op1=nl.multiply,
                       operand1=float(RPP), engine=vec)
    nisa.tensor_tensor(dst=rows_f, data1=rows_f, data2=ri_f.expand_dim(1).broadcast(1, Rp), op=nl.add, engine=vec)
    rows_i = nl.ndarray((PMAX, Rp, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_i, src=rows_f, engine=vec)

    # ---- the gathers: two alternating [128, 4096] bf16 buffers
    bufs = [nl.ndarray((PMAX, ROW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    if not debug:
        acc = nl.ndarray((PMAX, NBLK), dtype=f32, buffer=nl.sbuf)
    i = 0
    for jl in range(Rp):
        for kb in range(NB):
            buf = bufs[i % 2]
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # this DMA's own offset tile (dsa_decode_nki's form)
            nisa.tensor_copy(dst=vi, src=rows_i[:, jl, kb:kb + 1])
            nisa.dma_copy(dst=buf, src=pk_rows.ap(pattern=[[ROW, PMAX], [1, ROW]], offset=0, vector_offset=vi,
                                                  indirect_dim=0))
            if debug:  # partition p's 32 pools p NT + 32 kb + t of request j, as arena_pk_ctx lays them out
                nisa.dma_copy(dst=out.ap(pattern=[[NT * IDX_D, PMAX], [1, ROW]],
                                         offset=((pid * Rp + jl) * Pl + kb * KB) * IDX_D), src=buf)
            else:
                nisa.tensor_tensor(dst=acc[:, i:i + 1], data1=buf[:, 0:1], data2=buf[:, ROW - 1:ROW], op=nl.add,
                                   engine=vec)
            i += 1
    if not debug:
        nisa.dma_copy(dst=out.ap(pattern=[[NBLK, PMAX], [1, NBLK]], offset=pid * PMAX * NBLK), src=acc)
    return out
