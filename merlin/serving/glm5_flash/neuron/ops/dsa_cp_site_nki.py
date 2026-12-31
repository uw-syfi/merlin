"""glm-agentx-uc-c32 plan 40 step 1: ONE NKI program per CP-8 decode site of the P/D decode pool's multi-request
verify blocks, the request groups software-pipelined, bitwise the level-2 site's selection, merge and attention.

Bench only in step 1 (`bench/cp_fuse_b16.py`'s SITE24 / SITE16 arms). Step 2 serves `cp_site_cc_tkg` (the same
program with the candidates' TP all-gather in the kernel) as `dsa_cp_fuse` 3 (`dsa.cp_decode`, `dsa.cp_site_kernel`).
Plain functions: the caller applies `nki.jit` and launches them on the LNC2 grid (`[2]`).

`cp_site_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, debug=0)` and (step 2)
`cp_site_cc_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, debug=0)` ->
    (o_lat [B, 64, 512] bf16, stats [2, B * 64] fp32, sel [B, 512] int32, keep [B, 512] fp32
     [, debug: cand [B, 2, 512] fp32, sc [B, Pl] fp32])

What one call replaces: `dsa.cp_decode`'s level-2 multi-request site (`dsa_cp_fuse` 2 on the profile's (B, n) blocks,
B = R n rows, n = 4 verify rows per request: B 24 = 6 requests, B 16 = 4) between the q path and the lse combine:

    arena_pk_ctx (torch page gather) -> cp_local_select_qk_tkg per <= 16-row chunk (24 rows: 16 + 8) -> ag(cand) ->
    cp_merge_select_tkg per chunk -> B / 4 serialized 4-row dsa_decode_tkg_lse_cp calls

The q path (w_uk, ag(q_lat): `qa`) and the lse combine / reduce-scatter / w_uv stay in torch as today.

    q_idx    [B, 32, 128] bf16   the rows' indexer queries (`cp_decode`'s qb = q_idx.to(bf16))
    wts      [B, 32] fp32        the indexer head weights
    pk_rows  [NROW, 4096] bf16   the rank's pooled-key arena pk [32 NROW, 128] viewed as rows of 32 pools (8 KiB; the
                                 free view pk.view(-1, 4096)), NROW = 16 npage
    base_r   [B] int32           the arena keyword base + tp_rank (rows j n .. j n + n - 1 are request j's; the base a
                                 multiple of the stripe 2048 cp)
    start    [B] int32           the rows' positions
    qa       [B, 64, 512] bf16   q_lat of every head, all-gathered (`cp_decode`'s qa; the attention kernel's q_lat)
    lat_rows [NR, 2048] bf16     the rank's latent arena viewed as pool rows (`lat.view(-1, 2048)`)
    cp, n, Pl                    static: stripe width (a power of two), rows per request (4), local pools per request
                                 (Pl = 128 NT, NT a multiple of 32: every bucket from 131,072 up at cp 8)
    (`cp_site_gin_tkg`, CPU tests only: + gin [cp, B, 2, 512] fp32 after lat_rows, the all-gathered candidates the
     merge reads instead of the in-kernel stand-in: the 8-rank emulation of the cross-rank tie cases)

Program p (of the LNC2 grid's 2) takes requests [p R / 2, (p + 1) R / 2): every stage of a request's rows runs on the
program that owns them. Per request (a "group" of n rows), the stages and their bitwise contracts:

  SC  the request's local scores S [128, n, NT] fp32 (pool p NT + t on partition p): `dsa_cp_select_nki._scores`'
      per-element instruction stream (one bit-exact TensorE transpose per [128 pools, 128 d] key tile, the bf16 matmul
      into fp32 PSUM against q^T [128 d, (row, head)], relu(x 128^-0.5) on ScalarE, x wts and the 32-head sum on
      VectorE), on key blocks gathered straight from the arena by the decode attention kernel's vector-offset SWDGE
      form (plan 29's gk24: one 8 KiB pk row per partition; the bytes are `arena_pk_ctx`'s: no page copy).
  SE  the exact local top-512 of `cp_local_select_qk_tkg` (`_local`): visibility, -0.0 -> +0.0, the radix k-th
      (here 1-bit passes counted per row by `tensor_scalar_reduce`: the radix result is exact whatever its bits per
      pass), the lowest-index ties, `_compact_mm`'s one-hot matmul compaction and the merge candidates: sel / cand
      bitwise (every step is exact on the bitwise scores).
  AG  the candidate all-gather's stand-in (j91's `torch.cat([cand] * cp)`): this rank's candidates DMA'd into every
      rank slot of a private HBM buffer [cp, n, 2, 512] (8 writes), read back by the merge. Step 2 (`cp_site_cc_tkg`):
      the in-kernel TP all-gather instead. Each program DMAs its group's candidates into its half of a shared-HBM
      source [2 programs, rows, 2, 512]; once both programs' groups of a chunk (CC_CHUNK groups, 1: every group) are
      written, a `core_barrier` on the source, one `ncc.all_gather` over the replica groups of cp contiguous ranks of
      `world` (rank-major, as the XLA all-gather the level-2 site runs), a `core_barrier` on the result, and the
      group's merge reads its rows' cp rank slots from it. The merge of a group is admitted once its chunk landed,
      so the collective overlaps the next groups' scores and selections and the previous groups' attention.
  ME  `cp_merge_select_tkg` on the group's rows (keep exact: radix k-th + index tie lifting, this rank's slice).
  AT  `dsa_decode_tkg_lse_cp` per row PAIR, the instruction stream of one program of today's 4-row call (Bp = 2,
      program-local row b' = row % 2: the open pool's tail tokens on the partitions of today's position, which the
      denominators' rounding depends on), (idx, bias, orow) built from sel / keep as `_cp_args` (sel / keep read
      back from this call's own outputs in the attention's [p, (row, tile)] layout): o / stats bitwise.

Software pipeline (`SCHED`, `_run`): the stages are Python generators that yield between instruction groups (a radix
pass's counts / partition sum / update, a score chunk, half of an attention tile, every cross-engine hop of the
softmax), run as tasks admitted in dependency order (one score task over every request; a selection + merge task per
request once its scores are emitted; an attention task per row pair once its request's merge is emitted; a bounded
number of each in flight) and stepped round-robin: the scores of request j + 1 run beside the selection of request j
and the attention of request j - 1. The default NKI flow keeps program order on every engine
(neuronx/NOTES.md round 9), so the emission order IS the per-engine schedule; every lane is also skewed internally
(the score chunk i's transposes before chunk i - 1's matmuls, ...). The instructions and their operands are the
stages' own in every order: the outputs do not depend on SCHED. "serial" emits the lanes one after the other.

DMA forms (neuron/NOTES.md device-safety rules): the runtime-offset DMAs are the decode attention kernel's and gk24's
vector-offset SWDGE gathers ([128, 1] int32 offset tile per DMA written by `tensor_copy` right before it; pattern
[[ROW, 128], [1, ROW]] inside one row; indirect_dim 0; every id clamped; oob_mode error) and its scalar-offset HWDGE
tail reads; every other DMA is static (no stride-0 partition pattern, no dma_transpose, no runtime-offset write).
Integers: bitvec ops on int32 tiles for keys / thresholds / pages, every other integer below 2^24 through the fp32
ALU. Impl rev p40s1.1, step 2's entries p40s2.1 (the NKI compile cache keys on the entry's text and its module closure,
`neuron/nki_cache_key.py`: a new module; no served kernel's key moves).
"""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from .dsa_cp_select_nki import CP_BIG, IDX_BITS, IDX_RADIX, _bcast, _row_vals
from .dsa_decode_nki import KPOOL, NBLK, NCH, NEG, NTOK, ROW, TAIL_MASK, TR_BANK, _bcast_row, _gather_dge
from .dsa_decode_nki import NT as DNT
from .dsa_decode_nki import R as RL
from .dsa_front_nki import INF, PMAX, TOPK, _split3, radix_bits, radix_passes

IDX_H = 32  # indexer heads
IDX_D = 128  # indexer head dim
SC_T = 8  # `dsa_cp_select_nki.SC_T`: score columns per PSUM bank (4 at a 4-row request's 128 (row, head) columns)
SC_EPI = 4  # score chunks per x wts / head-sum instruction pair (16 columns: the same per-element arithmetic)
KB = 32  # key columns per gathered block: one 8 KiB pk row per partition (`dsa_cp_select_nki.PK_BLOCK`)
ROWK = KB * IDX_D  # one row of the pk_rows view: 32 pools x 128 bf16
RPP = TOPK // KB  # pk rows per arena page (16)
ARENA_SHIFT = 11  # log2(dsa.ARENA_PAGE): base_r >> (11 + log2 cp) = the extent's first local page
KT = TOPK // PMAX  # output slot k = KT kp + kt of the compaction (4); also the merge's candidates per rank and partition
HL = 64  # attention heads (all of the CP group's: cp x 8)
TIE_OFF = float(1 << (IDX_BITS + 1))  # the merge's non-tie index offset (2^21: above every tie threshold, exact)
PK_BUFS = 3  # gathered key blocks in flight (the gather of block i + 2 overlaps block i's transposes)
PK_PF = PK_BUFS - 1
AT_ROW_BUFS = 2  # attention gather buffers (16 KiB per partition each) per pair in flight: 2 x at_par, rotating
LT_BUFS = 6  # attention lat^T half-tile buffers (8 transposes each), rotating over the pairs in flight
# the emission schedule (`_run`): steps per turn of each task kind, and how many selection / attention-pair tasks may
# be in flight at once ("serial": every task alone, in dependency order)
SCHED = {"sc": 3, "se": 2, "at": 1, "se_par": 3, "at_par": 3}  # chosen on the CPU perf-sim at 24 x 786k (step 1)


def cp_site_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, debug=0):
    """glm-agentx-uc-c32 plan 40 step 1, the pipelined one-program site (impl rev p40s1.1, SCHED); see the module
    docstring. Bench only: no served path calls it."""
    return _site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, n, Pl, debug, SCHED)


def cp_site_serial_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, debug=0):
    """Plan 40 step 1 information arm (impl rev p40s1.1, "serial"): `cp_site_tkg` with its three lanes emitted one
    after the other (every score, then every selection and merge, then every attention pair): the same instructions,
    no cross-stage interleaving. Bench only."""
    return _site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, n, Pl, debug, "serial")


CC_CHUNK = 1  # plan 40 step 2: request groups per TP all-gather of the candidates (1: one per group, pipelined)
CC_PREFIX = "cp_site_cc"  # name prefix of the in-kernel-collective entries (`dsa.install_site_collective_detection`)


def cp_site_cc_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, debug=0):
    """glm-agentx-uc-c32 plan 40 step 2 (impl rev p40s2.1): `cp_site_tkg` with the candidates all-gathered over the
    rank's TP group in the kernel (ncc.all_gather over replica groups of cp contiguous ranks of `world`, rank order:
    the XLA all-gather's) in place of the stand-in, one collective per CC_CHUNK request groups (both programs' groups
    in one collective, `core_barrier`s around it); every other instruction is `cp_site_tkg`'s. The served level-3
    site (`dsa.cp_decode`)."""
    return _site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, n, Pl, debug, SCHED, world, CC_CHUNK)


def cp_site_cc_chunk_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, world, chunk, debug=0):
    """Plan 40 step 2, CPU perf-sim / tests only (impl rev p40s2.1): `cp_site_cc_tkg` with `chunk` request groups per
    all-gather (1: per group; the program's group count: once per site)."""
    return _site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, None, cp, n, Pl, debug, SCHED, world, chunk)


def cp_site_gin_tkg(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, gin, cp, n, Pl, debug=0):
    """Plan 40 step 1, CPU tests only (impl rev p40s1.1): `cp_site_tkg` whose merge reads the all-gathered candidates
    gin [cp, B, 2, 512] fp32 (an 8-rank emulation's) instead of the in-kernel stand-in."""
    return _site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, gin, cp, n, Pl, debug, SCHED)


class _Ctx:
    """The program's shared state while the lanes are emitted (trace time only)."""


def _psum_count(ones_b, cnt, shape):
    """Partition sum of the bf16 per-partition counts `cnt` (exact integers <= 256), on every partition (fp32 PSUM):
    `dsa_cp_select_nki._psum_count`."""
    ps = nl.ndarray(shape, dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=ones_b, moving=cnt, accumulate=False)
    return ps


def _drain(gen):
    for _ in gen:
        pass


def _run(c, sched):
    """Emit the program: the score task (every request, `_lane_sc`), per request a selection + merge task (`_seme`,
    admitted once the request's scores are emitted) and per row pair an attention task (`_at_pair`, admitted once its
    request's merge is emitted), at most sched["se_par"] / sched["at_par"] of each in flight, stepped round-robin
    (sched[kind] steps per turn): each engine's program order interleaves the tasks' independent instruction groups.
    "serial": the score task, then every selection + merge, then every attention pair, each alone."""
    se_q = list(range(c.Rp))
    me_q = list(range(c.Rp)) if c.chunk else []
    at_q = [(jl, qp) for jl in range(c.Rp) for qp in range(c.n // 2)]
    if sched == "serial":
        _drain(_lane_sc(c))
        for jl in se_q:
            _drain(_seme(c, jl) if not c.chunk else _se(c, jl))
        for jl in me_q:
            _drain(_me_task(c, jl))
        for jl, qp in at_q:
            _drain(_at_pair(c, c.b0 + jl * c.n + 2 * qp))
        return
    active = [[_lane_sc(c), sched["sc"], "sc"]]
    while active or se_q or me_q or at_q:
        n_se = sum(1 for t in active if t[2] == "se")
        while se_q and se_q[0] in c.sc_done and n_se < sched["se_par"]:
            jl = se_q.pop(0)
            active.append([_se(c, jl) if c.chunk else _seme(c, jl), sched["se"], "se"])
            n_se += 1
        while me_q and me_q[0] in c.gathered:  # (with a gather) a merge as soon as its chunk's candidates landed
            active.append([_me_task(c, me_q.pop(0)), sched["se"], "me"])
        n_at = sum(1 for t in active if t[2] == "at")
        while at_q and at_q[0][0] in c.me_done and n_at < sched["at_par"]:
            jl, qp = at_q.pop(0)
            active.append([_at_pair(c, c.b0 + jl * c.n + 2 * qp), sched["at"], "at"])
            n_at += 1
        kernel_assert(bool(active), "cp_site_tkg: no task can run (scheduler bug)")
        k_se = 0
        for t in list(active):
            w = t[1]
            if t[2] == "se":  # the oldest selection task first (its merge gates the next attention pairs)
                w = t[1] if k_se == 0 else sched.get("se_lo", t[1])
                k_se += 1
            for _ in range(w):
                try:
                    next(t[0])
                except StopIteration:
                    active.remove(t)
                    break


def _site(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, gin, cp, n, Pl, debug, sched, world=1, chunk=0):
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    B = q_idx.shape[0]
    NROW = pk_rows.shape[0]
    NR, W = lat_rows.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(cp > 1 and cp & (cp - 1) == 0, f"cp must be a power of two > 1, got {cp}")
    kernel_assert(n == 4 and B % (n * nprog) == 0, f"cp_site_tkg needs n 4 and B a multiple of {4 * nprog}: B {B}")
    kernel_assert(tuple(q_idx.shape) == (B, IDX_H, IDX_D) and tuple(wts.shape) == (B, IDX_H)
                  and tuple(base_r.shape) == (B,) and tuple(start.shape) == (B,),
                  f"q_idx [B, 32, 128], wts [B, 32], base_r / start [B]: {tuple(q_idx.shape)}, {tuple(wts.shape)}, "
                  f"{tuple(base_r.shape)}, {tuple(start.shape)}")
    kernel_assert(tuple(pk_rows.shape) == (NROW, ROWK) and NROW % RPP == 0,
                  f"pk_rows must be [16 npage, {ROWK}], got {tuple(pk_rows.shape)}")
    kernel_assert(tuple(qa.shape) == (B, HL, RL) and W == ROW,
                  f"qa [B, {HL}, {RL}], lat_rows [N, {ROW}]: {tuple(qa.shape)}, {tuple(lat_rows.shape)}")
    kernel_assert(Pl % (PMAX * KB) == 0 and TOPK < Pl <= PMAX * 256,
                  f"Pl must be a multiple of {PMAX * KB} in ({TOPK}, {PMAX * 256}], got {Pl}")
    kernel_assert(gin is None or tuple(gin.shape) == (cp, B, 2, TOPK),
                  f"gin must be [cp, B, 2, {TOPK}], got {None if gin is None else tuple(gin.shape)}")
    kernel_assert(chunk == 0 or (gin is None and world % cp == 0 and chunk >= 1),
                  f"the in-kernel all-gather needs groups of cp {cp} ranks in world {world} (chunk {chunk})")

    c = _Ctx()
    c.q, c.wts, c.pk_rows, c.base_r, c.start, c.qa, c.lat_rows, c.gin = q_idx, wts, pk_rows, base_r, start, qa, \
        lat_rows, gin
    c.cp, c.n, c.Pl, c.B, c.NR, c.debug = cp, n, Pl, B, NR, debug
    c.nprog, c.pid, c.world, c.chunk = nprog, pid, world, chunk
    c.grp = ncc.ReplicaGroup.from_partition_op(world, ncc.rg_partition_op.div, cp) if chunk else None
    c.se_done, c.gathered, c.cc_src, c.cc_dst = set(), {}, {}, {}
    c.R = B // n
    c.Rp = c.R // nprog  # requests per program
    c.Bp = B // nprog  # rows per program
    c.b0 = pid * c.Bp  # the program's first row
    c.NT = Pl // PMAX
    c.NB = c.NT // KB  # key blocks per request
    c.npage = NROW // RPP

    c.o_lat = nl.ndarray((B, HL, RL), dtype=bf16, buffer=nl.shared_hbm)
    c.stats = nl.ndarray((2, B * HL), dtype=f32, buffer=nl.shared_hbm)
    c.sel_out = nl.ndarray((B, TOPK), dtype=i32, buffer=nl.shared_hbm)
    c.keep_out = nl.ndarray((B, TOPK), dtype=f32, buffer=nl.shared_hbm)
    if debug:
        c.cand_out = nl.ndarray((B, 2, TOPK), dtype=f32, buffer=nl.shared_hbm)
        c.sc_out = nl.ndarray((B, Pl), dtype=f32, buffer=nl.shared_hbm)

    _prologue(c)
    c.S, c.gbuf, c.sc_done, c.me_done = {}, {}, set(), set()
    # buffer rotation safety (program order defines every read): a pair's gather buffers are reused only by a pair
    # admitted after it finished emitting (2 per pair in flight); a lat^T half buffer is read by its pair's next step,
    # before LT_BUFS further halves can be copied
    at_par = 1 if sched == "serial" else sched["at_par"]
    kernel_assert(sched == "serial" or LT_BUFS > sched["at_par"] * sched["at"],
                  f"cp_site_tkg: LT_BUFS {LT_BUFS} must exceed at_par x at ({sched})")
    c.at_bufs = AT_ROW_BUFS * at_par
    c.gbufs = [nl.ndarray((PMAX, DNT, ROW), dtype=bf16, buffer=nl.sbuf) for _ in range(c.at_bufs)]
    c.lbufs = [nl.ndarray((PMAX, TR_BANK, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(LT_BUFS)]
    c.n_grow = 0  # attention rows gathered so far (gather buffer rotation)
    c.n_half = 0  # attention half tiles transposed so far (lat^T buffer rotation)
    _run(c, sched)
    outs = (c.o_lat, c.stats, c.sel_out, c.keep_out)
    if debug:
        outs = outs + (c.cand_out, c.sc_out)
    return outs


def _prologue(c):
    """The program's constants and per-row values (exact): the select kernel's (ones, the strictly triangular ones,
    the compaction's iotas, g0, the 1-bit radix steps, rank / vlim / wts on every partition), the gk24 block rows of
    each request, the attention's ones row, the requests' indexer queries."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    n, NT, NB, Rp, Bp, b0, cp = c.n, c.NT, c.NB, c.Rp, c.Bp, c.b0, c.cp

    # the requests' indexer queries [(row, head), d] (issued first: no dependency)
    c.q_sb = []
    for jl in range(Rp):
        t = nl.ndarray((n * IDX_H, IDX_D), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=c.q.ap(pattern=[[IDX_D, n * IDX_H], [1, IDX_D]], offset=(b0 + jl * n) * IDX_H * IDX_D))
        c.q_sb.append(t)

    ones_b = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # `dsa_cp_select_nki._consts`
    nisa.memset(dst=ones_b, value=1.0)
    c.ones_b = ones_b
    ustrict = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # [p', p] = 1 iff p' < p: exclusive prefix
    nisa.affine_select(dst=ustrict, pattern=[[1, PMAX]], channel_multiplier=-1, on_true_tile=ones_b,
                       on_false_value=0.0, cmp_op=nl.greater, offset=0)
    c.ustrict = ustrict
    kio = nl.ndarray((PMAX, KT, PMAX), dtype=f32, buffer=nl.sbuf)  # [., kt, kp] = KT kp + kt
    nisa.iota(dst=kio, pattern=[[1, KT], [KT, PMAX]], offset=0, channel_multiplier=0)
    c.kio = kio
    kk = nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.sbuf)  # [kp, kt] = KT kp + kt
    nisa.iota(dst=kk, pattern=[[1, KT]], offset=0, channel_multiplier=KT)
    c.kk = kk
    pcol = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=pcol, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    c.pcol = pcol
    tio = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)  # [., t] = t
    nisa.iota(dst=tio, pattern=[[1, NT]], offset=0, channel_multiplier=0)
    c.tio = tio
    # g0(l) = l + (l >> 9) * (cp - 1) * 512, l = p * NT + t (exact: < 2^24)
    li = nl.ndarray((PMAX, NT), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=li, pattern=[[1, NT]], offset=0, channel_multiplier=NT)
    pg = nl.ndarray((PMAX, NT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg, data=li, op0=nl.right_shift, operand0=9, engine=vec)
    g0 = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=g0, data=pg, op0=nl.multiply, operand0=float((cp - 1) * TOPK), engine=vec)
    nisa.tensor_tensor(dst=g0, data1=g0, data2=li, op=nl.add, engine=vec)
    c.g0 = g0
    # the 1-bit radix passes' steps: column k = 1 << sh_k (int32 bitvec shifts of an iota of ones)
    passes = radix_passes(1)
    one_i = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=one_i, pattern=[[1, 1]], offset=1, channel_multiplier=0)
    st1 = nl.ndarray((PMAX, len(passes)), dtype=i32, buffer=nl.sbuf)
    for k, (_, sh) in enumerate(passes):
        nisa.tensor_scalar(dst=st1[:, k:k + 1], data=one_i, op0=nl.left_shift, operand0=sh, engine=vec)
    c.st1 = st1
    # the merge's per-m radix steps (`dsa_cp_select_nki._kth`'s iotas) and index-tie thresholds' steps
    c.steps = {}
    ones_row = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)  # the attention's broadcast stationary
    nisa.memset(dst=ones_row, value=1.0)
    c.ones_row = ones_row

    # per-row values of the program's rows on every partition (exact `_bcast`)
    rrow, vrow = _row_vals(c.base_r, c.start, c.B, Bp, b0, cp)
    c.vb = _bcast(vrow, Bp, ones_b)  # vlim
    c.rb = _bcast(rrow, Bp, ones_b)  # rank
    w_row = nl.ndarray((1, Bp * IDX_H), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_row, src=c.wts.ap(pattern=[[Bp * IDX_H, 1], [1, Bp * IDX_H]], offset=b0 * IDX_H))
    c.wb = _bcast(w_row, Bp * IDX_H, ones_b)  # [128, (row, head)]

    # gk24's block rows: request jl, block kb, partition p -> min(b0_j + (l >> 9), npage - 1) x 16 + ((l & 511) >> 5),
    # l = p NT + 32 kb, b0_j = base_r[j n] >> (11 + log2 cp) (fp32 below 2^24: exact)
    sh = ARENA_SHIFT + cp.bit_length() - 1
    b_i = nl.ndarray((1, Rp), dtype=i32, buffer=nl.sbuf)  # base_r[j n] of the program's requests
    nisa.dma_copy(dst=b_i, src=c.base_r.ap(pattern=[[c.B, 1], [n, Rp]], offset=b0))
    p_i = nl.ndarray((1, Rp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=p_i, data=b_i, op0=nl.right_shift, operand0=sh, engine=vec)
    p_f = nl.ndarray((1, Rp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p_f, src=p_i, engine=vec)
    pgb = _bcast(p_f, Rp, ones_b)  # [128, Rp]
    lb = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=lb, pattern=[[KB, NB]], offset=0, channel_multiplier=NT)
    pg_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg_i, data=lb, op0=nl.right_shift, operand0=9, engine=vec)
    lo_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=lb, op0=nl.bitwise_and, operand0=TOPK - 1, engine=vec)
    ri_i = nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ri_i, data=lo_i, op0=nl.right_shift, operand0=5, engine=vec)
    pg_f = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pg_f, src=pg_i, engine=vec)
    ri_f = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ri_f, src=ri_i, engine=vec)
    rows_f = nl.ndarray((PMAX, Rp, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=rows_f, data1=pgb.expand_dim(2).broadcast(2, NB), data2=pg_f.expand_dim(1).broadcast(1, Rp),
                       op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=rows_f, data=rows_f, op0=nl.minimum, operand0=float(c.npage - 1), op1=nl.multiply,
                       operand1=float(RPP), engine=vec)
    nisa.tensor_tensor(dst=rows_f, data1=rows_f, data2=ri_f.expand_dim(1).broadcast(1, Rp), op=nl.add, engine=vec)
    rows_i = nl.ndarray((PMAX, Rp, NB), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rows_i, src=rows_f, engine=vec)
    c.rows_i = rows_i
    _att_rows(c)


def _att_rows(c):
    """`dsa_decode_nki._cp_args`' base_r / start part for every row of the program at once (the same bitvec / fp32-ALU
    instructions on [1, Bp] tiles, exact): c.att_rb [128, 2 Bp] (the extent's first physical pool row | the open pool's
    visible token count on this rank, on every partition), c.att_orow [1, Bp] int32 (the open pool's clamped physical
    row), c.att_tail [128, Bp] fp32 (the tail block's mask of each row at its pair position b' = row % 2: partition p
    holds token p & 3 of pair row p >> 2: 0 kept, -NEG dropped)."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    cp, Bp, b0 = c.cp, c.Bp, c.b0
    lg = cp.bit_length() - 1
    last = float(c.NR - 1)
    b_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_i, src=c.base_r.ap(pattern=[[c.B, 1], [1, Bp]], offset=b0))
    s_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s_i, src=c.start.ap(pattern=[[c.B, 1], [1, Bp]], offset=b0))

    def iop(src, op, v):
        t = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t, data=src, op0=op, operand0=v, engine=vec)
        return t

    rk = iop(b_i, nl.bitwise_and, cp - 1)
    pb = iop(iop(b_i, nl.right_shift, 11 + lg), nl.left_shift, 9)
    p1 = iop(s_i, nl.add, 1.0)  # start + 1 (fp32 ALU: exact)
    op_ = iop(p1, nl.right_shift, 2)
    pg = iop(op_, nl.right_shift, 9)  # (4 op) >> 11
    own = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=own, data1=iop(pg, nl.bitwise_and, cp - 1), data2=rk, op=nl.equal, engine=vec)
    tr = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)  # pb + ((pg >> lg) << 9) + (op & 511)
    nisa.tensor_tensor(dst=tr, data1=iop(iop(pg, nl.right_shift, lg), nl.left_shift, 9),
                       data2=iop(op_, nl.bitwise_and, TAIL_MASK), op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=tr, data1=tr, data2=pb, op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=tr, data1=tr, data2=own, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=tr, data=tr, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=last, engine=vec)
    orow = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=orow, src=tr, engine=vec)
    row = nl.ndarray((1, 2 * Bp), dtype=f32, buffer=nl.sbuf)  # [pb | tail count]
    nisa.tensor_copy(dst=row[:, 0:Bp], src=pb, engine=vec)
    nisa.tensor_tensor(dst=row[:, Bp:2 * Bp], data1=iop(p1, nl.bitwise_and, KPOOL - 1), data2=own, op=nl.multiply,
                       engine=vec)
    rb = _bcast_row(row, 2 * Bp, c.ones_b[0:1, :])  # [128, 2 Bp] on every partition
    # the tail block: partition p holds token p & 3 of pair row p >> 2 (`_cp_args`' tk at the row's pair position)
    pi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pqi = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)  # [p >> 2 | p & 3]
    nisa.tensor_scalar(dst=pqi[:, 0:1], data=pi, op0=nl.right_shift, operand0=2, engine=vec)
    nisa.tensor_scalar(dst=pqi[:, 1:2], data=pi, op0=nl.bitwise_and, operand0=KPOOL - 1, engine=vec)
    pq = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pq, src=pqi, engine=vec)
    bci = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)  # [., r] = r & 1: the row's position in its pair
    nisa.iota(dst=bci, pattern=[[1, Bp]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=bci, data=bci, op0=nl.bitwise_and, operand0=1, engine=vec)
    bcol = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bcol, src=bci, engine=vec)
    tk = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tk, data=bcol, op0=nl.equal, operand0=pq[:, 0:1], engine=vec)
    tl_ = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # (p & 3) < count
    nisa.tensor_scalar(dst=tl_, data=rb[:, Bp:2 * Bp], op0=nl.greater, operand0=pq[:, 1:2], engine=vec)
    nisa.tensor_tensor(dst=tk, data1=tk, data2=tl_, op=nl.multiply, engine=vec)
    tail = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tail, data=tk, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG, engine=vec)
    c.att_rb, c.att_orow, c.att_tail = rb, orow, tail


# ------------------------------------------------------------------------------------------------ lane 1: scores


def _lane_sc(c):
    """Every request's local scores S [128, n, NT] fp32 (`dsa_cp_select_nki._scores` per element), one 4-column chunk
    per step, skewed: step i issues chunk i's transposes and PSUM copy, chunk i - 1's matmuls, chunk i - 2's relu and
    chunk i - 3's weights and head sum (each engine's next instruction depends on work issued a step earlier); the
    key blocks are gathered PK_PF blocks ahead into PK_BUFS rotating buffers."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, ten = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    n, NT, NB, Rp = c.n, c.NT, c.NB, c.Rp
    BH = n * IDX_H
    TB = max(1, min(SC_T, 512 // BH))
    chunks = [(jl, kb, t0) for jl in range(Rp) for kb in range(NB) for t0 in range(kb * KB, (kb + 1) * KB, TB)]
    blocks = [(jl, kb) for jl in range(Rp) for kb in range(NB)]
    pkb = [nl.ndarray((PMAX, KB, IDX_D), dtype=bf16, buffer=nl.sbuf) for _ in range(PK_BUFS)]
    issued = [0]

    def gather_upto(m):  # blocks [issued, m) into their rotating buffers (block i: pkb[i % PK_BUFS])
        while issued[0] < min(m, len(blocks)):
            i = issued[0]
            jl, kb = blocks[i]
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)  # this DMA's own offset tile
            nisa.tensor_copy(dst=vi, src=c.rows_i[:, jl, kb:kb + 1], engine=nisa.engine.gpsimd)
            nisa.dma_copy(dst=pkb[i % PK_BUFS].reshape((PMAX, ROWK)),
                          src=c.pk_rows.ap(pattern=[[ROWK, PMAX], [1, ROWK]], offset=0, vector_offset=vi,
                                           indirect_dim=0))
            issued[0] += 1

    qT, S, st, epi = {}, {}, {}, {}
    gather_upto(PK_PF)
    last = {jl: max(i for i, ch in enumerate(chunks) if ch[0] == jl) for jl in range(Rp)}
    for i in range(len(chunks) + 3):
        if i < len(chunks):  # chunk i: its transposes and their PSUM copy
            jl, kb, t0 = chunks[i]
            if t0 == kb * KB:
                gather_upto(jl * NB + kb + PK_PF + 1)
            if kb == 0 and t0 == 0:  # the request's q^T and score tile
                ps_q = nl.ndarray((IDX_D, BH), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_q, data=c.q_sb[jl], engine=ten)
                qt = nl.ndarray((IDX_D, BH), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qt, src=ps_q, engine=act)
                qT[jl] = qt
                S[jl] = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
            pk_sb = pkb[(jl * NB + kb) % PK_BUFS]
            tn = min(TB, (kb + 1) * KB - t0)
            pt = nl.ndarray((IDX_D, TB, PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(tn):
                nisa.nc_transpose(dst=pt[:, k, :], data=pk_sb[:, t0 - kb * KB + k, :], engine=ten)
            kT = nl.ndarray((IDX_D, TB, PMAX), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kT[:, 0:tn, :], src=pt[:, 0:tn, :], engine=act)
            st[i] = dict(kT=kT, tn=tn)
        if 0 <= i - 1 < len(chunks):  # chunk i - 1: the score matmuls [pools, (row, head)]
            e = st[i - 1]
            jl = chunks[i - 1][0]
            ps = nl.ndarray((PMAX, TB, BH), dtype=f32, buffer=nl.psum)
            for k in range(e["tn"]):
                nisa.nc_matmul(dst=ps[:, k, :], stationary=e["kT"][:, k, :], moving=qT[jl])
            e["ps"] = ps
        if 0 <= i - 2 < len(chunks):  # chunk i - 2: relu(s 128^-0.5) on ScalarE, into its epilogue group's tile
            e = st[i - 2]
            g = (i - 2) // SC_EPI
            if (i - 2) % SC_EPI == 0:
                epi[g] = nl.ndarray((PMAX, SC_EPI * TB, BH), dtype=f32, buffer=nl.sbuf)
            k0 = ((i - 2) % SC_EPI) * TB
            nisa.activation(dst=epi[g][:, k0:k0 + e["tn"], :], op=nl.relu, data=e["ps"][:, 0:e["tn"], :],
                            scale=IDX_D ** -0.5)
        if 0 <= i - 3 < len(chunks) and ((i - 3) % SC_EPI == SC_EPI - 1 or i - 3 == len(chunks) - 1):
            # the epilogue group of chunk i - 3 (SC_EPI chunks of one request, contiguous columns): x wts and the
            # 32-head sum on VectorE over its 16 columns at once
            g = (i - 3) // SC_EPI
            ids = list(range(g * SC_EPI, i - 2))
            for i2 in ids:
                st.pop(i2)
            jl, kb, t0 = chunks[ids[0]]
            tn = sum(min(TB, (chunks[i2][1] + 1) * KB - chunks[i2][2]) for i2 in ids)
            r = epi.pop(g)
            wj = c.wb[:, jl * n * IDX_H:(jl + 1) * n * IDX_H]
            nisa.tensor_tensor(dst=r[:, 0:tn, :], data1=r[:, 0:tn, :], data2=wj.expand_dim(1).broadcast(1, tn),
                               op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=S[jl][:, 0:n, t0:t0 + tn].permute((0, 2, 1)),
                               data=r[:, 0:tn, :].reshape((PMAX, tn, n, IDX_H)), op=nl.add, axis=3)
            if ids[-1] == last[jl]:
                if c.debug:
                    nisa.dma_copy(dst=c.sc_out.ap(pattern=[[NT, PMAX], [c.Pl, n], [1, NT]],
                                                  offset=(c.b0 + jl * n) * c.Pl), src=S[jl])
                c.S[jl] = S.pop(jl)
                c.sc_done.add(jl)
        yield


# ------------------------------------------------------------------------------------------------ lane 2: select + merge


def _seme(c, jl):
    """Generator: request jl's local selection, compaction and candidates, the stand-in all-gather, the merge."""
    yield from _se(c, jl)
    yield from _me(c, jl)
    c.me_done.add(jl)


def _me_task(c, jl):
    """Generator (with the in-kernel all-gather): request jl's merge, once its chunk's candidates are gathered."""
    yield from _me(c, jl)
    c.me_done.add(jl)


def _cc_gather(c, k):
    """Plan 40 step 2: chunk k's TP all-gather (both programs' candidates of the chunk's request groups, written to
    the shared source by `_se`): a core barrier on the source (both programs' halves written), the collective over
    the rank's TP group (rank-major: slot r = TP rank r, as the XLA all-gather), a core barrier on the result (both
    programs read every rank's slots of their rows)."""
    src = c.cc_src[k]
    nisa.core_barrier(data=src, cores=(0, 1))
    rows_k = src.shape[1]
    dst = nl.ndarray((c.cp * c.nprog, rows_k, 2, TOPK), dtype=nl.float32, buffer=nl.shared_hbm)
    ncc.all_gather(srcs=[src.reshape((c.nprog * rows_k, 2 * TOPK))],
                   dsts=[dst.reshape((c.cp * c.nprog * rows_k, 2 * TOPK))], replica_group=c.grp, collective_dim=0)
    nisa.core_barrier(data=dst, cores=(0, 1))
    c.cc_dst[k] = dst
    for jl in _chunk_groups(c, k):
        c.gathered[jl] = k


def _chunk_groups(c, k):
    return list(range(k * c.chunk, min((k + 1) * c.chunk, c.Rp)))


def _kth1(c, vals, n, NT):
    """Generator -> the exact TOPK-th largest of vals [128, n, NT] per row as int32 [128, n] (its fp32 bits on every
    partition): `dsa_cp_select_nki._kth`'s result (a sign pass, then 1-bit radix passes over the order key), the
    per-partition counts of each pass taken per row by one `tensor_scalar_reduce` (compare + free-axis sum: exact
    integers <= NT) instead of a compare tile and a reduce. Yields around each pass's TensorE partition sum."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    junk = nl.ndarray((PMAX, NT), dtype=bf16, buffer=nl.sbuf)
    c0 = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    for b in range(n):
        nisa.tensor_scalar_reduce(dst=junk, data=vals[:, b, :], op0=nl.greater_equal, operand0=0.0,
                                  reduce_op=nl.add, reduce_res=c0[:, b:b + 1])
    yield
    ps0 = _psum_count(c.ones_b, c0, (PMAX, n))
    yield
    L = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)  # 0 if count(vals >= 0) >= TOPK else -1 (image of INT_MIN)
    nisa.tensor_scalar(dst=L, data=ps0, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract, operand1=1.0,
                       engine=vec)
    for k, (m, sh) in enumerate(radix_passes(1)):
        thr = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=thr, data1=L, data2=c.st1[:, k:k + 1].broadcast(1, n), op=nl.bitwise_xor, engine=vec)
        thf = thr.view(f32)
        cnt = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
        for b in range(n):
            nisa.tensor_scalar_reduce(dst=junk, data=vals[:, b, :], op0=nl.greater_equal, operand0=thf[:, b:b + 1],
                                      reduce_op=nl.add, reduce_res=cnt[:, b:b + 1])
        yield
        pc = _psum_count(c.ones_b, cnt, (PMAX, n))
        yield
        dig = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)  # (count >= TOPK) << sh: 0 or 2^sh (exact in fp32)
        nisa.tensor_scalar(dst=dig, data=pc, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.multiply,
                           operand1=float(1 << sh), engine=vec)
        nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
    return L


def _kth_t(c, vals, n, NT, bits):
    """Generator -> `dsa_cp_select_nki._kth(vals, n, NT, ones_b, bits)` itself (the merge's radix: thresholds
    L ^ (c << sh), c = 1 .. 2^m - 1, per pass), yielding around each pass's TensorE partition sum."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    ge0 = nl.ndarray((PMAX, n, NT), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ge0, data=vals, op0=nl.greater_equal, operand0=0.0, engine=vec)
    c0 = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=c0, op=nl.add, data=ge0, axis=2)
    ps0 = _psum_count(c.ones_b, c0, (PMAX, n))
    yield
    L = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=L, data=ps0, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract, operand1=1.0,
                       engine=vec)
    passes = radix_passes(bits)
    for m, sh in passes:
        if m not in c.steps:
            cm = nl.ndarray((PMAX, (1 << m) - 1), dtype=i32, buffer=nl.sbuf)
            nisa.iota(dst=cm, pattern=[[1, (1 << m) - 1]], offset=1, channel_multiplier=0)
            c.steps[m] = cm
    for m, sh in passes:
        T = (1 << m) - 1
        stp = nl.ndarray((PMAX, T), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=stp, data=c.steps[m], op0=nl.left_shift, operand0=sh, engine=vec)
        thr = nl.ndarray((PMAX, n, T), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=thr, data1=L.expand_dim(2).broadcast(2, T), data2=stp.expand_dim(1).broadcast(1, n),
                           op=nl.bitwise_xor, engine=vec)
        cnt = nl.ndarray((PMAX, n, T), dtype=bf16, buffer=nl.sbuf)
        ge = nl.ndarray((PMAX, n, T, NT), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ge, data1=vals.expand_dim(2).broadcast(2, T),
                           data2=thr.view(f32).expand_dim(3).broadcast(3, NT), op=nl.greater_equal, engine=vec)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=ge, axis=3)
        yield
        pc = _psum_count(c.ones_b, cnt, (PMAX, n, T))
        yield
        sat = nl.ndarray((PMAX, n, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sat, data=pc, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
        dig = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dig, op=nl.add, data=sat, axis=2)
        nisa.tensor_scalar(dst=dig, data=dig, op0=nl.left_shift, operand0=sh, engine=vec)
        nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
    return L


def _se(c, jl):
    """Generator: request jl's local selection (`dsa_cp_select_nki._local` on its n rows: sel / cand bitwise), its
    compaction and candidates (`_compact_mm`), the candidates' stand-in all-gather into a private HBM buffer."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    n, NT, cp = c.n, c.NT, c.cp
    r0 = jl * n
    brow = c.b0 + r0
    S = c.S.pop(jl)
    vbj = c.vb[:, r0:r0 + n]
    vis = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=vis, data1=c.g0.expand_dim(1).broadcast(1, n), data2=vbj.expand_dim(2).broadcast(2, NT),
                       op=nl.less, engine=vec)
    cv = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)  # visible pools per partition (<= NT: exact)
    nisa.tensor_reduce(dst=cv, op=nl.add, data=vis, axis=2)
    pn = _psum_count(c.ones_b, cv, (PMAX, n))  # nloc on every partition
    yield
    small = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # nloc <= 512: keep every visible pool
    nisa.tensor_scalar(dst=small, data=pn, op0=nl.less_equal, operand0=float(TOPK), engine=vec)
    lim = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # +inf visible, -inf not
    nisa.tensor_scalar(dst=lim, data=vis, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vals = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # min(S + 0.0, lim): -0.0 -> +0.0, -inf hidden
    nisa.scalar_tensor_tensor(dst=vals, data=S, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=lim)
    L = yield from _kth1(c, vals, n, NT)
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
    nisa.tensor_copy(dst=cnts[:, 1, :], src=eqs[:, :, NT - 1], engine=nisa.engine.scalar)
    pgt = _psum_count(c.ones_b, cnts[:, 0, :], (PMAX, n))  # #(s > kth) on every partition
    pe = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)  # ties on the partitions before p
    nisa.nc_matmul(dst=pe, stationary=c.ustrict, moving=cnts[:, 1, :], accumulate=False)
    yield
    need = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
    nisa.tensor_scalar(dst=need, data=pgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    npe = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # need - (ties on the partitions before p)
    nisa.tensor_tensor(dst=npe, data1=need, data2=pe, op=nl.subtract, engine=vec)
    rank = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # eq & (eqs + pe <= need): exact integers
    nisa.tensor_tensor(dst=rank, data1=eqs, data2=npe.expand_dim(2).broadcast(2, NT), op=nl.less_equal, engine=vec)
    nisa.tensor_tensor(dst=rank, data1=rank, data2=eq, op=nl.multiply, engine=vec)
    pick = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pick, data1=gt, data2=rank, op=nl.add, engine=vec)
    dv = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # final = pick + small * (vis - pick)
    nisa.tensor_tensor(dst=dv, data1=vis, data2=pick, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=dv, data1=dv, data2=small.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
    final = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=final, data1=pick, data2=dv, op=nl.add, engine=vec)
    yield
    # the scores' exact bf16 split (the candidates' one-hot gather)
    parts = [nl.ndarray((PMAX, n, NT), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, S, nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf))
    yield
    ci = yield from _compact(c, final, seg, parts, c.rb[:, r0:r0 + n], brow, n, NT)
    if c.chunk:  # plan 40 step 2: into the chunk's shared source [programs, chunk rows, 2, 512]; the chunk's last
        # group (in emission order, the same on both programs) issues its TP all-gather
        k, i = jl // c.chunk, jl % c.chunk
        if k not in c.cc_src:
            rows_k = len(_chunk_groups(c, k)) * n
            c.cc_src[k] = nl.ndarray((c.nprog, rows_k, 2, TOPK), dtype=f32, buffer=nl.shared_hbm)
        src = c.cc_src[k]
        rows_k = src.shape[1]
        nisa.dma_copy(dst=src.ap(pattern=[[KT, PMAX], [2 * TOPK, n], [TOPK, 2], [1, KT]],
                                 offset=(c.pid * rows_k + i * n) * 2 * TOPK), src=ci)
        c.se_done.add(jl)
        if all(g in c.se_done for g in _chunk_groups(c, k)):
            _cc_gather(c, k)
    elif c.gin is None:  # the candidate all-gather's stand-in (j91's torch.cat([cand] * cp)): every rank slot
        gb = nl.ndarray((cp, n, 2, TOPK), dtype=f32, buffer=nl.private_hbm)
        for r in range(cp):
            nisa.dma_copy(dst=gb.ap(pattern=[[KT, PMAX], [2 * TOPK, n], [TOPK, 2], [1, KT]], offset=r * n * 2 * TOPK),
                          src=ci)
        c.gbuf[jl] = gb
    if c.debug:
        nisa.dma_copy(dst=c.cand_out.ap(pattern=[[KT, PMAX], [2 * TOPK, n], [TOPK, 2], [1, KT]], offset=brow * 2 * TOPK),
                      src=ci)
    yield


def _compact(c, final, seg, parts, rbj, brow, n, NT):
    """Generator -> ci [128, n, 2, KT] fp32 (the merge candidates (score, global index) of the rows' output slots):
    `dsa_cp_select_nki._compact_mm` on one request's rows (its CUM of its own), sel written to sel_out rows
    [brow, brow + n)."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    cp = c.cp
    NC = NT + 4  # CUM columns: inclusive pick counts along t | Cx lo | Cx hi | partition | 1
    CUM = nl.ndarray((PMAX, n, NC), dtype=bf16, buffer=nl.sbuf)
    act = nisa.engine.scalar  # exact copies (integer values <= 512: exact in bf16 / fp32) off VectorE
    nisa.memset(dst=CUM[:, :, NT + 3:NT + 4], value=1.0, engine=pool)
    nisa.tensor_copy(dst=CUM[:, :, NT + 2:NT + 3], src=c.pcol.expand_dim(1).broadcast(1, n), engine=act)
    cumf = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # inclusive pick count along t
    nisa.tensor_tensor_scan(dst=cumf.reshape((PMAX, n * NT)), data0=seg.reshape((PMAX, n * NT)),
                            data1=final.reshape((PMAX, n * NT)), initial=0.0, op0=nl.multiply, op1=nl.add)
    nisa.tensor_copy(dst=CUM[:, 0:n, 0:NT], src=cumf, engine=act)
    cnt = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt, src=cumf[:, :, NT - 1], engine=act)
    px = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=px, stationary=c.ustrict, moving=cnt, accumulate=False)
    yield
    cx = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # exclusive prefix of the picks (<= 512)
    nisa.tensor_copy(dst=cx, src=px, engine=act)
    ci_ = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # inclusive
    nisa.tensor_tensor(dst=ci_, data1=cx, data2=cnt, op=nl.add, engine=vec)
    cxi = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cxi, src=cx, engine=vec)
    hi_i = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi_i, data=cxi, op0=nl.right_shift, operand0=8, engine=vec)
    lo_i = nl.ndarray((PMAX, n), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lo_i, data=cxi, op0=nl.bitwise_and, operand0=255, engine=vec)
    nisa.tensor_copy(dst=CUM[:, 0:n, NT + 1], src=hi_i, engine=vec)
    nisa.tensor_copy(dst=CUM[:, 0:n, NT], src=lo_i, engine=vec)
    # one-hot [p, r, kt, kp] = (k >= Cx[p]) - (k >= Ci[p]), k = KT kp + kt
    k_b = c.kio.expand_dim(1).broadcast(1, n)
    ge0 = nl.ndarray((PMAX, n, KT, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ge0, data1=k_b, data2=cx.expand_dim(2).expand_dim(3).broadcast(2, KT).broadcast(3, PMAX),
                       op=nl.greater_equal, engine=vec)
    ge1 = nl.ndarray((PMAX, n, KT, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ge1, data1=k_b, data2=ci_.expand_dim(2).expand_dim(3).broadcast(2, KT).broadcast(3, PMAX),
                       op=nl.greater_equal, engine=vec)
    oh = nl.ndarray((PMAX, n, KT, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=oh, data1=ge0, data2=ge1, op=nl.subtract, engine=vec)
    yield
    # the owner's [Cx lo, Cx hi, p, 1] per slot, then the pick's column
    ex = nl.ndarray((PMAX, KT, n, 4), dtype=f32, buffer=nl.psum)
    for r in range(n):
        for kt in range(KT):
            nisa.nc_matmul(dst=ex[:, kt, r, :], stationary=oh[:, r, kt, :], moving=CUM[:, r, NT:NT + 4],
                           accumulate=False)
    yield
    exs = nl.ndarray((PMAX, KT, n, 4), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=exs, src=ex, engine=act)
    loc = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)  # k - Cx of the owner
    nisa.scalar_tensor_tensor(dst=loc, data=exs[:, :, :, 1], op0=nl.multiply, operand0=-256.0, op1=nl.subtract,
                              operand1=exs[:, :, :, 0])
    nisa.tensor_tensor(dst=loc, data1=loc, data2=c.kk.expand_dim(2).broadcast(2, n), op=nl.add, engine=vec)
    tcnt = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, NT), dtype=bf16, buffer=nl.sbuf)
    for r in range(n):
        for kt in range(KT):
            g_ps = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=g_ps, stationary=oh[:, r, kt, :], moving=CUM[:, r, 0:NT], accumulate=False)
            nisa.tensor_scalar_reduce(dst=junk, data=g_ps, op0=nl.less_equal, operand0=loc[:, kt, r:r + 1],
                                      reduce_op=nl.add, reduce_res=tcnt[:, kt, r:r + 1])
        yield
    idf = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)  # (valid ? p NT + t + 1 : 0) - 1
    nisa.scalar_tensor_tensor(dst=idf, data=exs[:, :, :, 2], op0=nl.multiply, operand0=float(NT), op1=nl.add,
                              operand1=tcnt)
    nisa.tensor_scalar(dst=idf, data=idf, op0=nl.add, operand0=1.0, engine=vec)
    nisa.tensor_tensor(dst=idf, data1=idf, data2=exs[:, :, :, 3], op=nl.multiply, engine=vec)
    out_i = nl.ndarray((PMAX, n, KT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=out_i, data=idf.permute((0, 2, 1)), op0=nl.subtract, operand0=1.0, engine=vec)
    nisa.dma_copy(dst=c.sel_out.ap(pattern=[[KT, PMAX], [TOPK, n], [1, KT]], offset=brow * TOPK), src=out_i)
    yield
    # ---- the merge candidates (score, global index) of every output slot (issue #21)
    cs = nl.ndarray((PMAX, KT, n), dtype=f32, buffer=nl.sbuf)
    for r in range(n):
        for kt in range(KT):
            s_ps = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.psum)  # the owner partition's scores along t
            for k3 in range(3):
                nisa.nc_matmul(dst=s_ps, stationary=oh[:, r, kt, :], moving=parts[k3][:, r, :], accumulate=k3 > 0)
            prod = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)  # (t == column) * score, summed: the score
            nisa.scalar_tensor_tensor(dst=prod, data=c.tio, op0=nl.equal, operand0=tcnt[:, kt, r:r + 1],
                                      op1=nl.multiply, operand1=s_ps, reduce_op=nl.add,
                                      reduce_res=cs[:, kt, r:r + 1])
        yield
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
    nisa.tensor_scalar(dst=r512, data=rbj, op0=nl.multiply, operand0=float(TOPK), engine=vec)
    nisa.tensor_tensor(dst=gj, data1=gj, data2=r512.expand_dim(2).broadcast(2, KT), op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=gj, data=gj, op0=nl.subtract, operand0=CP_BIG, engine=vec)  # valid (gj - BIG) + BIG
    nisa.tensor_tensor(dst=gj, data1=gj, data2=valid.permute((0, 2, 1)), op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=ci[:, :, 1, :], data=gj, op0=nl.add, operand0=CP_BIG, engine=vec)
    return ci


def _me(c, jl):
    """Generator: request jl's merge (`dsa_cp_select_nki.cp_merge_select_tkg` on its n rows of the all-gathered
    candidates, this rank's slice: keep bitwise), written to keep_out rows."""
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    n, cp = c.n, c.cp
    r0 = jl * n
    brow = c.b0 + r0
    U = TOPK // PMAX  # candidates of one rank per partition (4)
    NT = cp * U

    def load(which):  # X[p, b, r, u] = g[r, b, which, 4 p + u]
        t = nl.ndarray((PMAX, n, cp, U), dtype=f32, buffer=nl.sbuf)
        for b in range(n):
            if c.chunk:  # rank r's candidates of program-local row (pid, i n + b) of chunk k
                k, i = c.gathered[jl], jl % c.chunk
                dst = c.cc_dst[k]
                rows_k = dst.shape[1]
                src = dst.ap(pattern=[[U, PMAX], [c.nprog * rows_k * 2 * TOPK, cp], [1, U]],
                             offset=((c.pid * rows_k + i * n + b) * 2 + which) * TOPK)
            elif c.gin is None:
                src = c.gbuf[jl].ap(pattern=[[U, PMAX], [n * 2 * TOPK, cp], [1, U]], offset=(b * 2 + which) * TOPK)
            else:
                src = c.gin.ap(pattern=[[U, PMAX], [c.B * 2 * TOPK, cp], [1, U]], offset=((brow + b) * 2 + which) * TOPK)
            nisa.dma_copy(dst=t[:, b, :, :], src=src)
        return t

    cs = load(0)
    cj = load(1)
    c.gbuf.pop(jl, None)
    rb = c.rb[:, r0:r0 + n]  # rank on every partition
    csf = cs.reshape((PMAX, n, NT))
    cjf = cj.reshape((PMAX, n, NT))
    valid = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # cj < 2^24 (an invalid candidate: 2^24)
    nisa.tensor_scalar(dst=valid, data=cjf, op0=nl.less, operand0=CP_BIG, engine=vec)
    cvl = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cvl, op=nl.add, data=valid, axis=2)
    pn = _psum_count(c.ones_b, cvl, (PMAX, n))
    yield
    small = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # nval <= 512: keep every valid candidate
    nisa.tensor_scalar(dst=small, data=pn, op0=nl.less_equal, operand0=float(TOPK), engine=vec)
    limm = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # +inf valid, -inf not
    nisa.tensor_scalar(dst=limm, data=valid, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF, engine=vec)
    vals = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # min(cs + 0.0, lim): -0.0 -> +0.0, invalid -> -inf
    nisa.scalar_tensor_tensor(dst=vals, data=csf, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=limm)
    L = yield from _kth_t(c, vals, n, NT, radix_bits(n))
    kb = L.view(f32).expand_dim(2).broadcast(2, NT)
    gt = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
    eq = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
    nisa.tensor_tensor(dst=eq, data1=eq, data2=valid, op=nl.multiply, engine=vec)
    cg = nl.ndarray((PMAX, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=cg, op=nl.add, data=gt, axis=2)
    pgt = _psum_count(c.ones_b, cg, (PMAX, n))
    yield
    need = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)  # 512 - #(s > kth)
    nisa.tensor_scalar(dst=need, data=pgt, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
    # the ties' global indices, every other candidate at cj + 2^21 (> every threshold lo + c 2^sh < 2^21 and every lo
    # < 2^20): (cjm < thr) == eq & (cj < thr), (cjm <= lo) == eq & (cj <= lo). Exact: valid cj < 2^20, so cj + 2^21 <
    # 2^22, and an invalid 2^24 + 2^21 = 9 * 2^21 is representable (cj + 2^24 would not be: odd integers above 2^24)
    cjb = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cjb, data=cjf, op0=nl.add, operand0=TIE_OFF, engine=vec)
    cjm = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=cjm, data=eq, op0=nl.multiply, operand0=-TIE_OFF, op1=nl.add, operand1=cjb)
    # lo = the largest value with #(ties of index < lo) < need, IDX_RADIX bits per pass
    lo = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=lo, value=0.0, engine=pool)
    hi = IDX_BITS
    while hi > 0:
        m = min(IDX_RADIX, hi)
        sh = hi - m
        T = (1 << m) - 1
        cm = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)  # c 2^sh, c = 1 .. T
        nisa.iota(dst=cm, pattern=[[1, T]], offset=1, channel_multiplier=0)
        nisa.tensor_scalar(dst=cm, data=cm, op0=nl.multiply, operand0=float(1 << sh), engine=vec)
        thr = nl.ndarray((PMAX, n, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=thr, data1=lo.expand_dim(2).broadcast(2, T), data2=cm.expand_dim(1).broadcast(1, n),
                           op=nl.add, engine=vec)
        lt = nl.ndarray((PMAX, n, T, NT), dtype=bf16, buffer=nl.sbuf)  # tie & idx < thr
        nisa.tensor_tensor(dst=lt, data1=cjm.expand_dim(2).broadcast(2, T), data2=thr.expand_dim(3).broadcast(3, NT),
                           op=nl.less, engine=vec)
        cnt = nl.ndarray((PMAX, n, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=lt, axis=3)
        yield
        pc = _psum_count(c.ones_b, cnt, (PMAX, n, T))
        yield
        ok = nl.ndarray((PMAX, n, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ok, data1=pc, data2=need.expand_dim(2).broadcast(2, T), op=nl.less, engine=vec)
        dig = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dig, op=nl.add, data=ok, axis=2)
        nisa.scalar_tensor_tensor(dst=lo, data=dig, op0=nl.multiply, operand0=float(1 << sh), op1=nl.add, operand1=lo)
        hi = sh
    tie = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # eq & idx <= lo
    nisa.tensor_tensor(dst=tie, data1=cjm, data2=lo.expand_dim(2).broadcast(2, NT), op=nl.less_equal, engine=vec)
    top = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # gt | tie (disjoint)
    nisa.tensor_tensor(dst=top, data1=gt, data2=tie, op=nl.add, engine=vec)
    dv = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)  # valid & (top | small) = top + small (valid - top)
    nisa.tensor_tensor(dst=dv, data1=valid, data2=top, op=nl.subtract, engine=vec)
    nisa.tensor_tensor(dst=dv, data1=dv, data2=small.expand_dim(2).broadcast(2, NT), op=nl.multiply, engine=vec)
    kall = nl.ndarray((PMAX, n, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kall, data1=top, data2=dv, op=nl.add, engine=vec)
    nisa.tensor_tensor(dst=kall, data1=kall, data2=valid, op=nl.multiply, engine=vec)
    k4 = kall.reshape((PMAX, n, cp, U))
    yield
    # this rank's slice: sum_r [r == rank] keep[:, b, r, :]
    mine = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mine, value=0.0, engine=pool)
    oh = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    term = nl.ndarray((PMAX, n, U), dtype=f32, buffer=nl.sbuf)
    for r in range(cp):
        nisa.tensor_scalar(dst=oh, data=rb, op0=nl.equal, operand0=float(r), engine=vec)
        nisa.tensor_tensor(dst=term, data1=k4[:, :, r, :], data2=oh.expand_dim(2).broadcast(2, U), op=nl.multiply,
                           engine=vec)
        nisa.tensor_tensor(dst=mine, data1=mine, data2=term, op=nl.add, engine=vec)
    nisa.dma_copy(dst=c.keep_out.ap(pattern=[[U, PMAX], [TOPK, n], [1, U]], offset=brow * TOPK), src=mine)
    yield


# ------------------------------------------------------------------------------------------------ lane 3: attention


def _cp_args_rows(c, s, Bp):
    """`dsa_decode_nki._cp_args` for the rows [s, s + Bp) of this call (sel / keep read back from this call's outputs,
    written by the request's selection and merge; the base_r / start part from `_att_rows`): (idx_sb [128, Bp * 4]
    int32, bias_sb [128, Bp, 5] fp32, orow_sb [1, Bp] int32), the same values."""
    f32, i32 = nl.float32, nl.int32
    vec = nisa.engine.vector
    last = float(c.NR - 1)
    r = s - c.b0  # the pair's first program row
    sel_sb = nl.ndarray((PMAX, Bp, DNT), dtype=i32, buffer=nl.sbuf)  # [p, b, g] = entry 128 g + p of row s + b
    nisa.dma_copy(dst=sel_sb, src=c.sel_out.ap(pattern=[[1, PMAX], [DNT * PMAX, Bp], [PMAX, DNT]], offset=s * DNT * PMAX))
    kp_sb = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=kp_sb, src=c.keep_out.ap(pattern=[[1, PMAX], [DNT * PMAX, Bp], [PMAX, DNT]],
                                              offset=s * DNT * PMAX))
    sf = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sf, src=sel_sb, engine=vec)
    on = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=sf, op0=nl.greater_equal, operand0=0.0, engine=vec)
    k1 = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=k1, data=kp_sb, op0=nl.greater, operand0=0.0, engine=vec)
    nisa.tensor_tensor(dst=on, data1=on, data2=k1, op=nl.multiply, engine=vec)
    rows = nl.ndarray((PMAX, Bp, DNT), dtype=f32, buffer=nl.sbuf)  # pb + on * sel, clamped
    nisa.tensor_tensor(dst=rows, data1=sf, data2=on, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rows, data1=rows, data2=c.att_rb[:, r:r + Bp].expand_dim(2).broadcast(2, DNT), op=nl.add,
                       engine=vec)
    nisa.tensor_scalar(dst=rows, data=rows, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=last, engine=vec)
    idx_sb = nl.ndarray((PMAX, Bp * DNT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_sb, src=rows.reshape((PMAX, Bp * DNT)), engine=vec)
    bias_sb = nl.ndarray((PMAX, Bp, DNT + 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bias_sb[:, :, 0:DNT], data=on, op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                       operand1=-NEG, engine=vec)
    nisa.tensor_copy(dst=bias_sb[:, :, DNT], src=c.att_tail[:, r:r + Bp], engine=nisa.engine.scalar)
    return idx_sb, bias_sb, c.att_orow[0:1, r:r + Bp]


def _at_pair(c, s):
    """Generator: the 64-head attention of rows (s, s + 1): one program's instruction stream of today's 4-row
    `dsa_decode_tkg_lse_cp` call (`dsa_decode_nki._decode`, flip, lse, Bp 2, one softmax group: o / stats bitwise),
    the lat^T transposes one half tile (8) ahead of their matmuls; o_lat rows and stats columns of rows s, s + 1.
    The logits' masks (+ 0 kept, + NEG = -1e30 dropped, per (partition, row, tile): `_cp_args`' bias) are added by
    ScalarE `activation(copy, bias=...)` instead of a VectorE add: x * 1.0 + 0 = x and x + NEG = NEG exactly for every
    logit |x| << ulp(1e30), so the values are the add's bit for bit (and copies are exact on any engine)."""
    f32, i32, bf16 = nl.float32, nl.int32, nl.bfloat16
    vec, act, ten = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    Bp, Hl, R = 2, HL, RL
    BH = Bp * Hl
    G = Bp
    GH = G * Hl
    T4 = KPOOL * Bp
    q_sb = nl.ndarray((BH, R), dtype=bf16, buffer=nl.sbuf)  # [(b, h), r]
    nisa.dma_copy(dst=q_sb, src=c.qa.ap(pattern=[[R, BH], [1, R]], offset=s * Hl * R))
    idx_sb, bias_sb, orow_sb = _cp_args_rows(c, s, Bp)
    # ---- the open pools' tokens: one scalar-offset HWDGE read per row (its own [1, 1] id tile)
    tl = nl.ndarray((T4, R), dtype=bf16, buffer=nl.sbuf)
    for b in range(Bp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
        nisa.dma_copy(dst=tl[KPOOL * b:KPOOL * (b + 1), :],
                      src=c.lat_rows.ap(pattern=[[R, KPOOL], [1, R]], offset=0, scalar_offset=ob, indirect_dim=0),
                      dge_mode=hw, engine=queues[b % 2])
    # ---- the selected pools: per row 4 gathers of 128 pool rows (a [128, 1] vector offset each)
    gat = []
    for b in range(Bp):
        g_t = c.gbufs[c.n_grow % c.at_bufs]
        c.n_grow += 1
        for g in range(DNT):
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vi, src=idx_sb[:, b * DNT + g:b * DNT + g + 1], engine=nisa.engine.gpsimd)
            nisa.dma_copy(dst=g_t[:, g, :],
                          src=c.lat_rows.ap(pattern=[[ROW, PMAX], [1, ROW]], offset=0, vector_offset=vi, indirect_dim=0),
                          **_gather_dge())
        gat.append(g_t)
    yield
    # ---- q^T per latent chunk (bit-exact transposes): qT[d, c, (b, h)]
    ps_q = nl.ndarray((PMAX, NCH * BH), dtype=bf16, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_transpose(dst=ps_q[:, ch * BH:(ch + 1) * BH], data=q_sb[:, ch * PMAX:(ch + 1) * PMAX], engine=ten)
    qT = nl.ndarray((PMAX, NCH, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT.reshape((PMAX, NCH * BH)), src=ps_q, engine=act)
    # ---- key-major logits S[pool | tail token, (b, block, h)] fp32 (+ mask); the tail block first
    S = nl.ndarray((PMAX, Bp * NBLK * Hl), dtype=f32, buffer=nl.sbuf)
    S4 = S.reshape((PMAX, Bp, NBLK, Hl))
    nisa.memset(dst=S4[:, :, NTOK, :], value=NEG)  # tail partitions >= 4 Bp: no key
    ps_tt = nl.ndarray((PMAX, NCH * T4), dtype=bf16, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_transpose(dst=ps_tt[:, ch * T4:(ch + 1) * T4], data=tl[:, ch * PMAX:(ch + 1) * PMAX], engine=ten)
    tlT = nl.ndarray((PMAX, NCH, T4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tlT.reshape((PMAX, NCH * T4)), src=ps_tt, engine=act)
    ps_ts = nl.ndarray((T4, BH), dtype=f32, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_matmul(dst=ps_ts, stationary=tlT[:, ch, :], moving=qT[:, ch, :], accumulate=ch > 0)
    for b in range(Bp):
        nisa.activation(dst=S4[0:T4, b, NTOK, :], op=nl.copy, data=ps_ts[:, b * Hl:(b + 1) * Hl],
                        bias=bias_sb[0:T4, b, DNT:DNT + 1], scale=1.0)
    yield
    # ---- the selection's logits, one half tile (8 lat^T transposes: tokens 2 h2, 2 h2 + 1 of tile g) per step,
    # its 8 matmuls a step later; the 4 tiles' logits blocks into one PSUM tile per (row, tile) (split_s: NTOK x Hl
    # > 512)
    halves = [(b, g, h2) for b in range(Bp) for g in range(DNT) for h2 in range(KPOOL * NCH // TR_BANK)]
    pend = None
    ps_tile = {}
    for i in range(len(halves) + 1):
        if i < len(halves):
            b, g, h2 = halves[i]
            pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
            for k in range(TR_BANK):
                tc = h2 * TR_BANK + k
                t, ch = tc // NCH, tc % NCH
                nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                  data=gat[b][:, g, t * R + ch * PMAX:t * R + (ch + 1) * PMAX], engine=ten)
            L = c.lbufs[c.n_half % LT_BUFS]
            c.n_half += 1
            nisa.tensor_copy(dst=L.reshape((PMAX, TR_BANK * PMAX)), src=pt, engine=act)
            cur = (b, g, h2, L)
        else:
            cur = None
        if pend is not None:
            b, g, h2, L = pend
            if h2 == 0:
                ps_tile[(b, g)] = nl.ndarray((PMAX, KPOOL * Hl), dtype=f32, buffer=nl.psum)
            ps_s = ps_tile[(b, g)]
            for tl2 in range(TR_BANK // NCH):  # the half's 2 tokens, 4 chunks each, accumulated in order
                t = h2 * (TR_BANK // NCH) + tl2
                for ch in range(NCH):
                    nisa.nc_matmul(dst=ps_s[:, t * Hl:(t + 1) * Hl], stationary=L[:, tl2 * NCH + ch, :],
                                   moving=qT[:, ch, b * Hl:(b + 1) * Hl])  # flags inferred (several groups)
            if h2 == KPOOL * NCH // TR_BANK - 1:  # the tile's logits complete: + its pool mask -> S
                d0 = b * NBLK * Hl + g * KPOOL * Hl
                nisa.activation(dst=S[:, d0:d0 + KPOOL * Hl], op=nl.copy, data=ps_s, bias=bias_sb[:, b, g:g + 1],
                                scale=1.0)
                ps_tile.pop((b, g))
        pend = cur
        yield
    # ---- one softmax chain for the pair (fp32 statistics); a yield at every cross-engine hop, so the other tasks'
    # instructions fill each engine's queue between a producer and its consumer
    Sg = S.reshape((PMAX, G, NBLK, Hl))
    pmax = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)  # max over the 17 blocks (exact in any order):
    m8 = nl.ndarray((PMAX, G, NTOK // 2, Hl), dtype=f32, buffer=nl.sbuf)  # a tree over contiguous block slices
    nisa.tensor_tensor(dst=m8, data1=Sg[:, :, 0:8, :], data2=Sg[:, :, 8:16, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=m8[:, :, 0:4, :], data1=m8[:, :, 0:4, :], data2=m8[:, :, 4:8, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=m8[:, :, 0:2, :], data1=m8[:, :, 0:2, :], data2=m8[:, :, 2:4, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=m8[:, :, 0, :], data1=m8[:, :, 0, :], data2=m8[:, :, 1, :], op=nl.maximum, engine=vec)
    nisa.tensor_tensor(dst=pmax, data1=m8[:, :, 0, :], data2=Sg[:, :, NTOK, :], op=nl.maximum, engine=vec)
    yield
    ps_m = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps_m, data=pmax.reshape((PMAX, GH)), engine=ten)
    yield
    nmax = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=ps_m, axis=1, negate=True)
    yield
    ps_r = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps_r, data=nmax, engine=ten)
    yield
    nrow = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nrow, src=ps_r, engine=vec)
    yield
    ps_b = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)  # -max of every (row, head), on every partition
    nisa.nc_matmul(dst=ps_b, stationary=c.ones_row, moving=nrow, accumulate=False)
    yield
    E = Sg  # S - max, then exp, in place (the same values as a separate tile)
    nisa.tensor_tensor(dst=E, data1=Sg, data2=ps_b.reshape((PMAX, G, Hl)).expand_dim(2).broadcast(2, NBLK),
                       op=nl.add, engine=vec)
    yield
    nisa.activation(dst=E, op=nl.exp, data=E)
    yield
    yield
    P = nl.ndarray((PMAX, G, NBLK, Hl), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=P, src=E, engine=vec)
    rs = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)
    parts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, rs, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))
    yield
    # the denominators of the pair's (row, head) columns on every partition, their reciprocals
    ps_db = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)
    for k in range(3):
        nisa.nc_matmul(dst=ps_db, stationary=c.ones_b, moving=parts[k].reshape((PMAX, GH)), accumulate=k > 0)
    yield
    invb = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=invb, data=ps_db)
    st = nl.ndarray((1, 2, GH), dtype=f32, buffer=nl.sbuf)  # (-max, denominator) per (row, head) column -> stats
    nisa.tensor_copy(dst=st[:, 0, :], src=nrow, engine=vec)
    nisa.tensor_copy(dst=st[:, 1, :], src=ps_db[0:1, :], engine=vec)
    c0 = s * Hl
    nisa.dma_copy(dst=c.stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0), src=st[:, 0, :])
    nisa.dma_copy(dst=c.stats.ap(pattern=[[GH, 1], [1, GH]], offset=c.B * Hl + c0), src=st[:, 1, :])
    # ---- P x lat flipped: per (row, chunk) the 17 blocks accumulated in order, the gathered lat chunk [128 pools,
    # 128 d] stationary, P [pools, Hl] moving -> o^T [d, (c, row, h)] fp32 in one PSUM bank
    ps_o = nl.ndarray((PMAX, NCH, G, Hl), dtype=f32, buffer=nl.psum)
    for i in range(G):
        for ch in range(NCH):
            for g in range(DNT):
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    d0 = t * R + ch * PMAX
                    nisa.nc_matmul(dst=ps_o[:, ch, i, :], stationary=gat[i][:, g, d0:d0 + PMAX],
                                   moving=P[:, i, blk, :])  # flags inferred (several groups)
            nisa.nc_matmul(dst=ps_o[:, ch, i, :], stationary=tl[0:T4, ch * PMAX:(ch + 1) * PMAX],
                           moving=P[0:T4, i, NTOK, :])
        yield
    yield
    oT = nl.ndarray((PMAX, NCH, GH), dtype=bf16, buffer=nl.sbuf)  # o^T normalised in fp32, one bf16 rounding
    nisa.tensor_tensor(dst=oT, data1=ps_o.reshape((PMAX, NCH, GH)), data2=invb.expand_dim(1).broadcast(1, NCH),
                       op=nl.multiply, engine=vec)
    # ---- back to o_lat: 4 exact transposes [128 d, (row, h)] -> [(row, h), 128 d], one DMA
    ps_t = nl.ndarray((GH, R), dtype=bf16, buffer=nl.psum)
    for ch in range(NCH):
        nisa.nc_transpose(dst=ps_t[:, ch * PMAX:(ch + 1) * PMAX], data=oT[:, ch, :], engine=ten)
    yield
    o_g = nl.ndarray((GH, R), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_g, src=ps_t, engine=act)
    nisa.dma_copy(dst=c.o_lat.ap(pattern=[[R, GH], [1, R]], offset=s * Hl * R), src=o_g)
    yield
