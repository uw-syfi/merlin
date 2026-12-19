"""Row-packed union back for the P/D prefill engine's QSA layout (ops/qsa_union_pd.py; plan 45).

The masked scan (`qsa_sharded_masked_nki`) visits every own key of the shard for every 128-row tile: O(T x C). Here a
chunk's rows are packed 10 to a tile (10 rows x the KV head's 12 query heads = 120 of the 128 partitions) and each
tile attends only to the UNION of its rows' selected local groups (open groups included): ~1,000-1,100 groups per tile
on j94's real masks at kv_shards 2, i.e. ~4-5 trips of KT = 1,024 keys (256 groups).

Lineage: the union prep is plan 19's `qsa_packed_prep` (e7d2807, device-correct in j125), the flat trip stream and
the batched [128, n] gathers are plan 23's ring (788f35c, device-correct in j142). New here (plan 45):
- trips of KT = 1,024 or 2,048 keys (NSUB = KT / 512 sub-blocks of 128 group slots);
- no mask work in the trip: the selection and the causal cut enter the logits' PSUM accumulation group as a K = 11
  bias matmul. The plan kernel writes per trip V [10, KT] (bf16 0 / 1: row r sees the key) in the trip's key order;
  SBUF row 10 is all ones. Rep [11, 120] holds +2^20 at (r, 12 r + h) and -2^20 on row 10, so the matmul adds
  2^20 (V[r] - 1): exactly 0 for a visible key (two exact terms of opposite sign, the rest 0), -2^20 for a masked one.
  Visible logits are therefore bitwise the scan's Q.K^T, and the bias needs no head broadcast;
- the row max is read from PSUM (Vector) and exp from PSUM (Scalar, fused fp32 sum, p rounded to bf16);
- the running state starts at m = -2^19 (RESET), so a masked key (<= QK - 2^20) gives p = 0 exactly; a row with no
  visible key ends with l = 0, o = 0 and is written m = NEG (-1e30), the scan's contract;
- o [NTP + 1, 120 * 256], m / l [NTP + 1, 120] are written once per tile (on its last trip) in the scan's layout:
  row 120 t + 12 r + h of o viewed [(NTP + 1) * 120, 256] is (row 10 t + r, head h), so the caller's `_merge` reads
  dense prefixes. Every other trip (and every padding position) writes its running state to a sink row past the
  tiles, so each runtime-offset store stays inside its tensor and no DMA uses oob_mode.skip. Round 3: with row NTP
  past the end and skipped, the regions hung on the odd physical core (sequencer BAD_OPCODE) once the self-test and
  the bench pieces had run in the process (j177 / j182 / j193 / j198; j200's r3 control). Round 4: every trip stores
  (a store guarded by a 0 / 1 register-count loop splits the trip loop into basic blocks: perf-sim +30 % per
  iteration even when no store runs). m and l go out as one [2, 120] fp32 TensorE transpose (2 descriptors of 480 B,
  not 240 of 4 B: those were most of j200's 13 us per store), and each program has its own sink row (NTP + p). j205:
  union back K1024 7.32 ms at 2048 x 100k from the sync queue, 7.74 from the Activation queue (its engine stalls at
  each store trigger), 10.6 with the Activation queue and per-element m / l;
- Q^T per trip from the q rows (2 TensorE transposes), no torch q relayout;
- K^T straight from the pool by indirect DMA transposes (round 2): per iteration and head-dim half one
  `dma_transpose` on the batched gather's [128, UN] indices writes [128 dims, 4 tok, 128 UN] (no TensorE K^T
  transposes, no PSUM evacuations); the QK matmul reads sub-block j's keys at stride UN. V stays a batched row gather.

Key order of a trip: key (s, tok, slot) = s * 512 + tok * 128 + slot is token tok of the trip's group slot
s * 128 + slot (the pools' group row holds the group's 4 tokens x 256). The K^T columns, V's P.V chunks and the
plan kernel's V tile all use this order.

Kernels (LNC2 grid `[2]`; program p takes tiles p, p + 2, ...):

`qsa_union_prep_pd(gb, lbt)` -> rec [NTP * RT, 256] int32, ucnt [NTP, 1] int32: plan 19 / 23's union prep with
    union sizes in place of trips (the plan kernel derives trips for its KT). gb [T, NL] bf16 (0 = selected, the row's
    open group on its owner included; else BIG), lbt [1, NL / 8] int32 (pool block of each local block). Rows
    t * RT .. t * RT + RT - 1 hold tile t's slots, 128 per row, as (group row, (g << 10) | word), sorted by word; the
    union fills the first ucnt[t] slots, the rest are PADROW / 0. RT = 4 (ceil(K / 512) + 1) is a multiple of 4, so
    a trip of NSUB = 2 or 4 rows is a row of rec viewed [NTP * RT / NSUB, NSUB * 256], with at least one padding trip
    per tile.

`qsa_union_plan_pd(rec, ucnt, pbase, geom)` -> recG [2 NIT, 128 UN] int32, metaF [2 NIT, U MF] int32,
    Vf [2 KF, 10 KT] bf16, n_iter [1, 1] int32. geom is a [shards, U, NSUB] shape tensor (contents unused: a shape, so
    every compile cache keys on it). pbase [1, 1] fp32 = start - 32 * shard (prel of row 0). Per program p, flat
    position k = U i + u (iteration i, slot u), positions on partitions in chunks of 128 (a runtime loop over the
    chunks the stream needs: ceil((n_iter + 3) U / 128)):
    - metaF row p NIT + i, fields MF u + (0: tile, 1: keep = 0 on a tile's first trip, 2: o / m / l row = the tile on
      its last trip, else NTP: the attention's sink row);
    - recG row p NIT + i: the iteration's K / V group rows in DMA-batching order (UN = U NSUB gather columns; a
      [128, UN] vector offset is read column-major and lands row-major, so entry (a UN + j, c) = slot (j % NSUB) 128
      + c (128 / UN) + a of trip j // NSUB puts that slot at [slot % 128, j]; plan 23's recG);
    - Vf row p KF + k: V[r, key] = bit_r(word(slot)) * (tok + kpos(g) <= prel(row r)) for key (s, tok, slot), with
      kpos(g) = 32 shards (g >> 3) + 4 (g & 7) the group's first own position relative to the shard's first own
      token and prel(row r) = pbase + 10 tile + r;
    - positions past the program's stream: the last tile's padding trip (V = 0), keep 1, row NTP (the sink);
    - n_iter = ceil(max(trips of program 0, trips of program 1) / U).

`qsa_union_attn_pd(q, k_pool, v_pool, recG, metaF, Vf, n_iter, variant)` -> o [NTP + 1, 120 * 256], m, l [NTP + 1, 120]
    (fp32; row NTP: the sink, garbage).
    q [NTP, 120 * 256] bf16: the KV head's 12 heads' q rows, pre-scaled by 1/16, tile t = rows 10 t .. 10 t + 9
    (zero past T). k_pool, v_pool: the engine's pools [NBLK, 32, 1, 256] bf16 (group rows [NBLK * 8, 1024]).
    The loop body runs two iterations of U trips (two static buffer sets); iteration i gathers iteration i + 1's K / V
    (one [128, UN] batched gather per pool) at its start, so a whole iteration of compute covers it.
    variant [b, v] (a shape tensor: the variants are one entry, so the compile caches key on the shape and the body
    stays in the entry's source): v = 1 K^T by DMA transposes (round 2); 2 compute only (no K / V DMA: a
    resident ring; o / m / l are its live sink); 3 DMA only (the K transposes, V gathers and their index reads,
    compute stubbed; a [128, 4] fp32 sink accumulates one element of every buffer); 4 per-slot [128, 1] K / V row
    gathers + TensorE K^T (the form BIRSim's memory model can run; tests); 5 batched K / V row gathers + TensorE K^T
    (round 1's kernel, served since round 3). b, the store form (every form but 2 / 3 keeps oob_mode error on every
    DMA; the gathers' indices are clamped to the pools' rows): 1 one shared sink row NTP, m / l per element, the sync
    queue (f26c446, j200); 2 the kernels as j193 - j198 ran them (o / m / l of NTP rows, the stores of non-final trips
    skipped out of bounds at row NTP, every gather oob_mode skip: the round-3 hang's control, never served); 3 = 1
    with the gathers' oob_mode skip (j200: runs clean, so the skipped stores were the cause); 4 sink rows NTP + p, m /
    l as one transposed [2, 120] tile, the Activation queue (j205: the hang's sequence clean twice); 5 = 4 with m / l
    per element; 6 = 4 from the sync queue (served).

Windows (plan 70's chunk back, static W > 1; W = 1 traces the one-window kernels above unchanged): one kernel set over
a step's W varlen windows of Tw = T / W rows each (one request chunk per window: its own block table and positions).
Window w's rows take tiles [w NTw, (w + 1) NTw), NTw = ceil(Tw / 10) (W NTw even): its last tile holds Tw - 10 (NTw - 1)
rows, so every tile's rows, union and trips are the window kernels' for that window.
- prep: lbt [W, NL / 8] (window w's local block table); gb [T, NL] in window-major row order, unpadded. Its 8-tile
  groups run per window from the window's first tile (none straddles a window; a window's last group may be short),
  each reading its window's rows of gb and its window's table. It ends with PREP_BARRIER's core barrier, as W = 1.
- plan: pbase [1, W]: pbase[w] = prel of window w's row 0 - 10 w NTw, so a tile's base is pbase[window] + 10 tile =
  the window kernels' base for its window-local tile. It reads nothing another kernel wrote before its chunk loop but
  ucnt (the prep's barrier). The attention is unchanged.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
TR = 10                 # rows per packed tile
HQ = 12                 # query heads of the KV head
PR = TR * HQ            # 120 partitions: (row, head)
D = 256                 # head dim
NTOK = 4                # tokens per local group
GW = NTOK * D           # group row of the pools: 4 tokens x 256 (1024 bf16 = 2 KiB)
KC = PMAX * NTOK        # keys per sub-block: 128 group slots x 4 tokens = one fp32 PSUM bank of logits
NEG = -1e30             # ops/qsa._NEG: m of a row with nothing visible on the shard
RESET = 2.0 ** 19       # -m of a reset running state
REP = 2.0 ** 20         # the bias matmul's weight: a masked logit is QK - 2^20
BIG = 2.0 ** 22         # group bias of an unselected group
KEY0 = 0x0080           # smallest positive normal bf16 pattern: key of word 0 + KEY0 (nonzero words only)
KMAX = 5136             # topk slots per tile: 10 rows x 513 groups (512 selected + open), multiple of 16
GPG = 8                 # tiles per prep group (8 GpSimd snakes of 16 partitions)
WBITS = 10              # word bits in the packed slot value (g << WBITS) | word
PADROW = (1 << 24) - 1  # group row of a slot past the union (clamped to the pools' last row by the attention)
MF = 4                  # metaF fields per trip (int32): tile, keep, o / m / l row, pad
RINGS = {1024: 4, 2048: 2}  # trips per iteration by KT: 4 MiB of K + V in flight per set either way
SHARDS = (2, 4)
# qsa_union_prep_pd's block lookup lbt[g >> 3] (plan 56; qsa_sharded_decode_nki.LOOKUPS): "gather" one GpSimd
# nc_n_gather over the [128, NLB] broadcast table, its index tile rewritten in place after it (the original: the
# decode attention's same form read block 0 for some selections on device, j236 / j239 / j242); "sep" the same gather
# into tensors of its own, its consumer behind an explicit runtime dependency; "chunk" one gather per
# LOOKUP_CW-column table tile (each its own tile), each id's chunk masked in and OR-ed (SDK bug B01's workaround).
# j248: all three right on 96 seeded draws each (gather on two cores) at the 2,048 / 1,024-entry tables of 131k / 64k;
# "chunk" served anyway (+6.8% prep time at 2048 x 131k): B01's trigger is not characterised (the decode attention's
# 4,096-entry table read column 512 as 0 in j246) and a silent wrong union costs far more than 0.07 ms per launch
PREP_LOOKUPS = ("gather", "sep", "chunk")
PREP_LOOKUP = "chunk"
LOOKUP_CW = 512
# The prep -> plan hand-off crosses the LNC2 programs: the prep splits tiles by 8-tile groups (group j: program j % 2)
# and the plan by tile parity, so each plan program reads rec rows and ucnt (every tile's, for the shared trip count)
# that the OTHER physical core wrote. neuronx-cc orders the two cores only at basic-block boundaries (register loops'
# cross-core barriers); the prep is straight-line and the plan reads ucnt before its first loop, so without an explicit
# barrier a lagging core's ucnt is read stale (plan 62, j262: union_pd runs differ in context, the masked scan's are
# bitwise equal, the lone-core unit is clean). PREP_BARRIER: the prep ends with a core barrier on rec and on ucnt
# (moe_decode_fused_nki's pattern: both programs write disjoint rows, then pass a core_barrier).
PREP_BARRIER = True
# test-only (never served): program 1 runs PREP_DELAY_OPS Vector ops on a [128, 4096] fp32 scratch before its prep
# work, straight-line (a register loop would add a cross-core barrier and, on one program only, break LNC2 lockstep):
# ~3 us each, ~2 ms in all, so program 0 reaches the plan's ucnt read before program 1 has written its tiles
PREP_DELAY_OPS = 700
PREP_DELAY_COLS = 4096


def prep_geometry(T: int, NL: int):
    """(NT, NTP, K, RT): tiles holding rows, tiles (even), topk slots per tile, 128-slot rec rows per tile (a
    multiple of 4 with at least one padding trip for NSUB = 2 and 4)."""
    NT = (T + TR - 1) // TR
    NTP = NT + NT % 2
    K = min(NL, KMAX)
    return NT, NTP, K, 4 * ((K + 4 * PMAX - 1) // (4 * PMAX) + 1)


def plan_geometry(NTP: int, RT: int, U: int, NSUB: int):
    """(NJ, TMX, NIT, KF): tiles per program, trip rows per tile (the last a padding trip), iterations held by
    recG / metaF per program, flat positions per program (NIT * U, a multiple of 128 holding every possible stream
    plus the 3 iterations the attention reads past it)."""
    NJ = NTP // 2
    TMX = RT // NSUB
    nit = (NJ * (TMX - 1) + U - 1) // U + 3
    KF = (nit * U + PMAX - 1) // PMAX * PMAX
    return NJ, TMX, KF // U, KF


def qsa_union_prep_pd(gb, lbt, lookup=None, barrier=None, delay=0):
    T, NL = gb.shape
    NLB = lbt.shape[1]
    NW = lbt.shape[0]       # windows (plan 70; static): 1 = the one-window prep (module docstring "Windows")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    if NW == 1:
        NT = (T + TR - 1) // TR                 # prep_geometry (inline: the entry's source keys its caches)
    else:
        NT = NW * ((T // NW + TR - 1) // TR)    # chunk_geometry
    NTP = NT + NT % 2
    K = min(NL, KMAX)
    RT = 4 * ((K + 4 * PMAX - 1) // (4 * PMAX) + 1)
    w = NL // 16
    kernel_assert(NL % 16 == 0 and NL >= 256 and NLB * 8 == NL and tuple(lbt.shape) == (NW, NLB) and w & (w - 1) == 0,
                  f"qsa_union_prep_pd needs NL / 16 a power of 2, NL >= 256 and lbt [W, NL / 8]: NL={NL}, "
                  f"lbt {tuple(lbt.shape)}")
    kernel_assert(NW == 1 or (T % NW == 0 and NT == NTP),
                  f"qsa_union_prep_pd: {NW} windows of T / W rows, an even number of 10-row tiles in all: T {T}")
    kernel_assert(K % 16 == 0 and NL <= (1 << (24 - WBITS)),
                  f"qsa_union_prep_pd: K {K} % 16, NL {NL} <= 2^{24 - WBITS} (packed slot values < 2^24)")
    lookup = lookup or PREP_LOOKUP
    kernel_assert(lookup in PREP_LOOKUPS, f"qsa_union_prep_pd: lookup {lookup!r} not in {PREP_LOOKUPS}")
    NCK = K // 16           # snake columns topk writes
    NC = RT * 8             # snake columns of a tile's records (RT rows x 128 slots)
    NCH = (w + 511) // 512  # 512-column matmul chunks of a snake
    NG8 = (NTP + GPG - 1) // GPG
    # the prep groups (static): (first tile, tiles, first gb row, rows, rows left in the group's window from its first
    # row, window); NW > 1: each window's tiles in groups of 8 from the window's first tile, so no group straddles a
    # window (its last group may hold fewer tiles), window w's tiles at w NTw, its rows at w T / W in gb
    if NW == 1:
        groups = [(j * GPG, min(GPG, NTP - j * GPG), j * GPG * TR, min(GPG * TR, T - j * GPG * TR), T - j * GPG * TR,
                   0) for j in range(NG8)]
    else:
        Tw = T // NW
        NTw = NT // NW
        groups = [(v * NTw + jj, min(GPG, NTw - jj), v * Tw + jj * TR, min(GPG * TR, Tw - jj * TR), Tw - jj * TR, v)
                  for v in range(NW) for jj in range(0, NTw, GPG)]
    f32, bf16, i32, u32 = nl.float32, nl.bfloat16, nl.int32, nl.uint32
    vec = nisa.engine.vector  # integer work and tensor_scalar stay on Vector (j122: NCC_IINAR001 on Scalar)
    hw = nisa.dge_mode.hwdge

    rec = nl.ndarray((NTP * RT, 2 * PMAX), dtype=i32, buffer=nl.shared_hbm)
    ucnt = nl.ndarray((NTP, 1), dtype=i32, buffer=nl.shared_hbm)
    barrier = PREP_BARRIER if barrier is None else bool(barrier)
    zdep = None
    if delay and pid == 1:  # test-only core skew (PREP_DELAY_OPS): program 1's ucnt writes wait ~2 ms of Vector ops
        busy = nl.ndarray((PMAX, PREP_DELAY_COLS), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=busy, value=1.0, engine=vec)
        for _ in range(int(delay)):
            nisa.tensor_scalar(dst=busy, data=busy, op0=nl.multiply, operand0=1.0, engine=vec)
        # a real dependency (unused ops are dropped): 0 x the chain's result, added into every ucnt row it writes
        zf = nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=zf, data=busy[0:1, 0:GPG], op0=nl.multiply, operand0=0.0, engine=vec)
        zdep = nl.ndarray((1, GPG), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=zdep, src=zf, engine=vec)

    # ---- constants
    # Wst[k, p, 16 q + p'] = 2^(k - 10 q) if row k is tile q's (0 <= k - 10 q <= 9) and p' == p, else 0 (bf16 exact)
    kk = nl.ndarray((GPG * TR, GPG), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=kk, pattern=[[-TR, GPG]], offset=0, channel_multiplier=1)
    kkf = nl.ndarray((GPG * TR, GPG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kkf, src=kk, engine=vec)
    inb = nl.ndarray((GPG * TR, GPG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=inb, data=kkf, op0=nl.less_equal, operand0=float(TR - 1), engine=vec)
    nisa.scalar_tensor_tensor(dst=inb, data=kkf, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=inb)
    kc = nl.ndarray((GPG * TR, GPG), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kc, data=kk, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=TR - 1, engine=vec)
    one_i = nl.ndarray((GPG * TR, GPG), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=one_i, value=1, engine=nisa.engine.vector)
    pw = nl.ndarray((GPG * TR, GPG), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pw, data1=one_i, data2=kc, op=nl.left_shift, engine=vec)
    wkq = nl.ndarray((GPG * TR, GPG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=wkq, src=pw, engine=vec)
    nisa.tensor_tensor(dst=wkq, data1=wkq, data2=inb, op=nl.multiply, engine=vec)
    eqi = nl.ndarray((GPG * TR, 16, 16), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=eqi, pattern=[[-1, 16], [1, 16]], offset=0, channel_multiplier=0)
    eq = nl.ndarray((GPG * TR, 16, 16), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=eq, src=eqi, engine=vec)
    nisa.tensor_scalar(dst=eq, data=eq, op0=nl.equal, operand0=0.0, engine=vec)
    wst = nl.ndarray((GPG * TR, 16, GPG, 16), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=wst, data1=wkq.expand_dim(1).broadcast(1, 16).expand_dim(3).broadcast(3, 16),
                       data2=eq.expand_dim(2).broadcast(2, GPG), op=nl.multiply, engine=vec)
    wstv = wst.reshape((GPG * TR, 16, PMAX))
    # per partition 16 q + p: q (tile in group) and p (snake partition)
    pix = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pix, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    qq = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qq, data=pix, op0=nl.right_shift, operand0=4, engine=vec)
    # the local block table on every partition (nc_n_gather reads within a partition); "chunk": one tile per chunk
    CW = min(NLB, LOOKUP_CW)
    if lookup == "chunk":
        kernel_assert(NLB % CW == 0 and CW & (CW - 1) == 0, f"qsa_union_prep_pd: NLB {NLB} vs chunk {CW}")

    def tables(v):  # window v's local block table on every partition
        if lookup == "chunk":
            tabs = []
            for c in range(NLB // CW):
                tb = nl.ndarray((PMAX, CW), dtype=i32, buffer=nl.sbuf)
                nisa.dma_copy(dst=tb, src=lbt.ap(pattern=[[0, PMAX], [1, CW]], offset=v * NLB + c * CW))
                tabs.append(tb)
            return tabs, None
        tb = nl.ndarray((PMAX, NLB), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tb, src=lbt.ap(pattern=[[0, PMAX], [1, NLB]], offset=v * NLB))
        return None, tb

    if NW == 1:
        lbt_c, lbt_b = tables(0)
    cur = -1

    for j, (t0, nq, r0, nr, left, gwin) in enumerate(groups):
        if nprog > 1 and j % nprog != pid:
            continue
        if NW > 1 and gwin != cur:  # the group's window: its table (loaded at the program's first group of the window)
            lbt_c, lbt_b = tables(gwin)
            cur = gwin
        # t0: the group's first tile, nq its tiles, r0 / nr its first gb row / rows (>= 1)
        slab = nl.ndarray((GPG * TR, NL), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=slab[0:nr, :], src=gb[r0:r0 + nr, 0:NL], dge_mode=hw, engine=nisa.engine.sync)
        # full[16 q + p] = 2^rows(t0 + q) - 1 (rows of the tile: 10, fewer in the window's last, 0 past it)
        rq = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rq, data=qq, op0=nl.multiply, operand0=-TR, op1=nl.add, operand1=left, engine=vec)
        nisa.tensor_scalar(dst=rq, data=rq, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=TR, engine=vec)
        one = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=one, value=1, engine=vec)
        sh = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sh, data1=one, data2=rq, op=nl.left_shift, engine=vec)
        fqf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fqf, src=sh, engine=vec)
        nisa.tensor_scalar(dst=fqf, data=fqf, op0=nl.subtract, operand0=1.0, engine=vec)
        # words: psum = 2^22 x the unselected rows' bits; word = full - psum / 2^22 (exact integers < 2^10)
        wi = nl.ndarray((PMAX, w), dtype=i32, buffer=nl.sbuf)
        for c in range(NCH):
            c0 = c * 512
            cw = min(512, w - c0)
            ps = nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum)
            for p in range(16):
                nisa.nc_matmul(dst=ps[:, 0:cw], stationary=wstv[0:nr, p, :],
                               moving=slab[0:nr, p * w + c0:p * w + c0 + cw], accumulate=p > 0)
            nisa.tensor_scalar(dst=wi[:, c0:c0 + cw], data=ps[:, 0:cw], op0=nl.multiply, operand0=-1.0 / BIG,
                               op1=nl.add, operand1=fqf[:, 0:1], engine=vec)
        # keys: KEY0 + word for a nonzero word, else 0 (bf16 bit patterns: positive normals ordered as the words)
        kb = nl.ndarray((PMAX, w), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=kb, data=wi, op0=nl.greater, operand0=0, op1=nl.multiply, operand1=KEY0, engine=vec)
        ku = nl.ndarray((PMAX, w), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ku, data1=kb, data2=wi, op=nl.add, engine=vec)
        tv = nl.ndarray((PMAX, K), dtype=bf16, buffer=nl.sbuf)
        ti = nl.ndarray((PMAX, K), dtype=u32, buffer=nl.sbuf)
        nisa.topk(val_dst=tv, idx_dst=ti, src=ku.view(bf16), n=NL, sorted=True)
        # per slot (snake position [16 q + p, c], slot 16 c + p of tile q): word, group, group row
        vb = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vb, src=tv.view(nl.uint16)[:, 0:NCK], engine=vec)
        valid = nl.ndarray((PMAX, NCK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=vb, op0=nl.greater, operand0=0, engine=vec)
        word = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)  # (value - KEY0) for a key, 0 for a non-key
        nisa.scalar_tensor_tensor(dst=word, data=vb, op0=nl.subtract, operand0=KEY0, op1=nl.multiply, operand1=valid)
        ix = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ix, src=ti.view(i32)[:, 0:NCK], engine=vec)
        g_lo = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)  # snake index i -> g = (i & 15) * w + (i >> 4)
        nisa.tensor_scalar(dst=g_lo, data=ix, op0=nl.right_shift, operand0=4, engine=vec)
        g = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g, data=ix, op0=nl.bitwise_and, operand0=15, op1=nl.left_shift,
                           operand1=w.bit_length() - 1, engine=vec)
        nisa.tensor_tensor(dst=g, data1=g, data2=g_lo, op=nl.bitwise_or, engine=vec)
        nisa.tensor_scalar(dst=g, data=g, op0=nl.minimum, operand0=NL - 1, engine=vec)  # a non-key slot: any group
        hi = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hi, data=g, op0=nl.right_shift, operand0=3, engine=vec)
        blk = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
        if lookup == "gather":  # the original instruction stream
            nisa.nc_n_gather(dst=blk, data=lbt_b, indices=hi.view(u32))
            nisa.tensor_scalar(dst=hi, data=g, op0=nl.bitwise_and, operand0=7, engine=vec)
            rowv = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=rowv, data=blk, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or,
                                      operand1=hi)
        else:
            rowv = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
            g7 = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=g7, data=g, op0=nl.bitwise_and, operand0=7, engine=vec)
            if lookup == "sep":
                gat = nisa.nc_n_gather(dst=blk, data=lbt_b, indices=hi.view(u32))
                use = nisa.scalar_tensor_tensor(dst=rowv, data=blk, op0=nl.left_shift, operand0=3,
                                                op1=nl.bitwise_or, operand1=g7)
                if use is not None:  # (the CPU simulator's ops return no handle; the tracer a bare operation)
                    _instr(use).depends_on(_instr(gat), kind=nisa.dependency.runtime)
            else:  # "chunk"
                lo = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)   # the column within the id's chunk
                nisa.tensor_scalar(dst=lo, data=hi, op0=nl.bitwise_and, operand0=CW - 1, engine=vec)
                ch = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ch, data=hi, op0=nl.right_shift, operand0=CW.bit_length() - 1, engine=vec)
                chf = nl.ndarray((PMAX, NCK), dtype=f32, buffer=nl.sbuf)  # the id's chunk (exact)
                nisa.tensor_copy(dst=chf, src=ch, engine=vec)
                for c, tb in enumerate(lbt_c):
                    gt = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
                    nisa.nc_n_gather(dst=gt, data=tb, indices=lo.view(u32))
                    mk = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)  # -1 (all bits) for chunk c's ids
                    nisa.tensor_scalar(dst=mk, data=chf, op0=nl.equal, operand0=float(c), op1=nl.multiply,
                                       operand1=-1.0, engine=vec)
                    if c == 0:
                        nisa.tensor_tensor(dst=blk, data1=gt, data2=mk, op=nl.bitwise_and, engine=vec)
                    else:
                        gm = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=gm, data1=gt, data2=mk, op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=blk, data1=blk, data2=gm, op=nl.bitwise_or, engine=vec)
                nisa.scalar_tensor_tensor(dst=rowv, data=blk, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or,
                                          operand1=g7)
        pk = nl.ndarray((PMAX, NCK), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=pk, data=g, op0=nl.left_shift, operand0=WBITS, op1=nl.bitwise_or,
                                  operand1=word)
        # records as fp32 (exact: < 2^24) for the transposes; a slot past the union: row PADROW, word 0
        rf = nl.ndarray((PMAX, 2, NC), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=rf[:, 0, :], value=float(PADROW), engine=nisa.engine.vector)
        nisa.memset(dst=rf[:, 1, :], value=0.0, engine=nisa.engine.vector)
        rowf = nl.ndarray((PMAX, NCK), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rowf, src=rowv, engine=vec)
        # row = (row - PADROW) * valid + PADROW (fp32-exact: |values| < 2^24)
        nisa.scalar_tensor_tensor(dst=rowf, data=rowf, op0=nl.subtract, operand0=float(PADROW), op1=nl.multiply,
                                  operand1=valid)
        nisa.tensor_scalar(dst=rf[:, 0, 0:NCK], data=rowf, op0=nl.add, operand0=float(PADROW), engine=vec)
        nisa.tensor_copy(dst=rf[:, 1, 0:NCK], src=pk, engine=vec)
        # union size per tile (partition 0: one value per tile)
        cnt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=valid, axis=1)
        ct_ps = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ct_ps, data=cnt, engine=nisa.engine.tensor)
        ct = nl.ndarray((1, GPG, 16), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ct.reshape((1, PMAX)), src=ct_ps, engine=vec)
        uq = nl.ndarray((1, GPG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=uq, op=nl.add, data=ct, axis=2)
        ui = nl.ndarray((1, GPG), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ui, src=uq, engine=vec)               # exact integers
        if zdep is not None:  # test-only delay: + 0 from the busy chain
            nisa.tensor_tensor(dst=ui, data1=ui, data2=zdep, op=nl.add, engine=vec)
        nisa.dma_copy(dst=ucnt.ap(pattern=[[nq, 1], [1, nq]], offset=t0), src=ui[0:1, 0:nq])
        # slot-major records: transpose 128 snake columns -> [column, (q, p)], write rows of 16 slots x 2 fields
        for b in range((NC + PMAX - 1) // PMAX):
            c0 = b * PMAX
            cb = min(PMAX, NC - c0)
            rt = nl.ndarray((PMAX, PMAX, 2), dtype=i32, buffer=nl.sbuf)
            for f in range(2):
                tp = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:cb, :], data=rf[:, f, c0:c0 + cb], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=rt[0:cb, :, f], src=tp[0:cb, :], engine=vec)
            nisa.dma_copy(dst=rec.ap(pattern=[[32, cb], [RT * 2 * PMAX, nq], [1, 32]],
                                     offset=t0 * RT * 2 * PMAX + c0 * 32),
                          src=rt.ap(pattern=[[2 * PMAX, cb], [32, nq], [1, 32]], offset=0))
    if barrier and nprog > 1:  # PREP_BARRIER: both programs' rec / ucnt rows written before either plan program reads
        nisa.core_barrier(data=rec, cores=(0, 1))
        nisa.core_barrier(data=ucnt, cores=(0, 1))
    return rec, ucnt


def qsa_union_plan_pd(rec, ucnt, pbase, geom):
    NTP = ucnt.shape[0]
    RT = rec.shape[0] // NTP
    SH, U, NSUB = geom.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    SPT = PMAX * NSUB                 # group slots per trip
    KT = KC * NSUB                    # keys per trip
    UN = U * NSUB                     # batched-gather columns per iteration
    NJ, TMX = NTP // 2, RT // NSUB              # plan_geometry (inline: the entry's source keys its caches)
    KF = ((NJ * (TMX - 1) + U - 1) // U + 3) * U
    KF = (KF + PMAX - 1) // PMAX * PMAX
    NIT = KF // U
    NCKF = KF // PMAX                 # position chunks per program
    kernel_assert(tuple(rec.shape) == (NTP * RT, 2 * PMAX) and RT % 4 == 0 and tuple(ucnt.shape) == (NTP, 1)
                  and NTP % 2 == 0 and NJ <= PMAX, f"qsa_union_plan_pd: rec [NTP * RT, 256] (RT % 4 == 0), ucnt "
                  f"[NTP, 1], NTP even, NTP / 2 <= {PMAX}: rec {tuple(rec.shape)}, ucnt {tuple(ucnt.shape)}")
    NW = pbase.shape[1]               # windows (plan 70; static): 1 = the one-window plan
    kernel_assert(pbase.shape[0] == 1 and NTP % NW == 0 and SH in SHARDS and NSUB in (2, 4) and U in (1, 2, 4, 8)
                  and PMAX % UN == 0 and nprog == 2, f"qsa_union_plan_pd: pbase [1, W] (W | NTP), geom [shards in "
                  f"{SHARDS}, U, NSUB in (2, 4)] with 128 % (U NSUB) == 0, the LNC2 grid [2]: {tuple(pbase.shape)}, "
                  f"{tuple(geom.shape)}, {nprog} programs")
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec = nisa.engine.vector
    p = pid
    A = PMAX // UN                    # slots per (index column, gather column) of the batched gather
    lg = SPT.bit_length() - 1
    recT = rec.reshape((NTP * TMX, 2 * SPT))  # one row per (tile, trip)

    recG = nl.ndarray((2 * NIT, PMAX * UN), dtype=i32, buffer=nl.shared_hbm)
    metaF = nl.ndarray((2 * NIT, U * MF), dtype=i32, buffer=nl.shared_hbm)
    Vf = nl.ndarray((2 * KF, TR * KT), dtype=bf16, buffer=nl.shared_hbm)
    n_iter = nl.ndarray((1, 1), dtype=i32, buffer=nl.shared_hbm)

    # ---- trips per tile max(ceil(ucnt / SPT), 1), both programs' tiles: row j = tiles (2 j, 2 j + 1)
    u2 = nl.ndarray((NJ, 2), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=u2, src=ucnt.ap(pattern=[[2, NJ], [1, 2]], offset=0))
    nisa.tensor_scalar(dst=u2, data=u2, op0=nl.add, operand0=SPT - 1, engine=vec)
    nisa.tensor_scalar(dst=u2, data=u2, op0=nl.right_shift, operand0=lg, engine=vec)
    nisa.tensor_scalar(dst=u2, data=u2, op0=nl.maximum, operand0=1, engine=vec)
    tr2 = nl.ndarray((NJ, 2), dtype=bf16, buffer=nl.sbuf)       # exact small integers
    nisa.tensor_copy(dst=tr2, src=u2, engine=vec)
    ones = nl.ndarray((NJ, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=vec)
    tot_ps = nl.ndarray((1, 2), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_ps, stationary=ones, moving=tr2, accumulate=False)
    tot = nl.ndarray((1, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tot, src=tot_ps, engine=vec)
    nmax = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=tot, axis=1)
    ni = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)           # ceil(max / U) (U a power of 2)
    nisa.tensor_copy(dst=ni, src=nmax, engine=vec)
    nisa.tensor_scalar(dst=ni, data=ni, op0=nl.add, operand0=U - 1, engine=vec)
    nisa.tensor_scalar(dst=ni, data=ni, op0=nl.right_shift, operand0=U.bit_length() - 1, engine=vec)
    if p == 0:
        nisa.dma_copy(dst=n_iter[0:1, 0:1], src=ni)
    # chunks of 128 positions the attention reads: ceil((n_iter + 3) U / 128), at most NCKF
    nck = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nck, data=ni, op0=nl.add, operand0=3, op1=nl.multiply, operand1=U, engine=vec)
    nisa.tensor_scalar(dst=nck, data=nck, op0=nl.add, operand0=PMAX - 1, engine=vec)
    nisa.tensor_scalar(dst=nck, data=nck, op0=nl.right_shift, operand0=7, engine=vec)
    nisa.tensor_scalar(dst=nck, data=nck, op0=nl.minimum, operand0=NCKF, engine=vec)

    # ---- this program's tiles: inclusive / exclusive trip offsets on every partition (prefix matmul)
    trc = nl.ndarray((NJ, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trc, src=tr2[:, p:p + 1].broadcast(1, PMAX), engine=vec)
    li = nl.ndarray((NJ, NJ), dtype=i32, buffer=nl.sbuf)       # li[j', j] = j' - j
    nisa.iota(dst=li, pattern=[[-1, NJ]], offset=0, channel_multiplier=1)
    lf = nl.ndarray((NJ, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lf, src=li, engine=vec)
    linc = nl.ndarray((NJ, NJ), dtype=bf16, buffer=nl.sbuf)     # j' <= j
    nisa.tensor_scalar(dst=linc, data=lf, op0=nl.less_equal, operand0=0.0, engine=vec)
    off_ps = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=off_ps, stationary=trc, moving=linc, accumulate=False)
    offi = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)    # trips of tiles 0 .. j (inclusive)
    nisa.tensor_copy(dst=offi, src=off_ps, engine=vec)
    trbi = nl.ndarray((PMAX, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=trbi, src=ucnt.ap(pattern=[[0, PMAX], [2, NJ]], offset=p))
    nisa.tensor_scalar(dst=trbi, data=trbi, op0=nl.add, operand0=SPT - 1, engine=vec)
    nisa.tensor_scalar(dst=trbi, data=trbi, op0=nl.right_shift, operand0=lg, engine=vec)
    nisa.tensor_scalar(dst=trbi, data=trbi, op0=nl.maximum, operand0=1, engine=vec)
    trb = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trb, src=trbi, engine=vec)
    offe = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)    # exclusive
    nisa.tensor_tensor(dst=offe, data1=offi, data2=trb, op=nl.subtract, engine=vec)
    wrow = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)    # trip rows skipped per finished tile: 2 TMX - trips
    nisa.tensor_scalar(dst=wrow, data=trb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(2 * TMX),
                       engine=vec)
    pb = None
    if NW == 1:
        pb = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pb, src=pbase.ap(pattern=[[0, PMAX], [1, 1]], offset=0))
    else:  # window w's tiles [w NTw, (w + 1) NTw): pbase[w] = its row 0's prel - 10 w NTw (the host's chunk glue)
        NTw = NTP // NW
        pbw = nl.ndarray((PMAX, NW), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pbw, src=pbase.ap(pattern=[[0, PMAX], [1, NW]], offset=0))
        dpb = nl.ndarray((PMAX, NW - 1), dtype=f32, buffer=nl.sbuf)  # pbase[w] - pbase[w - 1] (exact: < 2^24)
        nisa.tensor_tensor(dst=dpb, data1=pbw[:, 1:NW], data2=pbw[:, 0:NW - 1], op=nl.subtract, engine=vec)
    lastpad = float((2 * (NJ - 1) + p) * TMX + TMX - 1)         # the last tile's padding trip row
    kio = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=kio, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    kf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)       # flat position of the partition in this chunk
    nisa.tensor_copy(dst=kf, src=kio, engine=vec)
    cc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)          # chunk index (DMA offsets)
    nisa.memset(dst=cc, value=0, engine=vec)
    # constant shift amounts r per (r, slot) for the rows' bits
    rsh = nl.ndarray((PMAX, TR, SPT), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=rsh, pattern=[[1, TR], [0, SPT]], offset=0, channel_multiplier=0)
    cks = 32 * SH                                               # own positions per local block of 8 groups
    nck_reg = nisa.register_alloc()
    nisa.register_load(nck_reg, nck)

    def chunk(_):
        S = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)   # tile j finished before position k
        nisa.tensor_scalar(dst=S, data=offi, op0=nl.less_equal, operand0=kf[:, 0:1], engine=vec)
        jj = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=jj, op=nl.add, data=S, axis=1)
        Sw = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=Sw, data1=S, data2=wrow, op=nl.multiply, engine=vec)
        radd = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=radd, op=nl.add, data=Sw, axis=1)
        E = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)   # position k starts tile j
        nisa.tensor_scalar(dst=E, data=offe, op0=nl.equal, operand0=kf[:, 0:1], engine=vec)
        first = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=first, op=nl.add, data=E, axis=1)
        L = nl.ndarray((PMAX, NJ), dtype=f32, buffer=nl.sbuf)   # position k ends tile j (offi[j] == k + 1)
        nisa.tensor_scalar(dst=L, data=offi, op0=nl.subtract, operand0=kf[:, 0:1], op1=nl.equal, operand1=1.0,
                           engine=vec)
        last = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=last, op=nl.add, data=L, axis=1)
        # trip row = (2 j + p) TMX + (k - offe[j]) = p TMX + k + sum over finished tiles (2 TMX - trips), clamped to
        # the last tile's padding trip past the stream
        rowf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=rowf, data=kf, op0=nl.add, operand0=float(p * TMX), op1=nl.add, operand1=radd)
        nisa.tensor_scalar(dst=rowf, data=rowf, op0=nl.minimum, operand0=lastpad, engine=vec)
        fl = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)   # tile, keep, o / m / l row, base
        nisa.tensor_scalar(dst=fl[:, 0:1], data=jj, op0=nl.minimum, operand0=float(NJ - 1), op1=nl.multiply,
                           operand1=2.0, engine=vec)
        nisa.tensor_scalar(dst=fl[:, 0:1], data=fl[:, 0:1], op0=nl.add, operand0=float(p), engine=vec)
        nisa.tensor_scalar(dst=fl[:, 1:2], data=first, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                           engine=vec)
        # row = tile on its last trip, else NTP: (tile - NTP) * last + NTP (exact small integers)
        nisa.tensor_scalar(dst=fl[:, 2:3], data=fl[:, 0:1], op0=nl.subtract, operand0=float(NTP), op1=nl.multiply,
                           operand1=last[:, 0:1], engine=vec)
        nisa.tensor_scalar(dst=fl[:, 2:3], data=fl[:, 2:3], op0=nl.add, operand0=float(NTP), engine=vec)
        if NW == 1:
            pbt = pb
        else:  # the tile's window's pbase: pbase[0] + sum over v >= 1 of (tile >= v NTw) (pbase[v] - pbase[v - 1])
            pbt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pbt, src=pbw[:, 0:1], engine=vec)
            for v in range(1, NW):
                ind = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ind, data=fl[:, 0:1], op0=nl.greater_equal, operand0=float(v * NTw),
                                   op1=nl.multiply, operand1=dpb[:, v - 1:v], engine=vec)
                nisa.tensor_tensor(dst=pbt, data1=pbt, data2=ind, op=nl.add, engine=vec)
        # base = prel of the tile's row 0 = pbase + 10 tile
        nisa.scalar_tensor_tensor(dst=fl[:, 3:4], data=fl[:, 0:1], op0=nl.multiply, operand0=float(TR), op1=nl.add,
                                  operand1=pbt)
        mi = nl.ndarray((PMAX, MF), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=mi, value=0, engine=vec)
        nisa.tensor_copy(dst=mi[:, 0:3], src=fl[:, 0:3], engine=vec)  # exact integers
        ri = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ri, src=rowf, engine=vec)
        rr = nl.ndarray((PMAX, 2 * SPT), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rr, src=recT.ap(pattern=[[2 * SPT, PMAX], [1, 2 * SPT]], offset=0, vector_offset=ri,
                                          indirect_dim=0))
        nisa.dma_copy(dst=metaF.reshape((2 * NCKF, PMAX * MF)).ap(pattern=[[MF, PMAX], [1, MF]],
                                                                  offset=p * NCKF * PMAX * MF, scalar_offset=cc,
                                                                  indirect_dim=0), src=mi)
        # recG: per iteration G[a UN + j, c] = group row of slot (j % NSUB) 128 + c A + a of trip j // NSUB.
        # rrP[k, s, a, c] = rr[k, slot s 128 + c A + a]; then per iteration its U positions (partitions u) ->
        # entries (a UN + u NSUB + s, c)
        rrP = nl.ndarray((PMAX, NSUB, A, UN), dtype=i32, buffer=nl.sbuf)
        for s in range(NSUB):
            nisa.tensor_copy(dst=rrP[:, s, :, :], src=rr.ap(pattern=[[2 * SPT, PMAX], [2, A], [2 * A, UN]],
                                                            offset=2 * s * PMAX), engine=vec)
        for it in range(PMAX // U):
            nisa.dma_copy(dst=recG.reshape((2 * NCKF, (PMAX // U) * PMAX * UN)).ap(
                              pattern=[[NSUB * UN, U], [UN, NSUB], [UN * UN, A], [1, UN]],
                              offset=p * NCKF * (PMAX // U) * PMAX * UN + it * PMAX * UN, scalar_offset=cc,
                              indirect_dim=0),
                          src=rrP.ap(pattern=[[NSUB * A * UN, U], [1, NSUB * A * UN]], offset=it * U * NSUB * A * UN))
        # V[r, (s, tok, slot)] = bit_r(word) * (kpos(g) <= base + r - tok)
        pk = rr.ap(pattern=[[2 * SPT, PMAX], [2, SPT]], offset=1)
        wd = nl.ndarray((PMAX, SPT), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=wd, data=pk, op0=nl.bitwise_and, operand0=(1 << WBITS) - 1, engine=vec)
        gg = nl.ndarray((PMAX, SPT), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gg, data=pk, op0=nl.right_shift, operand0=WBITS + 3, op1=nl.left_shift,
                           operand1=cks.bit_length() - 1, engine=vec)
        g7 = nl.ndarray((PMAX, SPT), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g7, data=pk, op0=nl.right_shift, operand0=WBITS, op1=nl.bitwise_and, operand1=7,
                           engine=vec)
        nisa.scalar_tensor_tensor(dst=gg, data=g7, op0=nl.left_shift, operand0=2, op1=nl.bitwise_or, operand1=gg)
        dpos = nl.ndarray((PMAX, SPT), dtype=f32, buffer=nl.sbuf)  # kpos(g) - base (exact: |values| < 2^24)
        nisa.tensor_copy(dst=dpos, src=gg, engine=vec)
        nisa.tensor_scalar(dst=dpos, data=dpos, op0=nl.subtract, operand0=fl[:, 3:4], engine=vec)
        bits = nl.ndarray((PMAX, TR, SPT), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=bits, data1=wd.expand_dim(1).broadcast(1, TR), data2=rsh, op=nl.right_shift,
                           engine=vec)
        nisa.tensor_scalar(dst=bits, data=bits, op0=nl.bitwise_and, operand0=1, engine=vec)
        Vt = nl.ndarray((PMAX, TR * KT), dtype=bf16, buffer=nl.sbuf)
        for r in range(TR):
            for tok in range(NTOK):
                nisa.scalar_tensor_tensor(dst=Vt.ap(pattern=[[TR * KT, PMAX], [KC, NSUB], [1, PMAX]],
                                                    offset=r * KT + tok * PMAX),
                                          data=dpos.reshape((PMAX, NSUB, PMAX)), op0=nl.less_equal,
                                          operand0=float(r - tok), op1=nl.multiply,
                                          operand1=bits.ap(pattern=[[TR * SPT, PMAX], [PMAX, NSUB], [1, PMAX]],
                                                           offset=r * SPT))
        nisa.dma_copy(dst=Vf.reshape((2 * NCKF, PMAX * TR * KT)).ap(pattern=[[TR * KT, PMAX], [1, TR * KT]],
                                                                    offset=p * NCKF * PMAX * TR * KT,
                                                                    scalar_offset=cc, indirect_dim=0), src=Vt)
        nisa.tensor_scalar(dst=kf, data=kf, op0=nl.add, operand0=float(PMAX), engine=vec)
        nisa.tensor_scalar(dst=cc, data=cc, op0=nl.add, operand0=1, engine=vec)

    nl.fori_loop(0, nck_reg, chunk)
    return recG, metaF, Vf, n_iter


def qsa_union_attn_pd(q, k_pool, v_pool, recG, metaF, Vf, n_iter, variant):
    """The union attention (module docstring). variant: a [1, v] shape tensor (contents unused; its shape keys
    every compile cache, the body stays in this entry): v = 1 K^T by DMA transposes, 2 compute only (no K / V DMA),
    3 DMA only (a junk sink), 4 per-slot gathers + TensorE K^T, 5 batched gathers + TensorE K^T (served); b the store
    form: 1 shared sink row, sync queue, 2 the round-3 skips (the hang's control), 3 = 1 with the gathers' skip, 4 per-
    program sink rows + transposed m / l from the Activation queue, 5 = 4 with m / l per element, 6 = 4 from the sync
    queue (served; module docstring)."""
    form = variant.shape[0]
    kernel_assert(form in (1, 2, 3, 4, 5, 6) and variant.shape[1] in (1, 2, 3, 4, 5),
                  f"qsa_union_attn_pd: variant [1 .. 6, 1 .. 5]: {tuple(variant.shape)}")
    mode = {1: "full", 2: "nodma", 3: "gather", 4: "slots", 5: "pe"}[variant.shape[1]]
    sink = form != 2                # o / m / l get sink rows (the stores of non-final trips stay in bounds)
    own = form in (4, 5, 6)         # a sink row per program (NTP + p), else one shared row NTP
    pack = form in (4, 6)           # m / l stored as one [2, 120] TensorE transpose (2 descriptors), else per element
    NIT2, UMF = metaF.shape
    U, NIT = UMF // MF, NIT2 // 2
    KT = Vf.shape[1] // TR
    NSUB = KT // KC
    UN = U * NSUB
    A = PMAX // UN
    NTP = q.shape[0]
    NR = k_pool.shape[0] * k_pool.shape[1] * k_pool.shape[2] * k_pool.shape[3] // GW
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    full, gather_only = mode != "gather", mode == "gather"
    ktr = mode in ("full", "nodma", "gather")   # K^T by indirect DMA transposes (else K rows + TensorE transposes)
    kernel_assert(KT in RINGS and U == RINGS[KT] and UMF == U * MF and NIT2 % 2 == 0 and Vf.shape[0] == NIT2 * U
                  and tuple(recG.shape) == (NIT2, PMAX * UN) and tuple(n_iter.shape) == (1, 1),
                  f"qsa_union_attn_pd: KT in {tuple(RINGS)} with U = {RINGS}, metaF [2 NIT, U {MF}], recG "
                  f"[2 NIT, 128 U NSUB], Vf [2 NIT U, 10 KT], n_iter [1, 1]: {tuple(metaF.shape)}, "
                  f"{tuple(recG.shape)}, {tuple(Vf.shape)}, {tuple(n_iter.shape)}")
    kernel_assert(tuple(q.shape) == (NTP, PR * D) and NTP % 2 == 0, f"q [NTP even, {PR * D}]: {tuple(q.shape)}")
    kernel_assert(k_pool.shape[1] * k_pool.shape[3] % GW == 0 and tuple(v_pool.shape) == tuple(k_pool.shape)
                  and NR < PADROW, f"pools of 1024-element group rows (< {PADROW}): {tuple(k_pool.shape)} / "
                  f"{tuple(v_pool.shape)}")
    kernel_assert(nprog == 2, f"qsa_union_attn_pd: the LNC2 grid [2] ({nprog} programs)")
    f32, bf16, i32, u32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.uint32, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)  # e4m3fn bytes (<= 240) read as Trainium e4m3
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    hw, sync = nisa.dge_mode.hwdge, nisa.engine.sync
    st_oob = nisa.oob_mode.error if sink else nisa.oob_mode.skip                       # o / m / l stores
    ga_oob = nisa.oob_mode.skip if form in (2, 3) else nisa.oob_mode.error             # K / V gathers (clamped)
    st_eng = act if form in (4, 5) else sync                                           # the stores' HWDGE queue
    k_rows, v_rows = k_in.reshape((NR, GW)), v_in.reshape((NR, GW))
    KTW = NTOK * PMAX * UN    # columns of one head-dim half of an iteration's K^T: (tok, gathered row n = UN slot + j)

    if gather_only:
        jsink = nl.ndarray((2 * PMAX, 4), dtype=f32, buffer=nl.shared_hbm)
    else:
        NO = NTP + (2 if own else int(sink))
        o = nl.ndarray((NO, PR * D), dtype=f32, buffer=nl.shared_hbm)
        m = nl.ndarray((NO, PR), dtype=f32, buffer=nl.shared_hbm)
        l = nl.ndarray((NO, PR), dtype=f32, buffer=nl.shared_hbm)

    # two static copies of everything an iteration owns, one per iteration parity h: the loop body runs two
    # iterations, and iteration h gathers the next iteration's K / V into set 1 - h while it computes from set h
    # K: ktr, per head-dim half K^T [128 dims, (tok, 128 UN gathered rows)] by an indirect DMA transpose of the pool
    # viewed as 128-element half rows (a 2D index tile needs one contiguous source row per index: NCC_IBVF077); else
    # K rows
    if ktr:
        Kt = [[nl.ndarray((PMAX, KTW), dtype=kdt, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
        Ci = [[nl.ndarray((PMAX, NTOK * UN), dtype=u32, buffer=nl.sbuf) for _ in range(2)] for _ in range(2)]
        kh_rows = k_in.reshape((NR * 2 * NTOK, PMAX))   # half row 8 g + 2 tok + dt of group row g
    else:
        Ks = [nl.ndarray((PMAX, UN, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(2)]
    Vs = [nl.ndarray((PMAX, UN, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(2)]
    G = [nl.ndarray((PMAX, UN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]        # recG rows (2 ahead)
    Cg = [nl.ndarray((PMAX, UN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]       # ... clamped to [0, NR - 1]
    for h, eng in ((0, vec), (1, nisa.engine.gpsimd)):  # stale / skipped slots: keep the buffers finite
        for t in (Kt[h] if ktr else [Ks[h]]) + [Vs[h]]:
            nisa.memset(dst=t, value=0.0, engine=eng)
    cnt = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)       # iteration index (rows of recG / metaF / Vf)
    if mode == "slots":
        vr = [nl.ndarray((PMAX, UN), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # per-slot index columns
    if gather_only:
        junk = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=junk, value=0.0, engine=vec)
        if kdt != bf16:
            kb1 = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        if vdt != bf16:
            vb1 = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    if full:
        Mt = [nl.ndarray((TR + 1, U, KT), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]  # V rows + a ones row
        for h in range(2):
            nisa.memset(dst=Mt[h], value=1.0, engine=vec)
        Qs = [nl.ndarray((PR, U, D), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        Me = [nl.ndarray((PMAX, U * MF), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # metaF row, every partition
        kcf = [nl.ndarray((PMAX, U), dtype=f32, buffer=nl.sbuf) for _ in range(2)]      # keep
        rbig = [nl.ndarray((PMAX, U), dtype=f32, buffer=nl.sbuf) for _ in range(2)]     # (1 - keep) RESET
        if not ktr:
            kT = [nl.ndarray((PMAX, 2, KT), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
            if kdt != bf16:
                kj_bf = nl.ndarray((PMAX, GW), dtype=bf16, buffer=nl.sbuf)
        qT = [nl.ndarray((PMAX, 2, PR), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        p_sb = nl.ndarray((PR, KT), dtype=bf16, buffer=nl.sbuf)
        pT = nl.ndarray((PMAX, KT // PMAX, PR), dtype=bf16, buffer=nl.sbuf)
        o_run = [nl.ndarray((PR, D), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        ml = [nl.ndarray((PR, 2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]   # [m | l]: one transpose (pack)
        mo, l_run = [t[:, 0:1] for t in ml], [t[:, 1:2] for t in ml]
        nm_run = [nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        if pack:
            mlT = [nl.ndarray((2, PR), dtype=f32, buffer=nl.sbuf) for _ in range(2)]  # rows m, l (partitions 0, 1)
        if own:
            Ro = [nl.ndarray((1, U), dtype=i32, buffer=nl.sbuf) for _ in range(2)]   # o / m / l row: NTP -> NTP + p
        for t in (o_run, ml, nm_run):  # finite state before the first trip (keep = 0 drops it)
            nisa.memset(dst=t[0], value=0.0, engine=vec)
            nisa.memset(dst=t[1], value=0.0, engine=vec)
        mt = nl.ndarray((PR, NSUB + 1), dtype=f32, buffer=nl.sbuf)   # -row max per sub-block | -m_run (reset)
        nm = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
        alpha = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
        alk = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
        lt = nl.ndarray((PR, NSUB), dtype=f32, buffer=nl.sbuf)
        ls = nl.ndarray((PR, 1), dtype=f32, buffer=nl.sbuf)
        # Rep [11, 120]: +2^20 at (r, 12 r + h), -2^20 on row 10 (bf16 exact)
        rpi = nl.ndarray((TR + 1, PR), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=rpi, pattern=[[1, PR]], offset=0, channel_multiplier=-HQ)
        rpf = nl.ndarray((TR + 1, PR), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rpf, src=rpi, engine=vec)
        inr = nl.ndarray((TR + 1, PR), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=inr, data=rpf, op0=nl.less_equal, operand0=float(HQ - 1), engine=vec)
        nisa.scalar_tensor_tensor(dst=inr, data=rpf, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=inr)
        pj = nl.ndarray((TR + 1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=pj, pattern=[[0, 1]], offset=0, channel_multiplier=1)
        pjf = nl.ndarray((TR + 1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pjf, src=pj, engine=vec)
        nisa.tensor_scalar(dst=pjf, data=pjf, op0=nl.equal, operand0=float(TR), op1=nl.multiply, operand1=-REP,
                           engine=vec)
        Rep = nl.ndarray((TR + 1, PR), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=Rep, data=inr, op0=nl.multiply, operand0=REP, op1=nl.add, operand1=pjf[:, 0:1],
                           engine=vec)
    # PSUM tiles are allocated where they are used, each within one block (NCC_IBIR092: a PSUM tile live into a loop)

    def read_g(h):
        """G[h] <- recG row cnt + 2 (the iteration two ahead of the one that issues the read)."""
        nisa.dma_copy(dst=G[h], src=recG.ap(pattern=[[UN, PMAX], [1, UN]], offset=2 * UN * PMAX, scalar_offset=cnt,
                                            indirect_dim=0), dge_mode=hw, engine=sync)

    def read_next(h, ahead):
        """Me / Mt[h] <- iteration cnt + ahead's metadata (every partition) and its V tiles (rows 0 .. 9)."""
        nisa.dma_copy(dst=Me[h], src=metaF.ap(pattern=[[0, PMAX], [1, U * MF]], offset=ahead * U * MF,
                                              scalar_offset=cnt, indirect_dim=0), dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=Mt[h][0:TR, :, :], src=Vf.reshape((NIT2, U * TR * KT)).ap(
                          pattern=[[KT, TR], [TR * KT, U], [1, KT]], offset=ahead * U * TR * KT, scalar_offset=cnt,
                          indirect_dim=0), dge_mode=hw, engine=sync)

    def load_q(h):
        """Qs[h][:, u] <- the q rows of trip u's tile (tile ids from Me[h], partition 0)."""
        for u in range(U):
            nisa.dma_copy(dst=Qs[h][:, u, :], src=q.ap(pattern=[[D, PR], [1, D]], offset=0,
                                                       scalar_offset=Me[h][0:1, u * MF:u * MF + 1], indirect_dim=0),
                          dge_mode=hw, engine=sync)

    def gather(h, ahead):
        """Ks / Vs[h] <- iteration cnt + ahead's U trips of group rows (software DGE). Batched: one [128, UN] gather
        per pool (DMA batching has no out-of-bounds skipping, so padding slots are clamped to the pools' last row and
        loaded; their keys are masked); ktr: K as K^T by one indirect DMA transpose per head-dim half of the half
        rows 8 Cg[p, c] + 2 tok + dt, index tile Ci[p, tok UN + c] read column-major: gathered row n = (tok UN + c)
        128 + a UN + j is token tok of slot c A + a of column j, so sub-block j's key tok 128 + slot lands at K^T
        column tok 1024 + UN slot + j = UN key + j. slots: one [128, 1] gather per column, its indices read from
        recG's batched order."""
        nisa.tensor_scalar(dst=Cg[h], data=G[h], op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1,
                           engine=vec)
        if ktr:
            for dt in range(2):
                for tok in range(NTOK):
                    nisa.tensor_scalar(dst=Ci[h][dt][:, tok * UN:(tok + 1) * UN], data=Cg[h], op0=nl.multiply,
                                       operand0=2 * NTOK, op1=nl.add, operand1=2 * tok + dt, engine=vec)
        if mode == "nodma":
            return
        if mode == "slots":
            # slot P = c A + a of column j sits at recG entry (a UN + j, c): per c, partitions c A .. c A + A - 1
            for c in range(UN):
                nisa.dma_copy(dst=vr[h][c * A:(c + 1) * A, :], src=recG.ap(
                                  pattern=[[UN * UN, A], [UN, UN]], offset=ahead * PMAX * UN + c, scalar_offset=cnt,
                                  indirect_dim=0), dge_mode=hw, engine=sync)
            nisa.tensor_scalar(dst=vr[h], data=vr[h], op0=nl.minimum, operand0=NR - 1, engine=vec)
            for j in range(UN):
                for rows, buf in ((k_rows, Ks[h]), (v_rows, Vs[h])):
                    nisa.dma_copy(dst=buf[:, j, :], src=rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0,
                                                                vector_offset=vr[h][:, j:j + 1], indirect_dim=0),
                                  oob_mode=ga_oob)
            return
        if ktr:  # src [n, d] -> dst [d, n] per head-dim half
            for dt in range(2):
                nisa.dma_transpose(dst=Kt[h][dt], src=kh_rows.ap(pattern=[[PMAX, NTOK * PMAX * UN], [1, PMAX]],
                                                                 offset=0, vector_offset=Ci[h][dt], indirect_dim=0),
                                   oob_mode=ga_oob)
        pools = ((v_rows, Vs[h]),) if ktr else ((k_rows, Ks[h]), (v_rows, Vs[h]))
        for rows, buf in pools:  # dst [128, UN, 1024]: gathered row n -> [n // UN, n % UN]
            nisa.dma_copy(dst=buf, src=rows.ap(pattern=[[GW, PMAX * UN], [1, GW]], offset=0, vector_offset=Cg[h],
                                               indirect_dim=0), oob_mode=ga_oob)

    def consts(h):
        mv = Me[h].reshape((PMAX, U, MF))
        nisa.tensor_copy(dst=kcf[h], src=mv[:, :, 1], engine=vec)
        nisa.tensor_scalar(dst=rbig[h], data=kcf[h], op0=nl.multiply, operand0=-RESET, op1=nl.add, operand1=RESET,
                           engine=vec)
        if own:  # row = the tile on its last trip, else this program's sink row NTP + p (the plan writes NTP)
            nisa.tensor_scalar(dst=Ro[h], data=mv[0:1, :, 2], op0=nl.greater_equal, operand0=NTP, op1=nl.multiply,
                               operand1=pid, engine=vec)
            nisa.tensor_tensor(dst=Ro[h], data1=Ro[h], data2=mv[0:1, :, 2], op=nl.add, engine=vec)

    def front(h, u):
        """qT / kT[u % 2] of trip u: Q^T by 2 and (not ktr) K^T by 8 NSUB bit-exact TensorE transposes."""
        qT_ps = nl.ndarray((PMAX, 2, PR), dtype=bf16, buffer=nl.psum)
        for dt in range(2):
            nisa.nc_transpose(dst=qT_ps[:, dt, :], data=Qs[h][:, u, dt * PMAX:(dt + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=qT[u % 2], src=qT_ps, engine=act)
        if ktr:
            return
        for s in range(NSUB):
            kT_ps = nl.ndarray((PMAX, 2, KC), dtype=bf16, buffer=nl.psum)  # one 2 KiB bank
            j = u * NSUB + s
            kj_src = Ks[h][:, j, :]
            if kdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
                nisa.activation(dst=kj_bf, op=nl.copy, data=kj_src)
                kj_src = kj_bf
            for dt in range(2):
                for tok in range(NTOK):
                    nisa.nc_transpose(dst=kT_ps[:, dt, tok * PMAX:(tok + 1) * PMAX],
                                      data=kj_src[:, tok * D + dt * PMAX:tok * D + (dt + 1) * PMAX], engine=pe)
            nisa.tensor_copy(dst=kT[u % 2][:, :, s * KC:(s + 1) * KC], src=kT_ps, engine=vec if s % 2 == 0 else act)

    def trip(h, u):
        """Trip u of an iteration of parity h (module docstring); o / m / l written on its tile's last trip."""
        c, b = u % 2, (u - 1) % 2
        s_ps = [nl.ndarray((PMAX, KC), dtype=f32, buffer=nl.psum) for _ in range(NSUB)]
        for dt in range(2):
            for s in range(NSUB):
                if ktr:  # sub-block j = u NSUB + s: key k at column UN k + j of the half's K^T
                    mv = Kt[h][dt].ap(pattern=[[KTW, PMAX], [UN, KC]], offset=u * NSUB + s)
                else:
                    mv = kT[c][:, dt, s * KC:(s + 1) * KC]
                nisa.nc_matmul(dst=s_ps[s][0:PR, :], stationary=qT[c][:, dt, :], moving=mv, accumulate=dt > 0)
        for s in range(NSUB):  # + 2^20 (V[r] - 1): 0 for a visible key, -2^20 for a masked one
            nisa.nc_matmul(dst=s_ps[s][0:PR, :], stationary=Rep, moving=Mt[h][:, u, s * KC:(s + 1) * KC],
                           accumulate=True)
        if u + 1 < U:  # the next trip's Q^T and K^T while this trip's statistics run
            front(h, u + 1)
        for s in range(NSUB):
            nisa.tensor_reduce(dst=mt[:, s:s + 1], op=nl.maximum, data=s_ps[s][0:PR, :], axis=1, negate=True)
        # -m of the running state: reset to RESET (m = -2^19) on the tile's first trip (keep = 0)
        nisa.scalar_tensor_tensor(dst=mt[:, NSUB:NSUB + 1], data=nm_run[b], op0=nl.multiply,
                                  operand0=kcf[h][0:PR, u:u + 1], op1=nl.add, operand1=rbig[h][0:PR, u:u + 1])
        nisa.tensor_reduce(dst=nm_run[c], op=nl.minimum, data=mt, axis=1)         # -m_new
        # alpha = exp(m_run - m_new) = exp(nm - nmr), times keep (a reset drops the previous tile's state)
        nisa.activation(dst=alpha, op=nl.exp, data=mt[:, NSUB:NSUB + 1], bias=nm_run[c], scale=-1.0)
        nisa.tensor_tensor(dst=alk, data1=alpha, data2=kcf[h][0:PR, u:u + 1], op=nl.multiply, engine=vec)
        # p = exp(s - m_new) from PSUM (fp32, fused sum, bf16 out)
        for s in range(NSUB):
            nisa.activation(dst=p_sb[:, s * KC:(s + 1) * KC], op=nl.exp, data=s_ps[s][0:PR, :], bias=nm_run[c],
                            scale=1.0, reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce,
                            reduce_res=lt[:, s:s + 1])
        nisa.tensor_reduce(dst=ls, op=nl.add, data=lt, axis=1)
        nisa.scalar_tensor_tensor(dst=l_run[c], data=l_run[b], op0=nl.multiply, operand0=alk, op1=nl.add,
                                  operand1=ls)
        # m = -nm, NEG where nothing was visible (l == 0)
        nisa.tensor_scalar(dst=mo[c], data=l_run[c], op0=nl.equal, operand0=0.0, op1=nl.multiply, operand1=NEG,
                           engine=vec)
        nisa.scalar_tensor_tensor(dst=mo[c], data=nm_run[c], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                                  operand1=mo[c])
        NPC = KT // PMAX
        for g8 in range((NPC + 7) // 8):
            pT_ps = nl.ndarray((PMAX, 8, PR), dtype=bf16, buffer=nl.psum)        # 1,920 B: one bank
            for i in range(8):
                ch = g8 * 8 + i
                nisa.nc_transpose(dst=pT_ps[:, i, :], data=p_sb[:, ch * PMAX:(ch + 1) * PMAX], engine=pe)
            nisa.tensor_copy(dst=pT[:, g8 * 8:(g8 + 1) * 8, :], src=pT_ps, engine=act if g8 % 2 == 0 else vec)
        pv_ps = nl.ndarray((PMAX, D), dtype=f32, buffer=nl.psum)
        for ch in range(NPC):
            s, tok = divmod(ch, NTOK)
            nisa.nc_matmul(dst=pv_ps[0:PR, :], stationary=pT[:, ch, :],
                           moving=Vs[h][:, u * NSUB + s, tok * D:(tok + 1) * D], accumulate=ch > 0)
        nisa.scalar_tensor_tensor(dst=o_run[c], data=o_run[b], op0=nl.multiply, operand0=alk, op1=nl.add,
                                  operand1=pv_ps[0:PR, :])
        orow = Ro[h][0:1, u:u + 1] if own else Me[h][0:1, u * MF + 2:u * MF + 3]
        nisa.dma_copy(dst=o.ap(pattern=[[D, PR], [1, D]], offset=0, scalar_offset=orow, indirect_dim=0), src=o_run[c],
                      dge_mode=hw, engine=st_eng, oob_mode=st_oob)
        if pack:  # [m | l] [120, 2] -> [2, 120] (fp32 TensorE transpose, exact): one 480 B row each
            mlT_ps = nl.ndarray((2, PR), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=mlT_ps, data=ml[c], engine=pe)
            nisa.tensor_copy(dst=mlT[c], src=mlT_ps, engine=vec)
            for t, row in ((m, 0), (l, 1)):
                nisa.dma_copy(dst=t.ap(pattern=[[PR, 1], [1, PR]], offset=0, scalar_offset=orow, indirect_dim=0),
                              src=mlT[c][row:row + 1, :], dge_mode=hw, engine=st_eng, oob_mode=st_oob)
        else:
            nisa.dma_copy(dst=m.ap(pattern=[[1, PR], [1, 1]], offset=0, scalar_offset=orow, indirect_dim=0),
                          src=mo[c], dge_mode=hw, engine=st_eng, oob_mode=st_oob)
            nisa.dma_copy(dst=l.ap(pattern=[[1, PR], [1, 1]], offset=0, scalar_offset=orow, indirect_dim=0),
                          src=l_run[c], dge_mode=hw, engine=st_eng, oob_mode=st_oob)

    def iteration(h):
        gather(1 - h, 1)    # iteration cnt + 1's K / V into the other set (indices read two iterations ahead)
        read_g(h)           # recG row cnt + 2 into G[h] (consumed by gather(h) during the previous iteration)
        if gather_only:     # the stub consumes one element of each gathered buffer of this iteration
            for j in range(UN):
                kj = Kt[h][j % 2][:, (j // 2) * PMAX * UN:(j // 2) * PMAX * UN + 1] if ktr else Ks[h][:, j, 0:1]
                if kdt != bf16:
                    nisa.activation(dst=kb1, op=nl.copy, data=kj)
                    kj = kb1
                vj = Vs[h][:, j, 0:1]
                if vdt != bf16:
                    nisa.activation(dst=vb1, op=nl.copy, data=vj)
                    vj = vb1
                nisa.tensor_tensor(dst=junk[:, 0:1], data1=junk[:, 0:1], data2=kj, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=junk[:, 1:2], data1=junk[:, 1:2], data2=vj, op=nl.add, engine=vec)
        else:
            read_next(1 - h, 1)  # iteration cnt + 1's metadata and V tiles
            consts(h)
            front(h, 0)
            for u in range(U):
                trip(h, u)
                if u == 0:      # the next iteration's q rows (its metadata has landed by now)
                    load_q(1 - h)
        nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)

    # ---- prologue: indices of iterations 0 and 1, iteration 0's metadata, V tiles, q and K / V
    nisa.memset(dst=cnt, value=pid * NIT - 2, engine=vec)
    read_g(0)                                   # recG row pid NIT
    nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
    read_g(1)                                   # recG row pid NIT + 1
    nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1, engine=vec)
    if full:
        read_next(0, 0)                         # cnt = pid NIT
        load_q(0)
    gather(0, 0)
    n_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=n_sb, src=n_iter[0:1, 0:1])
    nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.add, operand0=1, engine=vec)
    nisa.tensor_scalar(dst=n_sb, data=n_sb, op0=nl.right_shift, operand0=1, engine=vec)
    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=n_sb)

    def body(_):
        iteration(0)
        iteration(1)

    nl.fori_loop(0, n_reg, body)
    if gather_only:
        nisa.dma_copy(dst=jsink.ap(pattern=[[4, PMAX], [1, 4]], offset=pid * PMAX * 4), src=junk)
        return jsink
    return o, m, l


def _instr(op):
    """An ISA call's result as an `nisa.NkiInstruction` (some front ends return the bare operation)."""
    return op if isinstance(op, nisa.NkiInstruction) else nisa.NkiInstruction(op)


def prep_variant(lookup, barrier=None, delay=0):
    """`qsa_union_prep_pd` with a fixed block lookup (PREP_LOOKUPS), core barrier (None: PREP_BARRIER) and program-1
    delay (Vector ops, 0: none; test-only): a plain function for `nki.jit` (probe / tests / the tail diagnosis; the
    engine launches `qsa_union_prep_pd` with PREP_LOOKUP, PREP_BARRIER and no delay)."""
    b = PREP_BARRIER if barrier is None else bool(barrier)

    def kernel(gb, lbt):
        return qsa_union_prep_pd(gb, lbt, lookup=lookup, barrier=b, delay=delay)
    kernel.__name__ = kernel.__qualname__ = f"qsa_union_prep_pd_{lookup}_b{int(b)}_d{int(delay)}"
    return kernel
