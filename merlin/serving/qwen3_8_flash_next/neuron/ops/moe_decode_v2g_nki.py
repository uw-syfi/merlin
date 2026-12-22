"""Served-form decode MoE block v2g of one EP rank (plan 86): plan 65's one-launch v2 kernel (moe_decode_fused_v2_nki,
the port's copy, untouched) with the XLA glue around it folded in, so ONE launch is the whole `decode_pd.
fused_moe_block` of the decode forwards:
  - the padded-row fill (`decode_pd.fill_padded`): row r's input is x[fidx[r]] (`fill_index`: `decode_pd.
    fill_sources`, -1 = no live row anywhere -> a zero row), by indirect row gathers; a fidx = -1 row is zeroed by a
    predicated copy (never a multiply: the gathered row may hold NaN), so the kernel sees exactly fill_padded's rows;
  - the rank's shared-expert slice on every (filled) row, the torch path's numerics (`moe.shared_expert_torch`: bf16
    GEMM outputs, fp32 sigmoid gate, bf16 product), from sh_gt [H, 2 Is + 1] = [gate | up | gate row^T] and sh_dn
    [Is, H] (`shared_slice`); plan 79's in-kernel form (region megakernel, 303d1fd5), simulator-checked there;
  - the final bf16(routed + shared) (the torch path's .float() add and cast).
The routed math is v2's, instruction for instruction (router, exact top-10, the static parity expert loop, the overflow
trips, the combine), so the routed sum and the ids are bitwise v2's on the filled rows. Both programs write the
scratch's zero sink rows (plan 79's `sink_both`: NCC_IGCA133 in a megakernel when only program 0 did).

hot (part (b), a separate switch; off = (a) alone): overflow trips over each program's hot expert only. v2 cuts the
list U_p (ascending) into 128-row tiles and every overflow trip re-streams all 8 experts (j253: +148 us a trip, paid
on 2-6 ranks in 45 of 48 B16 layers, from hot experts: one expert takes > 128 of 384 rows). With hot:
  - both programs, from the shared affinity table: per group q its hot expert h_q = argmax of its experts' row counts
    (ties: the lowest k; PE counts with a ones stationary, so every partition holds them), a row's A membership (a
    non-hot expert of q) and B membership (h_q only = U_q - A_q), n_A,q;
  - the list U_q = [A rows | B rows], each ascending (nonzero_with_count over A columns then B columns); positions by
    PE prefix counts over A and over B (+ n_A,q); the main tile is U_p[0:128] with all 8 experts, as before;
  - when every n_A,q <= 128: max_q ceil(n_q / 128) - 1 hot trips, each on the next 128 entries (B rows or pads),
    loading only h_p's weights from a dynamic address (scalar_offset on the expert dim, HWDGE: moe_esplit_nki's
    device-proven form), h_p's per-row scales by a one-hot pick (exact), y = D (aff c_dn) as the first expert;
  - else (some program has more than 128 non-hot rows): the same number of full trips (v2's), in a second loop;
  - both trip counts from the shared counts on both programs (identical LNC2 trip counts; one loop runs 0 trips).
A row's sum keeps its fixed expert order; a B row computed in a hot trip is bitwise the row the main tile gives (its
other experts add aff 0 x D = +-0 there), so the output does not depend on which tile a row lands in.

Inputs (HBM): x [Tx, H] bf16 (Tx >= T), fidx [T, 1] int32 (or None: x's rows as they are, T = Tx), the router weight
gate_t [H, E] bf16 (or given top-10 ids tid / weights tw [T, 10] int32 / fp32: the routes entries), e0 [1, 1] int32,
the rank's E_L experts (wlay "r1": `moe_decode_fused.fused_operands` as the engine holds them, row-major [H, 2I] /
[I, H] per expert; "v2": `moe_decode_fused.v2_operands`), c_gu [E_L, 2I/128] / c_dn [E_L, H/128] fp32, and sh_gt /
sh_dn (router entries with the slice). Outputs: y [T, H] bf16, ids [T, 10] int32 (+ dbg [nprog, DBG_W] int32).

pipe_uni (V13, plan 127; with uni_ovf + uni_v2): the one overflow loop's units (one expert on one 128-row tile)
pipelined, the same units in the same order with the same math. Unit 0's weights load into the main pass's dead tail
slot s_h1 = (NE - eff_nslot) % eff_nslot behind its last experts, and unit 0's list entries and rows into prefetch
buffers. Unit u computes from slot s_h1 on its prefetched rows; unit u + 1's list entries and rows are gathered after
unit u's x^T and scales, its gate/up weights load after unit u's gate/up matmuls, its down weights after unit u's ctab
store (a past-the-end unit reads clamped addresses and is discarded). Bitwise the unpipelined loop at every T.

Timing-only options (stage 1 ablations, outputs meaningless): ablate "dma" (the expert passes stream the weights and
gather the tiles but skip every compute instruction) / "pe" (only the first nslot experts' weights are loaded, at
entry; the passes compute on those resident slots); static_trips k (perf-sim builds only: the overflow loop unrolled
k times instead of the register loop, which neuronx-cc's perf-sim does not follow).

Device rules kept from v2: every DMA at oob_mode error with in-bounds sink rows (fidx clamped to [0, Tx - 1] for the
gather), program ids only in access-pattern offsets (no program-dependent immediates, no program-only block), the
scratch writes and non-indirect reads on the hardware DGE queues, identical trip counts on both programs, gathers
<= 2,048 columns where new (the fill gathers: 1,280).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import DR, token_scales

PMAX = 128  # partitions; the FP8 block edge; rows per token tile
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
TOP_K = 10
ROUTE_BF16 = 4 * TOP_K  # packed packet route slice: 10 i32 ids (20 bf16) + 10 w_hi + 10 w_lo
TRG = 8  # BF16 x^T transposes per PSUM tile ([128, 8, 128] bf16 = one bank)
MAX_T = 8 * PMAX  # T / 2 <= 512 routed rows per program (4 row tiles: single launch for T <= 1024, incl. B24 K=3 T=768)
NSLOT = 2  # experts' weights in flight per program
DBG_W = 8  # dbg row: n_0, n_1, nA_0, nA_1, hot expert 0, hot expert 1, hot trips, full trips (-1: not computed)


def pkt_min_cols(H: int) -> int:
    """Minimum 16-BF16-aligned width holding H E4M3 bytes + A fp32 + 10 u32 ids + 10 w_hi + 10 w_lo."""
    raw = H // 2 + 2 + ROUTE_BF16
    return ((raw + 15) // 16) * 16


def pkt_cols(H: int) -> int:
    """Default CC-aligned packed FP8+route dispatch width in BF16 columns:
    - H >= 1024: 256-BF16 (512B) aligned -> at H = 2560, PW = 1536 BF16 = 3 x 512 = 3,072 B/row (40.0% smaller than
      BF16 5,120 B/row, exact 512-elem alignment like H = 2560, exact 4 KiB rank-slice alignment for EVERY served
      decode slice S in {4, 12, 16, 24, 32}; avoids the +57 us CC unaligned cliff measured at PW = 1328 in j423!).
    - H < 1024 (small unit-test shapes): 128-BF16 aligned -> at H = 512, PW = 384 BF16."""
    raw = H // 2 + 2 + ROUTE_BF16
    al = 256 if H >= 1024 else 128
    return ((raw + al - 1) // al) * al


def _chunks(n: int, step: int = PSUM_FMAX) -> list:
    """(start, size) of the PSUM-bank-wide column chunks of an n-wide output."""
    return [(c, min(step, n - c)) for c in range(0, n, step)]


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _v2g(x, fidx, gate_t, tid_in, tw_in, e0, w_gu, c_gu, w_dn, c_dn, sh=None, nslot=NSLOT, wlay="r1", hot=False,
         hot2=False, ctab_bf16=False, pkt_in=False, st_w=False, ov_sh=False, dn_flip=False, dr_dn=False,
         fast_sch=False, fe_opt=False, scat_c=False, pipe2=False, uni_ovf=False, uni_v2=False, comb_s2=False,
         mm_comb=False, p1_opt=False, sch_par=False, loop_opt=False, st_io=False, a_split=False, preload_fb=False,
         peel0=False, hot_db=False, pre_hot=False, pipe_uni=False, dbg=False, ablate=None, static_trips=None):
    Tx = x.shape[0]
    H = c_dn.shape[1] * PMAX if pkt_in else x.shape[1]
    T = Tx if fidx is None else fidx.shape[0]
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    KH, KD = H // PMAX, I // PMAX
    KH2 = KH // 2
    KDa = (KD + 1) // 2  # down K-tiles on the Sync queue (the rest on the Scalar queue)
    C2 = 2 * KD
    NE = EL // nprog  # experts of this program: e = nprog j + p
    TH = T // nprog  # routed / output rows of this program
    R0 = p * TH
    NRT = _cdiv(TH, PMAX)
    rows_m = [min(PMAX, TH - m * PMAX) for m in range(NRT)]
    NT = _cdiv(T, PMAX)  # row tiles of the whole batch
    rows_of = [min(PMAX, T - c * PMAX) for c in range(NT)]
    RL = NT * PMAX  # rows of the affinity table (T .. RL - 1: zero rows)
    RU = PMAX  # list entries per pass (one token tile)
    NTP = NT  # passes at most
    RLP = NTP * RU  # list slots per group (pads past n_q: PADT)
    LW = RLP + 1  # one list row: RLP slots and the count
    EW = EL + 1  # one affinity row: E_L affinities (parity-major) and A
    PADT = T  # pad token: the zero sink row of the q8 rows and of the affinity table
    CR = RLP + 1  # rows of one program's compact table: the list slots and the zero row
    ZROW = RLP
    YP_STRIDE = T + PMAX  # rows per program in direct-scatter y_part: [0..T-1] live + [T..T+127] unique pad sinks
    R = PMAX
    routes = (gate_t is None) and (not pkt_in)
    E = 0 if (routes or pkt_in) else gate_t.shape[1]
    PW = x.shape[1] if pkt_in else 0
    PW2 = PW // 2
    ROUTE_OFF = H // 2 + 2
    hot_on = hot and T > RU  # (b): at T <= RU nothing can overflow, so the hot schedule is skipped
    eff_nslot = min(nslot, NE)
    hot2_on = hot_on and hot2 and NE >= 2 and eff_nslot >= 2  # V3: up to 2 resident hot experts before full fallback
    uni_ovf_on = uni_ovf and hot_on  # V7: 1 single flat overflow scf.for loop for hot1, hot2, and fallback!
    uni_v2_on = uni_ovf_on and uni_v2  # V8: 0-table SBUF counter + in-SBUF FP32 ysum (zero uw_* HBM / prev_y!)
    fast_sch_on = fast_sch and hot2_on and (not dbg) and (static_trips is None)  # V4: skip hot1/hot2 & 2x scan when nit==0
    p1_opt_on = p1_opt and (not pkt_in) and (not routes)  # V9 Cut A: Phase-1 TensorE/Vec overlap + deferred sh_dn & xq_h barrier
    sch_par_on = sch_par and hot_on and (not fast_sch_on)  # V9: 4-GpSimd parallel A/B nonzero_with_count at half width RLP
    hoist_ureg = (loop_opt and uni_v2_on and T > RU and ablate not in ("front", "front_notopk", "front_nocomb",
                  "front_nosch", "f1_base", "f1_quant", "pe_noloop") and (static_trips is None))
    a_split_on = a_split and hot_on and ((not uni_ovf_on) or uni_v2_on) and (not fast_sch_on)
    peel0_on = peel0 and hot_on and (not uni_ovf_on) and (not pre_hot) and (static_trips is None)
    hot_db_on = hot_db and peel0_on
    pre_hot_on = (pre_hot and hot_on and (not uni_ovf_on) and (not fast_sch_on) and (not peel0)
                  and (static_trips is None) and (eff_nslot >= (3 if hot2_on else 2)))
    s_h1 = (NE - eff_nslot) % eff_nslot if pre_hot_on else 0
    s_h2 = (NE - eff_nslot + 1) % eff_nslot if pre_hot_on else 1
    kernel_assert(nprog <= 2, "the LNC2 grid at most")
    kernel_assert(0 < T <= MAX_T and T % nprog == 0 and TH <= 4 * PMAX,
                  f"moe_decode_v2g needs T <= {MAX_T} rows (T / 2 <= 512), got {T}")
    kernel_assert(fidx is None or tuple(fidx.shape) == (T, 1),
                  f"fidx must be [T, 1], got {None if fidx is None else tuple(fidx.shape)}")
    kernel_assert(H % (2 * PMAX) == 0 and I % PMAX == 0 and H % 2 == 0, f"H {H} / I {I} not supported")
    kernel_assert(not pkt_in or (pkt_min_cols(H) <= PW <= 2048 and PW % 16 == 0),
                  f"pkt_in expects PW in [{pkt_min_cols(H)}, 2048] mult of 16, got {tuple(x.shape)}")
    kernel_assert(routes or pkt_in or (tuple(gate_t.shape) == (H, E) and TOP_K < E <= PSUM_FMAX),
                  "gate_t must be [H, E<=512]")
    kernel_assert(not routes or (tuple(tid_in.shape) == (T, TOP_K) and tuple(tw_in.shape) == (T, TOP_K)),
                  "tid / tw must be [T, 10]")
    kernel_assert(tuple(e0.shape) == (1, 1), f"e0 must be [1, 1], got {tuple(e0.shape)}")
    kernel_assert(EL % nprog == 0 and EL <= PMAX and 16 * nprog <= PMAX, f"E_L {EL} not supported")
    kernel_assert(not sch_par_on or 32 * nprog <= PMAX, f"sch_par needs 32 * nprog <= {PMAX}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    kernel_assert(tuple(c_gu.shape) == (EL, C2) and tuple(c_dn.shape) == (EL, KH),
                  f"scales must be [E_L, {C2}] / [E_L, {KH}], got {tuple(c_gu.shape)} / {tuple(c_dn.shape)}")
    kernel_assert(2 * KD * R <= 2048, f"I {I}: the h transposes must fit one PSUM bank")
    kernel_assert(not (dn_flip or dr_dn) or len(_chunks(H)) <= 8, f"H {H}: dn_flip/dr_dn needs <= 8 PSUM banks")
    kernel_assert(nslot >= 1 and NE >= 1, f"nslot {nslot} / NE {NE} not supported")
    kernel_assert(wlay in ("v2", "r1"), f"weight layout {wlay} not supported")
    kernel_assert(ablate in (None, "dma", "pe", "front", "front_notopk", "front_nocomb", "front_nosch",
                             "f1_base", "f1_quant", "pe_setup", "pe_gu", "pe_silu", "pe_noloop"), f"ablate {ablate}")
    kernel_assert(not (scat_c and fast_sch), "scat_c skips inv; disable fast_sch")
    kernel_assert(not (uni_ovf and (fast_sch or scat_c or static_trips is not None)),
                  "uni_ovf requires standard ctab schedule")
    kernel_assert(not mm_comb or (uni_ovf and uni_v2 and ctab_bf16 and T % 2 == 0 and not scat_c and not fast_sch),
                  "mm_comb requires uni_ovf + uni_v2 + ctab_bf16 + even T")
    kernel_assert(not (p1_opt and fast_sch), "p1_opt requires standard schedule (disable fast_sch)")
    kernel_assert(not (a_split and ((uni_ovf and not uni_v2) or fast_sch or not hot)),
                  "a_split requires hot without fast_sch or legacy uni_ovf")
    kernel_assert(not (a_split and uni_ovf and uni_v2 and mm_comb), "a_split + uni_v2 does not support mm_comb")
    kernel_assert(not (peel0 and (uni_ovf or fast_sch or scat_c or mm_comb or pre_hot or not hot)),
                  "peel0 requires hot ctab schedule without uni_ovf/fast_sch/scat_c/mm_comb/pre_hot")
    kernel_assert(not (hot_db and not peel0), "hot_db requires peel0")
    kernel_assert(not (pre_hot and (uni_ovf or fast_sch or pipe2 or peel0 or not hot)),
                  "pre_hot requires hot without uni_ovf/fast_sch/pipe2/peel0")
    kernel_assert(not pipe_uni or (hot and uni_ovf and uni_v2 and not mm_comb and not loop_opt and not pipe2
                                   and static_trips is None and ablate in (None, "dma", "pe")),
                  "pipe_uni requires hot + uni_ovf + uni_v2 without mm_comb/loop_opt/pipe2/static_trips")
    kernel_assert(sh is None or (not routes and not pkt_in), "the shared slice rides on the router entry (its x^T)")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    i32 = nl.int32
    u32 = nl.uint32
    u8 = nl.uint8
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    hw = nisa.dge_mode.hwdge
    # every write into the HBM scratch and every non-indirect read of it on the hardware DGE queues (v2 / round 1's
    # device-proven form, j247); only the vector_offset gathers (indirect) run on the software DGE.
    # V4 (`st_w=True`): read-only static weights use static DMA (no hwdge ScalarE contention, zero FIFO head-of-line
    # blocking of affd/xq_h/tokh/tk behind 10-15 MB of preloaded weights!).
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec = nisa.engine.vector
    pe = nisa.engine.tensor
    f1_early = ablate in ("f1_base", "f1_quant")
    do_experts = ablate not in ("front", "front_notopk", "front_nocomb", "front_nosch", "f1_base", "f1_quant")
    do_compute = ablate not in ("dma", "pe_setup", "front", "front_notopk", "front_nocomb", "front_nosch",
                                "f1_base", "f1_quant")
    do_setup_math = ablate not in ("dma", "front", "front_notopk", "front_nocomb", "front_nosch",
                                   "f1_base", "f1_quant")
    do_topk = ablate != "front_notopk"
    do_sched = ablate not in ("front_nosch", "f1_base", "f1_quant")
    do_comb = ablate not in ("front_nocomb", "front_nosch", "f1_base", "f1_quant")
    stream = ablate not in ("pe", "pe_setup", "pe_gu", "pe_silu", "pe_noloop",
                            "front", "front_notopk", "front_nocomb", "front_nosch", "f1_base", "f1_quant")
    # V13: at T <= RU there is no overflow loop (hot_on off), so nothing is pipelined or prefetched there
    pipe_uni_on = pipe_uni and uni_v2_on and do_experts
    s_pu = (NE - eff_nslot) % eff_nslot  # pipe_uni's slot: dead after the main pass's expert NE - eff_nslot

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=i32, buffer=nl.shared_hbm)
    dbg_out = nl.ndarray((nprog, DBG_W), dtype=i32, buffer=nl.shared_hbm) if dbg else None
    cdt = bf16 if ctab_bf16 else f32
    # shared scratch (each program writes its own rows, then a core_barrier)
    xq_h = nl.ndarray((T + 1, H), dtype=fp8, buffer=nl.shared_hbm)  # q8(x / A); sink row T = 0
    affd = nl.ndarray((RL + 1, EW), dtype=f32, buffer=nl.shared_hbm)  # aff (parity-major) | A; rows T.. RL = 0
    y_exch = None
    if scat_c:
        # V5 direct-scatter table: [nprog * (T + 128), H] replaces ctab + Phase-2 inv + Step-4 5.24 MB SWDGE gather!
        y_part = nl.ndarray((nprog * YP_STRIDE, H), dtype=cdt, buffer=nl.shared_hbm)
        ctab = None
    elif mm_comb and do_comb:
        # V8 Matmul-Combine exchange: [nprog * T, H] bf16 replaces ctab + Phase-2 inv + Step-4 SWDGE (len(core0)==3!)
        y_part = None
        ctab = None
        y_exch = nl.ndarray((nprog * T, H), dtype=bf16, buffer=nl.shared_hbm)
    elif do_comb:
        y_part = None
        ctab = nl.ndarray((nprog * CR, H), dtype=cdt, buffer=nl.shared_hbm)  # program q's sums at rows q CR + position
    else:
        y_part = None
        ctab = None
    tokh = nl.ndarray((2 * RLP if sch_par_on else LW, 1), dtype=i32, buffer=nl.private_hbm)  # this program's list U_p and its count
    if uni_ovf_on and not uni_v2_on:
        MAX_TR = NT - 1
        MAX_UNI = MAX_TR * NE
        uw_kpos = nl.ndarray((MAX_UNI, 1), dtype=i32, buffer=nl.private_hbm)
        uw_eid = nl.ndarray((MAX_UNI, 1), dtype=i32, buffer=nl.private_hbm)
        uw_j = nl.ndarray((MAX_UNI, 1), dtype=f32, buffer=nl.private_hbm)
        uw_fst = nl.ndarray((MAX_UNI, 1), dtype=f32, buffer=nl.private_hbm)

    # ---- weights: slot s holds expert j's gate/up [128, KH, 2I] and down [128, KD, H].
    # Allocate at most 2 slots at entry so Phase 1 stays <= 165 KiB/part even at T=1024; with fe_opt=True, weight
    # slots are allocated in Phase 2 (after Phase 1 temps die -> -75 KiB/part in Phase 1!) and preloaded behind Phase 2.
    nslot0 = min(eff_nslot, 2)
    gu_sb = ([nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(nslot0)]
             if (do_experts and not fe_opt) else [])
    dn_sb = ([nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(nslot0)]
             if (do_experts and not fe_opt) else [])

    def load(j, s):
        e = nprog * j + p
        if st_w:
            if wlay == "v2":  # 1 contiguous 3.28 MB gu + 1 contiguous 1.64 MB dn static DMA per expert
                nisa.dma_copy(dst=gu_sb[s],
                              src=wg.ap(pattern=[[KH * 2 * I, PMAX], [2 * I, KH], [1, 2 * I]],
                                        offset=e * PMAX * KH * 2 * I))
                nisa.dma_copy(dst=dn_sb[s],
                              src=wd.ap(pattern=[[KD * H, PMAX], [H, KD], [1, H]],
                                        offset=e * PMAX * KD * H))
            else:  # r1 row-major: KH contiguous 160 KiB gu + KD contiguous 320 KiB dn static DMA bursts!
                for k in range(KH):
                    nisa.dma_copy(dst=gu_sb[s][:, k, :],
                                  src=wg.ap(pattern=[[2 * I, PMAX], [1, 2 * I]],
                                            offset=e * H * 2 * I + k * PMAX * 2 * I))
                for k in range(KD):
                    nisa.dma_copy(dst=dn_sb[s][:, k, :],
                                  src=wd.ap(pattern=[[H, PMAX], [1, H]],
                                            offset=e * I * H + k * PMAX * H))
            return
        for h2 in range(2):
            if wlay == "v2":  # partition q's K-tiles: one contiguous run
                src = wg.ap(pattern=[[KH * 2 * I, PMAX], [2 * I, KH2], [1, 2 * I]],
                            offset=e * PMAX * KH * 2 * I + h2 * KH2 * 2 * I)
            else:  # round 1's row-major [H, 2I]: KH2 runs of 2I per partition
                src = wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]],
                            offset=e * H * 2 * I + h2 * KH2 * PMAX * 2 * I)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :], src=src, dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
        for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
            if nk:
                if wlay == "v2":
                    src = wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]], offset=e * PMAX * KD * H + k0 * H)
                else:  # [I, H] row-major
                    src = wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]], offset=e * I * H + k0 * PMAX * H)
                nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :], src=src, dge_mode=hw, engine=q)

    # ---- routing inputs first on both queues (the router does not wait behind the weight stream).
    # With fe_opt=True, issue static HWDGE loads (gT, scales, shg/shd, e0, sinks) BEFORE SWDGE xr fill gathers so
    # 2.93 MB of HWDGE router/shared weights overlap 100% in parallel with 1.31 MB of SWDGE fill gathers!
    if fidx is not None:  # the padded-row fill: row r reads x[fidx[r]] (indirect row gathers of <= 128 rows)
        fsb = nl.ndarray((PMAX, NRT), dtype=i32, buffer=nl.sbuf)
        fsf = nl.ndarray((PMAX, NRT), dtype=f32, buffer=nl.sbuf)
        fcl = nl.ndarray((PMAX, NRT), dtype=i32, buffer=nl.sbuf)  # the gathered row, clamped in bounds
        fneg = nl.ndarray((PMAX, NRT), dtype=u8, buffer=nl.sbuf)  # fidx < 0: the zero row
    if pkt_in:
        pk = [nl.ndarray((PMAX, PW), dtype=bf16, buffer=nl.sbuf) for _ in range(NRT)]
    else:
        xr = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)
        if not routes:
            gT = nl.ndarray((PMAX, KH, E), dtype=bf16, buffer=nl.sbuf)  # K-tile k: router rows k 128 .. k 128 + 127
        else:
            tid_sb = nl.ndarray((PMAX, NRT, TOP_K), dtype=i32, buffer=nl.sbuf)
            tw_sb = nl.ndarray((PMAX, NRT, TOP_K), dtype=f32, buffer=nl.sbuf)

    def load_x_tiles():
        if pkt_in:
            # Track M2: packed [Tx, PW] BF16 rows (H E4M3 bytes + A fp32 + 10 u32 ids + 10 w_hi + 10 w_lo).
            for m in range(NRT):
                n, r0 = rows_m[m], R0 + m * PMAX
                if fidx is None:
                    for h2 in range(2):
                        nisa.dma_copy(dst=pk[m][0:n, h2 * PW2:(h2 + 1) * PW2],
                                      src=x[r0:r0 + n, h2 * PW2:(h2 + 1) * PW2], dge_mode=hw,
                                      engine=sync if h2 == 0 else actq)
                    continue
                nisa.dma_copy(dst=fsb[0:n, m:m + 1], src=fidx[r0:r0 + n, 0:1], dge_mode=hw, engine=sync)
                nisa.tensor_copy(dst=fsf[0:n, m:m + 1], src=fsb[0:n, m:m + 1], engine=vec)
                nisa.tensor_scalar(dst=fneg[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.less, operand0=0.0, engine=vec)
                nisa.tensor_scalar(dst=fsf[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.maximum, operand0=0.0,
                                   op1=nl.minimum, operand1=float(Tx - 1), engine=vec)
                nisa.tensor_copy(dst=fcl[0:n, m:m + 1], src=fsf[0:n, m:m + 1], engine=vec)
                nisa.dma_copy(dst=pk[m][0:n, 0:PW],
                              src=x.ap(pattern=[[PW, n], [1, PW]], offset=0, vector_offset=fcl[0:n, m:m + 1],
                                       indirect_dim=0))
                nisa.tensor_copy_predicated(dst=pk[m][0:n, :], src=0.0, predicate=fneg[0:n, m:m + 1].broadcast(1, PW))
        else:
            if p1_opt_on and fidx is not None:
                # V9 Cut A1: batch all NRT fidx loads + clamps BEFORE issuing the 2 * NRT SWDGE row gathers
                for m in range(NRT):
                    n, r0 = rows_m[m], R0 + m * PMAX
                    nisa.dma_copy(dst=fsb[0:n, m:m + 1], src=fidx[r0:r0 + n, 0:1], dge_mode=hw,
                                  engine=sync if m % 2 == 0 else actq)
                for m in range(NRT):
                    n = rows_m[m]
                    nisa.tensor_copy(dst=fsf[0:n, m:m + 1], src=fsb[0:n, m:m + 1], engine=vec)
                    nisa.tensor_scalar(dst=fneg[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.less, operand0=0.0,
                                       engine=vec)
                    nisa.tensor_scalar(dst=fsf[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.maximum, operand0=0.0,
                                       op1=nl.minimum, operand1=float(Tx - 1), engine=vec)
                    nisa.tensor_copy(dst=fcl[0:n, m:m + 1], src=fsf[0:n, m:m + 1], engine=vec)
                for m in range(NRT):
                    n = rows_m[m]
                    for h2 in range(2):
                        nisa.dma_copy(dst=xr[0:n, m, h2 * (H // 2):(h2 + 1) * (H // 2)],
                                      src=x.ap(pattern=[[H, n], [1, H // 2]], offset=h2 * (H // 2),
                                               vector_offset=fcl[0:n, m:m + 1], indirect_dim=0))
                for m in range(NRT):
                    n = rows_m[m]
                    nisa.tensor_copy_predicated(dst=xr[0:n, m, :], src=0.0,
                                                predicate=fneg[0:n, m:m + 1].broadcast(1, H))
                return
            for m in range(NRT):
                n, r0 = rows_m[m], R0 + m * PMAX
                if fidx is None:
                    for h2 in range(2):
                        nisa.dma_copy(dst=xr[0:n, m, h2 * (H // 2):(h2 + 1) * (H // 2)],
                                      src=x[r0:r0 + n, h2 * (H // 2):(h2 + 1) * (H // 2)], dge_mode=hw,
                                      engine=sync if h2 == 0 else actq)
                    continue
                nisa.dma_copy(dst=fsb[0:n, m:m + 1], src=fidx[r0:r0 + n, 0:1], dge_mode=hw, engine=sync)
                nisa.tensor_copy(dst=fsf[0:n, m:m + 1], src=fsb[0:n, m:m + 1], engine=vec)  # exact (|fidx| < 2^24)
                nisa.tensor_scalar(dst=fneg[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.less, operand0=0.0, engine=vec)
                nisa.tensor_scalar(dst=fsf[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.maximum, operand0=0.0,
                                   op1=nl.minimum, operand1=float(Tx - 1), engine=vec)
                nisa.tensor_copy(dst=fcl[0:n, m:m + 1], src=fsf[0:n, m:m + 1], engine=vec)
                for h2 in range(2):
                    nisa.dma_copy(dst=xr[0:n, m, h2 * (H // 2):(h2 + 1) * (H // 2)],
                                  src=x.ap(pattern=[[H, n], [1, H // 2]], offset=h2 * (H // 2),
                                           vector_offset=fcl[0:n, m:m + 1], indirect_dim=0))
                nisa.tensor_copy_predicated(dst=xr[0:n, m, :], src=0.0, predicate=fneg[0:n, m:m + 1].broadcast(1, H))

    if f1_early:
        # V8 Phase-1 micro-X-ray: isolate fill+xr+y_out (f1_base) vs +quant+xq_h+barrier (f1_quant) inside x_front_nosch
        load_x_tiles()
        t_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_i, src=e0[0:1, 0:1])
        if ablate == "f1_quant":
            ab_q = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
            sc_q = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
            x8_q = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
            for m in range(NRT):
                n, r0 = rows_m[m], R0 + m * PMAX
                nisa.tensor_scalar_reduce(dst=ab_q[0:n, :], data=xr[0:n, m, :], op0=nl.abs, operand0=0.0,
                                          reduce_op=nl.maximum, reduce_res=sc_q[0:n, 0:1])
                token_scales(sc_q[0:n, 1:2], sc_q[0:n, 2:3], sc_q[0:n, 0:1], sc_q[0:n, 3:4])
                nisa.tensor_scalar(dst=x8_q[0:n, :], data=xr[0:n, m, :], op0=nl.multiply, operand0=sc_q[0:n, 2:3],
                                   engine=vec)
                nisa.dma_copy(dst=xq_h[r0:r0 + n, 0:H], src=x8_q[0:n, :], dge_mode=hw, engine=actq)
            if nprog > 1:
                nisa.core_barrier(data=xq_h, cores=(0, 1))
            q_k = nl.ndarray((1, 16), dtype=fp8, buffer=nl.sbuf)
            q_f = nl.ndarray((1, 16), dtype=f32, buffer=nl.sbuf)
            q_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_k, src=xq_h[p:p + 1, 0:16], dge_mode=hw, engine=sync)
            nisa.tensor_copy(dst=q_f, src=q_k, engine=vec)
            nisa.tensor_copy(dst=q_i, src=q_f[0:1, 0:1], engine=vec)
            nisa.tensor_tensor(dst=t_i, data1=t_i, data2=q_i, op=nl.add, engine=vec)
        w_t = nl.ndarray((1, 16), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_t, src=wg[0:1, 0:16])
        nisa.dma_copy(dst=w_t, src=wd[0:1, 0:16])
        bf_t = nl.ndarray((1, 1), dtype=bf16, buffer=nl.sbuf)
        f_t = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        if not routes and not pkt_in:
            nisa.dma_copy(dst=bf_t, src=gate_t[0:1, 0:1])
        nisa.dma_copy(dst=f_t, src=c_gu[0:1, 0:1])
        nisa.dma_copy(dst=f_t, src=c_dn[0:1, 0:1])
        if sh is not None:
            nisa.dma_copy(dst=bf_t, src=sh[0][0:1, 0:1])
            nisa.dma_copy(dst=bf_t, src=sh[1][0:1, 0:1])
        nisa.dma_copy(dst=ids_out[p:p + 1, 0:1], src=t_i, dge_mode=hw, engine=sync)
        for m in range(NRT):
            n, r0 = rows_m[m], R0 + m * PMAX
            nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=xr[0:n, m, :], dge_mode=hw,
                          engine=sync if m % 2 == 0 else actq)
        return (y_out, ids_out, dbg_out) if dbg else (y_out, ids_out)

    if not fe_opt:
        load_x_tiles()
    if not pkt_in:
        if not routes:
            if st_w or st_io:
                for k in range(KH):  # 100% contiguous 128 KiB static DMA bursts per K-tile
                    nisa.dma_copy(dst=gT[:, k, :], src=gate_t.ap(pattern=[[E, PMAX], [1, E]], offset=k * PMAX * E))
            else:
                for h2 in range(2):
                    nisa.dma_copy(dst=gT[:, h2 * KH2:(h2 + 1) * KH2, :],
                                  src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, KH2], [1, E]],
                                                offset=h2 * KH2 * PMAX * E),
                                  dge_mode=hw, engine=sync if h2 == 0 else actq)
        else:
            for m in range(NRT):
                n, r0 = rows_m[m], R0 + m * PMAX
                nisa.dma_copy(dst=tid_sb[0:n, m, :], src=tid_in[r0:r0 + n, 0:TOP_K], dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=tw_sb[0:n, m, :], src=tw_in[r0:r0 + n, 0:TOP_K], dge_mode=hw, engine=actq)
    # the experts' scales (every partition), all of this program's experts at once (tiny < 1 KB, keep hwdge 0-stride)
    cg_all = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
    cd_all = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cg_all, src=c_gu.ap(pattern=[[0, PMAX], [nprog * C2, NE], [1, C2]], offset=p * C2),
                  dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=cd_all, src=c_dn.ap(pattern=[[0, PMAX], [nprog * KH, NE], [1, KH]], offset=p * KH),
                  dge_mode=hw, engine=actq)
    # Phase-1 tiny inputs (shared slice weights, e0, sink rows) BEFORE the heavy expert weight preload so Phase 1
    # compute starts immediately and overlaps completely with load(0..nslot0-1) instead of stalling behind 9.8 MB DMA!
    if sh is not None:  # the shared slice's weights (static, small)
        sh_gt, sh_dn = sh
        IS = sh_dn.shape[0]
        SW = 2 * IS + 1
        kernel_assert(tuple(sh_gt.shape) == (H, SW) and tuple(sh_dn.shape) == (IS, H) and IS <= PMAX
                      and SW <= PSUM_FMAX, f"shared slice operands sh_gt [H, 2 Is + 1] / sh_dn [Is, H], got "
                      f"{tuple(sh_gt.shape)} / {tuple(sh_dn.shape)}")
        shg = nl.ndarray((PMAX, KH, SW), dtype=bf16, buffer=nl.sbuf)  # K-tile k: rows k 128 .. of [g | u | w_g]
        shd = nl.ndarray((IS, H), dtype=bf16, buffer=nl.sbuf)
        if st_w or st_io:
            for k in range(KH):
                nisa.dma_copy(dst=shg[:, k, :], src=sh_gt.ap(pattern=[[SW, PMAX], [1, SW]], offset=k * PMAX * SW))
            nisa.dma_copy(dst=shd, src=sh_dn[0:IS, 0:H])
        else:
            nisa.dma_copy(dst=shg, src=sh_gt.ap(pattern=[[SW, PMAX], [PMAX * SW, KH], [1, SW]], offset=0), dge_mode=hw,
                          engine=sync)
            nisa.dma_copy(dst=shd, src=sh_dn[0:IS, 0:H], dge_mode=hw, engine=actq)

    # ---- constants and sink rows
    e0b = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0b, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0b, engine=vec)
    iota_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # column q NE + k: expert nprog k + q
    for q in range(nprog):
        nisa.iota(dst=iota_e[:, q * NE:(q + 1) * NE], pattern=[[nprog, NE]], offset=q)
    # the shared scratch's sink rows (read by pad slots after the barrier), written by BOTH programs (the same bytes):
    # the two programs issue the same instructions (plan 79: a program-0-only block gave NCC_IGCA133)
    z8 = nl.ndarray((1, H), dtype=fp8, buffer=nl.sbuf)
    nisa.memset(dst=z8, value=0.0)
    nisa.dma_copy(dst=xq_h[T:T + 1, 0:H], src=z8, dge_mode=hw, engine=actq)
    za = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=za, value=0.0)
    nisa.dma_copy(dst=affd[T:RL + 1, 0:EW], src=za[0:RL + 1 - T, :], dge_mode=hw, engine=sync)
    zrow_early = loop_opt and do_comb and (not scat_c) and (not mm_comb)
    if zrow_early:
        # V9 loop_opt: write ctab's zero sink row here alongside z8/za so it never drains at the fori_loop entry!
        zrow = nl.ndarray((1, H), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=zrow, value=0.0)
        nisa.dma_copy(dst=ctab[p * CR + ZROW:p * CR + ZROW + 1, 0:H], src=zrow, dge_mode=hw, engine=actq)
    if scat_c:
        # Zero this core's T live rows of y_part via static DMA before Phase-1 core_barrier (hidden behind Phase 1;
        # core_barrier(y_part) drains all zero writes cleanly before Step 3's SWDGE scatter!).
        zy = nl.ndarray((PMAX, H), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=zy, value=0.0)
        for c in range(NT):
            nc_ = rows_of[c]
            nisa.dma_copy(dst=y_part[p * YP_STRIDE + c * PMAX:p * YP_STRIDE + c * PMAX + nc_, 0:H], src=zy[0:nc_, :])
    if fe_opt:
        load_x_tiles()
    if do_experts and not fe_opt:
        for s in range(nslot0):  # the first experts' weights: static addresses, overlapped with Phase 1 compute
            load(s, s)
    elif not do_experts:  # ablate="front*": keep w_gu/w_dn referenced in the NKI graph via a 16-byte touch (0 HBM cost)
        w_touch = nl.ndarray((1, 16), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_touch, src=wg[0:1, 0:16])
        nisa.dma_copy(dst=w_touch, src=wd[0:1, 0:16])

    # ---- 1. routing of this program's rows, tile by tile
    affA = nl.ndarray((PMAX, NRT, EW), dtype=f32, buffer=nl.sbuf)  # aff | A of my rows
    nisa.memset(dst=affA, value=0.0)
    if p1_opt_on:
        x8_db = nl.ndarray((PMAX, NRT, H), dtype=fp8, buffer=nl.sbuf)  # V9: double-buffered x8 (0 WAR stall on xq_h!)
        x8 = None
    else:
        x8_db = None
        x8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    w10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    id10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    lid = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    tmp_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    idi = nl.ndarray((PMAX, TOP_K), dtype=i32, buffer=nl.sbuf)
    if not pkt_in:
        sca = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # amax, A, 1 / A, tmp
        ab = nl.ndarray((PMAX, H), dtype=f32 if fe_opt else bf16, buffer=nl.sbuf)
    if not do_topk:
        nisa.memset(dst=id10, value=0.0)
    if not routes and not pkt_in:
        xT = nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf)
        lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
        v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
        sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)  # -max, sum, 1 / sum
        ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    if sh is not None:
        if p1_opt_on:
            # V9 Cut A: defer sh_dn + shy allocation until Phase 2 (overlapped with GpSimd nonzero_with_count + load!)
            sgu_all = nl.ndarray((PMAX, NRT, 2 * IS), dtype=bf16, buffer=nl.sbuf)
            sgt_all = nl.ndarray((PMAX, NRT, 1), dtype=f32, buffer=nl.sbuf)
            shy = None
        else:
            sgu_all = sgt_all = None
            shy = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)  # bf16(sigmoid(x w_g) bf16(h sh_dn)) per row
            sgu = nl.ndarray((PMAX, 2 * IS), dtype=bf16, buffer=nl.sbuf)
            ssl = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
            shh = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
            sgt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            shT = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.sbuf)
            sdn = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        if p1_opt_on:
            # V9 Cut A: overlap TensorE (xT + router plg) with VectorE/DMA (x_quant + dual-queue xq_h), and overlap
            # TensorE (sh_gt psh) with VectorE/ScalarE (topk + softmax + affA + affd/ids_out DMAs); defer sh_dn!
            for k0 in range(0, KH, TRG):
                g = min(TRG, KH - k0)
                pt = nl.ndarray((PMAX, TRG, PMAX), dtype=bf16, buffer=nl.psum)
                for jj in range(g):
                    nisa.nc_transpose(dst=pt[:, jj, 0:n], data=xr[0:n, m, (k0 + jj) * PMAX:(k0 + jj + 1) * PMAX],
                                      engine=pe)
                nisa.tensor_copy(dst=xT[:, k0:k0 + g, 0:n], src=pt[:, 0:g, 0:n], engine=vec)
            plg = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for k in range(KH):
                nisa.nc_matmul(dst=plg[0:n, 0:E], stationary=xT[:, k, 0:n], moving=gT[:, k, :], accumulate=k > 0)
            # VectorE x_quant + dual-queue xq_h DMA overlapped 100% with plg on TensorE!
            nisa.tensor_scalar_reduce(dst=ab[0:n, :], data=xr[0:n, m, :], op0=nl.abs, operand0=0.0,
                                      reduce_op=nl.maximum, reduce_res=sca[0:n, 0:1])
            token_scales(sca[0:n, 1:2], sca[0:n, 2:3], sca[0:n, 0:1], sca[0:n, 3:4])
            nisa.tensor_scalar(dst=x8_db[0:n, m, :], data=xr[0:n, m, :], op0=nl.multiply, operand0=sca[0:n, 2:3],
                               engine=vec)
            nisa.dma_copy(dst=xq_h[r0:r0 + n, 0:H], src=x8_db[0:n, m, :], dge_mode=hw,
                          engine=sync if m % 2 == 0 else actq)
            nisa.tensor_copy(dst=affA[0:n, m, EL:EW], src=sca[0:n, 1:2], engine=vec)
            nisa.tensor_copy(dst=lg[0:n, :], src=plg[0:n, 0:E], engine=vec)
            if sh is not None:
                # Launch sh_gt TensorE matmuls while xT is hot and while VectorE/ScalarE run topk + softmax + affA!
                psh = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for k in range(KH):
                    nisa.nc_matmul(dst=psh[0:n, 0:SW], stationary=xT[:, k, 0:n], moving=shg[:, k, :], accumulate=k > 0)
            if do_topk:
                nisa.max8(dst=v8[0][0:n, :], src=lg[0:n, :])
                nisa.nc_match_replace8(dst=lg2[0:n, :], data=lg[0:n, :], vals=v8[0][0:n, :], imm=-3.0e38,
                                       dst_idx=i8[0][0:n, :])
                nisa.max8(dst=v8[1][0:n, :], src=lg2[0:n, :])
                nisa.nc_match_replace8(dst=lg[0:n, :], data=lg2[0:n, :], vals=v8[1][0:n, :], imm=-3.0e38,
                                       dst_idx=i8[1][0:n, :])
                nisa.tensor_copy(dst=v10[0:n, 0:8], src=v8[0][0:n, :], engine=vec)
                nisa.tensor_copy(dst=v10[0:n, 8:TOP_K], src=v8[1][0:n, 0:TOP_K - 8], engine=vec)
                nisa.tensor_copy(dst=id10[0:n, 0:8], src=i8[0][0:n, :], engine=vec)
                nisa.tensor_copy(dst=id10[0:n, 8:TOP_K], src=i8[1][0:n, 0:TOP_K - 8], engine=vec)
                nisa.tensor_scalar(dst=sm[0:n, 0:1], data=v8[0][0:n, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
                nisa.activation(dst=ex[0:n, :], op=nl.exp, data=v10[0:n, :], bias=sm[0:n, 0:1])
                nisa.tensor_reduce(dst=sm[0:n, 1:2], op=nl.add, data=ex[0:n, :], axis=1)
                nisa.reciprocal(dst=sm[0:n, 2:3], data=sm[0:n, 1:2])
                nisa.tensor_scalar(dst=w10[0:n, :], data=ex[0:n, :], op0=nl.multiply, operand0=sm[0:n, 2:3], engine=vec)
            else:
                nisa.tensor_copy(dst=w10[0:n, :], src=lg[0:n, 0:TOP_K], engine=vec)
            nisa.tensor_scalar(dst=lid[0:n, :], data=id10[0:n, :], op0=nl.subtract, operand0=e0f[0:n, :], engine=vec)
            for j in range(TOP_K):
                nisa.tensor_scalar(dst=affA[0:n, m, 0:EL] if j == 0 else tmp_e[0:n, :], data=iota_e[0:n, :],
                                   op0=nl.equal, operand0=lid[0:n, j:j + 1], op1=nl.multiply,
                                   operand1=w10[0:n, j:j + 1], engine=vec)
                if j:
                    nisa.tensor_tensor(dst=affA[0:n, m, 0:EL], data1=affA[0:n, m, 0:EL], data2=tmp_e[0:n, :],
                                       op=nl.add, engine=vec)
            nisa.tensor_copy(dst=idi[0:n, :], src=id10[0:n, :], engine=vec)
            nisa.dma_copy(dst=affd[r0:r0 + n, 0:EW], src=affA[0:n, m, :], dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=ids_out[r0:r0 + n, 0:TOP_K], src=idi[0:n, :], dge_mode=hw, engine=actq)
            if sh is not None:
                nisa.tensor_copy(dst=sgu_all[0:n, m, :], src=psh[0:n, 0:2 * IS], engine=vec)
                nisa.activation(dst=sgt_all[0:n, m, :], op=nl.sigmoid, data=psh[0:n, 2 * IS:SW])
            continue
        if pkt_in:
            # Unpack pre-quantized E4M3 x/A, scale A, exact router ids and (w_hi, w_lo) directly from pkt!
            nisa.tensor_copy(dst=x8[0:n, :], src=pk[m].view(fp8)[0:n, 0:H], engine=vec)
            nisa.dma_copy(dst=xq_h[r0:r0 + n, 0:H], src=x8[0:n, :], dge_mode=hw, engine=actq)
            nisa.tensor_copy(dst=affA[0:n, m, EL:EW], src=pk[m].view(f32)[0:n, H // 4:H // 4 + 1], engine=vec)
            nisa.tensor_copy(dst=id10[0:n, :], src=pk[m].view(u32)[0:n, H // 4 + 1:H // 4 + 1 + TOP_K], engine=vec)
            nisa.tensor_tensor(dst=w10[0:n, :], data1=pk[m][0:n, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K],
                               data2=pk[m][0:n, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K], op=nl.add, engine=vec)
        else:
            if fe_opt:
                nisa.tensor_scalar_reduce(dst=ab[0:n, :], data=xr[0:n, m, :], op0=nl.abs, operand0=0.0,
                                          reduce_op=nl.maximum, reduce_res=sca[0:n, 0:1])
            else:
                nisa.activation(dst=ab[0:n, :], op=nl.abs, data=xr[0:n, m, :])
                nisa.tensor_reduce(dst=sca[0:n, 0:1], op=nl.maximum, data=ab[0:n, :], axis=1)
            token_scales(sca[0:n, 1:2], sca[0:n, 2:3], sca[0:n, 0:1], sca[0:n, 3:4])
            nisa.tensor_scalar(dst=x8[0:n, :], data=xr[0:n, m, :], op0=nl.multiply, operand0=sca[0:n, 2:3], engine=vec)
            nisa.dma_copy(dst=xq_h[r0:r0 + n, 0:H], src=x8[0:n, :], dge_mode=hw, engine=actq)
            nisa.tensor_copy(dst=affA[0:n, m, EL:EW], src=sca[0:n, 1:2], engine=vec)
            if routes:
                nisa.tensor_copy(dst=id10[0:n, :], src=tid_sb[0:n, m, :], engine=vec)
                nisa.tensor_copy(dst=w10[0:n, :], src=tw_sb[0:n, m, :], engine=vec)
            else:
                for k0 in range(0, KH, TRG):
                    g = min(TRG, KH - k0)
                    pt = nl.ndarray((PMAX, TRG, PMAX), dtype=bf16, buffer=nl.psum)
                    for jj in range(g):
                        nisa.nc_transpose(dst=pt[:, jj, 0:n], data=xr[0:n, m, (k0 + jj) * PMAX:(k0 + jj + 1) * PMAX],
                                          engine=pe)
                    nisa.tensor_copy(dst=xT[:, k0:k0 + g, 0:n], src=pt[:, 0:g, 0:n], engine=vec)
                plg = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for k in range(KH):  # fp32 PSUM over the K-tiles in order (round 1's sum order)
                    nisa.nc_matmul(dst=plg[0:n, 0:E], stationary=xT[:, k, 0:n], moving=gT[:, k, :], accumulate=k > 0)
                nisa.tensor_copy(dst=lg[0:n, :], src=plg[0:n, 0:E], engine=vec)
                if sh is not None and ov_sh:
                    # V4 overlap: launch sh_gt TensorE matmuls immediately while VectorE/ScalarE run max8+softmax!
                    psh = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                    for k in range(KH):
                        nisa.nc_matmul(dst=psh[0:n, 0:SW], stationary=xT[:, k, 0:n], moving=shg[:, k, :],
                                       accumulate=k > 0)
                if do_topk:
                    nisa.max8(dst=v8[0][0:n, :], src=lg[0:n, :])
                    nisa.nc_match_replace8(dst=lg2[0:n, :], data=lg[0:n, :], vals=v8[0][0:n, :], imm=-3.0e38,
                                           dst_idx=i8[0][0:n, :])
                    nisa.max8(dst=v8[1][0:n, :], src=lg2[0:n, :])
                    nisa.nc_match_replace8(dst=lg[0:n, :], data=lg2[0:n, :], vals=v8[1][0:n, :], imm=-3.0e38,
                                           dst_idx=i8[1][0:n, :])
                if sh is not None and ov_sh:
                    nisa.tensor_copy(dst=sgu[0:n, :], src=psh[0:n, 0:2 * IS], engine=vec)
                    nisa.activation(dst=sgt[0:n, :], op=nl.sigmoid, data=psh[0:n, 2 * IS:SW])
                    nisa.activation(dst=ssl[0:n, :], op=nl.silu, data=sgu[0:n, 0:IS])
                    nisa.tensor_tensor(dst=shh[0:n, :], data1=ssl[0:n, :], data2=sgu[0:n, IS:2 * IS], op=nl.multiply,
                                       engine=vec)
                    pst = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.psum)
                    nisa.nc_transpose(dst=pst[:, 0:n], data=shh[0:n, :], engine=pe)
                    nisa.tensor_copy(dst=shT[:, 0:n], src=pst[:, 0:n], engine=vec)
                if do_topk:
                    nisa.tensor_copy(dst=v10[0:n, 0:8], src=v8[0][0:n, :], engine=vec)
                    nisa.tensor_copy(dst=v10[0:n, 8:TOP_K], src=v8[1][0:n, 0:TOP_K - 8], engine=vec)
                    nisa.tensor_copy(dst=id10[0:n, 0:8], src=i8[0][0:n, :], engine=vec)
                    nisa.tensor_copy(dst=id10[0:n, 8:TOP_K], src=i8[1][0:n, 0:TOP_K - 8], engine=vec)
                    nisa.tensor_scalar(dst=sm[0:n, 0:1], data=v8[0][0:n, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
                    nisa.activation(dst=ex[0:n, :], op=nl.exp, data=v10[0:n, :], bias=sm[0:n, 0:1])
                    nisa.tensor_reduce(dst=sm[0:n, 1:2], op=nl.add, data=ex[0:n, :], axis=1)
                    nisa.reciprocal(dst=sm[0:n, 2:3], data=sm[0:n, 1:2])
                    nisa.tensor_scalar(dst=w10[0:n, :], data=ex[0:n, :], op0=nl.multiply, operand0=sm[0:n, 2:3],
                                       engine=vec)
                else:  # ablate="front_notopk": feed lg directly into w10 so router GEMM cannot be DCE'd
                    nisa.tensor_copy(dst=w10[0:n, :], src=lg[0:n, 0:TOP_K], engine=vec)
                if sh is not None and not ov_sh:
                    # x [g | u | w_g]: fp32 PSUM over the K-tiles; x g and x u rounded to bf16 (torch's bf16 GEMMs), the
                    # gate logit stays fp32 (torch: F.linear(x.float(), w_g.float()))
                    psh = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                    for k in range(KH):
                        nisa.nc_matmul(dst=psh[0:n, 0:SW], stationary=xT[:, k, 0:n], moving=shg[:, k, :],
                                       accumulate=k > 0)
                    nisa.tensor_copy(dst=sgu[0:n, :], src=psh[0:n, 0:2 * IS], engine=vec)
                    nisa.activation(dst=ssl[0:n, :], op=nl.silu, data=sgu[0:n, 0:IS])
                    nisa.tensor_tensor(dst=shh[0:n, :], data1=ssl[0:n, :], data2=sgu[0:n, IS:2 * IS], op=nl.multiply,
                                       engine=vec)
                    nisa.activation(dst=sgt[0:n, :], op=nl.sigmoid, data=psh[0:n, 2 * IS:SW])
                    pst = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.psum)
                    nisa.nc_transpose(dst=pst[:, 0:n], data=shh[0:n, :], engine=pe)
                    nisa.tensor_copy(dst=shT[:, 0:n], src=pst[:, 0:n], engine=vec)
                    for c0, cw in _chunks(H):  # h sh_dn, rounded to bf16, then the fp32 gate, rounded once more
                        psd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                        nisa.nc_matmul(dst=psd[0:n, 0:cw], stationary=shT[:, 0:n], moving=shd[:, c0:c0 + cw])
                        nisa.tensor_copy(dst=sdn[0:n, c0:c0 + cw], src=psd[0:n, 0:cw], engine=vec)
                    nisa.tensor_scalar(dst=shy[0:n, m, :], data=sdn[0:n, :], op0=nl.multiply, operand0=sgt[0:n, 0:1],
                                       engine=vec)
        # local ids and the dense affinities (parity-major columns)
        nisa.tensor_scalar(dst=lid[0:n, :], data=id10[0:n, :], op0=nl.subtract, operand0=e0f[0:n, :], engine=vec)
        for j in range(TOP_K):
            nisa.tensor_scalar(dst=affA[0:n, m, 0:EL] if j == 0 else tmp_e[0:n, :], data=iota_e[0:n, :],
                               op0=nl.equal, operand0=lid[0:n, j:j + 1], op1=nl.multiply, operand1=w10[0:n, j:j + 1],
                               engine=vec)
            if j:
                nisa.tensor_tensor(dst=affA[0:n, m, 0:EL], data1=affA[0:n, m, 0:EL], data2=tmp_e[0:n, :],
                                   op=nl.add, engine=vec)
        nisa.tensor_copy(dst=idi[0:n, :], src=id10[0:n, :], engine=vec)
        nisa.dma_copy(dst=ids_out[r0:r0 + n, 0:TOP_K], src=idi[0:n, :], dge_mode=hw, engine=actq)
        nisa.dma_copy(dst=affd[r0:r0 + n, 0:EW], src=affA[0:n, m, :], dge_mode=hw, engine=sync)
        if sh is not None and ov_sh:
            # Overlap sh_dn TensorE matmuls with affd/ids_out DMAs (shy isn't needed until Step 4!)
            for c0, cw in _chunks(H):
                psd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psd[0:n, 0:cw], stationary=shT[:, 0:n], moving=shd[:, c0:c0 + cw])
                nisa.tensor_copy(dst=sdn[0:n, c0:c0 + cw], src=psd[0:n, 0:cw], engine=vec)
            nisa.tensor_scalar(dst=shy[0:n, m, :], data=sdn[0:n, :], op0=nl.multiply, operand0=sgt[0:n, 0:1],
                               engine=vec)
    if nprog > 1:
        nisa.core_barrier(data=affd, cores=(0, 1))
        if not p1_opt_on:
            nisa.core_barrier(data=xq_h, cores=(0, 1))
        if scat_c:
            nisa.core_barrier(data=y_part, cores=(0, 1))

    def run_sh_dn():
        """V9 Cut A: deferred shared down-proj (pure TensorE + VectorE, 0 HBM DMA), executed while GpSimd runs
        nonzero_with_count and HWDGE preloads expert weights 0..1! 100% bitwise identical to s5."""
        nonlocal shy
        if not (p1_opt_on and sh is not None):
            return
        shy = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)
        ssl_d = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
        shh_d = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
        shT_d = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.sbuf)
        sdn_d = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        for m in range(NRT):
            n = rows_m[m]
            nisa.activation(dst=ssl_d[0:n, :], op=nl.silu, data=sgu_all[0:n, m, 0:IS])
            nisa.tensor_tensor(dst=shh_d[0:n, :], data1=ssl_d[0:n, :], data2=sgu_all[0:n, m, IS:2 * IS],
                               op=nl.multiply, engine=vec)
            pst = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pst[:, 0:n], data=shh_d[0:n, :], engine=pe)
            nisa.tensor_copy(dst=shT_d[:, 0:n], src=pst[:, 0:n], engine=vec)
            for c0, cw in _chunks(H):
                psd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psd[0:n, 0:cw], stationary=shT_d[:, 0:n], moving=shd[:, c0:c0 + cw])
                nisa.tensor_copy(dst=sdn_d[0:n, c0:c0 + cw], src=psd[0:n, 0:cw], engine=vec)
            nisa.tensor_scalar(dst=shy[0:n, m, :], data=sdn_d[0:n, :], op0=nl.multiply,
                               operand0=sgt_all[0:n, m, 0:1], engine=vec)

    if not do_sched:
        if p1_opt_on and nprog > 1:
            nisa.core_barrier(data=xq_h, cores=(0, 1))
        run_sh_dn()
        # ablate="front_nosch": keep Phase 1 (affd/xq_h/shared) alive and write shy directly to y_out (0 Phase 2/3/4!)
        af_keep = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        af_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=af_keep, src=affd[p:p + 1, 0:1], dge_mode=hw, engine=sync)
        nisa.tensor_copy(dst=af_i, src=af_keep, engine=vec)
        nisa.dma_copy(dst=ids_out[p:p + 1, 0:1], src=af_i, dge_mode=hw, engine=sync)
        if sh is None:
            yo_z = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=yo_z, value=0.0)
        for m in range(NRT):
            n, r0 = rows_m[m], R0 + m * PMAX
            src_y = shy[0:n, m, :] if sh is not None else yo_z[0:n, :]
            nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=src_y, dge_mode=hw, engine=sync if m % 2 == 0 else actq)
        return (y_out, ids_out, dbg_out) if dbg else (y_out, ids_out)

    # ---- 2. schedule (every row, both programs): memberships, U_q, n_q, trips, my rows' positions
    affl = nl.ndarray((PMAX, NT, EW), dtype=f32, buffer=nl.sbuf)  # every tile whole (rows T .. RL - 1 read as 0)
    for c in range(NT):
        nisa.dma_copy(dst=affl[:, c, :], src=affd[c * PMAX:(c + 1) * PMAX, 0:EW], dge_mode=hw,
                      engine=sync if c % 2 == 0 else actq)
    if fe_opt and do_experts:
        # V5 fe_opt: allocate & preload slots 0..nslot0-1 AFTER Phase 1 (zero FIFO blocking of affd/xq_h/gT AND
        # -75 KiB/part SBUF in Phase 1; slot 2+ loads right after tk DMA so tokh/tk are never FIFO-blocked either!).
        for s in range(nslot0):
            gu_sb.append(nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf))
            dn_sb.append(nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf))
            load(s, s)
    elif eff_nslot > nslot0 and do_experts and not fast_sch_on:
        # Phase 1 temps (~60-70 KiB/part) are dead and affl is already queued ahead: allocate slot 2+ outside all
        # loops (NCC_IGCA040) and preload expert 2+ overlapped with Phase 2 schedule + tile_setup!
        for s in range(nslot0, eff_nslot):
            gu_sb.append(nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf))
            dn_sb.append(nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf))
            load(s, s)
    mx = nl.ndarray((PMAX, NT, nprog), dtype=f32, buffer=nl.sbuf)
    memf = nl.ndarray((PMAX, NT, nprog), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=memf, value=0.0)
    for c in range(NT):
        n = rows_of[c]
        for q in range(nprog):
            nisa.tensor_reduce(dst=mx[0:n, c, q:q + 1], op=nl.maximum, data=affl[0:n, c, q * NE:(q + 1) * NE],
                               axis=1)
        nisa.tensor_scalar(dst=memf[0:n, c, :], data=mx[0:n, c, :], op0=nl.greater, operand0=0.0, engine=vec)
    memb = nl.ndarray((PMAX, NT, nprog), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=memb, src=memf, engine=vec)
    ones_b = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    pcnt = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
    for c in range(NT):  # n_q: members per group (exact small integers)
        nisa.nc_matmul(dst=pcnt[0:1, 0:nprog], stationary=ones_b, moving=memb[:, c, :], accumulate=c > 0)
    cnt = nl.ndarray((1, nprog), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt, src=pcnt[0:1, 0:nprog], engine=vec)
    # passes per group #{k : RU k < n_q}; trips = max_q passes - 1 (>= 0): the same on both programs
    thr = nl.ndarray((1, NTP), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=thr, pattern=[[RU, NTP]], offset=0)
    cmp = nl.ndarray((1, NTP), dtype=f32, buffer=nl.sbuf)
    ntl = nl.ndarray((1, nprog), dtype=f32, buffer=nl.sbuf)
    for q in range(nprog):
        nisa.tensor_scalar(dst=cmp, data=thr, op0=nl.less, operand0=cnt[0:1, q:q + 1], engine=vec)
        nisa.tensor_reduce(dst=ntl[0:1, q:q + 1], op=nl.add, data=cmp, axis=1)
    nit_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nit_f, op=nl.maximum, data=ntl, axis=1)
    nisa.tensor_scalar(dst=nit_f, data=nit_f, op0=nl.subtract, operand0=1.0, op1=nl.maximum, operand1=0.0,
                       engine=vec)
    nit = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nit, src=nit_f, engine=vec)
    NP16 = 16 * nprog
    if fast_sch_on:
        # V4 fast-path Phase 2: when max_q n_q <= 128 (nit == 0, ~90% of ranks/layers at T=512!), bypass the
        # entire hot1/hot2 expert-count & 2x-RLP (1024-col) nonzero_with_count schedule and run a fast RLP (512-col)
        # scan + NC=2 prefix-count! Both programs derive identical has_ovf / no_ovf from shared nit_f (B08 lockstep).
        # Every SBUF buffer used in either loop is hoisted outside (NCC_IGCA040).
        has_ovf_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        no_ovf_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=has_ovf_f, data=nit_f, op0=nl.greater, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=no_ovf_f, data=has_ovf_f, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                           engine=vec)
        has_ovf = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        no_ovf = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=has_ovf, src=has_ovf_f, engine=vec)
        nisa.tensor_copy(dst=no_ovf, src=no_ovf_f, engine=vec)

        # Shared constants & own-row memberships computed once outside both loops
        li = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=li, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
        r0t = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=r0t, pattern=[[TH, nprog]], offset=0)
        nisa.tensor_scalar(dst=li, data=li, op0=nl.add, operand0=r0t[:, p:p + 1], engine=vec)
        lmask = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
        mxm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
        memm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
        for m in range(NRT):
            n = rows_m[m]
            for q in range(nprog):
                nisa.tensor_reduce(dst=mxm[0:n, m, q:q + 1], op=nl.maximum, data=affA[0:n, m, q * NE:(q + 1) * NE],
                                   axis=1)
            nisa.tensor_scalar(dst=memm[0:n, m, :], data=mxm[0:n, m, :], op0=nl.greater, operand0=0.0, engine=vec)

        # Hoisted outputs & loop temporaries (NCC_IGCA040)
        inv = [[nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(nprog)] for _ in range(NRT)]
        invf = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        st = [nl.ndarray((PMAX, NP16), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        lst = nl.ndarray((NP16, LW), dtype=i32, buffer=nl.sbuf)
        mT_f = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)
        cum_f = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)

        # Hot-path outputs (zeroed so nit == 0 runs 0 overflow trips cleanly)
        has_h1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        has_h2 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nho1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nho2 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nfu = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        ehi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        ehi_lo = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        ehi_hi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        for _z in (has_h1, has_h2, nho1, nho2, nfu, ehi, ehi_lo, ehi_hi):
            nisa.memset(dst=_z, value=0)
        oh = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        ohp = oh[:, p * NE:(p + 1) * NE]
        oh2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        oh2p = oh2[:, p * NE:(p + 1) * NE]
        ohlop = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        ohhip = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        cgh = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        cdh = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
        cgh_lo = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        cdh_lo = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
        cgh_hi = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        cdh_hi = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)

        # Hoisted sch_hot temporaries
        memE = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)
        memEb = nl.ndarray((PMAX, NT, EL), dtype=bf16, buffer=nl.sbuf)
        ones_m = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
        ce = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        kf = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        key = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        kmax = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        noh = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        ehf = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        pa = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)
        mab = nl.ndarray((PMAX, NT, 2 * nprog), dtype=f32, buffer=nl.sbuf)
        mabb = nl.ndarray((PMAX, NT, 2 * nprog), dtype=bf16, buffer=nl.sbuf)
        nA = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        fb_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        fb = fb_p[0:1, 0:1]
        pg8 = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
        pd8 = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
        key2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        kmax2 = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        noh2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        eh2f = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        mab2 = nl.ndarray((PMAX, NT, 2 * nprog), dtype=f32, buffer=nl.sbuf)
        mabb2 = nl.ndarray((PMAX, NT, 2 * nprog), dtype=bf16, buffer=nl.sbuf)
        nA2 = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        fb2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nfu_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nho_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nho2_p = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nho1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nho2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        has_h1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        has_h2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nfb_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        noh_t = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
        nA_t = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
        mab_t = nl.ndarray((PMAX, NT, 2 * nprog), dtype=f32, buffer=nl.sbuf)
        ediff = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sw = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nsw = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        et1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        et2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        eh_lo_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        eh_hi_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        ot1 = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        ot2 = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        mT = nl.ndarray((NP16, 2 * RLP), dtype=f32, buffer=nl.sbuf)
        lst2 = nl.ndarray((NP16, 2 * RLP + 1), dtype=i32, buffer=nl.sbuf)
        lf = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)
        lge = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)
        NC_HOT = 2 * nprog
        cum = nl.ndarray((PMAX, NC_HOT), dtype=f32, buffer=nl.sbuf)
        memAm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
        memBm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
        tb = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)

        def pick_scales_into(oh_vec, cg_out, cd_out):
            nisa.tensor_tensor(dst=pg8, data1=cg_all, data2=oh_vec.expand_dim(2).broadcast(2, C2), op=nl.multiply,
                               engine=vec)
            nisa.tensor_reduce(dst=cg_out, op=nl.add, data=pg8.permute((0, 2, 1)), axis=2)
            nisa.tensor_tensor(dst=pd8, data1=cd_all, data2=oh_vec.expand_dim(2).broadcast(2, KH), op=nl.multiply,
                               engine=vec)
            nisa.tensor_reduce(dst=cd_out, op=nl.add, data=pd8.permute((0, 2, 1)), axis=2)

        def sch_fast(_):
            nisa.memset(dst=st[0], value=0.0)
            pm_f = nl.ndarray((NP16, RL), dtype=bf16, buffer=nl.psum)
            for c in range(NT):
                n = rows_of[c]
                for q in range(nprog):
                    nisa.tensor_copy(dst=st[0][0:n, 16 * q:16 * q + 1], src=memb[0:n, c, q:q + 1], engine=vec)
                nisa.nc_transpose(dst=pm_f[:, c * PMAX:c * PMAX + n], data=st[0][0:n, :], engine=pe)
            nisa.memset(dst=mT_f, value=0.0)
            nisa.tensor_copy(dst=mT_f[:, 0:T], src=pm_f[:, 0:T], engine=vec)
            nisa.memset(dst=lst, value=PADT)
            nisa.nonzero_with_count(dst=lst, src=mT_f, index_offset=0, padding_val=PADT)
            for m in range(NRT):
                n = rows_m[m]
                pinv = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for c in range(NT):
                    nisa.tensor_scalar(dst=lmask, data=li, op0=nl.greater, operand0=float(PMAX * (c - m)), engine=vec)
                    nisa.nc_matmul(dst=pinv[0:n, 0:nprog], stationary=lmask[0:rows_of[c], 0:n],
                                   moving=memb[0:rows_of[c], c, :], accumulate=c > 0)
                nisa.tensor_copy(dst=cum_f[0:n, :], src=pinv[0:n, 0:nprog], engine=vec)
                for q in range(nprog):
                    nisa.scalar_tensor_tensor(dst=invf[0:n, q:q + 1], data=cum_f[0:n, q:q + 1], op0=nl.subtract,
                                              operand0=float(ZROW), op1=nl.multiply, operand1=memm[0:n, m, q:q + 1])
                    nisa.tensor_scalar(dst=invf[0:n, q:q + 1], data=invf[0:n, q:q + 1], op0=nl.add,
                                       operand0=float(ZROW + q * CR), engine=vec)
                    nisa.tensor_copy(dst=inv[m][q][0:n, :], src=invf[0:n, q:q + 1], engine=vec)

        def sch_hot(_):
            nisa.tensor_scalar(dst=memE, data=affl[:, :, 0:EL], op0=nl.greater, operand0=0.0, engine=vec)
            nisa.tensor_copy(dst=memEb, src=memE, engine=vec)
            nisa.memset(dst=ones_m, value=1.0)
            pce = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for c in range(NT):
                nisa.nc_matmul(dst=pce[:, 0:EL], stationary=ones_m, moving=memEb[:, c, :], accumulate=c > 0)
            nisa.tensor_copy(dst=ce, src=pce[:, 0:EL], engine=vec)
            nisa.iota(dst=kf, pattern=[[1, NE]], offset=0)
            for q in range(nprog):
                qs = slice(q * NE, (q + 1) * NE)
                nisa.scalar_tensor_tensor(dst=key[:, qs], data=ce[:, qs], op0=nl.multiply, operand0=float(PMAX),
                                          op1=nl.subtract, operand1=kf)
                nisa.tensor_reduce(dst=kmax[:, q:q + 1], op=nl.maximum, data=key[:, qs], axis=1)
                nisa.tensor_scalar(dst=oh[:, qs], data=key[:, qs], op0=nl.equal, operand0=kmax[:, q:q + 1], engine=vec)
            nisa.tensor_scalar(dst=noh, data=oh, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0, engine=vec)
            nisa.tensor_tensor(dst=tmp_e, data1=oh, data2=iota_e, op=nl.multiply, engine=vec)
            for q in range(nprog):
                nisa.tensor_reduce(dst=ehf[:, q:q + 1], op=nl.add, data=tmp_e[:, q * NE:(q + 1) * NE], axis=1)
            nisa.tensor_scalar(dst=ehf, data=ehf, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(EL - 1),
                               engine=vec)
            nisa.tensor_copy(dst=ehi, src=ehf[0:1, p:p + 1], engine=vec)
            nisa.tensor_tensor(dst=pa, data1=memE, data2=noh.expand_dim(1).broadcast(1, NT), op=nl.multiply, engine=vec)
            for c in range(NT):
                for q in range(nprog):
                    nisa.tensor_reduce(dst=mab[:, c, q:q + 1], op=nl.maximum, data=pa[:, c, q * NE:(q + 1) * NE], axis=1)
            nisa.tensor_tensor(dst=mab[:, :, nprog:2 * nprog], data1=memf, data2=mab[:, :, 0:nprog], op=nl.subtract,
                               engine=vec)
            nisa.tensor_copy(dst=mabb, src=mab, engine=vec)
            pca = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for c in range(NT):
                nisa.nc_matmul(dst=pca[:, 0:nprog], stationary=ones_m, moving=mabb[:, c, 0:nprog], accumulate=c > 0)
            nisa.tensor_copy(dst=nA, src=pca[:, 0:nprog], engine=vec)
            nisa.tensor_reduce(dst=fb_p, op=nl.maximum, data=nA, axis=1)
            nisa.tensor_scalar(dst=fb_p, data=fb_p, op0=nl.greater, operand0=float(RU), engine=vec)
            pick_scales_into(ohp, cgh, cdh)

            M_KEY = float(2 * PMAX * (RL + 1))
            nisa.scalar_tensor_tensor(dst=key2, data=oh, op0=nl.multiply, operand0=-M_KEY, op1=nl.add, operand1=key)
            for q in range(nprog):
                qs = slice(q * NE, (q + 1) * NE)
                nisa.tensor_reduce(dst=kmax2[:, q:q + 1], op=nl.maximum, data=key2[:, qs], axis=1)
                nisa.tensor_scalar(dst=oh2[:, qs], data=key2[:, qs], op0=nl.equal, operand0=kmax2[:, q:q + 1],
                                   engine=vec)
            nisa.tensor_tensor(dst=noh2, data1=noh, data2=oh2, op=nl.subtract, engine=vec)
            nisa.tensor_tensor(dst=tmp_e, data1=oh2, data2=iota_e, op=nl.multiply, engine=vec)
            for q in range(nprog):
                nisa.tensor_reduce(dst=eh2f[:, q:q + 1], op=nl.add, data=tmp_e[:, q * NE:(q + 1) * NE], axis=1)
            nisa.tensor_scalar(dst=eh2f, data=eh2f, op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                               operand1=float(EL - 1), engine=vec)
            nisa.tensor_tensor(dst=pa, data1=memE, data2=noh2.expand_dim(1).broadcast(1, NT), op=nl.multiply, engine=vec)
            for c in range(NT):
                for q in range(nprog):
                    nisa.tensor_reduce(dst=mab2[:, c, q:q + 1], op=nl.maximum, data=pa[:, c, q * NE:(q + 1) * NE],
                                       axis=1)
            nisa.tensor_tensor(dst=mab2[:, :, nprog:2 * nprog], data1=memf, data2=mab2[:, :, 0:nprog], op=nl.subtract,
                               engine=vec)
            nisa.tensor_copy(dst=mabb2, src=mab2, engine=vec)
            pca2 = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for c in range(NT):
                nisa.nc_matmul(dst=pca2[:, 0:nprog], stationary=ones_m, moving=mabb2[:, c, 0:nprog], accumulate=c > 0)
            nisa.tensor_copy(dst=nA2, src=pca2[:, 0:nprog], engine=vec)
            nisa.tensor_reduce(dst=fb2, op=nl.maximum, data=nA2[0:1, :], axis=1)
            nisa.tensor_scalar(dst=fb2, data=fb2, op0=nl.greater, operand0=float(RU), engine=vec)
            nisa.tensor_tensor(dst=nfu_f, data1=nit_f, data2=fb2, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=nho_f, data1=nit_f, data2=nfu_f, op=nl.subtract, engine=vec)
            nisa.tensor_tensor(dst=nho2_p, data1=nit_f, data2=fb, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=nho1_f, data1=nit_f, data2=nho2_p, op=nl.subtract, engine=vec)
            nisa.tensor_tensor(dst=nho2_f, data1=nho2_p, data2=nfu_f, op=nl.subtract, engine=vec)
            nisa.tensor_scalar(dst=has_h1_f, data=nho1_f, op0=nl.greater, operand0=0.0, engine=vec)
            nisa.tensor_scalar(dst=has_h2_f, data=nho2_f, op0=nl.greater, operand0=0.0, engine=vec)
            nisa.tensor_copy(dst=nfu, src=nfu_f, engine=vec)
            nisa.tensor_copy(dst=nho1, src=nho1_f, engine=vec)
            nisa.tensor_copy(dst=nho2, src=nho2_f, engine=vec)
            nisa.tensor_copy(dst=has_h1, src=has_h1_f, engine=vec)
            nisa.tensor_copy(dst=has_h2, src=has_h2_f, engine=vec)
            nisa.tensor_scalar(dst=nfb_p, data=fb_p, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                               engine=vec)
            nisa.tensor_scalar(dst=noh, data=noh, op0=nl.multiply, operand0=nfb_p, engine=vec)
            nisa.tensor_scalar(dst=noh_t, data=noh2, op0=nl.multiply, operand0=fb_p, engine=vec)
            nisa.tensor_tensor(dst=noh, data1=noh, data2=noh_t, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=nA, data=nA, op0=nl.multiply, operand0=nfb_p, engine=vec)
            nisa.tensor_scalar(dst=nA_t, data=nA2, op0=nl.multiply, operand0=fb_p, engine=vec)
            nisa.tensor_tensor(dst=nA, data1=nA, data2=nA_t, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=mab.reshape((PMAX, NT * 2 * nprog)), data=mab.reshape((PMAX, NT * 2 * nprog)),
                               op0=nl.multiply, operand0=nfb_p, engine=vec)
            nisa.tensor_scalar(dst=mab_t.reshape((PMAX, NT * 2 * nprog)), data=mab2.reshape((PMAX, NT * 2 * nprog)),
                               op0=nl.multiply, operand0=fb_p, engine=vec)
            nisa.tensor_tensor(dst=mab, data1=mab, data2=mab_t, op=nl.add, engine=vec)
            nisa.tensor_copy(dst=mabb, src=mab, engine=vec)
            nisa.tensor_tensor(dst=ediff, data1=ehf[:, p:p + 1], data2=eh2f[:, p:p + 1], op=nl.subtract, engine=vec)
            nisa.tensor_scalar(dst=sw, data=ediff, op0=nl.greater, operand0=0.0, engine=vec)
            nisa.tensor_scalar(dst=nsw, data=sw, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0, engine=vec)
            nisa.tensor_tensor(dst=et1, data1=ehf[0:1, p:p + 1], data2=nsw[0:1, :], op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=et2, data1=eh2f[0:1, p:p + 1], data2=sw[0:1, :], op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=eh_lo_f, data1=et1, data2=et2, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=et1, data1=ehf[0:1, p:p + 1], data2=sw[0:1, :], op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=et2, data1=eh2f[0:1, p:p + 1], data2=nsw[0:1, :], op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=eh_hi_f, data1=et1, data2=et2, op=nl.add, engine=vec)
            nisa.tensor_copy(dst=ehi_lo, src=eh_lo_f, engine=vec)
            nisa.tensor_copy(dst=ehi_hi, src=eh_hi_f, engine=vec)
            nisa.tensor_scalar(dst=ot1, data=ohp, op0=nl.multiply, operand0=nsw, engine=vec)
            nisa.tensor_scalar(dst=ot2, data=oh2p, op0=nl.multiply, operand0=sw, engine=vec)
            nisa.tensor_tensor(dst=ohlop, data1=ot1, data2=ot2, op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=ot1, data=ohp, op0=nl.multiply, operand0=sw, engine=vec)
            nisa.tensor_scalar(dst=ot2, data=oh2p, op0=nl.multiply, operand0=nsw, engine=vec)
            nisa.tensor_tensor(dst=ohhip, data1=ot1, data2=ot2, op=nl.add, engine=vec)
            pick_scales_into(ohlop, cgh_lo, cdh_lo)
            pick_scales_into(ohhip, cgh_hi, cdh_hi)

            for h_ in range(2):
                nisa.memset(dst=st[h_], value=0.0)
            pm = [nl.ndarray((NP16, RL), dtype=bf16, buffer=nl.psum) for _ in range(2)]
            for c in range(NT):
                n = rows_of[c]
                for h_ in range(2):
                    for q in range(nprog):
                        nisa.tensor_copy(dst=st[h_][0:n, 16 * q:16 * q + 1],
                                         src=mabb[0:n, c, h_ * nprog + q:h_ * nprog + q + 1], engine=vec)
                    nisa.nc_transpose(dst=pm[h_][:, c * PMAX:c * PMAX + n], data=st[h_][0:n, :], engine=pe)
            nisa.memset(dst=mT, value=0.0)
            for h_ in range(2):
                nisa.tensor_copy(dst=mT[:, h_ * RLP:h_ * RLP + T], src=pm[h_][:, 0:T], engine=vec)
            nisa.memset(dst=lst, value=PADT)
            nisa.memset(dst=lst2, value=RLP + PADT)
            nisa.nonzero_with_count(dst=lst2, src=mT, index_offset=0, padding_val=RLP + PADT)
            nisa.tensor_copy(dst=lf, src=lst2[:, 0:RLP], engine=vec)
            nisa.tensor_scalar(dst=lge, data=lf, op0=nl.greater_equal, operand0=float(RLP), engine=vec)
            nisa.scalar_tensor_tensor(dst=lf, data=lge, op0=nl.multiply, operand0=-float(RLP), op1=nl.add, operand1=lf)
            nisa.tensor_copy(dst=lst[:, 0:RLP], src=lf, engine=vec)
            nisa.tensor_copy(dst=lst[:, RLP:LW], src=lst2[:, 2 * RLP:2 * RLP + 1], engine=vec)
            for m in range(NRT):
                n = rows_m[m]
                nisa.tensor_scalar(dst=tmp_e[0:n, :], data=affA[0:n, m, 0:EL], op0=nl.greater, operand0=0.0, engine=vec)
                nisa.tensor_tensor(dst=tmp_e[0:n, :], data1=tmp_e[0:n, :], data2=noh[0:n, :], op=nl.multiply, engine=vec)
                for q in range(nprog):
                    nisa.tensor_reduce(dst=memAm[0:n, m, q:q + 1], op=nl.maximum,
                                       data=tmp_e[0:n, q * NE:(q + 1) * NE], axis=1)
                nisa.tensor_tensor(dst=memBm[0:n, m, :], data1=memm[0:n, m, :], data2=memAm[0:n, m, :], op=nl.subtract,
                                   engine=vec)
                pinv = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for c in range(NT):
                    nisa.tensor_scalar(dst=lmask, data=li, op0=nl.greater, operand0=float(PMAX * (c - m)), engine=vec)
                    nisa.nc_matmul(dst=pinv[0:n, 0:NC_HOT], stationary=lmask[0:rows_of[c], 0:n],
                                   moving=mabb[0:rows_of[c], c, :], accumulate=c > 0)
                nisa.tensor_copy(dst=cum[0:n, :], src=pinv[0:n, 0:NC_HOT], engine=vec)
                for q in range(nprog):
                    nisa.scalar_tensor_tensor(dst=invf[0:n, q:q + 1], data=cum[0:n, q:q + 1], op0=nl.subtract,
                                              operand0=float(ZROW), op1=nl.multiply, operand1=memAm[0:n, m, q:q + 1])
                    nisa.tensor_tensor(dst=tb[0:n, q:q + 1], data1=cum[0:n, nprog + q:nprog + q + 1],
                                       data2=nA[0:n, q:q + 1], op=nl.add, engine=vec)
                    nisa.scalar_tensor_tensor(dst=tb[0:n, q:q + 1], data=tb[0:n, q:q + 1], op0=nl.subtract,
                                              operand0=float(ZROW), op1=nl.multiply, operand1=memBm[0:n, m, q:q + 1])
                    nisa.tensor_tensor(dst=invf[0:n, q:q + 1], data1=invf[0:n, q:q + 1], data2=tb[0:n, q:q + 1],
                                       op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=invf[0:n, q:q + 1], data=invf[0:n, q:q + 1], op0=nl.add,
                                       operand0=float(ZROW + q * CR), engine=vec)
                    nisa.tensor_copy(dst=inv[m][q][0:n, :], src=invf[0:n, q:q + 1], engine=vec)

        no_ovf_reg = nisa.register_alloc()
        nisa.register_load(dst=no_ovf_reg, src=no_ovf)
        nl.fori_loop(0, no_ovf_reg, sch_fast)
        has_ovf_reg = nisa.register_alloc()
        nisa.register_load(dst=has_ovf_reg, src=has_ovf)
        nl.fori_loop(0, has_ovf_reg, sch_hot)
        nisa.dma_copy(dst=tokh.ap(pattern=[[LW, 1], [1, LW]], offset=0), src=lst[16 * p:16 * p + 1, :], dge_mode=hw,
                      engine=sync)
        if eff_nslot > nslot0 and do_experts:
            # Allocate & preload slot 2+ AFTER Phase-2 loops so load(2) is never drained by sch_fast/sch_hot boundaries
            # (still overlaps cleanly with tokh/tk/tile_setup + experts 0..1 = >55 us window!) and cuts Phase-2 SBUF!
            for s in range(nslot0, eff_nslot):
                gu_sb.append(nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf))
                dn_sb.append(nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf))
                load(s, s)
    else:
        if hot_on:
            # (b) the hot expert of each group (both programs, the same data): every row's per-expert membership, the
            # experts' row counts on every partition (ones [128, 128] stationary: exact small integers), and per group
            # h_q = argmax count (ties: the lowest k), as a one-hot over the group's columns and as a local expert id
            memE = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)  # rows T .. RL - 1 of affl are 0: whole tiles
            nisa.tensor_scalar(dst=memE, data=affl[:, :, 0:EL], op0=nl.greater, operand0=0.0, engine=vec)
            memEb = nl.ndarray((PMAX, NT, EL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=memEb, src=memE, engine=vec)
            ones_m = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=ones_m, value=1.0)
            pce = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for c in range(NT):
                nisa.nc_matmul(dst=pce[:, 0:EL], stationary=ones_m, moving=memEb[:, c, :], accumulate=c > 0)
            ce = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # rows per expert, on every partition
            nisa.tensor_copy(dst=ce, src=pce[:, 0:EL], engine=vec)
            kf = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
            nisa.iota(dst=kf, pattern=[[1, NE]], offset=0)
            key = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # count 128 - k: unique per group (exact)
            kmax = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
            oh = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # 1.0 at each group's hot expert
            for q in range(nprog):
                qs = slice(q * NE, (q + 1) * NE)
                nisa.scalar_tensor_tensor(dst=key[:, qs], data=ce[:, qs], op0=nl.multiply, operand0=float(PMAX),
                                          op1=nl.subtract, operand1=kf)
                nisa.tensor_reduce(dst=kmax[:, q:q + 1], op=nl.maximum, data=key[:, qs], axis=1)
                nisa.tensor_scalar(dst=oh[:, qs], data=key[:, qs], op0=nl.equal, operand0=kmax[:, q:q + 1], engine=vec)
            noh = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=noh, data=oh, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0, engine=vec)
            ehf = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)  # group q's hot expert, local id nprog k + q
            nisa.tensor_tensor(dst=tmp_e, data1=oh, data2=iota_e, op=nl.multiply, engine=vec)
            for q in range(nprog):
                nisa.tensor_reduce(dst=ehf[:, q:q + 1], op=nl.add, data=tmp_e[:, q * NE:(q + 1) * NE], axis=1)
            nisa.tensor_scalar(dst=ehf, data=ehf, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=float(EL - 1),
                               engine=vec)  # in bounds whatever the data (oob_mode error)
            ehi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # this program's: the hot trips' weight address
            nisa.tensor_copy(dst=ehi, src=ehf[0:1, p:p + 1], engine=vec)
            # per row and group: A = a member through a non-hot expert, B = through the hot expert only (= U - A)
            pa = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pa, data1=memE, data2=noh.expand_dim(1).broadcast(1, NT), op=nl.multiply, engine=vec)
            mab = nl.ndarray((PMAX, NT, 2 * nprog), dtype=f32, buffer=nl.sbuf)  # A_0 .. A_{nprog-1}, B_0 ..
            for c in range(NT):
                for q in range(nprog):
                    nisa.tensor_reduce(dst=mab[:, c, q:q + 1], op=nl.maximum, data=pa[:, c, q * NE:(q + 1) * NE], axis=1)
            nisa.tensor_tensor(dst=mab[:, :, nprog:2 * nprog], data1=memf, data2=mab[:, :, 0:nprog], op=nl.subtract,
                               engine=vec)
            mabb = nl.ndarray((PMAX, NT, 2 * nprog), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=mabb, src=mab, engine=vec)
            pca = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for c in range(NT):  # n_A,q on every partition
                nisa.nc_matmul(dst=pca[:, 0:nprog], stationary=ones_m, moving=mabb[:, c, 0:nprog], accumulate=c > 0)
            nA = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=nA, src=pca[:, 0:nprog], engine=vec)
            # the trips: hot1 when every group's A1 rows fit the main tile (n_A1,q <= RU); with hot2_on, when max n_A1 > RU
            # also pick each group's second hot expert h2_q and run hot2 trips when every group's A2 rows fit (n_A2,q <= RU),
            # else full trips; all trip counts come from shared counts and are identical on both programs.
            fb_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=fb_p, op=nl.maximum, data=nA, axis=1)
            nisa.tensor_scalar(dst=fb_p, data=fb_p, op0=nl.greater, operand0=float(RU), engine=vec)
            fb = fb_p[0:1, 0:1]

            def pick_scales(oh_vec):
                pg8 = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=pg8, data1=cg_all, data2=oh_vec.expand_dim(2).broadcast(2, C2), op=nl.multiply,
                                   engine=vec)
                cg_out = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=cg_out, op=nl.add, data=pg8.permute((0, 2, 1)), axis=2)
                pd8 = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=pd8, data1=cd_all, data2=oh_vec.expand_dim(2).broadcast(2, KH), op=nl.multiply,
                                   engine=vec)
                cd_out = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=cd_out, op=nl.add, data=pd8.permute((0, 2, 1)), axis=2)
                return cg_out, cd_out

            ohp = oh[:, p * NE:(p + 1) * NE]
            if not uni_ovf_on:
                cgh, cdh = pick_scales(ohp)
            elif uni_v2_on:
                tmp_jp = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
                j1_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp_jp, data1=oh[:, p * NE:(p + 1) * NE], data2=kf, op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=j1_p, op=nl.add, data=tmp_jp, axis=1)
            else:
                tmp_j1 = nl.ndarray((1, NE), dtype=f32, buffer=nl.sbuf)
                j1f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp_j1, data1=oh[0:1, p * NE:(p + 1) * NE], data2=kf[0:1, :],
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=j1f, op=nl.add, data=tmp_j1, axis=1)
            if a_split_on:
                # V12 conditional A-spill / B-tail split: compute nfu_k = max(max_q ceil(nA_k,q / RU) - 1, 0) on
                # all 128 partitions (exact iota < nA pattern, identical across LNC2 from shared affl -> B08).
                thr_p = nl.ndarray((PMAX, NTP), dtype=f32, buffer=nl.sbuf)
                nisa.iota(dst=thr_p, pattern=[[RU, NTP]], offset=0)
                cmp_p = nl.ndarray((PMAX, NTP), dtype=f32, buffer=nl.sbuf)
                ntl_p = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)

                def _nfu_of(na_src):
                    for q in range(nprog):
                        nisa.tensor_scalar(dst=cmp_p, data=thr_p, op0=nl.less, operand0=na_src[:, q:q + 1],
                                           engine=vec)
                        nisa.tensor_reduce(dst=ntl_p[:, q:q + 1], op=nl.add, data=cmp_p, axis=1)
                    nf_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=nf_p, op=nl.maximum, data=ntl_p, axis=1)
                    nisa.tensor_scalar(dst=nf_p, data=nf_p, op0=nl.subtract, operand0=1.0, op1=nl.maximum,
                                       operand1=0.0, engine=vec)
                    return nf_p
            if not hot2_on:
                nfu_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                if a_split_on:
                    nfu1_p = _nfu_of(nA)
                    nisa.tensor_tensor(dst=nfu_f, data1=nfu1_p[0:1, 0:1], data2=nit_f, op=nl.minimum, engine=vec)
                else:
                    nisa.tensor_tensor(dst=nfu_f, data1=nit_f, data2=fb, op=nl.multiply, engine=vec)
                nho_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=nho_f, data1=nit_f, data2=nfu_f, op=nl.subtract, engine=vec)
                nfu = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=nfu, src=nfu_f, engine=vec)
                nho = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=nho, src=nho_f, engine=vec)
                if peel0_on:
                    has_h1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=has_h1_f, data=nho_f, op0=nl.greater, operand0=0.0, engine=vec)
                    has_h1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=has_h1, src=has_h1_f, engine=vec)
                    h1m1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=h1m1_f, data=nho_f, op0=nl.subtract, operand0=1.0, op1=nl.maximum,
                                       operand1=0.0, engine=vec)
                    h1m1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=h1m1, src=h1m1_f, engine=vec)
            else:
                # Second hot expert h2_q per group (push h1_q strictly below all other keys; ties: lowest k)
                M_KEY = float(2 * PMAX * (RL + 1))
                key2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=key2, data=oh, op0=nl.multiply, operand0=-M_KEY, op1=nl.add, operand1=key)
                kmax2 = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
                oh2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
                for q in range(nprog):
                    qs = slice(q * NE, (q + 1) * NE)
                    nisa.tensor_reduce(dst=kmax2[:, q:q + 1], op=nl.maximum, data=key2[:, qs], axis=1)
                    nisa.tensor_scalar(dst=oh2[:, qs], data=key2[:, qs], op0=nl.equal, operand0=kmax2[:, q:q + 1],
                                       engine=vec)
                noh2 = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=noh2, data1=noh, data2=oh2, op=nl.subtract, engine=vec)
                eh2f = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp_e, data1=oh2, data2=iota_e, op=nl.multiply, engine=vec)
                for q in range(nprog):
                    nisa.tensor_reduce(dst=eh2f[:, q:q + 1], op=nl.add, data=tmp_e[:, q * NE:(q + 1) * NE], axis=1)
                nisa.tensor_scalar(dst=eh2f, data=eh2f, op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                                   operand1=float(EL - 1), engine=vec)
                # A2 = member through an expert outside {h1_q, h2_q}, B2 = {h1_q, h2_q} only (= U - A2)
                nisa.tensor_tensor(dst=pa, data1=memE, data2=noh2.expand_dim(1).broadcast(1, NT), op=nl.multiply,
                                   engine=vec)
                mab2 = nl.ndarray((PMAX, NT, 2 * nprog), dtype=f32, buffer=nl.sbuf)
                for c in range(NT):
                    for q in range(nprog):
                        nisa.tensor_reduce(dst=mab2[:, c, q:q + 1], op=nl.maximum, data=pa[:, c, q * NE:(q + 1) * NE],
                                           axis=1)
                nisa.tensor_tensor(dst=mab2[:, :, nprog:2 * nprog], data1=memf, data2=mab2[:, :, 0:nprog],
                                   op=nl.subtract, engine=vec)
                mabb2 = nl.ndarray((PMAX, NT, 2 * nprog), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=mabb2, src=mab2, engine=vec)
                pca2 = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for c in range(NT):
                    nisa.nc_matmul(dst=pca2[:, 0:nprog], stationary=ones_m, moving=mabb2[:, c, 0:nprog],
                                   accumulate=c > 0)
                nA2 = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=nA2, src=pca2[:, 0:nprog], engine=vec)
                if uni_v2_on:
                    fb2_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=fb2_p, op=nl.maximum, data=nA2, axis=1)
                    nisa.tensor_scalar(dst=fb2_p, data=fb2_p, op0=nl.greater, operand0=float(RU), engine=vec)
                    fb2 = fb2_p[0:1, 0:1]
                else:
                    fb2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=fb2, op=nl.maximum, data=nA2[0:1, :], axis=1)
                    nisa.tensor_scalar(dst=fb2, data=fb2, op0=nl.greater, operand0=float(RU), engine=vec)
                if a_split_on:
                    # Pick hot2 iff nfu2 < nfu1 (saving >= 1 full 8-expert pass beats <= 4 hot2-vs-hot1 delta); else
                    # hot1. body_full drains tiles 1..nfu of U_p = [A | B], then hot1/2 drains the B-only tail.
                    nfu1_p = _nfu_of(nA)
                    nfu2_p = _nfu_of(nA2)
                    use_h2_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=use_h2_p, data1=nfu1_p, data2=nfu2_p, op=nl.subtract, engine=vec)
                    nisa.tensor_scalar(dst=use_h2_p, data=use_h2_p, op0=nl.greater, operand0=0.0, engine=vec)
                    fb_p = use_h2_p  # drives effective (noh, nA, mab, mabb) = A2/B2 if use_h2 else A1/B1 below
                    fb = fb_p[0:1, 0:1]
                    nfb_1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nfb_1, data=fb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=vec)
                    nf1_t = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nf2_t = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nfu_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nf1_t, data1=nfu1_p[0:1, 0:1], data2=nfb_1, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=nf2_t, data1=nfu2_p[0:1, 0:1], data2=fb, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=nfu_f, data1=nf1_t, data2=nf2_t, op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=nfu_f, data1=nfu_f, data2=nit_f, op=nl.minimum, engine=vec)
                    nho_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho_f, data1=nit_f, data2=nfu_f, op=nl.subtract, engine=vec)
                    nho2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho2_f, data1=nho_f, data2=fb, op=nl.multiply, engine=vec)
                    nho1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho1_f, data1=nho_f, data2=nho2_f, op=nl.subtract, engine=vec)
                else:
                    # Three mutually exclusive trip counts (fb2 <= fb1 always): hot1, hot2, full; nho_f = nho1 + nho2 for dbg[6]
                    nfu_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nfu_f, data1=nit_f, data2=fb2, op=nl.multiply, engine=vec)
                    nho_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho_f, data1=nit_f, data2=nfu_f, op=nl.subtract, engine=vec)
                    nho2_p = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho2_p, data1=nit_f, data2=fb, op=nl.multiply, engine=vec)
                    nho1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho1_f, data1=nit_f, data2=nho2_p, op=nl.subtract, engine=vec)
                    nho2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nho2_f, data1=nho2_p, data2=nfu_f, op=nl.subtract, engine=vec)
                if not uni_ovf_on:
                    nfu = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=nfu, src=nfu_f, engine=vec)
                    nho1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=nho1, src=nho1_f, engine=vec)
                    nho2 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=nho2, src=nho2_f, engine=vec)
                    if not pre_hot_on:
                        has_h1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=has_h1_f, data=nho1_f, op0=nl.greater, operand0=0.0, engine=vec)
                        has_h2_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=has_h2_f, data=nho2_f, op0=nl.greater, operand0=0.0, engine=vec)
                        has_h1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=has_h1, src=has_h1_f, engine=vec)
                        has_h2 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=has_h2, src=has_h2_f, engine=vec)
                    if peel0_on:
                        h1m1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                        h2m1_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=h1m1_f, data=nho1_f, op0=nl.subtract, operand0=1.0, op1=nl.maximum,
                                           operand1=0.0, engine=vec)
                        nisa.tensor_scalar(dst=h2m1_f, data=nho2_f, op0=nl.subtract, operand0=1.0, op1=nl.maximum,
                                           operand1=0.0, engine=vec)
                        h1m1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                        h2m1 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=h1m1, src=h1m1_f, engine=vec)
                        nisa.tensor_copy(dst=h2m1, src=h2m1_f, engine=vec)
                    else:
                        h1m1 = h2m1 = None
                # Select effective (noh, nA, mab, mabb) = A1/B1 if fb1 == 0 else A2/B2 so list & prefix-counts work unchanged
                nfb_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=nfb_p, data=fb_p, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                   engine=vec)
                noh_t = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=noh, data=noh, op0=nl.multiply, operand0=nfb_p, engine=vec)
                nisa.tensor_scalar(dst=noh_t, data=noh2, op0=nl.multiply, operand0=fb_p, engine=vec)
                nisa.tensor_tensor(dst=noh, data1=noh, data2=noh_t, op=nl.add, engine=vec)
                nA_t = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=nA, data=nA, op0=nl.multiply, operand0=nfb_p, engine=vec)
                nisa.tensor_scalar(dst=nA_t, data=nA2, op0=nl.multiply, operand0=fb_p, engine=vec)
                nisa.tensor_tensor(dst=nA, data1=nA, data2=nA_t, op=nl.add, engine=vec)
                mab_t = nl.ndarray((PMAX, NT, 2 * nprog), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=mab.reshape((PMAX, NT * 2 * nprog)), data=mab.reshape((PMAX, NT * 2 * nprog)),
                                   op0=nl.multiply, operand0=nfb_p, engine=vec)
                nisa.tensor_scalar(dst=mab_t.reshape((PMAX, NT * 2 * nprog)), data=mab2.reshape((PMAX, NT * 2 * nprog)),
                                   op0=nl.multiply, operand0=fb_p, engine=vec)
                nisa.tensor_tensor(dst=mab, data1=mab, data2=mab_t, op=nl.add, engine=vec)
                nisa.tensor_copy(dst=mabb, src=mab, engine=vec)
                # Sort (h1_p, h2_p) into ascending (eh_lo < eh_hi) so overflow accumulates in exact v2r1 order
                ediff = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ediff, data1=ehf[:, p:p + 1], data2=eh2f[:, p:p + 1], op=nl.subtract, engine=vec)
                sw = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                nsw = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sw, data=ediff, op0=nl.greater, operand0=0.0, engine=vec)
                nisa.tensor_scalar(dst=nsw, data=sw, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                   engine=vec)
                et1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                et2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                eh_lo_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                eh_hi_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=et1, data1=ehf[0:1, p:p + 1], data2=nsw[0:1, :], op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=et2, data1=eh2f[0:1, p:p + 1], data2=sw[0:1, :], op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=eh_lo_f, data1=et1, data2=et2, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=et1, data1=ehf[0:1, p:p + 1], data2=sw[0:1, :], op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=et2, data1=eh2f[0:1, p:p + 1], data2=nsw[0:1, :], op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=eh_hi_f, data1=et1, data2=et2, op=nl.add, engine=vec)
                if not uni_ovf_on:
                    ehi_lo = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    ehi_hi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=ehi_lo, src=eh_lo_f, engine=vec)
                    nisa.tensor_copy(dst=ehi_hi, src=eh_hi_f, engine=vec)
                    if pre_hot_on:
                        # Slot s_h1 gets ehi_lo when hot2 runs (fb == 1), else ehi; slot s_h2 gets ehi_hi.
                        nfb_1s = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=nfb_1s, data=fb, op0=nl.multiply, operand0=-1.0, op1=nl.add,
                                           operand1=1.0, engine=vec)
                        nisa.tensor_tensor(dst=et1, data1=ehf[0:1, p:p + 1], data2=nfb_1s, op=nl.multiply, engine=vec)
                        nisa.tensor_tensor(dst=et2, data1=eh_lo_f, data2=fb, op=nl.multiply, engine=vec)
                        eh_s0_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=eh_s0_f, data1=et1, data2=et2, op=nl.add, engine=vec)
                        nisa.tensor_scalar(dst=eh_s0_f, data=eh_s0_f, op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                                           operand1=float(EL - 1), engine=vec)
                        eh_s0 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=eh_s0, src=eh_s0_f, engine=vec)
                    oh2p = oh2[:, p * NE:(p + 1) * NE]
                    ohlop = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
                    ohhip = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
                    ot1 = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
                    ot2 = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ot1, data=ohp, op0=nl.multiply, operand0=nsw, engine=vec)
                    nisa.tensor_scalar(dst=ot2, data=oh2p, op0=nl.multiply, operand0=sw, engine=vec)
                    nisa.tensor_tensor(dst=ohlop, data1=ot1, data2=ot2, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=ot1, data=ohp, op0=nl.multiply, operand0=sw, engine=vec)
                    nisa.tensor_scalar(dst=ot2, data=oh2p, op0=nl.multiply, operand0=nsw, engine=vec)
                    nisa.tensor_tensor(dst=ohhip, data1=ot1, data2=ot2, op=nl.add, engine=vec)
                    cgh_lo, cdh_lo = pick_scales(ohlop)
                    cgh_hi, cdh_hi = pick_scales(ohhip)
                elif uni_v2_on:
                    j2_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=tmp_jp, data1=oh2[:, p * NE:(p + 1) * NE], data2=kf,
                                       op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=j2_p, op=nl.add, data=tmp_jp, axis=1)
                    jt1 = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    jt2 = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    jlo_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    jhi_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    jdiff_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=jt1, data1=j1_p, data2=nsw, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jt2, data1=j2_p, data2=sw, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jlo_p, data1=jt1, data2=jt2, op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=jt1, data1=j1_p, data2=sw, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jt2, data1=j2_p, data2=nsw, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jhi_p, data1=jt1, data2=jt2, op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=jdiff_p, data1=jhi_p, data2=jlo_p, op=nl.subtract, engine=vec)
                else:
                    j2f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=tmp_j1, data1=oh2[0:1, p * NE:(p + 1) * NE], data2=kf[0:1, :],
                                       op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=j2f, op=nl.add, data=tmp_j1, axis=1)
                    j_lo_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    j_hi_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=et1, data1=j1f, data2=nsw[0:1, :], op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=et2, data1=j2f, data2=sw[0:1, :], op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=j_lo_f, data1=et1, data2=et2, op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=et1, data1=j1f, data2=sw[0:1, :], op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=et2, data1=j2f, data2=nsw[0:1, :], op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=j_hi_f, data1=et1, data2=et2, op=nl.add, engine=vec)

            if uni_v2_on:
                # V8 zero-table SBUF counter: ~8 scalar VectorE ops, ZERO private_hbm worklist tables/DMAs!
                # Closed-form for all 3 modes: j_cur = j_base_p + epos_p * j_step_p, eid = nprog * j_cur + p!
                n_uni_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                n_tmp = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                j_base_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                j_step_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                npt_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                a_end_p = None
                if hot2_on and a_split_on:
                    # V12d 1-loop a_split: drain A-spill tiles (kpos <= nfu * RU, j=0..NE-1), then B-tail (hot1/hot2).
                    nisa.tensor_tensor(dst=j_base_p, data1=nfb_p, data2=j1_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jt1, data1=fb_p, data2=jlo_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=j_base_p, data1=j_base_p, data2=jt1, op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=j_step_p, data1=fb_p, data2=jdiff_p, op=nl.multiply, engine=vec)
                    nisa.tensor_scalar(dst=npt_p, data=fb_p, op0=nl.add, operand0=1.0, engine=vec)
                    a_end_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=jt1, data1=nfb_p, data2=nfu1_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jt2, data1=fb_p, data2=nfu2_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=a_end_p, data1=jt1, data2=jt2, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=a_end_p, data=a_end_p, op0=nl.multiply, operand0=float(RU), engine=vec)
                    nisa.tensor_scalar(dst=n_uni_f, data=nho2_f, op0=nl.multiply, operand0=2.0, engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=n_uni_f, data2=nho1_f, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=n_tmp, data=nfu_f, op0=nl.multiply, operand0=float(NE), engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=n_uni_f, data2=n_tmp, op=nl.add, engine=vec)
                elif hot2_on:
                    nfb2_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    m_h2_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nfb2_p, data=fb2_p, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=vec)
                    nisa.tensor_tensor(dst=m_h2_p, data1=fb_p, data2=nfb2_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=j_base_p, data1=nfb_p, data2=j1_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=jt1, data1=m_h2_p, data2=jlo_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=j_base_p, data1=j_base_p, data2=jt1, op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=j_step_p, data1=m_h2_p, data2=jdiff_p, op=nl.multiply, engine=vec)
                    nisa.tensor_tensor(dst=j_step_p, data1=j_step_p, data2=fb2_p, op=nl.add, engine=vec)
                    nisa.scalar_tensor_tensor(dst=npt_p, data=m_h2_p, op0=nl.multiply, operand0=2.0,
                                              op1=nl.add, operand1=nfb_p)
                    nisa.scalar_tensor_tensor(dst=npt_p, data=fb2_p, op0=nl.multiply, operand0=float(NE),
                                              op1=nl.add, operand1=npt_p)
                    nisa.tensor_scalar(dst=n_uni_f, data=nho2_f, op0=nl.multiply, operand0=2.0, engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=n_uni_f, data2=nho1_f, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=n_tmp, data=nfu_f, op0=nl.multiply, operand0=float(NE), engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=n_uni_f, data2=n_tmp, op=nl.add, engine=vec)
                elif a_split_on:
                    nisa.tensor_copy(dst=j_base_p, src=j1_p, engine=vec)
                    nisa.memset(dst=j_step_p, value=0.0)
                    nisa.memset(dst=npt_p, value=1.0)
                    a_end_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=a_end_p, data=nfu1_p, op0=nl.multiply, operand0=float(RU), engine=vec)
                    nisa.tensor_scalar(dst=n_tmp, data=nfu_f, op0=nl.multiply, operand0=float(NE), engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=nho_f, data2=n_tmp, op=nl.add, engine=vec)
                else:
                    m_h1_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=m_h1_p, data=fb_p, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=vec)
                    nisa.tensor_tensor(dst=j_base_p, data1=m_h1_p, data2=j1_p, op=nl.multiply, engine=vec)
                    nisa.tensor_copy(dst=j_step_p, src=fb_p, engine=vec)
                    nisa.scalar_tensor_tensor(dst=npt_p, data=fb_p, op0=nl.multiply, operand0=float(NE),
                                              op1=nl.add, operand1=m_h1_p)
                    nisa.tensor_scalar(dst=n_tmp, data=nfu_f, op0=nl.multiply, operand0=float(NE), engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=nho_f, data2=n_tmp, op=nl.add, engine=vec)
                n_uni = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=n_uni, src=n_uni_f, engine=vec)
                if hoist_ureg:
                    u_reg = nisa.register_alloc()
                    nisa.register_load(dst=u_reg, src=n_uni)
            elif uni_ovf_on:
                # V7 unified 1-loop overflow worklist: identical LNC2 trip count n_uni = nho1 + 2*nho2 + NE*nfu (B08!)
                # and 4 tiny (MAX_UNI, 1) private_hbm tables blended across hot1 / hot2 / fallback modes (0 branches!).
                m_h1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=m_h1, data=fb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                   engine=vec)
                n_uni_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                n_tmp = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                if hot2_on:
                    m_h2 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=n_tmp, data=fb2, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                                       engine=vec)
                    nisa.tensor_tensor(dst=m_h2, data1=fb, data2=n_tmp, op=nl.multiply, engine=vec)
                    m_fu = fb2
                    nisa.tensor_scalar(dst=n_uni_f, data=nho2_f, op0=nl.multiply, operand0=2.0, engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=n_uni_f, data2=nho1_f, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=n_tmp, data=nfu_f, op0=nl.multiply, operand0=float(NE), engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=n_uni_f, data2=n_tmp, op=nl.add, engine=vec)
                else:
                    m_h2 = None
                    m_fu = fb
                    nisa.tensor_scalar(dst=n_tmp, data=nfu_f, op0=nl.multiply, operand0=float(NE), engine=vec)
                    nisa.tensor_tensor(dst=n_uni_f, data1=nho_f, data2=n_tmp, op=nl.add, engine=vec)
                n_uni = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=n_uni, src=n_uni_f, engine=vec)
                if hoist_ureg:
                    u_reg = nisa.register_alloc()
                    nisa.register_load(dst=u_reg, src=n_uni)

                # Mode tables (1, MAX_UNI) f32 (<= 56 floats = 224 B): hot1, [hot2], fallback
                kpos_h1 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                eid_h1 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                j_h1 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                fst_h1 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                nisa.iota(dst=kpos_h1, pattern=[[RU, MAX_UNI]], offset=RU)
                nisa.tensor_scalar(dst=kpos_h1, data=kpos_h1, op0=nl.minimum, operand0=float(MAX_TR * RU), engine=vec)
                nisa.memset(dst=eid_h1, value=0.0)
                nisa.tensor_scalar(dst=eid_h1, data=eid_h1, op0=nl.add, operand0=ehf[0:1, p:p + 1], engine=vec)
                nisa.memset(dst=j_h1, value=0.0)
                nisa.tensor_scalar(dst=j_h1, data=j_h1, op0=nl.add, operand0=j1f, engine=vec)
                nisa.memset(dst=fst_h1, value=1.0)

                kpos_fu = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                eid_fu = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                j_fu = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                fst_fu = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dst=fst_fu, value=0.0)
                for t_ in range(MAX_TR):
                    sl_u = slice(t_ * NE, (t_ + 1) * NE)
                    nisa.memset(dst=kpos_fu[0:1, sl_u], value=float((t_ + 1) * RU))
                    nisa.tensor_copy(dst=eid_fu[0:1, sl_u], src=iota_e[0:1, p * NE:(p + 1) * NE], engine=vec)
                    nisa.tensor_copy(dst=j_fu[0:1, sl_u], src=kf[0:1, :], engine=vec)
                    nisa.memset(dst=fst_fu[0:1, t_ * NE:t_ * NE + 1], value=1.0)

                if hot2_on:
                    kpos_h2 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                    eid_h2 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                    j_h2 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                    fst_h2 = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                    nisa.memset(dst=kpos_h2, value=float(RU))
                    nisa.memset(dst=eid_h2, value=0.0)
                    nisa.tensor_scalar(dst=eid_h2, data=eid_h2, op0=nl.add, operand0=eh_lo_f, engine=vec)
                    nisa.memset(dst=j_h2, value=0.0)
                    nisa.tensor_scalar(dst=j_h2, data=j_h2, op0=nl.add, operand0=j_lo_f, engine=vec)
                    nisa.memset(dst=fst_h2, value=1.0)
                    for t_ in range(MAX_TR):
                        nisa.memset(dst=kpos_h2[0:1, 2 * t_:2 * t_ + 2], value=float((t_ + 1) * RU))
                        nisa.tensor_copy(dst=eid_h2[0:1, 2 * t_:2 * t_ + 1], src=eh_lo_f, engine=vec)
                        nisa.tensor_copy(dst=eid_h2[0:1, 2 * t_ + 1:2 * t_ + 2], src=eh_hi_f, engine=vec)
                        nisa.tensor_copy(dst=j_h2[0:1, 2 * t_:2 * t_ + 1], src=j_lo_f, engine=vec)
                        nisa.tensor_copy(dst=j_h2[0:1, 2 * t_ + 1:2 * t_ + 2], src=j_hi_f, engine=vec)
                        nisa.memset(dst=fst_h2[0:1, 2 * t_:2 * t_ + 1], value=1.0)
                        nisa.memset(dst=fst_h2[0:1, 2 * t_ + 1:2 * t_ + 2], value=0.0)
                else:
                    kpos_h2 = eid_h2 = j_h2 = fst_h2 = None

                bl_tmp = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)

                def _blend(dst_f, a1, a2, af):
                    nisa.tensor_scalar(dst=dst_f, data=a1, op0=nl.multiply, operand0=m_h1, engine=vec)
                    if hot2_on:
                        nisa.tensor_scalar(dst=bl_tmp, data=a2, op0=nl.multiply, operand0=m_h2, engine=vec)
                        nisa.tensor_tensor(dst=dst_f, data1=dst_f, data2=bl_tmp, op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=bl_tmp, data=af, op0=nl.multiply, operand0=m_fu, engine=vec)
                    nisa.tensor_tensor(dst=dst_f, data1=dst_f, data2=bl_tmp, op=nl.add, engine=vec)

                w_kpos_f = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                w_eid_f = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                w_j_f = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                w_fst_f = nl.ndarray((1, MAX_UNI), dtype=f32, buffer=nl.sbuf)
                _blend(w_kpos_f, kpos_h1, kpos_h2, kpos_fu)
                _blend(w_eid_f, eid_h1, eid_h2, eid_fu)
                _blend(w_j_f, j_h1, j_h2, j_fu)
                _blend(w_fst_f, fst_h1, fst_h2, fst_fu)
                w_kpos_i = nl.ndarray((1, MAX_UNI), dtype=i32, buffer=nl.sbuf)
                w_eid_i = nl.ndarray((1, MAX_UNI), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=w_kpos_i, src=w_kpos_f, engine=vec)
                nisa.tensor_copy(dst=w_eid_i, src=w_eid_f, engine=vec)
                nisa.dma_copy(dst=uw_kpos.ap(pattern=[[MAX_UNI, 1], [1, MAX_UNI]], offset=0),
                              src=w_kpos_i, dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=uw_eid.ap(pattern=[[MAX_UNI, 1], [1, MAX_UNI]], offset=0),
                              src=w_eid_i, dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=uw_j.ap(pattern=[[MAX_UNI, 1], [1, MAX_UNI]], offset=0),
                              src=w_j_f, dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=uw_fst.ap(pattern=[[MAX_UNI, 1], [1, MAX_UNI]], offset=0),
                              src=w_fst_f, dge_mode=hw, engine=sync)

        # lists: group q's membership row on partition 16 q (GpSimd core q), nonzero_with_count (pads: PADT); hot: the
        # list is [A rows | B rows] (each ascending): A memberships in columns 0 .., B in RLP .., so the found indices come
        # in that order; a B index RLP + r and the pad RLP + PADT map back to r and PADT.
        # V9 sch_par: place A_0..A_{P-1} and B_0..B_{P-1} on 2*nprog separate GpSimd cores at HALF width RLP (512 vs 1024),
        # eliminating lf/lge wrap-around subtraction and joining [A_p | B_p] via two 2 KB sync-queue DMAs into tokh!
        NH = 2 if hot_on else 1
        if sch_par_on:
            NP_PAR = 16 * 2 * nprog
            st_p = nl.ndarray((PMAX, NP_PAR), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=st_p, value=0.0)
            pm_p = nl.ndarray((NP_PAR, RL), dtype=bf16, buffer=nl.psum)
            for c in range(NT):
                n = rows_of[c]
                for h_ in range(2):
                    for q in range(nprog):
                        nisa.tensor_copy(dst=st_p[0:n, 16 * (h_ * nprog + q):16 * (h_ * nprog + q) + 1],
                                         src=mabb[0:n, c, h_ * nprog + q:h_ * nprog + q + 1], engine=vec)
                nisa.nc_transpose(dst=pm_p[:, c * PMAX:c * PMAX + n], data=st_p[0:n, :], engine=pe)
            mT = nl.ndarray((NP_PAR, RLP), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=mT, value=0.0)
            nisa.tensor_copy(dst=mT[:, 0:T], src=pm_p[:, 0:T], engine=vec)
            lst = nl.ndarray((NP_PAR, LW), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=lst, value=PADT)
            nisa.nonzero_with_count(dst=lst, src=mT, index_offset=0, padding_val=PADT)
            run_sh_dn()  # V9 Cut A: runs on TensorE+VectorE while GpSimd executes nonzero_with_count + HWDGE preloads!
            nA_p_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nA_p_f, data=nA[0:1, p:p + 1], op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                               operand1=float(RLP), engine=vec)
            nA_p_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=nA_p_i, src=nA_p_f, engine=vec)
            nisa.dma_copy(dst=tokh.ap(pattern=[[1, 1], [1, RLP]], offset=0),
                          src=lst[16 * p:16 * p + 1, 0:RLP], dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=tokh.ap(pattern=[[1, 1], [1, RLP]], offset=0, scalar_offset=nA_p_i, indirect_dim=0),
                          src=lst[16 * (nprog + p):16 * (nprog + p) + 1, 0:RLP], dge_mode=hw, engine=sync)
        else:
            st = [nl.ndarray((PMAX, NP16), dtype=bf16, buffer=nl.sbuf) for _ in range(NH)]
            for h_ in range(NH):
                nisa.memset(dst=st[h_], value=0.0)
            # Per-half PSUM tiles (each [NP16, RL] bf16 <= 1024 bf16 = 1 PSUM bank for T <= 1024; avoids overflowing one
            # 1024-bf16 PSUM bank when hot_on=True (NH=2) and T > 512 while keeping exact pipelining and bit-identical T <= 512)
            pm = [nl.ndarray((NP16, RL), dtype=bf16, buffer=nl.psum) for _ in range(NH)]
            for c in range(NT):
                n = rows_of[c]
                for h_ in range(NH):
                    for q in range(nprog):
                        src = memb[0:n, c, q:q + 1] if not hot_on else mabb[0:n, c, h_ * nprog + q:h_ * nprog + q + 1]
                        nisa.tensor_copy(dst=st[h_][0:n, 16 * q:16 * q + 1], src=src, engine=vec)
                    nisa.nc_transpose(dst=pm[h_][:, c * PMAX:c * PMAX + n], data=st[h_][0:n, :], engine=pe)
            mT = nl.ndarray((NP16, NH * RLP), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=mT, value=0.0)
            for h_ in range(NH):
                nisa.tensor_copy(dst=mT[:, h_ * RLP:h_ * RLP + T], src=pm[h_][:, 0:T], engine=vec)
            lst = nl.ndarray((NP16, LW), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=lst, value=PADT)
            if not hot_on:
                nisa.nonzero_with_count(dst=lst, src=mT, index_offset=0, padding_val=PADT)
                run_sh_dn()
            else:
                lst2 = nl.ndarray((NP16, 2 * RLP + 1), dtype=i32, buffer=nl.sbuf)
                nisa.memset(dst=lst2, value=RLP + PADT)
                nisa.nonzero_with_count(dst=lst2, src=mT, index_offset=0, padding_val=RLP + PADT)
                run_sh_dn()
                lf = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)  # the first RLP slots hold all n_q <= T entries
                nisa.tensor_copy(dst=lf, src=lst2[:, 0:RLP], engine=vec)
                lge = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=lge, data=lf, op0=nl.greater_equal, operand0=float(RLP), engine=vec)
                nisa.scalar_tensor_tensor(dst=lf, data=lge, op0=nl.multiply, operand0=-float(RLP), op1=nl.add, operand1=lf)
                nisa.tensor_copy(dst=lst[:, 0:RLP], src=lf, engine=vec)
                nisa.tensor_copy(dst=lst[:, RLP:LW], src=lst2[:, 2 * RLP:2 * RLP + 1], engine=vec)
            nisa.dma_copy(dst=tokh.ap(pattern=[[LW, 1], [1, LW]], offset=0), src=lst[16 * p:16 * p + 1, :], dge_mode=hw,
                          engine=sync)
        if not scat_c and not mm_comb:
            # my output rows' positions in U_q: inv = q CR + #{members of U_q before the row} (members) or q CR + ZROW,
            # by exact PE prefix counts (L[i, j] = row 128 c + i before row R0 + 128 m + j <=> j - i + R0 > 128 (c-m)),
            # with program-independent immediates (R0 from an iota column picked by an access-pattern offset: j247 /
            # j251); hot: an A row's position is its prefix count among A, a B row's n_A,q + its prefix count among B
            li = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # j - i + R0 on partition i
            nisa.iota(dst=li, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
            r0t = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)  # column q: q TH
            nisa.iota(dst=r0t, pattern=[[TH, nprog]], offset=0)
            nisa.tensor_scalar(dst=li, data=li, op0=nl.add, operand0=r0t[:, p:p + 1], engine=vec)
            lmask = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
            mxm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
            memm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
            NC = NH * nprog  # prefix-count columns
            cum = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
            invf = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
            inv = [[nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(nprog)] for _ in range(NRT)]
            if hot_on:
                memAm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
                memBm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
                tb = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
            for m in range(NRT):
                n = rows_m[m]
                for q in range(nprog):
                    nisa.tensor_reduce(dst=mxm[0:n, m, q:q + 1], op=nl.maximum,
                                       data=affA[0:n, m, q * NE:(q + 1) * NE], axis=1)
                nisa.tensor_scalar(dst=memm[0:n, m, :], data=mxm[0:n, m, :], op0=nl.greater, operand0=0.0, engine=vec)
                if hot_on:
                    nisa.tensor_scalar(dst=tmp_e[0:n, :], data=affA[0:n, m, 0:EL], op0=nl.greater, operand0=0.0,
                                       engine=vec)
                    nisa.tensor_tensor(dst=tmp_e[0:n, :], data1=tmp_e[0:n, :], data2=noh[0:n, :], op=nl.multiply,
                                       engine=vec)
                    for q in range(nprog):
                        nisa.tensor_reduce(dst=memAm[0:n, m, q:q + 1], op=nl.maximum,
                                           data=tmp_e[0:n, q * NE:(q + 1) * NE], axis=1)
                    nisa.tensor_tensor(dst=memBm[0:n, m, :], data1=memm[0:n, m, :], data2=memAm[0:n, m, :],
                                       op=nl.subtract, engine=vec)
                pinv = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for c in range(NT):  # every tile (a tile after my rows masks to 0): the same on both programs
                    nisa.tensor_scalar(dst=lmask, data=li, op0=nl.greater, operand0=float(PMAX * (c - m)), engine=vec)
                    nisa.nc_matmul(dst=pinv[0:n, 0:NC], stationary=lmask[0:rows_of[c], 0:n],
                                   moving=(mabb if hot_on else memb)[0:rows_of[c], c, :], accumulate=c > 0)
                nisa.tensor_copy(dst=cum[0:n, :], src=pinv[0:n, 0:NC], engine=vec)
                for q in range(nprog):  # (cum - ZROW) mem + ZROW + q CR (exact: < 2^24)
                    nisa.scalar_tensor_tensor(dst=invf[0:n, q:q + 1], data=cum[0:n, q:q + 1], op0=nl.subtract,
                                              operand0=float(ZROW), op1=nl.multiply,
                                              operand1=(memAm if hot_on else memm)[0:n, m, q:q + 1])
                    if hot_on:  # + (cum_B + n_A - ZROW) mem_B
                        nisa.tensor_tensor(dst=tb[0:n, q:q + 1], data1=cum[0:n, nprog + q:nprog + q + 1],
                                           data2=nA[0:n, q:q + 1], op=nl.add, engine=vec)
                        nisa.scalar_tensor_tensor(dst=tb[0:n, q:q + 1], data=tb[0:n, q:q + 1], op0=nl.subtract,
                                                  operand0=float(ZROW), op1=nl.multiply,
                                                  operand1=memBm[0:n, m, q:q + 1])
                        nisa.tensor_tensor(dst=invf[0:n, q:q + 1], data1=invf[0:n, q:q + 1], data2=tb[0:n, q:q + 1],
                                           op=nl.add, engine=vec)
                    nisa.tensor_scalar(dst=invf[0:n, q:q + 1], data=invf[0:n, q:q + 1], op0=nl.add,
                                       operand0=float(ZROW + q * CR), engine=vec)
                    nisa.tensor_copy(dst=inv[m][q][0:n, :], src=invf[0:n, q:q + 1], engine=vec)
        if dbg:  # n_0, n_1, nA_0, nA_1, h_0, h_1, hot trips, full trips as this program computed them (-1: not computed)
            dbf = nl.ndarray((1, DBG_W), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=dbf, value=-1.0)
            nisa.tensor_copy(dst=dbf[0:1, 0:nprog], src=cnt, engine=vec)
            if hot_on:
                nisa.tensor_copy(dst=dbf[0:1, 2:2 + nprog], src=nA[0:1, :], engine=vec)
                nisa.tensor_copy(dst=dbf[0:1, 4:4 + nprog], src=ehf[0:1, :], engine=vec)
                nisa.tensor_copy(dst=dbf[0:1, 6:7], src=nho_f, engine=vec)
                nisa.tensor_copy(dst=dbf[0:1, 7:8], src=nfu_f, engine=vec)
            else:
                nisa.memset(dst=dbf[0:1, 6:7], value=0.0)
                nisa.tensor_copy(dst=dbf[0:1, 7:8], src=nit_f, engine=vec)
            dbi = nl.ndarray((1, DBG_W), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dbi, src=dbf, engine=vec)
            nisa.dma_copy(dst=dbg_out[p:p + 1, 0:DBG_W], src=dbi, dge_mode=hw, engine=sync)

    # ---- 3. expert passes
    # per token tile: its list entries, (x / A)^T, scales, temporaries and fp32 running sums
    tk = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    xr8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    afr = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
    xq = nl.ndarray((PMAX, KH, R), dtype=fp8, buffer=nl.sbuf)  # (x / A)^T in E4M3
    cgA = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)  # c_gu A per row
    scd = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)  # aff c_dn per row
    hg = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
    hq = nl.ndarray((PMAX, I), dtype=f32 if dr_dn else bf16, buffer=nl.sbuf)  # h (f32 for dr_dn quant, else bf16)
    if dr_dn:
        sch = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # amax, Ah, 1/Ah, tmp
        h8 = nl.ndarray((PMAX, I), dtype=fp8, buffer=nl.sbuf)
        h8T = nl.ndarray((PMAX, KD, R), dtype=fp8, buffer=nl.sbuf)
        sc_h = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
    elif pipe2:
        hT2 = [nl.ndarray((PMAX, KD, R), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        hT = hT2[0]
    else:
        hT = nl.ndarray((PMAX, KD, R), dtype=bf16, buffer=nl.sbuf)
    if scat_c:
        tk_f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        tk_pad = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        tk_sc = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        iota_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=iota_p, pattern=[[1, 1]], offset=0, channel_multiplier=1)
    if mm_comb and do_comb:
        mm_iota = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=mm_iota, pattern=[[1, PMAX]], offset=0)
        mm_tkf = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        mm_diff = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        mm_p = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
        mm_yt = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        mm_rd = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) if (uni_ovf_on and do_experts) else None
    ysum = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)  # the tile's sums; later the combine's U_0 rows
    yo = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)   # hoisted outside loops (NCC_IGCA040): ctab_bf16 & Step 4
    if not do_compute or ablate in ("pe_gu", "pe_silu"):
        nisa.memset(dst=ysum, value=0.0)
    kpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # list offset of the overflow loop's tile
    nisa.memset(dst=kpos, value=0)
    gu_ch = _chunks(2 * I)
    dn_ch = _chunks(H)
    XTG = min(KH, 2048 // (2 * R))
    WT = 2 * XTG * R  # FP8 transpose PSUM tile (2-byte slots)
    WT_h = 2 * KD * R  # FP8 h^T transpose PSUM tile (2-byte slots, <= 2048)
    if pipe_uni_on:
        # V13 hoisted (NCC_IGCA040): the next unit's list entries, q8 rows and affinity rows (hot_db's +2.6 KiB/part),
        # its list offset clamped to (NTP - 1) RU (B07: a past-the-end unit reads written tokh entries, rows in
        # [0, T]) and its weight address clamped to [0, E_L - 1] (every DMA at oob_mode error)
        tk_p = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        xr8_p = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
        afr_p = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
        j_pn = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        kpos_pf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        kpos_pi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        eid_pf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        eid_pi = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        MAX_KPOS_P = float((NTP - 1) * RU)

    def _gather_dma(tk_s, xr_d, af_d):
        if loop_opt:
            nisa.dma_copy(dst=xr_d[:, 0:H // 2], src=xq_h.ap(pattern=[[H, R], [1, H // 2]], offset=0,
                                                             vector_offset=tk_s[:, 0:1], indirect_dim=0))
            nisa.dma_copy(dst=xr_d[:, H // 2:H], src=xq_h.ap(pattern=[[H, R], [1, H // 2]], offset=H // 2,
                                                             vector_offset=tk_s[:, 0:1], indirect_dim=0))
        else:
            nisa.dma_copy(dst=xr_d[:, 0:H], src=xq_h.ap(pattern=[[H, R], [1, H]], offset=0, vector_offset=tk_s[:, 0:1],
                                                        indirect_dim=0))
        nisa.dma_copy(dst=af_d[:, 0:EW], src=affd.ap(pattern=[[EW, R], [1, EW]], offset=0,
                                                     vector_offset=tk_s[:, 0:1], indirect_dim=0))

    def tile_gather_dma():
        """SWDGE gathers for the tile's rows (tk): split 2560-col xr8 into 2 x 1280 when loop_opt."""
        _gather_dma(tk, xr8, afr)

    def _gather_xpose(src_xr):
        if not do_setup_math:
            return
        for q0 in range(0, KH, XTG):
            pt = nl.ndarray((PMAX, WT), dtype=fp8, buffer=nl.psum)
            g = min(XTG, KH - q0)
            for jj in range(g):  # FP8 transpose mode writes PSUM with an element step of 2
                nisa.nc_transpose(dst=pt.ap(pattern=[[WT, PMAX], [2, R]], offset=2 * jj * R),
                                  data=src_xr[:, (q0 + jj) * PMAX:(q0 + jj + 1) * PMAX], engine=pe)
            src = pt.ap(pattern=[[WT, PMAX], [2 * R, g], [2, R]], offset=0)
            if (q0 // XTG) % 2 == 0:
                nisa.tensor_copy(dst=xq[:, q0:q0 + g, :], src=src, engine=vec)
            else:
                nisa.activation(dst=xq[:, q0:q0 + g, :], op=nl.copy, data=src)

    def tile_gather_xpose():
        """Step-2 FP8 transposes of xr8 into xq."""
        _gather_xpose(xr8)

    def tile_gather():
        """The tile's rows (tk): q8 rows and affinity rows gathered once, (x / A)^T once."""
        tile_gather_dma()
        tile_gather_xpose()

    def tile_setup():
        """tile_gather, then every expert's per-row scales."""
        tile_gather()
        if not do_setup_math:
            return
        nisa.tensor_scalar(dst=cgA.reshape((PMAX, NE * C2)), data=cg_all.reshape((PMAX, NE * C2)),
                           op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
        nisa.tensor_tensor(dst=scd, data1=cd_all,
                           data2=afr[:, p * NE:(p + 1) * NE].expand_dim(2).broadcast(2, KH), op=nl.multiply,
                           engine=vec)

    def gu_only(s, ps_gu):
        for k2 in range(KH2):  # rows stationary [128, 2, R], weights moving [128, 2, <=512] (double_row)
            for q, (n0, nq) in enumerate(gu_ch):
                nisa.nc_matmul(dst=ps_gu[q][:, 0:nq], stationary=xq[:, 2 * k2:2 * k2 + 2, :],
                               moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)

    def swiglu_only(ps_gu, cg):
        for b in range(KD):  # g = silu(G c A) (ScalarE), h = (U c A) g (Vector), 128 columns at a time
            cgate, cup = b * PMAX, I + b * PMAX
            pg = ps_gu[cgate // PSUM_FMAX][:, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
            pu = ps_gu[cup // PSUM_FMAX][:, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
            blk = slice(b * PMAX, (b + 1) * PMAX)
            nisa.activation(dst=hg[:, blk], op=nl.silu, data=pg, scale=cg[:, b:b + 1])
            nisa.scalar_tensor_tensor(dst=hq[:, blk], data=pu, op0=nl.multiply, operand0=cg[:, KD + b:KD + b + 1],
                                      op1=nl.multiply, operand1=hg[:, blk])

    def hT_only(hT_dst):
        ps_h = nl.ndarray((PMAX, KD * R), dtype=bf16, buffer=nl.psum)
        for it in range(KD):
            nisa.nc_transpose(dst=ps_h[:, it * R:(it + 1) * R], data=hq[:, it * PMAX:(it + 1) * PMAX], engine=pe)
        nisa.activation(dst=hT_dst, op=nl.copy, data=ps_h.reshape((PMAX, KD, R)))

    def dn_only(s, hT_src, sc, first):
        for q, (n0, nq) in enumerate(dn_ch):  # h rows stationary, the weights moving 512 columns at a time
            pd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for it in range(KD):
                nisa.nc_matmul(dst=pd[:, 0:nq], stationary=hT_src[:, it, :], moving=dn_sb[s][:, it, n0:n0 + nq],
                               accumulate=it > 0)
            for b in range(nq // PMAX):
                hb = n0 // PMAX + b
                ysl = ysum[:, hb * PMAX:(hb + 1) * PMAX]
                if first:
                    nisa.tensor_scalar(dst=ysl, data=pd[:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                       operand0=sc[:, hb:hb + 1], engine=vec)
                else:
                    nisa.scalar_tensor_tensor(dst=ysl, data=pd[:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                              operand0=sc[:, hb:hb + 1], op1=nl.add, operand1=ysl)

    def compute(s, cg, sc, first, after_gu=None):
        """One expert (weights in slot s; per-row scales cg [128, C2] = c_gu A, sc [128, KH] = aff c_dn) on the tile:
        y (+)= D sc (first: y = D sc). after_gu (V13): issued right after the gate/up matmuls (slot s's gate/up
        weights are free from there)."""
        if not do_compute:
            return
        ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
        gu_only(s, ps_gu)
        if after_gu is not None:
            after_gu()
        if ablate == "pe_gu":  # X-ray: keep all 3 gu_ch banks alive against DCE, skip silu/hT/dn
            for q, (_, nq) in enumerate(gu_ch):
                w_ = min(PMAX, nq)
                ysl = ysum[:, q * PMAX:q * PMAX + w_]
                if first:
                    nisa.tensor_scalar(dst=ysl, data=ps_gu[q][:, 0:w_], op0=nl.multiply, operand0=1.0, engine=vec)
                else:
                    nisa.scalar_tensor_tensor(dst=ysl, data=ps_gu[q][:, 0:w_], op0=nl.multiply, operand0=1.0,
                                              op1=nl.add, operand1=ysl)
            return
        swiglu_only(ps_gu, cg)
        if dr_dn:
            # V4 contract-compliant FP8 x FP8 double_row down projection: per-token E4M3 quantization of h (f32 -> fp8,
            # no intermediate BF16 rounding), step-2 FP8 transpose into 1 PSUM bank, KD//2 double_row + KD%2 single-row
            # across 5 PSUM banks (stationary reused across all dn_ch!).
            nisa.tensor_scalar_reduce(dst=hg, data=hq, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum,
                                      reduce_res=sch[:, 0:1])
            token_scales(sch[:, 1:2], sch[:, 2:3], sch[:, 0:1], sch[:, 3:4])
            nisa.tensor_scalar(dst=sc_h, data=sc, op0=nl.multiply, operand0=sch[:, 1:2], engine=vec)
            nisa.activation(dst=h8, op=nl.copy, data=hq, scale=sch[:, 2:3])
            ps_h8 = nl.ndarray((PMAX, WT_h), dtype=fp8, buffer=nl.psum)
            for it in range(KD):
                nisa.nc_transpose(dst=ps_h8.ap(pattern=[[WT_h, PMAX], [2, R]], offset=2 * it * R),
                                  data=h8[:, it * PMAX:(it + 1) * PMAX], engine=pe)
            nisa.activation(dst=h8T, op=nl.copy, data=ps_h8.ap(pattern=[[WT_h, PMAX], [2 * R, KD], [2, R]], offset=0))
            ps_dn = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(dn_ch))]
            for k2 in range(KD // 2):
                for q, (n0, nq) in enumerate(dn_ch):
                    nisa.nc_matmul(dst=ps_dn[q][:, 0:nq], stationary=h8T[:, 2 * k2:2 * k2 + 2, :],
                                   moving=dn_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)
            if KD % 2:
                it = KD - 1
                for q, (n0, nq) in enumerate(dn_ch):
                    nisa.nc_matmul(dst=ps_dn[q][:, 0:nq], stationary=h8T[:, it, :],
                                   moving=dn_sb[s][:, it, n0:n0 + nq], accumulate=(KD // 2) > 0)
            for q, (n0, nq) in enumerate(dn_ch):
                for b in range(nq // PMAX):
                    hb = n0 // PMAX + b
                    ysl = ysum[:, hb * PMAX:(hb + 1) * PMAX]
                    if first:
                        nisa.tensor_scalar(dst=ysl, data=ps_dn[q][:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                           operand0=sc_h[:, hb:hb + 1], engine=vec)
                    else:
                        nisa.scalar_tensor_tensor(dst=ysl, data=ps_dn[q][:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                                  operand0=sc_h[:, hb:hb + 1], op1=nl.add, operand1=ysl)
        else:
            hT_only(hT)
            if ablate == "pe_silu":  # X-ray: keep gu + silu + hT alive against DCE, skip dn + ysum evac
                nisa.tensor_copy(dst=hg[:, 0:R], src=hT[:, 0, :], engine=vec)
                if first:
                    nisa.tensor_copy(dst=ysum[:, 0:R], src=hg[:, 0:R], engine=vec)
                else:
                    nisa.tensor_tensor(dst=ysum[:, 0:R], data1=ysum[:, 0:R], data2=hg[:, 0:R], op=nl.add, engine=vec)
                return
            if dn_flip:
                # V4 bitwise-exact down loop flip: it outer so stationary hT[:, it, :] loads ONCE across all 5 dn_ch!
                ps_dn = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(dn_ch))]
                for it in range(KD):
                    for q, (n0, nq) in enumerate(dn_ch):
                        nisa.nc_matmul(dst=ps_dn[q][:, 0:nq], stationary=hT[:, it, :],
                                       moving=dn_sb[s][:, it, n0:n0 + nq], accumulate=it > 0)
                for q, (n0, nq) in enumerate(dn_ch):
                    for b in range(nq // PMAX):
                        hb = n0 // PMAX + b
                        ysl = ysum[:, hb * PMAX:(hb + 1) * PMAX]
                        if first:
                            nisa.tensor_scalar(dst=ysl, data=ps_dn[q][:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                               operand0=sc[:, hb:hb + 1], engine=vec)
                        else:
                            nisa.scalar_tensor_tensor(dst=ysl, data=ps_dn[q][:, b * PMAX:(b + 1) * PMAX],
                                                      op0=nl.multiply, operand0=sc[:, hb:hb + 1], op1=nl.add,
                                                      operand1=ysl)
            else:
                dn_only(s, hT, sc, first)

    def load_hot(s, eid):
        """Expert `eid`'s weights into slot s, from a dynamic [1, 1] i32 address (scalar_offset on the expert dim, on
        the hardware DGE queues: moe_esplit_nki's device-proven form; eid is clamped to [0, E_L - 1])."""
        load_hot_gu(s, eid)
        load_hot_dn(s, eid)

    def load_hot_gu(s, eid):
        """load_hot's gate/up half: K-tiles [0, KH2) on the Sync queue, [KH2, KH) on the Scalar queue."""
        for h2 in range(2):
            if wlay == "v2":
                src = wg.ap(pattern=[[KH * 2 * I, PMAX], [2 * I, KH2], [1, 2 * I]], offset=h2 * KH2 * 2 * I,
                            scalar_offset=eid, indirect_dim=0)
            else:
                src = wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]], offset=h2 * KH2 * PMAX * 2 * I,
                            scalar_offset=eid, indirect_dim=0)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :], src=src, dge_mode=hw,
                          engine=sync if h2 == 0 else actq)

    def load_hot_dn(s, eid):
        """load_hot's down half: K-tiles [0, KDa) on the Sync queue, the rest on the Scalar queue."""
        for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
            if nk:
                if wlay == "v2":
                    src = wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]], offset=k0 * H, scalar_offset=eid,
                                indirect_dim=0)
                else:
                    src = wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]], offset=k0 * PMAX * H, scalar_offset=eid,
                                indirect_dim=0)
                nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :], src=src, dge_mode=hw, engine=q)

    def _pipe_addr(j_src):
        """V13: the next unit's weight address eid_pi = nprog j + p from its j [128, 1] f32 (the served closed form),
        clamped to [0, E_L - 1]: a past-the-end unit's load stays in bounds and is discarded."""
        nisa.scalar_tensor_tensor(dst=eid_pf, data=j_src[0:1, :], op0=nl.multiply, operand0=float(nprog),
                                  op1=nl.add, operand1=iota_e[0:1, p * NE:p * NE + 1])
        nisa.tensor_scalar(dst=eid_pf, data=eid_pf, op0=nl.maximum, operand0=0.0, op1=nl.minimum,
                           operand1=float(EL - 1), engine=vec)
        nisa.tensor_copy(dst=eid_pi, src=eid_pf, engine=vec)

    def _pipe_rows(kpos_src):
        """V13: the next unit's list entries at kpos_src ([1, 1] i32, or None: list offset RU), then its q8 rows and
        affinity rows (SWDGE gathers) into the prefetch buffers."""
        if kpos_src is None:
            src = tokh.ap(pattern=[[1, R], [1, 1]], offset=RU)
        else:
            src = tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos_src, indirect_dim=0)
        nisa.dma_copy(dst=tk_p, src=src, dge_mode=hw, engine=sync)
        _gather_dma(tk_p, xr8_p, afr_p)

    def _pipe_prologue():
        """V13 unit 0 (list offset RU, epos 0), behind the main pass's tail experts: j_0 = j_base (with a_split, 0 when
        RU is an A-spill tile: a_end >= RU), its weights into slot s_pu, its list entries and rows prefetched."""
        if a_split_on:
            nisa.tensor_scalar(dst=eid_pf, data=a_end_p[0:1, :], op0=nl.less, operand0=float(RU), engine=vec)
            nisa.tensor_tensor(dst=j_pn[0:1, :], data1=j_base_p[0:1, :], data2=eid_pf, op=nl.multiply, engine=vec)
        else:
            nisa.tensor_copy(dst=j_pn[0:1, :], src=j_base_p[0:1, :], engine=vec)
        _pipe_addr(j_pn)
        _pipe_rows(None)
        if stream:
            load_hot(s_pu, eid_pi)

    def expert_pass(preloaded, main=False):
        """Every expert of this program on the tile (each expert's weights loaded once), in ascending order."""
        if ablate == "pe_setup":  # X-ray: touch every xq transpose chunk + cgA + scd so tile_setup() cannot be DCE'd
            for q0 in range(0, KH, XTG):
                nisa.tensor_copy(dst=ysum[:, q0 * R:(q0 + 1) * R], src=xq[:, q0, :], engine=vec)
            nisa.tensor_tensor(dst=ysum[:, 0:1], data1=ysum[:, 0:1], data2=cgA[:, 0, 0:1], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=ysum[:, 0:1], data1=ysum[:, 0:1], data2=scd[:, 0, 0:1], op=nl.add, engine=vec)
            return
        if not preloaded and stream:
            for s in range(eff_nslot):
                load(s, s)
        if (pipe2 and do_compute and ablate not in ("pe_gu", "pe_silu")
                and not dr_dn and not dn_flip and NE >= 2 and eff_nslot >= 2):
            # V5 continuous software pipeline (bitwise s5!): overlap gu(j+1) on TensorE with hT_copy(j) on ScalarE,
            # and overlap swiglu(j+1) on ScalarE+VectorE with dn(j) on TensorE+VectorE (peak 4 PSUM banks <= 8)!
            ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
            gu_only(0, ps_gu)
            swiglu_only(ps_gu, cgA[:, 0, :])
            hT_only(hT2[0])
            for j in range(NE - 1):
                ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
                gu_only((j + 1) % eff_nslot, ps_gu)
                swiglu_only(ps_gu, cgA[:, j + 1, :])
                dn_only(j % eff_nslot, hT2[j % 2], scd[:, j, :], j == 0)
                if j + eff_nslot < NE and stream:
                    load(j + eff_nslot, j % eff_nslot)
                hT_only(hT2[(j + 1) % 2])
            dn_only((NE - 1) % eff_nslot, hT2[(NE - 1) % 2], scd[:, NE - 1, :], False)
            return
        for j in range(NE):
            compute(j % eff_nslot, cgA[:, j, :], scd[:, j, :], j == 0)
            if j + eff_nslot < NE and stream:
                load(j + eff_nslot, j % eff_nslot)
            elif pre_hot_on and stream and j == NE - eff_nslot:
                # V12d: slot s_h1 is dead for j > NE - eff_nslot; prefetch hot1 (or ehi_lo) behind the tail compute.
                load_hot(s_h1, eh_s0 if hot2_on else ehi)
            elif pre_hot_on and hot2_on and stream and j == NE - eff_nslot + 1:
                load_hot(s_h2, ehi_hi)
            elif pipe_uni_on and main and j == NE - eff_nslot:
                # V13: slot s_pu is dead for j > NE - eff_nslot; unit 0 behind the tail compute
                _pipe_prologue()

    def store_mm(add_prev=False):
        if not do_comb:
            return
        if not do_experts:
            nisa.memset(dst=mm_yt, value=0.0)
            for c in range(NT):
                n = rows_of[c]
                nisa.dma_copy(dst=y_exch[p * T + c * PMAX:p * T + c * PMAX + n, 0:H], src=mm_yt[0:n, :],
                              dge_mode=hw, engine=sync)
            return
        nisa.tensor_copy(dst=yo, src=ysum, engine=vec)
        nisa.tensor_copy(dst=mm_tkf, src=tk, engine=vec)
        for c in range(NT):
            n = rows_of[c]
            if add_prev:
                nisa.dma_copy(dst=mm_rd[0:n, :], src=y_exch[p * T + c * PMAX:p * T + c * PMAX + n, 0:H],
                              dge_mode=hw, engine=sync)
            nisa.tensor_scalar(dst=mm_diff, data=mm_tkf, op0=nl.subtract, operand0=float(c * PMAX), engine=vec)
            nisa.tensor_scalar(dst=mm_p, data=mm_iota, op0=nl.equal, operand0=mm_diff, engine=vec)
            for c0, cw in dn_ch:
                py_m = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=py_m[0:n, 0:cw], stationary=mm_p[:, 0:n], moving=yo[:, c0:c0 + cw],
                               accumulate=False)
                nisa.tensor_copy(dst=mm_yt[0:n, c0:c0 + cw], src=py_m[0:n, 0:cw], engine=vec)
            if add_prev:
                nisa.tensor_tensor(dst=mm_yt[0:n, :], data1=mm_yt[0:n, :], data2=mm_rd[0:n, :], op=nl.add, engine=vec)
            nisa.dma_copy(dst=y_exch[p * T + c * PMAX:p * T + c * PMAX + n, 0:H], src=mm_yt[0:n, :],
                          dge_mode=hw, engine=sync)

    def store_ctab(dynamic=False):
        if mm_comb:
            store_mm(add_prev=dynamic)
            return
        if not do_comb:
            return
        if ctab_bf16:
            nisa.tensor_copy(dst=yo, src=ysum, engine=vec)
            src = yo
        else:
            src = ysum
        if scat_c:
            if not do_experts:  # ablate="front*": y_part is already zeroed in Phase 1
                return
            # Unique scatter indices: live row r < T -> r; pad slot i (tk == T) -> T + i in [T, T + 127] (0 collisions)
            nisa.tensor_copy(dst=tk_f, src=tk, engine=vec)
            nisa.tensor_scalar(dst=tk_pad, data=tk_f, op0=nl.greater_equal, operand0=float(T), engine=vec)
            nisa.tensor_tensor(dst=tk_pad, data1=tk_pad, data2=iota_p, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=tk_f, data1=tk_f, data2=tk_pad, op=nl.add, engine=vec)
            nisa.tensor_copy(dst=tk_sc, src=tk_f, engine=vec)
            nisa.dma_copy(dst=y_part.ap(pattern=[[H, R], [1, H]], offset=p * YP_STRIDE * H,
                                        vector_offset=tk_sc, indirect_dim=0), src=src)
            return
        dst = (ctab.ap(pattern=[[H, R], [1, H]], offset=p * CR * H, scalar_offset=kpos, indirect_dim=0)
               if dynamic else ctab[p * CR:p * CR + R, 0:H])
        nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=sync)

    # main pass: U_p[0:RU]
    if p1_opt_on and nprog > 1:
        # V9 Cut A: deferred xq_h barrier (xq_h DMAs from Phase 1 had the entire Phase 2 schedule to drain!)
        nisa.core_barrier(data=xq_h, cores=(0, 1))
    if do_experts:
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0), dge_mode=hw, engine=sync)
        if fe_opt and eff_nslot > nslot0:
            # V5 fe_opt: load slot 2+ AFTER tk DMA (never FIFO-blocks tokh/tk; overlaps with tile_setup + experts 0..1!)
            for s in range(nslot0, eff_nslot):
                gu_sb.append(nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf))
                dn_sb.append(nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf))
                load(s, s)
        tile_setup()
        expert_pass(preloaded=True, main=True)
    else:
        # Keep Phase-2 tokh (nonzero_with_count), inv, xq_h (when p1_opt), and uni worklist alive against DCE
        t_keep = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_keep, src=tokh[0:1, 0:1], dge_mode=hw, engine=sync)
        if p1_opt_on:
            q_k = nl.ndarray((1, 16), dtype=fp8, buffer=nl.sbuf)
            q_f = nl.ndarray((1, 16), dtype=f32, buffer=nl.sbuf)
            q_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_k, src=xq_h[p:p + 1, 0:16], dge_mode=hw, engine=sync)
            nisa.tensor_copy(dst=q_f, src=q_k, engine=vec)
            nisa.tensor_copy(dst=q_i, src=q_f[0:1, 0:1], engine=vec)
            nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=q_i, op=nl.add, engine=vec)
        if uni_v2_on:
            t_jb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=t_jb, src=j_base_p[0:1, 0:1], engine=vec)
            nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=t_jb, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=n_uni, op=nl.add, engine=vec)
        elif uni_ovf_on:
            t_ku = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t_ku, src=uw_kpos[0:1, 0:1], dge_mode=hw, engine=sync)
            nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=t_ku, op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=n_uni, op=nl.add, engine=vec)
        if not do_comb and not scat_c and not mm_comb:
            nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=inv[0][0][0:1, 0:1], op=nl.add, engine=vec)
        nisa.dma_copy(dst=ids_out[p:p + 1, 0:1], src=t_keep, dge_mode=hw, engine=sync)
    store_ctab(dynamic=False)
    if do_comb and not scat_c and not mm_comb and not zrow_early:
        zrow = nl.ndarray((1, H), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=zrow, value=0.0)
        nisa.dma_copy(dst=ctab[p * CR + ZROW:p * CR + ZROW + 1, 0:H], src=zrow, dge_mode=hw, engine=actq)

    # overflow: U_p[RU (i + 1) ..], max over the groups of ceil(n_q / RU) - 1 trips (pads: the zero sink row), each a
    # full expert pass (every weight streamed again) on the next RU list entries
    def body_full(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        if preload_fb and stream:
            for s in range(eff_nslot):
                load(s, s)
        tile_setup()
        expert_pass(preloaded=preload_fb)
        store_ctab(dynamic=True)

    if hot_on:
        a8 = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        affh = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        cgAh = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        scdh = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)

    # (b) a hot trip: the next RU list entries (B rows: they need h_p only, or pads) through h_p alone; a B row's sum
    # is bitwise the one the main tile gives it (there its other experts add affinity 0 x D = +-0 to it, in the same
    # order). In s4 / s9_h1 (hot2_on=False), load_hot runs AFTER tk DMA so tile_gather overlaps weight DMA (2 loops);
    # in V3 s5 (hot2_on=True), load_hot is hoisted outside the inner loop (5 loops); in V7 s9_uni (uni_ovf_on=True),
    # ONE single flat scf.for loop handles hot1, hot2, AND fallback seamlessly with zero loop-carried SBUF!
    def body_hot(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        if stream:
            load_hot(0, ehi)
        tile_gather()
        if do_compute:  # h_p's per-row scales: c_gu A and aff c_dn, the products tile_setup forms for it (bitwise)
            nisa.tensor_tensor(dst=a8, data1=afr[:, p * NE:(p + 1) * NE], data2=ohp, op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
            nisa.tensor_scalar(dst=cgAh, data=cgh, op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
            nisa.tensor_scalar(dst=scdh, data=cdh, op0=nl.multiply, operand0=affh, engine=vec)
        compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
        store_ctab(dynamic=True)

    if uni_v2_on and do_experts and ablate != "pe_noloop":
        # V8 zero-table single-loop overflow: closed-form SBUF counter (0 HBM pointer chases!) + in-SBUF FP32 ysum
        # (ctab mode: exact FP32 across hot2/fallback, 0 prev_y HBM reads!) or direct Matmul-Combine (mm_comb mode)!
        if a_split_on:
            kpos_fp = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=kpos_fp, value=float(RU))
            is_a_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            nis_a_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            jb_cur = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            js_cur = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            npt_cur = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        else:
            kpos_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=kpos_f, value=float(RU))
        epos_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=epos_p, value=0.0)
        wrap_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nwrap_p = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        eid_uf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        eid_u = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        j_u = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        oh_u = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        if loop_opt:
            # V9 loop_opt: alias pg8_u / pd8_u onto dead main-pass cgA / scd (-9.6 KiB/part SBUF across fori_loop!)
            pg8_u = cgA
            pd8_u = scd
        else:
            pg8_u = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
            pd8_u = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
        cg_u = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        cd_u = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
        fst_b = nl.ndarray((PMAX, 1), dtype=u8, buffer=nl.sbuf) if (not mm_comb) else None

        def body_uni(_):
            if a_split_on:
                nisa.tensor_copy(dst=kpos, src=kpos_fp[0:1, :], engine=vec)
            else:
                nisa.tensor_copy(dst=kpos, src=kpos_f, engine=vec)
            # Launch tk immediately on cycle 1 -> SWDGE tile_gather overlaps 100% with load_hot weight DMA!
            nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                          dge_mode=hw, engine=sync)
            if a_split_on:
                nisa.tensor_tensor(dst=is_a_p, data1=a_end_p, data2=kpos_fp, op=nl.greater_equal, engine=vec)
                nisa.tensor_scalar(dst=nis_a_p, data=is_a_p, op0=nl.multiply, operand0=-1.0, op1=nl.add,
                                   operand1=1.0, engine=vec)
                nisa.tensor_tensor(dst=jb_cur, data1=j_base_p, data2=nis_a_p, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=js_cur, data1=j_step_p, data2=nis_a_p, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=js_cur, data1=js_cur, data2=is_a_p, op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=npt_cur, data1=npt_p, data2=nis_a_p, op=nl.multiply, engine=vec)
                nisa.scalar_tensor_tensor(dst=npt_cur, data=is_a_p, op0=nl.multiply, operand0=float(NE),
                                          op1=nl.add, operand1=npt_cur)
                nisa.tensor_tensor(dst=j_u, data1=epos_p, data2=js_cur, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=j_u, data1=j_u, data2=jb_cur, op=nl.add, engine=vec)
            else:
                nisa.tensor_tensor(dst=j_u, data1=epos_p, data2=j_step_p, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=j_u, data1=j_u, data2=j_base_p, op=nl.add, engine=vec)
            nisa.scalar_tensor_tensor(dst=eid_uf, data=j_u[0:1, :], op0=nl.multiply, operand0=float(nprog),
                                      op1=nl.add, operand1=iota_e[0:1, p * NE:p * NE + 1])
            nisa.tensor_copy(dst=eid_u, src=eid_uf, engine=vec)
            if stream:
                load_hot(0, eid_u)
            if loop_opt:
                # V9 loop_opt: issue split-1280 SWDGE gathers immediately, then overlap VectorE counter + scale-pick
                # (oh_u/cg_u/cd_u, independent of afr!) while SWDGE xr8/afr and HWDGE load_hot are in flight!
                tile_gather_dma()
            if (not mm_comb) and do_compute:
                nisa.tensor_scalar(dst=fst_b, data=epos_p, op0=nl.less, operand0=0.5, engine=vec)
            nisa.tensor_scalar(dst=epos_p, data=epos_p, op0=nl.add, operand0=1.0, engine=vec)
            nisa.tensor_tensor(dst=wrap_p, data1=epos_p, data2=npt_cur if a_split_on else npt_p,
                               op=nl.greater_equal, engine=vec)
            nisa.tensor_scalar(dst=nwrap_p, data=wrap_p, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                               engine=vec)
            nisa.tensor_tensor(dst=epos_p, data1=epos_p, data2=nwrap_p, op=nl.multiply, engine=vec)
            if a_split_on:
                nisa.scalar_tensor_tensor(dst=kpos_fp, data=wrap_p, op0=nl.multiply, operand0=float(RU),
                                          op1=nl.add, operand1=kpos_fp)
            else:
                nisa.scalar_tensor_tensor(dst=kpos_f, data=wrap_p[0:1, :], op0=nl.multiply, operand0=float(RU),
                                          op1=nl.add, operand1=kpos_f)
            if loop_opt:
                if do_compute:
                    nisa.tensor_scalar(dst=oh_u, data=kf, op0=nl.equal, operand0=j_u, engine=vec)
                    nisa.tensor_tensor(dst=pg8_u, data1=cg_all, data2=oh_u.expand_dim(2).broadcast(2, C2),
                                       op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=cg_u, op=nl.add, data=pg8_u.permute((0, 2, 1)), axis=2)
                    nisa.tensor_tensor(dst=pd8_u, data1=cd_all, data2=oh_u.expand_dim(2).broadcast(2, KH),
                                       op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=cd_u, op=nl.add, data=pd8_u.permute((0, 2, 1)), axis=2)
                tile_gather_xpose()
                if do_compute:
                    nisa.tensor_tensor(dst=a8, data1=afr[:, p * NE:(p + 1) * NE], data2=oh_u, op=nl.multiply,
                                       engine=vec)
                    nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
                    nisa.tensor_scalar(dst=cgAh, data=cg_u, op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
                    nisa.tensor_scalar(dst=scdh, data=cd_u, op0=nl.multiply, operand0=affh, engine=vec)
            else:
                tile_gather()
                if do_compute:
                    nisa.tensor_scalar(dst=oh_u, data=kf, op0=nl.equal, operand0=j_u, engine=vec)
                    nisa.tensor_tensor(dst=pg8_u, data1=cg_all, data2=oh_u.expand_dim(2).broadcast(2, C2),
                                       op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=cg_u, op=nl.add, data=pg8_u.permute((0, 2, 1)), axis=2)
                    nisa.tensor_tensor(dst=pd8_u, data1=cd_all, data2=oh_u.expand_dim(2).broadcast(2, KH),
                                       op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=cd_u, op=nl.add, data=pd8_u.permute((0, 2, 1)), axis=2)
                    nisa.tensor_tensor(dst=a8, data1=afr[:, p * NE:(p + 1) * NE], data2=oh_u, op=nl.multiply,
                                       engine=vec)
                    nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
                    nisa.tensor_scalar(dst=cgAh, data=cg_u, op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
                    nisa.tensor_scalar(dst=scdh, data=cd_u, op0=nl.multiply, operand0=affh, engine=vec)
            if mm_comb:
                compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
                store_mm(add_prev=True)
            else:
                if do_compute:
                    nisa.tensor_copy_predicated(dst=ysum, src=0.0, predicate=fst_b.broadcast(1, H))
                compute(0, cgAh if do_compute else None, scdh if do_compute else None, False)
                store_ctab(dynamic=True)

        def _pipe_j(dst_j, wrap):
            """V13: body_uni's closed form at the counter's position (epos_p, kpos): dst_j = j_base + epos j_step
            (a_split: an A-spill tile, kpos <= a_end, runs j = epos over NE units; wrap: npt_cur for the wrap)."""
            if a_split_on:
                nisa.tensor_tensor(dst=is_a_p, data1=a_end_p, data2=kpos_fp, op=nl.greater_equal, engine=vec)
                nisa.tensor_scalar(dst=nis_a_p, data=is_a_p, op0=nl.multiply, operand0=-1.0, op1=nl.add,
                                   operand1=1.0, engine=vec)
                nisa.tensor_tensor(dst=jb_cur, data1=j_base_p, data2=nis_a_p, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=js_cur, data1=j_step_p, data2=nis_a_p, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=js_cur, data1=js_cur, data2=is_a_p, op=nl.add, engine=vec)
                if wrap:
                    nisa.tensor_tensor(dst=npt_cur, data1=npt_p, data2=nis_a_p, op=nl.multiply, engine=vec)
                    nisa.scalar_tensor_tensor(dst=npt_cur, data=is_a_p, op0=nl.multiply, operand0=float(NE),
                                              op1=nl.add, operand1=npt_cur)
                nisa.tensor_tensor(dst=dst_j, data1=epos_p, data2=js_cur, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=dst_j, data1=dst_j, data2=jb_cur, op=nl.add, engine=vec)
            else:
                nisa.tensor_tensor(dst=dst_j, data1=epos_p, data2=j_step_p, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=dst_j, data1=dst_j, data2=j_base_p, op=nl.add, engine=vec)

        def body_uni_pipe(_):
            """V13: unit u (its rows in the prefetch buffers, its weights in slot s_pu) as body_uni computes it, with
            unit u + 1's rows gathered after unit u's x^T and scales, its gate/up weights loaded after unit u's
            gate/up matmuls and its down weights after unit u's ctab store."""
            if a_split_on:
                nisa.tensor_copy(dst=kpos, src=kpos_fp[0:1, :], engine=vec)
            else:
                nisa.tensor_copy(dst=kpos, src=kpos_f, engine=vec)
            _pipe_j(j_u, True)
            if do_compute:
                nisa.tensor_scalar(dst=fst_b, data=epos_p, op0=nl.less, operand0=0.5, engine=vec)
            nisa.tensor_scalar(dst=epos_p, data=epos_p, op0=nl.add, operand0=1.0, engine=vec)
            nisa.tensor_tensor(dst=wrap_p, data1=epos_p, data2=npt_cur if a_split_on else npt_p,
                               op=nl.greater_equal, engine=vec)
            nisa.tensor_scalar(dst=nwrap_p, data=wrap_p, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                               engine=vec)
            nisa.tensor_tensor(dst=epos_p, data1=epos_p, data2=nwrap_p, op=nl.multiply, engine=vec)
            if a_split_on:
                nisa.scalar_tensor_tensor(dst=kpos_fp, data=wrap_p, op0=nl.multiply, operand0=float(RU),
                                          op1=nl.add, operand1=kpos_fp)
            else:
                nisa.scalar_tensor_tensor(dst=kpos_f, data=wrap_p[0:1, :], op0=nl.multiply, operand0=float(RU),
                                          op1=nl.add, operand1=kpos_f)
            _gather_xpose(xr8_p)
            if do_compute:
                nisa.tensor_scalar(dst=oh_u, data=kf, op0=nl.equal, operand0=j_u, engine=vec)
                nisa.tensor_tensor(dst=pg8_u, data1=cg_all, data2=oh_u.expand_dim(2).broadcast(2, C2),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=cg_u, op=nl.add, data=pg8_u.permute((0, 2, 1)), axis=2)
                nisa.tensor_tensor(dst=pd8_u, data1=cd_all, data2=oh_u.expand_dim(2).broadcast(2, KH),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=cd_u, op=nl.add, data=pd8_u.permute((0, 2, 1)), axis=2)
                nisa.tensor_tensor(dst=a8, data1=afr_p[:, p * NE:(p + 1) * NE], data2=oh_u, op=nl.multiply,
                                   engine=vec)
                nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
                nisa.tensor_scalar(dst=cgAh, data=cg_u, op0=nl.multiply, operand0=afr_p[:, EL:EW], engine=vec)
                nisa.tensor_scalar(dst=scdh, data=cd_u, op0=nl.multiply, operand0=affh, engine=vec)
            # unit u + 1 (past the last unit: clamped addresses, discarded)
            _pipe_j(j_pn, False)
            _pipe_addr(j_pn)
            nisa.tensor_scalar(dst=kpos_pf, data=kpos_fp[0:1, :] if a_split_on else kpos_f, op0=nl.minimum,
                               operand0=MAX_KPOS_P, engine=vec)
            nisa.tensor_copy(dst=kpos_pi, src=kpos_pf, engine=vec)
            _pipe_rows(kpos_pi)
            if do_compute:
                nisa.tensor_copy_predicated(dst=ysum, src=0.0, predicate=fst_b.broadcast(1, H))
                compute(s_pu, cgAh, scdh, False, after_gu=(lambda: load_hot_gu(s_pu, eid_pi)) if stream else None)
            elif stream:
                load_hot_gu(s_pu, eid_pi)
            store_ctab(dynamic=True)
            if stream:
                load_hot_dn(s_pu, eid_pi)

    elif uni_ovf_on and do_experts and ablate != "pe_noloop":
        # Hoisted V7 single-loop overflow temps (NCC_IGCA040; ZERO SBUF mutated across loop iterations!)
        wpos_u = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=wpos_u, value=0)
        eid_u = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        j_u = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        fst_u = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        fst_b = nl.ndarray((PMAX, 1), dtype=u8, buffer=nl.sbuf)
        oh_u = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        pg8_u = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
        pd8_u = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
        cg_u = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        cd_u = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
        prev_y = nl.ndarray((PMAX, H), dtype=cdt, buffer=nl.sbuf) if (do_comb and do_compute) else None

        def body_uni(_):
            nisa.dma_copy(dst=kpos, src=uw_kpos.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=wpos_u,
                                                   indirect_dim=0), dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=eid_u, src=uw_eid.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=wpos_u,
                                                   indirect_dim=0), dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=j_u, src=uw_j.ap(pattern=[[0, PMAX], [1, 1]], offset=0, scalar_offset=wpos_u,
                                               indirect_dim=0), dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=fst_u, src=uw_fst.ap(pattern=[[0, PMAX], [1, 1]], offset=0, scalar_offset=wpos_u,
                                                   indirect_dim=0), dge_mode=hw, engine=sync)
            nisa.tensor_scalar(dst=wpos_u, data=wpos_u, op0=nl.add, operand0=1, engine=vec)
            # Issue tk BEFORE load_hot so SWDGE tile_gather + xq FP8 transposes overlap 100% with weight DMA!
            nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                          dge_mode=hw, engine=sync)
            if stream:
                load_hot(0, eid_u)
            if do_comb and do_compute:
                # Read prior partial sum on the exact same sync queue as store_ctab (zero cross-queue aliasing);
                # NaN-safely zero via predicated copy whenever fst_u > 0.5 (first expert on this overflow tile)!
                nisa.dma_copy(dst=prev_y, src=ctab.ap(pattern=[[H, R], [1, H]], offset=p * CR * H, scalar_offset=kpos,
                                                      indirect_dim=0), dge_mode=hw, engine=sync)
            tile_gather()
            if do_compute:
                nisa.tensor_scalar(dst=oh_u, data=kf, op0=nl.equal, operand0=j_u, engine=vec)
                nisa.tensor_tensor(dst=pg8_u, data1=cg_all, data2=oh_u.expand_dim(2).broadcast(2, C2),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=cg_u, op=nl.add, data=pg8_u.permute((0, 2, 1)), axis=2)
                nisa.tensor_tensor(dst=pd8_u, data1=cd_all, data2=oh_u.expand_dim(2).broadcast(2, KH),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=cd_u, op=nl.add, data=pd8_u.permute((0, 2, 1)), axis=2)
                nisa.tensor_tensor(dst=a8, data1=afr[:, p * NE:(p + 1) * NE], data2=oh_u, op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
                nisa.tensor_scalar(dst=cgAh, data=cg_u, op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
                nisa.tensor_scalar(dst=scdh, data=cd_u, op0=nl.multiply, operand0=affh, engine=vec)
            compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
            if do_comb:
                if do_compute:
                    nisa.tensor_scalar(dst=fst_b, data=fst_u, op0=nl.greater, operand0=0.5, engine=vec)
                    nisa.tensor_copy_predicated(dst=prev_y, src=0.0, predicate=fst_b.broadcast(1, H))
                if ctab_bf16:
                    nisa.tensor_copy(dst=yo, src=ysum, engine=vec)
                    if do_compute:
                        nisa.tensor_tensor(dst=yo, data1=yo, data2=prev_y, op=nl.add, engine=vec)
                    src_u = yo
                else:
                    if do_compute:
                        nisa.tensor_tensor(dst=ysum, data1=ysum, data2=prev_y, op=nl.add, engine=vec)
                    src_u = ysum
                nisa.dma_copy(dst=ctab.ap(pattern=[[H, R], [1, H]], offset=p * CR * H, scalar_offset=kpos,
                                          indirect_dim=0), src=src_u, dge_mode=hw, engine=sync)

    def _hot_scales(oh_v, cg_v, cd_v, af_src):
        if do_compute:
            nisa.tensor_tensor(dst=a8, data1=af_src[:, p * NE:(p + 1) * NE], data2=oh_v, op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
            nisa.tensor_scalar(dst=cgAh, data=cg_v, op0=nl.multiply, operand0=af_src[:, EL:EW], engine=vec)
            nisa.tensor_scalar(dst=scdh, data=cd_v, op0=nl.multiply, operand0=affh, engine=vec)

    def body_hot1(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        tile_gather()
        _hot_scales(ohp, cgh, cdh, afr)
        compute(s_h1, cgAh if do_compute else None, scdh if do_compute else None, True)
        store_ctab(dynamic=True)

    def body_hot2(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        tile_gather()
        _hot_scales(ohlop, cgh_lo, cdh_lo, afr)
        compute(s_h1, cgAh if do_compute else None, scdh if do_compute else None, True)
        _hot_scales(ohhip, cgh_hi, cdh_hi, afr)
        compute(s_h2, cgAh if do_compute else None, scdh if do_compute else None, False)
        store_ctab(dynamic=True)

    if hot_db_on and do_experts and ablate != "pe_noloop":
        # V12.1 hoisted prefetch buffers (+2.58 KiB/part SBUF, NCC_IGCA040); clamped to (NTP - 1) * RU so the final
        # trip's discarded prefetch stays strictly inside written tokh[0..RLP) with valid indices in [0, T] (B07).
        kpos_nf = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        kpos_n = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        tk_n = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        xr8_n = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
        afr_n = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
        MAX_KPOS_F = float((NTP - 1) * RU)

        def _prefetch_tk():
            nisa.tensor_copy(dst=kpos_nf, src=kpos, engine=vec)
            nisa.tensor_scalar(dst=kpos_nf, data=kpos_nf, op0=nl.add, operand0=float(RU), op1=nl.minimum,
                               operand1=MAX_KPOS_F, engine=vec)
            nisa.tensor_copy(dst=kpos_n, src=kpos_nf, engine=vec)
            nisa.dma_copy(dst=tk_n, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos_n,
                                                indirect_dim=0), dge_mode=hw, engine=sync)

        def _prefetch_rows():
            _gather_dma(tk_n, xr8_n, afr_n)

        def body_hot1_db(_):
            nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
            _gather_xpose(xr8_n)
            _hot_scales(ohp, cgh, cdh, afr_n)
            _prefetch_tk()
            _prefetch_rows()
            compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
            store_ctab(dynamic=True)

        def body_hot2_db(_):
            nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
            _gather_xpose(xr8_n)
            if do_compute:
                nisa.tensor_copy(dst=afr, src=afr_n, engine=vec)
            _hot_scales(ohlop, cgh_lo, cdh_lo, afr)
            _prefetch_tk()
            _prefetch_rows()
            compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
            _hot_scales(ohhip, cgh_hi, cdh_hi, afr)
            compute(1, cgAh if do_compute else None, scdh if do_compute else None, False)
            store_ctab(dynamic=True)
    else:
        _prefetch_tk = _prefetch_rows = body_hot1_db = body_hot2_db = None

    if T > RU and do_experts and ablate != "pe_noloop":  # T <= RU rows cannot overflow one pass: no register loop
        def _run_hot1_outer(cnt_src):
            hh1_reg = nisa.register_alloc()
            nisa.register_load(dst=hh1_reg, src=has_h1)
            h1_reg = nisa.register_alloc()
            nisa.register_load(dst=h1_reg, src=cnt_src)

            def hot1_outer(_):
                if peel0_on:
                    # V12 trip-0 peel: load_hot(0) overlaps tile_gather(); remaining nho1 - 1 trips need 0 weight DMAs
                    nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
                    nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos,
                                                      indirect_dim=0), dge_mode=hw, engine=sync)
                    if stream:
                        load_hot(0, ehi)
                    tile_gather()
                    _hot_scales(ohp, cgh, cdh, afr)
                    if hot_db_on:
                        _prefetch_tk()
                        _prefetch_rows()
                    compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
                    store_ctab(dynamic=True)
                    nl.fori_loop(0, h1_reg, body_hot1_db if hot_db_on else body_hot1)
                else:
                    if stream:
                        load_hot(0, ehi)
                    nl.fori_loop(0, h1_reg, body_hot1)

            nl.fori_loop(0, hh1_reg, hot1_outer)

        if static_trips is not None:  # perf-sim builds only: k trips unrolled (hot trips when hot, else full)
            if hot2_on and stream:
                load_hot(0, ehi)
            for i in range(static_trips):
                (body_hot1 if hot2_on else (body_hot if hot_on else body_full))(i)
        elif uni_ovf_on:  # V7: ONE single flat scf.for loop for hot1, hot2, AND fallback (+12.3 us vs +39.4 us!)
            if not hoist_ureg:
                u_reg = nisa.register_alloc()
                nisa.register_load(dst=u_reg, src=n_uni)
            nl.fori_loop(0, u_reg, body_uni_pipe if pipe_uni_on else body_uni)
        elif pre_hot_on:  # V12d: hot weights prefetched behind expert_pass tail -> 2 (hot1) or 3 (hot2) loops, no outer
            if a_split_on:
                f_reg = nisa.register_alloc()
                nisa.register_load(dst=f_reg, src=nfu)
                nl.fori_loop(0, f_reg, body_full)
            h1_reg = nisa.register_alloc()
            nisa.register_load(dst=h1_reg, src=nho1 if hot2_on else nho)
            nl.fori_loop(0, h1_reg, body_hot1)
            if hot2_on:
                h2_reg = nisa.register_alloc()
                nisa.register_load(dst=h2_reg, src=nho2)
                nl.fori_loop(0, h2_reg, body_hot2)
            if not a_split_on:
                f_reg = nisa.register_alloc()
                nisa.register_load(dst=f_reg, src=nfu)
                nl.fori_loop(0, f_reg, body_full)
        elif hot2_on:  # V3/V12: resident 1-hot loop, resident 2-hot loop, pipelined body_full (full first if a_split)
            if a_split_on:
                f_reg = nisa.register_alloc()
                nisa.register_load(dst=f_reg, src=nfu)
                nl.fori_loop(0, f_reg, body_full)
            _run_hot1_outer(h1m1 if peel0_on else nho1)
            hh2_reg = nisa.register_alloc()
            nisa.register_load(dst=hh2_reg, src=has_h2)
            h2_reg = nisa.register_alloc()
            nisa.register_load(dst=h2_reg, src=h2m1 if peel0_on else nho2)

            def hot2_outer(_):
                if peel0_on:
                    # V12 trip-0 peel: load_hot(0) overlaps tile_gather(), load_hot(1) overlaps compute(0)!
                    nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
                    nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos,
                                                      indirect_dim=0), dge_mode=hw, engine=sync)
                    if stream:
                        load_hot(0, ehi_lo)
                    tile_gather()
                    if hot_db_on:
                        _prefetch_tk()
                    if stream:
                        load_hot(1, ehi_hi)
                    _hot_scales(ohlop, cgh_lo, cdh_lo, afr)
                    if hot_db_on:
                        _prefetch_rows()
                    compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
                    _hot_scales(ohhip, cgh_hi, cdh_hi, afr)
                    compute(1, cgAh if do_compute else None, scdh if do_compute else None, False)
                    store_ctab(dynamic=True)
                    nl.fori_loop(0, h2_reg, body_hot2_db if hot_db_on else body_hot2)
                else:
                    if stream:
                        load_hot(0, ehi_lo)
                        load_hot(1, ehi_hi)
                    nl.fori_loop(0, h2_reg, body_hot2)

            nl.fori_loop(0, hh2_reg, hot2_outer)
            if not a_split_on:
                f_reg = nisa.register_alloc()
                nisa.register_load(dst=f_reg, src=nfu)
                nl.fori_loop(0, f_reg, body_full)
        elif hot_on:  # s4 / s9_h1 / V12d s12d_h1 (hot2=False): hot1 + fallback (full first when a_split; peel0 optional)
            if a_split_on:
                f_reg = nisa.register_alloc()
                nisa.register_load(dst=f_reg, src=nfu)
                nl.fori_loop(0, f_reg, body_full)
            if peel0_on:
                _run_hot1_outer(h1m1)
            else:
                h_reg = nisa.register_alloc()
                nisa.register_load(dst=h_reg, src=nho)
                nl.fori_loop(0, h_reg, body_hot)
            if not a_split_on:
                f_reg = nisa.register_alloc()
                nisa.register_load(dst=f_reg, src=nfu)
                nl.fori_loop(0, f_reg, body_full)
        else:
            n_reg = nisa.register_alloc()
            nisa.register_load(dst=n_reg, src=nit)
            nl.fori_loop(0, n_reg, body_full)

    # ---- 4. y = U_0 row + U_1 row, rounded (+ the shared slice, rounded once more); this program's rows
    if not do_comb:
        if sh is None:
            nisa.memset(dst=yo, value=0.0)
        for m in range(NRT):
            n, r0 = rows_m[m], R0 + m * PMAX
            src_y = shy[0:n, m, :] if sh is not None else yo[0:n, :]
            nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=src_y, dge_mode=hw, engine=sync if m % 2 == 0 else actq)
        return (y_out, ids_out, dbg_out) if dbg else (y_out, ids_out)
    if nprog > 1:
        nisa.core_barrier(data=y_part if scat_c else (y_exch if mm_comb else ctab), cores=(0, 1))
    if comb_s2 and not scat_c and not mm_comb:
        # V8 split-1280 (<=2048 cols!) + double-buffered Step-4 SWDGE ctab gather (100% bitwise s5!)
        g_db = [[nl.ndarray((PMAX, H), dtype=cdt, buffer=nl.sbuf) for _ in range(nprog)] for _ in range(2)]
        yo_db = [yo, nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)] if loop_opt else None

        def _gather_comb(m_idx):
            n_, slot_ = rows_m[m_idx], m_idx % 2
            for q in range(nprog):
                for h2 in range(2):
                    nisa.dma_copy(dst=g_db[slot_][q][0:n_, h2 * (H // 2):(h2 + 1) * (H // 2)],
                                  src=ctab.ap(pattern=[[H, n_], [1, H // 2]], offset=h2 * (H // 2),
                                              vector_offset=inv[m_idx][q][0:n_, 0:1], indirect_dim=0))

        _gather_comb(0)
        for m in range(NRT):
            n, r0, slot_ = rows_m[m], R0 + m * PMAX, m % 2
            if m + 1 < NRT:
                _gather_comb(m + 1)
            ydst = yo_db[slot_] if loop_opt else yo
            if nprog > 1:
                nisa.tensor_tensor(dst=ydst[0:n, :], data1=g_db[slot_][0][0:n, :], data2=g_db[slot_][1][0:n, :],
                                   op=nl.add, engine=vec)
            else:
                nisa.tensor_copy(dst=ydst[0:n, :], src=g_db[slot_][0][0:n, :], engine=vec)
            if sh is not None:
                nisa.tensor_tensor(dst=ydst[0:n, :], data1=ydst[0:n, :], data2=shy[0:n, m, :], op=nl.add, engine=vec)
            if st_io:
                nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=ydst[0:n, :])
            else:
                nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=ydst[0:n, :], dge_mode=hw,
                              engine=sync if m % 2 == 0 else actq)
        if dbg:
            return y_out, ids_out, dbg_out
        return y_out, ids_out
    if ctab_bf16:
        g0 = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        g1 = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    else:
        g0 = ysum
        g1 = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        gs = (g0, g1)
        for q in range(nprog):
            if scat_c:
                nisa.dma_copy(dst=gs[q][0:n, :],
                              src=y_part[q * YP_STRIDE + r0:q * YP_STRIDE + r0 + n, 0:H],
                              dge_mode=hw, engine=sync if q == 0 else actq)
            elif mm_comb:
                nisa.dma_copy(dst=gs[q][0:n, :],
                              src=y_exch[q * T + r0:q * T + r0 + n, 0:H],
                              dge_mode=hw, engine=sync if q == 0 else actq)
            else:
                nisa.dma_copy(dst=gs[q][0:n, :], src=ctab.ap(pattern=[[H, n], [1, H]], offset=0,
                                                              vector_offset=inv[m][q][0:n, 0:1], indirect_dim=0))
        if nprog > 1:
            nisa.tensor_tensor(dst=yo[0:n, :], data1=g0[0:n, :], data2=g1[0:n, :], op=nl.add, engine=vec)
        else:
            nisa.tensor_copy(dst=yo[0:n, :], src=g0[0:n, :], engine=vec)
        if sh is not None:  # bf16(routed + shared), the torch path's cast / add
            nisa.tensor_tensor(dst=yo[0:n, :], data1=yo[0:n, :], data2=shy[0:n, m, :], op=nl.add, engine=vec)
        nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=yo[0:n, :], dge_mode=hw, engine=sync if m % 2 == 0 else actq)
    if dbg:
        return y_out, ids_out, dbg_out
    return y_out, ids_out


# ---- Track M2: pre-AG decode router + FP8 packet encoder (K-sharded contiguous static DMA -> full HBM BW!)
def _route_pack_decode(x, live, gate_t, pw=None):
    """Exact BF16 router + per-row E4M3 quantizer on a rank's own decode rows `x [S, H]` BF16 (1 <= S <= 128),
    packing ONE `[S, PW]` BF16 packet (`H` E4M3 bytes of `x / A` | `A` fp32 | 10 u32 ids | 10 w_hi | 10 w_lo | 0 pad;
    ZERO BF16 NaN/Inf bit patterns).
    Shards the K dimension (`H`) across LNC2 (`KH2 = KH // nprog` = 10 contiguous 128-row K-tiles = 1.31 MB/core) so
    EVERY `gate_t` load is a 100% contiguous 128 KiB static DMA burst (no strided `hwdge`, eliminating j423's 83 GB/s
    stall!), overlaps `x8` quantization with the `lg_h` core barrier, handles odd `S=1` via full-tile `xr_k` memset,
    and zeroes dead rows (`live < 0.5`) via predicated copy before any math."""
    S, H = x.shape
    E = gate_t.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    KH = H // PMAX
    KH2 = KH // nprog
    H2 = KH2 * PMAX
    PW = pkt_cols(H) if pw is None else pw
    PW2 = PW // nprog
    ROUTE_OFF = H // 2 + 2
    Sp = S if S % 2 == 0 else S + 1  # even stationary free dim for BF16 nc_matmul (handles S=1 cleanly)
    kernel_assert(nprog <= 2 and 1 <= S <= PMAX and H % (2 * PMAX) == 0 and KH % nprog == 0
                  and TOP_K < E <= PSUM_FMAX and tuple(gate_t.shape) == (H, E),
                  f"route_pack_decode shapes x {tuple(x.shape)} gate_t {tuple(gate_t.shape)}")
    kernel_assert(live is None or tuple(live.shape) == (S, 1),
                  f"live must be [S, 1], got {None if live is None else tuple(live.shape)}")
    kernel_assert(pkt_min_cols(H) <= PW <= 2048 and PW % 16 == 0 and PW % nprog == 0,
                  f"PW {PW} invalid for H {H} / nprog {nprog}")
    fp8, bf16, f32, u32, u8 = nl.float8_e4m3, nl.bfloat16, nl.float32, nl.uint32, nl.uint8
    vec, pe = nisa.engine.vector, nisa.engine.tensor

    pkt = nl.ndarray((S, PW), dtype=bf16, buffer=nl.shared_hbm)
    lg_h = nl.ndarray((nprog, S, E), dtype=f32, buffer=nl.shared_hbm)

    # Static contiguous DMAs: x_k (this core's H/2 cols), live, full x (for x8 quantize), and KH2 contiguous 128xE
    # blocks of gate_t (1.31 MB/core at full static-DMA HBM BW, zero strided hwdge!)
    xr_k = nl.ndarray((PMAX, H2), dtype=bf16, buffer=nl.sbuf)
    if Sp > S:  # memset full tile from partition 0 (nisa.memset requires partition start in {0, 32, 64, 96})
        nisa.memset(dst=xr_k, value=0.0)
    nisa.dma_copy(dst=xr_k[0:S, 0:H2], src=x.ap(pattern=[[H, S], [1, H2]], offset=p * H2))
    if live is not None:
        lvb = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        dead = nl.ndarray((PMAX, 1), dtype=u8, buffer=nl.sbuf)
        nisa.dma_copy(dst=lvb[0:S, 0:1], src=live[0:S, 0:1])
    xr = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr[0:S, 0:H], src=x[0:S, 0:H])
    gT = [nl.ndarray((PMAX, E), dtype=bf16, buffer=nl.sbuf) for _ in range(KH2)]
    for k in range(KH2):
        nisa.dma_copy(dst=gT[k], src=gate_t.ap(pattern=[[E, PMAX], [1, E]], offset=(p * KH2 + k) * PMAX * E))
    if live is not None:
        nisa.tensor_scalar(dst=dead[0:S, 0:1], data=lvb[0:S, 0:1], op0=nl.less, operand0=0.5, engine=vec)
        nisa.tensor_copy_predicated(dst=xr_k[0:S, :], src=0.0, predicate=dead[0:S, 0:1].broadcast(1, H2))
        nisa.tensor_copy_predicated(dst=xr[0:S, :], src=0.0, predicate=dead[0:S, 0:1].broadcast(1, H))

    # Transpose xr_k[0:Sp] (only KH2 = 10 transposes/core!) and accumulate partial router logits over this core's KH2
    xT = nl.ndarray((PMAX, KH2, PMAX), dtype=bf16, buffer=nl.sbuf)
    for k0 in range(0, KH2, TRG):
        g = min(TRG, KH2 - k0)
        pt = nl.ndarray((PMAX, TRG, PMAX), dtype=bf16, buffer=nl.psum)
        for jj in range(g):
            nisa.nc_transpose(dst=pt[:, jj, 0:Sp], data=xr_k[0:Sp, (k0 + jj) * PMAX:(k0 + jj + 1) * PMAX], engine=pe)
        nisa.tensor_copy(dst=xT[:, k0:k0 + g, 0:Sp], src=pt[:, 0:g, 0:Sp], engine=vec)
    plg = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
    for k in range(KH2):
        nisa.nc_matmul(dst=plg[0:Sp, 0:E], stationary=xT[:, k, 0:Sp], moving=gT[k], accumulate=k > 0)
    lgp = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lgp[0:S, :], src=plg[0:S, 0:E], engine=vec)
    nisa.dma_copy(dst=lg_h.ap(pattern=[[E, S], [1, E]], offset=p * S * E), src=lgp[0:S, :])

    # Overlap E4M3 activation quantization on VectorE while lg_h DMA drains before core_barrier!
    ab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    sca = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    x8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    nisa.activation(dst=ab[0:S, :], op=nl.abs, data=xr[0:S, :])
    nisa.tensor_reduce(dst=sca[0:S, 0:1], op=nl.maximum, data=ab[0:S, :], axis=1)
    token_scales(sca[0:S, 1:2], sca[0:S, 2:3], sca[0:S, 0:1], sca[0:S, 3:4])
    nisa.tensor_scalar(dst=x8[0:S, :], data=xr[0:S, :], op0=nl.multiply, operand0=sca[0:S, 2:3], engine=vec)
    if nprog > 1:
        nisa.core_barrier(data=lg_h, cores=(0, 1))

    # Sum both cores' partial logits identically on both cores -> exact top-10 + softmax + pack
    lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    if nprog > 1:
        lg1 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lg[0:S, :], src=lg_h.ap(pattern=[[E, S], [1, E]], offset=0))
        nisa.dma_copy(dst=lg1[0:S, :], src=lg_h.ap(pattern=[[E, S], [1, E]], offset=S * E))
        nisa.tensor_tensor(dst=lg[0:S, :], data1=lg[0:S, :], data2=lg1[0:S, :], op=nl.add, engine=vec)
    else:
        nisa.tensor_copy(dst=lg[0:S, :], src=lgp[0:S, :], engine=vec)

    lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
    v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    w10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    whi = nl.ndarray((PMAX, TOP_K), dtype=bf16, buffer=nl.sbuf)
    whi_f = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    wlo_f = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    nisa.max8(dst=v8[0][0:S, :], src=lg[0:S, :])
    nisa.nc_match_replace8(dst=lg2[0:S, :], data=lg[0:S, :], vals=v8[0][0:S, :], imm=-3.0e38, dst_idx=i8[0][0:S, :])
    nisa.max8(dst=v8[1][0:S, :], src=lg2[0:S, :])
    nisa.nc_match_replace8(dst=lg[0:S, :], data=lg2[0:S, :], vals=v8[1][0:S, :], imm=-3.0e38, dst_idx=i8[1][0:S, :])
    nisa.tensor_copy(dst=v10[0:S, 0:8], src=v8[0][0:S, :], engine=vec)
    nisa.tensor_copy(dst=v10[0:S, 8:TOP_K], src=v8[1][0:S, 0:TOP_K - 8], engine=vec)
    nisa.tensor_scalar(dst=sm[0:S, 0:1], data=v8[0][0:S, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
    nisa.activation(dst=ex[0:S, :], op=nl.exp, data=v10[0:S, :], bias=sm[0:S, 0:1])
    nisa.tensor_reduce(dst=sm[0:S, 1:2], op=nl.add, data=ex[0:S, :], axis=1)
    nisa.reciprocal(dst=sm[0:S, 2:3], data=sm[0:S, 1:2])
    nisa.tensor_scalar(dst=w10[0:S, :], data=ex[0:S, :], op0=nl.multiply, operand0=sm[0:S, 2:3], engine=vec)

    pt8 = nl.ndarray((PMAX, PW), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=pt8[0:S, ROUTE_OFF:PW], value=0.0)
    nisa.tensor_copy(dst=pt8.view(fp8)[0:S, 0:H], src=x8[0:S, :], engine=vec)
    nisa.tensor_copy(dst=pt8.view(f32)[0:S, H // 4:H // 4 + 1], src=sca[0:S, 1:2], engine=vec)
    p_u32 = pt8.view(u32)
    nisa.tensor_copy(dst=p_u32[0:S, H // 4 + 1:H // 4 + 9], src=i8[0][0:S, :], engine=vec)
    nisa.tensor_copy(dst=p_u32[0:S, H // 4 + 9:H // 4 + 1 + TOP_K], src=i8[1][0:S, 0:TOP_K - 8], engine=vec)
    nisa.tensor_copy(dst=whi[0:S, :], src=w10[0:S, :], engine=vec)
    nisa.tensor_copy(dst=whi_f[0:S, :], src=whi[0:S, :], engine=vec)
    nisa.tensor_tensor(dst=wlo_f[0:S, :], data1=w10[0:S, :], data2=whi_f[0:S, :], op=nl.subtract, engine=vec)
    nisa.tensor_copy(dst=pt8[0:S, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K], src=whi[0:S, :], engine=vec)
    nisa.tensor_copy(dst=pt8[0:S, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K], src=wlo_f[0:S, :], engine=vec)
    # Disjoint column writes across LNC2 cores (static DMA, 16B-aligned halves, works for any S in 1..128 incl. odd S=1!)
    nisa.dma_copy(dst=pkt.ap(pattern=[[PW, S], [1, PW2]], offset=p * PW2),
                  src=pt8[0:S, p * PW2:(p + 1) * PW2])
    return pkt


def make_pack_entry(name: str, with_live: bool = True, pw=None):
    """Entry for `_route_pack_decode` with distinct qualname `name` (optional explicit packet width `pw`)."""
    if with_live:
        def fn(x, live, gate_t):
            return _route_pack_decode(x, live, gate_t, pw=pw)
    else:
        def fn(x, gate_t):
            return _route_pack_decode(x, None, gate_t, pw=pw)
    fn.__name__ = fn.__qualname__ = name
    return fn


def pack_entry(tag: str = "", with_live: bool = True, pw=None):
    sfx = "live" if with_live else "raw"
    pws = f"_w{pw}" if pw is not None else ""
    return make_pack_entry(f"moe_dec_rpk_{sfx}{pws}" + (f"_{tag}" if tag else ""), with_live=with_live, pw=pw)


# ---- V6 (`_v2g_s8`): Straight-Line 0-Loop Per-Expert Phase A (fixed M0 in {16, 32}) + 1-Loop Overflow Phase B
# + Exact FP32 PSUM Matmul-Combine + Contiguous HWDGE Exchange (eliminates 5-loop CFG fences, hot1/hot2 & inv
# scheduling, and Step-4 SWDGE ctab gathers while preserving zero-truncation exactness and B08 LNC2 lockstep!)
def _v2g_s8(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh=None, m0=32, nslot=NSLOT, wlay="r1", ablate=None):
    Tx, H = x.shape
    T = Tx if fidx is None else fidx.shape[0]
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    E = gate_t.shape[1]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    KH, KD = H // PMAX, I // PMAX
    KH2 = KH // 2
    KDa = (KD + 1) // 2
    C2 = 2 * KD
    NE = EL // nprog
    NE16 = 16 * NE
    TH = T // nprog
    R0 = p * TH
    NRT = _cdiv(TH, PMAX)
    rows_m = [min(PMAX, TH - m * PMAX) for m in range(NRT)]
    NT = _cdiv(T, PMAX)
    rows_of = [min(PMAX, T - c * PMAX) for c in range(NT)]
    RL = NT * PMAX
    RLP = RL
    LW_E = RLP + 1
    EW = EL + 1
    PADT = T
    M0 = m0
    NA = NE * M0
    N_GRP = _cdiv(NA, PMAX)
    NA_PAD = N_GRP * PMAX
    MAX_C = _cdiv(max(T - M0, 1), PMAX)
    W_MAX = NE * MAX_C
    LW_PAD = max(RLP, M0 + MAX_C * PMAX)
    eff_nslot = min(nslot, NE)
    kernel_assert(nprog <= 2, "the LNC2 grid at most")
    kernel_assert(0 < T <= MAX_T and T % nprog == 0 and T % 2 == 0 and TH <= 4 * PMAX,
                  f"moe_decode_v2g s8 needs even T <= {MAX_T} (T / 2 <= 512), got {T}")
    kernel_assert(fidx is None or tuple(fidx.shape) == (T, 1),
                  f"fidx must be [T, 1], got {None if fidx is None else tuple(fidx.shape)}")
    kernel_assert(H % (2 * PMAX) == 0 and I % PMAX == 0 and H % 2 == 0, f"H {H} / I {I} not supported")
    kernel_assert(tuple(gate_t.shape) == (H, E) and TOP_K < E <= PSUM_FMAX, "gate_t must be [H, E<=512]")
    kernel_assert(tuple(e0.shape) == (1, 1), f"e0 must be [1, 1], got {tuple(e0.shape)}")
    kernel_assert(EL % nprog == 0 and EL <= PMAX and NE16 <= PMAX, f"E_L {EL} / NE {NE} not supported")
    kernel_assert(M0 in (16, 32) and M0 <= PMAX and 2 * KD * PMAX <= 2048, f"M0 {M0} / I {I} not supported")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    kernel_assert(tuple(c_gu.shape) == (EL, C2) and tuple(c_dn.shape) == (EL, KH),
                  f"scales must be [E_L, {C2}] / [E_L, {KH}], got {tuple(c_gu.shape)} / {tuple(c_dn.shape)}")
    kernel_assert(nslot >= 1 and NE >= 1 and wlay in ("v2", "r1"), f"nslot {nslot} / NE {NE} / wlay {wlay}")
    kernel_assert(ablate in (None, "front", "pe", "pe_noloop"), f"s8 ablate {ablate}")

    fp8, bf16, f32, i32, u32, u8 = nl.float8_e4m3, nl.bfloat16, nl.float32, nl.int32, nl.uint32, nl.uint8
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, pe = nisa.engine.vector, nisa.engine.tensor
    do_experts = ablate != "front"
    stream = ablate not in ("front", "pe", "pe_noloop")

    # Outputs + exact 3 shared_hbm scratch buffers (len(core0_only) == 3, identical on both cores)
    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=i32, buffer=nl.shared_hbm)
    xq_h = nl.ndarray((T + 1, H), dtype=fp8, buffer=nl.shared_hbm)
    affd = nl.ndarray((RL + 1, EW), dtype=f32, buffer=nl.shared_hbm)
    y_exch = nl.ndarray((nprog * T, H), dtype=bf16, buffer=nl.shared_hbm)

    # Private HBM scratch: per-expert padded token lists, overflow worklist + LUTs, and Phase-A cross-quadrant pack
    tok_e = nl.ndarray((NE * LW_PAD + PMAX, 1), dtype=i32, buffer=nl.private_hbm)
    wlst_h = nl.ndarray((W_MAX + 1, 1), dtype=i32, buffer=nl.private_hbm)
    lut_eid_h = nl.ndarray((W_MAX + 1, 1), dtype=i32, buffer=nl.private_hbm)
    lut_j_h = nl.ndarray((W_MAX + 1, 1), dtype=f32, buffer=nl.private_hbm)
    lut_off_h = nl.ndarray((W_MAX + 1, 1), dtype=i32, buffer=nl.private_hbm)
    if do_experts:
        ebuf = nl.ndarray((NA_PAD, H), dtype=bf16, buffer=nl.private_hbm)
        etk = nl.ndarray((NA_PAD, 1), dtype=i32, buffer=nl.private_hbm)

    # ---- Phase 0 (fe_opt): issue HWDGE static weights/scales/sinks FIRST so 2.93 MB HWDGE overlaps SWDGE xr fill
    if fidx is not None:
        fsb = nl.ndarray((PMAX, NRT), dtype=i32, buffer=nl.sbuf)
        fsf = nl.ndarray((PMAX, NRT), dtype=f32, buffer=nl.sbuf)
        fcl = nl.ndarray((PMAX, NRT), dtype=i32, buffer=nl.sbuf)
        fneg = nl.ndarray((PMAX, NRT), dtype=u8, buffer=nl.sbuf)
    xr = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)
    gT = nl.ndarray((PMAX, KH, E), dtype=bf16, buffer=nl.sbuf)
    for h2 in range(2):
        nisa.dma_copy(dst=gT[:, h2 * KH2:(h2 + 1) * KH2, :],
                      src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, KH2], [1, E]], offset=h2 * KH2 * PMAX * E),
                      dge_mode=hw, engine=sync if h2 == 0 else actq)
    cg_all = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
    cd_all = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cg_all, src=c_gu.ap(pattern=[[0, PMAX], [nprog * C2, NE], [1, C2]], offset=p * C2),
                  dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=cd_all, src=c_dn.ap(pattern=[[0, PMAX], [nprog * KH, NE], [1, KH]], offset=p * KH),
                  dge_mode=hw, engine=actq)
    if sh is not None:
        sh_gt, sh_dn = sh
        IS = sh_dn.shape[0]
        SW = 2 * IS + 1
        kernel_assert(tuple(sh_gt.shape) == (H, SW) and tuple(sh_dn.shape) == (IS, H) and IS <= PMAX
                      and SW <= PSUM_FMAX, f"shared slice shapes {tuple(sh_gt.shape)} / {tuple(sh_dn.shape)}")
        shg = nl.ndarray((PMAX, KH, SW), dtype=bf16, buffer=nl.sbuf)
        shd = nl.ndarray((IS, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=shg, src=sh_gt.ap(pattern=[[SW, PMAX], [PMAX * SW, KH], [1, SW]], offset=0),
                      dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=shd, src=sh_dn[0:IS, 0:H], dge_mode=hw, engine=actq)

    e0b = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0b, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0b, engine=vec)
    iota_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    for q in range(nprog):
        nisa.iota(dst=iota_e[:, q * NE:(q + 1) * NE], pattern=[[nprog, NE]], offset=q)
    z8 = nl.ndarray((1, H), dtype=fp8, buffer=nl.sbuf)
    nisa.memset(dst=z8, value=0.0)
    nisa.dma_copy(dst=xq_h[T:T + 1, 0:H], src=z8, dge_mode=hw, engine=actq)
    za = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=za, value=0.0)
    nisa.dma_copy(dst=affd[T:RL + 1, 0:EW], src=za[0:RL + 1 - T, :], dge_mode=hw, engine=sync)

    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        if fidx is None:
            for h2 in range(2):
                nisa.dma_copy(dst=xr[0:n, m, h2 * (H // 2):(h2 + 1) * (H // 2)],
                              src=x[r0:r0 + n, h2 * (H // 2):(h2 + 1) * (H // 2)], dge_mode=hw,
                              engine=sync if h2 == 0 else actq)
            continue
        nisa.dma_copy(dst=fsb[0:n, m:m + 1], src=fidx[r0:r0 + n, 0:1], dge_mode=hw, engine=sync)
        nisa.tensor_copy(dst=fsf[0:n, m:m + 1], src=fsb[0:n, m:m + 1], engine=vec)
        nisa.tensor_scalar(dst=fneg[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.less, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=fsf[0:n, m:m + 1], data=fsf[0:n, m:m + 1], op0=nl.maximum, operand0=0.0,
                           op1=nl.minimum, operand1=float(Tx - 1), engine=vec)
        nisa.tensor_copy(dst=fcl[0:n, m:m + 1], src=fsf[0:n, m:m + 1], engine=vec)
        for h2 in range(2):
            nisa.dma_copy(dst=xr[0:n, m, h2 * (H // 2):(h2 + 1) * (H // 2)],
                          src=x.ap(pattern=[[H, n], [1, H // 2]], offset=h2 * (H // 2),
                                   vector_offset=fcl[0:n, m:m + 1], indirect_dim=0))
        nisa.tensor_copy_predicated(dst=xr[0:n, m, :], src=0.0, predicate=fneg[0:n, m:m + 1].broadcast(1, H))

    if not do_experts:
        w_touch = nl.ndarray((1, 16), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=w_touch, src=wg[0:1, 0:16])
        nisa.dma_copy(dst=w_touch, src=wd[0:1, 0:16])

    # ---- Phase 1: exact router, per-row E4M3 quantize, shared slice (bitwise s5/s7 ids & quant!)
    affA = nl.ndarray((PMAX, NRT, EW), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=affA, value=0.0)
    x8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    w10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    id10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    lid = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    tmp_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    idi = nl.ndarray((PMAX, TOP_K), dtype=i32, buffer=nl.sbuf)
    sca = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
    ab = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
    xT = nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf)
    lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
    v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
    v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    if sh is not None:
        shy = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)
        sgu = nl.ndarray((PMAX, 2 * IS), dtype=bf16, buffer=nl.sbuf)
        ssl = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
        shh = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
        sgt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        shT = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.sbuf)
        sdn = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        nisa.tensor_scalar_reduce(dst=ab[0:n, :], data=xr[0:n, m, :], op0=nl.abs, operand0=0.0,
                                  reduce_op=nl.maximum, reduce_res=sca[0:n, 0:1])
        token_scales(sca[0:n, 1:2], sca[0:n, 2:3], sca[0:n, 0:1], sca[0:n, 3:4])
        nisa.tensor_scalar(dst=x8[0:n, :], data=xr[0:n, m, :], op0=nl.multiply, operand0=sca[0:n, 2:3], engine=vec)
        nisa.dma_copy(dst=xq_h[r0:r0 + n, 0:H], src=x8[0:n, :], dge_mode=hw, engine=actq)
        nisa.tensor_copy(dst=affA[0:n, m, EL:EW], src=sca[0:n, 1:2], engine=vec)
        for k0 in range(0, KH, TRG):
            g = min(TRG, KH - k0)
            pt = nl.ndarray((PMAX, TRG, PMAX), dtype=bf16, buffer=nl.psum)
            for jj in range(g):
                nisa.nc_transpose(dst=pt[:, jj, 0:n], data=xr[0:n, m, (k0 + jj) * PMAX:(k0 + jj + 1) * PMAX],
                                  engine=pe)
            nisa.tensor_copy(dst=xT[:, k0:k0 + g, 0:n], src=pt[:, 0:g, 0:n], engine=vec)
        plg = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
        for k in range(KH):
            nisa.nc_matmul(dst=plg[0:n, 0:E], stationary=xT[:, k, 0:n], moving=gT[:, k, :], accumulate=k > 0)
        nisa.tensor_copy(dst=lg[0:n, :], src=plg[0:n, 0:E], engine=vec)
        nisa.max8(dst=v8[0][0:n, :], src=lg[0:n, :])
        nisa.nc_match_replace8(dst=lg2[0:n, :], data=lg[0:n, :], vals=v8[0][0:n, :], imm=-3.0e38, dst_idx=i8[0][0:n, :])
        nisa.max8(dst=v8[1][0:n, :], src=lg2[0:n, :])
        nisa.nc_match_replace8(dst=lg[0:n, :], data=lg2[0:n, :], vals=v8[1][0:n, :], imm=-3.0e38, dst_idx=i8[1][0:n, :])
        nisa.tensor_copy(dst=v10[0:n, 0:8], src=v8[0][0:n, :], engine=vec)
        nisa.tensor_copy(dst=v10[0:n, 8:TOP_K], src=v8[1][0:n, 0:TOP_K - 8], engine=vec)
        nisa.tensor_copy(dst=id10[0:n, 0:8], src=i8[0][0:n, :], engine=vec)
        nisa.tensor_copy(dst=id10[0:n, 8:TOP_K], src=i8[1][0:n, 0:TOP_K - 8], engine=vec)
        nisa.tensor_scalar(dst=sm[0:n, 0:1], data=v8[0][0:n, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.activation(dst=ex[0:n, :], op=nl.exp, data=v10[0:n, :], bias=sm[0:n, 0:1])
        nisa.tensor_reduce(dst=sm[0:n, 1:2], op=nl.add, data=ex[0:n, :], axis=1)
        nisa.reciprocal(dst=sm[0:n, 2:3], data=sm[0:n, 1:2])
        nisa.tensor_scalar(dst=w10[0:n, :], data=ex[0:n, :], op0=nl.multiply, operand0=sm[0:n, 2:3], engine=vec)
        if sh is not None:
            psh = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for k in range(KH):
                nisa.nc_matmul(dst=psh[0:n, 0:SW], stationary=xT[:, k, 0:n], moving=shg[:, k, :], accumulate=k > 0)
            nisa.tensor_copy(dst=sgu[0:n, :], src=psh[0:n, 0:2 * IS], engine=vec)
            nisa.activation(dst=ssl[0:n, :], op=nl.silu, data=sgu[0:n, 0:IS])
            nisa.tensor_tensor(dst=shh[0:n, :], data1=ssl[0:n, :], data2=sgu[0:n, IS:2 * IS], op=nl.multiply,
                               engine=vec)
            nisa.activation(dst=sgt[0:n, :], op=nl.sigmoid, data=psh[0:n, 2 * IS:SW])
            pst = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pst[:, 0:n], data=shh[0:n, :], engine=pe)
            nisa.tensor_copy(dst=shT[:, 0:n], src=pst[:, 0:n], engine=vec)
            for c0, cw in _chunks(H):
                psd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=psd[0:n, 0:cw], stationary=shT[:, 0:n], moving=shd[:, c0:c0 + cw])
                nisa.tensor_copy(dst=sdn[0:n, c0:c0 + cw], src=psd[0:n, 0:cw], engine=vec)
            nisa.tensor_scalar(dst=shy[0:n, m, :], data=sdn[0:n, :], op0=nl.multiply, operand0=sgt[0:n, 0:1],
                               engine=vec)
        nisa.tensor_scalar(dst=lid[0:n, :], data=id10[0:n, :], op0=nl.subtract, operand0=e0f[0:n, :], engine=vec)
        for j in range(TOP_K):
            nisa.tensor_scalar(dst=affA[0:n, m, 0:EL] if j == 0 else tmp_e[0:n, :], data=iota_e[0:n, :],
                               op0=nl.equal, operand0=lid[0:n, j:j + 1], op1=nl.multiply, operand1=w10[0:n, j:j + 1],
                               engine=vec)
            if j:
                nisa.tensor_tensor(dst=affA[0:n, m, 0:EL], data1=affA[0:n, m, 0:EL], data2=tmp_e[0:n, :],
                                   op=nl.add, engine=vec)
        nisa.tensor_copy(dst=idi[0:n, :], src=id10[0:n, :], engine=vec)
        nisa.dma_copy(dst=ids_out[r0:r0 + n, 0:TOP_K], src=idi[0:n, :], dge_mode=hw, engine=actq)
        nisa.dma_copy(dst=affd[r0:r0 + n, 0:EW], src=affA[0:n, m, :], dge_mode=hw, engine=sync)
    if nprog > 1:
        nisa.core_barrier(data=affd, cores=(0, 1))
        nisa.core_barrier(data=xq_h, cores=(0, 1))

    # ---- Phase 2: 8-expert parallel nonzero_with_count (all NE GpSimd cores!) + shared LNC2 novf + compact worklist
    affl = nl.ndarray((PMAX, NT, EW), dtype=f32, buffer=nl.sbuf)
    for c in range(NT):
        nisa.dma_copy(dst=affl[:, c, :], src=affd[c * PMAX:(c + 1) * PMAX, 0:EW], dge_mode=hw,
                      engine=sync if c % 2 == 0 else actq)

    gu_sb = ([nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(eff_nslot)]
             if do_experts else [])
    dn_sb = ([nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(eff_nslot)]
             if do_experts else [])

    def load(j, s):
        e = nprog * j + p
        for h2 in range(2):
            if wlay == "v2":
                src = wg.ap(pattern=[[KH * 2 * I, PMAX], [2 * I, KH2], [1, 2 * I]],
                            offset=e * PMAX * KH * 2 * I + h2 * KH2 * 2 * I)
            else:
                src = wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]],
                            offset=e * H * 2 * I + h2 * KH2 * PMAX * 2 * I)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :], src=src, dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
        for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
            if nk:
                if wlay == "v2":
                    src = wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]], offset=e * PMAX * KD * H + k0 * H)
                else:
                    src = wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]], offset=e * I * H + k0 * PMAX * H)
                nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :], src=src, dge_mode=hw, engine=q)

    def load_hot(s, eid):
        for h2 in range(2):
            if wlay == "v2":
                src = wg.ap(pattern=[[KH * 2 * I, PMAX], [2 * I, KH2], [1, 2 * I]], offset=h2 * KH2 * 2 * I,
                            scalar_offset=eid, indirect_dim=0)
            else:
                src = wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]], offset=h2 * KH2 * PMAX * 2 * I,
                            scalar_offset=eid, indirect_dim=0)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :], src=src, dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
        for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
            if nk:
                if wlay == "v2":
                    src = wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]], offset=k0 * H, scalar_offset=eid,
                                indirect_dim=0)
                else:
                    src = wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]], offset=k0 * PMAX * H, scalar_offset=eid,
                                indirect_dim=0)
                nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :], src=src, dge_mode=hw, engine=q)

    # Preload ONLY slot 0 behind Phase 2 (~5.5 us DMA fits inside ~7-9 us Phase 2 without FIFO-blocking tok_e/tk!)
    if do_experts:
        load(0, 0)

    memE = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=memE, data=affl[:, :, 0:EL], op0=nl.greater, operand0=0.0, engine=vec)
    memEb = nl.ndarray((PMAX, NT, EL), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=memEb, src=memE, engine=vec)

    # Shared per-expert token counts ce [1, EL] (identical on both cores -> B08 lockstep novf!)
    ones_b = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    pce = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
    for c in range(NT):
        nisa.nc_matmul(dst=pce[0:1, 0:EL], stationary=ones_b, moving=memEb[:, c, :], accumulate=c > 0)
    ce = nl.ndarray((1, EL), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ce, src=pce[0:1, 0:EL], engine=vec)

    # All NE experts of core p placed at partitions 16*j -> 1 parallel 512-col nonzero_with_count across all NE GpSimds!
    st_e = nl.ndarray((PMAX, NE16), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=st_e, value=0.0)
    pm_e = nl.ndarray((NE16, RL), dtype=bf16, buffer=nl.psum)
    for c in range(NT):
        n = rows_of[c]
        for j in range(NE):
            nisa.tensor_copy(dst=st_e[0:n, 16 * j:16 * j + 1],
                             src=memEb[0:n, c, p * NE + j:p * NE + j + 1], engine=vec)
        nisa.nc_transpose(dst=pm_e[:, c * PMAX:c * PMAX + n], data=st_e[0:n, :], engine=pe)
    mT_e = nl.ndarray((NE16, RLP), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mT_e, value=0.0)
    nisa.tensor_copy(dst=mT_e[:, 0:T], src=pm_e[:, 0:T], engine=vec)
    lst_e = nl.ndarray((NE16, LW_E), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=lst_e, value=PADT)
    nisa.nonzero_with_count(dst=lst_e, src=mT_e, index_offset=0, padding_val=PADT)

    # Pad each expert's token list from RLP -> LW_PAD with PADT and stream to private_hbm tok_e (all on sync queue!)
    lst_pad = nl.ndarray((NE16, LW_PAD), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=lst_pad, value=PADT)
    nisa.tensor_copy(dst=lst_pad[:, 0:RLP], src=lst_e[:, 0:RLP], engine=vec)
    for j in range(NE):
        nisa.dma_copy(dst=tok_e.ap(pattern=[[LW_PAD, 1], [1, LW_PAD]], offset=j * LW_PAD),
                      src=lst_pad[16 * j:16 * j + 1, 0:LW_PAD], dge_mode=hw, engine=sync)
    pad_row = nl.ndarray((1, PMAX), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=pad_row, value=PADT)
    nisa.dma_copy(dst=tok_e.ap(pattern=[[PMAX, 1], [1, PMAX]], offset=NE * LW_PAD),
                  src=pad_row, dge_mode=hw, engine=sync)

    # Shared LNC2 overflow chunk count novf = max_q sum_{j,ci} (ce[q,j] > M0 + 128*ci) + core p's compact worklist
    ovf_thr = nl.ndarray((1, MAX_C), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ovf_thr, pattern=[[PMAX, MAX_C]], offset=M0)
    act_p0 = nl.ndarray((1, nprog * W_MAX), dtype=f32, buffer=nl.sbuf)
    for q in range(nprog):
        for j in range(NE):
            nisa.tensor_scalar(dst=act_p0[0:1, (q * NE + j) * MAX_C:(q * NE + j + 1) * MAX_C],
                               data=ovf_thr, op0=nl.less, operand0=ce[0:1, q * NE + j:q * NE + j + 1], engine=vec)
    novf_q = nl.ndarray((1, nprog), dtype=f32, buffer=nl.sbuf)
    for q in range(nprog):
        nisa.tensor_reduce(dst=novf_q[0:1, q:q + 1], op=nl.add, data=act_p0[0:1, q * W_MAX:(q + 1) * W_MAX], axis=1)
    novf_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=novf_f, op=nl.maximum, data=novf_q, axis=1)
    novf = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=novf, src=novf_f, engine=vec)

    # Core p's active overflow chunk indices (0..W_MAX-1, padded with dummy sink W_MAX) via 16-part nonzero_with_count
    act_me = nl.ndarray((16, W_MAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=act_me, value=0.0)
    nisa.tensor_copy(dst=act_me[0:1, :], src=act_p0[0:1, p * W_MAX:(p + 1) * W_MAX], engine=vec)
    wlst_sb = nl.ndarray((16, W_MAX + 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=wlst_sb, value=W_MAX)
    nisa.nonzero_with_count(dst=wlst_sb, src=act_me, index_offset=0, padding_val=W_MAX)
    nisa.dma_copy(dst=wlst_h.ap(pattern=[[W_MAX + 1, 1], [1, W_MAX + 1]], offset=0),
                  src=wlst_sb[0:1, 0:W_MAX + 1], dge_mode=hw, engine=sync)

    # Tiny (W_MAX + 1) private_hbm LUTs mapping work-item w -> (eid, j, tok_e_offset); w == W_MAX -> safe sink!
    lut_eid_f = nl.ndarray((1, W_MAX + 1), dtype=f32, buffer=nl.sbuf)
    lut_j_f = nl.ndarray((1, W_MAX + 1), dtype=f32, buffer=nl.sbuf)
    lut_off_f = nl.ndarray((1, W_MAX + 1), dtype=f32, buffer=nl.sbuf)
    for j in range(NE):
        sl_w = slice(j * MAX_C, (j + 1) * MAX_C)
        nisa.memset(dst=lut_eid_f[0:1, sl_w], value=float(nprog * j))
        nisa.memset(dst=lut_j_f[0:1, sl_w], value=float(j))
        nisa.iota(dst=lut_off_f[0:1, sl_w], pattern=[[PMAX, MAX_C]], offset=j * LW_PAD + M0)
    nisa.tensor_scalar(dst=lut_eid_f[0:1, 0:W_MAX], data=lut_eid_f[0:1, 0:W_MAX], op0=nl.add,
                       operand0=iota_e[0:1, p * NE:p * NE + 1], engine=vec)
    nisa.tensor_copy(dst=lut_eid_f[0:1, W_MAX:W_MAX + 1], src=iota_e[0:1, p * NE:p * NE + 1], engine=vec)
    nisa.memset(dst=lut_j_f[0:1, W_MAX:W_MAX + 1], value=0.0)
    nisa.memset(dst=lut_off_f[0:1, W_MAX:W_MAX + 1], value=float(NE * LW_PAD))
    lut_eid_i = nl.ndarray((1, W_MAX + 1), dtype=i32, buffer=nl.sbuf)
    lut_off_i = nl.ndarray((1, W_MAX + 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lut_eid_i, src=lut_eid_f, engine=vec)
    nisa.tensor_copy(dst=lut_off_i, src=lut_off_f, engine=vec)
    nisa.dma_copy(dst=lut_eid_h.ap(pattern=[[W_MAX + 1, 1], [1, W_MAX + 1]], offset=0),
                  src=lut_eid_i, dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=lut_j_h.ap(pattern=[[W_MAX + 1, 1], [1, W_MAX + 1]], offset=0),
                  src=lut_j_f, dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=lut_off_h.ap(pattern=[[W_MAX + 1, 1], [1, W_MAX + 1]], offset=0),
                  src=lut_off_i, dge_mode=hw, engine=sync)

    # Output accumulator tiles for this core's T tokens (hoisted outside Phase B loop for NCC_IGCA040!)
    y_acc = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(NT)]
    gu_ch = _chunks(2 * I)
    dn_ch = _chunks(H)

    if not do_experts:
        # ablate="front": keep Phase-2 tok_e + wlst_h + novf alive against DCE, zero y_acc, run Step-4 y_exch!
        t_keep = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        t_keep2 = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_keep, src=tok_e[0:1, 0:1], dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=t_keep2, src=wlst_h[0:1, 0:1], dge_mode=hw, engine=sync)
        nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=t_keep2, op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=t_keep, data1=t_keep, data2=novf, op=nl.add, engine=vec)
        nisa.dma_copy(dst=ids_out[p:p + 1, 0:1], src=t_keep, dge_mode=hw, engine=sync)
        for c in range(NT):
            nisa.memset(dst=y_acc[c], value=0.0)
    else:
        # ---- Step 3 Phase A: straight-line 0-loop unrolled j = 0..NE-1 on M0 tokens/expert + FP32 PSUM Matmul-Combine!
        # Read all NE tiny M0-row token vectors up front (1 KB total on sync!) & mirror into contiguous etk, THEN queue
        # slot 1+ weights so SWDGE gathers inside Phase A never wait behind HWDGE weight traffic!
        tk_a = [nl.ndarray((M0, 1), dtype=i32, buffer=nl.sbuf) for _ in range(NE)]
        for j in range(NE):
            nisa.dma_copy(dst=tk_a[j], src=tok_e.ap(pattern=[[1, M0], [1, 1]], offset=j * LW_PAD),
                          dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=etk[j * M0:(j + 1) * M0, 0:1], src=tk_a[j], dge_mode=hw, engine=sync)
        if NA < NA_PAD:
            pad_n = NA_PAD - NA
            z_eb = nl.ndarray((pad_n, H), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=z_eb, value=0.0)
            nisa.dma_copy(dst=ebuf[NA:NA_PAD, 0:H], src=z_eb, dge_mode=hw,
                          engine=sync if ((N_GRP - 1) % 2 == 0) else actq)
            p_et = nl.ndarray((pad_n, 1), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=p_et, value=PADT)
            nisa.dma_copy(dst=etk[NA:NA_PAD, 0:1], src=p_et, dge_mode=hw, engine=sync)
        for s in range(1, eff_nslot):
            load(s, s)

        xr8_a = [nl.ndarray((M0, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
        afr_a = [nl.ndarray((M0, EW), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        yo_a = [nl.ndarray((M0, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        xq_a = nl.ndarray((PMAX, KH, M0), dtype=fp8, buffer=nl.sbuf)
        cgA_a = nl.ndarray((M0, C2), dtype=f32, buffer=nl.sbuf)
        scd_a = nl.ndarray((M0, KH), dtype=f32, buffer=nl.sbuf)
        hg_a = nl.ndarray((M0, I), dtype=f32, buffer=nl.sbuf)
        hq_a = nl.ndarray((M0, I), dtype=bf16, buffer=nl.sbuf)
        hT_a = nl.ndarray((PMAX, KD, M0), dtype=bf16, buffer=nl.sbuf)
        XTG_a = min(KH, 2048 // (2 * M0))
        WT_a = 2 * XTG_a * M0

        def gather_a(j_idx, io_slot):
            nisa.dma_copy(dst=xr8_a[io_slot][:, 0:H],
                          src=xq_h.ap(pattern=[[H, M0], [1, H]], offset=0, vector_offset=tk_a[j_idx], indirect_dim=0))
            nisa.dma_copy(dst=afr_a[io_slot][:, 0:EW],
                          src=affd.ap(pattern=[[EW, M0], [1, EW]], offset=0, vector_offset=tk_a[j_idx], indirect_dim=0))

        gather_a(0, 0)
        for j in range(NE):
            io = j % 2
            s = j % eff_nslot
            if j + 1 < NE:
                gather_a(j + 1, (j + 1) % 2)
            # Step-2 FP8 transpose of M0 x H -> (128, KH, M0) (all 20 K-tiles fit in 1 PSUM bank!)
            for q0 in range(0, KH, XTG_a):
                pt_a = nl.ndarray((PMAX, WT_a), dtype=fp8, buffer=nl.psum)
                g = min(XTG_a, KH - q0)
                for jj in range(g):
                    nisa.nc_transpose(dst=pt_a.ap(pattern=[[WT_a, PMAX], [2, M0]], offset=2 * jj * M0),
                                      data=xr8_a[io][:, (q0 + jj) * PMAX:(q0 + jj + 1) * PMAX], engine=pe)
                src_pt = pt_a.ap(pattern=[[WT_a, PMAX], [2 * M0, g], [2, M0]], offset=0)
                if (q0 // XTG_a) % 2 == 0:
                    nisa.tensor_copy(dst=xq_a[:, q0:q0 + g, :], src=src_pt, engine=vec)
                else:
                    nisa.activation(dst=xq_a[:, q0:q0 + g, :], op=nl.copy, data=src_pt)
            nisa.tensor_scalar(dst=cgA_a, data=cg_all[0:M0, j, :], op0=nl.multiply,
                               operand0=afr_a[io][:, EL:EW], engine=vec)
            nisa.tensor_scalar(dst=scd_a, data=cd_all[0:M0, j, :], op0=nl.multiply,
                               operand0=afr_a[io][:, p * NE + j:p * NE + j + 1], engine=vec)
            # Gate + Up (double_row FP8 x FP8, 16B/32B aligned M0)
            ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
            for k2 in range(KH2):
                for q, (n0, nq) in enumerate(gu_ch):
                    nisa.nc_matmul(dst=ps_gu[q][0:M0, 0:nq], stationary=xq_a[:, 2 * k2:2 * k2 + 2, :],
                                   moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)
            for b in range(KD):
                cgate, cup = b * PMAX, I + b * PMAX
                pg = ps_gu[cgate // PSUM_FMAX][0:M0, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
                pu = ps_gu[cup // PSUM_FMAX][0:M0, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
                blk = slice(b * PMAX, (b + 1) * PMAX)
                nisa.activation(dst=hg_a[:, blk], op=nl.silu, data=pg, scale=cgA_a[:, b:b + 1])
                nisa.scalar_tensor_tensor(dst=hq_a[:, blk], data=pu, op0=nl.multiply,
                                          operand0=cgA_a[:, KD + b:KD + b + 1], op1=nl.multiply, operand1=hg_a[:, blk])
            ps_h = nl.ndarray((PMAX, KD * M0), dtype=bf16, buffer=nl.psum)
            for it in range(KD):
                nisa.nc_transpose(dst=ps_h[:, it * M0:(it + 1) * M0],
                                  data=hq_a[:, it * PMAX:(it + 1) * PMAX], engine=pe)
            nisa.activation(dst=hT_a, op=nl.copy, data=ps_h.reshape((PMAX, KD, M0)))
            for q, (n0, nq) in enumerate(dn_ch):
                pd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for it in range(KD):
                    nisa.nc_matmul(dst=pd[0:M0, 0:nq], stationary=hT_a[:, it, :],
                                   moving=dn_sb[s][:, it, n0:n0 + nq], accumulate=it > 0)
                for b in range(nq // PMAX):
                    hb = n0 // PMAX + b
                    nisa.tensor_scalar(dst=yo_a[io][:, hb * PMAX:(hb + 1) * PMAX],
                                       data=pd[0:M0, b * PMAX:(b + 1) * PMAX],
                                       op0=nl.multiply, operand0=scd_a[:, hb:hb + 1], engine=vec)
            # Write yo_a to ebuf on the SAME queue that reads group g_j, BEFORE queuing next expert's weight DMA!
            g_j = (j * M0) // PMAX
            nisa.dma_copy(dst=ebuf[j * M0:(j + 1) * M0, 0:H], src=yo_a[io], dge_mode=hw,
                          engine=sync if g_j % 2 == 0 else actq)
            if j + eff_nslot < NE and stream:
                load(j + eff_nslot, s)

        # ---- Phase A Exact FP32 PSUM Matmul-Combine: y_acc[c] = sum_{g=0..N_GRP-1} P_{c,g}^T @ y_all[g]
        y_all = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(N_GRP)]
        all_tk = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(N_GRP)]
        all_tk_f = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(N_GRP)]
        for g_ in range(N_GRP):
            nisa.dma_copy(dst=y_all[g_], src=ebuf[g_ * PMAX:(g_ + 1) * PMAX, 0:H], dge_mode=hw,
                          engine=sync if g_ % 2 == 0 else actq)
            nisa.dma_copy(dst=all_tk[g_], src=etk[g_ * PMAX:(g_ + 1) * PMAX, 0:1], dge_mode=hw, engine=sync)
            nisa.tensor_copy(dst=all_tk_f[g_], src=all_tk[g_], engine=vec)

        iota_r = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=iota_r, pattern=[[1, PMAX]], offset=0)
        diff_c = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        p_mat = [nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(N_GRP)]
        for c in range(NT):
            n = rows_of[c]
            for g_ in range(N_GRP):
                nisa.tensor_scalar(dst=diff_c, data=all_tk_f[g_], op0=nl.subtract, operand0=float(c * PMAX),
                                   engine=vec)
                nisa.tensor_scalar(dst=p_mat[g_], data=iota_r, op0=nl.equal, operand0=diff_c, engine=vec)
            for c0, cw in dn_ch:
                py = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                for g_ in range(N_GRP):
                    nisa.nc_matmul(dst=py[0:n, 0:cw], stationary=p_mat[g_][:, 0:n],
                                   moving=y_all[g_][:, c0:c0 + cw], accumulate=g_ > 0)
                nisa.tensor_copy(dst=y_acc[c][0:n, c0:c0 + cw], src=py[0:n, 0:cw], engine=vec)

        # ---- Step 3 Phase B: 1 single overflow scf.for loop (0 trips on typical T=512 at M0=32, B08 identical trips!)
        if T > M0 and ablate != "pe_noloop":
            wpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.memset(dst=wpos, value=0)
            ws_idx = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            eid_o = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            off_o = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            j_op = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            tk_o = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
            tk_of = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            xr8_o = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
            afr_o = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
            xq_o = nl.ndarray((PMAX, KH, PMAX), dtype=fp8, buffer=nl.sbuf)
            kf_o = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
            nisa.iota(dst=kf_o, pattern=[[1, NE]], offset=0)
            oh_o = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
            a8_o = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
            aff_o = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            pg8_o = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
            pd8_o = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
            cg_o = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
            cd_o = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
            cgA_o = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
            scd_o = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
            hg_o = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
            hq_o = nl.ndarray((PMAX, I), dtype=bf16, buffer=nl.sbuf)
            hT_o = nl.ndarray((PMAX, KD, PMAX), dtype=bf16, buffer=nl.sbuf)
            yo_o = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
            y_tmp = nl.ndarray((PMAX, PSUM_FMAX), dtype=bf16, buffer=nl.sbuf)
            p_ovf = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
            XTG_o = min(KH, 2048 // (2 * PMAX))
            WT_o = 2 * XTG_o * PMAX

            def body_ovf(_):
                nisa.dma_copy(dst=ws_idx, src=wlst_h.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                        scalar_offset=wpos, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                nisa.tensor_scalar(dst=wpos, data=wpos, op0=nl.add, operand0=1, engine=vec)
                nisa.dma_copy(dst=eid_o, src=lut_eid_h.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                          scalar_offset=ws_idx, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=off_o, src=lut_off_h.ap(pattern=[[1, 1], [1, 1]], offset=0,
                                                          scalar_offset=ws_idx, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=j_op, src=lut_j_h.ap(pattern=[[0, PMAX], [1, 1]], offset=0,
                                                       scalar_offset=ws_idx, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                # Queue tk_o BEFORE load_hot so xr8_o/afr_o SWDGE gathers & xq_o transposes overlap weight DMA!
                nisa.dma_copy(dst=tk_o, src=tok_e.ap(pattern=[[1, PMAX], [1, 1]], offset=0,
                                                     scalar_offset=off_o, indirect_dim=0),
                              dge_mode=hw, engine=sync)
                if stream:
                    load_hot(0, eid_o)
                nisa.dma_copy(dst=xr8_o[:, 0:H],
                              src=xq_h.ap(pattern=[[H, PMAX], [1, H]], offset=0, vector_offset=tk_o, indirect_dim=0))
                nisa.dma_copy(dst=afr_o[:, 0:EW],
                              src=affd.ap(pattern=[[EW, PMAX], [1, EW]], offset=0, vector_offset=tk_o, indirect_dim=0))
                nisa.tensor_scalar(dst=oh_o, data=kf_o, op0=nl.equal, operand0=j_op, engine=vec)
                nisa.tensor_tensor(dst=pg8_o, data1=cg_all, data2=oh_o.expand_dim(2).broadcast(2, C2),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=cg_o, op=nl.add, data=pg8_o.permute((0, 2, 1)), axis=2)
                nisa.tensor_tensor(dst=pd8_o, data1=cd_all, data2=oh_o.expand_dim(2).broadcast(2, KH),
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=cd_o, op=nl.add, data=pd8_o.permute((0, 2, 1)), axis=2)
                for q0 in range(0, KH, XTG_o):
                    pt_o = nl.ndarray((PMAX, WT_o), dtype=fp8, buffer=nl.psum)
                    g = min(XTG_o, KH - q0)
                    for jj in range(g):
                        nisa.nc_transpose(dst=pt_o.ap(pattern=[[WT_o, PMAX], [2, PMAX]], offset=2 * jj * PMAX),
                                          data=xr8_o[:, (q0 + jj) * PMAX:(q0 + jj + 1) * PMAX], engine=pe)
                    src_po = pt_o.ap(pattern=[[WT_o, PMAX], [2 * PMAX, g], [2, PMAX]], offset=0)
                    if (q0 // XTG_o) % 2 == 0:
                        nisa.tensor_copy(dst=xq_o[:, q0:q0 + g, :], src=src_po, engine=vec)
                    else:
                        nisa.activation(dst=xq_o[:, q0:q0 + g, :], op=nl.copy, data=src_po)
                nisa.tensor_tensor(dst=a8_o, data1=afr_o[:, p * NE:(p + 1) * NE], data2=oh_o,
                                   op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=aff_o, op=nl.add, data=a8_o, axis=1)
                nisa.tensor_scalar(dst=cgA_o, data=cg_o, op0=nl.multiply, operand0=afr_o[:, EL:EW], engine=vec)
                nisa.tensor_scalar(dst=scd_o, data=cd_o, op0=nl.multiply, operand0=aff_o, engine=vec)
                ps_gu_o = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
                for k2 in range(KH2):
                    for q, (n0, nq) in enumerate(gu_ch):
                        nisa.nc_matmul(dst=ps_gu_o[q][:, 0:nq], stationary=xq_o[:, 2 * k2:2 * k2 + 2, :],
                                       moving=gu_sb[0][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0,
                                       perf_mode=DR)
                for b in range(KD):
                    cgate, cup = b * PMAX, I + b * PMAX
                    pg = ps_gu_o[cgate // PSUM_FMAX][:, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
                    pu = ps_gu_o[cup // PSUM_FMAX][:, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
                    blk = slice(b * PMAX, (b + 1) * PMAX)
                    nisa.activation(dst=hg_o[:, blk], op=nl.silu, data=pg, scale=cgA_o[:, b:b + 1])
                    nisa.scalar_tensor_tensor(dst=hq_o[:, blk], data=pu, op0=nl.multiply,
                                              operand0=cgA_o[:, KD + b:KD + b + 1], op1=nl.multiply,
                                              operand1=hg_o[:, blk])
                ps_ho = nl.ndarray((PMAX, KD * PMAX), dtype=bf16, buffer=nl.psum)
                for it in range(KD):
                    nisa.nc_transpose(dst=ps_ho[:, it * PMAX:(it + 1) * PMAX],
                                      data=hq_o[:, it * PMAX:(it + 1) * PMAX], engine=pe)
                nisa.activation(dst=hT_o, op=nl.copy, data=ps_ho.reshape((PMAX, KD, PMAX)))
                for q, (n0, nq) in enumerate(dn_ch):
                    pd_o = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                    for it in range(KD):
                        nisa.nc_matmul(dst=pd_o[:, 0:nq], stationary=hT_o[:, it, :],
                                       moving=dn_sb[0][:, it, n0:n0 + nq], accumulate=it > 0)
                    for b in range(nq // PMAX):
                        hb = n0 // PMAX + b
                        nisa.tensor_scalar(dst=yo_o[:, hb * PMAX:(hb + 1) * PMAX],
                                           data=pd_o[:, b * PMAX:(b + 1) * PMAX],
                                           op0=nl.multiply, operand0=scd_o[:, hb:hb + 1], engine=vec)
                nisa.tensor_copy(dst=tk_of, src=tk_o, engine=vec)
                for c in range(NT):
                    n = rows_of[c]
                    nisa.tensor_scalar(dst=diff_c, data=tk_of, op0=nl.subtract, operand0=float(c * PMAX), engine=vec)
                    nisa.tensor_scalar(dst=p_ovf, data=iota_r, op0=nl.equal, operand0=diff_c, engine=vec)
                    for c0, cw in dn_ch:
                        py_o = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
                        nisa.nc_matmul(dst=py_o[0:n, 0:cw], stationary=p_ovf[:, 0:n],
                                       moving=yo_o[:, c0:c0 + cw], accumulate=False)
                        nisa.tensor_copy(dst=y_tmp[0:n, 0:cw], src=py_o[0:n, 0:cw], engine=vec)
                        nisa.tensor_tensor(dst=y_acc[c][0:n, c0:c0 + cw], data1=y_acc[c][0:n, c0:c0 + cw],
                                           data2=y_tmp[0:n, 0:cw], op=nl.add, engine=vec)

            novf_reg = nisa.register_alloc()
            nisa.register_load(dst=novf_reg, src=novf)
            nl.fori_loop(0, novf_reg, body_ovf)

    # ---- Step 4: contiguous dual-queue HWDGE exchange across LNC2 cores + shared slice add -> y_out
    for c in range(NT):
        n = rows_of[c]
        nisa.dma_copy(dst=y_exch[p * T + c * PMAX:p * T + c * PMAX + n, 0:H], src=y_acc[c][0:n, :],
                      dge_mode=hw, engine=sync if c % 2 == 0 else actq)
    if nprog > 1:
        nisa.core_barrier(data=y_exch, cores=(0, 1))
    g0 = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    g1 = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    yo_out = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        gs = (g0, g1)
        for q in range(nprog):
            nisa.dma_copy(dst=gs[q][0:n, :], src=y_exch[q * T + r0:q * T + r0 + n, 0:H],
                          dge_mode=hw, engine=sync if q == 0 else actq)
        if nprog > 1:
            nisa.tensor_tensor(dst=yo_out[0:n, :], data1=g0[0:n, :], data2=g1[0:n, :], op=nl.add, engine=vec)
        else:
            nisa.tensor_copy(dst=yo_out[0:n, :], src=g0[0:n, :], engine=vec)
        if sh is not None:
            nisa.tensor_tensor(dst=yo_out[0:n, :], data1=yo_out[0:n, :], data2=shy[0:n, m, :], op=nl.add, engine=vec)
        nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=yo_out[0:n, :], dge_mode=hw, engine=sync if m % 2 == 0 else actq)
    return y_out, ids_out


# ---- entry points. libtorch_neuronx_lite keys its NKI NEFF cache on the entry's file, qualname, source and shapes,
# not on closure values: `make_entry` gives every variant and in-region instance its own qualname (the device rule:
# same-shaped kernels sharing a qualname in one NEFF corrupt outputs)
def make_entry(name: str, routes: bool = False, fill: bool = True, shared: bool = True, wlay: str = "r1",
               hot: bool = False, hot2: bool = False, ctab_bf16: bool = False, pkt_in: bool = False,
               st_w: bool = False, ov_sh: bool = False, dn_flip: bool = False, dr_dn: bool = False,
               fast_sch: bool = False, fe_opt: bool = False, scat_c: bool = False, pipe2: bool = False,
               uni_ovf: bool = False, uni_v2: bool = False, comb_s2: bool = False, mm_comb: bool = False,
               p1_opt: bool = False, sch_par: bool = False, loop_opt: bool = False, st_io: bool = False,
               a_split: bool = False, preload_fb: bool = False, peel0: bool = False, hot_db: bool = False,
               pre_hot: bool = False, pipe_uni: bool = False, s8_m0: int = 0, dbg: bool = False, ablate=None,
               static_trips=None, nslot: int = NSLOT):
    """The v2g entry `name` (its __name__ / __qualname__). Positional operands, in order:
      - router (routes False, pkt_in False): x, [fidx], gate_t, e0, w_gu, c_gu, w_dn, c_dn, [sh_gt, sh_dn];
      - routes: x, [fidx], tid, tw, e0, w_gu, c_gu, w_dn, c_dn (no shared slice);
      - pkt_in (Track M2 FP8+routes packet): pkt, [fidx], e0, w_gu, c_gu, w_dn, c_dn (no gate_t, no shared slice);
    fidx present iff fill, sh_gt / sh_dn iff shared. -> (y, ids) (+ dbg [nprog, DBG_W] when dbg)."""
    assert not ((routes or pkt_in) and shared), "the shared slice rides on the router entry"
    assert not (routes and pkt_in), "pkt_in already carries routes"
    if s8_m0 > 0:
        assert not routes and not pkt_in and not dbg, "s8_m0 supports standard router path only"
        kw8 = dict(m0=s8_m0, nslot=nslot, wlay=wlay, ablate=ablate)
        if fill and shared:
            def fn(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh_gt, sh_dn):
                return _v2g_s8(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh=(sh_gt, sh_dn), **kw8)
        elif fill:
            def fn(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
                return _v2g_s8(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn, **kw8)
        elif shared:
            def fn(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh_gt, sh_dn):
                return _v2g_s8(x, None, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh=(sh_gt, sh_dn), **kw8)
        else:
            def fn(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
                return _v2g_s8(x, None, gate_t, e0, w_gu, c_gu, w_dn, c_dn, **kw8)
        fn.__name__ = fn.__qualname__ = name
        return fn
    kw = dict(wlay=wlay, hot=hot, hot2=hot2, ctab_bf16=ctab_bf16, pkt_in=pkt_in, st_w=st_w, ov_sh=ov_sh,
              dn_flip=dn_flip, dr_dn=dr_dn, fast_sch=fast_sch, fe_opt=fe_opt, scat_c=scat_c, pipe2=pipe2,
              uni_ovf=uni_ovf, uni_v2=uni_v2, comb_s2=comb_s2, mm_comb=mm_comb, p1_opt=p1_opt, sch_par=sch_par,
              loop_opt=loop_opt, st_io=st_io, a_split=a_split, preload_fb=preload_fb, peel0=peel0, hot_db=hot_db,
              pre_hot=pre_hot, pipe_uni=pipe_uni, dbg=dbg, ablate=ablate, static_trips=static_trips, nslot=nslot)
    if pkt_in and fill:
        def fn(pkt, fidx, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2g(pkt, fidx, None, None, None, e0, w_gu, c_gu, w_dn, c_dn, **kw)
    elif pkt_in:
        def fn(pkt, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2g(pkt, None, None, None, None, e0, w_gu, c_gu, w_dn, c_dn, **kw)
    elif not routes and fill and shared:
        def fn(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh_gt, sh_dn):
            return _v2g(x, fidx, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, sh=(sh_gt, sh_dn), **kw)
    elif not routes and fill:
        def fn(x, fidx, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2g(x, fidx, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, **kw)
    elif not routes and shared:
        def fn(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn, sh_gt, sh_dn):
            return _v2g(x, None, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, sh=(sh_gt, sh_dn), **kw)
    elif not routes:
        def fn(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2g(x, None, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, **kw)
    elif fill:
        def fn(x, fidx, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2g(x, fidx, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn, **kw)
    else:
        def fn(x, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2g(x, None, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn, **kw)
    fn.__name__ = fn.__qualname__ = name
    return fn


# variant -> make_entry kwargs (the simulator tests and the bench; the bench suffixes instance tags and a source hash)
VARIANTS = {
    "s3": dict(),                                         # served form, fold only: fill + v2r1 + shared slice
    "s3_v2": dict(wlay="v2"),
    "s3_dbg": dict(dbg=True),
    "s3f": dict(shared=False),                            # fill only (the routed sum: bitwise v2r1 on filled rows)
    "s3f_dbg": dict(shared=False, dbg=True),
    "s3rt": dict(routes=True, fill=False, shared=False),  # given routes (overflow tests)
    "s3rt_dbg": dict(routes=True, fill=False, shared=False, dbg=True),
    "s3rtf": dict(routes=True, shared=False),             # given routes + fill
    "s4": dict(hot=True),                                 # served form, fold + hot-expert overflow trips
    "s4_v2": dict(hot=True, wlay="v2"),
    "s4_dbg": dict(hot=True, dbg=True),
    "s4f": dict(hot=True, shared=False),
    "s4f_dbg": dict(hot=True, shared=False, dbg=True),
    "s4rt": dict(hot=True, routes=True, fill=False, shared=False),
    "s4rt_dbg": dict(hot=True, routes=True, fill=False, shared=False, dbg=True),
    "s4rtf": dict(hot=True, routes=True, shared=False),
    # V3 (s5*): hoisted resident hot1 + 2-hot overflow (hot2), 3-slot split preload (nslot=3), BF16 ctab epilogue
    "s5": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3),
    "s5_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, wlay="v2"),
    "s5_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, dbg=True),
    "s5_f32c": dict(hot=True, hot2=True, ctab_bf16=False, nslot=3),
    "s5f": dict(hot=True, hot2=True, shared=False, ctab_bf16=False, nslot=3),
    "s5f_dbg": dict(hot=True, hot2=True, shared=False, ctab_bf16=False, nslot=3, dbg=True),
    "s5f_v2_dbg": dict(hot=True, hot2=True, shared=False, ctab_bf16=False, nslot=3, wlay="v2", dbg=True),
    "s5rt": dict(hot=True, hot2=True, routes=True, fill=False, shared=False, ctab_bf16=False, nslot=3),
    "s5rt_dbg": dict(hot=True, hot2=True, routes=True, fill=False, shared=False, ctab_bf16=False, nslot=3, dbg=True),
    "s5rt_bf16": dict(hot=True, hot2=True, routes=True, fill=False, shared=False, ctab_bf16=True, nslot=3),
    # Track M2 (s5p*): native FP8+routes packet input (after single half-byte world_AG; zero router/quant/gT inside v2g!)
    "s5p": dict(pkt_in=True, shared=False, hot=True, hot2=True, ctab_bf16=True, nslot=3),
    "s5p_f32c": dict(pkt_in=True, shared=False, hot=True, hot2=True, ctab_bf16=False, nslot=3),
    "s5p_dbg": dict(pkt_in=True, shared=False, hot=True, hot2=True, ctab_bf16=True, nslot=3, dbg=True),
    "s5pf_dbg": dict(pkt_in=True, shared=False, hot=True, hot2=True, ctab_bf16=False, nslot=3, dbg=True),
    "g2": dict(fill=False, shared=False, wlay="v2"),      # v2 itself (+ sink rows on both programs): the ablations' base
    "g2_dma": dict(fill=False, shared=False, wlay="v2", ablate="dma"),
    "g2_pe": dict(fill=False, shared=False, wlay="v2", ablate="pe"),
    # V4 stage-breakdown ablations of served s5 (timing-only except s5_nosh)
    "s5_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="front"),
    "s5_dma": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="dma"),
    "s5_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="pe"),
    "s5_nosh": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, shared=False),
    # V4 (s6*) incremental ladder: static contiguous weight DMA (`st_w`) -> overlapped shared + flipped down (`ov_sh`,
    # `dn_flip`) -> fast non-overflow schedule (`fast_sch`) -> contract-compliant FP8 x FP8 double_row down (`dr_dn`)
    "s6_stw": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True),
    "s6_stw_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, wlay="v2"),
    "s6_dma_stw": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ablate="dma"),
    "s6_dma_stw_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, wlay="v2", ablate="dma"),
    "s6_ov": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True),
    "s6_ov_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, wlay="v2"),
    "s6_gu": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, fast_sch=True),
    "s6_gu_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, fast_sch=True,
                     wlay="v2"),
    "s6_gu_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, fast_sch=True,
                      dbg=True),
    "s6_nofs": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True),
    "s6_nofs_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True,
                       wlay="v2"),
    "s6": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True,
               fast_sch=True),
    "s6_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True,
                  fast_sch=True, wlay="v2"),
    "s6_f32c": dict(hot=True, hot2=True, ctab_bf16=False, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True,
                    fast_sch=True),
    "s6_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True,
                   fast_sch=True, dbg=True),
    "s6_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, st_w=True, ov_sh=True, dn_flip=True, dr_dn=True,
                  fast_sch=True, ablate="pe"),
    # X-ray micro-ablations decomposing s5_front (137.9 us) and s5_pe - s5_front (179.6 us) to the single microsecond
    "x_front_nofill": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fill=False, ablate="front"),
    "x_front_nosh": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, shared=False, ablate="front"),
    "x_front_rt": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, routes=True, shared=False, ablate="front"),
    "x_front_notopk": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="front_notopk"),
    "x_front_nohot": dict(hot=False, hot2=False, ctab_bf16=True, nslot=3, ablate="front"),
    "x_front_nocomb": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="front_nocomb"),
    "x_front_nosch": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="front_nosch"),
    "x_pe_setup": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="pe_setup"),
    "x_pe_gu": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="pe_gu"),
    "x_pe_silu": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="pe_silu"),
    "x_pe_noloop": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, ablate="pe_noloop"),
    "x_pe_1loop": dict(hot=False, hot2=False, ctab_bf16=True, nslot=3, ablate="pe"),
    "x_pe_2loop": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, ablate="pe"),
    # V5 (s7*): 100% bitwise s5 compute & front-end redesign on HWDGE (fe_opt + direct-scatter scat_c + 8-expert pipe2)
    "s7_fe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True),
    "s7_sc": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, scat_c=True),
    "s7_p2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, pipe2=True),
    "s7": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, scat_c=True, pipe2=True),
    "s7_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, scat_c=True, pipe2=True, wlay="v2"),
    "s7_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, scat_c=True, pipe2=True, dbg=True),
    "s7_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, scat_c=True, pipe2=True,
                     ablate="front"),
    "s7_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, scat_c=True, pipe2=True, ablate="pe"),
    # V6 (s8*): 1-loop U_p baseline (s8_1l*, bitwise s5!) + Straight-Line 0-Loop Per-Expert Phase A (M0=16/32) +
    # 1-Loop Overflow Phase B + Exact FP32 PSUM Matmul-Combine + Contiguous HWDGE Exchange (_v2g_s8)
    "s8_1l": dict(hot=False, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True),
    "s8_1l_v2": dict(hot=False, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, wlay="v2"),
    "s8_m16": dict(s8_m0=16, nslot=2),
    "s8_m16_v2": dict(s8_m0=16, nslot=2, wlay="v2"),
    "s8_m32": dict(s8_m0=32, nslot=2),
    "s8_m32_v2": dict(s8_m0=32, nslot=2, wlay="v2"),
    "s8_m32_front": dict(s8_m0=32, nslot=2, ablate="front"),
    "s8_m32_pe": dict(s8_m0=32, nslot=2, ablate="pe"),
    "s8_m32_noloop": dict(s8_m0=32, nslot=2, ablate="pe_noloop"),
    # V7 (s9*): Crushing BOTH typ AND 32-rank hot/hot2 stragglers on proven U_p + ctab (zero loop-carried SBUF!):
    #   - s9_h1*: 2-loop hot1 + fallback (hot2=False, fe_opt=True, 100% bitwise s5!)
    #   - s9_uni1*: 1-loop unified hot1 + fallback (hot2=False, uni_ovf=True, fe_opt=True)
    #   - s9_uni*: 1-loop unified hot1 + hot2 + fallback (hot2=True, uni_ovf=True, fe_opt=True)
    "s9_h1": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True),
    "s9_h1_v2": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, wlay="v2"),
    "s9_uni1": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True),
    "s9_uni1_v2": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, wlay="v2"),
    "s9_uni": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True),
    "s9_uni_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, wlay="v2"),
    "s9_uni_f32c": dict(hot=True, hot2=True, ctab_bf16=False, nslot=3, fe_opt=True, uni_ovf=True),
    "s9_uni_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, dbg=True),
    "s9_uni_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, ablate="front"),
    "s9_uni_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, ablate="pe"),
    "s9_uni_noloop": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, ablate="pe_noloop"),
    # V8 (s10*) Phase-1 micro-X-ray + zero-table 1-loop (uni_v2, nslot=2 vs 3) + split-1280 combine (comb_s2)
    # + Matmul-Combine (mm_comb: zero inv, zero Step-4 SWDGE, contiguous dual-queue HWDGE y_exch!)
    "x_f1_base": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, ablate="f1_base"),
    "x_f1_quant": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, ablate="f1_quant"),
    "s10_n2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True),
    "s10_n2_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True, wlay="v2"),
    "s10_n2_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True, dbg=True),
    "s10_n2_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                         ablate="front"),
    "s10_n2_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                      ablate="pe"),
    "s10_n2_noloop": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                          ablate="pe_noloop"),
    "s10_n3": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True),
    "s10_c2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True, comb_s2=True),
    "s10_c2_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True, wlay="v2"),
    "s10_c2_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                         comb_s2=True, ablate="front"),
    "s10_mm": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True, mm_comb=True),
    "s10_mm_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                      mm_comb=True, wlay="v2"),
    "s10_mm_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                       mm_comb=True, dbg=True),
    "s10_mm_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                         mm_comb=True, ablate="front"),
    "s10_mm_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                      mm_comb=True, ablate="pe"),
    "s10_mm_noloop": dict(hot=True, hot2=True, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                          mm_comb=True, ablate="pe_noloop"),
    "s10_h1_mm": dict(hot=True, hot2=False, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                      mm_comb=True),
    "s10_h1_mm_v2": dict(hot=True, hot2=False, ctab_bf16=True, nslot=2, fe_opt=True, uni_ovf=True, uni_v2=True,
                         mm_comb=True, wlay="v2"),
    # V9 (s11*): 100% bit-exact (0.0 max_abs vs s5 on ALL 6 regimes!) incremental ladder on top of nslot=3 + comb_s2 + uni_v2:
    #   - s11_n3_c2(_v2): nslot=3 + comb_s2 + uni_v2 (recovers -8.8 us nslot=3 on top of s10_c2_v2!)
    #   - s11_p1(_v2): + p1_opt (Cut A: batched fidx, double-buffered x8 dual-queue xq_h, TensorE/Vec Phase-1 overlap,
    #                    deferred sh_dn hidden behind GpSimd nonzero_with_count + load(0..1), deferred xq_h barrier!)
    #   - s11_sc(_v2): + sch_par (4-GpSimd parallel A/B nonzero_with_count at half width RLP + 2-DMA tokh concat!)
    #   - s11(_v2):    + loop_opt (Cut B: split-1280 xr8 gather, pg8_u=cgA/pd8_u=scd aliasing, hoisted u_reg,
    #                    Phase-1 zrow, overlapped body_uni scale-pick, double-buffered yo_db in Step 4!)
    #   - s11_sty_v2:  + st_io (Cut C: contiguous static DMA on gT/shg/shd/y_out while keeping 896 GB/s HWDGE on wg/wd!)
    "s11_n3_c2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True),
    "s11_n3_c2_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                         comb_s2=True, wlay="v2"),
    "s11_n3_c2_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                            comb_s2=True, ablate="front"),
    "s11_p1": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                   comb_s2=True, p1_opt=True),
    "s11_p1_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True, p1_opt=True, wlay="v2"),
    "s11_p1_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                         comb_s2=True, p1_opt=True, ablate="front"),
    "s11_sc": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                   comb_s2=True, p1_opt=True, sch_par=True),
    "s11_sc_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True, p1_opt=True, sch_par=True, wlay="v2"),
    "s11_sc_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                         comb_s2=True, p1_opt=True, sch_par=True, ablate="front"),
    "s11": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True),
    "s11_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                   comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, wlay="v2"),
    "s11_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                    comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, dbg=True),
    "s11_f32c": dict(hot=True, hot2=True, ctab_bf16=False, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                     comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True),
    "s11_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, ablate="front"),
    "s11_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                   comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, ablate="pe"),
    "s11_noloop": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, ablate="pe_noloop"),
    "s11_sty": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                    comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, st_io=True),
    "s11_sty_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, st_io=True, wlay="v2"),
    "s11_sty_front": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                          comb_s2=True, p1_opt=True, sch_par=True, loop_opt=True, st_io=True, ablate="front"),
    # V9 Ship Hero (s11_sc_sty*): combines every proven V9 win (nslot=3 + uni_v2 + comb_s2 + p1_opt + sch_par + st_io)
    # while dropping loop_opt (+4.5 us regression in j479) — exact 0.0 max_abs vs s5 across ALL 6 regimes!
    "s11_sc_sty": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, st_io=True),
    "s11_sc_sty_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                          comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2"),
    "s11_sc_sty_v2_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                              comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2", dbg=True),
    "s11_sc_sty_f32c": dict(hot=True, hot2=True, ctab_bf16=False, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                            comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2"),
    # V12 (s12*): T=768+ (B24 K=3) skew-killer ladder — s5 hoisted resident hot1/hot2 + pipelined nslot=3 body_full
    # (uni_ovf=False) paired with s11's fast front/combine (fe_opt + comb_s2 + p1_opt + sch_par + st_io), plus:
    #   - loop_opt (zrow_early + split-1280 xr8 + Step-4 yo_db; works natively without uni_v2_on)
    #   - a_split + preload_fb (conditional A-spill / B-tail split + load(0..2) overlapped with tile_setup in body_full)
    #   - peel0 (trip-0 peel inside hot1/2_outer: load_hot(0) hides behind tile_gather, load_hot(1) behind compute(0))
    #   - hot_db (double-buffered tk/xr8/afr prefetch across body_hot1/2 iterations; +2.58 KiB/part SBUF, B07-clamped)
    "s12a_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                    sch_par=True, st_io=True, wlay="v2"),
    "s12a_lo_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                       sch_par=True, st_io=True, loop_opt=True, wlay="v2"),
    "s12b_split_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                          sch_par=True, st_io=True, loop_opt=True, a_split=True, preload_fb=True, wlay="v2"),
    "s12b_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                    sch_par=True, st_io=True, loop_opt=True, a_split=True, preload_fb=True, peel0=True, wlay="v2"),
    "s12b_v2_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                        sch_par=True, st_io=True, loop_opt=True, a_split=True, preload_fb=True, peel0=True,
                        wlay="v2", dbg=True),
    "s12c_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                    sch_par=True, st_io=True, loop_opt=True, a_split=True, preload_fb=True, peel0=True,
                    hot_db=True, wlay="v2"),
    # V12d (s12d*): loop-count reduction for lpt64 (mostly h1_1..h1_3, zero h2/fb on j298): pre_hot prefetches
    # ehi (/ ehi_lo, ehi_hi) into dead tail slots s_h1 (/ s_h2) behind expert_pass j=NE-eff_nslot..NE-1 compute,
    # dropping hot1/2_outer + peel0 + trip-0 weight stall while keeping hot1 (/ hot2) resident (2 or 3 loops).
    "s11_h1_v2": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2"),
    "s12d_1l_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, st_io=True, a_split=True, wlay="v2"),
    "s12d_h1_v2": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                       sch_par=True, st_io=True, a_split=True, peel0=True, hot_db=True, wlay="v2"),
    "s12d_h1_pre_v2": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                           sch_par=True, st_io=True, a_split=True, pre_hot=True, wlay="v2"),
    "s12d_h1_pre_v2_dbg": dict(hot=True, hot2=False, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                               sch_par=True, st_io=True, a_split=True, pre_hot=True, wlay="v2", dbg=True),
    "s12d_h12_pre_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                            sch_par=True, st_io=True, a_split=True, pre_hot=True, wlay="v2"),
    "s12d_h12_pre_v2_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, comb_s2=True, p1_opt=True,
                                sch_par=True, st_io=True, a_split=True, pre_hot=True, wlay="v2", dbg=True),
    # V13 (s13*, plan 127): pipe_uni on the one-loop forms. s13_v2 = s11_sc_sty_v2 + pipe_uni (for T < 576),
    # s13a_v2 = s12d_1l_v2 (a_split) + pipe_uni (for T >= 576); _dbg the schedule row; _dma (no compute: weights and
    # rows only) and _pe (no weight DMA) the bench's timing twins.
    "s13_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                   comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2", pipe_uni=True),
    "s13_v2_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2", pipe_uni=True, dbg=True),
    "s13_v2_dma": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2", pipe_uni=True, ablate="dma"),
    "s13_v2_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                      comb_s2=True, p1_opt=True, sch_par=True, st_io=True, wlay="v2", pipe_uni=True, ablate="pe"),
    "s13a_v2": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                    comb_s2=True, p1_opt=True, sch_par=True, st_io=True, a_split=True, wlay="v2", pipe_uni=True),
    "s13a_v2_dbg": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                        comb_s2=True, p1_opt=True, sch_par=True, st_io=True, a_split=True, wlay="v2", pipe_uni=True,
                        dbg=True),
    "s13a_v2_dma": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                        comb_s2=True, p1_opt=True, sch_par=True, st_io=True, a_split=True, wlay="v2", pipe_uni=True,
                        ablate="dma"),
    "s13a_v2_pe": dict(hot=True, hot2=True, ctab_bf16=True, nslot=3, fe_opt=True, uni_ovf=True, uni_v2=True,
                       comb_s2=True, p1_opt=True, sch_par=True, st_io=True, a_split=True, wlay="v2", pipe_uni=True,
                       ablate="pe"),
}


def entry(variant: str, tag: str = ""):
    """make_entry for VARIANTS[variant], named moe_dec_v2g_<variant>[_<tag>]."""
    return make_entry(f"moe_dec_v2g_{variant}" + (f"_{tag}" if tag else ""), **VARIANTS[variant])


ENTRIES = {v: entry(v) for v in VARIANTS}


# ---- host side (torch, imported lazily: CPU tests, the bench and stage 2's engine hook)
def shared_slice(sh_gate, sh_up, sh_down, sh_gate_w):
    """A rank's shared-expert slice (`moe.shard_moe_weights`: sh_gate / sh_up [H, Is], sh_down [Is, H], sh_gate_w
    [1, H]) -> (sh_gt [H, 2 Is + 1] = [gate | up | gate row^T], sh_dn [Is, H]) bf16 (plan 79's layout)."""
    import torch

    bf = torch.bfloat16
    gt = torch.cat([sh_gate.to(bf), sh_up.to(bf), sh_gate_w.to(bf).reshape(-1, 1)], dim=1).contiguous()
    return gt, sh_down.to(bf).contiguous()


def fill_index(live, groups: int):
    """`decode_pd.fill_sources` as the kernel's fidx [T, 1] int32 (-1 kept: no live row anywhere, the zero row)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine.decode_pd import fill_sources

    return fill_sources(live, groups).to(torch.int32).reshape(-1, 1).contiguous()


def source_files() -> tuple:
    return ("moe_decode_v2g_nki.py", "moe_fp8x8_nki.py")


def source_hash() -> str:
    """SHA-256 (first 10 hex) of this kernel module and the kernel module it imports (instance qualnames)."""
    import hashlib
    from pathlib import Path

    ops = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in source_files():
        h.update((ops / f).read_bytes())
    return h.hexdigest()[:10]


def pack_args(x, op: dict, live=None) -> list:
    """Positional operands for `pack_entry` (with_live=(live is not None))."""
    return [x, live, op["gate_t"]] if live is not None else [x, op["gate_t"]]


def pack_pkt_ref(x, topk_w, topk_ids, pw=None):
    """Host reference for `_route_pack_decode`: packs x [T, H] BF16 + topk_w + topk_ids into [T, PW] BF16."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as PP

    T, H = x.shape
    PW = pkt_cols(H) if pw is None else pw
    ROUTE_OFF = H // 2 + 2
    assert pkt_min_cols(H) <= PW <= 2048 and PW % 16 == 0, (PW, H)
    pkt = torch.zeros(T, PW, dtype=torch.bfloat16)
    pkt[:, :ROUTE_OFF] = PP.x8_payload_ref(x)
    pkt.view(torch.int16)[:, ROUTE_OFF:ROUTE_OFF + 2 * TOP_K] = (
        topk_ids.to(torch.int32).contiguous().view(torch.int16).view(T, 2 * TOP_K)
    )
    wf = topk_w.float()
    whi = wf.to(torch.bfloat16)
    wlo = (wf - whi.float()).to(torch.bfloat16)
    pkt[:, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K] = whi
    pkt[:, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K] = wlo
    return pkt.contiguous()


def unpack_pkt_ref(pkt, H: int):
    """Unpacks decode packet [T, PW] BF16 (any PW >= pkt_min_cols(H)) -> (q_f32 [T, H], A_f32 [T], ids_i64, w_f32)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prep as PP

    T, PW = pkt.shape
    ROUTE_OFF = H // 2 + 2
    assert pkt_min_cols(H) <= PW <= 2048 and PW % 16 == 0, (PW, H)
    p_cpu = pkt.cpu().contiguous()
    q, A = PP.x8_decode(p_cpu[:, :ROUTE_OFF], H)
    ids = p_cpu.view(torch.int16)[:, ROUTE_OFF:ROUTE_OFF + 2 * TOP_K].contiguous().view(torch.int32).long()
    whi = p_cpu[:, ROUTE_OFF + 2 * TOP_K:ROUTE_OFF + 3 * TOP_K].float()
    wlo = p_cpu[:, ROUTE_OFF + 3 * TOP_K:ROUTE_OFF + 4 * TOP_K].float()
    return q, A, ids, whi + wlo


def args(x, op: dict, fidx=None, sh=None, topk_w=None, topk_ids=None, pkt_in: bool = False) -> list:
    """The entries' positional operands (host or device tensors) for make_entry's order; op: the
    `moe_decode_fused.fused_operands` dict (wlay "r1") or `v2_operands` ("v2"); sh: (sh_gt, sh_dn)."""
    import torch

    out = [x] + ([fidx] if fidx is not None else [])
    if pkt_in:
        out += [op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"]]
        return out
    if topk_ids is None:
        out.append(op["gate_t"])
    else:
        out += [topk_ids.to(torch.int32).contiguous(), topk_w.float().contiguous()]
    out += [op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"]]
    if sh is not None:
        out += list(sh)
    return out


def schedule(topk_ids, expert_start: int, EL: int, hot: bool = True, nprog: int = 2, topk_w=None,
             hot2: bool = False, a_split: bool = False) -> dict:
    """Host model of the kernel's schedule (the dbg entries' row): per program q (experts e = nprog k + q) n_q (rows
    with a local expert of parity q), and with hot: the hot expert h_q (local id; argmax of the experts' row counts,
    ties to the lowest k), n_A,q (rows with a non-hot expert of q), the hot / full trip counts (hot trips when every
    n_A,q <= 128, else full trips; max_q ceil(n_q / 128) - 1 either way). With hot2 (and NE >= 2): when max_q
    n_A1,q > 128, also picks each program's second hot expert h2_q (argmax over the remaining experts, ties to the
    lowest k) and counts n_A2,q (rows with an expert outside {h_q, h2_q}); hot2 trips run when max_q n_A2,q <= 128,
    else full trips (dbg reports the effective nA = nA1 if hot1 else nA2, h1, hot1 + hot2, full). topk_w: rows with
    weight 0 are not members (affinity 0). -> dict(n, nA, h, hot_trips, full_trips, hot1_trips, hot2_trips, dbg)."""
    import torch

    T = topk_ids.shape[0]
    lid = topk_ids.long() - expert_start
    loc = (lid >= 0) & (lid < EL)
    if topk_w is not None:
        loc = loc & (topk_w != 0)
    mem = torch.zeros(T, EL, dtype=torch.bool)
    for j in range(topk_ids.shape[1]):
        r = loc[:, j].nonzero().flatten()
        mem[r, lid[r, j]] = True
    NE = EL // nprog
    n = [int(mem[:, q::nprog].any(1).sum()) for q in range(nprog)]
    trips = max(max(-(-c // PMAX) for c in n) - 1, 0)
    if not hot or T <= PMAX:
        return dict(n=n, nA=None, h=None, hot_trips=0, full_trips=trips, hot1_trips=0, hot2_trips=0,
                    dbg=n + [-1] * (2 * nprog) + [0, trips])
    cnt = mem.sum(0)
    h, nA1 = [], []
    for q in range(nprog):
        key = [int(cnt[nprog * k + q]) * PMAX - k for k in range(NE)]
        k = max(range(NE), key=lambda i: key[i])
        h.append(nprog * k + q)
        others = [nprog * i + q for i in range(NE) if i != k]
        nA1.append(int(mem[:, others].any(1).sum()))
    fb1 = max(nA1) > PMAX
    if not (hot2 and NE >= 2):
        if a_split:
            nfu1 = max(max(-(-c // PMAX) for c in nA1) - 1, 0)
            full_t = min(nfu1, trips)
            hot_t = trips - full_t
        else:
            hot_t, full_t = (0, trips) if fb1 else (trips, 0)
        return dict(n=n, nA=nA1, h=h, hot_trips=hot_t, full_trips=full_t, hot1_trips=hot_t, hot2_trips=0,
                    dbg=n + nA1 + h + [hot_t, full_t])
    h2, nA2 = [], []
    for q in range(nprog):
        k1 = (h[q] - q) // nprog
        key2 = [int(cnt[nprog * k + q]) * PMAX - k if k != k1 else -2 * PMAX * (T + PMAX) for k in range(NE)]
        k2 = max(range(NE), key=lambda i: key2[i])
        h2.append(nprog * k2 + q)
        others2 = [nprog * i + q for i in range(NE) if i not in (k1, k2)]
        nA2.append(int(mem[:, others2].any(1).sum()) if others2 else 0)
    if a_split:
        nfu1 = max(max(-(-c // PMAX) for c in nA1) - 1, 0)
        nfu2 = max(max(-(-c // PMAX) for c in nA2) - 1, 0)
        use_h2 = nfu2 < nfu1
        full_t = min(nfu2 if use_h2 else nfu1, trips)
        hot_t = trips - full_t
        hot1_t, hot2_t = (0, hot_t) if use_h2 else (hot_t, 0)
        nA = nA2 if use_h2 else nA1
        return dict(n=n, nA=nA, nA1=nA1, nA2=nA2, h=h, h2=h2, hot_trips=hot_t, hot1_trips=hot1_t, hot2_trips=hot2_t,
                    full_trips=full_t, dbg=n + nA + h + [hot_t, full_t])
    fb2 = max(nA2) > PMAX
    nA = nA2 if fb1 else nA1
    if not fb1:
        hot1_t, hot2_t, full_t = trips, 0, 0
    elif not fb2:
        hot1_t, hot2_t, full_t = 0, trips, 0
    else:
        hot1_t, hot2_t, full_t = 0, 0, trips
    hot_t = hot1_t + hot2_t
    return dict(n=n, nA=nA, nA1=nA1, nA2=nA2, h=h, h2=h2, hot_trips=hot_t, hot1_trips=hot1_t, hot2_trips=hot2_t,
                full_trips=full_t, dbg=n + nA + h + [hot_t, full_t])
