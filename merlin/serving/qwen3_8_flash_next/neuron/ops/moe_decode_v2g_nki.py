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
TRG = 8  # BF16 x^T transposes per PSUM tile ([128, 8, 128] bf16 = one bank)
MAX_T = 4 * PMAX  # T / 2 <= 256 routed rows per program (two row tiles)
NSLOT = 2  # experts' weights in flight per program
DBG_W = 8  # dbg row: n_0, n_1, nA_0, nA_1, hot expert 0, hot expert 1, hot trips, full trips (-1: not computed)


def _chunks(n: int, step: int = PSUM_FMAX) -> list:
    """(start, size) of the PSUM-bank-wide column chunks of an n-wide output."""
    return [(c, min(step, n - c)) for c in range(0, n, step)]


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _v2g(x, fidx, gate_t, tid_in, tw_in, e0, w_gu, c_gu, w_dn, c_dn, sh=None, nslot=NSLOT, wlay="r1", hot=False,
         dbg=False, ablate=None, static_trips=None):
    Tx, H = x.shape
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
    R = PMAX
    routes = gate_t is None
    E = 0 if routes else gate_t.shape[1]
    hot_on = hot and T > RU  # (b): at T <= RU nothing can overflow, so the hot schedule is skipped
    kernel_assert(nprog <= 2, "the LNC2 grid at most")
    kernel_assert(0 < T <= MAX_T and T % nprog == 0 and TH <= 2 * PMAX,
                  f"moe_decode_v2g needs T <= {MAX_T} rows (T / 2 <= 256), got {T}")
    kernel_assert(fidx is None or tuple(fidx.shape) == (T, 1),
                  f"fidx must be [T, 1], got {None if fidx is None else tuple(fidx.shape)}")
    kernel_assert(H % (2 * PMAX) == 0 and I % PMAX == 0 and H % 2 == 0, f"H {H} / I {I} not supported")
    kernel_assert(routes or (tuple(gate_t.shape) == (H, E) and TOP_K < E <= PSUM_FMAX), "gate_t must be [H, E<=512]")
    kernel_assert(not routes or (tuple(tid_in.shape) == (T, TOP_K) and tuple(tw_in.shape) == (T, TOP_K)),
                  "tid / tw must be [T, 10]")
    kernel_assert(tuple(e0.shape) == (1, 1), f"e0 must be [1, 1], got {tuple(e0.shape)}")
    kernel_assert(EL % nprog == 0 and EL <= PMAX and 16 * nprog <= PMAX, f"E_L {EL} not supported")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    kernel_assert(tuple(c_gu.shape) == (EL, C2) and tuple(c_dn.shape) == (EL, KH),
                  f"scales must be [E_L, {C2}] / [E_L, {KH}], got {tuple(c_gu.shape)} / {tuple(c_dn.shape)}")
    kernel_assert(2 * KD * R <= 2048, f"I {I}: the h transposes must fit one PSUM bank")
    kernel_assert(1 <= nslot <= NE, f"nslot {nslot} not supported")
    kernel_assert(wlay in ("v2", "r1"), f"weight layout {wlay} not supported")
    kernel_assert(ablate in (None, "dma", "pe"), f"ablate {ablate}")
    kernel_assert(sh is None or not routes, "the shared slice rides on the router entry (its x^T)")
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
    # device-proven form, j247); only the vector_offset gathers (indirect) run on the software DGE
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec = nisa.engine.vector
    pe = nisa.engine.tensor
    do_compute = ablate != "dma"
    stream = ablate != "pe"

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=i32, buffer=nl.shared_hbm)
    dbg_out = nl.ndarray((nprog, DBG_W), dtype=i32, buffer=nl.shared_hbm) if dbg else None
    # shared scratch (each program writes its own rows, then a core_barrier)
    xq_h = nl.ndarray((T + 1, H), dtype=fp8, buffer=nl.shared_hbm)  # q8(x / A); sink row T = 0
    affd = nl.ndarray((RL + 1, EW), dtype=f32, buffer=nl.shared_hbm)  # aff (parity-major) | A; rows T.. RL = 0
    ctab = nl.ndarray((nprog * CR, H), dtype=f32, buffer=nl.shared_hbm)  # program q's sums at rows q CR + position
    tokh = nl.ndarray((LW, 1), dtype=i32, buffer=nl.private_hbm)  # this program's list U_p and its count

    # ---- weights: slot s holds expert j's gate/up [128, KH, 2I] and down [128, KD, H]
    gu_sb = [nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(nslot)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(nslot)]

    def load(j, s):
        e = nprog * j + p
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

    # ---- routing inputs first on both queues (the router does not wait behind the weight stream)
    xr = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)
    if fidx is not None:  # the padded-row fill: row r reads x[fidx[r]] (indirect row gathers of <= 128 rows)
        fsb = nl.ndarray((PMAX, NRT), dtype=i32, buffer=nl.sbuf)
        fsf = nl.ndarray((PMAX, NRT), dtype=f32, buffer=nl.sbuf)
        fcl = nl.ndarray((PMAX, NRT), dtype=i32, buffer=nl.sbuf)  # the gathered row, clamped in bounds
        fneg = nl.ndarray((PMAX, NRT), dtype=u8, buffer=nl.sbuf)  # fidx < 0: the zero row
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
    if not routes:
        gT = nl.ndarray((PMAX, KH, E), dtype=bf16, buffer=nl.sbuf)  # K-tile k: router rows k 128 .. k 128 + 127
        for h2 in range(2):
            nisa.dma_copy(dst=gT[:, h2 * KH2:(h2 + 1) * KH2, :],
                          src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, KH2], [1, E]], offset=h2 * KH2 * PMAX * E),
                          dge_mode=hw, engine=sync if h2 == 0 else actq)
    else:
        tid_sb = nl.ndarray((PMAX, NRT, TOP_K), dtype=i32, buffer=nl.sbuf)
        tw_sb = nl.ndarray((PMAX, NRT, TOP_K), dtype=f32, buffer=nl.sbuf)
        for m in range(NRT):
            n, r0 = rows_m[m], R0 + m * PMAX
            nisa.dma_copy(dst=tid_sb[0:n, m, :], src=tid_in[r0:r0 + n, 0:TOP_K], dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=tw_sb[0:n, m, :], src=tw_in[r0:r0 + n, 0:TOP_K], dge_mode=hw, engine=actq)
    # the experts' scales (every partition), all of this program's experts at once
    cg_all = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
    cd_all = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cg_all, src=c_gu.ap(pattern=[[0, PMAX], [nprog * C2, NE], [1, C2]], offset=p * C2),
                  dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=cd_all, src=c_dn.ap(pattern=[[0, PMAX], [nprog * KH, NE], [1, KH]], offset=p * KH),
                  dge_mode=hw, engine=actq)
    for s in range(nslot):  # the first experts' weights: static addresses, issued at entry
        load(s, s)
    if sh is not None:  # the shared slice's weights (static, small): behind the first experts on the queues
        sh_gt, sh_dn = sh
        IS = sh_dn.shape[0]
        SW = 2 * IS + 1
        kernel_assert(tuple(sh_gt.shape) == (H, SW) and tuple(sh_dn.shape) == (IS, H) and IS <= PMAX
                      and SW <= PSUM_FMAX, f"shared slice operands sh_gt [H, 2 Is + 1] / sh_dn [Is, H], got "
                      f"{tuple(sh_gt.shape)} / {tuple(sh_dn.shape)}")
        shg = nl.ndarray((PMAX, KH, SW), dtype=bf16, buffer=nl.sbuf)  # K-tile k: rows k 128 .. of [g | u | w_g]
        nisa.dma_copy(dst=shg, src=sh_gt.ap(pattern=[[SW, PMAX], [PMAX * SW, KH], [1, SW]], offset=0), dge_mode=hw,
                      engine=sync)
        shd = nl.ndarray((IS, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=shd, src=sh_dn[0:IS, 0:H], dge_mode=hw, engine=actq)

    # ---- constants and sink rows
    e0b = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0b, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0b, engine=vec)
    iota_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # column q NE + k: expert nprog k + q
    for q in range(nprog):
        nisa.iota(dst=iota_e[:, q * NE:(q + 1) * NE], pattern=[[nprog, NE]], offset=q)
    zrow = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zrow, value=0.0)
    # the shared scratch's sink rows (read by pad slots after the barrier), written by BOTH programs (the same bytes):
    # the two programs issue the same instructions (plan 79: a program-0-only block gave NCC_IGCA133)
    z8 = nl.ndarray((1, H), dtype=fp8, buffer=nl.sbuf)
    nisa.memset(dst=z8, value=0.0)
    nisa.dma_copy(dst=xq_h[T:T + 1, 0:H], src=z8, dge_mode=hw, engine=actq)
    za = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=za, value=0.0)
    nisa.dma_copy(dst=affd[T:RL + 1, 0:EW], src=za[0:RL + 1 - T, :], dge_mode=hw, engine=sync)

    # ---- 1. routing of this program's rows, tile by tile
    affA = nl.ndarray((PMAX, NRT, EW), dtype=f32, buffer=nl.sbuf)  # aff | A of my rows
    nisa.memset(dst=affA, value=0.0)
    sca = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # amax, A, 1 / A, tmp
    ab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    x8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    w10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    id10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    lid = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    tmp_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    idi = nl.ndarray((PMAX, TOP_K), dtype=i32, buffer=nl.sbuf)
    if not routes:
        xT = nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf)
        lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
        v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
        sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)  # -max, sum, 1 / sum
        ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    if sh is not None:
        shy = nl.ndarray((PMAX, NRT, H), dtype=bf16, buffer=nl.sbuf)  # bf16(sigmoid(x w_g) bf16(h sh_dn)) per row
        sgu = nl.ndarray((PMAX, 2 * IS), dtype=bf16, buffer=nl.sbuf)
        ssl = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
        shh = nl.ndarray((PMAX, IS), dtype=bf16, buffer=nl.sbuf)
        sgt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        shT = nl.ndarray((IS, PMAX), dtype=bf16, buffer=nl.sbuf)
        sdn = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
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
            nisa.tensor_scalar(dst=w10[0:n, :], data=ex[0:n, :], op0=nl.multiply, operand0=sm[0:n, 2:3],
                               engine=vec)
            if sh is not None:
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
    if nprog > 1:
        nisa.core_barrier(data=affd, cores=(0, 1))
        nisa.core_barrier(data=xq_h, cores=(0, 1))

    # ---- 2. schedule (every row, both programs): memberships, U_q, n_q, trips, my rows' positions
    affl = nl.ndarray((PMAX, NT, EW), dtype=f32, buffer=nl.sbuf)  # every tile whole (rows T .. RL - 1 read as 0)
    for c in range(NT):
        nisa.dma_copy(dst=affl[:, c, :], src=affd[c * PMAX:(c + 1) * PMAX, 0:EW], dge_mode=hw,
                      engine=sync if c % 2 == 0 else actq)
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
        # the trips: hot trips when every group's A rows fit the main tile (n_A,q <= RU), else (some program needs
        # more than one tile of non-hot rows) the same number of full trips; the same on both programs
        fb = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=fb, op=nl.maximum, data=nA[0:1, :], axis=1)
        nisa.tensor_scalar(dst=fb, data=fb, op0=nl.greater, operand0=float(RU), engine=vec)
        nfu_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=nfu_f, data1=nit_f, data2=fb, op=nl.multiply, engine=vec)
        nho_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=nho_f, data1=nit_f, data2=nfu_f, op=nl.subtract, engine=vec)
        nfu = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nfu, src=nfu_f, engine=vec)
        nho = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nho, src=nho_f, engine=vec)
        # the hot trips' scales of h_p: c_gu / c_dn rows picked by the one-hot (exact: one term, the rest +0)
        ohp = oh[:, p * NE:(p + 1) * NE]
        pg8 = nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pg8, data1=cg_all, data2=ohp.expand_dim(2).broadcast(2, C2), op=nl.multiply,
                           engine=vec)
        cgh = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cgh, op=nl.add, data=pg8.permute((0, 2, 1)), axis=2)
        pd8 = nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pd8, data1=cd_all, data2=ohp.expand_dim(2).broadcast(2, KH), op=nl.multiply,
                           engine=vec)
        cdh = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cdh, op=nl.add, data=pd8.permute((0, 2, 1)), axis=2)

    # lists: group q's membership row on partition 16 q (GpSimd core q), nonzero_with_count (pads: PADT); hot: the
    # list is [A rows | B rows] (each ascending): A memberships in columns 0 .., B in RLP .., so the found indices come
    # in that order; a B index RLP + r and the pad RLP + PADT map back to r and PADT
    NP16 = 16 * nprog
    NH = 2 if hot_on else 1
    st = [nl.ndarray((PMAX, NP16), dtype=bf16, buffer=nl.sbuf) for _ in range(NH)]
    for h_ in range(NH):
        nisa.memset(dst=st[h_], value=0.0)
    pm = nl.ndarray((NP16, NH * RL), dtype=bf16, buffer=nl.psum)
    for c in range(NT):
        n = rows_of[c]
        for h_ in range(NH):
            for q in range(nprog):
                src = memb[0:n, c, q:q + 1] if not hot_on else mabb[0:n, c, h_ * nprog + q:h_ * nprog + q + 1]
                nisa.tensor_copy(dst=st[h_][0:n, 16 * q:16 * q + 1], src=src, engine=vec)
            nisa.nc_transpose(dst=pm[:, h_ * RL + c * PMAX:h_ * RL + c * PMAX + n], data=st[h_][0:n, :], engine=pe)
    mT = nl.ndarray((NP16, NH * RLP), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mT, value=0.0)
    for h_ in range(NH):
        nisa.tensor_copy(dst=mT[:, h_ * RLP:h_ * RLP + T], src=pm[:, h_ * RL:h_ * RL + T], engine=vec)
    lst = nl.ndarray((NP16, LW), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=lst, value=PADT)
    if not hot_on:
        nisa.nonzero_with_count(dst=lst, src=mT, index_offset=0, padding_val=PADT)
    else:
        lst2 = nl.ndarray((NP16, 2 * RLP + 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=lst2, value=RLP + PADT)
        nisa.nonzero_with_count(dst=lst2, src=mT, index_offset=0, padding_val=RLP + PADT)
        lf = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)  # the first RLP slots hold all n_q <= T entries
        nisa.tensor_copy(dst=lf, src=lst2[:, 0:RLP], engine=vec)
        lge = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lge, data=lf, op0=nl.greater_equal, operand0=float(RLP), engine=vec)
        nisa.scalar_tensor_tensor(dst=lf, data=lge, op0=nl.multiply, operand0=-float(RLP), op1=nl.add, operand1=lf)
        nisa.tensor_copy(dst=lst[:, 0:RLP], src=lf, engine=vec)
        nisa.tensor_copy(dst=lst[:, RLP:LW], src=lst2[:, 2 * RLP:2 * RLP + 1], engine=vec)
    nisa.dma_copy(dst=tokh.ap(pattern=[[LW, 1], [1, LW]], offset=0), src=lst[16 * p:16 * p + 1, :], dge_mode=hw,
                  engine=sync)
    # my output rows' positions in U_q: inv = q CR + #{members of U_q before the row} (members) or q CR + ZROW, by
    # exact PE prefix counts (L[i, j] = row 128 c + i before row R0 + 128 m + j <=> j - i + R0 > 128 (c - m)), with
    # program-independent immediates (R0 from an iota column picked by an access-pattern offset: j247 / j251); hot:
    # an A row's position is its prefix count among A, a B row's n_A,q + its prefix count among B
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
            nisa.tensor_reduce(dst=mxm[0:n, m, q:q + 1], op=nl.maximum, data=affA[0:n, m, q * NE:(q + 1) * NE],
                               axis=1)
        nisa.tensor_scalar(dst=memm[0:n, m, :], data=mxm[0:n, m, :], op0=nl.greater, operand0=0.0, engine=vec)
        if hot_on:
            nisa.tensor_scalar(dst=tmp_e[0:n, :], data=affA[0:n, m, 0:EL], op0=nl.greater, operand0=0.0, engine=vec)
            nisa.tensor_tensor(dst=tmp_e[0:n, :], data1=tmp_e[0:n, :], data2=noh[0:n, :], op=nl.multiply, engine=vec)
            for q in range(nprog):
                nisa.tensor_reduce(dst=memAm[0:n, m, q:q + 1], op=nl.maximum, data=tmp_e[0:n, q * NE:(q + 1) * NE],
                                   axis=1)
            nisa.tensor_tensor(dst=memBm[0:n, m, :], data1=memm[0:n, m, :], data2=memAm[0:n, m, :], op=nl.subtract,
                               engine=vec)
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
                                          operand0=float(ZROW), op1=nl.multiply, operand1=memBm[0:n, m, q:q + 1])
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
    hq = nl.ndarray((PMAX, I), dtype=bf16, buffer=nl.sbuf)  # h in BF16
    hT = nl.ndarray((PMAX, KD, R), dtype=bf16, buffer=nl.sbuf)
    ysum = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)  # the tile's sums; later the combine's U_0 rows
    if not do_compute:
        nisa.memset(dst=ysum, value=0.0)
    kpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # list offset of the overflow loop's tile
    nisa.memset(dst=kpos, value=0)
    gu_ch = _chunks(2 * I)
    dn_ch = _chunks(H)
    XTG = min(KH, 2048 // (2 * R))
    WT = 2 * XTG * R  # FP8 transpose PSUM tile (2-byte slots)

    def tile_gather():
        """The tile's rows (tk): q8 rows and affinity rows gathered once, (x / A)^T once."""
        nisa.dma_copy(dst=xr8[:, 0:H], src=xq_h.ap(pattern=[[H, R], [1, H]], offset=0, vector_offset=tk[:, 0:1],
                                                   indirect_dim=0))
        nisa.dma_copy(dst=afr[:, 0:EW], src=affd.ap(pattern=[[EW, R], [1, EW]], offset=0,
                                                    vector_offset=tk[:, 0:1], indirect_dim=0))
        if not do_compute:
            return
        for q0 in range(0, KH, XTG):
            pt = nl.ndarray((PMAX, WT), dtype=fp8, buffer=nl.psum)
            g = min(XTG, KH - q0)
            for jj in range(g):  # FP8 transpose mode writes PSUM with an element step of 2
                nisa.nc_transpose(dst=pt.ap(pattern=[[WT, PMAX], [2, R]], offset=2 * jj * R),
                                  data=xr8[:, (q0 + jj) * PMAX:(q0 + jj + 1) * PMAX], engine=pe)
            src = pt.ap(pattern=[[WT, PMAX], [2 * R, g], [2, R]], offset=0)
            if (q0 // XTG) % 2 == 0:
                nisa.tensor_copy(dst=xq[:, q0:q0 + g, :], src=src, engine=vec)
            else:
                nisa.activation(dst=xq[:, q0:q0 + g, :], op=nl.copy, data=src)

    def tile_setup():
        """tile_gather, then every expert's per-row scales."""
        tile_gather()
        if not do_compute:
            return
        nisa.tensor_scalar(dst=cgA.reshape((PMAX, NE * C2)), data=cg_all.reshape((PMAX, NE * C2)),
                           op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
        nisa.tensor_tensor(dst=scd, data1=cd_all,
                           data2=afr[:, p * NE:(p + 1) * NE].expand_dim(2).broadcast(2, KH), op=nl.multiply,
                           engine=vec)

    def compute(s, cg, sc, first):
        """One expert (weights in slot s; per-row scales cg [128, C2] = c_gu A, sc [128, KH] = aff c_dn) on the tile:
        y (+)= D sc (first: y = D sc)."""
        if not do_compute:
            return
        ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
        for k2 in range(KH2):  # rows stationary [128, 2, R], weights moving [128, 2, <=512] (double_row)
            for q, (n0, nq) in enumerate(gu_ch):
                nisa.nc_matmul(dst=ps_gu[q][:, 0:nq], stationary=xq[:, 2 * k2:2 * k2 + 2, :],
                               moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)
        for b in range(KD):  # g = silu(G c A) (ScalarE), h = (U c A) g (Vector, BF16), 128 columns at a time
            cgate, cup = b * PMAX, I + b * PMAX
            pg = ps_gu[cgate // PSUM_FMAX][:, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
            pu = ps_gu[cup // PSUM_FMAX][:, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
            blk = slice(b * PMAX, (b + 1) * PMAX)
            nisa.activation(dst=hg[:, blk], op=nl.silu, data=pg, scale=cg[:, b:b + 1])
            nisa.scalar_tensor_tensor(dst=hq[:, blk], data=pu, op0=nl.multiply, operand0=cg[:, KD + b:KD + b + 1],
                                      op1=nl.multiply, operand1=hg[:, blk])
        ps_h = nl.ndarray((PMAX, KD * R), dtype=bf16, buffer=nl.psum)
        for it in range(KD):
            nisa.nc_transpose(dst=ps_h[:, it * R:(it + 1) * R], data=hq[:, it * PMAX:(it + 1) * PMAX], engine=pe)
        nisa.activation(dst=hT, op=nl.copy, data=ps_h.reshape((PMAX, KD, R)))
        for q, (n0, nq) in enumerate(dn_ch):  # h rows stationary, the weights moving 512 columns at a time
            pd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for it in range(KD):
                nisa.nc_matmul(dst=pd[:, 0:nq], stationary=hT[:, it, :], moving=dn_sb[s][:, it, n0:n0 + nq],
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

    def expert_pass(preloaded):
        """Every expert of this program on the tile (each expert's weights loaded once), in ascending order."""
        if not preloaded and stream:
            for s in range(nslot):
                load(s, s)
        for j in range(NE):
            compute(j % nslot, cgA[:, j, :], scd[:, j, :], j == 0)
            if j + nslot < NE and stream:
                load(j + nslot, j % nslot)

    # main pass: U_p[0:RU]
    nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    tile_setup()
    expert_pass(preloaded=True)
    nisa.dma_copy(dst=ctab[p * CR:p * CR + R, 0:H], src=ysum, dge_mode=hw, engine=sync)
    nisa.dma_copy(dst=ctab[p * CR + ZROW:p * CR + ZROW + 1, 0:H], src=zrow, dge_mode=hw, engine=actq)

    # overflow: U_p[RU (i + 1) ..], max over the groups of ceil(n_q / RU) - 1 trips (pads: the zero sink row), each a
    # full expert pass (every weight streamed again) on the next RU list entries
    def body_full(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        tile_setup()
        expert_pass(preloaded=False)
        nisa.dma_copy(dst=ctab.ap(pattern=[[H, R], [1, H]], offset=p * CR * H, scalar_offset=kpos, indirect_dim=0),
                      src=ysum, dge_mode=hw, engine=sync)

    def load_hot(s):
        """Expert h_p's weights into slot s, from the dynamic address ehi (scalar_offset on the expert dim, on the
        hardware DGE queues: moe_esplit_nki's device-proven form; ehi is clamped to [0, E_L - 1])."""
        for h2 in range(2):
            if wlay == "v2":
                src = wg.ap(pattern=[[KH * 2 * I, PMAX], [2 * I, KH2], [1, 2 * I]], offset=h2 * KH2 * 2 * I,
                            scalar_offset=ehi, indirect_dim=0)
            else:
                src = wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]], offset=h2 * KH2 * PMAX * 2 * I,
                            scalar_offset=ehi, indirect_dim=0)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :], src=src, dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
        for k0, nk, q in ((0, KDa, sync), (KDa, KD - KDa, actq)):
            if nk:
                if wlay == "v2":
                    src = wd.ap(pattern=[[KD * H, PMAX], [H, nk], [1, H]], offset=k0 * H, scalar_offset=ehi,
                                indirect_dim=0)
                else:
                    src = wd.ap(pattern=[[H, PMAX], [PMAX * H, nk], [1, H]], offset=k0 * PMAX * H, scalar_offset=ehi,
                                indirect_dim=0)
                nisa.dma_copy(dst=dn_sb[s][:, k0:k0 + nk, :], src=src, dge_mode=hw, engine=q)

    if hot_on:
        a8 = nl.ndarray((PMAX, NE), dtype=f32, buffer=nl.sbuf)
        affh = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        cgAh = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)
        scdh = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)

    # (b) a hot trip: the next RU list entries (B rows: they need h_p only, or pads) through h_p alone, its weights
    # streamed from their dynamic address; a B row's sum is bitwise the one the main tile gives it (there its other
    # experts add affinity 0 x D = +-0 to it, in the same order)
    def body_hot(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        if stream:
            load_hot(0)
        nisa.dma_copy(dst=tk, src=tokh.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=kpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        tile_gather()
        if do_compute:  # h_p's per-row scales: c_gu A and aff c_dn, the products tile_setup forms for it (bitwise)
            nisa.tensor_tensor(dst=a8, data1=afr[:, p * NE:(p + 1) * NE], data2=ohp, op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=affh, op=nl.add, data=a8, axis=1)
            nisa.tensor_scalar(dst=cgAh, data=cgh, op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
            nisa.tensor_scalar(dst=scdh, data=cdh, op0=nl.multiply, operand0=affh, engine=vec)
        compute(0, cgAh if do_compute else None, scdh if do_compute else None, True)
        nisa.dma_copy(dst=ctab.ap(pattern=[[H, R], [1, H]], offset=p * CR * H, scalar_offset=kpos, indirect_dim=0),
                      src=ysum, dge_mode=hw, engine=sync)

    if T > RU:  # T <= RU rows cannot overflow one pass: no register loop (and no basic-block boundary)
        if static_trips is not None:  # perf-sim builds only: k trips unrolled (hot trips when hot, else full)
            for i in range(static_trips):
                (body_hot if hot_on else body_full)(i)
        elif hot_on:  # the hot loop, then the fallback loop (one of them runs 0 trips)
            h_reg = nisa.register_alloc()
            nisa.register_load(dst=h_reg, src=nho)
            nl.fori_loop(0, h_reg, body_hot)
            f_reg = nisa.register_alloc()
            nisa.register_load(dst=f_reg, src=nfu)
            nl.fori_loop(0, f_reg, body_full)
        else:
            n_reg = nisa.register_alloc()
            nisa.register_load(dst=n_reg, src=nit)
            nl.fori_loop(0, n_reg, body_full)

    # ---- 4. y = U_0 row + U_1 row (fp32), rounded once (+ the shared slice, rounded once more); this program's rows
    if nprog > 1:
        nisa.core_barrier(data=ctab, cores=(0, 1))
    g1 = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
    yo = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        gs = (ysum, g1)
        for q in range(nprog):
            nisa.dma_copy(dst=gs[q][0:n, :], src=ctab.ap(pattern=[[H, n], [1, H]], offset=0,
                                                          vector_offset=inv[m][q][0:n, 0:1], indirect_dim=0))
        if nprog > 1:
            nisa.tensor_tensor(dst=yo[0:n, :], data1=ysum[0:n, :], data2=g1[0:n, :], op=nl.add, engine=vec)
        else:
            nisa.tensor_copy(dst=yo[0:n, :], src=ysum[0:n, :], engine=vec)
        if sh is not None:  # bf16(routed + shared), the torch path's cast / add
            nisa.tensor_tensor(dst=yo[0:n, :], data1=yo[0:n, :], data2=shy[0:n, m, :], op=nl.add, engine=vec)
        nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=yo[0:n, :], dge_mode=hw, engine=sync if m % 2 == 0 else actq)
    if dbg:
        return y_out, ids_out, dbg_out
    return y_out, ids_out


# ---- entry points. libtorch_neuronx_lite keys its NKI NEFF cache on the entry's file, qualname, source and shapes,
# not on closure values: `make_entry` gives every variant and in-region instance its own qualname (the device rule:
# same-shaped kernels sharing a qualname in one NEFF corrupt outputs)
def make_entry(name: str, routes: bool = False, fill: bool = True, shared: bool = True, wlay: str = "r1",
               hot: bool = False, dbg: bool = False, ablate=None, static_trips=None, nslot: int = NSLOT):
    """The v2g entry `name` (its __name__ / __qualname__). Positional operands, in order:
      - router (routes False): x, [fidx], gate_t, e0, w_gu, c_gu, w_dn, c_dn, [sh_gt, sh_dn];
      - routes: x, [fidx], tid, tw, e0, w_gu, c_gu, w_dn, c_dn (no shared slice);
    fidx present iff fill, sh_gt / sh_dn iff shared. -> (y, ids) (+ dbg [nprog, DBG_W] when dbg)."""
    assert not (routes and shared), "the shared slice rides on the router entry"
    kw = dict(wlay=wlay, hot=hot, dbg=dbg, ablate=ablate, static_trips=static_trips, nslot=nslot)
    if not routes and fill and shared:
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
    "g2": dict(fill=False, shared=False, wlay="v2"),      # v2 itself (+ sink rows on both programs): the ablations' base
    "g2_dma": dict(fill=False, shared=False, wlay="v2", ablate="dma"),
    "g2_pe": dict(fill=False, shared=False, wlay="v2", ablate="pe"),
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


def args(x, op: dict, fidx=None, sh=None, topk_w=None, topk_ids=None) -> list:
    """The entries' positional operands (host or device tensors) for make_entry's order; op: the
    `moe_decode_fused.fused_operands` dict (wlay "r1") or `v2_operands` ("v2"); sh: (sh_gt, sh_dn)."""
    import torch

    out = [x] + ([fidx] if fidx is not None else [])
    if topk_ids is None:
        out.append(op["gate_t"])
    else:
        out += [topk_ids.to(torch.int32).contiguous(), topk_w.float().contiguous()]
    out += [op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"]]
    if sh is not None:
        out += list(sh)
    return out


def schedule(topk_ids, expert_start: int, EL: int, hot: bool = True, nprog: int = 2, topk_w=None) -> dict:
    """Host model of the kernel's schedule (the dbg entries' row): per program q (experts e = nprog k + q) n_q (rows
    with a local expert of parity q), and with hot: the hot expert h_q (local id; argmax of the experts' row counts,
    ties to the lowest k), n_A,q (rows with a non-hot expert of q), the hot / full trip counts (hot trips when every
    n_A,q <= 128, else full trips; max_q ceil(n_q / 128) - 1 either way). topk_w: rows with weight 0 are not members
    (affinity 0). -> dict(n, nA, h, hot_trips, full_trips, dbg: the DBG_W-wide row)."""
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
        return dict(n=n, nA=None, h=None, hot_trips=0, full_trips=trips,
                    dbg=n + [-1] * (2 * nprog) + [0, trips])
    cnt = mem.sum(0)
    h, nA = [], []
    for q in range(nprog):
        key = [int(cnt[nprog * k + q]) * PMAX - k for k in range(NE)]
        k = max(range(NE), key=lambda i: key[i])
        h.append(nprog * k + q)
        others = [nprog * i + q for i in range(NE) if i != k]
        nA.append(int(mem[:, others].any(1).sum()))
    fb = max(nA) > PMAX
    hot_t, full_t = (0, trips) if fb else (trips, 0)
    return dict(n=n, nA=nA, h=h, hot_trips=hot_t, full_trips=full_t, dbg=n + nA + h + [hot_t, full_t])
