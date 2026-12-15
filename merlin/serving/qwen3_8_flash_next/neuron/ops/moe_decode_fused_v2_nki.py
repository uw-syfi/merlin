"""Fused decode MoE layer v2 of one EP rank (plan 65): router, exact top-10 and the rank's FP8 x8pc experts in ONE
kernel on the LNC2 grid for T <= 512 world-gathered rows, with a cost that does not grow with T (the expert loop is
static: every program runs the same 8 experts whatever the batch). Plan 50's round-1 kernel (moe_decode_fused_r1_nki,
T <= 256, the served control) keeps its own file. Wrappers, operand layout and host emulation: moe_decode_fused.py.

Inputs (HBM): x [T, H] bf16 (T even, T / 2 <= 256), the router weight transposed gate_t [H, E] bf16 (or, for the
routes-in entries, the top-10 ids tid [T, 10] int32 and weights tw [T, 10] fp32), e0 [1, 1] int32 (expert_start), and
the rank's E_L experts in the v2 layout (moe_decode_fused.v2_operands: the x8pc bytes of fp8_dynamic.pc_weights, laid
out partition-major so that each SBUF partition's share of an expert is ONE contiguous run): w_gu [E_L, 128 KH 2I]
e4m3 (element (q, k, n) = row k 128 + q of [gate I | up I]), w_dn [E_L, 128 KD H] e4m3 (element (q, k, n) = row
k 128 + q of the down matrix), c_gu [E_L, 2I/128] and c_dn [E_L, H/128] fp32.
Outputs: y [T, H] bf16 (the rank's routed sum, rounded once from fp32) and ids [T, 10] int32 (the top-10 global ids).

1. Routing (program p: rows p T/2 .. (p+1) T/2 - 1, in tiles of <= 128 rows): plan 50 round 1's math unchanged, so the
   top-10 ids are bitwise round 1's and the XLA router's (|x| max -> A = token_scale, q8(x / A) rows to a shared
   scratch, BF16 x^T by PE transposes, fp32 logits over the K-tiles in order, top-10 by two max8 / match_replace8
   rounds, fp32 softmax); the router weight is read once per program (held in SBUF for both row tiles). The dense
   affinities go to a shared table in parity-major column order (column q E_L/2 + k = expert 2 k + q) with A last.
2. Schedule (both programs, the same data): per row the membership of each program's experts (any affinity != 0 among
   the experts of parity q), the members' ascending list U_q (GpSimd nonzero_with_count) and its length n_q, and
   for this program's output rows the position of each row in U_0 and U_1 (an exact PE prefix count) or the zero row.
3. Expert pass, program p (experts e = 2 j + p, j = 0..E_L/2 - 1, a static loop): ONE token tile of up to 128 rows =
   U_p[0:128] (pads: token T, the zero sink row) is gathered once (q8 rows and their affinity rows) and transposed
   once (FP8 PE transposes); every expert of the parity runs on the whole tile (rows stationary, so the PE and
   ACT / DVE work per expert is the same at 7 rows or 128), and each row's fp32 running sum stays in SBUF: y += D
   (aff c_dn) at the down projection's evacuation, a row's experts in ascending id (affinity 0 adds exactly 0).
   Weights stream on the two hardware DGE queues (Sync / Scalar), `nslot` experts ahead, the first ones issued at
   kernel entry (static addresses: they do not wait for the router). The sums go to the program's compact table
   (row = position in U_p). `ntu` (1 or 2, static) token tiles per pass: with 2, each expert's resident weights
   serve U_p[0:256] (twice the PE work per pass). Overflow (n_p > 128 ntu, e.g. concentrated routing): one register
   loop over the further list entries, max over both programs of ceil(n_q / (128 ntu)) - 1 trips (0 in normal
   batches; computed identically on both programs, so their trip counts are equal), each a full expert pass (the
   weights streamed again) on the next 128 ntu list entries.
4. Combine: one core_barrier, then each program gathers, for its output rows, the row of U_0's and of U_1's compact
   table (or the zero row), adds them (fp32) and rounds once to BF16.

A live row's output is bitwise independent of the batch around it: its sum is its own row of one tile, over its own
experts in a fixed order (program 0's parity, then program 1's), whatever tile or position it lands in (no expert
schedule, no partial read-modify-write). Every DMA stays at oob_mode error (in-bounds sink rows; plan 45's j198 /
j200 finding). LNC2: one basic block per program before the overflow loop, identical trip counts, and no
program-dependent scalar immediates (else neuronx-cc gives each core its own copy of the shared scratch: j247 /
j251; program ids enter through access-pattern offsets only; the CPU compile test checks the NEFF). Engines: no
integer copy or tensor_scalar on ScalarE (NCC_IINAR001); one accumulation group per PSUM bank at offset 0; transposes
and matmuls in separate PSUM tiles (NCC_IGCA074); PSUM tiles allocated where they are used (NCC_IBIR092). No abs_max
reductions (the simulator returns the signed value): |.| on ScalarE, then a max. FP8 transposes write PSUM with an
element step of 2.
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


def _chunks(n: int, step: int = PSUM_FMAX) -> list:
    """(start, size) of the PSUM-bank-wide column chunks of an n-wide output."""
    return [(c, min(step, n - c)) for c in range(0, n, step)]


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _v2(x, gate_t, tid_in, tw_in, e0, w_gu, c_gu, w_dn, c_dn, nslot=NSLOT, dbg=False, ntu=1, wlay="v2"):
    T, H = x.shape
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
    NU = min(ntu, NT)  # token tiles per expert pass (static: each expert's weights serve NU tiles once resident)
    RU = NU * PMAX  # list entries per pass
    NTP = _cdiv(NT, NU)  # passes at most
    RLP = NTP * RU  # list slots per group (pads past n_q: PADT)
    LW = RLP + 1  # one list row: RLP slots and the count
    EW = EL + 1  # one affinity row: E_L affinities (parity-major) and A
    PADT = T  # pad token: the zero sink row of the q8 rows and of the affinity table
    CR = RLP + 1  # rows of one program's compact table: the list slots and the zero row
    ZROW = RLP
    R = PMAX
    routes = gate_t is None
    E = 0 if routes else gate_t.shape[1]
    kernel_assert(nprog <= 2, "the LNC2 grid at most")
    kernel_assert(0 < T <= MAX_T and T % nprog == 0 and TH <= 2 * PMAX,
                  f"moe_decode_fused_v2 needs T <= {MAX_T} rows (T / 2 <= 256), got {T}")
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
    kernel_assert(ntu in (1, 2), f"ntu {ntu} not supported")
    kernel_assert(wlay in ("v2", "r1"), f"weight layout {wlay} not supported")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    i32 = nl.int32
    u32 = nl.uint32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    hw = nisa.dge_mode.hwdge
    # every write into the HBM scratch and every non-indirect read of it on the hardware DGE queues (round 1's form,
    # proven on the device). j247: with those DMAs on the software DGE (dbc2b37), the two programs read different
    # affinity tables after the core_barrier on the device (their n_q / trip counts differed, wrong sums, and the
    # 60 s exec timeout when the trip counts split), while the simulator passed. Only the vector_offset gathers
    # (indirect: software DGE by necessity, as in round 1) read the scratch on GpSimd's queue.
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec = nisa.engine.vector
    pe = nisa.engine.tensor

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=i32, buffer=nl.shared_hbm)
    dbg_out = nl.ndarray((nprog, 4), dtype=i32, buffer=nl.shared_hbm) if dbg else None
    # shared scratch (each program writes its own rows, then a core_barrier)
    xq_h = nl.ndarray((T + 1, H), dtype=fp8, buffer=nl.shared_hbm)  # q8(x / A); sink row T = 0
    affd = nl.ndarray((RL + 1, EW), dtype=f32, buffer=nl.shared_hbm)  # aff (parity-major) | A; rows T.. RL = 0
    ctab = nl.ndarray((nprog * CR, H), dtype=f32, buffer=nl.shared_hbm)  # program q's sums at rows q CR + position
    tokh = nl.ndarray((LW, 1), dtype=i32, buffer=nl.private_hbm)  # this program's list U_p and its count

    # ---- weights: slot s holds expert j's gate/up [128, KH, 2I] and down [128, KD, H] (one contiguous run per
    # partition and per DMA: the v2 layout)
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
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        for h2 in range(2):
            nisa.dma_copy(dst=xr[0:n, m, h2 * (H // 2):(h2 + 1) * (H // 2)],
                          src=x[r0:r0 + n, h2 * (H // 2):(h2 + 1) * (H // 2)], dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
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
    if p == 0:  # the shared scratch's sink rows (read by pad slots after the barrier)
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
    # lists: group q's membership row on partition 16 q (GpSimd core q), nonzero_with_count (pads: PADT)
    NP16 = 16 * nprog
    st = nl.ndarray((PMAX, NP16), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=st, value=0.0)
    pm = nl.ndarray((NP16, RL), dtype=bf16, buffer=nl.psum)
    for c in range(NT):
        n = rows_of[c]
        for q in range(nprog):
            nisa.tensor_copy(dst=st[0:n, 16 * q:16 * q + 1], src=memb[0:n, c, q:q + 1], engine=vec)
        nisa.nc_transpose(dst=pm[:, c * PMAX:c * PMAX + n], data=st[0:n, :], engine=pe)
    mT = nl.ndarray((NP16, RLP), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mT, value=0.0)
    nisa.tensor_copy(dst=mT[:, 0:T], src=pm[:, 0:T], engine=vec)
    lst = nl.ndarray((NP16, LW), dtype=i32, buffer=nl.sbuf)
    nisa.memset(dst=lst, value=PADT)
    nisa.nonzero_with_count(dst=lst, src=mT, index_offset=0, padding_val=PADT)
    nisa.dma_copy(dst=tokh.ap(pattern=[[LW, 1], [1, LW]], offset=0), src=lst[16 * p:16 * p + 1, :], dge_mode=hw,
                  engine=sync)
    # my output rows' positions in U_q: inv = q CR + #{members of U_q before the row} (members) or q CR + ZROW,
    # by exact PE prefix counts (L[i, j] = row 128 c + i before row R0 + 128 m + j <=> j - i + R0 > 128 (c - m))
    # program-independent immediates. neuronx-cc gives the two LNC2 programs ONE buffer for an internal shared_hbm
    # tensor only when it matches their allocations, and it did not when their scalar immediates differed (the prefix
    # masks' thresholds held -R0): each core got its own affd / ctab (the NEFF's sg01 def.json listed its own _mem_*
    # for them), so neither program saw the other's rows (j247 / j251: each program's n_q = its own half's). R0 now
    # comes from an iota column picked by an access-pattern offset, and both programs run the same tile list.
    li = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # j - i + R0 on partition i
    nisa.iota(dst=li, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
    r0t = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)  # column q: q TH
    nisa.iota(dst=r0t, pattern=[[TH, nprog]], offset=0)
    nisa.tensor_scalar(dst=li, data=li, op0=nl.add, operand0=r0t[:, p:p + 1], engine=vec)
    lmask = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    mxm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
    memm = nl.ndarray((PMAX, NRT, nprog), dtype=f32, buffer=nl.sbuf)
    cum = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
    invf = nl.ndarray((PMAX, nprog), dtype=f32, buffer=nl.sbuf)
    inv = [[nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(nprog)] for _ in range(NRT)]
    for m in range(NRT):
        n = rows_m[m]
        for q in range(nprog):
            nisa.tensor_reduce(dst=mxm[0:n, m, q:q + 1], op=nl.maximum, data=affA[0:n, m, q * NE:(q + 1) * NE],
                               axis=1)
        nisa.tensor_scalar(dst=memm[0:n, m, :], data=mxm[0:n, m, :], op0=nl.greater, operand0=0.0, engine=vec)
        pinv = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
        for ci, c in enumerate(range(NT)):  # every tile (a tile after my rows masks to 0): the same on both programs
            nisa.tensor_scalar(dst=lmask, data=li, op0=nl.greater, operand0=float(PMAX * (c - m)), engine=vec)
            nisa.nc_matmul(dst=pinv[0:n, 0:nprog], stationary=lmask[0:rows_of[c], 0:n],
                           moving=memb[0:rows_of[c], c, :], accumulate=ci > 0)
        nisa.tensor_copy(dst=cum[0:n, :], src=pinv[0:n, 0:nprog], engine=vec)
        for q in range(nprog):  # (cum - ZROW) mem + ZROW + q CR (exact: < 2^24)
            nisa.scalar_tensor_tensor(dst=invf[0:n, q:q + 1], data=cum[0:n, q:q + 1], op0=nl.subtract,
                                      operand0=float(ZROW), op1=nl.multiply, operand1=memm[0:n, m, q:q + 1])
            nisa.tensor_scalar(dst=invf[0:n, q:q + 1], data=invf[0:n, q:q + 1], op0=nl.add,
                               operand0=float(ZROW + q * CR), engine=vec)
            nisa.tensor_copy(dst=inv[m][q][0:n, :], src=invf[0:n, q:q + 1], engine=vec)
    if dbg:  # n_0, n_1 and the trip count, as this program computed them
        dbf = nl.ndarray((1, 4), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=dbf, value=-1.0)
        nisa.tensor_copy(dst=dbf[0:1, 0:nprog], src=cnt, engine=vec)
        nisa.tensor_copy(dst=dbf[0:1, 3:4], src=nit_f, engine=vec)
        dbi = nl.ndarray((1, 4), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=dbi, src=dbf, engine=vec)
        nisa.dma_copy(dst=dbg_out[p:p + 1, 0:4], src=dbi, dge_mode=hw, engine=sync)

    # ---- 3. expert passes
    # per token tile u of a pass: its list entries, (x / A)^T, scales, temporaries and fp32 running sums
    tk = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(NU)]
    xr8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    afr = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)
    xq = [nl.ndarray((PMAX, KH, R), dtype=fp8, buffer=nl.sbuf) for _ in range(NU)]  # (x / A)^T in E4M3
    cgA = [nl.ndarray((PMAX, NE, C2), dtype=f32, buffer=nl.sbuf) for _ in range(NU)]  # c_gu A per row
    scd = [nl.ndarray((PMAX, NE, KH), dtype=f32, buffer=nl.sbuf) for _ in range(NU)]  # aff c_dn per row
    hg = [nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf) for _ in range(NU)]
    hq = [nl.ndarray((PMAX, I), dtype=bf16, buffer=nl.sbuf) for _ in range(NU)]  # h in BF16
    hT = [nl.ndarray((PMAX, KD, R), dtype=bf16, buffer=nl.sbuf) for _ in range(NU)]
    ysum = [nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf) for _ in range(NU)]  # tile 0's: later the combine
    kpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # list offset of the overflow loop's tile
    nisa.memset(dst=kpos, value=0)
    gu_ch = _chunks(2 * I)
    dn_ch = _chunks(H)
    XTG = min(KH, 2048 // (2 * R))
    WT = 2 * XTG * R  # FP8 transpose PSUM tile (2-byte slots)

    def tile_setup(u):
        """Tile u's rows (tk[u]): q8 rows and affinity rows gathered once, (x / A)^T once, per-row scales."""
        nisa.dma_copy(dst=xr8[:, 0:H], src=xq_h.ap(pattern=[[H, R], [1, H]], offset=0, vector_offset=tk[u][:, 0:1],
                                                   indirect_dim=0))
        nisa.dma_copy(dst=afr[:, 0:EW], src=affd.ap(pattern=[[EW, R], [1, EW]], offset=0,
                                                    vector_offset=tk[u][:, 0:1], indirect_dim=0))
        for q0 in range(0, KH, XTG):
            pt = nl.ndarray((PMAX, WT), dtype=fp8, buffer=nl.psum)
            g = min(XTG, KH - q0)
            for jj in range(g):  # FP8 transpose mode writes PSUM with an element step of 2
                nisa.nc_transpose(dst=pt.ap(pattern=[[WT, PMAX], [2, R]], offset=2 * jj * R),
                                  data=xr8[:, (q0 + jj) * PMAX:(q0 + jj + 1) * PMAX], engine=pe)
            src = pt.ap(pattern=[[WT, PMAX], [2 * R, g], [2, R]], offset=0)
            if (q0 // XTG) % 2 == 0:
                nisa.tensor_copy(dst=xq[u][:, q0:q0 + g, :], src=src, engine=vec)
            else:
                nisa.activation(dst=xq[u][:, q0:q0 + g, :], op=nl.copy, data=src)
        nisa.tensor_scalar(dst=cgA[u].reshape((PMAX, NE * C2)), data=cg_all.reshape((PMAX, NE * C2)),
                           op0=nl.multiply, operand0=afr[:, EL:EW], engine=vec)
        nisa.tensor_tensor(dst=scd[u], data1=cd_all,
                           data2=afr[:, p * NE:(p + 1) * NE].expand_dim(2).broadcast(2, KH), op=nl.multiply,
                           engine=vec)

    def compute(j, s, u):
        """Expert j of this program on token tile u: y_u (+)= D (aff c_dn)."""
        ps_gu = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))]
        for k2 in range(KH2):  # rows stationary [128, 2, R], weights moving [128, 2, <=512] (double_row)
            for q, (n0, nq) in enumerate(gu_ch):
                nisa.nc_matmul(dst=ps_gu[q][:, 0:nq], stationary=xq[u][:, 2 * k2:2 * k2 + 2, :],
                               moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)
        for b in range(KD):  # g = silu(G c A) (ScalarE), h = (U c A) g (Vector, BF16), 128 columns at a time
            cgate, cup = b * PMAX, I + b * PMAX
            pg = ps_gu[cgate // PSUM_FMAX][:, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
            pu = ps_gu[cup // PSUM_FMAX][:, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
            blk = slice(b * PMAX, (b + 1) * PMAX)
            nisa.activation(dst=hg[u][:, blk], op=nl.silu, data=pg, scale=cgA[u][:, j, b:b + 1])
            nisa.scalar_tensor_tensor(dst=hq[u][:, blk], data=pu, op0=nl.multiply,
                                      operand0=cgA[u][:, j, KD + b:KD + b + 1], op1=nl.multiply,
                                      operand1=hg[u][:, blk])
        ps_h = nl.ndarray((PMAX, KD * R), dtype=bf16, buffer=nl.psum)
        for it in range(KD):
            nisa.nc_transpose(dst=ps_h[:, it * R:(it + 1) * R], data=hq[u][:, it * PMAX:(it + 1) * PMAX], engine=pe)
        nisa.activation(dst=hT[u], op=nl.copy, data=ps_h.reshape((PMAX, KD, R)))
        for q, (n0, nq) in enumerate(dn_ch):  # h rows stationary, the weights moving 512 columns at a time
            pd = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
            for it in range(KD):
                nisa.nc_matmul(dst=pd[:, 0:nq], stationary=hT[u][:, it, :], moving=dn_sb[s][:, it, n0:n0 + nq],
                               accumulate=it > 0)
            for b in range(nq // PMAX):
                hb = n0 // PMAX + b
                ysl = ysum[u][:, hb * PMAX:(hb + 1) * PMAX]
                if j == 0:
                    nisa.tensor_scalar(dst=ysl, data=pd[:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                       operand0=scd[u][:, j, hb:hb + 1], engine=vec)
                else:
                    nisa.scalar_tensor_tensor(dst=ysl, data=pd[:, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                              operand0=scd[u][:, j, hb:hb + 1], op1=nl.add, operand1=ysl)

    def expert_pass(preloaded):
        """Every expert of this program on the pass's NU tiles (each expert's weights loaded once)."""
        if not preloaded:
            for s in range(nslot):
                load(s, s)
        for j in range(NE):
            for u in range(NU):
                compute(j, j % nslot, u)
            if j + nslot < NE:
                load(j + nslot, j % nslot)

    # main pass: U_p[0:RU]
    for u in range(NU):
        nisa.dma_copy(dst=tk[u], src=tokh.ap(pattern=[[1, R], [1, 1]], offset=u * R), dge_mode=hw,
                      engine=sync if u % 2 == 0 else actq)
        tile_setup(u)
    expert_pass(preloaded=True)
    for u in range(NU):
        nisa.dma_copy(dst=ctab[p * CR + u * R:p * CR + (u + 1) * R, 0:H], src=ysum[u], dge_mode=hw,
                      engine=sync if u % 2 == 0 else actq)
    nisa.dma_copy(dst=ctab[p * CR + ZROW:p * CR + ZROW + 1, 0:H], src=zrow, dge_mode=hw, engine=actq)

    # overflow: U_p[RU (i + 1) ..], max over the groups of ceil(n_q / RU) - 1 trips (pads: the zero sink row)
    if T > RU:
        n_reg = nisa.register_alloc()
        nisa.register_load(dst=n_reg, src=nit)

    def body(_):
        nisa.tensor_scalar(dst=kpos, data=kpos, op0=nl.add, operand0=RU, engine=vec)
        for u in range(NU):
            nisa.dma_copy(dst=tk[u], src=tokh.ap(pattern=[[1, R], [1, 1]], offset=u * R, scalar_offset=kpos,
                                                 indirect_dim=0), dge_mode=hw, engine=sync if u % 2 == 0 else actq)
            tile_setup(u)
        expert_pass(preloaded=False)
        for u in range(NU):
            nisa.dma_copy(dst=ctab.ap(pattern=[[H, R], [1, H]], offset=(p * CR + u * R) * H, scalar_offset=kpos,
                                      indirect_dim=0), src=ysum[u], dge_mode=hw, engine=sync if u % 2 == 0 else actq)

    if T > RU:  # T <= RU rows cannot overflow one pass: no register loop (and no basic-block boundary)
        nl.fori_loop(0, n_reg, body)

    # ---- 4. y = U_0 row + U_1 row (fp32), rounded once; this program's rows
    if nprog > 1:
        nisa.core_barrier(data=ctab, cores=(0, 1))
    g1 = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
    yo = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    for m in range(NRT):
        n, r0 = rows_m[m], R0 + m * PMAX
        gs = (ysum[0], g1)
        for q in range(nprog):
            nisa.dma_copy(dst=gs[q][0:n, :], src=ctab.ap(pattern=[[H, n], [1, H]], offset=0,
                                                          vector_offset=inv[m][q][0:n, 0:1], indirect_dim=0))
        if nprog > 1:
            nisa.tensor_tensor(dst=yo[0:n, :], data1=ysum[0][0:n, :], data2=g1[0:n, :], op=nl.add, engine=vec)
        else:
            nisa.tensor_copy(dst=yo[0:n, :], src=ysum[0][0:n, :], engine=vec)
        nisa.dma_copy(dst=y_out[r0:r0 + n, 0:H], src=yo[0:n, :], dge_mode=hw, engine=sync if m % 2 == 0 else actq)
    if dbg:
        return y_out, ids_out, dbg_out
    return y_out, ids_out


# ---- entry points. libtorch_neuronx_lite keys its NKI NEFF cache on the entry's file, qualname, source and shapes,
# not on closure values: `make_entry` gives each in-region instance its own qualname (moe_decode_fused.v2_kernel:
# layer mod 4 and the MTP passes, with a source hash), so two launches in one region never share a NEFF entry.
def make_entry(kind: str, name: str, nslot: int = NSLOT, ntu: int = 1, wlay: str = "v2"):
    """kind "router" (x, gate_t, e0, w_gu, c_gu, w_dn, c_dn) -> (y, ids); "routes" (x, tid, tw, e0, ...) -> (y, ids);
    "dbg" (router) -> (y, ids, dbg [nprog, 4]: n_0, n_1, -1, trips per program); "dbg_routes". ntu: token tiles per
    expert pass (1: 128 list entries per pass; 2: 256, twice the PE work per pass, fewer overflow trips)."""
    if kind == "router":
        def moe_dec_v2(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2(x, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, nslot=nslot, ntu=ntu, wlay=wlay)
    elif kind == "routes":
        def moe_dec_v2(x, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2(x, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn, nslot=nslot, ntu=ntu, wlay=wlay)
    elif kind == "dbg":
        def moe_dec_v2(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2(x, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, nslot=nslot, dbg=True, ntu=ntu, wlay=wlay)
    elif kind == "dbg_routes":
        def moe_dec_v2(x, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
            return _v2(x, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn, nslot=nslot, dbg=True, ntu=ntu, wlay=wlay)
    else:
        raise ValueError(kind)
    moe_dec_v2.__name__ = moe_dec_v2.__qualname__ = name
    return moe_dec_v2


ENTRIES = {"v2": make_entry("router", "moe_dec_v2"), "v2_routes": make_entry("routes", "moe_dec_v2_routes"),
           "v2_dbg": make_entry("dbg", "moe_dec_v2_dbg"), "v2_dbg_routes": make_entry("dbg_routes", "moe_dec_v2_dbgr"),
           "v2_s3": make_entry("router", "moe_dec_v2_s3", nslot=3), "v2n2": make_entry("router", "moe_dec_v2n2", ntu=2),
           "v2n2_routes": make_entry("routes", "moe_dec_v2n2_routes", ntu=2),
           "v2n2_dbg": make_entry("dbg", "moe_dec_v2n2_dbg", ntu=2),
           "v2n2_dbg_routes": make_entry("dbg_routes", "moe_dec_v2n2_dbgr", ntu=2),
           "v2r1": make_entry("router", "moe_dec_v2r1", wlay="r1"),
           "v2r1_dbg": make_entry("dbg", "moe_dec_v2r1_dbg", wlay="r1")}
