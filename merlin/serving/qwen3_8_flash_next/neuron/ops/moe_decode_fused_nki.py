"""Fused decode MoE layer of one EP rank (plan 50, round 2): router, exact top-10, the local tile schedule, row
gathers, FP8 experts (gate/up double_row, BF16 h x FP8 down: the "gu" numerics accepted in round 1) and the routed
sum in ONE kernel on the LNC2 grid, between the engine's all_gather(x) and reduce_scatter(y). Wrappers, host
emulation and references: moe_decode_fused.py; round 1 (the same-job control): moe_decode_fused_r1_nki.py. Not
served.

Inputs (HBM): x [T, H] bf16 (every row of the EP world after the all_gather; T even, T / nprog <= 128), valid [T, 1]
fp32 (1 = a live row, 0 = a padded row of the decode batch: its affinities are forced to exactly 0 by a predicated
copy, so it joins no expert list and its output row is exactly 0 whatever its x holds, NaN included; its ids are -1),
the router weight transposed gate_t [H, E] bf16 (or, for the routes-in entries, the top-10 ids tid [T, 10] int32 and
weights tw [T, 10] fp32), e0 [1, 1] int32 (expert_start), and the rank's E_L experts re-encoded per 128-row output
block (x8pc, fp8_dynamic.pc_weights): w_gu [E_L, H*2*I] e4m3 (row h of expert e = [gate I | up I]) with c_gu
[E_L, 2I/128] fp32, w_dn [E_L, I*H] e4m3 with c_dn [E_L, H/128] fp32.
Outputs: y [T, H] bf16 (the rank's routed sum, rounded once from fp32) and ids [T, 10] int32.

Round 2 against round 1 (j189: 454 us per layer at EP32, of which route + schedule 98 us and ~50 us per trip):
1. Router split by experts, not rows: each program loads all T rows and computes every row's activation scale A,
   x^T (BF16 PE transposes) and (x / A)^T = x^T (1 / A) rounded once to E4M3 (1 / A broadcast to every partition by
   one PE transpose per row tile: no FP8 transposes, no q8(x) exchange); it holds only its half of gate_t (E / 2
   columns, two DMAs at the start) and its per-half top-10 (two max8 / nc_match_replace8 rounds) goes to a small
   shared scratch, ONE core_barrier, and each program merges the two halves' candidates (top-10 of 20, positions ->
   ids by nc_n_gather) for every row: the exact top-10 (the global top-10 lies in the union of the halves' top-10s),
   the softmax over the 10 in fp32, the dense affinities in SBUF. One barrier instead of two, no affinity round trip.
2. The schedule (tiles per expert, positions, per-program counts) comes from the affinities first, so the first
   tile's expert is fetched and its 4.9 MB of weights stream on the HW queues while the token lists are built
   (GpSimd nonzero_with_count; lists written and the first tile's lists read on the software DGE queue).
3. The expert tiles take their (x / A)^T columns from the SBUF copy by GpSimd nc_n_gather (indices k T + token,
   formed on GpSimd from a clamped-token list), not by a row gather and KH PE transposes per tile; one vector-offset
   gather per tile fetches (aff, A) from a pair table (row t E_L + e).
4. Weights on the two hardware DGE queues only: gate/up and down each split in K halves over the Sync and Scalar
   queues (round 1 streamed the down matrix through GpSimd's software DGE, which also carried every gather).
5. Tile counts: both programs compute n = ceil(A / 2) tiles (positions p + 2 i), a loop of two-tile trips plus a
   one- or two-tile tail selected by 0/1-trip loops, with the same trip counts on both programs (j199: programs
   whose dynamic loops ran different total trip counts hung at the loop-exit barriers); at most one pad tile, on
   program 1 under program 0's last tile (round 1 always ran whole trips: up to three pad tiles per rank loading
   expert 0's 4.9 MB and running its matmuls).
6. Gate/up one PSUM bank at a time (bank-outer), so silu and h of a 128-column block start as soon as its gate and up
   columns are summed, under the remaining matmuls.
7. The fp32 partial's zero fill rides the software DGE queue at the start (off the router's HW-queue loads; the
   "nozero" ablation times what is left of it); phase 4 adds the partials in four column chunks.
The routed sum is unchanged: per program, tiles gather their rows' running sums from the program's fp32 partial (ahead
of the next tile's GpSimd work) and scatter them back (vector-offset DMAs), then one core_barrier and the two
partials are added and rounded once.

Diagnostics (column 0 of y a live sink): stage "route" (router, schedule, lists), "p1" (phase 1), the null entry;
"nozero" (no zero fill, wrong result); routes-in trip ablations: mode "dma" (every DMA of a trip, no compute) and
"pe" (no per-tile weight DMA: the weights are loaded once, every compute instruction runs).

Every DMA stays at oob_mode error (plan 45's j198 / j200 finding: stores that rely on oob_mode.skip fault the
sequencer after enough earlier kernels in a process): list pads are token T, the sink row of each program's partial
(T + 1 rows; its scatters land there, phase 4 never reads it), their pair index is the pair table's zero sink row
T E_L, and their (x / A)^T columns come from token T - 1 (finite or not, they stay in the pad rows).

Engines: no integer copy or tensor_scalar on ScalarE (NCC_IINAR001); one accumulation group per PSUM bank at offset 0
(single-pass outputs may share a bank); transposes and matmuls in separate PSUM tiles (NCC_IGCA074); loop PSUM tiles
allocated in the loop body (NCC_IBIR092); shared HBM scratch allocated outside the loop. No abs_max reductions (the
simulator returns the signed value): |.| on ScalarE, then a max. FP8 transposes write PSUM with an element step of 2.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import DR, token_scales

PMAX = 128  # partitions; the FP8 block edge
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
TOP_K = 10
ROWS = 32  # rows per expert tile (decode: <= 13 rows per local expert at EP32 under real routes, j165)
TRG = 8  # transposes of 128 rows per PSUM tile (BF16: [128, 8, 128]; E4M3 with its step 2: the same bank)
GRP = 8  # experts per nonzero_with_count (GpSimd cores, partitions 0, 16, .., 112)
MAX_T = 2 * PMAX
NEG = -3.0e38


def _chunks(n: int, step: int = PSUM_FMAX) -> list:
    """(start, size) of the PSUM-bank-wide column chunks of an n-wide output."""
    return [(c, min(step, n - c)) for c in range(0, n, step)]


def _count_less(dst, thr, val, vec):
    """dst [1, 1] = #{i : thr[0, i] < val} (fp32; thr [1, n] fp32, val [1, 1])."""
    cmp = nl.ndarray(thr.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cmp, data=thr, op0=nl.less, operand0=val, engine=vec)
    nisa.tensor_reduce(dst=dst, op=nl.add, data=cmp, axis=1)


def _fused(x, valid, gate_t, tid_in, tw_in, e0, w_gu, c_gu, w_dn, c_dn, stage="full", mode="full", zero=True):
    T, H = x.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    KH, KD = H // PMAX, I // PMAX
    KH2 = KH // 2
    KDa = (KD + 1) // 2  # down K-tiles on the Scalar queue (the rest on the Sync queue)
    C2 = 2 * KD
    TH = T // nprog  # output rows of this program
    R0 = p * TH
    NT = (T + PMAX - 1) // PMAX  # row tiles
    RL = NT * PMAX  # list slots per expert
    LW = RL + 1  # one list row: RL slots and the count
    G = EL // GRP
    R = ROWS
    NJ = RL // R  # tiles per expert at most
    AMAX = min(EL * NJ, EL + (T * min(TOP_K, EL) + R - 1) // R)  # tiles at most: sum_e ceil(c_e / R) <= E_L + P / R
    NB = AMAX + 2 * nprog  # schedule positions the loop may fetch
    NI = (NB + nprog - 1) // nprog + 1  # per-program tile thresholds
    PADT = T  # pad token: the sink row of every row operand (every DMA stays at oob_mode error)
    PR = T + 1  # rows of one program's partial: T rows and the sink row
    routes = gate_t is None
    E = 0 if routes else gate_t.shape[1]
    EH = E // nprog  # router columns of this program
    kernel_assert(nprog <= 2, "the LNC2 grid at most")
    kernel_assert(0 < T <= MAX_T and T % nprog == 0 and TH <= PMAX, f"moe_decode_fused needs T <= {MAX_T}, got {T}")
    kernel_assert(tuple(valid.shape) == (T, 1), f"valid must be [T, 1], got {tuple(valid.shape)}")
    kernel_assert(H % (2 * PMAX) == 0 and I % PMAX == 0 and H % (4 * PMAX) == 0, f"H {H} / I {I} not supported")
    kernel_assert(routes or (tuple(gate_t.shape) == (H, E) and E % nprog == 0 and TOP_K < EH <= PSUM_FMAX),
                  "gate_t must be [H, E] with TOP_K < E / nprog <= 512")
    kernel_assert(not routes or (tuple(tid_in.shape) == (T, TOP_K) and tuple(tw_in.shape) == (T, TOP_K)),
                  "tid / tw must be [T, 10]")
    kernel_assert(tuple(e0.shape) == (1, 1), f"e0 must be [1, 1], got {tuple(e0.shape)}")
    kernel_assert(EL % GRP == 0 and EL <= PMAX and 2 + 2 * NB <= PSUM_FMAX, f"E_L {EL} not supported")
    kernel_assert(RL % R == 0 and KH * T <= 8192, f"rows {R} / T {T} not supported")  # nc_n_gather source size
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    kernel_assert(tuple(c_gu.shape) == (EL, C2) and tuple(c_dn.shape) == (EL, KH),
                  f"scales must be [E_L, {C2}] / [E_L, {KH}], got {tuple(c_gu.shape)} / {tuple(c_dn.shape)}")
    kernel_assert(stage in ("full", "route", "p1") and mode in ("full", "dma", "pe"), f"{stage} / {mode}")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    i32 = nl.int32
    u32 = nl.uint32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    hw = nisa.dge_mode.hwdge
    sw = nisa.dge_mode.swdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, pool = nisa.engine.vector, nisa.engine.gpsimd
    rows_of = [min(PMAX, T - c * PMAX) for c in range(NT)]

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=i32, buffer=nl.shared_hbm)
    # shared scratch (both programs write disjoint rows, then pass a core_barrier)
    candh = nl.ndarray((nprog * T, 2 * TOP_K), dtype=f32, buffer=nl.shared_hbm)  # program q's half: vals | ids
    parts = nl.ndarray((nprog * PR, H), dtype=f32, buffer=nl.shared_hbm)  # program p's partial: rows p PR .. + T
    # private scratch (each program its own copy)
    afp = nl.ndarray((T * EL + 1, 2), dtype=f32, buffer=nl.private_hbm)  # pair t E_L + e: (aff, A); sink (0, 0)
    tok_h = nl.ndarray((G * PMAX * LW, 1), dtype=i32, buffer=nl.private_hbm)  # expert e's list: row 16 e
    tfa_h = nl.ndarray((G * PMAX * LW, 1), dtype=i32, buffer=nl.private_hbm)  # its pairs' rows in afp
    tkc_h = nl.ndarray((G * PMAX * LW, 1), dtype=u32, buffer=nl.private_hbm)  # its tokens clamped to T - 1
    sched = nl.ndarray((NB, 2), dtype=i32, buffer=nl.private_hbm)  # per position: (expert, list offset)

    yb = [nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    nisa.memset(dst=yb[0], value=0.0)
    if stage == "full" and zero:  # zero this program's partial and its sink row on the software DGE queue
        for c in range(NT):
            nisa.dma_copy(dst=parts[p * PR + c * PMAX:p * PR + c * PMAX + rows_of[c], 0:H],
                          src=yb[0][0:rows_of[c], :], dge_mode=sw)
        nisa.dma_copy(dst=parts[p * PR + T:p * PR + T + 1, 0:H], src=yb[0][0:1, :], dge_mode=sw)
    nisa.memset(dst=yb[1], value=0.0)

    # ---- 1. every row: x, scales, x^T (BF16) and (x / A)^T (E4M3); the router on this program's experts
    xa = nl.ndarray((PMAX, NT, H), dtype=bf16, buffer=nl.sbuf)
    for c in range(NT):
        for h2 in range(2):
            nisa.dma_copy(dst=xa[0:rows_of[c], c, h2 * (H // 2):(h2 + 1) * (H // 2)],
                          src=x[c * PMAX:c * PMAX + rows_of[c], h2 * (H // 2):(h2 + 1) * (H // 2)], dge_mode=hw,
                          engine=sync if h2 == 0 else actq)
    if not routes:  # this program's E / nprog router columns, whole (two DMAs, one per queue)
        gT = nl.ndarray((PMAX, KH, EH), dtype=bf16, buffer=nl.sbuf)
        for h2 in range(2):
            nisa.dma_copy(dst=gT[:, h2 * KH2:(h2 + 1) * KH2, :],
                          src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, KH2], [1, EH]],
                                        offset=h2 * KH2 * PMAX * E + p * EH),
                          dge_mode=hw, engine=sync if h2 == 0 else actq)
    e0b = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0b, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    vld = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)
    for c in range(NT):
        nisa.dma_copy(dst=vld[0:rows_of[c], c:c + 1], src=valid[c * PMAX:c * PMAX + rows_of[c], 0:1], dge_mode=hw,
                      engine=actq)
    if routes:
        tid_sb = nl.ndarray((PMAX, NT, TOP_K), dtype=i32, buffer=nl.sbuf)
        w10 = nl.ndarray((PMAX, NT, TOP_K), dtype=f32, buffer=nl.sbuf)
        for c in range(NT):
            n = rows_of[c]
            nisa.dma_copy(dst=tid_sb[0:n, c, :], src=tid_in[c * PMAX:c * PMAX + n, 0:TOP_K], dge_mode=hw,
                          engine=sync)
            nisa.dma_copy(dst=w10[0:n, c, :], src=tw_in[c * PMAX:c * PMAX + n, 0:TOP_K], dge_mode=hw, engine=actq)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0b, engine=vec)
    iota_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # 0 .. E_L - 1 on every row
    nisa.iota(dst=iota_e, pattern=[[1, EL]], offset=0)
    # padded rows: predicates (uint32) over the affinity and id columns
    inv = nl.ndarray((PMAX, NT), dtype=f32, buffer=nl.sbuf)
    pr_f = nl.ndarray((PMAX, NT, EL + TOP_K), dtype=f32, buffer=nl.sbuf)
    pr_u = nl.ndarray((PMAX, NT, EL + TOP_K), dtype=u32, buffer=nl.sbuf)
    zero_c = nl.ndarray((PMAX, EL + TOP_K), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zero_c, value=0.0)
    ab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    sca = nl.ndarray((PMAX, NT, 4), dtype=f32, buffer=nl.sbuf)  # amax, A, 1 / A, tmp
    for c in range(NT):
        n = rows_of[c]
        nisa.activation(dst=ab[0:n, :], op=nl.abs, data=xa[0:n, c, :])
        nisa.tensor_reduce(dst=sca[0:n, c, 0:1], op=nl.maximum, data=ab[0:n, :], axis=1)
        token_scales(sca[0:n, c, 1:2], sca[0:n, c, 2:3], sca[0:n, c, 0:1], sca[0:n, c, 3:4])
    xT = nl.ndarray((PMAX, KH, T), dtype=bf16, buffer=nl.sbuf)  # x^T: K-tile k, column = token
    for c in range(NT):
        n = rows_of[c]
        for k0 in range(0, KH, TRG):
            g = min(TRG, KH - k0)
            pt = nl.ndarray((PMAX, TRG, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(g):
                nisa.nc_transpose(dst=pt[:, j, 0:n], data=xa[0:n, c, (k0 + j) * PMAX:(k0 + j + 1) * PMAX],
                                  engine=nisa.engine.tensor)
            if (k0 // TRG) % 2 == 0:
                nisa.tensor_copy(dst=xT[:, k0:k0 + g, c * PMAX:c * PMAX + n], src=pt[:, 0:g, 0:n], engine=vec)
            else:
                nisa.activation(dst=xT[:, k0:k0 + g, c * PMAX:c * PMAX + n], op=nl.copy, data=pt[:, 0:g, 0:n])
    # 1 / A of every token on every partition, then (x / A)^T = x^T (1 / A) rounded once to E4M3 (exact scaling)
    iAb = nl.ndarray((PMAX, T), dtype=f32, buffer=nl.sbuf)
    fill = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
    for c in range(NT):
        n = rows_of[c]
        pb = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.psum)
        nisa.tensor_copy(dst=fill[0:n, :], src=sca[0:n, c, 2:3].broadcast(1, PMAX), engine=vec)
        nisa.nc_transpose(dst=pb[:, 0:n], data=fill[0:n, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=iAb[:, c * PMAX:c * PMAX + n], src=pb[:, 0:n], engine=vec)
    xqT = nl.ndarray((PMAX, KH, T), dtype=fp8, buffer=nl.sbuf)  # (x / A)^T in E4M3: K-tile k, column = token
    nisa.tensor_tensor(dst=xqT, data1=xT, data2=iAb.expand_dim(1).broadcast(1, KH), op=nl.multiply, engine=vec)

    id10 = nl.ndarray((PMAX, NT, TOP_K), dtype=f32, buffer=nl.sbuf)
    if routes:
        for c in range(NT):
            nisa.tensor_copy(dst=id10[0:rows_of[c], c, :], src=tid_sb[0:rows_of[c], c, :], engine=vec)
    else:
        w10 = nl.ndarray((PMAX, NT, TOP_K), dtype=f32, buffer=nl.sbuf)
        plg = [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(NT)]
        for k in range(KH):
            for c in range(NT):
                nisa.nc_matmul(dst=plg[c][0:rows_of[c], 0:EH], stationary=xT[:, k, c * PMAX:c * PMAX + rows_of[c]],
                               moving=gT[:, k, :], accumulate=k > 0)
        # this half's top-10 per row: values and global ids -> the shared candidate scratch
        lg = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.sbuf)
        lg2 = nl.ndarray((PMAX, EH), dtype=f32, buffer=nl.sbuf)
        v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
        cand = nl.ndarray((PMAX, NT, 2 * TOP_K), dtype=f32, buffer=nl.sbuf)  # vals | global ids
        for c in range(NT):
            n = rows_of[c]
            nisa.tensor_copy(dst=lg[0:n, :], src=plg[c][0:n, 0:EH], engine=vec)
            nisa.max8(dst=v8[0][0:n, :], src=lg[0:n, :])
            nisa.nc_match_replace8(dst=lg2[0:n, :], data=lg[0:n, :], vals=v8[0][0:n, :], imm=NEG,
                                   dst_idx=i8[0][0:n, :])
            nisa.max8(dst=v8[1][0:n, :], src=lg2[0:n, :])
            nisa.nc_match_replace8(dst=lg[0:n, :], data=lg2[0:n, :], vals=v8[1][0:n, :], imm=NEG,
                                   dst_idx=i8[1][0:n, :])
            nisa.tensor_copy(dst=cand[0:n, c, 0:8], src=v8[0][0:n, :], engine=vec)
            nisa.tensor_copy(dst=cand[0:n, c, 8:TOP_K], src=v8[1][0:n, 0:TOP_K - 8], engine=vec)
            nisa.tensor_copy(dst=cand[0:n, c, TOP_K:TOP_K + 8], src=i8[0][0:n, :], engine=vec)
            nisa.tensor_copy(dst=cand[0:n, c, TOP_K + 8:2 * TOP_K], src=i8[1][0:n, 0:TOP_K - 8], engine=vec)
            if p:
                nisa.tensor_scalar(dst=cand[0:n, c, TOP_K:2 * TOP_K], data=cand[0:n, c, TOP_K:2 * TOP_K],
                                   op0=nl.add, operand0=float(p * EH), engine=vec)
        if nprog > 1:
            v20 = nl.ndarray((PMAX, NT, 2 * TOP_K), dtype=f32, buffer=nl.sbuf)  # half 0's values, then half 1's
            d20 = nl.ndarray((PMAX, NT, 2 * TOP_K), dtype=f32, buffer=nl.sbuf)  # their ids
            for c in range(NT):
                n = rows_of[c]
                nisa.dma_copy(dst=candh[p * T + c * PMAX:p * T + c * PMAX + n, :], src=cand[0:n, c, :], dge_mode=hw,
                              engine=sync)
            nisa.core_barrier(data=candh, cores=(0, 1))
            co = nl.ndarray((PMAX, NT, 2 * TOP_K), dtype=f32, buffer=nl.sbuf)
            q = 1 - p
            for c in range(NT):
                n = rows_of[c]
                nisa.dma_copy(dst=co[0:n, c, :], src=candh[q * T + c * PMAX:q * T + c * PMAX + n, :], dge_mode=hw,
                              engine=sync if c % 2 == 0 else actq)
            lo, hi = (cand, co) if p == 0 else (co, cand)
            for c in range(NT):
                n = rows_of[c]
                for dst, src in ((v20, 0), (d20, TOP_K)):
                    nisa.tensor_copy(dst=dst[0:n, c, 0:TOP_K], src=lo[0:n, c, src:src + TOP_K], engine=vec)
                    nisa.tensor_copy(dst=dst[0:n, c, TOP_K:2 * TOP_K], src=hi[0:n, c, src:src + TOP_K], engine=vec)
            # top-10 of the 20 candidates: values, positions (0..19) -> ids
            m2 = nl.ndarray((PMAX, 2 * TOP_K), dtype=f32, buffer=nl.sbuf)
            mv = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
            mi = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
            pos10 = nl.ndarray((PMAX, NT, TOP_K), dtype=u32, buffer=nl.sbuf)
            for c in range(NT):
                n = rows_of[c]
                nisa.max8(dst=mv[0][0:n, :], src=v20[0:n, c, :])
                nisa.nc_match_replace8(dst=m2[0:n, :], data=v20[0:n, c, :], vals=mv[0][0:n, :], imm=NEG,
                                       dst_idx=mi[0][0:n, :])
                nisa.max8(dst=mv[1][0:n, :], src=m2[0:n, :])
                nisa.nc_match_replace8(dst=v20[0:n, c, :], data=m2[0:n, :], vals=mv[1][0:n, :], imm=NEG,
                                       dst_idx=mi[1][0:n, :])
                nisa.tensor_copy(dst=cand[0:n, c, 0:8], src=mv[0][0:n, :], engine=vec)  # cand[.., 0:10]: top-10 vals
                nisa.tensor_copy(dst=cand[0:n, c, 8:TOP_K], src=mv[1][0:n, 0:TOP_K - 8], engine=vec)
                nisa.tensor_copy(dst=pos10[0:n, c, 0:8], src=mi[0][0:n, :], engine=vec)
                nisa.tensor_copy(dst=pos10[0:n, c, 8:TOP_K], src=mi[1][0:n, 0:TOP_K - 8], engine=vec)
                nisa.nc_n_gather(dst=id10[0:n, c, :], data=d20[0:n, c, :], indices=pos10[0:n, c, :])
        else:
            for c in range(NT):
                nisa.tensor_copy(dst=id10[0:rows_of[c], c, :], src=cand[0:rows_of[c], c, TOP_K:2 * TOP_K], engine=vec)
        # softmax over the 10 logits (fp32): exp(v - max) / sum
        sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)  # -max, sum, 1 / sum
        ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
        for c in range(NT):
            n = rows_of[c]
            nisa.tensor_scalar(dst=sm[0:n, 0:1], data=cand[0:n, c, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
            nisa.activation(dst=ex[0:n, :], op=nl.exp, data=cand[0:n, c, 0:TOP_K], bias=sm[0:n, 0:1])
            nisa.tensor_reduce(dst=sm[0:n, 1:2], op=nl.add, data=ex[0:n, :], axis=1)
            nisa.reciprocal(dst=sm[0:n, 2:3], data=sm[0:n, 1:2])
            nisa.tensor_scalar(dst=w10[0:n, c, :], data=ex[0:n, :], op0=nl.multiply, operand0=sm[0:n, 2:3],
                               engine=vec)
    # local ids (global - expert_start) and the dense affinities; padded rows: affinities 0, ids -1 (predicated
    # copies: NaN-safe); the (aff, A) pair table for the tiles' gathers
    aff = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)
    lid = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    tmp_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    idi = nl.ndarray((PMAX, NT, TOP_K), dtype=i32, buffer=nl.sbuf)
    ap2 = nl.ndarray((PMAX, NT, EL, 2), dtype=f32, buffer=nl.sbuf)
    z2 = nl.ndarray((1, 2), dtype=f32, buffer=nl.sbuf)  # the pair table's sink row: (aff, A) = (0, 0)
    nisa.memset(dst=z2, value=0.0)
    nisa.dma_copy(dst=afp[T * EL:T * EL + 1, 0:2], src=z2, dge_mode=hw, engine=actq)
    for c in range(NT):
        n = rows_of[c]
        nisa.tensor_scalar(dst=inv[0:n, c:c + 1], data=vld[0:n, c:c + 1], op0=nl.equal, operand0=0.0, engine=vec)
        nisa.tensor_scalar(dst=pr_f[0:n, c, :], data=zero_c[0:n, :], op0=nl.add, operand0=inv[0:n, c:c + 1],
                           engine=vec)
        nisa.tensor_copy(dst=pr_u[0:n, c, :], src=pr_f[0:n, c, :], engine=vec)
        nisa.tensor_scalar(dst=lid[0:n, :], data=id10[0:n, c, :], op0=nl.subtract, operand0=e0f[0:n, :], engine=vec)
        for j in range(TOP_K):
            nisa.tensor_scalar(dst=aff[0:n, c, :] if j == 0 else tmp_e[0:n, :], data=iota_e[0:n, :],
                               op0=nl.equal, operand0=lid[0:n, j:j + 1], op1=nl.multiply, operand1=w10[0:n, c, j:j + 1],
                               engine=vec)
            if j:
                nisa.tensor_tensor(dst=aff[0:n, c, :], data1=aff[0:n, c, :], data2=tmp_e[0:n, :], op=nl.add,
                                   engine=vec)
        nisa.tensor_copy_predicated(dst=aff[0:n, c, :], src=0.0, predicate=pr_u[0:n, c, 0:EL])
        nisa.tensor_copy_predicated(dst=id10[0:n, c, :], src=-1.0, predicate=pr_u[0:n, c, EL:EL + TOP_K])
        nisa.tensor_copy(dst=idi[0:n, c, :], src=id10[0:n, c, :], engine=vec)
        lo, hi = max(R0, c * PMAX), min(R0 + TH, c * PMAX + n)  # this program's output rows in row tile c
        if lo < hi:
            nisa.dma_copy(dst=ids_out[lo:hi, 0:TOP_K], src=idi[lo - c * PMAX:hi - c * PMAX, c, :], dge_mode=hw,
                          engine=actq)
        nisa.tensor_copy(dst=ap2[0:n, c, :, 0], src=aff[0:n, c, :], engine=vec)
        nisa.tensor_copy(dst=ap2[0:n, c, :, 1], src=sca[0:n, c, 1:2].broadcast(1, EL), engine=vec)
        nisa.dma_copy(dst=afp.ap(pattern=[[2 * EL, n], [1, 2 * EL]], offset=c * PMAX * 2 * EL),
                      src=ap2[0:n, c, :, :].reshape((n, 2 * EL)), dge_mode=hw, engine=sync)

    if stage == "p1":  # diagnostics: phase 1 alone; its outputs read into a live sink
        sk1 = nl.ndarray((PMAX, 2 * EL + 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=sk1, value=0.0)
        nisa.dma_copy(dst=sk1[0:TH, 0:2 * EL], src=afp.ap(pattern=[[2 * EL, TH], [1, 2 * EL]], offset=R0 * 2 * EL),
                      dge_mode=hw, engine=sync)
        nisa.tensor_reduce(dst=sk1[:, 2 * EL:2 * EL + 1], op=nl.add, data=xqT.reshape((PMAX, KH * T)), axis=1)
        sk1r = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sk1r, op=nl.add, data=sk1, axis=1)
        sk1o = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sk1o, src=sk1r, engine=vec)
        nisa.dma_copy(dst=y_out.ap(pattern=[[H, TH], [1, 1]], offset=R0 * H), src=sk1o[0:TH, :], dge_mode=hw,
                      engine=sync)
        return y_out, ids_out

    # ---- 2a. schedule (every row, from the affinities in SBUF): rows and tiles per expert, positions, counts
    mb = nl.ndarray((PMAX, NT, EL), dtype=bf16, buffer=nl.sbuf)  # mask = aff != 0
    for c in range(NT):
        nisa.tensor_scalar(dst=mb[0:rows_of[c], c, :], data=aff[0:rows_of[c], c, :], op0=nl.not_equal,
                           operand0=0.0, engine=vec)
    ones_b = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    psch = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)  # rows per expert (accumulated), offset 0
    for c in range(NT):
        nisa.nc_matmul(dst=psch[0:EL, 0:1], stationary=mb[0:rows_of[c], c, :], moving=ones_b[0:rows_of[c], :],
                       accumulate=c > 0)
    # tiles per expert bpe = #{j : j R < cnt}; inclusive cumsum over experts; the tile list (experts on partitions)
    cnt = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt[0:EL, :], src=psch[0:EL, 0:1], engine=vec)
    bpe = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    tmp1 = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bpe[0:EL, :], data=cnt[0:EL, :], op0=nl.greater, operand0=0.0, engine=vec)
    for j in range(1, NJ):
        nisa.tensor_scalar(dst=tmp1[0:EL, :], data=cnt[0:EL, :], op0=nl.greater, operand0=float(j * R), engine=vec)
        nisa.tensor_tensor(dst=bpe[0:EL, :], data1=bpe[0:EL, :], data2=tmp1[0:EL, :], op=nl.add, engine=vec)
    bpe_b = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bpe_b[0:EL, :], src=bpe[0:EL, :], engine=vec)
    li = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # q - q' on partition q'
    nisa.iota(dst=li, pattern=[[1, PMAX]], offset=0, channel_multiplier=-1)
    utri = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # utri[e', e] = (e' <= e)
    nisa.tensor_scalar(dst=utri, data=li, op0=nl.greater_equal, operand0=0.0, engine=vec)
    ones_r = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_r, value=1.0)
    psc2 = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)  # single-pass outputs only
    nisa.nc_matmul(dst=psc2[0:EL, 0:1], stationary=utri[0:EL, 0:EL], moving=bpe_b[0:EL, :], accumulate=False)
    nisa.nc_matmul(dst=psc2[0:1, 1:2], stationary=bpe_b[0:EL, :], moving=ones_r[0:EL, :], accumulate=False)
    cum = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cum[0:EL, :], src=psc2[0:EL, 0:1], engine=vec)
    iota_b = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)  # schedule position b on every row
    nisa.iota(dst=iota_b, pattern=[[1, NB]], offset=0)
    le = nl.ndarray((PMAX, NB), dtype=bf16, buffer=nl.sbuf)  # le[e', b] = (cum[e'] <= b): e' before b's expert
    nisa.tensor_scalar(dst=le[0:EL, :], data=iota_b[0:EL, :], op0=nl.greater_equal, operand0=cum[0:EL, :],
                       engine=vec)
    nisa.nc_matmul(dst=psc2[0:1, 2:2 + NB], stationary=ones_r[0:EL, :], moving=le[0:EL, :], accumulate=False)
    nisa.nc_matmul(dst=psc2[0:1, 2 + NB:2 + 2 * NB], stationary=bpe_b[0:EL, :], moving=le[0:EL, :],
                   accumulate=False)
    srow = nl.ndarray((1, 2 + 2 * NB), dtype=f32, buffer=nl.sbuf)  # (_, A, e(b), tiles before e(b))
    nisa.tensor_copy(dst=srow, src=psc2[0:1, 0:2 + 2 * NB], engine=vec)
    eb = srow[:, 2:2 + NB]
    jb = nl.ndarray((1, NB), dtype=f32, buffer=nl.sbuf)  # (b - tiles before e(b)) R
    nisa.tensor_tensor(dst=jb, data1=iota_b[0:1, :], data2=srow[:, 2 + NB:2 + 2 * NB], op=nl.subtract, engine=vec)
    nisa.tensor_scalar(dst=jb, data=jb, op0=nl.multiply, operand0=float(R), engine=vec)
    av = nl.ndarray((1, NB), dtype=f32, buffer=nl.sbuf)  # b < A
    nisa.tensor_scalar(dst=av, data=iota_b[0:1, :], op0=nl.less, operand0=srow[:, 1:2], engine=vec)
    # list offset: a (16 e LW + j R - LW) + LW (pads: row 1, all PADT)
    bro = nl.ndarray((1, NB), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=bro, data=eb, op0=nl.multiply, operand0=float(16 * LW), op1=nl.add, operand1=jb)
    nisa.tensor_scalar(dst=bro, data=bro, op0=nl.subtract, operand0=float(LW), engine=vec)
    nisa.tensor_tensor(dst=bro, data1=bro, data2=av, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=bro, data=bro, op0=nl.add, operand0=float(LW), engine=vec)
    b2e = nl.ndarray((1, NB), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=b2e, data1=eb, data2=av, op=nl.multiply, engine=vec)
    sch_i = nl.ndarray((1, NB, 2), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sch_i[:, :, 0], src=b2e, engine=vec)
    nisa.tensor_copy(dst=sch_i[:, :, 1], src=bro, engine=vec)
    nisa.dma_copy(dst=sched.ap(pattern=[[2 * NB, 1], [1, 2 * NB]], offset=0), src=sch_i.reshape((1, 2 * NB)),
                  dge_mode=hw, engine=sync)
    # tiles per program n = #{i : nprog i < A} = ceil(A / nprog), THE SAME on both programs: j199 hung (execution
    # timeout at the loop-exit engine barriers before the final core_barrier) on exactly the ranks whose two programs
    # ran different total trip counts of the dynamic loops (A = 9: 2 + 1 + 0 vs 1 + 0 + 1); program 1's last tile is
    # then a pad position when A is odd (expert 0, the all-pad list row: sink rows only), in parallel with program
    # 0's last tile. Trips m = #{j : 2 j + 2 < n}; tail: 1 tile (n odd) or 2
    ithr = nl.ndarray((1, NI), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ithr, pattern=[[nprog, NI]], offset=0)
    cnts = nl.ndarray((1, 6), dtype=f32, buffer=nl.sbuf)  # n, m, ceil(n / 2), c_odd, c_even, (n == 0)
    _count_less(cnts[:, 0:1], ithr, srow[:, 1:2], vec)
    jthr = nl.ndarray((1, NI), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=jthr, pattern=[[2, NI]], offset=2)
    _count_less(cnts[:, 1:2], jthr, cnts[:, 0:1], vec)
    nisa.iota(dst=jthr, pattern=[[2, NI]], offset=0)
    _count_less(cnts[:, 2:3], jthr, cnts[:, 0:1], vec)
    nisa.scalar_tensor_tensor(dst=cnts[:, 3:4], data=cnts[:, 2:3], op0=nl.multiply, operand0=2.0, op1=nl.subtract,
                              operand1=cnts[:, 0:1])  # c_odd = 2 ceil(n / 2) - n
    nisa.tensor_scalar(dst=cnts[:, 5:6], data=cnts[:, 0:1], op0=nl.equal, operand0=0.0, engine=vec)
    nisa.tensor_tensor(dst=cnts[:, 4:5], data1=cnts[:, 3:4], data2=cnts[:, 5:6], op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=cnts[:, 4:5], data=cnts[:, 4:5], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=1.0, engine=vec)  # c_even = 1 - c_odd - (n == 0)
    cnt_i = nl.ndarray((1, 3), dtype=i32, buffer=nl.sbuf)  # m, c_odd, c_even
    nisa.tensor_copy(dst=cnt_i[:, 0:1], src=cnts[:, 1:2], engine=vec)
    nisa.tensor_copy(dst=cnt_i[:, 1:3], src=cnts[:, 3:5], engine=vec)

    # ---- 3a. tile buffers; the first tile's expert and weights stream while the lists are built
    pos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    eid = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    row = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tk = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tfa_s = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tkc = [nl.ndarray((PMAX, R), dtype=u32, buffer=nl.sbuf) for _ in range(2)]  # the tile's tokens, every row
    af = [nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]  # aff, A
    xs = [nl.ndarray((PMAX, KH, R), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]  # the tile's (x / A)^T columns
    gu_sb = [nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    cg = [nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    cd = [nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    gix = [nl.ndarray((PMAX, KH, R), dtype=u32, buffer=nl.sbuf) for _ in range(2)]  # k T + min(token, T - 1)
    koff = nl.ndarray((PMAX, KH, R), dtype=u32, buffer=nl.sbuf)  # k T on every row
    nisa.iota(dst=koff, pattern=[[T, KH], [0, R]], offset=0)
    cgA = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)  # c_gu A per row
    scd = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)  # aff c_dn per row
    hg = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
    hq = nl.ndarray((PMAX, I), dtype=bf16, buffer=nl.sbuf)  # h in BF16
    hT = nl.ndarray((PMAX, KD, R), dtype=bf16, buffer=nl.sbuf)
    sink = nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf)  # mode "dma": one element of every streamed buffer
    nisa.memset(dst=sink, value=0.0)
    for s in range(2):  # pad rows hold finite values (their outputs are never stored)
        nisa.memset(dst=af[s], value=0.0)
    gu_ch = _chunks(2 * I)
    dn_ch = _chunks(H)
    full = stage == "full"

    def fetch(s):
        """Slot s's position: its expert and its list offset."""
        for col, dst in ((0, eid[s]), (1, row[s])):
            nisa.dma_copy(dst=dst, src=sched.ap(pattern=[[2, 1], [1, 1]], offset=col, scalar_offset=pos[s],
                                                indirect_dim=0),
                          dge_mode=hw, engine=sync if col == 0 else actq)
        nisa.tensor_scalar(dst=pos[s], data=pos[s], op0=nl.add, operand0=2 * nprog, engine=vec)

    def load_weights(s):
        for h2 in range(2):  # gate/up: partition q, K-tile k <- row k*128 + q (K-tile halves on the two HW queues)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :],
                          src=wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]],
                                    offset=h2 * KH2 * PMAX * 2 * I, scalar_offset=eid[s], indirect_dim=0),
                          dge_mode=hw, engine=sync if h2 == 0 else actq)
        for k0, k1, q in ((0, KDa, actq), (KDa, KD, sync)):  # down: K-tile halves, crossed against gate/up's
            nisa.dma_copy(dst=dn_sb[s][:, k0:k1, :], src=wd.ap(pattern=[[H, PMAX], [PMAX * H, k1 - k0], [1, H]],
                                                               offset=k0 * PMAX * H, scalar_offset=eid[s],
                                                               indirect_dim=0),
                          dge_mode=hw, engine=q)

    def load_head(s):
        """Slot s's block scales and (mode "pe": loaded once instead) weights: they need its expert only."""
        nisa.dma_copy(dst=cg[s], src=c_gu.ap(pattern=[[0, PMAX], [1, C2]], offset=0, scalar_offset=eid[s],
                                             indirect_dim=0), dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=cd[s], src=c_dn.ap(pattern=[[0, PMAX], [1, KH]], offset=0, scalar_offset=eid[s],
                                             indirect_dim=0), dge_mode=hw, engine=actq)
        if mode != "pe":
            load_weights(s)

    def load_lists(s, first=False):
        """Slot s's token ids, pair rows, (aff, A) and (x / A)^T columns (GpSimd: the gather indices and the
        in-partition gather). The first tile's lists ride the software DGE queue (its weights fill the HW queues)."""
        kw = [dict(dge_mode=sw)] * 3 if first else [dict(dge_mode=hw, engine=sync), dict(dge_mode=hw, engine=actq),
                                                     dict(dge_mode=hw, engine=sync)]
        for (dst, src_h), k in zip(((tk[s], tok_h), (tfa_s[s], tfa_h)), kw):
            nisa.dma_copy(dst=dst[0:R, 0:1], src=src_h.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=row[s],
                                                          indirect_dim=0), **k)
        nisa.dma_copy(dst=tkc[s], src=tkc_h.ap(pattern=[[0, PMAX], [1, R]], offset=0, scalar_offset=row[s],
                                               indirect_dim=0), **kw[2])
        nisa.dma_copy(dst=af[s][0:R, 0:2], src=afp.ap(pattern=[[2, R], [1, 2]], offset=0,
                                                      vector_offset=tfa_s[s][0:R, 0:1], indirect_dim=0))
        nisa.tensor_tensor(dst=gix[s], data1=koff, data2=tkc[s].expand_dim(1).broadcast(1, KH), op=nl.add,
                           engine=pool)
        nisa.nc_n_gather(dst=xs[s].reshape((PMAX, KH * R)), data=xqT.reshape((PMAX, KH * T)),
                         indices=gix[s].reshape((PMAX, KH * R)))

    def load(s):
        load_head(s)
        load_lists(s)

    def gather_y(s):
        """The tile's rows' running sums (after the previous tiles' scatters), ahead of the next tile's lists in
        GpSimd's queue."""
        nisa.dma_copy(dst=yb[s][0:R, :], src=parts.ap(pattern=[[H, R], [1, H]], offset=p * PR * H,
                                                      vector_offset=tk[s][0:R, 0:1], indirect_dim=0))

    if full:
        regs = [nisa.register_alloc() for _ in range(3)]
        for i, rg in enumerate(regs):
            nisa.register_load(dst=rg, src=cnt_i[:, i:i + 1])
        nisa.memset(dst=pos[0], value=p)
        nisa.memset(dst=pos[1], value=p + nprog)
        if mode == "pe":  # the weights once (expert 0 in both slots); no per-tile weight DMA
            nisa.memset(dst=eid[0], value=0)
            nisa.memset(dst=eid[1], value=0)
            load_weights(0)
            load_weights(1)
        fetch(0)
        load_head(0)

    # ---- 2b. token lists: mask^T with expert 8 g + k on partition 16 k, nonzero_with_count per group (pads: PADT);
    # per slot the token, its pair row t E_L + e in afp and the token clamped to T - 1 (software DGE queue)
    st = nl.ndarray((PMAX, GRP * 16), dtype=bf16, buffer=nl.sbuf)  # column 16 k: expert 8 g + k's mask
    nisa.memset(dst=st, value=0.0)
    st3 = st.reshape((PMAX, GRP, 16))
    mT = nl.ndarray((PMAX, RL), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=mT, value=0.0)
    pidx = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # partition / 16 (= k on partition 16 k)
    nisa.iota(dst=pidx, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=pidx, data=pidx, op0=nl.multiply, operand0=1.0 / 16, engine=vec)
    for g in range(G):
        pm = nl.ndarray((PMAX, RL), dtype=bf16, buffer=nl.psum)
        for c in range(NT):
            nr = rows_of[c]
            nisa.tensor_copy(dst=st3[0:nr, :, 0:1], src=mb[0:nr, c, g * GRP:(g + 1) * GRP].expand_dim(2),
                             engine=vec)
            nisa.nc_transpose(dst=pm[:, c * PMAX:c * PMAX + nr], data=st[0:nr, :], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=mT[:, 0:T], src=pm[:, 0:T], engine=vec)
        lst = nl.ndarray((PMAX, LW), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=lst, value=PADT)
        nisa.nonzero_with_count(dst=lst, src=mT, index_offset=0, padding_val=PADT)
        ecol = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ecol, data=pidx, op0=nl.add, operand0=float(g * GRP), engine=vec)
        lsf = nl.ndarray((PMAX, LW), dtype=f32, buffer=nl.sbuf)  # fp32 arithmetic (exact: < 2^24)
        nisa.tensor_copy(dst=lsf, src=lst, engine=vec)
        tff = nl.ndarray((PMAX, LW), dtype=f32, buffer=nl.sbuf)
        tfa = nl.ndarray((PMAX, LW), dtype=i32, buffer=nl.sbuf)
        tkl = nl.ndarray((PMAX, LW), dtype=u32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tff, data=lsf, op0=nl.multiply, operand0=float(EL), op1=nl.add, operand1=ecol,
                           engine=vec)
        nisa.tensor_scalar(dst=tff, data=tff, op0=nl.minimum, operand0=float(T * EL), engine=vec)  # pads: the sink
        nisa.tensor_copy(dst=tfa, src=tff, engine=vec)
        nisa.tensor_scalar(dst=tff, data=lsf, op0=nl.minimum, operand0=float(T - 1), engine=vec)
        nisa.tensor_copy(dst=tkl, src=tff, engine=vec)
        for dst_h, src_t in ((tok_h, lst), (tfa_h, tfa), (tkc_h, tkl)):
            nisa.dma_copy(dst=dst_h.ap(pattern=[[LW, PMAX], [1, LW]], offset=g * PMAX * LW), src=src_t, dge_mode=sw)

    if stage == "route":  # diagnostics: routing, schedule and lists; every scratch reaches the output (live sink)
        ski = nl.ndarray((PMAX, 2, G), dtype=i32, buffer=nl.sbuf)  # the first PMAX entries of every group's lists
        for col, src_h in enumerate((tok_h, tfa_h)):
            nisa.dma_copy(dst=ski[:, col, :], src=src_h.ap(pattern=[[1, PMAX], [PMAX * LW, G]], offset=0),
                          dge_mode=hw, engine=sync if col % 2 == 0 else actq)
        sku = nl.ndarray((PMAX, G), dtype=u32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sku, src=tkc_h.ap(pattern=[[1, PMAX], [PMAX * LW, G]], offset=0), dge_mode=hw, engine=sync)
        ss = nl.ndarray((1, 2 * NB), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ss, src=sched.ap(pattern=[[2 * NB, 1], [1, 2 * NB]], offset=0), dge_mode=hw, engine=sync)
        sk = nl.ndarray((PMAX, 3 * G + 2), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=sk, value=0.0)
        nisa.tensor_copy(dst=sk[:, 0:2 * G], src=ski.reshape((PMAX, 2 * G)), engine=vec)
        nisa.tensor_copy(dst=sk[:, 2 * G:3 * G], src=sku, engine=vec)
        ssf = nl.ndarray((1, 2 * NB), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ssf, src=ss, engine=vec)
        nisa.tensor_reduce(dst=sk[0:1, 3 * G:3 * G + 1], op=nl.add, data=ssf, axis=1)
        nisa.tensor_reduce(dst=sk[0:1, 3 * G + 1:3 * G + 2], op=nl.add, data=cnts, axis=1)
        nisa.tensor_reduce(dst=sk[:, 0:1], op=nl.add, data=xqT.reshape((PMAX, KH * T)), axis=1)
        skr = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=skr, op=nl.add, data=sk, axis=1)
        skp = nl.ndarray((PMAX, 2 * EL), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=skp[0:TH, :], src=afp.ap(pattern=[[2 * EL, TH], [1, 2 * EL]], offset=R0 * 2 * EL),
                      dge_mode=hw, engine=actq)
        skq = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=skq[0:TH, :], op=nl.add, data=skp[0:TH, :], axis=1)
        nisa.tensor_tensor(dst=skr[0:TH, :], data1=skr[0:TH, :], data2=skq[0:TH, :], op=nl.add, engine=vec)
        sko = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sko, src=skr, engine=vec)
        nisa.dma_copy(dst=y_out.ap(pattern=[[H, TH], [1, 1]], offset=R0 * H), src=sko[0:TH, :], dge_mode=hw,
                      engine=sync)
        return y_out, ids_out

    # ---- 3b. expert tiles
    def compute(s, ps_gu, ps_dn, ps_h):
        r = slice(0, R)  # the tile's rows (partitions)
        if mode == "dma":  # one element of every streamed buffer into the sink, no matmul
            for i, src in enumerate((gu_sb[s][0:1, 0, 0:1], gu_sb[s][0:1, KH2, 0:1], dn_sb[s][0:1, 0, 0:1],
                                     dn_sb[s][0:1, KDa, 0:1], xs[s][0:1, 0, 0:1])):
                nisa.tensor_tensor(dst=sink[0:1, i:i + 1], data1=sink[0:1, i:i + 1], data2=src, op=nl.add,
                                   engine=vec)
            nisa.tensor_tensor(dst=sink[0:1, 5:6], data1=sink[0:1, 5:6], data2=cg[s][0:1, 0:1], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=sink[0:1, 6:7], data1=cd[s][0:1, 0:1], data2=af[s][0:1, 0:1], op=nl.add,
                               engine=vec)
        else:
            nisa.tensor_scalar(dst=cgA[r, :], data=cg[s][r, :], op0=nl.multiply, operand0=af[s][r, 1:2], engine=vec)
            # gate/up: rows stationary [128, 2, R], weights moving [128, 2, <=512] (double_row), fp32 PSUM; one
            # PSUM bank at a time, so h's 128-column blocks start as soon as their gate and up columns are summed
            for q, (n0, nq) in enumerate(gu_ch):
                for k2 in range(KH2):
                    nisa.nc_matmul(dst=ps_gu[q][r, 0:nq], stationary=xs[s][:, 2 * k2:2 * k2 + 2, :],
                                   moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)
                for b in range(KD):  # g = silu(G c A) (ScalarE) once gate block b is summed
                    cgate = b * PMAX
                    if cgate // PSUM_FMAX == q:
                        nisa.activation(dst=hg[r, b * PMAX:(b + 1) * PMAX], op=nl.silu,
                                        data=ps_gu[q][r, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX],
                                        scale=cgA[r, b:b + 1])
                for b in range(KD):  # h = (U c A) g (Vector) once up block b is summed
                    cup = I + b * PMAX
                    if cup // PSUM_FMAX == q:
                        blk = slice(b * PMAX, (b + 1) * PMAX)
                        nisa.scalar_tensor_tensor(dst=hq[r, blk],
                                                  data=ps_gu[q][r, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX],
                                                  op0=nl.multiply, operand0=cgA[r, KD + b:KD + b + 1],
                                                  op1=nl.multiply, operand1=hg[r, blk])
            nisa.tensor_scalar(dst=scd[r, :], data=cd[s][r, :], op0=nl.multiply, operand0=af[s][r, 0:1], engine=vec)
            for it in range(KD):
                nisa.nc_transpose(dst=ps_h[:, it * R:(it + 1) * R], data=hq[r, it * PMAX:(it + 1) * PMAX],
                                  engine=nisa.engine.tensor)
            nisa.activation(dst=hT, op=nl.copy, data=ps_h.reshape((PMAX, KD, R)))
            # down: h rows stationary, the weights moving 512 columns at a time; y += D scd per 128-column block
            for q, (n0, nq) in enumerate(dn_ch):
                pd = ps_dn[q % 2]
                for it in range(KD):
                    nisa.nc_matmul(dst=pd[r, 0:nq], stationary=hT[:, it, :], moving=dn_sb[s][:, it, n0:n0 + nq],
                                   accumulate=it > 0)
                for b in range(nq // PMAX):
                    hb = n0 // PMAX + b
                    ysl = yb[s][r, hb * PMAX:(hb + 1) * PMAX]
                    nisa.scalar_tensor_tensor(dst=ysl, data=pd[r, b * PMAX:(b + 1) * PMAX], op0=nl.multiply,
                                              operand0=scd[r, hb:hb + 1], op1=nl.add, operand1=ysl)
        nisa.dma_copy(dst=parts.ap(pattern=[[H, R], [1, H]], offset=p * PR * H, vector_offset=tk[s][r, 0:1],
                                   indirect_dim=0),
                      src=yb[s][r, :])  # pad rows: the sink row

    def psum_tiles():
        return ([nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))],
                [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(2)],
                nl.ndarray((PMAX, KD * R), dtype=bf16, buffer=nl.psum))

    # Program p's tiles are positions p + nprog i, i < n: slot 0 takes even i, slot 1 odd i. Prologue: slot 0 <- i = 0
    # (expert and weights above, lists here), slot 1's ids <- i = 1. Trip j (m of them): gather slot 0's sums, load
    # slot 1 (i = 2 j + 1), fetch slot 0's next ids, compute slot 0, gather slot 1's sums, load slot 0 (i = 2 j + 2),
    # fetch slot 1's next ids, compute slot 1. Tail: compute slot 0 (n odd) or load slot 1 and compute both (n even,
    # >= 2); a 0/1-trip loop each.
    load_lists(0, first=True)
    fetch(1)

    def body(_):
        tiles = psum_tiles()
        gather_y(0)
        load(1)
        fetch(0)
        compute(0, *tiles)
        gather_y(1)
        load(0)
        fetch(1)
        compute(1, *tiles)

    def tail_odd(_):
        tiles = psum_tiles()
        gather_y(0)
        compute(0, *tiles)

    def tail_even(_):
        tiles = psum_tiles()
        gather_y(0)
        load(1)
        compute(0, *tiles)
        gather_y(1)
        compute(1, *tiles)

    nl.fori_loop(0, regs[0], body)
    nl.fori_loop(0, regs[1], tail_odd)
    nl.fori_loop(0, regs[2], tail_even)

    # ---- 4. y = partial 0 + partial 1 (fp32), rounded once to BF16; rows split between the programs, 4 column chunks
    if nprog > 1:
        nisa.core_barrier(data=parts, cores=(0, 1))
    xr = ab  # the BF16 output rows (phase 1's |x| scratch)
    CW4 = H // 4
    for ch in range(4):
        cs = slice(ch * CW4, (ch + 1) * CW4)
        for q in range(nprog):
            nisa.dma_copy(dst=yb[q][0:TH, cs], src=parts[q * PR + R0:q * PR + R0 + TH, ch * CW4:(ch + 1) * CW4],
                          dge_mode=hw, engine=sync if (q + ch) % 2 == 0 else actq)
        if nprog > 1:
            nisa.tensor_tensor(dst=xr[0:TH, cs], data1=yb[0][0:TH, cs], data2=yb[1][0:TH, cs], op=nl.add, engine=vec)
        else:
            nisa.tensor_copy(dst=xr[0:TH, cs], src=yb[0][0:TH, cs], engine=vec)
        if mode == "dma" and ch == 0:
            skr = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=skr[0:1, :], op=nl.add, data=sink[0:1, :], axis=1)
            nisa.tensor_tensor(dst=xr[0:1, 0:1], data1=xr[0:1, 0:1], data2=skr[0:1, :], op=nl.add, engine=vec)
        nisa.dma_copy(dst=y_out[R0:R0 + TH, ch * CW4:(ch + 1) * CW4], src=xr[0:TH, cs], dge_mode=hw,
                      engine=actq if ch % 2 == 0 else sync)
    return y_out, ids_out


# Entry points: distinct functions (libtorch_neuronx_lite keys its NKI NEFF cache on the entry's file, qualname,
# source and shapes, not on closure values: plan 44's cache-key lesson).
def moe_decode_v2_gu(x, valid, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
    """The fused decode MoE layer (round 2): in-kernel router, gate/up double_row, BF16 h x FP8 down."""
    return _fused(x, valid, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn)


def moe_decode_v2_route_only(x, valid, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
    """Diagnostic (wrong result): phases 1-2 (router, scales, the barrier, lists, schedule, counts), live sink."""
    return _fused(x, valid, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, stage="route")


def moe_decode_v2_route_p1(x, valid, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
    """Diagnostic (wrong result): phase 1 alone (scales, transposes, router halves, the barrier, merge), live sink."""
    return _fused(x, valid, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, stage="p1")


def moe_decode_v2_null(x, valid, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
    """Diagnostic (wrong result): the same operands, one [T/2, 1] copy per program: the fixed cost of the call."""
    T, H = x.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    TH = T // nprog
    y_out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=nl.int32, buffer=nl.shared_hbm)
    t = nl.ndarray((PMAX, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=t[0:TH, :], src=x[p * TH:(p + 1) * TH, 0:1], dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.sync)
    nisa.dma_copy(dst=y_out[p * TH:(p + 1) * TH, 0:1], src=t[0:TH, :], dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.sync)
    return y_out, ids_out


def moe_decode_v2_nozero(x, valid, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
    """Ablation (wrong result): `moe_decode_v2_gu` without the partial's zero fill (its cost, if not hidden)."""
    return _fused(x, valid, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, zero=False)


def moe_decode_v2_routes_gu(x, valid, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
    """`moe_decode_v2_gu` with the top-10 ids and weights given (no router): self-tests and trip timing."""
    return _fused(x, valid, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn)


def moe_decode_v2_routes_dma(x, valid, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
    """Trip ablation (wrong result): every DMA of a trip (weights, scales, lists, gathers, scatters), no compute."""
    return _fused(x, valid, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn, mode="dma")


def moe_decode_v2_routes_pe(x, valid, tid, tw, e0, w_gu, c_gu, w_dn, c_dn):
    """Trip ablation (wrong result): every compute instruction of a trip, the weights loaded once (no weight DMA)."""
    return _fused(x, valid, None, tid, tw, e0, w_gu, c_gu, w_dn, c_dn, mode="pe")


FUSED = {"gu": moe_decode_v2_gu, "route_only": moe_decode_v2_route_only, "route_p1": moe_decode_v2_route_p1,
         "null": moe_decode_v2_null, "nozero": moe_decode_v2_nozero}
ROUTES = {"gu": moe_decode_v2_routes_gu, "dma": moe_decode_v2_routes_dma, "pe": moe_decode_v2_routes_pe}
DIAG = ("route_only", "route_p1", "null")  # wrong results by design: column 0 of y is a live sink, the rest undefined
NOZERO = ("nozero",)  # wrong results by design (stale partial rows), timed only
ABLATIONS = ("dma", "pe")  # routes-in trip ablations (wrong results by design)
