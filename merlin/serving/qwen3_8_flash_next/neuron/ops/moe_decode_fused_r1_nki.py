"""FROZEN plan 50 round-1 kernel (commit 508184b, measured by j189: fused_gu 454.3 us per layer at EP32), kept as the
same-job control of the round-2 kernel (moe_decode_fused_nki.py). Differences from 508184b: one gu entry with its own
qualname, and every DMA kept at oob_mode error (plan 45's j198 / j200 device-safety finding: stores that rely on
oob_mode.skip fault the sequencer after enough earlier kernels in a process): pad tokens index a zero sink row of
q8(x), of the affinity scratch and of each program's partial instead of skipping past the tensors' ends. Not served.

Fused decode MoE layer of one EP rank (plan 50): router, exact top-10, the local tile schedule, row gathers, FP8 x
FP8 double_row experts and the routed sum in ONE kernel on the LNC2 grid, between the engine's all_gather(x) and
reduce_scatter(y) (the 2026-12-13 architecture rule: no XLA route_prep, no all-to-all pack / unpack). Wrappers, host
emulation and references: moe_decode_fused.py. Not served.

Inputs (HBM): x [T, H] bf16 (every row of the EP world after the all_gather; T even, T / nprog <= 128), the router
weight transposed gate_t [H, E] bf16 (or, for the routes-in self-test entries, the top-10 ids tid [T, 10] int32 and
weights tw [T, 10] fp32), e0 [1, 1] int32 (expert_start), and the rank's E_L experts re-encoded per 128-row output
block (x8pc, fp8_dynamic.pc_weights; the numerics ruled in scope for plan 47): w_gu [E_L, H*2*I] e4m3 (row h of
expert e = [gate I | up I]) with c_gu [E_L, 2I/128] fp32, w_dn [E_L, I*H] e4m3 with c_dn [E_L, H/128] fp32.
Outputs: y [T, H] bf16 (the rank's routed sum, rounded once from fp32) and ids [T, 10] int32 (the top-10 global ids,
for the self-test).

1. Routing, split by rows (program p: rows p T/2 .. (p+1) T/2 - 1): |x| max per row and A = pow2_ceil(amax fl(1/240))
   (fp8_dynamic.token_scale); q8(x / A) rows to a shared scratch; x^T by PE transposes; logits [rows, E] = x^T
   (stationary) x gate_t (moving, streamed 4 K-tiles at a time), fp32 PSUM over the K-tiles in order (BF16 products
   are exact: only the fp32 summation order can differ from torch's fp32 F.linear); top-10 by two max8 /
   nc_match_replace8 rounds; softmax over the 10 logits in fp32 (= moe_router_torch_topk_first); the dense local
   affinities aff [rows, E_L] and A to a shared scratch. One core_barrier per shared scratch.
2. Schedule (both programs, the same result): each expert's ascending token list by GpSimd nonzero_with_count (the
   mask transposed so that expert e sits on scratch row 16 e: groups of 8 experts on partitions 0, 16, .., 112, pads =
   the out-of-bounds token nprog T); rows per expert by a PE reduction; tiles of up to R rows of one expert (R = 32:
   at T = 192 a local expert holds <= 13 rows at EP32, j165; 128 in the dr128 entry) in expert order (b2e, list
   offset) and the trip count from cumulative tile counts (moe.gathered_blocks's arithmetic, experts on
   partitions). Per list entry also the flat indices of its affinity and of its A in the shared scratch.
3. Expert tiles (two slots per trip, program p computing positions (2 j + s) nprog + p, ids fetched one compute
   ahead, slot 1 streaming while slot 0 computes: moe_xmajor_fp8_nki `_prefill`'s loop, the last trip peeled so that
   no weights are fetched past the schedule): per tile the scales (partition-broadcast DMAs), the expert's FP8
   weights (gate/up halves on the Sync and Scalar queues, down on GpSimd's queue), its token ids, affinities, scales A
   and q8(x / A) rows (indirect DMAs; pads read the sink rows) and the rows' running sums (gathered from the
   partial). The rows PE-transposed in FP8; gate/up with the rows stationary ([128, 2, R] FP8) and the weights
   moving ([128, 2, 512] FP8, TensorE double_row: K = 256 per instruction at moving F = 512); g = silu(G (c_gu A))
   on ScalarE and
   h = (U (c_gu A)) g on the Vector engine at the evacuation, per 128-column block; the down projection either
   double_row (h / A_h per row over I rounded once to E4M3, PE-transposed in FP8, the odd fifth I-tile a normal FP8
   matmul; y = D ((aff A_h) c_dn)) or ("gu" entries) BF16 h against the FP8 weights in normal mode (y = D (aff
   c_dn)); y added to the running sums per 128-column block and scattered back by token id.
4. The two programs' partials added (fp32) and rounded once to BF16, split by rows (one more core_barrier).

Engines: no integer copy or tensor_scalar on ScalarE (NCC_IINAR001); one accumulation group per PSUM bank at offset 0
(single-pass outputs may share a bank); transposes and matmuls in separate PSUM tiles (NCC_IGCA074); loop PSUM tiles
allocated in the loop body (NCC_IBIR092); shared HBM scratch allocated outside the loop. No abs_max reductions (the
simulator returns the signed value): |.| on ScalarE, then a max.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import DR, token_scales

PMAX = 128  # partitions; the FP8 block edge
PSUM_FMAX = 512  # fp32 elements of one 2 KiB PSUM bank per partition
TOP_K = 10
ROWS = 32  # rows per expert tile (decode: <= 13 rows per local expert at EP32, j165)
TRG = 8  # BF16 x^T transposes per PSUM tile ([128, 8, 128] bf16 = one bank)
GT_CH = 4  # router weight K-tiles per streamed chunk
GRP = 8  # experts per nonzero_with_count (GpSimd cores, partitions 0, 16, .., 112)
MAX_T = 2 * PMAX


def _chunks(n: int, step: int = PSUM_FMAX) -> list:
    """(start, size) of the PSUM-bank-wide column chunks of an n-wide output."""
    return [(c, min(step, n - c)) for c in range(0, n, step)]


def _fused(x, gate_t, tid_in, tw_in, e0, w_gu, c_gu, w_dn, c_dn, down_dr=True, route_only=False, rows=ROWS,
           p1_only=False):
    T, H = x.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    KH, KD = H // PMAX, I // PMAX
    KH2 = KH // 2
    C2 = 2 * KD
    TH = T // nprog  # routed rows of this program
    R0 = p * TH
    NT = (T + PMAX - 1) // PMAX  # row tiles of the schedule
    RL = NT * PMAX  # list slots per expert
    LW = RL + 1  # one list row: RL slots and the count
    EW = EL + 1  # one scratch row: E_L affinities and A
    G = EL // GRP
    R = rows
    NJ = RL // R  # tiles per expert at most
    AMAX = min(EL * NJ, EL + (T * min(TOP_K, EL) + R - 1) // R)  # tiles at most: sum_e ceil(c_e / R) <= E_L + P / R
    NB = AMAX + 2 * nprog  # schedule positions the loop may fetch
    NTH = (AMAX + 2 * nprog - 1) // (2 * nprog)  # the most trips
    XTG = min(KH, 2048 // (2 * R))  # FP8 row transposes per PSUM tile (2-byte slots, one bank)
    PADT = T  # pad token: the sink row of every row operand (every DMA stays at oob_mode error)
    PR = T + 1  # rows of one program's partial: T rows and the sink row
    routes = gate_t is None
    E = 0 if routes else gate_t.shape[1]
    kernel_assert(nprog <= 2, "the LNC2 grid at most")
    kernel_assert(0 < T <= MAX_T and T % nprog == 0 and TH <= PMAX, f"moe_decode_fused needs T <= {MAX_T}, got {T}")
    kernel_assert(H % (2 * PMAX) == 0 and I % PMAX == 0 and KH % GT_CH == 0, f"H {H} / I {I} not supported")
    kernel_assert(routes or (tuple(gate_t.shape) == (H, E) and TOP_K < E <= PSUM_FMAX), "gate_t must be [H, E<=512]")
    kernel_assert(not routes or (tuple(tid_in.shape) == (T, TOP_K) and tuple(tw_in.shape) == (T, TOP_K)),
                  "tid / tw must be [T, 10]")
    kernel_assert(tuple(e0.shape) == (1, 1), f"e0 must be [1, 1], got {tuple(e0.shape)}")
    kernel_assert(EL % GRP == 0 and EL <= PMAX and 2 + 2 * NB <= PSUM_FMAX, f"E_L {EL} not supported")
    kernel_assert(R in (32, 64, 128) and RL % R == 0, f"rows {R} not supported")
    kernel_assert(tuple(w_gu.shape) == (EL, H * 2 * I) and tuple(w_dn.shape) == (EL, I * H),
                  f"weights must be [E_L, H*2*I] / [E_L, I*H], got {tuple(w_gu.shape)} / {tuple(w_dn.shape)}")
    kernel_assert(tuple(c_gu.shape) == (EL, C2) and tuple(c_dn.shape) == (EL, KH),
                  f"scales must be [E_L, {C2}] / [E_L, {KH}], got {tuple(c_gu.shape)} / {tuple(c_dn.shape)}")
    fp8 = nl.float8_e4m3
    bf16 = nl.bfloat16
    f32 = nl.float32
    i32 = nl.int32
    u32 = nl.uint32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)  # e4m3fn bytes (<= 224) read as Trainium e4m3
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec = nisa.engine.vector
    rows_of = [min(PMAX, T - c * PMAX) for c in range(NT)]

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    ids_out = nl.ndarray((T, TOP_K), dtype=i32, buffer=nl.shared_hbm)
    # shared scratch (both programs write disjoint rows, then pass a core_barrier)
    xq_h = nl.ndarray((T + 1, H), dtype=fp8, buffer=nl.shared_hbm)  # q8(x / A); sink row T = 0
    affd = nl.ndarray(((T + 1) * EW, 1), dtype=f32, buffer=nl.shared_hbm)  # row t: aff [E_L], A; sink row T = 0
    parts = nl.ndarray((nprog * PR, H), dtype=f32, buffer=nl.shared_hbm)  # program p's partial: rows p PR .. + T
    # private scratch (each program its own copy of the same schedule)
    tok_h = nl.ndarray((G * PMAX * LW, 1), dtype=i32, buffer=nl.private_hbm)  # expert e's list: row 16 e
    tfa_h = nl.ndarray((G * PMAX * LW, 1), dtype=i32, buffer=nl.private_hbm)  # its affinities' indices in affd
    tfs_h = nl.ndarray((G * PMAX * LW, 1), dtype=i32, buffer=nl.private_hbm)  # its scales' indices in affd
    sched = nl.ndarray((NB, 2), dtype=i32, buffer=nl.private_hbm)  # per position: (expert, list offset)

    # ---- loop buffers that the other phases borrow
    yb = [nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    xr = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # routed rows (BF16), later the output rows
    nisa.memset(dst=yb[0], value=0.0)
    for c in range(NT):  # zero this program's partial (the running sums start at 0)
        nisa.dma_copy(dst=parts[p * PR + c * PMAX:p * PR + c * PMAX + rows_of[c], 0:H], src=yb[0][0:rows_of[c], :],
                      dge_mode=hw, engine=actq if c % 2 else sync)
    nisa.dma_copy(dst=parts[p * PR + T:p * PR + T + 1, 0:H], src=yb[0][0:1, :], dge_mode=hw, engine=sync)
    if p == 0:  # the shared scratch's sink rows (read by pad slots after the barriers)
        z8 = nl.ndarray((1, H), dtype=fp8, buffer=nl.sbuf)
        nisa.memset(dst=z8, value=0.0)
        nisa.dma_copy(dst=xq_h[T:T + 1, 0:H], src=z8, dge_mode=hw, engine=actq)
        zw = nl.ndarray((1, EW), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=zw, value=0.0)
        nisa.dma_copy(dst=affd.ap(pattern=[[EW, 1], [1, EW]], offset=T * EW), src=zw, dge_mode=hw, engine=sync)
    e0b = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e0b, src=e0.ap(pattern=[[0, PMAX], [1, 1]], offset=0), dge_mode=hw, engine=sync)
    e0f = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=e0f, src=e0b, engine=vec)
    iota_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)  # 0 .. E_L - 1 on every row
    nisa.iota(dst=iota_e, pattern=[[1, EL]], offset=0)

    # ---- 1. routing of rows R0 .. R0 + TH - 1
    n = TH
    for h2 in range(2):
        nisa.dma_copy(dst=xr[0:n, h2 * (H // 2):(h2 + 1) * (H // 2)],
                      src=x[R0:R0 + n, h2 * (H // 2):(h2 + 1) * (H // 2)], dge_mode=hw,
                      engine=sync if h2 == 0 else actq)
    ab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=ab[0:n, :], op=nl.abs, data=xr[0:n, :])
    sca = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # amax, A, 1 / A, tmp
    nisa.tensor_reduce(dst=sca[0:n, 0:1], op=nl.maximum, data=ab[0:n, :], axis=1)
    token_scales(sca[0:n, 1:2], sca[0:n, 2:3], sca[0:n, 0:1], sca[0:n, 3:4])
    x8 = nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=x8[0:n, :], data=xr[0:n, :], op0=nl.multiply, operand0=sca[0:n, 2:3], engine=vec)
    nisa.dma_copy(dst=xq_h[R0:R0 + n, 0:H], src=x8[0:n, :], dge_mode=hw, engine=actq)
    affA = nl.ndarray((PMAX, EW), dtype=f32, buffer=nl.sbuf)  # aff | A
    nisa.tensor_copy(dst=affA[0:n, EL:EW], src=sca[0:n, 1:2], engine=vec)
    w10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    id10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    if routes:
        tid_sb = nl.ndarray((PMAX, TOP_K), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tid_sb[0:n, :], src=tid_in[R0:R0 + n, 0:TOP_K], dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=w10[0:n, :], src=tw_in[R0:R0 + n, 0:TOP_K], dge_mode=hw, engine=actq)
        nisa.tensor_copy(dst=id10[0:n, :], src=tid_sb[0:n, :], engine=vec)
    else:
        xT = nl.ndarray((PMAX, KH, PMAX), dtype=bf16, buffer=nl.sbuf)  # K-tile k: columns k*128 .. k*128 + 127
        for k0 in range(0, KH, TRG):
            g = min(TRG, KH - k0)
            pt = nl.ndarray((PMAX, TRG, PMAX), dtype=bf16, buffer=nl.psum)
            for j in range(g):
                nisa.nc_transpose(dst=pt[:, j, 0:n], data=xr[0:n, (k0 + j) * PMAX:(k0 + j + 1) * PMAX],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xT[:, k0:k0 + g, 0:n], src=pt[:, 0:g, 0:n], engine=vec)
        gTb = [nl.ndarray((PMAX, GT_CH, E), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
        plg = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)
        for kc in range(KH // GT_CH):
            gb = gTb[kc % 2]
            nisa.dma_copy(dst=gb, src=gate_t.ap(pattern=[[E, PMAX], [PMAX * E, GT_CH], [1, E]],
                                                offset=kc * GT_CH * PMAX * E),
                          dge_mode=hw, engine=actq if kc % 2 else sync)
            for j in range(GT_CH):
                k = kc * GT_CH + j
                nisa.nc_matmul(dst=plg[0:n, 0:E], stationary=xT[:, k, 0:n], moving=gb[:, j, :], accumulate=k > 0)
        lg = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        lg2 = nl.ndarray((PMAX, E), dtype=f32, buffer=nl.sbuf)
        v8 = [nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        i8 = [nl.ndarray((PMAX, 8), dtype=u32, buffer=nl.sbuf) for _ in range(2)]
        nisa.tensor_copy(dst=lg[0:n, :], src=plg[0:n, 0:E], engine=vec)
        nisa.max8(dst=v8[0][0:n, :], src=lg[0:n, :])
        nisa.nc_match_replace8(dst=lg2[0:n, :], data=lg[0:n, :], vals=v8[0][0:n, :], imm=-3.0e38,
                               dst_idx=i8[0][0:n, :])
        nisa.max8(dst=v8[1][0:n, :], src=lg2[0:n, :])
        nisa.nc_match_replace8(dst=lg[0:n, :], data=lg2[0:n, :], vals=v8[1][0:n, :], imm=-3.0e38,
                               dst_idx=i8[1][0:n, :])
        v10 = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=v10[0:n, 0:8], src=v8[0][0:n, :], engine=vec)
        nisa.tensor_copy(dst=v10[0:n, 8:TOP_K], src=v8[1][0:n, 0:TOP_K - 8], engine=vec)
        nisa.tensor_copy(dst=id10[0:n, 0:8], src=i8[0][0:n, :], engine=vec)
        nisa.tensor_copy(dst=id10[0:n, 8:TOP_K], src=i8[1][0:n, 0:TOP_K - 8], engine=vec)
        # softmax over the 10 logits (fp32): exp(v - max) / sum
        sm = nl.ndarray((PMAX, 3), dtype=f32, buffer=nl.sbuf)  # -max, sum, 1 / sum
        nisa.tensor_scalar(dst=sm[0:n, 0:1], data=v8[0][0:n, 0:1], op0=nl.multiply, operand0=-1.0, engine=vec)
        ex = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=ex[0:n, :], op=nl.exp, data=v10[0:n, :], bias=sm[0:n, 0:1])
        nisa.tensor_reduce(dst=sm[0:n, 1:2], op=nl.add, data=ex[0:n, :], axis=1)
        nisa.reciprocal(dst=sm[0:n, 2:3], data=sm[0:n, 1:2])
        nisa.tensor_scalar(dst=w10[0:n, :], data=ex[0:n, :], op0=nl.multiply, operand0=sm[0:n, 2:3], engine=vec)
    # local ids (global - expert_start; outside [0, E_L) for other ranks' experts) and the dense affinities
    lid = nl.ndarray((PMAX, TOP_K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lid[0:n, :], data=id10[0:n, :], op0=nl.subtract, operand0=e0f[0:n, :], engine=vec)
    tmp_e = nl.ndarray((PMAX, EL), dtype=f32, buffer=nl.sbuf)
    for j in range(TOP_K):
        nisa.tensor_scalar(dst=affA[0:n, 0:EL] if j == 0 else tmp_e[0:n, :], data=iota_e[0:n, :], op0=nl.equal,
                           operand0=lid[0:n, j:j + 1], op1=nl.multiply, operand1=w10[0:n, j:j + 1], engine=vec)
        if j:
            nisa.tensor_tensor(dst=affA[0:n, 0:EL], data1=affA[0:n, 0:EL], data2=tmp_e[0:n, :], op=nl.add,
                               engine=vec)
    idi = nl.ndarray((PMAX, TOP_K), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idi[0:n, :], src=id10[0:n, :], engine=vec)
    nisa.dma_copy(dst=ids_out[R0:R0 + n, 0:TOP_K], src=idi[0:n, :], dge_mode=hw, engine=actq)
    nisa.dma_copy(dst=affd.ap(pattern=[[EW, n], [1, EW]], offset=R0 * EW), src=affA[0:n, :], dge_mode=hw,
                  engine=sync)
    if nprog > 1:
        nisa.core_barrier(data=affd, cores=(0, 1))
        nisa.core_barrier(data=xq_h, cores=(0, 1))
    if p1_only:  # diagnostics: phase 1 alone (router, scales, both barriers); its scratch read into a live sink
        sk1 = nl.ndarray((PMAX, EW + 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sk1[0:n, 0:EW], src=affd.ap(pattern=[[EW, n], [1, EW]], offset=R0 * EW), dge_mode=hw,
                      engine=sync)
        xs8 = nl.ndarray((PMAX, 1), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs8[0:n, :], src=xq_h[R0:R0 + n, 0:1], dge_mode=hw, engine=actq)
        nisa.tensor_copy(dst=sk1[0:n, EW:EW + 1], src=xs8[0:n, :], engine=vec)
        sk1r = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sk1r[0:n, :], op=nl.add, data=sk1[0:n, :], axis=1)
        sk1o = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sk1o[0:n, :], src=sk1r[0:n, :], engine=vec)
        nisa.dma_copy(dst=y_out.ap(pattern=[[H, n], [1, 1]], offset=R0 * H), src=sk1o[0:n, :], dge_mode=hw,
                      engine=sync)
        return y_out, ids_out

    # ---- 2. schedule (every row): token lists, rows per expert, the tile list and the trip count
    affl = nl.ndarray((PMAX, NT, EL), dtype=f32, buffer=nl.sbuf)
    mb = nl.ndarray((PMAX, NT, EL), dtype=bf16, buffer=nl.sbuf)  # mask = aff != 0
    for c in range(NT):
        nisa.dma_copy(dst=affl[0:rows_of[c], c, :], src=affd.ap(pattern=[[EW, rows_of[c]], [1, EL]],
                                                                 offset=c * PMAX * EW),
                      dge_mode=hw, engine=sync if c % 2 == 0 else actq)
        nisa.tensor_scalar(dst=mb[0:rows_of[c], c, :], data=affl[0:rows_of[c], c, :], op0=nl.not_equal,
                           operand0=0.0, engine=vec)
    ones_b = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_b, value=1.0)
    psch = nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum)  # rows per expert (accumulated), offset 0
    for c in range(NT):
        nisa.nc_matmul(dst=psch[0:EL, 0:1], stationary=mb[0:rows_of[c], c, :], moving=ones_b[0:rows_of[c], :],
                       accumulate=c > 0)
    # lists: mask^T with expert 8 g + k on partition 16 k, nonzero_with_count per group (pads: PADT)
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
        # affinity index t E_W + e and scale index t E_W + E_L (pads: the zero sink row T of affd)
        ecol = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ecol, data=pidx, op0=nl.add, operand0=float(g * GRP), engine=vec)
        lsf = nl.ndarray((PMAX, LW), dtype=f32, buffer=nl.sbuf)  # fp32 arithmetic (exact: < 2^24)
        nisa.tensor_copy(dst=lsf, src=lst, engine=vec)
        tff = nl.ndarray((PMAX, LW), dtype=f32, buffer=nl.sbuf)
        tfa = nl.ndarray((PMAX, LW), dtype=i32, buffer=nl.sbuf)
        tfs = nl.ndarray((PMAX, LW), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tff, data=lsf, op0=nl.multiply, operand0=float(EW), op1=nl.add, operand1=ecol,
                           engine=vec)
        nisa.tensor_copy(dst=tfa, src=tff, engine=vec)
        nisa.tensor_scalar(dst=tff, data=lsf, op0=nl.multiply, operand0=float(EW), op1=nl.add, operand1=float(EL),
                           engine=vec)
        nisa.tensor_copy(dst=tfs, src=tff, engine=vec)
        for dst_h, src_t, q in ((tok_h, lst, sync), (tfa_h, tfa, actq), (tfs_h, tfs, sync)):
            nisa.dma_copy(dst=dst_h.ap(pattern=[[LW, PMAX], [1, LW]], offset=g * PMAX * LW), src=src_t,
                          dge_mode=hw, engine=q)
    # tiles per expert bpe = #{j : j 128 < cnt}; inclusive cumsum over experts; the tile list (experts on partitions)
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
    thr = nl.ndarray((1, NTH), dtype=f32, buffer=nl.sbuf)  # 0, 2 nprog, 4 nprog, ...: the trip thresholds
    nisa.iota(dst=thr, pattern=[[2 * nprog, NTH]], offset=0)
    cmp = nl.ndarray((1, NTH), dtype=f32, buffer=nl.sbuf)  # trips: ceil(A / (2 nprog)) = #{k : 2 nprog k < A}
    nisa.tensor_scalar(dst=cmp, data=thr, op0=nl.less, operand0=srow[:, 1:2], engine=vec)
    nit_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=nit_f, op=nl.add, data=cmp, axis=1)
    nisa.tensor_scalar(dst=nit_f, data=nit_f, op0=nl.subtract, operand0=1.0, op1=nl.maximum, operand1=0.0,
                       engine=vec)  # the loop's trips; the last trip is peeled
    nit = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nit, src=nit_f, engine=vec)

    if route_only:  # diagnostics: routing and schedule alone; every scratch reaches the output (live sink, rule D1)
        ski = nl.ndarray((PMAX, 3, G), dtype=i32, buffer=nl.sbuf)  # the first PMAX entries of every group's lists
        for col, src_h in enumerate((tok_h, tfa_h, tfs_h)):
            nisa.dma_copy(dst=ski[:, col, :], src=src_h.ap(pattern=[[1, PMAX], [PMAX * LW, G]], offset=0),
                          dge_mode=hw, engine=sync if col % 2 == 0 else actq)
        ss = nl.ndarray((1, 2 * NB), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ss, src=sched.ap(pattern=[[2 * NB, 1], [1, 2 * NB]], offset=0), dge_mode=hw, engine=sync)
        sk = nl.ndarray((PMAX, 3 * G + 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=sk, value=0.0)
        nisa.tensor_copy(dst=sk[:, 0:3 * G], src=ski.reshape((PMAX, 3 * G)), engine=vec)
        ssf = nl.ndarray((1, 2 * NB), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ssf, src=ss, engine=vec)
        nisa.tensor_reduce(dst=sk[0:1, 3 * G:3 * G + 1], op=nl.add, data=ssf, axis=1)
        nisa.tensor_tensor(dst=sk[0:1, 0:1], data1=sk[0:1, 0:1], data2=nit_f, op=nl.add, engine=vec)
        skr = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=skr, op=nl.add, data=sk, axis=1)
        sko = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sko, src=skr, engine=vec)
        nisa.dma_copy(dst=y_out.ap(pattern=[[H, TH], [1, 1]], offset=R0 * H), src=sko[0:TH, :], dge_mode=hw,
                      engine=sync)
        return y_out, ids_out

    n_reg = nisa.register_alloc()
    nisa.register_load(dst=n_reg, src=nit)

    # ---- 3. expert tiles
    pos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    eid = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    row = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tk = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tfa_s = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    tfs_s = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    af = [nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]  # aff, A
    xr8 = [nl.ndarray((PMAX, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    gu_sb = [nl.ndarray((PMAX, KH, 2 * I), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    cg = [nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    cd = [nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    xq = nl.ndarray((PMAX, KH, R), dtype=fp8, buffer=nl.sbuf)  # (x / A)^T in E4M3, K-tile k = columns k*128 ..
    cgA = nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf)  # c_gu A per row
    scd = nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf)  # aff (A_h) c_dn per row
    hg = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
    th = nl.ndarray((PMAX, 5), dtype=f32, buffer=nl.sbuf)  # amax, tmp, A_h, 1 / A_h, aff A_h
    if down_dr:
        h32 = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
        hab = nl.ndarray((PMAX, I), dtype=f32, buffer=nl.sbuf)
        hq = nl.ndarray((PMAX, I), dtype=fp8, buffer=nl.sbuf)  # h / A_h in E4M3
        hT = nl.ndarray((PMAX, KD, R), dtype=fp8, buffer=nl.sbuf)
    else:
        hq = nl.ndarray((PMAX, I), dtype=bf16, buffer=nl.sbuf)  # h in BF16
        hT = nl.ndarray((PMAX, KD, R), dtype=bf16, buffer=nl.sbuf)
    for s in range(2):  # pad rows hold finite values (their outputs are never stored)
        nisa.memset(dst=af[s], value=0.0)
        nisa.memset(dst=xr8[s], value=0.0)
    gu_ch = _chunks(2 * I)
    dn_ch = _chunks(H)
    WT, WH = 2 * XTG * R, 2 * KD * R  # FP8 transpose PSUM tiles (2-byte slots)
    kernel_assert(WH <= 2048, f"I {I}: the h transposes must fit one PSUM bank")

    def fetch(s):
        """Slot s's position: its expert and its list offset."""
        for col, dst in ((0, eid[s]), (1, row[s])):
            nisa.dma_copy(dst=dst, src=sched.ap(pattern=[[2, 1], [1, 1]], offset=col, scalar_offset=pos[s],
                                                indirect_dim=0),
                          dge_mode=hw, engine=sync if col == 0 else actq)
        nisa.tensor_scalar(dst=pos[s], data=pos[s], op0=nl.add, operand0=2 * nprog, engine=vec)

    def load(s):
        """Slot s's scales, weights, token ids, affinities, A and rows."""
        nisa.dma_copy(dst=cg[s], src=c_gu.ap(pattern=[[0, PMAX], [1, C2]], offset=0, scalar_offset=eid[s],
                                             indirect_dim=0), dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=cd[s], src=c_dn.ap(pattern=[[0, PMAX], [1, KH]], offset=0, scalar_offset=eid[s],
                                             indirect_dim=0), dge_mode=hw, engine=actq)
        for h2 in range(2):  # gate/up: partition q, K-tile k <- row k*128 + q (K-tile halves)
            nisa.dma_copy(dst=gu_sb[s][:, h2 * KH2:(h2 + 1) * KH2, :],
                          src=wg.ap(pattern=[[2 * I, PMAX], [PMAX * 2 * I, KH2], [1, 2 * I]],
                                    offset=h2 * KH2 * PMAX * 2 * I, scalar_offset=eid[s], indirect_dim=0),
                          dge_mode=hw, engine=sync if h2 == 0 else actq)
        nisa.dma_copy(dst=dn_sb[s], src=wd.ap(pattern=[[H, PMAX], [PMAX * H, KD], [1, H]], offset=0,
                                              scalar_offset=eid[s], indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)  # the down matrix on a third queue (GpSimd's software DGE)
        for i, (dst, src_h) in enumerate(((tk[s], tok_h), (tfa_s[s], tfa_h), (tfs_s[s], tfs_h))):
            nisa.dma_copy(dst=dst[0:R, 0:1], src=src_h.ap(pattern=[[1, R], [1, 1]], offset=0, scalar_offset=row[s],
                                                          indirect_dim=0), dge_mode=hw,
                          engine=sync if i % 2 == 0 else actq)
        for col, idx in ((0, tfa_s[s]), (1, tfs_s[s])):
            nisa.dma_copy(dst=af[s][0:R, col:col + 1], src=affd.ap(pattern=[[1, R], [1, 1]], offset=0,
                                                                   vector_offset=idx[0:R, 0:1], indirect_dim=0))
        nisa.dma_copy(dst=xr8[s][0:R, 0:H], src=xq_h.ap(pattern=[[H, R], [1, H]], offset=0,
                                                         vector_offset=tk[s][0:R, 0:1], indirect_dim=0))

    def compute(s, ps_tr, ps_gu, ps_dn, ps_h):
        r = slice(0, R)  # the tile's rows (partitions)
        # the rows' running sums (after the previous tile's scatter), under the transposes and gate/up
        nisa.dma_copy(dst=yb[s][r, :], src=parts.ap(pattern=[[H, R], [1, H]], offset=p * PR * H,
                                                    vector_offset=tk[s][r, 0:1], indirect_dim=0))
        for q0 in range(0, KH, XTG):  # (x / A)^T in E4M3 (bit copies)
            pt = ps_tr[(q0 // XTG) % len(ps_tr)]
            g = min(XTG, KH - q0)
            for j in range(g):  # FP8 transpose mode writes PSUM with an element step of 2
                nisa.nc_transpose(dst=pt.ap(pattern=[[WT, PMAX], [2, R]], offset=2 * j * R),
                                  data=xr8[s][r, (q0 + j) * PMAX:(q0 + j + 1) * PMAX], engine=nisa.engine.tensor)
            src = pt.ap(pattern=[[WT, PMAX], [2 * R, g], [2, R]], offset=0)
            if (q0 // XTG) % 2 == 0:
                nisa.tensor_copy(dst=xq[:, q0:q0 + g, :], src=src, engine=vec)
            else:
                nisa.activation(dst=xq[:, q0:q0 + g, :], op=nl.copy, data=src)
        # gate/up: rows stationary [128, 2, R], weights moving [128, 2, <=512] (double_row), fp32 PSUM
        for k2 in range(KH2):
            for q, (n0, nq) in enumerate(gu_ch):
                nisa.nc_matmul(dst=ps_gu[q][r, 0:nq], stationary=xq[:, 2 * k2:2 * k2 + 2, :],
                               moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, n0:n0 + nq], accumulate=k2 > 0, perf_mode=DR)
        nisa.tensor_scalar(dst=cgA[r, :], data=cg[s][r, :], op0=nl.multiply, operand0=af[s][r, 1:2], engine=vec)
        hdst = h32 if down_dr else hq
        for b in range(KD):  # g = silu(G c A) (ScalarE), h = (U c A) g (Vector), 128 columns at a time
            cgate, cup = b * PMAX, I + b * PMAX
            pg = ps_gu[cgate // PSUM_FMAX][r, cgate % PSUM_FMAX:cgate % PSUM_FMAX + PMAX]
            pu = ps_gu[cup // PSUM_FMAX][r, cup % PSUM_FMAX:cup % PSUM_FMAX + PMAX]
            blk = slice(b * PMAX, (b + 1) * PMAX)
            nisa.activation(dst=hg[r, blk], op=nl.silu, data=pg, scale=cgA[r, b:b + 1])
            nisa.scalar_tensor_tensor(dst=hdst[r, blk], data=pu, op0=nl.multiply, operand0=cgA[r, KD + b:KD + b + 1],
                                      op1=nl.multiply, operand1=hg[r, blk])
        if down_dr:  # h / A_h per row over I, rounded once to E4M3
            nisa.activation(dst=hab[r, :], op=nl.abs, data=h32[r, :])
            nisa.tensor_reduce(dst=th[r, 0:1], op=nl.maximum, data=hab[r, :], axis=1)
            token_scales(th[r, 2:3], th[r, 3:4], th[r, 0:1], th[r, 1:2])
            nisa.tensor_scalar(dst=hq[r, :], data=h32[r, :], op0=nl.multiply, operand0=th[r, 3:4], engine=vec)
            nisa.tensor_tensor(dst=th[r, 4:5], data1=af[s][r, 0:1], data2=th[r, 2:3], op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=scd[r, :], data=cd[s][r, :], op0=nl.multiply, operand0=th[r, 4:5], engine=vec)
        else:
            nisa.tensor_scalar(dst=scd[r, :], data=cd[s][r, :], op0=nl.multiply, operand0=af[s][r, 0:1], engine=vec)
        for it in range(KD):
            if down_dr:
                nisa.nc_transpose(dst=ps_h.ap(pattern=[[WH, PMAX], [2, R]], offset=2 * it * R),
                                  data=hq[r, it * PMAX:(it + 1) * PMAX], engine=nisa.engine.tensor)
            else:
                nisa.nc_transpose(dst=ps_h[:, it * R:(it + 1) * R], data=hq[r, it * PMAX:(it + 1) * PMAX],
                                  engine=nisa.engine.tensor)
        nisa.activation(dst=hT, op=nl.copy, data=ps_h.ap(pattern=[[WH, PMAX], [2 * R, KD], [2, R]], offset=0)
                        if down_dr else ps_h.reshape((PMAX, KD, R)))
        # down: h rows stationary, the weights moving 512 columns at a time; y += D scd per 128-column block
        for q, (n0, nq) in enumerate(dn_ch):
            pd = ps_dn[q % 2]
            if down_dr:
                for i2 in range(KD // 2):
                    nisa.nc_matmul(dst=pd[r, 0:nq], stationary=hT[:, 2 * i2:2 * i2 + 2, :],
                                   moving=dn_sb[s][:, 2 * i2:2 * i2 + 2, n0:n0 + nq], accumulate=i2 > 0,
                                   perf_mode=DR)
                if KD % 2:
                    nisa.nc_matmul(dst=pd[r, 0:nq], stationary=hT[:, KD - 1, :],
                                   moving=dn_sb[s][:, KD - 1, n0:n0 + nq], accumulate=KD > 1)
            else:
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
        return ([nl.ndarray((PMAX, WT), dtype=fp8, buffer=nl.psum) for _ in range(min(2, -(-KH // XTG)))],
                [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(len(gu_ch))],
                [nl.ndarray((PMAX, PSUM_FMAX), dtype=f32, buffer=nl.psum) for _ in range(2)],
                nl.ndarray((PMAX, WH), dtype=fp8, buffer=nl.psum) if down_dr
                else nl.ndarray((PMAX, KD * R), dtype=bf16, buffer=nl.psum))

    # Prologue: slot 0 <- position p (ids and loads), slot 1's ids <- position nprog + p. Trip j: load slot 1
    # (position (2 j + 1) nprog + p), fetch slot 0's next ids, compute slot 0, load slot 0 (position (2 j + 2) nprog
    # + p, the next trip's), fetch slot 1's next ids, compute slot 1. Each fetch advances its slot by 2 nprog. The
    # last trip (peeled, always run: pad positions compute nothing that is stored) loads no next slot 0.
    nisa.memset(dst=pos[0], value=p)
    nisa.memset(dst=pos[1], value=p + nprog)
    fetch(0)
    load(0)
    fetch(1)

    def body(_):
        tiles = psum_tiles()
        load(1)
        fetch(0)
        compute(0, *tiles)
        load(0)
        fetch(1)
        compute(1, *tiles)

    nl.fori_loop(0, n_reg, body)
    tiles = psum_tiles()
    load(1)
    compute(0, *tiles)
    compute(1, *tiles)

    # ---- 4. y = partial 0 + partial 1 (fp32), rounded once to BF16; rows split between the programs
    if nprog > 1:
        nisa.core_barrier(data=parts, cores=(0, 1))
    for q in range(nprog):
        nisa.dma_copy(dst=yb[q][0:TH, :], src=parts[q * PR + R0:q * PR + R0 + TH, 0:H], dge_mode=hw,
                      engine=sync if q % 2 == 0 else actq)
    if nprog > 1:
        nisa.tensor_tensor(dst=xr[0:TH, :], data1=yb[0][0:TH, :], data2=yb[1][0:TH, :], op=nl.add, engine=vec)
    else:
        nisa.tensor_copy(dst=xr[0:TH, :], src=yb[0][0:TH, :], engine=vec)
    nisa.dma_copy(dst=y_out[R0:R0 + TH, 0:H], src=xr[0:TH, :], dge_mode=hw, engine=sync)
    return y_out, ids_out


# Entry point (a qualname of its own: libtorch_neuronx_lite keys its NKI NEFF cache on file, qualname, source and
# shapes)
def moe_decode_r1_fused_gu(x, gate_t, e0, w_gu, c_gu, w_dn, c_dn):
    """Round 1's fused decode MoE layer, gu numerics (gate/up double_row, BF16 h x FP8 down in normal mode)."""
    return _fused(x, gate_t, None, None, e0, w_gu, c_gu, w_dn, c_dn, down_dr=False)
