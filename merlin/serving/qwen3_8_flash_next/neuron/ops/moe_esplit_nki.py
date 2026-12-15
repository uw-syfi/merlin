"""Expert-split FP8 prefill MoE with the combine inside the kernel (plan 54, "esplit"; plan 55's table format).

`ESPLIT_VARIANTS[name](x, w_gu, s_gu, w_down, s_dn, hdr, idx, tt, zt, mt, cnt, sdim)
-> (out [T + 2 128, H] BF16, stage [(2 + NMB) 128 + 1, H] fp32)`; the routed rows are out's in the tables' chunk-tail
layout (`moe_esplit.out_layout`: world 1 = out[:T]; world W = what a reduce-scatter of the whole out over W ranks
hands each rank: its T / W rows, then 256 / W junk rows)
------------------------------------------------------------------------------------------------------------------
Each LNC2 program streams only the FP8 weights of the units it runs. A unit is one local expert and two row blocks
of 128 of its rows: block 0 holds rows with one local expert ("S"), block 1 rows with more ("M"); `moe_esplit` deals
the units to the programs and the two weight slots (A, B) evenly. Each trip of the loop runs 2 units per program:
load(B); compute(A); load(next A); compute(B). The next unit's x side (amax, quantization, the PE transposes) is
issued inside the current unit's compute, between its blocks, so the engines overlap.

One basic block per trip. neuronx-cc starts every basic block (each register loop's entry, back-edge, exit and the
code after it) with a cross-core barrier, a DMA drain and a semaphore reset on every engine (Pool "end-cb",
"drain", "barrier0", "sema-reset", "barrier1"):
- LNC2 lockstep (j207): both programs must reach the same sequence of them (BIRSim NCC_ISIM264 "Expected all cores
  to reach core synchronized op n"; on the device the core times out, as j207's first self-test did after program 0
  ran the k = 4 phase-2 loop once and program 1 the k = 5 one). Every loop's trip count comes from the one count row
  that both programs read.
- Overlap: a DMA in flight at a block boundary is drained there, so a loop body with 0/1-trip loops inside it (the
  j207 version: weight reload skip and per-block S / M writes, 12 per trip) exposes every weight load and write.
  The trip body here has no loop inside it: every DMA of a unit always runs, harmlessly where it has nothing to do
  (a null block reads x row 0 with affinity 0 and writes its y to its program's junk rows of out (T + 128 p ..) or
  its junk block of the stage (block p); a position past a program's zero tiles writes zeros to its junk rows), and
  every unit loads its expert's weights (no reload skip).

Every DMA runs at oob_mode error and stays inside its tensor (plan 45, j198 / j200: stores that rely on oob_mode
skip fault the device once enough kernels have run in a process): a block's pad rows are junk entries (x row 0,
affinity 0, the program's junk out row / stage row of their partition).

Writes. Block 0 ("S", tokens with one local expert): BF16(y) scattered straight to its out rows. Block 1 ("M", tokens
with more): fp32 y scattered to the stage, token-major (token t's local experts at rows 256 + moff(t) + j). A row's
affinity and stage row come from the token table tt (one 8-byte gather per row and block). After
`nisa.core_barrier(stage)`, phase 2 splits the multi-expert tokens between the programs: tiles of 128 tokens of one
class (local-expert count in (k_{g-1}, k_g], k = 2, 3, 5, K); a tile reads each token's (256 + moff, nloc) from tt and
gathers k_g stage rows (start + j for j < nloc, the stage's zero row for the rest); out row = BF16 of their fp32 sum
(in expert order). Rows with no local expert get a BF16 zero tile: one per position in the loop, the rest after it.

Numerics (mode):
- "dr" (x8pc, bit for bit the quantized operands of `fp8_dynamic.expert_pcb_tok`, token rows on partitions):
  - per token A from amax|x| (Vector tensor_scalar_reduce); x / A in place in BF16 (exact: A is a power of two);
  - 20 PE transposes, evacuated to FP8 (the one E4M3 rounding);
  - gate/up: TensorE double_row, the x^T K pairs stationary, the FP8 weights [128, 2, F] moving (F = 512 / 512 /
    256 columns); g, u = (G A) c (one Vector op per chunk, c per 128 columns; = (G c) A since A is a power of two);
  - silu (ScalarE), h = u silu(g) (Vector);
  - A_h from amax|h| over the 640 columns; hq = E4M3(h / A_h) (ScalarE);
  - hq^T by identity matmuls (fp32 PSUM, exact), evacuated to FP8;
  - down: double_row on the I-tile pairs (0, 1), (2, 3) plus a normal FP8 matmul for tile 4, 512 output columns
    per PSUM bank; y = (D (aff A_h)) c_dn (Vector), BF16(y) (ScalarE).
- "p16" (`moe_esplit.expert_p16`): the same weights and layout, BF16 x and h, normal matmuls (BF16 stationary x FP8
  moving): g = silu(G c_g), h = BF16((U c_u) g), y = (D aff) c_dn.

Tables (`moe_esplit.esplit_tables`; `moe_prep`'s device prep emits the same bytes), U unit positions per program:
- hdr [nprog U, 1] int32: program p's row p U + u = the expert of its unit at position u (weights and scales);
- idx [nprog U, 128, 5] int32 (program p's rows from p U): x rows of block 0, of block 1, out rows of block 0,
  token-table rows of block 0, of block 1 (t (E_L + 1) + e);
- tt [T (E_L + 1) + 257, 2] int32: row t (E_L + 1) + e = (affinity bits (fp32), stage row), t (E_L + 1) + E_L = (256 +
  moff(t), nloc(t)); tail rows: (0, junk stage row r) for r < 256 (a pad entry of program p, row q: r = 128 p + q),
  (ZR, 0) (a phase-2 pad);
- zt [nprog NZR, 128] int32: zero tiles (one per position, then cnt[0, 1] more);
- mt [nprog NG NMTG, 128, 2] int32: phase-2 tiles (out row, token-table row t (E_L + 1) + E_L), class g of program p
  from row (p NG + g) NMTG (static regions);
- cnt [1, 3 + K] int32 (joint): n - 1 (loop trips; the last trip runs after the loop without the next prefetch),
  zero tiles after the loop, the stage rows in use (unused here), phase-2 tiles per class, 0 ...;
- sdim [1, NMB] int32: shape only, the stage's slot blocks (after the nprog junk blocks).
A pad entry (past a block's rows, a null block, a position past the units) reads x row 0 with affinity 0 and writes
its y to its program's junk rows of out / junk block of the stage.

Ablations (wrong results; rule D1: one element of everything they keep reaches a sink written to out at the end):
- "dma": every DMA of the kernel, no compute;
- "dma_w": the per-unit header and weight loads alone;
- "pe": every engine instruction of the loop, no DMA in it (expert 0's weights resident in both slots);
- "when": es_dr plus the j207 version's 12 register loops per trip (0-trip, an empty body each, where its weight
  loads, writes and zero tiles were): what the block boundaries cost.
"""

import hashlib
import inspect
import sys

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_fp8x8_nki import token_scales

PMAX = 128
NB = 2  # row blocks per unit: block 0 "S" (one local expert), block 1 "M" (more)
HD = 1  # header columns per program: the unit's expert
IDXC = 5  # idx columns: x rows of block 0, of block 1, out rows of block 0, token-table rows of block 0, of block 1


def k_groups(K: int) -> tuple:
    """Phase-2 classes: a multi-expert token with k local experts belongs to the first class kg >= k; a class's
    tiles gather kg stage rows (the zero row past a token's own). 4 register loops instead of K - 1: each costs its
    block boundaries."""
    return tuple(g for g in (2, 3, 5) if g < K) + (K,)


DR = nisa.matmul_perf_mode.double_row
GU_CHUNKS = ((0, 512), (512, 512), (1024, 256))  # gate/up moving column chunks of the [H, 2I] weights
W_KCH = 5  # gate/up weight K-tiles per DMA (5 x 1280 B per partition)
DN_TCH = ((0, 2), (2, 4), (4, 5))  # down weight I-tiles per DMA (<= 5120 B per partition)
X_BANK = 1024  # bf16 elements of one 2 KiB PSUM bank


def _esplit(x, w_gu, s_gu, w_down, s_dn, hdr, idx, tt, zt, mt, cnt, sdim, mode="dr", sa=False, ablate=None):
    T = x.shape[0]
    H = s_dn.shape[1] * PMAX
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    KH, KD = H // PMAX, I // PMAX
    C2, I2 = 2 * KD, 2 * I
    NC = H // 512
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    R2 = idx.shape[0]
    R = R2 // nprog  # unit positions (rows per program)
    NZR = zt.shape[0] // nprog
    NMT = mt.shape[0] // nprog
    K = cnt.shape[1] - 3
    NG = len(k_groups(K))
    NMTG = NMT // NG  # phase-2 tiles per class (static region)
    NMB = sdim.shape[1]
    dr = mode in ("dr", "dr8")
    x8 = mode == "dr8"  # plan 72: x is K1 v2's gathered FP8 payload [T, H / 2 + 2] (BF16 view: E4M3 bytes, A's bits)
    XW = H // 2 + 2 if x8 else H  # x's row (elements of x's dtype)
    dma_all, dma_w, pe_only, whens = ablate == "dma", ablate == "dma_w", ablate == "pe", ablate == "when"
    compute_on = ablate in (None, "pe", "when")  # the engines' work of the loop
    io_on = ablate in (None, "dma", "when")  # x rows, out / stage writes, zero rows, phase 2
    kernel_assert(mode in ("dr", "dr8", "p16") and ablate in (None, "dma", "dma_w", "pe", "when"),
                  f"mode {mode} ablate {ablate}")
    kernel_assert(tuple(x.shape) == (T, XW), f"x [T, {XW}]")
    kernel_assert(H % 512 == 0 and I == 5 * PMAX and KH % W_KCH == 0, f"H % 512 == 0 and I = 640: {H}, {I}")
    kernel_assert(tuple(w_gu.shape) == (EL, H * I2) and tuple(w_down.shape) == (EL, I * H), "weights [E_L, ...]")
    kernel_assert(tuple(s_gu.shape) == (EL, C2) and tuple(s_dn.shape) == (EL, KH), "scales [E_L, 2I/128] / [E_L, H/128]")
    TT = T * (EL + 1)  # token-table rows (+ 257 tail rows)
    kernel_assert(R2 == nprog * R and R >= 2 and tuple(hdr.shape) == (R2, HD)
                  and tuple(idx.shape) == (R2, PMAX, IDXC) and tuple(tt.shape) == (TT + nprog * PMAX + 1, 2),
                  "hdr / idx / tt shapes")
    kernel_assert(tuple(zt.shape) == (nprog * NZR, PMAX) and tuple(mt.shape) == (nprog * NMT, PMAX, 2)
                  and sdim.shape[0] == 1 and K >= 2 and NMT == NG * NMTG, "zt / mt / cnt / sdim")
    fp8, bf16, f32, i32 = nl.float8_e4m3, nl.bfloat16, nl.float32, nl.int32
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_down if w_down.dtype == fp8 else w_down.view(fp8)
    hw = nisa.dge_mode.hwdge
    sync, actq = nisa.engine.sync, nisa.engine.scalar
    vec, act, pe = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    out = nl.ndarray((T + nprog * PMAX, H), dtype=bf16, buffer=nl.shared_hbm)  # + each program's junk rows
    ZR = (nprog + NMB) * PMAX  # the stage's zero row (the missing slots of a phase-2 row with fewer than its k)
    stage = nl.ndarray((ZR + 1, H), dtype=f32, buffer=nl.shared_hbm)  # junk blocks, slot blocks, the zero row

    # ---- SBUF (per partition: weights 2 x 38.4 KB, x rows 2 x 10 KB, y 2 x 10 KB + 2 x 5 KB, ...)
    pos = [nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    hd = [nl.ndarray((1, HD), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
    ixg = [nl.ndarray((PMAX, NB), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # x rows
    ixo = [nl.ndarray((PMAX, 3), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # S out rows, S / M token-table rows
    afs = [nl.ndarray((PMAX, 2 * NB), dtype=i32, buffer=nl.sbuf) for _ in range(2)]  # per block: affinity bits, stage row
    af = [a.view(f32) for a in afs]  # the affinity of block j: af[s][:, 2 j]
    sg = [nl.ndarray((PMAX, C2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    sd = [nl.ndarray((PMAX, KH), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    gu_sb = [nl.ndarray((PMAX, KH, I2), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    dn_sb = [nl.ndarray((PMAX, KD, H), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
    xr = [nl.ndarray((PMAX, NB, H), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    if x8:  # the gathered payload rows (E4M3 bytes, then A's fp32 bits)
        xr8 = [nl.ndarray((PMAX, NB, XW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    xdt = fp8 if dr else bf16
    xT = [nl.ndarray((PMAX, KH, NB * PMAX), dtype=xdt, buffer=nl.sbuf) for _ in range(2)]
    gu32 = [nl.ndarray((PMAX, I2), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
    hh = [nl.ndarray((PMAX, I), dtype=f32 if dr else bf16, buffer=nl.sbuf) for _ in range(NB)]
    hdt = fp8 if dr else bf16
    hT = [nl.ndarray((PMAX, KD, PMAX), dtype=hdt, buffer=nl.sbuf) for _ in range(NB)]
    y = [nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
    yb = [nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]
    if dr:
        if not x8:
            xab = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)  # |x| (discarded)
        amx, sa_, sia = ([nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf) for _ in range(2)] for _ in range(3))
        stx = nl.ndarray((PMAX, NB), dtype=f32, buffer=nl.sbuf)
        hq = [nl.ndarray((PMAX, I), dtype=fp8, buffer=nl.sbuf) for _ in range(NB)]
        amh, sah, siah, saf, sth = ([nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(NB)]
                                    for _ in range(5))
        one = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        eye = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
        ident = nl.ndarray((PMAX, PMAX), dtype=fp8, buffer=nl.sbuf)
        nisa.memset(dst=one, value=1.0)
        nisa.affine_select(dst=eye, pattern=[[-1, PMAX]], channel_multiplier=1, on_true_tile=one, on_false_value=0.0,
                           cmp_op=nl.equal, offset=0)
        nisa.tensor_copy(dst=ident, src=eye, engine=vec)
        for s in range(2):
            nisa.memset(dst=amx[s], value=0.0)
    if ablate is not None:
        sk = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
        sk8 = nl.ndarray((PMAX, 8), dtype=f32, buffer=nl.sbuf)
        skb = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=sk, value=0.0)
        nisa.memset(dst=sk8, value=0.0)
    for s in range(2):  # finite operands before the first loads (pe: never loaded)
        nisa.memset(dst=xr[s], value=1.0 if pe_only else 0.0)
        if x8:
            nisa.memset(dst=xr8[s], value=0.0)
        nisa.memset(dst=af[s], value=1.0 if pe_only else 0.0)
        if pe_only:
            for j in range(NB):
                nisa.memset(dst=afs[s][:, 2 * j + 1:2 * j + 2], value=0)
    for j in range(NB):
        nisa.memset(dst=y[j], value=0.0)
        nisa.memset(dst=yb[j], value=0.0)
    if pe_only:  # resident weights, unit scales: the loops move no data
        for s in range(2):
            nisa.memset(dst=sg[s], value=1.0)
            nisa.memset(dst=sd[s], value=1.0)
            nisa.dma_copy(dst=gu_sb[s], src=wg.ap(pattern=[[I2, PMAX], [PMAX * I2, KH], [1, I2]], offset=0),
                          dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=dn_sb[s], src=wd.ap(pattern=[[H, PMAX], [PMAX * H, KD], [1, H]], offset=0),
                          dge_mode=hw, engine=actq)

    NCNT = 3 + K
    cnt_sb = nl.ndarray((1, NCNT), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[0:1, 0:NCNT])  # joint: both programs drive their loops from this row
    n_reg, zrem_reg, r2 = (nisa.register_alloc() for _ in range(3))
    nisa.register_load(dst=n_reg, src=cnt_sb[0:1, 0:1])
    nisa.register_load(dst=zrem_reg, src=cnt_sb[0:1, 1:2])
    if whens:  # ablation "when": 0-trip loops, each with an empty-ish body
        r_x = nisa.register_alloc()
        zf = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=zf, value=0)
        dmy = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)

    # PSUM: 8 banks, one accumulation group or one transpose group per bank (transposes never share a bank with
    # matmuls, NCC_IGCA074). A PSUM tile accessed in two blocks of the program fails in neuronx-cc (NCC_IBIR092) and
    # every register loop starts new blocks, so each stretch between them allocates its own tiles (`fresh`).
    cur, rot = {}, {"x": 0, "gu": 0, "dn": 0}

    def fresh():
        cur["x"] = [nl.ndarray((PMAX, X_BANK), dtype=bf16, buffer=nl.psum) for _ in range(2)]  # transposes only
        cur["gu"] = [nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum) for _ in range(3)]
        cur["dn"] = [nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum) for _ in range(3)]  # matmuls (dr: and h^T)

    def nxt(kind):
        banks = cur[kind]
        b = banks[rot[kind] % len(banks)]
        rot[kind] += 1
        return b

    def rows_ap(t, col, w=H):
        return t.ap(pattern=[[w, PMAX], [1, w]], offset=0, vector_offset=col, indirect_dim=0)

    def sink(regions):
        for i, rg in enumerate(regions):
            nisa.tensor_reduce(dst=sk8[:, i:i + 1], op=nl.add, data=rg, axis=tuple(range(1, len(rg.shape))))
        nisa.tensor_reduce(dst=sk8[:, 7:8], op=nl.add, data=sk8[:, 0:len(regions)], axis=1)
        nisa.tensor_tensor(dst=sk, data1=sk, data2=sk8[:, 7:8], op=nl.add, engine=vec)

    def boundary():
        """Ablation "when": one 0-trip register loop (the block boundaries of one of the j207 version's 0/1 loops)."""
        if whens:
            nisa.register_load(dst=r_x, src=zf)
            nl.fori_loop(0, r_x, lambda _: nisa.memset(dst=dmy, value=0.0))

    # ---- zero rows
    if io_on:
        zb = nl.ndarray((PMAX, H), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=zb, value=0.0)
        zsb = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        zpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.memset(dst=zpos, value=p * NZR)

    def zero_tile():
        nisa.dma_copy(dst=zsb, src=zt.ap(pattern=[[1, PMAX], [1, 1]], offset=0, scalar_offset=zpos, indirect_dim=0),
                      dge_mode=hw, engine=sync)
        nisa.tensor_scalar(dst=zpos, data=zpos, op0=nl.add, operand0=1, engine=vec)
        nisa.dma_copy(dst=rows_ap(out, zsb), src=zb)

    # ---- one unit: loads (every DMA always runs)
    def load(s):
        if pe_only:
            return
        ib = p * R * PMAX * IDXC  # program p's first idx row (static)
        nisa.dma_copy(dst=hd[s], src=hdr.ap(pattern=[[HD, 1], [1, HD]], offset=p * R * HD, scalar_offset=pos[s],
                                            indirect_dim=0), dge_mode=hw, engine=sync)
        if io_on:
            nisa.dma_copy(dst=ixg[s], src=idx.ap(pattern=[[IDXC, PMAX], [1, NB]], offset=ib, scalar_offset=pos[s],
                                                 indirect_dim=0), dge_mode=hw, engine=sync)
            for j in range(NB):
                if x8:
                    nisa.dma_copy(dst=xr8[s][:, j, :], src=rows_ap(x, ixg[s][:, j:j + 1], XW))
                else:
                    nisa.dma_copy(dst=xr[s][:, j, :], src=rows_ap(x, ixg[s][:, j:j + 1]))
        we = hd[s][0:1, 0:1]
        n_w = 0
        for k0 in range(0, KH, W_KCH):  # gate/up: partition q, K-tile k <- weight row k 128 + q
            nisa.dma_copy(dst=gu_sb[s][:, k0:k0 + W_KCH, :],
                          src=wg.ap(pattern=[[I2, PMAX], [PMAX * I2, W_KCH], [1, I2]], offset=k0 * PMAX * I2,
                                    scalar_offset=we, indirect_dim=0),
                          dge_mode=hw, engine=actq if sa and n_w % 2 else sync)
            n_w += 1
        for d0, d1 in DN_TCH:  # down: partition q, I-tile t <- row t 128 + q
            nisa.dma_copy(dst=dn_sb[s][:, d0:d1, :],
                          src=wd.ap(pattern=[[H, PMAX], [PMAX * H, d1 - d0], [1, H]], offset=d0 * PMAX * H,
                                    scalar_offset=we, indirect_dim=0),
                          dge_mode=hw, engine=actq if sa and n_w % 2 else sync)
            n_w += 1
        boundary()
        if not dma_w:
            nisa.dma_copy(dst=sg[s], src=s_gu.ap(pattern=[[0, PMAX], [1, C2]], offset=0, scalar_offset=we,
                                                 indirect_dim=0), dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=sd[s], src=s_dn.ap(pattern=[[0, PMAX], [1, KH]], offset=0, scalar_offset=we,
                                                 indirect_dim=0), dge_mode=hw, engine=sync)
        if io_on:  # block 0's out rows, both blocks' token-table rows: (affinity, stage row) per row
            nisa.dma_copy(dst=ixo[s], src=idx.ap(pattern=[[IDXC, PMAX], [1, 3]], offset=ib + NB, scalar_offset=pos[s],
                                                 indirect_dim=0), dge_mode=hw, engine=sync)
            for j in range(NB):
                nisa.dma_copy(dst=afs[s][:, 2 * j:2 * j + 2],
                              src=tt.ap(pattern=[[2, PMAX], [1, 2]], offset=0, vector_offset=ixo[s][:, 1 + j:2 + j],
                                        indirect_dim=0))
        nisa.tensor_scalar(dst=pos[s], data=pos[s], op0=nl.add, operand0=2, engine=vec)

    # ---- one unit: the x side (amax, x / A in place, transposes to x^T)
    def x_a(s, NBp=NB):
        if not dr:
            return
        if x8:  # A from the payload (K1 v2 computed it as below on the row's own rank)
            nisa.tensor_copy(dst=sa_[s][:, 0:NBp], src=xr8[s].view(f32)[:, 0:NBp, H // 4], engine=vec)
            return
        for j in range(NBp):
            nisa.tensor_scalar_reduce(dst=xab, data=xr[s][:, j, :], op0=nl.abs, operand0=0.0, reduce_op=nl.maximum,
                                      reduce_res=amx[s][:, j:j + 1])
        token_scales(sa_[s], sia[s], amx[s], stx)

    def x_b(s, NBp=NB):
        if not dr:
            return
        for j in range(NBp):
            if x8:  # E4M3 -> BF16 (exact); the transposes' FP8 evacuation then returns the same bytes
                nisa.activation(dst=xr[s][:, j, :], op=nl.copy, data=xr8[s].view(fp8)[:, j, 0:H])
            else:
                nisa.activation(dst=xr[s][:, j, :], op=nl.copy, data=xr[s][:, j, :], scale=sia[s][:, j:j + 1])

    def x_c(s, NBp=NB):
        W = NBp * PMAX
        per = X_BANK // W  # K-tiles per bank
        for k0 in range(0, KH, per):
            n = min(per, KH - k0)
            pt = nxt("x")
            for kk in range(n):
                for j in range(NBp):
                    nisa.nc_transpose(dst=pt[:, kk * W + j * PMAX:kk * W + (j + 1) * PMAX],
                                      data=xr[s][:, j, (k0 + kk) * PMAX:(k0 + kk + 1) * PMAX], engine=pe)
            nisa.tensor_copy(dst=xT[s][:, k0:k0 + n, 0:W], src=pt[:, 0:n * W].reshape_dim(1, (n, W)), engine=act)

    # ---- one block: gate/up, h, h^T, down, writes
    def block_gu(s, j):
        rs = slice(j * PMAX, (j + 1) * PMAX)
        for c0, F in GU_CHUNKS:
            pk = nxt("gu")[:, 0:F]
            if dr:
                for k2 in range(KH // 2):
                    nisa.nc_matmul(dst=pk, stationary=xT[s][:, 2 * k2:2 * k2 + 2, rs],
                                   moving=gu_sb[s][:, 2 * k2:2 * k2 + 2, c0:c0 + F], accumulate=k2 > 0, perf_mode=DR)
            else:
                for k in range(KH):
                    nisa.nc_matmul(dst=pk, stationary=xT[s][:, k, rs], moving=gu_sb[s][:, k, c0:c0 + F],
                                   accumulate=k > 0)
            nb = F // PMAX
            cb = sg[s][:, c0 // PMAX:c0 // PMAX + nb].expand_dim(2).broadcast(2, PMAX)
            dst = gu32[j][:, c0:c0 + F].reshape_dim(1, (nb, PMAX))
            src = pk.reshape_dim(1, (nb, PMAX))
            if dr:
                nisa.scalar_tensor_tensor(dst=dst, data=src, op0=nl.multiply, operand0=sa_[s][:, j:j + 1],
                                          op1=nl.multiply, operand1=cb)
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=cb, op=nl.multiply, engine=vec)

    def h_a(s, j):
        nisa.activation(dst=gu32[j][:, 0:I], op=nl.silu, data=gu32[j][:, 0:I])
        nisa.tensor_tensor(dst=hh[j], data1=gu32[j][:, I:I2], data2=gu32[j][:, 0:I], op=nl.multiply, engine=vec)
        if dr:
            nisa.tensor_scalar_reduce(dst=gu32[j][:, I:I2], data=hh[j], op0=nl.abs, operand0=0.0,
                                      reduce_op=nl.maximum, reduce_res=amh[j])
            token_scales(sah[j], siah[j], amh[j], sth[j])
            nisa.tensor_tensor(dst=saf[j], data1=af[s][:, 2 * j:2 * j + 1], data2=sah[j], op=nl.multiply, engine=vec)

    def h_b(j):
        if dr:
            nisa.activation(dst=hq[j], op=nl.copy, data=hh[j], scale=siah[j])

    def h_t(j):
        if dr:  # identity matmuls: hq^T in fp32 PSUM (exact), evacuated to FP8
            pa, pb = nxt("dn"), nxt("dn")
            for t in range(KD):
                dst = pa[:, t * PMAX:(t + 1) * PMAX] if t < 4 else pb[:, 0:PMAX]
                nisa.nc_matmul(dst=dst, stationary=hq[j][:, t * PMAX:(t + 1) * PMAX], moving=ident, accumulate=False)
            nisa.tensor_copy(dst=hT[j][:, 0:4, :], src=pa.reshape((PMAX, 4, PMAX)), engine=act)
            nisa.tensor_copy(dst=hT[j][:, 4, :], src=pb[:, 0:PMAX], engine=act)
        else:
            pt = nxt("x")
            for t in range(KD):
                nisa.nc_transpose(dst=pt[:, t * PMAX:(t + 1) * PMAX], data=hh[j][:, t * PMAX:(t + 1) * PMAX], engine=pe)
            nisa.tensor_copy(dst=hT[j], src=pt[:, 0:KD * PMAX].reshape_dim(1, (KD, PMAX)), engine=act)

    def down(s, j):
        fac = saf[j] if dr else af[s][:, 2 * j:2 * j + 1]
        for hc in range(NC):
            cs = slice(hc * 512, (hc + 1) * 512)
            pd = nxt("dn")
            if dr:
                nisa.nc_matmul(dst=pd, stationary=hT[j][:, 0:2, :], moving=dn_sb[s][:, 0:2, cs], accumulate=False,
                               perf_mode=DR)
                nisa.nc_matmul(dst=pd, stationary=hT[j][:, 2:4, :], moving=dn_sb[s][:, 2:4, cs], accumulate=True,
                               perf_mode=DR)
                nisa.nc_matmul(dst=pd, stationary=hT[j][:, 4, :], moving=dn_sb[s][:, 4, cs], accumulate=True)
            else:
                for t in range(KD):
                    nisa.nc_matmul(dst=pd, stationary=hT[j][:, t, :], moving=dn_sb[s][:, t, cs], accumulate=t > 0)
            cd = sd[s][:, hc * 4:(hc + 1) * 4].expand_dim(2).broadcast(2, PMAX)
            nisa.scalar_tensor_tensor(dst=y[j][:, cs].reshape_dim(1, (4, PMAX)), data=pd.reshape((PMAX, 4, PMAX)),
                                      op0=nl.multiply, operand0=fac, op1=nl.multiply, operand1=cd)
            if io_on and j == 0:  # block 0 (S): BF16(y) to out; block 1 (M): fp32 y to the stage
                nisa.tensor_copy(dst=yb[j][:, cs], src=y[j][:, cs], engine=act)

    def writes(s, j):
        """Block 0 (S): BF16(y) scattered to its out rows; block 1 (M): fp32 y scattered to its stage rows (token-major
        slots). Always (a null block's y is 0, written to the program's junk rows / junk stage block)."""
        if not io_on:
            return
        if j == 0:
            nisa.dma_copy(dst=rows_ap(out, ixo[s][:, 0:1]), src=yb[0])
        else:
            nisa.dma_copy(dst=rows_ap(stage, afs[s][:, 3:4]), src=y[1])
        boundary()
        boundary()

    def compute(s, nx):
        """Unit in slot s; the x side of the next unit (slot nx; None: no next unit) in between its blocks."""
        if dma_w:
            sink([gu_sb[s][:, :, I2 - 1:I2], dn_sb[s][:, :, H - 1:H]])
            return
        if dma_all:
            sink([gu_sb[s][:, :, I2 - 1:I2], dn_sb[s][:, :, H - 1:H], xr[s][:, 0:NB, H - 1:H], sg[s], sd[s],
                  af[s][:, 0:2 * NB]])
            for j in range(NB):
                writes(s, j)
            return
        fresh()
        block_gu(s, 0)
        h_a(s, 0)
        h_b(0)
        if nx is not None:
            x_a(nx, NB)
        block_gu(s, 1)
        h_a(s, 1)
        if nx is not None:
            x_b(nx, NB)
        h_t(0)
        down(s, 0)
        writes(s, 0)
        fresh()
        if nx is not None:
            x_c(nx, NB)
        h_b(1)
        h_t(1)
        down(s, 1)
        writes(s, 1)
        if pe_only:
            sink([y[j][:, 0:1] for j in range(NB)])

    def half(s, nx):
        compute(s, nx)
        if io_on:
            zero_tile()
            boundary()

    # ---- the loop: prologue load(A) + its x side; n - 1 trips of load(B), compute(A), load(next A), compute(B);
    # the last trip after the loop, without the next prefetch. Positions 2 i (slot A) and 2 i + 1 (slot B).
    nisa.memset(dst=pos[0], value=0)  # the unit position (both programs: the shared header row)
    nisa.memset(dst=pos[1], value=1)
    load(0)
    if compute_on:
        fresh()
        x_a(0, NB)
        x_b(0, NB)
        x_c(0, NB)

    def body(_):
        load(1)
        half(0, 1)
        load(0)
        half(1, 0)

    nl.fori_loop(0, n_reg, body)
    load(1)
    half(0, 1)
    half(1, None)

    # ---- the zero tiles left, the barrier, phase 2: BF16 of the sum of each multi-expert token's stage rows
    if io_on:
        nl.fori_loop(0, zrem_reg, lambda _: zero_tile())
        zrow = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=zrow, value=0.0)
        nisa.dma_copy(dst=stage[ZR:ZR + 1, 0:H], src=zrow)  # both programs: the same bytes
        if nprog > 1:
            nisa.core_barrier(stage, (0, 1))
        mpos = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        mix = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)  # out row, token-table row
        snl = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)  # 256 + moff, nloc
        snf = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)
        jk = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)  # 0 .. K - 1 on every row
        nisa.iota(dst=jk, pattern=[[1, K]], offset=0)
        ixf = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        ixm = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        mix_k = nl.ndarray((PMAX, K), dtype=i32, buffer=nl.sbuf)  # the stage rows: start + j for j < nloc, else ZR
        y2 = nl.ndarray((PMAX, H), dtype=f32, buffer=nl.sbuf)
        ta, tbs, tc = y[0], (y[1], y2), yb[0]  # two gather buffers: a gather overlaps the previous add
        for g, k in enumerate(k_groups(K)):
            def body2(_, k=k):
                nisa.dma_copy(dst=mix, src=mt.ap(pattern=[[2, PMAX], [1, 2]], offset=0, scalar_offset=mpos,
                                                 indirect_dim=0), dge_mode=hw, engine=sync)
                nisa.tensor_scalar(dst=mpos, data=mpos, op0=nl.add, operand0=1, engine=vec)
                nisa.dma_copy(dst=snl, src=tt.ap(pattern=[[2, PMAX], [1, 2]], offset=0, vector_offset=mix[:, 1:2],
                                                 indirect_dim=0))
                nisa.tensor_copy(dst=snf, src=snl, engine=vec)
                nisa.tensor_scalar(dst=ixf[:, 0:k], data=jk[:, 0:k], op0=nl.add, operand0=snf[:, 0:1],
                                   op1=nl.subtract, operand1=float(ZR), engine=vec)  # start + j - ZR
                nisa.tensor_scalar(dst=ixm[:, 0:k], data=jk[:, 0:k], op0=nl.less, operand0=snf[:, 1:2], engine=vec)
                nisa.tensor_tensor(dst=ixf[:, 0:k], data1=ixf[:, 0:k], data2=ixm[:, 0:k], op=nl.multiply, engine=vec)
                nisa.tensor_scalar(dst=mix_k[:, 0:k], data=ixf[:, 0:k], op0=nl.add, operand0=float(ZR), engine=vec)
                nisa.dma_copy(dst=ta, src=rows_ap(stage, mix_k[:, 0:1]))
                for i in range(1, k):
                    tb = tbs[i % 2]
                    nisa.dma_copy(dst=tb, src=rows_ap(stage, mix_k[:, i:i + 1]))
                    if dma_all:
                        sink([tb[:, H - 1:H]])
                    else:
                        nisa.tensor_tensor(dst=ta, data1=ta, data2=tb, op=nl.add, engine=vec)
                if dma_all:
                    sink([ta[:, H - 1:H]])
                else:
                    nisa.tensor_copy(dst=tc, src=ta, engine=act)
                nisa.dma_copy(dst=rows_ap(out, mix[:, 0:1]), src=tc)

            nisa.memset(dst=mpos, value=(p * NG + g) * NMTG)  # class g's static region of program p
            nisa.register_load(dst=r2, src=cnt_sb[0:1, 3 + g:4 + g])
            nl.fori_loop(0, r2, body2)
    if ablate is not None:  # the sink reaches the output (program p's first row, column 0)
        nisa.tensor_copy(dst=skb, src=sk, engine=vec)
        r0 = p * (T // nprog)
        nisa.dma_copy(dst=out[r0:r0 + 1, 0:1], src=skb[0:1, 0:1])
    return out, stage


# The NEFF cache key covers the jitted function's own source and qualname, not the helpers it calls (j171), and a
# cache may outlive a job: every variant's qualname carries a hash of this file.
SRC_TAG = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:10]


def _variant(name, **kw):
    def kern(x, w_gu, s_gu, w_down, s_dn, hdr, idx, tt, zt, mt, cnt, sdim):
        return _esplit(x, w_gu, s_gu, w_down, s_dn, hdr, idx, tt, zt, mt, cnt, sdim, **kw)

    kern.__name__ = kern.__qualname__ = f"moe_esplit_{name}_{SRC_TAG}"  # one NEFF cache key per variant and source
    return kern


# name -> kernel options
ESPLIT_SPECS = {"es_dr": dict(), "es_dr_sa": dict(sa=True), "es_p16": dict(mode="p16"), "es_dma": dict(ablate="dma"),
                "es_dma_w": dict(ablate="dma_w"), "es_pe": dict(ablate="pe"), "es_when": dict(ablate="when"),
                "es_dr8": dict(mode="dr8")}
ESPLIT_VARIANTS = {n: _variant(n, **kw) for n, kw in ESPLIT_SPECS.items()}
ESPLIT_MODE = {n: kw.get("mode", "dr") for n, kw in ESPLIT_SPECS.items()}
ESPLIT_ABLATE = {n: kw.get("ablate") for n, kw in ESPLIT_SPECS.items()}
