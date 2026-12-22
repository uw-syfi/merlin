"""NKI kernels of the sharded QSA decode (`qsa_sharded`, kv_shards = 4: profile X / AGENTX_2CHIP) for decode batches of
up to 64 rows per KV head: the rank's masked indexer scores (`qsa_decode_scores`) and its attention partials over the
selected groups (`qsa_decode_attn`). Plain functions: `qsa_sharded` applies `nki.jit` at import and launches them on the
LNC2 grid (`[2]`, rows split over the two programs). qsa.md "Sharded QSA decode kernels" has the design and numbers.

`qsa_decode_scores(q_idx, comp, lbt, gid, og)` -> masked [B, NL] fp32, bit for bit the values `select_count4`
builds from the torch scores (`qsa_sharded._mask4(Q.indexer_scores(q_idx, Q.gather_context(comp, lbt)), ...)`) when the
fp32 dots agree:

    s[b, lg]      = sum_h relu(q_idx[b, h] . comp[lg]) * (1 / sqrt(128))      bf16 operands, fp32 PSUM, fp32 epilogue
    masked[b, lg] = s[b, lg] - gid[lg] * 1e-30  if gid[lg] < og[b]  else  -1e30    (two fp32 roundings, as torch)

    q_idx     [B, 4, 128] bf16       the rows' indexer queries (normed, RoPE'd)
    comp      [NBLK, 8, 128] bf16    the rank's compressed-key pool as the cache holds it (viewed [NBLK, 1024] here)
    lbt       [B, NLB] int32         local block tables (NLB = C / 128, a multiple of 128, <= 2,048), ids in range
    gid       [NL] fp32              the rank's gid table slice (NL = 8 NLB; `qsa_sharded.gid_table`)
    og        [128, B] fp32          (pos + 1) // 4 of each row (its open group: the visible gid bound) on every partition

  Layout: local block p * NC + c of a row (NC = NLB / 128) on partition p, chunk c; local group lg = p * NT + t with
  t = 8 c + j (NT = 8 NC), so a partition holds NT consecutive local groups and the output rows are written as
  [128, NT] contiguous runs. Per (row, chunk): one SWDGE vector-offset gather of 128 block rows (2 KiB per partition;
  a dedicated [128, 1] offset tile written by tensor_copy), 8 bit-exact TensorE transposes into one PSUM bank (evicted
  by ScalarE / VectorE in turn), 8 single-pass score matmuls (stationary comp^T [128 d, 128 blocks], moving q^T
  [128 d, 4 heads]) into the row's [128, NT, 4] fp32 PSUM tile; the gathers run RING chunks ahead and the next chunk's
  transposes are issued before this chunk's matmuls (every engine keeps program order). Epilogue per row on VectorE:
  max 0, sum over the 4 heads, x scale, - tie, x visible + (visible - 1) 1e30.

`qsa_decode_attn(q12, k_pool, v_pool, lbt, groups, vmask)` -> (o [B, 12, 256] fp32, stats [2, B * 12] fp32): the
rank's softmax partials of every (row, head) over its selected tokens, `qsa_sharded._partial`'s (m, l, o) up to the
fp32 summation order: m = stats[0] (the max logit; -1e29 when the rank holds no key of the row), l = stats[1] =
sum exp(logit - m), o = sum bf16(exp(logit - m)) v (unnormalised; the LSE merge `qsa_sharded._merge` follows).

    q12    [B, 12, 256] bf16     the KV head's 12 query heads (all-gathered over the 4 shards)
    k_pool [NBLK, 32, 1, 256]    the rank's k pool as the cache holds it (bf16), viewed here as group rows [NR, 1024]
                                 (4 tokens x 256 each; NR = NBLK * 8)
    v_pool [NBLK, 32, 1, 256]    the v pool, same view
    lbt    [B, NLB] int32        local block tables
    groups [B, 513] int32        the decode selection's local group ids (`select_masked4`: 512 slots + the open group)
    vmask  [B, 2052] bf16        its token validity as 0 / 1 (`valid`: 4 tokens per slot, the open group's last)

  The arguments arrive as the selection leaves them: the kernel builds the group rows (lbt[b, g >> 3] * 8 + (g & 7),
  clamped into the pool; a GpSimd gather inside each row's partition) and moves them, the slots' selected flags and the
  tail flags to slot-major layout by bit-exact bf16 TensorE transposes (rows < 2^24 as three 8-bit digits). Building
  that layout with torch in the graph (a permuted int32 copy, strided bool slices, a cat) cost 0.75 ms (j70).

  The design of glm5_flash `dsa_decode_nki` arm K1 (device-proven) with separate k / v pools: per row 4 + 4 SWDGE
  gathers of 128 group rows (2 KiB per partition), the open group's 4 tokens by one scalar-offset HWDGE read per row
  and pool (partitions 0..3: the row's 17th logit block); key-major logits (8 bit-exact transposes of a k tile into one PSUM bank, q^T pre-scaled by 1/16 (exact)
  as the moving operand, the 2 d-chunks as single-pass matmuls into separate PSUM regions, summed on VectorE with the
  mask: (c0 + mask) + c1); one fp32 softmax chain per group of 4 rows (cross-partition max by a TensorE transpose,
  floored at -1e29 so an empty row stays 0; exp on ScalarE; the denominators as exact partition sums of a 3-way bf16
  split); P x V per row (P [128 slots, 12] stationary, the gathered v [128 slots, 256 d] moving, the 17 blocks
  accumulated in the row's own PSUM bank -> o [12, 256]), one DMA per group. 8 row buffers of k / v (16 KiB per
  partition each row): the next group's gathers overlap this group's work.

Device-safety forms (glm5_flash NOTES.md): runtime offsets only on HBM sources with indirect_dim = 0 and a two-level
pattern inside one row, offset tiles are dedicated int32 SBUF tensors written by tensor_copy, the callers clamp every id
(oob_mode stays error), no dma_transpose, no runtime-offset write, no compute at a runtime offset. PSUM: one
accumulation group (matmuls summed in PSUM) per 2 KiB bank, in a whole-bank tile with explicit flags (plan 2 / j36:
several accumulators packed in one bank gave wrong output blocks on device); single-pass matmuls (accumulate=False) and
transposes may share a tile, each in its own region (glm5_flash NOTES.md, device-proven).
"""

import math

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
NEG = -1.0e30                       # ops/qsa._NEG
TIE_EPS = 1.0e-30                   # ops/qsa._TIE_EPS

# ---- indexer scores
IDX_HEADS = 4
IDX_DIM = 128
GPB = 8                             # compressed groups per 32-token block
BLK_W = GPB * IDX_DIM               # 1024: one comp block row
SCALE = 1.0 / math.sqrt(IDX_DIM)    # ops/qsa.indexer_scores' Python float
RING = 16                           # chunk gathers in flight (2 KiB per partition each)
KT_BUFS = 3                         # transposed chunk buffers

# ---- attention
HQ = 12                             # query heads per KV head
HD = 256                            # head dim
NCH = HD // PMAX                    # d-chunks of the logits contraction
KPOOL = 4                           # tokens per group
GW = KPOOL * HD                     # 1024: one group row of the k / v pools
NT = 4                              # 128-slot tiles of the 512 candidate slots
NT_MAIN_COMPACT = 2                 # static full 128-slot tiles in Phase 1 (0..255); +64 packed (256..319) = 320 total
N_PACK_HALF = PMAX // 2             # 64 groups/row packed 2 query rows per 128-part tile (0..63 even, 64..127 odd)
N_MAIN_COMPACT = NT_MAIN_COMPACT * PMAX + N_PACK_HALF  # 320 static Phase 1 slots; 320..511 run in 1 dynamic 0/1 stage
NTOK = NT * KPOOL                   # (tile, token) logit blocks
NBLK = NTOK + 1                     # + the open group's tail block
TR_BANK = 8                         # bf16 [128, 128] transposes per PSUM bank
BANK_F32 = 512                      # fp32 elements of one 2 KiB PSUM bank per partition
SGROUP = 4                          # rows per softmax group
NBUF = 8                            # rows of gathered k / v kept (two softmax groups)
QK_SCALE = 1.0 / 16                 # 1 / sqrt(256): exact in bf16
FLOOR = 1.0e29                      # -max is clamped to <= FLOOR: a row with no key gets exp(-1e30 + 1e29) = 0
# the group rows' block lookup lbt[b, g >> 3] (plan 56):
#   "gather": one GpSimd `nc_n_gather` over the row's [NLB] table in its partition, consumed in place (the original
#             form: wrong on device at NLB 4,096, kv_shards 2: j246 88 of 102 seeded draws, every wrong slot's table
#             column 512 read as block 0 (SDK bug B01's columns 512..767); simulator exact);
#   "sep":    the same gather into tensors of its own, its consumer behind an explicit runtime dependency (j246:
#             81 of 102 wrong, so not a missed dependency);
#   "chunk":  one `nc_n_gather` per LOOKUP_CW-column chunk of the table (each chunk its own tile), each id's chunk
#             masked in and OR-ed (the plan 34 workaround of the wide-row gather fault, SDK bug B01; served: j246
#             0 of 102 wrong, launch +4.5% / +1.3% at 24 / 30 rows);
#   "dma":    no GpSimd gather: the clamped group ids go to slot-major layout first, then one SWDGE vector-offset
#             read of 4 B per slot from the table in HBM (the k / v gathers' mechanism; j246: 0 of 102 wrong, +30%).
ATTN_MAX_BP = 64                    # max rows per LNC2 program in qsa_decode_attn (B <= 128 in one launch)
LOOKUPS = ("gather", "sep", "chunk", "dma")
LOOKUP = "chunk"
LOOKUP_CW = 512                     # "chunk": table columns per gather


def qsa_decode_scores(q_idx, comp, lbt, gid, og):
    B, Hi, Dk = q_idx.shape
    NR, W = comp.shape[0], math.prod(comp.shape[1:])
    NLB = lbt.shape[1]
    NL = gid.shape[0]
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Hi == IDX_HEADS and Dk == IDX_DIM and W == BLK_W,
                  f"qsa_decode_scores needs q_idx [B, 4, 128] and comp rows [N, 1024]: {tuple(q_idx.shape)}, "
                  f"{tuple(comp.shape)}")
    kernel_assert(tuple(lbt.shape) == (B, NLB) and NLB % PMAX == 0 and NL == NLB * GPB,
                  f"qsa_decode_scores needs lbt [B, NLB] (NLB % 128 == 0) and gid [8 NLB]: {tuple(lbt.shape)}, {NL}")
    kernel_assert(tuple(og.shape) == (PMAX, B), f"og must be [128, B], got {tuple(og.shape)}")
    kernel_assert(B % nprog == 0 and B // nprog * IDX_HEADS <= PMAX, f"B={B} rows over {nprog} programs")
    Bp = B // nprog
    b0 = pid * Bp
    NC = NLB // PMAX
    NTG = NC * GPB                  # local groups per partition
    kernel_assert(NTG * IDX_HEADS <= 512, f"NLB={NLB}: the row's scores must fit one PSUM bank (NLB <= 2048)")
    NQ = Bp * IDX_HEADS
    f32, bf16, i32, fp8 = nl.float32, nl.bfloat16, nl.int32, nl.float8_e4m3
    cdt = fp8 if comp.dtype != bf16 else bf16
    comp_in = comp if comp.dtype in (bf16, fp8) else comp.view(fp8)  # e4m3fn bytes (<= 240) read as Trainium e4m3
    vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor

    out = nl.ndarray((B, NL), dtype=f32, buffer=nl.shared_hbm)
    comp_rows = comp_in.reshape((NR, BLK_W))  # a kernel-side view: the caller passes the pool unreshaped

    # ---- static inputs: block ids [p, b, c] = lbt[b, p NC + c]; gids, tie term, visibility
    lb_sb = nl.ndarray((PMAX, Bp, NC), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lb_sb, src=lbt.ap(pattern=[[NC, PMAX], [NLB, Bp], [1, NC]], offset=b0 * NLB))
    gid_sb = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gid_sb, src=gid.ap(pattern=[[NTG, PMAX], [1, NTG]], offset=0))
    og_sb = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=og_sb, src=og.ap(pattern=[[B, PMAX], [1, Bp]], offset=b0))
    tie = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tie, data=gid_sb, op0=nl.multiply, operand0=TIE_EPS, engine=vec)
    vis = nl.ndarray((PMAX, Bp, NTG), dtype=f32, buffer=nl.sbuf)          # 1.0 iff gid < og
    nisa.tensor_tensor(dst=vis, data1=gid_sb.expand_dim(1).broadcast(1, Bp),
                       data2=og_sb.expand_dim(2).broadcast(2, NTG), op=nl.less, engine=vec)
    negm = nl.ndarray((PMAX, Bp, NTG), dtype=f32, buffer=nl.sbuf)         # 0 visible, -1e30 not
    nisa.tensor_scalar(dst=negm, data=vis, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG,
                       engine=vec)

    # ---- q^T [128 d, (b, h)] (bit-exact TensorE transpose)
    qs = nl.ndarray((PMAX, IDX_DIM), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qs[0:NQ, :],
                  src=q_idx.ap(pattern=[[IDX_DIM, NQ], [1, IDX_DIM]], offset=b0 * IDX_HEADS * IDX_DIM))
    pq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=pq[:, 0:NQ], data=qs[0:NQ, :], engine=tens)
    qT = nl.ndarray((PMAX, NQ), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT, src=pq[:, 0:NQ], engine=vec)

    # ---- per (row, chunk): gather -> transposes -> score matmuls; the epilogue after a row's last chunk
    items = [(b, c) for b in range(Bp) for c in range(NC)]
    n_items = len(items)
    nring = min(RING, n_items)
    bufs = [nl.ndarray((PMAX, BLK_W), dtype=cdt, buffer=nl.sbuf) for _ in range(nring)]
    kT = [nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(KT_BUFS)]
    M = nl.ndarray((PMAX, Bp, NTG), dtype=f32, buffer=nl.sbuf)
    ps_rows = {}

    def gather(k):
        b, c = items[k]
        vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vi, src=lb_sb[:, b, c:c + 1])
        nisa.dma_copy(dst=bufs[k % nring],
                      src=comp_rows.ap(pattern=[[BLK_W, PMAX], [1, BLK_W]], offset=0, vector_offset=vi,
                                       indirect_dim=0))

    def transposes(k):
        src, dst = bufs[k % nring], kT[k % KT_BUFS]
        if cdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
            src_b = nl.ndarray((PMAX, BLK_W), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=src_b, op=nl.copy, data=src)
            src = src_b
        pt = nl.ndarray((PMAX, GPB, PMAX), dtype=bf16, buffer=nl.psum)    # 8 transposes: one PSUM bank
        for j in range(GPB):
            nisa.nc_transpose(dst=pt[:, j, :], data=src[:, j * IDX_DIM:(j + 1) * IDX_DIM], engine=tens)
        nisa.tensor_copy(dst=dst, src=pt, engine=act if k % 2 == 0 else vec)
        if k + nring < n_items:
            gather(k + nring)  # the buffer is free once its transposes are issued (WAR tracked by the compiler)

    def epilogue(b, ps):
        r = nl.ndarray((PMAX, NTG, IDX_HEADS), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=r, data=ps, op0=nl.maximum, operand0=0.0, engine=vec)
        s = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=s, op=nl.add, data=r, axis=2)
        x = nl.ndarray((PMAX, NTG), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=x, data=s, op0=nl.multiply, operand0=SCALE, engine=vec)
        nisa.tensor_tensor(dst=x, data1=x, data2=tie, op=nl.subtract, engine=vec)
        nisa.tensor_tensor(dst=x, data1=x, data2=vis[:, b, :], op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=M[:, b, :], data1=x, data2=negm[:, b, :], op=nl.add, engine=vec)

    def matmuls(k):
        b, c = items[k]
        if c == 0:
            ps_rows[b] = nl.ndarray((PMAX, NTG, IDX_HEADS), dtype=f32, buffer=nl.psum)
        ps = ps_rows[b]
        src = kT[k % KT_BUFS]
        for j in range(GPB):
            nisa.nc_matmul(dst=ps[:, c * GPB + j, :], stationary=src[:, j, :],
                           moving=qT[:, b * IDX_HEADS:(b + 1) * IDX_HEADS], accumulate=False)
        if c == NC - 1:
            epilogue(b, ps_rows.pop(b))

    for k in range(nring):
        gather(k)
    transposes(0)
    for k in range(n_items):
        if k + 1 < n_items:
            transposes(k + 1)
        matmuls(k)

    nisa.dma_copy(dst=out.ap(pattern=[[NTG, PMAX], [NL, Bp], [1, NTG]], offset=b0 * NL), src=M)
    return out


def _split3(dst3, src, tmp):
    """src (fp32) -> dst3[0] + dst3[1] + dst3[2] == src exactly, each a bf16 tile (glm5_flash `mhc_nki._split3`)."""
    a, b, c = dst3
    nisa.tensor_copy(dst=a, src=src, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=tmp, data1=src, data2=a, op=nl.subtract, engine=nisa.engine.vector)
    nisa.tensor_copy(dst=b, src=tmp, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=c, data1=tmp, data2=b, op=nl.subtract, engine=nisa.engine.vector)


def qsa_decode_attn(q12, k_pool, v_pool, lbt, groups, vmask, lookup=None, dump=False, g_count=None):
    B, Hq, Dq = q12.shape
    NR, W = math.prod(k_pool.shape) // GW, GW
    NLB = lbt.shape[1]
    NS = NT * PMAX                  # 512 candidate slots
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Hq == HQ and Dq == HD and math.prod(k_pool.shape) == NR * GW and tuple(v_pool.shape) == tuple(
        k_pool.shape), f"qsa_decode_attn needs q12 [B, 12, 256] and k / v pools of 1024-element group rows: "
                  f"{tuple(q12.shape)}, {tuple(k_pool.shape)}, {tuple(v_pool.shape)}")
    kernel_assert(B % nprog == 0 and B // nprog <= ATTN_MAX_BP,
                  f"qsa_decode_attn: B={B} over {nprog} programs (<= {ATTN_MAX_BP} each)")
    kernel_assert(tuple(lbt.shape) == (B, NLB) and tuple(groups.shape) == (B, NS + 1)
                  and tuple(vmask.shape) == (B, (NS + 1) * KPOOL) and NR <= 1 << 24,
                  f"lbt / groups / vmask shapes {tuple(lbt.shape)} / {tuple(groups.shape)} / {tuple(vmask.shape)} "
                  f"(B={B}), pool rows {NR}")
    if g_count is not None:
        kernel_assert(tuple(g_count.shape) == (B,), f"qsa_decode_attn: g_count must be [B], got {tuple(g_count.shape)}")
    lookup = lookup or LOOKUP
    kernel_assert(lookup in LOOKUPS, f"qsa_decode_attn: lookup {lookup!r} not in {LOOKUPS}")
    Bp = B // nprog
    BH = Bp * HQ
    G = min(SGROUP, Bp)
    NB = min(NBUF, Bp)
    kernel_assert(Bp % G == 0 and NB % G == 0, f"rows per program {Bp} vs softmax group {G} / buffers {NB}")
    GH = G * HQ
    # Split into static Phase 1 (320 groups: 2 x 128 full tiles 0..255 + 1 x 64 2-row-packed tile 256..319 + open
    # group) + ONE statically-pipelined 0/1 Phase 2 stage (192 groups: 320..383 2-row-packed + 384..511 full) for all
    # served lookups ("chunk"/"gather"/"sep", dump=False). Keep full 4-tile static path when dump=True or lookup="dma".
    use_ovf = (lookup != "dma") and (not dump)
    nt_m = NT_MAIN_COMPACT if use_ovf else NT
    nt_blk = nt_m + (1 if use_ovf else 0)  # 3 logit tile groups in Phase 1 (2 full + 1 packed 64g), or 4 when not use_ovf
    ns_m = N_MAIN_COMPACT if use_ovf else NS
    ntok_m = nt_blk * KPOOL
    nblk_m = ntok_m + 1
    NR2 = (Bp + 1) // 2             # row pairs for 2-row-packed 64-group tiles (Bq = 2 * NR2 is always even)
    NB2 = min(NBUF // 2, NR2)       # ring depth for 2-row-packed K/V gather buffers (4 when Bp >= 8)
    f32, i32, u32, bf16, fp8 = nl.float32, nl.int32, nl.uint32, nl.bfloat16, nl.float8_e4m3
    kdt = fp8 if k_pool.dtype != bf16 else bf16
    vdt = fp8 if v_pool.dtype != bf16 else bf16
    k_in = k_pool if k_pool.dtype in (bf16, fp8) else k_pool.view(fp8)
    v_in = v_pool if v_pool.dtype in (bf16, fp8) else v_pool.view(fp8)
    vec, act, tens, pool_e = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge
    sync = nisa.engine.sync
    queues = (sync, nisa.engine.scalar)

    o = nl.ndarray((B, HQ, HD), dtype=f32, buffer=nl.shared_hbm)
    o_2d = o.reshape((B, HQ * HD))                                   # 2D view for static sync HW-DGE o RMW
    k_rows, v_rows = k_in.reshape((NR, GW)), v_in.reshape((NR, GW))  # kernel-side views of the unreshaped pools
    stats = nl.ndarray((2, B * HQ), dtype=f32, buffer=nl.shared_hbm)

    # ---- the program's rows (row b on partition b): block tables, selected local groups, token validity
    if lookup in ("gather", "sep"):
        lbt_sb = nl.ndarray((Bp, NLB), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lbt_sb, src=lbt.ap(pattern=[[NLB, Bp], [1, NLB]], offset=pid * Bp * NLB))
    g_sb = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb, src=groups.ap(pattern=[[NS + 1, Bp], [1, NS + 1]], offset=pid * Bp * (NS + 1)))
    vm_sb = nl.ndarray((Bp, NS + 1, KPOOL), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=vm_sb, src=vmask.ap(pattern=[[(NS + 1) * KPOOL, Bp], [KPOOL, NS + 1], [1, KPOOL]],
                                          offset=pid * Bp * (NS + 1) * KPOOL))
    # group row = lbt[b, g >> 3] * 8 + (g & 7) (g >= 0, g >> 3 < NLB), clamped into the pool (`qsa.group_slots`); the
    # block lookup per `lookup` (LOOKUPS above)
    if lookup == "gather":
        nisa.tensor_scalar(dst=g_sb, data=g_sb, op0=nl.maximum, operand0=0, engine=vec)
        gi = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)  # bit ops: dst dtype == src dtype (MLIR verifier, j78)
        nisa.tensor_scalar(dst=gi, data=g_sb, op0=nl.right_shift, operand0=3, engine=vec)
        nisa.tensor_scalar(dst=gi, data=gi, op0=nl.minimum, operand0=NLB - 1, engine=vec)
        rows = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)  # the block ids, then the group rows (in place)
        nisa.nc_n_gather(dst=rows, data=lbt_sb, indices=gi.view(u32))
        g7 = gi                                                      # gi is dead after the gather
        nisa.tensor_scalar(dst=g7, data=g_sb, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
        nisa.scalar_tensor_tensor(dst=rows, data=rows, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or, operand1=g7)
        nisa.tensor_scalar(dst=rows, data=rows, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1,
                           engine=vec)
        di = g_sb if not use_ovf else None                           # the group ids are dead here
    else:  # every intermediate in a tensor of its own
        gc = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gc, data=g_sb, op0=nl.maximum, operand0=0, engine=vec)
        gi = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gi, data=gc, op0=nl.right_shift, operand0=3, engine=vec)
        nisa.tensor_scalar(dst=gi, data=gi, op0=nl.minimum, operand0=NLB - 1, engine=vec)
        g7 = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g7, data=gc, op0=nl.bitwise_and, operand0=GPB - 1, engine=vec)
        rows = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
        if lookup == "dma":  # the clamped group id (gi << 3 | g7) now, its block after the transposes
            nisa.scalar_tensor_tensor(dst=rows, data=gi, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or,
                                      operand1=g7)
        else:
            blk = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
            if lookup == "sep":
                gat = nisa.nc_n_gather(dst=blk, data=lbt_sb, indices=gi.view(u32))
                use = nisa.scalar_tensor_tensor(dst=rows, data=blk, op0=nl.left_shift, operand0=3,
                                                op1=nl.bitwise_or, operand1=g7)
                if use is not None:  # (the CPU simulator's ops return no handle; the tracer a bare operation)
                    _instr(use).depends_on(_instr(gat), kind=nisa.dependency.runtime)
            else:  # "chunk"
                CW = min(NLB, LOOKUP_CW)
                kernel_assert(NLB % CW == 0 and CW & (CW - 1) == 0, f"qsa_decode_attn: NLB {NLB} vs chunk {CW}")
                lo = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)   # the column within the id's chunk
                nisa.tensor_scalar(dst=lo, data=gi, op0=nl.bitwise_and, operand0=CW - 1, engine=vec)
                ch = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ch, data=gi, op0=nl.right_shift, operand0=CW.bit_length() - 1, engine=vec)
                chf = nl.ndarray((Bp, NS + 1), dtype=f32, buffer=nl.sbuf)  # the id's chunk (exact)
                nisa.tensor_copy(dst=chf, src=ch, engine=vec)
                for c in range(NLB // CW):
                    tb = nl.ndarray((Bp, CW), dtype=i32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=tb, src=lbt.ap(pattern=[[NLB, Bp], [1, CW]], offset=pid * Bp * NLB + c * CW),
                                  dge_mode=hw, engine=queues[c % 2])
                    gt = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
                    nisa.nc_n_gather(dst=gt, data=tb, indices=lo.view(u32))
                    m = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)  # -1 (all bits) for chunk c's ids, else 0
                    nisa.tensor_scalar(dst=m, data=chf, op0=nl.equal, operand0=float(c), op1=nl.multiply,
                                       operand1=-1.0, engine=vec)
                    if c == 0:
                        nisa.tensor_tensor(dst=blk, data1=gt, data2=m, op=nl.bitwise_and, engine=vec)
                    else:
                        gm = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=gm, data1=gt, data2=m, op=nl.bitwise_and, engine=vec)
                        nisa.tensor_tensor(dst=blk, data1=blk, data2=gm, op=nl.bitwise_or, engine=vec)
                nisa.scalar_tensor_tensor(dst=rows, data=blk, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or,
                                          operand1=g7)
            nisa.tensor_scalar(dst=rows, data=rows, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1,
                               engine=vec)
        di = nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf) if not use_ovf else None

    # ---- single 0/1 overflow stage flag for slots 320..511 (192 groups = 64 packed 320..383 + 128 full 384..511):
    # Whenever max_r g_count <= 320 (>95% of real ks=2 decode steps), Phase 2 takes 0 trips (zero HBM RMW, single-pass
    # softmax exactness). When > 320, ONE pipelined 0/1 nl.fori_loop processes all 192 overflow groups in one merge.
    if use_ovf:
        m_h = nl.ndarray((Bp, HQ), dtype=f32, buffer=nl.private_hbm)
        l_h = nl.ndarray((Bp, HQ), dtype=f32, buffer=nl.private_hbm)
        act_r = nl.ndarray((Bp, 1), dtype=f32, buffer=nl.sbuf)
        if g_count is not None:
            gc_sb = nl.ndarray((Bp, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gc_sb, src=g_count.ap(pattern=[[1, Bp], [1, 1]], offset=pid * Bp))
            gc_f = nl.ndarray((Bp, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gc_f, src=gc_sb, engine=vec)
            nisa.tensor_scalar(dst=act_r, data=gc_f, op0=nl.greater, operand0=float(N_MAIN_COMPACT), engine=vec)
        else:
            vm_s = nl.ndarray((Bp, NS - N_MAIN_COMPACT), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vm_s, src=vm_sb[:, N_MAIN_COMPACT:NS, 0], engine=vec)
            nisa.tensor_reduce(dst=act_r, op=nl.maximum, data=vm_s, axis=1)
            nisa.tensor_scalar(dst=act_r, data=act_r, op0=nl.greater, operand0=0.0, engine=vec)
        if Bp == 1:
            a_any = act_r
        else:
            ps_a = nl.ndarray((1, Bp), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_a, data=act_r, engine=tens)
            a_row = nl.ndarray((1, Bp), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=a_row, src=ps_a, engine=vec)
            a_any = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=a_any, op=nl.maximum, data=a_row, axis=1)
        if nprog > 1:
            # B08: LNC2 programs MUST take identical dynamic nl.fori_loop trip counts (divergent 0/1 deadlocks NRT!)
            a_peer = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.sendrecv(src=a_any, dst=a_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            a_sync = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a_sync, data1=a_any, data2=a_peer, op=nl.maximum, engine=vec)
            a_any = a_sync
        need_i = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=need_i, src=a_any, engine=vec)
        reg_ovf = nisa.register_alloc()
        nisa.register_load(dst=reg_ovf, src=need_i)

    # rows < 2^24 as three bf16-exact 8-bit digits, the selected flags of the slots (token 0 of each group) and the
    # tail flags: moved to slot-major layout by bit-exact bf16 TensorE transposes (one PSUM bank, single-pass regions)
    # (an even row count Bq = 2 * NR2 in the transposes: PSUM accesses must be 4-byte aligned, j83 at 3 rows/prog)
    Bq = Bp + Bp % 2
    dig = nl.ndarray((Bq, 4, NS + KPOOL), dtype=bf16, buffer=nl.sbuf)
    if Bq > Bp:
        nisa.memset(dst=dig, value=0.0)
    di_all = di if di is not None else nl.ndarray((Bp, NS + 1), dtype=i32, buffer=nl.sbuf)
    for k, sh in enumerate((16, 8, 0)):
        nisa.tensor_scalar(dst=di_all, data=rows, op0=nl.right_shift, operand0=sh, op1=nl.bitwise_and, operand1=255,
                           engine=vec)
        nisa.tensor_copy(dst=dig[0:Bp, k, 0:NS + 1], src=di_all, engine=vec)
    nisa.tensor_copy(dst=dig[0:Bp, 3, 0:NS], src=vm_sb[:, 0:NS, 0], engine=vec)
    nisa.tensor_copy(dst=dig[0:Bp, 3, NS:NS + KPOOL], src=vm_sb[:, NS, :], engine=vec)
    bias_sb = nl.ndarray((PMAX, nt_blk, Bp), dtype=f32, buffer=nl.sbuf)  # 0 selected, -1e30 not
    tbias = nl.ndarray((KPOOL, Bp), dtype=f32, buffer=nl.sbuf)           # tail token i of row b on partition i
    if use_ovf:
        # Build even/odd masked 128-wide flags for the two 2-row-packed 64-group tiles (256..319 & 320..383):
        # even row b=2r has valid flags in cols 0..63 and 0 in 64..127; odd row b=2r+1 has 0 in 0..63 and valid in
        # 64..127 -> after transpose, every QK^T / bias / P@V op runs uniformly on all 128 partitions from p0 = 0!
        bi_r = nl.ndarray((Bp, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(dst=bi_r, pattern=[[1, 1]], offset=0, channel_multiplier=1)
        nisa.tensor_scalar(dst=bi_r, data=bi_r, op0=nl.bitwise_and, operand0=1, engine=vec)
        odd_r = nl.ndarray((Bp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=odd_r, src=bi_r, engine=vec)
        evn_r = nl.ndarray((Bp, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=evn_r, data=odd_r, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0, engine=vec)

        def _make_pack_flags(slot0: int):
            db = nl.ndarray((Bq, PMAX), dtype=bf16, buffer=nl.sbuf)
            if Bq > Bp:
                nisa.memset(dst=db, value=0.0)
            vm_f = nl.ndarray((Bp, N_PACK_HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vm_f, src=vm_sb[:, slot0:slot0 + N_PACK_HALF, 0], engine=vec)
            fe = nl.ndarray((Bp, N_PACK_HALF), dtype=f32, buffer=nl.sbuf)
            fo = nl.ndarray((Bp, N_PACK_HALF), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=fe, data=vm_f, op0=nl.multiply, operand0=evn_r, engine=vec)
            nisa.tensor_scalar(dst=fo, data=vm_f, op0=nl.multiply, operand0=odd_r, engine=vec)
            nisa.tensor_copy(dst=db[0:Bp, 0:N_PACK_HALF], src=fe, engine=vec)
            nisa.tensor_copy(dst=db[0:Bp, N_PACK_HALF:PMAX], src=fo, engine=vec)
            return db

        dig_b2 = _make_pack_flags(256)
        dig_bs = _make_pack_flags(320)

        # Phase 1 PSUM transpose (4 * 4 * Bq <= 1024 bf16 even at Bp = 64 -> ONE PSUM bank):
        # slots 0..1 (0..255 digits/flags), slot 2 (dig_b2 flags), slot 3 (open group digits & tail flags).
        pl = nl.ndarray((PMAX, 4, 4, Bq), dtype=bf16, buffer=nl.psum)
        for k in range(4):
            for g in range(nt_m):
                nisa.nc_transpose(dst=pl[:, k, g, :], data=dig[:, k, g * PMAX:(g + 1) * PMAX], engine=tens)
        nisa.nc_transpose(dst=pl[:, 3, 2, :], data=dig_b2, engine=tens)
        for k in range(3):  # the open group's row -> partition 0
            nisa.nc_transpose(dst=pl[0:1, k, 3, :], data=dig[:, k, NS:NS + 1], engine=tens)
        nisa.nc_transpose(dst=pl[0:KPOOL, 3, 3, :], data=dig[:, 3, NS:NS + KPOOL], engine=tens)
        lay = nl.ndarray((PMAX, 3, nt_m, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lay, src=pl[:, 0:3, 0:nt_m, 0:Bp], engine=vec)
        nisa.tensor_scalar(dst=bias_sb, data=pl[:, 3, 0:nt_blk, 0:Bp], op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                           operand1=-NEG, engine=vec)
        nisa.scalar_tensor_tensor(dst=lay[:, 1], data=lay[:, 0], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay[:, 1])
        idx_sb = nl.ndarray((PMAX, nt_m, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=idx_sb, data=lay[:, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay[:, 2])
        lay_o = nl.ndarray((1, 3, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lay_o, src=pl[0:1, 0:3, 3, 0:Bp], engine=vec)
        nisa.scalar_tensor_tensor(dst=lay_o[:, 1], data=lay_o[:, 0], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay_o[:, 1])
        orow_sb = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=orow_sb, data=lay_o[:, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay_o[:, 2])
        nisa.tensor_scalar(dst=tbias, data=pl[0:KPOOL, 3, 3, 0:Bp], op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                           operand1=-NEG, engine=vec)

        # Phase 2 PSUM transpose: 384..511 digits/flags (k=0..3) + dig_bs flags (k=4); 5 * Bq <= 320 <= 1024 bf16.
        pl2 = nl.ndarray((PMAX, 5, Bq), dtype=bf16, buffer=nl.psum)
        for k in range(4):
            nisa.nc_transpose(dst=pl2[:, k, :], data=dig[:, k, 384:512], engine=tens)
        nisa.nc_transpose(dst=pl2[:, 4, :], data=dig_bs, engine=tens)
        lay_s128 = nl.ndarray((PMAX, 3, Bp), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lay_s128, src=pl2[:, 0:3, 0:Bp], engine=vec)
        nisa.scalar_tensor_tensor(dst=lay_s128[:, 1], data=lay_s128[:, 0], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay_s128[:, 1])
        idx_s128 = nl.ndarray((PMAX, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=idx_s128, data=lay_s128[:, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay_s128[:, 2])
        bias_ovf = nl.ndarray((PMAX, 2, Bp), dtype=f32, buffer=nl.sbuf)  # [0]: 384..511, [1]: 320..383 even/odd masked
        nisa.tensor_scalar(dst=bias_ovf, data=pl2[:, 3:5, 0:Bp], op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                           operand1=-NEG, engine=vec)

        # Pack row pairs (2r, 2r+1) for 256..319 & 320..383 into [128, NR2] via a 32 KiB sync HW-DGE reshape +
        # 128-part TensorE transpose (zero cross-partition tensor_copy; every compute op starts at partition 0!).
        r_stage = nl.ndarray((Bq, PMAX), dtype=i32, buffer=nl.private_hbm)
        r_pad = nl.ndarray((Bq, PMAX), dtype=i32, buffer=nl.sbuf)
        if Bq > Bp:
            nisa.memset(dst=r_pad, value=0, engine=vec)
        nisa.tensor_copy(dst=r_pad[0:Bp, :], src=rows[:, 256:384], engine=vec)
        nisa.dma_copy(dst=r_stage, src=r_pad, dge_mode=hw, engine=sync)
        NR2q = NR2 + NR2 % 2
        r_pair = [nl.ndarray((NR2, PMAX), dtype=i32, buffer=nl.sbuf) for _ in range(2)]
        for st_i, off_s in enumerate((0, N_PACK_HALF)):
            nisa.dma_copy(dst=r_pair[st_i].reshape((NR2, 2, N_PACK_HALF)),
                          src=r_stage.ap(pattern=[[2 * PMAX, NR2], [PMAX, 2], [1, N_PACK_HALF]], offset=off_s),
                          dge_mode=hw, engine=sync)
        dig_p = nl.ndarray((NR2q, 3, 2, PMAX), dtype=bf16, buffer=nl.sbuf)
        if NR2q > NR2:
            nisa.memset(dst=dig_p, value=0.0)
        dp_tmp = nl.ndarray((NR2, PMAX), dtype=i32, buffer=nl.sbuf)
        for st_i in range(2):
            for k, sh in enumerate((16, 8, 0)):
                nisa.tensor_scalar(dst=dp_tmp, data=r_pair[st_i], op0=nl.right_shift, operand0=sh,
                                   op1=nl.bitwise_and, operand1=255, engine=vec)
                nisa.tensor_copy(dst=dig_p[0:NR2, k, st_i, :], src=dp_tmp, engine=vec)
        pl_p = nl.ndarray((PMAX, 3, 2, NR2q), dtype=bf16, buffer=nl.psum)
        for k in range(3):
            for st_i in range(2):
                nisa.nc_transpose(dst=pl_p[:, k, st_i, :], data=dig_p[:, k, st_i, :], engine=tens)
        lay_p = nl.ndarray((PMAX, 3, 2, NR2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lay_p, src=pl_p[:, :, :, 0:NR2], engine=vec)
        nisa.scalar_tensor_tensor(dst=lay_p[:, 1], data=lay_p[:, 0], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay_p[:, 1])
        idx_pair = nl.ndarray((PMAX, 2, NR2), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=idx_pair, data=lay_p[:, 1], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay_p[:, 2])
        idx_p2 = idx_pair[:, 0, :]    # (128, NR2): slots 256..319 packed 2 rows/col (0..63 even, 64..127 odd)
        idx_s64p = idx_pair[:, 1, :]  # (128, NR2): slots 320..383 packed 2 rows/col (0..63 even, 64..127 odd)
    else:
        # Full 4-tile static path (dump=True or lookup="dma"): 1 PSUM bank when 4*(nt_m+1)*Bq <= 1024, else 4 banks.
        if 4 * (nt_m + 1) * Bq <= 2 * BANK_F32:
            pl = nl.ndarray((PMAX, 4, nt_m + 1, Bq), dtype=bf16, buffer=nl.psum)
            for k in range(4):
                for g in range(nt_m):
                    nisa.nc_transpose(dst=pl[:, k, g, :], data=dig[:, k, g * PMAX:(g + 1) * PMAX], engine=tens)
            for k in range(3):  # the open group's row -> partition 0
                nisa.nc_transpose(dst=pl[0:1, k, nt_m, :], data=dig[:, k, NS:NS + 1], engine=tens)
            nisa.nc_transpose(dst=pl[0:KPOOL, 3, nt_m, :], data=dig[:, 3, NS:NS + KPOOL], engine=tens)  # tail flags
            lay = nl.ndarray((PMAX, 3, nt_m + 1, Bp), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=lay, src=pl[:, 0:3, :, 0:Bp], engine=vec)
            nisa.tensor_scalar(dst=bias_sb, data=pl[:, 3, 0:nt_m, 0:Bp], op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                               operand1=-NEG, engine=vec)
            nisa.tensor_scalar(dst=tbias, data=pl[0:KPOOL, 3, nt_m, 0:Bp], op0=nl.subtract, operand0=1.0,
                               op1=nl.multiply, operand1=-NEG, engine=vec)
        else:
            pl_k = [nl.ndarray((PMAX, nt_m + 1, Bq), dtype=bf16, buffer=nl.psum) for _ in range(4)]
            for k in range(4):
                for g in range(nt_m):
                    nisa.nc_transpose(dst=pl_k[k][:, g, :], data=dig[:, k, g * PMAX:(g + 1) * PMAX], engine=tens)
            for k in range(3):
                nisa.nc_transpose(dst=pl_k[k][0:1, nt_m, :], data=dig[:, k, NS:NS + 1], engine=tens)
            nisa.nc_transpose(dst=pl_k[3][0:KPOOL, nt_m, :], data=dig[:, 3, NS:NS + KPOOL], engine=tens)
            lay = nl.ndarray((PMAX, 3, nt_m + 1, Bp), dtype=f32, buffer=nl.sbuf)
            for k in range(3):
                nisa.tensor_copy(dst=lay[:, k, :, :], src=pl_k[k][:, :, 0:Bp], engine=vec)
            nisa.tensor_scalar(dst=bias_sb, data=pl_k[3][:, 0:nt_m, 0:Bp], op0=nl.subtract, operand0=1.0,
                               op1=nl.multiply, operand1=-NEG, engine=vec)
            nisa.tensor_scalar(dst=tbias, data=pl_k[3][0:KPOOL, nt_m, 0:Bp], op0=nl.subtract, operand0=1.0,
                               op1=nl.multiply, operand1=-NEG, engine=vec)
        nisa.scalar_tensor_tensor(dst=lay[:, 1], data=lay[:, 0], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay[:, 1])  # integers < 2^24: exact in fp32
        idx_sb = nl.ndarray((PMAX, nt_m, Bp), dtype=i32, buffer=nl.sbuf)   # group row of slot 128 g + p of row b
        nisa.scalar_tensor_tensor(dst=idx_sb, data=lay[:, 1, 0:nt_m, :], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay[:, 2, 0:nt_m, :])
        orow_sb = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)           # the open group's row of each row
        nisa.scalar_tensor_tensor(dst=orow_sb, data=lay[0:1, 1, nt_m, :], op0=nl.multiply, operand0=256.0, op1=nl.add,
                                  operand1=lay[0:1, 2, nt_m, :])
    if lookup == "dma":  # idx_sb / orow_sb hold the clamped group ids: each slot's block read from lbt in HBM
        idx_sb, orow_sb = _lookup_dma(lbt, idx_sb, orow_sb, pid, Bp, NLB, NR)
    if dump:  # debug: the row-major group rows (the group ids for "dma") and the slot-major rows the gathers read
        dbg = nl.ndarray((B, 2, NS + 1), dtype=i32, buffer=nl.shared_hbm)
        o0 = pid * Bp * 2 * (NS + 1)
        nisa.dma_copy(dst=dbg.ap(pattern=[[2 * (NS + 1), Bp], [1, NS + 1]], offset=o0), src=rows)
        nisa.dma_copy(dst=dbg.ap(pattern=[[1, PMAX], [PMAX, NT], [2 * (NS + 1), Bp]], offset=o0 + NS + 1), src=idx_sb)
        nisa.dma_copy(dst=dbg.ap(pattern=[[1, 1], [2 * (NS + 1), Bp]], offset=o0 + 2 * NS + 1), src=orow_sb)
    ones_row = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    ones_sq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones_sq, value=1.0)

    # ---- the open groups' tokens: one scalar-offset HWDGE read per row and pool.
    # For Bp <= 32 (B <= 64): keep exact single-chunk tlk [4*Bp, 256] + preloaded tlv [4, Bp, 256].
    # For 32 < Bp <= 64 (B = 72..128): chunk tlk in <= 32-row pieces (4*32 = 128 <= PMAX) immediately transposed into
    # tlT (with E4M3 -> BF16 cast when kdt == fp8), and ring-buffer tlv (in vdt) alongside GV.
    tlv_ring = Bp > PMAX // KPOOL
    if not tlv_ring:
        tlk = nl.ndarray((KPOOL * Bp, HD), dtype=kdt, buffer=nl.sbuf)
        tlv = nl.ndarray((KPOOL, Bp, HD), dtype=vdt, buffer=nl.sbuf)
        for b in range(Bp):
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
            for pool, dst, q in ((k_rows, tlk[KPOOL * b:KPOOL * (b + 1), :], b % 2),
                                 (v_rows, tlv[:, b, :], (b + 1) % 2)):
                nisa.dma_copy(dst=dst,
                              src=pool.ap(pattern=[[HD, KPOOL], [1, HD]], offset=0, scalar_offset=ob, indirect_dim=0),
                              dge_mode=hw, engine=queues[q])
    else:
        tlT = nl.ndarray((PMAX, NCH, KPOOL * Bp), dtype=bf16, buffer=nl.sbuf)
        b_tl = PMAX // KPOOL  # 32 rows per open-key transpose chunk (KPOOL * 32 == PMAX == 128)
        for b0 in range(0, Bp, b_tl):
            bn = min(b_tl, Bp - b0)
            tlk_c = nl.ndarray((KPOOL * bn, HD), dtype=kdt, buffer=nl.sbuf)
            for bi in range(bn):
                b = b0 + bi
                ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
                nisa.dma_copy(dst=tlk_c[KPOOL * bi:KPOOL * (bi + 1), :],
                              src=k_rows.ap(pattern=[[HD, KPOOL], [1, HD]], offset=0, scalar_offset=ob,
                                            indirect_dim=0),
                              dge_mode=hw, engine=queues[b % 2])
            tlk_c_src = tlk_c
            if kdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
                tlk_c_src = nl.ndarray((KPOOL * bn, HD), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=tlk_c_src, op=nl.copy, data=tlk_c)
            ptt_c = nl.ndarray((PMAX, NCH, KPOOL * bn), dtype=bf16, buffer=nl.psum)
            for c in range(NCH):
                nisa.nc_transpose(dst=ptt_c[:, c, :], data=tlk_c_src[:, c * PMAX:(c + 1) * PMAX], engine=tens)
            nisa.tensor_copy(dst=tlT[:, :, KPOOL * b0:KPOOL * (b0 + bn)], src=ptt_c, engine=vec)
        TLV = [nl.ndarray((KPOOL, HD), dtype=vdt, buffer=nl.sbuf) for _ in range(NB)]

    # ---- Phase 1 (static main tiles): nt_m full 128-group tiles + (when use_ovf) one 2-row-packed 64-group tile
    # (slots 256..319: even row b=2r on partitions 0..63, odd row b=2r+1 on 64..127 -> 1/2 the SWDGE calls, casts,
    # and transposes). Covers 320 groups (>95% of real ks=2 steps) in ONE static pass with zero HBM RMW / fori_loop.
    GK = [nl.ndarray((PMAX, nt_m, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(NB)]
    GV = [nl.ndarray((PMAX, nt_m, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(NB)]
    GK2 = [nl.ndarray((PMAX, GW), dtype=kdt, buffer=nl.sbuf) for _ in range(NB2)] if use_ovf else None
    GV2 = [nl.ndarray((PMAX, GW), dtype=vdt, buffer=nl.sbuf) for _ in range(NB2)] if use_ovf else None

    def gather_row(b):
        for g in range(nt_m):
            for pool, dst in ((k_rows, GK[b % NB]), (v_rows, GV[b % NB])):
                vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vi, src=idx_sb[:, g, b:b + 1])
                nisa.dma_copy(dst=dst[:, g, :],
                              src=pool.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi, indirect_dim=0))
        if use_ovf and b % 2 == 0:
            r = b // 2
            for pool, dst in ((k_rows, GK2[r % NB2]), (v_rows, GV2[r % NB2])):
                vi2 = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vi2, src=idx_p2[:, r:r + 1])
                nisa.dma_copy(dst=dst,
                              src=pool.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi2, indirect_dim=0))
        if tlv_ring:
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
            nisa.dma_copy(dst=TLV[b % NB],
                          src=v_rows.ap(pattern=[[HD, KPOOL], [1, HD]], offset=0, scalar_offset=ob, indirect_dim=0),
                          dge_mode=hw, engine=queues[(b + 1) % 2])

    for b in range(NB):
        gather_row(b)

    # ---- q^T per d-chunk, pre-scaled by 1/16 (exact): qT[d, c, (b, h)]
    qT = nl.ndarray((PMAX, NCH, BH), dtype=bf16, buffer=nl.sbuf)
    for r0 in range(0, BH, PMAX):
        n = min(PMAX, BH - r0)
        qs = nl.ndarray((PMAX, HD), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=qs[0:n, :], src=q12.ap(pattern=[[HD, n], [1, HD]], offset=(pid * BH + r0) * HD))
        pq = nl.ndarray((PMAX, NCH, PMAX), dtype=bf16, buffer=nl.psum)
        for c in range(NCH):
            nisa.nc_transpose(dst=pq[:, c, 0:n], data=qs[0:n, c * PMAX:(c + 1) * PMAX], engine=tens)
        nisa.tensor_scalar(dst=qT[:, :, r0:r0 + n], data=pq[:, :, 0:n], op0=nl.multiply, operand0=QK_SCALE,
                           engine=vec)

    # ---- the open groups' keys transposed: tlT[d, c, 4 b + token] (already built above when tlv_ring)
    if not tlv_ring:
        tlk_src = tlk
        if kdt != bf16:  # Trainium E4M3 -> BF16 (exact) before TensorE transpose
            tlk_src = nl.ndarray((KPOOL * Bp, HD), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=tlk_src, op=nl.copy, data=tlk)
        ptt = nl.ndarray((PMAX, NCH, KPOOL * Bp), dtype=bf16, buffer=nl.psum)
        for c in range(NCH):
            nisa.nc_transpose(dst=ptt[:, c, :], data=tlk_src[:, c * PMAX:(c + 1) * PMAX], engine=tens)
        tlT = nl.ndarray((PMAX, NCH, KPOOL * Bp), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tlT, src=ptt, engine=vec)

    # Double-buffered FP8 -> BF16 K cast buffers so tile g+1's ScalarE cast overlaps tile g's TensorE transposes/matmuls;
    # PSUM evictions run on VectorE when kdt != bf16 to avoid ScalarE contention against FP8 casts and softmax exp.
    k_bf = [nl.ndarray((PMAX, GW), dtype=bf16, buffer=nl.sbuf) for _ in range(2)] if kdt != bf16 else None
    lT = [nl.ndarray((PMAX, KPOOL * NCH, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    L_p2 = nl.ndarray((PMAX, KPOOL * NCH, PMAX), dtype=bf16, buffer=nl.sbuf) if use_ovf else None
    n_tile = 0
    t0 = ntok_m * HQ  # the open group's 4 tokens: block ntok_m, partitions 0..3
    for g0 in range(0, Bp, G):
        for b in range(g0 + G, g0 + 2 * G):
            if NB <= b < Bp:
                gather_row(b)  # the next group's rows, into the buffers of the group before this one
        # ---- key-major logits S[slot | tail token, (row, block, head)] fp32 + the mask
        S = nl.ndarray((PMAX, G * nblk_m * HQ), dtype=f32, buffer=nl.sbuf)
        for i in range(G):
            b = g0 + i
            gk = GK[b % NB]
            ps_s = nl.ndarray((PMAX, NCH, nblk_m * HQ), dtype=f32, buffer=nl.psum)  # single-pass regions, no groups
            if kdt != bf16:
                nisa.activation(dst=k_bf[0], op=nl.copy, data=gk[:, 0, :])
            for g in range(nt_m):
                L = lT[n_tile % 2]
                n_tile += 1
                k_src = k_bf[g % 2] if kdt != bf16 else gk[:, g, :]
                pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                for k in range(TR_BANK):
                    t, c = k // NCH, k % NCH
                    nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                      data=k_src[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                if kdt != bf16:
                    if g + 1 < nt_m:
                        nisa.activation(dst=k_bf[(g + 1) % 2], op=nl.copy, data=gk[:, g + 1, :])
                    elif use_ovf and b % 2 == 0:
                        nisa.activation(dst=k_bf[0], op=nl.copy, data=GK2[(b // 2) % NB2])
                ev_eng = vec if (kdt != bf16 or g % 2 == 0) else act
                nisa.tensor_copy(dst=L.reshape((PMAX, TR_BANK * PMAX)), src=pt, engine=ev_eng)
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_s[:, c, blk * HQ:(blk + 1) * HQ], stationary=L[:, t * NCH + c, :],
                                       moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
            if use_ovf:
                # 2-row-packed 64-group tile (slots 256..319): transpose once per even row b=2r into L_p2; both rows
                # run full 128-part QK^T from L_p2 while bias_sb[:, 2, b] masks the partner row's 64 partitions to -1e30.
                if b % 2 == 0:
                    k2_src = k_bf[0] if kdt != bf16 else GK2[(b // 2) % NB2]
                    pt2 = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(TR_BANK):
                        t, c = k // NCH, k % NCH
                        nisa.nc_transpose(dst=pt2[:, k * PMAX:(k + 1) * PMAX],
                                          data=k2_src[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                    nisa.tensor_copy(dst=L_p2.reshape((PMAX, TR_BANK * PMAX)), src=pt2, engine=vec)
                for t in range(KPOOL):
                    blk = nt_m * KPOOL + t
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_s[:, c, blk * HQ:(blk + 1) * HQ], stationary=L_p2[:, t * NCH + c, :],
                                       moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
            for c in range(NCH):
                nisa.nc_matmul(dst=ps_s[0:KPOOL, c, t0:t0 + HQ], stationary=tlT[:, c, KPOOL * b:KPOOL * (b + 1)],
                               moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
            s0 = i * nblk_m * HQ
            Si = S[:, s0:s0 + t0]
            nisa.tensor_tensor(dst=Si.reshape((PMAX, nt_blk, KPOOL, HQ)),
                               data1=ps_s[:, 0, 0:t0].reshape((PMAX, nt_blk, KPOOL, HQ)),
                               data2=bias_sb[:, :, b].expand_dim(2).broadcast(2, KPOOL).expand_dim(3).broadcast(3, HQ),
                               op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=Si, data1=Si, data2=ps_s[:, 1, 0:t0], op=nl.add, engine=vec)
            St = S[:, s0 + t0:s0 + t0 + HQ]
            nisa.memset(dst=St, value=NEG)
            nisa.tensor_tensor(dst=St[0:KPOOL, :], data1=ps_s[0:KPOOL, 0, t0:t0 + HQ],
                               data2=tbias[:, b:b + 1].broadcast(1, HQ), op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=St[0:KPOOL, :], data1=St[0:KPOOL, :], data2=ps_s[0:KPOOL, 1, t0:t0 + HQ],
                               op=nl.add, engine=vec)

        # ---- one softmax chain for the group (fp32 statistics)
        Sg = S.reshape((PMAX, G, nblk_m, HQ))
        pmax = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=pmax, op=nl.maximum, data=Sg.permute((0, 1, 3, 2)), axis=3)
        ps_m = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_m, data=pmax.reshape((PMAX, GH)), engine=tens)
        nmax = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=ps_m, axis=1, negate=True)
        nisa.tensor_scalar(dst=nmax, data=nmax, op0=nl.minimum, operand0=FLOOR, engine=vec)
        ps_r = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_r, data=nmax, engine=tens)
        nrow = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nrow, src=ps_r, engine=vec)
        ps_b = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)  # -max of every (row, head), on every partition
        nisa.nc_matmul(dst=ps_b, stationary=ones_row, moving=nrow, accumulate=False)
        E = nl.ndarray((PMAX, G, nblk_m, HQ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=E, data1=Sg, data2=ps_b.reshape((PMAX, G, HQ)).expand_dim(2).broadcast(2, nblk_m),
                           op=nl.add, engine=vec)
        nisa.activation(dst=E, op=nl.exp, data=E)
        P = nl.ndarray((PMAX, G, nblk_m, HQ), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=P, src=E, engine=vec)
        rs = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)
        parts = [nl.ndarray((PMAX, G, HQ), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(parts, rs, nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf))
        ps_db = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)  # the denominators on every partition (a bank)
        for k in range(3):
            nisa.nc_matmul(dst=ps_db[:, 0:GH], stationary=ones_sq, moving=parts[k].reshape((PMAX, GH)),
                           accumulate=k > 0)
        st = nl.ndarray((1, 2, GH), dtype=f32, buffer=nl.sbuf)  # (m, l) of the group's (row, head) columns
        nisa.tensor_scalar(dst=st[:, 0, :], data=ps_b[0:1, :], op0=nl.multiply, operand0=-1.0, engine=vec)
        nisa.tensor_copy(dst=st[:, 1, :], src=ps_db[0:1, 0:GH], engine=vec)
        if use_ovf:
            nisa.dma_copy(dst=m_h.ap(pattern=[[GH, 1], [1, GH]], offset=g0 * HQ), src=st[:, 0, :],
                          dge_mode=hw, engine=sync)
            nisa.dma_copy(dst=l_h.ap(pattern=[[GH, 1], [1, GH]], offset=g0 * HQ), src=st[:, 1, :],
                          dge_mode=hw, engine=sync)
        else:
            c0 = (pid * Bp + g0) * HQ
            nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0), src=st[:, 0, :])
            nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=B * HQ + c0), src=st[:, 1, :])

        # ---- P x V: per row one accumulation group in its own PSUM bank, P [slots, 12] stationary, the gathered v
        # [128 slots, 256 d] moving (native BF16 x FP8 when vdt == fp8), the nblk_m blocks accumulated -> o [12, 256]
        o_g = nl.ndarray((HQ, G, HD), dtype=f32, buffer=nl.sbuf)
        for i in range(G):
            b = g0 + i
            gv = GV[b % NB]
            ps_o = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
            for g in range(nt_m):
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    nisa.nc_matmul(dst=ps_o[0:HQ, 0:HD], stationary=P[:, i, blk, :], moving=gv[:, g, t * HD:(t + 1) * HD],
                                   accumulate=blk > 0)
            if use_ovf:
                gv2 = GV2[(b // 2) % NB2]
                for t in range(KPOOL):
                    blk = nt_m * KPOOL + t
                    nisa.nc_matmul(dst=ps_o[0:HQ, 0:HD], stationary=P[:, i, blk, :],
                                   moving=gv2[:, t * HD:(t + 1) * HD], accumulate=True)
            nisa.nc_matmul(dst=ps_o[0:HQ, 0:HD], stationary=P[0:KPOOL, i, ntok_m, :],
                           moving=TLV[b % NB] if tlv_ring else tlv[:, b, :], accumulate=True)
            o_ev = vec if kdt != bf16 else (act if i % 2 == 0 else vec)
            nisa.tensor_copy(dst=o_g[:, i, :], src=ps_o[0:HQ, 0:HD], engine=o_ev)
        nisa.dma_copy(dst=o_2d.ap(pattern=[[HD, HQ], [HQ * HD, G], [1, HD]], offset=(pid * Bp + g0) * HQ * HD),
                      src=o_g, dge_mode=hw, engine=sync)

    # ---- Phase 2 (Q3.2): ONE statically-pipelined 0/1 nl.fori_loop covering all 192 overflow slots (384..511 full
    # 128g + 320..383 2-row-packed 64g = 8 blocks), reusing Phase 1's GK/GV/GK2/GV2/k_bf/lT/L_p2 buffers directly
    # (zero duplicate KV rings or large pre-loop memsets -> near-zero overhead when skipped at g_count <= 320!).
    if use_ovf:
        NBLK_OVF = 2 * KPOOL  # 4 blocks for 384..511 (128g) + 4 blocks for 320..383 (64g 2-row-packed)
        T_OVF = NBLK_OVF * HQ
        vi_s128 = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(NB)]
        vi_s64p = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(NB2)]
        for vi_t in vi_s128 + vi_s64p:
            nisa.memset(dst=vi_t, value=0, engine=vec)

        m_cur_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        l_cur_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        m_tile_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        m_new_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nm_new_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        alpha_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        l_tile_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        l_new_g = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nmax_s = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
        alpha_hi = nl.ndarray((HQ, 1), dtype=f32, buffer=nl.sbuf)
        o_tile_s = nl.ndarray((HQ, HD), dtype=f32, buffer=nl.sbuf)
        o_cur_g = nl.ndarray((HQ, G, HD), dtype=f32, buffer=nl.sbuf)
        o_new_g = nl.ndarray((HQ, G, HD), dtype=f32, buffer=nl.sbuf)
        Si_s = nl.ndarray((PMAX, T_OVF), dtype=f32, buffer=nl.sbuf)
        S_s = nl.ndarray((PMAX, G * T_OVF), dtype=f32, buffer=nl.sbuf)
        pmax_s = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        E_s = nl.ndarray((PMAX, G, NBLK_OVF, HQ), dtype=f32, buffer=nl.sbuf)
        P_s = nl.ndarray((PMAX, G, NBLK_OVF, HQ), dtype=bf16, buffer=nl.sbuf)
        rs_s = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        tmp_sp_s = nl.ndarray((PMAX, G, HQ), dtype=f32, buffer=nl.sbuf)
        parts_s = [nl.ndarray((PMAX, G, HQ), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        for tf in (m_cur_g, l_cur_g, m_tile_g, m_new_g, nm_new_g, alpha_g, l_tile_g, l_new_g, nmax_s, alpha_hi,
                   o_tile_s, o_cur_g, o_new_g, Si_s, S_s, pmax_s, E_s, P_s, rs_s, tmp_sp_s,
                   parts_s[0], parts_s[1], parts_s[2]):
            nisa.memset(dst=tf, value=0.0, engine=vec)

        def body_ovf(_):
            def gather_s(b):
                vi_b = vi_s128[b % NB]
                nisa.tensor_copy(dst=vi_b, src=idx_s128[:, b:b + 1], engine=vec)
                nisa.dma_copy(dst=GK[b % NB][:, 0, :],
                              src=k_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_b,
                                            indirect_dim=0))
                nisa.dma_copy(dst=GV[b % NB][:, 0, :],
                              src=v_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_b,
                                            indirect_dim=0))
                if b % 2 == 0:
                    r = b // 2
                    vi_r = vi_s64p[r % NB2]
                    nisa.tensor_copy(dst=vi_r, src=idx_s64p[:, r:r + 1], engine=vec)
                    nisa.dma_copy(dst=GK2[r % NB2],
                                  src=k_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_r,
                                                indirect_dim=0))
                    nisa.dma_copy(dst=GV2[r % NB2],
                                  src=v_rows.ap(pattern=[[GW, PMAX], [1, GW]], offset=0, vector_offset=vi_r,
                                                indirect_dim=0))

            for b in range(NB):
                gather_s(b)

            for g0 in range(0, Bp, G):
                for b in range(g0 + G, g0 + 2 * G):
                    if NB <= b < Bp:
                        gather_s(b)
                # Load running (m, l, o) on sync HW-DGE (overlaps K transposes & QK^T)
                nisa.dma_copy(dst=m_cur_g, src=m_h.ap(pattern=[[GH, 1], [1, GH]], offset=g0 * HQ),
                              dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=l_cur_g, src=l_h.ap(pattern=[[GH, 1], [1, GH]], offset=g0 * HQ),
                              dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=o_cur_g,
                              src=o_2d.ap(pattern=[[HD, HQ], [HQ * HD, G], [1, HD]], offset=(pid * Bp + g0) * HQ * HD),
                              dge_mode=hw, engine=sync)

                for i in range(G):
                    b = g0 + i
                    L_s = lT[i % 2]
                    gk_b = GK[b % NB][:, 0, :]
                    if kdt != bf16:
                        nisa.activation(dst=k_bf[0], op=nl.copy, data=gk_b)
                    k_src = k_bf[0] if kdt != bf16 else gk_b
                    pt_s = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(TR_BANK):
                        t, c = k // NCH, k % NCH
                        nisa.nc_transpose(dst=pt_s[:, k * PMAX:(k + 1) * PMAX],
                                          data=k_src[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                    if kdt != bf16 and b % 2 == 0:
                        nisa.activation(dst=k_bf[1], op=nl.copy, data=GK2[(b // 2) % NB2])
                    ev_eng = vec if (kdt != bf16 or i % 2 == 0) else act
                    nisa.tensor_copy(dst=L_s.reshape((PMAX, TR_BANK * PMAX)), src=pt_s, engine=ev_eng)
                    ps_ss = nl.ndarray((PMAX, NCH, T_OVF), dtype=f32, buffer=nl.psum)
                    for t in range(KPOOL):
                        for c in range(NCH):
                            nisa.nc_matmul(dst=ps_ss[:, c, t * HQ:(t + 1) * HQ], stationary=L_s[:, t * NCH + c, :],
                                           moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
                    # 2-row-packed 64-group tile (slots 320..383): transpose once per even row into L_p2
                    if b % 2 == 0:
                        k2_s = k_bf[1] if kdt != bf16 else GK2[(b // 2) % NB2]
                        pt2_s = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                        for k in range(TR_BANK):
                            t, c = k // NCH, k % NCH
                            nisa.nc_transpose(dst=pt2_s[:, k * PMAX:(k + 1) * PMAX],
                                              data=k2_s[:, t * HD + c * PMAX:t * HD + (c + 1) * PMAX], engine=tens)
                        nisa.tensor_copy(dst=L_p2.reshape((PMAX, TR_BANK * PMAX)), src=pt2_s, engine=vec)
                    for t in range(KPOOL):
                        blk = KPOOL + t
                        for c in range(NCH):
                            nisa.nc_matmul(dst=ps_ss[:, c, blk * HQ:(blk + 1) * HQ],
                                           stationary=L_p2[:, t * NCH + c, :],
                                           moving=qT[:, c, b * HQ:(b + 1) * HQ], accumulate=False)
                    s0_o = i * T_OVF
                    nisa.tensor_tensor(dst=Si_s.reshape((PMAX, 2, KPOOL, HQ)),
                                       data1=ps_ss[:, 0, :].reshape((PMAX, 2, KPOOL, HQ)),
                                       data2=bias_ovf[:, :, b].expand_dim(2).broadcast(2, KPOOL).expand_dim(3).broadcast(
                                           3, HQ), op=nl.add, engine=vec)
                    nisa.tensor_tensor(dst=Si_s, data1=Si_s, data2=ps_ss[:, 1, :], op=nl.add, engine=vec)
                    nisa.tensor_copy(dst=S_s[:, s0_o:s0_o + T_OVF], src=Si_s, engine=vec)

                # 4-row batched online-softmax merge over all 192 overflow groups (fp32 m, l, alpha; BF16 x FP8 P @ V)
                Sg_s = S_s.reshape((PMAX, G, NBLK_OVF, HQ))
                nisa.tensor_reduce(dst=pmax_s, op=nl.maximum, data=Sg_s.permute((0, 1, 3, 2)), axis=3)
                ps_ms = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_ms, data=pmax_s.reshape((PMAX, GH)), engine=tens)
                nisa.tensor_reduce(dst=nmax_s, op=nl.maximum, data=ps_ms, axis=1, negate=True)
                nisa.tensor_scalar(dst=nmax_s, data=nmax_s, op0=nl.minimum, operand0=FLOOR, engine=vec)
                ps_rs = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps_rs, data=nmax_s, engine=tens)
                nisa.tensor_scalar(dst=m_tile_g, data=ps_rs, op0=nl.multiply, operand0=-1.0, engine=vec)
                nisa.tensor_tensor(dst=m_new_g, data1=m_cur_g, data2=m_tile_g, op=nl.maximum, engine=vec)
                nisa.tensor_tensor(dst=alpha_g, data1=m_cur_g, data2=m_new_g, op=nl.subtract, engine=vec)
                nisa.activation(dst=alpha_g, op=nl.exp, data=alpha_g)

                nisa.tensor_scalar(dst=nm_new_g, data=m_new_g, op0=nl.multiply, operand0=-1.0, engine=vec)
                ps_bs = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps_bs, stationary=ones_row, moving=nm_new_g, accumulate=False)
                nisa.tensor_tensor(dst=E_s, data1=Sg_s,
                                   data2=ps_bs.reshape((PMAX, G, HQ)).expand_dim(2).broadcast(2, NBLK_OVF),
                                   op=nl.add, engine=vec)
                nisa.activation(dst=E_s, op=nl.exp, data=E_s)
                nisa.tensor_copy(dst=P_s, src=E_s, engine=vec)
                nisa.tensor_reduce(dst=rs_s, op=nl.add, data=E_s.permute((0, 1, 3, 2)), axis=3)
                _split3(parts_s, rs_s, tmp_sp_s)
                ps_dbs = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
                for k in range(3):
                    nisa.nc_matmul(dst=ps_dbs[:, 0:GH], stationary=ones_sq,
                                   moving=parts_s[k].reshape((PMAX, GH)), accumulate=k > 0)
                nisa.tensor_copy(dst=l_tile_g, src=ps_dbs[0:1, 0:GH], engine=vec)
                nisa.tensor_tensor(dst=l_new_g, data1=l_cur_g, data2=alpha_g, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=l_new_g, data1=l_new_g, data2=l_tile_g, op=nl.add, engine=vec)
                nisa.dma_copy(dst=m_h.ap(pattern=[[GH, 1], [1, GH]], offset=g0 * HQ), src=m_new_g,
                              dge_mode=hw, engine=sync)
                nisa.dma_copy(dst=l_h.ap(pattern=[[GH, 1], [1, GH]], offset=g0 * HQ), src=l_new_g,
                              dge_mode=hw, engine=sync)

                for i in range(G):
                    b = g0 + i
                    gv_b = GV[b % NB][:, 0, :]
                    gv2_b = GV2[(b // 2) % NB2]
                    ps_os = nl.ndarray((PMAX, BANK_F32), dtype=f32, buffer=nl.psum)
                    for t in range(KPOOL):
                        nisa.nc_matmul(dst=ps_os[0:HQ, 0:HD], stationary=P_s[:, i, t, :],
                                       moving=gv_b[:, t * HD:(t + 1) * HD], accumulate=t > 0)
                    for t in range(KPOOL):
                        nisa.nc_matmul(dst=ps_os[0:HQ, 0:HD], stationary=P_s[:, i, KPOOL + t, :],
                                       moving=gv2_b[:, t * HD:(t + 1) * HD], accumulate=True)
                    o_ev = vec if kdt != bf16 else (act if i % 2 == 0 else vec)
                    nisa.tensor_copy(dst=o_tile_s, src=ps_os[0:HQ, 0:HD], engine=o_ev)
                    ps_ai = nl.ndarray((HQ, 1), dtype=f32, buffer=nl.psum)
                    nisa.nc_transpose(dst=ps_ai, data=alpha_g[:, i * HQ:(i + 1) * HQ], engine=tens)
                    nisa.tensor_copy(dst=alpha_hi, src=ps_ai, engine=vec)
                    nisa.scalar_tensor_tensor(dst=o_new_g[:, i, :], data=o_cur_g[:, i, :], op0=nl.multiply,
                                              operand0=alpha_hi, op1=nl.add, operand1=o_tile_s)
                nisa.dma_copy(dst=o_2d.ap(pattern=[[HD, HQ], [HQ * HD, G], [1, HD]], offset=(pid * Bp + g0) * HQ * HD),
                              src=o_new_g, dge_mode=hw, engine=sync)

        nl.fori_loop(0, reg_ovf, body_ovf)

        # Publish final per-row (m, l) statistics from private m_h / l_h into shared stats [2, B * HQ]
        m_fin = nl.ndarray((1, BH), dtype=f32, buffer=nl.sbuf)
        l_fin = nl.ndarray((1, BH), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=m_fin, src=m_h.ap(pattern=[[BH, 1], [1, BH]], offset=0), dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=l_fin, src=l_h.ap(pattern=[[BH, 1], [1, BH]], offset=0), dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=stats.ap(pattern=[[BH, 1], [1, BH]], offset=pid * BH), src=m_fin, dge_mode=hw, engine=sync)
        nisa.dma_copy(dst=stats.ap(pattern=[[BH, 1], [1, BH]], offset=B * HQ + pid * BH), src=l_fin,
                      dge_mode=hw, engine=sync)

    if dump:
        return o, stats, dbg
    return o, stats


def _instr(op):
    """An ISA call's result as an `nisa.NkiInstruction` (some front ends return the bare operation)."""
    return op if isinstance(op, nisa.NkiInstruction) else nisa.NkiInstruction(op)


def _lookup_dma(lbt, gid_sb, ogid_sb, pid, Bp, NLB, NR):
    """"dma" lookup: gid_sb [128, NT, Bp] / ogid_sb [1, Bp] int32 the slots' clamped group ids (gi << 3 | (g & 7),
    slot-major) -> their group rows lbt[b, gi] * 8 + (g & 7), clamped into the pool: per (row, tile) one SWDGE
    vector-offset read of 128 table entries (4 B each) from the row's lbt in HBM, per row one more for the open group
    (a dedicated [128, 1] / [1, 1] offset tile written by tensor_copy, as the k / v gathers)."""
    i32 = nl.int32
    vec = nisa.engine.vector
    B = lbt.shape[0]
    lbt_rows = lbt.reshape((B * NLB, 1))
    out = []
    for src, P, nt in ((gid_sb, PMAX, NT), (ogid_sb, 1, 1)):
        hi = nl.ndarray((P, nt, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hi.reshape((P, nt * Bp)), data=src.reshape((P, nt * Bp)), op0=nl.right_shift,
                           operand0=3, engine=vec)
        lo = nl.ndarray((P, nt, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lo.reshape((P, nt * Bp)), data=src.reshape((P, nt * Bp)), op0=nl.bitwise_and,
                           operand0=GPB - 1, engine=vec)
        blk = nl.ndarray((P, nt, Bp), dtype=i32, buffer=nl.sbuf)
        for b in range(Bp):
            for g in range(nt):
                vi = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vi, src=hi[:, g, b:b + 1])
                nisa.dma_copy(dst=blk[:, g, b:b + 1],
                              src=lbt_rows.ap(pattern=[[1, P], [1, 1]], offset=(pid * Bp + b) * NLB, vector_offset=vi,
                                              indirect_dim=0))
        r = nl.ndarray((P, nt, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r, data=blk, op0=nl.left_shift, operand0=3, op1=nl.bitwise_or, operand1=lo)
        nisa.tensor_scalar(dst=r, data=r, op0=nl.maximum, operand0=0, op1=nl.minimum, operand1=NR - 1, engine=vec)
        out.append(r)
    return out[0], out[1].reshape((1, Bp))


def attn_variant(lookup, dump=False, tag: str = "", with_g_count: bool = False):
    """`qsa_decode_attn` with a fixed block lookup (LOOKUPS), optional debug dump (a third output, dbg [B, 2, 513]
    int32), and optional explicit `g_count` [B] int32 input: a plain function for `nki.jit` (bench / probe / tests;
    the engine launches `qsa_decode_attn` with LOOKUP; `tag` gives a distinct B03 __qualname__ for multi-chunk
    fallback launches when B > 128)."""
    if with_g_count:
        def kernel(q12, k_pool, v_pool, lbt, groups, vmask, g_count):
            return qsa_decode_attn(q12, k_pool, v_pool, lbt, groups, vmask, lookup=lookup, dump=dump, g_count=g_count)
    else:
        def kernel(q12, k_pool, v_pool, lbt, groups, vmask):
            return qsa_decode_attn(q12, k_pool, v_pool, lbt, groups, vmask, lookup=lookup, dump=dump)
    sfx = ((f"_{lookup}" if lookup else "") + ("_dump" if dump else "") + ("_gc" if with_g_count else "")
           + (f"_{tag}" if tag else ""))
    kernel.__name__ = kernel.__qualname__ = f"qsa_decode_attn{sfx}"
    return kernel
