"""Sparse DSA decode attention (round 8): absorbed MLA over each row's gathered top-512 selected pools plus the open
pool's causal tail, as one NKI kernel (`dsa.mla_attention_decode`; see dsa.md "Sparse decode kernel"). Plain function:
the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

`dsa_decode_tkg(q_lat, lat_rows, idxT, orow, bias)` -> o_lat [B, Hl, 512] bf16, for every row b and head h

    o_lat[b, h] = sum_k softmax_k(q_lat[b, h] . key_k) * key_k   over the row's keys k (fp32 statistics)

where the keys are the 4 tokens of each selected pool (one 4 KiB row of `lat` viewed as [S * Cmax/4, 2048]) and the
visible tokens of the open pool; q_lat already carries the 1/16 scale (`einsum(q, W_uk) * SCALE`, as the dense path).

Inputs (HBM; prepared by `dsa.decode_kernel_args` from the selection, see its docstring for the exact construction):
    q_lat     [B, Hl, 512] bf16      B even (rows split over the programs), (B / nprog) * Hl <= 128
    lat_rows  [S * Cmax/4, 2048] bf16  the post-write latent cache viewed as pool rows (no copy)
    idxT      [128, B * 4] int32     idxT[p, 4 b + g] = flat pool row (slot * Cmax/4 + pool) of row b's selection entry
                                     128 g + p (entries in ascending pool order; entries >= n_sel[b] hold a valid row)
    orow      [1, B] int32           flat row of each row's open pool (slot * Cmax/4 + min((pos + 1) // 4, Cmax/4 - 1))
    bias      [128, B * 5] fp32      additive key mask, 0 (key kept) or -1e30 (key dropped):
                                     [p, 5 b + g] (g < 4) for selection entry 128 g + p (kept iff g*128 + p < n_sel[b]);
                                     [p, 5 b + 4] for the tail tile of row b's program (partition 4 b' + i holds token i
                                     of the program's row b'; kept iff b' == b's program-local index and i < (pos+1) % 4)

Work split: program p owns rows [p * Bp, (p + 1) * Bp), Bp = B / nprog; both programs run the same static program.

Per program (static unroll, no `fori_loop`):
  q^T       q_lat rows -> [Bp*Hl, 512] -> 4 bit-exact TensorE transposes -> qT [128 d, 4 chunks, (b, h)] bf16.
  tail      one scalar-offset HWDGE read per row of its open pool row as [4 tokens, 512] into partitions 4b..4b+3 of
            tl [4 Bp, 512] (the 2-D [S*Cmax/4, 2048] view, two-level pattern [[512, 4], [1, 512]] inside one row);
            4 transposes -> tl^T, 4 matmuls -> logits of every (tail token, row) pair [4 Bp, Bp*Hl]; the bias keeps only
            each row's own visible tokens (key-major block 16 of the row's scores; partitions >= 4 Bp masked).
  per row   4 gathers of 128 pool rows each (one 4 KiB row per partition; a [128, 1] int32 SBUF vector offset, the
            nkilib moe_cte form) into the row's token-major buffer [128 pools, 4 tiles, (4 tokens x 512)];
            per tile 16 bit-exact TensorE transposes (token t, chunk c) -> lat^T [128 d, (t, c), 128 pools] bf16;
            logits key-major: for (tile, token) the [128 d, 128 pools] lat^T chunk is the stationary and the row's
            qT [128 d, Hl] the moving operand, 4 chunks accumulated in fp32 PSUM -> [128 pools, Hl];
            + the pool mask (bias) -> S[:, b, (tile, token), h] fp32.
  softmax   one batched chain per group of G = min(Bp, 8) rows (one group at B <= 16): per-partition max over the
            17 blocks, cross-partition max by a TensorE transpose + VectorE reduce, broadcast back by a ones matmul;
            E = exp(S - max) fp32 (ScalarE), P = bf16(E) (the attention weights for TensorE), the denominators
            sum_k E fp32: per-partition sums, then the partition sum on TensorE over an exact 3-way bf16 split
            (x1 + x2 + x3 == x) with a ones column (exact products, fp32 PSUM); reciprocal (VectorE, fp32).
  P x lat   (K0, the control `dsa_decode_tkg_k0`) per row 17 accumulating matmuls into one fp32 PSUM bank [Hl, 512]:
            stationary P[128 pools, Hl] of each (tile, token) block, moving the gathered token-major rows [128 pools,
            512] (no transpose), then the tail block (stationary P[4 Bp, Hl], moving tl [4 Bp, 512]); o = PSUM * (1 /
            sum) in fp32, one bf16 rounding; one DMA of the program's [Hl, Bp, 512] block to o_lat.
            (plan 9, the production entry `dsa_decode_tkg` = K1) flipped: per (row, 128-d chunk c) the same 17 blocks
            in the same order with the gathered lat chunk [128 pools, 128 d] (tail: tl[0:4 Bp, chunk]) as the
            stationary and P[pools, Hl] as the moving operand -> o^T [128 d, (c, row, h)] in one fp32 PSUM bank (the
            QK loop's several-groups-per-bank form, flags inferred); the denominators on every partition by a [128,
            128] ones stationary over the same exact 3-way split (fp32); o^T * (1 / sum) in fp32, one bf16 rounding;
            4 exact TensorE transposes [128 d, (row, h)] -> [(row, h), 128 d] and one output DMA per softmax group.
            Bitwise K0 in the NKI simulator (B 2 / 8 / 16 / 32) and on device (j27: B 8 / 16, -17 us at B 16).
  arms      K2 (`dsa_decode_tkg_k2`): K1 with softmax groups of 4 rows over the same min(Bp, 8) gather buffers (group
            2's logits can overlap group 1's softmax). K3 (`dsa_decode_tkg_k3`, bench only): K1 + W_uv applied from o^T
            (stationary o^T[:, c, head h's rows] [128 d, G], moving w_uv^T[h, c] [128 d, 256], 4 chunks in fp32 PSUM)
            -> o [B, Hl, 256]. ISO (`dsa_decode_tkg_iso`, the latency layout's multi-row decode): K1 with the
            row-position-independent denominators below. LSE_CP (`dsa_decode_tkg_lse_cp`, the CP-8 decode site at
            `dsa.CP_FUSE` >= 1): `dsa_decode_tkg_lse` with (idxT, orow, bias) built in the kernel from the raw
            selection (`_cp_args`, which also clamps the ids). Every entry is a thin wrapper whose own text names its
            arm and the impl revision (the NKI compile cache keys on the entry's source only).
  iso       a row's tail tokens sit on partitions 4 b'..4 b' + 3 (b' = its program-local index), so in the denominators
            above its tail weights are added into those partitions' 16-block selection sums before the partition sum
            and their rounding depends on b' (and on nothing else). ISO zeroes the tail block of E once P = bf16(E) is
            taken (an exact +0.0: the per-partition sums cover the 16 selection blocks, pool p on partition p for
            every b'), splits the tail weights [128, (row, h)] exactly into 3 bf16 parts of their own and accumulates
            their partition sums into the same PSUM denominators after the selection's: every value a row's
            denominator adds is then independent of b' (its 4 tail weights on its own partitions, an exact 0 on every
            other partition) and of its batch mates. o differs from K1's only in the denominators' rounding.
Dropped keys get -1e30 added (their exp is exactly 0; every row keeps >= 1 key: the open pool's token pos when
(pos + 1) % 4 != 0, else the just-completed pool, which is visible and therefore selected).

DMA forms (glmflash/neuron/NOTES.md device-safety rules; trace-time checks in tests/test_dsa_decode_nki.py, source
checks in tests/test_round8_static.py): runtime offsets appear only on HBM sources read by `dma_copy` from the 2-D
[S * Cmax/4, 2048] view with `indirect_dim=0` and a two-level pattern whose partition step is non-zero and which stays
inside one row: the [128, 1] int32 vector-offset gather [[2048, 128], [1, 2048]] (`GATHER_DGE`) and the [1, 1] int32
scalar-offset HWDGE read [[512, 4], [1, 512]] of the open pool. Every offset tile is a dedicated SBUF tensor written by
a `tensor_copy` before its DMA; no dma_transpose, no [128, M > 1] offset, no stride-0 partition pattern, no
runtime-offset write, no compute instruction at a runtime offset; oob_mode stays `error` (the caller clamps every id).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
KPOOL = 4  # tokens per pool
R = 512  # latent width (KV_LORA): one token's lat row
ROW = KPOOL * R  # one pool row of lat viewed as [S * Cmax/4, 2048]: 2048 bf16 = 4 KiB
NT = 4  # 128-pool tiles per row: the 512 selection entries
NCH = R // PMAX  # latent chunks of 128 (the logits' contraction tiles)
NTOK = NT * KPOOL  # (tile, token) score blocks of the selection
NBLK = NTOK + 1  # + the open pool's tail block
GROUP_MAX = 8  # rows per softmax group (each row's gathered tiles stay resident: 16 KiB per partition)
TR_BANK = 8  # bf16 [128, 128] transposes per PSUM bank (2 KiB per partition)
V_UV = 256  # W_uv output width (V_DIM), arm K3
TAIL_MASK = 511  # issue #21 (`_cp_args`): the open pool's index inside its page (op & 511)
NEG = -1.0e30  # additive mask: s + NEG == NEG for every finite logit, exp(NEG - max) == 0
# DGE of the vector-offset gathers: moe_cte's default form (no dge_mode; neuronx-cc generates the descriptors on the
# software DGE). HWDGE cannot take a vector offset: the NKI front end rejects it ("dma_copy_indirect only supports
# SWDGE, got dge_mode=dge_mode.hwdge").
GATHER_DGE = "default"


def _gather_dge():
    return {"dge_mode": nisa.dge_mode.hwdge} if GATHER_DGE == "hwdge" else {}


def _split3(dst3, src, tmp):
    """src (fp32) -> dst3[0] + dst3[1] + dst3[2] == src exactly, each a bf16 tile (`mhc_nki._split3`)."""
    a, b, c = dst3
    nisa.tensor_copy(dst=a, src=src, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=tmp, data1=src, data2=a, op=nl.subtract, engine=nisa.engine.vector)
    nisa.tensor_copy(dst=b, src=tmp, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=c, data1=tmp, data2=b, op=nl.subtract, engine=nisa.engine.vector)


def dsa_decode_tkg(q_lat, lat_rows, idxT, orow, bias):
    """The production entry (plan 9: arm K1, the flipped P x lat; impl rev p9.1). Its own text names the arm and the
    revision: the NKI compile cache keys on the entry's source only (moe.md "NKI compile-cache hazard")."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=GROUP_MAX, rev="p9.1")


def dsa_decode_tkg_k0(q_lat, lat_rows, idxT, orow, bias):
    """Arm K0 (the control: round 8's P x lat, P stationary, the token-major lat moving; impl rev p9.1)."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=False, sgroup=GROUP_MAX, rev="p9.1")


def dsa_decode_tkg_k1(q_lat, lat_rows, idxT, orow, bias):
    """Arm K1 (the flipped P x lat; impl rev p9.1)."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=GROUP_MAX, rev="p9.1")


def dsa_decode_tkg_k2(q_lat, lat_rows, idxT, orow, bias):
    """Arm K2 (the flipped P x lat + softmax groups of 4 rows over the same gather buffers; impl rev p9.1)."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=4, rev="p9.1")


def dsa_decode_tkg_k3(q_lat, lat_rows, idxT, orow, bias, w_uvT):
    """Arm K3 (K1 + W_uv applied in the kernel from o^T: w_uvT [Hl, 512, 256] bf16 (= w_uv.transpose(1, 2)) -> o
    [B, Hl, 256] bf16, fp32 accumulation, one bf16 rounding; impl rev p9.1)."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=GROUP_MAX, rev="p9.1", w_uvT=w_uvT)


def dsa_decode_tkg_lse(q_lat, lat_rows, idxT, orow, bias):
    """AgentX stage 3a (CP-striped arena, impl rev s3a.1): arm K1 that also returns each (row, head)'s softmax
    statistics -> (o_lat [B, Hl, 512] bf16, stats [2, B * Hl] fp32: row 0 = -max, row 1 = the denominator sum_k
    exp(s_k - max), column b * Hl + h). Built for Hl = 64 (all heads of a rank's local keys: B <= 4 per call); a logits
    PSUM tile wider than one bank (NTOK * Hl > 512) is split per 128-pool tile. Hl <= 64 at NTOK * Hl <= 512 runs the
    production entry's instruction stream plus the statistics DMAs."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=GROUP_MAX, rev="s3a.1", lse=True)


def dsa_decode_tkg_iso(q_lat, lat_rows, idxT, orow, bias):
    """Arm K1 with row-position-independent denominators (module docstring "iso"; impl rev iso.1): each row's o_lat is
    bitwise the same at every position in the call and with any batch mates. The latency layout's (l64) decode
    attention at R > 1 rows (C2 / C4 and the C1 MTP verify), `dsa.decode_iso_kernel`."""
    return _decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=GROUP_MAX, rev="iso.1", iso=True)


def dsa_decode_tkg_lse_cp(q_lat, lat_rows, sel, keep, base_r, start, cp):
    """Issue #21 (`dsa.CP_FUSE` >= 1, impl rev i21.1): `dsa_decode_tkg_lse` with its (idxT, orow, bias) built in the
    kernel from the CP decode site's raw selection: sel [B, 512] int32 (the local select kernel's ids, -1 pads), keep
    [B, 512] fp32 0 / 1 (the merge kernel's verdict), base_r / start [B] int32 (the arena keyword base + tp_rank, the
    rows' positions), cp static (a power of two) -> (o_lat, stats), bitwise `dsa_decode_tkg_lse` on
    `dsa.decode_kernel_args_cp`'s arguments (`_cp_args`)."""
    return _decode(q_lat, lat_rows, None, None, None, flip=True, sgroup=GROUP_MAX, rev="i21.1", lse=True,
                   cpa=(sel, keep, base_r, start, cp))


def _bcast_row(row, n, ones1):
    """[1, n] fp32 on partition 0 (values exact in fp32) -> [128, n] fp32 on every partition, exactly: an exact bf16
    3-way split and K = 1 ones matmuls accumulated in fp32 PSUM (`dsa_cp_select_nki._bcast`)."""
    f32, bf16 = nl.float32, nl.bfloat16
    parts = [nl.ndarray((1, n), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, row, nl.ndarray((1, n), dtype=f32, buffer=nl.sbuf))
    ps = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.psum)
    for k in range(3):
        nisa.nc_matmul(dst=ps, stationary=ones1, moving=parts[k], accumulate=k > 0)
    out = nl.ndarray((PMAX, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=ps, engine=nisa.engine.vector)
    return out


def _cp_args(cpa, B, Bp, pid, NR):
    """Issue #21: the program's (idx_sb [128, Bp * NT] int32, bias_sb [128, Bp, NT + 1] fp32, orow_sb [1, Bp] int32)
    from cpa = (sel, keep, base_r, start, cp), the values `dsa.decode_kernel_args_cp` builds in torch (`cp_decode`):

        pb    = (base_r >> log2(2048 cp)) << 9          the extent's first physical pool row (base = base_r - rank)
        on    = sel >= 0 and keep > 0                   rows = clamp(on ? pb + sel : pb, 0, NR - 1), bias = on ? 0 : NEG
        op    = (start + 1) >> 2, pg = (4 op) >> 11     the open pool and its page inside the extent
        own   = (pg & (cp - 1)) == (base_r & (cp - 1))  this rank holds the open pool's page
        orow  = clamp(own ? pb + ((pg >> log2 cp) << 9) + (op & 511) : 0, 0, NR - 1)
        tail  = [p, b] 0 iff p >> 2 == b and (p & 3) < (own ? (start + 1) & 3 : 0), else NEG

    Integers by bitvec ops on int32 tiles, sums through the fp32 ALU (every value < 2^24: exact); the per-row values
    reach every partition by `_bcast_row`. sel / keep are read with a static element-strided pattern (entry 128 g + p
    of row b on partition p, column (b, g)): no runtime offset."""
    sel, keep, base_r, start, cp = cpa
    f32, i32, bf16 = nl.float32, nl.int32, nl.bfloat16
    vec = nisa.engine.vector
    kernel_assert(cp > 1 and cp & (cp - 1) == 0, f"cp must be a power of two > 1, got {cp}")
    kernel_assert(tuple(sel.shape) == (B, NT * PMAX) and tuple(keep.shape) == (B, NT * PMAX)
                  and tuple(base_r.shape) == (B,) and tuple(start.shape) == (B,),
                  f"sel / keep [B, 512], base_r / start [B]: {tuple(sel.shape)}, {tuple(keep.shape)}, "
                  f"{tuple(base_r.shape)}, {tuple(start.shape)}")
    lg = cp.bit_length() - 1
    b0 = pid * Bp
    last = float(NR - 1)
    # ---- per-row values on partition 0
    b_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_i, src=base_r.ap(pattern=[[B, 1], [1, Bp]], offset=b0))
    s_i = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s_i, src=start.ap(pattern=[[B, 1], [1, Bp]], offset=b0))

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
    orow_sb = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=orow_sb, src=tr, engine=vec)
    row = nl.ndarray((1, 2 * Bp), dtype=f32, buffer=nl.sbuf)  # [pb | tail count]
    nisa.tensor_copy(dst=row[:, 0:Bp], src=pb, engine=vec)
    nisa.tensor_tensor(dst=row[:, Bp:2 * Bp], data1=iop(p1, nl.bitwise_and, KPOOL - 1), data2=own, op=nl.multiply,
                       engine=vec)
    ones1 = nl.ndarray((1, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones1, value=1.0)
    rb = _bcast_row(row, 2 * Bp, ones1)  # [128, 2 Bp] on every partition

    # ---- the selection entries: [p, b, g] = entry 128 g + p of program row b
    sel_sb = nl.ndarray((PMAX, Bp, NT), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_sb, src=sel.ap(pattern=[[1, PMAX], [NT * PMAX, Bp], [PMAX, NT]], offset=b0 * NT * PMAX))
    kp_sb = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=kp_sb, src=keep.ap(pattern=[[1, PMAX], [NT * PMAX, Bp], [PMAX, NT]], offset=b0 * NT * PMAX))
    sf = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sf, src=sel_sb, engine=vec)
    on = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=on, data=sf, op0=nl.greater_equal, operand0=0.0, engine=vec)
    k1 = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=k1, data=kp_sb, op0=nl.greater, operand0=0.0, engine=vec)
    nisa.tensor_tensor(dst=on, data1=on, data2=k1, op=nl.multiply, engine=vec)
    rows = nl.ndarray((PMAX, Bp, NT), dtype=f32, buffer=nl.sbuf)  # pb + on * sel, clamped
    nisa.tensor_tensor(dst=rows, data1=sf, data2=on, op=nl.multiply, engine=vec)
    nisa.tensor_tensor(dst=rows, data1=rows, data2=rb[:, 0:Bp].expand_dim(2).broadcast(2, NT), op=nl.add, engine=vec)
    nisa.tensor_scalar(dst=rows, data=rows, op0=nl.maximum, operand0=0.0, op1=nl.minimum, operand1=last, engine=vec)
    idx_sb = nl.ndarray((PMAX, Bp * NT), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_sb, src=rows.reshape((PMAX, Bp * NT)), engine=vec)
    bias_sb = nl.ndarray((PMAX, Bp, NT + 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=bias_sb[:, :, 0:NT], data=on, op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                       operand1=-NEG, engine=vec)
    # ---- the tail block: partition p holds token p & 3 of program row p >> 2
    pi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=pi, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    pqi = nl.ndarray((PMAX, 2), dtype=i32, buffer=nl.sbuf)  # [p >> 2 | p & 3]
    nisa.tensor_scalar(dst=pqi[:, 0:1], data=pi, op0=nl.right_shift, operand0=2, engine=vec)
    nisa.tensor_scalar(dst=pqi[:, 1:2], data=pi, op0=nl.bitwise_and, operand0=KPOOL - 1, engine=vec)
    pq = nl.ndarray((PMAX, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pq, src=pqi, engine=vec)
    bcol = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # [., b] = b
    nisa.iota(dst=bcol, pattern=[[1, Bp]], offset=0, channel_multiplier=0)
    tk = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tk, data=bcol, op0=nl.equal, operand0=pq[:, 0:1], engine=vec)
    tl_ = nl.ndarray((PMAX, Bp), dtype=f32, buffer=nl.sbuf)  # (p & 3) < count
    nisa.tensor_scalar(dst=tl_, data=rb[:, Bp:2 * Bp], op0=nl.greater, operand0=pq[:, 1:2], engine=vec)
    nisa.tensor_tensor(dst=tk, data1=tk, data2=tl_, op=nl.multiply, engine=vec)
    nisa.tensor_scalar(dst=bias_sb[:, :, NT], data=tk, op0=nl.subtract, operand0=1.0, op1=nl.multiply,
                       operand1=-NEG, engine=vec)
    return idx_sb, bias_sb, orow_sb


def _decode(q_lat, lat_rows, idxT, orow, bias, flip, sgroup, rev, w_uvT=None, lse=False, iso=False, cpa=None):
    """The kernel body; `flip` (P x lat orientation), `sgroup` (rows per softmax group) and `w_uvT` (in-kernel W_uv)
    pick the arm (module docstring); `rev` only tags the entries' source text; `lse` (AgentX stage 3a) adds the
    statistics output (`dsa_decode_tkg_lse`); `iso` sums the open-pool tail weights apart (`dsa_decode_tkg_iso`);
    `cpa` builds (idxT, orow, bias) in the kernel from the CP decode site's selection (`dsa_decode_tkg_lse_cp`,
    `_cp_args`). No entry combines `iso` with `cpa`."""
    B, Hl, Rq = q_lat.shape
    NR, W = lat_rows.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Rq == R and W == ROW, f"dsa_decode_tkg needs q_lat [B, Hl, {R}] and lat rows [N, {ROW}]: "
                                        f"{tuple(q_lat.shape)}, {tuple(lat_rows.shape)}")
    kernel_assert(B % nprog == 0, f"dsa_decode_tkg needs B % {nprog} == 0 (rows split over the programs), got B={B}")
    Bp = B // nprog
    BH = Bp * Hl
    kernel_assert(0 < BH <= PMAX and 0 < KPOOL * Bp <= PMAX and NCH * BH <= 2 * R,
                  f"dsa_decode_tkg needs (B / {nprog}) * Hl <= 128: B={B}, Hl={Hl}")
    kernel_assert(cpa is not None or (tuple(idxT.shape) == (PMAX, B * NT) and tuple(orow.shape) == (1, B)
                                      and tuple(bias.shape) == (PMAX, B * (NT + 1))),
                  "idxT / orow / bias shapes " + ("(in-kernel)" if cpa is not None else
                                                  f"{tuple(idxT.shape)} / {tuple(orow.shape)} / {tuple(bias.shape)}")
                  + f" (B={B})")
    NB = min(Bp, GROUP_MAX)  # gather buffers (16 KiB per partition each)
    G = min(sgroup, NB)  # rows per softmax group
    kernel_assert(Bp % NB == 0 and NB % G == 0,
                  f"dsa_decode_tkg rows per program {Bp} must be a multiple of the buffers {NB} and of the group {G}")
    kernel_assert(w_uvT is None or flip, "the in-kernel W_uv needs the flipped P x lat (o^T)")
    kernel_assert(not iso or flip, "the row-position-independent denominators are built on the flipped P x lat (K1)")
    kernel_assert(not (iso and cpa is not None), "iso (the l64 decode) and cpa (the CP-8 decode site) never combine")
    GH = G * Hl
    T4 = KPOOL * Bp  # tail partitions: token i of program row b on partition 4 b + i
    f32, i32, bf16 = nl.float32, nl.int32, q_lat.dtype
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)

    kernel_assert(not lse or (flip and w_uvT is None), "the statistics output needs arm K1")
    stats = nl.ndarray((2, B * Hl), dtype=f32, buffer=nl.shared_hbm) if lse else None
    split_s = NTOK * Hl > 512  # the logits of one row exceed one fp32 PSUM bank: one PSUM tile per 128-pool tile
    if w_uvT is None:
        o_lat = nl.ndarray((B, Hl, R), dtype=bf16, buffer=nl.shared_hbm)
    else:
        kernel_assert(tuple(w_uvT.shape) == (Hl, R, V_UV), f"w_uvT must be [Hl, {R}, {V_UV}]: {tuple(w_uvT.shape)}")
        o_lat = nl.ndarray((B, Hl, V_UV), dtype=bf16, buffer=nl.shared_hbm)
        wv = nl.ndarray((PMAX, Hl, NCH, V_UV), dtype=bf16, buffer=nl.sbuf)  # w_uv^T chunks [r, h, c, v]
        for h in range(Hl):
            nisa.dma_copy(dst=wv[:, h, :, :], src=w_uvT.ap(pattern=[[V_UV, PMAX], [PMAX * V_UV, NCH], [1, V_UV]],
                                                           offset=h * R * V_UV), dge_mode=hw,
                          engine=queues[h % 2])

    # ---- the program's inputs (static DMAs)
    q_sb = nl.ndarray((BH, R), dtype=bf16, buffer=nl.sbuf)  # [(b, h), r]
    nisa.dma_copy(dst=q_sb, src=q_lat.ap(pattern=[[R, BH], [1, R]], offset=pid * BH * R))
    if cpa is not None:
        idx_sb, bias_sb, orow_sb = _cp_args(cpa, B, Bp, pid, NR)
    else:
        idx_sb = nl.ndarray((PMAX, Bp * NT), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx_sb, src=idxT.ap(pattern=[[B * NT, PMAX], [1, Bp * NT]], offset=pid * Bp * NT))
        bias_sb = nl.ndarray((PMAX, Bp, NT + 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bias_sb, src=bias.ap(pattern=[[B * (NT + 1), PMAX], [1, Bp * (NT + 1)]],
                                               offset=pid * Bp * (NT + 1)))
        orow_sb = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=orow_sb, src=orow.ap(pattern=[[B, 1], [1, Bp]], offset=pid * Bp))
    ones_row = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)  # broadcast stationary
    nisa.memset(dst=ones_row, value=1.0)
    if flip:
        ones_sq = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # partition sums on every partition
        nisa.memset(dst=ones_sq, value=1.0)
    else:
        ones_col = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)  # partition-sum moving operand
        nisa.memset(dst=ones_col, value=1.0)

    # ---- the open pools' tokens: one scalar-offset HWDGE read per row (its own [1, 1] id tile)
    tl = nl.ndarray((T4, R), dtype=bf16, buffer=nl.sbuf)
    for b in range(Bp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
        nisa.dma_copy(dst=tl[KPOOL * b:KPOOL * (b + 1), :],
                      src=lat_rows.ap(pattern=[[R, KPOOL], [1, R]], offset=0, scalar_offset=ob, indirect_dim=0),
                      dge_mode=hw, engine=queues[b % 2])

    # ---- the selected pools: per row 4 gathers of 128 pool rows (a [128, 1] vector offset each), issued up front
    G_BUFS = [nl.ndarray((PMAX, NT, ROW), dtype=bf16, buffer=nl.sbuf) for _ in range(NB)]

    def gather_row(b):
        gat = G_BUFS[b % NB]
        for g in range(NT):
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vi, src=idx_sb[:, b * NT + g:b * NT + g + 1])
            nisa.dma_copy(dst=gat[:, g, :],
                          src=lat_rows.ap(pattern=[[ROW, PMAX], [1, ROW]], offset=0, vector_offset=vi, indirect_dim=0),
                          **_gather_dge())

    for b in range(NB):
        gather_row(b)

    # ---- q^T per latent chunk (bit-exact transposes): qT[d, c, (b, h)]
    ps_q = nl.ndarray((PMAX, NCH * BH), dtype=bf16, buffer=nl.psum)
    for c in range(NCH):
        nisa.nc_transpose(dst=ps_q[:, c * BH:(c + 1) * BH], data=q_sb[:, c * PMAX:(c + 1) * PMAX],
                          engine=nisa.engine.tensor)
    qT = nl.ndarray((PMAX, NCH, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT.reshape((PMAX, NCH * BH)), src=ps_q, engine=nisa.engine.vector)

    # ---- key-major logits S[pool | tail token, (b, block, h)] fp32 (+ mask); the tail block first
    S = nl.ndarray((PMAX, Bp * NBLK * Hl), dtype=f32, buffer=nl.sbuf)
    S4 = S.reshape((PMAX, Bp, NBLK, Hl))
    nisa.memset(dst=S4[:, :, NTOK, :], value=NEG)  # tail partitions >= 4 Bp: no key
    ps_tt = nl.ndarray((PMAX, NCH * T4), dtype=bf16, buffer=nl.psum)
    for c in range(NCH):
        nisa.nc_transpose(dst=ps_tt[:, c * T4:(c + 1) * T4], data=tl[:, c * PMAX:(c + 1) * PMAX],
                          engine=nisa.engine.tensor)
    tlT = nl.ndarray((PMAX, NCH, T4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tlT.reshape((PMAX, NCH * T4)), src=ps_tt, engine=nisa.engine.vector)
    ps_ts = nl.ndarray((T4, BH), dtype=f32, buffer=nl.psum)
    for c in range(NCH):
        nisa.nc_matmul(dst=ps_ts, stationary=tlT[:, c, :], moving=qT[:, c, :], accumulate=c > 0)
    nisa.tensor_tensor(dst=S4[0:T4, :, NTOK, :], data1=ps_ts.reshape((T4, Bp, Hl)),
                       data2=bias_sb[0:T4, :, NT].expand_dim(2).broadcast(2, Hl), op=nl.add,
                       engine=nisa.engine.vector)

    lT = [nl.ndarray((PMAX, KPOOL * NCH, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    if not flip:
        o_sb = nl.ndarray((Hl, Bp, R), dtype=bf16, buffer=nl.sbuf)
    n_tile = 0

    for g0 in range(0, Bp, G):
        for b in range(g0, g0 + G):
            if b >= NB:
                gather_row(b)  # into the buffer of row b - NB (an earlier group: its P x lat is issued)
        # ---- logits of the group's rows
        for b in range(g0, g0 + G):
            gat = G_BUFS[b % NB]
            if not split_s:
                ps_s = nl.ndarray((PMAX, NTOK * Hl), dtype=f32, buffer=nl.psum)
            s0 = b * NBLK * Hl
            for g in range(NT):
                if split_s:
                    ps_s = nl.ndarray((PMAX, KPOOL * Hl), dtype=f32, buffer=nl.psum)
                L = lT[n_tile % 2]
                n_tile += 1
                for half in range(KPOOL * NCH // TR_BANK):
                    pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(TR_BANK):
                        tc = half * TR_BANK + k
                        t, c = tc // NCH, tc % NCH
                        nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                          data=gat[:, g, t * R + c * PMAX:t * R + (c + 1) * PMAX],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=L[:, half * TR_BANK:(half + 1) * TR_BANK, :].reshape(
                        (PMAX, TR_BANK * PMAX)), src=pt, engine=nisa.engine.vector if half == 0 else nisa.engine.scalar)
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    sb = t if split_s else blk
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_s[:, sb * Hl:(sb + 1) * Hl], stationary=L[:, t * NCH + c, :],
                                       moving=qT[:, c, b * Hl:(b + 1) * Hl])  # flags inferred (several groups)
                if split_s:
                    d0 = s0 + g * KPOOL * Hl
                    nisa.tensor_tensor(dst=S[:, d0:d0 + KPOOL * Hl].reshape((PMAX, KPOOL, Hl)),
                                       data1=ps_s.reshape((PMAX, KPOOL, Hl)),
                                       data2=bias_sb[:, b, g:g + 1].broadcast(1, KPOOL).expand_dim(2).broadcast(2, Hl),
                                       op=nl.add, engine=nisa.engine.vector)
            if split_s:
                continue
            nisa.tensor_tensor(dst=S[:, s0:s0 + NTOK * Hl].reshape((PMAX, NT, KPOOL, Hl)),
                               data1=ps_s.reshape((PMAX, NT, KPOOL, Hl)),
                               data2=bias_sb[:, b, 0:NT].expand_dim(2).broadcast(2, KPOOL).expand_dim(3).broadcast(
                                   3, Hl), op=nl.add, engine=nisa.engine.vector)

        # ---- one softmax chain for the group (fp32 statistics)
        Sg = S[:, g0 * NBLK * Hl:(g0 + G) * NBLK * Hl].reshape((PMAX, G, NBLK, Hl))
        pmax = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=pmax, op=nl.maximum, data=Sg.permute((0, 1, 3, 2)), axis=3)
        ps_m = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_m, data=pmax.reshape((PMAX, GH)), engine=nisa.engine.tensor)
        nmax = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=ps_m, axis=1, negate=True)
        ps_r = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_r, data=nmax, engine=nisa.engine.tensor)
        nrow = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nrow, src=ps_r, engine=nisa.engine.vector)
        ps_b = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)  # -max of every (row, head), on every partition
        nisa.nc_matmul(dst=ps_b, stationary=ones_row, moving=nrow, accumulate=False)
        E = nl.ndarray((PMAX, G, NBLK, Hl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=E, data1=Sg, data2=ps_b.reshape((PMAX, G, Hl)).expand_dim(2).broadcast(2, NBLK),
                           op=nl.add, engine=nisa.engine.vector)
        nisa.activation(dst=E, op=nl.exp, data=E)
        P = nl.ndarray((PMAX, G, NBLK, Hl), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=P, src=E, engine=nisa.engine.vector)
        if iso:  # the tail weights apart; the per-partition sums below then cover the 16 selection blocks only
            et = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=et, src=E[:, :, NTOK, :], engine=nisa.engine.vector)
            nisa.memset(dst=E[:, :, NTOK, :], value=0.0)
        rs = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)
        parts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(parts, rs, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))
        if iso:
            tparts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
            _split3(tparts, et, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))

        if not flip:
            ps_d = nl.ndarray((Hl, G), dtype=f32, buffer=nl.psum)  # denominators [h, row]
            for i in range(G):
                for k in range(3):
                    nisa.nc_matmul(dst=ps_d[:, i:i + 1], stationary=parts[k][:, i, :], moving=ones_col)  # inferred
            inv = nl.ndarray((Hl, G), dtype=f32, buffer=nl.sbuf)
            nisa.reciprocal(dst=inv, data=ps_d)

            # ---- P x lat on the token-major rows (+ the tail), normalised in fp32, one bf16 rounding
            for i in range(G):
                b = g0 + i
                gat = G_BUFS[b % NB]
                po = nl.ndarray((Hl, R), dtype=f32, buffer=nl.psum)
                for g in range(NT):
                    for t in range(KPOOL):
                        blk = g * KPOOL + t
                        nisa.nc_matmul(dst=po, stationary=P[:, i, blk, :], moving=gat[:, g, t * R:(t + 1) * R],
                                       accumulate=blk > 0)
                nisa.nc_matmul(dst=po, stationary=P[0:T4, i, NTOK, :], moving=tl, accumulate=True)
                nisa.tensor_scalar(dst=o_sb[:, b, :], data=po, op0=nl.multiply, operand0=inv[:, i:i + 1],
                                   engine=nisa.engine.vector)
            continue

        # ---- flipped (plan 9): the denominators of the group's (row, head) columns on every partition (the same
        # exact 3-way split and fp32 partition sums), their reciprocals
        ps_db = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)
        for k in range(3):
            nisa.nc_matmul(dst=ps_db, stationary=ones_sq, moving=parts[k].reshape((PMAX, GH)), accumulate=k > 0)
        if iso:  # the tail's partition sums after the selection's, into the same fp32 PSUM denominators
            for k in range(3):
                nisa.nc_matmul(dst=ps_db, stationary=ones_sq, moving=tparts[k].reshape((PMAX, GH)), accumulate=True)
        invb = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=invb, data=ps_db)
        if lse:  # AgentX stage 3a: the group's (-max, denominator) per (row, head) column -> stats
            st = nl.ndarray((1, 2, GH), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=st[:, 0, :], src=nrow, engine=nisa.engine.vector)
            nisa.tensor_copy(dst=st[:, 1, :], src=ps_db[0:1, :], engine=nisa.engine.vector)
            c0 = (pid * Bp + g0) * Hl
            nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=c0), src=st[:, 0, :])
            nisa.dma_copy(dst=stats.ap(pattern=[[GH, 1], [1, GH]], offset=B * Hl + c0), src=st[:, 1, :])
        # ---- P x lat flipped: per (row, chunk) the 17 blocks accumulated in order, the gathered lat chunk [128 pools,
        # 128 d] stationary, P [pools, Hl] moving -> o^T [d, (c, row, h)] fp32 in one PSUM bank
        ps_o = nl.ndarray((PMAX, NCH, G, Hl), dtype=f32, buffer=nl.psum)
        for i in range(G):
            b = g0 + i
            gat = G_BUFS[b % NB]
            for c in range(NCH):
                for g in range(NT):
                    for t in range(KPOOL):
                        blk = g * KPOOL + t
                        d0 = t * R + c * PMAX
                        nisa.nc_matmul(dst=ps_o[:, c, i, :], stationary=gat[:, g, d0:d0 + PMAX],
                                       moving=P[:, i, blk, :])  # flags inferred (several groups)
                nisa.nc_matmul(dst=ps_o[:, c, i, :], stationary=tl[0:T4, c * PMAX:(c + 1) * PMAX],
                               moving=P[0:T4, i, NTOK, :])
        oT = nl.ndarray((PMAX, NCH, GH), dtype=bf16, buffer=nl.sbuf)  # o^T normalised in fp32, one bf16 rounding
        nisa.tensor_tensor(dst=oT, data1=ps_o.reshape((PMAX, NCH, GH)), data2=invb.expand_dim(1).broadcast(1, NCH),
                           op=nl.multiply, engine=nisa.engine.vector)
        r0 = pid * Bp + g0  # the group's first row in the call
        if w_uvT is None:
            # ---- back to o_lat: 4 exact transposes [128 d, (row, h)] -> [(row, h), 128 d], one DMA per group
            ps_t = nl.ndarray((GH, R), dtype=bf16, buffer=nl.psum)
            for c in range(NCH):
                nisa.nc_transpose(dst=ps_t[:, c * PMAX:(c + 1) * PMAX], data=oT[:, c, :], engine=nisa.engine.tensor)
            o_g = nl.ndarray((GH, R), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_g, src=ps_t, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=o_lat.ap(pattern=[[R, GH], [1, R]], offset=r0 * Hl * R), src=o_g)
        else:
            # ---- K3: o[row, h, v] = sum_d o^T[d, (row, h)] w_uv^T[h, d, v]: per head, o^T's [128 d, G] columns of the
            # head stationary, w_uv^T [128 d, 256] moving, 4 chunks accumulated in fp32; two heads per PSUM bank
            y = nl.ndarray((G, Hl, V_UV), dtype=bf16, buffer=nl.sbuf)
            oT4 = oT.reshape((PMAX, NCH, G, Hl))
            for h2 in range(0, Hl, 2):
                ps_y = nl.ndarray((G, 2, V_UV), dtype=f32, buffer=nl.psum)
                for hh in range(2):
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_y[:, hh, :], stationary=oT4[:, c, :, h2 + hh],
                                       moving=wv[:, h2 + hh, c, :])  # flags inferred (two groups)
                nisa.tensor_copy(dst=y[:, h2:h2 + 2, :], src=ps_y, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=o_lat.ap(pattern=[[Hl * V_UV, G], [1, Hl * V_UV]], offset=r0 * Hl * V_UV),
                          src=y.reshape((G, Hl * V_UV)))

    if not flip:
        nisa.dma_copy(dst=o_lat.ap(pattern=[[R, Hl], [Hl * R, Bp], [1, R]], offset=pid * Bp * Hl * R), src=o_sb)
    if lse:
        return o_lat, stats
    return o_lat
