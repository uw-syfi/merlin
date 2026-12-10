"""AgentX stage 0: the DSA prefill attention over a long context (up to 262,144 tokens) read straight from the token
arena (`dsa.arena_forward`, prefill T > 1). Plain function: the caller applies `nki.jit` and launches it on the LNC2
grid (`[2]`).

`dsa_prefill_attn_arena(q_lat, lat_sb, sel, aux, trips, sb0, n_sb)` -> o_lat [T, Hl, 512] bf16, for every row t and
head h

    o_lat[t, h] = sum_s softmax_s(q_lat[t, h] . lat[base + s] + bias[t, s]) * lat[base + s]     fp32 statistics

over the keys s of the row's superblocks (2048 keys each), with bias 0 for a kept token (its pool selected, or the open
pool's tail token <= the row's position) and -1e30 otherwise: `dsa_prefill_nki.dsa_prefill_attn_pooled`'s math and
bias construction (the same per-row online softmax, P in bf16, fp32 sums, one bf16 rounding at the end). q_lat already
carries the 1/16 scale.

What differs from `dsa_prefill_attn_pooled` (whose SBUF tiles span the whole context bucket and whose key loop is
unrolled: neither scales past ~16k keys):
  - per 128-row block, ONE `nl.fori_loop` over the block's superblocks with a runtime trip count (`trips[b]`, the
    superblocks up to the block's last row: the work follows the chunk's real start, not the bucket);
  - the latent is read from the arena itself (`lat_sb` = the arena [NTOK, 512] viewed [NTOK / 2048, 2048 * 512], no
    copy) by a scalar-offset HWDGE read at an SBUF counter (the request's first superblock `sb0` + the iteration), and
    transposed in SBUF by bit-exact TensorE transposes (no latT copy in HBM);
  - the pool mask is read per superblock (`sel` = the chunk's [T, n_sb * 512] mask viewed [T * n_sb, 512], no copy) at
    a second SBUF counter; the open-pool tail test compares the pool index with nvis - 512 * iteration (an fp32 column
    decremented each iteration), so no compute instruction depends on a runtime offset.

Inputs (HBM):
    q_lat   [T, Hl, 512] bf16    T a multiple of 128
    lat_sb  [NSBA, 2048 * 512] bf16  the arena latent per 2048-token superblock (the request's tokens from sb0 * 2048)
    sel     the pool mask, row t's pools [512 i, 512 (i + 1)) at row t * n_sb + i (`dsa.select_pools`), either
            [T * n_sb, 512] 0 / 1 (uint8 or bf16) or, packed (j16: the 256k bucket's NEFF did not fit with a 268 MB
            mask gather), [T * n_sb, 64] bf16 integer values 0..255 whose bit j of value m is pool 8 m + j
            (`dsa.pack_pools`), unpacked here per superblock by integer shifts; with row_tp > 1 the rows are in the TP
            split's gathered order (`dsa.split_rows`: the block of chunk rows [128 b, 128 b + 128) is gathered block
            (b % row_tp) * nblk / row_tp + b // row_tp), read in place (no un-permute copy)
    aux     [T, 4] fp32         (nvis = (pos + 1) // 4, cnt = (pos + 1) % 4, ., .) per row (`dsa.prefill_select_aux`)
    trips   [T / 128, 1] int32  superblocks of each 128-row block, 1 <= trips[b] <= n_sb
    sb0     [1, 1] int32        the request's first arena superblock (its base / 2048)
    n_sb    static int          superblocks of the context bucket (C / 2048): the mask's width
    row_tp  static int          the mask's row-block interleave (1: chunk order)
Online softmax: the running max starts at -1e30 and every iteration rescales by exp(m_old - m_new): a superblock whose
keys are all dropped for a row yields m = -1e30 and garbage P = 1 that the next real maximum cancels exactly (exp(-1e30
- m) == 0), as in the unrolled kernel; every valid row keeps its own token, which lies in its last superblock.

Head loop software pipeline: every engine runs its queue in order and the sequential per-head chain (logits -> max ->
exp -> P^T -> PV) left TensorE idle during each head's softmax, so head h + 1's logits matmuls are issued before head
h's softmax tail, their PSUM evacuation (bias add, tile maxima) after head h's exp (so the vector queue does not wait on
the matmuls), and the softmax / P^T / PV buffers alternate by head parity (two sets). The arithmetic and its order per
element are unchanged (bitwise identical to the unpipelined loop).

Loop rules (glmflash/neuron/NOTES.md): every buffer the loop writes is allocated before it; PSUM tiles are used only
inside the loop (the prologue's q transposes have their own PSUM tile); the trip count is `register_load` of an SBUF
copy of trips[b]; the only runtime-offset DMAs are HWDGE reads of 2-D HBM views with `indirect_dim=0`, a non-zero
partition step and an SBUF [1, 1] int32 counter as `scalar_offset`, advanced by `tensor_scalar` after its reads.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
R = 512  # latent width (KV_LORA)
NCH = R // PMAX  # latent chunks: the logits' contraction tiles
KT = 512  # keys per logits tile (one fp32 PSUM bank)
SB = 2048  # keys per superblock (one loop iteration)
SB_TILES = SB // KT  # 4
NSUB = SB // PMAX  # 16 key sub-tiles of 128
SB_POOLS = SB // 4  # 512 pools per superblock
TR_BANK = 8  # bf16 [128, 128] transposes per PSUM bank
NEG = -1.0e30
HEAD_BUFS = 2  # per-head SBUF sets (softmax / P^T buffers) alternate by head parity


def split_blocks_even(nblk, nprog):
    """Row blocks of each program: block b to program b % nprog (the causal work per block is similar at long
    contexts: every block reads all superblocks up to its rows)."""
    return [[b for b in range(nblk) if b % nprog == p] for p in range(nprog)]


def dsa_prefill_attn_arena(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp=1):
    return _prefill(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp, lse=False)


def dsa_prefill_attn_union(q_lat, lat_sb, sel, aux, trips, ids_t, n_sb, row_tp=1):
    """The pool-union form (issue #16): n_sb is the number of 512-pool tiles per 128-row block (UT), `trips[b]` the
    tiles to run, `sel` the packed mask of each row's selected pools in the block union's slot order ([T * UT, 64]),
    `ids_t` [nblk * UT, 512] int32 the union's arena pool rows (tile (g, t): element p * 4 + grp = slot grp * 128 + p),
    aux (open pool's slot, cnt, ., .) per row: see `dsa.arena_union_prep`."""
    return _prefill(q_lat, lat_sb, sel, aux, trips, None, n_sb, row_tp, lse=False, ids_t=ids_t)


def dsa_prefill_attn_union_lse(q_lat, lat_sb, sel, aux, trips, ids_t, n_sb, row_tp=1):
    """The pool-union form with softmax statistics (issue #74: the segmented CP prefill past 262,144 tokens, one context
    segment per call): `dsa_prefill_attn_union`'s inputs (the segment's union tiles, `dsa.arena_union_prep` on the
    segment's pools) and `dsa_prefill_attn_arena_lse`'s outputs -> (o_lat [T, Hl, 512] bf16, stats [T, 2, Hl] fp32). A
    row without a kept key in the segment (an empty block union: one all-padding tile) has max -1e30 / NaN, which the
    caller drops (weight 0), as for the scan."""
    return _prefill(q_lat, lat_sb, sel, aux, trips, None, n_sb, row_tp, lse=True, ids_t=ids_t)


def dsa_prefill_attn_union_t(q_lat, lat_sb, sel_t, aux, trips, ids_t, mid_t, n_sb, row_tp=1, pipe=0):
    """Issue #74, the pool-union form reading the row-packed transposed mask (no per-row slot-order mask from the
    prep): `sel_t` [R, 16] bf16, row `g * P + pool` = the 128 rows of mask block g for that pool, value m bit j = row
    8 m + j (`dsa.pack_rows_t`; R >= nblk * P + 1, a zero row for the pad slots); `mid_t` [nblk * UT, 512] int32 the
    tile slots' rows of sel_t in `ids_t`'s layout (pad slots: the zero row). Per tile the kernel gathers the slots' 16
    values with the same SWDGE vector-offset gathers as the keys, unpacks them to [slot, row] bits and transposes them
    (TensorE, bit-exact) to the [row, slot] mask the scan body uses. See `dsa.arena_union_prep_t`.

    pipe=1 (issue #126): cross-tile prefetch. Tile t + 1's id reads and key / mask gathers are issued in tile t's
    iteration, right after tile t's keys have been read for their transposes and their copy to the working buffer,
    so they run behind tile t's head loop: the gathers land in a prefetch buffer (`l_pf`, `mrd`), each iteration
    copies its keys to the working buffer (`l_sb`, an SBUF -> SBUF DMA beside the key transposes, which read the
    prefetch buffer) and the head loop reads only the working buffer. The prefetch row counter stops at the block's
    last tile (the last iteration's extra prefetch re-reads a valid tile and is never used). Same keys, same mask,
    same arithmetic in the same order: bitwise the pipe=0 output."""
    return _prefill(q_lat, lat_sb, sel_t, aux, trips, None, n_sb, row_tp, lse=False, ids_t=ids_t, mid_t=mid_t,
                    pipe=pipe)


def dsa_prefill_attn_union_t_lse(q_lat, lat_sb, sel_t, aux, trips, ids_t, mid_t, n_sb, row_tp=1, pipe=0):
    """`dsa_prefill_attn_union_t` with the softmax statistics (the segmented CP prefill: one segment per call)."""
    return _prefill(q_lat, lat_sb, sel_t, aux, trips, None, n_sb, row_tp, lse=True, ids_t=ids_t, mid_t=mid_t,
                    pipe=pipe)


def dsa_prefill_attn_union_tp(q_lat, lat_sb, sel_t, aux, trips, ids_t, mid_t, n_sb, row_tp=1):
    """`dsa_prefill_attn_union_t(pipe=1)` (issue #126: the cross-tile prefetch) as its own entry."""
    return _prefill(q_lat, lat_sb, sel_t, aux, trips, None, n_sb, row_tp, lse=False, ids_t=ids_t, mid_t=mid_t,
                    pipe=1)


def dsa_prefill_attn_union_tp_lse(q_lat, lat_sb, sel_t, aux, trips, ids_t, mid_t, n_sb, row_tp=1):
    """`dsa_prefill_attn_union_t_lse(pipe=1)` as its own entry."""
    return _prefill(q_lat, lat_sb, sel_t, aux, trips, None, n_sb, row_tp, lse=True, ids_t=ids_t, mid_t=mid_t,
                    pipe=1)


def dsa_prefill_attn_arena_lse(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp=1):
    """AgentX stage 3a (impl rev s3a.1, the segmented CP prefill: one context segment per call): the same attention
    over the superblocks given, plus each (row, head)'s softmax statistics -> (o_lat [T, Hl, 512] bf16 normalised over
    the segment's keys, stats [T, 2, Hl] fp32: (running max, running sum) at the loop's end). A row with no kept key in
    the segment has max -1e30 (its lse ~ -1e30: weight 0 in the combine)."""
    return _prefill(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp, lse=True)


def _prefill(q_lat, lat_sb, sel, aux, trips, sb0, n_sb, row_tp, lse, ids_t=None, mid_t=None, pipe=0):
    T, Hl, Rq = q_lat.shape
    NSBA, W = lat_sb.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Rq == R and W == SB * R, f"dsa_prefill_attn_arena needs q_lat [T, Hl, {R}] and lat_sb [N, {SB * R}]: "
                                          f"{tuple(q_lat.shape)}, {tuple(lat_sb.shape)}")
    selt = mid_t is not None  # the row-packed transposed mask, gathered per tile
    W_SEL = SB_POOLS // 8 if selt else sel.shape[1]
    packed = W_SEL == SB_POOLS // 8
    union = ids_t is not None
    pipe = bool(pipe)
    kernel_assert(not pipe or selt, "pipe=1 needs the row-packed union form (dsa_prefill_attn_union_t[_lse])")
    kernel_assert(not selt or (union and sel.shape[1] == PMAX // 8 and tuple(mid_t.shape) == tuple(ids_t.shape)),
                  f"sel_t [R, {PMAX // 8}], mid_t as ids_t: {tuple(sel.shape)}")
    kernel_assert(T % PMAX == 0 and (selt or sel.shape[0] == T * n_sb) and W_SEL in (SB_POOLS, SB_POOLS // 8)
                  and tuple(aux.shape) == (T, 4),
                  f"dsa_prefill_attn_arena: T % {PMAX} == 0, sel [T * n_sb, {SB_POOLS} or {SB_POOLS // 8}], aux "
                  f"[T, 4]: T={T}, sel {tuple(sel.shape)}, aux {tuple(aux.shape)}, n_sb={n_sb}")
    nblk = T // PMAX
    kernel_assert(row_tp >= 1 and nblk % row_tp == 0, f"row_tp {row_tp} must divide the {nblk} row blocks")
    kernel_assert(tuple(trips.shape) == (nblk, 1) and (union or tuple(sb0.shape) == (1, 1)),
                  f"trips [{nblk}, 1], sb0 [1, 1]: {tuple(trips.shape)}")
    if union:
        kernel_assert(tuple(ids_t.shape) == (nblk * n_sb, SB_POOLS),
                      f"ids_t [{nblk * n_sb}, {SB_POOLS}]: {tuple(ids_t.shape)}")
        lat_rows = lat_sb.reshape((NSBA * SB_POOLS, 4 * R))  # the arena as pool rows (4 KiB: 4 tokens)
    f32, bf16, i32 = nl.float32, q_lat.dtype, nl.int32
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    HR = Hl * R

    o_lat = nl.ndarray((T, Hl, R), dtype=bf16, buffer=nl.shared_hbm)
    stats = nl.ndarray((T, 2, Hl), dtype=f32, buffer=nl.shared_hbm) if lse else None

    # ---- constants
    jli = nl.ndarray((PMAX, SB_POOLS), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=jli, pattern=[[1, SB_POOLS]], offset=0, channel_multiplier=0)
    jl = nl.ndarray((PMAX, SB_POOLS), dtype=f32, buffer=nl.sbuf)  # pool index within the superblock
    nisa.tensor_copy(dst=jl, src=jli, engine=vec)
    ii = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ii, pattern=[[1, 4]], offset=0, channel_multiplier=0)
    i4 = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # token-in-pool index
    nisa.tensor_copy(dst=i4, src=ii, engine=vec)
    if not union:
        sb0_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sb0_sb, src=sb0)

    mine = split_blocks_even(nblk, nprog)
    for prog in range(nprog):
        if nprog > 1 and prog != pid:
            continue
        for blk in mine[prog]:
            q0 = blk * PMAX
            gblk = (blk % row_tp) * (nblk // row_tp) + blk // row_tp  # the block's rows in the mask (TP split order)
            m0 = gblk * PMAX
            # ---- the block's inputs and loop state (allocated before its loop)
            q_sb = nl.ndarray((PMAX, HR), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_sb, src=q_lat.ap(pattern=[[HR, PMAX], [1, HR]], offset=q0 * HR),
                          engine=nisa.engine.sync, dge_mode=hw)
            a_sb = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=a_sb, src=aux.ap(pattern=[[4, PMAX], [1, 4]], offset=q0 * 4),
                          engine=nisa.engine.scalar, dge_mode=hw)
            qT = nl.ndarray((PMAX, Hl * NCH, PMAX), dtype=bf16, buffer=nl.sbuf)  # [d, (h, c), row]
            for g0 in range(0, Hl * NCH, TR_BANK):
                n = min(TR_BANK, Hl * NCH - g0)
                pq = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)  # the prologue's own PSUM tile
                for k in range(n):
                    hc = g0 + k
                    nisa.nc_transpose(dst=pq[:, k * PMAX:(k + 1) * PMAX], data=q_sb[:, hc * PMAX:(hc + 1) * PMAX],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=qT[:, g0:g0 + n, :].reshape((PMAX, n * PMAX)), src=pq[:, 0:n * PMAX],
                                 engine=vec if (g0 // TR_BANK) % 2 == 0 else act)
            acc = nl.ndarray((PMAX, Hl, R), dtype=f32, buffer=nl.sbuf)  # unnormalised output
            nisa.memset(dst=acc, value=0.0)
            m_run = nl.ndarray((PMAX, Hl), dtype=f32, buffer=nl.sbuf)  # running max
            nisa.memset(dst=m_run, value=NEG)
            l_run = nl.ndarray((PMAX, Hl), dtype=f32, buffer=nl.sbuf)  # running sum
            nisa.memset(dst=l_run, value=0.0)
            nvr = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # nvis - 512 * iteration: the open pool, relative
            nisa.tensor_copy(dst=nvr, src=a_sb[:, 0:1], engine=vec)
            sbc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # arena superblock (union: the tile row of ids_t)
            if union:
                nisa.memset(dst=sbc, value=gblk * n_sb)
            else:
                nisa.tensor_copy(dst=sbc, src=sb0_sb)
            sc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # the mask row offset of the iteration
            nisa.memset(dst=sc, value=0)
            tr_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tr_sb, src=trips.ap(pattern=[[1, 1], [1, 1]], offset=blk))
            n_reg = nisa.register_alloc()
            nisa.register_load(dst=n_reg, src=tr_sb)
            if union:  # gathered pool rows [slot % 128, slot // 128, (token, r)]: subtile j = 4 token + group
                l_sb = nl.ndarray((PMAX, 4, 4 * R), dtype=bf16, buffer=nl.sbuf)
                # pipe: the gathers' target (the next tile's keys); l_sb is then the current tile's working copy
                l_pf = nl.ndarray((PMAX, 4, 4 * R), dtype=bf16, buffer=nl.sbuf) if pipe else l_sb
                idx_sb = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
                vi = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(4)]
            else:
                l_sb = nl.ndarray((PMAX, NSUB, R), dtype=bf16, buffer=nl.sbuf)  # keys [key % 128, key // 128, r]
                l_pf = l_sb
                idx_sb = vi = None
            if selt:  # [slot % 128, group, value]: the slots' row bits as gathered, unpacked to [slot, group, row]
                midx_sb = nl.ndarray((PMAX, 4), dtype=i32, buffer=nl.sbuf)
                mvi = [nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf) for _ in range(4)]
                mrd = nl.ndarray((PMAX, 4, PMAX // 8), dtype=sel.dtype, buffer=nl.sbuf)
                bitT = nl.ndarray((PMAX, 4, PMAX), dtype=bf16, buffer=nl.sbuf)
            else:
                midx_sb = mvi = mrd = bitT = None
            lT_sb = nl.ndarray((PMAX, NCH, SB), dtype=bf16, buffer=nl.sbuf)  # keys^T [r % 128, r // 128, key]
            s_rd = None if selt else nl.ndarray((PMAX, W_SEL), dtype=sel.dtype, buffer=nl.sbuf)
            if selt or packed:  # unpacked here: s_sb[p, 8 m + j] = (value m >> j) & 1
                s_int = nl.ndarray((PMAX, W_SEL), dtype=i32, buffer=nl.sbuf)
                s_bit = nl.ndarray((PMAX, W_SEL), dtype=i32, buffer=nl.sbuf)
                s_sb = nl.ndarray((PMAX, SB_POOLS), dtype=f32, buffer=nl.sbuf)
            else:
                s_int = s_bit = None
                s_sb = s_rd
            opc = nl.ndarray((PMAX, SB_POOLS), dtype=f32, buffer=nl.sbuf)
            code = nl.ndarray((PMAX, SB_POOLS), dtype=f32, buffer=nl.sbuf)
            keep = nl.ndarray((PMAX, 4, SB_POOLS) if union else (PMAX, SB_POOLS, 4), dtype=bf16, buffer=nl.sbuf)
            b_sb = nl.ndarray((PMAX, SB), dtype=bf16, buffer=nl.sbuf)  # 0 kept / -1e30 dropped
            S_ = [[nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.sbuf) for _ in range(SB_TILES)]
                  for _ in range(HEAD_BUFS)]
            mx_ = [nl.ndarray((PMAX, SB_TILES + 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            negm_ = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            P_sb_ = [nl.ndarray((PMAX, SB), dtype=bf16, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            rs_ = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            corr_ = [nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]
            PT_ = [nl.ndarray((PMAX, NSUB, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(HEAD_BUFS)]

            def transpose_keys(c, src, lT_sb=lT_sb):
                """lT[r, key] = keys[key, r] for latent chunk c (bit-exact TensorE transposes), keys in src's layout."""
                for j0 in range(0, NSUB, TR_BANK):
                    pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(TR_BANK):
                        j = j0 + k
                        kj = src[:, j % 4, (j // 4) * R:(j // 4 + 1) * R] if union else src[:, j, :]
                        nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX], data=kj[:, c * PMAX:(c + 1) * PMAX],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=lT_sb[:, c, j0 * PMAX:(j0 + TR_BANK) * PMAX], src=pt,
                                     engine=vec if (c * 2 + j0 // TR_BANK) % 2 == 0 else act)

            last = gblk * n_sb + n_sb - 1  # pipe: the block's last tile row (the prefetch counter's ceiling)

            def gather(idx_sb=idx_sb, vi=vi, midx_sb=midx_sb, mvi=mvi, mrd=mrd, l_pf=l_pf, sbc=sbc, last=last):
                """The tile's slot ids at row counter sbc (one HWDGE row read), 4 software-DGE gathers of 128 pool rows
                into l_pf and (selt) the slots' mask rows into mrd (the same gather form); pipe: then sbc + 1, at
                most the block's last tile row."""
                nisa.dma_copy(dst=idx_sb, src=ids_t.ap(pattern=[[4, PMAX], [1, 4]], offset=0, scalar_offset=sbc,
                                                       indirect_dim=0),
                              dge_mode=hw, engine=nisa.engine.sync)
                for g in range(4):
                    nisa.tensor_copy(dst=vi[g], src=idx_sb[:, g:g + 1], engine=vec)
                    nisa.dma_copy(dst=l_pf[:, g, :], src=lat_rows.ap(pattern=[[4 * R, PMAX], [1, 4 * R]], offset=0,
                                                                     vector_offset=vi[g], indirect_dim=0))
                if selt:  # the slots' mask rows (same gather form as the keys), bit j of value m -> row 8 m + j
                    nisa.dma_copy(dst=midx_sb, src=mid_t.ap(pattern=[[4, PMAX], [1, 4]], offset=0, scalar_offset=sbc,
                                                            indirect_dim=0),
                                  dge_mode=hw, engine=nisa.engine.scalar)
                    for g in range(4):
                        nisa.tensor_copy(dst=mvi[g], src=midx_sb[:, g:g + 1], engine=vec)
                        nisa.dma_copy(dst=mrd[:, g, :], src=sel.ap(pattern=[[PMAX // 8, PMAX], [1, PMAX // 8]],
                                                                   offset=0, vector_offset=mvi[g], indirect_dim=0))
                if pipe:
                    nisa.tensor_scalar(dst=sbc, data=sbc, op0=nl.add, operand0=1, op1=nl.minimum, operand1=last)

            if pipe:  # the block's first tile, before its loop
                gather()

            def body(_, q0=q0, m0=m0, l_sb=l_sb, l_pf=l_pf, lT_sb=lT_sb, s_sb=s_sb, s_rd=s_rd, s_int=s_int,
                     s_bit=s_bit, opc=opc, code=code, keep=keep, b_sb=b_sb, S_=S_,
                     mx_=mx_, negm_=negm_, P_sb_=P_sb_, rs_=rs_, corr_=corr_, PT_=PT_,
                     acc=acc, m_run=m_run, l_run=l_run,
                     nvr=nvr, sbc=sbc, sc=sc, qT=qT, mrd=mrd, bitT=bitT, gather=gather, transpose_keys=transpose_keys):
                # ---- the superblock's keys (arena, counter sbc) and the rows' pool mask (counter sc)
                if union and not pipe:  # the tile's slot ids, then 4 gathers of 128 pool rows (software DGE)
                    gather()
                elif not union:
                    nisa.dma_copy(dst=l_sb, src=lat_sb.ap(pattern=[[R, PMAX], [PMAX * R, NSUB], [1, R]], offset=0,
                                                          scalar_offset=sbc, indirect_dim=0),
                                  dge_mode=hw, engine=nisa.engine.sync)
                if selt:  # this tile's mask rows (gathered above or, pipe, in the previous iteration)
                    nisa.tensor_copy(dst=s_int, src=mrd.reshape((PMAX, W_SEL)), engine=vec)
                if pipe:  # this tile's keys to the working buffer while the transposes read l_pf, then the next tile's
                    #   gathers into l_pf / mrd: they wait only for those reads and run behind the head loop
                    nisa.dma_copy(dst=l_sb, src=l_pf, engine=nisa.engine.sync, dge_mode=hw)
                    for c in range(NCH):
                        transpose_keys(c, l_pf)
                    gather()
                if selt:
                    bv = bitT.reshape((PMAX, W_SEL, 8))
                    for j in range(8):
                        nisa.tensor_scalar(dst=s_bit, data=s_int, op0=nl.right_shift, operand0=j, op1=nl.bitwise_and,
                                           operand1=1, engine=vec)
                        nisa.tensor_copy(dst=bv[:, :, j], src=s_bit, engine=vec)
                    pm = nl.ndarray((PMAX, 4 * PMAX), dtype=bf16, buffer=nl.psum)  # [row, slot]: slot = 128 g + p
                    for g in range(4):
                        nisa.nc_transpose(dst=pm[:, g * PMAX:(g + 1) * PMAX], data=bitT[:, g, :],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=s_sb, src=pm, engine=act)
                else:
                    nisa.dma_copy(dst=s_rd, src=sel.ap(pattern=[[n_sb * W_SEL, PMAX], [1, W_SEL]],
                                                       offset=m0 * n_sb * W_SEL, scalar_offset=sc, indirect_dim=0),
                                  dge_mode=hw, engine=nisa.engine.scalar)
                if packed and not selt:  # bit j of value m -> pool 8 m + j (integer ops on int32 tiles; values < 256: exact)
                    nisa.tensor_copy(dst=s_int, src=s_rd, engine=vec)
                    sv = s_sb.reshape((PMAX, W_SEL, 8))
                    for j in range(8):
                        nisa.tensor_scalar(dst=s_bit, data=s_int, op0=nl.right_shift, operand0=j, op1=nl.bitwise_and,
                                           operand1=1, engine=vec)
                        nisa.tensor_copy(dst=sv[:, :, j], src=s_bit, engine=vec)
                if not pipe:
                    nisa.tensor_scalar(dst=sbc, data=sbc, op0=nl.add, operand0=1)
                nisa.tensor_scalar(dst=sc, data=sc, op0=nl.add, operand0=1)

                def lkey(j):
                    return l_sb[:, j % 4, (j // 4) * R:(j // 4 + 1) * R] if union else l_sb[:, j, :]

                # ---- keys^T by bit-exact TensorE transposes: lT[r, key] = l[key, r] (pipe: above)
                if not pipe:
                    for c in range(NCH):
                        transpose_keys(c, l_sb)
                # ---- the token bias of the superblock (dsa_prefill_attn_pooled's construction, pool index relative)
                nisa.tensor_scalar(dst=opc, data=jl, op0=nl.equal, operand0=nvr[:, 0:1], op1=nl.multiply,
                                   operand1=a_sb[:, 1:2], engine=vec)
                nisa.scalar_tensor_tensor(dst=code, data=s_sb, op0=nl.multiply, operand0=4.0, op1=nl.add,
                                          operand1=opc)
                if union:  # columns (token, slot)
                    nisa.tensor_tensor(dst=keep, data1=code.expand_dim(1).broadcast(1, 4),
                                       data2=i4.expand_dim(2).broadcast(2, SB_POOLS), op=nl.greater, engine=vec)
                else:
                    nisa.tensor_tensor(dst=keep, data1=code.expand_dim(2).broadcast(2, 4),
                                       data2=i4.expand_dim(1).broadcast(1, SB_POOLS), op=nl.greater, engine=vec)
                nisa.activation(dst=b_sb, op=nl.copy, data=keep.reshape((PMAX, SB)), bias=-1.0e30, scale=1.0e30)
                nisa.tensor_scalar(dst=nvr, data=nvr, op0=nl.subtract, operand0=float(SB_POOLS), engine=vec)
                def logits_mm(h):
                    """q . lat for the head: one PSUM bank per 512-key tile (all four live until `logits_evac`)."""
                    ps = []
                    for i in range(SB_TILES):
                        s_ps = nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.psum)
                        for c in range(NCH):
                            nisa.nc_matmul(dst=s_ps, stationary=qT[:, h * NCH + c, :],
                                           moving=lT_sb[:, c, i * KT:(i + 1) * KT], accumulate=bool(c > 0))
                        ps.append(s_ps)
                    return ps

                def logits_evac(h, ps):
                    """S = logits + bias (fp32) and the tile maxima."""
                    S, mx = S_[h % HEAD_BUFS], mx_[h % HEAD_BUFS]
                    for i in range(SB_TILES):
                        nisa.tensor_tensor(dst=S[i], data1=ps[i], data2=b_sb[:, i * KT:(i + 1) * KT], op=nl.add,
                                           engine=vec)
                        nisa.tensor_reduce(dst=mx[:, i:i + 1], op=nl.maximum, data=S[i], axis=1)

                def softmax_pv(h, between=None):
                    S, mx, negm, P_sb, rs, corr, PT = (S_[h % HEAD_BUFS], mx_[h % HEAD_BUFS], negm_[h % HEAD_BUFS],
                                                       P_sb_[h % HEAD_BUFS], rs_[h % HEAD_BUFS], corr_[h % HEAD_BUFS],
                                                       PT_[h % HEAD_BUFS])
                    nisa.tensor_copy(dst=mx[:, SB_TILES:SB_TILES + 1], src=m_run[:, h:h + 1], engine=vec)
                    nisa.tensor_reduce(dst=negm, op=nl.maximum, data=mx, axis=1, negate=True)
                    # ---- P = exp(S - m_new) bf16 with the fused row sum; corr = exp(m_old - m_new)
                    for i in range(SB_TILES):
                        nisa.activation(dst=P_sb[:, i * KT:(i + 1) * KT], op=nl.exp, data=S[i], bias=negm,
                                        reduce_op=nl.add,
                                        reduce_cmd=nisa.reduce_cmd.reset_reduce if i == 0 else nisa.reduce_cmd.reduce,
                                        reduce_res=rs if i == SB_TILES - 1 else None)
                    nisa.activation(dst=corr, op=nl.exp, data=m_run[:, h:h + 1], bias=negm)
                    nisa.scalar_tensor_tensor(dst=l_run[:, h:h + 1], data=l_run[:, h:h + 1], op0=nl.multiply,
                                              operand0=corr, op1=nl.add, operand1=rs)
                    nisa.tensor_scalar(dst=m_run[:, h:h + 1], data=negm, op0=nl.multiply, operand0=-1.0, engine=vec)
                    if between is not None:
                        between()
                    # ---- P^T [key, row] (bit-exact transposes)
                    for j0 in range(0, NSUB, TR_BANK):
                        pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                        for k in range(TR_BANK):
                            j = j0 + k
                            nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                              data=P_sb[:, j * PMAX:(j + 1) * PMAX], engine=nisa.engine.tensor)
                        nisa.tensor_copy(dst=PT[:, j0:j0 + TR_BANK, :].reshape((PMAX, TR_BANK * PMAX)), src=pt,
                                         engine=vec if (j0 // TR_BANK) % 2 == 0 else act)
                    # ---- PV: [row, r] += P^T . lat; acc = acc * corr + PV
                    o_ps = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.psum)
                    for j in range(NSUB):
                        nisa.nc_matmul(dst=o_ps, stationary=PT[:, j, :], moving=lkey(j), accumulate=j > 0)
                    nisa.scalar_tensor_tensor(dst=acc[:, h, :], data=acc[:, h, :], op0=nl.multiply, operand0=corr,
                                              op1=nl.add, operand1=o_ps)

                # software pipeline over the heads in program order (every engine runs its queue in order): head
                # h + 1's logits (TensorE) are issued before head h's softmax tail, and their PSUM evacuation (add,
                # maxima) after head h's exp so the vector queue does not wait on the matmuls
                logits_evac(0, logits_mm(0))
                for h in range(Hl):
                    if h + 1 < Hl:
                        ps_n = logits_mm(h + 1)

                        def between(h=h, ps_n=ps_n):
                            logits_evac(h + 1, ps_n)
                    else:
                        between = None
                    softmax_pv(h, between)

            nl.fori_loop(0, n_reg, body)

            # ---- normalise (fp32) and store the block
            rl = nl.ndarray((PMAX, Hl), dtype=f32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rl, data=l_run)
            o_sb = nl.ndarray((PMAX, Hl, R), dtype=bf16, buffer=nl.sbuf)
            for h in range(Hl):
                if h % 2 == 0:
                    nisa.tensor_scalar(dst=o_sb[:, h, :], data=acc[:, h, :], op0=nl.multiply,
                                       operand0=rl[:, h:h + 1], engine=vec)
                else:
                    nisa.activation(dst=o_sb[:, h, :], op=nl.copy, data=acc[:, h, :], scale=rl[:, h:h + 1])
            nisa.dma_copy(dst=o_lat.ap(pattern=[[HR, PMAX], [1, HR]], offset=q0 * HR),
                          src=o_sb.reshape((PMAX, HR)), engine=nisa.engine.sync, dge_mode=hw)
            if lse:  # (max, sum) of every (row, head) of the block
                nisa.dma_copy(dst=stats.ap(pattern=[[2 * Hl, PMAX], [1, Hl]], offset=q0 * 2 * Hl), src=m_run,
                              engine=nisa.engine.scalar, dge_mode=hw)
                nisa.dma_copy(dst=stats.ap(pattern=[[2 * Hl, PMAX], [1, Hl]], offset=q0 * 2 * Hl + Hl), src=l_run,
                              engine=nisa.engine.scalar, dge_mode=hw)
    if lse:
        return o_lat, stats
    return o_lat
