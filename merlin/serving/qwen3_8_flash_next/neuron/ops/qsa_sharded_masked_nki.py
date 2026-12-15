"""Sparse-regime QSA prefill back on one KV shard (ops/qsa_sharded.py): exact masked attention over own tokens.

`qsa_masked_attn(qT, kT, vt, gb, prel, ntile)` computes, for each of the KV head's 12 query heads, the fp32 partial
softmax statistics of one 128-row tile of a prefill chunk over ALL of the rank's S = C / 4 own tokens, with every key
outside the selection masked: m (max), l (sum of exp(logit - m)) and the unnormalised o = sum exp(logit - m) v. The
caller (`ops/qsa_sharded.attention_masked_nki`) merges the 4 shards with the unchanged fp32 LSE merge (`_merge`). Plain
function: the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`); program p computes heads 6p .. 6p + 5.

kv_shards 2 (`qsa_masked_attn_s2`, the PD prefill engine at TP4): the same kernel with each S = C / 2 own tokens laid
out 32 per 64-token row (below, read 4 as `shards` in every position formula: 4 KB -> shards KB, 128 -> 32 shards).

Inputs (HBM):
    qT    [12, 256, T] bf16      q of the KV head's 12 heads, pre-scaled by 1/16 = 1/sqrt(256) (exact in bf16),
                                 head-major and transposed (head dim on the partitions of the QK stationary operand)
    kT    [NIT, 256, KB] bf16    the rank's own K in local token order, KB = 2,048 keys per tile, transposed per tile
    vt    [NIT, KB, 256] bf16    the rank's own V in local token order (a view of [S, 256])
    gb    [T, NIT, KB/4] bf16    group bias: 0 for a selected group of the rank's C/16 local groups (the row's open
                                 group on its owner included), BIG = 2^22 otherwise; a view of [T, C/16]
    prel  [T, 1] fp32            p - 32 * shard per row: the row's position relative to the shard's first own token
    ntile [T/128, 1] int32       optional: key tiles to visit per 128-row tile (1 .. NIT); tile i holds own
                                 positions >= 4 * KB * i + 32 * shard, so the tiles past the row tile's last position
                                 hold no visible key and the loop stops before them (None: all NIT tiles)
Outputs (shared HBM, fp32): o [T, 12, 256], m [T, 12], l [T, 12].

Visibility of own token j of tile i (local index lt = i * KB + j, global position i * 4 * KB + 32 * shard + pat[j],
pat[j] = (j // 32) * 128 + j % 32): pat[j] + gb[row, lt // 4] <= prel - 4 * KB * i (gb = BIG > any prel). Selected
groups are complete and visible, so the position test only cuts the open group to its causal tail.

Per 128-row tile, program p loops over the NIT key tiles in a hardware loop (`nl.fori_loop`, one loop body for any
S, so the instruction stream does not grow with C). Per key tile:
  - DMA the K / V tiles and the [128, KB/4] group-mask tile (runtime offsets from an SBUF counter, hardware DGE);
  - token mask [128, KB] (uint8 0 / 1) for all heads: pat + group bias (GpSimd, exact fp32), <= prel_i (Vector);
  - per head and 512-key chunk: s = qT.T @ kT (bf16 operands, fp32 PSUM over the 2 head-dim tiles), then one Vector
    instruction (`select_reduce`) writes the masked logits to SBUF (masked -> MASKED = -2^100) and their row max;
  - per row and head the tile max mt, m_new = max(m_run, mt), alpha = exp(m_run - m_new) (fp32);
  - per head: p = exp(s - m_new) on the Scalar Engine in fp32, l_tile = sum of that fp32 p (fused reduction), p
    rounded to bf16 on output; p^T per 128 keys on the Tensor Engine; o_tile = p @ v (bf16 operands, fp32 PSUM over
    the 16 key chunks); o_run = o_run * alpha + o_tile, l_run = l_run * alpha + l_tile (fp32).
m_run starts at NEG = ops/qsa._NEG (-1e30) > MASKED, so a masked key always has p = exp(MASKED - m) = exp(<= -2.7e29)
= 0 exactly: masked keys contribute exactly 0, and a row with nothing visible on the shard ends with m = NEG,
l = 0, o = 0 (zero merge weight), as `_partial` / `_partial_own` return.

Numerics: logits, max, sum and o are fp32 and p is rounded to bf16 before P.V, as the torch backs; the max is a
running max per KB-key tile (online softmax): p's bf16 rounding is relative to the running
max at its tile and the earlier tiles are rescaled by alpha in fp32.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128      # partitions: rows per tile, head-dim tile, keys per P.V chunk
KC = 512        # keys per QK matmul: one 2 KB fp32 PSUM bank
NEG = -1e30     # ops/qsa._NEG: m of a row with nothing visible on the shard
MASKED = -(2.0 ** 100)  # masked logit: below NEG, so exp(MASKED - m) = 0 for every running max m >= NEG
BIG = 2.0 ** 22          # group bias of an unselected group: pat + BIG > any prel (positions < 2^19)


def qsa_masked_attn(qT, kT, vt, gb, prel, ntile=None):
    """kv_shards 4 (profile X, AGENTX_2CHIP): `_masked_attn` with own token j of key tile i at global position
    i * 4 KB + 32 * shard + (j // 32) * 128 + j % 32. Body revision 2 (the NKI NEFF cache keys this function's
    source, not `_masked_attn`'s: bump the revision in both entry points when the body changes)."""
    return _masked_attn(qT, kT, vt, gb, prel, ntile, 4)


def qsa_masked_attn_s2(qT, kT, vt, gb, prel, ntile=None):
    """kv_shards 2 (PD_PREFILL_4C, attention TP4): `_masked_attn` with own token j of key tile i at global position
    i * 2 KB + 32 * shard + (j // 32) * 64 + j % 32. Body revision 2 (see `qsa_masked_attn`)."""
    return _masked_attn(qT, kT, vt, gb, prel, ntile, 2)


def _masked_attn(qT, kT, vt, gb, prel, ntile, shards):
    """Per 128-row tile and key tile: the token mask, then the heads software-pipelined: head h + 1's Q.K^T +
    select_reduce is emitted before head h's exp, transposes and P.V (the Tensor Engine does not idle through the
    statistics), and each head's running statistics follow its own select_reduce and exp. shards (static): the KV
    shard count, the token layout of a key tile (32 x shards positions per 32-token row, shards x KB per tile)."""
    H, D, T = qT.shape
    NIT, Dk, KB = kT.shape
    G = KB // 4
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(D == 2 * PMAX and Dk == D, f"head dim must be {2 * PMAX}, got {D} / {Dk}")
    kernel_assert(T % PMAX == 0, f"rows T must be a multiple of {PMAX}, got {T}")
    kernel_assert(KB % KC == 0 and KB % 32 == 0, f"key tile KB must be a multiple of {KC}, got {KB}")
    kernel_assert(H % nprog == 0, f"heads {H} must split over {nprog} programs")
    kernel_assert(tuple(vt.shape) == (NIT, KB, D), f"vt shape {tuple(vt.shape)} != {(NIT, KB, D)}")
    kernel_assert(tuple(gb.shape) == (T, NIT, G), f"gb shape {tuple(gb.shape)} != {(T, NIT, G)}")
    kernel_assert(tuple(prel.shape) == (T, 1), f"prel shape {tuple(prel.shape)} != {(T, 1)}")
    kernel_assert(ntile is None or tuple(ntile.shape) == (T // PMAX, 1),
                  f"ntile shape {None if ntile is None else tuple(ntile.shape)} != {(T // PMAX, 1)}")
    hpp = H // nprog
    ND = D // PMAX
    NKC = KB // KC
    NVC = KB // PMAX
    h0 = pid * hpp
    queues = (nisa.engine.sync, nisa.engine.scalar)
    bf16, fp8 = nl.bfloat16, nl.float8_e4m3
    kdt = fp8 if kT.dtype != bf16 else bf16
    vdt = fp8 if vt.dtype != bf16 else bf16
    kT_in = kT if kT.dtype in (bf16, fp8) else kT.view(fp8)  # e4m3fn bytes (<= 240) read as Trainium e4m3
    vt_in = vt if vt.dtype in (bf16, fp8) else vt.view(fp8)

    o = nl.ndarray((T, H, D), dtype=nl.float32, buffer=nl.shared_hbm)
    m = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    l = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

    # constant: position offset of own token j inside a key tile, pat[j] = (j // 32) * 32 shards + j % 32 (fp32, exact)
    pat = nl.ndarray((PMAX, KB), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=pat, pattern=[[32 * shards, KB // 32], [1, 32]], offset=0)

    for rt in range(T // PMAX):
        r0 = rt * PMAX
        # every buffer the loop touches is allocated per row tile: its lifetime is this tile's loop
        q_sb = nl.ndarray((PMAX, hpp, ND, PMAX), dtype=qT.dtype, buffer=nl.sbuf)
        k_sb = nl.ndarray((PMAX, ND, KB), dtype=kdt, buffer=nl.sbuf)
        v_sb = nl.ndarray((PMAX, NVC, D), dtype=vdt, buffer=nl.sbuf)
        g_sb = nl.ndarray((PMAX, G), dtype=gb.dtype, buffer=nl.sbuf)
        v_pos = nl.ndarray((PMAX, KB), dtype=nl.float32, buffer=nl.sbuf)
        mask = nl.ndarray((PMAX, KB), dtype=nl.uint8, buffer=nl.sbuf)
        s_sb = nl.ndarray((PMAX, hpp, KB), dtype=nl.float32, buffer=nl.sbuf)
        p_sb = [nl.ndarray((PMAX, KB), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(2)]
        pT_sb = [nl.ndarray((PMAX, 4, PMAX), dtype=qT.dtype, buffer=nl.sbuf) for _ in range(2)]
        o_run = nl.ndarray((PMAX, hpp, D), dtype=nl.float32, buffer=nl.sbuf)
        m_run = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        l_run = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        mt = nl.ndarray((PMAX, hpp, NKC), dtype=nl.float32, buffer=nl.sbuf)
        m_new = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        nm_new = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        dm = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        alpha = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        lt = nl.ndarray((PMAX, hpp), dtype=nl.float32, buffer=nl.sbuf)
        pr0 = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        pr = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        s_ps = [nl.ndarray((PMAX, KC), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
        t_ps = [nl.ndarray((PMAX, 4, PMAX), dtype=qT.dtype, buffer=nl.psum) for _ in range(2)]
        pv_ps = [nl.ndarray((PMAX, D), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
        # q_sb[d, h, dt, r] = qT[h0 + h, dt * 128 + d, r0 + r]
        nisa.dma_copy(dst=q_sb, src=qT.ap(pattern=[[T, PMAX], [D * T, hpp], [PMAX * T, ND], [1, PMAX]],
                                          offset=h0 * D * T + r0))
        nisa.dma_copy(dst=pr0, src=prel[r0:r0 + PMAX, 0:1])
        nisa.tensor_copy(dst=pr, src=pr0)
        nisa.memset(dst=m_run, value=NEG)
        nisa.memset(dst=l_run, value=0.0)
        nisa.memset(dst=o_run, value=0.0)
        nisa.memset(dst=cnt, value=0)

        def qk(h):
            """Head h: masked logits (fp32) and their per-chunk row max, then its running max and rescale factor."""
            for c in range(NKC):
                ps = s_ps[(h * NKC + c) % 2]
                for dt in range(ND):
                    nisa.nc_matmul(dst=ps, stationary=q_sb[:, h, dt, :], moving=k_sb[:, dt, c * KC:(c + 1) * KC],
                                   accumulate=dt > 0)
                nisa.select_reduce(dst=s_sb[:, h, c * KC:(c + 1) * KC], predicate=mask[:, c * KC:(c + 1) * KC],
                                   on_true=ps, on_false=MASKED, reduce_res=mt[:, h, c:c + 1],
                                   reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_op=nl.maximum)
            hs = slice(h, h + 1)
            nisa.tensor_reduce(dst=m_new[:, hs], op=nl.maximum, data=mt[:, h, :], axis=1)
            nisa.tensor_tensor(dst=m_new[:, hs], data1=m_new[:, hs], data2=m_run[:, hs], op=nl.maximum)
            nisa.tensor_tensor(dst=dm[:, hs], data1=m_run[:, hs], data2=m_new[:, hs], op=nl.subtract)
            nisa.activation(dst=alpha[:, hs], op=nl.exp, data=dm[:, hs])
            nisa.tensor_scalar(dst=nm_new[:, hs], data=m_new[:, hs], op0=nl.multiply, operand0=-1.0)
            nisa.tensor_copy(dst=m_run[:, hs], src=m_new[:, hs])

        def pv(h):
            """Head h: p = exp(s - m_new) (fp32, l_tile = sum of the fp32 p, p rounded to bf16 on output), l_run,
            p^T per 128 keys, o_tile = p @ v (fp32 PSUM over the 16 key chunks), o_run = o_run * alpha + o_tile."""
            hs = slice(h, h + 1)
            pb = p_sb[h % 2]
            nisa.activation(dst=pb, op=nl.exp, data=s_sb[:, h, :], bias=nm_new[:, hs], scale=1.0,
                            reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=lt[:, hs])
            nisa.tensor_tensor(dst=l_run[:, hs], data1=l_run[:, hs], data2=alpha[:, hs], op=nl.multiply)
            nisa.tensor_tensor(dst=l_run[:, hs], data1=l_run[:, hs], data2=lt[:, hs], op=nl.add)
            pvb = pv_ps[h % 2]
            for g4 in range(NVC // 4):
                tp = t_ps[g4 % 2]
                for j in range(4):
                    c = g4 * 4 + j
                    nisa.nc_transpose(dst=tp[:, j, :], data=pb[:, c * PMAX:(c + 1) * PMAX], engine=nisa.engine.tensor)
                pt = pT_sb[g4 % 2]
                nisa.tensor_copy(dst=pt, src=tp, engine=nisa.engine.scalar if g4 % 2 else nisa.engine.vector)
                for j in range(4):
                    c = g4 * 4 + j
                    nisa.nc_matmul(dst=pvb, stationary=pt[:, j, :], moving=v_sb[:, c, :], accumulate=c > 0)
            nisa.scalar_tensor_tensor(dst=o_run[:, h, :], data=o_run[:, h, :], op0=nl.multiply,
                                      operand0=alpha[:, hs], op1=nl.add, operand1=pvb)

        def body(_):
            nisa.dma_copy(dst=k_sb, src=kT_in.ap(pattern=[[KB, PMAX], [PMAX * KB, ND], [1, KB]], offset=0,
                                                 scalar_offset=cnt, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[0])
            nisa.dma_copy(dst=v_sb, src=vt_in.ap(pattern=[[D, PMAX], [PMAX * D, NVC], [1, D]], offset=0,
                                                 scalar_offset=cnt, indirect_dim=0),
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[1])
            nisa.dma_copy(dst=g_sb, src=gb.ap(pattern=[[NIT * G, PMAX], [1, G]], offset=r0 * NIT * G,
                                              scalar_offset=cnt, indirect_dim=1),
                          dge_mode=nisa.dge_mode.hwdge, engine=queues[0])
            # token mask, shared by the heads: pat + group bias (broadcast over the group's 4 tokens) <= prel_i
            nisa.tensor_tensor(dst=v_pos.ap(pattern=[[KB, PMAX], [4, G], [1, 4]]),
                               data1=pat.ap(pattern=[[KB, PMAX], [4, G], [1, 4]]),
                               data2=g_sb.ap(pattern=[[G, PMAX], [1, G], [0, 4]]),
                               op=nl.add, engine=nisa.engine.gpsimd)
            nisa.tensor_scalar(dst=mask, data=v_pos, op0=nl.less_equal, operand0=pr, engine=nisa.engine.vector)
            qk(0)
            for h in range(hpp):  # head h + 1's Q.K^T is queued before head h's exp / transposes / P.V
                if h + 1 < hpp:
                    qk(h + 1)
                pv(h)
            nisa.tensor_scalar(dst=pr, data=pr, op0=nl.subtract, operand0=float(shards * KB))
            nisa.tensor_scalar(dst=cnt, data=cnt, op0=nl.add, operand0=1)

        if ntile is None:
            nl.fori_loop(0, NIT, body)
        else:  # runtime trip count: the key tiles holding any key visible to this row tile
            nt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=nt, src=ntile[rt:rt + 1, 0:1])
            trips = nisa.register_alloc()
            nisa.register_load(trips, nt)
            nl.fori_loop(0, trips, body)
        nisa.dma_copy(dst=o.ap(pattern=[[H * D, PMAX], [D, hpp], [1, D]], offset=r0 * H * D + h0 * D), src=o_run)
        nisa.dma_copy(dst=m.ap(pattern=[[H, PMAX], [1, hpp]], offset=r0 * H + h0), src=m_run)
        nisa.dma_copy(dst=l.ap(pattern=[[H, PMAX], [1, hpp]], offset=r0 * H + h0), src=l_run)
    return o, m, l
