"""DSA prefill attention (plan 6): the absorbed-MLA attention of a prefill chunk over the context bucket, with the
indexer's token selection as an additive mask, as one flash-style NKI kernel (`dsa.dsa_forward` at T > 1, attn
"nki_prefill"; see dsa.md "NKI prefill attention (plan 6)"). Plain function: the caller applies `nki.jit` and launches
it on the LNC2 grid (`[2]`).

`dsa_prefill_attn(q_lat, latT, lat, bias, start_max, vec_bias=0)` -> o_lat [T, Hl, 512] bf16, for every row t and
head h

    o_lat[t, h] = sum_s softmax_s(q_lat[t, h] . lat[s] + bias[t, s]) * lat[s]      s in [0, C), fp32 statistics

which is `dsa.mla_attention`'s math with the token mask as bias (0 kept / -1e30 dropped); q_lat already carries the
1/16 scale (`einsum(q, W_uk) * SCALE`, as the dense path).

Inputs (HBM; prepared by `dsa.prefill_kernel_args`):
    q_lat  [T, Hl, 512] bf16    T a multiple of 128
    latT   [512, C] bf16        the slot's latent context transposed (C a multiple of 512)
    lat    [C, 512] bf16        the slot's latent context (`read_ctx`)
    bias   [T, C] bf16          0 (token kept) / -1e30 (token dropped): `dsa.token_mask` of the exact selection
    vec_bias   static int       0: the bias enters PSUM by an identity matmul (TensorE); 1: VectorE adds it while
                                moving the logits to SBUF (one fewer matmul per key tile, one more VectorE pass)
    start_max  static int       an upper bound of the chunk's start: row t never keeps a key s > start_max + t, so a
                                128-row block skips every 512-key tile above start_max + its last row (the caller
                                passes C - T when start + T <= C is guaranteed, else C - 1: no skipping)

Work split: the T / 128 row blocks are dealt to the programs greedily by their key-tile count (balanced causal work);
both programs run the same kind of static program on their own blocks.

Per row block (128 rows, its NK = ceil(min(C, start_max + q1) / 512) key tiles):
  q^T       one DMA of the block's [128, Hl * 512] rows; Hl * 4 bit-exact TensorE transposes -> qT [128 d, Hl, 4, 128]
  bias      one DMA of the block's [128, NK * 512] bias rows (shared by the Hl heads)
  per key superblock of up to SB_TILES 512-key tiles (latT / lat of the superblock: one DMA each, shared by the heads)
    per head (online softmax: running max m, sum l, unnormalised output acc in fp32 SBUF)
      logits  per tile into one fp32 PSUM bank: the bias by an identity matmul (exact; a tensor_copy into PSUM before
              an accumulating matmul is undefined on trn2), then 4 accumulating matmuls (stationary qT [128 d,
              128 rows], moving latT [128 d, 512 keys]) -> S = q_lat . lat + bias (fp32)
      max     per-tile row max (VectorE, from PSUM), m_new = max(m, tiles)
      exp     P = exp(S - m_new) as bf16 (ScalarE, from PSUM, fused row sum into the engine's accumulator)
      rescale corr = exp(m - m_new); l = l * corr + rowsum
      P^T     bit-exact TensorE transposes [128 rows, 128 keys] -> [128 keys, 128 rows] (PSUM -> SBUF copies)
      PV      accumulating matmuls (stationary P^T [128 keys, 128 rows], moving lat [128 keys, 512]) into one fp32
              PSUM bank; acc = acc * corr + PV (VectorE)
  out       o = acc * (1 / l) per head (fp32), one bf16 rounding; one DMA of the block's [128, Hl * 512] rows.
A dropped key's logit is -1e30 + q.lat == -1e30 in fp32: exp(-1e30 - m) == 0 once m is a real logit; a superblock
whose keys are all dropped for a row yields m = -1e30 and garbage P = 1 that the next real maximum cancels exactly
(corr = exp(-1e30 - m) == 0). Every valid row keeps at least one key, at or below its position.

DMA forms: static `dma_copy` only (no runtime offset, no dma_transpose, every partition step non-zero).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
R = 512  # latent width (KV_LORA)
NCH = R // PMAX  # latent chunks: the logits' contraction tiles
KT = 512  # keys per logits tile (one fp32 PSUM bank)
SB_TILES = 4  # key tiles per superblock (the online-softmax step; 4 PSUM banks of logits)
TR_BANK = 8  # bf16 [128, 128] transposes per PSUM bank
NEG = -1.0e30


def block_tiles(T, C, start_max):
    """Key tiles (of KT) of every 128-row block: ceil(min(C, start_max + q1) / KT)."""
    out = []
    for b in range(T // PMAX):
        nk = min(C, start_max + (b + 1) * PMAX)
        out.append(max(1, -(-nk // KT)))
    return out


def split_blocks(tiles, nprog):
    """Greedy static deal of the row blocks to the programs, heaviest first (ties to the lower block): a list of block
    lists, each in ascending block order."""
    loads = [0] * nprog
    owned = [[] for _ in range(nprog)]
    for b in sorted(range(len(tiles)), key=lambda i: (-tiles[i], i)):
        p = min(range(nprog), key=lambda k: (loads[k], k))
        loads[p] += tiles[b]
        owned[p].append(b)
    return [sorted(o) for o in owned]


def dsa_prefill_attn(q_lat, latT, lat, bias, start_max, vec_bias=0):
    return _prefill_attn(q_lat, latT, lat, bias, None, start_max, vec_bias)


def dsa_prefill_attn_pooled(q_lat, latT, lat, sel, aux, start_max, vec_bias=1):
    """`dsa_prefill_attn` from the pool selection instead of the token bias (plan 6, iteration 2): sel [T, C/4] bf16
    (0 / 1, `dsa.select_pools`), aux [T, 4] fp32 (`dsa.prefill_select_aux`: nvis, cnt, ...). Per row block the kernel
    builds the bias tile itself, bit for bit `dsa.token_bias` (pool code c = 4 sel + cnt [j == nvis], token i kept iff
    c > i, bias = (keep - 1) * 1e30 in bf16): no [T, C] mask / bias is built in torch or read from HBM."""
    return _prefill_attn(q_lat, latT, lat, sel, aux, start_max, vec_bias)


def _prefill_attn(q_lat, latT, lat, bias, aux, start_max, vec_bias):
    T, Hl, Rq = q_lat.shape
    Rt, C = latT.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Rq == R and Rt == R and tuple(lat.shape) == (C, R),
                  f"dsa_prefill_attn needs q_lat [T, Hl, {R}], latT [{R}, C], lat [C, {R}]: {tuple(q_lat.shape)}, "
                  f"{tuple(latT.shape)}, {tuple(lat.shape)}")
    pooled = aux is not None
    kernel_assert(T % PMAX == 0 and C % KT == 0 and tuple(bias.shape) == (T, C // 4 if pooled else C),
                  f"dsa_prefill_attn needs T % {PMAX} == 0, C % {KT} == 0, bias [T, C]: T={T}, C={C}, "
                  f"bias {tuple(bias.shape)}")
    kernel_assert(0 <= start_max < C, f"start_max must be in [0, C), got {start_max} (C={C})")
    f32, bf16 = nl.float32, q_lat.dtype
    vec, act = nisa.engine.vector, nisa.engine.scalar
    queues = (nisa.engine.sync, nisa.engine.scalar)
    hw = nisa.dge_mode.hwdge
    HR = Hl * R

    o_lat = nl.ndarray((T, Hl, R), dtype=bf16, buffer=nl.shared_hbm)
    one = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    eye = nl.ndarray((PMAX, PMAX), dtype=bf16, buffer=nl.sbuf)  # identity: the bias enters PSUM by a matmul
    nisa.affine_select(dst=eye, pattern=[[-1, PMAX]], channel_multiplier=1, on_true_tile=one, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    if pooled:
        P = C // 4
        ji = nl.ndarray((PMAX, P), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=ji, pattern=[[1, P]], offset=0, channel_multiplier=0)
        jf = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)  # pool index j
        nisa.tensor_copy(dst=jf, src=ji, engine=vec)
        ii = nl.ndarray((PMAX, 4), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=ii, pattern=[[1, 4]], offset=0, channel_multiplier=0)
        i4 = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)  # token-in-pool index i
        nisa.tensor_copy(dst=i4, src=ii, engine=vec)
    tiles = block_tiles(T, C, start_max)
    # the static program is the same on every program only in kind: program pid walks its own blocks
    mine = split_blocks(tiles, nprog)
    n_dma = 0

    for prog in range(nprog):
        if nprog > 1 and prog != pid:
            continue
        for blk in mine[prog]:
            q0 = blk * PMAX
            NK = tiles[blk]
            nk = NK * KT
            # ---- inputs of the block
            q_sb = nl.ndarray((PMAX, HR), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=q_sb, src=q_lat.ap(pattern=[[HR, PMAX], [1, HR]], offset=q0 * HR),
                          engine=queues[n_dma % 2], dge_mode=hw)
            n_dma += 1
            b_sb = nl.ndarray((PMAX, nk), dtype=bf16, buffer=nl.sbuf)
            if not pooled:
                nisa.dma_copy(dst=b_sb, src=bias.ap(pattern=[[C, PMAX], [1, nk]], offset=q0 * C),
                              engine=queues[n_dma % 2], dge_mode=hw)
                n_dma += 1
            else:  # the bias tile from the block's pool selection (`dsa_prefill_select`'s construction)
                npl = nk // 4
                s_sb = nl.ndarray((PMAX, npl), dtype=bf16, buffer=nl.sbuf)  # 0 / 1 (same dtype as HBM: HWDGE)
                nisa.dma_copy(dst=s_sb, src=bias.ap(pattern=[[C // 4, PMAX], [1, npl]], offset=q0 * (C // 4)),
                              engine=queues[n_dma % 2], dge_mode=hw)
                a_sb = nl.ndarray((PMAX, 4), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=a_sb, src=aux.ap(pattern=[[4, PMAX], [1, 4]], offset=q0 * 4),
                              engine=queues[(n_dma + 1) % 2], dge_mode=hw)
                n_dma += 2
                opc = nl.ndarray((PMAX, npl), dtype=f32, buffer=nl.sbuf)  # cnt where j == nvis (the open pool)
                nisa.tensor_scalar(dst=opc, data=jf[:, 0:npl], op0=nl.equal, operand0=a_sb[:, 0:1], op1=nl.multiply,
                                   operand1=a_sb[:, 1:2], engine=vec)
                code = nl.ndarray((PMAX, npl), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=code, data=s_sb, op0=nl.multiply, operand0=4.0, op1=nl.add,
                                          operand1=opc)
                keep = nl.ndarray((PMAX, npl, 4), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=keep, data1=code.expand_dim(2).broadcast(2, 4),
                                   data2=i4.expand_dim(1).broadcast(1, npl), op=nl.greater, engine=vec)
                nisa.activation(dst=b_sb, op=nl.copy, data=keep.reshape((PMAX, nk)), bias=-1.0e30, scale=1.0e30)
            qT = nl.ndarray((PMAX, Hl * NCH, PMAX), dtype=bf16, buffer=nl.sbuf)  # [d, (h, c), row]
            for g0 in range(0, Hl * NCH, TR_BANK):
                n = min(TR_BANK, Hl * NCH - g0)
                pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                for k in range(n):
                    hc = g0 + k
                    nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                      data=q_sb[:, hc * PMAX:(hc + 1) * PMAX], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=qT[:, g0:g0 + n, :].reshape((PMAX, n * PMAX)), src=pt[:, 0:n * PMAX],
                                 engine=vec if (g0 // TR_BANK) % 2 == 0 else act)

            acc = nl.ndarray((PMAX, Hl, R), dtype=f32, buffer=nl.sbuf)  # unnormalised output
            m_run = nl.ndarray((PMAX, Hl), dtype=f32, buffer=nl.sbuf)  # running max
            l_run = nl.ndarray((PMAX, Hl), dtype=f32, buffer=nl.sbuf)  # running sum

            n_sb = -(-NK // SB_TILES)
            for sb in range(n_sb):
                t0 = sb * SB_TILES
                nt = min(SB_TILES, NK - t0)
                k0 = t0 * KT
                nks = nt * KT
                nsub = nks // PMAX
                # ---- the superblock's keys: latT [d, c, key] and lat [key % 128, key // 128, r]
                lT_sb = nl.ndarray((PMAX, NCH, nks), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=lT_sb, src=latT.ap(pattern=[[C, PMAX], [PMAX * C, NCH], [1, nks]], offset=k0),
                              engine=queues[n_dma % 2], dge_mode=hw)
                n_dma += 1
                l_sb = nl.ndarray((PMAX, nsub, R), dtype=bf16, buffer=nl.sbuf)
                nisa.dma_copy(dst=l_sb, src=lat.ap(pattern=[[R, PMAX], [PMAX * R, nsub], [1, R]], offset=k0 * R),
                              engine=queues[n_dma % 2], dge_mode=hw)
                n_dma += 1

                for h in range(Hl):
                    # ---- logits S = bias + q . lat (fp32 PSUM, one bank per 512-key tile)
                    S = []
                    for i in range(nt):
                        s_ps = nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.psum)
                        if not vec_bias:
                            nisa.nc_matmul(dst=s_ps, stationary=eye, moving=b_sb[:, k0 + i * KT:k0 + (i + 1) * KT],
                                           accumulate=False)  # the bias, exactly (1.0 x bf16 into fp32 PSUM)
                        for c in range(NCH):
                            nisa.nc_matmul(dst=s_ps, stationary=qT[:, h * NCH + c, :],
                                           moving=lT_sb[:, c, i * KT:(i + 1) * KT],
                                           accumulate=bool(c > 0 or not vec_bias))
                        if vec_bias:  # VectorE: S = PSUM + bias into SBUF (fp32), the TensorE keeps 4 matmuls
                            s_sb = nl.ndarray((PMAX, KT), dtype=f32, buffer=nl.sbuf)
                            nisa.tensor_tensor(dst=s_sb, data1=s_ps, data2=b_sb[:, k0 + i * KT:k0 + (i + 1) * KT],
                                               op=nl.add, engine=vec)
                            s_ps = s_sb
                        S.append(s_ps)
                    # ---- row max over the superblock (and the running max)
                    mx = nl.ndarray((PMAX, SB_TILES + 1), dtype=f32, buffer=nl.sbuf)
                    for i in range(nt):
                        nisa.tensor_reduce(dst=mx[:, i:i + 1], op=nl.maximum, data=S[i], axis=1)
                    if sb > 0:
                        nisa.tensor_copy(dst=mx[:, nt:nt + 1], src=m_run[:, h:h + 1], engine=vec)
                    width = nt + (1 if sb > 0 else 0)
                    negm = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=negm, op=nl.maximum, data=mx[:, 0:width], axis=1, negate=True)
                    # ---- P = exp(S - m_new) bf16 with the fused row sum
                    P_sb = nl.ndarray((PMAX, nks), dtype=bf16, buffer=nl.sbuf)
                    rs = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                    for i in range(nt):
                        nisa.activation(dst=P_sb[:, i * KT:(i + 1) * KT], op=nl.exp, data=S[i], bias=negm,
                                        reduce_op=nl.add,
                                        reduce_cmd=nisa.reduce_cmd.reset_reduce if i == 0 else nisa.reduce_cmd.reduce,
                                        reduce_res=rs if i == nt - 1 else None)
                    corr = None
                    if sb == 0:
                        nisa.tensor_copy(dst=l_run[:, h:h + 1], src=rs, engine=vec)
                    else:
                        corr = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
                        nisa.activation(dst=corr, op=nl.exp, data=m_run[:, h:h + 1], bias=negm)
                        nisa.scalar_tensor_tensor(dst=l_run[:, h:h + 1], data=l_run[:, h:h + 1], op0=nl.multiply,
                                                  operand0=corr, op1=nl.add, operand1=rs)
                    nisa.tensor_scalar(dst=m_run[:, h:h + 1], data=negm, op0=nl.multiply, operand0=-1.0,
                                       engine=vec)
                    # ---- P^T [key, row] (bit-exact transposes)
                    PT = nl.ndarray((PMAX, nsub, PMAX), dtype=bf16, buffer=nl.sbuf)
                    for j0 in range(0, nsub, TR_BANK):
                        n = min(TR_BANK, nsub - j0)
                        pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                        for k in range(n):
                            j = j0 + k
                            nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                              data=P_sb[:, j * PMAX:(j + 1) * PMAX], engine=nisa.engine.tensor)
                        nisa.tensor_copy(dst=PT[:, j0:j0 + n, :].reshape((PMAX, n * PMAX)), src=pt[:, 0:n * PMAX],
                                         engine=vec if (j0 // TR_BANK) % 2 == 0 else act)
                    # ---- PV: [row, r] += P^T . lat
                    o_ps = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.psum)
                    for j in range(nsub):
                        nisa.nc_matmul(dst=o_ps, stationary=PT[:, j, :], moving=l_sb[:, j, :], accumulate=j > 0)
                    if sb == 0:
                        nisa.tensor_copy(dst=acc[:, h, :], src=o_ps, engine=vec)
                    else:
                        nisa.scalar_tensor_tensor(dst=acc[:, h, :], data=acc[:, h, :], op0=nl.multiply,
                                                  operand0=corr, op1=nl.add, operand1=o_ps)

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
                          src=o_sb.reshape((PMAX, HR)), engine=queues[n_dma % 2], dge_mode=hw)
            n_dma += 1
    return o_lat


# ----------------------------------------------------------------------------- the exact selection -> bias (plan 6)
TOPK = 512  # selected pools per row (`dsa.TOPK_POOLS`)
KPOOL = 4  # tokens per pool
INF = float("inf")
SEL_GROUP = 4  # 128-row blocks per radix chain (the per-pass [128, G] bookkeeping ops are shared by G blocks)


def _select_final(v, a, jf, ones, final, static_small):
    """The exact top-512 pool selection of a group of G 128-row blocks, in SBUF (`dsa_prefill_select`'s radix and tie
    code, shared with `dsa_prefill_front`): v [128, G, P] fp32 scores (pools 0..P-1 along the free axis), a [128, G, 4]
    fp32 aux (`dsa.prefill_select_aux`), jf / ones [128, >= P] fp32 constants (pool index, 1.0) -> final [128, G, P]
    fp32 0 / 1, bitwise `dsa.select_pools` of v (`static_small`: no row can see more than 512 pools -> the visible
    pools). P may be a prefix of the context's pools when every pool >= P is invisible to every row of the group."""
    f32, i32, bf16 = nl.float32, nl.int32, nl.bfloat16
    vec = nisa.engine.vector
    _, G, P = v.shape
    jG = jf[:, 0:P].expand_dim(1).broadcast(1, G)  # [128, G, P]
    vis = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=vis, data1=jG, data2=a[:, :, 0:1].broadcast(2, P), op=nl.less, engine=vec)
    if static_small:  # static: no row sees more than 512 pools
        nisa.tensor_copy(dst=final, src=vis, engine=vec)
    else:
        lim = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)  # +inf visible, -inf not
        nisa.tensor_scalar(dst=lim, data=vis, op0=nl.subtract, operand0=0.5, op1=nl.multiply, operand1=INF,
                           engine=vec)
        vals = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=vals, data=v, op0=nl.add, operand0=0.0, op1=nl.minimum, operand1=lim)
        # sign pass: L = 0 if count(vals >= 0) >= 512 (kth >= +0.0) else -1 (the image of key INT_MIN)
        cnt = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)
        for g in range(G):
            ge = nl.ndarray((PMAX, P), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(dst=ge, data=vals[:, g, :], op0=nl.greater_equal, operand0=0.0,
                                      reduce_op=nl.add, reduce_res=cnt[:, g:g + 1])
        L = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=L, data=cnt, op0=nl.greater_equal, operand0=float(TOPK), op1=nl.subtract,
                           operand1=1.0, engine=vec)
        for sh in range(30, -1, -1):
            thr = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=thr, data=L, op0=nl.bitwise_xor, operand0=1 << sh, engine=vec)
            thf = thr.view(f32)
            cnt = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)
            for g in range(G):
                ge = nl.ndarray((PMAX, P), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_scalar_reduce(dst=ge, data=vals[:, g, :], op0=nl.greater_equal,
                                          operand0=thf[:, g:g + 1], reduce_op=nl.add, reduce_res=cnt[:, g:g + 1])
            dig = nl.ndarray((PMAX, G), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dig, data=cnt, op0=nl.greater_equal, operand0=float(TOPK), engine=vec)
            nisa.tensor_scalar(dst=dig, data=dig, op0=nl.left_shift, operand0=sh, engine=vec)
            nisa.tensor_tensor(dst=L, data1=L, data2=dig, op=nl.bitwise_xor, engine=vec)
        kb = L.view(f32).expand_dim(2).broadcast(2, P)  # the exact 512-th largest visible value per row
        gt = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gt, data1=vals, data2=kb, op=nl.greater, engine=vec)
        eq = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=eq, data1=vals, data2=kb, op=nl.equal, engine=vec)
        gtc = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gtc, op=nl.add, data=gt, axis=2)
        need = nl.ndarray((PMAX, G), dtype=f32, buffer=nl.sbuf)  # 512 - #(vals > kth)
        nisa.tensor_scalar(dst=need, data=gtc, op0=nl.subtract, operand0=float(TOPK), reverse0=True, engine=vec)
        eqs = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)  # inclusive count of ties in pool order
        for g in range(G):  # one scan per block row: the count restarts at each row's first pool
            nisa.tensor_tensor_scan(dst=eqs[:, g, :], data0=ones[:, 0:P], data1=eq[:, g, :], initial=0.0,
                                    op0=nl.multiply, op1=nl.add)
        nisa.tensor_tensor(dst=eqs, data1=eqs, data2=need.expand_dim(2).broadcast(2, P), op=nl.less_equal,
                           engine=vec)
        sel = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sel, data1=eqs, data2=eq, op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=sel, data1=sel, data2=gt, op=nl.add, engine=vec)
        # rows with <= 512 visible pools keep every visible pool: final = max(sel, small * vis)
        nisa.tensor_tensor(dst=final, data1=vis, data2=a[:, :, 2:3].broadcast(2, P), op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=final, data1=final, data2=sel, op=nl.maximum, engine=vec)


def dsa_prefill_select(sc, aux, n_ctx, group=SEL_GROUP, pooled_out=0):
    """The prefill chunk's exact top-512 pool selection and its token bias, from the torch scores:

        bias[t, s] = 0 if `dsa.token_mask(dsa.select_pools(sc, pos), pos, C)[t, s]` else -1e30      (bf16, bitwise)

    sc   [T, P] fp32   `dsa.scores` of the chunk's rows (P = C / 4 pools of the context bucket)
    aux  [T, 4] fp32   per row: nvis = (pos + 1) // 4 (visible pools), cnt = (pos + 1) % 4 (the open pool's visible
                       tokens), small = (nvis <= 512), 0 (`dsa.prefill_select_aux`)
    n_ctx static int   C = 4 P
    -> bias [T, C] bf16

    Per group of `group` 128-row blocks (rows on partitions, pools along the free axis; blocks dealt round-robin to
    the programs; each radix pass's small [128, G] bookkeeping ops are shared by the group):
      vals = min(s + 0.0, +inf | -inf) (visible | not: -0.0 -> +0.0, `select_pools`' -inf mask);
      the 512-th largest visible value per row by radix select over the fp32 order key (sign pass, then 31 binary
      passes: candidate image L ^ (1 << sh) as int32 bits, count(vals >= candidate) over the row (fp32, exact), keep
      the bit iff count >= 512) -- `dsa._kth_radix(bits=1)` exactly; sel = vals > kth plus the lowest-index
      512 - #(vals > kth) entries equal to kth (inclusive scan of the ties) -- `dsa._topk_exact`; rows with <= 512
      visible pools keep every visible pool; tokens: the selected pools x 4 plus the open pool's first cnt tokens;
      bias = (keep - 1) * 1e30 in bf16.
    Integer hazard (as dsa_front_nki): the order-key image is built only with bitvec ops (xor, shift) on int32 tiles
    and `.view` bitcasts; counts stay below 2^24 in fp32.
    """
    T, P = sc.shape
    C = n_ctx
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(C == KPOOL * P and T % PMAX == 0 and tuple(aux.shape) == (T, 4),
                  f"dsa_prefill_select needs sc [T, C/4], aux [T, 4], T % {PMAX} == 0: sc {tuple(sc.shape)}, "
                  f"aux {tuple(aux.shape)}, C={C}")
    f32, i32, bf16 = nl.float32, nl.int32, nl.bfloat16
    vec = nisa.engine.vector
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    # pooled_out = 1 (iteration 2): return the pool selection [T, P] bf16 (0 / 1) for `dsa_prefill_attn_pooled`
    bias = nl.ndarray((T, P) if pooled_out else (T, C), dtype=bf16, buffer=nl.shared_hbm)

    ji = nl.ndarray((PMAX, P), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ji, pattern=[[1, P]], offset=0, channel_multiplier=0)
    jf = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)  # pool index j on every partition
    nisa.tensor_copy(dst=jf, src=ji, engine=vec)
    ii = nl.ndarray((PMAX, KPOOL), dtype=i32, buffer=nl.sbuf)
    nisa.iota(dst=ii, pattern=[[1, KPOOL]], offset=0, channel_multiplier=0)
    i4 = nl.ndarray((PMAX, KPOOL), dtype=f32, buffer=nl.sbuf)  # token-in-pool index i
    nisa.tensor_copy(dst=i4, src=ii, engine=vec)
    ones = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)  # the scan's multiplier (restart-free: one row per lane)
    nisa.memset(dst=ones, value=1.0)

    n_dma = 0
    mine = [blk for blk in range(T // PMAX) if blk % nprog == pid]
    for g0 in range(0, len(mine), group):
        blks = mine[g0:g0 + group]
        G = len(blks)
        v = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
        a = nl.ndarray((PMAX, G, 4), dtype=f32, buffer=nl.sbuf)
        for g, blk in enumerate(blks):
            t0 = blk * PMAX
            nisa.dma_copy(dst=v[:, g, :], src=sc.ap(pattern=[[P, PMAX], [1, P]], offset=t0 * P),
                          engine=queues[n_dma % 2], dge_mode=hw)
            nisa.dma_copy(dst=a[:, g, :], src=aux.ap(pattern=[[4, PMAX], [1, 4]], offset=t0 * 4),
                          engine=queues[(n_dma + 1) % 2], dge_mode=hw)
            n_dma += 2
        final = nl.ndarray((PMAX, G, P), dtype=f32, buffer=nl.sbuf)
        _select_final(v, a, jf, ones, final, P <= TOPK)
        if pooled_out:
            fb = nl.ndarray((PMAX, G, P), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=fb, src=final, engine=vec)
            for g, blk in enumerate(blks):
                nisa.dma_copy(dst=bias.ap(pattern=[[P, PMAX], [1, P]], offset=blk * PMAX * P), src=fb[:, g, :],
                              engine=queues[n_dma % 2], dge_mode=hw)
                n_dma += 1
            continue
        # ---- tokens: the selected pools x 4 | the open pool's first cnt tokens; bias = (keep - 1) * 1e30
        for g, blk in enumerate(blks):
            t0 = blk * PMAX
            # per pool code c = 4 sel + cnt [j == nvis] (the open pool is never visible: disjoint), token i kept iff
            # c > i: every token of a selected pool, the open pool's first cnt tokens
            opc = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=opc, data=jf, op0=nl.equal, operand0=a[:, g, 0:1], op1=nl.multiply,
                               operand1=a[:, g, 1:2], engine=vec)
            code = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=code, data=final[:, g, :], op0=nl.multiply, operand0=float(KPOOL),
                                      op1=nl.add, operand1=opc)
            keep = nl.ndarray((PMAX, P, KPOOL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=keep, data1=code.expand_dim(2).broadcast(2, KPOOL),
                               data2=i4.expand_dim(1).broadcast(1, P), op=nl.greater, engine=vec)
            b_sb = nl.ndarray((PMAX, C), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=b_sb, op=nl.copy, data=keep.reshape((PMAX, C)), bias=-1.0e30, scale=1.0e30)
            nisa.dma_copy(dst=bias.ap(pattern=[[C, PMAX], [1, C]], offset=t0 * C), src=b_sb,
                          engine=queues[n_dma % 2], dge_mode=hw)
            n_dma += 1
    return bias


# ----------------------------------------------------------------------------- the fused front (plan 14)
HEADS = 32  # indexer heads
IDX_D = 128  # indexer head dim
SC_SCALE = IDX_D ** -0.5  # torch `s * (IDX_DIM ** -0.5)`: the Python float, applied as an fp32 operand
ST = 512  # pools per score tile (one fp32 PSUM bank; the matmul's moving free size)
TR_F32 = 4  # fp32 [128, 128] transposes per PSUM bank
FRONT_GROUP = 2  # 128-row blocks per radix chain in the front (SEL_GROUP's role; the front also holds q / pk^T)
R_BUFS = 4  # rotating relu-output buffers of the scores
DG_BUFS = 4  # rotating diag(wf[:, h]) buffers
FRONT_ACC = "pe"  # the head-weighted sum: "pe" (TensorE: diag(wf[:, h]) x r_h accumulated over the heads in PSUM) |
#   "vec" (VectorE: s = r_h * wf[:, h] + s per head, torch's per-element op order)


def front_caps(T, P, start_max, slot_stride=1):
    """Per 128-row block of a chunk (rows q0..q1 = q0 + 127 at positions <= start_max + q1): (cap, small). Every row
    of the block sees at most nv = (start_max + q1 + 1) // 4 pools, so pools >= cap = min(P, nv rounded up to 128) are
    invisible to the whole block; small: nv <= 512 (every row keeps every visible pool: no scores needed).
    slot_stride (plan 17, the TP row split): the T rows are one rank's share of a chunk of T * slot_stride rows, local
    block b being chunk block b * slot_stride + r for this rank r; the bounds are those of the worst rank's block
    b * slot_stride + slot_stride - 1 (rank-invariant: one program for every rank; 1 = the whole chunk, unchanged)."""
    out = []
    for b in range(T // PMAX):
        g = b * slot_stride + slot_stride - 1
        nv = (start_max + (g + 1) * PMAX) // KPOOL
        out.append((min(P, -(-nv // PMAX) * PMAX), nv <= TOPK))
    return out


def front_split(T, P, start_max, nprog, debug=0, slot_stride=1):
    """The static deal of the row blocks to the programs (`split_blocks`), weighted by each block's score + radix width
    (blocks that skip scoring weigh 1)."""
    caps = front_caps(T, P, start_max, slot_stride)
    return split_blocks([1 if (sm and not debug) else (cap // PMAX) * 8 for cap, sm in caps], nprog)


def dsa_prefill_front(qf, wf, pkc, aux, n_ctx, start_max, debug=0, group=FRONT_GROUP, acc=FRONT_ACC, slot_stride=1,
                      u8=0):
    """The prefill chunk's indexer front (plan 14): scores, the exact top-512 pool selection, the pool mask, in one
    kernel; the [T, C/4] scores never reach HBM (unless debug).

    qf   [T * 32, 128] fp32   `dsa.score_operands(q_idx, wts, 0, T)[0]` of the chunk (row t, head h at t * 32 + h)
    wf   [T, 32] fp32         its head weights (`score_operands(...)[1]`)
    pkc  [P, 128] fp32        the context's pooled keys (P = C / 4 pools, a multiple of 128)
    aux  [T, 4] fp32          `dsa.prefill_select_aux(pos)` (nvis, cnt, nvis <= 512, 0)
    n_ctx      static int     C
    start_max  static int     an upper bound of the chunk's start (`dsa.prefill_start_max`, as the attention kernel)
    debug      static int     1: also return the scores [T, P] fp32 (every block scored; pools >= the block's cap 0)
    slot_stride static int    plan 17: the rows are one TP rank's interleaved share of a chunk (`front_caps`): each
                              local block gets the worst rank's bounds (extra pools are invisible to its rows: the mask
                              is bitwise the unsplit kernel's); 1 = the whole chunk
    u8         static int     plan 17: 1 writes the mask as uint8 0 / 1 (the TP all-gather payload), 0 bf16
    -> sel [T, P] bf16 (or uint8) 0 / 1 (`dsa_prefill_attn_pooled`'s input), (+ scores [T, P] fp32)

        s[t, j]   = sum_h wf[t, h] * relu((qf[t, h] . pkc[j]) * 128^-0.5)      fp32 (the head sum in order h = 0..31)
        sel[t, j] = `dsa.select_pools(s, pos)[t, j]` exactly (the radix + tie code of `dsa_prefill_select`)

    The scores are `dsa.scores`' up to fp32 rounding: acc "pe" (default) forms each product wf * r on the TensorE (fp32
    matmul with diag(wf[:, h]) as the stationary) and sums the heads in fp32 PSUM; acc "vec" is torch's per-element
    VectorE op order (r * w, then + s). The selection is exact on the kernel's own scores either way.

    Per 128-row block (rows on partitions, pools along the free axis; blocks dealt to the programs by `front_split`):
      cap       pools >= cap are invisible to every row of the block (`front_caps`): neither scored nor selected
                (written 0); blocks whose rows all see <= 512 pools write the visible pools and skip the scores.
      q^T       per 4 heads one DMA of the block's [128, 4 * 128] fp32 rows, 4 exact fp32 TensorE transposes
      scores    per head h and 512-pool tile: an fp32 matmul (stationary q_h^T [128 d, 128 rows], moving pk^T [128 d,
                512 pools], pk^T built once per program by exact fp32 transposes) into PSUM; ScalarE r = relu(x *
                128^-0.5) (PSUM -> SBUF); "pe": an fp32 matmul (stationary diag(wf[:, h]) built by ScalarE, moving r)
                accumulating the heads in one PSUM bank per tile, evicted by ScalarE after head 31.
      select    per group of `group` blocks: `_select_final` (VectorE) over the group's widest cap (blocks with a smaller
                cap hold 0 above it: invisible to them); VectorE converts the mask to bf16, the Sync queue stores it.
    Engines: TensorE + ScalarE score, VectorE selects. Group g + 1's scores are issued (program order) before group g's
    selection and stores, the scoring buffers rotate in SBUF allocated once and the score tiles are double-buffered,
    so the in-order ScalarE / Sync queues never wait on the selection (perf-sim at T 4096: 1.67 ms at C 8192 / start
    4096, against 2.79 ms for the VectorE head sum without the pipelining).
    DMA forms: static `dma_copy` only (HWDGE, Sync / Scalar queues), no runtime offset, no dma_transpose.
    """
    TH, D = qf.shape
    P, D2 = pkc.shape
    T = TH // HEADS
    C = n_ctx
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(D == IDX_D and D2 == IDX_D and TH == T * HEADS and tuple(wf.shape) == (T, HEADS),
                  f"dsa_prefill_front needs qf [T * {HEADS}, {IDX_D}], wf [T, {HEADS}], pkc [P, {IDX_D}]: "
                  f"{tuple(qf.shape)}, {tuple(wf.shape)}, {tuple(pkc.shape)}")
    kernel_assert(T % PMAX == 0 and P % PMAX == 0 and C == KPOOL * P and tuple(aux.shape) == (T, 4),
                  f"dsa_prefill_front needs T, P multiples of {PMAX}, C = 4 P, aux [T, 4]: T={T}, P={P}, C={C}, "
                  f"aux {tuple(aux.shape)}")
    kernel_assert(0 <= start_max < C, f"start_max must be in [0, C), got {start_max} (C={C})")
    f32, bf16 = nl.float32, nl.bfloat16
    vec, act, tens, gps = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.gpsimd
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)
    QW = HEADS * IDX_D
    kernel_assert(acc in ("pe", "vec"), f"acc must be 'pe' or 'vec', got {acc!r}")

    kernel_assert(slot_stride >= 1, f"slot_stride must be >= 1, got {slot_stride}")
    mdt = nl.uint8 if u8 else bf16
    sel = nl.ndarray((T, P), dtype=mdt, buffer=nl.shared_hbm)
    if debug:
        sc_out = nl.ndarray((T, P), dtype=f32, buffer=nl.shared_hbm)

    caps = front_caps(T, P, start_max, slot_stride)
    mine = front_split(T, P, start_max, nprog, debug, slot_stride)
    for prog in range(nprog):
        if nprog > 1 and prog != pid:
            continue
        blocks = mine[prog]
        scored = [b for b in blocks if debug or not caps[b][1]]
        big = [b for b in blocks if not caps[b][1]]
        small = [b for b in blocks if caps[b][1]]
        Pw = max([caps[b][0] for b in blocks] + [PMAX])  # the widest cap of the program (constants, pk^T)
        n_dma = 0

        # ---- constants
        ji = nl.ndarray((PMAX, Pw), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=ji, pattern=[[1, Pw]], offset=0, channel_multiplier=0)
        jf = nl.ndarray((PMAX, Pw), dtype=f32, buffer=nl.sbuf)  # pool index j on every partition
        nisa.tensor_copy(dst=jf, src=ji, engine=vec)
        ones = nl.ndarray((PMAX, Pw), dtype=f32, buffer=nl.sbuf)  # the tie scan's multiplier
        nisa.memset(dst=ones, value=1.0)
        if acc == "pe":
            onef = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=onef, value=1.0)
            eye = nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf)  # identity (the diag(wf) base)
            nisa.affine_select(dst=eye, pattern=[[-1, PMAX]], channel_multiplier=1, on_true_tile=onef,
                               on_false_value=0.0, cmp_op=nl.equal, offset=0)
        zb = nl.ndarray((PMAX, P), dtype=mdt, buffer=nl.sbuf)  # the invisible pools' mask
        nisa.memset(dst=zb, value=0.0)
        if debug:
            zf = nl.ndarray((PMAX, P), dtype=f32, buffer=nl.sbuf)
            nisa.memset(dst=zf, value=0.0)

        # ---- pk^T [128 d, Pw] fp32 (exact fp32 TensorE transposes of [128 pools, 128 d] tiles)
        if scored:
            NTp = Pw // PMAX
            pk_sb = nl.ndarray((PMAX, NTp, IDX_D), dtype=f32, buffer=nl.sbuf)  # [pool % 128, pool // 128, d]
            nisa.dma_copy(dst=pk_sb, src=pkc.ap(pattern=[[IDX_D, PMAX], [PMAX * IDX_D, NTp], [1, IDX_D]], offset=0),
                          engine=queues[n_dma % 2], dge_mode=hw)
            n_dma += 1
            pkT = nl.ndarray((PMAX, Pw), dtype=f32, buffer=nl.sbuf)
            for t0 in range(0, NTp, TR_F32):
                n = min(TR_F32, NTp - t0)
                pt = nl.ndarray((PMAX, TR_F32, PMAX), dtype=f32, buffer=nl.psum)
                for k in range(n):
                    nisa.nc_transpose(dst=pt[:, k, :], data=pk_sb[:, t0 + k, :], engine=tens)
                nisa.tensor_copy(dst=pkT[:, t0 * PMAX:(t0 + n) * PMAX], src=pt[:, 0:n, :].reshape((PMAX, n * PMAX)),
                                 engine=vec if (t0 // TR_F32) % 2 == 0 else act)

        # rotating scoring buffers, allocated once: the radix temps never share their SBUF (no WAR stall of the
        # scores of the next blocks behind the selection of the previous group)
        qbuf = [nl.ndarray((PMAX, TR_F32 * IDX_D), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        qtbuf = [nl.ndarray((PMAX, TR_F32, PMAX), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        wbuf = [nl.ndarray((PMAX, HEADS), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        rbuf = [nl.ndarray((PMAX, ST), dtype=f32, buffer=nl.sbuf) for _ in range(R_BUFS)]
        dgbuf = [nl.ndarray((PMAX, PMAX), dtype=f32, buffer=nl.sbuf) for _ in range(DG_BUFS)] if acc == "pe" else []
        rot = dict(q=0, qt=0, w=0, r=0, dg=0)

        def take(name, bufs):
            b = bufs[rot[name] % len(bufs)]
            rot[name] += 1
            return b

        def scores(blk, dst, cap):
            """dst [128, >= cap] fp32 <- the block's scores over pools [0, cap). Loads on the Sync queue; TensorE /
            ScalarE (+ VectorE for acc "vec") only."""
            q0 = blk * PMAX
            w_sb = take("w", wbuf)
            nisa.dma_copy(dst=w_sb, src=wf.ap(pattern=[[HEADS, PMAX], [1, HEADS]], offset=q0 * HEADS),
                          engine=nisa.engine.sync, dge_mode=hw)
            nt = -(-cap // ST)
            if acc == "pe":
                accs = [nl.ndarray((PMAX, ST), dtype=f32, buffer=nl.psum) for _ in range(nt)]
            for h0 in range(0, HEADS, TR_F32):
                # q^T of TR_F32 heads: [128 rows, 4 x 128 d] -> [128 d, 4, 128 rows] (exact fp32 transposes)
                qc = take("q", qbuf)
                nisa.dma_copy(dst=qc, src=qf.ap(pattern=[[QW, PMAX], [1, TR_F32 * IDX_D]], offset=q0 * QW + h0 * IDX_D),
                              engine=nisa.engine.sync, dge_mode=hw)
                pt = nl.ndarray((PMAX, TR_F32, PMAX), dtype=f32, buffer=nl.psum)
                for k in range(TR_F32):
                    nisa.nc_transpose(dst=pt[:, k, :], data=qc[:, k * IDX_D:(k + 1) * IDX_D], engine=tens)
                qT = take("qt", qtbuf)
                nisa.tensor_copy(dst=qT, src=pt, engine=act)
                for k in range(TR_F32):
                    h = h0 + k
                    if acc == "pe":  # diag(wf[:, h]): [row k, row m] = (k == m) * wf[k, h]
                        dg = take("dg", dgbuf)
                        nisa.activation(dst=dg, op=nl.copy, data=eye, scale=w_sb[:, h:h + 1])
                    for i in range(nt):
                        k0 = i * ST
                        n = min(ST, cap - k0)
                        ps = nl.ndarray((PMAX, ST), dtype=f32, buffer=nl.psum)
                        nisa.nc_matmul(dst=ps[:, 0:n], stationary=qT[:, k, :], moving=pkT[:, k0:k0 + n],
                                       accumulate=False)
                        r = take("r", rbuf)
                        nisa.activation(dst=r[:, 0:n], op=nl.relu, data=ps[:, 0:n], scale=SC_SCALE)
                        if acc == "pe":  # s[m, j] += wf[m, h] * r[m, j] (fp32 TensorE, fp32 PSUM accumulation)
                            nisa.nc_matmul(dst=accs[i][:, 0:n], stationary=dg, moving=r[:, 0:n], accumulate=h > 0)
                        elif h == 0:
                            nisa.tensor_scalar(dst=dst[:, k0:k0 + n], data=r[:, 0:n], op0=nl.multiply,
                                               operand0=w_sb[:, 0:1], engine=vec)
                        else:
                            nisa.scalar_tensor_tensor(dst=dst[:, k0:k0 + n], data=r[:, 0:n], op0=nl.multiply,
                                                      operand0=w_sb[:, h:h + 1], op1=nl.add,
                                                      operand1=dst[:, k0:k0 + n])
            if acc == "pe":
                for i in range(nt):
                    k0 = i * ST
                    n = min(ST, cap - k0)
                    nisa.tensor_copy(dst=dst[:, k0:k0 + n], src=accs[i][:, 0:n], engine=act)

        def store(blk, fin, W, s_dbg):
            """The block's mask row [0, W) from fin [128, W] fp32 (0 / 1), 0 above; debug: its scores likewise. VectorE
            converts and the Sync queue stores (issued after the next group's loads)."""
            q0 = blk * PMAX
            sq = nisa.engine.sync
            fb = nl.ndarray((PMAX, W), dtype=mdt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=fb, src=fin, engine=vec)
            nisa.dma_copy(dst=sel.ap(pattern=[[P, PMAX], [1, W]], offset=q0 * P), src=fb, engine=sq, dge_mode=hw)
            if W < P:
                nisa.dma_copy(dst=sel.ap(pattern=[[P, PMAX], [1, P - W]], offset=q0 * P + W), src=zb[:, 0:P - W],
                              engine=sq, dge_mode=hw)
            if debug:
                nisa.dma_copy(dst=sc_out.ap(pattern=[[P, PMAX], [1, W]], offset=q0 * P), src=s_dbg, engine=sq,
                              dge_mode=hw)
                if W < P:
                    nisa.dma_copy(dst=sc_out.ap(pattern=[[P, PMAX], [1, P - W]], offset=q0 * P + W),
                                  src=zf[:, 0:P - W], engine=sq, dge_mode=hw)

        # ---- blocks whose rows all see <= 512 pools: the visible pools (scores only for debug)
        for blk in small:
            cap = caps[blk][0]
            a = nl.ndarray((PMAX, 1, 4), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=a[:, 0, :], src=aux.ap(pattern=[[4, PMAX], [1, 4]], offset=blk * PMAX * 4),
                          engine=queues[n_dma % 2], dge_mode=hw)
            n_dma += 1
            v = nl.ndarray((PMAX, 1, cap), dtype=f32, buffer=nl.sbuf)
            if debug:
                scores(blk, v[:, 0, :], cap)
            final = nl.ndarray((PMAX, 1, cap), dtype=f32, buffer=nl.sbuf)
            _select_final(v, a, jf, ones, final, True)
            store(blk, final[:, 0, :], cap, v[:, 0, :] if debug else None)

        # ---- the other blocks: scores, then the radix selection per group (over the group's widest cap). Program
        # order is software-pipelined: group g + 1's scores are issued before group g's selection and stores, so the
        # in-order queues (ScalarE, Sync) never hold the next scores behind the selection.
        Wb = max([caps[b][0] for b in big] + [PMAX])
        vbuf = [nl.ndarray((PMAX, group, Wb), dtype=f32, buffer=nl.sbuf) for _ in range(2)] if big else []

        def select_store(blks, v, a, W):
            final = nl.ndarray((PMAX, len(blks), W), dtype=f32, buffer=nl.sbuf)
            _select_final(v, a, jf, ones, final, False)
            for g, blk in enumerate(blks):
                store(blk, final[:, g, :], W, v[:, g, :] if debug else None)

        pending = None
        for g0 in range(0, len(big), group):
            blks = big[g0:g0 + group]
            G = len(blks)
            W = max(caps[b][0] for b in blks)
            v = vbuf[(g0 // group) % 2][:, 0:G, 0:W]  # double-buffered: group g + 1 scores while g selects
            a = nl.ndarray((PMAX, G, 4), dtype=f32, buffer=nl.sbuf)
            for g, blk in enumerate(blks):
                nisa.dma_copy(dst=a[:, g, :], src=aux.ap(pattern=[[4, PMAX], [1, 4]], offset=blk * PMAX * 4),
                              engine=nisa.engine.sync, dge_mode=hw)
                cap = caps[blk][0]
                scores(blk, v[:, g, :], cap)
                if cap < W:  # invisible to this block: any finite value (masked to -inf by the selection)
                    nisa.memset(dst=v[:, g, cap:W], value=0.0, engine=gps)
            if pending is not None:
                select_store(*pending)
            pending = (blks, v, a, W)
        if pending is not None:
            select_store(*pending)
    if debug:
        return sel, sc_out
    return sel
