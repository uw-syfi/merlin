"""Long-context decode attention for Ergo's global layers (split-K partial; replaces nkilib attention_tkg's paged
gather on the hot path, which the j20 profile showed latency-bound on the software DGE with K transposed on load).

Layout change: global-layer **K pages are stored transposed**, `KT_pool [num_pages, D, PAGE]` (head_dim-major within
a page), so a page lands in SBUF as [128 d partitions, 128 tokens] with one hardware-DGE DMA (128 rows of 256 B) and
feeds the QK matmul directly (stationary = K^T page, moving = q^T [d, H] -> scores [128 tokens, H]); V pages stay
`[num_pages, PAGE, D]` and feed P.V directly (stationary = V page [tokens, d], moving = P [tokens, H] -> O^T [d, H]).
No transposes in the page loop: 2 DMAs + 2 matmuls per page.

Online softmax per group of G pages (statistics kept broadcast on all 128 partitions, so any max is used
consistently): mask (positions >= len -> -1e30), per-partition max over the group, cross-partition max by a
transpose + reduce, broadcast back with a K=1 ones matmul; P = exp(S - m) in bf16, row sums from the same bf16 P;
running O^T / l rescaled by alpha = exp(m_old - m_new). Groups of a sequence alternate between the LNC2 programs;
each program returns its own partial (o unnormalised, m, l) and the caller merges all partials (the 2 programs x the
CP ranks) with `attn_cp.merge`.

Arguments (per rank, H = 8 Q heads of the rank's KV group):
  qT     [D, B*H] bf16    q (QK-normed, scaled by 1/sqrt(D)), column b*H + h
  KT     [P, D, PAGE] bf16, V [P, PAGE, D] bf16
  pages  [1, B*n] int32   each sequence's n page ids in positional order (entries past the length: any valid id)
  lens   [128, B] fp32    valid tokens of each sequence on this rank (replicated over partitions)
Returns o [n_prg, B, H, D] fp32 (unnormalised), m [n_prg, B*H] fp32, l [n_prg*B*H, 1] fp32.
"""

from __future__ import annotations

PAGE = 128
NEG = -1.0e30
M_INIT = -1.0e4  # finite running-max floor: a fully masked group keeps exp(-1e30 - m) == 0


def decode_long_kernel(qT, KT, V, pages, lens, G: int = 16):
    """Per-page HWDGE form (K^T pages). Correct, but the j30 probe measured ~85 GB/s for 32 KiB pages loaded as 128
    rows of 256 B: kept only as the reference design; the hot path is `decode_gather_kernel`."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, BH = qT.shape
    P = KT.shape[0]
    B = lens.shape[1]
    H = BH // B
    n = pages.shape[1] // B
    assert n % G == 0, (n, G)
    n_grp = n // G
    f32, bf16, i32 = nl.float32, nl.bfloat16, pages.dtype
    _, n_prg, prg = get_verified_program_sharding_info("decode_long", (0, 1), 2)

    KT_flat = KT.reshape((P, D * PAGE))
    V_flat = V.reshape((P, PAGE * D))
    o_out, m_out, l_out, o_flat = _outputs(nl, n_prg, B, H, D)
    q_sb = nl.ndarray((D, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(q_sb, qT)
    pg_sb = nl.ndarray((1, B * n), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(pg_sb, pages)
    len_sb = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(len_sb, lens)
    pos = _iota(nl, nisa, PAGE, G, step_free=PAGE, step_part=1)  # pos[t, g] = 128 g + t
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    queues = (nisa.engine.sync, nisa.engine.scalar)
    hw = nisa.dge_mode.hwdge
    nq = 0
    for b in range(B):
        st = _State(nl, nisa, H, D)
        qb = q_sb[:, b * H:(b + 1) * H]
        for k in range(prg, n_grp, n_prg):
            j0 = k * G
            kt = nl.ndarray((D, G, PAGE), dtype=bf16, buffer=nl.sbuf)
            vv = nl.ndarray((PAGE, G, D), dtype=bf16, buffer=nl.sbuf)
            for g in range(G):
                off = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                c = b * n + j0 + g
                nisa.tensor_copy(dst=off, src=pg_sb[0:1, c:c + 1], engine=nisa.engine.gpsimd)
                nisa.dma_copy(dst=kt[:, g, :], src=KT_flat.ap(pattern=[[PAGE, D], [1, PAGE]], offset=0,
                                                              scalar_offset=off, indirect_dim=0),
                              dge_mode=hw, engine=queues[nq % 2])
                nisa.dma_copy(dst=vv[:, g, :], src=V_flat.ap(pattern=[[D, PAGE], [1, D]], offset=0,
                                                             scalar_offset=off, indirect_dim=0),
                              dge_mode=hw, engine=queues[(nq + 1) % 2])
                nq += 1
            s_ps = nl.ndarray((PAGE, G * H), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_matmul(dst=s_ps[:, g * H:(g + 1) * H], stationary=kt[:, g, :], moving=qb)
            thr = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=thr, data=len_sb[:, b:b + 1], op0=nl.subtract, operand0=float(j0 * PAGE))
            Pb = st.softmax_step(s_ps, pos, thr, G, ones_row)
            po = nl.ndarray((D, H), dtype=f32, buffer=nl.psum)
            for g in range(G):
                nisa.nc_matmul(dst=po, stationary=vv[:, g, :], moving=Pb[:, g, :], accumulate=g > 0)
            st.add_output(po)
        st.store(o_flat, m_out, l_out, prg, B, b)
    return o_out, m_out, l_out


def decode_gather_kernel(qT, K, V, pagesT, lens, Ks=None, Vs=None, TOK: int = 64, NB: int = 4, q_scale: float = 1.0,
                         kt: str = "psum2"):
    """Gather form (the hot path): standard K / V pages [P, PAGE, D]. One work item = (sequence b, fold f of 128 pages,
    token half): 128 pages x TOK tokens gathered by one indirect DMA per K / V (one page's TOK-token slice = 16 KiB per
    partition, the ~525 GB/s form of the j30 probe), NB buffers deep. Token t of every page is K_t [128 pages, d]:
    TensorE transposes it (8 per PSUM bank) to the stationary [d, 128 pages] of the QK matmul (scores [128 pages, H]
    per t); P.V contracts over the pages: stationary V_t [128 pages, d], moving P_t [128 pages, H] -> O^T [d, H].
    pagesT [128, B * nf] int32: column b * nf + f = the 128 page ids of fold f of sequence b (-1 = skip: past the
    length). Items alternate between the LNC2 programs. Outputs as decode_long_kernel.
    FP8 global KV (docs/INTERFACES.md "FP8 global KV"): K / V Trainium E4M3 pages (float8_e4m3fn / uint8 bytes, read
    as nl.float8_e4m3: half the HBM bytes; fp8 transposes, fp8 x bf16 matmuls) + Ks / Vs [P, 128] fp32 per-token
    scales gathered at the same page ids (scores * Ks, P * Vs before P.V). kt: K's path for FP8 pages ("cast": the
    gather DMA converts FP8 -> bf16, bf16 transposes, as nkilib; "psum2": FP8 transposes into a step-2 PSUM tile)."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    D, BH = qT.shape
    P = K.shape[0]
    B = lens.shape[1]
    H = BH // B
    nf = pagesT.shape[1] // B
    nh = PAGE // TOK
    f32, bf16, i32 = nl.float32, nl.bfloat16, pagesT.dtype
    _, n_prg, prg = get_verified_program_sharding_info("decode_gather", (0, 1), 2)
    o_out, m_out, l_out, o_flat = _outputs(nl, n_prg, B, H, D)
    q_sb = nl.ndarray((D, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(q_sb, qT)
    if q_scale != 1.0:
        nisa.tensor_scalar(dst=q_sb, data=q_sb, op0=nl.multiply, operand0=q_scale)
    m_all, l_all, o_all = _gather_attention(nl, nisa, q_sb, K, V, pagesT, lens, B, H, nf, prg, n_prg, TOK, NB,
                                            Ks=Ks, Vs=Vs, kt=kt)
    _store_all(nl, nisa, m_all, l_all, o_all, o_flat, m_out, l_out, prg, BH, D)
    return o_out, m_out, l_out


# ----------------------------------------------------------------------------------------------- kernel helpers
def _kv_dtype(nl, X):
    """bf16 pools as they are; FP8 pools (float8_e4m3fn / uint8 bytes of Trainium E4M3, |x| <= 240, or int32 words
    of those bytes [P, PAGE, D / 4]) viewed as nl.float8_e4m3 [P, PAGE, D] (as the moe kernels)."""
    if X.dtype == nl.bfloat16:
        return X
    return X if X.dtype == nl.float8_e4m3 else X.view(nl.float8_e4m3)


def _kbuf_dtype(nl, kvt, kt):
    """SBUF dtype of the gathered K: bf16 pools -> bf16; FP8 pools -> bf16 (kt "cast": the gather DMA converts, as
    nkilib's FP8 KV path; HBM still reads FP8 bytes) or FP8 (kt "psum2": FP8 transposes)."""
    assert kt in ("cast", "psum2"), kt
    return nl.bfloat16 if (kvt == nl.bfloat16 or kt == "cast") else kvt


def _k_transposes(nl, nisa, kg, t0, TRB, D):
    """K tokens t0 .. t0 + TRB of kg [128 pages, TOK * D] -> kT [D, TRB * 128] (SBUF) by TensorE transposes, 8 per
    PSUM bank. bf16 kg (bf16 pools, or FP8 pages cast to bf16 by the gather DMA): bf16 throughout. FP8 kg (kt
    "psum2"): FP8 transpose mode must write PSUM with an element step of 2 (one 2-byte slot per fp8 value), so each
    transpose lands at every other byte of a [D, 2 * TRB * 128] fp8 tile and the eviction reads it back with step 2."""
    eng = nisa.engine.vector if (t0 // TRB) % 2 == 0 else nisa.engine.scalar
    dt = kg.dtype
    kT = nl.ndarray((D, TRB * PAGE), dtype=dt, buffer=nl.sbuf)
    if dt == nl.bfloat16:
        tp = nl.ndarray((D, TRB * PAGE), dtype=dt, buffer=nl.psum)
        for i in range(TRB):
            t = t0 + i
            nisa.nc_transpose(dst=tp[:, i * PAGE:(i + 1) * PAGE], data=kg[:, t * D:(t + 1) * D],
                              engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=kT, src=tp, engine=eng)
        return kT
    W = 2 * TRB * PAGE
    tp = nl.ndarray((D, W), dtype=dt, buffer=nl.psum)
    for i in range(TRB):
        t = t0 + i
        nisa.nc_transpose(dst=tp.ap(pattern=[[W, D], [2, PAGE]], offset=2 * i * PAGE), data=kg[:, t * D:(t + 1) * D],
                          engine=nisa.engine.tensor)
    nisa.tensor_copy(dst=kT, src=tp.ap(pattern=[[W, D], [2, TRB * PAGE]], offset=0), engine=eng)
    return kT


def _scale_gather(nl, nisa, S_pool, dst, vi, h, TOK):
    """Per-token scales [P, 128] fp32 -> dst [128 pages, TOK] (token half h) at the page ids vi (-1 skipped)."""
    from nki.isa.constants import oob_mode

    nisa.dma_copy(dst=dst, src=S_pool.ap(pattern=[[PAGE, PAGE], [1, TOK]], offset=h * TOK, vector_offset=vi,
                                         indirect_dim=0), oob_mode=oob_mode.skip)


def _gather_attention(nl, nisa, q_sb, K, V, pagesT, lens, B, H, nf, prg, n_prg, TOK, NB, Ks=None, Vs=None,
                      kt="psum2"):
    """The decode_gather work loop on q_sb [D, B*H] (scaled) -> this program's (m_all, l_all [128, B*H], o_all
    [D, B*H]) in SBUF (statistics broadcast on all partitions; o unnormalised)."""
    from nki.isa.constants import oob_mode

    K, V = _kv_dtype(nl, K), _kv_dtype(nl, V)
    P, _, D = K.shape
    BH = B * H
    nh = PAGE // TOK
    f32, bf16, i32 = nl.float32, nl.bfloat16, pagesT.dtype
    kvt = K.dtype
    TRB = 8  # transposes per PSUM bank (8 x [128, 128] bf16 = 2 KiB per partition)
    K_flat = K.reshape((P, PAGE * D))
    V_flat = V.reshape((P, PAGE * D))
    ids = nl.ndarray((PAGE, B * nf), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(ids, pagesT)
    len_sb = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(len_sb, lens)
    pos = _iota(nl, nisa, PAGE, TOK, step_free=1, step_part=PAGE)  # pos[p, t] = 128 p + t (item-relative)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    kbuf = [nl.ndarray((PAGE, TOK * D), dtype=_kbuf_dtype(nl, kvt, kt), buffer=nl.sbuf) for _ in range(NB)]
    vbuf = [nl.ndarray((PAGE, TOK * D), dtype=kvt, buffer=nl.sbuf) for _ in range(NB)]
    sc = Ks is not None
    ksb = [nl.ndarray((PAGE, TOK), dtype=f32, buffer=nl.sbuf) for _ in range(NB if sc else 0)]
    vsb = [nl.ndarray((PAGE, TOK), dtype=f32, buffer=nl.sbuf) for _ in range(NB if sc else 0)]
    for x in kbuf + vbuf + ksb + vsb:  # skipped (-1) rows keep finite contents
        nisa.memset(x, value=0.0)
    m_all = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
    l_all = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
    o_all = nl.ndarray((D, BH), dtype=f32, buffer=nl.sbuf)
    nisa.memset(m_all, value=M_INIT)
    nisa.memset(l_all, value=0.0)
    nisa.memset(o_all, value=0.0)
    it = 0
    for b in range(B):
        sl = slice(b * H, (b + 1) * H)
        st = _State(nl, nisa, H, D, views=(m_all[:, sl], l_all[:, sl], o_all[:, sl]))
        qb = q_sb[:, b * H:(b + 1) * H]
        for f in range(nf):
            vi = None
            for h in range(nh):
                if ((b * nf + f) * nh + h) % n_prg != prg:  # items round robin: both programs busy
                    continue
                if vi is None:
                    vi = nl.ndarray((PAGE, 1), dtype=i32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=vi, src=ids[:, b * nf + f:b * nf + f + 1], engine=nisa.engine.vector)
                kg, vg = kbuf[it % NB], vbuf[it % NB]
                ks, vs = (ksb[it % NB], vsb[it % NB]) if sc else (None, None)
                it += 1
                for buf, src in ((kg, K_flat), (vg, V_flat)):
                    nisa.dma_copy(dst=buf, src=src.ap(pattern=[[PAGE * D, PAGE], [1, TOK * D]], offset=h * TOK * D,
                                                      vector_offset=vi, indirect_dim=0), oob_mode=oob_mode.skip)
                if sc:
                    _scale_gather(nl, nisa, Ks, ks, vi, h, TOK)
                    _scale_gather(nl, nisa, Vs, vs, vi, h, TOK)
                s_ps = nl.ndarray((PAGE, TOK * H), dtype=f32, buffer=nl.psum)
                for t0 in range(0, TOK, TRB):
                    kT = _k_transposes(nl, nisa, kg, t0, TRB, D)
                    for i in range(TRB):
                        t = t0 + i
                        nisa.nc_matmul(dst=s_ps[:, t * H:(t + 1) * H], stationary=kT[:, i * PAGE:(i + 1) * PAGE],
                                       moving=qb)
                thr = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=thr, data=len_sb[:, b:b + 1], op0=nl.subtract,
                                   operand0=float(f * PAGE * PAGE + h * TOK))
                Pb = st.softmax_step(s_ps, pos, thr, TOK, ones_row, ks=ks, vs=vs)
                po = nl.ndarray((D, H), dtype=f32, buffer=nl.psum)
                for t in range(TOK):
                    nisa.nc_matmul(dst=po, stationary=vg[:, t * D:(t + 1) * D], moving=Pb[:, t, :],
                                   accumulate=t > 0)
                st.add_output(po)
    return m_all, l_all, o_all




def _outputs(nl, n_prg, B, H, D):
    o_out = nl.ndarray((n_prg, B, H, D), dtype=nl.float32, buffer=nl.shared_hbm)
    m_out = nl.ndarray((n_prg, B * H), dtype=nl.float32, buffer=nl.shared_hbm)
    l_out = nl.ndarray((n_prg * B * H, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    return o_out, m_out, l_out, o_out.reshape((n_prg * B * H * D,))


def _iota(nl, nisa, parts, free, step_free, step_part):
    xi = nl.ndarray((parts, free), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=xi, pattern=[[step_free, free]], offset=0, channel_multiplier=step_part)
    x = nl.ndarray((parts, free), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x, src=xi)
    return x


class _State:
    """Online-softmax state of one sequence on one program; statistics broadcast on all 128 partitions."""

    def __init__(self, nl, nisa, H, D, views=None):
        self.nl, self.nisa, self.H, self.D = nl, nisa, H, D
        f32 = nl.float32
        if views is not None:  # slices of the all-sequence state (initialised once by the caller)
            self.m, self.l, self.o = views
        else:
            self.m = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.sbuf)
            self.l = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.sbuf)
            self.o = nl.ndarray((D, H), dtype=f32, buffer=nl.sbuf)
            nisa.memset(self.m, value=M_INIT)
            nisa.memset(self.l, value=0.0)
            nisa.memset(self.o, value=0.0)
        self.alpha = None

    def softmax_step(self, s_ps, pos, thr, G, ones_row, ks=None, vs=None, bias=None, pdt=None,
                     vs_engine=None):
        """s_ps [128, G*H] scores (+ mask pos >= thr) -> P bf16 [128, G, H]; updates m, l; sets alpha.
        FP8 KV: ks / vs [128, G] fp32 per-key dequant scales: scores * ks before the mask; the returned P is P * vs
        (for P.V; l sums the unscaled P). vs_engine: engine of the P*vs multiply (default GpSimd; the flat kernel
        passes VectorE, which is faster there since GpSimd is the busier of the two)."""
        nl, nisa, H = self.nl, self.nisa, self.H
        f32, bf16 = nl.float32, nl.bfloat16
        if bias is None:  # mask keys at pos >= thr (else: a precomputed additive mask [128, G], 0 / NEG)
            bias = nl.ndarray((PAGE, G), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=bias, data=pos, op0=nl.greater_equal, operand0=thr, op1=nl.multiply, operand1=NEG)
        S = nl.ndarray((PAGE, G, H), dtype=f32, buffer=nl.sbuf)
        if isinstance(s_ps, (tuple, list)):  # flat banks 2: scores across PSUM banks -> S in SBUF once
            g0 = 0
            for part in s_ps:
                gk = part.shape[1] // H
                pv = part.reshape((PAGE, gk, H))
                if ks is not None:
                    nisa.tensor_tensor(dst=S[:, g0:g0 + gk, :], data1=pv,
                                       data2=ks[:, g0:g0 + gk].expand_dim(2).broadcast(2, H), op=nl.multiply,
                                       engine=nisa.engine.vector)
                else:
                    nisa.tensor_copy(dst=S[:, g0:g0 + gk, :], src=pv, engine=nisa.engine.vector)
                g0 += gk
            src = S
        else:
            src = s_ps.reshape((PAGE, G, H))
        if ks is not None and not isinstance(s_ps, (tuple, list)):
            nisa.tensor_tensor(dst=S, data1=src, data2=ks.expand_dim(2).broadcast(2, H), op=nl.multiply,
                               engine=nisa.engine.vector)
            src = S
        b3 = bias if len(bias.shape) == 3 else bias.expand_dim(2).broadcast(2, H)  # [128, G] per key / [128, G, H]
        nisa.tensor_tensor(dst=S, data1=src, data2=b3, op=nl.add, engine=nisa.engine.vector)
        pm = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=pm, op=nl.maximum, data=S.permute((0, 2, 1)), axis=2)
        pm_t = nl.ndarray((H, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pm_t, data=pm, engine=nisa.engine.tensor)
        gm = nl.ndarray((H, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gm, op=nl.maximum, data=pm_t, axis=1)
        gm_r = nl.ndarray((1, H), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=gm_r, data=gm, engine=nisa.engine.tensor)
        gm_row = nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gm_row, src=gm_r, engine=nisa.engine.vector)
        gm_b = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=gm_b, stationary=ones_row, moving=gm_row)
        m_new = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m_new, data1=self.m, data2=gm_b, op=nl.maximum, engine=nisa.engine.vector)
        alpha = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=alpha, data1=self.m, data2=m_new, op=nl.subtract, engine=nisa.engine.vector)
        nisa.activation(dst=alpha, op=nl.exp, data=alpha)
        nisa.tensor_copy(dst=self.m, src=m_new, engine=nisa.engine.scalar)
        nisa.tensor_tensor(dst=S, data1=S, data2=m_new.expand_dim(1).broadcast(1, G), op=nl.subtract,
                           engine=nisa.engine.vector)
        Pb = nl.ndarray((PAGE, G, H), dtype=pdt or bf16, buffer=nl.sbuf)  # pdt: P's dtype (default bf16)
        nisa.activation(dst=Pb, op=nl.exp, data=S)
        ls = nl.ndarray((PAGE, H), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ls, op=nl.add, data=Pb.permute((0, 2, 1)), axis=2)
        nisa.tensor_tensor(dst=self.l, data1=self.l, data2=alpha, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=self.l, data1=self.l, data2=ls, op=nl.add, engine=nisa.engine.vector)
        self.alpha = alpha
        if vs is not None:
            Pv = nl.ndarray((PAGE, G, H), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=Pv, data1=Pb, data2=vs.expand_dim(2).broadcast(2, H), op=nl.multiply,
                               engine=vs_engine or nisa.engine.gpsimd)
            return Pv
        return Pb

    def add_output(self, po):
        nl, nisa = self.nl, self.nisa
        nisa.tensor_tensor(dst=self.o, data1=self.o, data2=self.alpha[0:self.D, :], op=nl.multiply,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=self.o, data1=self.o, data2=po, op=nl.add, engine=nisa.engine.vector)

    def store(self, o_flat, m_out, l_out, prg, B, b):
        nl, nisa, H, D = self.nl, self.nisa, self.H, self.D
        lt = nl.ndarray((H, PAGE), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=lt, data=self.l, engine=nisa.engine.tensor)
        lsum = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=lsum, op=nl.add, data=lt, axis=1)
        nisa.dma_copy(dst=l_out[nl.ds((prg * B + b) * H, H), :], src=lsum)
        nisa.dma_copy(dst=m_out[prg:prg + 1, b * H:(b + 1) * H], src=self.m[0:1, :])
        nisa.dma_copy(dst=o_flat.ap(pattern=[[1, D], [D, H]], offset=(prg * B + b) * H * D), src=self.o)


def _store_all(nl, nisa, m_all, l_all, o_all, o_flat, m_out, l_out, prg, BH, D):
    """One finalize for every sequence of the program: l column sums (transposes of 128 columns), m row 0, O^T."""
    f32 = nl.float32
    for c0 in range(0, BH, PAGE):
        w = min(PAGE, BH - c0)
        lt = nl.ndarray((PAGE, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=lt[:w, :], data=l_all[:, c0:c0 + w], engine=nisa.engine.tensor)
        lsum = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=lsum[:w, :], op=nl.add, data=lt[:w, :], axis=1)
        nisa.dma_copy(dst=l_out[nl.ds(prg * BH + c0, w), :], src=lsum[:w, :])
    nisa.dma_copy(dst=m_out[prg:prg + 1, :], src=m_all[0:1, :])
    nisa.dma_copy(dst=o_flat.ap(pattern=[[1, D], [D, BH]], offset=prg * BH * D), src=o_all)


# ----------------------------------------------------------------------------------------------- host helpers


def kernel_args(q, KT_pool, V_pool, table, lens, n_pages: int):
    """q [B, H, D] fp32/bf16 (normed, unscaled), table [B, >= n_pages] int32 positional local pages (-1 past),
    lens [B] valid tokens -> kernel kwargs (torch)."""
    import torch

    from . import attn_ref as R

    B, H, D = q.shape
    qT = (q.float() * R.SCALE).reshape(B * H, D).t().contiguous().to(torch.bfloat16)
    tb = torch.zeros(B, n_pages, dtype=torch.int32)
    k = min(n_pages, table.shape[1])
    tb[:, :k] = table[:, :k].int().clamp(min=0)
    return dict(qT=qT, KT=KT_pool, V=V_pool, pages=tb.reshape(1, -1).contiguous(),
                lens=lens.float().reshape(1, B).expand(PAGE, B).contiguous())


def gather_args(q, K_pool, V_pool, table, lens, n_pages: int, Ks=None, Vs=None):
    """As kernel_args, for decode_gather_kernel (standard K pool; n_pages multiple of 128; -1 past each length).
    FP8 pools: K_pool / V_pool float8_e4m3fn (|x| <= 240) + Ks / Vs [P, 128] fp32 per-token scales."""
    import torch

    from . import attn_ref as R

    B, H, D = q.shape
    assert n_pages % PAGE == 0
    qT = (q.float() * R.SCALE).reshape(B * H, D).t().contiguous().to(torch.bfloat16)
    tb = torch.full((B, n_pages), -1, dtype=torch.int32)
    k = min(n_pages, table.shape[1])
    tb[:, :k] = table[:, :k].int()
    for b in range(B):  # pages wholly past the length are skipped
        tb[b, -(-int(lens[b]) // PAGE):] = -1
    nf = n_pages // PAGE
    pagesT = tb.reshape(B, nf, PAGE).permute(2, 0, 1).reshape(PAGE, B * nf).contiguous()
    out = dict(qT=qT, K=K_pool, V=V_pool, pagesT=pagesT, lens=lens.float().reshape(1, B).expand(PAGE, B).contiguous())
    if Ks is not None:
        out.update(Ks=Ks.float().contiguous(), Vs=Vs.float().contiguous())
    return out


def unpack(o, m, l, B, H):
    """Kernel outputs -> list of per-program partials [(o [B, H, D], m [B, H], l [B, H])] for attn_cp.merge."""
    n_prg = o.shape[0]
    return [(o[p].float(), m[p].reshape(B, H).float(), l.reshape(n_prg, B, H)[p].float()) for p in range(n_prg)]


def transpose_pool(K_pool):
    """[P, PAGE, D] -> [P, D, PAGE] (test / conversion helper)."""
    return K_pool.transpose(1, 2).contiguous()


# ----------------------------------------------------------------------------------------------- composed layer


def global_decode_layer(kernels, x, W_qkv, q_norm, k_norm, W_out, K, V, pagesT, lens, slots):
    """One global-layer decode step for B sequences on one rank (no CP), torch + NKI, for a compiled region:
    QKV + QK RMSNorm (torch) -> new K/V appended (kv_write_kernel, 128 padded rows, slots -1 = skip) ->
    decode_gather_kernel over the pages (lens include the new token) -> exact merge of the 2 program partials ->
    o-proj partial [B, H_model]. `kernels` = {"kv_write": wrap_nki(...), "gather": wrap_nki(...)} (LNC2 grid).
    x [B, 8192] bf16; slots [128, 1] int32 (rows >= B: -1)."""
    import torch

    from . import attn_cp as CP
    from . import attn_ref as R

    B = x.shape[0]
    tq = W_out.shape[0] // R.D
    y = (x @ W_qkv).view(B, tq + 2, R.D).float()
    q, k, v = y[:, :tq], y[:, tq], y[:, tq + 1]
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + R.EPS) * q_norm
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + R.EPS) * k_norm
    kp = torch.zeros(PAGE, R.D, dtype=torch.bfloat16, device=x.device)
    vp = torch.zeros(PAGE, R.D, dtype=torch.bfloat16, device=x.device)
    kp[:B] = k.to(torch.bfloat16)
    vp[:B] = v.to(torch.bfloat16)
    K, V = kernels["kv_write"][2](k=kp, v=vp, K_cache=K, V_cache=V, slots=slots)
    qT = (q * R.SCALE).reshape(B * tq, R.D).t().contiguous().to(torch.bfloat16)
    o, m, l = kernels["gather"][2](qT=qT, K=K, V=V, pagesT=pagesT, lens=lens)
    n_prg = o.shape[0]
    parts = [(o[p], m[p].reshape(B, tq), l.reshape(n_prg, B, tq)[p]) for p in range(n_prg)]
    att = CP.merge(parts)  # [B, tq, D] fp32
    return att.reshape(B, tq * R.D).to(torch.bfloat16) @ W_out, K, V


def global_decode_layer_v3(kernels, x, W_qkv, q_norm, k_norm, W_out, K, V, pages, active_mask, pos_ids, slots_b,
                           pagesT, lens, slots):
    """global_decode_layer with the projections fused in nkilib's block (skip_attention, no cache update):
    kernels = {"qkv": wrap(attn_decode.decode_qkv_kernel_global), "kv_write": ..., "gather": ...}. Arguments as
    attn_decode.decode_args (pages / active_mask / pos_ids / slots_b) plus gather_args (pagesT / lens) and the
    padded [128, 1] append slots."""
    import torch

    from . import attn_cp as CP
    from . import attn_ref as R

    B = x.shape[0]
    tq = W_out.shape[0] // R.D
    qT, k_new, v_new = kernels["qkv"][2](X=x.reshape(B, 1, -1), W_qkv=W_qkv, q_norm=q_norm, k_norm=k_norm,
                                          K_cache=K, V_cache=V, pages=pages, active_mask=active_mask,
                                          pos_ids=pos_ids, slots=slots_b)
    kp = torch.zeros(PAGE, R.D, dtype=torch.bfloat16, device=x.device)
    vp = torch.zeros(PAGE, R.D, dtype=torch.bfloat16, device=x.device)
    kp[:B] = k_new.reshape(R.D, B).t()
    vp[:B] = v_new.reshape(B, R.D)
    K, V = kernels["kv_write"][2](k=kp, v=vp, K_cache=K, V_cache=V, slots=slots)
    o, m, l = kernels["gather"][2](qT=qT, K=K, V=V, pagesT=pagesT, lens=lens, q_scale=R.SCALE)
    n_prg = o.shape[0]
    parts = [(o[p], m[p].reshape(B, tq), l.reshape(n_prg, B, tq)[p]) for p in range(n_prg)]
    att = CP.merge(parts)
    return att.reshape(B, tq * R.D).to(torch.bfloat16) @ W_out, K, V


# ----------------------------------------------------------------------------------------------- runtime fold count
#
# decode_gather_dyn_kernel: as decode_gather_kernel, but every row runs only the folds its own length needs: per row a
# runtime loop (nl.fori_loop, trip count from `lens`) over this program's folds f = prg, prg + n_prg, ... < ceil(len /
# 16384). The page ids of fold (b, f) come from HBM per iteration (row b * nf + f of `pagesR` [B * nf, 128], a scalar-
# offset read whose counter lives in SBUF), the mask threshold is an SBUF counter. Rows of mixed lengths in one
# static bucket no longer pay the bucket's fold count. Both 64-token halves of a fold run in the same iteration.


def _trip_counts(nl, nisa, len_sb, B, nf, n_prg, prg, FOLD, first=0, step=1, J=None):
    """[1, B] int32 SBUF: t_b = #{ j : len_b > n_prg j * FOLD } = ceil(folds_b / n_prg), the same in every program:
    fori_loop's per-iteration barrier spans the LNC2 program pair, so different trip counts per program hang the
    device (j192); program 1's extra iteration of an odd fold count reads a -1 pad row (gathers skipped, all keys
    masked), as the static kernel's bucket tail. Counted with exact fp32 compares against a constant threshold row,
    then converted to int32 (exact small integers). first / step / J generalise the count to #{ j < J : len_b >
    n_prg (first + step j) * FOLD } (first 1, step 2: the fold pairs floor(t_b / 2)). Returns (int32, fp32) [1, B]."""
    f32, i32 = nl.float32, nl.int32
    if J is None:
        J = (nf + n_prg - 1) // n_prg
    if J == 0:
        zf = nl.ndarray((1, B), dtype=f32, buffer=nl.sbuf)
        nisa.memset(zf, value=0.0)
        zi = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
        nisa.memset(zi, value=0)
        return zi, zf
    thr_i = nl.ndarray((1, J), dtype=i32, buffer=nl.sbuf)
    # iota steps must fit int16 (n_prg * FOLD = 32768 does not): iota fold indices, scale by FOLD in fp32 (exact)
    nisa.iota(dst=thr_i, pattern=[[n_prg * step, J]], offset=n_prg * first, channel_multiplier=0)
    thr_row = nl.ndarray((1, J), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=thr_row, src=thr_i)
    nisa.tensor_scalar(dst=thr_row, data=thr_row, op0=nl.multiply, operand0=float(FOLD))
    cmp = nl.ndarray((1, B, J), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=cmp, data1=len_sb[0:1, :].expand_dim(2).broadcast(2, J),
                       data2=thr_row.expand_dim(1).broadcast(1, B), op=nl.greater, engine=nisa.engine.vector)
    trips_f = nl.ndarray((1, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=trips_f, op=nl.add, data=cmp, axis=2)
    trips = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=trips, src=trips_f)
    return trips, trips_f


def dyn_trips_kernel(lens, nf: int):
    """Device probe of the on-chip trip count: lens [128, B] fp32 -> [n_prg, B] int32 (== dyn_trips(...)[:, :B])."""
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    B = lens.shape[1]
    _, n_prg, prg = get_verified_program_sharding_info("dyn_trips", (0, 1), 2)
    out = nl.ndarray((n_prg, B), dtype=nl.int32, buffer=nl.shared_hbm)
    len_sb = nl.ndarray((PAGE, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(len_sb, lens)
    t, _ = _trip_counts(nl, nisa, len_sb, B, nf, n_prg, prg, PAGE * PAGE)
    nisa.dma_copy(dst=out[prg:prg + 1, 0:B], src=t)
    return out


def dyn_trips(lens, nf: int, n_prg: int = 2):
    """Host / engine trip counts [n_prg, 128] int32 (widened to 128 columns): column b = ceil(min(nf, ceil(len_b /
    16384)) / n_prg) in every row p (the programs must run equal trip counts; see _trip_counts)."""
    import torch

    lens = torch.as_tensor(lens).reshape(-1).to(torch.int64)
    B = lens.numel()
    assert B <= 128
    folds = torch.clamp((lens + PAGE * PAGE - 1) // (PAGE * PAGE), max=nf)
    out = torch.zeros(n_prg, 128, dtype=torch.int32)
    out[:, :B] = ((folds + n_prg - 1) // n_prg).to(torch.int32)
    return out


def decode_gather_dyn_kernel(qT, K, V, pagesR, lens, trips=None, Ks=None, Vs=None, TOK: int = 64, q_scale: float = 1.0,
                             row_dge: str = "hw", stage: str = "full", reg_per_row: bool = False, U: int = 1,
                             kt: str = "psum2", S: int = 1, loop: str = "rows"):
    """qT [D, B*H] bf16 (scaled by q_scale in-kernel), K / V [P, PAGE, D], pagesR [B * nf, 128] int32 (row b * nf + f =
    the page ids of fold f of row b; -1 = skip), lens [128, B] fp32 (valid keys per row, replicated).
    trips: optional [n_prg, 128] int32 per-program trip counts (column b = row b; from dyn_trips, host or engine);
    None counts them on chip from lens. row_dge: "hw" reads the fold's page-id row by an HWDGE scalar-offset DMA on
    the sync queue (the moe kernels' device-proven pattern), "dflt" leaves the DMA path to the compiler.
    stage / reg_per_row: device-bisect knobs (stage "loop": counters only, "row": + page-id read, "gather": + K / V
    gathers, "nogather": all but the gathers, "full"; reg_per_row: a fresh register per row's loop).
    U = 2: two folds per loop iteration (per row a pairs loop of floor(t / 2) trips, then a 0 / 1-trip remainder
    loop) so one fold's gathers overlap the other's compute (every iteration ends in a DMA drain); on-chip counts.
    S > 1 (attn, shared KV read of a DSPARK verify block): rows come in groups of S consecutive rows that attend the SAME
    pages (a sequence's verify pieces, causal within the block via their own lens); pagesR has one fold-row set per
    GROUP [B / S * nf, 128]. Each fold is gathered once per group and attended by the group's S * H query columns
    (per-column masks from each row's len); trips from the group's longest row. TOK * S * H <= 512 (one PSUM bank).
    loop "merged" (attn): ONE fori_loop of max-over-groups trips whose body runs every group's fold (a group past its
    own trips reads the next group's / its -1 page rows, all keys masked: adds nothing): no per-row loop setup
    (~0.017 ms per row, j182 / j194 fit), at the cost of the longest group's trips for all.
    Returns as decode_gather_kernel: o [n_prg, B, H, D], m [n_prg, B*H], l [n_prg*B*H, 1] (fp32)."""
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    K, V = _kv_dtype(nl, K), _kv_dtype(nl, V)
    kvt = K.dtype
    sc = Ks is not None
    D, BH = qT.shape
    P = K.shape[0]
    B = lens.shape[1]
    H = BH // B
    assert B % S == 0 and (S == 1 or (U == 1 and trips is None)), (B, S, U)
    assert loop in ("rows", "merged") and (loop == "rows" or (U == 1 and trips is None)), (loop, U)
    G = B // S  # row groups (S = 1: every row)
    Hs = S * H  # query columns per group
    assert TOK * Hs <= 512, (TOK, Hs)  # the scores of one gathered half-page block fill at most one PSUM bank
    nf = pagesR.shape[0] // G
    nh = PAGE // TOK
    FOLD = PAGE * PAGE  # keys per fold (128 pages)
    f32, bf16, i32 = nl.float32, nl.bfloat16, pagesR.dtype
    _, n_prg, prg = get_verified_program_sharding_info("decode_gather_dyn", (0, 1), 2)
    TRB = 8
    K_flat = K.reshape((P, PAGE * D))
    V_flat = V.reshape((P, PAGE * D))
    o_out, m_out, l_out, o_flat = _outputs(nl, n_prg, B, H, D)
    q_sb = nl.ndarray((D, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(q_sb, qT)
    if q_scale != 1.0:
        nisa.tensor_scalar(dst=q_sb, data=q_sb, op0=nl.multiply, operand0=q_scale)
    len_sb = nl.ndarray((PAGE, B), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(len_sb, lens)
    assert U in (1, 2) and (U == 1 or trips is None), (U, trips is None)
    counts = []  # [(folds per iteration, int32 [1, B] trip counts)]; [] = per-row counts from `trips` (HBM)
    len_g = len_sb
    if S > 1:  # the group's trip count: its longest row
        len_g = nl.ndarray((PAGE, G), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=len_g, op=nl.maximum, data=len_sb.reshape((PAGE, G, S)), axis=2)
    if trips is None:
        t_i, t_f = _trip_counts(nl, nisa, len_g, G, nf, n_prg, prg, FOLD)
        if U == 1:
            counts = [(1, t_i)]
        else:
            Jt = (nf + n_prg - 1) // n_prg
            p_i, p_f = _trip_counts(nl, nisa, len_sb, B, nf, n_prg, prg, FOLD, first=1, step=2, J=Jt // 2)
            r_f = nl.ndarray((1, B), dtype=f32, buffer=nl.sbuf)  # t - 2 * pairs (exact)
            nisa.scalar_tensor_tensor(dst=r_f, data=p_f, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=t_f)
            r_i = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=r_i, src=r_f)
            counts = [(2, p_i), (1, r_i)]
    pos = _iota(nl, nisa, PAGE, TOK, step_free=1, step_part=PAGE)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    kbuf = [nl.ndarray((PAGE, TOK * D), dtype=_kbuf_dtype(nl, kvt, kt), buffer=nl.sbuf) for _ in range(U * nh)]
    vbuf = [nl.ndarray((PAGE, TOK * D), dtype=kvt, buffer=nl.sbuf) for _ in range(U * nh)]
    ksb = [nl.ndarray((PAGE, TOK), dtype=f32, buffer=nl.sbuf) for _ in range(U * nh if sc else 0)]
    vsb = [nl.ndarray((PAGE, TOK), dtype=f32, buffer=nl.sbuf) for _ in range(U * nh if sc else 0)]
    for x in kbuf + vbuf + ksb + vsb:
        nisa.memset(x, value=0.0)
    m_all = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
    l_all = nl.ndarray((PAGE, BH), dtype=f32, buffer=nl.sbuf)
    o_all = nl.ndarray((D, BH), dtype=f32, buffer=nl.sbuf)
    nisa.memset(m_all, value=M_INIT)
    nisa.memset(l_all, value=0.0)
    nisa.memset(o_all, value=0.0)
    pages2d = pagesR  # [B * nf, 128]
    reg = nisa.register_alloc()

    def make_body(Uf, st, qb, row, thr0):
        def body(_):
            if stage == "loop":
                nisa.tensor_scalar(dst=row, data=row, op0=nl.add, operand0=Uf * n_prg)
                nisa.tensor_scalar(dst=thr0, data=thr0, op0=nl.subtract, operand0=float(Uf * n_prg * FOLD))
                return
            # all of the iteration's gathers first (distinct buffers), so fold u + 1's DMA overlaps fold u's compute
            for u in range(Uf):
                vi = nl.ndarray((PAGE, 1), dtype=i32, buffer=nl.sbuf)
                src = pages2d.ap(pattern=[[1, PAGE], [1, 1]], offset=u * n_prg * PAGE, scalar_offset=row,
                                 indirect_dim=0)
                if row_dge == "hw":
                    nisa.dma_copy(dst=vi, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                else:
                    nisa.dma_copy(dst=vi, src=src)
                for h in range(nh):
                    for buf, src in ((kbuf[u * nh + h], K_flat), (vbuf[u * nh + h], V_flat)) \
                            if stage != "nogather" else ():
                        nisa.dma_copy(dst=buf, src=src.ap(pattern=[[PAGE * D, PAGE], [1, TOK * D]],
                                                          offset=h * TOK * D, vector_offset=vi, indirect_dim=0),
                                      oob_mode=oob_mode.skip)
                    if sc and stage != "nogather":
                        _scale_gather(nl, nisa, Ks, ksb[u * nh + h], vi, h, TOK)
                        _scale_gather(nl, nisa, Vs, vsb[u * nh + h], vi, h, TOK)
            for u in range(Uf):
                for h in range(nh):
                    if stage in ("row", "gather"):
                        continue
                    kg, vg = kbuf[u * nh + h], vbuf[u * nh + h]
                    s_ps = nl.ndarray((PAGE, TOK * Hs), dtype=f32, buffer=nl.psum)
                    for t0 in range(0, TOK, TRB):
                        kT = _k_transposes(nl, nisa, kg, t0, TRB, D)
                        for i in range(TRB):
                            t = t0 + i
                            nisa.nc_matmul(dst=s_ps[:, t * Hs:(t + 1) * Hs],
                                           stationary=kT[:, i * PAGE:(i + 1) * PAGE], moving=qb)
                    thr = nl.ndarray((PAGE, S), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=thr, data=thr0, op0=nl.subtract,
                                       operand0=float(u * n_prg * FOLD + h * TOK))
                    bias3 = None
                    if S > 1:  # per-column masks: row s of the group sees its own len_s keys
                        bias3 = nl.ndarray((PAGE, TOK, Hs), dtype=f32, buffer=nl.sbuf)
                        for s_ in range(S):
                            nisa.tensor_scalar(dst=bias3[:, :, s_ * H:(s_ + 1) * H],
                                               data=pos.expand_dim(2).broadcast(2, H), op0=nl.greater_equal,
                                               operand0=thr[:, s_:s_ + 1], op1=nl.multiply, operand1=NEG)
                    Pb = st.softmax_step(s_ps, pos, thr, TOK, ones_row, ks=ksb[u * nh + h] if sc else None,
                                         vs=vsb[u * nh + h] if sc else None, bias=bias3)
                    po = nl.ndarray((D, Hs), dtype=f32, buffer=nl.psum)
                    for t in range(TOK):
                        nisa.nc_matmul(dst=po, stationary=vg[:, t * D:(t + 1) * D], moving=Pb[:, t, :],
                                       accumulate=t > 0)
                    st.add_output(po)
            nisa.tensor_scalar(dst=row, data=row, op0=nl.add, operand0=Uf * n_prg)
            nisa.tensor_scalar(dst=thr0, data=thr0, op0=nl.subtract, operand0=float(Uf * n_prg * FOLD))

        return body

    bodies = []
    for b in range(G):  # rows (S = 1) / row groups
        sl = slice(b * Hs, (b + 1) * Hs)
        st = _State(nl, nisa, Hs, D, views=(m_all[:, sl], l_all[:, sl], o_all[:, sl]))
        qb = q_sb[:, b * Hs:(b + 1) * Hs]
        row = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)  # pagesR row of the fold: b * nf + f
        nisa.memset(row, value=b * nf + prg)
        thr0 = nl.ndarray((PAGE, S), dtype=f32, buffer=nl.sbuf)  # len - f * FOLD (per row of the group)
        nisa.tensor_scalar(dst=thr0, data=len_sb[:, b * S:(b + 1) * S], op0=nl.subtract, operand0=float(prg * FOLD))
        if loop == "merged":
            bodies.append(make_body(1, st, qb, row, thr0))
            continue
        for Uf, cnt in counts or [(1, None)]:
            if reg_per_row and b:
                reg = nisa.register_alloc()
            trip = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            if cnt is not None:
                nisa.tensor_copy(dst=trip, src=cnt[0:1, b:b + 1])
            else:  # HBM count -> SBUF -> register (as the moe kernels)
                nisa.dma_copy(dst=trip, src=trips[prg:prg + 1, b:b + 1])
            nisa.register_load(reg, trip)
            nl.fori_loop(0, reg, make_body(Uf, st, qb, row, thr0))
    if loop == "merged":  # one loop: the longest group's trips (the same in both programs)
        tmax_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tmax_f, op=nl.maximum, data=t_f, axis=1)
        tmax = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tmax, src=tmax_f)
        nisa.register_load(reg, tmax)

        def all_groups(i):
            for bd in bodies:
                bd(i)
        nl.fori_loop(0, reg, all_groups)
    _store_all(nl, nisa, m_all, l_all, o_all, o_flat, m_out, l_out, prg, BH, D)
    return o_out, m_out, l_out


def decode_gather_flat_kernel(qR, K, V, pagesI, lensI, rowsI, firstI, storeI, trips, Ks=None, Vs=None, TOK: int = 64,
                              kt: str = "psum2", banks: int = 1):
    """decode_gather_dyn's work as ONE flat work list per program (j537/j578/j621/j623).

    Work: chunks of Pb = 128 / R pages of the rows with keys, in n_prg * R streams (program p, column block r); a row's
    chunks are consecutive in ONE stream (host: flat_index), so online-softmax state carries over chunks and resets at
    firstI. One fori_loop of item PAIRS per program overlaps the next item's DMAs with this item's compute. Each row is
    stored once at its last chunk via HWDGE sync using a dedicated store-only offset tile (j589).
    SHARED_S verify groups (lensI [M, R * S]): block r is a group of S consecutive rows over the same pages, each
    sub-row with its own valid key count. Returns out [Br + S, H, D + 2] fp32 per row [o | m | l] (empty rows masked
    by flat_finish).
    """
    import nki.isa as nisa
    import nki.language as nl
    from nki.isa.constants import oob_mode
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    K, V = _kv_dtype(nl, K), _kv_dtype(nl, V)
    kvt = K.dtype
    sc = Ks is not None
    Br1, D, H = qR.shape
    R = rowsI.shape[1]
    Sg = lensI.shape[1] // R
    SH = Sg * H
    RH = R * SH
    # ERGO_CP_FLAT_BANKS (da8b921): banks=2 spans each sub-step's scores across 2 PSUM banks (TOK * RH <= 1024),
    # keeping TOK=32 at SHARED_S=6/7 instead of falling back to TOK=16.
    assert PAGE % R == 0 and TOK * RH <= 512 * banks and banks in (1, 2), (R, Sg, RH, TOK, banks)
    assert PAGE % TOK == 0 and TOK % 8 == 0, f"TOK {TOK} must divide the page and fill whole transpose banks (TRB 8)"
    Pb = PAGE // R
    P = K.shape[0]
    nh = PAGE // TOK
    f32, bf16, i32 = nl.float32, nl.bfloat16, pagesI.dtype
    _, n_prg, prg = get_verified_program_sharding_info("decode_gather_flat", (0, 1), 2)
    assert trips.shape[0] == n_prg, (trips.shape, n_prg)
    hw = nisa.dge_mode.hwdge
    TRB = 8
    K_flat = K.reshape((P, PAGE * D))
    V_flat = V.reshape((P, PAGE * D))
    out = nl.ndarray((Br1, H, D + 2), dtype=f32, buffer=nl.shared_hbm)
    pos = _iota(nl, nisa, PAGE, TOK, step_free=1, step_part=PAGE)
    ones_row = nl.ndarray((1, PAGE), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones_row, value=1.0)
    pid = _iota(nl, nisa, PAGE, R, step_free=0, step_part=1)
    lo = _iota(nl, nisa, PAGE, R, step_free=Pb, step_part=0)
    blk = nl.ndarray((PAGE, R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=blk, data1=pid, data2=lo, op=nl.subtract, engine=nisa.engine.vector)
    tmp = nl.ndarray((PAGE, R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tmp, data=blk, op0=nl.greater_equal, operand0=0.0, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=blk, data=blk, op0=nl.less, operand0=float(Pb), engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=blk, data1=blk, data2=tmp, op=nl.multiply, engine=nisa.engine.vector)
    off = nl.ndarray((PAGE, R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off, data=lo, op0=nl.multiply, operand0=float(PAGE), op1=nl.add, operand1=1.0,
                       engine=nisa.engine.vector)
    blk2 = nl.ndarray((PAGE, R, Sg), dtype=f32, buffer=nl.sbuf)
    off2 = nl.ndarray((PAGE, R, Sg), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=blk2, src=blk.expand_dim(2).broadcast(2, Sg), engine=nisa.engine.vector)
    nisa.tensor_copy(dst=off2, src=off.expand_dim(2).broadcast(2, Sg), engine=nisa.engine.vector)

    def buffers():
        S = dict(k=[nl.ndarray((PAGE, TOK * D), dtype=_kbuf_dtype(nl, kvt, kt), buffer=nl.sbuf) for _ in range(nh)],
                 v=[nl.ndarray((PAGE, TOK * D), dtype=kvt, buffer=nl.sbuf) for _ in range(nh)],
                 ks=[nl.ndarray((PAGE, TOK), dtype=f32, buffer=nl.sbuf) for _ in range(nh if sc else 0)],
                 vs=[nl.ndarray((PAGE, TOK), dtype=f32, buffer=nl.sbuf) for _ in range(nh if sc else 0)],
                 vi=nl.ndarray((PAGE, 1), dtype=i32, buffer=nl.sbuf),
                 rw=[nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(R)],
                 sw=[nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(R)],
                 srw=[nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf) for _ in range(R)],
                 qb=nl.ndarray((D, R * Sg, H), dtype=bf16, buffer=nl.sbuf),
                 ln=nl.ndarray((PAGE, R * Sg), dtype=f32, buffer=nl.sbuf),
                 fl=nl.ndarray((PAGE, R), dtype=f32, buffer=nl.sbuf),
                 res=nl.ndarray((RH, D + 2), dtype=f32, buffer=nl.sbuf))
        for x in S["k"] + S["v"] + S["ks"] + S["vs"]:
            nisa.memset(x, value=0.0)
        return S

    sets = [buffers(), buffers()]
    st = _State(nl, nisa, RH, D)

    def fetch(S, it):
        nisa.dma_copy(dst=S["vi"], src=pagesI.ap(pattern=[[1, PAGE], [1, 1]], offset=0, scalar_offset=it,
                                                 indirect_dim=0), dge_mode=hw, engine=nisa.engine.sync)
        for h in range(nh):
            for buf, src in ((S["k"][h], K_flat), (S["v"][h], V_flat)):
                nisa.dma_copy(dst=buf, src=src.ap(pattern=[[PAGE * D, PAGE], [1, TOK * D]], offset=h * TOK * D,
                                                  vector_offset=S["vi"], indirect_dim=0), oob_mode=oob_mode.skip)
            if sc:
                _scale_gather(nl, nisa, Ks, S["ks"][h], S["vi"], h, TOK)
                _scale_gather(nl, nisa, Vs, S["vs"][h], S["vi"], h, TOK)
        for r in range(R):
            nisa.dma_copy(dst=S["rw"][r], src=rowsI.ap(pattern=[[1, 1], [1, 1]], offset=r, scalar_offset=it,
                                                       indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=S["sw"][r], src=storeI.ap(pattern=[[1, 1], [1, 1]], offset=r, scalar_offset=it,
                                                        indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
            nisa.dma_copy(dst=S["qb"][:, r * Sg:(r + 1) * Sg, :],
                          src=qR.ap(pattern=[[H, D], [D * H, Sg], [1, H]], offset=0, scalar_offset=S["rw"][r],
                                    indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)
        for dst, src, w in ((S["ln"], lensI, R * Sg), (S["fl"], firstI, R)):
            nisa.dma_copy(dst=dst, src=src.ap(pattern=[[0, PAGE], [1, w]], offset=0, scalar_offset=it,
                                              indirect_dim=0), dge_mode=hw, engine=nisa.engine.scalar)

    def compute(S):
        g = nl.ndarray((PAGE, R), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g, data=S["fl"], op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                           engine=nisa.engine.vector)
        mi = nl.ndarray((PAGE, R), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mi, data=S["fl"], op0=nl.multiply, operand0=M_INIT, engine=nisa.engine.vector)
        m3, l3, o3 = st.m.reshape((PAGE, R, SH)), st.l.reshape((PAGE, R, SH)), st.o.reshape((D, R, SH))
        nisa.tensor_tensor(dst=m3, data1=m3, data2=g.expand_dim(2).broadcast(2, SH), op=nl.multiply,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=m3, data1=m3, data2=mi.expand_dim(2).broadcast(2, SH), op=nl.add,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=l3, data1=l3, data2=g.expand_dim(2).broadcast(2, SH), op=nl.multiply,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=o3, data1=o3, data2=g[0:D].expand_dim(2).broadcast(2, SH), op=nl.multiply,
                           engine=nisa.engine.gpsimd)
        thr0 = nl.ndarray((PAGE, R, Sg), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=thr0, data1=S["ln"].reshape((PAGE, R, Sg)), data2=off2, op=nl.add,
                           engine=nisa.engine.vector)
        nisa.scalar_tensor_tensor(dst=thr0, data=thr0, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=blk2)
        thr0 = thr0.reshape((PAGE, R * Sg))
        for h in range(nh):
            kg, vg = S["k"][h], S["v"][h]
            TB = TOK // banks  # tokens per PSUM bank
            s_pb = [nl.ndarray((PAGE, TB * RH), dtype=f32, buffer=nl.psum) for _ in range(banks)]
            s_ps = s_pb[0] if banks == 1 else tuple(s_pb)
            for t0 in range(0, TOK, TRB):
                kT = _k_transposes(nl, nisa, kg, t0, TRB, D)
                for i in range(TRB):
                    t = t0 + i
                    nisa.nc_matmul(dst=s_pb[t // TB][:, (t % TB) * RH:(t % TB + 1) * RH],
                                   stationary=kT[:, i * PAGE:(i + 1) * PAGE], moving=S["qb"].reshape((D, RH)))
            bias3 = nl.ndarray((PAGE, TOK, RH), dtype=f32, buffer=nl.sbuf)
            for c in range(R * Sg):
                thr = nl.ndarray((PAGE, 1), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=thr, data=thr0[:, c:c + 1], op0=nl.subtract, operand0=float(h * TOK))
                nisa.tensor_scalar(dst=bias3[:, :, c * H:(c + 1) * H], data=pos.expand_dim(2).broadcast(2, H),
                                   op0=nl.greater_equal, operand0=thr, op1=nl.multiply, operand1=NEG)
            Pb_ = st.softmax_step(s_ps, pos, None, TOK, ones_row, ks=S["ks"][h] if sc else None,
                                  vs=S["vs"][h] if sc else None, bias=bias3,
                                  vs_engine=nisa.engine.vector)
            po = nl.ndarray((D, RH), dtype=f32, buffer=nl.psum)
            for t in range(TOK):
                nisa.nc_matmul(dst=po, stationary=vg[:, t * D:(t + 1) * D], moving=Pb_[:, t, :], accumulate=t > 0)
            st.add_output(po)
        res = S["res"]
        ot = nl.ndarray((RH, D), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ot, data=st.o, engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=res[:, 0:D], src=ot, engine=nisa.engine.vector)
        mt = nl.ndarray((RH, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=mt, data=st.m, engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=res[:, D:D + 1], src=mt[:, 0:1], engine=nisa.engine.vector)
        lt = nl.ndarray((RH, PAGE), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=lt, data=st.l, engine=nisa.engine.tensor)
        nisa.tensor_reduce(dst=res[:, D + 1:D + 2], op=nl.add, data=lt, axis=1)
        for r in range(R):  # dynamic-row write (HWDGE, sync); dedicated offset copy avoids fetch/store alias (j589)
            nisa.tensor_copy(dst=S["srw"][r], src=S["sw"][r], engine=nisa.engine.vector)
            nisa.dma_copy(dst=out.ap(pattern=[[D + 2, SH], [1, D + 2]], offset=0, scalar_offset=S["srw"][r],
                                     indirect_dim=0), src=res[r * SH:(r + 1) * SH, :], dge_mode=hw,
                          engine=nisa.engine.sync)

    itA = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    itB = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.memset(itA, value=prg)
    fetch(sets[0], itA)

    def body(_):
        nisa.tensor_scalar(dst=itB, data=itA, op0=nl.add, operand0=n_prg)
        fetch(sets[1], itB)
        compute(sets[0])
        nisa.tensor_scalar(dst=itA, data=itA, op0=nl.add, operand0=2 * n_prg)
        fetch(sets[0], itA)
        compute(sets[1])

    trip = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=trip, src=trips[prg:prg + 1, 0:1])
    reg = nisa.register_alloc()
    nisa.register_load(reg, trip)
    nl.fori_loop(0, reg, body)
    return out


def flat_dims(Br: int, n_pages: int, R: int, n_prg: int = 2, S: int = 1) -> tuple[int, int]:
    """Static (graph) dims of a flat part at the rank-uniform (Br kernel rows, n_pages per row) shape."""
    Pb = PAGE // R
    J = -(-n_pages // Pb)
    L = -(-((Br // S) * J) // (n_prg * R)) + J
    L += L % 2
    return J, n_prg * (L + 2)


FLAT_VEC = True  # a85b7f4: flat_index per-group fills as whole-array ops (bit-identical)


def flat_index(locs, lens, Br: int, n_pages: int, R: int, n_prg: int = 2, S: int = 1) -> dict:
    """Host work list of decode_gather_flat_kernel for Br kernel rows in Br / S groups of S consecutive rows."""
    import numpy as np
    import torch

    Pb = PAGE // R
    CK = Pb * PAGE
    J, M = flat_dims(Br, n_pages, R, n_prg, S)
    G = Br // S
    ln = np.zeros(Br, dtype=np.int64)
    m_ = min(Br, len(lens))
    ln[:m_] = np.asarray([int(x) for x in lens[:m_]], dtype=np.int64)
    gmax = ln.reshape(G, S).max(1)
    nch = -(-gmax // CK)
    order = np.argsort(-nch, kind="stable")
    loads = [0] * (n_prg * R)
    plan = []
    for j in order:
        if nch[j] == 0 or j >= len(locs):
            continue
        k = min(range(len(loads)), key=loads.__getitem__)
        plan.append((k, loads[k], int(j)))
        loads[k] += int(nch[j])
    L = max(loads) if loads else 0
    L += L % 2
    assert n_prg * (L + 2) <= M, (L, M)
    pagesI = np.full((M, R, Pb), -1, dtype=np.int32)
    lensI = np.zeros((M, R, S), dtype=np.float32)
    firstI = np.ones((M, R), dtype=np.float32)
    rowsI = np.full((M, R), Br, dtype=np.int32)
    storeI = np.full((M, R), Br, dtype=np.int32)
    if FLAT_VEC and plan:  # whole-array fills (every (item, block) written by one group)
        ks = np.fromiter((x[0] for x in plan), dtype=np.int64, count=len(plan))
        st0 = np.fromiter((x[1] for x in plan), dtype=np.int64, count=len(plan))
        js = np.fromiter((x[2] for x in plan), dtype=np.int64, count=len(plan))
        cn = nch[js].astype(np.int64)
        T = int(cn.sum())
        cfirst = np.cumsum(cn) - cn  # each plan entry's first chunk in the concatenation
        ordc = np.arange(T, dtype=np.int64) - np.repeat(cfirst, cn)  # a chunk's ordinal in its group
        rj, rr = np.repeat(js, cn), np.repeat(ks % R, cn)
        its = (np.repeat(st0, cn) + ordc) * n_prg + np.repeat(ks // R, cn)
        sl = [locs[int(j)][:int(c) * Pb] for j, c in zip(js, cn)]
        ln_ = np.fromiter((len(x) for x in sl), dtype=np.int64, count=len(sl))
        flat = np.full(T * Pb, -1, dtype=np.int32)
        if ln_.sum():
            from itertools import chain
            src = np.fromiter(chain.from_iterable(sl), dtype=np.int32, count=int(ln_.sum()))
            dst = np.repeat(cfirst * Pb, ln_) + (np.arange(int(ln_.sum()), dtype=np.int64) - np.repeat(np.cumsum(ln_) - ln_, ln_))
            flat[dst] = src
        pagesI[its, rr] = flat.reshape(T, Pb)
        lensI[its, rr] = np.clip(ln.reshape(G, S)[rj] - ordc[:, None] * CK, 0, CK)
        rowsI[its, rr] = (rj * S).astype(np.int32)
        firstI[its, rr] = (ordc == 0).astype(np.float32)
        last = ordc == np.repeat(cn - 1, cn)
        storeI[its[last], rr[last]] = (rj[last] * S).astype(np.int32)
        plan = []
    for k, j0, j in plan:
        p, r = divmod(k, R)
        c_n = int(nch[j])
        its = (np.arange(j0, j0 + c_n) * n_prg + p)
        pg = np.asarray(locs[j][:c_n * Pb], dtype=np.int32)
        pad = np.full(c_n * Pb, -1, dtype=np.int32)
        pad[:pg.shape[0]] = pg
        pagesI[its, r] = pad.reshape(c_n, Pb)
        lensI[its, r] = np.clip(ln[j * S:(j + 1) * S][None, :] - np.arange(c_n)[:, None] * CK, 0, CK)
        rowsI[its, r] = j * S
        firstI[its, r] = 0.0
        firstI[its[0], r] = 1.0
        storeI[its[-1], r] = j * S
    trips = torch.zeros(n_prg, PAGE, dtype=torch.int32)
    trips[:, 0] = L // 2
    return dict(pagesI=torch.from_numpy(pagesI.reshape(M, PAGE)), lensI=torch.from_numpy(lensI.reshape(M, R * S)),
                firstI=torch.from_numpy(firstI), rowsI=torch.from_numpy(rowsI), storeI=torch.from_numpy(storeI),
                trips=trips, has=torch.from_numpy(ln > 0))


def flat_args(q, K_pool, V_pool, fx: dict, Ks=None, Vs=None):
    """Kernel kwargs of decode_gather_flat_kernel: q [Br, H, D] (scaled) -> qR [Br + S, D, H] bf16 + flat_index's."""
    import torch

    S_ = fx["lensI"].shape[1] // fx["rowsI"].shape[1]
    qR = torch.cat([q, q[:1].expand(S_, *q.shape[1:]) * 0], 0).transpose(1, 2).contiguous().to(torch.bfloat16)
    out = dict(qR=qR, K=K_pool, V=V_pool, pagesI=fx["pagesI"], lensI=fx["lensI"], rowsI=fx["rowsI"],
               firstI=fx["firstI"], storeI=fx["storeI"], trips=fx["trips"])
    if Ks is not None:
        out.update(Ks=Ks, Vs=Vs)
    return out


def flat_ref(qR, K, V, pagesI, lensI, rowsI, firstI, storeI, trips, Ks=None, Vs=None):
    """Torch twin of decode_gather_flat_kernel (same inputs): exact attention over each row's keys in [o | m | l]."""
    import torch

    Brp, D, H = qR.shape
    M, R = rowsI.shape
    S_ = lensI.shape[1] // R
    Br = Brp - S_
    Pb = PAGE // R
    slots: dict = {}
    for it in range(M):
        for r in range(R):
            b0 = int(rowsI[it, r])
            if b0 >= Br:
                continue
            pg = pagesI[it, r * Pb:(r + 1) * Pb].long()
            for s_ in range(S_):
                n = int(lensI[it, r * S_ + s_])
                if n > 0:
                    slots.setdefault(b0 + s_, []).append(
                        (pg[: -(-n // PAGE)][:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n])
    out = torch.zeros(Brp, H, D + 2)
    for b, sl in slots.items():
        sl = torch.cat(sl)
        Kx, Vx = K.reshape(-1, D)[sl].float(), V.reshape(-1, D)[sl].float()
        if Ks is not None:
            Kx = Kx * Ks.reshape(-1)[sl, None]
            Vx = Vx * Vs.reshape(-1)[sl, None]
        s_ = qR[b].float().t() @ Kx.t()
        mm = s_.max(-1).values
        p_ = torch.exp(s_ - mm[:, None])
        out[b, :, :D] = p_ @ Vx
        out[b, :, D] = mm
        out[b, :, D + 1] = p_.sum(-1)
    return out


def flat_finish(out, has):
    """The kernel's rows [Br + S, H, D + 2] -> decode_partial's (o [Br, H, D], m, l [Br, H]); empty rows masked."""
    import torch

    D = out.shape[-1] - 2
    x = out[:has.shape[0]]
    h3 = has[:, None, None]
    o = torch.where(h3, x[..., :D], torch.zeros_like(x[..., :D]))
    m = torch.where(has[:, None], x[..., D], torch.full_like(x[..., D], M_INIT))
    l = torch.where(has[:, None], x[..., D + 1], torch.zeros_like(x[..., D + 1]))
    return o, m, l


def decode_gather_cost_ms(lens, n_pages: int, n_prg: int = 2) -> tuple[float, float]:
    """Device-fitted per-launch cost (ms, H 4-8) of (static decode_gather at n_pages, decode_gather_dyn U=1)."""
    lens = [int(x) for x in lens]
    nf = max(1, n_pages // PAGE)
    static = 0.05 + 0.0227 * len(lens) * nf / n_prg
    folds = [min(nf, -(-x // (PAGE * PAGE))) for x in lens]
    dyn = 0.02 + 0.017 * len(lens) + 0.039 * sum(-(-f // n_prg) for f in folds)
    return static, dyn


def gather_args_dyn(q, K_pool, V_pool, table, lens, n_pages: int, host_trips: bool = False, Ks=None, Vs=None,
                    S: int = 1):
    """As gather_args, for decode_gather_dyn_kernel: pagesR [B * nf, 128] (row b * nf + f); host_trips adds
    trips [2, 128] int32 (dyn_trips) instead of counting on chip. S > 1 (shared read): table [B / S, n] = one page
    table per group of S consecutive rows (q / lens per row); pagesR [B / S * nf, 128]."""
    import torch

    if S > 1:
        B = q.shape[0]
        lg = lens.reshape(B // S, S).max(1).values.repeat_interleave(S)  # pages past the group's longest row: -1
        ga = gather_args(q, K_pool, V_pool, table.repeat_interleave(S, 0), lg, n_pages, Ks=Ks, Vs=Vs)
        ga["lens"] = lens.float().reshape(1, B).expand(PAGE, B).contiguous()
        nf = n_pages // PAGE
        pagesR = ga.pop("pagesT").reshape(PAGE, B, nf).permute(1, 2, 0)[::S]  # one table per group
        nf2 = -(-nf // 2) * 2
        if nf2 != nf:
            pagesR = torch.cat([pagesR, torch.full((B // S, nf2 - nf, PAGE), -1, dtype=pagesR.dtype)], dim=1)
        ga["pagesR"] = pagesR.reshape(B // S * nf2, PAGE).contiguous()
        return ga
    ga = gather_args(q, K_pool, V_pool, table, lens, n_pages, Ks=Ks, Vs=Vs)
    B = q.shape[0]
    nf = n_pages // PAGE
    pagesR = ga.pop("pagesT").reshape(PAGE, B, nf).permute(1, 2, 0)
    nf2 = -(-nf // 2) * 2  # even fold rows per row (-1 pad): program 1's tail iteration of an odd fold count
    if nf2 != nf:
        pagesR = torch.cat([pagesR, torch.full((B, nf2 - nf, PAGE), -1, dtype=pagesR.dtype)], dim=1)
    pagesR = pagesR.reshape(B * nf2, PAGE).contiguous()
    ga["pagesR"] = pagesR
    if host_trips:
        ga["trips"] = dyn_trips(lens, nf2)
    return ga
