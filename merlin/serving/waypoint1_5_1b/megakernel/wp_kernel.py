"""One NKI kernel for a whole Waypoint-1.5-1B latent_frame step.

Layout: activations are kept feature-major ("fm"): an SBUF tensor [128, tiles, T]
holds feature (tile*128 + partition) of token t.  Every linear y = x W^T maps fm -> fm:
psum[out 128, T] = sum_k matmul(stationary=W^T[k-tile, out-tile], moving=x[:, k, :]).
W^T tiles come from PE transposes of row blocks of W ([out, in] in HBM).

Phases (all inside the one kernel):
  P0 constants / small loads
  P1 noise MLP for all 5 sigmas (FP32)                         -> cond [128,16,5]
  P2 output-head modulation a,c for all sigmas                 -> HBM scratch hd
  P3 per-layer adaLN cond s/b/g (attn+mlp) for all sigmas      -> HBM scratch cs
  P4 control embedding, rms, per-fusion-layer ctrl vectors     -> HBM scratch cvs
  P5 pass loop (5 passes, device loop):
       patchify -> layer loop (24, device loop):
         L1 rms/modulate  L2 QKV (+head rms, rope, value residual, k/v write)
         L3 attention over [15 cache slots ; current]  L4 Wo + gate residual
         L5 control fusion (device loop with 0/1 trips)  L6 rms/modulate MLP + gate residual
       -> output head + unpatchify -> x update
"""
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

F32 = nl.float32
BF16 = nl.bfloat16
D = 2048
T = 512
KT = D // 128          # 16 feature tiles
HD = 64
NKV = 16
KVD = NKV * HD         # 1024
INNER = 4 * D          # 8192
NIT = INNER // 128     # 64
NSIG = 5
SLOTS = 16
VIS = tuple(range(1, 16))   # visible cache slots at frame 128 (all layers)
NKEYT = (len(VIS) + 1) * 4  # 64 key tiles of 128
EPS = float(np.finfo(np.float32).eps)
NOISE_H = 4 * D        # 8192
CTRL_IN = 259


def _rows_loader(W, row_len, layer=None, base=0, segs=None, idim=0):
    """Loader of a [128, row_len] block of rows of W (dim0 indexed by `layer`)."""

    def load(n, wnat):
        parts = segs(n) if segs is not None else [(0, 128, n * 128, 1)]
        for (d0, cnt, r0, step) in parts:
            pat = [[step * row_len, cnt], [1, row_len]]
            off = base + r0 * row_len
            if layer is None:
                src = W.ap(pattern=pat, offset=off)
            else:
                src = W.ap(pattern=pat, offset=off, scalar_offset=layer, indirect_dim=idim)
            nisa.dma_copy(dst=wnat[d0:d0 + cnt, :], src=src)

    return load


def _linear(load, n_out, ksizes, wdtype, moving, N, epilogue, tsrc=None):
    """For each 128-row output tile n: psum[128, N] = W[n-tile] @ moving; epilogue(n, psum)."""
    kin = sum(ksizes)
    nk = len(ksizes)
    for n in range(n_out):
        wnat = nl.ndarray((128, kin), dtype=wdtype, buffer=nl.sbuf)
        load(n, wnat)
        wT = nl.ndarray((128, nk, 128), dtype=wdtype, buffer=nl.sbuf)
        offs = [sum(ksizes[:k]) for k in range(nk)]
        # transposes batched G per PSUM tile (one 2KB bank), one evacuation copy per batch
        G = 4 if wdtype == BF16 else 2
        for k0 in range(0, nk, G):
            kk = [k for k in range(k0, min(k0 + G, nk))]
            if any(ksizes[k] != 128 for k in kk):
                for k in kk:
                    ks = ksizes[k]
                    pt1 = nl.ndarray((ks, 128), dtype=wdtype, buffer=nl.psum)
                    src = tsrc(wnat, k) if tsrc is not None else wnat[:, offs[k]:offs[k] + ks]
                    nisa.nc_transpose(dst=pt1, data=src)
                    nisa.tensor_copy(dst=wT[0:ks, k, :], src=pt1)
                continue
            pt = nl.ndarray((128, G, 128), dtype=wdtype, buffer=nl.psum)
            for i, k in enumerate(kk):
                src = tsrc(wnat, k) if tsrc is not None else wnat[:, offs[k]:offs[k] + 128]
                nisa.nc_transpose(dst=pt[:, i, :], data=src)
            nisa.tensor_copy(dst=wT[:, k0:k0 + len(kk), :], src=pt[:, 0:len(kk), :])
        ps = nl.ndarray((128, N), dtype=F32, buffer=nl.psum)
        for k in range(nk):
            ks = ksizes[k]
            nisa.nc_matmul(dst=ps, stationary=wT[0:ks, k, :], moving=moving(k), accumulate=(k > 0))
        epilogue(n, ps)


def _rsqrt_inplace(t):
    """t <- 1/sqrt(t) (ScalarE sqrt, then VectorE reciprocal)."""
    nisa.activation(dst=t, op=nl.sqrt, data=t)
    nisa.reciprocal(dst=t, data=t)


def _rms_rinv(x, ntiles, ones_bf):
    """1/sqrt(mean_f x^2 + eps) per token, broadcast on all partitions: [128, T] f32."""
    ps = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
    for k in range(ntiles):
        sq = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=x[:, k, :], data2=x[:, k, :], op=nl.multiply)
        nisa.nc_matmul(dst=ps, stationary=ones_bf, moving=sq, accumulate=(k > 0))
    r = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r, data=ps, op0=nl.multiply, operand0=1.0 / (ntiles * 128),
                       op1=nl.add, operand1=EPS)
    _rsqrt_inplace(r)
    return r


def _modulate(x, r, scale, shift, out):
    """out[:, k] = bf16((x*r) * scale[:, k] + shift[:, k])."""
    for k in range(KT):
        t = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t, data1=x[:, k, :], data2=r, op=nl.multiply)
        nisa.tensor_scalar(dst=out[:, k, :], data=t, op0=nl.multiply, operand0=scale[:, k:k + 1],
                           op1=nl.add, operand1=shift[:, k:k + 1])


def build_kernel(L=24):
    NF = (L + 2) // 3

    @nki.jit
    def waypoint_step(noise, mouse, button, scroll, k_cache, v_cache, patch_w, noise_fc1, noise_fc2,
                      ctrl_fc1, ctrl_fc2, attn_cond_bias, attn_cond_w, mlp_cond_bias, mlp_cond_w,
                      wq, wk, wv, wo, v_lamb, fuse_x, fuse_c, fuse_out, fc1, fc2, out_norm_w,
                      unpatch_w, unpatch_b,
                      embT, rope_c, rope_s, dtab, fcnt, vfmask, mats, ones32):
        latent = nl.ndarray((32, 32, 64), dtype=BF16, buffer=nl.shared_hbm)
        k_write = nl.ndarray((L, T, NKV, HD), dtype=BF16, buffer=nl.shared_hbm)
        v_write = nl.ndarray((L, T, NKV, HD), dtype=BF16, buffer=nl.shared_hbm)

        # ---------------- P0: constants ----------------
        mt = nl.ndarray((128, 5, 128), dtype=BF16, buffer=nl.sbuf)
        for i in range(5):
            nisa.dma_copy(dst=mt[:, i, :], src=mats[i])
        ones_bf = mt[:, 0, :]
        blockones = mt[:, 1, :]
        pswap = mt[:, 2, :]
        onesH = (mt[:, 3, :], mt[:, 4, :])
        o32 = nl.ndarray((128, 128), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=o32, src=ones32)
        rc = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
        rs = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rc, src=rope_c)
        nisa.dma_copy(dst=rs, src=rope_s)
        ub = nl.ndarray((128, 1), dtype=BF16, buffer=nl.sbuf)
        for c in range(32):
            nisa.dma_copy(dst=ub[c * 4:(c + 1) * 4, :], src=unpatch_b.ap(pattern=[[0, 4], [1, 1]], offset=c))
        ubf = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ubf, src=ub)
        wu = nl.ndarray((128, KT, 128), dtype=BF16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wu, src=unpatch_w.ap(pattern=[[128, 128], [128 * 128, KT], [1, 128]], offset=0))

        hd = nl.ndarray((NSIG, 128, 2 * KT), dtype=F32, buffer=nl.private_hbm)
        cs = nl.ndarray((NSIG, L, 6, 128, KT), dtype=F32, buffer=nl.private_hbm)
        cvs = nl.ndarray((NF, 128, KT), dtype=F32, buffer=nl.private_hbm)

        # ---------------- P1: noise MLP (FP32) ----------------
        emb = nl.ndarray((128, 4, NSIG), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=emb, src=embT)
        h1 = nl.ndarray((128, NOISE_H // 128, NSIG), dtype=F32, buffer=nl.sbuf)

        def epi_h1(n, ps):
            nisa.activation(dst=h1[:, n, :], op=nl.silu, data=ps)

        _linear(_rows_loader(noise_fc1, 512), NOISE_H // 128, [128] * 4, F32,
                lambda k: emb[:, k, :], NSIG, epi_h1)
        condb = nl.ndarray((128, KT, NSIG), dtype=BF16, buffer=nl.sbuf)

        def epi_cond(n, ps):
            nisa.tensor_copy(dst=condb[:, n, :], src=ps)

        _linear(_rows_loader(noise_fc2, NOISE_H), KT, [128] * (NOISE_H // 128), F32,
                lambda k: h1[:, k, :], NSIG, epi_cond)
        cond = nl.ndarray((128, KT, NSIG), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cond, src=condb)

        # ---------------- P2: output head modulation ----------------
        scond = nl.ndarray((128, KT, NSIG), dtype=BF16, buffer=nl.sbuf)
        nisa.activation(dst=scond, op=nl.silu, data=cond)

        def epi_hd(n, ps):
            t = nl.ndarray((128, NSIG), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=t, src=ps)
            tf = nl.ndarray((128, NSIG), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tf, src=t)
            nisa.dma_copy(dst=hd.ap(pattern=[[2 * KT, 128], [128 * 2 * KT, NSIG]], offset=n), src=tf)

        _linear(_rows_loader(out_norm_w, D), 2 * KT, [128] * KT, BF16,
                lambda k: scond[:, k, :], NSIG, epi_hd)

        # ---------------- P3: per-layer adaLN conditioning ----------------
        def cond_layer(l):
            for kind, (bias, cw) in enumerate(((attn_cond_bias, attn_cond_w), (mlp_cond_bias, mlp_cond_w))):
                bcol = nl.ndarray((128, KT), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=bcol, src=bias.ap(pattern=[[1, 128], [128, KT]], offset=0,
                                                    scalar_offset=l, indirect_dim=0))
                bf = nl.ndarray((128, KT), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=bf, src=bcol)
                ain = nl.ndarray((128, KT, NSIG), dtype=BF16, buffer=nl.sbuf)
                for k in range(KT):
                    tb = nl.ndarray((128, NSIG), dtype=BF16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=tb, data=cond[:, k, :], op0=nl.add, operand0=bf[:, k:k + 1])
                    nisa.activation(dst=ain[:, k, :], op=nl.silu, data=tb)
                for i in range(3):
                    v = kind * 3 + i

                    def epi_c(n, ps, v=v):
                        t = nl.ndarray((128, NSIG), dtype=BF16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=t, src=ps)
                        tf = nl.ndarray((128, NSIG), dtype=F32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=tf, src=t)
                        nisa.dma_copy(dst=cs.ap(pattern=[[KT, 128], [L * 6 * 128 * KT, NSIG]],
                                                offset=v * 128 * KT + n, scalar_offset=l, indirect_dim=1),
                                      src=tf)

                    _linear(_rows_loader(cw, D, layer=l, base=i * D * D), KT, [128] * KT, BF16,
                            lambda k: ain[:, k, :], NSIG, epi_c)

        nl.fori_loop(0, L, cond_layer)

        # ---------------- P4: control embedding ----------------
        xc = nl.ndarray((128, 3), dtype=BF16, buffer=nl.sbuf)
        nisa.memset(dst=xc, value=0.0)
        nisa.dma_copy(dst=xc[0:2, 0:1], src=mouse.ap(pattern=[[1, 2], [1, 1]], offset=0))
        nisa.dma_copy(dst=xc[2:128, 0:1], src=button.ap(pattern=[[1, 126], [1, 1]], offset=0))
        nisa.dma_copy(dst=xc[0:128, 1:2], src=button.ap(pattern=[[1, 128], [1, 1]], offset=126))
        nisa.dma_copy(dst=xc[0:2, 2:3], src=button.ap(pattern=[[1, 2], [1, 1]], offset=254))
        nisa.dma_copy(dst=xc[2:3, 2:3], src=scroll.ap(pattern=[[1, 1], [1, 1]], offset=0))
        u1 = nl.ndarray((128, NIT, 1), dtype=BF16, buffer=nl.sbuf)
        csz = [128, 128, 3]

        def epi_u1(n, ps):
            t = nl.ndarray((128, 1), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=t, src=ps)
            nisa.activation(dst=u1[:, n, :], op=nl.silu, data=t)

        _linear(_rows_loader(ctrl_fc1, CTRL_IN), NIT, csz, BF16,
                lambda k: xc[0:csz[k], k:k + 1], 1, epi_u1)
        ctrl = nl.ndarray((128, KT), dtype=BF16, buffer=nl.sbuf)

        def epi_ctrl(n, ps):
            nisa.tensor_copy(dst=ctrl[:, n:n + 1], src=ps)

        _linear(_rows_loader(ctrl_fc2, INNER), KT, [128] * NIT, BF16,
                lambda k: u1[:, k, :], 1, epi_ctrl)
        ctf = nl.ndarray((128, KT), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ctf, src=ctrl)
        csq = nl.ndarray((128, KT), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=csq, data1=ctf, data2=ctf, op=nl.multiply)
        cred = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cred, op=nl.add, data=csq, axis=1)
        cps = nl.ndarray((128, 1), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=cps, stationary=o32, moving=cred)
        crr = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=crr, data=cps, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS)
        _rsqrt_inplace(crr)
        ctrl_n = nl.ndarray((128, KT, 1), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ctrl_n.reshape((128, KT)), data=ctf, op0=nl.multiply, operand0=crr)

        def cvec_body(fi):
            def epi_cv(n, ps):
                t = nl.ndarray((128, 1), dtype=BF16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=t, src=ps)
                tf = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tf, src=t)
                nisa.dma_copy(dst=cvs.ap(pattern=[[KT, 128], [1, 1]], offset=n, scalar_offset=fi,
                                         indirect_dim=0), src=tf)

            _linear(_rows_loader(fuse_c, D, layer=fi), KT, [128] * KT, BF16,
                    lambda k: ctrl_n[:, k, :], 1, epi_cv)

        nl.fori_loop(0, NF, cvec_body)

        # ---------------- P5: passes ----------------
        lp = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)   # latent in patch layout
        lp3 = lp.reshape((128, 16, 32))
        for kk in range(128):
            c, py, px = kk // 4, (kk // 2) % 2, kk % 2
            nisa.dma_copy(dst=lp3[kk:kk + 1, :, :],
                          src=noise.ap(pattern=[[1, 1], [128, 16], [2, 32]], offset=c * 2048 + py * 64 + px))
        x = nl.ndarray((128, KT, T), dtype=F32, buffer=nl.sbuf)
        vf = nl.ndarray((128, KVD // 128, T), dtype=F32, buffer=nl.sbuf)
        nisa.memset(dst=vf, value=0.0)
        nisa.memset(dst=x, value=0.0)
        csf = cs.reshape((NSIG * L, 6, 128, KT))

        def pass_body(p):
            dtc = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=dtc, src=dtab.ap(pattern=[[1, 128], [1, 1]], offset=0, scalar_offset=p,
                                               indirect_dim=0))
            head = nl.ndarray((128, 2 * KT), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=head, src=hd.ap(pattern=[[2 * KT, 128], [1, 2 * KT]], offset=0,
                                              scalar_offset=p, indirect_dim=0))

            # patchify
            def epi_patch(n, ps):
                t = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=t, src=ps)
                nisa.tensor_copy(dst=x[:, n, :], src=t)

            _linear(_rows_loader(patch_w, 128), KT, [128], BF16, lambda k: lp, T, epi_patch)

            def layer_body(l):
                # ---- L0: per-layer constants
                cl = nl.ndarray((128, 6, KT), dtype=F32, buffer=nl.sbuf)
                idx = p * L + l
                nisa.dma_copy(dst=cl, src=csf.ap(pattern=[[KT, 128], [128 * KT, 6], [1, KT]], offset=0,
                                                 scalar_offset=idx, indirect_dim=0))
                one_s = nl.ndarray((128, 2, KT), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=one_s[:, 0, :], data=cl[:, 0, :], op0=nl.add, operand0=1.0)
                nisa.tensor_scalar(dst=one_s[:, 1, :], data=cl[:, 3, :], op0=nl.add, operand0=1.0)
                lamb = nl.ndarray((128, 1), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=lamb, src=v_lamb.ap(pattern=[[0, 128], [1, 1]], offset=0, scalar_offset=l,
                                                      indirect_dim=0))
                lamf = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=lamf, src=lamb)
                mcol = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
                nisa.dma_copy(dst=mcol, src=vfmask.ap(pattern=[[1, 128], [1, 1]], offset=0, scalar_offset=l,
                                                      indirect_dim=0))

                # ---- L1: rms / modulate
                r = _rms_rinv(x, KT, ones_bf)
                h = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)
                _modulate(x, r, one_s[:, 0, :], cl[:, 1, :], h)

                # ---- L2: QKV
                q = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)
                kfm = nl.ndarray((128, KVD // 128, T), dtype=BF16, buffer=nl.sbuf)
                ktm = nl.ndarray((128, 4, KVD), dtype=BF16, buffer=nl.sbuf)
                vtm = nl.ndarray((128, 4, KVD), dtype=BF16, buffer=nl.sbuf)

                def head_rms_rope(ps, dst):
                    qb = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=qb, src=ps)
                    sq = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=sq, data1=qb, data2=qb, op=nl.multiply)
                    ps2 = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps2, stationary=blockones, moving=sq)
                    rr = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=rr, data=ps2, op0=nl.multiply, operand0=1.0 / HD,
                                       op1=nl.add, operand1=EPS)
                    _rsqrt_inplace(rr)
                    qn = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=qn, data1=qb, data2=rr, op=nl.multiply)
                    ps3 = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps3, stationary=pswap, moving=qn)
                    t1 = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=t1, data1=qn, data2=rc, op=nl.multiply)
                    t2 = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=t2, data1=ps3, data2=rs, op=nl.multiply)
                    nisa.tensor_tensor(dst=dst, data1=t1, data2=t2, op=nl.add)

                def q_segs(n):
                    j, b = n // 2, n % 2
                    return [(hs * 64 + half * 32, 32, (4 * j + b + 2 * hs) * 64 + half, 2)
                            for hs in range(2) for half in range(2)]

                def k_segs(j):
                    return [(hs * 64 + half * 32, 32, (2 * j + hs) * 64 + half, 2)
                            for hs in range(2) for half in range(2)]

                def epi_q(n, ps):
                    head_rms_rope(ps, q[:, n, :])

                _linear(_rows_loader(wq, D, layer=l, segs=q_segs), KT, [128] * KT, BF16,
                        lambda k: h[:, k, :], T, epi_q)

                def to_token_major(src_fm, dst_tm, j):
                    for tt in range(4):
                        pt = nl.ndarray((128, 128), dtype=BF16, buffer=nl.psum)
                        nisa.nc_transpose(dst=pt, data=src_fm[:, tt * 128:(tt + 1) * 128])
                        nisa.tensor_copy(dst=dst_tm[:, tt, j * 128:(j + 1) * 128], src=pt)

                def epi_k(j, ps):
                    head_rms_rope(ps, kfm[:, j, :])
                    to_token_major(kfm[:, j, :], ktm, j)

                _linear(_rows_loader(wk, D, layer=l, segs=k_segs), KVD // 128, [128] * KT, BF16,
                        lambda k: h[:, k, :], T, epi_k)

                def epi_v(j, ps):
                    vb = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=vb, src=ps)
                    vff = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=vff, src=vb)
                    d1 = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=d1, data1=vff, data2=vf[:, j, :], op=nl.subtract)
                    nisa.scalar_tensor_tensor(dst=vf[:, j, :], data=d1, op0=nl.multiply, operand0=mcol,
                                              op1=nl.add, operand1=vf[:, j, :])
                    d2 = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=d2, data1=vf[:, j, :], data2=vff, op=nl.subtract)
                    vo = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=vo, data=d2, op0=nl.multiply, operand0=lamf,
                                              op1=nl.add, operand1=vff)
                    to_token_major(vo, vtm, j)

                _linear(_rows_loader(wv, D, layer=l), KVD // 128, [128] * KT, BF16,
                        lambda k: h[:, k, :], T, epi_v)

                kw_pat = [[KVD, 128], [128 * KVD, 4], [1, KVD]]
                nisa.dma_copy(dst=k_write.ap(pattern=kw_pat, offset=0, scalar_offset=l, indirect_dim=0), src=ktm)
                nisa.dma_copy(dst=v_write.ap(pattern=kw_pat, offset=0, scalar_offset=l, indirect_dim=0), src=vtm)

                # ---- L3: attention
                att = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)
                for j in range(KVD // 128):
                    kT = nl.ndarray((128, NKEYT, 128), dtype=BF16, buffer=nl.sbuf)
                    vj = nl.ndarray((128, NKEYT, 128), dtype=BF16, buffer=nl.sbuf)
                    for si in range(len(VIS)):
                        slot = VIS[si]
                        cpat = [[KVD, 128], [128 * KVD, 4], [1, 128]]
                        coff = slot * T * KVD + j * 128
                        kn = nl.ndarray((128, 4, 128), dtype=BF16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=kn, src=k_cache.ap(pattern=cpat, offset=coff, scalar_offset=l,
                                                             indirect_dim=0))
                        nisa.dma_copy(dst=vj[:, si * 4:(si + 1) * 4, :],
                                      src=v_cache.ap(pattern=cpat, offset=coff, scalar_offset=l, indirect_dim=0))
                        for tt in range(4):
                            pt = nl.ndarray((128, 128), dtype=BF16, buffer=nl.psum)
                            nisa.nc_transpose(dst=pt, data=kn[:, tt, :])
                            nisa.tensor_copy(dst=kT[:, si * 4 + tt, :], src=pt)
                    c0 = len(VIS) * 4
                    for tt in range(4):
                        nisa.tensor_copy(dst=kT[:, c0 + tt, :], src=kfm[:, j, tt * 128:(tt + 1) * 128])
                        nisa.tensor_copy(dst=vj[:, c0 + tt, :], src=vtm[:, tt, j * 128:(j + 1) * 128])
                    for b in range(2):
                        qt = 2 * j + b
                        psA = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
                        psB = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
                        psD = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
                        for kt in range(NKEYT):
                            for hs in range(2):
                                r0 = hs * 64
                                pss = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
                                nisa.nc_matmul(dst=pss, stationary=kT[r0:r0 + 64, kt, :],
                                               moving=q[r0:r0 + 64, qt, :])
                                pT = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
                                nisa.activation(dst=pT, op=nl.exp, data=pss, scale=0.125)
                                nisa.nc_matmul(dst=(psA if hs == 0 else psB), stationary=vj[:, kt, :],
                                               moving=pT, accumulate=(kt > 0))
                                nisa.nc_matmul(dst=psD, stationary=onesH[hs], moving=pT,
                                               accumulate=(kt > 0 or hs > 0))
                        rden = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                        nisa.reciprocal(dst=rden, data=psD)
                        nisa.tensor_tensor(dst=att[0:64, qt, :], data1=psA[0:64, :], data2=rden[0:64, :],
                                           op=nl.multiply)
                        nisa.tensor_tensor(dst=att[64:128, qt, :], data1=psB[64:128, :], data2=rden[64:128, :],
                                           op=nl.multiply)

                # ---- L4: Wo + gate residual
                def wo_load(n, wnat):
                    # columns reordered so SBUF column qt*128 + hs*64 + d holds head (4j + b + 2hs), qt = 2j + b
                    nisa.dma_copy(dst=wnat.reshape((128, 8, 2, 2, 64)),
                                  src=wo.ap(pattern=[[D, 128], [256, 8], [64, 2], [128, 2], [1, 64]],
                                            offset=n * 128 * D, scalar_offset=l, indirect_dim=0))

                def epi_res_g0(n, ps):
                    nisa.scalar_tensor_tensor(dst=x[:, n, :], data=ps, op0=nl.multiply,
                                              operand0=cl[:, 2, n:n + 1], op1=nl.add, operand1=x[:, n, :])

                _linear(wo_load, KT, [128] * KT, BF16, lambda k: att[:, k, :], T, epi_res_g0)

                # ---- L5: control fusion (layers l % 3 == 0)
                fc = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=fc, src=fcnt.ap(pattern=[[1, 1], [1, 1]], offset=0, scalar_offset=l,
                                                  indirect_dim=0))
                freg = nisa.register_alloc(0)
                nisa.register_load(freg, fc)

                def fusion_body(_i):
                    fi = l // 3
                    cvc = nl.ndarray((128, KT), dtype=F32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=cvc, src=cvs.ap(pattern=[[KT, 128], [1, KT]], offset=0, scalar_offset=fi,
                                                      indirect_dim=0))
                    rf = _rms_rinv(x, KT, ones_bf)
                    xn = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)
                    for k in range(KT):
                        nisa.tensor_tensor(dst=xn[:, k, :], data1=x[:, k, :], data2=rf, op=nl.multiply)
                    fz = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)

                    def epi_fz(n, ps):
                        nisa.activation(dst=fz[:, n, :], op=nl.silu, data=ps, bias=cvc[:, n:n + 1])

                    _linear(_rows_loader(fuse_x, D, layer=fi), KT, [128] * KT, BF16, lambda k: xn[:, k, :], T,
                            epi_fz)

                    def epi_fo(n, ps):
                        nisa.tensor_tensor(dst=x[:, n, :], data1=x[:, n, :], data2=ps, op=nl.add)

                    _linear(_rows_loader(fuse_out, D, layer=fi), KT, [128] * KT, BF16, lambda k: fz[:, k, :], T,
                            epi_fo)

                nl.fori_loop(0, freg, fusion_body)

                # ---- L6: MLP
                r2 = _rms_rinv(x, KT, ones_bf)
                h2 = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)
                _modulate(x, r2, one_s[:, 1, :], cl[:, 4, :], h2)
                u = nl.ndarray((128, NIT, T), dtype=BF16, buffer=nl.sbuf)

                def epi_fc1(n, ps):
                    nisa.activation(dst=u[:, n, :], op=nl.silu, data=ps)

                _linear(_rows_loader(fc1, D, layer=l), NIT, [128] * KT, BF16, lambda k: h2[:, k, :], T, epi_fc1)

                def epi_res_g1(n, ps):
                    nisa.scalar_tensor_tensor(dst=x[:, n, :], data=ps, op0=nl.multiply,
                                              operand0=cl[:, 5, n:n + 1], op1=nl.add, operand1=x[:, n, :])

                _linear(_rows_loader(fc2, INNER, layer=l), KT, [128] * NIT, BF16, lambda k: u[:, k, :], T,
                        epi_res_g1)

            nl.fori_loop(0, L, layer_body)

            # output head + unpatchify + x update
            ro = _rms_rinv(x, KT, ones_bf)
            onepa = nl.ndarray((128, KT), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=onepa, data=head[:, 0:KT], op0=nl.add, operand0=1.0)
            xo = nl.ndarray((128, KT, T), dtype=BF16, buffer=nl.sbuf)
            for k in range(KT):
                t = nl.ndarray((128, T), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t, data1=x[:, k, :], data2=ro, op=nl.multiply)
                nisa.activation(dst=xo[:, k, :], op=nl.silu, data=t, scale=onepa[:, k:k + 1],
                                bias=head[:, KT + k:KT + k + 1])
            pv = nl.ndarray((128, T), dtype=F32, buffer=nl.psum)
            for k in range(KT):
                nisa.nc_matmul(dst=pv, stationary=wu[:, k, :], moving=xo[:, k, :], accumulate=(k > 0))
            vel = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=vel, data=pv, op0=nl.add, operand0=ubf)
            dv = nl.ndarray((128, T), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dv, data=vel, op0=nl.multiply, operand0=dtc)
            nisa.tensor_tensor(dst=lp, data1=lp, data2=dv, op=nl.add)

        nl.fori_loop(0, NSIG, pass_body)

        for kk in range(128):
            c, py, px = kk // 4, (kk // 2) % 2, kk % 2
            nisa.dma_copy(dst=latent.ap(pattern=[[1, 1], [128, 16], [2, 32]], offset=c * 2048 + py * 64 + px),
                          src=lp3[kk:kk + 1, :, :])
        return latent, k_write, v_write

    return waypoint_step


# ---------------- host-side geometry constants (no weights, no device work) ----------------
SIGMAS = (1.0, 0.8984375, 0.75, 0.30078125, 0.0)


def host_constants(L=24, frame=128):
    """Pure geometry / schedule constants as numpy arrays."""
    import math
    # Fourier features of the fixed sigma schedule
    half = 256
    freq = np.logspace(0, -1, num=half, base=10000.0).astype(np.float32)
    import torch
    freq = torch.logspace(0, -1, steps=half, base=10000.0, dtype=torch.float32)
    embs = []
    for s in SIGMAS:
        sv = torch.tensor([s], dtype=torch.bfloat16).float() * 1000
        ph = sv[:, None] * freq[None, :]
        embs.append((torch.cat((ph.sin(), ph.cos()), -1) * 2 ** 0.5)[0])
    emb = torch.stack(embs).numpy()                       # [5, 512]
    embT = np.ascontiguousarray(emb.T.reshape(4, 128, 5).transpose(1, 0, 2)).astype(np.float32)
    # RoPE tables (same math as the reference)
    d = HD
    d_xy, d_t = d // 8, d // 4
    gh, gw = 16, 32
    max_freq = min(gh, gw) * 0.8
    xy = (torch.linspace(1.0, max_freq / 2, (d_xy + 1) // 2, dtype=torch.float32) * torch.pi).repeat_interleave(2)[:d_xy]
    inv_t = 1.0 / (10000.0 ** (torch.arange(0, d_t, 2, dtype=torch.float32) / d_t))
    inv_t = inv_t.repeat_interleave(2)
    token = torch.arange(T)
    xs = (2.0 * (token % gw).float() + 1.0) / gw - 1.0
    ys = (2.0 * (token // gw).float() + 1.0) / gh - 1.0
    ts = torch.full_like(xs, float(frame))
    phase = torch.cat((xs[:, None] * xy, ys[:, None] * xy, ts[:, None] * inv_t), -1)  # [T, 32]
    cos, sin = phase.cos().numpy(), phase.sin().numpy()
    p = np.arange(128)
    w = p % 64
    i = w % 32
    rope_c = cos[:, i].T.astype(np.float32)                       # [128, T]
    sgn = np.where(w < 32, -1.0, 1.0)[:, None]
    rope_s = (sin[:, i].T * sgn).astype(np.float32)
    dts = [SIGMAS[k + 1] - SIGMAS[k] for k in range(4)] + [0.0]
    dtab = np.repeat(np.array(dts, dtype=np.float32)[:, None], 128, 1)   # [5, 128]
    fcnt = np.array([1 if l % 3 == 0 else 0 for l in range(L)], dtype=np.int32)
    vfmask = np.zeros((L, 128), dtype=np.float32)
    vfmask[0] = 1.0
    mats = np.zeros((5, 128, 128), dtype=np.float32)
    mats[0] = 1.0
    blk = (p[:, None] // 64) == (p[None, :] // 64)
    mats[1] = blk
    partner = np.where(w < 32, p + 32, p - 32)
    mats[2][partner, p] = 1.0
    mats[3][:, 0:64] = 1.0
    mats[4][:, 64:128] = 1.0
    ones32 = np.ones((128, 128), dtype=np.float32)
    return dict(embT=embT, rope_c=rope_c, rope_s=rope_s, dtab=dtab, fcnt=fcnt, vfmask=vfmask,
                mats=mats, ones32=ones32)


WEIGHT_ORDER = ("noise", "mouse", "button", "scroll", "k_cache", "v_cache", "patch_w", "noise_fc1",
                "noise_fc2", "ctrl_fc1", "ctrl_fc2", "attn_cond_bias", "attn_cond_w", "mlp_cond_bias",
                "mlp_cond_w", "wq", "wk", "wv", "wo", "v_lamb", "fuse_x", "fuse_c", "fuse_out", "fc1", "fc2",
                "out_norm_w", "unpatch_w", "unpatch_b")
CONST_ORDER = ("embT", "rope_c", "rope_s", "dtab", "fcnt", "vfmask", "mats", "ones32")
