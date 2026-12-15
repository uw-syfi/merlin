"""GDN decode core of the TP4 MTP decode engine as ONE NKI kernel per layer (plan 46, stage 1 "G1"): the in-projection
GEMM, the deferred MTP state commit, the conv + L-token gated delta recurrence, the gated RMSNorm and the out-projection
GEMM. Plain function: the caller applies ``nki.jit`` and launches it on the LNC2 grid (``[2]``); program p owns V heads
[p Hp, (p + 1) Hp) and their K heads [p Kp, (p + 1) Kp), of all rows (as ``gdn_decode_nki.gdn_decode_fused_tkg``).

``gdn_core_tkg(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel)`` -> part [N, H] bf16,
the rank's out_proj partial sum (the caller all-reduces it over TP). N = B L rows in (request, position) order.

    x          [N, H] bf16                 the block input (HC attn mix output)
    wi         [P, 128, KH WP] bf16        in_proj per program: wi[p, k, kc WP + c] = W_p[c, kc 128 + k], W_p's rows the
                                           program's q | k | v | z | b | a rows (WP = (2 Kp + 2 Hp) 128 + 2 Hp, KH = H/128)
    wo         [P, 128, HV HO] bf16        out_proj per program: wo[p, v, g HO + o] = W_out[p HO + o, g 128 + v] (HO = H/P)
    conv_rows  [S W6, C] bf16 or fp32      conv windows, W6 = 3 + L rows per slot (tap-major), channels program-major
                                           ([q | k | v] tiles of program 0, then of program 1); BF16 activations
    ssm_rows   [S, HV 128 128] fp32        S_base per slot ([HV, 128 k, 128 v], the engine's ssm pool layout)
    pend_rows  [S, P 128 PW] fp32          the pending MTP record per slot: program p, partition d holds
                                           k[kh, s] (Kp L) | u[h, s] (Hp L) | a[h, s] = e^{g} (Hp L, replicated), PW =
                                           (Kp + 2 Hp) L: row d of k / u is element d of the 128-vector
    conv_cm    [128, C / 128, 4] fp32      conv taps channel-major in the program-major channel order
    aux        [128, 1 + 2 HV] fp32        [:, 0] norm weight, [:, 1 + h] dt_bias[h], [:, 1 + HV + h] -exp(A_log[h])
    slots      [1, B] int32                each request's slot (ssm and pending rows; read, then written in place)
    crd        [1, B] int32                conv read row slot W6 + acc (acc = the request's accepted count of the
                                           previous step: the window after acc of its 3 + L positions)
    cwr        [1, B] int32                conv write row slot W6
    sel        [1, B (L + 1)] fp32         one-hot of acc per request: sel[b (L + 1) + j] = (acc_b == j), j = 0..L

Deferred commit. The slot keeps S_base (the state before the previous step's L tokens) and that step's record
(k_s, u_s, a_s), s < L. With acc accepted tokens, the committed state is the recurrence's S_{acc-1}:
    S_in = C(acc) S_base + sum_{s < acc} P(acc, s) k_s u_s^T,  C(acc) = a_0 .. a_{acc-1},  P(acc, s) = a_{s+1} .. a_{acc-1}
(S_in = S_base for acc = 0). u_s depends only on S_base and tokens <= s, so the record of an accepted prefix is exact.
The kernel folds it at entry (one bf16 hi/lo K = 4 L matmul per (request, K head) + one VectorE scalar_tensor_tensor per
(request, V head)), writes S_in back to the slot, runs this step's L tokens on S_in exactly as
``gdn_decode_fused_tkg`` (one S0-products matmul per (request, head), the [v, h, b] vector algebra) and stores only
this step's record (k_t, u_t, a_t): no per-position state. The conv window is stored the same way: the 3 taps at entry
then this step's L raw inputs (W6 rows); the next step reads rows [acc, acc + 3).

Projections. in_proj: x^T (PE transposes) stationary, the weight rows moving in <= 512-column chunks, fp32 PSUM
accumulation over the KH row tiles, one bf16 rounding (torch's GEMM output). The weights arrive in KH chunk DMAs of
full contiguous rows (a ring of IN_RING chunks in flight). out_proj: the gated-norm output yh^T (feature-major already)
is stationary; the programs swap their yh^T halves (``nisa.sendrecv``) and program p computes output columns
[p HO, (p + 1) HO) over all HV heads (fp32 PSUM, one bf16 rounding).

Numerics: as ``gdn_decode_fused_tkg`` (fp32 conv in torch's tap order, one bf16 rounding of the conv output, fp32
l2norm / gating / recurrence, o rounded once to bf16 before the fp32 gated RMSNorm); the fold's outer products in the
bf16 hi/lo split (x = xh + xl, ~17 mantissa bits): S_in vs the sequential fp32 recurrence ~1e-6 rel.

Pools: the kernel writes conv_rows, ssm_rows and pend_rows behind torch's back (consumed-pools contract, as
``gdn.gdn_decode`` nki_fused2). Rows must name distinct slots, except padded rows, which share scratch slot 0. A slot's
pending record must be finite (zeroed pools at allocation; acc = 0 multiplies it by 0).

DMA variants (plan 46 job 2; `CORE_VARIANTS`, one entry function each, identical compute): G1 issues the in_proj /
out_proj weight chunks as static DMAs on one queue and the per-request states on hardware DGE before the in_proj
stream. The others put the weight chunks on hardware DGE alternating the Sync and Scalar queues ("hw2", the served FP8
MoE's 553 GB/s scheme) or round-robin over static, Sync and Scalar ("hw3"); store ssm rows as [HV, k, v] ("hkv") or
program-major [P, 128 k, Hp, 128 v] ("pkhv": one contiguous Hp x 512 B segment per partition instead of Hp 512 B
pieces); load the states before the in_proj stream or queued behind its last chunk ("late"); and keep IN_RING in_proj
chunks in flight or issue all of them at entry (d2r).
`gdn_dma_floor_tkg` (and its variants) issue only a variant's DMAs, with a live sink: the bandwidth floor.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

D = 128  # head dim (k = v = 128); also the partition count
KC = 4  # conv taps
NTAP = KC - 1  # conv state taps
QUAD = 32
SPLIT = 4  # outer products k u^T in bf16 hi / lo: [kh kh kl kl] x [uh ul uh ul]
EPS = 1e-6
PSUM_F = 512  # fp32 columns per PSUM bank
IN_RING = 8  # in_proj weight chunks in flight


def _pairs(L):
    out = [("qk", t, t) for t in range(L)]
    for t in range(L):
        for s in range(t):
            out += [("kk", s, t), ("kq", s, t)]
    return out


# name: (weight queues, ssm row layout, states behind the in_proj stream, in_proj chunks in flight; 0 = all)
CORE_VARIANTS = {
    "g1": ("st", "hkv", False, IN_RING),
    "d2": ("hw2", "pkhv", True, IN_RING),
    "d2e": ("hw2", "pkhv", False, IN_RING),
    "d2h": ("hw2", "hkv", False, IN_RING),
    "d3": ("hw3", "pkhv", True, IN_RING),
    "d2r": ("hw2", "pkhv", True, 0),
}


def kernel_name(variant: str) -> str:
    return "gdn_core_tkg" if variant == "g1" else f"gdn_core_{variant}_tkg"


def make_core_kernel(variant: str = "g1"):
    """The G1 kernel with variant's DMA scheme (`CORE_VARIANTS`), named `kernel_name(variant)` (the NKI cache keys
    on the entry's qualname and source, not on the closure)."""
    wq, lay, late, ring_ = CORE_VARIANTS[variant]

    def gdn_core_tkg(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel):
        # One function on purpose (the NKI trace cache keys on the entry's source and qualname, not on closures).
        N, H = x.shape
        B = slots.shape[1]
        NA = aux.shape[1]
        HV = (NA - 1) // 2
        CT = conv_cm.shape[1]
        C = CT * D
        HK = (C - HV * D) // (2 * D)
        L = N // B
        W6 = NTAP + L
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        pid = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(HK > 0 and HV % HK == 0 and C == (2 * HK + HV) * D and N == B * L,
                      f"gdn_core_tkg: C={C} HV={HV} N={N} B={B}")
        kernel_assert(HK % nprog == 0 and H % (D * nprog) == 0, f"gdn_core_tkg: {HK} K heads / H {H} over {nprog}")
        rep = HV // HK
        Kp = HK // nprog
        Hp = Kp * rep
        h0 = pid * Hp
        NTL = 2 * Kp + Hp  # conv channel tiles of this program: q (Kp) | k (Kp) | v (Hp)
        CP = NTL * D
        KH = H // D
        WP = (NTL + Hp) * D + 2 * Hp  # program-local in_proj columns q | k | v | z | b | a
        HO = H // nprog
        PW = (Kp + 2 * Hp) * L
        NS = ssm_rows.shape[0]
        kernel_assert(tuple(wi.shape) == (nprog, D, KH * WP) and tuple(wo.shape) == (nprog, D, HV * HO),
                      f"gdn_core_tkg: wi {tuple(wi.shape)} wo {tuple(wo.shape)}")
        kernel_assert(tuple(conv_rows.shape) == (NS * W6, C) and tuple(ssm_rows.shape) == (NS, HV * D * D)
                      and tuple(pend_rows.shape) == (NS, nprog * D * PW) and tuple(conv_cm.shape) == (D, CT, KC),
                      f"gdn_core_tkg: conv {tuple(conv_rows.shape)} ssm {tuple(ssm_rows.shape)} "
                      f"pend {tuple(pend_rows.shape)}")
        kernel_assert(tuple(crd.shape) == (1, B) and tuple(cwr.shape) == (1, B) and tuple(sel.shape) == (1, B * (L + 1)),
                      "gdn_core_tkg: crd / cwr [1, B], sel [1, B (L + 1)]")
        Q4 = min(4, B)  # requests per fold transpose tile (one per 32-partition quadrant)
        kernel_assert(N <= D and B % Q4 == 0 and SPLIT * L <= QUAD and W6 * B <= D, f"gdn_core_tkg: B={B} L={L}")
        NBT = B // Q4
        NE = N + N % 2  # even PSUM column stride of the bf16 transposes (a PSUM slice must start 4-byte aligned)
        BTE = B * NTAP + (B * NTAP) % 2
        NR = QUAD * (Q4 - 1) + SPLIT * L  # rows of a fold transpose tile
        off_z, off_b = NTL * D, (NTL + Hp) * D
        PAIRS = _pairs(L)
        NPR = len(PAIRS)
        pidx = {p: i for i, p in enumerate(PAIRS)}

        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
        sp, aq = nisa.engine.sync, nisa.engine.scalar
        hw = nisa.dge_mode.hwdge
        st = nisa.dge_mode.none
        cdt = conv_rows.dtype
        part = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)
        ba_h = nl.ndarray((nprog, N, 2 * Hp), dtype=bf16, buffer=nl.shared_hbm)  # b | a rows -> partition broadcast

        # ================= offsets: one [1, 1] tile per request and table
        def offsets(tab):
            t = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=tab, dge_mode=hw, engine=sp)
            out = []
            for b in range(B):
                ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=t[0:1, b:b + 1], engine=vec)
                out.append(ob)
            return out

        offs = offsets(slots)
        ords = offsets(crd)
        owr = offsets(cwr)

        # ================= loads: x, the first in_proj chunks, every request's state / record / window, constants
        x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x, dge_mode=st)
        WI = [None] * KH
        ring = ring_ if 0 < ring_ < KH else KH
        WQ = {"st": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wq]

        def wdma(dst, src, i):  # weight chunk i: static, or hardware DGE on queue WQ[i % len(WQ)] (full contiguous rows)
            q = WQ[i % len(WQ)]
            if q is None:
                nisa.dma_copy(dst=dst, src=src, dge_mode=st)
            else:
                nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q)

        def load_wi(kc):
            t = nl.ndarray((D, WP), dtype=bf16, buffer=nl.sbuf)
            wdma(t, wi[pid, :, kc * WP:(kc + 1) * WP], kc)
            WI[kc] = t

        for kc in range(ring):
            load_wi(kc)
        SB0 = []
        PD = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)  # pending records [d, b, k | u | a]
        CS = nl.ndarray((B * NTAP, CP), dtype=cdt, buffer=nl.sbuf)  # [(b, tap), channel] at the read rows
        # ssm row of a slot: "hkv" [HV, k, v] (the engine's layout: 512 B pieces per (k, head)); "pkhv" [P, k, Hp, v]
        # (one contiguous Hp x 512 B segment per partition)
        ssm_ap = (dict(pattern=[[Hp * D, D], [D, Hp], [1, D]], offset=pid * D * Hp * D) if lay == "pkhv" else
                  dict(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))

        def load_states():
            for b in range(B):
                sb = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)  # [k, h, v]
                nisa.dma_copy(dst=sb, src=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)
                SB0.append(sb)
                nisa.dma_copy(dst=PD[:, b, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                                scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=aq if b % 2 == 0 else sp)
                nisa.dma_copy(dst=CS[b * NTAP:(b + 1) * NTAP, :],
                              src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)

        if not late or KH <= ring:
            load_states()  # before the in_proj stream (late: queued right behind its last chunk)
        SEL = nl.ndarray((D, B, L + 1), dtype=f32, buffer=nl.sbuf)  # one-hot of acc, every partition
        nisa.dma_copy(dst=SEL, src=sel.ap(pattern=[[0, D], [L + 1, B], [1, L + 1]], offset=0), dge_mode=st)
        WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=WC, src=conv_cm[:, pid * NTL:(pid + 1) * NTL, :], dge_mode=st)
        AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=AX, src=aux, dge_mode=st)

        ones = nl.ndarray((D, D), dtype=f32, buffer=nl.sbuf)  # replicated partition sums
        nisa.memset(dst=ones, value=1.0, engine=pool)
        KZ = nl.ndarray((D, Kp, NBT, D), dtype=bf16, buffer=nl.sbuf)  # fold k columns at 32 q + 4 s + j
        nisa.memset(dst=KZ, value=0.0, engine=pool)
        UZ = nl.ndarray((D, Hp, NBT, D), dtype=bf16, buffer=nl.sbuf)  # fold u columns
        nisa.memset(dst=UZ, value=0.0, engine=pool)

        # ================= in_proj: x^T stationary, weight chunks moving, fp32 PSUM over the KH row tiles
        pxt = nl.ndarray((D, KH, NE), dtype=bf16, buffer=nl.psum)
        for kc in range(KH):
            nisa.nc_transpose(dst=pxt[:, kc, 0:N], data=x_sb[0:N, kc * D:(kc + 1) * D], engine=tens)
        xT = nl.ndarray((D, KH, N), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xT, src=pxt[:, :, 0:N], engine=vec)
        banks = [(c0, min(PSUM_F, WP - c0)) for c0 in range(0, WP, PSUM_F)]
        PY = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in banks]
        for kc in range(KH):
            for j, (c0, cw) in enumerate(banks):
                nisa.nc_matmul(dst=PY[j][0:N, 0:cw], stationary=xT[:, kc, :], moving=WI[kc][:, c0:c0 + cw],
                               accumulate=(kc > 0))
            if kc + ring < KH:
                load_wi(kc + ring)
                if late and kc + ring == KH - 1:
                    load_states()
        WO = nl.ndarray((D, HV * HO), dtype=bf16, buffer=nl.sbuf)  # out_proj weights (needed last)
        for g in range(HV):
            wdma(WO[:, g * HO:(g + 1) * HO], wo[pid, :, g * HO:(g + 1) * HO], KH + g)
        yr = nl.ndarray((N, WP), dtype=bf16, buffer=nl.sbuf)
        for j, (c0, cw) in enumerate(banks):
            nisa.tensor_copy(dst=yr[0:N, c0:c0 + cw], src=PY[j][0:N, 0:cw], engine=act)
        nisa.dma_copy(dst=ba_h[pid], src=yr[0:N, off_b:off_b + 2 * Hp], dge_mode=st)
        ABr = nl.ndarray((D, N, 2, Hp), dtype=bf16, buffer=nl.sbuf)  # [d, row, b | a, h] on every partition
        nisa.dma_copy(dst=ABr, src=ba_h.ap(pattern=[[0, D], [2 * Hp, N], [Hp, 2], [1, Hp]], offset=pid * N * 2 * Hp),
                      dge_mode=st)

        # ================= the deferred commit: S_in = C(acc) S_base + sum_s P(acc, s) k_s u_s^T, in place in SB0
        KPd = nl.ndarray((D, B, Kp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=KPd, src=PD[:, :, 0:Kp * L], engine=pool)
        UPd = nl.ndarray((D, B, Hp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=UPd, src=PD[:, :, Kp * L:(Kp + Hp) * L], engine=pool)
        APd = nl.ndarray((D, B, Hp * L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=APd, src=PD[:, :, (Kp + Hp) * L:PW], engine=vec)
        a_ = APd.reshape((D, B, Hp, L)).permute((0, 2, 1, 3))  # [d, h, b, s]

        def esel(j):  # one-hot (acc == j) as [d, h, b]
            return SEL[:, :, j].expand_dim(1).broadcast(1, Hp)

        def new3():
            return nl.ndarray((D, Hp, B), dtype=f32, buffer=nl.sbuf)

        def vt(dst, x1, x2, op):
            nisa.tensor_tensor(dst=dst, data1=x1, data2=x2, op=op, engine=vec)

        cpre = []  # C(t + 1) = a_0 .. a_t
        for t in range(L):
            if t == 0:
                cpre.append(a_[:, :, :, 0])
            else:
                c = new3()
                vt(c, cpre[t - 1], a_[:, :, :, t], nl.multiply)
                cpre.append(c)
        c0 = new3()
        nisa.tensor_copy(dst=c0, src=esel(0), engine=vec)
        for t in range(L):
            tm = new3()
            vt(tm, esel(t + 1), cpre[t], nl.multiply)
            vt(c0, c0, tm, nl.add)
        MS = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # m_s = sum_{t >= s} (acc == t + 1) P(t + 1, s)
        for s in range(L):
            ms = MS[:, :, :, s]
            nisa.tensor_copy(dst=ms, src=esel(s + 1), engine=vec)
            pr = None
            for t in range(s + 1, L):
                if pr is None:
                    pr = a_[:, :, :, t]
                else:
                    p2 = new3()
                    vt(p2, pr, a_[:, :, :, t], nl.multiply)
                    pr = p2
                tm = new3()
                vt(tm, esel(t + 1), pr, nl.multiply)
                vt(ms, ms, tm, nl.add)
        # u' = m u (column form [v, h, b, s]), bf16 hi / lo; k hi / lo; columns 32 q + 4 s + j of tile b // Q4
        UM = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        vt(UM, UPd.reshape((D, B, Hp, L)).permute((0, 2, 1, 3)), MS, nl.multiply)
        UH = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=UH, src=UM, engine=pool)
        UL = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=UL, data1=UM, data2=UH, op=nl.subtract, engine=pool)
        k_ = KPd.reshape((D, B, Kp, L)).permute((0, 2, 1, 3))  # [d, kh, b, s]
        KHf = nl.ndarray((D, Kp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=KHf, src=k_, engine=pool)
        KLf = nl.ndarray((D, Kp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=KLf, data1=k_, data2=KHf, op=nl.subtract, engine=pool)
        KZv = KZ.reshape((D, Kp * NBT, D // QUAD, QUAD))
        UZv = UZ.reshape((D, Hp * NBT, D // QUAD, QUAD))
        for s in range(L):
            for j in range(SPLIT):
                ks = KHf if j < 2 else KLf
                us = UH if j % 2 == 0 else UL
                nisa.tensor_copy(dst=KZv[:, :, 0:Q4, SPLIT * s + j], src=ks[:, :, :, s].reshape((D, Kp * NBT, Q4)),
                                 engine=pool)
                nisa.tensor_copy(dst=UZv[:, :, 0:Q4, SPLIT * s + j], src=us[:, :, :, s].reshape((D, Hp * NBT, Q4)),
                                 engine=pool)
        KRf, URf = [], []
        for kh in range(Kp):
            kr_k, ur_k = [], []
            for bt in range(NBT):
                pk = nl.ndarray((NR, D), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=pk, data=KZ[:, kh, bt, 0:NR], engine=tens)
                kr = nl.ndarray((NR, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kr, src=pk, engine=act)
                kr_k.append(kr)
                pu = nl.ndarray((NR, rep, D), dtype=bf16, buffer=nl.psum)
                for r in range(rep):
                    nisa.nc_transpose(dst=pu[:, r, :], data=UZ[:, kh * rep + r, bt, 0:NR], engine=tens)
                ur = nl.ndarray((NR, rep, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ur, src=pu, engine=act)
                ur_k.append(ur)
            KRf.append(kr_k)
            URf.append(ur_k)
        for b in range(B):
            bt, p0 = b // Q4, QUAD * (b % Q4)
            for kh in range(Kp):
                po = nl.ndarray((D, rep, D), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=po.reshape((D, rep * D)), stationary=KRf[kh][bt][p0:p0 + SPLIT * L, :],
                               moving=URf[kh][bt][p0:p0 + SPLIT * L, :, :].reshape((SPLIT * L, rep * D)))
                for r in range(rep):
                    h = kh * rep + r
                    nisa.scalar_tensor_tensor(dst=SB0[b][:, h, :], data=SB0[b][:, h, :], op0=nl.multiply,
                                              operand0=c0[:, h, b:b + 1], op1=nl.add, operand1=po[:, r, :])
            nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                          src=SB0[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)

        # ================= channel-major window F[d, tile, b, pos]: pos 0..2 the read taps (exact transposes in the pool
        # dtype, one bf16 rounding), pos 3.. this step's inputs; and z
        pw = nl.ndarray((D, NTL, BTE), dtype=cdt, buffer=nl.psum)
        for l in range(NTL):
            nisa.nc_transpose(dst=pw[:, l, 0:B * NTAP], data=CS[0:B * NTAP, l * D:(l + 1) * D], engine=tens)
        px = nl.ndarray((D, NTL, NE), dtype=bf16, buffer=nl.psum)
        for l in range(NTL):
            nisa.nc_transpose(dst=px[:, l, 0:N], data=yr[0:N, l * D:(l + 1) * D], engine=tens)
        pz = nl.ndarray((D, Hp, NE), dtype=bf16, buffer=nl.psum)
        for h in range(Hp):
            nisa.nc_transpose(dst=pz[:, h, 0:N], data=yr[0:N, off_z + h * D:off_z + (h + 1) * D], engine=tens)
        F = nl.ndarray((D, NTL, B, W6), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=F[:, :, :, 0:NTAP], src=pw[:, :, 0:B * NTAP].reshape((D, NTL, B, NTAP)), engine=vec)
        nisa.tensor_copy(dst=F[:, :, :, NTAP:W6], src=px[:, :, 0:N].reshape((D, NTL, B, L)), engine=vec)

        # ================= gates on every partition: [d, h, b, t]
        BETA = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=BETA.reshape((D, Hp, N)), op=nl.sigmoid, data=ABr[:, :, 0, :].permute((0, 2, 1)))
        SG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # sigmoid(z)
        nisa.activation(dst=SG.reshape((D, Hp, N)), op=nl.sigmoid, data=pz[:, :, 0:N])
        xg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xg, data1=ABr[:, :, 1, :].permute((0, 2, 1)),
                           data2=AX[:, 1 + h0:1 + h0 + Hp].expand_dim(2).broadcast(2, N), op=nl.add, engine=vec)
        spl = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=spl, op=nl.softplus, data=xg)
        gg = nl.ndarray((D, Hp, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gg, data1=spl, data2=AX[:, 1 + HV + h0:1 + HV + h0 + Hp].expand_dim(2).broadcast(2, N),
                           op=nl.multiply, engine=vec)
        AG = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)  # a_t = e^{g_t}
        nisa.activation(dst=AG.reshape((D, Hp, N)), op=nl.exp, data=gg)

        # ================= causal conv (fp32, torch's tap order) + SiLU -> bf16 Y[d, tile, b, t]
        def wtap(j):
            return WC[:, :, j].expand_dim(2).broadcast(2, B).expand_dim(3).broadcast(3, L)

        acc = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=F[:, :, :, 0:L], data2=wtap(0), op=nl.multiply, engine=vec)
        for j in range(1, KC):
            tmp = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp, data1=F[:, :, :, j:j + L], data2=wtap(j), op=nl.multiply, engine=vec)
            acc2 = nl.ndarray((D, NTL, B, L), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=acc2, data1=acc, data2=tmp, op=nl.add, engine=vec)
            acc = acc2
        Y = nl.ndarray((D, NTL, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=Y, op=nl.silu, data=acc)

        # ================= the new conv window, rows (b, pos): exact bf16 transposes back, stored at slot W6
        NSt = nl.ndarray((B * W6, NTL, D), dtype=cdt, buffer=nl.sbuf)
        for l in range(NTL):
            pt = nl.ndarray((B * W6, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=F[:, l, :, :].reshape((D, B * W6)), engine=tens)
            nisa.tensor_copy(dst=NSt[:, l, :], src=pt, engine=act)
        for b in range(B):
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt[b * W6:(b + 1) * W6, :, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp)

        # ================= l2norm of q (x 128^-0.5) and k: replicated fp32 sums (ones matmul), GpSimd rsqrt
        sq = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=Y[:, 0:2 * Kp, :, :])
        pss = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pss.reshape((D, 2 * Kp * N)), stationary=ones, moving=sq.reshape((D, 2 * Kp * N)))
        sse = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sse[:, 0:Kp], data=pss[:, 0:Kp], op0=nl.add, operand0=EPS, op1=nl.multiply,
                           operand1=float(D), engine=vec)
        nisa.tensor_scalar(dst=sse[:, Kp:2 * Kp], data=pss[:, Kp:2 * Kp], op0=nl.add, operand0=EPS, engine=vec)
        rn = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rn, data=sse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        QK = nl.ndarray((D, 2 * Kp, B, L), dtype=f32, buffer=nl.sbuf)  # [d, q (Kp) | k (Kp), b, t]
        nisa.tensor_tensor(dst=QK, data1=Y[:, 0:2 * Kp, :, :], data2=rn, op=nl.multiply, engine=vec)
        QN = QK[:, 0:Kp]
        KN = QK[:, Kp:2 * Kp]
        MV = nl.ndarray((D, Kp, B, L, 2), dtype=f32, buffer=nl.sbuf)  # S0-product moving columns [d, kh, b, t, k | q]
        nisa.tensor_copy(dst=MV[:, :, :, :, 0], src=KN, engine=pool)
        nisa.tensor_copy(dst=MV[:, :, :, :, 1], src=QN, engine=pool)

        # ================= S_in products: one fp32 matmul per (request, head), S_in the stationary
        if Hp * B * 2 * L <= PSUM_F:  # within one bank's size (TP4, L 3: B <= 14; B8 / B12 compile as is)
            PP = nl.ndarray((D, Hp, B, 2 * L), dtype=f32, buffer=nl.psum)  # [v, h, b, (t, k | q)]

            def pp_mm(h, b):
                return PP[:, h, b, :]

            def pp_col(c):
                return PP[:, :, :, c]
        else:  # B16: whole PSUM banks of BPB requests each, then one SBUF copy [v, h, (b, t, k | q)]
            # (at TP4, Hp 6: B16's packed 2,304 B crossed a bank inside one matmul output, NCC_IBIR110)
            BPB = PSUM_F // (Hp * 2 * L)
            NBK = -(-B // BPB)
            kernel_assert(NBK <= 2, f"gdn_core_tkg: S_in products B={B} L={L} Hp={Hp}: {NBK} PSUM banks")
            PB = [nl.ndarray((D, PSUM_F), dtype=f32, buffer=nl.psum) for _ in range(NBK)]

            def pp_mm(h, b):
                k, bl = divmod(b, BPB)
                o = (h * BPB + bl) * 2 * L
                return PB[k][:, o:o + 2 * L]
        for b in range(B):
            for h in range(Hp):
                nisa.nc_matmul(dst=pp_mm(h, b), stationary=SB0[b][:, h, :],
                               moving=MV[:, h // rep, b, :, :].reshape((D, 2 * L)))
        if Hp * B * 2 * L > PSUM_F:
            PPS = nl.ndarray((D, Hp, B * 2 * L), dtype=f32, buffer=nl.sbuf)
            for k in range(NBK):
                b0, nb = k * BPB, min(BPB, B - k * BPB)
                for h in range(Hp):
                    o = h * BPB * 2 * L
                    nisa.tensor_copy(dst=PPS[:, h, b0 * 2 * L:(b0 + nb) * 2 * L], src=PB[k][:, o:o + nb * 2 * L],
                                     engine=act)
            PPV = PPS.reshape((D, Hp, B, 2 * L))

            def pp_col(c):
                return PPV[:, :, :, c]

        # ================= dot products per (K head, request), replicated, expanded to the V heads
        PR = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.sbuf)
        for i, (kind, s, t) in enumerate(PAIRS):
            a1 = QN[:, :, :, t] if kind == "qk" else KN[:, :, :, s]
            a2 = KN[:, :, :, t] if kind in ("qk", "kk") else QN[:, :, :, t]
            nisa.tensor_tensor(dst=PR[:, i], data1=a1, data2=a2, op=nl.multiply, engine=pool)
        pdt = nl.ndarray((D, NPR, Kp, B), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pdt.reshape((D, NPR * Kp * B)), stationary=ones, moving=PR.reshape((D, NPR * Kp * B)))
        DT = nl.ndarray((D, NPR, Hp, B), dtype=f32, buffer=nl.sbuf)
        for kh in range(Kp):
            nisa.tensor_copy(dst=DT[:, :, kh * rep:(kh + 1) * rep, :],
                             src=pdt[:, :, kh, :].expand_dim(2).broadcast(2, rep), engine=act)

        # ================= u, o for every (head, request, token): [v, h, b] vector algebra
        U = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        O = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        A = []  # A_t
        DEC = {}  # D(t, s), s < t
        for t in range(L):
            at = AG[:, :, :, t]
            if t == 0:
                A.append(at)
            else:
                xa = new3()
                vt(xa, A[t - 1], at, nl.multiply)
                A.append(xa)
                for s in range(t):
                    if s == t - 1:
                        DEC[(t, s)] = at
                    else:
                        ya = new3()
                        vt(ya, DEC[(t - 1, s)], at, nl.multiply)
                        DEC[(t, s)] = ya
        for t in range(L):
            w = new3()
            vt(w, A[t], pp_col(2 * t), nl.multiply)  # A_t S0^T k_t
            for s in range(t):
                c = new3()
                vt(c, DEC[(t, s)], DT[:, pidx[("kk", s, t)]], nl.multiply)
                cu = new3()
                vt(cu, c, U[:, :, :, s], nl.multiply)
                w2 = new3()
                vt(w2, w, cu, nl.add)
                w = w2
            vmw = new3()
            vt(vmw, Y[:, 2 * Kp:2 * Kp + Hp, :, t], w, nl.subtract)  # v_t - (..)
            vt(U[:, :, :, t], vmw, BETA[:, :, :, t], nl.multiply)
        for t in range(L):
            o = new3()
            vt(o, A[t], pp_col(2 * t + 1), nl.multiply)  # A_t S0^T q_t
            for s in range(t):
                c2 = new3()
                vt(c2, DEC[(t, s)], DT[:, pidx[("kq", s, t)]], nl.multiply)
                cu2 = new3()
                vt(cu2, c2, U[:, :, :, s], nl.multiply)
                o2 = new3()
                vt(o2, o, cu2, nl.add)
                o = o2
            qu = new3()
            vt(qu, DT[:, pidx[("qk", t, t)]], U[:, :, :, t], nl.multiply)
            vt(O[:, :, :, t], o, qu, nl.add)

        # ================= this step's record (k_t, u_t, a_t) -> the slot's pending row
        PDn = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=PDn[:, :, 0:Kp * L].reshape((D, B, Kp, L)), src=KN.permute((0, 2, 1, 3)), engine=pool)
        nisa.tensor_copy(dst=PDn[:, :, Kp * L:(Kp + Hp) * L].reshape((D, B, Hp, L)), src=U.permute((0, 2, 1, 3)),
                         engine=pool)
        nisa.tensor_copy(dst=PDn[:, :, (Kp + Hp) * L:PW].reshape((D, B, Hp, L)), src=AG.permute((0, 2, 1, 3)),
                         engine=pool)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PDn[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq)

        # ================= gated RMSNorm (o rounded to bf16 first, as torch) -> yh^T [v, h, b, t] bf16
        Ob = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=Ob, src=O, engine=pool)
        osq = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=osq, op=nl.square, data=Ob)
        pms = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pms.reshape((D, Hp * N)), stationary=ones, moving=osq.reshape((D, Hp * N)))
        mse = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=pms, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS, engine=vec)
        rs = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        y1 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y1, data1=Ob, data2=rs, op=nl.multiply, engine=vec)
        y2 = nl.ndarray((D, Hp, B, L), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=y2, data=y1, op0=nl.multiply, operand0=AX[:, 0:1], engine=vec)
        yb = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=yb, data1=y2, data2=SG, op=nl.multiply, engine=vec)

        # ================= out_proj: swap yh^T halves, program p's output columns over all HV heads
        if nprog > 1:
            ybp = nl.ndarray((D, Hp, B, L), dtype=bf16, buffer=nl.sbuf)
            nisa.sendrecv(src=yb, dst=ybp, send_to_rank=(1 - pid), recv_from_rank=(1 - pid), pipe_id=0)
        obanks = [(c0, min(PSUM_F, HO - c0)) for c0 in range(0, HO, PSUM_F)]
        PO = [nl.ndarray((N, PSUM_F), dtype=f32, buffer=nl.psum) for _ in obanks]
        for g in range(HV):
            gp, gl = g // Hp, g % Hp
            src = yb if (nprog == 1 or gp == pid) else ybp
            for j, (c0, cw) in enumerate(obanks):
                nisa.nc_matmul(dst=PO[j][0:N, 0:cw], stationary=src[:, gl].reshape((D, N)),
                               moving=WO[:, g * HO + c0:g * HO + c0 + cw], accumulate=(g > 0))
        osb = nl.ndarray((N, HO), dtype=bf16, buffer=nl.sbuf)
        for j, (c0, cw) in enumerate(obanks):
            nisa.tensor_copy(dst=osb[0:N, c0:c0 + cw], src=PO[j][0:N, 0:cw], engine=act)
        nisa.dma_copy(dst=part[0:N, pid * HO:(pid + 1) * HO], src=osb, dge_mode=st)
        return part

    gdn_core_tkg.__name__ = gdn_core_tkg.__qualname__ = kernel_name(variant)
    return gdn_core_tkg


CORE_KERNELS = {v: make_core_kernel(v) for v in CORE_VARIANTS}
gdn_core_tkg = CORE_KERNELS["g1"]


def floor_name(variant: str) -> str:
    return "gdn_dma_floor_tkg" if variant == "g1" else f"gdn_dma_floor_{variant}_tkg"


def make_floor_kernel(variant: str = "g1"):
    """gdn_dma_floor_tkg (same signature as gdn_core_tkg): only the DMAs of variant's kernel, in its queue scheme and
    issue order (offset tables, x, every in_proj chunk, the per-request state / record / window reads, the constants,
    the out_proj chunks, then the S_in / window / record write-backs and the partial), without compute and without the
    in_proj ring's gating. Live sink: column j of the partial's program block holds rows 0..r-1 of column 0 of the
    j-th loaded tile (`floor_layout`); the write-backs store the S_base rows and records unchanged and zero windows.
    The bandwidth floor of the variant's DMA set (the b | a broadcast and the programs' yh^T swap are left out)."""
    wq, lay, late, _ = CORE_VARIANTS[variant]

    def gdn_dma_floor_tkg(x, wi, wo, conv_rows, ssm_rows, pend_rows, conv_cm, aux, slots, crd, cwr, sel):
        N, H = x.shape
        B = slots.shape[1]
        NA = aux.shape[1]
        HV = (NA - 1) // 2
        CT = conv_cm.shape[1]
        C = CT * D
        HK = (C - HV * D) // (2 * D)
        L = N // B
        W6 = NTAP + L
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        pid = nl.program_id(0) if nl.program_ndim() else 0
        rep = HV // HK
        Kp = HK // nprog
        Hp = Kp * rep
        h0 = pid * Hp
        NTL = 2 * Kp + Hp
        CP = NTL * D
        KH = H // D
        WP = (NTL + Hp) * D + 2 * Hp
        HO = H // nprog
        PW = (Kp + 2 * Hp) * L
        kernel_assert(KH + HV + 2 * B + 5 <= HO and N <= D, "gdn_dma_floor_tkg: sink columns")
        f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
        vec, pool = nisa.engine.vector, nisa.engine.gpsimd
        sp, aq = nisa.engine.sync, nisa.engine.scalar
        hw = nisa.dge_mode.hwdge
        st = nisa.dge_mode.none
        cdt = conv_rows.dtype
        part = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)
        osb = nl.ndarray((N, HO), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=osb, value=0.0, engine=pool)
        col = [0]

        def sink(src, rows):  # column 0 of rows 0..r-1 of a loaded tile -> the next sink column
            r = min(N, rows)
            j = col[0]
            nisa.tensor_copy(dst=osb[0:r, j:j + 1], src=src[0:r, 0:1], engine=vec)
            col[0] = j + 1

        def offsets(tab):
            t = nl.ndarray((1, B), dtype=i32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=tab, dge_mode=hw, engine=sp)
            out = []
            for b in range(B):
                ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=t[0:1, b:b + 1], engine=vec)
                out.append(ob)
            return out

        offs = offsets(slots)
        ords = offsets(crd)
        owr = offsets(cwr)
        x_sb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x, dge_mode=st)
        WQ = {"st": (None,), "hw2": (sp, aq), "hw3": (None, sp, aq)}[wq]

        def wdma(dst, src, i):
            q = WQ[i % len(WQ)]
            if q is None:
                nisa.dma_copy(dst=dst, src=src, dge_mode=st)
            else:
                nisa.dma_copy(dst=dst, src=src, dge_mode=hw, engine=q)

        ssm_ap = (dict(pattern=[[Hp * D, D], [D, Hp], [1, D]], offset=pid * D * Hp * D) if lay == "pkhv" else
                  dict(pattern=[[D, D], [D * D, Hp], [1, D]], offset=h0 * D * D))
        SB0 = []
        PD = nl.ndarray((D, B, PW), dtype=f32, buffer=nl.sbuf)
        CS = nl.ndarray((B * NTAP, CP), dtype=cdt, buffer=nl.sbuf)

        def load_states():
            for b in range(B):
                sb = nl.ndarray((D, Hp, D), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=sb, src=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)
                SB0.append(sb)
                nisa.dma_copy(dst=PD[:, b, :], src=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW,
                                                                scalar_offset=offs[b], indirect_dim=0),
                              dge_mode=hw, engine=aq if b % 2 == 0 else sp)
                nisa.dma_copy(dst=CS[b * NTAP:(b + 1) * NTAP, :],
                              src=conv_rows.ap(pattern=[[C, NTAP], [1, CP]], offset=pid * CP, scalar_offset=ords[b],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp if b % 2 == 0 else aq)

        if not late:
            load_states()
        WI = []
        for kc in range(KH):
            t = nl.ndarray((D, WP), dtype=bf16, buffer=nl.sbuf)
            wdma(t, wi[pid, :, kc * WP:(kc + 1) * WP], kc)
            WI.append(t)
        if late:
            load_states()
        SEL = nl.ndarray((D, B, L + 1), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=SEL, src=sel.ap(pattern=[[0, D], [L + 1, B], [1, L + 1]], offset=0), dge_mode=st)
        WC = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=WC, src=conv_cm[:, pid * NTL:(pid + 1) * NTL, :], dge_mode=st)
        AX = nl.ndarray((D, NA), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=AX, src=aux, dge_mode=st)
        WO = nl.ndarray((D, HV * HO), dtype=bf16, buffer=nl.sbuf)
        for g in range(HV):
            wdma(WO[:, g * HO:(g + 1) * HO], wo[pid, :, g * HO:(g + 1) * HO], KH + g)
        # sink: wi chunks, wo chunks, S_base rows, records, windows, constants (floor_layout)
        for kc in range(KH):
            sink(WI[kc], D)
        for g in range(HV):
            sink(WO[:, g * HO:g * HO + 1], D)
        for b in range(B):
            sink(SB0[b][:, 0, :], D)
        for b in range(B):
            sink(PD[:, b, :], D)
        sink(CS, B * NTAP)
        sink(SEL[:, 0, :], D)
        sink(WC[:, 0, :], D)
        sink(AX, D)
        sink(x_sb, N)
        # write-backs: S_base rows and records unchanged, zero windows, the partial
        for b in range(B):
            nisa.dma_copy(dst=ssm_rows.ap(**ssm_ap, scalar_offset=offs[b], indirect_dim=0),
                          src=SB0[b], dge_mode=hw, engine=sp if (b % 2 == 0 or wq == "st") else aq)
        NSt = nl.ndarray((B * W6, CP), dtype=cdt, buffer=nl.sbuf)
        nisa.memset(dst=NSt, value=0.0, engine=pool)
        for b in range(B):
            nisa.dma_copy(dst=conv_rows.ap(pattern=[[C, W6], [1, CP]], offset=pid * CP, scalar_offset=owr[b],
                                           indirect_dim=0),
                          src=NSt[b * W6:(b + 1) * W6, :], dge_mode=hw, engine=aq if b % 2 == 0 else sp)
        for b in range(B):
            nisa.dma_copy(dst=pend_rows.ap(pattern=[[PW, D], [1, PW]], offset=pid * D * PW, scalar_offset=offs[b],
                                           indirect_dim=0),
                          src=PD[:, b, :], dge_mode=hw, engine=sp if b % 2 == 0 else aq)
        nisa.dma_copy(dst=part[0:N, pid * HO:(pid + 1) * HO], src=osb, dge_mode=st)
        return part

    gdn_dma_floor_tkg.__name__ = gdn_dma_floor_tkg.__qualname__ = floor_name(variant)
    return gdn_dma_floor_tkg


FLOOR_KERNELS = {v: make_floor_kernel(v) for v in ("g1", "d2", "d2e", "d2h", "d3")}
