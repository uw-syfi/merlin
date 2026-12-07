"""FLUX-3 action chunk step as ONE NKI kernel, built around flux3_block (plan 2).

torch-neuronx launches an nki.jit kernel on a trn2 LNC=2 logical core as two SPMD programs
(one per physical core; nl.program_id is a Python int at trace time). The DiT blocks
(flux3_block.joint_block / mode_block) split their work over both programs and synchronise
with core barriers on shared HBM. The small phases (preamble, embeddings, final layers,
CFG + UniPC) run on program 0 only, followed by a barrier on the tensors they wrote.

Phases:
  1. weight preparation: each program transposes its own output half of every joint layer
     ([in, out/2]) once per call into its private stack (rebuilt from the current weights on
     every call; the block runs in half-weights mode on it); likewise the leading per-step
     video / action mode layers (MSTACK) into private half stacks; the other mode layers (and
     any joint layers beyond JSTACK) are transposed per use, each program its own output half
     into a private single-layer buffer (no barrier)
  2. preamble (both programs; txt_in, the modulation linears, split between them):
     txt_in for both contexts, video_cond / action_cond embeddings,
     time MLP, adaLN modulations (BF16 [stream, 3, D] per step), final-layer tables
  3. conditioning mode stacks (txt per context, video_cond, action_cond): once per call
  per denoise step (runtime loop):
  4. (program 0) model inputs = UniPC combination of noise and past velocities -> embeddings
  5. video / action mode stacks, once per step (shared by both CFG passes)
  6. assemble the joint sequences of both CFG passes; 28 joint layers (runtime loops), each
     running both passes back to back so a per-step transpose serves two blocks
  7. final layers -> per-pass velocities
  8. (program 0) CFG combine -> velocity history
  9. (program 0) outputs = UniPC combination; actions / action_scale
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import torch
import nki.language as nl

import flux3_block as fb
from flux3_consts import STREAMS, cdiv
from flux3_kernel import (BF16, F32, hv, hv_bcast, linear, ln_modulate, pe_transpose, tloop,
                          to_bt)

WEIGHT_NAMES = ("emb_video", "emb_video_cond", "emb_action", "emb_action_cond", "txt_in", "time_in1",
                "time_in2", "early_mod", "single_mod",
                "mode_wq", "mode_wk", "mode_wv", "mode_wo", "mode_mlp_in", "mode_mlp_out",
                "mode_q_norm", "mode_k_norm",
                "single_wq", "single_wk", "single_wv", "single_wo", "single_mlp_in", "single_mlp_out",
                "single_q_norm", "single_k_norm",
                "final_mod_video", "final_video", "final_mod_action", "final_action")
INPUT_NAMES = ("text", "null_text", "video_cond", "state", "video_noise", "action_noise")
CONST_NAMES = ("coef", "tft", "cosT", "sinS")
ARG_NAMES = WEIGHT_NAMES + INPUT_NAMES + CONST_NAMES

# (name, rows R, cols C) of the torch-layout [out=R, in=C] block weights
# joint layers whose transposed weights are kept for the whole call (the rest are transposed per
# denoise step). Each program keeps only its own half of every transposed weight (the output
# columns its share of the block reads: own heads, own MLP features, own output columns) in a
# private (nl.hbm) stack it fills and reads itself, so no barrier or cross-core traffic is
# involved and the stack costs 0.114 GB per layer per program: all 28 layers fit.
JSTACK = 28

# per-step mode streams -> how many of their leading mode layers are kept for the whole call
# (filled once per call from the current weights, read by every denoise step), as private
# per-program half stacks [K, in, out/2] like the joint stack (0.123 GB per layer in total). The
# other mode layers are transposed per use into the private single-layer half buffers (PH). Video 5 + action
# 5 loads since the per-step final-layer tables (FTAB, 0.3 GB per program) are gone (plan 18).
MSTACK = {"video": 5, "action": 5}

BLOCK_WEIGHTS = (("wq", "D", "D"), ("wk", "D", "D"), ("wv", "D", "D"), ("mlp_in", "2F", "D"),
                 ("wo", "D", "D"), ("mlp_out", "D", "F"))
# tensor parallelism: (name, rows, cols) of a rank's torch-layout slice (see shard_weights);
# "Dl" = D / tp (the rank's heads), "Fl" = F / tp (its MLP features)
BLOCK_WEIGHTS_TP = (("wq", "Dl", "D"), ("wk", "Dl", "D"), ("wv", "Dl", "D"), ("mlp_in", "2Fl", "D"),
                    ("wo", "D", "Dl"), ("mlp_out", "D", "Fl"))


TG = 4         # 128x128 blocks per PSUM tile / per PSUM->SBUF copy
G_SMALL = 12   # row tiles per group when C <= 3072
G_LARGE = 6   # row tiles per group when C > 3072


def transpose_layer(w2d, src_r0, R, C, wT2d, dst_off, nprog, pid, RS=None):
    """Rows [src_r0, src_r0 + R) of torch-layout w2d [*, C] (one layer) -> wT2d viewed flat,
    element offset dst_off: wT[c, r] = w[r, c] ([C, RS] row-major, RS = R by default). Row
    tiles are split over the programs and handled G at a time, so each output row segment is
    G*128 contiguous elements; the caller barriers on wT2d before use (nprog=1: one program
    does all R rows, e.g. into its own private buffer)."""
    RS = R if RS is None else RS
    ntile = R // 128
    per = cdiv(ntile, nprog)
    lo, hi = pid * per, min(ntile, (pid + 1) * per)
    CT = C // 128
    RW = wT2d.shape[1]
    tg = TG
    while CT % tg:  # tensor parallelism: C = 768 (6 tiles)
        tg -= 1
    G = G_SMALL if C <= 3072 else G_LARGE
    while (hi - lo) % G:
        G -= 1

    def body(it):
        i0 = lo + it * G
        o_sb = nl.ndarray((128, CT, G * 128), dtype=BF16, buffer=nl.sbuf)
        for g in range(G):
            w_sb = nl.ndarray((128, C), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w_sb, src=hv(w2d, src_r0 + (i0 + g) * 128, 0, 128, C))
            for c0 in range(0, CT, tg):
                ps = nl.ndarray((128, tg, 128), dtype=BF16, buffer=nl.psum)
                for k in range(tg):
                    nisa.nc_transpose(dst=ps[:, k, :], data=w_sb[:, (c0 + k) * 128:(c0 + k + 1) * 128],
                                      engine=nisa.engine.tensor)
                eng = nisa.engine.vector if (c0 // tg + g) % 2 == 0 else nisa.engine.scalar
                nisa.tensor_copy(dst=o_sb[:, c0:c0 + tg, g * 128:(g + 1) * 128], src=ps, engine=eng)
        pat = [[RS, 128], [128 * RS, CT], [1, G * 128]]
        off = dst_off + i0 * 128
        if isinstance(off, int):
            dst = wT2d.ap(pattern=pat, offset=off)
        else:
            dst = wT2d.ap(pattern=pat, offset=0, scalar_offset=off, indirect_dim=1)
        nisa.dma_copy(dst=dst, src=o_sb)

    assert RW == RS or (wT2d.shape[0] * RW) % (C * RS) == 0
    niter = (hi - lo) // G
    if niter == 1:
        body(0)
    elif niter > 1:
        nl.fori_loop(0, niter, body)


def make_step_kernel(g, tp=1):
    """tp > 1: the kernel of one rank of a tp-rank tensor-parallel group (one LNC=2 logical core
    per rank, collectives over ReplicaGroup [0, tp)), taking that rank's weight slices
    (shard_weights). Every rank runs the same program: the DiT blocks split heads / MLP features
    over the ranks and all-reduce the out-projection partials; everything else (preamble,
    embeddings, final layers, CFG, UniPC) runs replicated on every rank."""
    D, F, NH, HD = g.D, g.F, g.NH, g.HD
    MD, SD, STEPS = g.mode_depth, g.single_depth, g.steps
    CV, CA = g.C_V, g.C_A
    VR, AR = g.VR, g.AR
    R = g.R
    MR = R
    moff, joff, n = g.moff, g.joff, g.n
    JN = g.JN
    TPAD = 8
    ns = len(STREAMS)
    sidx = {m: i for i, m in enumerate(STREAMS)}
    dims = {"D": D, "F": F, "2F": 2 * F, "Dl": D // tp, "Fl": F // tp, "2Fl": 2 * F // tp}
    BW = BLOCK_WEIGHTS_TP if tp > 1 else BLOCK_WEIGHTS
    FL = F // tp
    rg = None
    if tp > 1:
        from nki.collectives import ReplicaGroup
        rg = ReplicaGroup([list(range(tp))])

    def kernel(*args):
        A = dict(zip(ARG_NAMES, args))
        nprog, pid = nl.num_programs(), nl.program_id(0)
        lead = pid == 0

        def bar(*ts):
            for t in ts:
                fb._barrier(t, nprog)

        def flat(name, rows):
            t = A[name]
            return t.reshape((rows, t.shape[-1]))

        WM = {nm: flat("mode_" + nm, ns * MD * dims[r]) for nm, r, c in BW}
        WJ = {nm: flat("single_" + nm, SD * dims[r]) for nm, r, c in BW}
        mqn = A["mode_q_norm"].reshape((ns * MD, HD))
        mkn = A["mode_k_norm"].reshape((ns * MD, HD))
        early = flat("early_mod", ns * 3 * D)
        single = flat("single_mod", ns * 3 * D)
        coef, tft, cosT, sinS = A["coef"], A["tft"], A["cosT"], A["sinS"]
        state2 = A["state"].reshape((1, CA))

        # ---- outputs ----
        actions = nl.ndarray((n["action"], CA), dtype=F32, buffer=nl.shared_hbm)
        video_latent = nl.ndarray((n["video"], CV), dtype=F32, buffer=nl.shared_hbm)

        # ---- shared scratch (allocated identically by both programs) ----
        SH = nl.shared_hbm
        PRIV = nl.hbm
        # Scratch read and written only by the small phases, which both programs run redundantly:
        # private per program (nl.hbm), so a leading program can never overwrite data the other
        # program is still reading when a buffer is reused (INBT for both text contexts, CBT and
        # FBT for video then action, ...). Shared HBM holds only what the two-program blocks read.
        # per-use layers (conditioning mode streams; any mode / joint layers not stacked): this
        # program's output columns of the layer, transposed into a private single-layer half
        # buffer [1, in, out/2] (layout as WJT) with its q/k norm scales. Private: no barrier
        # and no cross-core hazard; reuse by the next layer is ordered within the program.
        PH = {nm: nl.ndarray((1, dims[c], dims[r] // nprog), dtype=BF16, buffer=PRIV)
              for nm, r, c in BW}
        PQN = nl.ndarray((1, HD), dtype=BF16, buffer=PRIV)
        PKN = nl.ndarray((1, HD), dtype=BF16, buffer=PRIV)
        # joint layers' weights transposed once per call into private per-program half stacks
        # [KJ, in, out/2] (out/2 = this program's output columns; mlp_in: own gate | own up
        # columns). Rebuilt from the current weights on every call; nothing persists across calls.
        # Private: each program writes and reads only its own stack (no cross-core hazard).
        KJ = min(SD, JSTACK)
        WJT = {nm: nl.ndarray((KJ, dims[c], dims[r] // nprog), dtype=BF16, buffer=PRIV)
               for nm, r, c in BW}
        # per-call mode stacks (plan 13): MWS[m][nm] [K, in, out/2] = this program's output
        # columns of stream m's first K = MSTACK[m] mode layers, transposed (layout as WJT).
        # Rebuilt from the current weights on every call. Private: each program fills and reads only its own
        # stack, as do its q/k norm-scale copies [MD, HD] (no cross-core hazard, no barrier).
        MSK = {m: min(MD, k) for m, k in MSTACK.items() if k > 0}
        MWS = {m: {nm: nl.ndarray((K, dims[c], dims[r] // nprog), dtype=BF16, buffer=PRIV)
                   for nm, r, c in BW} for m, K in MSK.items()}
        MQS = {m: nl.ndarray((MD, HD), dtype=BF16, buffer=PRIV) for m in MSK}
        MKS = {m: nl.ndarray((MD, HD), dtype=BF16, buffer=PRIV) for m in MSK}
        blk = {"xmT": nl.ndarray((D, JN), dtype=BF16, buffer=SH),
               "qT": nl.ndarray((D, JN), dtype=BF16, buffer=SH),
               "kT": nl.ndarray((D, JN), dtype=BF16, buffer=SH),
               "v_tok": nl.ndarray((JN, D), dtype=BF16, buffer=SH),
               "attnT": nl.ndarray((D, JN), dtype=BF16, buffer=SH),
               "hT": nl.ndarray((F, JN), dtype=BF16, buffer=SH)}
        XMB = nl.ndarray((MR, D), dtype=BF16, buffer=SH)      # mode-layout tokens (padded streams)
        # joint tokens of both CFG passes in ONE tensor: pass ci owns rows [ci*R, ci*R + R)
        # (rows >= ci*R + JN: padding). One tensor, so a barrier on XJB after each joint block
        # orders the next block (other pass, same shared block scratch) after this one: each
        # block's x_out writes are data-chained after all its scratch reads, and the next
        # block's scratch writes after its phase-1 reads of x.
        XJB = nl.ndarray((2 * R, D), dtype=BF16, buffer=SH)
        XJS = [XJB[ci * R:ci * R + JN, :] for ci in range(2)]
        MODA = nl.ndarray(((STEPS + 1) * 2 * ns * 3, D), dtype=BF16, buffer=PRIV)   # all adaLN rows
        MODJ = nl.ndarray((ns, 3, D), dtype=BF16, buffer=SH)                     # this step, joint
        MODM = {m: nl.ndarray((1, 3, D), dtype=BF16, buffer=SH) for m in STREAMS}  # mode, per stream
        INBT = nl.ndarray((2 * 128, g.CTX), dtype=BF16, buffer=PRIV)   # BT tiles: null_text, text
        CBT = nl.ndarray((VR, 128), dtype=BF16, buffer=PRIV)
        H1BT = nl.ndarray((128, D), dtype=BF16, buffer=PRIV)
        SVBT = nl.ndarray((128, D), dtype=BF16, buffer=PRIV)
        # adaLN / final-layer modulation rows: each program computes its share (one stack / one
        # final layer) into shared HBM, barrier, then both read all of it (written once per call)
        MODV = nl.ndarray((2 * ns * TPAD, 3 * D), dtype=F32, buffer=SH)
        FMODV = nl.ndarray((2 * TPAD, 2 * D), dtype=F32, buffer=SH)
        FBT = nl.ndarray((VR, D), dtype=BF16, buffer=PRIV)
        # per-pass velocities: pass ci's final layers run on program ci (nprog = 2) into shared
        # HBM, barrier, then both programs CFG-combine (rewritten every step: the end-of-step
        # barrier orders the next step's writes after this step's reads)
        VELP_V = nl.ndarray((2 * VR, CV), dtype=F32, buffer=SH)
        VELP_A = nl.ndarray((2 * AR, CA), dtype=F32, buffer=SH)
        VEL_V = nl.ndarray((STEPS * VR, CV), dtype=F32, buffer=PRIV)
        VEL_A = nl.ndarray((STEPS * AR, CA), dtype=F32, buffer=PRIV)
        NOISE_V = nl.ndarray((VR, CV), dtype=F32, buffer=PRIV)
        NOISE_A = nl.ndarray((AR, CA), dtype=F32, buffer=PRIV)
        STG = nl.ndarray((1, CA), dtype=F32, buffer=PRIV)

        # ===================== 2. preamble (program 0) ======================================
        def store_rows(dst, r0, ncols, dtype):
            def epi(t, nb, pss):
                y = nl.ndarray((128, ncols), dtype=dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y, src=pss[0])
                nisa.dma_copy(dst=hv(dst, r0 + t * 128, nb * ncols, 128, ncols), src=y)
            return epi

        if True:  # both programs (identical control flow is required; same values written)
            zv = nl.ndarray((128, CV), dtype=F32, buffer=nl.sbuf)
            nisa.memset(dst=zv, value=0.0)
            for r0 in range(0, STEPS * VR, 128):
                nisa.dma_copy(dst=VEL_V[r0:r0 + 128, :], src=zv)
            for r0 in range(0, VR, 128):
                nisa.dma_copy(dst=NOISE_V[r0:r0 + 128, :], src=zv)
            for r0 in range(0, STEPS * AR, 128):
                nisa.dma_copy(dst=VEL_A[r0:r0 + 128, :], src=zv[:, 0:CA])
            nisa.dma_copy(dst=NOISE_A[0:AR, :], src=zv[0:AR, 0:CA])
            for r0 in range(0, n["video"], 128):
                m = min(128, n["video"] - r0)
                tv = nl.ndarray((128, CV), dtype=F32, buffer=nl.sbuf)
                nisa.dma_copy(dst=tv[0:m, :], src=A["video_noise"][r0:r0 + m, :])
                nisa.dma_copy(dst=NOISE_V[r0:r0 + m, :], src=tv[0:m, :])
            ta = nl.ndarray((128, CA), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ta[0:n["action"], :], src=A["action_noise"])
            nisa.dma_copy(dst=NOISE_A[0:n["action"], :], src=ta[0:n["action"], :])

            # text projections -> mode-layout token rows (BF16): both contexts in one pass over
            # txt_in (token tile ci = context ci; XMB rows txt1 = txt0 + 128), each program
            # its half of the output columns (XMB is shared; barrier on XMB below)
            for ci, name in enumerate(("null_text", "text")):
                to_bt(A[name], 0, g.LTXT, g.CTX, INBT, ci * 128)
            Dh = D // nprog
            c0 = pid * Dh

            def txt_epi(t, nb, pss):
                y = nl.ndarray((128, 128), dtype=BF16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y, src=pss[0])
                nisa.dma_copy(dst=hv(XMB, moff["txt0"] + t * 128, c0 + nb * 128, 128, 128), src=y)
            assert moff["txt1"] == moff["txt0"] + 128
            linear([(INBT, 0, g.CTX)], [[(A["txt_in"], c0)]], 128, Dh // 128, 2, txt_epi)
            to_bt(A["video_cond"], 0, n["video_cond"], CV, CBT, 0)
            linear([(CBT, 0, CV)], [[(A["emb_video_cond"], 0)]], 512, D // 512, cdiv(n["video_cond"], 128),
                   store_rows(XMB, moff["video_cond"], 512, BF16))
            st = nl.ndarray((1, CA), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=st, src=state2)
            stb = nl.ndarray((1, CA), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=stb, data=st, op0=nl.multiply, operand0=g.action_scale)
            nisa.dma_copy(dst=STG, src=stb)
            to_bt(STG, 0, 1, CA, CBT, 0)
            linear([(CBT, 0, CA)], [[(A["emb_action_cond"], 0)]], 512, D // 512, 1,
                   store_rows(XMB, moff["action_cond"], 512, BF16))

            # time MLP on the time rows (ticks, then t = 0)
            def time1_epi(t, nb, pss):
                h = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
                nisa.activation(dst=h, op=nl.silu, data=pss[0])
                ht = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
                for c in range(4):
                    pe_transpose(ht[:, c * 128:(c + 1) * 128], h[:, c * 128:(c + 1) * 128], 128, 128)
                nisa.dma_copy(dst=hv(H1BT, 0, nb * 512, 128, 512), src=ht)
            linear([(tft, 0, 256)], [[(A["time_in1"], 0)]], 512, D // 512, 1, time1_epi)

            def time2_epi(t, nb, pss):
                vb = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vb, src=pss[0])
                h = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
                nisa.activation(dst=h, op=nl.silu, data=vb)
                ht = nl.ndarray((128, 512), dtype=BF16, buffer=nl.sbuf)
                for c in range(4):
                    pe_transpose(ht[:, c * 128:(c + 1) * 128], h[:, c * 128:(c + 1) * 128], 128, 128)
                nisa.dma_copy(dst=hv(SVBT, 0, nb * 512, 128, 512), src=ht)
            linear([(H1BT, 0, D)], [[(A["time_in2"], 0)]], 512, D // 512, 1, time2_epi)

            # adaLN modulations: MODV[(stack*ns + stream)*TPAD + time_row, 3D] FP32
            for stack, Wmod in enumerate((early, single)):
                if nprog > 1 and stack % nprog != pid:
                    continue  # the other program's stack

                def mod_stream(si, stack=stack, Wmod=Wmod):
                    def epi(t, nb, pss):
                        y = nl.ndarray((128, 512), dtype=F32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=y[0:TPAD, :], src=pss[0][0:TPAD, :])
                        nisa.dma_copy(dst=hv(MODV, (stack * ns + si) * TPAD, nb * 512, TPAD, 512),
                                      src=y[0:TPAD, :])
                    linear([(SVBT, 0, D)], [[(Wmod, si * 3 * D)]], 512, 3 * D // 512, 1, epi)
                nl.fori_loop(0, ns, mod_stream)
            for fi, name in enumerate(("final_mod_video", "final_mod_action")):
                if nprog > 1 and fi % nprog != pid:
                    continue  # the other program's final layer

                def epi(t, nb, pss, fi=fi):
                    y = nl.ndarray((128, 512), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=y[0:TPAD, :], src=pss[0][0:TPAD, :])
                    nisa.dma_copy(dst=hv(FMODV, fi * TPAD, nb * 512, TPAD, 512), src=y[0:TPAD, :])
                linear([(SVBT, 0, D)], [[(A[name], 0)]], 512, 2 * D // 512, 1, epi)

        bar(MODV, FMODV)  # both programs' modulation rows before anyone reads them
        if True:  # both programs
            # BF16 adaLN rows: MODA[((trow*2 + stack)*ns + stream)*3 + kind, D]
            for trow in range(STEPS + 1):
                for stack in range(2):
                    for si in range(ns):
                        mrow = nl.ndarray((1, 3 * D), dtype=F32, buffer=nl.sbuf)
                        r = (stack * ns + si) * TPAD + trow
                        nisa.dma_copy(dst=mrow, src=MODV[r:r + 1, :])
                        mb = nl.ndarray((1, 3 * D), dtype=BF16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=mb, src=mrow)
                        o = ((trow * 2 + stack) * ns + si) * 3
                        nisa.dma_copy(dst=MODA[o:o + 3, :].reshape((1, 3 * D)), src=mb)
            # conditioning streams' mode adaLN (t = 0 row)
            for m in ("txt", "video_cond", "action_cond"):
                o = ((STEPS * 2 + 0) * ns + sidx[m]) * 3
                nisa.dma_copy(dst=MODM[m].reshape((3, D)), src=MODA[o:o + 3, :])
        bar(XMB)
        for m in ("txt", "video_cond", "action_cond"):
            bar(MODM[m])

        # ===================== joint weight stacks, once per call ===========================
        def fill_half(W, li, dstk, k):
            """This program's output rows of torch-layout layer li of W (mlp_in: its gate rows,
            then its up rows), transposed by this program alone into layer k of its private
            half stack dstk[nm] [K, in, out/nprog]."""
            for nm, r, c in BW:
                Rr, Cc = dims[r], dims[c]
                Rh = Rr // nprog
                K = dstk[nm].shape[0]
                dst = dstk[nm].reshape((K * Cc, Rh))
                if nm == "mlp_in":
                    Fh = FL // nprog
                    for part in range(2):
                        transpose_layer(W[nm], li * Rr + part * FL + pid * Fh, Fh, Cc, dst,
                                        k * (Cc * Rh) + part * Fh, 1, 0, RS=Rh)
                else:
                    transpose_layer(W[nm], li * Rr + pid * Rh, Rh, Cc, dst, k * (Cc * Rh), 1, 0)

        def prep_half(W, qn2d, kn2d, li):
            """Layer li of a torch-layout stack -> this program's private half buffers PH and
            norm scales PQN / PKN (no barrier: private)."""
            fill_half(W, li, PH, 0)
            nb_ = nl.ndarray((2, HD), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=nb_[0:1, :], src=hv(qn2d, li, 0, 1, HD))
            nisa.dma_copy(dst=nb_[1:2, :], src=hv(kn2d, li, 0, 1, HD))
            nisa.dma_copy(dst=PQN, src=nb_[0:1, :])
            nisa.dma_copy(dst=PKN, src=nb_[1:2, :])

        def fill_joint(l):
            fill_half(WJ, l, WJT, l)
        if KJ > 0:
            nl.fori_loop(0, KJ, fill_joint)

        # ===================== per-call mode stacks (video / action mode layers) ============
        for m, K in MSK.items():  # layer d of stream m into its stack
            def fill_mode(d, m=m):
                fill_half(WM, sidx[m] * MD + d, MWS[m], d)
            nl.fori_loop(0, K, fill_mode)
        for m in MSK:  # private norm-scale copies (rows si*MD .. si*MD + MD of the stacks)
            si = sidx[m]
            nb_ = nl.ndarray((MD, 2, HD), dtype=BF16, buffer=nl.sbuf)
            nisa.dma_copy(dst=nb_[:, 0, :], src=mqn[si * MD:si * MD + MD, :])
            nisa.dma_copy(dst=nb_[:, 1, :], src=mkn[si * MD:si * MD + MD, :])
            nisa.dma_copy(dst=MQS[m], src=nb_[:, 0, :])
            nisa.dma_copy(dst=MKS[m], src=nb_[:, 1, :])

        # ===================== mode stacks ==================================================
        def mode_stack(m, *rows0s):
            """Stream m's MD mode layers on each token block XMB[rows0:rows0 + n[m]] of rows0s
            (txt: both contexts), depth by depth, so a per-use weight transpose serves every
            block of that depth."""
            si = sidx[m]
            xs = [XMB[r0:r0 + n[m], :] for r0 in rows0s]
            cs = cosT[:, joff[m]:joff[m] + n[m]]
            sn = sinS[:, joff[m]:joff[m] + n[m]]
            scratch = (blk["xmT"], blk["qT"], blk["kT"], blk["v_tok"], blk["attnT"], blk["hT"])
            K = MSK.get(m, 0)

            def depth_stacked(d):  # weights from this program's per-call half stack
                W = MWS[m]
                for x in xs:
                    # = fb.mode_block(..., depth=d) in half-weights mode
                    fb.joint_block(x, x, MODM[m], W["wq"], W["wk"], W["wv"], W["mlp_in"], W["wo"],
                                   W["mlp_out"], MQS[m], MKS[m], cs, sn, (n[m],), *scratch,
                                   layer=d, half=nprog > 1, tp=tp, rg=rg)
                    # the next block (same shared scratch) after both programs' block: its
                    # x_out writes are data-chained after all its scratch reads
                    bar(XMB)

            def depth_prep(d):  # weights transposed for this use (shared by all blocks of rows0s)
                prep_half(WM, mqn, mkn, si * MD + d)
                for x in xs:
                    fb.joint_block(x, x, MODM[m], PH["wq"], PH["wk"], PH["wv"], PH["mlp_in"], PH["wo"],
                                   PH["mlp_out"], PQN, PKN, cs, sn, (n[m],), *scratch,
                                   layer=0, half=nprog > 1, tp=tp, rg=rg)
                    bar(XMB)  # the next block's shared scratch writes after this block
            if K > 0:
                nl.fori_loop(0, K, depth_stacked)
            if K < MD:
                nl.fori_loop(K, MD, depth_prep)

        # 3. conditioning streams, once per call (txt: both contexts per transposed layer)
        mode_stack("txt", moff["txt0"], moff["txt1"])
        mode_stack("video_cond", moff["video_cond"])
        mode_stack("action_cond", moff["action_cond"])

        # ===================== denoising steps ==============================================
        def combine(s_row, t, NOISE, VEL, rows_per, C, acc):
            cf = nl.ndarray((128, 8), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cf, src=hv(coef, s_row * 128, 0, 128, 8))
            x = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=hv(NOISE, t * 128, 0, 128, C))
            nisa.tensor_scalar(dst=acc, data=x, op0=nl.multiply, operand0=cf[:, 0:1])
            for j in range(STEPS):
                v = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.dma_copy(dst=v, src=hv(VEL, j * rows_per + t * 128, 0, 128, C))
                nisa.scalar_tensor_tensor(dst=acc, data=v, op0=nl.multiply, operand0=cf[:, 1 + j:2 + j],
                                          op1=nl.add, operand1=acc)

        def embed_samples(s, NOISE, VEL, rows_per, C, ntiles, emb, dst_r0, split=False):
            """split: each program embeds its contiguous share of the token tiles (XMB is
            shared; the caller barriers on XMB)."""
            t0 = 0
            if split and nprog > 1:
                per = cdiv(ntiles, nprog)
                t0 = pid * per
                ntiles = min(ntiles, t0 + per) - t0

            def body(t):
                acc = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                combine(s, t0 + t, NOISE, VEL, rows_per, C, acc)
                xb = nl.ndarray((128, C), dtype=BF16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=xb, src=acc)
                xt = nl.ndarray((128, 128), dtype=BF16, buffer=nl.sbuf)
                pe_transpose(xt[0:C, :], xb, 128, C)
                nisa.dma_copy(dst=hv(CBT, (t0 + t) * 128, 0, C, 128), src=xt[0:C, :])
            if ntiles > 0:
                tloop(ntiles, body)
                linear([(CBT, t0 * 128, C)], [[(emb, 0)]], 512, D // 512, ntiles,
                       store_rows(XMB, dst_r0 + t0 * 128, 512, BF16))

        def final_layer(XJr0, ntiles, s, Wf, C, VELP, rows_per, ci, fi):
            # (shift, scale) = FMODV row fi*TPAD + s, columns [0, D) / [D, 2D), every token
            ln_modulate(XJB, ci * R + XJr0, ntiles, D, FMODV, 0, 0, FBT, 0, bcast=(fi * TPAD + s, 0, D))

            def epi(t, nb, pss):
                y = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y, src=pss[0])
                nisa.dma_copy(dst=hv(VELP, ci * rows_per + t * 128, 0, 128, C), src=y)
            linear([(FBT, 0, D)], [[(Wf, 0)]], C, 1, ntiles, epi)

        def cfg_combine(s, VELP, VEL, rows_per, C, ntiles, gscale):
            def body(t):
                a = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                b = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.dma_copy(dst=a, src=hv(VELP, t * 128, 0, 128, C))
                nisa.dma_copy(dst=b, src=hv(VELP, rows_per + t * 128, 0, 128, C))
                d = nl.ndarray((128, C), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=d, data1=b, data2=a, op=nl.subtract)
                nisa.scalar_tensor_tensor(dst=d, data=d, op0=nl.multiply, operand0=gscale, op1=nl.add, operand1=a)
                nisa.dma_copy(dst=hv(VEL, s * rows_per + t * 128, 0, 128, C), src=d)
            tloop(ntiles, body)

        VT, AT = VR // 128, AR // 128

        def step(s):
            if True:  # both programs (identical control flow is required; same values written)
                # 4. model inputs (BF16 at the model boundary) -> content embeddings
                embed_samples(s, NOISE_V, VEL_V, VR, CV, VT, A["emb_video"], moff["video"], split=True)
                embed_samples(s, NOISE_A, VEL_A, AR, CA, AT, A["emb_action"], moff["action"])
                # this step's adaLN rows
                mb = nl.ndarray((ns * 3, D), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=mb, src=hv(MODA, (s * 2 + 1) * ns * 3, 0, ns * 3, D))
                tj = nl.ndarray((ns * 3, D), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=tj, src=hv(MODA, (STEPS * 2 + 1) * ns * 3, 0, ns * 3, D))
                # joint: video / action rows from this step's tick, the rest from t = 0
                for si, m in enumerate(STREAMS):
                    src = mb if m in ("video", "action") else tj
                    nisa.dma_copy(dst=MODJ[si], src=src[si * 3:si * 3 + 3, :])
                mm = nl.ndarray((ns * 3, D), dtype=BF16, buffer=nl.sbuf)
                nisa.dma_copy(dst=mm, src=hv(MODA, (s * 2 + 0) * ns * 3, 0, ns * 3, D))
                for m in ("video", "action"):
                    si = sidx[m]
                    nisa.dma_copy(dst=MODM[m].reshape((3, D)), src=mm[si * 3:si * 3 + 3, :])
            bar(XMB, MODJ, MODM["video"], MODM["action"])
            # 5. video / action mode stacks, shared by both CFG passes
            mode_stack("video", moff["video"])
            mode_stack("action", moff["action"])

            # 6. assemble the joint sequences of both CFG passes: txt of the pass's context, then
            # the content streams. Both passes then go through each joint layer back to back, so
            # each layer's weights are prepared once per step (or once per call: stacked layers).
            for ci in range(2):  # pass ci's rows copied by program ci % nprog (XJB is shared)
                if nprog > 1 and ci % nprog != pid:
                    continue
                for m in STREAMS:
                    src_r0 = ci * 128 + moff["txt0"] if m == "txt" else moff[m]
                    for r0 in range(0, n[m], 512):
                        rr = min(512, n[m] - r0)
                        nisa.dma_copy(dst=XJB[ci * R + joff[m] + r0:ci * R + joff[m] + r0 + rr, :],
                                      src=hv(XMB, src_r0 + r0, 0, rr, D))
            bar(XJB)
            lengths = tuple(n[m] for m in STREAMS)

            def joint(ci, W, qn, kn, layer):
                fb.joint_block(XJS[ci], XJS[ci], MODJ, W["wq"], W["wk"], W["wv"], W["mlp_in"], W["wo"],
                               W["mlp_out"], qn, kn, cosT, sinS, lengths, blk["xmT"], blk["qT"],
                               blk["kT"], blk["v_tok"], blk["attnT"], blk["hT"], layer=layer,
                               half=nprog > 1, tp=tp, rg=rg)
                bar(XJB)

            def layer_stacked(l):  # weights from the per-call transposed stack
                for ci in range(2):
                    joint(ci, WJT, A["single_q_norm"], A["single_k_norm"], l)

            def layer_prep(l):     # weights transposed for this use (shared by both passes)
                prep_half(WJ, A["single_q_norm"], A["single_k_norm"], l)
                for ci in range(2):
                    joint(ci, PH, PQN, PKN, 0)
            if KJ > 0:
                nl.fori_loop(0, KJ, layer_stacked)
            if KJ < SD:
                nl.fori_loop(KJ, SD, layer_prep)
            # 7. final layers -> each pass's velocities
            for ci in range(2):  # pass ci on program ci % nprog
                if nprog > 1 and ci % nprog != pid:
                    continue
                final_layer(joff["video"], VT, s, A["final_video"], CV, VELP_V, VR, ci, 0)
                final_layer(joff["action"], AT, s, A["final_action"], CA, VELP_A, AR, ci, 1)
            bar(VELP_V, VELP_A)
            # 8. CFG combine -> velocity history
            if True:  # both programs (identical control flow is required; same values written)
                cfg_combine(s, VELP_V, VEL_V, VR, CV, VT, g.g_video)
                cfg_combine(s, VELP_A, VEL_A, AR, CA, AT, g.g_action)
            # both programs past this step's last reads before the next step rewrites them:
            # XMB rows (embeddings), MODJ / MODM video, action (read by the joint / mode blocks)
            # and XJB (read by the final layers of both programs, rewritten by the assembly)
            bar(XMB, MODJ, MODM["video"], MODM["action"], XJB, VELP_V, VELP_A)

        nl.fori_loop(0, STEPS, step)

        # ===================== 9. outputs (program 0) =======================================
        if True:  # both programs (identical control flow is required; same values written)
            for t in range(VT):
                acc = nl.ndarray((128, CV), dtype=F32, buffer=nl.sbuf)
                combine(STEPS, t, NOISE_V, VEL_V, VR, CV, acc)
                m = min(128, n["video"] - t * 128)
                nisa.dma_copy(dst=video_latent[t * 128:t * 128 + m, :], src=acc[0:m, :])
            acc = nl.ndarray((128, CA), dtype=F32, buffer=nl.sbuf)
            combine(STEPS, 0, NOISE_A, VEL_A, AR, CA, acc)
            res = nl.ndarray((128, CA), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=res, data=acc, op0=nl.multiply, operand0=1.0 / g.action_scale)
            nisa.dma_copy(dst=actions, src=res[0:n["action"], :])
        bar(actions, video_latent)
        return actions, video_latent

    return kernel


def jit_step_kernel(g, tp=1):
    k = make_step_kernel(g, tp)

    def flux3_step2(emb_video, emb_video_cond, emb_action, emb_action_cond, txt_in, time_in1, time_in2,
                    early_mod, single_mod, mode_wq, mode_wk, mode_wv, mode_wo, mode_mlp_in, mode_mlp_out,
                    mode_q_norm, mode_k_norm, single_wq, single_wk, single_wv, single_wo, single_mlp_in,
                    single_mlp_out, single_q_norm, single_k_norm, final_mod_video, final_video,
                    final_mod_action, final_action, text, null_text, video_cond, state, video_noise,
                    action_noise, coef, tft, cosT, sinS):
        return k(emb_video, emb_video_cond, emb_action, emb_action_cond, txt_in, time_in1, time_in2,
                 early_mod, single_mod, mode_wq, mode_wk, mode_wv, mode_wo, mode_mlp_in, mode_mlp_out,
                 mode_q_norm, mode_k_norm, single_wq, single_wk, single_wv, single_wo, single_mlp_in,
                 single_mlp_out, single_q_norm, single_k_norm, final_mod_video, final_video,
                 final_mod_action, final_action, text, null_text, video_cond, state, video_noise,
                 action_noise, coef, tft, cosT, sinS)

    return nki.jit(flux3_step2)


SHARDED_NAMES = tuple(f"{pre}_{nm}" for pre in ("mode", "single")
                      for nm in ("wq", "wk", "wv", "wo", "mlp_in", "mlp_out"))


def shard_weight(name: str, w: "torch.Tensor", rank: int, tp: int) -> "torch.Tensor":
    """This rank's slice of one torch-layout DiT block weight stack ([..., out, in]): wq / wk / wv
    rows and wo columns of heads [rank * NH/tp, (rank+1) * NH/tp); mlp_in gate rows then up rows,
    and mlp_out columns, of MLP features [rank * F/tp, (rank+1) * F/tp). Other names: unchanged."""
    if tp == 1 or name not in SHARDED_NAMES:
        return w
    nm = name.split("_", 1)[1]
    if nm in ("wq", "wk", "wv"):
        n = w.shape[-2] // tp
        return w[..., rank * n:(rank + 1) * n, :].contiguous()
    if nm in ("wo", "mlp_out"):
        n = w.shape[-1] // tp
        return w[..., :, rank * n:(rank + 1) * n].contiguous()
    F = w.shape[-2] // 2  # mlp_in: gate rows [0, F), up rows [F, 2F)
    n = F // tp
    return torch.cat((w[..., rank * n:(rank + 1) * n, :], w[..., F + rank * n:F + (rank + 1) * n, :]),
                     dim=-2).contiguous()


def shard_weights(values: dict, rank: int, tp: int) -> dict:
    """shard_weight applied to every entry of `values`."""
    return {k: shard_weight(k, v, rank, tp) for k, v in values.items()}
