"""Plan 22 stage 1: the prefill KDA front as one NKI kernel -- the causal depthwise conv (fp32, torch's tap order),
SiLU and the new conv state of one token block, from the in-projection output. Plain function: the caller applies
`nki.jit` and launches it on the LNC2 grid (`[2]`); program p owns the channels [s C + p C/2, s C + (p + 1) C/2) of
each of q | k | v (s = 0, 1, 2), i.e. the same heads as the core kernel's program p.

`kda_front_tkg(yin, convst, conv_w, ctl, sel)` -> (y [T, 3C] fp32, new_conv [3, 3C] bf16)

    yin     [T, 3C + Hl + 256] bf16  the in-projection output (only the q | k | v columns are read); T a multiple of 128
    convst  [3, 3C] bf16             the incoming conv state (the last 3 raw q | k | v rows before this block)
    conv_w  [4, 3C] fp32             the depthwise taps (tap-major, `kda.shard_kda`'s "conv")
    ctl     [1, 1] int32             max(nv - 3, 0): the first yin row of the scalar-offset state read (<= T - 3)
    sel     [6, 3] bf16              0/1 one-hot, sel[k, i] = (k == min(nv, 3) + i) (built by `kda.front_kernel_args`)

    y[t]     = SiLU(((w0 x[t-3] + w1 x[t-2]) + w2 x[t-1]) + w3 x[t]) in fp32, x = [convst; yin q|k|v] (torch's
               `kda._in_conv` order: each product rounded to fp32, then added left to right)
    new_conv = full[nv .. nv + 2] of full = [convst; yin q|k|v] (an exact select, bitwise the torch one-hot)

Layout: blocked tokens. Partition p owns tokens [R p, R p + R), R = T / 128, so the conv along tokens is a free-axis
shift: one DMA per slab loads [128, R + 3, SL] bf16 rows Rp - 3 .. Rp + R - 1 (partition 0's 3 halo rows come from
convst), the 4 taps are fp32 VectorE tensor_tensor ops with the tap weights broadcast over the R rows, SiLU on ScalarE,
one DMA of y per slab (R rows of SL fp32 per partition).

Tap weights on every partition: conv_w's slab columns are loaded to partition 0, split into three bf16 parts
(x1 + x2 + x3 == x exactly, as `mhc_nki._split3`) and broadcast by K=1 ones matmuls into fp32 PSUM (exact: one
non-zero product per output, the three parts summed exactly) -- no stride-0 partition DMA (NOTES.md device-safety
rules) and no load-time key.

New conv state: a 6-row stage [convst rows 0..2; yin rows ra .. ra + 2], ra = ctl = max(nv - 3, 0), read by ONE
scalar-offset HWDGE DMA from the 2-D yin view (`indirect_dim=0`, the decode kernels' device-proven form), then
new_conv[i] = stage[min(nv, 3) + i] by an exact 0/1 bf16 matmul (one non-zero term per output; fp32 PSUM, bf16 copy):
nv >= 3 gives yin rows nv - 3 + i, nv < 3 gives full rows nv + i of [convst; yin 0..2]. It replaces the [3, 3 + T]
one-hot matmul of the torch front (~0.14 ms per region).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
KCONV = 4
NHALO = KCONV - 1
SL_MAX = 512  # slab width (channels): one fp32 PSUM bank for the weight broadcast
ELEMS_MAX = 8192  # R x SL fp32 elements per slab tile (32 KiB per partition)


def front_slab(T: int, Cs: int) -> int:
    """The slab width for T tokens and Cs channels per program per q|k|v segment."""
    R = T // PMAX
    sl = min(Cs, SL_MAX)
    while sl > 64 and (R * sl > ELEMS_MAX or Cs % sl):
        sl //= 2
    return sl


def kda_front_tkg(yin, convst, conv_w, ctl, sel):
    T, W = yin.shape
    C3 = conv_w.shape[1]
    C = C3 // 3
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(tuple(conv_w.shape) == (KCONV, C3) and tuple(convst.shape) == (NHALO, C3) and W >= C3,
                  f"kda_front_tkg shapes: yin {tuple(yin.shape)}, convst {tuple(convst.shape)}, "
                  f"conv_w {tuple(conv_w.shape)}")
    kernel_assert(tuple(ctl.shape) == (1, 1) and tuple(sel.shape) == (2 * NHALO, NHALO),
                  f"kda_front_tkg ctl {tuple(ctl.shape)}, sel {tuple(sel.shape)}")
    kernel_assert(T % PMAX == 0 and T >= PMAX, f"kda_front_tkg needs T a positive multiple of {PMAX}, got T={T}")
    kernel_assert(C % nprog == 0, f"kda_front_tkg splits {C} channels per segment over {nprog} programs")
    R = T // PMAX
    kernel_assert(R >= NHALO, f"kda_front_tkg needs >= {NHALO} tokens per partition, got {R}")
    Cs = C // nprog
    SL = front_slab(T, Cs)
    kernel_assert(Cs % SL == 0, f"kda_front_tkg slab {SL} does not divide {Cs}")
    NB = Cs // SL
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act = nisa.engine.vector, nisa.engine.scalar
    hw = nisa.dge_mode.hwdge
    sp = nisa.engine.sync

    y = nl.ndarray((T, C3), dtype=f32, buffer=nl.shared_hbm)
    new_conv = nl.ndarray((NHALO, C3), dtype=bf16, buffer=nl.shared_hbm)

    # ---- constants: ones for the weight broadcast, the state-row offset and selector
    ones = nl.ndarray((1, PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    c_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=c_sb, src=ctl.ap(pattern=[[1, 1], [1, 1]], offset=0))
    off = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off, src=c_sb[0:1, 0:1])  # a dedicated offset tile (the decode kernels' device-proven form)
    sel_sb = nl.ndarray((2 * NHALO, NHALO), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_sb, src=sel.ap(pattern=[[NHALO, 2 * NHALO], [1, NHALO]], offset=0))

    for s in range(3):
        for b in range(NB):
            col = s * C + pid * Cs + b * SL

            # ---- the window: partition p holds rows R p - 3 .. R p + R - 1 (partition 0's halo = convst)
            xin = nl.ndarray((PMAX, R + NHALO, SL), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xin[1:PMAX, :, :], src=yin.ap(pattern=[[R * W, PMAX - 1], [W, R + NHALO], [1, SL]],
                                                            offset=(R - NHALO) * W + col))
            nisa.dma_copy(dst=xin[0:1, 0:NHALO, :], src=convst.ap(pattern=[[NHALO * C3, 1], [C3, NHALO], [1, SL]],
                                                                  offset=col))
            nisa.dma_copy(dst=xin[0:1, NHALO:R + NHALO, :], src=yin.ap(pattern=[[R * W, 1], [W, R], [1, SL]],
                                                                       offset=col))

            # ---- the slab's tap weights on every partition (exact: bf16 split + K=1 ones matmuls)
            w0 = nl.ndarray((1, KCONV, SL), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=w0, src=conv_w.ap(pattern=[[KCONV * C3, 1], [C3, KCONV], [1, SL]], offset=col))
            wp = [nl.ndarray((1, KCONV, SL), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
            wr = nl.ndarray((1, KCONV, SL), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wp[0], src=w0, engine=vec)
            nisa.tensor_tensor(dst=wr, data1=w0, data2=wp[0], op=nl.subtract, engine=vec)
            nisa.tensor_copy(dst=wp[1], src=wr, engine=vec)
            nisa.tensor_tensor(dst=wp[2], data1=wr, data2=wp[1], op=nl.subtract, engine=vec)
            wt = nl.ndarray((PMAX, KCONV, SL), dtype=f32, buffer=nl.sbuf)
            for j in range(KCONV):
                pw = nl.ndarray((PMAX, SL), dtype=f32, buffer=nl.psum)
                for q in range(3):
                    nisa.nc_matmul(dst=pw, stationary=ones, moving=wp[q][0:1, j, :], accumulate=(q > 0))
                nisa.tensor_copy(dst=wt[:, j, :], src=pw, engine=act)

            # ---- causal conv in fp32, torch's order ((w0 x0 + w1 x1) + w2 x2) + w3 x3, then SiLU (ScalarE)
            acc = nl.ndarray((PMAX, R, SL), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=acc, data1=xin[:, 0:R, :], data2=wt[:, 0, :].expand_dim(1).broadcast(1, R),
                               op=nl.multiply, engine=vec)
            for j in range(1, KCONV):
                pj = nl.ndarray((PMAX, R, SL), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=pj, data1=xin[:, j:j + R, :], data2=wt[:, j, :].expand_dim(1).broadcast(1, R),
                                   op=nl.multiply, engine=vec)
                acc2 = nl.ndarray((PMAX, R, SL), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=acc2, data1=acc, data2=pj, op=nl.add, engine=vec)
                acc = acc2
            ys = nl.ndarray((PMAX, R, SL), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=ys, op=nl.silu, data=acc)
            nisa.dma_copy(dst=y.ap(pattern=[[R * C3, PMAX], [C3, R], [1, SL]], offset=col), src=ys)

            # ---- the new conv state: [convst; yin rows ra .. ra + 2] then the exact one-hot select of 3 rows
            st = nl.ndarray((2 * NHALO, SL), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=st[0:NHALO, :], src=convst.ap(pattern=[[C3, NHALO], [1, SL]], offset=col))
            nisa.dma_copy(dst=st[NHALO:2 * NHALO, :],
                          src=yin.ap(pattern=[[W, NHALO], [1, SL]], offset=col, scalar_offset=off, indirect_dim=0),
                          dge_mode=hw, engine=sp)
            pc = nl.ndarray((NHALO, SL), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pc, stationary=sel_sb, moving=st)
            cb = nl.ndarray((NHALO, SL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cb, src=pc, engine=vec)
            nisa.dma_copy(dst=new_conv.ap(pattern=[[C3, NHALO], [1, SL]], offset=col), src=cb)

    return y, new_conv


TT = 128  # tokens per TensorE transpose tile
CT = 128  # channels per partition tile (channel-major)
PB = 1024  # bf16 PSUM columns per bank (2 KiB)


def kda_front_tkg_cm(yin, convst, conv_w, ctl, sel):
    """Plan 22 iteration 2: `kda_front_tkg` channel-major (same arguments, outputs and math).

    Per program and per 512-channel slab: one token-major DMA of the slab's rows [128 tok, T/128, 512] bf16, bit-exact
    bf16 TensorE transposes to channel-major [128 ch, T] in PSUM, copied (ScalarE) behind the 3 halo columns of the
    incoming state; then per 128-channel tile with the taps as per-partition scalars: acc = x0 w0 (ScalarE
    tensor_scalar), acc = (x_j w_j) + acc for j = 1..3 (VectorE scalar_tensor_tensor: the product rounded to fp32,
    then the add, torch's order); fp32 TensorE transposes back to token-major PSUM and SiLU on ScalarE on the way out
    of PSUM; one y DMA per group of token tiles. The new conv state as `kda_front_tkg`."""
    T, W = yin.shape
    C3 = conv_w.shape[1]
    C = C3 // 3
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(tuple(conv_w.shape) == (KCONV, C3) and tuple(convst.shape) == (NHALO, C3) and W >= C3,
                  f"kda_front_tkg_cm shapes: yin {tuple(yin.shape)}, convst {tuple(convst.shape)}")
    kernel_assert(tuple(ctl.shape) == (1, 1) and tuple(sel.shape) == (2 * NHALO, NHALO), "kda_front_tkg_cm ctl / sel")
    kernel_assert(T % PB == 0 and T >= PB, f"kda_front_tkg_cm needs T a positive multiple of {PB}, got T={T}")
    kernel_assert(C % (nprog * CT) == 0, f"kda_front_tkg_cm: {C} channels per segment over {nprog} programs")
    Cs = C // nprog
    SL = min(Cs, SL_MAX)
    kernel_assert(Cs % SL == 0 and SL % CT == 0, f"kda_front_tkg_cm slab {SL} vs {Cs}")
    NB = Cs // SL
    NQ = SL // CT  # channel tiles per slab
    NT = T // TT  # token tiles
    NH = T // PB  # PSUM banks of the bf16 channel-major body
    GT = 4  # token tiles per y store group
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    hw = nisa.dge_mode.hwdge
    sp = nisa.engine.sync

    y = nl.ndarray((T, C3), dtype=f32, buffer=nl.shared_hbm)
    new_conv = nl.ndarray((NHALO, C3), dtype=bf16, buffer=nl.shared_hbm)

    c_sb = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=c_sb, src=ctl.ap(pattern=[[1, 1], [1, 1]], offset=0))
    off = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=off, src=c_sb[0:1, 0:1])
    sel_sb = nl.ndarray((2 * NHALO, NHALO), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_sb, src=sel.ap(pattern=[[NHALO, 2 * NHALO], [1, NHALO]], offset=0))

    for s in range(3):
        for b in range(NB):
            col = s * C + pid * Cs + b * SL
            # ---- the slab's rows token-major, the taps and the halo channel-major
            xt = nl.ndarray((TT, NT, SL), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xt, src=yin.ap(pattern=[[W, TT], [TT * W, NT], [1, SL]], offset=col))
            wc = nl.ndarray((CT, NQ, KCONV), dtype=f32, buffer=nl.sbuf)  # [ch, tile, tap]
            nisa.dma_copy(dst=wc, src=conv_w.ap(pattern=[[1, CT], [CT, NQ], [C3, KCONV]], offset=col))
            hal = nl.ndarray((NHALO, SL), dtype=bf16, buffer=nl.sbuf)  # the incoming state's slab, token-major
            nisa.dma_copy(dst=hal, src=convst.ap(pattern=[[C3, NHALO], [1, SL]], offset=col))
            accs = []
            for q in range(NQ):
                xs = nl.ndarray((CT, NHALO + T), dtype=bf16, buffer=nl.sbuf)  # [ch, token - (-3)]
                ph = nl.ndarray((CT, 2 * NHALO), dtype=bf16, buffer=nl.psum)  # (even width: 4-byte PSUM rows)
                nisa.nc_transpose(dst=ph[:, 0:NHALO], data=hal[:, q * CT:(q + 1) * CT], engine=tens)
                nisa.tensor_copy(dst=xs[:, 0:NHALO], src=ph[:, 0:NHALO], engine=vec)
                for h in range(NH):
                    pt = nl.ndarray((CT, PB), dtype=bf16, buffer=nl.psum)
                    for i in range(PB // TT):
                        t = h * (PB // TT) + i
                        nisa.nc_transpose(dst=pt[:, i * TT:(i + 1) * TT], data=xt[:, t, q * CT:(q + 1) * CT],
                                          engine=tens)
                    nisa.tensor_copy(dst=xs[:, NHALO + h * PB:NHALO + (h + 1) * PB], src=pt, engine=act)
                # ---- causal conv, torch's order ((w0 x0 + w1 x1) + w2 x2) + w3 x3, fp32
                acc = nl.ndarray((CT, T), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=acc, data=xs[:, 0:T], op0=nl.multiply, operand0=wc[:, q, 0:1], engine=act)
                for j in range(1, KCONV):  # in place (one fp32 tile per channel tile)
                    nisa.scalar_tensor_tensor(dst=acc, data=xs[:, j:j + T], op0=nl.multiply, operand0=wc[:, q, j:j + 1],
                                              op1=nl.add, operand1=acc)
                accs.append(acc)
            # ---- back to token-major (fp32 transposes, exact), SiLU out of PSUM, y stores per group of token tiles
            for g0 in range(0, NT, GT):
                ys = nl.ndarray((TT, GT, SL), dtype=f32, buffer=nl.sbuf)
                for gi in range(GT):
                    t = g0 + gi
                    po = nl.ndarray((TT, SL), dtype=f32, buffer=nl.psum)
                    for q in range(NQ):
                        nisa.nc_transpose(dst=po[:, q * CT:(q + 1) * CT], data=accs[q][:, t * TT:(t + 1) * TT],
                                          engine=tens)
                    nisa.activation(dst=ys[:, gi, :], op=nl.silu, data=po)
                nisa.dma_copy(dst=y.ap(pattern=[[C3, TT], [TT * C3, GT], [1, SL]], offset=g0 * TT * C3 + col), src=ys)

            # ---- the new conv state (as kda_front_tkg)
            st = nl.ndarray((2 * NHALO, SL), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=st[0:NHALO, :], src=convst.ap(pattern=[[C3, NHALO], [1, SL]], offset=col))
            nisa.dma_copy(dst=st[NHALO:2 * NHALO, :],
                          src=yin.ap(pattern=[[W, NHALO], [1, SL]], offset=col, scalar_offset=off, indirect_dim=0),
                          dge_mode=hw, engine=sp)
            pc = nl.ndarray((NHALO, SL), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pc, stationary=sel_sb, moving=st)
            cb = nl.ndarray((NHALO, SL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cb, src=pc, engine=vec)
            nisa.dma_copy(dst=new_conv.ap(pattern=[[C3, NHALO], [1, SL]], offset=col), src=cb)

    return y, new_conv
