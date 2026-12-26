"""The routed MoE in 1/32 slices (rank r holds 64 features of EVERY expert), for the 32-rank study (bench/tp32_gate.py).

    python -m merlin.serving.glm5_flash.bench.tp32_slice      (the numerics check, NKI simulator on the CPU)

Question: is reading a slice of every active expert cheaper than whole experts on their owners? Result: no. SIMULATED, a
slice costs 1.8-3.1 us per expert, against 1.49 us for the same bytes of a whole item (measured on the device).
Numerics, simulated on the CPU with synthetic FP8 experts, 32 rows: the 32 slices' sum is within 3.3e-5 (relative) of the
whole experts' fp32 output, for both kernels. Not checked: real weights, a device. The simulator warns about the item-local
kernel's PSUM accumulation across batches, which would need a device check first.

Two kernels: `make(pipe)` runs every distinct expert of the step once on all M rows; `slice32_loc_tkg` gives an item <= 4
rows of its own.

Slice row (per partition): gu 32 kb x 128 (g 64 | u 64) fp8 | dn 16 x 128 fp8 (partition (c, i), c < 2 halves of the
output, i < 64) | gs 32 fp32 | ds 32 fp32 = 6400 bytes. Per item: 32 gate|up matmuls (moving x^T [128, M]), the block
scales, one transpose, the clamped SwiGLU, one transpose, 16 down matmuls (moving [128, 2 M]), scales, accumulate.
The item count is static (the caller's worst case).
"""

import nki
import nki.isa as nisa
import nki.language as nl

PM = 128
F = 64
ROWB32 = 32 * PM + 16 * PM + 4 * (32 + 32)


def slice32_body(x, tab, ids, aff, pipe):
    """pipe % 10: items in flight; pipe // 10: 0 the kernel, 1 no weight reload, 2 the weight reads alone (cost splits).
    x [M, 4096] bf16, tab [E, 128 * ROWB32] u8, ids [1, NI] i32, aff [M, NI] fp32 -> [2, 128, 32 M] fp32."""
    M, H = x.shape
    NI = ids.shape[1]
    KB, NO = H // PM, H // (2 * PM)
    np_, p = nl.num_programs(0), nl.program_id(0)
    NJ = NI // np_
    u8, fp8, f32, bf16, i32 = nl.uint8, nl.float8_e4m3, nl.float32, nl.bfloat16, nl.int32
    V, T, G, S = nisa.engine.vector, nisa.engine.tensor, nisa.engine.gpsimd, nisa.engine.scalar
    hw, sp = nisa.dge_mode.hwdge, nisa.engine.sync
    NB = 8
    reload, dma_only, pipe = pipe // 10 != 1, pipe // 10 == 2, pipe % 10
    parts = nl.ndarray((np_, PM, 32 * M), dtype=f32, buffer=nl.shared_hbm)
    id_sb = nl.ndarray((1, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=id_sb, src=ids.ap(pattern=[[NI, 1], [np_, NJ]], offset=p))
    ring = nl.ndarray((PM, NB, ROWB32), dtype=u8, buffer=nl.sbuf)

    def load(j):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=id_sb[0:1, j:j + 1], engine=S)
        nisa.dma_copy(dst=ring[:, j % NB, :], src=tab.ap(pattern=[[ROWB32, PM], [1, ROWB32]], offset=0,
                                                         scalar_offset=ob, indirect_dim=0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else S)

    for j in range(min(NB, NJ)):
        load(j)
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((PM, KB, M), dtype=bf16, buffer=nl.sbuf)
    MP = M + M % 2
    for kb in range(KB):
        pt = nl.ndarray((PM, MP), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt[:, 0:M], data=x_sb[:, kb * PM:(kb + 1) * PM], engine=T)
        nisa.tensor_copy(dst=xT[:, kb], src=pt[:, 0:M], engine=S)
    aff_sb = nl.ndarray((M, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=aff_sb, src=aff.ap(pattern=[[NI, M], [np_, NJ]], offset=p))
    one = nl.ndarray((PM, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    qm = nl.ndarray((PM, 2), dtype=bf16, buffer=nl.sbuf)  # [(c, i), c'] = (c == c')
    nisa.affine_select(dst=qm[:, 0:1], pattern=[[0, 1]], channel_multiplier=-1, on_true_tile=one[:, 0:1],
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=F - 1)
    nisa.affine_select(dst=qm[:, 1:2], pattern=[[0, 1]], channel_multiplier=1, on_true_tile=one[:, 1:2],
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=-F)
    acc = nl.ndarray((PM, NO, 2, M), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0, engine=G)
    KC = min(KB, 512 // M)  # k-blocks per PSUM bank
    KC = max(c for c in (1, 2, 4, 8, 16, 32) if c <= KC)
    MC = max(c for c in (1, 2, 4, 8, 16) if c * 2 * M <= 512)

    def gate(j):  # the gate|up matmuls -> PSUM tiles
        slot = ring[:, j % NB]
        out = []
        for c0 in range(0, KB, KC):
            pg = nl.ndarray((PM, KC, M), dtype=f32, buffer=nl.psum)
            for k in range(KC):
                nisa.nc_matmul(dst=pg[:, k], stationary=slot[:, (c0 + k) * PM:(c0 + k + 1) * PM].view(fp8),
                               moving=xT[:, c0 + k], accumulate=False)
            out.append(pg)
        return out

    def mid(j, pgs):  # scales, transposes, SwiGLU -> the block-diagonal moving tile
        slot = ring[:, j % NB]
        gs = slot[:, 48 * PM:48 * PM + 128].view(f32)
        gu = nl.ndarray((PM, M), dtype=f32, buffer=nl.sbuf)
        for i, pg in enumerate(pgs):
            tg = nl.ndarray((PM, KC, M), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tg, data1=pg, data2=gs[:, i * KC:(i + 1) * KC].expand_dim(2).broadcast(2, M),
                               op=nl.multiply, engine=V)
            rd = gu if i == 0 else nl.ndarray((PM, M), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rd, op=nl.add, data=tg.permute((0, 2, 1)), axis=2)
            if i:
                nisa.tensor_tensor(dst=gu, data1=gu, data2=rd, op=nl.add, engine=G)
        ptr = nl.ndarray((M, PM), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ptr, data=gu, engine=T)
        gg = nl.ndarray((M, F), dtype=f32, buffer=nl.sbuf)
        uu = nl.ndarray((M, F), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gg, data=ptr[:, 0:F], op0=nl.minimum, operand0=10.0, engine=V)
        nisa.tensor_scalar(dst=uu, data=ptr[:, F:2 * F], op0=nl.maximum, operand0=-10.0, op1=nl.minimum, operand1=10.0,
                           engine=V)
        nisa.activation(dst=gg, op=nl.silu, data=gg)
        nisa.tensor_tensor(dst=gg, data1=gg, data2=uu, op=nl.multiply, engine=V)
        h2 = nl.ndarray((M, 2, F), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=h2, data=gg.expand_dim(1).broadcast(1, 2), op0=nl.multiply, operand0=aff_sb[:, j:j + 1],
                           engine=V)
        ph = nl.ndarray((PM, MP), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=ph[:, 0:M], data=h2.reshape((M, PM)), engine=T)
        hb = nl.ndarray((PM, 2, M), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=hb, data1=ph[:, 0:M].expand_dim(1).broadcast(1, 2),
                           data2=qm.expand_dim(2).broadcast(2, M), op=nl.multiply, engine=V)
        return hb

    def down(j, hb):
        slot = ring[:, j % NB]
        out = []
        for m0 in range(0, NO, MC):
            pd = nl.ndarray((PM, MC, 2, M), dtype=f32, buffer=nl.psum)
            for m in range(MC):
                nisa.nc_matmul(dst=pd[:, m].reshape((PM, 2 * M)),
                               stationary=slot[:, (32 + m0 + m) * PM:(33 + m0 + m) * PM].view(fp8),
                               moving=hb.reshape((PM, 2 * M)), accumulate=False)
            out.append((m0, pd))
        return out

    def accum(j, pds):
        ds = ring[:, j % NB][:, 48 * PM + 128:ROWB32].view(f32)
        for m0, pd in pds:
            a = acc[:, m0:m0 + MC]
            td = nl.ndarray((PM, MC, 2, M), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=td, data1=pd, data2=ds.reshape((PM, NO, 2))[:, m0:m0 + MC].expand_dim(3).broadcast(3, M),
                               op=nl.multiply, engine=V)
            nisa.tensor_tensor(dst=a, data1=a, data2=td, op=nl.add, engine=V)
        if j + NB < NJ and reload:
            load(j + NB)

    # `pipe` items in flight: an item's gate|up matmuls run under the previous items' VectorE chains
    if dma_only:
        for j in range(NB, NJ):
            load(j)
        NJ = 1
    if not pipe:
        for j in range(NJ):
            accum(j, down(j, mid(j, gate(j))))
    else:
        g = {j: gate(j) for j in range(min(pipe, NJ))}
        for j in range(NJ):
            hb = mid(j, g.pop(j))
            if j + pipe < NJ:
                g[j + pipe] = gate(j + pipe)
            accum(j, down(j, hb))
    nisa.dma_copy(dst=parts.ap(pattern=[[32 * M, PM], [1, 32 * M]], offset=p * PM * 32 * M), src=acc)
    return parts


def make(pipe: int):
    def slice32_tkg(x, tab, ids, aff):
        return slice32_body(x, tab, ids, aff, pipe)

    slice32_tkg.__name__ = slice32_tkg.__qualname__ = f"slice32_p{pipe}_tkg"
    return slice32_tkg


def case(t, a):
    """s32:M:NI -> the region: the kernel and the LNC2 pair's sum."""
    import torch
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    M, NI, pipe = (*a, 0)[:3]
    k = wrap_nki(nki.jit(make(pipe)))

    def f(x, tab, ids, aff):
        return sum_parts(k[2](x, tab, ids, aff), M)

    return f, (t(M, 4096), t(290, 128 * ROWB32, d=torch.uint8), t(1, NI, d=torch.int32), t(M, NI, d=torch.float32))


TL = 4  # rows per item of the item-local kernel
WB = 8  # program items per batch (WB * TL slots <= 128)


def slice32_loc_tkg(x, tab, ids, gm, gt, aff):
    """The 1/32 slice with ITEM-LOCAL rows: item j serves <= TL rows. ids [1, NI] i32; gm [M, NI * TL]
    f32 one-hot (row m sits in slot t of item j), gt [NI * TL, M] f32 its transpose; aff [NI, TL] f32 (0 if empty). Per
    batch of WB program items: x's rows reach the slots by 32 matmuls with gm; every item's gate|up / down matmuls move
    TL columns; the batch's scaled partials are transposed and joined to the M row columns by matmuls with gt, summed in
    PSUM over the batches."""
    M, H = x.shape
    NI = ids.shape[1]
    KB, NO, T = H // PM, H // (2 * PM), TL
    np_, p = nl.num_programs(0), nl.program_id(0)
    NJ = NI // np_
    u8, fp8, f32, bf16, i32, u32 = nl.uint8, nl.float8_e4m3, nl.float32, nl.bfloat16, nl.int32, nl.uint32
    V, TE, G, S = nisa.engine.vector, nisa.engine.tensor, nisa.engine.gpsimd, nisa.engine.scalar
    hw, sp = nisa.dge_mode.hwdge, nisa.engine.sync
    NB = WB
    assert NJ % WB == 0, NJ
    parts = nl.ndarray((np_, PM, 32 * M), dtype=f32, buffer=nl.shared_hbm)
    id_sb = nl.ndarray((1, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=id_sb, src=ids.ap(pattern=[[NI, 1], [np_, NJ]], offset=p))
    ring = nl.ndarray((PM, NB, ROWB32), dtype=u8, buffer=nl.sbuf)

    def load(j):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=id_sb[0:1, j:j + 1], engine=S)
        nisa.dma_copy(dst=ring[:, j % NB, :], src=tab.ap(pattern=[[ROWB32, PM], [1, ROWB32]], offset=0,
                                                         scalar_offset=ob, indirect_dim=0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else S)

    for j in range(min(NB, NJ)):
        load(j)
    x_sb = nl.ndarray((M, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    # aff^T: slot t on partition t
    aff_sb = nl.ndarray((T, NJ), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=aff_sb, src=aff.ap(pattern=[[1, T], [np_ * T, NJ]], offset=p * T))
    NW = -(-NJ // WB)
    gm_sb = nl.ndarray((M, NW * WB * T), dtype=bf16, buffer=nl.sbuf)  # [m, (j, t)]
    gt_sb = nl.ndarray((WB * T, NW, M), dtype=f32, buffer=nl.sbuf)  # [(w, t), batch, m]
    nisa.dma_copy(dst=gm_sb.reshape((M, NW * WB, T)), src=gm.ap(pattern=[[NI * T, M], [np_ * T, NJ], [1, T]], offset=p * T))
    nisa.dma_copy(dst=gt_sb, src=gt.ap(pattern=[[M, WB * T], [WB * T * M, NW], [1, M]], offset=p * NW * WB * T * M))
    one = nl.ndarray((PM, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    qm = nl.ndarray((PM, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=qm[:, 0:1], pattern=[[0, 1]], channel_multiplier=-1, on_true_tile=one[:, 0:1],
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=F - 1)
    nisa.affine_select(dst=qm[:, 1:2], pattern=[[0, 1]], channel_multiplier=1, on_true_tile=one[:, 1:2],
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=-F)
    ps_out = [nl.ndarray((PM, 512), dtype=f32, buffer=nl.psum) for _ in range(-(-2 * NO * M // 512))]
    BB = 512 // M  # output blocks per PSUM bank

    def gather(b):
        xg = nl.ndarray((PM, KB, WB * T), dtype=bf16, buffer=nl.sbuf)
        for h in range(0, KB, 16):
            pt = nl.ndarray((PM, 16, WB * T), dtype=f32, buffer=nl.psum)
            for k in range(16):
                nisa.nc_matmul(dst=pt[:, k], stationary=x_sb[:, (h + k) * PM:(h + k + 1) * PM],
                               moving=gm_sb[:, b * WB * T:(b + 1) * WB * T], accumulate=False)
            nisa.tensor_copy(dst=xg[:, h:h + 16], src=pt, engine=S)
        return xg

    def gate(j, xg):
        w = j % WB
        pg = nl.ndarray((PM, KB, T), dtype=f32, buffer=nl.psum)
        for k in range(KB):
            nisa.nc_matmul(dst=pg[:, k], stationary=ring[:, j % NB, k * PM:(k + 1) * PM].view(fp8),
                           moving=xg[:, k, w * T:(w + 1) * T], accumulate=False)
        return pg

    def tail(j, pg, st):
        sb = ring[:, j % NB]
        gs = sb[:, 48 * PM:48 * PM + 128].view(f32)
        ds = sb[:, 48 * PM + 128:ROWB32].view(f32)
        tg = nl.ndarray((PM, KB, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tg, data1=pg, data2=gs.expand_dim(2).broadcast(2, T), op=nl.multiply, engine=V)
        gu = nl.ndarray((PM, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gu, op=nl.add, data=tg.permute((0, 2, 1)), axis=2)
        ptr = nl.ndarray((T, PM), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ptr, data=gu, engine=TE)
        gg = nl.ndarray((T, F), dtype=f32, buffer=nl.sbuf)
        uu = nl.ndarray((T, F), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=gg, data=ptr[:, 0:F], op0=nl.minimum, operand0=10.0, engine=V)
        nisa.tensor_scalar(dst=uu, data=ptr[:, F:2 * F], op0=nl.maximum, operand0=-10.0, op1=nl.minimum, operand1=10.0,
                           engine=V)
        nisa.activation(dst=gg, op=nl.silu, data=gg)
        nisa.tensor_tensor(dst=gg, data1=gg, data2=uu, op=nl.multiply, engine=V)
        h2 = nl.ndarray((T, 2, F), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=h2, data=gg.expand_dim(1).broadcast(1, 2), op0=nl.multiply, operand0=aff_sb[:, j:j + 1],
                           engine=V)
        ph = nl.ndarray((PM, T), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=ph, data=h2.reshape((T, PM)), engine=TE)
        hb = nl.ndarray((PM, 2, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=hb, data1=ph.expand_dim(1).broadcast(1, 2), data2=qm.expand_dim(2).broadcast(2, T),
                           op=nl.multiply, engine=V)
        pd = nl.ndarray((PM, NO, 2 * T), dtype=f32, buffer=nl.psum)
        for m in range(NO):
            nisa.nc_matmul(dst=pd[:, m], stationary=sb[:, (32 + m) * PM:(33 + m) * PM].view(fp8),
                           moving=hb.reshape((PM, 2 * T)), accumulate=False)
        w = j % WB
        nisa.tensor_tensor(dst=st[:, :, w * T:(w + 1) * T], data1=pd.reshape((PM, 2 * NO, T)),
                           data2=ds.expand_dim(2).broadcast(2, T), op=nl.multiply, engine=V)
        if j + NB < NJ:
            load(j + NB)

    def merge(b, st):
        for o in range(0, 2 * NO, 4):
            ptt = nl.ndarray((WB * T, 4, PM), dtype=f32, buffer=nl.psum)
            for c in range(4):
                nisa.nc_transpose(dst=ptt[:, c], data=st[:, o + c], engine=TE)
            tt = nl.ndarray((WB * T, 4, PM), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tt, src=ptt, engine=S)
            for c in range(4):
                i = o + c
                nisa.nc_matmul(dst=ps_out[i // BB][:, (i % BB) * M:(i % BB + 1) * M], stationary=tt[:, c],
                               moving=gt_sb[:, b], accumulate=b > 0)

    xg = gather(0)
    g = gate(0, xg)
    st = None
    for j in range(NJ):
        b, w = j // WB, j % WB
        if w == 0:
            st = nl.ndarray((PM, 2 * NO, WB * T), dtype=f32, buffer=nl.sbuf)
            nxt = gather(b + 1) if (b + 1) * WB < NJ else None
        g2 = None
        if j + 1 < NJ:
            if w == WB - 1:
                xg = nxt
            g2 = gate(j + 1, xg)
        tail(j, g, st)
        g = g2
        if w == WB - 1:
            merge(b, st)
    acc = nl.ndarray((PM, 2 * NO, M), dtype=f32, buffer=nl.sbuf)
    for i in range(2 * NO):
        nisa.tensor_copy(dst=acc[:, i], src=ps_out[i // BB][:, (i % BB) * M:(i % BB + 1) * M], engine=V)
    nisa.dma_copy(dst=parts.ap(pattern=[[32 * M, PM], [1, 32 * M]], offset=p * PM * 32 * M), src=acc)
    return parts


def sum_parts(parts, M):
    """[2, 128 q, (m 16, c 2, r)] -> y [M, 4096]: output 2048 c + 128 m + q."""
    y = parts[0] + parts[1]
    return y.view(128, 16, 2, M).permute(3, 2, 1, 0).reshape(M, 4096)


def case_loc(t, a):
    """s32loc:M:NI."""
    import torch
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    M, NI = a
    k = wrap_nki(nki.jit(slice32_loc_tkg))
    f32 = torch.float32
    return (lambda *z: sum_parts(k[2](*z), M)), (t(M, 4096), t(290, 128 * ROWB32, d=torch.uint8), t(1, NI, d=torch.int32),
                                                 t(M, NI * TL), t(NI * TL, M, d=f32), t(NI, TL, d=f32))


# ------------------------------------------------------------------------------------------------ host side + numerics
def layout32(gate, up, down, j):
    """Slice j (features [64 j, 64 j + 64)) of (gate, up [2048, 4096], down [4096, 2048]) Fp8W -> [128 * ROWB32] u8."""
    import torch

    u = lambda w: w.contiguous().view(torch.uint8)  # noqa: E731
    i0, ib = 64 * j, 64 * j // 128
    gu = torch.stack([u(W.w)[i0:i0 + 64].view(64, 32, 128) for W in (gate, up)])  # [g, f, kb, k]
    gu = gu.permute(3, 2, 0, 1).reshape(128, 32 * 128)
    dn = u(down.w)[:, i0:i0 + 64].view(2, 16, 128, 64).permute(0, 3, 1, 2).reshape(128, 16 * 128)  # [(c, i), (m, n)]
    gs = torch.stack([gate.s[ib], up.s[ib]]).float().repeat_interleave(64, 0)  # [(g, f), kb]
    ds = down.s[:, ib].float().view(2, 16).t().reshape(1, 32).expand(128, 32)  # [*, (m, c)]
    r = torch.cat([gu, dn, gs.contiguous().view(torch.uint8), ds.contiguous().view(torch.uint8)], 1)
    assert r.shape == (128, ROWB32), r.shape
    return r.reshape(-1)


def numerics(M=32, NE=6, seed=1, slices=range(32)) -> list:
    """NKI simulator (CPU): both slice kernels against the exact fp32 slice partial, and the 32 slices' sum against the
    WHOLE experts' fp32 output (all 32 only), on synthetic block-scaled FP8 experts and routed rows. Prints and returns
    the relative errors."""
    import torch
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ..neuron.ops.common import Fp8W, dequant

    g = torch.Generator().manual_seed(seed)

    def w(o, i):
        return Fp8W((torch.randn(o, i, generator=g) * 0.4).to(torch.float8_e4m3fn),
                    torch.rand(o // 128, i // 128, generator=g) * 0.02 + 0.005)

    ex = [(w(2048, 4096), w(2048, 4096), w(4096, 2048)) for _ in range(NE)]
    dq = [[dequant(W.w, W.s, torch.float32) for W in e] for e in ex]
    x = torch.randn(M, 4096, generator=g).to(torch.bfloat16)
    aff = torch.rand(M, NE, generator=g) * (torch.rand(M, NE, generator=g) < 0.15)
    aff[:, 0] = 1.0  # the shared expert: every row
    ref_h = [torch.nn.functional.silu((x.float() @ gt.T).clamp(max=10)) * (x.float() @ u.T).clamp(-10, 10) for gt, u, _ in dq]
    k1, k2 = wrap_nki(nki.jit(make(1))), wrap_nki(nki.jit(slice32_loc_tkg))
    it = [(e, r[i:i + TL]) for e in range(NE) for r in [aff[:, e].nonzero().flatten().tolist()] for i in range(0, len(r), TL)]
    it += [(0, [])] * (-len(it) % (2 * WB))
    gm, af = torch.zeros(M, len(it) * TL), torch.zeros(len(it), TL)
    for j, (e, r) in enumerate(it):
        for s, m in enumerate(r):
            gm[m, j * TL + s], af[j, s] = 1.0, aff[m, e]
    # gt in program order: program p's items p, p + 2, ... contiguous
    gt = torch.cat([gm.view(M, -1, TL)[:, q::2].reshape(M, -1).T for q in (0, 1)]).contiguous()
    ids = torch.arange(NE, dtype=torch.int32).view(1, -1)
    tot, errs = [0, 0], []
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    for j in slices:
        tab = torch.stack([layout32(*e, j) for e in ex])
        y1 = sum_parts(k1[2](x, tab, ids, aff.contiguous()), M)
        y2 = sum_parts(k2[2](x, tab, torch.tensor([[e for e, _ in it]], dtype=torch.int32), gm.to(torch.bfloat16), gt, af), M)
        sl = slice(64 * j, 64 * j + 64)
        ref = sum((h[:, sl] * aff[:, e:e + 1]).to(torch.bfloat16).float() @ d[2][:, sl].T for e, (h, d) in enumerate(zip(ref_h, dq)))
        errs += [rel(y1, ref), rel(y2, ref)]
        print(f"slice {j}: full-row kernel vs fp32 slice {errs[-2]:.2e}, item-local {errs[-1]:.2e}", flush=True)
        tot = [tot[0] + y1, tot[1] + y2]
    if len(slices) < 32:
        return errs
    whole = sum((h * aff[:, e:e + 1]).to(torch.bfloat16).float() @ d[2].T for e, (h, d) in enumerate(zip(ref_h, dq)))
    print(f"32 slices vs whole experts (M {M}, {NE} experts, {len(it)} items): full-row {rel(tot[0], whole):.2e}, "
          f"item-local {rel(tot[1], whole):.2e}", flush=True)
    return errs + [rel(t, whole) for t in tot]


if __name__ == "__main__":
    numerics()
