"""The C1 layout's mHC boundary kernels (`ops/mhc_l64_nki.py`) at more than 21 rows, for the 32-rank study (bench/tp32_gate.py).

Question: do the boundary kernels build at the 24 and 32 rows a 32-rank decode pool needs? `_pre_mix_n` sums 24 fp32
columns per row in one PSUM bank, which holds 21 rows. `pre_mix_n` is that function with the sum split over banks.
Result: they compile at 24 and 32 rows (neuronx-cc on the CPU); in the NKI simulator the split function gives the served
one's bits at 8 rows, and 24 rows at once agree with 3 x 8 rows (neuron/tests/test_tp32_bench.py). Never run on a device.

The served module is unchanged: C1 serves 1 and 4 rows, and a change of that file would rebuild its kernels.
`allow_rows` replaces the function in the calling process only."""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.glm5_flash.neuron.ops import mhc_l64_nki as ML
from merlin.serving.glm5_flash.neuron.ops import mhc_nki as MN
from merlin.serving.glm5_flash.neuron.ops.mhc_l64_nki import EPS, HC, HC_EPS, NC, PMAX, _gram_n, _split3

BANK_ROWS = 16


def allow_rows(N: int) -> None:
    """The kernels of `mhc_l64_nki` built after this call take up to N rows (at least the served 16)."""
    ML._pre_mix_n = pre_mix_n
    MN.N_MAX = ML.N_MAX = max(16, N)


def pre_mix_n(ob, fw, cs, ones, masks, N, D, K, B):
    """`mhc_l64_nki._pre_mix_n` with the projection's sum in one PSUM bank per BANK_ROWS rows -> (z, cf, Gs)."""
    kernel_assert(K % B == 0 and N * B <= PMAX and K % 2 == 0,
                  f"pre_mix_n: B {B} must divide K {K}, N B <= 128 (N {N})")
    f32, bf16 = nl.float32, ob.dtype
    G = NC // HC
    Q = D // PMAX
    NB = N * B
    mi, mn = masks

    xT = nl.ndarray((PMAX, K * N), dtype=bf16, buffer=nl.sbuf)  # [part, (k, n)] (a matmul's stationary has ONE
    #   free dimension: ob's [128, N, B] view is rejected by the BIR verifier)
    xv, x3 = ob.reshape((PMAX, N, K)), xT.reshape((PMAX, K, N))
    Kh = K // 2
    nisa.tensor_copy(dst=x3[:, 0:Kh, :], src=xv[:, :, 0:Kh].permute((0, 2, 1)), engine=nisa.engine.scalar)
    nisa.tensor_copy(dst=x3[:, Kh:K, :], src=xv[:, :, Kh:K].permute((0, 2, 1)), engine=nisa.engine.gpsimd)

    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)  # [(i, n), i', c]
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xT[:, b * B * N:(b + 1) * B * N], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)
    # rs per row off VectorE: ScalarE square + add-reduce per row, the exact cross-partition sum (split3 on GpSimd,
    # 3 ones matmuls), ScalarE multiply-add, GpSimd rsqrt (VectorE builds the Gram meanwhile)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    for n in range(N):
        nisa.activation(dst=junk, op=nl.square, data=xv[:, n, :], reduce_op=nl.add, reduce_res=ss[:, n:n + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    tmp = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sp[0], src=ss, engine=nisa.engine.gpsimd)
    nisa.tensor_tensor(dst=tmp, data1=ss, data2=sp[0], op=nl.subtract, engine=nisa.engine.gpsimd)
    nisa.tensor_copy(dst=sp[1], src=tmp, engine=nisa.engine.gpsimd)
    nisa.tensor_tensor(dst=sp[2], data1=tmp, data2=sp[1], op=nl.subtract, engine=nisa.engine.gpsimd)
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    gs = _gram_n(ob, ones, N, Q)

    dg = nl.ndarray((NB, NC, B), dtype=f32, buffer=nl.sbuf)  # ps_o[(i, n'), i', c] [i == i']
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)), data2=mi, op=nl.multiply, engine=nisa.engine.vector)
    p1 = nl.ndarray((NB, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=p1, op=nl.add, data=dg, axis=2)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)  # row (i, n')'s partial of mix[n'], 0 for n != n'
    nisa.tensor_tensor(dst=pt, data1=p1.expand_dim(1).broadcast(1, N), data2=mn.expand_dim(2).broadcast(2, NC),
                       op=nl.multiply, engine=nisa.engine.vector)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    banks = [(r0, min(r0 + BANK_ROWS, N)) for r0 in range(0, N, BANK_ROWS)]
    ps_m = [nl.ndarray((PMAX, r1 - r0, NC), dtype=f32, buffer=nl.psum) for r0, r1 in banks]
    for (r0, r1), pm in zip(banks, ps_m):
        for i in range(3):
            nisa.nc_matmul(dst=pm, stationary=ones[0:NB, :], moving=pp[i][:, r0:r1], accumulate=i > 0)

    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    zv = z.reshape((PMAX, N, NC))
    for (r0, r1), pm in zip(banks, ps_m):
        nisa.tensor_tensor(dst=zv[:, r0:r1], data1=pm, data2=rs[:, r0:r1].expand_dim(2).broadcast(2, NC),
                           op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zv, data1=zv, data2=cs[:, NC:2 * NC].expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zv, data1=zv, data2=cs[:, 0:NC].expand_dim(1).broadcast(1, N), op=nl.add,
                       engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf, gs
