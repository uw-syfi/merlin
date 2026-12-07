"""Single-pass NKI kernel for the GDN decode recurrence (one token, all slots, all heads).

Exact rewrite of ``layers.gdn_recurrent_step_ref`` (with e = exp(g), q scaled by dk**-0.5):

    kS, qS = k @ S, q @ S                (old FP32 state, FP32 PE matmuls)
    delta  = beta * (v - e * kS)
    S'     = e * S + k (x) delta         (written back in place)
    out    = e * qS + (q . k) * delta

Per head h the [dk=128 partitions, dv=128] FP32 state tile is read from HBM once and
written once.  On chip:

  1. PE:  P[2, dv] = [-beta*e*k_h | q_h]^T @ S_h      (stationary [128, 2], FP32)
  2. DVE: D[2, dv] = P + [beta*v_h ; 0]                  -> row 0 = delta, row 1 = qS
  3. PE:  O[dk, dv] = [k_h ; 0]^T @ D                    (K=2 contraction = k (x) delta)
  4. DVE: S_h = S_h * e_h + O                            (in SBUF)

Groups of G heads are loaded/stored with one DMA each; the heads are split over the
SPMD programs (both physical cores of a logical NeuronCore).  The small per-head
vectors (scaled k/q columns, beta*v, e) and ``out`` are formed in torch around the
kernel; they are a few hundred KB per layer versus the 50 MB state.
"""

from __future__ import annotations

import os

import torch
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from torch_neuronx import nki_op
except ImportError:  # CPU-only Tier-1 CI without Neuron/NKI SDK
    nki = nisa = nl = None

    def nki_op(*_args, **_kwargs):
        return lambda fn: fn


def _nki_jit(fn):
    return nki.jit(fn) if nki is not None else fn

DK = 128
DV = 128
GROUP = 32  # heads per DMA group
# kernel form: "fused" (default; one projection of the old state, out = e*qS + (q.k)*delta)
# or "ref" (reference op order: decay, k.S1, (v-kv)*beta, S1 + k(x)delta, q.S'; 2.7x slower)
NKI_FORM = os.environ.get("QWEN_GDN_NKI_FORM", "fused")


@_nki_jit
def gdn_decode_step_kernel(state, kqt, kz, bvz, e):
    """state [BH, dk, dv] f32 (updated in place); kqt [dk, BH, 2] f32 = (-beta*e*k, q*dk^-0.5);
    kz [2, BH, dk] f32 = (k, 0); bvz [2, BH, dv] f32 = (beta*v, 0); e [BH] f32.
    Returns r [2, BH, dv] f32 = (delta, qS)."""
    BH = state.shape[0]
    n_prg = nl.num_programs(0)
    prg = nl.program_id(0)
    bh_loc = BH // n_prg
    h0 = prg * bh_loc
    G = GROUP if bh_loc % GROUP == 0 else bh_loc
    n_grp = bh_loc // G

    r = nl.ndarray((2, BH, DV), dtype=nl.float32, buffer=nl.shared_hbm)

    # e broadcast over the dk partitions: per-partition scalar of the state update
    e_b = nl.ndarray((DK, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e_b, src=e.ap(pattern=[[0, DK], [1, bh_loc]], offset=h0))

    for gi in range(n_grp):
        g0 = h0 + gi * G
        s_sb = nl.ndarray((DK, G, DV), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=state.ap(pattern=[[DV, DK], [DK * DV, G], [1, DV]], offset=g0 * DK * DV))
        kq_sb = nl.ndarray((DK, G, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=kq_sb, src=kqt[0:DK, g0 : g0 + G, 0:2])
        kz_sb = nl.ndarray((2, G, DK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=kz_sb, src=kz[0:2, g0 : g0 + G, 0:DK])
        bv_sb = nl.ndarray((2, G, DV), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bv_sb, src=bvz[0:2, g0 : g0 + G, 0:DV])
        d_sb = nl.ndarray((2, G, DV), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(G):
            p = nl.ndarray((2, DV), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=p, stationary=kq_sb[0:DK, j, 0:2], moving=s_sb[0:DK, j, 0:DV])
            nisa.tensor_tensor(dst=d_sb[0:2, j, 0:DV], data1=p, data2=bv_sb[0:2, j, 0:DV], op=nl.add)
            o = nl.ndarray((DK, DV), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=o, stationary=kz_sb[0:2, j, 0:DK], moving=d_sb[0:2, j, 0:DV])
            c = gi * G + j
            nisa.scalar_tensor_tensor(
                dst=s_sb[0:DK, j, 0:DV], data=s_sb[0:DK, j, 0:DV], op0=nl.multiply,
                operand0=e_b[0:DK, c : c + 1], op1=nl.add, operand1=o,
            )
        nisa.dma_copy(dst=state.ap(pattern=[[DV, DK], [DK * DV, G], [1, DV]], offset=g0 * DK * DV), src=s_sb)
        nisa.dma_copy(dst=r[0:2, g0 : g0 + G, 0:DV], src=d_sb)
    return r


@_nki_jit
def gdn_decode_step_ref_kernel(state, kqc, k, v, beta, e):
    """Reference-order form (op for op ``gdn_recurrent_step_ref``):
    S1 = e*S;  kv = k . S1;  delta = (v - kv) * beta;  S' = S1 + k (x) delta;  out = q . S'.
    state [BH, dk, dv] f32 (updated in place); kqc [dk, BH, 2] f32 = (k, q*dk^-0.5) columns;
    k [BH, dk], v [BH, dv], beta [BH], e [BH] f32.  Returns out [BH, dv] f32."""
    BH = state.shape[0]
    n_prg = nl.num_programs(0)
    prg = nl.program_id(0)
    bh_loc = BH // n_prg
    h0 = prg * bh_loc
    G = GROUP if bh_loc % GROUP == 0 else bh_loc
    n_grp = bh_loc // G

    out = nl.ndarray((BH, DV), dtype=nl.float32, buffer=nl.shared_hbm)
    e_b = nl.ndarray((DK, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e_b, src=e.ap(pattern=[[0, DK], [1, bh_loc]], offset=h0))
    beta_sb = nl.ndarray((1, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=beta_sb, src=beta.reshape((1, BH))[0:1, h0 : h0 + bh_loc])
    k_flat = k.reshape((1, BH * DK))
    v_flat = v.reshape((1, BH * DV))
    out_flat = out.reshape((1, BH * DV))

    for gi in range(n_grp):
        g0 = h0 + gi * G
        s_sb = nl.ndarray((DK, G, DV), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=state.ap(pattern=[[DV, DK], [DK * DV, G], [1, DV]], offset=g0 * DK * DV))
        kq_sb = nl.ndarray((DK, G, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=kq_sb, src=kqc[0:DK, g0 : g0 + G, 0:2])
        k_sb = nl.ndarray((1, G * DK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=k_sb, src=k_flat[0:1, g0 * DK : (g0 + G) * DK])
        v_sb = nl.ndarray((1, G * DV), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=v_sb, src=v_flat[0:1, g0 * DV : (g0 + G) * DV])
        o_sb = nl.ndarray((1, G * DV), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(G):
            c = gi * G + j
            sj = s_sb[0:DK, j, 0:DV]
            vs = slice(j * DV, (j + 1) * DV)
            nisa.tensor_scalar(dst=sj, data=sj, op0=nl.multiply, operand0=e_b[0:DK, c : c + 1],
                               engine=nisa.scalar_engine)
            kv = nl.ndarray((1, DV), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=kv, stationary=kq_sb[0:DK, j, 0:1], moving=sj)
            t = nl.ndarray((1, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t, data1=v_sb[0:1, vs], data2=kv, op=nl.subtract)
            dl = nl.ndarray((1, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=dl, data=t, op0=nl.multiply, operand0=beta_sb[0:1, c : c + 1],
                               engine=nisa.scalar_engine)
            ou = nl.ndarray((DK, DV), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ou, stationary=k_sb[0:1, j * DK : (j + 1) * DK], moving=dl)
            nisa.tensor_tensor(dst=sj, data1=sj, data2=ou, op=nl.add)
            po = nl.ndarray((1, DV), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=po, stationary=kq_sb[0:DK, j, 1:2], moving=sj)
            nisa.tensor_copy(dst=o_sb[0:1, vs], src=po, engine=nisa.scalar_engine)
        nisa.dma_copy(dst=state.ap(pattern=[[DV, DK], [DK * DV, G], [1, DV]], offset=g0 * DK * DV), src=s_sb)
        nisa.dma_copy(dst=out_flat[0:1, g0 * DV : (g0 + G) * DV], src=o_sb)
    return out


def _gdn_decode_step_ref_fake(state, kqc, k, v, beta, e):
    return state.new_empty((state.shape[0], state.shape[2]))


def gdn_decode_step_ref_emulated(state, kqc, k, v, beta, e):
    state.mul_(e[:, None, None])
    kv = torch.einsum("bk,bkv->bv", kqc[:, :, 0].T, state)
    delta = (v - kv) * beta[:, None]
    state.add_(k[:, :, None] * delta[:, None, :])
    return torch.einsum("bk,bkv->bv", kqc[:, :, 1].T, state)


@nki_op("qwen_trn::gdn_decode_step_ref", mutates_args={"state"}, fake_fn=_gdn_decode_step_ref_fake)
def _gdn_decode_step_ref_op(
    state: torch.Tensor, kqc: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, e: torch.Tensor
) -> torch.Tensor:
    if state.device.type != "neuron":
        return gdn_decode_step_ref_emulated(state, kqc, k, v, beta, e)
    return gdn_decode_step_ref_kernel(state, kqc, k, v, beta, e)


def _gdn_decode_step_fake(state, kqt, kz, bvz, e):
    return state.new_empty((2, state.shape[0], state.shape[2]))


def gdn_decode_step_emulated(state, kqt, kz, bvz, e):
    """Pure-torch emulation of the kernel's per-head arithmetic (CPU check / CPU traces)."""
    p = torch.einsum("kbc,bkv->cbv", kqt, state)  # [2, BH, dv] = (-beta*e*kS, qS)
    d = p + bvz  # (delta, qS)
    state.mul_(e[:, None, None]).add_(kz[0][:, :, None] * d[0][:, None, :])
    return d


@nki_op("qwen_trn::gdn_decode_step", mutates_args={"state"}, fake_fn=_gdn_decode_step_fake)
def _gdn_decode_step_op(
    state: torch.Tensor, kqt: torch.Tensor, kz: torch.Tensor, bvz: torch.Tensor, e: torch.Tensor
) -> torch.Tensor:
    if state.device.type != "neuron":
        return gdn_decode_step_emulated(state, kqt, kz, bvz, e)
    return gdn_decode_step_kernel(state, kqt, kz, bvz, e)


def gdn_recurrent_step_nki(q, k, v, g, beta, state, form=None):
    """Same contract as ``layers.gdn_recurrent_step`` but the state is updated IN PLACE by the
    kernel (the returned state is ``state`` itself).  q, k: [B, Hv, dk] FP32; v [B, Hv, dv];
    g, beta [B, Hv]; state [B, Hv, dk, dv] FP32.  Returns (out [B, Hv, dv] FP32, state)."""
    form = form or NKI_FORM
    b_, hv, dk = q.shape
    bh = b_ * hv
    q = (q * (dk**-0.5)).reshape(bh, dk)
    if form == "ref":
        k = k.reshape(bh, dk)
        kqc = torch.stack([k, q], dim=-1).transpose(0, 1).contiguous()  # [dk, BH, 2]
        out = _gdn_decode_step_ref_op(
            state.view(bh, dk, -1), kqc, k, v.reshape(bh, -1), beta.reshape(bh), g.exp().reshape(bh)
        )
        return out.reshape(b_, hv, -1), state
    k = k.reshape(bh, dk)
    e = g.exp().reshape(bh)
    beta = beta.reshape(bh)
    kqt = torch.stack([k * (-(beta * e))[:, None], q], dim=-1).transpose(0, 1).contiguous()  # [dk, BH, 2]
    zk = torch.zeros_like(k)
    kz = torch.stack([k, zk], dim=0)
    bvz = torch.stack([v.reshape(bh, -1) * beta[:, None], zk], dim=0)
    r = _gdn_decode_step_op(state.view(bh, dk, -1), kqt, kz, bvz, e)
    delta, qs = r[0], r[1]
    out = e[:, None] * qs + (q * k).sum(-1, keepdim=True) * delta
    return out.reshape(b_, hv, -1), state


# --------------------------------------------------------------------------- nkired
# Single-pass decode kernel that replays the instruction sequence the compiler emits for the
# default "red" path (layers.gdn_qkvgb l2norm + layers.gdn_recurrent_step, mode red, form stack), so
# it is bit-identical to it (evidence/h7/timings.md).  Red's lowering (neuron-explorer profiles of
# the served-shape layer graph):
#   l2norm   sq = x*x (ACT square, bf16 -> f32); ss = ones[dk,1]^T @ sq (PE, dk on partitions);
#            r = rsqrt(ss + 1e-6) (ACT copy+bias, GpSimd rsqrt); xn = x * bcast(r) (PE ones-row
#            broadcast, DVE multiply); q *= dk^-0.5 (ACT copy with scale)
#   q.k      ones[dk,1]^T @ (q*k) (DVE product, PE sum), per k head, broadcast to the v heads
#   ks, qs   PE nc_matmul(stationary=[k | q] [dk, 2] f32, moving=S_h [dk, dv]) -> PSUM [2, dv]
#   delta    (v - e*ks) * beta                          (f32 elementwise, one rounding each)
#   S'       (S*e) + (k (x) delta)                      (DVE; the k*delta product of the broadcasts)
#   out      e*qs + (q.k)*delta
#   gated rmsnorm statistic  rstd = rsqrt(mean(out^2) + 1e-6): ACT square, PE ones-matmul sum over
#            dv on partitions, ACT copy (scale 1/dv, bias 1e-6), GpSimd rsqrt.  The compiled graph
#            squares the FP32 out directly (it elides gated_rmsnorm's o.to(bf16).float() round trip
#            inside this reduction; squaring bf16(out) instead differs, tests/diag_nkired_tp.py)
# Inserting a kernel boundary made XLA reduce both sums of squares (l2norm of q/k before the
# recurrence, the gated rmsnorm after it) on the DVE along the free axis instead (different order,
# ulp flips), so the kernel takes the raw BF16 q/k and also returns the gated-norm rstd; the
# remaining gated-norm ops are elementwise (layers.gated_rmsnorm_rstd).
# Red reads the FP32 state twice (one copy laid out for the matmul, one for the update); this
# kernel reads and writes each [dk, dv] head tile once, in place.
#
# Per group of G heads (after the per-program l2norm prologue):
#   1. PE: P[2G, dv] += Z_j^T @ S_j, where Z_j [dk, 2G] is zero except column j = k_j and column
#      G+j = q_j.  Column j of the PE result is exactly red's [k|q] product (columns are independent;
#      the other heads only add exact zeros), so P rows 0..G-1 = ks, rows G..2G-1 = qs, one head per
#      partition.
#   2. delta[G, dv] = (v - e*ks) * beta;  out[G, dv] = e*qs + qk*delta  (per-partition scalars)
#   3. PE: B_j[dk, dv] = sel_j^T @ delta, sel_j [G, dk] one-hot (row j = 1): delta_j broadcast over
#      the dk partitions (multiply by 1 and add 0, exact).  A K=1 PE product k (x) delta is NOT exact
#      (fp32 PE products are not single-rounded; form "pe" in evidence/h7/timings.md).
#   4. kd = B_j * k_j (per-partition scalar, ACT), S_j = S_j*e_j + kd (DVE scalar_tensor_tensor)
NKIRED_KD_ENGINE = os.environ.get("QWEN_NKIRED_KD", "act")  # act | dve | pool: engine of kd = B*k
# q/k input layout (h20): "torch" (default, base form: the graph materialises the [dk, B*nk] q/k transposes
# before the kernel) or "fold" (opt-in: the raw [B, conv_dim] conv output goes in and the kernel loads each
# (slot, k head) row contiguously and transposes on chip, PE identity, exact).  Bit-identical; fold is not
# faster in the served group graph (3.42 vs 3.39 ms/group, evidence/h20/timings.md), so it stays opt-in.
NKIRED_QK = os.environ.get("QWEN_NKIRED_QK", "torch")
assert NKIRED_QK in ("fold", "torch"), NKIRED_QK
L2_EPS = 1e-6


def _make_nkired_kernel(kd_eng, qk_fold=False):
    eng = {"act": nisa.scalar_engine, "dve": nisa.vector_engine, "pool": nisa.gpsimd_engine}[kd_eng]

    def body(state, qr, kr, conv, vg, e, beta):
        """state [B*Hv, dk, dv] f32 (updated in place); vg [B*Hv, dv] f32; e, beta [B*Hv, 1] f32.
        Raw (conv output) q and k, one (slot, k head) per column/row, come either as qr, kr [dk, B*Hk]
        bf16 (torch-transposed, base form; conv None) or as conv [B, conv_dim] bf16 itself (qk fold: rows
        loaded contiguously and transposed on chip; qr/kr None).
        Returns [B*Hv, dv + 1] f32: out in columns 0..dv-1, the gated-rmsnorm rstd of out in column dv."""
        BH = state.shape[0]
        if conv is not None:
            NB, CD = conv.shape
            NK = (CD - (BH // NB) * DV) // (2 * DK) * NB
        else:
            NK = qr.shape[1]
        REP = BH // NK  # v heads per k head
        n_prg = nl.num_programs(0)
        prg = nl.program_id(0)
        bh_loc = BH // n_prg
        nk_loc = NK // n_prg
        h0 = prg * bh_loc
        G = GROUP
        n_grp = bh_loc // G

        out = nl.ndarray((BH, DV + 1), dtype=nl.float32, buffer=nl.shared_hbm)
        e_b = nl.ndarray((DK, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_b, src=e.ap(pattern=[[0, DK], [1, bh_loc]], offset=h0))
        ones_c = nl.ndarray((DK, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_c, value=1.0)
        ones_r = nl.ndarray((1, DK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_r, value=1.0)
        # one-hot selectors sel_sb[g, j, :] = (g == j)
        ones_g = nl.ndarray((G, G, DK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_g, value=1.0, engine=nisa.gpsimd_engine)
        sel_sb = nl.ndarray((G, G, DK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=sel_sb, pattern=[[-1, G], [0, DK]], channel_multiplier=1, on_true_tile=ones_g,
                           on_false_value=0.0, cmp_op=nl.equal)
        ident = nl.ndarray((G, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=ident, pattern=[[-1, G]], channel_multiplier=1, on_true_tile=ones_g[0:G, 0, 0:G],
                           on_false_value=0.0, cmp_op=nl.equal)

        # ---- l2norm(q) * dk^-0.5, l2norm(k), q.k for this program's (slot, k head) columns
        if conv is not None:
            # qk fold: per chunk of BC slots, one contiguous [BC, dk] row DMA per k head into partitions
            # (head, slot), a PE identity transpose (bf16 x 1 + exact zeros into FP32 PSUM: a pure
            # permutation) and a PSUM -> bf16 copy that reorders the columns to (slot, head)
            nkh = NK // NB  # k heads
            b_loc = NB // n_prg
            BC = min(b_loc, 128 // nkh)
            RC = BC * nkh
            ones_t = nl.ndarray((RC, RC), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=ones_t, value=1.0)
            ident_t = nl.ndarray((RC, RC), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.affine_select(dst=ident_t, pattern=[[-1, RC]], channel_multiplier=1, on_true_tile=ones_t,
                               on_false_value=0.0, cmp_op=nl.equal)
        xn = []
        for ri, src in enumerate((qr, kr)):
            xr = nl.ndarray((DK, nk_loc), dtype=nl.bfloat16, buffer=nl.sbuf)
            if conv is None:
                nisa.dma_copy(dst=xr, src=src[0:DK, prg * nk_loc : (prg + 1) * nk_loc])
            else:
                for ci in range(b_loc // BC):
                    s0 = prg * b_loc + ci * BC
                    rows = nl.ndarray((RC, DK), dtype=nl.bfloat16, buffer=nl.sbuf)
                    tp = nl.ndarray((DK, RC), dtype=nl.float32, buffer=nl.psum)
                    for h in range(nkh):
                        c0 = (ri * nkh + h) * DK
                        nisa.dma_copy(dst=rows[h * BC : (h + 1) * BC, 0:DK], src=conv[s0 : s0 + BC, c0 : c0 + DK])
                    nisa.nc_matmul(dst=tp, stationary=rows, moving=ident_t)
                    nisa.tensor_copy(dst=xr.ap(pattern=[[nk_loc, DK], [1, nkh], [nkh, BC]], offset=ci * RC),
                                     src=tp.ap(pattern=[[RC, DK], [BC, nkh], [1, BC]], offset=0))
            sq = nl.ndarray((DK, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sq, op=nl.square, data=xr)
            ss = nl.ndarray((1, nk_loc), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ss, stationary=ones_c, moving=sq)
            se = nl.ndarray((1, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=se, op=nl.copy, data=ss, bias=L2_EPS)
            rs = nl.ndarray((1, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rs, data=se, op0=nl.rsqrt, operand0=None, engine=nisa.gpsimd_engine)
            rb = nl.ndarray((DK, nk_loc), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=rb, stationary=ones_r, moving=rs)
            x = nl.ndarray((DK, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=x, data1=xr, data2=rb, op=nl.multiply)
            xn.append(x)
        qn, kn = xn
        qsc = nl.ndarray((DK, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=qsc, op=nl.copy, data=qn, scale=DK**-0.5)
        prod = nl.ndarray((DK, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=qsc, data2=kn, op=nl.multiply)
        qk_ps = nl.ndarray((1, nk_loc), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=qk_ps, stationary=ones_c, moving=prod)
        qk_r = nl.ndarray((1, nk_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qk_r, src=qk_ps)
        # expand k heads to v heads: column (slot, kh) -> columns (slot, kh*REP + r)
        k_full = nl.ndarray((DK, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k_full.ap(pattern=[[bh_loc, DK], [REP, nk_loc], [1, REP]], offset=0), src=kn.ap(pattern=[[nk_loc, DK], [1, nk_loc], [0, REP]], offset=0))
        q_full = nl.ndarray((DK, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=q_full.ap(pattern=[[bh_loc, DK], [REP, nk_loc], [1, REP]], offset=0), src=qsc.ap(pattern=[[nk_loc, DK], [1, nk_loc], [0, REP]], offset=0))
        qk_full = nl.ndarray((1, bh_loc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qk_full.ap(pattern=[[bh_loc, 1], [REP, nk_loc], [1, REP]], offset=0), src=qk_r.ap(pattern=[[nk_loc, 1], [1, nk_loc], [0, REP]], offset=0))
        one11 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=one11, value=1.0)

        for gi in range(n_grp):
            g0 = h0 + gi * G
            c0 = gi * G
            s_sb = nl.ndarray((DK, G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=s_sb, src=state.ap(pattern=[[DV, DK], [DK * DV, G], [1, DV]], offset=g0 * DK * DV))
            v_sb = nl.ndarray((G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=v_sb, src=vg[g0 : g0 + G, 0:DV])
            eg = nl.ndarray((G, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=eg, src=e[g0 : g0 + G, 0:1])
            bg = nl.ndarray((G, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bg, src=beta[g0 : g0 + G, 0:1])
            # q.k per head of the group as a per-partition scalar (transpose by a K=1 matmul with 1)
            qkg_ps = nl.ndarray((G, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=qkg_ps, stationary=qk_full[0:1, c0 : c0 + G], moving=one11)
            qkg = nl.ndarray((G, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qkg, src=qkg_ps, engine=nisa.scalar_engine)
            # zero-padded stationaries: z[:, j, j] = k_j, z[:, j, G + j] = q_j
            z = nl.ndarray((DK, G, 2 * G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=z, value=0.0, engine=nisa.gpsimd_engine)
            nisa.tensor_copy(dst=z.ap(pattern=[[G * 2 * G, DK], [2 * G + 1, G]], offset=0),
                             src=k_full[0:DK, c0 : c0 + G], engine=nisa.gpsimd_engine)
            nisa.tensor_copy(dst=z.ap(pattern=[[G * 2 * G, DK], [2 * G + 1, G]], offset=G),
                             src=q_full[0:DK, c0 : c0 + G], engine=nisa.gpsimd_engine)
            p = nl.ndarray((2 * G, DV), dtype=nl.float32, buffer=nl.psum)
            for j in range(G):
                nisa.nc_matmul(dst=p, stationary=z[0:DK, j, 0 : 2 * G], moving=s_sb[0:DK, j, 0:DV])
            # delta = (v - e*ks) * beta, one head per partition
            t = nl.ndarray((G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=t, data=p[0:G, 0:DV], op0=nl.multiply, operand0=eg)
            nisa.tensor_tensor(dst=t, data1=v_sb, data2=t, op=nl.subtract)
            d_sb = nl.ndarray((G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=d_sb, data=t, op0=nl.multiply, operand0=bg)
            # out = e*qs + qk*delta
            o1 = nl.ndarray((G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o1, data=p[G : 2 * G, 0:DV], op0=nl.multiply, operand0=eg)
            o2 = nl.ndarray((G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o2, data=d_sb, op0=nl.multiply, operand0=qkg)
            o_sb = nl.ndarray((G, DV), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=o_sb, data1=o1, data2=o2, op=nl.add)
            # gated rmsnorm rstd of out (FP32, as red's graph): dv on partitions (identity-matmul transpose, exact)
            ot = nl.ndarray((DV, G), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ot, stationary=o_sb, moving=ident)
            osq = nl.ndarray((DV, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=osq, op=nl.square, data=ot)
            oss = nl.ndarray((1, G), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=oss, stationary=ones_c, moving=osq)
            ose = nl.ndarray((1, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ose, op=nl.copy, data=oss, scale=1.0 / DV, bias=L2_EPS)
            ors = nl.ndarray((1, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ors, data=ose, op0=nl.rsqrt, operand0=None, engine=nisa.gpsimd_engine)
            for j in range(G):
                c = c0 + j
                sj = s_sb[0:DK, j, 0:DV]
                o = nl.ndarray((DK, DV), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=o, stationary=sel_sb[0:G, j, 0:DK], moving=d_sb)
                kd = nl.ndarray((DK, DV), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=kd, data=o, op0=nl.multiply, operand0=k_full[0:DK, c : c + 1], engine=eng)
                nisa.scalar_tensor_tensor(dst=sj, data=sj, op0=nl.multiply, operand0=e_b[0:DK, c : c + 1],
                                          op1=nl.add, operand1=kd)
            nisa.dma_copy(dst=state.ap(pattern=[[DV, DK], [DK * DV, G], [1, DV]], offset=g0 * DK * DV), src=s_sb)
            nisa.dma_copy(dst=out[g0 : g0 + G, 0:DV], src=o_sb)
            nisa.dma_copy(dst=out.ap(pattern=[[1, 1], [DV + 1, G]], offset=g0 * (DV + 1) + DV), src=ors)
        return out

    if qk_fold:

        @_nki_jit
        def gdn_decode_red_fold_kernel(state, conv, vg, e, beta):
            return body(state, None, None, conv, vg, e, beta)

        return gdn_decode_red_fold_kernel

    @_nki_jit
    def gdn_decode_red_kernel(state, qr, kr, vg, e, beta):
        return body(state, qr, kr, None, vg, e, beta)

    return gdn_decode_red_kernel


_NKIRED_KERNELS = {}


def _nkired_kernel(kd_eng, qk_fold=False):
    key = (kd_eng, qk_fold)
    if key not in _NKIRED_KERNELS:
        _NKIRED_KERNELS[key] = _make_nkired_kernel(kd_eng, qk_fold)
    return _NKIRED_KERNELS[key]


def gdn_decode_red_emulated(state, qr, kr, vg, e, beta):
    """Pure-torch emulation of the kernel (CPU check / CPU traces): same math, torch rounding."""
    from .layers import l2norm

    bh, dk, dv = state.shape
    rep = bh // qr.shape[1]
    q = l2norm(qr.T.float()) * (dk**-0.5)
    k = l2norm(kr.T.float())
    qk = (q * k).sum(-1).repeat_interleave(rep)[:, None]
    q, k = q.repeat_interleave(rep, 0), k.repeat_interleave(rep, 0)
    ks = torch.einsum("bk,bkv->bv", k, state)
    qs = torch.einsum("bk,bkv->bv", q, state)
    d = (vg - e * ks) * beta
    state.mul_(e[:, :, None]).add_(k[:, :, None] * d[:, None, :])
    out = e * qs + qk * d
    rstd = torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + L2_EPS)
    return torch.cat([out, rstd], dim=-1)


def _gdn_decode_red_fake(state, qr, kr, vg, e, beta):
    return state.new_empty((state.shape[0], state.shape[2] + 1))


@nki_op("qwen_trn::gdn_decode_red", mutates_args={"state"}, fake_fn=_gdn_decode_red_fake)
def _gdn_decode_red_op(
    state: torch.Tensor, qr: torch.Tensor, kr: torch.Tensor, vg: torch.Tensor, e: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    if state.device.type != "neuron":
        return gdn_decode_red_emulated(state, qr, kr, vg, e, beta)
    return _nkired_kernel(NKIRED_KD_ENGINE)(state, qr, kr, vg, e, beta)


def _conv_qk_t(conv, nk):
    """[B, conv_dim] conv output -> (qr, kr) [dk, B*nk] (the base form's torch transposes)."""
    n = conv.shape[0]
    kd = nk * DK
    return conv[:, :kd].reshape(n * nk, DK).T, conv[:, kd : 2 * kd].reshape(n * nk, DK).T


def gdn_decode_red_fold_emulated(state, conv, vg, e, beta):
    n = conv.shape[0]
    nv = state.shape[0] // n
    nk = (conv.shape[1] - nv * DV) // (2 * DK)
    qr, kr = (t.contiguous() for t in _conv_qk_t(conv, nk))
    return gdn_decode_red_emulated(state, qr, kr, vg, e, beta)


def _gdn_decode_red_fold_fake(state, conv, vg, e, beta):
    return state.new_empty((state.shape[0], state.shape[2] + 1))


@nki_op("qwen_trn::gdn_decode_red_fold", mutates_args={"state"}, fake_fn=_gdn_decode_red_fold_fake)
def _gdn_decode_red_fold_op(
    state: torch.Tensor, conv: torch.Tensor, vg: torch.Tensor, e: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    if state.device.type != "neuron":
        return gdn_decode_red_fold_emulated(state, conv, vg, e, beta)
    return _nkired_kernel(NKIRED_KD_ENGINE, qk_fold=True)(state, conv, vg, e, beta)


def gdn_decode_nkired(conv_out, b, a, a_neg, dt_bias, nk: int, nv: int, state, qk=None):
    """``layers.gdn_qkvgb`` + ``layers.gdn_recurrent_step`` (mode red) for one decode token per slot,
    bit-identical to them, with the FP32 state read and written once, IN PLACE, by the nkired kernel.
    conv_out [B, conv_dim] BF16; b, a [B, nv]; state [B, nv, dk, dv] FP32.  Returns (out [B, nv, dv] FP32,
    rstd [B, nv, 1] FP32), rstd being the gated-rmsnorm statistic of out for layers.gated_rmsnorm_rstd.
    qk (default NKIRED_QK): "fold" passes conv_out itself and the kernel transposes the raw q/k rows on
    chip; "torch" materialises the [dk, B*nk] q/k transposes in the graph (base form)."""
    from .layers import gdn_gbeta

    qk = qk or NKIRED_QK
    n = conv_out.shape[0]
    kd = nk * DK
    vg = conv_out[:, 2 * kd :].reshape(n * nv, DV).float()
    g, beta = gdn_gbeta(b, a, a_neg, dt_bias)
    e = g.exp().reshape(n * nv, 1)
    st = state.view(n * nv, DK, DV)
    if qk == "fold":
        r = _gdn_decode_red_fold_op(st, conv_out.contiguous(), vg, e, beta.reshape(n * nv, 1))
    else:
        qr, kr = (t.contiguous() for t in _conv_qk_t(conv_out, nk))  # [dk, B*nk] bf16
        r = _gdn_decode_red_op(st, qr, kr, vg, e, beta.reshape(n * nv, 1))
    return r[:, :DV].reshape(n, nv, DV), r[:, DV:].reshape(n, nv, 1)
