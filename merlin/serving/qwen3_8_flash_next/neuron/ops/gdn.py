"""Gated DeltaNet (GDN) op family for the Flash-Next Neuron engine.

Mirrors ``flashnext/reference/ops/gdn.py``. Every function is a pure function of device tensors with static
shapes, traceable inside ONE ``runtime.compile`` region. See ``gdn.md`` next to this file for constraints,
measured accuracy and timings.

Pipeline (per rank, after ``shard_gdn_weights``)::

    mixed, z, b, a = gdn_in_proj(x, ...)                          # [T, C], [T, HV, dv], [T, HV], [T, HV]
    y, conv_state  = gdn_causal_conv1d(mixed, conv_w, conv_state)  # prefill (decode: gdn_conv1d_decode)
    q, k, v        = gdn_split_qkv(y, ...)                         # l2-normed q, k; GQA expanded or not
    g, beta        = gdn_gating(a, b, A_log, dt_bias, valid)       # padded tokens -> g=0, beta=0
    o, S           = gdn_chunked(q, k, v, g, beta, S, scale)       # prefill core  (decode: gdn_recurrent)
    out            = gdn_output(o, z, norm_w, out_w, ...)          # partial sum: caller all-reduces over TP

Whole-mixer entry points (the granularity the engine launches; they include the state-pool gather/scatter):

    gdn_prefill(x [T, H], w, conv_pool, ssm_pool, slot [1], n_valid [1], impl)   one request chunk
    gdn_decode(x [B, L, H], w, conv_pool, ssm_pool, slots [B], out_slots [B, L], impl)   L = 1 + k (MTP verify)

State layout (engine choice, documented in gdn.md):
    conv pool  [num_slots, C, K-1]      bf16, the last K-1 RAW (pre-conv) inputs, oldest first (= reference)
    ssm pool   [num_slots, HV, dk, dv]  fp32 (= reference and nkilib; the vLLM fork stores [HV, dv, dk])
A slot must be zeroed when a request is allocated to it (``gdn_reset_slots``) before its first prefill chunk.

Implementations (``IMPLS[op][impl]``):
    "torch"      plain torch compiled by neuronx-cc (all ops).
    "nki"        nkilib.experimental.gdn kernels: gdn_cte (schur) for the prefill core, gdn_tkg for the decode
                 core (incl. l2norm/gating/RMSNorm), gdn_conv1d_prefill/decode for the conv.
    "nki_fused"  gdn_block_tkg decode megakernel (in_proj + conv + GQA + recurrence + norm), out_proj in torch.
    "nki_fused2" (decode only, opt-in) ``gdn_decode_nki.gdn_decode_fused_tkg``: ONE kernel from the in_proj output
                 to the out_proj input (conv window gather by slot, conv, l2norm, gating, L-token recurrence with every
                 per-position state, gated RMSNorm) that stores the new ssm states straight into the pool at out_slots;
                 in_proj / out_proj GEMMs and the conv-state index_put in torch. Consumed-pools contract: see
                 ``gdn_decode``.

Flash-Next uses a SIGMOID output gate; the nkilib kernels hard-code SiLU(z). The nki paths neutralise the
in-kernel gate (see ``_SILU_ONE_Z``) and apply ``w * sigmoid(z)`` outside the kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------- dims / weights


@dataclass(frozen=True)
class GDNDims:
    """Per-rank GDN geometry."""

    hidden: int = 2560
    hk: int = 16  # key heads on this rank
    hv: int = 48  # value heads on this rank
    dk: int = 128
    dv: int = 128
    kconv: int = 4
    eps: float = 1e-6

    @property
    def key_dim(self) -> int:
        return self.hk * self.dk

    @property
    def value_dim(self) -> int:
        return self.hv * self.dv

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def scale(self) -> float:
        return self.dk**-0.5

    @property
    def rep(self) -> int:
        return self.hv // self.hk


def gdn_dims(cfg=None, tp: int = 1) -> GDNDims:
    """Per-rank dims from a ``flashnext.reference.config.TextConfig`` (defaults = Flash-Next)."""
    if cfg is None:
        hk, hv, dk, dv, kc, h, eps = 16, 48, 128, 128, 4, 2560, 1e-6
    else:
        hk, hv, dk, dv = cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_k_dim, cfg.gdn_v_dim
        kc, h, eps = cfg.gdn_conv_kernel, cfg.hidden_size, cfg.rms_norm_eps
    assert hk % tp == 0 and hv % tp == 0, f"tp={tp} must divide K heads {hk} and V heads {hv}"
    return GDNDims(h, hk // tp, hv // tp, dk, dv, kc, eps)


VALID_TP = (1, 2, 4, 8, 16)
"""16 K heads and 48 V heads both divide by these. Rank r owns K heads [r*16/tp, (r+1)*16/tp) and V heads
[r*48/tp, (r+1)*48/tp); V head h reads K head h // 3, which always falls in the same rank, so the 3:1 GQA
grouping is intact on every rank for every tp in VALID_TP (tp=16: 1 K head, 3 V heads per rank)."""


def shard_conv_channels(t: torch.Tensor, rank: int, size: int, hk: int = 16, hv: int = 48, dk: int = 128,
                        dv: int = 128, dim: int = 0) -> torch.Tensor:
    """Rank ``rank``'s slice of a tensor indexed by the packed q | k | v conv channels along ``dim``
    (in_proj_qkv rows, conv weight rows, conv state rows): [q heads of rank | k heads of rank | v heads of rank]."""
    kd = hk * dk
    hk_l, hv_l = hk // size, hv // size
    q = t.narrow(dim, rank * hk_l * dk, hk_l * dk)
    k = t.narrow(dim, kd + rank * hk_l * dk, hk_l * dk)
    v = t.narrow(dim, 2 * kd + rank * hv_l * dv, hv_l * dv)
    return torch.cat([q, k, v], dim=dim).contiguous()


def shard_gdn_weights(weights: dict, rank: int, size: int, hk: int = 16, hv: int = 48) -> dict:
    """Split one layer's reference GDN weights (``FlashNextReference`` ``w["gdn"]`` keys) for TP rank ``rank``.

    Column-parallel (output rows split by head): ``qkv`` (each of the q | k | v segments by head), ``z``, ``b``,
    ``a``, ``conv`` (same channel split as qkv), ``A_log``, ``dt_bias``. Row-parallel: ``out`` (input columns
    split by V head) -> the op output is a PARTIAL SUM; the caller must all-reduce (sum) it over the TP group.
    ``norm`` (per-head-dim weight) is replicated. States shard the same way: conv state rows like ``conv``
    (``shard_conv_channels``), ssm state by V head.
    """
    assert hk % size == 0 and hv % size == 0
    dv = weights["norm"].shape[0]
    dk = (weights["qkv"].shape[0] - hv * dv) // (2 * hk)
    hv_l = hv // size

    def rows(t, start, n):
        return t[start : start + n].contiguous()

    return {
        "qkv": shard_conv_channels(weights["qkv"], rank, size, hk, hv, dk, dv),
        "conv": shard_conv_channels(weights["conv"], rank, size, hk, hv, dk, dv),
        "z": rows(weights["z"], rank * hv_l * dv, hv_l * dv),
        "b": rows(weights["b"], rank * hv_l, hv_l),
        "a": rows(weights["a"], rank * hv_l, hv_l),
        "A_log": rows(weights["A_log"], rank * hv_l, hv_l),
        "dt_bias": rows(weights["dt_bias"], rank * hv_l, hv_l),
        "norm": weights["norm"],
        "out": weights["out"][:, rank * hv_l * dv : (rank + 1) * hv_l * dv].contiguous(),
    }


def prepare_gdn_weights(w: dict, device, dtype=torch.bfloat16, impls=("torch",)) -> dict:
    """Move (sharded) weights to the device in engine dtypes, plus the derived tensors some impls need.

    Matmul weights in ``dtype``; conv weight, A_log, dt_bias and norm weight in fp32 (tiny).
    The in_proj weight is stored once, concatenated: ``qkvzba`` = ``[qkv; z; b; a]`` (one GEMM; `in_proj_parts`
    gives the four row blocks as views). ``nki_fused`` needs the transposed in_proj weights augmented with a
    constant-one hidden block (see ``_fused_block_weights``).
    """
    parts = {k: w[k].to(dtype) for k in ("qkv", "z", "b", "a")}
    d = {
        "qkvzba": torch.cat([parts[k] for k in ("qkv", "z", "b", "a")]).contiguous(),
        "conv": w["conv"].float(),
        "A_log": w["A_log"].float(),
        "dt_bias": w["dt_bias"].float(),
        "norm": w["norm"].float(),
        "out": w["out"].to(dtype),
    }
    try:
        d["mask_pack"] = _mask_pack_cpu()  # gdn_cte constant, passed as a region input
    except ImportError:
        pass
    if "nki_fused" in impls:
        d.update(_fused_block_weights(parts))
    if "nki_fused2" in impls:
        d.update(_fused2_weights(d))
    if any(x in impls for x in ("nki_wy", "nki_wy_v2", "nki_wy_fused", "nki_wy_fused_in")):
        d.update(_wy_weights(d))
    if "nki_wy_fused_in" in impls:
        d.update(wy_fused_weights(d))
    elif "nki_wy_fused" in impls:
        d.update(wy_post_weights(d))
    return {k: v.to(device) for k, v in d.items()}


def in_proj_parts(w_qkvzba: torch.Tensor, conv_dim: int, hv: int, v_dim: int):
    """The row blocks (qkv [C, H], z [HV dv, H], b [HV, H], a [HV, H]) of the concatenated in_proj weight (views)."""
    return torch.split(w_qkvzba, [conv_dim, hv * v_dim, hv, hv], dim=0)


def dims_from_weights(w: dict, hidden: int | None = None, eps: float = 1e-6) -> GDNDims:
    hv = w["A_log"].shape[0]
    dv = w["norm"].shape[0]
    dk = dv
    hk = (w["conv"].shape[0] - hv * dv) // (2 * dk)
    return GDNDims(hidden or w["qkvzba"].shape[1], hk, hv, dk, dv, w["conv"].shape[1], eps)


# --------------------------------------------------------------------------------------------- nki plumbing


@lru_cache(maxsize=None)
def _nki(name: str):
    """wrap_nki(nkilib.experimental.gdn.<name>) (lazy import: the module also imports on CPU-only hosts)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.experimental import gdn as G

    return wrap_nki(getattr(G, name))


def _lnc() -> int:
    import os

    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


@lru_cache(maxsize=None)
def _mask_pack_cpu() -> torch.Tensor:
    from nkilib.experimental.gdn import build_mask_pack

    return torch.from_numpy(build_mask_pack())


def mask_pack(device) -> torch.Tensor:
    """Constant [N_MASKS, 128, 128] fp32 mask pack gdn_cte (schur) needs; build once, pass as an input."""
    return _mask_pack_cpu().to(device)


# silu(z0) ~= 1: the nkilib kernels gate with silu(z); feeding a constant z0 turns the gate into the constant
# silu(bf16(z0)), which is divided out of the norm weight. The real sigmoid(z) gate is applied in torch.
_SILU_ONE_Z = 1.2784645
_Z0_BF16 = float(torch.tensor(_SILU_ONE_Z, dtype=torch.bfloat16).float())
_SILU_Z0 = _Z0_BF16 / (1.0 + math.exp(-_Z0_BF16))

TKG_MAX_BH = 384
"""gdn_tkg keeps all of a core's heads' states in SBUF: B*HV per call must be <= 384 at LNC2 (B*HV=768 fails
"[NCC_IBIR229] State buffer allocation failed"; B*HV=3072 fails "Matmul moving free dimension 1536 exceeds max
512"). Larger batches are split into several kernel calls inside the same region."""

# --------------------------------------------------------------------------------------------- in_proj


def gdn_in_proj(x, w_qkv, w_z, w_b, w_a, v_dim):
    """x [..., H] -> mixed_qkv [..., C], z [..., HV, dv], b [..., HV], a [..., HV] (four GEMMs, as reference)."""
    z = F.linear(x, w_z)
    return F.linear(x, w_qkv), z.view(*z.shape[:-1], -1, v_dim), F.linear(x, w_b), F.linear(x, w_a)


def gdn_in_proj_fused(x, w_qkvzba, conv_dim, hv, v_dim):
    """Same as gdn_in_proj with one GEMM over the concatenated weight ``[qkv; z; b; a]``."""
    y = F.linear(x, w_qkvzba)
    vd = hv * v_dim
    mixed, z, b, a = torch.split(y, [conv_dim, vd, hv, hv], dim=-1)
    return mixed, z.reshape(*z.shape[:-1], hv, v_dim), b, a


# --------------------------------------------------------------------------------------------- conv


def _gather_rows(full: torch.Tensor, start: torch.Tensor, n: int) -> torch.Tensor:
    """full[start : start+n] along dim 0 for a device scalar ``start`` (static output shape)."""
    idx = torch.arange(n, device=full.device, dtype=torch.int64) + start.reshape(1).to(torch.int64)
    return full.index_select(0, idx)


def gdn_causal_conv1d(x, weight, conv_state, n_valid=None):
    """Prefill depthwise causal conv1d + SiLU for one request chunk (torch impl).

    x [T, C] (T may include padding at the tail), weight [C, K] fp32, conv_state [C, K-1] (zeros at sequence
    start). ``n_valid`` (int tensor [1], or None = T): the new state is the last K-1 RAW inputs ending at
    token n_valid-1, so padded tokens do not enter it. Returns (silu(conv) [T, C] in x.dtype, new_state [C, K-1]).
    """
    C, K = weight.shape
    T = x.shape[0]
    full = torch.cat([conv_state.to(x.dtype).t(), x], dim=0)  # [K-1+T, C]
    wf = weight.float()
    y = wf[:, 0] * full[0:T].float()
    for j in range(1, K):
        y = y + wf[:, j] * full[j : j + T].float()
    if n_valid is None:
        new_state = full[T:].t()
    else:
        new_state = _gather_rows(full, n_valid, K - 1).t()
    return F.silu(y).to(x.dtype), new_state.contiguous().to(conv_state.dtype)


def gdn_causal_conv1d_nki(x, weight, conv_state, n_valid=None):
    """Same contract; conv via nkilib ``gdn_conv1d_prefill`` on ``[1, C, K-1+T]`` (state prepended, because the
    kernel zero-pads on the left and has no incoming-state input). The new state is gathered in torch."""
    C, K = weight.shape
    T = x.shape[0]
    full = torch.cat([conv_state.to(x.dtype).t(), x], dim=0)  # [K-1+T, C]
    out, _ = _nki("gdn_conv1d_prefill")[_lnc()](full.t().unsqueeze(0).contiguous(), weight.float().contiguous())
    y = out[0, :, K - 1 :].t()
    if n_valid is None:
        new_state = full[T:].t()
    else:
        new_state = _gather_rows(full, n_valid, K - 1).t()
    return y.contiguous(), new_state.contiguous().to(conv_state.dtype)


def gdn_conv1d_decode(x, conv_state, weight, all_states: bool = False):
    """Decode conv for B requests x L tokens (L = 1 + MTP draft tokens) (torch impl).

    x [B, L, C], conv_state [B, C, K-1], weight [C, K]. Returns (y [B, L, C], state) where state is the final
    [B, C, K-1], or with ``all_states`` the state after every position [B, L, C, K-1].
    """
    B, L, C = x.shape
    K = weight.shape[1]
    full = torch.cat([conv_state.to(x.dtype).transpose(1, 2), x], dim=1)  # [B, K-1+L, C]
    wf = weight.float()
    y = wf[:, 0] * full[:, 0:L].float()
    for j in range(1, K):
        y = y + wf[:, j] * full[:, j : j + L].float()
    y = F.silu(y).to(x.dtype)
    if all_states:
        st = torch.stack([full[:, i + 1 : i + K] for i in range(L)], dim=1)  # [B, L, K-1, C]
        return y, st.transpose(2, 3).contiguous().to(conv_state.dtype)
    return y, full[:, L:].transpose(1, 2).contiguous().to(conv_state.dtype)


def gdn_conv1d_decode_nki(x, conv_state, weight, all_states: bool = False):
    """Same contract via nkilib ``gdn_conv1d_decode`` (one call per position; its window is [B, C, K], whose
    first column it discards, so the K-1-column state is padded with a zero column)."""
    B, L, C = x.shape
    K = weight.shape[1]
    st = conv_state.to(x.dtype)
    ys, sts = [], []
    kern = _nki("gdn_conv1d_decode")
    for i in range(L):
        win = torch.cat([st.new_zeros(B, C, 1), st], dim=2).contiguous()
        y, new = kern[_lnc()](x[:, i].unsqueeze(-1).contiguous(), win, weight.float().contiguous())
        st = new[:, :, 1:]
        ys.append(y[:, :, 0])
        sts.append(st)
    y = torch.stack(ys, dim=1)
    if all_states:
        return y, torch.stack(sts, dim=1).contiguous().to(conv_state.dtype)
    return y, st.contiguous().to(conv_state.dtype)


# --------------------------------------------------------------------------------------------- split / gating


def _l2norm(x, eps=1e-6):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + eps)


def gdn_split_qkv(mixed, num_k_heads, num_v_heads, k_dim, v_dim, expand: bool = True):
    """mixed [..., C] -> q, k [..., HV (or HK if not expand), dk] l2-normed (fp32), v [..., HV, dv]."""
    kd = num_k_heads * k_dim
    q, k, v = torch.split(mixed, [kd, kd, num_v_heads * v_dim], dim=-1)
    lead = mixed.shape[:-1]
    q = _l2norm(q.reshape(*lead, num_k_heads, k_dim))
    k = _l2norm(k.reshape(*lead, num_k_heads, k_dim))
    if expand and num_v_heads != num_k_heads:
        rep = num_v_heads // num_k_heads
        q = q.repeat_interleave(rep, dim=-2)
        k = k.repeat_interleave(rep, dim=-2)
    return q, k, v.reshape(*lead, num_v_heads, v_dim)


def gdn_gating(a, b, A_log, dt_bias, valid=None):
    """g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b), fp32.

    ``valid`` (bool/float broadcastable to a, optional): padded tokens get g = 0 and beta = 0, which makes the
    recurrence an exact identity on the state for those tokens (S*exp(0) = S, update beta*(...) = 0).
    """
    x = a.float() + dt_bias.float()
    g = -torch.exp(A_log.float()) * F.softplus(x, beta=1.0, threshold=20.0)
    beta = torch.sigmoid(b.float())
    if valid is not None:
        m = valid.to(g.dtype)
        g = g * m
        beta = beta * m
    return g, beta


# --------------------------------------------------------------------------------------------- prefill core


def _unit_lower_inverse(L: torch.Tensor) -> torch.Tensor:
    """(I + L)^-1 for strictly-lower-triangular L [..., C, C], C a power of two.

    Recursive block doubling (the Schur-complement merge gdn_cte uses): with Inv block-diagonal at block size
    bs, inv([[P, 0], [R, Q]]) = [[P^-1, 0], [-Q^-1 R P^-1, Q^-1]], i.e. Inv <- Inv - Inv (L o Off_bs) Inv.
    No powers of L are formed (stable like forward substitution); 2 log2(C) batched matmuls.
    """
    C = L.shape[-1]
    eye = torch.eye(C, device=L.device, dtype=L.dtype)
    inv = eye + torch.zeros_like(L)
    r = torch.arange(C, device=L.device)
    bs = 1
    while bs < C:
        # Off mask: rows in the second half of a 2bs pair, cols in the first half of the same pair.
        pair_r, pair_c = r[:, None] // (2 * bs), r[None, :] // (2 * bs)
        off = (pair_r == pair_c) & ((r[:, None] % (2 * bs)) >= bs) & ((r[None, :] % (2 * bs)) < bs)
        inv = inv - inv @ (L * off.to(L.dtype)) @ inv
        bs *= 2
    return inv


def _pad_rows(t: torch.Tensor, n: int) -> torch.Tensor:
    """Zero-pad dim 0 to n rows."""
    return torch.cat([t, t.new_zeros(n - t.shape[0], *t.shape[1:])], dim=0)


def gdn_chunked(q, k, v, g, beta, state, scale, chunk_size: int = 64):
    """Static-shape chunk-parallel (WY) gated delta rule (torch impl); math of reference ``gdn_chunked``.

    q, k [T, Hq, dk] (l2-normed; Hq = HV or HK, GQA-expanded here), v [T, HV, dv], g, beta [T, HV] fp32,
    state [HV, dk, dv] fp32 (zeros for a fresh sequence). T is padded internally to a multiple of
    ``chunk_size`` with g = beta = 0 (state-invariant). Intra-chunk work is batched over all chunks; the
    inter-chunk state recurrence is a Python-unrolled loop over T/chunk_size steps. fp32 throughout.
    Returns (o [T, HV, dv] fp32, final state [HV, dk, dv] fp32).
    """
    T, Hq, dk = q.shape
    HV, dv = v.shape[1], v.shape[2]
    if Hq != HV:
        q = q.repeat_interleave(HV // Hq, dim=1)
        k = k.repeat_interleave(HV // Hq, dim=1)
    Cs = chunk_size
    N = (T + Cs - 1) // Cs
    Tp = N * Cs
    qf, kf, vf, gf, bf = q.float() * scale, k.float(), v.float(), g.float(), beta.float()
    if Tp != T:
        # Known neuronx-cc 2.28 failure: as a STANDALONE region with bf16 q/k [127, 16, 128] inputs this padding
        # fails "[NCC_IBIR243] Access pattern out of bounds. Pattern: [[2048,128],[2048,1],[1,2048]]" (F.pad and
        # cat alike). Inside gdn_prefill (fp32 q/k from the l2norm) T=127 compiles and passes.
        qf, kf, vf, gf, bf = (_pad_rows(t, Tp) for t in (qf, kf, vf, gf, bf))
    # [HV, N, C, d]
    qc = qf.permute(1, 0, 2).reshape(HV, N, Cs, dk)
    kc = kf.permute(1, 0, 2).reshape(HV, N, Cs, dk)
    vc = vf.permute(1, 0, 2).reshape(HV, N, Cs, dv)
    gc = gf.t().reshape(HV, N, Cs)
    bc = bf.t().reshape(HV, N, Cs)
    G = torch.cumsum(gc, dim=-1)  # [HV, N, C]
    r = torch.arange(Cs, device=q.device)
    lower_incl = (r[:, None] >= r[None, :]).to(torch.float32)
    strict = (r[:, None] > r[None, :]).to(torch.float32)
    diff = G[..., :, None] - G[..., None, :]
    decay = torch.exp(diff * lower_incl) * lower_incl  # exp(G_i - G_j) on/below the diagonal, 0 above
    kk = kc @ kc.transpose(-1, -2)
    Lm = bc[..., :, None] * kk * decay * strict
    Ainv = _unit_lower_inverse(Lm)
    eG = torch.exp(G)
    U = Ainv @ (bc[..., None] * vc)
    W = Ainv @ ((bc * eG)[..., None] * kc)
    qk = (qc @ kc.transpose(-1, -2)) * decay
    qg = qc * eG[..., None]
    g_last = G[..., -1]  # [HV, N]
    kd = kc * torch.exp(g_last[..., None] - G)[..., None]
    kdT = kd.transpose(-1, -2)  # [HV, N, dk, C]
    eg_last = torch.exp(g_last)
    S = state.float()
    outs = []
    for n in range(N):
        Vp = U[:, n] - W[:, n] @ S
        outs.append(qg[:, n] @ S + qk[:, n] @ Vp)
        S = eg_last[:, n, None, None] * S + kdT[:, n] @ Vp
    o = torch.stack(outs, dim=1).reshape(HV, Tp, dv)[:, :T].permute(1, 0, 2)
    return o, S


def gdn_chunked_nki(q, k, v, g, beta, state, scale, chunk_size: int = 128, mask_pack=None):
    """Same contract via nkilib ``gdn_cte`` (schur, CHUNK=128, grid = LNC). q/k go in as bf16 [1, Hq, Tp, dk]
    with native GQA (Hq = HK preferred), T padded to a multiple of 128 with g = beta = 0. ``state`` is copied
    into the kernel's in/out recurrent_state buffer. Returns (o [T, HV, dv] bf16, state [HV, dk, dv] fp32)."""
    T, Hq, dk = q.shape
    HV, dv = v.shape[1], v.shape[2]
    Tp = max(128, (T + 127) // 128 * 128)
    p = Tp - T
    qb, kb, vb = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    gf, bf = g.float(), beta.float()
    if p:
        qb, kb, vb, gf, bf = (_pad_rows(t, Tp) for t in (qb, kb, vb, gf, bf))
    qh = qb.permute(1, 0, 2).unsqueeze(0).contiguous()
    kh = kb.permute(1, 0, 2).unsqueeze(0).contiguous()
    vh = vb.permute(1, 0, 2).unsqueeze(0).contiguous()
    gh = gf.t().unsqueeze(0).contiguous()
    bh = bf.t().unsqueeze(0).contiguous()
    st = state.float().reshape(1, HV, dk, dv).clone()
    # The mask pack MUST be a region input: baked in as a constant, neuronx-cc 2.28 spent > 15 min in
    # Tensorizer/MaskPropagation on the T=128 region (2026-10-24), vs ~4 s as an input.
    assert mask_pack is not None, "pass mask_pack (weights['mask_pack'] from prepare_gdn_weights) as an input"
    mp = mask_pack
    o, s = _nki("gdn_cte")[_lnc()](
        qh, kh, vh, gh, bh, scale=float(scale), mask_pack=mp, recurrent_state=st
    )
    return o[0, :, :T].permute(1, 0, 2), s[0]


# --------------------------------------------------------------------------------------------- decode core


def gdn_recurrent(q, k, v, g, beta, state, scale, all_states: bool = False):
    """Batched decode recurrence (torch impl), B requests x L tokens each (L = 1, or 1+k for MTP verify).

    q, k [B, L, Hq, dk] (l2-normed), v [B, L, HV, dv], g, beta [B, L, HV], state [B, HV, dk, dv] fp32.
    Per step: S = S*exp(g); u = beta*(v - k^T S); S += k u^T; o = (scale q)^T S.
    Returns (o [B, L, HV, dv] fp32, state [B, HV, dk, dv] or with all_states [B, L, HV, dk, dv]).
    """
    B, L, Hq, dk = q.shape
    HV = v.shape[2]
    if Hq != HV:
        q = q.repeat_interleave(HV // Hq, dim=2)
        k = k.repeat_interleave(HV // Hq, dim=2)
    S = state.float()
    outs, states = [], []
    # Memory-bound at large B (state 3 MB per request at tp=1): read S once through one batched matmul
    # [k; scale*q] @ S and write it once, using exp(g) S's linearity:
    #   kS1 = eg k^T S,  u = beta (v - kS1),  S' = eg S + k u^T,  o = eg (q^T S) + (q.k) u
    for t in range(L):
        qt, kt, vt = q[:, t].float() * scale, k[:, t].float(), v[:, t].float()
        eg = torch.exp(g[:, t].float())[..., None]  # [B, HV, 1]
        kq = torch.stack([kt, qt], dim=-2)  # [B, HV, 2, dk]
        kqS = torch.matmul(kq, S)  # [B, HV, 2, dv]
        u = (vt - eg * kqS[..., 0, :]) * beta[:, t].float()[..., None]
        outs.append(eg * kqS[..., 1, :] + (qt * kt).sum(-1, keepdim=True) * u)
        S = eg[..., None] * S + kt[..., :, None] * u[..., None, :]
        if all_states:
            states.append(S)
    o = torch.stack(outs, dim=1)
    return o, (torch.stack(states, dim=1) if all_states else S)


def _rms_norm_gated(o, z, norm_w, eps):
    """RMSNorm(o) * w * sigmoid(z) (Flash-Next output_gate_type = sigmoid), returns z.dtype."""
    of = o.float()
    y = of * torch.rsqrt(of.square().mean(-1, keepdim=True) + eps) * norm_w.float()
    return (y * torch.sigmoid(z.float())).to(z.dtype)


def gdn_decode_core(conv_out, z, a, b, A_log, dt_bias, norm_w, state, dims: GDNDims, all_states=False):
    """Decode core between conv and out_proj (torch impl): split + l2norm + gating + recurrence + gated norm.

    conv_out [B, L, C], z [B, L, HV, dv], a, b [B, L, HV], state [B, HV, dk, dv] fp32.
    Returns (y [B, L, HV, dv] in z.dtype = RMSNormGated(o, z), state(s) as gdn_recurrent).
    """
    q, k, v = gdn_split_qkv(conv_out, dims.hk, dims.hv, dims.dk, dims.dv, expand=False)
    g, beta = gdn_gating(a, b, A_log, dt_bias)
    o, S = gdn_recurrent(q, k, v, g, beta, state, dims.scale, all_states)
    return _rms_norm_gated(o.to(z.dtype), z, norm_w, dims.eps), S


def gdn_decode_core_nki(conv_out, z, a, b, A_log, dt_bias, norm_w, state, dims: GDNDims, all_states=False):
    """Same contract via nkilib ``gdn_tkg`` (l2norm, gating, recurrence and RMSNorm folded in the kernel).

    The kernel wants RAW GQA-expanded q/k [B*HV, dk]; it is called on batch slices of <= TKG_MAX_BH // HV
    requests (SBUF limit) and once per token for L > 1. Its SiLU(z) gate is neutralised with a constant
    z0 (silu(z0) folded into the norm weight); sigmoid(z) is applied here. Kernel eps is 1e-6 (= config).
    """
    B, L, C = conv_out.shape
    HV, dk, dv, rep = dims.hv, dims.dk, dims.dv, dims.rep
    kd = dims.key_dim
    q = conv_out[..., :kd].reshape(B, L, dims.hk, dk)
    k = conv_out[..., kd : 2 * kd].reshape(B, L, dims.hk, dk)
    v = conv_out[..., 2 * kd :].reshape(B, L, HV, dv)
    if rep != 1:
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)
    nb = max(1, TKG_MAX_BH // HV)
    nw = (norm_w.float() / _SILU_Z0).contiguous()
    kern = _nki("gdn_tkg")[_lnc()]
    S = state.float()
    ys, states = [], []
    for t in range(L):
        y_parts, s_parts = [], []
        for b0 in range(0, B, nb):
            bn = min(nb, B - b0)
            BH = bn * HV
            z0 = torch.full((BH, dv), _Z0_BF16, dtype=torch.bfloat16, device=conv_out.device)
            y_p, s_p = kern(
                q[b0 : b0 + bn, t].reshape(BH, dk).to(torch.bfloat16).contiguous(),
                k[b0 : b0 + bn, t].reshape(BH, dk).to(torch.bfloat16).contiguous(),
                v[b0 : b0 + bn, t].reshape(BH, dv).to(torch.bfloat16).contiguous(),
                b[b0 : b0 + bn, t].reshape(BH).float().contiguous(),
                a[b0 : b0 + bn, t].reshape(BH).float().contiguous(),
                A_log.float().contiguous(),
                dt_bias.float().contiguous(),
                z0,
                nw,
                S[b0 : b0 + bn].reshape(BH, dk, dv).contiguous(),
            )
            y_parts.append(y_p.reshape(bn, HV, dv))
            s_parts.append(s_p.reshape(bn, HV, dk, dv))
        y = torch.cat(y_parts) if len(y_parts) > 1 else y_parts[0]
        S = torch.cat(s_parts) if len(s_parts) > 1 else s_parts[0]
        ys.append((y.float() * torch.sigmoid(z[:, t].float())).to(z.dtype))
        if all_states:
            states.append(S)
    y = torch.stack(ys, dim=1)
    return y, (torch.stack(states, dim=1) if all_states else S)


# --------------------------------------------------------------------------------------------- output


def gdn_output(o, z, norm_w, out_w, eps, activation="sigmoid", dtype=torch.bfloat16):
    """o, z [..., HV, dv] -> out_proj(RMSNormGated(o, z)) [..., H]. TP: PARTIAL sum, caller all-reduces."""
    assert activation == "sigmoid"
    y = _rms_norm_gated(o.to(dtype), z.to(dtype), norm_w, eps)
    return F.linear(y.flatten(-2), out_w)


# --------------------------------------------------------------------------------------------- state pool

def decode_region_policy(bh: int) -> tuple[str, bool]:
    """(gather, core_barrier) defaults for a gdn_decode region holding bh = B*L*HV head states.

    Empirical (neuronx-cc 2.28 picks very different schedules for this region; device ms of the whole torch
    decode mixer, plain index gather / NKI gather / NKI gather + core barriers):
      tp=1 B=8   (bh  384): 1.76 / 1.74 / 1.23      tp=8 B=32  (bh  192): 0.51 / 0.52 / 0.34
      tp=1 B=64  (bh 3072): 18.2 / 6.46 / 3.78      tp=8 B=256 (bh 1536): 2.26 / 7.54 / 1.84
      tp=1 B=128 (bh 6144): 11.8 / 10.9 / 52.3      tp=1 B=256 (bh 12288): 19.2 / 60.0 / 106
    (no-pool region: tp=1 B=8 0.91, B=64 4.31, B=256 8.63). A barrier before the ssm SCATTER does not help
    decode (B=8 1.74 -> 5.45), so decode scatters without it; prefill needs it.
    """
    if bh < 192:  # tiny regions: barriers only add launches (tp=1 B=1: 0.36 ms plain vs 0.81 with them)
        return "index", False
    if bh <= 3072:
        return ("nki" if bh >= 384 else "index"), True
    if bh <= 6144:
        return "nki", False
    return "index", False


def _make_hbm_copy():
    try:
        import nki
        import nki.isa as nisa
        import nki.language as nl
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:  # CPU-only host
        return None

    @nki.jit
    def gdn_hbm_copy(src):
        out = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=src)
        return out

    return wrap_nki(gdn_hbm_copy)


_HBM_COPY = _make_hbm_copy()  # built at import time: defining an nki.jit kernel while dynamo traces fails

_GATHER_CHUNK = 1 << 16  # elements per DMA


def _make_pool_gather():
    try:
        import nki
        import nki.isa as nisa
        import nki.language as nl
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return None

    @nki.jit
    def gdn_pool_gather(pool, slots):
        """pool [S, N], slots [B] int32 -> out [B, N] = pool[slots]: one indirect DMA per (row, 64K chunk)
        (scalar_offset + indirect_dim, as nkilib moe_cte loads by a runtime block index). Rows are split over
        the LNC programs."""
        S, N = pool.shape
        B = slots.shape[0]
        out = nl.ndarray((B, N), dtype=pool.dtype, buffer=nl.shared_hbm)
        progs = nl.num_programs(0) if nl.program_ndim() else 1
        pid = nl.program_id(0) if nl.program_ndim() else 0
        per = (B + progs - 1) // progs
        b0 = pid * per
        b1 = min(B, b0 + per)
        for b in range(b0, b1):
            idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx[0, 0], src=slots.ap(pattern=[[1, 1], [1, 1]], offset=b))
            for c0 in range(0, N, _GATHER_CHUNK):
                n = min(_GATHER_CHUNK, N - c0)
                nisa.dma_copy(dst=out.ap(pattern=[[n, 1], [1, n]], offset=b * N + c0),
                              src=pool.ap(pattern=[[N, 1], [1, n]], offset=c0, scalar_offset=idx, indirect_dim=0))
        return out

    return wrap_nki(gdn_pool_gather)


_POOL_GATHER = _make_pool_gather()


def pool_gather_nki(pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """pool[slots] via the NKI indirect-DMA gather (bit-exact; 200 MB in 0.96 ms device time at LNC2)."""
    flat = pool.reshape(pool.shape[0], -1)
    out = _POOL_GATHER[_lnc()](flat, slots.reshape(-1).to(torch.int32))
    return out.reshape(slots.numel(), *pool.shape[1:])


def fusion_barrier(t: torch.Tensor) -> torch.Tensor:
    """Materialise ``t`` through a one-DMA NKI HBM->HBM copy. neuronx-cc cannot fuse a producer across a custom
    call, so a gathered state is read from a dense buffer instead of being re-gathered inside its consumers."""
    return _HBM_COPY[_lnc()](t.contiguous())


def gdn_state_gather(conv_pool, ssm_pool, slots, gather: str = "index"):
    """slots [B] int -> conv [B, C, K-1], ssm [B, HV, dk, dv].

    gather="index": ``pool[slots]`` (aten.index). Use it / ``pool[slots] = x`` (index_put_), NOT index_select /
    index_copy_: in a region that also computes on the gathered states, index_select + index_copy_ made the
    B=8 tp=1 decode mixer 9.4 ms device time vs 1.1 ms (no-pool region: 0.91 ms).
    gather="nki": the ssm state via ``pool_gather_nki`` (an NKI custom call, so neuronx-cc cannot fuse the
    gather into the consumers as indirect loads); see ``gdn_decode`` for when it wins.
    """
    if gather == "nki" and _POOL_GATHER is not None:
        return conv_pool[slots], pool_gather_nki(ssm_pool, slots)
    return conv_pool[slots], ssm_pool[slots]


def gdn_state_scatter(conv_pool, ssm_pool, slots, conv, ssm, barrier: bool = False):
    """In-place pool[slots] = state (index_put_; the compiled region aliases the pools in/out).

    ``barrier``: route the new ssm state through ``fusion_barrier`` before the scatter. When the SAME region
    gathered that state from the pool, neuronx-cc 2.28 otherwise lowers the read-compute-write chain to
    per-element DMA: torch prefill mixer T=16 tp=8 6.29 ms -> 0.32 ms with it (no-pool region 0.25 ms),
    tp=1 49 ms. See gdn.md for the decode numbers.
    """
    sl = slots.reshape(-1)
    ssm = ssm.reshape(-1, *ssm_pool.shape[1:]).to(ssm_pool.dtype)
    if barrier and _HBM_COPY is not None:
        ssm = fusion_barrier(ssm)
    conv_pool[sl] = conv.reshape(-1, *conv_pool.shape[1:]).to(conv_pool.dtype)
    ssm_pool[sl] = ssm


def gdn_reset_slots(conv_pool, ssm_pool, slots):
    """Zero the states of newly allocated slots (call before a request's first prefill chunk)."""
    B = slots.numel()
    conv_pool[slots] = conv_pool.new_zeros(B, *conv_pool.shape[1:])
    ssm_pool[slots] = ssm_pool.new_zeros(B, *ssm_pool.shape[1:])


def new_state_pools(num_slots: int, dims: GDNDims, device, conv_dtype=torch.bfloat16, ssm_dtype=torch.float32):
    conv = torch.zeros(num_slots, dims.conv_dim, dims.kconv - 1, dtype=conv_dtype, device=device)
    ssm = torch.zeros(num_slots, dims.hv, dims.dk, dims.dv, dtype=ssm_dtype, device=device)
    return conv, ssm


# --------------------------------------------------------------------------------------------- whole mixer


def gdn_prefill(x, w, conv_pool, ssm_pool, slot, n_valid, dims: GDNDims, impl: str = "torch",
                core_barrier: bool = True):
    """Whole GDN mixer for ONE request chunk, in_proj .. out_proj, with state read/write in the pools.

    x [T, H] bf16 (T = bucket; tokens >= n_valid are padding), slot [1] int64, n_valid [1] int64.
    Padding semantics: padded tokens are masked to g = beta = 0 (state unchanged) and excluded from the conv
    state; their output rows are finite garbage the caller ignores. Returns y [T, H] (TP partial sum) and
    mutates conv_pool[slot], ssm_pool[slot].
    impl: "torch" (conv + chunked core in torch), "nki" (gdn_conv1d_prefill + gdn_cte) or "nki_wy" (plan 40's fused
    kernel: `gdn_prefill_windows` with one window; it writes ssm_pool itself, the consumed-pools contract).
    """
    if impl in ("nki_wy", "nki_wy_v2", "nki_wy_fused"):
        return gdn_prefill_windows(x, w, conv_pool, ssm_pool, n_valid.reshape(1), slot.reshape(1), dims, x.shape[0],
                                   impl=impl)
    T = x.shape[0]
    mixed, z, b, a = gdn_in_proj_fused(x, w["qkvzba"], dims.conv_dim, dims.hv, dims.dv)
    conv_s, ssm_s = gdn_state_gather(conv_pool, ssm_pool, slot)
    conv_fn = gdn_causal_conv1d_nki if impl == "nki" else gdn_causal_conv1d
    y, new_conv = conv_fn(mixed, w["conv"], conv_s[0], n_valid)
    valid = (torch.arange(T, device=x.device) < n_valid.reshape(1))[:, None]
    g, beta = gdn_gating(a, b, w["A_log"], w["dt_bias"], valid)
    q, k, v = gdn_split_qkv(y, dims.hk, dims.hv, dims.dk, dims.dv, expand=False)
    if impl == "nki":
        o, S = gdn_chunked_nki(q, k, v, g, beta, ssm_s[0], dims.scale, mask_pack=w["mask_pack"])
    else:
        if core_barrier and _HBM_COPY is not None:
            # Without these, neuronx-cc fuses the front end into the unrolled chunk loop: tp=8 T=4096 region
            # 44.6 ms vs 3.3 ms with barriers (core alone 2.4 ms).
            q, k, v, g, beta = (fusion_barrier(t) for t in (q, k, v, g, beta))
        o, S = gdn_chunked(q, k, v, g, beta, ssm_s[0], dims.scale)
        if core_barrier and _HBM_COPY is not None:
            o = fusion_barrier(o)
    out = gdn_output(o, z, w["norm"], w["out"], dims.eps, "sigmoid", x.dtype)
    gdn_state_scatter(conv_pool, ssm_pool, slot, new_conv.unsqueeze(0), S.unsqueeze(0), barrier=True)
    return out


def gdn_decode(x, w, conv_pool, ssm_pool, slots, out_slots, dims: GDNDims, impl: str = "torch",
               gather: str | None = None, barrier: bool = False, core_barrier: bool | None = None):
    """Whole GDN mixer for B decode requests x L tokens (L = 1, or 1+k for MTP verify), with pool I/O.

    x [B, L, H] bf16; slots [B] int64 (states read); out_slots [B, L] int64: the state after token j of
    request i is written to out_slots[i, j] (for L = 1 pass slots[:, None]; for MTP verify the engine keeps
    L candidate slots and adopts the one of the last accepted token). Padded batch rows should point at a
    scratch slot. Returns y [B, L, H] (TP partial sum).
    impl: "torch", "nki" (conv decode kernel + gdn_tkg), "nki_fused" (gdn_block_tkg, L = 1 only), "nki_fused2" (one
    NKI kernel from the in_proj output to the out_proj input that writes the ssm pool itself).
    CONTRACT of "nki_fused2" (consumed pools, as glm5_flash's kda_decode_in_place): the kernel writes ssm_pool behind
    torch's back (no index_put, so the compiled region does not see a mutation; conv_pool is written by index_put).
    A region calling it must not read or pass on the two pools after the call (it could see the old values); the next
    region (next layer / step) sees the new states. Rows must write distinct out_slots, except padded rows, which share
    scratch slot 0 (its contents are undefined afterwards, as with index_put).
    gather: "index" | "nki"; core_barrier: fusion barriers around the torch decode core; None = the measured
    ``decode_region_policy``. barrier: fusion barrier before the ssm scatter (off: slower for decode).
    """
    B, L, _ = x.shape
    if impl == "nki_fused2":
        return _decode_fused2(x, w, conv_pool, ssm_pool, slots, out_slots, dims)
    if gather is None or core_barrier is None:
        # MTP verify (L > 1, all per-position states): the barriers/NKI gather hit compile cliffs (tp=1 L=4
        # B=5: 46 ms with them vs 1.3 ms without), so verify uses the plain path.
        g_auto, cb_auto = decode_region_policy(B * dims.hv) if L == 1 else ("index", False)
        gather = g_auto if gather is None else gather
        core_barrier = cb_auto if core_barrier is None else core_barrier
    conv_s, ssm_s = gdn_state_gather(conv_pool, ssm_pool, slots, gather)
    allst = L > 1
    if impl == "nki_fused":
        assert L == 1, "gdn_block_tkg handles one token per request"
        yh, new_conv, S = _block_tkg(x[:, 0], w, conv_s, ssm_s, dims)
        w_z = in_proj_parts(w["qkvzba"], dims.conv_dim, dims.hv, dims.dv)[1]
        z = F.linear(x, w_z).reshape(B, L, dims.hv, dims.dv)
        yh = (yh.float() * torch.sigmoid(z.float())).to(x.dtype)
        out = F.linear(yh.flatten(-2), w["out"])
        gdn_state_scatter(conv_pool, ssm_pool, out_slots.reshape(-1), new_conv, S, barrier)
        return out
    mixed, z, b, a = gdn_in_proj_fused(x, w["qkvzba"], dims.conv_dim, dims.hv, dims.dv)
    if impl == "nki":
        y, new_conv = gdn_conv1d_decode_nki(mixed, conv_s, w["conv"], allst)
        yh, S = gdn_decode_core_nki(y, z, a, b, w["A_log"], w["dt_bias"], w["norm"], ssm_s, dims, allst)
    else:
        y, new_conv = gdn_conv1d_decode(mixed, conv_s, w["conv"], allst)
        if core_barrier and _HBM_COPY is not None:
            y, z, a, b = (fusion_barrier(t) for t in (y, z, a, b))
        yh, S = gdn_decode_core(y, z, a, b, w["A_log"], w["dt_bias"], w["norm"], ssm_s, dims, allst)
        if core_barrier and _HBM_COPY is not None:
            yh = fusion_barrier(yh)
    out = F.linear(yh.flatten(-2), w["out"])
    gdn_state_scatter(conv_pool, ssm_pool, out_slots.reshape(-1), new_conv, S, barrier)
    return out


# --------------------------------------------------------------------------------------------- nki_fused


def _fused_block_weights(d: dict) -> dict:  # d: the in_proj parts qkv, z, b, a (host)
    """Weights for gdn_block_tkg. The kernel computes z = hidden @ W_in_z and gates with silu(z); to get a
    constant gate we append a 128-wide hidden block that is 1 in its first column (``hidden_aug``) and give
    W_in_z only that row (= z0): in-kernel z == bf16(z0) for every channel. All other weights get zero rows
    for the extra block. Real z (sigmoid gate) is computed in torch. Cost: the kernel reads a zero
    [H+128, value_dim] W_in_z."""
    H = d["qkv"].shape[1]
    vd = d["z"].shape[0]
    pad = torch.zeros(128, dtype=d["qkv"].dtype)

    def aug(wt):  # nn.Linear weight [out, H] -> kernel layout [H+128, out]
        return torch.cat([wt.t(), pad[:, None].expand(128, wt.shape[0])], dim=0).contiguous()

    wz = torch.zeros(H + 128, vd, dtype=d["z"].dtype)
    wz[H] = _Z0_BF16
    return {
        "blk_qkv": aug(d["qkv"]),
        "blk_z": wz,
        "blk_a": aug(d["a"]),
        "blk_b": aug(d["b"]),
        "blk_norm": (d["norm"].float() / _SILU_Z0).contiguous(),
    }


def _block_tkg(x, w, conv_s, ssm_s, dims: GDNDims):
    """x [B, H] -> (RMSNorm(o)*w [B, 1, HV, dv] bf16, conv state [B, C, K-1], ssm [B, HV, dk, dv])."""
    B, H = x.shape
    hid = torch.cat([x, x.new_zeros(B, 128)], dim=1)
    hid[:, H] = 1.0
    win = torch.cat([conv_s.new_zeros(B, conv_s.shape[1], 1), conv_s], dim=2).to(torch.bfloat16).contiguous()
    core, new_conv, S = _nki("gdn_block_tkg")[1](
        hid.unsqueeze(1).contiguous(),
        w["blk_qkv"],
        w["blk_z"],
        w["blk_a"],
        w["blk_b"],
        w["conv"].float().contiguous(),
        win,
        w["A_log"].float().contiguous(),
        w["dt_bias"].float().contiguous(),
        w["blk_norm"],
        ssm_s.float().contiguous(),
    )
    return core.reshape(B, 1, dims.hv, dims.dv), new_conv[:, :, 1:], S


# --------------------------------------------------------------------------------------------- nki_fused2


def _fused2_weights(d: dict) -> dict:
    """gdn_decode_fused_tkg constants: conv taps channel-major [128, C/128, K] fp32 and the aux block
    [128, 1 + 2 HV] fp32 = [norm weight | dt_bias (replicated) | -exp(A_log) (replicated)]."""
    conv = d["conv"].float()
    C, K = conv.shape
    hv = d["A_log"].shape[0]
    cm = conv.reshape(C // 128, 128, K).permute(1, 0, 2).contiguous()
    aux = torch.cat([d["norm"].float().reshape(128, 1), d["dt_bias"].float().reshape(1, hv).expand(128, hv),
                     (-torch.exp(d["A_log"].float())).reshape(1, hv).expand(128, hv)], dim=1).contiguous()
    return {"conv_cm": cm, "gdn_aux": aux}


_K2: dict = {}


def _fused2_kernel():
    if "k" not in _K2:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_decode_nki as K

        _K2["k"] = wrap_nki(nki.jit(K.gdn_decode_fused_tkg))
    return _K2["k"]


def _decode_fused2(x, w, conv_pool, ssm_pool, slots, out_slots, dims: GDNDims):
    """impl="nki_fused2": in_proj GEMM -> gdn_decode_fused_tkg (LNC2 grid) -> out_proj GEMM. The kernel reads the
    pools by slot and stores the B L new ssm states into ssm_pool at out_slots itself (slots clamped to the pool;
    consumed-pools contract, see gdn_decode); the B L new conv states (in the conv pool's dtype, bf16 or fp32) go to
    conv_pool by index_put."""
    B, L, H = x.shape
    S = conv_pool.shape[0]
    yin = F.linear(x.reshape(B * L, H), w["qkvzba"])
    sl = slots.reshape(1, B).clamp(0, S - 1).to(torch.int32)
    osl = out_slots.reshape(1, B * L).clamp(0, S - 1).to(torch.int32)
    yh, new_conv = _fused2_kernel()[2](yin, conv_pool.view(S, -1), ssm_pool.view(S, -1), sl, w["conv_cm"],
                                       w["gdn_aux"], osl)
    conv_pool[out_slots.reshape(-1)] = new_conv.reshape(B * L, *conv_pool.shape[1:])
    return F.linear(yh, w["out"]).reshape(B, L, -1)


def fused2_self_test(w, dims: GDNDims, device, B: int = 4, L: int = 2, conv_dtype=torch.bfloat16, run=None,
                     log=print, ssm_dtype=torch.float32) -> dict:
    """Device self-test of impl "nki_fused2" against "torch" on fixed inputs at a decode shape (B x L; the engine
    passes its largest decode bucket and 1 + MTP draft tokens, and its conv-pool dtype), with the engine's padded row on
    scratch slot 0 and one position written over its own read slot. The conv pool holds BF16 activations (also in an
    fp32 pool, as the engine's). Raises RuntimeError on a mismatch: y rel > 1e-2, a written conv state not bitwise
    equal, ssm rel > 1e-4, a non-written slot changed, or non-finite output. ``run(fn, *args)``: how to run one region
    (default: ``runtime.compile`` on ``device``)."""
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            return rt_compile(fn)(*args).cpu()

    g = torch.Generator().manual_seed(1234)
    S = 1 + B + B * L
    cp, sp = new_state_pools(S, dims, "cpu", conv_dtype, ssm_dtype=ssm_dtype)
    cp.copy_(torch.randn(cp.shape, generator=g).bfloat16().to(conv_dtype))
    sp.copy_((torch.randn(sp.shape, generator=g) * 0.05).to(ssm_dtype))
    x = torch.randn(B, L, dims.hidden, generator=g).bfloat16()
    slots = torch.arange(1, B + 1)
    oslots = torch.arange(B + 1, B + 1 + B * L).reshape(B, L)
    slots[B - 1], oslots[B - 1] = 0, 0  # padded row
    oslots[0, 0] = slots[0]  # position 0 written over its own read slot
    impl = "nki_fused2"
    res = {}
    for im in ("torch", impl):
        c, s = cp.clone().to(device), sp.clone().to(device)

        def fn(x, c, s, sl, osl, im=im):
            return gdn_decode(x, w, c, s, sl, osl, dims, impl=im).contiguous()

        y = run(fn, x.to(device), c, s, slots.to(device), oslots.to(device))
        res[im] = (y.float(), c.cpu(), s.cpu())
    (yt, ct, st), (yf, cf, sf) = res["torch"], res[impl]
    n = B - 1
    o = oslots[:n].reshape(-1)
    keep = torch.ones(S, dtype=torch.bool)
    keep[o] = False
    keep[0] = False
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))  # noqa: E731
    tol_ssm = 5e-3 if ssm_dtype == torch.bfloat16 else 1e-4
    r = dict(rel_y=rel(yf[:n], yt[:n]), conv_equal=bool(torch.equal(cf[o], ct[o])), rel_ssm=rel(sf[o], st[o]),
             untouched=bool(torch.equal(sf[keep], sp[keep]) and torch.equal(cf[keep], cp[keep])),
             finite=bool(torch.isfinite(yf[:n]).all()))
    ok = r["rel_y"] < 1e-2 and r["conv_equal"] and r["rel_ssm"] < tol_ssm and r["untouched"] and r["finite"]
    log(f"gdn_decode {impl} self-test (B={B} L={L} conv {str(conv_dtype).split('.')[-1]} "
        f"ssm {str(ssm_dtype).split('.')[-1]}) {'ok' if ok else 'FAILED'}: {r}")
    if not ok:
        raise RuntimeError(f"gdn_decode {impl} self-test failed: {r}")
    return r


# --------------------------------------------------------------------------------------------- nki_wy (plan 40)
# Varlen prefill: NS segments (static count, runtime lengths) packed back to back from token 0 of x [T, H]; tokens
# past the last segment are padding. The fused NKI kernel (gdn_prefill_nki.gdn_prefill_wy_packed) runs on chunks in
# which every segment starts a 128-row chunk (NC = T / 128 + NS - 1 static chunks; a segment's last chunk and the
# trailing chunks are padded). in_proj runs on the packed rows (channel-major output; NS > 1: with PACK_LP = 128
# zero columns before and 128 after). The kernel reads each chunk at a dynamic column offset and writes its output
# rows back to their packed rows, so out_proj runs on the packed rows and no row gathers run outside the kernel.
# NS = 1 uses the aligned layout (identical to the packed one).

# Limit: (HV / 2) x NC <= 128 gate rows per program, e.g. TP4 (12 V heads) T 2048: <= 6 segments (6 x 21 = 126);
# TP8 (6 V heads) T 2048: <= 27 segments.


def wy_masks_np():
    """Constant WY mask pack [128, 11, 128] fp32 (pure numpy, matches gdn_prefill_nki.wy_masks_np; zero nki import)."""
    import numpy as np

    D = 128
    levels = (1, 2, 4, 8, 16, 32, 64)
    r = np.arange(D)[:, None]
    c = np.arange(D)[None, :]
    m = np.zeros((4 + len(levels), D, D), dtype=np.float32)
    m[0] = r == c
    m[1] = r > c
    m[2] = np.where(c >= r, 0.0, -1.0e30)
    m[3] = 1.0
    for li, bs in enumerate(levels):
        offt = ((r // (2 * bs)) == (c // (2 * bs))) & ((r % (2 * bs)) < bs) & ((c % (2 * bs)) >= bs)
        m[4 + li] = (r == c).astype(np.float32) - offt.astype(np.float32)
    return np.ascontiguousarray(m.transpose(1, 0, 2))


def _wy_weights(d: dict) -> dict:
    """gdn_prefill_wy constants: conv taps channel-major [128, C/128, 4] fp32, the norm weight [128, 1], the per-head
    gate constants [HV, 2] = (dt_bias, -exp(A_log)) and the kernel's mask pack [128, NMASK, 128] fp32."""
    conv = d["conv"].float()
    C, K = conv.shape
    return {"conv_cm": conv.reshape(C // 128, 128, K).permute(1, 0, 2).contiguous(),
            "wy_nw": d["norm"].float().reshape(128, 1).contiguous(),
            "wy_gx": torch.stack([d["dt_bias"].float(), -torch.exp(d["A_log"].float())], dim=1).contiguous(),
            "wy_masks": torch.from_numpy(wy_masks_np())}


def wy_post_weights(d: dict) -> dict:
    """Pure-BF16 LNC2-split out_proj weight (`wy_wo [2, 128, HV, H//2]`, own VP heads first) for
    `gdn_prefill_post_wy_v2` (ZERO extra in_proj weight copies; only 7.8 MB/layer at TP4!)."""
    out_w = d["out"].to(torch.bfloat16)
    H = out_w.shape[0]
    HO = H // WY_GRID
    HV = d["A_log"].shape[0]
    VP = HV // WY_GRID
    assert H % (WY_GRID * 128) == 0 and HV % WY_GRID == 0, (H, HV)
    wo = []
    for p in range(WY_GRID):
        op = out_w[p * HO:(p + 1) * HO].reshape(HO, HV, 128)
        if p == 1:
            op = torch.cat([op[:, VP:, :], op[:, :VP, :]], dim=1)
        wo.append(op.permute(2, 1, 0).contiguous())
    return {"wy_wo": torch.stack(wo, dim=0).contiguous()}


def wy_fused_weights(d: dict) -> dict:
    """Pure-BF16 LNC2-split weight tensors for `gdn_prefill_fused_wy_v2` (Track B2; zero FP8 weight quantization).
    Re-packs `qkvzba` and `out` offline into program-major tile layouts:
      - `wy_wi_qkvba`: `[2, 128, KH, NTL*128 + 2*BA_PAD]` BF16 (`q | k | v | b_pad8 | a_pad8`)
      - `wy_wi_z`    : `[2, 128, KH, VP*128]` BF16
      - `wy_wo`      : `[2, 128, HV, H//2]` BF16 (program p's own VP heads first, then peer's VP heads)."""
    BA_PAD = 8
    qkvzba = d["qkvzba"].to(torch.bfloat16)
    out_w = d["out"].to(torch.bfloat16)
    H = qkvzba.shape[1]
    KH = H // 128
    HO = H // WY_GRID
    HV = d["A_log"].shape[0]
    VP = HV // WY_GRID
    C3 = d["conv"].shape[0]
    HK = (C3 - HV * 128) // (2 * 128)
    KP = HK // WY_GRID
    assert VP <= BA_PAD and HK % WY_GRID == 0 and H % (WY_GRID * 128) == 0, (H, HK, HV)

    q_w = qkvzba[0:HK * 128].reshape(HK, 128, H)
    k_w = qkvzba[HK * 128:2 * HK * 128].reshape(HK, 128, H)
    v_w = qkvzba[2 * HK * 128:C3].reshape(HV, 128, H)
    z_w = qkvzba[C3:C3 + HV * 128].reshape(HV, 128, H)
    b_w = qkvzba[C3 + HV * 128:C3 + HV * 128 + HV]
    a_w = qkvzba[C3 + HV * 128 + HV:C3 + HV * 128 + 2 * HV]

    wi_qkvba, wi_z, wo = [], [], []
    for p in range(WY_GRID):
        qp = q_w[p * KP:(p + 1) * KP].reshape(KP * 128, H)
        kp = k_w[p * KP:(p + 1) * KP].reshape(KP * 128, H)
        vp = v_w[p * VP:(p + 1) * VP].reshape(VP * 128, H)
        bp = F.pad(b_w[p * VP:(p + 1) * VP], (0, 0, 0, BA_PAD - VP))
        ap = F.pad(a_w[p * VP:(p + 1) * VP], (0, 0, 0, BA_PAD - VP))
        cat = torch.cat([qp, kp, vp, bp, ap], dim=0)
        wi_qkvba.append(cat.reshape(-1, KH, 128).permute(2, 1, 0).contiguous())
        zp = z_w[p * VP:(p + 1) * VP].reshape(VP * 128, H)
        wi_z.append(zp.reshape(-1, KH, 128).permute(2, 1, 0).contiguous())
        op = out_w[p * HO:(p + 1) * HO].reshape(HO, HV, 128)
        if p == 1:
            op = torch.cat([op[:, VP:, :], op[:, :VP, :]], dim=1)
        wo.append(op.permute(2, 1, 0).contiguous())
    return {
        "wy_wi_qkvba": torch.stack(wi_qkvba, dim=0).contiguous(),
        "wy_wi_z": torch.stack(wi_z, dim=0).contiguous(),
        "wy_wo": torch.stack(wo, dim=0).contiguous(),
    }


_KWY: dict = {}


def _wy_kernel():
    if "k" not in _KWY:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_prefill_nki as K

        _KWY["k"] = wrap_nki(nki.jit(K.gdn_prefill_wy_packed))
    return _KWY["k"]


def _wy_v2_kernel(name: str = "wy_v2_cpw4"):
    if name not in _KWY:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_prefill_v2_nki as KV2

        _KWY[name] = wrap_nki(nki.jit(KV2.WY_V2_VARIANTS[name]))
    return _KWY[name]


def _wy_post_kernel(name: str = "wy_post_cpw4"):
    if name not in _KWY:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_prefill_v2_nki as KV2

        _KWY[name] = wrap_nki(nki.jit(KV2.WY_POST_VARIANTS[name]))
    return _KWY[name]


def _wy_fused_kernel(name: str = "wy_fused_cpw4"):
    if name not in _KWY:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import gdn_prefill_v2_nki as KV2

        _KWY[name] = wrap_nki(nki.jit(KV2.WY_FUSED_VARIANTS[name]))
    return _KWY[name]


def wy_num_chunks(T: int, ns: int) -> int:
    return T // 128 + ns - 1


def _cumsum_small(v: torch.Tensor) -> torch.Tensor:
    """Inclusive cumsum of a short int64 vector by a triangular compare-and-sum (device regions avoid int64 cumsum)."""
    n = v.numel()
    i = torch.arange(n, device=v.device, dtype=torch.int64)
    return (v.reshape(1, n) * (i.reshape(1, n) <= i.reshape(n, 1)).to(v.dtype)).sum(1)


def wy_chunk_plan(seg_len: torch.Tensor, T: int):
    """Chunk tables of the aligned layout (device-side torch ops, static shapes) for segment lengths seg_len [NS].
    Returns dict: seg [NC] (segment of each chunk, NS for trailing chunks), within [NC] (chunk index inside its
    segment), f [NC] bool (first chunk of a segment), nv [NC] (valid rows), last [NC] bool (last chunk of a segment),
    cst [NS] (first chunk of each segment), sst [NS] (first token), nch [NS]."""
    ns = seg_len.numel()
    nc = wy_num_chunks(T, ns)
    L = seg_len.reshape(-1).to(torch.int64)
    nch = torch.div(L + 127, 128, rounding_mode="floor")
    cend = _cumsum_small(nch)
    cst = cend - nch
    sst = _cumsum_small(L) - L
    c = torch.arange(nc, device=L.device, dtype=torch.int64)
    seg = (cend.reshape(1, ns) <= c.reshape(nc, 1)).to(torch.int64).sum(1)  # [NC]; NS = trailing chunk
    real = seg < ns
    segc = seg.clamp(max=ns - 1)
    within = c - cst[segc]
    f = (within == 0) & real
    nv = torch.where(real, (L[segc] - within * 128).clamp(0, 128), torch.zeros_like(within))
    last = real & (within == nch[segc] - 1)
    return dict(seg=seg, segc=segc, real=real, within=within, f=f, nv=nv, last=last, cst=cst, sst=sst, nch=nch, L=L,
                nc=nc)


WY_GRID = 2  # the kernel's LNC2 grid (gaux / vmask carry each program's V heads)


def wy_kernel_inputs(x, w, conv_pool, ssm_pool, seg_len, seg_slot, dims: GDNDims, pad_side: str = "x"):
    """in_proj and gdn_prefill_wy_packed's arguments for a packed varlen chunk (see gdn_prefill_varlen); NS > 1: the
    packed layout, NS = 1: the aligned one. pad_side (packed): the zero columns around the tokens come from zero rows
    of x ("x": one GEMM with N = T + 256) or from padding the in_proj output ("y": the GEMM at N = T, then a pad).
    Returns (args, aux): args = (yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows); aux = dict(plan,
    sl (segment slots), new_conv [NS, C3, 3])."""
    from .gdn_prefill_nki import PACK_LP, PACK_PAD

    T, H = x.shape
    assert T % 128 == 0, f"gdn_prefill_varlen needs T a multiple of 128, got {T}"
    ns = seg_len.numel()
    plan = wy_chunk_plan(seg_len, T)
    nc = plan["nc"]
    hv = w["wy_gx"].shape[0]
    vp = hv // WY_GRID
    assert ns >= 1 and vp * nc <= 128, f"gdn_prefill_varlen: {ns} segments at T={T}, {hv} V heads"
    S = ssm_pool.shape[0]
    C3 = dims.conv_dim
    dev = x.device
    packed = ns > 1
    sl = seg_slot.reshape(-1).to(torch.int64).clamp(0, S - 1)
    segc, f, nv = plan["segc"], plan["f"], plan["nv"]
    t = torch.arange(128, device=dev, dtype=torch.int64)
    lslot = sl[segc]
    ff = f.to(torch.float32)
    cs = conv_pool[lslot].to(torch.bfloat16).permute(1, 0, 2)  # [C3, NC, 3] each chunk's slot conv state
    # chunk c's first packed token (trailing chunks: 0)
    tok0 = torch.where(plan["real"], plan["sst"][segc] + plan["within"] * 128, torch.zeros_like(segc))
    if packed:
        if pad_side == "x":  # zero rows of x around the tokens -> zero columns of yT
            yT = torch.matmul(w["qkvzba"], F.pad(x, (0, 0, PACK_LP, PACK_PAD - PACK_LP)).t())
        else:
            yT = F.pad(torch.matmul(w["qkvzba"], x.t()), (PACK_LP, PACK_PAD - PACK_LP))  # [Cin, PACK_LP + T + 128]
        pre = (cs * ff.to(torch.bfloat16).reshape(1, nc, 1)).contiguous()
        col0 = PACK_LP
        # output row of chunk c's row t: a valid row its packed token; the k-th padding row (aligned order) the
        # unused packed row total + k, or T (skipped) once those run out: every yh row is written exactly once
        ci = torch.arange(nc, device=dev, dtype=torch.int64).reshape(1, nc) * 128 + t.reshape(128, 1)
        prank = ci - _cumsum_small(nv).reshape(1, nc)
        total = plan["L"].sum()
        pad_row = torch.where(total + prank < T, total + prank, torch.full_like(prank, T))
        orow = torch.where(t.reshape(128, 1) < nv.reshape(1, nc), tok0.reshape(1, nc) + t.reshape(128, 1),
                           pad_row).to(torch.int32)
    else:
        yT = torch.matmul(w["qkvzba"], x.t())  # [Cin, T]: NS = 1, the aligned layout is the packed one
        y3 = yT[:C3].reshape(C3, nc, 128)
        prev = torch.cat([y3[:, :1, 125:128], y3[:, :-1, 125:128]], dim=1)
        pre = torch.where(f.reshape(1, nc, 1), cs, prev).contiguous()
        col0 = 0
        orow = torch.zeros((128, nc), device=dev, dtype=torch.int32)
    # new conv state per segment: the last 3 raw inputs of [old state | segment tokens]
    old = conv_pool[sl].to(torch.bfloat16)  # [NS, C3, 3]
    j = plan["L"].reshape(ns, 1) - 3 + torch.arange(3, device=dev, dtype=torch.int64).reshape(1, 3)
    colx = (col0 + plan["sst"].reshape(ns, 1) + j.clamp(min=0)).reshape(-1).clamp(max=yT.shape[1] - 1)
    fromx = yT[:C3].index_select(1, colx).reshape(C3, ns, 3).permute(1, 0, 2)
    oldtap = old.gather(2, (3 + j).clamp(0, 2).reshape(ns, 1, 3).expand(ns, C3, 3))
    new_conv = torch.where((j >= 0).reshape(ns, 1, 3), fromx, oldtap)
    # kernel tables
    vmask = (t.reshape(1, 1, 128) < nv.reshape(nc, 1, 1)).to(torch.float32).expand(nc, vp, 128)
    vmask = vmask.reshape(nc * vp, 128).contiguous()
    cf = torch.stack([ff, 1.0 - ff]).reshape(1, 2, nc).expand(128, 2, nc).contiguous()
    gaux = w["wy_gx"].reshape(WY_GRID, 1, vp, 2).expand(WY_GRID, nc, vp, 2).reshape(WY_GRID, nc * vp, 2)
    gaux = gaux.contiguous()
    sslot = torch.where(plan["last"], lslot, torch.zeros_like(lslot))
    tap0 = tok0 + (PACK_LP - 3) if packed else tok0  # packed: yT column of each chunk's first conv tap
    tabs = [lslot.clamp(0, S - 1), sslot.clamp(0, S - 1)] + ([tap0] if packed else [])  # width: the kernel's layout
    slots = torch.cat(tabs).to(torch.int32).reshape(1, len(tabs) * nc)
    args = (yT, pre, vmask, cf, gaux, w["conv_cm"], w["wy_nw"], w["wy_masks"], slots, orow, ssm_pool.view(S, -1))
    return args, dict(plan=plan, sl=sl, new_conv=new_conv)


def gdn_prefill_varlen(x, w, conv_pool, ssm_pool, seg_len, seg_slot, dims: GDNDims, impl: str = "nki_wy",
                       pad_side: str = "x"):
    """Whole GDN mixer for a packed varlen chunk (impl "nki_wy"): x [T, H] bf16 with NS segments packed from token 0
    (seg_len [NS] int64, lengths at runtime, NS static; a length-0 segment is skipped), seg_slot [NS] int64 each
    segment's pool slot (its incoming states: zeros for a fresh request, the stored state for a prefix-cached or
    continuing one; its final states are written there). Returns y [T, H] (TP partial sum; rows past the last
    segment are finite garbage: padding outputs). The kernel writes ssm_pool behind torch's back (consumed-pools
    contract, see gdn_decode); conv_pool is written by index_put. Segments must use distinct slots; slot 0 is the
    scratch slot (the kernel stores every non-final chunk's state there), never a segment's. pad_side: see
    wy_kernel_inputs."""
    assert impl == "nki_wy", impl
    args, aux = wy_kernel_inputs(x, w, conv_pool, ssm_pool, seg_len, seg_slot, dims, pad_side)
    yh = _wy_kernel()[WY_GRID](*args)  # [T, HV dv] packed rows (rows past the last segment: padding outputs)
    conv_pool[aux["sl"]] = aux["new_conv"].to(conv_pool.dtype)
    return F.linear(yh, w["out"])


# Window layout (plan 48 PD_PREFILL_4C, EngineConfig.prefill_varlen "window"): the step's T rows are W windows of Tw
# rows (Tw % 128 == 0); window w holds n_valid[w] tokens of one request from row w Tw (a prefix; the rest is padding)
# and its slot. A request's chunks sit in consecutive windows and every chunk but its last fills its window
# (Engine.prefill_windows asserts it for this impl), so a continued request's rows are contiguous. The kernel runs the
# ALIGNED layout (slots [1, 2 NC], no orow scatter, no dynamic-offset yT reads, no out-of-bounds-skip DMA) with
# NC = T / 128 chunks mapped statically: chunk c = chunk c % (Tw / 128) of window c // (Tw / 128). A window's chunks
# past its valid rows are padding chunks (vmask 0: g = beta = 0, an exact identity on the carried state; output rows
# finite garbage). A window that continues the previous window's request (same non-scratch slot, both live) does not
# start a segment (f = 0): the state carries in SBUF from the previous window's last chunk and its conv taps are the
# previous window's last 3 rows (pre = the previous chunk's last 3 tokens). A continued window stores its state and
# conv to scratch slot 0; the chain's last window stores them to the slot. Pad windows (n_valid 0, scratch slot 0)
# write slot 0 only.


def wy_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims: GDNDims, Tw: int,
                     ssm_at_window_end: bool = False):
    """gdn_prefill_wy_packed / gdn_prefill_wy_v2 arguments (aligned layout) for the window layout above (device-side
    torch ops, static shapes). x [T, H] bf16, n_valid / slot [W] int64. Returns (args, aux): aux = dict(wslot [W],
    new_conv [W, C3, 3] in conv_pool's dtype, f / last / nv [NC]).
    When `ssm_at_window_end=True` (for `nki_wy_v2` with `cpw > 1`), `sslot` carries `wslot` at `j == cpw - 1`
    instead of `last`, matching the kernel's static 75% SSM store skip (exact FP32 identity across pad chunks)."""
    T, H = x.shape
    W = n_valid.numel()
    assert Tw % 128 == 0 and T == W * Tw, f"gdn_prefill_windows: T={T}, {W} windows of {Tw}"
    cpw, nc = Tw // 128, T // 128
    hv = w["wy_gx"].shape[0]
    vp = hv // WY_GRID
    assert vp * nc <= 128, f"gdn_prefill_windows: {nc} chunks x {vp} V heads per program exceed 128 gate rows"
    S = ssm_pool.shape[0]
    C3 = dims.conv_dim
    dev = x.device
    nvw = n_valid.reshape(-1).to(torch.int64)
    slw = slot.reshape(-1).to(torch.int64).clamp(0, S - 1)
    live = nvw > 0
    no = torch.zeros(1, dtype=torch.bool, device=dev)
    cont = live & torch.cat([no, live[:-1]]) & torch.cat([no, slw[1:] == slw[:-1]]) & (slw != 0)  # continues w - 1
    contn = torch.cat([cont[1:], no])  # continued by w + 1
    wr = live & ~contn  # the conv / ssm write of a chain's last window
    wslot = torch.where(wr, slw, torch.zeros_like(slw))
    c = torch.arange(nc, device=dev, dtype=torch.int64)
    wc, j = torch.div(c, cpw, rounding_mode="floor"), c % cpw
    nv = (nvw[wc] - j * 128).clamp(0, 128)
    nch = torch.div(nvw + 127, 128, rounding_mode="floor")
    f = (j == 0) & live[wc] & ~cont[wc]
    last = live[wc] & (j == nch[wc] - 1) & ~contn[wc]
    lslot = slw[wc]
    if ssm_at_window_end:
        sslot = torch.where((j == cpw - 1) & wr[wc], slw[wc], torch.zeros_like(lslot))
    else:
        sslot = torch.where(last, lslot, torch.zeros_like(lslot))
    yT = torch.matmul(w["qkvzba"], x.t())  # [Cin, T]: the aligned layout (GEMM N = T)
    y3 = yT[:C3].reshape(C3, nc, 128)
    prev = torch.cat([y3[:, :1, 125:128], y3[:, :-1, 125:128]], dim=1)  # the previous chunk's last 3 inputs
    # Gather conv_pool[slw] ONCE ([W, C3, 3]) and reuse for both `cs` and `oldtap`!
    cs_w = conv_pool[slw].to(torch.bfloat16)  # [W, C3, 3]
    cs = cs_w.unsqueeze(1).expand(W, cpw, C3, 3).reshape(nc, C3, 3).permute(1, 0, 2)  # [C3, NC, 3]
    pre = torch.where(f.reshape(1, nc, 1), cs, prev).contiguous()
    # conv state after each window: the last 3 raw inputs of [slot state | tokens]
    jj = nvw.reshape(W, 1) - 3 + torch.arange(3, device=dev, dtype=torch.int64).reshape(1, 3)
    colx = (torch.arange(W, device=dev, dtype=torch.int64).reshape(W, 1) * Tw + jj).clamp(0, T - 1)
    fromx = yT[:C3].index_select(1, colx.reshape(-1)).reshape(C3, W, 3).permute(1, 0, 2)
    oldtap = cs_w.gather(2, (3 + jj).clamp(0, 2).reshape(W, 1, 3).expand(W, C3, 3))
    new_conv = torch.where(((jj >= 0) | cont.reshape(W, 1)).reshape(W, 1, 3), fromx, oldtap).to(conv_pool.dtype)
    new_conv = torch.where(wr.reshape(W, 1, 1), new_conv, conv_pool[0:1].expand(W, C3, 3))
    t = torch.arange(128, device=dev, dtype=torch.int64)
    vmask = (t.reshape(1, 1, 128) < nv.reshape(nc, 1, 1)).to(torch.float32).expand(nc, vp, 128)
    vmask = vmask.reshape(nc * vp, 128).contiguous()
    ff = f.to(torch.float32)
    cf = torch.stack([ff, 1.0 - ff]).reshape(1, 2, nc).expand(128, 2, nc).contiguous()
    gaux = w["wy_gx"].reshape(WY_GRID, 1, vp, 2).expand(WY_GRID, nc, vp, 2).reshape(WY_GRID, nc * vp, 2).contiguous()
    slots = torch.cat([lslot, sslot]).to(torch.int32).reshape(1, 2 * nc)
    orow = torch.zeros((128, nc), device=dev, dtype=torch.int32)  # unused by the aligned layout
    args = (yT, pre, vmask, cf, gaux, w["conv_cm"], w["wy_nw"], w["wy_masks"], slots, orow, ssm_pool.view(S, -1))
    return args, dict(wslot=wslot, new_conv=new_conv, f=f, last=last, nv=nv)


def wy_fused_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims: GDNDims, Tw: int):
    """Arguments for `gdn_prefill_fused_wy_v2` (Track B2: ZERO `yT`, ZERO `x.t()`, ZERO `index_select`)."""
    T, H = x.shape
    W = n_valid.numel()
    assert Tw % 128 == 0 and T == W * Tw, f"gdn_prefill_fused_wy_v2: T={T}, {W} windows of {Tw}"
    cpw, nc = Tw // 128, T // 128
    hb = min(2, cpw)
    hb_per_w = cpw // hb
    nhb = nc // hb
    t_hb = hb * 128
    hv = w["wy_gx"].shape[0]
    vp = hv // WY_GRID
    S = ssm_pool.shape[0]
    dev = x.device
    nvw = n_valid.reshape(-1).to(torch.int64)
    slw = slot.reshape(-1).to(torch.int64).clamp(0, S - 1)
    live = nvw > 0
    no = torch.zeros(1, dtype=torch.bool, device=dev)
    cont = live & torch.cat([no, live[:-1]]) & torch.cat([no, slw[1:] == slw[:-1]]) & (slw != 0)
    contn = torch.cat([cont[1:], no])
    wr = live & ~contn
    wslot = torch.where(wr, slw, torch.zeros_like(slw))
    fw = live & ~cont  # [W]
    c = torch.arange(nc, device=dev, dtype=torch.int64)
    wc, j = torch.div(c, cpw, rounding_mode="floor"), c % cpw
    nv = (nvw[wc] - j * 128).clamp(0, 128)
    t = torch.arange(128, device=dev, dtype=torch.int64)
    vmask = (t.reshape(1, 1, 128) < nv.reshape(1, nc, 1)).to(torch.float32).expand(vp, nc, 128).contiguous()
    ffw = fw.to(torch.float32)
    cf = torch.stack([ffw, 1.0 - ffw]).reshape(1, 2, W).expand(128, 2, W).contiguous()
    gaux = w["wy_gx"].reshape(WY_GRID, vp, 2).contiguous()
    hb_idx = torch.arange(nhb, device=dev, dtype=torch.int64)
    hw_idx = torch.div(hb_idx, hb_per_w, rounding_mode="floor")
    hj_idx = hb_idx % hb_per_w
    nv_hb = (nvw[hw_idx] - hj_idx * t_hb).clamp(0, t_hb)
    pos = torch.arange(t_hb + 3, device=dev, dtype=torch.int64).reshape(1, 1, t_hb + 3)
    tap = torch.arange(3, device=dev, dtype=torch.int64).reshape(1, 3, 1)
    cmask = (pos == (nv_hb.reshape(nhb, 1, 1) + tap)).to(torch.bfloat16).contiguous()
    slots = torch.cat([slw, wslot]).to(torch.int32).reshape(1, 2 * W)
    args = (x.contiguous(), w["wy_wi_qkvba"], w["wy_wi_z"], w["wy_wo"], conv_pool, ssm_pool.view(S, -1),
            vmask, cf, gaux, w["conv_cm"], w["wy_nw"], w["wy_masks"], cmask, slots)
    return args, dict(wslot=wslot, wr=wr, fw=fw, nv=nv, cpw=cpw)


def wy_post_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims: GDNDims, Tw: int):
    """Arguments for V4 `gdn_prefill_post_wy_v2` (XLA `in_proj` `yT` + fused NKI 6-col new_conv/WY_V4/out_proj).
    ZERO `pre`, ZERO `index_select`, ZERO XLA `conv_pool[slw]` gather, ZERO `yh` HBM round-trip!"""
    T, H = x.shape
    W = n_valid.numel()
    assert Tw % 128 == 0 and T == W * Tw, f"gdn_prefill_post_wy_v2: T={T}, {W} windows of {Tw}"
    cpw, nc = Tw // 128, T // 128
    hv = w["wy_gx"].shape[0]
    vp = hv // WY_GRID
    assert vp * nc <= 128, f"gdn_prefill_post_wy_v2: {nc} chunks x {vp} V heads exceed 128 gate rows"
    S = ssm_pool.shape[0]
    dev = x.device
    nvw = n_valid.reshape(-1).to(torch.int64)
    slw = slot.reshape(-1).to(torch.int64).clamp(0, S - 1)
    live = nvw > 0
    no = torch.zeros(1, dtype=torch.bool, device=dev)
    cont = live & torch.cat([no, live[:-1]]) & torch.cat([no, slw[1:] == slw[:-1]]) & (slw != 0)
    contn = torch.cat([cont[1:], no])
    wr = live & ~contn
    wslot = torch.where(wr, slw, torch.zeros_like(slw))
    fw = live & ~cont  # [W]
    c = torch.arange(nc, device=dev, dtype=torch.int64)
    wc, j = torch.div(c, cpw, rounding_mode="floor"), c % cpw
    nv = (nvw[wc] - j * 128).clamp(0, 128)
    t = torch.arange(128, device=dev, dtype=torch.int64)
    vmask = (t.reshape(1, 1, 128) < nv.reshape(nc, 1, 1)).to(torch.float32).expand(nc, vp, 128)
    vmask = vmask.reshape(nc * vp, 128).contiguous()
    ffw = fw.to(torch.float32)
    cf = torch.stack([ffw, 1.0 - ffw]).reshape(1, 2, W).expand(128, 2, W).contiguous()
    gaux = w["wy_gx"].reshape(WY_GRID, 1, vp, 2).expand(WY_GRID, nc, vp, 2).reshape(WY_GRID, nc * vp, 2).contiguous()
    # Exact 6-col new_conv blend [win_pre (0..2) | yT[:, conv_off : conv_off + 3] (3..5)]
    conv_off = torch.arange(W, device=dev, dtype=torch.int64) * Tw + (nvw - 3).clamp(min=0)
    eff = nvw.clamp(max=3)
    j6 = torch.arange(6, device=dev, dtype=torch.int64).reshape(1, 1, 6)
    tap = torch.arange(3, device=dev, dtype=torch.int64).reshape(1, 3, 1)
    cmask = (j6 == (eff.reshape(W, 1, 1) + tap)).to(torch.float32).contiguous()
    slots = torch.cat([slw, wslot, conv_off]).to(torch.int32).reshape(1, 3 * W)
    yT = torch.matmul(w["qkvzba"], x.t())  # fast XLA in_proj (~361 us, loads 21.1 MB weight ONCE)
    args = (yT, w["wy_wo"], conv_pool, ssm_pool.view(S, -1), vmask, cf, gaux, w["conv_cm"],
            w["wy_nw"], w["wy_masks"], cmask, slots)
    return args, dict(wslot=wslot, wr=wr, fw=fw, nv=nv, cpw=cpw, conv_off=conv_off)


def gdn_prefill_windows(x, w, conv_pool, ssm_pool, n_valid, slot, dims: GDNDims, Tw: int,
                        impl: str = "nki_wy"):
    """Whole GDN mixer of a window step (impl "nki_wy" | "nki_wy_v2" | "nki_wy_fused"):
    x [T, H] bf16, n_valid / slot [W] int64. Returns y [T, H] (TP partial sum)."""
    cpw = Tw // 128
    if impl in ("nki_wy_fused", "nki_wy_post_base", "nki_wy_post_ilv", "nki_wy_post_q64", "nki_wy_post_q64tr"):
        assert cpw in (1, 4), f"{impl} supports Tw in (128, 512) (cpw in (1, 4)), got Tw={Tw}"
        if cpw == 1:
            kname = "wy_post_cpw1"
        elif impl == "nki_wy_post_base":
            kname = "wy_post_base_cpw4"
        elif impl == "nki_wy_post_q64":
            kname = "wy_post_q64_cpw4"
        elif impl == "nki_wy_post_q64tr":
            kname = "wy_post_q64tr_cpw4"
        else:
            kname = "wy_post_ilv_cpw4"
        args, aux = wy_post_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims, Tw)
        y_out, new_conv_raw = _wy_post_kernel(kname)[WY_GRID](*args)
        conv_pool[aux["wslot"]] = new_conv_raw.to(conv_pool.dtype)
        return y_out
    if impl == "nki_wy_fused_in":
        assert cpw in (1, 4), f"nki_wy_fused_in supports Tw in (128, 512) (cpw in (1, 4)), got Tw={Tw}"
        kname = f"wy_fused_cpw{cpw}"
        args, aux = wy_fused_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims, Tw)
        y_out, new_conv_raw = _wy_fused_kernel(kname)[WY_GRID](*args)
        conv_pool[aux["wslot"]] = new_conv_raw.to(conv_pool.dtype)
        return y_out
    if impl in ("nki_wy_v2", "nki_wy_v2_q64", "nki_wy_v2_q64tr"):
        use_cpw = cpw if cpw in (1, 4) else 1
        args, aux = wy_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims, Tw,
                                     ssm_at_window_end=(use_cpw > 1))
        if use_cpw == 4 and impl == "nki_wy_v2_q64":
            kname = "wy_v2_q64_cpw4"
        elif use_cpw == 4 and impl == "nki_wy_v2_q64tr":
            kname = "wy_v2_q64tr_cpw4"
        else:
            kname = f"wy_v2_cpw{use_cpw}"
        yh = _wy_v2_kernel(kname)[WY_GRID](*args)
        conv_pool[aux["wslot"]] = aux["new_conv"]
        return F.linear(yh, w["out"])
    args, aux = wy_window_inputs(x, w, conv_pool, ssm_pool, n_valid, slot, dims, Tw)
    yh = _wy_kernel()[WY_GRID](*args)  # [T, HV dv] aligned rows = the window rows
    conv_pool[aux["wslot"]] = aux["new_conv"]
    return F.linear(yh, w["out"])


# window self-test cases at 4 windows of 512 (n_valid per window, request per window (-1: pad), fresh requests)
WY_WINDOW_CASES = (
    ((512, 137, 300, 1), (0, 0, 1, 2), (2,)),     # a continued pair (full + mid-chunk), two singles, one fresh
    ((512, 512, 129, 0), (0, 0, 0, -1), (0,)),    # a 3-window chain from a fresh state, a pad window
    ((511, 0, 128, 64), (0, -1, 1, 2), ()),       # a pad window between requests, chunk-exact and short windows
)


def prefill_wy_window_self_test(w, dims: GDNDims, device, T: int = 2048, Tw: int = 512, cases=None, run=None,
                                log=print, nki_control: bool = True, conv_dtype=torch.bfloat16,
                                ssm_dtype=torch.float32, impl: str = "nki_wy") -> dict:
    """Self-test of impl "nki_wy" in the window layout (gdn_prefill_windows) at the engine's step shape (T = 4 Tw;
    the cases' lengths are for Tw = 512, scaled by Tw / 512 otherwise): per case (continued requests, partial and pad
    windows, fresh and non-zero incoming states) the fused window step against (a) the fp32 CPU reference per request
    over its chained tokens and (b) today's path, a per-window loop of impl "nki" gdn_prefill on the same pools (the
    engine's window program before plan 48 job 2). Gate as prefill_wy_self_test: the fused error vs the fp32 reference
    (y over valid rows, the written ssm and conv states) at most 1.5x the control's (without the control: y 2e-2,
    states 1e-2), all output rows finite, no slot but the requests' and scratch slot 0 changed; RuntimeError
    otherwise. One compiled region serves every case. One window (T = Tw, the non-window prefill): a padded and a
    full fresh chunk. ``run(fn, *args)``: how to run one region."""
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            return rt_compile(fn)(*args).cpu()

    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))  # noqa: E731
    W = T // Tw
    if cases is None:
        assert W in (1, 4) and T == W * Tw and Tw % 128 == 0, (T, Tw)
        cases = WY_WINDOW_CASES if W == 4 else (((T - 58,), (0,), ()), ((T,), (0,), (0,)))
        sc = (lambda n: n * Tw // 512 if n != 1 else 1) if W == 4 else (lambda n: n)  # noqa: E731
    else:
        sc = lambda n: n  # noqa: E731
    g = torch.Generator().manual_seed(4322)
    w_cpu = {k: v.detach().cpu() for k, v in w.items()}
    w32 = {k: v.float() for k, v in w_cpu.items()}

    def fn(x, c, s, nv, sl):
        return gdn_prefill_windows(x, w, c, s, nv, sl, dims, Tw, impl=impl).contiguous()

    def fn2(x, c, s, slot, nvl):
        return gdn_prefill(x, w, c, s, slot, nvl, dims, impl="nki").contiguous()

    worst, out, ok = {}, [], True
    for nv0, rq, fresh in cases:
        nv = [sc(n) for n in nv0]
        nreq = max(rq) + 1
        S = 2 + 2 * nreq
        cp, sp = new_state_pools(S, dims, "cpu", conv_dtype, ssm_dtype=ssm_dtype)
        cp.copy_(torch.randn(cp.shape, generator=g).to(conv_dtype))
        sp.copy_((torch.randn(sp.shape, generator=g) * 0.05).to(ssm_dtype))
        rslot = [2 + 2 * r for r in range(nreq)]  # gaps between the slots (untouched checks)
        for r in fresh:
            cp[rslot[r]], sp[rslot[r]] = 0, 0
        slots = torch.tensor([0 if r < 0 else rslot[r] for r in rq])
        x = torch.randn(T, dims.hidden, generator=g).bfloat16()
        rows = {r: [i for wi in range(W) if rq[wi] == r for i in range(wi * Tw, wi * Tw + nv[wi])] for r in range(nreq)}
        ref = {r: _prefill_ref_cpu(x[rows[r]], w32, cp[rslot[r]], sp[rslot[r]], dims) for r in range(nreq)}
        c1, s1 = cp.clone().to(device), sp.clone().to(device)
        y1 = run(fn, x.to(device), c1, s1, torch.tensor(nv).to(device), slots.to(device)).float()
        c1, s1 = c1.cpu(), s1.cpu()
        res = {"nv": nv, "req": list(rq)}
        yr = torch.cat([ref[r][0] for r in range(nreq)])
        y1v = torch.cat([y1[rows[r]] for r in range(nreq)])
        res["rel_y_fused"] = rel(y1v, yr)
        res["rel_ssm_fused"] = max(rel(s1[rslot[r]], ref[r][2]) for r in range(nreq))
        res["rel_conv_fused"] = max(rel(c1[rslot[r]], ref[r][1]) for r in range(nreq))
        keep = torch.ones(S, dtype=torch.bool)
        keep[torch.tensor(rslot)] = False
        keep[0] = False
        res["untouched"] = bool(torch.equal(s1[keep], sp[keep]) and torch.equal(c1[keep], cp[keep]))
        res["finite"] = bool(torch.isfinite(y1).all() and torch.isfinite(s1).all())
        cok = res["finite"] and res["untouched"]
        if nki_control:
            c2, s2 = cp.clone().to(device), sp.clone().to(device)
            y2 = torch.zeros(T, dims.hidden)
            for wi in range(W):
                y2[wi * Tw:(wi + 1) * Tw] = run(fn2, x[wi * Tw:(wi + 1) * Tw].to(device), c2, s2,
                                                slots[wi:wi + 1].to(device), torch.tensor([nv[wi]]).to(device)).float()
            c2, s2 = c2.cpu(), s2.cpu()
            y2v = torch.cat([y2[rows[r]] for r in range(nreq)])
            res["rel_y_nki"] = rel(y2v, yr)
            res["rel_ssm_nki"] = max(rel(s2[rslot[r]], ref[r][2]) for r in range(nreq))
            res["rel_conv_nki"] = max(rel(c2[rslot[r]], ref[r][1]) for r in range(nreq))
            res["vs_nki_y"] = rel(y1v, y2v)
            cok = cok and all(res[f"rel_{k}_fused"] <= 1.5 * res[f"rel_{k}_nki"] for k in ("y", "ssm", "conv"))
        else:
            cok = cok and res["rel_y_fused"] < 2e-2 and res["rel_ssm_fused"] < 1e-2 and res["rel_conv_fused"] < 1e-2
        res["ok"] = bool(cok)
        ok = ok and cok
        out.append(res)
        for k, v in res.items():
            if k.startswith(("rel_", "vs_")):
                worst[k] = max(worst.get(k, 0.0), v)
    log(f"gdn_prefill {impl} window self-test (T={T} Tw={Tw} tp heads {dims.hk}/{dims.hv} "
        f"ssm {str(ssm_dtype).split('.')[-1]}) {'ok' if ok else 'FAILED'}: worst {worst}")
    if not ok:
        raise RuntimeError(f"gdn_prefill {impl} window self-test failed: {out}")
    return {"ok": bool(ok), "worst": worst, "cases": out}


def _prefill_ref_cpu(x, w32, conv0, ssm0, dims: GDNDims):
    """fp32 CPU reference of one segment (x [L, H]; conv0 [C, 3], ssm0 [HV, dk, dv] its incoming states): in_proj,
    conv, gating, the chunked delta rule (fp32, exact math of the recurrence), gated norm and out_proj in fp32."""
    mixed, z, b, a = gdn_in_proj_fused(x.float(), w32["qkvzba"], dims.conv_dim, dims.hv, dims.dv)
    y, new_conv = gdn_causal_conv1d(mixed, w32["conv"], conv0.float())
    g, beta = gdn_gating(a, b, w32["A_log"], w32["dt_bias"])
    q, k, v = gdn_split_qkv(y, dims.hk, dims.hv, dims.dk, dims.dv, expand=False)
    o, S = gdn_chunked(q, k, v, g, beta, ssm0.float(), dims.scale)
    out = gdn_output(o, z, w32["norm"], w32["out"], dims.eps, "sigmoid", torch.float32)
    return out, new_conv, S


WY_SELFTEST_SEGS = (1, 63, 64, 65, 300, 1500)  # packed boundaries mid-chunk; the 1993-token pack leaves 55 padding rows
WY_SELFTEST_SEGS_1 = (1990,)  # one segment: the aligned layout (58 padding rows)


def prefill_wy_self_test(w, dims: GDNDims, device, T: int = 2048, segs=WY_SELFTEST_SEGS, run=None, log=print,
                         nki_control: bool = True) -> dict:
    """Device self-test of impl "nki_wy" (gdn_prefill_varlen) at the largest prefill shape: one packed chunk of T
    tokens with the given segment lengths (boundaries mid-chunk, every segment's last chunk padded, padding after the
    last segment), every segment with non-zero incoming conv / ssm states but one fresh (zero) state (NS > 1),
    against (a) the fp32 CPU reference per segment and (b) a per-segment loop of today's impl "nki" gdn_prefill on
    the same pools (the control). The gate: the fused path's error vs the fp32 reference (y, the written ssm and
    conv states) at most 1.5x the control's own error vs the same reference (without the control: y 2e-2, states
    1e-2), all output rows finite and no slot outside the call changed; RuntimeError otherwise. Returns the errors,
    including fused vs control and the planner's lines on it (y <= 8e-3, written states <= 3e-3) as information:
    both paths round to bf16 (each is ~4e-3 off the fp32 reference), so their mutual difference is bf16 noise, not
    a bug signal by itself. ``run(fn, *args)``: how to run one region."""
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            out = rt_compile(fn)(*args)
            return out.cpu()

    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))  # noqa: E731
    ns = len(segs)
    assert sum(segs) <= T
    g = torch.Generator().manual_seed(4321)
    S = 2 + 2 * ns
    cp, sp = new_state_pools(S, dims, "cpu", torch.bfloat16)
    cp.copy_(torch.randn(cp.shape, generator=g).bfloat16())
    sp.normal_(generator=g).mul_(0.05)
    slots = torch.arange(2, 2 + 2 * ns, 2)  # distinct slots, gaps between them (untouched checks)
    if ns > 1:
        cp[slots[0]], sp[slots[0]] = 0, 0  # a fresh request
    x = torch.randn(T, dims.hidden, generator=g).bfloat16()
    L = torch.tensor(segs, dtype=torch.int64)
    starts = [sum(segs[:i]) for i in range(ns)]
    w_cpu = {k: v.detach().cpu() for k, v in w.items()}
    w32 = {k: v.float() for k, v in w_cpu.items()}
    ref = [_prefill_ref_cpu(x[s0:s0 + n], w32, cp[sl], sp[sl], dims) for s0, n, sl in zip(starts, segs, slots.tolist())]
    # fused
    c1, s1 = cp.clone().to(device), sp.clone().to(device)

    def fn(x, c, s, ln, sl):
        return gdn_prefill_varlen(x, w, c, s, ln, sl, dims).contiguous()

    y1 = run(fn, x.to(device), c1, s1, L.to(device), slots.to(device)).float()
    c1, s1 = c1.cpu(), s1.cpu()
    res = {}
    if nki_control:
        c2, s2 = cp.clone().to(device), sp.clone().to(device)
        y2 = torch.zeros(T, dims.hidden)
        for s0, n, sl in zip(starts, segs, slots.tolist()):
            Tb = max(128, (n + 127) // 128 * 128)
            xs = torch.zeros(Tb, dims.hidden, dtype=torch.bfloat16)
            xs[:n] = x[s0:s0 + n]

            def fn2(x, c, s, slot, nvl):
                return gdn_prefill(x, w, c, s, slot, nvl, dims, impl="nki").contiguous()

            ys = run(fn2, xs.to(device), c2, s2, torch.tensor([sl]).to(device), torch.tensor([n]).to(device)).float()
            y2[s0:s0 + n] = ys[:n]
        c2, s2 = c2.cpu(), s2.cpu()
    yr = torch.cat([r[0] for r in ref])
    tot = sum(segs)
    sll = slots.tolist()
    res["rel_y_fused"] = rel(y1[:tot], yr)
    res["rel_ssm_fused"] = max(rel(s1[sl], r[2]) for sl, r in zip(sll, ref))
    res["rel_conv_fused"] = max(rel(c1[sl], r[1]) for sl, r in zip(sll, ref))
    keep = torch.ones(S, dtype=torch.bool)
    keep[slots] = False
    keep[0] = False
    res["untouched"] = bool(torch.equal(s1[keep], sp[keep]) and torch.equal(c1[keep], cp[keep]))
    res["finite"] = bool(torch.isfinite(y1).all() and torch.isfinite(s1).all())
    ok = res["finite"] and res["untouched"]
    if not nki_control:
        ok = ok and res["rel_y_fused"] < 2e-2 and res["rel_ssm_fused"] < 1e-2 and res["rel_conv_fused"] < 1e-2
    if nki_control:
        res["rel_y_nki"] = rel(y2[:tot], yr)
        res["rel_ssm_nki"] = max(rel(s2[sl], r[2]) for sl, r in zip(sll, ref))
        res["rel_conv_nki"] = max(rel(c2[sl], r[1]) for sl, r in zip(sll, ref))
        res["vs_nki_y"] = rel(y1[:tot], y2[:tot])
        res["vs_nki_ssm"] = max(rel(s1[sl], s2[sl]) for sl in sll)
        res["vs_nki_conv"] = max(rel(c1[sl], c2[sl]) for sl in sll)
        res["planner_lines_vs_nki"] = bool(res["vs_nki_y"] <= 8e-3 and res["vs_nki_ssm"] <= 3e-3
                                           and res["vs_nki_conv"] <= 3e-3)
        ok = ok and all(res[f"rel_{k}_fused"] <= 1.5 * res[f"rel_{k}_nki"] for k in ("y", "ssm", "conv"))
    res["ok"] = bool(ok)
    log(f"gdn_prefill nki_wy self-test (T={T} segs={list(segs)} tp heads {dims.hk}/{dims.hv}) "
        f"{'ok' if ok else 'FAILED'}: {res}")
    if not ok:
        raise RuntimeError(f"gdn_prefill nki_wy self-test failed: {res}")
    return res


# --------------------------------------------------------------------------------------------- registry

IMPLS: dict[str, dict] = {
    "gdn_in_proj": {"torch": gdn_in_proj, "torch_fused": gdn_in_proj_fused},
    "gdn_causal_conv1d": {"torch": gdn_causal_conv1d, "nki": gdn_causal_conv1d_nki},
    "gdn_conv1d_decode": {"torch": gdn_conv1d_decode, "nki": gdn_conv1d_decode_nki},
    "gdn_split_qkv": {"torch": gdn_split_qkv},
    "gdn_gating": {"torch": gdn_gating},
    "gdn_chunked": {"torch": gdn_chunked, "nki": gdn_chunked_nki},
    "gdn_recurrent": {"torch": gdn_recurrent},
    "gdn_decode_core": {"torch": gdn_decode_core, "nki": gdn_decode_core_nki},
    "gdn_output": {"torch": gdn_output},
    "gdn_state_gather": {"torch": gdn_state_gather},
    "gdn_state_scatter": {"torch": gdn_state_scatter},
    "gdn_prefill": {
        "torch": lambda *a, **k: gdn_prefill(*a, impl="torch", **k),
        "nki": lambda *a, **k: gdn_prefill(*a, impl="nki", **k),
        "nki_wy": lambda *a, **k: gdn_prefill(*a, impl="nki_wy", **k),
        "nki_wy_v2": lambda *a, **k: gdn_prefill(*a, impl="nki_wy_v2", **k),
        "nki_wy_fused": lambda *a, **k: gdn_prefill(*a, impl="nki_wy_fused", **k),
    },
    "gdn_decode": {
        "torch": lambda *a, **k: gdn_decode(*a, impl="torch", **k),
        "nki": lambda *a, **k: gdn_decode(*a, impl="nki", **k),
        "nki_fused": lambda *a, **k: gdn_decode(*a, impl="nki_fused", **k),
        "nki_fused2": lambda *a, **k: gdn_decode(*a, impl="nki_fused2", **k),
    },
}


def load_gdn_weights(model_dir: str | None = None, layer: int = 0) -> dict:
    """Layer ``layer``'s GDN weights from the checkpoint, reference key names, checkpoint dtypes (BF16, A_log and
    dt_bias fp32), conv weight squeezed to [C, K]."""
    from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR
    from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX, Checkpoint

    ck = Checkpoint(model_dir or DEFAULT_MODEL_DIR)
    p = f"{TEXT_PREFIX}layers.{layer}.linear_attn."
    return {
        "qkv": ck.get(p + "in_proj_qkv.weight"),
        "z": ck.get(p + "in_proj_z.weight"),
        "b": ck.get(p + "in_proj_b.weight"),
        "a": ck.get(p + "in_proj_a.weight"),
        "conv": ck.get(p + "conv1d.weight").squeeze(1),
        "A_log": ck.get(p + "A_log", torch.float32),
        "dt_bias": ck.get(p + "dt_bias", torch.float32),
        "norm": ck.get(p + "norm.weight"),
        "out": ck.get(p + "out_proj.weight"),
    }
