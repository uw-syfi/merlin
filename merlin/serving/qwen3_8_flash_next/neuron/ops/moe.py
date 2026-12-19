"""Flash-Next sparse MoE on Trainium: router, routed experts, shared expert (see ops/moe.md).

Mirrors `flashnext/reference/ops/moe.py`: softmax router over 512 experts, top-10, renormalised; routed experts
`down(silu(gate(x)) * up(x))` weighted by the routing weights; shared expert (intermediate 640) scaled by
`sigmoid(x @ shared_gate^T)`; the block output is routed + shared.

Device weight layout (built once by `shard_moe_weights`, consumed by every impl, kernel-native):
    gate       [E, H]            router (replicated on every rank)
    w_gu       [E_L, H, 2, I_l]  routed gate/up (gate = [:, :, 0], up = [:, :, 1]); nkilib moe_tkg/moe_cte layout
    w_down     [E_L, I_l, H]     routed down
FP8 checkpoint (`shard_experts_fp8`): w_gu / w_down hold the same layout in FP8 (Trainium e4m3, ops/fp8.py) plus
    w_gu_s [E_L, H/128, 2, I_l/128] and w_down_s [E_L, I_l/128, H/128] BF16 block scales; `moe_block` dequantizes
    them to BF16 in-graph (`expert_weights`) and every routed impl runs on the BF16 weights, except an FP8-native
    impl (attribute `fp8_native`: "fp8" = `routed_fp8`), which gets the weight dict and reads the FP8 experts itself.
    sh_gate    [H, I_s], sh_up [H, I_s], sh_down [I_s, H], sh_gate_w [1, H]   shared expert
    expert_start (int)           first global expert id owned by this rank (E_L = E / ep)

Routing contract. `moe_router` returns global ids. Routed impls take the global `topk_ids` plus this rank's
`expert_start`; slots whose expert is not local get weight 0 (static shapes, no dropping). The op computes this
rank's partial sum over its local experts and its intermediate slice. See `shard_moe_weights` for the collective.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Callable

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops

# vllm_neuron.functional re-exports `mlp`/`topk` as functions, shadowing the submodules whose `_can_use_*`
# checks we call; resolve the submodules at import (importlib cannot be called inside a dynamo trace).
try:
    import importlib as _il

    _VNF_MODS = {n: _il.import_module(f"vllm_neuron.functional.{n}") for n in ("mlp", "topk")}
except ImportError:  # CPU-only env without vllm_neuron
    _VNF_MODS = {}

# nkilib find_nonzero_indices / indexed_flatten as vllm-neuron's moe_blockwise jits them, plus the HOP wrapper that
# puts an NKI kernel into a compiled region (round-3 mapping of `routed_nki_cte_hybrid`, see moe.md).
try:
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_nki
    from vllm_neuron.functional.moe import moe_blockwise as _MBW
except ImportError:  # CPU-only env without vllm_neuron
    _wrap_nki = _MBW = None

N_EXPERTS = 512
TOP_K = 10
HIDDEN = 2560
INTER = 640
SHARED_INTER = 640
CTE_BLOCK = 128  # moe_cte block size (tokens per block); GPT-OSS bf16 uses 256
CTE_HYBRID_BLOCK = 256  # moe_cte shard_on_i_hybrid block size (kernel asserts B % 256 == 0)


# --------------------------------------------------------------------------------------------- sharding
def shard_moe_weights(weights: dict, rank: int, size: int, ep: int = 1, shared: str = "split") -> dict:
    """Per-rank device-layout MoE weights from the reference layer weights (`load_layer_weights(...)["moe"]`).

    The MoE group has `size` ranks = `ep` expert-parallel groups x `tp = size // ep` intermediate shards.
    rank -> (ep_rank = rank // tp, tp_rank = rank % tp). Rank owns experts
    [ep_rank*E/ep, (ep_rank+1)*E/ep) and intermediate columns [tp_rank*I/tp, (tp_rank+1)*I/tp) of each of them.

    Shared expert (`shared`):
      - "split" (default): shared intermediate 640 split over all `size` ranks (640 / size).
      - "tp": split over the tp ranks only, computed only by ep_rank 0 (other ranks get sh_* = None and the block
        returns routed only) -- use when tokens are replicated and ep ranks should not duplicate it.
      - "replicate": full shared expert on every rank (use with all-to-all token dispatch, where each rank adds
        the shared expert for the tokens it owns before dispatch / after combine).

    Collective the caller applies to the per-rank `moe_block` output (the op never communicates):
      - tokens replicated on all ranks (decode, or after an all-gather of the sequence-parallel prefill input):
        sum over all `size` ranks -> all-reduce (decode) or reduce-scatter along tokens (prefill back to SP).
        Valid for routed (every (expert, I-slice) pair lives on exactly one rank) and for shared="split"/"tp".
      - EP with all-to-all dispatch: each rank receives the tokens routed to its experts plus their routing, runs
        `routed_experts` on them (tokens with no local expert simply get weight 0), then the caller all-to-alls
        the partial outputs back and sums the <= top_k contributions per token; with tp > 1 inside an ep group the
        routed partials are additionally summed over the tp ranks (all-reduce / reduce-scatter in the tp group).
    """
    if size % ep:
        raise ValueError(f"size {size} not divisible by ep {ep}")
    tp = size // ep
    ep_rank, tp_rank = rank // tp, rank % tp
    gu = weights["gate_up"]  # [E, 2I, H] (gate rows first)
    dn = weights["down"]  # [E, H, I]
    E, two_i, H = gu.shape
    I = two_i // 2
    if E % ep or I % tp:
        raise ValueError(f"E={E} % ep={ep} or I={I} % tp={tp} != 0")
    EL, Il = E // ep, I // tp
    e0, i0 = ep_rank * EL, tp_rank * Il
    g = gu[e0 : e0 + EL, i0 : i0 + Il]
    u = gu[e0 : e0 + EL, I + i0 : I + i0 + Il]
    w_gu = torch.stack([g, u], dim=1).permute(0, 3, 1, 2).contiguous()  # [EL, H, 2, Il]
    w_down = dn[e0 : e0 + EL, :, i0 : i0 + Il].transpose(1, 2).contiguous()  # [EL, Il, H]
    out = {
        "gate": weights["gate"].contiguous(),
        "w_gu": w_gu,
        "w_down": w_down,
        "expert_start": e0,
        "n_experts": E,
        "ep": ep,
        "tp": tp,
        "ep_rank": ep_rank,
        "tp_rank": tp_rank,
    }
    Is = weights["sh_gate"].shape[0]
    if shared == "split":
        n, r = size, rank
    elif shared == "tp":
        n, r = tp, tp_rank
    elif shared == "replicate":
        n, r = 1, 0
    else:
        raise ValueError(shared)
    if Is % n:
        raise ValueError(f"shared intermediate {Is} % {n} != 0")
    if shared == "tp" and ep_rank != 0:
        out.update(sh_gate=None, sh_up=None, sh_down=None, sh_gate_w=None)
        return out
    s = slice(r * (Is // n), (r + 1) * (Is // n))
    out.update(
        sh_gate=weights["sh_gate"][s].t().contiguous(),  # [H, Is/n]
        sh_up=weights["sh_up"][s].t().contiguous(),
        sh_down=weights["sh_down"][:, s].t().contiguous(),  # [Is/n, H]
        sh_gate_w=weights["sh_gate_w"].reshape(1, -1).contiguous(),  # [1, H]
    )
    return out


def shard_experts_fp8(gu, dn, tp_rank: int = 0, tp: int = 1) -> dict:
    """Routed part of `shard_moe_weights` for FP8 experts (weights.Fp8Experts: e4m3fn bytes + weight_scale_inv
    blocks). gu.w [E_L, 2I, H] (gate rows first), gu.s [E_L, 2I/128, H/128]; dn.w [E_L, H, I], dn.s [E_L, H/128,
    I/128] -> {w_gu [E_L, H, 2, I_l], w_down [E_L, I_l, H]} FP8 in Trainium's e4m3 re-encoding and their BF16 block
    scales {w_gu_s [E_L, H/128, 2, I_l/128], w_down_s [E_L, I_l/128, H/128]} (I_l = I / tp, a multiple of 128 so a
    shard keeps whole scale blocks)."""
    B = fp8_ops.BLOCK
    EL, two_i, H = gu.w.shape
    I = two_i // 2
    Il = I // tp
    if I % tp or Il % B:
        raise ValueError(f"FP8 experts: intermediate {I} / tp {tp} = {Il} is not a multiple of {B}")
    i0, b0, nb = tp_rank * Il, tp_rank * Il // B, Il // B
    w_gu = gu.w.view(EL, 2, I, H)[:, :, i0: i0 + Il].permute(0, 3, 1, 2).contiguous()
    s_gu = gu.s.view(EL, 2, I // B, H // B)[:, :, b0: b0 + nb].permute(0, 3, 1, 2).contiguous()
    w_dn = dn.w[:, :, i0: i0 + Il].transpose(1, 2).contiguous()
    s_dn = dn.s[:, :, b0: b0 + nb].transpose(1, 2).contiguous()
    w_gu, s_gu = fp8_ops.to_trn_e4m3(w_gu, s_gu)
    w_dn, s_dn = fp8_ops.to_trn_e4m3(w_dn, s_dn)
    return {"w_gu": w_gu, "w_gu_s": s_gu, "w_down": w_dn, "w_down_s": s_dn}


def to_device(w: dict, device, dtype=torch.bfloat16) -> dict:
    """Tensors to `device` in `dtype`, except FP8 weights and their block scales (`*_s`), which keep their dtype."""
    def put(k, v):
        if v.dtype != fp8_ops.FP8 and not k.endswith("_s"):
            v = v.to(dtype)
        return v.contiguous().to(device)

    return {k: (put(k, v) if isinstance(v, torch.Tensor) else v) for k, v in w.items()}


def _dequant_experts(w_gu, w_gu_s, w_down, w_down_s):
    return fp8_ops.dequant(w_gu, w_gu_s), fp8_ops.dequant(w_down, w_down_s)


def fp8_self_test(w: dict, device, log=print):
    """Device startup check of the in-graph FP8 expert dequantization at the run's shape (one layer's whole local
    expert set, the rank's real bytes) against the host's computation of the same bytes: every element within one
    BF16 rounding (the product is exact before rounding, so a correct device result is normally bitwise equal; a
    wrong byte interpretation or scale layout is off by far more). Raises RuntimeError with both values on a
    mismatch; logs the bitwise-equal fraction."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    keys = ("w_gu", "w_gu_s", "w_down", "w_down_s")
    t0 = time.time()
    got = [t.cpu() for t in rt.compile(_dequant_experts)(*[w[k] for k in keys])]
    want = _dequant_experts(*[w[k].cpu() for k in keys])
    same = []
    for name, g, h in zip(("w_gu", "w_down"), got, want):
        gf, hf = g.float(), h.float()
        bad = ((gf - hf).abs() > hf.abs() * 2.0 ** -7) | ~torch.isfinite(gf)
        if bool(bad.any()):
            idx = bad.nonzero()[:8].tolist()
            raise RuntimeError(f"FP8 dequant self-test failed: {name} {tuple(g.shape)} differs at {int(bad.sum())} "
                               f"elements; first {idx}: device {[g[tuple(i)].item() for i in idx]} host "
                               f"{[h[tuple(i)].item() for i in idx]}")
        same.append(float((g.view(torch.int16) == h.view(torch.int16)).float().mean()))
    log(f"FP8 expert dequant self-test passed: w_gu {tuple(got[0].shape)}, w_down {tuple(got[1].shape)}, bitwise "
        f"equal fractions {same[0]:.6f} / {same[1]:.6f} ({time.time() - t0:.0f}s)")


def expert_weights(w: dict, dtype=torch.bfloat16):
    """(w_gu, w_down) for the routed impls: the BF16 tensors, or the FP8 experts dequantized in-graph (the whole
    local expert set of the layer, ops/fp8.py `dequant`)."""
    if "w_gu_s" in w:
        return fp8_ops.dequant(w["w_gu"], w["w_gu_s"], dtype), fp8_ops.dequant(w["w_down"], w["w_down_s"], dtype)
    return w["w_gu"], w["w_down"]


# --------------------------------------------------------------------------------------------- router
def moe_router_torch(x, gate_w, top_k: int = TOP_K, renormalize: bool = True):
    """Reference order: fp32 logits -> softmax over E -> top-k -> renormalise.
    Returns (topk_w [T,k] fp32, topk_ids [T,k] int64, logits [T,E] fp32)."""
    logits = F.linear(x.float(), gate_w.float())
    probs = torch.softmax(logits, dim=-1)
    w, ids = torch.topk(probs, top_k, dim=-1)
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, ids, logits


def moe_router_torch_topk_first(x, gate_w, top_k: int = TOP_K, renormalize: bool = True):
    """fp32 logits -> top-k on logits -> softmax over the k values. Identical to the reference when renormalize
    (softmax renormalised over a subset == softmax of that subset); skips the 512-wide softmax."""
    if not renormalize:
        return moe_router_torch(x, gate_w, top_k, renormalize)
    logits = F.linear(x.float(), gate_w.float())
    v, ids = torch.topk(logits, top_k, dim=-1)
    return torch.softmax(v, dim=-1), ids, logits


def moe_router_torch_bf16(x, gate_w, top_k: int = TOP_K, renormalize: bool = True):
    """Like `torch_topk_first` but with a BF16 router matmul (BF16 logits; may flip near-tie selections)."""
    logits = F.linear(x, gate_w).float()
    v, ids = torch.topk(logits, top_k, dim=-1)
    w = torch.softmax(v, dim=-1) if renormalize else torch.softmax(logits, -1).gather(1, ids)
    return w, ids, logits


def moe_router_nki_topk(x, gate_w, top_k: int = TOP_K, renormalize: bool = True):
    """fp32 logits (torch matmul) -> nkilib rotational top-k kernel (vllm_neuron.functional.topk) -> softmax over
    the k values. The nkilib router_topk kernel itself cannot do top-10 (asserts K <= 8, see moe.md)."""
    NF = _nf()
    _tk = _VNF_MODS["topk"]

    logits = F.linear(x.float(), gate_w.float())
    if not _tk._can_use_nki_topk(logits, top_k, -1):
        raise ValueError(f"rotational topk kernel rejects logits{tuple(logits.shape)} k={top_k}")
    v, ids = _tk.topk(logits, top_k, dim=-1, gather_dim=0)
    w = torch.softmax(v.float(), dim=-1) if renormalize else torch.softmax(logits, -1).gather(1, ids.long())
    return w, ids.long(), logits


# --------------------------------------------------------------------------------------------- routing helpers
def local_routing(topk_w, topk_ids, expert_start, n_local: int):
    """Global routing -> local: (w [T,k] fp32 with 0 for non-local slots, lid [T,k] int64 in [0,n_local),
    is_local [T,k] bool). Non-local slots point at local expert 0 with weight 0."""
    lid = topk_ids.long() - expert_start
    is_local = (lid >= 0) & (lid < n_local)
    w = torch.where(is_local, topk_w.float(), torch.zeros_like(topk_w, dtype=torch.float32))
    lid = torch.where(is_local, lid, torch.zeros_like(lid))
    return w, lid, is_local


def dense_affinities(w_local, lid, n_local: int):
    """[T, n_local] fp32 affinities (0 for unselected experts)."""
    T = w_local.shape[0]
    return torch.zeros(T, n_local, dtype=torch.float32, device=w_local.device).scatter_add(1, lid, w_local)


def selected_mask(lid, is_local, n_local: int):
    T = lid.shape[0]
    return torch.zeros(T, n_local, dtype=torch.float32, device=lid.device).scatter_add(
        1, lid, is_local.float()
    ) > 0


# --------------------------------------------------------------------------------------------- expert MLP
def expert_mlp(x, w_gu, w_down):
    """One expert, device layout: x [T,H], w_gu [H,2,I], w_down [I,H] -> [T,H]."""
    H, _, I = w_gu.shape
    gu = (x @ w_gu.reshape(H, 2 * I)).view(-1, 2, I)
    return (F.silu(gu[:, 0]) * gu[:, 1]) @ w_down


# --------------------------------------------------------------------------------------------- routed experts
def routed_torch_dense(x, topk_w, topk_ids, w_gu, w_down, expert_start=0, chunk: int | None = None):
    """Every local expert on every token, weighted by the dense affinities (0 = unselected). Baseline.
    Cost E_L * T expert MLPs; experts processed in static chunks to bound the [chunk, T, 2I] intermediate."""
    T, H = x.shape
    EL, _, _, I = w_gu.shape
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = dense_affinities(w, lid, EL)  # [T, EL]
    if chunk is None:
        chunk = max(1, min(EL, (1 << 28) // max(1, T * 2 * I * 2)))
        chunk = 1 << int(math.log2(chunk))
    out = torch.zeros(T, H, dtype=torch.float32, device=x.device)
    for e0 in range(0, EL, chunk):
        c = min(chunk, EL - e0)
        gu = torch.einsum("th,ehj->etj", x, w_gu[e0 : e0 + c].reshape(c, H, 2 * I)).view(c, T, 2, I)
        h = F.silu(gu[:, :, 0]) * gu[:, :, 1]
        y = torch.bmm(h, w_down[e0 : e0 + c])  # [c, T, H]
        out = out + torch.einsum("eth,te->th", y.float(), aff[:, e0 : e0 + c])
    return out.to(x.dtype)


def routed_torch_gather_w(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """Gather the selected experts' weights per (token, slot): reads T*k expert weight sets (duplicates when
    tokens share an expert). Decode-oriented (T*k small); weight traffic T*k*3.3 MB at tp=1."""
    T, H = x.shape
    EL, _, _, I = w_gu.shape
    k = topk_ids.shape[1]
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    flat = lid.reshape(-1)
    wg = w_gu.reshape(EL, H, 2 * I).index_select(0, flat).view(T, k, H, 2 * I)
    gu = torch.einsum("th,tkhj->tkj", x, wg).view(T, k, 2, I)
    h = F.silu(gu[:, :, 0]) * gu[:, :, 1]
    wd = w_down.index_select(0, flat).view(T, k, I, H)
    y = torch.einsum("tki,tkih->tkh", h, wd)
    return torch.einsum("tkh,tk->th", y.float(), w).to(x.dtype)


def default_capacity(T: int, k: int, n_local: int, capacity_factor: float | None) -> int:
    if capacity_factor is None:
        return T
    c = math.ceil(capacity_factor * T * min(k, n_local) / n_local)
    return min(T, max(8, -(-c // 8) * 8))


def routed_torch_gather(x, topk_w, topk_ids, w_gu, w_down, expert_start=0, capacity: int | None = None):
    """Static token dispatch: each local expert gets a fixed `capacity` C token slots ([E_L, C, H] via a scatter
    of token ids, positions from a cumsum over tokens), one bmm per projection against the un-gathered expert
    weights, then a weighted index_add back. capacity=None -> C = T (exact, never drops). With C < T, tokens
    beyond an expert's first C are dropped (the caller picks C from a capacity policy; see moe.md)."""
    T, H = x.shape
    EL, _, _, I = w_gu.shape
    C = T if capacity is None else int(capacity)
    w, lid, is_local = local_routing(topk_w, topk_ids, expert_start, EL)
    sel = selected_mask(lid, is_local, EL)  # [T, EL]
    aff = dense_affinities(w, lid, EL)
    pos = torch.cumsum(sel.int(), dim=0) - 1  # [T, EL] position within the expert
    keep = sel & (pos < C)
    e_idx = torch.arange(EL, device=x.device).view(1, EL)
    t_idx = torch.arange(T, device=x.device).view(T, 1).expand(T, EL)
    dump = EL * C
    slot = torch.where(keep, e_idx * C + pos, torch.full_like(pos, dump)).reshape(-1)
    tok = torch.full((dump + 1,), T, dtype=torch.long, device=x.device)
    tok = tok.scatter(0, slot.long(), t_idx.reshape(-1))[:dump]  # [EL*C] token id or T (pad)
    slot_w = torch.zeros(dump + 1, dtype=torch.float32, device=x.device)
    slot_w = slot_w.scatter(0, slot.long(), aff.reshape(-1))[:dump]
    xp = torch.cat([x, torch.zeros(1, H, dtype=x.dtype, device=x.device)], 0)
    xd = xp.index_select(0, tok).view(EL, C, H)
    gu = torch.bmm(xd, w_gu.reshape(EL, H, 2 * I)).view(EL, C, 2, I)
    h = F.silu(gu[:, :, 0]) * gu[:, :, 1]
    y = torch.bmm(h, w_down).view(EL * C, H).float() * slot_w[:, None]
    out = torch.zeros(T + 1, H, dtype=torch.float32, device=x.device).index_add(0, tok, y)
    return out[:T].to(x.dtype)


def routed_torch_onehot(x, topk_w, topk_ids, w_gu, w_down, expert_start=0, capacity: int | None = None):
    """Like `torch_gather` (static per-expert capacity C, drop beyond C) but dispatch and combine are one-hot
    matmuls on the tensor engine instead of row gathers/scatters: D [T, E_L, C] (0/1) ->
    xd = D^T x, y = expert MLP(xd), out = (D * affinity)^T-combine. Extra FLOPs 2 * T*E_L*C*H*2; memory
    T*E_L*C*2 bytes for D. Meant for prefill with expert parallelism (E_L small)."""
    T, H = x.shape
    EL, _, _, I = w_gu.shape
    C = T if capacity is None else int(capacity)
    w, lid, is_local = local_routing(topk_w, topk_ids, expert_start, EL)
    sel = selected_mask(lid, is_local, EL)  # [T, EL]
    aff = dense_affinities(w, lid, EL)
    pos = torch.cumsum(sel.int(), dim=0) - 1  # [T, EL]
    slot = torch.arange(C, device=x.device).view(1, 1, C)
    D = (sel.unsqueeze(-1) & (pos.unsqueeze(-1) == slot)).to(x.dtype)  # [T, EL, C]
    xd = torch.einsum("tec,th->ech", D, x)  # [EL, C, H]
    gu = torch.bmm(xd, w_gu.reshape(EL, H, 2 * I)).view(EL, C, 2, I)
    h = F.silu(gu[:, :, 0]) * gu[:, :, 1]
    y = torch.bmm(h, w_down)  # [EL, C, H]
    Dw = (D.float() * aff.unsqueeze(-1)).to(x.dtype)
    return torch.einsum("tec,ech->th", Dw, y)


def _nf():
    import vllm_neuron.functional as NF

    return NF


def routed_nki_tkg(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """nkilib moe_tkg, selective-expert mode (vllm_neuron.functional.moe_tkg). T <= 128 (kernel assert).
    Non-local slots are pointed at a local expert the token did not select (its dense affinity is 0), because
    the kernel gathers affinities[t, index[t, k]] and a duplicated selected index would double count."""
    NF = _nf()
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    T = x.shape[0]
    EL = w_gu.shape[0]
    if T > 128:
        raise ValueError(f"nki_tkg (selective moe_tkg) needs T <= 128, got {T}")
    w, lid, is_local = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = dense_affinities(w, lid, EL)
    if EL < N_EXPERTS:  # some slots may be non-local
        free = torch.argmax((~selected_mask(lid, is_local, EL)).int(), dim=1, keepdim=True)
        lid = torch.where(is_local, lid, free.expand_as(lid))
    if T == 1:
        # T == 1 takes the kernel's H-sharded path, which is wrong at Flash-Next shapes (rel err 0.9 vs the
        # reference); pad to T = 2 (token-sharded path) with a zero-affinity copy of the token.
        out = routed_nki_tkg(torch.cat([x, x], 0), torch.cat([topk_w, torch.zeros_like(topk_w)], 0),
                             torch.cat([topk_ids, topk_ids], 0), w_gu, w_down, expert_start)
        return out[:1]
    return NF.moe_tkg(
        hidden_input=x,
        expert_gate_up_weights=w_gu,
        expert_down_weights=w_down,
        expert_affinities=aff,  # fp32 (selective path asserts fp32 operand)
        expert_index=lid.to(torch.int32),
        is_all_expert=False,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        activation_fn=ActFnType.SiLU,
    )


def routed_nki_tkg_all(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """nkilib moe_tkg, all-expert mode: every local expert on every token, scaled by the dense local
    affinities (rank_id 0 over the local [T, E_L] affinity slice). Any T (kernel tiles T)."""
    NF = _nf()
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    EL = w_gu.shape[0]
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = dense_affinities(w, lid, EL)
    return NF.moe_tkg(
        hidden_input=x,
        expert_gate_up_weights=w_gu,
        expert_down_weights=w_down,
        expert_affinities=aff,  # fp32 (selective path asserts fp32 operand)
        expert_index=lid.to(torch.int32),
        is_all_expert=True,
        rank_id=torch.zeros(1, 1, dtype=torch.int32, device=x.device),
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        activation_fn=ActFnType.SiLU,
    )


def blockwise_mapping(aff, block_size: int, num_blocks: int | None = None, k: int = TOP_K,
                      unused_block_expert: int | None = None, return_active: bool = False):
    """Static blockwise token->expert mapping for moe_cte (torch; same algorithm as
    vllm_neuron build_blockwise_mapping's torch path, cumsum via cumsum). aff [T, E_L] (0 = unselected).
    Returns (token_position_to_id [N*B] int32 (-1 = pad), block_to_expert [N] int32, N).
    num_blocks default = worst case ceil((T*k' - (E_L-1)) / B) + E_L - 1 (k' = min(k, E_L)), capped at T*k'.
    A smaller num_blocks (capacity policy) drops assignments that do not fit.
    unused_block_expert: expert id written for blocks past the last used one (default: the last expert, as
    vllm-neuron does); an out-of-range id (E_L) plus moe_cte skip_weight=True skips their weight DMA.
    return_active: also return A = cum[-1] = sum_e ceil(load_e / B) (0-d device tensor, no host sync). Blocks are
    expert-contiguous, so [0, A) are exactly the blocks holding >= 1 assignment and [A, N) are empty (A <= N for
    the default N)."""
    T, EL = aff.shape
    mask = (aff != 0).int()
    kk = min(k, EL)
    if num_blocks is None:
        tot = T * kk
        num_blocks = min(math.ceil((tot - (EL - 1)) / block_size) + EL - 1, tot)
    N = num_blocks
    tpe = mask.sum(0)  # [EL]
    bpe = (tpe + block_size - 1) // block_size
    cum = torch.cumsum(bpe, 0)  # [EL]
    bid = torch.arange(N, device=aff.device)
    block_to_expert = (bid.view(N, 1) >= cum[:-1].view(1, EL - 1)).sum(1) if EL > 1 else bid * 0
    if unused_block_expert is not None:
        block_to_expert = torch.where(bid < cum[-1], block_to_expert, torch.full_like(block_to_expert,
                                                                                      unused_block_expert))
    starts = torch.cat([torch.zeros(1, dtype=cum.dtype, device=aff.device), cum[:-1]]) * block_size
    pos = torch.cumsum(mask, 0) - 1 + starts.view(1, EL)  # [T, EL]
    dump = N * block_size
    pos = torch.where((mask > 0) & (pos < dump), pos, torch.full_like(pos, dump)).reshape(-1)
    t_idx = torch.arange(T, device=aff.device).view(T, 1).expand(T, EL).reshape(-1)
    tpi = torch.full((dump + 1,), -1, dtype=torch.long, device=aff.device).scatter(0, pos.long(), t_idx)
    out = (tpi[:dump].to(torch.int32), block_to_expert.to(torch.int32), N)
    return out + (cum[-1],) if return_active else out


def routed_nki_cte(x, topk_w, topk_ids, w_gu, w_down, expert_start=0, block_size: int = CTE_BLOCK,
                   num_blocks: int | None = None, skip_weight: bool = True,
                   local_capacity_factor: float | None = None):
    """nkilib moe_cte shard_on_block (vllm_neuron.functional.moe_cte), prefill. Blockwise: tokens sorted into
    blocks of `block_size` per expert (static N blocks, worst-case by default), DMA skip for pad slots.
    Needs I_l % 16 == 0. The vllm wrapper silently falls back to torch for I_l < 128; there we call the same
    kernel wrapper (`_torch_compatible_moe_cte_kernel`) directly instead."""
    NF = _nf()
    import nki.language as nl
    from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
    from vllm_neuron.functional.moe import moe_cte as _m

    EL, H, _, I = w_gu.shape
    if I % 16:
        raise ValueError(f"nki_cte needs I_l % 16 == 0 (kernel: 'Vector DGE expects the partition dimension to be "
                         f"either 1 or a multiple of 16'), got {I}")
    T = x.shape[0]
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = dense_affinities(w, lid, EL)
    if T < block_size:  # kernel reads whole blocks of token rows: pad tokens to one block (zero affinity)
        x = torch.cat([x, x.new_zeros(block_size - T, H)], 0)
        aff = torch.cat([aff, aff.new_zeros(block_size - T, EL)], 0)
    # skip_weight: unused (all-pad) blocks point at expert E_L (out of range) and their weight DMA is skipped
    if num_blocks is None and local_capacity_factor is not None and EL < N_EXPERTS:
        # rank-level capacity: room for cf x the uniform share (T*k*E_L/E) of local assignments; the worst-case
        # default assumes all T*k assignments are local, which makes EP prefill pay for ep x more blocks
        Tp = x.shape[0]
        tot = min(Tp * min(TOP_K, EL), math.ceil(local_capacity_factor * T * TOP_K * EL / N_EXPERTS))
        num_blocks = min(math.ceil(max(tot - (EL - 1), 0) / block_size) + EL - 1, Tp * min(TOP_K, EL))
    tpi, b2e, _ = blockwise_mapping(aff, block_size, num_blocks, unused_block_expert=EL if skip_weight else None)
    kw = dict(
        hidden_states=x,
        expert_affinities_masked=aff.reshape(-1, 1),
        gate_up_proj_weight=w_gu,
        down_proj_weight=w_down,
        token_position_to_id=tpi,
        block_to_expert=b2e,
        block_size=block_size,
        implementation=MoECTEImplementation.shard_on_block,
        activation_function=ActFnType.SiLU,
        skip_token=True,
        skip_weight=skip_weight,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        compute_dtype=nl.bfloat16,
    )
    if I >= 128:
        assert _m._can_use_moe_cte_kernel(MoECTEImplementation.shard_on_block, x, w_gu, None, None)
        out = NF.moe_cte(**kw)
    else:
        out = _m.wrap_nki(_m._torch_compatible_moe_cte_kernel)[2](**kw)[:, 0, :H]
    return out[:T]


def routed_nki_cte_noskip(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """moe_cte as vllm-neuron GPT-OSS calls it: unused blocks keep loading (the last expert's) weights."""
    return routed_nki_cte(x, topk_w, topk_ids, w_gu, w_down, expert_start, skip_weight=False)


def routed_nki_cte_cf2(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """moe_cte with a rank-level capacity of 2x the uniform local share (EP prefill). Assignments beyond it are
    DROPPED (incorrect): real layer-0 routing peaks at 1.45x (ep16), 1.2x (ep4); see moe.md."""
    return routed_nki_cte(x, topk_w, topk_ids, w_gu, w_down, expert_start, local_capacity_factor=2.0)


def routed_nki_cte_b512(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """moe_cte with 512-token blocks (fewer worst-case blocks at large T)."""
    return routed_nki_cte(x, topk_w, topk_ids, w_gu, w_down, expert_start, block_size=512)


def _dense_affinities_select(w_local, lid, n_local: int):
    """`dense_affinities` without a scatter: fp32 sum over the k slots of where(lid[:, j] == e, w[:, j], 0). Top-k
    ids are distinct and non-local slots carry weight 0, so every (t, e) has at most one nonzero term and the sum is
    exact in any order (bit-identical to the scatter_add)."""
    e = torch.arange(n_local, device=lid.device).view(1, n_local)
    aff = torch.where(lid[:, :1] == e, w_local[:, :1], 0.0)
    for j in range(1, lid.shape[1]):
        aff = aff + torch.where(lid[:, j : j + 1] == e, w_local[:, j : j + 1], 0.0)
    return aff


def _worst_case_blocks(T: int, EL: int, block_size: int, k: int = TOP_K) -> int:
    """`blockwise_mapping`'s default N: ceil((T*k' - (E_L-1)) / B) + E_L - 1, capped at T*k' (k' = min(k, E_L))."""
    tot = T * min(k, EL)
    return min(math.ceil((tot - (EL - 1)) / block_size) + EL - 1, tot)


def _nki_mapping_eligible(device, T: int, EL: int, block_size: int) -> bool:
    """Static (device + shapes) gate of `_blockwise_mapping_nki`: neuron tensors, one find_nonzero_indices chunk of
    T rows (T % 128 == 0, T <= 16384, E_L even) and the indexed_flatten asserts at f_len = min(128, T // 16)."""
    if _MBW is None or device.type != "neuron" or T % 128 or not 0 < T <= 16384 or EL < 2 or EL % 2:
        return False
    f_len = min(128, T // 16)
    out_len = _worst_case_blocks(T, EL, block_size) * block_size + T
    return (T // f_len) % 16 == 0 and block_size % f_len == 0 and out_len % 128 == 0


def _blockwise_mapping_nki(aff, block_size: int):
    """`blockwise_mapping(aff, block_size, return_active=True)` without the [T, E_L] cumsum and the T*E_L scatter:
    token_position_to_id comes from nkilib find_nonzero_indices (per expert, its token ids ascending, -1 padded) and
    indexed_flatten (expert e's row written at block starts[e]), as vllm-neuron's non-sharded
    `_build_blockwise_mapping_kernel` builds it. A row's -1 tail is overwritten by the later rows of its NC (written
    in order) or loses the cross-NC max to real ids, so the result is round 2's tpi. mask, tpe, bpe, cum,
    block_to_expert, N and A are round 2's lines. Gate: `_nki_mapping_eligible`."""
    T, EL = aff.shape
    mask = (aff != 0).int()
    N = _worst_case_blocks(T, EL, block_size)
    tpe = mask.sum(0)  # [EL]
    bpe = (tpe + block_size - 1) // block_size
    cum = torch.cumsum(bpe, 0)  # [EL]
    bid = torch.arange(N, device=aff.device)
    block_to_expert = (bid.view(N, 1) >= cum[:-1].view(1, EL - 1)).sum(1)
    f_len = min(128, T // 16)
    indices, _ = _wrap_nki(_MBW.find_nonzero_indices_jit)[2](
        input_tensor=mask.float(), col_start_id=torch.zeros(1, dtype=torch.int32, device=aff.device), n_cols=EL,
        chunk_size=T)  # [EL, T] int32
    flat = _wrap_nki(_MBW.indexed_flatten_jit)[2](
        input_tensor=indices, f_len=f_len, output_len=N * block_size + T,
        row_offsets=((cum - bpe) * (block_size // f_len)).to(torch.int32),
        row_offsets_start=torch.zeros(1, dtype=torch.int32, device=aff.device), padding_val=-1)
    return flat[: N * block_size], block_to_expert.to(torch.int32), N, cum[-1]


def routed_nki_cte_hybrid(x, topk_w, topk_ids, w_gu, w_down, expert_start=0, block_size: int = CTE_HYBRID_BLOCK):
    """nkilib moe_cte shard_on_i_hybrid (vllm_neuron.functional.moe_cte), prefill, active blocks only. Same local
    routing, fp32 dense affinities and full worst-case blockwise mapping as nki_cte (no capacity, nothing dropped).
    With num_static_block=0 the kernel is one hardware loop `nl.fori_loop(0, sum(conditions))` over blocks
    0, 1, ...; `conditions` marks the expert-contiguous active prefix [0, A), A = sum_e ceil(load_e / B), so every
    assignment is computed and the empty worst-case tail [A, N) is never visited. Pads stay -1: with skip_token
    every token load/store of the shard-on-I kernel OOB-skips them. Kernel constraints: B % 256 == 0,
    skip_weight=False, NUM_SHARDS == 2 (LNC2), I_l % 16 == 0; the wrapper needs I_l >= 128 (see moe.md).
    Round 3: on neuron tensors with eligible shapes (static `_nki_mapping_eligible`) the same affinities and mapping
    come from `_dense_affinities_select` + `_blockwise_mapping_nki` (no scatter, no T-length cumsum), bit-identical
    to `dense_affinities` + `blockwise_mapping`, which still run everywhere else."""
    NF = _nf()
    import nki.language as nl
    from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
    from vllm_neuron.functional.moe import moe_cte as _m

    EL, H, _, _ = w_gu.shape
    T = x.shape[0]
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    nki_map = _nki_mapping_eligible(x.device, max(T, block_size), EL, block_size)
    aff = _dense_affinities_select(w, lid, EL) if nki_map else dense_affinities(w, lid, EL)
    if T < block_size:  # kernel reads whole blocks of token rows: pad tokens to one block (zero affinity)
        x = torch.cat([x, x.new_zeros(block_size - T, H)], 0)
        aff = torch.cat([aff, aff.new_zeros(block_size - T, EL)], 0)
    if nki_map:
        tpi, b2e, N, active = _blockwise_mapping_nki(aff, block_size)
    else:
        tpi, b2e, N, active = blockwise_mapping(aff, block_size, return_active=True)
    # [N + 2] with trailing zeros as the wrapper documents; the kernel sums every entry, so it runs exactly A blocks
    conditions = (torch.arange(N + 2, device=aff.device) < active).to(torch.int32)
    hybrid = MoECTEImplementation.shard_on_i_hybrid
    assert _m._can_use_moe_cte_kernel(hybrid, x, w_gu, None, None)
    out = NF.moe_cte(
        hidden_states=x,
        expert_affinities_masked=aff.reshape(-1, 1),
        gate_up_proj_weight=w_gu,
        down_proj_weight=w_down,
        token_position_to_id=tpi,
        block_to_expert=b2e.view(N, 1),
        block_size=block_size,
        implementation=hybrid,
        num_static_block=0,
        conditions=conditions,
        activation_function=ActFnType.SiLU,
        skip_token=True,
        skip_weight=False,
        is_tensor_update_accumulating=True,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        compute_dtype=nl.bfloat16,
    )
    return out[:T]


def routed_einsum_all(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """Every local expert on every token in the expert layout (round 4, `auto` for E_L/6 < T <= 256): one gate-up
    einsum over w_gu [E_L, H, 2I] -> [E_L, T, 2, I], h = silu(gate) * up scaled by the fp32 dense local
    affinities (`dense_affinities`, the operand `nki_tkg_all` gets) and rounded to x.dtype, then one contraction
    over (e, i) with w_down [E_L, I, H] that also sums the experts -> [T, H] in x.dtype. Same local routing and
    static shapes as `nki_tkg_all`; no capacity, no host sync, BF16 weights and activations.
    Exactness: a (token, expert) pair the token did not select, and every non-local slot, has affinity exactly 0,
    so its scaled h row is 0 and adds nothing to the contraction. Each selected local expert contributes
    w * down(silu(gate(x)) * up(x)) because down is linear (scaling h before it equals scaling its output). The
    result is therefore the reference sum over the token's local top-k slots, with no assignment dropped. Only
    the rounding differs from `nki_tkg_all`'s POST_SCALE: the affinity is applied to h in fp32 before the BF16
    rounding of the down-projection input, and the expert sum accumulates inside the one contraction. Within the
    BF16 operator tolerance, not bitwise equal (see moe.md). Round 6: for T >= 32 (a static shape test) the
    affinities come from the scatter-free `_dense_affinities_select`, value-identical to `dense_affinities` (top-k
    ids are distinct and non-local slots carry +0 at lid 0). The changed compiled graph may round and accumulate
    differently, so decode stays within the pre-existing BF16 operator tolerance but is not bitwise equal to
    round 4. T < 32 keeps the scatter (select-sum was slower at T = 8 / 16); prefill never reaches this function."""
    T = x.shape[0]
    EL, H, _, I = w_gu.shape
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = _dense_affinities_select(w, lid, EL) if T >= 32 else dense_affinities(w, lid, EL)  # [T, E_L] fp32
    gu = torch.einsum("th,ehj->etj", x, w_gu.reshape(EL, H, 2 * I)).view(EL, T, 2, I)
    h = F.silu(gu[:, :, 0]) * gu[:, :, 1]  # [E_L, T, I]
    h = (h * aff.t().unsqueeze(-1)).to(x.dtype)
    return torch.einsum("eti,eih->th", h, w_down)


def routed_nki(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """Auto: selective moe_tkg for T <= 128 (decode), moe_cte otherwise (see moe.md crossover)."""
    if x.shape[0] <= 128:
        return routed_nki_tkg(x, topk_w, topk_ids, w_gu, w_down, expert_start)
    return routed_nki_cte(x, topk_w, topk_ids, w_gu, w_down, expert_start)


def routed_auto(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """Fastest exact impl per shape from logs/bench/moe.jsonl (device time, real + uniform routing):
    T == 1: torch_gather_w (inside the block region it loses to nki_tkg already at T = 2);
    T <= E_L/6 (and <= 128): nki_tkg selective (cost ~ T*k expert loads, ~0.15 ms per token at tp 1);
    T <= 32: active (round 12: an NKI loop over only the active local experts); T <= 256: einsum_all (round 4: the
    all-expert work as two expert-layout einsums, faster than the moe_tkg all-expert kernel; see moe.md for both);
    larger: nki_cte_hybrid (round 2: active blocks only instead of nki_cte's static worst-case block count; since the
    AgentX port also T in (256, 512], where it took 1.00 ms against nki_tkg_all's 2.88 ms at T = 512; see moe.md).
    Both decode costs scale with I_l, so the crossover depends on E_L only. Capacity-based impls (torch_onehot,
    nki_cte_cf2) are faster for some EP prefill shapes but can drop assignments, so they are not chosen here."""
    T = x.shape[0]
    EL, _, _, I = w_gu.shape
    if T == 1:
        return routed_torch_gather_w(x, topk_w, topk_ids, w_gu, w_down, expert_start)
    if T <= 128 and T <= max(2, EL / 6):
        return routed_nki_tkg(x, topk_w, topk_ids, w_gu, w_down, expert_start)
    if T <= 256:
        return (routed_active if T <= 32 else routed_einsum_all)(x, topk_w, topk_ids, w_gu, w_down, expert_start)
    return routed_nki_cte_hybrid(x, topk_w, topk_ids, w_gu, w_down, expert_start)


# --------------------------------------------------------------------------------------------- shared expert
def _shared_gate(x, sh_gate_w):
    return torch.sigmoid(F.linear(x.float(), sh_gate_w.float()))  # [T, 1]


def shared_expert_torch(x, sh_gate, sh_up, sh_down, sh_gate_w):
    """sigmoid(x @ shared_gate^T) * down(silu(x @ gate) * (x @ up)); weights [H,I_s],[H,I_s],[I_s,H],[1,H]."""
    y = (F.silu(x @ sh_gate) * (x @ sh_up)) @ sh_down
    return (_shared_gate(x, sh_gate_w) * y.float()).to(x.dtype)


def shared_expert_nki(x, sh_gate, sh_up, sh_down, sh_gate_w):
    """nkilib core/mlp via vllm_neuron.functional.mlp (no norm), gate scaling in torch."""
    NF = _nf()
    from nkilib.core.utils.common_types import ActFnType

    _mlp = _VNF_MODS["mlp"]

    if not _mlp._can_use_kernel(x, sh_gate):
        raise ValueError(f"nkilib mlp kernel rejects x{tuple(x.shape)} gate_w{tuple(sh_gate.shape)}")
    y = NF.mlp(x, sh_gate, sh_up, sh_down, act_fn=ActFnType.SiLU)
    return (_shared_gate(x, sh_gate_w) * y.float()).to(x.dtype)


# --------------------------------------------------------------------------------------------- block
def moe_block(x, w: dict, router: str = "torch_topk_first", routed: str = "auto", shared: str = "torch",
              live=None):
    """Router + routed + shared + combine for one rank (partial output; see `shard_moe_weights` collective).

    live (the engine's MoE stages, every phase): None (every other caller) or an fp32 [T] row mask, 1.0 for a real
    row and 0.0 for a padded one (an idle attention-DP group's rows, a prefill chunk's pad tail, a decode batch's
    padding requests: `program.moe_live_rows`). The router's top-k weights are multiplied by it before the routed
    path: a live row's weights are bitwise unchanged (x * 1.0), a padded row's are 0, so its dense local affinities
    are 0 and neither the block mapping nor the active list (built from affinity != 0) gives it an expert. A real
    row's routed sum then depends on the real rows only: the kernels' fp32 accumulation order follows the expert
    schedule of all rows (blocks alternate between programs in expert order; active-list positions), so a padded
    row that adds an expert block or an active expert regroups a real row's sum (plan 49, j190). Router, ids, routed
    impls and the shared expert (still run on every row) are unchanged (moe.md)."""
    tw, tid, _ = IMPLS["moe_router"][router](x, w["gate"])
    if live is not None:
        tw = tw * live[:, None]
    fn = IMPLS["routed_experts"][routed]
    if getattr(fn, "fp8_native", False) and "w_gu_s" in w:  # reads the FP8 experts itself (`routed_fp8`)
        out = fn(x, tw, tid, w, None, w["expert_start"]).float()
    else:
        w_gu, w_down = expert_weights(w, x.dtype)
        out = fn(x, tw, tid, w_gu, w_down, w["expert_start"]).float()
    if w.get("sh_gate") is not None:
        out = out + IMPLS["shared_expert"][shared](
            x, w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"]
        ).float()
    return out.to(x.dtype)


IMPLS: dict[str, dict[str, Callable]] = {
    "moe_router": {
        "torch": moe_router_torch,
        "torch_topk_first": moe_router_torch_topk_first,
        "torch_bf16": moe_router_torch_bf16,
        "nki_topk": moe_router_nki_topk,
    },
    "routed_experts": {
        "torch_dense": routed_torch_dense,
        "torch_gather": routed_torch_gather,
        "torch_gather_w": routed_torch_gather_w,
        "torch_onehot": routed_torch_onehot,
        "nki_tkg": routed_nki_tkg,
        "nki_tkg_all": routed_nki_tkg_all,
        "nki_cte": routed_nki_cte,
        "nki_cte_noskip": routed_nki_cte_noskip,
        "nki_cte_b512": routed_nki_cte_b512,
        "nki_cte_hybrid": routed_nki_cte_hybrid,
        "nki_cte_cf2": routed_nki_cte_cf2,
        "einsum_all": routed_einsum_all,
        "nki": routed_nki,
        "auto": routed_auto,
    },
    "expert_mlp": {"torch": expert_mlp},
    "shared_expert": {"torch": shared_expert_torch, "nki": shared_expert_nki},
}


def shared_expert_torch_own(x, sh_gate, sh_up, sh_down, sh_gate_w):
    """`shared_expert_torch`, placed by the engine on the rank's own rows after the prefill MoE reduce-scatter (the
    whole shared expert, weights `shared_full`; plan 52: not the I_s / world slice over every gathered row), and the
    routed output reaches the reduce-scatter in BF16 with no fp32 round trip (program.py `own_rows`)."""
    return shared_expert_torch(x, sh_gate, sh_up, sh_down, sh_gate_w)


shared_expert_torch_own.own_rows = True
IMPLS["shared_expert"]["torch_own"] = shared_expert_torch_own


# --------------------------------------------------------------------------------------------- active-expert decode
def _make_active_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_active_nki import moe_active_tkg
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return wrap_nki(nki.jit(moe_active_tkg))


_ACTIVE = _make_active_kernel()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def routed_active(x, topk_w, topk_ids, w_gu, w_down, expert_start=0):
    """Only this rank's ACTIVE local experts (some token's dense affinity is nonzero) in the NKI kernel
    `moe_active_nki.moe_active_tkg` on the LNC2 grid (round 12, `auto` for 2 < T <= 32; see moe.md). Local routing
    and fp32 affinities are `einsum_all`'s (`local_routing` + the scatter-free `_dense_affinities_select`,
    value-identical to `dense_affinities`) at every T. The active list is built on device with static shapes, no
    scatter and no host read: used = any(aff != 0) per local expert, n = number used; pos[e] = rank of e among the
    used experts (ascending ids), else n + its rank among the unused ones; act[j] = sum_e e * [pos[e] == j] (an
    [E_L, E_L] compare-and-sum). Both kernel programs run n_half = ceil(n / 2) iterations and program p computes the
    whole expert at list position 2j + p, so every active expert is computed exactly once and an odd n's extra
    iteration takes the first inactive expert, whose affinity column is 0 (adds exactly 0): no assignment is dropped.
    Numerics: gate/up in fp32, h = silu(gate) * up * affinity in fp32 rounded once to BF16 before the down projection
    (einsum_all's order), down and expert sums in fp32, the two program partials summed in fp32 and rounded once to
    x.dtype. Within the BF16 operator tolerance of einsum_all, not bitwise. T > 128 (one x^T partition tile) and a
    missing kernel (CPU-only host) raise; there is no fallback."""
    T, H = x.shape
    EL, _, _, I = w_gu.shape
    if T > 128:
        raise ValueError(f"routed_active needs T <= 128 (one x^T partition tile), got {T}")
    if _ACTIVE is None:
        raise RuntimeError("routed_active needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    w, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = _dense_affinities_select(w, lid, EL)  # [T, E_L] fp32
    used = (aff != 0).any(0)  # [E_L]
    u = used.int()
    n = u.sum()
    pos = torch.where(used, torch.cumsum(u, 0) - 1, n + torch.cumsum(1 - u, 0) - 1)  # list position of expert e
    e = torch.arange(EL, device=x.device)
    act = ((pos.view(EL, 1) == e.view(1, EL)).int() * e.view(EL, 1)).sum(0)  # act[j] = the expert at position j
    n_half = (n + 1) // 2
    parts = _ACTIVE[2](x.t().contiguous(), w_gu.reshape(EL, H * 2 * I), w_down.reshape(EL, I * H),
                       aff.t().contiguous(), act.to(torch.int32).view(EL, 1), n_half.to(torch.int32).view(1, 1))
    return parts.sum(0).to(x.dtype)


IMPLS["routed_experts"]["active"] = routed_active


# --------------------------------------------------------------------------------------------- FP8 experts, no dequant
FP8_ACTIVE_MAX_T = 64  # moe_active_fp8_nki.MAX_T: rows per call of the FP8 active-expert kernel
# Prefill: dequantize and run the local experts in this many groups (E_L / groups each). j81, one EP8 rank, real
# layer-1 experts, the MoE region alone (shared scratchpad MB / device ms):
#   T     whole layer (current)   2 groups      4 groups      8 groups
#   128   671 / 42.70             268 / 20.58   -             67 / 2.26
#   512   805 / 7.87              336 / 8.14    201 / 7.94    134 / 7.90
#   2048  805 / 8.19              403 / 8.57    268 / 8.32    201 / 9.40
# The process's shared scratchpad is the largest region's, so 8 groups set the MoE floor at 201 MB (4: 268 MB,
# 1.1 ms less per layer at T = 2048).
FP8_PREFILL_GROUPS = 8
_FP8_NPROG = 2  # the kernel's LNC2 grid


def _make_active_fp8_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_active_fp8_nki import moe_active_fp8_tkg
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return wrap_nki(nki.jit(moe_active_fp8_tkg))


_ACTIVE_FP8 = _make_active_fp8_kernel()  # built at import time (as _ACTIVE)


def active_list(aff):
    """(act [E_L] int64, n 0-d int64) for dense affinities aff [T, E_L]: `routed_active`'s on-device active list
    (static shapes, no scatter, no host read). act holds the used local experts (some affinity != 0) in ascending
    order, then the unused ones in ascending order; n = number used."""
    EL = aff.shape[1]
    used = (aff != 0).any(0)
    u = used.int()
    n = u.sum()
    pos = torch.where(used, torch.cumsum(u, 0) - 1, n + torch.cumsum(1 - u, 0) - 1)  # list position of expert e
    e = torch.arange(EL, device=aff.device)
    act = ((pos.view(EL, 1) == e.view(1, EL)).int() * e.view(EL, 1)).sum(0)  # act[j] = the expert at position j
    return act, n


def fp8_active_inputs(x, topk_w, topk_ids, w, expert_start=0):
    """The kernel operands of `routed_active_fp8` (torch, static shapes): (xT, w_gu, w_gu_s, w_down, w_down_s, affT,
    act, n_iter) with the FP8 weights and scales flattened per expert (free views) and n_iter = ceil(n / 4) loop trips
    (two programs x two experts per trip)."""
    T, H = x.shape
    EL, _, _, I = w["w_gu"].shape
    wl, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = _dense_affinities_select(wl, lid, EL)  # [T, E_L] fp32
    act, n = active_list(aff)
    n_iter = (n + 2 * _FP8_NPROG - 1) // (2 * _FP8_NPROG)
    return (x.t().contiguous(), w["w_gu"].reshape(EL, H * 2 * I), w["w_gu_s"].reshape(EL, -1),
            w["w_down"].reshape(EL, I * H), w["w_down_s"].reshape(EL, -1), aff.t().contiguous(),
            act.to(torch.int32).view(EL, 1), n_iter.to(torch.int32).view(1, 1))


def routed_active_fp8(x, topk_w, topk_ids, w, expert_start=0):
    """This rank's active local experts straight from their FP8 bytes and 128 x 128 block scales
    (`moe_active_fp8_nki.moe_active_fp8_tkg` on the LNC2 grid): decode, T <= FP8_ACTIVE_MAX_T. No dequantized copy
    of any expert exists; only the active experts' FP8 bytes (and scales) are read. Routing as `routed_active`:
    `local_routing` + `_dense_affinities_select` fp32 affinities, the on-device `active_list`; every active expert is
    computed exactly once and the loop's padding positions take inactive experts (affinity 0, add exactly 0), so no
    assignment is dropped. Numerics (see the kernel docstring): x * s_gu and h * affinity * s_dn are each rounded
    once to BF16 (the dequant path rounds w * s instead), matmuls and sums in fp32, the result rounded once to
    x.dtype. Within the BF16 operator tolerance of the fp32 reference (`fp8_routed_self_test`), not bitwise."""
    T, H = x.shape
    if T > FP8_ACTIVE_MAX_T:
        raise ValueError(f"routed_active_fp8 needs T <= {FP8_ACTIVE_MAX_T}, got {T}")
    if _ACTIVE_FP8 is None:
        raise RuntimeError("routed_active_fp8 needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    parts = _ACTIVE_FP8[_FP8_NPROG](*fp8_active_inputs(x, topk_w, topk_ids, w, expert_start))  # [2, H, T] fp32
    return parts.sum(0).t().to(x.dtype)


def routed_fp8_grouped(x, topk_w, topk_ids, w, expert_start=0, groups: int = FP8_PREFILL_GROUPS):
    """Prefill on FP8 experts: the local experts in `groups` consecutive groups, each dequantized in-graph
    (ops/fp8.py `dequant`, as `expert_weights`) and run by `routed_auto` with its own expert_start, the group outputs
    summed in fp32. A group's routing is the same global top-k restricted to its experts, so the sum over the groups
    is the whole local sum (every assignment once). The dequantized transient is one group's experts (E_L / groups)
    instead of the whole layer's."""
    EL = w["w_gu"].shape[0]
    if EL % groups:
        raise ValueError(f"routed_fp8_grouped: E_L {EL} is not a multiple of groups {groups}")
    G = EL // groups
    out = None
    for g in range(groups):
        sl = slice(g * G, (g + 1) * G)
        w_gu = fp8_ops.dequant(w["w_gu"][sl], w["w_gu_s"][sl], x.dtype)
        w_down = fp8_ops.dequant(w["w_down"][sl], w["w_down_s"][sl], x.dtype)
        y = routed_auto(x, topk_w, topk_ids, w_gu, w_down, expert_start + g * G).float()
        out = y if out is None else out + y
    return out.to(x.dtype)


# Prefill on FP8 experts, gathered (plan 15): blocks of up to FP8_GATHER_ROWS routed rows of one local expert,
# straight from the FP8 bytes (ops/moe_prefill_fp8_nki.py). Rows per block: a power of two dividing 128 (T % 128 == 0).
FP8_GATHER_ROWS = 64


def _make_gathered_fp8_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops.moe_prefill_fp8_nki import moe_gathered_fp8
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return wrap_nki(nki.jit(moe_gathered_fp8))


_GATHERED_FP8 = _make_gathered_fp8_kernel()  # built at import time (as _ACTIVE)


def gathered_scales(w_gu_s, w_down_s):
    """The kernel's per-partition scale tables (torch, broadcasts): (w_gu_sp [E_L, 128 * KH * 2 * nit],
    w_down_sp [E_L, 128 * nit * KH]) bf16 with KH = H / 128, nit = I / 128. Gate/up: SBUF partition p holds rows
    h = p * KH + k (k < KH) of the expert's [H, 2I] block, whose scale block is h // 128, so entry (p, k, g, ib) =
    w_gu_s[e, (p KH + k) // 128, g, ib]: the scales repeated 128 times along H, read as [128, KH]. Down: w_down_s[e]
    repeated on every partition. Materialized as a broadcast multiply by 1 (exact; `fp8_ops.dequant`'s pattern)."""
    EL, KH, _, nit = w_gu_s.shape
    P = fp8_ops.BLOCK
    one = torch.ones(P, dtype=w_gu_s.dtype, device=w_gu_s.device)
    sg = (w_gu_s.view(EL, KH, 1, 2, nit) * one.view(1, 1, P, 1, 1)).reshape(EL, P * KH * 2 * nit)  # h = blk*128 + q
    sd = (w_down_s.view(EL, 1, nit * KH) * one.view(1, P, 1)).reshape(EL, P * nit * KH)
    return sg, sd


def _token_lists_nki_eligible(device, T: int, EL: int) -> bool:
    """find_nonzero_indices on one chunk of T rows: neuron tensors, T % 128 == 0, T <= 16384, E_L even."""
    return _MBW is not None and device.type == "neuron" and T % 128 == 0 and 0 < T <= 16384 and EL % 2 == 0


def token_lists(mask):
    """[E, T] int64 for a bool [T, E] assignment mask: row e = the token ids with mask[t, e], ascending, then
    T (padding). Device: nkilib find_nonzero_indices (-1 padded, replaced by T); host: a sort."""
    T, EL = mask.shape
    if _token_lists_nki_eligible(mask.device, T, EL):
        idx, _ = _wrap_nki(_MBW.find_nonzero_indices_jit)[2](
            input_tensor=mask.float(), col_start_id=torch.zeros(1, dtype=torch.int32, device=mask.device),
            n_cols=EL, chunk_size=T)  # [EL, T] int32, ascending ids then -1
        idx = idx.long()
        return torch.where(idx >= 0, idx, T)
    t = torch.arange(T, device=mask.device).view(1, T)
    return torch.where(mask.t(), t, T).sort(dim=1).values


def gathered_rows(aff2, idx, rows: int = FP8_GATHER_ROWS, nprog: int = _FP8_NPROG):
    """The token lists of `moe_gathered_fp8` for dense affinities aff2 [T, E_L + 2] (last two columns 0) and their
    `token_lists` idx [E_L + 2, T] (ascending ids, padding T): (tok [NR, rows] int32, tokf [NR, rows] int32, affl
    [T (E_L + 2), 1] fp32), NR = (E_L + 2) T / rows. Elementwise ops and a free view only.

    tok row e * (T / rows) + j = expert e's routed token ids j * rows .. (j + 1) * rows - 1, padded with nprog * T
    (out of bounds of the kernel's x-row gather and of every program's partial rows). tokf = the same entries as
    indices into affl = aff2 flattened (row-major, a view): t * (E_L + 2) + e, so the kernel reads each listed row's
    weight with an indirect DMA, the pattern of its x-row gather. A pad (t = T) gives T (E_L + 2) + e, out of bounds
    of affl, so a pad reads nothing. (Replaces a torch index_select lookup of the weights: the schedule graph holding
    it failed neuronx-cc 2.28, [NCC_IRAC901], j110.) The two empty columns give all-pad rows (from E_L T / rows on)."""
    T, EL2 = aff2.shape
    nper = T // rows
    tok = torch.where(idx < T, idx, nprog * T).reshape(EL2 * nper, rows).to(torch.int32)
    tokf = (idx * EL2 + torch.arange(EL2, device=aff2.device).view(EL2, 1)).reshape(EL2 * nper, rows).to(torch.int32)
    return tok, tokf, aff2.reshape(T * EL2, 1)


def gathered_blocks(aff2, rows: int = FP8_GATHER_ROWS, nprog: int = _FP8_NPROG):
    """The block schedule of `moe_gathered_fp8` for dense affinities aff2 [T, E_L + 2] (last two columns 0): (b2e
    [NB, 1] int32, brow [NB, 1] int32, n_iter [1, 1] int32), built only from the ops of plan 2's on-device
    `active_list` (comparisons, reductions over dim 0, a cumsum over experts, 0-d floor division).

    Expert e has bpe[e] = ceil(n_e / rows) blocks (a count of the block starts j * rows below n_e, no division);
    block b < A = sum(bpe) is expert e(b) = #{e' : cum[e'] <= b} (cum = cumsum(bpe)) and its j = b - sum_{e' < e(b)}
    bpe[e'], so the blocks list every expert's rows exactly once, in expert order; brow[b] = e(b) T / rows + j. A
    position b >= A gets expert 0 and the first all-pad row (E_L T / rows): no row read, no row written. n_iter =
    ceil(A / (2 nprog)) trips for every program (two blocks per trip; program 0, which holds ceil(A / 2) of the
    blocks, needs exactly that many, so the uniform count costs no wall time). NB = the worst-case block count +
    2 nprog covers every position the loop visits ((2 j + s) nprog + p < 2 nprog n_iter <= A + 2 nprog - 1)."""
    T, EL2 = aff2.shape
    EL = EL2 - 2
    nper = T // rows
    dev = aff2.device
    cnt = (aff2 != 0).int().sum(0)  # [EL2] rows per expert
    starts = torch.arange(nper, device=dev) * rows
    bpe = (starts.view(nper, 1) < cnt.view(1, EL2)).int().sum(0)  # [EL2] ceil(cnt / rows)
    cum = torch.cumsum(bpe, 0)
    A = bpe.sum()
    NB = min(_worst_case_blocks(T, EL, rows), EL * nper) + 2 * nprog
    b = torch.arange(NB, device=dev)
    le = (cum.view(EL2, 1) <= b.view(1, NB)).int()  # [EL2, NB]: e' < e(b)
    e = le.sum(0)
    j = b - (bpe.view(EL2, 1) * le).sum(0)
    a = (b < A).int()
    brow = a * (e * nper + j) + (1 - a) * (EL * nper)
    b2e = a * e
    n_iter = (A + 2 * nprog - 1) // (2 * nprog)
    return (b2e.to(torch.int32).view(NB, 1), brow.to(torch.int32).view(NB, 1), n_iter.to(torch.int32).view(1, 1))


def gathered_mapping(aff2, rows: int = FP8_GATHER_ROWS, nprog: int = _FP8_NPROG):
    """The mapping operands of `moe_gathered_fp8` (torch, static shapes, no host read, no scatter) for dense
    affinities aff2 [T, E_L + 2] fp32 whose last two columns are 0 (`_dense_affinities_select(.., E_L + 2)`): (tok,
    tokf, affl, b2e, brow, n_iter), see `gathered_rows` and `gathered_blocks`."""
    T = aff2.shape[0]
    if T % rows:
        raise ValueError(f"gathered_mapping: T {T} is not a multiple of rows {rows}")
    return (*gathered_rows(aff2, token_lists(aff2 != 0), rows, nprog), *gathered_blocks(aff2, rows, nprog))


def gathered_fp8_inputs(x, topk_w, topk_ids, w, expert_start=0, rows: int = FP8_GATHER_ROWS):
    """The operands of `moe_gathered_fp8` (torch, static shapes): (x, w_gu, w_gu_sp, w_down, w_down_sp, tok, tokf,
    affl, b2e, brow, n_iter), weights flattened per expert (free views)."""
    T, H = x.shape
    EL, _, _, I = w["w_gu"].shape
    wl, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff2 = _dense_affinities_select(wl, lid, EL + 2)  # [T, E_L + 2] fp32, the last two columns 0 (lid < E_L)
    sg, sd = gathered_scales(w["w_gu_s"], w["w_down_s"])
    return (x.contiguous(), w["w_gu"].reshape(EL, H * 2 * I), sg, w["w_down"].reshape(EL, I * H), sd,
            *gathered_mapping(aff2, rows))


def routed_gathered_fp8(x, topk_w, topk_ids, w, expert_start=0, rows: int = FP8_GATHER_ROWS):
    """Prefill on FP8 experts without any dequantized copy (`moe_prefill_fp8_nki.moe_gathered_fp8` on the LNC2 grid):
    every local expert with routed rows runs on blocks of up to `rows` of its rows (gathered by token id), reading
    its FP8 bytes and block scales once per block; each (token, local expert) assignment is computed exactly once
    (`gathered_mapping`). Numerics: x * s_gu and h * s_dn each rounded once to BF16, matmuls and the
    affinity-weighted sums in fp32 (two partials, summed in fp32), the result rounded once to x.dtype. Within the
    BF16 operator tolerance of the fp32 reference (`fp8_routed_self_test`), not bitwise. Needs T % 128 == 0."""
    T, H = x.shape
    if T % 128:
        raise ValueError(f"routed_gathered_fp8 needs T % 128 == 0, got {T}")
    if _GATHERED_FP8 is None:
        raise RuntimeError("routed_gathered_fp8 needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    parts = _GATHERED_FP8[_FP8_NPROG](*gathered_fp8_inputs(x, topk_w, topk_ids, w, expert_start, rows))  # [2T, H]
    return parts.view(_FP8_NPROG, T, H).sum(0).to(x.dtype)


def routed_fp8(x, topk_w, topk_ids, w_gu, w_down=None, expert_start=0):
    """Routed experts of the FP8 checkpoint without the whole-layer dequantization (`moe_block` passes the weight
    dict as w_gu, attribute `fp8_native`): decode (T <= FP8_ACTIVE_MAX_T) `routed_active_fp8`, prefill with
    T % 128 == 0 (every prefill bucket of the served profiles) `routed_gathered_fp8` (plan 15: no dequantized copy,
    3.0-3.4x faster than the grouped dequant at T = 512-1024, 64 MiB shared scratchpad, bench_moe_fp8 j111), any
    other T > FP8_ACTIVE_MAX_T the same kernel on T padded to a multiple of 128 (`routed_fp8_gathered`), a host
    without the NKI kernel `routed_fp8_grouped` (FP8_PREFILL_GROUPS groups; also the control impl "fp8_grouped").
    (Two 64-row active-kernel calls for the 128-row bucket passed the routed-only self-test but fail in neuronx-cc
    2.28 inside moe_block: NCC_ILSA902 LegalizeSundaAccess, j81.) Called with BF16 tensors (the BF16 checkpoint, or
    a caller that dequantized already, e.g. the all-to-all MoE stage) it is `routed_auto` with the E_L = 64 decode
    choice: 2 <= T <= 32 runs `routed_active` (routed_auto picks nki_tkg up to T = E_L / 6, which is ~3x slower than
    `active` at E_L = 64: plan 3 probe, j41)."""
    T = x.shape[0]
    if isinstance(w_gu, dict):
        return routed_fp8_gathered(x, topk_w, topk_ids, w_gu, None, expert_start)
    if 2 <= T <= 32:
        return routed_active(x, topk_w, topk_ids, w_gu, w_down, expert_start)
    return routed_auto(x, topk_w, topk_ids, w_gu, w_down, expert_start)


routed_fp8.fp8_native = True
IMPLS["routed_experts"]["fp8"] = routed_fp8


def pad_rows(x, topk_w, topk_ids, multiple: int = 128):
    """x and its routing padded with zero rows to a multiple of `multiple`: the pad rows have affinity 0 and expert
    id -1 (no local expert for any expert_start >= 0), so no kernel visits them and they add nothing."""
    n = -x.shape[0] % multiple
    if n == 0:
        return x, topk_w, topk_ids
    k = topk_ids.shape[1]
    return (torch.cat([x, x.new_zeros(n, x.shape[1])]), torch.cat([topk_w, topk_w.new_zeros(n, k)]),
            torch.cat([topk_ids, topk_ids.new_full((n, k), -1)]))


def routed_fp8_gathered(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    """FP8-native impl "fp8_gathered" (= "fp8" on FP8 weights): decode (T <= FP8_ACTIVE_MAX_T) `routed_active_fp8`,
    any larger T `routed_gathered_fp8`, T padded to a multiple of 128 with routing-free rows (`pad_rows`) and the
    result cut back to T; `routed_fp8_grouped` only on a host without the NKI kernel. (The grouped dequant for a T
    that is not a multiple of 128, e.g. the 192 rows of 64 decode slots with MTP k = 2, cost ~7 ms per MoE block vs
    0.3-0.7 ms for the kernel at T = 256: plan 44 j171.)"""
    T = x.shape[0]
    if T <= FP8_ACTIVE_MAX_T:
        return routed_active_fp8(x, topk_w, topk_ids, w, expert_start)
    if _GATHERED_FP8 is None:
        return routed_fp8_grouped(x, topk_w, topk_ids, w, expert_start)
    if T % 128 == 0:
        return routed_gathered_fp8(x, topk_w, topk_ids, w, expert_start)
    return routed_gathered_fp8(*pad_rows(x, topk_w, topk_ids), w, expert_start)[:T]


def routed_fp8_grouped_impl(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    """FP8-native impl "fp8_grouped" (the control): decode `routed_active_fp8`, prefill `routed_fp8_grouped`."""
    if x.shape[0] <= FP8_ACTIVE_MAX_T:
        return routed_active_fp8(x, topk_w, topk_ids, w, expert_start)
    return routed_fp8_grouped(x, topk_w, topk_ids, w, expert_start)


routed_fp8_gathered.fp8_native = True
routed_fp8_grouped_impl.fp8_native = True
IMPLS["routed_experts"]["fp8_gathered"] = routed_fp8_gathered
IMPLS["routed_experts"]["fp8_grouped"] = routed_fp8_grouped_impl


def fp8_self_test_routing(T: int, EL: int, expert_start: int, case: str, seed: int = 0):
    """Global top-k (weights fp32 [T, k], ids int64 [T, k]) for `fp8_routed_self_test`. "uniform": k distinct experts
    of 512 per row (uniform), softmax weights, row 0 holding at least one local expert; "none": no local expert
    (every id outside [expert_start, expert_start + E_L)); "all": every local expert used (row t takes local experts
    (10 t + j) % E_L, j < k); "sparse<n>": only rows 0 .. n - 1 hold a local expert, one each, all distinct (n blocks
    in all: the gathered kernel's shortest schedules, n_iter = ceil(n / 4) trips); "padded": T / 16 uniform rows,
    then pad rows sharing one top-k with two local experts (a short prompt padded to its prefill bucket: few experts,
    many full blocks of the same rows)."""
    g = torch.Generator().manual_seed(seed)
    other = torch.tensor([e for e in range(N_EXPERTS) if not expert_start <= e < expert_start + EL])
    if case == "uniform":
        tid = torch.stack([torch.randperm(N_EXPERTS, generator=g)[:TOP_K] for _ in range(T)])
        if not bool(((tid[0] >= expert_start) & (tid[0] < expert_start + EL)).any()):
            tid[0, 0] = expert_start + int(torch.randint(0, EL, (1,), generator=g))
    elif case == "none" or case.startswith("sparse"):
        tid = torch.stack([other[torch.randperm(len(other), generator=g)[:TOP_K]] for _ in range(T)])
        if case != "none":
            n = int(case[6:])
            tid[:n, 0] = expert_start + (torch.arange(n) * 7 + 3) % EL
    elif case == "all":
        tid = expert_start + (torch.arange(T).view(T, 1) * TOP_K + torch.arange(TOP_K).view(1, TOP_K)) % EL
    elif case == "padded":
        n = max(T // 16, 1)
        tid = torch.stack([torch.randperm(N_EXPERTS, generator=g)[:TOP_K] for _ in range(T)])
        tid[n:] = torch.cat([expert_start + torch.tensor([5 % EL, 17 % EL]), other[:TOP_K - 2]])
    else:
        raise ValueError(case)
    tw = torch.softmax(torch.randn(T, TOP_K, generator=g), -1)
    if case == "padded":
        tw[n:] = tw[n]
    return tw.float(), tid.long()


def routed_fp8_reference(x, topk_w, topk_ids, w: dict, expert_start: int = 0):
    """Host fp32 reference of the routed experts on FP8 weights (w_gu / w_down + block scales, host tensors): each
    routed local expert dequantized exactly (`fp8_ops.dequant` in fp32), SwiGLU and the affinity-weighted sum in
    fp32, only over the rows that route to it. Rows with no local expert are exactly 0. Returns fp32 [T, H]."""
    w_gu, s_gu, w_dn, s_dn = (w[k] for k in ("w_gu", "w_gu_s", "w_down", "w_down_s"))
    EL, H, _, I = w_gu.shape
    wl, lid, _ = local_routing(topk_w, topk_ids, expert_start, EL)
    aff = dense_affinities(wl, lid, EL)
    xf = x.float()
    out = torch.zeros(x.shape[0], H)
    for e in (aff != 0).any(0).nonzero().flatten().tolist():
        r = (aff[:, e] != 0).nonzero().flatten()
        gu = (xf[r] @ fp8_ops.dequant(w_gu[e], s_gu[e], torch.float32).reshape(H, 2 * I)).view(-1, 2, I)
        out[r] += aff[r, e:e + 1] * ((F.silu(gu[:, 0]) * gu[:, 1]) @ fp8_ops.dequant(w_dn[e], s_dn[e], torch.float32))
    return out


def fp8_routed_self_test(w: dict, device, rows=(1, 16, 128, 2048), routed: str = "fp8", run=None, log=print,
                         tol: float = 2e-2) -> list:
    """Device startup check of the FP8-native routed impl `routed` (default "fp8": `routed_active_fp8` at decode,
    `routed_gathered_fp8` at prefill, `routed_fp8_grouped` for a prefill T off the 128-row grid) on the rank's real
    layer weights `w` (FP8 w_gu / w_down + scales, int expert_start), fixed random rows and the routings of
    `fp8_self_test_routing`, against the host fp32 reference `routed_fp8_reference` on the same bytes: every row count
    of `rows` with uniform routing, plus T = 1 with no local expert (the output must be exactly 0) and T = 16 with every
    local expert active, and when `rows` has prefill counts (> FP8_ACTIVE_MAX_T) the largest with every local expert
    active (10 T / E_L rows each) and the smallest with no local expert, the smallest with 1, 3 and 7 blocks
    (`fp8_self_test_routing` "sparse<n>") and both with a padded chunk ("padded"). Pass: finite, rel error (Frobenius) <
    tol, every row with output within 5 tol, and exactly 0 on every row with no local expert. Raises RuntimeError with
    both values on a mismatch; returns the per-case results. The reference runs on the host so the test leaves nothing
    on the device: a device reference needs the layer dequantized either in-graph (a NEFF whose 0.63 GB scratch sizes
    the shared scratchpad for the process's life) or as region inputs (the compiled region keeps its inputs, 0.63 GB of
    tensors, j88). ``run(fn, *args)``: how to run one region (default `runtime.compile` on `device`).
    """
    if run is None:
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        def run(fn, *args):
            return rt.compile(fn)(*args).cpu()

    fn = IMPLS["routed_experts"][routed]
    keys = ("w_gu", "w_gu_s", "w_down", "w_down_s")
    EL, H = w["w_gu"].shape[0], w["w_gu"].shape[1]
    es = int(w["expert_start"])
    wd = [w[k].to(device) for k in keys]
    wh = {k: w[k].cpu() for k in keys}

    def new(x, tw, tid, a, b, c, d):
        return fn(x, tw, tid, dict(w_gu=a, w_gu_s=b, w_down=c, w_down_s=d), None, es)

    cases = [(T, "uniform") for T in rows] + [(1, "none"), (min(16, max(rows)), "all")]
    pre = [T for T in rows if T > FP8_ACTIVE_MAX_T]
    if pre:  # prefill: every local expert with many rows (several blocks each), and no local expert at all
        cases += [(max(pre), "all"), (min(pre), "none")]
        # the gathered kernel's shortest schedules (1, 3, 7 blocks: one or two trips) and padded chunks (plan 15, j121)
        cases += [(min(pre), "sparse1"), (min(pre), "sparse3"), (min(pre), "sparse7"),
                  *dict.fromkeys([(min(pre), "padded"), (max(pre), "padded")])]
    out = []
    for i, (T, case) in enumerate(cases):
        t0 = time.time()
        g = torch.Generator().manual_seed(100 + i)
        x = torch.randn(T, H, generator=g).to(torch.bfloat16)
        tw, tid = fp8_self_test_routing(T, EL, es, case, seed=i)
        yn = run(new, x.to(device), tw.to(device), tid.to(device), *wd).float()
        nt = torch.get_num_threads()
        torch.set_num_threads(min(nt, 4))  # every rank computes the reference at once on the shared host
        try:
            yc = routed_fp8_reference(x, tw, tid, wh, es)
        finally:
            torch.set_num_threads(nt)
        err = (yn - yc).norm(dim=1)
        ref = yc.norm(dim=1)
        live = ref > 0
        r = dict(T=T, case=case, finite=bool(torch.isfinite(yn).all()),
                 rel=float((yn - yc).norm() / yc.norm().clamp_min(1e-30)),
                 row_rel_max=float((err[live] / ref[live]).max()) if bool(live.any()) else 0.0,
                 zero_rows_exact=bool((yn[~live] == 0).all()), ref_norm=float(yc.norm()),
                 secs=round(time.time() - t0, 1))
        if case == "none":
            ok = r["finite"] and bool((yn == 0).all()) and bool((yc == 0).all())
        else:
            ok = (r["finite"] and r["rel"] < tol and r["row_rel_max"] < 5 * tol and r["zero_rows_exact"]
                  and r["ref_norm"] > 0)
        out.append(r)
        if not ok:
            idx = int((err / ref.clamp_min(1e-30)).argmax())
            raise RuntimeError(f"FP8 routed impl {routed!r} self-test failed: {r}; row {idx}: new "
                               f"{yn[idx, :6].tolist()} reference {yc[idx, :6].tolist()}")
    log(f"FP8 routed impl {routed!r} self-test passed vs the host fp32 reference: " +
        ", ".join(f"T={r['T']} {r['case']} rel {r['rel']:.2e} (row max {r['row_rel_max']:.2e})" for r in out))
    return out


# plan 48: the weights-stationary FP8 prefill impl "fp8_ws_dq" (ops/moe_wstat.py, plan 44's ws_dq kernel without
# out-of-bounds skips); it imports this module, so it comes last. Imported here, not at the first call: its NKI kernels
# must be defined before dynamo traces a region.
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat as _WSTAT  # noqa: E402,F401
# plan 55: the PD prefill engine's routed arm "fp8_esplit_pd" (ops/moe_esplit_pd.py: plan 54's expert-split kernel on
# plan 55's device router and table prep); its NKI kernels are defined at import, like moe_wstat's.
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd as _ESPLIT_PD  # noqa: E402,F401
# Track B2 / plan 134: the PD prefill engine's routed arm "fp8_prefill_v24" (ops/moe_prefill_v2.py: K1 / K2 and the
# V2.6 experts kernel v26_p2_m4); it registers the impl and defines its NKI kernels at import, like moe_esplit_pd's.
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2 as _PREFILL_V2  # noqa: E402,F401
