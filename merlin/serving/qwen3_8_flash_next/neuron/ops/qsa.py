"""QSA (Qwen sparse attention) op family for Trainium2 (BF16), mirroring flashnext/reference/ops/qsa.py.

Per QSA layer (one request chunk = prefill, or a batch of single tokens = decode)::

    q, k, v, gate   = qsa_project(x, w, cos, sin)          # q/k Gemma norm + partial NeoX RoPE (64 of 256 ch)
    q_idx, raw_k    = indexer_project(x, w, cos, sin)       # 4 heads x 128 (norm+RoPE), raw key (no norm)
    cache_write(...)                                        # K, V -> paged pools via slot mapping
    comp            = indexer_compress(groups, cos4, sin4)  # mean of 4 raw keys, norm, RoPE at 4j (+ raw ring)
    scores          = indexer_scores(q_idx, comp_ctx)       # sum_h relu(q_h . k) / sqrt(128), fp32
    groups, valid   = indexer_select(scores, positions)     # top-512 groups of 4 + open-group causal tail
    attn            = qsa_sparse_attention(q, pools, ...)   # impls: torch_dense / torch_sparse / nki
    y               = qsa_output(attn, gate, o_w)           # o_proj(attn * sigmoid(gate))

Everything is static-shape and traceable in one `runtime.compile` region (no .item(), no data-dependent
Python control flow). The only static decisions are on shapes (context bucket C, chunk T, batch B).

Paged cache (per layer, per TP rank)
------------------------------------
- ``k``, ``v``: ``[num_blocks, BLOCK_SIZE, Hkv_rank, 256]`` bf16, post norm/RoPE (V raw).
- ``raw``: ``[num_blocks, R, 128]`` bf16, the raw-key ring: per block, the indexer raw keys (no norm) of its
  latest tokens, entry p % R. A raw key is read only to compress its group; tokens of a group written in an
  earlier step (chunk or decode) are read back from the ring, this step's from the projection
  (``indexer_compress_write``). R = ``ring_width(mtp_k)``: 4 without MTP or with one draft token (1 KiB per
  block instead of the 8 KiB of all its raw keys: 35 instead of 42 KiB per block of the four pools at
  kv_heads 1), wider for longer drafts (a rejected draft must not overwrite a key a later step reads).
- ``comp``: ``[num_blocks, BLOCK_SIZE // 4, 128]`` bf16 compressed keys; group g of a request lives in
  the block that holds its tokens (BLOCK_SIZE % 4 == 0, so a group never straddles blocks).
- All four pools share one block table per request. Block 0 is the NULL block: padded block-table
  entries point to it and invalid writes (padding tokens, incomplete groups) land in it. A request resumed
  at a later step (next chunk, decode) finds its open group's earlier raw keys in its own last block; a
  prefix restore starts at a 32-aligned depth (state.Alloc.new_request asserts it), i.e. at a group
  boundary, so it never needs them.
- BLOCK_SIZE = 32 (as vllm-neuron): 32 tokens x 2 heads x 256 x 2 B = 32 KiB per block per K/V pool row
  (large DMA descriptors for block gathers), 8 compressed groups/block, and low internal fragmentation.
  The sparse gather works at 4-token-group granularity (4 x Hkv x 256 x 2 B = 4 KiB contiguous at tp=1),
  independent of BLOCK_SIZE.

Selection format (shared by all attention impls)
------------------------------------------------
``indexer_select`` returns ``groups [B, Tq, 513]`` (int32 compressed-group ids: 512 top-k slots + the open
group ``(p+1)//4``) and ``valid [B, Tq, 513*4]`` (per-token flag). Token ``4*groups[..., i] + j`` is
attended iff ``valid[..., 4*i + j]``. ``selection_to_token_indices`` converts to the reference's
``[T, 2051]`` (-1 padded) index format. When the context bucket has <= 512 groups the top-k is skipped and
the selection is all visible groups (exactly the reference's dense-causal regime).

Tensor parallel (see shard_qsa_weights and qsa.md)
--------------------------------------------------
24 Q heads / tp per rank; each rank holds the KV head(s) its Q heads use (h -> h // 12):
tp1: Q 0-23, KV {0,1}; tp2: Q 12r..12r+11, KV r; tp4: 6 Q, KV r//2 (KV replicated x2);
tp8: 3 Q, KV r//4 (replicated x4). tp16 does not divide 24: ``pad_heads=True`` pads to 32 heads
(2/rank, ranks 12-15 hold zero heads); the recommended deployment is attention-DP (2 x tp8).
The indexer (one key head, 4 query heads, 3.3 MB of weights) is replicated on every rank, so each rank
computes the identical selection locally; no collective. o_proj is row-parallel: the caller all-reduces
the [N, 2560] output (sum over ranks).
"""

from __future__ import annotations
import contextlib
import math
import os

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- geometry
NUM_HEADS = 24
NUM_KV_HEADS = 2
HEAD_DIM = 256
ROTARY_DIM = 64
ROPE_THETA = 1.0e7
IDX_HEADS = 4
IDX_DIM = 128
IDX_PROJ_ROWS = (IDX_HEADS + 1) * IDX_DIM  # 640: [q_idx (4*128) | raw_k (128)]
RATIO = 4
BUDGET = 2048
TOPK_GROUPS = BUDGET // RATIO  # 512
SEL_GROUPS = TOPK_GROUPS + 1  # + open group
SEL_WIDTH = SEL_GROUPS * RATIO  # 2052 token slots
EPS = 1e-6
BLOCK_SIZE = 32
NULL_BLOCK = 0
_NEG = -1.0e30
_TIE_EPS = 1.0e-30  # lowers score by col*1e-30: breaks exact (zero) ties towards the lower group, like the
# reference's stable sort; invisible for any score > ~1e-20.
FP8 = torch.float8_e4m3fn
TRN_FP8_MAX = 240.0  # Trainium2 IEEE-style float8_e4m3 largest finite value (exponent 15 is Inf/NaN)
KV_K_SCALE = 1.0     # optional static K scale for FP8 KV pools (1.0 = unscaled; >1 extends dynamic range)
KV_V_SCALE = 1.0     # optional static V scale for FP8 KV pools (1.0 = unscaled; e.g. 2.0 covers [-480, 480])
RING_GATHERS = ("flat", "2idx")
RING_GATHER = "flat"  # EngineConfig.qsa_ring_gather (`configure_ring_gather`)
_CONFIGURED: dict = {}  # the process-global settings an engine has configured (`_configure_once`)


def _configure_once(name: str, value) -> None:
    """Record a process-global setting before tracing. The regions an engine traces read it, so a second call in the
    same process with another value raises RuntimeError (tests reset `_CONFIGURED`)."""
    prev = _CONFIGURED.setdefault(name, value)
    if prev != value:
        raise RuntimeError(f"qsa {name} is already {prev!r} in this process; refusing {value!r}")


def _check_kv_scales(k_scale: float, v_scale: float) -> tuple[float, float]:
    if k_scale <= 0 or v_scale <= 0:
        raise ValueError(f"kv scales must be > 0, got k_scale={k_scale}, v_scale={v_scale}")
    return float(k_scale), float(v_scale)


def configure_kv_scales(k_scale: float = 1.0, v_scale: float = 1.0) -> None:
    """Set process-global static FP8 KV quantization scales (called by Engine.__init__ before tracing; once per
    process, `_configure_once`; a self-test's own scales: `kv_scales_override`)."""
    global KV_K_SCALE, KV_V_SCALE
    ks = _check_kv_scales(k_scale, v_scale)
    _configure_once("kv_scales", ks)
    KV_K_SCALE, KV_V_SCALE = ks


@contextlib.contextmanager
def kv_scales_override(k_scale: float, v_scale: float):
    """Static FP8 KV scales for the duration of a self-test or a test, restored on exit (the configured record is
    left as it is)."""
    global KV_K_SCALE, KV_V_SCALE
    prev = KV_K_SCALE, KV_V_SCALE
    KV_K_SCALE, KV_V_SCALE = _check_kv_scales(k_scale, v_scale)
    try:
        yield
    finally:
        KV_K_SCALE, KV_V_SCALE = prev


def configure_ring_gather(mode: str = "flat") -> None:
    """EngineConfig.qsa_ring_gather: how `ring_raw` reads earlier steps' keys from the raw-key ring, the same values
    either way. "flat" is origin/main's one-index gather over ring.view(-1, IDX_DIM); "2idx" a [block, slot] gather,
    like cache_write's scatter (the flat view makes neuronx-cc copy the whole aliased cache["raw"] pool every call:
    ~106 MB at 52,000 blocks, +4.70 ms/step in j388). Called by Engine.__init__ before tracing, once per process
    (`_configure_once`)."""
    global RING_GATHER
    if mode not in RING_GATHERS:
        raise ValueError(f"qsa ring gather {mode!r}: expected one of {RING_GATHERS}")
    _configure_once("ring_gather", mode)
    RING_GATHER = mode


def to_pool_dtype(values: torch.Tensor, dtype: torch.dtype, scale: float = 1.0) -> torch.Tensor:
    """Cast tensor to a KV/comp pool storage dtype. For Trainium FP8 E4M3, divides by `scale` (when != 1.0)
    and clamps to [-240.0, 240.0] before casting so no Trainium Inf/NaN byte (exponent 15) can enter the pool."""
    if dtype == FP8:
        if values.dtype == FP8 and scale == 1.0:
            return values
        x = values if scale == 1.0 else (values.float() * (1.0 / scale)).to(
            values.dtype if values.dtype != FP8 else torch.float32)
        return x.clamp(-TRN_FP8_MAX, TRN_FP8_MAX).to(FP8)
    return values.to(dtype)


# ----------------------------------------------------------------------------- helpers
def make_rope_table(max_pos: int, rotary_dim: int = ROTARY_DIM, theta: float = ROPE_THETA) -> torch.Tensor:
    """[max_pos, rotary_dim] fp32 = [cos | sin] (bit-identical to reference.ops.rope.rope_cos_sin)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    freqs = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def rope_lookup(table: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cs = table[positions.reshape(-1).long()]
    half = table.shape[-1] // 2
    return cs[:, :half], cs[:, half:]


def _gemma_norm(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [N, heads, D]; NeoX rotation of the first 2*cos.shape[-1] channels (fp32 math)."""
    half = cos.shape[-1]
    rot = x[..., : 2 * half].float()
    x1, x2 = rot[..., :half], rot[..., half:]
    c, s = cos[:, None, :].float(), sin[:, None, :].float()
    out = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)
    return torch.cat((out, x[..., 2 * half :]), dim=-1)


# ----------------------------------------------------------------------------- projections
def qkv_idx_splits(w: dict) -> tuple[int, int, int]:
    """Row sizes ``(q_half, kv_rows, idx_rows)`` of a packed ``w["qkv_idx_proj"]`` (or transposed
    ``w["qkv_idx_proj_t"]``) tensor.

    Layout of ``qkv_idx_proj`` along dim 0 (or ``qkv_idx_proj_t`` along dim 1; all blocks multiples of 128,
    HBM-neutral vs the 4 separate weights):
      ``[q (q_half) | gate (q_half) | k (kv_rows) | v (kv_rows) | idx_qk (640)]``.
    De-interleaving ``[q_0, g_0, ...]`` -> ``[q_0..q_{Hq-1}, g_0..g_{Hq-1}]`` makes ``q`` and ``gate`` contiguous
    slices (zero strided de-interleave copy in XLA) while keeping every 256-row head block 128-row aligned.
    """
    q_half = w["o_proj"].shape[1] if "o_proj" in w else w["o_proj_t"].shape[0]
    idx_rows = IDX_PROJ_ROWS
    out_dim = w["qkv_idx_proj"].shape[0] if "qkv_idx_proj" in w else w["qkv_idx_proj_t"].shape[1]
    rem = out_dim - 2 * q_half - idx_rows
    assert rem > 0 and rem % (2 * HEAD_DIM) == 0, (
        out_dim, w["o_proj"].shape if "o_proj" in w else w["o_proj_t"].shape)
    return q_half, rem // 2, idx_rows


def prepare_qsa_weights(w: dict) -> dict:
    """HBM-neutral packing of ``q_proj``, ``k_proj``, ``v_proj``, ``idx_qk`` into ONE contiguous ``qkv_idx_proj``
    tensor (0 extra bytes: drops the 4 separate tensors). Idempotent; leaves all other keys untouched."""
    if "qkv_idx_proj" in w or "qkv_idx_proj_t" in w:
        return dict(w)
    qp = w["q_proj"]
    hq = qp.shape[0] // (2 * HEAD_DIM)
    qg = qp.view(hq, 2, HEAD_DIM, -1)
    q_only = qg[:, 0].contiguous().reshape(hq * HEAD_DIM, -1)
    g_only = qg[:, 1].contiguous().reshape(hq * HEAD_DIM, -1)
    packed = torch.cat([q_only, g_only, w["k_proj"], w["v_proj"], w["idx_qk"]], dim=0).contiguous()
    out = {k: v for k, v in w.items() if k not in ("q_proj", "k_proj", "v_proj", "idx_qk")}
    out["qkv_idx_proj"] = packed
    return out


def qsa_project(x, w, cos, sin, eps: float = EPS):
    """x [N, 2560] -> q [N, Hq, 256], k [N, Hkv, 256], v [N, Hkv, 256], gate [N, Hq, 256] (pre-sigmoid).

    Accepts packed ``qkv_idx_proj``, pre-transposed ``qkv_idx_proj_t``, or separate ``q_proj`` / ``k_proj`` /
    ``v_proj``.
    """
    N = x.shape[0]
    if "qkv_idx_proj" in w or "qkv_idx_proj_t" in w:
        q_half, kv_rows, idx_rows = qkv_idx_splits(w)
        if "qkv_idx_proj_t" in w:
            qkv = torch.matmul(x, w["qkv_idx_proj_t"][:, :-idx_rows])
        else:
            qkv = F.linear(x, w["qkv_idx_proj"][:-idx_rows])
        q = qkv[:, :q_half].view(N, -1, HEAD_DIM)
        gate = qkv[:, q_half : 2 * q_half].view(N, -1, HEAD_DIM)
        k = qkv[:, 2 * q_half : 2 * q_half + kv_rows].view(N, -1, HEAD_DIM)
        v = qkv[:, 2 * q_half + kv_rows :].view(N, -1, HEAD_DIM)
    else:
        qg = F.linear(x, w["q_proj"]).view(N, -1, 2 * HEAD_DIM)
        q, gate = qg[..., :HEAD_DIM], qg[..., HEAD_DIM:]
        k = F.linear(x, w["k_proj"]).view(N, -1, HEAD_DIM)
        v = F.linear(x, w["v_proj"]).view(N, -1, HEAD_DIM)
    q = _rope(_gemma_norm(q, w["q_norm"], eps), cos, sin)
    k = _rope(_gemma_norm(k, w["k_norm"], eps), cos, sin)
    return q, k, v, gate


def indexer_project(x, w, cos, sin, eps: float = EPS):
    """x [N, 2560] -> q_idx [N, 4, 128] (Gemma norm + RoPE), raw_k [N, 128] (no norm)."""
    N = x.shape[0]
    if "qkv_idx_proj_t" in w:
        qk = torch.matmul(x, w["qkv_idx_proj_t"][:, -IDX_PROJ_ROWS:])
    else:
        idx_w = w["qkv_idx_proj"][-IDX_PROJ_ROWS:] if "qkv_idx_proj" in w else w["idx_qk"]
        qk = F.linear(x, idx_w)
    q = qk[:, : IDX_HEADS * IDX_DIM].reshape(N, IDX_HEADS, IDX_DIM)
    raw_k = qk[:, IDX_HEADS * IDX_DIM :]
    q = _rope(_gemma_norm(q, w["idx_q_ln"], eps), cos, sin)
    return q, raw_k


def qsa_and_indexer_project(x, w, cos, sin, eps: float = EPS):
    """Fused ``qsa_project`` + ``indexer_project`` -> ``(q, k, v, gate, q_idx, raw_k)``.

    With ``w["qkv_idx_proj"]`` or pre-transposed ``w["qkv_idx_proj_t"]``: ONE GEMM ``[N, 2560] @ [2560, 4224]``
    (at TP4) instead of 4 separate GEMMs, with contiguous slices for every output. Falls back seamlessly to separate
    ``qsa_project`` + ``indexer_project`` when called with an unpacked weight dict.
    """
    if "qkv_idx_proj" not in w and "qkv_idx_proj_t" not in w:
        q, k, v, gate = qsa_project(x, w, cos, sin, eps)
        q_idx, raw_k = indexer_project(x, w, cos, sin, eps)
        return q, k, v, gate, q_idx, raw_k
    N = x.shape[0]
    q_half, kv_rows, idx_rows = qkv_idx_splits(w)
    if "qkv_idx_proj_t" in w:
        all_out = torch.matmul(x, w["qkv_idx_proj_t"])
    else:
        all_out = F.linear(x, w["qkv_idx_proj"])
    o1 = 2 * q_half
    o2 = o1 + kv_rows
    o3 = o2 + kv_rows
    q = all_out[:, :q_half].view(N, -1, HEAD_DIM)
    gate = all_out[:, q_half:o1].view(N, -1, HEAD_DIM)
    k = all_out[:, o1:o2].view(N, -1, HEAD_DIM)
    v = all_out[:, o2:o3].view(N, -1, HEAD_DIM)
    qk_idx = all_out[:, o3 : o3 + idx_rows]
    q_idx = qk_idx[:, : IDX_HEADS * IDX_DIM].reshape(N, IDX_HEADS, IDX_DIM)
    raw_k = qk_idx[:, IDX_HEADS * IDX_DIM :]
    q = _rope(_gemma_norm(q, w["q_norm"], eps), cos, sin)
    k = _rope(_gemma_norm(k, w["k_norm"], eps), cos, sin)
    q_idx = _rope(_gemma_norm(q_idx, w["idx_q_ln"], eps), cos, sin)
    return q, k, v, gate, q_idx, raw_k


def indexer_compress(raw_groups, first_cos, first_sin, k_ln_w, eps: float = EPS):
    """raw_groups [NG, 4, 128] -> [NG, 128]: mean (fp32) -> bf16 -> Gemma norm -> RoPE at 4j."""
    pooled = raw_groups.float().mean(dim=1).to(raw_groups.dtype)
    normed = _gemma_norm(pooled, k_ln_w, eps)
    return _rope(normed[:, None, :], first_cos, first_sin)[:, 0]


def indexer_scores(q_idx, comp):
    """q_idx [B, Tq, 4, 128], comp [B, NG, 128] -> [B, Tq, NG] fp32 = sum_h relu(q_h.k)/sqrt(128).

    fp32 matmul (bf16/fp8 inputs are exact in bf16 and fp32): cast fp8 through bf16 so XLA takes the exact
    bf16->fp32 TensorE path (j336: direct fp8.float() in XLA flipped 3/2048 control groups while NKI K_S was bitwise).
    """
    B, Tq, Hi, Dk = q_idx.shape
    if comp.dtype == torch.float8_e4m3fn:
        comp = comp.to(torch.bfloat16)
    dots = torch.matmul(q_idx.reshape(B, Tq * Hi, Dk).float(), comp.float().transpose(1, 2))
    return dots.view(B, Tq, Hi, -1).clamp_min(0).sum(dim=2) * (1.0 / math.sqrt(Dk))


def indexer_scores_bf16(q_idx, comp):
    """bf16 matmul variant (fp32 accumulate, bf16 dots): faster, more selection flips."""
    B, Tq, Hi, Dk = q_idx.shape
    c = comp if comp.dtype == q_idx.dtype else comp.to(q_idx.dtype)
    dots = torch.matmul(q_idx.reshape(B, Tq * Hi, Dk), c.transpose(1, 2)).float()
    return dots.view(B, Tq, Hi, -1).clamp_min(0).sum(dim=2) * (1.0 / math.sqrt(Dk))


TOPK_SPLIT = 16384  # neuronx-cc 2.28 fails (ISGV902 internal error) on torch.topk over width 32768


def _topk_torch(x, k):
    """torch.topk over the last dim; for widths > TOPK_SPLIT an exact two-stage top-k (per-chunk top-k,
    then top-k of the candidates), which also avoids the compiler failure at 128k context."""
    NG = x.shape[-1]
    if NG > TOPK_SPLIT and NG % TOPK_SPLIT == 0:
        nc = NG // TOPK_SPLIT
        xc = x.reshape(*x.shape[:-1], nc, TOPK_SPLIT)
        v, i = torch.topk(xc, k, dim=-1, sorted=False)
        i = i + (torch.arange(nc, device=x.device) * TOPK_SPLIT)[:, None]
        _, j = torch.topk(v.flatten(-2), k, dim=-1, sorted=False)
        return torch.gather(i.flatten(-2), -1, j)
    return torch.topk(x, k, dim=-1, sorted=False).indices


def _topk_nki(x, k):
    from vllm_neuron.functional.topk import topk

    shp = x.shape
    _, idx = topk(x.reshape(-1, shp[-1]), k, dim=-1, gather_dim=-1)
    return idx.reshape(*shp[:-1], k)


def _select(scores, positions, topk_fn):
    """scores [B, Tq, NG] fp32, positions [B, Tq] -> groups [B, Tq, 513] int32, valid [B, Tq, 2052] bool."""
    B, Tq, NG = scores.shape
    dev = scores.device
    pos = positions.long()
    visible = (pos + 1) // RATIO  # [B, Tq]
    if NG <= TOPK_GROUPS:
        # Dense regime: every visible group is kept (reference keeps min(visible, 512) = visible).
        sel = torch.arange(TOPK_GROUPS, device=dev).expand(B, Tq, TOPK_GROUPS)
        sel = torch.where(sel < NG, sel, 0)
        gvalid = (torch.arange(TOPK_GROUPS, device=dev)[None, None, :] < visible[..., None]) & (
            torch.arange(TOPK_GROUPS, device=dev)[None, None, :] < NG
        )
    else:
        col = torch.arange(NG, device=dev)
        masked = torch.where(
            col[None, None, :] < visible[..., None],
            scores - col.float()[None, None, :] * _TIE_EPS,
            torch.full_like(scores, _NEG),
        )
        sel = topk_fn(masked, TOPK_GROUPS).long()
        gvalid = sel < visible[..., None]
        sel = torch.where(gvalid, sel, 0)
    open_g = visible  # [B, Tq]
    groups = torch.cat([sel, open_g[..., None]], dim=-1).to(torch.int32)
    tail_n = (pos + 1) % RATIO
    tail_valid = torch.arange(RATIO, device=dev)[None, None, :] < tail_n[..., None]
    valid = torch.cat([gvalid[..., None].expand(B, Tq, TOPK_GROUPS, RATIO).reshape(B, Tq, -1), tail_valid], -1)
    return groups, valid


def indexer_select(scores, positions):
    return _select(scores, positions, _topk_torch)


def indexer_select_nki(scores, positions):
    """vllm_neuron.functional.topk (rotational NKI top-k kernel; falls back to torch.topk off-envelope)."""
    return _select(scores, positions, _topk_nki)


def selection_to_token_indices(groups, valid):
    """CPU helper: -> list of per-row sorted token-index tensors (reference format comparison)."""
    toks = (groups.long()[..., :, None] * RATIO + torch.arange(RATIO)).reshape(*groups.shape[:-1], -1)
    out = []
    flat_t, flat_v = toks.reshape(-1, toks.shape[-1]).cpu(), valid.reshape(-1, valid.shape[-1]).cpu()
    for t, v in zip(flat_t, flat_v):
        out.append(torch.sort(t[v]).values)
    return out


# ----------------------------------------------------------------------------- paged cache
def ring_width(mtp_k: int = 0) -> int:
    """Raw-key ring entries per block. A step writes positions [s, s + L) (L = mtp_k + 1 verify rows; the MTP
    layer's catch-up and draft steps reach s + 2 mtp_k - 1) and the next step reads the open group below its start
    s' >= s + 1, i.e. positions >= s' - 3: entries p % R of those never collide while R >= 2 mtp_k + 2."""
    return next(r for r in (RATIO, 2 * RATIO, 4 * RATIO, BLOCK_SIZE) if r >= 2 * mtp_k + 2 or r == BLOCK_SIZE)


def new_cache(num_blocks: int, kv_heads: int, device=None, dtype=torch.bfloat16, ring: int = RATIO,
              comp_dtype=None) -> dict:
    """ring: raw-key ring entries per block (`ring_width`). `dtype` sets k/v pool dtype (bf16 or float8_e4m3fn);
    `comp_dtype` independently sets the compressed indexer key pool dtype (defaults to `dtype`); `raw` always stays
    bf16 because open-group compression averages 4 raw keys in full precision."""
    cdt = dtype if comp_dtype is None else comp_dtype
    return {
        "k": torch.zeros(num_blocks, BLOCK_SIZE, kv_heads, HEAD_DIM, dtype=dtype, device=device),
        "v": torch.zeros(num_blocks, BLOCK_SIZE, kv_heads, HEAD_DIM, dtype=dtype, device=device),
        "raw": torch.zeros(num_blocks, ring, IDX_DIM, dtype=torch.bfloat16, device=device),
        "comp": torch.zeros(num_blocks, BLOCK_SIZE // RATIO, IDX_DIM, dtype=cdt, device=device),
    }


def token_slots(block_table, positions, valid=None, width: int = BLOCK_SIZE):
    """block_table [B, MAXB], positions [B, Tq] -> flat token slots [B, Tq] (NULL block where invalid).
    width R: slots of the raw-key ring (block * R + p % R)."""
    maxb = block_table.shape[-1]
    pos = positions.long().clamp_min(0)
    blk = torch.gather(block_table.long(), 1, (pos // BLOCK_SIZE).clamp_max(maxb - 1))
    slots = blk * width + pos % width
    if valid is not None:
        slots = torch.where(valid, slots, pos % width)  # NULL block 0
    return slots


def group_slots(block_table, groups, valid=None):
    """Compressed-group ids [B, ...] -> flat slots into comp pool / group-view of token pools."""
    gpb = BLOCK_SIZE // RATIO
    maxb = block_table.shape[-1]
    g = groups.long().clamp_min(0)
    shp = g.shape
    g2 = g.reshape(shp[0], -1)
    blk = torch.gather(block_table.long(), 1, (g2 // gpb).clamp_max(maxb - 1))
    slots = (blk * gpb + g2 % gpb).reshape(shp)
    if valid is not None:
        slots = torch.where(valid, slots, g % gpb)
    return slots


def cache_write(pool, slots, values, scale: float = 1.0):
    """pool [NBLK, BS', *rest] (in place), slots [N] flat, values [N, *rest].

    Written as a 2-index index_put_ on the pool itself. The former `pool.view(-1, ...).index_copy_` (same
    semantics) made neuronx-cc copy the WHOLE aliased pool every call: the decode front region grew linearly
    with pool size (0.35 ms at 129 blocks, 1.13 ms at 16384 blocks, ~850 GB/s; logs/engine/probe_qsa_pool.log);
    this form is flat in pool size (engine step 3, 2026-10-25)."""
    s = slots.reshape(-1).long()
    bs = pool.shape[1]
    pool[s // bs, s % bs] = to_pool_dtype(values.reshape(-1, *pool.shape[2:]), pool.dtype, scale)
    return pool


def gather_context(pool, block_table):
    """pool [NBLK, BS', *rest], block_table [B, MAXB] -> [B, MAXB*BS', *rest] (block-granular gather)."""
    B, maxb = block_table.shape
    g = pool[block_table.reshape(-1).long()]
    return g.reshape(B, maxb * pool.shape[1], *pool.shape[2:])


def gather_selected(pool, block_table, groups):
    """Token pool [NBLK, BS, *rest] -> [B, Tq, 513*4, *rest] for the selected groups."""
    gview = pool.view(-1, RATIO, *pool.shape[2:])  # [NBLK*BS/4, 4, *rest]
    slots = group_slots(block_table, groups)  # [B, Tq, 513]
    B, Tq, G = slots.shape
    out = gview[slots.reshape(-1)]
    return out.reshape(B, Tq, G * RATIO, *pool.shape[2:])


def ring_raw(ring, tok_slots, tok, raw_k, positions, own_slots):
    """Raw keys of tokens tok [B, N] (ring slots tok_slots [B, N]) -> [B, N, 128]: a token of this step (raw_k
    [B * Tq, 128] at positions [B, Tq], ring slots own_slots [B, Tq]) from raw_k, any other from the ring (an
    earlier step's key). Chunk rows (Tq > 1) hold start + arange(Tq); decode rows (Tq == 1) are matched by
    (ring slot, position), so the L verify rows of one MTP request see each other's keys."""
    B, Tq = positions.shape
    if Tq == 1:
        hit = (tok_slots.reshape(-1, 1) == own_slots.reshape(1, B)) & (tok.reshape(-1, 1) == positions.reshape(1, B))
        new = hit.to(raw_k.dtype) @ raw_k.reshape(B, IDX_DIM)  # one-hot rows: exact
        is_new = hit.any(dim=-1, keepdim=True)
    else:
        start = positions[:, :1].long()
        i = (tok - start).clamp(0, Tq - 1) + torch.arange(B, device=tok.device)[:, None] * Tq
        new = raw_k.reshape(B * Tq, IDX_DIM)[i.reshape(-1)]
        is_new = (tok >= start).reshape(-1, 1)
    if RING_GATHER == "2idx":  # `configure_ring_gather`
        s = tok_slots.reshape(-1).long()
        rs = ring.shape[1]
        old = ring[s // rs, s % rs]
    else:
        old = ring.view(-1, IDX_DIM)[tok_slots.reshape(-1)]
    return torch.where(is_new, new, old).view(B, tok.shape[1], IDX_DIM)


def ring_keep(positions, seq_end):
    """This step's tokens the ring keeps: written (< seq_end) and in the open group at seq_end (one writer per ring
    entry: a scatter with duplicate indices has no defined winner on the device)."""
    pos = positions.long()
    end = seq_end.long().view(-1, 1)
    return (pos < end) & (pos >= end // RATIO * RATIO)


def indexer_compress_write(cache, w, rope_tab, block_table, positions, raw_k, g_first, n_groups, seq_end):
    """Store this step's raw indexer keys and the compressed keys of the groups it completes.

    block_table [B, MAXB]; positions [B, Tq] (a chunk: start + arange(Tq); decode: Tq = 1) and raw_k
    [B * Tq, 128]: this step's tokens; groups [g_first, g_first + n_groups) of each row; seq_end [B] (exclusive
    end of written tokens). A group is written iff this step completes it (start <= 4g+3 < seq_end), else to the
    NULL block. Its keys of earlier steps come from the raw-key ring (cache["raw"], `ring_raw`), read before the
    ring receives this step's tokens of the open group at seq_end.
    """
    dev = block_table.device
    B = positions.shape[0]
    R = cache["raw"].shape[1]
    g = g_first.long()[:, None] + torch.arange(n_groups, device=dev)[None, :]  # [B, NGn]
    tok = (g[..., None] * RATIO + torch.arange(RATIO, device=dev)).reshape(B, -1)  # [B, NGn * 4]
    own = token_slots(block_table, positions, width=R)
    groups_raw = ring_raw(cache["raw"], token_slots(block_table, tok, width=R), tok, raw_k, positions, own)
    maxpos = rope_tab.shape[0] - 1
    cos4, sin4 = rope_lookup(rope_tab, (g * RATIO).clamp_max(maxpos))
    comp = indexer_compress(groups_raw.view(B * n_groups, RATIO, IDX_DIM), cos4, sin4, w["idx_k_ln"])
    last = g * RATIO + RATIO - 1
    gvalid = (last < seq_end.long()[:, None]) & (last >= positions[:, :1].long())
    cslots = group_slots(block_table, g, gvalid)
    cache_write(cache["comp"], cslots, comp)
    wslots = torch.where(ring_keep(positions, seq_end), own, positions.long().clamp_min(0) % R)  # else NULL block
    cache_write(cache["raw"], wslots, raw_k.reshape(-1, IDX_DIM))
    return comp


# ----------------------------------------------------------------------------- attention impls
def _row_chunk(rows: int, per_row_bytes: int, budget: int = 1 << 30) -> int:
    c = max(1, min(rows, budget // max(per_row_bytes, 1)))
    # largest divisor-friendly chunk (rows are padded buckets; prefer powers of two)
    p = 1
    while p * 2 <= c:
        p *= 2
    return p


def _dense_mask(positions, groups, valid, C):
    """[B, Tq, C] bool selection mask over the gathered context (token s attended?)."""
    dev = positions.device
    B, Tq = positions.shape
    NG = C // RATIO
    s = torch.arange(C, device=dev)
    pos = positions.long()[..., None]
    if NG <= TOPK_GROUPS:
        return s[None, None, :] <= pos
    sel = groups[..., :TOPK_GROUPS].long()
    gval = valid[..., : TOPK_GROUPS * RATIO : RATIO]
    idx = torch.where(gval, sel, NG)
    blocksel = _group_select_mask(idx, NG)
    tail_start = (pos + 1) // RATIO * RATIO
    tok = blocksel.repeat_interleave(RATIO, dim=-1)
    return tok | ((s[None, None, :] >= tail_start) & (s[None, None, :] <= pos))


def _sdpa_rows(q, K, V, mask, k_scale: float = 1.0, v_scale: float = 1.0):
    """q [N, Hkv, rep, D]; K, V [N, S, Hkv, D] (or [1, S, Hkv, D] shared); mask [N, S] -> [N, Hkv*rep, D].

    fp32 logits/softmax, bf16 P @ V (V upcast from FP8 to q.dtype when needed).
    """
    N, Hkv, rep, D = q.shape
    Kt = K.permute(0, 2, 3, 1).float()  # [N|1, Hkv, D, S]
    logits = torch.matmul(q.float(), Kt) * (k_scale / math.sqrt(D))  # [N, Hkv, rep, S]
    logits = logits.masked_fill(~mask[:, None, None, :], _NEG)
    p = torch.softmax(logits, dim=-1).to(q.dtype)
    V_ = V if V.dtype == q.dtype else V.to(q.dtype)
    out = torch.matmul(p, V_.permute(0, 2, 1, 3))  # [N, Hkv, rep, D]
    if v_scale != 1.0:
        out = (out.float() * v_scale).to(q.dtype)
    return out.reshape(N, Hkv * rep, D)


def attn_torch_dense(q, cache, block_table, positions, groups, valid):
    """Masked dense attention over the whole gathered context (O(context)).

    q [B, Tq, Hq, D]; returns [B, Tq, Hq, D]. Prefill: B == 1, query rows chunked to bound the logits.
    """
    B, Tq, Hq, D = q.shape
    K = gather_context(cache["k"], block_table)  # [B, C, Hkv, D]
    V = gather_context(cache["v"], block_table)
    ks = KV_K_SCALE if K.dtype == FP8 else 1.0
    vs = KV_V_SCALE if V.dtype == FP8 else 1.0
    C, Hkv = K.shape[1], K.shape[2]
    mask = _dense_mask(positions, groups, valid, C)
    qq = q.view(B, Tq, Hkv, Hq // Hkv, D)
    if Tq == 1:
        return _sdpa_rows(qq[:, 0], K, V, mask[:, 0], ks, vs).view(B, 1, Hq, D)
    assert B == 1
    V_ = V if V.dtype == q.dtype else V.to(q.dtype)
    ch = min(Tq, DENSE_ROW_CHUNK)
    outs = []
    for i in range(0, Tq, ch):
        j = min(Tq, i + ch)
        # treat the chunk's rows as N with a shared (broadcast) K/V
        qr = qq[0, i:j].permute(1, 2, 0, 3).reshape(1, Hkv, (Hq // Hkv) * (j - i), D)
        Kt = K.permute(0, 2, 3, 1).float()
        logits = torch.matmul(qr.float(), Kt) * (ks / math.sqrt(D))  # [1, Hkv, rep*rows, C]
        logits = logits.view(1, Hkv, Hq // Hkv, j - i, C).masked_fill(~mask[0, i:j][None, None, None], _NEG)
        p = torch.softmax(logits, dim=-1).to(q.dtype).view(1, Hkv, -1, C)
        o = torch.matmul(p, V_.permute(0, 2, 1, 3)).view(Hkv, Hq // Hkv, j - i, D)
        if vs != 1.0:
            o = (o.float() * vs).to(q.dtype)
        outs.append(o.permute(2, 0, 1, 3).reshape(j - i, Hq, D))
    return torch.cat(outs, 0)[None]


def attn_torch_sparse(q, cache, block_table, positions, groups, valid):
    """Gather only the selected 512 groups + the open group per query row, then attend (O(budget)).

    In the dense regime (context bucket <= 512 groups) the selection is the whole causal context, so this
    is the dense path.
    """
    B, Tq, Hq, D = q.shape
    C = block_table.shape[1] * BLOCK_SIZE
    if C // RATIO <= TOPK_GROUPS:
        return attn_torch_dense(q, cache, block_table, positions, groups, valid)
    Hkv = cache["k"].shape[2]
    ks = KV_K_SCALE if cache["k"].dtype == FP8 else 1.0
    vs = KV_V_SCALE if cache["v"].dtype == FP8 else 1.0
    rep = Hq // Hkv
    ch = _row_chunk(Tq, SEL_WIDTH * Hkv * D * 2 * 2 + Hq * SEL_WIDTH * 4 * 3)
    outs = []
    for i in range(0, Tq, ch):
        j = min(Tq, i + ch)
        Kg = gather_selected(cache["k"], block_table, groups[:, i:j])  # [B, r, W, Hkv, D]
        Vg = gather_selected(cache["v"], block_table, groups[:, i:j])
        n = B * (j - i)
        o = _sdpa_rows(
            q[:, i:j].reshape(n, Hkv, rep, D),
            Kg.reshape(n, SEL_WIDTH, Hkv, D),
            Vg.reshape(n, SEL_WIDTH, Hkv, D),
            valid[:, i:j].reshape(n, SEL_WIDTH),
            ks, vs,
        )
        outs.append(o.view(B, j - i, Hq, D))
    return outs[0] if len(outs) == 1 else torch.cat(outs, 1)


# ---- NKI kernels -------------------------------------------------------------------------------
TKG_PAD = 256  # attention_tkg: s_prior per LNC program must be a multiple of 128

try:  # device image only (the CPU env has no nki)
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from nkilib.core.attention.attention_cte import attention_cte as _attention_cte
    from nkilib.core.attention.attention_tkg import attention_tkg as _attention_tkg
    from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
    from nkilib.core.utils.allocator import create_auto_alloc_manager

    def _qsa_attention_tkg(q_sb_in, k_act_in, v_act, k_prior, v_prior, mask):
        """attention_tkg for flat (gathered) KV, d_head 256 (2 d-tiles).

        q_sb_in [128, nd*Bf*H] (d-tile outermost), k_act_in [128, nd*Bf], v_act [Bf, 1, 1, d],
        k_prior/v_prior [Bf, 1, S, d], mask [S, Bf, H, 1] uint8 -> out [Bf, H, d, 1]. The kernel
        overwrites the LAST prior slot with the active token.
        """
        Bf = v_act.shape[0]
        d = v_act.shape[3]
        S = k_prior.shape[2]
        nd = d // 128
        H = q_sb_in.shape[1] // (nd * Bf)
        out = nl.ndarray((Bf, H, d, 1), dtype=q_sb_in.dtype, buffer=nl.shared_hbm)
        sbm = create_auto_alloc_manager()
        sbm.open_scope(name="qsa_tkg")
        q_sb = sbm.alloc_stack(q_sb_in.shape, dtype=q_sb_in.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb, src=q_sb_in)
        k_sb = sbm.alloc_stack(k_act_in.shape, dtype=k_act_in.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=k_sb, src=k_act_in)
        cfg = AttnTKGConfig(
            bs=Bf, q_head=H, s_active=1, curr_sprior=S, full_sprior=S, d_head=d, block_len=0,
            tp_k_prior=True, strided_mm1=False, use_pos_id=False, fuse_rope=False, qk_in_sb=True,
            k_out_in_sb=False, out_in_sb=False,
        )
        _attention_tkg(
            q=q_sb, k_active=k_sb, v_active=v_act, k_prior=k_prior, v_prior=v_prior, mask=mask,
            out=out, cfg=cfg, sbm=sbm,
        )
        sbm.close_scope()
        return out

    _JIT_TKG = nki.jit()(_qsa_attention_tkg)
    _JIT_CTE = nki.jit()(_attention_cte)
    HAVE_NKI = True
except ImportError:  # pragma: no cover
    HAVE_NKI = False


def _tkg_gathered_attention(q, k, v, valid):
    """q [Bf, H, D] (unscaled), k/v [Bf, S, D] gathered context, valid [Bf, S] -> [Bf, H, D].

    S must be a multiple of 256. The last slot is fed as the kernel's active token (masked by valid).
    """
    Bf, H, D = q.shape
    S = k.shape[1]
    nd = D // 128
    qs = (q * (1.0 / math.sqrt(D))).to(q.dtype)
    q_sb = qs.reshape(Bf * H, nd, 128).permute(2, 1, 0).reshape(128, nd * Bf * H).contiguous()
    k_act = k[:, S - 1].reshape(Bf, nd, 128).permute(2, 1, 0).reshape(128, nd * Bf).contiguous()
    v_act = v[:, S - 1].reshape(Bf, 1, 1, D).contiguous()
    mask = valid.t()[:, :, None, None].expand(S, Bf, H, 1).to(torch.uint8).contiguous()
    out = wrap_nki(_JIT_TKG)[2](
        q_sb_in=q_sb, k_act_in=k_act, v_act=v_act,
        k_prior=k.reshape(Bf, 1, S, D).contiguous(), v_prior=v.reshape(Bf, 1, S, D).contiguous(), mask=mask,
    )
    return out.reshape(Bf, H, D)


def _cte_prefix_attention(q, k, v, k_prior, v_prior, prior_used_len):
    """nkilib attention_cte (direct; the vllm wrapper caps head dim at 128, the kernel allows 512).

    q [Hq, T, D], k/v [Hkv, T, D] (active chunk), k_prior/v_prior [Hkv, P, D], prior_used_len [1] int32.
    Causal within the chunk, full prior up to prior_used_len. Returns [Hq, T, D].
    """
    D = q.shape[-1]
    qs = (q * (1.0 / math.sqrt(D))).to(q.dtype)  # 1/16: exact in bf16
    return wrap_nki(_JIT_CTE)[2](
        q=qs, k=k, v=v, scale=1.0, causal_mask=True, k_prior=k_prior, v_prior=v_prior,
        prior_used_len=prior_used_len, tp_q=True, tp_k=True, tp_out=False, cache_softmax=False,
        softmax_dtype=torch.float32,
    )


def _pad_slots(x, S_to, dim):
    S = x.shape[dim]
    if S == S_to:
        return x
    pad = [0, 0] * (x.dim() - dim - 1) + [0, S_to - S]
    return F.pad(x, pad)


def attn_nki(q, cache, block_table, positions, groups, valid, k_new=None, v_new=None):
    """NKI attention.

    - prefill, dense regime (context bucket <= 512 groups): attention_cte with prefix caching
      (prior = gathered context, prior_used_len = chunk start; active = this chunk's k/v).
    - decode (any regime) and prefill sparse regime: attention_tkg per query row over the gathered
      token set (dense regime: the whole context bucket; sparse regime: the 2052-slot selection padded to
      2304), GQA folded as batch = rows x Hkv, q_head = 12 per KV head.
    """
    B, Tq, Hq, D = q.shape
    Hkv = cache["k"].shape[2]
    ks = KV_K_SCALE if cache["k"].dtype == FP8 else 1.0
    vs = KV_V_SCALE if cache["v"].dtype == FP8 else 1.0
    rep = Hq // Hkv
    C = block_table.shape[1] * BLOCK_SIZE
    dense = C // RATIO <= TOPK_GROUPS
    if dense and Tq > 1:
        assert B == 1 and k_new is not None
        K = gather_context(cache["k"], block_table)[0].transpose(0, 1).contiguous()  # [Hkv, C, D]
        V = gather_context(cache["v"], block_table)[0].transpose(0, 1).contiguous()
        if K.dtype != q.dtype:
            K = K.to(q.dtype) if ks == 1.0 else (K.float() * ks).to(q.dtype)
        if V.dtype != q.dtype:
            V = V.to(q.dtype) if vs == 1.0 else (V.float() * vs).to(q.dtype)
        used = positions[0, :1].to(torch.int32)
        o = _cte_prefix_attention(
            q[0].transpose(0, 1).contiguous(), k_new.transpose(0, 1).contiguous(),
            v_new.transpose(0, 1).contiguous(), K, V, used,
        )
        return o.transpose(0, 1)[None]
    q_eff = q if ks == 1.0 else (q.float() * ks).to(q.dtype)
    if dense:
        K = gather_context(cache["k"], block_table)  # [B, C, Hkv, D]
        V = gather_context(cache["v"], block_table)
        if K.dtype != q.dtype:
            K = K.to(q.dtype)
        if V.dtype != q.dtype:
            V = V.to(q.dtype)
        S = -(-C // TKG_PAD) * TKG_PAD
        m = _dense_mask(positions, groups, valid, C)[:, 0]  # [B, C]
        Kf = _pad_slots(K.permute(0, 2, 1, 3), S, 2).reshape(B * Hkv, S, D)
        Vf = _pad_slots(V.permute(0, 2, 1, 3), S, 2).reshape(B * Hkv, S, D)
        mf = _pad_slots(m, S, 1)[:, None, :].expand(B, Hkv, S).reshape(B * Hkv, S)
        o = _tkg_gathered_attention(q_eff[:, 0].reshape(B * Hkv, rep, D), Kf, Vf, mf)
        if vs != 1.0:
            o = (o.float() * vs).to(q.dtype)
        return o.reshape(B, 1, Hq, D)
    S = -(-SEL_WIDTH // TKG_PAD) * TKG_PAD  # 2304
    ch = _row_chunk(Tq, S * Hkv * D * 2 * 4)
    outs = []
    for i in range(0, Tq, ch):
        j = min(Tq, i + ch)
        n = B * (j - i)
        Kg = gather_selected(cache["k"], block_table, groups[:, i:j]).reshape(n, SEL_WIDTH, Hkv, D)
        Vg = gather_selected(cache["v"], block_table, groups[:, i:j]).reshape(n, SEL_WIDTH, Hkv, D)
        if Kg.dtype != q.dtype:
            Kg = Kg.to(q.dtype)
        if Vg.dtype != q.dtype:
            Vg = Vg.to(q.dtype)
        Kf = _pad_slots(Kg.permute(0, 2, 1, 3), S, 2).reshape(n * Hkv, S, D)
        Vf = _pad_slots(Vg.permute(0, 2, 1, 3), S, 2).reshape(n * Hkv, S, D)
        mf = _pad_slots(valid[:, i:j].reshape(n, SEL_WIDTH), S, 1)[:, None, :].expand(n, Hkv, S)
        o = _tkg_gathered_attention(q_eff[:, i:j].reshape(n * Hkv, rep, D), Kf, Vf, mf.reshape(n * Hkv, S))
        if vs != 1.0:
            o = (o.float() * vs).to(q.dtype)
        outs.append(o.reshape(B, j - i, Hq, D))
    return outs[0] if len(outs) == 1 else torch.cat(outs, 1)


ATTN_IMPLS = {"torch_dense": attn_torch_dense, "torch_sparse": attn_torch_sparse, "nki": attn_nki}


def qsa_sparse_attention(q, cache, block_table, positions, groups, valid, impl="torch_sparse", **kw):
    fn = ATTN_IMPLS[impl]
    if impl == "nki":
        return fn(q, cache, block_table, positions, groups, valid, **kw)
    return fn(q, cache, block_table, positions, groups, valid)


def qsa_output(attn, gate, o_w):
    """o_proj(attn * sigmoid(gate)); attn/gate [N, Hq, D] -> [N, 2560] (per-rank partial sum at tp>1)."""
    y = (attn.float() * torch.sigmoid(gate.float())).to(attn.dtype)
    return F.linear(y.flatten(-2), o_w)


# ----------------------------------------------------------------------------- whole mixer
def qsa_prefill(x, w, cache, rope_tab, positions, seq_end, block_table, attn_impl="torch_sparse",
                select_impl="nki", scores_impl="torch", debug=False):
    """One request chunk. x [T, 2560]; positions [T] = start + arange(T) (padding rows continue);
    seq_end [1] = start + n_real; block_table [MAXB] (context bucket C = MAXB*32 >= start + T).
    Updates the cache in place; returns y [T, 2560] (row-parallel partial at tp>1)."""
    T = x.shape[0]
    pos = positions.view(1, T)
    bt = block_table.view(1, -1)
    cos, sin = rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = qsa_and_indexer_project(x, w, cos, sin)
    tvalid = pos < seq_end.view(1, 1)
    slots = token_slots(bt, pos, tvalid)
    cache_write(cache["k"], slots, k, KV_K_SCALE)
    cache_write(cache["v"], slots, v, KV_V_SCALE)
    indexer_compress_write(cache, w, rope_tab, bt, pos, raw_k, pos[:, 0] // RATIO, T // RATIO + 1, seq_end.view(1))
    comp_ctx = gather_context(cache["comp"], bt)  # [1, C/4, 128]
    scores = SCORES_IMPLS[scores_impl](q_idx[None], comp_ctx)
    groups, valid = SELECT_IMPLS[select_impl](scores, pos)
    kw = {"k_new": k, "v_new": v} if attn_impl == "nki" else {}
    attn = qsa_sparse_attention(q[None], cache, bt, pos, groups, valid, attn_impl, **kw)[0]
    y = qsa_output(attn, gate, w["o_proj"] if "o_proj" in w else w["o_proj_t"].t())
    if debug:
        return _debug(y, q, k, v, gate, q_idx, raw_k, comp_ctx, scores, groups, valid, attn)
    return y


def qsa_decode(x, w, cache, rope_tab, positions, block_tables, attn_impl="torch_sparse",
               select_impl="nki", scores_impl="torch", debug=False):
    """B requests, one token each. x [B, 2560]; positions [B]; block_tables [B, MAXB].
    Padding rows: block table all NULL, position 0. Returns y [B, 2560]."""
    B = x.shape[0]
    pos = positions.view(B, 1)
    cos, sin = rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = qsa_and_indexer_project(x, w, cos, sin)
    slots = token_slots(block_tables, pos)
    cache_write(cache["k"], slots, k, KV_K_SCALE)
    cache_write(cache["v"], slots, v, KV_V_SCALE)
    g_first = ((positions.long() + 1) // RATIO - 1).clamp_min(0)
    indexer_compress_write(cache, w, rope_tab, block_tables, pos, raw_k, g_first, 1, positions.long() + 1)
    comp_ctx = gather_context(cache["comp"], block_tables)  # [B, C/4, 128]
    scores = SCORES_IMPLS[scores_impl](q_idx[:, None], comp_ctx)
    groups, valid = SELECT_IMPLS[select_impl](scores, pos)
    attn = qsa_sparse_attention(q[:, None], cache, block_tables, pos, groups, valid, attn_impl)[:, 0]
    y = qsa_output(attn, gate, w["o_proj"] if "o_proj" in w else w["o_proj_t"].t())
    if debug:
        return _debug(y, q, k, v, gate, q_idx, raw_k, comp_ctx, scores, groups, valid, attn)
    return y


# ---- two-region form ---------------------------------------------------------------------------
# Measured (qsa.md): gathers whose index tensor or source pool is produced inside the same NEFF (in-graph
# top-k indices, a pool written earlier in the graph) run 2.5-4x slower than the same gathers on graph
# inputs. Splitting the mixer into front (project, cache write, compress, scores, select) and back
# (attention, output) regions costs one launch (~0.07 ms) and removes that penalty for long contexts.
def qsa_prefill_front(x, w, cache, rope_tab, positions, seq_end, block_table, select_impl="nki",
                      scores_impl="torch"):
    """-> q [T, Hq, D], gate, k_new, v_new [T, Hkv, D], groups [1, T, 513], valid [1, T, 2052]."""
    T = x.shape[0]
    pos = positions.view(1, T)
    bt = block_table.view(1, -1)
    cos, sin = rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = qsa_and_indexer_project(x, w, cos, sin)
    slots = token_slots(bt, pos, pos < seq_end.view(1, 1))
    cache_write(cache["k"], slots, k, KV_K_SCALE)
    cache_write(cache["v"], slots, v, KV_V_SCALE)
    indexer_compress_write(cache, w, rope_tab, bt, pos, raw_k, pos[:, 0] // RATIO, T // RATIO + 1, seq_end.view(1))
    scores = SCORES_IMPLS[scores_impl](q_idx[None], gather_context(cache["comp"], bt))
    groups, valid = SELECT_IMPLS[select_impl](scores, pos)
    return q, gate, k, v, groups, valid


def qsa_prefill_back(q, gate, k_new, v_new, groups, valid, cache, positions, block_table, o_w,
                     attn_impl="torch_sparse"):
    T = q.shape[0]
    kw = {"k_new": k_new, "v_new": v_new} if attn_impl == "nki" else {}
    attn = qsa_sparse_attention(q[None], cache, block_table.view(1, -1), positions.view(1, T), groups, valid,
                                attn_impl, **kw)[0]
    return qsa_output(attn, gate, o_w)


def qsa_decode_front(x, w, cache, rope_tab, positions, block_tables, select_impl="nki", scores_impl="torch"):
    B = x.shape[0]
    pos = positions.view(B, 1)
    cos, sin = rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = qsa_and_indexer_project(x, w, cos, sin)
    slots = token_slots(block_tables, pos)
    cache_write(cache["k"], slots, k, KV_K_SCALE)
    cache_write(cache["v"], slots, v, KV_V_SCALE)
    g_first = ((positions.long() + 1) // RATIO - 1).clamp_min(0)
    indexer_compress_write(cache, w, rope_tab, block_tables, pos, raw_k, g_first, 1, positions.long() + 1)
    scores = SCORES_IMPLS[scores_impl](q_idx[:, None], gather_context(cache["comp"], block_tables))
    groups, valid = SELECT_IMPLS[select_impl](scores, pos)
    return q, gate, groups, valid


def qsa_decode_back(q, gate, groups, valid, cache, positions, block_tables, o_w, attn_impl="torch_sparse"):
    B = q.shape[0]
    attn = qsa_sparse_attention(q[:, None], cache, block_tables, positions.view(B, 1), groups, valid, attn_impl)
    return qsa_output(attn[:, 0], gate, o_w)


class QSAMixer2:
    """Two compiled regions per phase (front, back). Call like qsa_prefill / qsa_decode."""

    def __init__(self, phase: str, attn_impl: str = "torch_sparse", select_impl: str = "nki", compile_fn=None):
        import functools

        cf = compile_fn or (lambda f: f)
        self.phase = phase
        if phase == "prefill":
            self.front = cf(functools.partial(qsa_prefill_front, select_impl=select_impl))
            self.back = cf(functools.partial(qsa_prefill_back, attn_impl=attn_impl))
        else:
            self.front = cf(functools.partial(qsa_decode_front, select_impl=select_impl))
            self.back = cf(functools.partial(qsa_decode_back, attn_impl=attn_impl))

    def __call__(self, x, w, cache, rope_tab, positions, *rest):
        if self.phase == "prefill":
            seq_end, bt = rest
            q, gate, k, v, groups, valid = self.front(x, w, cache, rope_tab, positions, seq_end, bt)
            o_w = w["o_proj"] if "o_proj" in w else w["o_proj_t"].t()
            return self.back(q, gate, k, v, groups, valid, cache, positions, bt, o_w)
        (bt,) = rest
        q, gate, groups, valid = self.front(x, w, cache, rope_tab, positions, bt)
        o_w = w["o_proj"] if "o_proj" in w else w["o_proj_t"].t()
        return self.back(q, gate, groups, valid, cache, positions, bt, o_w)


def _debug(y, q, k, v, gate, q_idx, raw_k, comp_ctx, scores, groups, valid, attn):
    return {"y": y, "q": q, "k": k, "v": v, "gate": gate, "q_idx": q_idx, "raw_k": raw_k, "comp_ctx": comp_ctx,
            "scores": scores, "groups": groups, "valid": valid, "attn": attn}


SCORES_IMPLS = {"torch": indexer_scores, "torch_bf16": indexer_scores_bf16}
SELECT_IMPLS = {"torch": indexer_select, "nki": indexer_select_nki}

IMPLS: dict[str, dict] = {
    "qsa_project": {"torch": qsa_project},
    "indexer_project": {"torch": indexer_project},
    "indexer_compress": {"torch": indexer_compress},
    "indexer_scores": SCORES_IMPLS,
    "indexer_select": SELECT_IMPLS,
    "qsa_sparse_attention": ATTN_IMPLS,
    "qsa_output": {"torch": qsa_output},
    "cache_write": {"torch": cache_write},
    "qsa_prefill": {k: (lambda *a, _i=k, **kw: qsa_prefill(*a, attn_impl=_i, **kw)) for k in ATTN_IMPLS},
    "qsa_decode": {k: (lambda *a, _i=k, **kw: qsa_decode(*a, attn_impl=_i, **kw)) for k in ATTN_IMPLS},
}


# ----------------------------------------------------------------------------- TP sharding
def qsa_rank_layout(rank: int, size: int, pad_heads: bool = False) -> dict:
    """Q heads and KV heads held by `rank` (global ids)."""
    nh = NUM_HEADS
    if NUM_HEADS % size:
        if not pad_heads:
            raise ValueError(f"24 Q heads do not divide tp={size}; use attention-DP or pad_heads=True")
        per = -(-NUM_HEADS // size)
        nh = per * size
    per = nh // size
    q_heads = [h for h in range(rank * per, (rank + 1) * per)]
    real = [h for h in q_heads if h < NUM_HEADS]
    group = NUM_HEADS // NUM_KV_HEADS
    kv = sorted({h // group for h in real}) or [min((rank * per) // group, NUM_KV_HEADS - 1)]
    return {"q_heads": q_heads, "real_q_heads": real, "kv_heads": kv}


def shard_qsa_weights(weights: dict, rank: int, size: int, pad_heads: bool = False) -> dict:
    """Split the attention heads; replicate the indexer and norms.

    - q_proj [24*512, 2560]: rows of the rank's Q heads (each head = [q | gate], 512 rows).
    - k_proj, v_proj [2*256, 2560]: rows of the KV head(s) used by the rank's Q heads (replicated for tp>2).
    - o_proj [2560, 24*256]: columns of the rank's Q heads -> output is a partial sum; the caller
      all-reduces (sum) over the tp group.
    - q_norm, k_norm, idx_qk, idx_q_ln, idx_k_ln: replicated.
    With pad_heads (tp=16): 32 heads, 2 per rank; padded heads have zero q_proj rows / o_proj columns.
    The rank's padded heads still need a valid KV head (the last group's) to keep GQA shapes uniform.
    """
    lay = qsa_rank_layout(rank, size, pad_heads)
    H = HEAD_DIM
    qw = weights["q_proj"].view(NUM_HEADS, 2 * H, -1)
    ow = weights["o_proj"].view(weights["o_proj"].shape[0], NUM_HEADS, H)
    q_rows, o_cols = [], []
    for h in lay["q_heads"]:
        if h < NUM_HEADS:
            q_rows.append(qw[h])
            o_cols.append(ow[:, h])
        else:
            q_rows.append(torch.zeros_like(qw[0]))
            o_cols.append(torch.zeros_like(ow[:, 0]))
    kw = weights["k_proj"].view(NUM_KV_HEADS, H, -1)
    vw = weights["v_proj"].view(NUM_KV_HEADS, H, -1)
    kvs = lay["kv_heads"]
    out = {
        "q_proj": torch.cat(q_rows, 0).contiguous(),
        "k_proj": torch.cat([kw[i] for i in kvs], 0).contiguous(),
        "v_proj": torch.cat([vw[i] for i in kvs], 0).contiguous(),
        "o_proj": torch.stack(o_cols, 1).reshape(ow.shape[0], -1).contiguous(),
    }
    for n in ("q_norm", "k_norm", "idx_qk", "idx_q_ln", "idx_k_ln"):
        out[n] = weights[n]
    return out


# ----------------------------------------------------------------------------- prefill attention policy
def prefill_attn_auto(context_tokens: int) -> str:
    """Prefill attention impl for a context bucket of `context_tokens` (the engine's qsa_prefill_attn="auto").

    nki (attention_cte) in the dense regime (C <= 2048); torch_dense (masked dense, reads the context once) for
    2048 < C <= 8192; torch_sparse (per-row selected-slot gather) above. A static-shape decision only. Measurements:
    qsa.md "Round 7" (rounds/round7/HANDOFF.md).
    """
    if context_tokens <= BUDGET:
        return "nki"
    if context_tokens <= 8192:
        return "torch_dense"
    return "torch_sparse"


# ----------------------------------------------------------------------------- masked-dense prefill (round 8)
# Appended at the end so that no earlier line moves (the persistent NEFF cache key embeds source line metadata).
DENSE_ROW_CHUNK = 256  # attn_torch_dense prefill query rows per chunk (fp32 logits [Hq, 256, C]); qsa.md "Round 8"


def _group_select_mask(idx, NG):
    """idx [B, Tq, K] group ids in [0, NG] (NG = invalid slot) -> [B, Tq, NG] bool (group g is one of idx[b, t]).

    Scatter-free and exact: one-hot(idx // 64) x one-hot(idx % 64) (bf16 0/1) contracted over the K slots counts
    group g = h * 64 + l; count > 0 is exact for any accumulation order or output dtype. The sentinel NG counts
    only into column NG, which is dropped, as the scatter's extra column was.
    """
    B, Tq = idx.shape[:2]
    L = 64
    H = (NG + L) // L
    oh_hi = ((idx // L)[..., None] == torch.arange(H, device=idx.device)).to(torch.bfloat16)
    oh_lo = ((idx % L)[..., None] == torch.arange(L, device=idx.device)).to(torch.bfloat16)
    counts = torch.einsum("btkh,btkl->bthl", oh_hi, oh_lo)
    return counts.reshape(B, Tq, H * L)[..., :NG] > 0


# ----------------------------------------------------------------------------- exact top-k by counting
# One implementation of "the exact k-th largest value and the lower-index-first tie quota", shared by the unsharded
# masked select (`indexer_select_mask`, the torch reference of `qsa_select_nki`) and the sharded selection
# (`qsa_sharded`, compiled on device for every long-context front). Every step is a compare-and-count over exact fp32
# integers (no sort, no scatter, no cumsum), so the result is exact for any accumulation order.
def _key16(v):
    """v fp32 (-0.0 already canonicalised to +0.0) -> (hi, lo) fp32 integers in [0, 65,536): the halves of the
    order-preserving 32-bit key u = hi * 2^16 + lo (u(a) < u(b) iff a < b). Bitwise AND of the int32 bit pattern
    (bit-pattern ops, exact on every engine; no shift) and fp32 arithmetic on integers below 2^17 (exact)."""
    b = v.view(torch.int32)
    hi = (b & -65536).to(torch.float32) * (1.0 / 65536)                 # signed high half: k * 2^16, |k| <= 2^15
    lo = (b & 65535).to(torch.float32)
    neg = hi < 0                                                         # negative value: complement the 31 low bits
    return torch.where(neg, -1.0 - hi, hi + 32768.0), torch.where(neg, 65535.0 - lo, lo)


def _count(m):
    """m [..., N] bool -> [..., 1] fp32 per-row count (exact integers <= N)."""
    return m.to(torch.float32).sum(dim=-1, keepdim=True)


def kth_largest(v, k: int):
    """v [..., N] fp32 (no NaN, N >= k) -> [..., 1]: max(the exact k-th largest value, _NEG), a zero as +0.0.

    Bisection on the order-preserving key: the largest K with #(key >= K) >= k, 16 steps on the high halves, then 16
    on the low halves of the keys with that high half; the value is read back from the attained key (amax over a
    _NEG fill, so a row with fewer than k values above -1e30 gets _NEG)."""
    v = torch.where(v == 0, torch.zeros_like(v), v)                      # -0.0 -> +0.0 (one key per zero)
    hi, lo = _key16(v)
    kh = torch.zeros_like(v[..., :1])                                    # #(hi >= 0) = N >= k
    for b in range(15, -1, -1):
        c = kh + float(1 << b)
        kh = torch.where(_count(hi >= c) >= k, c, kh)                    # kh: the k-th largest high half
    above = _count(hi > kh)
    ll = torch.where(hi == kh, lo, torch.full_like(lo, -1.0))           # low halves of the keys with high half kh
    kl = torch.zeros_like(kh)                                            # above + #(ll >= 0) = #(hi >= kh) >= k
    for b in range(15, -1, -1):
        c = kl + float(1 << b)
        kl = torch.where(above + _count(ll >= c) >= k, c, kl)            # (kh, kl): the k-th largest key
    return torch.where(ll == kl, v, torch.full_like(v, _NEG)).amax(dim=-1, keepdim=True)


PREFIX_W = 128  # block width of the running count (`prefix_count`)


def prefix_count(m):
    """m [..., N] bool (N % 128 == 0) -> inclusive running count along the last dim, fp32 (exact integers): 0/1 bf16
    times a triangular 128 x 128 matrix within blocks (counts <= 128 are exact in bf16) plus exclusive fp32 block
    offsets from a strictly triangular matrix. Scatter- and cumsum-free."""
    *lead, N = m.shape
    W = PREFIX_W
    assert N % W == 0, N
    nb, R = N // W, m.numel() // N
    a, b = torch.arange(W, device=m.device), torch.arange(nb, device=m.device)
    tri = (a[:, None] <= a[None, :]).to(torch.bfloat16)                          # [i, j] = 1 for i <= j
    within = torch.matmul(m.to(torch.bfloat16).reshape(R * nb, W), tri).float().view(R, nb, W)
    offs = torch.matmul(within[..., W - 1].contiguous(), (b[:, None] < b[None, :]).to(torch.float32))
    return (within + offs[..., None]).view(*lead, N)


def tie_quota_mask(v, thr, k: int):
    """Exact top-k membership given thr = the k-th largest value (`kth_largest`): everything above thr plus the first
    (lowest index) k - #(v > thr) entries equal to thr: the set a stable descending sort keeps."""
    tied = v == thr
    return (v > thr) | (tied & (prefix_count(tied) <= k - _count(v > thr)))


def _topk_torch_vi(x, k):
    """`_topk_torch` with its values: (values, int64 indices); the values come from torch.topk itself."""
    NG = x.shape[-1]
    if NG > TOPK_SPLIT and NG % TOPK_SPLIT == 0:
        nc = NG // TOPK_SPLIT
        v, i = torch.topk(x.reshape(*x.shape[:-1], nc, TOPK_SPLIT), k, dim=-1, sorted=False)
        i = i + (torch.arange(nc, device=x.device) * TOPK_SPLIT)[:, None]
        vv, j = torch.topk(v.flatten(-2), k, dim=-1, sorted=False)
        return vv, torch.gather(i.flatten(-2), -1, j)
    return torch.topk(x, k, dim=-1, sorted=False)


def _topk_nki_vi(x, k):
    """`_topk_nki` with its values: vllm_neuron's NKI top-k -> (values, int64 indices); the values are the kernel's own
    outputs (no gather by the indices)."""
    from vllm_neuron.functional.topk import topk

    shp = x.shape
    val, idx = topk(x.reshape(-1, shp[-1]), k, dim=-1, gather_dim=-1)
    return val.reshape(*shp[:-1], k), idx.reshape(*shp[:-1], k).long()


# ----------------------------------------------------------------------------- masked prefill (round 9)
# Appended at the end (compile-cache hygiene, round 8). Opt-in (engine impl `qsa_prefill_attn="nki_masked"`; the
# default "auto" never takes it): for 2048 < C <= 8192 the prefill front returns the group mask itself (exact radix
# top-512, no top-k kernel, no group ids) and the back runs `qsa_prefill_nki.qsa_prefill_attn_masked` (one
# flash-attention NKI kernel; no [Hq, T, C] fp32 logits in HBM, no one-hot mask build). qsa.md "Round 9".
MASKED_MAX_C = 8192
MASKED_SB = 2048  # keys per kernel superblock (C must be a multiple)
MASKED_T = 256  # chunk rows: a multiple of the select kernel's 128-row tiles x its 2 programs (qsa_select_nki asserts it)


def masked_prefill_ok(C: int, T: int, Hkv: int) -> bool:
    """Static rule: the masked path covers the sparse buckets up to MASKED_MAX_C, chunks of a multiple of MASKED_T
    rows (what the LNC2 select kernel takes: a T = 128 bucket keeps the default path), one KV head."""
    return BUDGET < C <= MASKED_MAX_C and C % MASKED_SB == 0 and T % MASKED_T == 0 and Hkv == 1


def indexer_select_mask(scores, positions):
    """scores [B, Tq, NG] fp32, positions [B, Tq] -> group mask [B, Tq, NG] bool.

    The set `_select` keeps (its group ids with gvalid), as a mask: the top 512 of the same tie-lowered values
    (score - col * 1e-30 for visible groups); every visible group when at most 512 are visible. Exact ties left after
    the lowering go to the lower group (the reference's stable sort): `kth_largest` + `tie_quota_mask`, the counting
    primitives the sharded selection (`qsa_sharded`) uses."""
    vis, visible, vals = _select_vals(scores, positions)
    if vals is None:
        return vis
    top = tie_quota_mask(vals, kth_largest(vals, TOPK_GROUPS), TOPK_GROUPS)
    return vis & (top | (visible <= TOPK_GROUPS)[..., None])


def _select_vals(scores, positions):
    """-> (visible mask, visible count, the radix values or None in the dense regime)."""
    NG = scores.shape[-1]
    col = torch.arange(NG, device=scores.device)
    visible = (positions.long() + 1) // RATIO
    vis = col[None, None, :] < visible[..., None]
    if NG <= TOPK_GROUPS:
        return vis, visible, None
    lowered = scores - col.float()[None, None, :] * _TIE_EPS
    lowered = torch.where(lowered == 0, torch.zeros_like(lowered), lowered)  # -0.0 -> +0.0
    return vis, visible, torch.where(vis, lowered, torch.full_like(lowered, float("-inf")))


def _select_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .qsa_select_nki import qsa_select_mask
    except ImportError:
        return None
    return wrap_nki(nki.jit(qsa_select_mask))


_SELECT_MASK = _select_kernel()


def indexer_select_mask_nki(scores, positions):
    """`indexer_select_mask` (same set) with the radix select + ties in one NKI kernel (`qsa_select_nki`). B == 1,
    Tq a multiple of 256, NG <= 4096."""
    vis, visible, vals = _select_vals(scores, positions)
    if vals is None:
        return vis
    B, Tq, NG = vals.shape
    small = (visible <= TOPK_GROUPS).to(torch.float32).reshape(B * Tq, 1)
    return _SELECT_MASK[2](vals.reshape(B * Tq, NG), small).reshape(B, Tq, NG) > 0


def masked_aux(positions):
    """positions [T] -> [T, 4] fp32 (nvis = (pos + 1) // 4, cnt = (pos + 1) % 4, 0, 0): the kernel's open group."""
    p1 = positions.long().reshape(-1) + 1
    z = torch.zeros_like(p1)
    return torch.stack([p1 // RATIO, p1 % RATIO, z, z], -1).to(torch.float32)


def qsa_prefill_front_masked(x, w, cache, rope_tab, positions, seq_end, block_table, select_impl="nki",
                             scores_impl="torch"):
    """`qsa_prefill_front` with the selection as a group mask -> q, gate, k_new, v_new, gmask [1, T, NG] bf16 0/1,
    aux [T, 4] fp32 (`masked_aux`). select_impl "nki" / "nki_radix": the select kernel (`indexer_select_mask_nki`), else the
    torch radix."""
    T = x.shape[0]
    pos = positions.view(1, T)
    bt = block_table.view(1, -1)
    cos, sin = rope_lookup(rope_tab, positions)
    q, k, v, gate, q_idx, raw_k = qsa_and_indexer_project(x, w, cos, sin)
    slots = token_slots(bt, pos, pos < seq_end.view(1, 1))
    cache_write(cache["k"], slots, k, KV_K_SCALE)
    cache_write(cache["v"], slots, v, KV_V_SCALE)
    indexer_compress_write(cache, w, rope_tab, bt, pos, raw_k, pos[:, 0] // RATIO, T // RATIO + 1, seq_end.view(1))
    scores = SCORES_IMPLS[scores_impl](q_idx[None], gather_context(cache["comp"], bt))
    sel = indexer_select_mask_nki if select_impl in ("nki", "nki_radix") else indexer_select_mask
    gmask = sel(scores, pos).to(torch.bfloat16)
    return q, gate, k, v, gmask, masked_aux(positions)


def _masked_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .qsa_prefill_nki import qsa_prefill_attn_masked
    except ImportError:
        return None
    return wrap_nki(nki.jit(qsa_prefill_attn_masked))


_MASKED_ATTN = _masked_kernel()


def masked_trips(positions, nsb: int):
    """positions [T] -> [T / 128, 1] int32: the 2048-key superblocks up to each 128-row block's last row."""
    last = positions.long().reshape(-1, 128).amax(-1)
    return ((last // MASKED_SB) + 1).clamp(1, nsb).to(torch.int32).view(-1, 1)


def attn_nki_masked(q, cache, block_table, positions, gmask, aux):
    """q [T, Hq, D], gmask [1, T, NG] bf16 0/1, aux [T, 4] -> [T, Hq, D]: `_dense_mask`'s attended set."""
    T, Hq, D = q.shape
    K = gather_context(cache["k"], block_table.view(1, -1))[0]  # [C, 1, D]
    V = gather_context(cache["v"], block_table.view(1, -1))[0]
    ks = KV_K_SCALE if K.dtype == FP8 else 1.0
    vs = KV_V_SCALE if V.dtype == FP8 else 1.0
    if K.dtype != q.dtype:
        K = K.to(q.dtype)
    if V.dtype != q.dtype:
        V = V.to(q.dtype)
    C = K.shape[0]
    nsb = C // MASKED_SB
    qs = (q * (ks / math.sqrt(D))).to(q.dtype)  # 1/16: exact in bf16 when ks == 1.0
    args = (qs.contiguous(), K.reshape(nsb, MASKED_SB * D), V.reshape(nsb, MASKED_SB * D),
            gmask.reshape(T * nsb, MASKED_SB // RATIO), aux, masked_trips(positions, nsb))
    out = _MASKED_ATTN[2](*args)
    return out if vs == 1.0 else (out.float() * vs).to(q.dtype)


def qsa_prefill_back_masked(q, gate, gmask, aux, cache, positions, block_table, o_w):
    return qsa_output(attn_nki_masked(q, cache, block_table, positions, gmask, aux), gate, o_w)


def prefill_masked_on(impls: dict, block_table, positions, cache) -> bool:
    """Engine rule (static on shapes): impl `qsa_prefill_attn` == "nki_masked" and `masked_prefill_ok` for the chunk
    (otherwise "nki_masked" runs the default path, as "auto")."""
    return impls.get("qsa_prefill_attn") == "nki_masked" and masked_prefill_ok(
        block_table.shape[-1] * BLOCK_SIZE, positions.shape[0], cache["k"].shape[2])


def prefill_front_fn(impls: dict, env: dict, L: str):
    """The engine's QSA prefill front: `qsa_prefill_front`, or `qsa_prefill_front_masked` (its groups / valid outputs
    are then the group mask and aux) when `prefill_masked_on`."""
    on = prefill_masked_on(impls, env["block_table"], env["positions"], env[f"qsa_cache.{L}"])
    return qsa_prefill_front_masked if on else qsa_prefill_front


def _back_masked_as_back(q, gate, k_new, v_new, gmask, aux, cache, positions, block_table, o_w, attn_impl=None):
    return qsa_prefill_back_masked(q, gate, gmask, aux, cache, positions, block_table, o_w)


def prefill_back_fn(impls: dict, env: dict, L: str):
    """The engine's QSA prefill back, matching `prefill_front_fn` (same signature as `qsa_prefill_back`)."""
    on = prefill_masked_on(impls, env["block_table"], env["positions"], env[f"qsa_cache.{L}"])
    return _back_masked_as_back if on else qsa_prefill_back


IMPLS["indexer_select_mask"] = {"torch": indexer_select_mask, "nki": indexer_select_mask_nki}
IMPLS["qsa_prefill_attn_masked"] = {"nki": attn_nki_masked}


# ----------------------------------------------------------------------------- decode radix select
# Appended at the end (compile-cache hygiene). Opt-in (engine impl `qsa_select="nki_radix"`): the decode front's
# top-512 via the exact radix-select kernel `qsa_decode_select_nki.qsa_topk_radix` (<= RADIX_MAX_ROWS query rows;
# prefill and larger batches keep the rotational kernel; the masked prefill front treats "nki_radix" as "nki").
# qsa.md "Round 9b".


def _make_radix_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .qsa_decode_select_nki import qsa_topk512
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return wrap_nki(nki.jit(qsa_topk512))


_RADIX = _make_radix_kernel()  # built at import time: defining an nki.jit kernel while dynamo traces fails
RADIX_MAX_ROWS = 64  # radix kernel: ~70 us per 8-row tile (2 tiles in parallel on LNC2); above, the rotational kernel


def _radix_ok(x, k):
    NG = x.shape[-1]
    n = NG // 16
    rows = x.numel() // NG
    return (_RADIX is not None and k == TOPK_GROUPS and NG % 16 == 0 and n & (n - 1) == 0 and NG >= k
            and rows <= RADIX_MAX_ROWS)


def _topk_radix(x, k):
    """Exact top-k as a SET (ascending stable-sort tie rule: equal values -> lower ids), unordered ids: the NKI radix
    select kernel `qsa_decode_select_nki.qsa_topk_radix` (decode front; qsa.md "Round 9b"). Off its envelope
    (rows > RADIX_MAX_ROWS, odd widths, no kernel) the rotational NKI top-k (`_topk_nki`)."""
    if not _radix_ok(x, k):
        return _topk_nki(x, k)
    shp = x.shape
    p = torch.arange(128, device=x.device)
    same = (p[:, None] // 16) == (p[None, :] // 16)  # qsa_decode_select_nki.select_consts
    g, l = same.to(torch.bfloat16), (same & (p[:, None] < p[None, :])).to(torch.bfloat16)
    lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    idx = _RADIX[lnc](x.reshape(-1, shp[-1]).float().contiguous(), g, l)
    return idx.reshape(*shp[:-1], k)


def indexer_select_radix(scores, positions):
    """Exact radix-select NKI kernel at decode (<= RADIX_MAX_ROWS query rows), else `indexer_select_nki`. Same
    selected group SET as the stable-sort reference (ties -> lower ids); the slot order of `groups` differs (the
    attention impls are order-free over the selected slots)."""
    return _select(scores, positions, _topk_radix)


def radix_self_test(device, ng: int, rows: int = RADIX_MAX_ROWS, compile_fn=None):
    """Device startup check of the radix select kernel at the largest decode shape (rows x ng groups): fixed scores
    with exact ties across the threshold, zero-score rows and short rows, the selected sets compared with a CPU
    stable sort. Raises RuntimeError (both selections in the message) on a mismatch; no-op off the kernel envelope."""
    g = torch.Generator().manual_seed(1234)
    sc = torch.rand(rows, 1, ng, generator=g) * 3
    sc[1::4, :, : ng // 2] = 0.0  # zero scores: tie-eps order
    sc[2::4, :, 100 : 100 + ng // 3] = 0.5  # one long exact tie
    sc[3::4] = torch.round(sc[3::4] * 4) / 4  # few distinct values
    pos = (torch.arange(rows) * 97 % (4 * ng - 8) + 7).view(rows, 1)
    masked = torch.where(torch.arange(ng)[None, None] < ((pos + 1) // RATIO)[..., None],
                         sc - torch.arange(ng).float() * _TIE_EPS, torch.full_like(sc, _NEG))
    if not _radix_ok(masked, TOPK_GROUPS):
        return
    fn = (compile_fn or (lambda f: f))(indexer_select_radix)
    grp, val = fn(sc.to(device), pos.to(device))
    grp, val = grp.cpu(), val.cpu()
    ref = torch.sort(-masked.reshape(rows, ng), dim=-1, stable=True).indices[:, :TOPK_GROUPS]
    vis = ((pos.reshape(-1) + 1) // RATIO)
    for r in range(rows):
        want = set(ref[r][ref[r] < vis[r]].tolist())
        v = val[r, 0, : TOPK_GROUPS * RATIO : RATIO]
        got = set(grp[r, 0, :TOPK_GROUPS][v].tolist())
        if got != want:
            raise RuntimeError(f"qsa radix select self-test failed (row {r}, ng {ng}): got {sorted(got)[:16]}... "
                               f"want {sorted(want)[:16]}... ({len(got ^ want)} ids differ)")


SELECT_IMPLS["nki_radix"] = indexer_select_radix
