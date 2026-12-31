"""DSA (MLA without RoPE + lightning-style pooled indexer) op family of GLM-5.3-Flash for Trainium2 (BF16).

Math: `glmflash.reference.model.GLMReference.dsa_block` with `ops.indexer_*` and `ops.sparse_mla_attention`.
Layout and conventions: `glmflash/neuron/DESIGN.md`; implementation notes, numbers and open issues: `dsa.md`.

One step (B row-groups of T tokens; prefill B=1 chunk, decode B rows of T=1)::

    q_resid = RMSNorm(q_a(x))                     q = q_b(q_resid) [N, Hl, 256]      (Hl = 64/tp heads)
    latent  = RMSNorm(kv_a(x)) [N, 512]           -> lat[slot, start+t]   (the MLA KV cache entry)
    ik      = LayerNorm(wk(x)) [N, 128]           -> ik[slot, start+t]    (indexer key)
    ig      = gate(x) [N, 128]                    -> ig[slot, start+t]    (k-pool compression gate)
    pooled  = sum_4 softmax_4(ig + ape) * ik      over cache[slot, :C] -> [B, C/4, 128] fp32
              (with the pooled-key cache `pk`: prefill recomputes it over [:C] as above and stores it in
              pk[slot, :C/4]; decode pools only its own pool pos//4 from ik/ig[slot, 4j:4j+4], stores it in pk[slot, j]
              and reads pk[slot, :C/4] instead of re-pooling the context)
    score   = sum_h wts_h * 32^-0.5 * relu(q_idx_h . pooled * 128^-0.5)   fp32 [B, T, C/4]
    select  = visible pools (4j+3 <= p) if <= 512 of them, else the exact top-512 (ties -> lower pool index)
    mask    = select (expanded x4) | tail [p+1-(p+1)%4, p]                 [B, T, C]
    attn    = absorbed MLA: q_lat = q_h @ W_uk_h (512), softmax(q_lat . lat * 1/16) over mask (fp32 stats),
              out_lat @ W_uv_h^T -> [N, Hl, 256]
              (decode T == 1, round 8 default: the NKI kernel `dsa_decode_nki.dsa_decode_tkg` over each row's gathered
              selected pools + the open pool's tail, the same token set and math; prefill T > 1: masked dense over [:C])
    y       = o_proj columns of this rank's heads -> partial [B, T, 4096] fp32   (round 13: the GEMM output kept
              fp32 at the source; the caller reduce-scatters / sums it over TP in fp32)

Caches (per layer, per rank; replicated over the TP group): `lat [S, Cmax, 512]`, `ik [S, Cmax, 128]`,
`ig [S, Cmax, 128]` bf16, per-slot contiguous; slot 0 is scratch. Writes are a 2-index `cache[slot, pos] = v`
on the region input itself (flat in cache size; see dsa.md), padded rows (t >= n_valid) write to slot 0.
Reads are `cache[slots][:, :C]` after the write (same graph).

Pooled-key cache (optional, round 3): `pk [S, Cmax/4, 128]` fp32, pool j of a slot = `pool_keys` (the same
expression and fp32 result as the recomputation) of its tokens 4j..4j+3. Every pool is (re)written at or after the
step that writes its last token: a prefill chunk stores every pool of [:C/4] (complete pools hold the right value;
open and future pools hold garbage that is masked until a later step rewrites them complete), a decode step stores its
own pool pos//4 (complete exactly when pos % 4 == 3). A pool is read unmasked only once 4j+3 <= p, i.e. after that
write, so stale contents of a reused slot are never used. Padded rows (n_valid == 0) write to slot 0.

Sparse decode attention (round 8, `mla_attention_decode`, the default for T == 1): the pool mask is compacted into
ascending per-row lists of selected pools by nkilib `find_nonzero_indices` (`compact_pools`), and the NKI kernel gathers
each row's <= 512 selected pools as 4 KiB rows of `lat` viewed as [S * Cmax/4, 2048] (`[128, 1]` vector-offset DMAs)
plus the open pool (a scalar-offset read), then attends over exactly those tokens: the selected pools x4 and the open
pool's tokens <= pos (dsa.md "Sparse decode kernel"). No dense `lat[slots][:, :C]` read is built at decode.

Top-512 selection is exact: the k-th largest score per row is found either by `torch.topk` values (`topk`) or
by 32-step binary lifting over the order-preserving int32 key of the fp32 scores (`radix`, default; the count
passes compare fp32 values); then
`sel = s > kth | (s == kth & rank_among_equals <= 512 - #greater)`, rank in increasing pool index, which is the
reference's stable descending sort. Both give the identical set as `ops.indexer_select` on the same scores.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import Fp8W, dequant, lin, load  # noqa: F401  (Fp8W re-exported for callers)

# ----------------------------------------------------------------------------- geometry (GLM-5.3-Flash)
HIDDEN = 4096
NUM_HEADS = 64
Q_LORA = 1536
KV_LORA = 512
QK_DIM = 256
V_DIM = 256
IDX_HEADS = 32
IDX_DIM = 128
KPOOL = 4
TOPK_POOLS = 512  # index_topk 2048 / kpool 4
RMS_EPS = 1e-5
LN_EPS = 1e-6
SCALE = QK_DIM ** -0.5  # 1/16, exact in bf16
_NEG = -1.0e30
_INT_MIN = -(2 ** 31)

# Radix select: 5 bits per pass (7 passes of 31 counts) for a single row (decode B=1: 0.10 vs 0.18 ms), else
# binary (31 passes): already at 64 rows the extra counts cost more than the saved sequential steps (dsa.md).
RADIX_SMALL_ROWS = 1
RADIX_BITS_SMALL = 5

# Row chunking (static, unrolled): keep fp32 intermediates of one chunk below these many bytes.
SCORE_CHUNK_BYTES = 256 << 20
ATTN_CHUNK_BYTES = 1 << 30  # 1 GiB: fewer, larger chunks are faster at long C (dsa.md); 2 GiB is another ~6%


# Plan 10: the four FP8 projections of a DSA layer are dequantized to BF16 once at load (`common.dequant`, the same op
# `lin` runs in-graph on an Fp8W), so the decode / prefill graphs read a resident BF16 weight instead of re-dequantizing
# 19.9 M elements per rank every step (~100 us per DSA layer per step, j6 NTFF). +1 B/element of HBM per rank.
DSA_BF16_WEIGHTS = True
FP8_LINEARS = ("q_a", "q_b", "kv_a", "o")


def bf16_linears(w: dict) -> dict:
    """A copy of a `shard_dsa` dict with its FP8 projections (`FP8_LINEARS`) dequantized to BF16 (`common.dequant`: fp8
    -> fp32, times the fp32 block scale, -> bf16), on the tensors' own device. Other entries are shared, not copied."""
    out = dict(w)
    for n in FP8_LINEARS:
        if isinstance(out[n], Fp8W):
            out[n] = dequant(out[n].w, out[n].s, torch.bfloat16)
    return out


def _check_cfg(cfg) -> None:
    assert cfg.hidden_size == HIDDEN and cfg.num_heads == NUM_HEADS and cfg.q_lora_rank == Q_LORA
    assert cfg.kv_lora_rank == KV_LORA and cfg.qk_head_dim == QK_DIM and cfg.v_head_dim == V_DIM
    assert cfg.idx_heads == IDX_HEADS and cfg.idx_head_dim == IDX_DIM and cfg.idx_kpool == KPOOL
    assert cfg.idx_pools == TOPK_POOLS and cfg.idx_tail and cfg.rms_norm_eps == RMS_EPS


# ----------------------------------------------------------------------------- weights (CPU)
def shard_dsa(ck, layer: int, rank: int, tp: int) -> dict:
    """One TP rank's DSA weights for `layer` (CPU tensors).

    MLA heads [rank*Hl, (rank+1)*Hl) (Hl = 64/tp): q_b rows, kv_b rows (as absorbed W_uk / W_uv [Hl, 256, 512]),
    o_proj columns. Replicated: q_a (+norm), kv_a (+norm), the whole indexer. FP8 weights are loaded as `Fp8W`
    (Trainium e4m3 re-encoding, `common.load`); with `DSA_BF16_WEIGHTS` the four projections (`FP8_LINEARS`) are
    returned dequantized to BF16 (`bf16_linears`), else as `Fp8W`. BF16 weights stay BF16.
    """
    from merlin.serving.glm5_flash.reference.config import TextConfig

    _check_cfg(TextConfig.from_model_dir(ck.model_dir))
    assert NUM_HEADS % tp == 0
    Hl = NUM_HEADS // tp
    h0 = rank * Hl
    p = f"layers.{layer}.self_attn."
    ip = p + "indexer."
    kv_b = load(ck, p + "kv_b_proj.weight").view(NUM_HEADS, QK_DIM + V_DIM, KV_LORA)[h0:h0 + Hl]
    w = {
        "q_a": load(ck, p + "q_a_proj.weight"),
        "q_a_norm": load(ck, p + "q_a_layernorm.weight"),
        "q_b": load(ck, p + "q_b_proj.weight", rows=slice(h0 * QK_DIM, (h0 + Hl) * QK_DIM)),
        "kv_a": load(ck, p + "kv_a_proj_with_mqa.weight"),
        "kv_a_norm": load(ck, p + "kv_a_layernorm.weight"),
        "w_uk": kv_b[:, :QK_DIM].contiguous(),  # [Hl, 256, 512]
        "w_uv": kv_b[:, QK_DIM:].contiguous(),  # [Hl, 256, 512]
        "o": load(ck, p + "o_proj.weight", cols=slice(h0 * V_DIM, (h0 + Hl) * V_DIM)),
        # indexer (replicated)
        "idx_wq": load(ck, ip + "wq_b.weight"),  # [4096, 1536]
        "idx_kg": torch.cat([load(ck, ip + "wk.weight"), load(ck, ip + "index_kpool_compress_gate")], 0),  # [256, 4096]
        "idx_wp": load(ck, ip + "weights_proj.weight"),  # [32, 4096]
        "idx_kn_w": load(ck, ip + "k_norm.weight"),
        "idx_kn_b": load(ck, ip + "k_norm.bias"),
        "idx_ape": load(ck, ip + "index_kpool_compress_ape").float(),  # [4, 128]
    }
    for n in ("q_a_norm", "kv_a_norm", "idx_kn_w", "idx_kn_b", "w_uk", "w_uv", "idx_wq", "idx_kg", "idx_wp"):
        assert w[n].dtype == torch.bfloat16, (n, w[n].dtype)
    assert not ck.has(ip + "wk.bias"), "indexer wk bias not handled"
    return bf16_linears(w) if DSA_BF16_WEIGHTS else w


def new_cache(S: int, Cmax: int, device=None, pooled: bool = False) -> dict:
    """Zeroed per-layer caches {lat [S,Cmax,512], ik [S,Cmax,128], ig [S,Cmax,128]} bf16 (+ the pooled-key cache
    pk [S,Cmax/4,128] when `pooled`: `new_pk`, bf16 under PK_BF16)."""
    z = lambda d: torch.zeros(S, Cmax, d, dtype=torch.bfloat16, device=device)  # noqa: E731
    out = {"lat": z(KV_LORA), "ik": z(IDX_DIM), "ig": z(IDX_DIM)}
    if pooled:
        out["pk"] = new_pk(S, Cmax, device)
    return out


# c64-mtp plan 1 served False (the fp32 cache and front). c16-mtp plan 1 / c32r1 plan 2: True under the operator ruling
#   of 2026-11-27 (bf16 DSA pooled keys / indexer operands allowed in the c<N>-mtp tasks: 86580919's form, fp32 scores,
#   exact top-512 of them).
PK_BF16 = True  # plan 6: the pooled-key cache is bf16 (each pooled key, an fp32 mean of 4 bf16 ik rows, rounded once
#   when stored) and the decode indexer runs on bf16 operands (q_idx rounded once to bf16, fp32 PSUM sums, fp32 scores,
#   the exact top-512 of them: `dsa_front_nki.dsa_front_tkg_b16`); False: the fp32 cache and fp32 front (round 14).
#   Every path follows the cache's dtype; prefill recomputes its pooled keys in fp32 and is unchanged.


_PK_DTYPES = (torch.float32, torch.bfloat16)


def pk_dtype() -> torch.dtype:
    """The pooled-key cache's dtype (PK_BF16)."""
    return torch.bfloat16 if PK_BF16 else torch.float32


def new_pk(S: int, Cmax: int, device=None) -> torch.Tensor:
    """Zeroed pooled-key cache [S, Cmax/4, 128] (one per DSA layer): bf16 under PK_BF16 (plan 6), else fp32."""
    assert Cmax % KPOOL == 0, Cmax
    return torch.zeros(S, Cmax // KPOOL, IDX_DIM, dtype=pk_dtype(), device=device)


# ----------------------------------------------------------------------------- pieces
def _rms(x, w):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    return w.to(x.dtype) * xf.to(x.dtype)


def _layer_norm(x, w, b):
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return ((xf - mu) * torch.rsqrt(var + LN_EPS) * w.float() + b.float()).to(x.dtype)


def project(x2, w, idx_rows=None):
    """x2 [N, 4096] bf16 -> q [N, Hl, 256], latent [N, 512], q_idx [N, 32, 128], ik [N, 128], ig [N, 128] (bf16),
    wts [N, 32] fp32 (weights_proj * 32^-0.5). idx_rows (plan 17, arm "AB"): int32 [n] rows: q_idx is projected for
    those rows only ([n, 32, 128])."""
    N = x2.shape[0]
    q_resid = _rms(lin(x2, w["q_a"]), w["q_a_norm"])
    q = lin(q_resid, w["q_b"]).view(N, -1, QK_DIM)
    latent = _rms(lin(x2, w["kv_a"]), w["kv_a_norm"])
    qr = q_resid if idx_rows is None else q_resid.index_select(0, idx_rows)
    q_idx = F.linear(qr, w["idx_wq"]).view(qr.shape[0], IDX_HEADS, IDX_DIM)
    kg = F.linear(x2, w["idx_kg"])
    ik = _layer_norm(kg[:, :IDX_DIM], w["idx_kn_w"], w["idx_kn_b"])
    ig = kg[:, IDX_DIM:]
    wts = F.linear(x2.float(), w["idx_wp"].float()) * (IDX_HEADS ** -0.5)
    return q, latent, q_idx, ik, ig, wts


def project_kv(x2, w):
    """The cached projections of `project` alone (the latency layout's MTP prompt fill): x2 [N, 4096] bf16 -> latent
    [N, 512], ik [N, 128], ig [N, 128] (bf16), the same expressions as `project`'s."""
    latent = _rms(lin(x2, w["kv_a"]), w["kv_a_norm"])
    kg = F.linear(x2, w["idx_kg"])
    return latent, _layer_norm(kg[:, :IDX_DIM], w["idx_kn_w"], w["idx_kn_b"]), kg[:, IDX_DIM:]


def cache_write(cache, slots, start, n_valid, vals):
    """cache [S, Cmax, D] (in place), slots/start/n_valid [B] int32, vals [B, T, D].

    Row t of group b goes to [slots[b], start[b]+t] if t < n_valid[b], else to scratch slot 0 (position clamped
    into range). Written as one 2-index index_put on the cache tensor itself (no views)."""
    B, T, D = vals.shape
    Cmax = cache.shape[1]
    t = torch.arange(T, device=vals.device, dtype=torch.int32)
    pos = (start[:, None] + t[None, :]).clamp(0, Cmax - 1)
    ws = torch.where(t[None, :] < n_valid[:, None], slots[:, None], torch.zeros_like(pos))
    cache[ws.reshape(-1).long(), pos.reshape(-1).long()] = vals.reshape(B * T, D).to(cache.dtype)
    return cache


def read_ctx(cache, slots, C: int):
    """cache[slots, :C] -> [B, C, D]. Gather the slots first, then slice: `cache[:, :C][slots]` makes the compiler
    copy the [S, C] slice of EVERY slot (decode B=64, C=4096: 0.42 ms at S=65 -> 9.6 ms at S=260, Cmax=16384);
    this form is flat in S and Cmax (dsa.md)."""
    return cache[slots.long()][:, :C]


def own_pool_keys(ik, ig, ws, pos, ape):
    """Decode: the pooled key of each row's own pool j = pos // 4 from its 4 cache tokens ik/ig[ws, 4j:4j+4] (read
    after the step's token write) -> (j [B] int64, pooled [B, 128] fp32). `pool_keys` on the 4 tokens: the same
    expression as the recomputation over the context. The pool is complete (and final) when pos % 4 == 3."""
    B = pos.shape[0]
    j = (pos // KPOOL).clamp(0, ik.shape[1] // KPOOL - 1).long()  # [B]
    tok = j[:, None] * KPOOL + torch.arange(KPOOL, device=pos.device, dtype=torch.long)[None, :]  # [B, 4]
    sl = ws.long()[:, None]
    return j, pool_keys(ik[sl, tok], ig[sl, tok], ape).view(B, IDX_DIM)


def pk_write(pk, ws, j, vals):
    """pk [S, Cmax/4, 128] (in place) <- vals [B, n, 128] at pools j [B, n] of slots ws [B]: one 2-index put on the
    region input itself (as `cache_write`)."""
    B, n, D = vals.shape
    pk[ws.long()[:, None].expand(B, n).reshape(-1), j.reshape(-1).long()] = vals.reshape(B * n, D).to(pk.dtype)
    return pk


def pool_keys(ik_ctx, ig_ctx, ape):
    """[B, C, 128] bf16 x2, ape [4, 128] -> pooled keys [B, C/4, 128] fp32: per channel softmax over the pool's 4
    tokens of (gate + ape), weighted sum of the keys (unrolled over the 4 tokens: ~20% faster than softmax(dim=2))."""
    B, C, D = ik_ctx.shape
    kk = ik_ctx.view(B, C // KPOOL, KPOOL, D)
    lg = ig_ctx.view(B, C // KPOOL, KPOOL, D)
    ape = ape.float()
    lgs = [lg[:, :, i].float() + ape[i] for i in range(KPOOL)]
    mx = torch.maximum(torch.maximum(lgs[0], lgs[1]), torch.maximum(lgs[2], lgs[3]))
    e = [torch.exp(v - mx) for v in lgs]
    den = (e[0] + e[1]) + (e[2] + e[3])
    num = (e[0] * kk[:, :, 0].float() + e[1] * kk[:, :, 1].float()) + (e[2] * kk[:, :, 2].float() + e[3] * kk[:, :, 3].float())
    return num / den


def score_operands(q_idx, wts, i: int, j: int, bf16: bool = False):
    """The fp32 operands `scores` feeds its matmul for the token rows [i, j) of q_idx [B, T, 32, 128] / wts [B, T, 32]:
    (q_idx[:, i:j].reshape(B, (j - i) * 32, 128).float(), wts[:, i:j]). Round 14: the NKI decode front takes exactly
    these (T == 1: q [B, 32, 128], wts [B, 1, 32]), so whatever rounding neuronx-cc keeps on the F.linear output q_idx
    (an upcast GEMM output may stay fp32, NOTES.md round 10) both fronts see; no re-rounding in between.
    Plan 6 (bf16=True, a bf16 pooled-key cache): q is rounded once to bf16 and returned bf16 (the bf16 front's operand;
    `scores` upcasts it: exact)."""
    B, _, H, D = q_idx.shape
    q = q_idx[:, i:j].reshape(B, (j - i) * H, D)
    return (q.to(torch.bfloat16) if bf16 else q.float()), wts[:, i:j]


def scores(q_idx, wts, pk):
    """q_idx [B, T, 32, 128] bf16, wts [B, T, 32] fp32, pk [B, P, 128] fp32 -> [B, T, P] fp32 (row chunked).
    Plan 6: a bf16 pk (the bf16 pooled-key cache) scores with bf16 operands: q rounded once to bf16, both upcast
    (exact), fp32 products and sums (`dsa_front_tkg_b16`'s numerics)."""
    B, T, H, D = q_idx.shape
    P = pk.shape[1]
    bf16 = pk.dtype == torch.bfloat16
    rows = max(1, min(T, SCORE_CHUNK_BYTES // (H * P * 4 * B)))
    pkt = pk.transpose(1, 2).float()
    out = []
    for i in range(0, T, rows):
        j = min(T, i + rows)
        qf, wf = score_operands(q_idx, wts, i, j, bf16)
        s = torch.matmul(qf.float(), pkt)  # [B, r*H, P]
        s = F.relu(s * (IDX_DIM ** -0.5)).view(B, j - i, H, P)
        out.append((s * wf[..., None]).sum(2))
    return out[0] if len(out) == 1 else torch.cat(out, 1)


def _order_key(s):
    """fp32 -> int32 with the same total order (-0.0 < +0.0; no NaNs here)."""
    i = s.view(torch.int32)
    return torch.where(i < 0, i ^ 0x7FFFFFFF, i)


def _key_f32(k):
    """Inverse of `_order_key`: int32 order key -> fp32."""
    return torch.where(k < 0, k ^ 0x7FFFFFFF, k).view(torch.float32)


def _kth_radix(vals, k: int, bits: int = 1):
    """vals fp32 [..., P] (no NaN, no -0.0) -> the exact k-th largest value [...].

    Radix select over the 32-bit order key: lo = largest key with count(vals >= key) >= k, found sign first and
    then `bits` key bits per pass (2^bits - 1 candidate thresholds counted per pass; bits=1 is binary lifting with
    31 passes, bits=4 needs 8 passes of 15 counts: fewer sequential steps for small row counts, more work for many
    rows). The counts compare fp32 values against each candidate's fp32 image (5x faster on device than comparing
    int32 keys; identical because the key order is the fp32 order once -0.0 is canonicalised). Candidates below
    -FLT_MAX map to NaN and count 0; they are only reached when the answer is -inf (a row with < k finite values),
    which callers override."""
    big = (vals >= 0).to(torch.float32).sum(-1) >= k
    lo = torch.where(big, torch.zeros_like(big, dtype=torch.int32), torch.full_like(big, _INT_MIN, dtype=torch.int32))
    hi = 31  # key bits [0, 31) remain below the sign
    while hi > 0:
        m = min(bits, hi)
        sh = hi - m
        if m == 1:
            cand = lo + (1 << sh)
            c = (vals >= _key_f32(cand)[..., None]).to(torch.float32).sum(-1)
            lo = torch.where(c >= k, cand, lo)
        else:
            steps = torch.arange(1, 1 << m, device=vals.device, dtype=torch.int32) << sh  # [2^m - 1]
            thr = _key_f32(lo[..., None] + steps)  # [..., 2^m - 1]
            c = (vals[..., None, :] >= thr[..., None]).to(torch.float32).sum(-1)  # [..., 2^m - 1]
            digit = (c >= k).to(torch.float32).sum(-1).to(torch.int32)  # counts fall with the threshold
            lo = lo + (digit << sh)
        hi = sh
    return _key_f32(lo)


def _topk_exact(vals, k: int, kth):
    """Exact stable top-k membership of `vals` [..., P] given its k-th largest value `kth` [...]: everything above
    kth, plus the first (lowest index) `k - #above` entries equal to kth (fp32 arithmetic: faster than bool/int32
    on device; counts <= P are exact in fp32)."""
    kk = kth[..., None]
    gt = (vals > kk).to(torch.float32)
    eq = (vals == kk).to(torch.float32)
    need = k - gt.sum(-1, keepdim=True)
    rank = torch.cumsum(eq, dim=-1)
    return (gt + eq * (rank <= need).to(torch.float32)) > 0


def _topk_exact_lift(vals, k: int, kth):
    """`_topk_exact` without a length-P cumsum (AgentX stage 0: at P = 65536 pools the cumsum form is the dominant,
    superlinear cost on device): everything above kth, plus the ties at kth up to the index of the (k - #above)-th
    tie, found by binary lifting over the pool index with masked counts (ceil(log2 P) + 1 linear passes; counts <= P
    exact in fp32). Identical membership: the first k - #above ties in index order."""
    P = vals.shape[-1]
    kk = kth[..., None]
    gt = vals > kk
    eq = (vals == kk).to(torch.float32)
    need = k - gt.to(torch.float32).sum(-1, keepdim=True)
    j = torch.arange(P, device=vals.device, dtype=torch.float32)
    lo = torch.zeros_like(need)
    bit = 1 << max(0, (P - 1).bit_length())
    while bit >= 1:  # the largest lo with #(ties before lo) < need: the need-th tie sits at index lo
        cand = lo + float(bit)
        c = (eq * (j < cand).to(torch.float32)).sum(-1, keepdim=True)
        lo = torch.where((cand <= P) & (c < need), cand, lo)
        bit >>= 1
    return gt | ((eq > 0) & (j <= lo))


def select_pools(sc, pos, method: str = "radix", tie: str = "cumsum"):
    """sc [B, T, P] fp32, pos [B, T] int32 absolute positions -> pool mask [B, T, P] bool (exact reference rule:
    all visible pools if <= 512 are visible, else the top-512 with ties to the lower pool index). tie: "cumsum"
    (`_topk_exact`) | "lift" (`_topk_exact_lift`, the same set; the arena path's form)."""
    P = sc.shape[-1]
    j = torch.arange(P, device=sc.device, dtype=torch.int32)
    nvis = (pos + 1) // KPOOL
    visible = j < nvis[..., None]
    if P <= TOPK_POOLS:  # static: no row can see more than 512 pools
        return visible
    sc = torch.where(sc == 0, torch.zeros_like(sc), sc)  # -0.0 -> +0.0 (the reference's sort treats them equal)
    vals = torch.where(visible, sc, torch.full_like(sc, float("-inf")))
    if method == "topk":
        kth = torch.topk(vals, TOPK_POOLS, dim=-1).values[..., -1]
    elif method == "radix":
        rows = vals.numel() // P
        kth = _kth_radix(vals, TOPK_POOLS, bits=RADIX_BITS_SMALL if rows <= RADIX_SMALL_ROWS else 1)
    else:
        raise ValueError(method)
    top = _topk_exact_lift(vals, TOPK_POOLS, kth) if tie == "lift" else _topk_exact(vals, TOPK_POOLS, kth)
    return visible & (top | (nvis <= TOPK_POOLS)[..., None])


def token_mask(poolsel, pos, C: int):
    """pool mask [B, T, C/4] -> token mask [B, T, C] (selected pools x4 | causal tail of the open pool)."""
    B, T, P = poolsel.shape
    s = torch.arange(C, device=poolsel.device, dtype=torch.int32)
    tail0 = (pos + 1) // KPOOL * KPOOL
    tail = (s >= tail0[..., None]) & (s <= pos[..., None])
    return poolsel[..., None].expand(B, T, P, KPOOL).reshape(B, T, C) | tail


def mla_attention(q, w, lat_ctx, tmask):
    """Absorbed MLA. q [B, T, Hl, 256] bf16, lat_ctx [B, C, 512] bf16, tmask [B, T, C] bool -> [B, T, Hl, 256]."""
    B, T, Hl, _ = q.shape
    C = lat_ctx.shape[1]
    q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE  # [B, T, Hl, 512] bf16 (scale exact)
    rows = max(1, min(T, ATTN_CHUNK_BYTES // (B * Hl * C * 4)))
    latT = lat_ctx.transpose(1, 2)
    outs = []
    for i in range(0, T, rows):
        j = min(T, i + rows)
        lg = torch.matmul(q_lat[:, i:j].reshape(B, (j - i) * Hl, KV_LORA), latT).float().view(B, j - i, Hl, C)
        lg = torch.where(tmask[:, i:j, None, :], lg, torch.full_like(lg, _NEG))
        p = torch.softmax(lg, dim=-1).to(lat_ctx.dtype).view(B, (j - i) * Hl, C)
        outs.append(torch.matmul(p, lat_ctx).view(B, j - i, Hl, KV_LORA))
    o_lat = outs[0] if len(outs) == 1 else torch.cat(outs, 1)
    return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])


def sparse_pools(poolsel):
    """pool mask [B, T, P] (<= 512 per row) -> (idx [B, T, K] int64 selected pool ids, valid [B, T, K] bool), K =
    min(512, P). Compaction by torch.topk over distinct keys P - j (exact; order is irrelevant downstream)."""
    P = poolsel.shape[-1]
    K = min(TOPK_POOLS, P)
    j = torch.arange(P, device=poolsel.device, dtype=torch.float32)
    v, idx = torch.topk(torch.where(poolsel, P - j, torch.zeros_like(j)), K, dim=-1)
    valid = v > 0
    return torch.where(valid, idx, torch.zeros_like(idx)), valid


def mla_attention_sparse(q, w, lat, slots, poolsel, pos, C: int):
    """Absorbed MLA over the gathered selection: per row the <= 512 selected pools (4 tokens = one 4 KiB row of
    `lat` viewed as [S, Cmax/4, 2048]) + the open pool's causal tail. q [B, T, Hl, 256]; lat the full cache
    [S, Cmax, 512]; poolsel [B, T, C/4]; pos [B, T]. Same math as `mla_attention` with token_mask."""
    B, T, Hl, _ = q.shape
    S, Cmax, R = lat.shape
    lat4 = lat.view(S, Cmax // KPOOL, KPOOL * R)
    idx, valid = sparse_pools(poolsel)  # [B, T, K]
    K = idx.shape[-1]
    sl = slots.long()[:, None, None]
    sel = lat4[sl, idx]  # [B, T, K, 4*R]
    op = ((pos + 1) // KPOOL).clamp_max(Cmax // KPOOL - 1).long()  # open pool
    tail = lat4[slots.long()[:, None], op]  # [B, T, 4*R]
    keys = torch.cat([sel.view(B, T, K * KPOOL, R), tail.view(B, T, KPOOL, R)], 2)  # [B, T, 4K+4, R]
    i4 = torch.arange(KPOOL, device=q.device, dtype=torch.int32)
    tmask = torch.cat([valid[..., None].expand(B, T, K, KPOOL).reshape(B, T, K * KPOOL),
                       i4 < ((pos + 1) % KPOOL)[..., None]], -1)  # [B, T, 4K+4]
    q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE
    kf = keys.view(B * T, -1, R)
    lg = torch.matmul(q_lat.reshape(B * T, Hl, R), kf.transpose(1, 2)).float().view(B, T, Hl, -1)
    lg = torch.where(tmask[:, :, None, :], lg, torch.full_like(lg, _NEG))
    p = torch.softmax(lg, dim=-1).to(lat.dtype).view(B * T, Hl, -1)
    o_lat = torch.matmul(p, kf).view(B, T, Hl, R)
    return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])


# ----------------------------------------------------------------------------- sparse decode (round 8)
DECODE_PROGS = 2  # LNC2 programs of the decode kernel and of the compaction
DECODE_MAX_ROWS = 32  # rows of one kernel call ((B / 2) * Hl <= 128 at tp 8); larger B is split into static chunks
DECODE_TILES = TOPK_POOLS // 128  # 128-pool tiles of a row's selection (the kernel's gathers)


def _make_decode_kernels():
    """(the sparse decode attention kernel, the nkilib compaction) as `wrap_nki` callers, built at import time (defining
    an nki.jit kernel while dynamo traces fails); (None, None) on a CPU-only host without nki / nkilib /
    libtorch_neuronx_lite (the decode path then raises: there is no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices

        from .dsa_decode_nki import dsa_decode_tkg
    except ImportError:
        return None, None
    return wrap_nki(nki.jit(dsa_decode_tkg)), wrap_nki(find_nonzero_indices)


_DECODE_ATTN, _NONZERO = _make_decode_kernels()
_DECODE_ATTN_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_decode_kernel)


def use_decode_kernel(fn):
    """Route `mla_attention_decode` to `fn(q_lat, lat_rows, idxT, orow, bias) -> o_lat [B, Hl, 512] bf16` (tests: a
    CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _DECODE_ATTN_OVERRIDE
    prev, _DECODE_ATTN_OVERRIDE = _DECODE_ATTN_OVERRIDE, fn
    return prev


_DECODE_ISO = None


def decode_iso_kernel():
    """The row-position-independent decode attention kernel (`dsa_decode_nki.dsa_decode_tkg_iso`) as a `wrap_nki`
    caller for `dsa_forward(decode_kernel=)` (the latency layout's multi-row decode), built on first use, outside any
    traced region (not at import: registering it would renumber the kernels registered after it); None on a CPU-only
    host without nki / libtorch_neuronx_lite."""
    global _DECODE_ISO
    if _DECODE_ISO is None:
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from .dsa_decode_nki import dsa_decode_tkg_iso
        except ImportError:
            return None
        _DECODE_ISO = wrap_nki(nki.jit(dsa_decode_tkg_iso))
    return _DECODE_ISO


def _make_front_kernel(name: str = "dsa_front_tkg"):
    """The NKI decode front (round 14, `dsa_front_nki.dsa_front_tkg`; plan 6: `name` = the bf16 entry
    `dsa_front_tkg_b16`) as a `wrap_nki` caller, built at import time; None
    on a CPU-only host without nki / libtorch_neuronx_lite (front "nki" then raises: there is no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import dsa_front_nki
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(dsa_front_nki, name)))


_FRONT = _make_front_kernel()  # fp32 pk (the round-14 front, PK_BF16 False)
_FRONT_B16 = _make_front_kernel("dsa_front_tkg_b16")  # plan 6: bf16 pk and q
_FRONT_OVERRIDE = None  # test hook: a callable taking the front kernel's arguments (see use_front_kernel)


def use_front_kernel(fn):
    """Route the NKI decode front to `fn(q, wts, pk_rows, slots, pos, n_pools=P, debug=0|1) -> (idxT, orow, bias)` (+
    (scores [B, P] fp32, sel [B, P] fp32) when debug) (tests: a CPU-simulated or faulty kernel); None restores the NKI
    kernel. Returns the previous override."""
    global _FRONT_OVERRIDE
    prev, _FRONT_OVERRIDE = _FRONT_OVERRIDE, fn
    return prev


def _front(qf, wf, pk_rows, slots, pos, n_pools: int, debug: bool):
    if _FRONT_OVERRIDE is not None:
        return _FRONT_OVERRIDE(qf, wf, pk_rows, slots, pos, n_pools=n_pools, debug=int(debug))
    kern = _FRONT_B16 if pk_rows.dtype == torch.bfloat16 else _FRONT  # plan 6: the cache's dtype picks the entry
    if kern is None:
        raise RuntimeError("the NKI decode front needs nki / libtorch_neuronx_lite (not importable)")
    return kern[DECODE_PROGS](qf, wf, pk_rows, slots, pos, n_pools=n_pools, debug=int(debug))


COMPACT_CHUNK = 4096  # AgentX stage 0: find_nonzero_indices' T chunk (its [128, chunk + 1] int32 SBUF index tile
#   bounds it; one chunk up to 4096 pools, i.e. every pre-AgentX bucket, so their graphs are unchanged)


def compact_pools(poolsel):
    """Pool mask [B, P] bool (<= 512 per row) -> (sel [B, 512] int32 selected pool ids in ascending order, -1 after the
    row's last one; n_sel [B] int32). nkilib `find_nonzero_indices` (GpSimd nonzero_with_count; the subkernel the
    prefill MoE mapping runs) on the [P, B] float mask, called as prefill calls it (col_start_id 0, n_cols); P is
    padded to a multiple of 128 and B to an even count with zero (unselected) entries. P up to COMPACT_CHUNK is one
    chunk (the pre-AgentX call); a longer P (AgentX contexts, up to 65536 pools) runs in chunks of COMPACT_CHUNK (P
    padded to a multiple of it), the subkernel's own chunked form with running per-column offsets."""
    if _COMPACT_OVERRIDE is not None:  # test hook (`use_compact`)
        return _COMPACT_OVERRIDE(poolsel)
    if _NONZERO is None:
        raise RuntimeError("compact_pools needs nkilib find_nonzero_indices (nki / libtorch_neuronx_lite missing)")
    B, P = poolsel.shape
    Pp, Be = -(-P // 128) * 128, B + B % 2
    chunk = Pp
    if Pp > COMPACT_CHUNK:
        Pp = -(-P // COMPACT_CHUNK) * COMPACT_CHUNK
        chunk = COMPACT_CHUNK
    mask = poolsel.t().to(torch.float32).contiguous()  # [P, B]
    if (Pp, Be) != (P, B):
        mask = F.pad(mask, (0, Be - B, 0, Pp - P))
    zero = torch.zeros(1, dtype=torch.int32, device=poolsel.device)
    idx, cnt = _NONZERO[DECODE_PROGS](input_tensor=mask, col_start_id=zero, n_cols=Be, chunk_size=chunk)
    sel = idx[:B, :min(Pp, TOPK_POOLS)]
    if sel.shape[1] < TOPK_POOLS:
        sel = F.pad(sel, (0, TOPK_POOLS - sel.shape[1]), value=-1)
    return sel, cnt[:B]


def decode_kernel_args(q_lat, lat, slots, sel, pos):
    """The decode kernel's inputs for q_lat [B, Hl, 512] bf16 (scaled), the post-write cache lat [S, Cmax, 512], slots /
    pos [B] int32 and the compacted selection sel [B, 512] (`compact_pools`; B even, (B / 2) * Hl <= 128):

        q_lat     [B, Hl, 512] bf16
        lat_rows  [S * Cmax/4, 2048] bf16   lat.view(...): the cache itself (no copy)
        idxT      [128, B * 4] int32        idxT[p, 4 b + g] = slot_b * Cmax/4 + sel[b, 128 g + p], an entry past the
                                            row's selection -> slot_b * Cmax/4 (pool 0 of the row's slot: a valid row)
        orow      [1, B] int32              slot_b * Cmax/4 + min((pos_b + 1) // 4, Cmax/4 - 1): the open pool
        bias      [128, B * 5] fp32         0 (key kept) / -1e30 (dropped): [p, 5 b + g] entry 128 g + p selected;
                                            [p, 5 b + 4] tail partition p = 4 b' + i kept iff b' is row b's index in
                                            its program (b mod B / 2) and i < (pos_b + 1) % 4
    Every gathered row id is clamped into [0, S * Cmax/4) (the kernel's DMAs run with oob_mode error). Bookkeeping in
    fp32 (exact: every value < 2^24; integer compares are slow on device, moe.md)."""
    B = q_lat.shape[0]
    S, Cmax, R = lat.shape
    P4 = Cmax // KPOOL
    f32 = torch.float32
    dev = q_lat.device
    last = float(S * P4 - 1)
    base = slots.to(f32) * P4  # [B]
    self_ = sel.to(f32)
    rows = torch.where(self_ >= 0, base[:, None] + self_, base[:, None]).clamp(0.0, last)  # [B, 512]
    idxT = rows.view(B, DECODE_TILES, 128).permute(2, 0, 1).reshape(128, B * DECODE_TILES).to(torch.int32)
    posf = pos.to(f32)
    opool = torch.floor((posf + 1) / KPOOL).clamp(0.0, P4 - 1.0)
    orow = (base + opool).clamp(0.0, last).to(torch.int32).view(1, B)
    neg = torch.full((), _NEG, dtype=f32, device=dev)
    zero = torch.zeros((), dtype=f32, device=dev)
    keep = torch.where(self_ >= 0, zero, neg).view(B, DECODE_TILES, 128).permute(2, 0, 1)  # [128, B, 4]
    cnt = (posf + 1) - KPOOL * torch.floor((posf + 1) / KPOOL)  # (pos + 1) % 4, the open pool's visible tokens
    Bp = B // DECODE_PROGS
    pp = torch.arange(128, device=dev, dtype=f32)[:, None]  # tail partition 4 b' + i
    owner = torch.floor(pp / KPOOL)  # b'
    tok = pp - KPOOL * owner  # i
    local = (torch.arange(B, device=dev, dtype=f32) % Bp)[None, :]
    tail = torch.where((owner == local) & (tok < cnt[None, :]) & (pp < KPOOL * Bp), zero, neg)  # [128, B]
    bias = torch.cat([keep, tail.unsqueeze(-1)], 2).reshape(128, B * (DECODE_TILES + 1))
    return (q_lat.contiguous(), lat.view(S * P4, KPOOL * R), idxT.contiguous(), orow, bias.contiguous())


def _decode_attn(q_lat, lat, slots, sel, pos):
    args = decode_kernel_args(q_lat, lat, slots, sel, pos)
    if _DECODE_ATTN_OVERRIDE is not None:
        return _DECODE_ATTN_OVERRIDE(*args)
    if _DECODE_ATTN is None:
        raise RuntimeError("mla_attention_decode needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _DECODE_ATTN[DECODE_PROGS](*args)


def mla_attention_decode(q, w, lat, slots, poolsel, pos):
    """Decode (T == 1) absorbed MLA over each row's selection (round 8 default): q [B, 1, Hl, 256] bf16, lat the
    post-write cache [S, Cmax, 512], slots [B] int32, poolsel [B, 1, P] bool (`select_pools`), pos [B, 1] int32 ->
    [B, 1, Hl, 256]. q_lat = (q @ W_uk) * 1/16 (bf16, as `mla_attention`); the selection is compacted (`compact_pools`)
    and the NKI kernel attends over the selected pools x4 + the open pool's tokens <= pos (fp32 statistics, P in
    bf16, o_lat normalised in fp32 and rounded once); o_lat @ W_uv^T. An odd B gets one padded row (slot 0, pos 0); B
    above DECODE_MAX_ROWS runs in static chunks of DECODE_MAX_ROWS rows."""
    B, T, Hl, _ = q.shape
    assert T == 1, "mla_attention_decode is the decode (T == 1) path"
    q_lat = torch.einsum("bhd,hdr->bhr", q.view(B, Hl, QK_DIM), w["w_uk"]) * SCALE  # [B, Hl, 512] bf16
    p1 = pos.view(B)
    sel, _ = compact_pools(poolsel.view(B, -1))
    if B % 2:
        q_lat = torch.cat([q_lat, q_lat.new_zeros(1, Hl, KV_LORA)])
        slots, p1 = F.pad(slots, (0, 1)), F.pad(p1, (0, 1))
        sel = torch.cat([sel, sel.new_full((1, TOPK_POOLS), -1)])
    outs = []
    for i in range(0, q_lat.shape[0], DECODE_MAX_ROWS):
        j = min(q_lat.shape[0], i + DECODE_MAX_ROWS)
        outs.append(_decode_attn(q_lat[i:j], lat, slots[i:j], sel[i:j], p1[i:j]))
    o_lat = (outs[0] if len(outs) == 1 else torch.cat(outs))[:B]
    return torch.einsum("bhr,hvr->bhv", o_lat, w["w_uv"]).view(B, 1, Hl, V_DIM)


def mla_attention_decode_front(q, w, lat, pk, slots, pos, qf, wf, C: int, debug: bool = False, kernel=None):
    """Decode (T == 1) with the NKI front (round 14 default): q [B, 1, Hl, 256] bf16, lat / pk the post-write caches
    [S, Cmax, 512] / [S, Cmax/4, 128], slots / pos [B] int32, qf [B, 32, 128] / wf [B, 1, 32] fp32 (`score_operands`), C
    the static context bucket -> (o [B, 1, Hl, 256], (scores [B, C/4] fp32, sel [B, C/4] fp32) or None).
    Per chunk of <= DECODE_MAX_ROWS rows the front kernel `dsa_front_nki.dsa_front_tkg` (pk read, scores, exact top-512,
    compaction) builds round 8's attention arguments (idxT, orow, bias) on device and `dsa_decode_nki.dsa_decode_tkg`
    attends: no torch scores, selection, compaction or bookkeeping between `project` and the attention kernel. The same
    q_lat / W_uv math as `mla_attention_decode`; an odd B gets one padded row (slot 0, pos 0, zero operands) and B above
    DECODE_MAX_ROWS runs in static chunks, as there. kernel: another `wrap_nki` caller with the attention kernel's
    signature (`decode_iso_kernel()`), else the production kernel."""
    B, T, Hl, _ = q.shape
    assert T == 1, "mla_attention_decode_front is the decode (T == 1) path"
    q_lat = torch.einsum("bhd,hdr->bhr", q.view(B, Hl, QK_DIM), w["w_uk"]) * SCALE  # [B, Hl, 512] bf16
    p1 = pos.view(B)
    qf, wf = qf.view(B, IDX_HEADS, IDX_DIM), wf.view(B, IDX_HEADS)
    if B % 2:
        q_lat = torch.cat([q_lat, q_lat.new_zeros(1, Hl, KV_LORA)])
        slots, p1 = F.pad(slots, (0, 1)), F.pad(p1, (0, 1))
        qf, wf = torch.cat([qf, qf.new_zeros(1, IDX_HEADS, IDX_DIM)]), torch.cat([wf, wf.new_zeros(1, IDX_HEADS)])
    S, Cmax, R = lat.shape
    lat_rows = lat.view(S * (Cmax // KPOOL), KPOOL * R)  # the caches themselves (no copy)
    pk_rows = pk.view(pk.shape[0], pk.shape[1] * IDX_DIM)
    outs, dbg = [], []
    for i in range(0, q_lat.shape[0], DECODE_MAX_ROWS):
        j = min(q_lat.shape[0], i + DECODE_MAX_ROWS)
        res = _front(qf[i:j], wf[i:j], pk_rows, slots[i:j], p1[i:j], C // KPOOL, debug)
        idxT, orow, bias = res[0], res[1], res[2]
        args = (q_lat[i:j].contiguous(), lat_rows, idxT, orow, bias)
        if _DECODE_ATTN_OVERRIDE is not None:
            outs.append(_DECODE_ATTN_OVERRIDE(*args))
        elif kernel is not None:
            outs.append(kernel[DECODE_PROGS](*args))
        elif _DECODE_ATTN is None:
            raise RuntimeError("mla_attention_decode needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            outs.append(_DECODE_ATTN[DECODE_PROGS](*args))
        if debug:
            dbg.append(res[3:5])
    o_lat = (outs[0] if len(outs) == 1 else torch.cat(outs))[:B]
    o = torch.einsum("bhr,hvr->bhv", o_lat, w["w_uv"]).view(B, 1, Hl, V_DIM)
    if not debug:
        return o, None
    cat = lambda k: (dbg[0][k] if len(dbg) == 1 else torch.cat([d[k] for d in dbg]))[:B]  # noqa: E731
    return o, (cat(0), cat(1))


# ----------------------------------------------------------------------------- NKI prefill attention (plan 6)
PREFILL_PROGS = 2  # LNC2 programs of the prefill attention kernel
PREFILL_VEC_BIAS = 1  # dsa_prefill_attn's vec_bias: 1 = VectorE adds the bias (perf-sim 4.43 vs 4.89 ms at C 8192)
PREFILL_SELECT = "torch"  # the prefill selection under attn "nki_prefill": "torch" (`select_pools` + `token_bias`,
#   default: j75 measured the whole op at 18.46 ms vs 23.91 ms with "nki" at T 4096 / C 8192, although the kernel alone
#   is 1.98 vs 7.09 ms) | "nki" (`prefill_select_bias`, one kernel from the scores to the token bias, the same bias)


def _make_prefill_kernel(name: str = "dsa_prefill_attn"):
    """The NKI prefill attention (plan 6, `dsa_prefill_nki.<name>`) as a `wrap_nki` caller, built at import time; None
    on a CPU-only host without nki / libtorch_neuronx_lite (attn "nki" at T > 1 then raises)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import dsa_prefill_nki
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(dsa_prefill_nki, name)))


_PREFILL_ATTN = _make_prefill_kernel()
_PREFILL_ATTN_POOLED = _make_prefill_kernel("dsa_prefill_attn_pooled")  # iteration 2: the bias built in-kernel
PREFILL_POOLED = 1  # 1: pass the pool selection [T, C/4] + aux and let the kernel build the token bias (no [T, C]
#   token mask / bias in torch: j49 token_mask 2.96 ms at C 8192); 0: torch `token_bias` [T, C] (the j75 form)
_PREFILL_ATTN_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_prefill_kernel)


def _make_prefill_select():
    """The NKI prefill selection (plan 6, `dsa_prefill_nki.dsa_prefill_select`: exact top-512 + token bias) as a
    `wrap_nki` caller; None without nki / libtorch_neuronx_lite."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_nki import dsa_prefill_select
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_select))


_PREFILL_SELECT = _make_prefill_select()
_PREFILL_SELECT_OVERRIDE = None  # test hook (see use_prefill_select)


def use_prefill_select(fn):
    """Route `prefill_select_bias` to `fn(sc, aux, n_ctx=C) -> bias [T, C] bf16`; None restores the NKI kernel."""
    global _PREFILL_SELECT_OVERRIDE
    prev, _PREFILL_SELECT_OVERRIDE = _PREFILL_SELECT_OVERRIDE, fn
    return prev


def prefill_select_aux(pos):
    """pos [B, T] int32 -> [B, T, 4] fp32: (nvis = (pos + 1) // 4, cnt = (pos + 1) % 4, nvis <= 512, 0), exact."""
    p1 = (pos + 1).to(torch.float32)
    nvis = torch.floor(p1 / KPOOL)
    cnt = p1 - KPOOL * nvis
    small = (nvis <= TOPK_POOLS).to(torch.float32)
    return torch.stack([nvis, cnt, small, torch.zeros_like(p1)], -1)


def prefill_select_pools(sc, pos, C: int):
    """The NKI prefill selection as the pool mask: sc [B, T, C/4] fp32, pos [B, T] -> [B, T, C/4] bf16 0 / 1, bitwise
    `select_pools(sc, pos)` (iteration 2: the input of `dsa_prefill_attn_pooled`)."""
    B, T, P = sc.shape
    aux = prefill_select_aux(pos)
    if _PREFILL_SELECT is None:
        raise RuntimeError("prefill_select_pools needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    outs = [_PREFILL_SELECT[PREFILL_PROGS](sc[b].contiguous(), aux[b].contiguous(), n_ctx=C, pooled_out=1)
            for b in range(B)]
    return torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)


def prefill_select_bias(sc, pos, C: int):
    """The NKI prefill selection: sc [B, T, C/4] fp32 (`scores`), pos [B, T] -> bias [B, T, C] bf16, bitwise
    `token_bias(select_pools(sc, pos), pos, C)` (plan 6). One kernel call per row group."""
    B, T, P = sc.shape
    aux = prefill_select_aux(pos)
    outs = []
    for b in range(B):
        args = (sc[b].contiguous(), aux[b].contiguous())
        if _PREFILL_SELECT_OVERRIDE is not None:
            outs.append(_PREFILL_SELECT_OVERRIDE(*args, n_ctx=C))
        elif _PREFILL_SELECT is None:
            raise RuntimeError("prefill_select_bias needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            outs.append(_PREFILL_SELECT[PREFILL_PROGS](*args, n_ctx=C))
    return torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)


PREFILL_FRONT = "nki"  # plan 14: the prefill indexer front under attn "nki_prefill", select "radix": "nki" (default:
#   `prefill_front`, one kernel from the score operands to the pool mask: scores in SBUF, exact top-512, the visible
#   pool cap per 128-row block) | "torch" (the retained `scores` + `select_pools`, the control and the reference)


def _make_prefill_front():
    """The NKI prefill front (plan 14, `dsa_prefill_nki.dsa_prefill_front`) as a `wrap_nki` caller; None without nki /
    libtorch_neuronx_lite (PREFILL_FRONT "nki" then raises: there is no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_nki import dsa_prefill_front
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_front))


_PREFILL_FRONT = _make_prefill_front()
_PREFILL_FRONT_OVERRIDE = None  # test hook (see use_prefill_front)


def use_prefill_front(fn):
    """Route `prefill_front` to `fn(qf, wf, pkc, aux, n_ctx=C, start_max=..., debug=0|1) -> sel [T, C/4] bf16` (+ scores
    [T, C/4] fp32 when debug) (tests: a CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the
    previous override."""
    global _PREFILL_FRONT_OVERRIDE
    prev, _PREFILL_FRONT_OVERRIDE = _PREFILL_FRONT_OVERRIDE, fn
    return prev


def prefill_front(q_idx, wts, pkc, pos, C: int, start_max: int, debug: bool = False):
    """The prefill indexer front as one NKI kernel per row group (plan 14): q_idx [B, T, 32, 128], wts [B, T, 32] fp32,
    pkc [B, C/4, 128] fp32, pos [B, T] -> (sel [B, T, C/4] bf16 0 / 1, scores [B, T, C/4] fp32 or None). The kernel
    takes `score_operands` (the operands `scores` feeds its matmul) and returns the exact top-512 selection of its own
    fp32 scores (`select_pools` of them, bitwise); with debug also those scores (invisible pools above the row block's
    cap read 0)."""
    B, T = q_idx.shape[:2]
    qf, wf = score_operands(q_idx, wts, 0, T)
    aux = prefill_select_aux(pos)
    sels, scs = [], []
    for b in range(B):
        args = (qf[b].contiguous(), wf[b].contiguous(), pkc[b].contiguous(), aux[b].contiguous())
        kw = dict(n_ctx=C, start_max=start_max, debug=int(debug))
        if _PREFILL_FRONT_OVERRIDE is not None:
            r = _PREFILL_FRONT_OVERRIDE(*args, **kw)
        elif _PREFILL_FRONT is None:
            raise RuntimeError("prefill_front needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            r = _PREFILL_FRONT[PREFILL_PROGS](*args, **kw)
        sels.append(r[0] if debug else r)
        if debug:
            scs.append(r[1])
    sel = torch.stack(sels) if B > 1 else sels[0].unsqueeze(0)
    sc = (torch.stack(scs) if B > 1 else scs[0].unsqueeze(0)) if debug else None
    return sel, sc


PREFILL_FRONT_SPLIT = True  # plan 17: with the fused front at prefill, when the caller passes `own_rows` and
#   `mask_gather` (the engine's DSA attention region), each TP rank runs the front on its own interleaved 128-row blocks
#   (`split_rows`) and the pool mask is all-gathered over the TP group (`prefill_front_split`); False: every rank runs
#   the front on all T rows (plan 14's region, the control)
PREFILL_SPLIT_ARM = "AB"  # "AB" (default): project idx_wq for the own rows only (`project(idx_rows=...)`): on device
#   (j40) the mask and the scores are bitwise plan 14's on every rank (the GEMM -> fp32 upcast stays fused, as in plan
#   14's graph) | "A": gather the own rows of the bf16 q_idx (the gather materialises q_idx in bf16, which plan 14's
#   fused fp32 operand never is: scores 1.7e-3 rel, masks of 2229 / 675 of 4096 rows differ at C 8192 / 4096 on j40)
PREFILL_SPLIT_U8 = 1  # 1: the mask leaves the kernel as uint8 and is gathered as bf16 pairs (half the bytes); 0: bf16
SPLIT_BLOCK = 128  # rows per interleaved block (the kernel's row block)


def split_ok(T: int, tp: int) -> bool:
    """Chunks the TP row split takes: T a multiple of tp 128-row blocks (every rank the same number of blocks)."""
    return tp > 1 and T % (SPLIT_BLOCK * tp) == 0


def split_rows(T: int, tp: int, rank: int) -> list[int]:
    """Plan 17: the chunk rows of TP rank `rank`: local block k is chunk block k * tp + rank (interleaved, so the causal
    work is balanced and the kernel's static bounds are rank-invariant), [T / tp] ascending."""
    assert split_ok(T, tp), (T, tp)
    return [(k * tp + rank) * SPLIT_BLOCK + i for k in range(T // (SPLIT_BLOCK * tp)) for i in range(SPLIT_BLOCK)]


def split_unpermute(g, tp: int):
    """The gathered per-rank rows [tp * n, ...] (rank, local block, row) -> chunk order [tp * n, ...] (block k * tp + r
    at k * tp + r): a copy."""
    n = g.shape[0] // tp
    nk = n // SPLIT_BLOCK
    rest = tuple(g.shape[1:])
    return g.view(tp, nk, SPLIT_BLOCK, *rest).transpose(0, 1).reshape(tp * n, *rest)


# glm-agentx-uc-c32 plan 1: a chunk of fewer than tp whole 128-row blocks (T 512 at TP 8: `split_ok` fails) whose
# front builds the row-packed union mask (`union_t_on(C)`) gives each TP rank ONE whole block, block rank % (T / 128)
# (`block_dup_rows`; ranks r and r + T / 128 compute the same block bit for bit), instead of the strided row split
# (rank r: rows r, r + tp, ...). Whole blocks take PR #117's fused row-packed front (`front_long_t_ok`: nr 128, the
# T 1024 / TP 8 layout) and the row-packed union attention (`union_t_attn` / `cp_segmented_attn(sel_t=...)`) instead
# of the strided rows' pool-packed mask + PR #67's per-block `arena_union_prep`. The all-gather then holds tp slabs, of
# which `arena_forward` / `_cp_prefill_segmented` keep the first T / 128 (blocks 0 .. T / 128 - 1, chunk order: row_tp
# 1). With the union form off (PREFILL_UNION False: tests and benches only) the engine keeps the strided rows.
# PREFILL_BLOCK_DUP False: the strided rows everywhere, the A/B control of bench/t512_union.py's "old" arm (= 629d74a
# with the union form on); no profile or environment sets it.
PREFILL_BLOCK_DUP = True


def block_dup_ok(T: int, tp: int) -> bool:
    """Chunks the duplicated whole-block split serves: 0 < T / 128 < tp whole blocks with T / 128 dividing tp (every
    rank one block, every block on tp / (T / 128) ranks), PREFILL_BLOCK_DUP on."""
    nb = T // SPLIT_BLOCK
    return PREFILL_BLOCK_DUP and tp > 1 and T % SPLIT_BLOCK == 0 and 0 < nb < tp and tp % nb == 0


def block_dup_rows(T: int, tp: int, rank: int) -> list[int]:
    """The chunk rows of TP rank `rank` in the duplicated whole-block split: block rank % (T / 128), [128] ascending
    (= `split_rows(T, T / 128, rank % (T / 128))`)."""
    assert block_dup_ok(T, tp), (T, tp)
    nb = T // SPLIT_BLOCK
    return split_rows(T, nb, rank % nb)


def _gather_own(t, mask_gather, n_keep: int):
    """The TP all-gather of the own rows' mask payload t ([n, ...], rank order along dim 0) -> (gathered [n_keep, ...],
    dup): with the duplicated whole-block split (`block_dup_rows`: the gather is longer than the chunk's n_keep rows)
    the first n_keep rows, i.e. ranks 0 .. T / 128 - 1 = chunk blocks 0 .. T / 128 - 1 in chunk order; else all (a
    static shape test: no slice where the gather is exactly the chunk)."""
    g = mask_gather(t)
    dup = g.shape[0] > n_keep
    return (g[:n_keep] if dup else g), dup


def prefill_front_split(q_idx, wts, pkc, pos, C: int, start_max: int, T: int, mask_gather, debug: bool = False):
    """Plan 17: this TP rank's share of the prefill front, then the TP all-gather. q_idx [1, n, 32, 128] / wts [1, n,
    32] / pos [1, n] of the rank's own rows (`split_rows` order, n = T / tp), pkc [1, C/4, 128] fp32; mask_gather(t
    [n, m]) -> [tp * n, m] (rank order) -> (sel [1, T, C/4] bf16 0 / 1 in chunk order, scores [1, T, C/4] fp32 or
    None). The kernel runs with slot_stride = tp (rank-invariant bounds) and returns the mask of the own rows, bitwise
    those rows of `prefill_front` on the whole chunk; the gather and the un-permute are copies."""
    n = q_idx.shape[1]
    tp = T // n
    assert tp * n == T and n % SPLIT_BLOCK == 0, (T, n)
    P = C // KPOOL
    qf, wf = score_operands(q_idx, wts, 0, n)
    aux = prefill_select_aux(pos)
    args = (qf[0].contiguous(), wf[0].contiguous(), pkc[0].contiguous(), aux[0].contiguous())
    u8 = int(PREFILL_SPLIT_U8)
    kw = dict(n_ctx=C, start_max=start_max, debug=int(debug), slot_stride=tp, u8=u8)
    if _PREFILL_FRONT_OVERRIDE is not None:
        r = _PREFILL_FRONT_OVERRIDE(*args, **kw)
    elif _PREFILL_FRONT is None:
        raise RuntimeError("prefill_front_split needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    else:
        r = _PREFILL_FRONT[PREFILL_PROGS](*args, **kw)
    sel_own = r[0] if debug else r  # [n, P] uint8 | bf16
    if u8:  # gather the bytes as bf16 pairs (P even): a pure copy
        g = mask_gather(sel_own.view(torch.bfloat16)).view(torch.uint8)
    else:
        g = mask_gather(sel_own)
    sel = split_unpermute(g.view(T, P), tp)
    if u8:
        sel = sel.to(torch.bfloat16)
    sc = split_unpermute(mask_gather(r[1]).view(T, P), tp).unsqueeze(0) if debug else None
    return sel.unsqueeze(0), sc


def use_prefill_kernel(fn):
    """Route `mla_attention_prefill` to `fn(q_lat, latT, lat, bias, start_max=...) -> o_lat [T, Hl, 512] bf16` (tests:
    a CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _PREFILL_ATTN_OVERRIDE
    prev, _PREFILL_ATTN_OVERRIDE = _PREFILL_ATTN_OVERRIDE, fn
    return prev


def prefill_kernel_ok(T: int, C: int) -> bool:
    """Shapes the NKI prefill attention takes: T a multiple of 128 (> 1), C a multiple of 512."""
    return T > 1 and T % 128 == 0 and C % 512 == 0 and C >= T


def prefill_start_max(T: int, C: int, Cmax: int) -> int:
    """A static upper bound of a prefill chunk's start for the kernel's key-tile skipping: C - T below the largest
    bucket (the engine picks C >= start + T there: `EngineConfig.prefill_shape`), else C - 1 (at C == Cmax a chunk may
    run past C with padded rows; no skipping)."""
    return C - T if C < Cmax else C - 1


def token_bias(poolsel, pos, C: int):
    """pool mask [B, T, C/4] -> additive bias [B, T, C] bf16: 0 where `token_mask` keeps the token, -1e30 elsewhere."""
    tm = token_mask(poolsel, pos, C)
    zero = torch.zeros((), dtype=torch.bfloat16, device=poolsel.device)
    neg = torch.full((), _NEG, dtype=torch.bfloat16, device=poolsel.device)
    return torch.where(tm, zero, neg)


def prefill_kernel_args(q, w, lat, slots, poolsel, pos, C: int, bias=None):
    """The kernel's inputs per row group b: (q_lat [B, T, Hl, 512] bf16 (scaled, as `mla_attention`), latT [B, 512, C],
    lat_ctx [B, C, 512] (`read_ctx`), bias [B, T, C] bf16 (`token_bias`, unless given))."""
    q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE
    lat_ctx = read_ctx(lat, slots, C)
    if bias is None:
        bias = token_bias(poolsel, pos, C)
    return q_lat, lat_ctx.transpose(1, 2).contiguous(), lat_ctx, bias


def mla_attention_prefill(q, w, lat, slots, poolsel, pos, C: int, bias=None):
    """Prefill (T > 1) absorbed MLA with the NKI kernel (plan 6): q [B, T, Hl, 256] bf16, lat the post-write cache
    [S, Cmax, 512], slots [B] int32, poolsel [B, T, C/4] bool (`select_pools`), pos [B, T] int32 -> [B, T, Hl, 256].
    The same token set and math as `mla_attention` with `token_mask` (fp32 logits and statistics, P in bf16, the output
    normalised in fp32 and rounded once to bf16); o_lat @ W_uv^T. One kernel call per row group."""
    B, T, Hl, _ = q.shape
    sm = prefill_start_max(T, C, lat.shape[1])
    if bias is None and PREFILL_POOLED and _PREFILL_ATTN_OVERRIDE is None and _PREFILL_ATTN_POOLED is not None:
        q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE
        lat_ctx = read_ctx(lat, slots, C)
        latT = lat_ctx.transpose(1, 2).contiguous()
        sel = poolsel if poolsel.dtype == torch.bfloat16 else poolsel.to(torch.bfloat16)
        aux = prefill_select_aux(pos)
        outs = [_PREFILL_ATTN_POOLED[PREFILL_PROGS](q_lat[b].contiguous(), latT[b], lat_ctx[b].contiguous(),
                                                    sel[b].contiguous(), aux[b].contiguous(), start_max=sm,
                                                    vec_bias=PREFILL_VEC_BIAS) for b in range(B)]
        o_lat = torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)
        return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])
    if poolsel is not None and poolsel.dtype != torch.bool:  # the plan-14 front's bf16 0 / 1 mask
        poolsel = poolsel > 0
    q_lat, latT, lat_ctx, bias = prefill_kernel_args(q, w, lat, slots, poolsel, pos, C, bias)
    outs = []
    for b in range(B):
        args = (q_lat[b].contiguous(), latT[b], lat_ctx[b].contiguous(), bias[b].contiguous())
        if _PREFILL_ATTN_OVERRIDE is not None:
            outs.append(_PREFILL_ATTN_OVERRIDE(*args, start_max=sm))
        elif _PREFILL_ATTN is None:
            raise RuntimeError("mla_attention_prefill needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            outs.append(_PREFILL_ATTN[PREFILL_PROGS](*args, start_max=sm, vec_bias=PREFILL_VEC_BIAS))
    o_lat = torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)
    return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])


# ----------------------------------------------------------------------------- the op
def dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C: int, select: str = "radix", attn: str = "auto",
                debug: bool = False, pk=None, front: str = "auto", own_rows=None, mask_gather=None,
                decode_kernel=None):
    """One DSA step on one TP rank.

    x [B, T, 4096] bf16; w = shard_dsa(...) on device; lat/ik/ig caches [S, Cmax, 512|128|128] bf16 (mutated in
    place); slots/start/n_valid int32 [B]; C static context bucket (multiple of 4, C >= start + T, C <= Cmax).
    Returns this rank's o_proj partial [B, T, 4096] fp32 (round 13: kept fp32 at the source; the sum over the TP group
    = the layer's attention output).
    select: "radix" (default) | "topk" (k-th score method; identical selections). attn: "auto" (default, round 8:
    decode T == 1 -> "nki"; plan 6: prefill T > 1 -> "nki_prefill" when T % 128 == 0 and C % 512 == 0, else "dense") |
    "nki_prefill" (plan 6: `mla_attention_prefill`, the NKI flash kernel over cache[:C] with the selection as an
    additive bias) | "dense" (masked attention over cache[:C] at every T: the control, the pre-plan-6 prefill) | "nki" (decode only: `mla_attention_decode`, the NKI kernel over the gathered selection) | "sparse"
    (torch gathers of the selected pools; exact but 7-30x slower on device, dsa.md).
    pk: the pooled-key cache [S, Cmax/4, 128] fp32 or bf16 (plan 6, PK_BF16; mutated in place) or None (recompute only, the pre-round-3 op).
    With pk, decode (T == 1) pools only each row's own pool pos // 4 (after the token write), stores it in pk and
    scores against pk[slots, :C/4]; prefill (T > 1) recomputes the pooled keys over [:C] as before and stores all
    C/4 of them in pk[slot]. Scores, selection, masks and attention are otherwise unchanged.
    front (round 14): "auto" (default: "nki" for decode T == 1 with pk and the NKI attention, else "torch") | "nki" (the
    NKI decode front: after the shared torch prefix (projections, the three cache writes, the own-pool pk write) one
    kernel reads pk[slots, :C/4], scores, selects the exact top 512 and builds the attention kernel's gather list;
    `mla_attention_decode_front`) | "torch" (today's torch scores / select_pools / compaction, the reference).
    Plan 14: at prefill (attn "nki_prefill", select "radix") front "auto" runs the fused NKI prefill front
    (`prefill_front`: scores + exact top-512 -> the pool mask in one kernel) when PREFILL_FRONT == "nki" (default);
    front="torch" keeps the retained torch `scores` + `select_pools` (the control).
    Plan 17: own_rows (int32 [T / tp], `split_rows` of this TP rank) and mask_gather (the TP all-gather along dim 0)
    from the engine's prefill DSA region: with the fused front and PREFILL_FRONT_SPLIT, the front runs on the own rows
    only and the pool mask is gathered (`prefill_front_split`); the attention is unchanged. Ignored otherwise.
    decode_kernel: the attention kernel of the NKI decode front path (`mla_attention_decode_front`'s kernel; the latency
    layout passes `decode_iso_kernel()` at R > 1 rows); None = the production kernel. Ignored on every other path.
    With debug=True returns a dict with `y`, `scores` [B,T,C/4], `poolsel` [B,T,C/4] too.
    """
    B, T, D = x.shape
    assert C % KPOOL == 0 and C <= lat.shape[1]
    mode = ("nki" if T == 1 else "dense") if attn == "auto" else attn
    if attn == "auto" and mode == "dense" and prefill_kernel_ok(T, C):
        mode = "nki_prefill"  # plan 6: the NKI prefill attention for every served prefill shape
    fused = (front == "auto" and mode == "nki_prefill" and select == "radix" and PREFILL_FRONT == "nki"
             and bool(PREFILL_POOLED))
    split = (fused and PREFILL_FRONT_SPLIT and own_rows is not None and mask_gather is not None and B == 1
             and own_rows.shape[0] * (T // own_rows.shape[0]) == T and split_ok(T, T // own_rows.shape[0]))
    idx_rows = own_rows if split and PREFILL_SPLIT_ARM == "AB" else None
    x2 = x.reshape(B * T, D)
    q, latent, q_idx, k_i, g_i, wts = project(x2, w) if idx_rows is None else project(x2, w, idx_rows)
    Hl = q.shape[1]
    cache_write(lat, slots, start, n_valid, latent.view(B, T, KV_LORA))
    cache_write(ik, slots, start, n_valid, k_i.view(B, T, IDX_DIM))
    cache_write(ig, slots, start, n_valid, g_i.view(B, T, IDX_DIM))
    if mode == "nki" and T != 1:
        raise ValueError(f"attn='nki' is the decode (T == 1) path, got T={T}")
    if mode == "nki_prefill" and not prefill_kernel_ok(T, C):
        raise ValueError(f"attn='nki_prefill' needs T % 128 == 0 and C % 512 == 0, got T={T}, C={C}")
    fmode = ("nki" if T == 1 and mode == "nki" and pk is not None else "torch") if front == "auto" else front
    if fmode == "nki":
        if T != 1 or mode != "nki" or pk is None:
            raise ValueError(f"front='nki' is the decode path with pk and attn 'nki' (T={T}, attn={attn!r})")
        assert pk.shape[1] * KPOOL == lat.shape[1] and pk.dtype in _PK_DTYPES, (tuple(pk.shape), pk.dtype)
        ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))  # padded rows / idle groups -> scratch slot 0
        j, own = own_pool_keys(ik, ig, ws, start, w["idx_ape"])
        pk_write(pk, ws, j.view(B, 1), own.view(B, 1, IDX_DIM))
        qf, wf = score_operands(q_idx.view(B, T, IDX_HEADS, IDX_DIM), wts.view(B, T, IDX_HEADS), 0, 1,
                                pk.dtype == torch.bfloat16)
        o, dbg = mla_attention_decode_front(q.view(B, T, Hl, QK_DIM), w, lat, pk, slots, start, qf, wf, C, debug,
                                            kernel=decode_kernel)
        y = lin(o.reshape(B * T, Hl * V_DIM), w["o"]).float().view(B, T, HIDDEN)
        if debug:
            return {"y": y, "scores": dbg[0].view(B, T, -1), "poolsel": dbg[1].view(B, T, -1) > 0}
        return y
    if fmode != "torch":
        raise ValueError(front)
    lat_ctx = read_ctx(lat, slots, C) if mode == "dense" else None  # decode (nki): no dense lat[slots][:, :C] read
    if pk is None:
        pkc = pool_keys(read_ctx(ik, slots, C), read_ctx(ig, slots, C), w["idx_ape"])
    else:
        assert pk.shape[1] * KPOOL == lat.shape[1] and pk.dtype in _PK_DTYPES, (tuple(pk.shape), pk.dtype)
        ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))  # padded rows / idle groups -> scratch slot 0
        if T == 1:  # decode: write the own pool, read the cached ones
            j, own = own_pool_keys(ik, ig, ws, start, w["idx_ape"])
            pk_write(pk, ws, j.view(B, 1), own.view(B, 1, IDX_DIM))
            pkc = read_ctx(pk, slots, C // KPOOL)
        else:  # prefill: recompute over [:C] (as before) and store every pool of the context bucket
            pkc = pool_keys(read_ctx(ik, slots, C), read_ctx(ig, slots, C), w["idx_ape"])
            jj = torch.arange(C // KPOOL, device=x.device, dtype=torch.int32)[None, :].expand(B, C // KPOOL)
            pk_write(pk, ws, jj, pkc)
    pos = start[:, None] + torch.arange(T, device=x.device, dtype=torch.int32)[None, :]  # [B, T]
    pbias = None
    # plan 14: the fused prefill front (front "auto"; front="torch" keeps the retained scores + select_pools)
    if split:  # plan 17: the front on this rank's rows, the mask all-gathered over the TP group
        qv = q_idx.view(B, -1, IDX_HEADS, IDX_DIM)
        if idx_rows is None:  # arm "A": the own rows of the full projection (byte-identical operands)
            qv = qv.index_select(1, own_rows)
        poolsel, sc = prefill_front_split(qv, wts.view(B, T, IDX_HEADS).index_select(1, own_rows), pkc,
                                          pos.index_select(1, own_rows), C, prefill_start_max(T, C, lat.shape[1]), T,
                                          mask_gather, debug)
        if debug:
            poolsel = poolsel > 0
    elif fused:  # one kernel from the score operands to the pool mask (bf16 0 / 1; the scores only under debug)
        poolsel, sc = prefill_front(q_idx.view(B, T, IDX_HEADS, IDX_DIM), wts.view(B, T, IDX_HEADS), pkc, pos, C,
                                    prefill_start_max(T, C, lat.shape[1]), debug)
        if debug:
            poolsel = poolsel > 0
    else:
        sc = scores(q_idx.view(B, T, IDX_HEADS, IDX_DIM), wts.view(B, T, IDX_HEADS), pkc)
    if fused:  # (split or not)
        pass
    elif mode == "nki_prefill" and select == "radix" and PREFILL_SELECT == "nki" and PREFILL_POOLED:
        poolsel = prefill_select_pools(sc, pos, C)  # iteration 2: the NKI selection as the pool mask (bf16 0 / 1)
        if debug:
            poolsel = poolsel > 0
    elif mode == "nki_prefill" and select == "radix" and PREFILL_SELECT == "nki":  # plan 6: the NKI selection -> token
        #   bias (bitwise the same set as select_pools + token_bias)
        pbias = prefill_select_bias(sc, pos, C)
        poolsel = pbias[..., KPOOL - 1::KPOOL] == 0 if debug else None  # a pool's last token is kept iff it is selected
    else:
        poolsel = select_pools(sc, pos, select)
    if mode == "dense":
        o = mla_attention(q.view(B, T, Hl, QK_DIM), w, lat_ctx, token_mask(poolsel, pos, C))
    elif mode == "nki":
        o = mla_attention_decode(q.view(B, T, Hl, QK_DIM), w, lat, slots, poolsel, pos)
    elif mode == "nki_prefill":
        o = mla_attention_prefill(q.view(B, T, Hl, QK_DIM), w, lat, slots, poolsel, pos, C, bias=pbias)
    elif mode == "sparse":
        o = mla_attention_sparse(q.view(B, T, Hl, QK_DIM), w, lat, slots, poolsel, pos, C)
    else:
        raise ValueError(attn)
    # round 13: the o_proj partial is kept fp32 at the source (`.float()` directly after the GEMM: neuronx-cc keeps
    # its output fp32, Tick 10); the TP reduce-scatter sums fp32 partials
    y = lin(o.reshape(B * T, Hl * V_DIM), w["o"]).float().view(B, T, HIDDEN)
    if debug:
        return {"y": y, "scores": sc, "poolsel": poolsel}
    return y


# ----------------------------------------------------------------------------- AgentX stage 0: the token arena
#
# Long contexts (up to 262,144 tokens; design study 001, stage 0). Per DSA layer and rank the caches are one shared
# token arena instead of [slots, Cmax] rows:
#   lat [NTOK, 512] bf16        the MLA latent of every live request's tokens; request r owns [base_r, base_r + len_r)
#   pk  [NTOK / 4, 128] bf16    the pooled indexer keys (PK_BF16): pool j of request r at base_r / 4 + j
#   rik / rig [S, RING, 128]    the indexer key / gate of each request slot's last RING positions (p at p % RING): the
#                               only per-token ik / ig kept (13.1 KB per token over 12 layers instead of 19.2 KB): a
#                               pool's 4 tokens are pooled into pk as soon as they are known, so ik / ig of complete
#                               pools are never read again
# Bases are multiples of ARENA_PAGE (2048 tokens = one prefill superblock); tokens [0, ARENA_SCRATCH) and pools
# [0, ARENA_SCRATCH / 4) take every padded row's writes (row index r of the call: r < 2048) and are never allocated.
# The scheduler (service/scheduler.py) owns the allocation; a request's region covers every position it can write.
#
# Numerics against `dsa_forward` (pk under PK_BF16): the same projections and cache values; decode is the same op
# (own-pool keys, scores on the bf16 pooled keys, exact top-512, the round-8 sparse attention kernel); prefill scores
# against the stored bf16 pooled keys (as decode does) instead of re-pooling [:C] in fp32, so a near-tie selection can
# differ from `dsa_forward`'s prefill; the selection is the exact top-512 of these scores either way. The indexer front
# is the torch one (`scores` + `select_pools`: exact, no SBUF bound on the context); the decode attention is
# `dsa_decode_nki.dsa_decode_tkg` over arena rows; the prefill attention `dsa_prefill_long_nki.dsa_prefill_attn_arena`
# reads the latent from the arena directly with a runtime trip count per 128-row block.
ARENA_PAGE = 2048  # allocation granule (tokens) = the prefill attention's superblock
ARENA_SCRATCH = 2048  # tokens [0, 2048) / pools [0, 512): the padded rows' write target, never allocated
RING = 8  # ik / ig ring entries per request slot: a call writes <= 4 consecutive positions of a request (the MTP k = 3
#   verify) and reads pools that start <= 3 positions earlier, so 8 entries never alias (position p at p % RING)


def new_arena(ntok: int, slots: int, device=None) -> dict:
    """Zeroed arena caches of one DSA layer: {lat [ntok, 512], pk [ntok / 4, 128], rik / rig [slots, RING, 128]} bf16."""
    assert ntok % ARENA_PAGE == 0 and ntok >= 2 * ARENA_PAGE, ntok
    z = lambda *s: torch.zeros(*s, dtype=torch.bfloat16, device=device)  # noqa: E731
    return {"lat": z(ntok, KV_LORA), "pk": z(ntok // KPOOL, IDX_DIM), "rik": z(slots, RING, IDX_DIM),
            "rig": z(slots, RING, IDX_DIM)}


def arena_bytes_per_token() -> int:
    """Arena bytes per token per DSA layer (lat + pk)."""
    return KV_LORA * 2 + IDX_DIM * 2 // KPOOL


def _row_ids(B: int, T: int, device):
    return torch.arange(B * T, device=device, dtype=torch.int32).view(B, T)


def arena_writes(lat, pk, rik, rig, slots, base, start, n_valid, latent, k_i, g_i, ape):
    """The step's cache writes: latent [B, T, 512] at lat[base + start + t] (row t < n_valid), the indexer key / gate
    into the slot's ring (decode T == 1: every row at its position; prefill B == 1: the chunk's last RING rows), and the
    pooled keys (decode: each row's own pool pos // 4 from the ring after the ring write; prefill: the chunk's pools
    from its own rows; chunk starts are multiples of 4). Padded rows / pools go to the scratch region (row r -> token r,
    pool r). In place; returns nothing."""
    B, T, _ = latent.shape
    assert B * T <= ARENA_SCRATCH, (B, T)
    dev = latent.device
    t = torch.arange(T, device=dev, dtype=torch.int32)
    valid = t[None, :] < n_valid[:, None]  # [B, T]
    pos = start[:, None] + t[None, :]
    rid = _row_ids(B, T, dev)
    widx = torch.where(valid, base[:, None] + pos, rid)
    lat[widx.reshape(-1).long()] = latent.reshape(B * T, KV_LORA).to(lat.dtype)
    if T == 1:  # decode rows: ring write, then each row's own pool from the ring
        ok = n_valid > 0
        rs = torch.where(ok, slots, torch.zeros_like(slots)).long()
        p1 = start.long()
        ri = torch.remainder(p1, RING)
        rik[rs, ri] = k_i.view(B, IDX_DIM).to(rik.dtype)
        rig[rs, ri] = g_i.view(B, IDX_DIM).to(rig.dtype)
        j = torch.div(p1, KPOOL, rounding_mode="floor")
        tok = torch.remainder(j[:, None] * KPOOL + torch.arange(KPOOL, device=dev)[None, :], RING)  # [B, 4]
        own = pool_keys(rik[rs[:, None], tok], rig[rs[:, None], tok], ape).view(B, IDX_DIM)
        pidx = torch.where(ok, torch.div(base, KPOOL, rounding_mode="floor").long() + j, rid.view(B).long())
        pk[pidx] = own.to(pk.dtype)
        return
    assert B == 1 and T % KPOOL == 0, (B, T)
    nv = n_valid[0]
    # the chunk's last RING valid rows into the ring (rows before 0 -> scratch slot 0's entries)
    r = nv - RING + torch.arange(RING, device=dev, dtype=torch.int32)
    okr = r >= 0
    rr = torch.clamp(r, min=0).long()
    rs = torch.where(okr, slots[0].expand(RING), torch.zeros_like(r)).long()
    ri = torch.where(okr, torch.remainder(start[0] + r, RING), torch.arange(RING, device=dev, dtype=torch.int32)).long()
    rik[rs, ri] = k_i.view(T, IDX_DIM)[rr].to(rik.dtype)
    rig[rs, ri] = g_i.view(T, IDX_DIM)[rr].to(rig.dtype)
    # the chunk's pools (complete or not: an open pool's value is garbage until a later step completes it)
    pc = pool_keys(k_i.view(1, T, IDX_DIM), g_i.view(1, T, IDX_DIM), ape).view(T // KPOOL, IDX_DIM)
    i = torch.arange(T // KPOOL, device=dev, dtype=torch.int32)
    okp = i * KPOOL < nv
    pidx = torch.where(okp, torch.div(base[0] + start[0], KPOOL, rounding_mode="floor") + i, i)
    pk[pidx.long()] = pc.to(pk.dtype)


PK_PAGE = ARENA_PAGE // KPOOL  # 512 pooled keys per arena page
ARENA_SCORE_CHUNK_BYTES = 128 << 20  # fp32 [rows x 32 heads, P] score blocks per chunk (j14: HBM at the 256k bucket)


def arena_pk_ctx(pk, base, P: int):
    """The pooled keys [0, P) of each request (base [R] int32, a multiple of ARENA_PAGE) -> [R, P, 128]: a gather of
    whole arena pages (512 pools, 128 KiB each: P / 512 indices per request instead of P), pages past the arena end
    clamped (garbage, never visible). P is a multiple of 512 or below it."""
    R = base.shape[0]
    npage = pk.shape[0] // PK_PAGE
    pages = -(-P // PK_PAGE)
    b0 = torch.div(base, ARENA_PAGE, rounding_mode="floor").long()
    idx = torch.clamp(b0[:, None] + torch.arange(pages, device=pk.device)[None, :], max=npage - 1)
    ctx = pk.view(npage, PK_PAGE * IDX_DIM)[idx].view(R, pages * PK_PAGE, IDX_DIM)
    return ctx if pages * PK_PAGE == P else ctx[:, :P]


def arena_scores(q_idx, wts, pk, base, P: int, n: int = 1):
    """Indexer scores of B = R n rows (n consecutive rows per request: one pooled-key read per request) against the
    request's pools [0, P) of the arena: q_idx [B, 32, 128], wts [B, 32] fp32, base [B] int32 (rows of a request
    share it) -> [B, P] fp32. bf16 operands (q rounded once to bf16; the bf16 pooled keys), fp32 products and sums:
    `scores` on a bf16 pk. Pool reads past the arena end are clamped (garbage, never visible)."""
    B = q_idx.shape[0]
    R = B // n
    pkc = arena_pk_ctx(pk, base.view(R, n)[:, 0], P)  # [R, P, 128] bf16
    q = q_idx.reshape(R, n * IDX_HEADS, IDX_DIM).to(torch.bfloat16)
    rows = max(1, min(n, ARENA_SCORE_CHUNK_BYTES // (IDX_HEADS * P * 4 * R)))
    pkt = pkc.transpose(1, 2).float()
    out = []
    for i in range(0, n, rows):
        j = min(n, i + rows)
        s = torch.matmul(q[:, i * IDX_HEADS:j * IDX_HEADS].float(), pkt)  # [R, (j - i) 32, P]
        s = F.relu(s * (IDX_DIM ** -0.5)).view(R, j - i, IDX_HEADS, P)
        out.append((s * wts.view(R, n, IDX_HEADS)[:, i:j, :, None]).sum(2))
    sc = out[0] if len(out) == 1 else torch.cat(out, 1)
    return sc.reshape(B, P)


def decode_kernel_args_arena(q_lat, lat, base, sel, pos):
    """`decode_kernel_args` over the arena: row ids are base / 4 + pool (base [B] int32, a multiple of 4) in lat viewed
    [NTOK / 4, 2048]; the open pool base / 4 + (pos + 1) // 4; ids clamped into the arena (the kernel's DMAs run with
    oob_mode error). Same bias construction."""
    B = q_lat.shape[0]
    ntok, Rr = lat.shape
    P4 = ntok // KPOOL
    f32 = torch.float32
    dev = q_lat.device
    last = float(P4 - 1)
    bp = (base // KPOOL).to(f32)  # [B] (exact: < 2^24)
    self_ = sel.to(f32)
    rows = torch.where(self_ >= 0, bp[:, None] + self_, bp[:, None]).clamp(0.0, last)
    idxT = rows.view(B, DECODE_TILES, 128).permute(2, 0, 1).reshape(128, B * DECODE_TILES).to(torch.int32)
    posf = pos.to(f32)
    orow = (bp + torch.floor((posf + 1) / KPOOL)).clamp(0.0, last).to(torch.int32).view(1, B)
    neg = torch.full((), _NEG, dtype=f32, device=dev)
    zero = torch.zeros((), dtype=f32, device=dev)
    keep = torch.where(self_ >= 0, zero, neg).view(B, DECODE_TILES, 128).permute(2, 0, 1)
    cnt = (posf + 1) - KPOOL * torch.floor((posf + 1) / KPOOL)
    Bp = B // DECODE_PROGS
    pp = torch.arange(128, device=dev, dtype=f32)[:, None]
    owner = torch.floor(pp / KPOOL)
    tok = pp - KPOOL * owner
    local = (torch.arange(B, device=dev, dtype=f32) % Bp)[None, :]
    tail = torch.where((owner == local) & (tok < cnt[None, :]) & (pp < KPOOL * Bp), zero, neg)
    bias = torch.cat([keep, tail.unsqueeze(-1)], 2).reshape(128, B * (DECODE_TILES + 1))
    return (q_lat.contiguous(), lat.view(P4, KPOOL * Rr), idxT.contiguous(), orow, bias.contiguous())


def _arena_decode_attn(q, w, lat, base, poolsel, pos):
    """Decode attention (T == 1) over the arena: q [B, Hl, 256], poolsel [B, P] bool, base / pos [B] -> [B, Hl, 256]."""
    B, Hl, _ = q.shape
    q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * SCALE  # [B, Hl, 512] bf16
    sel, _ = compact_pools(poolsel)
    assert B % 2 == 0, B
    outs = []
    for i in range(0, B, DECODE_MAX_ROWS):
        j = min(B, i + DECODE_MAX_ROWS)
        args = decode_kernel_args_arena(q_lat[i:j], lat, base[i:j], sel[i:j], pos[i:j])
        if _DECODE_ATTN_OVERRIDE is not None:
            outs.append(_DECODE_ATTN_OVERRIDE(*args))
        elif _DECODE_ATTN is None:
            raise RuntimeError("the arena decode attention needs the NKI kernel (nki / libtorch_neuronx_lite)")
        else:
            outs.append(_DECODE_ATTN[DECODE_PROGS](*args))
    o_lat = outs[0] if len(outs) == 1 else torch.cat(outs)
    return torch.einsum("bhr,hvr->bhv", o_lat, w["w_uv"])


def _make_arena_prefill_kernel():
    """`dsa_prefill_long_nki.dsa_prefill_attn_arena` as a `wrap_nki` caller (None without nki / the lite runtime)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_long_nki import dsa_prefill_attn_arena
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_attn_arena))


_ARENA_PREFILL = _make_arena_prefill_kernel()
_ARENA_PREFILL_OVERRIDE = None  # test hook: fn(q_lat, lat_sb, sel, aux, trips, sb0, n_sb=...) -> o_lat


def use_arena_prefill_kernel(fn):
    """Route the arena prefill attention to `fn` (tests: the CPU-simulated kernel or a reference); None restores the
    NKI kernel. Returns the previous override."""
    global _ARENA_PREFILL_OVERRIDE
    prev, _ARENA_PREFILL_OVERRIDE = _ARENA_PREFILL_OVERRIDE, fn
    return prev


# Issue #16, the pool-union form, the served path of every arena prefill (glm-agentx-uc-c32 integration plan 7: the
# former opt-in GLM_DSA_PREFILL_UNION=1, now without a flag): for buckets of at least PREFILL_UNION_MIN_C (65536)
# tokens each 128-row block attends only to the UNION of its rows' selected 4-key pools (`arena_union_prep`), gathered
# into 512-pool tiles, so a block runs `ceil(|union| / 512)` tiles instead of the bucket's C / ARENA_PAGE superblocks.
# Issue #74: the same form covers the segmented CP prefill past CP_SEG_FROM_TOKENS (`cp_segmented_attn`, one union per
# context segment) using the row-packed mask whose prep is one vectorized pass (`arena_union_prep_t`). See dsa.md.
# PREFILL_UNION False selects the superblock scan above at every bucket: a reference for tests and benches only (no
# profile or environment variable sets it). The kernels are built by `prefill_long_kernels`.
PREFILL_UNION = True
PREFILL_UNION_MIN_C = 65536  # buckets below this keep the scan (issue #74: 131072 -> 65536 on the device A/B; tests
#   lower it)


def _make_arena_union_kernel():
    """`dsa_prefill_long_nki.dsa_prefill_attn_union` as a `wrap_nki` caller (None without nki / the lite runtime)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_long_nki import dsa_prefill_attn_union
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_attn_union))


_ARENA_UNION = None  # `prefill_long_kernels`
_ARENA_UNION_OVERRIDE = None  # test hook: fn(q_lat, lat_sb, sel, aux, trips, ids_t, n_sb=, row_tp=) -> o_lat


def use_arena_union_kernel(fn):
    """Route the pool-union prefill attention to `fn` (tests); None restores the NKI kernel. Returns the previous."""
    global _ARENA_UNION_OVERRIDE
    prev, _ARENA_UNION_OVERRIDE = _ARENA_UNION_OVERRIDE, fn
    return prev


# Issue #75 part 1, the fused long-context prefill indexer front, the served path of every arena prefill
# (glm-agentx-uc-c32 integration plan 7: the former opt-in GLM_DSA_PREFILL_FRONT_NKI=1, now without a flag): for
# buckets of at least PREFILL_FRONT_LONG_MIN_C tokens the prefill rows' scores, their exact top-512 and the bit-packed
# mask come from one kernel (`dsa_prefill_front_long_nki.dsa_prefill_front_long`); the selection is `select_pools` of
# the kernel's own fp32 scores bit for bit (the scores are `arena_scores`' up to fp32 rounding). See dsa.md.
# PREFILL_FRONT_LONG False selects the torch front (`arena_scores` + `select_pools(tie="lift")` + `pack_pools` /
# `pack_rows_t`): a reference for tests and benches only (no profile or environment variable sets it). Without the
# kernel (`prefill_long_kernels` not run: a host without nki) the torch front serves, as before.
PREFILL_FRONT_LONG = True
PREFILL_FRONT_LONG_MIN_C = 32768  # buckets below this keep the torch front (module constant; tests lower it)
# Issue #148: phase 2 of the fused front with its radix bits 30 .. 16 on GpSimd `nisa.topk`'s 512 candidates per row
# (`dsa_prefill_front_long(topk=1)`; bitwise the same mask: device at nr 64 / 128 / 256 and P 8192 .. 262144) at P >=
# PREFILL_FRONT_TOPK_MIN_P wherever its layout exists (`front_long_topk_ok`: P <= 516096, i.e. not the 2M bucket).
# Device (one LNC2 core): -7 to -11 % at P >= 32768 (C >= 128k), neutral to +18 % below (the layout's >= 16
# partitions per row leave W = P / 16 pools per partition), hence the threshold. dsa.md "Issue #148".
PREFILL_FRONT_TOPK = True
PREFILL_FRONT_TOPK_MIN_P = 32768


def front_long_topk(P: int, nr: int) -> bool:
    """The fused front at P pools / nr rows runs its topk prefilter (PREFILL_FRONT_TOPK, P >= PREFILL_FRONT_TOPK_MIN_P
    and the layout exists)."""
    from .dsa_prefill_front_long_nki import front_long_topk_ok

    return bool(PREFILL_FRONT_TOPK) and P >= PREFILL_FRONT_TOPK_MIN_P and front_long_topk_ok(P, nr, PREFILL_PROGS)


def _make_prefill_front_long():
    """`dsa_prefill_front_long_nki.dsa_prefill_front_long` as a `wrap_nki` caller (None without nki / the lite
    runtime)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_front_long_nki import dsa_prefill_front_long
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_front_long))


_PREFILL_FRONT_LONG = None  # `prefill_long_kernels`
_PREFILL_FRONT_LONG_OVERRIDE = None  # test hook: fn(q, wts, pkc, aux2, n_pools=, debug=) -> packed (, scores)


def use_prefill_front_long(fn):
    """Route the fused long prefill front to `fn` (tests: the CPU-simulated kernel); None restores the NKI kernel.
    Returns the previous override."""
    global _PREFILL_FRONT_LONG_OVERRIDE
    prev, _PREFILL_FRONT_LONG_OVERRIDE = _PREFILL_FRONT_LONG_OVERRIDE, fn
    return prev


def front_long_ok(nr: int, C: int) -> bool:
    """The fused long front serves nr own rows at bucket C: the flag, C in [PREFILL_FRONT_LONG_MIN_C, 2M] with P % 8
    == 0, a kernel (or a test override), and the kernel's row layout (nr / PREFILL_PROGS a multiple or divisor of 128)."""
    if not PREFILL_FRONT_LONG or C < PREFILL_FRONT_LONG_MIN_C or C % 32 or C > 4 * 128 * 4096:
        return False
    if _PREFILL_FRONT_LONG is None and _PREFILL_FRONT_LONG_OVERRIDE is None:
        return False
    if nr % PREFILL_PROGS:
        return False
    nr_p = nr // PREFILL_PROGS
    return nr_p > 0 and (nr_p % 128 == 0 or 128 % nr_p == 0)


def front_long_t_ok(nr: int, C: int) -> bool:
    """`front_long_ok` for the row-packed output (`prefill_front_long(rows_t=True)`, `pack_rows_t`'s layout): also
    whole 128-row blocks (a block may be shared by the LNC2 programs: nr 128 at TP 8 and T 1024), at least 8 rows
    per program and P a multiple of 128."""
    return (front_long_ok(nr, C) and nr % 128 == 0 and nr // PREFILL_PROGS >= 8 and (C // KPOOL) % 128 == 0)


def front_long_aux(pos_rows, lay: dict, n_pools: int | None = None):
    """pos_rows [nr] int32 -> aux2 [nr * s2, 2] fp32: per (row, phase-2 segment), row-major, (seg * W - nvis, nvis <=
    512) with nvis = min((pos + 1) // 4, n_pools) (exact: integers < 2^24; clamping to n_pools keeps pad pools >= P
    invisible on padding rows when Ppad > P)."""
    s2, W = lay["s2"], lay["W"]
    nv = torch.div(pos_rows.to(torch.int32) + 1, KPOOL, rounding_mode="floor")
    if n_pools is not None:
        nv = torch.clamp(nv, max=int(n_pools))
    nv = nv.to(torch.float32).repeat_interleave(s2)
    seg = torch.arange(s2, device=pos_rows.device, dtype=torch.float32).repeat(pos_rows.shape[0])
    return torch.stack([seg * float(W) - nv, (nv <= TOPK_POOLS).to(torch.float32)], -1).contiguous()


def prefill_front_long(q_rows, w_rows, pk, base, pos_rows, P: int, debug: bool = False, rows_t: bool = False):
    """The fused long prefill front: q_rows [nr, 32, 128] (the rows' q_idx; rounded once to bf16 as `arena_scores`
    does), w_rows [nr, 32] fp32, pk the bf16 pooled-key arena (or a gathered [P', 128] context at base 0), base [>= 1]
    int32 (the request's arena base), pos_rows [nr] int32 -> (packed [nr, P / 8] bf16 = `pack_pools(select_pools(s,
    pos, tie="lift"))` of the kernel's scores s, s [nr, P] fp32 when debug else None). rows_t (`front_long_t_ok`):
    packed is `pack_rows_t(select_pools(s, pos, tie="lift"))` [nr / 128 * P, 16] bf16 instead (issue #74's
    row-packed form)."""
    from .dsa_prefill_front_long_nki import front_long_layout

    nr = q_rows.shape[0]
    tk = front_long_topk(P, nr)
    lay = front_long_layout(P, nr, PREFILL_PROGS, topk=int(tk))
    Ppad = lay["Ppad"]
    pkc = arena_pk_ctx(pk, base.reshape(-1)[:1], Ppad)[0].contiguous()  # [Ppad, 128] bf16 (pages past P: invisible)
    args = (q_rows.reshape(nr, IDX_HEADS, IDX_DIM).to(torch.bfloat16).contiguous(),
            w_rows.reshape(nr, IDX_HEADS).to(torch.float32).contiguous(), pkc,
            front_long_aux(pos_rows.reshape(nr), lay, P))
    kw = dict(n_pools=P, debug=int(debug), **({"rows_t": 1} if rows_t else {}), **({"topk": 1} if tk else {}))
    if _PREFILL_FRONT_LONG_OVERRIDE is not None:
        out = _PREFILL_FRONT_LONG_OVERRIDE(*args, **kw)
    elif _PREFILL_FRONT_LONG is None:
        raise RuntimeError("prefill_front_long needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    else:
        out = _PREFILL_FRONT_LONG[PREFILL_PROGS](*args, **kw)
    packed, sc = (out[0], out[1]) if debug else (out[0] if isinstance(out, (tuple, list)) else out, None)
    if Ppad != P and not rows_t:  # (the row-packed output holds exactly P pools per block)
        packed = packed[:, :P // 8].contiguous()
    if sc is not None:
        sc = sc[:, :P]
    return packed, sc


def pack_pools(mask):
    """Pool mask [..., P] (bool or 0 / 1) -> [..., P / 8] bf16 integer values 0..255, bit j of value m = pool 8 m + j
    (exact: integers < 256 in bf16). The prefill attention kernel unpacks it; 1/16 of the bf16 mask's bytes."""
    P = mask.shape[-1]
    assert P % 8 == 0, P
    w = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0], device=mask.device)
    return (mask.to(torch.float32).reshape(*mask.shape[:-1], P // 8, 8) * w).sum(-1).to(torch.bfloat16)


def unpack_pools(packed):
    """Inverse of `pack_pools`: [..., P / 8] -> [..., P] bool (tests / debug)."""
    v = packed.to(torch.int32)
    bits = torch.stack([(v >> j) & 1 for j in range(8)], -1)
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 8) > 0


# AgentX stage 1 (j21): every 128-row block of a chunk runs the SAME trip count, the chunk's last row's superblock count.
# A chunk whose start is not a multiple of ARENA_PAGE (a prefix reuse point, a snapshot split) spans two superblocks,
# so per-block counts differ between the blocks; on device such a chunk never finished (group 0's attention region at a
# start of 16,448, the device idle: the kernel's two LNC programs ran unequal iteration counts), while every stage-0
# chunk (starts on the 2048 / 1024 grid) had equal counts. The extra iterations of the earlier blocks cover keys past
# their rows, which the mask drops (bias -1e30: P = exp(-1e30 - m) = 0 and the correction exp(0) = 1, the online softmax
# unchanged bit for bit). TRIPS_UNIFORM = False restores the per-block counts (CPU tests).
TRIPS_UNIFORM = True


def arena_prefill_trips(start, T: int, C: int, base, ntok: int):
    """Superblocks each 128-row block of a chunk at `start` ([1] int32) reads: up to the chunk's last row's position
    (TRIPS_UNIFORM; else the block's own last row), at most the bucket's C / ARENA_PAGE and the arena's end -> int32
    [T / 128, 1]."""
    nsb = C // ARENA_PAGE
    last = start[0] + 128 * torch.arange(1, T // 128 + 1, device=start.device, dtype=torch.int32) - 1
    if TRIPS_UNIFORM:
        last = torch.full_like(last, 0) + (start[0] + T - 1)
    tr = torch.div(last, ARENA_PAGE, rounding_mode="floor") + 1
    room = ntok // ARENA_PAGE - torch.div(base[0], ARENA_PAGE, rounding_mode="floor")
    return torch.clamp(torch.minimum(tr, room), 1, nsb).to(torch.int32).view(T // 128, 1)


def _cumsum_2level(x, L: int = 256):
    """Inclusive cumsum of a 1-D int32 vector (length a multiple of L) as two short cumsums: the full-length cumsum
    lowers quadratically on device (PR #67 follow-up f955b96: 29 ms per 32768 pools at C = 131072 vs 0.3 ms)."""
    w = x.view(-1, L).cumsum(1)
    tot = w[:, -1]
    return (w + (tot.cumsum(0) - tot)[:, None]).reshape(-1)


def _unpack_u8(packed):
    """`unpack_pools` as 0 / 1 uint8 in one broadcast shift (f955b96: the int32 stack form was 28 of the prep's 47 ms
    per 2048-row chunk at C = 131072 on device). int32 bit ops: a uint8 `& 1` fails ISA validation once fused."""
    sh = torch.arange(8, device=packed.device, dtype=torch.int32)
    bits = ((packed.to(torch.int32)[..., None] >> sh) & 1).to(torch.uint8)
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 8)


def arena_union_prep(poolsel, pos, base, C: int, row_tp: int = 1):
    """The pool-union representation of a chunk's selection (static shapes, no host sync). poolsel [T, P] bool or packed
    [T, P / 8] (`pack_pools`), rows in the kernel's mask order (`row_tp`: the TP split's gathered blocks); pos [T] int32
    (chunk order); base [1] int32 (the request's arena token offset, a multiple of ARENA_PAGE). Per 128-row block the
    union U of its rows' selected pools plus the pool each row's open tail (the 1-3 newest keys, not yet a pool) lies in
    is compacted ascending into UT = C / ARENA_PAGE tiles of 512 slots (never overflows: U <= P = 512 UT). Returns
      ids_t [nblk UT, 512] int32: the union's arena pool rows; tile (g, t) element p * 4 + grp is slot 128 grp + p of
          tile t (the kernel's gather layout), pad slots read pool 0 and are masked,
      mc [T UT, 64] bf16: each row's selected pools in slot order, `pack_pools` bits (pad slots 0),
      aux [T, 4] fp32 (chunk order): the open pool's slot, the open key count, 0, 0,
      trips [nblk, 1] int32: tiles to run, the largest block's count (equal trips for every block, see TRIPS_UNIFORM)."""
    T = poolsel.shape[0]
    P = C // KPOOL
    UT = C // ARENA_PAGE
    UMAX = UT * (ARENA_PAGE // KPOOL)
    nblk = T // 128
    dev = poolsel.device
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]  # chunk block -> mask block
    bof = [0] * nblk
    for b, g in enumerate(gof):
        bof[g] = b
    packed = poolsel.shape[-1] * 8 == P and poolsel.dtype != torch.bool
    pos = pos.to(torch.int64)
    iota = torch.arange(P, device=dev)
    slots = torch.arange(UMAX, device=dev)
    ids_l, mc_l, kslot_l, cnt_l, ucnt_l = [], [], [], [], []
    for g in range(nblk):
        rows = poolsel[g * 128:(g + 1) * 128]
        sb = _unpack_u8(rows) if packed else rows.to(torch.uint8)  # [128, P] 0 / 1
        pos_g = pos[bof[g] * 128:(bof[g] + 1) * 128]
        nvis = torch.div(pos_g + 1, KPOOL, rounding_mode="floor")
        cnt = pos_g + 1 - KPOOL * nvis
        oi = nvis.clamp(0, P - 1)
        # the open pool is in range unless the rows lie past (or, segmented, before) these pools
        op = (cnt > 0) & (nvis >= 0) & (nvis < P)
        u = (sb.amax(0) > 0) | (torch.zeros(P, dtype=torch.int32, device=dev).scatter_add_(0, oi, op.to(torch.int32))
                                > 0)
        cs = _cumsum_2level(u.to(torch.int32)) if P % 256 == 0 else u.to(torch.int32).cumsum(0)
        # unselected pools: a private dump slot each (f955b96: duplicate scatter indices serialize on device)
        dest = torch.where(u, (cs - 1).to(torch.int64), UMAX + iota)
        ids = torch.zeros(UMAX + P, dtype=torch.int64, device=dev).scatter_(0, dest, iota)[:UMAX]
        valid = slots < cs[-1]
        # the rows' bits in slot order: a row gather of the transposed mask (f955b96: the column gather is slow)
        sbs = sb.t().contiguous().index_select(0, ids).t().contiguous().bool() & valid[None, :]
        mc_l.append(pack_pools(sbs).reshape(128 * UT, ARENA_PAGE // KPOOL // 8))
        ids_l.append((ids + torch.div(base[0], KPOOL, rounding_mode="floor")).to(torch.int32)
                     .view(UT, 4, 128).permute(0, 2, 1).reshape(UT, 512))
        kslot_l.append(torch.where(op, cs[oi] - 1, torch.full_like(cs[oi], -1)))  # -1: no open pool here
        cnt_l.append(cnt)
        ucnt_l.append(cs[-1])
    ids_t = torch.cat(ids_l)
    mc = torch.cat(mc_l)
    ucnt = torch.stack(ucnt_l)
    kslot = torch.cat([kslot_l[gof[b]] for b in range(nblk)])  # mask block g holds chunk block bof[g]'s rows
    cnt = torch.cat([cnt_l[gof[b]] for b in range(nblk)])
    aux = torch.stack([kslot.to(torch.float32), cnt.to(torch.float32), torch.zeros(T, device=dev),
                       torch.zeros(T, device=dev)], -1).contiguous()
    tiles = torch.clamp(torch.div(ucnt + 511, 512, rounding_mode="floor").max(), 1, UT).to(torch.int32)
    return ids_t.contiguous(), mc.contiguous(), aux, tiles.expand(nblk).reshape(nblk, 1).contiguous()


# Issue #74: the row-packed transposed mask. The prep above unpacks every block's [128, P] mask, gathers its columns
# into the union's slot order and re-packs them (f955b96: ~23 ms per 2048-row chunk at C = 131072 on device, more
# than the kernel saves at 65k). With the selection packed ACROSS a block's 128 rows instead (`pack_rows_t`: per block
# and pool 16 values of 8 row bits, the same bytes as `pack_pools`, built by the front from its bool mask and
# all-gathered as before) the block union is a max over 16 values, and the kernel gathers each tile slot's 16 values
# itself (the keys' gather form) and transposes them to the [row, slot] mask: the prep is one vectorized cumsum +
# scatter over [nblk, P] (`arena_union_prep_t`), no [128, P] tensor. Used wherever the front's rows are whole 128-row
# blocks (every split except the small-chunk row split, which keeps `arena_union_prep`).


def pack_rows_t(sel):
    """Pool mask [N, P] (bool / 0 / 1, N a multiple of 128) -> [N / 128 * P, 16] bf16: row g * P + p holds the 128 rows
    of block g for pool p, value m bit j = row 8 m + j (integers < 256: exact in bf16)."""
    N, P = sel.shape
    # one matmul per block, sel^T [P, 128] x W [128, 16] (W[r, m] = 2^(r % 8) if r // 8 == m): the row packing and the
    # transpose on TensorE (exact: 0 / 1 x powers of two, sums < 256)
    r = torch.arange(128, device=sel.device)
    W = torch.where(r[:, None] // 8 == torch.arange(16, device=sel.device)[None, :],
                    (2.0 ** (r % 8).float())[:, None], torch.zeros(1, device=sel.device)).to(torch.bfloat16)
    v = torch.einsum("brp,rm->bpm", sel.to(torch.bfloat16).view(N // 128, 128, P), W)
    return v.reshape(N // 128 * P, 16).to(torch.bfloat16)


def unpack_rows_t(st, P: int):
    """Inverse of `pack_rows_t` -> [N, P] bool (tests / debug)."""
    nb = st.shape[0] // P
    v = st[:nb * P].to(torch.int32).view(nb, P, 16)
    bits = torch.stack([(v >> j) & 1 for j in range(8)], -1)  # [nb, P, 16, 8]
    return (bits.permute(0, 2, 3, 1).reshape(nb * 128, P) > 0)


def arena_union_prep_t(sel_t, pos, base, C: int, row_tp: int = 1):
    """`arena_union_prep` for the row-packed transposed mask, vectorized over the blocks (no per-block loop, no
    [128, P] tensor). sel_t [nblk * P, 16] (`pack_rows_t`, mask block order); pos [T] int32 (chunk order, may lie
    before / past these pools: a segment); base [1] int32. Returns
      sel_t [nblk * P + 1, 16]: the mask plus a zero row (the pad slots' row),
      ids_t [nblk UT, 512] int32: the union's arena pool rows (`arena_union_prep`'s layout, pad slots pool 0),
      mid_t [nblk UT, 512] int32: the same slots' rows of sel_t (pad slots: the zero row),
      aux [T, 4] fp32 (chunk order): the open pool's slot (-1: not in these pools), the open key count, 0, 0,
      trips [nblk, 1] int32: each block's tile count, paired across the LNC2 programs (`union_block_trips`)."""
    T = pos.shape[0]
    P = C // KPOOL
    UT = C // ARENA_PAGE
    UMAX = UT * (ARENA_PAGE // KPOOL)
    nblk = T // 128
    dev = sel_t.device
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]  # chunk block -> mask block
    bof = [0] * nblk
    for b, g in enumerate(gof):
        bof[g] = b
    m = sel_t.view(nblk, P, 16)
    pos = pos.to(torch.int64)
    posm = pos.view(nblk, 128)[torch.tensor(bof, device=dev)]  # mask block g's rows' positions
    nvis = torch.div(posm + 1, KPOOL, rounding_mode="floor")
    cnt = posm + 1 - KPOOL * nvis
    op = (cnt > 0) & (nvis >= 0) & (nvis < P)
    goff = (torch.arange(nblk, device=dev) * P)[:, None]
    oi = nvis.clamp(0, P - 1) + goff  # [nblk, 128] flat
    opened = torch.zeros(nblk * P, dtype=torch.int32, device=dev).scatter_add_(0, oi.reshape(-1),
                                                                                op.to(torch.int32).reshape(-1))
    u = (m.amax(-1) > 0) | (opened.view(nblk, P) > 0)  # [nblk, P]
    if _NONZERO is not None or _COMPACT_OVERRIDE is not None:
        ids, ucnt = _union_nonzero(u)
    else:
        ui = u.to(torch.int32)
        if P % 256 == 0:  # two-level cumsum (f955b96: a full-length cumsum lowers quadratically)
            w_ = ui.view(nblk, P // 256, 256).cumsum(2)
            tot = w_[:, :, -1]
            cs = (w_ + (tot.cumsum(1) - tot)[:, :, None]).view(nblk, P)
        else:
            cs = ui.cumsum(1)
        iota = torch.arange(P, device=dev)
        dest = torch.where(u, (cs - 1).to(torch.int64), UMAX + iota[None, :])  # unselected: private dump slots
        # one scatter per block (a single [nblk * 2P] scatter overflows SBUF in neuronx-cc at C = 65536: NCC_INLA001)
        ids = torch.stack([torch.zeros(UMAX + P, dtype=torch.int64, device=dev).scatter_(0, dest[g], iota)[:UMAX]
                           for g in range(nblk)])
        ucnt = cs[:, -1]
    valid = torch.arange(UMAX, device=dev)[None, :] < ucnt[:, None]
    mid = torch.where(valid, ids + goff, torch.full_like(ids, nblk * P))

    def tiles(x):
        return x.to(torch.int32).view(nblk, UT, 4, 128).permute(0, 1, 3, 2).reshape(nblk * UT, 512).contiguous()

    ids_t = tiles(ids + torch.div(base[0], KPOOL, rounding_mode="floor"))
    # the open pool's slot = ucnt - (union pools >= it): every union pool and open pool of a block lies below the
    # block's largest nvis <= its smallest nvis + 32 (128 rows, 4 keys per pool), so a 33-pool window counts them
    lo = nvis.min(1).values  # [nblk]
    wp = lo[:, None] + torch.arange(33, device=dev)[None, :]  # [nblk, 33] window pools
    inw = (wp >= 0) & (wp < P)
    uw = u.reshape(-1)[(wp.clamp(0, P - 1) + goff).reshape(-1)].view(nblk, 33) & inw
    above = ((wp[:, None, :] >= nvis[:, :, None]) & uw[:, None, :]).sum(-1)  # [nblk, 128]
    kslot = torch.where(op, ucnt.to(torch.int64)[:, None] - above, torch.full_like(posm, -1))
    kslot = kslot[torch.tensor(gof, device=dev)].reshape(T)  # chunk order
    cntc = (pos + 1 - KPOOL * torch.div(pos + 1, KPOOL, rounding_mode="floor"))
    aux = torch.stack([kslot.to(torch.float32), cntc.to(torch.float32), torch.zeros(T, device=dev),
                       torch.zeros(T, device=dev)], -1).contiguous()
    sel_p = torch.cat([sel_t, torch.zeros(1, 16, dtype=sel_t.dtype, device=dev)]).contiguous()
    return sel_p, ids_t, tiles(mid), aux, union_block_trips(ucnt, gof, UT)


# Issue #126: the row-packed union kernel runs each block's own tile count instead of the chunk's largest block's
# (the kernel reads trips[b]). j21's hang came from the kernel's two LNC2 programs running unequal iteration counts
# (TRIPS_UNIFORM), so the blocks are paired across the programs (block b runs on program b % PREFILL_PROGS,
# `split_blocks_even`): a pair takes its larger count, and both programs run equal counts loop by loop. The skipped
# tiles are all-padding tiles (masked keys: bitwise no-ops of the online softmax).
def union_block_trips(ucnt, gof, UT: int, nprog: int | None = None):
    """Per-block tile counts of the row-packed union kernel: ucnt [..., nblk] union sizes per MASK block, gof the chunk
    block -> mask block map -> [..., nblk, 1] int32 in chunk block order, ceil(ucnt / 512) clamped to [1, UT], the
    blocks of one LNC2 step (chunk blocks i * nprog .. i * nprog + nprog - 1: program p runs chunk block b when
    b % nprog == p) all taking their largest count (equal iteration counts on both programs)."""
    nprog = PREFILL_PROGS if nprog is None else nprog
    nblk = len(gof)
    tb = torch.clamp(torch.div(ucnt.to(torch.int64) + 511, 512, rounding_mode="floor"), 1, UT)
    tb = tb[..., torch.tensor(gof, device=ucnt.device)]  # chunk block order
    full = nblk // nprog * nprog
    lead = tb.shape[:-1]
    parts = [tb[..., :full].reshape(*lead, nblk // nprog, nprog).amax(-1, keepdim=True).expand(
        *lead, nblk // nprog, nprog).reshape(*lead, full)]
    if full < nblk:  # an incomplete last step: its blocks run alone (the other program has no block there)
        parts.append(tb[..., full:].amax(-1, keepdim=True).expand(*lead, nblk - full))
    return torch.cat(parts, -1).to(torch.int32).unsqueeze(-1).contiguous()


# arena_union_prep_t compacts block unions with nkilib find_nonzero_indices when available (GpSimd; device C=65536:
# 1.86 ms per 2048-row chunk for the whole prep), falling back to two-level cumsum + per-block scatter on CPU tests.


def _union_nonzero(u):
    """Block unions u [nblk, P] bool -> (ids [nblk, P] int64 ascending union pools, 0 past the count; ucnt [nblk])
    by nkilib `find_nonzero_indices` (GpSimd, `compact_pools`' call form, chunks of COMPACT_CHUNK)."""
    nblk, P = u.shape
    if _COMPACT_OVERRIDE is not None:
        idx = torch.stack([torch.nn.functional.pad(r.nonzero().flatten(), (0, P - int(r.sum())), value=-1)
                           for r in u])
        return idx.clamp(min=0).to(torch.int64), u.sum(1).to(torch.int32)
    Be = nblk + nblk % 2
    Pp = -(-P // COMPACT_CHUNK) * COMPACT_CHUNK if P > COMPACT_CHUNK else -(-P // 128) * 128
    chunk = min(Pp, COMPACT_CHUNK)
    mask = u.t().to(torch.float32).contiguous()
    if (Pp, Be) != (P, nblk):
        mask = F.pad(mask, (0, Be - nblk, 0, Pp - P))
    zero = torch.zeros(1, dtype=torch.int32, device=u.device)
    idx, cnt = _NONZERO[DECODE_PROGS](input_tensor=mask, col_start_id=zero, n_cols=Be, chunk_size=chunk)
    return idx[:nblk, :P].clamp(min=0).to(torch.int64), cnt[:nblk].reshape(nblk)


def _make_union_t_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_long_nki import dsa_prefill_attn_union_t, dsa_prefill_attn_union_t_lse
    except ImportError:
        return None, None
    return wrap_nki(nki.jit(dsa_prefill_attn_union_t)), wrap_nki(nki.jit(dsa_prefill_attn_union_t_lse))


_ARENA_UNION_T, _ARENA_UNION_T_LSE = None, None  # `prefill_long_kernels`
_ARENA_UNION_T_OVERRIDE = None  # test hook: fn(q_lat, lat_sb, sel_t, aux, trips, ids_t, mid_t, n_sb=, row_tp=, lse=)


def use_arena_union_t_kernel(fn):
    """Route the row-packed pool-union attention (both forms, `lse` keyword) to `fn` (tests; also turns the union
    on); None restores the NKI kernels. Returns the previous."""
    global _ARENA_UNION_T_OVERRIDE
    prev, _ARENA_UNION_T_OVERRIDE = _ARENA_UNION_T_OVERRIDE, fn
    return prev


def union_t_on(C: int) -> bool:
    """Whether a prefill over bucket C runs the row-packed pool-union form (the front then builds `pack_rows_t`)."""
    return (PREFILL_UNION or _ARENA_UNION_T_OVERRIDE is not None) and C >= PREFILL_UNION_MIN_C


def union_t_attn(q_lat, lat_sb, sel_t, pos, base, C: int, row_tp: int):
    """`arena_union_prep_t` + the row-packed union kernel over the pools [0, C / 4) of `lat_sb` from `base` (the
    flat path; the segmented one: `cp_segmented_attn`)."""
    sel_p, ids_t, mid_t, aux, trips = arena_union_prep_t(sel_t, pos, base, C, row_tp)
    args = (q_lat, lat_sb, sel_p, aux, trips, ids_t, mid_t)
    nsb = C // ARENA_PAGE
    if _ARENA_UNION_T_OVERRIDE is not None:
        return _ARENA_UNION_T_OVERRIDE(*args, n_sb=nsb, row_tp=row_tp, lse=False)
    if _ARENA_UNION_T is None:
        raise RuntimeError("the pool-union prefill attention needs the NKI kernel (nki / libtorch_neuronx_lite)")
    return _ARENA_UNION_T[PREFILL_PROGS](*args, n_sb=nsb, row_tp=row_tp)


def arena_prefill_attn(q, w, lat, base, start, poolsel, pos, C: int, row_tp: int = 1, sel_t=None):
    """Prefill attention (B == 1) over the arena: q [1, T, Hl, 256], poolsel [1, T, C/4] (bool, uint8 or bf16 0 / 1)
    or packed [1, T, C/32] (`pack_pools`); row_tp > 1: its rows in the TP split's gathered order (`split_rows`); pos
    [1, T] -> [1, T, Hl, 256]."""
    _, T, Hl, _ = q.shape
    ntok = lat.shape[0]
    assert C % ARENA_PAGE == 0 and T % 128 == 0, (C, T)
    nsb = C // ARENA_PAGE
    q_lat = (torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE)[0]  # [T, Hl, 512]
    if sel_t is not None:  # issue #74: the row-packed pool-union form (`union_t_on(C)`)
        lat_sb = lat.view(ntok // ARENA_PAGE, ARENA_PAGE * KV_LORA)
        o_lat = union_t_attn(q_lat.contiguous(), lat_sb, sel_t, pos[0] if pos.dim() == 2 else pos, base, C, row_tp)
        return torch.einsum("thr,hvr->thv", o_lat, w["w_uv"]).unsqueeze(0)
    width = ARENA_PAGE // KPOOL // 8 if poolsel.shape[-1] * 8 == C // KPOOL else ARENA_PAGE // KPOOL  # packed?
    if (PREFILL_UNION or _ARENA_UNION_OVERRIDE is not None) and C >= PREFILL_UNION_MIN_C:
        ids_t, mc, uaux, utrips = arena_union_prep(poolsel[0], pos[0] if pos.dim() == 2 else pos, base, C, row_tp)
        lat_sb = lat.view(ntok // ARENA_PAGE, ARENA_PAGE * KV_LORA)
        uargs = (q_lat.contiguous(), lat_sb, mc, uaux, utrips, ids_t)
        if _ARENA_UNION_OVERRIDE is not None:
            o_lat = _ARENA_UNION_OVERRIDE(*uargs, n_sb=nsb, row_tp=row_tp)
        elif _ARENA_UNION is None:
            raise RuntimeError("the pool-union prefill attention needs the NKI kernel (nki / libtorch_neuronx_lite)")
        else:
            o_lat = _ARENA_UNION[PREFILL_PROGS](*uargs, n_sb=nsb, row_tp=row_tp)
        return torch.einsum("thr,hvr->thv", o_lat, w["w_uv"]).unsqueeze(0)
    sel = poolsel[0] if poolsel.dtype in (torch.bfloat16, torch.uint8) else poolsel[0].to(torch.uint8)
    sel = sel.contiguous().view(T * nsb, width)
    aux = prefill_select_aux(pos)[0].contiguous()
    trips = arena_prefill_trips(start, T, C, base, ntok)
    sb0 = torch.div(base, ARENA_PAGE, rounding_mode="floor").to(torch.int32).view(1, 1)
    lat_sb = lat.view(ntok // ARENA_PAGE, ARENA_PAGE * KV_LORA)
    args = (q_lat.contiguous(), lat_sb, sel, aux, trips, sb0)
    if _ARENA_PREFILL_OVERRIDE is not None:
        o_lat = _ARENA_PREFILL_OVERRIDE(*args, n_sb=nsb, row_tp=row_tp)
    elif _ARENA_PREFILL is None:
        raise RuntimeError("the arena prefill attention needs the NKI kernel (nki / libtorch_neuronx_lite)")
    else:
        o_lat = _ARENA_PREFILL[PREFILL_PROGS](*args, n_sb=nsb, row_tp=row_tp)
    return torch.einsum("thr,hvr->thv", o_lat, w["w_uv"]).unsqueeze(0)


def _front_only_out(sel_t, sc, row_tp: int) -> dict:
    """glm-agentx-uc-c32 plan 30: `arena_forward(front_only=True)`'s result (see its docstring)."""
    if sel_t is None:
        raise ValueError("front_only: the row-packed union route only (union_t_on(C), whole 128-row blocks per rank)")
    return {"sel_t": sel_t, "scores": sc, "row_tp": row_tp}


def arena_forward(x, w, lat, pk, rik, rig, slots, base, start, n_valid, C: int, n: int = 1, own_rows=None,
                  mask_gather=None, debug: bool = False, coll=None, front_only: bool = False, end=None):
    """One DSA step on one TP rank over the token arena (AgentX stage 0; see the section comment).

    x [B, T, 4096] bf16; w = shard_dsa(...); lat / pk / rik / rig the layer's arena caches (mutated in place); slots
    (request slot: the ik / ig ring row), base (the request's arena token offset, a multiple of ARENA_PAGE), start,
    n_valid int32 [B]; padded rows: slot 0, base 0, n_valid 0. C static context bucket: decode reads pools [0, C/4) of
    each request, prefill selects over them and attends up to its rows (runtime trip count). n (decode, static): rows
    per request (consecutive rows share base / slot: the MTP verify blocks), one pooled-key read per request.
    Prefill (T > 1) needs B == 1, start a multiple of 4, T a multiple of 128 and C a multiple of ARENA_PAGE; own_rows /
    mask_gather (the engine's TP split, `split_rows`): the indexer front runs on this rank's rows and the pool mask is
    all-gathered over the TP group. Returns this rank's fp32 o_proj partial [B, T, 4096] (debug: a dict with y, the
    scores and the pool mask of the rows the front ran on).
    coll (AgentX stage 3a): (all-gather, reduce-scatter) over the TP group (dim 0, rank order): with ARENA_CP > 1 the
    arena is the rank's stripe of a CP-striped arena (section "the CP-striped arena"; base = the request's base +
    tp_rank); None: the replicated arena (ARENA_CP ignored).
    front_only (glm-agentx-uc-c32 plan 30; the startup self-test's front-only selection graph, prefill on the
    row-packed union route only): the step up to the TP all-gather of the row-packed pool mask and nothing past it
    (no union prep, no attention, no o_proj; on the flat CP path the pooled keys are gathered alone, `cp_gather_pk`:
    the latent feeds only the attention) -> {"sel_t": the gathered mask [T / 128 * P, 16] bf16 (`pack_rows_t` blocks
    in gather order), "scores": the front's own-row scores [nr, P] fp32 (None from the fused front without debug),
    "row_tp": the gather's block order (`split_unpermute`)}. Every op before it is the served step's. end: `valid_end_pos`."""
    B, T, D = x.shape
    assert C % KPOOL == 0 and PK_BF16 and pk.dtype == torch.bfloat16, (C, PK_BF16, pk.dtype)
    if front_only and (T == 1 or B != 1):
        raise ValueError(f"front_only: a prefill chunk only (B 1, T > 1), got B {B}, T {T}")
    P = C // KPOOL
    cp = ARENA_CP if coll is not None else 1
    split = (T > 1 and own_rows is not None and mask_gather is not None and B == 1
             and (split_ok(T, T // own_rows.shape[0]) or T % own_rows.shape[0] == 0))
    # AgentX stage 1b: a chunk too small for the 128-row block split (T < 128 tp blocks; the small prefill buckets)
    # splits the front by rows instead: rank k runs rows k, k + tp, ... (the engine's own_rows), and the gathered
    # (rank-major) mask is put back in chunk order for the kernel (row_tp 1). Plan 1: with the row-packed union form
    # the engine gives such a chunk whole blocks instead (`block_dup_rows`, nr 128: not a row split here); the
    # gather is then longer than the chunk and keeps its first T / 128 slabs (`_gather_own`, row_tp 1)
    rowsplit = split and not split_ok(T, T // own_rows.shape[0])
    x2 = x.reshape(B * T, D)
    q, latent, q_idx, k_i, g_i, wts = project(x2, w, own_rows if split else None)
    Hl = q.shape[1]
    if cp > 1:  # AgentX stage 3a: each rank writes its own pages; decode / prefill below on the striped arena
        arena_writes_cp(lat, pk, rik, rig, slots, base, start, n_valid, latent.view(B, T, KV_LORA),
                        k_i.view(B, T, IDX_DIM), g_i.view(B, T, IDX_DIM), w["idx_ape"], cp)
        if T == 1:
            o, dbg = cp_decode(x2, q.view(B, Hl, QK_DIM), q_idx.view(B, IDX_HEADS, IDX_DIM), wts.view(B, IDX_HEADS), w,
                               lat, pk, base, start, C, n, coll[0], coll[1], cp, debug)
            y = lin(o.reshape(B, Hl * V_DIM), w["o"]).float().view(B, 1, HIDDEN)
            return dict(dbg, y=y) if debug else y
        if C > CP_SEG_FROM_TOKENS:  # long contexts: the attention one context segment at a time
            return _cp_prefill_segmented(x2, q, q_idx, wts, w, lat, pk, base, start, n_valid, C,
                                         own_rows if split else None, mask_gather if split else None, coll[0], cp,
                                         debug, front_only=front_only, end=end)
        if front_only:  # plan 30: the pooled keys alone (bitwise `cp_gather_ctx`'s: the same pages, one all-gather)
            pk = cp_gather_pk(pk, base, C, coll[0], cp)
        else:
            lat, pk = cp_gather_ctx(lat, pk, base, C, coll[0], cp)  # the transient logical-order context
        base = torch.zeros_like(base)
    else:
        arena_writes(lat, pk, rik, rig, slots, base, start, n_valid, latent.view(B, T, KV_LORA),
                     k_i.view(B, T, IDX_DIM), g_i.view(B, T, IDX_DIM), w["idx_ape"])
    pos = start[:, None] + torch.arange(T, device=x.device, dtype=torch.int32)[None, :]  # [B, T]
    if T == 1:
        sc = arena_scores(q_idx.view(B, IDX_HEADS, IDX_DIM), wts.view(B, IDX_HEADS), pk, base, P, n)
        poolsel = select_pools(sc.view(B, 1, P), pos, tie="lift")  # [B, 1, P]
        o = _arena_decode_attn(q.view(B, Hl, QK_DIM), w, lat, base, poolsel.view(B, P), pos.view(B))
        y = lin(o.reshape(B, Hl * V_DIM), w["o"]).float().view(B, 1, HIDDEN)
        if debug:
            return {"y": y, "scores": sc.view(B, 1, P), "poolsel": poolsel}
        return y
    assert B == 1, B
    sel_t = None
    ut = union_t_on(C) and not rowsplit  # issue #74 / #75: the front packs its mask across rows (`pack_rows_t`)
    pos = valid_end_pos(pos, start, n_valid, end) if union_t_on(C) else pos  # a union bucket: no row past the valid end
    if split and ut:
        tp = T // own_rows.shape[0]
        nr = own_rows.shape[0]
        wv = wts.view(T, IDX_HEADS).index_select(0, own_rows)
        posr = pos.index_select(1, own_rows)
        if front_long_t_ok(nr, C):  # issue #75 + #74: the fused front emits the row-packed form itself
            st_own, sc = prefill_front_long(q_idx.view(nr, IDX_HEADS, IDX_DIM), wv, pk, base, posr.view(nr), P, debug,
                                            rows_t=True)
        else:
            sc = arena_scores(q_idx.view(nr, IDX_HEADS, IDX_DIM), wv, pk, base.expand(nr), P, nr)
            st_own = pack_rows_t(select_pools(sc.view(1, nr, P), posr, tie="lift").view(nr, P))
        sel_t, dup = _gather_own(st_own, mask_gather, T // 128 * P)  # (dup: plan 1's whole blocks, chunk order)
        sel_t = sel_t.view(T // 128 * P, 16)
        poolsel, row_tp = None, (1 if dup else tp)
    elif split:
        tp = T // own_rows.shape[0]
        nr = own_rows.shape[0]
        qv = q_idx.view(nr, IDX_HEADS, IDX_DIM)  # projected for the own rows only (`project(idx_rows=...)`)
        wv = wts.view(T, IDX_HEADS).index_select(0, own_rows)
        posr = pos.index_select(1, own_rows)
        # the own rows' mask bit-packed into bf16 VALUES 0..255 (j15: a uint8 bitcast of gathered bf16 pairs fed to
        # the kernel failed neuronx-cc; j16: a 268 MB bf16 mask gather left the 256k bucket's NEFF unloadable),
        # gathered over the TP group (P / 8 values per row) and unpacked by the kernel per superblock, in the gathered
        # (rank, block, row) order: no [T, P] mask anywhere
        if front_long_ok(nr, C):  # issue #75: scores + exact top-512 + packing in one kernel
            sel_own, sc = prefill_front_long(qv, wv, pk, base, posr.view(nr), P, debug)
        else:
            sc = arena_scores(qv, wv, pk, base.expand(nr), P, nr)  # one request: one pooled-key read for all own rows
            sel_own = pack_pools(select_pools(sc.view(1, nr, P), posr, tie="lift").view(nr, P))
        poolsel, dup = _gather_own(sel_own, mask_gather, T)
        poolsel = poolsel.view(T, P // 8)
        if rowsplit:  # gathered row (k, j) is chunk row j tp + k
            t_ = torch.arange(T, device=x.device, dtype=torch.int64)
            poolsel = poolsel.index_select(0, (t_ % tp) * nr + t_ // tp)
            row_tp = 1
        else:
            row_tp = 1 if dup else tp
        poolsel = poolsel.view(1, T, P // 8)
    else:
        if ut and front_long_t_ok(T, C):  # issue #75 + #74: the fused front, row-packed output
            sel_t, sc = prefill_front_long(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pk, base,
                                           pos.view(T), P, debug, rows_t=True)
            poolsel = None
        elif ut:  # the torch front (flag off, or a row layout the fused front does not take)
            sc = arena_scores(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pk, base.expand(T), P, T)
            sel_t = pack_rows_t(select_pools(sc.view(1, T, P), pos, tie="lift").view(T, P))
            poolsel = None
        elif front_long_ok(T, C):  # issue #75
            poolsel, sc = prefill_front_long(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pk, base,
                                             pos.view(T), P, debug)
            poolsel = poolsel.view(1, T, P // 8)
        else:
            sc = arena_scores(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pk, base.expand(T), P, T)
            poolsel = pack_pools(select_pools(sc.view(1, T, P), pos, tie="lift")).view(1, T, P // 8)
        row_tp = 1
    if front_only:  # plan 30: the selection as gathered, nothing past it
        return _front_only_out(sel_t, sc, row_tp)
    o = arena_prefill_attn(q.view(1, T, Hl, QK_DIM), w, lat, base, start, poolsel, pos, C, row_tp, sel_t=sel_t)
    y = lin(o.reshape(T, Hl * V_DIM), w["o"]).float().view(1, T, HIDDEN)
    if debug:
        poolsel = unpack_rows_t(sel_t, P) if sel_t is not None else unpack_pools(poolsel.view(T, P // 8))
        if row_tp > 1:
            poolsel = split_unpermute(poolsel, row_tp)
        elif rowsplit:  # (the scores are the own rows')
            pass
        return {"y": y, "scores": sc, "poolsel": poolsel.unsqueeze(0)}
    return y


# ----------------------------------------------------------------------------- AgentX stage 3a: the CP-striped arena
#
# Design study 001 stage 3a. With ARENA_CP = W > 1 (the TP group size) every DP group's DSA arena (latent + pooled keys
# of every DSA layer, the MTP layer's too) is striped over the W TP ranks of the group: the scheduler addresses a
# LOGICAL arena of W x NTOK tokens (NTOK = a rank's physical arena), logical page p (ARENA_PAGE tokens) lives on rank
# p % W at physical page p // W. A request's extent starts on a stripe boundary (base a multiple of STRIPE = W x
# ARENA_PAGE), so page i of every extent lives on rank i % W and a prefix-cache page copy (src page i -> dst page i of
# two extents) stays on one rank. Logical tokens [0, STRIPE) = physical page 0 of every rank = the scratch page.
#   rank encoding: the arena keyword `base` carries base + tp_rank (base is a multiple of STRIPE, tp_rank < W), so the
#   region graphs are rank-invariant (one NEFF per shape) and need no extra input; padded rows pass 0 + tp_rank.
#   writes: each rank writes only the tokens / pools of its own pages; every other row goes to the scratch page.
#   decode (T == 1): rank r scores its own pools (local pool l = 512 k + i is the extent's pool 512 (W k + r) + i;
#     ascending l is ascending global index), takes the exact local top-512 of its visible pools (ties -> lower index),
#     all-gathers the candidates (score, global index) over the TP group and merge-selects the exact global top-512 of
#     the W x 512 candidates (`cp_merge_select`, ties -> lower global index): the union of the local top-512 sets holds
#     the global top-512 (`cp_merge_select` docstring), so the selection is `select_pools`' set. Attention is
#     flash-decoding: q_lat all-gathered (all 64 heads), each rank attends its own selected pools (+ the open pool's
#     tail if it owns it) with `dsa_decode_nki.dsa_decode_tkg_lse` (normalised o and its (max, sum)), the log-sum-exp of
#     the W partials is formed from all-gathered statistics in stripe order (identical on every rank), each rank weights
#     its partial by exp(lse_r - lse) in fp32 and a reduce-scatter by head sums the weighted partials (each head's sum
#     lives on its own rank; the collective's fixed order: deterministic).
#   prefill (T > 1): the request's latent / pooled-key pages of the context bucket are all-gathered over the TP group
#     (after the chunk's writes) into a transient logical-order context [C, 512] / [C / 4, 128], and the stage-0 prefill
#     (row-split front, `dsa_prefill_attn_arena`) runs on it at base 0, unchanged.
CP_SEG_FROM_TOKENS = 262144  # the CP prefill gathers the whole context up to this many (logical) tokens (every
#   AGENTX_C22 bucket); above it (1M contexts) the attention runs per context segment, at any stripe width
CP_SEG_TOKENS = 131072  # (logical) tokens per segment, rounded down to whole stripes (>= one stripe): 128 MiB of latent


def cp_seg_pages(cp: int) -> int:
    """Logical pages per prefill context segment: CP_SEG_TOKENS in whole stripes of cp pages, at least one stripe."""
    return max(cp, (CP_SEG_TOKENS // ARENA_PAGE) // cp * cp)
ARENA_CP = 1  # 1: the replicated arena (stages 0-2); W > 1: striped over W ranks (the engine sets it: EngineConfig)
CP_DECODE_ROWS = 4  # rows per call of the 64-head decode kernel ((B / 2) * 64 <= 128)
_CP_BIG = float(1 << 24)  # an invalid candidate's global index (above every pool index; exact in fp32)


def stripe(cp: int) -> int:
    """Tokens per stripe (one page on each of the cp ranks): the extent alignment of a striped arena."""
    return ARENA_PAGE * cp


def cp_split_base(base, cp: int):
    """The arena keyword base (base + tp_rank) -> (base [..] int32, rank [..] int32)."""
    r = torch.remainder(base, cp)
    return base - r, r


def cp_phys(tok, cp: int):
    """Logical arena token(s) -> (owner rank, physical token) (int tensors)."""
    page = torch.div(tok, ARENA_PAGE, rounding_mode="floor")
    return torch.remainder(page, cp), torch.div(page, cp, rounding_mode="floor") * ARENA_PAGE + torch.remainder(
        tok, ARENA_PAGE)


def cp_local_pages(C: int, cp: int) -> int:
    """Pages of a request's context bucket C that a rank holds (static; the last stripe may be partly past C)."""
    return -(-C // stripe(cp))


def cp_local_pool_index(n_loc: int, rank, cp: int):
    """Global pool index of each local pool l < n_loc * 512 of rank `rank` ([B] int tensor) -> [B, n_loc * 512] int32."""
    l = torch.arange(n_loc * PK_PAGE, device=rank.device, dtype=torch.int32)
    return ((l[None, :] // PK_PAGE) * cp + rank.to(torch.int32)[:, None]) * PK_PAGE + l[None, :] % PK_PAGE


def arena_writes_cp(lat, pk, rik, rig, slots, base_r, start, n_valid, latent, k_i, g_i, ape, cp: int):
    """`arena_writes` on a striped arena (base_r = base + tp_rank): the same values, each token / pool written by the
    rank that owns its page, every other row to the scratch page (row r -> physical token r, pool r)."""
    B, T, _ = latent.shape
    assert B * T <= ARENA_SCRATCH, (B, T)
    dev = latent.device
    base, rank = cp_split_base(base_r, cp)
    t = torch.arange(T, device=dev, dtype=torch.int32)
    pos = start[:, None] + t[None, :]
    own, ptok = cp_phys(base[:, None] + pos, cp)
    valid = (t[None, :] < n_valid[:, None]) & (own == rank[:, None])
    rid = _row_ids(B, T, dev)
    widx = torch.where(valid, ptok, rid)
    lat[widx.reshape(-1).long()] = latent.reshape(B * T, KV_LORA).to(lat.dtype)
    if T == 1:  # decode rows: ring write (every rank: the ring is replicated), the own pool on its owner
        ok = n_valid > 0
        rs = torch.where(ok, slots, torch.zeros_like(slots)).long()
        p1 = start.long()
        ri = torch.remainder(p1, RING)
        rik[rs, ri] = k_i.view(B, IDX_DIM).to(rik.dtype)
        rig[rs, ri] = g_i.view(B, IDX_DIM).to(rig.dtype)
        j = torch.div(p1, KPOOL, rounding_mode="floor")
        tok = torch.remainder(j[:, None] * KPOOL + torch.arange(KPOOL, device=dev)[None, :], RING)
        own_k = pool_keys(rik[rs[:, None], tok], rig[rs[:, None], tok], ape).view(B, IDX_DIM)
        pidx = torch.where(ok & valid.view(B), torch.div(ptok.view(B), KPOOL, rounding_mode="floor"),
                           rid.view(B)).long()
        pk[pidx] = own_k.to(pk.dtype)
        return
    assert B == 1 and T % KPOOL == 0, (B, T)
    nv = n_valid[0]
    r = nv - RING + torch.arange(RING, device=dev, dtype=torch.int32)
    okr = r >= 0
    rr = torch.clamp(r, min=0).long()
    rs = torch.where(okr, slots[0].expand(RING), torch.zeros_like(r)).long()
    ri = torch.where(okr, torch.remainder(start[0] + r, RING), torch.arange(RING, device=dev, dtype=torch.int32)).long()
    rik[rs, ri] = k_i.view(T, IDX_DIM)[rr].to(rik.dtype)
    rig[rs, ri] = g_i.view(T, IDX_DIM)[rr].to(rig.dtype)
    pc = pool_keys(k_i.view(1, T, IDX_DIM), g_i.view(1, T, IDX_DIM), ape).view(T // KPOOL, IDX_DIM)
    i = torch.arange(T // KPOOL, device=dev, dtype=torch.int32)
    pv = valid.view(T)[::KPOOL]  # a pool's tokens share its first token's page: (4 i < n_valid) & owned
    pidx = torch.where(pv, torch.div(ptok.view(T)[::KPOOL], KPOOL, rounding_mode="floor"), i)
    pk[pidx.long()] = pc.to(pk.dtype)


def cp_local_select(sc, gidx, nvis):
    """Rank-local candidates: sc [B, Pl] fp32 local scores, gidx [B, Pl] int32 their global pool indices (ascending),
    nvis [B] visible pools -> (sel [B, Pl] bool: the exact top-512 of the visible local pools, ties -> lower index; all
    of them when <= 512 are visible)."""
    Pl = sc.shape[-1]
    vis = gidx < nvis[:, None]
    if Pl <= TOPK_POOLS:
        return vis
    sc = torch.where(sc == 0, torch.zeros_like(sc), sc)
    vals = torch.where(vis, sc, torch.full_like(sc, float("-inf")))
    kth = _kth_radix(vals, TOPK_POOLS, bits=RADIX_BITS_SMALL if sc.shape[0] <= RADIX_SMALL_ROWS else 1)
    top = _topk_exact_lift(vals, TOPK_POOLS, kth)
    nloc = vis.to(torch.float32).sum(-1, keepdim=True)
    return vis & (top | (nloc <= TOPK_POOLS))


def cp_merge_select(cs, cj, k: int = TOPK_POOLS):
    """Exact merge-select of the global top-k from the all-gathered local candidates: cs [B, M] fp32 scores (-inf =
    no candidate), cj [B, M] fp32 global pool indices (distinct among valid candidates) -> keep [B, M] bool.

    The rule is the replicated one (`select_pools`): the k largest scores, ties -> lower global pool index; every
    candidate when <= k are valid. Exactness: let G be the global top-k under the total order (score desc, index asc).
    A pool x in G on rank r has fewer than k pools above it globally, hence fewer than k above it among rank r's pools,
    and rank r's local order (ascending local index = ascending global index) is the same total order: x is in rank
    r's local top-k. So G is inside the candidate union U, and G is the top-k of U (every u in U \\ G has all of G above
    it). The k-th value is found by `_kth_radix`, the ties at it by binary lifting over the global index (counts exact
    in fp32)."""
    valid = cs > float("-inf")
    nval = valid.to(torch.float32).sum(-1, keepdim=True)
    cs = torch.where(cs == 0, torch.zeros_like(cs), cs)
    kth = _kth_radix(cs, k, bits=1)
    kk = kth[..., None]
    gt = cs > kk
    eq = (cs == kk) & valid
    need = k - gt.to(torch.float32).sum(-1, keepdim=True)
    eqf = eq.to(torch.float32)
    lo = torch.zeros_like(need)
    bit = float(1 << 19)  # pool indices < 2^19 (contexts up to 2,097,152 tokens; exact in fp32)
    while bit >= 1:  # the largest lo with #(ties of index < lo) < need: the need-th tie has index lo
        cand = lo + bit
        c = (eqf * (cj < cand).to(torch.float32)).sum(-1, keepdim=True)
        lo = torch.where(c < need, cand, lo)
        bit /= 2
    top = gt | (eq & (cj <= lo))
    return valid & (top | (nval <= k))


# uc-c1 plan 5: the CP decode site's selections as NKI kernels (`dsa_cp_select_nki`): the local exact top-512 + its
# compaction (`cp_local_select` + `compact_pools`) and the merge-select over the cp x 512 all-gathered candidates
# (`cp_merge_select` + this rank's slice), the same rule bit for bit. "torch": the reference functions (the parent
# revision's graph). The kernels serve a local pool count Pl in (512, CP_SELECT_MAX_POOLS] (up to
# dsa_cp_select_nki.NT_MAX * 128 = 32768, the 1,048,576 bucket at cp 8, using GpSimd-free one-hot matmul compaction)
# and B <= 16 rows per call; any other shape runs the torch functions. glm-agentx-uc-c32 plan 11: a site of more rows
# (the decode-only replica's 24 / 32-row verify buckets) calls both kernels once per row chunk of <= 16 rows
# (`cp_select_row_chunks`), the same rule row for row.
CP_SELECT = "nki"
CP_SELECT_MAX_POOLS = 32768
CP_SELECT_MAX_ROWS = 16
_CP_SELECT_OVERRIDE = None  # test hook: (local(sc, base_r, start, cp=, debug=[, cand=1]) -> sel [, cand] [, pick],
#   merge(g, base_r, cp=, debug=) -> keep fp32 [, keep_all fp32][, local_qk(q, wts, pkc, base_r, start, cp=, debug=) ->
#   (sel, cand [, sc, pick])]) in the kernels' contract (`cp_local_select_ref`, `cp_merge_select_ref`,
#   `cp_local_select_qk_ref`; local_qk only at CP_FUSE 2)


def _make_cp_select_kernels():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import dsa_cp_select_nki as K
    except ImportError:
        return None
    assert CP_SELECT_MAX_POOLS <= K.NT_MAX * 128 and K.TOPK == TOPK_POOLS == PK_PAGE, (K.NT_MAX, K.TOPK, PK_PAGE)
    return wrap_nki(nki.jit(K.cp_local_select_tkg)), wrap_nki(nki.jit(K.cp_merge_select_tkg))


_CP_SELECT = _make_cp_select_kernels()


def use_cp_select(fns):
    """Route the CP select kernels to fns = (local, merge[, local_qk]) (tests: `CP_SELECT_REF`, or a CPU-simulated
    kernel); None restores the NKI kernels. Returns the previous override."""
    global _CP_SELECT_OVERRIDE
    prev, _CP_SELECT_OVERRIDE = _CP_SELECT_OVERRIDE, fns
    return prev


def _cp_select_rows_ok(B: int) -> bool:
    """Static: one select-kernel call serves B rows (an even B on the LNC2 grid, an odd one on one program up to half
    of CP_SELECT_MAX_ROWS)."""
    return 0 < B <= CP_SELECT_MAX_ROWS and (B % 2 == 0 or B <= CP_SELECT_MAX_ROWS // 2)


def cp_select_row_chunks(B: int, n: int = 1) -> tuple[tuple[int, int], ...]:
    """glm-agentx-uc-c32 plan 11 (static): the select kernels' calls [i, j) of a B-row `cp_decode` site: one call of B
    rows up to CP_SELECT_MAX_ROWS, else chunks of CP_SELECT_MAX_ROWS rows and the remainder (an odd remainder above half
    the cap ends in a one-row call). Exact row for row: a row's local selection reads only its own scores, base and
    position, its merge only its own all-gathered candidates (24 rows: 16 + 8; 32 rows: 16 + 16)."""
    if B <= CP_SELECT_MAX_ROWS:
        return ((0, B),) if B > 0 else ()
    out, i = [], 0
    while i < B:
        j = min(B, i + (CP_SELECT_MAX_ROWS if n != 3 else 12))  # (3-row requests: whole ones, 24 rows = 12 + 12)
        if not _cp_select_rows_ok(j - i):
            j -= 1  # an odd remainder in (cap / 2, cap): its last row in a call of its own
        out.append((i, j))
        i = j
    return tuple(out)


def cp_select_uses_kernel(B: int, Pl: int, cp: int, select: str | None = None) -> bool:
    """Static: does `cp_decode` at B rows, Pl local pools and stripe width cp run the select kernels (one call per
    `cp_select_row_chunks(B)` chunk)? select: the route ("nki" | "torch"; None: CP_SELECT)."""
    return ((CP_SELECT if select is None else select) == "nki" and cp > 1 and cp & (cp - 1) == 0
            and TOPK_POOLS < Pl <= CP_SELECT_MAX_POOLS and Pl % TOPK_POOLS == 0
            and B > 0 and all(_cp_select_rows_ok(j - i) for i, j in cp_select_row_chunks(B)))


def _row_chunk(ts, i: int, j: int, B: int):
    """Rows [i, j) of each tensor of ts (dim 0); ts itself when [i, j) is every row (the one-call site's graph keeps
    the parent revision's ops: no slice)."""
    return tuple(ts) if (i, j) == (0, B) else tuple(t[i:j] for t in ts)


def _cat_rows(ts):
    """The row chunks' outputs back in row order (dim 0); a single chunk's as it is."""
    return ts[0] if len(ts) == 1 else torch.cat(ts, 0)


def cp_local_g0(Pl: int, cp: int, device=None):
    """The local kernel's static pool key: g0(l) = gidx(l) - 512 rank = l + (l // 512) (cp - 1) 512 -> [Pl] int32."""
    l = torch.arange(Pl, device=device, dtype=torch.int32)
    return l + torch.div(l, PK_PAGE, rounding_mode="floor") * ((cp - 1) * PK_PAGE)


def cp_local_select_ref(sc, base_r, start, cp: int, debug: int = 0, cand: int = 0):
    """`dsa_cp_select_nki.cp_local_select_tkg`'s contract in torch: sc [B, Pl] fp32, base_r / start [B] int32 -> sel
    [B, 512] int32 (`cp_local_select` + `compact_reference`, exactly as `cp_decode`'s torch path) (+ cand [B, 2, 512]
    fp32 with cand=1: `cp_candidates`) (+ pick [B, Pl] fp32)."""
    B, Pl = sc.shape
    _, rank = cp_split_base(base_r, cp)
    gidx = cp_local_pool_index(Pl // PK_PAGE, rank, cp)
    pick = cp_local_select(sc, gidx, torch.div(start + 1, KPOOL, rounding_mode="floor"))
    sel, _ = compact_reference(pick)
    outs = (sel,) + ((cp_candidates(sc, sel, gidx),) if cand else ()) + ((pick.to(torch.float32),) if debug else ())
    return outs[0] if len(outs) == 1 else outs


def cp_candidates(sc, sel, gidx, fill: float | None = None):
    """`cp_decode`'s merge candidates of the rank-local selection: sc [B, Pl] fp32, sel [B, 512] int32 (-1 pads), gidx
    [B, Pl] int32 -> [B, 2, 512] fp32 (score, global pool index; fill (None: -inf) and _CP_BIG on the empty slots), the
    tensor the CP all-gather takes."""
    B = sc.shape[0]
    si = sel.clamp(min=0).long()
    fill_ = torch.full_like(sc[:, :1], float("-inf") if fill is None else fill).expand(B, TOPK_POOLS)
    cs = torch.where(sel >= 0, sc.gather(1, si), fill_)
    cj = torch.where(sel >= 0, gidx.gather(1, si).to(torch.float32), torch.full_like(cs, _CP_BIG))
    return torch.stack([cs, cj], 1).contiguous()


def cp_merge_select_ref(g, base_r, cp: int, debug: int = 0):
    """`dsa_cp_select_nki.cp_merge_select_tkg`'s contract in torch: g the flat all-gather [cp * B * 2 * 512] fp32, base_r
    [B] int32 -> keep [B, 512] fp32 (this rank's slice of `cp_merge_select`) (+ keep_all [B, cp * 512] fp32)."""
    B = base_r.shape[0]
    _, rank = cp_split_base(base_r, cp)
    gg = g.view(cp, B, 2, TOPK_POOLS)
    gs = gg[:, :, 0].permute(1, 0, 2).reshape(B, cp * TOPK_POOLS)
    gj = gg[:, :, 1].permute(1, 0, 2).reshape(B, cp * TOPK_POOLS)
    keep_all = cp_merge_select(gs, gj).to(torch.float32)
    keep = keep_all.view(B, cp, TOPK_POOLS).gather(1, rank.long().view(B, 1, 1).expand(B, 1, TOPK_POOLS))[:, 0]
    return (keep, keep_all) if debug else keep


def cp_local_select_qk_ref(q, wts, pkc, base_r, start, cp: int, debug: int = 0):
    """`dsa_cp_select_nki.cp_local_select_qk_tkg`'s contract in torch: q [B, 32, 128] bf16, wts [B, 32] fp32, pkc [R,
    Pl, 128] bf16 (request j's keys for rows j n .. j n + n - 1, n = B / R) -> (sel, cand[, sc, pick]):
    `arena_scores`' expression on the gathered keys, then `cp_local_select_ref(cand=1)`."""
    B, R = q.shape[0], pkc.shape[0]
    s = torch.matmul(q.reshape(R, B // R * IDX_HEADS, IDX_DIM).float(), pkc.transpose(1, 2).float())
    s = F.relu(s * (IDX_DIM ** -0.5)).view(B, IDX_HEADS, -1)
    sc = (s * wts.view(B, IDX_HEADS, 1)).sum(1)
    out = cp_local_select_ref(sc, base_r, start, cp, debug=debug, cand=1)
    return (out[0], out[1], sc, out[2]) if debug else out


CP_SELECT_REF = (cp_local_select_ref, cp_merge_select_ref, cp_local_select_qk_ref)
# (`cp_decode`'s empty candidate slots carry score -inf and index _CP_BIG. Compiled, that -inf reaches the merge
# kernel as -FLT_MAX (j15), so the kernel takes validity from the index and never from the score.)


# Issue #21: the CP decode site fusion level, set per engine from its profile (EngineConfig.dsa_cp_fuse -> `set_cp_fuse`;
# 2 on the AgentX C1 profiles and the P/D decode pool AGENTX_UC_C32_PD_D, 0 elsewhere). It applies to `cp_decode` calls
# on the select kernels whose rows are grouped per request (`_fuse_level`): one request's rows (B == n: the C1 solo
# verify block) at the profile's level, and (glm-agentx-uc-c32 plan 9 step 3) the multi-request verify blocks of the
# profile's rows (`CP_FUSE_ROWS`: D's 16 / 24 rows = 4 / 6 requests x 4) at level 2 where the scores fit the kernel
# (`_qk_ok`); every other call runs the unfused site.
# - 1 (bitwise the unfused site): the local select kernel also emits the merge candidates [B, 2, 512] (score, global
#   index: `cp_candidates`, the cs / cj gathers + stack), and the 64-head attention kernel builds its gather list, key
#   mask, open-pool row and tail mask from (sel, keep, base_r, start) (`dsa_decode_nki.dsa_decode_tkg_lse_cp`: in place
#   of `decode_kernel_args_cp` and the tail ops).
# - 2 (not bitwise): level 1 plus the rank-local indexer scores in the local select kernel (`cp_local_select_qk_tkg`, fed
#   the torch page gather `arena_pk_ctx`): `arena_scores`' expression up to the order of its fp32 sums, the selection
#   exact on the kernel's own scores (round 14's front contract). Only at CP_FUSE_SCORES_MIN_POOLS <= Pl <=
#   CP_FUSE_SCORES_MAX_POOLS (`_qk_ok`); level 1 below.
# - 3 (glm-agentx-uc-c32 plan 40 step 2; bitwise level 2): the profile's multi-request blocks where level 2 runs (the
#   scores in the kernel, `_qk_ok`) run the whole site from the page gather to the attention as ONE NKI program
#   (`dsa_cp_site_nki.cp_site_cc_tkg`: in-kernel pk gather, level-2 scores / select / compaction / candidates, the
#   candidates' TP all-gather in the kernel (one per request group), merge, the 64-head attention per row pair, the
#   request groups pipelined); the q path and the lse combine / reduce-scatter / w_uv stay as at level 2. Solo blocks
#   run level 2, every other block as at level 2 (level 0 below Pl 8192).
CP_FUSE = 0
CP_FUSE_ROWS = frozenset()  # plan 9 step 3: the (B, n) multi-request blocks fused at level 2 (`set_cp_fuse` rows)
CP_SITE_WORLD = 0  # plan 40 step 2: the collective world of the level-3 site's TP all-gather (the engine sets it)
CP_FUSE_SCORES_MIN_POOLS = 8192  # device (B 4, cp 8): Pl 1024 / 4096 run 5 / 12 us slower per site than level 1
CP_FUSE_SCORES_MAX_POOLS = 32768  # the select kernel's limit (the 1,048,576 bucket at cp 8)
_CP_FUSE_KERNELS = None  # (local + candidates, local with the scores, attention) callers: `cp_fuse_kernels`


def cp_fuse_kernels():
    """The fused site's own kernels (`dsa_cp_select_nki.cp_local_select_cand_tkg` / `cp_local_select_qk_tkg`,
    `dsa_decode_nki.dsa_decode_tkg_lse_cp`) as `wrap_nki` callers, built on first use outside any traced region
    (`set_cp_fuse`; not at import: registering them would renumber the kernels registered after them, so a level-0
    engine registers exactly the unfused site's kernels); None on a CPU-only host without nki / libtorch_neuronx_lite."""
    global _CP_FUSE_KERNELS
    if _CP_FUSE_KERNELS is None:
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from . import dsa_cp_select_nki as K
            from .dsa_decode_nki import dsa_decode_tkg_lse_cp
        except ImportError:
            return None
        _CP_FUSE_KERNELS = (wrap_nki(nki.jit(K.cp_local_select_cand_tkg)), wrap_nki(nki.jit(K.cp_local_select_qk_tkg)),
                            wrap_nki(nki.jit(dsa_decode_tkg_lse_cp)))
    return _CP_FUSE_KERNELS


def set_cp_fuse(level: int, rows=(), world: int | None = None) -> None:
    """Set CP_FUSE (0 / 1 / 2 / 3 / 4) and CP_FUSE_ROWS (plan 9 step 3: the (B, n) multi-request verify blocks fused at
    level 2; the profile's). The engine calls it beside `ARENA_CP`, on every rank before any region is traced; a level
    >= 1 builds the fused site's kernels then (`cp_fuse_kernels`), level 3 (plan 40) also the one-program site
    (`cp_site_kernel`), its all-gather over the contiguous TP groups of the collective world `world` (None: the engine's
    CP_SITE_WORLD), level 4 (plan 53) also the re-pipelined site (`cp_site_kernels`)."""
    global CP_FUSE, CP_FUSE_ROWS, CP_SITE_WORLD
    world = CP_SITE_WORLD if world is None else int(world)
    assert level in (0, 1, 2, 3, 4), ("dsa_cp_fuse: 0, 1, 2, 3 or 4", level)
    assert level < 3 or world >= 2, ("dsa_cp_fuse 3 / 4 needs the collective world of its TP all-gathers", world)
    CP_FUSE = int(level)
    CP_FUSE_ROWS = frozenset((int(B), int(n)) for B, n in rows)
    CP_SITE_WORLD = world
    if CP_FUSE:
        cp_fuse_kernels()
    if CP_FUSE >= 3:
        cp_site_kernels(CP_FUSE)


_CP_SITE_KERNEL = None  # plan 40 step 2: the one-program site's `wrap_nki` caller (`cp_site_kernel`)
_CP_SITE_OVERRIDE = None  # test hook: fn(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp=, n=, Pl=, world=)


def cp_site_kernel():
    """Plan 40 step 2: `dsa_cp_site_nki.cp_site_cc_tkg` as a `wrap_nki` caller, built on first use outside any traced
    region (`set_cp_fuse` at level 3), with the lite runtime's collective detection extended to its name (a region
    whose only collective is the kernel's would otherwise load without collective context); None on a CPU-only host."""
    global _CP_SITE_KERNEL
    if _CP_SITE_KERNEL is None:
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from . import dsa_cp_site_nki as SK
        except ImportError:
            return None
        install_site_collective_detection()
        _CP_SITE_KERNEL = wrap_nki(nki.jit(SK.cp_site_cc_tkg))
    return _CP_SITE_KERNEL


def install_site_collective_detection() -> bool:
    """Plan 40 step 2 (`mhc_l64_nki.install_collective_detection`'s form): libtorch_neuronx_lite loads a graph with
    collective context only when `_has_collectives_in_graph` finds a c10d collective or a flagged kernel; `wrap_nki`
    kernels carry no flag. Wrap the detector to also report the wrap_nki kernels whose name starts with
    `dsa_cp_site_nki.CC_PREFIX`. Idempotent (chains with the other detectors); False without the lite runtime."""
    try:
        from libtorch_neuronx_lite._compiler.neuron_dynamo_backend import backend as B
        from libtorch_neuronx_lite.nki import nki_hop as H

        from .dsa_cp_site_nki import CC_PREFIX
    except ImportError:
        return False
    if getattr(B._has_collectives_in_graph, "_p40_cc", False):
        return True
    orig = B._has_collectives_in_graph

    def name(f):
        return getattr(f, "__name__", None) or getattr(getattr(f, "func", None), "__name__", "") or ""

    def has_cc(gm):
        if orig(gm):
            return True
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target is H.nki_kernel_wrapper:
                if name(H.kernel_registry.get_func(node.kwargs["kernel_idx"])).startswith(CC_PREFIX):
                    return True
        return False

    for flag in ("_glm_cc", "_dl_cc"):  # keep the chained detectors' idempotence flags visible
        if getattr(orig, flag, False):
            setattr(has_cc, flag, True)
    has_cc._p40_cc = True
    B._has_collectives_in_graph = has_cc
    return True


def use_cp_site_kernel(fn):
    """Route the level-3 site kernel to `fn` (tests: a CPU kernel or an emulation; rev=2: level 4); None restores."""
    global _CP_SITE_OVERRIDE
    prev, _CP_SITE_OVERRIDE = _CP_SITE_OVERRIDE, fn
    return prev


def _site_ok(B: int, n: int, Pl: int) -> bool:
    """Static: can the one-program site (`dsa_cp_site_nki`) run this block? 4 rows per request, whole requests on each
    program of the LNC2 grid (B a multiple of 8), Pl a multiple of 4096 (whole 32-pool key blocks per partition) up to
    the select kernel's 32768."""
    return n == 4 and B % 8 == 0 and B > n and Pl % 4096 == 0 and TOPK_POOLS < Pl <= CP_FUSE_SCORES_MAX_POOLS


def _cp_combine(o_part, st, w, lat, ag, rs, B: int, Hl: int, cp: int):
    """`cp_decode`'s tail after the attention (op for op at every level; glm-agentx-uc-c32 plan 40 step 2 moved it
    here unchanged): the lse combine over the stripe (its all-gather; fixed stripe order), the weighted partials'
    reduce-scatter (fp32), w_uv -> (o [B, Hl, 256], o_lat [B, Hl, 512] fp32)."""
    lse_r = torch.log(st[1]) - st[0]  # [B, H] fp32
    la = ag(lse_r.unsqueeze(0).contiguous()).view(cp, B, cp * Hl)  # stripe order, identical on every rank
    mx = la.max(0).values
    tot = torch.exp(la[0] - mx)
    for r in range(1, cp):  # fixed stripe order
        tot = tot + torch.exp(la[r] - mx)
    lse = mx + torch.log(tot)
    wgt = torch.exp(lse_r - lse)  # [B, H]
    contrib = (o_part.float() * wgt[..., None]).view(B, cp, Hl, KV_LORA).permute(1, 0, 2, 3).contiguous()
    o_lat = rs(contrib.view(cp * B, Hl * KV_LORA)).view(B, Hl, KV_LORA)  # this rank's heads, fp32
    return torch.einsum("bhr,hvr->bhv", o_lat.to(lat.dtype), w["w_uv"]), o_lat


PK_SITE_ROW = 32 * IDX_DIM  # the site kernel's pooled-key rows: 32 pools (8 KiB) per row of pk.view(-1, 4096)


def cp_site_call(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp: int, n: int, Pl: int, rev: int = 1, debug=0):
    """Plan 40 step 2: the level-3 site kernel, or (rev 2, plan 53) level 4's, or debug (`cp_site_call_rev`)."""
    if rev != 1 or debug:
        return cp_site_call_rev(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp, n, Pl, rev, debug)
    if _CP_SITE_OVERRIDE is not None:
        return _CP_SITE_OVERRIDE(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp=cp, n=n, Pl=Pl,
                                 world=CP_SITE_WORLD)
    if _CP_SITE_KERNEL is None:
        raise RuntimeError("dsa_cp_fuse 3 needs the site kernel (nki / libtorch_neuronx_lite) and `set_cp_fuse` "
                           "before tracing")
    return _CP_SITE_KERNEL[DECODE_PROGS](q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp=cp, n=n, Pl=Pl,
                                         world=CP_SITE_WORLD)


def _cp_select_kernel(i: int, cand: int = 0):
    """The `wrap_nki` caller of CP select kernel i (0 local, 1 merge, 2 local with the scores; cand=1 with i 0: the local
    kernel that also emits the merge candidates)."""
    fused = i == 2 or (i == 0 and cand)
    ks = _CP_FUSE_KERNELS if fused else _CP_SELECT
    if ks is None:
        raise RuntimeError("CP_SELECT 'nki' needs nki / libtorch_neuronx_lite (not importable)"
                           + (", and CP_FUSE `set_cp_fuse` before tracing" if fused else ""))
    return ks[i // 2] if fused else ks[i]


def _cp_select_call(i: int, *args, cp: int, debug: int, cand: int = 0):
    """CP select kernel i (`_cp_select_kernel`) on args over the LNC2 grid (1 program for an odd B), or its test
    override."""
    if _CP_SELECT_OVERRIDE is not None:
        return _CP_SELECT_OVERRIDE[i](*args, cp=cp, debug=debug, **({"cand": 1} if cand else {}))
    B = args[1].shape[0]
    return _cp_select_kernel(i, cand)[2 if B % 2 == 0 else 1](*args, cp=cp, debug=debug)


def _fuse_level(fuse: int | None, kern: bool, B: int, n: int, Pl: int = 0) -> int:
    """Static: the fusion level `cp_decode` runs (fuse None: CP_FUSE): 0 unless the select kernels run (`kern`) on rows
    grouped per request. One request's rows (B == n, issue #21's solo block): the level. Several requests (B = R n,
    R > 1; glm-agentx-uc-c32 plan 9 step 3): only a block of the profile's (`CP_FUSE_ROWS`) at level 2 with the scores
    in the kernel (`_qk_ok`: Pl >= CP_FUSE_SCORES_MIN_POOLS), else 0 (the unfused site; no level 1 there).
    glm-agentx-uc-c32 plan 40 step 2: at level 3 such a block runs 3 (the one-program site) where it fits the site
    kernel (`_site_ok`), a solo block 2. Plan 53: at level 4 the same blocks run 4 (the re-pipelined site)."""
    lvl = int(CP_FUSE if fuse is None else fuse)
    if not kern or B % n:
        return 0
    if B == n:
        return min(lvl, 2)  # plan 40: levels 3 / 4 are the multi-request site's; a solo block runs level 2
    if lvl >= 2 and (B, n) in CP_FUSE_ROWS and _qk_ok(B, n, Pl):
        return min(lvl, 4) if lvl >= 3 and (_site_ok(B, n, Pl) or _site_n2_ok(lvl, B, n, Pl)) else 2  # plan 40 / 53
    return 0


def _qk_ok(B: int, n: int, Pl: int) -> bool:
    """Static: can `cp_decode` run the in-kernel scores (CP_FUSE 2)? Rows grouped per request (B = R n) with <= 4 rows
    of one request in each program of the LNC2 grid (the [(row, head), 128] query tile; the B 16 verify block of 4
    requests x 4 rows: 2 requests per program), CP_FUSE_SCORES_MIN_POOLS <= Pl <= CP_FUSE_SCORES_MAX_POOLS (below:
    slower than the torch scores on device; above: the select kernel's limit)."""
    Bp = B // 2 if B % 2 == 0 else B  # one program's rows (`_cp_select_call`: the grid is 1 for an odd B)
    return B % n == 0 and min(n, Bp) <= 4 and CP_FUSE_SCORES_MIN_POOLS <= Pl <= CP_FUSE_SCORES_MAX_POOLS


_DECODE_LSE_CP_OVERRIDE = None  # test hook: fn(q_lat, lat_rows, sel, keep, base_r, start, cp=) -> (o_lat, stats)


def use_decode_lse_cp_kernel(fn):
    """Route the fused CP decode kernel to `fn` (tests: `decode_lse_cp_reference`); None restores the NKI kernel."""
    global _DECODE_LSE_CP_OVERRIDE
    prev, _DECODE_LSE_CP_OVERRIDE = _DECODE_LSE_CP_OVERRIDE, fn
    return prev


def decode_cp_tail(base, rank, start, cp: int):
    """The open pool of rows on a striped arena (tokens 4 op .. pos, attended by the rank owning its page), from (base,
    rank) = `cp_split_base(base_r, cp)`: (tail_row [B] its physical pool row (0 when not owned), tail_cnt [B] fp32 its
    visible tokens on this rank (0 when not owned)), as the unfused `cp_decode` passes them to
    `decode_kernel_args_cp`."""
    op = torch.div(start + 1, KPOOL, rounding_mode="floor")
    t_own, t_tok = cp_phys(base + op * KPOOL, cp)
    tcnt = torch.where(t_own == rank, (start + 1 - op * KPOOL).to(torch.float32), torch.zeros_like(start, dtype=torch.float32))
    trow = torch.where(t_own == rank, torch.div(t_tok, KPOOL, rounding_mode="floor"), torch.zeros_like(t_tok))
    return trow, tcnt


def decode_lse_cp_args(q_lat, lat, sel, keep, base_r, start, cp: int):
    """`dsa_decode_tkg_lse_cp`'s inputs -> the `dsa_decode_tkg_lse` arguments it builds in-kernel (torch, the unfused
    site's `decode_kernel_args_cp`). lat: the rank's physical arena [NTOK, 512] or its pool-row view [NTOK / 4, 2048]."""
    base, rank = cp_split_base(base_r, cp)
    pb = torch.div(torch.div(base, stripe(cp), rounding_mode="floor") * ARENA_PAGE, KPOOL,
                   rounding_mode="floor").to(torch.float32)
    trow, tcnt = decode_cp_tail(base, rank, start, cp)
    return decode_kernel_args_cp(q_lat, lat.view(-1, KV_LORA), pb, sel, keep > 0, trow.to(torch.float32), tcnt)


def decode_lse_cp_reference(q_lat, lat_rows, sel, keep, base_r, start, cp: int):
    """CPU fp32 reference of `dsa_decode_nki.dsa_decode_tkg_lse_cp` (tests): `decode_lse_reference` on
    `decode_lse_cp_args`."""
    return decode_lse_reference(*decode_lse_cp_args(q_lat, lat_rows, sel, keep, base_r, start, cp))


def decode_attn_lse_cp(q_lat, lat_rows, sel, keep, base_r, start, cp: int):
    if _DECODE_LSE_CP_OVERRIDE is not None:
        return _DECODE_LSE_CP_OVERRIDE(q_lat, lat_rows, sel, keep, base_r, start, cp=cp)
    if _CP_FUSE_KERNELS is None:
        raise RuntimeError("CP_FUSE needs the NKI kernels (nki / libtorch_neuronx_lite) and `set_cp_fuse` before tracing")
    return _CP_FUSE_KERNELS[2][DECODE_PROGS](q_lat, lat_rows, sel, keep, base_r, start, cp=cp)


def decode_kernel_args_cp(q_lat, lat, pbase, sel, keep, tail_row, tail_cnt):
    """The 64-head CP decode kernel's inputs: q_lat [B, H, 512] (all heads, scaled), lat [NTOK, 512] the rank's
    physical arena, pbase [B] float the request's first physical pool row, sel [B, 512] int32 local pool ids of the
    rank's candidates (-1: none), keep [B, 512] bool the merge's verdict on them, tail_row [B] float the open pool's
    physical pool row (any valid row when not owned), tail_cnt [B] float its visible tokens on this rank (0 when
    another rank owns it). Same layout and clamping as `decode_kernel_args`."""
    B = q_lat.shape[0]
    ntok, Rr = lat.shape
    P4 = ntok // KPOOL
    f32 = torch.float32
    dev = q_lat.device
    last = float(P4 - 1)
    self_ = sel.to(f32)
    on = (self_ >= 0) & keep
    rows = torch.where(on, pbase[:, None] + self_, pbase[:, None]).clamp(0.0, last)
    idxT = rows.view(B, DECODE_TILES, 128).permute(2, 0, 1).reshape(128, B * DECODE_TILES).to(torch.int32)
    orow = tail_row.clamp(0.0, last).to(torch.int32).view(1, B)
    neg = torch.full((), _NEG, dtype=f32, device=dev)
    zero = torch.zeros((), dtype=f32, device=dev)
    kp = torch.where(on, zero, neg).view(B, DECODE_TILES, 128).permute(2, 0, 1)
    Bp = B // DECODE_PROGS
    pp = torch.arange(128, device=dev, dtype=f32)[:, None]
    owner = torch.floor(pp / KPOOL)
    tok = pp - KPOOL * owner
    local = (torch.arange(B, device=dev, dtype=f32) % Bp)[None, :]
    tail = torch.where((owner == local) & (tok < tail_cnt[None, :]) & (pp < KPOOL * Bp), zero, neg)
    bias = torch.cat([kp, tail.unsqueeze(-1)], 2).reshape(128, B * (DECODE_TILES + 1))
    return (q_lat.contiguous(), lat.view(P4, KPOOL * Rr), idxT.contiguous(), orow, bias.contiguous())


def decode_lse_reference(q_lat, lat_rows, idxT, orow, bias):
    """CPU fp32 reference of `dsa_decode_nki.dsa_decode_tkg_lse` on its own arguments (tests, the startup self-test):
    -> (o_lat [B, H, 512] bf16, stats [2, B * H] fp32 (-max, sum exp(s - max)))."""
    B, H, R_ = q_lat.shape
    Bp = B // DECODE_PROGS
    rows = idxT.view(128, B, DECODE_TILES).permute(1, 2, 0).reshape(B, TOPK_POOLS).long()
    kb = bias.view(128, B, DECODE_TILES + 1)
    keys = lat_rows[rows].view(B, TOPK_POOLS * KPOOL, R_).float()
    kbias = kb[:, :, :DECODE_TILES].permute(1, 2, 0).reshape(B, TOPK_POOLS)
    kbias = kbias[:, :, None].expand(B, TOPK_POOLS, KPOOL).reshape(B, -1)
    tl = lat_rows[orow.view(B).long()].view(B, KPOOL, R_).float()
    tb = torch.stack([kb[KPOOL * (b % Bp):KPOOL * (b % Bp) + KPOOL, b, DECODE_TILES] for b in range(B)])
    K = torch.cat([keys, tl], 1)
    bb = torch.cat([kbias, tb], 1)
    s = torch.einsum("bhr,bkr->bhk", q_lat.float(), K) + bb[:, None, :]
    m = s.max(-1, keepdim=True).values
    e = torch.exp(s - m)
    den = e.sum(-1)
    o = torch.einsum("bhk,bkr->bhr", e, K) / den[..., None]
    return o.to(q_lat.dtype), torch.stack([-m[..., 0].reshape(-1), den.reshape(-1)])


def _make_decode_lse_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_decode_nki import dsa_decode_tkg_lse
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_decode_tkg_lse))


_DECODE_LSE = _make_decode_lse_kernel()
_DECODE_LSE_OVERRIDE = None  # test hook: fn(q_lat, lat_rows, idxT, orow, bias) -> (o_lat, stats)
_COMPACT_OVERRIDE = None  # test hook: fn(mask [B, P] bool) -> (sel [B, 512] int32 ascending, -1 pads; n [B])


def use_decode_lse_kernel(fn):
    """Route the CP decode kernel to `fn` (tests: `decode_lse_reference`); None restores the NKI kernel."""
    global _DECODE_LSE_OVERRIDE
    prev, _DECODE_LSE_OVERRIDE = _DECODE_LSE_OVERRIDE, fn
    return prev


def use_compact(fn):
    """Route `compact_pools` to `fn` (tests: a torch nonzero); None restores nkilib. Returns the previous override."""
    global _COMPACT_OVERRIDE
    prev, _COMPACT_OVERRIDE = _COMPACT_OVERRIDE, fn
    return prev


def compact_reference(mask):
    """`compact_pools`' result in torch (tests): ascending ids of the set entries, -1 pads, counts."""
    B, P = mask.shape
    j = torch.arange(P, dtype=torch.float32)
    key = torch.where(mask, P - j, torch.zeros_like(j))
    K = min(TOPK_POOLS, P)
    v, idx = torch.topk(key, K, dim=-1)
    sel = torch.where(v > 0, idx, torch.full_like(idx, -1)).to(torch.int32)
    if K < TOPK_POOLS:
        sel = F.pad(sel, (0, TOPK_POOLS - K), value=-1)
    return sel, mask.sum(-1).to(torch.int32)


def decode_attn_lse(args):
    if _DECODE_LSE_OVERRIDE is not None:
        return _DECODE_LSE_OVERRIDE(*args)
    if _DECODE_LSE is None:
        raise RuntimeError("the CP decode attention needs the NKI kernel (nki / libtorch_neuronx_lite)")
    return _DECODE_LSE[DECODE_PROGS](*args)


def cp_decode(x2, q, q_idx, wts, w, lat, pk, base_r, start, C: int, n: int, ag, rs, cp: int, debug: bool = False,
              select: str | None = None, fill=None, fuse: int | None = None, combine=None, ret_lat: bool = False):
    """The CP decode step after the projections and the writes (`arena_forward` T == 1 with ARENA_CP > 1): q [B, Hl,
    256] (this rank's heads), q_idx [B, 32, 128], wts [B, 32], lat / pk the rank's physical arena, base_r = base +
    tp_rank [B], start [B] -> o [B, Hl, 256] (this rank's heads). ag / rs: the TP all-gather / reduce-scatter (sum)
    along dim 0, rank order. select (None: CP_SELECT) / fill (None: -inf, the empty candidate slots' score): the
    self-test `dsa_cp_decode_select` passes them (route "nki" vs "torch", fill -FLT_MAX); no module state switches.
    fuse (None: CP_FUSE; issue #21; 0 / 1 / 2), on request-grouped rows with the select kernels (`_fuse_level`): 1: the
    candidates come from the local kernel and the attention kernel builds its own arguments (the empty slots' score is
    then -inf whatever `fill`: the merge kernel takes validity from the index), bitwise the unfused path; 2: also the
    scores in the local kernel (`_qk_ok` shapes); 3 / 4: `cp_site_call`. combine: `cp_combine_fn`; ret_lat: tests."""
    comb = cp_combine_fn(combine, B=q.shape[0], Hl=q.shape[1], cp=cp, C=C)  # plan 56 (static): `_cp_combine` or the NKI
    B, Hl, _ = q.shape
    dev = q.device
    base, rank = cp_split_base(base_r, cp)
    n_loc = cp_local_pages(C, cp)
    Pl = n_loc * PK_PAGE
    pbase_tok = torch.div(base, stripe(cp), rounding_mode="floor") * ARENA_PAGE  # the extent's first physical token
    kern = cp_select_uses_kernel(B, Pl, cp, select)  # uc-c1 plan 5 (static)
    lvl = _fuse_level(fuse, kern, B, n, Pl)  # issue #21 (static); plan 9 step 3: multi-request blocks by profile
    if lvl >= 3 and not debug:  # plan 40 step 2 / 53: the one-program site (bitwise level 2; debug: level 2's path)
        q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * SCALE
        qa = ag(q_lat.contiguous()).view(cp, B, Hl, KV_LORA).permute(1, 0, 2, 3).reshape(B, cp * Hl, KV_LORA)
        o_part, stf, _, _ = cp_site_call(q_idx.to(torch.bfloat16), wts, pk.view(-1, PK_SITE_ROW), base_r, start, qa,
                                         lat.view(lat.shape[0] // KPOOL, KPOOL * KV_LORA), cp, n, Pl, rev=lvl - 2)
        o, o_lat = comb(o_part, stf.view(2, B, cp * Hl), w, lat, ag, rs, B, Hl, cp)
        return o, (o_lat if ret_lat else None)
    lvl, fz = min(lvl, 2), lvl >= 1
    qk = lvl >= 2 and _qk_ok(B, n, Pl)
    sc = None if qk else arena_scores(q_idx, wts, pk, pbase_tok, Pl, n)  # [B, Pl] this rank's pools
    gidx = cp_local_pool_index(n_loc, rank, cp)  # [B, Pl]
    nvis = torch.div(start + 1, KPOOL, rounding_mode="floor")
    if qk:  # the scores in the local select kernel too
        if B == n:  # one request (issue #21's solo block: the parent revision's gather)
            pkc = arena_pk_ctx(pk, pbase_tok[:1], Pl)  # [1, Pl, 128] bf16
        else:  # plan 9: request j's keys for its rows j n .. j n + n - 1
            pkc = _pk_per_chunk(pk, pbase_tok, Pl, n) if CP_PK_SPLIT else arena_pk_ctx(pk, pbase_tok.view(B // n, n)[:, 0], Pl)
        chunks = cp_select_row_chunks(B, n)  # plan 9 step 3: a call per <= 16-row chunk (16 + 8; n 3: 12 + 12)
        assert all(i % n == 0 and j % n == 0 for i, j in chunks), ("fused select chunks split a request", B, n, chunks)
        qb = q_idx.to(torch.bfloat16)
        outs = [_cp_select_call(2, *_row_chunk((qb, wts), i, j, B), pkc if (i, j) == (0, B) else pkc[i // n:j // n],
                                *_row_chunk((base_r, start), i, j, B), cp=cp, debug=int(debug)) for i, j in chunks]
        sel, cand = _cat_rows([o[0] for o in outs]), _cat_rows([o[1] for o in outs])
        sc = _cat_rows([o[2] for o in outs]) if debug else None
        lsel = _cat_rows([o[3] for o in outs]) > 0 if debug else None
    elif fz:  # the local select kernel with the merge candidates
        out = _cp_select_call(0, sc, base_r, start, cp=cp, debug=int(debug), cand=1)
        sel, cand = out[0], out[1]
        lsel = out[2] > 0 if debug else None
    elif kern:  # the local select + compaction kernel (vis: gidx < nvis <=> g0 < nvis - 512 rank)
        # (the kernels take the raw int32 base_r / start and derive rank / nvis themselves by bitvec ops: j12's
        # int32 rank shared with `arena_writes_cp` made neuronx-cc fail ([NCC_ILSA901], solo MTP region); j13's fp32
        # floor(x / cp) form compiled but broke the selection on device (the oracle check)); plan 11: one call per
        # row chunk (`cp_select_row_chunks`: a single call up to 16 rows)
        outs = [_cp_select_call(0, *_row_chunk((sc, base_r, start), i, j, B), cp=cp, debug=int(debug))
                for i, j in cp_select_row_chunks(B, n)]
        sel = _cat_rows([o[0] for o in outs] if debug else outs)
        lsel = _cat_rows([o[1] for o in outs]) > 0 if debug else None
    else:
        lsel = cp_local_select(sc, gidx, nvis)
        sel, _ = compact_pools(lsel)  # [B, 512] local ids, -1 pads
    if not fz:
        cand = cp_candidates(sc, sel, gidx, fill)
    g = ag(cand).view(cp, B, 2, TOPK_POOLS)  # rank order
    gs = g[:, :, 0].permute(1, 0, 2).reshape(B, cp * TOPK_POOLS)
    gj = g[:, :, 1].permute(1, 0, 2).reshape(B, cp * TOPK_POOLS)
    if kern:  # the merge-select kernel on the all-gather itself, this rank's slice; plan 11: per row chunk, on the
        # chunk's rows of every rank's candidates ([cp, rows, 2, 512], rank order: the kernel's layout at that B)
        outs = [_cp_select_call(1, g.reshape(-1) if (i, j) == (0, B) else g[:, i:j].reshape(-1),
                                *_row_chunk((base_r,), i, j, B), cp=cp, debug=int(debug))
                for i, j in cp_select_row_chunks(B, n)]
        keepf = _cat_rows([o[0] for o in outs] if debug else outs)
        keep = keepf > 0
        keep_all = _cat_rows([o[1] for o in outs]) > 0 if debug else None
    else:
        keep_all = cp_merge_select(gs, gj)  # [B, cp * 512]
        keep = keep_all.to(torch.float32).view(B, cp, TOPK_POOLS).gather(
            1, rank.long().view(B, 1, 1).expand(B, 1, TOPK_POOLS))[:, 0] > 0  # (fp32: no bool gather on device)
    if not fz:  # the open pool (tokens 4 op .. pos): attended by the rank owning its page
        trow, tcnt = decode_cp_tail(base, rank, start, cp)
    # q_lat of every head: this rank's [B, Hl, 512] all-gathered -> [B, cp * Hl, 512] (head h = r * Hl + i)
    q_lat = torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * SCALE
    qa = ag(q_lat.contiguous()).view(cp, B, Hl, KV_LORA).permute(1, 0, 2, 3).reshape(B, cp * Hl, KV_LORA)
    pb = torch.div(pbase_tok, KPOOL, rounding_mode="floor").to(torch.float32)
    outs, sts = [], []
    for i in range(0, B, CP_DECODE_ROWS):
        j = min(B, i + CP_DECODE_ROWS)
        if fz:
            ins = (qa, sel, keepf, base_r, start) if j - i == B else tuple(
                t[i:j] for t in (qa, sel, keepf, base_r, start))
            o_i, st_i = decode_attn_lse_cp(ins[0], lat.view(lat.shape[0] // KPOOL, KPOOL * KV_LORA), *ins[1:], cp)
        else:
            args = decode_kernel_args_cp(qa[i:j], lat, pb[i:j], sel[i:j], keep[i:j], trow[i:j].to(torch.float32),
                                         tcnt[i:j])
            o_i, st_i = decode_attn_lse(args)
        outs.append(o_i)
        sts.append(st_i.view(2, j - i, cp * Hl))
    o_part = outs[0] if len(outs) == 1 else (torch.cat(outs) if comb is _cp_combine else outs)  # [B, H, 512] bf16
    st = sts[0] if len(sts) == 1 else torch.cat(sts, 1)  # [2, B, H]
    o, o_lat = comb(o_part, st, w, lat, ag, rs, B, Hl, cp)  # plan 40 step 2: the tail level 3 shares
    if debug:
        return o, {"scores": sc, "gidx": gidx, "lsel": lsel, "keep_all": keep_all, "gs": gs, "gj": gj,
                   "o_lat": o_lat}
    return o, (o_lat if ret_lat else None)


def cp_gather_ctx(lat, pk, base_r, C: int, ag, cp: int):
    """CP prefill: the request's context [0, C) of the striped arena, all-gathered over the TP group into logical
    order -> (lat_ctx [C, 512], pk_ctx [C / 4, 128]) (transient; read after the chunk's writes). The latent goes one
    local page per all-gather: local page k of the cp ranks, in rank order, is logical pages cp k .. cp k + cp - 1, so
    the gathered pages concatenate in logical order without a transposed copy (2 MiB in, 16 MiB out per collective);
    the pooled keys (1/16 of the bytes) in one all-gather and a transpose."""
    base, _ = cp_split_base(base_r, cp)
    n_loc = cp_local_pages(C, cp)
    npage = lat.shape[0] // ARENA_PAGE
    p0 = torch.div(base[0], stripe(cp), rounding_mode="floor").long()
    idx = torch.clamp(p0 + torch.arange(n_loc, device=lat.device), max=npage - 1)
    lv = lat.view(npage, ARENA_PAGE * KV_LORA)
    kp = pk.view(npage, PK_PAGE * IDX_DIM).index_select(0, idx)
    npg = C // ARENA_PAGE
    parts = [ag(lv.index_select(0, idx[k:k + 1])) for k in range(n_loc)]  # [cp, page] each: logical order
    lg = parts[0] if n_loc == 1 else torch.cat(parts, 0)
    kg = ag(kp).view(cp, n_loc, PK_PAGE * IDX_DIM).transpose(0, 1).reshape(cp * n_loc, PK_PAGE * IDX_DIM)
    return lg[:npg].reshape(C, KV_LORA), kg[:npg].reshape(C // KPOOL, IDX_DIM)


def _make_arena_prefill_lse_kernel():
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_long_nki import dsa_prefill_attn_arena_lse
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_attn_arena_lse))


_ARENA_PREFILL_LSE = _make_arena_prefill_lse_kernel()
_ARENA_PREFILL_LSE_OVERRIDE = None  # test hook: fn(q_lat, lat_sb, sel, aux, trips, sb0, n_sb=, row_tp=) -> (o, stats)


def use_arena_prefill_lse_kernel(fn):
    """Route the segmented prefill attention kernel to `fn`; None restores the NKI kernel."""
    global _ARENA_PREFILL_LSE_OVERRIDE
    prev, _ARENA_PREFILL_LSE_OVERRIDE = _ARENA_PREFILL_LSE_OVERRIDE, fn
    return prev


def cp_gather_pages(lat, base_r, k0: int, k1: int, ag, cp: int):
    """The logical-order latent pages of local pages [k0, k1) of the request (one all-gather per local page) ->
    [(k1 - k0) * cp * 2048, 512] (logical pages cp k0 .. cp k1 - 1)."""
    base, _ = cp_split_base(base_r, cp)
    npage = lat.shape[0] // ARENA_PAGE
    p0 = torch.div(base[0], stripe(cp), rounding_mode="floor").long()
    lv = lat.view(npage, ARENA_PAGE * KV_LORA)
    parts = []
    for k in range(k0, k1):
        idx = torch.clamp(p0 + k, max=npage - 1).view(1)
        parts.append(ag(lv.index_select(0, idx)))
    g = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
    return g.reshape(-1, KV_LORA)


def cp_gather_pk(pk, base_r, C: int, ag, cp: int):
    """The request's pooled keys [0, C / 4) of the striped arena in logical order (one all-gather + a transpose)."""
    base, _ = cp_split_base(base_r, cp)
    n_loc = cp_local_pages(C, cp)
    npage = pk.shape[0] // PK_PAGE
    p0 = torch.div(base[0], stripe(cp), rounding_mode="floor").long()
    idx = torch.clamp(p0 + torch.arange(n_loc, device=pk.device), max=npage - 1)
    kp = pk.view(npage, PK_PAGE * IDX_DIM).index_select(0, idx)
    kg = ag(kp).view(cp, n_loc, PK_PAGE * IDX_DIM).transpose(0, 1).reshape(cp * n_loc, PK_PAGE * IDX_DIM)
    return kg[:C // ARENA_PAGE].reshape(C // KPOOL, IDX_DIM)


def arena_union_prep_t_seg(sel_t, pos, C: int, seg: int, row_tp: int = 1):
    """`arena_union_prep_t` of every context segment of `seg` superblocks in one pass (issue #126, `cp_segmented_attn`):
    sel_t [nblk * C / 4, 16] the whole chunk's row-packed mask (`pack_rows_t`, mask block order); pos [T] int32 (chunk
    order, positions in the whole context: segment a sees pos - a * seg * ARENA_PAGE); base 0. Returns
      sel_p [nblk * C / 4 + 1, 16]: the whole mask plus a zero row, shared by every segment's call,
      segs: per segment (ids_t, mid_t, aux, trips) as `arena_union_prep_t` returns them for the segment's pools, except
          that mid_t names rows of the whole mask (sel_p) instead of the segment's copy: the kernel gathers the same
          16 values per slot (bitwise the per-segment prep's call).
    One union / open-pool pass over [nblk, C / 4] and ONE compaction over the nseg * nblk (segment, block) unions
    instead of nseg; no per-segment mask copy."""
    T = pos.shape[0]
    P = C // KPOOL
    nsb = C // ARENA_PAGE
    nseg = -(-nsb // seg)
    Ps = seg * (ARENA_PAGE // KPOOL)  # pools per (full) segment
    nblk = T // 128
    dev = sel_t.device
    gof = [(b % row_tp) * (nblk // row_tp) + b // row_tp for b in range(nblk)]  # chunk block -> mask block
    bof = [0] * nblk
    for b, g in enumerate(gof):
        bof[g] = b
    pos = pos.to(torch.int64)
    posm = pos.view(nblk, 128)[torch.tensor(bof, device=dev)]  # mask block g's rows' positions
    nvis = torch.div(posm + 1, KPOOL, rounding_mode="floor")  # in the whole context
    cnt = posm + 1 - KPOOL * nvis
    op = (cnt > 0) & (nvis >= 0) & (nvis < P)
    goff = (torch.arange(nblk, device=dev) * P)[:, None]
    oi = nvis.clamp(0, P - 1) + goff
    opened = torch.zeros(nblk * P, dtype=torch.int32, device=dev).scatter_add_(0, oi.reshape(-1),
                                                                                op.to(torch.int32).reshape(-1))
    u = (sel_t.view(nblk, P, 16).amax(-1) > 0) | (opened.view(nblk, P) > 0)  # [nblk, P]
    if nseg * Ps != P:  # a shorter last segment: its missing pools are never in a union
        u = F.pad(u, (0, nseg * Ps - P))
    us = u.view(nblk, nseg, Ps).transpose(0, 1).reshape(nseg * nblk, Ps)  # row s * nblk + g
    if _NONZERO is not None or _COMPACT_OVERRIDE is not None:
        ids, ucnt = _union_nonzero(us)
    else:
        ui = us.to(torch.int32)
        if Ps % 256 == 0:  # two-level cumsum, as arena_union_prep_t
            w_ = ui.view(nseg * nblk, Ps // 256, 256).cumsum(2)
            tot = w_[:, :, -1]
            cs = (w_ + (tot.cumsum(1) - tot)[:, :, None]).view(nseg * nblk, Ps)
        else:
            cs = ui.cumsum(1)
        iota = torch.arange(Ps, device=dev)
        dest = torch.where(us, (cs - 1).to(torch.int64), Ps + iota[None, :])
        ids = torch.stack([torch.zeros(2 * Ps, dtype=torch.int64, device=dev).scatter_(0, dest[r], iota)[:Ps]
                           for r in range(nseg * nblk)])
        ucnt = cs[:, -1]
    a0 = torch.arange(nseg, device=dev) * Ps  # the segments' first pools
    valid = torch.arange(Ps, device=dev)[None, :] < ucnt[:, None]  # [nseg * nblk, Ps]
    rbase = (goff + a0[:, None, None]).reshape(nseg * nblk, 1)  # the row's first pool's row of sel_t
    mid = torch.where(valid, ids + rbase, torch.full_like(ids, nblk * P)).view(nseg, nblk, Ps)
    ids = ids.view(nseg, nblk, Ps)
    # the open pool's slot per segment: the 33-pool window of arena_union_prep_t, positions relative to the segment
    # (flattened to the nseg * nblk (segment, block) rows: arena_union_prep_t's op forms; a 4-D broadcast form failed
    # to compile, NCC_IIIV902)
    NR = nseg * nblk
    nv_s = (nvis[None] - a0[:, None, None]).reshape(NR, 128)  # row s * nblk + g
    ps_r = torch.clamp(P - a0, max=Ps).repeat_interleave(nblk)[:, None]  # [NR, 1] pools of the row's segment
    op_s = (cnt > 0).repeat(nseg, 1) & (nv_s >= 0) & (nv_s < ps_r)
    roff = (torch.arange(NR, device=dev) * Ps)[:, None]
    lo = nv_s.min(1).values  # [NR]
    wp = lo[:, None] + torch.arange(33, device=dev)[None, :]  # [NR, 33] window pools
    inw = (wp >= 0) & (wp < ps_r)
    uw = us.reshape(-1)[(wp.clamp(0, Ps - 1) + roff).reshape(-1)].view(NR, 33) & inw
    above = ((wp[:, None, :] >= nv_s[:, :, None]) & uw[:, None, :]).sum(-1)  # [NR, 128]
    kslot = torch.where(op_s, ucnt.reshape(NR).to(torch.int64)[:, None] - above, torch.full_like(nv_s, -1))
    kslot = kslot.view(nseg, nblk, 128)[:, torch.tensor(gof, device=dev)].reshape(nseg, T)  # chunk order
    cntc = (pos + 1 - KPOOL * torch.div(pos + 1, KPOOL, rounding_mode="floor")).to(torch.float32)
    zt = torch.zeros(T, device=dev)
    sel_p = torch.cat([sel_t, torch.zeros(1, 16, dtype=sel_t.dtype, device=dev)]).contiguous()
    trs = union_block_trips(ucnt.view(nseg, nblk), gof, seg)  # [nseg, nblk, 1]
    segs = []
    for s_ in range(nseg):
        ns = min(seg, nsb - s_ * seg)
        UT = ns

        def tiles(x, UT=UT):
            return x[:, :UT * 512].to(torch.int32).reshape(nblk, UT, 4, 128).permute(0, 1, 3, 2) \
                .reshape(nblk * UT, 512).contiguous()

        aux = torch.stack([kslot[s_].to(torch.float32), cntc, zt, zt], -1).contiguous()
        tr = torch.clamp(trs[s_], max=UT).contiguous()
        segs.append((tiles(ids[s_]), tiles(mid[s_]), aux, tr))
    return sel_p, segs


def cp_segmented_attn(q_lat, poolsel, pos, start, C: int, seg: int, row_tp: int, seg_lat, sel_t=None):
    """The attention of `_cp_prefill_segmented`: q_lat [T, Hl, 512] (scaled), poolsel [T, C / 32] packed (mask order),
    pos [T] int32, start [1]; per context segment of `seg` superblocks `seg_lat(a, ns)` -> the segment's latent
    [>= ns * 2048, 512] (logical order from superblock a), one LSE kernel call per segment, the segments combined by
    log-sum-exp in segment order (fp32) -> o_lat [T, Hl, 512] fp32.
    Issue #74 (the served path, PREFILL_UNION; every segmented bucket: C > CP_SEG_FROM_TOKENS >= PREFILL_UNION_MIN_C):
    each segment runs the pool-union form (`arena_union_prep` on the segment's pools, `dsa_prefill_attn_union_lse`):
    a block attends only to the union of its rows' selected pools inside the segment (at least one, all-padding tile
    when that union is empty: its rows come out keyless and get weight 0 below, as the scan's). sel_t (`pack_rows_t`,
    `union_t_on(C)`; poolsel then unused): the row-packed form, every segment's prep in one pass
    (`arena_union_prep_t_seg`, issue #126), one `dsa_prefill_attn_union_t_lse` call per segment."""
    T = q_lat.shape[0]
    dev = q_lat.device
    zero = torch.zeros(1, dtype=torch.int32, device=dev)
    nsb = C // ARENA_PAGE
    sel3 = poolsel.view(T, nsb, PK_PAGE // 8) if sel_t is None else None
    pos = pos.to(torch.int32)
    aux = prefill_select_aux(pos.view(1, T))[0]
    full = arena_prefill_trips(start, T, C, zero, C)  # [T / 128, 1] superblocks of the context each block reads
    union = (PREFILL_UNION or _ARENA_UNION_LSE_OVERRIDE is not None) and C >= PREFILL_UNION_MIN_C
    if sel_t is not None:
        sel_all, preps = arena_union_prep_t_seg(sel_t, pos, C, seg, row_tp)
    outs, lses = [], []
    for a in range(0, nsb, seg):
        ns = min(seg, nsb - a)
        lat_s = seg_lat(a, ns)[:ns * ARENA_PAGE].reshape(ns, ARENA_PAGE * KV_LORA)
        if sel_t is not None:
            ids_t, mid_t, aux_s, tr = preps[a // seg]
            args = (q_lat, lat_s, sel_all, aux_s, tr, ids_t, mid_t)
            if _ARENA_UNION_T_OVERRIDE is not None:
                o_s, st = _ARENA_UNION_T_OVERRIDE(*args, n_sb=ns, row_tp=row_tp, lse=True)
            elif _ARENA_UNION_T_LSE is None:
                raise RuntimeError("the pool-union prefill attention needs the NKI kernel (nki / libtorch_neuronx_lite)")
            else:
                o_s, st = _ARENA_UNION_T_LSE[PREFILL_PROGS](*args, n_sb=ns, row_tp=row_tp)
        elif union:
            sl = sel3[:, a:a + ns].contiguous().view(T * ns, PK_PAGE // 8)
            ids_t, mc, aux_s, tr = arena_union_prep(sl.view(T, ns * PK_PAGE // 8), pos - a * ARENA_PAGE, zero,
                                                    ns * ARENA_PAGE, row_tp)
            args = (q_lat, lat_s, mc, aux_s, tr, ids_t)
            if _ARENA_UNION_LSE_OVERRIDE is not None:
                o_s, st = _ARENA_UNION_LSE_OVERRIDE(*args, n_sb=ns, row_tp=row_tp)
            elif _ARENA_UNION_LSE is None:
                raise RuntimeError("the segmented pool-union prefill needs the NKI kernel (nki / libtorch_neuronx_lite)")
            else:
                o_s, st = _ARENA_UNION_LSE[PREFILL_PROGS](*args, n_sb=ns, row_tp=row_tp)
        else:
            sl = sel3[:, a:a + ns].contiguous().view(T * ns, PK_PAGE // 8)
            aux_s = torch.stack([aux[:, 0] - float(PK_PAGE * a), aux[:, 1], aux[:, 2], aux[:, 3]], -1).contiguous()
            tr = torch.clamp(full - a, 1, ns).to(torch.int32)
            args = (q_lat, lat_s, sl, aux_s, tr, zero.view(1, 1))
            if _ARENA_PREFILL_LSE_OVERRIDE is not None:
                o_s, st = _ARENA_PREFILL_LSE_OVERRIDE(*args, n_sb=ns, row_tp=row_tp)
            elif _ARENA_PREFILL_LSE is None:
                raise RuntimeError("the segmented CP prefill needs the NKI kernel (nki / libtorch_neuronx_lite)")
            else:
                o_s, st = _ARENA_PREFILL_LSE[PREFILL_PROGS](*args, n_sb=ns, row_tp=row_tp)
        # a row without a kept key in the segment (all its keys in other segments) comes out of the kernel as NaN
        # (device and simulator alike; the unsegmented call never has one: every row keeps its own token): its
        # partial is zeroed and its lse set to -1e30 (weight 0)
        ls = st[:, 0] + torch.log(st[:, 1])  # [T, Hl]
        ok = (ls == ls) & (st[:, 0] > -1.0e29)
        outs.append(torch.where(ok[..., None], o_s, torch.zeros_like(o_s)))
        lses.append(torch.where(ok, ls, torch.full_like(ls, _NEG)))
    la = torch.stack(lses)  # [nseg, T, Hl]
    mx = la.max(0).values
    tot = torch.exp(la[0] - mx)
    for i in range(1, len(outs)):
        tot = tot + torch.exp(la[i] - mx)
    lse = mx + torch.log(tot)
    o_lat = outs[0].float() * torch.exp(la[0] - lse)[..., None]
    for i in range(1, len(outs)):
        o_lat = o_lat + outs[i].float() * torch.exp(la[i] - lse)[..., None]
    return o_lat


def _make_arena_union_lse_kernel():
    """`dsa_prefill_long_nki.dsa_prefill_attn_union_lse` as a `wrap_nki` caller (None without nki / the lite runtime)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_long_nki import dsa_prefill_attn_union_lse
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_attn_union_lse))


_ARENA_UNION_LSE = None  # `prefill_long_kernels`
_ARENA_UNION_LSE_OVERRIDE = None  # test hook: fn(q_lat, lat_sb, sel, aux, trips, ids_t, n_sb=, row_tp=) -> (o, stats)


def prefill_long_kernels() -> bool:
    """Build the long-context arena prefill kernels as `wrap_nki` callers, once, in this order: the pool-union
    attention (`_ARENA_UNION`), the fused long front (`_PREFILL_FRONT_LONG`), the row-packed union attention and its
    LSE form (`_ARENA_UNION_T`, `_ARENA_UNION_T_LSE`), the segmented pool-union attention (`_ARENA_UNION_LSE`). The
    engine calls it on every rank of an engine with a token arena, before any region is traced (not at import:
    registering them would renumber the kernels registered after them, so an engine without an arena, the 8k1k
    profiles, registers none of them and keeps its NEFFs). Benches that trace arena regions without an Engine call it
    themselves. -> whether every kernel was built (False on a host without nki / libtorch_neuronx_lite)."""
    global _ARENA_UNION, _PREFILL_FRONT_LONG, _ARENA_UNION_T, _ARENA_UNION_T_LSE, _ARENA_UNION_LSE
    if _ARENA_UNION is None:
        _ARENA_UNION = _make_arena_union_kernel()
    if _PREFILL_FRONT_LONG is None:
        _PREFILL_FRONT_LONG = _make_prefill_front_long()
    if _ARENA_UNION_T is None:
        _ARENA_UNION_T, _ARENA_UNION_T_LSE = _make_union_t_kernels()
    if _ARENA_UNION_LSE is None:
        _ARENA_UNION_LSE = _make_arena_union_lse_kernel()
    return None not in (_ARENA_UNION, _PREFILL_FRONT_LONG, _ARENA_UNION_T, _ARENA_UNION_T_LSE, _ARENA_UNION_LSE)


def use_arena_union_lse_kernel(fn):
    """Route the segmented pool-union attention to `fn` (tests; also forces the union form); None restores."""
    global _ARENA_UNION_LSE_OVERRIDE
    prev, _ARENA_UNION_LSE_OVERRIDE = _ARENA_UNION_LSE_OVERRIDE, fn
    return prev


def _cp_prefill_segmented(x2, q, q_idx, wts, w, lat, pk, base_r, start, n_valid, C: int, own_rows, mask_gather, ag,
                          cp: int, debug: bool, front_only: bool = False, end=None):
    """CP prefill above CP_SEG_FROM_TOKENS (contexts past 262,144 tokens, up to 1,048,576): the indexer front as
    the unsegmented path (on the all-gathered pooled keys: 64 MiB at 1M), then the attention per context segment of
    `cp_seg_pages` logical pages (its latent all-gathered: 128 MiB at CP_SEG_TOKENS) by `dsa_prefill_attn_arena_lse`
    (normalised partial + (max, sum) per row and head), the segments combined by log-sum-exp in segment order (fp32).
    front_only (plan 30, `arena_forward`'s): the front and the mask's TP all-gather only -> `_front_only_out`."""
    T = x2.shape[0]
    Hl = q.shape[1]
    P = C // KPOOL
    dev = x2.device
    pkc = cp_gather_pk(pk, base_r, C, ag, cp)
    zero = torch.zeros(1, dtype=torch.int32, device=dev)
    pos = start[:, None] + torch.arange(T, device=dev, dtype=torch.int32)[None, :]
    pos = valid_end_pos(pos, start, n_valid, end) if union_t_on(C) else pos  # a union bucket: no row past the valid end
    split, sel_t = own_rows is not None and mask_gather is not None, None
    if split:
        tp = T // own_rows.shape[0]
        nr = own_rows.shape[0]
        rowsplit = not split_ok(T, tp)
        wv = wts.view(T, IDX_HEADS).index_select(0, own_rows)
        posr = pos.index_select(1, own_rows)
        if union_t_on(C) and not rowsplit:  # issue #74: the row-packed form
            if front_long_t_ok(nr, C):  # issue #75 + #74: from the fused front
                st_own, sc = prefill_front_long(q_idx.view(nr, IDX_HEADS, IDX_DIM), wv, pkc, zero, posr.view(nr), P,
                                                debug, rows_t=True)
            else:  # from the torch front
                sc = arena_scores(q_idx.view(nr, IDX_HEADS, IDX_DIM), wv, pkc, zero.expand(nr), P, nr)
                st_own = pack_rows_t(select_pools(sc.view(1, nr, P), posr, tie="lift").view(nr, P))
            sel_t, dup = _gather_own(st_own, mask_gather, T // 128 * P)  # (dup: plan 1's whole blocks)
            sel_t = sel_t.view(T // 128 * P, 16)
            poolsel = None
        elif front_long_ok(nr, C):  # issue #75
            sel_own, sc = prefill_front_long(q_idx.view(nr, IDX_HEADS, IDX_DIM), wv, pkc, zero, posr.view(nr), P, debug)
            poolsel, dup = _gather_own(sel_own, mask_gather, T)
            poolsel = poolsel.view(T, P // 8)
        else:
            sc = arena_scores(q_idx.view(nr, IDX_HEADS, IDX_DIM), wv, pkc, zero.expand(nr), P, nr)
            m_own = select_pools(sc.view(1, nr, P), posr, tie="lift").view(nr, P)
            poolsel, dup = _gather_own(pack_pools(m_own), mask_gather, T)
            poolsel = poolsel.view(T, P // 8)
        if rowsplit:
            t_ = torch.arange(T, device=dev, dtype=torch.int64)
            poolsel = poolsel.index_select(0, (t_ % tp) * nr + t_ // tp)
            row_tp = 1
        else:
            row_tp = 1 if dup else tp
    else:
        if union_t_on(C) and front_long_t_ok(T, C):  # issue #75 + #74: the fused front, row-packed output
            sel_t, sc = prefill_front_long(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pkc, zero,
                                           pos.view(T), P, debug, rows_t=True)
            poolsel = None
        elif union_t_on(C):  # issue #74: the row-packed form from the torch front
            sc = arena_scores(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pkc, zero.expand(T), P, T)
            sel_t, poolsel = pack_rows_t(select_pools(sc.view(1, T, P), pos, tie="lift").view(T, P)), None
        elif front_long_ok(T, C):  # issue #75
            poolsel, sc = prefill_front_long(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pkc, zero,
                                             pos.view(T), P, debug)
        else:
            sc = arena_scores(q_idx.view(T, IDX_HEADS, IDX_DIM), wts.view(T, IDX_HEADS), pkc, zero.expand(T), P, T)
            poolsel = pack_pools(select_pools(sc.view(1, T, P), pos, tie="lift").view(T, P))
        row_tp = 1
    if front_only:  # plan 30: the selection as gathered, nothing past it
        return _front_only_out(sel_t, sc, row_tp)
    q_lat = (torch.einsum("thd,hdr->thr", q.view(T, Hl, QK_DIM), w["w_uk"]) * SCALE).contiguous()
    o_lat = cp_segmented_attn(q_lat, poolsel, pos[0], start, C, cp_seg_pages(cp), row_tp,
                              lambda a, ns: cp_gather_pages(lat, base_r, a // cp, a // cp + -(-ns // cp), ag, cp),
                              sel_t=sel_t)
    o = torch.einsum("thr,hvr->thv", o_lat.to(lat.dtype), w["w_uv"])
    y = lin(o.reshape(T, Hl * V_DIM), w["o"]).float().view(1, T, HIDDEN)
    if debug:
        pm = unpack_rows_t(sel_t, P) if sel_t is not None else unpack_pools(poolsel.view(T, P // 8))
        if row_tp > 1:
            pm = split_unpermute(pm, row_tp)
        return {"y": y, "scores": sc, "poolsel": pm.unsqueeze(0)}
    return y


def arena_reference(x, w, latent_ctx, pk_ctx, pos, C: int, ape=None):
    """CPU fp32 reference of one arena step's attention for the tests: x [N, 4096] rows at positions pos [N] of ONE
    request whose latent / pooled keys over [0, C) are latent_ctx [C, 512] / pk_ctx [C / 4, 128] (as stored, after the
    step's writes) -> (o_proj output [N, 4096] fp32, scores [N, C/4], pool mask [N, C/4]). Scores use the stored bf16
    pooled keys and the bf16-rounded q_idx (the arena numerics), selection `select_pools`, attention in fp32."""
    q, latent, q_idx, _, _, wts = project(x, w)
    N, Hl = q.shape[0], q.shape[1]
    P = C // KPOOL
    s = torch.matmul(q_idx.to(torch.bfloat16).float(), pk_ctx.float().t())  # [N, 32, P]
    s = (F.relu(s * (IDX_DIM ** -0.5)) * wts[..., None]).sum(1)
    sel = select_pools(s.view(1, N, P), pos.view(1, N))
    tm = token_mask(sel, pos.view(1, N), C)[0]  # [N, C]
    q_lat = torch.einsum("nhd,hdr->nhr", q.float(), w["w_uk"].float()) * SCALE
    lg = torch.einsum("nhr,sr->nhs", q_lat, latent_ctx.float()).masked_fill(~tm[:, None, :], float("-inf"))
    o_lat = torch.einsum("nhs,sr->nhr", torch.softmax(lg, -1), latent_ctx.float())
    o = torch.einsum("nhr,hvr->nhv", o_lat, w["w_uv"].float())
    wo = w["o"] if not isinstance(w["o"], Fp8W) else dequant(w["o"].w, w["o"].s, torch.float32)
    return F.linear(o.reshape(N, Hl * V_DIM), wo.float()), s, sel[0]


IMPLS = {
    "dsa_forward": {
        "radix": "default: one region; exact top-512 (k-th score by radix select with fp32 count passes + stable tie "
                 "rule); attn='auto': decode (T == 1) runs the NKI sparse kernel over the gathered selection (round 8), "
                 "prefill (T > 1) dense masked absorbed-MLA attention over cache[slot, :C]",
        "radix+dense": "attn='dense': dense masked attention at every T (the pre-round-8 decode, the pre-plan-6 prefill; "
                       "the control)",
        "radix+nki_prefill": "plan 6 default for prefill T % 128 == 0, C % 512 == 0: the NKI flash kernel "
                             "dsa_prefill_nki.dsa_prefill_attn over cache[slot, :C] with the token selection as a bf16 "
                             "additive bias (fp32 logits / statistics, causal key-tile skipping)",
        "topk": "select='topk': k-th score from torch.topk values, then the same tie rule (identical selections; "
                "slower: 2.7 vs 0.9 ms at 2048 rows x 1024 pools, 23 vs 10 ms at 4096 x 4096)",
        "radix+sparse": "attn='sparse': gathers the <= 512 selected pools (4 KiB rows of lat) + tail per row instead "
                        "of the dense mask; exact, but the in-graph-index gather is 7-30x slower on device and prefill "
                        "T=2048 fails to compile (NCC_EBVF030 instruction limit); not used",
    },
    "cache_write": {"index_put2": "cache[slot, pos] = v (2-index put on the region input; padding rows -> slot 0)"},
    "read_ctx": {"index_then_slice": "cache[slots][:, :C] (flat in S and Cmax; cache[:, :C][slots] is not)"},
    "pool_keys": {"unrolled4": "fp32 softmax over the 4 pool tokens, unrolled (exact-safe max subtraction)",
                  "cached": "pk= : prefill stores pk[slot, :C/4]; decode pools only pos//4 (pk_write) and reads "
                            "pk[slots][:, :C/4] (round 3 production default in the engine)"},
    "scores": {"fp32": "fp32 matmul of bf16 q_idx x fp32 pooled keys, relu, head-weighted sum (row chunked)"},
    "select_pools": {"radix": "_kth_radix + _topk_exact", "topk": "torch.topk values + _topk_exact"},
    "mla_attention": {"dense": "masked softmax over cache[:C] (1 GiB fp32 logit chunks)",
                      "nki": "mla_attention_decode: compact_pools (nkilib find_nonzero_indices) + the NKI kernel "
                             "dsa_decode_nki.dsa_decode_tkg over the gathered 4 KiB pool rows + the open pool (decode)",
                      "sparse": "mla_attention_sparse (see above)"},
}


# ---- glm-agentx-uc-c64 plan 5 (the C32 plans 53 + 56 on the C64 decode pool). At the end of the module on purpose: the
# traced graphs carry this file's line numbers and the NEFF cache keys on them, so the lines above keep the numbers they
# had and every other profile's graphs keep their keys.
# CP_FUSE 4 (glm-agentx-uc-c32 plan 53; the site's o bitwise level 3's): level 3 with the one-program site re-pipelined
# (`dsa_cp_site_r2_nki.cp_site_cc_r2_tkg`: the attention's keep-independent prefix before the merge, each merge a few
# scheduler rounds after its all-gather, the merge on one row per TP rank with its thresholds all-gathered in the
# kernel) on the same blocks; level 3's site (`cp_site_cc_tkg`) is also built, for the start-up self-test's level 4 vs 3
# cases and the ladder's control arm.
_CP_SITE_KERNEL_R2 = None  # plan 53: the re-pipelined site's `wrap_nki` caller (`cp_site_kernel_r2`)


def cp_site_kernel_r2():
    """Plan 53: `dsa_cp_site_r2_nki.cp_site_cc_r2_tkg` as a `wrap_nki` caller (its name carries CC_PREFIX, so the
    collective detection covers it), built on first use outside any traced region (`set_cp_fuse` at level 4); None on a
    CPU-only host."""
    global _CP_SITE_KERNEL_R2
    if _CP_SITE_KERNEL_R2 is None:
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from . import dsa_cp_site_r2_nki as SK
        except ImportError:
            return None
        install_site_collective_detection()
        _CP_SITE_KERNEL_R2 = wrap_nki(nki.jit(SK.cp_site_cc_r2_tkg))
    return _CP_SITE_KERNEL_R2


def cp_site_kernels(level: int) -> None:
    """The one-program sites a level >= 3 needs, in registration order: level 3's, then at level 4 plan 53's (a level-3
    engine registers exactly the kernels it did before)."""
    cp_site_kernel()
    if level >= 4:
        cp_site_kernels_l4()


def cp_site_call_rev(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, cp: int, n: int, Pl: int, rev: int, debug: int):
    """`cp_site_call` for rev 2 (level 4's `cp_site_cc_r2_tkg`) and for debug 1 (the start-up self-test's raw-output
    cases, rev 1 or 2: adds cand [B, 2, 512] and scores [B, Pl], fp32)."""
    assert rev in (1, 2), ("the CP site kernel revisions: 1 (level 3) and 2 (level 4)", rev)
    kw = dict(cp=cp, n=n, Pl=Pl, world=CP_SITE_WORLD, **({"debug": int(debug)} if debug else {}))
    if _CP_SITE_OVERRIDE is not None:
        return _CP_SITE_OVERRIDE(q_idx, wts, pk_rows, base_r, start, qa, lat_rows, **({"rev": 2} if rev == 2 else {}),
                                 **kw)
    k = _CP_SITE_KERNEL if rev == 1 else {2: _CP_SITE_KERNEL_R2N2, 3: _CP_SITE_KERNEL_R2N3}.get(n, _CP_SITE_KERNEL_R2)
    if k is None:
        raise RuntimeError(f"dsa_cp_fuse {2 + rev} needs the site kernel (nki / libtorch_neuronx_lite) and "
                           "`set_cp_fuse` before tracing")
    return k[DECODE_PROGS](q_idx, wts, pk_rows, base_r, start, qa, lat_rows, **kw)


# glm-agentx-uc-c32 plan 56: the CP decode combine's implementation (EngineConfig.dsa_cp_combine -> `set_cp_combine`;
# Profile.dsa_cp_combine: "nki" on AGENTX_UC_C64_PD_D, "xla" elsewhere). "xla": `_cp_combine`'s torch ops at every
# level (as served before); "nki": the lse merge over the stripe, the fp32 weighting of the partials and the
# reduce-scatter's layout as ONE NKI program (`dsa_cp_combine_nki.cp_combine_tkg`, the XLA ops' instructions in their
# order: bitwise; start-up self-test cases dsa_cp_combine_b<B>_l<level>), fed the partials as produced (levels 0-2: the
# decode calls' row pieces, without the torch.cat), wherever its layout fits (`cp_combine_nki_ok`). The lse_r, its TP
# all-gather, the reduce-scatter and w_uv stay XLA's. The combine reads the module value at trace time (Dynamo guards
# it: each value keeps its own graphs). The served "nki" runs the program only at the (rows B, context bucket C) pairs
# of CP_COMBINE_BUCKETS (Profile.dsa_cp_combine_buckets: the buckets that passed the CPU compile gate of the served
# regions; ops/dsa.md has the rule and the per-bucket tables); every other bucket traces the XLA ops. An
# explicit impl (`cp_decode(combine=)`: the start-up self-test, tests) runs it wherever the layout fits.
CP_COMBINES = ("xla", "nki")
CP_COMBINE = "xla"
CP_COMBINE_BUCKETS = frozenset()  # plan 56: the (B, C) pairs that run the program under CP_COMBINE "nki"
CP_COMBINE_MAX_PIECES = 8  # dsa_cp_combine_nki.MAX_PIECES: o0 .. o7
CP_COMBINE_HCH = 2  # dsa_cp_combine_nki.HCH: heads per chunk (Hl a multiple of it)
_CP_COMBINE_KERNEL = None  # plan 56: the NKI combine's `wrap_nki` caller (`cp_combine_kernel`)
_CP_COMBINE_OVERRIDE = None  # test hook: fn(la, lse_r, *pieces) -> contrib [cp, B, Hl, 512] fp32


def cp_combine_kernel():
    """Plan 56: `dsa_cp_combine_nki.cp_combine_tkg` as a `wrap_nki` caller, built on first use outside any traced
    region (`set_cp_combine` "nki"; not at import: registering it would renumber the kernels registered after it, so an
    "xla" engine registers exactly the kernels it did before); None on a CPU-only host."""
    global _CP_COMBINE_KERNEL
    if _CP_COMBINE_KERNEL is None:
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from . import dsa_cp_combine_nki as CK
        except ImportError:
            return None
        _CP_COMBINE_KERNEL = wrap_nki(nki.jit(CK.cp_combine_tkg))
    return _CP_COMBINE_KERNEL


def set_cp_combine(mode: str, buckets=()) -> None:
    """Plan 56: set CP_COMBINE ("xla" | "nki") and CP_COMBINE_BUCKETS (the (rows B, context bucket C) pairs where "nki"
    runs the program; the profile's, beside `set_cp_fuse`, on every rank before any region is traced); "nki" builds the
    program's kernel then (`cp_combine_kernel`)."""
    global CP_COMBINE, CP_COMBINE_BUCKETS
    assert mode in CP_COMBINES, ("dsa_cp_combine: 'xla' or 'nki'", mode)
    CP_COMBINE = mode
    CP_COMBINE_BUCKETS = frozenset((int(B), int(C)) for B, C in buckets)
    if mode == "nki":
        cp_combine_kernel()


def use_cp_combine_kernel(fn):
    """Route the NKI combine to `fn` (tests: `cp_combine_reference` or a CPU-simulated kernel); None restores it."""
    global _CP_COMBINE_OVERRIDE
    prev, _CP_COMBINE_OVERRIDE = _CP_COMBINE_OVERRIDE, fn
    return prev


def cp_combine_nki_ok(B: int, Hl: int, cp: int, n_pieces: int = 1) -> bool:
    """Static: does the NKI combine's layout fit? Program p of the LNC2 grid holds destination stripes
    [p cp / 2, (p + 1) cp / 2) x B rows on its partitions (<= 128), Hl a multiple of its head chunk, at most its row
    pieces."""
    return (cp % DECODE_PROGS == 0 and (cp // DECODE_PROGS) * B <= 128 and Hl % CP_COMBINE_HCH == 0
            and 1 <= n_pieces <= CP_COMBINE_MAX_PIECES)


def _combine_nki(impl: str | None, B: int, Hl: int, cp: int, n_pieces: int = 1, C: int | None = None) -> bool:
    """Static: does this combine run the NKI program? impl None: the served choice, CP_COMBINE at a gated bucket ((B, C)
    in CP_COMBINE_BUCKETS; "xla" at every other); an explicit impl: that one."""
    mode = (CP_COMBINE if (B, C) in CP_COMBINE_BUCKETS else "xla") if impl is None else impl
    assert mode in CP_COMBINES, ("dsa_cp_combine: 'xla' or 'nki'", mode)
    return mode == "nki" and cp_combine_nki_ok(B, Hl, cp, n_pieces)


def cp_combine_reference(la, lse_r, *pieces):
    """`dsa_cp_combine_nki.cp_combine_tkg`'s result in torch (tests; the CPU stand-in): `_cp_combine`'s XLA ops on the
    pieces' rows -> contrib [cp, B, Hl, 512] fp32."""
    cp, B, H = la.shape
    o_part = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    mx = la.max(0).values
    tot = torch.exp(la[0] - mx)
    for r in range(1, cp):
        tot = tot + torch.exp(la[r] - mx)
    lse = mx + torch.log(tot)
    wgt = torch.exp(lse_r - lse)
    return (o_part.float() * wgt[..., None]).view(B, cp, H // cp, KV_LORA).permute(1, 0, 2, 3).contiguous()


def cp_combine_call(la, lse_r, pieces):
    """Plan 56: the NKI combine on the LNC2 grid (or its test override) -> contrib [cp, B, Hl, 512] fp32; pieces: the
    partials' row pieces in row order (1 .. CP_COMBINE_MAX_PIECES tensors)."""
    if _CP_COMBINE_OVERRIDE is not None:
        return _CP_COMBINE_OVERRIDE(la, lse_r, *pieces)
    if _CP_COMBINE_KERNEL is None:
        raise RuntimeError("dsa_cp_combine 'nki' needs the NKI kernel (nki / libtorch_neuronx_lite) and "
                           "`set_cp_combine` before tracing")
    return _CP_COMBINE_KERNEL[DECODE_PROGS](la, lse_r, *pieces)


def cp_combine_fn(impl: str | None, B: int, Hl: int, cp: int, C: int):
    """Static: the function `cp_decode` combines with (called there directly, so an XLA combine traces the frames it
    always did): `_cp_combine_nki` where the NKI program runs (`_combine_nki`), else `_cp_combine`."""
    return _cp_combine_nki if _combine_nki(impl, B, Hl, cp, -(-B // CP_DECODE_ROWS), C) else _cp_combine


def _cp_combine_nki(o_part, st, w, lat, ag, rs, B: int, Hl: int, cp: int):
    """Plan 56: `_cp_combine` with the lse combine and the weighted partials' layout as one NKI program (its values, bit
    for bit); o_part: the partials [B, H, 512] bf16, or the list of the decode calls' row pieces (levels 0-2)."""
    lse_r = torch.log(st[1]) - st[0]  # [B, H] fp32
    la = ag(lse_r.unsqueeze(0).contiguous()).view(cp, B, cp * Hl)  # stripe order, identical on every rank
    contrib = cp_combine_call(la, lse_r, tuple(o_part) if isinstance(o_part, (list, tuple)) else (o_part,))
    o_lat = rs(contrib.view(cp * B, Hl * KV_LORA)).view(B, Hl, KV_LORA)  # this rank's heads, fp32
    return torch.einsum("bhr,hvr->bhv", o_lat.to(lat.dtype), w["w_uv"]), o_lat


def set_cp_combine_of(ecfg, cp: int) -> None:
    """The engine's call: `set_cp_combine` with the profile's EngineConfig.dsa_cp_combine / dsa_cp_combine_buckets
    ("xla" without a striped arena)."""
    on = cp > 1
    set_cp_combine((getattr(ecfg, "dsa_cp_combine", "xla") or "xla") if on else "xla",
                   tuple(getattr(ecfg, "dsa_cp_combine_buckets", ()) or ()) if on else ())


# glm-agentx-uc-c64 plan 1 (at the end of the file on purpose: a graph's compile-cache key covers its ops' source lines,
# so no line above moves): level 2's pooled-key gather per select row chunk, off in every profile (`set_cp_pk_split`)
CP_PK_SPLIT = False


def set_cp_pk_split(on: bool) -> bool:
    """Set CP_PK_SPLIT -> the previous value (a traced graph is guarded on it). On: at level 2 a block of several select
    row chunks (24 rows: 16 + 8) gathers each chunk's requests' pooled keys on their own (`_PkChunks`) instead of
    slicing one gather of every request's: the same values; at 12 requests and Pl 12288 neuronx-cc lays the one gather
    out with ~7000 more instructions."""
    global CP_PK_SPLIT
    prev, CP_PK_SPLIT = CP_PK_SPLIT, bool(on)
    return prev


class _PkChunks:
    """`cp_decode`'s pooled keys, one gather per select row chunk: `[i:j]` = the chunk whose requests are [i, j)."""

    def __init__(self, t: dict):
        self.t = t

    def __getitem__(self, s):
        return self.t[s.start]


def _pk_per_chunk(pk, pbase_tok, Pl: int, n: int):
    """pbase_tok [B]: the rows' requests' first tokens. One select call for every row: the one gather, unchanged."""
    B = pbase_tok.shape[0]
    pb0 = pbase_tok.view(B // n, n)[:, 0]
    chunks = cp_select_row_chunks(B, n)
    if len(chunks) == 1:
        return arena_pk_ctx(pk, pb0, Pl)
    return _PkChunks({i // n: arena_pk_ctx(pk, pb0[i // n:j // n], Pl) for i, j in chunks})


# glm-agentx-uc-c64 plan 1 step 2a: level 4's site at 2 verify rows per request (MTP k 1): `dsa_cp_site_r2n2_nki`. Its
# kernel is built only for an engine whose fused rows hold 2-row blocks (CP_FUSE_ROWS), so every other engine registers
# the kernels it did before. No profile serves it.
_CP_SITE_KERNEL_R2N2 = None


def cp_site_kernels_l4() -> None:
    """Level 4's sites for the fused row blocks: plan 53's (4 rows per request, always, as before), then the 2-row
    one."""
    global _CP_SITE_KERNEL_R2N2
    cp_site_kernel_r2(), cp_site_kernel_r2n3()
    if _CP_SITE_KERNEL_R2N2 is None and any(n == 2 for _, n in CP_FUSE_ROWS):
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from . import dsa_cp_site_r2n2_nki as SK
        except ImportError:
            return
        _CP_SITE_KERNEL_R2N2 = wrap_nki(nki.jit(SK.cp_site_cc_r2n2_tkg))


def _site_n2_ok(lvl: int, B: int, n: int, Pl: int) -> bool:
    """Static: can the 2-row level-4 site run this block? `_site_ok`'s limits, its requests paired into 4-row groups."""
    return lvl >= 4 and n == 2 and _site_ok(B, 4, Pl) or _site_n3_ok(lvl, B, n, Pl)  # plan 14: or the 3-row site


# glm-agentx-uc-c64 plan 14: level 4's site at 3 verify rows per request (MTP k 2): `dsa_cp_site_r2n3_nki`, built only
# for an engine whose fused rows hold 3-row blocks.
_CP_SITE_KERNEL_R2N3 = None


def cp_site_kernel_r2n3() -> None:
    """Build the 3-row site's caller if CP_FUSE_ROWS has 3-row blocks (once; None without nki)."""
    global _CP_SITE_KERNEL_R2N3
    if _CP_SITE_KERNEL_R2N3 is None and any(n == 3 for _, n in CP_FUSE_ROWS):
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from . import dsa_cp_site_r2n3_nki as SK
        except ImportError:
            return
        _CP_SITE_KERNEL_R2N3 = wrap_nki(nki.jit(SK.cp_site_cc_r2n3_tkg))


def _site_n3_ok(lvl: int, B: int, n: int, Pl: int) -> bool:
    """Static: can the 3-row level-4 site run this block? `_site_ok`'s limits, whole requests and whole 4-row groups in
    each program (B a multiple of 24)."""
    return lvl >= 4 and n == 3 and B % 24 == 0 and _site_ok(B, 4, Pl)


def valid_end(start: int, n: int) -> int:
    """The last position a row of a prefill chunk of n valid rows at `start` may take (host side; `valid_end_pos`)."""
    return start + max(n - 1, 0)


def valid_end_pos(pos, start, n_valid, end=None):
    """glm-agentx-uc-c64 plan 15: a prefill chunk's row positions pos [B, T] int32 with no row past `end` [B] int32: the
    padded rows (t >= n_valid) sit at the last valid row's position (n_valid 0: at start). The arena writes are masked
    by n_valid, so the rows past the valid end hold what an earlier request left there. A padded row at its own growing
    position sees those pools and selects some of them in place of real ones; that changes the pool union of its 128-row
    block, and with it the slot order in which the block's VALID rows sum their selection, so another request's content
    moved a valid row's rounding (on the device up to 0.4 of a KDA state's norm some layers on: j35). For the pool-union
    buckets only (`union_t_on`): the superblock scan attends every row over its own mask. Positions stay ascending and a
    block still spans at most 128 of them (the 33-pool window of `arena_union_prep_t`).
    end: the engine's host-computed `valid_end` as a tensor input (the served graph then holds no arithmetic on n_valid
    for it, and a test can run other positions through the SAME graph); None: from start and n_valid, the same values."""
    end = start + torch.clamp(n_valid - 1, min=0) if end is None else end
    return torch.minimum(pos, end[:, None])
