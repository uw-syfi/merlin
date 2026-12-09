"""The 64-rank latency decode layout (`EngineConfig.decode_layout` "l64"): decode only, owned by the rank's `Engine`,
whose prefill layout is one of the launch's two 32-rank halves. Profiles C1 (1 row) and C2 / C4 (a fixed bucket of
2 / 4 rows, padding rows on scratch slot 0 with n_valid 0).

One replica over all 64 ranks with the residual streams REPLICATED on every rank (every rank holds the 4 mHC streams
of every row), so the mHC kernels, the router and the DSA front run redundantly on every rank and need no collective:

  embed   vocab-parallel over 64 shards: partial rows -> AG(world) -> sum (one nonzero shard per token: exact)
  layer   hc_pre_norm -> attention at 2 heads per rank (TP32: rank r holds the heads of TP32 rank r % 32; ranks 32..63
          compute the same partial again and are left out of the sum) -> cross-rank sum over ranks 0..31 ->
          hc_post_pre_norm -> FFN partial -> cross-rank sum over all 64 ranks -> hc_post (folded into the next layer's
          boundary kernel inside a region: one mHC kernel per site)
          KDA: the fused decode kernel at Hl 2 (stage A in place, `kda_hl2.ip_kernel`). DSA: `dsa.dsa_forward` on the
          TP32 shard (the indexer front and the caches replicated: every rank writes the same caches); at R > 1 the
          row-position-independent attention kernel (`dsa.decode_iso_kernel`).
          MoE (ops/moe_slice.py: rank r holds features [32 r, 32 r + 32) of every expert and of the shared expert): at
          1 row the router fused into the packed slice kernel; at R > 1 the torch router (fp32 logits from the bf16
          gate, sigmoid top-8) -> 8 R (row, expert) items + the shared slice -> the packed slice kernel. Dense FFN
          (layers 0-2): rank r's 192 features of the 12288 as 6 packed 32-feature slices, weight 1.
  head    final mix + norm, vocab-parallel lm_head over 64 shards, local (max, id) -> AG(world) -> combine (max value,
          lowest id): every rank gets the same greedy ids (and the global top-1 minus top-2 logit margin).

Cross-rank sums. 1 row: each layer sum runs inside the next mHC boundary kernel (`mhc_l64_nki.gpost_pre_norm_z` /
`gpost`: an in-kernel all-reduce within groups of n contiguous ranks while the kernel runs the previous boundary's
deferred Sinkhorn; the block entry is `pre_norm_z`). R > 1: ONE fp32 all_reduce(world) of the partial laid out
column-block-major [128, R, 32] (`_rsum`; the attention sites zero ranks 32..63 first): the collective's order per
element depends on its column only. Either way every rank computes bitwise the same sums.

Row isolation (R > 1): no op reduces across rows. The router, the mHC kernels, KDA and DSA (the iso kernel) are
row-wise; a row's MoE items sit at the same item positions / LNC programs (8 r + k is even iff k is) for every r and R,
and other rows' routing weight 0 adds an exact +0.0; the all-reduce layout above. A row's outputs do not depend on its
position or batch mates (the self-test `l64_rows`).

Regions: 1 row: the whole step (embed, 45 layers, head) in ONE launch (`r_step`). R > 1: embed, the decode blocks of
`decode_blocks.segments` (K K K, D K K K x 10, D K: one NEFF per pattern and context bucket), head.

State handoff: a request is prefilled on its half's TP8 x DP4 layout; at its first decode step `handoff` copies its KDA
state (TP8 -> TP32 heads) and DSA caches into the latency pools, one all_reduce per tensor over the launch in which
every element has one nonzero source (exact).

Ported from glm5-trn2 00974375 (`glmflash/neuron/engine/l64.py`; the served C1 at 5f413543, C2 / C4 at 791dd779)
without the MTP verify / draft paths and the bench arms.
"""

from __future__ import annotations

import time
from collections import deque

import torch

from .. import runtime as rt
from ..ops import common as C
from ..ops import mhc

WORLD = 64
TP = 32  # attention heads: 2 per rank
D = 4096
_W = {}  # "world": the launch's process group; "fake" (CPU tests): every rank's copy of a collective is this rank's
_LAG = 8  # launches in flight per rank (12 overflowed the NRT execution queue of 63 in the device-chained loop)


# ------------------------------------------------------------------------------------------- cross-rank sums
def _ag(t):
    """AG(world) along dim 0."""
    if _W.get("fake"):
        return t.unsqueeze(0).expand(WORLD, *t.shape).reshape(WORLD * t.shape[0], *t.shape[1:])
    import torch.distributed._functional_collectives as fc

    return fc.all_gather_tensor(t.contiguous(), 0, _W["world"])


def _gsum(part, n: int = WORLD):
    """AG(world) of this rank's fp32 partial [R, D], then the sum over ranks 0..n-1 (local, every rank the same)."""
    R = part.shape[0]
    return _ag(part).view(WORLD, R, -1)[:n].sum(0)


def _ar_layout(part):
    """[R, D] -> the all_reduce buffer [128, R, 32] (element (r, d) at (d // 32, r, d % 32)): every split of the buffer
    into <= 128 equal power-of-2 chunks holds whole column blocks of every row, so the collective's per-element
    reduction order depends on the column only (never on the row's position, its batch mates or R)."""
    R = part.shape[0]
    return part.reshape(R, D // 32, 32).permute(1, 0, 2).contiguous()


def _ar_unlayout(x, R: int):
    return x.permute(1, 0, 2).reshape(R, D)


def _rsum(part, n: int, tpm):
    """The sum of the fp32 partial [R, D] over ranks 0..n-1 as ONE fp32 all_reduce(world) of `_ar_layout(part)`;
    n < WORLD (attention, TP32: ranks 32..63 recompute ranks 0..31's partial): those ranks contribute an exact 0 (tpm
    [1] fp32: 1.0 on ranks < TP, else 0.0). Fake world: n x part."""
    R = part.shape[0]
    if _W.get("fake"):
        return _ar_unlayout(_ar_layout(part), R) * n
    import torch.distributed._functional_collectives as fc

    x = _ar_layout(part)
    if n < WORLD:
        x = torch.where(tpm > 0, x, torch.zeros((), dtype=x.dtype, device=x.device))
    return _ar_unlayout(fc.all_reduce(x, "sum", _W["world"]), R)


def _xsum(part, n: int = WORLD, tpm=None):
    """A layer's cross-rank sum outside the mHC kernels: the all_reduce form at R > 1 (tpm given), else AG + local."""
    return _gsum(part, n) if tpm is None else _rsum(part, n, tpm)


def gather_on() -> bool:
    """The in-kernel sums need a real collective world (the CPU fake world has none)."""
    return not _W.get("fake")


def _gather(R: int) -> bool:
    """The layer sums run inside the mHC boundary kernels at 1 row; R > 1 keeps `_xsum`."""
    return R == 1 and gather_on()


def _site_sum(part, n: int = WORLD, tpm=None):
    """A site's cross-rank sum, or at 1 row the raw fp32 partial: the next mHC boundary kernel sums it (ranks 0..n-1)."""
    return part if _gather(part.shape[0]) else _xsum(part, n, tpm)


# ------------------------------------------------------------------------------------------- mHC sites
def _hc_pre(streams, w, nw, mix, eps):
    """A block's hc_pre_norm -> (h, cf); at 1 row the Sinkhorn is deferred into the next boundary kernel (cf holds the
    raw comb logits)."""
    if _gather(streams.shape[0]):
        from ..ops import mhc_l64_nki as ML

        assert mix == "bf16", mix
        return ML.pre_norm_z(streams, w, nw, eps)
    return mhc.hc_pre_norm(streams, w, nw, eps, mix_dtype=mix)


def _hc_boundary(y, streams, cf, w, nw, mix, eps, n: int = WORLD):
    """A block's hc_post (coefficients cf) + the next block's hc_pre_norm (weights w, nw) -> (streams2, h, cf2); at 1 row
    y is this rank's partial, summed over ranks 0..n-1 in the kernel."""
    if _gather(streams.shape[0]):
        from ..ops import mhc_l64_nki as ML

        assert mix == "bf16", mix
        return ML.gpost_pre_norm_z(y, streams, cf, w, nw, n, eps)
    return mhc.hc_post_pre_norm(y, streams, cf, w, nw, eps, mix_dtype=mix)


def _hc_post(y, streams, cf, n: int = WORLD):
    if _gather(streams.shape[0]):  # the region's end: y is this rank's partial
        from ..ops import mhc_l64_nki as ML

        return ML.gpost(y, streams, cf, n)
    return mhc.hc_post_cf(y, streams, cf)


# ------------------------------------------------------------------------------------------- sites
def _ffn_partial(hn, w):
    """This rank's fp32 FFN partial [R, D] over its slices (ops/moe_slice.py)."""
    from ..ops import moe_slice as MS

    if "gate" in w and hn.shape[0] == 1:  # MoE, 1 row: router + slices in one kernel
        return MS.route_slice64_partial(hn, w["gkp"], w["bias"], w["tab"])
    if "gate" in w:  # MoE, R > 1: router (exact fp32 logits) -> (row, expert) items -> packed slice kernel
        E = w["gate"].shape[0]
        wts, ids = MS.route(hn, w["gate"], w["bias"])
        it, af = MS.pair_items(wts, ids, E, E + 1)
    else:  # dense: this rank's 6 feature slices, weight 1
        NI = w["tab"].shape[0]
        it = torch.arange(NI, device=hn.device)
        af = torch.ones(NI, hn.shape[0], dtype=torch.float32, device=hn.device)
    return MS.slice64_partial(hn, w["tab"], it, af)


def _ffn(streams, y, cf, w, mix, eps, fold=False, tpm=None):
    """-> (new streams, None), or with fold (None, (FFN y, streams, coef)): the hc_post left to the next layer's
    boundary kernel."""
    s2, hn, cf2 = _hc_boundary(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], mix, eps, n=TP)
    yf = _site_sum(_ffn_partial(hn, w["ffn"]), WORLD, tpm)
    if fold:
        return None, (yf, s2, cf2)
    return _hc_post(yf, s2, cf2), None


def _kda(streams, w, conv, ssm, slots, mix, eps, tpm=None, hcf=None):
    from ..ops import kda
    from ..ops.kda_hl2 import ip_kernel

    h, cf = hcf if hcf is not None else _hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], mix, eps)
    parts, _yq, _yx = ip_kernel()[kda.DECODE_PROGS](*kda.decode_fused_args(h, w["attn"], conv, ssm, slots))
    return _site_sum(kda.sum_parts(parts), TP, tpm), cf  # CONTRACT (in place): nothing below reads conv / ssm


def _dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, Cb, mix, eps, tpm=None, hcf=None):
    from ..ops import dsa

    h, cf = hcf if hcf is not None else _hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], mix, eps)
    B = h.shape[0]
    kern = dsa.decode_iso_kernel() if B > 1 else None  # R > 1: each row as if decoded alone
    part = dsa.dsa_forward(h.view(B, 1, -1), w["attn"], lat, ik, ig, slots, start, n_valid, Cb, pk=pk,
                           decode_kernel=kern)
    return _site_sum(part.reshape(B, -1), TP, tpm), cf


# ------------------------------------------------------------------------------------------- regions
def r_block(pattern, streams, ws, pools, slots, start, n_valid, Cb, mix, eps, tpm=None):
    """Decode layers in order (pattern "K" / "D" per layer). Inside the region each layer's FFN hc_post is folded
    into the next layer's boundary kernel (bitwise the unfolded sequence). tpm (R > 1): this rank's [1] fp32 TP mask
    -> the all_reduce sums."""
    pend = None  # the previous layer's (FFN y, streams, coef), its hc_post done by this layer's boundary
    for i, (kind, w, p) in enumerate(zip(pattern, ws, pools)):
        hcf = None
        if pend is not None:
            streams, h, cf = _hc_boundary(*pend, w["hc"]["attn"], w["hc"]["in_norm"], mix, eps)
            hcf = (h, cf)
        if kind == "D":
            y, cf = _dsa(streams, w, *p, slots, start, n_valid, Cb, mix, eps, tpm, hcf=hcf)
        else:
            y, cf = _kda(streams, w, *p, slots, mix, eps, tpm, hcf=hcf)
        streams, pend = _ffn(streams, y, cf, w, mix, eps, fold=i + 1 < len(pattern), tpm=tpm)
    return streams


def r_embed(ids, w_head, hc: int):
    x = _gsum(mhc.embed_partial(ids, w_head).float()).to(torch.bfloat16)  # one nonzero shard per token: exact
    return x.unsqueeze(1).expand(-1, hc, -1).contiguous()


def r_embed_fb(prev_out, idx, w_head, hc: int):
    """The embed of a pipelined step whose tokens are the previous step's on-device ids [B']: fed[i] = prev_out[idx[i]],
    idx[i] = B' for a padding row (token 0, as the host pads) -> (streams as r_embed, fed [B])."""
    src = torch.cat([prev_out, torch.zeros(1, dtype=prev_out.dtype, device=prev_out.device)])
    fed = src[idx.long()]
    return r_embed(fed, w_head, hc), fed


def r_head(streams, w_head):
    """The vocab-parallel lm_head -> (greedy ids [R] int32, global top-1 minus top-2 logit [R] fp32)."""
    lg = mhc.lm_head_logits(mhc.final_hidden(streams, w_head), w_head)
    v, i = mhc.local_argmax(lg, w_head)
    t2 = torch.topk(lg, 2, dim=-1).values  # [R, 2]
    R = v.shape[0]
    vals = _ag(torch.cat([v.view(1, R), t2.t()], 0)).view(WORLD, 3, R)
    ids = _ag(i.view(1, R))
    out = mhc.combine_argmax(vals[:, 0], ids)
    top = torch.topk(vals[:, 1:].permute(2, 0, 1).reshape(R, -1), 2, dim=-1).values
    return out, top[:, 0] - top[:, 1]


def r_step(ids, w_head, hc: int, pattern, ws, pools, slots, start, n_valid, Cb, mix, eps):
    """One row: the whole decode step (embed, all layers, head) in one launch -> (ids, margin, streams)."""
    s = r_block(pattern, r_embed(ids, w_head, hc), ws, pools, slots, start, n_valid, Cb, mix, eps)
    out, mg = r_head(s, w_head)
    return out, mg, s


# ------------------------------------------------------------------------------------------- state handoff
def _allsum(t):
    """all_reduce(sum) over the launch's world: every element has at most one nonzero contribution (exact)."""
    if _W.get("fake"):
        return t
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t.contiguous(), "sum", _W["world"])


def r_handoff_kda(conv_p, ssm_p, slot_p, own8, conv_l, ssm_l, slot_l, h_t, h_heads, h_conv):
    """The request's KDA state of one layer from the prefill layout (TP8: the owner rank t of the request's group holds
    heads 8t..8t+7 in its pools at slot_p) into this rank's latency-layout pools at slot_l (its 2 heads). own8 [8]:
    1.0 at this rank's TP rank within the request's group of the source half, else 0 (one source per element)."""
    c = conv_p[slot_p]  # [1, 3, 3072] bf16
    s = ssm_p[slot_p]  # [1, 8, 128, 128] fp32
    zc = torch.zeros((), dtype=c.dtype, device=c.device)
    zs = torch.zeros((), dtype=s.dtype, device=s.device)
    fc = _allsum(torch.where(own8.view(8, 1, 1) > 0, c, zc))  # [8, 3, 3072]
    fs = _allsum(torch.where(own8.view(8, 1, 1, 1) > 0, s, zs))  # [8, 8, 128, 128]
    conv_l[slot_l] = fc.index_select(0, h_t).index_select(2, h_conv)
    ssm_l[slot_l] = fs.reshape(64, 128, 128).index_select(0, h_heads).unsqueeze(0)
    return conv_l[slot_l][0:1, 0, 0:1]  # a tiny output to wait on


def r_handoff_dsa(lat_p, ik_p, ig_p, pk_p, slot_p, src, lat_l, ik_l, ig_l, pk_l, slot_l):
    """The request's DSA caches of one layer (replicated in the source group) from one source rank (src [1] 1.0 there,
    else 0) to every rank's latency-layout caches at slot_l."""
    outs = []
    for p_, l_ in ((lat_p, lat_l), (ik_p, ik_l), (ig_p, ig_l), (pk_p, pk_l)):
        v = p_[slot_p]
        z = torch.zeros((), dtype=v.dtype, device=v.device)
        l_[slot_l] = _allsum(torch.where(src.view(1, 1, 1) > 0, v, z))
        outs.append(l_[slot_l][0:1, 0, 0:1].float())
    return outs[0]


# ------------------------------------------------------------------------------------------- weights
def slice64_weights(ck, prefix: str, i0: int):
    """Features [i0, i0 + 32) of the MLP at `prefix` as Trainium e4m3 (gate [32, H], up [32, H], down [H, 32]) with
    their scale blocks, read as slices of the checkpoint tensors (no full-tensor dequantization)."""
    from ..ops.common import Fp8W, to_trn_e4m3

    def part(name, rows):
        full = ck.full_name(prefix + name + ".weight")
        sl = ck._handle(ck.index[full]).get_slice(full)
        w = sl[i0:i0 + 32] if rows else sl[:, i0:i0 + 32]
        s = ck.raw(prefix + name + ".weight_scale_inv").float()
        ib = i0 // 128
        s = s[ib:ib + 1] if rows else s[:, ib:ib + 1]
        return to_trn_e4m3(Fp8W(w.contiguous(), s.contiguous()))

    return part("gate_proj", True), part("up_proj", True), part("down_proj", False)


def _slice64(ck, prefix: str, i0: int):
    """The packed k-64 row of features [i0, i0 + 32) of the MLP at `prefix`."""
    from ..ops import moe_slice as MS

    return MS.slice64_layout(*slice64_weights(ck, prefix, i0), 0)


def shard_ffn64(ck, cfg, L: int, rank: int, moe: bool | None = None) -> dict:
    """Rank `rank`'s FFN of layer L for the latency layout: MoE -> {tab [E + 2, 128 * ROWB] uint8 (row e: expert e's
    slice `rank`; row E: the shared expert's slice; row E + 1: a zero-affinity pad row = the shared row), gate bf16,
    gkp (the fused kernels' router layout), bias fp32}; dense -> {tab [6, ...]} (features [192 rank, 192 rank + 192))."""
    from ..ops import moe_slice as MS

    p = f"layers.{L}.mlp."
    if not (cfg.is_moe(L) if moe is None else moe):
        n = cfg.intermediate_size // WORLD
        return {"tab": MS.stack64([_slice64(ck, p, rank * n + 32 * q) for q in range(n // 32)])}
    i0 = rank * 32
    rows = [_slice64(ck, p + f"experts.{e}.", i0) for e in range(cfg.num_experts)]
    sh = _slice64(ck, p + "shared_experts.", i0)
    gate = ck.raw(p + "gate.weight").to(torch.bfloat16).contiguous()
    return {"tab": MS.stack64(rows + [sh, sh]), "gate": gate, "gkp": MS.gate_kp(gate),
            "bias": ck.raw(p + "gate.e_score_correction_bias").float().contiguous()}


def _tree_bytes(x) -> int:
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_tree_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_tree_bytes(v) for v in x)
    return 0


# ------------------------------------------------------------------------------------------- the decoder
class L64Decode:
    """One rank of the 64-rank latency replica (decode only), owned by the rank's `Engine`. Every rank of the launch
    calls the same methods in the same order."""

    def __init__(self, rank: int, world: int, slots: int, cmax: int, layers=None, log=print,
                 buckets=(2048, 4096, 8192, 9216), hc: dict | None = None, ck=None, cfg=None):
        import torch.distributed as dist

        from ...reference.config import TextConfig
        from ...reference.weights import Checkpoint
        from ..ops import dsa, kda
        from ..ops.kda_hl2 import ip_kernel

        assert world == WORLD or _W.get("fake"), world
        self.rank, self.log, self.S, self.cmax, self.buckets = rank, log, slots, cmax, tuple(buckets)
        _W["world"] = dist.group.WORLD if dist.is_initialized() else None
        self.cfg = cfg = cfg or TextConfig.from_model_dir()
        self.dev = rt.device(0)
        self.layers = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)
        # every nki.jit kernel is built here, outside any traced region
        ip_kernel()
        dsa.decode_iso_kernel()
        if gather_on():
            from ..ops import mhc_l64_nki as ML

            ML.pre_norm_z_kernel()
            for n in (TP, WORLD):  # the attention sums (ranks 0..31) and the FFN sums (all 64)
                ML.gather_kernels(n)
        ck = ck or Checkpoint(cfg.model_dir)
        a = rank % TP
        t0 = time.time()
        self.w, self.bytes = {}, {"attn": 0, "ffn": 0, "mhc": 0, "head": 0, "pools": 0}
        for L in self.layers:
            att = (dsa.shard_dsa if cfg.is_dsa(L) else kda.shard_kda)(ck, L, a, TP)
            if not cfg.is_dsa(L):  # decode reads only the fused kernel's layouts: drop the prefill / torch originals
                for k in ("w_in", "o_proj", "f_b", "g_b", "conv"):
                    att.pop(k, None)
            w = {"hc": hc[L] if hc is not None else C.to_device(mhc.shard_hc(ck, L), self.dev),  # shared mHC
                 "attn": C.to_device(att, self.dev),
                 "ffn": C.to_device(shard_ffn64(ck, cfg, L, rank), self.dev)}
            for k in ("attn", "ffn"):
                self.bytes[k] += _tree_bytes(w[k])
            self.bytes["mhc"] += 0 if hc is not None else _tree_bytes(w["hc"])
            self.w[L] = w
        self.w_head = C.to_device(mhc.shard_head(ck, rank, WORLD, cfg.vocab_size), self.dev)
        self.bytes["head"] = _tree_bytes(self.w_head)
        self.load_s = time.time() - t0
        self.pools = {}
        from .decode_blocks import segments

        self.segs = segments(self.layers, cfg.is_dsa)  # the R > 1 regions
        self.seg1 = ("".join(p for p, _ in self.segs), tuple(L for _, Ls in self.segs for L in Ls))  # 1 row: one
        self._fn = {}
        self._slots = {}  # slot -> its device int32 [1]
        self._flags = {}
        self._stage = {}
        # handoff (prefill -> this layout): this rank's TP32 head pair inside the TP8 owner's 8 heads
        t, j = a // 4, a % 4
        self.h_t = torch.tensor([t], dtype=torch.int64).to(self.dev)
        self.h_heads = torch.tensor([8 * t + 2 * j, 8 * t + 2 * j + 1], dtype=torch.int64).to(self.dev)
        C8 = 1024  # conv channels of one of q / k / v at TP8 (8 heads x 128)
        self.h_conv = torch.tensor([s_ * C8 + 256 * j + i for s_ in range(3) for i in range(256)],
                                   dtype=torch.int64).to(self.dev)
        self.nv = torch.tensor([1], dtype=torch.int32).to(self.dev)
        self.tpm = torch.tensor([1.0 if rank < TP else 0.0], dtype=torch.float32).to(self.dev)  # `_rsum`
        self.last_streams = None
        log(f"L64 rank {rank}: weights in {self.load_s:.0f} s, device bytes {self.bytes}")

    def alloc_pools(self) -> int:
        """The latency pools (S slots per layer; a fresh slot is zero) -> their bytes."""
        from ..ops import dsa

        cfg = self.cfg
        for L in self.layers:
            if cfg.is_dsa(L):
                c = dsa.new_cache(self.S, self.cmax, self.dev, pooled=True)
                self.pools[L] = (c["lat"], c["ik"], c["ig"], c["pk"])
            else:
                Hl, d = cfg.kda_heads // TP, cfg.kda_head_dim
                self.pools[L] = (torch.zeros(self.S, cfg.kda_conv - 1, 3 * Hl * d, dtype=torch.bfloat16, device=self.dev),
                                 torch.zeros(self.S, Hl, d, d, dtype=torch.float32, device=self.dev))
        self.bytes["pools"] = _tree_bytes(self.pools)
        return self.bytes["pools"]

    def _f(self, name, fn):
        if name not in self._fn:
            self._fn[name] = rt.compile(fn)
        return self._fn[name]

    def _push(self, out, pend: deque):
        pend.append(out)
        while len(pend) > _LAG:
            rt.wait(pend.popleft())

    def bucket(self, pos: int) -> int:
        return next(b for b in self.buckets if pos + 1 <= b)

    def slot(self, s: int):
        if s not in self._slots:
            assert 0 <= s < self.S, (s, self.S)
            self._slots[s] = torch.tensor([s], dtype=torch.int32).to(self.dev)
        return self._slots[s]

    def _staged(self, key, values: tuple):
        """Device int32 tensor of `values`, uploaded again only when they change (as `Engine._staged`)."""
        cur = self._stage.get(key)
        if cur is None or cur[0] != values:
            cur = self._stage[key] = (values, torch.tensor(list(values), dtype=torch.int32).to(self.dev))
        return cur[1]

    def handoff(self, eng_pools: dict, grank0: int, group: int, slot_p: int, slot_l: int, pend: deque):
        """Copy one request's state from the prefill layout into latency slot slot_l (every rank of the launch calls
        it): the source half is ranks [grank0, grank0 + 32); its DP group `group` holds the request at slot `slot_p`.
        eng_pools: layer -> the prefill engine's pools ((conv, ssm) / (lat, ik, ig, pk))."""
        key = (grank0, group)
        if key not in self._flags:
            r = self.rank - grank0 - 8 * group  # my TP rank in the source group (0..7) or out of range
            own8 = torch.zeros(8)
            if 0 <= r < 8:
                own8[r] = 1.0
            src = torch.tensor([1.0 if r == 0 else 0.0])
            self._flags[key] = (own8.to(self.dev), src.to(self.dev))
        own8, src = self._flags[key]
        sp, sl = self.slot(slot_p), self.slot(slot_l)
        out = None
        for L in self.layers:
            if self.cfg.is_dsa(L):
                out = self._f("handoff_dsa", r_handoff_dsa)(*eng_pools[L], sp, src, *self.pools[L], sl)
            else:
                out = self._f("handoff_kda", r_handoff_kda)(*eng_pools[L], sp, own8, *self.pools[L], sl, self.h_t,
                                                            self.h_heads, self.h_conv)
            self._push(out, pend)
        return out

    def launch_rows(self, ids, rows, pend: deque, keep: list | None = None, fb=None):
        """One decode step of B rows (the profile's fixed row bucket): rows[i] = (slot, pos) of real row i (len(rows)
        <= B; the rest are padding rows on scratch slot 0 at position 0 with n_valid 0). ids [B] int32 (device); or
        fb = (prev_out, idx), the pipelined form (ids None): the tokens gathered on device from the previous step's ids
        inside the embed region (`r_embed_fb`). keep receives the step's input tensors (the caller holds them until
        collect). -> (ids [B], margins [B], fed ids [B])."""
        B = int(ids.shape[0] if fb is None else fb[1].shape[0])
        n = len(rows)
        assert 1 <= n <= B, (n, B)
        eps, mix = self.cfg.rms_norm_eps, "bf16"
        Cb = self.bucket(min(max(p for _, p in rows), self.cmax - 1))
        if B == 1:
            slots, nv = self.slot(rows[0][0]), self.nv
            start = torch.tensor([rows[0][1]], dtype=torch.int32).to(self.dev)
        else:
            for s, _ in rows:
                assert 0 <= s < self.S, (s, self.S)
            slots = self._staged("slots", tuple(s for s, _ in rows) + (0,) * (B - n))
            nv = self._staged("n_valid", (1,) * n + (0,) * (B - n))
            start = torch.tensor([p for _, p in rows] + [0] * (B - n), dtype=torch.int32).to(self.dev)
        if keep is not None:
            keep += [slots, nv, start]

        def args(pat, Ls):  # a region's inputs after its pattern and streams
            return ([self.w[L] for L in Ls], [self.pools[L] for L in Ls], slots, start, nv, Cb if "D" in pat else 0,
                    mix, eps)

        if B == 1 and fb is None:  # the whole step in one launch
            pat, Ls = self.seg1
            out = self._f("step_" + pat, r_step)(ids, self.w_head, self.cfg.hc_mult, pat, *args(pat, Ls))
            self.last_streams = out[2]
            self._push(out[0], pend)
            return out[0], out[1], ids
        if fb is None:
            streams = self._f("embed", r_embed)(ids, self.w_head, self.cfg.hc_mult)
        else:
            streams, ids = self._f("embed_fb", r_embed_fb)(fb[0], fb[1], self.w_head, self.cfg.hc_mult)
        self._push(streams, pend)
        tpm = (self.tpm,) if B > 1 else ()  # the all_reduce sums
        for pat, Ls in self.segs:
            streams = self._f(f"blk_{pat}", r_block)(pat, streams, *args(pat, Ls), *tpm)
            self._push(streams, pend)
        out = self._f("head", r_head)(streams, self.w_head)
        self.last_streams = streams
        self._push(out[0], pend)
        return out[0], out[1], ids
