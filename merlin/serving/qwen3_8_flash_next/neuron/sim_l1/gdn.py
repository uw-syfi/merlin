"""Gated DeltaNet regions for the Sim L1 profiler (inputs as in bench/bench_gdn.py).

Kinds (Sim table names; args = the table's args minus `backend`, per ServingStudioSim
doc/pr/trn2-flashnext/L1_CONTRACT.md): gdn_prefill_mixer, gdn_decode_mixer, gdn_in_proj, gdn_conv1d_prefill,
gdn_conv1d_decode, gdn_split_gating, gdn_prefill_core, gdn_decode_core, gdn_output, gdn_state_io.
Common args: hidden_size, num_key_heads, num_value_heads, head_dim, conv_kernel_size, dtype. Shapes are per rank:
tp = 16 / num_key_heads, and the weights are the rank-0 shard of the real layer-0 GDN weights, as the bench uses.

Each builder reproduces the bench region of the same kind: same op function and impl, same closure-captured
weights, same pool sizes, slot layout and input distributions (seeded generator; the bench's single running
generator is replaced by one seeded generator per region, so values differ but shapes and distributions match).
Bench-to-kind mapping: bench `gdn_decode_mixer` (L = 1) and `gdn_verify_mixer` (L = spec_tokens) are both
`gdn_decode_mixer` with query_len = L. The per-op decode kinds take query_len too; at query_len > 1 they return
the state after every position (all_states), as the verify mixer runs them (the bench only times L = 1).
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G

from . import Region, builder

_W: dict = {}


def _costed(kind: str):
    """builder(kind), with the Region's flops/bytes set from the analytic `cost` of its args."""

    def deco(fn):
        def build(impl, **args):
            region = fn(impl, **args)
            region.flops, region.bytes = cost(kind, args)
            return region

        build.__name__ = fn.__name__
        return builder(kind)(build)

    return deco


def _dims(hidden_size, num_key_heads, num_value_heads, head_dim, conv_kernel_size, dtype) -> tuple[int, G.GDNDims]:
    full = G.gdn_dims()
    if (hidden_size, head_dim, conv_kernel_size) != (full.hidden, full.dk, full.kconv):
        raise ValueError(f"GDN regions are built for hidden {full.hidden}, head_dim {full.dk}, conv {full.kconv}")
    if str(dtype).lower() not in ("bf16", "bfloat16"):
        raise ValueError(f"GDN regions are bf16, got {dtype}")
    if num_key_heads <= 0 or full.hk % num_key_heads:
        raise ValueError(f"num_key_heads {num_key_heads} is not 16 / tp")
    tp = full.hk // num_key_heads
    if tp not in G.VALID_TP or num_value_heads != full.hv // tp:
        raise ValueError(f"(num_key_heads, num_value_heads) = ({num_key_heads}, {num_value_heads}) is no TP shard")
    return tp, G.gdn_dims(tp=tp)


def _weights(tp: int) -> dict:
    """bench_gdn: W = load_gdn_weights(); w = shard_gdn_weights(W, 0, tp); prepare_gdn_weights(w, dev)."""
    if tp not in _W:
        if "full" not in _W:
            _W["full"] = G.load_gdn_weights()
        W = _W["full"]
        w = G.shard_gdn_weights(W, 0, tp) if tp > 1 else W
        _W[tp] = G.prepare_gdn_weights(w, rt.device(0), impls=("torch", "nki_fused2"))
    return _W[tp]


class _Inputs:
    """bench_gdn's `rnd` and `pools` helpers over one seeded generator."""

    def __init__(self, dims: G.GDNDims, seed: int = 0):
        self.dims = dims
        self.gen = torch.Generator().manual_seed(seed)
        self.dev = rt.device(0)

    def rnd(self, *shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=self.gen) * scale).to(dtype).to(self.dev)

    def pools(self, n):
        cp, sp = G.new_state_pools(n, self.dims, "cpu")
        cp.normal_(generator=self.gen)
        sp.normal_(generator=self.gen).mul_(0.02)
        return cp.to(self.dev), sp.to(self.dev)


def _setup(impl, impls, args):
    if impl not in impls:
        raise ValueError(f"impl {impl!r} not in {impls}")
    tp, dims = _dims(**args)
    return dims, _weights(tp), _Inputs(dims)


def _common(kw):
    return {k: kw[k] for k in ("hidden_size", "num_key_heads", "num_value_heads", "head_dim", "conv_kernel_size",
                               "dtype")}


def _check_decode(batch_size, query_len):
    if batch_size < 1 or query_len < 1:
        raise ValueError(f"batch_size {batch_size} and query_len {query_len} must be positive")



# Analytic per-rank cost. Kept identical to ServingStudioSim tools/neuron-bench-import/families/gdn.py `cost`,
# so live and imported rows carry the same flops/bytes.
CHUNK_FLOP_WIDTH = 64  # intra-chunk work of the chunked delta rule, per token and head dim


def cost(table: str, a: dict) -> tuple[float, float]:
    """(flops, bytes) of one call of `table` at args `a`: minimum logical work and HBM traffic.

    bf16 activations and weights (2 B), fp32 gates and recurrent state (4 B). A whole mixer is the
    sum of its ops plus its state-pool gather and scatter.
    """
    H, hk, hv, d, K = (
        a[k]
        for k in ("hidden_size", "num_key_heads", "num_value_heads", "head_dim", "conv_kernel_size")
    )
    C = (2 * hk + hv) * d  # conv channels
    vd = hv * d
    n_in = C + vd + 2 * hv  # in_proj outputs [qkv; z; b; a]
    state = 2 * C * (K - 1) + 4 * hv * d * d  # one request's conv + ssm state, bytes

    def in_proj(t):
        return 2.0 * t * H * n_in, 2.0 * (t * H + n_in * H + t * n_in)

    def conv(t, n):  # t tokens; n conv states read or written
        return 2.0 * t * C * K, 2.0 * 2 * t * C + 4.0 * C * K + 2.0 * n * C * (K - 1)

    def split(t):
        return 4.0 * t * 2 * hk * d + 10.0 * t * hv, (
            2.0 * t * C + 4.0 * 2 * t * hk * d + 2.0 * t * vd + 2.0 * 2 * t * hv + 4.0 * 2 * t * hv
        )

    def core(t, b, states_out, chunked):  # recurrence over t tokens of b requests
        flops = t * hv * (6.0 * d * d + (4.0 * CHUNK_FLOP_WIDTH * d if chunked else 0.0))
        io = 2.0 * t * (2 * hk * d + 2 * vd) + 4.0 * 2 * t * hv
        return flops, io + 4.0 * hv * d * d * (b + states_out)

    def output(t):
        return 2.0 * t * vd * H, 2.0 * (2 * t * vd + vd * H + t * H)

    def total(*parts):
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    if table == "gdn_in_proj":
        return in_proj(a["num_tokens"])
    if table == "gdn_conv1d_prefill":
        return conv(a["num_tokens"], 2)
    if table == "gdn_split_gating":
        return split(a["num_tokens"])
    if table == "gdn_prefill_core":
        return core(a["num_tokens"], 1, 1, True)
    if table == "gdn_output":
        return output(a["num_tokens"])
    if table == "gdn_state_io":
        return 0.0, 2.0 * a["batch_size"] * state
    b = a.get("batch_size", 1)
    if table in ("gdn_conv1d_decode", "gdn_decode_core", "gdn_decode_mixer"):
        L = a["query_len"]
        if table == "gdn_conv1d_decode":
            return conv(b * L, b + b * L)
        if table == "gdn_decode_core":
            return total(split(b * L), core(b * L, b, b * L, False))
        t = b * L
        return total(
            in_proj(t),
            conv(t, b + t),
            split(t),
            core(t, b, t, False),
            output(t),
            (0.0, (b + t) * state),
        )
    if table == "gdn_prefill_mixer":
        t = a["num_tokens"]
        return total(
            in_proj(t), conv(t, 2), split(t), core(t, 1, 1, True), output(t), (0.0, 2.0 * state)
        )
    raise KeyError(table)


# ----------------------------------------------------------------------------- whole mixers
@_costed("gdn_prefill_mixer")
def gdn_prefill_mixer(impl, num_tokens, **kw):
    dims, wd, r = _setup(impl, ("torch", "nki"), _common(kw))
    T = num_tokens
    cp, sp = r.pools(2)
    slot = torch.tensor([1], device=r.dev)
    nv = torch.tensor([T], device=r.dev)
    x = r.rnd(T, dims.hidden)
    fn = lambda x, c, s, sl, n: G.gdn_prefill(x, wd, c, s, sl, n, dims, impl=impl)  # noqa: E731
    return Region(fn, (x, cp, sp, slot, nv))


@_costed("gdn_decode_mixer")
def gdn_decode_mixer(impl, batch_size, query_len, **kw):
    dims, wd, r = _setup(impl, ("torch", "nki", "nki_fused2"), _common(kw))
    B, L = batch_size, query_len
    _check_decode(B, L)
    if L == 1:  # bench "decode": states from B random slots of 2B, written to the other B
        cp, sp = r.pools(2 * B)
        perm = torch.randperm(2 * B, generator=r.gen)
        slots, oslots = perm[:B].to(r.dev), perm[B:].to(r.dev)
        x = r.rnd(B, 1, dims.hidden)
        fn = lambda x, c, s, sl, osl: G.gdn_decode(x, wd, c, s, sl, osl[:, None], dims, impl=impl)  # noqa: E731
        return Region(fn, (x, cp, sp, slots, oslots))
    # bench "verify" (gdn_verify_mixer, spec_tokens = L): read slots 0..B-1, state j of request i -> its own slot
    cp, sp = r.pools(B + B * L)
    slots = torch.arange(B, device=r.dev)
    oslots = torch.arange(B, B + B * L, device=r.dev).reshape(B, L)
    x = r.rnd(B, L, dims.hidden)
    fn = lambda x, c, s, sl, osl: G.gdn_decode(x, wd, c, s, sl, osl, dims, impl=impl)  # noqa: E731
    return Region(fn, (x, cp, sp, slots, oslots))


# ----------------------------------------------------------------------------- per-op regions
@_costed("gdn_in_proj")
def gdn_in_proj(impl, num_tokens, **kw):
    dims, wd, r = _setup(impl, ("torch",), _common(kw))
    C, HV = dims.conv_dim, dims.hv
    x = r.rnd(num_tokens, dims.hidden)
    fn = lambda x: G.gdn_in_proj_fused(x, wd["qkvzba"], C, HV, dims.dv)  # noqa: E731
    n_out = wd["qkvzba"].shape[0]
    return Region(fn, (x,), flops=2.0 * num_tokens * dims.hidden * n_out,
                  bytes=2.0 * (num_tokens * (dims.hidden + n_out) + n_out * dims.hidden))


@_costed("gdn_conv1d_prefill")
def gdn_conv1d_prefill(impl, num_tokens, **kw):
    dims, wd, r = _setup(impl, ("torch", "nki"), _common(kw))
    T, C = num_tokens, dims.conv_dim
    nv = torch.tensor([T], device=r.dev)
    mixed = r.rnd(T, C)
    f = G.IMPLS["gdn_causal_conv1d"][impl]
    fn = lambda m, w_, s, n: f(m, w_, s, n)  # noqa: E731
    return Region(fn, (mixed, wd["conv"], r.rnd(C, dims.kconv - 1), nv), bytes=2.0 * 2 * T * C)


@_costed("gdn_conv1d_decode")
def gdn_conv1d_decode(impl, batch_size, query_len, **kw):
    dims, wd, r = _setup(impl, ("torch", "nki"), _common(kw))
    B, L, C = batch_size, query_len, dims.conv_dim
    _check_decode(B, L)
    mixed = r.rnd(B, L, C)
    conv_s = r.rnd(B, C, dims.kconv - 1)
    f = G.IMPLS["gdn_conv1d_decode"][impl]
    allst = L > 1
    fn = lambda m, s, w_: f(m, s, w_, allst)  # noqa: E731
    return Region(fn, (mixed, conv_s, wd["conv"]), bytes=2.0 * B * C * (2 * L + 2 * (dims.kconv - 1)))


@_costed("gdn_split_gating")
def gdn_split_gating(impl, num_tokens, **kw):
    dims, wd, r = _setup(impl, ("torch",), _common(kw))
    T, C, HV = num_tokens, dims.conv_dim, dims.hv
    nv = torch.tensor([T], device=r.dev)
    mixed = r.rnd(T, C)
    a, b = r.rnd(T, HV), r.rnd(T, HV)

    def fn(m, a, b, al, dt, n):
        return (*G.gdn_split_qkv(m, dims.hk, HV, dims.dk, dims.dv, expand=False),
                *G.gdn_gating(a, b, al, dt, (torch.arange(T, device=m.device) < n)[:, None]))

    return Region(fn, (mixed, a, b, wd["A_log"], wd["dt_bias"], nv))


@_costed("gdn_prefill_core")
def gdn_prefill_core(impl, num_tokens, **kw):
    dims, wd, r = _setup(impl, ("torch", "nki"), _common(kw))
    T, HV, gen, dev = num_tokens, dims.hv, r.gen, r.dev
    q = torch.nn.functional.normalize(torch.randn(T, dims.hk, dims.dk, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(T, dims.hk, dims.dk, generator=gen), dim=-1)
    qd, kd = q.bfloat16().to(dev), k.bfloat16().to(dev)
    v = r.rnd(T, HV, dims.dv)
    g = (-torch.rand(T, HV, generator=gen) * 0.3).to(dev)
    be = torch.rand(T, HV, generator=gen).to(dev)
    s0 = r.rnd(HV, dims.dk, dims.dv, scale=0.02, dtype=torch.float32)
    f = G.IMPLS["gdn_chunked"][impl]
    extra = {"mask_pack": wd["mask_pack"]} if impl == "nki" else {}
    fn = lambda q, k, v, g, b, s: f(q, k, v, g, b, s, dims.scale, **extra)  # noqa: E731
    return Region(fn, (qd, kd, v, g, be, s0))


@_costed("gdn_decode_core")
def gdn_decode_core(impl, batch_size, query_len, **kw):
    dims, wd, r = _setup(impl, ("torch", "nki"), _common(kw))
    B, L, C, HV = batch_size, query_len, dims.conv_dim, dims.hv
    _check_decode(B, L)
    mixed = r.rnd(B, L, C)
    z = r.rnd(B, L, HV, dims.dv)
    a, b = r.rnd(B, L, HV), r.rnd(B, L, HV)
    ssm_s = r.rnd(B, HV, dims.dk, dims.dv, scale=0.02, dtype=torch.float32)
    f = G.IMPLS["gdn_decode_core"][impl]
    allst = L > 1
    fn = lambda c, z, a, b, al, dt, nw, s: f(c, z, a, b, al, dt, nw, s, dims, allst)  # noqa: E731
    return Region(fn, (mixed, z, a, b, wd["A_log"], wd["dt_bias"], wd["norm"], ssm_s),
                  bytes=4.0 * B * HV * dims.dk * dims.dv * (1 + L))


@_costed("gdn_output")
def gdn_output(impl, num_tokens, **kw):
    dims, wd, r = _setup(impl, ("torch",), _common(kw))
    T, HV = num_tokens, dims.hv
    o = r.rnd(T, HV, dims.dv, scale=0.1)
    z = r.rnd(T, HV, dims.dv)
    fn = lambda o, z, nw, ow: G.gdn_output(o, z, nw, ow, dims.eps)  # noqa: E731
    vd = HV * dims.dv
    return Region(fn, (o, z, wd["norm"], wd["out"]), flops=2.0 * T * vd * dims.hidden,
                  bytes=2.0 * (2 * T * vd + vd * dims.hidden + T * dims.hidden))


def _state_io(c, s, sl, osl):
    cs, ss = G.gdn_state_gather(c, s, sl)
    G.gdn_state_scatter(c, s, osl, cs, ss)
    return cs[:, :1, 0]


@_costed("gdn_state_io")
def gdn_state_io(impl, batch_size, **kw):
    dims, _, r = _setup(impl, ("torch",), _common(kw))
    B = batch_size
    _check_decode(B, 1)
    cp, sp = r.pools(2 * B)
    perm = torch.randperm(2 * B, generator=r.gen)
    slots, oslots = perm[:B].to(r.dev), perm[B:].to(r.dev)
    per = 2 * dims.conv_dim * (dims.kconv - 1) + 4 * dims.hv * dims.dk * dims.dv
    return Region(_state_io, (cp, sp, slots, oslots), bytes=2.0 * B * per)
