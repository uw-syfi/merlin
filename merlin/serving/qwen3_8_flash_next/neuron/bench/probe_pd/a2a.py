"""Token-deduplicated MoE all-to-all for the plan 41 probe: routing draws, capacity statistics, the bitwise payload and
its CPU reference, and the in-graph layer the engine would issue (engine/program.py `a2a_dispatch` / `a2a_combine`).

A source rank holds S = T / world tokens. Every token goes ONCE to each destination rank that owns at least one of its
top-10 experts (rank = expert // (512 / world)), whatever the number of its experts there: a2a_dispatch's [S, world]
mask, a slot per (token, destination) from a cumulative sum, `cap` slots per destination (static shapes; a token past
the cap is dropped for that destination). One layer:

    dispatch  pack (in-graph routing -> slots -> gather) + all_to_all(rows [world cap, H] bf16)
                                                         + all_to_all(routing [world cap, 2k] fp32)
    experts   probe stand-in, exact: y = recv * (number of this token's experts on this rank), bf16
    combine   all_to_all(y [world cap, H] bf16) + index_add into [S, H] fp32 (a2a_combine)

The payload is integer-valued in [-15, 15] (columns 0-2 carry the global token id), so every product and sum above is
exact: the combined row of token t is x_t * (its experts that survived the cap), = 10 x_t with no drops, and the
probe checks it bitwise per token on the CPU (plus a per-token fp32 checksum).

Routing: "real" draws whole top-10 rows of the same layer from j148's 26 served steps x 16 rows (routes.json `real`,
physical expert ids; stored here as routes_j148_real_u16.bin.gz, [48 layers, 416 rows, 10] uint16 little-endian);
"uniform" draws 10 distinct experts uniformly. Destination of expert e at world W: e // (512 / W) (contiguous
physical ids, as the served EP8 placement maps rank = id // 64).
"""

from __future__ import annotations

import gzip
from pathlib import Path

import torch

E, K = 512, 10
ROUTES = Path(__file__).with_name("routes_j148_real_u16.bin.gz")
ROUTES_SHAPE = (48, 416, 10)
ROUTES_SRC_SHA256 = "c7b8e831fc06ea8f69726ffb6c3125409dcfd63c6ade9081f7fc2325dc3742bb"  # j148 routes.json


def real_rows() -> torch.Tensor:
    """[48, 416, 10] int64 physical expert ids (layer, row, k)."""
    raw = gzip.decompress(ROUTES.read_bytes())
    t = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.int64) & 0xFFFF
    return t.reshape(ROUTES_SHAPE)


def draw_routes(kind: str, T: int, layers: int, seed: int, rows: torch.Tensor | None = None) -> torch.Tensor:
    """[layers, T, 10] int64 expert ids. real: layer j draws T rows of real layer (j mod 48) (without replacement
    when T <= 416); uniform: 10 distinct experts per token."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(layers, T, K, dtype=torch.int64)
    if kind == "real":
        rows = real_rows() if rows is None else rows
        n = rows.shape[1]
        for j in range(layers):
            src = rows[j % rows.shape[0]]
            idx = torch.randperm(n, generator=g)[:T] if T <= n else torch.randint(0, n, (T,), generator=g)
            out[j] = src[idx]
    elif kind == "uniform":
        for j in range(layers):
            out[j] = torch.rand(T, E, generator=g).topk(K, dim=-1).indices
    else:
        raise ValueError(kind)
    return out


def gate_weights(tid: torch.Tensor, seed: int) -> torch.Tensor:
    """Top-k weights of the routing tensor (content only matters for the bytes moved): softmax of random logits."""
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(tid.shape, generator=g), -1).float()


def dest_mask(tid: torch.Tensor, world: int) -> torch.Tensor:
    """[..., T, world] bool: token t has >= 1 expert on rank d."""
    n_local = E // world
    dest = tid // n_local
    m = torch.zeros(*tid.shape[:-1], world, dtype=torch.bool)
    return m.scatter_(-1, dest, True)


def dest_counts(tid: torch.Tensor, world: int) -> torch.Tensor:
    """[..., T, world] int64: number of the token's experts on rank d."""
    n_local = E // world
    c = torch.zeros(*tid.shape[:-1], world, dtype=torch.int64)
    return c.scatter_add_(-1, tid // n_local, torch.ones_like(tid))


def pair_counts(tid: torch.Tensor, world: int) -> torch.Tensor:
    """[..., world_src, world_dst]: tokens a source sends to a destination (source s owns tokens [s S, (s + 1) S))."""
    m = dest_mask(tid, world)
    T = m.shape[-2]
    S = T // world
    return m.reshape(*m.shape[:-2], world, S, world).sum(-2)


def cap_stats(tid: torch.Tensor, world: int) -> dict:
    """Capacity statistics over every (layer) of tid [L, T, 10]: max pair count per layer (the no-drop cap of that
    layer), its percentiles, mean pair count, destinations per token, and the dedup saving vs top-k rows."""
    pc = pair_counts(tid, world).float()  # [L, W, W]
    mx = pc.amax((-1, -2))
    T = tid.shape[-2]
    S = T // world
    q = torch.quantile(mx, torch.tensor([0.5, 0.9, 0.99]))
    return dict(world=world, T=T, S=S, layers=int(tid.shape[0]), mean_pair=float(pc.mean()),
                dests_per_token=float(dest_mask(tid, world).float().sum(-1).mean()),
                max_pair_p50=float(q[0]), max_pair_p90=float(q[1]), max_pair_p99=float(q[2]), max_pair=int(mx.max()),
                rows_sent_dedup_mean=float(pc.sum((-1, -2)).mean()), rows_topk=T * K)


def engine_capacity(S: int, world: int, cf: float) -> int:
    from merlin.serving.qwen3_8_flash_next.neuron.engine.program import a2a_capacity

    return a2a_capacity(S, world, cf)


def payload(T: int, H: int, offset: int = 0) -> torch.Tensor:
    """[T, H] bf16 integer-valued in [-15, 15]; columns 0-2 encode the global token id (offset + t) base 31."""
    g = torch.arange(T, dtype=torch.int64)[:, None] + offset
    c = torch.arange(H, dtype=torch.int64)[None, :]
    x = ((g * 7 + c * 13 + (g * c) % 5) % 31) - 15
    x[:, 0] = g[:, 0] % 31 - 15
    x[:, 1] = (g[:, 0] // 31) % 31 - 15
    x[:, 2] = (g[:, 0] // 961) % 31 - 15
    return x.to(torch.bfloat16)


def reference_layer(x: torch.Tensor, tid: torch.Tensor, world: int, cap: int) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference of one probe layer over ALL T tokens: (out [T, H] fp32, kept experts per token [T] int64).
    keep[t, d] = mask and slot < cap (slots in token order within the source), out_t = x_t * sum_d keep cnt[t, d]."""
    T = x.shape[0]
    S = T // world
    m = dest_mask(tid, world)  # [T, W]
    cnt = dest_counts(tid, world)
    pos = torch.cumsum(m.reshape(world, S, world).to(torch.int64), dim=1).reshape(T, world) - 1
    keep = m & (pos < cap)
    kept = (cnt * keep).sum(-1)
    return x.float() * kept[:, None].float(), kept


# --------------------------------------------------------------------------------------------- in-graph layer
def expert_standin(recv: torch.Tensor, rr: torch.Tensor, rank_f: torch.Tensor, world: int) -> torch.Tensor:
    """y = recv * (number of the row's experts on this rank) in bf16 (exact for the integer payload). Padding slots
    carry id -1 -> no expert here."""
    k = rr.shape[-1] // 2
    n_local = E // world
    cnt = (torch.floor(rr[:, k:] / n_local) == rank_f).to(torch.float32).sum(-1, keepdim=True)
    return (recv.float() * cnt).to(recv.dtype)


def layer(x, tid, tw, rank_f, world: int, cap: int, a2a):
    """One dispatch -> stand-in experts -> combine, as the engine issues it (`a2a` = the all_to_all of the group, or
    the identity for the compute-only ablation). x [S, H] bf16, tid / tw [S, 10] -> out [S, H] fp32."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.program import a2a_combine, a2a_dispatch

    S = x.shape[0]
    xs, rr, idx = a2a_dispatch(x, None, None, E // world, world, cap, lambda part, gate: (tw, tid, None))
    recv = a2a(xs)
    rrr = a2a(rr)
    y = expert_standin(recv, rrr, rank_f, world)
    return a2a_combine(a2a(y), idx, S)


def simulate_world(x_all: torch.Tensor, tid: torch.Tensor, tw: torch.Tensor, world: int, cap: int) -> torch.Tensor:
    """CPU simulation of `layer` on every rank with an exact all_to_all (rank d receives block d of every source,
    source-major): [T, H] fp32. Checks the in-graph code path (engine dispatch / combine + stand-in) against
    `reference_layer`."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.program import a2a_combine, a2a_dispatch

    T = x_all.shape[0]
    S = T // world
    packs = [a2a_dispatch(x_all[s * S:(s + 1) * S], None, None, E // world, world, cap,
                          lambda part, gate, s=s: (tw[s * S:(s + 1) * S], tid[s * S:(s + 1) * S], None))
             for s in range(world)]

    def a2a_all(bufs):  # bufs[s]: [world cap, ...] of source s -> per destination [world cap, ...]
        return [torch.cat([bufs[s][d * cap:(d + 1) * cap] for s in range(world)], 0) for d in range(world)]

    recv = a2a_all([p[0] for p in packs])
    rrr = a2a_all([p[1] for p in packs])
    ys = [expert_standin(recv[d], rrr[d], torch.tensor([float(d)]), world) for d in range(world)]
    back = a2a_all(ys)
    return torch.cat([a2a_combine(back[s], packs[s][2], S) for s in range(world)], 0)
