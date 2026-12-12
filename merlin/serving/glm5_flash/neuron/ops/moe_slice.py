"""Host side of the expert-slice decode MoE kernels (`moe_slice_nki.py`) of the 64-rank latency decode layout
(`decode_layout="l64"`, used by the C1 / C2 / C4 profiles once the layout is wired in a later PR): the load-time packed
slice rows and router layout, the kernels' per-call arguments, the launches and the sum of the two LNC programs' parts.

Provenance: glm5-trn2 `glmflash/neuron/ops/moe_slice.py` at 00974375, served paths only.

Slicing: expert e's intermediate [0, 2048) is cut into 64 slices of 32 features; slice j covers features [32 j, 32 j +
32). Rank r of the latency layout holds slice r of every expert and of the shared expert. The sum over the 64 slices
of an expert of each slice's partial is the expert's output (exact math; fp32 partial sums, h rounded to bf16 per
slice). Which kernel serves a layer's FFN for R rows:
    dense (layers 0-2), any R         `slice64_partial` over the rank's 6 feature slices (weight 1)
    MoE, R 1                          `route_slice64_partial`: the router fused into the slice kernel
    MoE, R > 1 with `rows_ok(R)`      `route_rows_partial`: the fused router for R rows, each row bitwise R 1's
    MoE, other R > 1                  `route` (torch) + `pair_items` + `slice64_partial`
"""

from __future__ import annotations

import torch

from .common import Fp8W

PMAX = 128
PROGS = 2  # LNC2 grid
ROWB64 = 16 * PMAX + 1024 + 4 * (16 + 32)  # moe_slice_nki.ROWB: bytes per partition of one packed slice
ROWS_GB = 8  # moe_slice_nki.ROWS_GB


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def slice64_layout(gate: Fp8W, up: Fp8W, down: Fp8W, j: int) -> torch.Tensor:
    """One k-64 slice (features [32 j, 32 j + 32)) of an MLP's (gate, up, down) Trainium e4m3 weights as the packed
    kernel's row [128 * ROWB64] uint8 (moe_slice_nki "Packed slice row"): per partition [gu 16 x 128 fp8 | dn 1024
    fp8 | gs 16 fp32 | ds 32 fp32]. A row slice of gate / up and a column slice of down suffice (j indexes the slice
    within the given weights)."""
    I, H = gate.w.shape
    Is = 32
    i0 = j * Is
    KB = H // PMAX
    gu = torch.stack([_u8(W.w)[i0:i0 + Is].view(Is, KB // 2, 2, PMAX) for W in (gate, up)], 0)  # [g, f, j, h, k]
    gu = gu.permute(4, 2, 3, 0, 1).reshape(PMAX, KB // 2 * PMAX)  # [k, (j, h, g, f)]
    dn = _u8(down.w)[:, i0:i0 + Is].view(4, 1024, Is).permute(0, 2, 1).reshape(PMAX, 1024)  # [(c, i), n]
    ib = i0 // PMAX
    gsj = torch.stack([gate.s[ib], up.s[ib]], 0).float().view(2, KB // 2, 2)  # [g, j, h]
    gs = gsj.permute(2, 0, 1).reshape(2, 2, 1, KB // 2).expand(2, 2, Is, KB // 2).reshape(PMAX, KB // 2)  # [(h,g,f), j]
    dsc = down.s[:, ib].float().view(4, 8).t().reshape(1, 32).expand(PMAX, 32)  # [*, (m, c)] = s_dn[8 c + m]
    row = torch.cat([gu, dn, gs.contiguous().view(torch.uint8), dsc.contiguous().view(torch.uint8)], 1)
    assert row.shape == (PMAX, ROWB64), row.shape
    return row.contiguous().reshape(-1)


def stack64(rows: list[torch.Tensor]) -> torch.Tensor:
    """The packed table [E_S, 128 * ROWB64] uint8 (raw bytes: FP8 weights and fp32 scales). For a MoE layer the fused
    kernels expect rows 0..E-1 = the experts' slices, row E = the shared expert's, row E + 1 = a pad row."""
    return torch.stack(rows).contiguous()


def gate_kp(gate: torch.Tensor) -> torch.Tensor:
    """The router weight [E, H] bf16 k-major per partition for the fused kernels: [128, KB * E], out[k, kb * E + e] =
    gate[e, 128 kb + k] (load time; the same bf16 values)."""
    E, H = gate.shape
    KB = H // PMAX
    return gate.to(torch.bfloat16).t().reshape(KB, PMAX, E).permute(1, 0, 2).reshape(PMAX, KB * E).contiguous()


def route(x, gate, bias, top_k: int = 8, scaling: float = 2.5):
    """Sigmoid top-8 routing (`moe.router` semantics) of x [R, 4096] bf16 by the bf16 router gate [E, 4096]: fp32
    logits of the gate cast in-graph (exact products, fp32 GEMM; a bf16 GEMM's output is rounded to bf16 on device)
    -> (wts [R, 8] fp32 incl. x2.5, ids [R, 8] int64)."""
    import torch.nn.functional as F

    scores = torch.sigmoid(F.linear(x.float(), gate.to(torch.float32)))
    _, idx = torch.topk(scores + bias.float(), top_k, dim=-1)
    wts = scores.gather(1, idx)
    return wts / (wts.sum(-1, keepdim=True) + 1e-20) * scaling, idx


def pair_items(wts: torch.Tensor, rows: torch.Tensor, shared_row: int | None, pad_row: int):
    """Items of a rank for `moe_slice64_tkg` (every expert's slice local): one item per (row, routed expert) pair (8R
    items), + the shared slice (weight 1 on every row) when shared_row is given, padded to an even count with a
    zero-affinity item on pad_row. wts [R, 8] fp32 routing weights, rows [R, 8] int64 table rows -> (ids [NI] int64,
    aff [NI, R] fp32). No op reduces across rows: row r's items sit at items 8 r + k for every R. Works in-graph
    (static shapes)."""
    R, K = wts.shape
    eye = torch.eye(R, dtype=wts.dtype, device=wts.device)
    aff = (wts.reshape(R, K, 1) * eye.reshape(R, 1, R)).reshape(R * K, R)
    ids = rows.reshape(R * K)
    if shared_row is not None:
        aff = torch.cat([aff, torch.ones(1, R, dtype=wts.dtype, device=wts.device)])
        ids = torch.cat([ids, torch.full((1,), shared_row, dtype=ids.dtype, device=ids.device)])
    if ids.shape[0] % 2:
        aff = torch.cat([aff, torch.zeros(1, R, dtype=wts.dtype, device=wts.device)])
        ids = torch.cat([ids, torch.full((1,), pad_row, dtype=ids.dtype, device=ids.device)])
    return ids, aff


def kernel64_args(x, tab, ids, aff):
    """`moe_slice64_tkg`'s arguments: x [R, H] bf16, tab [E_S, 128 * ROWB64] uint8, ids [1, NI] int32 (clamped), aff
    [R, NI] fp32 (row r's routing weight of each item)."""
    ES = tab.shape[0]
    NI, R = aff.shape
    return (x.contiguous(), tab, ids.to(torch.int32).clamp(0, ES - 1).reshape(1, NI), aff.float().t().contiguous())


def sum_parts64(parts: torch.Tensor) -> torch.Tensor:
    """The kernels' parts [nprog, 128, 8 * 4 * R] fp32 ([q, (m, c, r)] = output 1024 c + 128 m + q) -> y [R, H]: the
    programs summed in fp32 (program 0 + program 1), then permuted."""
    y = parts[0]
    for i in range(1, parts.shape[0]):
        y = y + parts[i]
    P, F = y.shape
    R = F // 32
    return y.view(P, 8, 4, R).permute(3, 2, 1, 0).reshape(R, 32 * P)


def rows_ok(R: int) -> bool:
    """`moe_route_slice64_rows_tkg` takes R rows: 1 < R <= 8 and 4 R routed items per program in whole batches."""
    return 1 < R <= 8 and (4 * R) % ROWS_GB == 0


def _make_kernels():
    """The kernels as `wrap_nki` callers, built at import time (defining an nki.jit kernel while dynamo traces fails);
    Nones without nki / libtorch_neuronx_lite (CPU-only hosts)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .moe_slice_nki import moe_route_slice64_rows_tkg, moe_route_slice64_tkg, moe_slice64_tkg
    except ImportError:
        return None, None, None
    return tuple(wrap_nki(nki.jit(k)) for k in (moe_slice64_tkg, moe_route_slice64_tkg, moe_route_slice64_rows_tkg))


_SLICE64_K, _ROUTE64_K, _ROUTE_ROWS_K = _make_kernels()


def _kernel(k):
    if k is None:
        raise RuntimeError("the slice MoE kernels need nki / libtorch_neuronx_lite (not importable)")
    return k


def slice64_parts(x, tab, ids, aff) -> torch.Tensor:
    """`moe_slice64_tkg`'s raw parts [2, 128, 32 R] fp32 for items ids [NI] with weights aff [NI, R]."""
    return _kernel(_SLICE64_K)[PROGS](*kernel64_args(x, tab, ids, aff))


def slice64_partial(x, tab, ids, aff) -> torch.Tensor:
    """y [R, H] fp32: this rank's partial over the given items (`moe_slice64_tkg`)."""
    return sum_parts64(slice64_parts(x, tab, ids, aff))


def route_parts(x, gkp, bias, tab) -> torch.Tensor:
    """The fused 1-row kernel's raw parts [2, 128, 32] fp32 (x [1, H] bf16, gkp `gate_kp`, bias [E])."""
    return _kernel(_ROUTE64_K)[PROGS](x.contiguous(), gkp, bias.float().reshape(1, -1).contiguous(), tab)


def route_slice64_partial(x, gkp, bias, tab) -> torch.Tensor:
    """y [1, H] fp32: the fused router + packed slice kernel for one row (tab rows: E experts, shared, pad)."""
    return sum_parts64(route_parts(x, gkp, bias, tab))


def route_rows_parts(x, gkp, bias, tab) -> torch.Tensor:
    """The fused rows kernel's raw parts [2, 128, 32 R] fp32 (`rows_ok(R)`)."""
    return _kernel(_ROUTE_ROWS_K)[PROGS](x.contiguous(), gkp, bias.float().reshape(1, -1).contiguous(), tab)


def route_rows_partial(x, gkp, bias, tab) -> torch.Tensor:
    """y [R, H] fp32 (`rows_ok(R)`): the fused router + packed slice kernel for R rows, row r bitwise
    `route_slice64_partial(x[r:r+1])`."""
    return sum_parts64(route_rows_parts(x, gkp, bias, tab))
