"""Weights-stationary FP8 prefill experts (plan 44 "ws_dq", ported for plan 48's PD_PREFILL_4C engine): routed impl
"fp8_ws_dq" (opt-in; selected by `EngineConfig.impls["moe_routed"]`).

`routed_wstat` runs `moe_wstat_nki.WSTAT_VARIANTS["ws_dq"]` on the LNC2 grid over plan 15's block schedule at P = 256
rows per item (`moe.gathered_mapping(aff2, P)`, extended by PAD_POSITIONS positions for the kernel's id prefetch, as
the expert-major kernel's). x and the routing are padded with zero rows (ids -1: no local expert) to a multiple of P
and the output is sliced back. The two program partials are summed in fp32 where their touched flag is set (the other
rows were never written; each program block also holds a zero row and a sink row, dropped here) and rounded once to
x's dtype. Numerics: the weights dequantized to bf16(W s) per 128 x 128 block (weight-only FP8, BF16 activations: x
as given, h rounded once to BF16), fp32 accumulation. Decode-sized calls (T <= moe.FP8_ACTIVE_MAX_T) keep the active
FP8 kernel (`moe.routed_active_fp8`), as impl "fp8" does.

The op-granularity engine program (engine/program.py `moe_prefill`, moe_split) runs the pieces as stages of their
own: `wstat_inputs` (the mapping), `wstat_kernel(variant)` (the experts) and `combine`.
"""

from __future__ import annotations

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

NPROG = 2
PAD_POSITIONS = 4 * NPROG
EXTRA_ROWS = 2  # moe_wstat_nki.EXTRA_ROWS: the zero row and the sink row of every program block

try:
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_wstat_nki as K
    ROWS = K.WSTAT_ROWS
except ImportError:  # CPU-only host without nki
    K = None
    ROWS = {"ws_dq": 256}


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:
        return {}
    if K is None:
        return {}
    return {n: wrap_nki(nki.jit(fn)) for n, fn in K.WSTAT_VARIANTS.items()}


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def wstat_kernel(variant: str = "ws_dq"):
    """The wrapped kernel of `variant` (call as kern[NPROG](*wstat_inputs(..))): (parts [NPROG (T + 2), H] fp32,
    flags [NPROG (T + 2), 1] int32)."""
    kern = _KERNELS.get(variant)
    if kern is None:
        raise RuntimeError("moe_wstat needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return kern


def wstat_inputs(x, topk_w, topk_ids, w, expert_start=0, rows: int = 256):
    """The kernel operands (torch, static shapes; T % rows == 0): (x, w_gu, w_gu_s, w_down, w_down_s, tok, tokf,
    affl, b2e, brow, n_iter), the expert-major kernel's at `rows` rows per item."""
    T, H = x.shape
    EL, _, _, I = w["w_gu"].shape
    wl, lid, _ = M.local_routing(topk_w, topk_ids, expert_start, EL)
    aff2 = M._dense_affinities_select(wl, lid, EL + 2)  # [T, E_L + 2] fp32, the last two columns 0
    tok, tokf, affl, b2e, brow, n_iter = M.gathered_mapping(aff2, rows)
    pad_row = EL * (T // rows)
    b2e = torch.cat([b2e, torch.zeros(PAD_POSITIONS, 1, dtype=b2e.dtype, device=b2e.device)], 0)
    brow = torch.cat([brow, torch.full((PAD_POSITIONS, 1), pad_row, dtype=brow.dtype, device=brow.device)], 0)
    return (x.contiguous(), w["w_gu"].reshape(EL, H * 2 * I), w["w_gu_s"].reshape(EL, -1),
            w["w_down"].reshape(EL, I * H), w["w_down_s"].reshape(EL, -1), tok, tokf, affl, b2e, brow, n_iter)


def combine(out, T: int, H: int):
    """The routed output [T, H] fp32 from the kernel's (partials, flags): each program's T rows where flagged."""
    parts, flags = out
    TS = T + EXTRA_ROWS
    p = parts.view(NPROG, TS, H)[:, :T]
    f = flags.view(NPROG, TS, 1)[:, :T]
    return torch.where(f != 0, p, 0.0).sum(0)


def _pad(x, topk_w, topk_ids, P: int):
    """x and the routing padded with zero rows (ids -1: no local expert) to a multiple of P."""
    n = -x.shape[0] % P
    if n:
        x = torch.cat([x, x.new_zeros(n, x.shape[1])])
        topk_w = torch.cat([topk_w, topk_w.new_zeros(n, topk_w.shape[1])])
        topk_ids = torch.cat([topk_ids, topk_ids.new_full((n, topk_ids.shape[1]), -1)])
    return x, topk_w, topk_ids


def routed_wstat(x, topk_w, topk_ids, w, expert_start=0, variant: str = "ws_dq"):
    """Routed experts by the weights-stationary kernel `variant` at any T (see the module docstring)."""
    kern = wstat_kernel(variant)
    T, H = x.shape
    P = ROWS[variant]
    x, topk_w, topk_ids = _pad(x, topk_w, topk_ids, P)
    y = combine(kern[NPROG](*wstat_inputs(x, topk_w, topk_ids, w, expert_start, P)), x.shape[0], H)
    return y[:T].to(x.dtype)


def routed_fp8_ws_dq(x, topk_w, topk_ids, w, w_down=None, expert_start=0):
    """FP8-native routed impl "fp8_ws_dq": decode (T <= FP8_ACTIVE_MAX_T) `moe.routed_active_fp8`, any larger T the
    weights-stationary "ws_dq" kernel (`routed_wstat`). Needs the FP8 checkpoint's weight dict."""
    if not isinstance(w, dict):
        raise ValueError("fp8_ws_dq needs the FP8 checkpoint (moe_block passes the weight dict)")
    if x.shape[0] <= M.FP8_ACTIVE_MAX_T:
        return M.routed_active_fp8(x, topk_w, topk_ids, w, expert_start)
    return routed_wstat(x, topk_w, topk_ids, w, expert_start, "ws_dq")


routed_fp8_ws_dq.fp8_native = True
routed_fp8_ws_dq.wstat_variant = "ws_dq"  # engine/program.py moe_split: the op-granularity pieces of this impl

IMPLS = {"fp8_ws_dq": routed_fp8_ws_dq}
M.IMPLS["routed_experts"].update(IMPLS)
