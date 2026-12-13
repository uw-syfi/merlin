"""Operands, launch and host emulation of the fused decode MoE layer (moe_decode_fused_nki, plan 50 round 2; the
frozen round-1 kernel moe_decode_fused_r1_nki is the same-job control). Not served.

`fused_operands` re-encodes one rank's FP8 experts once (fp8_dynamic.pc_weights, x8pc: the numerics ruled in scope
for plan 47) and lays them out for the kernel; `run_fused` launches an entry on the LNC2 grid with the decode batch's
valid-row mask (padded rows: affinities 0, output rows exactly 0, ids -1); `fused_emulation` is the host model of the
kernel's rounding (moe_router_torch_topk_first routing, then gate/up as fp8_dynamic.expert_pcb_tok and the BF16-h down
projection: the "gu" numerics; "dr" kept for the round-1 references), and `M.routed_fp8_reference` the fp32 reference
on the checkpoint's own block-scaled bytes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8_dynamic as FD
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_r1_nki as K1

NPROG = 2  # the kernel's LNC2 grid
VARIANTS = ("gu",)  # round 2: the gu numerics only (the operator's double_row ruling: F >= 128 moving, never <= 64)


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:  # CPU hosts: the host functions below still work
        return {}
    out = {f"fused_{v}": wrap_nki(nki.jit(fn)) for v, fn in K.FUSED.items()}
    out.update({f"routes_{v}": wrap_nki(nki.jit(fn)) for v, fn in K.ROUTES.items()})
    out["r1_gu"] = wrap_nki(nki.jit(K1.moe_decode_r1_fused_gu))
    return out


_KERNELS = _make_kernels()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def fused_operands(w: dict, wpc: dict | None = None) -> dict:
    """Host kernel operands of one rank from its layer weights (bench_moe_fp8.load_moe: "gate" [E, H] bf16,
    int "expert_start", FP8 "w_gu" / "w_down" with block scales): gate_t [H, E] bf16, e0 [1, 1] int32 and the x8pc
    experts w_gu [E_L, H*2*I] / w_dn [E_L, I*H] float8_e4m3fn with c_gu [E_L, 2I/128] / c_dn [E_L, H/128] fp32."""
    wpc = wpc if wpc is not None else FD.pc_weights(w)
    EL, H, _, I = wpc["w_gu_pc"].shape
    return dict(gate_t=w["gate"].to(torch.bfloat16).t().contiguous(),
                e0=torch.tensor([[int(w["expert_start"])]], dtype=torch.int32),
                w_gu=wpc["w_gu_pc"].reshape(EL, H * 2 * I).contiguous(), c_gu=wpc["c_gu"].float().contiguous(),
                w_dn=wpc["w_down_pc"].reshape(EL, I * H).contiguous(), c_dn=wpc["c_dn"].float().contiguous())


def pc_from_operands(op: dict) -> dict:
    """The fp8_dynamic.pc_weights dict back from `fused_operands` (host tensors), for the emulation."""
    EL, KH = op["c_dn"].shape
    H = KH * 128
    I = op["w_dn"].shape[1] // H
    return dict(w_gu_pc=op["w_gu"].view(EL, H, 2, I), c_gu=op["c_gu"], w_down_pc=op["w_dn"].view(EL, I, H),
                c_dn=op["c_dn"])


def valid_rows(T: int, n_live: int | None = None) -> torch.Tensor:
    """The kernel's valid-row mask [T, 1] fp32: 1 for the first n_live rows (all by default), 0 for padded rows."""
    v = torch.zeros(T, 1)
    v[:T if n_live is None else n_live] = 1.0
    return v


def run_fused(x, op: dict, variant: str = "gu", valid=None):
    """Device launch: y [T, H] bf16 (the rank's routed sum; padded rows exactly 0) and ids [T, 10] int32 (the in-kernel
    top-10; padded rows -1). valid: [T, 1] fp32 on x's device (default: every row live)."""
    if valid is None:
        valid = valid_rows(x.shape[0]).to(x.device)
    return _KERNELS[f"fused_{variant}"][NPROG](x, valid, op["gate_t"], op["e0"], op["w_gu"], op["c_gu"], op["w_dn"],
                                               op["c_dn"])


def run_r1(x, op: dict):
    """Device launch of the frozen round-1 gu kernel (the same-job control; no valid mask)."""
    return _KERNELS["r1_gu"][NPROG](x, op["gate_t"], op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"])


def run_routes(x, topk_w, topk_ids, op: dict, variant: str = "gu", valid=None):
    """Device launch of a routes-in entry (top-10 ids int32 and weights fp32 given): "gu" (self-tests), "dma" / "pe"
    (trip ablations)."""
    if valid is None:
        valid = valid_rows(x.shape[0]).to(x.device)
    return _KERNELS[f"routes_{variant}"][NPROG](x, valid, topk_ids.to(torch.int32).contiguous(),
                                                topk_w.float().contiguous(), op["e0"], op["w_gu"], op["c_gu"],
                                                op["w_dn"], op["c_dn"])


def kernel_args(x, op: dict, topk_w=None, topk_ids=None, valid=None) -> list:
    """The kernel's positional operands (host tensors, for the simulator): the fused entries without routes, the
    routes-in entries with them."""
    valid = valid_rows(x.shape[0]) if valid is None else valid
    head = [x, valid, op["gate_t"]] if topk_ids is None else [x, valid, topk_ids.to(torch.int32).contiguous(),
                                                              topk_w.float().contiguous()]
    return head + [op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"]]


def r1_args(x, op: dict) -> list:
    """The round-1 control's positional operands (host tensors, for the simulator)."""
    return [x, op["gate_t"], op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"]]


def expert_pcb_gu(x, qg, cg, qd, cd, aff):
    """One expert in the "gu" kernel's numerics: gate/up as `fp8_dynamic.expert_pcb_tok`; h = silu(g) u rounded to
    BF16; D = h q'_dn^T in fp32; y = D (aff c_dn). fp32 [n, H]."""
    xf = x.float()
    A, iA = FD.token_scale(xf.abs().amax(-1, keepdim=True))
    G = (FD.q8(xf * iA) @ qg.float().t()) * cg.float().repeat_interleave(128) * A
    I = qg.shape[0] // 2
    h = (F.silu(G[:, :I]) * G[:, I:]).bfloat16().float()
    return (h @ qd.float().t()) * (aff.float().view(-1, 1) * cd.float().repeat_interleave(128))


def routed_emulation(x, topk_w, topk_ids, wpc: dict, expert_start: int, variant: str = "gu") -> torch.Tensor:
    """Host model of the kernel's routed sum (fp32 [T, H], before the BF16 rounding) for given routes: the "gu"
    entries' numerics for variant "gu", the double_row down projection's for every other ("dr", "dr128")."""
    if variant != "gu":
        return FD.routed_pc_reference(x, topk_w, topk_ids, wpc, expert_start)
    EL, H, _, I = wpc["w_gu_pc"].shape
    wl, lid, _ = M.local_routing(topk_w, topk_ids, expert_start, EL)
    aff = M.dense_affinities(wl, lid, EL)
    out = torch.zeros(x.shape[0], H)
    for e in (aff != 0).any(0).nonzero().flatten().tolist():
        r = (aff[:, e] != 0).nonzero().flatten()
        qg = wpc["w_gu_pc"][e].float().permute(1, 2, 0).reshape(2 * I, H)
        out[r] += expert_pcb_gu(x[r], qg, wpc["c_gu"][e], wpc["w_down_pc"][e].float().t(), wpc["c_dn"][e], aff[r, e])
    return out


def fused_emulation(x, gate, wpc: dict, expert_start: int, variant: str = "gu"):
    """Host model of the whole fused layer: (y fp32 [T, H], top-10 ids [T, 10]) with the fp32 router."""
    tw, ids, _ = M.moe_router_torch_topk_first(x, gate)
    return routed_emulation(x, tw, ids, wpc, expert_start, variant), ids


def rel_err(a, b) -> float:
    """max |a - b| / max |b| (fp32), 0 when both are 0."""
    a, b = a.float(), b.float()
    den = b.abs().max().item()
    num = (a - b).abs().max().item()
    return num / den if den else num
