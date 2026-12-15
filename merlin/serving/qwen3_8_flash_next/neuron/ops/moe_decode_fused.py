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

NPROG = 2  # the kernel's LNC2 grid
VARIANTS = ("gu",)  # round 2: the gu numerics only (the operator's double_row ruling: F >= 128 moving, never <= 64)


# plan 65's v2 instances: one qualname per in-region launch (a region holds the MoE layers of one block, layer mod
# 4, and the MTP passes 1..6 run their own tags), suffixed with the kernel source's hash
V2_TAGS = ("i0", "i1", "i2", "i3", "m1", "m2", "m3", "m4", "m5", "m6")
V2_COARSE_TAGS = ("i4", "i5", "i6", "i7", "i8", "i9", "i10", "i11")  # block8 / block12 coarse-region B03 tags
V2_ALL_TAGS = V2_TAGS + V2_COARSE_TAGS
V2_SLICE2_TAGS = tuple(f"{t}b" for t in V2_ALL_TAGS)  # second slice when T > 512 (distinct qualname per region)
V2_ROUTE_TAGS = ("q0", "q1", "q2", "q3")  # the routes-in entry's instances (bench chains: layer mod 4)
V2_FILES = ("moe_decode_fused_v2_nki.py", "moe_fp8x8_nki.py")


def v2_source_hash() -> str:
    """SHA-256 (first 10 hex) of the v2 kernel module and the kernel module it imports."""
    import hashlib
    from pathlib import Path

    ops = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in V2_FILES:
        h.update((ops / f).read_bytes())
    return h.hexdigest()[:10]


def _make_kernels() -> dict:
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_nki as K
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_r1_nki as K1
        from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused_v2_nki as K2
    except ImportError:  # CPU hosts: the host functions below still work
        return {}
    out = {f"fused_{v}": wrap_nki(nki.jit(fn)) for v, fn in K.FUSED.items()}
    out.update({f"routes_{v}": wrap_nki(nki.jit(fn)) for v, fn in K.ROUTES.items()})
    out["r1_gu"] = wrap_nki(nki.jit(K1.moe_decode_r1_fused_gu))
    tag = v2_source_hash()
    for t in V2_ALL_TAGS + V2_SLICE2_TAGS:
        out[f"v2_{t}"] = wrap_nki(nki.jit(K2.make_entry("router", f"moe_dec_v2_{t}_{tag}")))
    for t in V2_ROUTE_TAGS:
        out[f"v2_routes_{t}"] = wrap_nki(nki.jit(K2.make_entry("routes", f"moe_dec_v2_routes_{t}_{tag}")))
    out["v2_dbg"] = wrap_nki(nki.jit(K2.make_entry("dbg", f"moe_dec_v2_dbg_{tag}")))
    out["v2_dbg_routes"] = wrap_nki(nki.jit(K2.make_entry("dbg_routes", f"moe_dec_v2_dbgr_{tag}")))
    for t in V2_TAGS:  # ntu 2: 256 list entries per expert pass
        out[f"v2n2_{t}"] = wrap_nki(nki.jit(K2.make_entry("router", f"moe_dec_v2n2_{t}_{tag}", ntu=2)))
    out["v2n2_dbg"] = wrap_nki(nki.jit(K2.make_entry("dbg", f"moe_dec_v2n2_dbg_{tag}", ntu=2)))
    for t in V2_ALL_TAGS + V2_SLICE2_TAGS:  # plan 65 stage 2's served form: the round-1 weight layout (the engine's f_* operands as held)
        out[f"v2r1_{t}"] = wrap_nki(nki.jit(K2.make_entry("router", f"moe_dec_v2r1_{t}_{tag}", wlay="r1")))
    out["v2r1_dbg"] = wrap_nki(nki.jit(K2.make_entry("dbg", f"moe_dec_v2r1_dbg_{tag}", wlay="r1")))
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


def v2_operands(op: dict) -> dict:
    """`fused_operands` re-laid out for the v2 kernel (same bytes, no re-encoding): w_gu [E_L, 128 KH 2I] with element
    (q, k, n) = row k 128 + q of the expert's [gate I | up I], w_dn [E_L, 128 KD H] with element (q, k, n) = row
    k 128 + q of its down matrix (one contiguous run per SBUF partition and expert); gate_t, e0 and the scales as
    they are."""
    EL, KH = op["c_dn"].shape
    H = KH * 128
    I = op["w_dn"].shape[1] // H
    KD = I // 128

    def lay(w, k, n):
        u = w.view(torch.uint8) if w.dtype == torch.float8_e4m3fn else w
        u = u.reshape(EL, k, 128, n).permute(0, 2, 1, 3).reshape(EL, 128 * k * n).contiguous()
        return u.view(w.dtype) if w.dtype == torch.float8_e4m3fn else u

    return dict(op, w_gu=lay(op["w_gu"], KH, 2 * I), w_dn=lay(op["w_dn"], KD, H))


def pc_from_v2(op2: dict) -> dict:
    """The fp8_dynamic.pc_weights dict back from `v2_operands` (host tensors), for the emulation."""
    EL, KH = op2["c_dn"].shape
    H = KH * 128
    I = op2["w_dn"].shape[1] // H
    KD = I // 128

    def unlay(w, k, n):
        u = w.view(torch.uint8)
        return u.reshape(EL, 128, k, n).permute(0, 2, 1, 3).reshape(EL, k * 128, n).contiguous().view(w.dtype)

    return dict(w_gu_pc=unlay(op2["w_gu"], KH, 2 * I).view(EL, H, 2, I), c_gu=op2["c_gu"],
                w_down_pc=unlay(op2["w_dn"], KD, H), c_dn=op2["c_dn"])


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


def run_v2(x, op2: dict, tag: str = "i0", ntu: int = 1):
    """Device launch of plan 65's v2 kernel (instance `tag` of V2_TAGS: its own qualname; ntu token tiles per expert
    pass, 1 or 2) on the v2 operands (`v2_operands`): y [T, H] bf16, ids [T, 10] int32. T even, <= 512."""
    key = f"v2_{tag}" if ntu == 1 else f"v2n{ntu}_{tag}"
    return _KERNELS[key][NPROG](x, op2["gate_t"], op2["e0"], op2["w_gu"], op2["c_gu"], op2["w_dn"], op2["c_dn"])


def run_v2r1(x, op: dict, tag: str = "i0", dbg: bool = False):
    """Device launch of the v2 kernel on the round-1 operands (`fused_operands`, as the decode engine holds them; no
    re-layout): instance `tag` of V2_TAGS -> (y [T, H] bf16, ids [T, 10] int32); dbg: the debug instance, + dbg
    [2, 4] int32 (per program n_0, n_1, -1, overflow trips). T even, <= 512."""
    k = _KERNELS["v2r1_dbg" if dbg else f"v2r1_{tag}"]
    return k[NPROG](x, op["gate_t"], op["e0"], op["w_gu"], op["c_gu"], op["w_dn"], op["c_dn"])


def run_v2_routes(x, topk_w, topk_ids, op2: dict, tag: str = "q0"):
    """Device launch of the v2 routes-in entry (given top-10 ids int32 and weights fp32; instance `tag` of
    V2_ROUTE_TAGS): the overflow self-tests and the bench's routes points."""
    return _KERNELS[f"v2_routes_{tag}"][NPROG](x, topk_ids.to(torch.int32).contiguous(), topk_w.float().contiguous(),
                                               op2["e0"], op2["w_gu"], op2["c_gu"], op2["w_dn"], op2["c_dn"])


def run_v2_dbg(x, op2: dict, topk_w=None, topk_ids=None, ntu: int = 1):
    """Device launch of the v2 debug entries: (y, ids, dbg [2, 4] int32: per program n_0, n_1, -1, overflow trips);
    ntu 2: the router entry only."""
    if topk_ids is None:
        return _KERNELS["v2_dbg" if ntu == 1 else f"v2n{ntu}_dbg"][NPROG](
            x, op2["gate_t"], op2["e0"], op2["w_gu"], op2["c_gu"], op2["w_dn"], op2["c_dn"])
    assert ntu == 1, ntu
    return _KERNELS["v2_dbg_routes"][NPROG](x, topk_ids.to(torch.int32).contiguous(), topk_w.float().contiguous(),
                                            op2["e0"], op2["w_gu"], op2["c_gu"], op2["w_dn"], op2["c_dn"])


def v2_args(x, op2: dict, topk_w=None, topk_ids=None) -> list:
    """The v2 entries' positional operands (host tensors, for the simulator / compiler): router entries without
    routes, routes-in entries with them."""
    head = [x, op2["gate_t"]] if topk_ids is None else [x, topk_ids.to(torch.int32).contiguous(),
                                                        topk_w.float().contiguous()]
    return head + [op2["e0"], op2["w_gu"], op2["c_gu"], op2["w_dn"], op2["c_dn"]]


def v2_overflow_trips(topk_ids, expert_start: int, EL: int, nprog: int = NPROG, ntu: int = 1) -> tuple:
    """Host model of the v2 schedule: (n_q per program, overflow trips = max_q ceil(n_q / RU) - 1, >= 0, RU = 128
    min(ntu, ceil(T / 128)) list entries per pass); n_q = rows with a local expert of parity q (e = nprog k + q)."""
    lid = topk_ids.long() - expert_start
    loc = (lid >= 0) & (lid < EL)
    n = [int(((loc & (lid % nprog == q)).any(1)).sum()) for q in range(nprog)]
    ru = 128 * min(ntu, -(-topk_ids.shape[0] // 128))
    return n, max(max(-(-c // ru) for c in n) - 1, 0)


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
