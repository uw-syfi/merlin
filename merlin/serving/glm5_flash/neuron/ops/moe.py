"""GLM-5.3-Flash FFN on Trainium2: dense FFN (layers 0-2) and MoE (layers 3-44), expert/tensor parallel over the world.

Mirrors `glmflash.reference.model.GLMReference.ffn_block` (`ops.mlp`, `ops.router`, `ops.routed_experts`). See moe.md.

Contract (DESIGN.md "FFN"): rows are all-gathered over the world (M rows, every row once). Round 13: at world 32 EP
rank r holds the 9 experts of the shipped placement table (`moe_placement.experts(L, r)`, in table order; both replicas
of the service use the same table; other worlds raise for MoE layers: no contiguous fallback) and a 1/world shard of the
shared expert's intermediate (dense layers: 1/world of the 12288 intermediate). `ffn_partial(x_all, w)` returns this
rank's partial [M, 4096] fp32 (round 13: routed fp32 + shared fp32, no final cast; the shared / dense GEMM output is
kept fp32 by `.float()` directly after its F.linear); the caller reduce-scatters (sums) the fp32 partials over the
world and `mhc.hc_post` takes the fp32 sum (one bf16 rounding at its output).

Device weights (built on CPU by `shard_ffn`; FP8 stays FP8 in HBM in the Trainium e4m3 re-encoding of
`common.to_trn_e4m3`, dequantized to BF16 in-graph, except in the NKI kernels: the decode kernel scales fp32 partials,
the prefill kernel `moe_fp8_prefill_nki` (rounds 15-16) dequantizes each active expert's blocks once per call on chip):
    sh_gu [2*Is, 4096] fp8 + sh_gu_s     shared expert / dense FFN gate rows then up rows of this rank's shard
    sh_dn [4096, Is] fp8 + sh_dn_s       its down-projection columns
  MoE layers only (E_L = 9 slots at world 32: slot s = expert moe_placement.experts(L, r)[s]):
    gate  [288, 4096] bf16, bias [288] fp32   router (replicated)
    w_gu  [E_L, 4096(H), 4096(2I)] fp8 + w_gu_s [E_L, 32, 32]   local experts, input-major (the nkilib moe_cte
                                 layout [E, H, 2, I]): columns 0..2047 = gate_proj^T, 2048..4095 = up_proj^T.
                                 Plan 19: the shard STORES these bytes permuted into [128 x 4 KiB] tiles
                                 (`relayout_gu`; shape unchanged, w[GU_TILED] = GU_TILE_ROWS marks it), the form every
                                 FP8 kernel reads; `gu_natural` gives the input-major tensor back (references)
    w_dn  [E_L, 2048(I), 4096(H)] fp8 + w_dn_s [E_L, 16, 32]   down_proj^T
    w_gu_sc [E_L, 2*128*32*2], w_dn_sc [E_L, 128*16*4] fp32   round 7: the same block scales as per-partition COLUMNS
                                 of the decode kernel's block-interleaved PSUM tiles (output partition q of a 1024-column
                                 window belongs to 128-block q // 16): w_gu_sc[e, (p, q, kb, g)] = s_gu[kb, g*16 + 8p +
                                 q // 16] (`gu_scale_cols`), w_dn_sc[e, (q, ib, G)] = s_dn[ib, 8G + q // 16]
                                 (`dn_scale_cols`); the kernel's runtime-offset DMAs load them per expert without a
                                 stride-0 partition pattern. Round 4's replicated rows (`replicate_gu_scales`,
                                 `replicate_rows`) are built only for the non-default control (`round4_scales`)
    gate_f32 [288, 4096] fp32   the router weight converted to fp32 once at load (round 4; the torch decode router: the
                                control behind ROUTE_KERNEL)
    gate_kpx [128, 32*297] bf16, oh_kp [128, 3*9] bf16, bias_r [64, 288] fp32   i15 plan 21: the decode routing kernel's
                        constants (`route_consts`): the router weight k-major per partition plus copies of this rank's 9
                        slot rows (`router_kpx`), the slots' one-hot over the experts (`slot_onehot_kp`), the bias on
                        every row
    slot_ids [9] fp32   round 13: the global id of each local slot (`moe_placement.slot_ids`; a tensor so that all
                        ranks share one compiled graph; it replaces the contiguous placement's `e0`)

Shared-expert shard (2048 / 32 = 64 rows, half an FP8 block): the FP8 bytes are sliced on 64-row (gate/up) /
64-column (down) boundaries and every 64-wide piece keeps its parent 128x128 block's scale, so the shard stays FP8 with
(64 x 128) / (128 x 64) scale blocks. `dequant_blk` infers the block shape from the weight and scale shapes. Every
rank holds an equal shard (one graph for all ranks, balanced work); no BF16 copy is made.

Scale blocks: a scale tensor [.., O/bo, I/bi] for a weight [.., O, I]; the 128x128 checkpoint blocks and the 64-wide
shard blocks above are both handled by `dequant_blk`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import moe_pc
from . import moe_placement as PL
from .common import BLOCK, Fp8W, to_trn_e4m3

HIDDEN = 4096
N_EXPERTS = 288
TOP_K = 8
SCALING = 2.5
LIMIT = 10.0
MOE_INTER = 2048


# --------------------------------------------------------------------------------------------- weights (CPU)


def _fp8_rows(ck, name, start, stop):
    """Rows [start, stop) of an FP8 linear [O, I] -> (w fp8 [stop-start, I], s [nb, I/128]) in the Trainium re-encoding.
    start/stop may be multiples of 64 inside a 128-row block: the piece keeps its parent block's scale."""
    w, s = ck.get_fp8(name)
    bo = math.gcd(stop - start, BLOCK) if (start % BLOCK or stop % BLOCK) else BLOCK
    assert start % bo == 0 and (stop - start) % bo == 0 and BLOCK % bo == 0, (name, start, stop)
    rows = torch.arange(start, stop, bo) // BLOCK  # parent block row of every bo-row piece
    W = to_trn_e4m3(Fp8W(w[start:stop].contiguous(), s[rows].contiguous().float()))
    return W.w, W.s


def _fp8_cols(ck, name, start, stop):
    w, s = ck.get_fp8(name)
    bi = math.gcd(stop - start, BLOCK) if (start % BLOCK or stop % BLOCK) else BLOCK
    assert start % bi == 0 and (stop - start) % bi == 0 and BLOCK % bi == 0, (name, start, stop)
    cols = torch.arange(start, stop, bi) // BLOCK
    W = to_trn_e4m3(Fp8W(w[:, start:stop].contiguous(), s[:, cols].contiguous().float()))
    return W.w, W.s


def _mlp_shard(ck, prefix, inter, rank, world):
    """gate/up rows and down columns [rank*n, (rank+1)*n) of an MLP with intermediate `inter`, n = inter / world."""
    assert inter % world == 0
    n = inter // world
    a, b = rank * n, (rank + 1) * n
    gw, gs = _fp8_rows(ck, prefix + "gate_proj.weight", a, b)
    uw, us = _fp8_rows(ck, prefix + "up_proj.weight", a, b)
    dw, ds = _fp8_cols(ck, prefix + "down_proj.weight", a, b)
    return {"sh_gu": torch.cat([gw, uw], 0), "sh_gu_s": torch.cat([gs, us], 0), "sh_dn": dw, "sh_dn_s": ds}


# i15-gpu plan 1: `shard_ffn(scales="channel")` re-encodes the routed experts' gate|up / down once at load to one fp32
# scale per output channel (`moe_pc.reencode`; the task's precision_allowance `routed_expert_weight_reencoding`): the
# shard then holds the re-encoded FP8 bytes (one copy, same layout) and the channel scales w_gu_c [E, 2I] / w_dn_c
# [E, H] instead of the block scales w_gu_s / w_dn_s (PC_COPY_KEYS); every routed kernel reads them (`is_pc`): the
# prefill kernel `moe_fp8_prefill_iprbw` (BF16 rows) and the decode kernel `moe_fp8_rows_tkg_m128_pc`. scales="block"
# (the default) builds the block-scaled shard (and runs the parent's kernels). The service picks it per profile
# (`Profile.expert_scales` -> `EngineConfig.expert_scales`): "channel" only where the contract allows the re-encode
# (C128); c64-mtp plan 1: the C64 contract allows only the checkpoint's FP8 128x128 block-scaled weights (or BF16
# dequant) and BF16 activations into them.
EXPERT_SCALES = ("block", "channel")
PC_COPY_KEYS = ("w_gu", "w_gu_c", "w_dn", "w_dn_c")

PREFILL_COPY = True  # plan 14: MoE shards carry the prefill copy slot (moe_placement "prefill copy slot"); False: the
#   parent's 9-slot shards (probes / tests only)
COPY_KEYS = ("w_gu", "w_gu_s", "w_dn", "w_dn_s")  # stacked per slot; the 10-slot tensors are <key>10
DECODE_COPIES = True  # glm-8k1k-i15-gpu plan 4: + the 3 decode copy slots (moe_placement "decode copy slots") after the
#   prefill copy: the 13-row stacks <key>13 hold 9 home, the prefill copy, the 3 decode copies; the prefill tensors
#   <key>10 and the 9-slot <key> are their [:10] / [:9] views (`decode_views`); decode routes over 12 slots (rows 0-8,
#   10-12) with the routing kernel's owner stage (`moe_route_nki.moe_route_own_tkg`). Needs PREFILL_COPY.
STACK_KEYS = COPY_KEYS + ("w_gu_sc", "w_dn_sc")  # with DECODE_COPIES: stored as <key>13, the rest are views

# Plan 19: the local experts' gate|up are stored in [128 x 4 KiB] tiles, the form the decode slot kernel, the retained
# decode kernel and the prefill kernel read (one contiguous 4 KiB run per partition instead of 1 KiB / 256 B runs at a
# 4 KiB partition stride; device j104: decode -3 to -15% per call, prefill unchanged). One copy: the same FP8 bytes
# permuted at load, the block scales unchanged. A shard holding the tiles carries w[GU_TILED] = GU_TILE_ROWS. The
# tile readers' argument builders pass a marked w_gu as is (no copy) and tile an unmarked (input-major) one in-graph
# (`gu_tiles`: tests and references on synthetic weights; never the engine, whose shards come from `shard_ffn`); the
# input-major readers (the cte_hybrid control, the plan-2 / round-4 control kernels) undo the tiles in-graph
# (`gu_natural`); `routed_dense_local` refuses a tiled shard (`require_gu_natural`: the engine never routes there).
GU_TILE_ROWS = 2  # kb rows (128-row blocks of H) per tile: 2 x (gate 1024 | up 1024) FP8 bytes of one LNC program
GU_TILED = "gu_tiled"  # shard key marking the tiled w_gu (and w_gu10)
GU_PROGS = 2  # LNC2 programs: each tile holds one program's I-half (= KERNEL_PROGS)


def relayout_gu(w_gu: torch.Tensor, R: int = GU_TILE_ROWS, nprog: int = GU_PROGS) -> torch.Tensor:
    """[E, H, 2I] input-major gate|up (cols 0..I-1 gate^T, I..2I-1 up^T) -> the same shape with the bytes permuted into
    tiles: flat per expert [p, j, k, kk, g, i] = old[(j R + kk) 128 + k, g I + p Ih + i] (Ih = I / nprog): program p's
    tile j holds, on partition k, kb rows j R .. j R + R - 1 (row k of each 128-row block), gate then up, its I-half.
    A permutation of whole runs of Ih bytes (a bijection; `unrelayout_gu` inverts it)."""
    E, h, i2 = w_gu.shape
    ih, kb = i2 // 2 // nprog, h // BLOCK
    assert kb % R == 0 and (i2 // 2) % (BLOCK * nprog) == 0, (h, i2, R, nprog)
    u = w_gu.view(torch.uint8)
    v = u.reshape(E, kb // R, R, BLOCK, 2, nprog, ih).permute(0, 5, 1, 3, 2, 4, 6).contiguous()
    return v.reshape(E, h, i2).view(w_gu.dtype)


def unrelayout_gu(w_t: torch.Tensor, R: int = GU_TILE_ROWS, nprog: int = GU_PROGS) -> torch.Tensor:
    """The inverse of `relayout_gu`: tiles -> the input-major [E, H, 2I] gate|up."""
    E, h, i2 = w_t.shape
    ih, kb = i2 // 2 // nprog, h // BLOCK
    u = w_t.view(torch.uint8)
    v = u.reshape(E, nprog, kb // R, BLOCK, R, 2, ih).permute(0, 2, 4, 3, 5, 1, 6).contiguous()
    return v.reshape(E, h, i2).view(w_t.dtype)


def gu_is_tiled(w: dict) -> bool:
    return w.get(GU_TILED) == GU_TILE_ROWS


def tile_gu(w: dict) -> dict:
    """A shallow copy of an input-major weights dict with w_gu (and the 10-slot w_gu10, whose [:9] view w_gu then is)
    in the kernels' tiled form and the GU_TILED mark (CPU; tests and benches on synthetic or natural weights)."""
    if GU_TILED in w:
        raise ValueError("tile_gu: w_gu is already tiled")
    out = dict(w)
    big = "w_gu13" if "w_gu13" in out else ("w_gu10" if "w_gu10" in out else None)
    if big is not None:
        out[big] = relayout_gu(out[big])
        for k in ("w_gu10", "w_gu"):
            if k != big and k in out:
                out[k] = out[big][: w[k].shape[0]]
    else:
        out["w_gu"] = relayout_gu(out["w_gu"])
    out[GU_TILED] = GU_TILE_ROWS
    return out


def untile_gu(w: dict) -> dict:
    """A shallow copy of a tiled shard with w_gu (and w_gu10, whose [:9] view w_gu then is) back in the input-major
    layout and without the GU_TILED mark (CPU references: `routed_dense_local` on a production shard)."""
    out = {k: v for k, v in w.items() if k != GU_TILED}
    if not gu_is_tiled(w):
        return out
    big = "w_gu13" if "w_gu13" in out else ("w_gu10" if "w_gu10" in out else None)
    if big is not None:
        out[big] = unrelayout_gu(out[big])
        for k in ("w_gu10", "w_gu"):
            if k != big and k in out:
                out[k] = out[big][: w[k].shape[0]]
    else:
        out["w_gu"] = unrelayout_gu(out["w_gu"])
    return out


def gu_natural(w: dict, key: str = "w_gu") -> torch.Tensor:
    """w[key] in the input-major [E, H, 2I] layout (undoing the tiles of a GU_TILED shard; references and tests)."""
    return unrelayout_gu(w[key]) if gu_is_tiled(w) else w[key]


def gu_tiles(w: dict) -> torch.Tensor:
    """w_gu in the kernels' tile layout: the shard's own tensor when it is marked (no copy), else (an input-major
    w_gu: tests / references only) a relaid copy."""
    return w["w_gu"] if gu_is_tiled(w) else relayout_gu(w["w_gu"])


def require_gu_natural(w: dict, who: str) -> None:
    if GU_TILED in w:
        raise ValueError(f"{who} reads w_gu in the input-major layout, but this shard stores it in [128 x 4 KiB] tiles "
                         f"(plan 19, moe.relayout_gu): the engine never routes here (decode M <= {ACTIVE_MAX_M}, "
                         f"prefill M > AUTO_DENSE_MAX_M); use the FP8 kernels, or moe.gu_natural for a reference")


def shard_ffn(ck, layer: int, rank: int, world: int, cfg=None, views: bool = True, moe: bool | None = None,
              scales: str = "block", decode_copies: bool | None = None) -> dict:
    """One rank's FFN weights for `layer` (CPU tensors; move with `common.to_device`).

    Dense layers: 1/world of the 12288 intermediate (384 = 3 FP8 blocks at world 32).
    MoE layers (world 32 only: any other world raises, there is no contiguous fallback): replicated router (bf16 gate +
    fp32 bias), the rank's 9 experts of the placement table (`moe_placement.experts(layer, rank)`, `rank` = the rank
    within the replica) stacked FP8 with scales in table order, their global ids `slot_ids` [9] fp32, and a 1/world
    shard of the shared expert (64 rows at world 32, see module docstring).

    Plan 14 (PREFILL_COPY): the experts are stacked over the 10 prefill slots (`moe_placement.prefill_experts`: the 9
    table experts, then the rank's copy) as w_gu10 / w_gu_s10 / w_dn10 / w_dn_s10, with the prefill slot tensors
    pf_slot_ids / pf_keep; w_gu / w_gu_s / w_dn / w_dn_s (what decode and every 9-slot path read) are the
    [:9] views of them (`decode_views`). views=False leaves the views out (the engine adds them after the move to the
    device, so the 9 slots are not stored twice).
    scales: the routed experts' FP8 scales, "block" (the checkpoint's 128x128 block scales) or "channel" (i15-gpu
    plan 1: re-encoded to one fp32 scale per output channel, `moe_pc.reencode`; the shared expert and the dense MLP keep
    their block scales either way).

    decode_copies (None: DECODE_COPIES): + the 3 decode copy slots and the owner stage's constants (plan 4). False for
    a layout that never decodes on these shards (the latency layout's prefill halves: 76 MB per MoE layer and rank,
    3.19 GB over the 42 MoE layers); the decode paths then route over the 9 table slots."""
    if scales not in EXPERT_SCALES:
        raise ValueError(f"shard_ffn: expert scales {scales!r} not in {EXPERT_SCALES}")
    pc = scales == "channel"
    if cfg is None:
        from merlin.serving.glm5_flash.reference.config import TextConfig

        cfg = TextConfig.from_model_dir(ck.model_dir)
    p = f"layers.{layer}.mlp."
    if not (cfg.is_moe(layer) if moe is None else moe):  # moe=True: gpu-mtp plan 4's MTP layer 45 (not in mlp_types)
        return _mlp_shard(ck, p, cfg.intermediate_size, rank, world)
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    if world != PL.EP_RANKS or E != PL.N_EXPERTS:
        raise ValueError(f"MoE layer {layer}: the placement table needs world {PL.EP_RANKS} and {PL.N_EXPERTS} "
                         f"experts, got world {world}, {E} experts (no contiguous fallback)")
    out = _mlp_shard(ck, p + "shared_experts.", I * cfg.n_shared_experts, rank, world)
    out["gate"] = ck.raw(p + "gate.weight").to(torch.bfloat16).contiguous()
    out["bias"] = ck.raw(p + "gate.e_score_correction_bias").float().contiguous()
    gu, gus, dn, dns = [], [], [], []
    dec = PREFILL_COPY and (DECODE_COPIES if decode_copies is None else decode_copies)
    slots = PL.prefill_experts(layer, rank) if PREFILL_COPY else PL.experts(layer, rank)
    if dec:  # plan 4: + the 3 decode copies after the prefill copy (`moe_placement.stack_experts`)
        slots = slots + PL.decode_copies(layer, rank)
    for e in slots:  # table order: slot s holds expert experts(layer, rank)[s]; slot 9 (plan 14): the copy
        q = f"{p}experts.{e}."
        gw, gs = _fp8_rows(ck, q + "gate_proj.weight", 0, I)
        uw, us = _fp8_rows(ck, q + "up_proj.weight", 0, I)
        dw, ds = _fp8_rows(ck, q + "down_proj.weight", 0, cfg.hidden_size)
        gu.append(torch.cat([gw, uw], 0).t())  # FP8 bytes transposed at load: still FP8, same block scales
        gus.append(torch.cat([gs, us], 0).t())
        dn.append(dw.t())
        dns.append(ds.t())
    st = lambda t: torch.stack(t).contiguous()  # noqa: E731
    if pc:  # i15-gpu plan 1: per-output-channel re-encoding (one FP8 copy; no block scales kept)
        qgu, cgu = moe_pc.reencode(st(gu), st(gus))
        qdn, cdn = moe_pc.reencode(st(dn), st(dns))
        stacked = dict(w_gu=relayout_gu(qgu), w_gu_c=cgu, w_dn=qdn, w_dn_c=cdn)
    else:
        stacked = dict(w_gu=relayout_gu(st(gu)), w_gu_s=st(gus), w_dn=st(dn), w_dn_s=st(dns))  # plan 19: gate|up tiles
    n9 = PL.EXPERTS_PER_RANK
    if dec:  # plan 4: the 13-row stacks (incl. the scale columns); every narrower tensor is a view (`decode_views`)
        if pc:  # plan 4 (gpu-mtp): the per-channel decode kernel's channel-scale columns
            stacked.update(w_gu_sc=gu_chan_cols(stacked["w_gu_c"]), w_dn_sc=dn_chan_cols(stacked["w_dn_c"]))
        else:
            stacked.update(w_gu_sc=gu_scale_cols(stacked["w_gu_s"]), w_dn_sc=dn_scale_cols(stacked["w_dn_s"]))
        out.update({k + "13": v for k, v in stacked.items()})
        out.update(PL.prefill_slot_tensors(layer, rank))
        out.update(PL.decode_slot_tensors(layer, rank))
    elif PREFILL_COPY:
        out.update({k + "10": v for k, v in stacked.items()})
        out.update(PL.prefill_slot_tensors(layer, rank))
    else:
        out.update(stacked)
    out["slot_ids"] = PL.slot_ids(layer, rank)
    out[GU_TILED] = GU_TILE_ROWS  # plan 19: w_gu (w_gu10) hold the [128 x 4 KiB] tiles
    if not dec:
        if pc:  # the decode kernel's channel-scale columns (`moe_fp8_rows_tkg_m128_pc`)
            out.update(w_gu_sc=gu_chan_cols(stacked["w_gu_c"][:n9]), w_dn_sc=dn_chan_cols(stacked["w_dn_c"][:n9]))
        else:
            out.update(w_gu_sc=gu_scale_cols(stacked["w_gu_s"][:n9]), w_dn_sc=dn_scale_cols(stacked["w_dn_s"][:n9]))
    if views:
        decode_views(out)
    out["gate_f32"] = out["gate"].float().contiguous()  # exact (bf16 -> fp32); the torch decode router (the control)
    # i15 plan 21: the decode routing kernel's constants (plan 4: over the 12 decode slots, + own_hs / own_po)
    out.update(route_consts(out["gate"], out["bias"], out["dec_slot_ids"] if dec else out["slot_ids"]))
    return out


def router_kpx(gate: torch.Tensor, slot_ids: torch.Tensor, parts: int = 128) -> torch.Tensor:
    """i15 plan 21: the routing kernel's router weight [parts, KB * (E + E_L)] bf16: per 128-row block kb of H, the
    gate's columns e (gate^T) followed by copies of this rank's slot rows gate[slot_ids[j]], k-major per partition:
    out[k, kb*(E + E_L) + c] = gx[c, kb*128 + k] with gx = cat(gate, gate[slot_ids]) (bf16 values unchanged)."""
    E, H = gate.shape
    gx = torch.cat([gate, gate[slot_ids.long()]], 0)  # [E + E_L, H]
    KB = H // parts
    return gx.t().reshape(KB, parts, gx.shape[0]).permute(1, 0, 2).reshape(parts, KB * gx.shape[0]).contiguous()


def slot_onehot_kp(slot_ids: torch.Tensor, E: int = N_EXPERTS, parts: int = 128) -> torch.Tensor:
    """i15 plan 21: oh[e, j] = [e == slot_ids[j]] as [parts, NBE * E_L] bf16, expert e = b*parts + q on partition q of
    block b (rows beyond E are 0)."""
    EL = slot_ids.numel()
    NBE = -(-E // parts)
    oh = torch.zeros(NBE * parts, EL, dtype=torch.bfloat16)
    oh[slot_ids.long(), torch.arange(EL)] = 1.0
    return oh.view(NBE, parts, EL).permute(1, 0, 2).reshape(parts, NBE * EL).contiguous()


def route_consts(gate: torch.Tensor, bias: torch.Tensor, slot_ids: torch.Tensor) -> dict:
    """i15 plan 21: the decode routing kernel's load-time inputs: gate_kpx (`router_kpx`), oh_kp (`slot_onehot_kp`),
    bias_r [ACTIVE_MAX_M, E] fp32 (the bias on every row: the kernel reads row t on partition t)."""
    E = gate.shape[0]
    return dict(gate_kpx=router_kpx(gate, slot_ids), oh_kp=slot_onehot_kp(slot_ids, E),
                bias_r=bias.float().view(1, E).expand(ACTIVE_MAX_M, E).contiguous())


def decode_views(w: dict) -> dict:
    """Plan 14: w_gu / w_gu_s / w_dn / w_dn_s := the [:9] views (the decode-table slots, contiguous, storage offset 0)
    of the 10-slot prefill stacks w_gu10 / .. (CPU or device; no copy). Every 9-slot path (decode, dense_local, the
    controls) reads exactly the parent's tensors' values; only the prefill FP8 path reads the 10 slots. No-op for a
    shard without the copy slot. Returns w."""
    if "w_gu13" in w:  # plan 4: <key>10 / <key> are the [:10] / [:9] views of the 13-row stacks
        for k in copy_keys(w, "13"):
            w[k + "10"] = w[k + "13"][: PL.PREFILL_SLOTS]
        for k in stack_keys(w, "13"):
            w[k] = w[k + "13"][: PL.EXPERTS_PER_RANK]
    elif "w_gu10" in w:
        for k in copy_keys(w, "10"):
            w[k] = w[k + "10"][: PL.EXPERTS_PER_RANK]
    return w


def is_pc(w: dict) -> bool:
    """i15-gpu plan 1: does the shard hold per-output-channel experts (`moe_pc.reencode`)?"""
    return "w_gu_c" in w or "w_gu_c10" in w or "w_gu_c13" in w


def stack_keys(w: dict, suffix: str = "") -> tuple:
    """The 13-row stack's keys (plan 4): the per-slot expert keys plus the decode kernel's scale columns."""
    return copy_keys(w, suffix) + ("w_gu_sc", "w_dn_sc")


def copy_keys(w: dict, suffix: str = "") -> tuple:
    """The per-slot expert keys of a shard: COPY_KEYS (block scales) or PC_COPY_KEYS (channel scales)."""
    return PC_COPY_KEYS if ("w_gu_c" + suffix) in w else COPY_KEYS


def to_pc(w: dict) -> dict:
    """A block-scaled expert dict (w_gu [E, H, 2I] input-major or tiled, w_gu_s, w_dn, w_dn_s; CPU) -> its
    per-channel re-encoding (`moe_pc.reencode`; same layout, w_gu_c / w_dn_c instead of the block scales; other keys
    kept). Tests, benches, probes."""
    out = {k: v for k, v in w.items() if k not in ("w_gu_s", "w_dn_s")}
    tiled = gu_is_tiled(w)
    gu = unrelayout_gu(w["w_gu"]) if tiled else w["w_gu"]
    qgu, out["w_gu_c"] = moe_pc.reencode(gu, w["w_gu_s"])
    out["w_gu"] = relayout_gu(qgu) if tiled else qgu
    out["w_dn"], out["w_dn_c"] = moe_pc.reencode(w["w_dn"], w["w_dn_s"])
    if "w_gu_sc" in w:
        out["w_gu_sc"] = gu_chan_cols(out["w_gu_c"])
        out["w_dn_sc"] = dn_chan_cols(out["w_dn_c"])
    return out


def gu_chan_cols(c: torch.Tensor, progs: int = 2, parts: int = 128, il: int = 8) -> torch.Tensor:
    """i15-gpu plan 1: gate|up channel scales [E, 2I] (gate 0..I-1, up I..) -> the pc decode kernel's per-partition
    columns [E, progs * parts * 2 * il]: element (p, q, g, t) = c[e, g*I + p*I/progs + il*q + t] (in the kernel's
    block-interleaved gate|up tile of program p, output partition q, interleave t holds feature il*q + t of the
    program's half)."""
    E, I2 = c.shape
    I = I2 // 2
    assert I % progs == 0 and I // progs == parts * il, (I, progs, parts, il)
    v = c.reshape(E, 2, progs, parts, il).permute(0, 2, 3, 1, 4)  # [E, p, q, g, t]
    return v.reshape(E, progs * parts * 2 * il).contiguous().float()


def dn_chan_cols(c: torch.Tensor, parts: int = 128, il: int = 8) -> torch.Tensor:
    """i15-gpu plan 1: down channel scales [E, H] -> the pc decode kernel's columns [E, parts * NGD * il]: element
    (q, G, t) = c[e, parts*il*G + il*q + t] (window G, output partition q, interleave t: h = 1024 G + 8q + t)."""
    E, H = c.shape
    NG = H // (parts * il)
    v = c.reshape(E, NG, parts, il).permute(0, 2, 1, 3)  # [E, q, G, t]
    return v.reshape(E, parts * NG * il).contiguous().float()


def expert_weights(w: dict, e: int, dtype=torch.bfloat16, gu=None) -> tuple:
    """(gate|up [H, 2I], down [I, H]) of local slot e in `dtype`, input-major, for a block-scaled or a per-channel
    (`is_pc`) shard (gu: the input-major gate|up stack, default `gu_natural(w)`)."""
    gu = gu_natural(w) if gu is None else gu
    if is_pc(w):
        return (moe_pc.dequant_pc(gu[e], w["w_gu_c"][e]).to(dtype),
                moe_pc.dequant_pc(w["w_dn"][e], w["w_dn_c"][e]).to(dtype))
    return dequant_blk(gu[e], w["w_gu_s"][e], dtype), dequant_blk(w["w_dn"][e], w["w_dn_s"][e], dtype)


def gu_scale_cols(s: torch.Tensor, progs: int = 2, parts: int = 128) -> torch.Tensor:
    """Gate|up block scales [E, KB, 2*IB] (cols 0..IB-1 gate, IB.. up) -> the decode kernel's per-partition scale
    columns [E, progs * parts * KB * 2] (round 7): element (p, q, kb, g) = s[e, kb, g*IB + p*IB/progs + q // grp] with
    grp = parts / (IB/progs) (16 at IB 16, LNC2). In the kernel's block-interleaved gate|up tile of program p, output
    partition q holds features 8q + t of the program's half, all in its 128-block q // 16, so the block scale of (kb, g)
    is the per-partition column [:, kb*2 + g]. Program p loads its [parts, KB*2] block of an expert's row with a
    runtime-offset DMA (static offset p * parts * KB*2, partition step KB*2). Same fp32 values, no re-quantization."""
    E, KB, IB2 = s.shape
    IB = IB2 // 2
    assert IB % progs == 0 and parts % (IB // progs) == 0, (IB, progs, parts)
    IBh = IB // progs
    grp = parts // IBh
    v = s.reshape(E, KB, 2, progs, IBh).permute(0, 3, 4, 1, 2)  # [E, p, b, kb, g]
    return v.unsqueeze(3).expand(E, progs, IBh, grp, KB, 2).reshape(E, progs * parts * KB * 2).contiguous()


def dn_scale_cols(s: torch.Tensor, parts: int = 128, il: int = 8) -> torch.Tensor:
    """Down block scales [E, IB, NBH] -> the decode kernel's per-partition scale columns [E, parts * IB * NBH/il]
    (round 7): element (q, ib, G) = s[e, ib, il*G + q // (parts/il)]. In the kernel's block-interleaved down tile of
    rows block ib and column window G (il = 8 blocks of 128), output partition q holds h = 1024 G + 8q + t, in block
    8G + q // 16, so the scale is the per-partition column [:, ib*NGD + G]. Program p loads its half
    [parts, IB/2 * NGD] of an expert's row (static offset p * IB/2 * NGD, partition step IB * NGD). Same fp32 values."""
    E, IB, NBH = s.shape
    assert NBH % il == 0 and parts % il == 0, (NBH, il, parts)
    NG = NBH // il
    v = s.reshape(E, IB, NG, il).permute(0, 3, 1, 2)  # [E, b, ib, G]
    return v.unsqueeze(2).expand(E, il, parts // il, IB, NG).reshape(E, parts * IB * NG).contiguous()


def round4_scales(w: dict) -> dict:
    """Round 4's replicated scale rows {w_gu_sr, w_dn_sr} for the non-default control kernel (`fp8_rows_r4`), built
    from a shard's w_gu_s / w_dn_s (CPU or device tensors; the production shard does not carry them since round 7)."""
    return dict(w_gu_sr=replicate_gu_scales(w["w_gu_s"]), w_dn_sr=replicate_rows(w["w_dn_s"]))


def replicate_rows(s: torch.Tensor, parts: int = 128) -> torch.Tensor:
    """[E, a, b] block scales -> [E, parts * a * b]: row e is s[e].flatten() repeated `parts` times (one copy per SBUF
    partition). The decode kernel (`moe_fp8_nki`) loads an expert's row with a runtime-offset DMA whose partition step
    is a*b (non-zero), instead of a stride-0 partition broadcast. Same fp32 values, no re-quantization."""
    E = s.shape[0]
    n = s[0].numel()
    return s.reshape(E, 1, n).expand(E, parts, n).reshape(E, parts * n).contiguous()


def replicate_gu_scales(s: torch.Tensor, progs: int = 2, parts: int = 128) -> torch.Tensor:
    """Gate|up block scales [E, KB, 2*IB] (cols 0..IB-1 gate, IB.. up) -> [E, progs * parts * KB * 2 * IB/progs]: per
    LNC program p the values s[e, kb, g*IB + p*IB/progs + b] in [kb, g, b] order (the program's intermediate half),
    repeated `parts` times. The decode kernel loads program p's [parts, KB*2*IB/progs] block of an expert's row with a
    runtime-offset DMA (static offset p * parts * KB*2*IB/progs, partition step KB*2*IB/progs). Same fp32 values."""
    E, KB, IB2 = s.shape
    IB = IB2 // 2
    assert IB % progs == 0, (IB, progs)
    h = s.reshape(E, KB, 2, progs, IB // progs).permute(0, 3, 1, 2, 4).reshape(E, progs, 1, KB * IB2 // progs)
    return h.expand(E, progs, parts, KB * IB2 // progs).reshape(E, -1).contiguous()


# --------------------------------------------------------------------------------------------- numerics (in-graph)


def dequant_blk(w: torch.Tensor, s: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """[.., O, I] fp8 x [.., O/bo, I/bi] fp32 -> [.., O, I] dtype; the block shape (bo, bi) is inferred."""
    *lead, O, I = w.shape
    no, ni = s.shape[-2], s.shape[-1]
    bo, bi = O // no, I // ni
    wb = w.to(torch.float32).reshape(*lead, no, bo, ni, bi)
    return (wb * s.reshape(*lead, no, 1, ni, 1)).reshape(*lead, O, I).to(dtype)


def swiglu(gu: torch.Tensor) -> torch.Tensor:
    """[.., 2I] (gate | up) -> silu(clamp(gate, max=10)) * clamp(up, -10, 10)."""
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g.clamp(max=LIMIT)) * u.clamp(min=-LIMIT, max=LIMIT)


def shared_partial(x, w, bf16=False):
    """This rank's shard of the shared expert / dense FFN: [M, H] fp32 (bf16 matmuls, fp32 accumulate). Round 13: the
    down projection's product is kept fp32 at the source, `.float()` directly after its F.linear (neuronx-cc then
    keeps the GEMM output fp32, Tick 10; on CPU F.linear rounds it to bf16 before the upcast): it is a cross-rank
    partial, summed in fp32 by the world reduce-scatter.
    bf16 (i15 plan 30, the prefill MoE partial in BF16): no `.float()`, the GEMM output rounded once to bf16."""
    gu = F.linear(x, dequant_blk(w["sh_gu"], w["sh_gu_s"], x.dtype))
    if bf16:
        return F.linear(swiglu(gu), dequant_blk(w["sh_dn"], w["sh_dn_s"], x.dtype))
    return F.linear(swiglu(gu), dequant_blk(w["sh_dn"], w["sh_dn_s"], x.dtype)).float()


def router(x, w, gate=None):
    """[M, H] bf16 -> (weights [M, 8] fp32, ids [M, 8] int32). Reference `ops.router`: fp32 logits (bf16 x and gate
    are exact in fp32), sigmoid scores, top-8 by scores + bias, weights = normalized scores x 2.5.
    Tie order: torch.topk (unspecified among exactly equal choice values) vs the reference's stable sort (lower id
    first); only exact fp32 ties at the 8th/9th place can change the selected set.
    gate: the router weight to use (default w["gate"]); the decode path passes the load-time fp32 copy w["gate_f32"]
    (the same values: no per-call conversion)."""
    logits = F.linear(x.float(), (w["gate"] if gate is None else gate).float())
    scores = torch.sigmoid(logits)
    choice = scores + w["bias"].float()
    _, idx = torch.topk(choice, TOP_K, dim=-1)
    wts = scores.gather(1, idx)
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * SCALING
    return wts, idx.to(torch.int32)


def keep_routing(wts, keep=None):
    """i15 plan 2 (padded rows leave the MoE): the routing weights wts [M, 8] fp32 times the rows' validity keep
    [M, 1] fp32 (1 = a real token, 0 = a padded row of a prefill chunk or an empty decode row; None = every row valid).
    A padded row's weights become exactly 0, so every slot mapping gives it affinity 0 and no routed kernel computes
    it: the FP8 prefill kernel's tiles (`prefill_tiles`) and the decode kernel's items (`row_items`) hold only rows
    with aff != 0. A valid row's weights are multiplied by 1.0 (exact): its routing, its expert outputs and the sums
    are unchanged bit for bit (each routed row is computed on its own; device-checked, i15 plan 2 j5). The router's
    choice (ids) is untouched; a padded row keeps its shared-expert / dense partial (static shapes), which only that
    padded row reads."""
    return wts if keep is None else wts * keep


def local_affinities(wts, ids, slot_ids):
    """Global routing -> (aff [M, E_L] fp32 routing weight of each local slot's expert, 0 if unselected; sel [M, E_L]
    fp32 0/1); slot_ids [E_L] fp32 = the global id of each local slot (round 13: the placement table's, `shard_ffn`).
    Scatter-free: top-k ids are distinct, so each (t, slot) gets at most one term (exact). Bookkeeping is fp32 on
    purpose: integer compares/reductions run ~36x slower on device (moe.md), and ids / counts < 2^24 are exact in fp32.
    One fp32 compare per top-k column into [M, E_L] (prefill sizes: no [M, k, E_L] intermediate)."""
    idf = ids.to(torch.float32)  # [M, k]
    e = slot_ids.to(torch.float32).view(1, -1)  # [1, E_L]
    aff = None
    sel = None
    for j in range(ids.shape[1]):
        hit = idf[:, j : j + 1] == e  # [M, EL]; ids of other ranks' experts never match
        a = torch.where(hit, wts[:, j : j + 1].float(), 0.0)
        aff = a if aff is None else aff + a
        sel = hit.to(torch.float32) if sel is None else sel + hit.to(torch.float32)
    return aff, sel


def _expert_mlp_rows(xs, gu_w, dn_w, scale):
    """xs [R, H] bf16 through one expert (input-major bf16 weights [H, 2I], [I, H]); h scaled by the fp32 routing
    weight `scale` [R, 1] before its bf16 rounding (0 rows contribute exactly 0). -> [R, H] bf16."""
    h = swiglu(xs @ gu_w)
    return ((h.float() * scale).to(xs.dtype)) @ dn_w


# --------------------------------------------------------------------------------------------- routed impls


def routed_dense_local(x, aff, w):
    """Every local expert over all M rows, the routing weight as a mask (0 for unselected rows). Exact; cost
    E_L * M expert rows. fp32 accumulation of the per-expert bf16 outputs. Input-major w_gu only (plan 19: a tiled
    shard raises; the engine never routes a call here, see `ffn_auto`)."""
    require_gu_natural(w, "routed_dense_local")
    EL = w["w_gu"].shape[0]
    acc = None
    for e in range(EL):
        gu_w, dn_w = expert_weights(w, e, x.dtype, gu=w["w_gu"])  # (i15-gpu plan 1: a per-channel shard too)
        y = _expert_mlp_rows(x, gu_w, dn_w, aff[:, e : e + 1]).float()
        acc = y if acc is None else acc + y
    return acc


CTE_BLOCK = 256  # moe_cte shard_on_i_hybrid block (kernel asserts B % 256 == 0): the cte_hybrid control only
PREFILL_TILE = 128  # rows per tile of the FP8 prefill kernel's expert-contiguous mapping (`prefill_tiles`)
PREFILL_MAX_M = 16384  # gathered rows of one mapping piece: the torch mapping runs one find_nonzero_indices chunk
# i15 plan 41: the served prefill chunk is 8192 rows per DP group, so a prefill FFN call gathers M = 4 x 8192 = 32768
# rows. The routed kernel takes any M (its HBM scratch scales with M, its SBUF does not); the mapping runs in pieces of
# PREFILL_MAX_M rows (`prefill_tiles`: each slot's tiles piece by piece, each piece's last tile padded with -1). A row's
# output depends only on its own routing (every tile row is computed alone), so the tiling does not change any row.
PREFILL_MAX_M_CALL = 2 * PREFILL_MAX_M  # gathered rows per prefill call
# How an M above PREFILL_MAX_M runs: "native" one map + one kernel call over all M rows (the default); "split" the rows
# in PREFILL_MAX_M-row halves, each its own map + kernel call (stage 1a of plan 41: the M 16384 graphs twice), the
# partials concatenated. Bitwise per row (test_moe_prefill_m32768.py; device job 2).
PREFILL_LARGE_M = "native"
PREFILL_LARGE_MODES = ("native", "split")
MAP_ROWS = 2048  # the mapping's row padding: indexed_flatten with f_len 128 needs rows % 2048 == 0


def _make_prefill_kernels():
    """The prefill-path NKI kernels, built at import time (defining an nki.jit kernel while dynamo traces fails; round
    15: nkilib directly, no vLLM-Neuron import): the mapping helpers nkilib `find_nonzero_indices` / `indexed_flatten`
    (`nki.jit()` of the nkilib functions, as the inherited vLLM-Neuron helpers built them), the FP8 prefill kernel
    `moe_fp8_prefill_nki.moe_fp8_prefill` and the cte_hybrid control `moe_cte_nki.moe_cte_bf16_hybrid` (nkilib
    `moe_cte`; vLLM-Neuron wrapped it with `nki.jit(mode="trace")`, whose mode this nki ignores). None on hosts without
    nki / nkilib / libtorch_neuronx_lite."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices
        from nkilib.core.subkernels.indexed_flatten import indexed_flatten

        from .moe_cte_nki import moe_cte_bf16_hybrid
        from .moe_fp8_prefill_nki import (moe_fp8_prefill, moe_fp8_prefill_ip, moe_fp8_prefill_ipd,
                                          moe_fp8_prefill_ipw, moe_fp8_prefill_ipx, moe_fp8_prefill_ipy,
                                          moe_fp8_prefill_ipye, moe_fp8_prefill_ipz, moe_fp8_prefill_ipp,
                                          moe_fp8_prefill_ipq, moe_fp8_prefill_ipr, moe_fp8_prefill_ipr12,
                                          moe_fp8_prefill_iprb, moe_fp8_prefill_iprh, moe_fp8_prefill_iprbh,
                                          moe_fp8_prefill_iprbw,
                                          moe_fp8_prefill_ips, moe_fp8_prefill_ipsq)
        from .moe_prefill_map_nki import prefill_map
    except ImportError:  # CPU-only host
        return None
    return {"find_nonzero_indices": wrap_nki(nki.jit()(find_nonzero_indices)),
            "indexed_flatten": wrap_nki(nki.jit()(indexed_flatten)),
            "fp8_prefill": wrap_nki(nki.jit(moe_fp8_prefill)),  # round 18's kernel (the retained control)
            "fp8_prefill_ip": wrap_nki(nki.jit(moe_fp8_prefill_ip)),  # plan 4: in place onto sh
            "fp8_prefill_ipw": wrap_nki(nki.jit(moe_fp8_prefill_ipw)),  # + static weight phases
            "fp8_prefill_ipd": wrap_nki(nki.jit(moe_fp8_prefill_ipd)),  # + the gate|up h scatter deferred
            "fp8_prefill_ipx": wrap_nki(nki.jit(moe_fp8_prefill_ipx)),  # + weight DMAs on two queues (the default)
            "fp8_prefill_ipy": wrap_nki(nki.jit(moe_fp8_prefill_ipy)),  # plan 16: + double-buffered panel, peeled tile
            "fp8_prefill_ipye": wrap_nki(nki.jit(moe_fp8_prefill_ipye)),  # plan 16: ipy, next stream issued first
            "fp8_prefill_ipz": wrap_nki(nki.jit(moe_fp8_prefill_ipz)),  # plan 16: ipy + x^T kept across I-slices
            "fp8_prefill_ipp": wrap_nki(nki.jit(moe_fp8_prefill_ipp)),  # plan 16: ipz + two row tiles per iteration
            "fp8_prefill_ipq": wrap_nki(nki.jit(moe_fp8_prefill_ipq)),  # plan 16: ipp, odd tile padded (no 2nd loop)
            "fp8_prefill_ipr": wrap_nki(nki.jit(moe_fp8_prefill_ipr)),  # i15 plan 6: ipq, 2 tiles peeled, 16-slot ring
            "fp8_prefill_ipr12": wrap_nki(nki.jit(moe_fp8_prefill_ipr12)),  # i15 plan 6: ipr, 12-slot ring
            "fp8_prefill_iprb": wrap_nki(nki.jit(moe_fp8_prefill_iprb)),  # i15 plan 30: ipr on a bf16 sh / out
            "fp8_prefill_iprh": wrap_nki(nki.jit(moe_fp8_prefill_iprh)),  # i15 plan 35: ipr, h^T kept (hkeep)
            "fp8_prefill_iprbh": wrap_nki(nki.jit(moe_fp8_prefill_iprbh)),  # i15 plan 35: iprb, h^T kept (hkeep)
            "fp8_prefill_iprbw": wrap_nki(nki.jit(moe_fp8_prefill_iprbw)),  # i15-gpu plan 1: per-channel W only
            "fp8_prefill_ips": wrap_nki(nki.jit(moe_fp8_prefill_ips)),  # i15 plan 6: ipr, weight DMAs 2 phases ahead
            "fp8_prefill_ipsq": wrap_nki(nki.jit(moe_fp8_prefill_ipsq)),  # i15 plan 6: ipq + 16-slot ring + lookahead
            "cte_bf16": wrap_nki(nki.jit(moe_cte_bf16_hybrid)),
            "prefill_map": wrap_nki(nki.jit(prefill_map))}  # i15 plan 36: routing -> (aff, tok, trips) in one kernel


_PREFILL = _make_prefill_kernels()
# The FP8 prefill kernel `routed_fp8_prefill` calls (plan 4; moe_fp8_prefill_nki.py, ops/moe.md "Open run, plan 4"):
# "fp8_prefill_ipx" (the default) accumulates onto the shared partial in place (no init copy; the caller's `sh` is
# consumed), runs its weight phases as static code, defers the gate|up h scatter by one row iteration and splits the
# weight DMAs over two queues; "fp8_prefill" is round 18's kernel (the retained control); "_ip" / "_ipw" / "_ipd" the
# intermediate steps. All bitwise equal (device j37 / j43). Benches and probes may switch it before tracing.
# Plan 23 (integration of plan 16): the default is PREFILL_AUTO, a static choice by the call's gathered rows M
# (`prefill_kernel_name`): plan 16's "fp8_prefill_ipz" for M <= 8192 (M 4096: 2.749 vs ipx 3.104 ms, j78) and
# "fp8_prefill_ipq" above (M 16384: 5.582 vs ipx 6.307 ms, j78); both bitwise ipx (and round 18's kernel) at E_L 9 / 10.
# i15 plan 6: above M 8192 "fp8_prefill_ipr" (ipq with two tiles peeled per weight phase and a 16-slot FP8 ring; M 16384
# real 5.381-5.395 vs ipq 5.547-5.578 ms, hot 13.57 vs 14.28, j8 / j16), bitwise ipq.
# Any registry name set here forces that kernel for every M (benches, tests).
PREFILL_AUTO = "fp8_prefill_auto"
PREFILL_BY_M = ((8192, "fp8_prefill_ipz"), (16384, "fp8_prefill_ipr"),
                (32768, "fp8_prefill_ipr"))  # (largest M, kernel), ascending; i15 plan 41: M 32768 (one call)
# Issue 17 item 1 (GLM_MOE_PREFILL_SMALL_M, deleted in integration plan 7): ipr / iprbh at 2048 < M <= 8192 is a dead
# end for the served dispatch (docs/KNOWN_DEAD_ENDS.md "Prefill MoE"; ops/moe.md "Issue 17"); ipz serves M <= 8192.
PREFILL_KERNEL = PREFILL_AUTO
PREFILL_KERNELS = ("fp8_prefill_ipx", "fp8_prefill", "fp8_prefill_ip", "fp8_prefill_ipw", "fp8_prefill_ipd",
                   "fp8_prefill_ipy", "fp8_prefill_ipye", "fp8_prefill_ipz", "fp8_prefill_ipp",
                   "fp8_prefill_ipq", "fp8_prefill_ipr", "fp8_prefill_ipr12", "fp8_prefill_ips", "fp8_prefill_ipsq",
                   "fp8_prefill_iprb", "fp8_prefill_iprh", "fp8_prefill_iprbh")  # (block-scaled shards; i15-gpu plan
#   1's per-channel kernels are PREFILL_PC)
# i15 plan 30: the kernel that runs on a BF16 shared partial in place of the fp32 one (`ffn_fp8_prefill(part="bf16")`)
# i15 plan 35: "fp8_prefill_iprbh" (iprb with the h exchange kept as h^T, `hkeep`; bitwise iprb) replaces iprb: M 16384
# real 5.193 / 5.192 vs iprb 5.459 / 5.456 ms, M 4096 real 2.595 / 2.594 vs 2.681 / 2.680, hot 12.93 vs 13.62 (j80)
PREFILL_BF16 = {"fp8_prefill_ipr": "fp8_prefill_iprbh", "fp8_prefill_iprh": "fp8_prefill_iprbh"}
PREFILL_DBUF = ("fp8_prefill_ipy", "fp8_prefill_ipye", "fp8_prefill_ipz", "fp8_prefill_ipp", "fp8_prefill_ipq",
                "fp8_prefill_ipr", "fp8_prefill_ipr12", "fp8_prefill_ips", "fp8_prefill_ipsq",
                "fp8_prefill_iprh")  # plan 16: two panels, the first row tile of every phase peeled
PREFILL_PAIR = ("fp8_prefill_ipp", "fp8_prefill_ipq", "fp8_prefill_ipr", "fp8_prefill_ipr12", "fp8_prefill_ips",
                "fp8_prefill_ipsq", "fp8_prefill_iprh")  # plan 16: two row
# tiles per loop iteration (sbuf_plan pair)
PREFILL_PAD = ("fp8_prefill_ipq", "fp8_prefill_ipr", "fp8_prefill_ipr12", "fp8_prefill_ips", "fp8_prefill_ipsq",
               "fp8_prefill_iprh")  # plan 16: pair="pad" (one trip tile per slot)
PREFILL_RING = {"fp8_prefill_ipr": 16, "fp8_prefill_ipr12": 12, "fp8_prefill_ips": 16, "fp8_prefill_ipsq": 16,
                "fp8_prefill_iprh": 16}  # i15 plan 6: FP8 staging slots (sbuf_plan ring; else 4)
PREFILL_XKEEP = ("fp8_prefill_ipz", "fp8_prefill_ipp", "fp8_prefill_ipq", "fp8_prefill_ipr", "fp8_prefill_ipr12",
                 "fp8_prefill_ips", "fp8_prefill_ipsq", "fp8_prefill_iprh")  # plan 16: x^T kept across the gate|up slices (HBM scratch; sbuf_plan xkeep)
PREFILL_DEFER_H = ("fp8_prefill_ipd", "fp8_prefill_ipx") + PREFILL_DBUF  # + `idh_old` (sbuf_plan)
# i15 plan 35: the h exchange kept as h^T in HBM (sbuf_plan hkeep: no `hrows` / `vh` / `idh_old`; + `hst`, `ch`, `cdh`)
PREFILL_HKEEP = ("fp8_prefill_iprh", "fp8_prefill_iprbh", "fp8_prefill_iprbw")
# i15-gpu plan 1: the per-channel kernel (`moe_fp8_prefill_iprbw` "w": BF16 rows, the microbench's W-only arm). A
# per-channel shard (`is_pc`) runs PREFILL_PC_KERNEL at every M (in place onto a fp32 or bf16 partial) unless
# PREFILL_KERNEL names one of PREFILL_PC.
PREFILL_PC = ("fp8_prefill_iprbw",)
PREFILL_PC_KERNEL = "fp8_prefill_iprbw"  # gpu-mtp plan 4: W only (i15-gpu plan 1's W8A8 arm, e4m3 rows, throttled
#   TensorE; removed)
PREFILL_STATIC_WEIGHTS = ("fp8_prefill_ipw", "fp8_prefill_ipd", "fp8_prefill_ipx") + PREFILL_DBUF  # every slot's
# weights streamed
_FP8_PREFILL_OVERRIDE = None  # test hook: a callable taking the prefill kernel's arguments (see use_fp8_prefill_kernel)


def use_fp8_prefill_kernel(fn):
    """Route `routed_fp8_prefill` to `fn(x, sh, aff, w_gu, w_gu_s, w_dn, w_dn_s, tok, trips) -> out [M, H] fp32`
    (tests: a CPU stand-in or a faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _FP8_PREFILL_OVERRIDE
    prev, _FP8_PREFILL_OVERRIDE = _FP8_PREFILL_OVERRIDE, fn
    return prev


def _prefill_kernel(name):
    if _PREFILL is None:
        raise RuntimeError(f"{name} needs nki / nkilib / libtorch_neuronx_lite (not importable on this host)")
    return _PREFILL[name]


def worst_case_blocks(T: int, EL: int, B: int = CTE_BLOCK, k: int = TOP_K) -> int:
    """Static block count N that holds every possible local routing: ceil((T*k' - (E_L-1)) / B) + E_L - 1, capped
    at T*k' (k' = min(k, E_L)); every expert's blocks are contiguous and padded to B rows."""
    tot = T * min(k, EL)
    return min(math.ceil((tot - (EL - 1)) / B) + EL - 1, tot)


def blockwise_mapping_nki(aff, B: int = CTE_BLOCK):
    """Expert-contiguous block mapping for moe_cte from fp32 affinities aff [T, E] (0 = unselected), as the Qwen
    engine builds it (flashnext ops/moe.py `_blockwise_mapping_nki`, round 3): block_to_expert from per-expert block
    counts, token_position_to_id [N*B] (-1 pads) from nkilib find_nonzero_indices + indexed_flatten (no T-sized
    scatter), A = number of active blocks. Needs T % 128 == 0, T <= 16384, E even (static checks in the caller)."""
    T, EL = aff.shape
    mask = (aff != 0).int()
    N = worst_case_blocks(T, EL, B)
    tpe = mask.sum(0)
    bpe = (tpe + B - 1) // B
    cum = torch.cumsum(bpe, 0)
    bid = torch.arange(N, device=aff.device)
    b2e = (bid.view(N, 1) >= cum[:-1].view(1, EL - 1)).sum(1)
    f_len = min(128, T // 16)
    zero = torch.zeros(1, dtype=torch.int32, device=aff.device)
    indices, _ = _prefill_kernel("find_nonzero_indices")[KERNEL_PROGS](
        input_tensor=mask.float(), col_start_id=zero, n_cols=EL, chunk_size=T)  # [E, T] int32 ascending, -1 pad
    flat = _prefill_kernel("indexed_flatten")[KERNEL_PROGS](
        input_tensor=indices, f_len=f_len, output_len=N * B + T,
        row_offsets=((cum - bpe) * (B // f_len)).to(torch.int32), row_offsets_start=zero, padding_val=-1)
    return flat[: N * B], b2e.to(torch.int32), N, cum[-1]


def routed_cte_hybrid(x, aff, w):
    """The NON-DEFAULT control (rounds 1-14's prefill path; benches and tests only since round 15): exact sparse
    routed experts with a dynamic trip count: nkilib moe_cte `shard_on_i_hybrid` with num_static_block=0 runs one
    hardware loop over the A active blocks (A = sum_e ceil(load_e / 256)) of the worst-case expert-contiguous mapping,
    so no assignment is dropped and empty capacity costs nothing (method and exactness argument: flashnext ops/moe.md,
    `nki_cte_hybrid`). GLM specifics: the local experts' FP8 weights are dequantized in-graph to a transient BF16 copy
    in the kernel layout (w_gu [E, H, 2, I], w_dn [E, I, H]); the clamped SwiGLU uses the kernel's gate_clamp_upper /
    up_clamp_lower/upper limits; E_L odd (9) gets one zero expert appended (never selected: 0 blocks) because the NKI
    mapping needs an even E; T is padded to a multiple of 256 with zero-affinity rows. POST_SCALE affinities (fp32),
    BF16 compute. Round 15: nkilib's moe_cte is called directly (`moe_cte_nki.moe_cte_bf16_hybrid`, the arguments the
    inherited vLLM-Neuron wrapper passed) and the mapping uses nkilib directly: no vLLM-Neuron import."""
    T0, H = x.shape
    EL = w["w_gu"].shape[0]
    I = w["w_dn"].shape[1]
    gu = dequant_blk(gu_natural(w), w["w_gu_s"], x.dtype)  # [EL, H, 2I] (plan 19: the tiles undone in-graph)
    dn = dequant_blk(w["w_dn"], w["w_dn_s"], x.dtype)  # [EL, I, H]
    if EL % 2:
        gu = torch.cat([gu, gu.new_zeros(1, H, 2 * I)], 0)
        dn = torch.cat([dn, dn.new_zeros(1, I, H)], 0)
        aff = torch.cat([aff, aff.new_zeros(T0, 1)], 1)
    E2 = gu.shape[0]
    T = -(-T0 // CTE_BLOCK) * CTE_BLOCK
    if T != T0:
        x = torch.cat([x, x.new_zeros(T - T0, H)], 0)
        aff = torch.cat([aff, aff.new_zeros(T - T0, E2)], 0)
    if T > PREFILL_MAX_M:
        raise ValueError(f"cte_hybrid: T={T} > {PREFILL_MAX_M} (one find_nonzero_indices chunk)")
    tpi, b2e, N, active = blockwise_mapping_nki(aff, CTE_BLOCK)
    conditions = (torch.arange(N + 2, device=aff.device) < active).to(torch.int32)  # kernel sums it: A trips
    out = _prefill_kernel("cte_bf16")[KERNEL_PROGS](
        x, aff.reshape(-1, 1), gu.view(E2, H, 2, I), dn, tpi, b2e.view(N, 1), conditions)
    return out[:T0].float()


# --------------------------------------------------------------------------------------------- FP8 prefill kernel


def prefill_tile_capacity(M: int, EL: int) -> int:
    """Rows NTr of the tile list for M gathered rows: E_L ceil(M / 128) tiles (every slot routed from every row: any
    affinity matrix fits, whatever its top-k) plus one sentinel tile per slot. At M 16384: 1161 rows (594 KB)."""
    return EL * -(-M // PREFILL_TILE) + EL


def prefill_tiles(aff):
    """The FP8 prefill kernel's mapping from dense local affinities aff [M, E_L] fp32 (0 = unselected), on device with
    static shapes (nkilib find_nonzero_indices + indexed_flatten, as `blockwise_mapping_nki`; no T-sized scatter, no
    host read). Returns
        tok   [NTr, 128] int32  expert e's routed rows (ascending) in tiles [first_e, first_e + nt_e) (-1 pads), then
                                one all -1 sentinel tile; all -1 after the last slot
        trips [3*E_L, 1] int32  active_e (rows_e > 0), nt_e = ceil(rows_e / 128), first_e = sum_{e' < e} (nt_e' + 1)
    The mapping runs on Tm = max(2048, ceil(M / 2048) * 2048) <= 16384 rows (zero rows: never selected; indexed_flatten
    with f_len 128 needs Tm % 2048 == 0) and an even column count (E_L odd: one zero column, never selected). Counts and
    offsets are fp32 bookkeeping (exact: integers < 2^24; moe.md "Device findings")."""
    M, EL = aff.shape
    if M > PREFILL_MAX_M:  # i15 plan 41: piece by piece
        return prefill_tiles_pieces(aff)
    E2 = EL + EL % 2
    Tm = max(MAP_ROWS, -(-M // MAP_ROWS) * MAP_ROWS)
    if Tm > PREFILL_MAX_M:
        raise ValueError(f"prefill_tiles: M={M} > {PREFILL_MAX_M} (one find_nonzero_indices chunk)")
    NTr = prefill_tile_capacity(M, EL)
    mask = F.pad((aff != 0).to(torch.float32), (0, E2 - EL, 0, Tm - M))  # [Tm, E2]
    cnt = mask.sum(0)  # [E2] routed rows per slot
    nt = torch.floor((cnt + (PREFILL_TILE - 1)) / PREFILL_TILE)  # tiles per slot
    span = nt + 1  # + the slot's sentinel tile
    first = torch.cumsum(span, 0) - span
    zero = torch.zeros(1, dtype=torch.int32, device=aff.device)
    indices, _ = _prefill_kernel("find_nonzero_indices")[KERNEL_PROGS](
        input_tensor=mask, col_start_id=zero, n_cols=E2, chunk_size=Tm)  # [E2, Tm] int32 ascending, -1 pad
    flat = _prefill_kernel("indexed_flatten")[KERNEL_PROGS](
        input_tensor=indices, f_len=PREFILL_TILE, output_len=NTr * PREFILL_TILE + Tm, row_offsets=first.to(torch.int32),
        row_offsets_start=zero, padding_val=-1)
    tok = flat[: NTr * PREFILL_TILE].view(NTr, PREFILL_TILE)
    trips = torch.cat([(cnt[:EL] > 0).to(torch.float32), nt[:EL], first[:EL]]).to(torch.int32).view(3 * EL, 1)
    return tok, trips


def prefill_tiles_pieces(aff):
    """i15 plan 41: `prefill_tiles` of M > PREFILL_MAX_M rows (M a multiple of PREFILL_MAX_M, at most
    PREFILL_MAX_M_CALL): the rows in pieces of PREFILL_MAX_M, each piece's mapping by `prefill_tiles`, merged by
    `merge_piece_tiles`. The map kernel builds the same bits (`moe_prefill_map_nki`, PIECE). Host-side reference (reads
    the pieces' trips back): tests, benches and the self-test."""
    M, EL = aff.shape
    if M % PREFILL_MAX_M or M > PREFILL_MAX_M_CALL:
        raise ValueError(f"prefill_tiles: M={M} is not a multiple of {PREFILL_MAX_M} up to {PREFILL_MAX_M_CALL}")
    parts = [prefill_tiles(aff[b:b + PREFILL_MAX_M]) for b in range(0, M, PREFILL_MAX_M)]
    tok, trips = merge_piece_tiles(parts, M, EL)
    return tok.to(aff.device), trips.to(aff.device)


def merge_piece_tiles(parts, M: int, EL: int):
    """i15 plan 41 (host, CPU tensors out): the tiling of M rows from its pieces' `prefill_tiles` (tok_i, trips_i) of
    PREFILL_MAX_M rows each: slot s's tiles are piece 0's nt_{0,s} tiles, then piece 1's nt_{1,s} tiles (row ids + the
    piece's first row), then its sentinel; nt_s = sum of the pieces', first_s = sum_{s' < s} (nt_s' + 1), all -1 after
    the last slot; active_s = any piece's."""
    NTr = prefill_tile_capacity(M, EL)
    tok = torch.full((NTr, PREFILL_TILE), -1, dtype=torch.int32)
    parts = [(tk.cpu(), tr.cpu().view(-1)) for tk, tr in parts]
    act, nts, firsts = [], [], []
    r = 0
    for s in range(EL):
        firsts.append(r)
        n_s = 0
        for i, (tk, tr) in enumerate(parts):
            nt, f0 = int(tr[EL + s]), int(tr[2 * EL + s])
            blk = tk[f0:f0 + nt]
            tok[r:r + nt] = torch.where(blk >= 0, blk + i * PREFILL_MAX_M, blk)
            r += nt
            n_s += nt
        nts.append(n_s)
        act.append(int(any(int(tr[s]) for _, tr in parts)))
        r += 1  # the sentinel
    return tok, torch.tensor(act + nts + firsts, dtype=torch.int32).view(3 * EL, 1)


def prefill_kernel_args(x, aff, w, sh, tok, trips):
    """The FP8 prefill kernel's inputs: the rows, the shared partial, the flat affinities [M*E_L, 1], 2-D [E_L, row]
    views of the FP8 experts and of their natural block scales (no copy), the tile list and the trip counts."""
    M, H = x.shape
    EL = w["w_gu"].shape[0]
    gs, ds = ("w_gu_c", "w_dn_c") if is_pc(w) else ("w_gu_s", "w_dn_s")  # i15-gpu plan 1: the channel scales
    return (x.contiguous(), sh.contiguous(), aff.reshape(M * EL, 1), gu_tiles(w).reshape(EL, -1),
            w[gs].reshape(EL, -1), w["w_dn"].reshape(EL, -1), w[ds].reshape(EL, -1), tok, trips)


def routed_fp8_prefill(x, aff, w, sh=None, mapped=None):
    """This rank's routed experts at prefill sizes (rounds 15-16): the NKI kernel `moe_fp8_prefill_nki.moe_fp8_prefill`
    on the LNC2 grid over the expert-contiguous 128-row tiles of `prefill_tiles`: each active local expert's FP8 bytes
    stream once per call and every 128x128 block is dequantized once on chip (bf16(fp8 x s), bitwise dequant_blk) into
    a 32 KiB BF16 panel slice (round 16: four gate|up I-slices, two down H-slices; ~72 KiB of resident SBUF), all of
    the expert's routed rows run through each slice (no BF16 copy of any expert in HBM, inactive experts read nothing,
    every assignment computed: no capacity, no drops). Numerics: fp32 PSUM accumulation, clamped
    SwiGLU x routing weight in fp32 with one bf16 rounding of h, fp32 down projection, fp32 accumulation over the
    local experts in slot order onto `sh`. Returns sh + routed [M, H] fp32 (sh None: zeros, the routed part alone; the
    FFN passes the shared partial, which removes the in-graph add). 0 < M <= 16384 (else ValueError); a missing kernel
    raises (there is no fallback). Plan 4: the default kernels (plan 23: `prefill_kernel_name`) accumulate onto `sh`'s
    buffer in place and returns it, so `sh` is CONSUMED: callers pass a fresh tensor and never read it afterwards.
    i15 plan 36: mapped = (tok, trips) already built by `prefill_map` (aff then its flat [M*E_L, 1] affinities): no
    `prefill_tiles`."""
    M, H = x.shape
    if not 0 < M <= PREFILL_MAX_M_CALL:
        raise ValueError(f"routed_fp8_prefill needs 0 < M <= {PREFILL_MAX_M_CALL} gathered rows, got {M}")
    if sh is None:
        sh = torch.zeros(M, H, dtype=torch.float32, device=x.device)
    tok, trips = prefill_tiles(aff) if mapped is None else mapped
    args = prefill_kernel_args(x, aff, w, sh, tok, trips)
    if _FP8_PREFILL_OVERRIDE is not None:
        return _FP8_PREFILL_OVERRIDE(*args)
    name = prefill_kernel_name(M)
    if is_pc(w):  # i15-gpu plan 1: a per-channel shard runs the pc kernel (fp32 or bf16 partial, any M)
        if name not in PREFILL_PC:
            name = PREFILL_PC_KERNEL
        return _prefill_kernel(name)[KERNEL_PROGS](*args)[0]
    if sh.dtype == torch.bfloat16:  # i15 plan 30: the bf16 twin (ValueError if the M's kernel has none)
        if name not in PREFILL_BF16:
            raise ValueError(f"no bf16-partial twin of {name!r} (PREFILL_BF16 {PREFILL_BF16})")
        name = PREFILL_BF16[name]
    if name not in PREFILL_KERNELS:
        raise ValueError(f"PREFILL_KERNEL {name!r} not in {PREFILL_KERNELS}"
                         + (" (a per-channel kernel needs a per-channel shard: moe.to_pc)" if name in PREFILL_PC else ""))
    return _prefill_kernel(name)[KERNEL_PROGS](*args)[0]  # (out, h scratch planes)


def prefill_kernel_name(M: int) -> str:
    """The registry kernel `routed_fp8_prefill` runs for M gathered rows: PREFILL_KERNEL itself when it names a kernel,
    else (PREFILL_AUTO, the default; plan 23) the first PREFILL_BY_M entry whose bound is >= M (static in M)."""
    if PREFILL_KERNEL != PREFILL_AUTO:
        return PREFILL_KERNEL
    for bound, name in PREFILL_BY_M:
        if M <= bound:
            return name
    raise ValueError(f"no prefill kernel for M {M} (PREFILL_BY_M {PREFILL_BY_M})")


# --------------------------------------------------------------------------------------------- routed-row decode


BLOCK_MAX_M = 64  # the served block-scaled kernel's row limit (`moe_fp8_nki.M_MAX`)
ACTIVE_MAX_M = 128  # gpu-mtp plan 4: the MTP k = 1 verify step (32 rows per group); was 64  # gathered rows of a decode-sized call (4 groups x bucket 8 / 16 = 32 / 64); the kernel takes M <= 64
KERNEL_PARTS = 128  # SBUF partitions the kernel replicates scales / slot weights over
KERNEL_PROGS = 2  # LNC2 programs: w_gu_sc holds each program's gate|up scale columns (`gu_scale_cols`)
ITEM_ROWS = 16  # routed rows of one expert per work item (Tb; an expert with more rows gets more items)


def _make_fp8_active_kernel(r4: bool = False, pc: bool = False, m128: bool = False, loc: str = ""):
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        if r4:
            from .moe_fp8_r4_nki import moe_fp8_rows_tkg_r4 as kernel
        elif pc:  # gpu-mtp plan 4: per-output-channel experts, M <= 128 (i15-gpu plan 1's pc path + plan 12's splits)
            from .moe_fp8_m128_nki import moe_fp8_rows_tkg_m128_pc as kernel
        elif loc:  # glm-agentx-uc-c32 plan 38: the item-local down projection at 64 < M <= 128 (bitwise form "a")
            from .moe_fp8_loc_nki import moe_fp8_rows_tkg_loc_a as kernel
        elif m128:  # gpu-mtp plan 4: block-scaled experts at 64 < M <= 128 (plan 12's native M 128 kernel; control)
            from .moe_fp8_m128_nki import moe_fp8_rows_tkg_m128 as kernel
        else:
            from .moe_fp8_nki import moe_fp8_rows_tkg as kernel
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return wrap_nki(nki.jit(kernel))


_FP8_ACTIVE = _make_fp8_active_kernel()  # built at import time: defining an nki.jit kernel while dynamo traces fails
_FP8_ACTIVE_PC = _make_fp8_active_kernel(pc=True)  # the decode kernel of a per-channel shard (M <= 128)
_FP8_ACTIVE_M128 = _make_fp8_active_kernel(m128=True)  # block-scaled shard at 64 < M <= 128 (the control)
# glm-agentx-uc-c32 plan 38: the item-local decode kernel at 64 < M <= 128 (`moe_fp8_loc_nki`): "a" bitwise the M
# <= 128 body above. Served where DECODE_LOCAL names a form (the profile's `moe_local`, set by the Engine:
# `set_decode_local`).
LOC_FORMS = ("a",)
_FP8_ACTIVE_LOC = {f: _make_fp8_active_kernel(loc=f) for f in LOC_FORMS}
DECODE_LOCAL = ""  # "" (the M <= 128 body) or a LOC_FORMS form; module level, read while the regions are traced


def set_decode_local(form: str) -> None:
    """Plan 38: serve the item-local decode kernel `form` ("a"; "" off) at 64 < M <= 128 gathered rows. The
    Engine calls it from its config (EngineConfig.moe_local, the profile's), on every rank before any region is
    traced; M <= 64 and per-channel shards are unaffected."""
    global DECODE_LOCAL
    form = form or ""
    if form and form not in LOC_FORMS:
        raise ValueError(f"moe_local must be one of {LOC_FORMS} or '' (off), got {form!r}")
    DECODE_LOCAL = form


def _active_kernel(w, M: int = 0, local: str | None = None):
    """The routed-row decode kernel for shard w and M gathered rows: `moe_fp8_rows_tkg_m128_pc` on a per-channel shard
    (any M <= 128), else the block one (`moe_fp8_rows_tkg` up to 64 rows, plan 12's `moe_fp8_rows_tkg_m128` above;
    plan 38: above 64 rows the item-local form `local`, default DECODE_LOCAL, when one is set)."""
    if is_pc(w):
        return _FP8_ACTIVE_PC
    if M <= BLOCK_MAX_M:
        return _FP8_ACTIVE
    form = DECODE_LOCAL if local is None else local
    return _FP8_ACTIVE_LOC[form] if form else _FP8_ACTIVE_M128


PAD_ROWS = ACTIVE_MAX_M  # plan 11's padded control: 64 < M < 128 gathered rows on the M 128 kernel's 128 rows


def kernel_rows(M: int, m_kernel: int | None = None) -> int:
    """The routed decode kernels' row count for M gathered rows. glm-agentx-uc-c32 plan 34: M itself (the M <= 128 body,
    `moe_fp8_m128_nki` block and per-channel, splits its down / scatter PSUM tiles with ceil division, so the
    decode-only replica's 24-row verify, M 96, runs natively on M 128's split structure). m_kernel: an explicit row
    count >= M (the control: PAD_ROWS for plan 11's form, which padded 64 < M < 128 to 128 rows while plan 12's floor
    split refused M 96: "down / scatter PSUM split IL=8 M=96 TS=1 SS=1")."""
    if m_kernel is None:
        return M
    if not M <= m_kernel <= ACTIVE_MAX_M:
        raise ValueError(f"kernel rows {m_kernel} for {M} gathered rows: need M <= rows <= {ACTIVE_MAX_M}")
    return m_kernel


def _pad_rows(t, M: int):
    """Plan 11: t [m, ...] with M - m zero rows appended (t itself when m == M). The extra rows get no work item (the
    fused path: validity 0, so no routing weight, `keep_routing`; the torch glue: no item columns, `row_items`
    m_kernel), so every real row's partial is computed on its own as before (i15 plan 2: rows are independent); the
    output keeps the real rows only. Plan 34: used by the padded control only (`kernel_rows` m_kernel)."""
    return t if t.shape[0] == M else torch.cat([t, t.new_zeros((M - t.shape[0],) + tuple(t.shape[1:]))])


def _make_route_kernel(debug: bool = False, own: bool = False):
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import moe_route_nki as RN
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    if own:  # plan 4: the 12-slot form with the owner stage
        return wrap_nki(nki.jit(RN.moe_route_own_tkg_debug if debug else RN.moe_route_own_tkg))
    return wrap_nki(nki.jit(RN.moe_route_tkg_debug if debug else RN.moe_route_tkg))


ROUTE_KERNEL = True  # i15 plan 21: the decode path's routing glue in one NKI kernel (False: the torch glue, the control)
_ROUTE = _make_route_kernel()
_ROUTE_DEBUG = _make_route_kernel(debug=True)  # + (aff, choice, marked, scores): tests, the self-test, probes
_ROUTE_OWN = _make_route_kernel(own=True)  # plan 4: 12 decode slots + the owner stage
_ROUTE_OWN_DEBUG = _make_route_kernel(debug=True, own=True)  # + (own [M, 12], moved flags [M, 97])
_ROUTE_OVERRIDE = None  # test hook (see use_route_kernel)
_FP8_ROWS_R4 = _make_fp8_active_kernel(r4=True)  # round 4's kernel: the non-default control (`fp8_rows_r4`)
_FP8_ACTIVE_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_fp8_active_kernel)


def use_fp8_active_kernel(fn):
    """Route `routed_fp8_active` to `fn(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first) -> parts
    [P, H, M] fp32` (tests: a CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the previous
    override."""
    global _FP8_ACTIVE_OVERRIDE
    prev, _FP8_ACTIVE_OVERRIDE = _FP8_ACTIVE_OVERRIDE, fn
    return prev


def use_route_kernel(fn):
    """Route `route_tables` to `fn(x, gate_kpx, oh_kp, bias_r, keep) -> (G, GT, affR, item_e, n_items, e_first)`
    (tests: a CPU stand-in or a faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _ROUTE_OVERRIDE
    prev, _ROUTE_OVERRIDE = _ROUTE_OVERRIDE, fn
    return prev


def item_rows(M: int) -> int:
    """Tb, the columns of a work item for M gathered rows."""
    return min(ITEM_ROWS, M)


def local_affinities_dense(wts, ids, slot_ids):
    """`local_affinities`' aff [M, E_L] (routing weight of each local slot's expert, 0 if unselected) in one broadcast
    fp32 compare of the ids against slot_ids [E_L] fp32 (round 13: the placement table's global id of each slot) plus
    `where`, instead of a loop over the 8 top-k columns (the decode path's fewer ops): the top-8 ids of a row are
    distinct, so each (row, slot) sums at most one nonzero term (exact). fp32 bookkeeping (moe.md "Device findings"):
    no integer compare, scatter or host read; all ranks share one graph (the placement enters only as slot_ids)."""
    hit = ids.to(torch.float32).unsqueeze(-1) == slot_ids.to(torch.float32).view(1, 1, -1)  # [M, k, E_L]
    return torch.where(hit, wts.float().unsqueeze(-1), 0.0).sum(1)


def row_items(aff, Tb: int, rows=None, m_kernel: int | None = None):
    """The kernel's work items from dense local affinities aff [M, E_L] fp32 (0 = unselected), built on device with
    static shapes, no scatter and no host read.

    Item list: the experts in ascending id order, expert e (n_e routed rows) owning ceil(n_e / Tb) consecutive items;
    item c of e holds e's routed rows of rank [c*Tb, (c+1)*Tb) (ascending row order), slot s = rank - c*Tb. Capacity
    W = E_L * ceil(M / Tb) (every expert routed from every row). Returns
        G      [W+1, M*Tb] bf16 G[w, t*Tb + s] = 1 iff row t is item w's slot s (0/1: exact in bf16); row W is 0
        GT     [W, Tb*M] bf16   its transpose per item
        affR   [W, 128*Tb] fp32 item w's slot weights (aff[t, e], 0 for an empty slot), repeated 128x
        item_e [W+1, 1] int32   the item's expert; entries >= n (and the extra last one) hold 0, a valid id
        n      [1, 1] int32     number of items
    Bookkeeping is fp32 (exact: every value is an integer < 2^24) like `local_affinities`; slot weights are selected
    with `where` (one nonzero term per sum: exact). The clamps change nothing for valid input; they keep every
    runtime DMA offset of the kernel in range whatever the input.
    rows: plan 4, the weight row of each slot (item_e names rows: the 12 decode slots of the 13-row stack, see
    `moe_placement.decode_slot_rows`); None = the slot index.
    m_kernel: glm-agentx-uc-c32 plan 11, the kernel's row count (`kernel_rows`, >= M; None = M): G / GT get its row
    columns, rows M .. m_kernel - 1 in no item (zero columns); the items, W and affR are M's."""
    M, EL = aff.shape
    f32 = torch.float32
    dev = aff.device
    C = -(-M // Tb)  # items per expert at most
    W = EL * C
    sel = (aff != 0).to(f32)  # [M, E_L]
    rank = torch.cumsum(sel, 0) - sel  # [M, E_L] rank of row t among expert e's rows (where selected)
    nch = torch.floor((sel.sum(0) + (Tb - 1)) / Tb)  # [E_L] items of each expert
    start = torch.cumsum(nch, 0) - nch  # [E_L] first item of each expert
    w_ids = torch.arange(W, device=dev, dtype=f32).view(W, 1)
    own = (w_ids >= start.view(1, EL)) & (w_ids < (start + nch).view(1, EL))  # [W, E_L] item -> expert (one-hot or 0)
    e_ids = torch.arange(EL, device=dev, dtype=f32) if rows is None else torch.tensor(rows, device=dev, dtype=f32)
    zero = torch.zeros((), device=dev, dtype=f32)
    item_e = torch.where(own, e_ids.view(1, EL), zero).sum(1)  # [W] (0 for an unused item)
    chunk = w_ids.view(W) - torch.where(own, start.view(1, EL), zero).sum(1)  # [W] chunk index within its expert
    o3 = own.unsqueeze(1)  # [W, 1, E_L]
    sel_w = torch.where(o3, sel.unsqueeze(0), zero).sum(-1)  # [W, M] the item's expert's selection column
    rank_w = torch.where(o3, rank.unsqueeze(0), zero).sum(-1)  # [W, M]
    aff_w = torch.where(o3, aff.to(f32).unsqueeze(0), zero).sum(-1)  # [W, M] (one nonzero term: exact)
    slot = rank_w - chunk.view(W, 1) * Tb  # [W, M] the row's slot in the item (valid where 0 <= slot < Tb)
    s_ids = torch.arange(Tb, device=dev, dtype=f32).view(1, 1, Tb)
    hit = (sel_w.unsqueeze(-1) > 0) & (slot.unsqueeze(-1) == s_ids)  # [W, M, Tb]
    G = hit.to(f32)
    affs = torch.where(hit, aff_w.unsqueeze(-1), zero).sum(1)  # [W, Tb] slot weights (one nonzero term: exact)
    affR = affs.view(W, 1, Tb).expand(W, KERNEL_PARTS, Tb).reshape(W, KERNEL_PARTS * Tb).contiguous()
    top = EL - 1 if rows is None else max(rows)
    item_e = torch.cat([item_e, zero.view(1)]).clamp(0, top).to(torch.int32).view(W + 1, 1)
    n = nch.sum().clamp(0, W).to(torch.int32).view(1, 1)
    Mk = M if m_kernel is None else m_kernel
    if Mk != M:  # plan 11: the kernel's extra rows (computed here, never an input's rows: neuronx-cc 2.28 fails a
        # graph input [96, 9] fp32 concatenated to 128 rows, NCC_IBIR243 "Access pattern out of bounds")
        G = torch.cat([G, G.new_zeros(W, Mk - M, Tb)], 1)
    Gx = torch.cat([G.reshape(W, Mk * Tb), G.new_zeros(1, Mk * Tb)])  # + the all-zero row W (read after the last item)
    return Gx.to(torch.bfloat16), G.transpose(1, 2).reshape(W, Tb * Mk).to(torch.bfloat16), affR, item_e, n


def first_item_expert(aff, Tb: int, rows=None):
    """e_first [1, 1] int32: item 0's expert (`row_items`' item_e[0]) from the slot counts alone: the lowest local slot
    with any routed row, 0 when there is no item (item_e[0] of an empty list). i15 plan 13: the same fp32 ops as
    `row_items`' nch / start and its item -> expert row 0 (start_e <= 0 < start_e + nch_e), so equal to item_e[0] for
    every input, but independent of the [W, ...] item tensors: the kernel's prologue keys item 0's gate|up weight DMA
    on it and can issue that DMA while the rest of the item mapping is still being built."""
    EL = aff.shape[1]
    f32 = torch.float32
    sel = (aff != 0).to(f32)
    nch = torch.floor((sel.sum(0) + (Tb - 1)) / Tb)  # [E_L] items of each expert (as row_items)
    start = torch.cumsum(nch, 0) - nch
    zero = torch.zeros((), device=aff.device, dtype=f32)
    own0 = (start <= 0) & (start + nch > 0)  # [E_L] item 0 -> expert (one-hot, or all false for no item)
    ids = (torch.arange(EL, device=aff.device, dtype=f32) if rows is None
           else torch.tensor(rows, device=aff.device, dtype=f32))  # plan 4: weight rows
    e_first = torch.where(own0, ids, zero).sum()
    return e_first.clamp(0, EL - 1 if rows is None else max(rows)).to(torch.int32).view(1, 1)


def kernel_weights(w, r4: bool = False) -> tuple:
    """The routed kernel's weight inputs: 2-D [E_L, row] views of the FP8 experts (no copy) and of the per-partition
    scale columns (round 4's control kernel, r4=True: its replicated scale rows)."""
    EL, H, I2 = w["w_gu"].shape
    gs, ds = ("w_gu_sr", "w_dn_sr") if r4 else ("w_gu_sc", "w_dn_sc")
    wg = gu_natural(w) if r4 else gu_tiles(w)  # plan 19: round 4's control reads the input-major layout
    return wg.reshape(EL, H * I2), w[gs], w["w_dn"].reshape(EL, (I2 // 2) * H), w[ds]


def owner_on(w) -> bool:
    """Plan 4: the shard carries the decode copies and the owner stage's constants (the 12-slot decode routing)."""
    return "own_hs" in w


def stack_weights(w) -> tuple:
    """Plan 4: the routed kernel's weight inputs over the 13-row stack (2-D views, no copy): the decode tables' item_e
    names its rows (`moe_placement.decode_slot_rows`)."""
    EL, H, I2 = w["w_gu13"].shape
    return (w["w_gu13"].reshape(EL, H * I2), w["w_gu_sc13"], w["w_dn13"].reshape(EL, (I2 // 2) * H),
            w["w_dn_sc13"])


def kernel_args(x, aff, w, r4: bool = False):
    """The kernel's inputs for rows x [M, H] bf16 and dense local affinities aff [M, E_L] fp32: the rows,
    `kernel_weights`, and the per-call work items (`row_items`); the default kernel also takes e_first
    (`first_item_expert`, i15 plan 13: item 0's expert, the prologue's gate|up prefetch key), the control does not.
    glm-agentx-uc-c32 plan 11: x may carry more rows than aff (the kernel's rows, `kernel_rows`): the items are aff's
    rows', the extra rows in none."""
    M = aff.shape[0]
    Tb = item_rows(M)
    e_first = None if r4 else first_item_expert(aff, Tb)  # first in program order: it gates the kernel's prologue DMA
    G, GT, affR, item_e, n = row_items(aff, Tb, m_kernel=x.shape[0])
    args = (x.contiguous(),) + kernel_weights(w, r4) + (G, GT, affR, item_e, n)
    return args if r4 else args + (e_first,)


def route_tables(x, w, keep=None, debug: bool = False):
    """i15 plan 21: the decode routing kernel (`moe_route_nki.moe_route_tkg` on the LNC2 grid) on rows x [M, H] bf16
    (0 < M <= ACTIVE_MAX_M) with the rows' validity keep [M, 1] fp32 (None: every row valid): the router (bf16 matmuls,
    fp32 accumulation), sigmoid, + bias, the exact top-8 of its fp32 choice values (lower id on exact ties), the x2.5
    normalization, x keep, this rank's 9 local affinities and the routed kernel's tables -> (G, GT, affR, item_e,
    n_items, e_first), equal to `row_items` / `first_item_expert` of the kernel's own affinities. debug=True: the
    debug kernel, + (aff [M, E_L], choice [M, E], marked [M, E], scores [M, E + E_L]) fp32."""
    M = x.shape[0]
    if not 0 < M <= ACTIVE_MAX_M:
        raise ValueError(f"route_tables needs 0 < M <= {ACTIVE_MAX_M} gathered rows, got {M}")
    if keep is None:
        keep = torch.ones(M, 1, dtype=torch.float32, device=x.device)
    args = (x.contiguous(), w["gate_kpx"], w["oh_kp"], w["bias_r"], keep.contiguous())
    own = owner_on(w)
    if own:  # plan 4: the 12 decode slots and the owner stage (debug: + own [M, 12], moved flags [M, 97])
        args = args + (w["own_hs"], w["own_po"])
    if _ROUTE_OVERRIDE is not None and not debug:
        return _ROUTE_OVERRIDE(*args)
    kern = (_ROUTE_OWN_DEBUG if debug else _ROUTE_OWN) if own else (_ROUTE_DEBUG if debug else _ROUTE)
    if kern is None:
        raise RuntimeError("route_tables needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return kern[KERNEL_PROGS](*args)


ROUTE_MARK = -(2.0 ** 127)  # `moe_route_nki.MARK`: the routing kernel's marker of a selected expert (debug output)


def route_audit(x, w, keep, outs) -> dict:
    """i15 plan 21, CPU checks of one `route_tables(debug=True)` call on rows x [M, H] with the shard w (CPU or device;
    reads slot_ids) and keep [M, 1] (None: all valid): exactly 8 marked experts per row and they are the exact top-8 of
    the kernel's own fp32 choice values with the lower id winning exact ties at the 8th place; the marker replaced
    only those; the local slot score copies equal the scores of the slots' experts bit for bit; aff equals the
    normalization of the kernel's own scores (ulp-level, `aff_rel`), x keep (padded rows exactly 0); the tables equal
    `row_items` / `first_item_expert` of the kernel's aff bit for bit (dtype, shape, values)."""
    outs = [o.detach().cpu() for o in outs]
    G, GT, affR, item_e, n, e_first, aff, ch, mk, sc = outs[:10]
    M, E = ch.shape
    Tb = item_rows(M)
    keep = torch.ones(M, 1) if keep is None else keep.detach().cpu().float().view(M, 1)
    own = len(outs) > 10  # plan 4: the owner stage's form (12 decode slots, + own [M, 12], flags [M, 97])
    sid = (w["dec_slot_ids"] if own else w["slot_ids"]).detach().cpu().long()
    own_m = outs[10][0:1] if own else torch.ones(1, sid.numel())  # the owner mask (identical on every row)
    rows = PL.decode_slot_rows() if own else None
    sel = mk == ROUTE_MARK
    ids = torch.arange(E).view(1, E).expand(M, E)
    inf = torch.tensor(float("inf"))
    c8 = torch.where(sel, ch, inf).min(1, keepdim=True).values  # the smallest selected choice value
    c9 = torch.where(~sel, ch, -inf).max(1, keepdim=True).values  # the largest unselected one
    tie = (c8 == c9).view(-1)
    hi_sel = torch.where(sel & (ch == c8), ids, -1).max(1).values  # highest selected id at the tie value
    lo_uns = torch.where(~sel & (ch == c9), ids, E).min(1).values  # lowest unselected id at the tie value
    rows_ok = (c8 > c9).view(-1) | (tie & (hi_sel < lo_uns))
    s = (sc[:, :E] * sel).sum(1, keepdim=True)
    aref = ((sc[:, :E][:, sid] * sel[:, sid]) / (s + 1e-20) * SCALING) * keep * own_m
    den = aref.abs().max().clamp_min(1e-30)
    res = dict(top8_count=bool((sel.sum(1) == TOP_K).all()), top8_exact=bool(rows_ok.all()),
               ties_at_8th=int(tie.sum()), marked_rest_equal=bool(torch.equal(mk[~sel], ch[~sel])),
               local_scores_bitwise=bool(torch.equal(sc[:, E:], sc[:, sid])),
               aff_rel=float((aff - aref).abs().max() / den),
               padded_zero=bool((aff[keep.view(-1) == 0] == 0).all()),
               sel_consistent=bool(torch.equal(aff != 0, sel[:, sid] & (keep != 0) & (own_m != 0))))
    if own:
        res["own_rows_equal"] = bool((outs[10] == outs[10][0:1]).all() and (outs[11] == outs[11][0:1]).all())
    ref = row_items(aff, Tb, rows) + (first_item_expert(aff, Tb, rows),)
    got = (G, GT, affR, item_e, n, e_first)
    names = ("G", "GT", "affR", "item_e", "n_items", "e_first")
    bad = [nm for nm, a, b in zip(names, got, ref) if not (a.shape == b.shape and a.dtype == b.dtype
                                                             and torch.equal(a, b))]
    res.update(tables_bitwise=not bad, tables_bad=bad, n_items=int(n), e_first=int(e_first))
    res["ok"] = bool(res["top8_count"] and res["top8_exact"] and res["marked_rest_equal"] and res["padded_zero"]
                     and res["sel_consistent"] and res["tables_bitwise"] and res["aff_rel"] <= 1e-5
                     and res.get("own_rows_equal", True))
    return res


def owner_audit(outs, L: int, rank: int, keep=None) -> dict:
    """Plan 4, CPU checks of one owner-stage `route_tables(debug=True)` call of (MoE layer L, EP rank `rank`): the
    device's moved flags (all 3 x 32, replicated on every row) equal the plain-Python rule
    (`moe_placement.owner_reference` on the kernel's own marks and keep) bit for bit, the device's owner mask equals
    `moe_placement.owned_slots` of them, and the rule's ownership is an exact cover of the step's selected (row,
    expert) pairs over the replica's 32 ranks (`moe_placement.exact_cover`)."""
    outs = [o.detach().cpu() for o in outs]
    mk, own_d, mv_d = outs[8], outs[10], outs[11]
    M = mk.shape[0]
    Tb = item_rows(M)
    kp = torch.ones(M) if keep is None else keep.detach().cpu().float().view(M)
    sel = (mk == ROUTE_MARK).to(torch.int64) * (kp != 0).to(torch.int64).view(M, 1)
    moved, load = PL.owner_reference(sel.tolist(), L, Tb)
    flags = torch.tensor([float(f) for g in moved for f in g] + [1.0])
    own_ref = torch.tensor([float(o) for o in PL.owned_slots(moved, L, rank)])
    res = dict(flags_bitwise=bool((mv_d == flags.view(1, -1)).all()), own_bitwise=bool((own_d == own_ref.view(1, -1))
                                                                                      .all()),
               exact_cover=PL.exact_cover(moved, L, sel.tolist()), moves=[int(sum(g)) for g in moved],
               owned=own_ref.int().tolist(), max_load=max(load))
    res["ok"] = res["flags_bitwise"] and res["own_bitwise"] and res["exact_cover"]
    return res


def top8_fp64(x, gate, bias):
    """The fp64 reference routing of rows x [M, H]: (choice [M, E] fp64, ids [M, 8] of its top-8, value descending,
    ties to the lower id: the reference's stable sort)."""
    ch = torch.sigmoid(x.double() @ gate.double().t()) + bias.double().view(1, -1)
    idx = torch.sort(-ch, dim=1, stable=True).indices[:, :TOP_K]
    return ch, idx


def route_vs_reference(x, w_cpu, outs, ids_other=None) -> dict:
    """i15 plan 21: the kernel's selected sets (debug outputs) against the fp64 reference on the same bf16 rows and
    weights: rows whose set differs, delta = max |choice_kernel - choice_fp64|, and every mismatching row's fp64 gap
    between the 8th and 9th choice (a mismatch is a near tie when gap <= 2 delta). ids_other [M, 8]: another
    implementation's ids (the parent's torch router) for the same comparison."""
    ch, mk = outs[7].detach().cpu().double(), outs[8].detach().cpu()
    ch64, idx64 = top8_fp64(x, w_cpu["gate"], w_cpu["bias"])
    M, E = ch64.shape
    ref = torch.zeros(M, E, dtype=torch.bool)
    ref[torch.arange(M).view(M, 1), idx64] = True
    srt = torch.sort(ch64, dim=1, descending=True).values
    gap = (srt[:, TOP_K - 1] - srt[:, TOP_K]).abs()
    delta = float((ch - ch64).abs().max())

    def against(sel):
        mis = (sel != ref).any(1)
        g = gap[mis]
        return dict(mismatch_rows=int(mis.sum()), max_gap=float(g.max()) if len(g) else 0.0,
                    near_ties=bool((g <= 2 * max(delta, 1e-30)).all()))

    res = dict(rows=M, delta=delta, kernel=against(mk == ROUTE_MARK))
    if ids_other is not None:
        so = torch.zeros(M, E, dtype=torch.bool)
        so[torch.arange(M).view(M, 1), ids_other.detach().cpu().long()] = True
        res["other"] = against(so)
    res["ok"] = res["kernel"]["near_ties"]
    return res


def routed_fp8_active_fused(x, w, keep=None, m_kernel: int | None = None, local: str | None = None):
    """i15 plan 21: `routed_fp8_active` with the routing and the work items computed by the routing kernel
    (`route_tables`) instead of the torch glue: the routed-row kernel (unchanged) on its tables. -> fp32 [M, H].
    m_kernel (plan 34): the kernels' row count (`kernel_rows`; None: M, native; PAD_ROWS: plan 11's padded control).
    local (plan 38): the item-local form above 64 rows (`_active_kernel`; None: DECODE_LOCAL, the served one; "": the
    M <= 128 body, the self-test's parent reference)."""
    M = x.shape[0]
    Mk = kernel_rows(M, m_kernel)
    if Mk != M:  # plan 11: zero rows of validity 0 up to the kernels' row count (`kernel_rows`)
        keep = torch.ones(M, 1, dtype=torch.float32, device=x.device) if keep is None else keep
        x, keep = _pad_rows(x, Mk), _pad_rows(keep, Mk)
    tables = route_tables(x, w, keep)
    args = (x.contiguous(),) + (stack_weights(w) if owner_on(w) else kernel_weights(w)) + tuple(tables)
    if _FP8_ACTIVE_OVERRIDE is not None:
        parts = _FP8_ACTIVE_OVERRIDE(*args)
    elif _active_kernel(w, x.shape[0], local) is None:
        raise RuntimeError("routed_fp8_active_fused needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    else:
        parts = _active_kernel(w, x.shape[0], local)[KERNEL_PROGS](*args)
    y = parts.sum(0).t()
    return y if Mk == M else y[:M]


def routed_fp8_active(x, aff, w, m_kernel: int | None = None, local: str | None = None):
    """This rank's routed experts over their routed rows only: the NKI kernel `moe_fp8_nki.moe_fp8_rows_tkg` on the
    LNC2 grid loops over the work items of `row_items` (a runtime trip count): each item is one active local expert and
    up to ITEM_ROWS of its routed rows, gathered exactly on TensorE; the expert's FP8 bytes are streamed once per item
    (no BF16 or fp32 copy of the experts); every assignment is computed (no capacity, no drops), inactive experts are
    never visited. Numerics as round 3: each 128x128 block's fp32 partial product times its fp32 block scale, fp32
    accumulation; silu(min(gate, 10)) * clamp(up, -10, 10) * affinity in fp32, one BF16 rounding before the down
    projection (whose bf16 input is scattered back to the rows exactly); the two programs' fp32 partials summed in
    fp32. -> fp32 [M, H]. M outside (0, ACTIVE_MAX_M] or a missing kernel raise (there is no fallback). Round 7: the
    refined kernel (block-interleaved stationaries, one fused scale-accumulate per PSUM tile; same numerics, same DMA
    forms, same work items). m_kernel (plan 34): the kernel's row count (`kernel_rows`; None: M, native; PAD_ROWS:
    plan 11's padded control). local (plan 38): the item-local form above 64 rows (`_active_kernel`; None: the served
    DECODE_LOCAL; "": the M <= 128 body)."""
    M = x.shape[0]
    if not 0 < M <= ACTIVE_MAX_M:
        raise ValueError(f"routed_fp8_active needs 0 < M <= {ACTIVE_MAX_M} gathered rows, got {M}")
    Mk = kernel_rows(M, m_kernel)
    if Mk != M:  # plan 11: zero rows up to the kernel's row count (`kernel_rows`), in no work item (`kernel_args`)
        x = _pad_rows(x, Mk)
    args = kernel_args(x, aff, w)
    if _FP8_ACTIVE_OVERRIDE is not None:
        parts = _FP8_ACTIVE_OVERRIDE(*args)
    elif _active_kernel(w, x.shape[0], local) is None:
        raise RuntimeError("routed_fp8_active needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    else:
        parts = _active_kernel(w, x.shape[0], local)[KERNEL_PROGS](*args)
    y = parts.sum(0).t()
    return y if Mk == M else y[:M]


def routed_fp8_rows_r4(x, aff, w):
    """Round 4's routed-row kernel (`moe_fp8_r4_nki.moe_fp8_rows_tkg_r4`) on the same work items: the NON-DEFAULT
    control for benches and tests (needs round 4's replicated scale rows in `w`: `round4_scales`). -> fp32 [M, H]."""
    M = x.shape[0]
    if not 0 < M <= ACTIVE_MAX_M:
        raise ValueError(f"routed_fp8_rows_r4 needs 0 < M <= {ACTIVE_MAX_M} gathered rows, got {M}")
    if "w_gu_sr" not in w or "w_dn_sr" not in w:
        raise KeyError("routed_fp8_rows_r4 needs round 4's replicated scale rows: w.update(moe.round4_scales(w))")
    if _FP8_ROWS_R4 is None:
        raise RuntimeError("routed_fp8_rows_r4 needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _FP8_ROWS_R4[KERNEL_PROGS](*kernel_args(x, aff, w, r4=True)).sum(0).t()


def ffn_fp8_active(x_all, w, routed=None, keep=None):
    """The decode FFN partial (0 < M <= ACTIVE_MAX_M): the router on the load-time fp32 gate (`gate_f32`, the values
    of gate.float()), local affinities over the rank's 9 table slots (`local_affinities_dense` on `slot_ids`), the
    routed-row kernel (`routed_fp8_active`, round 7's refined kernel; `routed` overrides it: the control), + the shared
    shard; dense FFN layers: the shard only. -> [M, H] fp32 (round 13: routed fp32 + shared fp32, no final cast; the
    world reduce-scatter sums the fp32 partials). keep [M, 1] fp32: the rows' validity (i15 plan 2, `keep_routing`:
    the engine's empty decode rows get no routed work).
    i15 plan 21 (ROUTE_KERNEL, the default; a shard with the kernel's constants, `route_consts`, and no `routed`
    override): the routing and the work items come from the routing kernel (`routed_fp8_active_fused`), the torch glue
    below is the retained control."""
    if "gate" not in w:
        return shared_partial(x_all, w)
    if routed is None and ROUTE_KERNEL and "gate_kpx" in w and 0 < x_all.shape[0] <= ACTIVE_MAX_M:
        y = routed_fp8_active_fused(x_all, w, keep)  # first in program order: it gates the routed kernel's prologue
        return y + shared_partial(x_all, w)
    sh = shared_partial(x_all, w)
    wts, ids = router(x_all, w, gate=w.get("gate_f32"))
    wts = keep_routing(wts, keep)
    aff = local_affinities_dense(wts, ids, w["slot_ids"])
    return (routed or routed_fp8_active)(x_all, aff, w) + sh


def ffn_fp8_rows_r4(x_all, w, keep=None):
    """`ffn_fp8_active` with round 4's kernel (`routed_fp8_rows_r4`): the non-default control (never dispatched by
    `ffn_auto`)."""
    return ffn_fp8_active(x_all, w, routed=routed_fp8_rows_r4, keep=keep)


# --------------------------------------------------------------------------------------------- partial FFN


def ffn_with(routed_fn):
    """ffn_partial with a given routed-experts impl `routed_fn(x, aff, w)` -> fp32 [M, H]. Returns the fp32 partial
    [M, H] (round 13: routed fp32 + shared fp32, no final cast; dense FFN layers: the fp32 shard)."""

    def ffn(x_all, w, keep=None):
        sh = shared_partial(x_all, w)
        if "gate" not in w:  # dense FFN layer: the shard of the 12288 intermediate is the whole partial
            return sh
        wts, ids = router(x_all, w)
        wts = keep_routing(wts, keep)
        aff, _ = local_affinities(wts, ids, w["slot_ids"])
        return routed_fn(x_all, aff, w) + sh

    return ffn


ffn_dense_local = ffn_with(routed_dense_local)
ffn_cte_hybrid = ffn_with(routed_cte_hybrid)


def prefill_affinities(wts, ids, w):
    """Plan 14: the prefill slot mapping with the copy slot. aff [M, 10] fp32: `local_affinities` over the 10 prefill
    slots (pf_slot_ids), each slot keeping only its part of its expert's rows: row t is kept iff pf_keep[t mod 4096, s]
    (`moe_placement` "prefill copy slot": (t mod 4096) mod P_e == j; the parts of an expert's holders partition the rows,
    so every (row, expert) pair is computed by exactly one rank, chosen by the row's own chunk position). The mask rows
    are a static tile of pf_keep (no device division). The routing weights are the router's own: a row's weight moves
    to another rank, never changes."""
    aff, _ = local_affinities(wts, ids, w["pf_slot_ids"])
    keep = w["pf_keep"]  # [POS_PERIOD, 10]
    M, P = aff.shape[0], keep.shape[0]
    rows = keep.repeat(-(-M // P), 1)[:M] if M != P else keep
    return torch.where(rows != 0, aff, 0.0)


# i15 plan 36: the prefill routing map in one NKI kernel (`moe_prefill_map_nki.prefill_map`): the gathered routing ->
# (aff, tok, trips) of the 10 prefill slots, bit for bit `prefill_tiles(prefill_affinities(...))` (the torch path, the
# control and the CPU reference: MAP_KERNEL = False). Taken at trace time for an M the kernel supports (`map_kernel_ok`).
# On by default after j81 (M 16384 real: composed ffn_fp8_prefill(bf16) 6.2131 -> 6.0683 ms, bitwise).
MAP_KERNEL = True


def map_kernel_ok(M: int, w) -> bool:
    """Static: the map kernel handles M gathered rows on this shard (10 prefill slots, M % 512 == 0, M <= 16384 or
    i15 plan 41's M 32768 (two pieces), the pf_keep period a whole number of partitions' rows)."""
    if _PREFILL is None or "pf_slot_ids" not in w:
        return False
    EL, P, n = w["pf_slot_ids"].shape[0], w["pf_keep"].shape[0], M // KERNEL_PARTS
    return (EL % 2 == 0 and EL // 2 <= 8 and (0 < M <= PREFILL_MAX_M or M == PREFILL_MAX_M_CALL)
            and M % (4 * KERNEL_PARTS) == 0 and (M <= P or P % n == 0))


def prefill_map(wts, ids, w):
    """i15 plan 36: (wts [M, 8] fp32, ids [M, 8] fp32-exact or int32) -> (aff [M*E_L, 1] fp32, tok [NTr, 128] int32,
    trips [3*E_L, 1] int32) over the 10 prefill slots, one NKI launch on the LNC2 grid; bitwise
    `prefill_affinities(wts, ids, w)` (flattened) and `prefill_tiles` of it."""
    return _prefill_kernel("prefill_map")[KERNEL_PROGS](
        wts.contiguous(), ids.to(torch.float32).contiguous(), w["pf_slot_ids"].to(torch.float32), w["pf_keep"])


def prefill_weights(w):
    """The 10 prefill slots' FP8 experts and block scales (plan 14) as the kernel's keys (no copy)."""
    out = {k: w[k + "10"] for k in copy_keys(w, "10")}
    if GU_TILED in w:
        out[GU_TILED] = w[GU_TILED]
    return out


def ffn_fp8_prefill(x_all, w, routing=None, keep=None, bf16=False):
    """The prefill FFN partial (round 15; M <= 16384 gathered rows): the shared shard (`shared_partial`, fp32), the
    router and the slot mapping (`local_affinities` on the rank's table `slot_ids`), then the FP8 prefill kernel
    (`routed_fp8_prefill`), which starts its output from the shared partial: no in-graph BF16 dequant of w_gu / w_dn
    and no in-graph `+ sh`. Dense FFN layers: the shard only. -> [M, H] fp32 (the world reduce-scatter sums it).
    Plan 14: a shard with the prefill copy slot (pf_slot_ids) runs the kernel over its 10 prefill slots with
    `prefill_affinities` (each expert's rows split among its table rank and its copies): every rank of the replica
    runs this same graph, so the parts cover every (row, expert) pair exactly once over the world sum.
    Plan 17: routing = (wts [M, 8] fp32, ids [M, 8] int32 or fp32-exact ids) precomputed by `router` on each row's
    owner rank and gathered with the rows (engine `_ffn`): the same fp32 router of the same row, not recomputed here
    over all M gathered rows on every rank. None: `router(x_all, w)` (the replicated router, as before).
    i15 plan 2: keep [M, 1] fp32, the gathered rows' validity (`keep_routing`: padded rows get no routed work; the
    engine's owner routing applies its own rows' validity before the gather and passes keep None).
    i15 plan 30: bf16 -> the partial is born BF16 ([M, H] bf16): the shared shard without its `.float()` and the
    kernel's bf16 twin (PREFILL_BF16: fp32 PSUM added onto the bf16 row, one rounding per touch); an M whose kernel has
    no twin computes the fp32 partial and casts it once. Dense layers ignore it (fp32)."""
    M = x_all.shape[0]
    if M > PREFILL_MAX_M and "gate" in w and (PREFILL_LARGE_M == "split" or not (MAP_KERNEL and map_kernel_ok(M, w))):
        return _ffn_fp8_prefill_split(x_all, w, routing, keep, bf16)
    if bf16 and "gate" in w and not is_pc(w) and prefill_kernel_name(x_all.shape[0]) not in PREFILL_BF16:
        return ffn_fp8_prefill(x_all, w, routing, keep).to(torch.bfloat16)
    sh = shared_partial(x_all, w, bf16=True) if bf16 and "gate" in w else shared_partial(x_all, w)
    if "gate" not in w:
        return sh
    wts, ids = router(x_all, w) if routing is None else routing
    wts = keep_routing(wts, keep)
    if "pf_slot_ids" in w:  # plan 14: 10 slots (9 table experts + the copy), each expert's rows split by part
        if MAP_KERNEL and map_kernel_ok(x_all.shape[0], w):  # i15 plan 36: the map in one kernel (bitwise)
            aff, tok, trips = prefill_map(wts, ids, w)
            return routed_fp8_prefill(x_all, aff, prefill_weights(w), sh, mapped=(tok, trips))
        return routed_fp8_prefill(x_all, prefill_affinities(wts, ids, w), prefill_weights(w), sh)
    aff, _ = local_affinities(wts, ids, w["slot_ids"])
    return routed_fp8_prefill(x_all, aff, w, sh)


def _ffn_fp8_prefill_split(x_all, w, routing, keep, bf16):
    """i15 plan 41 stage 1a (PREFILL_LARGE_M "split", or an M the map kernel does not take): `ffn_fp8_prefill` on
    row-disjoint pieces of PREFILL_MAX_M rows (each its own shared GEMM, map and kernel call: the M 16384 graphs), the
    partials concatenated. The pf_keep tile repeats every POS_PERIOD rows and PREFILL_MAX_M is a multiple of it, so each
    piece keeps exactly its rows' parts (`prefill_affinities`)."""
    M, step = x_all.shape[0], PREFILL_MAX_M
    if M % step:
        raise ValueError(f"split prefill FFN needs M % {step} == 0, got {M}")
    if "pf_keep" in w and step % w["pf_keep"].shape[0]:
        raise ValueError(f"PREFILL_MAX_M {step} is not a multiple of the pf_keep period {w['pf_keep'].shape[0]}")
    wts, ids = router(x_all, w) if routing is None else routing
    outs = []
    for b in range(0, M, step):
        r = (wts[b:b + step], ids[b:b + step])
        k = None if keep is None else keep[b:b + step]
        outs.append(ffn_fp8_prefill(x_all[b:b + step], w, routing=r, keep=k, bf16=bf16))
    return torch.cat(outs, 0)


# Largest M (gathered rows) for which dense_local is the prefill choice, per local expert count E_L (device time,
# logs/bench/moe.jsonl, layer 3 real routing; moe.md "Recommendation"). Other E_L: M * E_L <= 4608.
AUTO_DENSE_MAX_M = {9: 1024, 18: 256}


def ffn_auto(x_all, w, keep=None):
    """Static choice per shape: decode-sized calls (0 < M <= ACTIVE_MAX_M gathered rows) run the FP8 active-expert
    kernel (fp8_active); dense_local up to AUTO_DENSE_MAX_M[E_L] rows (EP32: M <= 1024, EP16: M <= 256); above, the
    FP8 prefill kernel (fp8_prefill, round 15; it replaces cte_hybrid, whose ~4.3 ms floor was the per-call
    FP8->BF16 dequant of all local experts). Dense FFN layers have no routed part.
    Plan 19: a shard_ffn shard (gate|up tiles) raises in the dense_local band (`routed_dense_local`); the service's
    engine never calls it there: its FFN rows are dp x bucket = 32 / 64 (decode buckets 8 / 16) and 16384 (the prefill
    chunk 4096), `tests/test_plan19_gu_tiles.py`. keep: the rows' validity (i15 plan 2, `keep_routing`)."""
    if "gate" not in w:
        return ffn_dense_local(x_all, w)
    M, EL = x_all.shape[0], w["w_gu"].shape[0]
    if keep is not None:  # i15 plan 2: the same dispatch with the rows' validity (None: exactly the parent's calls)
        return (ffn_fp8_active if 0 < M <= ACTIVE_MAX_M else ffn_dense_local if
                M <= AUTO_DENSE_MAX_M.get(EL, 4608 // EL) else ffn_fp8_prefill)(x_all, w, keep=keep)
    if 0 < M <= ACTIVE_MAX_M:
        return ffn_fp8_active(x_all, w)
    if M <= AUTO_DENSE_MAX_M.get(EL, 4608 // EL):
        return ffn_dense_local(x_all, w)
    return ffn_fp8_prefill(x_all, w)


IMPLS = {  # op -> impl -> callable (same convention as the other op modules; the engine indexes it this way)
    "ffn_partial": {
        "dense_local": ffn_dense_local,  # every local expert over all M rows, routing weight as mask
        "cte_hybrid": ffn_cte_hybrid,  # nkilib moe_cte over active 256-row blocks: the non-default control
        "fp8_prefill": ffn_fp8_prefill,  # NKI kernel: active experts' FP8 streamed once, 128-row tiles (M <= 16384)
        "fp8_active": ffn_fp8_active,  # NKI kernel: active local experts only, FP8 tiles streamed once (M <= 64)
        "fp8_rows_r4": ffn_fp8_rows_r4,  # round 4's kernel: non-default control (needs `round4_scales`)
        "auto": ffn_auto,  # fp8_active for 0 < M <= 64, dense_local for M <= AUTO_DENSE_MAX_M[E_L], else fp8_prefill
    },
    "router": {"fp32": router},
}

ffn_partial = ffn_auto


# glm-agentx-uc-c64 plan 7: the exception to "ipz serves M <= 8192" (issue 17; ops/moe.md), C64's prefill pool, whose steps
# mostly have 3-4 busy DP groups (above the ~12-tile break-even): 4096 < M <= 8192 runs ipr, whose bf16 twin iprbh starts
# from the shared partial born bf16 (no fp32 partial, no cast after the kernel). At the module's end on purpose: the line
# numbers above are part of every profile's compile-cache keys.
PREFILL_BY_M_DEFAULT = PREFILL_BY_M
PREFILL_BY_M_M8192_BF16 = ((4096, "fp8_prefill_ipz"), (8192, "fp8_prefill_ipr")) + PREFILL_BY_M_DEFAULT[1:]


def set_prefill_m8192_bf16(on: bool) -> None:
    """Serve the prefill MoE at 4096 < M <= 8192 gathered rows with ipr / iprbh (PREFILL_BY_M_M8192_BF16), or (off) the
    default table."""
    global PREFILL_BY_M
    PREFILL_BY_M = PREFILL_BY_M_M8192_BF16 if on else PREFILL_BY_M_DEFAULT


def set_profile_forms(ecfg) -> None:
    """The profile's kernel choices of this module, from the engine config: the Engine calls it on every rank before any
    region is traced. EngineConfig.moe_local -> DECODE_LOCAL, moe_prefill_m8192_bf16 -> PREFILL_BY_M."""
    set_decode_local(getattr(ecfg, "moe_local", "") or "")
    set_prefill_m8192_bf16(bool(getattr(ecfg, "moe_prefill_m8192_bf16", False)))
