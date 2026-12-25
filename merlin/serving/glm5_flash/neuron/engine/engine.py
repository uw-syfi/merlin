"""SPMD seed engine for GLM-5.3-Flash on Trainium2 (one process per logical core; see ../DESIGN.md).

Every rank of a replica constructs one `Engine` and calls the same steps in the same order (the scheduler is
replicated). Rows of a step are grouped by attention-DP group: group g owns ranks [g*tp, (g+1)*tp). The residual
streams are sequence-parallel inside the group: rank t of a group holds rows [t*R/tp, (t+1)*R/tp) of the group's R
rows. One compiled region per layer:

  attention: hc_pre(own rows) -> norm -> all_gather(tp) -> KDA / DSA (TP over heads) -> reduce_scatter(tp) -> hc_post
  FFN:       hc_pre -> norm -> all_gather(world) -> experts / dense shard (EP over the world) -> reduce_scatter(world)
             -> hc_post

plus an embed region (vocab-parallel embedding, reduce_scatter(tp)) and two head regions (final mix + norm +
vocab-parallel lm_head + local argmax; then all_gather + combine + all_gather(world) of the ids, kept separate as in
the Qwen engine, where a combined head region intermittently picked the runner-up token).

Round 13: every cross-rank partial is fp32, produced at the source by the ops (MoE / shared expert / dense FFN partials
of `moe.ffn_partial`, the KDA and DSA o_proj partials): both reduce_scatters sum fp32 and `hc_post` takes the fp32 sum
(one bf16 rounding at its output). The embed region's reduce_scatter stays bf16 (one nonzero shard per token: exact).
The region bodies are unchanged; a step's handle keeps a reference to its last layer's streams (`StepHandle.streams`).

Round 17: the block norms are folded into the mHC kernels and the attention block's hc_post into the FFN block's
hc_pre (ops/mhc.py "block-boundary API"); every layer region body (KDA decode / prefill, DSA, FFN) is now

  hc_pre_norm -> all_gather(tp) -> attention -> reduce_scatter(tp) -> hc_post_pre_norm -> all_gather(world) -> FFN
  -> reduce_scatter(world) -> hc_post

At decode sizes (<= 16 rows per rank) hc_pre_norm and hc_post_pre_norm are single NKI kernels (no torch rms_norm, the
attention block's new streams never round-trip HBM between its hc_post and the FFN's hc_pre); at prefill sizes they are
exactly the torch sequence of before (hc_pre, rms_norm, hc_post), so prefill is unchanged. The KDA decode block is one
fused NKI kernel (ops/kda.py, round 17); the pool writes stay index_put.

Plan 27: at prefill the FFN block's mHC ends run in the attention regions and the FFN region is AG(world) -> partial
-> RS(world) only (PREFILL_MHC_IN_ATTN below); the same ops in the same order.

Plan 7: at decode the layers run as multi-layer block regions (DECODE_BLOCKS below, ./decode_blocks.py): K K K, then
D K K K per DSA layer, the trailing D K; each layer's body unchanged and in the same order (15 launches per step, was 48).
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass

import torch

from .. import runtime as rt
from ..ops import common as C
from ..ops import mhc
from .config import EngineConfig

_GROUPS: dict = {}

# Plan 3 (prefill composition): at prefill sizes every layer runs as TWO regions, its attention block (`_attn_kda_prefill`
# / `_attn_dsa`, ending at the TP reduce-scatter) and its FFN block (`_ffn`, from the attention block's fp32 sum y and
# mHC coefficients to the layer's new streams). The region bodies are unchanged; only the region boundary moves. One
# device profile of a prefill_4096x8192 forward (rank 0, the engine's own inputs, scripts/prefill_attr_probe.py) timed
# the one-region KDA+MoE layer 4.1 ms (layers 4 and 22) slower than its attention region plus its FFN region run back
# to back; the boundary costs one 8 MB fp32 y round trip through HBM and one launch. Decode keeps one region per layer.
# PREFILL_SPLIT = False restores the one-region prefill layer (the parent revision's regions; probes / tests only).
PREFILL_SPLIT = True

# Plan 17 (prefill routing on the owner rank): in the prefill FFN region (`r_ffn`, prefill split only) each rank runs
# the fp32 router (`moe.router`, unchanged) on its own hn rows (512 at prefill_4096) before the world all-gather and
# gathers the routing (wts fp32 | ids as exact fp32, [rows, 16]) with a second all-gather in the same region;
# `moe.ffn_fp8_prefill` takes the gathered routing instead of recomputing the router over all 16384 gathered rows on
# every one of the 32 ranks. A row's routing is the same fp32 sigmoid top-8 of that row alone (isolation holds).
# Decode and the one-region layers keep the replicated router. False restores it in prefill (probes / tests only).
PREFILL_OWNER_ROUTING = True

# Plan 27 (prefill mHC out of the MoE FFN region): with the prefill split, the FFN block's mHC ends (hc_post_pre_norm at
# its start, hc_post_cf at its end) move into the neighbouring attention regions, so the FFN region is AG(world) ->
# (owner routing) -> FFN partial -> RS(world) only (`r_ffn_core`, input hn bf16, output the fp32 world sum y):
#   attention region L: [hc_post_cf(y[L-1], s[L-1], cf2[L-1])] -> hc_pre_norm -> AG(tp) -> KDA / DSA -> RS(tp)
#                       -> hc_post_pre_norm -> (s2, hn, cf2)          (`r_attn_*_mhc`; layer 0 has no leading hc_post)
#   FFN region L:       AG(world, hn) -> partial -> RS(world) -> y fp32
#   trailing region:    hc_post_cf(y[last], s2[last], cf2[last]) -> the last layer's streams (`r_hc_post`)
# The same torch ops in the same order as `r_attn_*` + `r_ffn`; y stays fp32 across the region boundary. False
# restores plan 3's regions (the parent revision's prefill graphs; probes / tests only). Decode is unchanged.
PREFILL_MHC_IN_ATTN = True

# i15 plan 2 (padded rows leave the MoE): every FFN region gets the validity of the rows its router sees, and a padded
# row's routing weights become 0 (`moe.keep_routing`), so no routed expert computes it (the FP8 prefill kernel's
# 128-row tiles and the decode kernel's 16-row items hold only rows with nonzero affinity). Padded rows are the tail of
# a prefill chunk beyond its n_valid (token 0), an idle group's whole chunk, and a decode bucket's empty rows (token 0,
# slot 0, n_valid 0); their outputs are discarded and never reach a valid row (KDA: identity recurrence; DSA: writes go
# to scratch slot 0), but unmasked they all route alike: device probe j5 (service-like tail chunks, random-token
# prompts) put every padded row of a step on one expert per layer (~22-29 experts in all), and the slowest EP rank's
# prefill MoE took 56-94 ms longer per tail step (composed 4096x8192 tail step 53-98 ms longer); decode 2.1 ms per
# 16-row step with 10 valid rows. Valid rows are unchanged bit for bit (x 1.0).
#   prefill (split + owner routing): keep_own [T / tp, 1] fp32, this rank's own rows of its group's chunk, applied to
#     the owner router's weights before the routing gather; other prefill paths: keep_all [dp * T, 1] (gathered order)
#   decode: keep_all [dp * B, 1] fp32 in gathered order (group-major: row g * B + j), built on the host from the batch
#     (every rank knows every group's rows: no collective)
# False passes no validity (the parent revision's graphs; probes / tests only).
PAD_ROWS_MASKED = True

# i15 plan 30 (prefill MoE partial in BF16; operator steer 2026-11-22: BF16 activations allowed on the prefill MoE world
# dispatch / combine): the owner-routed prefill MoE layers' FFN partial is born BF16 (`_ffn_core` part "bf16", passed
# by the prefill step for every MoE layer: `moe.ffn_fp8_prefill(bf16=True)`, the shared shard's GEMM output and the FP8
# prefill kernel's in-place read-modify-write in bf16, `moe_fp8_prefill_iprb`), BF16 world RS, y upcast after the RS.
# Decode, the dense FFN layers and every TP collective stay fp32 (part "fp32", the parent revision's graphs).
# Plan 30 step 1, service-path prefill steps on one replica (j69 / j73, rank-0 medians of 12 steps): c0 / tail step
# 754.0 / 740.5 ms (A, fp32) -> 720.2 / 706.1 (B, bf16: -33.8 / -34.5) vs 780.3 / 766.5 (B', the bf16 partial upcast
# to fp32 for an fp32 RS, +26: its exact upcast pass of the [16384, 4096] partial lands on the critical rank); C2 (fp32
# partial cast to bf16 + bf16 RS) -1.8 ms: the world RS is not exposed, B's gain is the bf16 producers (MoE FFN region
# 9.94 -> 9.14 ms per layer). Numerics vs A: layer-local rel <= 5.77e-3 (B; B' 2.0e-3), 10 of 10 high-margin greedy ids
# equal (13 of 16 overall: the 3 flips at A margins 0.31-0.45), repeats (ids + valid rows) and group isolation bitwise.
# The startup self-test runs the bf16 kernel at M 16384 (selftest MOE_PREFILL_BF16_CASE). (The B' / C1 / C2 probe arms
# of the former PREFILL_PART switch were removed.)

# Plan 7 (decode multi-layer regions, ./decode_blocks.py): at decode the layers run as one region per layer-pattern
# period instead of one per layer: the leading KDA(dense) layers, then one block per DSA layer and the KDA layers after
# it (D K K K; the trailing D K), each layer's body unchanged and in the same order. False restores one region per
# decode layer (the parent revision's decode regions). Prefill is unchanged.
DECODE_BLOCKS = True

# Plan 5 (glm-gpu-01; decode blocks only): each layer's FFN hc_post is folded into the next layer's attention
# hc_pre_norm: the FFN block ends at its fp32 world sum y (with its streams s and coefficients cf2), and the next
# layer's attention entry runs the fused hc_post + hc_pre_norm on (y, s, cf2) with its own w["hc"]["attn"] /
# w["hc"]["in_norm"] (at decode sizes the round-19 kernel hc_post_pre_norm20_tkg, the one the attention -> FFN seam
# already uses: the same post-mix FMAs, then the same hc_pre + norm on the new streams in SBUF) instead of hc_post20
# then hc_pre_norm20 (44 fewer small mHC launches per step at 45 layers). Across a block seam the block returns (y, s,
# cf2) and the next block's first layer runs the fused entry; the last block ends with the last layer's hc_post
# (`mhc.hc_post_cf`) before the head. The same values bit for bit (the startup determinism self-test compares the block
# regions with the per-layer ones). False restores plan 7's blocks (streams across seams). Prefill is unchanged.
DECODE_FOLD_POST = True

# Queue throttle: NRT caps queued executions at 63 per core, so a step waits on the output of the launch _LAG back
# (never the newest one: that would drain the device queue mid-step).
_LAG = 12
# gpu-mtp plan 4 stage 3d: a prefill step keeps at most PREFILL_LAG launches queued. Every queued launch holds its
# outputs (allocated at launch: an 8192-row attention region's streams + hn are ~40 MiB per rank, an FFN region's y
# 16 MiB), and j18's warm-up prefill ran out of HBM with ~0.66 GiB of such transients live; a prefill region runs
# ~13 ms on average, far longer than its launch, so 4 queued keep the device fed.
PREFILL_LAG = 4
# AgentX stage 1: arena pages per page-copy launch (= service.prefix_cache.COPY_PAGES): 4 x 2048 latent rows (8 MiB)
# per DSA layer, a bounded transient
COPY_PAGES = 4
# glm-agentx-uc-c32 plan 2: the host tier's ops (service/prefix_cache.py "Host tier"), run by the op's group's ranks only
HOST_KINDS = ("spill", "spill_snap", "fill", "fill_snap", "hdrop")


def cp_pages(cp: int, tp_rank: int, src, dst) -> tuple[list[int], list[int]]:
    """AgentX stage 3a: a page copy's logical pages -> TP rank tp_rank's physical page pairs (logical page p lives on
    rank p % cp at physical page p // cp; the src and dst pages of a pair always share the rank: extents are
    stripe-aligned). cp 1: unchanged."""
    if cp == 1:
        return list(src), list(dst)
    out_s, out_d = [], []
    for s_, d_ in zip(src, dst):
        assert s_ % cp == d_ % cp, ("a page copy across ranks", s_, d_, cp)
        if s_ % cp == tp_rank:
            out_s.append(s_ // cp)
            out_d.append(d_ // cp)
    return out_s, out_d


class _Pend(deque):
    """A throttle deque with its own lag (`Engine._throttle`)."""

    lag = _LAG


def _tree_bytes(x) -> int:
    """Bytes of every tensor in a (nested) dict / list / tuple / Fp8W tree (tensor metadata only, no device access)."""
    if isinstance(x, torch.Tensor):  # a view (plan 14: the decode slots of the prefill stacks) holds no own bytes
        return 0 if x._base is not None else x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_tree_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):  # Fp8W is a NamedTuple: both fields count
        return sum(_tree_bytes(v) for v in x)
    return 0


def make_groups(world: int, tp: int, rank: int):
    """World + contiguous TP groups. Every rank creates every cell and registers the partition with the lite
    runtime's mesh registry (as vllm-neuron's NeuronGroupCoordinator; method from the Qwen engine)."""
    import torch.distributed as dist

    W = dist.get_world_size()
    if W > world:  # the latency layout: this engine is one `world`-rank prefill half of the launch
        return _make_sub_groups(world, tp, dist.get_rank(), W)
    if tp == world:
        return dist.group.WORLD, dist.group.WORLD
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    mesh = [list(range(g * tp, (g + 1) * tp)) for g in range(world // tp)]
    mine = None
    for cell in mesh:
        pg = dist.new_group(cell, backend="gloo")
        if rank in cell:
            register_mesh(pg.group_name, mesh)
            mine = pg
    return mine, dist.group.WORLD


def _launch_world(world: int) -> int:
    """glm-agentx-uc-c32 plan 40 step 2: the collective world of this launch (`make_groups`' W: the engine's `world`
    ranks, or the latency layout's whole launch), whose contiguous TP cells an in-kernel collective's replica groups
    partition (`dsa.set_cp_fuse` level 3); `world` before torch.distributed is up (CPU tests)."""
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else world


def _make_sub_groups(world: int, tp: int, grank: int, W: int):
    """The launch's W ranks hold W / world engines of `world` contiguous ranks each (the latency layout's prefill
    halves): every rank creates every half's group and every TP cell (in the same order) and registers both
    partitions -> (my TP cell, my half's group)."""
    import torch.distributed as dist
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    halves = [list(range(r * world, (r + 1) * world)) for r in range(W // world)]
    cells = [list(range(c * tp, (c + 1) * tp)) for c in range(W // tp)]
    mine_half = mine_tp = None
    for cell in halves:
        pg = dist.new_group(cell, backend="gloo")
        if grank in cell:
            register_mesh(pg.group_name, halves)
            mine_half = pg
    for cell in cells:
        pg = dist.new_group(cell, backend="gloo")
        if grank in cell:
            register_mesh(pg.group_name, cells)
            mine_tp = pg
    return mine_tp, mine_half


def _ag(x, scope):
    import torch.distributed._functional_collectives as fc

    return fc.all_gather_tensor(x.contiguous(), 0, _GROUPS[scope])


def _rs(x, scope):
    import torch.distributed._functional_collectives as fc

    return fc.reduce_scatter_tensor(x.contiguous(), "sum", 0, _GROUPS[scope])


# ------------------------------------------------------------------------------------------- region bodies
#
# Round 17: an attention body returns (its fp32 reduce-scatter sum y [rows, 4096], its mHC coefficients cf); `_ffn`
# applies the attention block's hc_post fused with its own hc_pre + norm (`mhc.hc_post_pre_norm`), runs the FFN and
# returns the layer's new streams (`mhc.hc_post_cf`).


def _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    from ..ops import kda

    hn, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    h = _ag(hn, "tp")
    keep = (start > 0).to(torch.float32)  # a request's first chunk starts from zero state
    conv = conv_pool[slot][0] * keep.to(conv_pool.dtype)  # slot: int32 [1] (a 0-d index forces .item())
    ssm = ssm_pool[slot][0] * keep
    part, conv2, ssm2 = kda.kda_prefill(h, w["attn"], conv, ssm, n_valid)
    conv_pool[slot] = conv2.unsqueeze(0)
    ssm_pool[slot] = ssm2.unsqueeze(0)
    return _rs(part, "tp"), cf


def _pad_rows(part, B: int):
    """uc-c1 plan 4 (solo-block row elision): a site's fp32 partial over its first drows rows, zero-padded to the B rows
    the TP reduce-scatter takes (the elided rows' attention partial is 0: their outputs feed nothing the service reads)."""
    d = part.shape[0]
    if d == B:
        return part
    return torch.cat([part, torch.zeros((B - d,) + tuple(part.shape[1:]), dtype=part.dtype, device=part.device)], 0)


KDA_SLOTS_CHECKED = os.environ.get("GLM_KDA_SLOTS_PRECLAMPED", "0") == "1"  # issue 18 (opt-in until the
#                         full-machine gate): the engine's decode KDA slots are int32 in [0, kda_slots) by construction
#                         (host check `check_kda_slots` per step; the verify's device kin / kout are gathers of the
#                         checked kall or 0), so the KDA layers pass them unclamped (`kda.decode_slots(clamped=True)`).
#                         Off (default): every layer clamps, as before. A one-layer region saves the clamp (~4.7 us at
#                         B 8); in multi-layer block regions XLA may already overlap it (issue 18 comment: a 4-layer
#                         region was 16 us slower at B 8, 38 us faster at B 32), hence opt-in


def check_kda_slots(values, n_slots: int):
    """Issue 18: host check (once per step) that every KDA slot the step's decode / verify kernels get is in
    [0, n_slots): the precondition of `KDA_SLOTS_CHECKED` (the kernels' DMA bounds check is oob_mode error)."""
    bad = [v for v in values if not 0 <= int(v) < n_slots]
    if bad:
        raise ValueError(f"KDA slots out of range [0, {n_slots}): {bad[:8]}")


def _attn_kda_decode(streams, w, conv_pool, ssm_pool, slots, mix, eps, hc=None, kslots=None, drows=None):
    """hc (plan 5, DECODE_FOLD_POST): this block's (hn, cf), computed by the caller with the previous layer's FFN
    hc_post folded in (`mhc.hc_post_pre_norm`); None: from the streams here.
    kslots (gpu-mtp plan 4, the MTP k = 1 verify): (kin, kout) int32 [rows]: rows 2 i, 2 i + 1 are one request's two
    verify positions, read from KDA slot kin[2 i] (== kin[2 i + 1]) and chained in the pair kernel; row b's post-row
    state goes to kout[b] (`kda.kda_decode_in_place_pair`, same consumed-pools contract).
    drows (uc-c1 plan 4, static; None: every row): the kernel runs on the group's first drows rows only (the solo
    verify's live block); the other rows' partial is 0 and their KDA slots are not touched."""
    from ..ops import kda

    hn, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix) if hc is None else hc
    h = _ag(hn, "tp")
    B = h.shape[0]
    if drows is not None and drows < B:
        h = h[:drows]
        slots = slots[:drows]
        if kslots is not None:
            kslots = (kslots[0][:drows], kslots[1][:drows]) + tuple(kslots[2:])
    # round 17: one fused kernel from h to the fp32 o_proj partial (it reads each row's conv / ssm slot itself)
    if kslots is not None:  # c8-mtp plan 1: kslots[2] (if given) = the chain length k + 1 (2: the pair kernel)
        n = kslots[2] if len(kslots) > 2 else 2
        part = kda.kda_decode_in_place_chain(h, w["attn"], conv_pool, ssm_pool, kslots[0], kslots[1], n,
                                             slots_clamped=KDA_SLOTS_CHECKED)
    elif kda.DECODE_IN_PLACE:
        # plan 20: the kernel also stores the new conv / ssm state into the pools at the slots, IN PLACE and hidden
        # from torch. CONTRACT: nothing below this call in this region reads conv_pool / ssm_pool
        # (kda.kda_decode_in_place; tests/test_kda_decode_in_place.py checks it)
        part = kda.kda_decode_in_place(h, w["attn"], conv_pool, ssm_pool, slots, slots_clamped=KDA_SLOTS_CHECKED)
    else:
        part, conv2, ssm2 = kda.kda_decode(h, w["attn"], conv_pool, ssm_pool, slots)
        conv_pool[slots] = conv2
        ssm_pool[slots] = ssm2
    return _rs(_pad_rows(part, B), "tp"), cf


def _tp_gather(t):
    """Plan 17: the DSA prefill front's pool-mask all-gather over the TP group (rank order along dim 0)."""
    return _ag(t, "tp")


def _tp_rs(t):
    """AgentX stage 3a: the TP reduce-scatter (sum, dim 0) of the CP decode combine."""
    return _rs(t, "tp")


def _cp_coll():
    """AgentX stage 3a: `dsa.arena_forward`'s coll (TP all-gather, reduce-scatter) when the arena is CP-striped, else
    None (the replicated arena)."""
    from ..ops import dsa

    return (_tp_gather, _tp_rs) if dsa.ARENA_CP > 1 else None


def _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows=None, hc=None,
              base=None, nrow: int = 1, drows=None, end=None):
    """hc: as `_attn_kda_decode` (plan 5, decode only). end: `dsa.valid_end_pos` (an arena prefill).
    base (AgentX stage 0, EngineConfig.arena_tokens): int32 [B] arena offsets of the rows' requests: the caches are the
    layer's token arena (lat, ik / ig = the slots' ik / ig rings, pk) and the op is `dsa.arena_forward` (nrow: decode
    rows per request, the verify block); None: the per-slot caches and `dsa.dsa_forward`.
    drows (uc-c1 plan 4, static, decode on the arena only (`_ar`); None: every row): the op runs on the group's first
    drows rows (the solo verify's live block: drows / nrow requests); the other rows' partial is 0, they write
    nothing."""
    from ..ops import dsa

    hn, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix) if hc is None else hc
    h = _ag(hn, "tp")
    if drows is not None and drows < B:
        assert T == 1 and base is not None and own_rows is None and drows % nrow == 0, (T, drows, nrow)
        h = h[:drows]
        slots, start, n_valid, base = slots[:drows], start[:drows], n_valid[:drows], base[:drows]
        part = dsa.arena_forward(h.view(drows, T, -1), w["attn"], lat, pk, ik, ig, slots, base, start, n_valid, Cb,
                                 n=nrow, coll=_cp_coll())
        return _rs(_pad_rows(part.reshape(drows, -1), B), "tp"), cf
    # plan 17: at prefill (own_rows given) each TP rank runs the indexer front on its own rows; the mask is gathered
    if base is not None:
        part = dsa.arena_forward(h.view(B, T, -1), w["attn"], lat, pk, ik, ig, slots, base, start, n_valid, Cb,
                                 n=nrow, own_rows=own_rows, mask_gather=None if own_rows is None else _tp_gather,
                                 coll=_cp_coll(), **({} if end is None else {"end": end}))
    else:
        part = dsa.dsa_forward(h.view(B, T, -1), w["attn"], lat, ik, ig, slots, start, n_valid, Cb, pk=pk,
                               own_rows=own_rows, mask_gather=None if own_rows is None else _tp_gather)
    return _rs(part.reshape(B * T, -1), "tp"), cf


def _ar(base, nrow: int = 1, drows=None, end=None) -> dict:
    """AgentX stage 0: `_attn_dsa`'s arena keywords, only with an arena (the per-slot call keeps its signature);
    uc-c1 plan 4: drows when given, and (glm-8k1k-c1 plan 2) only with an arena. On the per-slot caches the solo
    verify elides its KDA sites only: `dsa.dsa_forward`'s decode kernel (K1) rounds a row's softmax denominators by the
    row's index in its program, which a drows-row call changes for half the live rows (dsa.md "Row-position-independent
    decode attention"), so the DSA sites keep every row and the live rows stay bitwise the full form's."""
    if base is None:
        return {}
    out = {"base": base, "nrow": nrow, **({} if end is None else {"end": end})}
    if drows is not None:
        out["drows"] = drows
    return out


def _owner_routed(impl, M: int, w) -> bool:
    """Plan 17: True when the FFN partial of M gathered rows is the FP8 prefill path (`moe.ffn_fp8_prefill`: impl
    fp8_prefill, or auto above the decode and dense_local sizes, as `moe.ffn_auto` dispatches) of a MoE layer."""
    from ..ops import moe

    if "gate" not in w:
        return False
    if impl == "fp8_prefill":
        return True
    EL = w["w_gu"].shape[0]
    return impl == "auto" and M > moe.ACTIVE_MAX_M and M > moe.AUTO_DENSE_MAX_M.get(EL, 4608 // EL)


def _ffn(streams, y, cf, w, mix, eps, impl, own_route=False, keep_own=None, keep_all=None):
    """The attention block's residual update (its fp32 sum y, coefficients cf) fused with the FFN block's hc_pre +
    post_attention norm, the FFN, and the FFN block's hc_post: the layer's new streams.
    own_route (plan 17, prefill FFN region): the router runs on this rank's own rows and the routing is gathered with
    them (PREFILL_OWNER_ROUTING). keep_own / keep_all: the rows' validity (i15 plan 2, `_ffn_core`)."""
    s, hn, cf2 = mhc.hc_post_pre_norm(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], eps, mix_dtype=mix)
    return mhc.hc_post_cf(_ffn_core(hn, w, impl, own_route, keep_own, keep_all), s, cf2)


def _ffn_core(hn, w, impl, own_route=False, keep_own=None, keep_all=None, part="fp32"):
    """The FFN block without its mHC ends: AG(world) of this rank's normed rows hn -> FFN partial (plan 17's owner
    routing when own_route) -> RS(world): the fp32 world sum y of this rank's rows.
    i15 plan 2 (PAD_ROWS_MASKED): keep_own [rows of hn, 1] / keep_all [gathered rows, 1] fp32, 1 = a real token,
    0 = a padded row (None: every row valid); a padded row's routing weights become 0 (`moe.keep_routing`) and no
    routed expert computes it. Owner routing applies keep_own before the routing gather; the replicated router takes
    keep_all (gathered from keep_own here when only that is given: not a production combination).
    part: the owner-routed MoE partial's dtype, "fp32" or "bf16" (the prefill MoE layers, i15 plan 30); y is fp32 in
    both."""
    from ..ops import moe

    assert part in ("fp32", "bf16"), part

    rows = _ag(hn, "world")
    if own_route and _owner_routed(impl, rows.shape[0], w["ffn"]):
        wts, ids = moe.router(hn, w["ffn"])  # [n, 8] fp32 / int32 of this rank's own rows (the same fp32 router)
        wts = moe.keep_routing(wts, keep_own)
        r = _ag(torch.cat([wts, ids.to(torch.float32)], 1), "world")  # ids < 288: exact in fp32
        kw = {} if keep_all is None else {"keep": keep_all}  # owner routing: keep_own is already in the weights
        if part == "bf16":
            kw["bf16"] = True  # i15 plan 30: the partial born bf16
        part = moe.ffn_fp8_prefill(rows, w["ffn"], routing=(r[:, : moe.TOP_K], r[:, moe.TOP_K :]), **kw)
    else:
        if keep_all is None and keep_own is not None and "gate" in w["ffn"]:
            keep_all = _ag(keep_own, "world")
        fn = moe.IMPLS["ffn_partial"][impl] if impl != "auto" else moe.ffn_auto
        part = fn(rows, w["ffn"]) if keep_all is None else fn(rows, w["ffn"], keep=keep_all)
    if part.dtype == torch.bfloat16:  # i15 plan 30: the bf16 world sum, upcast exactly for hc_post_cf
        return _rs(part, "world").float()
    return _rs(part, "world")


def r_attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    """Prefill split (plan 3): the KDA attention block alone -> (y fp32 [rows, 4096], cf = (post, comb))."""
    return _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)


def r_attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows=None,
               base=None, end=None):  # prefill split (plan 3): the DSA attention block alone -> (y, cf)
    return _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows, **_ar(base, end=end))


def r_ffn(streams, y, cf, w, mix, eps, impl, own_route=False, keep_own=None):
    """Prefill split (plan 3): the FFN block (the attention block's hc_post fused with the FFN's hc_pre + norm, the FFN
    over the world, its hc_post) -> the layer's new streams. own_route: plan 17's owner-rank routing. keep_own: this
    rank's rows' validity (i15 plan 2)."""
    return _ffn(streams, y, cf, w, mix, eps, impl, own_route, keep_own)


def _ffn_pre(streams, y, cf, w, mix, eps):
    """The FFN block's leading mHC (the attention block's hc_post fused with the FFN's hc_pre + norm) -> (s2, hn, cf2)."""
    return mhc.hc_post_pre_norm(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], eps, mix_dtype=mix)


def r_attn_kda_prefill_mhc(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    """Plan 27, first layer: the KDA attention block + the FFN block's leading mHC -> (s2, hn, cf2)."""
    y, cf = _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_attn_kda_prefill_mhc2(y_prev, s_prev, cf_prev, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    """Plan 27: the previous layer's FFN hc_post, then `r_attn_kda_prefill_mhc` on its streams -> (s2, hn, cf2)."""
    streams = mhc.hc_post_cf(y_prev, s_prev, cf_prev)
    y, cf = _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_attn_dsa_mhc2(y_prev, s_prev, cf_prev, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps,
                    own_rows=None, base=None, end=None):
    """Plan 27: the previous layer's FFN hc_post, the DSA attention block, the FFN's leading mHC -> (s2, hn, cf2)."""
    streams = mhc.hc_post_cf(y_prev, s_prev, cf_prev)
    y, cf = _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows, **_ar(base, end=end))
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_attn_dsa_mhc(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows=None,
                   base=None, end=None):  # plan 27, a first DSA layer (GLM-5.3-Flash has none): attention + leading mHC
    y, cf = _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows, **_ar(base, end=end))
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_ffn_core(hn, w, impl, own_route=False, keep_own=None, part="fp32"):
    """Plan 27: the prefill FFN region without mHC: AG(world) -> partial -> RS(world) -> y fp32 [rows, 4096].
    keep_own: this rank's rows' validity (i15 plan 2). part: "bf16" on the MoE layers (i15 plan 30), else "fp32"."""
    if part == "fp32":
        return _ffn_core(hn, w, impl, own_route, keep_own)
    return _ffn_core(hn, w, impl, own_route, keep_own, part=part)


def r_hc_post(y, streams, cf):
    """Plan 27: the last layer's FFN hc_post (its own small region before the head) -> the final streams."""
    return mhc.hc_post_cf(y, streams, cf)


def r_layer_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps, impl, keep_all=None):
    y, cf = _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)
    return _ffn(streams, y, cf, w, mix, eps, impl, keep_all=keep_all)


def r_layer_kda_decode(streams, w, conv_pool, ssm_pool, slots, mix, eps, impl, keep_all=None):
    y, cf = _attn_kda_decode(streams, w, conv_pool, ssm_pool, slots, mix, eps)
    return _ffn(streams, y, cf, w, mix, eps, impl, keep_all=keep_all)


def r_layer_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, impl, keep_all=None,
                own_rows=None, base=None, nrow: int = 1, end=None):
    y, cf = _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows,
                      **_ar(base, nrow, end=end))
    return _ffn(streams, y, cf, w, mix, eps, impl, keep_all=keep_all)


def r_embed(ids, w_head, hc: int):
    x = _rs(mhc.embed_partial(ids, w_head), "tp")  # sum of vocab shards, own row slice
    return x.unsqueeze(1).expand(-1, hc, -1).contiguous()


def r_head(streams, w_head, rows):
    """streams [R/tp, 4, D] -> local (max value, id) for the selected group rows `rows` [n]."""
    h = _ag(mhc.final_hidden(streams, w_head), "tp")[rows]
    return mhc.local_argmax(mhc.lm_head_logits(h, w_head), w_head)


def r_combine(vals, ids):
    """[n] local pairs -> greedy ids of every group's rows [dp * n] (on every rank)."""
    v = _ag(vals.unsqueeze(0), "tp")
    i = _ag(ids.unsqueeze(0), "tp")
    return _ag(mhc.combine_argmax(v, i), "world")


def r_head_logits(streams, w_head, rows):
    """Full fp32 logits of the selected rows on every rank of the group: [n, V] (sampling path)."""
    h = _ag(mhc.final_hidden(streams, w_head), "tp")[rows]
    lg = mhc.lm_head_logits(h, w_head)
    return _ag(lg.t().contiguous(), "tp").t()  # [n, tp * V/tp]


# ------------------------------------------------------------------------------------------- cross-half wavefront
#
# The latency layout's cross-half wavefront prefill (C1, `EngineConfig.prefill_xhalf`; glm5-trn2 00974375 plan 6): a
# two-chunk prompt prefills chunk 1 on half 0 and chunk 2 on half 1 (the same DP group and slot) as a layer wavefront.
# After half 0's attention region of layer L wrote the chunk's state, one transfer region (every rank of the 64-rank
# launch) copies that layer's state of the slot from half 0's group to half 1's group: the KDA conv taps + recurrent
# state (TP rank t of half 1 takes TP rank t's heads) or the DSA latent / indexer key / compress gate rows [0, P)
# (replicated in the group; chunk 2 recomputes the pooled keys over [:C] from them, as the sequential second chunk
# does). Each transfer is one all_reduce(sum) over the launch world in which every element has exactly one source and
# every other rank contributes -0.0 (v + -0.0 == v bitwise for every v, +-0 included): a copy. Half 1 then runs layer L
# of chunk 2 exactly as half 0 would sequentially.


def _launch_allsum(t):
    """all_reduce(sum) over the launch's world (both prefill halves)."""
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t.contiguous(), "sum", dist.group.WORLD)


def _negzero(t):
    return torch.full((), -0.0, dtype=t.dtype, device=t.device)


def r_xfer_kda(conv_pool, ssm_pool, slot, srct, dst, tpi):
    """One KDA layer's state of `slot` from the source group (half 0) to the same TP rank of the destination group
    (half 1). srct [tp] fp32: 1.0 at this rank's TP rank on a source rank, else 0; dst [1]: 1.0 on a destination rank;
    tpi [1] int64: this rank's TP rank. Non-destination ranks write their own values back (no change)."""
    n = srct.shape[0]
    c = conv_pool[slot]  # [1, K - 1, 3 Hl d] bf16
    s = ssm_pool[slot]  # [1, Hl, d, d] fp32
    fc_ = _launch_allsum(torch.where(srct.view(n, 1, 1) > 0, c, _negzero(c)))  # [tp, ...]
    fs = _launch_allsum(torch.where(srct.view(n, 1, 1, 1) > 0, s, _negzero(s)))
    conv_pool[slot] = torch.where(dst.view(1, 1, 1) > 0, fc_.index_select(0, tpi), c)
    ssm_pool[slot] = torch.where(dst.view(1, 1, 1, 1) > 0, fs.index_select(0, tpi), s)
    return fs[0:1, 0, 0, 0:1]  # a tiny output to wait on (the region's pool writes complete with it)


def r_xfer_dsa(lat, ik, ig, slot, zero, n_p, src, dst, P: int):
    """One DSA layer's caches of `slot` at positions [0, P) (lat / ik / ig; replicated in the group) from the source
    group's TP rank 0 (src [1] 1.0 there) to every rank of the destination group (dst [1]). zero [1] / n_p [1] int32:
    0 and P (`dsa.cache_write`'s start / n_valid: rows [0, P) of the slot). Non-destination ranks write back their
    own rows."""
    from ..ops import dsa

    out = None
    for p in (lat, ik, ig):
        v = dsa.read_ctx(p, slot, P)  # [1, P, d]
        f = _launch_allsum(torch.where(src.view(1, 1, 1) > 0, v, _negzero(v)))
        dsa.cache_write(p, slot, zero, n_p, torch.where(dst.view(1, 1, 1) > 0, f, v))
        o = f[0, 0:1, 0:1].float()
        out = o if out is None else out + o
    return out  # a tiny output to wait on (the region's cache writes complete with it)


def r_kda_copy(convs, ssms, convs_to, ssms_to, src, dst):
    """AgentX stage 1 (prefix reuse): every KDA layer's state entry src [1] of (convs, ssms) into entry dst [1] of
    (convs_to, ssms_to), in place (`pool[idx] = x`, NOTES "In-place state pools"): a request slot into a snapshot slot
    (snapshot) or back (restore). No collective. -> a tiny output to wait on."""
    for c, h, c2, h2 in zip(convs, ssms, convs_to, ssms_to):
        c2[dst] = c[src]
        h2[dst] = h[src]
    return dst + 0


def r_page_copy(lats, pks, src, dst):
    """AgentX stage 1 (prefix reuse): arena pages src [n] -> dst [n] (int32 page indices) of every DSA layer's token
    arena (latent [NTOK, 512] rows page * 2048 + t, pooled keys [NTOK / 4, 128] rows page * 512 + t), in place by row
    index (never a view write: NOTES "QSA cache_write"). Scratch page 0 -> 0 pads a short list. No collective."""
    from ..ops import dsa

    P = dsa.ARENA_PAGE
    Q = P // dsa.KPOOL
    t = torch.arange(P, dtype=torch.int64, device=src.device).view(1, P)
    q = torch.arange(Q, dtype=torch.int64, device=src.device).view(1, Q)
    s64, d64 = src.to(torch.int64).view(-1, 1), dst.to(torch.int64).view(-1, 1)
    sl, dl = (s64 * P + t).reshape(-1), (d64 * P + t).reshape(-1)
    sq, dq = (s64 * Q + q).reshape(-1), (d64 * Q + q).reshape(-1)
    for lat, pk in zip(lats, pks):
        lat[dl] = lat[sl]
        pk[dq] = pk[sq]
    return dst + 0


def _page_rows(idx, P: int):
    t = torch.arange(P, dtype=torch.int64, device=idx.device).view(1, P)
    return (idx.to(torch.int64).view(-1, 1) * P + t).reshape(-1)


def r_page_gather(lats, pks, src):
    """AgentX host tier (spill): this rank's physical arena pages src [n] of every DSA layer (and the MTP layer) ->
    (latent [L, n * 2048, 512], pooled keys [L, n * 512, 128]), a fresh device tensor the host reads back (.cpu()).
    Read only; no collective."""
    from ..ops import dsa

    sl, sq = _page_rows(src, dsa.ARENA_PAGE), _page_rows(src, dsa.ARENA_PAGE // dsa.KPOOL)
    return torch.stack([lat[sl] for lat in lats]), torch.stack([pk[sq] for pk in pks])


def r_page_scatter(lats, pks, dst, glat, gpk):
    """AgentX host tier (fill): the inverse of `r_page_gather`: (glat [L, n * 2048, 512], gpk [L, n * 512, 128]) into
    physical pages dst [n] of every layer's arena, in place by row index (as `r_page_copy`). No collective."""
    from ..ops import dsa

    dl, dq = _page_rows(dst, dsa.ARENA_PAGE), _page_rows(dst, dsa.ARENA_PAGE // dsa.KPOOL)
    for i, (lat, pk) in enumerate(zip(lats, pks)):
        lat[dl] = glat[i]
        pk[dq] = gpk[i]
    return dst + 0


def r_kda_gather(convs, ssms, src):
    """AgentX host tier (spill): KDA state entry src [1] of every KDA layer -> (conv [L, 1, ...], ssm [L, 1, ...])."""
    return torch.stack([c[src] for c in convs]), torch.stack([h[src] for h in ssms])


def r_kda_scatter(convs, ssms, dst, gconv, gssm):
    """AgentX host tier (fill): the inverse of `r_kda_gather` into entry dst [1] of every KDA layer, in place."""
    for i, (c, h) in enumerate(zip(convs, ssms)):
        c[dst] = gconv[i]
        h[dst] = gssm[i]
    return dst + 0


# glm-agentx-uc-c32 plan 12: the P/D hand-off (service/pd_handoff.py: arenas, record layout, piece schedulers). A
# request's arena pages, indexer rings and KDA state move bitwise P rank t -> D rank t through host shared memory. The
# regions are index copies (no arithmetic, no collective): the export gathers into fresh outputs that the host copies
# straight into the record (`view.copy_(t)`); the import scatters read a staging set (device buffers allocated once,
# H2D-copied whole from the record) and write in place by row index (never a view write).


def r_page_pack(lats, pks, src):
    """Plan 12 (export): this rank's physical arena pages src [n] of every arena layer (the DSA layers, then the MTP
    layer) -> n * L fresh device tensors [E] bf16 in record order (page-major, then layer; E = 2048 * 512 + 512 * 128:
    the page's latent rows, then its pooled-key rows, flattened), one host copy each (~2.2 MB: a time-boxed export
    piece can stop between them). Read only."""
    from ..ops import dsa

    n = src.shape[0]
    sl, sq = _page_rows(src, dsa.ARENA_PAGE), _page_rows(src, dsa.ARENA_PAGE // dsa.KPOOL)
    parts = [(lat[sl].reshape(n, -1), pk[sq].reshape(n, -1)) for lat, pk in zip(lats, pks)]
    return tuple(torch.cat([a[k], b[k]]) for k in range(n) for a, b in parts)


def r_page_unpack(lats, pks, dst, bufs):
    """Plan 12 (import): the inverse of `r_page_pack` from a staging set: bufs = n device buffers [L * E] bf16 (page
    k's record bytes, H2D-copied whole) into physical pages dst [n] of every arena layer, in place by row index: one
    index_put per pool tensor, as `r_page_scatter` (scratch page 0 may pad dst). -> a tiny output to wait on."""
    from ..ops import dsa

    P, Q = dsa.ARENA_PAGE, dsa.ARENA_PAGE // dsa.KPOOL
    dl, dq = _page_rows(dst, P), _page_rows(dst, Q)
    o = 0
    for lat, pk in zip(lats, pks):
        el, eq = P * lat.shape[1], Q * pk.shape[1]
        lat[dl] = torch.cat([b[o:o + el] for b in bufs]).view(-1, lat.shape[1])
        pk[dq] = torch.cat([b[o + el:o + el + eq] for b in bufs]).view(-1, pk.shape[1])
        o += el + eq
    return dst + 0


def r_ring_gather(riks, rigs, src):
    """Plan 12 (export): the indexer key / gate rings of request slot src [1] of every arena layer -> [L, 2, 1, RING,
    128] bf16 (record order: layer, then key / gate). The host tier never moves them (its reuse points are
    2048-aligned and a prefill rewrites the ring); the hand-off does: up to 3 positions of the last pool of 4 are still
    open at the hand-off point."""
    return torch.stack([torch.stack([rk[src], rg[src]]) for rk, rg in zip(riks, rigs)])


def r_ring_scatter(riks, rigs, dst, g):
    """Plan 12 (import): the inverse of `r_ring_gather` from a staging buffer g [L, 2, 1, RING, 128] into slot dst [1]
    of every arena layer's rings, in place."""
    for i, (rk, rg) in enumerate(zip(riks, rigs)):
        rk[dst] = g[i, 0]
        rg[dst] = g[i, 1]
    return dst + 0


def r_kda_pack(convs, ssms, src, group: int):
    """Plan 12 (export): KDA state entry src [1] of every KDA layer -> (conv [L, 1, ...] bf16, then the ssm of each
    run of `group` layers [g, 1, ...] fp32): record order, each output one host copy (2 MiB at group 4). The import
    is `r_kda_unpack_static` from a staging set's conv / ssm buffers."""
    return (torch.stack([c[src] for c in convs]),) + tuple(torch.stack([h[src] for h in ssms[a:a + group]])
                                                         for a in range(0, len(ssms), group))


def r_kda_unpack_static(convs, ssms, dst, gconv, gssm, slot: int):
    """Plan 12 (import): the KDA state [L, 1, ...] into entry `slot` of every KDA layer, the slot fixed at trace time
    (one region per slot, slice copies; j50: 1.65 ms against r_kda_scatter's 13.45 ms, bitwise equal). dst only
    shapes the tiny output."""
    for i, (c, h) in enumerate(zip(convs, ssms)):
        c[slot] = gconv[i][0]
        h[slot] = gssm[i][0]
    return dst + 0


def _compile_failure(e: BaseException) -> bool:
    """Plan 12: a region's trace or backend compile failed (j50: neuronx-cc exit 70), not its execution."""
    import torch._dynamo.exc as dx

    return isinstance(e, (dx.BackendCompilerFailed, dx.Unsupported))


class HandoffXfer:
    """Plan 12: one rank's device side of the P/D hand-off over pool lists (an Engine's own, `Engine.handoff`; the
    probe's, bench/pd_xfer_probe.py), for pd_handoff.Exporter / Importer.

    Export: `pack_*` launch one gather region each (no wait) and return its outputs with the index tensor it reads
    (the caller holds it until the outputs are read: an input must outlive its launch). Import: `staging_*` are the
    buffers of staging set s, allocated once on first use (`sets` sets of `max_pages` page buffers [L * E] + the
    tail's rings / conv / ssm buffers: no device allocation per piece); `unpack_*` launch the scatters reading set s
    (no wait). A set's H2D copies may run only when the scatters that last read it have run: the caller's loop
    decides (3 sets cover the decode loop's one iteration in flight, an import piece between spec_launch(n + 1) and
    spec_read(n): the scatter of piece n - 3 precedes iteration n - 1, which spec_read(n - 1) has read back)."""

    def __init__(self, dev, lats, pks, riks, rigs, convs, ssms, compile_fn=None, max_pages: int = 2, sets: int = 3,
                 kda_group: int = 4):
        from ...service import pd_handoff as H
        from ..ops import dsa

        assert len(lats) == len(pks) == len(riks) == len(rigs) and len(convs) == len(ssms), "pool lists"
        self.dev, self.lats, self.pks, self.riks, self.rigs = dev, list(lats), list(pks), list(riks), list(rigs)
        self.convs, self.ssms = list(convs), list(ssms)
        self.geom = H.Geometry.of_pools(self.lats, self.pks, self.riks, self.convs, self.ssms, dsa.ARENA_PAGE,
                                        dsa.KPOOL, kda_group)
        self._compile = compile_fn or (lambda name, fn: fn)
        self._fn: dict = {}
        self.max_pages, self.nsets, self.kda_group = max_pages, sets, kda_group
        self._sets: list | None = None
        self._hold: dict = {}  # staging set -> the index tensors its last scatters read
        self.kda_form = "static"  # the tail's KDA import (`unpack_kda`)
        self.kda_fallback: str | None = None  # why the import fell back to r_kda_scatter (a static compile failed)

    def _f(self, name, fn):
        f = self._fn.get(name)
        if f is None:
            f = self._fn[name] = self._compile(name, fn)
        return f

    def _i32(self, x):
        return torch.tensor(list(x), dtype=torch.int32).to(self.dev)

    # export (P)
    def pack_pages(self, pages):
        a = self._i32(pages)
        return self._f("pd_page_pack", r_page_pack)(self.lats, self.pks, a), a

    def pack_rings(self, slot: int):
        a = self._i32([slot])
        return self._f("pd_ring_gather", r_ring_gather)(self.riks, self.rigs, a), a

    def pack_kda(self, slot: int):
        a = self._i32([slot])
        return self._f("pd_kda_pack", r_kda_pack)(self.convs, self.ssms, a, self.kda_group), a

    # import (D)
    def _staging(self, s: int) -> dict:
        if self._sets is None:
            g = self.geom

            def z(shape, dtype):
                return torch.zeros(shape, dtype=dtype, device=self.dev)

            self._sets = [dict(pages=[z((g.page_elems,), torch.bfloat16) for _ in range(self.max_pages)],
                               rings=z((g.layers, 2, 1, g.ring_n, g.ring_d), torch.bfloat16),
                               conv=z((g.kda_layers, 1, *g.conv), torch.bfloat16),
                               ssm=z((g.kda_layers, 1, *g.ssm), torch.float32)) for _ in range(self.nsets)]
        return self._sets[s % self.nsets]

    def staging_bytes(self) -> int:
        g = self.geom
        return self.nsets * (self.max_pages * g.page_bytes + g.ring_bytes + g.kda_bytes)

    def staging_pages(self, s: int) -> list:
        return self._staging(s)["pages"]

    def staging_tail(self, s: int):
        st = self._staging(s)
        return st["rings"], st["conv"], st["ssm"]

    def unpack_pages(self, s: int, dst):
        st, a = self._staging(s), self._i32(dst)
        self._hold[s % self.nsets] = [a]  # the set's previous scatters have run (the caller's contract)
        return self._f("pd_page_unpack", r_page_unpack)(self.lats, self.pks, a, st["pages"][:len(dst)])

    def unpack_tail(self, s: int, slot: int, form: str | None = None):
        st, a = self._staging(s), self._i32([slot])
        self._hold[s % self.nsets] = [a]
        self._f("pd_ring_scatter", r_ring_scatter)(self.riks, self.rigs, a, st["rings"])
        return self.unpack_kda(s, slot, form, a)

    def unpack_kda(self, s: int, slot: int, form: str | None = None, a=None):
        """Staging set s's KDA state into `slot`: "static" (the import: `r_kda_unpack_static`, region
        pd_kda_unpack_s<slot> compiled on the slot's first use) or "scatter" (`r_kda_scatter`). A static region that
        fails to compile turns the import to "scatter" for good, loudly (`kda_fallback`); nothing else falls back."""
        st, form = self._staging(s), form or self.kda_form
        if a is None:
            a = self._i32([slot])
            self._hold[s % self.nsets] = [a]
        if form == "static" and self.kda_fallback is None:
            name = f"pd_kda_unpack_s{slot}"
            try:
                return self._f(name, r_kda_unpack_static)(self.convs, self.ssms, a, st["conv"], st["ssm"], slot)
            except Exception as e:
                if not _compile_failure(e):
                    raise
                self._fn.pop(name, None)
                self.kda_form, self.kda_fallback = "scatter", f"{name}: {type(e).__name__}: {e}"[:2000]
                print(f"PD_KDA_FALLBACK {name} failed to compile: the KDA import is r_kda_scatter from now on "
                      f"({self.kda_fallback[:400]})", flush=True)
        return self._f("pd_kda_scatter", r_kda_scatter)(self.convs, self.ssms, a, st["conv"], st["ssm"])

    def static_slots(self) -> list[int]:
        """The KDA slots whose static import region this transport has built (compiled on its first use)."""
        return sorted(int(k[len("pd_kda_unpack_s"):]) for k in self._fn if k.startswith("pd_kda_unpack_s"))


def _keep(meta: dict, key: str, w: dict):
    """i15 plan 2: the step's validity column `key` for a MoE layer's FFN region, None for a dense FFN layer (its
    regions keep the parent graphs: no unused input)."""
    return meta.get(key) if "gate" in w["ffn"] else None


# ------------------------------------------------------------------------------------------- engine


@dataclass
class PrefillItem:
    slot: int
    start: int  # absolute position of the chunk's first token
    ids: list[int]  # chunk tokens (<= T)
    nxt: int = 0  # gpu-mtp plan 4 stage 3c: the prompt token after the chunk (0 unknown; the MTP fill's last row)
    base: int = 0  # AgentX stage 0: the request's arena offset (EngineConfig.arena_tokens; ignored without an arena)
    # the cross-half wavefront (EngineConfig.prefill_xhalf): this half-1 item is the next chunk of the request whose
    # previous chunk is the half-0 item of the same DP group in the same step; same slot
    follow: bool = False


@dataclass
class DecodeRow:
    slot: int
    pos: int  # absolute position of the token being fed
    token: int
    base: int = 0  # AgentX stage 0: the request's arena offset


class StepHandle:
    """A launched step: its greedy-id output (still on device) and every device tensor its launches read, kept
    referenced until `collect` has read the ids back (NOTES.md, "Slot-reset race"). Round 13: `streams` is the last
    layer's output, this rank's residual streams of its rows ([T / tp, 4, 4096] prefill, [B / tp, 4, 4096] decode,
    bf16, on device): a reference only (no copy, no sync); the startup determinism self-test reads it. need_ids (the
    latency layout's prefill halves): False when no group's prefill id is used (the scheduler's `Plan.need_ids`, set
    by the worker): `collect` then skips the cross-half id exchange."""

    __slots__ = ("kind", "out", "n", "keep", "shape", "groups", "streams", "need_ids")

    def __init__(self, kind, out, n, keep, shape, groups, streams=None):
        self.kind, self.out, self.n, self.keep, self.shape, self.groups = kind, out, n, keep, shape, groups
        self.streams = streams
        self.need_ids = True


class Engine:
    halves, half, l64 = 1, 0, None  # the latency layout (decode_layout "l64"): prefill halves, this rank's, its decode
    l64spec, mtp_pre = None, None  # the latency layout's speculative loop and MTP prompt fill (engine/l64_spec.py)

    def __init__(self, ecfg: EngineConfig, rank: int, world: int, device=None, log=print, model_dir=None,
                 defer_pools: bool = False, spec: dict | None = None):
        """spec (the latency layout with MTP, `mtp_k`): the accept protocol {"mode": "real" | "synthetic", "al"}
        (None: real acceptance)."""
        from ..ops import dsa, kda, moe
        from ...reference.config import TextConfig
        from ...reference.weights import Checkpoint

        assert world == ecfg.world, (world, ecfg.world)
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.cfg = TextConfig.from_model_dir(model_dir) if model_dir else TextConfig.from_model_dir()
        self.dev = device or rt.device(0)
        tpg, wg = make_groups(world, ecfg.tp, rank)
        _GROUPS["tp"], _GROUPS["world"] = tpg, wg
        self.tp, self.dp = ecfg.tp, ecfg.dp
        self.group, self.tp_rank = rank // ecfg.tp, rank % ecfg.tp
        cp = int(getattr(ecfg, "arena_cp", 1) or 1) if ecfg.arena_tokens else 1
        assert cp in (1, ecfg.tp), ("the CP stripe width must equal the attention TP group (rank encoding, the TP "
                                    "collectives of the merge and combine)", cp, ecfg.tp)
        dsa.ARENA_CP = cp  # AgentX stage 3a (every rank the same value before any region is traced)
        dsa.CP_SITE_WORLD = _launch_world(world)  # glm-agentx-uc-c32 plan 40 step 2: level 3's in-kernel all-gather
        fuse_rows = tuple((B, ecfg.spec_n) for B in getattr(ecfg, "dsa_cp_fuse_rows", ()) or ())  # plan 9 step 3
        dsa.set_cp_fuse(*((int(getattr(ecfg, "dsa_cp_fuse", 0) or 0), fuse_rows) if cp > 1 else (0, ())))  # issue #21
        dsa.set_cp_combine_of(ecfg, cp)  # plan 56: the profile's CP decode combine (C64_PD_D: "nki" at its buckets)
        moe.set_profile_forms(ecfg)  # plan 38: the item-local decode MoE; uc-c64 plan 7: the M-8192 prefill MoE table
        if ecfg.arena_tokens:  # plan 7: the served union / fused-front arena prefill kernels (none without an arena)
            dsa.prefill_long_kernels()
        self.cp = cp
        self.layers = list(range(self.cfg.num_hidden_layers)) if ecfg.layers is None else list(ecfg.layers)
        ck = Checkpoint(self.cfg.model_dir)
        t0 = time.time()
        self.w = {}
        for L in self.layers:
            w = {"hc": mhc.shard_hc(ck, L)}
            w["attn"] = (dsa.shard_dsa if self.cfg.is_dsa(L) else kda.shard_kda)(ck, L, self.tp_rank, self.tp)
            # plan 14: + the prefill copy slot; the profile's expert scales (block / per output channel); the decode
            # copy slots only where this layout decodes (`dp_decode`: the latency layout's prefill halves never decode
            # here, and its NEFFs need those 3.19 GB of HBM per rank)
            w["ffn"] = moe.shard_ffn(ck, L, rank, world, views=False, scales=ecfg.expert_scales,
                                     decode_copies=ecfg.dp_decode)
            self.w[L] = C.to_device(w, self.dev)
            moe.decode_views(self.w[L]["ffn"])  # the 9 decode slots: views of the device's 10-slot stacks (no copy)
        self.w_head = C.to_device(mhc.shard_head(ck, self.tp_rank, self.tp, self.cfg.vocab_size), self.dev)
        self.wm, self.mpools = None, ()
        if ecfg.mtp_fill:  # gpu-mtp plan 4: the MTP layer (checkpoint layers.45) and its DSA caches (engine/spec.py;
            # plan 10: also on the prefill-only layout, which fills them without verify state)
            assert ecfg.mtp_k in (1, 2, 3), ("MTP k: the KDA chain kernels serve chains of k + 1 = 2, 3 or 4", ecfg.mtp_k)
            from . import spec
            kda.build_chain(ecfg.mtp_k)  # uc-c64 plan 14: k 2's chain-of-3 kernel (nothing at k 1 / 3)
            spec.load(self, ck)
        self.weight_bytes = _tree_bytes(self.w) + _tree_bytes(self.w_head) + _tree_bytes([self.wm, getattr(self, "w_vp", None)])
        self.log(f"weights loaded in {time.time() - t0:.0f} s ({self.weight_bytes / 1e9:.2f} GB on device)")
        if ecfg.decode_layout == "l64":
            self._attach_l64(ck, spec)
        elif ecfg.decode_layout not in ("dp", "pd_prefill", "pd_decode"):  # (plan 10: the prefill-only replica never
            # decodes; plan 11: the P/D decode-only replica decodes as "dp")
            raise ValueError(f"decode_layout {ecfg.decode_layout!r}: 'dp', 'l64', 'pd_prefill' or 'pd_decode'")
        self.pool_bytes = None
        if not defer_pools:
            self.alloc_pools()
        self._fn = {}
        self._stage = {}  # decode inputs that change only with the batch composition: key -> (values, device tensor)

    # ------------------------------------------------------------------ pools
    def alloc_pools(self) -> None:
        """The request caches (KDA conv / ssm, DSA latent / indexer / pooled keys, the MTP layer's DSA caches); once.
        gpu-mtp plan 4 stage 3d: the service defers them until its startup self-tests have run (`defer_pools`): those
        tests never touch the engine's pools, and their M 32768 prefill MoE cases (~0.8 GiB of operands plus the
        NEFF's 1.76 GiB scratchpad) were the tightest HBM point of the MTP service (j18: one rank's NEFF load refused)."""
        if self.pool_bytes is not None:
            return
        self._alloc_pools()
        if self.ecfg.mtp_fill:  # (plan 10: the prefill-only layout's MTP caches too)
            from . import spec

            self.mpools = spec.alloc_pools(self)
        self.pool_bytes = sum(_tree_bytes(p) for p in (self.conv, self.ssm, self.lat, self.ik, self.ig, self.pk,
                                                         list(self.mpools), self.sconv, self.sssm))
        if self.l64 is not None:
            self.pool_bytes += self.l64.alloc_pools()
        if self.mtp_pre is not None:
            from . import l64_spec

            l64_spec.alloc_prefill_pools(self, self.mtp_pre)
            self.pool_bytes += _tree_bytes(list(self.mtp_pre["pools"])) + _tree_bytes(self.mtp_pre["hb"])

    def _alloc_pools(self):
        from ..ops import dsa

        c, e, S = self.cfg, self.ecfg, self.ecfg.slots
        SK = e.kda_slots  # gpu-mtp plan 4: 3 KDA slots per request slot with the MTP k = 1 verify
        Hl = c.kda_heads // self.tp
        self.conv, self.ssm, self.lat, self.ik, self.ig, self.pk = {}, {}, {}, {}, {}, {}
        self.sconv, self.sssm = {}, {}  # AgentX stage 1: KDA snapshot pools (EngineConfig.kda_snaps + 1 entries)
        NS = e.kda_snaps + 1 if e.kda_snaps else 0
        for L in self.layers:
            if c.is_dsa(L) and e.arena_tokens:  # AgentX stage 0: the token arena (ik / ig: the slots' rings)
                ar = dsa.new_arena(e.arena_tokens, S, self.dev)
                self.lat[L], self.ik[L], self.ig[L], self.pk[L] = ar["lat"], ar["rik"], ar["rig"], ar["pk"]
            elif c.is_dsa(L):
                z = lambda d: torch.zeros(S, e.cmax, d, dtype=torch.bfloat16, device=self.dev)  # noqa: E731
                self.lat[L], self.ik[L], self.ig[L] = z(c.kv_lora_rank), z(c.idx_head_dim), z(c.idx_head_dim)
                self.pk[L] = dsa.new_pk(S, e.cmax, self.dev)  # pooled indexer keys [S, Cmax/4, 128] fp32 (round 3)
            else:
                self.conv[L] = torch.zeros(SK, c.kda_conv - 1, 3 * Hl * c.kda_head_dim, dtype=torch.bfloat16, device=self.dev)
                self.ssm[L] = torch.zeros(SK, Hl, c.kda_head_dim, c.kda_head_dim, dtype=torch.float32, device=self.dev)
                if NS:
                    self.sconv[L] = torch.zeros(NS, *self.conv[L].shape[1:], dtype=torch.bfloat16, device=self.dev)
                    self.sssm[L] = torch.zeros(NS, *self.ssm[L].shape[1:], dtype=torch.float32, device=self.dev)

    def abase(self, base: int) -> int:
        """AgentX stage 3a: the arena keyword of a request base: base + tp_rank on a CP-striped arena (the rank encoding of
        ops/dsa.py "the CP-striped arena"; base a multiple of the stripe), base on a replicated one."""
        return base + self.tp_rank if self.cp > 1 else base

    def cp_pages(self, src, dst) -> tuple[list[int], list[int]]:
        """AgentX stage 3a: a page copy's logical pages -> this rank's physical page pairs (`cp_pages`)."""
        return cp_pages(getattr(self, "cp", 1), getattr(self, "tp_rank", 0), src, dst)

    def _compiled(self, name, fn):
        f = self._fn.get(name)
        if f is None:
            f = self._fn[name] = rt.compile(fn)
        return f

    def _i32(self, x):
        return torch.tensor(x, dtype=torch.int32).to(self.dev)

    def _staged(self, key, values: tuple):
        """Device int32 tensor of `values`, uploaded again only when they change. A replaced tensor stays alive in
        the handles of the steps that read it."""
        cur = self._stage.get(key)
        if cur is None or cur[0] != values:
            cur = self._stage[key] = (values, self._i32(list(values)))
        return cur[1]

    def _valid_rows(self, key, sig, build):
        """i15 plan 2: a device fp32 [rows, 1] validity column (1 = a real token, 0 = a padded row), built by `build()`
        on the host and uploaded again only when its signature `sig` changes (as `_staged`)."""
        cur = self._stage.get(key)
        if cur is None or cur[0] != sig:
            cur = self._stage[key] = (sig, build().to(torch.float32).view(-1, 1).to(self.dev))
        return cur[1]

    def _prefill_keep(self, T: int, ns: list[int]) -> dict:
        """i15 plan 2: the prefill step's validity columns for its FFN regions (none when PAD_ROWS_MASKED is off):
        keep_own, this rank's own rows of its group's chunk (rows [tp_rank * T / tp, (tp_rank + 1) * T / tp)), for the
        split prefill FFN regions; keep_all, every group's chunk in gathered order, for the one-region layers."""
        if not PAD_ROWS_MASKED:
            return {}
        if PREFILL_SPLIT:
            n, r = ns[self.group], T // self.tp
            lo = self.tp_rank * r
            return {"keep_own": self._valid_rows("keep_own", (T, n), lambda: torch.arange(lo, lo + r) < n)}
        return {"keep_all": self._valid_rows("keep_all_prefill", (T, tuple(ns)),
                                             lambda: torch.cat([torch.arange(T) < n for n in ns]))}

    def _decode_keep(self, B: int, counts: list[int]) -> dict:
        """i15 plan 2: the decode step's validity column in gathered order (group g's rows at g * B + j, j < its row
        count); none when PAD_ROWS_MASKED is off."""
        if not PAD_ROWS_MASKED:
            return {}
        return {"keep_all": self._valid_rows("keep_all_decode", (B, tuple(counts)),
                                             lambda: torch.cat([torch.arange(B) < c for c in counts]))}

    def _own_rows(self, T: int, C: int | None = None):
        """Plan 17: this TP rank's rows of a prefill chunk of T rows (`dsa.split_rows`, int32 [T / tp] on device,
        uploaded once per T) for the DSA prefill front split; None when the split does not apply. C: the step's
        context bucket (glm-agentx-uc-c32 plan 1: a small arena chunk whose bucket takes the row-packed union form,
        `dsa.union_t_on(C)`, gets one whole 128-row block per rank, `dsa.block_dup_rows`; else the strided rows)."""
        from ..ops import dsa

        if not dsa.PREFILL_FRONT_SPLIT:
            return None
        if not dsa.split_ok(T, self.tp):  # AgentX stage 1b: a small arena chunk splits its front by rows (dsa.arena_forward)
            if self.ecfg.arena_tokens and self.tp > 1 and T % self.tp == 0:
                if C is not None and dsa.union_t_on(C) and dsa.block_dup_ok(T, self.tp):  # plan 1: whole blocks
                    return self._staged(f"own_rows{T}_blk", tuple(dsa.block_dup_rows(T, self.tp, self.tp_rank)))
                return self._staged(f"own_rows{T}", tuple(range(self.tp_rank, T, self.tp)))
            return None
        return self._staged(f"own_rows{T}", tuple(dsa.split_rows(T, self.tp, self.tp_rank)))

    @staticmethod
    def _throttle(pend: deque, out) -> None:
        """Bound the device queue without draining it: wait on the output of the launch _LAG back, never the newest."""
        pend.append(out)
        if len(pend) > getattr(pend, "lag", _LAG):
            rt.wait(pend.popleft())

    # ------------------------------------------------------------------ forward
    def _layers(self, streams, mode, meta, pend: deque):
        e, eps = self.ecfg, self.cfg.rms_norm_eps
        split = mode == "prefill" and PREFILL_SPLIT
        if split and PREFILL_MHC_IN_ATTN:
            return self._layers_mhc_in_attn(streams, meta, pend)
        if mode == "decode" and DECODE_BLOCKS:
            return self._layers_decode_blocks(streams, meta, pend)
        for L in self.layers:
            w = self.w[L]
            if split:  # plan 3: attention region, then FFN region (same bodies as the one-region layer)
                if self.cfg.is_dsa(L):
                    y, cf = self._compiled("dsa_attn", r_attn_dsa)(
                        streams, w, self.lat[L], self.ik[L], self.ig[L], self.pk[L], meta["slots"], meta["start"],
                        meta["n_valid"], meta["B"], meta["T"], meta["C"], e.mix_dtype, eps, meta.get("own_rows"),
                        meta.get("base"), meta.get("end"))
                else:
                    y, cf = self._compiled("kda_prefill_attn", r_attn_kda_prefill)(
                        streams, w, self.conv[L], self.ssm[L], meta["slot0"], meta["start0"], meta["n0"], e.mix_dtype,
                        eps)
                self._throttle(pend, y)
                streams = self._compiled("ffn", r_ffn)(streams, y, cf, w, e.mix_dtype, eps, e.ffn_impl,
                                                       PREFILL_OWNER_ROUTING, _keep(meta, "keep_own", w))
            elif self.cfg.is_dsa(L):
                f = self._compiled("dsa", r_layer_dsa)
                streams = f(streams, w, self.lat[L], self.ik[L], self.ig[L], self.pk[L], meta["slots"], meta["start"],
                            meta["n_valid"], meta["B"], meta["T"], meta["C"], e.mix_dtype, eps, e.ffn_impl,
                            _keep(meta, "keep_all", w), meta.get("own_rows"), meta.get("base"),
                            meta.get("nrow", 1), meta.get("end"))  # plan 17: None at decode (unchanged)
            elif mode == "prefill":
                f = self._compiled("kda_prefill", r_layer_kda_prefill)
                streams = f(streams, w, self.conv[L], self.ssm[L], meta["slot0"], meta["start0"], meta["n0"],
                            e.mix_dtype, eps, e.ffn_impl, _keep(meta, "keep_all", w))
            else:
                f = self._compiled("kda_decode", r_layer_kda_decode)
                streams = f(streams, w, self.conv[L], self.ssm[L], meta["slots"], e.mix_dtype, eps, e.ffn_impl,
                            _keep(meta, "keep_all", w))
            self._throttle(pend, streams)
        return streams

    def _layers_decode_blocks(self, streams, meta, pend: deque):
        """Plan 7's decode regions: one launch per block of `decode_blocks.segments` (the per-layer decode bodies in
        sequence inside one region); one compiled function per block pattern, so equal blocks share a NEFF."""
        from .decode_blocks import r_block_decode, segments

        e, eps = self.ecfg, self.cfg.rms_norm_eps
        segs = segments(self.layers, self.cfg.is_dsa)
        for i, (pat, Ls) in enumerate(segs):
            ws = [self.w[L] for L in Ls]
            pools = [(self.lat[L], self.ik[L], self.ig[L], self.pk[L]) if k == "D" else (self.conv[L], self.ssm[L])
                     for k, L in zip(pat, Ls)]
            if "D" in pat:
                dsa = (meta["start"], meta["n_valid"], meta["B"], meta["T"], meta["C"])
            else:  # no DSA layer: no context-bucket input (one NEFF per row bucket)
                dsa = (None, None, meta["B"], meta["T"], 0)
            keeps = [_keep(meta, "keep_all", w) for w in ws]  # i15 plan 2: each MoE layer's decode validity
            ks = meta.get("kslots")  # gpu-mtp plan 4: the MTP verify's KDA (kin, kout): the pair kernel
            dr = meta.get("drows")  # uc-c1 plan 4: the solo verify's live rows (None: every row)
            if DECODE_FOLD_POST:  # plan 5: (y, s, cf2) across the seams; streams in at the first block, out at the last
                first, last = i == 0, i == len(segs) - 1
                ar = (meta.get("base"), meta.get("nrow", 1)) if "D" in pat else (None, 1)  # AgentX stage 0
                if ks is not None:  # c8-mtp plan 1: one region name per chain length (2: the k = 1 pair regions)
                    sfx = "_pair" if len(ks) < 3 or ks[2] == 2 else f"_chain{ks[2]}"
                    if dr is not None:  # uc-c1 plan 4: its own regions (the attention sites on dr rows)
                        f = self._compiled(f"dblk_{pat}_fold{int(first)}{int(last)}{sfx}_d{dr}", r_block_decode)
                        streams = f(pat, streams, ws, pools, meta["slots"], *dsa, e.mix_dtype, eps, e.ffn_impl, keeps,
                                    (first, last), ks, *ar, dr)
                    else:
                        f = self._compiled(f"dblk_{pat}_fold{int(first)}{int(last)}{sfx}", r_block_decode)
                        streams = f(pat, streams, ws, pools, meta["slots"], *dsa, e.mix_dtype, eps, e.ffn_impl, keeps,
                                    (first, last), ks, *ar)
                elif ar[0] is not None:
                    assert dr is None, "uc-c1 plan 4: row elision is a verify (kslots) form"
                    f = self._compiled(f"dblk_{pat}_fold{int(first)}{int(last)}", r_block_decode)
                    streams = f(pat, streams, ws, pools, meta["slots"], *dsa, e.mix_dtype, eps, e.ffn_impl, keeps,
                                (first, last), None, *ar)
                else:
                    f = self._compiled(f"dblk_{pat}_fold{int(first)}{int(last)}", r_block_decode)
                    streams = f(pat, streams, ws, pools, meta["slots"], *dsa, e.mix_dtype, eps, e.ffn_impl, keeps,
                                (first, last))
            else:
                assert ks is None, "the MTP verify needs DECODE_FOLD_POST"
                assert meta.get("base") is None, "the arena decode runs with DECODE_FOLD_POST"
                f = self._compiled(f"dblk_{pat}", r_block_decode)
                streams = f(pat, streams, ws, pools, meta["slots"], *dsa, e.mix_dtype, eps, e.ffn_impl, keeps)
            self._throttle(pend, streams)
        return streams

    def _layers_mhc_in_attn(self, streams, meta, pend: deque):
        """Plan 27's prefill regions: per layer the attention region with the FFN block's mHC ends (the previous
        layer's hc_post at its head, this layer's hc_post_pre_norm at its tail), then the mHC-free FFN region; one
        trailing hc_post region. Same ops in the same order as plan 3's split.
        meta["xhalf"] (the cross-half wavefront): the per-layer transfer of the paired slot's state, after the
        attention region on the source half (0), before it on the destination half (1)."""
        e, eps = self.ecfg, self.cfg.rms_norm_eps
        xh = meta.get("xhalf")
        prev = None  # (y fp32, s2, cf2) of the previous layer's FFN block
        for L in self.layers:
            w = self.w[L]
            if xh is not None and not xh["lead"]:
                self._xfer_layer(L, xh, pend)
            if self.cfg.is_dsa(L):
                dsa_args = (w, self.lat[L], self.ik[L], self.ig[L], self.pk[L], meta["slots"], meta["start"],
                            meta["n_valid"], meta["B"], meta["T"], meta["C"], e.mix_dtype, eps, meta.get("own_rows"),
                            meta.get("base"), meta.get("end"))
                if prev is None:
                    s2, hn, cf2 = self._compiled("dsa_attn_mhc", r_attn_dsa_mhc)(streams, *dsa_args)
                else:
                    s2, hn, cf2 = self._compiled("dsa_attn_mhc2", r_attn_dsa_mhc2)(*prev, *dsa_args)
            else:
                kda_args = (w, self.conv[L], self.ssm[L], meta["slot0"], meta["start0"], meta["n0"], e.mix_dtype, eps)
                if prev is None:
                    s2, hn, cf2 = self._compiled("kda_prefill_attn_mhc", r_attn_kda_prefill_mhc)(streams, *kda_args)
                else:
                    s2, hn, cf2 = self._compiled("kda_prefill_attn_mhc2", r_attn_kda_prefill_mhc2)(*prev, *kda_args)
            self._throttle(pend, hn)
            if xh is not None and xh["lead"]:
                self._xfer_layer(L, xh, pend)
            y = self._compiled("ffn_core", r_ffn_core)(hn, w, e.ffn_impl, PREFILL_OWNER_ROUTING,
                                                       _keep(meta, "keep_own", w),
                                                       "bf16" if "gate" in w["ffn"] else "fp32")
            self._throttle(pend, y)
            prev = (y, s2, cf2)
        streams = self._compiled("hc_post", r_hc_post)(*prev)
        self._throttle(pend, streams)
        return streams

    def _xhalf_flags(self, pg: int) -> dict:
        """The cross-half wavefront: this rank's transfer flags for a pair on DP group pg (source = half 0's group
        pg, destination = half 1's group pg), uploaded once per pg."""
        key = ("xhalf", pg)
        cur = self._stage.get(key)
        if cur is None:
            ing = self.group == pg
            srct = torch.zeros(self.tp)
            if ing and self.half == 0:
                srct[self.tp_rank] = 1.0
            f = dict(srct=srct, src=torch.tensor([1.0 if ing and self.half == 0 and self.tp_rank == 0 else 0.0]),
                     dst=torch.tensor([1.0 if ing and self.half == 1 else 0.0]),
                     tpi=torch.tensor([self.tp_rank], dtype=torch.int64))
            cur = self._stage[key] = (None, {k: v.to(self.dev) for k, v in f.items()})
        return cur[1]

    def _xfer_layer(self, L: int, xh: dict, pend: deque) -> None:
        """The cross-half wavefront: layer L's transfer region (every rank of the launch)."""
        f = xh["flags"]
        if self.cfg.is_dsa(L):
            out = self._compiled("xfer_dsa", r_xfer_dsa)(self.lat[L], self.ik[L], self.ig[L], xh["slot"], xh["zero"],
                                                         xh["n_p"], f["src"], f["dst"], xh["P"])
        else:
            out = self._compiled("xfer_kda", r_xfer_kda)(self.conv[L], self.ssm[L], xh["slot"], f["srct"], f["dst"],
                                                         f["tpi"])
        xh["outs"].append(out)
        self._throttle(pend, out)

    def _xfer_mtp(self, xh: dict, pend: deque) -> None:
        """The cross-half wavefront with the latency layout's MTP: the MTP layer's caches of the paired slot at
        [0, P) (chunk 1's `l64_spec.r_mtp_fill` rows) from half 0 to half 1, after half 0's fill and before half 1's
        (which recomputes the pooled keys over [:C])."""
        f = xh["flags"]
        lat, ik, ig, _ = self.mtp_pre["pools"]
        out = self._compiled("xfer_dsa", r_xfer_dsa)(lat, ik, ig, xh["slot"], xh["zero"], xh["n_p"], f["src"],
                                                     f["dst"], xh["P"])
        xh["outs"].append(out)
        self._throttle(pend, out)

    def _xhalf_pair(self, items) -> tuple | None:
        """The cross-half wavefront: (DP group pg, P = the chunk-1 length, slot) when `items` (the whole launch's
        list) holds a pair (a follow item at scheduler group 2 pg + 1 continuing the half-0 item at 2 pg), else None.
        At most one pair per step; chunk 1 starts at 0 and fills the step's chunk rows; two prefill halves running
        the split prefill regions with the FFN block's mHC in the attention region (the transfers sit between a
        layer's attention and FFN regions)."""
        fol = [v for v, it in enumerate(items) if it is not None and getattr(it, "follow", False)]
        if not fol:
            return None
        if self.halves != 2 or len(fol) != 1 or fol[0] % 2 != 1 or not (PREFILL_SPLIT and PREFILL_MHC_IN_ATTN):
            raise ValueError(f"cross-half wavefront: one follow item on a half-1 group per step, got groups {fol} "
                             f"(halves {self.halves})")
        v = fol[0]
        a, b = items[v - 1], items[v]
        if a is None or a.slot != b.slot or a.start != 0 or b.start != len(a.ids) or \
                len(a.ids) != self.ecfg.prefill_shape([(0, len(a.ids))])[0]:
            raise ValueError(f"cross-half wavefront: the follow item at group {v} does not continue group {v - 1}'s "
                             "full first chunk")
        return v // 2, len(a.ids), a.slot

    def _launch_head(self, streams, rows, pend: deque):
        vals, ids = self._compiled("head", r_head)(streams, self.w_head, rows)
        self._throttle(pend, vals)
        return self._compiled("combine", r_combine)(vals, ids)  # [world * n]: every rank's copy of its group's ids

    def collect(self, h: StepHandle) -> list:
        """Read a launched step's ids back. Prefill: per group the greedy token after its chunk (None = idle group);
        decode: per group the greedy next token of each of its rows (the latency layout's speculative iteration: ONE
        list, its committed tokens, for its row)."""
        if self.l64 is not None:
            if h.kind == "decode" and isinstance(h.keep, tuple) and h.keep[0] == "l64spec":
                toks = list(h.keep[1])  # host values, equal on every rank
                h.keep = None
                return [[toks] if n else [] for n in h.groups]
            if h.kind == "decode":
                toks = h.out.cpu().tolist()  # every rank holds the same ids (the latency head's combine), group order
                h.keep = None
                out, o = [], 0
                for n in h.groups:
                    out.append(toks[o:o + n])
                    o += n
                return out
            if self.halves > 1:
                return self._collect_prefill_split(h)
        per_group = h.out.cpu().view(self.world, h.n)[:: self.tp].tolist()  # [dp][n]
        h.keep = None
        if h.kind == "prefill":
            return [per_group[g][0] if h.groups[g] else None for g in range(self.dp)]
        return [per_group[g][: h.groups[g]] for g in range(self.dp)]

    def prefill_launch(self, items: list[PrefillItem | None]) -> StepHandle:
        """Enqueue one chunk per DP group (None = idle group); `collect` returns per group the greedy next token
        after the chunk's last token (meaningful when the chunk ends the prompt).

        The latency layout's prefill halves (ecfg.halves > 1): `items` holds one entry per scheduler group v of the
        launch (ecfg.pgroups = dp x halves; v = group v // halves of half v % halves) and every rank of the launch
        passes the same list. Each half prefills only its own groups' chunks (items[half::halves]); the step's shape
        (T, C) is the whole list's, as the scheduler plans it. A half with no chunk launches nothing (its collectives
        are the half's own TP / world groups); `collect` gathers both halves' ids over the launch's gloo world."""
        H = self.halves
        assert len(items) == self.dp * H, (len(items), self.dp, H)
        e = self.ecfg
        T, Cb = e.prefill_shape([(it.start, len(it.ids)) for it in items if it])
        shape = ("prefill", T, Cb)  # the step's shape (the scheduler's); a cross-half pair runs each half at its own
        pair = self._xhalf_pair(items)  # (DP group, chunk-1 length, slot) of a cross-half wavefront pair, or None
        groups = [it is not None for it in items]
        if self.l64 is not None:  # the latency layout re-takes these slots' state before decoding them
            src = self.__dict__.setdefault("_l64_src", {})
            for v, it in enumerate(items):
                if it is None:
                    continue
                if getattr(it, "follow", False):  # the request (group v - 1) now holds its state on half 1 (group v)
                    src[(v - 1, it.slot)] = v
                else:
                    self._l64_dirty.add((v, it.slot))
                    src.pop((v, it.slot), None)
        if H > 1:
            items = items[self.half::H]  # this half's groups, in group order
            if not any(it is not None for it in items):
                return StepHandle("prefill", None, 1, None, shape, groups, None)
            if pair is not None:  # a cross-half pair: each half at its own chunk's shape (the sequential steps')
                T, Cb = e.prefill_shape([(it.start, len(it.ids)) for it in items if it])
        mine = items[self.group]
        if mine is None:
            mine_ids, slot, start, n, base = [0] * T, 0, 0, 0, 0
        else:
            mine_ids, slot, start, n = list(mine.ids) + [0] * (T - len(mine.ids)), mine.slot, mine.start, len(mine.ids)
            base = int(getattr(mine, "base", 0) or 0)
        ids = self._i32(mine_ids)
        meta = {"slots": self._i32([slot]), "start": self._i32([start]), "n_valid": self._i32([n]), "B": 1, "T": T,
                "C": Cb, "slot0": self._i32([slot]), "start0": self._i32(start), "n0": self._i32(n)}
        if e.arena_tokens:  # AgentX stage 0: the chunk's request in the token arena (a chunk starts at a multiple of 4)
            assert start % 4 == 0 and base % (2048 * self.cp) == 0, (start, base, self.cp)
            meta.update(base=self._i32([self.abase(base)]), end=self._i32([self.last_pos(start, n, T)]))  # (plan 15)
        meta.update(self._prefill_keep(T, [len(it.ids) if it else 0 for it in items]))
        meta["own_rows"] = self._own_rows(T, Cb)
        xh = None
        if pair is not None:
            pg, P, pslot = pair
            xh = meta["xhalf"] = dict(lead=self.half == 0, flags=self._xhalf_flags(pg), slot=self._i32([pslot]),
                                      zero=self._i32([0]), n_p=self._i32([P]), P=P, outs=[])
        rows = self._i32([max(n - 1, 0)])
        pend = _Pend()
        pend.lag = PREFILL_LAG
        streams = self._compiled("embed", r_embed)(ids, self.w_head, self.cfg.hc_mult)
        self._throttle(pend, streams)
        streams = self._layers(streams, "prefill", meta, pend)
        if self.ecfg.mtp_fill:  # gpu-mtp plan 4 stage 3c: the MTP layer's caches over the chunk (engine/spec.py)
            from . import spec

            spec.mtp_fill(self, streams, mine, T, Cb, meta, pend)
        if self.mtp_pre is not None:  # the latency layout's MTP layer caches over the chunk (engine/l64_spec.py)
            from . import l64_spec

            if xh is not None and not xh["lead"]:
                self._xfer_mtp(xh, pend)
            l64_spec.mtp_fill(self, streams, mine, T, Cb, meta, pend)
            if xh is not None and xh["lead"]:
                self._xfer_mtp(xh, pend)
        out = self._launch_head(streams, rows, pend)
        return StepHandle("prefill", out, 1, (ids, meta, rows, pend), shape, groups, streams)

    # ------------------------------------------------------------------ the latency layout (decode_layout "l64")
    def _attach_l64(self, ck, spec: dict | None = None) -> None:
        """The 64-rank latency decode over every rank of the launch (engine/l64.py): this engine is prefill half
        `half` of `halves` (`world` ranks each); every rank of the launch builds its latency shard (the mHC weights
        shared with this engine's). Its pools come with `alloc_pools`. With `mtp_k` (1 row): the speculative loop
        (engine/l64_spec.py) and this half's share of the MTP layer for the prompt fill."""
        import torch.distributed as dist

        from .l64 import L64Decode

        e = self.ecfg
        assert not e.arena_tokens and not e.kda_snaps, "the latency layout serves the per-slot caches"
        assert len(e.decode_buckets) == 1, ("the latency layout's one row bucket", e.decode_buckets)
        assert e.mtp_k in (0, 3) and (not e.mtp_k or e.l64_rows == 1), \
            ("the latency layout's MTP: k = 3, one request", e.mtp_k, e.l64_rows)
        self.grank = dist.get_rank()
        self.halves = dist.get_world_size() // self.world  # the launch's prefill halves
        assert self.halves == e.halves and self.halves * self.world == dist.get_world_size(), \
            (dist.get_world_size(), self.world, e.halves)
        self.half = self.grank // self.world
        self.l64 = L64Decode(self.grank, dist.get_world_size(), slots=self._l64_slots(), cmax=e.cmax,
                             layers=self.layers, log=self.log, buckets=tuple(e.context_buckets),
                             hc={L: self.w[L]["hc"] for L in self.layers}, ck=ck, mtp_k=e.mtp_k)
        self.weight_bytes += sum(v for k, v in self.l64.bytes.items() if k != "pools")
        self._l64_dirty: set = set()  # (group, slot) prefilled since its last handoff to the latency layout
        self._l64_src: dict = {}  # (group, slot) -> the scheduler group whose half holds its state (cross-half pair)
        self._spec_new: set = set()  # latency slots handed off since their last speculative iteration
        if e.mtp_k:
            from . import l64_spec

            sp = spec or {}
            self.l64spec = l64_spec.SpecDriver(self.l64, accept=sp.get("mode", "real"), al=sp.get("al"))
            self.mtp_pre = l64_spec.load_prefill(self, ck)
            self.weight_bytes += _tree_bytes(self.mtp_pre["w"])
        self.log(f"latency decode attached: device bytes {self.l64.bytes}; engine weights {self.weight_bytes / 1e9:.2f} GB")

    def _collect_prefill_split(self, h: StepHandle) -> list:
        """The prefill halves: per scheduler group v the greedy token after its chunk (None = idle). Every rank of a
        half that launched reads its step's ids (the wait that keeps the step's inputs alive until it ran); rank 0 of
        each half contributes its groups' ids (+1, 0 = none) to a CPU all_reduce over the launch's gloo world, so every
        rank of both halves gets every group's id (the scheduler is replicated over the launch)."""
        import torch.distributed as dist

        if not h.need_ids:  # no one-token prompt ends in this step: wait for the step only
            if h.out is not None:
                h.out.cpu()
            h.keep = None
            return [None] * len(h.groups)
        vals = torch.zeros(len(h.groups), dtype=torch.int64)
        if h.out is not None:
            per_group = h.out.cpu().view(self.world, h.n)[:: self.tp].tolist()  # [dp][1] of this half
            if self.rank == 0:
                for g in range(self.dp):
                    v = g * self.halves + self.half
                    if h.groups[v]:
                        vals[v] = per_group[g][0] + 1
        h.keep = None
        dist.all_reduce(vals)
        return [int(vals[v]) - 1 if h.groups[v] else None for v in range(len(h.groups))]

    def _l64_slots(self) -> int:
        """The latency layout's pool slots: at 1 row (one request at a time) the engine's slot numbers; a multi-row
        profile one latency slot per (group, slot) of the prefill layout + scratch slot 0."""
        e = self.ecfg
        return e.slots if e.l64_rows == 1 else 1 + e.dp * (e.slots - 1)

    def l64_slot(self, g: int, slot: int) -> int:
        """The latency slot of scheduler group g's slot (g < pgroups; a wave of at most l64_rows <= dp requests uses
        groups 0..l64_rows-1, so the latency pools keep 1 + dp x (slots - 1) slots); scratch 0 stays 0."""
        if self.ecfg.l64_rows == 1 or slot == 0:
            return slot
        return 1 + g * (self.ecfg.slots - 1) + (slot - 1)

    def l64_decode_launch(self, batches, fed=None, pend: deque | None = None, src_rows=None,
                          prev=None) -> StepHandle:
        """One decode step of the latency layout for the rows of `batches` (per scheduler group lists, up to
        `ecfg.l64_rows` rows), flattened in group order and padded to the profile's row bucket. A row whose (group,
        slot) was prefilled since its last handoff first takes the request's state from the prefill layout into its
        latency slot (group g = group g // halves of the source half g % halves, ranks [half * world, (half + 1) *
        world)). fed: (1 row) the previous step's on-device id; prev + src_rows (multi-row pipelined launch): the
        tokens gathered on device from `prev`'s ids, src_rows[g][i] = the index of group g's row i in prev's group-g
        batch; else the rows' host tokens. Every rank of the launch calls it with the same batches."""
        rows = [(g, r) for g, b in enumerate(batches) for r in b]
        R = self.ecfg.l64_rows
        if not 1 <= len(rows) <= R:
            raise ValueError(f"the latency decode layout runs 1..{R} rows per step, got {len(rows)}")
        B, Cb = self.ecfg.decode_shape(R, max(r.pos for _, r in rows))  # B = R: the layout's one row bucket
        pend = deque() if pend is None else pend
        for g, row in rows:
            if (g, row.slot) in self._l64_dirty:
                self._l64_dirty.discard((g, row.slot))
                pools = {L: (self.lat[L], self.ik[L], self.ig[L], self.pk[L]) if self.cfg.is_dsa(L)
                         else (self.conv[L], self.ssm[L]) for L in self.layers}
                sv = self.__dict__.get("_l64_src", {}).get((g, row.slot), g)  # (a cross-half pair: half 1)
                half, pg = sv % self.halves, sv // self.halves  # the prefill half and its DP group holding the state
                self.l64.handoff(pools, half * self.world, pg, row.slot, self.l64_slot(g, row.slot), pend)
                if self.mtp_pre is not None:  # the MTP layer's prompt caches and h_{L-2}
                    self.l64.handoff_mtp(self.mtp_pre["pools"], self.mtp_pre["hb"], half * self.world, pg, row.slot,
                                         self.l64_slot(g, row.slot), pend)
                if self.l64spec is not None:
                    self._spec_new.add(self.l64_slot(g, row.slot))
        if self.l64spec is not None:  # one speculative iteration of the row's request
            return self._l64_spec_launch(batches, rows, B, Cb, pend)
        lrows = [(self.l64_slot(g, r.slot), r.pos) for g, r in rows]
        keep: list = []
        fb = None
        if R == 1:
            ids = fed if fed is not None else self._i32([rows[0][1].token])
        elif prev is not None:
            off, o = [], 0  # each group's first row in prev's flattened rows
            for n in prev.groups:
                off.append(o)
                o += n
            idx = tuple(off[g] + j for g in range(len(batches)) for j in src_rows[g]) + (R,) * (R - len(rows))
            fb = (prev.out, self._staged("l64_fb_idx", idx))
            ids = None
        else:
            ids = self._i32([r.token for _, r in rows] + [0] * (R - len(rows)))
        out_ids, ids = self.l64.launch_rows(ids, lrows, pend, keep=keep, fb=fb)
        return StepHandle("decode", out_ids, R, ("l64", ids, pend, keep, fb), ("decode", B, Cb),
                          [len(b) for b in batches], self.l64.last_streams)

    def _l64_spec_launch(self, batches, rows, B: int, Cb: int, pend: deque) -> StepHandle:
        """One speculative iteration of the row's request (`l64_spec.SpecDriver.step`: the next iteration launched,
        this one's committed tokens read back). A request starts its speculative state at its first decode step after
        the handoff (KDA slot j 0, the handed-off MTP caches); scratch slot 0 (warm-up, self-tests) restarts with zeroed
        MTP caches every step and runs the same launches. -> a handle whose `collect` returns the committed ids as ONE
        list for the row (the scheduler emits them in order)."""
        assert len(rows) == 1, len(rows)
        g, row = rows[0]
        ls = self.l64_slot(g, row.slot)
        p = row.pos + 1
        if ls in self._spec_new or ls == 0:
            self._spec_new.discard(ls)
            self.l64spec.start(ls, p, pend, reset_mtp=ls == 0)
        toks = self.l64spec.step(ls, p, int(row.token), pend)
        return StepHandle("decode", None, 1, ("l64spec", toks), ("decode", B, Cb), [len(b) for b in batches],
                          self.l64.last_streams)

    def decode_meta(self, rows, B: int, Cb: int) -> dict:
        """A plain decode step's region inputs for this group's rows (padded to B: slot 0, position 0, n_valid 0; with
        an arena, base 0 and one row per request)."""
        pad = B - len(rows)
        if KDA_SLOTS_CHECKED:  # issue 18: the precondition of the unclamped KDA slots
            check_kda_slots([r.slot for r in rows], self.ecfg.kda_slots)
        meta = {"slots": self._staged("slots", tuple(r.slot for r in rows) + (0,) * pad),
                "start": self._i32([r.pos for r in rows] + [0] * pad),
                "n_valid": self._staged("n_valid", (1,) * len(rows) + (0,) * pad), "B": B, "T": 1, "C": Cb}
        if self.ecfg.arena_tokens:
            meta["base"] = self._staged("base", tuple(self.abase(int(getattr(r, "base", 0) or 0)) for r in rows)
                                        + (self.abase(0),) * pad)
            meta["nrow"] = 1
        return meta

    def decode_launch(self, batches: list[list[DecodeRow]]) -> StepHandle:
        """Enqueue one decode step: per DP group a list of rows (one token each)."""
        if self.l64 is not None:
            return self.l64_decode_launch(batches)
        assert len(batches) == self.dp
        e = self.ecfg
        B, Cb = e.decode_shape(max(len(b) for b in batches), max((r.pos for b in batches for r in b), default=0))
        rows = batches[self.group]
        pad = B - len(rows)
        meta = self.decode_meta(rows, B, Cb)
        meta.update(self._decode_keep(B, [len(b) for b in batches]))
        ids = self._i32([r.token for r in rows] + [0] * pad)
        head_rows = self._staged("rows", tuple(range(B)))
        pend: deque = deque()
        streams = self._compiled("embed", r_embed)(ids, self.w_head, self.cfg.hc_mult)
        self._throttle(pend, streams)
        streams = self._layers(streams, "decode", meta, pend)
        out = self._launch_head(streams, head_rows, pend)
        return StepHandle("decode", out, B, (ids, meta, head_rows, pend), ("decode", B, Cb),
                          [len(b) for b in batches], streams)

    # ------------------------------------------------------------------ AgentX stage 1: prefix-cache ops
    OP_KINDS = ("copy", "snap", "restore")

    def run_ops(self, ops: list[list[tuple]], sync: bool = True) -> None:
        """Run the scheduler's prefix-cache ops (service/prefix_cache.py): ops[g] = group g's op list, in order. Every
        rank launches the same regions in the same order (round i: one launch per op kind present in any group's i-th
        op, in OP_KINDS order); a rank applies its own group's op, a group without that op copies scratch to scratch
        (arena page 0, KDA slot 0, snapshot slot 0). The regions hold no collective. Their inputs stay referenced until
        the launches have run (one wait on the last output at the end: ops are rare, an admission or a snapshot)."""
        assert len(ops) == self.dp, (len(ops), self.dp)
        keep, out, staged = [], None, False
        kda = [L for L in self.layers if L in self.sconv]
        for i in range(max((len(o) for o in ops), default=0)):
            here = {o[i][0] for o in ops if i < len(o)}
            mine = ops[self.group][i] if i < len(ops[self.group]) else None
            if mine is not None and mine[0] in HOST_KINDS:
                self._host_op(mine, kda)
                staged = staged or mine[0] in ("spill", "fill", "spill_snap", "fill_snap")
            for kind in self.OP_KINDS:
                if kind not in here:
                    continue
                mine = ops[self.group][i] if i < len(ops[self.group]) and ops[self.group][i][0] == kind else None
                if kind == "copy":
                    src, dst = cp_pages(getattr(self, "cp", 1), getattr(self, "tp_rank", 0), mine[1],
                                        mine[2]) if mine else ([], [])
                    assert len(src) == len(dst) <= COPY_PAGES, mine
                    src += [0] * (COPY_PAGES - len(src))
                    dst += [0] * (COPY_PAGES - len(dst))
                    lats = [self.lat[L] for L in self.layers if L in self.lat] + ([self.mpools[0]] if self.mpools else [])
                    pks = [self.pk[L] for L in self.layers if L in self.pk] + ([self.mpools[3]] if self.mpools else [])
                    a, b = self._i32(src), self._i32(dst)
                    out = self._compiled("page_copy", r_page_copy)(lats, pks, a, b)
                elif kind == "snap":
                    a, b = self._i32([mine[1] if mine else 0]), self._i32([mine[2] if mine else 0])
                    out = self._compiled("kda_snap", r_kda_copy)([self.conv[L] for L in kda], [self.ssm[L] for L in kda],
                                                                [self.sconv[L] for L in kda], [self.sssm[L] for L in kda],
                                                                a, b)
                else:
                    a, b = self._i32([mine[1] if mine else 0]), self._i32([mine[2] if mine else 0])
                    out = self._compiled("kda_restore", r_kda_copy)([self.sconv[L] for L in kda],
                                                                   [self.sssm[L] for L in kda],
                                                                   [self.conv[L] for L in kda], [self.ssm[L] for L in kda],
                                                                   a, b)
                keep.append((a, b, out))
        if out is not None:
            rt.wait(out)
        if staged:  # plan 2: hand the host tier's freed transients (53 MB staging / gather copies) back to the runtime
            rt.empty_cache()

    # ------------------------------------------------------------------ glm-agentx-uc-c32 plan 2: the host tier
    def _arena_lists(self):
        lats = [self.lat[L] for L in self.layers if L in self.lat] + ([self.mpools[0]] if self.mpools else [])
        pks = [self.pk[L] for L in self.layers if L in self.pk] + ([self.mpools[3]] if self.mpools else [])
        return lats, pks

    def _host_op(self, op, kda):
        """One host-tier op of this rank's group (service/prefix_cache.py "Host tier"): this rank's own stripes of
        the pages and its shard of the KDA snapshot, to / from its in-process host store `self.host` {hid: {chunk:
        (latent, pooled keys) | None, "snap": (conv, ssm)}}. The regions hold no collective, so only the group's ranks
        launch them. Spills read back synchronously (.cpu()): the pages / snapshot slot may be reused by the next op.
        Fills wait for their scatter before returning, so at most one chunk's device staging copy (53 MB at
        HOST_PAGES 2) is alive at a time (j10: a reload of many chunks kept every staged chunk alive until the end of
        run_ops and ran out of HBM, nrt_tensor_allocate status 4)."""
        if not hasattr(self, "host"):
            self.host = {}
        kind = op[0]
        if kind == "hdrop":
            self.host.pop(op[1], None)
            return None
        if kind in ("spill", "fill"):
            pages, _ = cp_pages(getattr(self, "cp", 1), getattr(self, "tp_rank", 0), op[3], op[3])
            assert len(pages) <= COPY_PAGES, op
            lats, pks = self._arena_lists()
            if kind == "spill":
                if not pages:
                    self.host.setdefault(op[1], {})[op[2]] = None
                    return None
                gl, gp = self._compiled("page_gather", r_page_gather)(lats, pks, self._i32(pages))
                self.host.setdefault(op[1], {})[op[2]] = (gl.cpu(), gp.cpu())
                return None
            chunk = self.host[op[1]][op[2]]
            assert (chunk is None) == (not pages) and (chunk is None or chunk[0].shape[1] == len(pages) * 2048), op
            if chunk is None:
                return None
            a, gl, gp = self._i32(pages), chunk[0].to(self.dev), chunk[1].to(self.dev)
            rt.wait(self._compiled("page_scatter", r_page_scatter)(lats, pks, a, gl, gp))
            return None
        convs, ssms = [self.sconv[L] for L in kda], [self.sssm[L] for L in kda]
        if kind == "spill_snap":
            gc_, gs_ = self._compiled("kda_gather", r_kda_gather)(convs, ssms, self._i32([op[2]]))
            self.host.setdefault(op[1], {})["snap"] = (gc_.cpu(), gs_.cpu())
            return None
        # host snapshot -> the request's KDA slot. Plan 8: read only, the entry is kept for later reloads (only "hdrop"
        # frees it): .to(dev) copies it, and the scatter writes the device pools only
        assert kind == "fill_snap", op
        hc, hs = self.host[op[1]]["snap"]
        a, gc_, gs_ = self._i32([op[2]]), hc.to(self.dev), hs.to(self.dev)
        rt.wait(self._compiled("kda_fill", r_kda_scatter)([self.conv[L] for L in kda], [self.ssm[L] for L in kda],
                                                          a, gc_, gs_))
        return None

    def host_unit_bytes(self) -> tuple[int, int]:
        """Plan 2: host bytes per rank of one physical arena page (every DSA layer + the MTP layer) and of one KDA
        snapshot (this rank's shards)."""
        lats, pks = self._arena_lists()
        P = 2048
        page = sum(t.element_size() * t.shape[-1] * P for t in lats) + sum(t.element_size() * t.shape[-1] * P // 4
                                                                           for t in pks)
        snap = sum(self.sconv[L][0].numel() * self.sconv[L].element_size() + self.sssm[L][0].numel()
                   * self.sssm[L].element_size() for L in self.sconv)
        return page, snap

    # ------------------------------------------------------------------ glm-agentx-uc-c32 plan 12: the P/D hand-off
    def _ring_lists(self):
        """The indexer key / gate rings of every arena layer, in `_arena_lists` order (DSA layers, then MTP)."""
        riks = [self.ik[L] for L in self.layers if L in self.lat] + ([self.mpools[1]] if self.mpools else [])
        rigs = [self.ig[L] for L in self.layers if L in self.lat] + ([self.mpools[2]] if self.mpools else [])
        return riks, rigs

    def handoff(self, max_pages: int = 2, sets: int = 3) -> HandoffXfer:
        """This rank's hand-off transport over its own pools (built once; staging allocated on the first import)."""
        x = getattr(self, "_handoff", None)
        if x is None:
            assert self.ecfg.arena_tokens, "the P/D hand-off moves arena pages: an arena (AgentX) profile"
            lats, pks = self._arena_lists()
            riks, rigs = self._ring_lists()
            kda = [L for L in self.layers if L in self.conv]
            x = self._handoff = HandoffXfer(self.dev, lats, pks, riks, rigs, [self.conv[L] for L in kda],
                                            [self.ssm[L] for L in kda], compile_fn=self._compiled,
                                            max_pages=max_pages, sets=sets)
        return x

    def export_begin(self, slc, pages: list[int], slot: int, gather_pages: int = 2, rid: int = 0):
        """A request's export on this rank (pd_handoff.Exporter) into its record slice `slc`: this rank's physical
        pages `pages` (ascending logical order: `cp_pages`), the rings and KDA state of request slot `slot` (KDA slot
        kslot(slot, 0) = slot). Call after the prefill step that wrote its last chunk was launched: executions retire
        in order, so the gathers read the final state."""
        from ...service import pd_handoff as H

        return H.Exporter(self.handoff(), slc, pages, slot, gather_pages=gather_pages, rid=rid)

    def export_piece(self, job, budget_s: float, upto: int | None = None, tick: int = 0) -> dict:
        """One time-boxed export piece of `job` between region launches (pd_handoff.Exporter.piece): launch its next
        gather, copy outputs launched at a tick <= upto (the last tick a waited region follows) into the record."""
        return job.piece(budget_s, upto=upto, tick=tick)

    def import_begin(self, slc, pages: list[int], slot: int, max_pages: int = 2):
        """A request's import on this rank (pd_handoff.Importer) from its record slice `slc` into this rank's physical
        pages `pages` and request slot `slot`."""
        from ...service import pd_handoff as H

        return H.Importer(self.handoff(), slc, pages, slot, max_pages=max_pages)

    def import_piece(self, job, stage: int, max_pages: int | None = None) -> dict:
        """One import piece of `job` into staging set `stage` (pd_handoff.Importer.piece), no wait: in the decode loop
        after spec_launch(n + 1) and before spec_read(n), stage = n."""
        return job.piece(stage, max_pages=max_pages)

    def prefill_step(self, items: list[PrefillItem | None]) -> list[int | None]:
        """One chunk per DP group (None = idle group), launched and read back (see `prefill_launch`)."""
        return self.collect(self.prefill_launch(items))

    def spec_launch(self, plan, prev=None):
        """gpu-mtp plan 4: one MTP k = 1 iteration (verify + device acceptance + MTP draft; engine/spec.py)."""
        from . import spec

        return spec.spec_launch(self, plan, prev)

    def spec_read(self, h) -> list:
        """gpu-mtp plan 4: a launched iteration's per-group, per-pair (a, tok0, tok1) (engine/spec.py)."""
        from . import spec

        return spec.spec_read(self, h)

    def decode_step(self, batches: list[list[DecodeRow]]) -> list[list[int]]:
        """Per DP group a list of rows (one token each). Returns per group the greedy next tokens."""
        return self.collect(self.decode_launch(batches))

    def last_pos(self, start: int, n: int, T: int) -> int:
        """glm-agentx-uc-c64 plan 15: the last position a row of a T-row prefill chunk of n valid rows at `start` takes in
        the DSA pool selection (`dsa.valid_end_pos`): the last valid row's. Every prefill step's graph takes it as an
        input tensor. Start-up test and bench (service/selftest_pad.py): `start + T - 1` gives the padded rows their former
        growing positions through the same graph."""
        from ..ops import dsa

        return dsa.valid_end(start, n)
