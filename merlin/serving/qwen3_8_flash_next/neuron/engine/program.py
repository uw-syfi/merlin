"""The step program: a flat list of stages (one per op or collective) grouped into compiled regions.

A stage is a pure function over a name -> value environment (tensors, weight dicts, state pools mutated in
place). The same stage list serves every region granularity; the granularity only decides where region
boundaries go:

  "op"     every stage is its own region (each op and each collective is one NEFF launch).
  "mixer"  one region per block: [PLE], [hc_mix + mixer + all-reduce + hc_combine], [hc_mix + MoE + collectives +
           hc_combine]; embed and final head regions.
  "layer"  one region per decoder layer (GDN layer incl. PLE), except QSA layers, which are always split into
           front (hc_mix + project/cache write/indexer/select) and back (attention + o_proj + all-reduce +
           combine + MoE block): the measured in-graph gather penalty (ops/qsa.md, QSAMixer2).
  "block"  cut only at the QSA front | back boundary: [embed .. L3 front], [L3 back .. L7 front], ...,
           [L47 back .. final head] (13 regions per full-model step).
  "block_front"  "block" plus a cut before every QSA front: [embed .. L3 attn mix], [L3 front], [L3 back .. L7
           attn mix], ... (25 regions per full-model step). The engine runs a verify step whose MoE rows are padded
           (PD_DECODE_8C's B10) at it: neuronx-cc fails NCC_INLA001 on a block region holding a QSA decode front and
           four fused-MoE launches at T = 256 (Engine.granularity_of).

Phases (`build_stages`): "prefill" = one request chunk of T tokens (per attention-DP group); "decode" = B requests
x L tokens (L = 1, or k+1 for an MTP verify step; rows are request-major b*L + j); "mtp_prefill" / "mtp_decode" =
the MTP draft layer over target hidden rows (mtp_decode first selects its hidden rows with `mtp.hrows`).

Collectives are in-graph torch.distributed._functional_collectives (traced into the NEFF) over two groups: the TP
group (contiguous `tp` ranks; attention / GDN / embed / lm_head) and the world (MoE experts, PLE table rows):
  dp_mode "replicate" (or dp == 1): MoE / PLE partials all-reduce over the world (tokens identical everywhere),
    except a sequence-parallel prefill of one TP group (`seq_parallel`; world == tp): the MoE all-gathers the
    ranks' row slices over the world (the chunk in row order) and reduce-scatters its partials back to the slices.
  dp_mode "split" (attention-DP): each TP group has its own tokens. MoE: all-gather the tokens over the world
    ("sliced": every TP rank contributes its 1/tp row slice, needs N % tp == 0; else "dup": the whole group batch,
    tp-fold duplicated), local experts on all gathered rows, reduce-scatter over the world back to the own slice
    (+ all-gather over the TP group when sliced). Padded rows (the rows of idle groups, a chunk's pad tail, a decode
    batch's padding requests; step input `moe_live` = 0.0, `moe_live_rows`) get no routed-expert work in any phase.
    PLE (ple_table "device"): the n-gram ids (int32)
    are all-gathered the same way, the local table rows gathered, and the partial embeddings reduce-scattered; with
    ple_table "host" the step input `ple_emb` already holds the group's rows (no PLE collective). The step's next ids are
    all-gathered over the world at the end so every rank (and the SPMD scheduler) sees every group's tokens.

Regions with the same canonical signature (stage kinds + names with layer ids renamed) share one compiled function
("template"): the 36 GDN layers trace and compile once per shape, not 36 times.
"""

from __future__ import annotations

import contextlib
import math
import re
import threading
import time
import types
import weakref
from collections import deque
from dataclasses import dataclass, field
from operator import is_ as _op_is
from operator import itemgetter as _itemgetter

import numpy as np
import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.engine import config as engine_cfg
from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
from merlin.serving.qwen3_8_flash_next.neuron.engine import launch_clock as _lc
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hc_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_esplit_pd
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_prefill_v2
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v2 as qsa_v2
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_prefill_v27 as qsa_v27
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.neuron.ops import rank_select as rsel_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import sampling as samp_ops


@dataclass
class Stage:
    name: str
    kind: str  # op kind (calibration key), e.g. "hc_mix", "gdn_prefill", "all_reduce"
    fn: object  # fn(env) -> None
    reads: tuple
    writes: tuple
    layer: object  # int | "mtp" | "embed" | "final"
    part: str  # "embed" | "ple" | "attn" | "mlp" | "final"
    seg: int = 0  # forced cut inside a layer (QSA front | back)


@dataclass
class Region:
    name: str
    stages: list
    inputs: tuple
    outputs: tuple
    fn: object = None
    kinds: tuple = field(default_factory=tuple)
    sig: tuple = ()
    template: str = ""  # name of the region whose compiled function this one reuses
    _has_collective: bool = field(init=False, repr=False, default=False)

    def __post_init__(self):
        self._has_collective = any(k in COLLECTIVE_KINDS for k in self.kinds)

    @property
    def has_collective(self) -> bool:
        return self._has_collective


COLLECTIVE_KINDS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")

# ------------------------------------------------------------------------------------------ collectives
_GROUPS: dict = {}


def set_group(group):
    """Single-group engines (the 4-layer slice): TP group == world."""
    set_groups(group, group)


def set_groups(tp_group, world_group, kv_group=None):
    _GROUPS["tp"] = tp_group
    _GROUPS["world"] = world_group
    if kv_group is not None:  # sharded QSA cache: the kv_shards contiguous ranks of one KV head
        _GROUPS["kv"] = kv_group


def _all_reduce(x, scope="tp"):
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(x, "sum", _GROUPS[scope])


def _all_gather(x, scope="tp"):
    import torch.distributed._functional_collectives as fc

    return fc.all_gather_tensor(x, 0, _GROUPS[scope])


def _all_to_all(x, scope="world"):
    """Equal splits along dim 0 (x.shape[0] divisible by the group size)."""
    import torch.distributed._functional_collectives as fc

    return fc.all_to_all_single(x, None, None, _GROUPS[scope])


def _reduce_scatter(x, scope="world"):
    import torch.distributed._functional_collectives as fc

    return fc.reduce_scatter_tensor(x, "sum", 0, _GROUPS[scope])


def _ag_kv(x):
    return _all_gather(x, "kv")


def _rs_kv(x):
    return _reduce_scatter(x, "kv")


def _a2a_kv(x):
    return _all_to_all(x, "kv")


def _ag_tp(x):
    return _all_gather(x, "tp")


def _qsa_o_proj(qw: dict):
    """Return `o_proj [H_out, H_in]` from a QSA weight dict (rebuilds `.t()` in-graph if popped to `o_proj_t`)."""
    return qw["o_proj"] if "o_proj" in qw else qw["o_proj_t"].t()


@dataclass(frozen=True)
class Layout:
    world: int
    tp: int
    split: bool  # attention-DP with per-group tokens
    pad: bool = False  # split DP: a group's n rows with n % tp != 0 are padded to a multiple of tp and sliced

    @property
    def dp(self) -> int:
        return self.world // self.tp

    def sliced(self, n: int) -> bool:
        return n % self.tp == 0

    def padded(self, n: int) -> bool:
        """A world gather of n rows per group pads them to `slice_rows(n)` and slices them over the TP group
        (EngineConfig.moe_pad_rows: PD_DECODE_8C's B10, 30 verify rows -> 32 per group, T = 256), instead of
        gathering every rank's copy ("dup": tp x the bytes, T = world n)."""
        return self.split and self.pad and n % self.tp != 0

    def slice_rows(self, n: int) -> int:
        """Rows per group of the world-gathered layout of n rows: n, or n padded to a multiple of tp."""
        return -(-n // self.tp) * self.tp if self.padded(n) else n


def layout_of(ecfg) -> Layout:
    return Layout(ecfg.world, ecfg.tp, ecfg.dp_mode == "split" and ecfg.world > ecfg.tp,
                  bool(getattr(ecfg, "moe_pad_rows", False)))


def seq_parallel(ecfg, phase: str) -> bool:
    """tp_collective "reduce_scatter_all_gather" token-shards the HC streams over the TP group (sequence parallel) in
    this phase. Split DP: every phase. One TP group (world == tp > 1, e.g. AGENTX_2CHIP's TP8 x DP1): the target
    prefill only, without MTP. Without it every rank runs the replicated HC mixes / combines on all T chunk rows (HC
    is ~2.3 us per row per mix on device at prefill, 96 mixes per step; ops/hyperconnection.md); with it each rank
    runs T / tp rows and the step trades its 2 all-reduces per layer for all-gather + reduce-scatter pairs of the
    same bytes. Decode keeps the all-reduce: a step has <= 16 rows, too few for the 2 extra collectives per layer."""
    if getattr(ecfg, "tp_collective", "all_reduce") != "reduce_scatter_all_gather":
        return False
    if layout_of(ecfg).split:
        return True
    return phase == "prefill" and ecfg.world == ecfg.tp > 1 and not getattr(ecfg, "mtp_k", 0)


# plan 165: the static input each EngineConfig.row_select mode's decode MoE row gather reads (the engine's env)
ROW_SELECT_INPUT = {"index": "tp_rank", "dma": "tp_index"}


def world_gather_rows(x, lay: Layout, tp_rank, tp_index=None):
    """Tokens of every TP group for a world-sharded op (split DP). x [N, ...] replicated within the TP group.
    Padded (`Layout.padded`): x gets slice_rows(N) - N zero rows (step input moe_live 0.0: the fused decode MoE's fill
    replaces them by a live row), then is sliced -> [dp * slice_rows(N)] group-major. The rank's slice: block tp_rank
    by index_select; with tp_index (plan 165, EngineConfig.row_select "dma": the engine's static per-rank [1, 1] int32
    block index) by `rank_select.rank_block` (dynamic-offset HBM -> HBM DMAs of the block): the same bits."""
    N = x.shape[0]
    if lay.padded(N):
        x = torch.cat([x, x.new_zeros(lay.slice_rows(N) - N, *x.shape[1:])], 0)
        N = x.shape[0]
    if lay.sliced(N):
        parts = x.reshape(lay.tp, N // lay.tp, *x.shape[1:])
        if tp_index is not None:
            part = rsel_ops.rank_block(parts, tp_index)
        else:
            part = parts.index_select(0, tp_rank)[0]
        return _all_gather(part, "world")  # [dp*N] group-major
    return _all_gather(x, "world")  # [world*N]: every rank's copy


def moe_live_rows(lay: Layout, live: list, T: int, unique: bool = False) -> torch.Tensor:
    """Step input `moe_live`: fp32 (CPU) 1.0 / 0.0 per MoE row of a forward with T rows per DP group (a prefill chunk,
    or decode B * L rows). live[g]: DP group g's real rows, its first n rows (int n), True = all T, False = none (an
    idle group). Every other row is padding: a chunk's tail past its tokens, a decode batch's padding requests, an
    idle group's rows. They get 0.0, so they get no routed-expert work and do not enter any expert's row count, block
    schedule or active list: the routed kernels' fp32 sum order for a real row (moe_gathered_fp8 assigns blocks to
    programs in expert order, moe_active_fp8_tkg active-list positions) then depends on the real rows only, not on
    the padded rows' values, which are computed from memory nobody owns (stale KV past seq_end, the NULL block that
    every non-owner shard writes, scratch slot 0) and change run to run (plan 49). Rows follow
    `world_gather_rows`: split DP, group-major T rows per group when sliced (T % tp == 0) or `unique` (the rows of a
    deduplicated decode world block, `dedup_rows`), group-major slice_rows(T) rows per group when padded, else tp
    copies of each group's T rows; without split DP the group's own T rows (live[0])."""
    n = [T if v is True else int(v) for v in live]  # False -> 0
    rows = [(torch.arange(lay.slice_rows(T)) < k).to(torch.float32) for k in n]  # padded: the pad rows are 0.0
    if not lay.split:
        return rows[0]
    if lay.sliced(T) or lay.padded(T) or unique:
        return torch.cat(rows)
    return torch.cat([r.repeat(lay.tp) for r in rows])


def moe_live_rows_np(lay: Layout, live: list, T: int, unique: bool = False) -> np.ndarray:
    """`moe_live_rows` built in numpy (plan 118's prepare patcher: no torch op per group), the same float32 bytes."""
    n = [T if v is True else int(v) for v in live]  # False -> 0
    S = lay.slice_rows(T)
    if not lay.split:
        out = np.zeros(S, dtype=np.float32)
        out[:max(0, min(n[0], S))] = 1.0
        return out
    reps = 1 if (lay.sliced(T) or lay.padded(T) or unique) else lay.tp
    out = np.zeros(len(n) * reps * S, dtype=np.float32)
    for g, k in enumerate(n):
        k = max(0, min(k, S))
        if k:
            for t in range(reps):
                o = (g * reps + t) * S
                out[o:o + k] = 1.0
    return out


def moe_live_windows(busy: list[list], Tw: int) -> torch.Tensor:
    """Step input `moe_live` of a varlen window step (EngineConfig.prefill_varlen "window"): busy[g][w] per DP group
    and window, the window's real row count n (its chunk's tokens; True: all Tw rows, False / None / 0: a pad window)
    -> 1.0 for those n world-gathered rows, 0.0 for the window's pad tail and for pad windows (plan 49, 5fa92dc: a
    padded row must not enter the expert schedule, or it regroups real rows' fp32 sums; moe_block's `live`). Every
    rank's sequence-parallel slice holds `W // tp` whole contiguous windows (`T % (tp * Tw) == 0`), so the world gather
    is strictly (group, window)-major."""
    rows = []
    for g in busy:
        for b in g:
            n = Tw if b is True else 0 if b in (False, None) else int(b)
            assert 0 <= n <= Tw, (n, Tw)
            rows += [1.0] * n + [0.0] * (Tw - n)
    return torch.tensor(rows, dtype=torch.float32)


# Per-group row counts N whose duplicated world gather ("dup": N % tp != 0) runs a deduplicated world block: measured
# at profile X decode B = 4 (128 gathered rows -> 16 unique rows, where routed_auto picks `active` over `einsum_all`).
DEDUP_ROWS = (4,)


def dedup_rows(lay: Layout, n: int) -> bool:
    """A world block over n rows per group runs on each group's unique rows (static on shapes): split DP, n in
    DEDUP_ROWS and not sliced, so `world_gather_rows` returned every rank's copy, [world * n] in world rank order."""
    return lay.split and n in DEDUP_ROWS and not lay.sliced(n) and not lay.padded(n)


def unique_rows(rows, n: int, lay: Layout):
    """[world * n, H] gathered copies -> [dp * n, H], the TP-rank-0 copy of each group. TP groups are contiguous
    ranks, so rows.view(dp, tp, n, H)[g, t] is TP rank t of group g; a group's tp copies are bitwise equal (its
    replicated streams)."""
    return rows.view(lay.dp, lay.tp, n, -1)[:, 0].reshape(lay.dp * n, -1)


def expand_rows(y, n: int, lay: Layout):
    """[dp * n, H] partial of the unique rows -> [world * n, H] in the gathered layout: every copy slot of group g
    carries the group's partial, so `world_scatter_rows` returns each rank its group's full sum, as without dedup."""
    return y.view(lay.dp, 1, n, -1).expand(lay.dp, lay.tp, n, y.shape[-1]).reshape(lay.world * n, -1)


def world_scatter_rows(y, n: int, lay: Layout):
    """Partial sums over the world of world_gather_rows' rows -> this group's n rows (full sum)."""
    r = _reduce_scatter(y, "world")
    if lay.padded(n):
        return _all_gather(r, "tp")[:n]
    if lay.sliced(n):
        return _all_gather(r, "tp")
    return r


def a2a_capacity(S: int, world: int, cf: float, k: int = 10) -> int:
    """Rows a rank sends to each destination rank: S (exact: a token goes to a rank at most once) or, with a
    capacity factor cf > 0, min(S, ceil(cf * S * k / world)) (tokens beyond it are dropped for that rank)."""
    if cf <= 0:
        return S
    return max(1, min(S, -(-int(cf * S * k) // world)))


def a2a_dispatch(part, gate_w, expert_start_unused, n_local: int, world: int, cap: int, router_fn):
    """part [S, H] (this rank's token slice) -> send rows [world*cap, H], routing [world*cap, 2k] fp32
    (top-k weights | global ids), send_idx [world*cap] (token row per slot, S = empty)."""
    S, H = part.shape
    tw, tid, _ = router_fn(part, gate_w)
    k = tid.shape[-1]
    dest = tid // n_local  # [S, k] destination rank of every selected expert
    ranks = torch.arange(world, device=part.device)
    mask = (dest[:, :, None] == ranks[None, None, :]).any(dim=1)  # [S, W]
    pos = torch.cumsum(mask.to(torch.int32), dim=0) - 1  # [S, W] slot of token s at rank d
    keep = mask & (pos < cap)
    flat = ranks[None, :] * cap + pos  # [S, W]
    dump = world * cap
    flat = torch.where(keep, flat, torch.full_like(flat, dump))
    rows = torch.arange(S, device=part.device, dtype=torch.int64)[:, None].expand(S, world)
    send_idx = torch.full((world * cap + 1,), S, dtype=torch.int64, device=part.device)
    send_idx = send_idx.index_put((flat.reshape(-1).long(),), rows.reshape(-1))[: world * cap]
    xpad = torch.cat([part, torch.zeros_like(part[:1])], 0)
    xs = xpad.index_select(0, send_idx)
    rr = torch.cat([tw.float(), tid.float()], dim=-1)  # ids < 512: exact in fp32
    rpad = torch.cat([rr, torch.cat([torch.zeros_like(rr[:1, :k]), torch.full_like(rr[:1, k:], -1.0)], -1)], 0)
    return xs, rpad.index_select(0, send_idx), send_idx


def a2a_combine(y_back, send_idx, S: int):
    """y_back [world*cap, H] (partials returned by every destination) -> [S, H] summed per token."""
    out = torch.zeros(S + 1, y_back.shape[-1], dtype=torch.float32, device=y_back.device)
    out = out.index_add(0, send_idx, y_back.float())
    return out[:S]


# ------------------------------------------------------------------------------------------ stage builders
def _gemma_norm(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(x.dtype)


class _Builder:
    def __init__(self, ecfg, cfg, phase: str, L: int = 1, split_back: bool = False, block_stride: int = 4,
                 front_only: bool = False):
        self.ecfg, self.cfg, self.phase, self.L = ecfg, cfg, phase, L
        self.block_stride = int(block_stride)
        self.front_only = bool(front_only)
        self.lay = layout_of(ecfg)
        self.imp = ecfg.impls
        self.st: list[Stage] = []
        self.mix_fn = hc_ops.IMPLS["hc_mix"][self.imp["hc_mix"]]
        # hc_mix "nki_fused" / "nki_fused_v3" (hc_ops.NKI_LAYOUTS): every HC combine is fused into the HC mix that
        # consumes its streams (the combine+mix kernel): attn combine + mlp mix inside a layer, and a layer's mlp
        # combine + the next layer's attn mix when no PLE block sits between them. `pending` holds a deferred mlp
        # combine (streams, block out, inj, out name, layer, part, seg) until its consumer is known.
        self.fuse = self.imp["hc_mix"] in hc_ops.NKI_LAYOUTS
        self.pending = None
        # "prefill"-like phases have one chunk per group; "decode"-like have rows = B*L
        self.pre = phase in ("prefill", "mtp_prefill")
        # Sequence parallel (`seq_parallel`): the HC streams are token-sharded over the TP group between mixers (each
        # rank holds rows [t*N/tp, (t+1)*N/tp)); the mixer input is all-gathered, its partial output reduce-scattered.
        # Applies when N % tp == 0, else all-reduce (N = rows).
        self.rsag = seq_parallel(ecfg, phase)
        self.spr = ["positions", "tp_rank"] if self.rsag else []
        self.sharded = getattr(ecfg, "kv_shards", 1) > 1  # QSA cache stored once per TP group (qsa_sharded)
        self.comp_slot = bool(not self.pre and qsa_sh._FPD.comp_slot_enabled(ecfg))
        self.sample_k = getattr(ecfg, "sample_k", 0)      # exact on-device sampling in the target head
        # varlen window prefill (EngineConfig.prefill_varlen "window"): rows per window, 0 = one chunk per group; the
        # P/D prefill's MTP step (pd_mtp) runs the same windows
        self.win = ecfg.prefill_window if (self.pre and getattr(ecfg, "prefill_varlen", "off") == "window") else 0
        # prefill MoE (all-gather dispatch): moe_shared with `own_rows` (plan 52) runs the whole shared expert on the
        # rank's own rows after the reduce-scatter, the routed output reaching the reduce-scatter in BF16 (no fp32
        # round trip); at "op" granularity with the FP8 gathered routed path the block is cut into its pieces
        # (router / mapping / experts / combine / shared / epilogue: one region each, the attribution profile)
        self.moe_own = getattr(moe_ops.IMPLS["shared_expert"][self.imp["moe_shared"]], "own_rows", False)
        # contiguous row groups of a world-gathered MoE block, each with its live rows first (fused decode MoE's
        # padded-row fill, decode_pd.fill_padded): the DP groups (split DP), else the one group
        self.moe_groups = self.lay.dp if self.lay.split else 1
        # plan 165 (EngineConfig.row_select): the decode-like phases' MoE world row gather takes the rank's quarter by
        # rank_select.rank_block on the static input tp_index ("dma") instead of index_select(0, tp_rank) ("index"; the
        # prefill-like phases always)
        self.row_sel = "index" if self.pre else getattr(ecfg, "row_select", "index")
        # Hoist step-constant v2g fill_index_dev(moe_live, moe_groups) once per decode forward instead of 48x/step
        self.v2g_fidx = bool(
            phase == "decode"
            and decode_pd.uses_v2g(ecfg)
            and not (self.lay.split and getattr(ecfg, "moe_dispatch", "all_gather") == "all_to_all")
        )
        self.moe_split = (self.pre and ecfg.granularity_for(phase) == "op"
                          and (self.imp["moe_routed"] in ("fp8", "fp8_gathered")
                               or getattr(moe_ops.IMPLS["routed_experts"].get(self.imp["moe_routed"]), "wstat_variant",
                                          None) is not None))
        # likewise the sharded window prefill front (one prefill bucket): per window projection + cache write / K_S
        # scores / fused selection (qsa_sharded.prefill_front_*), then the concatenation. Same ops in the same order,
        # so the stage list built at "op" also serves the coarser granularities (Engine.set_granularity) unchanged.
        self.front_split = (self.win and self.sharded and ecfg.granularity_for(phase) == "op"
                            and len(ecfg.prefill_buckets) == 1
                            and qsa_sh.front_split_ok(self.imp["qsa_select"], self.imp["qsa_scores"]))
        # qsa_front "kv_once": the window fronts defer their k / v writes to ONE write for the chunk (qsa_sh.write_kv)
        self.kv_once = bool(self.win and self.sharded and self.imp.get("qsa_front", "window") == "kv_once")
        # production hybrid V2.7 QSA prefill (ops/qsa_prefill_v27.py): fused qkv_idx_proj + dynamic p2 K_SA_V27 +
        # fast 16k masked_chunk + V2.6 TR=10 union + zero-copy a2a merge+gate (never split_back)
        self.v27_front = bool(self.win and self.sharded and self.imp.get("qsa_front", "window") == "chunk_v27")
        self.v27_back = bool(self.win and self.sharded and self.imp.get("qsa_back", "window") == "chunk_v27")
        # plan 104: the V2.7 union back splits K_PREP_V2 between the two TP ranks of a kv_shard (each the fast pass on
        # its KV head's half of the windows, one TP all-gather of the rows K_PLAN_V2 reads, the exact fallback re-run
        # on both ranks: qsa_v2.union_prep_pair_trim). The back then reads tp_rank
        self.prep_pair = bool(self.v27_back and qsa_v2.prep_pair_active(ecfg))
        # plan 106 (impl qsa_front_split "rank"; default "off"): the decode verify front's K_F on the KV head's half of
        # the rows + one TP all-gather (qsa_decode_front_pd.front_select split; its own row counts only), reads tp_rank
        self.front_rs = bool(not self.pre and self.sharded and self.comp_slot
                             and self.imp.get("qsa_decode_scores") == "fused_pd_v4"
                             and qsa_sh._FPD.ranksplit_active(ecfg))
        # plan 60's split back (the stage list of a context bucket the union back serves in two key halves,
        # qsa_sh.union_pd_split; the engine's key ("prefill", 1, "h2")): per window a region per key half
        # (back_split_stages)
        self.split_back = bool(split_back)
        if self.split_back:
            assert (self.win and self.sharded and self.imp.get("qsa_prefill_attn") == "union_pd"
                    and ecfg.granularity_for(phase) != "step"), \
                "split back: sharded window prefill, impl qsa_prefill_attn union_pd, a granularity that cuts regions"

    # ---- sequence-parallel helpers (identity / all-reduce when SP is off for this shape)
    def sp(self, env) -> bool:
        return self.rsag and env["positions"].shape[0] % self.lay.tp == 0

    def tp_reduce(self, env, y):
        return _reduce_scatter(y, "tp") if self.sp(env) else _all_reduce(y)

    def tp_full(self, env, x):
        return _all_gather(x, "tp") if self.sp(env) else x

    def my_slice(self, env, x):
        if not self.sp(env):
            return x
        return x.reshape(self.lay.tp, x.shape[0] // self.lay.tp, *x.shape[1:]).index_select(0, env["tp_rank"])[0]

    def pad_rows(self) -> bool:
        """Plan 62 (g): the window prefill's union backs mask their pad rows (EngineConfig.union_pad_rows, the 200M
        prefill pools'): the window back with qsa_prefill_attn "union_pd", one-pass and at the split bucket, and the
        V2.7 back (qsa_back "chunk_v27"). Other backs keep their calls (only the union kernels read seq_end)."""
        return bool(self.win and getattr(self.ecfg, "union_pad_rows", False)
                    and (self.imp.get("qsa_prefill_attn") in ("union_pd", "union_v27") or self.v27_back))

    def windows(self, env):
        """Varlen window prefill: [(w, row slice of window w)] over the step's T rows (static on shapes); per-window
        step inputs: slot / n_valid / seq_end / last_row [W], block_table [W, C / (32 kv_shards)]."""
        T, Tw = env["positions"].shape[0], self.win
        assert T % Tw == 0, (T, Tw)
        return [(w, slice(w * Tw, (w + 1) * Tw)) for w in range(T // Tw)]

    def add(self, name, kind, fn, reads, writes, layer, part, seg=0):
        self.st.append(Stage(name, kind, fn, tuple(reads), tuple(writes), layer, part, seg))

    # ---- MoE-style world collectives (replicate: all-reduce; split: gather / scatter)
    def world_block(self, name, x_name, out_name, compute, kind, reads, layer, part, seg=0, x_slice=False,
                    dedup=False, stages=None, tail=False, gather=True, row_sel="index"):
        """compute(env, rows) -> partial [M, H]; result (summed over the world) -> env[out_name] [N, H]. stages
        (split DP / sequence parallel only, no dedup): [(suffix, kind, fn(env), reads, writes)] in place of compute,
        reading env[f"{name}.rows"] and ending with env[f"{name}.part"] (one region each at "op" granularity).
        x_slice: x is already this rank's token slice (sequence parallel) -> plain world all-gather / reduce-scatter
        and the result stays a slice. dedup: when the gather duplicated the rows (N in DEDUP_ROWS, see
        `dedup_rows`), compute runs on each group's unique rows and its partial is expanded back. tail (x_slice with
        sequence parallelism only): the partial is in the chunk-tail layout (`moe_esplit.out_layout`: each rank's
        rows, then tail rows, world chunks of equal size), reduce-scattered whole; the rank keeps its chunk's first
        rows. gather=False (with stages): the stages hold the block's all-gather themselves (plan 72's FP8 dispatch
        gathers K1 v2's payload after the route records), no "{name}.ag" stage here. row_sel (plan 165, the decode
        MoE block under EngineConfig.row_select): the split gather's slice by `rank_select.rank_block` on the static
        input tp_index ("dma"), read in place of tp_rank, instead of index_select(0, tp_rank) ("index")."""
        lay = self.lay
        if not lay.split and not (x_slice and self.rsag):
            self.add(f"{name}", kind, lambda env: env.__setitem__(f"{name}.part", compute(env, env[x_name])),
                     [x_name] + reads, [f"{name}.part"], layer, part, seg)
            self.add(f"{name}.ar", "all_reduce",
                     lambda env: env.__setitem__(out_name, _all_reduce(env[f"{name}.part"], "world")),
                     [f"{name}.part"], [out_name], layer, part, seg)
            return
        # split DP, or one TP group (world == tp) with a sequence-parallel x: the world gather of the slices is the
        # chunk in row order, the reduce-scatter returns each rank its own slice of the summed partials
        def gather_rows(env):
            if x_slice and self.sp(env):
                env[f"{name}.rows"] = _all_gather(env[x_name], "world")
            elif lay.split and row_sel == "dma":
                env[f"{name}.rows"] = world_gather_rows(env[x_name], lay, None, tp_index=env["tp_index"])
            elif lay.split:
                env[f"{name}.rows"] = world_gather_rows(env[x_name], lay, env["tp_rank"])
            else:
                env[f"{name}.rows"] = env[x_name]

        if gather or stages is None:
            self.add(f"{name}.ag", "all_gather", gather_rows, [x_name, ROW_SELECT_INPUT[row_sel]] + self.spr,
                     [f"{name}.rows"], layer, part, seg)
        if stages is not None:
            assert not dedup, name
            for suffix, k, fn, rd, wr in stages:
                self.add(f"{name}.{suffix}", k, fn, rd, wr, layer, part, seg)
        else:
            self._world_compute(name, x_name, compute, kind, reads, layer, part, seg, x_slice, dedup)

        def scatter(env):
            if x_slice and self.sp(env):
                y = _reduce_scatter(env[f"{name}.part"], "world")
                env[out_name] = y[:env[x_name].shape[0]] if tail else y
            elif tail:
                raise AssertionError(f"{name}: the chunk-tail scatter needs the sequence-parallel world gather")
            elif lay.split:
                env[out_name] = world_scatter_rows(env[f"{name}.part"], env[x_name].shape[0], lay)
            else:
                env[out_name] = _all_reduce(env[f"{name}.part"], "world")

        self.add(f"{name}.rs", "reduce_scatter", scatter, [f"{name}.part", x_name] + self.spr, [out_name], layer,
                 part, seg)

    def _world_compute(self, name, x_name, compute, kind, reads, layer, part, seg, x_slice, dedup):
        lay = self.lay

        def make_run(compute):
            def run(env):
                rows = env[f"{name}.rows"]
                n = env[x_name].shape[0] if dedup else 0  # x_name is a declared read only with dedup
                if dedup and not (x_slice and self.sp(env)) and dedup_rows(lay, n):
                    env[f"{name}.part"] = expand_rows(compute(env, unique_rows(rows, n, lay)), n, lay)
                else:
                    env[f"{name}.part"] = compute(env, rows)

            if hasattr(compute, "with_prefix"):  # `_renamed` (a later MTP pass) rebuilds it for its prefix
                run.with_prefix = lambda prefix: make_run(compute.with_prefix(prefix))
            return run

        self.add(f"{name}", kind, make_run(compute), [f"{name}.rows"] + reads + ([x_name] + self.spr if dedup else []),
                 [f"{name}.part"], layer, part, seg)

    def front_stages(self, L, i):
        """The sharded window prefill front as stages (front_split), in the front's order: per window w
        `qsa_sh.prefill_front_proj` (q, gate, q_idx; owner-only cache write), `prefill_front_scores` (K_S over the
        context it just wrote), `prefill_front_select` (K_A / K_B / K_C and their collectives), then one stage that
        concatenates the windows' outputs into the front's q, gate, groups, valid. Window w's stages read and write
        names suffixed .w{w}: their templates are per window (the window index is in the stage functions)."""
        Tw, W = self.win, max(self.ecfg.prefill_buckets) // self.win
        cache, bt = f"qsa_cache.{L}", "block_table"
        for w in range(W):
            rs = slice(w * Tw, (w + 1) * Tw)
            qn, gn, xn, sn, grn, vn = (f"{L}.{k}.w{w}" for k in ("q", "gate", "qidx", "qsc", "groups", "valid"))

            kvn = [f"{L}.{k}.w{w}" for k in ("kvslots", "k", "v")] if self.kv_once else []

            def proj(env, w=w, rs=rs, qn=qn, gn=gn, xn=xn, kvn=kvn):
                assert env["positions"].shape[0] == W * Tw, (env["positions"].shape, W, Tw)
                out = qsa_sh.prefill_front_proj(
                    env[f"{L}.ax"][rs], env[f"w.{L}.qsa"], env[cache], env["rope_tab"], env["positions"][rs],
                    env["seq_end"][w:w + 1], env[bt][w], env["kv_shard"], defer_kv=self.kv_once)
                env[qn], env[gn], env[xn] = out[:3]
                for n, t in zip(kvn, out[3] if kvn else ()):
                    env[n] = t

            def scores(env, w=w, xn=xn, sn=sn):
                env[sn] = qsa_sh.prefill_front_scores(env[xn], env[cache], env[bt][w])

            def select(env, w=w, rs=rs, sn=sn, grn=grn, vn=vn):
                env[grn], env[vn] = qsa_sh.prefill_front_select(env[sn], env["positions"][rs], env[bt][w],
                                                                env["kv_shard"], env["tp_rank"], ag=_ag_kv, ag_tp=_ag_tp,
                                                                select_impl=self.imp["qsa_select"])

            self.add(f"{L}.qsa_proj.w{w}", "qsa_proj", proj, [f"{L}.ax", f"w.{L}.qsa", cache, "rope_tab", "positions",
                                                               "seq_end", bt, "kv_shard"], [qn, gn, xn] + kvn, i,
                     "attn", 0)
            self.add(f"{L}.qsa_scores.w{w}", "qsa_scores", scores, [xn, cache, bt], [sn], i, "attn", 0)
            self.add(f"{L}.qsa_select.w{w}", "qsa_select", select, [sn, "positions", bt, "kv_shard", "tp_rank"],
                     [grn, vn], i, "attn", 0)
        parts = {k: [f"{L}.{k}.w{w}" for w in range(W)] for k in ("q", "gate", "groups", "valid")}
        if self.kv_once:  # the windows' k / v: one write per pool for the chunk (after every window's front)
            kvs = [[f"{L}.{k}.w{w}" for k in ("kvslots", "k", "v")] for w in range(W)]

            def kv(env):
                qsa_sh.write_kv(env[cache], [tuple(env[n] for n in names) for names in kvs])
                env[f"{L}.kvdone"] = env[kvs[0][0]][:1] * 0  # orders the write before the concatenation

            self.add(f"{L}.qsa_kv", "qsa_kv", kv, [n for v in kvs for n in v] + [cache], [f"{L}.kvdone"], i, "attn", 0)

        def cat(env):
            for k, names in parts.items():
                env[f"{L}.{k}"] = torch.cat([env[n] for n in names], 0 if k in ("q", "gate") else 1)

        self.add(f"{L}.qsa_cat", "qsa_cat", cat, [n for v in parts.values() for n in v]
                 + ([f"{L}.kvdone"] if self.kv_once else []), [f"{L}.{k}" for k in parts], i, "attn", 0)

    def back_split_stages(self, L, i, qa) -> int:
        """Plan 60's split back of the sharded window prefill (`split_back`): per window w two stages, each a region
        at every granularity (kind *_back: a block cut; a seg of its own: the layer / mixer cuts; "op": every stage),
        `qsa_sh.prefill_back_h0` (the KV head's q and key half 0's union kernels -> {L}.q12 / o0 / m0 / l0.w{w}) then
        `qsa_sh.prefill_back_h1` (key half 1's kernels, the exact join, the cross-shard merge and o_proj ->
        {L}.ay.w{w}); the last window's also concatenates the windows' outputs into {L}.ay_part, `prefill_back`'s
        per-window output. One union kernel set per region: two sets at identical shapes in one region (one NEFF)
        share storage (j231 / j235). Window w's stages read and write names suffixed .w{w}: their templates are per
        window. Returns the last stage's seg (the layer's following stages join its region)."""
        Tw, W = self.win, max(self.ecfg.prefill_buckets) // self.win
        cache, bt = f"qsa_cache.{L}", "block_table"
        ys = [f"{L}.ay.w{w}" for w in range(W)]
        seg = 1
        for w in range(W):
            rs = slice(w * Tw, (w + 1) * Tw)
            hn = [f"{L}.{k}.w{w}" for k in ("q12", "o0", "m0", "l0")]
            last = w == W - 1

            pad = self.pad_rows()  # plan 62 (g): both halves mask the window's pad rows
            se = ["seq_end"] if pad else []

            def h0(env, w=w, rs=rs, hn=hn, pad=pad):
                assert env["positions"].shape[0] == W * Tw, (env["positions"].shape, W, Tw)
                outs = qsa_sh.prefill_back_h0(env[f"{L}.q"][rs], env[f"{L}.groups"][:, rs], env[cache],
                                              env["positions"][rs], env[bt][w], env["kv_shard"], ag=_ag_kv,
                                              **({"seq_end": env["seq_end"][w:w + 1]} if pad else {}))
                for n, t in zip(hn, outs):
                    env[n] = t

            def h1(env, w=w, rs=rs, hn=hn, last=last, pad=pad):
                env[ys[w]] = qsa_sh.prefill_back_h1(
                    *(env[n] for n in hn), env[f"{L}.gate"][rs], env[f"{L}.groups"][:, rs], env[cache],
                    env["positions"][rs], env[bt][w], env["kv_shard"], _qsa_o_proj(env[f"w.{L}.qsa"]), ag=_ag_kv,
                    rs=_rs_kv, **({"seq_end": env["seq_end"][w:w + 1]} if pad else {}))
                if last:
                    env[f"{L}.ay_part"] = torch.cat([env[n] for n in ys], 0)

            self.add(f"{L}.qsa_back_h0.w{w}", f"qsa_{qa}_back", h0,
                     [f"{L}.q", f"{L}.groups", cache, "positions", bt, "kv_shard"] + se, hn, i, "attn", seg)
            self.add(f"{L}.qsa_back_h1.w{w}", f"qsa_{qa}_back", h1,
                     hn + [f"{L}.gate", f"{L}.groups", cache, "positions", bt, "kv_shard", f"w.{L}.qsa"]
                     + (ys[:-1] if last else []) + se, [ys[w]] + ([f"{L}.ay_part"] if last else []), i, "attn",
                     seg + 1)
            seg += 2
        return seg - 1

    def front_v27_stages(self, L, i):
        """Production Hybrid V2.7 chunk front as stages (front_split with qsa_front='chunk_v27'):
        1. `qsa_proj`: fused `Q.qsa_and_indexer_project` over packed `qkv_idx_proj` + one `write_kv` / `compress_write`.
        2. `qsa_select`: hybrid `K_SA_V27` (`C >= 65k`) / `K_SA_V2` (`C = 16k`) + `ag_kv` + `K_B2_EMIT_V2` + `ag_tp`."""
        Tw, W = self.win, max(self.ecfg.prefill_buckets) // self.win
        cache, bt = f"qsa_cache.{L}", "block_table"
        qn, gn, xn = (f"{L}.{k}" for k in ("q", "gate", "qidx"))

        def proj(env):
            assert env["positions"].shape[0] == W * Tw, (env["positions"].shape, W, Tw)
            env[qn], env[gn], env[xn] = qsa_v27.prefill_front_v27_proj(
                env[f"{L}.ax"], env[f"w.{L}.qsa"], env[cache], env["rope_tab"], env["positions"], env["seq_end"],
                env[bt], env["kv_shard"], window=Tw)

        def select(env):
            env[f"{L}.groups"], env[f"{L}.valid"] = qsa_v27.prefill_front_v27_select(
                env[xn], env[cache], env["positions"], env["seq_end"], env[bt], env["kv_shard"], env["tp_rank"],
                ag=_ag_kv, ag_tp=_ag_tp, window=Tw)

        self.add(f"{L}.qsa_proj", "qsa_proj", proj, [f"{L}.ax", f"w.{L}.qsa", cache, "rope_tab", "positions", "seq_end",
                                                     bt, "kv_shard"], [qn, gn, xn], i, "attn", 0)
        self.add(f"{L}.qsa_select", "qsa_select", select, [xn, cache, "positions", "seq_end", bt, "kv_shard",
                                                           "tp_rank"], [f"{L}.groups", f"{L}.valid"], i, "attn", 0)

    def esplit_pd_stages(self, L, n, w_name, x8=False):
        """moe_routed "fp8_esplit_pd" (ops/moe_esplit_pd.py), exchange (a): K1 on the rank's own rows -> the records'
        world all-gather (weights x moe_live) -> K2's esplit tables -> es_dr on the gathered rows (the chunk-tail
        partial [T + 256, H] BF16 that world_block(tail=True) reduce-scatters whole).
        x8 ("fp8_esplit_pd8", plan 72): K1 v2 also writes the own rows' FP8 payload; the records' all-gather first,
        then the payload's (stage "ag": world_block(gather=False)), K2 v2 on the records (free to run under the
        payload's gather), es_dr8 on the gathered payload. The same bytes out."""
        x_name, world = f"{L}.mx", self.ecfg.world
        tn = [f"{n}.es_{k}" for k in moe_esplit_pd.TABLES]
        if x8:
            def router8(env):
                assert self.sp(env), "fp8_esplit_pd8: the world gather of sequence-parallel slices"
                env[f"{n}.rec_own"], env[f"{n}.pay_own"] = moe_esplit_pd.route8(env[x_name], env[w_name])

            def rec_ag8(env):
                env[f"{n}.rec_g"] = _all_gather(env[f"{n}.rec_own"], "world")
                env[f"{n}.rec"] = moe_esplit_pd.live_records(env[f"{n}.rec_g"], env["moe_live"])

            def pay_ag(env):  # after the records' gather (moe_esplit_pd.after_records): K2 v2 runs under this one
                env[f"{n}.rows8"] = _all_gather(moe_esplit_pd.after_records(env[f"{n}.pay_own"], env[f"{n}.rec_g"]),
                                                "world")

            def mapping8(env):
                for k, t in zip(tn, moe_esplit_pd.tables8(env[f"{n}.rec"], env[w_name], world)):
                    env[k] = t

            def experts8(env):
                env[f"{n}.part"] = moe_esplit_pd.experts8(env[f"{n}.rows8"], env[w_name], [env[k] for k in tn])

            return [("router", "moe_router", router8, [x_name, w_name] + self.spr, [f"{n}.rec_own", f"{n}.pay_own"]),
                    ("rec_ag", "all_gather", rec_ag8, [f"{n}.rec_own", "moe_live"], [f"{n}.rec_g", f"{n}.rec"]),
                    ("ag", "all_gather", pay_ag, [f"{n}.pay_own", f"{n}.rec_g"], [f"{n}.rows8"]),
                    ("map", "moe_map", mapping8, [f"{n}.rec", w_name], tn),
                    ("experts", "moe_experts", experts8, [f"{n}.rows8", w_name] + tn, [f"{n}.part"])]

        def router(env):
            assert self.sp(env), "fp8_esplit_pd: the world gather of sequence-parallel slices"
            env[f"{n}.rec_own"] = moe_esplit_pd.route(env[x_name], env[w_name])

        def rec_ag(env):
            env[f"{n}.rec"] = moe_esplit_pd.live_records(_all_gather(env[f"{n}.rec_own"], "world"), env["moe_live"])

        def mapping(env):
            for k, t in zip(tn, moe_esplit_pd.tables(env[f"{n}.rec"], env[w_name], world)):
                env[k] = t

        def experts(env):
            env[f"{n}.part"] = moe_esplit_pd.experts(env[f"{n}.rows"], env[w_name], [env[k] for k in tn])

        return [("router", "moe_router", router, [x_name, w_name] + self.spr, [f"{n}.rec_own"]),
                ("rec_ag", "all_gather", rec_ag, [f"{n}.rec_own", "moe_live"], [f"{n}.rec"]),
                ("map", "moe_map", mapping, [f"{n}.rec", w_name], tn),
                ("experts", "moe_experts", experts, [f"{n}.rows", w_name] + tn, [f"{n}.part"])]

    def prefill_v2_stages(self, L, n, w_name, v24_opts):
        """moe_routed "fp8_prefill_v24" (ops/moe_prefill_v2.py) on the kernels and layout of v24_opts
        (engine_cfg.moe_v24_opts): K1 (k1) -> packet AG (1D with flat_ag) -> K2 (k2) -> experts (exp: the V2.6 arm
        v26_p2_m4) -> RS of the chunk-tail [T + 256, H] buffer (EP16), or of the flat [T, H] one (flat_out)."""
        x_name, world = f"{L}.mx", self.ecfg.world
        tn = [f"{n}.v2_{k}" for k in moe_prefill_v2.TABLE_NAMES]
        flat_v, flat_ag = v24_opts["flat_out"], v24_opts["flat_ag"]
        k1_v, k2_v, exp_v = v24_opts["k1"], v24_opts["k2"], v24_opts["exp"]

        def router_v2(env, k1_v=k1_v):
            assert self.sp(env), "fp8_prefill_v24: the world gather of sequence-parallel slices"
            env[f"{n}.pkt_own"] = moe_prefill_v2.route_pack(env[x_name], env[w_name], variant=k1_v)

        def pkt_ag(env, flat_ag=flat_ag):
            po = env[f"{n}.pkt_own"]
            if flat_ag:
                env[f"{n}.pkt"] = _all_gather(po.contiguous().reshape(-1), "world").reshape(
                    world * po.shape[0], po.shape[1])
            else:
                env[f"{n}.pkt"] = _all_gather(po, "world")

        def mapping_v2(env, k2_v=k2_v):
            for k, t in zip(tn, moe_prefill_v2.tables_v2(env[f"{n}.pkt"], env["moe_live"], env[w_name], world,
                                                         variant=k2_v)):
                env[k] = t

        def experts_v2(env, exp_v=exp_v, flat_out=flat_v):
            env[f"{n}.part"] = (
                moe_prefill_v2.experts_v2(env[f"{n}.pkt"], env[w_name], [env[k] for k in tn],
                                          variant=exp_v, flat_out=True)
                if flat_out else
                moe_prefill_v2.experts_v2(env[f"{n}.pkt"], env[w_name], [env[k] for k in tn], variant=exp_v)
            )

        return [("router", "moe_router", router_v2, [x_name, w_name] + self.spr, [f"{n}.pkt_own"]),
                ("ag", "all_gather", pkt_ag, [f"{n}.pkt_own"], [f"{n}.pkt"]),
                ("map", "moe_map", mapping_v2, [f"{n}.pkt", "moe_live", w_name], tn),
                ("experts", "moe_experts", experts_v2, [f"{n}.pkt", w_name] + tn, [f"{n}.part"])]

    def moe_prefill(self, L, i, seg):
        """The prefill MoE over the world-gathered rows (all-gather dispatch): `moe_ops.moe_block` (router, routed,
        the shared expert's I_s / world slice on every row, fp32 sum, BF16) between the all-gather and the
        reduce-scatter; with an `own_rows` shared impl the routed BF16 output goes to the reduce-scatter as is and
        the whole shared expert runs on the rank's own rows after it ((r + s) in fp32, rounded once, as moe_a2a's
        combine); at "op" granularity (moe_split) the block's pieces are stages of their own. moe_routed
        "fp8_esplit_pd" (`esplit_pd_stages`): the block's kernel stages in a segment of their own (at "layer"
        granularity the block is a region: one layer's three NKI kernels, the self-tested form). Returns the segment
        the layer's later stages take."""
        imp, n = self.imp, f"{L}.moe"
        own, w_name = self.moe_own, f"w.{L}.moe"
        if own:
            assert self.rsag and self.lay.split, "moe_shared own_rows: split DP with sequence parallelism only"
        sh_fn = moe_ops.IMPLS["shared_expert"][imp["moe_shared"]]
        out_name = f"{L}.my_r" if own else f"{L}.my"
        stages = None
        # .get: a decode pool's prefill program (its warm-up and MTP self-test prefill) has moe_routed "fused_decode",
        # not a routed_experts impl (the dense branch below takes it); j255's decode ranks raised KeyError here
        routed_fn = moe_ops.IMPLS["routed_experts"].get(imp["moe_routed"])
        esplit = getattr(routed_fn, "esplit_pd", False)
        x8 = getattr(routed_fn, "esplit_x8", False)
        prefill_v2 = getattr(routed_fn, "prefill_v2", False)
        v24_opts = engine_cfg.moe_v24_opts(self.ecfg.world) if prefill_v2 else None
        if prefill_v2:  # moe_routed fp8_prefill_v24 (ops/moe_prefill_v2.py): one layer's kernels per region
            assert own and self.rsag, "moe_routed fp8_prefill_v24: the sequence-parallel world block, shared own_rows"
            seg += 1
            stages = self.prefill_v2_stages(L, n, w_name, v24_opts)
            compute = None
        elif esplit:  # plan 55's arm (ops/moe_esplit_pd.py): the block in a region of its own (one layer's kernels)
            assert own and self.rsag, "moe_routed fp8_esplit_pd: the sequence-parallel world block, shared own_rows"
            seg += 1
            stages = self.esplit_pd_stages(L, n, w_name, x8=x8)
            compute = None
        elif self.moe_split:
            maps = [f"{n}.{k}" for k in ("tok", "tokf", "affl", "b2e", "brow", "n_iter")]
            # the weights-stationary impl ("fp8_ws_dq", ops/moe_wstat.py): its mapping (P-row items, the raw block
            # scales), its kernel (partials + touched flags) and its flagged combine; else plan 15's gathered kernel
            ws = getattr(moe_ops.IMPLS["routed_experts"][imp["moe_routed"]], "wstat_variant", None)
            wst = moe_ops._WSTAT
            kouts = [f"{n}.parts"] + ([f"{n}.flags"] if ws else [])

            def router(env):
                tw, tid, _ = moe_ops.IMPLS["moe_router"][imp["moe_router"]](env[f"{n}.rows"], env[w_name]["gate"])
                env[f"{n}.tw"], env[f"{n}.tid"] = tw * env["moe_live"][:, None], tid

            def mapping(env):
                rows, w = env[f"{n}.rows"], env[w_name]
                assert rows.shape[0] % 128 == 0 and rows.shape[0] > moe_ops.FP8_ACTIVE_MAX_T, rows.shape
                if ws:
                    assert rows.shape[0] % wst.ROWS[ws] == 0, (rows.shape, wst.ROWS[ws])
                    ops = wst.wstat_inputs(rows, env[f"{n}.tw"], env[f"{n}.tid"], w, w["expert_start"], wst.ROWS[ws])
                else:
                    assert moe_ops._GATHERED_FP8 is not None, "moe split: the gathered FP8 kernel is not importable"
                    ops = moe_ops.gathered_fp8_inputs(rows, env[f"{n}.tw"], env[f"{n}.tid"], w, w["expert_start"])
                env[f"{n}.sg"], env[f"{n}.sd"] = ops[2], ops[4]
                for k, t in zip(maps, ops[5:]):
                    env[k] = t

            def experts(env):
                rows, w = env[f"{n}.rows"], env[w_name]
                T, H = rows.shape
                EL, _, _, I = w["w_gu"].shape
                kern = wst.wstat_kernel(ws)[wst.NPROG] if ws else moe_ops._GATHERED_FP8[moe_ops._FP8_NPROG]
                out = kern(rows.contiguous(), w["w_gu"].reshape(EL, H * 2 * I), env[f"{n}.sg"],
                           w["w_down"].reshape(EL, I * H), env[f"{n}.sd"], *[env[k] for k in maps])
                for k, t in zip(kouts, out if ws else (out,)):
                    env[k] = t

            def combine(env, dst=f"{n}.part" if own else f"{n}.routed"):
                rows = env[f"{n}.rows"]
                T, H = rows.shape
                if ws:
                    env[dst] = wst.combine((env[f"{n}.parts"], env[f"{n}.flags"]), T, H).to(rows.dtype)
                else:
                    env[dst] = env[f"{n}.parts"].view(moe_ops._FP8_NPROG, T, H).sum(0).to(rows.dtype)

            stages = [("router", "moe_router", router, [f"{n}.rows", w_name, "moe_live"], [f"{n}.tw", f"{n}.tid"]),
                      ("map", "moe_map", mapping, [f"{n}.rows", f"{n}.tw", f"{n}.tid", w_name],
                       [f"{n}.sg", f"{n}.sd"] + maps),
                      ("experts", "moe_experts", experts, [f"{n}.rows", w_name, f"{n}.sg", f"{n}.sd"] + maps, kouts),
                      ("combine", "moe_combine", combine, kouts + [f"{n}.rows"],
                       [f"{n}.part" if own else f"{n}.routed"])]
            if not own:
                def shared(env):
                    w = env[w_name]
                    env[f"{n}.sh"] = sh_fn(env[f"{n}.rows"], w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"])

                def epilogue(env):  # moe_block's: routed.float() + shared.float(), rounded once
                    env[f"{n}.part"] = (env[f"{n}.routed"].float() + env[f"{n}.sh"].float()).to(env[f"{n}.rows"].dtype)

                stages += [("shared", "moe_shared", shared, [f"{n}.rows", w_name], [f"{n}.sh"]),
                           ("epi", "moe_epilogue", epilogue, [f"{n}.routed", f"{n}.sh", f"{n}.rows"], [f"{n}.part"])]
            compute = None
        elif own:
            def compute(env, rows):  # moe_block's routed path only: BF16 straight to the reduce-scatter
                w = env[w_name]
                tw, tid, _ = moe_ops.IMPLS["moe_router"][imp["moe_router"]](rows, w["gate"])
                tw = tw * env["moe_live"][:, None]
                fn = moe_ops.IMPLS["routed_experts"][imp["moe_routed"]]
                if getattr(fn, "fp8_native", False) and "w_gu_s" in w:
                    return fn(rows, tw, tid, w, None, w["expert_start"]).to(rows.dtype)
                w_gu, w_down = moe_ops.expert_weights(w, rows.dtype)
                return fn(rows, tw, tid, w_gu, w_down, w["expert_start"]).to(rows.dtype)
        elif imp["moe_routed"] in decode_pd.FUSED_IMPLS:  # PD_DECODE_8C's bench prefill: the dense XLA form of the
            v2_lay = decode_pd.uses_v2_layout(self.ecfg)

            def compute(env, rows):                      # same operands (16 kernel launches in a region: NCC_INLA001)
                return decode_pd.fused_moe_block(rows, env[w_name], env["moe_live"], self.moe_groups, imp["moe_shared"],
                                                 routed="dense", v2_layout=v2_lay)
        else:
            def compute(env, rows):  # round 10: rows of idle DP groups (step input moe_live = 0.0) get no routed work
                return moe_ops.moe_block(rows, env[w_name], imp["moe_router"], imp["moe_routed"], imp["moe_shared"],
                                         live=env["moe_live"])
        self.world_block(n, f"{L}.mx", out_name, compute, "moe_block", [w_name, "moe_live"], i, "mlp", seg,
                         x_slice=self.rsag, dedup=False, stages=stages,
                         tail=(esplit or (prefill_v2 and not v24_opts["flat_out"])),
                         gather=not ((esplit and x8) or prefill_v2))
        if own:
            def shared_own(env):
                w = env[w_name]
                env[f"{n}.sh"] = sh_fn(env[f"{L}.mx"], w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"])

            def post(env):
                env[f"{L}.my"] = (env[f"{L}.my_r"].float() + env[f"{n}.sh"].float()).to(env[f"{L}.mx"].dtype)

            self.add(f"{n}.shared", "moe_shared", shared_own, [f"{L}.mx", w_name], [f"{n}.sh"], i, "mlp", seg)
            self.add(f"{n}.post", "moe_epilogue", post, [f"{L}.my_r", f"{n}.sh", f"{L}.mx"], [f"{L}.my"], i, "mlp",
                     seg)
        return seg  # the layer's later stages (the deferred combine) follow the block's region

    # ---- embedding (vocab parallel over the TP group)
    def embed(self, ids_name, out_name, layer="embed", part="embed", expand=True):
        HC = self.cfg.hc_count

        def emb(env):
            w = env["w.head"]
            env[f"{out_name}.part"] = head_ops.embed_torch(env[ids_name], w["embed"], w["vocab_start"])

        self.add(f"{out_name}.embed", "embed", emb, [ids_name, "w.head"], [f"{out_name}.part"], layer, part)
        if expand:
            self.add(f"{out_name}.ar", "all_reduce",
                     lambda env: env.__setitem__(f"{out_name}.emb", self.tp_reduce(env, env[f"{out_name}.part"])),
                     [f"{out_name}.part"] + self.spr, [f"{out_name}.emb"], layer, part)
            self.add(f"{out_name}.expand", "expand",
                     lambda env: env.__setitem__(out_name, head_ops.expand_streams(env[f"{out_name}.emb"], HC)),
                     [f"{out_name}.emb"], [out_name], layer, part)
        else:
            self.add(f"{out_name}.ar", "all_reduce",
                     lambda env: env.__setitem__(out_name, self.tp_reduce(env, env[f"{out_name}.part"])),
                     [f"{out_name}.part"] + self.spr, [out_name], layer, part)

    def _ple_device_gather(self, i, L) -> str:
        """BF16 table rows split over the world: n-gram ids in-graph, local row gather, world collective."""
        cfg = self.cfg

        def ple_ids(env, L=L):
            w = env[f"w.{L}.ple"]
            toks = env["ids"].view(1, -1) if self.pre else env["ids"].view(-1, 1)
            ids = ple_ops.ple_ngram_ids_torch(
                toks, env["ngram_ctx"], w["mult_limbs"], w["sizes"], w["offsets"], cfg.eos_token_id,
                cfg.ngram_size, cfg.heads_per_ngram)
            if not self.pre:
                # ple_ids_gather fused at decode batch 2..64 fails in neuronx-cc 2.28 ([NCC_ISIS901] SundaISel
                # assertion on _xor); an NKI HBM copy between the hash and the gather (fusion barrier) is exact.
                ids = gdn_ops.fusion_barrier(ids)
            env[f"{L}.ple_ids"] = ids.reshape(-1, ids.shape[-1])  # [N, 16]

        self.add(f"{L}.ple_ids", "ple_ids", ple_ids, ["ids", "ngram_ctx", f"w.{L}.ple"], [f"{L}.ple_ids"], i, "ple")

        def gather(env, rows, L=L):
            w = env[f"w.{L}.ple"]
            return ple_ops.ple_gather_torch(rows, w["table"], w["row_start"])

        self.world_block(f"{L}.ple_gather", f"{L}.ple_ids", f"{L}.ple_emb", gather, "ple_gather",
                         [f"w.{L}.ple"], i, "ple")
        return f"{L}.ple_emb"

    # ---- PLE block
    def ple(self, i, L, prev):
        cfg = self.cfg
        HC, eps = cfg.hc_count, cfg.rms_norm_eps
        Lt = self.L
        if self.ecfg.ple_table == "host":
            # the host gathered the step's n-gram rows (engine/ple_host.py): input ple_emb [N, 2560] BF16
            emb_name = "ple_emb"
        else:
            emb_name = self._ple_device_gather(i, L)

        pw = getattr(self.ecfg, "ple_window", False)  # the PLE window (decode_pd.ple_window_*)
        if pw and not self.pre:
            assert Lt == self.ecfg.mtp_k + 1, (Lt, self.ecfg.mtp_k)  # the window holds Ls + (k + 1) rows

        ple_f = ple_ops.ple_tp_shard_factor(self.ecfg.tp, HC, getattr(self.ecfg, "ple_tp_shard", False))
        hc_l = HC // ple_f
        post_out = f"{L}.s_ple.local" if ple_f > 1 else f"{L}.s_ple"

        def ple_post(env, L=L, src=prev, emb_name=emb_name, ple_f=ple_f, hc_l=hc_l, post_out=post_out):
            w = env[f"w.{L}.ple"]
            pool = env[f"ple_conv.{L}"]
            streams = self.tp_full(env, env[src])  # the dilated conv runs along the full chunk
            s_work = ple_ops.ple_slice_streams(streams, env["tp_rank"], ple_f) if ple_f > 1 else streams
            C = s_work.shape[-1]
            if self.pre:
                sl = env["slot"]
                s3 = s_work.view(1, -1, C)
            else:
                sl = env["slots"]
                s3 = s_work.view(-1, Lt, C)
            if pw and not self.pre:  # rows [acc, acc + Ls) of the home slot
                state = decode_pd.ple_window_state(pool, env["ple_rows"], s3.shape[0])
            elif pw:  # a prefill chunk: rows 0..Ls-1 (acc 0)
                state = pool[sl][:, :cfg.ple_conv_state_len]
            else:
                state = pool[sl]  # [B, Ls, C]
            emb = env[emb_name].to(s_work.dtype).view(*s3.shape[:2], -1)
            key, value = ple_ops.ple_project_torch(emb, w["key"], w["value"])
            gated, conv_in = ple_ops.ple_gate_torch(key, value, s3, w["norm_key"], w["norm_query"],
                                                    w["norm_conv"], eps, hc_l)
            conv, new_state = ple_ops.ple_short_conv_torch(conv_in, w["conv"], state, cfg.ple_conv_dilation)
            Ls = state.shape[1]
            if self.pre:
                # state at the last REAL token (padded tail excluded), as gdn_causal_conv1d(n_valid)
                full = torch.cat([state[0].to(conv_in.dtype), conv_in[0]], dim=0)
                new_state = gdn_ops._gather_rows(full, env["n_valid"], Ls)[None]
                if pw:  # rows Ls.. kept (a fresh request's verify reads rows 0..Ls-1)
                    new_state = torch.cat([new_state.to(pool.dtype), pool[sl][:, Ls:]], 1)
                pool[sl] = new_state.to(pool.dtype)
            elif pw:
                decode_pd.ple_window_write(pool, sl, state, conv_in)
            elif Lt == 1:
                pool[env["out_slots"].reshape(-1)] = new_state.to(pool.dtype)
            else:
                # MTP verify: the state after token j of request b -> out_slots[b, j]
                full = torch.cat([state.to(conv_in.dtype), conv_in], dim=1)  # [B, Ls+Lt, C]
                states = torch.stack([full[:, j + 1 : j + 1 + Ls] for j in range(Lt)], dim=1)  # [B, Lt, Ls, C]
                pool[env["out_slots"].reshape(-1)] = states.reshape(-1, Ls, C).to(pool.dtype)
            out = ple_ops.ple_residual_torch(s3, gated, conv).view_as(s_work)
            env[post_out] = out if ple_f > 1 else self.my_slice(env, out)

        def ple_post_windows(env, L=L, src=prev, emb_name=emb_name):
            """Varlen windows: each window's dilated conv from its own slot (consecutive windows of one segment chain
            through the slot), the state at its last real row written back."""
            w = env[f"w.{L}.ple"]
            pool = env[f"ple_conv.{L}"]
            streams = self.tp_full(env, env[src])
            C = streams.shape[-1]
            emb_all = env[emb_name].to(streams.dtype)
            outs = []
            for wi, rs in self.windows(env):
                sl = env["slot"][wi:wi + 1]
                s3 = streams[rs].view(1, -1, C)
                state = pool[sl]
                emb = emb_all[rs].view(*s3.shape[:2], -1)
                key, value = ple_ops.ple_project_torch(emb, w["key"], w["value"])
                gated, conv_in = ple_ops.ple_gate_torch(key, value, s3, w["norm_key"], w["norm_query"],
                                                        w["norm_conv"], eps, HC)
                conv, _ = ple_ops.ple_short_conv_torch(conv_in, w["conv"], state, cfg.ple_conv_dilation)
                Ls = state.shape[1]
                full = torch.cat([state[0].to(conv_in.dtype), conv_in[0]], dim=0)
                pool[sl] = gdn_ops._gather_rows(full, env["n_valid"][wi:wi + 1], Ls)[None].to(pool.dtype)
                outs.append(ple_ops.ple_residual_torch(s3, gated, conv).view(-1, C))
            env[f"{L}.s_ple"] = self.my_slice(env, torch.cat(outs, 0))

        def ple_post_windows_batched(env, L=L, src=prev, emb_name=emb_name, ple_f=ple_f, hc_l=hc_l, post_out=post_out,
                                     wy=str(self.imp.get("gdn_prefill", "")).startswith("nki_wy")):
            """Varlen windows, EngineConfig.ple_window_batch (the 200M prefill pools'): batch token-independent
            project/gate/residual over [1, T, C]; under the ``nki_wy`` window invariant with ``Tw >= Ls``, also batch
            the dilated conv and pool gather/scatter across [W, Tw, C] (one barriered scatter instead of W serial pool
            reads/writes)."""
            w = env[f"w.{L}.ple"]
            pool = env[f"ple_conv.{L}"]
            streams = self.tp_full(env, env[src])
            s_work = ple_ops.ple_slice_streams(streams, env["tp_rank"], ple_f) if ple_f > 1 else streams
            T, C = s_work.shape
            s3 = s_work.view(1, T, C)
            emb = env[emb_name].to(s_work.dtype).view(1, T, -1)
            key, value = ple_ops.ple_project_torch(emb, w["key"], w["value"])
            gated, conv_in = ple_ops.ple_gate_torch(key, value, s3, w["norm_key"], w["norm_query"],
                                                    w["norm_conv"], eps, hc_l)
            Tw, Ls = self.win, pool.shape[1]
            if Tw >= Ls and wy and (ple_f > 1 or C <= 4096):
                assert T % Tw == 0, (T, Tw)
                barrier = gdn_ops.fusion_barrier if gdn_ops._HBM_COPY is not None else None
                conv = ple_ops.ple_conv_windows_batched(
                    conv_in.view(T // Tw, Tw, C), w["conv"], pool, env["slot"], env["n_valid"],
                    cfg.ple_conv_dilation, barrier=barrier).view(1, T, C)
            else:
                convs = []
                for wi, rs in self.windows(env):
                    sl = env["slot"][wi:wi + 1]
                    state = pool[sl]
                    ci = conv_in[:, rs, :]
                    c_w, _ = ple_ops.ple_short_conv_torch(ci, w["conv"], state, cfg.ple_conv_dilation)
                    full = torch.cat([state[0].to(ci.dtype), ci[0]], dim=0)
                    pool[sl] = gdn_ops._gather_rows(full, env["n_valid"][wi:wi + 1], Ls)[None].to(pool.dtype)
                    convs.append(c_w)
                conv = torch.cat(convs, dim=1)
            out = ple_ops.ple_residual_torch(s3, gated, conv).view(T, C)
            env[post_out] = out if ple_f > 1 else self.my_slice(env, out)

        reads = [prev, emb_name, f"w.{L}.ple", f"ple_conv.{L}"] + self.spr
        if ple_f > 1 and "tp_rank" not in reads:
            reads.append("tp_rank")
        reads += ["slot", "n_valid"] if self.pre else ["slots", "out_slots"]
        reads += ["ple_rows"] if pw and not self.pre else []
        ple_seg = -1 if (self.pre and ple_f > 1 and self.rsag) else 0
        if self.win:
            assert not pw, "ple_window: one prefill chunk per group (no varlen windows)"
            batch = bool(getattr(self.ecfg, "ple_window_batch", False))
            assert batch or ple_f == 1, "ple_tp_shard's window step: the batched PLE post (ple_window_batch)"
            self.add(f"{L}.ple_post", "ple_post", ple_post_windows_batched if batch else ple_post_windows,
                     reads + ["positions"], [post_out], i, "ple", ple_seg)
        else:
            self.add(f"{L}.ple_post", "ple_post", ple_post, reads, [post_out], i, "ple", ple_seg)
        if ple_f > 1:
            def ple_ag(env, L=L, f=ple_f, src_loc=post_out):
                full = ple_ops.ple_gather_streams(env[src_loc], _ag_tp, f)
                env[f"{L}.s_ple"] = self.my_slice(env, full)

            self.add(f"{L}.ple_ag", "all_gather", ple_ag, [post_out] + self.spr, [f"{L}.s_ple"], i, "ple", ple_seg)
        return f"{L}.s_ple"

    # ---- deferred HC combine (hc_mix "nki_fused")
    def flush(self):
        """Emit the pending mlp combine as a plain torch stage (its consumer is not an HC mix)."""
        if self.pending is None:
            return
        src, yb, inj, out, layer, part, seg = self.pending
        self.pending = None
        HC = self.cfg.hc_count
        self.add(f"{out}.combine", "hc_combine",
                 lambda env: env.__setitem__(out, hc_ops.hc_combine_torch(env[src], env[yb], env[inj], HC)),
                 [src, yb, inj], [out], layer, part, seg)

    # ---- one decoder layer (GDN or QSA mixer + MoE), with HC mixes / combines
    def layer(self, i, lw, prev, compact_L: int = 0):
        cfg, imp, ecfg, phase = self.cfg, self.imp, self.ecfg, self.phase
        H, HC, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
        L = f"L{i}"
        mix_fn, Lt = self.mix_fn, self.L
        compact_front = bool(compact_L > 0)
        if compact_front:
            assert (lw["kind"] == "qsa" and self.sharded and not self.pre and not self.win
                    and not self.rsag and not self.front_split and not self.split_back), (
                i, lw["kind"], self.sharded, self.pre, self.win, self.rsag, self.front_split, self.split_back)
        if "ple" in lw:
            self.flush()
            prev = self.ple(i, L, prev)

        axn = f"{L}.axs" if self.rsag else f"{L}.ax"

        if self.pending is not None:  # previous layer's mlp combine + this attn mix in one kernel
            psrc, pyb, pinj, pout, _, _, _ = self.pending
            self.pending = None
            assert pout == prev, (pout, prev)

            def attn_cmix(env, L=L):
                env[pout], env[axn], env[f"{L}.ainj"] = hc_ops.hc_combine_mix_nki(
                    env[psrc], env[pyb], env[pinj], env[f"w.{L}.attn_hc"], eps, HC)

            self.add(f"{L}.attn_mix", "hc_combine_mix", attn_cmix, [psrc, pyb, pinj, f"w.{L}.attn_hc"],
                     [pout, axn, f"{L}.ainj"], i, "attn")
        else:
            def attn_mix(env, L=L, src=prev):
                x, inj = hc_ops.call_mix(mix_fn, env[src], env[f"w.{L}.attn_hc"], eps, HC)
                env[axn], env[f"{L}.ainj"] = x, inj

            self.add(f"{L}.attn_mix", "hc_mix", attn_mix, [prev, f"w.{L}.attn_hc"], [axn, f"{L}.ainj"], i, "attn")
        if self.rsag:
            self.add(f"{L}.attn.ag", "all_gather",
                     lambda env, L=L: env.__setitem__(f"{L}.ax", self.tp_full(env, env[f"{L}.axs"])),
                     [f"{L}.axs"] + self.spr, [f"{L}.ax"], i, "attn")
        seg = 0
        qa = "prefill" if self.pre else "decode"
        if lw["kind"] == "gdn":
            dims = gdn_ops.gdn_dims(cfg, ecfg.tp)
            if self.win and imp["gdn_prefill"] in ("nki_wy", "nki_wy_fused"):  # plan 40 / B2: fused window kernel
                gp_impl = imp["gdn_prefill"]

                def gdn(env, L=L, dims=dims, gp_impl=gp_impl):  # (ops/gdn.py window layout: continued requests chain in the kernel)
                    env[f"{L}.ay_part"] = gdn_ops.gdn_prefill_windows(
                        env[f"{L}.ax"], env[f"w.{L}.gdn"], env[f"gdn_conv.{L}"], env[f"gdn_ssm.{L}"], env["n_valid"],
                        env["slot"], dims, self.win, impl=gp_impl)
                reads = [f"{L}.ax", f"w.{L}.gdn", f"gdn_conv.{L}", f"gdn_ssm.{L}", "slot", "n_valid"]
            elif self.win:  # one gdn_prefill per window, its slot / n_valid (state chains through the slot pools)
                def gdn(env, L=L, dims=dims):
                    x = env[f"{L}.ax"]
                    env[f"{L}.ay_part"] = torch.cat([gdn_ops.gdn_prefill(
                        x[rs], decode_pd.g1_classic(env[f"w.{L}.gdn"], dims), env[f"gdn_conv.{L}"],
                        env[f"gdn_ssm.{L}"], env["slot"][w:w + 1],
                        env["n_valid"][w:w + 1], dims, impl=imp["gdn_prefill"]) for w, rs in self.windows(env)], 0)
                reads = [f"{L}.ax", f"w.{L}.gdn", f"gdn_conv.{L}", f"gdn_ssm.{L}", "slot", "n_valid", "positions"]
            elif self.pre:
                g1 = decode_pd.uses_g1(ecfg)

                def gdn(env, L=L, dims=dims, g1=g1):
                    env[f"{L}.ay_part"] = gdn_ops.gdn_prefill(  # g1_drop_classic: qkvzba / out rebuilt in-graph
                        env[f"{L}.ax"], decode_pd.g1_classic(env[f"w.{L}.gdn"], dims), env[f"gdn_conv.{L}"],
                        env[f"gdn_ssm.{L}"], env["slot"], env["n_valid"], dims, impl=imp["gdn_prefill"])
                    if g1:  # G1: the chunk's final conv taps -> the window's rows 0..2 (the first verify reads them)
                        decode_pd.g1_window_from_conv(env[f"gdn_win.{L}"], env[f"gdn_conv.{L}"], env["slot"],
                                                      env[f"w.{L}.gdn"]["g1_perm"])
                reads = [f"{L}.ax", f"w.{L}.gdn", f"gdn_conv.{L}", f"gdn_ssm.{L}", "slot", "n_valid"]
                reads += [f"gdn_win.{L}"] if g1 else []
            elif decode_pd.uses_g1(ecfg):  # plan 46's G1: in_proj + deferred commit + core + out_proj, one kernel
                assert Lt == ecfg.mtp_k + 1, (Lt, ecfg.mtp_k)  # the window holds 3 + (k + 1) rows

                def gdn(env, L=L, g1t=decode_pd.g1_tag(i, stride=self.block_stride),
                        g1v=getattr(ecfg, "gdn_g1_variant", "g1")):
                    env[f"{L}.ay_part"] = decode_pd.g1_gdn(
                        env[f"{L}.ax"], env[f"w.{L}.gdn"], env[f"gdn_win.{L}"], env[f"gdn_ssm.{L}"],
                        env[f"gdn_pend.{L}"], env["g1_slots"], env["g1_crd"], env["g1_cwr"], env["g1_sel"], Lt,
                        tag=g1t, variant=g1v)
                reads = [f"{L}.ax", f"w.{L}.gdn", f"gdn_win.{L}", f"gdn_ssm.{L}", f"gdn_pend.{L}", "g1_slots",
                         "g1_crd", "g1_cwr", "g1_sel"]
            else:
                def gdn(env, L=L, dims=dims):
                    x = env[f"{L}.ax"]
                    y = gdn_ops.gdn_decode(
                        x.view(-1, Lt, x.shape[-1]), env[f"w.{L}.gdn"], env[f"gdn_conv.{L}"], env[f"gdn_ssm.{L}"],
                        env["slots"], env["out_slots"], dims, impl=imp["gdn_decode"])
                    env[f"{L}.ay_part"] = y.reshape(-1, y.shape[-1])
                reads = [f"{L}.ax", f"w.{L}.gdn", f"gdn_conv.{L}", f"gdn_ssm.{L}", "slots", "out_slots"]
            self.add(f"{L}.gdn", f"gdn_{qa}", gdn, reads, [f"{L}.ay_part"], i, "attn")
        elif self.sharded:  # QSA cache stored once per TP group (ops/qsa_sharded.py)
            fw = [f"{L}.q", f"{L}.gate", f"{L}.groups", f"{L}.valid"]
            bt = "block_table" if self.pre else "block_tables"
            sel, sc = imp["qsa_select"], imp["qsa_scores"]
            if self.win:  # varlen windows: one front / back per window, or the V2.7 hybrid over the step's windows
                if self.v27_front:
                    def front(env, L=L, cache_only=self.front_only):
                        out = qsa_v27.prefill_front_v27(
                            env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"], env["positions"],
                            env["seq_end"], env["block_table"], env["kv_shard"], ag=_ag_kv, ag_tp=_ag_tp,
                            tp_rank=env["tp_rank"], window=self.win, cache_only=cache_only)
                        for n, t in zip(fw, out):
                            env[n] = t
                else:  # one front per window on its positions, seq_end and block table
                    def front(env, L=L):
                        x = env[f"{L}.ax"]
                        outs = [qsa_sh.prefill_front(
                            x[rs], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"], env["positions"][rs],
                            env["seq_end"][w:w + 1], env["block_table"][w], env["kv_shard"], ag=_ag_kv, select_impl=sel,
                            scores_impl=sc, tp_rank=env["tp_rank"], ag_tp=_ag_tp, defer_kv=self.kv_once)
                            for w, rs in self.windows(env)]
                        if self.kv_once:  # every window's k / v in one write, after the last window's projection
                            qsa_sh.write_kv(env[f"qsa_cache.{L}"], [o[4] for o in outs])
                        for k, n in enumerate(fw):  # q, gate: [Tw, ...] rows; groups, valid: [1, Tw, ...]
                            env[n] = torch.cat([o[k] for o in outs], 0 if k < 2 else 1)
                if self.v27_back:  # production hybrid V2.7 back (16k masked_chunk + >=65k V2 TR=10 + a2a merge+gate)
                    def back(env, L=L, pad=self.pad_rows(), pp=self.prep_pair):
                        env[f"{L}.ay_part"] = qsa_v27.prefill_back_v27(
                            env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.groups"], env[f"{L}.valid"],
                            env[f"qsa_cache.{L}"], env["positions"], env["block_table"], env["kv_shard"],
                            _qsa_o_proj(env[f"w.{L}.qsa"]), ag=_ag_kv, rs=_rs_kv, a2a=_a2a_kv, window=self.win,
                            **({"seq_end": env["seq_end"]} if pad else {}),
                            **({"pair": (env["tp_rank"], _ag_tp)} if pp else {}))
                else:  # one back per window
                    def back(env, L=L, pad=self.pad_rows()):
                        ys = []
                        for w, rs in self.windows(env):
                            ys.append(qsa_sh.prefill_back(
                                env[f"{L}.q"][rs], env[f"{L}.gate"][rs], env[f"{L}.groups"][:, rs],
                                env[f"{L}.valid"][:, rs], env[f"qsa_cache.{L}"], env["positions"][rs],
                                env["block_table"][w], env["kv_shard"], _qsa_o_proj(env[f"w.{L}.qsa"]), ag=_ag_kv,
                                rs=_rs_kv, attn_impl=imp["qsa_prefill_attn"],
                                **({"seq_end": env["seq_end"][w:w + 1]} if pad else {})))  # plan 62 (g)
                        env[f"{L}.ay_part"] = torch.cat(ys, 0)
                fr = [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", "seq_end", bt, "kv_shard",
                      "tp_rank"]
            elif self.pre:
                def front(env, L=L):
                    out = qsa_sh.prefill_front(
                        env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"], env["positions"],
                        env["seq_end"], env["block_table"], env["kv_shard"], ag=_ag_kv, select_impl=sel,
                        scores_impl=sc, tp_rank=env["tp_rank"], ag_tp=_ag_tp)
                    for n, t in zip(fw, out):
                        env[n] = t

                def back(env, L=L):
                    env[f"{L}.ay_part"] = qsa_sh.prefill_back(
                        env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.groups"], env[f"{L}.valid"],
                        env[f"qsa_cache.{L}"], env["positions"], env["block_table"], env["kv_shard"],
                        _qsa_o_proj(env[f"w.{L}.qsa"]), ag=_ag_kv, rs=_rs_kv, attn_impl=imp["qsa_prefill_attn"])
                fr = [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", "seq_end", bt, "kv_shard",
                      "tp_rank"]
            elif compact_front:
                cs_r = ["comp_slots"] if self.comp_slot else []
                qsa_inst = (i // 4) % max(1, self.block_stride // 4) if isinstance(i, int) else 0

                def front_write(env, L=L, qi=qsa_inst):
                    q, gate, q_idx = qsa_sh.decode_front_write(
                        env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"], env["positions"],
                        env["block_tables"], env["kv_shard"], write_impl=imp.get("qsa_decode_write", "torch"),
                        comp_slots=env.get("comp_slots"), inst=qi)
                    env[f"{L}.q_all"], env[f"{L}.gate_all"], env[f"{L}.q_idx_all"] = q, gate, q_idx

                def compact(env, L=L, src=prev, cL=compact_L):
                    acc = env["chain.acc"]
                    B = acc.shape[0]
                    sel = torch.arange(B, device=acc.device) * cL + acc
                    env[f"{L}.q"] = env[f"{L}.q_all"].index_select(0, sel)
                    env[f"{L}.gate"] = env[f"{L}.gate_all"].index_select(0, sel)
                    env[f"{L}.q_idx_c"] = env[f"{L}.q_idx_all"].index_select(0, sel)
                    env["p1.positions"] = env["positions"].index_select(0, sel)
                    lbt = env["block_tables"]
                    env["p1.block_tables"] = lbt.reshape(B, cL, lbt.shape[-1])[:, 0].contiguous()
                    env[f"p1.{src}"] = env[src].index_select(0, sel)
                    env[f"p1.{L}.ainj"] = env[f"{L}.ainj"].index_select(0, sel)

                def front_sel(env, L=L, qi=qsa_inst):
                    groups, valid = qsa_sh.decode_front_select(
                        env[f"{L}.q_idx_c"], env[f"qsa_cache.{L}"], env["p1.positions"], env["p1.block_tables"],
                        env["kv_shard"], ag=_ag_kv, gid_tab=env["qsa_gid"],
                        select_impl=imp["qsa_decode_select"], scores_impl=imp["qsa_decode_scores"], front_L=1,
                        comp_slots=env.get("comp_slots"), inst=qi)
                    env[f"{L}.groups"], env[f"{L}.valid"] = groups, valid

                def back(env, L=L, qi=qsa_inst):
                    qw = env[f"w.{L}.qsa"]
                    env[f"{L}.ay_part"] = qsa_sh.decode_back(
                        env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.groups"], env[f"{L}.valid"],
                        env[f"qsa_cache.{L}"], env["p1.positions"], env["p1.block_tables"], env["kv_shard"],
                        qw.get("o_proj"), ag=_ag_kv, rs=_rs_kv, a2a=_a2a_kv, o_w_t=qw.get("o_proj_t"),
                        attn_impl=imp["qsa_decode_attn"], back_impl=imp.get("qsa_decode_back", "off"), inst=qi)

                self.add(f"{L}.qsa_front_write", f"qsa_{qa}_front_write", front_write,
                         [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", bt, "kv_shard"] + cs_r,
                         [f"{L}.q_all", f"{L}.gate_all", f"{L}.q_idx_all"], i, "attn", 0)
                self.add("p1.chain.compact", "index_select", compact,
                         ["chain.acc", f"{L}.q_all", f"{L}.gate_all", f"{L}.q_idx_all", "positions", bt, prev,
                          f"{L}.ainj"],
                         [f"{L}.q", f"{L}.gate", f"{L}.q_idx_c", "p1.positions", "p1.block_tables", f"p1.{prev}",
                          f"p1.{L}.ainj"], i, "attn", 0)
                self.add(f"{L}.qsa_front", f"qsa_{qa}_front", front_sel,
                         [f"{L}.q_idx_c", f"qsa_cache.{L}", "p1.positions", "p1.block_tables", "kv_shard", "qsa_gid"]
                         + cs_r,
                         [f"{L}.groups", f"{L}.valid"], i, "attn", 0)
                seg = 1
                br = fw + [f"qsa_cache.{L}", "p1.positions", "p1.block_tables", "kv_shard", f"w.{L}.qsa"]
                self.add(f"{L}.qsa_back", f"qsa_{qa}_back", back, br, [f"{L}.ay_part"], i, "attn", seg)
            else:
                qsa_inst = (i // 4) % max(1, self.block_stride // 4) if isinstance(i, int) else 0

                def front(env, L=L, qi=qsa_inst, rs=self.front_rs):
                    out = qsa_sh.decode_front(
                        env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"], env["positions"],
                        env["block_tables"], env["kv_shard"], ag=_ag_kv, gid_tab=env["qsa_gid"],
                        select_impl=imp["qsa_decode_select"], scores_impl=imp["qsa_decode_scores"],
                        comp_slots=env.get("comp_slots"), inst=qi, write_impl=imp.get("qsa_decode_write", "torch"),
                        **({"split": (env["tp_rank"], _ag_tp)} if rs else {}))
                    for n, t in zip(fw, out):
                        env[n] = t

                def back(env, L=L, qi=qsa_inst):
                    qw = env[f"w.{L}.qsa"]
                    env[f"{L}.ay_part"] = qsa_sh.decode_back(
                        env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.groups"], env[f"{L}.valid"],
                        env[f"qsa_cache.{L}"], env["positions"], env["block_tables"], env["kv_shard"],
                        qw.get("o_proj"), ag=_ag_kv, rs=_rs_kv, a2a=_a2a_kv, o_w_t=qw.get("o_proj_t"),
                        attn_impl=imp["qsa_decode_attn"], back_impl=imp.get("qsa_decode_back", "off"), inst=qi)
                fr = ([f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", bt, "kv_shard", "qsa_gid"]
                      + (["comp_slots"] if self.comp_slot else []) + (["tp_rank"] if self.front_rs else []))
            if not compact_front:
                br = fw + [f"qsa_cache.{L}", "positions", bt, "kv_shard", f"w.{L}.qsa"]
                if self.pad_rows():  # plan 62 (g): the union back's pad mask (window / V2.7) reads seq_end
                    br.append("seq_end")
                if self.prep_pair:  # plan 104: the pair split's KV head (tp_rank // kv_shards)
                    br.append("tp_rank")
                if self.front_split:
                    (self.front_v27_stages if self.v27_front else self.front_stages)(L, i)
                else:
                    self.add(f"{L}.qsa_front", f"qsa_{qa}_front", front, fr, fw, i, "attn", 0)
                seg = 1
                if self.split_back:
                    seg = self.back_split_stages(L, i, qa)
                else:
                    self.add(f"{L}.qsa_back", f"qsa_{qa}_back", back, br, [f"{L}.ay_part"], i, "attn", seg)
        else:
            qnames = [f"{L}.q", f"{L}.gate", f"{L}.kn", f"{L}.vn", f"{L}.groups", f"{L}.valid"]
            if self.pre:
                def front(env, L=L):
                    q, gate, k, v, groups, valid = qsa_ops.prefill_front_fn(imp, env, L)(
                        env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"],
                        env["positions"], env["seq_end"], env["block_table"], select_impl=imp["qsa_select"],
                        scores_impl=imp["qsa_scores"])
                    for n, t in zip(qnames, (q, gate, k, v, groups, valid)):
                        env[n] = t

                def back(env, L=L):
                    bt = env["block_table"]
                    attn = imp["qsa_prefill_attn"]
                    if attn in ("auto", "nki_masked"):  # nki_masked: auto where prefill_back_fn keeps the default
                        attn = qsa_ops.prefill_attn_auto(bt.shape[-1] * qsa_ops.BLOCK_SIZE)
                    env[f"{L}.ay_part"] = qsa_ops.prefill_back_fn(imp, env, L)(
                        env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.kn"], env[f"{L}.vn"], env[f"{L}.groups"],
                        env[f"{L}.valid"], env[f"qsa_cache.{L}"], env["positions"], bt, _qsa_o_proj(env[f"w.{L}.qsa"]),
                        attn_impl=attn)
                fr = [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", "seq_end", "block_table"]
                br = qnames + [f"qsa_cache.{L}", "positions", "block_table", f"w.{L}.qsa"]
                fw = qnames
            else:
                def front(env, L=L):
                    q, gate, groups, valid = qsa_ops.qsa_decode_front(
                        env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"],
                        env["positions"], env["block_tables"], select_impl=imp["qsa_select"],
                        scores_impl=imp["qsa_scores"])
                    for n, t in zip([qnames[0], qnames[1], qnames[4], qnames[5]], (q, gate, groups, valid)):
                        env[n] = t

                def back(env, L=L):
                    env[f"{L}.ay_part"] = qsa_ops.qsa_decode_back(
                        env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.groups"], env[f"{L}.valid"],
                        env[f"qsa_cache.{L}"], env["positions"], env["block_tables"], _qsa_o_proj(env[f"w.{L}.qsa"]),
                        attn_impl=imp["qsa_decode_attn"])
                fw = [qnames[0], qnames[1], qnames[4], qnames[5]]
                fr = [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", "block_tables"]
                br = fw + [f"qsa_cache.{L}", "positions", "block_tables", f"w.{L}.qsa"]
            self.add(f"{L}.qsa_front", f"qsa_{qa}_front", front, fr, fw, i, "attn", 0)
            seg = 1
            self.add(f"{L}.qsa_back", f"qsa_{qa}_back", back, br, [f"{L}.ay_part"], i, "attn", seg)

        self.add(f"{L}.attn.ar", "all_reduce",
                 lambda env, L=L: env.__setitem__(f"{L}.ay", self.tp_reduce(env, env[f"{L}.ay_part"])),
                 [f"{L}.ay_part"] + self.spr, [f"{L}.ay"], i, "attn", seg)
        post_prev = f"p1.{prev}" if compact_front else prev
        post_ainj = f"p1.{L}.ainj" if compact_front else f"{L}.ainj"
        if self.fuse:  # attn combine + mlp mix in one kernel
            def mlp_cmix(env, L=L, src=post_prev, ainj=post_ainj):
                env[f"{L}.s_attn"], env[f"{L}.mx"], env[f"{L}.minj"] = hc_ops.hc_combine_mix_nki(
                    env[src], env[f"{L}.ay"], env[ainj], env[f"w.{L}.mlp_hc"], eps, HC)

            self.add(f"{L}.mlp_mix", "hc_combine_mix", mlp_cmix, [post_prev, f"{L}.ay", post_ainj, f"w.{L}.mlp_hc"],
                     [f"{L}.s_attn", f"{L}.mx", f"{L}.minj"], i, "mlp", seg)
        else:
            self.add(f"{L}.attn_combine", "hc_combine",
                     lambda env, L=L, src=post_prev, ainj=post_ainj: env.__setitem__(
                         f"{L}.s_attn", hc_ops.hc_combine_torch(env[src], env[f"{L}.ay"], env[ainj], HC)),
                     [post_prev, f"{L}.ay", post_ainj], [f"{L}.s_attn"], i, "attn", seg)

            def mlp_mix(env, L=L):
                x, inj = hc_ops.call_mix(mix_fn, env[f"{L}.s_attn"], env[f"w.{L}.mlp_hc"], eps, HC)
                env[f"{L}.mx"], env[f"{L}.minj"] = x, inj

            self.add(f"{L}.mlp_mix", "hc_mix", mlp_mix, [f"{L}.s_attn", f"w.{L}.mlp_hc"], [f"{L}.mx", f"{L}.minj"],
                     i, "mlp", seg)

        if self.lay.split and getattr(ecfg, "moe_dispatch", "all_gather") == "all_to_all":
            self.moe_a2a(L, i, seg)
        elif self.pre:
            seg = self.moe_prefill(L, i, seg)
        else:
            if self.moe_own:
                raise NotImplementedError("moe_shared own_rows: prefill-only engines (decode keeps the slice)")

            # padded rows (step input moe_live = 0.0: idle groups, a chunk's pad tail, decode padding requests) get
            # no routed-expert work, so real rows' expert schedule and fp32 sums do not depend on them (plan 49)
            moe_live = "chain.moe_live" if compact_front else "moe_live"

            def moe_fn(tag):
                def moe(env, rows, L=L, ml=moe_live):
                    if imp["moe_routed"] in decode_pd.FUSED_IMPLS:  # PD_DECODE_8C (engine/decode_pd.py)
                        return decode_pd.fused_moe_block(rows, env[f"w.{L}.moe"], env[ml], self.moe_groups,
                                                         imp["moe_shared"], routed=decode_pd.routed_of(
                                                             imp["moe_routed"]), tag=tag,
                                                         fidx=(env.get("moe_fidx") if self.v2g_fidx else None))
                    return moe_ops.moe_block(rows, env[f"w.{L}.moe"], imp["moe_router"], imp["moe_routed"],
                                             imp["moe_shared"], live=env[ml])

                # a later MTP pass (the decode chain's renamed stages) launches its own v2 instance
                moe.with_prefix = lambda prefix, s=self.block_stride: moe_fn(decode_pd.v2_tag(i, prefix, stride=s))
                return moe

            moe = moe_fn(decode_pd.v2_tag(i, stride=self.block_stride))

            moe_reads = [f"w.{L}.moe", moe_live] + (["moe_fidx"] if self.v2g_fidx else [])
            self.world_block(f"{L}.moe", f"{L}.mx", f"{L}.my", moe, "moe_block", moe_reads, i, "mlp",
                             seg, x_slice=self.rsag, dedup=True, row_sel=self.row_sel)
        if self.fuse:  # deferred: fused into the next layer's attn mix, else flushed as a torch stage
            self.pending = (f"{L}.s_attn", f"{L}.my", f"{L}.minj", f"{L}.out", i, "mlp", seg)
            return f"{L}.out"
        self.add(f"{L}.mlp_combine", "hc_combine",
                 lambda env, L=L: env.__setitem__(
                     f"{L}.out", hc_ops.hc_combine_torch(env[f"{L}.s_attn"], env[f"{L}.my"], env[f"{L}.minj"], HC)),
                 [f"{L}.s_attn", f"{L}.my", f"{L}.minj"], [f"{L}.out"], i, "mlp", seg)
        return f"{L}.out"

    # ---- MoE with all-to-all token dispatch (split DP; shared expert full on every rank, applied locally)
    def moe_a2a(self, L, i, seg):
        lay, imp, ecfg = self.lay, self.imp, self.ecfg
        W = lay.world
        router = moe_ops.IMPLS["moe_router"][imp["moe_router"]]
        routed = moe_ops.IMPLS["routed_experts"][imp["moe_routed"]]
        shared = moe_ops.IMPLS["shared_expert"][imp["moe_shared"]]
        cf = getattr(ecfg, "moe_a2a_cf", 0.0)  # no-drop unless a capacity factor is configured
        x_name, w_name = f"{L}.mx", f"w.{L}.moe"

        def a2a_ok(env, N):
            # all-to-all needs >= 2 rows per rank: with S = 1 (e.g. decode B=4 x L=2 rows) neuronx-cc 2.28 fails
            # with [NCC_IRAC901] ResolveAccessConflict assertion error: parent mismatch
            S = N if self.sp(env) else (N // lay.tp if lay.sliced(N) else 0)
            return S >= 2

        def disp(env, L=L):
            x, w = env[x_name], env[w_name]
            N = x.shape[0]
            EL = w["w_gu"].shape[0]
            if a2a_ok(env, N):
                part = x if self.sp(env) else x.reshape(lay.tp, N // lay.tp, x.shape[-1]).index_select(
                    0, env["tp_rank"])[0]
                cap = a2a_capacity(part.shape[0], W, cf)
                xs, rr, idx = a2a_dispatch(part, w["gate"], None, EL, W, cap, router)
                env[f"{L}.moe.recv"] = _all_to_all(xs)
                env[f"{L}.moe.rr"] = _all_to_all(rr)
                env[f"{L}.moe.idx"] = idx
            else:  # fallback (< 2 rows per rank): all-gather every rank's rows (copy or SP slice), route all rows
                rows = _all_gather(x, "world")
                tw, tid, _ = router(rows, w["gate"])
                env[f"{L}.moe.recv"] = rows
                env[f"{L}.moe.rr"] = torch.cat([tw.float(), tid.float()], -1)
                env[f"{L}.moe.idx"] = torch.zeros(1, dtype=torch.int64, device=x.device)

        self.add(f"{L}.moe.disp", "all_to_all", disp, [x_name, w_name, "tp_rank"] + self.spr,
                 [f"{L}.moe.recv", f"{L}.moe.rr", f"{L}.moe.idx"], i, "mlp", seg)

        def experts(env, L=L):
            w, rr = env[w_name], env[f"{L}.moe.rr"]
            k = rr.shape[-1] // 2
            w_gu, w_down = moe_ops.expert_weights(w, env[x_name].dtype)
            env[f"{L}.moe.y"] = routed(env[f"{L}.moe.recv"], rr[:, :k], rr[:, k:].long(), w_gu, w_down,
                                       w["expert_start"]).to(env[x_name].dtype)

        self.add(f"{L}.moe", "moe_routed", experts, [f"{L}.moe.recv", f"{L}.moe.rr", w_name, x_name],
                 [f"{L}.moe.y"], i, "mlp", seg)

        def comb(env, L=L):
            x, w, y = env[x_name], env[w_name], env[f"{L}.moe.y"]
            N = x.shape[0]
            if a2a_ok(env, N):
                part = x if self.sp(env) else x.reshape(lay.tp, N // lay.tp, x.shape[-1]).index_select(
                    0, env["tp_rank"])[0]
                S = part.shape[0]
                r = a2a_combine(_all_to_all(y), env[f"{L}.moe.idx"], S)
                out = (r + shared(part, w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"]).float()).to(x.dtype)
                env[f"{L}.my"] = out if self.sp(env) else _all_gather(out, "tp")
            else:
                r = _reduce_scatter(y, "world").float()
                env[f"{L}.my"] = (r + shared(x, w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"]).float()
                                  ).to(x.dtype)

        self.add(f"{L}.moe.comb", "all_to_all", comb, [x_name, w_name, f"{L}.moe.y", f"{L}.moe.idx", "tp_rank"]
                 + self.spr,
                 [f"{L}.my"], i, "mlp", seg)

    # ---- final mixer + lm_head (vocab parallel) + greedy argmax (+ world gather of the ids under split DP)
    def head(self, src, hc_w, layer="final", out="next_ids", last_row=True):
        self.flush()
        cfg, imp = self.cfg, self.imp
        HC, eps = cfg.hc_count, cfg.rms_norm_eps
        mix_fn = self.mix_fn
        pre = f"{out}." if out != "next_ids" else ""

        def final_mix(env, src=src):
            x, _ = hc_ops.call_mix(mix_fn, env[src], env[hc_w], eps, HC)
            x = self.tp_full(env, x)  # lm_head is vocab parallel: every TP rank needs every row
            if self.pre and last_row:
                x = x.index_select(0, env["last_row"])
            env[f"{pre}sample"] = x

        self.add(f"{pre}final_mix", "hc_mix_final", final_mix,
                 [src, hc_w] + (["last_row"] if self.pre and last_row else []) + self.spr, [f"{pre}sample"], layer,
                 "final")
        sample_k = self.sample_k if out == "next_ids" else 0  # MTP draft heads stay greedy
        hs = 1 if self.lay.split else 0
        tgt = f"{out}.local" if self.lay.split else out
        if (getattr(self.ecfg, "lm_head_world", "0") != "0" and self.lay.split and not sample_k and not self.win
                and out != "next_ids"):
            # plan 151 (EngineConfig.lm_head_world "mtp"): the MTP draft heads over the world vocab slices. seg 0: this
            # rank's part of its group's rows gathered over the world (`head_ops.world_rows_part`), then the kernel on
            # the rank's V/world slice consumes them (the gather's output is dead before the next collective, B05);
            # seg 1 (where the TP heads gather and combine): ONE world all-gather of the packed (value, id) pairs and
            # `head_ops.world_combine` -> this group's ids (tgt) and every group's (out, the TP heads' `ids.ag`
            # layout). The two TP gathers and `ids.ag` go. The kernel's and the combine's stage kinds name the kernel
            # variant (`head_ops.world_variant` of the head impl): regions of another variant never share a compiled
            # template (seg 1 included: a second variant's head regions, R8-R11 of the chain, all compile on their own).
            tp_, wv = self.lay.tp, head_ops.world_variant(imp["lm_head_argmax"])

            def rows_w(env):
                part = head_ops.world_rows_part(env[f"{pre}sample"], tp_, env["tp_rank"])
                env[f"{pre}xw"] = _all_gather(part, "world")

            self.add(f"{pre}lm_head.rows", "all_gather", rows_w, [f"{pre}sample", "tp_rank"], [f"{pre}xw"], layer,
                     "final")

            def lm_head_w(env):
                w = env["w.head"]
                assert w["lm_head_t_world"].shape[1] * self.lay.world <= head_ops.WORLD_ID_LIMIT  # fp32 ids exact
                v, i = head_ops.world_local_argmax(env[f"{pre}xw"], w["lm_head_t_world"], w["vocab_start_world"], wv)
                sliced = env[f"{pre}sample"].shape[0] % tp_ == 0  # as world_rows_part: [dp N] rows, else [world N]
                env[f"{pre}max_pack"] = head_ops.world_pack(v, i, self.lay.dp if sliced else self.lay.world)

            self.add(f"{pre}lm_head", f"lm_head_world.{wv or 'torch'}", lm_head_w,
                     [f"{pre}xw", f"{pre}sample", "w.head"], [f"{pre}max_pack"], layer, "final")

            def gather_w(env):
                env[f"{pre}all_pack"] = _all_gather(env[f"{pre}max_pack"], "world")  # [world, 2, R, N] fp32

            self.add(f"{pre}lm_head.ag", "all_gather", gather_w, [f"{pre}max_pack"], [f"{pre}all_pack"], layer,
                     "final", hs)

            def combine_w(env):
                env[tgt], env[out], _ = head_ops.world_combine(env[f"{pre}all_pack"], tp_, env["dp_rank"])

            self.add(f"{pre}argmax_combine", f"argmax_combine_world.{wv or 'torch'}", combine_w,
                     [f"{pre}all_pack", "dp_rank"], [tgt, out], layer, "final", hs)
            return
        if imp["lm_head_argmax"] == "nki_wt":
            self._head_nki_wt(pre, layer, sample_k, hs, tgt)
        else:
            self._head_gathers(pre, layer, sample_k, hs, tgt)
        if self.lay.split:
            # every rank learns every DP group's ids (rows of rank g*tp belong to group g)
            self.add(f"{pre}ids.ag", "all_gather",
                     lambda env: env.__setitem__(out, _all_gather(env[tgt].reshape(1, -1), "world")),
                     [tgt], [out], layer, "final", hs)


    def _head_gathers(self, pre, layer, sample_k, hs, tgt):
        """lm_head (+ local top-k for sample_k) with the head impl, then a gather per output: max_v / max_i (and
        top_v / top_i) all-gathered, argmax_combine (+ sample_rows)."""
        imp = self.imp
        lm_fn = head_ops.IMPLS["lm_head_argmax"][imp["lm_head_argmax"]]
        argmax_fn = head_ops.IMPLS["argmax_local"][imp["lm_head_argmax"]]
        cand = [f"{pre}top_v", f"{pre}top_i"] if sample_k else []

        def lm_head(env):
            w = env["w.head"]
            if not sample_k:
                env[f"{pre}max_v"], env[f"{pre}max_i"] = lm_fn(env[f"{pre}sample"], w["lm_head"], w["vocab_start"])
                return
            logits = F.linear(env[f"{pre}sample"], w["lm_head"])  # bf16, exactly what lm_head_argmax compares
            env[f"{pre}max_v"], env[f"{pre}max_i"] = argmax_fn(logits, w["vocab_start"])
            env[f"{pre}top_v"], env[f"{pre}top_i"] = samp_ops.local_topk(logits, sample_k, w["vocab_start"])

        self.add(f"{pre}lm_head", "lm_head_argmax", lm_head, [f"{pre}sample", "w.head"],
                 [f"{pre}max_v", f"{pre}max_i"] + cand, layer, "final")

        def gather(env):
            env[f"{pre}all_v"] = _all_gather(env[f"{pre}max_v"].reshape(1, -1))
            env[f"{pre}all_i"] = _all_gather(env[f"{pre}max_i"].reshape(1, -1))
            if sample_k:
                tv, ti = env[f"{pre}top_v"], env[f"{pre}top_i"]
                env[f"{pre}all_tv"] = _all_gather(tv.reshape(1, *tv.shape))
                env[f"{pre}all_ti"] = _all_gather(ti.reshape(1, *ti.shape))

        # The gather + combine run in their own region (seg 1) under split DP: inside the head region, with four TP
        # groups gathering concurrently, the combine intermittently read a stale (value, index) pair and picked the
        # runner-up token (identical hidden states, different ids across runs; logs/engine/full_test_dbg*.log).
        acand = [f"{pre}all_tv", f"{pre}all_ti"] if sample_k else []
        self.add(f"{pre}lm_head.ag", "all_gather", gather, [f"{pre}max_v", f"{pre}max_i"] + cand,
                 [f"{pre}all_v", f"{pre}all_i"] + acand, layer, "final", hs)

        def combine(env):
            ids = head_ops.argmax_combine(env[f"{pre}all_v"], env[f"{pre}all_i"])
            if sample_k:
                tv, ti = env[f"{pre}all_tv"], env[f"{pre}all_ti"]  # [tp, N, K]
                n = tv.shape[1]
                ids = samp_ops.sample_rows(tv.permute(1, 0, 2).reshape(n, -1), ti.permute(1, 0, 2).reshape(n, -1),
                                           env["samp"], ids, sample_k)
            env[tgt] = ids

        self.add(f"{pre}argmax_combine", "argmax_combine", combine,
                 [f"{pre}all_v", f"{pre}all_i"] + acand + (["samp"] if sample_k else []), [tgt], layer, "final", hs)

    def _head_nki_wt(self, pre, layer, sample_k, hs, tgt):
        """lm_head_argmax "nki_wt": the fused NKI lm_head kernels (ops/lm_head.py) on the transposed weight lm_head_t
        (weights.py; without the kernels lm_head and the BF16 torch forms). Greedy: lm_head + argmax, two gathers,
        argmax_combine. sample_k > 0: ONLY the local top-k (no argmax over [N, Vl]); (top_v, top_i) packed as int32
        bits into ONE all-gather; the greedy ids are the gathered candidates' lowest-id maximum."""

        def logits(w, x):
            return torch.matmul(x, w["lm_head_t"]) if "lm_head_t" in w else F.linear(x, w["lm_head"])

        if not sample_k:
            def lm_head(env):
                w = env["w.head"]
                x = env[f"{pre}sample"]
                if "lm_head_t" in w:
                    env[f"{pre}max_v"], env[f"{pre}max_i"] = head_ops.lm_head_argmax_nki_wt(
                        x, w["lm_head_t"], w["vocab_start"])
                else:
                    env[f"{pre}max_v"], env[f"{pre}max_i"] = head_ops.argmax_local_bf16(logits(w, x),
                                                                                        w["vocab_start"])

            self.add(f"{pre}lm_head", "lm_head_argmax", lm_head, [f"{pre}sample", "w.head"],
                     [f"{pre}max_v", f"{pre}max_i"], layer, "final")

            def gather(env):
                env[f"{pre}all_v"] = _all_gather(env[f"{pre}max_v"].reshape(1, -1))
                env[f"{pre}all_i"] = _all_gather(env[f"{pre}max_i"].reshape(1, -1))

            # own region under split DP: see _head_gathers
            self.add(f"{pre}lm_head.ag", "all_gather", gather, [f"{pre}max_v", f"{pre}max_i"],
                     [f"{pre}all_v", f"{pre}all_i"], layer, "final", hs)

            def combine(env):
                env[tgt] = head_ops.argmax_combine(env[f"{pre}all_v"], env[f"{pre}all_i"])

            self.add(f"{pre}argmax_combine", "argmax_combine", combine,
                     [f"{pre}all_v", f"{pre}all_i"], [tgt], layer, "final", hs)
            return

        def lm_head(env):
            w = env["w.head"]
            x = env[f"{pre}sample"]
            if "lm_head_t" in w:
                env[f"{pre}top_v"], env[f"{pre}top_i"] = samp_ops.lm_head_local_topk(
                    x, w["lm_head_t"], sample_k, w["vocab_start"])
            else:
                env[f"{pre}top_v"], env[f"{pre}top_i"] = samp_ops.local_topk_bf16(
                    logits(w, x), sample_k, w["vocab_start"])

        self.add(f"{pre}lm_head", "lm_head_argmax", lm_head, [f"{pre}sample", "w.head"],
                 [f"{pre}top_v", f"{pre}top_i"], layer, "final")

        def gather(env):
            tv, ti = env[f"{pre}top_v"], env[f"{pre}top_i"]
            pack = torch.stack([tv.contiguous().view(torch.int32), ti.to(torch.int32)], dim=0)  # [2, N, K] int32
            env[f"{pre}all_top"] = _all_gather(pack.reshape(1, *pack.shape))       # [tp, 2, N, K] int32

        self.add(f"{pre}lm_head.ag", "all_gather", gather, [f"{pre}top_v", f"{pre}top_i"],
                 [f"{pre}all_top"], layer, "final", hs)

        def combine(env):
            at = env[f"{pre}all_top"]                                              # [tp, 2, N, K] int32
            tv = at.contiguous().view(torch.float32)[:, 0]                         # [tp, N, K] fp32
            ti = at[:, 1]                                                          # [tp, N, K] int32
            n = tv.shape[1]
            cand_v = tv.permute(1, 0, 2).reshape(n, -1)                            # [N, tp * K]
            cand_i = ti.permute(1, 0, 2).reshape(n, -1)                            # [N, tp * K]
            _, greedy_ids = samp_ops.local_argmax_from_topk(cand_v, cand_i)
            env[tgt] = samp_ops.sample_rows(cand_v, cand_i, env["samp"], greedy_ids, sample_k)

        self.add(f"{pre}argmax_combine", "argmax_combine", combine,
                 [f"{pre}all_top", "samp"], [tgt], layer, "final", hs)


def build_stages(ecfg, cfg, weights, phase: str, L: int = 1, split_back: bool = False,
                 block_stride: int | None = None) -> list[Stage]:
    """Target-model stage list. phase "prefill": one request chunk of T tokens; "decode": B requests x L tokens.
    split_back: the sharded window prefill's QSA back in two key halves, a region per half and window (plan 60,
    `_Builder.back_split_stages`; the engine's stage list for `qsa_sh.union_pd_split` context buckets)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import block_stride as _block_stride

    stride = _block_stride(ecfg.granularity_for(phase)) if block_stride is None else int(block_stride)
    b = _Builder(ecfg, cfg, phase, L, split_back, block_stride=stride)
    b.embed("ids", "s.embed")
    if b.v2g_fidx:
        b.add("moe_fidx", "moe_fidx",
              lambda env, g=b.moe_groups: env.__setitem__("moe_fidx", decode_pd._v2g().fill_index_dev(
                  env["moe_live"], g)),
              ["moe_live"], ["moe_fidx"], "embed", "embed")
    prev = "s.embed"
    for i, lw in weights["layers"].items():
        prev = b.layer(i, lw, prev)
    b.head(prev, "w.final_hc")
    if b.rsag and b.lay.split and "mtp" in weights and not b.win:  # the MTP input needs every row of the final
        # streams (one TP group: sequence parallel only without MTP, `seq_parallel`); window mode's MTP step takes
        # each rank's own rows (its window)
        b.add("hidden.full", "all_gather", lambda env: env.__setitem__("hidden.full", b.tp_full(env, env[prev])),
              [prev] + b.spr, ["hidden.full"], "final", "final")
    return b.st


# Plan 81: the P/D prefill pool's MTP window step on a step where no request's delta ends (every request in it
# continues: Engine.mtp_front_step) needs only the MTP layer's QSA front, whose K / V / raw / comp writes are its only
# effect that outlives the step; its back, o_proj, MoE and head feed d1 alone, which such a step discards. The engine
# runs this key's front-only stage list there (`build_mtp_stages` front_only); final steps keep `mtp_prefill_key`.
MTP_FRONT_KEY = ("mtp_prefill", 1, "front")


def build_mtp_stages(ecfg, cfg, weights, phase: str, select_rows: bool = True, split_back: bool = False,
                     front_only: bool = False, compact_L: int = 0) -> list[Stage]:
    """MTP draft layer: rows t get (target hidden t, token t+1) at position t (reference/mtp.py).

    mtp_prefill: one chunk (hidden = the target prefill's last-layer streams `mtp.hsrc` [T, HC*H], tokens
    `mtp.ids` [T]); outputs `mtp.next_ids` at `last_row` and the MTP streams `Lmtp.out` [T, HC*H].
    mtp_decode: rows R; hidden rows `mtp.hsrc`[mtp.hrows] (target verify rows, or the previous draft step's
    `Lmtp.out`); tokens `mtp.ids` [R]; outputs `mtp.next_ids` [R] and `Lmtp.out` [R, HC*H].
    mtp_prefill in window mode (EngineConfig.pd_mtp): the target window step's inputs (positions, seq_end, last_row
    [W], block_table [W, .]) and moe_live; `mtp.hsrc` = the rank's own rows of the target's last-layer streams (its
    window, [Tw, HC*H]); tokens `mtp.ids0` [T] with `mtp.fill` [T] int64: rows >= 0 take the target step's sampled id
    `next_ids`.flatten()[fill] (a delta's last row: token c1 = y1, without a host round trip); outputs
    `mtp.next_ids` (per window, d1 at its last row). No `Lmtp.full`: nothing drafts further on the prefill engine.
    select_rows False: `mtp.hsrc` is already the R hidden rows (the decode chain, `build_chain_stages`).
    split_back (mtp_prefill in window mode, the engine's key ("mtp_prefill", 1, "h2") at a `qsa_sh.union_pd_split`
    bucket): the MTP layer's QSA back in two key halves as the target layers' (`_Builder.back_split_stages`; its
    pad-row masks with EngineConfig.union_pad_rows), not the masked scan `prefill_back` keeps at those buckets.
    front_only (mtp_prefill in window mode, the engine's MTP_FRONT_KEY; plan 81): the same stages up to the MTP
    layer's QSA front (fill, embed, prelude, attn mix, front: the cache writes), none of the back, o_proj, MoE or
    head, and `mtp.next_ids` zeros of the head's shape ([world, W] under split DP), which no reader uses."""
    assert not (front_only and (split_back or phase != "mtp_prefill")), (phase, split_back)
    assert not (compact_L and (front_only or split_back or phase != "mtp_decode")), (phase, compact_L, front_only,
                                                                                    split_back)
    b = _Builder(ecfg, cfg, phase, split_back=split_back, front_only=front_only)
    assert not front_only or b.win, "front_only: the P/D prefill's MTP window step (EngineConfig.pd_mtp)"
    HC, eps = cfg.hc_count, cfg.rms_norm_eps
    mw = weights["mtp"]
    if phase == "mtp_decode" and select_rows:
        b.add("mtp.hsel", "index_select",
              lambda env: env.__setitem__("mtp.h", env["mtp.hsrc"].index_select(0, env["mtp.hrows"])),
              ["mtp.hsrc", "mtp.hrows"], ["mtp.h"], "mtp", "embed")
        hname = "mtp.h"
    else:
        hname = "mtp.hsrc"
    if b.win:
        def fill(env):
            ids0, at = env["mtp.ids0"], env["mtp.fill"]
            y = env["next_ids"].reshape(-1).index_select(0, at.clamp(min=0)).to(ids0.dtype)
            env["mtp.ids"] = torch.where(at >= 0, y, ids0)

        b.add("mtp.fill", "index_select", fill, ["mtp.ids0", "mtp.fill", "next_ids"], ["mtp.ids"], "mtp", "embed")
    b.embed("mtp.ids", "mtp.e", layer="mtp", expand=False)

    def prelude(env):
        w = env["w.Lmtp.pre"]
        e = F.linear(_gemma_norm(env["mtp.e"], w["norm_embedding"], eps), w["fc_embedding"])
        hid = env[hname] if b.win else b.my_slice(env, env[hname])  # this rank's rows under sequence parallelism
        T = hid.shape[0]
        h = F.linear(_gemma_norm(hid, w["norm_hidden"], eps).view(T, HC, -1), w["fc_hidden"]).flatten(-2)
        env["mtp.s0"] = hc_ops.hc_combine_torch(h, e, None, HC)

    b.add("mtp.prelude", "mtp_prelude", prelude, ["mtp.e", hname, "w.Lmtp.pre"] + b.spr, ["mtp.s0"], "mtp",
          "embed")
    n_pre = len(b.st)
    prev = b.layer("mtp", mw, "mtp.s0", compact_L=compact_L)
    if front_only:
        return _front_only(b.st, ecfg.world if b.lay.split else 0, split_front=bool(b.v27_front))
    if phase == "mtp_prefill" and b.v27_front:
        # Separate mtp.fill..mtp.prelude (seg 0) from Lmtp.attn_mix..Lmtp.qsa_front (seg 1) so Lmtp.qsa_front
        # matches L3..L47's exact standalone QSA front template and avoids SBUF spill [NCC_INLA001] at T=4096 C=262k (j565).
        b.st[n_pre:] = [
            Stage(s.name, s.kind, s.fn, s.reads, s.writes, s.layer, s.part, s.seg + 1)
            if s.layer == "mtp" else s
            for s in b.st[n_pre:]
        ]
    b.head(prev, "w.Lmtp.final_hc", layer="mtp_final", out="mtp.next_ids")
    if b.rsag and not b.win:
        b.add("Lmtp.full", "all_gather", lambda env: env.__setitem__("Lmtp.full", b.tp_full(env, env[prev])),
              [prev] + b.spr, ["Lmtp.full"], "mtp_final", "final")
    return b.st


def _front_only(st: list[Stage], world: int, *, split_front: bool = False) -> list[Stage]:
    """The MTP window step's stages before its QSA back (the first stage reading the front's `Lmtp.q`: the one back,
    or half 0 of the split / chunk back), then a stage writing zeros as `mtp.next_ids` (int32, [world, W] when
    world, else [W]: the head's output shape, from `last_row` [W]) in the last front stage's layer / part / seg: at
    "layer" / "block" granularity it joins the front's region. It also lists as reads (unused) the kept stages'
    writes no kept stage reads (the front's q / gate / groups / valid): every region keeps an output at every
    granularity ("op": the select / concatenation stages), none of them a region output at "layer" / "block".
    split_front (V2 / V2.7 batched compress_write): place `Lmtp.qsa_front` + `mtp.next_ids.front_only` in `seg + 1`
    to avoid neuronx-cc LNC2 scheduler deadlock `[NCC_ISCH907]` (j535/j536: compiles in 1.9s, runs in 2.33ms)."""
    cut = next((k for k, s in enumerate(st) if "Lmtp.q" in s.reads), None)
    assert cut is not None and any("Lmtp.q" in s.writes for s in st[:cut]), [s.name for s in st]
    out = list(st[:cut])
    if split_front:
        out = [
            Stage(s.name, s.kind, s.fn, s.reads, s.writes, s.layer, s.part, s.seg + 1)
            if s.name == "Lmtp.qsa_front" else s
            for s in out
        ]
    assert not any(w.startswith(("Lmtp.ay", "Lmtp.out", "mtp.next_ids")) for s in out for w in s.writes)
    read = {r for s in out for r in s.reads}
    dead = tuple(dict.fromkeys(w for s in out for w in s.writes if w not in read))

    def zeros(env, world=world):
        ids = torch.zeros_like(env["last_row"], dtype=torch.int32)
        env["mtp.next_ids"] = ids.reshape(1, -1).expand(world, -1).contiguous() if world else ids

    lst = out[-1]
    out.append(Stage("mtp.next_ids.front_only", "mtp_front_only", zeros, ("last_row",) + dead, ("mtp.next_ids",),
                     lst.layer, lst.part, lst.seg))
    return out


# ------------------------------------------------------------------------------------ decode chain (plan 56 job 2)
CHAIN_PHASE = "decode_chain"


def _renamed(st: Stage, m: dict, prefix: str = "") -> Stage:
    """Stage `st` over renamed env names (m: old -> new; names not in m keep theirs): its function runs on a sub-env
    of its declared reads under their old names, and its declared writes are stored back under the new names (a
    stage reads and writes only what it declares: compiled regions pass exactly those). prefix: on its name and its
    layer (a later MTP pass is its own layer for the region cuts)."""
    rmap = tuple((r, m.get(r, r)) for r in st.reads)
    wmap = tuple((w, m.get(w, w)) for w in st.writes)
    # a stage function with `with_prefix` is rebuilt for the prefix (the fused decode MoE: its own kernel instance)
    fn0 = st.fn.with_prefix(prefix) if prefix and hasattr(st.fn, "with_prefix") else st.fn

    def fn(env, fn0=fn0, rmap=rmap, wmap=wmap):
        sub = {a: env[b] for a, b in rmap}
        fn0(sub)
        for a, b in wmap:
            env[b] = sub[a]

    return Stage(prefix + st.name, st.kind, fn, tuple(b for _, b in rmap), tuple(b for _, b in wmap),
                 f"{prefix}{st.layer}" if prefix else st.layer, st.part, st.seg)


def chain_accept(y, drafts, ndrafts, force, k: int):
    """Device-side acceptance of one verify step (the exact one-hot rule of `Engine.decode_step`): y [B, k+1] the
    verify rows' ids, drafts [B, k] (request b's drafts, padded), ndrafts [B] its real draft count, force [B] a forced
    count (accept=; clamped to ndrafts) or -1 (exact: d_j accepted while d_j == y_{j-1} and j <= ndrafts). Returns
    (acc [B] int64, the MTP pass-1 tokens [B, k+1]: the token the commit puts at each row's position + 1, i.e.
    d_{j+1} for j < acc, else y_j). Elementwise int ops only (no cumprod / sort)."""
    d = drafts.to(torch.int64)
    yy = y.to(torch.int64)
    nd = ndrafts.to(torch.int64)
    run = torch.ones_like(nd, dtype=torch.bool)
    acc = torch.zeros_like(nd)
    for j in range(k):
        run = run & (d[:, j] == yy[:, j]) & (nd > j)
        acc = acc + run.to(torch.int64)
    f = force.to(torch.int64)
    acc = torch.where(f >= 0, torch.minimum(f, nd), acc)
    j = torch.arange(k + 1, device=y.device).view(1, -1)
    dpad = torch.cat([d, yy[:, k:]], dim=1)
    tok = torch.where(j < acc.view(-1, 1), dpad, yy)
    return acc, tok


def chain_hidden(ecfg, weights) -> tuple:
    """(the verify's MTP input streams, the MTP layer's output streams): Engine.hidden / Engine.mtp_hidden."""
    rsag = seq_parallel(ecfg, "decode")
    hidden = "hidden.full" if rsag and "mtp" in weights else f"L{list(weights['layers'])[-1]}.out"
    return hidden, ("Lmtp.full" if seq_parallel(ecfg, "mtp_decode") else "Lmtp.out")


def build_chain_stages(ecfg, cfg, weights, L: int) -> list[Stage]:
    """One MTP decode step as ONE device chain (plan 56 job 2 (d)): the verify forward (B requests x L = k+1 rows,
    `build_stages` "decode"), device-side acceptance (`chain_accept` on the group's sampled ids; step inputs `drafts`
    [B, k], `ndrafts` [B], `acc_force` [B]), MTP pass 1 on all B x L rows (tokens: the commit's; hidden: the verify's
    final streams; positions, block tables and the MoE row mask: the verify's), then passes 2..k on one row per
    request gathered in-graph at the request's acceptance (row b*L + acc of pass 1, row b of a later pass: its id as
    the token, its MTP streams as the hidden, position seq_len + acc + i - 1, the request's block table; a padded
    request (verify position 0) stays at position 0; step input `chain.moe_live`: the B-row MoE mask). Pass i >= 2
    runs pass 1's stages under names prefixed `p{i}.` (`_renamed`). The step's one output `chain.out` [world, B*L +
    (k+1) B] (every DP group's [y (B*L), acc (B), d1 .. dk (B each)], gathered over the world once) replaces the
    verify and MTP heads' own id gathers (dropped). Nothing is read by the host between the forwards: at "block"
    granularity this is the "block-queued" chain (its regions queue back to back), at "step" granularity one region
    (one NEFF; the target head's gather and combine then share a region, which split DP cut apart once for a
    stale-pair read: see `_Builder.head`)."""
    lay = layout_of(ecfg)
    assert lay.split, "the decode chain gathers each DP group's results over the world (dp_mode split)"
    k = L - 1
    assert k >= 1 and getattr(ecfg, "mtp", False), "the decode chain is the MTP step"
    hidden, mtp_hidden = chain_hidden(ecfg, weights)

    def drop_id_gathers(stages, out):
        return [s for s in stages if not (s.kind == "all_gather" and tuple(s.writes) == (out,))]

    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import block_stride as _block_stride

    stride = _block_stride(ecfg.granularity_for(CHAIN_PHASE))
    st = drop_id_gathers(build_stages(ecfg, cfg, weights, "decode", L, block_stride=stride), "next_ids")
    y_loc = "next_ids.local"

    def accept(env):
        acc, tok = chain_accept(env[y_loc].view(-1, L), env["drafts"], env["ndrafts"], env["acc_force"], k)
        env["chain.acc"] = acc
        env["mtp.ids"] = tok.reshape(-1).to(env["drafts"].dtype)

    st.append(Stage("chain.accept", "mtp_accept", accept, (y_loc, "drafts", "ndrafts", "acc_force"),
                    ("chain.acc", "mtp.ids"), "chain", "final"))
    m1_base = drop_id_gathers(build_mtp_stages(ecfg, cfg, weights, "mtp_decode", select_rows=False), "mtp.next_ids")
    # EngineConfig.mtp_p1_compact (the 200M decode pool's): pass 1 on the B accepted rows after the MTP layer's
    # KV / raw / comp cache writes (B x L rows write, as uncompacted)
    compact_p1 = bool(
        getattr(ecfg, "mtp_p1_compact", False)
        and ecfg.kv_shards > 1
        and not seq_parallel(ecfg, "mtp_decode")
        and weights["mtp"]["kind"] == "qsa"
    )
    m1 = (
        drop_id_gathers(
            build_mtp_stages(ecfg, cfg, weights, "mtp_decode", select_rows=False, compact_L=L), "mtp.next_ids"
        )
        if compact_p1
        else m1_base
    )
    st += [_renamed(s, {"mtp.hsrc": hidden}) for s in m1]
    made = {w for s in m1_base for w in s.writes}
    prev_ids, prev_h, prev_rows = "mtp.next_ids.local", mtp_hidden, (1 if compact_p1 else L)
    for i in range(2, k + 1):
        p = f"p{i}."

        def gather(env, i=i, p=p, prev_ids=prev_ids, prev_h=prev_h, R=prev_rows):
            acc = env["chain.acc"]
            B = acc.shape[0]
            sel = torch.arange(B, device=acc.device) * R + (acc if R > 1 else 0)
            env[p + "mtp.ids"] = env[prev_ids].index_select(0, sel)
            env[p + "mtp.hsrc"] = env[prev_h].index_select(0, sel)
            pos = env["positions"].view(B, L)[:, 0].to(torch.int64)
            env[p + "positions"] = torch.where(pos > 0, pos + acc + (i - 1), 0).to(env["positions"].dtype)
            bt = env["block_tables"]
            env[p + "block_tables"] = bt.view(B, L, bt.shape[-1])[:, 0]

        st.append(Stage(f"{p}chain.gather", "index_select", gather,
                        ("chain.acc", prev_ids, prev_h, "positions", "block_tables"),
                        (p + "mtp.ids", p + "mtp.hsrc", p + "positions", p + "block_tables"), "chain", "final"))
        m = {n: p + n for n in made} | {"mtp.ids": p + "mtp.ids", "mtp.hsrc": p + "mtp.hsrc",
                                        "positions": p + "positions", "block_tables": p + "block_tables",
                                        "moe_live": "chain.moe_live"}
        st += [_renamed(s, m, prefix=p) for s in m1_base]
        prev_ids, prev_h, prev_rows = p + "mtp.next_ids.local", p + mtp_hidden, 1
    later = tuple(f"p{i}.mtp.next_ids.local" for i in range(2, k + 1))

    def pack(env, compact_p1=compact_p1):
        acc = env["chain.acc"]
        B = acc.shape[0]
        y = env[y_loc]
        if compact_p1:
            d1 = env["mtp.next_ids.local"].reshape(-1).to(y.dtype)
        else:
            sel = torch.arange(B, device=acc.device) * L + acc
            d1 = env["mtp.next_ids.local"].index_select(0, sel).to(y.dtype)
        parts = [y.reshape(-1), acc.to(y.dtype), d1]
        parts += [env[n].reshape(-1).to(y.dtype) for n in later]
        env["chain.out"] = _all_gather(torch.cat(parts).reshape(1, -1), "world")

    # seg 0: in the last pass's head-combine region (which already holds its id gather and combine)
    st.append(Stage("chain.out", "all_gather", pack, (y_loc, "chain.acc", "mtp.next_ids.local") + later,
                    ("chain.out",), "chain", "final"))
    return st


# ------------------------------------------------------------------------------------------ grouping
def _keys(stages: list[Stage], granularity: str):
    if granularity == "op":
        return list(range(len(stages)))
    if granularity == "step":  # the whole forward in one region (the decode chain: one NEFF per step)
        return [0] * len(stages)
    if granularity == "mixer":
        return [(s.layer, s.part, s.seg) for s in stages]
    if granularity == "layer":
        return [(s.layer, s.seg) for s in stages]
    if granularity == "gdn_layer":
        # Track 3B2 coarse prefill regions: merge a GDN layer's MoE segment (`seg = mlp_seg + 1`, added by
        # `moe_prefill` for esplit/prefill_v2) back into its preceding `mlp_mix` segment (111 -> 75 target regions).
        # Keeps strictly 1 MoE layer per region (`moe_prefill_v2.check_regions` / j231 clean) and strictly sequential
        # collectives (B05 / j298 clean), while preserving QSA front|back, MTP `split_front` (`NCC_ISCH907`), and
        # split-DP final head `seg 0|1` cuts.
        gdn_layers = {s.layer for s in stages if s.kind.startswith("gdn_")}
        mlp_seg: dict = {}
        for s in stages:
            if s.name.endswith((".mlp_mix", ".attn_combine")) or (
                s.kind in ("hc_combine_mix", "hc_mix") and s.part == "mlp"
            ):
                mlp_seg[s.layer] = s.seg
        keys = []
        for s in stages:
            seg = s.seg
            ms = mlp_seg.get(s.layer)
            if ms is not None and seg == ms + 1 and s.layer in gdn_layers:
                seg = ms
            keys.append((s.layer, seg))
        return keys
    # block: a new region starts at every QSA back stage (and at a forced head cut, seg 1 of the final head);
    # block_front: also at every QSA front stage;
    # block12_fast0 (the decode chain): 12-layer target blocks (cuts at every 3rd QSA back: L11, L23, L35, L47) and
    # fused MTP passes (no cut inside an MTP pass but the head's), with a 3-stage fast-ignition ramp:
    # R0 = [embed..L0] (1L, reads ids/g1/moe_live), R1 = [L1] (1L, reads ple_emb/ple_rows/slots), and
    # R2 = [L2..L3 front] (2L, reads positions/block_tables/comp_slots), hiding every deferred H2D & enqueue.
    front = granularity == "block_front"
    fast0 = granularity == "block12_fast0"
    keys, blk, prev_seg, prev_layer = [], 0, {}, None
    for s in stages:
        if fast0 and s.layer in (1, 2) and prev_layer == s.layer - 1:
            blk += 1
        elif s.kind.endswith("_back"):
            if not fast0 or s.layer == 3 or (isinstance(s.layer, int) and (s.layer // 4) % 3 == 2):
                blk += 1
        elif front and s.kind.endswith("_front"):
            blk += 1
        elif s.part == "final" and s.seg != prev_seg.get(s.layer, s.seg):
            blk += 1
        prev_seg[s.layer] = s.seg
        prev_layer = s.layer
        keys.append(blk)
    return keys


_LAYER_RE = re.compile(r"(?<=L)(\d+|mtp)(?=\.|$)")


def _canon(names, mapping):
    out = []
    for n in names:
        def sub(m):
            k = m.group(1)
            if k not in mapping:
                mapping[k] = f"@{len(mapping)}"
            return mapping[k]
        out.append(_LAYER_RE.sub(sub, n))
    return tuple(out)


def group_regions(stages: list[Stage], granularity: str, final_outputs=("next_ids",)) -> list[Region]:
    groups: list[list[Stage]] = []
    last = object()
    for s, k in zip(stages, _keys(stages, granularity)):
        if k != last:
            groups.append([])
            last = k
        groups[-1].append(s)
    regions = []
    for gi, g in enumerate(groups):
        produced, inputs = set(), []
        for s in g:
            for r in s.reads:
                if r not in produced and r not in inputs:
                    inputs.append(r)
            produced.update(s.writes)
        later = set(final_outputs)
        for g2 in groups[gi + 1 :]:
            for s in g2:
                later.update(s.reads)
        outputs = [w for s in g for w in s.writes if w in later]
        name = g[0].name if len(g) == 1 else f"{g[0].name}..{g[-1].name}"
        mp: dict = {}
        sig = tuple((s.kind,) + _canon(s.reads, mp) + ("->",) + _canon(s.writes, mp) for s in g)
        sig = sig + (_canon(inputs, mp), _canon(outputs, mp))
        regions.append(Region(name, g, tuple(inputs), tuple(outputs), kinds=tuple(s.kind for s in g), sig=sig))
    return regions


def release_schedule(regions: list[Region], final_outputs=("next_ids",)) -> list[tuple]:
    """Per region k: the region outputs whose last reader is region k (final outputs excluded); run_region_list
    drops them from the step's env once a wait covers region k."""
    last: dict = {}
    for k, r in enumerate(regions):
        for n in r.inputs:
            last[n] = k
    produced = {n for r in regions for n in r.outputs}
    out: list[list] = [[] for _ in regions]
    for n, k in last.items():
        if n in produced and n not in final_outputs:
            out[k].append(n)
    return [tuple(x) for x in out]


def run_region_list(regions: list[Region], env: dict, sync_every: int, wait, release=None, protect=(),
                    hook=None, lag: int = 0, materialize=None) -> int:
    """Launch `regions` in order, each on its inputs from `env`, adding its outputs to `env`. Every `sync_every`
    regions: wait on the latest region output (NRT caps queued executions at 63 per core; a long prefill would
    otherwise run far ahead), then, with `release` (release_schedule), drop from `env` every output whose last
    reader is at or before the waited region. A core runs its executions in order, so those readers are done and
    the dropped tensors' device memory is free again. Without it a step holds every region's outputs to its end:
    under per-layer regions that is all 48 layers' activations (the HC streams alone are 40 MiB per layer at
    T = 2048), which exhausted HBM in warm-up. Names in `protect` (caller inputs, weights, pools) are never
    dropped. hook(k, region, ms): per-region callback with the region's host time. Returns the number of
    collective regions.

    lag 0: the wait is on the region just launched, so every wait empties the core's queue (in prefill ~2 ms of
    idle device per wait: the read-back, the release, the next region's launch, the ranks' skew before its
    collective). lag L > 0 (sync_every 1): after launching region k, wait on region k - L, so L executions stay
    queued behind the wait; after the last launch the regions not yet waited on are waited on in order. Every
    region with outputs is still waited on once and in order, and a tensor is still dropped only once its producer
    and its last reader were waited on: dropping outputs whose own execution no wait reached (sync_every >= 2)
    leaves their device memory held by the runtime after the step (~0.95 MB per chunk token, dry run j77). At most
    L + 1 executions are queued per core."""
    assert sync_every >= 1 and lag >= 0 and (lag == 0 or sync_every == 1), (sync_every, lag)
    n_coll = 0
    pending = deque()  # (index, outputs) of the regions with outputs that no wait has reached yet, in launch order
    waitable = None  # (index, outputs) of the latest region with outputs at or before k - lag
    waited = -1  # index of the region the latest wait was on (a sync with no newer region waits on nothing)
    done = -1  # release[: done + 1] is applied

    def settle(target):
        nonlocal done, waited
        wait(target[1])
        _lc.CLOCK.observe(target[2])
        waited = target[0]
        if release is not None:
            for j in range(done + 1, target[0] + 1):
                for n in release[j]:
                    if n not in protect:
                        env.pop(n, None)
            done = target[0]

    for k, r in enumerate(regions):
        if materialize is not None:
            materialize(r)
        t = time.perf_counter()
        outs = r.fn(*[env[n] for n in r.inputs])
        st = _lc.CLOCK.stamp()
        env.update(zip(r.outputs, outs))
        n_coll += r.has_collective
        if r.outputs:
            pending.append((k, outs, st))
        while pending and pending[0][0] <= k - lag:
            waitable = pending.popleft()
        if k % sync_every == sync_every - 1 and waitable is not None and waitable[0] > waited:
            settle(waitable)
        if hook is not None:
            hook(k, r, (time.perf_counter() - t) * 1e3)
    while pending:  # lag > 0: the last `lag` regions with outputs, in order (empty at lag 0)
        settle(pending.popleft())
    return n_coll


# ------------------------------------------------------------------------------------------ direct-AOT dispatch
# EngineConfig.direct_aot (the 200M pools'): compile_region compiles through runtime.compile_direct_aot, whose
# DirectAOT invokes the captured AOTAutograd callable directly on steady-state launches (no Dynamo guards)
_DIRECT_AOT_TL = threading.local()
_MISS = object()
_SAFE_PRIM_TYPES = (bool, int, float, str, bytes, type(None), torch.dtype, torch.device,
                    torch.memory_format, torch.layout)


def _in_direct_aot_bypass() -> bool:
    return getattr(_DIRECT_AOT_TL, "depth", 0) > 0


@contextlib.contextmanager
def direct_aot_bypass():
    """Temporarily bypass DirectAOT fast dispatch & caching (used inside native_precompile / compile_only warmup)."""
    _DIRECT_AOT_TL.depth = getattr(_DIRECT_AOT_TL, "depth", 0) + 1
    try:
        yield
    finally:
        _DIRECT_AOT_TL.depth -= 1


def _tensor_spec(t: torch.Tensor) -> tuple:
    return (type(t), t.shape, t.stride(), t.dtype, t.device, t.storage_offset(), t.requires_grad)


def _extract_path(args: tuple, path: tuple):
    cur = args[path[0]]
    for k in path[1:]:
        cur = cur[k]
    return cur


def _try_weakref(t: torch.Tensor):
    try:
        return weakref.ref(t)
    except TypeError:
        return None


def _inspect_args(args: tuple):
    """Walk positional `args` -> `(meta_sig, tensor_paths, id_to_paths, all_specs, alias_key)`, or `None` if any leaf
    is an unsupported Python object (or NaN float). Deterministic traversal order; zero tensor refs stored in keys."""
    tensor_paths: list[tuple[tuple, torch.Tensor]] = []
    id_to_paths: dict[int, list[tuple]] = {}
    all_specs: list[tuple] = []

    def walk(x, path: tuple):
        if isinstance(x, torch.Tensor):
            tensor_paths.append((path, x))
            id_to_paths.setdefault(id(x), []).append(path)
            all_specs.append(_tensor_spec(x))
            return ("T",)
        tx = type(x)
        if tx is dict:
            keys = tuple(x.keys())
            items = []
            for k in keys:
                if not isinstance(k, _SAFE_PRIM_TYPES):
                    return None
                sub = walk(x[k], path + (k,))
                if sub is None:
                    return None
                items.append((type(k), k, sub))
            return ("D", tuple(items))
        if tx is tuple or tx is list:
            items = []
            for idx, v in enumerate(x):
                sub = walk(v, path + (idx,))
                if sub is None:
                    return None
                items.append(sub)
            return ("L" if tx is list else "U", tuple(items))
        if isinstance(x, _SAFE_PRIM_TYPES):
            if tx is float and math.isnan(x):
                return None
            return ("P", tx, x)
        return None

    sig_parts = []
    for i, a in enumerate(args):
        sub = walk(a, (i,))
        if sub is None:
            return None
        sig_parts.append(sub)
    meta_sig = tuple(sig_parts)
    alias_key = tuple(tuple(ps) for ps in id_to_paths.values() if len(ps) > 1)
    return meta_sig, tensor_paths, id_to_paths, tuple(all_specs), alias_key


def _build_out_adapter(out, result, flat_paths: tuple, real_flat: list, id_to_paths: dict):
    """Map `comp`'s raw return `out` -> `torch.compile(fn)`'s exact return `result`, or `None` if unadaptable."""
    if isinstance(result, torch.Tensor):
        if result is out:
            return "id", ()
        if isinstance(out, (tuple, list)) and len(out) == 1 and out[0] is result:
            return "item0", ()
        return None
    rt = type(result)
    if rt is tuple or rt is list:
        if isinstance(out, (tuple, list)):
            if len(out) == len(result) and all(a is b for a, b in zip(out, result)):
                if type(out) is rt:
                    return "id", ()
                return ("tuple" if rt is tuple else "list"), ()
            out_id_to_idx = {}
            for j, t in enumerate(out):
                out_id_to_idx.setdefault(id(t), j)
            flat_id_to_path = {}
            for p, t in zip(flat_paths, real_flat):
                flat_id_to_path.setdefault(id(t), p)
            omap = []
            for r_i in result:
                rid = id(r_i)
                if rid in out_id_to_idx:
                    omap.append(("out", out_id_to_idx[rid]))
                elif rid in flat_id_to_path:
                    # Map through `args` (not `flat`) so boxed `comp` clearing `flat` cannot break output rebuild.
                    omap.append(("arg", flat_id_to_path[rid]))
                elif len(id_to_paths.get(rid, ())) == 1:
                    omap.append(("arg", id_to_paths[rid][0]))
                else:
                    return None
            return ("rebuild_tuple" if rt is tuple else "rebuild_list"), tuple(omap)
    return None


def _adapt_output(out_kind: str, out_map: tuple, out, args: tuple):
    if out_kind == "id":
        return out
    if out_kind == "tuple":
        return tuple(out)
    if out_kind == "list":
        return list(out)
    if out_kind == "item0":
        return out[0]
    vals = [out[idx] if kind == "out" else _extract_path(args, idx) for kind, idx in out_map]
    return tuple(vals) if out_kind == "rebuild_tuple" else vals


@dataclass
class _DirectPlan:
    full_key: tuple
    comp: object
    is_boxed: bool
    n_args: int
    n_flat: int
    grad_enabled: bool
    flat_paths: tuple
    out_kind: str
    out_map: tuple
    arg_flat_slots: tuple  # per arg_idx: tuple[(flat_idx, sub_path), ...]


class _FastSlot:
    """Per-`Region` bound fast-path dispatcher for one `(region, bucket_key)`.

    Static `static_env` dicts/tensors are checked in C (`itemgetter` + `all(map(is_, ...))`) and pre-populated in
    `cached_flat`. Dynamic activation/step tensors are NEVER stored in `cached_flat` (zero HBM retention!)."""

    __slots__ = (
        "plan", "comp", "is_boxed", "n_args", "grad_enabled", "out_kind", "out_map",
        "cached_flat", "static_tensors", "st_mode", "st_i_or_g", "st_vals",
        "static_dicts", "weak_static_tensors", "weak_static_dicts",
        "prim_args", "dyn_tensors", "dyn_dicts", "static_tensor_ids", "check_dyn_alias",
    )

    def __init__(self, plan: _DirectPlan, cached_flat: list, static_tensors: tuple, static_dicts: tuple,
                 weak_static_tensors: tuple, weak_static_dicts: tuple, prim_args: tuple,
                 dyn_tensors: tuple, dyn_dicts: tuple, static_tensor_ids: frozenset):
        self.plan = plan
        self.comp = plan.comp
        self.is_boxed = plan.is_boxed
        self.n_args = plan.n_args
        self.grad_enabled = plan.grad_enabled
        self.out_kind = plan.out_kind
        self.out_map = plan.out_map
        self.cached_flat = cached_flat
        self.static_tensors = static_tensors
        nst = len(static_tensors)
        if nst == 0:
            self.st_mode, self.st_i_or_g, self.st_vals = 0, None, None
        elif nst == 1:
            self.st_mode = 1
            self.st_i_or_g, self.st_vals = static_tensors[0][:2]
        else:
            self.st_mode = 2
            self.st_i_or_g = _itemgetter(*(entry[0] for entry in static_tensors))
            self.st_vals = tuple(entry[1] for entry in static_tensors)
        self.static_dicts = static_dicts
        self.weak_static_tensors = weak_static_tensors
        self.weak_static_dicts = weak_static_dicts
        self.prim_args = prim_args
        self.dyn_tensors = dyn_tensors
        self.dyn_dicts = dyn_dicts
        self.static_tensor_ids = static_tensor_ids
        n_dyn = len(dyn_tensors) + sum(len(x[5]) for x in dyn_dicts)
        self.check_dyn_alias = n_dyn > 1

    def try_run(self, args: tuple):
        if len(args) != self.n_args or torch.is_grad_enabled() is not self.grad_enabled:
            return _MISS

        # 1. Strong static args (from Engine.static_env): pre-populated in cached_flat, identity-checked in C
        #    (matching static_dicts; Engine.static_env bare tensors never mutate shape/stride/offset/requires_grad).
        stm = self.st_mode
        if stm == 2:
            if not all(map(_op_is, self.st_i_or_g(args), self.st_vals)):
                return _MISS
        elif stm == 1:
            if args[self.st_i_or_g] is not self.st_vals:
                return _MISS
        try:
            for i, exp_d, n_keys, mode, k_or_g, t_vals, p_checks in self.static_dicts:
                d = args[i]
                if d is not exp_d or len(d) != n_keys:
                    return _MISS
                if mode == 2:
                    if not all(map(_op_is, k_or_g(d), t_vals)):
                        return _MISS
                elif mode == 1:
                    if d[k_or_g] is not t_vals:
                        return _MISS
                if p_checks:
                    for pk, pty, pv in p_checks:
                        v = d[pk]
                        if type(v) is not pty or v != pv:
                            return _MISS
        except KeyError:
            return _MISS

        for i, pty, pv in self.prim_args:
            v = args[i]
            if type(v) is not pty or v != pv:
                return _MISS

        # Allocate fresh flat list (shallow copy of pre-populated static template; dynamic slots start as None).
        flat = self.cached_flat.copy()

        # 2. Weak-static args (auto-promoted when static_names is absent; zero strong refs to any tensor/dict).
        for i, wr, shp, st, off, rg, fslots in self.weak_static_tensors:
            a = args[i]
            exp = wr()
            if (exp is None or a is not exp or a.shape != shp or a.stride() != st
                    or a.storage_offset() != off or a.requires_grad is not rg):
                return _MISS
            for j in fslots:
                flat[j] = a
        try:
            for i, exp_did, n_keys, mode, k_or_g, t_wrefs, flat_map, p_checks in self.weak_static_dicts:
                d = args[i]
                if type(d) is not dict or id(d) != exp_did or len(d) != n_keys:
                    return _MISS
                if mode == 2:
                    vals = k_or_g(d)
                    for v, wr in zip(vals, t_wrefs):
                        exp = wr()
                        if exp is None or v is not exp:
                            return _MISS
                    for fidx, vidx in flat_map:
                        flat[fidx] = vals[vidx]
                elif mode == 1:
                    v = d[k_or_g]
                    exp = t_wrefs()
                    if exp is None or v is not exp:
                        return _MISS
                    for fidx in flat_map:
                        flat[fidx] = v
                if p_checks:
                    for pk, pty, pv in p_checks:
                        v = d[pk]
                        if type(v) is not pty or v != pv:
                            return _MISS
        except KeyError:
            return _MISS

        # 3. Dynamic args (activations / per-step inputs): verify tensor metadata & non-aliasing, write into flat.
        seen_dyn = set() if self.check_dyn_alias else None
        s_ids = self.static_tensor_ids
        for i, j0, fslots, ty, shp, st, dt, dev, off, rg in self.dyn_tensors:
            t = args[i]
            if (type(t) is not ty or t.shape != shp or t.stride() != st
                    or t.dtype is not dt or t.device != dev
                    or t.storage_offset() != off or t.requires_grad is not rg):
                return _MISS
            tid = id(t)
            if s_ids and tid in s_ids:
                return _MISS
            if seen_dyn is not None:
                if tid in seen_dyn:
                    return _MISS
                seen_dyn.add(tid)
            if j0 >= 0:
                flat[j0] = t
            elif fslots:
                for j in fslots:
                    flat[j] = t

        for i, exp_keys, n_keys, mode, k_or_g, t_entries, p_checks in self.dyn_dicts:
            d = args[i]
            if type(d) is not dict or len(d) != n_keys or tuple(d) != exp_keys:
                return _MISS
            if mode == 2:
                vals = k_or_g(d)
            elif mode == 1:
                vals = (d[k_or_g],)
            else:
                vals = ()
            for t, (j0, fslots, ty, shp, st, dt, dev, off, rg) in zip(vals, t_entries):
                if (type(t) is not ty or t.shape != shp or t.stride() != st
                        or t.dtype is not dt or t.device != dev
                        or t.storage_offset() != off or t.requires_grad is not rg):
                    return _MISS
                tid = id(t)
                if s_ids and tid in s_ids:
                    return _MISS
                if seen_dyn is not None:
                    if tid in seen_dyn:
                        return _MISS
                    seen_dyn.add(tid)
                if j0 >= 0:
                    flat[j0] = t
                elif fslots:
                    for j in fslots:
                        flat[j] = t
            if p_checks:
                for pk, pty, pv in p_checks:
                    v = d[pk]
                    if type(v) is not pty or v != pv:
                        return _MISS

        out = self.comp(flat) if self.is_boxed else self.comp(*flat)
        return _adapt_output(self.out_kind, self.out_map, out, args)


def _build_fast_slot(plan: _DirectPlan, args: tuple, alias_key: tuple,
                     strong_static: frozenset[int], weak_static: frozenset[int]) -> _FastSlot | None:
    """Build a per-`Region` `_FastSlot` when `args` consists of tensors, 1-level dicts, and primitives (no aliasing).
    Returns `None` for nested containers / aliased inputs (those still hit `_DirectPlan` without Dynamo)."""
    if alias_key:
        return None
    cached_flat: list = [None] * plan.n_flat
    static_tensors = []
    static_dicts = []
    weak_static_tensors = []
    weak_static_dicts = []
    prim_args = []
    dyn_tensors = []
    dyn_dicts = []
    static_ids = set()

    for i, a in enumerate(args):
        fslots_raw = plan.arg_flat_slots[i]
        if isinstance(a, torch.Tensor):
            fslots = tuple(j for j, _ in fslots_raw)
            if i in strong_static:
                for j in fslots:
                    cached_flat[j] = a
                static_tensors.append((i, a))
                static_ids.add(id(a))
            else:
                ty, shp, st, dt, dev, off, rg = _tensor_spec(a)
                if i in weak_static:
                    wr = _try_weakref(a)
                    if wr is not None:
                        weak_static_tensors.append((i, wr, shp, st, off, rg, fslots))
                        static_ids.add(id(a))
                    else:
                        j0 = fslots[0] if len(fslots) == 1 else -1
                        dyn_tensors.append((i, j0, fslots, ty, shp, st, dt, dev, off, rg))
                else:
                    j0 = fslots[0] if len(fslots) == 1 else -1
                    dyn_tensors.append((i, j0, fslots, ty, shp, st, dt, dev, off, rg))
        elif type(a) is dict:
            # Fast slot supports 1-level dicts whose values are tensors or safe primitives (covers 100% of Engine args).
            keys = tuple(a.keys())
            t_keys = []
            t_vals = []
            p_checks = []
            for k in keys:
                v = a[k]
                if isinstance(v, torch.Tensor):
                    t_keys.append(k)
                    t_vals.append(v)
                elif isinstance(v, _SAFE_PRIM_TYPES):
                    p_checks.append((k, type(v), v))
                else:
                    return None
            key_to_vidx = {k: idx for idx, k in enumerate(t_keys)}
            key_to_fslots: dict = {}
            for j, sub in fslots_raw:
                if len(sub) != 1:
                    return None
                key_to_fslots.setdefault(sub[0], []).append(j)
            p_checks_t = tuple(p_checks)
            nt = len(t_keys)
            if i in strong_static:
                for k, js in key_to_fslots.items():
                    t_v = a[k]
                    for j in js:
                        cached_flat[j] = t_v
                for tv in t_vals:
                    static_ids.add(id(tv))
                if nt == 0:
                    static_dicts.append((i, a, len(keys), 0, None, None, p_checks_t))
                elif nt == 1:
                    static_dicts.append((i, a, len(keys), 1, t_keys[0], t_vals[0], p_checks_t))
                else:
                    static_dicts.append((i, a, len(keys), 2, _itemgetter(*t_keys), tuple(t_vals), p_checks_t))
            elif i in weak_static:
                wrefs = [_try_weakref(tv) for tv in t_vals]
                if all(wr is not None for wr in wrefs):
                    for tv in t_vals:
                        static_ids.add(id(tv))
                    if nt == 0:
                        weak_static_dicts.append((i, id(a), len(keys), 0, None, None, (), p_checks_t))
                    elif nt == 1:
                        fm = tuple(key_to_fslots.get(t_keys[0], ()))
                        weak_static_dicts.append((i, id(a), len(keys), 1, t_keys[0], wrefs[0], fm, p_checks_t))
                    else:
                        fm = tuple((j, key_to_vidx[sub[0]]) for j, sub in fslots_raw)
                        weak_static_dicts.append((i, id(a), len(keys), 2, _itemgetter(*t_keys),
                                                  tuple(wrefs), fm, p_checks_t))
                else:
                    t_entries = []
                    for k, tv in zip(t_keys, t_vals):
                        js = tuple(key_to_fslots.get(k, ()))
                        j0 = js[0] if len(js) == 1 else -1
                        t_entries.append((j0, js) + _tensor_spec(tv))
                    mode = 0 if nt == 0 else (1 if nt == 1 else 2)
                    k_or_g = None if nt == 0 else (t_keys[0] if nt == 1 else _itemgetter(*t_keys))
                    dyn_dicts.append((i, keys, len(keys), mode, k_or_g, tuple(t_entries), p_checks_t))
            else:
                t_entries = []
                for k, tv in zip(t_keys, t_vals):
                    js = tuple(key_to_fslots.get(k, ()))
                    j0 = js[0] if len(js) == 1 else -1
                    t_entries.append((j0, js) + _tensor_spec(tv))
                mode = 0 if nt == 0 else (1 if nt == 1 else 2)
                k_or_g = None if nt == 0 else (t_keys[0] if nt == 1 else _itemgetter(*t_keys))
                dyn_dicts.append((i, keys, len(keys), mode, k_or_g, tuple(t_entries), p_checks_t))
        elif isinstance(a, _SAFE_PRIM_TYPES):
            prim_args.append((i, type(a), a))
        else:
            return None

    return _FastSlot(
        plan, cached_flat, tuple(static_tensors), tuple(static_dicts),
        tuple(weak_static_tensors), tuple(weak_static_dicts), tuple(prim_args),
        tuple(dyn_tensors), tuple(dyn_dicts), frozenset(static_ids),
    )


def _snapshot_arg_weak(args: tuple) -> tuple:
    """Capture non-owning `(id, weakrefs)` per arg to safely detect persistent objects across calls (0 strong refs)."""
    snap = []
    for a in args:
        if isinstance(a, torch.Tensor):
            snap.append(("T", id(a), _try_weakref(a)))
        elif type(a) is dict:
            t_wrefs = tuple((k, _try_weakref(v)) for k, v in a.items() if isinstance(v, torch.Tensor))
            snap.append(("D", id(a), len(a), t_wrefs))
        else:
            snap.append(("O", id(a), None))
    return tuple(snap)


def _match_weak_static(prev_snap: tuple, args: tuple) -> frozenset[int]:
    """Arg indices whose object `id()` AND live tensor weakrefs survived unchanged across two separate calls."""
    out = []
    for i, (rec, a) in enumerate(zip(prev_snap, args)):
        kind = rec[0]
        if kind == "T":
            _, pid, wr = rec
            exp = wr() if wr is not None else None
            if exp is not None and id(a) == pid and a is exp:
                out.append(i)
        elif kind == "D":
            _, pid, n_keys, t_wrefs = rec
            if type(a) is dict and id(a) == pid and len(a) == n_keys:
                try:
                    ok = True
                    for k, wr in t_wrefs:
                        exp = wr() if wr is not None else None
                        if exp is None or a[k] is not exp:
                            ok = False
                            break
                    if ok:
                        out.append(i)
                except KeyError:
                    pass
    return frozenset(out)


class DirectAOTRegion:
    """Per-`Region` bound fast-path dispatcher sharing one template-level `DirectAOT` (zero duplicate compiles)."""

    def __init__(self, aot: "DirectAOT", static_arg_indices: frozenset[int] | None = None):
        self.aot = aot
        self._static_arg_indices = static_arg_indices
        self._slots: dict[tuple, _FastSlot] = {}
        self._last_slot: _FastSlot | None = None
        self._prev_weak: dict[tuple, tuple] = {}
        self._promoted: set[tuple] = set()

    @property
    def stats(self) -> dict:
        return self.aot.stats

    def _exec_plan(self, plan: _DirectPlan, args: tuple):
        flat = [_extract_path(args, p) for p in plan.flat_paths]
        out = plan.comp(flat) if plan.is_boxed else plan.comp(*flat)
        return _adapt_output(plan.out_kind, plan.out_map, out, args)

    def __call__(self, *args, **kwargs):
        aot = self.aot
        if kwargs or aot._should_bypass():
            return aot._call_dynamo_bypass(*args, **kwargs)

        # Ultra-fast steady-state MRU path: ~10 us/region (C itemgetter+is_ on static dicts, 8 dynamic tensor checks).
        slot = self._last_slot
        if slot is not None:
            res = slot.try_run(args)
            if res is not _MISS:
                aot.stats["fast_hits"] += 1
                aot.stats["hits"] += 1
                return res

        inspected = _inspect_args(args)
        if inspected is None:
            return aot._record_fallback("unsupported_arg", *args)
        meta_sig, _, id_to_paths, all_specs, alias_key = inspected
        full_key = (torch.is_grad_enabled(), meta_sig, all_specs, alias_key)

        # Check other cached buckets on this region instance (e.g., B=16 C=131k <-> B=8 C=65k switch).
        slot = self._slots.get(full_key)
        if slot is not None:
            res = slot.try_run(args)
            if res is not _MISS:
                self._last_slot = slot
                aot.stats["fast_hits"] += 1
                aot.stats["hits"] += 1
                return res
            # Same full_key (same shapes/dtypes/meta) but a static dict/tensor was mutated or replaced -> rebuild slot
            # without calling Dynamo! (Demote mutated weak-static args to dynamic to prevent thrashing.)
            strong = self._static_arg_indices if self._static_arg_indices is not None else frozenset()
            rebuilt = _build_fast_slot(slot.plan, args, alias_key, strong, frozenset())
            if rebuilt is not None:
                self._slots[full_key] = rebuilt
                self._last_slot = rebuilt
                res = rebuilt.try_run(args)
                if res is not _MISS:
                    aot.stats["template_hits"] += 1
                    aot.stats["hits"] += 1
                    return res
            aot.stats["template_hits"] += 1
            aot.stats["hits"] += 1
            return self._exec_plan(slot.plan, args)

        # Check template-level plan cache (shared across all 11 block regions L3..L7 .. L43..L47 -> ZERO recompiles!).
        plan = aot._plans.get(full_key)
        if plan is not None:
            aot.stats["template_hits"] += 1
            aot.stats["hits"] += 1
            if self._static_arg_indices is not None:
                new_slot = _build_fast_slot(plan, args, alias_key, self._static_arg_indices, frozenset())
                if new_slot is not None:
                    self._slots[full_key] = new_slot
                    self._last_slot = new_slot
                    res = new_slot.try_run(args)
                    if res is not _MISS:
                        return res
            elif full_key not in self._promoted:
                prev = self._prev_weak.get(full_key)
                if prev is None:
                    self._prev_weak[full_key] = _snapshot_arg_weak(args)
                else:
                    weak_st = _match_weak_static(prev, args)
                    self._prev_weak.pop(full_key, None)
                    self._promoted.add(full_key)
                    new_slot = _build_fast_slot(plan, args, alias_key, frozenset(), weak_st)
                    if new_slot is not None:
                        self._slots[full_key] = new_slot
                        self._last_slot = new_slot
                        res = new_slot.try_run(args)
                        if res is not _MISS:
                            return res
            return self._exec_plan(plan, args)

        # Cold bucket: trace & compile ONCE through PyTorch Dynamo, capture (comp, real_flat, out), register plan.
        result, plan = aot._compile_and_cache(args, full_key, id_to_paths, alias_key)
        if plan is not None:
            if self._static_arg_indices is not None:
                new_slot = _build_fast_slot(plan, args, alias_key, self._static_arg_indices, frozenset())
                if new_slot is not None:
                    self._slots[full_key] = new_slot
                    self._last_slot = new_slot
            else:
                self._prev_weak[full_key] = _snapshot_arg_weak(args)
        return result


class DirectAOT:
    """Template-level Direct-AOT wrapper around `torch.compile(..., fullgraph=True, dynamic=False)`.

    Captures the exact live `(comp, is_boxed, real_flat, out)` invocation emitted by Dynamo on first trace (100%
    FakeTensor-safe because capture runs inside `capture_wrapper` on real tensors, NOT on `example_inputs`!), builds
    a verified extraction + output plan, and shares compiled NEFFs across every `Region` bound via `.bind()`."""

    def __init__(self, fn, backend, *, compile_kwargs: dict | None = None, bypass_check=None,
                 static_arg_indices: frozenset[int] | None = None):
        self._fn = fn
        self._backend_fn = torch._dynamo.lookup_backend(backend) if isinstance(backend, str) else backend
        self._bypass_check = bypass_check
        self._capture_stack: list[list] = []
        self._plans: dict[tuple, _DirectPlan] = {}
        self.stats: dict = {
            "hits": 0, "fast_hits": 0, "template_hits": 0,
            "dynamo_calls": 0, "compiles": 0, "fallbacks": 0, "fallback_reasons": {},
        }

        def spy_backend(gm, example_inputs):
            self.stats["compiles"] += 1
            comp = self._backend_fn(gm, example_inputs)
            is_boxed = bool(getattr(comp, "_boxed_call", False))

            def capture_wrapper(*call_args):
                stack = self._capture_stack
                if not stack:
                    return comp(*call_args)
                # Detect actual runtime boxing (some PyTorch versions set `_boxed_call=True` on `aot_autograd`
                # wrappers yet invoke `capture_wrapper(*flat_args)` unboxed!). Snapshot BEFORE `comp` in case a
                # genuinely boxed callable clears `call_args[0]` in place.
                actually_boxed = is_boxed and len(call_args) == 1 and isinstance(call_args[0], list)
                flat_snap = list(call_args[0]) if actually_boxed else list(call_args)
                out = comp(*call_args)
                stack[-1].append((comp, actually_boxed, flat_snap, out))
                return out

            if is_boxed:
                capture_wrapper._boxed_call = True
            return capture_wrapper

        kw = dict(compile_kwargs or {})
        kw.setdefault("fullgraph", True)
        kw.setdefault("dynamic", False)
        self._compiled = torch.compile(fn, backend=spy_backend, **kw)
        self._default_region = DirectAOTRegion(self, static_arg_indices=static_arg_indices)

    def bind(self, *, static_arg_indices: frozenset[int] | None = None) -> DirectAOTRegion:
        """Create a per-`Region` fast-path dispatcher sharing this template's compiled `_DirectPlan` cache."""
        return DirectAOTRegion(self, static_arg_indices=static_arg_indices)

    def _should_bypass(self) -> bool:
        if _in_direct_aot_bypass():
            return True
        if self._bypass_check is not None:
            try:
                return bool(self._bypass_check())
            except Exception:
                return False
        return False

    def _call_dynamo_bypass(self, *args, **kwargs):
        self.stats["dynamo_calls"] += 1
        return self._compiled(*args, **kwargs)

    def _record_fallback(self, reason: str, *args):
        self.stats["fallbacks"] += 1
        fr = self.stats["fallback_reasons"]
        fr[reason] = fr.get(reason, 0) + 1
        self.stats["dynamo_calls"] += 1
        return self._compiled(*args)

    def _compile_and_cache(self, args: tuple, full_key: tuple, id_to_paths: dict, alias_key: tuple):
        frame: list = []
        self._capture_stack.append(frame)
        self.stats["dynamo_calls"] += 1
        try:
            result = self._compiled(*args)
        finally:
            self._capture_stack.pop()

        if len(frame) != 1:
            self.stats["fallbacks"] += 1
            fr = self.stats["fallback_reasons"]
            r = "empty_capture" if not frame else "multi_graph"
            fr[r] = fr.get(r, 0) + 1
            return result, None

        comp, is_boxed, real_flat, out = frame[0]
        flat_paths = []
        for t in real_flat:
            ps = id_to_paths.get(id(t))
            if not ps:
                # Lifted global/closure tensor not present in `*args`: refuse to bypass Dynamo for soundness.
                self.stats["fallbacks"] += 1
                fr = self.stats["fallback_reasons"]
                fr["unmatched_input"] = fr.get("unmatched_input", 0) + 1
                return result, None
            # When len(ps) > 1, all paths in ps alias the exact same tensor object; alias_key in full_key enforces
            # that this plan only hits when those exact paths alias at runtime too.
            flat_paths.append(ps[0])
        flat_paths_t = tuple(flat_paths)

        adapted = _build_out_adapter(out, result, flat_paths_t, real_flat, id_to_paths)
        if adapted is None:
            self.stats["fallbacks"] += 1
            fr = self.stats["fallback_reasons"]
            fr["unmatched_output"] = fr.get("unmatched_output", 0) + 1
            return result, None
        out_kind, out_map = adapted

        per_arg: list[list] = [[] for _ in range(len(args))]
        for j, p in enumerate(flat_paths_t):
            per_arg[p[0]].append((j, p[1:]))
        arg_flat_slots = tuple(tuple(x) for x in per_arg)

        plan = _DirectPlan(
            full_key=full_key,
            comp=comp,
            is_boxed=is_boxed,
            n_args=len(args),
            n_flat=len(flat_paths_t),
            grad_enabled=full_key[0],
            flat_paths=flat_paths_t,
            out_kind=out_kind,
            out_map=out_map,
            arg_flat_slots=arg_flat_slots,
        )
        self._plans[full_key] = plan
        return result, plan

    def __call__(self, *args, **kwargs):
        return self._default_region(*args, **kwargs)


def direct_aot_stats(regions) -> dict:
    """Aggregate DirectAOT hit/compile/fallback statistics across a list/iterable of `Region`s (deduping templates)."""
    seen: set[int] = set()
    tot = {"templates": 0, "regions": 0, "hits": 0, "fast_hits": 0, "template_hits": 0,
           "dynamo_calls": 0, "compiles": 0, "fallbacks": 0, "fallback_reasons": {}}
    for r in regions:
        fn = getattr(r, "fn", r)
        aot = fn.aot if isinstance(fn, DirectAOTRegion) else (fn if isinstance(fn, DirectAOT) else None)
        if aot is None:
            continue
        tot["regions"] += 1
        if id(aot) in seen:
            continue
        seen.add(id(aot))
        tot["templates"] += 1
        st = aot.stats
        for k in ("hits", "fast_hits", "template_hits", "dynamo_calls", "compiles", "fallbacks"):
            tot[k] += st[k]
        for rk, rv in st["fallback_reasons"].items():
            tot["fallback_reasons"][rk] = tot["fallback_reasons"].get(rk, 0) + rv
    return tot


def _contig(t):
    return t.contiguous() if isinstance(t, torch.Tensor) else t


def compile_region(region: Region, compile_fn=None, templates: dict | None = None, static_names=None,
                   direct_aot: bool = False) -> Region:
    """Compile `region` (positional inputs in region.inputs order) or reuse a template with the same signature.
    `static_names`: optional set of `region.inputs` names known to reside in `Engine.static_env` (enables DirectAOT's
    C-speed static-dict fast path with zero dynamic activation retention). direct_aot (EngineConfig.direct_aot):
    without compile_fn, compile through runtime.compile_direct_aot instead of runtime.compile."""
    static_idx = (
        frozenset(i for i, n in enumerate(region.inputs) if n in static_names)
        if static_names is not None else None
    )
    if templates is not None and region.sig in templates:
        t = templates[region.sig]
        if isinstance(t.fn, DirectAOTRegion):
            region.fn = t.fn.aot.bind(static_arg_indices=static_idx)
        elif isinstance(t.fn, DirectAOT):
            region.fn = t.fn.bind(static_arg_indices=static_idx)
        else:
            region.fn = t.fn
        region.template = t.name
        return region
    stages, outs, ins = region.stages, region.outputs, region.inputs

    def region_fn(*args):
        env = dict(zip(ins, args))
        for s in stages:
            s.fn(env)
        return tuple(_contig(env[n]) for n in outs)

    # One code object per template: dynamo keeps its cache (and guards) per code object.
    nm = "region_" + re.sub(r"\W", "_", region.name)
    code = region_fn.__code__.replace(co_name=nm, co_qualname=nm)
    f = types.FunctionType(code, region_fn.__globals__, nm, None, region_fn.__closure__)
    if compile_fn is None:  # the device runtime (imported here so the stage builders import on a CPU-only host)
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

        compile_fn = rt.compile_direct_aot if direct_aot else rt.compile
    compiled = compile_fn(f)
    if isinstance(compiled, DirectAOT):
        region.fn = compiled.bind(static_arg_indices=static_idx)
    elif isinstance(compiled, DirectAOTRegion):
        region.fn = compiled.aot.bind(static_arg_indices=static_idx)
    else:
        region.fn = compiled
    region.template = region.name
    if templates is not None:
        templates[region.sig] = region
    return region


def tensors_only(w: dict) -> dict:
    return {k: v for k, v in w.items() if isinstance(v, torch.Tensor)}


__all__ = ["Stage", "Region", "build_stages", "build_mtp_stages", "group_regions", "compile_region", "set_group",
           "set_groups", "tensors_only", "Layout", "layout_of", "F", "DirectAOT", "DirectAOTRegion",
           "direct_aot_bypass", "direct_aot_stats"]
