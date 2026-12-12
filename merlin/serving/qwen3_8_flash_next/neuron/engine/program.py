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
    (+ all-gather over the TP group when sliced); in prefill-like phases the rows of idle groups (step input
    `moe_live` = 0.0, `moe_live_rows`) get no routed-expert work. PLE (ple_table "device"): the n-gram ids (int32)
    are all-gathered the same way, the local table rows gathered, and the partial embeddings reduce-scattered; with
    ple_table "host" the step input `ple_emb` already holds the group's rows (no PLE collective). The step's next ids are
    all-gathered over the world at the end so every rank (and the SPMD scheduler) sees every group's tokens.

Regions with the same canonical signature (stage kinds + names with layer ids renamed) share one compiled function
("template"): the 36 GDN layers trace and compile once per shape, not 36 times.
"""

from __future__ import annotations

import re
import time
import types
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import hyperconnection as hc_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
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

    @property
    def has_collective(self) -> bool:
        return any(k in COLLECTIVE_KINDS for k in self.kinds)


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


def _ag_tp(x):
    return _all_gather(x, "tp")


@dataclass(frozen=True)
class Layout:
    world: int
    tp: int
    split: bool  # attention-DP with per-group tokens

    @property
    def dp(self) -> int:
        return self.world // self.tp

    def sliced(self, n: int) -> bool:
        return n % self.tp == 0


def layout_of(ecfg) -> Layout:
    return Layout(ecfg.world, ecfg.tp, ecfg.dp_mode == "split" and ecfg.world > ecfg.tp)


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


def world_gather_rows(x, lay: Layout, tp_rank):
    """Tokens of every TP group for a world-sharded op (split DP). x [N, ...] replicated within the TP group."""
    N = x.shape[0]
    if lay.sliced(N):
        part = x.reshape(lay.tp, N // lay.tp, *x.shape[1:]).index_select(0, tp_rank)[0]
        return _all_gather(part, "world")  # [dp*N] group-major
    return _all_gather(x, "world")  # [world*N]: every rank's copy


def moe_live_rows(lay: Layout, busy: list[bool], T: int) -> torch.Tensor:
    """Step input `moe_live` of a prefill-like forward: fp32 (CPU) 1.0 / 0.0 per world-gathered MoE row of the T-row
    chunk, 1.0 for the rows of a DP group with a chunk (busy[g]), 0.0 for an idle group's rows. Rows follow
    `world_gather_rows`: split DP, group-major T rows per group when sliced (T % tp == 0), else tp copies of each
    group's T rows; without split DP the group's own T rows (busy[0]). A busy group's pad tail stays 1.0."""
    if not lay.split:
        return torch.full((T,), 1.0 if busy[0] else 0.0, dtype=torch.float32)
    rep = T if lay.sliced(T) else lay.tp * T
    return torch.tensor([1.0 if b else 0.0 for b in busy], dtype=torch.float32).repeat_interleave(rep)


# Per-group row counts N whose duplicated world gather ("dup": N % tp != 0) runs a deduplicated world block: measured
# at profile X decode B = 4 (128 gathered rows -> 16 unique rows, where routed_auto picks `active` over `einsum_all`).
DEDUP_ROWS = (4,)


def dedup_rows(lay: Layout, n: int) -> bool:
    """A world block over n rows per group runs on each group's unique rows (static on shapes): split DP, n in
    DEDUP_ROWS and not sliced, so `world_gather_rows` returned every rank's copy, [world * n] in world rank order."""
    return lay.split and n in DEDUP_ROWS and not lay.sliced(n)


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
    def __init__(self, ecfg, cfg, phase: str, L: int = 1):
        self.ecfg, self.cfg, self.phase, self.L = ecfg, cfg, phase, L
        self.lay = layout_of(ecfg)
        self.imp = ecfg.impls
        self.st: list[Stage] = []
        self.mix_fn = hc_ops.IMPLS["hc_mix"][self.imp["hc_mix"]]
        # hc_mix "nki_fused": every HC combine is fused into the HC mix that consumes its streams (hc_nki
        # combine+mix kernel): attn combine + mlp mix inside a layer, and a layer's mlp combine + the next layer's
        # attn mix when no PLE block sits between them. `pending` holds a deferred mlp combine
        # (streams, block out, inj, out name, layer, part, seg) until its consumer is known.
        self.fuse = self.imp["hc_mix"] == "nki_fused"
        self.pending = None
        # "prefill"-like phases have one chunk per group; "decode"-like have rows = B*L
        self.pre = phase in ("prefill", "mtp_prefill")
        # Sequence parallel (`seq_parallel`): the HC streams are token-sharded over the TP group between mixers (each
        # rank holds rows [t*N/tp, (t+1)*N/tp)); the mixer input is all-gathered, its partial output reduce-scattered.
        # Applies when N % tp == 0, else all-reduce (N = rows).
        self.rsag = seq_parallel(ecfg, phase)
        self.spr = ["positions", "tp_rank"] if self.rsag else []
        self.sharded = getattr(ecfg, "kv_shards", 1) > 1  # QSA cache stored once per TP group (qsa_sharded)
        self.sample_k = getattr(ecfg, "sample_k", 0)      # exact on-device sampling in the target head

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

    def add(self, name, kind, fn, reads, writes, layer, part, seg=0):
        self.st.append(Stage(name, kind, fn, tuple(reads), tuple(writes), layer, part, seg))

    # ---- MoE-style world collectives (replicate: all-reduce; split: gather / scatter)
    def world_block(self, name, x_name, out_name, compute, kind, reads, layer, part, seg=0, x_slice=False,
                    dedup=False):
        """compute(env, rows) -> partial [M, H]; result (summed over the world) -> env[out_name] [N, H].
        x_slice: x is already this rank's token slice (sequence parallel) -> plain world all-gather / reduce-scatter
        and the result stays a slice. dedup: when the gather duplicated the rows (N in DEDUP_ROWS, see
        `dedup_rows`), compute runs on each group's unique rows and its partial is expanded back."""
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
        def gather(env):
            if x_slice and self.sp(env):
                env[f"{name}.rows"] = _all_gather(env[x_name], "world")
            elif lay.split:
                env[f"{name}.rows"] = world_gather_rows(env[x_name], lay, env["tp_rank"])
            else:
                env[f"{name}.rows"] = env[x_name]

        self.add(f"{name}.ag", "all_gather", gather, [x_name, "tp_rank"] + self.spr, [f"{name}.rows"], layer, part,
                 seg)
        def run(env):
            rows = env[f"{name}.rows"]
            n = env[x_name].shape[0] if dedup else 0  # x_name is a declared read only with dedup
            if dedup and not (x_slice and self.sp(env)) and dedup_rows(lay, n):
                env[f"{name}.part"] = expand_rows(compute(env, unique_rows(rows, n, lay)), n, lay)
            else:
                env[f"{name}.part"] = compute(env, rows)

        self.add(f"{name}", kind, run, [f"{name}.rows"] + reads + ([x_name] + self.spr if dedup else []),
                 [f"{name}.part"], layer, part, seg)

        def scatter(env):
            if x_slice and self.sp(env):
                env[out_name] = _reduce_scatter(env[f"{name}.part"], "world")
            elif lay.split:
                env[out_name] = world_scatter_rows(env[f"{name}.part"], env[x_name].shape[0], lay)
            else:
                env[out_name] = _all_reduce(env[f"{name}.part"], "world")

        self.add(f"{name}.rs", "reduce_scatter", scatter, [f"{name}.part", x_name] + self.spr, [out_name], layer,
                 part, seg)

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

        def ple_post(env, L=L, src=prev, emb_name=emb_name):
            w = env[f"w.{L}.ple"]
            pool = env[f"ple_conv.{L}"]
            streams = self.tp_full(env, env[src])  # the dilated conv runs along the full chunk
            C = streams.shape[-1]
            if self.pre:
                sl = env["slot"]
                s3 = streams.view(1, -1, C)
            else:
                sl = env["slots"]
                s3 = streams.view(-1, Lt, C)
            state = pool[sl]  # [B, Ls, C]
            emb = env[emb_name].to(streams.dtype).view(*s3.shape[:2], -1)
            key, value = ple_ops.ple_project_torch(emb, w["key"], w["value"])
            gated, conv_in = ple_ops.ple_gate_torch(key, value, s3, w["norm_key"], w["norm_query"],
                                                    w["norm_conv"], eps, HC)
            conv, new_state = ple_ops.ple_short_conv_torch(conv_in, w["conv"], state, cfg.ple_conv_dilation)
            Ls = state.shape[1]
            if self.pre:
                # state at the last REAL token (padded tail excluded), as gdn_causal_conv1d(n_valid)
                full = torch.cat([state[0].to(conv_in.dtype), conv_in[0]], dim=0)
                new_state = gdn_ops._gather_rows(full, env["n_valid"], Ls)[None]
                pool[sl] = new_state.to(pool.dtype)
            elif Lt == 1:
                pool[env["out_slots"].reshape(-1)] = new_state.to(pool.dtype)
            else:
                # MTP verify: the state after token j of request b -> out_slots[b, j]
                full = torch.cat([state.to(conv_in.dtype), conv_in], dim=1)  # [B, Ls+Lt, C]
                states = torch.stack([full[:, j + 1 : j + 1 + Ls] for j in range(Lt)], dim=1)  # [B, Lt, Ls, C]
                pool[env["out_slots"].reshape(-1)] = states.reshape(-1, Ls, C).to(pool.dtype)
            env[f"{L}.s_ple"] = self.my_slice(env, ple_ops.ple_residual_torch(s3, gated, conv).view_as(streams))

        reads = [prev, emb_name, f"w.{L}.ple", f"ple_conv.{L}"] + self.spr
        reads += ["slot", "n_valid"] if self.pre else ["slots", "out_slots"]
        self.add(f"{L}.ple_post", "ple_post", ple_post, reads, [f"{L}.s_ple"], i, "ple")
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
    def layer(self, i, lw, prev):
        cfg, imp, ecfg, phase = self.cfg, self.imp, self.ecfg, self.phase
        H, HC, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
        L = f"L{i}"
        mix_fn, Lt = self.mix_fn, self.L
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
            if self.pre:
                def gdn(env, L=L, dims=dims):
                    env[f"{L}.ay_part"] = gdn_ops.gdn_prefill(
                        env[f"{L}.ax"], env[f"w.{L}.gdn"], env[f"gdn_conv.{L}"], env[f"gdn_ssm.{L}"], env["slot"],
                        env["n_valid"], dims, impl=imp["gdn_prefill"])
                reads = [f"{L}.ax", f"w.{L}.gdn", f"gdn_conv.{L}", f"gdn_ssm.{L}", "slot", "n_valid"]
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
            if self.pre:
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
                        env[f"w.{L}.qsa"]["o_proj"], ag=_ag_kv, rs=_rs_kv, attn_impl=imp["qsa_prefill_attn"])
                fr = [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", "seq_end", bt, "kv_shard",
                      "tp_rank"]
            else:
                def front(env, L=L):
                    out = qsa_sh.decode_front(
                        env[f"{L}.ax"], env[f"w.{L}.qsa"], env[f"qsa_cache.{L}"], env["rope_tab"], env["positions"],
                        env["block_tables"], env["kv_shard"], ag=_ag_kv, gid_tab=env["qsa_gid"],
                        select_impl=imp["qsa_decode_select"], scores_impl=imp["qsa_decode_scores"])
                    for n, t in zip(fw, out):
                        env[n] = t

                def back(env, L=L):
                    env[f"{L}.ay_part"] = qsa_sh.decode_back(
                        env[f"{L}.q"], env[f"{L}.gate"], env[f"{L}.groups"], env[f"{L}.valid"],
                        env[f"qsa_cache.{L}"], env["positions"], env["block_tables"], env["kv_shard"],
                        env[f"w.{L}.qsa"]["o_proj"], ag=_ag_kv, rs=_rs_kv, attn_impl=imp["qsa_decode_attn"])
                fr = [f"{L}.ax", f"w.{L}.qsa", f"qsa_cache.{L}", "rope_tab", "positions", bt, "kv_shard", "qsa_gid"]
            br = fw + [f"qsa_cache.{L}", "positions", bt, "kv_shard", f"w.{L}.qsa"]
            self.add(f"{L}.qsa_front", f"qsa_{qa}_front", front, fr, fw, i, "attn", 0)
            seg = 1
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
                        env[f"{L}.valid"], env[f"qsa_cache.{L}"], env["positions"], bt, env[f"w.{L}.qsa"]["o_proj"],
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
                        env[f"qsa_cache.{L}"], env["positions"], env["block_tables"], env[f"w.{L}.qsa"]["o_proj"],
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
        if self.fuse:  # attn combine + mlp mix in one kernel
            def mlp_cmix(env, L=L, src=prev):
                env[f"{L}.s_attn"], env[f"{L}.mx"], env[f"{L}.minj"] = hc_ops.hc_combine_mix_nki(
                    env[src], env[f"{L}.ay"], env[f"{L}.ainj"], env[f"w.{L}.mlp_hc"], eps, HC)

            self.add(f"{L}.mlp_mix", "hc_combine_mix", mlp_cmix, [prev, f"{L}.ay", f"{L}.ainj", f"w.{L}.mlp_hc"],
                     [f"{L}.s_attn", f"{L}.mx", f"{L}.minj"], i, "mlp", seg)
        else:
            self.add(f"{L}.attn_combine", "hc_combine",
                     lambda env, L=L, src=prev: env.__setitem__(
                         f"{L}.s_attn", hc_ops.hc_combine_torch(env[src], env[f"{L}.ay"], env[f"{L}.ainj"], HC)),
                     [prev, f"{L}.ay", f"{L}.ainj"], [f"{L}.s_attn"], i, "attn", seg)

            def mlp_mix(env, L=L):
                x, inj = hc_ops.call_mix(mix_fn, env[f"{L}.s_attn"], env[f"w.{L}.mlp_hc"], eps, HC)
                env[f"{L}.mx"], env[f"{L}.minj"] = x, inj

            self.add(f"{L}.mlp_mix", "hc_mix", mlp_mix, [f"{L}.s_attn", f"w.{L}.mlp_hc"], [f"{L}.mx", f"{L}.minj"],
                     i, "mlp", seg)

        if self.lay.split and getattr(ecfg, "moe_dispatch", "all_gather") == "all_to_all":
            self.moe_a2a(L, i, seg)
        else:
            if self.pre:  # round 10: rows of idle DP groups (step input moe_live = 0.0) get no routed-expert work
                def moe(env, rows, L=L):
                    return moe_ops.moe_block(rows, env[f"w.{L}.moe"], imp["moe_router"], imp["moe_routed"],
                                             imp["moe_shared"], live=env["moe_live"])
                reads = [f"w.{L}.moe", "moe_live"]
            else:
                def moe(env, rows, L=L):
                    return moe_ops.moe_block(rows, env[f"w.{L}.moe"], imp["moe_router"], imp["moe_routed"],
                                             imp["moe_shared"])
                reads = [f"w.{L}.moe"]

            self.world_block(f"{L}.moe", f"{L}.mx", f"{L}.my", moe, "moe_block", reads, i, "mlp", seg,
                             x_slice=self.rsag, dedup=not self.pre)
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
        cf = getattr(ecfg, "moe_a2a_cf", 2.0)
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
        lm_fn = head_ops.IMPLS["lm_head_argmax"][imp["lm_head_argmax"]]
        sample_k = self.sample_k if out == "next_ids" else 0  # MTP draft heads stay greedy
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
        hs = 1 if self.lay.split else 0
        acand = [f"{pre}all_tv", f"{pre}all_ti"] if sample_k else []
        self.add(f"{pre}lm_head.ag", "all_gather", gather, [f"{pre}max_v", f"{pre}max_i"] + cand,
                 [f"{pre}all_v", f"{pre}all_i"] + acand, layer, "final", hs)
        tgt = f"{out}.local" if self.lay.split else out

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
        if self.lay.split:
            # every rank learns every DP group's ids (rows of rank g*tp belong to group g)
            self.add(f"{pre}ids.ag", "all_gather",
                     lambda env: env.__setitem__(out, _all_gather(env[tgt].reshape(1, -1), "world")),
                     [tgt], [out], layer, "final", hs)


def build_stages(ecfg, cfg, weights, phase: str, L: int = 1) -> list[Stage]:
    """Target-model stage list. phase "prefill": one request chunk of T tokens; "decode": B requests x L tokens."""
    b = _Builder(ecfg, cfg, phase, L)
    b.embed("ids", "s.embed")
    prev = "s.embed"
    for i, lw in weights["layers"].items():
        prev = b.layer(i, lw, prev)
    b.head(prev, "w.final_hc")
    if b.rsag and b.lay.split and "mtp" in weights:  # the MTP input needs every row of the final streams (one TP
        # group: sequence parallel only without MTP, `seq_parallel`)
        b.add("hidden.full", "all_gather", lambda env: env.__setitem__("hidden.full", b.tp_full(env, env[prev])),
              [prev] + b.spr, ["hidden.full"], "final", "final")
    return b.st


def build_mtp_stages(ecfg, cfg, weights, phase: str) -> list[Stage]:
    """MTP draft layer: rows t get (target hidden t, token t+1) at position t (reference/mtp.py).

    mtp_prefill: one chunk (hidden = the target prefill's last-layer streams `mtp.hsrc` [T, HC*H], tokens
    `mtp.ids` [T]); outputs `mtp.next_ids` at `last_row` and the MTP streams `Lmtp.out` [T, HC*H].
    mtp_decode: rows R; hidden rows `mtp.hsrc`[mtp.hrows] (target verify rows, or the previous draft step's
    `Lmtp.out`); tokens `mtp.ids` [R]; outputs `mtp.next_ids` [R] and `Lmtp.out` [R, HC*H]."""
    b = _Builder(ecfg, cfg, phase)
    HC, eps = cfg.hc_count, cfg.rms_norm_eps
    mw = weights["mtp"]
    if phase == "mtp_decode":
        b.add("mtp.hsel", "index_select",
              lambda env: env.__setitem__("mtp.h", env["mtp.hsrc"].index_select(0, env["mtp.hrows"])),
              ["mtp.hsrc", "mtp.hrows"], ["mtp.h"], "mtp", "embed")
        hname = "mtp.h"
    else:
        hname = "mtp.hsrc"
    b.embed("mtp.ids", "mtp.e", layer="mtp", expand=False)

    def prelude(env):
        w = env["w.Lmtp.pre"]
        e = F.linear(_gemma_norm(env["mtp.e"], w["norm_embedding"], eps), w["fc_embedding"])
        hid = b.my_slice(env, env[hname])  # this rank's rows under sequence parallelism
        T = hid.shape[0]
        h = F.linear(_gemma_norm(hid, w["norm_hidden"], eps).view(T, HC, -1), w["fc_hidden"]).flatten(-2)
        env["mtp.s0"] = hc_ops.hc_combine_torch(h, e, None, HC)

    b.add("mtp.prelude", "mtp_prelude", prelude, ["mtp.e", hname, "w.Lmtp.pre"] + b.spr, ["mtp.s0"], "mtp",
          "embed")
    prev = b.layer("mtp", mw, "mtp.s0")
    b.head(prev, "w.Lmtp.final_hc", layer="mtp_final", out="mtp.next_ids")
    if b.rsag:
        b.add("Lmtp.full", "all_gather", lambda env: env.__setitem__("Lmtp.full", b.tp_full(env, env[prev])),
              [prev] + b.spr, ["Lmtp.full"], "mtp_final", "final")
    return b.st


# ------------------------------------------------------------------------------------------ grouping
def _keys(stages: list[Stage], granularity: str):
    if granularity == "op":
        return list(range(len(stages)))
    if granularity == "mixer":
        return [(s.layer, s.part, s.seg) for s in stages]
    if granularity == "layer":
        return [(s.layer, s.seg) for s in stages]
    # block: a new region starts at every QSA back stage (and at a forced head cut, seg 1 of the final head)
    keys, blk, prev_seg = [], 0, {}
    for s in stages:
        if s.kind.endswith("_back"):
            blk += 1
        elif s.part == "final" and s.seg != prev_seg.get(s.layer, s.seg):
            blk += 1
        prev_seg[s.layer] = s.seg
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
                    hook=None, lag: int = 0) -> int:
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
        waited = target[0]
        if release is not None:
            for j in range(done + 1, target[0] + 1):
                for n in release[j]:
                    if n not in protect:
                        env.pop(n, None)
            done = target[0]

    for k, r in enumerate(regions):
        t = time.perf_counter()
        outs = r.fn(*[env[n] for n in r.inputs])
        env.update(zip(r.outputs, outs))
        n_coll += r.has_collective
        if r.outputs:
            pending.append((k, outs))
        while pending and pending[0][0] <= k - lag:
            waitable = pending.popleft()
        if k % sync_every == sync_every - 1 and waitable is not None and waitable[0] > waited:
            settle(waitable)
        if hook is not None:
            hook(k, r, (time.perf_counter() - t) * 1e3)
    while pending:  # lag > 0: the last `lag` regions with outputs, in order (empty at lag 0)
        settle(pending.popleft())
    return n_coll


def _contig(t):
    return t.contiguous() if isinstance(t, torch.Tensor) else t


def compile_region(region: Region, compile_fn=None, templates: dict | None = None) -> Region:
    """Compile `region` (positional inputs in region.inputs order) or reuse a template with the same signature."""
    if templates is not None and region.sig in templates:
        t = templates[region.sig]
        region.fn, region.template = t.fn, t.name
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

        compile_fn = rt.compile
    region.fn = compile_fn(f)
    region.template = region.name
    if templates is not None:
        templates[region.sig] = region
    return region


def tensors_only(w: dict) -> dict:
    return {k: v for k, v in w.items() if isinstance(v, torch.Tensor)}


__all__ = ["Stage", "Region", "build_stages", "build_mtp_stages", "group_regions", "compile_region", "set_group",
           "set_groups", "tensors_only", "Layout", "layout_of", "F"]
