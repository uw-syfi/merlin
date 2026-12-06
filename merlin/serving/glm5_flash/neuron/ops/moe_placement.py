"""Round 13 (plan step 1, done deterministically): expert placement of the MoE layers, 9 experts per EP rank, no
replicas (moe.md "Expert placement (round 13)").

`moe_placement.json` is a byte copy of the shipped table `campaigns/glm8k1k/round13/tick13/placement_r13.json` (Tick 13:
fitted on round 12's seed-1 routing dump, validated on seed 0, the evaluator's prompts). It is loaded and validated
here once per process, never recomputed. Per MoE layer L (3..44, key str(L)) and EP rank r (0..31, the rank within a
replica; both replicas use the same table), `experts(L, r)` is the list of the 9 global expert ids rank r holds, in
table order: slot s of the rank's stacked experts (`moe.shard_ffn`) is expert experts(L, r)[s]. The 32 lists of a layer
are a partition of 0..287. This replaces the contiguous placement (rank r held experts 9r..9r+8, `e0` = 9r); every
kernel keeps round 11's shapes (E_L = 9).

Device tensor per (layer, rank): `slot_ids` [9] fp32, the global id of each slot (`slot_ids`; the same shape and dtype
on every rank, so all ranks share one compiled graph: the per-rank placement enters only as this tensor, as `e0` did
before). The in-graph slot mapping (`moe.local_affinities_dense` at decode, `moe.local_affinities` at prefill) is an
fp32 compare of the routing ids against `slot_ids` plus `where`: ids < 2^24 are exact in fp32, and the top-8 ids of a
row are distinct, so each (row, slot) sums at most one nonzero term (exact). No integer compare, scatter or host read.

`python_affinities` is the plain-Python reference of that mapping, built from the table's lists only (independent of
the tensor code): the CPU tests and the startup self-test (`moe_m32_router` / `moe_m64_router`) compare the device
mapping against it bit for bit.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import torch

TABLE = Path(__file__).with_name("moe_placement.json")
SOURCE = "campaigns/glm8k1k/round13/tick13/placement_r13.json"  # the shipped table (TABLE is its byte copy)
VERSION = 2
N_EXPERTS = 288
EP_RANKS = 32  # EP ranks per replica (world 32); a MoE shard at any other world raises (moe.shard_ffn)
EXPERTS_PER_RANK = 9  # E_L: round 11's kernel shapes (no replica slot)
REPLICAS_PER_RANK = 0
MOE_LAYERS = tuple(range(3, 45))
# gpu-mtp plan 4 stage 3: the MTP layer (checkpoint layers.45, a MoE layer outside the 45 main layers) has no table of
# its own: it uses layer 44's tables (placement, prefill copy, decode copies). Any of the tables' partitions is a valid
# placement for any MoE layer of 288 experts (the tables' integrity holds per partition; only the load balance is
# layer 44's); `table_layer` maps a layer to the table it reads.
MTP_LAYER = 45
MTP_TABLE_LAYER = 44


def table_layer(L: int) -> int:
    """The table layer of MoE layer L: L itself for 3..44, MTP_TABLE_LAYER for the MTP layer."""
    return MTP_TABLE_LAYER if L == MTP_LAYER else L


def validate(d: dict) -> dict:
    """The table's integrity (raises ValueError): the header (version 2, 288 experts, 32 EP ranks, 9 experts per rank,
    0 replicas per rank), the MoE layers 3..44 as keys, per layer 32 lists of 9 expert ids forming a partition of
    0..287. -> {layer: ((9 ids) x 32)} (tuples, table order)."""

    def check(ok, msg):
        if not ok:
            raise ValueError(f"moe placement table: {msg}")

    head = {"version": VERSION, "experts": N_EXPERTS, "ep_ranks": EP_RANKS, "experts_per_rank": EXPERTS_PER_RANK,
            "replicas_per_rank": REPLICAS_PER_RANK}
    got = {k: d.get(k) for k in head}
    check(all(type(got[k]) is int and got[k] == v for k, v in head.items()), f"header {got} != {head}")
    layers = d.get("layers")
    check(isinstance(layers, dict) and sorted(layers) == sorted(str(L) for L in MOE_LAYERS),
          f"layer keys {sorted(layers or {}, key=str)} != the MoE layers 3..44")
    out = {}
    for L in MOE_LAYERS:
        t = layers[str(L)]
        check(isinstance(t, dict) and set(t) == {"experts"}, f"layer {L}: expected exactly the key 'experts'")
        ex = t["experts"]
        check(isinstance(ex, list) and len(ex) == EP_RANKS
              and all(isinstance(r, list) and len(r) == EXPERTS_PER_RANK for r in ex),
              f"layer {L}: experts must be {EP_RANKS} lists of {EXPERTS_PER_RANK} ids")
        flat = [e for r in ex for e in r]
        check(all(type(e) is int for e in flat), f"layer {L}: expert ids must be ints")
        check(sorted(flat) == list(range(N_EXPERTS)), f"layer {L}: the 32 lists are not a partition of 0..287")
        out[L] = tuple(tuple(r) for r in ex)
    return out


@functools.lru_cache(maxsize=None)
def table(path: str | None = None) -> dict:
    """{layer: ((9 ids) x 32)} of the engine's table (default `TABLE`), loaded and validated once per process."""
    return validate(json.loads(Path(path or TABLE).read_text()))


def experts(L: int, rank: int) -> list[int]:
    """The 9 global expert ids EP rank `rank` (0..31, the rank within a replica) holds in MoE layer L, in table order
    (slot s = experts(L, rank)[s])."""
    L = table_layer(L)
    if L not in MOE_LAYERS:
        raise KeyError(f"layer {L} is not a MoE layer (3..44)")
    if not 0 <= rank < EP_RANKS:
        raise ValueError(f"EP rank {rank} outside 0..{EP_RANKS - 1}")
    return list(table()[L][rank])


def owner(L: int) -> dict:
    """{global expert id: the EP rank that holds it} of MoE layer L."""
    return {e: r for r in range(EP_RANKS) for e in experts(L, r)}


def slot_ids(L: int, rank: int) -> torch.Tensor:
    """The device tensor of (layer L, EP rank `rank`): [9] fp32, the global id of each slot (exact in fp32)."""
    return torch.tensor(experts(L, rank), dtype=torch.float32)


def python_affinities(wts, ids, L: int, rank: int) -> torch.Tensor:
    """Plain-Python reference of the slot mapping from the table's lists (no tensor op): aff [M, 9] fp32 with aff[t, s]
    = the routing weight row t gives expert experts(L, rank)[s] (0 if unselected). wts / ids: [M, k] tensors or nested
    lists (the top-k ids of a row are distinct)."""
    slot_of = {e: s for s, e in enumerate(experts(L, rank))}
    ids_l = [[int(e) for e in row] for row in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    wts_l = [[float(v) for v in row] for row in (wts.float().tolist() if hasattr(wts, "tolist") else wts)]
    out = []
    for row, wrow in zip(ids_l, wts_l):
        a = [0.0] * EXPERTS_PER_RANK
        for e, v in zip(row, wrow):
            s = slot_of.get(e)
            if s is not None:
                a[s] += v  # fp32 value -> Python float -> fp32: exact (one term per slot)
        out.append(a)
    return torch.tensor(out, dtype=torch.float32).view(len(ids_l), EXPERTS_PER_RANK)


# --------------------------------------------------------------------------------------------- prefill copy slot (plan 14)
#
# Prefill only: every EP rank holds one more expert per MoE layer, a COPY of an expert another rank holds, named by the
# static table `moe_prefill_copies.json` (32 copies per layer; the decode table above and every decode path are
# unchanged: decode keeps the 9 table slots). At prefill the rank's slots are its 9 table experts plus the copy (E_L 10,
# `prefill_experts`). An expert e held by P_e ranks (its table rank, part j = 0, and its c_e copies, parts j = 1..c_e in
# ascending EP rank) has its routed rows of every prefill FFN call split among them by the row's position in its chunk:
# gathered row t (group g's rows are [g * POS_PERIOD, (g + 1) * POS_PERIOD): the engine's prefill chunk, whose start is
# a multiple of it) goes to the holder with
#     j == (t mod POS_PERIOD) mod P_e
# Exactly one holder takes each (row, expert) pair; the rule reads only the row's own position, so the rank that computes
# a token's expert (and hence the fp32 world sum of its partials) does not depend on the other rows of the call
# (isolation: concurrent = sequential, bit for bit as in the parent) and is deterministic. With positions interleaved,
# each holder gets ~n_e / P_e of the expert's rows. The rule enters the graph as a static per-rank 0/1 mask
# `pf_keep` [POS_PERIOD, 10] (built here on the host in integers): no division or modulo on the device.

POS_PERIOD = 4096  # rows per DP group of a prefill FFN call (settings.CHUNK, the only prefill bucket)
PREFILL_TABLE = Path(__file__).with_name("moe_prefill_copies.json")
PREFILL_VERSION = 1
COPY_SLOTS_PER_RANK = 1
PREFILL_SLOTS = EXPERTS_PER_RANK + COPY_SLOTS_PER_RANK  # 10


def validate_prefill(d: dict) -> dict:
    """The copy table's integrity (raises ValueError): header (version 1, 288 experts, 32 EP ranks, 1 copy slot per
    rank), the MoE layers 3..44, per layer 32 copy expert ids (one per rank), each a valid expert id that the rank does
    not already hold in the decode table. -> {layer: (32 ids)}."""

    def check(ok, msg):
        if not ok:
            raise ValueError(f"moe prefill copy table: {msg}")

    head = {"version": PREFILL_VERSION, "experts": N_EXPERTS, "ep_ranks": EP_RANKS,
            "copy_slots_per_rank": COPY_SLOTS_PER_RANK}
    got = {k: d.get(k) for k in head}
    check(all(type(got[k]) is int and got[k] == v for k, v in head.items()), f"header {got} != {head}")
    layers = d.get("layers")
    check(isinstance(layers, dict) and sorted(layers) == sorted(str(L) for L in MOE_LAYERS),
          f"layer keys {sorted(layers or {}, key=str)} != the MoE layers 3..44")
    out = {}
    for L in MOE_LAYERS:
        t = layers[str(L)]
        check(isinstance(t, dict) and set(t) == {"copy"}, f"layer {L}: expected exactly the key 'copy'")
        cp = t["copy"]
        check(isinstance(cp, list) and len(cp) == EP_RANKS and all(type(e) is int for e in cp),
              f"layer {L}: copy must be {EP_RANKS} expert ids")
        check(all(0 <= e < N_EXPERTS for e in cp), f"layer {L}: copy ids outside 0..{N_EXPERTS - 1}")
        check(all(cp[r] not in experts(L, r) for r in range(EP_RANKS)),
              f"layer {L}: a rank's copy is an expert it already holds")
        out[L] = tuple(cp)
    return out


@functools.lru_cache(maxsize=None)
def prefill_table(path: str | None = None) -> dict:
    """{layer: (32 copy ids)} of the copy table (default `PREFILL_TABLE`), loaded and validated once per process."""
    return validate_prefill(json.loads(Path(path or PREFILL_TABLE).read_text()))


def copy_expert(L: int, rank: int) -> int:
    """The global id of the expert EP rank `rank` holds in its prefill copy slot (slot 9) of MoE layer L."""
    experts(L, rank)  # range checks
    return prefill_table()[table_layer(L)][rank]


def prefill_experts(L: int, rank: int) -> list[int]:
    """The 10 prefill slots of (L, rank): the 9 decode-table experts in table order, then the copy."""
    return experts(L, rank) + [copy_expert(L, rank)]


def holders(L: int) -> dict:
    """{expert: [EP ranks holding it at prefill]}: its table rank first, then the copy holders in ascending rank (the
    order defines the part index j)."""
    out = {e: [r] for r in range(EP_RANKS) for e in experts(L, r)}
    for r, e in enumerate(prefill_table()[table_layer(L)]):
        out[e].append(r)
    return out


def prefill_parts(L: int, rank: int) -> tuple[list[int], list[int]]:
    """(part index j, parts P) of each of the 10 prefill slots of (L, rank) (see the section comment)."""
    h = holders(L)
    js, ps = [], []
    for s, e in enumerate(prefill_experts(L, rank)):
        rs = h[e]
        js.append(0 if s < EXPERTS_PER_RANK else rs.index(rank, 1))
        ps.append(len(rs))
    return js, ps


def prefill_keep(L: int, rank: int) -> torch.Tensor:
    """[POS_PERIOD, 10] fp32 0/1: keep[p, s] = 1 iff this rank computes rows at chunk position p of its slot s's expert
    (p mod P_s == j_s; a slot of an uncopied expert keeps every row)."""
    js, ps = prefill_parts(L, rank)
    p = torch.arange(POS_PERIOD, dtype=torch.int64).view(-1, 1)
    return ((p % torch.tensor(ps).view(1, -1)) == torch.tensor(js).view(1, -1)).to(torch.float32)


def prefill_slot_tensors(L: int, rank: int) -> dict:
    """The device tensors of (L, rank)'s prefill slots (the same shapes on every rank, so all ranks share one compiled
    graph): pf_slot_ids [10] fp32 (global ids, exact) and pf_keep [POS_PERIOD, 10] fp32 (`prefill_keep`)."""
    return {"pf_slot_ids": torch.tensor(prefill_experts(L, rank), dtype=torch.float32),
            "pf_keep": prefill_keep(L, rank)}


def python_prefill_affinities(wts, ids, L: int, rank: int) -> torch.Tensor:
    """Plain-Python reference of the prefill mapping with the copy slot: aff [M, 10] fp32, aff[t, s] = the routing
    weight row t gives expert prefill_experts(L, rank)[s] if (t mod POS_PERIOD) mod P_s == j_s, else 0. Built from the
    tables' lists only."""
    pe = prefill_experts(L, rank)
    js, ps = prefill_parts(L, rank)
    ids_l = [[int(e) for e in row] for row in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    wts_l = [[float(v) for v in row] for row in (wts.float().tolist() if hasattr(wts, "tolist") else wts)]
    out = []
    for t, (row, wrow) in enumerate(zip(ids_l, wts_l)):
        a = [0.0] * PREFILL_SLOTS
        p = t % POS_PERIOD
        for e, v in zip(row, wrow):
            for s, es in enumerate(pe):
                if es == e and p % ps[s] == js[s]:
                    a[s] += v  # one term per slot (top-k ids distinct): exact
        out.append(a)
    return torch.tensor(out, dtype=torch.float32).view(len(ids_l), PREFILL_SLOTS)


# --------------------------------------------------------------------------------------------- decode copy slots (plan 4)
#
# glm-8k1k-i15-gpu plan 4: decode expert copies with a per-step owner choice (EPLB with redundant experts, decided
# on device inside the routing kernel). Every EP rank s holds 3 more experts per MoE layer at decode: for copy group g
# (sigma OWN_SIG[g] = 16 / 8 / 4) rank h holds a copy of src_g[(h - sigma_g) mod 32], one of the 9 home experts of
# rank h - sigma_g, named by the static table `moe_decode_copies.json` (fitted once from the model's own decode
# routing on generic text and non-evaluator random seeds by scripts/build_decode_copies.py; never the evaluator's seed
# or prompts). A rank's 12 decode slots (`decode_experts`) are its 9 home experts then its 3 copies (group order); in
# its stacked weights the copies follow the prefill copy (rows 10..12; slot j >= 9 reads row j + 1).
#
# Every step and layer, EVERY rank computes the same owner choice from the step's own routing (`owner_reference` is the
# plain-Python rule; the kernel is `moe_route_nki._owner_stage`): each expert's cost is its work items
# (ceil(rows / 16)), each rank's load the sum over its home experts; then OWNER_ROUNDS rounds of one pass per group:
# source rank s hands its group-g expert to rank s + sigma_g (if it has not yet) when load[s] - c >= load[s + sigma_g],
# all 32 sources of a pass at once from the pass's loads. Exactly one holder computes each (row, expert) pair (the home
# rank, or the copy holder if the group moved): the world sum of the partials sums every routed term once. Which rank
# computes a copied expert depends on the batch mates' routing (rounding-level batch dependence of the fp32/bf16 world
# sum, as GPU EPLB serving; lead ruling 2026-11-24); the choice is deterministic integer math.

DECODE_TABLE = Path(__file__).with_name("moe_decode_copies.json")
DECODE_VERSION = 1
OWNER_SIG = (16, 8, 4)  # = moe_route_nki.OWN_SIG
OWNER_ROUNDS = 2  # = moe_route_nki.OWN_ROUNDS
DECODE_COPIES = len(OWNER_SIG)
DECODE_SLOTS = EXPERTS_PER_RANK + DECODE_COPIES  # 12 decode slots
STACK_SLOTS = PREFILL_SLOTS + DECODE_COPIES  # 13 stacked experts: 9 home, the prefill copy, the 3 decode copies
OWNER_FLAGS = DECODE_COPIES * EP_RANKS + 1  # rows of `owner_map`: (group, source rank) flags, then the constant 1


def validate_decode(d: dict) -> dict:
    """The decode copy table's integrity (raises ValueError): header (version 1, 288 experts, 32 EP ranks, sigma
    16 / 8 / 4), the MoE layers 3..44, per layer 3 groups of 32 source experts, src[g][s] one of rank s's 9 home
    experts, the 3 groups' sources of a rank distinct. -> {layer: ((32 ids) x 3)}."""

    def check(ok, msg):
        if not ok:
            raise ValueError(f"moe decode copy table: {msg}")

    head = {"version": DECODE_VERSION, "experts": N_EXPERTS, "ep_ranks": EP_RANKS}
    got = {k: d.get(k) for k in head}
    check(all(type(got[k]) is int and got[k] == v for k, v in head.items()), f"header {got} != {head}")
    check(d.get("sigma") == list(OWNER_SIG), f"sigma {d.get('sigma')} != {list(OWNER_SIG)}")
    layers = d.get("layers")
    check(isinstance(layers, dict) and sorted(layers) == sorted(str(L) for L in MOE_LAYERS),
          f"layer keys {sorted(layers or {}, key=str)} != the MoE layers 3..44")
    out = {}
    for L in MOE_LAYERS:
        t = layers[str(L)]
        check(isinstance(t, dict) and set(t) == {"src"}, f"layer {L}: expected exactly the key 'src'")
        src = t["src"]
        check(isinstance(src, list) and len(src) == DECODE_COPIES
              and all(isinstance(g, list) and len(g) == EP_RANKS and all(type(e) is int for e in g) for g in src),
              f"layer {L}: src must be {DECODE_COPIES} lists of {EP_RANKS} expert ids")
        for s in range(EP_RANKS):
            mine = [src[g][s] for g in range(DECODE_COPIES)]
            check(all(e in experts(L, s) for e in mine), f"layer {L} rank {s}: a source is not a home expert")
            check(len(set(mine)) == DECODE_COPIES, f"layer {L} rank {s}: the groups' sources are not distinct")
        out[L] = tuple(tuple(g) for g in src)
    return out


@functools.lru_cache(maxsize=None)
def decode_table(path: str | None = None) -> dict:
    """{layer: ((32 source ids) x 3)} of the decode copy table (default `DECODE_TABLE`), loaded and validated once."""
    return validate_decode(json.loads(Path(path or DECODE_TABLE).read_text()))


def decode_copies(L: int, rank: int) -> list[int]:
    """The 3 experts EP rank `rank` holds in its decode copy slots of MoE layer L (group order)."""
    experts(L, rank)  # range checks
    src = decode_table()[table_layer(L)]
    return [src[g][(rank - OWNER_SIG[g]) % EP_RANKS] for g in range(DECODE_COPIES)]


def decode_experts(L: int, rank: int) -> list[int]:
    """The 12 decode slots of (L, rank): the 9 home experts in table order, then the 3 copies."""
    return experts(L, rank) + decode_copies(L, rank)


def stack_experts(L: int, rank: int) -> list[int]:
    """The 13 stacked experts of (L, rank): the 10 prefill slots (`prefill_experts`), then the 3 decode copies."""
    return prefill_experts(L, rank) + decode_copies(L, rank)


def decode_slot_rows() -> list[int]:
    """The weight row of each decode slot in the 13-row stack (copies skip the prefill copy row 9)."""
    return list(range(EXPERTS_PER_RANK)) + [PREFILL_SLOTS + g for g in range(DECODE_COPIES)]


def owner_reference(sel, L: int, Tb: int, keep=None) -> tuple[list[list[bool]], list[int]]:
    """Plain-Python owner rule (see the section comment) on the marks sel [M, 288] (0/1, nested lists or a tensor) of
    one step of layer L; keep [M] (None: every row valid) drops padded rows from the counts. -> (moved [3][32] bools,
    the final integer loads [32])."""
    rows = sel.tolist() if hasattr(sel, "tolist") else sel
    kp = [1] * len(rows) if keep is None else [int(float(k) != 0.0) for k in
                                               (keep.reshape(-1).tolist() if hasattr(keep, "tolist") else keep)]
    M = len(rows)
    C = -(-M // Tb)
    n = [0] * N_EXPERTS
    for t, row in enumerate(rows):
        if kp[t]:
            for e in range(N_EXPERTS):
                if row[e]:
                    n[e] += 1
    c = [sum(1 for k in range(C) if n[e] > k * Tb) for e in range(N_EXPERTS)]
    own = owner(L)
    load = [0] * EP_RANKS
    for e in range(N_EXPERTS):
        load[own[e]] += c[e]
    src = decode_table()[table_layer(L)]
    moved = [[False] * EP_RANKS for _ in range(DECODE_COPIES)]
    for _ in range(OWNER_ROUNDS):
        for g, sg in enumerate(OWNER_SIG):
            cg = [c[src[g][s]] for s in range(EP_RANKS)]
            mv = [not moved[g][s] and load[s] - cg[s] >= load[(s + sg) % EP_RANKS] for s in range(EP_RANKS)]
            new = list(load)
            for s in range(EP_RANKS):
                if mv[s]:
                    new[s] -= cg[s]
                    new[(s + sg) % EP_RANKS] += cg[s]
                    moved[g][s] = True
            load = new
    return moved, load


def owned_slots(moved, L: int, rank: int) -> list[int]:
    """This rank's 12 decode slots' owner flags (0/1) from `owner_reference`'s moved flags (plain Python)."""
    src = decode_table()[table_layer(L)]
    out = []
    for e in experts(L, rank):
        out.append(0 if any(src[g][rank] == e and moved[g][rank] for g in range(DECODE_COPIES)) else 1)
    for g in range(DECODE_COPIES):
        out.append(1 if moved[g][(rank - OWNER_SIG[g]) % EP_RANKS] else 0)
    return out


def exact_cover(moved, L: int, sel) -> bool:
    """Every selected (row, expert) pair of sel [M, 288] is owned by exactly one (rank, decode slot) of the replica
    under `moved` (plain Python over the 32 ranks' slot lists)."""
    rows = sel.tolist() if hasattr(sel, "tolist") else sel
    holders = {e: 0 for e in range(N_EXPERTS)}
    for r in range(EP_RANKS):
        for e, o in zip(decode_experts(L, r), owned_slots(moved, L, r)):
            holders[e] += o
    act = {e for row in rows for e in range(N_EXPERTS) if row[e]}
    return all(holders[e] == 1 for e in act) and all(v <= 1 for v in holders.values())


def owner_hs(L: int, parts: int = 128) -> torch.Tensor:
    """[parts, NBE*parts] bf16 (identical on every rank): expert e = b*parts + q on partition q of block b; column c of
    block b: c < 32 home rank one-hot, 32 + 32 g + s: [e == src_g[s]] (the kernel's loads and source costs)."""
    NBE = -(-N_EXPERTS // parts)
    m = torch.zeros(NBE * parts, parts)
    own = owner(L)
    for e in range(N_EXPERTS):
        m[e, own[e]] = 1
    for g, src in enumerate(decode_table()[table_layer(L)]):
        for s, e in enumerate(src):
            m[e, EP_RANKS * (g + 1) + s] = 1
    return m.view(NBE, parts, parts).permute(1, 0, 2).reshape(parts, NBE * parts).to(torch.bfloat16).contiguous()


def owner_map(L: int, rank: int) -> torch.Tensor:
    """[97, 12] bf16 of (L, rank): own[j] = sum_i flag_i P[i, j] + P[96, j] with flag 32 g + s = group g's source of
    rank s moved. Home slot j (expert e): 1 - [e == src_g[rank]] flag (g, rank); copy slot 9 + g: flag (g, rank -
    sigma_g)."""
    src = decode_table()[table_layer(L)]
    P = torch.zeros(OWNER_FLAGS, DECODE_SLOTS)
    for j, e in enumerate(experts(L, rank)):
        P[-1, j] = 1
        for g in range(DECODE_COPIES):
            if src[g][rank] == e:
                P[EP_RANKS * g + rank, j] = -1
    for g in range(DECODE_COPIES):
        P[EP_RANKS * g + (rank - OWNER_SIG[g]) % EP_RANKS, EXPERTS_PER_RANK + g] = 1
    return P.to(torch.bfloat16).contiguous()


def decode_slot_tensors(L: int, rank: int) -> dict:
    """The owner stage's device constants of (L, rank) (the same shapes on every rank): dec_slot_ids [12] fp32,
    own_hs [128, 384] bf16 (`owner_hs`), own_po [97, 12] bf16 (`owner_map`)."""
    return {"dec_slot_ids": torch.tensor(decode_experts(L, rank), dtype=torch.float32), "own_hs": owner_hs(L),
            "own_po": owner_map(L, rank)}
