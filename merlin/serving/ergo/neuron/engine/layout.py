"""Parallel layout of the Ergo engine over the node's 64 logical NeuronCores (LNC2, 4 per Trainium2 chip).

Pure Python (no torch). The simulator workstream chooses the values (docs/DESIGN.md "Layout"); the engine, the
service and the tests read them only through `LayoutConfig`.

    node (cores = 64)
     └─ replicas (R): independent engines, each with its own scheduler / KV pool; cores [r * W, (r + 1) * W), W = 64 / R
         ├─ attention:  W = attn_dp * attn_cp * attn_tp ranks
         │     attn_tp  shards the 64 Q heads / 8 KV heads (KV heads replicated when attn_tp > 8)
         │     attn_cp  splits a long sequence's context (global layers' KV) over ranks (prefill + decode)
         │     attn_dp  independent batch groups: each owns its requests' KV (a "DP group" of the scheduler)
         ├─ MoE:        W = moe_ep * moe_tp ranks (all ranks); 256 experts / moe_ep per rank, intermediate / moe_tp
         ├─ dense:      layer 0 MLP and the shared expert, TP over the intermediate dim (dense_tp ranks, divides W)
         └─ lm_head:    vocab sharded over lm_tp ranks (divides W), greedy argmax combined across them

Rank numbering inside a replica (rank r -> core base + r): attention coordinates are (dp, cp, tp) with tp innermost,
so a TP group is consecutive cores (same chip for tp <= 4); MoE coordinates are (ep, tp) with tp innermost.
Groups for collectives are lists of replica-local ranks (`groups(kind)`); `core(replica, rank)` maps to physical.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

CORES = 64
CORES_PER_CHIP = 4
CHIPS = CORES // CORES_PER_CHIP


@dataclass(frozen=True)
class LayoutConfig:
    name: str = "custom"
    replicas: int = 1
    attn_tp: int = 8
    attn_cp: int = 1
    attn_dp: int = 8
    moe_ep: int = 64
    moe_tp: int = 1
    dense_tp: int = 8
    lm_tp: int = 8
    cores: int = CORES
    global_cp_over_dp: bool = False  # global layers: context-parallel over the attention-DP groups (layout v0)
    moe_dispatch: str = "all_gather"  # "all_gather": rows gathered over attn_dp, partials reduce-scattered over world
    embed_on_host: bool = False  # the embedding table lives in host DRAM (rows fetched per step)
    kv_split: bool = False  # attn_tp > 8: the attn_tp / 8 ranks sharing a KV head split its context (no replication)
    kv_split_from: int = 0  # kv_split: a sequence's global pages before this position stay replicated in the pair
    #                         (gated split: short contexts keep the H4 attention); multiple of 128 x 2 x attn_dp
    kv_split_rep_pages: int = 0  # kv_split with kv_split_from > 0: replicated pages per rank (the rest are split)
    global_kv_dtype: str = "bf16"  # global layers' KV pools: "bf16" | "fp8" (E4M3 + per-token scales, kvquant.py; CP
    #                                layouts only)
    block_layers: int = 1  # layers compiled into one region (C1: 4-layer blocks)
    rank_map: str = "linear"  # replica-local rank -> core: "linear" | "chipstride8" (v0) | "chippair16" (rejected)
    moe_cells: str = "linear"  # MoE EP x ETP cells: "linear" | "chipstride8" (ETP8 = one core per chip on 8 chips,
    #                            EP8 = chips j and j + 8; the only 8 x 8 pair that runs, docs/INTERFACES.md rank maps)
    notes: str = field(default="", compare=False)

    def __post_init__(self):
        self.validate()

    # ------------------------------------------------------------------------------------------ validation
    @property
    def world(self) -> int:
        """Ranks (cores) per replica."""
        return self.cores // self.replicas

    def validate(self) -> None:
        w = self.cores // max(self.replicas, 1)
        errs = []
        if self.replicas < 1 or self.cores % self.replicas:
            errs.append(f"replicas {self.replicas} must divide cores {self.cores}")
        if self.attn_tp * self.attn_cp * self.attn_dp != w:
            errs.append(f"attn_tp * attn_cp * attn_dp = {self.attn_tp * self.attn_cp * self.attn_dp} != world {w}")
        if self.moe_ep * self.moe_tp != w:
            errs.append(f"moe_ep * moe_tp = {self.moe_ep * self.moe_tp} != world {w}")
        if 256 % self.moe_ep:
            errs.append(f"moe_ep {self.moe_ep} must divide the 256 experts")
        if 4096 % (self.moe_tp * 128):
            errs.append(f"moe_tp {self.moe_tp}: the expert intermediate 4096 must split into 128-multiples")
        for k in ("dense_tp", "lm_tp"):
            v = getattr(self, k)
            if v < 1 or w % v:
                errs.append(f"{k} {v} must divide world {w}")
        if 64 % self.attn_tp and self.attn_tp % 64:
            errs.append(f"attn_tp {self.attn_tp} must divide the 64 Q heads")
        if errs:
            raise ValueError(f"layout {self.name}: " + "; ".join(errs))

    # ------------------------------------------------------------------------------------------ coordinates
    def core(self, replica: int, rank: int) -> int:
        return replica * self.world + self.rank_to_core(rank)

    def rank_to_core(self, rank: int) -> int:
        """Replica-local rank -> replica-local core. Collective cells whose ranks are 8 cores apart across devices fail
        at NEFF schedule on this node (attn probe j75), so the 64-rank layouts place their groups explicitly:
          chipstride8 (v0, TP8 x DP8 / CP8; probe-verified cells): rank = dp * 8 + tp, dp = 4 h + s, core =
            4 (8 h + tp) + s -> a TP8 group is one core per chip on 8 chips (stride 4), a CP8 (= attn_dp) group is
            all 4 cores of chips tp and tp + 8.
          chippair16 (v1 candidate, TP16 KV-split x CP4; to be probed): rank = dp * 16 + 2 i + j (i = chip slot 0..7,
            j = KV-split partner), dp = 2 h + q, core = 4 (8 h + i) + 2 q + j -> a TP16 group is 2 adjacent cores per chip
            on 8 chips (the KV-split pair on one chip), a CP4 group is 2 + 2 cores of chips i and i + 8."""
        if self.rank_map == "linear":
            return rank
        if self.rank_map == "chipstride8":
            assert self.world == 64 and self.attn_tp == 8
            dp, tp = divmod(rank, 8)
            h, s_ = divmod(dp, 4)
            return 4 * (8 * h + tp) + s_
        if self.rank_map == "chippair16":
            assert self.world == 64 and self.attn_tp == 16
            dp, t = divmod(rank, 16)
            i, j = divmod(t, 2)
            h, q = divmod(dp, 2)
            return 4 * (8 * h + i) + 2 * q + j
        raise KeyError(self.rank_map)

    def core_groups(self, kind: str) -> list[list[int]]:
        """groups(kind) in replica-local core numbers (what the collective cells are on the hardware)."""
        return [[self.rank_to_core(r) for r in g] for g in self.groups(kind)]

    def attn_coords(self, rank: int) -> tuple[int, int, int]:
        """rank -> (dp, cp, tp)."""
        tp = rank % self.attn_tp
        cp = (rank // self.attn_tp) % self.attn_cp
        dp = rank // (self.attn_tp * self.attn_cp)
        return dp, cp, tp

    def moe_coords(self, rank: int) -> tuple[int, int]:
        """rank -> (ep, tp)."""
        if self.moe_cells == "chipstride8":
            tp_cells = self.groups("moe_tp")
            for ep, cell in enumerate(tp_cells):  # ep index = the ETP cell, tp index = position in it
                if rank in cell:
                    return ep, cell.index(rank)
        return rank // self.moe_tp, rank % self.moe_tp

    def q_heads_per_rank(self, n_heads: int = 64) -> int:
        return max(n_heads // self.attn_tp, 1)

    def kv_heads_per_rank(self, n_kv: int = 8) -> int:
        """KV heads stored by one attention rank (1 when attn_tp >= 8: replicated over attn_tp / 8 ranks)."""
        return max(n_kv // self.attn_tp, 1)

    def experts_per_rank(self, n_experts: int = 256) -> int:
        return n_experts // self.moe_ep

    def groups(self, kind: str) -> list[list[int]]:
        """Replica-local rank groups for a collective:
        attn_tp, attn_cp, attn_dp (the ranks holding the same tp/cp shard across DP groups), global_cp (global layers'
        context-parallel group: attn_dp under global_cp_over_dp, else attn_cp), moe_tp, moe_ep,
        dense_tp, lm_tp, world."""
        w = self.world
        if kind == "world":
            return [list(range(w))]
        if kind == "attn_tp":
            return [list(range(s, s + self.attn_tp)) for s in range(0, w, self.attn_tp)]
        if kind == "attn_cp":
            out = []
            for dp in range(self.attn_dp):
                for tp in range(self.attn_tp):
                    out.append([(dp * self.attn_cp + cp) * self.attn_tp + tp for cp in range(self.attn_cp)])
            return out
        if kind == "attn_dp":
            out = []
            for cp in range(self.attn_cp):
                for tp in range(self.attn_tp):
                    out.append([(dp * self.attn_cp + cp) * self.attn_tp + tp for dp in range(self.attn_dp)])
            return out
        if kind == "global_cp":  # v0: the ranks holding the same KV head in every DP group (= attn_dp groups)
            return self.groups("attn_dp") if self.global_cp_over_dp else self.groups("attn_cp")
        if kind == "kv_split":  # ranks of a TP group holding the same KV head (context split under kv_split)
            r = max(self.attn_tp // 8, 1)
            return [list(range(s, s + r)) for s in range(0, w, r)]
        if kind in ("moe_tp", "moe_ep") and self.moe_cells == "chipstride8":
            assert w == 64 and self.moe_tp == 8 and self.rank_map == "linear"
            tp_cells = [[4 * (8 * h + i) + s_ for i in range(8)] for h in range(2) for s_ in range(4)]
            if kind == "moe_tp":
                return tp_cells
            return [[4 * j + s_ for s_ in range(4)] + [32 + 4 * j + s_ for s_ in range(4)] for j in range(8)]
        if kind == "moe_tp":
            return [list(range(s, s + self.moe_tp)) for s in range(0, w, self.moe_tp)]
        if kind == "moe_ep":
            return [[ep * self.moe_tp + tp for ep in range(self.moe_ep)] for tp in range(self.moe_tp)]
        if kind in ("dense_tp", "lm_tp"):
            n = getattr(self, kind)
            return [list(range(s, s + n)) for s in range(0, w, n)]
        raise KeyError(kind)

    # ------------------------------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LayoutConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown layout keys {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path) -> "LayoutConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def summary(self) -> str:
        return (f"{self.name}: {self.replicas} x {self.world} cores; attn dp{self.attn_dp} cp{self.attn_cp} "
                f"tp{self.attn_tp}; moe ep{self.moe_ep} tp{self.moe_tp}; dense tp{self.dense_tp}; lm tp{self.lm_tp}")


PRESETS: dict[str, LayoutConfig] = {
    "v1-c32": LayoutConfig(name="v1-c32", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64, moe_tp=1,
                           dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True, embed_on_host=True,
                           notes="v1 sharding (TP16 x DP4, EP64, CP4 + KV split)"),
    # C1 default: global layers CP4 over 4 DP groups, BF16 KV, no KV split
    "v1cp-c32": LayoutConfig(name="v1cp-c32", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64, moe_tp=1,
                             dense_tp=64, lm_tp=64, global_cp_over_dp=True,
                             notes="global layers CP4 over DP groups (stride 16), BF16 KV"),
    # Gated KV split (first 256k tokens replicated per TP pair, tail split across pair)
    "v1cpsg-c32": LayoutConfig(name="v1cpsg-c32", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64, moe_tp=1,
                               dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True, kv_split_from=262144,
                               kv_split_rep_pages=1281,
                               notes="CP4 + gated KV split beyond 256k tokens (BF16)"),
    # C32 default: gated KV split at 256k with FP8 (E4M3) global KV
    "v1cpsg8-c32": LayoutConfig(name="v1cpsg8-c32", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64, moe_tp=1,
                                dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True, kv_split_from=262144,
                                kv_split_rep_pages=3131, global_kv_dtype="fp8",
                                notes="CP4 + gated KV split at 256k with FP8 (E4M3) global KV"),
    # Pre-packed 6-bit E4M1 expert shards (-3.94 GiB/core; verified j1025/j1026/j1027/j1030):
    # s468 keeps 468 split pages/rank (741k cap); s2000 keeps 2,000 split pages/rank (8,399 rep + 2,000 split @ 10,400).
    "v1cpsg8-c32-e4m1": LayoutConfig(name="v1cpsg8-c32-e4m1", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64,
                                     moe_tp=1, dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True,
                                     kv_split_from=262144, kv_split_rep_pages=-468, global_kv_dtype="fp8",
                                     notes="CP4 + gated KV split (468 split pages/rank) on pre-packed E4M1 expert shards"),
    "v1cpsg8-c32-e4m1-s2000": LayoutConfig(name="v1cpsg8-c32-e4m1-s2000", replicas=1, attn_tp=16, attn_cp=1,
                                           attn_dp=4, moe_ep=64, moe_tp=1, dense_tp=64, lm_tp=64,
                                           global_cp_over_dp=True, kv_split=True, kv_split_from=262144,
                                           kv_split_rep_pages=-2000, global_kv_dtype="fp8",
                                           notes="CP4 + gated KV split (2,000 split pages/rank) on pre-packed E4M1 shards"),
    "v1cpsg8-c32-g64k": LayoutConfig(name="v1cpsg8-c32-g64k", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64,
                                     moe_tp=1, dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True,
                                     kv_split_from=65536, kv_split_rep_pages=2048, global_kv_dtype="fp8",
                                     notes="v1cpsg8-c32 with a 64k split gate (3900 pages: 2048 replicated)"),
    "v1cpsg8-c32-t": LayoutConfig(name="v1cpsg8-c32-t", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64,
                                  moe_tp=1, dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True,
                                  kv_split_from=4096, kv_split_rep_pages=24, global_kv_dtype="fp8",
                                  notes="FP8 global KV, gated split, truncated check"),
    "v1cpsg-c32-t": LayoutConfig(name="v1cpsg-c32-t", replicas=1, attn_tp=16, attn_cp=1, attn_dp=4, moe_ep=64,
                                 moe_tp=1, dense_tp=64, lm_tp=64, global_cp_over_dp=True, kv_split=True,
                                 kv_split_from=4096, kv_split_rep_pages=24, notes="gated split, truncated check"),
    # Single-chip Trainium2 (trn2.3xlarge, 4 LNC2 cores) full-feature dev layouts (use with truncated 4-layer synth:4:0)
    "1chip-cp2-fp8": LayoutConfig(name="1chip-cp2-fp8", replicas=1, attn_tp=2, attn_dp=2, moe_ep=4, dense_tp=4,
                                  lm_tp=4, cores=4, global_cp_over_dp=True, global_kv_dtype="fp8",
                                  notes="Single Trainium2 chip (4 LNC2 cores): CP2, DP2 SP prefill, EP4 MoE, FP8 global KV"),
    "1chip-cp4-fp8": LayoutConfig(name="1chip-cp4-fp8", replicas=1, attn_tp=1, attn_dp=4, moe_ep=4, dense_tp=4,
                                  lm_tp=4, cores=4, global_cp_over_dp=True, global_kv_dtype="fp8",
                                  notes="Single Trainium2 chip (4 LNC2 cores): CP4, DP4 SP prefill, EP4 MoE, FP8 global KV"),
    # Small bring-up / CPU test presets
    "bringup8": LayoutConfig(name="bringup8", replicas=1, attn_tp=8, attn_dp=1, moe_ep=8, dense_tp=8, lm_tp=8, cores=8),
    "bringup4": LayoutConfig(name="bringup4", replicas=1, attn_tp=4, attn_dp=1, moe_ep=4, dense_tp=4, lm_tp=4, cores=4),
    "stub4": LayoutConfig(name="stub4", replicas=1, attn_tp=2, attn_cp=1, attn_dp=2, moe_ep=4, moe_tp=1, dense_tp=2,
                          lm_tp=2, cores=4, notes="CPU stub"),
}


def get(name_or_path: str) -> LayoutConfig:
    if name_or_path in PRESETS:
        return PRESETS[name_or_path]
    if name_or_path.endswith(".json"):
        return LayoutConfig.from_json(name_or_path)
    raise KeyError(f"unknown layout {name_or_path!r}; presets: {sorted(PRESETS)}")
