"""Qwen3.8-Flash-Next geometry, weight bytes per component, and the per-rank HBM budget of a layout and precision.

Geometry is the model's config (48 layers = [GDN x3, QSA] x12, hidden 2560, 512 experts top-10 with I = 640, HC with
4 streams, PLE n-gram table, MTP layer). Component bytes are the BF16 checkpoint's (`weights_by_component`); the FP8
checkpoint (Qwen/Qwen3.8-Flash-Next-FP8) is E4M3 with 128 x 128 block scales and keeps lm_head, embed_tokens and the
HC mixer weights in BF16 (modules_to_not_convert).

FP8 scope (`FP8_SCOPES`): "experts" (the default for `precision="fp8"`) = routed + MTP experts, the tensors the
official checkpoint's 174.5B FP8 parameters cover with the PLE table, which the AgentX task contract allows in FP8
(dynamic per-token, per-128-channel FP8 activations); "linear" adds the shared expert and the GDN / QSA projections
(not allowed by the contract; a what-if). KV / QSA / indexer caches stay BF16 and GDN state fp32 in every scope.
The PLE table follows `fp8_ple`.
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = float(1 << 30)

# ---------------------------------------------------------------------------------------------------- geometry
HIDDEN = 2560
LAYERS = 48
GDN_LAYERS = 36
QSA_LAYERS = 12
EXPERTS = 512
TOP_K = 10
MOE_I = 640
GDN_K_HEADS, GDN_V_HEADS, GDN_HEAD_DIM = 16, 48, 128
GDN_CONV_CHANNELS = 10240
QSA_Q_HEADS, QSA_KV_HEADS, QSA_HEAD_DIM = 24, 2, 256
QSA_BUDGET = 2048  # selected tokens per query (512 groups of 4)
HC_STREAMS = 4
HC_OPS_PER_FORWARD = 192  # 96 mixes + 96 combines (97 / 98 with the final mix and PLE)
VOCAB = 248_320
BLOCK = 32  # KV / prefix block (tokens)

# GDN recurrent state per request and GDN layer at TP1: fp32 [48, 128, 128] + bf16 conv window [10240, 3]
GDN_STATE_BYTES = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4
GDN_CONV_BYTES = GDN_CONV_CHANNELS * 3 * 2
# QSA cache bytes per token and QSA layer for one TP group: per KV head 1,344 B (K + V bf16 [256] + indexer key +
# metadata) -- bbc79a2: 504 KiB per 32-token block over 12 layers per rank, one head per rank pair at kv_shards 4.
QSA_TOKEN_LAYER_BYTES = 2 * 1344
EXPERT_BYTES_BF16 = (2 * MOE_I * HIDDEN + HIDDEN * MOE_I) * 2  # gate_up [1280, 2560] + down [2560, 640]

# Prefill FLOPs per token (GFLOP; playground tick1 roofline, C-independent parts) and the indexer's per-context part.
PREFILL_GFLOP = {"moe": 5.316, "gdn": 4.283, "qsa_proj": 1.235, "qsa_attn": 0.605, "hc": 1.266, "ple": 0.066}
INDEXER_GFLOP_PER_KTOK = 0.805 / 262.144

# PLE n-gram table: lookup-only, ~2.5 KB per token (128 shards x 2,500,012 x 160, E4M3 in the FP8 checkpoint);
# `ple_host` keeps it in host DRAM and DMAs each step's rows.
PLE_BYTES_PER_TOKEN = 2560

# BF16 checkpoint bytes by component (GB, 1e9)
COMPONENT_GB = {
    "routed": 241.59, "ple": 102.47, "mtp_experts": 5.03, "gdn": 4.17, "hc": 1.28, "embed": 1.27, "lm_head": 1.27,
    "qsa": 1.23, "shared": 0.47, "mtp_other": 0.18, "router": 0.13,
}

FP8_SCOPES = {
    "experts": ("routed", "mtp_experts"),
    "linear": ("routed", "mtp_experts", "shared", "gdn", "qsa"),
}


@dataclass(frozen=True)
class Layout:
    """One replica's layout: `world` ranks (LNC2 logical cores) with attention DP `dp` x TP `tp`; MoE EP over `ep`
    ranks (ep < world replicates the experts world / ep times); `replicas` such replicas on the instance (they may
    use fewer than its 16 chips: throughput per chip counts the chips used). A TP / KV group of at most 4 ranks sits
    on one chip (contiguous cores) and uses on-chip collectives."""
    tp: int = 8
    dp: int = 4
    ep: int = 32
    replicas: int = 2

    @property
    def world(self) -> int:
        return self.tp * self.dp

    @property
    def kv_shards(self) -> int:
        """Token shards of the QSA cache within a TP group (bbc79a2 stores it once per TP group: one KV head per rank
        pair, the tokens split over the rest)."""
        return max(1, self.tp // QSA_KV_HEADS)

    @property
    def ep_groups(self) -> int:
        """DP groups whose rows one EP group serves."""
        return max(1, self.dp * self.ep // self.world)

    @property
    def chips(self) -> float:
        """Chips used (4 LNC2 logical cores per chip): throughput per chip is normalized over these."""
        return self.world * self.replicas / 4

    def check(self, cores: int = 64) -> None:
        if self.world * self.replicas > cores or self.world % 4:
            raise ValueError(f"{self} needs whole chips and at most {cores} cores")
        if self.world % self.ep or EXPERTS % self.ep:
            raise ValueError(f"EP {self.ep} must divide the replica world {self.world} and {EXPERTS} experts")
        if self.tp not in (1, 2, 4, 8, 16):
            raise ValueError(f"TP {self.tp} unsupported")

    @property
    def qsa_heads_per_rank(self) -> int:
        """Q heads per rank (TP16 pads the 24 heads to 32)."""
        return -(-QSA_Q_HEADS // self.tp)

    def label(self) -> str:
        return f"{self.replicas}x(DP{self.dp}xTP{self.tp},EP{self.ep})"


def wscale(component: str, precision: str, *, fp8_scope: str = "experts", fp8_ple: bool = True) -> float:
    """Bytes per parameter relative to BF16 for one component (block scales add 1 / 16384, ignored)."""
    if precision == "bf16":
        return 1.0
    if precision != "fp8":
        raise ValueError(precision)
    if component == "ple":
        return 0.5 if fp8_ple else 1.0
    return 0.5 if component in FP8_SCOPES[fp8_scope] else 1.0


def weight_bytes_per_rank(lay: Layout, precision: str = "bf16", *, fp8_scope: str = "experts",
                          fp8_ple: bool = True, ple_host: bool = False, hc_sharded: bool = False) -> dict[str, float]:
    """Weight bytes resident on one rank, by component (HC replicated unless `hc_sharded` over the TP group)."""
    def b(c: str) -> float:
        return COMPONENT_GB[c] * 1e9 * wscale(c, precision, fp8_scope=fp8_scope, fp8_ple=fp8_ple)
    return {
        "routed": b("routed") / lay.ep, "mtp_experts": b("mtp_experts") / lay.ep, "shared": b("shared") / lay.world,
        "router": b("router"), "ple": 0.0 if ple_host else b("ple") / lay.world, "hc": b("hc") / (lay.tp if hc_sharded else 1),
        "mtp_other": b("mtp_other"),
        "gdn": b("gdn") / lay.tp, "qsa": b("qsa") / lay.tp, "embed": b("embed") / lay.tp,
        "lm_head": b("lm_head") / lay.tp,
    }


# The qwen-agentx-2chip task's capacity budget per 2-chip replica (lead, task commit 6f899db): 2 x 96 GB HBM - 134.2 GB
# of device weights = ~58 GB of KV at ~27.4 KB per token (QSA KV + indexer, MTP layer included), GDN state ~117 MB per
# session. It counts no workspace, runtime, state slots or replicated tensors: an upper bound on the KV pool.
TASK_KV_BYTES_PER_TOKEN = 27.4e3
TASK_STATE_BYTES = 117e6


def state_slot_bytes(lay: Layout, task_budget: bool = False, measured: float | None = None) -> float:
    """One request's GDN (+ conv) state slot on one rank (bbc79a2's snapshot bank entry: 13.94 MiB at TP8);
    `measured` (bytes per rank) replaces the formula."""
    if measured:
        return measured
    if task_budget:
        return TASK_STATE_BYTES / lay.tp
    return GDN_LAYERS * (GDN_STATE_BYTES + GDN_CONV_BYTES) / lay.tp


def kv_bytes_per_token_rank(lay: Layout, task_budget: bool = False, head_bytes: float | None = None) -> float:
    """QSA cache bytes per token (all 12 QSA layers) on one rank of its TP group, on average over its ranks;
    `head_bytes` = bytes per token per KV head and QSA layer (default bbc79a2's 1,344)."""
    if task_budget:
        return TASK_KV_BYTES_PER_TOKEN / lay.tp
    return QSA_LAYERS * QSA_KV_HEADS * (head_bytes or QSA_TOKEN_LAYER_BYTES / QSA_KV_HEADS) / lay.tp


@dataclass(frozen=True)
class MemoryPlan:
    weights_gib: float
    state_gib: float
    workspace_gib: float
    kv_gib: float
    free_gib: float
    kv_tokens_per_group: int
    fits: bool

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def memory_plan(lay: Layout, precision: str, *, hbm_gib: float, workspace_gib: float, num_slots: int, bank: int,
                kv_tokens_per_group: int | None = None, margin_gib: float = 0.5, fp8_scope: str = "experts",
                fp8_ple: bool = True, mtp_k: int = 0, ple_host: bool = False, hc_sharded: bool = False,
                kv_budget_gb: float | None = None, head_bytes: float | None = None,
                state_bytes: float | None = None) -> MemoryPlan:
    """The per-rank HBM budget: weights + state slots / snapshot bank + workspace + QSA cache. With
    kv_tokens_per_group None the cache takes everything above `margin_gib`; else that pool is checked.
    `head_bytes` / `state_bytes`: measured KV bytes per token per head and layer, state bytes per rank."""
    w = sum(weight_bytes_per_rank(lay, precision, fp8_scope=fp8_scope, fp8_ple=fp8_ple,
                                  ple_host=ple_host, hc_sharded=hc_sharded).values()) / GIB
    st = (num_slots + bank) * state_slot_bytes(lay, measured=state_bytes) / GIB
    ws = workspace_gib * (1.0 + 0.15 * mtp_k)  # wider verify buckets: activations (modelled, unmeasured)
    per_tok = kv_bytes_per_token_rank(lay, head_bytes=head_bytes) / GIB
    if kv_budget_gb is not None:  # a stated budget per replica (TASK_*): taken as given, not checked against HBM
        st = (num_slots + bank) * state_slot_bytes(lay, True) / GIB
        per_tok = kv_bytes_per_token_rank(lay, True) / GIB
        tokens = int(kv_budget_gb * 1e9 / TASK_KV_BYTES_PER_TOKEN / lay.dp) // BLOCK * BLOCK
        kv = tokens * per_tok
        return MemoryPlan(w, st, ws, kv, hbm_gib - w - st - ws - kv, tokens, tokens >= 262_144)
    if kv_tokens_per_group is None:
        room = hbm_gib - margin_gib - w - st - ws
        tokens = int(max(0.0, room) / per_tok) // BLOCK * BLOCK
    else:
        tokens = kv_tokens_per_group
    kv = tokens * per_tok
    free = hbm_gib - w - st - ws - kv
    return MemoryPlan(w, st, ws, kv, free, tokens, free >= 0.0 and tokens >= 262_144)
