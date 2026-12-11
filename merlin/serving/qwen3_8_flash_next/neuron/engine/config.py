"""Engine configuration: layout, buckets, region granularity and per-op implementation choice."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from merlin.serving.qwen3_8_flash_next.reference.config import DEFAULT_MODEL_DIR

# Measured-best implementation per op (lane notes: ops/gdn.md, ops/qsa.md, ops/moe.md, ops/head.py).
DEFAULT_IMPLS = {
    "gdn_prefill": "nki",          # gdn_cte + conv kernel; torch cliffs at T=8192 (gdn.md)
    "gdn_decode": "torch",         # torch decode mixer + decode_region_policy (gdn.md)
    "qsa_prefill_attn": "auto",    # qsa.prefill_attn_auto: nki <= 2048, torch_dense <= 8192, else torch_sparse (qsa.md)
    #                                opt-in "nki_masked": auto, but mask front + NKI masked flash back where
    #                                qsa.masked_prefill_ok (2048 < C <= 8192, T % 256 == 0; qsa.md round 9)
    "qsa_decode_attn": "torch_sparse",
    "qsa_select": "nki",           # opt-in "nki_radix": exact radix-select kernel at decode (qsa.md round 9b)
    "qsa_scores": "torch",
    "moe_router": "torch_topk_first",
    "moe_routed": "auto",
    "moe_shared": "torch",
    "hc_mix": "torch",
    "lm_head_argmax": "torch",
}

GRANULARITIES = ("op", "mixer", "layer", "block")
# "block": cut only at the QSA front | back boundary (and around embed / final head when they hold no layer):
# [embed + L0..L3 front], [L3 back .. L7 front], ..., [L47 back + final head] -> 13 regions per step; the 11 middle
# regions share one graph. Fewest launches; biggest compiles.


@dataclass
class EngineConfig:
    """Layout (world = number of SPMD ranks, one process per logical core):
      tp        attention / GDN / embed / lm_head tensor parallel degree; ranks form world // tp contiguous TP groups
                (rank strides 2/8/32 across devices are refused, so groups are contiguous core ranges).
      dp_mode   "split": attention-DP, every TP group serves its own requests (MoE / PLE gather the tokens of all
                groups over the world); "replicate": every TP group computes the same batch.
      ep        MoE expert parallel over the world (world == ep * moe_tp); shared expert split over the world.
      ple_shard PLE n-gram table rows over the world (128 checkpoint shards / world).
    The 4-layer slice (step 3) is tp = ep = world = 8."""
    model_dir: str = DEFAULT_MODEL_DIR
    layers: tuple[int, ...] = (0, 1, 2, 3)
    tp: int = 8                     # attention / GDN tensor parallel (TP group size)
    ep: int = 8                     # MoE expert parallel over the world (ep * moe_tp == world)
    world: int | None = None        # SPMD ranks (default tp)
    dp_mode: str = "replicate"
    mtp_k: int = 0                  # MTP draft tokens per verify step (0 = no speculative decoding)
    load_mtp: bool = True           # load the MTP layer even at k = 0 (same target graphs for every k -> shared cache)
    tp_collective: str = "all_reduce"  # split DP: "all_reduce" | "reduce_scatter_all_gather" (sequence parallel HC)
    moe_dispatch: str = "all_gather"  # split DP: "all_gather" (gather tokens, reduce-scatter partials) | "all_to_all"
    moe_a2a_cf: float = 0.0         # all_to_all capacity: 0 = S rows per destination (exact); cf > 0: min(S, ceil(cf*S*k/world)) (drops tokens: cf=2 dropped real-routing tokens at S=16)
    exec_barrier: bool = False      # NRT per-execution barrier (NEURON_RT_DISABLE_EXECUTION_BARRIER=1 when False)
    granularity: str = "layer"      # "op" | "mixer" | "layer" (see program.py)
    impls: dict = field(default_factory=lambda: dict(DEFAULT_IMPLS))
    prefill_buckets: tuple[int, ...] = (128, 512, 2048)
    decode_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    context_buckets: tuple[int, ...] = (512, 2048, 4096, 8192, 32768)
    # Pool sizes are region input shapes: keep them fixed across runs so the compile cache is reused.
    num_slots: int = 72             # GDN / PLE state slots per layer (slot 0 = scratch for padded rows)
    num_blocks: int = 2048          # QSA paged-KV blocks of 32 tokens per layer (block 0 = NULL)
    pad_token: int = 0

    def __post_init__(self):
        assert self.granularity in GRANULARITIES, self.granularity
        if self.world is None:
            self.world = self.tp
        assert self.world % self.tp == 0 and self.world % self.ep == 0, (self.world, self.tp, self.ep)
        assert self.dp_mode in ("replicate", "split"), self.dp_mode
        self.layers = tuple(self.layers)
        self.prefill_buckets = tuple(sorted(self.prefill_buckets))
        self.decode_buckets = tuple(sorted(self.decode_buckets))
        self.context_buckets = tuple(sorted(self.context_buckets))
        for c in self.context_buckets:
            assert c % 32 == 0, c

    @property
    def dp(self) -> int:
        return self.world // self.tp

    @property
    def slots_per_request(self) -> int:
        return self.mtp_k + 1

    @property
    def mtp(self) -> bool:
        return self.mtp_k > 0

    def layout(self) -> dict:
        return dict(world=self.world, tp=self.tp, dp=self.dp, dp_mode=self.dp_mode, ep=self.ep,
                    moe_dispatch=self.moe_dispatch, tp_collective=self.tp_collective,
                    moe_tp=self.world // self.ep, head="vocab/tp", ple_table=f"rows/{self.world}", hc="replicated")

    @property
    def max_pos(self) -> int:
        return max(self.context_buckets)

    def to_dict(self) -> dict:
        return asdict(self)


def pick_bucket(buckets, n: int) -> int:
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")
