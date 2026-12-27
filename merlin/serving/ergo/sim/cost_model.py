"""Calibrated Trainium2 step cost model for Amazon Ergo (`merlin.sim.StepCostModel`).

Calibrated directly against verified `trn2.48xlarge` (16 chips / 64 LNC2 cores) jobs:
  - `j516` (1-hr plain FP8 C32, 505.8 tok/s/chip, 187 ms decode, 1446 tok/s busy prefill)
  - `j537` (C32 global CP decode attention breakdown: decode_gather_dyn ~28 ms / 16 layers @ 128k)
  - `j538` / `j571` (batched DSPARK C32 verify attribution at 128k & 384k: 1PASS, shared KV, drafter)
  - `j540` (real C32 prefill attribution: 16.4-17.2 ms/layer nki2 MoE = 66-82% of prefill)
  - `j565` / `j577` / `j584` (`b54630c` fresh-output `_timed()` throttle fix: plain 174->117 ms,
    verify -60 ms, SP prefill 1322->1221 ms; residual block-1 vs block-16 gap = 8 ms)
  - `j578` (flat decode kernel v2: -37% @ 128k to -68% @ 32k per layer, context-dependent)
  - `j350` / `j358` / `j462` / `v10.11` (C1 `block=16`, 38 ms plain / 53-59 ms verify)

Supports overriding individual L1 kernel costs from a 1-chip (`trn2.3xlarge`) contributor's
`kernel_bench.py --export rows.jsonl` output so 1-core speedups can be projected directly
onto full 16-chip C32/C1 workloads on CPU.

Measured step laws (`StepLaw`): the served tables (`c32_served`, `c1_dspark`) are anchored on the wall time between
consecutive step starts of the one-hour runs j1048 (C32) and j1049 (C1). The components above then only say by how
much a what-if override moves the step: cost = law + components(config) - components(the table's own config). The laws were
fitted on the first half of each window and checked on the second (`docs/SIMULATOR_WORKFLOW.md`, 2C):
  - global CP attention costs each sequence its OWN context: every rank scans its stripe of every sequence's pages, so
    a decode step grows with the SUM of the live contexts and a prefill step with the sum over its pieces (an SP
    request's four pieces each scan the whole context). Pricing every row at the longest context was 3.1x too high;
  - rows only choose the padded bucket (SPMD step), so a decode step is one intercept per bucket;
  - a host-tier page costs what its copy costs, whichever KV pool it belongs to.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, StepCost, StepSummary, read_jsonl

NUM_MOE_LAYERS = 63
NUM_LOCAL_LAYERS = 48
NUM_GLOBAL_LAYERS = 16


@dataclass(frozen=True)
class StepLaw:
    """Wall ms of a step (host gap included, host-tier paging excluded), fitted on recorded steps."""

    decode_ms_by_rows: tuple[tuple[int, float], ...]  # (rows per DP group up to, intercept)
    decode_ms_per_mtok: float  # per 1M tokens of context summed over the decoding sequences
    prefill_ms_by_chunk: tuple[tuple[int, float], ...]  # (longest piece up to, intercept)
    prefill_ms_per_4k: float  # per 4,096 prefilled tokens
    prefill_ms_per_mtok: float  # per 1M tokens of context summed over the prefill pieces
    # serial speculation (C1): a lone verify block, a lone plain row, and rows of several requests (never verified)
    verify: tuple[float, float] | None = None  # (ms, ms per 1M context tokens)
    plain_one: tuple[float, float] | None = None
    plain_many: tuple[float, float, float] | None = None  # (ms, ms per sequence, ms per 1M context tokens)


def _bucket(table: tuple[tuple[int, float], ...], x: float) -> float:
    return next((ms for hi, ms in table if x <= hi), table[-1][1])


C32_LAW = StepLaw(  # j1048 (decode: window's first half; prefill: warm-up, plus j1033's first half for partial steps)
    decode_ms_by_rows=((8, 107.2), (16, 129.9), (32, 131.3)),
    decode_ms_per_mtok=14.33,
    prefill_ms_by_chunk=((128, 337.8), (256, 395.1), (512, 645.0), (1024, 715.5)),
    prefill_ms_per_4k=80.6,
    prefill_ms_per_mtok=237.9,
)
C1_LAW = StepLaw(  # j1049, window's first half
    decode_ms_by_rows=((1, 51.8), (8, 53.0)),
    decode_ms_per_mtok=5.7,
    prefill_ms_by_chunk=((128, 300.0), (512, 604.0), (1024, 759.2)),
    prefill_ms_per_4k=177.2,
    prefill_ms_per_mtok=189.1,
    verify=(51.88, 19.97),
    plain_one=(51.8, 6.4),
    plain_many=(53.0, 1.79, 5.7),
)


@dataclass(frozen=True)
class ErgoCostConfig:
    """Physical cost parameters for Ergo on one `trn2.48xlarge` (64 LNC2 cores)."""

    name: str = "ergo-c32-fp8-dspark"
    chips: int = 16
    groups: int = 4
    # ── Prefill MoE (63 layers, per-layer ms at SP 4x1024 = 4096 rows) ────────
    # j359/j540/j560: collectives 4.48 ms + router/tables/shared 1.65 ms + per-region 2.5 ms
    # + skewed items (13.0 on busiest LNC program vs 4.0 uniform) x (matmul/DMA + epilogue).
    prefill_moe_coll_ms: float = 4.48
    prefill_moe_fixed_ms: float = 1.65
    prefill_moe_region_ms: float = 2.50  # block_prefill=1 per-region gap vs chained (j545/j560)
    prefill_moe_skew_items: float = 13.0  # busiest LNC program items at 4096 tokens (4.0 = uniform)
    prefill_moe_item_compute_ms: float = 0.42  # matmuls + weight DMA + gather/scatter per item
    prefill_moe_item_epilogue_ms: float = 0.185  # serialized small-instruction epilogue per item
    prefill_lnc_balance: bool = False  # ERGO_MOE_PREFILL_BALANCE: 13 -> ~10 items on hottest prog
    prefill_hot_expert_cap_items: float = 0.0  # >0: cross-rank hot-expert replication cap (items)
    prefill_epilogue_scale: float = 1.0  # <1.0: epilogue kernel rewrite speedup
    prefill_block_layers: int = 1  # >1: multi-layer prefill fusion shrinks prefill_moe_region_ms
    prefill_a_out_sync_ms: float = 95.0  # j584: b54630c fresh-output throttle saves ~100 ms on SP prefill
    # ── Prefill attention + embed/dense/head (j540 real weights) ──────────────
    prefill_local_attn_ms_per_layer: float = 3.05  # 48 layers -> ~146 ms at 1024 tok/group
    prefill_cp_qkv_out_ms_per_layer: float = 8.40  # 16 layers -> ~134 ms at 8k
    prefill_cp_chunk_ms_per_100k_ctx: float = 140.0  # scales with prior context length (j540: +280 ms @ 300k)
    prefill_embed_dense_head_ms: float = 22.0
    # ── Decode / verify step (block=1 vs block=16, j584 & v10.11) ─────────────
    decode_block_layers: int = 1  # C32 = 1 (130 regions), C1 = 16 (4 regions)
    decode_a_out_sync_bug: bool = True  # Pre-b54630c _timed() a_out stall (+56 ms plain, +60 ms verify, +95 ms prefill)
    decode_block1_pipelined_extra_ms: float = 8.0  # j584: residual block-1 vs block-16 gap (117 vs 109 ms)
    decode_local_attn_fused: bool = True
    decode_local_ms_per_layer: float = 0.17  # fused nkilib (~8.2 ms / 48 layers; torch ~0.76 ms)
    decode_proj_tp_ms: float = 22.8  # v10.11: QKV/o-proj + TP16 all-reduce across 64 layers (C1 block=16: ~4.0 ms)
    decode_moe_base_ms_per_layer: float = 0.38  # C1 B1 (j350); C32 scales with rows/group
    decode_moe_1pass: bool = True  # ERGO_MOE_DECODE_1PASS=1 (j417/j538)
    decode_moe_scale: float = 1.0  # 1-chip kernel override multiplier
    decode_cp_global_ms_per_layer_128k: float = 1.75  # j537/v10.11: 28 ms / 16 layers (dyn kernel + 4 CP colls)
    decode_cp_global_ms_per_128k_slope: float = 0.50  # plain extra ms/layer per +128k context above 128k
    decode_cp_shared_s: int = 4  # ERGO_CP_SHARED_S=4: shared KV read across verify block (j538)
    decode_cp_flat_v2: bool = False  # j578 flat decode kernel v2 (context-dependent -37% @ 128k to -68% @ 32k)
    decode_cp_flat_scale: float = 1.0  # explicit multiplier override (or from 1-chip gqa_decode bench)
    decode_embed_head_ms: float = 5.0  # v10.11: head + embed + dense layer 0 (C1: 1.5 ms)
    # ── DSPARK drafter (j454 / j538 / v10.11) ─────────────────────────────────
    dspark_batched: bool = True
    drafter_base_ms: float = 5.5
    drafter_per_slot_ms: float = 0.32  # 32 slots -> 15.7 ms device + 2.1 ms host plan = 17.8 ms (v10.11)
    drafter_plan_ms: float = 2.1
    drafter_c1_ms: float = 3.8  # C1 single-req NKI ring kernel: 3.3 device + 0.5 plan (j454/v10.11)
    drafter_ring8: bool = False  # True adds +116 ms/verify step (j538 dead-end guard)
    # ── Host gap & host-KV tier ───────────────────────────────────────────────
    host_gap_decode_ms: float = 7.7  # j516 p50 host gap after fe31c67
    host_gap_prefill_ms: float = 8.0
    pipelined: bool = False  # ERGO_PIPELINE=1 hides host gap on decode steps (block > 1)
    host_kv_fill_ms_per_page: float = 0.08  # host DRAM -> HBM DMA per global KV page
    host_kv_spill_ms_per_page: float = 0.05
    # ── Measured anchor ───────────────────────────────────────────────────────
    law: str = ""  # "c32" | "c1": anchor on the measured StepLaw; "" = components only (tables of older configurations)
    prefill_interleave_ms: float = 0.0  # extra per prefill step that follows a decode step (see c32_served)
    # Served code newer than the law's runs: added to every step of the kind (c32_served says what each one is).
    prefill_added_ms: float = 0.0
    decode_added_ms: float = 0.0
    decode_ms_per_mtok: float = 0.0  # > 0: replaces the law's context slope of a decode step
    # Direct memory compaction on the host (see c32_compaction): from the replica's first spill on.
    compaction: bool = False
    compaction_prefill_ms: float = 235.0  # per prefill step
    compaction_ms_per_page: float = 0.27  # per spilled or filled page

    @classmethod
    def c32_plain(cls) -> "ErgoCostConfig":
        return cls(
            name="ergo-c32-fp8-plain",
            decode_block_layers=1,
            decode_a_out_sync_bug=True,
            decode_moe_1pass=False,
            decode_cp_shared_s=1,
            dspark_batched=False,
            host_gap_decode_ms=7.7,
            host_gap_prefill_ms=8.0,
        )

    @classmethod
    def c32_dspark(cls) -> "ErgoCostConfig":
        return cls(
            name="ergo-c32-fp8-dspark",
            decode_block_layers=1,
            decode_a_out_sync_bug=True,
            decode_moe_1pass=True,
            decode_cp_shared_s=4,
            dspark_batched=True,
            host_gap_decode_ms=7.7,
            host_gap_prefill_ms=8.0,
        )

    @classmethod
    def c32_served(cls) -> "ErgoCostConfig":
        """The served C32 profile (E4M1, 16 slots per group, adaptive n = 3 / 6, nkiv, block_rows 32:2, KV slab v3).

        Paging: 0.145 ms per page is the 64-rank paging bench of slab v3. It allocates the host tier outside the timed
        part, so it cannot show what growing the tier inside a step costs (c32_compaction).

        A prefill step that follows a decode step takes longer than one that follows a prefill step (the law's case):
        +31 to +82 ms in every recorded C32 run but one (c32_j1048).

        The law's runs predate the pipelined prefill MoE loop (#102): one served layer takes 6.16 ms with it and 7.01
        without at 4,096 rows (device bench 4b625f4c), so a full prefill step is 63 x 0.85 x 0.9 = 48 ms shorter here
        than the law. That gain was measured on a layer alone, not in a step, and not on C1 (left out there).

        Code newer than the law, C32 only: the 34 cold primers of the one-hour baseline took about 60 ms per prefill step
        more than the law (fp32 sums and whatever else changed; up to 20 s of late graph loads are in it). The decode
        step's +10 ms (fp32 sums, 32k window) and its context slope of 11.1 ms per 1M tokens are ESTIMATES: no trace of a
        run with this code exists."""
        return cls(
            name="ergo-c32-served",
            prefill_lnc_balance=True,
            decode_block_layers=2,
            decode_a_out_sync_bug=False,
            decode_local_attn_fused=True,
            decode_local_ms_per_layer=0.22,
            decode_moe_1pass=True,
            decode_cp_shared_s=7,
            decode_cp_flat_v2=True,
            dspark_batched=True,
            host_gap_decode_ms=7.8,
            host_gap_prefill_ms=7.8,
            host_kv_fill_ms_per_page=0.145,
            host_kv_spill_ms_per_page=0.145,
            prefill_interleave_ms=40.0,
            prefill_added_ms=60.0,
            decode_added_ms=10.0,
            decode_ms_per_mtok=11.1,
            # One served prefill MoE layer alone, back to back on 64 ranks with recorded skew: 6.16 / 5.03 / 4.51 ms at
            # 4,096 / 2,048 / 1,024 valid rows (device bench 4b625f4c), = 3.95 + 2.21 x rows / 4,096. Only that sum is
            # measured, not the split below; the whole step stays the law's. (The older tables' 14.7 ms is j540's.)
            prefill_moe_coll_ms=1.45,
            prefill_moe_fixed_ms=0.0,
            prefill_moe_item_compute_ms=0.141,  # (0.226 without the pipelined loop: +0.85 ms per 4,096 rows)
            prefill_moe_item_epilogue_ms=0.080,
            law="c32",
        )

    @classmethod
    def c32_law(cls) -> "ErgoCostConfig":
        """The configuration C32_LAW was measured on: the served one without the pipelined prefill MoE loop and without
        what later code added to the steps."""
        return replace(cls.c32_served(), name="ergo-c32-law", prefill_moe_item_compute_ms=0.226, prefill_added_ms=0.0,
                       decode_added_ms=0.0, decode_ms_per_mtok=0.0)

    @classmethod
    def c32_compaction(cls) -> "ErgoCostConfig":
        """The served table on a host whose memory is full of page cache while the KV tier's huge pages are allocated.

        With THP_MEM_ALLOC_ENABLE=1 every host buffer of 2 MiB or more asks for huge pages. When no free memory is
        left, the kernel compacts memory inside that page fault, and the replica waits for its slowest rank. Three
        one-hour runs filled the host tier on a full host: the two without huge pages (j955, j1033) show no memory
        stall (PSI 0 %) and no slow prefill; j1048, the one with them, shows 4-17 % PSI and, from the minute the stall
        starts, +235 ms per prefill step (90 % interval 182-285) and +0.27 ms per page. Decode steps keep their law.
        Huge pages and the slab allocator were always switched together, so which of the two it takes is not separated.
        Both numbers are j1048's; none was fitted to the run they are used to explain."""
        return replace(cls.c32_served(), name="ergo-c32-compaction", compaction=True)

    @classmethod
    def c32_j1048(cls) -> "ErgoCostConfig":
        """The served table with what was particular to run j1048, both from its window's first half: slab v2 paging
        (0.93 ms per page) and +330 ms, not +40, per prefill step that follows a decode step. The latter is most
        likely the host's memory compaction (c32_compaction): the same engine configuration shows +34 ms in j1046's
        short stages. The table keeps the run's own fit; do not add `compaction` to it."""
        return replace(cls.c32_law(), name="ergo-c32-j1048", host_kv_fill_ms_per_page=0.93,
                       host_kv_spill_ms_per_page=0.93, prefill_interleave_ms=330.0)

    @classmethod
    def c1_dspark(cls) -> "ErgoCostConfig":
        return cls(
            name="ergo-c1-bf16-dspark",
            decode_block_layers=16,
            decode_a_out_sync_bug=False,
            decode_moe_1pass=False,
            decode_cp_shared_s=1,
            decode_local_ms_per_layer=0.075,
            decode_proj_tp_ms=4.0,
            decode_cp_global_ms_per_layer_128k=0.35,  # C1 1 row/group (attention.md j326)
            decode_cp_global_ms_per_128k_slope=0.14,  # C1 ~345k verify ~59 ms (j462/v10.11)
            decode_embed_head_ms=1.5,
            dspark_batched=False,
            pipelined=True,
            host_gap_decode_ms=0.5,
            host_gap_prefill_ms=3.0,
            host_kv_fill_ms_per_page=0.61,  # per-page path (no slab on C1), j1033
            host_kv_spill_ms_per_page=0.61,
            law="c1",
        )

    @classmethod
    def from_profile(cls, profile_name: str, dspark_on: bool = True) -> "ErgoCostConfig":
        """The table of a service profile. C32 is the served E4M1 configuration; C32F8 / C32E4 / C32E4S keep the older
        8-slot tables. Plain decode (dspark_n=0) was last measured on the older engine: its table is c32_plain."""
        key = profile_name.upper()
        if key == "C1":
            return cls.c1_dspark()
        if not dspark_on:
            return cls.c32_plain()
        if key in ("C32", "C32S16", "C32B8"):  # (C32B8: the same blocks and weights; its decode is up to 15 % slower)
            return cls.c32_served()
        if key == "C32J1048":
            return cls.c32_j1048()
        return cls.c32_dspark()

    def with_overrides(self, overrides: dict[str, Any]) -> "ErgoCostConfig":
        kw: dict[str, Any] = {}
        fields = self.__dataclass_fields__
        for k, v in overrides.items():
            if k not in fields:
                raise KeyError(f"Unknown ErgoCostConfig field {k!r}; valid: {sorted(fields)}")
            cur = getattr(self, k)
            if isinstance(cur, bool):
                kw[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                kw[k] = int(v)
            elif isinstance(cur, float):
                kw[k] = float(v)
            else:
                kw[k] = v
        return replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_context(step: StepSummary) -> float:
    """Context tokens summed over the decoding sequences (a summary without it: mean, else longest, x sequences)."""
    tot = step.extra.get("context_tokens")
    return float(tot) if tot is not None else float((step.mean_context or step.max_context) * max(1, step.decode_seqs))


class ErgoCostModel:
    """Calibrated `StepCostModel` for Amazon Ergo on Trainium2 (`trn2.48xlarge`)."""

    # Reference baseline per-rank single-core timings (ms) used to turn a contributor's
    # 1-chip `kernel_bench.py --export rows.jsonl` into component scale factors.
    BASELINE_KERNEL_MS = {
        ("moe_partial", "prefill", "real"): 7.87,  # 13 items x 0.605 ms/item (j540 skewed kernel portion)
        ("moe_partial", "prefill", "uniform"): 2.42,  # 4 items x 0.605 ms/item (j359 uniform kernel)
        ("moe_partial", "decode", "uniform"): 0.38,  # j350 C1 B1 MoE layer
        ("moe_partial", "decode", "real"): 0.78,  # j417 1PASS R16 decode MoE
        ("gqa_decode", "global", "uniform"): 1.50,  # j537 decode_gather_dyn @ 128k
        ("gqa_decode", "local", "uniform"): 0.141,  # j508 nkilib fused local decode block
        ("draft_ring", "batched", "uniform"): 15.7,  # j454/j538 32-slot batched torch drafter
    }

    def __init__(self, cfg: ErgoCostConfig | None = None) -> None:
        self.cfg = cfg or ErgoCostConfig.c32_dspark()

    @property
    def name(self) -> str:
        return self.cfg.name

    def with_bench_rows(self, rows_or_path: list[KernelRow] | Path | str) -> "ErgoCostModel":
        """Apply 1-chip L1 `KernelRow` measurements as multipliers over the baseline model."""
        rows = read_jsonl(rows_or_path) if isinstance(rows_or_path, (Path, str)) else list(rows_or_path)
        cfg = self.cfg
        for r in rows:
            if r.error or r.device_ms <= 0:
                continue
            if r.kind == "moe_partial":
                nt = int(r.args.get("num_tokens", 0))
                if nt >= 256:
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "prefill", "real" if r.skew == "real" else "uniform")]
                    ratio = r.device_ms / base
                    cfg = replace(
                        cfg,
                        prefill_moe_item_compute_ms=cfg.prefill_moe_item_compute_ms * ratio,
                        prefill_moe_item_epilogue_ms=cfg.prefill_moe_item_epilogue_ms * ratio,
                    )
                else:
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "decode", "real" if nt >= 64 else "uniform")]
                    cfg = replace(cfg, decode_moe_scale=cfg.decode_moe_scale * (r.device_ms / base))
            elif r.kind == "gqa_decode":
                win = int(r.args.get("window", 0))
                if win == 0:
                    base = self.BASELINE_KERNEL_MS[("gqa_decode", "global", "uniform")]
                    cfg = replace(cfg, decode_cp_flat_scale=cfg.decode_cp_flat_scale * (r.device_ms / base))
                else:
                    base = self.BASELINE_KERNEL_MS[("gqa_decode", "local", "uniform")]
                    cfg = replace(cfg, decode_local_ms_per_layer=cfg.decode_local_ms_per_layer * (r.device_ms / base))
            elif r.kind == "draft_ring":
                base = self.BASELINE_KERNEL_MS[("draft_ring", "batched", "uniform")]
                ratio = r.device_ms / base
                cfg = replace(
                    cfg,
                    drafter_base_ms=cfg.drafter_base_ms * ratio,
                    drafter_per_slot_ms=cfg.drafter_per_slot_ms * ratio,
                )
        return ErgoCostModel(cfg)

    def prefill_moe_layer_ms(self, prefill_tokens: int, groups_busy: int) -> float:
        """Per-layer `moe_nki_pre2` wall ms for a prefill step (calibrated to j540/j560)."""
        c = self.cfg
        token_frac = max(0.15, min(1.5, prefill_tokens / 4096.0))
        items = c.prefill_moe_skew_items * token_frac
        if c.prefill_lnc_balance:
            items = max(4.0 * token_frac, items * (10.0 / 13.0))
        if c.prefill_hot_expert_cap_items > 0:
            items = min(items, c.prefill_hot_expert_cap_items)
        item_ms = c.prefill_moe_item_compute_ms + c.prefill_moe_item_epilogue_ms * c.prefill_epilogue_scale
        region_ms = c.prefill_moe_region_ms / max(1, c.prefill_block_layers)
        busy_adj = 0.0 if groups_busy >= c.groups else -0.5
        return max(3.5, c.prefill_moe_coll_ms + c.prefill_moe_fixed_ms + items * item_ms + region_ms + busy_adj)

    def _price_prefill(self, step: StepSummary) -> StepCost:
        c = self.cfg
        toks = max(1, step.prefill_tokens)
        g_busy = max(1, min(c.groups, step.groups_busy))
        moe_layer = self.prefill_moe_layer_ms(toks, g_busy)
        moe_total = NUM_MOE_LAYERS * moe_layer
        local_attn = NUM_LOCAL_LAYERS * c.prefill_local_attn_ms_per_layer * (0.9 + 0.1 * g_busy / c.groups)
        ctx_100k = max(0.0, step.mean_context / 100_000.0)
        cp_global = NUM_GLOBAL_LAYERS * c.prefill_cp_qkv_out_ms_per_layer + (
            c.prefill_cp_chunk_ms_per_100k_ctx * ctx_100k * (0.45 + 0.55 * g_busy / c.groups)
        )
        other = c.prefill_embed_dense_head_ms
        # Unsynced step overlaps ~10% of attention/MoE transitions relative to synced sum (j540).
        base_device_ms = (moe_total + local_attn + cp_global + other) * 0.90
        # Pre-b54630c _timed() self.a_out aliasing stall also penalized block_prefill=1 (~95 ms SP, ~50 ms lone; j584).
        sync_ms = 0.0
        if c.decode_block_layers == 1 and c.decode_a_out_sync_bug:
            sync_ms = c.prefill_a_out_sync_ms * (0.50 + 0.50 * g_busy / c.groups)
        device_ms = base_device_ms + sync_ms
        kv_ms = (
            step.host_kv_fills * c.host_kv_fill_ms_per_page
            + step.host_kv_spills * c.host_kv_spill_ms_per_page
        )
        breakdown = {
            "prefill_moe": moe_total * 0.90,
            "prefill_local_attn": local_attn * 0.90,
            "prefill_cp_global": cp_global * 0.90,
            "prefill_other": other * 0.90,
            "host_gap": c.host_gap_prefill_ms,
            "host_kv_dma": kv_ms,
        }
        if sync_ms > 0:
            breakdown["prefill_launch_overhead"] = sync_ms
        return StepCost(
            device_ms=device_ms,
            host_ms=c.host_gap_prefill_ms,
            kv_transfer_ms=kv_ms,
            breakdown=breakdown,
        )

    def _flat_v2_multiplier(self, ctx_k: float, is_verify_batched: bool) -> float:
        """Context-dependent speedup multiplier for j578 flat decode kernel v2 vs decode_gather_dyn."""
        # j578 measured:
        #   plain (6 r/grp):   32k 0.514/1.46 = 0.352, 128k 0.947/1.49 = 0.636, 512k 2.208/2.95 = 0.748
        #   verify (24 r/grp): 32k 1.905/5.94 = 0.321, 128k 3.679/5.94 = 0.619, 512k ~0.72
        if is_verify_batched:
            pts = ((32.0, 0.32), (128.0, 0.62), (512.0, 0.72))
        else:
            pts = ((32.0, 0.35), (128.0, 0.64), (512.0, 0.75))
        if ctx_k <= pts[0][0]:
            return pts[0][1]
        if ctx_k >= pts[-1][0]:
            return pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= ctx_k <= x1:
                frac = (ctx_k - x0) / (x1 - x0)
                return y0 + frac * (y1 - y0)
        return pts[-1][1]

    def _price_decode_or_verify(self, step: StepSummary) -> StepCost:
        c = self.cfg
        is_verify = step.step_kind == "verify" or step.verify_blocks > 0
        is_c1_mode = c.decode_block_layers >= 16 and not c.dspark_batched
        rows_per_group = max(1.0, step.decode_rows / max(1, c.groups))
        # Served row buckets per DP group (C32: 8 / 16 / 32 / 64; C1: 1 / 8).
        if is_c1_mode and rows_per_group <= 1.5 and not is_verify:
            row_bucket = 1.0
        elif rows_per_group <= 8.0:
            row_bucket = 8.0
        elif rows_per_group <= 16.0:
            row_bucket = 16.0
        elif rows_per_group <= 32.0:
            row_bucket = 32.0
        else:
            row_bucket = 64.0
        # A sequence scans its own context, so the batch's cost follows the mean (the calibration jobs ran equal contexts).
        ctx_k = max(8.0, (_decode_context(step) / max(1, step.decode_seqs)) / 1024.0)

        # 1. Decode MoE (63 layers: j350 / j414 / j417 / j538 / v10.11)
        if is_c1_mode and rows_per_group <= 1.5 and not is_verify:
            moe_per_layer = c.decode_moe_base_ms_per_layer  # C1 B1: ~0.38 ms -> 23.9 ms
        elif is_c1_mode and is_verify:
            moe_per_layer = 0.55  # C1 SP-verify (4 rows across 4 groups): ~34.7 ms (v10.11)
        elif row_bucket <= 8.0:
            moe_per_layer = 0.72  # C32 decode kernel @ bucket 8 (~45.4 ms, j414/v10.11)
        elif row_bucket <= 16.0:
            moe_per_layer = 0.78 if c.decode_moe_1pass else 1.11  # j417 1PASS vs nki2
        elif row_bucket <= 32.0:
            moe_per_layer = 1.03 if c.decode_moe_1pass else 1.32  # v10.11: ~65 ms @ 96 rows
        else:
            moe_per_layer = 1.32  # nki2 @ R64
        moe_ms = NUM_MOE_LAYERS * moe_per_layer * c.decode_moe_scale

        # 2. Local decode attention (48 layers) + QKV/o-proj & TP16 collectives (64 layers; v10.11)
        loc_per_layer = c.decode_local_ms_per_layer if c.decode_local_attn_fused else 0.76
        if not is_c1_mode and row_bucket > 8.0:
            loc_per_layer *= 1.0 + 0.012 * (row_bucket - 8.0)
        local_attn_ms = NUM_LOCAL_LAYERS * loc_per_layer
        proj_tp_ms = c.decode_proj_tp_ms * (1.0 + (0.04 if (is_verify and row_bucket >= 16.0) else 0.0))

        # 3. Global CP decode attention (16 layers: j537 / j538 / j571 / j578 / v10.11)
        extra_128k = max(0.0, (ctx_k - 128.0) / 128.0)
        if is_verify and c.dspark_batched:
            # j571 batched verify global CP curve across rows/group (r=8/16/24) and context (128k->384k):
            #   128k: r=8 -> ~18 ms, r=16 -> ~42 ms, r=24 -> ~52 ms (with ERGO_CP_SHARED_S=4; ~1.85x unshared)
            #   384k (+2x128k): r=8 -> +49 ms, r=16 -> +72 ms, r=24 -> +182 ms
            rpg = min(32.0, max(4.0, rows_per_group))
            base_128k_total = 18.0 + (rpg - 8.0) * (34.0 / 16.0) if rpg >= 8.0 else 18.0 * (rpg / 8.0)
            if rpg <= 16.0:
                slope_per_128k = 24.5 + max(0.0, rpg - 8.0) * (11.5 / 8.0)
            else:
                slope_per_128k = 36.0 + (rpg - 16.0) * (55.0 / 8.0)
            shared_mult = 1.0 if c.decode_cp_shared_s >= 4 else 1.85
            global_attn_ms = (base_128k_total + extra_128k * slope_per_128k) * shared_mult
        else:
            g_per_layer = c.decode_cp_global_ms_per_layer_128k + extra_128k * c.decode_cp_global_ms_per_128k_slope
            if is_c1_mode and is_verify:
                g_per_layer *= 1.35
            global_attn_ms = NUM_GLOBAL_LAYERS * g_per_layer

        if c.decode_cp_flat_v2 and not is_c1_mode:
            global_attn_ms *= self._flat_v2_multiplier(ctx_k, is_verify and c.dspark_batched)
        global_attn_ms *= c.decode_cp_flat_scale

        # 4. Region launch / sync overhead (j504 / j565 / j577 / j584)
        if c.decode_block_layers == 1:
            if c.decode_a_out_sync_bug:
                # j584: pre-fix _timed() added +56 ms on plain decode and +60 ms on batched verify
                sync_extra = 60.0 if (is_verify and c.dspark_batched) else 56.0
                launch_ms = c.decode_block1_pipelined_extra_ms + sync_extra
            else:
                launch_ms = c.decode_block1_pipelined_extra_ms
        elif c.decode_block_layers < 16:
            launch_ms = 3.5
        else:
            launch_ms = 0.0

        # 5. DSPARK drafter (j454 / j538 / v10.11)
        drafter_ms = 0.0
        if is_verify:
            if c.dspark_batched:
                slots = max(1, step.verify_blocks)
                drafter_ms = c.drafter_base_ms + c.drafter_per_slot_ms * slots + c.drafter_plan_ms
                if c.drafter_ring8:
                    drafter_ms += 116.0  # j538: torch FP8 ring dequant penalty
            else:
                drafter_ms = c.drafter_c1_ms

        other_ms = c.decode_embed_head_ms + (1.0 if (is_verify and c.dspark_batched and row_bucket >= 16.0) else 0.0)
        device_ms = moe_ms + local_attn_ms + proj_tp_ms + global_attn_ms + other_ms + launch_ms + drafter_ms
        host_ms = 0.0 if (c.pipelined and c.decode_block_layers > 1) else c.host_gap_decode_ms
        kv_ms = (
            step.host_kv_fills * c.host_kv_fill_ms_per_page
            + step.host_kv_spills * c.host_kv_spill_ms_per_page
        )
        return StepCost(
            device_ms=device_ms,
            host_ms=host_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "decode_moe": moe_ms,
                "decode_local_attn": local_attn_ms,
                "decode_proj_tp": proj_tp_ms,
                "decode_cp_global": global_attn_ms,
                "decode_launch_overhead": launch_ms,
                "dspark_drafter": drafter_ms,
                "decode_other": other_ms,
                "host_gap": host_ms,
                "host_kv_dma": kv_ms,
            },
        )

    def _components(self, step: StepSummary) -> StepCost:
        return self._price_prefill(step) if step.step_kind == "prefill" else self._price_decode_or_verify(step)

    def _law_ms(self, step: StepSummary) -> float:
        """The measured wall ms of the step under this table's own configuration."""
        law = C1_LAW if self.cfg.law == "c1" else C32_LAW
        if step.step_kind == "prefill":
            pieces = step.extra.get("piece_context")
            if pieces is None:
                pieces = step.mean_context * max(1, step.groups_busy)
            return (_bucket(law.prefill_ms_by_chunk, step.prefill_chunk or step.prefill_tokens)
                    + law.prefill_ms_per_4k * step.prefill_tokens / 4096.0 + law.prefill_ms_per_mtok * pieces / 1e6)
        ctx_m = _decode_context(step) / 1e6
        if step.verify_blocks and law.verify:
            return law.verify[0] + law.verify[1] * ctx_m
        if law.plain_one and step.decode_seqs <= 1:
            return law.plain_one[0] + law.plain_one[1] * ctx_m
        if law.plain_many:
            return law.plain_many[0] + law.plain_many[1] * step.decode_seqs + law.plain_many[2] * ctx_m
        rows = step.extra.get("max_group_rows") or step.decode_rows / max(1, self.cfg.groups)
        return _bucket(law.decode_ms_by_rows, rows) + law.decode_ms_per_mtok * ctx_m

    def price_step(self, step: StepSummary) -> StepCost:
        cost, c = self._components(step), self.cfg
        if not c.law:
            return cost
        ref_cfg = _LAW_TABLES[c.law]()
        ref = self._components(step) if c == ref_cfg else ErgoCostModel(ref_cfg)._components(step)
        # The law's wall time holds the reference's host gap. A what-if moves the step by what its components move (ms).
        device = max(1.0, self._law_ms(step) - ref.host_ms + cost.device_ms - ref.device_ms)
        breakdown = {**cost.breakdown, "law_residual": device - cost.device_ms}  # measured, in no component (or < 0)
        if step.step_kind == "prefill" and step.extra.get("after_decode") and c.prefill_interleave_ms:
            device += c.prefill_interleave_ms
            breakdown["prefill_interleave"] = c.prefill_interleave_ms
        if step.step_kind == "prefill":
            device += c.prefill_added_ms
        else:
            device += c.decode_added_ms
            if c.decode_ms_per_mtok > 0:
                law = C1_LAW if c.law == "c1" else C32_LAW
                device += (c.decode_ms_per_mtok - law.decode_ms_per_mtok) * _decode_context(step) / 1e6
        cost = replace(cost, device_ms=device, breakdown=breakdown)
        if c.compaction and step.extra.get("host_tier_used"):
            stall = c.compaction_ms_per_page * (step.host_kv_fills + step.host_kv_spills)
            stall += c.compaction_prefill_ms if step.step_kind == "prefill" else 0.0
            breakdown["compaction_stall"] = stall
            cost = replace(cost, host_ms=cost.host_ms + stall)
        return cost


_LAW_TABLES = {"c32": ErgoCostConfig.c32_law, "c1": ErgoCostConfig.c1_dspark}
