"""Calibrated Trainium2 step cost model for GLM-5.3-Flash (`merlin.sim.StepCostModel`).

Calibrated directly against verified `trn2.48xlarge` (16 chips / 64 LNC2 cores, 2 replicas x
32 ranks, `tp=8 x dp=4`, `ep=32`) campaign measurements:
  - R13 (`990cfa2`, C64 8k1k): 419.45 tok/s/chip @ 19.82 tok/s/user, TPOT 50.44 ms, 16r cap 62.9 ms
  - R14 (`aed9477`, C64 8k1k): 443.65 tok/s/chip @ 21.61 tok/s/user, TPOT 46.28 ms, 8r/16r 41.96/55.43 ms
  - R17 (`23718f7`, C64 8k1k): 452.37 tok/s/chip @ 22.23 tok/s/user, TPOT 44.98 ms, 8r/16r 40.28/52.53 ms
  - R18 (`ce90d05`, C64 8k1k): 456.14 tok/s/chip @ 22.20 tok/s/user, TPOT 45.04 ms, prefill 4096x8k 1650.2 ms
  - R19 MoE what-if (`ALIGNMENT.md`): decode MoE 0.588 ms @ M=32, 0.733 ms @ M=64; 0.8x unlocks C128 @ 633.5
  - AgentX (`j5` / `j12` / `j23` / `j24`): prefill 2048 @ 32k/131k/262k = 760 / 1160 / 1560 ms;
    C1 solo MTP k=3 @ 262k = 34.15 ms (`spec_solo=True`, CP-8 striped DSA arena)

Supports overriding individual L1 kernel costs from either:
  1. Merlin `KernelRow` JSONL (`kernel_bench.py --export rows.jsonl`), or
  2. Flat `glm5-trn2` / ServingStudioSim bench JSONL (`kernel_bench.py --export-glm5-bench`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim.schema import KernelRow, StepCost, StepSummary

NUM_LAYERS = 45
NUM_KDA_LAYERS = 34
NUM_DSA_LAYERS = 11
NUM_DENSE_LAYERS = 3
NUM_MOE_LAYERS = 42


def _load_bench_entries(rows_or_path: list[KernelRow] | list[dict[str, Any]] | Path | str) -> list[dict[str, Any]]:
    """Read either `KernelRow` JSONL or flat `glm5-trn2` bench JSONL into normalized dicts."""
    if isinstance(rows_or_path, (Path, str)):
        raw_items: list[Any] = []
        with Path(rows_or_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text or text.startswith("#"):
                    continue
                raw_items.append(json.loads(text))
    else:
        raw_items = list(rows_or_path)

    out: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, KernelRow):
            if item.error or item.device_ms <= 0:
                continue
            out.append(
                {
                    "kind": item.kind,
                    "impl": item.impl,
                    "device_ms": float(item.device_ms),
                    "args": dict(item.args),
                    "skew": item.skew,
                }
            )
            continue
        if not isinstance(item, dict) or item.get("error"):
            continue
        ms = item.get("device_ms")
        if ms is None or float(ms) <= 0:
            continue
        if isinstance(item.get("args"), dict):
            args = dict(item["args"])
        else:
            args = {}
            if item.get("tokens") is not None:
                args["num_tokens"] = int(item["tokens"])
            if item.get("batch") is not None:
                args["batch_size"] = int(item["batch"])
            if item.get("context") is not None:
                args["context_len"] = int(item["context"])
            if item.get("tp") is not None:
                args["tp"] = int(item["tp"])
            if item.get("ep") is not None:
                args["ep"] = int(item["ep"])
        out.append(
            {
                "kind": str(item.get("kind", "")),
                "impl": str(item.get("impl", "")),
                "device_ms": float(ms),
                "args": args,
                "skew": str(item.get("skew", "uniform")),
            }
        )
    return out


# issue #125: glm-agentx-uc-c32 j7's measured 512-row prefill steps (bucket, ms; `prefill_t512_step_ms`)
J7_T512_STEP_MS = ((131072, 470.1), (262144, 687.1), (393216, 921.0), (524288, 1079.0), (1048576, 2013.0))


@dataclass(frozen=True)
class Glm5CostConfig:
    """Physical cost parameters for GLM-5.3-Flash on Trainium2 (`trn2.48xlarge` or `trn2.3xlarge`)."""

    name: str = "glm53-r18-8k1k"
    chips: int = 16
    replicas: int = 2
    dp: int = 4
    tp: int = 8
    arena_cp: int = 1  # 1: replicated (8k1k); 8: CP-striped arena (AgentX)

    # ── Prefill regime ("r18_8k1k" vs "agentx_i15") ──────────────────────────
    # R18 8k1k (ce90d05): 4096x8192 = 1650.2 ms (R14 = 1690.9 ms), 2048x8192 = 1027 ms (R10 = 1052 ms).
    # AgentX i15 (plan-15 NKI prefill mHC + plan-30 BF16 MoE RS + CP-8 arena):
    #   2048x32k = 760 ms (j23), 2048x131k = 1160 ms (j24), 2048x262k = 1560 ms (j24).
    prefill_regime: str = "r18_8k1k"  # "r18_8k1k" | "agentx"
    prefill_moe_scale: float = 1.0  # R18 vs R14: 0.93 -> 1.0 (R14 sets 1.075)
    prefill_kda_scale: float = 1.0
    prefill_dsa_scale: float = 1.0
    prefill_mhc_scale: float = 1.0
    prefill_coll_scale: float = 1.0

    # ── Decode / verify per-layer baselines (R18 ce90d05 @ ctx=8192) ─────────
    # R18 region probe (rank 0, ctx 8192): 8 rows/grp (M=32) = 40.28 ms, 16 rows/grp (M=64) = 52.53 ms.
    #   42 MoE layers: 0.588 ms @ M=32 (24.70 ms), 0.733 ms @ M=64 (30.79 ms)  [ALIGNMENT.md L390]
    #   11 DSA layers: 0.490 ms @ B=8  (5.39 ms),  0.650 ms @ B=16 (7.15 ms)   [R14 NKI front x0.6]
    #   34 KDA layers: 0.145 ms @ B=8  (4.93 ms),  0.215 ms @ B=16 (7.31 ms)   [R17 fused KDA]
    #   45 mHC pairs:  0.042 ms @ B=8  (1.89 ms),  0.058 ms @ B=16 (2.61 ms)   [R17/R19 fused20]
    #   3 dense + head/embed + 48*0.05 gaps: 3.37 ms @ B=8, 4.67 ms @ B=16
    #   Total: 40.28 ms @ B=8, 52.53 ms @ B=16.
    decode_moe_m32_ms: float = 0.588
    decode_moe_m64_ms: float = 0.733
    decode_moe_m128_ms: float = 1.080
    decode_moe_solo_ms: float = 0.250  # C1 solo (4 real rows across 32 ranks -> ~1 active expert/rank)
    decode_moe_scale: float = 1.0  # R19 what-if: 0.8 unlocks C128 (<49 ms cap)
    decode_dsa_b8_8k_ms: float = 0.490
    decode_dsa_b16_8k_ms: float = 0.650
    decode_dsa_b32_8k_ms: float = 0.960
    decode_dsa_solo_8k_ms: float = 0.380
    decode_dsa_scale: float = 1.0  # R13 vs R14/R18: 1.667
    decode_kda_b8_ms: float = 0.145
    decode_kda_b16_ms: float = 0.215
    decode_kda_b32_ms: float = 0.340
    decode_kda_solo_ms: float = 0.170  # quad-KDA chain on 4 solo verify rows
    decode_kda_scale: float = 1.0  # R14 vs R17/R18: 1.111
    decode_mhc_b8_ms: float = 0.042
    decode_mhc_b16_ms: float = 0.058
    decode_mhc_b32_ms: float = 0.088
    decode_mhc_scale: float = 1.0  # R14 vs R17/R18: 1.111
    decode_other_b8_ms: float = 3.37  # 3 dense FFN + embed/head + 48 x 0.05 ms region gaps
    decode_other_b16_ms: float = 4.67
    decode_other_b32_ms: float = 6.40

    # ── MTP speculative verify overhead (1 MTP layer + draft passes) ─────────
    mtp_draft_pass_ms: float = 1.90  # per draft pass (B=16 @ 8k); scales mildly with rows/ctx
    mtp_solo_draft_ms: float = 1.45  # solo-block draft pass (4 rows / 1 row)

    # ── Host launch gap & host-DRAM prefix tier DMA ──────────────────────────
    pipelined: bool = False  # R18 official ran synchronous (~4.4 ms gap); i15 DECODE_PIPELINE=1 cuts to ~1.0 ms
    host_gap_decode_sync_ms: float = 4.40  # ALIGNMENT.md R3/R18: in-service TPOT - device step = ~4.4 ms
    host_gap_decode_pipe_ms: float = 1.00  # settings.py L283 (j161): ~1 ms idle cut by pipelining
    host_gap_prefill_ms: float = 6.00
    host_kv_fill_ms_per_page: float = 0.90  # prefix_cache.py L86 (j6): ~3.8 GB/s fill, 3.35 MB/rank/logical page
    host_kv_spill_ms_per_page: float = 1.10  # ~3.0 GB/s spill
    host_kv_snap_ms: float = 5.00  # 18.4 MB KDA snapshot DMA per rank
    d2d_copy_ms_per_page: float = 0.35  # device-to-device arena page copy
    # issue 19 xmove (sim-only): a cross-group prefix migration through per-rank host shm = a spill + a fill per
    # logical page (1.10 + 0.90) and a snapshot out + in (2 x 5.00)
    xmove_ms_per_page: float = 2.00
    xmove_snap_ms: float = 10.00

    # ── Issue 19 option A: a wider-TP layout (tp > 8, e.g. TP16 x DP2) ───────
    # Each per-rank shape equals the TP8 one at tp / 8 x the rows per group (TP16: 4096-row prefill chunks, 32 verify
    # rows per group), so a step is priced as the TP8 step of the same per-rank shape (rows / (tp / 8), dp x tp / 8)
    # times the measured whole-step ratio (j41 step-1 probe, rank-0 warm medians on 32 cores, TP16 / TP8):
    #   prefill 4096 vs 2048 rows: 1.094 @ 65k, 1.119 @ 131k; verify 32 vs 16 rows: 1.111 @ 32k, 1.154 @ 131k, 1.105 @ 393k
    # interpolated in log2(context) and held flat past the probed range (wide_tp_extrapolate: continue the last
    # segment's slope instead); wide_tp_ratio_scale scales every ratio (sensitivity). Host-tier / xmove transfers move
    # 8 / tp of the bytes per rank (the CP-tp stripe and the KDA heads are split over tp ranks).
    wide_tp_prefill_ratio: tuple = ((65536, 1.094), (131072, 1.119))
    wide_tp_verify_ratio: tuple = ((32768, 1.111), (131072, 1.154), (393216, 1.105))
    wide_tp_ratio_scale: float = 1.0
    wide_tp_extrapolate: bool = False

    # ── Issue #125 (opt-in, sim-only): 512-row prefill chunks refit to j7 ─────
    # glm-agentx-uc-c32 check j7 (full node, rank 0, warm pass 1) measured whole 512-row prefill steps of 470.1 / 687.1 /
    # 921.0 / 1079.0 / 2013.0 ms at the 131,072 / 262,144 / 393,216 / 524,288 / 1,048,576 buckets. With these points
    # (bucket, step ms) a T <= 512 step's `prefill_dsa` is the interpolated step time (linear in context, held past the
    # last point) minus the model's non-DSA terms (which do not depend on context); below the first point it runs
    # linearly from the formula's 32,768 value to the first point. () = the formula (every baseline unchanged).
    prefill_t512_step_ms: tuple = ()

    @classmethod
    def r13_8k1k(cls) -> "Glm5CostConfig":
        """Official R13 (`990cfa2`, C64 8k1k: 419.45 tok/s/chip, TPOT 50.44 ms, 16r cap 62.9 ms)."""
        return cls(
            name="glm53-r13-8k1k",
            prefill_regime="r18_8k1k",
            prefill_moe_scale=1.0 / 0.93,
            decode_dsa_scale=1.0 / 0.60,
            decode_kda_scale=1.0 / 0.90,
            decode_mhc_scale=1.0 / 0.90,
            pipelined=False,
        )

    @classmethod
    def r14_8k1k(cls) -> "Glm5CostConfig":
        """Official R14 (`aed9477`, C64 8k1k: 443.65 tok/s/chip, TPOT 46.28 ms, 8r/16r 41.96/55.43 ms)."""
        return cls(
            name="glm53-r14-8k1k",
            prefill_regime="r18_8k1k",
            prefill_moe_scale=1.0 / 0.93,
            decode_dsa_scale=1.0,
            decode_kda_scale=1.0 / 0.90,
            decode_mhc_scale=1.0 / 0.90,
            pipelined=False,
        )

    @classmethod
    def r17_8k1k(cls) -> "Glm5CostConfig":
        """Official R17 (`23718f7`, C64 8k1k: 452.37 tok/s/chip, TPOT 44.98 ms, 8r/16r 40.28/52.53 ms)."""
        return cls(
            name="glm53-r17-8k1k",
            prefill_regime="r18_8k1k",
            prefill_moe_scale=1.0 / 0.93,
            pipelined=False,
        )

    @classmethod
    def r18_8k1k(cls) -> "Glm5CostConfig":
        """Official R18 (`ce90d05`, C64 8k1k: 456.14 tok/s/chip @ 22.20, TPOT 45.04 ms, prefill 1650.2 ms)."""
        return cls(
            name="glm53-r18-8k1k",
            prefill_regime="r18_8k1k",
            pipelined=False,
        )

    @classmethod
    def r18_8k1k_mtp(cls) -> "Glm5CostConfig":
        """Current i15 8k1k service (R18 kernels + pipelined decode + chunk 8192 + MTP k=1/k=3)."""
        return cls(
            name="glm53-i15-8k1k-mtp",
            prefill_regime="agentx",
            pipelined=True,
        )

    @classmethod
    def agentx_uc_c32(cls) -> "Glm5CostConfig":
        """AgentX uncapped 1M throughput profile (`AGENTX_UC_C32`: CP-8 arena, MTP k=3, host tier, coalesce)."""
        return cls(
            name="glm53-agentx-uc-c32",
            chips=16,
            replicas=2,
            dp=4,
            tp=8,
            arena_cp=8,
            prefill_regime="agentx",
            pipelined=True,
        )

    @classmethod
    def agentx_uc_c32_j7(cls) -> "Glm5CostConfig":
        """`agentx_uc_c32` with its 512-row prefill steps refit to j7 (issue #125, `prefill_t512_step_ms`)."""
        return replace(cls.agentx_uc_c32(), name="glm53-agentx-uc-c32-j7", prefill_t512_step_ms=J7_T512_STEP_MS)

    @classmethod
    def agentx_c1(cls) -> "Glm5CostConfig":
        """AgentX latency profile (`AGENTX_C1` / `AGENTX_UC_C1`: CP-8 arena, MTP k=3 solo, decode priority)."""
        return cls(
            name="glm53-agentx-c1-solo",
            chips=16,
            replicas=2,
            dp=4,
            tp=8,
            arena_cp=8,
            prefill_regime="agentx",
            pipelined=True,
            host_gap_decode_pipe_ms=0.60,
        )

    @classmethod
    def trn2_1chip(cls) -> "Glm5CostConfig":
        """Single-chip `trn2.3xlarge` bringup profile (1 replica x 4 LNC2 cores, `tp=2`, `dp=2`, `ep=4`)."""
        return cls(
            name="glm53-trn2-1chip",
            chips=1,
            replicas=1,
            dp=2,
            tp=2,
            arena_cp=2,
            prefill_regime="agentx",
            pipelined=True,
        )

    @classmethod
    def from_profile(cls, profile_name: str, *, mtp_k: int | None = None) -> "Glm5CostConfig":
        key = profile_name.upper()
        if key == "TRN2_1CHIP":
            return cls.trn2_1chip()
        if key in ("AGENTX_C1", "AGENTX_UC_C1"):
            return cls.agentx_c1()
        if key in ("AGENTX_C22", "AGENTX_UC_C32"):
            return cls.agentx_uc_c32()
        if mtp_k == 0:
            return cls.r18_8k1k()
        return cls.r18_8k1k_mtp()

    def with_overrides(self, overrides: dict[str, Any]) -> "Glm5CostConfig":
        kw: dict[str, Any] = {}
        fields = self.__dataclass_fields__
        for k, v in overrides.items():
            if k not in fields:
                raise KeyError(f"Unknown Glm5CostConfig field {k!r}; valid: {sorted(fields)}")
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


class Glm5CostModel:
    """Calibrated `StepCostModel` for GLM-5.3-Flash on Trainium2."""

    # Reference single-rank L1 kernel timings (ms) used to project 1-chip bench rows onto full-node runs.
    BASELINE_KERNEL_MS = {
        ("moe_partial", "decode", 32): 0.588,  # ALIGNMENT.md L390: M=32 (8 rows/grp x 4 DP)
        ("moe_partial", "decode", 64): 0.733,  # ALIGNMENT.md L390: M=64 (16 rows/grp x 4 DP)
        ("moe_partial", "prefill", 16384): 16.50,  # R18 prefill MoE per layer @ T=4096 x 4 DP
        ("dsa_decode", "decode", 8): 0.490,  # R14/R18 NKI front + sparse top-512 @ B=8, ctx=8192
        ("dsa_decode", "decode", 16): 0.650,  # @ B=16, ctx=8192
        ("dsa_prefill", "prefill", 4096): 14.50,
        ("kda_decode", "decode", 8): 0.145,  # R17 fused KDA decode @ B=8
        ("kda_decode", "decode", 16): 0.215,  # R17 fused KDA decode @ B=16
        ("kda_prefill", "prefill", 4096): 11.20,
        ("mhc_pre", "decode", 8): 0.028,
        ("mhc_post", "decode", 8): 0.014,
        ("mhc_pre", "prefill", 512): 0.220,
        ("mhc_post", "prefill", 512): 0.120,
    }

    def __init__(self, cfg: Glm5CostConfig | None = None) -> None:
        self.cfg = cfg or Glm5CostConfig.r18_8k1k()

    @property
    def name(self) -> str:
        return self.cfg.name

    def with_bench_rows(
        self,
        rows_or_path: list[KernelRow] | list[dict[str, Any]] | Path | str,
    ) -> "Glm5CostModel":
        """Apply 1-chip L1 bench measurements (KernelRow or glm5-trn2 JSONL) as component scales."""
        entries = _load_bench_entries(rows_or_path)
        cfg = self.cfg
        for e in entries:
            kind = e["kind"]
            ms = e["device_ms"]
            args = e["args"]
            if kind == "moe_partial":
                nt = int(args.get("num_tokens", 0))
                if nt <= 64:
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "decode", 64 if nt > 32 else 32)]
                    cfg = replace(cfg, decode_moe_scale=cfg.decode_moe_scale * (ms / base))
                else:
                    scale_m = max(0.25, nt / 16384.0)
                    base = self.BASELINE_KERNEL_MS[("moe_partial", "prefill", 16384)] * scale_m
                    cfg = replace(cfg, prefill_moe_scale=cfg.prefill_moe_scale * (ms / base))
            elif kind == "dsa_decode":
                b = int(args.get("batch_size", args.get("num_tokens", 8)))
                base = self.BASELINE_KERNEL_MS[("dsa_decode", "decode", 16 if b > 8 else 8)]
                cfg = replace(cfg, decode_dsa_scale=cfg.decode_dsa_scale * (ms / base))
            elif kind == "dsa_prefill":
                nt = int(args.get("num_tokens", 4096))
                base = self.BASELINE_KERNEL_MS[("dsa_prefill", "prefill", 4096)] * max(0.25, nt / 4096.0)
                cfg = replace(cfg, prefill_dsa_scale=cfg.prefill_dsa_scale * (ms / base))
            elif kind == "kda_decode":
                b = int(args.get("batch_size", args.get("num_tokens", 8)))
                base = self.BASELINE_KERNEL_MS[("kda_decode", "decode", 16 if b > 8 else 8)]
                cfg = replace(cfg, decode_kda_scale=cfg.decode_kda_scale * (ms / base))
            elif kind == "kda_prefill":
                nt = int(args.get("num_tokens", 4096))
                base = self.BASELINE_KERNEL_MS[("kda_prefill", "prefill", 4096)] * max(0.25, nt / 4096.0)
                cfg = replace(cfg, prefill_kda_scale=cfg.prefill_kda_scale * (ms / base))
            elif kind in ("mhc_pre", "mhc_post"):
                nt = int(args.get("num_tokens", 8))
                if nt <= 16:
                    base = self.BASELINE_KERNEL_MS[(kind, "decode", 8)]
                    cfg = replace(cfg, decode_mhc_scale=cfg.decode_mhc_scale * (ms / base))
                else:
                    base = self.BASELINE_KERNEL_MS[(kind, "prefill", 512)] * max(0.25, nt / 512.0)
                    cfg = replace(cfg, prefill_mhc_scale=cfg.prefill_mhc_scale * (ms / base))
        return Glm5CostModel(cfg)

    def _kv_ops_ms(self, step: StepSummary) -> float:
        c = self.cfg
        extra = step.extra or {}
        snaps = int(extra.get("host_snap_ops", 0))
        d2d_pages = int(extra.get("d2d_copy_pages", 0))
        return (
            int(extra.get("xmove_pages", 0)) * c.xmove_ms_per_page
            + int(extra.get("xmove_snaps", 0)) * c.xmove_snap_ms
            + step.host_kv_fills * c.host_kv_fill_ms_per_page
            + step.host_kv_spills * c.host_kv_spill_ms_per_page
            + snaps * c.host_kv_snap_ms
            + d2d_pages * c.d2d_copy_ms_per_page
        )

    def _price_prefill(self, step: StepSummary) -> StepCost:
        c = self.cfg
        extra = step.extra or {}
        # Static compiled shape (T, C) determines most of the prefill forward cost on Trainium2.
        chunk_t = int(extra.get("shape_t") or step.prefill_chunk or 4096)
        ctx_bucket = int(extra.get("shape_c") or max(step.max_context, chunk_t))
        eff_ctx = max(ctx_bucket, step.max_context, chunk_t)

        if c.prefill_regime == "agentx":
            # Calibrated to latest i15 / AgentX silicon:
            #   2048 x 32k  = 760 ms (j23)
            #   2048 x 131k = 1160 ms (j24)
            #   2048 x 262k = 1560 ms (j24)
            # Small bucket (512) and long bucket (1024) scale compute sublinearly (fixed barriers/launches).
            t_ratio = chunk_t / 2048.0
            if chunk_t <= 512:
                row_factor = 0.44
            elif chunk_t <= 1024:
                row_factor = 0.68
            elif chunk_t <= 2048:
                row_factor = 1.0
            elif chunk_t <= 4096:
                row_factor = 1.72
            else:
                # 8192 chunk (plan 41): ~1.80x of 4096 = ~3.10x of 2048 (paid fixed launches once).
                row_factor = 3.10 * (chunk_t / 8192.0)

            moe_ms = 340.0 * row_factor * c.prefill_moe_scale
            kda_ms = 175.0 * row_factor * c.prefill_kda_scale
            mhc_ms = 55.0 * (0.4 + 0.6 * t_ratio) * c.prefill_mhc_scale
            coll_ms = 90.0 * (0.35 + 0.65 * row_factor) * c.prefill_coll_scale
            # DSA prefill indexer + attention grows linearly with context length above 32k:
            # at T=2048: 100 ms @ 32k, +400 ms @ 131k, +800 ms @ 262k -> total 760 / 1160 / 1560 ms.
            ctx_above_32k = max(0.0, (eff_ctx - 32768.0) / 98304.0)
            if eff_ctx <= 131072:
                dsa_ctx_extra = 400.0 * ctx_above_32k
            else:
                dsa_ctx_extra = 400.0 + 400.0 * ((eff_ctx - 131072.0) / 131072.0)
            # Smaller row buckets (512/1024) run fewer query rows through the indexer front.
            dsa_row_scale = 0.45 if chunk_t <= 512 else (0.68 if chunk_t <= 1024 else min(2.2, 0.5 + 0.5 * t_ratio))
            dsa_ms = (100.0 * dsa_row_scale + dsa_ctx_extra * dsa_row_scale) * c.prefill_dsa_scale
            other_ms = 30.0 * (0.5 + 0.5 * row_factor)  # 3 dense FFN + embed/head + MTP prefill fill
            # Slight discount when chunk_t=2048 at short <=8k ctx (8k1k i15):
            if eff_ctx <= 16384:
                dsa_ms *= 0.85
            # Sum @ T=2048, ctx=32k: 340 + 175 + 55 + 90 + 100 + 30 - 30 overlap = 760 ms!
            overlap = 30.0 * (0.5 + 0.5 * row_factor)
            other_ms = max(0.0, other_ms - overlap)
            if c.prefill_t512_step_ms and chunk_t <= 512 and eff_ctx > 32768:  # issue #125: the j7 refit (opt-in)
                rest = moe_ms + kda_ms + mhc_ms + coll_ms + other_ms
                pts = sorted((float(x), float(y) - rest) for x, y in c.prefill_t512_step_ms)
                x0, y0 = 32768.0, (100.0 * dsa_row_scale) * c.prefill_dsa_scale
                for x1, y1 in pts:
                    if eff_ctx <= x1:
                        break
                    x0, y0 = x1, y1
                dsa_ms = y0 if eff_ctx > x1 else y0 + (y1 - y0) * (eff_ctx - x0) / (x1 - x0)
        else:
            # Calibrated to official R10/R13/R14/R17/R18 8k1k campaign (`ALIGNMENT.md`):
            #   R18 4096 x 8192 = 1650.2 ms (R14 = 1690.9 ms via prefill_moe_scale = 1/0.93)
            #   R10 2048 x 2048/4096/8192/9216 = 942 / 960 / 1052 / 1085 ms
            if chunk_t <= 2048:
                row_factor = 0.61 * (chunk_t / 2048.0)
            elif chunk_t <= 4096:
                row_factor = 1.0
            else:
                row_factor = 1.805 * (chunk_t / 8192.0)  # chunk 8192 pays fixed launch cost once

            # Component split of R18 4096x8192 = 1650.2 ms:
            #   MoE 542.0 ms (R14 542/0.93 = 582.8 -> +40.8 ms = 1691.0 ms vs measured 1690.9 ms!)
            #   KDA 380.0 ms, DSA 230.0 ms (@ 8192), mHC 168.0 ms, collectives 240.0 ms, dense/other 90.2 ms
            #   Total = 542.0 + 380.0 + 230.0 + 168.0 + 240.0 + 90.2 = 1650.2 ms!
            moe_ms = 542.0 * row_factor * c.prefill_moe_scale
            kda_ms = 380.0 * row_factor * c.prefill_kda_scale
            ctx_scale = 0.60 + 0.40 * (eff_ctx / 8192.0)
            dsa_ms = 230.0 * row_factor * ctx_scale * c.prefill_dsa_scale
            mhc_ms = 168.0 * row_factor * c.prefill_mhc_scale
            coll_ms = 240.0 * (0.45 + 0.55 * row_factor) * c.prefill_coll_scale
            other_ms = 90.2 * (0.40 + 0.60 * row_factor)

        device_ms = moe_ms + kda_ms + dsa_ms + mhc_ms + coll_ms + other_ms
        kv_ms = self._kv_ops_ms(step)
        return StepCost(
            device_ms=device_ms,
            host_ms=c.host_gap_prefill_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "prefill_moe": moe_ms,
                "prefill_kda": kda_ms,
                "prefill_dsa": dsa_ms,
                "prefill_mhc": mhc_ms,
                "prefill_collectives": coll_ms,
                "prefill_other": other_ms,
                "host_gap": c.host_gap_prefill_ms,
                "host_kv_dma": kv_ms,
            },
        )

    def _price_decode_or_verify(self, step: StepSummary) -> StepCost:
        c = self.cfg
        extra = step.extra or {}
        is_verify = step.step_kind == "verify" or step.verify_blocks > 0
        is_solo = bool(extra.get("solo", False))
        draft_k = int(step.draft_tokens) if is_verify else 0
        # Row bucket per DP group (e.g. 8 / 16 for plain decode; 8 / 16 / 32 for MTP verify).
        row_bucket = int(extra.get("shape_b") or max(8, -(-step.decode_rows // max(1, c.dp))))
        ctx_bucket = int(extra.get("shape_c") or max(8192, step.max_context))

        # CP-8 arena divides the per-rank DSA key scan width by arena_cp.
        local_ctx = max(2048.0, float(ctx_bucket) / max(1, c.arena_cp))

        if is_solo:
            # uc-c1 plan 4 (`spec_solo=True`, j5 @ 262k = 34.15 ms):
            # Only block 0 (4 rows) runs attention; 4 real rows total -> ~1 active local expert per EP32 rank.
            moe_ms = NUM_MOE_LAYERS * c.decode_moe_solo_ms * c.decode_moe_scale  # 42 * 0.25 = 10.50 ms
            kda_ms = NUM_KDA_LAYERS * c.decode_kda_solo_ms * c.decode_kda_scale  # 34 * 0.17 = 5.78 ms
            # Solo DSA on CP-8 stripe: 0.38 ms/layer @ 8k local -> 0.70 ms/layer @ 32k local (262k global).
            dsa_per_layer = c.decode_dsa_solo_8k_ms + 0.32 * max(0.0, (local_ctx - 8192.0) / 24576.0)
            dsa_ms = NUM_DSA_LAYERS * dsa_per_layer * c.decode_dsa_scale  # 11 * 0.70 = 7.70 ms @ 262k
            mhc_ms = NUM_LAYERS * c.decode_mhc_b8_ms * c.decode_mhc_scale  # 45 * 0.042 = 1.89 ms
            other_ms = 3.93  # dense FFN + collectives + embed/head + region gaps
            mtp_ms = max(1, draft_k) * c.mtp_solo_draft_ms  # 3 * 1.45 = 4.35 ms
            # Sum @ 262k, k=3: 10.50 + 5.78 + 7.70 + 1.89 + 3.93 + 4.35 = 34.15 ms (exact j5 match!).
        else:
            # Static compiled row bucket determines step cost on Trainium2 (ALIGNMENT.md L118:
            # 1 vs 8 real rows in bucket 8 take identical device time, 99.8 vs 99.6 ms).
            # B=8 -> M=32 (0.588 ms), B=16 -> M=64 (0.733 ms), B=32 -> M=128 (1.080 ms).
            gathered_m = row_bucket * c.dp

            if gathered_m <= 32:
                moe_layer = c.decode_moe_m32_ms
                dsa_base = c.decode_dsa_b8_8k_ms
                kda_layer = c.decode_kda_b8_ms
                mhc_layer = c.decode_mhc_b8_ms
                other_ms = c.decode_other_b8_ms
            elif gathered_m <= 64:
                moe_layer = c.decode_moe_m64_ms
                dsa_base = c.decode_dsa_b16_8k_ms
                kda_layer = c.decode_kda_b16_ms
                mhc_layer = c.decode_mhc_b16_ms
                other_ms = c.decode_other_b16_ms
            else:
                moe_layer = c.decode_moe_m128_ms
                dsa_base = c.decode_dsa_b32_8k_ms
                kda_layer = c.decode_kda_b32_ms
                mhc_layer = c.decode_mhc_b32_ms
                other_ms = c.decode_other_b32_ms

            moe_ms = NUM_MOE_LAYERS * moe_layer * c.decode_moe_scale
            # DSA decode indexer grows gently with local context above 8k (j12: ~0.40 ms/layer per +16k local).
            ctx_extra = 0.40 * max(0.0, (local_ctx - 8192.0) / 16384.0) * (row_bucket / 16.0)
            if ctx_bucket > 8192 and c.arena_cp == 1:
                # 8k1k 8704/9216 bucket adds ~0.04 ms/layer over 8192.
                ctx_extra += 0.04 * ((ctx_bucket - 8192.0) / 1024.0)
            dsa_ms = NUM_DSA_LAYERS * (dsa_base + ctx_extra) * c.decode_dsa_scale
            # Quad-KDA chain (k=3) adds mild overhead over single-token KDA decode.
            kda_chain_mult = 1.08 if draft_k >= 3 else 1.0
            kda_ms = NUM_KDA_LAYERS * kda_layer * kda_chain_mult * c.decode_kda_scale
            mhc_ms = NUM_LAYERS * mhc_layer * c.decode_mhc_scale

            mtp_ms = 0.0
            if is_verify and draft_k > 0:
                b_mult = 0.85 if row_bucket <= 8 else (1.0 if row_bucket <= 16 else 1.45)
                ctx_mult = 1.0 + 0.15 * max(0.0, (local_ctx - 8192.0) / 24576.0)
                mtp_ms = draft_k * c.mtp_draft_pass_ms * b_mult * ctx_mult

        device_ms = moe_ms + dsa_ms + kda_ms + mhc_ms + other_ms + mtp_ms
        step_pipelined = bool(extra.get("pipelined", c.pipelined))
        host_ms = c.host_gap_decode_pipe_ms if (c.pipelined and step_pipelined) else c.host_gap_decode_sync_ms
        kv_ms = self._kv_ops_ms(step)
        return StepCost(
            device_ms=device_ms,
            host_ms=host_ms,
            kv_transfer_ms=kv_ms,
            breakdown={
                "decode_moe": moe_ms,
                "decode_dsa": dsa_ms,
                "decode_kda": kda_ms,
                "decode_mhc": mhc_ms,
                "decode_other": other_ms,
                "mtp_draft": mtp_ms,
                "host_gap": host_ms,
                "host_kv_dma": kv_ms,
            },
        )

    @staticmethod
    def _ratio_at(points: tuple, ctx: float, extrapolate: bool) -> float:
        pts = sorted((math.log2(max(1.0, float(c))), float(r)) for c, r in points)
        x = math.log2(max(1.0, float(ctx)))
        if len(pts) == 1:
            return pts[0][1]
        if x <= pts[0][0]:
            (x0, y0), (x1, y1) = pts[0], pts[1]
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if extrapolate else y0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        return y1 + (y1 - y0) * (x - x1) / (x1 - x0) if extrapolate else y1

    def _price_wide_tp(self, step: StepSummary) -> StepCost:
        """Issue 19 option A: price a tp > 8 step as the TP8 step of the same per-rank shape x the measured ratio."""
        c = self.cfg
        f = c.tp // 8
        extra = dict(step.extra or {})
        if step.step_kind == "prefill":
            if extra.get("shape_t"):
                extra["shape_t"] = max(1, int(extra["shape_t"]) // f)
            eq = replace(step, prefill_chunk=max(1, step.prefill_chunk // f), groups_total=step.groups_total * f,
                         extra=extra)
            points = c.wide_tp_prefill_ratio
            ctx = int(extra.get("shape_c") or step.max_context)
        else:
            if extra.get("shape_b"):
                extra["shape_b"] = max(1, int(extra["shape_b"]) // f)
            eq = replace(step, groups_total=step.groups_total * f, extra=extra)
            points = c.wide_tp_verify_ratio
            ctx = int(extra.get("shape_c") or step.max_context)
        tp8 = Glm5CostModel(replace(c, tp=8, dp=c.dp * f, arena_cp=max(1, c.arena_cp // f)))
        base = tp8.price_step(eq)
        ratio = self._ratio_at(points, max(ctx, 1), c.wide_tp_extrapolate) * c.wide_tp_ratio_scale
        kv_ms = self._kv_ops_ms(step) * 8.0 / c.tp
        bd = {k: v * ratio for k, v in base.breakdown.items() if k not in ("host_gap", "host_kv_dma")}
        bd["host_gap"] = base.host_ms
        bd["host_kv_dma"] = kv_ms
        return StepCost(device_ms=base.device_ms * ratio, host_ms=base.host_ms, kv_transfer_ms=kv_ms, breakdown=bd)

    def price_step(self, step: StepSummary) -> StepCost:
        if self.cfg.tp > 8:
            assert self.cfg.tp % 8 == 0, self.cfg.tp
            return self._price_wide_tp(step)
        if step.step_kind == "prefill":
            return self._price_prefill(step)
        return self._price_decode_or_verify(step)
