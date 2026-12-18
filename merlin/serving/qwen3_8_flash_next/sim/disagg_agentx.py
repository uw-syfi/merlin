"""Disaggregated P/D and varlen AgentX runner for Qwen3.8-Flash-Next (`disagg_agentx.py`).

Wires `QwenDesignConfig` + `QwenRooflineModel` into `merlin.sim.disagg.DisaggClusterRunner` and
`merlin.sim.agentx_harness.AgentXHarness` so colocated (`chunked`, `coalesced_dp`, `varlen`) and
disaggregated (`PrefillPool` + `DecodePool` + `LinkSpec`) designs run on the exact same AgentX
corpus and accounting rules.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from merlin.sim import agentx_corpus as AC
from merlin.sim.agentx_harness import AgentXHarness, percentile
from merlin.sim.disagg import DisaggClusterRunner, LinkSpec, PoolSpec, ScaledCostModel
from merlin.sim.explore import CacheCliffResult
from merlin.sim.memory import ClusterMemoryAudit, audit_cluster_memory
from merlin.sim.schema import KernelRow, KernelTable

from .roofline_model import GOLDEN_AL, KV_BYTES_12L, KV_BYTES_13L, QwenDesignConfig, QwenRooflineModel


@dataclass(frozen=True)
class QwenClusterDesign:
    """Complete cluster specification (either disaggregated P/D or colocated unified)."""

    name: str
    decode_cfg: QwenDesignConfig
    prefill_cfg: QwenDesignConfig | None = None  # None -> unified colocated deployment
    prefill_pack_mode: str = "varlen"  # "varlen" | "chunked" | "coalesced_dp"
    max_prefill_tokens_per_group: int = 2048
    coalesce_wait_ms: float = 15.0
    link_mode: str = "neuronlink"  # "neuronlink" | "host_dram"
    link_pipelined: bool = True
    prefill_indexer_resident: bool = True
    stochastic_mtp: bool = True
    # Conservation guardrails & joint stress controls
    shm_arena_gib: float = 0.0  # total POSIX shm P->D handoff arenas across the node
    rank_rss_gib: float | None = None  # override Hardware.default_rank_rss_gib
    effective_cache_factor: float = 1.0  # cluster-wide multiplier on effective cache capacity
    step_time_scale: float = 1.0  # multiplier on all step times (e.g. 1.30 for cliff stress test)
    strict_memory: bool = True

    def with_(self, **kw: Any) -> "QwenClusterDesign":
        return replace(self, **kw)

    @property
    def total_chips(self) -> int:
        p = int(self.prefill_cfg.layout.chips) if self.prefill_cfg is not None else 0
        d = int(self.decode_cfg.layout.chips)
        return p + d

    @property
    def disaggregated(self) -> bool:
        return self.prefill_cfg is not None


def audit_qwen_cluster_memory(
    design: QwenClusterDesign,
    *,
    bench_rows: KernelTable | list[KernelRow] | Path | str | None = None,
) -> ClusterMemoryAudit:
    """Compute machine-wide chip, per-core HBM, and Host-RAM/PSS conservation audit for `design`."""
    d_model = QwenRooflineModel(design.decode_cfg, bench_rows=bench_rows)
    budgets = [d_model.hbm_budget()]
    allocs = [d_model.host_ram_allocation()]
    if design.prefill_cfg is not None:
        p_model = QwenRooflineModel(design.prefill_cfg, bench_rows=bench_rows)
        budgets.insert(0, p_model.hbm_budget())
        allocs.insert(0, p_model.host_ram_allocation())
    return audit_cluster_memory(
        d_model.hw,
        hbm_budgets=budgets,
        host_allocs=allocs,
        chips_used=design.total_chips,
        shm_arena_gib=design.shm_arena_gib,
        rank_rss_gib=design.rank_rss_gib,
    )


class QwenDisaggAgentX(AgentXHarness):
    """AgentX harness driving `DisaggClusterRunner` for Qwen3.8-Flash-Next designs."""

    def __init__(
        self,
        design: QwenClusterDesign,
        rows: list[dict],
        *,
        lanes: int,
        seed: int = AC.SEED,
        window_s: float = 900.0,
        grace_s: float = 30.0,
        warmup_per_lane: int = 2,
        bench_rows: KernelTable | list[KernelRow] | Path | str | None = None,
    ) -> None:
        self.design = design
        d_cfg = design.decode_cfg
        self.decode_model = QwenRooflineModel(d_cfg, bench_rows=bench_rows)
        self.decode_mem = self.decode_model.memory_plan()
        d_budget = self.decode_model.hbm_budget()
        d_host = self.decode_model.host_ram_allocation()

        d_spec = PoolSpec(
            role="decode" if design.disaggregated else "unified",
            chips_per_replica=int(d_cfg.layout.world // 4),
            replicas=d_cfg.layout.replicas,
            dp=d_cfg.layout.dp,
            max_num_seqs_per_group=d_cfg.max_num_seqs_per_group,
            kv_tokens_per_group=self.decode_mem["kv_tokens_per_group"],
            pack_mode=design.prefill_pack_mode,
            max_prefill_tokens_per_group=design.max_prefill_tokens_per_group,
            coalesce_wait_ms=design.coalesce_wait_ms,
            mtp_k=d_cfg.mtp_k,
            al=GOLDEN_AL[d_cfg.mtp_k],
            stochastic_mtp=design.stochastic_mtp,
            host_kv_gib_per_rank=d_cfg.host_kv_gib_per_rank,
            host_kv_tokens_per_group=self.decode_mem["host_kv_tokens_per_group"],
            staging_gib_per_rank=d_cfg.staging_gib_per_rank,
            effective_cache_factor=d_cfg.effective_cache_factor * design.effective_cache_factor,
            hbm_budget=d_budget,
        )

        p_spec = None
        p_model = None
        self.prefill_mem: dict[str, Any] | None = None
        hbm_budgets = [d_budget]
        host_allocs = [d_host]
        if design.disaggregated:
            assert design.prefill_cfg is not None
            p_cfg = design.prefill_cfg
            p_model = QwenRooflineModel(p_cfg, bench_rows=bench_rows)
            self.prefill_mem = p_model.memory_plan()
            p_budget = p_model.hbm_budget()
            p_host = p_model.host_ram_allocation()
            hbm_budgets.insert(0, p_budget)
            host_allocs.insert(0, p_host)
            p_spec = PoolSpec(
                role="prefill",
                chips_per_replica=int(p_cfg.layout.world // 4),
                replicas=p_cfg.layout.replicas,
                dp=p_cfg.layout.dp,
                max_num_seqs_per_group=p_cfg.max_num_seqs_per_group,
                kv_tokens_per_group=self.prefill_mem["kv_tokens_per_group"],
                pack_mode=design.prefill_pack_mode,
                max_prefill_tokens_per_group=design.max_prefill_tokens_per_group,
                mtp_k=p_cfg.mtp_k,
                al=1.0,
                host_kv_gib_per_rank=p_cfg.host_kv_gib_per_rank,
                host_kv_tokens_per_group=self.prefill_mem["host_kv_tokens_per_group"],
                staging_gib_per_rank=p_cfg.staging_gib_per_rank,
                effective_cache_factor=p_cfg.effective_cache_factor * design.effective_cache_factor,
                hbm_budget=p_budget,
            )

        self.memory_audit = audit_cluster_memory(
            self.decode_model.hw,
            hbm_budgets=hbm_budgets,
            host_allocs=host_allocs,
            chips_used=design.total_chips,
            shm_arena_gib=design.shm_arena_gib,
            rank_rss_gib=design.rank_rss_gib,
        )

        kv_b = KV_BYTES_13L if d_cfg.mtp_k > 0 else KV_BYTES_12L
        link = LinkSpec(
            mode=design.link_mode,
            pipelined=design.link_pipelined,
            kv_bytes_per_token=kv_b,
            state_bytes_per_req=117e6,
            prefill_indexer_resident=design.prefill_indexer_resident,
            sparse_fetch_bytes_per_turn=100e6,
        )
        d_cost = ScaledCostModel(self.decode_model, design.step_time_scale) if design.step_time_scale != 1.0 else self.decode_model
        p_cost = (
            ScaledCostModel(p_model, design.step_time_scale)
            if (p_model is not None and design.step_time_scale != 1.0)
            else p_model
        )
        runner = DisaggClusterRunner(
            hw=self.decode_model.hw,
            decode_spec=d_spec,
            decode_cost=d_cost,
            prefill_spec=p_spec,
            prefill_cost=p_cost,
            link=link,
            seed=seed,
            memory_audit=self.memory_audit,
            shm_arena_gib=design.shm_arena_gib,
            rank_rss_gib=design.rank_rss_gib,
            strict_memory=design.strict_memory,
        )
        super().__init__(
            runner,
            rows,
            lanes=lanes,
            seed=seed,
            window_s=window_s,
            grace_s=grace_s,
            warmup_per_lane=warmup_per_lane,
        )

    def route(self, tree, tr, n):
        return None  # DisaggClusterRunner handles sticky/prefix decode routing + least-loaded prefill

    def submit_kwargs(self, tree, sid):
        return {"affinity": (tree.tid, sid)}

    def mark(self) -> dict[str, Any]:
        r = self.runner
        return {
            "breakdown_ms": dict(r.breakdown_ms),
            "steps": dict(r.steps),
            "pool_busy_s": dict(r.pool_busy_s),
        }

    def result(self) -> dict[str, Any]:
        r: DisaggClusterRunner = self.runner
        t0 = self.t0 if self.t0 is not None else 0.0
        end_cap = t0 + self.window_s + self.grace_s
        ins = outs = cached = n = 0
        ttft: list[float] = []
        tpot: list[float] = []
        last = t0
        for rid, m in self.meta.items():
            if m["warm"] or m["primer"]:
                continue
            rec = r.request_record(rid)
            if rec["last_token_s"] is None or rec["last_token_s"] > end_cap or rec["n_out"] < rec["out"]:
                continue
            n += 1
            ins += rec["prompt"]
            outs += rec["out"]
            cached += rec["cached_tokens"]
            last = max(last, rec["last_token_s"])
            ttft.append((rec["first_token_s"] or rec["last_token_s"]) - m["sent"])
            if rec["out"] > 1 and rec["first_token_s"] is not None:
                dt = max(1e-6, rec["last_token_s"] - rec["first_token_s"])
                tpot.append(dt / (rec["out"] - 1))

        dur = max(1e-9, last - t0)
        chips = self.design.total_chips
        tpot50, tpot90 = percentile(tpot, 50.0), percentile(tpot, 90.0)
        tot_tok_s_chip = (ins + outs) / dur / chips
        out_tok_s_chip = outs / dur / chips

        at = self.at_w or {"breakdown_ms": {}, "steps": {}, "pool_busy_s": {}}
        br = {k: v - at["breakdown_ms"].get(k, 0.0) for k, v in r.breakdown_ms.items()}
        pool_busy = {k: v - at["pool_busy_s"].get(k, 0.0) for k, v in r.pool_busy_s.items()}
        pre_util = (
            pool_busy.get("prefill", 0.0) / max(1e-9, dur * len(r.prefill_replicas))
            if r.prefill_replicas
            else 0.0
        )
        dec_util = (
            pool_busy.get("decode", 0.0) / max(1e-9, dur * len(r.decode_replicas))
            if r.decode_replicas
            else pool_busy.get("unified", 0.0) / max(1e-9, dur * len(r.unified_replicas))
        )

        return {
            "name": self.design.name,
            "disaggregated": self.design.disaggregated,
            "pack_mode": self.design.prefill_pack_mode,
            "lanes": self.lanes,
            "chips": chips,
            "requests": n,
            "duration_s": round(dur, 2),
            "total_tok_s_per_chip": tot_tok_s_chip,
            "output_tok_s_per_chip": out_tok_s_chip,
            "mtok_per_usd": self.decode_model.hw.tok_per_usd_m(tot_tok_s_chip),
            "intvty_p50": 1.0 / tpot50 if tpot50 > 0 else 0.0,
            "intvty_p90": 1.0 / tpot90 if tpot90 > 0 else 0.0,
            "ttft_p50_s": percentile(ttft, 50.0),
            "ttft_p90_s": percentile(ttft, 90.0),
            "cache_hit": cached / ins if ins else 0.0,
            "prefill_pool_util": min(1.0, pre_util),
            "decode_pool_util": min(1.0, dec_util),
            "p2d": r.p2d_stats(),
            "cache": r.cache_stats(),
            "memory_decode": self.decode_mem,
            "memory_prefill": self.prefill_mem,
            "memory_audit": self.memory_audit.to_dict(),
            "steps": {k: v - at["steps"].get(k, 0) for k, v in r.steps.items()},
            "breakdown_ms": {k: round(v, 2) for k, v in sorted(br.items()) if v > 0},
        }


def run_disagg_agentx(
    design: QwenClusterDesign,
    *,
    lanes: int,
    rows: list[dict] | None = None,
    corpus: Path | str | None = None,
    window_s: float = 900.0,
    grace_s: float = 30.0,
    warmup_per_lane: int = 2,
    seed: int = AC.SEED,
    bench_rows: KernelTable | list[KernelRow] | Path | str | None = None,
) -> dict[str, Any]:
    """Run one AgentX trace simulation for a Qwen colocated or disaggregated cluster design."""
    if rows is None:
        rows = AC.load_corpus(corpus, spec=AC.CORPUS_256K if corpus is not None else None)
    h = QwenDisaggAgentX(
        design,
        rows,
        lanes=lanes,
        seed=seed,
        window_s=window_s,
        grace_s=grace_s,
        warmup_per_lane=warmup_per_lane,
        bench_rows=bench_rows,
    )
    return h.run()


def run_cache_cliff_stress(
    design: QwenClusterDesign,
    *,
    lanes: int,
    rows: list[dict] | None = None,
    corpus: Path | str | None = None,
    cache_scale: float = 0.5,
    step_scale: float = 1.3,
    window_s: float = 900.0,
    grace_s: float = 30.0,
    warmup_per_lane: int = 2,
    seed: int = AC.SEED,
    bench_rows: KernelTable | list[KernelRow] | Path | str | None = None,
    base_result: dict[str, Any] | None = None,
) -> CacheCliffResult:
    """Joint `(cache_scale, step_scale)` stress test detecting prefix-cache thrashing cliffs."""
    if rows is None:
        rows = AC.load_corpus(corpus, spec=AC.CORPUS_256K if corpus is not None else None)
    base = base_result or run_disagg_agentx(
        design,
        lanes=lanes,
        rows=rows,
        window_s=window_s,
        grace_s=grace_s,
        warmup_per_lane=warmup_per_lane,
        seed=seed,
        bench_rows=bench_rows,
    )
    stressed_design = design.with_(
        effective_cache_factor=design.effective_cache_factor * cache_scale,
        step_time_scale=design.step_time_scale * step_scale,
    )
    stressed = run_disagg_agentx(
        stressed_design,
        lanes=lanes,
        rows=rows,
        window_s=window_s,
        grace_s=grace_s,
        warmup_per_lane=warmup_per_lane,
        seed=seed,
        bench_rows=bench_rows,
    )
    return CacheCliffResult(
        name=design.name,
        cache_scale=cache_scale,
        step_scale=step_scale,
        base_tok_s_per_chip=base["total_tok_s_per_chip"],
        cliff_tok_s_per_chip=stressed["total_tok_s_per_chip"],
        base_cache_hit=base["cache_hit"],
        cliff_cache_hit=stressed["cache_hit"],
        base_ttft_p50_s=base["ttft_p50_s"],
        cliff_ttft_p50_s=stressed["ttft_p50_s"],
    )
