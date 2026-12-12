"""Disaggregated P/D and varlen AgentX runner for Qwen3.8-Flash-Next (`disagg_agentx.py`).

Wires `QwenDesignConfig` + `QwenRooflineModel` into `merlin.sim.disagg.DisaggClusterRunner` and
`merlin.sim.agentx_harness.AgentXHarness` so colocated (`chunked`, `coalesced_dp`, `varlen`) and
disaggregated (`PrefillPool` + `DecodePool` + `LinkSpec`) designs run on the exact same AgentX
corpus and accounting rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from merlin.sim import agentx_corpus as AC
from merlin.sim.agentx_harness import AgentXHarness, percentile
from merlin.sim.disagg import DisaggClusterRunner, LinkSpec, PoolSpec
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

    @property
    def total_chips(self) -> int:
        p = int(self.prefill_cfg.layout.chips) if self.prefill_cfg is not None else 0
        d = int(self.decode_cfg.layout.chips)
        return p + d

    @property
    def disaggregated(self) -> bool:
        return self.prefill_cfg is not None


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
        )

        p_spec = None
        p_model = None
        self.prefill_mem: dict[str, Any] | None = None
        if design.disaggregated:
            assert design.prefill_cfg is not None
            p_cfg = design.prefill_cfg
            p_model = QwenRooflineModel(p_cfg, bench_rows=bench_rows)
            self.prefill_mem = p_model.memory_plan()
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
        runner = DisaggClusterRunner(
            hw=self.decode_model.hw,
            decode_spec=d_spec,
            decode_cost=self.decode_model,
            prefill_spec=p_spec,
            prefill_cost=p_model,
            link=link,
            seed=seed,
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
