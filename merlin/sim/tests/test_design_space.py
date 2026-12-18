"""Pure-Python CPU tests for `merlin.sim` design-space extensions (roofline, disagg, explore, KernelTable).

Compatible with both `pytest` and stdlib `unittest`.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from merlin.sim import (
    ALL_SIM_KINDS,
    HYBRID_KERNEL_KINDS,
    SERVINGSTUDIO_KINDS,
    CacheCliffResult,
    CoreHbmBudget,
    DesignPoint,
    DisaggClusterRunner,
    EngineOp,
    HostRamPoolAllocation,
    KernelRow,
    KernelTable,
    LinkSpec,
    PoolSpec,
    ScaledCostModel,
    StepCost,
    StepSummary,
    audit_cluster_memory,
    build_servingstudio_import_cmd,
    check_cluster_memory,
    diff_served_capacities,
    filter_servingstudio_rows,
    format_pareto_table,
    load_hardware,
    pareto_frontier,
    price_op,
    read_jsonl,
    reference_gpu_targets,
    trips_expected,
    write_explore_report,
    write_jsonl,
)
from merlin.sim.agentx_harness import AgentXHarness
from merlin.sim.cli import main as sim_cli_main


class _LinearCost:
    def __init__(self, name: str, pre_ms: float = 40.0, dec_ms: float = 15.0) -> None:
        self.name = name
        self.pre_ms = pre_ms
        self.dec_ms = dec_ms

    def price_step(self, step: StepSummary) -> StepCost:
        br = {}
        dev = 0.0
        if step.prefill_tokens > 0:
            br["prefill.body"] = self.pre_ms
            dev += self.pre_ms
        if step.decode_rows > 0:
            br["decode.body"] = self.dec_ms
            dev += self.dec_ms
        return StepCost(device_ms=dev, host_ms=0.5, breakdown=br)


class _ToyDisaggHarness(AgentXHarness):
    def route(self, tree, tr, n):
        return None

    def submit_kwargs(self, tree, sid):
        return {"affinity": (tree.tid, sid)}

    def result(self):
        r: DisaggClusterRunner = self.runner
        done = [
            r.request_record(rid)
            for rid, m in self.meta.items()
            if not m["warm"] and not m["primer"] and r.request_record(rid)["last_token_s"] is not None
        ]
        return {"completed": len(done), "p2d": r.p2d_stats(), "cache": r.cache_stats(), "steps": dict(r.steps)}


def _mini_trace_rows() -> list[dict]:
    rows = []
    for i in range(4):
        base = 1000 * (i + 1)
        blocks = list(range(base, base + 12))
        reqs, t = [], 0.0
        for k in range(18):
            reqs.append({"type": "normal", "t": t, "in": 64 * len(blocks), "out": 16, "hash_ids": list(blocks), "api_time": 1.0, "model": "m"})
            blocks = blocks + [base + 200 + k * 2, base + 201 + k * 2]
            t += 2.0
        rows.append({"id": f"t{i}", "block_size": 64, "requests": reqs})
    return rows


class TestSimDesignSpace(unittest.TestCase):
    def test_hybrid_kinds_and_kernel_table(self):
        self.assertTrue(SERVINGSTUDIO_KINDS.isdisjoint(HYBRID_KERNEL_KINDS))
        self.assertEqual(ALL_SIM_KINDS, SERVINGSTUDIO_KINDS | HYBRID_KERNEL_KINDS)

        r_real = KernelRow(kind="gdn_prefill", args={"num_tokens": 2048, "tp": 4}, device_ms=1.25, skew="real")
        r_uni = KernelRow(kind="gdn_prefill", args={"num_tokens": 2048, "tp": 4}, device_ms=0.90, skew="uniform")
        r_moe = KernelRow(kind="moe_partial", args={"num_tokens": 8192, "ep": 16}, device_ms=0.55, skew="real")

        tbl = KernelTable([r_uni, r_real, r_moe], prefer_skew="real")
        self.assertEqual(len(tbl), 2)
        hit = tbl.lookup("gdn_prefill", num_tokens=2048, tp=4)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.device_ms, 1.25)

        near = tbl.lookup_nearest("moe_partial", "num_tokens", 7800, ep=16)
        self.assertIsNotNone(near)
        self.assertAlmostEqual(near.device_ms, 0.55)

        # Classic filter drops hybrid kinds; --include-hybrid keeps them
        self.assertEqual(len(filter_servingstudio_rows([r_real, r_moe])), 1)
        self.assertEqual(len(filter_servingstudio_rows([r_real, r_moe], allowed_kinds=ALL_SIM_KINDS)), 2)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.jsonl"
            dst = Path(td) / "out.jsonl"
            write_jsonl(src, [r_real, r_moe])
            self.assertEqual(sim_cli_main(["export-sssim", "--include-hybrid", str(src), str(dst)]), 0)
            self.assertEqual(len(read_jsonl(dst)), 2)

    def test_servingstudio_import_models(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for model, script in (("ergo", "ergo_rows.py"), ("glm5", "glm5_rows.py"), ("qwen", "qwen_rows.py")):
                cmd = build_servingstudio_import_cmd(p / "ss", [p / "r.jsonl"], p / "p.db", model=model, dry_run=True)
                self.assertTrue(any(script in part for part in cmd))
                self.assertEqual(
                    sim_cli_main(
                        ["servingstudio-import", "--sim-repo", str(p / "ss"), "--model", model, "--bench", str(p / "r.jsonl"), "--db", str(p / "p.db"), "--dry-run"]
                    ),
                    0,
                )

    def test_hardware_ep_dedup_and_p2d_link(self):
        hw = load_hardware("trn2_48xl")
        # Token-deduplicated EP all-to-all sends strictly less payload than raw top-10 across 4-8 chips
        raw_ms = hw.ep_all_to_all_ms(16, 512, 5120, 10, dedup=False)
        dedup_ms = hw.ep_all_to_all_ms(16, 512, 5120, 10, dedup=True)
        self.assertLess(dedup_ms, raw_ms * 0.55)

        # Pipelined NeuronLink P->D transfer hides latency behind prefill
        sync_ms = hw.p2d_transfer_ms(305e6, chips_sender=4, link="neuronlink", pipelined=False, prefill_ms=100.0)
        pipe_ms = hw.p2d_transfer_ms(305e6, chips_sender=4, link="neuronlink", pipelined=True, prefill_ms=100.0)
        host_ms = hw.p2d_transfer_ms(305e6, chips_sender=4, link="host_dram", pipelined=False, prefill_ms=100.0)
        self.assertLess(pipe_ms, sync_ms)
        self.assertLess(sync_ms, host_ms)

    def test_multi_engine_roofline_and_trips_expected(self):
        hw = load_hardware("trn2_48xl")
        # VectorE-bound op -> offloading to GpSimd drops latency and shifts bottleneck
        ve_op = EngineOp(name="topk_ve", hbm_bytes=5e6, vectore_ops=2e9, eff_ve=0.4)
        gp_op = EngineOp(name="topk_gp", hbm_bytes=5e6, vectore_ops=0.2e9, gpsimd_ops=0.6e9, eff_ve=0.4, eff_gp=0.6)
        r_ve = price_op(ve_op, hw)
        r_gp = price_op(gp_op, hw)
        self.assertEqual(r_ve.bottleneck, "vectore")
        self.assertLess(r_gp.ms, r_ve.ms)

        # SBUF spill detection
        big_sbuf = EngineOp(name="spill", hbm_bytes=100e6, sbuf_bytes=32 * (1 << 20))
        r_spill = price_op(big_sbuf, hw)
        self.assertTrue(r_spill.sbuf_spill)

        # KernelTable override beats roofline
        tbl = KernelTable([KernelRow(kind="gdn_prefill", args={"tp": 4}, device_ms=0.77, provenance="silicon")])
        ov = EngineOp(name="gdn", hbm_bytes=1e9, kernel_kind="gdn_prefill", kernel_args=(("tp", 4),))
        r_ov = price_op(ov, hw, table=tbl, count=36)
        self.assertEqual(r_ov.bottleneck, "measured")
        self.assertAlmostEqual(r_ov.ms, 36 * 0.77)

        # Exact trips_expected matches j147/trips.json['uniform'] closely & saturates at EP16/EP32/EP64 ceilings
        self.assertAlmostEqual(trips_expected(16, ep=8), 288.8, delta=3.0)
        self.assertAlmostEqual(trips_expected(32, ep=8), 445.9, delta=4.0)
        self.assertLessEqual(trips_expected(256, ep=16), 384.01)
        self.assertLessEqual(trips_expected(256, ep=32), 192.01)
        self.assertLessEqual(trips_expected(256, ep=64), 96.01)
        self.assertGreater(trips_expected(64, ep=8), trips_expected(64, ep=16))
        self.assertGreater(trips_expected(64, ep=16), trips_expected(64, ep=32))

    def test_disagg_cluster_runner_with_agentx_harness(self):
        hw = load_hardware("trn2_48xl")
        p_spec = PoolSpec(role="prefill", chips_per_replica=4, replicas=1, dp=4, pack_mode="varlen", max_prefill_tokens_per_group=512)
        d_spec = PoolSpec(role="decode", chips_per_replica=8, replicas=1, dp=8, kv_tokens_per_group=500_000, mtp_k=2, al=2.06)
        runner = DisaggClusterRunner(
            hw=hw,
            prefill_spec=p_spec,
            prefill_cost=_LinearCost("p"),
            decode_spec=d_spec,
            decode_cost=_LinearCost("d"),
            link=LinkSpec(mode="neuronlink", pipelined=True, prefill_indexer_resident=True),
        )
        res = _ToyDisaggHarness(runner, _mini_trace_rows(), lanes=4, window_s=40.0, grace_s=10.0, warmup_per_lane=1).run()
        self.assertGreater(res["completed"], 5)
        self.assertTrue(res["p2d"]["disaggregated"])
        self.assertGreater(res["p2d"]["transfers"], 0)
        self.assertGreater(res["steps"]["prefill"], 0)
        self.assertGreater(res["steps"]["decode"], 0)
        self.assertGreater(res["cache"]["hits"], 0)

    def test_pareto_frontier_and_report(self):
        hw = load_hardware("trn2_48xl")
        pts = [
            DesignPoint("oom", False, "chunked", 2, 32, 2, "target", False, 0, 0, 0, 0, 0, 0),
            DesignPoint("dominated", False, "chunked", 2, 16, 0, "j147", True, 5000, 31.0, 10.0, 5.0, 30.0, 0.85),
            DesignPoint("fast_lat", True, "varlen", 12, 32, 2, "target", True, 20000, 124.0, 55.0, 48.0, 2.0, 0.92),
            DesignPoint("high_tput", True, "varlen", 12, 96, 2, "target", True, 38000, 236.0, 42.0, 35.0, 4.0, 0.92),
        ]
        front = pareto_frontier(pts)
        self.assertEqual([p.name for p in front], ["high_tput", "fast_lat"])
        refs = reference_gpu_targets(hw)
        self.assertIn("h200_fp8:c24", refs)
        self.assertAlmostEqual(refs["h200_fp8:c24"]["trn_parity_tok_s_per_chip"], 54459.6 * 0.58 / 1.22, delta=5.0)
        tbl = format_pareto_table(pts, hw)
        self.assertIn("high_tput", tbl)
        self.assertIn("OOM / HBM INFEASIBLE", tbl)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            write_explore_report(out, pts, hw)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(data["pareto_frontier"]), 2)

    def test_memory_conservation_guardrails_and_served_diff(self):
        hw = load_hardware("trn2_48xl")

        # 1. Catch Plan-42-style impossible per-pool host RAM (2 pools x 16 ranks x 62.5 GiB = 2,000 GiB > 1,400 GiB cap)
        bad_allocs = [
            HostRamPoolAllocation(role="prefill", replicas=2, ranks_per_replica=16, host_kv_gib_per_rank=62.5),
            HostRamPoolAllocation(role="decode", replicas=1, ranks_per_replica=32, host_kv_gib_per_rank=0.0),
        ]
        audit_bad = audit_cluster_memory(hw, host_allocs=bad_allocs, shm_arena_gib=192.0)
        self.assertFalse(audit_bad.fits_host_ram)
        self.assertFalse(audit_bad.fits)
        with self.assertRaises(ValueError):
            check_cluster_memory(hw, host_allocs=bad_allocs, shm_arena_gib=192.0)

        # 2. DisaggClusterRunner enforces host-RAM and chip conservation by default
        p_over = PoolSpec(
            role="prefill", chips_per_replica=4, replicas=2, dp=4, host_kv_gib_per_rank=45.0
        )
        d_ok = PoolSpec(role="decode", chips_per_replica=8, replicas=1, dp=8, kv_tokens_per_group=500_000)
        with self.assertRaises(ValueError):
            DisaggClusterRunner(
                hw=hw,
                prefill_spec=p_over,
                prefill_cost=_LinearCost("p"),
                decode_spec=d_ok,
                decode_cost=_LinearCost("d"),
                shm_arena_gib=192.0,
            )

        # 3. Valid 16-chip P/D allocation fits inside 1,400 GiB PSS cap (26 GiB/rank x 32 + 64 GiB arena + 64x6.5 RSS = 1,316 GiB)
        ok_allocs = [
            HostRamPoolAllocation(
                role="prefill",
                replicas=2,
                ranks_per_replica=16,
                host_kv_gib_per_rank=26.0,
                kv_bytes_per_token_per_rank=29_120.0 / 4.0,
                snapshot_bytes_per_session_per_rank=30e6,
                snapshots_per_session=3.0,
                effective_cache_factor=0.75,
            ),
            HostRamPoolAllocation(role="decode", replicas=1, ranks_per_replica=32, host_kv_gib_per_rank=0.0),
        ]
        audit_ok = check_cluster_memory(hw, host_allocs=ok_allocs, shm_arena_gib=64.0)
        self.assertTrue(audit_ok.fits)
        self.assertGreater(audit_ok.host_headroom_gib, 0.0)
        # Snapshot + derating strictly reduces effective tokens vs naive bytes / kv_bytes
        naive_tok = int(26.0 * (1 << 30) / (29_120.0 / 4.0))
        self.assertLess(ok_allocs[0].effective_tokens_per_rank(), naive_tok * 0.70)

        # 4. Per-core HBM overflow raises ValueError
        hbm_bad = CoreHbmBudget(
            role="decode",
            chips_per_replica=8,
            replicas=1,
            dp=8,
            usable_hbm_gib=22.35,
            weights_gib=10.0,
            state_slots_gib=3.0,
            runtime_workspace_gib=4.0,
            kv_pool_gib=8.0,
            kv_bytes_per_token_per_core=7280.0,
            kv_tokens_per_group=1_180_000,
        )
        self.assertFalse(hbm_bad.fits)
        with self.assertRaises(ValueError):
            check_cluster_memory(hw, hbm_budgets=[hbm_bad])

        # 5. diff_served_capacities catches >10% drift
        mismatches = diff_served_capacities(
            {"prefill_host_gib": 1000.0, "decode_kv_tok": 2_110_000.0, "max_seqs": 8.0},
            {"prefill_host_gib": 256.0, "decode_kv_tok": 1_180_000.0, "max_seqs": 8.0},
        )
        self.assertEqual(len(mismatches), 2)

        # 6. Pareto frontier excludes host-RAM-infeasible points and renders cliff column
        pts = [
            DesignPoint("host_oom", True, "varlen", 16, 144, 2, "target", True, 20000, 124.0, 30.0, 20.0, 5.0, 0.90, fits_host_ram=False),
            DesignPoint("ok_pt", True, "varlen", 16, 144, 2, "target", True, 12000, 74.5, 25.0, 18.0, 8.0, 0.85, fits_host_ram=True, cliff_retention=0.72),
        ]
        self.assertEqual([p.name for p in pareto_frontier(pts)], ["ok_pt"])
        tbl = format_pareto_table(pts, hw)
        self.assertIn("OOM / HOST RAM INFEASIBLE", tbl)
        self.assertIn("Cliff", tbl)

        # 7. ScaledCostModel scales both device and host ms cleanly
        base_c = _LinearCost("c", pre_ms=10.0, dec_ms=20.0)
        sc = ScaledCostModel(base_c, 1.3)
        c1 = sc.price_step(StepSummary(step_kind="decode", groups_total=1, groups_busy=1, decode_rows=4))
        self.assertAlmostEqual(c1.device_ms, 26.0)
        self.assertAlmostEqual(c1.host_ms, 0.65)
        cliff = CacheCliffResult("x", 0.5, 1.3, 10000.0, 5000.0, 0.88, 0.60, 10.0, 80.0)
        self.assertTrue(cliff.is_cliff)
        self.assertAlmostEqual(cliff.retention_ratio, 0.5)


if __name__ == "__main__":
    unittest.main()
