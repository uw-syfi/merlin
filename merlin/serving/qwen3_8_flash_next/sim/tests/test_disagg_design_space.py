"""Pure-Python CPU tests for Qwen3.8-Flash-Next disaggregated P/D, roofline, kernel_bench, and Pareto explorer.

Compatible with both `pytest` and stdlib `unittest`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.sim import model as M
from merlin.serving.qwen3_8_flash_next.sim.disagg_agentx import (
    QwenClusterDesign,
    audit_qwen_cluster_memory,
    run_cache_cliff_stress,
    run_disagg_agentx,
)
from merlin.serving.qwen3_8_flash_next.sim.explore_qwen import (
    default_candidates,
    evaluate_grid,
    synthetic_agentx_rows,
)
from merlin.serving.qwen3_8_flash_next.sim.kernel_bench import generate_rows
from merlin.serving.qwen3_8_flash_next.sim.roofline_model import QwenDesignConfig, QwenRooflineModel
from merlin.sim import ALL_SIM_KINDS, KernelRow, StepSummary, pareto_frontier, read_jsonl, write_jsonl


class TestQwenDisaggDesignSpace(unittest.TestCase):
    def test_tp4_memory_plan_and_indexer_only_prefill(self):
        # 8c TP4xDP8xEP32 decode with MTP k=2 fits comfortably with ~15 GiB/core free HBM (>15M tok replica)
        dec_cfg = QwenDesignConfig(
            layout=M.Layout(tp=4, dp=8, ep=32, replicas=1), role="decode", mtp_k=2, hc_sharded=True
        )
        d_mem = QwenRooflineModel(dec_cfg).memory_plan()
        self.assertTrue(d_mem["fits"])
        self.assertGreater(d_mem["kv_tokens_replica"], 15_000_000)

        # 4c TP4xDP4xEP16 prefill with indexer-only KV holds >50M tokens of compressed indexer keys!
        pre_full = QwenDesignConfig(
            layout=M.Layout(tp=4, dp=4, ep=16, replicas=1), role="prefill", mtp_k=2, prefill_indexer_only=False
        )
        pre_idx = pre_full.with_(prefill_indexer_only=True)
        m_full = QwenRooflineModel(pre_full).memory_plan()
        m_idx = QwenRooflineModel(pre_idx).memory_plan()
        self.assertTrue(m_idx["fits"] and m_idx["indexer_only"])
        self.assertGreater(m_idx["kv_tokens_replica"], 5 * m_full["kv_tokens_replica"])
        self.assertGreater(m_idx["kv_tokens_replica"], 50_000_000)

    def test_multi_engine_bottleneck_shift_and_bench_override(self):
        # Disabling WY GDN & GpSimd QSA makes them slower and VectorE-bound
        base_cfg = QwenDesignConfig(
            layout=M.Layout(tp=4, dp=4, ep=16, replicas=1),
            eff_tier="target",
            gdn_wy_prefill=False,
            qsa_gpsimd_topk=False,
            fp8_act_moe=False,
            hc_sharded=False,
        )
        opt_cfg = base_cfg.with_(gdn_wy_prefill=True, qsa_gpsimd_topk=True, fp8_act_moe=True, hc_sharded=True)
        m_base = QwenRooflineModel(base_cfg)
        m_opt = QwenRooflineModel(opt_cfg)

        step = StepSummary(step_kind="prefill", groups_total=4, groups_busy=4, prefill_tokens=8192, prefill_chunk=2048, mean_context=100_000)
        c_base = m_base.price_step(step)
        c_opt = m_opt.price_step(step)
        self.assertLess(c_opt.total_ms, c_base.total_ms * 0.65)

        diag_base = {op["name"]: op["bottleneck"] for op in m_base.diagnose(T_grp=2048)["prefill_ops"]}
        diag_opt = {op["name"]: op["bottleneck"] for op in m_opt.diagnose(T_grp=2048)["prefill_ops"]}
        self.assertEqual(diag_base["prefill.gdn"], "vectore")
        self.assertEqual(diag_opt["prefill.gdn"], "pe")

        # L1 KernelRow override plugs straight into price_step
        custom_row = KernelRow(
            kind="moe_partial",
            args={"phase": "prefill", "num_tokens": 8192, "ep": 16, "fp8_act": True},
            device_ms=10.0,
            provenance="test_override",
        )
        m_ov = m_opt.with_bench_rows([custom_row])
        c_ov = m_ov.price_step(step)
        self.assertAlmostEqual(c_ov.breakdown["prefill.moe"], 10.0)

    def test_kernel_bench_jsonl_export_roundtrip(self):
        rows = generate_rows(tp=4, dp=8, ep=32, eff_tier="target", mtp_k=2)
        self.assertGreaterEqual(len(rows), 9)
        self.assertTrue(all(r.kind in ALL_SIM_KINDS for r in rows))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "qwen_l1.jsonl"
            write_jsonl(p, rows)
            loaded = read_jsonl(p)
            self.assertEqual(len(loaded), len(rows))

    def test_disagg_beats_colocated_on_interactivity_and_throughput(self):
        rows = synthetic_agentx_rows(n=100, seed=11)
        coloc = QwenClusterDesign(
            name="coloc_2c",
            decode_cfg=QwenDesignConfig(
                layout=M.Layout(8, 1, 8, 1), role="unified", eff_tier="j147", mtp_k=0,
                fp8_act_moe=False, gdn_wy_prefill=False, qsa_gpsimd_topk=False, qsa_union_back=False,
                hc_sharded=False, lookahead=False, max_num_seqs_per_group=16,
            ),
            prefill_pack_mode="chunked",
            max_prefill_tokens_per_group=1024,
        )
        disagg = QwenClusterDesign(
            name="disagg_p4_d8",
            prefill_cfg=QwenDesignConfig(
                layout=M.Layout(4, 4, 16, 1), role="prefill", eff_tier="target", mtp_k=2,
                prefill_indexer_only=True,
            ),
            decode_cfg=QwenDesignConfig(
                layout=M.Layout(4, 8, 32, 1), role="decode", eff_tier="target", mtp_k=2,
                max_num_seqs_per_group=16,
            ),
            prefill_pack_mode="varlen",
            max_prefill_tokens_per_group=2048,
        )
        # Compare at equal load per chip (8 lanes/chip: 16 on 2c vs 96 on 12c)
        r_coloc = run_disagg_agentx(coloc, lanes=16, rows=rows, window_s=120.0, grace_s=30.0, warmup_per_lane=1)
        r_disagg = run_disagg_agentx(disagg, lanes=96, rows=rows, window_s=120.0, grace_s=30.0, warmup_per_lane=1)
        self.assertGreater(r_disagg["total_tok_s_per_chip"], r_coloc["total_tok_s_per_chip"] * 1.5)
        self.assertGreater(r_disagg["intvty_p50"], r_coloc["intvty_p50"] * 2.0)
        self.assertGreater(r_disagg["intvty_p90"], r_coloc["intvty_p90"] * 2.5)
        self.assertTrue(r_disagg["disaggregated"])

    def test_explore_qwen_grid_produces_nonempty_pareto(self):
        rows = synthetic_agentx_rows(n=16, seed=7)
        cands = [(d, [lanes[0]]) for d, lanes in default_candidates("target")[:4]]
        pts = evaluate_grid(cands, rows, window_s=90.0, grace_s=20.0, warmup_per_lane=1)
        self.assertEqual(len(pts), 4)
        self.assertTrue(all(p.fits_hbm for p in pts))
        front = pareto_frontier(pts)
        self.assertGreaterEqual(len(front), 1)

    def test_qwen_memory_conservation_override_and_cache_cliff(self):
        # 1. Measured non-KV HBM + kv_tokens_override pins served capacities accurately
        served_dec = QwenDesignConfig(
            layout=M.Layout(tp=4, dp=8, ep=32, replicas=1),
            role="decode",
            mtp_k=2,
            use_physical_hbm=False,
            measured_non_kv_hbm_gib=3.5,
            kv_tokens_override=1_179_648,
            effective_cache_factor=0.80,
        )
        m_dec = QwenRooflineModel(served_dec).memory_plan()
        self.assertTrue(m_dec["fits"])
        self.assertEqual(m_dec["kv_tokens_per_group"], 1_179_648)
        self.assertLess(m_dec["effective_kv_tokens_per_group"], 1_179_648)

        # 2. Over-allocating host KV across 2x4c prefill + 8c decode + 192 GiB shm arena trips Host RAM conservation
        bad_design = QwenClusterDesign(
            name="over_host_pd16",
            prefill_cfg=QwenDesignConfig(
                layout=M.Layout(tp=4, dp=4, ep=16, replicas=2),
                role="prefill",
                mtp_k=2,
                host_kv_gib_per_rank=40.0,  # 32 x 40 = 1,280 GiB + 192 arena + 416 RSS > 1,400 GiB cap
            ),
            decode_cfg=served_dec,
            shm_arena_gib=192.0,
        )
        audit = audit_qwen_cluster_memory(bad_design)
        self.assertFalse(audit.fits_host_ram)
        rows = synthetic_agentx_rows(n=12, seed=7)
        with self.assertRaises(ValueError):
            run_disagg_agentx(bad_design, lanes=16, rows=rows, window_s=40.0, grace_s=10.0, warmup_per_lane=1)
        pts_bad = evaluate_grid([(bad_design, [16])], rows, window_s=40.0, grace_s=10.0, warmup_per_lane=1)
        self.assertEqual(len(pts_bad), 1)
        self.assertFalse(pts_bad[0].fits_host_ram)
        self.assertEqual(pareto_frontier(pts_bad), [])

        # 3. Feasible design runs cache-cliff stress test (0.5x cache, 1.3x step) cleanly
        good_design = bad_design.with_(
            name="feasible_pd16",
            prefill_cfg=bad_design.prefill_cfg.with_(host_kv_gib_per_rank=24.0),
            shm_arena_gib=64.0,
        )
        self.assertTrue(audit_qwen_cluster_memory(good_design).fits)
        cliff = run_cache_cliff_stress(
            good_design, lanes=16, rows=rows, cache_scale=0.5, step_scale=1.3, window_s=60.0, grace_s=15.0, warmup_per_lane=1
        )
        self.assertGreater(cliff.base_tok_s_per_chip, 0.0)
        self.assertGreater(cliff.cliff_tok_s_per_chip, 0.0)
        self.assertLess(cliff.cliff_tok_s_per_chip, cliff.base_tok_s_per_chip)
        pts_cliff = evaluate_grid(
            [(good_design, [16])], rows, window_s=60.0, grace_s=15.0, warmup_per_lane=1, cliff_check=True
        )
        self.assertIsNotNone(pts_cliff[0].cliff_retention)


if __name__ == "__main__":
    unittest.main()
