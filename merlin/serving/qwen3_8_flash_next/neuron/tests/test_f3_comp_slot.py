"""CPU unit, NKI-ISA verifier, 8-rank multi-step MTP chain, lifecycle, and P/D geometry tests for Win 20:
  - Part A: F3 decode-only slot-contiguous `comp_slot` + `K_F _select_v4 (nosb_576)` composition +
            `qsa_dec_post_proj_write_*_cs_s2` mirror scatter + `Alloc` / `ImportStager` / `Engine` lifecycle.
  - Part B: `qkv_idx_proj_t` HBM-neutral pre-transpose (qsa_decode_write "fused"'s `matmul_wt` QKV GEMM).

Runs on any CPU host without `nki` installed:
    PYTHONPATH=/home/ec2-user/merlin.worktrees/agy-decode-mtp \\
      /home/ec2-user/sim/.venv/bin/pytest \\
      merlin/serving/qwen3_8_flash_next/neuron/tests/test_f3_comp_slot.py -q
"""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_kf_contig as BK
from merlin.serving.qwen3_8_flash_next.neuron.engine import (
    decode_pd,
    pd_export as X,
    state as st_mod,
)
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    qsa as Q,
    qsa_decode_front_pd as FPD,
    qsa_sharded as QS,
)
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver
from merlin.serving.qwen3_8_flash_next.service import pd_geometry
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
I32 = torch.int32
I64 = torch.int64


@pytest.fixture(autouse=True)
def _ks2_fixture():
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK)
    QS.configure(2, sink=True)
    with Q.kv_scales_override(1.0, 1.0):
        yield
    QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved




# ============================================================================================= 1. Static AST & SDK 2.33
def test_static_ast_and_b03_sdk233_invariants():
    """All edited modules parse cleanly; NKI kernels honor SDK 2.33 B03/B07/FP8 rules; source_hash covers F3."""
    root = Path(__file__).resolve().parents[2]
    files = (
        "neuron/ops/qsa_front_scores_contig_nki.py",
        "neuron/ops/qsa_decode_write_nki.py",
        "neuron/ops/qsa_decode_write.py",
        "neuron/ops/qsa_decode_front_pd.py",
        "neuron/ops/qsa_sharded.py",
        "neuron/ops/qsa.py",
        "neuron/engine/weights.py",
        "neuron/engine/state.py",
        "neuron/engine/pd_export.py",
        "neuron/engine/decode_pd.py",
        "neuron/engine/program.py",
        "neuron/engine/engine.py",
        "service/pd_decode_sched.py",
        "neuron/bench/bench_pd_decode.py",
        "neuron/bench/bench_kf_contig.py",
    )
    trees = {}
    for rel in files:
        p = root / rel
        trees[rel] = ast.parse(p.read_text(), filename=str(p))

    for nki_rel in ("neuron/ops/qsa_front_scores_contig_nki.py", "neuron/ops/qsa_decode_write_nki.py"):
        t = trees[nki_rel]
        e4m3fn = [n for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr == "float8_e4m3fn"]
        oob_skip = [
            n for n in ast.walk(t)
            if isinstance(n, ast.Attribute) and n.attr == "skip"
            and isinstance(n.value, ast.Attribute) and n.value.attr == "oob_mode"
        ]
        assert not e4m3fn, f"float8_e4m3fn in {nki_rel}: {[n.lineno for n in e4m3fn]}"
        assert not oob_skip, f"oob_mode.skip in {nki_rel}: {[n.lineno for n in oob_skip]}"

    # B03: distinct top-level FunctionDef for both mirror-scatter entries and all contig entries
    dw_defs = {n.name for n in trees["neuron/ops/qsa_decode_write_nki.py"].body if isinstance(n, ast.FunctionDef)}
    for name in ("qsa_dec_post_proj_write_kvrc_cs_s2", "qsa_dec_post_proj_write_kvrc_scaled_cs_s2"):
        assert name in dw_defs, name

    kc_defs = {n.name for n in trees["neuron/ops/qsa_front_scores_contig_nki.py"].body if isinstance(n, ast.FunctionDef)}
    for name in FPD.CONTIG_ENTRIES + ("qsa_dec_front_contig_l4_v3", "qsa_dec_front_contig_l1_v3"):
        assert name in kc_defs, name

    assert "qsa_front_scores_contig_nki.py" in FPD.KERNEL_FILES
    assert len(FPD.source_hash()) == 10


# ============================================================================================= 2. Mirror scatter NKI sim


# ============================================================================================= 3. F3 + nosb_576 compose


# ============================================================================================= 4. Allocator & HBM budget


# ============================================================================================= 5. Import & Stager sync
def test_pd_import_and_stager_retained_prefix_comp_slot_sync(monkeypatch):
    """Sync `pd_export.import_request`, async `ImportStager` (fresh `c0=0`, retained prefix `c0=128`, and
    shard-imbalanced `c0=32, c1=40`), and eager `decode_pd.import_request` populate `comp_slot` bit-for-bit."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_pd_export as PET

    ecfg_cs = SimpleNamespace(
        tp=PET.TP, num_slots=PET.NS, num_blocks=PET.NB, kv_shards=PET.S, snapshot_bank=0,
        slots_per_request=1, context_buckets=(PET.C,), decode_buckets=(4,),
        impls={"qsa_decode_scores": "fused_pd_v4"},
    )
    max_nlb = PET.C // (Q.BLOCK_SIZE * PET.S)
    s_comp = FPD.comp_slot_count(ecfg_cs)

    def _dest_cs(tp_rank: int, ring: int = 8, mtp: bool = True):
        e = PET._shell(tp_rank, ring=ring, mtp=mtp)
        e.ecfg = ecfg_cs
        e.state.allocs = [st_mod.Alloc(ecfg_cs, PET.CFG, g) for g in range(2)]
        for k, c in e.state.pools.items():
            if k.startswith("qsa_cache."):
                # Pre-fill comp_slot with non-zero sentinel so missing writes are caught loudly
                c["comp_slot"] = torch.full((s_comp, max_nlb, QS.GPB, Q.IDX_DIM), 7.5, dtype=c["comp"].dtype)
                c["comp_slot"][0].zero_()
        # Offset allocator blocks & slots vs source
        d = e.state.allocs[0].new_request()
        e.state.allocs[0].ensure_blocks(d, 5 * 32)
        return e

    def _assert_cs_matches_paged(e, r, c1: int):
        S = e.kv_shards
        j1 = -(-c1 // Q.BLOCK_SIZE)
        for k, c in e.state.pools.items():
            if not k.startswith("qsa_cache."):
                continue
            for j in range(j1):
                if j % S == e.kv_shard:
                    phys = r.blocks[j] // S
                    lb = j // S
                    assert torch.equal(c["comp_slot"][r.comp_slot, lb].view(torch.int16),
                                       c["comp"][phys].view(torch.int16)), (e.tp_rank, k, j)

    # Export a 302-token request (10 blocks: j=0..9) from source with MTP pool
    recs = []
    for t in range(PET.TP):
        es, ra = PET._source(t, mtp=True)
        recs.append(X.export_record(es, ra, c0=0, **PET.ID))

    # (a) Synchronous `pd_export.import_request` (fresh c0=0 + retained prefix c0=128)
    for t in range(PET.TP):
        ed = _dest_cs(t)
        m0, a0 = recs[t]
        r0 = X.import_record(ed, m0, a0, group=0, **PET.ID)
        _assert_cs_matches_paged(ed, r0, m0["c1"])

        # Retained prefix: first 128 tokens (blocks 0..3) in prefix, delta [128, 302) imported
        es, ra = PET._source(t, mtp=True)
        m1, a1 = X.export_record(es, ra, c0=128, **PET.ID)
        pref = SimpleNamespace(depth=128, blocks=list(r0.blocks[:4]), ngram_ctx=[0, 0])
        r1 = X.import_record(ed, m1, a1, group=0, prefix=pref, **PET.ID)
        assert r1.comp_slot != r0.comp_slot and r1.comp_slot >= 1
        _assert_cs_matches_paged(ed, r1, m1["c1"])

    # (b) Async `ImportStager` (fresh c0=0, retained prefix c0=128, and shard-imbalanced c0=32..c1=40)
    stager_launches = []
    for t in range(PET.TP):
        ed = _dest_cs(t)
        st = X.ImportStager(ed, per_step=4, **PET.ID)
        m0, a0 = recs[t]
        job0 = st.begin(m0, a0, group=0)
        assert job0.n_pre_chunks == 0
        for c in range(job0.n_chunks):
            st.issue([(job0, c)], [], parity=c % 2)
        st.issue([], [job0], parity=0)
        _assert_cs_matches_paged(ed, job0.r, m0["c1"])

        # Retained prefix c0=128 via async ImportStager (cs_fill prefix chunks + cs_put delta chunks)
        es, ra = PET._source(t, mtp=True)
        m1, a1 = X.export_record(es, ra, c0=128, **PET.ID)
        pref = SimpleNamespace(depth=128, blocks=list(job0.r.blocks[:4]), ngram_ctx=[0, 0])
        l0 = ed.launches
        job1 = st.begin(m1, a1, group=0, prefix=pref)
        assert job1.n_pre_chunks == 1 and job1.n_chunks == 2
        for c in range(job1.n_chunks):
            st.issue([(job1, c)], [], parity=c % 2)
        st.issue([], [job1], parity=1)
        stager_launches.append(ed.launches - l0)
        _assert_cs_matches_paged(ed, job1.r, m1["c1"])
    # Equal launch count across all TP ranks / KV shards!
    assert len(set(stager_launches)) == 1, stager_launches

    # (c) Eager `decode_pd.import_request` (fresh c0=0 + retained prefix c0=128)
    for t in range(PET.TP):
        ed = _dest_cs(t)
        m0, a0 = recs[t]
        r0 = decode_pd.import_request(ed.state.pools, ed.state.allocs[0], m0, a0, ed.kv_shard)
        _assert_cs_matches_paged(ed, r0, m0["c1"])
        es, ra = PET._source(t, mtp=True)
        m1, a1 = X.export_record(es, ra, c0=128, **PET.ID)
        pref = SimpleNamespace(depth=128, blocks=list(r0.blocks[:4]), ngram_ctx=[0, 0])
        r1 = decode_pd.import_request(ed.state.pools, ed.state.allocs[0], m1, a1, ed.kv_shard, prefix=pref)
        _assert_cs_matches_paged(ed, r1, m1["c1"])


# ============================================================================================= 6. 8-rank multi-step MTP


def test_fused_pd_contig_dispatch_with_comp_slot_standin(monkeypatch):
    """With `scores_impl="fused_pd_v4"` and comp_slot pools, `front_select` dispatches the contiguous K_F of
    `select_kf_contig_kernel_name` (the te_id `qsa_dec_front_contig_te_l{L}_768` on an FP8 comp_slot, the ScalarE-cast
    `qsa_dec_front_contig_l{L}` on a BF16 one) with sliced `gid_tab[:NL]` and `[R // L]` `seq_slots`."""
    calls = []

    class _ContigStandin:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, _prog):
            def run(q_idx, comp_slot, seq_slots, gid, pos):
                calls.append((self.name, tuple(q_idx.shape), tuple(seq_slots.shape), int(gid.shape[0])))
                R = q_idx.shape[0]
                return torch.zeros(2, R, QS.K_SEL, dtype=torch.float32)
            return run

    class _KSStandin:
        def __getitem__(self, _prog):
            def run(cand, cand_all, pos, gid):
                R = cand.shape[1]
                return torch.zeros(R, QS.K_SEL + 1, dtype=I32), torch.zeros(R, (QS.K_SEL + 1) * Q.RATIO, dtype=BF16)
            return run

    fake = {n: (_KSStandin() if n.startswith("qsa_dec_count_emit") else _ContigStandin(n))
            for n in FPD.ENTRIES + FPD.CONTIG_ENTRIES}
    monkeypatch.setattr(FPD, "_KERNELS", fake)
    FPD.configure_rows((4, 16), 4)
    try:
        NLB, MAX_NLB = 128, 256  # C = 8192 inside 16k max slab -> gid_tab sliced to NL = 1024!
        gid_full = QS.gid_table(MAX_NLB * QS.GPB, 1)
        cs = torch.zeros(20, MAX_NLB, QS.GPB, Q.IDX_DIM, dtype=FP8)
        cp = torch.zeros(200, QS.GPB, Q.IDX_DIM, dtype=FP8)
        ag = lambda t: torch.cat([t, t], dim=0)
        # B16 K=3 verify (R=64, L=4) -> seq_slots [16], gid sliced to 1024
        FPD.front_select(torch.zeros(64, 4, 128, dtype=BF16), cp, torch.zeros(64, NLB, dtype=I32),
                         torch.zeros(64, dtype=I64), gid_full, ag, comp_slot=cs,
                         comp_slots=torch.arange(1, 17, dtype=I32))
        # B4 K=3 verify overlap (R=16 -> rows_per_seq selects L=1, comp_slots [4] expanded to [16]!)
        FPD.front_select(torch.zeros(16, 4, 128, dtype=BF16), cp, torch.zeros(16, NLB, dtype=I32),
                         torch.zeros(16, dtype=I64), gid_full, ag, comp_slot=cs,
                         comp_slots=torch.arange(1, 5, dtype=I32))
        # a BF16 comp_slot (BF16 KV pools): the ScalarE-cast entry
        FPD.front_select(torch.zeros(64, 4, 128, dtype=BF16), cp, torch.zeros(64, NLB, dtype=I32),
                         torch.zeros(64, dtype=I64), gid_full, ag, comp_slot=cs.to(BF16),
                         comp_slots=torch.arange(1, 17, dtype=I32))
        assert calls == [
            ("qsa_dec_front_contig_te_l4_768", (64, 4, 128), (16,), NLB * QS.GPB),
            ("qsa_dec_front_contig_te_l1_768", (16, 4, 128), (16,), NLB * QS.GPB),
            ("qsa_dec_front_contig_l4", (64, 4, 128), (16,), NLB * QS.GPB),
        ], calls
    finally:
        FPD.configure_rows((), None)


# ============================================================================================= 7. Part B & P/D geometry
def test_qkv_idx_proj_t_zero_hbm_decode_and_prefill_parity():
    """Part B: popping `qkv_idx_proj` for `qkv_idx_proj_t` (qsa_decode_write "fused"'s `matmul_wt` GEMM) adds 0 bytes
    and stays bit-close across decode AND prefill QSA projections."""
    g = torch.Generator().manual_seed(9101)
    H, tp = 256, 4
    w_full = {
        "q_proj": (torch.randn(Q.NUM_HEADS * 2 * Q.HEAD_DIM, H, generator=g) * 0.05).to(BF16),
        "k_proj": (torch.randn(Q.NUM_KV_HEADS * Q.HEAD_DIM, H, generator=g) * 0.05).to(BF16),
        "v_proj": (torch.randn(Q.NUM_KV_HEADS * Q.HEAD_DIM, H, generator=g) * 0.05).to(BF16),
        "o_proj": (torch.randn(H, Q.NUM_HEADS * Q.HEAD_DIM, generator=g) * 0.05).to(BF16),
        "q_norm": torch.zeros(Q.HEAD_DIM, dtype=BF16),
        "k_norm": torch.zeros(Q.HEAD_DIM, dtype=BF16),
        "idx_qk": (torch.randn(Q.IDX_PROJ_ROWS, H, generator=g) * 0.05).to(BF16),
        "idx_q_ln": torch.zeros(Q.IDX_DIM, dtype=BF16),
        "idx_k_ln": torch.zeros(Q.IDX_DIM, dtype=BF16),
    }
    w_lin = Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, 1, tp))
    bytes_lin = sum(v.numel() * v.element_size() for v in w_lin.values())
    w_wt = dict(w_lin)
    w_wt["qkv_idx_proj_t"] = w_wt.pop("qkv_idx_proj").t().contiguous()
    bytes_wt = sum(v.numel() * v.element_size() for v in w_wt.values())
    assert "qkv_idx_proj" not in w_wt and "qkv_idx_proj_t" in w_wt
    assert bytes_wt == bytes_lin  # strictly 0 extra HBM bytes!
    assert Q.qkv_idx_splits(w_wt) == Q.qkv_idx_splits(w_lin)
    assert Q.prepare_qsa_weights(w_wt).keys() == w_wt.keys()

    # Prefill & decode projection parity (qsa_project, indexer_project, qsa_and_indexer_project)
    x = (torch.randn(16, H, generator=g) * 0.5).to(BF16)
    rope = Q.make_rope_table(128)
    cos, sin = Q.rope_lookup(rope, torch.arange(16))
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
    for a, b in zip(Q.qsa_project(x, w_wt, cos, sin), Q.qsa_project(x, w_lin, cos, sin)):
        assert rel(a, b) <= 1e-3
    for a, b in zip(Q.indexer_project(x, w_wt, cos, sin), Q.indexer_project(x, w_lin, cos, sin)):
        assert rel(a, b) <= 1e-3
    for a, b in zip(Q.qsa_and_indexer_project(x, w_wt, cos, sin), Q.qsa_and_indexer_project(x, w_lin, cos, sin)):
        assert rel(a, b) <= 1e-3

    # Decode `_decode_project_write` (its PyTorch form) works with only `qkv_idx_proj_t`
    c1 = Q.new_cache(32, 1, "cpu", dtype=FP8, ring=8, comp_dtype=FP8)
    c2 = {k: v.clone() for k, v in c1.items()}
    lbt = torch.randint(2, 32, (16, 8), generator=g, dtype=I32)
    pos = torch.arange(32, 48, dtype=I64)
    sh = torch.tensor([1], dtype=I64)
    out1 = QS._decode_project_write(x, w_lin, c1, rope, pos, lbt, sh, kernel=False)
    out2 = QS._decode_project_write(x, w_wt, c2, rope, pos, lbt, sh, kernel=False)
    for a, b in zip(out1, out2):
        assert rel(a, b) <= 1e-3


