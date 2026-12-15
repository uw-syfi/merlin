"""CPU unit, NKI-ISA verifier, 8-rank multi-step MTP chain, lifecycle, and P/D geometry tests for Win 20:
  - Part A: F3 decode-only slot-contiguous `comp_slot` + `K_F _select_v4 (nosb_576)` composition +
            `qsa_dec_post_proj_write_*_cs_s2` mirror scatter + `Alloc` / `ImportStager` / `Engine` lifecycle.
  - Part B: `qkv_idx_proj_t` HBM-neutral pre-transpose default (`FLASHNEXT_QSA_DEC_QKV_NKI=matmul_wt`).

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
    decode_lookahead,
    decode_pd,
    pd_export as X,
    program as prog,
    state as st_mod,
)
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import (
    qsa as Q,
    qsa_decode_front_pd as FPD,
    qsa_decode_write as DW,
    qsa_sharded as QS,
)
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_mtp_p1_compact as P1T
from merlin.serving.qwen3_8_flash_next.service import pd_geometry
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
I32 = torch.int32
I64 = torch.int64


@pytest.fixture(autouse=True)
def _ks2_fixture():
    saved = (QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK, Q.KV_K_SCALE, Q.KV_V_SCALE)
    QS.configure(2, sink=True)
    Q.configure_kv_scales(1.0, 1.0)
    yield
    QS.KV_SHARDS, QS.TOK_PER_SB, QS.SINK_BLOCK = saved[:3]
    Q.configure_kv_scales(saved[3], saved[4])


@pytest.fixture(scope="module")
def cpu_nki_mods():
    """Load `qsa_decode_front_pd_nki`, `qsa_front_scores_contig_nki`, and `qsa_decode_write_nki` against
    `_nki_cpu_verifier` in isolation without polluting `sys.modules`."""
    nki_pkg, nisa_m, nl_m = ver._build_mock_nki_modules()

    def _tensor_scalar_cumulative(dst, src, op0, op1, imm0, reverse0=False, engine=None):
        d, _ = ver._read_val(src)
        o0 = ver._unwrap_scalar_or_vec(imm0, d.shape, require_f32_sbuf=True)
        t = ver._apply_op(op0, o0, d) if reverse0 else ver._apply_op(op0, d, o0)
        assert op1 == "add", op1
        ver._write_val(dst, torch.cumsum(t.to(torch.float32), dim=-1))

    nisa_m.tensor_scalar_cumulative = _tensor_scalar_cumulative
    orig_ap = ver.SimTensor.ap

    def _ap_with_dtype(self, pattern, offset=0, scalar_offset=None, vector_offset=None, indirect_dim=0, dtype=None):
        if dtype is not None and dtype is not self.dtype:
            t_view = ver.SimTensor(self._raw.view(dtype.torch_dtype), dtype, self.buffer, self._loop_depth)
            return orig_ap(t_view, pattern, offset=offset, scalar_offset=scalar_offset,
                           vector_offset=vector_offset, indirect_dim=indirect_dim)
        return orig_ap(self, pattern, offset=offset, scalar_offset=scalar_offset,
                       vector_offset=vector_offset, indirect_dim=indirect_dim)

    ver.SimTensor.ap = _ap_with_dtype
    pkg = "merlin.serving.qwen3_8_flash_next.neuron.ops"
    rel_mods = (
        f"{pkg}.qsa_sharded_decode_nki",
        f"{pkg}.qsa_decode_select_nki",
        f"{pkg}.qsa_decode_front_pd_nki",
        f"{pkg}.qsa_front_scores_contig_nki",
        f"{pkg}.qsa_decode_write_nki",
    )
    sys_keys = ("nki", "nki.isa", "nki.language", "nkilib", "nkilib.core", "nkilib.core.utils",
                "nkilib.core.utils.kernel_assert") + rel_mods
    saved = {k: sys.modules.get(k) for k in sys_keys}
    try:
        for k in rel_mods:
            sys.modules.pop(k, None)
        sys.modules["nki"] = nki_pkg
        sys.modules["nki.isa"] = nisa_m
        sys.modules["nki.language"] = nl_m
        ka = types.ModuleType("nkilib.core.utils.kernel_assert")
        ka.kernel_assert = lambda c, m="": (_ for _ in ()).throw(AssertionError(m)) if not c else None
        for mod_n in ("nkilib", "nkilib.core", "nkilib.core.utils"):
            sys.modules[mod_n] = types.ModuleType(mod_n)
        sys.modules["nkilib.core.utils.kernel_assert"] = ka

        kf_mod = importlib.import_module(f"{pkg}.qsa_decode_front_pd_nki")
        kc_mod = importlib.import_module(f"{pkg}.qsa_front_scores_contig_nki")
        dw_mod = importlib.import_module(f"{pkg}.qsa_decode_write_nki")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    try:
        yield types.SimpleNamespace(KF=kf_mod, KC=kc_mod, DW=dw_mod, nl=nl_m)
    finally:
        ver.SimTensor.ap = orig_ap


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
        "neuron/engine/decode_lookahead.py",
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

    # B03: distinct top-level FunctionDef for all 4 mirror-scatter entries and all contig entries
    dw_defs = {n.name for n in trees["neuron/ops/qsa_decode_write_nki.py"].body if isinstance(n, ast.FunctionDef)}
    for name in (
        "qsa_dec_post_proj_write_kvrc_cs_s2",
        "qsa_dec_post_proj_write_kvrc_scaled_cs_s2",
        "qsa_dec_post_proj_write_kvrc_hwdge_cs_s2",
        "qsa_dec_post_proj_write_kvrc_scaled_hwdge_cs_s2",
    ):
        assert name in dw_defs, name

    kc_defs = {n.name for n in trees["neuron/ops/qsa_front_scores_contig_nki.py"].body if isinstance(n, ast.FunctionDef)}
    for name in FPD.CONTIG_ENTRIES + ("qsa_dec_front_contig_l4_v3", "qsa_dec_front_contig_l1_v3"):
        assert name in kc_defs, name

    assert "qsa_front_scores_contig_nki.py" in FPD.KERNEL_FILES
    assert len(FPD.source_hash()) == 10


# ============================================================================================= 2. Mirror scatter NKI sim
@pytest.mark.parametrize("R,kv_dt,comp_dt,hwdge,scaled,shard", [
    (64, FP8, FP8, False, False, 1),    # production B16 K=3 SWDGE FP8 unscaled
    (64, FP8, FP8, False, True, 0),     # production B16 K=3 SWDGE FP8 scaled (k/v scales)
    (16, FP8, FP8, True, False, 1),     # HWDGE FP8 unscaled
    (16, BF16, BF16, False, False, 0),  # BF16 SWDGE
    (16, FP8, FP8, True, True, 1),      # HWDGE FP8 scaled
])
def test_post_proj_write_cs_mirror_scatter_nki_sim(cpu_nki_mods, R, kv_dt, comp_dt, hwdge, scaled, shard):
    """LNC2 NKI-ISA verification of `qsa_dec_post_proj_write_kvrc[_scaled][_hwdge]_cs_s2`:
    mirrors completed own-shard groups into `comp_slot[slot, lb, g % 8]` while sending invalid/non-owner/pad rows
    to pad slot 0 and clamping out-of-range B07 slot ids cleanly in SBUF."""
    DWK = cpu_nki_mods.DW
    g = torch.Generator().manual_seed(5100 + R + shard + (10 if hwdge else 0) + (100 if scaled else 0))
    H, tp, LB, NBLK, RING, L = 256, 4, 64, 128, 8, 4
    nseq = R // L
    S_COMP, MAX_NLB = nseq + 4, LB + 16
    Hq = Q.NUM_HEADS // tp
    k_sc = 1.5 if scaled else 1.0
    v_sc = 2.0 if scaled else 1.0
    Q.configure_kv_scales(k_sc, v_sc)

    def lin(o, i, sc=1.0):
        return (torch.randn(o, i, generator=g) * (sc / i ** 0.5)).to(BF16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(BF16)

    w_full = {
        "q_proj": lin(Q.NUM_HEADS * 2 * Q.HEAD_DIM, H),
        "k_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H),
        "v_proj": lin(Q.NUM_KV_HEADS * Q.HEAD_DIM, H, sc=40.0),
        "o_proj": lin(H, Q.NUM_HEADS * Q.HEAD_DIM),
        "q_norm": ln(Q.HEAD_DIM),
        "k_norm": ln(Q.HEAD_DIM),
        "idx_qk": lin(Q.IDX_PROJ_ROWS, H, sc=2.0),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }
    w_sh = Q.prepare_qsa_weights(Q.shard_qsa_weights(w_full, shard, tp))
    x = (torch.randn(R, H, generator=g) * 2.0).to(BF16)
    all_out = torch.nn.functional.linear(x, w_sh["qkv_idx_proj"])
    rope_tab = Q.make_rope_table(LB * Q.BLOCK_SIZE * 2 + 64)

    lbt = torch.randint(2, NBLK, (R, LB), generator=g, dtype=I32)
    pos = torch.zeros(R, dtype=I64)
    comp_slots = torch.zeros(nseq, dtype=I32)
    for b in range(nseq):
        if b == nseq - 1:
            lbt[b * L:(b + 1) * L] = 1  # pad sequence: SINK + pos 0 + slot 0
            pos[b * L:(b + 1) * L] = 0
            comp_slots[b] = 0
        else:
            comp_slots[b] = b + 2  # leave slot 1 untouched to verify zero collateral writes
            row_tbl = torch.randint(2 + nseq * 4, NBLK, (LB,), generator=g, dtype=I32)
            blk_base = b * 2 + (shard if b % 3 != 0 else (1 - shard))
            p0 = min(LB * Q.BLOCK_SIZE * 2 - L - 4, blk_base * Q.BLOCK_SIZE + (b % 4) * 3)
            for j in range(L):
                pj = p0 + j
                col = min((pj // Q.BLOCK_SIZE) // 2, LB - 1)
                row_tbl[col] = 2 + b * 4 + (pj // Q.BLOCK_SIZE - blk_base)
            for j in range(L):
                lbt[b * L + j] = row_tbl
                pos[b * L + j] = p0 + j

    c_ref = Q.new_cache(NBLK, 1, device="cpu", dtype=kv_dt, ring=RING, comp_dtype=comp_dt)
    c_ref["raw"].copy_((torch.randn(c_ref["raw"].shape, generator=g) * 1.5).to(BF16))
    c_ref["comp_slot"] = torch.zeros(S_COMP, MAX_NLB, QS.GPB, Q.IDX_DIM, dtype=comp_dt)
    c_sim = {k: v.clone() for k, v in c_ref.items()}

    shard_t = torch.tensor([shard], dtype=I64)
    q_ref, _, qi_ref = QS._decode_project_write(
        x, w_sh, c_ref, rope_tab, pos, lbt, shard_t, nki_write="off", comp_slots=comp_slots
    )

    row_cs = comp_slots.reshape(nseq, 1).expand(nseq, L).reshape(R, 1).contiguous()
    shard_sink = torch.tensor([[shard, 1]], dtype=I32)
    qn = w_sh["q_norm"].reshape(1, Q.HEAD_DIM).contiguous()
    kn = w_sh["k_norm"].reshape(1, Q.HEAD_DIM).contiguous()
    iq = w_sh["idx_q_ln"].reshape(1, Q.IDX_DIM).contiguous()
    ik = w_sh["idx_k_ln"].reshape(1, Q.IDX_DIM).contiguous()
    inv_kv = torch.tensor([[1.0 / k_sc, 1.0 / v_sc]], dtype=torch.float32)

    entry_name = (
        f"qsa_dec_post_proj_write_kvrc{'_scaled' if scaled else ''}{'_hwdge' if hwdge else ''}_cs_s2"
    )
    entry = getattr(DWK, entry_name)
    sim_args = [
        all_out.contiguous(), rope_tab.contiguous(), lbt.contiguous(), pos.reshape(R, 1).to(I32).contiguous(),
        shard_sink, qn, kn, iq, ik, c_sim["k"], c_sim["v"], c_sim["raw"], c_sim["comp"],
        c_sim["comp_slot"], row_cs,
    ]
    if scaled:
        sim_args.append(inv_kv)

    # Note: `run_nki_lnc2` clones inputs into SimTensors, so capture in-place mutated pools via a small wrapper
    mut = {}

    def _run_and_capture(*sargs):
        q_o, qi_o, sy_o = entry(*sargs)
        mut["k"] = sargs[9]._raw.clone()
        mut["v"] = sargs[10]._raw.clone()
        mut["raw"] = sargs[11]._raw.clone()
        mut["comp"] = sargs[12]._raw.clone()
        mut["comp_slot"] = sargs[13]._raw.clone()
        return q_o, qi_o, sy_o

    q_got, qi_got, sync_got = ver.run_nki_lnc2(_run_and_capture, *sim_args, nprog=2)
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))
    assert rel(q_got, q_ref) <= 2e-3
    assert rel(qi_got, qi_ref) <= 2e-3
    assert bool(torch.isfinite(sync_got).all())

    tol_kv = 2e-2 if kv_dt == FP8 else 2e-3
    tol_cp = 2e-2 if comp_dt == FP8 else 2e-3
    assert rel(mut["k"][2:], c_ref["k"][2:]) <= tol_kv
    assert rel(mut["v"][2:], c_ref["v"][2:]) <= tol_kv
    assert rel(mut["raw"][2:], c_ref["raw"][2:]) <= 2e-3
    assert rel(mut["comp"][2:], c_ref["comp"][2:]) <= tol_cp
    assert rel(mut["comp_slot"][1:], c_ref["comp_slot"][1:]) <= tol_cp
    # Untouched slot 1 and untouched tail blocks [LB:MAX_NLB] must remain strictly zero
    assert float(mut["comp_slot"][1].float().abs().max()) == 0.0
    assert float(mut["comp_slot"][1:, LB:].float().abs().max()) == 0.0
    # Active slots must match paged `comp` at every owned block written this step
    for b in range(nseq - 1):
        sl = int(comp_slots[b])
        for j in range(L):
            pj = int(pos[b * L + j])
            blk = pj // Q.BLOCK_SIZE
            if pj % Q.RATIO == Q.RATIO - 1 and blk % 2 == shard:
                phys = int(lbt[b * L + j, blk // 2])
                gm8 = (pj // Q.RATIO) % QS.GPB
                assert torch.equal(
                    mut["comp_slot"][sl, blk // 2, gm8].view(torch.uint8),
                    mut["comp"][phys, gm8].view(torch.uint8),
                )

    # B07 safety: out-of-range row_comp_slots (-5 and S_COMP + 99) clamp cleanly without OOB!
    oob_cs = row_cs.clone()
    oob_cs[0, 0] = -5
    oob_cs[-1, 0] = S_COMP + 99
    sim_args_oob = list(sim_args)
    sim_args_oob[14] = oob_cs
    ver.run_nki_lnc2(entry, *sim_args_oob, nprog=2)


# ============================================================================================= 3. F3 + nosb_576 compose
def test_contig_v4_nosb576_composition_bitwise(cpu_nki_mods):
    """`qsa_dec_front_contig_l{4,1}` (F3 + `_select_v4 nosb_576`) matches paged `v4_nosb_576` AND `contig_v3`
    bit-for-bit on `masked` and exact top-512 `(values, gids)` sets, plus `_seq_slots_for_L` bucket overlap."""
    KF, KC = cpu_nki_mods.KF, cpu_nki_mods.KC
    for R, L in ((16, 4), (16, 1)):
        d = BK.make_pools_and_inputs(R, L, 16384, nblk=512, num_slots=24, max_nlb=512, dtype=FP8, seed=810 + R + L)
        c_pv4, m_pv4 = ver.run_nki_lnc2(
            getattr(KF, f"qsa_dec_front_l{L}_v4_nosb_576_dbg"),
            d["q_idx"], d["comp_pool"], d["lbt"], d["gid_bucket"], d["pos"], nprog=2,
        )
        c_cv4, m_cv4 = ver.run_nki_lnc2(
            KC.KF_CONTIG_DBG_ENTRIES[L],
            d["q_idx"], d["comp_slot"], d["seq_slots"], d["gid_bucket"], d["pos"], nprog=2,
        )
        c_cv3 = ver.run_nki_lnc2(
            getattr(KC, f"qsa_dec_front_contig_l{L}_v3"),
            d["q_idx"], d["comp_slot"], d["seq_slots"], d["gid_bucket"], d["pos"], nprog=2,
        )
        assert torch.equal(m_pv4.view(I32), m_cv4.view(I32))
        assert FPD.cand_set_bad(c_cv4, c_pv4[0], c_pv4[1]) == (None, None)
        assert FPD.cand_set_bad(c_cv4, c_cv3[0], c_cv3[1]) == (None, None)

    # `_seq_slots_for_L` handles direct match, L=1 bucket overlap (B=4, R=16, L=1), and R>128 multi-chunk
    cs16 = torch.arange(1, 17, dtype=I32)
    assert torch.equal(FPD._seq_slots_for_L(cs16, 64, 4), cs16)
    assert torch.equal(FPD._seq_slots_for_L(cs16, 16, 1), cs16)
    cs4 = torch.tensor([3, 7, 11, 15], dtype=I32)
    exp16 = FPD._seq_slots_for_L(cs4, 16, 1)
    assert exp16.tolist() == [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15]
    cs32 = torch.arange(1, 33, dtype=I32)
    assert torch.equal(FPD._seq_slots_for_L(cs32, 160, 5), cs32)


# ============================================================================================= 4. Allocator & HBM budget
def test_comp_slot_allocator_lifecycle_and_hbm_budget(monkeypatch):
    """Exact 13-layer HBM <= 1.1 GB on B16 262k, 0 bytes on prefill / env=0, immediate release on finish despite
    prefix-cache trie retention, deadlock-free admission gating, and lookahead key/restore hygiene."""
    monkeypatch.delenv(FPD.COMP_SLOT_ENV, raising=False)
    dec_cfg = EngineConfig(**PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs())
    pre_cfg = EngineConfig(**PROFILES["PD_PREFILL_4C_MTP_FP8KV"].engine_kwargs())

    assert FPD.comp_slot_enabled(dec_cfg) is True
    assert FPD.comp_slot_enabled(pre_cfg) is False
    s_comp = FPD.comp_slot_count(dec_cfg)
    assert s_comp == 20  # pad slot 0 + 16 running/importing + 3 spare (sess/dead)
    max_nlb = max(dec_cfg.context_buckets) // (Q.BLOCK_SIZE * dec_cfg.kv_shards)
    assert max_nlb == 4096
    added_bytes = s_comp * max_nlb * QS.GPB * Q.IDX_DIM * 1 * 13  # 12 main QSA + 1 MTP, FP8 E4M3
    assert added_bytes == 1_090_519_040
    assert added_bytes <= 1.1e9, f"added HBM {added_bytes / 1e9:.4f} GB exceeds 1.1 GB cap"

    # Env kill switch = 0 bytes
    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "0")
    assert FPD.comp_slot_enabled(dec_cfg) is False
    monkeypatch.delenv(FPD.COMP_SLOT_ENV, raising=False)

    # Allocator lifecycle: immediate comp_slot free on release() even when paged KV stays trie-retained!
    cfg = SimpleNamespace(eos_token_id=0, ngram_size=3)
    al = st_mod.Alloc(dec_cfg, cfg, group=0)
    assert al.comp_slots == 20 and len(al.free_comp_slots) == 19
    assert al.can_admit(128)

    reqs = []
    for _ in range(19):
        r = al.new_request()
        al.ensure_blocks(r, 64)
        assert 1 <= r.comp_slot < 20
        reqs.append(r)
    assert len({r.comp_slot for r in reqs}) == 19
    assert len(al.free_comp_slots) == 0
    assert al.can_admit(64) is False  # cleanly gates admission rather than popping empty list

    # Hold blocks in prefix trie, release request -> blocks stay refcounted, comp_slot is freed immediately!
    held_blocks = list(reqs[0].blocks)
    freed_cs = reqs[0].comp_slot
    al.trie_hold(held_blocks)
    al.release(reqs[0])
    assert reqs[0].comp_slot == 0
    assert all(al.refcount(b) == 1 for b in held_blocks)
    assert freed_cs in al.free_comp_slots
    assert al.can_admit(64) is True

    # Lookahead `_key` tracks `r.comp_slot`, and `_alloc_saved`/`_alloc_restore` preserves `free_comp_slots`
    fake_eng = SimpleNamespace(own=0, state=SimpleNamespace(allocs=[al]))
    saved = decode_lookahead._alloc_saved(fake_eng)
    k0 = decode_lookahead._key(fake_eng, [[reqs[1]]], 16, 131072)
    r_new = al.new_request()
    assert r_new.comp_slot == freed_cs
    k1 = decode_lookahead._key(fake_eng, [[r_new]], 16, 131072)
    assert k0 != k1
    decode_lookahead._alloc_restore(fake_eng, saved)
    assert al.free_comp_slots == [freed_cs]


# ============================================================================================= 5. Import & Stager sync
def test_pd_import_and_stager_retained_prefix_comp_slot_sync(monkeypatch):
    """Sync `pd_export.import_request`, async `ImportStager` (fresh `c0=0`, retained prefix `c0=128`, and
    shard-imbalanced `c0=32, c1=40`), and eager `decode_pd.import_request` populate `comp_slot` bit-for-bit."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_pd_export as PET

    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "force")
    ecfg_cs = SimpleNamespace(
        tp=PET.TP, num_slots=PET.NS, num_blocks=PET.NB, kv_shards=PET.S, snapshot_bank=0,
        slots_per_request=1, context_buckets=(PET.C,), decode_buckets=(4,),
        impls={"qsa_decode_scores": "fused_pd"},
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
@pytest.mark.parametrize("compact_p1", ["1", "0"])
def test_chain_8rank_multistep_mtp_comp_slot_on_vs_off_bitexact(monkeypatch, compact_p1):
    """3-step chained 8-rank (DP2 x TP4, kv_shards=2) MTP K=3 FP8 execution: `comp_slot` ON (`force`, reading &
    mirror-writing `cache['comp_slot']`) matches `comp_slot` OFF (paged `cache['comp']`) BIT-FOR-BIT every step."""
    cfg = P1T._tiny_cfg()
    k, B, C = 3, 8, 8192
    L = k + 1
    ecfg = P1T._tiny_ecfg(k, kv_dtype="fp8", comp_dtype="fp8")
    w_skel = {"layers": {0: {"kind": "qsa"}}, "mtp": {"kind": "qsa"}}
    num_blocks = 260
    ring = Q.ring_width(k)
    rope_tab = Q.make_rope_table(C + 64)
    per_rank_w = P1T._make_rank_weights(seed=1400 + int(compact_p1))
    caches0 = P1T._make_initial_caches(num_blocks, FP8, FP8, ring, seed=1500 + int(compact_p1))

    # Build matching `comp_slot` pools seeded with dirty garbage outside active requests' owned blocks
    NLB = C // QS.TOK_PER_SB
    S_COMP = B + 4
    cs_slots_per_group = [
        torch.tensor([2, 4, 6, 8, 3, 5, 7, 0], dtype=I32),
        torch.tensor([9, 7, 5, 3, 8, 6, 4, 0], dtype=I32),
    ]
    g_d = torch.Generator().manual_seed(1600)
    c_on = P1T._clone_caches(caches0)
    c_off = P1T._clone_caches(caches0)
    base_pos = [
        [2045, 2046, 2047, 2048, 2110, 2111, 2112, 0],
        [2046, 2047, 2048, 2049, 2109, 2110, 2111, 0],
    ]
    per_group_0, live_counts = P1T._make_step_inputs(B, k, C, num_blocks, base_pos, seed=1700)
    for r in range(ecfg.world):
        g_id = r // ecfg.tp
        s = r % ecfg.kv_shards
        dirty = Q.to_pool_dtype((torch.randn(S_COMP, NLB + 16, QS.GPB, Q.IDX_DIM, generator=g_d) * 2.0).to(BF16), FP8)
        dirty[0].zero_()
        lbt_g = per_group_0[g_id]["lbt_by_shard"][s]  # [B*L, NLB]
        for b in range(B):
            sl = int(cs_slots_per_group[g_id][b])
            if sl > 0:
                dirty[sl, :NLB].copy_(c_on[r]["comp"][lbt_g[b * L].long()])
        c_on[r]["comp_slot"] = dirty

    monkeypatch.setenv(prog.MTP_P1_COMPACT_ENV, compact_p1)
    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "force")
    st_on = prog.build_chain_stages(ecfg, cfg, w_skel, L)
    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "0")
    st_off = prog.build_chain_stages(ecfg, cfg, w_skel, L)
    monkeypatch.delenv(FPD.COMP_SLOT_ENV, raising=False)
    monkeypatch.delenv(prog.MTP_P1_COMPACT_ENV, raising=False)

    assert any("comp_slots" in s.reads for s in st_on)
    assert not any("comp_slots" in s.reads for s in st_off)

    # Run 3 consecutive decode steps advancing positions across 4-token group & 32-token block boundaries!
    cur_pos = [list(p) for p in base_pos]
    for step_i in range(3):
        pg, _ = P1T._make_step_inputs(B, k, C, num_blocks, cur_pos, seed=1800 + step_i)
        # Keep the exact same block tables across steps (same requests advancing in place!)
        for g_id in range(2):
            pg[g_id]["lbt_by_shard"] = per_group_0[g_id]["lbt_by_shard"]
            pg[g_id]["comp_slots"] = cs_slots_per_group[g_id]
        envs_on = P1T._run_mtp_chain_8ranks(ecfg, cfg, st_on, per_rank_w, c_on, pg, live_counts, rope_tab, C, B, L,
                                            monkeypatch)
        envs_off = P1T._run_mtp_chain_8ranks(ecfg, cfg, st_off, per_rank_w, c_off, pg, live_counts, rope_tab, C, B, L,
                                             monkeypatch)
        for r in range(ecfg.world):
            assert torch.equal(envs_on[r]["chain.out"], envs_off[r]["chain.out"]), (step_i, r)
            for pname in ("k", "v", "raw", "comp"):
                a, b_t = c_on[r][pname], c_off[r][pname]
                assert torch.equal(a.view(torch.uint8), b_t.view(torch.uint8)), (step_i, r, pname)
            # Every live sequence's owned (non-SINK) `comp_slot[sl, lb]` stays bit-identical to paged `comp[phys]`!
            g_id = r // ecfg.tp
            s = r % ecfg.kv_shards
            lbt_g = pg[g_id]["lbt_by_shard"][s]
            for b in range(B):
                sl = int(cs_slots_per_group[g_id][b])
                if sl > 0:
                    row_lbt = lbt_g[b * L].long()
                    real_cols = row_lbt >= 2
                    assert bool(real_cols.any())
                    assert torch.equal(
                        c_on[r]["comp_slot"][sl, :NLB][real_cols].view(torch.uint8),
                        c_on[r]["comp"][row_lbt[real_cols]].view(torch.uint8),
                    ), (step_i, r, b)
        # Advance each live request by acc + 1 tokens (exercising rejected draft overwrites!)
        for g_id in range(2):
            acc = envs_on[g_id * ecfg.tp]["chain.acc"].tolist()
            for b in range(B - 1):
                cur_pos[g_id][b] += acc[b] + 1


def test_fused_pd_contig_dispatch_with_comp_slot_standin(monkeypatch):
    """With `scores_impl='fused_pd'` and `FLASHNEXT_QSA_COMP_SLOT=1`, `front_select` dispatches
    `qsa_dec_front_contig_l{L}` with sliced `gid_tab[:NL]` and `[R // L]` `seq_slots`."""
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
    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "1")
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
        assert calls == [
            ("qsa_dec_front_contig_l4", (64, 4, 128), (16,), NLB * QS.GPB),
            ("qsa_dec_front_contig_l1", (16, 4, 128), (16,), NLB * QS.GPB),
        ], calls
    finally:
        FPD.configure_rows((), None)


# ============================================================================================= 7. Part B & P/D geometry
def test_qkv_idx_proj_t_default_zero_hbm_decode_and_prefill_parity(monkeypatch):
    """Part B: `FLASHNEXT_QSA_DEC_QKV_NKI` defaults to `matmul_wt`; popping `qkv_idx_proj` for `qkv_idx_proj_t`
    adds 0 bytes and stays bit-close across decode AND prefill QSA projections."""
    monkeypatch.delenv(DW.DEC_QKV_NKI_ENV, raising=False)
    assert DW.qkv_gemm_mode() == "matmul_wt"
    monkeypatch.setenv(DW.DEC_QKV_NKI_ENV, "0")
    assert DW.qkv_gemm_mode() == "flin"
    monkeypatch.delenv(DW.DEC_QKV_NKI_ENV, raising=False)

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

    # Decode `_decode_project_write` works with only `qkv_idx_proj_t` (even if env is flipped to `0`/`flin`)
    c1 = Q.new_cache(32, 1, "cpu", dtype=FP8, ring=8, comp_dtype=FP8)
    c2 = {k: v.clone() for k, v in c1.items()}
    lbt = torch.randint(2, 32, (16, 8), generator=g, dtype=I32)
    pos = torch.arange(32, 48, dtype=I64)
    sh = torch.tensor([1], dtype=I64)
    out1 = QS._decode_project_write(x, w_lin, c1, rope, pos, lbt, sh, nki_write="off")
    out2 = QS._decode_project_write(x, w_wt, c2, rope, pos, lbt, sh, nki_write="off")
    for a, b in zip(out1, out2):
        assert rel(a, b) <= 1e-3


@pytest.mark.parametrize("prof_name", [
    "AGENTX_PD16",
    "AGENTX_PD16_200M_B16_K2",
    "AGENTX_PD16_200M_B16_K3",
    "AGENTX_PD16_200M_B24_K2",
    "AGENTX_PD16_200M_B24_K3",
])
def test_pd_geometry_zero_wire_change_all_profiles(monkeypatch, prof_name):
    """P/D wire geometry and warmup program checks pass with 0 diffs & 0 wire changes with `comp_slot` ON vs OFF."""
    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "1")
    rep_on = pd_geometry.check(prof_name)
    assert rep_on["status"] == "pass" and rep_on["diff"] == [], rep_on
    assert all(p["errors"] == 0 for p in rep_on["programs"].values()), rep_on

    # Verify wire geometry is strictly identical with `FLASHNEXT_QSA_COMP_SLOT=1` vs `=0` (ZERO protocol change!)
    cfg, _ = pd_geometry.text_config(None)
    dec_cfg = EngineConfig(**PROFILES[prof_name].pool_profile("decode").engine_kwargs())
    g_on = pd_geometry.role_geometry(dec_cfg, cfg)
    monkeypatch.setenv(FPD.COMP_SLOT_ENV, "0")
    g_off = pd_geometry.role_geometry(dec_cfg, cfg)
    assert g_on == g_off
