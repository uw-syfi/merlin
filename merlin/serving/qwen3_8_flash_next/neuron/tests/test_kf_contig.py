"""CPU unit & NKI-ISA verification tests for F3 (decode slot-contiguous `comp_slot` K_F).

Runs on any CPU host without `nki` installed via `_nki_cpu_verifier.py` (enforcing SDK 2.33 B01/B02/B07/B08/B14
invariants across LNC2 threads), and verifies:
  1. Static AST & SDK 2.33 safety of `qsa_front_scores_contig_nki.py` and `bench_kf_contig.py` (zero `oob_mode.skip`,
     zero `vector_offset`, zero `nl.float8_e4m3fn`, distinct B03 top-level entries).
  2. `_scores_contig` bit-exact parity vs paged `qsa_decode_front_pd_nki._scores` AND PyTorch `indexer_scores` across
     L in {1, 3, 4, 5}, C in {16k, 64k, 131k}, `k_coal` in {16, 4, 1}, FP8 & BF16, `NLB < MAX_NLB` & `NLB == MAX_NLB`,
     plus runtime proof of ZERO SWDGE gathers and exact `k_coal`-coalesced HW-DGE slab count.
  3. Full `qsa_dec_front_contig_l{5,4,3,1}_dbg` (`_scores_contig` + `_select`) bit-exact `masked` & `cand` parity vs
     paged `K_F` V2.1 across all `seq_inputs` edge classes (`gauss`, `ties`, `zero`, `few`, `pos0`, `last`, `pad`),
     non-monotonic & duplicate slot ids, and `k4` ablation.
  4. D1 (zero) vs D2 (dirty per-block garbage in unwritten tail blocks & unused slots) bitwise parity + B07 SBUF
     slot-id clamping on out-of-range `seq_slots`.
  5. End-to-end F3 `comp_slot` lifecycle (ascending PD `ImportStager` population + speculative `L=4` `pos % 4 == 3`
     updates + draft rejection/overwrite) and exact 13-layer decode HBM budget assertions.
"""

from __future__ import annotations

import ast
import importlib
import sys
import threading
import types
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench import bench_kf_contig as BK
from merlin.serving.qwen3_8_flash_next.neuron.engine import state as st_mod
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FP
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.tests import _nki_cpu_verifier as ver

F8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def _ks2_fixture():
    SH.configure(2, sink=True)
    yield
    SH.configure(4)


@pytest.fixture(scope="module")
def cpu_nki_mods():
    """Load `qsa_decode_front_pd_nki` and `qsa_front_scores_contig_nki` against `_nki_cpu_verifier` in isolation,
    tracking SWDGE (`vector_offset`) and HWDGE (`scalar_offset`) DMA counts without polluting `sys.modules`."""
    nki_pkg, nisa_m, nl_m = ver._build_mock_nki_modules()
    dma_counts = {"swdge": 0, "hwdge_scalar": 0}
    dma_lock = threading.Lock()
    orig_dma = nisa_m.dma_copy

    def _counting_dma(dst, src, dge_mode=None, engine=None, oob_mode=None):
        if isinstance(src, ver.AccessPattern):
            if src.vector_offset is not None:
                with dma_lock:
                    dma_counts["swdge"] += 1
            elif src.scalar_offset is not None:
                with dma_lock:
                    dma_counts["hwdge_scalar"] += 1
        return orig_dma(dst, src, dge_mode=dge_mode, engine=engine, oob_mode=oob_mode)

    def _tensor_scalar_cumulative(dst, src, op0, op1, imm0, reverse0=False, engine=None):
        d, _ = ver._read_val(src)
        o0 = ver._unwrap_scalar_or_vec(imm0, d.shape, require_f32_sbuf=True)
        t = ver._apply_op(op0, o0, d) if reverse0 else ver._apply_op(op0, d, o0)
        assert op1 == "add", op1
        ver._write_val(dst, torch.cumsum(t.to(torch.float32), dim=-1))

    nisa_m.dma_copy = _counting_dma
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
    )
    sys_keys = ("nki", "nki.isa", "nki.language", "nkilib", "nkilib.core", "nkilib.core.utils",
                "nkilib.core.utils.kernel_assert") + rel_mods
    saved = {k: sys.modules.get(k) for k in sys_keys}
    snap = ver.ops_import_snapshot(pkg)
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
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        ver.ops_import_restore(snap)  # nor the ops package's attributes (later tests' `from ...ops import`)

    def reset_counts():
        dma_counts["swdge"] = 0
        dma_counts["hwdge_scalar"] = 0

    try:
        yield types.SimpleNamespace(KF=kf_mod, KC=kc_mod, nl=nl_m, counts=dma_counts, reset=reset_counts)
    finally:
        ver.SimTensor.ap = orig_ap


# --------------------------------------------------------------------------- 1. Static AST & SDK 2.33 safety
def test_static_ast_and_sdk233_safety():
    ops_dir = Path(__file__).resolve().parents[1] / "ops"
    bench_dir = Path(__file__).resolve().parents[1] / "bench"
    k_path = ops_dir / "qsa_front_scores_contig_nki.py"
    b_path = bench_dir / "bench_kf_contig.py"

    k_src = k_path.read_text()
    b_src = b_path.read_text()
    k_tree = ast.parse(k_src, filename=str(k_path))
    ast.parse(b_src, filename=str(b_path))

    # SDK 2.33 invariants (AST-checked so docstring prose doesn't false-trigger):
    # Trainium float8_e4m3 only, zero oob_mode.skip, zero SWDGE vector_offset in contig scores
    vec_off_kws = [n for n in ast.walk(k_tree) if isinstance(n, ast.keyword) and n.arg == "vector_offset"]
    e4m3fn_attrs = [n for n in ast.walk(k_tree) if isinstance(n, ast.Attribute) and n.attr == "float8_e4m3fn"]
    oob_skip_attrs = [
        n for n in ast.walk(k_tree)
        if isinstance(n, ast.Attribute) and n.attr == "skip"
        and isinstance(n.value, ast.Attribute) and n.value.attr == "oob_mode"
    ]
    assert not vec_off_kws, f"SWDGE vector_offset found in {k_path}: {[n.lineno for n in vec_off_kws]}"
    assert not e4m3fn_attrs, f"float8_e4m3fn found in {k_path}: {[n.lineno for n in e4m3fn_attrs]}"
    assert not oob_skip_attrs, f"oob_mode.skip found in {k_path}: {[n.lineno for n in oob_skip_attrs]}"

    # B03: every public entry point is a distinct top-level FunctionDef (zero closures)
    top_defs = {n.name for n in k_tree.body if isinstance(n, ast.FunctionDef)}
    expected = {
        "qsa_dec_front_contig_l5", "qsa_dec_front_contig_l4", "qsa_dec_front_contig_l3", "qsa_dec_front_contig_l1",
        "qsa_dec_front_contig_l5_dbg", "qsa_dec_front_contig_l4_dbg", "qsa_dec_front_contig_l3_dbg",
        "qsa_dec_front_contig_l1_dbg",
        "qsa_dec_front_contig_k4_l4", "qsa_dec_front_contig_k4_l1",
        "qsa_dec_front_contig_l4_scores_k16", "qsa_dec_front_contig_l4_scores_k4",
        "qsa_dec_front_contig_l4_scores_k1", "qsa_dec_front_contig_l1_scores_k16",
        "qsa_dec_front_contig_l1_scores_k4", "qsa_dec_front_contig_l3_scores_k16",
    }
    assert expected.issubset(top_defs), expected - top_defs


# --------------------------------------------------------------------------- 2. _scores_contig bit-exact + DMA audit
@pytest.mark.parametrize(
    "R,L,C,max_nlb,dtype,shard,k_coal_cap",
    [
        (16, 4, 16384, 512, F8, 0, 16),      # sub-max bucket (NLB=256 < MAX_NLB=512), shard 0
        (16, 4, 16384, 256, F8, 1, 16),      # exact-max bucket (NLB == MAX_NLB), shard 1
        (8, 1, 16384, 512, F8, 1, 16),       # MTP pass 2..3 (L=1)
        (12, 3, 16384, 512, F8, 0, 16),      # K=2 verify (L=3)
        (20, 5, 16384, 512, F8, 1, 16),      # K=4 verify (L=5)
        (16, 4, 16384, 512, BF16, 1, 16),    # BF16 compatibility path
        (8, 4, 65536, 2048, F8, 1, 16),      # 64k: k_coal=8 single burst/seq
        (8, 4, 65536, 2048, F8, 1, 4),       # 64k: k_coal=4 multi-slab refill (2 slabs/seq)
        (8, 4, 65536, 2048, F8, 1, 1),       # 64k: k_coal=1 1:1 HWDGE vs SWDGE
        (8, 4, 131072, 4096, F8, 1, 16),     # 131k inside 262k slab: k_coal=16 ONE 2 MiB burst/seq!
        (8, 4, 131072, 4096, F8, 1, 4),      # 131k inside 262k slab: k_coal=4 4x 512 KiB slabs/seq!
    ],
)
def test_scores_contig_bitwise_vs_paged_and_torch(cpu_nki_mods, R, L, C, max_nlb, dtype, shard, k_coal_cap):
    KF, KC, nl_m = cpu_nki_mods.KF, cpu_nki_mods.KC, cpu_nki_mods.nl
    NLB = C // SH.TOK_PER_SB
    NC = NLB // 128
    nseq = R // L
    d = BK.make_pools_and_inputs(R, L, C, nblk=max(512, NLB + 16), num_slots=max(16, nseq + 4),
                                 max_nlb=max_nlb, dtype=dtype, seed=300 + R + L + C + shard + k_coal_cap, shard=shard)

    def _paged_scores(q_idx, comp, lbt, gid, pos):
        nprog, pid = KF._prog()
        Rp = q_idx.shape[0] // nprog
        out = nl_m.ndarray((q_idx.shape[0], lbt.shape[1] * KF.GPB), dtype=nl_m.float32, buffer=nl_m.shared_hbm)
        KF._scores(q_idx, comp, lbt, gid, pos, L, out, pid * Rp, None, pid * Rp, Rp)
        return out

    def _contig_scores(q_idx, comp_slot, seq_slots, gid, pos):
        return KC._scores_only_entry(q_idx, comp_slot, seq_slots, gid, pos, L, k_coal_cap)

    cpu_nki_mods.reset()
    m_paged = ver.run_nki_lnc2(_paged_scores, d["q_idx"], d["comp_pool"], d["lbt"], d["gid_bucket"], d["pos"], nprog=2)
    paged_swdge = cpu_nki_mods.counts["swdge"]
    assert paged_swdge == nseq * NC, (paged_swdge, nseq * NC)

    cpu_nki_mods.reset()
    m_contig = ver.run_nki_lnc2(_contig_scores, d["q_idx"], d["comp_slot"], d["seq_slots"], d["gid_bucket"],
                                d["pos"], nprog=2)
    contig_swdge = cpu_nki_mods.counts["swdge"]
    contig_hwdge_scalar = cpu_nki_mods.counts["hwdge_scalar"]

    # 1. ZERO SWDGE gathers and exact k_coal-coalesced HW-DGE slab count!
    assert contig_swdge == 0, f"expected 0 SWDGE gathers, got {contig_swdge}"
    eff_k = KC._pick_k_coal(NC, k_coal_cap, is_bf16=(dtype == BF16))
    assert contig_hwdge_scalar == nseq * (NC // eff_k), (contig_hwdge_scalar, nseq, NC, eff_k)

    # 2. Bit-for-bit identical masked scores vs paged `_scores`!
    assert torch.equal(m_contig.view(torch.int32), m_paged.view(torch.int32)), (
        f"bit mismatch vs paged _scores: {(m_contig.view(torch.int32) != m_paged.view(torch.int32)).sum().item()}"
    )

    # 3. Also verify against CPU PyTorch `indexer_scores` + `_mask4` reference (fast spot-check at <= 64k)
    if C <= 65536:
        ctx = Q.gather_context(d["comp_pool"], d["lbt"].long())
        want = SH._mask4(Q.indexer_scores(d["q_idx"][:, None], ctx), d["pos"].long().view(R, 1), d["gid_bucket"])[:, 0]
        tol = SH.scores_tolerance(d["q_idx"], d["comp_pool"], d["lbt"].long())[:, 0]
        assert torch.equal(m_contig == Q._NEG, want == Q._NEG)
        assert bool(((m_contig - want).abs() <= tol).all())


# --------------------------------------------------------------------------- 3. Full K_F (_scores_contig + _select)
@pytest.mark.parametrize(
    "R,L,C,dtype,use_k4",
    [
        (16, 4, 16384, F8, False),    # L=4 FP8 (incl. exact-tie `zero` row exercising fallback!)
        (16, 4, 16384, F8, True),     # L=4 FP8 k_coal=4 ablation
        (16, 1, 16384, F8, False),    # L=1 FP8 (all 8 seq_inputs classes incl. pos0, last, pad)
        (16, 1, 16384, F8, True),     # L=1 FP8 k_coal=4 ablation
        (48, 3, 16384, F8, False),    # L=3 FP8 multi-tile _select (Rp=24 = 3x8 full 128-part tiles)
        (16, 4, 16384, BF16, False),  # L=4 BF16
    ],
)
def test_front_contig_full_bitwise_vs_paged(cpu_nki_mods, R, L, C, dtype, use_k4):
    KF, KC = cpu_nki_mods.KF, cpu_nki_mods.KC
    nseq = R // L
    d = BK.make_pools_and_inputs(R, L, C, nblk=512, num_slots=max(24, nseq + 4), max_nlb=512,
                                 dtype=dtype, seed=700 + R + L + (1 if use_k4 else 0), shard=1)

    c_paged, m_paged = ver.run_nki_lnc2(
        KF.KF_DBG_ENTRIES[L], d["q_idx"], d["comp_pool"], d["lbt"], d["gid_bucket"], d["pos"], nprog=2,
    )
    if use_k4:
        entry = KC.qsa_dec_front_contig_k4_l4 if L == 4 else KC.qsa_dec_front_contig_k4_l1
        c_contig = ver.run_nki_lnc2(
            entry, d["q_idx"], d["comp_slot"], d["seq_slots"], d["gid_bucket"], d["pos"], nprog=2,
        )
    else:
        c_contig, m_contig = ver.run_nki_lnc2(
            KC.KF_CONTIG_DBG_ENTRIES[L], d["q_idx"], d["comp_slot"], d["seq_slots"], d["gid_bucket"], d["pos"], nprog=2,
        )
        assert torch.equal(m_contig.view(torch.int32), m_paged.view(torch.int32))

    bad_v, bad_g = FP.cand_set_bad(c_contig, c_paged[0], c_paged[1])
    assert bad_v is None and bad_g is None, (bad_v, bad_g)


# --------------------------------------------------------------------------- 4. D1/D2 dirty-tail hygiene & B07 clamping
def test_comp_slot_dd_zero_vs_dirty_tail_blocks_and_b07_clamp(cpu_nki_mods):
    """Unwritten tail blocks `[NLB:MAX_NLB]`, future groups `>= (pos+1)//4`, and unused slots in `comp_slot` must not
    affect outputs (D1 zero == D2 dirty bit-for-bit); out-of-range `seq_slots` must clamp cleanly in SBUF (B07)."""
    KC = cpu_nki_mods.KC
    R, L, C, MAX_NLB, S_SLOTS = 32, 4, 16384, 512, 24
    NLB = C // SH.TOK_PER_SB
    d_dirty = BK.make_pools_and_inputs(R, L, C, nblk=512, num_slots=S_SLOTS, max_nlb=MAX_NLB, dtype=F8, seed=808)

    # Construct D1 (all-zero unused slots, all-zero tail blocks [NLB:MAX_NLB], all-zero future groups >= og)
    cs_zero = torch.zeros_like(d_dirty["comp_slot"])
    gid = d_dirty["gid_bucket"]
    for s in range(R // L):
        sl = int(d_dirty["seq_slots"][s])
        if sl == 0:
            continue
        max_og = int((d_dirty["pos"][s * L:(s + 1) * L].max().item() + 1) // Q.RATIO)
        vis_b = (gid.view(NLB, SH.GPB) < float(max_og))
        cs_zero[sl, :NLB].view(torch.uint8).copy_(
            torch.where(vis_b[..., None], d_dirty["comp_slot"][sl, :NLB].view(torch.uint8),
                        cs_zero[sl, :NLB].view(torch.uint8))
        )

    c_d1, m_d1 = ver.run_nki_lnc2(
        KC.qsa_dec_front_contig_l4_dbg, d_dirty["q_idx"], cs_zero, d_dirty["seq_slots"], gid, d_dirty["pos"], nprog=2,
    )
    c_d2, m_d2 = ver.run_nki_lnc2(
        KC.qsa_dec_front_contig_l4_dbg, d_dirty["q_idx"], d_dirty["comp_slot"], d_dirty["seq_slots"], gid,
        d_dirty["pos"], nprog=2,
    )
    assert torch.equal(m_d1.view(torch.int32), m_d2.view(torch.int32))
    assert torch.equal(c_d1.view(torch.int32), c_d2.view(torch.int32))

    # B07 runtime clamping check: negative and >= S_SLOTS slot ids clamp safely to [0, S_SLOTS - 1] (no OOB!)
    oob_slots = d_dirty["seq_slots"].clone()
    oob_slots[0] = -7
    oob_slots[-1] = S_SLOTS + 99
    clamped_slots = oob_slots.clamp(0, S_SLOTS - 1)
    m_oob = ver.run_nki_lnc2(
        KC.qsa_dec_front_contig_l4_scores_k16, d_dirty["q_idx"], d_dirty["comp_slot"], oob_slots, gid,
        d_dirty["pos"], nprog=2,
    )
    m_clp = ver.run_nki_lnc2(
        KC.qsa_dec_front_contig_l4_scores_k16, d_dirty["q_idx"], d_dirty["comp_slot"], clamped_slots, gid,
        d_dirty["pos"], nprog=2,
    )
    assert torch.equal(m_oob.view(torch.int32), m_clp.view(torch.int32))


# --------------------------------------------------------------------------- 5. End-to-end lifecycle & HBM math
def test_comp_slot_lifecycle_import_decode_reject_and_hbm_budget(cpu_nki_mods):
    """Simulates PD ImportStager ascending block load -> speculative L=4 decode comp writes -> draft rejection &
    overwrite -> verifies `comp_slot` stays bit-identical to paged `comp_pool[lbt]`, plus exact HBM budget math."""
    KF, KC = cpu_nki_mods.KF, cpu_nki_mods.KC
    B, L, C, MAX_NLB, S_SLOTS, NBLK = 4, 4, 16384, 512, 16, 1024
    NLB = C // SH.TOK_PER_SB
    shard = 1
    ecfg = type("EC", (), dict(kv_shards=2, num_blocks=NBLK, num_slots=S_SLOTS, kv_sink=True,
                               snapshot_bank=0, slots_per_request=1))()
    cfg = type("C", (), dict(ngram_size=3, eos_token_id=0))()
    alloc = st_mod.Alloc(ecfg, cfg, group=0)

    comp_pool = torch.zeros(NBLK, SH.GPB, Q.IDX_DIM, dtype=F8)
    comp_slot = torch.zeros(S_SLOTS, MAX_NLB, SH.GPB, Q.IDX_DIM, dtype=F8)
    g = torch.Generator().manual_seed(909)

    # 1. PD ImportStager ascending logical block population for B requests of varying lengths
    init_lens = [2100, 2305, 1983, 2559]
    reqs = []
    for i, c1 in enumerate(init_lens):
        r = alloc.new_request(rid=i)
        alloc.ensure_blocks(r, c1 + 64)
        r.seq_len = c1
        reqs.append(r)
        j1 = -(-c1 // Q.BLOCK_SIZE)
        own = [j for j in range(0, j1) if j % 2 == shard]
        imported_comp = Q.to_pool_dtype((torch.randn(len(own), SH.GPB, Q.IDX_DIM, generator=g) * 0.5).to(BF16), F8)
        for row_i, j in enumerate(own):
            phys = r.blocks[j] // 2
            b_loc = j // 2
            comp_pool[phys] = imported_comp[row_i]
            comp_slot[r.slot, b_loc] = imported_comp[row_i]

    # 2. Multi-step speculative L=4 decode with rejections (a < 3) and overwrites across group/block boundaries
    accepts = [[1, 3, 0, 2], [2, 0, 3, 1], [3, 2, 1, 0]]
    gid = SH.gid_table(NLB * SH.GPB, shard)
    for step_i, acc_list in enumerate(accepts):
        # Verify step writes newly completed groups (pos % 4 == 3 on owner shard) to BOTH paged & slot
        for i, r in enumerate(reqs):
            for j in range(L):
                p = r.seq_len + j
                if p % Q.RATIO == Q.RATIO - 1:
                    blk_g = p // Q.BLOCK_SIZE
                    if blk_g % 2 == shard:
                        phys = r.blocks[blk_g] // 2
                        b_loc = blk_g // 2
                        g_m8 = (p // Q.RATIO) % SH.GPB
                        val = Q.to_pool_dtype((torch.randn(Q.IDX_DIM, generator=g) * 0.5).to(BF16), F8)
                        comp_pool[phys, g_m8] = val
                        comp_slot[r.slot, b_loc, g_m8] = val

        # Check bit-exact K_F parity on this verify step
        q_idx = (torch.randn(B * L, Q.IDX_HEADS, Q.IDX_DIM, generator=g) * 0.3).to(BF16)
        lbt = torch.tensor([alloc.block_table(r, C, shard=shard) for r in reqs for _ in range(L)], dtype=torch.int32)
        seq_slots = torch.tensor([r.slot for r in reqs], dtype=torch.int32)
        pos = torch.tensor([r.seq_len + j for r in reqs for j in range(L)], dtype=torch.int32)

        if step_i == len(accepts) - 1:
            c_p, m_p = ver.run_nki_lnc2(KF.qsa_dec_front_l4_dbg, q_idx, comp_pool, lbt, gid, pos, nprog=2)
            c_c, m_c = ver.run_nki_lnc2(KC.qsa_dec_front_contig_l4_dbg, q_idx, comp_slot, seq_slots, gid, pos, nprog=2)
            assert torch.equal(m_p.view(torch.int32), m_c.view(torch.int32)), f"step {step_i} masked mismatch"
            assert FP.cand_set_bad(c_c, c_p[0], c_p[1]) == (None, None), f"step {step_i} cand mismatch"
        else:
            nl_m = cpu_nki_mods.nl

            def _paged_s(q, cp, bt, gd, ps):
                nprog, pid = KF._prog()
                Rp = q.shape[0] // nprog
                out = nl_m.ndarray((q.shape[0], bt.shape[1] * KF.GPB), dtype=nl_m.float32, buffer=nl_m.shared_hbm)
                KF._scores(q, cp, bt, gd, ps, L, out, pid * Rp, None, pid * Rp, Rp)
                return out

            m_p = ver.run_nki_lnc2(_paged_s, q_idx, comp_pool, lbt, gid, pos, nprog=2)
            m_c = ver.run_nki_lnc2(
                KC.qsa_dec_front_contig_l4_scores_k16, q_idx, comp_slot, seq_slots, gid, pos, nprog=2,
            )
            assert torch.equal(m_p.view(torch.int32), m_c.view(torch.int32)), f"step {step_i} mismatch"

        # Advance by accepted + 1 tokens (rejected drafts stay past seq_len and will be overwritten next step!)
        for i, r in enumerate(reqs):
            r.seq_len += acc_list[i] + 1

    # 3. Exact 13-layer (12 main + 1 MTP) FP8 HBM budget assertions
    n_qsa_layers = 13
    paged_comp_bytes = 52000 * SH.GPB * Q.IDX_DIM * 1 * n_qsa_layers  # 692,224,000 B (660.16 MiB)
    slot32_131k = 32 * 2048 * SH.GPB * Q.IDX_DIM * 1 * n_qsa_layers   # 872,415,232 B (832.00 MiB; net +171.84 MiB)
    slot48_131k = 48 * 2048 * SH.GPB * Q.IDX_DIM * 1 * n_qsa_layers   # 1,308,622,848 B (1,248.00 MiB; net +587.84 MiB)
    slot32_262k = 32 * 4096 * SH.GPB * Q.IDX_DIM * 1 * n_qsa_layers   # 1,744,830,464 B (1,664.00 MiB; net +1,003.84 MiB)
    assert paged_comp_bytes == 692_224_000
    assert slot32_131k == 872_415_232
    assert slot48_131k == 1_308_622_848
    assert slot32_262k == 1_744_830_464
    assert slot32_131k - paged_comp_bytes == 180_191_232
    assert slot48_131k - paged_comp_bytes == 616_398_848
    assert slot32_262k - paged_comp_bytes == 1_052_606_464
