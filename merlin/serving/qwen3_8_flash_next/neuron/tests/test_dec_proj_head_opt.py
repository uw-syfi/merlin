"""CPU tests for decode QSA projection fusion (Part A), the decode write kernel file's static guards (Part B), and
target LM head / sampling optimizations (Part C).

Covers:
  - Part A: HBM-neutral `prepare_qsa_weights` (0 extra bytes, idempotent, TP1/2/4/8/16), `qsa_and_indexer_project`
    vs separate `qsa_project` + `indexer_project` parity, prefill V2 separate `qsa_project` + `indexer_project`
    contiguous slice parity, `StateManager` compatibility, and qsa_decode_write "fused"'s `_decode_project_write`
    single-`lbt`-gather parity.
  - Part B: `qsa_decode_write_nki.py` AST SDK 2.33 guards (zero `oob_mode.skip`, zero `nc_n_gather`, zero `fori_loop`,
    the served B03 top-level entries).
  - Part C: `head.argmax_local_bf16` BF16-native exact tie parity, `sampling.local_topk_bf16` BF16-native multi-chunk
    (`16 x 3880` at TP4, `8 x 3880` at TP8) parity, `sampling.local_argmax_from_topk` exact lowest-id tie-break,
    `program.build_stages` stage graph & end-to-end execution for `sample_k > 0` (1 packed `int32` `all_gather`,
    zero redundant `argmax_local`), and `pd_geometry.check` on all 4 `AGENTX_PD16_200M_*` profiles.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import StateManager
from merlin.serving.qwen3_8_flash_next.neuron.ops import head as head_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_write as DW
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.neuron.ops import sampling as SP
from merlin.serving.qwen3_8_flash_next.service import pd_geometry
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


def _random_qsa_weights(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)

    def lin(o, i, scale=1.0):
        return (torch.randn(o, i, generator=g) * (scale / (i ** 0.5))).to(torch.bfloat16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    D, Hd = 2560, Q.HEAD_DIM
    return {
        "q_proj": lin(Q.NUM_HEADS * 2 * Hd, D),
        "k_proj": lin(Q.NUM_KV_HEADS * Hd, D),
        "v_proj": lin(Q.NUM_KV_HEADS * Hd, D),
        "o_proj": lin(D, Q.NUM_HEADS * Hd),
        "q_norm": ln(Hd),
        "k_norm": ln(Hd),
        "idx_qk": lin(Q.IDX_PROJ_ROWS, D),
        "idx_q_ln": ln(Q.IDX_DIM),
        "idx_k_ln": ln(Q.IDX_DIM),
    }


def _tensor_bytes(d: dict) -> int:
    return sum(v.numel() * v.element_size() for v in d.values() if isinstance(v, torch.Tensor))


# ============================================================================================= Part A
@pytest.mark.parametrize("tp,pad_heads", [(1, False), (2, False), (4, False), (8, False), (16, True)])
def test_prepare_qsa_weights_hbm_neutral_and_idempotent(tp, pad_heads):
    wf = _random_qsa_weights(seed=10 + tp)
    ws = Q.shard_qsa_weights(wf, rank=0, size=tp, pad_heads=pad_heads)
    wp = Q.prepare_qsa_weights(ws)
    assert _tensor_bytes(wp) == _tensor_bytes(ws), "prepare_qsa_weights must be strictly HBM-neutral"
    for dropped in ("q_proj", "k_proj", "v_proj", "idx_qk"):
        assert dropped not in wp
    assert "qkv_idx_proj" in wp and wp["qkv_idx_proj"].is_contiguous()
    # Contiguous idx_qk tail matches original bit-for-bit (preserves QSA prefill V2 M=512 schedule)
    idx_slice = wp["qkv_idx_proj"][-Q.IDX_PROJ_ROWS:]
    assert idx_slice.is_contiguous() and torch.equal(idx_slice, ws["idx_qk"])
    q_half, kv_rows, idx_rows = Q.qkv_idx_splits(wp)
    assert q_half == ws["q_proj"].shape[0] // 2
    assert kv_rows == ws["k_proj"].shape[0]
    assert idx_rows == Q.IDX_PROJ_ROWS
    # Idempotent
    wp2 = Q.prepare_qsa_weights(wp)
    assert torch.equal(wp2["qkv_idx_proj"], wp["qkv_idx_proj"])


@pytest.mark.parametrize("tp,N", [(1, 16), (2, 24), (4, 64), (8, 48)])
def test_fused_qsa_and_indexer_project_parity(tp, N):
    wf = _random_qsa_weights(seed=20 + tp)
    ws = Q.shard_qsa_weights(wf, rank=tp - 1, size=tp)
    wp = Q.prepare_qsa_weights(ws)
    g = torch.Generator().manual_seed(30 + N)
    x = (torch.randn(N, 2560, generator=g) * 0.5).to(torch.bfloat16)
    tab = Q.make_rope_table(4096)
    pos = torch.randint(0, 4000, (N,), generator=g)
    cos, sin = Q.rope_lookup(tab, pos)

    # Separate baseline (unpacked weights)
    q0, k0, v0, g0 = Q.qsa_project(x, ws, cos, sin)
    qi0, rk0 = Q.indexer_project(x, ws, cos, sin)

    # Fused call on packed weights
    q1, k1, v1, g1, qi1, rk1 = Q.qsa_and_indexer_project(x, wp, cos, sin)
    for name, a, b in (("q", q1, q0), ("k", k1, k0), ("v", v1, v0), ("gate", g1, g0),
                       ("q_idx", qi1, qi0), ("raw_k", rk1, rk0)):
        assert a.shape == b.shape and a.dtype == b.dtype, (name, a.shape, b.shape)
        torch.testing.assert_close(a.float(), b.float(), atol=2e-2, rtol=1e-2)

    # Separate qsa_project / indexer_project on packed weights (prefill V2 calling pattern)
    q2, k2, v2, g2 = Q.qsa_project(x, wp, cos, sin)
    qi2, rk2 = Q.indexer_project(x, wp, cos, sin)
    assert torch.equal(qi2, qi0) and torch.equal(rk2, rk0)
    for a, b in ((q2, q0), (k2, k0), (v2, v0), (g2, g0)):
        torch.testing.assert_close(a.float(), b.float(), atol=2e-2, rtol=1e-2)

    # Fallback when weight dict has no qkv_idx_proj
    q3, k3, v3, g3, qi3, rk3 = Q.qsa_and_indexer_project(x, ws, cos, sin)
    for a, b in ((q3, q0), (k3, k0), (v3, v0), (g3, g0), (qi3, qi0), (rk3, rk0)):
        assert torch.equal(a, b)


def test_state_manager_accepts_packed_and_unpacked_qsa_weights():
    cfg, _ = pd_geometry.text_config()
    ecfg = EngineConfig(**PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs())
    ecfg.layers = (3,)
    ecfg.num_blocks = 32
    ecfg.num_slots = 8
    ws = Q.shard_qsa_weights(_random_qsa_weights(seed=5), rank=0, size=4)
    wp = Q.prepare_qsa_weights(ws)
    st_u = StateManager(ecfg, cfg, {"layers": {3: {"kind": "qsa", "qsa": ws}}}, torch.device("meta"))
    st_p = StateManager(ecfg, cfg, {"layers": {3: {"kind": "qsa", "qsa": wp}}}, torch.device("meta"))
    for k in ("k", "v", "raw", "comp"):
        assert st_u.pools["qsa_cache.L3"][k].shape == st_p.pools["qsa_cache.L3"][k].shape
        assert st_u.pools["qsa_cache.L3"][k].dtype == st_p.pools["qsa_cache.L3"][k].dtype


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, Q.FP8])
def test_sharded_decode_project_write_parity(kv_dtype):
    """Single-lbt-gather `_decode_project_write` (packed weights) matches reference `_project_write` on all valid blocks."""
    SH.configure(2, sink=True)
    try:
        wf = _random_qsa_weights(seed=41)
        tab = Q.make_rope_table(4096)
        nblk, ring = 128, 8
        B, L = 8, 4  # R = 32 verify rows (MTP K=3)
        R = B * L
        NLB = 32
        g = torch.Generator().manual_seed(42)
        x = (torch.randn(R, 2560, generator=g) * 0.5).to(torch.bfloat16)

        # Build sequence-major block tables & positions covering group completions (pos % 4 == 3),
        # mid-group tokens, block boundaries (pos = 31 -> 32), pos = 0, and padded SINK rows.
        lbt = torch.ones(R, NLB, dtype=torch.int32)  # SINK = 1
        pos = torch.zeros(R, dtype=torch.int64)
        base_pos = [0, 2, 5, 29, 31, 61, 127, 0]
        for b in range(B):
            if b == B - 1:  # padded SINK request
                continue
            row = torch.arange(2 + b * 8, 2 + b * 8 + NLB, dtype=torch.int32) % (nblk - 2) + 2
            for j in range(L):
                lbt[b * L + j] = row
                pos[b * L + j] = base_pos[b] + j

        for shard in (0, 1):
            ws = Q.shard_qsa_weights(wf, rank=shard, size=4)
            wp = Q.prepare_qsa_weights(ws)
            raw_init = (torch.randn(nblk, ring, Q.IDX_DIM, generator=g) * 0.7).to(torch.bfloat16)
            c_ref = Q.new_cache(nblk, 1, dtype=kv_dtype, ring=ring, comp_dtype=kv_dtype)
            c_ref["raw"].copy_(raw_init)
            c_new = {k: v.clone() for k, v in c_ref.items()}
            sh_t = torch.tensor([shard], dtype=torch.int64)

            # Reference: original separate projections + local_token_slots + compress_write
            cos, sin = Q.rope_lookup(tab, pos)
            q_r, k_r, v_r, g_r = Q.qsa_project(x, ws, cos, sin)
            qi_r, rk_r = Q.indexer_project(x, ws, cos, sin)
            sl_r, _ = SH.local_token_slots(lbt, pos.view(R, 1), sh_t, None)
            Q.cache_write(c_ref["k"], sl_r, k_r, Q.KV_K_SCALE)
            Q.cache_write(c_ref["v"], sl_r, v_r, Q.KV_V_SCALE)
            g_first = ((pos + 1) // Q.RATIO - 1).clamp_min(0)
            SH.compress_write(c_ref, ws, tab, lbt, sh_t, pos.view(R, 1), rk_r, g_first, 1, pos + 1)

            # qsa_decode_write "fused"'s decode path via _project_write (CPU: _decode_slots + fused proj)
            q_n, g_n, qi_n = SH._project_write(
                x, wp, c_new, tab, pos, pos.view(R, 1), lbt, sh_t, None, g_first, 1, pos + 1, write_impl="fused"
            )
            torch.testing.assert_close(q_n.float(), q_r.float(), atol=2e-2, rtol=1e-2)
            torch.testing.assert_close(g_n.float(), g_r.float(), atol=2e-2, rtol=1e-2)
            torch.testing.assert_close(qi_n.float(), qi_r.float(), atol=2e-2, rtol=1e-2)

            # Non-sink blocks [2:] must match reference on all 4 pools (1 FP8 ULP = 12.5% when GEMM rounding flips a boundary)
            for name in ("k", "v", "raw", "comp"):
                a = c_new[name][2:].float()
                b = c_ref[name][2:].float()
                if kv_dtype == Q.FP8 and name != "raw":
                    torch.testing.assert_close(a, b, atol=0.25, rtol=0.15)
                else:
                    torch.testing.assert_close(a, b, atol=2e-2, rtol=2e-2)
                # Verify untouched NULL block [0] stays strictly zero (except seeded raw)
                if name != "raw":
                    assert torch.equal(c_new[name][0].float(), torch.zeros_like(c_new[name][0].float()))

            # Also verify bit-exact pool equality when both use the exact same unpacked weights `ws`
            c_ref2 = Q.new_cache(nblk, 1, dtype=kv_dtype, ring=ring, comp_dtype=kv_dtype)
            c_ref2["raw"].copy_(raw_init)
            c_new2 = {k: v.clone() for k, v in c_ref2.items()}
            sl_r, _ = SH.local_token_slots(lbt, pos.view(R, 1), sh_t, None)
            Q.cache_write(c_ref2["k"], sl_r, k_r, Q.KV_K_SCALE)
            Q.cache_write(c_ref2["v"], sl_r, v_r, Q.KV_V_SCALE)
            SH.compress_write(c_ref2, ws, tab, lbt, sh_t, pos.view(R, 1), rk_r, g_first, 1, pos + 1)
            q_u, g_u, qi_u = SH._project_write(
                x, ws, c_new2, tab, pos, pos.view(R, 1), lbt, sh_t, None, g_first, 1, pos + 1
            )
            assert torch.equal(q_u, q_r) and torch.equal(g_u, g_r) and torch.equal(qi_u, qi_r)
            for name in ("k", "v", "raw", "comp"):
                assert torch.equal(c_new2[name][2:].float(), c_ref2[name][2:].float()), (shard, name)
    finally:
        SH.configure(4, sink=False)


# ============================================================================================= Part B
def test_decode_write_nki_ast_invariants():
    src_path = Path(__file__).resolve().parents[1] / "ops" / "qsa_decode_write_nki.py"
    src = src_path.read_text()
    tree = ast.parse(src)

    # Zero forbidden SDK 2.33 constructs (AST attribute check so docstrings can document invariants)
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "skip" not in attrs
    assert "nc_n_gather" not in attrs
    assert "fori_loop" not in attrs

    # The served B03 top-level entry defs (qsa_decode_write "fused": `qsa_decode_write.ENTRIES`)
    top_defs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    expected = {f"qsa_dec_{n.replace('post_', 'post_proj_write_')}" for n in DW.ENTRIES}
    assert len(expected) == 4 and expected <= top_defs, expected - top_defs


# ============================================================================================= Part C
def test_argmax_local_bf16_exact_with_ties():
    g = torch.Generator().manual_seed(101)
    lg = (torch.randn(16, 62080, generator=g) * 3.0).to(torch.bfloat16)
    lg[0, 100] = lg[0, 9000] = lg[0, 50000] = 50.0  # exact ties -> lowest index 100
    lg[1, :] = torch.tensor(-0.0, dtype=torch.bfloat16)
    lg[1, 7] = torch.tensor(0.0, dtype=torch.bfloat16)
    vs = torch.tensor([62080], dtype=torch.int32)
    v_got, i_got = head_ops.argmax_local_bf16(lg, vs)
    v_ref, i_ref = torch.max(lg.float(), dim=-1)
    assert v_got.dtype == torch.float32 and i_got.dtype == torch.int32
    assert torch.equal(v_got, v_ref)
    assert torch.equal(i_got, i_ref.to(torch.int32) + vs)
    assert int(i_got[0]) == 62080 + 100
    v_main, i_main = head_ops.argmax_local_torch(lg, vs)  # main's fp32 form: same values and ids
    assert torch.equal(v_got, v_main) and torch.equal(i_got, i_main)


@pytest.mark.parametrize("tp,k", [(4, 20), (4, 64), (8, 64)])
def test_local_topk_chunks_bf16_and_argmax_from_topk(tp, k):
    vl = head_ops.VOCAB // tp
    assert SP._topk_chunks(vl, k, 4096) == (16 if tp == 4 else 8)
    assert vl // SP._topk_chunks(vl, k, 4096) == 3880

    g = torch.Generator().manual_seed(202 + tp + k)
    lg = (torch.randn(8, head_ops.VOCAB, generator=g) * 3.0).to(torch.bfloat16)
    # Cross-shard & intra-shard exact ties at the maximum
    lg[1, 100] = lg[1, 9000] = lg[1, vl + 50] = lg[1, 2 * vl + 7] = 60.0
    lg[2, vl + 4000] = lg[2, vl + 5] = 55.0

    # local_topk_bf16 at two chunk widths (the served 2048 and 4096), and main's local_topk (fp32, two halves)
    for topk_fn in (lambda lo, kk, st: SP.local_topk_bf16(lo, kk, st, 4096), SP.local_topk_bf16, SP.local_topk):
        tvs, tis = [], []
        for r in range(tp):
            loc = lg[:, r * vl : (r + 1) * vl]
            start = torch.tensor([r * vl], dtype=torch.int32)
            tv, ti = topk_fn(loc, k, start)
            assert tv.dtype == torch.float32 and ti.dtype == torch.int32
            assert tv.shape == (8, k) and ti.shape == (8, k)
            tvs.append(tv)
            tis.append(ti)
        cand_v = torch.stack(tvs).permute(1, 0, 2).reshape(8, -1)
        cand_i = torch.stack(tis).permute(1, 0, 2).reshape(8, -1)
        max_v, greedy_ids = SP.local_argmax_from_topk(cand_v, cand_i)
        ref_v, ref_i = torch.max(lg.float(), dim=-1)
        assert torch.equal(max_v, ref_v)
        assert torch.equal(greedy_ids.long(), ref_i)
        assert int(greedy_ids[1]) == 100
        assert int(greedy_ids[2]) == vl + 5
        # Every global top-k token is present in the union of shard candidates
        for row in range(8):
            want_k = set(torch.topk(lg[row].float(), k).indices.tolist())
            got_cand = set(cand_i[row].tolist())
            assert want_k <= got_cand


def test_program_head_sample_k_packed_ag_and_e2e_parity(monkeypatch):
    cfg, _ = pd_geometry.text_config()
    w_meta = pd_geometry.meta_weights(EngineConfig(**PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs()), cfg)
    w_meta["layers"] = {0: w_meta["layers"][0]}

    # Target head with sample_k=20: NO max_v/max_i, ONE packed all_top collective
    ecfg_s = EngineConfig(**PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"].engine_kwargs())
    ecfg_s.layers = (0,)
    SH.configure(2, sink=True)
    try:
        st_s = prog.build_stages(ecfg_s, cfg, w_meta, "decode", L=4)
        st_m = prog.build_mtp_stages(ecfg_s, cfg, w_meta, "mtp_decode")
    finally:
        SH.configure(4, sink=False)
    lm_s = next(s for s in st_s if s.name == "lm_head")
    ag_s = next(s for s in st_s if s.name == "lm_head.ag")
    cb_s = next(s for s in st_s if s.name == "argmax_combine")
    assert lm_s.writes == ("top_v", "top_i")
    assert ag_s.reads == ("top_v", "top_i") and ag_s.writes == ("all_top",)
    assert cb_s.reads == ("all_top", "samp")

    # MTP draft head stays greedy (sample_k = 0)
    lm_m = next(s for s in st_m if s.name == "mtp.next_ids.lm_head")
    ag_m = next(s for s in st_m if s.name == "mtp.next_ids.lm_head.ag")
    assert lm_m.writes == ("mtp.next_ids.max_v", "mtp.next_ids.max_i")
    assert ag_m.writes == ("mtp.next_ids.all_v", "mtp.next_ids.all_i")

    # End-to-end execution of the built lm_head + lm_head.ag + argmax_combine stages across 4 TP ranks
    tp, vl, N, H, K = 4, 8192, 6, 64, ecfg_s.sample_k
    g = torch.Generator().manual_seed(303)
    x = (torch.randn(N, H, generator=g) * 0.5).to(torch.bfloat16)
    w_full = (torch.randn(tp * vl, H, generator=g) * 0.25).to(torch.bfloat16)
    # Build exact full logits from per-shard F.linear (compact H=64, Vl=8192 -> exercises multi-chunk topk cleanly)
    w_shards = [w_full[r * vl : (r + 1) * vl].contiguous() for r in range(tp)]
    samp = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],       # greedy
        [0.0, 20.0, 0.95, 0.5],     # greedy
        [1.0, 1.0, 1.0, 0.5],       # top_k=1 == greedy
        [1.0, 20.0, 0.95, 0.123],   # sampled
        [0.7, 10.0, 0.9, 0.876],    # sampled
        [1.2, 20.0, 1.0, 0.456],    # sampled
    ], dtype=torch.float32)

    # Run lm_head stage on each rank
    envs = []
    packs = []
    for r in range(tp):
        env = {
            "sample": x,
            "w.head": {"lm_head": w_shards[r], "vocab_start": torch.tensor([r * vl], dtype=torch.int32)},
            "samp": samp,
        }
        lm_s.fn(env)
        envs.append(env)
        packs.append(torch.stack([env["top_v"].contiguous().view(torch.int32), env["top_i"].to(torch.int32)], dim=0))

    # Simulate TP all_gather of packed int32 [tp, 2, N, K]
    gathered = torch.stack(packs, dim=0)
    monkeypatch.setattr(prog, "_all_gather", lambda t, scope="tp": gathered)
    ag_s.fn(envs[0])
    cb_s.fn(envs[0])
    got_ids = envs[0]["next_ids.local"]

    # Reference via separate argmax_local_bf16 + local_topk_bf16 + argmax_combine + sample_rows
    vs, is_, tvs, tis = [], [], [], []
    for r in range(tp):
        lg_r = torch.nn.functional.linear(x, w_shards[r])
        st_r = torch.tensor([r * vl], dtype=torch.int32)
        v_, i_ = head_ops.argmax_local_bf16(lg_r, st_r)
        tv_, ti_ = SP.local_topk_bf16(lg_r, K, st_r)
        vs.append(v_), is_.append(i_), tvs.append(tv_), tis.append(ti_)
    greedy_ref = head_ops.argmax_combine(torch.stack(vs), torch.stack(is_))
    cv_ref = torch.stack(tvs).permute(1, 0, 2).reshape(N, -1)
    ci_ref = torch.stack(tis).permute(1, 0, 2).reshape(N, -1)
    want_ids = SP.sample_rows(cv_ref, ci_ref, samp, greedy_ref, K)
    assert torch.equal(got_ids, want_ids)
    assert torch.equal(got_ids[:3], greedy_ref[:3])


@pytest.mark.parametrize(
    "profile_name",
    ["AGENTX_PD16_200M_B16_K2", "AGENTX_PD16_200M_B16_K3", "AGENTX_PD16_200M_B24_K2", "AGENTX_PD16_200M_B24_K3"],
)
def test_pd_geometry_all_200m_profiles(profile_name):
    res = pd_geometry.check(profile_name)
    assert res["status"] == "pass", res
    assert res["diff"] == [], res["diff"]
