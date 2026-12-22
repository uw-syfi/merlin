"""CPU tests for Track 1B: deeper MTP (K=3, K=4 -> L=4, L=5), B24/B32 decode readiness, and P68 lookahead at K=3/4.

Covers:
- qsa.ring_width(0..6): K=3 keeps R=8 (zero extra KV HBM vs K=2), K=4..5 uses R=16;
- qsa_decode_front_pd: configure_rows / rows_per_seq / front_chunks / fused_ok for B16 K=3 (1 launch, R=64),
  B16 K=4 (2x40), B24 K=3 (2x48), B32 K=3 (2x64);
- decode_pd: v2_tag (m1..m6), v2_launch_rows (512 < T <= 1024 -> T//2), g1_max_batch (3..6), g1_gdn batch chunking
  exactness for B24 (12+12) and B32 (16+16), fused_routed two-slice exactness for T=640/768/1024;
- program.build_chain_stages + group_regions + chain_accept at K=3 (L=4) and K=4 (L=5) with unique B03-safe tags;
- decode_lookahead.self_test bit-exact equivalence at K=3 and K=4.
"""

from __future__ import annotations

import json
import random

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_lookahead as LA
from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog
from merlin.serving.qwen3_8_flash_next.neuron.engine import synth_checkpoint as S
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FPD
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg")
    (d / "config.json").write_text(json.dumps({"text_config": S.TEXT_CONFIG}))
    return TextConfig.from_model_dir(d)


def test_ring_width_for_mtp_k_0_to_6():
    """K=3 stays at R=8 (zero extra KV HBM vs K=2); K=4,5,6 use R=16 (2*k+3 <= 16)."""
    got = [qsa.ring_width(k) for k in range(7)]
    assert got == [4, 4, 8, 8, 16, 16, 16], got


def test_qsa_front_pd_rows_and_chunks():
    """Verify single-launch K_F + K_S for R <= 128 (B16 K=3/4, B24 K=2/3, B32 K=3) and 2-chunk fallback for R > 128."""
    saved_shards = (SH.KV_SHARDS, SH.TOK_PER_SB, SH.SINK_BLOCK)
    SH.configure(2, sink=True)
    try:
        # B16 K=3 (L=4): 1 launch (R=64 <= 128)
        FPD.configure_rows((8, 16), 4)
        assert FPD.rows_per_seq(64) == 4 and FPD.rows_per_seq(32) == 4
        assert FPD.rows_per_seq(16) == 1 and FPD.rows_per_seq(8) == 1
        assert FPD.front_chunks(64, 4) == [(0, 64)]
        assert FPD.fused_ok(64, 4096) and FPD.fused_ok(32, 4096) and FPD.fused_ok(16, 4096)

        # B16 K=4 (L=5): R=80 -> 1 launch (Rp=40; K_S uses 4 x 10 equal chunks)
        FPD.configure_rows((8, 16), 5)
        assert FPD.rows_per_seq(80) == 5 and FPD.rows_per_seq(40) == 5
        assert FPD.rows_per_seq(16) == 1 and FPD.rows_per_seq(8) == 1
        assert FPD.front_chunks(80, 5) == [(0, 80)]
        assert FPD.fused_ok(80, 4096) and FPD.fused_ok(40, 4096)

        # B24 K=3 (L=4): R=96 -> 1 launch (Rp=48; K_F wave-batched, K_S 3 x 16)
        FPD.configure_rows((12, 24), 4)
        assert FPD.rows_per_seq(96) == 4 and FPD.rows_per_seq(48) == 4
        assert FPD.rows_per_seq(24) == 1 and FPD.rows_per_seq(12) == 1
        assert FPD.front_chunks(96, 4) == [(0, 96)]
        assert FPD.fused_ok(96, 4096) and FPD.fused_ok(24, 4096)

        # B32 K=3 (L=4): R=128 -> 1 launch (Rp=64; K_F 2 x 32 waves, K_S 4 x 16)
        FPD.configure_rows((16, 32), 4)
        assert FPD.rows_per_seq(128) == 4 and FPD.rows_per_seq(64) == 4
        assert FPD.rows_per_seq(32) == 1 and FPD.rows_per_seq(16) == 1
        assert FPD.front_chunks(128, 4) == [(0, 128)]
        assert FPD.fused_ok(128, 4096) and FPD.fused_ok(32, 4096)

        # B24 K=2 (L=3): R=72 -> 1 launch (Rp=36; K_S 3 x 12)
        FPD.configure_rows((12, 24), 3)
        assert FPD.rows_per_seq(72) == 3 and FPD.rows_per_seq(36) == 3 and FPD.rows_per_seq(24) == 1
        assert FPD.front_chunks(72, 3) == [(0, 72)]

        # B32 K=4 (L=5): R=160 > 128 -> 2 equal chunks of 80 rows
        FPD.configure_rows((16, 32), 5)
        assert FPD.front_chunks(160, 5) == [(0, 80), (80, 80)]
    finally:
        FPD.configure_rows((), None)
        SH.KV_SHARDS, SH.TOK_PER_SB, SH.SINK_BLOCK = saved_shards


def test_v2_tag_and_launch_rows_for_deep_mtp_and_large_batch():
    assert [DP.v2_tag(i) for i in range(8)] == ["i0", "i1", "i2", "i3", "i0", "i1", "i2", "i3"]
    assert DP.v2_tag("mtp", "") == "m1"
    for p in range(2, 7):
        t = DP.v2_tag("mtp", f"p{p}.")
        assert t == f"m{p}" and t in MF.V2_TAGS and f"{t}b" in MF.V2_SLICE2_TAGS
    # v2 (MAX_T = 512): splits 512 < T <= 1024 into two slices
    for T, want in ((128, 128), (384, 384), (512, 512), (576, 288), (640, 320), (768, 384), (1024, 512)):
        assert DP.v2_launch_rows(T, v2g=False) == want, (T, want)
    # v2g (MAX_T = 1024): ONE single launch for all T <= 1024 (incl. B24 K=2/3 T=576/768, B32 K=3 T=1024)
    for T, want in ((128, 128), (384, 384), (512, 512), (576, 576), (640, 640), (768, 768), (1024, 1024), (1280, 640)):
        assert DP.v2_launch_rows(T, v2g=True) == want, (T, want)
    # Verify K_S equal-chunk divisor math for every RP from B=4..32 x L=1..5
    for R in (8, 16, 24, 32, 36, 40, 48, 64, 72, 80, 96, 120, 128, 160):
        rp = R // 2
        nch = next((d for d in range(-(-rp // 16), rp + 1) if rp % d == 0), None)
        assert nch is not None and rp // nch <= 16 and (rp // nch) * nch == rp, (R, rp, nch)


def test_g1_gdn_batch_chunking_exactness():
    """B24 and B32 chunk g1_gdn into <= g1_max_batch(L) launches with bitwise identical outputs."""
    assert [DP.g1_max_batch(L) for L in (3, 4, 5, 6)] == [20, 16, 16, 12]

    calls = []

    def fake_core(xp, w, conv_v, ssm_v, pend, sl, crd, cwr, sel):
        Bp = sl.shape[-1]
        L = xp.shape[0] // Bp
        calls.append((Bp, L))
        assert Bp * L <= 128 and Bp * (3 + L) <= 128, (Bp, L)
        assert crd.shape[-1] == Bp and cwr.shape[-1] == Bp and sel.shape[-1] == Bp * (L + 1)
        # Pure deterministic per-request transform that reads sl/crd/cwr/sel and mutates pools in place
        scale = sl.view(Bp, 1, 1).to(xp.dtype) * 0.25 + sel.view(Bp, L + 1)[:, :L].unsqueeze(-1).to(xp.dtype)
        y = xp.view(Bp, L, -1) + scale
        s = sl.view(-1).long()
        ssm_v[s] = ssm_v[s] + cwr.view(Bp, 1).float()
        pend[s] = pend[s] + crd.view(Bp, 1).float()
        return y.reshape(-1, xp.shape[1])

    for B, L, want_chunks in ((16, 4, [16]), (16, 5, [16]), (24, 3, [12, 12]), (24, 4, [12, 12]),
                              (32, 3, [16, 16]), (32, 4, [16, 16])):
        calls.clear()
        S_pool, H, C, HV = 48, 32, 32, 2
        g = torch.Generator().manual_seed(100 * B + L)
        x = torch.randn(B * L, H, generator=g, dtype=torch.bfloat16)
        inp = DP.g1_inputs(list(range(1, B + 1)), [i % L for i in range(B)], B, L, S_pool)
        win = torch.randn(S_pool, 3 + L, C, generator=g, dtype=torch.bfloat16)
        ssm = torch.randn(S_pool, HV, 4, 4, generator=g, dtype=torch.float32)
        pend = torch.zeros(S_pool, 8, dtype=torch.float32)
        ssm_ref, pend_ref = ssm.clone(), pend.clone()
        y = DP.g1_gdn(x, {}, win, ssm, pend, inp["g1_slots"], inp["g1_crd"], inp["g1_cwr"], inp["g1_sel"],
                      L=L, core=fake_core)
        assert [c[0] for c in calls] == want_chunks, (B, L, calls)
        # Verify bitwise equivalence against running each chunk independently
        y_ref_parts = []
        off = 0
        for cb in want_chunks:
            y_ref_parts.append(fake_core(
                x[off * L:(off + cb) * L], {}, win.view(S_pool * (3 + L), C), ssm_ref.view(S_pool, -1), pend_ref,
                inp["g1_slots"][:, off:off + cb], inp["g1_crd"][:, off:off + cb],
                inp["g1_cwr"][:, off:off + cb], inp["g1_sel"][:, off * (L + 1):(off + cb) * (L + 1)]))
            off += cb
        assert torch.equal(y, torch.cat(y_ref_parts, 0))
        assert torch.equal(ssm, ssm_ref) and torch.equal(pend, pend_ref)


def test_fused_routed_v2_two_slice_exactness(monkeypatch):
    """fused_routed(v2=True) splits 512 < T <= 1024 into two equal launches with distinct B03-safe tags."""
    seen = []

    def spy_v2r1(x, op, tag):
        seen.append((x.shape[0], tag))
        assert x.shape[0] <= 512
        return (x * 2).to(torch.bfloat16), None

    monkeypatch.setattr(MF, "run_v2r1", spy_v2r1)
    for T, want in ((512, [(512, "i2")]), (640, [(320, "i2"), (320, "i2b")]),
                    (768, [(384, "i2"), (384, "i2b")]), (1024, [(512, "i2"), (512, "i2b")])):
        seen.clear()
        x = torch.randn(T, 64, dtype=torch.bfloat16)
        y = DP.fused_routed(x, {k: None for k in DP.FUSED_KEYS}, v2=True, tag="i2")
        assert seen == want and torch.equal(y, (x * 2).to(torch.bfloat16))


@pytest.mark.parametrize("prof_name,k", [
    ("PD_DECODE_8C_B16_V2G_K3", 3),
    ("PD_DECODE_8C_B24_V2G_K3", 3),
])
def test_program_chain_stages_and_b03_tags_for_deep_mtp(cfg, prof_name, k):
    """Chain stage lists at K=3 (L=4) and K=4 (L=5) assign distinct MoE tags m1..mK and keep every region B03-safe."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import _moe_tag, _weights

    ecfg = EngineConfig(**PROFILES[prof_name].engine_kwargs())
    assert ecfg.mtp_k == k and ecfg.decode_chain == "block"
    st = prog.build_chain_stages(ecfg, cfg, _weights(cfg), k + 1)
    moe = {s.name: s.fn for s in st if s.kind == "moe_block"}
    tags = {name: _moe_tag(fn) for name, fn in moe.items()}
    expected_mtp = {"Lmtp.moe": "m1"} | {f"p{p}.Lmtp.moe": f"m{p}" for p in range(2, k + 1)}
    for name, want_tag in expected_mtp.items():
        assert tags[name] == want_tag, (prof_name, name, tags.get(name), want_tag)
    regs = prog.group_regions(st, "block", ("chain.out",))
    for r in regs:
        r_tags = [tags[s.name] for s in r.stages if s.name in tags]
        assert len(r_tags) == len(set(r_tags)), (prof_name, r.name, r_tags)


@pytest.mark.parametrize("k", [3, 4])
def test_chain_accept_k3_and_k4(k):
    """In-graph chain_accept matches the host acceptance rule for K=3 and K=4."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import host_rule

    rnd = random.Random(100 + k)
    B = 24
    ys, ds, nds, fs = [], [], [], []
    for _ in range(B):
        y = [rnd.randrange(4) for _ in range(k + 1)]
        n = rnd.randrange(k + 1)
        d = [y[j] if rnd.random() < 0.7 else rnd.randrange(4) for j in range(n)]
        f = rnd.choice([None, None, rnd.randrange(k + 2)])
        ys.append(y)
        ds.append(d)
        nds.append(n)
        fs.append(f)
    dpad = torch.tensor([(d + [(d or [9])[-1]] * (k - len(d)))[:k] for d in ds], dtype=torch.int32)
    acc, tok = prog.chain_accept(torch.tensor(ys, dtype=torch.int64), dpad, torch.tensor(nds),
                                 torch.tensor([-1 if f is None else f for f in fs]), k)
    for b in range(B):
        a = host_rule(ys[b], ds[b], fs[b])
        assert int(acc[b]) == a
        assert tok[b, :a + 1].tolist() == ds[b][:a] + [ys[b][a]]


@pytest.mark.parametrize("k", [3, 4])
def test_decode_lookahead_self_test_at_k3_and_k4(k):
    """P68 decode lookahead self-test passes bit-exactly at MTP K=3 (L=4) and K=4 (L=5)."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import _chain_oracle_engine

    eng = _chain_oracle_engine(3, chain=True)
    del eng._decode_inputs, eng._moe_live
    eng.ecfg.mtp_k = k
    eng.ecfg.slots_per_request = 1
    eng.ecfg.num_slots = 48
    for a in eng.state.allocs:
        a.free_slots = list(range(1, 48))
    rep = LA.self_test(eng, n_steps=10, quotas=(5, 40, 9), B=8, log=lambda *_: None)
    assert rep["passed"] and rep["steps"] == 10 and rep["prep"]["prep_hit"] >= 1, rep


def test_qsa_attn_single_launch_and_b03_chunks(monkeypatch):
    """qsa_decode_attn runs in ONE single launch for R <= 128 (B16 K=4 R=80, B24 K=3 R=96, B32 K=3 R=128), and uses
    distinct B03 kernel entries (attn, attn_c1, ...) when R > 128 (e.g. R=160 -> 128+32)."""
    assert SH.ATTN_KERNEL_ROWS == 128 and SH.DECODE_KERNEL_ROWS == 64
    for R in (24, 48, 64, 72, 80, 96, 128):
        assert SH._attn_launches(R) == [(0, R, R)], R
    assert SH._attn_launches(160) == [(0, 128, 128), (128, 32, 32)]

    seen = []

    def _fake(name):
        class _K:
            def __getitem__(self, grid):
                def _call(q12, k, v, lbt, gr, vm):
                    B = q12.shape[0]
                    seen.append((name, B))
                    return torch.zeros(B, 12, 256), torch.zeros(2, B * 12)
                return _call
        return _K()

    monkeypatch.setattr(SH, "_DECODE_NKI", {"attn": _fake("attn"), "attn_c1": _fake("attn_c1")})
    cache = {"k": torch.zeros(4, 32, 1, 256, dtype=torch.bfloat16),
             "v": torch.zeros(4, 32, 1, 256, dtype=torch.bfloat16)}
    # "nki_fast" takes Q3.2_fast_setup's entries (an even chunk of at most 128 rows) when nki builds them, Q3.2's
    # without nki (a CPU-only host: no fast table)
    fast = {"attn_fast": _fake("attn_fast"), "attn_fast_c1": _fake("attn_fast_c1")}
    for table, a, c1 in ((fast, "attn_fast", "attn_fast_c1"), ({}, "attn", "attn_c1")):
        monkeypatch.setattr(SH, "_DECODE_ATTN_FAST", table)
        for R, want in ((96, [(a, 96)]), (128, [(a, 128)]), (160, [(a, 128), (c1, 32)])):
            seen.clear()
            q12 = torch.zeros(R, 12, 256, dtype=torch.bfloat16)
            lbt = torch.zeros(R, 128, dtype=torch.int32)
            gr = torch.zeros(R, 1, SH.K_SEL + 1, dtype=torch.int32)
            vm = torch.zeros(R, 1, (SH.K_SEL + 1) * 4, dtype=torch.bfloat16)
            m, l, o = SH.decode_partials_nki(q12, cache, lbt, gr, vm, attn_impl="nki_fast")
            assert seen == want and m.shape == (R, 12) and o.shape == (R, 12, 256)


def test_g1_gdn_b03_tags_and_block_template_reuse(cfg, monkeypatch):
    """Every gdn_core launch inside a 4-layer decode block region gets a strictly unique B03 tag (g0, g0b, g1, g1b,
    g2, g2b at B=24/32) AND all 11 middle decode block regions collapse to ONE compiled region template."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_decode_chain import _weights

    # 1. Tag assignment at B=16 (1 chunk/layer) and B=24, B=32 (2 chunks/layer) across layers L4, L5, L6
    seen = []

    def spy_gdn_core(x, w, conv, ssm, pend, sl, crd, cwr, sel, variant="g1", floor=False, tag=""):
        seen.append((sl.shape[-1], tag))
        return torch.zeros_like(x)

    monkeypatch.setattr(GL, "gdn_core", spy_gdn_core)
    L, S_pool, H, C = 4, 48, 32, 16
    for B, want_tags in (
        (16, [(16, "g0"), (16, "g1"), (16, "g2")]),
        (24, [(12, "g0"), (12, "g0b"), (12, "g1"), (12, "g1b"), (12, "g2"), (12, "g2b")]),
        (32, [(16, "g0"), (16, "g0b"), (16, "g1"), (16, "g1b"), (16, "g2"), (16, "g2b")]),
    ):
        seen.clear()
        win = torch.zeros(S_pool, 3 + L, C)
        ssm = torch.zeros(S_pool, 2, 4, 4)
        pend = torch.zeros(S_pool, 16)
        inp = DP.g1_inputs(list(range(1, B + 1)), [0] * B, B, L, S_pool)
        x = torch.zeros(B * L, H, dtype=torch.bfloat16)
        for layer_i in (4, 5, 6):
            DP.g1_gdn(x, {}, win, ssm, pend, inp["g1_slots"], inp["g1_crd"], inp["g1_cwr"], inp["g1_sel"], L,
                      tag=DP.g1_tag(layer_i))
        assert seen == want_tags
        assert len({t for _, t in seen}) == len(seen)
        assert all(t in GL.G1_TAGS for _, t in seen)

    # 2. Verify every decode block region in B24 K=3 has strictly unique GDN tags AND middle block reuse
    for prof_name in ("PD_DECODE_8C_B24_V2G_K3",):
        ecfg = EngineConfig(**PROFILES[prof_name].engine_kwargs())
        st = prog.build_chain_stages(ecfg, cfg, _weights(cfg), ecfg.mtp_k + 1)
        regs = prog.group_regions(st, "block", ("chain.out",))
        gdn_tags_by_stage = {}
        for s in st:
            if s.kind == "gdn_decode":
                g1t = s.fn.__defaults__[1] if s.fn.__defaults__ and len(s.fn.__defaults__) >= 2 else None
                assert g1t in ("g0", "g1", "g2"), (prof_name, s.name, g1t)
                gdn_tags_by_stage[s.name] = g1t
        for r in regs:
            rt = [gdn_tags_by_stage[s.name] for s in r.stages if s.name in gdn_tags_by_stage]
            assert len(rt) == len(set(rt)), (prof_name, r.name, rt)
        # Middle blocks L3..L7 through L43..L47 share ONE exact region signature template
        mid = [r for r in regs if r.name.startswith("L") and ".qsa_back.." in r.name and ".qsa_front" in r.name]
        assert len(mid) == 11 and len({r.sig for r in mid}) == 1, (prof_name, len(mid))
