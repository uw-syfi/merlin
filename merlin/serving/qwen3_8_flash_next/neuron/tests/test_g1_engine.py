"""Plan 56 job 2: plan 46's G1 GDN decode core (`gdn_layer_nki.gdn_core_tkg`) in the decode engine
(EngineConfig.impls gdn_decode "g1", engine/decode_pd.py's G1 glue): the window / pending pools, the step inputs from
each request's home slot and previous committed count, the prefill -> window hand-off, the B > 4 batch padding, and
the engine protocol (commit a + 1 after a verify with a accepted drafts) against the torch decode path with the
candidate slots it replaces, through the NKI CPU simulator. Device proof is the engine's startup self-test
(`decode_pd.g1_self_test`) and the bench's suites.

    python -m pytest merlin/serving/qwen3_8_flash_next/neuron/tests/test_g1_engine.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn_layer as GL

TP = 4


def test_g1_batch_and_inputs():
    assert [DP.g1_batch(b) for b in (1, 3, 4, 5, 8, 10, 12, 16)] == [1, 3, 4, 8, 8, 12, 12, 16]
    inp = DP.g1_inputs([5, 2, 9], [0, 3, 1], 10, 3, 32)  # 3 real requests in a B10 bucket -> 12 launch requests
    W6 = 6
    assert inp["g1_slots"].tolist() == [[5, 2, 9] + [0] * 9] and inp["g1_slots"].dtype == torch.int32
    assert inp["g1_crd"].tolist() == [[5 * W6, 2 * W6 + 3, 9 * W6 + 1] + [0] * 9]
    assert inp["g1_cwr"].tolist() == [[5 * W6, 2 * W6, 9 * W6] + [0] * 9]
    sel = inp["g1_sel"].view(12, 4)
    assert sel.dtype == torch.float32 and sel.argmax(1).tolist() == [0, 3, 1] + [0] * 9
    assert bool((sel.sum(1) == 1).all())


def test_g1_window_from_conv_is_set_slot_layout():
    """The prefill hand-off writes the window rows gdn_layer.set_slot writes (program-major, tap-major), and the
    import path derives the same channel order from the pools' shapes."""
    dims = G.gdn_dims(tp=TP)
    S, L = 4, 3
    g = torch.Generator().manual_seed(1)
    conv, ssm = G.new_state_pools(S, dims, "cpu", torch.float32)
    conv.normal_(generator=g)
    win, pend = DP.g1_new_pools(S, dims, L, "cpu", torch.float32)
    perm = GL.core_channel_perm(dims)
    assert torch.equal(DP.g1_perm_of(conv, ssm), perm)
    DP.g1_window_from_conv(win, conv, torch.tensor([2]), perm)
    ref = torch.zeros(S * (3 + L), dims.conv_dim)
    GL.set_slot(ref, torch.zeros(S, dims.hv * 128 * 128), 2, conv[2], ssm[2], dims, L)
    assert torch.equal(win.view(-1, dims.conv_dim), ref)
    assert torch.equal(GL.window_taps(win.view(-1, dims.conv_dim), 2, 0, dims, L), conv[2])
    assert pend.shape == (S, 2 * 128 * GL.pend_width(dims, L))


def test_state_manager_g1_pools():
    """With gdn_decode g1 every GDN layer gets its window / pending pools next to the classic ones (slot-indexed: the
    slot reset / copy / snapshot regions handle them as every "gdn_" pool); without it none."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import StateManager

    cfg = SimpleNamespace(eos_token_id=1, ngram_size=3, hc_count=4, hidden_size=2560, ple_conv_state_len=9,
                          gdn_num_k_heads=16, gdn_num_v_heads=48, gdn_k_dim=128, gdn_v_dim=128, gdn_conv_kernel=4,
                          rms_norm_eps=1e-6)
    W = {"layers": {0: {"kind": "gdn"}, 1: {"kind": "gdn", "ple": {}}}}
    kw = dict(tp=4, world=4, ep=4, mtp_k=2, num_slots=5, num_blocks=8, gdn_conv_dtype="fp32", decode_buckets=(8,))
    base = EngineConfig(**kw)
    g1 = EngineConfig(**kw, impls=dict(base.impls, gdn_decode="g1"))
    sm = StateManager(g1, cfg, W, "cpu")
    assert sm.pools["ple_conv.L1"].shape == (5, 9, 4 * 2560) and g1.slots_per_request == 3
    pw = EngineConfig(**kw, impls=dict(base.impls, gdn_decode="g1"), ple_window=True)
    assert StateManager(pw, cfg, W, "cpu").pools["ple_conv.L1"].shape == (5, 9 + 3, 4 * 2560)
    assert pw.slots_per_request == 1
    dims = G.gdn_dims(tp=4)
    for i in (0, 1):
        assert sm.pools[f"gdn_win.L{i}"].shape == (5, 6, dims.conv_dim)
        assert sm.pools[f"gdn_win.L{i}"].dtype == sm.pools[f"gdn_conv.L{i}"].dtype == torch.float32
        assert sm.pools[f"gdn_pend.L{i}"].shape == (5, 2 * 128 * GL.pend_width(dims, 3))
    assert not any(k.startswith(("gdn_win", "gdn_pend")) for k in StateManager(base, cfg, W, "cpu").pools)


def test_config_g1_bounds():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    imp = dict(EngineConfig().impls, gdn_decode="g1")
    EngineConfig(impls=imp, mtp_k=2, decode_buckets=(8, 10, 16))  # 16 x 6 window rows <= 128
    with pytest.raises(AssertionError):
        EngineConfig(impls=imp, mtp_k=2, decode_buckets=(8, 24))   # 24 x 6 > 128
    with pytest.raises(AssertionError):  # the PLE window alone leaves the classic GDN decode on candidate slots
        EngineConfig(mtp_k=2, decode_buckets=(8,), ple_window=True)


def test_decode_step_feeds_g1_its_committed_count():
    """The host step's G1 inputs: the request's home slot (slots[0], while the PLE's current slot moves over the
    candidates) and the previous verify's committed count (0 fresh, a + 1 after a accepted drafts); a prefill or a
    snapshot after a G1 decode step is refused."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_pd_decode import _two_group_engine, _two_reqs

    eng, seen = _two_group_engine({0: [11, 12, 52], 1: [21, 7, 62]})  # group 0 accepts both drafts, group 1 one
    eng.ecfg.__dict__.update(impls=dict(getattr(eng.ecfg, "impls", None) or {}, gdn_decode="g1"), num_slots=32,
                             prefill_buckets=(512,))
    r0, r1 = _two_reqs(eng, [(100, 7, [11, 12]), (64, 8, [21, 22])])
    eng.decode_step([[r0], [r1]], B=8)
    inp = next(i for k, i in seen if k[0] == "decode")
    W6 = 6
    assert inp["g1_slots"].tolist() == [[r0.slots[0]] + [0] * 7] and inp["g1_crd"].tolist() == [[r0.slots[0] * W6]
                                                                                                 + [0] * 7]
    assert (r0.g1_acc, r1.g1_acc) == (3, 2) and r0.slot == r0.slots[2]
    seen.clear()
    r0.drafts = [52, 53]
    eng.decode_step([[r0], [r1]], B=8)
    inp = next(i for k, i in seen if k[0] == "decode")
    assert inp["g1_slots"].tolist()[0][0] == r0.slots[0] and inp["g1_crd"].tolist()[0][0] == r0.slots[0] * W6 + 3
    assert inp["g1_sel"].view(8, 4)[0].tolist() == [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(NotImplementedError):
        eng.prefill_step([(r0, [1, 2, 3]), None], follow=[None, None])
    with pytest.raises(AssertionError):
        r0.seq_len = 128
        eng.snapshot(r0)


def test_ple_window_protocol_vs_candidate_slots():
    """The PLE window (ple_window): chained verify steps reading rows [acc, acc + Ls) of the home slot and writing
    [state | the L conv inputs] give bitwise the conv outputs and committed states of the candidate-slot path (the
    state after row j written to candidate j, slot a adopted), from a prefill-written state (rows 0..Ls-1, acc 0);
    padded requests only touch scratch slot 0."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops

    Cc, K, dil, L, B, n_real = 16, 4, 3, 3, 4, 3
    Ls, W = (K - 1) * dil, (K - 1) * dil + L
    g = torch.Generator().manual_seed(7)
    wconv = torch.randn(Cc, K, generator=g)
    S = 1 + B + B * L
    home = list(range(1, B + 1))
    cand = [[1 + B + b * L + j for j in range(L)] for b in range(B)]
    ref = torch.zeros(S, Ls, Cc, dtype=torch.bfloat16)
    win = torch.zeros(S, W, Cc, dtype=torch.bfloat16)
    cur = list(home)
    for b in range(n_real):  # the prefill's state: the reference's slot, the window's rows 0..Ls-1
        st = torch.randn(Ls, Cc, generator=g).bfloat16()
        ref[home[b]] = st
        win[home[b], :Ls] = st
    win[home[0], Ls:] = 9.0  # stale rows past Ls: acc 0 must not read them
    snap = win.clone()
    acc = [0] * n_real
    for step in range(4):
        x = torch.randn(B, L, Cc, generator=g).bfloat16()
        sl = torch.tensor(cur[:n_real] + [0])
        st_r = ref[sl]
        y_r, _ = ple_ops.ple_short_conv_torch(x, wconv, st_r, dil)
        full = torch.cat([st_r, x], 1)
        outs = torch.tensor(cand[:n_real] + [[0] * L])
        ref[outs.reshape(-1)] = torch.stack([full[:, j + 1:j + 1 + Ls] for j in range(L)], 1).reshape(-1, Ls, Cc)
        rows = DP.ple_window_rows(home[:n_real], acc, B, Ls, W)
        st_w = DP.ple_window_state(win, rows, B)
        y_w, _ = ple_ops.ple_short_conv_torch(x, wconv, st_w, dil)
        DP.ple_window_write(win, torch.tensor(home[:n_real] + [0]), st_w, x)
        assert torch.equal(y_w[:n_real], y_r[:n_real]), step
        a = [(step + 2 * b) % L for b in range(n_real)]
        for b in range(n_real):  # the reference adopts candidate a (copied home: its candidates are rewritten)
            ref[home[b]] = ref[cand[b][a[b]]]
        acc = [v + 1 for v in a]
    st_w = DP.ple_window_state(win, DP.ple_window_rows(home[:n_real], acc, B, Ls, W), B)
    assert torch.equal(st_w[:n_real], ref[torch.tensor(home[:n_real])])
    keep = torch.ones(S, dtype=torch.bool)
    keep[torch.tensor(home[:n_real] + [0])] = False
    assert torch.equal(win[keep], snap[keep])


def test_decode_step_single_slot_with_the_ple_window():
    """ple_window with G1: one slot per request that never moves; the step's ple_rows follow the committed count."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_pd_decode import _two_group_engine, _two_reqs

    eng, seen = _two_group_engine({0: [11, 12, 52], 1: [21, 7, 62]})
    eng.ecfg.__dict__.update(impls=dict(getattr(eng.ecfg, "impls", None) or {}, gdn_decode="g1"), num_slots=32,
                             prefill_buckets=(512,), ple_window=True, slots_per_request=1)
    eng.cfg.__dict__.update(ple_layer_ids=(1,), ple_conv_state_len=9)
    r0, r1 = _two_reqs(eng, [(100, 7, [11, 12]), (64, 8, [21, 22])])
    assert r0.slots == [r0.slot]
    s0 = r0.slot
    eng.decode_step([[r0], [r1]], B=8)
    inp = next(i for k, i in seen if k[0] == "decode")
    W = 12
    assert inp["ple_rows"].tolist()[:9] == [s0 * W + j for j in range(9)] and inp["ple_rows"].numel() == 8 * 9
    assert inp["out_slots"].tolist()[0] == [s0] * 3 and r0.slot == s0 and r0.g1_acc == 3
    seen.clear()
    r0.drafts = [52, 53]
    eng.decode_step([[r0], [r1]], B=8)
    inp = next(i for k, i in seen if k[0] == "decode")
    assert inp["ple_rows"].tolist()[:9] == [s0 * W + 3 + j for j in range(9)] and r0.slot == s0


# ------------------------------------------------------------------------------------------ simulator protocol
def _rank_gdn_weights(seed=3, H=256, hk=4, hv=12, d=128):
    """Random bf16 `shard_gdn_weights` dict of one TP4 rank (4 key / 12 value heads), a small hidden."""
    g = torch.Generator().manual_seed(seed)

    def rn(*s):
        return torch.randn(*s, generator=g).bfloat16()

    C = (2 * hk + hv) * d
    return {"qkv": rn(C, H), "z": rn(hv * d, H), "b": rn(hv, H), "a": rn(hv, H), "conv": rn(C, 4),
            "A_log": torch.rand(hv, generator=g) + 0.5, "dt_bias": torch.randn(hv, generator=g),
            "norm": rn(d), "out": rn(H, hv * d)}, G.GDNDims(hidden=H, hk=hk, hv=hv)


def test_g1_classic_proj_inverts_the_g1_layouts():
    """g1_drop_classic: qkvzba / out rebuilt from g1_wi / g1_wo are bitwise prepare_gdn_weights' (the prefill GDN
    reads them through g1_classic), and the G1 self-test's host operands are unchanged."""
    g, dims = _rank_gdn_weights()
    full = G.prepare_gdn_weights(g, "cpu")
    full.update(DP.g1_device_weights(g, dims, "cpu"))
    qkvzba, out = DP.g1_classic_proj(full["g1_wi"], full["g1_wo"], dims)
    assert qkvzba.dtype == full["qkvzba"].dtype and torch.equal(qkvzba, full["qkvzba"])
    assert torch.equal(out, full["out"])
    assert DP.g1_classic(full, dims) is full
    dropped = DP.g1_drop_classic(dict(full))
    assert "qkvzba" not in dropped and "out" not in dropped
    re = DP.g1_classic(dropped, dims)
    assert torch.equal(re["qkvzba"], full["qkvzba"]) and torch.equal(re["out"], full["out"])
    a, b = DP.g1_host_weights(full, dims), DP.g1_host_weights(dropped, dims)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    saved = full["qkvzba"].numel() * 2 + full["out"].numel() * 2
    assert saved == (dims.conv_dim + dims.hv * dims.dv + 2 * dims.hv) * dims.hidden * 2 + dims.hidden * 1536 * 2
    with pytest.raises(AssertionError):
        DP.g1_drop_classic({"qkvzba": 0, "out": 0})


def test_config_g1_drop_classic_needs_g1():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    base = EngineConfig(mtp_k=2, decode_buckets=(8,))
    assert not base.g1_drop_classic
    EngineConfig(mtp_k=2, decode_buckets=(8,), impls=dict(base.impls, gdn_decode="g1"), g1_drop_classic=True)
    with pytest.raises(AssertionError):
        EngineConfig(mtp_k=2, decode_buckets=(8,), g1_drop_classic=True)


nki = pytest.importorskip("nki")

from merlin.serving.qwen3_8_flash_next.neuron.tests.test_gdn_layer_nki import sim_core, synth_weights  # noqa: E402,F401


@pytest.mark.parametrize("B", [8, 10])
def test_g1_engine_protocol_vs_candidate_slots(sim_core, B):  # noqa: F811
    """Chained verify steps of a B bucket (one padded request on scratch slot 0) through decode_pd.g1_gdn (the
    simulator's gdn_core_tkg) from windows written by the prefill hand-off, committing a + 1 per request per step,
    against the torch decode path that writes every position's state to candidate slots and adopts slot a: the
    partial y every step and, after the last, the fold of the stored record at the last count and the window taps
    equal the adopted state; the candidate slots' G1 pools are never touched."""
    L = 3
    dims = G.gdn_dims(tp=TP)
    w = G.shard_gdn_weights(synth_weights(), 0, TP)
    wt = G.prepare_gdn_weights(w, "cpu")
    wd = dict(wt, **DP.g1_device_weights(w, dims, "cpu"))
    n_real = B - 1
    S = 1 + B + B * L
    home = list(range(1, B + 1))
    cand = [[1 + B + b * L + j for j in range(L)] for b in range(B)]
    g = torch.Generator().manual_seed(56 + B)
    conv, ssm = G.new_state_pools(S, dims, "cpu", torch.float32)
    for s in home:
        conv[s] = torch.randn(dims.conv_dim, 3, generator=g).bfloat16().float()
        ssm[s] = torch.randn(dims.hv, 128, 128, generator=g) * 0.05
    rconv, rssm = conv.clone(), ssm.clone()  # the reference's pools (candidate-slot protocol)
    win, pend = DP.g1_new_pools(S, dims, L, "cpu", torch.float32)
    pend.normal_(generator=g)  # stale records: acc 0 must ignore them
    for s in home[:n_real]:
        DP.g1_window_from_conv(win, conv, torch.tensor([s]), wd["g1_perm"])
    keep = torch.ones(S, dtype=torch.bool)
    keep[torch.tensor(home[:n_real] + [0])] = False
    snap = [t.clone() for t in (win, ssm, pend)]
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))  # noqa: E731
    acc = [0] * n_real
    for step in range(3):
        x = torch.randn(B * L, dims.hidden, generator=g).bfloat16()
        sl = torch.tensor(home[:n_real] + [0])
        outs = torch.tensor(cand[:n_real] + [[0] * L])
        yr = G.gdn_decode(x.view(B, L, -1), wt, rconv, rssm, sl, outs, dims, impl="torch").reshape(B * L, -1)
        inp = DP.g1_inputs(home[:n_real], acc, B, L, S)
        assert inp["g1_slots"].shape == (1, DP.g1_batch(B))
        y = DP.g1_gdn(x, wd, win, ssm, pend, inp["g1_slots"], inp["g1_crd"], inp["g1_cwr"], inp["g1_sel"], L)
        assert y.shape == (B * L, dims.hidden)
        assert rel(y[:n_real * L].float(), yr[:n_real * L].float()) < GL.TOL_Y, step
        a = [(step + b) % L for b in range(n_real)]
        for b in range(n_real):
            rconv[home[b]] = rconv[cand[b][a[b]]]
            rssm[home[b]] = rssm[cand[b][a[b]]]
        acc = [v + 1 for v in a]
    for b in range(n_real):
        s = home[b]
        st = GL.fold_state(ssm[s].reshape(-1), pend[s], acc[b], dims, L)
        assert rel(st, rssm[s]) < GL.TOL_SSM, b
        assert rel(GL.window_taps(win.view(-1, dims.conv_dim), s, acc[b], dims, L), rconv[s]) < GL.TOL_Y, b
    for t, t0 in zip((win, ssm, pend), snap):
        assert torch.equal(t.reshape(S, -1)[keep], t0.reshape(S, -1)[keep])
