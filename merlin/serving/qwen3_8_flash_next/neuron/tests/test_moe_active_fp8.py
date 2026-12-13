"""CPU tests of the FP8-native routed experts (ops/moe.py `routed_fp8`, ops/moe_active_fp8_nki.py).

`emulate_kernel` is a torch transcription of `moe_active_fp8_tkg`'s dataflow: the same loop schedule (two programs,
two expert slots per trip, list positions (2 j + slot) nprog + p), the same scale folding and BF16 roundings
(x * s_gu and h * affinity * s_dn, each rounded once), fp32 accumulation. It checks the layouts and the schedule
against an fp32 reference on the dequantized weights, and stands in for the device kernel to run the torch wrapper
(`routed_active_fp8`), the moe_block hook and the startup self-test on the host. None of this shows the NKI kernel
is right on the device: the engine's startup self-test (`fp8_routed_self_test`) and the device microbench do.

    pytest -q merlin/serving/qwen3_8_flash_next/neuron/tests/test_moe_active_fp8.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as F8
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

P = 128


def emulate_kernel(xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter, nprog: int = 2):
    H, T = xT.shape
    EL = w_gu.shape[0]
    I = w_gu.shape[1] // (2 * H)
    nht, nit = H // P, I // P
    x = xT.float().view(nht, P, T)
    parts = torch.zeros(nprog, H, T)
    for p in range(nprog):
        acc = torch.zeros(nht, P, T)
        for j in range(int(n_iter.reshape(-1)[0])):
            for slot in range(2):
                pos = (2 * j + slot) * nprog + p
                assert pos < EL, (pos, EL)
                e = int(act[pos, 0])
                wg = w_gu[e].float().view(nht, P, 2, nit, P)  # [ht, h, g, ib, i]
                sg = w_gu_s[e].float().view(nht, 2, nit)
                wd = w_down[e].float().view(nit, P, nht, P)  # [it, i, hb, h]
                sd = w_down_s[e].float().view(nit, nht)
                xs = (x[:, None, None] * sg[:, :, :, None, None]).bfloat16().float()  # [ht, g, ib, h, t]
                gu = torch.einsum("ahgbi,agbht->gbit", wg, xs)  # [g, ib, i, t]
                h = F.silu(gu[0]) * gu[1] * affT[e].float()  # [ib, i, t]
                hs = (h[:, None] * sd[:, :, None, None]).bfloat16().float()  # [it, hb, i, t]
                acc += torch.einsum("aibh,abit->bht", wd, hs)
        parts[p] = acc.reshape(H, T)
    return parts


def _fp8_experts(EL, H, I, seed=0):
    """Random experts in the device layout: (w dict with FP8 w_gu [EL, H, 2, I] / w_down [EL, I, H] in Trainium's
    e4m3 re-encoding and BF16 block scales)."""
    g = torch.Generator().manual_seed(seed)

    def one(shape, sshape):
        b = torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)
        b[(b & 0x7F) == 0x7F] = 0  # e4m3fn NaN codes
        s = (torch.rand(sshape, generator=g) * 2e-3 + 1e-4).to(torch.bfloat16)
        return F8.to_trn_e4m3(b, s)

    w_gu, w_gu_s = one((EL, H, 2, I), (EL, H // P, 2, I // P))
    w_down, w_down_s = one((EL, I, H), (EL, I // P, H // P))
    return dict(w_gu=w_gu, w_gu_s=w_gu_s, w_down=w_down, w_down_s=w_down_s)


def _reference_fp32(x, tw, tid, w, expert_start):
    """fp32 routed sum on the exactly dequantized weights (w * s in fp32)."""
    EL, H, _, I = w["w_gu"].shape
    wg = w["w_gu"].float() * w["w_gu_s"].float().repeat_interleave(P, 1).repeat_interleave(P, 3)
    wd = w["w_down"].float() * w["w_down_s"].float().repeat_interleave(P, 1).repeat_interleave(P, 2)
    wl, lid, _ = M.local_routing(tw, tid, expert_start, EL)
    aff = M.dense_affinities(wl, lid, EL)
    out = torch.zeros(x.shape[0], H)
    for e in range(EL):
        gu = (x.float() @ wg[e].reshape(H, 2 * I)).view(-1, 2, I)
        out += aff[:, e:e + 1] * ((F.silu(gu[:, 0]) * gu[:, 1]) @ wd[e])
    return out


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@pytest.fixture
def emulated(monkeypatch):
    """routed_active_fp8 runs on the host through emulate_kernel, routed_gathered_fp8 through emulate_gathered;
    routed_auto (the reference / the grouped prefill path's inner impl) through routed_torch_dense, which needs no
    NKI."""
    from merlin.serving.qwen3_8_flash_next.neuron.tests.test_moe_prefill_fp8 import emulate_gathered

    monkeypatch.setattr(M, "_ACTIVE_FP8", {2: emulate_kernel})
    monkeypatch.setattr(M, "_GATHERED_FP8", {2: emulate_gathered})
    monkeypatch.setattr(M, "routed_auto", M.routed_torch_dense)


@pytest.mark.parametrize("T,case", [(1, "uniform"), (5, "uniform"), (16, "uniform"), (16, "all"), (1, "none")])
def test_kernel_dataflow_matches_fp32_reference(emulated, T, case):
    EL, H, I, es = 8, 256, 256, 8
    w = _fp8_experts(EL, H, I)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).bfloat16()
    tw, tid = M.fp8_self_test_routing(T, EL, es, case, seed=T)
    got = M.routed_active_fp8(x, tw, tid, w, es)
    want = _reference_fp32(x, tw, tid, w, es)
    if case == "none":
        assert bool((got == 0).all()) and bool((want == 0).all())
        return
    deq = M.routed_torch_dense(x, tw, tid, F8.dequant(w["w_gu"], w["w_gu_s"]), F8.dequant(w["w_down"], w["w_down_s"]),
                               es)
    assert _rel(got, want) < 1e-2, (_rel(got, want), _rel(deq, want))
    assert _rel(got, deq) < M_TOL


M_TOL = 2e-2


@pytest.mark.parametrize("n_used", [0, 1, 2, 3, 4, 5, 7, 8, 31, 63, 64])
def test_schedule_computes_every_active_expert_once(n_used):
    """With n_iter = ceil(n / 4), the positions (2 j + slot) * 2 + p, j < n_iter, cover list positions 0..n-1 once
    each and stay below E_L; act's first n entries are the used experts ascending."""
    EL = 64
    g = torch.Generator().manual_seed(n_used)
    used = torch.randperm(EL, generator=g)[:n_used]
    aff = torch.zeros(3, EL)
    aff[torch.randint(0, 3, (n_used,), generator=g), used] = 0.5
    act, n = M.active_list(aff)
    assert int(n) == n_used
    assert act[:n_used].tolist() == sorted(used.tolist())
    assert sorted(act.tolist()) == list(range(EL))
    n_iter = (int(n) + 3) // 4
    pos = sorted((2 * j + s) * 2 + p for j in range(n_iter) for s in range(2) for p in range(2))
    assert pos == list(range(4 * n_iter)) and (not pos or pos[-1] < EL)
    assert set(range(n_used)) <= set(pos)


def test_grouped_prefill_matches_whole_layer_dequant(emulated):
    EL, H, I, es, T = 16, 256, 256, 32, 70
    w = _fp8_experts(EL, H, I, seed=3)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(T, H, generator=g).bfloat16()
    tw, tid = M.fp8_self_test_routing(T, EL, es, "all", seed=1)
    tw2, tid2 = M.fp8_self_test_routing(T, EL, es, "uniform", seed=2)
    tid[::2], tw[::2] = tid2[::2], tw2[::2]
    whole = M.routed_torch_dense(x, tw, tid, F8.dequant(w["w_gu"], w["w_gu_s"]),
                                 F8.dequant(w["w_down"], w["w_down_s"]), es)
    for groups in (1, 2, 4):
        got = M.routed_fp8_grouped(x, tw, tid, w, es, groups=groups)
        assert _rel(got, whole) < 5e-3, (groups, _rel(got, whole))


@pytest.mark.parametrize("T,kernel_calls,grouped_calls,gathered_calls", [
    (16, 1, 0, 0), (64, 1, 0, 0), (65, 0, 0, 1), (128, 0, 0, 1), (256, 0, 0, 1), (300, 0, 0, 1)])
def test_routed_fp8_dispatch(emulated, monkeypatch, T, kernel_calls, grouped_calls, gathered_calls):
    """T <= 64: one active-kernel call; any larger T: the gathered prefill kernel (T padded to a multiple of 128);
    the grouped dequant only without the kernel (test_moe_prefill_fp8)."""
    EL, H, I, es = 16, 256, 256, 16
    w = _fp8_experts(EL, H, I, seed=4)
    g = torch.Generator().manual_seed(T)
    x = torch.randn(T, H, generator=g).bfloat16()
    tw, tid = M.fp8_self_test_routing(T, EL, es, "uniform", seed=T)
    tw2, tid2 = M.fp8_self_test_routing(T, EL, es, "all", seed=T)
    tid[1::3], tw[1::3] = tid2[1::3], tw2[1::3]
    calls, grouped, gathered = [], [], []
    real_k, real_g, real_ga = M.routed_active_fp8, M.routed_fp8_grouped, M.routed_gathered_fp8
    monkeypatch.setattr(M, "routed_active_fp8", lambda x, *a: calls.append(x.shape[0]) or real_k(x, *a))
    monkeypatch.setattr(M, "routed_fp8_grouped", lambda *a, **k: grouped.append(1) or real_g(*a, **k))
    monkeypatch.setattr(M, "routed_gathered_fp8", lambda *a, **k: gathered.append(1) or real_ga(*a, **k))
    got = M.routed_fp8(x, tw, tid, w, None, es)
    whole = M.routed_torch_dense(x, tw, tid, F8.dequant(w["w_gu"], w["w_gu_s"]),
                                 F8.dequant(w["w_down"], w["w_down_s"]), es)
    assert len(calls) == kernel_calls and sum(calls) == (T if kernel_calls else 0) and max(calls or [0]) <= 64
    assert len(grouped) == grouped_calls and len(gathered) == gathered_calls
    assert got.shape == (T, H) and _rel(got, whole) < M_TOL


def test_routed_fp8_falls_back_to_grouped_without_the_gathered_kernel(emulated, monkeypatch):
    """A host where the NKI kernel cannot be built (_GATHERED_FP8 None) runs every prefill T grouped."""
    EL, H, I, es, T = 8, 256, 256, 8, 128
    w = _fp8_experts(EL, H, I, seed=6)
    x = torch.randn(T, H, generator=torch.Generator().manual_seed(6)).bfloat16()
    tw, tid = M.fp8_self_test_routing(T, EL, es, "uniform", seed=6)
    monkeypatch.setattr(M, "_GATHERED_FP8", None)
    grouped = []
    real_g = M.routed_fp8_grouped
    monkeypatch.setattr(M, "routed_fp8_grouped", lambda *a, **k: grouped.append(1) or real_g(*a, **k))
    got = M.routed_fp8(x, tw, tid, w, None, es)
    whole = M.routed_torch_dense(x, tw, tid, F8.dequant(w["w_gu"], w["w_gu_s"]),
                                 F8.dequant(w["w_down"], w["w_down_s"]), es)
    assert grouped == [1] and _rel(got, whole) < M_TOL


def test_moe_block_hook_passes_fp8_weights(emulated):
    EL, H, I, es = 8, 256, 256, 0
    w = _fp8_experts(EL, H, I, seed=5)
    g = torch.Generator().manual_seed(9)
    w.update(gate=torch.randn(M.N_EXPERTS, H, generator=g).bfloat16(), expert_start=es)
    x = torch.randn(12, H, generator=g).bfloat16()
    seen = {}
    real = M.routed_active_fp8

    def spy(x, tw, tid, ww, expert_start=0):
        seen["dict"] = isinstance(ww, dict) and "w_gu_s" in ww
        return real(x, tw, tid, ww, expert_start)

    M_routed = M.IMPLS["routed_experts"]
    old = M.routed_active_fp8
    M.routed_active_fp8 = spy
    try:
        new = M.moe_block(x, w, "torch_topk_first", "fp8", "torch")
    finally:
        M.routed_active_fp8 = old
    cur = M.moe_block(x, w, "torch_topk_first", "torch_dense", "torch")
    assert seen.get("dict") is True
    assert _rel(new, cur) < M_TOL
    assert getattr(M_routed["fp8"], "fp8_native", False) and not getattr(M_routed["auto"], "fp8_native", False)


def test_self_test_passes_and_catches_a_wrong_kernel(emulated, monkeypatch):
    EL, H, I, es = 8, 256, 256, 16
    w = dict(_fp8_experts(EL, H, I, seed=11), expert_start=es)
    res = M.fp8_routed_self_test(w, "cpu", rows=(1, 16, 70), run=lambda fn, *a: fn(*a), log=lambda *a: None)
    assert [(r["T"], r["case"]) for r in res] == [(1, "uniform"), (16, "uniform"), (70, "uniform"), (1, "none"),
                                                  (16, "all"), (70, "all"), (70, "none"), (70, "sparse1"),
                                                  (70, "sparse3"), (70, "sparse7"), (70, "padded")]

    def drops_slot1(*args):  # a kernel that skips every second expert of a trip
        xT, w_gu, w_gu_s, w_down, w_down_s, affT, act, n_iter = args
        a2 = affT.clone()
        n = int(n_iter.reshape(-1)[0])
        for j in range(n):
            for p in range(2):
                a2[int(act[(2 * j + 1) * 2 + p, 0])] = 0
        return emulate_kernel(xT, w_gu, w_gu_s, w_down, w_down_s, a2, act, n_iter)

    monkeypatch.setattr(M, "_ACTIVE_FP8", {2: drops_slot1})
    with pytest.raises(RuntimeError, match="self-test failed"):
        M.fp8_routed_self_test(w, "cpu", rows=(1, 16), run=lambda fn, *a: fn(*a), log=lambda *a: None)


def test_bf16_weights_take_the_ep8_decode_choice(monkeypatch):
    """routed_fp8 on BF16 tensors: 2 <= T <= 32 -> routed_active, else routed_auto."""
    calls = []
    monkeypatch.setattr(M, "routed_active", lambda *a: calls.append("active") or a[0])
    monkeypatch.setattr(M, "routed_auto", lambda *a: calls.append("auto") or a[0])
    for T in (1, 2, 8, 16, 32, 33, 128):
        M.routed_fp8(torch.zeros(T, 4), None, None, torch.zeros(64, 4, 2, 4), torch.zeros(64, 4, 4), 0)
    assert calls == ["auto", "active", "active", "active", "active", "auto", "auto"]


@pytest.mark.parametrize("case", ["uniform", "all", "none"])
def test_host_reference_matches_fp32(case):
    """routed_fp8_reference (the self-test's oracle: active experts only, per expert) == the dense fp32 sum."""
    EL, H, I, es = 8, 256, 256, 24
    w = _fp8_experts(EL, H, I, seed=5)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(40, H, generator=g).to(torch.bfloat16)
    tw, tid = M.fp8_self_test_routing(40, EL, es, case, seed=4)
    got, want = M.routed_fp8_reference(x, tw, tid, w, es), _reference_fp32(x, tw, tid, w, es)
    if case == "none":
        assert bool((got == 0).all()) and bool((want == 0).all())
    else:
        assert _rel(got, want) < 1e-5
