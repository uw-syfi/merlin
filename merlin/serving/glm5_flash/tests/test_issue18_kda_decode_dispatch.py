"""Issue 18 (CPU): KDA decode small-batch dispatch, the hoisted slot clamp and the paired-Schur prefill kernel, all
opt-in until the full-machine gate (GLM_KDA_DECODE_SMALL_B, GLM_KDA_SLOTS_PRECLAMPED, GLM_KDA_PREFILL_BD; off: main's
paths). The tests below check the defaults and the opt-in behaviour (the flags' module constants monkeypatched).

- `kda.served_ip_kernel_name`: the served one-row in-place kernel is "ip_n" (stage B + one partial staging slot per
  o_proj chunk) at B <= DECODE_IP_SMALL_B and "ip_q" above (j22: ip_q is 4.3 us slower than ip at B 8, 14.9 us faster
  at B 16; device: ip_n 8.7 / 8.9 / 2.6 us faster than ip at B 2 / 4 / 8; bitwise the same outputs).
- `kda.decode_slots(clamped=True)`: the engine's pre-checked int32 slots go to the kernel without the per-layer clamp;
  the engine checks them on the host once per step (`engine.check_kda_slots`) and its KDA sites pass
  `slots_clamped=engine.KDA_SLOTS_CHECKED`.
- `kda.chain_kernel`: the pair / quad verify kernels run on stage B's queues (+ N) at B <= CHAIN_SMALL_B (4: the solo
  verify's live block; device: -12 us per call, bitwise), ip_q above.
"""

from __future__ import annotations

import pytest
import torch

from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import kda


class _Rec:
    """A stand-in kernel caller (`caller[progs](*args)`) recording its tag and slot arguments."""

    def __init__(self, tag, seen, chain=False):
        self.tag, self.seen, self.chain = tag, seen, chain

    def __getitem__(self, progs):
        return self

    def __call__(self, x, w_in_t, w_b_t, conv, ssm, slots, *rest):
        B = x.shape[0]
        self.seen.append((self.tag, B, slots.clone(), rest[0].clone() if self.chain else None))
        return torch.zeros(2, B, 8), torch.zeros(B, 3), torch.zeros(B, 2)


@pytest.fixture
def small_b(monkeypatch):
    """GLM_KDA_DECODE_SMALL_B=1's constants."""
    monkeypatch.setattr(kda, "DECODE_IP_SMALL_B", 8)
    monkeypatch.setattr(kda, "CHAIN_SMALL_B", 4)


def test_flags_default_off():
    import os
    if any(os.environ.get(f, "0") == "1" for f in ("GLM_KDA_DECODE_SMALL_B", "GLM_KDA_SLOTS_PRECLAMPED",
                                                    "GLM_KDA_PREFILL_BD")):
        pytest.skip("an issue 18 flag is set in this environment")
    assert kda.DECODE_SMALL_B_ON is False and kda.DECODE_IP_SMALL_B == 0 and kda.CHAIN_SMALL_B == 0
    assert kda.PREFILL_KERNEL == "kda_prefill_tkg2"
    assert E.KDA_SLOTS_CHECKED is False
    assert kda.served_ip_kernel_name(4) == "ip_q" and kda.served_ip_kernel_name(8) == "ip_q"


@pytest.fixture
def stub(monkeypatch):
    seen = []
    monkeypatch.setattr(kda, "_FUSED_K_IP", _Rec("ip", seen))
    monkeypatch.setattr(kda, "_FUSED_K_IP_N", _Rec("ip_n", seen))
    monkeypatch.setattr(kda, "_FUSED_K_IP_Q", _Rec("ip_q", seen))
    monkeypatch.setattr(kda, "_FUSED_K_IP_PAIR", _Rec("ip_q_pair", seen, chain=True))
    monkeypatch.setattr(kda, "_FUSED_K_IP_QUAD", _Rec("ip_q_quad", seen, chain=True))
    monkeypatch.setattr(kda, "decode_fused_args", lambda x, w, c, s, sl, clamped=False: (
        x, None, None, c, s, kda.decode_slots(sl, c.shape[0], x.shape[0], clamped)))
    monkeypatch.setattr(kda, "sum_parts", lambda p: p.sum(0))
    return seen


@pytest.mark.parametrize("B,name", [(1, "ip_n"), (4, "ip_n"), (8, "ip_n"), (16, "ip_q"), (32, "ip_q"), (None, "ip_q")])
def test_served_kernel_by_batch(small_b, B, name):
    assert kda.DECODE_IP_KERNEL == "ip_q" and kda.DECODE_IP_SMALL_B == 8
    assert kda.served_ip_kernel_name(B) == name


def test_small_b_off_and_explicit_kernel(monkeypatch):
    monkeypatch.setattr(kda, "DECODE_IP_SMALL_B", 0)
    assert kda.served_ip_kernel_name(8) == "ip_q"
    monkeypatch.setattr(kda, "DECODE_IP_SMALL_B", 8)
    for name in ("ip", "ip_n", "ip_q_tcg"):  # an explicit choice (stage B or a probe arm) is served as named at every B
        monkeypatch.setattr(kda, "DECODE_IP_KERNEL", name)
        assert kda.served_ip_kernel_name(4) == name and kda.served_ip_kernel_name(32) == name


def test_in_place_dispatches_on_batch(stub, small_b):
    conv, ssm = torch.zeros(20, 4), torch.zeros(20, 4)
    for B in (8, 16):
        kda.kda_decode_in_place(torch.zeros(B, 4), {}, conv, ssm, torch.arange(B, dtype=torch.int32))
    assert [(t, b) for t, b, _, _ in stub] == [("ip_n", 8), ("ip_q", 16)]


def test_decode_slots_clamp_and_preclamped():
    sl = torch.tensor([0, 3, 9, -1], dtype=torch.int32)
    assert kda.decode_slots(sl, 5, 4).tolist() == [[0, 3, 4, 0]]
    assert kda.decode_slots(sl.long(), 5, 4).dtype == torch.int32
    ok = torch.tensor([0, 3, 4, 1], dtype=torch.int32)
    pre = kda.decode_slots(ok, 5, 4, clamped=True)
    assert pre.shape == (1, 4) and pre.dtype == torch.int32 and pre.tolist() == [[0, 3, 4, 1]]
    assert torch.equal(pre, kda.decode_slots(ok, 5, 4))  # in-range slots: the same values as the clamped path
    assert kda.decode_slots(sl, 5, 4, clamped=True).tolist() == [[0, 3, 9, -1]]  # no clamp op at all
    with pytest.raises(TypeError):
        kda.decode_slots(ok.long(), 5, 4, clamped=True)


def test_chain_preclamped_and_default_ip_q(stub):
    conv, ssm = torch.zeros(9, 4), torch.zeros(9, 4)
    x = torch.zeros(8, 4)
    sl = torch.tensor([1] * 4 + [2] * 4, dtype=torch.int32)
    so = torch.tensor([3, 5, 7, 1, 4, 6, 8, 2], dtype=torch.int32)
    kda.kda_decode_in_place_chain(x, {}, conv, ssm, sl, so, 4, slots_clamped=True)
    kda.kda_decode_in_place_chain(x, {}, conv, ssm, sl, so, 2, slots_clamped=True)
    assert [t for t, *_ in stub] == ["ip_q_quad", "ip_q_pair"]  # B 8 > CHAIN_SMALL_B: the served ip_q chains
    for _, B, a, b in stub:
        assert a.tolist() == [sl.tolist()] and b.tolist() == [so.tolist()]


def _chain_stubs(monkeypatch, seen):
    monkeypatch.setattr(kda, "_FUSED_K_IP_B_CHAIN", {2: _Rec("kda_decode_fused_tkg_ip_b_pair", seen, chain=True),
                                                     4: _Rec("kda_decode_fused_tkg_ip_b_quad", seen, chain=True)})


def test_chain_small_b_opt_in(stub, monkeypatch):
    _chain_stubs(monkeypatch, stub)
    monkeypatch.setattr(kda, "CHAIN_SMALL_B", 8)
    conv, ssm = torch.zeros(40, 4), torch.zeros(40, 4)
    for B in (8, 16):
        sl = torch.arange(B, dtype=torch.int32) // 4 + 1
        kda.kda_decode_in_place_chain(torch.zeros(B, 4), {}, conv, ssm, sl, torch.arange(B, dtype=torch.int32) + 9, 4)
    assert [(t, b) for t, b, *_ in stub] == [("kda_decode_fused_tkg_ip_b_quad", 8), ("ip_q_quad", 16)]


def test_chain_opt_in_small_b_is_four(stub, small_b, monkeypatch):
    assert kda.CHAIN_SMALL_B == 4
    _chain_stubs(monkeypatch, stub)
    conv, ssm = torch.zeros(9, 4), torch.zeros(9, 4)
    sl, so = torch.ones(4, dtype=torch.int32), torch.tensor([2, 3, 4, 1], dtype=torch.int32)
    kda.kda_decode_in_place_chain(torch.zeros(4, 4), {}, conv, ssm, sl, so, 4, slots_clamped=True)
    kda.kda_decode_in_place_chain(torch.zeros(4, 4), {}, conv, ssm, sl, so, 2, slots_clamped=True)
    assert [t for t, *_ in stub] == ["kda_decode_fused_tkg_ip_b_quad", "kda_decode_fused_tkg_ip_b_pair"]


def test_small_b_kernels_are_stage_b_plus_n():
    """The served small-B kernels are stage B with only plan 7's N letter (bitwise stage B: queues / slots only), built
    at import time (no nki.jit inside a dynamo trace); N's staging ring is in the SBUF plan."""
    import inspect
    pytest.importorskip("nki")
    from merlin.serving.glm5_flash.neuron.ops import kda_decode_fused_nki as KF
    assert "N" in KF.Q_LETTERS and "X" not in KF.Q_LETTERS and "M" not in KF.Q_LETTERS
    for f in (KF.kda_decode_fused_tkg_ip_n, KF.kda_decode_fused_tkg_ip_b_pair, KF.kda_decode_fused_tkg_ip_b_quad):
        assert 'stage="B", q="N"' in inspect.getsource(f)
    assert KF.nps_slots("N") == 8 and KF.nps_slots("TCG") == 4 and KF.nps_slots("") == 2
    assert KF.sbuf_plan(8, stage="B", q="N")["ps"] == 8 * KF.OCH * 4
    assert set(kda._FUSED_K_IP_B_CHAIN) == {2, 4}
    assert kda.ip_kernel("ip_n") is kda._FUSED_K_IP_N


def test_prefill_bd_opt_in():
    """Issue 18: GLM_KDA_PREFILL_BD=1 swaps impl "nki"'s kernel (and the NKI-front impls' core) for tkg2_bd (bitwise
    tkg2 on device); it is always reachable by name as impl "nki2_bd"; the s16 / ScalarE-scale forms stay named."""
    import os
    import subprocess
    import sys
    assert kda.PREFILL_KERNEL_NAMES["nki2_bd"] == "kda_prefill_tkg2_bd"
    assert kda.PREFILL_KERNEL_NAMES["nki2_vs"] == "kda_prefill_tkg2_vs"
    assert kda.PREFILL_KERNEL_NAMES["nki2_as"] == "kda_prefill_tkg2"
    assert kda.PREFILL_KERNEL_NAMES["nki2_s16"] == "kda_prefill_tkg2_s16"
    code = ("from merlin.serving.glm5_flash.neuron.ops import kda; "
            "from merlin.serving.glm5_flash.neuron.engine import engine as E; "
            "print(kda.PREFILL_KERNEL, kda.DECODE_IP_SMALL_B, kda.CHAIN_SMALL_B, E.KDA_SLOTS_CHECKED)")
    env = dict(os.environ, GLM_KDA_PREFILL_BD="1", GLM_KDA_DECODE_SMALL_B="1", GLM_KDA_SLOTS_PRECLAMPED="1")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["kda_prefill_tkg2_bd", "8", "4", "True"]


def test_prefill_kernels_defined():
    pytest.importorskip("nki")
    from merlin.serving.glm5_flash.neuron.ops import kda_prefill_nki as KP
    assert (KP.BD_STACK, KP.BD_UNSTACK, KP.BD_ENG) == ("direct", "direct", "pool")  # the device-measured form
    for n in kda.PREFILL_KERNEL_NAMES.values():
        assert callable(getattr(KP, n))


def test_check_kda_slots():
    E.check_kda_slots([0, 1, 16], 17)
    with pytest.raises(ValueError):
        E.check_kda_slots([0, 17], 17)
    with pytest.raises(ValueError):
        E.check_kda_slots([-1], 17)


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("kslots", [False, True])
def test_engine_site_passes_preclamped_slots(monkeypatch, kslots, checked):
    """The engine's KDA decode site passes slots_clamped=KDA_SLOTS_CHECKED (GLM_KDA_SLOTS_PRECLAMPED; default off)."""
    monkeypatch.setattr(E, "KDA_SLOTS_CHECKED", checked)
    seen = []
    monkeypatch.setattr(E, "_ag", lambda t, g: t)
    monkeypatch.setattr(E, "_rs", lambda t, g: t)

    def ip(h, w, c, s, slots, **kw):
        seen.append(("ip", kw))
        return torch.zeros(h.shape[0], 4)

    def chain(h, w, c, s, kin, kout, n, **kw):
        seen.append(("chain", n, kw))
        return torch.zeros(h.shape[0], 4)
    monkeypatch.setattr(kda, "kda_decode_in_place", ip)
    monkeypatch.setattr(kda, "kda_decode_in_place_chain", chain)
    B = 8
    sl = torch.arange(B, dtype=torch.int32)
    ks = (sl, sl + 8, 4) if kslots else None
    y, cf = E._attn_kda_decode(None, {"attn": {}}, None, None, sl, torch.bfloat16, 1e-6,
                               hc=(torch.zeros(B, 16), "cf"), kslots=ks)
    assert y.shape == (B, 4) and cf == "cf"
    assert seen == ([("chain", 4, {"slots_clamped": checked})] if kslots else [("ip", {"slots_clamped": checked})])
