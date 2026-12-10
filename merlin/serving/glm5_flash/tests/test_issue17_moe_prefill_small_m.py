"""Issue 17 item 1 (CPU, no NKI SDK needed): the served prefill MoE dispatch by M. Integration plan 7 deleted the
`GLM_MOE_PREFILL_SMALL_M` opt-in (ipr / iprbh at 2048 < M <= 8192, a dead end: docs/KNOWN_DEAD_ENDS.md "Prefill MoE"),
so the dispatch has no environment switch: ipz (fp32 kernel + one cast on a bf16 partial) at M <= 8192, ipr / its bf16
twin iprbh above."""

from __future__ import annotations

import inspect

import pytest

from merlin.serving.glm5_flash.neuron.ops import moe

MS = (1025, 2048, 2049, 4096, 8192, 8193, 16384, 32768)
MAIN = {
    1025: ("fp8_prefill_ipz", False),
    2048: ("fp8_prefill_ipz", False),
    2049: ("fp8_prefill_ipz", False),
    4096: ("fp8_prefill_ipz", False),
    8192: ("fp8_prefill_ipz", False),
    8193: ("fp8_prefill_ipr", True),
    16384: ("fp8_prefill_ipr", True),
    32768: ("fp8_prefill_ipr", True),
}


def test_served_dispatch_without_a_flag():
    assert {M: (moe.prefill_kernel_name(M), moe.prefill_kernel_name(M) in moe.PREFILL_BF16) for M in MS} == MAIN
    assert moe.PREFILL_BY_M == ((8192, "fp8_prefill_ipz"), (16384, "fp8_prefill_ipr"), (32768, "fp8_prefill_ipr"))
    assert moe.PREFILL_BF16["fp8_prefill_ipr"] == "fp8_prefill_iprbh"
    src = inspect.getsource(moe)
    assert "GLM_MOE_PREFILL_SMALL_M\"" not in src and not hasattr(moe, "PREFILL_SMALL_M")
    assert "os.environ" not in src


def test_explicit_kernel_unchanged(monkeypatch):
    """A PREFILL_KERNEL named explicitly (benches, tests) is served at every M, with its bf16 twin if it has one."""
    monkeypatch.setattr(moe, "PREFILL_KERNEL", "fp8_prefill_ipr")
    assert moe.prefill_kernel_name(700) == "fp8_prefill_ipr"
    assert moe.prefill_kernel_name(700) in moe.PREFILL_BF16
    monkeypatch.setattr(moe, "PREFILL_KERNEL", "fp8_prefill_ipz")
    assert moe.prefill_kernel_name(700) not in moe.PREFILL_BF16


def test_ffn_takes_the_fp32_kernel_plus_cast_unless_twin_available(monkeypatch):
    """`ffn_fp8_prefill(bf16=True)` falls back to fp32 FFN + cast iff `prefill_kernel_name(M)` has no bf16 twin."""
    import torch

    seen = []

    def fp32_ffn(x_all, w, routing=None, keep=None, bf16=False):
        seen.append(bf16)
        return torch.zeros(x_all.shape[0], 4)

    real = moe.ffn_fp8_prefill
    monkeypatch.setattr(
        moe,
        "ffn_fp8_prefill",
        lambda x_all, w, routing=None, keep=None, bf16=False: (
            fp32_ffn(x_all, w, routing, keep, bf16) if not bf16 else real(x_all, w, routing, keep, bf16)
        ),
    )
    monkeypatch.setattr(moe, "is_pc", lambda w: False)
    for kname, has_twin in (("fp8_prefill_ipz", False), ("fp8_prefill_ipr", True)):
        monkeypatch.setattr(moe, "PREFILL_KERNEL", kname)
        monkeypatch.setattr(moe, "shared_partial", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("twin path")))
        seen.clear()
        x = torch.zeros(1024, 4)
        if has_twin:
            with pytest.raises(RuntimeError, match="twin path"):
                moe.ffn_fp8_prefill(x, {"gate": None}, None, None, True)
        else:
            out = moe.ffn_fp8_prefill(x, {"gate": None}, None, None, True)
            assert out.dtype == torch.bfloat16 and seen == [False]
