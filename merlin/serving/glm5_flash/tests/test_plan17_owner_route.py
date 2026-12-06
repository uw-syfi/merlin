"""Plan 17 (CPU): owner-rank prefill routing plumbing. The router's math is unchanged (`moe.router`); these tests pin
that `moe.ffn_fp8_prefill` uses a given routing instead of recomputing it, that the gathered ids survive the fp32
packing exactly, that the engine owner-routes only the FP8 prefill path of a MoE layer, and that the slice-wise
router of each owner's rows selects what the router of all rows selects (CPU; the device equality is step 1's job)."""

from __future__ import annotations

import torch

from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import moe


def _w(EL=9, H=64, E_=288, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"gate": torch.randn(E_, H, generator=g).to(torch.bfloat16), "bias": torch.randn(E_, generator=g) * 0.01,
            "w_gu": torch.zeros(EL, 1, 1), "slot_ids": torch.arange(EL, dtype=torch.float32) * 3}


def test_ffn_fp8_prefill_uses_given_routing(monkeypatch):
    w = _w()
    M, H = 256, 64
    x = torch.randn(M, H).to(torch.bfloat16)
    wts, ids = moe.router(x, w)
    seen = {}

    def fake_routed(x_, aff, w_, sh):
        seen["aff"] = aff
        return sh

    monkeypatch.setattr(moe, "shared_partial", lambda x_, w_: torch.zeros(x_.shape[0], x_.shape[1]))
    monkeypatch.setattr(moe, "routed_fp8_prefill", fake_routed)
    moe.ffn_fp8_prefill(x, w)
    ref = seen.pop("aff")

    def no_router(*a, **k):
        raise AssertionError("router recomputed")

    monkeypatch.setattr(moe, "router", no_router)
    moe.ffn_fp8_prefill(x, w, routing=(wts, ids.to(torch.float32)))  # the engine's gathered form: ids as fp32
    assert torch.equal(seen["aff"], ref)


def test_ids_exact_in_fp32():
    ids = torch.arange(288, dtype=torch.int32)
    assert torch.equal(ids.to(torch.float32).to(torch.int32), ids)


def test_owner_routed_dispatch():
    w = _w()
    assert E._owner_routed("auto", 16384, w)
    assert E._owner_routed("fp8_prefill", 16384, w)
    assert not E._owner_routed("auto", 64, w)  # decode: fp8_active
    assert not E._owner_routed("auto", 1024, w)  # dense_local at EL 9
    assert E._owner_routed("auto", 2048, w)
    assert not E._owner_routed("dense_local", 16384, w)
    assert not E._owner_routed("auto", 16384, {"sh_gu": None})  # dense FFN layer


def test_owner_slices_route_like_all_rows():
    w = _w(H=4096)
    x = torch.randn(4096, 4096).to(torch.bfloat16)
    wts, ids = moe.router(x, w)
    parts = [moe.router(x[r * 512:(r + 1) * 512], w) for r in range(8)]
    ow, oi = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    same = (torch.sort(oi, 1).values == torch.sort(ids, 1).values).all(1)
    assert float(same.float().mean()) >= 0.999
    assert float((ow - wts).abs().max()) < 1e-5
