"""i15 plan 2 (CPU): padded rows leave the MoE. A padded row (a prefill chunk's tail beyond n_valid, an idle group's
chunk, a decode bucket's empty row) gets routing weight 0 through `moe.keep_routing`, so every slot mapping gives it
affinity 0 and no routed kernel computes it; valid rows are unchanged bit for bit. These tests pin the plumbing: the
moe entry points apply the validity, the engine's FFN core masks the owner router's weights (prefill) or passes the
gathered validity (decode / replicated router), and the engine builds the validity columns in the right row order.
The device checks (kernel tiles, bitwise valid rows, timing) are the plan's device jobs and the self-test case
`moe_prefill_m16384_pad`."""

from __future__ import annotations

import torch

from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import moe


def _w(EL=9, H=64, E_=288, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"gate": torch.randn(E_, H, generator=g).to(torch.bfloat16), "bias": torch.randn(E_, generator=g) * 0.01,
            "w_gu": torch.zeros(EL, 1, 1), "slot_ids": torch.arange(EL, dtype=torch.float32) * 3}


def _valid(ns, T):
    return torch.cat([torch.arange(T) < n for n in ns])


def test_keep_routing_exact():
    g = torch.Generator().manual_seed(1)
    wts = torch.rand(64, 8, generator=g) + 0.01
    assert moe.keep_routing(wts, None) is wts
    v = _valid((16, 5, 0, 12), 16)
    k = moe.keep_routing(wts, v.to(torch.float32).view(-1, 1))
    assert torch.equal(k[v], wts[v])  # x 1.0: bit for bit
    assert (k[~v] == 0).all()
    aff = moe.local_affinities_dense(k, torch.randint(0, 288, (64, 8), generator=g), torch.arange(288.0))
    assert (aff[~v] == 0).all()


def test_ffn_fp8_prefill_drops_padded_rows(monkeypatch):
    w = _w()
    M, H = 256, 64
    x = torch.randn(M, H).to(torch.bfloat16)
    seen = []
    monkeypatch.setattr(moe, "shared_partial", lambda x_, w_: torch.zeros(x_.shape[0], x_.shape[1]))
    monkeypatch.setattr(moe, "routed_fp8_prefill", lambda x_, aff, w_, sh: seen.append(aff) or sh)
    v = _valid((64, 10, 0, 63), 64)
    moe.ffn_fp8_prefill(x, w)
    moe.ffn_fp8_prefill(x, w, keep=v.to(torch.float32).view(-1, 1))
    full, masked = seen
    assert torch.equal(masked[v], full[v]) and (masked[~v] == 0).all() and (full[~v] != 0).any()


def test_ffn_fp8_active_drops_padded_rows(monkeypatch):
    w = _w()
    M, H = 64, 64
    x = torch.randn(M, H).to(torch.bfloat16)
    seen = []
    monkeypatch.setattr(moe, "shared_partial", lambda x_, w_: torch.zeros(x_.shape[0], x_.shape[1]))
    routed = lambda x_, aff, w_: seen.append(aff) or torch.zeros(x_.shape[0], x_.shape[1])  # noqa: E731
    v = _valid((10, 16, 3, 0), 16)
    moe.ffn_fp8_active(x, w, routed=routed)
    moe.ffn_fp8_active(x, w, routed=routed, keep=v.to(torch.float32).view(-1, 1))
    full, masked = seen
    assert torch.equal(masked[v], full[v]) and (masked[~v] == 0).all()


def test_ffn_auto_forwards_keep_only_when_given(monkeypatch):
    w = _w()
    calls = []
    monkeypatch.setattr(moe, "ffn_fp8_active", lambda x_, w_, **kw: calls.append(("active", kw)) or 0)
    monkeypatch.setattr(moe, "ffn_fp8_prefill", lambda x_, w_, **kw: calls.append(("prefill", kw)) or 0)
    keep = torch.ones(64, 1)
    moe.ffn_auto(torch.zeros(64, 8), w)
    moe.ffn_auto(torch.zeros(64, 8), w, keep=keep)
    moe.ffn_auto(torch.zeros(2048, 8), w)
    moe.ffn_auto(torch.zeros(2048, 8), w, keep=torch.ones(2048, 1))
    assert [c[0] for c in calls] == ["active", "active", "prefill", "prefill"]
    assert calls[0][1] == {} and calls[2][1] == {}  # no validity: exactly the parent's calls
    assert calls[1][1]["keep"] is keep


def _core_setup(monkeypatch, world_rows):
    """Single-process stand-ins for the world collectives: all_gather repeats this rank's rows `world_rows` times."""
    monkeypatch.setattr(E, "_ag", lambda x, scope: torch.cat([x] * world_rows, 0))
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)


def test_ffn_core_owner_routing_masks_own_rows(monkeypatch):
    w = {"ffn": _w()}
    n_own, H = 512, 64
    _core_setup(monkeypatch, 32)  # M 16384: the owner-routed FP8 prefill path
    hn = torch.randn(n_own, H).to(torch.bfloat16)
    seen = {}

    def fake_prefill(rows, wf, routing=None, **kw):
        seen["routing"], seen["kw"] = routing, kw
        return torch.zeros(rows.shape[0], 1)

    monkeypatch.setattr(moe, "ffn_fp8_prefill", fake_prefill)
    keep = (torch.arange(n_own) < 300).to(torch.float32).view(-1, 1)
    E._ffn_core(hn, w, "auto", True)
    ref = seen["routing"][0].clone()
    E._ffn_core(hn, w, "auto", True, keep_own=keep)
    got = seen["routing"][0]
    v = keep.view(-1).bool().repeat(32)
    assert seen["kw"] == {}  # the mask is already in the gathered weights
    assert torch.equal(got[v], ref[v]) and (got[~v] == 0).all()
    assert torch.equal(seen["routing"][1], torch.cat([moe.router(hn, w["ffn"])[1].float()] * 32))  # ids untouched


def test_ffn_core_replicated_router_takes_gathered_keep(monkeypatch):
    w = {"ffn": _w()}
    _core_setup(monkeypatch, 32)  # decode: 2 rows per rank, M 64
    seen = {}
    monkeypatch.setattr(moe, "ffn_auto", lambda rows, wf, **kw: seen.update(kw) or torch.zeros(rows.shape[0], 1))
    keep_all = torch.ones(64, 1)
    E._ffn_core(torch.zeros(2, 64).to(torch.bfloat16), w, "auto", False, keep_all=keep_all)
    assert seen["keep"] is keep_all
    seen.clear()
    E._ffn_core(torch.zeros(2, 64).to(torch.bfloat16), w, "auto", False)
    assert seen == {}
    # only the own rows' validity on a replicated path (not a production combination): gathered in the region
    E._ffn_core(torch.zeros(2, 64).to(torch.bfloat16), w, "auto", False, keep_own=torch.ones(2, 1))
    assert seen["keep"].shape == (64, 1)


def _engine(group, tp_rank, tp=8, dp=4):
    eng = E.Engine.__new__(E.Engine)
    eng.group, eng.tp_rank, eng.tp, eng.dp, eng.dev = group, tp_rank, tp, dp, torch.device("cpu")
    eng._stage = {}
    return eng


def test_prefill_keep_own_rows():
    T = 4096
    ns = [4096, 2500, 3900, 0]
    for group in range(4):
        for tp_rank in range(8):
            k = _engine(group, tp_rank)._prefill_keep(T, ns)["keep_own"].view(-1)
            rows = torch.arange(tp_rank * 512, (tp_rank + 1) * 512)
            assert k.dtype == torch.float32 and torch.equal(k, (rows < ns[group]).to(torch.float32))


def test_prefill_keep_restaged_only_on_change():
    eng = _engine(1, 3)
    a = eng._prefill_keep(4096, [4096, 2500, 10, 0])["keep_own"]
    b = eng._prefill_keep(4096, [1, 2500, 4096, 4096])["keep_own"]  # same n for this group: the same tensor
    c = eng._prefill_keep(4096, [4096, 2400, 10, 0])["keep_own"]
    assert a is b and c is not a


def test_decode_keep_gathered_order():
    eng = _engine(2, 5)
    counts = [10, 16, 3, 0]
    k = eng._decode_keep(16, counts)["keep_all"].view(-1)
    # gathered order: rank r = g * tp + t holds rows [t * B / tp, (t + 1) * B / tp) of group g -> row g * B + j
    exp = torch.tensor([1.0 if j < counts[g] else 0.0 for g in range(4) for j in range(16)])
    assert torch.equal(k, exp)


def test_switch_off_and_dense_layers(monkeypatch):
    eng = _engine(0, 0)
    monkeypatch.setattr(E, "PAD_ROWS_MASKED", False)
    assert eng._prefill_keep(4096, [1, 2, 3, 4]) == {} and eng._decode_keep(16, [1, 2, 3, 4]) == {}
    meta = {"keep_own": torch.ones(1), "keep_all": torch.ones(1)}
    assert E._keep(meta, "keep_own", {"ffn": {"sh_gu": 0}}) is None  # dense FFN layer: the parent graph
    assert E._keep(meta, "keep_all", {"ffn": {"gate": 0}}) is meta["keep_all"]
