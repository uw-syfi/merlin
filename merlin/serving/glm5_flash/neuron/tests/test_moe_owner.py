"""CPU tests (no device) of glm-8k1k-i15-gpu plan 4: decode expert copies with the per-step owner choice in the decode
routing kernel (`moe_route_nki.moe_route_own_tkg`, the production `wrap_nki(nki.jit(...))` call on the LNC2 grid under
the NKI CPU simulator; `moe_placement` "decode copy slots").

    python3 -m pytest -q glmflash/neuron/tests/test_moe_owner.py

  table     moe_decode_copies.json validates (sources are home experts, distinct per rank), the 12 decode / 13 stack
            slot lists, the validator rejects broken tables
  rule      `owner_reference` on random and skewed routings: exact cover over the 32 ranks, loads conserved, the
            max load never above today's, deterministic
  consts    `owner_hs` / `owner_map` against explicit loops
  kernel    M 8 / 16 / 32 / 64 x routings x keep masks on real (layer, rank) tables: `route_audit` (exact top-8, tables
            bit for bit `row_items` with item_e = weight rows, aff = the normalization x keep x own) and `owner_audit`
            (flags and owner mask bit for bit the Python rule, exact cover)
  cover     one routing on all 32 ranks' kernels: every selected (row, expert) weight is computed by exactly one rank,
            with the full routing weight
  fused     `ffn_fp8_active` dispatches the owner form and the routed kernel reads the 13-row stack (item_e rows)
"""

from __future__ import annotations

import copy
import json
import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL  # noqa: E402

E, H = 288, 4096
sim = pytest.mark.skipif(moe._ROUTE_OWN is None, reason="nki / libtorch_neuronx_lite not importable")


def test_table_and_slots():
    t = PL.decode_table()
    assert sorted(t) == list(PL.MOE_LAYERS)
    for L in (3, 20, 44):
        for r in (0, 5, 31):
            de = PL.decode_experts(L, r)
            assert len(de) == 12 and de[:9] == PL.experts(L, r) and len(set(de)) == 12
            assert PL.stack_experts(L, r) == PL.prefill_experts(L, r) + de[9:]
            for g, sg in enumerate(PL.OWNER_SIG):
                s = (r - sg) % 32
                assert de[9 + g] == t[L][g][s] and de[9 + g] in PL.experts(L, s)
    assert PL.decode_slot_rows() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]


def test_validator_rejects():
    d = json.loads(PL.DECODE_TABLE.read_text())
    PL.validate_decode(d)
    bad = copy.deepcopy(d)
    bad["layers"]["3"]["src"][0][0] = PL.experts(3, 1)[0]  # not a home expert of rank 0
    with pytest.raises(ValueError):
        PL.validate_decode(bad)
    bad = copy.deepcopy(d)
    bad["layers"]["3"]["src"][1][4] = bad["layers"]["3"]["src"][0][4]  # duplicate source of rank 4
    with pytest.raises(ValueError):
        PL.validate_decode(bad)
    bad = copy.deepcopy(d)
    bad["sigma"] = [16, 8, 2]
    with pytest.raises(ValueError):
        PL.validate_decode(bad)


def routing(M: int, seed: int, skew: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(M, E, generator=g)
    if skew:
        logits[:, torch.randperm(E, generator=g)[:12]] += skew
    ids = logits.topk(8, dim=1).indices
    sel = torch.zeros(M, E, dtype=torch.int64)
    sel[torch.arange(M).view(M, 1), ids] = 1
    return sel


@pytest.mark.parametrize("M,skew", [(8, 0.0), (32, 0.0), (64, 0.0), (64, 2.0), (64, 4.0), (32, 3.0)])
def test_rule_exact_cover(M, skew):
    for seed in range(6):
        L = PL.MOE_LAYERS[seed * 7 % 42]
        sel = routing(M, seed + 10 * M, skew)
        Tb = moe.item_rows(M)
        moved, load = PL.owner_reference(sel, L, Tb)
        assert PL.exact_cover(moved, L, sel.tolist())
        n = sel.sum(0).tolist()
        c = [-(-v // Tb) for v in n]
        own = PL.owner(L)
        base = [0] * 32
        for e in range(E):
            base[own[e]] += c[e]
        assert sum(load) == sum(base) and max(load) <= max(base)
        assert PL.owner_reference(sel, L, Tb) == (moved, load)
        keep = [1] * M
        keep[0] = 0  # padded rows leave the counts
        mv_k, _ = PL.owner_reference(sel, L, Tb, keep)
        sel0 = sel.clone()
        sel0[0] = 0
        assert mv_k == PL.owner_reference(sel0, L, Tb)[0]


def test_consts_layout():
    L, r = 7, 13
    hs = PL.owner_hs(L)
    po = PL.owner_map(L, r)
    assert hs.shape == (128, 384) and hs.dtype == torch.bfloat16 and po.shape == (97, 12)
    full = hs.view(128, 3, 128).permute(1, 0, 2).reshape(384, 128)[:E].float()
    own, src = PL.owner(L), PL.decode_table()[L]
    for e in range(E):
        want = torch.zeros(128)
        want[own[e]] = 1
        for g in range(3):
            for s in range(32):
                if src[g][s] == e:
                    want[32 * (g + 1) + s] = 1
        assert torch.equal(full[e], want), e
    # own = flags @ P + P[96] equals owned_slots for random flag patterns
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        moved = (torch.rand(3, 32, generator=g) < 0.4).tolist()
        f = torch.tensor([float(x) for gg in moved for x in gg] + [1.0])
        assert (f @ po.float()).tolist() == [float(x) for x in PL.owned_slots(moved, L, r)]


def shard(L: int, rank: int, seed: int, kind: str = "random"):
    """A synthetic router (gate, bias) with (L, rank)'s real decode slot lists and owner constants."""
    g = torch.Generator().manual_seed(seed)
    gate = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.01
    if kind == "hot":  # a few experts on (nearly) every row: overflow items, uneven loads
        bias[torch.tensor(PL.experts(L, rank)[:2] + PL.experts(L, (rank + 3) % 32)[:3])] += 1.0
    w = dict(gate=gate, bias=bias, slot_ids=PL.slot_ids(L, rank))
    w.update(PL.decode_slot_tensors(L, rank))
    w.update(moe.route_consts(gate, bias, w["dec_slot_ids"]))
    return w


def rows(M: int, seed: int):
    return torch.randn(M, H, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def pad_keep(M: int):
    tb = moe.item_rows(M)
    return torch.tensor([[0.0 if t % tb >= tb - 2 else 1.0] for t in range(M)])


KCASES = [(M, kind, keep, L, r) for (M, L, r) in ((8, 3, 0), (16, 11, 9), (32, 25, 17), (64, 44, 31), (64, 3, 6))
          for kind in ("random", "hot") for keep in ("all", "pad")]


@sim
@pytest.mark.parametrize("M,kind,keep,L,r", KCASES)
def test_kernel_owner(M, kind, keep, L, r):
    w = shard(L, r, M + r, kind)
    x = rows(M, 300 + M)
    k = pad_keep(M) if keep == "pad" else None
    outs = [o.cpu() for o in moe.route_tables(x, w, k, debug=True)]
    assert len(outs) == 12 and outs[6].shape == (M, 12) and outs[11].shape == (M, 97)
    a = moe.route_audit(x, w, k, outs)
    assert a["ok"] and a["local_scores_bitwise"], a
    oa = moe.owner_audit(outs, L, r, k)
    assert oa["ok"], oa
    # the non-debug kernel's tables equal the debug kernel's
    t = [o.cpu() for o in moe.route_tables(x, w, k)]
    assert all(torch.equal(p, q) for p, q in zip(t, outs[:6]))


@sim
def test_kernel_cover_all_ranks():
    """One routing (same rows, same router) on all 32 ranks' owner kernels: every selected (row, expert) pair's weight
    appears on exactly one rank, equal to the full routing's weight of that pair."""
    L, M = 9, 32
    base = shard(L, 0, 5, "hot")
    x = rows(M, 77)
    k = pad_keep(M)
    got = torch.zeros(M, E)
    hits = torch.zeros(M, E, dtype=torch.int64)
    full = None
    for r in range(32):
        w = dict(base, slot_ids=PL.slot_ids(L, r))
        w.update(PL.decode_slot_tensors(L, r))
        w.update(moe.route_consts(base["gate"], base["bias"], w["dec_slot_ids"]))
        outs = [o.cpu() for o in moe.route_tables(x, w, k, debug=True)]
        assert moe.owner_audit(outs, L, r, k)["ok"]
        aff = outs[6]
        for j, e in enumerate(PL.decode_experts(L, r)):
            nz = aff[:, j] != 0
            got[nz, e] += aff[nz, j]
            hits[:, e] += nz.long()
        if full is None:  # the full routing weights from rank 0's own scores (route_audit's reference)
            mk, sc = outs[8], outs[9]
            sel = (mk == moe.ROUTE_MARK)
            s = (sc[:, :E] * sel).sum(1, keepdim=True)
            full = (sc[:, :E] * sel) / (s + 1e-20) * moe.SCALING * k
    assert int(hits.max()) <= 1
    assert torch.equal(hits.bool(), full != 0)
    assert float((got - full).abs().max() / full.abs().max()) <= 1e-6


@sim
def test_fused_dispatch_reads_stack(monkeypatch):
    """`ffn_fp8_active` takes the owner form; the routed kernel gets the 13-row stack and item_e names its rows."""
    L, r, M = 5, 2, 16
    w = shard(L, r, 3, "hot")
    E13 = 13
    w.update(w_gu13=torch.zeros(E13, H, 2 * moe.MOE_INTER, dtype=torch.float8_e4m3fn),
             w_dn13=torch.zeros(E13, moe.MOE_INTER, H, dtype=torch.float8_e4m3fn),
             w_gu_sc13=torch.zeros(E13, 2 * 128 * 32 * 2), w_dn_sc13=torch.zeros(E13, 128 * 16 * 4))
    w["w_gu13"] = w["w_gu13"]  # (input-major zeros: any layout)
    seen = {}

    def fake(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n_items, e_first):
        seen.update(rows=w_gu.shape[0], sc=w_gu_sc.shape[0], item_e=item_e.clone(), n=int(n_items),
                    e_first=int(e_first))
        return torch.zeros(2, H, x.shape[0])

    prev = moe.use_fp8_active_kernel(fake)
    try:
        x = rows(M, 9)
        y = moe.routed_fp8_active_fused(x, w, None)
    finally:
        moe.use_fp8_active_kernel(prev)
    assert y.shape == (M, H) and seen["rows"] == 13 and seen["sc"] == 13
    outs = [o.cpu() for o in moe.route_tables(x, w, None, debug=True)]
    aff = outs[6]
    rows_ = PL.decode_slot_rows()
    ref = moe.row_items(aff, moe.item_rows(M), rows_)
    assert torch.equal(seen["item_e"], ref[3]) and seen["n"] == int(ref[4])
    assert seen["e_first"] == int(moe.first_item_expert(aff, moe.item_rows(M), rows_))
    assert 9 not in seen["item_e"][: seen["n"]].view(-1).tolist()  # the prefill copy row is never a decode item
