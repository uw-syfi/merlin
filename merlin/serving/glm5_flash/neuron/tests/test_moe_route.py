"""CPU tests (no device) of i15 plan 21's decode routing kernel `ops/moe_route_nki.moe_route_tkg` (`moe.route_tables`,
the production `wrap_nki(nki.jit(...))` call on the LNC2 grid under the NKI CPU simulator) and its use by the decode
FFN (`moe.ffn_fp8_active` -> `moe.routed_fp8_active_fused`).

    python3 -m pytest -q glmflash/neuron/tests/test_moe_route.py

  layouts   `router_kpx` / `slot_onehot_kp` / `route_consts` against explicit loops
  exact     (`moe.route_audit`) M 8 / 32 / 64 x routings (random, local-heavy, mixed) x keep masks: exactly 8 marked
            experts per row, the exact top-8 of the kernel's own fp32 choice values, the local score copies bitwise,
            aff = the normalization of its own scores (ulp-level) x keep, padded rows 0, and G / GT / affR / item_e /
            n_items / e_first bit for bit `row_items` / `first_item_expert` of its own aff (dtype, shape, values)
  ties      exact ties at the 8th place (10 identical experts): the 8 lowest ids win
  edge      every row padded (n = 0: e_first 0, item_e 0, G 0), one valid row with one local slot, one local expert
            from every row (several items of one expert)
  fp64      the selected sets against the fp64 reference: any difference is a near tie (gap <= 2 delta)
  det/iso   two calls bit for bit; row 0's choice / marks / aff unchanged when rows 1.. are replaced or permuted
  real      (needs /model) layer 3, the critical EP32 rank's shard: the checks above, and the decode FFN partial through
            the routing kernel against the torch-glue control (`ROUTE_KERNEL = False`) on the same simulated routed
            kernel: same routing, rel err <= 1e-5
  dispatch  `ffn_fp8_active` calls the routing kernel by default and the torch glue under ROUTE_KERNEL = False, with a
            `routed` override or without the kernel's constants
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import moe  # noqa: E402

E, H, EL = 288, 4096, 9
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
SLOTS = torch.tensor([3.0, 17, 40, 41, 100, 150, 200, 250, 287])

pytestmark = pytest.mark.skipif(moe._ROUTE is None, reason="nki / libtorch_neuronx_lite not importable")


def shard(seed: int = 0, slots=SLOTS, kind: str = "random"):
    """A synthetic router shard: gate [E, H] bf16, bias [E], slot_ids + the kernel's constants."""
    g = torch.Generator().manual_seed(seed)
    gate = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.01
    if kind == "local":  # 8 of the 9 local experts win every row (several items per expert)
        bias[slots[:8].long()] += 1.0
    elif kind == "mixed":
        bias[slots[[0, 2, 4, 6, 8]].long()] += 0.03
    elif kind == "hot":  # one local expert (slot 5) + 7 remote ones on every row
        bias[slots[5].long()] += 1.0
        bias[torch.tensor([1, 2, 5, 6, 7, 8, 9])] += 1.0
    w = dict(gate=gate, bias=bias, slot_ids=slots.clone())
    w.update(moe.route_consts(gate, bias, slots))
    return w


def rows(M: int, seed: int):
    return torch.randn(M, H, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def pad_keep(M: int, every: int = 16, pad=(14, 15)):
    return torch.tensor([[0.0 if t % every in pad else 1.0] for t in range(M)])


def call(x, w, keep):
    return [o.cpu() for o in moe.route_tables(x, w, keep, debug=True)]


def test_layouts():
    w = shard(1)
    kp = w["gate_kpx"]
    gx = torch.cat([w["gate"], w["gate"][SLOTS.long()]], 0)
    assert kp.shape == (128, 32 * (E + EL)) and kp.dtype == torch.bfloat16
    for k, kb, c in [(0, 0, 0), (5, 3, 17), (127, 31, E + EL - 1), (64, 7, E + 2)]:
        assert kp[k, kb * (E + EL) + c] == gx[c, kb * 128 + k]
    oh = w["oh_kp"]
    assert oh.shape == (128, 3 * EL) and oh.dtype == torch.bfloat16 and float(oh.sum()) == EL
    for j, e in enumerate(SLOTS.long().tolist()):
        assert oh[e % 128, (e // 128) * EL + j] == 1.0
    assert w["bias_r"].shape == (moe.ACTIVE_MAX_M, E) and torch.equal(w["bias_r"][37], w["bias"])


CASES = [(M, kind, keep) for M in (8, 32, 64, 128) for kind in ("random", "local", "mixed", "hot")
         for keep in ("all", "pad")]


@pytest.mark.parametrize("M,kind,keep", CASES)
def test_exact_routing_and_tables(M, kind, keep):
    w = shard(M, kind=kind)
    x = rows(M, 100 + M)
    k = pad_keep(M, every=min(16, M), pad=(min(16, M) - 2, min(16, M) - 1)) if keep == "pad" else None
    outs = call(x, w, k)
    a = moe.route_audit(x, w, k, outs)
    assert a["ok"] and a["local_scores_bitwise"], a
    vs = moe.route_vs_reference(x, w, outs)
    assert vs["ok"], vs
    if kind == "local":
        assert a["n_items"] >= 8, a


def test_exact_ties_lower_id_wins():
    """10 experts with identical gate rows and biases (all far above the rest): exactly equal choice values at the
    8th / 9th place on every row; the 8 lowest ids are selected."""
    w = shard(3)
    tied = torch.tensor([2, 9, 17, 40, 41, 60, 100, 150, 151, 287])
    w["gate"][tied] = w["gate"][tied[0]].clone()
    w["bias"][tied] = 1.0
    w.update(moe.route_consts(w["gate"], w["bias"], SLOTS))
    x = rows(64, 5)
    outs = call(x, w, None)
    a = moe.route_audit(x, w, None, outs)
    assert a["ok"] and a["ties_at_8th"] == 64, a
    sel = outs[8] == moe.ROUTE_MARK
    assert torch.equal(torch.nonzero(sel[0]).view(-1), tied[:8]) and bool((sel == sel[0:1]).all())


def test_all_padded_and_single_slot():
    w = shard(4, kind="local")
    x = rows(64, 7)
    outs = call(x, w, torch.zeros(64, 1))
    a = moe.route_audit(x, w, torch.zeros(64, 1), outs)
    G, GT, affR, item_e, n, e_first = outs[:6]
    assert a["ok"] and int(n) == 0 and int(e_first) == 0 and not G.any() and not GT.any() and not affR.any()
    assert not item_e.any() and not outs[6].any()
    keep = torch.zeros(64, 1)
    keep[37] = 1.0
    w = shard(4, kind="hot")
    outs = call(x, w, keep)
    a = moe.route_audit(x, w, keep, outs)
    assert a["ok"] and a["n_items"] == 1 and a["e_first"] == 5, a
    assert int((outs[6] != 0).sum()) == 1 and outs[6][37, 5] != 0


def test_hot_expert_several_items():
    w = shard(6, kind="hot")
    x = rows(64, 8)
    outs = call(x, w, None)
    a = moe.route_audit(x, w, None, outs)
    assert a["ok"] and a["e_first"] == 5 and a["n_items"] >= 4, a  # 64 rows of slot 5 = 4 items of 16


def test_deterministic_and_isolated():
    w = shard(9, kind="mixed")
    x = rows(64, 11)
    k = pad_keep(64)
    o1, o2 = call(x, w, k), call(x, w, k)
    assert all(torch.equal(a, b) for a, b in zip(o1, o2))
    x2 = rows(64, 12)
    x2[0] = x[0]
    k2 = k.clone()
    k2[1:] = 1.0 - k2[1:]
    o3 = call(x2, w, k2)
    perm = torch.randperm(63, generator=torch.Generator().manual_seed(1)) + 1
    xp = x.clone()
    xp[1:] = x[perm]
    o4 = call(xp, w, k)
    for o in (o3, o4):  # aff, choice, marked, scores of row 0
        assert all(torch.equal(o[i][0], o1[i][0]) for i in (6, 7, 8, 9))


@pytest.fixture(scope="module")
def real():
    if not os.path.isdir(MODEL_DIR):
        pytest.skip(f"no checkpoint at {MODEL_DIR}")
    from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL
    from merlin.serving.glm5_flash.neuron.tests.test_moe import ffn_input
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    ck = Checkpoint(cfg.model_dir)
    L = 3
    x = ffn_input(ck, cfg, L, 64)
    gate = ck.raw(f"layers.{L}.mlp.gate.weight").to(torch.bfloat16)
    bias = ck.raw(f"layers.{L}.mlp.gate.e_score_correction_bias").float()
    _, idx = moe.top8_fp64(x, gate, bias)
    owner = PL.owner(L)
    rank = int(torch.bincount(torch.tensor([owner[int(e)] for e in idx.reshape(-1)]), minlength=32).argmax())
    return x, moe.shard_ffn(ck, L, rank, 32, cfg), rank


def test_real_layer3_routing(real):
    x, w, rank = real
    for M, k in ((64, pad_keep(64)), (32, pad_keep(32, 8, (7,))), (64, None)):
        outs = call(x[:M], w, k)
        a = moe.route_audit(x[:M], w, k, outs)
        vs = moe.route_vs_reference(x[:M], w, outs)
        assert a["ok"] and vs["ok"] and a["n_items"] > 0, (rank, a, vs)


def test_real_layer3_ffn_vs_torch_glue(real, monkeypatch):
    """The decode FFN partial through the routing kernel vs the torch-glue control, both on the simulated routed
    kernel: the same work items and (ulp-level) the same weights."""
    x, w, _ = real
    keep = pad_keep(64)
    y = moe.ffn_fp8_active(x, w, keep=keep)
    if moe.owner_on(w):  # glm-8k1k-i15-gpu plan 4: the rank's OWNED 12 decode slots, read from the 13-row stack
        from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

        own = call(x, w, keep)[10][0:1]
        wts, ids = moe.router(x, w, gate=w["gate_f32"])
        aff = moe.local_affinities_dense(moe.keep_routing(wts, keep), ids, w["dec_slot_ids"]) * own
        rows_ = PL.decode_slot_rows()
        ws = {k: w[k + "13"][rows_] for k in moe.stack_keys(w, "13")}
        ws[moe.GU_TILED] = w[moe.GU_TILED]
        y0 = moe.routed_fp8_active(x, aff, ws) + moe.shared_partial(x, w)
    else:
        monkeypatch.setattr(moe, "ROUTE_KERNEL", False)
        y0 = moe.ffn_fp8_active(x, w, keep=keep)
    err = float((y - y0).norm() / y0.norm())
    assert y.isfinite().all() and err <= 1e-5, err
    assert torch.equal(y[keep.view(-1) == 0], y0[keep.view(-1) == 0])  # padded rows: the shared partial only


def test_dispatch(monkeypatch):
    w = shard(2)
    w.update(sh_gu=None)
    calls = []
    monkeypatch.setattr(moe, "shared_partial", lambda x, w_: torch.zeros(x.shape[0], H))
    monkeypatch.setattr(moe, "routed_fp8_active_fused", lambda x, w_, keep=None: calls.append("kernel") or
                        torch.zeros(x.shape[0], H))
    monkeypatch.setattr(moe, "routed_fp8_active", lambda x, aff, w_: calls.append("glue") or torch.zeros(x.shape[0], H))
    x = rows(32, 1)
    moe.ffn_fp8_active(x, w)
    moe.ffn_fp8_active(x, w, routed=lambda x_, a, w_: calls.append("override") or torch.zeros(32, H))
    moe.ffn_fp8_active(x, {k: v for k, v in w.items() if k != "gate_kpx"})
    monkeypatch.setattr(moe, "ROUTE_KERNEL", False)
    moe.ffn_fp8_active(x, w)
    assert calls == ["kernel", "override", "glue", "glue"], calls
    assert moe.ffn_auto.__code__.co_names.count("ffn_fp8_active") >= 1
