"""CPU tests (no device) of round 13's expert placement (`ops/moe_placement.py`, its use in `ops/moe.py`; HANDOFF round
13, plan step 1 done deterministically: 9 experts per EP rank, no replicas) and of the fp32 MoE partials:

    python3 -m pytest -q glmflash/neuron/tests/test_moe_placement.py

- table: the engine's `moe_placement.json` is byte-identical to the shipped `placement_r13.json` and validates (header
  version 2 / 288 experts / 32 EP ranks / 9 per rank / 0 replicas; the MoE layers 3..44; per layer 32 lists of 9 ids, a
  partition of 0..287: the 42 x 32 x 9 table); corrupted tables are rejected;
- the slot mapping: `local_affinities_dense` (decode) and `local_affinities` (prefill) on a rank's `slot_ids` equal the
  plain-Python table mapping (`python_affinities`) bit for bit; over >= 1000 random routings (uniform, skewed toward a
  few hot experts, small active sets; M 32 / 64) the 32 ranks' affinities scattered back to their global ids sum EXACTLY
  to the full routing matrix (every routing weight lands once, on the rank that holds the expert);
- with small synthetic experts (a bank of 288, the production shard layout per rank in table order, a sharded shared
  expert) the 32 ranks' fp32 partials sum to the full MoE: the production decode path `ffn_fp8_active` (router on
  gate_f32 + slot mapping + a CPU routed impl), the prefill path `ffn_dense_local`, and per-rank partials over random
  routings; every partial is fp32 (round 13: no final cast);
- activation (replay): the evaluator-seed routing dump of round 12's Tick (`t12_route.npz`) through every rank's
  production slot mapping reproduces the table's `validation_seed0` active-expert statistics for `placement9` (M 32:
  max 5.833 / mean 3.316 per rank; M 64: 7.063 / 4.614; the contiguous placement: 6.335 / 7.529) and splits exactly;
- real checkpoint (skipped without /model): `shard_ffn` holds experts(L, r) in table order for layers 3 / 44 and a few
  ranks (FP8 bytes and scales of slot s equal those of expert experts(L, r)[s]; `slot_ids`, no `e0`); a MoE layer at
  world != 32 raises (no contiguous fallback);
- one graph: the decode FFN (`ffn_auto` at M 32 / 64, kernel stand-in) and the prefill FFN (`ffn_dense_local`) traced
  by dynamo for different ranks give identical FX code, compiled once for all ranks (the placement enters only as the
  `slot_ids` tensor; no integer compare in the mapping).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from merlin.serving.glm5_flash.neuron.ops import moe
from merlin.serving.glm5_flash.neuron.ops import moe_placement as PL

ROOT = Path(__file__).resolve().parents[5]
DUMP = ROOT / "campaigns/glm8k1k/round12/tick12b/t12_route.npz"  # the evaluator-seed routing dump (Tick 12)
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
R, E, K, EL = PL.EP_RANKS, PL.N_EXPERTS, moe.TOP_K, PL.EXPERTS_PER_RANK
SHA256 = "725b44b64556e72d2c91b6849d8cf3626c961bcfc5732d9a1c310778cf196767"  # placement_r13.json


# --------------------------------------------------------------------------------------------- table


def test_engine_table_is_a_byte_copy_of_the_shipped_table():
    shipped = (ROOT / PL.SOURCE).read_bytes()
    engine = PL.TABLE.read_bytes()
    assert PL.SOURCE == "campaigns/glm8k1k/round13/tick13/placement_r13.json"
    assert engine == shipped and hashlib.sha256(engine).hexdigest() == SHA256


def test_table_integrity_42_x_32_x_9_partition():
    tab = PL.table()
    assert sorted(tab) == list(PL.MOE_LAYERS) == list(range(3, 45)) and len(tab) == 42
    for L, ranks in tab.items():
        assert len(ranks) == R == 32 and all(len(r) == EL == 9 for r in ranks)
        assert sorted(e for r in ranks for e in r) == list(range(E))  # every expert exactly once
        for r in range(R):
            assert PL.experts(L, r) == list(ranks[r])
            assert torch.equal(PL.slot_ids(L, r), torch.tensor(ranks[r], dtype=torch.float32))
            assert PL.slot_ids(L, r).dtype == torch.float32 and PL.slot_ids(L, r).shape == (EL,)
        assert PL.owner(L) == {e: r for r in range(R) for e in ranks[r]}
    d = json.loads(PL.TABLE.read_text())
    assert (d["version"], d["experts"], d["ep_ranks"], d["experts_per_rank"], d["replicas_per_rank"]) == (2, 288, 32,
                                                                                                         9, 0)
    assert any(PL.experts(3, r) != list(range(9 * r, 9 * r + 9)) for r in range(R))  # not the contiguous placement
    with pytest.raises(KeyError):
        PL.experts(2, 0)  # a dense FFN layer has no placement
    with pytest.raises(ValueError):
        PL.experts(3, 32)


@pytest.mark.parametrize("corrupt", ["dup_expert", "short_rank", "missing_layer", "extra_layer", "header_version",
                                     "header_replicas", "bad_id", "float_id", "replica_keys"])
def test_corrupted_tables_are_rejected(corrupt):
    d = json.loads(PL.TABLE.read_text())
    t = d["layers"]["7"]["experts"]
    if corrupt == "dup_expert":
        t[0][0] = t[1][0]
    elif corrupt == "short_rank":
        t[5] = t[5][:8]
    elif corrupt == "missing_layer":
        del d["layers"]["44"]
    elif corrupt == "extra_layer":
        d["layers"]["2"] = d["layers"]["3"]
    elif corrupt == "header_version":
        d["version"] = 1
    elif corrupt == "header_replicas":
        d["replicas_per_rank"] = 1
    elif corrupt == "bad_id":
        t[0][0] = 288
    elif corrupt == "float_id":
        t[0][0] = float(t[0][0])
    else:  # round 12's format
        d["layers"]["7"] = {"primary": t, "replica": list(range(32)), "hot": list(range(32))}
    with pytest.raises(ValueError):
        PL.validate(d)


# --------------------------------------------------------------------------------------------- the slot mapping


def _routing(M, kind, g):
    """[M, 8] distinct global ids per row + fp32 router-like weights (positive, normalized x2.5)."""
    if kind == "uniform":
        p = torch.ones(E)
    elif kind == "skewed":  # popularity like the benchmark's: a few experts take a large share
        p = torch.full((E,), 0.2)
        p[torch.randperm(E, generator=g)[:32]] = 6.0
    else:  # "few": a small active set (many rows select the same experts; some ranks hold none)
        p = torch.zeros(E)
        p[torch.randperm(E, generator=g)[:12]] = 1.0
    ids = torch.stack([torch.multinomial(p, K, replacement=False, generator=g) for _ in range(M)]).to(torch.int32)
    w = torch.rand(M, K, generator=g) + 0.05
    return w / w.sum(-1, keepdim=True) * 2.5, ids


def _dense(wts, ids):
    D = torch.zeros(ids.shape[0], E)
    D.scatter_(1, ids.long(), wts.float())
    return D


def _scatter_back(aff, slot_ids):
    """[M, 9] slot weights -> [M, 288] at the slots' global ids."""
    D = torch.zeros(aff.shape[0], E)
    D.index_add_(1, slot_ids.long(), aff)
    return D


_SID = {}


def _sids(L):
    if L not in _SID:
        _SID[L] = [PL.slot_ids(L, r) for r in range(R)]
    return _SID[L]


ROUTINGS = [(M, kind) for M in (32, 64) for kind in ("uniform", "skewed", "few")]


@pytest.mark.parametrize("M,kind", ROUTINGS)
def test_affinities_split_exactly_over_random_routings(M, kind):
    """>= 1000 random routings over the 6 parametrizations (170 each, a random MoE layer per routing): every rank's
    decode (`local_affinities_dense`) and prefill (`local_affinities`) affinities are equal bit for bit, and the 32
    ranks' affinities scattered back to their global ids sum EXACTLY to the full routing matrix."""
    g = torch.Generator().manual_seed(1000 * M + len(kind))
    layers = list(PL.MOE_LAYERS)
    for i in range(170):
        L = layers[int(torch.randint(len(layers), (1,), generator=g))]
        wts, ids = _routing(M, kind, g)
        D = _dense(wts, ids)
        tot = torch.zeros(M, E)
        for r, sid in enumerate(_sids(L)):
            a = moe.local_affinities_dense(wts, ids, sid)
            a2, sel = moe.local_affinities(wts, ids, sid)
            assert a.shape == (M, EL) and a.dtype == torch.float32
            assert torch.equal(a.view(torch.int32), a2.view(torch.int32))  # bitwise
            assert torch.equal(sel, (a != 0).float())
            tot += _scatter_back(a, sid)
        assert torch.equal(tot, D), (L, i)  # max abs diff 0: each weight lands exactly once


@pytest.mark.parametrize("M", [32, 64])
def test_tensor_mapping_equals_the_python_table_mapping(M):
    g = torch.Generator().manual_seed(77 + M)
    for i in range(24):
        L = list(PL.MOE_LAYERS)[(7 * i) % 42]
        wts, ids = _routing(M, ("uniform", "skewed", "few")[i % 3], g)
        for r in range(R):
            want = PL.python_affinities(wts, ids, L, r)
            got = moe.local_affinities_dense(wts, ids, PL.slot_ids(L, r))
            assert torch.equal(got.view(torch.int32), want.view(torch.int32)), (L, r)


# --------------------------------------------------------------------------------------------- synthetic experts


def _synthetic_shards(L, Hs=64, Is=32, Ish=2, seed=0):
    """A bank of 288 small fp32 experts ([H, 2I] / [I, H] input-major, unit 'block scales' of one block), the real
    router shape on a small hidden size, a shared expert of 32 * Ish intermediate units sharded like the production
    shards (rank r: gate/up rows and down columns [r*Ish, (r+1)*Ish)); per rank the production dict over its 9 table
    slots (stored as fp32 stand-ins of the FP8 bytes)."""
    g = torch.Generator().manual_seed(seed)
    gu = torch.randn(E, Hs, 2 * Is, generator=g) * 0.3
    dn = torch.randn(E, Is, Hs, generator=g) * 0.3
    sg = torch.randn(R * Ish, Hs, generator=g) * 0.3
    su = torch.randn(R * Ish, Hs, generator=g) * 0.3
    sd = torch.randn(Hs, R * Ish, generator=g) * 0.3
    gate = (torch.randn(E, Hs, generator=g) * 0.5).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.1
    shards = []
    for r in range(R):
        sid = PL.slot_ids(L, r)
        idx = sid.long()
        a, b = r * Ish, (r + 1) * Ish
        shards.append(dict(gate=gate, bias=bias, gate_f32=gate.float(), w_gu=gu[idx].contiguous(),
                           w_gu_s=torch.ones(EL, 1, 1), w_dn=dn[idx].contiguous(), w_dn_s=torch.ones(EL, 1, 1),
                           sh_gu=torch.cat([sg[a:b], su[a:b]], 0), sh_gu_s=torch.ones(1, 1),
                           sh_dn=sd[:, a:b].contiguous(), sh_dn_s=torch.ones(1, 1), slot_ids=sid))
    return gu, dn, (sg, su, sd), shards


def _full_moe(x, gu, dn, shared, wts, ids):
    sg, su, sd = shared
    y = moe.swiglu(torch.cat([x @ sg.t(), x @ su.t()], -1)) @ sd.t()  # the whole shared expert
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            h = moe.swiglu(x[t:t + 1] @ gu[e]) * wts[t, j]
            y[t] += (h @ dn[e])[0]
    return y


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


@pytest.mark.parametrize("M", [32, 64])
def test_synthetic_rank_partials_sum_to_the_full_moe(M):
    """The production decode path (`ffn_fp8_active`: router on gate_f32 + `local_affinities_dense` on the rank's
    slot_ids, routed impl = the CPU `routed_dense_local`) and the prefill path (`ffn_dense_local`) of the 32 ranks sum
    to the full MoE (routed + shared) of the same routing; every rank partial is fp32 (no final cast)."""
    for L in (3, 21, 44):
        gu, dn, shared, shards = _synthetic_shards(L, seed=L)
        x = torch.randn(M, gu.shape[1], generator=torch.Generator().manual_seed(M + L))
        wts, ids = moe.router(x, shards[0], gate=shards[0]["gate_f32"])
        full = _full_moe(x, gu, dn, shared, wts, ids)
        dec = [moe.ffn_fp8_active(x, s, routed=moe.routed_dense_local) for s in shards]
        pre = [moe.ffn_dense_local(x, s) for s in shards]
        for parts in (dec, pre):
            assert all(p.dtype == torch.float32 and p.shape == (M, gu.shape[1]) for p in parts)
            assert _rel(sum(parts), full) < 1e-5
        active = [int((moe.local_affinities_dense(wts, ids, s["slot_ids"]) != 0).any(0).sum()) for s in shards]
        assert sum(active) == len(set(ids.view(-1).tolist()))  # every active expert computed on exactly one rank


@pytest.mark.parametrize("M,kind", ROUTINGS)
def test_random_routings_rank_partials_sum_to_the_full_moe(M, kind):
    """Over random routings (8 per parametrization, random MoE layers): the 32 ranks' routed partials
    (`routed_dense_local` over each rank's table slots under its production affinities) sum to the full routed MoE."""
    g = torch.Generator().manual_seed(500 + M + len(kind))
    layers = list(PL.MOE_LAYERS)
    for i in range(8):
        L = layers[int(torch.randint(len(layers), (1,), generator=g))]
        gu, dn, shared, shards = _synthetic_shards(L, seed=1000 + i)
        wts, ids = _routing(M, kind, g)
        x = torch.randn(M, gu.shape[1], generator=g)
        full = _full_moe(x, gu, dn, (shared[0] * 0, shared[1] * 0, shared[2] * 0), wts, ids)
        tot = sum(moe.routed_dense_local(x, moe.local_affinities_dense(wts, ids, s["slot_ids"]), s) for s in shards)
        assert tot.dtype == torch.float32 and _rel(tot, full) < 1e-5, (L, i)


def test_dense_layer_shards_sum_to_the_dense_ffn():
    """Dense FFN layers (no router): every rank's partial is its fp32 shard of the intermediate; they sum to the FFN."""
    _, _, (sg, su, sd), shards = _synthetic_shards(3, seed=5)
    x = torch.randn(16, 64, generator=torch.Generator().manual_seed(5))
    parts = [moe.ffn_auto(x, {k: s[k] for k in ("sh_gu", "sh_gu_s", "sh_dn", "sh_dn_s")}) for s in shards]
    full = moe.swiglu(torch.cat([x @ sg.t(), x @ su.t()], -1)) @ sd.t()
    assert all(p.dtype == torch.float32 for p in parts) and _rel(sum(parts), full) < 1e-5
    xb = x.to(torch.bfloat16)  # bf16 activations (the engine's): the shard's partial is still fp32
    w = {k: shards[0][k] for k in ("sh_gu", "sh_gu_s", "sh_dn", "sh_dn_s")}
    assert moe.shared_partial(xb, w).dtype == torch.float32 and moe.ffn_auto(xb, w).dtype == torch.float32


# --------------------------------------------------------------------------------------------- activation (replay)


def _sets_m32(x):
    """[64, 8] -> rows 0-7 and 8-15 of every DP group (the C 64 decode shape), as Tick 12's `sets_m32`."""
    a = [16 * g + j for g in range(4) for j in range(8)]
    b = [16 * g + 8 + j for g in range(4) for j in range(8)]
    return [x[a], x[b]]


def replay(npz=DUMP, seed=0):
    """The routing dump through the production slot mapping of all 32 ranks: per set (step, layer, rows) the active
    slots per rank, max / mean over ranks, averaged; the contiguous placement's max; the exact split per set."""
    d = np.load(npz)
    ids_all = torch.from_numpy(d["ids"].astype(np.int64)).to(torch.int32)
    layers = [int(v) for v in d["layers"]]
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, sets in (("M32_8rows", _sets_m32), ("M64_16rows", lambda x: [x])):
        mx, mn, cmx = [], [], []
        exact = True
        for s in range(ids_all.shape[0]):
            for li, L in enumerate(layers):
                for ids in sets(ids_all[s, li]):
                    wts = torch.rand(ids.shape, generator=g) + 0.05
                    D = torch.zeros(ids.shape[0], E)
                    c = []
                    for sid in _sids(L):
                        a = moe.local_affinities_dense(wts, ids, sid)
                        c.append(int((a != 0).any(0).sum()))
                        D += _scatter_back(a, sid)
                    exact &= bool(torch.equal(D, _dense(wts, ids)))
                    mx.append(max(c))
                    mn.append(sum(c) / R)
                    cmx.append(int(np.bincount(np.unique(ids.numpy()) // 9, minlength=R).max()))  # contiguous
        out[name] = dict(max_active=round(float(np.mean(mx)), 3), mean_active=round(float(np.mean(mn)), 3),
                         contiguous_max_active=round(float(np.mean(cmx)), 3), sets=len(mx), exact_split=exact)
    return out


def test_route_replay_reproduces_the_tables_validation():
    if not DUMP.exists():
        pytest.skip("routing dump not present")
    got = replay()
    print(json.dumps(got))
    val = json.loads(PL.TABLE.read_text())["validation_seed0"]
    for name in ("M32_8rows", "M64_16rows"):
        ref = val[name]["placement9"]
        assert (got[name]["max_active"], got[name]["mean_active"]) == (ref["max_active"], ref["mean_active"]), got
        assert got[name]["contiguous_max_active"] == val[name]["contiguous"]["max_active"]  # round 11's placement
        assert got[name]["max_active"] < got[name]["contiguous_max_active"] and got[name]["exact_split"], name
    assert (got["M32_8rows"]["max_active"], got["M64_16rows"]["max_active"]) == (5.833, 7.063)
    out = os.environ.get("GLM_PLACEMENT_REPLAY_OUT")
    if out:
        Path(out).write_text(json.dumps(got, indent=1))


# --------------------------------------------------------------------------------------------- real checkpoint


@pytest.fixture(scope="module")
def ckpt():
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir(MODEL_DIR)
    return Checkpoint(cfg.model_dir), cfg


def _expert_bytes(ck, L, e, I=2048, Hd=4096):
    q = f"layers.{L}.mlp.experts.{e}."
    gw, gs = moe._fp8_rows(ck, q + "gate_proj.weight", 0, I)
    uw, us = moe._fp8_rows(ck, q + "up_proj.weight", 0, I)
    dw, ds = moe._fp8_rows(ck, q + "down_proj.weight", 0, Hd)
    return torch.cat([gw, uw], 0).t(), torch.cat([gs, us], 0).t(), dw.t(), ds.t()


@pytest.mark.parametrize("L,r", [(3, 0), (3, 31), (44, 17)])
def test_shard_ffn_holds_the_tables_experts_in_order(ckpt, L, r):
    ck, cfg = ckpt
    w = moe.shard_ffn(ck, L, r, 32, cfg)
    assert "e0" not in w and w["slot_ids"].dtype == torch.float32
    assert w["slot_ids"].tolist() == [float(e) for e in PL.experts(L, r)]
    assert w["w_gu"].shape == (9, 4096, 4096) and w["w_dn"].shape == (9, 2048, 4096)
    assert w["w_gu"].dtype == w["w_dn"].dtype == torch.float8_e4m3fn  # FP8 stays FP8 (no BF16 copy)
    assert moe.gu_is_tiled(w)  # plan 19: gate|up stored in [128 x 4 KiB] tiles (the same bytes, permuted)
    w_gu = moe.gu_natural(w)
    for s, e in enumerate(PL.experts(L, r)):
        gu, gus, dn, dns = _expert_bytes(ck, L, e)
        assert torch.equal(w_gu[s].view(torch.uint8), gu.contiguous().view(torch.uint8)), (L, r, s, e)
        assert torch.equal(w["w_gu"][s].view(torch.uint8),
                           moe.relayout_gu(gu.contiguous()[None]).view(torch.uint8)[0]), (L, r, s, e)
        assert torch.equal(w["w_dn"][s].view(torch.uint8), dn.contiguous().view(torch.uint8)), (L, r, s, e)
        assert torch.equal(w["w_gu_s"][s], gus) and torch.equal(w["w_dn_s"][s], dns), (L, r, s, e)
    assert torch.equal(w["w_gu_sc"], moe.gu_scale_cols(w["w_gu_s"]))
    assert torch.equal(w["w_dn_sc"], moe.dn_scale_cols(w["w_dn_s"]))


def test_moe_shard_needs_world_32(ckpt):
    ck, cfg = ckpt
    for world in (16, 64):
        with pytest.raises(ValueError):
            moe.shard_ffn(ck, 3, 0, world, cfg)
    assert "w_gu" not in moe.shard_ffn(ck, 0, 0, 16, cfg)  # a dense FFN layer has no experts (any world)


def _capture(execute: bool = True):
    """A dynamo backend recording the FX code; execute=False returns zeros of the traced output shapes instead of
    running the graph (the prefill FFN would dequantize and run 9 full-size experts on CPU)."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        if execute:
            return gm.forward
        out = next(n for n in gm.graph.nodes if n.op == "output").args[0]
        metas = [(tuple(a.meta["example_value"].shape), a.meta["example_value"].dtype) for a in out]
        return lambda *args: tuple(torch.zeros(shape, dtype=dt) for shape, dt in metas)

    return graphs, backend


def test_decode_and_prefill_ffn_trace_to_one_graph_for_all_ranks(ckpt):
    """The engine compiles one region per shape for all ranks: the placement enters only as the slot_ids tensor.
    Dynamo traces of the decode FFN (`ffn_auto` at M 32 and 64, the kernels replaced by stand-ins that read every
    kernel input) and of the prefill FFN (`ffn_dense_local` at M 128) give identical FX code for ranks 0 / 31 / 13 and
    compile once per shape (the second and third ranks hit the first rank's graph); the outputs are fp32."""
    import torch._dynamo

    ck, cfg = ckpt
    shards = {r: moe.shard_ffn(ck, 3, r, 32, cfg) for r in (0, 31, 13)}

    def stand_in(x, w_gu, w_gu_sc, w_dn, w_dn_sc, G, GT, affR, item_e, n, e_first):
        s = affR.sum() + G.float().sum() + GT.float().sum() + item_e.float().sum() + n.float().sum()
        s = s + e_first.float().sum()
        return torch.zeros(2, x.shape[1], x.shape[0]) * s + w_gu_sc[:, :1].sum() * 0 + w_dn_sc[:, :1].sum() * 0

    def route_stand_in(x, gate_kpx, oh_kp, bias_r, keep, *own):  # i15 plan 21: reads every routing-kernel input
        M = x.shape[0]
        Tb = moe.item_rows(M)
        W = (oh_kp.shape[1] // 3) * (-(-M // Tb))  # plan 4: E_L 12 with the owner stage (own: hs, p_own)
        s = x.float().sum() * 0 + gate_kpx.float().sum() * 0 + oh_kp.float().sum() * 0 + bias_r.sum() * 0 + keep.sum() * 0
        for t in own:
            s = s + t.float().sum() * 0
        return (torch.zeros(W + 1, M * Tb, dtype=torch.bfloat16) + s.to(torch.bfloat16),
                torch.zeros(W, Tb * M, dtype=torch.bfloat16), torch.zeros(W, 128 * Tb) + s,
                torch.zeros(W + 1, 1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32),
                torch.zeros(1, 1, dtype=torch.int32))

    prev = moe.use_fp8_active_kernel(stand_in)
    prev_route = moe.use_route_kernel(route_stand_in)
    try:
        # plan 19: the dense_local prefill path reads the input-major gate|up (untile_gu); the engine never routes there
        nat = {r: moe.untile_gu(w) for r, w in shards.items()}
        for M, fn in ((32, moe.ffn_auto), (64, moe.ffn_auto), (128, moe.ffn_dense_local)):
            run = M <= moe.ACTIVE_MAX_M  # decode: run the traced graph (cheap with the stand-in kernel)
            torch._dynamo.reset()
            graphs, backend = _capture(run)
            f = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            x = (torch.randn(M, 4096, generator=torch.Generator().manual_seed(M)) * 0.5).to(torch.bfloat16)
            outs = {r: f(x, w) for r, w in (nat if fn is moe.ffn_dense_local else shards).items()}
            assert len(graphs) == 1, (M, len(graphs))  # one compiled graph served all three ranks
            code = graphs[0]
            # the placement enters only as tensors: slot_ids (prefill), the routing kernel's gate_kpx / oh_kp
            # (decode, i15 plan 21)
            assert ("slot_ids" in code if M > moe.ACTIVE_MAX_M else "gate_kpx" in code and "oh_kp" in code), M
            assert "e0" not in code
            per_rank = []
            for r, w in (nat if fn is moe.ffn_dense_local else shards).items():
                torch._dynamo.reset()
                g2, b2 = _capture(run)
                torch.compile(fn, backend=b2, fullgraph=True, dynamic=False)(x, w)
                per_rank.append(g2[0])
            assert per_rank[0] == per_rank[1] == per_rank[2] == code
            assert all(o.shape == (M, 4096) and o.dtype == torch.float32 for o in outs.values())
    finally:
        moe.use_fp8_active_kernel(prev)
        moe.use_route_kernel(prev_route)
        torch._dynamo.reset()
