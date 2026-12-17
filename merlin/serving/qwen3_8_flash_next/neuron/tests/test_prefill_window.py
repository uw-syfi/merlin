"""CPU, weightless: varlen window prefill (EngineConfig.prefill_varlen "window", PD_PREFILL_4C's layout at small
scale): 2 DP groups x TP4 (kv_shards 2, MoE EP8 over the 8 ranks, sequence-parallel collectives), T = 4 windows of
128 rows per group. The engine's real prefill stage list runs in 8 threads (thread collectives); the GDN mixers run
gdn_prefill (torch) on their pooled state, the MoE moe_block (torch, live mask), the QSA front / back stand-ins
(causal within the window, no cache). A step that packs several segments' chunks (one segment's consecutive chunks in
consecutive windows: state chained through its slot inside the step) must give each chunk's next id, last-layer rows
and final GDN state of each segment as the same chunks run one per step in window 0 with pad windows elsewhere."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import DEFAULT_IMPLS, EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_prefill_seq_parallel as SP

WORLD, TP, TW, NW = 8, 4, 128, 4
T = TP * TW
LAYERS = {0: "gdn", 1: "qsa", 2: "gdn"}
H, HC, V = SP.H, SP.HC, SP.V
HK = HV = 16
DIMS = gdn_ops.GDNDims(hidden=H, hk=HK // TP, hv=HV // TP, dk=16, dv=16, kconv=4)
CFG = SimpleNamespace(hidden_size=H, hc_count=HC, rms_norm_eps=1e-6)


def _ecfg(granularity="layer", shared="torch", front="window"):
    return EngineConfig(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                        tp_collective="reduce_scatter_all_gather", kv_shards=2, prefill_buckets=(T,),
                        context_buckets=(2048,), prefill_varlen="window", prefill_window=TW, granularity=granularity,
                        impls=dict(DEFAULT_IMPLS, moe_routed="einsum_all", moe_shared=shared, qsa_front=front))


class Comm(SP.Comm):
    def __init__(self):
        super().__init__()
        self.world = SP.Group(range(WORLD))
        self.tp = [SP.Group(range(g * TP, (g + 1) * TP)) for g in range(WORLD // TP)]
        self.kv = [SP.Group(range(g * 2, g * 2 + 2)) for g in range(WORLD // 2)]

    def group(self, scope):
        r = self.tls.rank
        return {"tp": self.tp[r // TP], "kv": self.kv[r // 2]}.get(scope, self.world)


def _env(rank, shared="split"):
    g = torch.Generator().manual_seed(1000)
    gr = torch.Generator().manual_seed(rank % TP)  # vocab / TP shards: the same in every DP group
    t = rank % TP
    env = {"w.head": {"embed": torch.randn(V // TP, H, generator=gr).to(SP.BF),
                      "lm_head": (torch.randn(V // TP, H, generator=gr) / H ** 0.5).to(SP.BF),
                      "vocab_start": torch.tensor([t * (V // TP)], dtype=torch.int32)},
           "w.final_hc": SP._hc_w(g, inject=False), "tp_rank": torch.tensor([t]),
           "kv_shard": torch.tensor([t % 2]), "rope_tab": torch.zeros(1)}
    for i, kind in LAYERS.items():
        env[f"w.L{i}.attn_hc"], env[f"w.L{i}.mlp_hc"] = SP._hc_w(g), SP._hc_w(g)
        gdn, moe = SP._real_layer_weights(i)
        env[f"w.L{i}.moe"] = moe_ops.shard_moe_weights(moe, rank, WORLD, ep=WORLD, shared=shared)
        if kind == "gdn":
            env[f"w.L{i}.gdn"] = gdn_ops.prepare_gdn_weights(gdn_ops.shard_gdn_weights(gdn, t, TP, HK, HV), "cpu")
            env[f"gdn_conv.L{i}"], env[f"gdn_ssm.L{i}"] = gdn_ops.new_state_pools(4, DIMS, "cpu")
        else:
            gq = torch.Generator().manual_seed(77 + i)
            env[f"w.L{i}.qsa"] = {"q": torch.randn(H, H, generator=gq) / H ** 0.5,
                                  "g": torch.randn(H, H, generator=gq) / H ** 0.5,
                                  "o_proj": (torch.randn(H, H, generator=gr) / H ** 0.5 / TP).to(SP.BF)}
            env[f"qsa_cache.L{i}"] = {}
    return env


def _step_inputs(wins, ids_of):
    """wins: W entries None | (segment, chunk index, start, n, slot)."""
    pos, ids, se, lr, nv, sl = [], [], [], [], [], []
    for w, it in enumerate(wins):
        seg, c, start, n, slot = it if it is not None else (None, 0, 0, 0, 0)
        pos.append(torch.arange(start, start + TW))
        row = ids_of[seg][start:start + n] if seg is not None else torch.zeros(0, dtype=torch.int32)
        ids.append(torch.cat([row, torch.zeros(TW - n, dtype=torch.int32)]))
        se.append(start + n), lr.append(w * TW + max(n - 1, 0)), nv.append(n), sl.append(slot)
    return {"ids": torch.cat(ids), "positions": torch.cat(pos), "seq_end": torch.tensor(se),
            "block_table": torch.zeros(NW, 8, dtype=torch.int32), "last_row": torch.tensor(lr),
            "n_valid": torch.tensor(nv), "slot": torch.tensor(sl)}


KV_WRITES = []  # the stand-in write_kv's calls: (number of windows, rows)


def _kv_rows(x, positions):
    return positions.long(), x[:, :2] + 1, x[:, 2:4] - 1  # stand-in (slots, k, v) of a deferred k / v write


def _front_proj_stub(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, defer_kv=False):
    q, gate, _, _ = SP.front_stub(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, ag=None,
                                  select_impl=None, scores_impl=None, tp_rank=None, ag_tp=None)
    return (q, gate, q, _kv_rows(x, positions)) if defer_kv else (q, gate, q)


def _front_stub(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, defer_kv=False, **k):
    out = SP.front_stub(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, **k)
    return tuple(out) + ((_kv_rows(x, positions),) if defer_kv else ())


def _write_kv_stub(cache, kvs):
    KV_WRITES.append((len(kvs), sum(int(x[0].numel()) for x in kvs)))


def _front_scores_stub(q_idx, cache, block_table):
    return q_idx.float().sum(-1).view(1, -1, 1)


def _front_select_stub(scores, positions, block_table, kv_shard, tp_rank, *, ag, ag_tp, select_impl="nki"):
    T = positions.shape[0]
    return torch.zeros(1, T, 1, dtype=torch.int32), torch.zeros(1, T, 4, dtype=torch.bool)


def _run(steps, monkeypatch, granularity="block", own=False, front="window", regroup=None):
    """steps: per step, per group, W window entries. -> per rank: per step (next ids [W], last-layer full rows) and
    the final GDN pools. granularity "op": the front as its per-window stages (stand-ins equal to the front's); own: moe_shared
    "torch_own" (the whole shared expert on the rank's own rows after the reduce-scatter); regroup: the stage list
    built at `granularity` grouped at this granularity (Engine.set_granularity after construction)."""
    comm = Comm()
    comm.patch(monkeypatch)
    monkeypatch.setattr(qsa_sh, "prefill_front", _front_stub)
    monkeypatch.setattr(qsa_sh, "prefill_front_proj", _front_proj_stub)
    monkeypatch.setattr(qsa_sh, "prefill_front_scores", _front_scores_stub)
    monkeypatch.setattr(qsa_sh, "prefill_front_select", _front_select_stub)
    monkeypatch.setattr(qsa_sh, "write_kv", _write_kv_stub)
    monkeypatch.setattr(qsa_sh, "prefill_back", SP.back_stub)
    gdn_prefill = gdn_ops.gdn_prefill
    monkeypatch.setattr(gdn_ops, "gdn_prefill", lambda *a, impl=None, **k: gdn_prefill(*a, impl="torch", **k))
    monkeypatch.setattr(gdn_ops, "gdn_dims", lambda cfg, tp: DIMS)
    ecfg = _ecfg(granularity, "torch_own" if own else "torch", front)
    weights = {"layers": {i: {"kind": k} for i, k in LAYERS.items()}}
    last = f"L{max(LAYERS)}.out"
    keep = ("next_ids", last)
    stages = P.build_stages(ecfg, CFG, weights, "prefill")
    if granularity == "op" and front == "window":
        kinds = {s.kind for s in stages}
        assert {"qsa_proj", "qsa_scores", "qsa_select", "qsa_cat"} <= kinds and "qsa_prefill_front" not in kinds, kinds
    assert ("moe_shared" in {s.kind for s in stages}) == own
    regions = P.group_regions(stages, regroup or granularity, keep)
    regions = [P.compile_region(r, compile_fn=lambda f: f) for r in regions]
    g = torch.Generator().manual_seed(3)
    ids_of = {s: torch.randint(1, V, (600,), generator=g, dtype=torch.int32) for s in "ABC"}
    out, err = {}, []

    def rank_main(rank):
        try:
            comm.tls.rank = rank
            static = _env(rank, "replicate" if own else "split")
            res = []
            for st in steps:
                live = P.moe_live_windows([[it is not None for it in grp] for grp in st], TW)
                env = dict(static) | _step_inputs(st[rank // TP], ids_of) | {"moe_live": live}
                for r in regions:
                    env.update(zip(r.outputs, r.fn(*[env[k] for k in r.inputs])))
                res.append((env["next_ids"].reshape(WORLD, -1)[rank // TP * TP].clone(),
                            comm.tp[rank // TP].all_gather(rank, env[last])))
            out[rank] = (res, {k: static[k].clone() for k in static if k.startswith(("gdn_ssm", "gdn_conv"))})
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            for grp in (comm.world, *comm.tp, *comm.kv):
                grp.bar.abort()

    th = [threading.Thread(target=rank_main, args=(r,)) for r in range(WORLD)]
    for t_ in th:
        t_.start()
    for t_ in th:
        t_.join()
    if err:
        raise err[0]
    return out


# group 0: segment A (300 tokens: 128 + 128 + 44, slot 1) and B (100, slot 2); group 1: C (434: 3 x 128 + 50, slot 1)
CHUNKS = {"A": (0, [(0, 128), (128, 128), (256, 44)], 1), "B": (0, [(0, 100)], 2),
          "C": (1, [(0, 128), (128, 128), (256, 128), (384, 50)], 1)}


def _entry(seg, c):
    grp, ch, slot = CHUNKS[seg]
    return (seg, c, ch[c][0], ch[c][1], slot)


def test_window_packed_matches_alone(monkeypatch):
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    order = {0: [("A", 0), ("A", 1), ("A", 2), ("B", 0)], 1: [("C", 0), ("C", 1), ("C", 2), ("C", 3)]}
    alone = [[[_entry(*order[g][k])] + [None] * (NW - 1) for g in (0, 1)] for k in range(4)]
    with monkeypatch.context() as mp:
        p = _run(packed, mp)
    with monkeypatch.context() as mp:
        a = _run(alone, mp)
    for rank in range(WORLD):
        g = rank // TP
        ids_p, rows_p = p[rank][0][0]
        for k, (seg, c) in enumerate(order[g]):
            ids_a, rows_a = a[rank][0][k]
            n = CHUNKS[seg][1][c][1]
            assert int(ids_p[k]) == int(ids_a[0]), (rank, seg, c)  # the head reads each window's last real row
            torch.testing.assert_close(rows_p[k * TW:k * TW + n].float(), rows_a[:n].float(), rtol=1e-2, atol=1e-2)
        for name, t in p[rank][1].items():  # every segment's slot: the state after its last chunk
            assert torch.equal(t[1:3], a[rank][1][name][1:3]), (rank, name)


def test_window_config_checks():
    import pytest

    ok = _ecfg()
    assert ok.prefill_varlen == "window" and P.moe_live_windows([[True, False]], 2).tolist() == [1, 1, 0, 0]
    for bad in (dict(prefill_buckets=(256,)), dict(moe_dispatch="all_to_all"), dict(kv_shards=1, prefill_varlen="window"),
                dict(dp_mode="replicate")):
        kw = dict(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                  tp_collective="reduce_scatter_all_gather", kv_shards=2, prefill_buckets=(T,),
                  context_buckets=(2048,), prefill_varlen="window", prefill_window=TW) | bad
        with pytest.raises(ValueError):
            EngineConfig(**kw)


def test_window_op_granularity_and_own_rows(monkeypatch):
    """Plan 48's attribution program: "op" granularity (the front as per-window stages, every stage one region) gives the
    block program's ids, rows and states bit for bit; the own-rows shared expert (moe_shared "torch_own": the routed
    BF16 partials reduce-scattered, then the whole shared expert on the rank's own rows) agrees with the sliced one to
    BF16 rounding, and is itself the same at either granularity."""
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    runs = {}
    for gran, own in (("block", False), ("op", False), ("block", True), ("op", True)):
        with monkeypatch.context() as mp:
            runs[(gran, own)] = _run(packed, mp, gran, own)
    for regroup in ("layer", "mixer", "block"):  # the op-built stage list regrouped (the job-3 attribution steps)
        with monkeypatch.context() as mp:
            runs[(f"op>{regroup}", True)] = _run(packed, mp, "op", True, regroup=regroup)
    for rank in range(WORLD):
        for own in (False, True):
            for other in ("op",) + (("op>layer", "op>mixer", "op>block") if own else ()):
                (ib, rb), (io, ro) = runs[("block", own)][rank][0][0], runs[(other, own)][rank][0][0]
                assert torch.equal(ib, io) and torch.equal(rb, ro), (rank, own, other)
                for name, t in runs[("block", own)][rank][1].items():
                    assert torch.equal(t, runs[(other, own)][rank][1][name]), (rank, own, other, name)
        (ia, ra), (ib_, rb_) = runs[("block", False)][rank][0][0], runs[("block", True)][rank][0][0]
        assert not torch.equal(ra, rb_)  # the shared expert really moved (rounding differs)
        rel = float((rb_.float() - ra.float()).norm() / ra.float().norm())
        # BF16 rounding only: on one MoE layer of these weights the sliced path is 4.3e-3 from the fp32 sum, the
        # own-rows path 2.9e-3 (its 8 partials carry no shared slice), 5.2e-3 apart; 3 layers here give ~5e-3
        assert rel < 1e-2, (rank, rel)
        assert float((ia == ib_).float().mean()) >= 0.75, (rank, ia, ib_)


def test_window_kv_once_program(monkeypatch):
    """impls qsa_front "kv_once" (plan 53's j208 finding): the window fronts defer their k / v writes to one
    `qsa_sharded.write_kv` per QSA layer and step (every window's rows); same ids, rows and states as the per-window
    writes, built at block or op granularity and regrouped (the job-3 steps). (The cache bits: test_pd_export.)"""
    steps = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
              [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    runs = {}
    for gran, front, regroup in (("block", "window", None), ("block", "kv_once", None), ("op", "kv_once", None),
                                 ("op", "kv_once", "block")):
        KV_WRITES.clear()
        with monkeypatch.context() as mp:
            runs[(gran, front, regroup)] = _run(steps, mp, gran, front=front, regroup=regroup)
        n_qsa = sum(1 for k in LAYERS.values() if k != "gdn")
        if front == "kv_once":  # one write per QSA layer per rank, every window's rows in it
            assert len(KV_WRITES) == n_qsa * WORLD and {n for n, _ in KV_WRITES} == {T // TW}, KV_WRITES
            assert {r for _, r in KV_WRITES} == {T}, KV_WRITES
        else:
            assert not KV_WRITES
    ref = runs[("block", "window", None)]
    for key in list(runs)[1:]:
        for rank in range(WORLD):
            (i0, r0), (i1, r1) = ref[rank][0][0], runs[key][rank][0][0]
            assert torch.equal(i0, i1) and torch.equal(r0, r1), (key, rank)
            for name, t in ref[rank][1].items():
                assert torch.equal(t, runs[key][rank][1][name]), (key, rank, name)
    with pytest.raises(ValueError, match="kv_once"):
        EngineConfig(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split", kv_shards=2,
                     prefill_buckets=(T,), context_buckets=(2048,), impls=dict(DEFAULT_IMPLS, qsa_front="packed"))
