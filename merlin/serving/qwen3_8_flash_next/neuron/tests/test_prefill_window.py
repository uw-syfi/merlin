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
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_chunk_pd as qsa_ck
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_gdn_prefill_wy as WY
from merlin.serving.qwen3_8_flash_next.neuron.tests import test_prefill_seq_parallel as SP

WORLD, TP, TW, NW = 8, 4, 128, 4
T = TP * TW
LAYERS = {0: "gdn", 1: "qsa", 2: "gdn"}
H, HC, V = SP.H, SP.HC, SP.V
HK = HV = 16
DIMS = gdn_ops.GDNDims(hidden=H, hk=HK // TP, hv=HV // TP, dk=16, dv=16, kconv=4)
CFG = SimpleNamespace(hidden_size=H, hc_count=HC, rms_norm_eps=1e-6)


def _ecfg(granularity="layer", shared="torch", front="window", gdn="nki", back="auto", qsa_back="window"):
    extra = {"qsa_back": qsa_back} if qsa_back != "window" else {}  # plan 70's key: absent by default
    return EngineConfig(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                        tp_collective="reduce_scatter_all_gather", kv_shards=2, prefill_buckets=(T,),
                        context_buckets=(2048,), prefill_varlen="window", prefill_window=TW, granularity=granularity,
                        impls=dict(DEFAULT_IMPLS, moe_routed="einsum_all", moe_shared=shared, qsa_front=front,
                                   gdn_prefill=gdn, qsa_prefill_attn=back, **extra))


class Comm(SP.Comm):
    def __init__(self):
        super().__init__()
        self.world = SP.Group(range(WORLD))
        self.tp = [SP.Group(range(g * TP, (g + 1) * TP)) for g in range(WORLD // TP)]
        self.kv = [SP.Group(range(g * 2, g * 2 + 2)) for g in range(WORLD // 2)]

    def group(self, scope):
        r = self.tls.rank
        return {"tp": self.tp[r // TP], "kv": self.kv[r // 2]}.get(scope, self.world)


def _env(rank, shared="split", wy=False):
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
            if wy:  # gdn_prefill "nki_wy" through the torch emulation of its kernel (its weight layout)
                env[f"w.L{i}.gdn"] = WY.wy_test_weights(env[f"w.L{i}.gdn"])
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


def _back_h0_stub(q, groups, cache, positions, block_table, kv_shard, *, ag, seq_end=None):
    """Stand-in of the split back's half-0 region (`qsa_sh.prefill_back_h0`): q as q12, partials that carry the
    window's own operands into half 1's region."""
    z = q.float().sum((-1, -2)) * 0
    return q * 1, z + positions.float(), z + groups.float().sum((0, -1)), z + block_table.float().sum()


def _back_h1_stub(q12, o0, m0, l0, gate, groups, cache, positions, block_table, kv_shard, o_w, *, ag, rs,
                  seq_end=None):
    """Stand-in of the split back's half-1 region: `back_stub` of the window, provided half 0's partials are its."""
    assert torch.equal(o0, positions.float()) and torch.equal(m0, groups.float().sum((0, -1)))
    assert bool((l0 == block_table.float().sum()).all())
    return SP.back_stub(q12, gate, groups, None, cache, positions, block_table, kv_shard, o_w, ag=ag, rs=rs,
                        attn_impl="union_pd")


CHUNK_CALLS = set()  # plan 70's stand-ins called: front / proj / scores / select / back / h0 / h1


def _wins(T_, window):
    return [(i, slice(i * window, (i + 1) * window)) for i in range(T_ // window)]


def _cat(outs, dims):
    return tuple(torch.cat([o[k] for o in outs], d) for k, d in enumerate(dims))


def _chunk_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, window, kv_once=True):
    outs = [_front_proj_stub(x[sl], w, cache, rope_tab, positions[sl], seq_end[i:i + 1], block_table[i], kv_shard,
                             defer_kv=True) for i, sl in _wins(x.shape[0], window)]
    qsa_sh.write_kv(cache, [o[3] for o in outs])  # one k / v write for the chunk
    return _cat(outs, (0, 0, 0)) + (torch.zeros(len(outs), 1, 1),)


def _chunk_scores(q_idx, ctx, block_table, *, window):
    return torch.cat([_front_scores_stub(q_idx[sl], None, block_table[i]) for i, sl in _wins(q_idx.shape[0], window)],
                     1)


def _chunk_select(scores, positions, block_table, kv_shard, tp_rank, *, ag, ag_tp, select_impl="nki_pf", form=None):
    return _front_select_stub(scores, positions, block_table, kv_shard, tp_rank, ag=ag, ag_tp=ag_tp)


def _chunk_stubs(mp):
    """Stand-ins of plan 70's entry points (ops/qsa_chunk_pd.py): each the window stand-ins over the windows, so the
    chunk program's step equals the window program's bit for bit when its wiring (arguments, names, stages) is."""
    def rec(name, f):
        def g(*a, **k):
            CHUNK_CALLS.add(name)
            return f(*a, **k)
        return g

    def front(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, ag_tp, tp_rank, window,
              select_impl="nki_pf", kv_once=True, form=None):
        q, gate, qi, ctx = _chunk_proj(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, window=window)
        g, v = _chunk_select(_chunk_scores(qi, ctx, block_table, window=window), positions, block_table, kv_shard,
                             tp_rank, ag=ag, ag_tp=ag_tp)
        return q, gate, g, v

    def back(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, window, attn_impl,
             oproj=None, seq_end=None):
        return torch.cat([SP.back_stub(q[sl], gate[sl], groups[:, sl], valid[:, sl], cache, positions[sl],
                                       block_table[i], kv_shard, o_w, ag=ag, rs=rs, attn_impl=attn_impl)
                          for i, sl in _wins(q.shape[0], window)], 0)

    def h0(q, groups, cache, positions, block_table, kv_shard, *, ag, window, seq_end=None):
        outs = [_back_h0_stub(q[sl], groups[:, sl], cache, positions[sl], block_table[i], kv_shard, ag=ag)
                for i, sl in _wins(q.shape[0], window)]
        return _cat([o[:3] + (o[3].expand(o[1].shape),) for o in outs], (0, 0, 0, 0))  # l0: per row

    def h1(q12, o0, m0, l0, gate, groups, cache, positions, block_table, kv_shard, o_w, *, ag, rs, window,
           oproj=None, seq_end=None):
        return torch.cat([_back_h1_stub(q12[sl], o0[sl], m0[sl], l0[sl], gate[sl], groups[:, sl], cache,
                                        positions[sl], block_table[i], kv_shard, o_w, ag=ag, rs=rs)
                          for i, sl in _wins(q12.shape[0], window)], 0)

    for name, f in (("prefill_front_chunk", rec("front", front)),
                    ("prefill_front_chunk_proj", rec("proj", _chunk_proj)),
                    ("prefill_front_chunk_scores", rec("scores", _chunk_scores)),
                    ("prefill_front_chunk_select", rec("select", _chunk_select)),
                    ("prefill_back_chunk", rec("back", back)), ("prefill_back_chunk_h0", rec("h0", h0)),
                    ("prefill_back_chunk_h1", rec("h1", h1))):
        mp.setattr(qsa_ck, name, f)


def _run(steps, monkeypatch, granularity="block", own=False, front="window", regroup=None, wy=False, split=False,
         qsa_back="window"):
    """steps: per step, per group, W window entries. -> per rank: per step (next ids [W], last-layer full rows) and
    the final GDN pools. granularity "op": the front as its per-window stages (stand-ins equal to the front's); own: moe_shared
    "torch_own" (the whole shared expert on the rank's own rows after the reduce-scatter); regroup: the stage list
    built at `granularity` grouped at this granularity (Engine.set_granularity after construction); wy: gdn_prefill
    "nki_wy" (one fused call over the windows, its kernel emulated in torch)."""
    comm = Comm()
    comm.patch(monkeypatch)
    monkeypatch.setattr(qsa_sh, "prefill_front", _front_stub)
    monkeypatch.setattr(qsa_sh, "prefill_front_proj", _front_proj_stub)
    monkeypatch.setattr(qsa_sh, "prefill_front_scores", _front_scores_stub)
    monkeypatch.setattr(qsa_sh, "prefill_front_select", _front_select_stub)
    monkeypatch.setattr(qsa_sh, "write_kv", _write_kv_stub)
    monkeypatch.setattr(qsa_sh, "prefill_back", SP.back_stub)
    monkeypatch.setattr(qsa_sh, "prefill_back_h0", _back_h0_stub)
    monkeypatch.setattr(qsa_sh, "prefill_back_h1", _back_h1_stub)
    _chunk_stubs(monkeypatch)
    gdn_prefill = gdn_ops.gdn_prefill
    monkeypatch.setattr(gdn_ops, "gdn_prefill", lambda *a, impl=None, **k: gdn_prefill(*a, impl="torch", **k))
    monkeypatch.setattr(gdn_ops, "gdn_dims", lambda cfg, tp: DIMS)
    monkeypatch.setitem(gdn_ops._KWY, "k", WY.WyEmul(DIMS))
    ecfg = _ecfg(granularity, "torch_own" if own else "torch", front, "nki_wy" if wy else "nki",
                 "union_pd" if split or qsa_back == "chunk" else "auto", qsa_back)
    weights = {"layers": {i: {"kind": k} for i, k in LAYERS.items()}}
    last = f"L{max(LAYERS)}.out"
    keep = ("next_ids", last)
    stages = P.build_stages(ecfg, CFG, weights, "prefill", split_back=split)
    halves = [s.name for s in stages if ".qsa_back_h" in s.name]
    per = 1 if qsa_back == "chunk" else NW  # the chunk back: one stage per key half and QSA layer
    assert len(halves) == (2 * per * sum(k == "qsa" for k in LAYERS.values()) if split else 0), halves
    if granularity == "op" and front in ("window", "chunk"):
        kinds = {s.kind for s in stages}
        assert {"qsa_proj", "qsa_scores", "qsa_select"} <= kinds and "qsa_prefill_front" not in kinds, kinds
        assert ("qsa_cat" in kinds) == (front == "window"), kinds
    assert ("moe_shared" in {s.kind for s in stages}) == own
    regions = P.group_regions(stages, regroup or granularity, keep)
    assert all(sum(".qsa_back_h" in s.name for s in r.stages) <= 1 for r in regions)  # one key half per region
    regions = [P.compile_region(r, compile_fn=lambda f: f) for r in regions]
    g = torch.Generator().manual_seed(3)
    ids_of = {s: torch.randint(1, V, (600,), generator=g, dtype=torch.int32) for s in "ABC"}
    out, err = {}, []

    def rank_main(rank):
        try:
            comm.tls.rank = rank
            static = _env(rank, "replicate" if own else "split", wy)
            res = []
            for st in steps:
                live = P.moe_live_windows([[0 if it is None else it[3] for it in grp] for grp in st], TW)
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
    assert P.moe_live_windows([[1, 0, 2], [None, 2, False]], 2).tolist() == [1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
    for bad in (dict(prefill_buckets=(256,)), dict(moe_dispatch="all_to_all"), dict(kv_shards=1, prefill_varlen="window"),
                dict(dp_mode="replicate")):
        kw = dict(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                  tp_collective="reduce_scatter_all_gather", kv_shards=2, prefill_buckets=(T,),
                  context_buckets=(2048,), prefill_varlen="window", prefill_window=TW) | bad
        with pytest.raises(ValueError):
            EngineConfig(**kw)
    base = dict(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                tp_collective="reduce_scatter_all_gather", kv_shards=2, prefill_buckets=(T,), context_buckets=(2048,),
                prefill_window=TW)
    assert EngineConfig(**base, prefill_varlen="window", pd_mtp=True).mtp_pool
    for bad in (dict(prefill_varlen="off", prefill_buckets=(T,), kv_shards=2), dict(prefill_varlen="window", load_mtp=False)):
        with pytest.raises(ValueError, match="pd_mtp"):
            EngineConfig(**(base | bad | dict(pd_mtp=True)))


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


def test_window_split_back_program(monkeypatch):
    """Plan 60's split back stage list (per window a stage per key half, each its own region: prefill_back_h0 then
    prefill_back_h1, the last window's concatenating the windows' outputs) runs the one-back program's step: the same
    ids, last-layer rows and GDN states bit for bit, at block, layer and op granularity (8 threads, stand-ins)."""
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    with monkeypatch.context() as mp:
        base = _run(packed, mp, "block")
    for gran in ("block", "layer", "op"):
        with monkeypatch.context() as mp:
            got = _run(packed, mp, gran, split=True)
        for rank in range(WORLD):
            (ib, rb), (ig, rg) = base[rank][0][0], got[rank][0][0]
            assert torch.equal(ib, ig) and torch.equal(rb, rg), (gran, rank)
            for name, t in base[rank][1].items():
                assert torch.equal(t, got[rank][1][name]), (gran, rank, name)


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


def test_window_chunk_program(monkeypatch):
    """Plan 70's qsa_front / qsa_back "chunk" (ops/qsa_chunk_pd.py's entry points as stand-ins equal to the window
    fronts / backs over the windows; their kernels: test_qsa_chunk_back / test_qsa_chunk_pd): the window program's
    ids, last-layer rows and GDN states bit for bit at block, layer and op granularity (op: the chunk front's proj /
    scores / select stages, no cat), op regrouped as block, and in the split back's stage list (2 back stages per QSA
    layer); one k / v write per QSA layer and rank holding every window's rows; either key alone too."""
    steps = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
              [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    n_qsa = sum(1 for k in LAYERS.values() if k == "qsa")
    with monkeypatch.context() as mp:
        ref = _run(steps, mp, "block")
    cases = [("block", "chunk", "chunk", False, None), ("layer", "chunk", "chunk", False, None),
             ("op", "chunk", "chunk", False, None), ("op", "chunk", "chunk", False, "block"),
             ("block", "chunk", "chunk", True, None), ("op", "chunk", "chunk", True, None),
             ("block", "kv_once", "chunk", False, None), ("op", "chunk", "window", False, None)]
    for gran, front, back, split, regroup in cases:
        KV_WRITES.clear()
        CHUNK_CALLS.clear()
        with monkeypatch.context() as mp:
            got = _run(steps, mp, gran, front=front, regroup=regroup, split=split, qsa_back=back)
        key = (gran, front, back, split, regroup)
        want = set()
        if front == "chunk":
            want |= {"proj", "scores", "select"} if gran == "op" else {"front"}
        if back == "chunk":
            want |= {"h0", "h1"} if split else {"back"}
        assert CHUNK_CALLS == want, (key, CHUNK_CALLS)
        assert len(KV_WRITES) == n_qsa * WORLD and set(KV_WRITES) == {(NW, T)}, (key, KV_WRITES)
        for rank in range(WORLD):
            (i0, r0), (i1, r1) = ref[rank][0][0], got[rank][0][0]
            assert torch.equal(i0, i1) and torch.equal(r0, r1), (key, rank)
            for name, t in ref[rank][1].items():
                assert torch.equal(t, got[rank][1][name]), (key, rank, name)


def test_window_chunk_config_checks():
    """qsa_front / qsa_back "chunk" (plan 70) need the varlen window prefill at kv_shards 2; the chunk front the fused
    front's impls (select nki / nki_pf, scores torch), the chunk back qsa_prefill_attn union_pd."""
    assert _ecfg(front="chunk", back="union_pd", qsa_back="chunk").impls["qsa_back"] == "chunk"
    assert "qsa_back" not in DEFAULT_IMPLS  # opt-in: absent means "window"
    base = dict(layers=tuple(LAYERS), tp=TP, ep=WORLD, world=WORLD, dp_mode="split",
                tp_collective="reduce_scatter_all_gather", kv_shards=2, prefill_buckets=(T,), context_buckets=(2048,),
                prefill_window=TW, prefill_varlen="window")
    for bad, match in ((dict(qsa_back="chunk"), "union_pd"), (dict(qsa_back="packed"), "qsa_back"),
                       (dict(qsa_front="chunk", qsa_scores="nki"), "qsa_scores"),
                       (dict(qsa_front="chunk", qsa_select="torch"), "qsa_select")):
        with pytest.raises(ValueError, match=match):
            EngineConfig(**base, impls=dict(DEFAULT_IMPLS, **bad))
    with pytest.raises(ValueError, match="kv_shards 2"):
        EngineConfig(**(base | dict(prefill_varlen="off")), impls=dict(DEFAULT_IMPLS, qsa_front="chunk"))
    with pytest.raises(ValueError, match="kv_shards 2"):
        EngineConfig(layers=tuple(LAYERS), tp=TP, ep=TP, context_buckets=(2048,),
                     impls=dict(DEFAULT_IMPLS, qsa_back="chunk"))


def test_window_gdn_nki_wy(monkeypatch):
    """gdn_prefill "nki_wy" (plan 40's fused kernel over the step's windows, emulated in torch: the window glue's chunk
    tables, A's and C's chunks chained inside the kernel) gives the per-window program's ids, last-layer rows and final
    GDN states to BF16 / GEMM rounding, and the same bits at op and block granularity."""
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    order = {0: [("A", 0), ("A", 1), ("A", 2), ("B", 0)], 1: [("C", 0), ("C", 1), ("C", 2), ("C", 3)]}
    runs = {}
    for key in (("block", False), ("block", True), ("op", True)):
        with monkeypatch.context() as mp:
            runs[key] = _run(packed, mp, key[0], wy=key[1])
    for rank in range(WORLD):
        (i0, r0), (i1, r1), (i2, r2) = (runs[k][rank][0][0] for k in (("block", False), ("block", True), ("op", True)))
        assert torch.equal(i1, i2) and torch.equal(r1, r2), rank
        valid = torch.cat([torch.arange(k * TW, k * TW + CHUNKS[seg][1][c][1])
                           for k, (seg, c) in enumerate(order[rank // TP])])
        rel = float((r1[valid].float() - r0[valid].float()).norm() / r0[valid].float().norm())
        assert rel < 1e-2, (rank, rel)
        assert float((i0 == i1).float().mean()) >= 0.75, (rank, i0, i1)
        for name, t in runs[("block", True)][rank][1].items():
            t0 = runs[("block", False)][rank][1][name][1:3].float()
            assert float((t[1:3].float() - t0).norm() / t0.norm()) < 1e-2, (rank, name)


# ---- EngineConfig.pd_mtp: the MTP layer as a window step after the target step (the P/D record's "mtp" KV and d1)
def _causal_back(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, attn_impl,
                 seq_end=None):
    """Causal row mixing (attention's dependence: row t sees rows <= t only), gated, o_proj partial."""
    return ((SP._causal_mean(q.float()) * torch.sigmoid(gate.float())) @ o_w.float()).to(q.dtype)


def _mtp_env(rank):
    g = torch.Generator().manual_seed(2000)
    gr = torch.Generator().manual_seed(rank % TP)
    _, moe = SP._real_layer_weights(9)
    return {"w.Lmtp.attn_hc": SP._hc_w(g), "w.Lmtp.mlp_hc": SP._hc_w(g), "w.Lmtp.final_hc": SP._hc_w(g, inject=False),
            "w.Lmtp.moe": moe_ops.shard_moe_weights(moe, rank, WORLD, ep=WORLD, shared="split"),
            "w.Lmtp.qsa": {"q": torch.randn(H, H, generator=g) / H ** 0.5, "g": torch.randn(H, H, generator=g) / H ** 0.5,
                           "o_proj": (torch.randn(H, H, generator=gr) / H ** 0.5 / TP).to(SP.BF)},
            "w.Lmtp.pre": {"fc_embedding": (torch.randn(H, H, generator=g) / H ** 0.5).to(SP.BF),
                           "fc_hidden": (torch.randn(H, H, generator=g) / H ** 0.5).to(SP.BF),
                           "norm_embedding": torch.zeros(H, dtype=SP.BF),
                           "norm_hidden": torch.zeros(HC * H, dtype=SP.BF)},
           "qsa_cache.Lmtp": {}}


def _mtp_inputs(wins, ids_of, g, garbage):
    """mtp.ids0 / mtp.fill of a group's windows (Engine._mtp_window_inputs' rule; a segment's last chunk takes the
    target's id at its last row); garbage: a generator filling every padded row's token with random ids."""
    ids, fill = [], []
    for w, it in enumerate(wins):
        row, f = [], [-1] * TW
        if it is not None:
            seg, c, start, n, _ = it
            last = c == len(CHUNKS[seg][1]) - 1
            row = ids_of[seg][start + 1:start + n + (0 if last else 1)].tolist() + ([0] if last else [])
            if last:
                f[n - 1] = g * TP * NW + w
        pad = TW - len(row)
        tail = torch.randint(1, V, (pad,), generator=garbage).tolist() if garbage is not None else [0] * pad
        ids += row + tail
        fill += f
    return {"mtp.ids0": torch.tensor(ids, dtype=torch.int32), "mtp.fill": torch.tensor(fill, dtype=torch.int64)}


def _run_mtp(steps, monkeypatch, garbage=None, gran="block", front="window", qsa_back="window", split=False,
             front_only=(), skip=(), paged=False):
    """The target window step then the MTP window step (build_mtp_stages "mtp_prefill" at block granularity) per step,
    8 threads. garbage: seed of random tokens in the MTP step's padded rows and random values in the padded rows of
    its hidden input (the rank's own window past its chunk). front / qsa_back: plan 70's keys (with `_mtp_chunk_stubs`).
    split: the MTP step's split back stage list (build_mtp_stages split_back: the engine's ("mtp_prefill", 1, "h2"),
    with `_mtp_half_stubs`), impl qsa_prefill_attn "union_pd". front_only: the steps whose MTP step runs plan 81's
    front-only stage list (build_mtp_stages front_only: the engine's prog.MTP_FRONT_KEY); skip: the steps that run
    no MTP step (a negative control); paged: the QSA front / back stand-ins on paged pools (`_paged_front` /
    `_paged_back`: the back reads every earlier step's writes), each slot's block table its own blocks.
    -> per rank, per step: (target ids [W], MTP ids [W], the MTP layer's full rows (None on a front-only or skipped
    step), mtp.ids); with paged, (that, per rank the final pools {qsa_cache.L*: {k, v}})."""
    comm = Comm()
    comm.patch(monkeypatch)
    monkeypatch.setattr(qsa_sh, "prefill_front", _paged_front if paged else _front_stub)
    monkeypatch.setattr(qsa_sh, "prefill_back", _paged_back if paged else _causal_back)
    gdn_prefill = gdn_ops.gdn_prefill
    monkeypatch.setattr(gdn_ops, "gdn_prefill", lambda *a, impl=None, **k: gdn_prefill(*a, impl="torch", **k))
    monkeypatch.setattr(gdn_ops, "gdn_dims", lambda cfg, tp: DIMS)
    ecfg = _ecfg(gran, front=front, back="union_pd" if split or qsa_back == "chunk" else "auto", qsa_back=qsa_back)
    ecfg.load_mtp = ecfg.pd_mtp = True
    weights = {"layers": {i: {"kind": k} for i, k in LAYERS.items()}, "mtp": {"kind": "qsa"}}
    last = f"L{max(LAYERS)}.out"
    stages = P.build_stages(ecfg, CFG, weights, "prefill")
    assert "hidden.full" not in {s.name for s in stages}  # window mode: the MTP step reads each rank's own rows
    mst = P.build_mtp_stages(ecfg, CFG, weights, "mtp_prefill", split_back=split)
    assert "Lmtp.full" not in {s.name for s in mst} and mst[0].name == "mtp.fill"
    halves = [s.name for s in mst if ".qsa_back_h" in s.name]
    assert len(halves) == ((2 if qsa_back == "chunk" else 2 * NW) if split else 0), halves
    assert ("Lmtp.qsa_back" in {s.name for s in mst}) != split
    comp = [lambda f: f]

    def regs(st, keep):
        return [P.compile_region(r, compile_fn=comp[0]) for r in P.group_regions(st, gran, keep)]

    tregs, mregs = regs(stages, ("next_ids", last)), regs(mst, ("mtp.next_ids", "Lmtp.out", "mtp.ids"))
    assert all(sum(".qsa_back_h" in s.name for s in r.stages) <= 1 for r in P.group_regions(mst, gran, ()))
    fregs = None
    if front_only:
        fst = P.build_mtp_stages(ecfg, CFG, weights, "mtp_prefill", front_only=True)
        assert not any(s.kind.endswith("_back") or s.layer == "mtp_final" for s in fst), [s.name for s in fst]
        fregs = regs(fst, ("mtp.next_ids", "mtp.ids"))
    pools_out = {}
    g0 = torch.Generator().manual_seed(3)
    ids_of = {s: torch.randint(1, V, (600,), generator=g0, dtype=torch.int32) for s in "ABC"}
    out, err = {}, []

    def rank_main(rank):
        try:
            comm.tls.rank = rank
            g, t = rank // TP, rank % TP
            static = _env(rank) | _mtp_env(rank)
            if paged:
                static |= {n: _paged_pool() for n in static if n.startswith("qsa_cache.")}
            res = []
            for k, st in enumerate(steps):
                live = P.moe_live_windows([[0 if it is None else it[3] for it in grp] for grp in st], TW)
                inp = _step_inputs(st[g], ids_of) | ({"block_table": _paged_bt(st[g])} if paged else {})
                env = dict(static) | inp | {"moe_live": live}
                for r in tregs:
                    env.update(zip(r.outputs, r.fn(*[env[x] for x in r.inputs])))
                hs = env[last].clone()
                gen = None
                if garbage is not None:
                    gen = torch.Generator().manual_seed(garbage + 10 * k + g)
                    own = st[g][t]
                    n = 0 if own is None else own[3]
                    hs[n:] = (torch.randn(TW - n, hs.shape[1], generator=torch.Generator().manual_seed(garbage + rank))
                              * 5).to(hs.dtype)
                menv = dict(static) | {x: inp[x] for x in ("positions", "seq_end", "last_row", "block_table")} | \
                    _mtp_inputs(st[g], ids_of, g, gen) | {"next_ids": env["next_ids"], "mtp.hsrc": hs, "moe_live": live}
                if k in skip:
                    res.append((env["next_ids"].reshape(WORLD, -1)[g * TP].clone(), None, None, None))
                    continue
                for r in (fregs if k in front_only else mregs):
                    menv.update(zip(r.outputs, r.fn(*[menv[x] for x in r.inputs])))
                full = None if k in front_only else comm.tp[g].all_gather(rank, menv["Lmtp.out"])
                res.append((env["next_ids"].reshape(WORLD, -1)[g * TP].clone(),
                            menv["mtp.next_ids"].reshape(WORLD, -1)[g * TP].clone(), full, menv["mtp.ids"].clone()))
            out[rank] = res
            pools_out[rank] = {n: {a: t.clone() for a, t in static[n].items()} for n in static
                               if n.startswith("qsa_cache.")}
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
    return (out, pools_out) if paged else out


# plan 81: paged stand-ins of the QSA front / back (the MTP cache's contents across steps and the final step's d1)
PW, MAXB = 8, 17  # the stand-in pool's row width; blocks per slot (positions < 17 x 32 = 544: every window's rows)


def _paged_pool():
    return {n: torch.zeros(1 + 4 * MAXB, 32, PW) for n in ("k", "v")}  # block 0: NULL (never in a block table)


def _paged_bt(wins):
    """Each window's block table: its slot's MAXB blocks (a pad window: slot 0's, which it never writes)."""
    return torch.stack([1 + (0 if it is None else it[4]) * MAXB + torch.arange(MAXB) for it in wins]).to(torch.int32)


def _paged_slots(positions, block_table):
    p = positions.long()
    return block_table.long()[(p // 32).clamp_max(MAXB - 1)], p % 32


def _paged_front(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, defer_kv=False, **k):
    """The window front (`SP.front_stub`'s outputs) that also writes each real row's k / v (functions of the row) at
    its position's slot of the window's block table; pad rows (positions >= seq_end) write nothing."""
    assert not defer_kv
    out = SP.front_stub(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, **k)
    ok = positions < seq_end
    b, o = _paged_slots(positions[ok], block_table)
    xf = x.float()[ok]
    cache["k"][b, o] = xf[:, :PW]
    cache["v"][b, o] = torch.tanh(xf[:, PW:2 * PW])
    return tuple(out)


def _paged_back(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, attn_impl, **kw):
    """Row t (position p) adds the mean of k * v over the request's cached positions 0..p (earlier steps' writes and
    this step's) to its q, gated, o_proj partial: the back depends on every earlier chunk's cache rows."""
    n = int(positions.max()) + 1
    b, o = _paged_slots(torch.arange(n), block_table)
    kv = cache["k"][b, o] * cache["v"][b, o]
    ctx = (kv.cumsum(0) / torch.arange(1, n + 1)[:, None])[positions.long()]
    y = q.float().clone()
    y[:, :PW] += ctx * 4
    return ((y * torch.sigmoid(gate.float())) @ o_w.float()).to(q.dtype)


def _mtp_chunk_stubs(mp):
    """Plan 70's chunk front / back as the (patched) window front / back over the windows, for `_run_mtp`."""
    def front(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, ag_tp, tp_rank, window,
              select_impl="nki_pf", kv_once=True, form=None):
        CHUNK_CALLS.add("front")
        return _cat([qsa_sh.prefill_front(x[sl], w, cache, rope_tab, positions[sl], seq_end[i:i + 1], block_table[i],
                                          kv_shard, ag=ag, select_impl=select_impl, scores_impl="torch",
                                          tp_rank=tp_rank, ag_tp=ag_tp)[:4]
                     for i, sl in _wins(x.shape[0], window)], (0, 0, 1, 1))

    def back(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, window, attn_impl,
             oproj=None, seq_end=None):
        CHUNK_CALLS.add("back")
        return torch.cat([qsa_sh.prefill_back(q[sl], gate[sl], groups[:, sl], valid[:, sl], cache, positions[sl],
                                              block_table[i], kv_shard, o_w, ag=ag, rs=rs, attn_impl=attn_impl)
                          for i, sl in _wins(q.shape[0], window)], 0)

    mp.setattr(qsa_ck, "prefill_front_chunk", front)
    mp.setattr(qsa_ck, "prefill_back_chunk", back)


def _mtp_half_stubs(mp):
    """The split back's halves for `_run_mtp(split=True)`: `qsa_sh.prefill_back_h0` carries the window's own operands
    to `_h1`, which checks them and runs the (patched) window back; plan 70's `prefill_back_chunk_h0` / `_h1` the same
    over the windows. A split step equals the one-back step bit for bit when its wiring (names, arguments, windows,
    stages) is."""
    def h0(q, groups, cache, positions, block_table, kv_shard, *, ag, seq_end=None):
        CHUNK_CALLS.add("wh0")
        z = q.float().sum((-1, -2)) * 0
        return q * 1, z + positions.float(), z + groups.float().sum((0, -1)), z + block_table.float().sum()

    def h1(q12, o0, m0, l0, gate, groups, cache, positions, block_table, kv_shard, o_w, *, ag, rs, seq_end=None):
        CHUNK_CALLS.add("wh1")
        assert torch.equal(o0, positions.float()) and torch.equal(m0, groups.float().sum((0, -1)))
        assert bool((l0 == block_table.float().sum()).all())
        return qsa_sh.prefill_back(q12, gate, groups, None, cache, positions, block_table, kv_shard, o_w, ag=ag, rs=rs,
                                   attn_impl="union_pd")

    def ch0(q, groups, cache, positions, block_table, kv_shard, *, ag, window, seq_end=None):
        CHUNK_CALLS.add("h0")
        outs = [h0(q[sl], groups[:, sl], cache, positions[sl], block_table[i], kv_shard, ag=ag)
                for i, sl in _wins(q.shape[0], window)]
        return _cat([o[:3] + (o[3].expand(o[1].shape),) for o in outs], (0, 0, 0, 0))

    def ch1(q12, o0, m0, l0, gate, groups, cache, positions, block_table, kv_shard, o_w, *, ag, rs, window,
            oproj=None, seq_end=None):
        CHUNK_CALLS.add("h1")
        return torch.cat([h1(q12[sl], o0[sl], m0[sl], l0[sl], gate[sl], groups[:, sl], cache, positions[sl],
                             block_table[i], kv_shard, o_w, ag=ag, rs=rs) for i, sl in _wins(q12.shape[0], window)], 0)

    mp.setattr(qsa_sh, "prefill_back_h0", h0)
    mp.setattr(qsa_sh, "prefill_back_h1", h1)
    mp.setattr(qsa_ck, "prefill_back_chunk_h0", ch0)
    mp.setattr(qsa_ck, "prefill_back_chunk_h1", ch1)


def test_window_mtp_chunk(monkeypatch):
    """Plan 70's qsa_front / qsa_back "chunk" in PD_PREFILL_4C_MTP's step: the MTP layer is a QSA layer and takes the
    chunk front / back too; target ids, MTP ids, the MTP layer's rows and mtp.ids bit for bit the window step's, at
    block and layer granularity."""
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    with monkeypatch.context() as mp:
        ref = _run_mtp(packed, mp)
    for gran in ("block", "layer"):
        CHUNK_CALLS.clear()
        with monkeypatch.context() as mp:
            _mtp_chunk_stubs(mp)
            got = _run_mtp(packed, mp, gran=gran, front="chunk", qsa_back="chunk")
        assert CHUNK_CALLS == {"front", "back"}, gran
        for rank in range(WORLD):
            for x, y in zip(ref[rank][0], got[rank][0]):
                assert torch.equal(x, y), (gran, rank)


def test_window_mtp_split_back(monkeypatch):
    """The MTP window step at a split bucket (the engine's ("mtp_prefill", 1, "h2") at 262,144: build_mtp_stages
    split_back, plan-pfx's 62.1 ms MTP scan): the MTP layer's QSA back as the target layers' key halves (per window
    h0 / h1 with the window keys, one h0 / h1 pair with plan 70's chunk keys), one half per region; target ids, MTP
    ids, the MTP layer's rows and mtp.ids bit for bit the one-back step's, at block and layer granularity."""
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    with monkeypatch.context() as mp:
        ref = _run_mtp(packed, mp)
    for gran, front, back in (("block", "window", "window"), ("layer", "window", "window"),
                              ("block", "chunk", "chunk"), ("layer", "chunk", "chunk")):
        CHUNK_CALLS.clear()
        with monkeypatch.context() as mp:
            _mtp_chunk_stubs(mp)
            _mtp_half_stubs(mp)
            got = _run_mtp(packed, mp, gran=gran, front=front, qsa_back=back, split=True)
        # the target step's chunk front / one back, the MTP step's chunk front and halves (each the window halves)
        want = {"front", "back", "h0", "h1", "wh0", "wh1"} if back == "chunk" else {"wh0", "wh1"}
        assert CHUNK_CALLS == want, (gran, back, CHUNK_CALLS)
        for rank in range(WORLD):
            for x, y in zip(ref[rank][0], got[rank][0]):
                assert torch.equal(x, y), (gran, back, rank)


# plan 81: steps 0 and 1 end no segment's delta (A0 | C0, C1; A1 | C2: every window's segment continues), step 2 ends
# all three (A2, B0 | C3)
FRONT_STEPS = [[[_entry("A", 0), None, None, None], [_entry("C", 0), _entry("C", 1), None, None]],
               [[_entry("A", 1), None, None, None], [_entry("C", 2), None, None, None]],
               [[_entry("A", 2), _entry("B", 0), None, None], [_entry("C", 3), None, None, None]]]


@pytest.mark.parametrize("gran,qsa,split", [("block", "window", False), ("layer", "window", False),
                                            ("layer", "chunk", False), ("block", "chunk", True),
                                            ("layer", "window", True)])
def test_window_mtp_front_only(monkeypatch, gran, qsa, split):
    """Plan 81: the MTP window step as its front-only stage list (build_mtp_stages front_only, the engine's
    prog.MTP_FRONT_KEY) on the steps that end no segment's delta, the full list (split: the 262k split back's, as
    ("mtp_prefill", 1, "h2")) on the final step, against the full list on every step, on paged stand-in pools (the
    back reads every earlier step's cache rows): every rank's MTP cache (and the target's) bit for bit after the
    prefill, and the final step's target ids, d1 (MTP ids), MTP layer rows and mtp.ids bit for bit. Negative
    control: no MTP step at all on steps 0 and 1 leaves other MTP cache rows and another final step."""
    kw = dict(gran=gran, front=qsa, qsa_back=qsa, split=split, paged=True)
    with monkeypatch.context() as mp:
        _mtp_chunk_stubs(mp)
        _mtp_half_stubs(mp)
        ref, ref_pools = _run_mtp(FRONT_STEPS, mp, **kw)
    with monkeypatch.context() as mp:
        _mtp_chunk_stubs(mp)
        _mtp_half_stubs(mp)
        got, got_pools = _run_mtp(FRONT_STEPS, mp, front_only=(0, 1), **kw)
    for rank in range(WORLD):
        for k in range(3):
            assert torch.equal(ref[rank][k][0], got[rank][k][0]), (rank, k)       # target ids
        assert got[rank][0][2] is None and got[rank][1][2] is None
        assert all(torch.equal(x, y) for x, y in zip(ref[rank][2], got[rank][2])), rank  # d1, rows, mtp.ids
        assert set(ref_pools[rank]) == set(got_pools[rank]) == {"qsa_cache.L1", "qsa_cache.Lmtp"}
        for n, pool in ref_pools[rank].items():
            for a, t in pool.items():
                assert torch.equal(t, got_pools[rank][n][a]), (rank, n, a)
        # the MTP pool holds every real position of A, B and C (slots 1, 2, 1 of groups 0, 0, 1)
        m = got_pools[rank]["qsa_cache.Lmtp"]["k"]
        assert bool((m[1 + MAXB:1 + MAXB + 9].abs().sum(-1) > 0).all()), rank
    if (gran, qsa, split) != ("block", "window", False):
        return
    with monkeypatch.context() as mp:
        bad, bad_pools = _run_mtp(FRONT_STEPS, mp, skip=(0, 1), **kw)
    for rank in range(WORLD):
        assert torch.equal(ref[rank][2][0], bad[rank][2][0])                      # the target is unaffected
        assert not torch.equal(ref_pools[rank]["qsa_cache.Lmtp"]["k"], bad_pools[rank]["qsa_cache.Lmtp"]["k"])
        assert not torch.equal(ref[rank][2][2], bad[rank][2][2]), rank          # the final MTP rows read them


def test_window_mtp_front_only_program():
    """Plan 81's front-only MTP stage list at every granularity and QSA key set: the full list's stages up to the
    MTP layer's QSA front (the same names and order) and the pad `mtp.next_ids` stage, no back / o_proj / MoE / head
    stage; the split flag never applies; at "layer" / "block" its regions are the full list's front regions (the pad
    stage in the front's), at every granularity every region has an output (the front's dead q / gate / groups /
    valid are the pad stage's reads)."""
    weights = {"layers": {i: {"kind": k} for i, k in LAYERS.items()}, "mtp": {"kind": "qsa"}}
    for gran in ("block", "layer", "op"):
        for front, back in (("window", "window"), ("kv_once", "window"), ("chunk", "chunk")):
            ecfg = _ecfg(gran, front=front, back="union_pd", qsa_back=back)
            ecfg.load_mtp = ecfg.pd_mtp = True
            full = P.build_mtp_stages(ecfg, CFG, weights, "mtp_prefill")
            fo = P.build_mtp_stages(ecfg, CFG, weights, "mtp_prefill", front_only=True)
            names = [s.name for s in fo]
            assert names[:-1] == [s.name for s in full][:len(fo) - 1], (gran, front)
            assert names[-1] == "mtp.next_ids.front_only" and fo[-1].writes == ("mtp.next_ids",)
            nxt = full[len(fo) - 1]
            assert "Lmtp.q" in nxt.reads and ("qsa_back" in nxt.name), (gran, front, nxt.name)
            assert not any(s.kind.startswith(("moe", "lm_head")) or "qsa_back" in s.name for s in fo)
            regs = P.group_regions(fo, gran, ("mtp.next_ids",))
            assert all(r.outputs for r in regs), (gran, front, [(r.name, r.outputs) for r in regs])
            if gran != "op":
                assert regs[-1].outputs == ("mtp.next_ids",) and len(regs[-1].stages) > 1, (gran, front)
                fr = P.group_regions(full, gran, ("mtp.next_ids",))
                assert [r.stages[0].name for r in regs] == [r.stages[0].name for r in fr][:len(regs)], (gran, front)
            for kw in (dict(split_back=True), dict(phase="mtp_decode")):
                with pytest.raises(AssertionError):
                    P.build_mtp_stages(ecfg, CFG, weights, **dict(dict(phase="mtp_prefill"), **kw), front_only=True)


def test_window_mtp_step(monkeypatch):
    """The MTP window step: a segment's last chunk's last row takes the target step's id (mtp.fill, on device); packed
    chunks give each chunk the MTP ids and rows of the same chunks run one per step; garbage in every padded row of
    the MTP step (tokens, and the hidden input past the chunk) leaves the real rows and the drafts bitwise equal (row
    isolation of the MTP path: own-row hidden alignment, causal mixing, per-row ops; the expert-schedule side of pad
    rows, plan 49: test_moe_pad_rows_window, and the engine hands the MTP step the target's live rows with pad tails
    out: test_engine_window_step)."""
    packed = [[[_entry("A", 0), _entry("A", 1), _entry("A", 2), _entry("B", 0)],
               [_entry("C", 0), _entry("C", 1), _entry("C", 2), _entry("C", 3)]]]
    order = {0: [("A", 0), ("A", 1), ("A", 2), ("B", 0)], 1: [("C", 0), ("C", 1), ("C", 2), ("C", 3)]}
    alone = [[[_entry(*order[g][k])] + [None] * (NW - 1) for g in (0, 1)] for k in range(4)]
    with monkeypatch.context() as mp:
        p = _run_mtp(packed, mp)
    with monkeypatch.context() as mp:
        pg = _run_mtp(packed, mp, garbage=99)
    with monkeypatch.context() as mp:
        a = _run_mtp(alone, mp)
    for rank in range(WORLD):
        g = rank // TP
        tid, mid, rows, mids = p[rank][0]
        tid_g, mid_g, rows_g, mids_g = pg[rank][0]
        assert torch.equal(tid, tid_g) and torch.equal(mid, mid_g), rank
        for w, (seg, c) in enumerate(order[g]):
            n = CHUNKS[seg][1][c][1]
            rs = slice(w * TW, w * TW + n)
            assert torch.equal(rows[rs], rows_g[rs]) and torch.equal(mids[rs], mids_g[rs]), (rank, seg, c)
            if n < TW:  # garbage went in
                assert not torch.equal(mids[w * TW + n:(w + 1) * TW], mids_g[w * TW + n:(w + 1) * TW])
            if c == len(CHUNKS[seg][1]) - 1:  # the delta's last row: token c1 = the target's id of the window
                assert int(mids[w * TW + n - 1]) == int(tid[w]), (rank, seg)
            _, mid_a, rows_a, _ = a[rank][order[g].index((seg, c))]
            assert int(mid[w]) == int(mid_a[0]), (rank, seg, c)
            torch.testing.assert_close(rows[rs].float(), rows_a[:n].float(), rtol=1e-2, atol=1e-2)
