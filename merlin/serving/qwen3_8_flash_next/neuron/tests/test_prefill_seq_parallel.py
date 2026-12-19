"""CPU, weightless: sequence-parallel prefill of one TP group (engine/program.py `seq_parallel`, AGENTX_2CHIP's
TP8 x DP1 x EP8 layout with tp_collective "reduce_scatter_all_gather").

The 8 ranks run the engine's real prefill stage list (`build_stages` -> `group_regions` at layer granularity) in 8
threads; the TP / world / KV collectives are thread stand-ins (rank-order sums). The HC mixes / combines, the
embedding, the head (exact sampling, sample_k 64) and the region plumbing are the real ops on small random weights; the
mixers and the MoE are stand-ins with the real data dependencies (row-mixing causal GDN / QSA partials over the whole
chunk, a row-wise per-rank MoE partial gated by `moe_live`), so a wrong row order, a missing gather or a slice fed
where the chunk belongs changes the result. The sequence-parallel program must give the replicated program's ids and
per-layer streams (gathered from the slices), and leave the decode program unchanged. A second run puts the real GDN
(torch) and MoE ops in place of the stand-ins, at op granularity: there the two programs must agree bit for bit, at
every stream and every layer-0 stage output.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import program as P
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as moe_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

W, H, HC, R, V = 8, 64, 4, 32, 1024
LAYERS = {0: "gdn", 1: "gdn", 2: "gdn", 3: "qsa", 4: "gdn"}
BF = torch.bfloat16


def _ecfg(tp_collective, **kw):
    return EngineConfig(layers=tuple(LAYERS), tp=W, ep=W, world=W, dp_mode="replicate", tp_collective=tp_collective,
                        kv_shards=4, sample_k=64, prefill_buckets=(128,), context_buckets=(2048, 16384), **kw)


CFG = SimpleNamespace(hidden_size=H, hc_count=HC, rms_norm_eps=1e-6)


# ----------------------------------------------------------------------------- collectives in threads
class Group:
    def __init__(self, ranks):
        self.ranks, self.bar, self.buf = list(ranks), threading.Barrier(len(ranks)), {}

    def _swap(self, r, x):
        self.buf[r] = x
        self.bar.wait()
        out = [self.buf[q] for q in self.ranks]
        self.bar.wait()
        return out

    def all_gather(self, r, x):
        return torch.cat(self._swap(r, x), 0)

    def _sum(self, r, x):
        xs = self._swap(r, x)
        tot = xs[0].clone()
        for y in xs[1:]:
            tot = tot + y
        return tot

    def all_reduce(self, r, x):
        return self._sum(r, x)

    def reduce_scatter(self, r, x):
        return self._sum(r, x).chunk(len(self.ranks), 0)[self.ranks.index(r)].clone()


class Comm:
    """Thread stand-ins for program._all_reduce / _all_gather / _reduce_scatter; counts calls per (kind, scope)."""

    def __init__(self):
        self.world = Group(range(W))
        self.kv = [Group(range(4)), Group(range(4, 8))]
        self.tls = threading.local()
        self.calls: dict = {}
        self.lock = threading.Lock()

    def group(self, scope):
        return self.kv[self.tls.rank // 4] if scope == "kv" else self.world

    def _op(self, kind, scope, x):
        if self.tls.rank == 0:
            with self.lock:
                self.calls[(kind, scope)] = self.calls.get((kind, scope), 0) + 1
        return getattr(self.group(scope), kind)(self.tls.rank, x)

    def patch(self, mp):
        mp.setattr(P, "_all_reduce", lambda x, scope="tp": self._op("all_reduce", scope, x))
        mp.setattr(P, "_all_gather", lambda x, scope="tp": self._op("all_gather", scope, x))
        mp.setattr(P, "_reduce_scatter", lambda x, scope="world": self._op("reduce_scatter", scope, x))


# ----------------------------------------------------------------------------- stand-in mixers and MoE
def _causal_mean(y):
    n = torch.arange(1, y.shape[0] + 1, dtype=torch.float32)[:, None]
    return torch.cumsum(y, 0) / n


def gdn_stub(x, w, conv, ssm, slot, n_valid, dims, impl=None):
    """Causal over the chunk's rows (like the delta rule); the rank's partial of the row-parallel out_proj."""
    return (_causal_mean(x.float() @ w["a"]) @ w["o"]).to(x.dtype)


def front_stub(x, w, cache, rope_tab, positions, seq_end, block_table, kv_shard, *, ag, select_impl, scores_impl,
               tp_rank, ag_tp):
    q = x.float() @ w["q"]
    T = x.shape[0]
    return (q.to(x.dtype), (x.float() @ w["g"]).to(x.dtype), torch.zeros(1, T, 1, dtype=torch.int32),
            torch.zeros(1, T, 4, dtype=torch.bool))


def back_stub(q, gate, groups, valid, cache, positions, block_table, kv_shard, o_w, *, ag, rs, attn_impl,
              seq_end=None):
    """Causal attention-like row mixing (reverse-weighted prefix sums) gated per row, o_proj partial."""
    y = _causal_mean(q.float().flip(0)).flip(0) + _causal_mean(q.float())
    return ((y * torch.sigmoid(gate.float())) @ o_w.float()).to(q.dtype)


def moe_stub(x, w, router="torch_topk_first", routed="auto", shared="torch", live=None):
    y = torch.tanh(x.float() @ w["m"])
    if live is not None:
        y = y * live[:, None]
    return y.to(x.dtype)


# ----------------------------------------------------------------------------- weights / env
def _hc_w(g, inject=True):
    def r(*s):
        return (torch.randn(*s, generator=g) / s[-1] ** 0.5).to(BF)
    w = {"norm": (torch.randn(HC * H, generator=g) * 0.1).to(BF), "down": r(R, HC * H), "up": r(HC * H, R),
         "inject": r(HC, HC * H) if inject else None, "down_inject": None}
    return w


def _static_env(rank):
    g = torch.Generator().manual_seed(1000)  # replicated weights: the same on every rank
    gr = torch.Generator().manual_seed(rank)  # this rank's shard

    def m(*s, gen=gr):
        return torch.randn(*s, generator=gen) / s[0] ** 0.5

    env = {"w.head": {"embed": (torch.randn(V // W, H, generator=gr)).to(BF),
                      "lm_head": (torch.randn(V // W, H, generator=gr) / H ** 0.5).to(BF),
                      "vocab_start": torch.tensor([rank * (V // W)], dtype=torch.int32)},
           "w.final_hc": _hc_w(g, inject=False),
           "tp_rank": torch.tensor([rank], dtype=torch.int64), "kv_shard": torch.tensor([rank % 4], dtype=torch.int64),
           "rope_tab": torch.zeros(1)}
    for i, kind in LAYERS.items():
        env[f"w.L{i}.attn_hc"], env[f"w.L{i}.mlp_hc"] = _hc_w(g), _hc_w(g)
        env[f"w.L{i}.moe"] = {"m": m(H, H)}
        if kind == "gdn":
            # "qkvzba" present: program's decode_pd.g1_classic passes a classic layer as is (cf050c7)
            env[f"w.L{i}.gdn"] = {"a": m(H, H), "o": m(H, H) / W, "qkvzba": None}
            env[f"gdn_conv.L{i}"], env[f"gdn_ssm.L{i}"] = torch.zeros(2, 1), torch.zeros(2, 1)
        else:
            env[f"w.L{i}.qsa"] = {"q": m(H, H, gen=g), "g": m(H, H, gen=g), "o_proj": (m(H, H) / W).to(BF)}
            env[f"qsa_cache.L{i}"] = {}
    return env


def _inputs(T, n):
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, V, (T,), generator=g, dtype=torch.int32)
    ids[n:] = 0
    return {"ids": ids, "positions": torch.arange(300, 300 + T, dtype=torch.int64),
            "seq_end": torch.tensor([300 + n]), "block_table": torch.zeros(16, dtype=torch.int32),
            "last_row": torch.tensor([n - 1]), "n_valid": torch.tensor([n]), "slot": torch.tensor([1]),
            "moe_live": torch.ones(T), "samp": torch.zeros(1, 4)}


KEEP = ("next_ids", "s.embed") + tuple(f"L{i}.out" for i in LAYERS)
L0_STAGES = ("L0.ax", "L0.ainj", "L0.ay_part", "L0.ay", "L0.s_attn", "L0.mx", "L0.minj", "L0.moe.part", "L0.my")

# real-op variant: the GDN mixers run gdn_prefill (torch: in_proj, causal conv over the pooled conv state, chunked
# delta rule, gated norm, out_proj partial) and every MoE runs moe_block (router, routed einsum_all, split shared
# expert) on TP / EP shards of small random weights; 16 K / V heads of 16 dims (2 per rank), 16 experts (2 per rank)
HK = HV = 16
DK = DV = 16
E, I_E, I_S = 16, 32, 64
REAL_DIMS = gdn_ops.GDNDims(hidden=H, hk=HK // W, hv=HV // W, dk=DK, dv=DV, kconv=4)


def _real_layer_weights(i):
    g = torch.Generator().manual_seed(500 + i)

    def r(*s, std=None):
        return (torch.randn(*s, generator=g) * (std if std is not None else s[-1] ** -0.5)).to(BF)

    conv_ch = 2 * HK * DK + HV * DV
    gdn = dict(qkv=r(conv_ch, H), z=r(HV * DV, H), b=r(HV, H), a=r(HV, H), conv=r(conv_ch, 4, std=0.3),
               A_log=torch.log(1 + 15 * torch.rand(HV, generator=g)), dt_bias=torch.zeros(HV),
               norm=torch.ones(DV, dtype=BF), out=r(H, HV * DV))
    moe = dict(gate=r(E, H, std=0.5), gate_up=r(E, 2 * I_E, H), down=r(E, H, I_E), sh_gate=r(I_S, H),
               sh_up=r(I_S, H), sh_down=r(H, I_S), sh_gate_w=r(1, H))
    return gdn, moe


def _real_env(rank):
    env = _static_env(rank)
    for i, kind in LAYERS.items():
        gdn, moe = _real_layer_weights(i)
        env[f"w.L{i}.moe"] = moe_ops.shard_moe_weights(moe, rank, W, ep=W, shared="split")
        if kind == "gdn":
            env[f"w.L{i}.gdn"] = gdn_ops.prepare_gdn_weights(gdn_ops.shard_gdn_weights(gdn, rank, W, HK, HV), "cpu")
            env[f"gdn_conv.L{i}"], env[f"gdn_ssm.L{i}"] = gdn_ops.new_state_pools(4, REAL_DIMS, "cpu")
    return env


def _run(tp_collective, T, n, monkeypatch, real=False):
    comm = Comm()
    comm.patch(monkeypatch)
    monkeypatch.setattr(qsa_sh, "prefill_front", front_stub)
    monkeypatch.setattr(qsa_sh, "prefill_back", back_stub)
    if real:
        gdn_prefill = gdn_ops.gdn_prefill
        monkeypatch.setattr(gdn_ops, "gdn_prefill", lambda *a, impl=None, **k: gdn_prefill(*a, impl="torch", **k))
        monkeypatch.setattr(gdn_ops, "gdn_dims", lambda cfg, tp: REAL_DIMS)
    else:
        monkeypatch.setattr(gdn_ops, "gdn_prefill", gdn_stub)
        monkeypatch.setattr(gdn_ops, "gdn_dims", lambda cfg, tp: None)
        monkeypatch.setattr(moe_ops, "moe_block", moe_stub)
    ecfg = _ecfg(tp_collective)
    weights = {"layers": {i: {"kind": k} for i, k in LAYERS.items()}}
    keep = KEEP + (L0_STAGES if real else ())
    regions = P.group_regions(P.build_stages(ecfg, CFG, weights, "prefill"), "op" if real else "layer", keep)
    regions = [P.compile_region(r, compile_fn=lambda f: f) for r in regions]
    out, err = {}, []

    def rank_main(rank):
        try:
            comm.tls.rank = rank
            env = (_real_env(rank) if real else _static_env(rank)) | _inputs(T, n)
            for r in regions:
                env.update(zip(r.outputs, r.fn(*[env[k] for k in r.inputs])))
            out[rank] = {k: env[k] for k in keep}
        except BaseException as e:  # noqa: BLE001
            err.append(e)
            for grp in (comm.world, *comm.kv):
                grp.bar.abort()

    th = [threading.Thread(target=rank_main, args=(r,)) for r in range(W)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if err:
        raise err[0]
    return out, comm.calls, regions


@pytest.mark.parametrize("n", [128, 77])
def test_sequence_parallel_prefill_matches_replicated(n, monkeypatch):
    T = 128
    rep, rep_calls, rep_regs = _run("all_reduce", T, n, monkeypatch)
    sp, sp_calls, sp_regs = _run("reduce_scatter_all_gather", T, n, monkeypatch)
    assert len(rep_regs) == len(sp_regs)  # the same region cut (one per GDN layer, QSA front | back, embed, head)
    for r in range(W):
        assert torch.equal(rep[r]["next_ids"], rep[0]["next_ids"]) and torch.equal(sp[r]["next_ids"], rep[0]["next_ids"])
    for k in KEEP[1:]:
        full = rep[0][k]
        assert all(torch.equal(rep[r][k], full) for r in range(W))  # replicated streams: identical on every rank
        assert sp[0][k].shape[0] == T // W  # sequence parallel: each rank holds its T / 8 rows
        got = torch.cat([sp[r][k] for r in range(W)], 0)
        torch.testing.assert_close(got.float(), full.float(), rtol=2e-2, atol=2e-2, msg=k)
    # collectives per step: 2 all-reduces per layer (TP + world) become all-gather + reduce-scatter pairs
    nl = len(LAYERS)
    assert rep_calls.get(("all_reduce", "tp")) == nl + 1 and rep_calls.get(("all_reduce", "world")) == nl
    assert ("reduce_scatter", "tp") not in rep_calls
    assert sp_calls.get(("reduce_scatter", "tp")) == nl + 1 and sp_calls.get(("reduce_scatter", "world")) == nl
    assert sp_calls.get(("all_gather", "world")) == nl and ("all_reduce", "world") not in sp_calls
    # mixer input gathers (one per layer) + the head's final-mix gather + the head's (value, index) / top-k gathers
    assert sp_calls.get(("all_gather", "tp")) == rep_calls.get(("all_gather", "tp")) + nl + 1


@pytest.mark.parametrize("n", [128, 77])
def test_sequence_parallel_real_ops_bitwise(n, monkeypatch):
    """Real GDN and MoE ops at op granularity (every stage its own region, as the device bench's stage trace): the
    sequence-parallel program's ids, streams and layer-0 stage outputs equal the replicated program's bit for bit
    (rows past n included)."""
    T = 128
    with monkeypatch.context() as mp:
        rep, _, _ = _run("all_reduce", T, n, mp, real=True)
    with monkeypatch.context() as mp:
        sp, _, _ = _run("reduce_scatter_all_gather", T, n, mp, real=True)
    assert all(torch.equal(sp[r]["next_ids"], rep[0]["next_ids"]) for r in range(W))
    for k in KEEP[1:] + L0_STAGES:
        got = torch.cat([sp[r][k] for r in range(W)]) if sp[0][k].shape[0] * W == T else sp[0][k]
        assert torch.equal(got, rep[0][k]), k


def test_seq_parallel_scope():
    rsag = "reduce_scatter_all_gather"
    solo = _ecfg(rsag)
    assert P.seq_parallel(solo, "prefill")
    assert not P.seq_parallel(solo, "decode") and not P.seq_parallel(solo, "mtp_prefill")
    assert not P.seq_parallel(_ecfg("all_reduce"), "prefill")
    split = EngineConfig(layers=(0,), tp=8, ep=32, world=32, dp_mode="split", tp_collective=rsag)
    assert all(P.seq_parallel(split, ph) for ph in ("prefill", "decode", "mtp_prefill", "mtp_decode"))
    rep4 = EngineConfig(layers=(0,), tp=8, ep=32, world=32, dp_mode="replicate", tp_collective=rsag)
    assert not P.seq_parallel(rep4, "prefill")  # replicated TP groups: no sequence parallelism
    mtp = EngineConfig(layers=(0,), tp=4, ep=4, world=4, dp_mode="replicate", tp_collective=rsag, mtp_k=1)
    assert not P.seq_parallel(mtp, "prefill")


def test_decode_program_unchanged(monkeypatch):
    monkeypatch.setattr(gdn_ops, "gdn_dims", lambda cfg, tp: None)
    weights = {"layers": {i: {"kind": k} for i, k in LAYERS.items()}}

    def sig(tpc):
        return [(s.name, s.kind, s.reads, s.writes, s.seg) for s in P.build_stages(_ecfg(tpc), CFG, weights, "decode")]

    assert sig("all_reduce") == sig("reduce_scatter_all_gather")
