"""glm-agentx-uc-c64 plan 6 (C32 plan 49): the vocab-parallel LM head of the verify iteration (`neuron/engine/spec_vp.py`).

(a) on 32 emulated ranks (threads; TP 8 x DP 4, real all-gather / reduce-scatter semantics) against the served regions:
    `r_head_vp` returns `r_head` + `r_combine`'s ids in their layout and `r_spec_mtp_vp` returns `r_spec_mtp`'s a, toks and
    drafts, at k = 3 and k = 1 and 16, 24 and 32 rows, with ties across shards and a padded last shard;
(b) the start-up self-test passes there and fails on a wrong weight, a wrong shard offset and a wrong row map;
(c) `spec_launch`'s switch, the profile field, the self-test's cases and their place in the case list."""

from __future__ import annotations

import dataclasses
import threading
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.engine import spec as SP
from merlin.serving.glm5_flash.neuron.engine import spec_vp as VP
from merlin.serving.glm5_flash.neuron.ops import dsa, mhc
from merlin.serving.glm5_flash.service import selftest_vp as ST

TP, DP, WORLD, D, V = 8, 4, 32, 64, 250  # V / 32: 8 a shard, the last one 2 (padded); V / 8: 32, the last one 26
BF = torch.bfloat16
PDD = "AGENTX_UC_C64_PD_D"


class World:
    """32 rank threads with the engine's collectives: `_ag` (rank order along dim 0) and `_rs` (sum, own slice)."""

    def __init__(self):
        self.bar, self.box, self.tl = threading.Barrier(WORLD, timeout=120), [None] * WORLD, threading.local()

    def swap(self, x, scope):
        r = self.tl.rank
        self.box[r] = x
        self.bar.wait()
        cells = range(WORLD) if scope == "world" else range(r // TP * TP, r // TP * TP + TP)
        got = [self.box[c] for c in cells]
        self.bar.wait()
        return got, r - cells[0]

    def ag(self, x, scope):
        return torch.cat(self.swap(x, scope)[0], 0)

    def rs(self, x, scope):
        got, i = self.swap(x, scope)
        n = x.shape[0] // len(got)
        return sum(g.float()[i * n: (i + 1) * n] for g in got).to(x.dtype)

    def run(self, fn):
        out, err = [None] * WORLD, []

        def go(r):
            self.tl.rank = r
            try:
                out[r] = fn(r)
            except BaseException as e:  # noqa: BLE001
                err.append(e)
                self.bar.abort()

        ts = [threading.Thread(target=go, args=(r,)) for r in range(WORLD)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        if err:
            raise next((e for e in err if not isinstance(e, threading.BrokenBarrierError)), err[0])
        return out


class Ckpt:
    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.t = {"embed_tokens.weight": torch.randn(V, D, generator=g).to(BF),
                  "lm_head.weight": torch.randn(V, D, generator=g).to(BF)}
        h = self.t["lm_head.weight"]
        for i in range(100, V, 3):  # ties: equal rows in other shards of either split (the lowest id wins)
            h[i] = h[i - 100]

    def rows(self, name, a, b):
        return self.t[name][a:b]


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(mhc, "load", lambda ck, name: torch.linspace(0.5, 1.5, D).to(BF))
    monkeypatch.setattr(SP, "D", D)
    monkeypatch.setattr(VP, "D", D)
    monkeypatch.setattr(E, "_ag", w.ag)
    monkeypatch.setattr(E, "_rs", w.rs)
    monkeypatch.setattr(E, "_cp_coll", lambda: ("ag", "rs"))

    def arena_forward(x, wa, lat, pk, rik, rig, slots, base, start, n_valid, C, n=1, own_rows=None, mask_gather=None,
                      debug=False, coll=None):  # the group's result as one rank's partial, the others' 0
        v = (slots * 0.01 + base * 1e-4 + start * 1e-3 + n_valid * 0.02 + n * 0.001).float().view(-1, 1, 1)
        y = torch.tanh(x.float() * 0.5 + v).to(BF)
        return y if w.tl.rank % TP == 0 else torch.zeros_like(y)

    monkeypatch.setattr(dsa, "arena_forward", arena_forward)
    monkeypatch.setattr(E, "_ffn_core", lambda hn, wm, impl, own_route=False, keep_own=None, keep_all=None, part="fp32":
                        torch.tanh(hn.float() * 0.3 + float(keep_all.sum()) * 0.01))
    return w


@pytest.fixture(scope="module")
def ck():
    return Ckpt()


def _eng(ck, r):
    ecfg = SimpleNamespace(lm_head_vp=1, dp_spec=True, arena_tokens=1, spec_rows=(16, 24))
    eng = SimpleNamespace(ecfg=ecfg, rank=r, world=WORLD, tp=TP, dp=DP, group=r // TP, tp_rank=r % TP, dev="cpu",
                          cfg=SimpleNamespace(vocab_size=V), w_head=mhc.shard_head(ck, r % TP, TP, V))
    eng.w_vp = VP.load_head(eng, ck)
    return eng


def _wm():
    g = torch.Generator().manual_seed(2)
    wm = {k: (torch.randn(D, generator=g).abs() + 0.5).to(BF) for k in ("enorm", "hnorm", "in_norm", "post_norm",
                                                                       "head_norm")}
    return dict(wm, eh=(torch.randn(D, 2 * D, generator=g) * 0.2).to(BF), attn={})


@pytest.mark.parametrize("B,n", [(B, n) for n in (4, 2) for B in (16, 24, 32)] + [(24, 3)])
def test_regions_equal_the_served_ones(world, ck, B, n):
    wm, P = _wm(), B // n
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731

    def rank(r):
        e = _eng(ck, r)
        g = torch.Generator().manual_seed(100 + r)
        streams = torch.randn(B // TP, 4, D, generator=g).to(BF)
        rows = i32(list(range(B)))
        g0 = E.r_combine(*E.r_head(streams, e.w_head, rows))
        g1 = VP.r_head_vp(streams, e.w_head, e.w_vp, TP)
        gg = torch.Generator().manual_seed(7 + e.group)
        live = [int(p < P - 1) for p in range(P)]  # the last block dead
        st = i32([300 + 41 * p + j for p in range(P) for j in range(n)])
        nv = i32([live[p] for p in range(P) for _ in range(n)])
        gidx = i32([e.group * TP * B + j for j in range(B)])
        vids = torch.randint(0, V, (B,), generator=gg, dtype=torch.int32)
        gown = g0.index_select(0, gidx.long())
        vids[1:n] = gown[: n - 1]  # block 0 accepts everything, by the real rule
        a = (vids, g0, gidx, st, st.clone(), nv, i32([p + 1 for p in range(P) for _ in range(n)]),
             i32([p % n for p in range(P)]), i32([0] + [1] * (P - 1)), streams, e.w_head, wm, None, None, None, None,
             i32(list(range(e.tp_rank * (B // TP), (e.tp_rank + 1) * (B // TP)))), B, 786432, 1e-5, "auto", n, 1 << 20,
             torch.ones(B, 1), i32([1 if j == 0 else 0 for _ in range(P) for j in range(n)]).float().view(B, 1),
             i32([64 * p for p in range(P) for _ in range(n)]))
        vrows = i32([e.group * B + j for j in range(B)])
        return g0, g1, SP.r_spec_mtp(*a), VP.r_spec_mtp_vp(*a, e.w_vp, vrows)

    out = world.run(rank)
    drafts = set()
    for r, (g0, g1, x, y) in enumerate(out):
        assert g1.shape == (WORLD * B,) and torch.equal(g0, g1), r
        assert len(x) == len(y) == 3 and all(torch.equal(p, q) for p, q in zip(x, y)), r
        assert y[2].shape == (P, n - 1) and int(y[0][0]) == n - 1, r
        drafts.add(tuple(y[2].flatten().tolist()))
    assert len(drafts) == DP  # every group's drafts are its own, the same on its ranks


def test_shards_cover_the_vocab(ck):
    s = [VP.shard_head_vp(ck, r, WORLD, V) for r in range(WORLD)]
    assert all(x["lm_head_k"].shape == (D, 8) and x["lm_head_k"].is_contiguous() for x in s)
    assert [int(x["start"]) for x in s] == [8 * r for r in range(WORLD)] and int(s[-1]["valid"]) == 2
    assert torch.equal(torch.cat([x["lm_head_k"][:, : int(x["valid"])].t() for x in s]), ck.t["lm_head.weight"])
    lg = VP.vp_logits(torch.randn(3, D).to(BF), s[-1])
    assert bool(lg[:, 2:].isneginf().all()) and bool(lg[:, :2].isfinite().all())


@pytest.mark.parametrize("fault", (None, "weight", "start", "rows"))
def test_selftest_case(world, ck, fault, monkeypatch):
    logs = []

    def rank(r):
        e = _eng(ck, r)
        if fault == "weight" and r == 9:
            e.w_vp["lm_head_k"] = e.w_vp["lm_head_k"].clone()
            e.w_vp["lm_head_k"][:, 0] *= 1.5
        if fault == "start":
            e.w_vp["start"] = e.w_vp["start"] + (1 if r == 9 else 0)
        if fault == "rows":
            e.group = (e.group + 1) % DP  # the wrong group's rows
        return ST.lm_head_vp_case_run(e, 24, lambda f: f, logs.append)

    if fault == "start":  # (rank 9's own logit slice shifts too)
        out = world.run(rank)
        assert out[9][0] == float("inf")
        return
    out = world.run(rank)
    if fault is None:
        assert all(err == 0.0 for err, _ in out), out[0]
        assert all(d["distinct_ids"] > 1 for _, d in out) and len(logs) == WORLD
    elif fault == "weight":
        assert out[9][0] == float("inf") and not out[9][1]["logits_bitwise"]
    else:
        assert all(err == float("inf") and not d["hidden_bitwise"] for err, d in out)


def test_profile_switch_and_cases(monkeypatch):
    from merlin.serving.glm5_flash.service import settings as S

    for k in (3, 1, 0):
        monkeypatch.setattr(S, "MTP_K", k)
        for name, p in S.PROFILES.items():
            e = S.engine_config(prof=p)
            c64 = name in (PDD, S.K1_PROFILES[2], S.K2_PROFILES[2])  # (and the k 1 and k 2 decode pools)
            on = c64 and k > 0
            assert p.lm_head_vp == int(c64) and e.lm_head_vp == int(on), (name, k)
            assert ST.lm_head_vp_cases(e) == (tuple(p.spec_rows) if on else ()), (name, k)
            assert not c64 or p.spec_rows == ((24,) if name == S.K2_PROFILES[2] else (16, 24))
    monkeypatch.setattr(S, "MTP_K", 1)
    e = dataclasses.replace(S.engine_config(prof=S.PROFILES[PDD]), spec_rows=(16, 24, 32))
    assert ST.lm_head_vp_cases(e) == (16, 24, 32)


def test_only_a_serving_engine_loads_and_runs_it(world, ck):
    e = _eng(ck, 3)
    assert VP.serves(e, False) and not VP.serves(e, True)
    for f in ("lm_head_vp", "dp_spec"):
        old = getattr(e.ecfg, f)
        setattr(e.ecfg, f, 0)
        assert VP.load_head(e, ck) is None
        setattr(e.ecfg, f, old)
    e.w_vp = None
    assert not VP.serves(e, False) and not VP.serves(SimpleNamespace(ecfg=e.ecfg), False)


def test_install_adds_the_cases_to_their_group():
    from merlin.serving.glm5_flash.service import selftest as T

    assert T.VP_INSTALLED
    own = [T.Case("a", "dsa_arena", None), T.Case("b", "later", None)]
    g = dict(device_cases=lambda *a: list(own), Case=T.Case)
    ST.install(g)
    on = SimpleNamespace(ecfg=SimpleNamespace(lm_head_vp=1, dp_spec=True, spec_rows=(24, 16)))
    off = SimpleNamespace(ecfg=SimpleNamespace(lm_head_vp=0, dp_spec=True, spec_rows=(24, 16)))
    assert g["device_cases"](off, 0, 32, print, lambda f: f) == own
    got = g["device_cases"](on, 0, 32, print, lambda f: f)
    assert [c.name for c in got] == ["a", "lm_head_vp_b16", "lm_head_vp_b24", "b"]
    assert {c.test for c in got[:3]} == {"dsa_arena"}
