"""glm-8k1k-c1 plan 5: the solo form's world-sharded vocab heads (`EngineConfig.head_world`) on CPU, against the TP
heads they replace.

C1's solo verify (one request, block 0 live) computes 4 vocab heads an iteration (the verify head and the 3 MTP draft
heads). With head_world every rank (g, t) of the 32-rank replica computes every DP group's rows over quarter g of its
TP vocab shard t, and one world all-gather of packed (value, id) pairs gives every group's ids. The collectives run in a threaded 32-rank emulation (`_Coll`); the data are
small integers wherever two forms run a GEMV at different shapes, so CPU accumulation order cannot differ, and every
value of the world form must equal the TP form's bit for bit, ties to the lowest token id included.

    python3 -m pytest -q tests/test_c1_head_world.py
"""

from __future__ import annotations

import threading

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.neuron.engine import engine as E  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import spec as SP  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import common as C  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import dsa, mhc  # noqa: E402
from merlin.serving.glm5_flash.service import selftest as ST  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402
from merlin.serving.glm5_flash.service.scheduler import Plan, ReplicaScheduler  # noqa: E402

WORLD, TP, B, N = 32, 8, 8, 4  # the replica, the attention TP group, the 8-row bucket, k = 3 (blocks of N rows)
DP = WORLD // TP
BF = torch.bfloat16
I32 = torch.int32


class _Coll:
    """Threaded stand-in for the engine's collectives over one 32-rank replica (`engine._ag` / `_rs`): every rank's
    thread calls them in the same order; each call waits for its group's members and concatenates (all-gather) or sums
    and splits (reduce-scatter) along dim 0, in rank order."""

    def __init__(self, world: int = WORLD, tp: int = TP):
        self.world, self.tp = world, tp
        self.cv = threading.Condition()
        self.buf: dict = {}
        self.seq: dict = {}
        self.tls = threading.local()

    def _members(self, r: int, scope: str) -> list[int]:
        if scope == "world":
            return list(range(self.world))
        g = r // self.tp
        return list(range(g * self.tp, (g + 1) * self.tp))

    def _gather(self, x, scope):
        r = self.tls.rank
        mem = self._members(r, scope)
        n = self.seq.get((r, scope), 0)
        self.seq[(r, scope)] = n + 1
        key = (scope, mem[0], n)
        with self.cv:
            self.buf.setdefault(key, {})[r] = x.contiguous().clone()
            self.cv.notify_all()
            assert self.cv.wait_for(lambda: len(self.buf[key]) == len(mem), timeout=60), ("collective stalled", key)
            parts = [self.buf[key][m] for m in mem]
        return parts, mem.index(r)

    def ag(self, x, scope):
        parts, _ = self._gather(x, scope)
        return torch.cat(parts, 0)

    def rs(self, x, scope):
        parts, i = self._gather(x, scope)
        tot = parts[0].clone()
        for p in parts[1:]:
            tot = tot + p
        return tot.chunk(len(parts), 0)[i].contiguous()

    def run(self, fn):
        """fn(rank) on every rank's thread -> [result per rank]."""
        out, errs = [None] * self.world, []

        def target(r):
            self.tls.rank = r
            try:
                out[r] = fn(r)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errs.append(exc)
                with self.cv:
                    self.cv.notify_all()

        ts = [threading.Thread(target=target, args=(r,)) for r in range(self.world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0]
        return out


@pytest.fixture
def coll(monkeypatch):
    c = _Coll()
    monkeypatch.setattr(E, "_ag", c.ag)
    monkeypatch.setattr(E, "_rs", c.rs)
    return c


def _ints(shape, gen, lo=-2, hi=3, density=1.0):
    x = torch.randint(lo, hi, shape, generator=gen).float()
    if density < 1.0:
        x = x * (torch.rand(shape, generator=gen) < density).float()
    return x.to(BF)


def _head(V: int, D: int, seed: int, density: float = 1.0):
    """A full integer lm_head / embedding [V, D] and the TP shard dicts of the 8 TP ranks (`mhc.shard_head` layout)."""
    g = torch.Generator().manual_seed(seed)
    W, Em = _ints((V, D), g, -1, 2, density), _ints((V, D), g, -2, 3)
    per = V // TP
    shards = [{"lm_head": W[t * per:(t + 1) * per], "embed": Em[t * per:(t + 1) * per],
               "start": torch.tensor(t * per, dtype=I32), "valid": torch.tensor(per, dtype=I32),
               "norm": torch.ones(D, dtype=BF)} for t in range(TP)]
    return W, shards


def _lowest_argmax(lg):
    m = lg.max(dim=-1, keepdim=True).values
    idx = torch.arange(lg.shape[-1]).expand_as(lg)
    return torch.where(lg == m, idx, torch.full_like(idx, lg.shape[-1])).min(dim=-1).values.to(I32)


# ------------------------------------------------------------------------------------------------ config / profile


def test_c1_profile_runs_the_world_head_in_its_solo_form():
    p = S.PROFILES["C1"]
    assert p.head_world and p.spec_solo
    assert [n for n, q in S.PROFILES.items() if q.head_world] == ["C1"]
    e = S.engine_config(prof=p)
    assert e.head_world
    e3 = type(e)(**{**e.__dict__, "mtp_k": 3})  # (the conftest runs with GLM_MTP=0)
    assert e3.spec_solo_rows == 8 and e3.world == 32 and e3.tp == 8 and e3.head_world_on
    assert not type(e)(**{**e3.__dict__, "spec_solo": False}).head_world_on  # bound to the solo form
    assert not type(e)(**{**e3.__dict__, "world": 8}).head_world_on  # one DP group: nothing to shard over
    assert not type(e)(**{**e3.__dict__, "head_world": False}).head_world_on
    for name in ("C2", "C4", "C8", "C16", "C32", "C64", "C128", "AGENTX_C1", "AGENTX_UC_C1"):
        assert not S.engine_config(prof=S.PROFILES[name]).head_world, name


def test_head_quarter_rows_start_valid():
    D = 4
    w = {"lm_head": torch.arange(24 * D, dtype=torch.float32).view(24, D).to(BF), "start": torch.tensor(120, dtype=I32),
         "valid": torch.tensor(20, dtype=I32), "norm": torch.ones(D, dtype=BF)}  # the last shard: 4 padded rows
    qs = [mhc.head_quarter(w, g, 4) for g in range(4)]
    for g, q in enumerate(qs):
        assert torch.equal(q["lm_head"], w["lm_head"][6 * g:6 * g + 6]) and q["lm_head"]._base is None
        assert int(q["start"]) == 120 + 6 * g and q["norm"] is w["norm"]
    assert [int(q["valid"]) for q in qs] == [6, 6, 6, 2] and qs[0]["valid"].dtype == I32
    with pytest.raises(AssertionError):
        mhc.head_quarter(w, 0, 5)


def test_world_combine_equals_tp_combine_with_planted_ties():
    """The combine over 32 quarters (packed pairs, `mhc.combine_packed`) against the combine over 8 TP shards and the
    lowest index of each row's maximum, on fp32 logits with equal maxima inside a quarter, across a quarter boundary,
    across a TP shard boundary, at both vocab ends and on an all-equal row."""
    V = 32 * 50
    per, q = V // TP, V // WORLD
    g = torch.Generator().manual_seed(3)
    rows = 16
    lg = (torch.randn(rows, V, generator=g) * 3).to(BF).float()
    pats = [(10, 20), (q - 1, q), (per - 1, per), (0, V - 1), (3 * per + q + 4, 6 * per + 2 * q), (q * 7 + 3,), ()]
    for r in range(rows):
        p = pats[r % len(pats)]
        if not p:
            lg[r] = 2.0
        for c in p:
            lg[r, c] = 50.0
    want = _lowest_argmax(lg)
    tv, ti = [], []
    for t in range(TP):
        v, i = lg[:, t * per:(t + 1) * per].max(-1)
        tv.append(v)
        ti.append(i.to(I32) + t * per)
    assert torch.equal(mhc.combine_argmax(torch.stack(tv), torch.stack(ti)), want)
    packed = []
    for g_ in range(DP):
        for t in range(TP):  # world order: rank g * tp + t holds quarter g of shard t
            lo = t * per + g_ * q
            w = {"start": torch.tensor(lo, dtype=I32)}
            packed.append(mhc.pack_argmax(*mhc.local_argmax(lg[:, lo:lo + q], w)))
    assert torch.equal(mhc.combine_packed(torch.stack(packed)), want)
    assert torch.equal(mhc.combine_packed(torch.stack(packed[::-1])), want)  # shard order does not matter


# ------------------------------------------------------------------------------------------------ the verify head


def test_verify_head_world_regions_equal_tp_regions(coll, monkeypatch):
    """`r_head` + `r_combine` against `r_head_world` + `r_combine_world` over the replica's 32 ranks: the same
    [world * B] ids (r_combine's layout) on every rank; integer logits, so most rows hold exact ties."""
    monkeypatch.setattr(mhc, "final_hidden", lambda streams, w, eps=1e-5: streams[:, 0])
    D, V = 64, 32 * 6
    W, shards = _head(V, D, seed=5)
    g = torch.Generator().manual_seed(6)
    hid = _ints((DP * B, D), g)  # every group's rows, group-major
    rows = torch.arange(B, dtype=I32)

    def rank_fn(r):
        g_, t = divmod(r, TP)
        streams = hid[g_ * B + t:g_ * B + t + 1].view(1, 1, D).expand(1, 4, D).contiguous()
        g_tp = E.r_combine(*E.r_head(streams, shards[t], rows))
        g_hw = E.r_combine_world(E.r_head_world(streams, mhc.head_quarter(shards[t], g_, DP)), DP, TP)
        return g_tp, g_hw

    out = coll.run(rank_fn)
    want = _lowest_argmax(torch.nn.functional.linear(hid, W).float())
    ties = 0
    lg = torch.nn.functional.linear(hid, W).float()
    srt = lg.sort(-1, descending=True).values
    ties = int((srt[:, 0] == srt[:, 1]).sum())
    assert ties >= 4  # the tie rule is exercised
    for r, (g_tp, g_hw) in enumerate(out):
        assert torch.equal(g_tp, g_hw)
        assert g_hw.shape == (WORLD * B,)
        for rr in range(WORLD):
            gg = rr // TP
            assert torch.equal(g_hw[rr * B:(rr + 1) * B], want[gg * B:(gg + 1) * B])


# ------------------------------------------------------------------------------------------------ the MTP passes


def _mtp_fakes(monkeypatch):
    """Row-wise exact stand-ins: the norms multiply by their (integer) weights, the DSA op and the FFN are integer
    functions of their own rows."""
    monkeypatch.setattr(C, "rms_norm", lambda x, w, eps: (x.float() * w.float()).to(x.dtype))
    monkeypatch.setattr(dsa, "dsa_forward", lambda x, w, lat, ik, ig, slots, start, n_valid, Cb, pk=None, **kw: (
        torch.remainder(x.float(), 5) * n_valid.float().view(-1, 1, 1)))
    monkeypatch.setattr(E, "_ffn_core", lambda hn, w, impl, *a, **kw: torch.remainder(hn.float(), 3))


def _mtp_world(seed: int):
    """The MTP layer's weights (eh_proj sparse integers: x stays small), a small integer vocab, per-rank head shards."""
    D = SP.D
    g = torch.Generator().manual_seed(seed)
    eh = _ints((D, 2 * D), g, -1, 2, density=0.002)
    ones = torch.ones(D, dtype=BF)
    wm = {"eh": eh, "enorm": ones, "hnorm": ones, "in_norm": ones, "post_norm": ones, "head_norm": ones, "attn": None,
          "ffn": None}
    V = 32 * 6
    W, shards = _head(V, D, seed + 1, density=0.01)
    return wm, W, shards, V


def test_mtp_pass_world_equals_tp(coll, monkeypatch):
    """`spec._mtp_pass` in both forms on every rank: hz (this group's rows) bit for bit, and the group's greedy ids
    (`_world_argmax` vs `_group_argmax`) equal, and equal to the lowest argmax of hz over the whole vocab."""
    _mtp_fakes(monkeypatch)
    wm, W, shards, V = _mtp_world(11)
    D = SP.D
    g = torch.Generator().manual_seed(12)
    toks = torch.randint(0, V, (DP, B), generator=g).to(I32)
    hid = _ints((DP * B, D), g)
    nv = torch.tensor([1] * N + [0] * N, dtype=I32)
    slots = nv.clone()
    stc = torch.arange(B, dtype=I32) * nv

    def rank_fn(r):
        g_, t = divmod(r, TP)
        h = hid[g_ * B + t:g_ * B + t + 1]
        args = (toks[g_], h, slots, stc, nv, shards[t], wm, None, None, None, None, B, 1024, 1e-5, "auto")
        hz, vals, ids = SP._mtp_pass(*args, nrow=N)
        gid = SP._group_argmax(vals, ids)
        grows = torch.arange(g_ * B, (g_ + 1) * B, dtype=I32)
        hz2, packed, none = SP._mtp_pass(*args, nrow=N, wq=mhc.head_quarter(shards[t], g_, DP), grows=grows)
        assert none is None and packed.shape == (DP * B, 2)
        return hz, gid, hz2, SP._world_argmax(packed, grows)

    out = coll.run(rank_fn)
    for r, (hz, gid, hz2, gid2) in enumerate(out):
        assert hz.dtype == hz2.dtype == BF and torch.equal(hz.view(torch.int16), hz2.view(torch.int16)), r
        assert torch.equal(gid, gid2), r
        assert torch.equal(gid, _lowest_argmax(torch.nn.functional.linear(hz, W).float())), r
    assert len({int(x) for o in out for x in o[1]}) > 4  # not a degenerate vocab


@pytest.mark.parametrize("use", [0, 1])
def test_r_spec_mtp_world_equals_tp(coll, monkeypatch, use):
    """`spec.r_spec_mtp` (acceptance, pass 1 over every row, the 2 chained passes) in both forms on every rank: the
    acceptance, the committed tokens and the next drafts equal (real and synthetic acceptance)."""
    _mtp_fakes(monkeypatch)
    wm, W, shards, V = _mtp_world(21)
    D = SP.D
    g = torch.Generator().manual_seed(22)
    hid = _ints((DP * B, D), g)
    vids = torch.randint(0, V, (DP, B), generator=g).to(I32)
    gv = vids.clone()  # the verify's greedy ids: group g accepts g % N of block 0's drafts in the real mode
    for g_ in range(DP):
        acc = g_ % N
        for j in range(N - 1):
            gv[g_, j] = vids[g_, j + 1] if j < acc else (vids[g_, j + 1] + 1) % V
    g_all = gv.view(DP, 1, B).expand(DP, TP, B).reshape(WORLD * B).contiguous()
    nv = torch.tensor([1] * N + [0] * N, dtype=I32)
    slots = nv.clone()
    st = torch.tensor([700 + j for j in range(N)] + [0] * N, dtype=I32)
    a_in = torch.tensor([2, 0], dtype=I32)
    use_in = torch.tensor([use, use], dtype=I32)

    def rank_fn(r):
        g_, t = divmod(r, TP)
        streams = hid[g_ * B + t:g_ * B + t + 1].view(1, 1, D).expand(1, 4, D).contiguous()
        gidx = torch.arange(g_ * TP * B, g_ * TP * B + B, dtype=I32)
        lrows = torch.tensor([t], dtype=I32)
        args = (vids[g_], g_all, gidx, st, st, nv, slots, a_in, use_in, streams, shards[t], wm, None, None, None,
                None, lrows, B, 1024, 1e-5, "auto", N, 9216)
        tp = SP.r_spec_mtp(*args)
        hw = SP.r_spec_mtp(*args, None, None, None, None, mhc.head_quarter(shards[t], g_, DP),
                           torch.arange(g_ * B, (g_ + 1) * B, dtype=I32))
        return tp, hw

    out = coll.run(rank_fn)
    accs = set()
    for r, ((a, toks, d), (a2, toks2, d2)) in enumerate(out):
        assert torch.equal(a, a2) and torch.equal(toks, toks2) and torch.equal(d, d2), r
        assert d.shape == (B // N, N - 1)
        accs.add(int(a[0]))
    assert accs == ({2} if use else {0, 1, 2, 3})


def test_spec_launch_head_world_regions(monkeypatch):
    """`spec.spec_launch` on a fake rank-0 engine with C1's 32-rank config (k 3, the 8-row bucket, spec_solo,
    head_world): the solo plan launches the world head (`_launch_head_world`) and the `spec_mtp4_hw` region with the
    quarter and the group rows; the full plan keeps the TP head and `spec_mtp4`."""
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(E, "r_embed", lambda ids, w, hc: ids.float().view(-1, 1, 1).expand(-1, hc, 4).contiguous())
    monkeypatch.setattr(SP.mhc, "final_hidden", lambda streams, w: streams[:, 0])
    monkeypatch.setattr(SP, "_group_argmax", lambda vals, ids: ids)
    monkeypatch.setattr(SP, "_world_argmax", lambda packed, grows: packed)
    passes = []

    def fake_pass(toks, h, slots, stc, nv, w_head, wm, lat, ik, ig, pk, B_, Cb, eps, impl, keep_all=None, base=None,
                  nrow=1, drows=None, wq=None, grows=None):
        passes.append((wq, None if grows is None else grows.tolist()))
        ids = (toks + 1).to(I32)
        return torch.zeros(toks.shape[0], SP.D, dtype=BF), ids, ids

    monkeypatch.setattr(SP, "_mtp_pass", fake_pass)
    e = S.engine_config(prof=S.PROFILES["C1"])
    e = type(e)(**{**e.__dict__, "mtp_k": 3})
    assert e.head_world_on
    seen: dict = {"regions": [], "heads": []}
    wq = {"quarter": 1}

    class Eng:
        ecfg, group, tp, tp_rank, world, dp = e, 0, 8, 0, 32, 4
        w_head, wm, mpools, w_head_q = None, None, (None, None, None, None), wq

        class cfg:
            hc_mult, rms_norm_eps = 4, 1e-5

        _stage: dict = {}

        def _compiled(self, name, fn):
            seen["regions"].append(name)
            return fn

        def _i32(self, x):
            return torch.tensor(x, dtype=I32)

        def _staged(self, key, values):
            return torch.tensor(list(values), dtype=I32)

        def _valid_rows(self, key, sig, build):
            return build().to(torch.float32).view(-1, 1)

        _throttle = staticmethod(lambda pend, out: pend.append(out))

        def _layers(self, streams, kind, meta, pend):
            return streams

        def _launch_head(self, streams, rows, pend):
            seen["heads"].append("tp")
            return streams[:, 0, 0].to(I32) + 1

        def _launch_head_world(self, streams, pend):
            seen["heads"].append("world")
            return streams[:, 0, 0].to(I32) + 1

    eng = Eng()
    sc = ReplicaScheduler(e, S.EOS_IDS, chunk=S.CHUNK, max_rows=1, warmed=S.warm_shapes(e), strict=True,
                          spec={"mode": "real", "al": 3.0})
    sc.apply_events([("add", 1, [1000, 1001, 1002, 1003], 50, True)])
    plan = sc.plan()
    sc.apply_tokens(plan, [7])
    plan = sc.plan()
    assert plan.kind == "spec" and plan.shape[1] == 8 and plan.shape[3:] == ("solo",), plan.shape
    h = SP.spec_launch(eng, plan)
    assert seen["heads"] == ["world"] and "spec_mtp4_hw" in seen["regions"] and "spec_mtp4" not in seen["regions"]
    assert passes == [(wq, list(range(8)))] * 3 and h.n == 4
    passes.clear()
    seen["regions"].clear()
    seen["heads"].clear()
    full = Plan("spec", plan.seqs, None, plan.shape[:3], spec=plan.spec)
    h2 = SP.spec_launch(eng, full)
    assert seen["heads"] == ["tp"] and "spec_mtp4" in seen["regions"] and "spec_mtp4_hw" not in seen["regions"]
    assert passes == [(None, None)] * 3 and h2.n == 4


# ------------------------------------------------------------------------------------------------ the self-test


def test_head_world_exit_codes():
    assert [ST.exit_code("head_world", k) for k in ST.KINDS] == [120, 121, 122]
    for c, k in zip((120, 121, 122), ST.KINDS):
        assert ST.describe(c) == f"selftest head_world {k}"
    assert ST.tol_of("head_world") == 0.0
    assert ST.describe(119) is None and ST.describe(123) is None
    assert "head_world" not in ST.ALL_TESTS  # device only (collectives): not a stub case


def test_head_world_tie_inputs_expectations():
    """The crafted tie sets: row 0's maximum on world ranks 1 and 8, where rank 8 (g 1, t 0) holds the lower token
    ids; the expected ids are the combine of every rank's crafted pairs."""
    per, q = 19360, 4840
    sets = ST.head_world_tie_sets(WORLD, DP * B)
    assert sets[0] == (1, 8) and all(sets)
    ins = [ST.head_world_tie_inputs(r, TP, DP, B, per, q) for r in range(WORLD)]
    exp_t, exp_w = ins[0][2], ins[0][4]
    assert all(torch.equal(x[2], exp_t) and torch.equal(x[4], exp_w) for x in ins)
    for g_ in range(DP):  # the TP combine of group g_'s 8 ranks, in r_combine's layout
        got = mhc.combine_argmax(torch.stack([ins[g_ * TP + t][0] for t in range(TP)]),
                                 torch.stack([ins[g_ * TP + t][1] for t in range(TP)]))
        for r in range(g_ * TP, (g_ + 1) * TP):
            assert torch.equal(exp_t[r * B:(r + 1) * B], got)
    ids = mhc.combine_packed(torch.stack([x[3] for x in ins]))  # [dp B], group-major
    assert int(ids[0]) == 1 * q + 0  # rank 8's quarter (ids 4840 ..), not rank 1's (19360 ..)
    assert torch.equal(exp_w, ids.view(DP, 1, B).expand(DP, TP, B).reshape(-1))
    lg, exp_l = ST.head_world_tie_logits(DP * B, q, 1)
    assert torch.equal(_lowest_argmax(lg), exp_l)


def test_head_world_case_runs_on_a_threaded_replica(coll, monkeypatch):
    """`selftest.head_world_case_run` on 32 fake ranks (the engine's regions uncompiled, the threaded collectives, the
    real vocab size at D 64): 0 differing ids / logits / tie results on every rank, and a corrupted quarter is caught."""
    monkeypatch.setattr(C, "rms_norm", lambda x, w, eps: (x.float() * w.float()).to(x.dtype))
    D, V = 64, 154880
    W, shards = _head(V, D, seed=31)
    e = S.engine_config(prof=S.PROFILES["C1"])
    e = type(e)(**{**e.__dict__, "mtp_k": 3})
    logs = []

    class Eng:
        ecfg, dev, tp, dp, world = e, torch.device("cpu"), TP, DP, WORLD

        class cfg:
            hidden_size, hc_mult = D, 4

    def make(r, corrupt=False):
        eng = Eng()
        eng.rank = r
        eng.group, eng.tp_rank = divmod(r, TP)
        eng.w_head = shards[eng.tp_rank]
        eng.w_head_q = mhc.head_quarter(shards[eng.tp_rank], eng.group, DP)
        if corrupt and r == 13:
            eng.w_head_q["lm_head"][5] = eng.w_head_q["lm_head"][5] + 1
        return eng

    res = coll.run(lambda r: ST.head_world_case_run(make(r), lambda f: f, logs.append))
    assert res == [0.0] * WORLD, logs[:2]
    assert "'ids_differ': 0" in logs[0] and "'first_index_differ': 0" in logs[0]
    coll2 = _Coll()
    monkeypatch.setattr(E, "_ag", coll2.ag)
    monkeypatch.setattr(E, "_rs", coll2.rs)
    res = coll2.run(lambda r: ST.head_world_case_run(make(r, corrupt=True), lambda f: f, logs.append))
    assert res[13] > 0
