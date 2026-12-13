"""The latency layout's MTP (C1, `EngineConfig.mtp_k` on decode_layout "l64") on the CPU (no device, no model): the speculative loop
(engine/l64_spec.py `SpecDriver`) on a fake latency decoder, the draft region's tensor glue (`l64.r_spec_draft`,
`r_mtp_first`), the MTP prompt fill (`l64_spec.r_mtp_fill`) and its handoff (`l64.r_handoff_mtp`), the engine's
speculative launch / collect, the scheduler's token lists, and the service wiring (profile, warm-up rows, /config).

The fake decoder's next token is a hash of the request's whole prefix as its caches hold it:
  verify: writes every row's token into the slot's position cache FIRST (all rows' writes before any read), then per
      row chains the KDA state from KDA slot kin and stores row i's state into kout[i]; row i's greedy id = F(prefix
      read from the position cache) if the chained KDA state agrees with that prefix, else a poisoned id (a wrong KDA
      slot or a stale cache entry changes the ids);
  MTP: writes its own position cache (token after the position) and drafts F of the prefix it holds, deliberately
      wrong at some positions (so every acceptance count 0..k occurs).

    python3 -m pytest -q merlin/serving/glm5_flash/tests/test_l64_mtp.py

Ported from glm5-trn2 00974375 tests/test_mtp_spec_loop.py and tests/test_c1mtp_p3_prefill.py (the served paths).
"""

from __future__ import annotations

import random
from collections import deque

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.neuron.engine import engine as E  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import l64 as L  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine import l64_spec as LS  # noqa: E402
from merlin.serving.glm5_flash.neuron.engine.config import EngineConfig  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import common as C  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import dsa, mhc  # noqa: E402
from merlin.serving.glm5_flash.service import settings as S  # noqa: E402
from merlin.serving.glm5_flash.service.scheduler import DecodeRow, PrefillChunk, ReplicaScheduler  # noqa: E402

V = 1000
Dm = 4096
bf = torch.bfloat16


def i32(v):
    return torch.tensor(v, dtype=torch.int32)


def F(prefix) -> int:
    h = 1469598103934665603
    for t in prefix:
        h = ((h ^ (t + 7)) * 1099511628211) % (1 << 61)
    return h % V


class FakeL64:
    mtp = True
    dev = "cpu"

    def __init__(self, k=3, S_=3, cmax=10_000):
        self.k, self.ksnap, self.S, self.cmax = k, k + 2, S_, cmax
        self.cache = {s: {} for s in range(S_)}  # slot -> pos -> token (the main DSA caches)
        self.mcache = {s: {} for s in range(S_)}  # slot -> pos -> token at pos + 1 (the MTP layer's caches)
        self.kda = {}  # KDA slot -> the prefix tuple its state encodes
        self.first = {}  # slot -> token 0 (the fake MTP's view of the prompt start)
        self.last_streams = None
        self._stage = {}
        self.calls = []

    kslot = L.L64Decode.kslot
    _staged = L.L64Decode._staged

    def slot(self, s):
        return i32([s])

    def bucket(self, pos):
        return 1 << 30

    def prefix(self, s, pos):
        return tuple(self.cache[s].get(q, -1) for q in range(pos + 1))

    def verify(self, vids, slot, start, nv, Cb, kin, kout, pend, keep):
        self.calls.append("verify")
        kin, kout = int(kin), [int(v) for v in kout]
        rows = [int(p) for p in start.tolist()]
        for t, pos in zip(vids.tolist(), rows):  # every row's cache write before any read
            if pos < self.cmax:
                self.cache[slot][pos] = t
        st = self.kda.get(kin, ("unset",))
        out = []
        for i, (t, pos) in enumerate(zip(vids.tolist(), rows)):
            st = st + (t,)
            self.kda[kout[i]] = st
            pre = self.prefix(slot, min(pos, self.cmax - 1))
            out.append(F(pre) if st == pre else 999)
        self.last_streams = torch.tensor(out)
        return i32(out)

    def _draft(self, s, pos, tok):
        if pos < self.cmax:
            self.mcache[s][pos] = tok
        pre = (self.first[s],) + tuple(self.mcache[s].get(q, -1) for q in range(pos + 1))
        d = F(pre)
        bad = random.Random(7919 * pos + 3).random() < 0.25  # wrong drafts at ~1 / 4 of positions (pseudo-random)
        return (d + 1) % V if bad else d

    def spec_draft(self, vids, g, start, kout, kall, a_in, use_in, slot, Cb, pend, keep):
        """`l64.r_spec_draft`'s semantics on host values."""
        self.calls.append("spec_draft")
        k = len(vids) - 1
        v, gg = vids.tolist(), g.tolist()
        a_real = 0
        while a_real < k and v[1 + a_real] == gg[a_real]:
            a_real += 1
        a = int(a_in[0]) if int(use_in[0]) else a_real
        toks = [v[1 + i] if i < a else gg[a] for i in range(k + 1)]
        st = start.tolist()
        d = [self._draft(slot, pos, t) for t, pos in zip(toks, st)]
        acc = [gg[a], d[a]]
        prev = d[a]
        for i in range(1, k):
            prev = self._draft(slot, st[0] + a + i, prev)
            acc.append(prev)
        s2 = [p + a + 1 for p in st]
        kin2 = int(kout[a])
        ko2 = [x for x in kall.tolist() if x != kin2][:k + 1]
        return i32(acc), i32(s2), i32([1] * (k + 1)), i32([kin2]), i32(ko2), i32([a] + toks)

    def mtp_reset(self, slot, pend):
        self.calls.append("mtp_reset")
        self.mcache[slot] = {}

    def mtp_first(self, y, slot, p, Cb, pend, keep):
        """The MTP step at p - 2 with token y, then k - 1 chained steps -> [y, d1 .. dk]."""
        self.calls.append("mtp_first")
        t = int(y[0])
        acc = [t]
        for i in range(self.k):
            t = self._draft(slot, p - 2 + i, t)
            acc.append(t)
        return i32(acc)


def plain(prompt, n):
    seq = list(prompt)
    for _ in range(n):
        seq.append(F(tuple(seq)))
    return seq[len(prompt):]


def ingest(fk, slot, prompt, fill: bool = True):
    """The state a prefill + handoff leaves: positions 0 .. L-2 in the caches, the KDA state in slot j 0, and (the
    MTP prompt fill) the MTP caches at 0 .. L-2 with token t + 1."""
    L_ = len(prompt)
    fk.cache[slot] = {q: t for q, t in enumerate(prompt[:L_ - 1])}
    fk.kda[fk.kslot(slot, 0)] = tuple(prompt[:L_ - 1])
    fk.first[slot] = prompt[0]
    fk.mcache[slot] = {q: prompt[q + 1] for q in range(L_ - 1)} if fill else {}


# ------------------------------------------------------------------------------------------- the loop
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_spec_loop_commits_plain_greedy(k):
    fk = FakeL64(k=k)
    drv = LS.SpecDriver(fk)
    hist = [0] * (k + 1)
    for slot, prompt in ((1, [5, 17, 33, 2, 9]), (2, [400, 3]), (1, [77, 78, 79, 80, 81, 82, 83]), (2, [42])):
        n = 60
        ref = plain(prompt, n)
        ingest(fk, slot, prompt)
        pend = deque()
        p = len(prompt) if len(prompt) > 1 else 2  # a one-token prompt: the prefill head emitted token 1
        out = [] if len(prompt) > 1 else [ref[0]]
        if len(prompt) == 1:
            fk.cache[slot][0] = prompt[0]
            fk.kda[fk.kslot(slot, 0)] = (prompt[0],)
        drv.start(slot, p, pend, reset_mtp=False)
        y = prompt[-1] if len(prompt) > 1 else ref[0]
        while len(out) < n:
            c = drv.step(slot, p, y, pend)
            assert 1 <= len(c) <= k + 1
            hist[len(c) - 1] += 1
            out += c
            p += len(c)
            y = c[-1]
        assert out[:n] == ref, (k, slot)
    if k <= 3:
        assert all(h > 0 for h in hist), hist  # every acceptance count occurs


def test_one_token_prompt_uses_the_handed_off_hidden():
    """p = 2 (a one-token prompt after its prefill head's token): the first drafts are the MTP layer's (mtp_first);
    only p < 2 would fall back to dummy drafts."""
    fk = FakeL64()
    drv = LS.SpecDriver(fk)
    drv.start(1, 2, deque(), reset_mtp=False)
    assert drv.state[1].hidden
    drv.start(1, 1, deque(), reset_mtp=False)
    assert not drv.state[1].hidden


def test_rejected_kda_slot_poisons():
    """Sensitivity: a verify that reads a stale KDA slot (here: the handoff's slot j 0 after a rejection) sees
    poisoned ids, so the loop's slot rotation is load-bearing."""
    fk = FakeL64()
    drv = LS.SpecDriver(fk)
    prompt = [5, 17, 33, 2, 9]
    ingest(fk, 1, prompt)
    pend = deque()
    drv.start(1, len(prompt), pend, reset_mtp=False)
    real = fk.verify
    fk.verify = lambda vids, slot, start, nv, Cb, kin, kout, pend, keep: real(vids, slot, start, nv, Cb, i32([1]),
                                                                              kout, pend, keep)
    out, p, y = [], len(prompt), prompt[-1]
    for _ in range(6):
        c = drv.step(1, p, y, pend)
        out += c
        p, y = p + len(c), c[-1]
    assert 999 in out or out != plain(prompt, len(out))


@pytest.mark.parametrize("k,al", [(3, 3.00), (3, 2.2), (1, 1.86), (4, 3.35)])
def test_synthetic_accept_tracks_the_fixed_al(k, al):
    """GLM_MTP_ACCEPT=synthetic: the real drafts and verify run; a step commits the first a drafts + the verify's g_a
    with a from error diffusion; with the scheduler's drops past max_tokens debited, the run's appended tokens /
    verify steps is within 2% of AL, each step commits 1 .. k + 1 tokens, the drafts first."""
    fk = FakeL64(k=k)
    drv = LS.SpecDriver(fk, accept="synthetic", al=al)
    rnd = random.Random(k)
    steps = appended = 0
    for r in range(40):
        slot = 1 + r % 2
        prompt = [rnd.randrange(V) for _ in range(5)]
        max_tokens = rnd.randrange(3, 40)
        ingest(fk, slot, prompt)
        pend = deque()
        drv.start(slot, len(prompt), pend, reset_mtp=False)
        n_out, y, p = 0, prompt[-1], len(prompt)
        while n_out < max_tokens:
            c = drv.step(slot, p, y, pend)
            assert 1 <= len(c) <= k + 1
            keep = c[:max_tokens - n_out]
            drv.debit(len(c) - len(keep))
            steps += 1
            appended += len(keep)
            n_out += len(keep)
            p += len(c)
            y = c[-1]
    assert abs(appended / steps / al - 1) <= 0.02, (appended, steps, appended / steps)
    assert abs(drv.syn_committed - al * drv.syn_steps) <= k + 1  # (the last request's tail still owed)


@pytest.mark.parametrize("accept", ["real", "synthetic"])
def test_same_launch_sequence_both_modes(accept):
    """Real and synthetic run the same launches (verify, spec_draft) with one iteration in flight; only a's source
    differs. A request's first step drafts with mtp_first, then launches two iterations; scratch slot 0 (reset)
    restarts every step."""
    seqs = {}
    for mode in ("real", "synthetic"):
        fk = FakeL64()
        drv = LS.SpecDriver(fk, accept=mode, al=3.0 if mode == "synthetic" else None)
        prompt = [5, 17, 33, 2, 9]
        ingest(fk, 1, prompt)
        pend = deque()
        drv.start(1, len(prompt), pend, reset_mtp=False)
        p, y, per = len(prompt), prompt[-1], []
        for _ in range(12):
            n0 = len(fk.calls)
            c = drv.step(1, p, y, pend)
            per.append(tuple(fk.calls[n0:]))
            p, y = p + len(c), c[-1]
        seqs[mode] = per
    assert seqs["real"] == seqs["synthetic"]
    assert seqs["real"][0] == ("mtp_first",) + ("verify", "spec_draft") * 2
    assert set(seqs["real"][1:]) == {("verify", "spec_draft")}
    fk = FakeL64()
    drv = LS.SpecDriver(fk)
    fk.first[0] = 0
    for rep in range(2):
        n0 = len(fk.calls)
        drv.start(0, 9000, deque(), reset_mtp=True)
        drv.step(0, 9000, 11, deque())
        assert tuple(fk.calls[n0:]) == ("mtp_reset", "mtp_first") + ("verify", "spec_draft") * 2


def test_step_refuses_a_lost_state():
    fk = FakeL64()
    drv = LS.SpecDriver(fk)
    ingest(fk, 1, [5, 6, 7])
    drv.start(1, 3, deque(), reset_mtp=False)
    with pytest.raises(RuntimeError, match="speculative state"):
        drv.step(1, 4, 7, deque())


# ------------------------------------------------------------------------------------------- the draft region's glue
def _stub_core(monkeypatch, seen=None):
    def core(ids, h, w_head, wm, pools, slots, start, nv, Cb, eps):
        if seen is not None:
            seen.append((ids.tolist(), start.tolist(), nv.tolist(), h.float().sum().item()))
        return ids + 100, h.float() + 1.0

    monkeypatch.setattr(L, "_mtp_core", core)
    monkeypatch.setattr(L.mhc, "final_hidden", lambda s, w: s)
    monkeypatch.setattr(L, "_chain_h", lambda z, wm: z * 2)


def test_r_spec_draft_device_logic(monkeypatch):
    """a = the leading match run (real) or a_in, the row tokens, the MTP rows (clamped to cmax - 1, n_valid 0 past it),
    the chained one-row steps from row a, the next positions / KDA slots."""
    seen = []
    _stub_core(monkeypatch, seen)
    vids, g = i32([9, 1, 2, 3]), i32([1, 2, 7, 8])  # drafts 1, 2 match g0, g1; 3 != g2 -> a 2
    kall, kout = i32([4, 10, 11, 12, 13]), i32([10, 11, 12, 13])  # kin 4
    streams = torch.arange(16, dtype=torch.float32).view(4, 4)
    for use, a_in, want in ((0, 0, 2), (1, 0, 0), (1, 3, 3)):
        seen.clear()
        acc, s2, nv2, kin2, ko2, info = L.r_spec_draft(vids, g, i32([50, 51, 52, 53]), kout, kall, i32([a_in]),
                                                       i32([use]), streams, None, {}, None, None, None, 2048, 52, 1e-5)
        a = want
        toks = [int(vids[1 + i]) if i < a else int(g[a]) for i in range(4)]
        assert info.tolist() == [a] + toks
        assert seen[0][:3] == (toks, [50, 51, 51, 51], [1, 1, 0, 0])
        assert [s[1] for s in seen[1:]] == [[min(50 + a + i, 51)] for i in (1, 2)]
        assert [s[3] for s in seen[1:]] == [(float(streams[a].sum()) + 4) * 2, ((float(streams[a].sum()) + 4) * 2
                                                                                 + 4) * 2]  # row a, then norm(z)
        assert acc.tolist() == [int(g[a]), toks[a] + 100, toks[a] + 200, toks[a] + 300]
        assert s2.tolist() == [51 + a + i for i in range(4)] and nv2.tolist() == [int(51 + a + i < 52) for i in range(4)]
        assert kin2.tolist() == [int(kout[a])] and ko2.tolist() == [x for x in kall.tolist() if x != int(kout[a])]


def test_r_spec_draft_more_kda_slots_than_k(monkeypatch):
    """kall longer than k + 2 -> kout_next = the first k + 1 of kall without kin_next."""
    _stub_core(monkeypatch)
    vids, g = i32([9, 1, 2, 3]), i32([1, 2, 7, 8])  # a 2
    out = L.r_spec_draft(vids, g, i32([50, 51, 52, 53]), i32([10, 11, 12, 13]), i32([4, 10, 11, 12, 13, 14, 15]),
                         i32([0]), i32([0]), torch.zeros(4, 4), None, {}, None, None, None, 2048, 9216, 1e-5)
    assert out[3].tolist() == [12] and out[4].tolist() == [4, 10, 11, 13]


def test_r_mtp_first(monkeypatch):
    seen = []
    _stub_core(monkeypatch, seen)
    hb = torch.zeros(3, 4)
    hb[2] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    acc = L.r_mtp_first(i32([7]), hb, i32([2]), None, {}, None, i32([2]), i32([49]), 3, 2048, 51, 1e-5)
    assert acc.tolist() == [7, 107, 207, 307]
    assert [s[0] for s in seen] == [[7], [107], [207]]
    assert [s[3] for s in seen] == [10.0, (10.0 + 4) * 2, ((10.0 + 4) * 2 + 4) * 2]  # h, then norm(z) chained
    assert [s[1] for s in seen] == [[49], [50], [50]] and [s[2] for s in seen] == [[1], [1], [0]]  # clamp / n_valid


def test_greedy_one_ag_equals_two(monkeypatch):
    """The MTP decoder's heads carry the shard ids in the values' AG (fp32: exact): the same ids."""
    monkeypatch.setitem(L._W, "fake", True)
    g = torch.Generator().manual_seed(4)
    Vs = 600
    w_head = {"lm_head": (torch.randn(Vs, Dm, generator=g) * 0.02).to(bf), "start": torch.tensor(0, dtype=torch.int32),
              "valid": torch.tensor(Vs - 7, dtype=torch.int32)}
    hn = torch.randn(4, Dm, generator=g).to(bf)
    a, b = L._greedy(hn, w_head, False), L._greedy(hn, w_head, True)
    assert torch.equal(a, b)


# ------------------------------------------------------------------------------------------- the prompt fill
def _w_attn(g):
    def r(*s):
        return (torch.randn(*s, generator=g) * 0.02).to(bf)

    return {"kv_a": r(dsa.KV_LORA, Dm), "kv_a_norm": (1 + r(dsa.KV_LORA)).to(bf), "idx_kg": r(2 * dsa.IDX_DIM, Dm),
            "idx_kn_w": (1 + r(dsa.IDX_DIM)).to(bf), "idx_kn_b": r(dsa.IDX_DIM),
            "idx_ape": torch.randn(dsa.KPOOL, dsa.IDX_DIM, generator=g),
            "q_a": r(dsa.Q_LORA, Dm), "q_a_norm": (1 + r(dsa.Q_LORA)).to(bf), "q_b": r(2 * dsa.QK_DIM, dsa.Q_LORA),
            "idx_wq": r(dsa.IDX_HEADS * dsa.IDX_DIM, dsa.Q_LORA), "idx_wp": r(dsa.IDX_HEADS, Dm)}


def _fill_weights(g, Vv):
    def r(*s):
        return (torch.randn(*s, generator=g) * 0.05).to(bf)

    w_head = {"embed": r(Vv, Dm), "start": torch.tensor(0, dtype=torch.int32),
              "valid": torch.tensor(Vv, dtype=torch.int32), "norm": (1 + r(Dm)).to(bf)}
    wm = {"eh": r(Dm, 2 * Dm), "enorm": (1 + r(Dm)).to(bf), "hnorm": (1 + r(Dm)).to(bf),
          "in_norm": (1 + r(Dm)).to(bf), "attn": _w_attn(g)}
    return w_head, wm


def test_project_kv_equals_project():
    g = torch.Generator().manual_seed(0)
    w = _w_attn(g)
    x = (torch.randn(6, Dm, generator=g)).to(bf)
    _q, lat, _qi, ik, ig, _wts = dsa.project(x, w)
    lat2, ik2, ig2 = dsa.project_kv(x, w)
    assert torch.equal(lat, lat2) and torch.equal(ik, ik2) and torch.equal(ig, ig2)


@pytest.fixture
def tp1(monkeypatch):
    monkeypatch.setattr(E, "_rs", lambda x, scope: x)
    monkeypatch.setattr(E, "_ag", lambda x, scope: x)


@pytest.mark.parametrize("n", [8, 5, 0])
def test_r_mtp_fill(tp1, n):
    """Rows 0 .. n - 1 of the chunk at their positions (token t + 1, hidden h_t), the pooled keys over [:Cb], hb[slot]
    = h of the last row; n 0 (an idle group): scratch slot 0 only."""
    g = torch.Generator().manual_seed(1)
    T, Vv, S_, Cmax, Cb, start, slot = 8, 300, 3, 32, 16, 4, 2
    w_head, wm = _fill_weights(g, Vv)
    streams = torch.randn(T, 4, Dm, generator=g).to(bf)
    ids = [int(v) for v in torch.randint(1, Vv, (T,), generator=g)]
    mids = (ids[1:n] + [77] + [0] * (T - n)) if n else [0] * T
    c = dsa.new_cache(S_, Cmax, pooled=True)
    pools = [c["lat"], c["ik"], c["ig"], c["pk"]]
    for t in pools:
        t.copy_(torch.randn(t.shape, generator=g).to(t.dtype))  # stale contents
    hb = torch.randn(S_, Dm, generator=g).to(bf)
    before = [t.clone() for t in pools] + [hb.clone()]
    sl = slot if n else 0
    LS.r_mtp_fill(streams, i32(mids), w_head, wm, *pools, hb, i32([sl]), i32([start]), i32([n]), i32([0]), Cb, 1e-5)
    lat, ik, ig, pk = pools
    h = mhc.final_hidden(streams, w_head)
    e = mhc.embed_partial(i32(mids), w_head)
    x = torch.nn.functional.linear(torch.cat([C.rms_norm(e, wm["enorm"], 1e-5), C.rms_norm(h, wm["hnorm"], 1e-5)], -1),
                                   wm["eh"])
    rl, rk, rg = dsa.project_kv(C.rms_norm(x, wm["in_norm"], 1e-5), wm["attn"])
    for t in range(T):
        pos = start + t
        if t < n:
            assert torch.equal(lat[sl, pos], rl[t]) and torch.equal(ik[sl, pos], rk[t]) and torch.equal(ig[sl, pos],
                                                                                                          rg[t]), t
        elif sl != 0:  # an invalid row writes scratch slot 0, never the request's slot
            assert torch.equal(lat[sl, pos], before[0][sl, pos]) and torch.equal(ik[sl, pos], before[1][sl, pos])
    if sl != 0:
        pkc = dsa.pool_keys(ik[sl:sl + 1, :Cb], ig[sl:sl + 1, :Cb], wm["attn"]["idx_ape"])
        assert torch.equal(pk[sl, :Cb // dsa.KPOOL], pkc[0].to(pk.dtype))
        assert torch.equal(pk[sl, Cb // dsa.KPOOL:], before[3][sl, Cb // dsa.KPOOL:])
        assert torch.equal(hb[sl], h[n - 1])  # the last row's hidden (this rank owns every row at TP 1)
    else:
        assert torch.equal(hb[0], torch.zeros(Dm, dtype=bf))
    for s in range(S_):  # other slots untouched (slot 0: scratch writes allowed)
        if s not in (sl, 0):
            assert all(torch.equal(a[s], b[s]) for a, b in zip(pools + [hb], before))


def test_r_mtp_fill_hidden_owner(tp1):
    """hb[slot] is nonzero only on the TP rank that owns the last row (rows [trk own, (trk + 1) own))."""
    g = torch.Generator().manual_seed(2)
    own = 4
    w_head, wm = _fill_weights(g, 50)
    streams = torch.randn(own, 4, Dm, generator=g).to(bf)  # this rank's own rows of a T = 8 chunk (TP 2)
    for trk, n, owner in ((0, 3, True), (1, 3, False), (1, 6, True), (0, 6, False), (0, 0, False)):
        c = dsa.new_cache(2, 16, pooled=True)
        hb = torch.ones(2, Dm, dtype=bf)
        LS.r_mtp_fill(streams, i32([1] * own), w_head, wm, c["lat"], c["ik"], c["ig"], c["pk"], hb, i32([1]),
                      i32([0]), i32([n]), i32([trk]), 8, 1e-5)
        h = mhc.final_hidden(streams, w_head)
        want = h[(n - 1) - trk * own] if owner else torch.zeros(Dm, dtype=bf)
        assert torch.equal(hb[1], want), (trk, n)


def test_r_handoff_mtp(monkeypatch):
    monkeypatch.setitem(L._W, "fake", True)  # _allsum = identity (one rank)
    g = torch.Generator().manual_seed(3)
    cp, cl = dsa.new_cache(3, 16, pooled=True), dsa.new_cache(4, 16, pooled=True)
    for t in list(cp.values()) + list(cl.values()):
        t.copy_(torch.randn(t.shape, generator=g).to(t.dtype))
    hp, hl = torch.randn(3, Dm, generator=g).to(bf), torch.randn(4, Dm, generator=g).to(bf)
    keys = ("lat", "ik", "ig", "pk")
    for ingrp in (1.0, 0.0):
        hl2 = hl.clone()
        cl2 = {k: v.clone() for k, v in cl.items()}
        L.r_handoff_mtp(*[cp[k] for k in keys], hp, i32([1]), torch.tensor([1.0]), torch.tensor([ingrp]),
                        *[cl2[k] for k in keys], hl2, i32([3]))
        for k in keys:
            assert torch.equal(cl2[k][3], cp[k][1]) and torch.equal(cl2[k][:3], cl[k][:3])
        assert torch.equal(hl2[3], hp[1] if ingrp else torch.zeros(Dm, dtype=bf))
        assert torch.equal(hl2[:3], hl[:3])


def test_r_mtp_reset():
    c = dsa.new_cache(3, 16, pooled=True)
    pools = [c["lat"], c["ik"], c["ig"], c["pk"]]
    for t in pools:
        t.fill_(1)
    hb = torch.ones(3, Dm, dtype=bf)
    L.r_mtp_reset(*pools, hb, i32([2]))
    assert all(not t[2].any() and bool(t[:2].all()) for t in pools + [hb])


def test_mtp_fill_launch_rows(monkeypatch):
    """`l64_spec.mtp_fill`: row t's token is the chunk's token t + 1, the last row's the item's nxt (the scheduler's
    latency-profile chunks end at L - 2 with nxt = prompt[L - 1]); an idle group fills nothing."""
    seen = {}
    eng = object.__new__(E.Engine)
    eng.dev = torch.device("cpu")
    eng.mtp_pre = dict(w=None, pools=(1, 2, 3, 4), hb=5, trk=6)
    eng.w_head, eng.cfg = None, type("Cfg", (), {"rms_norm_eps": 1e-5})()
    eng._compiled = lambda name, fn: (lambda *a: seen.setdefault(name, a)[0])
    eng._throttle = lambda pend, out: None
    meta = {"slots": 7, "start": 8, "n_valid": 9}
    LS.mtp_fill(eng, "streams", PrefillChunk(1, 0, [10, 11, 12], 13), 6, 4096, meta, None)
    a = seen["l64_mtp_fill"]
    assert a[1].tolist() == [11, 12, 13, 0, 0, 0] and a[4:9] == (1, 2, 3, 4, 5) and a[9:13] == (7, 8, 9, 6)
    assert a[13] == 4096 and "mtp_fill" in meta
    seen.clear()
    LS.mtp_fill(eng, "streams", None, 6, 4096, meta, None)
    assert seen["l64_mtp_fill"][1].tolist() == [0] * 6


# ------------------------------------------------------------------------------------------- the engine
def _engine(k=3):
    e = EngineConfig(world=32, tp=8, slots=3, cmax=S.CMAX, prefill_buckets=S.PREFILL_BUCKETS, decode_buckets=(1,),
                     context_buckets=S.CONTEXT_BUCKETS, decode_layout="l64", mtp_k=k)
    eng = object.__new__(E.Engine)
    eng.ecfg, eng.dev, eng._stage, eng.layers, eng.tp, eng.dp = e, torch.device("cpu"), {}, [], e.tp, e.dp
    eng.world, eng.halves, eng.half = e.world, e.halves, 0
    eng._l64_dirty, eng._spec_new = set(), set()
    fk = FakeL64(k=k)
    handoffs = []
    fk.handoff = lambda pools, grank0, g, sp, sl, pend: handoffs.append(("kda/dsa", grank0, g, sp, sl))
    fk.handoff_mtp = lambda pp, hb, grank0, g, sp, sl, pend: handoffs.append(("mtp", grank0, g, sp, sl))
    eng.l64, eng.l64spec = fk, LS.SpecDriver(fk)
    eng.mtp_pre = dict(pools=("lat", "ik", "ig", "pk"), hb="hb")
    eng.cfg = type("Cfg", (), {"is_dsa": staticmethod(lambda L_: False)})()
    return eng, fk, handoffs


def test_engine_spec_launch_and_collect():
    """A prefilled slot's first decode step hands off the main and the MTP-layer state, starts the slot's speculative
    state at committed length pos + 1 and returns ONE token list for the row; the next step continues it; the
    handle's shape is the plain decode step's."""
    eng, fk, handoffs = _engine()
    prompt = [5, 17, 33, 2, 9]
    ingest(fk, 2, prompt)
    eng._l64_dirty.add((3, 2))  # scheduler group 3 = DP group 1 of half 1, request slot 2
    rows = [[] for _ in range(8)]
    rows[3] = [DecodeRow(2, len(prompt) - 1, prompt[-1])]
    h = eng.decode_launch(rows)
    assert handoffs == [("kda/dsa", 32, 1, 2, 2), ("mtp", 32, 1, 2, 2)]
    assert h.shape == ("decode", 1, 2048) and h.groups == [0, 0, 0, 1, 0, 0, 0, 0]
    ids = eng.collect(h)
    toks = ids[3][0]
    assert isinstance(toks, list) and ids[:3] == [[], [], []] and toks == plain(prompt, len(toks))
    rows[3] = [DecodeRow(2, len(prompt) - 1 + len(toks), toks[-1])]
    toks2 = eng.collect(eng.decode_launch(rows))[3][0]
    assert toks + toks2 == plain(prompt, len(toks) + len(toks2)) and len(handoffs) == 2
    rows[3] = [DecodeRow(2, 100, 1)]
    with pytest.raises(RuntimeError, match="speculative state"):  # a position the slot's state never reached
        eng.decode_launch(rows)


def test_engine_scratch_slot_restarts_every_step():
    eng, fk, _ = _engine()
    fk.first[0] = 0
    rows = [[DecodeRow(0, 9000, 11)]] + [[] for _ in range(7)]
    for _ in range(2):
        n0 = len(fk.calls)
        eng.collect(eng.decode_launch(rows))
        assert fk.calls[n0:n0 + 2] == ["mtp_reset", "mtp_first"]


# ------------------------------------------------------------------------------------------- the scheduler
def _sched_c1(monkeypatch):
    monkeypatch.delenv("GLM_MTP", raising=False)
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    p = S.PROFILES["C1"]
    e = S.engine_config(prof=p)
    return ReplicaScheduler(e, S.EOS_IDS, chunk=p.chunk, max_rows=1, warmed=S.warm_shapes(e), strict=True,
                            wave_capacity=p.wave_capacity(e.pgroups, 1))


@pytest.mark.parametrize("stop", ["length", "eos"])
def test_scheduler_emits_token_lists_in_order_and_truncates(monkeypatch, stop):
    """A decode step's per-row token LIST is emitted in order; the next row feeds the last emitted token at the next
    position; max_tokens / EOS cut the list (spec_truncated_tokens), the rest is dropped; /state's counters: verify
    steps, committed = appended tokens, drafted = steps x k."""
    s = _sched_c1(monkeypatch)
    eos = S.EOS_IDS[0]
    assert s.stats.spec_accept_hist == [0, 0, 0, 0]
    s.apply_events([("add", 7, list(range(100, 110)), 7, stop == "length")])
    while True:
        plan = s.plan()
        if plan.kind == "decode":
            break
        s.apply_tokens(plan, [None] * len(plan.items))
    g = next(i for i, r in enumerate(plan.items) if r)
    assert plan.items[g][0].pos == 9 and plan.items[g][0].token == 109
    ids = [[] for _ in plan.items]
    ids[g] = [[11, 12, 13]]
    out = s.apply_tokens(plan, ids)
    assert [t for _, t, _ in out] == [11, 12, 13] and all(f is None for _, _, f in out)
    plan = s.plan()
    assert plan.items[g][0].pos == 12 and plan.items[g][0].token == 13
    ids[g] = [[14, eos if stop == "eos" else 15, 16, 17]]
    out = s.apply_tokens(plan, ids)
    st = s.stats
    if stop == "eos":
        assert [(t, f) for _, t, f in out] == [(14, None), (eos, "stop")]
        assert (st.spec_committed_tokens, st.spec_truncated_tokens) == (5, 2)
    else:
        assert [(t, f) for _, t, f in out] == [(14, None), (15, None), (16, None), (17, "length")]
        assert (st.spec_committed_tokens, st.spec_truncated_tokens) == (7, 0)
    assert (st.spec_verify_steps, st.spec_drafted_tokens, st.spec_accept_hist) == (2, 6, [0, 0, 1, 1])
    assert s.plan() is None


def test_scheduler_chunks_carry_the_next_prompt_token(monkeypatch):
    """The MTP prompt fill's last row: a latency profile prefills prompt[:L - 1], so each chunk's nxt is the prompt
    token after it (the last chunk's = prompt[L - 1])."""
    s = _sched_c1(monkeypatch)
    prompt = [1000 + i for i in range(5000)]
    s.apply_events([("add", 1, prompt, 4, True)])
    seen = []
    plan = s.plan()
    while plan.kind == "prefill":
        it = next(i for i in plan.items if i is not None)
        seen.append((it.start, len(it.ids), it.nxt))
        s.apply_tokens(plan, [None] * len(plan.items))
        plan = s.plan()
    assert seen == [(0, 4096, prompt[4096]), (4096, 903, prompt[4999])]


# ------------------------------------------------------------------------------------------- the service wiring
def test_c1_serves_mtp_k3(monkeypatch):
    monkeypatch.delenv("GLM_MTP", raising=False)
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    e = S.engine_config(prof=S.PROFILES["C1"])
    assert S.PROFILES["C1"].mtp_k == e.mtp_k == 3 and e.decode_layout == "l64" and not e.dp_spec


def test_warm_rows_and_pipeline(monkeypatch):
    """The warm-up's decode row sits at C - 4k - 3 (both launched iterations at bucket C, the shape the scheduler
    plans); the speculative loop runs without the pipelined decode launcher."""
    from merlin.serving.glm5_flash.service import worker as W

    monkeypatch.delenv("GLM_MTP", raising=False)
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    e = S.engine_config(prof=S.PROFILES["C1"])
    assert W.l64_spec_warm_off(e) == 14
    for C_ in e.context_buckets:
        b = W.full_width_rows(e, 1, C_)
        (row,) = b[0]
        assert row.pos == C_ - 15 and e.decode_shape(1, row.pos) == (1, C_)
        p = row.pos + 1
        assert max(p + 2 * 3 - 1, p + 3 * 3) <= C_ - 1  # the fresh and the ahead iteration's bounds
    monkeypatch.setenv("GLM_MTP", "0")  # (C1 without MTP)
    e0 = S.engine_config(prof=S.PROFILES["C1"])
    assert W.l64_spec_warm_off(e0) == 0 and W.full_width_rows(e0, 1, 4096)[0][0].pos == 4095
    monkeypatch.setattr(S, "DECODE_PIPELINE", True)
    assert W.pipeline_launcher(type("Eng", (), {"l64spec": object()})()) is None


def test_config_reports_the_latency_mtp(monkeypatch):
    pytest.importorskip("aiohttp")
    from types import SimpleNamespace

    from merlin.serving.glm5_flash.service import frontend

    monkeypatch.delenv("GLM_MTP", raising=False)
    monkeypatch.delenv(S.STUB_FLAG, raising=False)
    monkeypatch.setattr(S, "MTP_K", 3)
    svc = object.__new__(frontend.Service)
    svc.prof = S.PROFILES["C1"]
    svc.world, _ = S.topology(svc.prof)
    svc.ecfg = S.engine_config(prof=svc.prof)
    svc.replicas = [SimpleNamespace(index=0, info={"row_cap": 1})]
    svc.prefix = None
    cfg = svc.config()
    assert cfg["mtp_draft_tokens"] == 3 and cfg["mtp_verify_rows"] == 4 and "latency layout" in cfg["mtp"]
    assert "spec_rows" not in cfg and cfg["decode_rows"] == 1 and cfg["decode_layout"].startswith("l64: ")
