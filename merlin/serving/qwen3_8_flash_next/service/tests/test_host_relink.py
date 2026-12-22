"""Plan 167: the relink (FLASHNEXT_HOST_RELINK=1; prefix_cache module docstring "Relink").

1. Trie level, byte by byte (Python and native tiers, the relink off and on), over an io that copies bytes: a device
   block holds the KV and indexer bytes of the computation that wrote it (they depend on the request's chunk cuts, as
   BF16 kernel order would), a spill copies a block's current bytes (both planes) into its host block, a state snapshot
   records the computation that produced it and the bytes of the blocks it was computed on. After every operation every
   host entry restores exactly the bytes its state was computed on, every device entry's blocks hold its state's bytes,
   and every device node linked to a live host node holds that node's bytes. Scenarios: a device hit whose entry is
   evicted while the request holds its blocks (the request's next snapshot links the evicted entry's host copy: no
   duplicate host blocks; off: they are copied again); the request's own near-end and branch entries evicted, then a
   snapshot at the relinked boundary (its state is the host entry's); the host copy dropped before the snapshot (no
   relink; forced through the liveness filter: an AssertionError before anything changes); the blocks freed and
   reallocated to other bytes (another request never reaches the old copy; a source that is not the request's own blocks
   is an AssertionError, before anything changes); a host path with other tokens (an AssertionError); partial last
   blocks (never linked).
2. Verify samples: every Nth relink is skipped, the twins it would have linked are kept per block, the blocks' next
   spill compares its new copies with them (io.host_census_compare, negative sample ids): equal bytes; a planted bad
   twin differs.
3. The prefill scheduler and the fake engine (whose restores assert the restored KV bits are the ones the restored state
   was computed with): a multi-turn workload under KV / state pressure with the relink on relinks, copies fewer host
   blocks, and every first token is the expected one, as with it off; a verify mismatch (a planted bad twin) logs one
   loud line, turns the relink off on every rank for the rest of the run and the run stays exact; the verify merge
   kills on any rank's mismatch row and resolves samples once every rank of the group reported; a verify result goes
   on a census row once, ahead of the census' own; with the verify on, a failed gather fails the pool.
"""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from merlin.serving.qwen3_8_flash_next.service import native_tier as NTI
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PPS
from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES
from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import (fake_pool_profiles, make_engine,
                                                                              pd_expected)


def toks(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 200000) for _ in range(n)]


# ---------------------------------------------------------------------------------------------- 1. trie level
class BytesIO:
    """The engine's host-tier API over bytes: `dev` (device block -> its (KV, indexer) bytes, the test writes them),
    `host` (hb -> the bytes copied at the spill), `states` (hs -> the spilled state: the computation that produced it
    and the bytes it was computed on), census compares."""

    def __init__(self, slots: dict):
        self.slots = slots
        self.dev, self.host, self.states, self.cmps = {}, {}, {}, []

    def host_spill(self, group, pairs, state=None):
        for b, hb in pairs:
            assert hb not in self.host
            self.host[hb] = self.dev[b]
        if state is not None:
            lin, blocks = self.slots[state[0]]
            self.states[state[1]] = (lin, list(blocks))

    def host_free(self, group, hbs, hss):
        for hb in hbs:
            del self.host[hb]
        for hs in hss:
            del self.states[hs]

    def host_census_compare(self, group, sid, pairs):
        self.cmps.append((sid, [self.host[a] == self.host[b] for a, b in pairs]))


class World:
    """One group's tiers (backend "py" or "native") over BytesIO, with requests that compute, snapshot and keep their
    own entries (Seq.src), as the scheduler does."""

    def __init__(self, backend: str, relink: bool, verify_every: int = 0, blocks_per_shard: int = 200,
                 cap_units: int = 400):
        self.al = NTI.small_alloc(2, blocks_per_shard)
        self.slots: dict = {}
        self.io = BytesIO(self.slots)
        kw = dict(shards=2, cap_units=cap_units, state_units=2, host_min=64, prune=False, keep_root=False)
        if backend == "py":
            self.h = PC.HostTier(0, self.io, backend="py", **kw)
            self.tr = PC.PrefixCache(0, self.al, self.slots.pop, self.h, backend="py")
        else:
            self.h = NTI.NativeHostTier(0, self.io, **kw)
            self.tr = NTI.NativePrefixCache(0, self.al, self.slots.pop, self.h)
        self.relink = relink
        if relink:
            self.tr.relink_on(verify_every)
        self.reqs: dict = {}
        self.slot = 0
        self.step = 0

    # requests
    def new(self, rid, tokens, prefix=None, hent=None):
        al, io = self.al, self.io
        if hent is not None:  # a host restore: fresh blocks filled from the host
            r = al.new_request(rid)
            al.ensure_blocks(r, hent.depth)
            got = [io.host[hb] for hb in hent.hbs]
            lin, blocks = io.states[hent.hs]
            assert got == blocks, "a host restore's bytes are not its state's"
            for b, x in zip(r.blocks, got):
                io.dev[b] = x
            r.seq_len = hent.depth
        else:
            r = al.new_request(rid, prefix)
            lin = self.slots[prefix.slot][0] if prefix is not None else 0
            if prefix is not None:
                assert [io.dev[b] for b in prefix.blocks] == self.slots[prefix.slot][1]
        al.ensure_blocks(r, len(tokens))
        self.reqs[rid] = dict(r=r, t=tokens, lin=lin, src=[prefix] if prefix is not None else [],
                              host_path=hent.path if hent is not None else None)
        return r

    def compute(self, rid, a, b):
        """Positions [a, b) computed in one chunk: the request's lineage mixes the cut, each touched block is rewritten
        (a block's bytes depend on every chunk that wrote it)."""
        q = self.reqs[rid]
        r, dev = q["r"], self.io.dev
        assert r.seq_len == a
        self.al.assert_writable(r, a, b)
        q["lin"] = hash((q["lin"], a, b, tuple(q["t"][a:b])))
        q.setdefault("at", {})[b] = q["lin"]
        for j in range(a // BLOCK, -(-b // BLOCK)):
            gb = r.blocks[j]
            prev = dev.get(gb, (0, 0)) if BLOCK * j < a else (0, 0)
            dev[gb] = (hash((prev, q["lin"], j, "kv")), hash((prev, q["lin"], j, "indexer")))
        r.seq_len = b

    def snap(self, rid, d, near=False, branch=False, relink="src"):
        q = self.reqs[rid]
        r, t = q["r"], q["t"]
        assert d % BLOCK == 0 and d <= r.seq_len
        if self.tr.find(t, d) is not None:
            return None
        slot = self.slot
        self.slot += 1
        # the state: the computation up to d (a snapshot between chunk ends: the request's state there) and its blocks
        lin = q.get("at", {}).get(d, hash((q["lin"], "at", d)))
        self.slots[slot] = (lin, [self.io.dev[b] for b in r.blocks[:d // BLOCK]])
        self.step += 1
        src = q["src"] if relink == "src" else relink
        e = self.tr.insert(r.blocks, t, d, slot, t[d - 2:d], self.step, near=near, branch=branch,
                           host_path=q["host_path"], relink=src if self.relink else None)
        assert e is not None
        if self.relink:
            q["src"].append(e)
        self.check()
        return e

    def release(self, rid):
        self.al.release(self.reqs.pop(rid)["r"])
        self.check()

    def evict(self, e):
        self.tr.evict(e)
        self.check()

    def drop(self, he):
        self.h.drop(he, "cap")
        self.check()

    # the exactness invariants
    def check(self):
        io = self.io
        for he in self.h.entries:  # what a host restore of each entry returns: the bytes its state was computed on
            assert [io.host[hb] for hb in he.hbs] == io.states[he.hs][1], "a host entry restores other bytes"
        for e in self.tr.entries:
            assert [io.dev[b] for b in e.blocks] == self.slots[e.slot][1], "a device entry's blocks changed"
        for row in NTI.dump(self.tr)["dev"]:  # (depth, key hash, block, n_below, n_children, ph, entry, twin, live)
            if row[0] and row[7] >= 0 and row[8]:
                assert io.host[row[7]] == io.dev[row[2]], "a device node's live twin holds other bytes"

    def host_blocks(self) -> int:
        return self.h.counters["host_spilled_blocks"]


BACKENDS = ["py", "native"]


@pytest.fixture(scope="module")
def lib():
    return NTI.load()


def _hit_then_evict(w, T, drop=False):
    """r1 computes T[:2048] (cuts 1024 / 2048) and caches it (e1); r2 restores e1 from the device and computes on;
    e1 is evicted while r2 holds its blocks (its host copy h1); r2 caches 3072 (its nodes for blocks [0, 64) are new),
    then computes a partial last block; its entry's eviction spills."""
    w.new(1, T[:2048 + 5])
    w.compute(1, 0, 1024)
    w.compute(1, 1024, 2048)
    w.compute(1, 2048, 2048 + 5)
    e1 = w.snap(1, 2048)
    w.release(1)
    w.new(2, T, prefix=e1)
    w.compute(2, 2048, 3072)
    w.evict(e1)
    h1 = w.h.match(T[:2049])
    assert h1 is not None and h1.depth == 2048
    if drop:
        w.drop(h1)
    e2 = w.snap(2, 3072)
    w.compute(2, 3072, len(T))  # a partial last block: never on a node
    w.evict(e2)
    return e1, e2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("relink", [False, True])
def test_device_hit_then_eviction(lib, backend, relink):
    w = World(backend, relink)
    T = toks(3072 + 17, 1)
    _hit_then_evict(w, T)
    # on: r2's snapshot linked h1 (64 blocks), its spill copied only blocks [64, 96); off: all 96 again
    assert w.host_blocks() == (64 + 32 if relink else 64 + 96)
    h2 = w.h.match(T)
    assert h2.depth == 3072 and w.h.alive_prefix(h2.path) == 96
    if relink:
        st = w.tr.stats()["relink"]
        assert (st["eligible"], st["relinks"], st["blocks"], st["conflicts"]) == (1, 1, 64, 0), st
        assert w.h.path_hbs(h2.path, 0, 64) == w.h.match(T[:2049]).hbs  # the same host blocks as h1's
    else:
        assert w.tr.relink is None and "relink" not in w.tr.stats()
    w.new(3, T + [5, 6], hent=h2)  # the restore asserts its bytes are the ones its state was computed on
    w.check()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("relink", [False, True])
def test_own_near_and_branch_entries_then_a_snapshot_at_the_boundary(lib, backend, relink):
    w = World(backend, relink)
    T = toks(4096 + 9, 2)
    w.new(1, T)
    w.compute(1, 0, 1024)
    eb = w.snap(1, 1024, branch=True)
    w.compute(1, 1024, 2048)
    en = w.snap(1, 2048, near=True)
    w.compute(1, 2048, 3072)
    w.evict(en)  # its host copy: 64 blocks
    w.evict(eb)  # its nodes had en's twins: a state only
    assert w.host_blocks() == 64
    e2048 = w.snap(1, 2048, branch=True)  # a state snapshot at the relinked boundary
    w.evict(e2048)  # on: every node is twinned (a refresh of en's host entry); off: 64 blocks again
    assert w.host_blocks() == (64 if relink else 128)
    w.compute(1, 3072, len(T))
    e4096 = w.snap(1, 4096)
    w.evict(e4096)
    assert w.host_blocks() == (64 + 64 if relink else 128 + 128)
    for d, he in ((1024, w.h.match(T[:1025])), (2048, w.h.match(T[:2049])), (4096, w.h.match(T))):
        assert he.depth == d
        w.new(100 + d, T[:d] + [1], hent=he)  # each restore: exactly the bytes its state was computed on
    if relink:
        st = w.tr.stats()["relink"]
        assert st["relinks"] == 2 and st["blocks"] == 64 + 64 and st["conflicts"] == 0, st


@pytest.mark.parametrize("backend", BACKENDS)
def test_host_copy_dropped_before_the_snapshot(lib, backend):
    w = World(backend, True)
    T = toks(3072 + 17, 3)
    _hit_then_evict(w, T, drop=True)
    st = w.tr.stats()["relink"]
    assert st["eligible"] == 0 and st["relinks"] == 0, st  # a dropped host entry is never a source
    assert w.host_blocks() == 64 + 96


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_relink_to_a_dropped_host_copy_is_an_assertion(lib, backend, monkeypatch):
    """The liveness filter forced open (a dropped host entry passed as alive): the insert refuses its path with an
    AssertionError before it changes the trie (a relink to a host entry that is gone is impossible, not unlikely)."""
    w = World(backend, True)
    T = toks(3072, 7)
    w.new(1, T[:2048 + 1])
    w.compute(1, 0, 2048)
    e1 = w.snap(1, 2048)
    w.release(1)
    w.new(2, T, prefix=e1)
    w.compute(2, 2048, 3072)
    w.evict(e1)
    h1 = w.h.match(T[:2049])
    w.drop(h1)
    monkeypatch.setattr(w.h, "entry_alive", lambda he: True)
    before = (w.tr.n_nodes, len(w.tr.entries), w.h.n_nodes, len(w.h.entries))
    with pytest.raises(AssertionError, match="host entry is gone"):
        w.snap(2, 3072)
    assert (w.tr.n_nodes, len(w.tr.entries), w.h.n_nodes, len(w.h.entries)) == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_blocks_freed_and_reallocated_to_other_bytes(lib, backend):
    w = World(backend, True, blocks_per_shard=60)  # 58 usable blocks per shard: the freed ones come back
    T = toks(3072, 4)
    w.new(1, T[:2048 + 1])
    w.compute(1, 0, 2048)
    e1 = w.snap(1, 2048)
    w.release(1)
    w.new(2, T, prefix=e1)
    w.compute(2, 2048, 3072)
    w.evict(e1)  # h1: the host copy of r2's (and r1's) bytes
    h1 = w.h.match(T[:2049])
    old = list(e1.blocks)
    w.release(2)  # every block of e1 back to the free lists
    r3 = w.new(3, T)  # the same tokens in other chunk cuts: other bytes, partly in reallocated blocks
    w.compute(3, 0, 512)
    w.compute(3, 512, 3072)
    assert set(r3.blocks[:64]) & set(old)
    assert [w.io.dev[b] for b in r3.blocks[:64]] != [w.io.host[hb] for hb in h1.hbs]
    e3 = w.snap(3, 2048)  # its own sources only: nothing links h1
    st = w.tr.stats()["relink"]
    assert st["eligible"] == 0 and st["relinks"] == 0, st
    w.evict(e3)  # new copies of r3's own bytes (check(): every link and restore exact)
    w.release(3)
    r4 = w.new(4, T[:2048 + 1], prefix=None)
    w.compute(4, 0, 2048 + 1)
    assert r4.blocks[:64] != old
    before = (w.tr.stats()["relink"], w.tr.n_nodes, w.h.n_nodes)
    with pytest.raises(AssertionError, match="not the request's own blocks"):
        w.snap(4, 2048, relink=[e1])  # e1's blocks are not r4's: refused before anything changes
    assert (w.tr.stats()["relink"], w.tr.n_nodes, w.h.n_nodes) == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_relink_path_with_other_tokens_is_refused(lib, backend, monkeypatch):
    """A host path whose tokens differ (impossible for a request's own blocks; forced here) is an AssertionError."""
    w = World(backend, True)
    T = toks(3072, 5)
    w.new(1, T[:2048 + 1])
    w.compute(1, 0, 2048)
    e1 = w.snap(1, 2048)
    w.release(1)
    w.new(2, T, prefix=e1)
    w.compute(2, 2048, 3072)
    w.evict(e1)
    U = list(T)
    U[100] += 1  # r2's prompt differs in block 3 from the host copy's tokens
    w.reqs[2]["t"] = U
    with pytest.raises(AssertionError, match="not this lineage"):
        w.snap(2, 3072)


# ---------------------------------------------------------------------------------------------- 2. verify samples
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad", [False, True])
def test_verify_sample_compares_the_respill_with_the_twins(lib, backend, bad):
    w = World(backend, True, verify_every=1)  # every eligible relink is a sample
    T = toks(3072 + 17, 6)
    if bad:  # a planted bad twin: the host copy of block 10 "holds" other bytes when the sample compares
        orig = w.io.host_census_compare

        def cmp(group, sid, pairs):
            saved = dict(w.io.host)
            for a, b in pairs:
                w.io.host[b] = ("planted", b)
            orig(group, sid, pairs)
            w.io.host = saved

        w.io.host_census_compare = cmp
    _hit_then_evict(w, T)
    st = w.tr.stats()["relink"]
    assert (st["eligible"], st["skipped"], st["relinks"]) == (1, 1, 0), st
    assert w.host_blocks() == 64 + 96  # the sample's insert linked nothing: its spill copied every block
    assert st["verify_samples"] == 1 and st["verify_pairs"] == PC.RELINK_VERIFY_BLOCKS and st["verify_open"] == 0
    ((sid, eq),) = w.io.cmps
    assert sid == -1 and len(eq) == PC.RELINK_VERIFY_BLOCKS
    assert all(eq) != bad


# ---------------------------------------------------------------------------------------------- 3. scheduler level
def _sched(monkeypatch, relink: str | None, verify: int = 0, rank=0, world=4):
    for k in ("FLASHNEXT_HOST_PRUNE", "FLASHNEXT_HOST_PRUNE_KEEP_ROOT", "FLASHNEXT_NEAR_END",
              "FLASHNEXT_PD_ASYNC_RESTORE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(PC.HOST_CENSUS_ENV, "1")
    if relink is None:
        monkeypatch.delenv(PC.HOST_RELINK_ENV, raising=False)
    else:
        monkeypatch.setenv(PC.HOST_RELINK_ENV, relink)
    monkeypatch.setenv(PC.HOST_RELINK_VERIFY_ENV, str(verify))
    pre, _ = fake_pool_profiles(tp=2, dp=2, prefill_blocks=260, kv_shards=2, ctx=(4096, 16384))
    pre = replace(pre, host_kv_bytes=900 * UNIT_BYTES, snapshot_bank=2, host_prune=True, host_prune_keep_root=False,
                  near_end=(1024,))
    eng, ecfg = make_engine(pre, "prefill", rank, world, log=lambda *a: None)
    events, logs = [], []
    s = PPS.PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=8, max_batch_tokens=256,
                               emit=lambda k, it, t: events.append((k, it)), exporter=lambda seq, rec: 0, rank=rank,
                               log=logs.append)
    return s, eng, events, logs


def _workload(seed=7, sessions=8, turns=6):
    """Multi-turn sessions over two shared system prompts: each turn's prompt extends the previous one."""
    rng = random.Random(seed)
    sys_prompts = [toks(1024, 500), toks(1536, 501)]
    hist = [list(sys_prompts[i % 2]) + toks(rng.randrange(200, 900), 600 + i) for i in range(sessions)]
    waves = []
    rid = 0
    for t in range(turns):
        wave = []
        for i in rng.sample(range(sessions), sessions):
            hist[i] = hist[i] + toks(rng.randrange(300, 1200), 1000 * t + i)
            wave.append((rid, list(hist[i][:6000])))
            rid += 1
        waves.append(wave)
    return waves


def _run(s, events, waves, limit=20_000):
    firsts = {}
    for wave in waves:
        recs = [dict(op="new", rid=rid, request_id=f"r{rid}", prompt=p, max_new=4, ignore_eos=True, eos=[],
                     temperature=0.0, top_k=0, top_p=1.0, seed=None, affinity=f"a{rid % 8}") for rid, p in wave]
        want = {rid for rid, _ in wave}
        for _ in range(limit):
            s.step(recs)
            recs = []
            for k, items in events:
                if k == "prefilled":
                    for rid, g, c1, y1, drafts, depth in items:
                        if rid in want and rid not in firsts:
                            firsts[rid] = (c1, y1)
                            recs.append(dict(op="export", rid=rid, c0=0, offset=0, nbytes=0))
            events.clear()
            if want <= set(firsts) and not recs and not s.exports and not any(r in s.live for r in want):
                break
        else:
            raise AssertionError("the prefill pool did not drain")
    return firsts


def _relinked(s) -> dict:
    out: dict = {}
    for tr in s.tries:
        for k, v in (tr.relink or {}).items():
            out[k] = out.get(k, 0) + v
    return out


def test_relink_through_the_prefill_scheduler_is_exact_and_copies_less(monkeypatch):
    waves = _workload()
    prompts = {rid: p for wave in waves for rid, p in wave}
    runs = {}
    for name, relink in (("off", None), ("zero", "0"), ("on", "1")):
        s, eng, events, logs = _sched(monkeypatch, relink)
        firsts = _run(s, events, waves)  # the fake engine asserts every restore's bits (lineage mix-up)
        assert {rid: y1 for rid, (_, y1) in firsts.items()} == {rid: pd_expected(p, 1)[0] for rid, p in prompts.items()}
        runs[name] = (s, eng)
    off, on = runs["off"][0], runs["on"][0]
    assert off.relink_mode is None and runs["zero"][0].relink_mode is None and "relink" not in off.stats()
    assert [c for c in runs["off"][1].calls] == [c for c in runs["zero"][1].calls]  # "0" is off
    st = on.stats()["relink"]
    assert on.relink_mode == "on" and st["mode"] == "on" and st["kill"] is None
    assert st["relinks"] > 0 and st["blocks"] > 0, st
    hb = [sum(tr.host.counters["host_spilled_blocks"] for tr in s.tries) for s in (off, on)]
    assert hb[1] < hb[0], hb
    assert st["dup_blocks"] < sum(c.spills[k][2] for tr in off.tries for c in [tr.host.census] for k in c.spills)
    assert on.counters["host_hits"] > 0


def test_a_verify_mismatch_turns_the_relink_off_loudly(monkeypatch):
    monkeypatch.setattr(PPS, "RANK_GATHER_EVERY", 1)
    waves = _workload(seed=8)
    prompts = {rid: p for wave in waves for rid, p in wave}
    for bad in (False, True):
        s, eng, events, logs = _sched(monkeypatch, "1", verify=1)  # every eligible relink is a sample
        assert s.relink_verify == 1
        kill = []
        if bad:  # a planted bad twin: while a verify sample compares, its twins' host copies hold other bits
            orig = eng.host_census_compare

            def cmp(group, sid, pairs, _orig=orig, _eng=eng):
                if sid >= 0:
                    return _orig(group, sid, pairs)
                hbk = _eng.host_blocks[group]
                saved = {b: hbk[b] for _, b in pairs if b in hbk}
                for b, v in saved.items():
                    hbk[b] = (v[0], ("planted", b))
                try:
                    return _orig(group, sid, pairs)
                finally:
                    hbk.update(saved)

            eng.host_census_compare = cmp
            off = s._relink_off

            def relink_off(why, _off=off, _s=s):
                kill.append(_relinked(_s)["eligible"])
                return _off(why)

            s._relink_off = relink_off
        firsts = _run(s, events, waves)  # exact either way (the relink's inserts stay tolerant once it is off)
        assert {rid: y1 for rid, (_, y1) in firsts.items()} == {rid: pd_expected(p, 1)[0] for rid, p in prompts.items()}
        st = s.stats()["relink"]
        loud = [x for x in logs if "HOST RELINK VERIFY FAILED" in x]
        if not bad:
            assert st["mode"] == "on" and st["kill"] is None and st["verify_mismatch"] == 0, st
            assert st["verify_resolved"] > 0 and st["verify_equal"] == st["verify_blocks"] > 0, st
            assert not loud and not kill
        else:
            assert st["mode"] == "off" and st["kill"] is not None and st["kill"]["equal"] < st["kill"]["blocks"], st
            assert len(loud) == 1, logs
            assert kill and _relinked(s)["eligible"] == kill[0]  # off for the rest of the run: none considered again


def test_verify_merge_kills_on_any_mismatch_row_and_resolves_complete_samples(monkeypatch):
    s, _, _, logs = _sched(monkeypatch, "1", verify=4)
    width = len(PPS.RANK_FIELDS)

    def row(own, *res):
        r = [float(own), float(len(res))]
        for x in res:
            r.extend(float(v) for v in x)
        return r + [0.0] * (width - len(r))

    st0, st1 = s.tries[0].relink, s.tries[1].relink
    # 4 ranks: 0, 1 in group 0, 2, 3 in group 1; census results (sid >= 0) are not the verify's
    s._verify_merge([row(0, (0, -1, 4, 4, 0), (0, 3, 2, 1, 9)), row(0), row(1, (1, -1, 0, 0, 0)),
                     row(1, (1, -1, 4, 4, 0))])
    assert st0["verify_resolved"] == 0 and st1["verify_resolved"] == 1 and st1["verify_blocks"] == 4
    assert s.relink_mode == "on"
    s._verify_merge([row(0), row(0, (0, -1, 4, 4, 0), (0, -2, -3, 0, 0)), row(1), row(1)])
    assert st0["verify_resolved"] == 1 and st0["verify_equal"] == 8 and st0["verify_void"] == 0

    def loud():
        return [x for x in logs if "RELINK" in x]

    assert s.relink_mode == "on" and not loud()
    s._verify_merge([row(0, (0, -2, -3, 0, 0)), row(0), row(1, (1, -2, 4, 3, 1)), row(1)])  # one rank's mismatch
    assert s.relink_mode == "off" and s.relink_kill["group"] == 1 and s.relink_kill["sample"] == 1
    assert len(loud()) == 1 and "HOST RELINK VERIFY FAILED" in loud()[0]
    assert st0["verify_void"] == 1  # the freed block (-3) voided sample 1 of group 0
    s._verify_merge([row(0), row(0), row(1), row(1, (1, -2, 4, 3, 1))])
    assert st1["verify_mismatch"] == 1 and len(loud()) == 1  # resolved once every rank reported; one loud line


def test_census_row_sends_each_verify_result_once_ahead_of_the_census(monkeypatch):
    s, eng, _, _ = _sched(monkeypatch, "1", verify=4)
    width = len(PPS.RANK_FIELDS)
    k = (width - 2) // 5
    s._census_recent.extend([(0, i, 1, 1, 0) for i in range(9)])
    eng.census_out.extend([(0, -1, 4, 4, 0), (0, -2, 4, 4, 0), (0, 9, 1, 1, 0)])
    r = s._census_row(width)
    assert r[1] == k and r[2:7] == [0.0, -1.0, 4.0, 4.0, 0.0] and r[7:12] == [0.0, -2.0, 4.0, 4.0, 0.0]
    assert r[12:17] == [0.0, float(9 - (k - 3)), 1.0, 1.0, 0.0]  # then the newest census results
    s.gather = lambda rows: [rows]
    s.rank_rows = []
    s._gather_ranks()  # delivered: not sent again
    assert not s._verify_out and s._verify_sent == 0
    r = s._census_row(width)
    assert all(r[3 + 5 * i] >= 0 for i in range(int(r[1])))
    # with the verify off the row is the census' own (the newest results)
    s2, _, _, _ = _sched(monkeypatch, None)
    s2._census_recent.extend([(0, i, 1, 1, 0) for i in range(9)])
    assert s2._census_row(width)[2:7] == [0.0, float(9 - k), 1.0, 1.0, 0.0]


def test_a_failed_gather_fails_the_pool_only_with_the_verify_on(monkeypatch):
    def boom(rows):
        raise RuntimeError("gloo timeout")

    for verify, raises in ((4, True), (0, False)):
        s, _, _, logs = _sched(monkeypatch, "1", verify=verify)
        s.gather = boom
        s.rank_rows = []
        if raises:
            with pytest.raises(RuntimeError, match="relink's verify on"):
                s._gather_ranks()
        else:
            s._gather_ranks()
            assert any("gather failed" in x for x in logs)
