"""Plan 114 stage 3: the native prefill tier (FLASHNEXT_NATIVE_TRIE=...,tier, service/native_tier.py and
service/native/tier.cpp) against prefix_cache.PrefixCache + HostTier.

1. Seeded random op sequences (native_tier.differential, the start-up self-test's driver) over many seeds, KV shard
   counts, host caps and KV sizes, with the change logs, pruning and the census each on and off, and with the change
   logs trimmed: after every operation the results, every allocator, engine and slot-free call in order, every
   counter, version, change log, usage and entry field, and the full structural dumps of both tries (every node in
   dict order with its key hash, block / hb, counts, path hash, entry and twin) and the census maps are the Python
   tiers'. The start-up self-test's seeds reach every mechanism.
2. The differential and the self-test catch seeded bugs: mutants of tier.cpp (the walks' per-level choice, the level
   order, the twin dedup, eviction's pruning, the census' removals, the no-drop simulation, plan 96's alive prefix).
3. The scheduler: an AgentX replica fed the same records under KV-block, state-slot and host pressure (plan 105's
   determinism workload, its flags off and on) issues the same engine calls and events, admits every request to the
   same group at the same depth, and ends with the same counters, stats and tries with the native tier as with the
   Python tiers.
4. The facade the tests and tools read (root / children / parent / entry / host views, HPath, DevPath), NKeys (the
   prompt buffer, its keys and CPython's own path hashes), the MTP hook (nxt).
5. Dispatch and start-up: the flag and backend= pick the class, mixed backends raise TypeError; a host that cannot
   build or load the library (no compiler, a compiler that fails, a source that does not compile, a build directory
   that cannot be created or written, a library that does not load) falls back with one log line to the Python tiers,
   which give the native tiers' decisions on plan 105's workload; an ABI mismatch and a self-test mismatch raise; the
   job driver's gate builds and self-tests the stages the flag names.
"""

from __future__ import annotations

import os
import random
import re

import pytest

from merlin.serving.qwen3_8_flash_next.service import native_tier as T
from merlin.serving.qwen3_8_flash_next.service import native_trie as NT
from merlin.serving.qwen3_8_flash_next.service import prefix_cache as PC
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK

from .test_agentx_determinism import fork_workload, plan105_configs, run_flags
from .test_native_trie import FAULTS, native_fault

COVER = ("kv_evictions", "no_room", "host_restores", "exports", "exports_short", "duplicates", "skips_budget",
         "pinned_host", "nodrop_replaced", "nodrop_prune_kept", "pruned", "prune_kept", "census_samples", "refreshes",
         "skips_nodrop", "set_cap", "evictions", "reclaimable", "moves", "memo", "holds", "host_drops", "proactive",
         "spills_direct", "snapshots", "releases", "inserts", "host_spills", "dedup_blocks", "census_dup_spills")


RARE = ("no_room", "exports_short")  # reached by the self-test's seeds and test_differential_shapes' tight KV pool


def _src(d, text: str):
    """A tier.cpp variant in directory d, with the header it includes."""
    (d / "pyhash.h").write_bytes(T.DEPS[0].read_bytes())
    p = d / "tier.cpp"
    p.write_text(text)
    return p


@pytest.fixture(scope="module")
def lib():
    return T.load(fallback=False)


def _agg(runs) -> dict:
    out: dict = {}
    for r in runs:
        for k, v in r.items():
            out[k] = out.get(k, 0) + v
    return out


# ---------------------------------------------------------------------------------------------- 1. differential
@pytest.mark.parametrize("shards", [2, 3, 4])
def test_differential_seeds(lib, shards):
    seen = _agg(T.differential(seed, 1200, lib=lib, shards=shards) for seed in range(10 * shards, 10 * shards + 8))
    missing = [k for k in COVER if not seen.get(k) and k not in RARE]
    assert not missing, (missing, seen)
    assert seen["dumps"] >= 8 * 1200 and seen["lookups"] > 1000 and seen["admissions"] > 800, seen


@pytest.mark.parametrize("census,prune,log", [(False, True, True), (True, False, False), (False, False, True)])
def test_differential_switches(lib, census, prune, log):
    seen = _agg(T.differential(seed, 900, lib=lib, shards=2 + seed % 3, census=census, prune=prune, log=log)
                for seed in range(100, 106))
    assert seen["host_spills"] > 100 and seen["evictions"] > 100, seen
    assert bool(seen.get("pruned")) == prune and bool(seen.get("census_samples")) == census, seen


@pytest.mark.parametrize("cap_units,blocks", [(12, 24), (400, 24), (60, 400)])
def test_differential_shapes(lib, cap_units, blocks):
    """A host tier that holds almost nothing / everything; a KV pool under constant pressure / none."""
    seen = _agg(T.differential(seed, 900, lib=lib, shards=2, cap_units=cap_units, blocks_per_shard=blocks,
                               check_every=3) for seed in range(200, 205))
    assert seen["admissions"] > 300 and seen["host_spills"] > 0, seen
    if blocks == 24:
        assert seen["no_room"] > 0 and seen["kv_evictions"] > 100, seen


def test_differential_trimmed_logs(lib, monkeypatch):
    """The change logs trimmed every few changes (rematch's full walks below the floor, device and host)."""
    monkeypatch.setattr(PC, "HOST_LOG", 3)
    monkeypatch.setattr(PC, "DEV_LOG", 2)
    seen = _agg(T.differential(seed, 900, lib=lib, shards=2 + seed % 2, log=True) for seed in range(300, 306))
    assert seen["memo"] > 100, seen


def test_differential_relink(lib):
    """Plan 167's relink (FLASHNEXT_HOST_RELINK=1) on both tiers with a seeded verify period: requests' snapshots pass
    their own entries; the relinks, their conflicts (a path off the kept node's twin, after a verify sample or a
    host-path link), the verify samples and their twins per block are the Python tiers'."""
    seen = _agg(T.differential(seed, 900, lib=lib, shards=2 + seed % 3, relink=True, check_every=2)
                for seed in range(12))
    assert seen["relink_relinks"] > 20 and seen["relink_blocks"] > 50 and seen["relink_conflicts"] > 0, seen
    assert seen["relink_skipped"] > 0 and seen["relink_verify_samples"] > 0, seen
    plain = T.differential(400, 300, lib=lib, shards=2)
    assert not [k for k in plain if k.startswith("relink")]


def test_differential_spill_deferral(lib):
    """Plans 126 / 172: both tiers with the same seeded defer_causes (none, the proactive copies, or every spill): the
    io calls (each spill's deferral flag included) are the Python tier's, and spills do defer. j784's native tier
    spilled without the flag; the differential never drew it."""
    seen = _agg(T.differential(seed, 900, lib=lib, shards=2 + seed % 3, defer=True, check_every=2)
                for seed in range(12))
    assert seen["deferred_spills"] > 20 and seen["proactive"] > 0 and seen["kv_evictions"] > 0, seen
    plain = T.differential(400, 300, lib=lib, shards=2)
    assert "deferred_spills" not in plain


def test_self_test_report(lib):
    """The start-up self-test passes and its seeds together reach every mechanism. Its cost is bounded by its size, not
    timed: 1,400 operations, each followed by a full structural dump (about 1 s; a bound in seconds would test a
    loaded, shared test host, not the code)."""
    rep = T.self_test(lib)
    assert rep["ok"] and rep["ops"] == T.SELFTEST_OPS * len(T.SELFTEST_SEEDS) <= 1400, rep
    assert rep["dumps"] >= rep["ops"], rep  # a full dump after every operation
    missing = [k for k in COVER if not rep.get(k)]
    assert not missing, (missing, rep)


def test_self_test_with_the_relink(lib, monkeypatch):
    """FLASHNEXT_HOST_RELINK=1: the start-up self-test also runs SELFTEST_RELINK_SEEDS with the relink, and they reach
    relinks, conflicts, skipped relinks and verify samples (off: the same report as before)."""
    monkeypatch.setenv("FLASHNEXT_HOST_RELINK", "1")
    rep = T.self_test(lib)
    n = len(T.SELFTEST_SEEDS) + len(T.SELFTEST_RELINK_SEEDS)
    assert rep["ok"] and rep["relink_seeds"] == len(T.SELFTEST_RELINK_SEEDS) and rep["ops"] == T.SELFTEST_OPS * n, rep
    assert rep["s"] < 8 and rep["dumps"] >= rep["ops"], rep
    missing = [k for k in ("relinks", "blocks", "conflicts", "skipped", "verify_samples", "verify_pairs")
               if not rep.get("relink_" + k)]
    assert not missing, (missing, rep)
    monkeypatch.setenv("FLASHNEXT_HOST_RELINK", "0")
    off = T.self_test(lib)
    assert "relink_seeds" not in off and not [k for k in off if k.startswith("relink")], off


# ---------------------------------------------------------------------------------------------- 2. mutants
_WALK_TAIL = ("        if (lvl != NIL) best = lvl;\n        t->fa.swap(t->fb);\n    }\n    out[0] = best == NIL ? -1 : "
              "(int64_t)best;\n    out[1] = depth;\n    return 0;\n}\n\n// PrefixCache.find")
MUTANTS = {
    # dv_walk: the lowest seq over every level (the bug the differential found), not each level's lowest replacing
    "walk_global_min": (_WALK_TAIL, _WALK_TAIL.replace(
        "if (lvl != NIL) best = lvl;", "if (lvl != NIL && (best == NIL || t->dents[lvl].seq < t->dents[best].seq)) "
        "best = lvl;")),
    # hs_walk: ties at a level to the newest host entry
    "host_level_tie": ("if (lvl == NIL || he.seq < lseq) {", "if (lvl == NIL || he.seq > lseq) {"),
    # _level: only the first node of each key group (siblings' lineages missed)
    "level_first_only": ("for (uint32_t c = idx_find(s, p, key, kh); c != NIL; c = s[c].snext) next.push_back(c);",
                         "{ const uint32_t c = idx_find(s, p, key, kh); if (c != NIL) next.push_back(c); }"),
    # _plan: one live twin fewer deduplicated
    "plan_dedup": ("while (j0 < n && twin_live(t, t->path[(size_t)j0])) j0++;",
                   "while (j0 + 1 < n && twin_live(t, t->path[(size_t)j0])) j0++;"),
    # evict: only the entry's own node pruned, never its parents
    "evict_one_level": ("        node = parent;\n    }\n    t->dents[(size_t)eid].live = 0;",
                        "        node = 0;\n        (void)parent;\n    }\n    t->dents[(size_t)eid].live = 0;"),
    # drop: the census keeps a pruned node
    "census_removed": ("if (t->census) census_removed(t, node);", "(void)0;"),
    # _no_drop_room: a fit at the cap itself
    "nodrop_fit": ("fits = used[sh] + st + blocks <= cap;", "fits = used[sh] + st + blocks < cap;"),
    # _no_drop_room: a freed twin never re-copied
    "nodrop_twin": ("if (dn.twin == x && hs.live(x, dn.twin_ser)) j = i;", "(void)dn;"),
    # alive_prefix: a reused slot counts as the path's node
    "alive_serial": ("while (k < n && s.live(ids[k], ser[k])) k++;",
                     "while (k < n && ids[k] < s.n && s[ids[k]].alive) k++;"),
}


@pytest.fixture(scope="module")
def mutant_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("tier-mutants")


def _mutant(name, mutant_dir):
    src = T.SRC.read_text()
    old, new = MUTANTS[name]
    assert src.count(old) == 1, name
    d = mutant_dir / name
    d.mkdir()
    p = _src(d, src.replace(old, new))
    rec = NT.build(p, d, name="tier", deps=T.DEPS)
    return T._bind(rec["path"])


SEED_PAIRS = tuple((s, 2 + s % 3) for s in range(16))


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutants_fail_the_differential(name, mutant_dir):
    mlib = _mutant(name, mutant_dir)
    with pytest.raises((AssertionError, NT.NativeTrieError)):  # Mismatch, or the Python side's own assertion
        for seed, shards in SEED_PAIRS:
            T.differential(seed, 1200, lib=mlib, shards=shards)
    with pytest.raises(NT.NativeTrieError, match="self-test"):
        T.self_test(mlib, seeds=SEED_PAIRS)


# ---------------------------------------------------------------------------------------------- 3. scheduler
@pytest.mark.parametrize("seed,num_blocks,host_units,num_slots,bank", [(21, 97, 1500, 24, 32), (22, 161, 1200, 6, 4)])
def test_scheduler_native_is_python(monkeypatch, lib, seed, num_blocks, host_units, num_slots, bank):
    """An AgentX replica (4 groups; host tier with keep-root pruning, branch and near-end snapshots, a bank) on plan
    105's determinism workload: the same engine calls, events, admissions, stats and tries with the native tier as
    with the Python tiers, with plan 105's flags off and all on."""
    plan = fork_workload(seed)
    shape = (num_blocks, host_units, num_slots, bank)
    configs = dict(plan105_configs())
    for name in ("off", "all"):
        runs = {}
        for flag in ("0", "tier"):
            got, s = run_flags(monkeypatch, dict(configs[name], FLASHNEXT_NATIVE_TRIE=flag), plan, *shape)
            assert all(getattr(tr, "native", False) == (flag == "tier") for tr in s.tries)
            assert all(getattr(tr.host, "native", False) == (flag == "tier") for tr in s.tries)
            assert s.native_tier == (flag == "tier")
            runs[flag] = got
        base, nat = runs["0"], runs["tier"]
        assert len(base["adm"]) > 100 and base["stats"]["prefix_cache"]["host_hits"] > 0, name
        for key in ("calls", "events", "adm", "stats", "tries"):
            a, b = base[key], nat[key]
            if a != b:
                if isinstance(a, list) and len(a) == len(b):
                    i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                    raise AssertionError(f"{name}: {key} differ at {i}: {a[i]!r} != {b[i]!r}")
                raise AssertionError(f"{name}: {key} differ")


@pytest.mark.parametrize("seed,num_blocks,host_units,num_slots,bank", [(22, 161, 1200, 6, 4), (21, 129, 1500, 5, 0)])
def test_scheduler_native_is_python_with_the_relink(monkeypatch, lib, seed, num_blocks, host_units, num_slots, bank):
    """Plan 167: the same with FLASHNEXT_HOST_RELINK=1 (plan 105's flags all on; few state slots: entries evicted while
    their requests hold the blocks), the relinks too."""
    plan = fork_workload(seed)
    shape = (num_blocks, host_units, num_slots, bank)
    env = dict(dict(plan105_configs())["all"], FLASHNEXT_HOST_RELINK="1")
    runs = {}
    for flag in ("0", "tier"):
        got, s = run_flags(monkeypatch, dict(env, FLASHNEXT_NATIVE_TRIE=flag), plan, *shape)
        assert s.relink_mode == "on" and all(tr.relink is not None for tr in s.tries)
        runs[flag] = got
    base, nat = runs["0"], runs["tier"]
    rl = [g["trie"]["relink"] for g in base["stats"]["groups"]]
    assert sum(r["relinks"] for r in rl) > 0, rl
    for key in ("calls", "events", "adm", "stats", "tries"):
        a, b = base[key], nat[key]
        if a != b:
            if isinstance(a, list) and len(a) == len(b):
                i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                raise AssertionError(f"{key} differ at {i}: {a[i]!r} != {b[i]!r}")
            raise AssertionError(f"{key} differ")


# ---------------------------------------------------------------------------------------------- 4. facade
def _pair(backend, shards=2, cap=200, host_min=64):
    al = T.small_alloc(shards, 200)
    io = T.RecIO()
    freed: list = []
    h = PC.HostTier(0, io, backend=backend, shards=shards, cap_units=cap, state_units=2, host_min=host_min,
                    prune=False, keep_root=True)
    tr = PC.PrefixCache(0, al, freed.append, h, backend=backend)
    return tr, h, al, io


def _cache(tr, al, rid, p, depth, slot, step):
    r = al.new_request(rid)
    al.ensure_blocks(r, len(p))
    e = tr.insert(r.blocks, p, depth, slot, [1, 2, 3], step)
    al.release(r)
    return e


def _prompts(seed=5):
    rng = random.Random(seed)
    stem = [rng.randrange(0, 1000) for _ in range(6 * BLOCK)]
    a = stem + [rng.randrange(0, 1000) for _ in range(3 * BLOCK + 7)]
    b = stem[:4 * BLOCK] + [rng.randrange(0, 1000) for _ in range(4 * BLOCK + 3)]
    c = stem[:2 * BLOCK] + [rng.randrange(0, 1000) for _ in range(2 * BLOCK + 1)]
    return a, b, c


def _build(backend):
    tr, h, al, io = _pair(backend)
    a, b, c = _prompts()
    ents = [_cache(tr, al, 1, a, 9 * BLOCK, 0, 1), _cache(tr, al, 2, b, 8 * BLOCK, 1, 2),
            _cache(tr, al, 3, c, 4 * BLOCK, 2, 3), _cache(tr, al, 4, a, 6 * BLOCK, 3, 4)]
    for e in ents[:3]:
        h.spill(tr._path(e.node), e, cause="proactive")
    return tr, h, al, io, ents


def test_facade(lib):
    """The views behave like prefix_cache's Node / HostNode on the same tiers: the same tree (keys, blocks, hbs,
    counts, path hashes, entries, twins), parents and children as identical objects, paths."""
    P = _build("py")
    N = _build("native")
    trp, hp, trn, hn = P[0], P[1], N[0], N[1]
    assert type(trn) is T.NativePrefixCache and type(hn) is T.NativeHostTier
    assert T.dump(trp) == T.dump(trn)

    def tree(x):
        return (x.key, x.depth, x.n_below, x.n_children, x.ph, None if x.entry is None else x.entry.seq,
                [[tree(c) for c in kids] for kids in x.children.values()])

    assert tree(trp.root) == tree(trn.root) and tree(hp.root) == tree(hn.root)
    nodes = list(trn._nodes())
    assert len(nodes) == trn.n_nodes == len(list(trp._nodes())) and trn.root.parent is None and trn.root.key is None
    for x in nodes:  # the same view object wherever a node is reached from
        assert any(x is c for c in x.parent.children[x.key]) and x.depth == x.parent.depth + BLOCK
        assert x.block is not None and (x.entry is None or x.entry.node is x)
    for ep, en in zip(trp.entries, trn.entries):
        assert en.node.depth == ep.node.depth == en.depth and en.node.block == ep.node.block
        assert [x.block for x in trn._path(en.node)] == [x.block for x in trp._path(ep.node)]
        assert len(trn.entry_path(en)) == len(trp._path(ep.node)) == en.depth // BLOCK
        tp, tn = ep.node.twin(), en.node.twin()
        assert (tp is None) == (tn is None) and (tp is None or (tp.hb == tn.hb and tn.entry.seq == tp.entry.seq))
    for hep, hen in zip(hp.entries, hn.entries):
        assert type(hen.path) is T.HPath and len(hen.path) == len(hep.path) == hen.depth // BLOCK
        assert hen.hbs == hep.hbs == [x.hb for x in hen.path] and hen.path[-1].entry is hen
        assert [x.hb for x in hen.path[1:3]] == hen.hbs[1:3] and hen.node.ph == hep.node.ph
        assert hn.alive_prefix(hen.path) == hp.alive_prefix(hep.path) == len(hen.path)
    # a dropped host entry keeps its path's hbs readable; its nodes are dead
    hep, hen = hp.entries[0], hn.entries[0]
    hbs = list(hen.hbs)
    hp.drop(hep, "cap")
    hn.drop(hen, "cap")
    assert hen.hbs == hep.hbs == hbs and hn.alive_prefix(hen.path) == hp.alive_prefix(hep.path)
    assert any(x.dead for x in hen.path) and T.dump(trp) == T.dump(trn)
    assert N[3].calls == P[3].calls


def test_mtp_hook(lib):
    """nxt (HostEntry.nxt, from the spilled entry's `nxt`): a host entry is taken only when the prompt's next token is
    nxt; both tiers, every walk."""
    for backend in ("py", "native"):
        tr, h, al, io = _pair(backend)
        a, b, c = _prompts(9)
        e1, e2 = _cache(tr, al, 1, a, 6 * BLOCK, 0, 1), _cache(tr, al, 2, a, 3 * BLOCK, 1, 2)

        class Proxy:  # the entry with the MTP hook (Entry has no nxt field)
            def __init__(self, e, nxt):
                self.__dict__.update(_e=e, nxt=nxt)

            def __getattr__(self, k):
                return getattr(self._e, k)

        h.spill(tr._path(e1.node), Proxy(e1, a[6 * BLOCK]), cause="proactive")
        h.spill(tr._path(e2.node), Proxy(e2, a[3 * BLOCK] + 1), cause="proactive")
        assert sorted((he.depth, he.nxt) for he in h.entries) == [(3 * BLOCK, a[3 * BLOCK] + 1),
                                                                  (6 * BLOCK, a[6 * BLOCK])]
        keys = PC.block_keys(a)
        for p, want in ((a, 6 * BLOCK), (a[:6 * BLOCK + 1], 6 * BLOCK), (a[:5 * BLOCK], None),
                        (a[:3 * BLOCK] + [a[3 * BLOCK] + 1] + a[3 * BLOCK + 1:5 * BLOCK], 3 * BLOCK)):
            got = h.match(p)
            assert (None if got is None else got.depth) == want, (backend, len(p), want)
            k = PC.block_keys(p)
            assert h.match_path_keys(p, k)[0] is got and h.path_match_keys(len(p), k) == h.path_match(p)
            if backend == "native":
                assert h.match_path_keys(p, T.NKeys(p))[0] is got
        assert h.match(a[:6 * BLOCK] + [a[6 * BLOCK] + 1]) is None and keys


def test_nkeys(lib):
    rng = random.Random(3)
    for n in (0, 31, 32, 33, 64, 1000, 4096 + 5):
        p = [rng.randrange(0, 2 ** 32) for _ in range(n)]
        k, ref = T.NKeys(p), PC.block_keys(p)
        assert len(k) == len(ref) == n // BLOCK and list(k) == ref and k[:] == ref
        if ref:
            assert k[0] == ref[0] and k[-1] == ref[-1] and k[1:3] == ref[1:3]
        with pytest.raises(IndexError):
            k[len(ref)]
        assert k.phashes() == PC.prefix_hashes(p) == PC.prefix_hashes_keys(ref) == PC.prefix_hashes_keys(k)
        ph = PC.prefix_hashes(p)
        PC.check_ph(p, ph, k)
        if ph:
            bad = list(ph)
            bad[-1] += 1
            with pytest.raises(ValueError):
                PC.check_ph(p, bad, k)
    with pytest.raises(OverflowError):
        T.NKeys([1, -1])
    with pytest.raises(OverflowError):
        T._u32([2 ** 32])


# ---------------------------------------------------------------------------------------------- 5. dispatch, loud
def test_dispatch(monkeypatch, lib):
    al, io = T.small_alloc(), T.RecIO()
    kw = dict(shards=2, cap_units=50, state_units=2)
    for v in ("0", "dec", ""):
        monkeypatch.setenv(NT.NATIVE_ENV, v)
        h = PC.HostTier(0, io, **kw)
        assert type(h) is PC.HostTier and type(PC.PrefixCache(0, al, None, h)) is PC.PrefixCache
        assert type(PC.PrefixCache(0, T.small_alloc(), None)) is PC.PrefixCache
        assert type(PC.HostTier(0, io, backend="native", **kw)) is T.NativeHostTier
    for v in ("tier", "dec,tier", " Tier "):
        monkeypatch.setenv(NT.NATIVE_ENV, v)
        h = PC.HostTier(0, io, **kw)
        assert type(h) is T.NativeHostTier and type(PC.PrefixCache(0, T.small_alloc(), None, h)) is T.NativePrefixCache
        assert type(PC.PrefixCache(0, T.small_alloc(), None)) is T.NativePrefixCache
        hp = PC.HostTier(0, io, backend="py", **kw)
        assert type(hp) is PC.HostTier
        assert type(PC.PrefixCache(0, T.small_alloc(), None, hp)) is PC.PrefixCache  # a Python host: Python
    with pytest.raises(TypeError):
        PC.PrefixCache(0, T.small_alloc(), None, PC.HostTier(0, io, backend="native", **kw), backend="py")
    with pytest.raises(TypeError):
        PC.PrefixCache(0, T.small_alloc(), None, PC.HostTier(0, io, backend="py", **kw), backend="native")
    with pytest.raises(ValueError):
        PC.HostTier(0, io, backend="rust", **kw)
    with pytest.raises(ValueError):
        PC.PrefixCache(0, T.small_alloc(), None, backend="rust")
    h = PC.HostTier(0, io, backend="native", **kw)
    PC.PrefixCache(0, T.small_alloc(), None, h)
    with pytest.raises(ValueError, match="one PrefixCache"):
        PC.PrefixCache(0, T.small_alloc(), None, h)
    monkeypatch.setenv(NT.NATIVE_ENV, "tier,bogus")
    with pytest.raises(ValueError, match="unknown"):
        PC.HostTier(0, io, **kw)
    assert T.tier_native({NT.NATIVE_ENV: "dec,tier"}) and not T.tier_native({NT.NATIVE_ENV: "dec"})


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """A process state with no loaded tier library, no fallback and an empty build directory."""
    monkeypatch.setattr(T, "_LIB", None)
    monkeypatch.setattr(T, "_INFO", None)
    monkeypatch.setattr(T, "_HASH_LIB", None)
    monkeypatch.setattr(T, "_FALLBACK", None)
    monkeypatch.setenv(NT.NATIVE_DIR_ENV, str(tmp_path / "build"))
    monkeypatch.setenv(NT.NATIVE_ENV, "tier")
    return tmp_path


def _host(**kw):
    return PC.HostTier(0, T.RecIO(), shards=2, cap_units=50, state_units=2, **kw)


@pytest.mark.parametrize("kind", sorted(FAULTS))
def test_a_host_that_cannot_build_falls_back_to_the_python_tiers(fresh, monkeypatch, kind):
    """pd_rank's start-up load() on a host that cannot build or load the library: one log line, and the Python tiers
    for the rest of the process although the flag names "tier" (fallback() says why). A strict load and an explicit
    native tier still raise."""
    why = native_fault(kind, fresh, monkeypatch, T.build)
    logs = []
    assert T.load(log=logs.append) is None
    assert len(logs) == 1 and logs[0].startswith("native tier: FALLBACK to the Python tiers") and why in logs[0], logs
    assert "\n" not in logs[0]
    fb = T.fallback()
    assert fb["backend"] == "py" and why in fb["reason"] and T.info() is None and T._LIB is None, fb
    assert T.load(log=logs.append) is None and len(logs) == 1  # decided once per process
    h = _host()
    assert not T.tier_native() and type(h) is PC.HostTier and type(PC.PrefixCache(0, T.small_alloc(), None, h)) is \
        PC.PrefixCache
    with pytest.raises(NT.NativeBuildError, match=re.escape(why)):
        T.load(fallback=False)
    with pytest.raises(NT.NativeBuildError):
        _host(backend="native")


def test_a_source_that_does_not_compile_falls_back(fresh, monkeypatch):
    bad = _src(fresh, T.SRC.read_text() + "\nthis is not C++;\n")
    monkeypatch.setattr(T, "SRC", bad)
    assert T.load(log=lambda msg: None) is None and "exited" in T.fallback()["reason"]
    assert type(PC.PrefixCache(0, T.small_alloc(), None)) is PC.PrefixCache
    assert T._LIB is None and not list((fresh / "build").glob("*.so"))


def test_a_fallen_back_rank_makes_the_native_tiers_decisions(monkeypatch, lib, tmp_path):
    """Plan 105's determinism workload through an AgentX replica with the flag on: natively, then in a process whose
    start-up load() fell back (no compiler): Python tiers, and the same engine calls, events, admissions, stats and
    tries."""
    plan = fork_workload(21)
    env = dict(dict(plan105_configs())["all"], FLASHNEXT_NATIVE_TRIE="tier")
    na, s = run_flags(monkeypatch, env, plan, 97, 1500, 24, 32)
    assert s.native_tier and all(getattr(tr, "native", False) for tr in s.tries)
    for k in ("_LIB", "_INFO", "_HASH_LIB", "_FALLBACK"):
        monkeypatch.setattr(T, k, None)
    monkeypatch.setenv(NT.NATIVE_DIR_ENV, str(tmp_path / "build"))
    monkeypatch.setenv("CXX", str(tmp_path / "no-such-g++"))
    assert T.load(log=lambda msg: None) is None  # pd_rank's start-up on this host
    fb, s = run_flags(monkeypatch, env, plan, 97, 1500, 24, 32)
    assert not s.native_tier and all(type(tr) is PC.PrefixCache and type(tr.host) is PC.HostTier for tr in s.tries)
    assert len(na["adm"]) > 100 and na["stats"]["prefix_cache"]["host_hits"] > 0
    for key in ("calls", "events", "adm", "stats", "tries"):
        a, b = na[key], fb[key]
        if a != b:
            if isinstance(a, list) and len(a) == len(b):
                i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                raise AssertionError(f"{key} differ at {i}: {a[i]!r} != {b[i]!r}")
            raise AssertionError(f"{key} differ")


def test_abi_mismatch_fails_loudly(fresh, monkeypatch):
    v = T.ABI_VERSION
    old = f"int64_t tier_abi_version() {{ return {v}; }}"
    assert T.SRC.read_text().count(old) == 1
    src = _src(fresh, T.SRC.read_text().replace(old, f"int64_t tier_abi_version() {{ return {v + 1}; }}"))
    monkeypatch.setattr(T, "SRC", src)
    with pytest.raises(NT.NativeTrieError, match="ABI") as e:
        _host()
    assert T._LIB is None and not isinstance(e.value, NT.NativeBuildError) and T.fallback() is None


def test_self_test_mismatch_fails_loudly(fresh, monkeypatch):
    old, new = MUTANTS["walk_global_min"]
    src = _src(fresh, T.SRC.read_text().replace(old, new))
    monkeypatch.setattr(T, "SRC", src)
    monkeypatch.setattr(T, "SELFTEST_SEEDS", SEED_PAIRS)
    with pytest.raises(NT.NativeTrieError, match="self-test mismatch"):
        T.load()
    with pytest.raises(NT.NativeTrieError, match="self-test mismatch"):
        _host()
    assert T._LIB is None and T.fallback() is None


def test_build_is_cached(fresh):
    a, b = T.build(), T.build()
    assert a["path"] == b["path"] and a["built"] and not b["built"]
    assert os.path.basename(a["path"]).startswith("tier-") and a["flags"] == "-O3 -shared -fPIC -std=c++17"
    lib = T.load()
    assert T.load() is lib and T.info()["self_test"]["ok"] and T.info()["path"] == a["path"]


def test_job_driver_gate(tmp_path):
    """pd16_job's pre-launch gate builds and self-tests the stages the flag names (stage 1's record at the top level,
    stage 3's under "tier"); a host that cannot build the library is recorded, not failed (the ranks will serve the
    Python tiers)."""
    from merlin.serving.qwen3_8_flash_next.service import pd16_job as J

    env = dict(os.environ, **{NT.NATIVE_DIR_ENV: str(tmp_path / "build")})
    rep = J.native_trie_gate(dict(env, **{NT.NATIVE_ENV: "tier"}))
    i = rep["info"]
    assert rep["value"] == "tier" and i["stages"] == ["tier"] and "path" not in i, rep
    assert i["tier"]["self_test"]["ok"] and i["tier"]["path"].startswith(str(tmp_path)), rep
    assert i["tier"]["self_test"]["ops"] == T.SELFTEST_OPS * len(T.SELFTEST_SEEDS), rep
    rep = J.native_trie_gate(dict(env, **{NT.NATIVE_ENV: "dec,tier"}))
    i = rep["info"]
    assert i["stages"] == ["dec", "tier"] and i["self_test"]["ok"] and i["tier"]["self_test"]["ok"], rep
    assert os.path.basename(i["path"]).startswith("trie-") and os.path.basename(i["tier"]["path"]).startswith("tier-")
    rep = J.native_trie_gate(dict(env, **{NT.NATIVE_ENV: "tier", "CXX": str(tmp_path / "no-such-g++")}))
    f = rep["fallback"]["tier"]
    assert list(rep["fallback"]) == ["tier"] and f["backend"] == "py" and "no-such-g++" in f["reason"], rep
