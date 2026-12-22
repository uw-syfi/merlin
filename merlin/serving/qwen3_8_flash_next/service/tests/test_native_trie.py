"""Plan 114 stage 1: the native decode retention trie (FLASHNEXT_NATIVE_TRIE=dec, service/native_trie.py and
service/native/trie.cpp) against pd_decode_sched.RetentionTrie.

1. Seeded random op sequences (native_trie.differential, the start-up self-test's driver) over many seeds, shard
   counts and with / without FLASHNEXT_PD_KV_DIAG: after every operation the results (paths, affordable prefixes,
   victims, insert counts), every allocator call's blocks in order, counters, pinned counts, versions and the
   allocators' state are the Python trie's, and so are the full structural dumps (every node's key, block, pins,
   hints, last, gen and child count in insertion order, the heap's entries, leaves, the allocators' free lists). The
   runs must reach every mechanism (heap compaction, the duplicate-block fallback, unhints of evicted nodes, batched
   evictions).
2. The differential catches seeded bugs: mutants of trie.cpp (victim tie-break, entry validity, the pin budget's
   bound, the parent push on evict, the dump's sibling order) each fail it and the self-test.
3. The decode scheduler on the j243 decode-trace replay (test_pd_lookahead's driver): every engine input, import
   call, allocation, frontend event and counter is the same with the native tries as with the Python ones.
4. The facade the tests and tools read (root / children / leaves / node attributes, path slicing and equality).
5. Start-up: a host that cannot build or load the library (no compiler, a compiler that fails, a source that does not
   compile, a build directory that cannot be created or written, a library that does not load) falls back with one
   log line to the Python tries, which give the native tries' results on the j243 replay; the job driver's gate
   reports the fallback. An unknown flag value, an ABI mismatch and a self-test mismatch raise; flag off builds the
   Python trie.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import native_trie as nt
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import RetentionTrie
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import BLOCK

from .test_pd_lookahead import build_requests, load_trace, run_replay


@pytest.fixture(scope="module")
def lib():
    return nt.load(fallback=False)


@pytest.fixture(scope="module")
def mutant_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("mutants")


def _agg(runs):
    out = {}
    for r in runs:
        for k, v in r.items():
            out[k] = out.get(k, 0) + v
    return out


# ---------------------------------------------------------------------------------------------- 1. differential
@pytest.mark.parametrize("diag", ["0", "1"])
def test_differential_seeds(lib, diag, monkeypatch):
    monkeypatch.setenv("FLASHNEXT_PD_KV_DIAG", diag)
    seen = _agg(nt.differential(seed, 1200, lib=lib) for seed in range(16))
    # every mechanism ran, many times
    assert seen["evictions"] > 5000 and seen["batch_evictions"] > 500 and seen["admissions"] > 2000, seen
    assert seen["inserts"] > 2000 and seen["new_nodes"] > 8000 and seen["pins"] > 2500, seen
    assert seen["hints"] > 1000 and seen["unhints_dead"] > 0 and seen["victims_none"] > 0, seen
    assert seen["compactions"] > 20 and seen["churn"] > 100 and seen["fallback"] >= 10, seen
    assert seen["dumps"] > 16 * 1000 and seen["reclaimable"] > 3000, seen  # a full dump after every operation


@pytest.mark.parametrize("shards,blocks", [(1, 300), (4, 90)])
def test_differential_shards(lib, shards, blocks):
    seen = _agg(nt.differential(seed, 1000, lib=lib, shards=shards, blocks_per_shard=blocks, words=5)
                for seed in range(100, 108))
    assert seen["evictions"] > 1000 and seen["admissions"] > 800 and seen["compactions"] > 0, seen


def test_differential_wide_alphabet(lib):
    """Many distinct keys per parent (wide sibling lists, index growth and backward-shift deletes)."""
    seen = _agg(nt.differential(seed, 1500, lib=lib, words=40, blocks_per_shard=400) for seed in range(200, 204))
    assert seen["new_nodes"] > 3000 and seen["evictions"] > 1000, seen


def test_self_test_report(lib):
    """The start-up self-test's seeds reach every mechanism, each of them. Its cost is bounded by its size, not timed:
    3,000 operations, each followed by a full structural dump (about 1.5 s; 7.2 s once on a loaded, shared test host,
    so a bound in seconds tests the host, not the code)."""
    rep = nt.self_test(lib)
    assert rep["ok"] and rep["ops"] == nt.SELFTEST_OPS * len(nt.SELFTEST_SEEDS) <= 3000, rep
    for seed in nt.SELFTEST_SEEDS:
        seen = nt.differential(seed, nt.SELFTEST_OPS, lib=lib)
        for k in ("evictions", "batch_evictions", "compactions", "fallback", "unhints_dead", "victims_none", "hints",
                  "admissions", "churn", "inserts", "pins", "reclaimable", "dumps"):
            assert seen[k] > 0, (seed, k, seen)


# ---------------------------------------------------------------------------------------------- 2. mutants
MUTANTS = {
    "tie_break": ("    if (a.depth != b.depth) return a.depth < b.depth;\n    if (a.block != b.block) return a.block < b.block;",
                  "    if (a.block != b.block) return a.block < b.block;\n    if (a.depth != b.depth) return a.depth < b.depth;"),
    "validity": ("return n.gen == e.gen && n.pins == 0", "return n.pins == 0"),
    "budget_bound": ("if (t->pinned_cnt[sh] + extra[sh] >= budget[sh]) return j;",
                     "if (t->pinned_cnt[sh] + extra[sh] > budget[sh]) return j;"),
    "parent_push": ("        t->n_leaves++;\n        push_leaf(t, p);", "        t->n_leaves++;"),
    "dump_order": ("for (uint32_t c = t->nodes[0].head; c != NIL; c = t->nodes[c].next) st.push_back(c);  // oldest on top",
                   "for (uint32_t c = t->nodes[0].head; c != NIL; c = t->nodes[c].next) st.insert(st.begin(), c);"),
}


def _mutant(name, mutant_dir):
    src = nt.SRC.read_text()
    old, new = MUTANTS[name]
    assert src.count(old) == 1, name
    p = mutant_dir / f"{name}.cpp"
    p.write_text(src.replace(old, new))
    rec = nt.build(src=p, out_dir=mutant_dir)
    return nt._bind(rec["path"])


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutants_fail_the_differential(name, mutant_dir):
    mlib = _mutant(name, mutant_dir)
    with pytest.raises(nt.Mismatch):
        for seed in range(12):
            nt.differential(seed, 1500, lib=mlib)
    with pytest.raises(nt.NativeTrieError, match="self-test"):
        nt.self_test(mlib, seeds=tuple(range(12)))


# ---------------------------------------------------------------------------------------------- 3. scheduler
@pytest.fixture(scope="module")
def replay_requests():
    return build_requests(load_trace())


@pytest.mark.parametrize("lookahead", [False, True])
def test_j243_replay_native_is_python(replay_requests, lookahead, monkeypatch, lib):
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    monkeypatch.setenv("FLASHNEXT_MTP_AL_TABLE", json.dumps({"2": 2.06}))
    monkeypatch.setenv(nt.NATIVE_ENV, "0")
    py = run_replay(replay_requests, lookahead, "synthetic")
    monkeypatch.setenv(nt.NATIVE_ENV, "dec")
    na = run_replay(replay_requests, lookahead, "synthetic")
    for k in ("steps", "calls", "events"):
        assert py[k] == na[k], (k, next((i for i, (a, b) in enumerate(zip(py[k], na[k])) if a != b), None))
    for k in ("tokens", "reasons", "counters", "spec", "spec_g", "syn", "n_steps"):
        assert py[k] == na[k], k
    c = py["counters"]
    assert c["cd_hits"] > 1000 and c["admit_waits"] > 1000 and c["cancelled"] > 200, c


def test_scheduler_uses_native_tries(monkeypatch, lib):
    from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler

    from .pd_fake_engine import fake_pool_profiles, make_engine

    monkeypatch.setenv(nt.NATIVE_ENV, "dec")
    _, dec = fake_pool_profiles(tp=1, dp=2, kv_shards=1, decode_seqs=4, decode_blocks=301, ctx=(1024, 2048))
    eng, ecfg = make_engine(dec, "decode", 0, 2, collective=lambda x: x)
    sched = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, accept_mode="real", clock=lambda: 0.0)
    assert sched.native and all(isinstance(t, nt.NativeRetentionTrie) for t in sched.tries)
    st = sched.stats()["retention"]
    assert st["backend"] == "native" and st["native_bytes"] > 0
    monkeypatch.setenv(nt.NATIVE_ENV, "0")
    eng, ecfg = make_engine(dec, "decode", 0, 2, collective=lambda x: x)
    sched = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, accept_mode="real", clock=lambda: 0.0)
    assert not sched.native and all(type(t) is RetentionTrie for t in sched.tries)
    assert "backend" not in sched.stats()["retention"]


# ---------------------------------------------------------------------------------------------- 4. facade
def test_facade(lib):
    al = nt.small_alloc(2, 64)
    tr = nt.NativeRetentionTrie(al, lib=lib)
    a = [7] * 32 + [8] * 32 + [9] * 32
    b = [7] * 32 + [5] * 32
    r = SimpleNamespace(blocks=[])
    al.ensure_blocks(r, 96)
    assert tr.insert(a, r.blocks, 96, step=3) == 3
    r2 = SimpleNamespace(blocks=r.blocks[:1])
    al.incref(r2.blocks)
    al.ensure_blocks(r2, 64)
    assert tr.insert(nt.u32(b), r2.blocks, 64, step=4) == 1
    root = tr.root
    assert root.parent is None and root.key is None and list(root.children) == [tuple(a[:32])]
    top = root.children[tuple(a[:32])]
    assert [k[0] for k in top.children] == [8, 5]  # insertion order
    assert top.last == 4 and top.depth == 32 and top.block == r.blocks[0]
    p = tr.match(a + [1])
    assert len(p) == 3 and [n.depth for n in p] == [32, 64, 96] and p[0] is top and p[-1].parent is p[1]
    assert p[:2] == [p[0], p[1]] and p[:0] == [] and p[1:2] == p[1:2] and p != p[:2]
    assert sorted(n.depth for n in tr.leaves) == [64, 96]
    assert tr.path_blocks(p) == r.blocks[:3] and tr.path_blocks([]) == []
    tr.pin(p[:2], step=5)
    assert tr.pinned == [1, 1] and p[0].pins == 1 and p[0].last == 5
    v = tr.victim()  # the least recently used unpinned leaf: a's third node (step 3)
    assert v.depth == 96 and v.key == tuple(a[64:96]) and v is tr.victim() and v is p[2]
    tr.evict(v)
    assert v.parent is None and v.gen == -1 and v.children == {} and v.pins == 0 and not v.alive
    v = tr.victim()  # a's second node is pinned: b's second node
    assert v.depth == 64 and v.key == tuple(b[32:64])
    tr.evict(v)
    assert [k[0] for k in top.children] == [8]
    with pytest.raises(AssertionError):
        tr.evict(p[0])  # has children and pins
    tr.unpin(p[:2])
    with pytest.raises(AssertionError):
        tr.unpin(p[:1])
    while (v := tr.victim()) is not None:
        tr.evict(v)
    assert tr.n_nodes == 0 and tr.cached_tokens == 0 and root.children == {}
    with pytest.raises(nt.NativeTrieError):
        tr.pin(p, step=6)  # a stale path is refused (never aliased to a reused slot)
    al.decref(r.blocks)
    al.decref(r2.blocks)
    assert sum(al.free_counts()) == 2 * (64 - al.first_block)


def test_slot_reuse_never_aliases_a_stale_path(lib):
    al = nt.small_alloc(1, 64)
    tr = nt.NativeRetentionTrie(al, lib=lib)
    x = [1] * 32 + [2] * 32
    r = SimpleNamespace(blocks=[])
    al.ensure_blocks(r, 64)
    tr.insert(x, r.blocks, 64, step=1)
    al.decref(r.blocks)
    old = tr.match(x + [0])
    tr.hint(old)
    tr.evict_lru(2)  # hinted nodes stay evictable
    y = [3] * 32 + [4] * 32
    r = SimpleNamespace(blocks=[])
    al.ensure_blocks(r, 64)
    tr.insert(y, r.blocks, 64, step=2)  # reuses the freed slots (LIFO)
    al.decref(r.blocks)
    new = tr.match(y + [0])
    assert set(old.ids) == set(new.ids) and old.ser != new.ser  # the same slots, new serials
    tr.unhint(old)  # the evicted nodes are skipped: the new nodes are untouched
    assert [n.hints for n in new] == [0, 0]
    with pytest.raises(nt.NativeTrieError):
        tr.hint(old)


# ---------------------------------------------------------------------------------------------- 5. failures
def test_flag_parsing(monkeypatch):
    for v in ("", "0", "off", "OFF", "none"):
        assert nt.native_stages({nt.NATIVE_ENV: v}) == frozenset() and not nt.decode_native({nt.NATIVE_ENV: v})
    assert nt.decode_native({nt.NATIVE_ENV: "dec"}) and nt.decode_native({nt.NATIVE_ENV: " Dec "})
    with pytest.raises(ValueError, match="unknown"):
        nt.native_stages({nt.NATIVE_ENV: "decode"})
    with pytest.raises(ValueError, match="unknown"):  # stage 2's planned dev / host split became stage 3's tier
        nt.native_stages({nt.NATIVE_ENV: "dec,dev"})
    assert nt.native_stages({nt.NATIVE_ENV: "dec,tier"}) == frozenset({"dec", "tier"})
    assert not nt.decode_native({nt.NATIVE_ENV: "tier"})
    monkeypatch.setenv(nt.NATIVE_ENV, "bogus")
    with pytest.raises(ValueError):
        RetentionTrie(nt.small_alloc())
    monkeypatch.setenv(nt.NATIVE_ENV, "0")
    assert type(RetentionTrie(nt.small_alloc())) is RetentionTrie
    assert type(RetentionTrie(nt.small_alloc(), backend="py")) is RetentionTrie
    with pytest.raises(ValueError):
        RetentionTrie(nt.small_alloc(), backend="rust")


def test_flag_on_builds_the_native_trie(monkeypatch, lib):
    monkeypatch.setenv(nt.NATIVE_ENV, "dec")
    tr = RetentionTrie(nt.small_alloc())
    assert isinstance(tr, nt.NativeRetentionTrie) and tr.backend == "native"
    assert type(RetentionTrie(nt.small_alloc(), backend="py")) is RetentionTrie


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """A process state with no loaded library, no fallback and an empty build directory."""
    monkeypatch.setattr(nt, "_LIB", None)
    monkeypatch.setattr(nt, "_INFO", None)
    monkeypatch.setattr(nt, "_FALLBACK", None)
    monkeypatch.setenv(nt.NATIVE_DIR_ENV, str(tmp_path / "build"))
    monkeypatch.setenv(nt.NATIVE_ENV, "dec")
    return tmp_path


# the ways a host cannot build or load a native library: kind -> a phrase of its NativeBuildError
FAULTS = {"no_compiler": "no C++ compiler", "missing_cxx": "--version failed", "compile_fails": "exited 1",
          "dir_not_creatable": "cannot create the build directory",
          "dir_not_writable": "cannot write in the build directory", "dlopen_fails": "cannot load"}


def native_fault(kind: str, d: Path, monkeypatch, build) -> str:
    """Make this process's host (and the processes it spawns from here on) one that cannot build or load a native
    library, as `kind` says; `build()` builds that library into the build directory (FLASHNEXT_NATIVE_DIR, under d).
    Returns a phrase of the error."""
    if kind == "no_compiler":
        monkeypatch.setenv("CXX", "")
        monkeypatch.setenv("PATH", str(d))  # no g++
    elif kind == "missing_cxx":
        monkeypatch.setenv("CXX", str(d / "no-such-g++"))
    elif kind == "compile_fails":  # a compiler that answers --version and fails every compile
        cxx = d / "failing-g++"
        cxx.write_text('#!/bin/sh\nfor a; do [ "$a" = --version ] && { echo "failing-g++ 1.0"; exit 0; }; done\n'
                       'echo "failing-g++: injected failure" >&2\nexit 1\n')
        cxx.chmod(0o755)
        monkeypatch.setenv("CXX", str(cxx))
    elif kind == "dir_not_creatable":  # the build directory would sit under a regular file
        (d / "a-file").write_text("")
        monkeypatch.setenv(nt.NATIVE_DIR_ENV, str(d / "a-file" / "build"))
    elif kind == "dir_not_writable":
        if os.geteuid() == 0:
            pytest.skip("root can write into a read-only directory")
        ro = d / "read-only"
        ro.mkdir()
        ro.chmod(0o555)
        monkeypatch.setenv(nt.NATIVE_DIR_ENV, str(ro))
    else:
        assert kind == "dlopen_fails", kind  # a corrupt library in the build cache
        Path(build()["path"]).write_bytes(b"not an ELF file " * 256)
    return FAULTS[kind]


@pytest.mark.parametrize("kind", sorted(FAULTS))
def test_a_host_that_cannot_build_falls_back_to_the_python_trie(fresh, monkeypatch, kind):
    """pd_rank's start-up load() on a host that cannot build or load the library: one log line, and the Python tries
    for the rest of the process although the flag names "dec" (fallback() says why). A strict load and an explicit
    native trie still raise."""
    why = native_fault(kind, fresh, monkeypatch, nt.build)
    logs = []
    assert nt.load(log=logs.append) is None
    assert len(logs) == 1 and logs[0].startswith("native trie: FALLBACK to the Python tries") and why in logs[0], logs
    assert "\n" not in logs[0]
    fb = nt.fallback()
    assert fb["backend"] == "py" and why in fb["reason"] and nt.info() is None and nt._LIB is None, fb
    assert nt.load(log=logs.append) is None and len(logs) == 1  # decided once per process
    assert not nt.decode_native() and type(RetentionTrie(nt.small_alloc())) is RetentionTrie
    with pytest.raises(nt.NativeBuildError, match=re.escape(why)):
        nt.load(fallback=False)
    with pytest.raises(nt.NativeBuildError):
        RetentionTrie(nt.small_alloc(), backend="native")


def test_a_source_that_does_not_compile_falls_back(fresh, monkeypatch):
    bad = fresh / "trie.cpp"
    bad.write_text(nt.SRC.read_text() + "\nthis is not C++;\n")
    monkeypatch.setattr(nt, "SRC", bad)
    assert nt.load(log=lambda msg: None) is None and "exited" in nt.fallback()["reason"]
    assert type(RetentionTrie(nt.small_alloc())) is RetentionTrie
    assert nt._LIB is None and not list((fresh / "build").glob("*.so"))


def test_a_fallen_back_rank_replays_with_the_native_tries_results(replay_requests, monkeypatch, lib, tmp_path):
    """j243's decode trace with the flag on: natively, then in a process whose start-up load() fell back (no
    compiler): Python tries, and every engine input, import call, frontend event, token and counter is the same."""
    from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler

    native = []
    real = PDDecodeScheduler.__init__

    def init(self, *a, **kw):
        real(self, *a, **kw)
        native.append(self.native)

    monkeypatch.setattr(PDDecodeScheduler, "__init__", init)
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    monkeypatch.setenv("FLASHNEXT_MTP_AL_TABLE", json.dumps({"2": 2.06}))
    monkeypatch.setenv(nt.NATIVE_ENV, "dec")
    na = run_replay(replay_requests, False, "synthetic")
    assert native and all(native)
    native.clear()
    for k in ("_LIB", "_INFO", "_FALLBACK"):
        monkeypatch.setattr(nt, k, None)
    monkeypatch.setenv(nt.NATIVE_DIR_ENV, str(tmp_path / "build"))
    monkeypatch.setenv("CXX", str(tmp_path / "no-such-g++"))
    assert nt.load(log=lambda msg: None) is None  # pd_rank's start-up on this host
    fb = run_replay(replay_requests, False, "synthetic")
    assert native and not any(native)
    for k in ("steps", "calls", "events"):
        assert na[k] == fb[k], (k, next((i for i, (a, b) in enumerate(zip(na[k], fb[k])) if a != b), None))
    for k in ("tokens", "reasons", "counters", "spec", "spec_g", "syn", "n_steps"):
        assert na[k] == fb[k], k


def test_the_gate_reports_a_fallback(fresh, monkeypatch, capsys):
    """python -m ...native_trie on a host without a compiler: NATIVE_TRIE_FALLBACK with each stage's reason and exit
    0 (pd16_job records it); the ranks would serve the Python tries and tiers."""
    from merlin.serving.qwen3_8_flash_next.service import native_tier

    for k in ("_LIB", "_INFO", "_HASH_LIB", "_FALLBACK"):
        monkeypatch.setattr(native_tier, k, None)
    monkeypatch.setenv(nt.NATIVE_ENV, "dec,tier")
    monkeypatch.setenv("CXX", str(fresh / "no-such-g++"))
    assert nt.gate_main() == 0
    out = capsys.readouterr().out
    rep = json.loads(next(x for x in out.splitlines() if x.startswith("NATIVE_TRIE_FALLBACK ")).split(" ", 1)[1])
    assert rep["stages"] == ["dec", "tier"] and "path" not in rep and "tier" not in rep, rep
    assert all("--version failed" in rep["fallback"][s]["reason"] for s in ("dec", "tier")), rep
    assert "NATIVE_TRIE_OK" not in out and out.count(": FALLBACK to the Python") == 2, out


def test_abi_mismatch_fails_loudly(fresh, monkeypatch):
    src = fresh / "trie.cpp"
    v = nt.ABI_VERSION
    src.write_text(nt.SRC.read_text().replace(f"int64_t rt_abi_version() {{ return {v}; }}",
                                              f"int64_t rt_abi_version() {{ return {v + 1}; }}"))
    monkeypatch.setattr(nt, "SRC", src)
    with pytest.raises(nt.NativeTrieError, match="ABI") as e:
        nt.load()
    assert not isinstance(e.value, nt.NativeBuildError) and nt.fallback() is None  # a bug: never a fallback


def test_self_test_mismatch_fails_loudly(fresh, monkeypatch):
    src = fresh / "trie.cpp"
    old, new = MUTANTS["tie_break"]
    src.write_text(nt.SRC.read_text().replace(old, new))
    monkeypatch.setattr(nt, "SRC", src)
    monkeypatch.setattr(nt, "SELFTEST_SEEDS", tuple(range(12)))
    with pytest.raises(nt.NativeTrieError, match="self-test mismatch"):
        nt.load()
    assert nt._LIB is None and nt.fallback() is None
    with pytest.raises(nt.NativeTrieError, match="self-test mismatch"):
        RetentionTrie(nt.small_alloc())
    assert nt.gate_main() == 1  # the job driver's gate fails the job


def test_job_driver_gate(tmp_path):
    """pd16_job's pre-launch gate: flag off, nothing; on, the build and self-test in a subprocess with the service's
    environment (its report goes to the summary). A host that cannot build the library is recorded, not failed (the
    report's fallback: the ranks will serve the Python tries); an ABI or self-test mismatch fails the job
    (gate_main's exit 1, test_self_test_mismatch_fails_loudly)."""
    from merlin.serving.qwen3_8_flash_next.service import pd16_job as J

    env = dict(os.environ, **{nt.NATIVE_DIR_ENV: str(tmp_path / "build")})
    assert J.native_trie_gate(dict(env, **{nt.NATIVE_ENV: "0"})) is None
    rep = J.native_trie_gate(dict(env, **{nt.NATIVE_ENV: "dec"}))
    i = rep["info"]
    assert rep["value"] == "dec" and i["built"] and i["self_test"]["ok"] and i["path"].startswith(str(tmp_path)), rep
    assert i["self_test"]["ops"] == nt.SELFTEST_OPS * len(nt.SELFTEST_SEEDS), rep
    rep = J.native_trie_gate(dict(env, **{nt.NATIVE_ENV: "dec", "CXX": str(tmp_path / "no-such-g++")}))
    f = rep["fallback"]["dec"]
    assert list(rep["fallback"]) == ["dec"] and f["backend"] == "py" and "no-such-g++" in f["reason"], rep


def test_build_is_cached_and_shared(fresh):
    a = nt.build()
    b = nt.build()
    assert a["path"] == b["path"] and a["built"] and not b["built"]
    assert os.path.basename(a["path"]).startswith("trie-") and a["flags"] == "-O3 -shared -fPIC -std=c++17"
    assert shutil.which(a["compiler"]) or os.path.isfile(a["compiler"])


def test_u32():
    assert list(nt.u32([0, 5, 2 ** 32 - 1])) == [0, 5, 2 ** 32 - 1]
    a = nt.u32([1, 2])
    assert nt.u32(a) is a
    with pytest.raises(OverflowError):
        nt.u32([-1])
    rng = random.Random(1)
    toks = [rng.randrange(150000) for _ in range(5 * BLOCK + 3)]
    al = nt.small_alloc()
    tr = nt.NativeRetentionTrie(al)
    r = SimpleNamespace(blocks=[])
    al.ensure_blocks(r, len(toks))
    assert tr.insert(toks, r.blocks, 5 * BLOCK, step=1) == 5
    assert len(tr.match(toks)) == 5 and len(tr.match(nt.u32(toks))) == 5 and len(tr.match(toks[:5 * BLOCK])) == 4
