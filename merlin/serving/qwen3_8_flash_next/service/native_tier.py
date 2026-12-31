"""Plan 114 stage 3: one exact native tier for the prefill pools' prefix caches (FLASHNEXT_NATIVE_TRIE=...,tier).

Opt-in: FLASHNEXT_NATIVE_TRIE includes "tier" (default off; "dec,tier" with plan 114 stage 1's decode trie). With it,
prefix_cache.PrefixCache(...) and prefix_cache.HostTier(...) construct `NativePrefixCache` / `NativeHostTier`
instead (every prefill scheduler's tries, the tests' tries): the nodes of the device trie and of its host trie, their
child indexes, the twin links between them (Node.host: a (node id, serial) pair, never a Python object) and plan 99's
census bookkeeping (HostCensus newest / extra / dup_units / eph / dup_entries) live in service/native/tier.cpp,
compiled at start-up (g++ -O3 -shared -fPIC -std=c++17, the image's compiler; native_trie.build) and loaded with
ctypes.PyDLL: the scheduler thread keeps the GIL through a call, as it does through the Python tiers' code. Only
integers and buffers cross the boundary: a request's prompt is one uint32 buffer, built once (`NKeys`, plan 105's
block_keys under this flag), and the path hashes are CPython's own values (native/pyhash.h).

What stays in Python, verbatim from prefix_cache.py: the entries (`NEntry` / `NHostEntry`: Entry's and
HostEntry's fields, the same mutable ones, written by the same code), the entry lists, every entry-level decision
(PrefixCache.victim and lru with the eviction classes, HostTier.victim, _prune_ancestors' rule, _no_drop_room's
candidates and their order, the worst-case and fit checks, set_cap), the allocator calls (trie_hold / trie_release /
incref / decref, in the same order), the engine calls (free_slot, io.host_spill / host_free / host_census_compare), the
counters, the change logs (rematch / stale), the census's counters, samples and rows. The native tier holds every
node: matching walks (at each level the lowest seq; a deeper level's entry replaces a shallower one), insert's lineage
walk and new nodes with their host links, eviction's and drop's pruning, spill's new host nodes and twin links, _plan,
_no_drop_room's drop simulation, the ancestors a prune considers, plan 96's alive_prefix / export_hold_of,
reclaimable's pinned paths, and the census's per-node maps. A host path (`HostEntry.path`, Seq.host_path) is an
`HPath` of (node id, serial, hb) arrays; a dropped HostEntry keeps its path's arrays (its hbs stay readable, as a dead
HostNode's).

Determinism: no hash table is iterated and no address compared in a decision (tier.cpp's header); node and entry ids
come from LIFO free lists; every rank of a replica gets the same records in the same order, so the same tiers.

Start-up (`load`: prefill ranks, pd_rank.serve_pd, before the warm-up; the job driver's gate, native_trie.gate_main),
as native_trie's: a host that cannot build or load the library (native_trie.NativeBuildError: no compiler, a failed
compile, a build directory that cannot be created or written, a failed dlopen) falls back with one log line, and every
PrefixCache / HostTier of the process is the Python one, the same decisions (`fallback()` says why); an ABI mismatch or
a self-test mismatch raises native_trie.NativeTrieError (a bug: the rank does not serve). Every process that loads the
library runs the self-test first; a tier built without a library (lib=None) loads it strictly.

Start-up self-test (`self_test`): `differential` drives a Python PrefixCache + HostTier and a native pair over two
identical real allocators and recording engines through seeded random scheduler-like operations (admissions with
device / host restores and the KV and state pressure loops, snapshots with near-end, branch, duplicate and host-path
links, proactive no-drop copies, evictions with keep / protect, host drops, set_cap, held restores and plan 96's export
holds, moves, reclaimable, every lookup and its memoized re-match, census rows) and compares after every operation the
return values, the allocator, engine and slot-free call logs, every counter, version, change log, usage and entry
field, and every `check_every` operations the full structural dumps of both tries and the census maps. With
FLASHNEXT_HOST_RELINK=1 (plan 167) it also runs SELFTEST_RELINK_SEEDS with the relink on (snapshots passing their
requests' own entries, a seeded verify period): relinks, conflicts, verify samples and their twins per block.
service/tests/test_native_tier.py runs it over many seeds and shard counts, and catches seeded tier.cpp mutants.
"""

from __future__ import annotations

import collections
import ctypes
import itertools
import json
import random
import sys
import threading
import time
import weakref
from array import array
from pathlib import Path
from types import SimpleNamespace

from . import native_trie as NT
from . import prefix_cache as PC
from .native_trie import NativeBuildError, NativeTrieError
from .prefix_cache import BLOCK, CLASS_COUNTERS, HOST_MIN, HOST_PRUNE_KEEP_ROOT_MIN_DEPTH, SHARED_USES

SRC = Path(__file__).resolve().parent / "native" / "tier.cpp"
DEPS = (Path(__file__).resolve().parent / "native" / "pyhash.h",)
ABI_VERSION = 1
SELFTEST_SEEDS = ((7, 2), (17, 3))  # (seed, KV shards): together they reach every mechanism (test_native_tier)
SELFTEST_OPS = 700
SELFTEST_RELINK_SEEDS = ((3, 2), (7, 3))  # with FLASHNEXT_HOST_RELINK=1: relinks, conflicts, verify samples (~1.3 s)
SELFTEST_CHECK_EVERY = 1  # full structural dumps after every operation (~1 s for both seeds)
DEV, HOST = 0, 1

E_STALE, E_ASSERT, E_ARG, E_NOMEM, E_TWINS, E_HPATH, E_ENTRY, E_CHILDREN, E_NEXT = (-1, -2, -3, -4, -5, -6, -7, -8,
                                                                                     -9)
_ASSERTS = {E_ASSERT: "native tier: an assertion of the Python tier fails",
            E_TWINS: "host twins are not a prefix of the lineage",
            E_HPATH: "the host path is not this lineage",
            E_ENTRY: "an entry at this depth of the lineage has the same tokens (find missed it)",
            E_CHILDREN: "trie invariant: a node without entries below has no children"}
_ERRORS = {E_STALE: "a node, path or entry that is no longer in the tier", E_ARG: "bad argument",
           E_NOMEM: "out of memory"}

assert array("I").itemsize == 4 and array("q").itemsize == 8 and array("Q").itemsize == 8


def tier_native(env=None) -> bool:
    """FLASHNEXT_NATIVE_TRIE includes "tier" and this process did not fall back (load): every PrefixCache / HostTier
    is the native tier."""
    return "tier" in NT.native_stages(env) and _FALLBACK is None


def _addr(a: array) -> int:
    return a.buffer_info()[0]


# ---------------------------------------------------------------------------------------------- build and load
_P = ctypes.c_void_p
_I = ctypes.c_int64
_U = ctypes.c_uint32
_Q = ctypes.c_uint64
_SIGS = dict(
    tier_abi_version=([], _I), tier_new=([_I, _I], _P), tier_free=([_P], None), tier_enable_log=([_P], _I),
    tier_census_on=([_P], _I), tier_phashes=([_P, _I, _P], None), tier_key_hashes=([_P, _I, _P], None),
    dv_walk=([_P, _P, _I, _P], _I), dv_find=([_P, _P, _I], _I), tier_best_path=([_P, _P, _I], _I),
    dv_insert=([_P, _P, _P, _I, _I, _P, _P, _I, _P], _I), dv_evict=([_P, _I, _P, _I], _I),
    dv_nbelow=([_P, _P, _I, _P], None), dv_entry_node=([_P, _I, _P], _I), dv_untwinned_leaves=([_P, _P, _I, _P], None),
    dv_untwinned_walk=([_P, _I, _I, _P], _I), dv_pinned_blocks=([_P, _P, _I, _P, _I], _I),
    dv_unpinned_blocks=([_P, _P, _I, _P, _I], _I), tier_counts=([_P, _P], None),
    hs_walk=([_P, _P, _I, _P, _P], _I), hs_plan=([_P, _I, _P], _I),
    hs_spill=([_P, _I, _I, _I, _I, _I, _I, _P, _P, _P], _I), hs_drop=([_P, _I, _P, _P, _P, _P, _I], _I),
    hs_ancestors=([_P, _I, _P, _I], _I), hs_path=([_P, _I, _P, _P, _P, _I], _I),
    hs_alive_prefix=([_P, _P, _P, _I], _I), hs_export_hold=([_P, _U, _Q], _I),
    hs_nodrop_sim=([_P, _I, _P, _I, _P, _I, _I, _I, _I], _I), hs_entry_node=([_P, _I, _P], _I),
    cs_dup_units=([_P, _P], None), cs_dump=([_P, _I, _P, _I], _I), nd_info=([_P, _I, _U, _Q, _P], _I),
    nd_root=([_P, _I, _P], None), nd_children=([_P, _I, _U, _Q, _P, _P, _I], _I), nd_key=([_P, _I, _U, _Q, _P], _I),
    tier_dump=([_P, _I, _P, _I], _I), tier_bytes=([_P, _P], None))

_LOCK = threading.Lock()
_LIB = None
_INFO: dict | None = None
_HASH_LIB = None  # the first bound library: NKeys.phashes (pure hashing; the self-test checks it too)
_FALLBACK: dict | None = None  # load(): why this process serves the Python tiers (None: it does not)


def build(src: Path | None = None, out_dir: Path | None = None) -> dict:
    return NT.build(src if src is not None else SRC, out_dir, name="tier", deps=DEPS)


def _bind(path: str):
    global _HASH_LIB
    try:
        lib = ctypes.PyDLL(path)  # PyDLL: the caller keeps the GIL (no hand-off to another thread mid-step)
    except OSError as e:
        raise NativeBuildError(f"{NT.NATIVE_ENV}: cannot load {path}: {e}") from e
    for name, (args, res) in _SIGS.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    v = lib.tier_abi_version()
    if v != ABI_VERSION:
        raise NativeTrieError(f"{NT.NATIVE_ENV}: {path} has ABI {v}, this module needs {ABI_VERSION}")
    if _HASH_LIB is None:
        _HASH_LIB = lib
    return lib


def load(log=None, self_test_ops: int | None = None, fallback: bool = True) -> object | None:
    """The process's native tier library: built, loaded and self-tested once. When this host cannot build or load it
    (NativeBuildError), the process falls back for good: one log line (`log`, else stderr), None returned,
    tier_native() False, every PrefixCache / HostTier the Python one (the same decisions); fallback=False raises
    instead. An ABI or self-test mismatch raises NativeTrieError (a bug: the rank must not serve)."""
    global _LIB, _INFO, _FALLBACK
    with _LOCK:
        if _LIB is not None:
            return _LIB
        if _FALLBACK is not None and fallback:
            return None
        t0 = time.perf_counter()
        try:
            rec = build()
            lib = _bind(rec["path"])
        except NativeBuildError as e:
            if not fallback:
                raise
            _FALLBACK = dict(backend="py", reason=str(e), s=round(time.perf_counter() - t0, 3))
            (log or NT._stderr)(f"native tier: FALLBACK to the Python tiers (the same decisions): {NT.one_line(e)}")
            return None
        except NativeTrieError:
            raise
        except Exception as e:  # noqa: BLE001 - anything else is a bug: the rank must not serve
            raise NativeTrieError(f"{NT.NATIVE_ENV}: tier build / load failed: {type(e).__name__}: {e}") from e
        rep = self_test(lib, ops=self_test_ops)
        _INFO = dict(rec, self_test=rep)
        _LIB = lib
        if log is not None:
            log(f"native tier: {rec['path']} ({rec['version']}; {'built' if rec['built'] else 'cached'} in "
                f"{rec['s']} s); self-test passed: {rep}")
        return lib


def info() -> dict | None:
    """The loaded library's build record and self-test report (None before load() and after a fallback)."""
    return None if _INFO is None else dict(_INFO)


def fallback() -> dict | None:
    """Why this process serves the Python tiers (load() fell back: backend, reason, seconds), else None."""
    return None if _FALLBACK is None else dict(_FALLBACK)


# ---------------------------------------------------------------------------------------------- keys
class NKeys:
    """A prompt's block keys for the native tier (plan 105's block_keys under FLASHNEXT_NATIVE_TRIE=...,tier): the
    prompt as one uint32 buffer, built once per request. len() is the number of whole blocks; [j] is block j's key
    tuple (check_ph's spot checks); phashes() is prefix_hashes of the prompt (prefix_cache.prefix_hashes_keys)."""

    __slots__ = ("buf", "addr", "n")

    def __init__(self, tokens):
        self.buf = tokens if type(tokens) is array and tokens.typecode == "I" else array("I", tokens)
        self.addr = _addr(self.buf)
        self.n = len(self.buf)

    def __len__(self) -> int:
        return self.n // BLOCK

    def __getitem__(self, j):
        m = self.n // BLOCK
        if isinstance(j, slice):
            return [self[i] for i in range(*j.indices(m))]
        if j < 0:
            j += m
        if not 0 <= j < m:
            raise IndexError(j)
        return tuple(self.buf[j * BLOCK:(j + 1) * BLOCK])

    def __iter__(self):
        for j in range(self.n // BLOCK):
            yield tuple(self.buf[j * BLOCK:(j + 1) * BLOCK])

    def phashes(self) -> list:
        m = self.n // BLOCK
        if not m:
            return []
        out = array("q", bytes(8 * m))
        (_HASH_LIB or load(fallback=False)).tier_phashes(self.addr, m, _addr(out))
        return out.tolist()


def _u32(tokens) -> array:
    """tokens as a uint32 buffer (raises OverflowError for an id outside [0, 2^32): the native tier's domain)."""
    if type(tokens) is array and tokens.typecode == "I":
        return tokens
    if type(tokens) is NKeys:
        return tokens.buf
    return array("I", tokens)


def _kbuf(keys) -> array:
    """The buffer of a prompt's block keys: NKeys' own, or a list of key tuples flattened."""
    if type(keys) is NKeys:
        return keys.buf
    return array("I", itertools.chain.from_iterable(keys))


# ---------------------------------------------------------------------------------------------- views and paths
class _View:
    """One node of a native tier with prefix_cache.Node's / HostNode's attributes (key, block or hb, parent,
    children, n_children, entry, n_below, depth, ph; device: host, twin(); host: dead). Diagnostics and tests only: the
    serving path never builds one. Views are cached per node (weakly), so a node seen twice is the same object."""

    __slots__ = ("_c", "side", "id", "serial", "_depth", "_val", "__weakref__")

    def __init__(self, core, side: int, nid: int, serial: int, depth=None, val=None):
        self._c, self.side, self.id, self.serial, self._depth, self._val = core, side, nid, serial, depth, val

    def _info(self):
        c = self._c
        if c.lib.nd_info(c.h, self.side, self.id, self.serial, c.oa) != 1:
            return None
        o = c.o
        self._depth, self._val = o[5], o[6]
        return o

    @property
    def dead(self) -> bool:
        return self._info() is None

    @property
    def depth(self) -> int:
        self._info()
        return self._depth

    @property
    def block(self):
        if self.side != DEV:
            raise AttributeError("block")
        if self.id == 0:
            return None
        self._info()
        return self._val

    @property
    def hb(self):
        if self.side != HOST:
            raise AttributeError("hb")
        if self.id == 0:
            return None
        self._info()
        return self._val

    @property
    def key(self):
        if self.id == 0:
            return None
        c = self._c
        out = array("I", bytes(4 * BLOCK))
        if c.lib.nd_key(c.h, self.side, self.id, self.serial, _addr(out)) < 0:
            return None
        return tuple(out)

    @property
    def parent(self):
        o = self._info()
        if o is None or o[0] < 0:
            return None
        return self._c.view(self.side, o[0], o[1])

    @property
    def n_children(self) -> int:
        o = self._info()
        return 0 if o is None else o[4]

    @property
    def n_below(self) -> int:
        o = self._info()
        return 0 if o is None else o[3]

    @property
    def ph(self) -> int:
        o = self._info()
        return 0 if o is None else o[7]

    @property
    def entry(self):
        o = self._info()
        if o is None or o[2] < 0:
            return None
        ents = self._c.dev_ents if self.side == DEV else self._c.host_ents
        return ents[o[2]]

    @property
    def children(self) -> dict:
        out: dict = {}
        for v in self._c.children(self.side, self.id, self.serial):
            out.setdefault(v.key, []).append(v)
        return out

    @property
    def host(self):
        if self.side != DEV:
            raise AttributeError("host")
        o = self._info()
        if o is None or o[8] < 0:
            return None
        return self._c.view(HOST, o[8], o[9])

    def twin(self):
        if self.side != DEV:
            raise AttributeError("twin")
        h = self.host
        return h if h is not None and not h.dead else None

    def __repr__(self) -> str:
        return f"{'Node' if self.side == DEV else 'HostNode'}View(id={self.id}, serial={self.serial})"


class HPath:
    """HostEntry.path of a native host tier (Seq.host_path): its nodes from below the root as arrays of ids, serials
    and hbs. len / bool / [i] (a node view) / slices (an HPath) / iteration (views)."""

    __slots__ = ("_c", "ids", "ser", "hbs")

    def __init__(self, core, ids: array, ser: array, hbs: array):
        self._c, self.ids, self.ser, self.hbs = core, ids, ser, hbs

    def __len__(self) -> int:
        return len(self.ids)

    def __bool__(self) -> bool:
        return len(self.ids) > 0

    def __getitem__(self, i):
        if isinstance(i, slice):
            return HPath(self._c, self.ids[i], self.ser[i], self.hbs[i])
        if i < 0:
            i += len(self.ids)
        return self._c.view(HOST, self.ids[i], self.ser[i], depth=(i + 1) * BLOCK, val=self.hbs[i])

    def __iter__(self):
        for i in range(len(self.ids)):
            yield self[i]

    def __repr__(self) -> str:
        return f"HPath(len={len(self)}, depth={len(self) * BLOCK})"


class DevPath:
    """PrefixCache._path(entry.node) of a native device trie: the entry's own path (HostTier.spill takes it with the
    entry). len / bool; [i] and iteration build node views (diagnostics)."""

    __slots__ = ("_tr", "nid", "nser", "n")

    def __init__(self, tr, nid: int, nser: int, n: int):
        self._tr, self.nid, self.nser, self.n = tr, nid, nser, n

    def __len__(self) -> int:
        return self.n

    def __bool__(self) -> bool:
        return self.n > 0

    def _views(self) -> list:
        out, v = [], self._tr._core.view(DEV, self.nid, self.nser)
        while v is not None and v.id != 0:
            out.append(v)
            v = v.parent
        out.reverse()
        return out

    def __getitem__(self, i):
        return self._views()[i]

    def __iter__(self):
        return iter(self._views())


class _Core:
    """One group's native tier (tier.cpp's Tier): the device trie, the host trie (has_host), their census."""

    def __init__(self, shards: int, has_host: bool, lib=None):
        self.lib = lib or load(fallback=False)
        self.h = self.lib.tier_new(int(shards), 1 if has_host else 0)
        if not self.h:
            raise NativeTrieError(f"{NT.NATIVE_ENV}: tier_new({shards}) failed")
        self.shards, self.has_host = int(shards), bool(has_host)
        self.o = array("q", bytes(8 * 16))
        self.oa = _addr(self.o)
        self.views: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self.dev_ents: list = []  # entry id -> NEntry
        self.host_ents: list = []  # host entry id -> NHostEntry
        self.dev_owner = None

    def __del__(self):
        h, self.h = getattr(self, "h", None), None
        if h:
            self.lib.tier_free(h)

    def fail(self, rc: int, op: str):
        if rc == E_NEXT:
            raise StopIteration(f"native tier {op}: no child with an entry below")
        if rc in _ASSERTS:
            raise AssertionError(f"{_ASSERTS[rc]} ({op})")
        raise NativeTrieError(f"native tier {op}: {_ERRORS.get(rc, rc)}")

    def counts(self) -> array:
        out = array("q", bytes(8 * 12))
        self.lib.tier_counts(self.h, _addr(out))
        return out

    def view(self, side: int, nid: int, serial: int, depth=None, val=None) -> _View:
        k = (side, nid, serial)
        v = self.views.get(k)
        if v is None:
            v = _View(self, side, nid, serial, depth, val)
            self.views[k] = v
        return v

    def root(self, side: int) -> _View:
        o = array("q", bytes(16))
        self.lib.nd_root(self.h, side, _addr(o))
        return self.view(side, o[0], o[1], depth=0)

    def children(self, side: int, nid: int, serial: int) -> list:
        cap = 64
        while True:
            ids, sers = array("I", bytes(4 * cap)), array("Q", bytes(8 * cap))
            k = self.lib.nd_children(self.h, side, nid, serial, _addr(ids), _addr(sers), cap)
            if k == E_ARG:
                cap *= 4
                continue
            if k == E_STALE:
                return []
            if k < 0:
                self.fail(k, "children")
            return [self.view(side, ids[i], sers[i]) for i in range(k)]

    def dump(self, side: int, ents: list) -> list:
        """The trie in preorder (tier_dump), entries as their seqs: [(depth, hash(key), val, n_below, n_children, ph,
        entry seq, twin hb or groups, twin live)]."""
        cap = 9 * 1024
        while True:
            out = array("q", bytes(8 * cap))
            k = self.lib.tier_dump(self.h, side, _addr(out), cap)
            if k == E_ARG:
                cap *= 4
                continue
            if k < 0:
                self.fail(k, "dump")
            break
        rows = []
        for i in range(0, k, 9):
            r = list(out[i:i + 9])
            if r[6] >= 0:
                r[6] = ents[r[6]].seq
            rows.append(tuple(r))
        return rows

    def census_map(self, which: int) -> dict:
        cap = 1024
        while True:
            out = array("q", bytes(8 * cap))
            k = self.lib.cs_dump(self.h, which, _addr(out), cap)
            if k < -16:
                cap = -k - 16 + 16
                continue
            if k < 0:
                self.fail(k, "census map")
            return {out[2 * i]: out[2 * i + 1] for i in range(k)}

    def nbytes(self) -> dict:
        o = array("q", bytes(8 * 8))
        self.lib.tier_bytes(self.h, _addr(o))
        return dict(dev_slab=o[0], host_slab=o[1], census=o[2], entries=o[3], dev_nodes=o[4], host_nodes=o[5])


# ---------------------------------------------------------------------------------------------- entries
class NEntry:
    """prefix_cache.Entry of a NativePrefixCache: Entry's fields (the same code writes them) and its node, the native
    node `nid` (serial `nser`); `node` is a view (diagnostics), `live` whether it is still in the trie."""

    __slots__ = ("group", "_tr", "eid", "nid", "nser", "depth", "slot", "ngram_ctx", "last_used", "blocks", "uses",
                 "seq", "near", "turn", "branch", "live", "spilled", "__weakref__")

    def __init__(self, tr, eid, nid, nser, group, depth, slot, ngram_ctx, blocks, step, seq, near=False, turn=None,
                 branch=False):
        self._tr, self.eid, self.nid, self.nser = tr, eid, nid, nser
        self.group, self.depth, self.slot = group, depth, slot
        self.ngram_ctx = list(ngram_ctx)
        self.blocks = list(blocks)
        self.last_used = step
        self.uses = 0
        self.seq = seq
        self.near = bool(near)
        self.branch = bool(branch)
        self.turn = turn if turn is not None else []
        self.turn.append(self)
        self.live = True
        self.spilled = None  # plan 167 (relink on): the host entry its eviction's spill returned

    @property
    def node(self):
        return self._tr._core.view(DEV, self.nid, self.nser, depth=self.depth)

    def _n_below(self) -> int:
        return self._tr._nbelow((self,))[0]

    @property
    def leaf(self) -> bool:
        return self._n_below() == 1

    @property
    def superseded(self) -> bool:
        return self._n_below() > sum(1 for f in self.turn if f.depth >= self.depth)

    @property
    def eviction_class(self) -> int:
        return _eviction_class(self, self._n_below())

    def __repr__(self):
        return f"Entry(g={self.group}, depth={self.depth}, slot={self.slot}, last_used={self.last_used})"


def _eviction_class(e, n_below: int) -> int:
    """Entry.eviction_class with its node's n_below given."""
    sup = n_below > sum(1 for f in e.turn if f.depth >= e.depth)
    if e.near:
        return 1 if sup else 3
    return 2 if sup and e.uses < SHARED_USES and not e.branch else 4


class NHostEntry:
    """prefix_cache.HostEntry of a NativeHostTier: HostEntry's fields (the same code writes them) and its node (`nid`,
    serial `nser`, path hash `ph`). path / hbs come from the tier while the entry lives, then from the arrays its drop
    kept (a dropped HostEntry's dead nodes keep theirs)."""

    __slots__ = ("_t", "hid", "nid", "nser", "ph", "depth", "hs", "ngram_ctx", "last_used", "seq", "nxt", "uses",
                 "branch", "src", "_kept", "__weakref__")

    def __init__(self, tier, hid, nid, nser, ph, depth, hs, ngram_ctx, step, seq, nxt=None, branch=False):
        self._t, self.hid, self.nid, self.nser, self.ph = tier, hid, nid, nser, ph
        self.depth, self.hs = depth, hs
        self.ngram_ctx = list(ngram_ctx)
        self.last_used, self.seq, self.nxt = step, seq, nxt
        self.uses = 0
        self.branch = bool(branch)
        self.src = None
        self._kept = None  # (ids, serials, hbs) of its path once dropped

    @property
    def node(self):
        return self._t._core.view(HOST, self.nid, self.nser, depth=self.depth)

    def _arrays(self) -> tuple:
        if self._kept is not None:
            return self._kept
        m = self.depth // BLOCK
        ids, ser, hbs = array("I", bytes(4 * m)), array("Q", bytes(8 * m)), array("q", bytes(8 * m))
        c = self._t._core
        k = c.lib.hs_path(c.h, self.hid, _addr(ids), _addr(ser), _addr(hbs), m)
        if k != m:
            c.fail(k if k < 0 else E_ASSERT, "HostEntry.path")
        return ids, ser, hbs

    @property
    def path(self) -> HPath:
        ids, ser, hbs = self._arrays()
        return HPath(self._t._core, ids, ser, hbs)

    @property
    def hbs(self) -> list:
        if self._kept is not None:
            return self._kept[2].tolist()
        m = self.depth // BLOCK
        hbs = array("q", bytes(8 * m))
        c = self._t._core
        k = c.lib.hs_path(c.h, self.hid, None, None, _addr(hbs), m)
        if k != m:
            c.fail(k if k < 0 else E_ASSERT, "HostEntry.hbs")
        return hbs.tolist()

    @property
    def shared(self) -> bool:
        return self.uses >= SHARED_USES

    def __repr__(self):
        return f"HostEntry(depth={self.depth}, hs={self.hs}, last_used={self.last_used})"


# ---------------------------------------------------------------------------------------------- census
class NativeCensus:
    """prefix_cache.HostCensus of a NativeHostTier: the per-node and per-entry bookkeeping (newest, extra, dup_units,
    eph, dup_entries) is the native tier's, kept by every spill and drop; the counters, samples and rows run
    HostCensus's own code."""

    def __init__(self, tier: "NativeHostTier", clock):
        self.tier, self.clock = tier, clock
        self.spills = {c: [0, 0, 0, 0] for c in PC.SPILL_CAUSES}
        self.drops: dict = {}
        self.dup_spills = 0
        self.cmp = dict(samples=0, no_twin=0, resolved=0, identical=0, differ=0, empty=0, skipped=0, stale=0,
                        errors=0, blocks=0, blocks_equal=0, diff_bytes=0)
        self.rows: collections.deque = collections.deque(maxlen=PC.CENSUS_KEEP)
        self.t_row = None

    @property
    def dup_units(self) -> list:
        c = self.tier._core
        out = array("q", bytes(8 * c.shards))
        c.lib.cs_dup_units(c.h, _addr(out))
        return out.tolist()

    @property
    def dup_entries(self) -> int:
        return self.tier._core.counts()[6]

    @property
    def newest(self) -> dict:
        return self.tier._core.census_map(0)

    @property
    def extra(self) -> dict:
        return self.tier._core.census_map(1)

    @property
    def eph(self) -> dict:
        return self.tier._core.census_map(2)

    dropped = PC.HostCensus.dropped
    sample = PC.HostCensus.sample
    resolved = PC.HostCensus.resolved
    row = PC.HostCensus.row


# ---------------------------------------------------------------------------------------------- the host tier
class NativeHostTier:
    """prefix_cache.HostTier over the native tier (module docstring): the same API, fields and decisions."""

    native = True

    def __init__(self, group: int, io, *, shards: int, cap_units: int, state_units: int, host_min: int = HOST_MIN,
                 prune: bool = False, keep_root: bool | None = None,
                 keep_root_min_depth: int = HOST_PRUNE_KEEP_ROOT_MIN_DEPTH, backend: str | None = None, lib=None):
        assert cap_units > 0 and state_units > 0, (cap_units, state_units)
        self.group, self.io, self.shards = group, io, shards
        self.cap_units, self.state_units, self.host_min = cap_units, state_units, host_min
        self.prune = prune
        self.keep_root = True if keep_root is None else bool(keep_root)  # prefix_cache.HostTier's default
        self.keep_root_min_depth = int(keep_root_min_depth)
        self._core = _Core(shards, True, lib)
        self._hents = self._core.host_ents
        self.entries: list = []
        self.used = [0] * shards
        self._hs = 0
        self._seq = 0
        self.peak_units = 0
        self.version = 0
        self._log: list = []
        self._log_floor = 0
        self.hold_restores = False
        self.restoring: list = []
        self.exporting: list = []
        # plans 126 / 172 (HostTier.defer_causes, set by the P/D prefill scheduler with the pool profile's
        # spill_carry): the spills of these causes queue their KV gathers on the io's store (its fences keep the bytes)
        self.defer_causes: frozenset = frozenset()
        # plan 167 (HostTier.verify / vstats): block -> (host node id, serial, hb) of the twin a skipped relink would
        # have linked
        self.verify: dict | None = None
        self.vstats: dict | None = None
        self.counters = dict(host_spills=0, host_spilled_blocks=0, host_spilled_tokens=0, host_dedup_blocks=0,
                             host_refreshes=0, host_spill_skips_small=0, host_spill_skips_budget=0, host_drops=0,
                             host_restores=0, host_restored_tokens=0, host_pinned_evictions=0, host_state_pruned=0,
                             host_state_pruned_units=0, host_state_prune_kept=0, host_spill_skips_nodrop=0,
                             host_nodrop_replaced=0, host_nodrop_prune_kept=0, host_nodrop_sim_miss=0)
        self.census: NativeCensus | None = None

    @property
    def n_nodes(self) -> int:
        return self._core.counts()[4]

    @property
    def _hb(self) -> int:
        return self._core.counts()[5]

    @property
    def root(self) -> _View:
        return self._core.root(HOST)

    def census_on(self, clock) -> NativeCensus:
        assert not self.entries and self.n_nodes == 0, "the census starts on an empty tier"
        rc = self._core.lib.tier_census_on(self._core.h)
        if rc < 0:
            self._core.fail(rc, "census_on")
        self.census = NativeCensus(self, clock)
        return self.census

    # ---------------------------------------------------------------------------------------------- lookup
    def _walk(self, buf: array, n: int, nt) -> tuple:
        c = self._core
        rc = c.lib.hs_walk(c.h, _addr(buf), n, None if nt is None else _addr(nt), c.oa)
        if rc < 0:
            c.fail(rc, "host walk")
        o = c.o
        return (None if o[0] < 0 else self._hents[o[0]]), o[1]

    def match(self, tokens):
        buf = _u32(tokens)
        return self._walk(buf, len(tokens), buf)[0]

    def path_match(self, tokens) -> int:
        buf = _u32(tokens)
        return self._walk(buf, len(tokens), buf)[1]

    def path_match_keys(self, n: int, keys) -> int:
        return self._walk(_kbuf(keys), n, None)[1]

    def match_path_keys(self, tokens, keys) -> tuple:
        if type(keys) is NKeys:
            return self._walk(keys.buf, len(tokens), keys.buf)
        return self._walk(_kbuf(keys), len(tokens), _u32(tokens))

    def rematch(self, tokens, hashes, v: int, prev, keys=None):
        if v == self.version:
            return prev
        if v < self._log_floor:
            return self.match(tokens) if keys is None else self.match_path_keys(tokens, keys)[0]
        n, d0 = len(tokens), (prev.depth if prev is not None else 0)
        seq = prev.seq if prev is not None else None
        for ver, kind, key in reversed(self._log):
            if ver <= v:
                break
            if kind == "add":
                d, ph = key
                if d0 < d < n and hashes[d // BLOCK - 1] == ph:
                    return self.match(tokens) if keys is None else self.match_path_keys(tokens, keys)[0]
            elif kind == "any" or key == seq:
                return self.match(tokens) if keys is None else self.match_path_keys(tokens, keys)[0]
        return prev

    def _changed(self, kind: str, he) -> None:
        self.version += 1
        key = (he.depth, he.ph) if kind == "add" else he.seq if kind == "drop" else None
        self._log.append((self.version, kind, key))
        if len(self._log) > 2 * PC.HOST_LOG:
            self._log_floor = self._log[-PC.HOST_LOG - 1][0]
            del self._log[:-PC.HOST_LOG]

    def touch(self, he, step: int) -> None:
        he.last_used = step
        he.uses += 1
        if self.hold_restores:
            self.restoring.append(he)
        self.counters["host_restores"] += 1
        self.counters["host_restored_tokens"] += he.depth

    # ---------------------------------------------------------------------------------------------- spill
    def _units_of(self, j0: int, n: int, state: bool) -> list:
        """Units per shard of new blocks j0 .. n - 1 (+ one state): HostTier._units_of in closed form."""
        S, st = self.shards, (self.state_units if state else 0)
        return [st + (n - s + S - 1) // S - (j0 - s + S - 1) // S for s in range(S)]

    def _fits(self, cost) -> bool:
        return all(u + c <= self.cap_units for u, c in zip(self.used, cost))

    def _plan(self, entry) -> tuple:
        c = self._core
        rc = c.lib.hs_plan(c.h, entry.eid, c.oa)
        if rc < 0:
            c.fail(rc, "_plan")
        return c.o[0], bool(c.o[1])

    def _path_len(self, path, entry) -> int:
        """len(path) of a spill's device path, checked to be the entry's own (PrefixCache._path(entry.node))."""
        if path is None:
            return entry.depth // BLOCK
        n = len(path)
        if type(path) is DevPath:
            ok = path.nid == entry.nid and path.nser == entry.nser
        else:
            last = path[-1] if n else None
            ok = last is not None and last.id == entry.nid and last.serial == entry.nser
        if not ok or n != entry.depth // BLOCK:
            raise AssertionError("native tier: spill's path is not its entry's")
        return n

    def _twin_state(self, entry) -> int:
        """-2: the entry's node has no live twin; -1: a live twin without an entry; else its host entry id."""
        c = self._core
        rc = c.lib.dv_entry_node(c.h, entry.eid, c.oa)
        if rc < 0:
            c.fail(rc, "twin")
        return c.o[3]

    def spill(self, path, entry, keep=None, protect=(), cause: str = "evict", no_drop: bool = False):
        c, cen = self.counters, self.census
        n = self._path_len(path, entry)
        copied = False
        if cause == "evict" and n:
            tw = self._twin_state(entry)
            if tw >= 0 and self._hents[tw].src is entry:
                self._hents[tw].src = None
                copied = True
        if entry.depth < self.host_min:
            c["host_spill_skips_small"] += 1
            return None
        worst = self._units_of(0, n, True)
        if keep is not None:
            worst = [w + k for w, k in zip(worst, self._units_of(0, keep.depth // BLOCK, True))]
        for he in self.restoring:
            if he is not keep:
                worst = [w + k for w, k in zip(worst, self._units_of(0, he.depth // BLOCK, True))]
        if self.exporting:
            for he in self._export_held((keep, *self.restoring)):
                worst = [w + k for w, k in zip(worst, self._units_of(0, he.depth // BLOCK, True))]
        if any(w > self.cap_units for w in worst):
            c["host_spill_skips_budget"] += 1
            return None
        plan = None
        if no_drop:
            room, plan = self._no_drop_room(n, entry, keep, protect)
            if room is None:
                c["host_spill_skips_nodrop"] += 1
                return None
            for victim in room:
                self.drop(victim, "redundant")
                c["host_nodrop_replaced"] += 1
            if room:
                plan = None
        while True:
            j0, new_entry = plan if plan is not None else self._plan(entry)
            plan = None
            if self._fits(self._units_of(j0, n, new_entry)):
                break
            if no_drop:
                c["host_nodrop_sim_miss"] += 1
                return None
            victim = self.victim(keep, protect)
            assert victim is not None, "the worst-case check promised room"
            if victim in protect:
                c["host_pinned_evictions"] += 1
            self.drop(victim, cause)
        core = self._core
        m = n - j0
        pairs_a, dups_a = array("q", bytes(16 * m)), array("q", bytes(16 * m))
        nxt = getattr(entry, "nxt", None)
        rc = core.lib.hs_spill(core.h, entry.eid, j0, 1 if new_entry else 0, self._seq, 0 if nxt is None else 1,
                               0 if nxt is None else nxt, _addr(pairs_a), _addr(dups_a), core.oa)
        if rc < 0:
            core.fail(rc, "spill")
        o = core.o
        n_new, n_dup, hid, ph, nid, nser = o[0], o[1], o[2], o[3], o[4], o[5]
        pairs = list(zip(pairs_a[0:2 * n_new:2], pairs_a[1:2 * n_new:2]))
        if n_new:
            self.used = [u + k for u, k in zip(self.used, self._units_of(j0, n, False))]
        c["host_dedup_blocks"] += j0
        c["host_spilled_blocks"] += len(pairs)
        dups = None
        if cen is not None:
            dups = list(zip(dups_a[0:2 * n_dup:2], dups_a[1:2 * n_dup:2]))
            sp = cen.spills[cause]
            sp[1] += n_new
            sp[2] += n_dup
        state = None
        if new_entry:
            he = NHostEntry(self, hid, nid, nser, ph, entry.depth, self._hs, entry.ngram_ctx, entry.last_used,
                            self._seq, nxt, branch=getattr(entry, "branch", False))
            he.uses = entry.uses
            if no_drop:
                he.src = entry
            self._hs += 1
            self._seq += 1
            hents = self._hents
            while len(hents) <= hid:
                hents.append(None)
            hents[hid] = he
            self.entries.append(he)
            self.used = [u + self.state_units for u in self.used]
            state = (entry.slot, he.hs)
            c["host_spills"] += 1
            c["host_spilled_tokens"] += entry.depth
            if cen is not None:
                cen.spills[cause][0] += 1
        else:
            he = self._hents[hid]
            he.last_used = max(he.last_used, entry.last_used)
            he.uses = max(he.uses, entry.uses)
            he.branch = he.branch or bool(getattr(entry, "branch", False))
            c["host_refreshes"] += 1
            if cen is not None:
                cen.spills[cause][3] += 1
        self.peak_units = max(self.peak_units, max(self.used))
        if pairs or new_entry:
            self._changed("add" if new_entry else "any", he)
        assert all(u <= self.cap_units for u in self.used), (self.used, self.cap_units)
        if pairs or state is not None:
            if cause in self.defer_causes:  # plans 126 / 172: as HostTier.spill (j784's tier deferred none)
                self.io.host_spill(self.group, pairs, state, defer=True)
            else:
                self.io.host_spill(self.group, pairs, state)
        if dups:
            sid = cen.sample()
            if sid is not None:
                self._census_compare(sid, dups)
        if self.verify and pairs:  # plan 167
            self._verify_spill(pairs)
        if new_entry and self.prune:
            self._prune_ancestors(he, keep, protect, "redundant" if no_drop else cause, only_redundant=no_drop)
        elif copied and self.prune:
            self._prune_ancestors(he, keep, protect, cause)
        return he

    def _verify_spill(self, pairs) -> None:
        """HostTier._verify_spill (plan 167): a recorded twin lives while its node does (nd_info)."""
        ver, out, c = self.verify, [], self._core
        for b, hb in pairs:
            tw = ver.pop(b, None)
            if tw is not None and c.lib.nd_info(c.h, HOST, tw[0], tw[1], c.oa) == 1:
                out.append((hb, tw[2]))
        if out:
            self._verify_sample(out)

    _verify_sample = PC.HostTier._verify_sample
    _verify_compare = PC.HostTier._verify_compare

    @staticmethod
    def entry_alive(he) -> bool:
        """HostTier.entry_alive (plan 167): a dropped entry keeps its path's arrays."""
        return he._kept is None


    @staticmethod
    def redundant(he) -> bool:
        """A no-drop copy whose device entry is still resident (HostTier.redundant: src.node.entry is src)."""
        s = he.src
        return s is not None and s.live

    def _no_drop_room(self, n: int, entry, keep, protect) -> tuple:
        S, st = self.shards, self.state_units
        tw = self._twin_state(entry) if n else -2
        if tw >= 0:
            return [], (n, False)
        free = [self.cap_units - u for u in self.used]
        low = [st] * S
        if tw == -2 and n:
            low[(n - 1) % S] += 1
        plan = None
        if all(f >= k for f, k in zip(free, low)):
            plan = self._plan(entry)
            if self._fits(self._units_of(plan[0], n, plan[1])):
                return [], plan
        skip = {id(x) for x in protect}
        skip.update(id(x) for x in self.restoring)
        skip.update(id(x) for x in self.exporting)
        if keep is not None:
            skip.add(id(keep))
        mine = (entry.last_used, entry.seq)
        cand = [he for he in self.entries if he.src is not None and id(he) not in skip and self.redundant(he)
                and (he.src.last_used, he.src.seq) > mine]
        if not cand:
            return None, plan
        gain = [st * len(cand)] * S
        for he in cand:
            m = he.depth // BLOCK
            for sh in range(S):
                gain[sh] += (m - sh + S - 1) // S
        if any(f + g < k for f, g, k in zip(free, gain, low)):
            return None, plan
        if plan is None:
            plan = self._plan(entry)
        j0 = plan[0]
        if any(f + g < k for f, g, k in zip(free, gain, self._units_of(j0, n, True))):
            return None, plan
        cand.sort(key=lambda he: (he.shared or he.branch, -he.src.last_used, -he.src.seq))
        c = self._core
        ids = array("q", [he.hid for he in cand])
        used = array("q", self.used)
        k = c.lib.hs_nodrop_sim(c.h, entry.eid, _addr(ids), len(cand), _addr(used), self.cap_units, st, j0, n)
        if k < 0:
            c.fail(k, "_no_drop_room")
        return (cand[:k], plan) if k else (None, plan)

    def _census_compare(self, sid: int, dups: list) -> None:
        known = [d for d in dups if d[1] >= 0]
        self.census.cmp["no_twin"] += len(dups) - len(known)
        fn = getattr(self.io, "host_census_compare", None)
        own = getattr(self.io, "own", None)
        if fn is None or (own is not None and own != self.group):
            return
        k = len(known)
        m = min(k, PC.CENSUS_CMP_BLOCKS)
        pairs = [known[i] for i in sorted({(i * (k - 1)) // (m - 1) for i in range(m)})] if m > 1 else known[:1]
        fn(self.group, sid, pairs)

    def _ancestors(self, he) -> list:
        c = self._core
        cap = he.depth // BLOCK + 1
        out = array("q", bytes(8 * cap))
        k = c.lib.hs_ancestors(c.h, he.hid, _addr(out), cap)
        if k < 0:
            c.fail(k, "_prune_ancestors")
        return [self._hents[x] for x in out[:k]]

    def _prune_ancestors(self, he, keep, protect, cause: str = "evict", only_redundant: bool = False) -> None:
        c, held = self.counters, self.restoring
        ancs = self._ancestors(he)
        root_keep = (
            ancs[-1]
            if (self.keep_root and ancs and ancs[-1].depth >= self.keep_root_min_depth)
            else None
        )
        for a in ancs:
            if (a is root_keep or a.shared or a.branch or a is keep
                    or (held and any(a is r for r in held)) or any(a is p for p in protect)
                    or (self.exporting and any(a is r for r in self.exporting))):
                c["host_state_prune_kept"] += 1
                continue
            if only_redundant and not self.redundant(a):
                c["host_nodrop_prune_kept"] += 1
                continue
            self.drop(a, "prune_" + cause)
            c["host_drops"] -= 1
            c["host_state_pruned"] += 1
            c["host_state_pruned_units"] += self.state_units

    # ---------------------------------------------------------------------------------------------- eviction
    def victim(self, keep=None, protect=()):
        best = key = None
        held = self.restoring
        xh = self.exporting
        for he in self.entries:
            if he is keep or (held and any(he is r for r in held)) or (xh and any(he is r for r in xh)):
                continue
            k = (he in protect, he.shared or he.branch, he.last_used, he.seq)
            if key is None or k < key:
                best, key = he, k
        return best

    def drop(self, he, cause: str = "other") -> None:
        cen = self.census
        self._changed("drop", he)
        self.entries.remove(he)
        c = self._core
        m = he.depth // BLOCK
        pruned = array("q", bytes(8 * m))
        ids, ser, hbs = array("I", bytes(4 * m)), array("Q", bytes(8 * m)), array("q", bytes(8 * m))
        k = c.lib.hs_drop(c.h, he.hid, _addr(pruned), _addr(ids), _addr(ser), _addr(hbs), m)
        if k < 0:
            c.fail(k, "drop")
        he._kept = (ids, ser, hbs)
        self._hents[he.hid] = None
        st, S = self.state_units, self.shards
        used = [u - st for u in self.used]
        for i in range(k):
            used[(m - 1 - i) % S] -= 1
        self.used = used
        hb_list = pruned[:k].tolist()
        self.counters["host_drops"] += 1
        if cen is not None:
            cen.dropped(he, cause, k)
        self.io.host_free(self.group, hb_list, [he.hs])

    def release_restores(self) -> None:
        self.restoring.clear()

    # ---------------------------------------------------------------------------------------------- plan 96
    def hold_export(self, he) -> None:
        self.exporting.append(he)

    def release_export(self, he) -> None:
        for i, x in enumerate(self.exporting):
            if x is he:
                del self.exporting[i]
                return
        raise AssertionError(f"host tier {self.group}: no export hold of {he}")

    def _export_held(self, skip=()) -> list:
        out, seen = [], {id(x) for x in skip if x is not None}
        for he in self.exporting:
            if id(he) not in seen:
                seen.add(id(he))
                out.append(he)
        return out

    def alive_prefix(self, path) -> int:
        if type(path) is HPath:
            c = self._core
            return c.lib.hs_alive_prefix(c.h, _addr(path.ids), _addr(path.ser), len(path.ids))
        return PC.HostTier.alive_prefix(path)

    def export_hold_of(self, path, k: int):
        if k == 0:
            return None
        if type(path) is HPath:
            nid, ser = path.ids[k - 1], path.ser[k - 1]
        else:
            nid, ser = path[k - 1].id, path[k - 1].serial
        c = self._core
        hid = c.lib.hs_export_hold(c.h, nid, ser)
        if hid < 0:
            c.fail(hid, "export_hold_of")
        return self._hents[hid]

    def path_hbs(self, path, a: int, b: int) -> list:
        """[n.hb for n in path[a:b]] (plan 96's host-sourced span)."""
        if type(path) is HPath:
            return path.hbs[a:b].tolist()
        return [n.hb for n in path[a:b]]

    def set_cap(self, cap_units: int) -> int:
        assert cap_units > self.state_units, (cap_units, self.state_units)
        n = 0
        while max(self.used) > cap_units:
            victim = self.victim()
            if victim is None and self.exporting:
                self.counters["host_cap_export_held"] = self.counters.get("host_cap_export_held", 0) + 1
                break
            assert victim is not None, (self.used, cap_units)
            self.drop(victim, "cap")
            n += 1
        self.cap_units = int(cap_units)
        self._changed("any", None)
        return n

    def stats(self) -> dict:
        n = self.n_nodes
        return dict(entries=len(self.entries), nodes=n, cap_units=self.cap_units, state_units=self.state_units,
                    used_units=list(self.used), peak_units=self.peak_units, tokens=n * BLOCK, **self.counters)


# ---------------------------------------------------------------------------------------------- the device trie
class NativePrefixCache:
    """prefix_cache.PrefixCache over the native tier (module docstring): the same API, fields and decisions."""

    native = True
    relink: dict | None = None  # plan 167 (relink_on)

    def __init__(self, group: int, alloc, free_slot, host: NativeHostTier | None = None, *,
                 backend: str | None = None, lib=None):
        if host is not None and not isinstance(host, NativeHostTier):
            raise TypeError(f"a native PrefixCache needs a native HostTier, not {type(host).__name__}")
        self.group, self.alloc, self.free_slot = group, alloc, free_slot
        self.host = host
        self._counted = hasattr(alloc, "trie_hold") and getattr(alloc, "counted_trie", None) is None
        if self._counted:
            alloc.counted_trie = self
        self._recl = None
        self.version = 0
        if host is not None:
            core = host._core
            if core.dev_owner is not None:
                raise ValueError("native tier: one PrefixCache per HostTier")
        else:
            core = _Core(1, False, lib)
        core.dev_owner = weakref.ref(self)
        self._core = core
        self._ents = core.dev_ents
        self.entries: list = []
        self._seq = 0
        self.counters = dict(inserts=0, inserts_near=0, insert_duplicates=0, evictions=0, evictions_ancestor=0,
                             evictions_leaf=0, evictions_class1_near_superseded=0, evictions_class2_ancestor=0,
                             evictions_class3_near_newest=0, evictions_class4_leaf=0, restores=0,
                             restores_near=0, restored_tokens=0, restored_tokens_near=0, moves=0)
        self.n_near = 0
        self._log: list | None = None
        self._log_floor = 0
        self._nb_buf = array("q", bytes(8 * 64))

    @property
    def n_nodes(self) -> int:
        return self._core.counts()[0]

    @property
    def n_branches(self) -> int:
        return self._core.counts()[1]

    @property
    def n_siblings(self) -> int:
        return self._core.counts()[2]

    @property
    def root(self) -> _View:
        return self._core.root(DEV)

    def relink_on(self, verify_every: int = 0) -> dict:
        """PrefixCache.relink_on (plan 167). The insert's kept depth j comes from the allocator's trie_held
        (`_held_prefix`), so the trie is the allocator's counted one."""
        assert self.host is not None, "the relink needs the host tier"
        assert self._counted, "the native relink reads its allocator's trie_held"
        self.relink = PC.relink_counters(verify_every)
        self.host.verify = {} if verify_every > 0 else None
        self.host.vstats = self.relink
        return self.relink

    @staticmethod
    def resident(e) -> bool:
        return e.live

    def _held_prefix(self, blocks, nb: int) -> int:
        """Plan 167: the request's blocks [0, j) on nodes, i.e. insert's walk j (dv_insert's out[1], asserted after
        it): a block is on one node at most, a request shares blocks only as a prefix of an entry's, and a node's
        parent stays while it does, so they are a prefix of its blocks (a bisect over the allocator's trie_held)."""
        held = self.alloc.trie_held
        lo, hi = 0, nb
        while lo < hi:
            mid = (lo + hi) // 2
            if blocks[mid] in held:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def enable_log(self) -> None:
        assert self.n_nodes == 0 and not self.entries, "the change log starts with the trie"
        rc = self._core.lib.tier_enable_log(self._core.h)
        if rc < 0:
            self._core.fail(rc, "enable_log")
        self._log, self._log_floor = [], 0

    def _changed(self, kind: str, key) -> None:
        log = self._log
        log.append((self.version, kind, key))
        if len(log) > 2 * PC.DEV_LOG:
            self._log_floor = log[-PC.DEV_LOG - 1][0]
            del log[:-PC.DEV_LOG]

    def _nbelow(self, entries) -> array:
        """n_below of each entry's node (-1: an entry no longer in the trie)."""
        k = len(entries)
        if len(self._nb_buf) < k:
            self._nb_buf = array("q", bytes(8 * 2 * k))
        ids = array("q", [e.eid if e.live else -1 for e in entries])
        c = self._core
        c.lib.dv_nbelow(c.h, _addr(ids), k, _addr(self._nb_buf))
        return self._nb_buf

    # ------------------------------------------------------------------------------------------ lookup
    def _walk(self, buf: array, n: int) -> tuple:
        c = self._core
        c.lib.dv_walk(c.h, _addr(buf), n, c.oa)
        o = c.o
        return (None if o[0] < 0 else self._ents[o[0]]), o[1]

    def match(self, tokens):
        return self._walk(_u32(tokens), len(tokens))[0]

    def match_keys(self, n: int, keys):
        return self._walk(_kbuf(keys), n)[0]

    def stale(self, n: int, hashes, v: int, prev) -> bool:
        if v == self.version:
            return False
        if v < self._log_floor:
            return True
        d0 = prev.depth if prev is not None else 0
        seq = prev.seq if prev is not None else None
        for ver, kind, key in reversed(self._log):
            if ver <= v:
                break
            if kind == "add":
                d, ph = key
                if d0 < d < n and hashes[d // BLOCK - 1] == ph:
                    return True
            elif kind == "any" or key == seq:
                return True
        return False

    def rematch(self, tokens, hashes, v: int, prev, keys=None):
        if not self.stale(len(tokens), hashes, v, prev):
            return prev
        return self.match(tokens) if keys is None else self.match_keys(len(tokens), keys)

    def match_depth(self, tokens) -> int:
        e = self.match(tokens)
        return 0 if e is None else e.depth

    def path_match(self, tokens) -> int:
        return self._walk(_u32(tokens), len(tokens))[1]

    def host_match(self, tokens):
        return self.host.match(tokens) if self.host is not None else None

    def host_path_match(self, tokens) -> int:
        return self.host.path_match(tokens) if self.host is not None else 0

    def best_depth(self, tokens) -> int:
        h = self.host_match(tokens)
        return max(self.match_depth(tokens), 0 if h is None else h.depth)

    def best_path_depth(self, tokens) -> int:
        c, buf = self._core, _u32(tokens)  # buf: alive through the call
        return c.lib.tier_best_path(c.h, _addr(buf), len(tokens))

    def match_path_keys(self, n: int, keys) -> tuple:
        return self._walk(_kbuf(keys), n)

    def best_path_depth_keys(self, n: int, keys) -> int:
        c, buf = self._core, _kbuf(keys)
        return c.lib.tier_best_path(c.h, _addr(buf), n)

    def find(self, tokens, depth: int, keys=None):
        assert depth % BLOCK == 0 and depth > 0 and len(tokens) >= depth, (depth, len(tokens))
        buf = self._buf(tokens, depth, keys)
        c = self._core
        eid = c.lib.dv_find(c.h, _addr(buf), depth)
        return None if eid < 0 else self._ents[eid]

    @staticmethod
    def _buf(tokens, depth: int, keys) -> array:
        """A buffer of at least tokens[:depth]: keys' (NKeys, or key tuples), else the tokens'."""
        if keys is not None:
            if type(keys) is NKeys:
                return keys.buf
            return _kbuf(keys[:depth // BLOCK])
        if type(tokens) is array and tokens.typecode == "I":
            return tokens
        return array("I", tokens[:depth])

    def touch(self, entry, step: int) -> None:
        entry.last_used = step
        entry.uses += 1
        c = self.counters
        c["restores"] += 1
        c["restored_tokens"] += entry.depth
        if entry.near:
            c["restores_near"] += 1
            c["restored_tokens_near"] += entry.depth

    def move(self, entry, slot: int) -> None:
        entry.slot = slot
        self.counters["moves"] += 1

    # ------------------------------------------------------------------------------------------ insert
    def insert(self, blocks, tokens, depth: int, slot: int, ngram_ctx, step: int, near: bool = False,
               turn: list | None = None, host_path=None, branch: bool = False, keys=None, relink: list | None = None):
        assert depth % BLOCK == 0 and depth > 0, depth
        assert len(blocks) >= depth // BLOCK and len(tokens) >= depth, (len(blocks), len(tokens), depth)
        buf = self._buf(tokens, depth, keys)
        c = self._core
        if c.lib.dv_find(c.h, _addr(buf), depth) >= 0:
            self.counters["insert_duplicates"] += 1
            return None
        nb = depth // BLOCK
        barr = array("q", blocks[:nb])
        if relink is None:
            rc = self._dv_insert(buf, barr, depth, host_path)
            if rc < 0:
                c.fail(rc, "insert")
        else:
            self._relink_insert(self._relink_sources(relink, blocks), buf, barr, depth, host_path, blocks)
        o = c.o
        eid, j, nid, nser, ph = o[0], o[1], o[2], o[3], o[4]
        if j < nb:
            new = list(blocks[j:nb])
            if self._counted:
                self.alloc.trie_hold(new)
            else:
                self.alloc.incref(new)
        e = NEntry(self, eid, nid, nser, self.group, depth, slot, ngram_ctx, blocks[:nb], step, self._seq, near,
                   turn, branch=branch)
        self._seq += 1
        ents = self._ents
        while len(ents) <= eid:
            ents.append(None)
        ents[eid] = e
        self.entries.append(e)
        self.version += 1
        if self._log is not None:
            self._changed("add", (depth, ph))
        self.counters["inserts"] += 1
        if e.near:
            self.counters["inserts_near"] += 1
            self.n_near += 1
        return e

    def _dv_insert(self, buf: array, barr: array, depth: int, path) -> int:
        """dv_insert linking `path` (an HPath or host node views; None: no links): its return code."""
        if path is not None and len(path):
            if type(path) is HPath:
                hp_ids, hp_ser = path.ids, path.ser
            else:
                hp_ids = array("I", [v.id for v in path])
                hp_ser = array("Q", [v.serial for v in path])
            n_hp, hpa, hsa = len(hp_ids), _addr(hp_ids), _addr(hp_ser)
        else:
            n_hp, hpa, hsa = 0, None, None
        c = self._core
        return c.lib.dv_insert(c.h, _addr(buf), _addr(barr), depth, self._seq, hpa, hsa, n_hp, c.oa)

    def _relink_sources(self, entries: list, blocks) -> list:
        """PrefixCache._relink_sources (plan 167)."""
        host, out = self.host, []
        for e in entries:
            he = e.spilled
            if he is None or e.live or not host.entry_alive(he):
                continue
            n = e.depth // BLOCK
            assert e.group == self.group and e.blocks == blocks[:n], "a relink source is not the request's own blocks"
            assert he.depth == e.depth, "a relink source's host entry spans another depth"
            out.append(he.path)
        return out

    def _relink_insert(self, paths: list, buf: array, barr: array, depth: int, host_path, blocks) -> None:
        """PrefixCache._relink_choice's decisions (plan 167), then the insert. dv_insert checks a host path before it
        changes anything and refuses it (E_HPATH) when a node it would link holds other tokens or does not continue
        the twin chain; the tokens are then checked here (other tokens: AssertionError, as PrefixCache.insert's), so
        the refusal is a conflict and the next path is tried. j is `_held_prefix`, asserted to be the insert's own."""
        st, host, c = self.relink, self.host, self._core
        nb = depth // BLOCK
        j = self._held_prefix(blocks, nb)
        hk = j
        if host_path is not None:
            hk = max(j, min(host.alive_prefix(host_path), nb))
        elig = sorted(((min(len(P), nb), i, P) for i, P in enumerate(paths)), key=lambda x: (-x[0], x[1]))
        elig = [x for x in elig if x[0] > hk]
        tries = []
        if elig:
            st["eligible"] += 1
            every = st["verify_every"]
            if every and (st["eligible"] - 1) % every == 0:
                st["skipped"] += 1
                k, _, P = elig[0]
                ver = host.verify
                for jj in range(hk, k):
                    ver[blocks[jj]] = (P.ids[jj], P.ser[jj], P.hbs[jj])
            else:
                tries = elig
        for k, _, P in tries:
            assert host.alive_prefix(P) >= k, "a relink path's host entry is gone"
            if self._try_insert(buf, barr, depth, P, j, nb):
                st["relinks"] += 1
                st["blocks"] += k - hk
                return
            st["conflicts"] += 1
        if hk > j:
            if self._try_insert(buf, barr, depth, host_path, j, nb):
                return
            st["conflicts"] += 1
        self._try_insert(buf, barr, depth, None, j, nb)

    def _try_insert(self, buf: array, barr: array, depth: int, path, j: int, nb: int) -> bool:
        """dv_insert linking `path`: True when inserted (its kept depth asserted to be j); False when it refused the
        path for a broken twin chain (its tokens checked: other tokens are an AssertionError)."""
        c = self._core
        rc = self._dv_insert(buf, barr, depth, path)
        if rc == E_HPATH and path is not None:
            for jj in range(j, min(len(path), nb)):
                v = path[jj]
                key = v.key
                if key is None:  # dead (the alive nodes are a prefix of the path)
                    break
                assert key == tuple(buf[jj * BLOCK:(jj + 1) * BLOCK]), "the host path is not this lineage"
            return False
        if rc < 0:
            c.fail(rc, "insert")
        assert c.o[1] == j, ("the relink's kept depth is not the insert's", j, c.o[1])
        return True

    # ------------------------------------------------------------------------------------------ eviction
    def lru(self, pinned=()):
        cands = [e for e in self.entries if e not in pinned]
        return min(cands, key=PC._lru) if cands else None

    def victim(self, pinned=(), leaves_only: bool = False):
        best = key = None
        ents = self.entries
        nb = self._nbelow(ents)
        for i, e in enumerate(ents):
            if e in pinned:
                continue
            if leaves_only:
                if nb[i] != 1:
                    continue
                k = (e.last_used, e.seq)
            else:
                k = (_eviction_class(e, nb[i]), e.last_used, e.seq)
            if key is None or k < key:
                best, key = e, k
        return best

    def evict(self, entry, keep=None, protect=()) -> list:
        self.version += 1
        if self._log is not None:
            self._changed("drop", entry.seq)
        if self.host is not None:
            he = self.host.spill(None, entry, keep, protect)
            if self.relink is not None:  # plan 167
                entry.spilled = he
        nb = self._nbelow((entry,))[0]
        leaf = nb == 1
        cls = _eviction_class(entry, nb)
        self.entries.remove(entry)
        entry.turn.remove(entry)
        if entry.near:
            self.n_near -= 1
        c = self._core
        m = entry.depth // BLOCK
        out = array("q", bytes(8 * m))
        k = c.lib.dv_evict(c.h, entry.eid, _addr(out), m)
        if k < 0:
            c.fail(k, "evict")
        entry.live = False
        self._ents[entry.eid] = None
        self.free_slot(entry.slot)
        released = out[:k].tolist()
        if released:
            if self._counted:
                self.alloc.trie_release(released)
            else:
                self.alloc.decref(released)
            ver = self.host.verify if self.host is not None else None
            if ver:  # plan 167: the verify samples of these blocks end with their nodes
                for b in released:
                    ver.pop(b, None)
        self.counters["evictions"] += 1
        self.counters["evictions_leaf" if leaf else "evictions_ancestor"] += 1
        self.counters[CLASS_COUNTERS[cls]] += 1
        return released

    def evict_lru(self, pinned=()) -> bool:
        e = self.lru(pinned)
        if e is None:
            return False
        self.evict(e)
        return True

    def _path(self, node) -> DevPath:
        """The device nodes from the root (excluded) down to `node` (a view): a DevPath."""
        return DevPath(self, node.id, node.serial, node.depth // BLOCK)

    def entry_path(self, e) -> DevPath:
        """_path(e.node) of a live entry."""
        return DevPath(self, e.nid, e.nser, e.depth // BLOCK)

    def _nodes(self):
        root = self.root
        stack = [c for kids in root.children.values() for c in kids]
        while stack:
            n = stack.pop()
            yield n
            for kids in n.children.values():
                stack.extend(kids)

    # plan 114: _proactive_spill's node reads (pd_prefill_sched), as PrefixCache's
    def spill_candidates(self, host_min: int) -> list:
        ents = self.entries
        if not ents:
            return []
        c = self._core
        ids = array("q", [e.eid for e in ents])
        out = array("q", bytes(8 * len(ents)))
        c.lib.dv_untwinned_leaves(c.h, _addr(ids), len(ents), _addr(out))
        return [e for i, e in enumerate(ents) if out[i] == 1 and e.depth >= host_min]

    def twinned(self, e) -> bool:
        c = self._core
        rc = c.lib.dv_entry_node(c.h, e.eid, c.oa)
        if rc < 0:
            c.fail(rc, "twinned")
        return c.o[3] != -2

    def untwinned_walk(self, e, host_min: int) -> tuple:
        c = self._core
        anc = c.lib.dv_untwinned_walk(c.h, e.eid, host_min, c.oa)
        if anc < -1:
            c.fail(anc, "untwinned_walk")
        return (None if anc < 0 else self._ents[anc]), c.o[0], c.o[1]

    def reclaimable(self, pinned=()) -> list:
        if not self._counted:
            return self.reclaimable_scan(pinned)
        al = self.alloc
        key = (al.sole_version, self.version, tuple(id(e) for e in pinned))
        if self._recl is not None and self._recl[0] == key:
            return list(self._recl[1])
        out, refs, S = list(al.sole), al.refs, al.shards
        for b in self._pinned_blocks(pinned, "dv_pinned_blocks"):
            if refs.get(b) == 1:
                out[b % S] -= 1
        self._recl = (key, out)
        return list(out)

    def _pinned_blocks(self, pinned, fn: str) -> list:
        c = self._core
        ids = array("q", [e.eid if e.live else -1 for e in pinned])
        cap = max(16, sum(e.depth // BLOCK for e in pinned)) if fn == "dv_pinned_blocks" else self.n_nodes + 16
        out = array("q", bytes(8 * cap))
        k = getattr(c.lib, fn)(c.h, _addr(ids), len(ids), _addr(out), cap)
        if k < 0:
            c.fail(k, "reclaimable")
        return out[:k].tolist()

    def reclaimable_scan(self, pinned=()) -> list:
        shards = self.alloc.shards
        out = [0] * shards
        for b in self._pinned_blocks(pinned, "dv_unpinned_blocks"):
            if self.alloc.refcount(b) == 1:
                out[b % shards] += 1
        return out

    @property
    def cached_tokens(self) -> int:
        return self.n_nodes * BLOCK

    def stats(self) -> dict:
        ents = self.entries
        nb = self._nbelow(ents)
        leaves = sum(1 for i in range(len(ents)) if nb[i] == 1)
        cnt = self._core.counts()
        out = dict(entries=len(ents), leaves=leaves, ancestors=len(ents) - leaves,
                   near_entries=self.n_near, lineages=cnt[3], branches=cnt[1],
                   siblings=cnt[2], cached_tokens=cnt[0] * BLOCK, nodes=cnt[0],
                   max_entry_depth=max((e.depth for e in ents), default=0), **self.counters)
        if self.host is not None:
            out["host"] = self.host.stats()
        if self.relink is not None:  # plan 167
            out["relink"] = dict(self.relink, verify_open=len(self.host.verify or ()))
        return out

    def native_bytes(self) -> dict:
        """The native tier's memory (node slabs with their keys, child indexes, census maps, entry tables)."""
        return self._core.nbytes()


# ---------------------------------------------------------------------------------------------- dumps
def _py_dump(root, side: int) -> list:
    """A Python trie (prefix_cache.Node / HostNode) in tier_dump's preorder and format."""
    rows, stack = [], [root]
    while stack:
        x = stack.pop()
        e = x.entry
        if side == DEV:
            tw = x.host
            twin = (-1, -1) if tw is None else (-1 if x.parent is None or tw.dead else tw.hb, int(not tw.dead))
        else:
            twin = (len(x.children), 0)
        rows.append((x.depth, 0 if x.key is None else hash(x.key),
                     -1 if x.parent is None else (x.block if side == DEV else x.hb), x.n_below, x.n_children, x.ph,
                     -1 if e is None else e.seq) + twin)
        stack.extend(reversed([c for ks in x.children.values() for c in ks]))
    return rows


def _census_maps(cen) -> dict:
    return dict(newest=dict(sorted(cen.newest.items())), extra=dict(sorted(cen.extra.items())),
                eph=dict(sorted(cen.eph.items())), dup_units=list(cen.dup_units), dup_entries=cen.dup_entries)


def dump(tr) -> dict:
    """A PrefixCache (either backend) and its host tier: both tries in preorder and the census maps."""
    native = getattr(tr, "native", False)
    out = dict(dev=tr._core.dump(DEV, tr._core.dev_ents) if native else _py_dump(tr.root, DEV))
    h = tr.host
    if h is not None:
        out["host"] = tr._core.dump(HOST, tr._core.host_ents) if native else _py_dump(h.root, HOST)
        if h.census is not None:
            out["census"] = _census_maps(h.census)
    return out


# ---------------------------------------------------------------------------------------------- differential driver
class Mismatch(AssertionError):
    pass


def small_alloc(shards: int = 2, blocks_per_shard: int = 200, num_slots: int = 64):
    """A real state.Alloc over a minimal config (the block / refcount / trie counters and request API the tries and
    the driver use)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc

    ecfg = SimpleNamespace(kv_shards=shards, num_slots=num_slots, num_blocks=blocks_per_shard, snapshot_bank=0,
                           kv_sink=True, slots_per_request=1)
    return Alloc(ecfg, SimpleNamespace(eos_token_id=0, ngram_size=3), 0)


class RecIO:
    """An engine's host-tier API that records every call (host_spill pairs and state, host_free, census compares)."""

    def __init__(self, own=None):
        self.calls: list = []
        if own is not None:
            self.own = own

    def host_spill(self, group, pairs, state=None, defer=False):
        self.calls.append(("spill", group, [tuple(p) for p in pairs], None if state is None else tuple(state))
                          + (("defer",) if defer else ()))

    def host_free(self, group, hbs, hss):
        self.calls.append(("free", group, list(hbs), list(hss)))

    def host_census_compare(self, group, sid, pairs):
        self.calls.append(("cmp", group, sid, [tuple(p) for p in pairs]))


def _sig(x):
    """A comparable form of a tier result: entries as (kind, seq), containers element-wise."""
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (PC.Entry, NEntry)):
        return ("E", x.seq)
    if isinstance(x, (PC.HostEntry, NHostEntry)):
        return ("H", x.seq)
    if isinstance(x, (list, tuple)):
        return [_sig(v) for v in x]
    if isinstance(x, dict):
        return {k: _sig(v) for k, v in x.items()}
    raise TypeError(f"_sig: {type(x).__name__}")


def _ent_state(e) -> tuple:
    n = e.node
    return (e.seq, e.depth, e.slot, e.last_used, e.uses, e.near, e.branch, tuple(e.ngram_ctx), tuple(e.blocks),
            tuple(f.seq for f in e.turn), e.leaf, e.superseded, e.eviction_class, n.depth, n.n_below, n.ph, n.block)


def _hent_state(he) -> tuple:
    return (he.seq, he.depth, he.hs, he.last_used, he.uses, he.branch, tuple(he.ngram_ctx), he.nxt,
            None if he.src is None else he.src.seq, tuple(he.hbs), he.node.ph, he.shared, len(he.path))


def _alloc_state(al) -> tuple:
    return (tuple(al.free_counts()), tuple(al.sole), al.sole_version, len(al.refs), len(al.trie_held),
            sum(al.refs.values()))


def _alloc_full(al) -> tuple:
    return (sorted(al.refs.items()), sorted(al.trie_held), [list(f) for f in al._free], list(al.sole),
            al.sole_version)


ALLOC_CALLS = ("incref", "decref", "trie_hold", "trie_release")


def differential(seed: int, ops: int, lib=None, shards: int = 2, check_every: int = 1, census: bool = True,
                 prune: bool | None = None, log: bool | None = None, cap_units: int | None = None,
                 blocks_per_shard: int | None = None, relink: bool = False, defer: bool = False) -> dict:
    """Drive a Python PrefixCache + HostTier and the native pair in lockstep through `ops` seeded random
    scheduler-like operations (module docstring) and raise Mismatch on the first difference: the per-operation
    checks after every operation, the full structural dumps every `check_every` operations (0: only at the end)
    and at the end, then a complete drain of both. Every random choice is drawn once, before the two sides run.
    relink (plan 167): both tries relink (relink_on, a seeded verify period); each request's snapshots pass its own
    entries (agentx_scheduler's Seq.src: its device restore's, then its snapshots'). defer (plans 126 / 172): both
    tiers take the same seeded defer_causes (the P/D prefill scheduler's), so the io calls compare each spill's
    deferral flag (j784's native tier spilled without it). Returns counts of what was exercised."""
    lib = lib or load(fallback=False)
    rng = random.Random(seed)
    S = shards
    prune = rng.random() < 0.8 if prune is None else prune
    log = rng.random() < 0.8 if log is None else log
    st = rng.choice((2, 3, 4))
    cap = rng.randint(40, 90) if cap_units is None else cap_units
    host_min = rng.choice((64, 96, 128))
    krmd = rng.choice((96, 160, 256))
    keep_root = rng.random() < 0.7
    bps = rng.choice((24, 32, 48, 96)) if blocks_per_shard is None else blocks_per_shard
    max_reqs = rng.choice((2, 3, 5))
    own = rng.choice((0, 0, 1))
    T = [0.0]

    def clock() -> float:
        return T[0]

    sides = []
    for backend in ("py", "native"):
        al = small_alloc(shards, bps)
        calls = {name: [] for name in ALLOC_CALLS}
        for name in ALLOC_CALLS:
            fn = getattr(al, name)

            def wrapped(blocks, _fn=fn, _out=calls[name]):
                blocks = list(blocks)
                _out.append(blocks)
                return _fn(blocks)

            setattr(al, name, wrapped)
        io = RecIO(own=own)
        freed: list = []
        kw = dict(shards=S, cap_units=cap, state_units=st, host_min=host_min, prune=prune, keep_root=keep_root,
                  keep_root_min_depth=krmd)
        if backend == "py":
            h = PC.HostTier(0, io, backend="py", **kw)
            tr = PC.PrefixCache(0, al, freed.append, h, backend="py")
        else:
            h = NativeHostTier(0, io, lib=lib, **kw)
            tr = NativePrefixCache(0, al, freed.append, h)
        if log:
            tr.enable_log()
        if census:
            h.census_on(PC.StepClock(clock, every_s=0.0))
        sides.append(SimpleNamespace(al=al, calls=calls, io=io, freed=freed, h=h, tr=tr, reqs={}, memo=[], nslot=0))
    P, N = sides
    if relink:  # plan 167 (drawn only with it: the other runs keep their random sequence)
        vev = rng.choice((0, 1, 2, 3, 5))
        for side in sides:
            side.tr.relink_on(vev)
    if defer:  # plans 126 / 172 (drawn only with it, as relink)
        causes = rng.choice((frozenset(), frozenset(("proactive",)), frozenset(("proactive", "evict"))))
        for side in sides:
            side.h.defer_causes = causes
    if type(P.tr) is not PC.PrefixCache or type(P.h) is not PC.HostTier:
        raise Mismatch(f"the reference tiers are {type(P.tr).__name__} / {type(P.h).__name__}")
    words = 5
    alphabet = [[rng.randrange(0, 3) for _ in range(BLOCK)] for _ in range(words)]
    stems = [[rng.randrange(words) for _ in range(rng.randint(2, 12))] for _ in range(10)]
    seen: collections.Counter = collections.Counter()
    step = [0]
    rid = [0]

    def cmp(what, a, b):
        if a != b:
            raise Mismatch(f"seed {seed} op {seen['ops']}: {what}: python {a!r} != native {b!r}")

    def prompt() -> list:
        s = list(rng.choice(stems))
        r = rng.random()
        if r < 0.4:
            s = s[:rng.randint(1, len(s))] + [rng.randrange(words) for _ in range(rng.randint(0, 5))]
        elif r < 0.5:
            s = s[:rng.randint(1, len(s))]
        toks = [t for w in s for t in alphabet[w]]
        return toks + [rng.randrange(0, 3) for _ in range(rng.randint(1, 2 * BLOCK))]

    def state(what):
        for name in ALLOC_CALLS:
            cmp(f"{what}: allocator {name} calls", P.calls[name], N.calls[name])
            P.calls[name].clear()
            N.calls[name].clear()
        cmp(f"{what}: io calls", P.io.calls, N.io.calls)
        if defer:
            seen["deferred_spills"] += sum(c[0] == "spill" and c[-1] == "defer" for c in P.io.calls)
        P.io.calls.clear()
        N.io.calls.clear()
        cmp(f"{what}: freed slots", P.freed, N.freed)
        P.freed.clear()
        N.freed.clear()
        for k in ("version", "n_nodes", "n_branches", "n_siblings", "n_near", "counters", "_seq", "_log",
                  "_log_floor", "cached_tokens"):
            cmp(f"{what}: device {k}", getattr(P.tr, k), getattr(N.tr, k))
        for k in ("version", "n_nodes", "counters", "used", "peak_units", "cap_units", "_hs", "_seq", "_hb", "_log",
                  "_log_floor", "hold_restores"):
            cmp(f"{what}: host {k}", getattr(P.h, k), getattr(N.h, k))
        cmp(f"{what}: entries", [_ent_state(e) for e in P.tr.entries], [_ent_state(e) for e in N.tr.entries])
        cmp(f"{what}: host entries", [_hent_state(e) for e in P.h.entries], [_hent_state(e) for e in N.h.entries])
        for k in ("restoring", "exporting"):
            cmp(f"{what}: host {k}", _sig(getattr(P.h, k)), _sig(getattr(N.h, k)))
        cmp(f"{what}: allocator", _alloc_state(P.al), _alloc_state(N.al))
        cp, cn = P.h.census, N.h.census
        if cp is not None:
            for k in ("spills", "drops", "dup_spills", "cmp", "dup_units", "dup_entries"):
                cmp(f"{what}: census {k}", getattr(cp, k), getattr(cn, k))
        if relink:
            cmp(f"{what}: relink", P.tr.relink, N.tr.relink)
            cmp(f"{what}: relink verify", sorted(P.h.verify or ()), sorted(N.h.verify or ()))

    def full(what):
        seen["dumps"] += 1
        dp, dn = dump(P.tr), dump(N.tr)
        for k in dp:
            a, b = dp[k], dn.get(k)
            if a != b:
                if isinstance(a, list) and isinstance(b, list):
                    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    raise Mismatch(f"seed {seed} op {seen['ops']}: {what}: dump {k} differs at {i} ({len(a)} vs "
                                   f"{len(b)} nodes): {a[i:i + 1]} != {b[i:i + 1]}")
                raise Mismatch(f"seed {seed} op {seen['ops']}: {what}: dump {k}: {a!r} != {b!r}")
        cmp(f"{what}: stats", P.tr.stats(), N.tr.stats())
        cmp(f"{what}: allocator (full)", _alloc_full(P.al), _alloc_full(N.al))
        if P.h.census is not None:
            ra, rb = dict(P.h.census.row(force=True)), dict(N.h.census.row(force=True))
            ra.pop("t")
            rb.pop("t")
            cmp(f"{what}: census row", ra, rb)

    def lookup(p, kp, kn):
        """Every lookup of a prompt, compared (kp: block_keys; kn: the native side's keys)."""
        n = len(p)
        res = []
        for side, kk in ((P, kp), (N, kn)):
            tr, h = side.tr, side.h
            res.append((tr.match(p), tr.match_keys(n, kk), tr.match_path_keys(n, kk), tr.path_match(p),
                        tr.best_path_depth(p), tr.best_path_depth_keys(n, kk), h.match(p), h.path_match(p),
                        h.path_match_keys(n, kk), h.match_path_keys(p, kk), tr.best_depth(p), tr.match_depth(p),
                        tr.host_match(p), tr.host_path_match(p)))
        cmp("lookups", _sig(res[0]), _sig(res[1]))
        seen["lookups"] += 1
        return res

    def pick(k: int, n: int) -> list:
        return sorted(rng.sample(range(n), min(k, n))) if n else []

    def admit():
        """_try_admit: lookups, a host or device restore, the KV-block pressure loop (reclaimable, leaf victims
        with keep / protect, their spills), the request."""
        if len(P.reqs) >= max_reqs:
            release()
        p = prompt()
        kp = PC.block_keys(p)
        kn = NKeys(p) if rng.random() < 0.8 else PC.block_keys(p)
        res = lookup(p, kp, kn)
        use_host = res[0][6] is not None and rng.random() < 0.6 and (
            res[0][0] is None or res[0][6].depth > res[0][0].depth)
        prot_idx = pick(rng.randint(0, 3), len(P.h.entries))
        keep_idx = [i for i in range(len(P.tr.entries)) if rng.random() < 0.2]
        rid[0] += 1
        outs = []
        for side, r in ((P, res[0]), (N, res[1])):
            al, tr = side.al, side.tr
            ent, hent = (None, r[6]) if use_host else (r[0], None)
            have = len(ent.blocks) if ent is not None else 0
            need = al.blocks_needed(have, len(p))
            pinned = (ent,) if ent is not None else ()
            protect = {side.h.entries[i] for i in prot_idx}
            keepset = set(pinned) | {tr.entries[i] for i in keep_idx}
            out = [tr.reclaimable(pinned)]
            ok = all(f >= x for f, x in zip(al.free_counts(), need))
            if not ok and all(f + c >= x for f, c, x in zip(al.free_counts(), out[0], need)):
                while not all(f >= x for f, x in zip(al.free_counts(), need)):
                    v = tr.victim(keepset, leaves_only=True)
                    if v is None:
                        v = tr.victim(pinned, leaves_only=True)
                    if v is None:
                        break
                    out.append((_sig(v), tr.evict(v, keep=hent, protect=protect)))
                ok = all(f >= x for f, x in zip(al.free_counts(), need))
            side.ok, side.ent, side.hent = ok, ent, hent
            outs.append((ok, _sig(out)))
            seen["kv_evictions"] += (len(out) - 1) * (side is P)
        cmp("admission", outs[0], outs[1])
        if not P.ok:
            seen["no_room"] += 1
            return
        for side, kk in ((P, kp), (N, kn)):
            al, tr = side.al, side.tr
            r = al.new_request(rid[0])
            host_path = None
            if side.hent is not None:
                side.h.touch(side.hent, step[0])
                host_path = side.hent.path
            elif side.ent is not None:
                r.blocks = list(side.ent.blocks)
                al.incref(r.blocks)
                tr.touch(side.ent, step[0])
            al.ensure_blocks(r, len(p))
            d0 = side.hent.depth if side.hent is not None else side.ent.depth if side.ent is not None else 0
            side.reqs[rid[0]] = dict(r=r, p=p, keys=kk, host_path=host_path, turn=[], exp=[], d0=d0,
                                     src=[side.ent] if side.ent is not None else [])
        seen["admissions"] += 1
        seen["host_restores"] += use_host

    def snapshot():
        """_snapshot: a live request caches a prefix (find with or without keys, a duplicate marked branch, the
        state-pressure victim, insert with near / branch / host-path links) at a depth it computed: above the depth
        it restored (as the scheduler's chunk ends and branch points)."""
        if not P.reqs:
            return
        r_id = rng.choice(sorted(P.reqs))
        p = P.reqs[r_id]["p"]
        top = len(p) // BLOCK * BLOCK
        lo = P.reqs[r_id]["d0"] + BLOCK
        if top < lo:
            return
        d = rng.randrange(lo, top + 1, BLOCK)
        near, branch, keyed, pressure = (rng.random() < 0.3, rng.random() < 0.15, rng.random() < 0.7,
                                         rng.random() < 0.25)
        blind = rng.random() < 0.1  # insert without the caller's find (insert's own duplicate check)
        res = []
        for side in (P, N):
            rq, tr = side.reqs[r_id], side.tr
            keys = rq["keys"] if keyed else None
            dup = None if blind else tr.find(p, d, keys)
            if dup is not None:
                if branch:
                    dup.branch = True
                res.append(("dup", _sig(dup)))
                continue
            row = []
            if pressure:
                v = tr.victim()
                if v is not None:
                    row.append(("evict", _sig(v), tr.evict(v, protect=set(side.h.entries[:1]))))
            slot = side.nslot
            side.nslot += 1
            e = tr.insert(rq["r"].blocks, p, d, slot, p[d - 2:d], step[0], near=near, turn=rq["turn"],
                          host_path=rq["host_path"], branch=branch, keys=keys, relink=rq["src"] if relink else None)
            if relink and e is not None:
                rq["src"].append(e)
            row.append(("insert", _sig(e)))
            res.append(row)
        cmp("snapshot", res[0], res[1])
        seen["snapshots"] += 1

    def release():
        if not P.reqs:
            return
        r_id = rng.choice(sorted(P.reqs))
        for side in (P, N):
            rq = side.reqs.pop(r_id)
            for he in rq["exp"]:
                side.h.release_export(he)
            side.al.release(rq["r"])
        seen["releases"] += 1

    def proactive():
        """pd_prefill_sched._proactive_spill over the tries' methods."""
        no_drop = rng.random() < 0.7
        budget = rng.randint(4, 40)
        prot_idx = pick(rng.randint(0, 2), len(P.h.entries))
        skip_idx = [i for i in range(len(P.tr.entries)) if rng.random() < 0.15]
        out = []
        for side in (P, N):
            tr, h = side.tr, side.h
            cand = tr.spill_candidates(h.host_min)
            skip = {tr.entries[i] for i in skip_idx}
            leaves = sorted((e for e in cand if e not in skip), key=lambda e: (e.last_used, e.seq))
            hkeep = {h.entries[i] for i in prot_idx}
            used, stop, row = 0, False, []
            for e in leaves:
                if used >= budget or stop:
                    break
                while used < budget and not tr.twinned(e):
                    anc, steps, anc_steps = tr.untwinned_walk(e, h.host_min)
                    row.append((_sig(anc), steps, anc_steps))
                    if anc is None:
                        break
                    delta = steps - anc_steps + 1
                    if delta <= 0 or used + delta > budget:
                        break
                    b0 = h.counters["host_spilled_blocks"]
                    he = h.spill(tr.entry_path(anc), anc, protect=hkeep, cause="proactive", no_drop=no_drop)
                    row.append(_sig(he))
                    if he is None:
                        stop = no_drop
                        break
                    used += max(delta, h.counters["host_spilled_blocks"] - b0)
            out.append((_sig(cand), row, used))
        cmp("proactive", out[0], out[1])
        seen["proactive"] += 1

    def spill_direct():
        if not P.tr.entries:
            return
        i = rng.randrange(len(P.tr.entries))
        no_drop = rng.random() < 0.5
        keep_i = rng.randrange(len(P.h.entries)) if P.h.entries and rng.random() < 0.3 else None
        cause = "proactive" if rng.random() < 0.8 else "evict"
        if cause == "evict":
            no_drop = False
        out = []
        for side in (P, N):
            e = side.tr.entries[i]
            keep = side.h.entries[keep_i] if keep_i is not None else None
            out.append(_sig(side.h.spill(side.tr._path(e.node), e, keep=keep, cause=cause, no_drop=no_drop)))
        cmp("spill", out[0], out[1])
        seen["spills_direct"] += 1

    def host_drop():
        if not P.h.entries:
            return
        if rng.random() < 0.5:
            prot_idx = pick(rng.randint(0, 3), len(P.h.entries))
            keep_i = rng.randrange(len(P.h.entries)) if rng.random() < 0.3 else None
            out = []
            for side in (P, N):
                protect = {side.h.entries[i] for i in prot_idx}
                keep = side.h.entries[keep_i] if keep_i is not None else None
                v = side.h.victim(keep, protect)
                out.append(_sig(v))
                if v is not None:
                    side.h.drop(v, "cap")
            cmp("host victim", out[0], out[1])
        else:  # an entry, often one on a live request's restore path (the path's nodes may die)
            on_path = {id(n) for r in sorted(P.reqs) for n in (P.reqs[r]["host_path"] or ())}
            srcs = [i for i, x in enumerate(P.h.entries) if id(x.node) in on_path]
            i = rng.choice(srcs) if srcs and rng.random() < 0.7 else rng.randrange(len(P.h.entries))
            he = P.h.entries[i]
            if any(he is x for x in P.h.restoring) or any(he is x for x in P.h.exporting):
                return
            for side in (P, N):
                side.h.drop(side.h.entries[i], "other")
        seen["host_drops"] += 1

    def evict_one():
        if not P.tr.entries:
            return
        leaves_only = rng.random() < 0.5
        pin_idx = [i for i in range(len(P.tr.entries)) if rng.random() < 0.2]
        prot_idx = pick(rng.randint(0, 2), len(P.h.entries))
        keep_i = rng.randrange(len(P.h.entries)) if P.h.entries and rng.random() < 0.3 else None
        out = []
        for side in (P, N):
            pinned = {side.tr.entries[i] for i in pin_idx}
            v = side.tr.victim(pinned, leaves_only=leaves_only)
            lru = side.tr.lru(tuple(pinned))
            if v is None:
                out.append((None, _sig(lru)))
                continue
            keep = side.h.entries[keep_i] if keep_i is not None else None
            protect = {side.h.entries[i] for i in prot_idx}
            out.append((_sig(v), _sig(lru), side.tr.evict(v, keep=keep, protect=protect)))
        cmp("evict", out[0], out[1])
        seen["evictions"] += 1

    def set_cap():
        new = max(st + 1, cap + rng.randint(-60, 10))
        out = []
        for side in (P, N):
            side.h.release_restores()  # a record boundary: the step's restores are issued
            out.append(side.h.set_cap(new))
        cmp("set_cap", out[0], out[1])
        seen["set_cap"] += 1

    def restores_hold():
        v = rng.random() < 0.5
        for side in (P, N):
            side.h.release_restores()
            side.h.hold_restores = v
        seen["holds"] += 1

    def export():
        """Plan 96: an export of a host-restored request holds export_hold_of(path, alive_prefix(path))."""
        cands = [r for r in sorted(P.reqs) if P.reqs[r]["host_path"]]
        if not cands:
            return
        r_id = rng.choice(cands)
        lo = rng.randrange(0, 3)
        out = []
        for side in (P, N):
            rq = side.reqs[r_id]
            path = rq["host_path"]
            k = side.h.alive_prefix(path)
            hold = side.h.export_hold_of(path, k)
            hbs = side.h.path_hbs(path, min(lo, k), k)
            if hold is not None:
                side.h.hold_export(hold)
                rq["exp"].append(hold)
            out.append((k, _sig(hold), hbs, len(path)))
        cmp("export", out[0], out[1])
        seen["exports"] += 1
        seen["exports_short"] += out[0][0] < out[0][3]

    def move():
        if not P.tr.entries:
            return
        i = rng.randrange(len(P.tr.entries))
        for side in (P, N):
            side.tr.move(side.tr.entries[i], 1000 + seen["moves"])
        seen["moves"] += 1

    def recl():
        pin_idx = [i for i in range(len(P.tr.entries)) if rng.random() < 0.3]
        out = []
        for side in (P, N):
            pinned = tuple(side.tr.entries[i] for i in pin_idx)
            out.append((side.tr.reclaimable(pinned), side.tr.reclaimable(pinned), side.tr.reclaimable_scan(pinned)))
        cmp("reclaimable", out[0], out[1])
        seen["reclaimable"] += 1

    def memo():
        """The scheduler's memoized lookups: stale / rematch (with and without keys) / host rematch."""
        p = prompt()
        kp, kn = PC.block_keys(p), NKeys(p)
        hs_ = PC.prefix_hashes(p)
        cmp("phashes", hs_, kn.phashes())
        cmp("phashes keys", PC.prefix_hashes_keys(kp), PC.prefix_hashes_keys(kn))
        PC.check_ph(p, hs_, kn)
        for side, kk in ((P, kp), (N, kn)):
            side.memo.append([p, hs_, kk, side.tr.version, side.tr.match(p), side.h.version, side.h.match(p)])
        if len(P.memo) > 12:
            i = rng.randrange(len(P.memo))
            P.memo.pop(i)
            N.memo.pop(i)
        out = []
        for side in (P, N):
            row = []
            for q, hq, kq, v, prev, hv, hprev in side.memo:
                if side.tr._log is not None:
                    row.append(side.tr.stale(len(q), hq, v, prev))
                    row.append(_sig(side.tr.rematch(q, hq, v, prev)))
                    row.append(_sig(side.tr.rematch(q, hq, v, prev, keys=kq)))
                row.append(_sig(side.h.rematch(q, hq, hv, hprev)))
                row.append(_sig(side.h.rematch(q, hq, hv, hprev, keys=kq)))
            out.append(row)
        cmp("memo", out[0], out[1])
        refresh = [i for i in range(len(P.memo)) if rng.random() < 0.3]
        for side in (P, N):
            for i in refresh:
                m = side.memo[i]
                m[3], m[4], m[5], m[6] = side.tr.version, side.tr.match(m[0]), side.h.version, side.h.match(m[0])
        seen["memo"] += 1

    table = [(admit, 24), (snapshot, 26), (release, 6), (proactive, 8), (spill_direct, 5), (host_drop, 5),
             (evict_one, 8), (set_cap, 2), (restores_hold, 3), (export, 4), (move, 2), (recl, 3), (memo, 5)]
    fns = [f for f, w in table for _ in range(w)]
    for i in range(ops):
        seen["ops"] += 1
        step[0] += 1
        T[0] += rng.choice((0.1, 0.5, 2.0, 30.0))
        if census:
            P.h.census.clock.mark(step[0])
            N.h.census.clock.mark(step[0])
        f = rng.choice(fns)
        f()
        state(f.__name__)
        if check_every and (i + 1) % check_every == 0:
            full(f"{f.__name__} (dump)")
    full("end")
    for r_id in sorted(P.reqs):
        for side in (P, N):
            rq = side.reqs[r_id]
            for he in rq["exp"]:
                side.h.release_export(he)
            side.al.release(rq["r"])
    for side in (P, N):
        side.reqs.clear()
        side.h.release_restores()
        side.h.hold_restores = False
    while True:  # drain both tiers completely: every eviction spills, then every host entry goes
        a, b = P.tr.victim(), N.tr.victim()
        cmp("drain victim", _sig(a), _sig(b))
        if a is None:
            break
        cmp("drain evict", P.tr.evict(a), N.tr.evict(b))
        state("drain evict")
    while True:
        a, b = P.h.victim(), N.h.victim()
        cmp("drain host victim", _sig(a), _sig(b))
        if a is None:
            break
        P.h.drop(a, "cap")
        N.h.drop(b, "cap")
        state("drain drop")
    full("drained")
    cnt = N.tr._core.counts()
    if cnt[0] or cnt[4] or N.al.refs or cnt[7] - cnt[9] != 1 or cnt[8] - cnt[10] != 1:
        raise Mismatch(f"seed {seed}: the drained native tier holds nodes or blocks: {cnt.tolist()} "
                       f"refs {len(N.al.refs)}")
    c, cd = N.h.counters, N.tr.counters
    seen.update(inserts=cd["inserts"], duplicates=cd["insert_duplicates"], host_spills=c["host_spills"],
                refreshes=c["host_refreshes"], dedup_blocks=c["host_dedup_blocks"], pruned=c["host_state_pruned"],
                prune_kept=c["host_state_prune_kept"], nodrop_replaced=c["host_nodrop_replaced"],
                nodrop_prune_kept=c["host_nodrop_prune_kept"], skips_budget=c["host_spill_skips_budget"],
                skips_nodrop=c["host_spill_skips_nodrop"], pinned_host=c["host_pinned_evictions"])
    if N.h.census is not None:
        seen.update(census_dup_spills=N.h.census.dup_spills, census_samples=N.h.census.cmp["samples"])
    if relink:
        seen.update({f"relink_{k}": v for k, v in N.tr.relink.items()})
    return dict(seen)


def self_test(lib, ops: int | None = None, seeds=None, relink_seeds=None) -> dict:
    """The start-up self-test (module docstring): raises NativeTrieError on any difference. seeds: (seed, shards);
    relink_seeds: (seed, shards) run with the relink (default: SELFTEST_RELINK_SEEDS under FLASHNEXT_HOST_RELINK=1)."""
    ops = SELFTEST_OPS if ops is None else ops
    seeds = SELFTEST_SEEDS if seeds is None else seeds
    if relink_seeds is None:
        relink_seeds = SELFTEST_RELINK_SEEDS if PC.host_relink_of() else ()
    t0 = time.perf_counter()
    agg: dict = {}
    try:
        for seed, shards, rl in [(a, b, False) for a, b in seeds] + [(a, b, True) for a, b in relink_seeds]:
            for k, v in differential(seed, ops, lib=lib, shards=shards, check_every=SELFTEST_CHECK_EVERY,
                                     relink=rl).items():
                agg[k] = agg.get(k, 0) + v
    except Mismatch as e:
        raise NativeTrieError(f"{NT.NATIVE_ENV}: tier self-test mismatch (python vs native): {e}") from e
    except Exception as e:  # noqa: BLE001 - any failure of the native side must stop the rank
        raise NativeTrieError(f"{NT.NATIVE_ENV}: tier self-test failed: {type(e).__name__}: {e}") from e
    if relink_seeds:
        agg["relink_seeds"] = len(relink_seeds)
    return dict(ok=True, seeds=len(seeds), s=round(time.perf_counter() - t0, 3), **agg)


if __name__ == "__main__":  # python -m ...native_tier: build, load and self-test here
    try:
        load(log=print, fallback=False)
    except NativeTrieError as e:
        print(f"NATIVE_TIER_FAIL {e}", file=sys.stderr)
        sys.exit(1)
    print("NATIVE_TIER_OK", json.dumps(info(), sort_keys=True), flush=True)
