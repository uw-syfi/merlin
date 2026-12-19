"""Plan 114 stage 1: an exact native twin of the decode pool's retention trie (pd_decode_sched.RetentionTrie).

Opt-in: FLASHNEXT_NATIVE_TRIE=dec (default off; "tier", stage 3: the prefill pools' prefix caches and host tiers,
service/native_tier.py; "dec,tier": both). With "dec", RetentionTrie(alloc) constructs `NativeRetentionTrie(alloc)`
instead (every decode rank's 8 tries, the tests' tries): the nodes, the child
index and the eviction heap live in service/native/trie.cpp, compiled at start-up (g++ -O3 -shared -fPIC -std=c++17,
the image's compiler) into a build directory and loaded with ctypes.CDLL, which releases the GIL during every call.
Only integers and uint32 buffers cross the boundary; a request's prompt is converted once (array('I'), DSeq.u32).

What stays in Python, verbatim from RetentionTrie: the allocator (state.Alloc: trie_hold / trie_release / incref /
decref, the sole-reference counters and the duplicate-block fallback), the counters, the pinned-per-shard counts, the
reclaimable() cache and its refcount test, the victim policy's key (hinted, last, depth, block, gen; it ignores
refcounts, as today). Every decision is the Python twin's, bit for bit:
- matching walks the same 32-token keys (a native child index probe is verified on all 32 tokens and the parent id);
- the eviction heap holds the same lazy entries with the same total order and validity test, so victims come in the
  same order; node ids come from a LIFO free list (the same op sequence gives the same ids on every rank); no hash
  table is iterated and no pointer is compared;
- the admission loop (PDDecodeScheduler._try_admit) evicts in batches of exactly its remaining block deficit
  (`evict_lru`): one eviction frees at most one block, so the request cannot fit before that many evictions, and the
  batch is the loop's own victim sequence.

Start-up (`load`: decode ranks, pd_rank.serve_pd, before the warm-up; the job driver's gate, `gate_main`):
- a host that cannot build or load the library (NativeBuildError: no compiler, a failed compile, a build directory
  that cannot be created or written, a failed dlopen) falls back: one log line, and every RetentionTrie of the process
  is the Python one, the same decisions (`fallback()` says why; the gate prints NATIVE_TRIE_FALLBACK);
- an ABI mismatch or a self-test mismatch raises NativeTrieError: a bug, never hidden (the rank does not serve).
A NativeRetentionTrie built without a library (lib=None) loads it strictly: any failure raises.

Start-up self-test (`self_test`, on whenever the flag is on, ~1.5 s): `differential` drives a Python RetentionTrie and
a NativeRetentionTrie over two identical real allocators through seeded random announce / admit (pin, affordable,
the admission eviction loop, the shared prefix, unpin) / finish (insert, release) / cancel / hint / unhint / victim /
evict / reclaimable / duplicate-block-insert sequences on a small alphabet of 32-token words (shared keys under many
parents, sibling lists, prompts whose lengths are not multiples of 32), and compares after every operation the return
values, the allocator call log (every incref / decref / trie_hold / trie_release with its blocks, in order), counters,
pinned counts, versions and the allocators' state, and the full structural dumps (every node in preorder with key,
block, pins, hints, last, gen and child count; the heap's entries; the leaf count; the allocators' refcounts, trie-held
set and free lists in order). service/tests/test_native_trie.py runs the same driver over many seeds.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from array import array
from pathlib import Path
from types import SimpleNamespace

from .prefix_cache import BLOCK
from .protocol import kv_diag_enabled

NATIVE_ENV = "FLASHNEXT_NATIVE_TRIE"  # comma-separated stages: "dec" (stage 1), "tier" (stage 3); "" / "0": none
NATIVE_DIR_ENV = "FLASHNEXT_NATIVE_DIR"  # the build directory (default: <tmp>/flashnext-native-<uid>)
STAGES = ("dec", "tier")  # built so far: the decode retention trie (here), the prefill tier (native_tier)
SRC = Path(__file__).resolve().parent / "native" / "trie.cpp"
CXXFLAGS = ("-O3", "-shared", "-fPIC", "-std=c++17")
ABI_VERSION = 2
SELFTEST_SEEDS = (1, 5)  # each reaches every mechanism (test_native_trie.test_self_test_report checks it)
SELFTEST_OPS = 1500
SELFTEST_CHECK_EVERY = 1  # full structural dumps after every operation (~1.5 s for both seeds on a busy host)

E_STALE, E_ASSERT, E_ARG, E_NOMEM = -1, -2, -3, -4
_ERR = {E_STALE: "a path or node that is no longer in the trie", E_ASSERT: "the Python twin's assertion fails",
        E_ARG: "bad argument", E_NOMEM: "out of memory"}
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1


class NativeTrieError(RuntimeError):
    """The native trie cannot be used: an ABI or self-test mismatch (a bug: the rank must not serve), or a
    NativeBuildError."""


class NativeBuildError(NativeTrieError):
    """This host cannot build or load the library: no compiler, a failed compile, a build directory that cannot be
    created or written, a failed dlopen. load() falls back to the Python tries on it (the same decisions)."""


def native_stages(env=None) -> frozenset:
    raw = (os.environ if env is None else env).get(NATIVE_ENV, "").strip().lower()
    if raw in ("", "0", "off", "none", "false", "no"):
        return frozenset()
    stages = frozenset(s.strip() for s in raw.split(",") if s.strip())
    unknown = stages - set(STAGES)
    if unknown:
        raise ValueError(f"{NATIVE_ENV}={raw!r}: unknown stage(s) {sorted(unknown)}; expected a subset of {STAGES}")
    return stages


def decode_native(env=None) -> bool:
    """FLASHNEXT_NATIVE_TRIE includes "dec" and this process did not fall back (load): every RetentionTrie is the
    native twin."""
    return "dec" in native_stages(env) and _FALLBACK is None


def u32(tokens) -> array:
    """A token list as the native tries' uint32 buffer (raises OverflowError for an id outside [0, 2^32))."""
    if isinstance(tokens, array) and tokens.typecode == "I":
        return tokens
    return array("I", tokens)


# ---------------------------------------------------------------------------------------------- build and load
def _compiler() -> tuple[str, str]:
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if not cxx:
        raise NativeBuildError(f"{NATIVE_ENV}: no C++ compiler (g++ on PATH, or $CXX); PATH={os.environ.get('PATH')}")
    try:
        r = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        raise NativeBuildError(f"{NATIVE_ENV}: {cxx} --version failed: {e}") from e
    if r.returncode != 0:
        raise NativeBuildError(f"{NATIVE_ENV}: {cxx} --version exited {r.returncode}: {r.stderr.strip()[-500:]}")
    return cxx, (r.stdout.splitlines() or [""])[0].strip()


def build_dir() -> Path:
    d = os.environ.get(NATIVE_DIR_ENV) or os.path.join(tempfile.gettempdir(), f"flashnext-native-{os.getuid()}")
    return Path(d)


def build(src: Path | None = None, out_dir: Path | None = None, name: str = "trie", deps=()) -> dict:
    """Compile src (default: native/trie.cpp) into out_dir (default: build_dir()) as <name>-<tag>.so, once per
    source, the headers it includes (`deps`: their bytes are part of the tag), flags and compiler: one process per
    host builds under flock, the others wait and load the same file. Returns the build record (path, sha256,
    compiler, seconds). NativeBuildError when this host cannot build it (no compiler, a failed compile, a build
    directory that cannot be created or written); NativeTrieError when the source or a header is missing."""
    t0 = time.perf_counter()
    src = Path(src) if src is not None else SRC
    if not src.is_file():
        raise NativeTrieError(f"{NATIVE_ENV}: native source {src} is missing")
    code = src.read_bytes()
    for dep in deps:
        if not Path(dep).is_file():
            raise NativeTrieError(f"{NATIVE_ENV}: native header {dep} is missing")
        code += Path(dep).read_bytes()
    cxx, version = _compiler()
    tag = hashlib.sha256(code + "\0".join(CXXFLAGS + (version,)).encode()).hexdigest()[:20]
    d = out_dir or build_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise NativeBuildError(f"{NATIVE_ENV}: cannot create the build directory {d}: {e}") from e
    so = d / f"{name}-{tag}.so"
    built = False
    if not so.is_file():
        try:
            lk = open(d / f"{name}-{tag}.lock", "w")
        except OSError as e:
            raise NativeBuildError(f"{NATIVE_ENV}: cannot write in the build directory {d}: {e}") from e
        with lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not so.is_file():
                tmp = d / f"{name}-{tag}.{os.getpid()}.{threading.get_ident()}.tmp.so"
                cmd = [cxx, *CXXFLAGS, "-o", str(tmp), str(src)]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(d))
                except (OSError, subprocess.SubprocessError) as e:
                    raise NativeBuildError(f"{NATIVE_ENV}: {' '.join(cmd)} failed to run: {e}") from e
                if r.returncode != 0:
                    tmp.unlink(missing_ok=True)
                    raise NativeBuildError(f"{NATIVE_ENV}: {' '.join(cmd)} exited {r.returncode}:\n"
                                           f"{(r.stderr or r.stdout)[-4000:]}")
                try:
                    os.replace(tmp, so)
                except OSError as e:
                    raise NativeBuildError(f"{NATIVE_ENV}: cannot write {so}: {e}") from e
                built = True
    return dict(path=str(so), sha256=hashlib.sha256(code).hexdigest(), tag=tag, compiler=cxx, version=version,
                flags=" ".join(CXXFLAGS), built=built, s=round(time.perf_counter() - t0, 3))


_P = ctypes.c_void_p
_I = ctypes.c_int64
_U = ctypes.c_uint32
_SIGS = dict(
    rt_abi_version=([], _I), rt_new=([_I], _P), rt_free=([_P], None),
    rt_match=([_P, _P, _I, _P, _P], _I), rt_insert=([_P, _P, _P, _I, _I, _P], _I),
    rt_pin=([_P, _P, _P, _I, _I, _P, _P], _I), rt_unpin=([_P, _P, _P, _I, _P, _P], _I),
    rt_hint=([_P, _P, _P, _I], _I), rt_unhint=([_P, _P, _P, _I], _I), rt_affordable=([_P, _P, _P, _I, _P], _I),
    rt_victim=([_P, _P], _I), rt_evict=([_P, _U, _U, _P], _I), rt_evict_lru=([_P, _I, _P, _P], _I),
    rt_blocks=([_P, _I, _P, _I], _I),
    rt_node=([_P, _U, _U, _P], _I), rt_children=([_P, _U, _U, _P, _P, _I], _I), rt_key=([_P, _U, _U, _P], _I),
    rt_leaves=([_P, _P, _P, _I], _I), rt_path_blocks=([_P, _P, _P, _I, _P], _I), rt_dump=([_P, _P, _P, _I], _I),
    rt_heap=([_P, _P, _I], _I), rt_info=([_P, _P], None))

_LOCK = threading.Lock()
_LIB = None
_INFO: dict | None = None
_FALLBACK: dict | None = None  # load(): why this process serves the Python tries (None: it does not)


def one_line(e: BaseException, n: int = 500) -> str:
    """An error as one log line: its text with every run of whitespace (a compiler's output too) as one space."""
    s = " ".join(str(e).split())
    return s if len(s) <= n else s[:n] + " ..."


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _bind(path: str):
    try:
        lib = ctypes.CDLL(path)  # CDLL (not PyDLL): the GIL is released during every call
    except OSError as e:
        raise NativeBuildError(f"{NATIVE_ENV}: cannot load {path}: {e}") from e
    for name, (args, res) in _SIGS.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    v = lib.rt_abi_version()
    if v != ABI_VERSION:
        raise NativeTrieError(f"{NATIVE_ENV}: {path} has ABI {v}, this module needs {ABI_VERSION}")
    return lib


def load(log=None, self_test_ops: int | None = None, fallback: bool = True) -> object | None:
    """The process's native library: built, loaded and self-tested once. When this host cannot build or load it
    (NativeBuildError), the process falls back for good: one log line (`log`, else stderr), None returned,
    decode_native() False, every RetentionTrie the Python one (the same decisions); fallback=False raises instead. An
    ABI or self-test mismatch raises NativeTrieError (a bug: the rank must not serve)."""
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
            (log or _stderr)(f"native trie: FALLBACK to the Python tries (the same decisions): {one_line(e)}")
            return None
        except NativeTrieError:
            raise
        except Exception as e:  # noqa: BLE001 - anything else is a bug: the rank must not serve
            raise NativeTrieError(f"{NATIVE_ENV}: build / load failed: {type(e).__name__}: {e}") from e
        rep = self_test(lib, ops=self_test_ops)
        _INFO = dict(rec, self_test=rep)
        _LIB = lib
        if log is not None:
            log(f"native trie: {rec['path']} ({rec['version']}; {'built' if rec['built'] else 'cached'} in "
                f"{rec['s']} s); self-test passed: {rep}")
        return lib


def info() -> dict | None:
    """The loaded library's build record and self-test report (None before load() and after a fallback)."""
    return None if _INFO is None else dict(_INFO)


def fallback() -> dict | None:
    """Why this process serves the Python tries (load() fell back: backend, reason, seconds), else None."""
    return None if _FALLBACK is None else dict(_FALLBACK)


# ---------------------------------------------------------------------------------------------- paths and views
def _addr(a: array) -> int:
    return a.buffer_info()[0]


class NPath:
    """A path of a NativeRetentionTrie (what RetentionTrie returns as a list of nodes): node ids and their serials.
    len / bool / [i] (a node view) / slices (a prefix path) / iteration / == (another path, or a list of views)."""

    __slots__ = ("tr", "ids", "ser")

    def __init__(self, tr, ids: array, ser: array):
        self.tr, self.ids, self.ser = tr, ids, ser

    def __len__(self) -> int:
        return len(self.ids)

    def __bool__(self) -> bool:
        return len(self.ids) > 0

    def __getitem__(self, i):
        if isinstance(i, slice):
            return NPath(self.tr, self.ids[i], self.ser[i])
        return self.tr._view(self.ids[i], self.ser[i])

    def __iter__(self):
        v = self.tr._view
        for i, s in zip(self.ids, self.ser):
            yield v(i, s)

    def __eq__(self, other):
        if isinstance(other, NPath):
            return self.tr is other.tr and self.ids == other.ids and self.ser == other.ser
        if isinstance(other, (list, tuple)):
            return len(other) == len(self) and all(a is b for a, b in zip(self, other))
        return NotImplemented

    __hash__ = None

    def __repr__(self) -> str:
        return f"NPath(len={len(self)}, depth={len(self) * BLOCK})"


class NodeView:
    """One node of a NativeRetentionTrie, with the attributes RetentionTrie's _Node has (key, block, parent, children,
    pins, last, depth, hints, gen). Views are cached per live node (weakly), so a node seen twice is the same object.
    An evicted node reads parent None, gen -1, no children (as an evicted _Node)."""

    __slots__ = ("_tr", "id", "serial", "block", "depth", "_last", "__weakref__")

    def __init__(self, tr, nid: int, serial: int, block, depth: int, last: int):
        self._tr, self.id, self.serial, self.block, self.depth, self._last = tr, nid, serial, block, depth, last

    def _node(self):
        tr = self._tr
        if tr._lib.rt_node(tr._h, self.id, self.serial, tr._o64) != 1:
            return None
        o = tr._o64
        self._last = o[6]
        return o

    @property
    def alive(self) -> bool:
        return self._node() is not None

    @property
    def pins(self) -> int:
        o = self._node()
        return 0 if o is None else o[4]

    @property
    def hints(self) -> int:
        o = self._node()
        return 0 if o is None else o[5]

    @property
    def last(self) -> int:
        self._node()
        return self._last

    @property
    def gen(self) -> int:
        o = self._node()
        return -1 if o is None else o[7]

    @property
    def parent(self):
        o = self._node()
        if o is None or o[0] < 0:
            return None
        return self._tr._view(o[0], o[1])

    @property
    def children(self) -> dict:
        tr = self._tr
        if self._node() is None:
            return {}
        n = tr._children(self.id, self.serial)
        return {tr._view(i, s).key: tr._view(i, s) for i, s in n}

    @property
    def key(self):
        if self.id == 0:
            return None
        tr = self._tr
        out = array("I", bytes(4 * BLOCK))
        if tr._lib.rt_key(tr._h, self.id, self.serial, _addr(out)) < 0:
            return None
        return tuple(out)

    def __repr__(self) -> str:
        return f"NodeView(id={self.id}, serial={self.serial}, depth={self.depth}, block={self.block})"


class NativeRetentionTrie:
    """RetentionTrie's API over service/native/trie.cpp (pd_decode_sched.RetentionTrie documents the semantics). The
    extra method evict_lru(k) is the admission loop's batch (k rounds of victim + evict)."""

    backend = "native"

    def __init__(self, alloc, lib=None):
        self._lib = lib = lib or load(fallback=False)
        self.alloc = alloc
        S = alloc.shards
        self._h = lib.rt_new(S)
        if not self._h:
            raise NativeTrieError(f"{NATIVE_ENV}: rt_new({S}) failed")
        self.n_nodes = 0
        self.version = 0
        self.pinned = [0] * S
        self._pin_version = 0
        self._fast_reclaim = hasattr(alloc, "trie_hold") and getattr(alloc, "counted_trie", None) is None
        if self._fast_reclaim:
            alloc.counted_trie = self
        self._reclaim_cache = None
        self.counters = dict(inserts=0, inserted_blocks=0, evictions=0, matches=0, matched_tokens=0,
                             hinted_evictions=0)
        self.diag = kv_diag_enabled()
        if self.diag:
            self.counters.update(evicted_shared=0, evicted_idle=0)
        self._views = weakref.WeakValueDictionary()
        self._o64 = (ctypes.c_int64 * 16)()
        self._p64 = (ctypes.c_int64 * S)()
        self._d64 = (ctypes.c_int64 * 1)()
        self._b64 = (ctypes.c_int64 * S)()
        self._u1 = (ctypes.c_uint32 * 1)()
        self._ids = array("I")
        self._ser = array("I")
        self.root = NodeView(self, 0, 0, None, 0, 0)

    def __del__(self):
        h, lib = getattr(self, "_h", None), getattr(self, "_lib", None)
        if h and lib is not None:
            try:
                lib.rt_free(h)
            except Exception:  # noqa: BLE001 - interpreter shutdown
                pass
            self._h = None

    # ------------------------------------------------------------------------------------------ internals
    def _err(self, rc: int, op: str):
        if rc == E_ASSERT:
            raise AssertionError(f"native retention trie: {op}: {_ERR[rc]}")
        raise NativeTrieError(f"native retention trie: {op}: {_ERR.get(rc, rc)}")

    def _scratch(self, n: int):
        if len(self._ids) < n:
            grow = max(n, 2 * len(self._ids), 1024)
            self._ids = array("I", bytes(4 * grow))
            self._ser = array("I", bytes(4 * grow))
        return self._ids, self._ser

    def _view(self, nid: int, serial: int):
        if nid == 0:
            return self.root
        v = self._views.get(nid)
        if v is not None and v.serial == serial:
            return v
        o = self._o64
        if self._lib.rt_node(self._h, nid, serial, o) != 1:
            return NodeView(self, nid, serial, None, 0, 0)  # an evicted node
        v = NodeView(self, nid, serial, o[2], o[3], o[6])
        self._views[nid] = v
        return v

    def _path(self, path):
        if isinstance(path, NPath):
            if path.tr is not self:
                raise NativeTrieError("native retention trie: a path of another trie")
            return path.ids, path.ser
        ids = array("I", [nd.id for nd in path])
        return ids, array("I", [nd.serial for nd in path])

    def _children(self, nid: int, serial: int) -> list:
        cap = 64
        while True:
            ids, ser = array("I", bytes(4 * cap)), array("I", bytes(4 * cap))
            n = self._lib.rt_children(self._h, nid, serial, _addr(ids), _addr(ser), cap)
            if n == E_ARG:
                cap *= 4
                continue
            if n < 0:
                self._err(n, "children")
            return list(zip(ids[:n], ser[:n]))

    def _blocks(self, which: int) -> array:
        cap = sum(self.pinned) if which == 2 else self.n_nodes  # exact (2, 0) or an upper bound (1)
        out = array("I", bytes(4 * cap)) if cap else array("I")
        n = self._lib.rt_blocks(self._h, which, _addr(out) if cap else None, cap)
        if n < 0:
            self._err(n, "blocks")
        return out if n == cap else out[:n]

    def node_blocks(self) -> array:
        """Every retained node's block (node id order)."""
        return self._blocks(0)

    # ------------------------------------------------------------------------------------------ RetentionTrie API
    def match(self, tokens, keys: list | None = None) -> NPath:
        """The path of the deepest retained prefix of tokens with depth < len(tokens). keys (the Python twin's shared
        block-tuple cache) is unused: pass the request's uint32 buffer (u32) to every chip's match instead."""
        n = len(tokens)
        nb = (n - 1) // BLOCK if n else 0
        if nb <= 0:
            return NPath(self, array("I"), array("I"))
        t = tokens if isinstance(tokens, array) and tokens.typecode == "I" else u32(tokens[:nb * BLOCK])
        ids, ser = self._scratch(nb)
        k = self._lib.rt_match(self._h, _addr(t), nb, _addr(ids), _addr(ser))
        return NPath(self, ids[:k], ser[:k])

    def path_blocks(self, path) -> list:
        """[nd.block for nd in path]."""
        ids, ser = self._path(path)
        n = len(ids)
        if not n:
            return []
        out = array("I", bytes(4 * n))
        rc = self._lib.rt_path_blocks(self._h, _addr(ids), _addr(ser), n, _addr(out))
        if rc < 0:
            self._err(rc, "path_blocks")
        return out.tolist()

    def pin(self, path, step: int) -> None:
        ids, ser = self._path(path)
        n = len(ids)
        if not n:
            return
        if not _I64_MIN <= step <= _I64_MAX:
            raise OverflowError(f"step {step} outside int64")
        trans = self._lib.rt_pin(self._h, _addr(ids), _addr(ser), n, step, self._p64, self._d64)
        if trans < 0:
            self._err(trans, "pin")
        self.pinned[:] = self._p64[:len(self.pinned)]
        self._pin_version += trans
        self.counters["matches"] += 1
        self.counters["matched_tokens"] += self._d64[0]

    def unpin(self, path) -> None:
        ids, ser = self._path(path)
        n = len(ids)
        if not n:
            return
        rc = self._lib.rt_unpin(self._h, _addr(ids), _addr(ser), n, self._p64, self._d64)
        if rc in (0, E_ASSERT):  # an assertion leaves the nodes before it unpinned, as the Python twin's does
            self.pinned[:] = self._p64[:len(self.pinned)]
            self._pin_version += self._d64[0]
        if rc == E_ASSERT:
            raise AssertionError("unpin of an unpinned retention node")
        if rc < 0:
            self._err(rc, "unpin")

    def hint(self, path) -> None:
        ids, ser = self._path(path)
        if len(ids):
            rc = self._lib.rt_hint(self._h, _addr(ids), _addr(ser), len(ids))
            if rc < 0:
                self._err(rc, "hint")

    def unhint(self, path) -> None:
        """Every node of a hinted path, evicted or not (an evicted node is garbage: its count no longer matters)."""
        ids, ser = self._path(path)
        if len(ids):
            rc = self._lib.rt_unhint(self._h, _addr(ids), _addr(ser), len(ids))
            if rc == E_ASSERT:
                raise AssertionError("unhint of an unhinted retention node")
            if rc < 0:
                self._err(rc, "unhint")

    def affordable(self, path, budget):
        ids, ser = self._path(path)
        n = len(ids)
        if not n:
            return path
        b = self._b64
        for s in range(len(self.pinned)):
            b[s] = budget[s]
        j = self._lib.rt_affordable(self._h, _addr(ids), _addr(ser), n, b)
        if j < 0:
            self._err(j, "affordable")
        return path if j == n else path[:j]

    def insert(self, tokens, blocks, depth: int, step: int) -> int:
        """Retain tokens[:depth] held in blocks[:depth / 32] (a finished request's own lineage). Existing nodes keep
        their blocks (the request's duplicate blocks are then freed by its release). Returns the new nodes."""
        assert depth % BLOCK == 0 and len(blocks) >= depth // BLOCK and len(tokens) >= depth
        if not _I64_MIN <= step <= _I64_MAX:
            raise OverflowError(f"step {step} outside int64")
        nb = depth // BLOCK
        if nb == 0:  # the Python twin walks nothing and its push of the root is a no-op
            return 0
        if isinstance(tokens, array) and tokens.typecode == "I":
            t = tokens
        else:
            t = u32(tokens[:depth])
        b = blocks if isinstance(blocks, array) and blocks.typecode == "I" else array("I", blocks[:nb])
        out, _ = self._scratch(nb)
        n = self._lib.rt_insert(self._h, _addr(t), _addr(b), nb, step, _addr(out))
        if n < 0:
            self._err(n, "insert")
        if n:
            new = out[:n].tolist()
            if self._fast_reclaim:
                held = self.alloc.trie_held
                if any(b in held for b in new):
                    self._fast_reclaim = False
                    self.alloc.trie_held.clear()
                    self.alloc.sole = [0] * self.alloc.shards
                    self.alloc.sole_version += 1
                    self.alloc.incref(new)
                else:
                    self.alloc.trie_hold(new)
            else:
                self.alloc.incref(new)
            self.n_nodes += n
            self.version += 1
            self.counters["inserts"] += 1
            self.counters["inserted_blocks"] += n
        return n

    def victim(self):
        """The unpinned leaf to evict (RetentionTrie.victim's order), or None."""
        u = self._u1
        v = self._lib.rt_victim(self._h, u)
        return None if v < 0 else self._view(v, u[0])

    def _release(self, block: int) -> None:
        if self._fast_reclaim and block in self.alloc.trie_held:
            self.alloc.trie_release([block])
        else:
            self.alloc.decref([block])

    def evict(self, nd) -> None:
        o = self._o64
        rc = self._lib.rt_evict(self._h, nd.id, nd.serial, o)  # the trie part only: refcounts are unchanged here
        if rc == E_ASSERT:
            raise AssertionError("evict of a node with children or pins")
        if rc < 0:
            self._err(rc, "evict")
        block, hinted = o[0], o[1]
        if self.diag:
            self.counters["evicted_shared" if self.alloc.refcount(block) > 1 else "evicted_idle"] += 1
        self._views.pop(nd.id, None)
        self._release(block)
        self.n_nodes -= 1
        self.version += 1
        self.counters["evictions"] += 1
        self.counters["hinted_evictions"] += hinted > 0

    def evict_lru(self, k: int) -> int:
        """k rounds of `evict(victim())` (fewer only when no victim is left); returns how many were evicted."""
        if k <= 0:
            return 0
        out, _ = self._scratch(k)
        hinted = self._d64
        n = self._lib.rt_evict_lru(self._h, k, _addr(out), hinted)
        if n < 0:
            self._err(n, "evict_lru")
        if not n:
            return 0
        blocks = out[:n].tolist()
        al = self.alloc
        if self._fast_reclaim and al.trie_held.issuperset(blocks):
            # distinct trie-held blocks (one node per block): classifying first and releasing them in one call is
            # the per-node sequence's result (same refcount checks, same free-list order, same sole_version steps)
            if self.diag:
                refs = al.refs
                shared = sum(1 for b in blocks if refs.get(b, 0) > 1)
                self.counters["evicted_shared"] += shared
                self.counters["evicted_idle"] += n - shared
            al.trie_release(blocks)
        else:
            for b in blocks:
                if self.diag:
                    self.counters["evicted_shared" if al.refcount(b) > 1 else "evicted_idle"] += 1
                self._release(b)
        self.n_nodes -= n
        self.version += n
        self.counters["evictions"] += n
        self.counters["hinted_evictions"] += hinted[0]
        return n

    def reclaimable(self) -> list[int]:
        """Blocks per shard that evicting every unpinned node would free (trie-only references, off pinned paths)."""
        if self._fast_reclaim:
            key = (self.version, self._pin_version, self.alloc.sole_version)
            cached = self._reclaim_cache
            if cached is not None and cached[0] == key:
                return list(cached[1])
            S = self.alloc.shards
            out = list(self.alloc.sole)
            if any(self.pinned):
                refs = self.alloc.refs
                for b in self._blocks(2):
                    if refs.get(b, 0) == 1:
                        out[b % S] -= 1
            self._reclaim_cache = (key, tuple(out))
            return out
        S = self.alloc.shards
        out = [0] * S
        for b in self._blocks(1):
            if self.alloc.refcount(b) == 1:
                out[b % S] += 1
        return out

    @property
    def cached_tokens(self) -> int:
        return self.n_nodes * BLOCK

    # ------------------------------------------------------------------------------------------ facade / diagnostics
    @property
    def leaves(self) -> list:
        """The live leaves (RetentionTrie.leaves), as node views in node id order."""
        cap = max(64, self.n_nodes)
        while True:
            ids, ser = array("I", bytes(4 * cap)), array("I", bytes(4 * cap))
            n = self._lib.rt_leaves(self._h, _addr(ids), _addr(ser), cap)
            if n == E_ARG:
                cap *= 2
                continue
            return [self._view(i, s) for i, s in zip(ids[:n], ser[:n])]

    def native_info(self) -> dict:
        o = (ctypes.c_int64 * 16)()
        self._lib.rt_info(self._h, o)
        keys = ("nodes", "leaves", "heap", "gen", "slots", "free_slots", "index_slots", "index_used", "pinned_nodes",
                "bytes", "slot_bytes", "compactions")
        return dict(zip(keys, o[:len(keys)]))

    def dump(self) -> dict:
        """Every live node in preorder (children in insertion order): (depth, key, block, pins, hints, last, gen,
        children); the heap's entries (sorted); the leaf count and the push generation."""
        inf = self.native_info()
        cap = max(1, inf["nodes"])
        meta = (ctypes.c_int64 * (7 * cap))()
        keys = array("I", bytes(4 * BLOCK * cap))
        n = self._lib.rt_dump(self._h, meta, _addr(keys), cap)
        if n < 0:
            self._err(n, "dump")
        nodes = []
        for i in range(n):
            m = meta[7 * i:7 * i + 7]
            nodes.append((m[0], tuple(keys[BLOCK * i:BLOCK * (i + 1)]), m[1], m[2], m[3], m[4], m[5], m[6]))
        hcap = max(1, inf["heap"])
        hv = (ctypes.c_int64 * (5 * hcap))()
        hn = self._lib.rt_heap(self._h, hv, hcap)
        heap = sorted(tuple(hv[5 * i:5 * i + 5]) for i in range(hn))
        return dict(nodes=nodes, heap=heap, leaves=inf["leaves"], gen=inf["gen"])


def dump_py(tr) -> dict:
    """RetentionTrie's structure in NativeRetentionTrie.dump's format."""
    nodes = []
    stack = list(reversed(list(tr.root.children.values())))
    while stack:
        nd = stack.pop()
        nodes.append((nd.depth, nd.key, nd.block, nd.pins, nd.hints, nd.last, nd.gen, len(nd.children)))
        stack.extend(reversed(list(nd.children.values())))
    heap = sorted((int(h), last, depth, block, g) for h, last, depth, block, g, _ in tr._heap)
    return dict(nodes=nodes, heap=heap, leaves=len(tr.leaves), gen=tr._gen)


def dump(tr) -> dict:
    return tr.dump() if isinstance(tr, NativeRetentionTrie) else dump_py(tr)


# ---------------------------------------------------------------------------------------------- differential driver
class Mismatch(AssertionError):
    pass


def small_alloc(shards: int = 2, blocks_per_shard: int = 160):
    """A real state.Alloc over a minimal config (the block / refcount / trie counters API the tries use)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc

    ecfg = SimpleNamespace(kv_shards=shards, num_slots=4, num_blocks=blocks_per_shard, snapshot_bank=0, kv_sink=True)
    return Alloc(ecfg, SimpleNamespace(eos_token_id=0, ngram_size=3), 0)


ALLOC_CALLS = ("incref", "decref", "trie_hold", "trie_release")


def _log_alloc(al, log: dict) -> None:
    """Record every block each allocator method receives, per method, in call order. The native admission loop
    releases a batch in one trie_release call where the Python twin makes one call per node: the per-method block
    streams (and the allocator's state, free-list order included) are what must be equal."""
    for name in ALLOC_CALLS:
        fn = getattr(al, name)
        log[name] = []

        def wrapped(blocks, _fn=fn, _out=log[name]):
            blocks = list(blocks)
            _out.extend(blocks)
            return _fn(blocks)

        setattr(al, name, wrapped)


def _alloc_state(al) -> tuple:
    return (tuple(al.free_counts()), tuple(al.sole), al.sole_version, len(al.refs), len(al.trie_held),
            sum(al.refs.values()))


def _alloc_full(al) -> tuple:
    return (sorted(al.refs.items()), sorted(al.trie_held), [list(f) for f in al._free], list(al.sole),
            al.sole_version)


def _pathsig(path) -> list:
    return [(nd.depth, nd.block) for nd in path]


def differential(seed: int, ops: int, lib=None, shards: int = 2, blocks_per_shard: int = 160, words: int = 6,
                 check_every: int = 1, alloc_factory=None, py_cls=None, churn: int = 900) -> dict:
    """Drive a Python RetentionTrie and a NativeRetentionTrie in lockstep through `ops` seeded random operations
    (module docstring) and raise Mismatch on the first difference: the per-operation checks after every operation,
    the full structural dumps every `check_every` operations (1: after every operation) and at the end. Returns
    counts of what was exercised."""
    if py_cls is None:
        from .pd_decode_sched import RetentionTrie as py_cls
    lib = lib or load(fallback=False)
    rng = random.Random(seed)
    mk = alloc_factory or (lambda: small_alloc(shards, blocks_per_shard))
    al_p, al_n = mk(), mk()
    log_p, log_n = {}, {}
    _log_alloc(al_p, log_p)
    _log_alloc(al_n, log_n)
    tp = py_cls(al_p, backend="py")
    tn = NativeRetentionTrie(al_n, lib=lib)
    if type(tp).__name__ != "RetentionTrie" or getattr(tp, "backend", "py") != "py":
        raise Mismatch(f"the reference trie is {type(tp).__name__}, not the Python RetentionTrie")
    S = al_p.shards
    alphabet = [[rng.randrange(0, 4) for _ in range(BLOCK)] for _ in range(words)]
    stems = [[rng.randrange(words) for _ in range(rng.randint(1, 10))] for _ in range(12)]
    reqs: dict = {}  # rid -> dict(toks, path (p, n), state, blocks)
    hints: list = []  # (path_py, path_nat)
    lineages: list = []  # the last retained token lineages (+ 1 token)
    rid = 0
    seen = dict(ops=0, inserts=0, new_nodes=0, evictions=0, batch_evictions=0, admissions=0, pins=0, hints=0,
                unhints_dead=0, fallback=0, reclaimable=0, dumps=0, victims_none=0, churn=0)

    def tokens() -> list:
        st = list(rng.choice(stems))
        if rng.random() < 0.5:
            st = st[:rng.randint(1, len(st))] + [rng.randrange(words) for _ in range(rng.randint(0, 6))]
        toks = [t for w in st for t in alphabet[w]]
        toks += [rng.randrange(0, 4) for _ in range(rng.randint(0, 2 * BLOCK - 1))]  # not a multiple of 32
        return toks

    def cmp(what, a, b):
        if a != b:
            raise Mismatch(f"seed {seed} op {seen['ops']}: {what}: python {a!r} != native {b!r}")

    def state(what):
        cmp(f"{what}: allocator calls", log_p, log_n)
        for v in (*log_p.values(), *log_n.values()):
            v.clear()
        cmp(f"{what}: n_nodes", tp.n_nodes, tn.n_nodes)
        cmp(f"{what}: version", tp.version, tn.version)
        cmp(f"{what}: counters", tp.counters, tn.counters)
        cmp(f"{what}: pinned", tp.pinned, tn.pinned)
        cmp(f"{what}: fast_reclaim", tp._fast_reclaim, tn._fast_reclaim)
        cmp(f"{what}: allocator", _alloc_state(al_p), _alloc_state(al_n))
        cmp(f"{what}: leaves", len(tp.leaves), tn.native_info()["leaves"])

    def full(what):
        seen["dumps"] += 1
        dp, dn = dump_py(tp), tn.dump()
        for k in ("leaves", "gen", "heap"):
            cmp(f"{what}: dump {k}", dp[k], dn[k])
        if dp["nodes"] != dn["nodes"]:
            i = next((i for i, (a, b) in enumerate(zip(dp["nodes"], dn["nodes"])) if a != b),
                     min(len(dp["nodes"]), len(dn["nodes"])))
            raise Mismatch(f"seed {seed} op {seen['ops']}: {what}: dump nodes differ at {i} "
                           f"({len(dp['nodes'])} vs {len(dn['nodes'])}): "
                           f"{dp['nodes'][i:i + 1]} != {dn['nodes'][i:i + 1]}")
        cmp(f"{what}: allocator (full)", _alloc_full(al_p), _alloc_full(al_n))

    def evict_until(need, label):  # the admission loop: Python one at a time, native in deficit batches
        n_p = n_n = 0
        while not all(f >= x for f, x in zip(al_p.free_counts(), need)):
            v = tp.victim()
            if v is None:
                break
            tp.evict(v)
            n_p += 1
        while not all(f >= x for f, x in zip(al_n.free_counts(), need)):
            k = sum(max(0, x - f) for f, x in zip(al_n.free_counts(), need))
            got = tn.evict_lru(k)
            n_n += got
            seen["batch_evictions"] += 1
            if got < k:
                break
        cmp(f"{label}: admission evictions", n_p, n_n)
        seen["evictions"] += n_p

    for _ in range(ops):
        seen["ops"] += 1
        step = seen["ops"]
        r = rng.random()
        if r < 0.22:  # announce: match, affordable under a budget, pin
            toks = tokens()
            pp, pn = tp.match(toks), tn.match(u32(toks) if rng.random() < 0.5 else toks)
            cmp("match", _pathsig(pp), _pathsig(pn))
            budget = [rng.randint(0, 40) for _ in range(S)]
            ap, an = tp.affordable(pp, budget), tn.affordable(pn, budget)
            cmp("affordable", _pathsig(ap), _pathsig(an))
            cmp("affordable identity", ap is pp, an is pn)
            tp.pin(ap, step)
            tn.pin(an, step)
            seen["pins"] += bool(ap)
            rid += 1
            reqs[rid] = dict(toks=toks, path=(ap, an), state="announced", blocks=None)
            state("pin")
        elif r < 0.40:  # admit an announced request: reclaimable, the eviction loop, the prefix, unpin
            ann = [k for k, v in reqs.items() if v["state"] == "announced"]
            if not ann:
                continue
            k = rng.choice(ann)
            q = reqs[k]
            ap, an = q["path"]
            have = len(ap)
            total = len(q["toks"]) + rng.randint(1, 3 * BLOCK)
            need = al_p.blocks_needed(have, total)
            rp, rn = tp.reclaimable(), tn.reclaimable()
            cmp("reclaimable", rp, rn)
            seen["reclaimable"] += 1
            if not all(f + x >= y for f, x, y in zip(al_p.free_counts(), rp, need)):
                continue
            evict_until(need, "admit")
            pref_p, pref_n = [nd.block for nd in ap], tn.path_blocks(an)
            cmp("prefix blocks", pref_p, pref_n)
            bp, bn = SimpleNamespace(blocks=list(pref_p)), SimpleNamespace(blocks=list(pref_n))
            al_p.incref(bp.blocks)
            al_n.incref(bn.blocks)
            tp.unpin(ap)
            tn.unpin(an)
            al_p.ensure_blocks(bp, total)
            al_n.ensure_blocks(bn, total)
            cmp("request blocks", bp.blocks, bn.blocks)
            q.update(state="running", blocks=(bp, bn), total=total)
            seen["admissions"] += 1
            state("admit")
        elif r < 0.55:  # finish: insert prompt + output, release
            run = [k for k, v in reqs.items() if v["state"] == "running"]
            if not run:
                continue
            k = rng.choice(run)
            q = reqs.pop(k)
            bp, bn = q["blocks"]
            toks = q["toks"] + [rng.randrange(0, 4) for _ in range(q["total"] - len(q["toks"]))]
            depth = (min(q["total"], len(toks)) // BLOCK) * BLOCK
            np_ = tp.insert(toks, bp.blocks, depth, step)
            nn_ = tn.insert(u32(toks) if rng.random() < 0.5 else toks, bn.blocks, depth, step)
            cmp("insert", np_, nn_)
            if depth:
                lineages.append(toks[:depth] + [0])
                del lineages[:-16]
            seen["inserts"] += 1
            seen["new_nodes"] += np_
            al_p.decref(bp.blocks)
            al_n.decref(bn.blocks)
            state("finish")
        elif r < 0.60:  # cancel an announced request
            ann = [k for k, v in reqs.items() if v["state"] == "announced"]
            if not ann:
                continue
            q = reqs.pop(rng.choice(ann))
            tp.unpin(q["path"][0])
            tn.unpin(q["path"][1])
            state("cancel")
        elif r < 0.68:  # soft hint
            toks = tokens()
            pp, pn = tp.match(toks), tn.match(toks)
            cmp("hint match", _pathsig(pp), _pathsig(pn))
            if pp:
                tp.hint(pp)
                tn.hint(pn)
                hints.append((pp, pn))
                seen["hints"] += 1
            state("hint")
        elif r < 0.75:  # unhint (some hinted nodes may be evicted by now)
            if not hints:
                continue
            pp, pn = hints.pop(rng.randrange(len(hints)))
            seen["unhints_dead"] += sum(nd.parent is None for nd in pp)
            tp.unhint(pp)
            tn.unhint(pn)
            state("unhint")
        elif r < 0.85:  # a single victim / evict
            vp, vn = tp.victim(), tn.victim()
            cmp("victim", None if vp is None else (vp.depth, vp.block, vp.key),
                None if vn is None else (vn.depth, vn.block, vn.key))
            if vp is None:
                seen["victims_none"] += 1
                continue
            tp.evict(vp)
            tn.evict(vn)
            seen["evictions"] += 1
            cmp("evicted view", (vp.parent, vp.gen), (vn.parent, vn.gen))
            state("evict")
        elif r < 0.90:  # a batch of evictions (the admission loop's unit)
            kk = rng.randint(1, 8)
            got_p = []
            for _ in range(kk):
                v = tp.victim()
                if v is None:
                    break
                got_p.append(v.block)
                tp.evict(v)
            got_n = tn.evict_lru(kk)
            cmp("evict_lru count", len(got_p), got_n)
            seen["evictions"] += got_n
            state("evict_lru")
        elif r < 0.91:  # churn: pin / unpin and hint / unhint cycles push entries without pops (heap compaction)
            if not lineages:
                continue
            src = rng.choice(lineages)  # a retained lineage + 1 token: its path ends at its deepest node (a leaf, often)
            pp, pn = tp.match(src), tn.match(src)
            cmp("churn match", _pathsig(pp), _pathsig(pn))
            if not pp:
                continue
            for _ in range(rng.randint(churn // 4, churn)):
                if rng.random() < 0.5:
                    tp.pin(pp, step)
                    tn.pin(pn, step)
                    tp.unpin(pp)
                    tn.unpin(pn)
                else:
                    tp.hint(pp)
                    tn.hint(pn)
                    tp.unhint(pp)
                    tn.unhint(pn)
            seen["churn"] += 1
            state("churn")
        elif r < 0.93:  # late in a run, rarely: a duplicate-block insert (the fast-reclaim fallback path)
            if seen["ops"] < 0.6 * ops or rng.random() < 0.8:
                continue
            src = tokens()
            pp, pn = tp.match(src), tn.match(src)
            cmp("dup match", _pathsig(pp), _pathsig(pn))
            if not pp:
                continue
            blocks = [nd.block for nd in pp]  # allocated blocks that trie nodes already hold
            toks = [rng.randrange(4, 8) for _ in range(len(blocks) * BLOCK)]  # a lineage no node has
            was = tp._fast_reclaim
            np_ = tp.insert(toks, blocks, len(blocks) * BLOCK, step)
            nn_ = tn.insert(toks, blocks, len(blocks) * BLOCK, step)
            cmp("dup insert", np_, nn_)
            seen["fallback"] += was and not tp._fast_reclaim
            state("dup insert")
        else:
            rp, rn = tp.reclaimable(), tn.reclaimable()
            cmp("reclaimable", rp, rn)
            seen["reclaimable"] += 1
            state("reclaimable")
        if seen["ops"] % check_every == 0:
            full("checkpoint")
    for q in reqs.values():  # drain: cancel the announced, finish the running
        if q["state"] == "announced":
            tp.unpin(q["path"][0])
            tn.unpin(q["path"][1])
        else:
            al_p.decref(q["blocks"][0].blocks)
            al_n.decref(q["blocks"][1].blocks)
    for pp, pn in hints:
        tp.unhint(pp)
        tn.unhint(pn)
    state("drain")
    full("drain")
    while True:
        vp, vn = tp.victim(), tn.victim()
        cmp("final victim", None if vp is None else (vp.depth, vp.block), None if vn is None else (vn.depth, vn.block))
        if vp is None:
            break
        tp.evict(vp)
        tn.evict(vn)
    state("empty")
    full("empty")
    cmp("empty trie", tp.n_nodes, 0)
    seen["compactions"] = tn.native_info()["compactions"]
    return seen


def self_test(lib, ops: int | None = None, seeds=None) -> dict:
    """The start-up self-test (module docstring): raises NativeTrieError on any difference."""
    ops = SELFTEST_OPS if ops is None else ops
    seeds = SELFTEST_SEEDS if seeds is None else seeds
    t0 = time.perf_counter()
    agg: dict = {}
    try:
        for seed in seeds:
            for k, v in differential(seed, ops, lib=lib, check_every=SELFTEST_CHECK_EVERY).items():
                agg[k] = agg.get(k, 0) + v
    except Mismatch as e:
        raise NativeTrieError(f"{NATIVE_ENV}: self-test mismatch (python vs native): {e}") from e
    except Exception as e:  # noqa: BLE001 - any failure of the native side must stop the rank
        raise NativeTrieError(f"{NATIVE_ENV}: self-test failed: {type(e).__name__}: {e}") from e
    return dict(ok=True, seeds=len(seeds), s=round(time.perf_counter() - t0, 3), **agg)


def gate_main() -> int:
    """python -m ...native_trie (pd16_job.native_trie_gate): build, load and self-test every stage the flag names (every
    stage when it names none). Prints NATIVE_TRIE_OK {stage 1's build record at the top level, "tier": stage 3's,
    "stages"}, or NATIVE_TRIE_FALLBACK {the same, "fallback": {stage: its fallback record}} when this host cannot
    build or load a stage's library (the ranks will serve the Python tries); NATIVE_TRIE_FAIL and exit 1 on an ABI or
    self-test mismatch."""
    stages = native_stages() or frozenset(STAGES)
    out: dict = {}
    fell: dict = {}
    try:
        if "dec" in stages:
            if load(log=print) is None:
                fell["dec"] = fallback()
            else:
                out.update(info())
        if "tier" in stages:
            from . import native_tier

            if native_tier.load(log=print) is None:
                fell["tier"] = native_tier.fallback()
            else:
                out["tier"] = native_tier.info()
    except NativeTrieError as e:
        print(f"NATIVE_TRIE_FAIL {e}", file=sys.stderr)
        return 1
    out["stages"] = sorted(stages)
    if fell:
        print("NATIVE_TRIE_FALLBACK", json.dumps(dict(out, fallback=fell), sort_keys=True), flush=True)
    else:
        print("NATIVE_TRIE_OK", json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":  # run through the imported module (one NativeTrieError class with native_tier's)
    from merlin.serving.qwen3_8_flash_next.service import native_trie as _module

    sys.exit(_module.gate_main())
