"""Plan 141 stage 1: the decode chain's host PLE rows in one native, GIL-free call (default off).

Without it, Engine._chain_launch submits `_ple_embed_rows` (HostNgramTable._embed: the n-gram
hash, a fancy read per touched table shard, the LUT decode; ~0.6-1.0 ms of Python / numpy at B16-B24 x L4) to a
Python HostPlane thread before Region 0, and Region 1's input build waits for it (`_build_ple`). The worker needs the
GIL, which the launching main thread holds through its Python (the interpreter's default switch interval, 5 ms, is
not changed anywhere), so the job runs mostly after Region 0's launch, while the main thread waits in
`_ple_plane.result()`: on j703 Region 1 starts ~2.7 ms after Region 0 on the median rank, ~1.9 ms more than its
launch needs (plan 141).

FLASHNEXT_DECODE_PLE_NATIVE=1 (or "inline"): `_build_ple` embeds the rows itself, inline, with `NativeEmbed.embed`:
native/ple_embed.cpp's `ple_embed_rows` (hash, range check, prefetched gather, LUT decode in one pass; ~0.1-0.25 ms;
ctypes.CDLL releases the GIL for the call), then the same H2D. No worker job, no GIL hand-off. The table stays the
read-only shared mapping it is (OBJECTIVE: the shards' np.memmap pages; the native code only reads them).

Exactness: ple_embed_rows computes HostNgramTable._embed(tokens[:, None], ctx) bit for bit (its header says how).
`NativeEmbed` self-tests at construction against the table's own `_embed` on fixed decode batches (EOS in the context
at every position, EOS tokens, trailing pad rows, an all-pad batch, one row, vocabulary edges, B x L = 64 / 96 rows)
and raises PleNativeError naming the first differing row; tests/test_ple_native.py runs >= 10^4 seeded batches.

Build: as plan 114's native tries (service/native_trie.build, kept here so the engine imports nothing from service):
g++ -O3 -shared -fPIC -std=c++17 with the image's compiler, once per source / flags / compiler under an flock in
FLASHNEXT_NATIVE_DIR (default <tmp>/flashnext-native-<uid>), loaded with ctypes.CDLL. Fail loudly, never fall back:
with the flag on, a missing compiler, a failed build or load, an ABI mismatch or a self-test mismatch raises
PleNativeError at the first decode chain launch (the warm-up's), before the rank serves.

Stage 2 (both flags default off, nothing changes with them off; the served deployment, AGENTX_PD16_200M_B24_K3_T4096,
sets both through its RANK_ENV fields ple_native and own_first, as E2E14 j785's launch set the variables):
- FLASHNEXT_DECODE_PLE_NATIVE=1: pd_rank's decode start-up (`serve_native`) builds and self-tests the embed
  (above, plus the const rows) and then the served chain's rows on every decode bucket (`chain_self_test`: the native
  call on `_ple_build_ctx_arr` against `_ple_embed_rows`, the Python worker's job, byte for byte, live and padded rows
  and an idle group's); any failure raises, the rank never serves.
- FLASHNEXT_DECODE_OWN_FIRST=1: own-group-first read-back in the lookahead loop (Engine._own_first). Each read-back
  commits the own group, hands out every other group's emitted ids (computed from the read, nothing committed) and
  advances their seq_len; their commits (tokens, n-gram contexts, slots, drafts, the acceptance check) run once the
  next launch's regions are queued (decode_lookahead.launch), or before the step's tokens and finishes
  (pd_decode_lookahead.finish_step) when no launch follows. pd_rank's start-up runs `own_first_self_test` (host:
  the in-order and own-first commits of every served bucket on synthetic requests, every emitted id and request field
  equal) before the warm-up, then the lookahead self-test checks the order on the device (its lookahead pass runs
  own-first); a difference raises."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

NATIVE_ENV = "FLASHNEXT_DECODE_PLE_NATIVE"
NATIVE_DIR_ENV = "FLASHNEXT_NATIVE_DIR"
OWN_FIRST_ENV = "FLASHNEXT_DECODE_OWN_FIRST"
SRC = Path(__file__).resolve().parent / "native" / "ple_embed.cpp"
CXXFLAGS = ("-O3", "-shared", "-fPIC", "-std=c++17")
ABI_VERSION = 1
E_ARG, E_RANGE = -1, -2


class PleNativeError(RuntimeError):
    """The native PLE embed cannot be used (build, load, ABI or self-test): the rank must not serve."""


def mode(env=None) -> str:
    """FLASHNEXT_DECODE_PLE_NATIVE: "off" (default) or "inline" (1 / on / inline)."""
    v = (os.environ if env is None else env).get(NATIVE_ENV, "0").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return "off"
    if v in ("1", "true", "yes", "on", "inline"):
        return "inline"
    raise ValueError(f"{NATIVE_ENV}={v!r}: expected 0 or 1 / inline")


def enabled(env=None) -> bool:
    return mode(env) != "off"


def own_first_enabled(env=None) -> bool:
    """FLASHNEXT_DECODE_OWN_FIRST: 0 (default) or 1."""
    v = (os.environ if env is None else env).get(OWN_FIRST_ENV, "0").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{OWN_FIRST_ENV}={v!r}: expected 0 or 1")


# ---------------------------------------------------------------------------------------------- build and load
def build_dir() -> Path:
    d = os.environ.get(NATIVE_DIR_ENV) or os.path.join(tempfile.gettempdir(), f"flashnext-native-{os.getuid()}")
    return Path(d)


def _compiler() -> tuple[str, str]:
    import shutil

    cxx = os.environ.get("CXX") or shutil.which("g++")
    if not cxx:
        raise PleNativeError(f"{NATIVE_ENV}: no C++ compiler (g++ on PATH, or $CXX); PATH={os.environ.get('PATH')}")
    try:
        r = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        raise PleNativeError(f"{NATIVE_ENV}: {cxx} --version failed: {e}") from e
    if r.returncode != 0:
        raise PleNativeError(f"{NATIVE_ENV}: {cxx} --version exited {r.returncode}: {r.stderr.strip()[-500:]}")
    return cxx, (r.stdout.splitlines() or [""])[0].strip()


def build(src: Path | None = None, out_dir: Path | None = None) -> dict:
    """Compile src (native/ple_embed.cpp) into out_dir (build_dir()) as ple_embed-<tag>.so, once per source, flags
    and compiler: one process per host builds under flock (cwd = the build directory: the compiler's files land
    there), the others wait and load the same file. Returns the build record."""
    t0 = time.perf_counter()
    src = Path(src) if src is not None else SRC
    if not src.is_file():
        raise PleNativeError(f"{NATIVE_ENV}: native source {src} is missing")
    code = src.read_bytes()
    cxx, version = _compiler()
    tag = hashlib.sha256(code + "\0".join(CXXFLAGS + (version,)).encode()).hexdigest()[:20]
    d = Path(out_dir) if out_dir is not None else build_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise PleNativeError(f"{NATIVE_ENV}: cannot create the build directory {d}: {e}") from e
    so = d / f"ple_embed-{tag}.so"
    built = False
    if not so.is_file():
        with open(d / f"ple_embed-{tag}.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not so.is_file():
                tmp = d / f"ple_embed-{tag}.{os.getpid()}.{threading.get_ident()}.tmp.so"
                cmd = [cxx, *CXXFLAGS, "-o", str(tmp), str(src)]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(d))
                except (OSError, subprocess.SubprocessError) as e:
                    raise PleNativeError(f"{NATIVE_ENV}: {' '.join(cmd)} failed to run: {e}") from e
                if r.returncode != 0:
                    tmp.unlink(missing_ok=True)
                    raise PleNativeError(f"{NATIVE_ENV}: {' '.join(cmd)} exited {r.returncode}:\n"
                                         f"{(r.stderr or r.stdout)[-4000:]}")
                os.replace(tmp, so)
                built = True
    return dict(path=str(so), sha256=hashlib.sha256(code).hexdigest(), tag=tag, compiler=cxx, version=version,
                flags=" ".join(CXXFLAGS), built=built, s=round(time.perf_counter() - t0, 3))


_P = ctypes.c_void_p
_I = ctypes.c_int64
_LOCK = threading.Lock()
_LIB = None
_INFO: dict | None = None


def _bind(path: str):
    lib = ctypes.CDLL(path)  # CDLL (not PyDLL): the GIL is released during every call
    lib.ple_abi_version.argtypes, lib.ple_abi_version.restype = [], _I
    lib.ple_embed_rows.argtypes = [_P, _P, _I, _I, _I, _P, _P, _P, _I, _P, _P, _I, _I, _I, _I, _P, _P, _P]
    lib.ple_embed_rows.restype = _I
    v = lib.ple_abi_version()
    if v != ABI_VERSION:
        raise PleNativeError(f"{NATIVE_ENV}: {path} has ABI {v}, this module needs {ABI_VERSION}")
    return lib


def load(log=None):
    """The process's native library, built and loaded once (a failure raises PleNativeError)."""
    global _LIB, _INFO
    with _LOCK:
        if _LIB is not None:
            return _LIB
        try:
            rec = build()
            lib = _bind(rec["path"])
        except PleNativeError:
            raise
        except Exception as e:  # noqa: BLE001 - any build or load failure must stop the rank
            raise PleNativeError(f"{NATIVE_ENV}: build / load failed: {type(e).__name__}: {e}") from e
        _INFO, _LIB = rec, lib
        if log is not None:
            log(f"native PLE embed: {rec['path']} ({rec['version']}; {'built' if rec['built'] else 'cached'} in "
                f"{rec['s']} s)")
        return lib


def info() -> dict | None:
    return None if _INFO is None else dict(_INFO)


# ---------------------------------------------------------------------------------------------- the embed
def _i64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int64)


class NativeEmbed:
    """HostNgramTable._embed(tokens[:, None], ctx) through ple_embed_rows (one token per row: the decode chain's
    B x L rows). Holds the table (its shard views stay mapped) and the call's constant arguments."""

    def __init__(self, table, lib=None, log=None, self_test: bool = True):
        c = table.cfg
        self.table = table
        self.lib = lib if lib is not None else load(log)
        views = table.__dict__.get("_shard_views")
        if views is None or len(views) != len(table.shards):
            views = table._shard_views = [np.asarray(s).view(np.ndarray) for s in table.shards]
        self.k = int(c.ngram_size) - 1
        self.ngram_size, self.heads, self.dim = int(c.ngram_size), int(c.heads_per_ngram), int(table.dim)
        self.kh = self.k * self.heads
        self.width = self.kh * self.dim  # BF16 per row (2560)
        self.eos = int(c.eos_token_id)
        for v in views:
            if v.dtype != np.uint8 or v.ndim != 2 or v.shape[1] != self.dim or not v.flags.c_contiguous:
                raise PleNativeError(f"{NATIVE_ENV}: a table shard is not a C-contiguous uint8 [rows, {self.dim}] "
                                     f"array ({v.dtype}, {v.shape})")
        self._views = views
        self._ptrs = (ctypes.c_void_p * len(views))(*[v.ctypes.data for v in views])
        self._shard_n = _i64([v.shape[0] for v in views])
        self.shard_rows, self.num_rows = int(table.shard_rows), int(table.num_rows)
        if self.num_rows != int(self._shard_n.sum()):
            raise PleNativeError(f"{NATIVE_ENV}: num_rows {self.num_rows} != the shards' {int(self._shard_n.sum())}")
        self._lut = np.ascontiguousarray(np.asarray(table.lut).view(np.int16))
        self._mult = _i64(table.multipliers)
        self._sizes, self._offsets = _i64(table.sizes), _i64(table.offsets)
        if self._lut.shape != (256,) or self._mult.size < self.ngram_size or self._sizes.size != self.kh \
                or self._offsets.size != self.kh or (self._sizes <= 0).any():
            raise PleNativeError(f"{NATIVE_ENV}: table constants do not fit (lut {self._lut.shape}, multipliers "
                                 f"{self._mult.size} < {self.ngram_size}, sizes {self._sizes.size} / offsets "
                                 f"{self._offsets.size} != {self.kh}, or a size <= 0)")
        self.calls = 0
        self.self_test_report = self.self_test() if self_test else None
        if log is not None and self.self_test_report is not None:
            log(f"native PLE embed self-test passed: {self.self_test_report}")

    def embed(self, tokens, ctx, out: torch.Tensor | None = None) -> torch.Tensor:
        """tokens [n] (or [n, 1]), ctx [n, ngram_size - 1] -> BF16 [n, heads * (ngram_size - 1) * dim]: bitwise
        HostNgramTable._embed(tokens.reshape(-1, 1), ctx)."""
        tok = _i64(tokens).reshape(-1)
        cx = _i64(ctx)
        n = tok.shape[0]
        if cx.shape != (n, self.k):
            raise ValueError(f"native PLE embed: ctx {cx.shape} for {n} rows (want ({n}, {self.k}))")
        if out is None:
            out = torch.empty((n, self.width), dtype=torch.bfloat16)
        elif out.shape != (n, self.width) or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError(f"native PLE embed: out {tuple(out.shape)} {out.dtype} (want ({n}, {self.width}) bf16)")
        if n == 0:
            return out
        ids = np.empty(n * self.kh, dtype=np.int64)
        o = out.view(torch.int16).numpy()
        rc = self.lib.ple_embed_rows(tok.ctypes.data, cx.ctypes.data, n, self.ngram_size, self.heads,
                                     self._mult.ctypes.data, self._sizes.ctypes.data, self._offsets.ctypes.data,
                                     self.eos, ctypes.cast(self._ptrs, ctypes.c_void_p), self._shard_n.ctypes.data,
                                     len(self._views), self.shard_rows, self.num_rows, self.dim,
                                     self._lut.ctypes.data, ids.ctypes.data, o.ctypes.data)
        if rc == E_RANGE:
            raise IndexError("PLE row id out of range")
        if rc != 0:
            raise PleNativeError(f"{NATIVE_ENV}: ple_embed_rows returned {rc} (bad arguments)")
        self.calls += 1
        return out

    # ---- start-up self-test (on by default): fixed decode batches against the table's own _embed
    def test_batches(self, seed: int = 141):
        """The self-test's (tokens [n], ctx [n, k]) batches: decode-shaped, with the cases _embed treats apart."""
        g = np.random.default_rng(seed)
        eos, k = self.eos, self.k
        hi = max(2, min(1 << 18, eos + 2))
        out = []
        for n in (96, 64, 1, 7):  # B x L at B24 / B16, one row, a ragged batch
            out.append((g.integers(0, hi, n), g.integers(0, hi, (n, k))))
        # EOS at every context position and as the token
        t, c = g.integers(0, hi, 40), g.integers(0, hi, (40, k))
        for i in range(40):
            c[i, i % k] = eos
            if i % 5 == 0:
                c[i, :] = eos
            if i % 7 == 0:
                t[i] = eos
        out.append((t, c))
        # trailing pad rows (pad 0, EOS context: _chain_launch's padded rows) and an all-pad batch (an idle group)
        t, c = g.integers(0, hi, 64), g.integers(0, hi, (64, k))
        t[37:], c[37:] = 0, eos
        out.append((t, c))
        out.append((np.zeros(64, np.int64), np.full((64, k), eos, np.int64)))
        # two identical trailing live rows (_embed's pad-row path on live rows) and the vocabulary edges
        t, c = g.integers(0, hi, 16), g.integers(0, hi, (16, k))
        t[-2:], c[-2:] = t[-3], c[-3]
        out.append((t, c))
        edge = np.array([0, 1, eos, hi - 1, (1 << 18) - 1, 151_645, 248_043, 7], np.int64) % max(hi, 1 << 18)
        out.append((edge, np.stack([edge[::-1], np.roll(edge, 3)], axis=1)[:, :k] if k == 2 else
                    np.resize(edge, (edge.size, k))))
        return out

    def self_test(self, batches=None) -> dict:
        t0 = time.perf_counter()
        n_rows = 0
        for i, (t, c) in enumerate(batches if batches is not None else self.test_batches()):
            got = self.embed(t, c)
            want = self.table._embed(np.asarray(t, np.int64).reshape(-1, 1), np.asarray(c, np.int64))
            gi, wi = got.view(torch.int16), want.view(torch.int16)
            if gi.shape != wi.shape or not torch.equal(gi, wi):
                bad = ((gi != wi).any(-1).nonzero().reshape(-1)[:4].tolist() if gi.shape == wi.shape
                       else f"shape {tuple(gi.shape)} vs {tuple(wi.shape)}")
                raise PleNativeError(f"{NATIVE_ENV}: native PLE embed self-test batch {i} ({len(t)} rows): rows "
                                     f"{bad} differ from HostNgramTable._embed")
            n_rows += len(t)
        if batches is None:  # const rows: a position whose whole n-gram window is one token v (the table's
            # `_const_row`, a padded prefill chunk's fill row) is the native row of (v, [v] * k), byte for byte
            hi = max(2, min(1 << 18, self.eos + 2))
            for v in sorted({0, 1, self.eos, hi - 1, (1 << 18) - 1}):
                got = self.embed(np.array([v], np.int64), np.full((1, self.k), v, np.int64))[0]
                want = self.table._const_row(v)
                if not torch.equal(got.view(torch.int16), want.reshape(-1).view(torch.int16)):
                    raise PleNativeError(f"{NATIVE_ENV}: native PLE embed self-test: the const row of token {v} "
                                         f"differs from HostNgramTable._const_row")
                n_rows += 1
        return dict(batches=i + 1, rows=n_rows, ms=round(1e3 * (time.perf_counter() - t0), 1))


def set_native(eng, on, log=None) -> None:
    """Switch the engine's decode PLE path (between steps): on = True / "inline", NativeEmbed built and self-tested on
    first use; False / None / "off": the Python worker."""
    if on is None or on is False or on == "off":
        m = "off"
    elif on is True or on == "inline":
        m = "inline"
    else:
        raise ValueError(f"set_native: on={on!r}, expected True / 'inline' or False / 'off'")
    eng._ple_native_on = m != "off"
    if m != "off" and eng.__dict__.get("_ple_native") is None:
        eng._ple_native = NativeEmbed(eng.ple_host, log=log)


def set_own_first(eng, on: bool) -> None:
    """Plan 141 own-first (the bench's arms; serving: `enable_own_first`): the lookahead read-back
    (decode_lookahead.complete) commits the own group, hands out the other groups' ids and defers their commits past
    the next launch (Engine.commit_rest). Switch between steps; a pending rest is committed first."""
    eng.commit_rest()
    eng._own_first = bool(on)
    if on and eng.__dict__.get("own_first_stats") is None:
        eng.own_first_stats = dict(deferred=0, in_order=0)


# ---------------------------------------------------------------------------------------------- stage 2: serving
def chain_self_test(native: "NativeEmbed", table, buckets, L: int, pad_token: int, seed: int = 141) -> dict:
    """The served chain's PLE rows (Engine._chain_launch): per decode bucket B, `native.embed(ids,
    _ple_build_ctx_arr(spec))` (FLASHNEXT_DECODE_PLE_NATIVE=1's `_build_ple`) against
    `_ple_embed_rows` (the Python worker's job, what the flag off serves) byte for byte. Spec rows as the launch
    builds them: L tokens per live request (the next token and its drafts), its n-gram context (EOS-padded for a
    fresh request, EOS inside, full), EOS among the tokens; B, B - 1, B / 2, 1 and 0 live rows (padded rows: the pad
    token and EOS contexts, `_embed`'s pad-row path; 0: an idle group). Raises PleNativeError naming the rows."""
    from .engine import _ple_build_ctx_arr, _ple_embed_rows

    t0 = time.perf_counter()
    g = np.random.default_rng(seed)
    eos, k = native.eos, native.k
    hi = max(2, min(1 << 18, eos + 2))
    n_rows = n_sets = 0
    for B in sorted({int(b) for b in buckets}):
        for n_live in sorted({B, max(B - 1, 0), B // 2, min(B, 1), 0}, reverse=True):
            spec = []
            for i in range(n_live):
                ng = [int(x) for x in g.integers(0, hi, k)]
                toks = [int(x) for x in g.integers(0, hi, L)]
                if i % 5 == 1:
                    ng = [eos] * k  # a fresh request's context
                elif i % 3 == 0 and k > 1:
                    ng[0] = eos
                if i % 4 == 2:
                    toks[i % L] = eos
                spec.append((ng, toks))
            ids = np.full(B * L, pad_token, dtype=np.int32)
            for i, (_, toks) in enumerate(spec):
                ids[i * L:(i + 1) * L] = toks
            got = native.embed(ids, _ple_build_ctx_arr(spec, B, L, k, eos))
            want = _ple_embed_rows(table, ids, spec, B, L, k, eos)
            gi, wi = got.view(torch.int16), want.view(torch.int16)
            if gi.shape != wi.shape or not torch.equal(gi, wi):
                bad = ((gi != wi).any(-1).nonzero().reshape(-1)[:4].tolist() if gi.shape == wi.shape
                       else f"shape {tuple(gi.shape)} vs {tuple(wi.shape)}")
                raise PleNativeError(f"{NATIVE_ENV}: the served chain's PLE rows at B={B} with {n_live} live rows: "
                                     f"rows {bad} differ from the Python worker's (_ple_embed_rows)")
            n_rows += B * L
            n_sets += 1
    return dict(buckets=sorted({int(b) for b in buckets}), sets=n_sets, rows=n_rows,
                ms=round(1e3 * (time.perf_counter() - t0), 1))


def serve_native(eng, log=None) -> dict | None:
    """pd_rank's decode start-up under FLASHNEXT_DECODE_PLE_NATIVE=1: the embed built, loaded and self-tested
    (NativeEmbed: fixed batches against `_embed`, EOS, pad and const rows), then `chain_self_test` on every decode
    bucket; any failure raises (the rank never serves). None when off; dict(table=None) when the engine has no host
    PLE table (its chain embeds nothing on the host)."""
    m = mode()
    if m == "off":
        return None
    if getattr(eng, "ple_host", None) is None or not hasattr(eng.ple_host, "_embed"):
        if log is not None:
            log(f"{NATIVE_ENV}={m}: this engine has no host PLE table; the decode chain embeds nothing on the host")
        return dict(mode=m, table=None)
    native = eng._ple_native_emb()
    rep = chain_self_test(native, eng.ple_host, eng.ecfg.decode_buckets, eng.ecfg.mtp_k + 1, eng.ecfg.pad_token)
    if log is not None:
        log(f"{NATIVE_ENV}={m}: the served chain's PLE rows are the Python worker's, byte for byte: {rep}")
    return dict(mode=m, self_test=native.self_test_report, chain=rep, lib=info())


def own_first_self_test(eng, buckets=None, steps: int = 4, seed: int = 141) -> dict:
    """FLASHNEXT_DECODE_OWN_FIRST's start-up check (host only: the commits of `steps` chained read-backs on synthetic
    requests, no device). Per served decode bucket B and chain.out dtype (integer, float): every group's requests
    (B, B - 1, 1, 0 ... rows; k or no drafts; exact and forced acceptance, 0..k accepted; EOS among the ids) committed
    in order (Engine._chain_commit, own_first off) and own-first (the own group, the other groups' handed-out ids,
    then Engine.commit_rest as the next launch runs it). After every read-back the handed-out ids equal the in-order
    commit's, the own group's requests and the other groups' seq_len already match, and after commit_rest every
    request field (seq_len, tokens, n-gram context, slot, slots, G1 count, next token, drafts, draft counters) and the
    engine's acceptance counters match. Raises RuntimeError on a difference, or when own-first would not engage on
    this engine (an allocator's advance patched)."""
    import copy

    from .state import Request

    t0 = time.perf_counter()
    G = len(eng.state.allocs)
    own, k, tp, world = eng.own, eng.ecfg.mtp_k, eng.ecfg.tp, eng.world
    L, k_ng = k + 1, eng.cfg.ngram_size - 1
    eos = int(eng.cfg.eos_token_id)
    buckets = sorted({int(b) for b in (buckets if buckets is not None else eng.ecfg.decode_buckets)})
    g_ = np.random.default_rng(seed)
    hi = max(eos + 2, 1 << 17)
    saved_stats, saved_flag = dict(eng.stats), eng.__dict__.get("_own_first")
    saved_ofs = eng.__dict__.pop("own_first_stats", None)
    saved_rest = eng.__dict__.pop("_own_first_rest", None)
    assert saved_rest is None, "own-first self-test with a read-back's commits pending"

    def fields(batches):  # per group, as text: a value of another type (an id as a float) differs too
        return [repr([(r.rid, r.group, r.seq_len, list(r.tokens), list(r.ngram_ctx), r.slot, list(r.slots), r.g1_acc,
                       r.next_tok, list(r.drafts), r.n_drafted, r.n_accepted) for r in rs]) for rs in batches]

    def requests(B):
        rows = [B, max(B - 1, 0), min(B, 1), 0, B // 2, B, min(B, 2), max(B - 3, 0)]
        batches = []
        for g in range(G):
            n = B if g == own else rows[g % len(rows)]
            rs = []
            for b in range(n):
                nd = 0 if (g + b) % 11 == 7 else k  # a request without drafts yet
                rs.append(Request(rid=1000 * g + b, slot=10 * b, seq_len=int(g_.integers(1, 4000)),
                                  ngram_ctx=[eos] * k_ng if b % 4 == 1 else [int(x) for x in g_.integers(0, hi, k_ng)],
                                  tokens=[int(x) for x in g_.integers(0, hi, 3)],
                                  slots=[10 * b + j for j in range(L)] if b % 2 == 0 else [10 * b],
                                  drafts=[int(x) for x in g_.integers(0, hi, nd)], group=g,
                                  next_tok=int(g_.integers(0, hi)), g1_acc=1))
            batches.append(rs)
        return batches

    def chain_out(batches, B, dtype):
        """One read-back's chain.out ([world, B * L + B + k * B]; group g on rank g * tp) and acceptance forcing."""
        res = torch.zeros((world, B * L + B + k * B), dtype=dtype)
        accept = []
        for g, rs in enumerate(batches):
            row = [0] * (B * L + B + k * B)
            acc = []
            for b, r in enumerate(rs):
                dr, ndr = r.drafts, len(r.drafts)
                f = [None, None, None, 0, 1, k, k + 2, -1][(b + g) % 8]
                acc.append(f)
                a = (0 if f <= 0 else min(f, ndr)) if f is not None else int(g_.integers(0, ndr + 1))
                y = [int(x) for x in g_.integers(0, hi, L)]
                if (b + g) % 6 == 0:
                    y[min(a, L - 1)] = eos
                if f is None:  # exact acceptance: the device's a is the host rule's count of matching drafts
                    for j in range(a):
                        y[j] = dr[j]
                    if a < ndr:
                        y[a] = dr[a] + 1
                row[b * L:(b + 1) * L] = y
                row[B * L + b] = a
                for i in range(k):
                    row[B * L + B + i * B + b] = int(g_.integers(0, hi))
            res[g * tp] = torch.tensor(row, dtype=dtype)
            accept.append(acc)
        return res, accept

    n_steps = n_req = 0
    try:
        for B in buckets:
            for dtype in (torch.int64, torch.float32):
                ref_b = requests(B)
                if not eng._own_first_ok(ref_b):
                    raise RuntimeError(f"{OWN_FIRST_ENV}=1: own-first cannot engage on this engine (an allocator's "
                                       f"advance is patched or a request is not its group's): it would commit in "
                                       f"order every step")
                got_b = copy.deepcopy(ref_b)
                n_req += sum(map(len, ref_b))
                for step in range(steps):
                    res, accept = chain_out(ref_b, B, dtype)
                    h = dict(batches=ref_b, B=B, C=None, L=L, accept=accept, fwd=None, env=None)
                    eng._own_first = False
                    eng.stats.clear()
                    eng.stats.update(drafted=0, accepted=0, verify_rows=0)
                    out_ref = eng._chain_commit(h, res, own_first=True)
                    st_ref = dict(eng.stats)
                    eng._own_first = True
                    eng.stats.clear()
                    eng.stats.update(drafted=0, accepted=0, verify_rows=0)
                    out = eng._chain_commit(dict(h, batches=got_b), res, own_first=True)
                    deferred = "_own_first_rest" in eng.__dict__
                    if deferred != any(got_b[g] for g in range(G) if g != own):
                        raise RuntimeError(f"own-first self-test: B={B} step {step}: deferred={deferred} with "
                                           f"{[len(x) for x in got_b]} rows per group")
                    mid_ref, mid = fields(ref_b), fields(got_b)
                    early = [g for g in range(G) if repr(out[g]) != repr(out_ref[g])
                             or (g == own and mid[g] != mid_ref[g])
                             or [r.seq_len for r in got_b[g]] != [r.seq_len for r in ref_b[g]]]
                    eng.commit_rest()  # the next launch's: the other groups' commits
                    late = [g for g in range(G) if fields(got_b)[g] != fields(ref_b)[g]]
                    if early or late or repr(out) != repr(out_ref) or dict(eng.stats) != st_ref:
                        raise RuntimeError(
                            f"own-first self-test: B={B} {dtype} step {step}: own-first differs from the in-order "
                            f"commit (groups at the read-back {early}, after commit_rest {late}, counters "
                            f"{dict(eng.stats)} vs {st_ref})")
                    n_steps += 1
    finally:
        eng.__dict__.pop("_own_first_rest", None)
        eng.stats.clear()
        eng.stats.update(saved_stats)
        eng.__dict__.pop("own_first_stats", None)
        if saved_ofs is not None:
            eng.own_first_stats = saved_ofs
        if saved_flag is None:
            eng.__dict__.pop("_own_first", None)
        else:
            eng._own_first = saved_flag
    return dict(buckets=buckets, groups=G, own=own, steps=n_steps, requests=n_req,
                ms=round(1e3 * (time.perf_counter() - t0), 1))


def enable_own_first(eng, log=None) -> dict:
    """pd_rank's decode start-up under FLASHNEXT_DECODE_OWN_FIRST=1 (the lookahead loop only): `own_first_self_test`
    on the served buckets (raises on a difference), then own-first on (Engine._own_first, `own_first_stats`)."""
    rep = own_first_self_test(eng)
    set_own_first(eng, True)
    if log is not None:
        log(f"{OWN_FIRST_ENV}=1: own-group-first read-back on; host self-test passed: {rep}")
    return rep
