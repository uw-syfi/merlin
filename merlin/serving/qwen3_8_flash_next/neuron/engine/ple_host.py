"""Host-resident PLE n-gram table of the FP8 checkpoint (EngineConfig.ple_table = "host").

The table is 320,001,536 rows x 160 E4M3 bytes (51.2 GB in 128 checkpoint shards of 2,500,012 rows) with one BF16
per-tensor `weight_scale`; a token reads 16 rows (8 bigram + 8 trigram heads): 2,560 bytes, no matmul. It stays in
the checkpoint files: every shard is a read-only np.memmap of its safetensors byte range, so every process on the
host (8 ranks per replica, up to 8 replicas) reads the same page-cache pages and holds no private copy.

Once per step the engine hashes its group's tokens to row ids on the host (`ngram_ids`, the reference hash of
reference/ops/ple.py in int64 numpy; the EOS rule as in ops/ple.py: predecessor s of token t becomes EOS iff an EOS
occurs in tok[t-s .. t-1]), gathers the rows and decodes them to BF16 (e4m3fn byte value x scale, the fp32 product
rounded once: the reference's dequantized table row in the model dtype), and feeds the [N, 2560] embedding to the
step as the region input `ple_emb`. The device runs only the dense rest of the block (ops/ple.py `ple_post`).
`prefetch` reads the table into the shared page cache in the background at startup (a cold table costs one random
disk read per row: seconds per long prompt).
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops
from merlin.serving.qwen3_8_flash_next.reference.weights import TEXT_PREFIX
from merlin.serving.qwen3_8_flash_next.service import vma_split


MADV_POPULATE_READ = 22  # Linux >= 5.14 (not in Python's mmap constants): prefault a mapping's page tables
PREFETCH_CHECKS = 2  # builds with reused rows whose whole output is also embedded afresh and compared bitwise


def _header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def ngram_ids(tokens: np.ndarray, ctx: np.ndarray, multipliers: np.ndarray, sizes: np.ndarray, offsets: np.ndarray,
              eos: int, ngram_size: int = 3, heads_per_ngram: int = 8) -> np.ndarray:
    """tokens [B, T], ctx [B, ngram_size-1] (the tokens before each row's chunk, EOS-padded at the sequence start)
    -> table row ids int64 [B, T, (ngram_size-1) * heads_per_ngram], bigram heads first. For order n, head h:
    (XOR_{i<n} tok[t-i] * m[i]) mod size[h] + offset[h] (tok < 2^18, m < 2^45: no int64 overflow)."""
    k = ngram_size - 1
    tok = np.concatenate([np.asarray(ctx, np.int64), np.asarray(tokens, np.int64)], axis=1)
    T = tok.shape[1] - k
    shifted = [tok[:, k:]]
    clean = np.ones(shifted[0].shape, dtype=bool)
    for s in range(1, ngram_size):
        prev = tok[:, k - s: k - s + T]
        clean &= prev != eos
        shifted.append(np.where(clean, prev, eos))
    blocks = []
    for n in range(2, ngram_size + 1):
        mixed = shifted[0] * multipliers[0]
        for i in range(1, n):
            mixed = np.bitwise_xor(mixed, shifted[i] * multipliers[i])
        sl = slice((n - 2) * heads_per_ngram, (n - 1) * heads_per_ngram)
        blocks.append(np.mod(mixed[..., None], sizes[sl]) + offsets[sl])
    return np.concatenate(blocks, axis=-1)


class HostNgramTable:
    """Read-only memmaps of the n-gram table shards of PLE layer `layer` and the per-step row gather."""

    def __init__(self, model_dir, cfg, layer: int):
        model_dir = Path(model_dir)
        with open(model_dir / "model.safetensors.index.json") as f:
            wm = json.load(f)["weight_map"]
        p = f"{TEXT_PREFIX}layers.{layer}.ple.ple_embedding"
        self.cfg = cfg
        headers: dict = {}
        self.shards = []
        for i in range(cfg.split_ngram_parts):
            name = f"{p}.ngram_embedding.shard_{i}.weight"
            fn = wm[name]
            if fn not in headers:
                headers[fn] = _header(model_dir / fn)
            base, meta = headers[fn]
            info = meta[name]
            if info["dtype"] != "F8_E4M3":
                raise TypeError(f"{name} is {info['dtype']}: the host table serves the FP8 checkpoint's E4M3 table")
            a, b = info["data_offsets"]
            rows, dim = info["shape"]
            assert b - a == rows * dim, name
            self.shards.append(np.memmap(model_dir / fn, dtype=np.uint8, mode="r", offset=base + a, shape=(rows, dim)))
        # plan 164: each shard's read-only mapping in FLASHNEXT_PD_ARENA_SPLIT_MB pieces, so a smaps_rollup walk of the
        # populated table (FLASHNEXT_PLE_RESIDENT) yields between them (service/vma_split.py; off unless set)
        self.vmas = [vma_split.split(s._mmap) for s in self.shards]
        self.shard_rows = self.shards[0].shape[0]
        self.dim = self.shards[0].shape[1]
        assert all(s.shape[0] == self.shard_rows for s in self.shards[:-1])
        self.num_rows = sum(s.shape[0] for s in self.shards)
        # Zero-copy plain ndarray views over the read-only memmaps: avoids 128 Python memmap.__array_finalize__
        # dispatches per gather while keeping `self.shards` intact for `_mmap` madvise / mlock.
        self._shard_views = [np.asarray(s).view(np.ndarray) for s in self.shards]
        self._shard_range = np.arange(len(self.shards) + 1)

        def small(n):
            # a copy: get_tensor's storage is a private writable mapping of the whole shard, which a view (e.g.
            # .long().numpy() of an I64 tensor, a no-op) would keep alive for the table's life
            with safe_open(str(model_dir / wm[n]), framework="pt") as f:
                return f.get_tensor(n).clone()

        self.scale = float(small(f"{p}.ngram_embedding.weight_scale").float().reshape(-1)[0])
        self.lut = fp8_ops.decode_lut(self.scale)  # byte -> BF16 bits of byte value x scale
        self._lut_i16 = self.lut.view(np.int16)
        self.multipliers = small(f"{p}.layer_multipliers").long().numpy()
        self.sizes = small(f"{p}.ngram_heads_vocab_sizes").long().numpy()
        self.offsets = small(f"{p}.ngram_heads_offsets").long().numpy()
        self.self_check()

    def reference_embed(self, tokens, ctx) -> torch.Tensor:
        """embed() the plain way: every row gathered, decoded by the fancy index lut[raw] (startup check, tests)."""
        ids = self.ids(np.asarray(tokens, np.int64), np.asarray(ctx, np.int64))
        raw = self._gather(ids.reshape(-1))
        out = torch.from_numpy(self.lut[raw].view(np.int16)).view(torch.bfloat16)
        return out.reshape(-1, ids.shape[-1] * self.dim).contiguous()

    def self_check(self, pad: int = 0) -> None:
        """Startup check of embed()'s fast path (np.take decode, constant rows of a padded tail) against
        reference_embed on fixed chunks of this table: a padded chunk (pad and EOS tails, EOS inside the window) and a
        decode-like batch. Raises RuntimeError naming the first differing row."""
        g = np.random.default_rng(1234)
        eos = self.cfg.eos_token_id
        k = self.cfg.ngram_size - 1
        real = g.integers(0, 150_000, 20)
        cases = []
        for tail in (pad, eos):
            toks = np.concatenate([real, [eos, 7], np.full(42, tail)]).reshape(1, -1)
            cases.append((toks, g.integers(0, 150_000, (1, k))))
        cases.append((np.full((1, 16), pad), np.full((1, k), eos)))
        cases.append((g.integers(0, 150_000, (5, 1)), g.integers(0, 150_000, (5, k))))
        # Decode-like batch with trailing padded rows (pad != eos) and all-pad idle-group batch
        dec_tok = np.concatenate([g.integers(0, 150_000, (6, 1)), np.full((6, 1), pad)], axis=0)
        dec_ctx = np.concatenate([g.integers(0, 150_000, (6, k)), np.full((6, k), eos)], axis=0)
        cases.append((dec_tok, dec_ctx))
        cases.append((np.full((8, 1), pad), np.full((8, k), eos)))
        for toks, ctx in cases:
            got, want = self.embed(toks, ctx), self.reference_embed(toks, ctx)
            if got.shape != want.shape or not torch.equal(got.view(torch.int16), want.view(torch.int16)):
                bad = (got.view(torch.int16) != want.view(torch.int16)).any(-1).nonzero().reshape(-1)[:4].tolist() \
                    if got.shape == want.shape else f"shape {tuple(got.shape)} vs {tuple(want.shape)}"
                raise RuntimeError(f"PLE host embed self-check failed on tokens {toks.shape}: rows {bad} differ from "
                                   "the reference gather")

    def prefetch(self) -> threading.Thread:
        """Background read of the whole table into the page cache (MADV_WILLNEED on each shard's read-only mapping;
        file-backed pages, shared by every process that maps the checkpoint)."""
        def run():
            for s in self.shards:
                s._mmap.madvise(mmap.MADV_WILLNEED)

        t = threading.Thread(target=run, name="ple-prefetch", daemon=True)
        t.start()
        return t

    def make_resident(self, lock: bool, log=print) -> dict:
        """Keep the table's pages resident for the step gathers (plan 57, Job E; best effort, a startup background
        thread): MADV_WILLNEED, then MADV_POPULATE_READ on every shard (this process's page tables filled: no minor
        fault per row on the gather path; file-backed pages, no private copy), and with `lock` mlock (the pages
        pinned in RAM: host-tier or page-cache pressure cannot evict them; one locking process per host is enough,
        the pages are shared). A lock first raises RLIMIT_MEMLOCK's soft limit to its hard limit when that covers
        the table. Returns (and logs) bytes populated / locked, the time and any error; never raises."""
        out = dict(bytes=int(sum(s.nbytes for s in self.shards)), populated=0, locked=0, errors=[], lock=lock)
        t0 = time.perf_counter()
        for s in self.shards:
            mm = s._mmap
            try:
                mm.madvise(mmap.MADV_WILLNEED)
                mm.madvise(MADV_POPULATE_READ)
                out["populated"] += s.nbytes
            except (OSError, ValueError) as e:
                out["errors"].append(f"populate: {e}")
                break
        if lock:
            import ctypes
            import resource

            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                inf = resource.RLIM_INFINITY
                if soft != inf and soft < out["bytes"] and (hard == inf or hard >= out["bytes"]):
                    resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
                out["memlock_limit"] = [soft, hard]
            except (OSError, ValueError) as e:
                out["errors"].append(f"rlimit: {e}")
            libc = ctypes.CDLL(None, use_errno=True)
            for s in self.shards:
                if libc.mlock(ctypes.c_void_p(s.ctypes.data), ctypes.c_size_t(s.nbytes)) != 0:
                    out["errors"].append(f"mlock: {os.strerror(ctypes.get_errno())}")
                    break
                out["locked"] += s.nbytes
        out["seconds"] = round(time.perf_counter() - t0, 1)
        log(f"PLE table resident: {out['populated'] / 1e9:.1f} of {out['bytes'] / 1e9:.1f} GB populated, "
            f"{out['locked'] / 1e9:.1f} GB locked ({'lock' if lock else 'no lock'}) in {out['seconds']} s"
            + (f"; {'; '.join(out['errors'])}" if out["errors"] else ""))
        return out

    def ids(self, tokens, ctx) -> np.ndarray:
        c = self.cfg
        return ngram_ids(tokens, ctx, self.multipliers, self.sizes, self.offsets, c.eos_token_id, c.ngram_size,
                         c.heads_per_ngram)

    def _gather(self, flat: np.ndarray) -> np.ndarray:
        """Row ids [n] -> the table's raw E4M3 bytes [n, dim] (one fancy read per touched shard)."""
        if flat.size and (flat.min() < 0 or flat.max() >= self.num_rows):
            raise IndexError("PLE row id out of range")
        raw = np.empty((flat.size, self.dim), dtype=np.uint8)
        if not flat.size:
            return raw
        views = self.__dict__.get("_shard_views")
        if views is None or len(views) != len(self.shards):
            views = self._shard_views = [np.asarray(s).view(np.ndarray) for s in self.shards]
        srange = self.__dict__.get("_shard_range")
        if srange is None or srange.size != len(views) + 1:
            srange = self._shard_range = np.arange(len(views) + 1)
        shard, row = np.divmod(flat, self.shard_rows)
        order = np.argsort(shard, kind="stable")
        row_s = row[order]
        bounds = np.searchsorted(shard[order], srange)
        for s in np.flatnonzero(bounds[1:] > bounds[:-1]):
            a, b = int(bounds[s]), int(bounds[s + 1])
            raw[order[a:b]] = views[s][row_s[a:b]]
        return raw

    def _decode_into(self, raw: np.ndarray, out: np.ndarray) -> None:
        """BF16 bits of raw E4M3 bytes into `out` (int16, raw's shape): the decode LUT read by np.take, bitwise the
        fancy index lut[raw] (2.3 ms instead of 5.6 at 1024 rows; uint8 indices < 256 never clip)."""
        lut16 = self.__dict__.get("_lut_i16")
        if lut16 is None:
            lut16 = self._lut_i16 = self.lut.view(np.int16)
        np.take(lut16, raw, out=out, mode="clip")

    def rows(self, ids: np.ndarray) -> torch.Tensor:
        """Row ids [..., heads] -> BF16 [..., heads * dim] (heads concatenated)."""
        flat = np.asarray(ids, np.int64).reshape(-1)
        raw = self._gather(flat)
        out = np.empty(raw.shape, dtype=np.int16)
        self._decode_into(raw, out)
        return torch.from_numpy(out).view(torch.bfloat16).reshape(*np.shape(ids)[:-1], np.shape(ids)[-1] * self.dim)

    def _const_row(self, v: int) -> torch.Tensor:
        """The BF16 row [heads * dim] of a position whose whole n-gram window is token v (cached per v)."""
        cache = self.__dict__.setdefault("_const", {})
        if v not in cache:
            k = self.cfg.ngram_size - 1
            cache[v] = self.rows(self.ids(np.full((1, 1), v, np.int64), np.full((1, k), v, np.int64)))[0, 0].clone()
        return cache[v]

    def _pad_row(self, key: tuple) -> torch.Tensor:
        """The BF16 row [heads * dim] of a decode position with `(tok, tuple(ctx))` (cached; bitwise exact)."""
        cache = self.__dict__.setdefault("_pad_cache", {})
        row = cache.get(key)
        if row is None:
            tok, cx = key
            row = self.rows(self.ids(np.full((1, 1), tok, np.int64), np.asarray([cx], np.int64)))[0, 0].clone()
            if len(cache) < 32:
                cache[key] = row
        return row

    def embed(self, tokens, ctx, out: torch.Tensor | None = None) -> torch.Tensor:
        """tokens [B, T], ctx [B, ngram_size-1] -> BF16 [B * T, heads * dim]: the PLE embedding rows of a step
        (_embed; the engine's build timers, `timers`, while it builds a step: Engine._ple_inputs)."""
        return self._embed(tokens, ctx, self.__dict__.get("timers"), out=out)

    def _embed(self, tokens, ctx, tm=None, out: torch.Tensor | None = None) -> torch.Tensor:
        """embed's rows, `tm`: timers (ids / gather / decode seconds added) or None (the prefetch / decode worker).

        - A one-row batch whose tokens end in a run of one value v (a padded prefill chunk: v = the pad token)
          computes only rows [0, m), m = run start + ngram_size - 1, filling [m:] from `_const_row(v)`.
        - A decode batch (`B > 1, T == 1`) ending in >= 2 identical `(tok, ctx)` rows (padded decode requests or an
          idle DP group) computes only the live prefix `[0, m_rows)` and fills `[m_rows:]` from `_pad_row`."""
        tokens = np.asarray(tokens, np.int64)
        ctx = np.asarray(ctx, np.int64)
        B, T = tokens.shape
        D = (self.cfg.ngram_size - 1) * self.cfg.heads_per_ngram * self.dim
        m = T
        m_rows = B
        pad_key = None
        if B == 1 and T > 1:
            last = tokens[0, -1]
            diff = np.flatnonzero(tokens[0] != last)
            run = 0 if diff.size == 0 else int(diff[-1]) + 1  # first index of the trailing run of `last`
            m = min(T, run + self.cfg.ngram_size - 1)
        elif B > 1 and T == 1:
            last_t = int(tokens[-1, 0])
            last_c = ctx[-1]
            same = (tokens[:, 0] == last_t) & np.all(ctx == last_c, axis=1)
            diff = np.flatnonzero(~same)
            first_pad = 0 if diff.size == 0 else int(diff[-1]) + 1
            if B - first_pad >= 2:
                m_rows = first_pad
                pad_key = (last_t, tuple(int(x) for x in last_c))
        if out is None:
            out = torch.empty((B * T, D), dtype=torch.bfloat16)
        else:
            assert out.shape == (B * T, D) and out.dtype == torch.bfloat16 and out.is_contiguous(), (out.shape, B, T, D)
        if m and m_rows:
            t0 = time.perf_counter()
            ids = self.ids(tokens[:m_rows, :m], ctx[:m_rows])
            t1 = time.perf_counter()
            raw = self._gather(ids.reshape(-1))
            t2 = time.perf_counter()
            self._decode_into(raw, out.view(torch.int16).numpy()[:m_rows * m].reshape(raw.shape))
            if tm is not None:
                tm["ids"] = tm.get("ids", 0.0) + t1 - t0
                tm["gather"] = tm.get("gather", 0.0) + t2 - t1
                tm["decode"] = tm.get("decode", 0.0) + time.perf_counter() - t2
        if m < T:
            out[m:] = self._const_row(int(tokens[0, -1]))
        elif m_rows < B:
            out[m_rows:] = self._pad_row(pad_key)
        return out


    # ---- step N+1's window rows embedded ahead, on a background thread (plan 57 Job E, PLE prefetch) ----
    def prefetch_windows(self, tokens, ctx) -> None:
        """Embed windows tokens [n, T] / ctx [n, ngram_size-1] on the prefetch thread, each window alone (rows of a
        window read only its own tokens and context: bitwise its rows in any batch). The next embed_windows call
        takes them (waiting for the job if it still runs: the same work it would do itself); a later prefetch before
        that replaces nothing, it queues behind (one worker)."""
        from concurrent.futures import ThreadPoolExecutor

        st = self.__dict__.get("_pf")
        if st is None:
            st = self._pf = dict(ex=ThreadPoolExecutor(1, thread_name_prefix="ple-prefetch"), futs=[], rows={},
                                 checks=PREFETCH_CHECKS)
            self.pf_stats = dict(jobs=0, windows=0, hits=0, misses=0, wait_s=0.0, max_wait_s=0.0, job_s=0.0,
                                 checked=0)
        toks, cx = np.array(tokens, np.int64, ndmin=2), np.array(ctx, np.int64, ndmin=2)
        if not toks.shape[0]:
            return
        self.pf_stats["jobs"] += 1
        self.pf_stats["windows"] += toks.shape[0]
        st["futs"].append(st["ex"].submit(self._pf_job, toks, cx))

    def _pf_job(self, toks: np.ndarray, cx: np.ndarray) -> tuple:
        t0 = time.perf_counter()
        out = {}
        for i in range(toks.shape[0]):
            out[toks[i].tobytes() + cx[i].tobytes()] = self._embed(toks[i:i + 1], cx[i:i + 1]).view(torch.int16).numpy()
        return out, time.perf_counter() - t0

    def embed_windows(self, tokens, ctx, out: torch.Tensor | None = None) -> torch.Tensor:
        """embed(tokens [B windows, T], ctx [B, k]) reusing the prefetched rows of every window whose tokens and context
        are exactly a prefetched window's (the key is their bytes); the others are embedded here. The first
        PREFETCH_CHECKS builds that reuse rows also embed the whole step afresh and raise on any bitwise difference
        (the self-test). Without prefetches: embed. When `out` (contiguous BF16 [B*T, D]) is supplied, writes in place
        to avoid a per-step >4 MiB allocation (mmap/munmap under M_MMAP_THRESHOLD=4 MiB at T=4096) and extra copy."""
        st = self.__dict__.get("_pf")
        if st is None:
            return self.embed(tokens, ctx, out=out)
        tm, ps = self.__dict__.get("timers"), self.pf_stats
        if st["futs"]:  # the jobs queued since the last build: their windows replace the previous ones
            t0 = time.perf_counter()
            rows = {}
            for f in st["futs"]:
                r, js = f.result()
                rows.update(r)
                ps["job_s"] += js
            st["futs"].clear()
            st["rows"] = rows
            w = time.perf_counter() - t0
            ps["wait_s"] += w
            ps["max_wait_s"] = max(ps["max_wait_s"], w)
            if tm is not None:
                tm["pf_wait"] = tm.get("pf_wait", 0.0) + w
        tokens, ctx = np.asarray(tokens, np.int64), np.asarray(ctx, np.int64)
        B, T = tokens.shape
        got = [st["rows"].get(tokens[i].tobytes() + ctx[i].tobytes()) for i in range(B)]
        miss = [i for i in range(B) if got[i] is None]
        ps["hits"] += B - len(miss)
        ps["misses"] += len(miss)
        if tm is not None:
            tm["pf_hits"] = tm.get("pf_hits", 0) + B - len(miss)
            tm["pf_misses"] = tm.get("pf_misses", 0) + len(miss)
        if len(miss) == B and (B == 1 or T <= 1):
            return self.embed(tokens, ctx, out=out)
        D = (self.cfg.ngram_size - 1) * self.cfg.heads_per_ngram * self.dim
        if out is None:
            out = torch.empty((B * T, D), dtype=torch.bfloat16)
        else:
            assert out.shape == (B * T, D) and out.dtype == torch.bfloat16 and out.is_contiguous(), (out.shape, B, T, D)
        o16 = out.view(torch.int16).numpy().reshape(B, T, D)
        for i in range(B):
            if got[i] is not None:
                o16[i] = got[i].reshape(T, D)
        for i in miss:
            self.embed(tokens[i:i + 1], ctx[i:i + 1], out=out[i * T:(i + 1) * T])
        if st["checks"] > 0 and len(miss) < B:
            st["checks"] -= 1
            want = self._embed(tokens, ctx).view(torch.int16)
            if not torch.equal(out.view(torch.int16), want):
                bad = (out.view(torch.int16) != want).any(-1).nonzero().reshape(-1)[:4].tolist()
                raise RuntimeError(f"PLE prefetch: reused rows {bad} of a {B} x {T} window step differ from a fresh "
                                   "embed")
            ps["checked"] += 1
        return out


# ---------------------------------------------------------------------------------------------- shared step rows
SHARED_SLOTS = 3  # step rows ring per TP group: a slot is rewritten 3 steps later (lockstep: long after its H2D)
SHARED_FIRST_WAIT_S = 60.0  # the first call (check) waits out the TP group's start skew: ~1 s in j273, so a peer
#                             missing for this long is not coming (j273 waited 900 s for ranks dead of SIGBUS)
SHARED_WAIT_S = 300.0  # later calls: a peer missing for this long raises (steps are lockstep; the worst host stall
#                        seen at a step boundary is ~2.6 s, j258's final pack)
SHARED_BEAT_S = 30.0  # while waiting: one log line per this many seconds (the supervisor's startup watchdog)
RING_FDS_ENV = "FLASHNEXT_PLE_RING_FDS"  # the rank's ring descriptors, per DP group (service pd_arena.PLE_RING_ENV)


class SharedEmbed:
    """embed() of a TP group's step rows computed once per group instead of once per TP rank (plan 57, Job E).

    The tp ranks of a DP group build the same window step inputs, so each embedded the same [W x Tw] rows: ~29 ms
    of host gather + decode per rank, four at once per chip (j258). Here rank r embeds only windows
    np.array_split(range(W), tp)[r] into a shared-memory ring (SHARED_SLOTS slots of `rows` rows), publishes the
    step's sequence number in its header cell, waits until every peer's cell holds it, and returns the whole slot as
    a BF16 view (no copy). Rows are per window (a window's rows read only its own tokens and n-gram context), so the
    rows are bitwise the local embed's; `check` verifies it on fixed batches at the first call (padded windows, EOS,
    a pad-only window) and raises on any difference.

    The ring is the memfd `fd` that every rank of the group shares: the supervisor creates one per DP group
    (service pd_arena.create_rings) and the spawn passes the descriptors (RING_FDS_ENV). Never a /dev/shm file: a
    container's /dev/shm is a 64 MiB tmpfs, which j273's 8 rings of 30 MiB overflowed (SIGBUS in warm-up). The first
    rank to get here sizes the memfd (ftruncate; the others see the size or grow it to the same).

    Ring safety: the returned view is the step's H2D source (Engine._h2d keeps it referenced until the next step
    starts). A slot is written again SHARED_SLOTS calls later, which a peer reaches only after the steps in between
    (their collectives need this rank), so this rank's copy of it completed long before."""

    def __init__(self, table: "HostNgramTable", fd: int, tp: int, tp_rank: int, rows: int, log=print,
                 slots: int = SHARED_SLOTS, wait_s: float = SHARED_WAIT_S, first_wait_s: float = SHARED_FIRST_WAIT_S,
                 label: str = ""):
        self.table, self.tp, self.tp_rank, self.rows, self.slots, self.log = table, tp, tp_rank, rows, slots, log
        self.wait_s, self.first_wait_s = wait_s, first_wait_s
        self.width = (table.cfg.ngram_size - 1) * table.cfg.heads_per_ngram * table.dim  # BF16 per row
        self.fd = int(fd)
        self.path = f"PLE ring {label or 'fd ' + str(self.fd)} ({os.readlink(f'/proc/self/fd/{self.fd}')})"
        head = 4096  # slots x tp int64 sequence cells, one page
        assert slots * tp * 8 <= head
        size = head + slots * rows * self.width * 2
        if os.fstat(self.fd).st_size < size:
            os.ftruncate(self.fd, size)
        self._mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.seqs = np.frombuffer(self._mm, dtype=np.int64, count=slots * tp).reshape(slots, tp)
        self.data = np.frombuffer(self._mm, dtype=np.int16, offset=head).reshape(slots, rows, self.width)
        self.seq = 0
        self.checked = False
        self.stats = dict(calls=0, wait_s=0.0, max_wait_s=0.0, local=0)
        self.last_wait_s = 0.0

    def _publish_and_wait(self, slot: int, seq: int) -> None:
        self.seqs[slot, self.tp_rank] = seq  # after this rank's rows (x86 stores are not reordered with stores)
        limit = self.wait_s if self.checked else self.first_wait_s  # the check's calls: the first-call limit
        t0 = time.perf_counter()
        beat = t0 + SHARED_BEAT_S
        while True:
            cells = self.seqs[slot]
            if (cells == seq).all():
                break
            if (cells > seq).any():
                raise RuntimeError(f"PLE shared rows {self.path}: a peer is at step {int(cells.max())}, this rank "
                                   f"at {seq} (slot {slot}): the TP group's ranks embed different step sequences")
            now = time.perf_counter()
            if now > beat:
                beat = now + SHARED_BEAT_S
                self.log(f"PLE shared rows: rank {self.tp_rank} waiting for TP peers at step {seq} "
                         f"({now - t0:.0f} s; cells {cells.tolist()})")
            if now - t0 > limit:
                raise RuntimeError(f"PLE shared rows {self.path}: TP peers missing at step {seq} after "
                                   f"{now - t0:.0f} s (cells {cells.tolist()})")
            dt = now - t0
            time.sleep(0 if dt < 2e-4 else (2e-5 if dt < 0.002 else 5e-5))
        w = time.perf_counter() - t0
        self.last_wait_s = w
        self.stats["wait_s"] += w
        self.stats["max_wait_s"] = max(self.stats["max_wait_s"], w)

    def _shared(self, tokens: np.ndarray, ctx: np.ndarray) -> torch.Tensor:
        B, T = tokens.shape
        self.seq += 1
        seq, slot = self.seq, self.seq % self.slots
        part = np.array_split(np.arange(B), self.tp)[self.tp_rank]
        if part.size:
            lo, hi = int(part[0]), int(part[-1]) + 1
            dst = torch.from_numpy(self.data[slot, lo * T:hi * T]).view(torch.bfloat16)
            self.table.embed_windows(tokens[lo:hi], ctx[lo:hi], out=dst)  # write directly into shared ring slot
        self._publish_and_wait(slot, seq)
        return torch.from_numpy(self.data[slot, :B * T]).view(torch.bfloat16)

    def embed(self, tokens, ctx) -> torch.Tensor:
        """HostNgramTable.embed of a window step's rows [B windows, T], shared over the TP group. Every rank of the
        group must call it for the same steps in the same order (the replicated window inputs). A step larger than
        the ring's rows is embedded locally (no exchange: every rank does the same)."""
        tokens = np.asarray(tokens, np.int64)
        ctx = np.asarray(ctx, np.int64)
        if not self.checked:
            self.check(T=tokens.shape[1])
        self.stats["calls"] += 1
        if tokens.shape[0] * tokens.shape[1] > self.rows:
            self.stats["local"] += 1
            self.last_wait_s = 0.0
            return self.table.embed_windows(tokens, ctx)
        return self._shared(tokens, ctx)

    def check(self, T: int | None = None) -> None:
        """First-call check (every TP rank, in step): fixed batches through the shared path against this rank's own
        full embed, bitwise; raises RuntimeError naming the first differing rows. Its waits for peers time out after
        first_wait_s (a peer that never comes: j273), later steps' after wait_s."""
        cfg, k = self.table.cfg, self.table.cfg.ngram_size - 1
        T = T or max(1, self.rows // max(self.tp, 4))
        W = max(1, self.rows // T)
        g = np.random.default_rng(57)
        eos, pad = cfg.eos_token_id, 0
        real = g.integers(0, 150_000, (W, T))
        cases = [(real, g.integers(0, 150_000, (W, k)))]
        mixed = real.copy()
        mixed[0, T // 2:] = pad  # a chunk with a padded tail
        mixed[-1] = pad  # a pad window (EOS context)
        if W > 2:
            mixed[1, 3] = eos
        ctx = g.integers(0, 150_000, (W, k))
        ctx[-1] = eos
        cases.append((mixed, ctx))
        for toks, cx in cases:
            got = self._shared(toks, cx).view(torch.int16)
            want = self.table.embed(toks, cx).view(torch.int16)
            if got.shape != want.shape or not torch.equal(got, want):
                bad = (got != want).any(-1).nonzero().reshape(-1)[:4].tolist() if got.shape == want.shape else \
                    f"shape {tuple(got.shape)} vs {tuple(want.shape)}"
                raise RuntimeError(f"PLE shared rows check failed on {toks.shape} windows: rows {bad} differ from "
                                   "this rank's own embed")
        self.checked = True
        self.log(f"PLE shared rows: check passed (tp {self.tp}, {W} x {T} rows, bitwise the local embed); "
                 f"ring {self.slots} x {self.rows} rows, {self.path}")
