"""The host tier's lossless codec and coded store (plan 71, neuron/engine/host_codec.py) on CPU: bit-exact round trips
at every unit shape the tier stores, the record format's bounds and checks, the page heap, the store's raw records
before encoding, inline decodes, decode-ahead from queued targets, overflow past the physical limit, and HostKV's
round trips through the coded store (FLASHNEXT_HOST_CODEC=1)."""

import threading
import time

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC
from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

from .test_host_kv import pools, store


def _unit_bytes(layers: int, kvh: int, ring: int) -> int:
    return layers * (2 * 32 * kvh * 256 + 8 * 128 + ring * 128) * 2


# PD_PREFILL_4C_MTP without raw rows (452,608 B: 13 QSA caches, 1 KV head per rank), with raw rows (465,920 B), the
# colocated replica's layouts (12 caches; 1 or 2 KV heads per rank; MTP ring 4 / 8), a one-layer unit
UNIT_SHAPES = [_unit_bytes(13, 1, 0), _unit_bytes(13, 1, 4), _unit_bytes(12, 1, 4), _unit_bytes(12, 2, 8),
               _unit_bytes(1, 1, 0)]
# state groups (word bytes, bytes): PLE conv bf16 + GDN conv / ssm fp32 (the prefill pools), GDN conv bf16 + ssm,
# fp32 only
STATE_SHAPES = [[(2, 9 * 10240 * 2), (4, 36 * (2560 * 3 + 12 * 128 * 128) * 4)],
                [(2, 2 * 160 * 3 * 2 + 9 * 64 * 2), (4, 2 * 2 * 16 * 16 * 4)], [(4, 4096 * 4)]]


def _bf16(rng, n, scale=0.05):
    return torch.from_numpy((rng.standard_normal(n) * scale).astype(np.float32)).to(torch.bfloat16) \
        .view(torch.uint8).numpy()


def _special_words(n: int, word: int) -> np.ndarray:
    """NaN payloads, +-inf, +-0, subnormals, max, min of the word's float type, tiled."""
    if word == 2:
        v = np.array([0x7FC1, 0xFFC0, 0x7F80, 0xFF80, 0x0000, 0x8000, 0x0001, 0x807F, 0x7F7F, 0xFF7F, 0x3F80, 0x7FFF],
                     np.uint16)
    else:
        v = np.array([0x7FC00001, 0xFFFFFFFF, 0x7F800000, 0xFF800000, 0, 0x80000000, 1, 0x807FFFFF, 0x7F7FFFFF,
                      0x3F800000], np.uint32)
    return np.resize(v, n // word).view(np.uint8)


def _cases(codec, rng):
    n = codec.raw_len
    out = [rng.integers(0, 256, n, dtype=np.uint8), np.zeros(n, np.uint8), np.full(n, 0x3F, np.uint8)]
    parts, specials = [], []
    for w, nb, _ in codec.layout:
        parts.append(_bf16(rng, nb // 2) if w == 2 else (rng.standard_normal(nb // 4) * 1e-3).astype(np.float32)
                     .view(np.uint8))
        specials.append(_special_words(nb, w))
    out += [np.concatenate(parts), np.concatenate(specials)]
    return out


@pytest.mark.parametrize("unit", UNIT_SHAPES)
def test_block_codec_is_bit_exact_at_every_unit_shape(unit):
    codec = HC.PlaneCodec(HC.kv_layout(unit))
    rng = np.random.default_rng(unit)
    rec = np.empty(codec.bound, np.uint8)
    for src in _cases(codec, rng):
        k = codec.encode(src, rec)
        assert HC.HDR < k <= codec.bound  # never more than the unit + header
        back = np.full(unit, 0xAB, np.uint8)
        codec.decode(rec[:k].copy(), back)
        assert np.array_equal(back, src)


@pytest.mark.parametrize("groups", STATE_SHAPES)
def test_state_codec_is_bit_exact(groups):
    codec = HC.PlaneCodec(HC.state_layout(groups))
    rng = np.random.default_rng(len(groups))
    rec = np.empty(codec.bound, np.uint8)
    for src in _cases(codec, rng):
        k = codec.encode(src, rec)
        back = np.empty(codec.raw_len, np.uint8)
        codec.decode(rec[:k], back)
        assert np.array_equal(back, src)


def test_ratio_on_kv_like_words_and_raw_fallback():
    unit = UNIT_SHAPES[0]
    codec = HC.PlaneCodec(HC.kv_layout(unit))
    rng = np.random.default_rng(0)
    rec = np.empty(codec.bound, np.uint8)
    k = codec.encode(_bf16(rng, unit // 2), rec)
    assert unit / k > 1.3  # the high byte of normal bf16 codes; the low byte stays raw
    k = codec.encode(rng.integers(0, 256, unit, dtype=np.uint8), rec)
    assert k == HC.HDR + unit  # incompressible: every plane raw, header only
    assert [kind for _, kind in codec.header(rec)] == [HC.RAW, HC.RAW]


def test_decode_rejects_bad_records():
    codec = HC.PlaneCodec(HC.kv_layout(4096))
    rec = np.empty(codec.bound, np.uint8)
    k = codec.encode(_bf16(np.random.default_rng(1), 2048), rec)
    out = np.empty(4096, np.uint8)
    bad = rec[:k].copy()
    bad[0] ^= 1
    with pytest.raises(HC.CodecError, match="header"):
        codec.decode(bad, out)
    with pytest.raises(HC.CodecError):
        codec.decode(rec[:k - 5].copy(), out)
    other = HC.PlaneCodec(HC.kv_layout(8192))
    with pytest.raises(HC.CodecError, match="header"):
        other.decode(rec[:k], np.empty(8192, np.uint8))


def test_self_test_passes():
    out = HC.self_test(HC.PlaneCodec(HC.kv_layout(UNIT_SHAPES[0])), HC.PlaneCodec(HC.state_layout(STATE_SHAPES[1])))
    assert out["cases"] == 6 and out["ratio"] > 1.0


def test_page_heap_lowest_first_limit_and_release():
    h = HC.PageHeap(10, limit=8)
    a = h.alloc(3)
    b = h.alloc(4)
    assert a.tolist() == [0, 1, 2] and b.tolist() == [3, 4, 5, 6] and h.used == 7
    assert h.alloc(2) is None  # the limit
    h.release(a[1:2])
    assert h.alloc(1).tolist() == [1]  # lowest first
    h.release(b)
    assert h.alloc(5).tolist() == [3, 4, 5, 6, 7]
    with pytest.raises(AssertionError, match="double free"):
        h.release(np.array([9], np.int32))
    h.set_limit(100)
    assert h.limit == 10


# ------------------------------------------------------------------------------------------------- the store
def _store(unit=UNIT_SHAPES[-1], pages=None, limit=None, **kw):
    arena = np.zeros((pages or 4096) * HC.PAGE, np.uint8)
    lim = (limit if limit is not None else (pages or 4096)) * HC.PAGE
    return HC.CodedStore(arena, unit, [(2, 9 * 64 * 2), (4, 2 * 2 * 16 * 16 * 4)], limit_bytes=lim,
                         log=lambda *a: None, **kw)


def _rows(n, unit, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([_bf16(rng, unit // 2, 0.01 * (1 + i % 5)) for i in range(n)])


def test_page_runs_and_fragmented_records_round_trip():
    """Records over consecutive pages copy run by run (memcpy), fragmented ones by fancy indexing; both bit-exact."""
    assert HC._runs(np.arange(5, 9, dtype=np.int32)) == ((0, 4),)
    assert HC._runs(np.array([1, 2, 5, 6, 7, 9], np.int32)) == ((0, 2), (2, 5), (5, 6))
    assert len(HC._runs(np.arange(0, 2 * HC.MAX_RUNS, 2, dtype=np.int32))) == HC.MAX_RUNS
    assert HC._runs(np.arange(0, 2 * HC.MAX_RUNS + 2, 2, dtype=np.int32)) is None
    s = _store(pages=512, start=False)
    try:
        rng = np.random.default_rng(5)
        for pages in (np.arange(3, 13, dtype=np.int32), np.array([0, 1, 2, 40, 41, 90, 91, 92, 93, 200], np.int32),
                      np.arange(100, 100 + 2 * 10, 2, dtype=np.int32),
                      np.arange(300, 300 + 3 * 40, 3, dtype=np.int32)[:30]):
            n = (len(pages) - 1) * HC.PAGE + 123
            data = rng.integers(0, 256, n, dtype=np.uint8)
            s._write(pages, data)
            blob = HC._Blob(pages, None, n, False)
            out = np.zeros(n + 7, np.uint8)
            assert np.array_equal(s._read(blob, out), data)
    finally:
        s.close()


def test_store_restores_raw_records_before_encoding_then_coded_then_cached():
    s = _store(cache_bytes=8 * UNIT_SHAPES[-1])
    unit = s.unit_bytes
    try:
        s.hold(True)
        rows = _rows(12, unit)
        s.put("b", list(range(12)), rows)
        out = np.empty_like(rows)
        s.get_rows(list(range(12)), out)  # the encoders are held: raw pages
        assert np.array_equal(out, rows) and s.stats["get_raw"] == 12 and s.stats["encoded"] == 0
        u = s.usage()  # the raw backlog, apart (the cap controller leaves it out)
        assert u["raw_records"] == 12 and u["raw_bytes"] == 12 * unit and u["raw_phys_bytes"] == u["phys_bytes"]
        s.hold(False)
        assert s.drain(10)
        assert s.stats["encoded"] == 12 and all(b.coded for b in s.recs["b"].values())
        u = s.usage()
        assert u["raw_records"] == 0 and u["raw_bytes"] == 0 and u["raw_phys_bytes"] == 0
        phys = s.usage()["phys_bytes"]
        assert phys < 12 * unit  # coded records in fewer pages than the raw ones
        out[:] = 0
        s.get_rows(list(range(12)), out)  # inline decode (pool)
        assert np.array_equal(out, rows) and s.stats["get_inline"] == 12
        s.prefetch([([3, 4, 5], None), ([7], None)])  # decode ahead in queue order
        end = time.monotonic() + 10
        while len(s.cmap) < 4 and time.monotonic() < end:
            time.sleep(0.005)
        assert set(s.cmap) == {3, 4, 5, 7}
        out2 = np.empty((4, unit), np.uint8)
        s.get_rows([3, 4, 5, 7], out2)
        assert np.array_equal(out2, rows[[3, 4, 5, 7]]) and s.stats["get_cached"] == 4
        s.free("b", list(range(12)))
        assert s.usage()["phys_bytes"] == 0 and not s.cmap and len(s.cfree) == s.slots
    finally:
        s.close()


def test_store_states_round_trip_and_decode_ahead():
    s = _store()
    try:
        n = s.raw_len["s"]
        rng = np.random.default_rng(3)
        st = [np.concatenate([_bf16(rng, 9 * 64), (rng.standard_normal((n - 9 * 64 * 2) // 4) * 1e-2)
                              .astype(np.float32).view(np.uint8)]) for _ in range(3)]
        for i, x in enumerate(st):
            s.put("s", [i], x)
        assert s.drain(10)
        out = np.empty(n, np.uint8)
        for i, x in enumerate(st):
            s.get_state(i, out)
            assert np.array_equal(out, x)
        s.prefetch([([], 2), ([], 0)])
        end = time.monotonic() + 10
        while len(s.st_map) < 2 and time.monotonic() < end:
            time.sleep(0.005)
        assert set(s.st_map) == {0, 2}
        s.get_state(2, out)
        assert np.array_equal(out, st[2]) and s.stats["get_cached"] >= 1
    finally:
        s.close()


def test_cache_never_evicts_current_targets():
    unit = UNIT_SHAPES[-1]
    s = _store(cache_bytes=3 * unit)
    try:
        rows = _rows(6, unit, 5)
        s.put("b", list(range(6)), rows)
        assert s.drain(10)
        s.prefetch([([0, 1, 2, 3, 4], None)])  # 3 slots: the first three targets, in order
        end = time.monotonic() + 5
        while len(s.cmap) < 3 and time.monotonic() < end:
            time.sleep(0.005)
        time.sleep(0.05)
        assert set(s.cmap) == {0, 1, 2}
        s.prefetch([([5], None)])  # new targets: older decoded entries are evictable
        end = time.monotonic() + 5
        while 5 not in s.cmap and time.monotonic() < end:
            time.sleep(0.005)
        assert 5 in s.cmap and len(s.cmap) == 3
    finally:
        s.close()


def test_cached_reads_never_race_the_decode_ahead():
    """A reader copying a cached unit holds its slot: the decode-ahead (2 slots, targets moved on to other blocks
    right before the read, as after an admission) never decodes into it meanwhile; states likewise."""
    unit = 452_608
    arena = np.zeros(1024 * HC.PAGE * 4, np.uint8)
    s = HC.CodedStore(arena, unit, [(4, 2 * 16 * 16 * 16 * 4)], limit_bytes=arena.size, log=lambda *a: None,
                      cache_bytes=2 * unit, state_slots=1, ahead_threads=2)
    try:
        rows = _rows(8, unit, 3)
        s.put("b", list(range(8)), rows)
        st = [np.random.default_rng(k).integers(0, 255, s.raw_len["s"], dtype=np.uint8) for k in range(3)]
        for k in range(3):
            s.put("s", [k], st[k][None])
        assert s.drain(30)
        rng = np.random.default_rng(0)
        out = np.empty((2, unit), np.uint8)
        sout = np.empty(s.raw_len["s"], np.uint8)
        for it in range(150):
            a = [int(x) for x in rng.choice(8, 2, replace=False)]
            s.prefetch([(a, it % 3)])
            end = time.monotonic() + 5
            while (sum(k in s.cmap for k in a) < 2 or (it % 3) not in s.st_map) and time.monotonic() < end:
                time.sleep(0.0005)
            other = [k for k in range(8) if k not in a]
            s.prefetch([(other[:4], (it + 1) % 3)])  # the ahead now wants both slots and the state buffer
            s.get_rows(a, out)
            assert np.array_equal(out, rows[a]), it
            s.get_state(it % 3, sout)
            assert np.array_equal(sout, st[it % 3]), it
        assert s.stats["get_cached"] > 100
    finally:
        s.close()


def test_overflow_past_the_physical_limit_stays_exact_and_is_counted():
    unit = UNIT_SHAPES[-1]
    per = HC.pages_for(unit)
    s = _store(pages=64, limit=3 * per + 2 * HC.pages_for(unit + HC.HDR), start=False)  # 3 raw units + headroom
    rows = _rows(6, unit, 9)
    s.put("b", list(range(6)), rows)
    u = s.usage()
    assert u["heap_pages"] == 3 * per and u["overflow_bytes"] == 3 * unit and s.stats["overflow_puts"] == 3
    assert u["raw_phys_bytes"] == u["phys_bytes"] == 3 * per * HC.PAGE + 3 * unit and u["raw_bytes"] == 6 * unit
    out = np.empty_like(rows)
    s.get_rows(list(range(6)), out)
    assert np.array_equal(out, rows)
    for t in range(2):  # encode by hand (no threads): overflowed records shrink, heap records move to coded pages
        s._spawn(s._encoder, f"t{t}")
    assert s.drain(10)
    s.get_rows(list(range(6)), out)
    assert np.array_equal(out, rows)
    assert s.usage()["phys_bytes"] < 6 * unit
    assert s.usage()["raw_phys_bytes"] == 0
    s.free("b", list(range(6)))
    assert s.usage()["phys_bytes"] == 0 and s.overflow == 0
    s.close()


def test_store_concurrent_puts_gets_frees_are_exact():
    unit = UNIT_SHAPES[-1]
    s = _store(pages=8192, cache_bytes=16 * unit)
    rows = _rows(64, unit, 11)
    errors = []
    try:
        live = {}
        rng = np.random.default_rng(0)
        key = 0
        for it in range(300):
            op = rng.integers(0, 4)
            if op < 2 or not live:
                ks = list(range(key, key + 4))
                idx = rng.integers(0, 64, 4)
                s.put("b", ks, rows[idx])
                live.update(zip(ks, idx))
                key += 4
            elif op == 2:
                ks = list(rng.choice(list(live), min(6, len(live)), replace=False))
                out = np.empty((len(ks), unit), np.uint8)
                s.get_rows(ks, out)
                if not np.array_equal(out, rows[[live[k] for k in ks]]):
                    errors.append(it)
                s.prefetch([(ks[:3], None)])
            else:
                ks = list(rng.choice(list(live), min(3, len(live)), replace=False))
                s.free("b", ks)
                for k in ks:
                    live.pop(k)
        assert not errors
        assert s.drain(20)
        out = np.empty((len(live), unit), np.uint8)
        s.get_rows(list(live), out)
        assert np.array_equal(out, rows[list(live.values())])
        s.free("b", list(live))
        assert s.usage()["phys_bytes"] == 0
    finally:
        s.close()


def test_codec_threads_release_the_gil():
    """A main thread doing short GIL-releasing copies keeps its latency while two encoders and two decoders run
    (the coder's work is native: zstd via ctypes, numpy plane copies). Loose bound: the p90 stays within 1 ms (a
    coder thread holding the GIL in bytecode would push it to the 5 ms switch interval)."""
    unit = UNIT_SHAPES[0]
    codec = HC.PlaneCodec(HC.kv_layout(unit))
    rows = _rows(4, unit, 2)
    stop = threading.Event()

    def coder(i):
        rec = np.empty(codec.bound, np.uint8)
        back = np.empty(unit, np.uint8)
        while not stop.is_set():
            k = codec.encode(rows[i % 4], rec)
            codec.decode(rec[:k], back)

    src = np.ones(200_000, np.uint8)
    dst = np.empty_like(src)

    def lat(n=400):
        out = []
        for _ in range(n):
            t = time.perf_counter()
            np.copyto(dst, src)
            out.append(time.perf_counter() - t)
        out.sort()
        return out[int(0.9 * n)]

    base = lat()
    ths = [threading.Thread(target=coder, args=(i,), daemon=True) for i in range(2)]
    for t in ths:
        t.start()
    try:
        busy = lat()
    finally:
        stop.set()
        for t in ths:
            t.join()
    assert busy < base + 1e-3, (base, busy)


def test_store_buffers_are_committed_at_init_and_counted_once_by_the_guard():
    """The RAM guard after plan 57's fix (supervisor._host_guard: private at ready = Pss_Anon + Pss_Shmem of the tree
    minus the hand-off arenas' touched memfd pages, the arenas term counting them at full size): the coded store
    commits its decoded cache, state buffers and its threads' buffers when it is built (before the rank reports
    ready), as anonymous memory. So private at ready holds them, the arenas' correction (pd_arena.touched_bytes, their
    memfds only) leaves them in, and the guard's free bytes drop by them once; the page heap (the tier's
    reservation, sized by the guard) stays uncommitted until a record lands."""
    import os

    from merlin.serving.qwen3_8_flash_next.service import host_budget, pd_arena

    pid, MiB = os.getpid(), 1 << 20
    arenas = pd_arena.create(1, 16 * MiB, name="t71-arena")
    s = None
    try:
        arenas[0].mm[:] = b"\x01" * (16 * MiB)  # prefaulted, as c97d55e's ArenaPlacement does
        t0 = pd_arena.touched_bytes(arenas[0])
        assert t0 == 16 * MiB
        heap = np.empty(256 * MiB, np.uint8)  # the reservation (torch.empty in HostKV): never written here
        p0 = host_budget.private_bytes(pid)
        # small states: the threads' buffers (warmed as they start, asynchronously) stay inside the bound below
        s = HC.CodedStore(heap, UNIT_SHAPES[0], STATE_SHAPES[1], limit_bytes=heap.size, cache_bytes=64 * MiB,
                          log=lambda *a: None)
        p1 = host_budget.private_bytes(pid)
        t1 = pd_arena.touched_bytes(arenas[0])
        assert t1 == t0  # the store's pages are not the arenas'
        committed = s.cache.nbytes + sum(b.nbytes for b in s.st_bufs)
        assert committed >= 63 * MiB  # whole unit slots
        kw = dict(arenas=16.0 * MiB, tier_ranks=32, unit_bytes=UNIT_SHAPES[0], reservation=heap.size, state_units=2,
                  cap=64e9, margin=0.0, reserve=0.0)
        g0, g1 = host_budget.guard(p0 - t0, **kw), host_budget.guard(p1 - t1, **kw)
        drop = g0["free"] - g1["free"]
        # once: at least the committed buffers (less 5 % for other allocations' noise), at most them plus the
        # threads' own buffers and stacks (the heap's 256 MiB would show; twice the cache would too)
        assert 0.95 * committed <= drop <= committed + 48 * MiB, (drop / MiB, committed / MiB)
    finally:
        if s is not None:
            s.close()
        for a in arenas:
            a.close()
            os.close(a.fd)


# ------------------------------------------------------------------------------------------------- HostKV coded
@pytest.fixture
def coded(monkeypatch):
    monkeypatch.setenv(HC.CODEC_ENV, "1")


def phys_settles(h, timeout=5.0) -> bool:
    """The store's physical bytes reach 0 once every record is freed: a record a decode-ahead or inline thread still
    pins at its free goes when that thread unpins it (a moment later under load), so poll; a leak never settles."""
    end = time.monotonic() + timeout
    while h.codec.usage()["phys_bytes"]:
        if time.monotonic() > end:
            return False
        time.sleep(0.005)
    return True


def test_hostkv_coded_units_are_logical(coded):
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=0, shards=1, units=20, chunk=8, reserve=40)
    try:
        assert h.codec is not None and h.phys_units == 20 and h.cap_units == int(20 * HC.R0)
        assert h.reserve_units == int(40 * HC.R_MAX) and h.arena.numel() == 40 * h.unit_bytes
        lay = h.layout()
        assert lay["reserve_units"] == 40 and lay["codec"]["reserve_units"] == h.reserve_units
        h.set_phys(30)
        assert h.codec.heap.limit == 30 * h.unit_bytes // HC.PAGE
        h.spill([(10 + j, j) for j in range(h.cap_units)])  # logical units: more blocks than physical units
        assert h.units_used == h.cap_units > 20
        with pytest.raises(AssertionError, match="over budget"):
            h.spill([(100, 999)])
        assert h.codec.drain(10)
        u = h.codec_usage()
        assert u["logical_bytes"] == h.cap_units * h.unit_bytes and u["phys_bytes"] < u["logical_bytes"]
    finally:
        h.codec.close()


def test_hostkv_coded_round_trip_before_and_after_encoding(coded):
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    try:
        path = [4 * (10 + j) + j % 4 for j in range(40)]
        own = [gb // 4 for gb in path if gb % 4 == 1]
        before = {lb: [p[lb].clone() for p in kv] for lb in own}
        h.codec.hold(True)
        h.spill([(gb, 100 + j) for j, gb in enumerate(path)], state=(2, 7))
        st_before = [sp[k][2].clone() for k in sp]
        for rnd in range(2):  # raw records, then coded ones
            dst = [4 * (200 + 40 * rnd + j) + j % 4 for j in range(40)]
            h.fill([(100 + j, gb) for j, gb in enumerate(dst)], state=(7, 4))
            for j, gb in enumerate(dst):
                if gb % 4 == 1:
                    for p, want in zip(kv, before[path[j] // 4]):
                        assert torch.equal(p[gb // 4], want)
            for k, want in zip(sp, st_before):
                assert torch.equal(sp[k][4], want)
            h.codec.hold(False)
            assert h.codec.drain(10)
        assert h.codec.stats["get_raw"] > 0 and h.codec.stats["get_inline"] > 0
        h.free_ids([100 + j for j in range(40)], [7])
        assert h.units_used == 0 and phys_settles(h)
    finally:
        h.codec.close()


def test_hostkv_coded_self_test_passes_and_catches_corruption(coded, monkeypatch):
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=0, shards=1, chunk=8)
    try:
        h.self_test(list(range(1, 17)), (1, 2), 0, to_bank=lambda s, e: [bp[k].__setitem__(e, sp[k][s]) for k in sp])
        out = h.codec_self_test(list(range(1, 17)), (1, 2))
        assert out["paths"] == dict(get_raw=8, get_inline=8, get_cached=8) and out["ratio"] > 1.0
        assert h.units_used == 0 and phys_settles(h)
        stager = H.RestoreStager(h, lag=2)
        out = h.codec_self_test(list(range(1, 17)), (1, 2), fill_b=stager.fill_now)  # the async restore path
        assert out["paths"]["get_inline"] == 8
        orig = h.codec.get_rows

        def flip(keys, out):
            orig(keys, out)
            out[0, 5] ^= 1

        monkeypatch.setattr(h.codec, "get_rows", flip)
        with pytest.raises(RuntimeError, match="self-test failed"):
            h.self_test(list(range(1, 17)), (1, 2), None)
        h2 = store(kv, sp, bp, shard=0, shards=1, chunk=8)
        orig2 = h2.codec.decode if hasattr(h2.codec, "decode") else None
        real = h2.codec._decode

        def bad_decode(codec, blob, out):
            real(codec, blob, out)
            out[7] ^= 0x10

        monkeypatch.setattr(h2.codec, "_decode", bad_decode)  # a decoder bug: only the coded paths see it
        with pytest.raises(RuntimeError, match="host codec self-test failed: kv via"):
            h2.codec_self_test(list(range(1, 17)), (1, 2))
        h2.codec.close()
        assert orig2 is None
    finally:
        h.codec.close()


def test_hostkv_prefetch_takes_own_shard_blocks(coded):
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=2, chunk=8)
    try:
        path = [2 * (10 + j) + j % 2 for j in range(8)]
        h.spill([(gb, 50 + j) for j, gb in enumerate(path)], state=(1, 3))
        assert h.codec.drain(10)
        h.prefetch([([50 + j for j in range(8)], 3)])
        assert h.codec.targets == [("s", 3)] + [("b", 50 + j) for j in range(8) if j % 2 == 1]
    finally:
        h.codec.close()


@pytest.mark.parametrize("codec", ["0", "1"])
def test_hostkv_freeing_an_ancestor_state_keeps_the_shared_path(monkeypatch, codec):
    """HostTier ancestor pruning (prefix_cache.py) frees only a superseded entry's state (host_free(group, [], [hs])):
    the child's restore of the shared blocks and of its own state stays bit-exact, the units drop by one state, and
    the freed state is gone from the store, raw and coded (before and after encoding)."""
    monkeypatch.setenv(HC.CODEC_ENV, codec)
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8)
    try:
        assert (h.codec is not None) == (codec == "1")
        path = [4 * (10 + j) + j % 4 for j in range(40)]
        rows = {gb: [p[gb // 4].clone() for p in kv] for gb in path if gb % 4 == 1}
        st = {k: p[3].clone() for k, p in sp.items()}
        if h.codec is not None:
            h.codec.hold(True)
        h.spill([(gb, 100 + j) for j, gb in enumerate(path[:16])], state=(2, 7))  # the ancestor (16 blocks)
        h.spill([(gb, 100 + j) for j, gb in enumerate(path) if j >= 16], state=(3, 8))  # its child, deduplicated
        used = h.units_used
        h.free_ids([], [7])  # the prune
        assert h.units_used == used - h.state_units and 7 not in h.states and 8 in h.states
        for rnd in range(2 if h.codec is not None else 1):  # coded: raw records, then coded ones
            dst = [4 * (200 + 40 * rnd + j) + j % 4 for j in range(40)]
            h.fill([(100 + j, gb) for j, gb in enumerate(dst)], state=(8, 4))
            for j, gb in enumerate(dst):
                if gb % 4 == 1:
                    for p, want in zip(kv, rows[path[j]]):
                        assert torch.equal(p[gb // 4], want)
            for k, want in st.items():
                assert torch.equal(sp[k][4], want), k
            if h.codec is not None:
                h.codec.hold(False)
                assert h.codec.drain(10)
        h.free_ids([100 + j for j in range(40)], [8])
        assert h.units_used == 0
        if h.codec is not None:
            assert phys_settles(h)
    finally:
        if h.codec is not None:
            h.codec.close()
