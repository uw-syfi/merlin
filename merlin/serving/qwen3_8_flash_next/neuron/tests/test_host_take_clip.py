"""Plan 117 part A (served): the coded store's row gathers over fragmented records (CodedStore._read) take with
mode='clip' after an explicit range check, instead of numpy's default mode='raise', which buffers `out` through a
fresh temporary.

- take_rows gives np.take's bytes (mode='raise') for every index form (sorted, unsorted, duplicates, negatives, empty)
  into contiguous and strided outs; an index out of range raises the same IndexError before any write (out as it
  was), for positive and negative indices; negative indices wrap (mode='clip' alone would map them to row 0).
- Through the stores: CodedStore records over fragmented pages (the take branch), and HostKV's restores (one restore
  slice and a partial one) through the coded store.
"""

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_codec as HC

from .test_host_codec import _store
from .test_host_kv import pools, store

U = 4096 + 512


def _src(n=40, unit=U, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, unit), dtype=np.uint8)


@pytest.mark.parametrize("view64", [False, True])
def test_take_rows_equals_np_take(view64):
    rng = np.random.default_rng(1)
    src = _src()
    s = src.view(np.int64) if view64 else src
    for idx in (np.arange(40), rng.integers(0, 40, 64), np.sort(rng.integers(0, 40, 17)), np.array([3, 3, 3]),
                np.array([-1, 0, -40, 39]), np.array([], np.intp), [5, 2, -3], rng.integers(-40, 40, 23).astype(np.int32)):
        want = np.take(s, idx, axis=0)
        for strided in (False, True):
            buf = np.full((2 * len(want),) + s.shape[1:], 7, s.dtype)
            out = buf[::2] if strided else buf[:len(want)]
            got = HC.take_rows(s, idx, out)
            assert got is out and np.array_equal(out, want)
            if strided:
                assert (buf[1::2] == 7).all()  # nothing between the rows written


@pytest.mark.parametrize("bad", [[0, 40], [41], [-41, 2], [1, 2, 3, 1000]])
def test_take_rows_out_of_range_raises_as_mode_raise_before_any_write(bad):
    src = _src()
    with pytest.raises(IndexError, match="out of bounds for axis 0 with size 40"):
        np.take(src, np.array(bad), axis=0)  # mode='raise': the error take_rows reproduces
    out = np.full((len(bad), U), 9, np.uint8)
    with pytest.raises(IndexError, match="out of bounds for axis 0 with size 40"):
        HC.take_rows(src, np.array(bad), out)
    assert (out == 9).all()


def test_coded_store_fragmented_records_round_trip():
    s = _store(pages=512, start=False)
    try:
        rng = np.random.default_rng(5)
        for pages in (np.arange(0, 2 * HC.MAX_RUNS + 2, 2, dtype=np.int32),
                      np.arange(300, 300 + 3 * 40, 3, dtype=np.int32)[:30]):
            assert HC._runs(pages) is None  # the take branch
            n = (len(pages) - 1) * HC.PAGE + 123
            data = rng.integers(0, 256, n, dtype=np.uint8)
            s._write(pages, data)
            blob = HC._Blob(pages, None, n, False)
            out = np.zeros(n + 7, np.uint8)
            assert np.array_equal(s._read(blob, out), data)
    finally:
        s.close()


def test_hostkv_restores_through_the_coded_store():
    """HostKV spill -> fill (one restore slice and a partial one) through the coded store, raw records and coded
    ones: every own-shard block and the state come back bit for bit."""
    kv, sp, bp = pools()
    h = store(kv, sp, bp, shard=1, shards=4, chunk=8, coded=True)
    try:
        path = [4 * (10 + j) + j % 4 for j in range(44)]
        own = [gb // 4 for gb in path if gb % 4 == 1]
        before = {lb: [p[lb].clone() for p in kv] for lb in own}
        h.codec.hold(True)
        h.spill([(gb, 100 + j) for j, gb in enumerate(path)], state=(2, 7))
        st_before = [sp[k][2].clone() for k in sp]
        for rnd in range(2):  # raw records, then coded ones
            dst = [4 * (200 + 44 * rnd + j) + j % 4 for j in range(44)]
            h.fill([(100 + j, gb) for j, gb in enumerate(dst)], state=(7, 4))
            for j, gb in enumerate(dst):
                if gb % 4 == 1:
                    for p, want in zip(kv, before[path[j] // 4]):
                        assert torch.equal(p[gb // 4], want)
            for k, want in zip(sp, st_before):
                assert torch.equal(sp[k][4], want)
            h.codec.hold(False)
            assert h.codec.drain(10)
        h.free_ids([100 + j for j in range(44)], [7])
    finally:
        h.codec.close()
