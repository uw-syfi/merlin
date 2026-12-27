"""HostArena put / get by run-merged slice copies, and its smallest-first slots (issues 80 / 104): random slot streams
(across chunk boundaries, in any order, with repeats of the same run shape) put / get exactly the bytes the index_select
/ index_copy_ form does. The served paths over it (bitwise vs per-page run_ops, windows, hazards, self-check) are
test_kv_slab_cpu.py."""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.engine import neuron_ops as NO  # noqa: E402


PER_PAGE = [((3, NO.PAGE, 1, 8), torch.float8_e4m3fn), ((3, NO.PAGE, 2), torch.bfloat16), ((3, NO.PAGE), torch.float32)]


def _arena(ch: int, monkeypatch):
    monkeypatch.setattr(NO, "KV_SLAB_CHUNK_BYTES", 1)  # (one page per chunk unless CH is set below)
    A = NO.HostArena(PER_PAGE, [8])
    A.CH = ch
    return A


def _index_rows(A, slots):
    """{chunk: (batch row index, chunk row index)}"""
    out: dict = {}
    for j, s_ in enumerate(slots):
        c, o = divmod(s_, A.CH)
        b, r = out.setdefault(c, ([], []))
        b += range(j * NO.PAGE, (j + 1) * NO.PAGE)
        r += range(o * NO.PAGE, (o + 1) * NO.PAGE)
    return {c: (torch.tensor(b), torch.tensor(r)) for c, (b, r) in out.items()}


def _index_put(A, slots, stg):
    for c, (bi, ri) in _index_rows(A, slots).items():
        for jp, st in enumerate(stg):
            A._u8(A.chunks[c][jp]).index_copy_(1, ri, A._u8(st).index_select(1, bi))


def _index_get(A, slots, stg):
    for c, (bi, ri) in _index_rows(A, slots).items():
        for jp, st in enumerate(stg):
            A._u8(st).index_copy_(1, bi, A._u8(A.chunks[c][jp]).index_select(1, ri))


def _fill_random(t, g):
    u = NO.HostArena._u8(t)
    u.copy_(torch.randint(0, 256, u.shape, generator=g, dtype=torch.uint8))


def test_runs_merge_consecutive_slots_in_a_chunk(monkeypatch):
    A = _arena(4, monkeypatch)
    assert A._runs([0, 1, 2, 3, 4, 5, 9, 8, 10]) == [[0, 0, 0, 4], [1, 0, 4, 2], [2, 1, 6, 1], [2, 0, 7, 1],
                                                    [2, 2, 8, 1]]
    assert A._runs([]) == []


@pytest.mark.parametrize("seed", range(6))
def test_put_get_equal_the_index_form(seed, monkeypatch):
    """The same random spill / fill stream through two arenas; `off` copies in the index form: identical chunks after
    every put, identical staging after every get."""
    rnd = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    ch = rnd.choice([1, 3, 4, 7])
    on, off = _arena(ch, monkeypatch), _arena(ch, monkeypatch)
    hids: list = []
    for step in range(30):
        nb = rnd.choice([1, 2, 5, 8])
        if hids and rnd.random() < 0.4:  # a fill of nb live hids, in a random order
            pick = [rnd.choice(hids) for _ in range(nb)]
            outs = []
            for A, get in ((on, on.get), (off, lambda sl, st: _index_get(off, sl, st))):
                stg = [torch.zeros((sh[0], nb * sh[1]) + tuple(sh[2:]), dtype=torch.uint8).view(dt) if dt == torch.float8_e4m3fn
                       else torch.zeros((sh[0], nb * sh[1]) + tuple(sh[2:]), dtype=dt) for sh, dt in PER_PAGE]
                get([A.slot[h] for h in pick], stg)
                outs.append(stg)
            for a, b in zip(*outs):
                assert torch.equal(NO.HostArena._u8(a), NO.HostArena._u8(b))
            continue
        new = [("h", step, k) for k in range(nb)]  # a spill of nb pages (hids freed and reused)
        if hids and rnd.random() < 0.5:
            for h in rnd.sample(hids, min(len(hids), rnd.randint(1, 4))):
                hids.remove(h)
                on.release(h)
                off.release(h)
        stg = [torch.empty((sh[0], nb * sh[1]) + tuple(sh[2:]), dtype=torch.uint8).view(dt) if dt == torch.float8_e4m3fn
               else torch.empty((sh[0], nb * sh[1]) + tuple(sh[2:]), dtype=dt) for sh, dt in PER_PAGE]
        for t in stg:
            _fill_random(t, g)
        on.put([on.alloc(h) for h in new], stg)
        _index_put(off, [off.alloc(h) for h in new], stg)
        hids += new
        assert on.slot == off.slot and len(on.chunks) == len(off.chunks)
        for ca, cb in zip(on.chunks, off.chunks):
            for a, b in zip(ca, cb):
                assert torch.equal(NO.HostArena._u8(a), NO.HostArena._u8(b))


def test_low_first_slots_stay_consecutive_after_frees(monkeypatch):
    """Freed slots come back smallest first: a batch after scattered frees gets ascending slots, which merge into few
    runs; a slot released inside a window comes back only after its end."""
    A = _arena(64, monkeypatch)
    for i in range(64):
        A.alloc(("a", i))
    for i in (40, 3, 41, 4, 42, 5, 43, 6):  # scattered frees, in a scrambled order
        A.release(("a", i))
    A.begin_window()
    A.release(("a", 10))
    got = [A.alloc(("b", k)) for k in range(8)]
    A.end_window()
    assert got == [3, 4, 5, 6, 40, 41, 42, 43] and len(A._runs(got)) == 2
    assert A.alloc("c") == 10
    A = _arena(64, monkeypatch)
    for i in range(5):
        A.alloc(i)
    A.clear()
    assert [A.alloc(("c", k)) for k in range(5)] == [0, 1, 2, 3, 4]
