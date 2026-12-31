"""glm-agentx-uc-c32 plan 12: the P/D hand-off transport on CPU (service/pd_handoff.py, engine.HandoffXfer).

Round trips of a request's arena pages, indexer rings and KDA state through a real memfd arena: the engine's own
export / import regions run eagerly on CPU pools (GLM's row widths and page size, fewer layers and pages), P's
Exporter writes the record in time-boxed pieces, D's Importer reads committed pieces into staging sets and scatters
them; D's pools must then hold P's bytes exactly (bit patterns compared), and nothing else may change. Also: the
record geometry at GLM's shapes, the arena shared through an fd (another process, /proc/<pid>/fd), the prefault, the
extent allocator, the header counters and the piece scheduler's budget / `upto` / lookahead rules. The device's own
behaviour (copy semantics, overlap with queued work) is the probe's (bench/pd_xfer_probe.py), not these tests'."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from merlin.serving.glm5_flash.neuron.engine import engine as E
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.service import pd_handoff as H

LAYERS, KDA_LAYERS, PAGES, SLOTS, KSLOTS = 3, 5, 8, 5, 7
G = dsa.ARENA_PAGE
Q = G // dsa.KPOOL


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def pools(seed: int):
    """One rank's pools at GLM's row widths (fewer layers / pages / slots): (lats, pks, riks, rigs, convs, ssms)."""
    g = torch.Generator().manual_seed(seed)

    def r(*s, dt=torch.bfloat16):
        return torch.randn(*s, generator=g).to(dt)

    lats = [r(PAGES * G, 512) for _ in range(LAYERS)]
    pks = [r(PAGES * Q, 128) for _ in range(LAYERS)]
    riks = [r(SLOTS, dsa.RING, 128) for _ in range(LAYERS)]
    rigs = [r(SLOTS, dsa.RING, 128) for _ in range(LAYERS)]
    convs = [r(KSLOTS, 3, 3072) for _ in range(KDA_LAYERS)]
    ssms = [r(KSLOTS, 8, 128, 128, dt=torch.float32) for _ in range(KDA_LAYERS)]
    return lats, pks, riks, rigs, convs, ssms


def clone(p):
    return [[t.clone() for t in lst] for lst in p]


def xfer(p, max_pages=2, sets=3, kda_group=2):
    return E.HandoffXfer(torch.device("cpu"), *p, max_pages=max_pages, sets=sets, kda_group=kda_group)


@pytest.fixture
def arena():
    a = H.Arena.create(256 << 20, "pd_test")
    yield a
    a.close()


# ---------------------------------------------------------------------------------------------------- geometry
def test_glm_geometry():
    g = H.Geometry.glm()
    assert g.page_bytes == 26_738_688  # 12 layers x (2048 x 512 + 512 x 128) bf16 (engine.host_unit_bytes)
    assert g.ring_bytes == 49_152
    assert g.kda_bytes == 18_452_480  # 34 x ([3, 3072] bf16 + [8, 128, 128] fp32)
    for off in (g.ring_off, g.conv_off, g.ssm_off, g.pages_off, g.page_off(5), g.slice_bytes(61)):
        assert off % H.ALIGN == 0, off
    assert g.record_bytes(8) == 8 * 26_738_688 + 49_152 + 18_452_480  # the mean request's slowest rank: 232.4 MB
    assert g.slice_bytes(61) >= g.pages_off + 61 * g.page_bytes
    assert [b - a for a, b in g.ssm_groups()] == [4] * 8 + [2]
    assert H.slice_pages_max(484, 8) == 61 and H.slice_pages_max(61, 8) == 8  # 990k and the mean request
    assert H.rank_pages(61, 8, 4) == list(range(4, 61, 8)) and len(H.rank_pages(61, 8, 5)) == 7


def test_geometry_of_pools():
    p = pools(0)
    g = xfer(p).geom
    assert (g.layers, g.kda_layers, g.lat_d, g.pk_d, g.ring_n, g.ring_d) == (LAYERS, KDA_LAYERS, 512, 128, 8, 128)
    assert g.conv == (3, 3072) and g.ssm == (8, 128, 128)
    assert g.page_bytes == LAYERS * (G * 512 + Q * 128) * 2


# ---------------------------------------------------------------------------------------------------- arenas
def test_arena_shared_by_fd(arena):
    """Two mappings of one memfd (attach by fd, open through /proc/self/fd) and another process see one memory."""
    arena.set(4096, 0x1234_5678_9ABC)
    b = H.Arena.attach(os.dup(arena.fd), arena.size)
    c = H.Arena.open_path(f"/proc/{os.getpid()}/fd/{arena.fd}", arena.size)
    try:
        assert b.get(4096) == 0x1234_5678_9ABC and c.get(4096) == 0x1234_5678_9ABC
        c.set(8192, 7)
        assert arena.get(8192) == 7
        code = textwrap.dedent(f"""
            import mmap, os, sys
            fd = int(sys.argv[1])
            m = mmap.mmap(fd, {arena.size}, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            assert int.from_bytes(m[4096:4104], "little") == 0x123456789ABC
            m[12288:12296] = (99).to_bytes(8, "little")
            m.close()
        """)
        subprocess.run([sys.executable, "-c", code, str(arena.fd)], check=True, pass_fds=(arena.fd,), timeout=60)
        assert arena.get(12288) == 99
    finally:
        b.close()
        c.close()


def test_prefault(arena):
    r = H.prefault(arena, sorted(os.sched_getaffinity(0)), threads=2, chunk=32 << 20)
    assert r["method"] in ("madvise", "touch") and r["seconds"] >= 0
    nodes = H.numa_pages(arena)
    if nodes:  # /proc/self/numa_maps readable: every page of the mapping is resident
        assert sum(nodes.values()) * 4096 >= arena.size * 0.99, nodes
    assert arena.get(0) == 0  # the prefault leaves the contents (zeros)
    arena.set(8192, 7)
    r = H.prefault(arena, (), threads=1, start=4096 + 100, end=3 * 4096)  # a range, this process's page tables
    assert r["method"] in ("madvise", "touch") and arena.get(8192) == 7


# ---------------------------------------------------------------------------------------------------- extents
def test_extent_allocator():
    a = H.ExtentAllocator(100 * 4096)
    x = a.alloc(10 * 4096)
    y = a.alloc(20 * 4096 - 5)  # rounded up to whole units
    z = a.alloc(30 * 4096, top=True)
    assert (x, y, z) == (0, 10 * 4096, 70 * 4096)
    assert a.alloc(41 * 4096) is None  # 40 units free in one run: backpressure
    a.free(y)
    assert a.runs() == [(10 * 4096, 60 * 4096)]  # coalesced with the free run after it
    a.free(x)
    assert a.runs() == [(0, 70 * 4096)]
    w = a.alloc(70 * 4096)
    assert w == 0 and a.free_bytes() == 0
    a.free(w)
    a.free(z)
    assert a.runs() == [(0, 100 * 4096)] and a.used == 0
    with pytest.raises(AssertionError):
        a.free(4096)


def test_extent_slices_and_release(arena):
    g = H.Geometry.glm(layers=LAYERS, kda_layers=KDA_LAYERS)
    al = H.ExtentAllocator(arena.size)
    e1 = H.alloc_extent(al, g, 1, ranks=2)
    e2 = H.alloc_extent(al, g, 1, ranks=2)
    assert e1.offset == 0 and e2.offset == e1.nbytes and e1.slice_off(1) == e1.slice_bytes
    s = [H.Slice(arena, e1.slice_off(t), g) for t in range(2)]
    for x in s:
        x.begin(rid=5, npages=1)
    assert not H.extent_done(arena, e1)
    s[0].set(H.C_DONE, 1)
    assert not H.extent_done(arena, e1)
    s[1].set(H.C_DONE, 1)
    assert H.extent_done(arena, e1)
    al.free(e1.offset)
    assert H.alloc_extent(al, g, 1, ranks=2).offset == 0  # the freed extent is reused first fit


def test_slice_header(arena):
    g = H.Geometry.glm(layers=LAYERS, kda_layers=KDA_LAYERS)
    s = H.Slice(arena, 0, g)
    assert not s.valid()
    s.set(H.C_PAGES, 9)  # a previous occupant's counters
    s.begin(rid=77, npages=3)
    assert s.valid() and s.rid() == 77 and s.npages() == 3
    assert [s.get(c) for c in (H.C_PAGES, H.C_TAIL, H.C_IMPORTED, H.C_DONE)] == [0, 0, 0, 0]


# ---------------------------------------------------------------------------------------------------- round trips
def check_moved(src, dst, before, sp, dp, s_slot, d_slot):
    """dst holds src's pages sp at dp, src's rings / KDA of s_slot at d_slot; everything else of dst as before."""
    lats, pks, riks, rigs, convs, ssms = src
    dl, dk, dri, drg, dc, ds = dst
    bl, bk, bri, brg, bc, bs = before
    for i in range(LAYERS):
        for a, b in zip(sp, dp):
            assert same(dl[i][b * G:(b + 1) * G], lats[i][a * G:(a + 1) * G]), (i, a, b)
            assert same(dk[i][b * Q:(b + 1) * Q], pks[i][a * Q:(a + 1) * Q]), (i, a, b)
        for b in range(PAGES):
            if b not in dp:
                assert same(dl[i][b * G:(b + 1) * G], bl[i][b * G:(b + 1) * G]), ("untouched page", i, b)
                assert same(dk[i][b * Q:(b + 1) * Q], bk[i][b * Q:(b + 1) * Q]), ("untouched page", i, b)
        assert same(dri[i][d_slot], riks[i][s_slot]) and same(drg[i][d_slot], rigs[i][s_slot]), i
        for sl in range(SLOTS):
            if sl != d_slot:
                assert same(dri[i][sl], bri[i][sl]) and same(drg[i][sl], brg[i][sl]), (i, sl)
    for k in range(KDA_LAYERS):
        assert same(dc[k][d_slot], convs[k][s_slot]) and same(ds[k][d_slot], ssms[k][s_slot]), k
        for sl in range(KSLOTS):
            if sl != d_slot:
                assert same(dc[k][sl], bc[k][sl]) and same(ds[k][sl], bs[k][sl]), (k, sl)


def run_roundtrip(arena, gather_pages, max_pages, budget_s, sp, dp, interleave=True, scribble=False, sets=3):
    P, D = pools(1), pools(2)
    before = clone(D)
    xp, xd = xfer(P, max_pages=max_pages, sets=sets), xfer(D, max_pages=max_pages, sets=sets)
    g = xp.geom
    al = H.ExtentAllocator(arena.size)
    ext = H.alloc_extent(al, g, len(sp), ranks=1)
    sp_slice, sd_slice = H.Slice(arena, ext.slice_off(0), g), H.Slice(arena, ext.slice_off(0), g)
    imp = H.Importer(xd, sd_slice, dp, slot=3, max_pages=max_pages)
    assert imp.piece(0)["kind"] is None  # no record yet: nothing to import
    exp = H.Exporter(xp, sp_slice, sp, slot=1, gather_pages=gather_pages, rid=11)
    commits, stage, kinds = [], 0, []

    def scrib(v):
        v.zero_() if v.dtype != torch.bfloat16 else v.fill_(-1.0)

    for _ in range(10_000):
        if exp.done and imp.done:
            break
        if not exp.done:
            exp.piece(budget_s)
            commits.append((sp_slice.get(H.C_PAGES), sp_slice.get(H.C_TAIL)))
        if interleave or exp.done:
            r = imp.piece(stage, scribble=scrib if scribble else None)
            if r["kind"] is not None:
                kinds.append((r["kind"], r.get("n")))
                stage += 1
    assert exp.done and imp.done, "the round trip made no progress"
    # P's counters only grow, pages in order, the tail last
    assert commits == sorted(commits) and commits[-1] == (len(sp), 1)
    assert sd_slice.get(H.C_IMPORTED) == len(sp) and sd_slice.get(H.C_DONE) == 1
    assert H.extent_done(arena, ext)
    assert kinds[-1] == ("tail", None) and sum(n for k, n in kinds if k == "pages") == len(sp)
    assert all(n <= max_pages for k, n in kinds if k == "pages")
    check_moved(P, D, before, sp, dp, 1, 3)
    if not scribble:  # the record holds P's bytes in the documented layout
        for j, a in enumerate(sp):
            for i in range(LAYERS):
                v = sp_slice.page_layer(j, i)
                assert same(v[:G * 512].view(G, 512), P[0][i][a * G:(a + 1) * G])
                assert same(v[G * 512:].view(Q, 128), P[1][i][a * Q:(a + 1) * Q])
        r = sp_slice.rings()
        assert all(same(r[i, 0, 0], P[2][i][1]) and same(r[i, 1, 0], P[3][i][1]) for i in range(LAYERS))
        assert all(same(sp_slice.conv()[k, 0], P[4][k][1]) and same(sp_slice.ssm()[k, 0], P[5][k][1])
                   for k in range(KDA_LAYERS))
    return exp, imp


@pytest.mark.parametrize("gather_pages,max_pages,budget", [(2, 2, 0.0), (1, 2, 1e9), (3, 2, 0.0), (8, 8, 1e9),
                                                           (4, 1, 0.0)])
def test_roundtrip_streamed(arena, gather_pages, max_pages, budget):
    """P exports in pieces while D imports what is committed (interleaved): pages remapped, slots remapped."""
    run_roundtrip(arena, gather_pages, max_pages, budget, sp=[1, 2, 3, 5, 6], dp=[7, 4, 2, 0, 1])


def test_roundtrip_after_export(arena):
    """D starts after the whole record is committed (the decode pool had no seat yet)."""
    run_roundtrip(arena, 2, 2, 0.0, sp=[1, 2, 3], dp=[4, 5, 6], interleave=False)


def test_roundtrip_one_page_tail(arena):
    """The tail of a request: one page + rings + KDA."""
    run_roundtrip(arena, 2, 2, 0.0, sp=[6], dp=[2])


def test_scribble_after_h2d(arena):
    """The host source is overwritten right after each H2D copy returned (the extent may be reused once D is DONE):
    D's bytes are those of the copies."""
    run_roundtrip(arena, 2, 2, 0.0, sp=[1, 2, 3, 4], dp=[5, 6, 7, 3], scribble=True)


def test_one_staging_set(arena):
    """A synchronous importer (each scatter runs before the next piece) needs one set."""
    run_roundtrip(arena, 2, 2, 0.0, sp=[1, 2, 3], dp=[4, 5, 6], sets=1)


# ---------------------------------------------------------------------------------------------------- pieces
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0  # every reading advances one "second"
        return self.t


def test_exporter_budget_upto_ahead(arena):
    P = pools(3)
    xp = xfer(P)
    g = xp.geom
    s = H.Slice(arena, 0, g)
    exp = H.Exporter(xp, s, [1, 2, 3, 4], slot=2, gather_pages=2, clock=FakeClock())
    n_items = [2 * LAYERS, 2 * LAYERS, 1, 1 + len(g.ssm_groups())]
    # tick 0: launches unit 0; upto -1 reads nothing (no waited region follows it yet)
    r = exp.piece(budget_s=100.0, upto=-1, tick=0)
    assert r["launched"] and r["bytes"] == 0 and len(exp.items) == n_items[0]
    # tick 1: unit 1 launched (one unread unit < ahead 2); upto 0 makes unit 0 readable; budget 0 reads one item
    r = exp.piece(budget_s=0.0, upto=0, tick=1)
    assert r["launched"] and r["bytes"] == g.layer_elems * 2 and len(exp.items) == n_items[0] + n_items[1] - 1
    # ahead: two units unread -> no launch; read the rest of unit 0 (tick 0 <= upto 0), not unit 1 (tick 1)
    r = exp.piece(budget_s=1e9, upto=0, tick=2)
    assert not r["launched"] and len(exp.items) == n_items[1] and s.get(H.C_PAGES) == 2
    exp.finish()
    assert exp.done and s.get(H.C_PAGES) == 4 and s.get(H.C_TAIL) == 1
    assert exp.stats["items"] == sum(n_items) and exp.stats["bytes"] == g.record_bytes(4)


def test_importer_waits_for_commits(arena):
    P, D = pools(4), pools(5)
    xp, xd = xfer(P), xfer(D)
    g = xp.geom
    s = H.Slice(arena, 0, g)
    exp = H.Exporter(xp, s, [1, 2, 3], slot=1, gather_pages=1)
    imp = H.Importer(xd, H.Slice(arena, 0, g), [4, 5, 6], slot=2, max_pages=2)
    assert imp.piece(0)["kind"] is None  # begun, nothing committed
    exp.launch()
    exp.read()
    r = imp.piece(0)
    assert r["kind"] == "pages" and r["n"] == 1
    exp.finish()
    assert [imp.piece(k)["kind"] for k in (1, 2, 3)] == ["pages", "tail", None]
    assert imp.done and s.get(H.C_DONE) == 1


def test_engine_handoff_lists():
    """Engine.handoff builds the transport over the engine's pools: arena layers in `_arena_lists` order (DSA layers,
    then the MTP layer), the rings of the same layers (the MTP ring: mpools[1:3]), the KDA layers' live pools."""
    p = pools(6)
    eng = object.__new__(E.Engine)
    eng.layers = [0, 1, 2, 3, 4, 5, 6]
    dsa_l, kda_l = [2, 5], [0, 1, 3, 4, 6]
    eng.lat = {L: p[0][i] for i, L in enumerate(dsa_l)}
    eng.pk = {L: p[1][i] for i, L in enumerate(dsa_l)}
    eng.ik = {L: p[2][i] for i, L in enumerate(dsa_l)}
    eng.ig = {L: p[3][i] for i, L in enumerate(dsa_l)}
    eng.mpools = (p[0][2], p[2][2], p[3][2], p[1][2])
    eng.conv = {L: p[4][i] for i, L in enumerate(kda_l)}
    eng.ssm = {L: p[5][i] for i, L in enumerate(kda_l)}
    eng.dev, eng._fn = torch.device("cpu"), {}

    class Cfg:
        arena_tokens = PAGES * G

    eng.ecfg = Cfg()
    x = eng.handoff()
    for got, want in zip((x.lats, x.pks, x.riks, x.rigs, x.convs, x.ssms), p):
        assert len(got) == len(want) and all(a is b for a, b in zip(got, want))
    assert eng.handoff() is x
    # one export + import through the Engine methods (eager regions: Engine._compiled with rt.compile is the device
    # path; here the transport's compile hook is swapped for the eager functions)
    x._compile = lambda name, fn: fn
    a = H.Arena.create(64 << 20, "pd_test_engine")
    try:
        s = H.Slice(a, 0, x.geom)
        job = eng.export_begin(s, [1, 2], slot=1)
        while not job.done:
            eng.export_piece(job, 1e9)
        D = pools(7)
        xd = xfer(D)
        imp = H.Importer(xd, H.Slice(a, 0, x.geom), [3, 4], slot=2)
        k = 0
        while not imp.done:
            assert imp.piece(k)["kind"] is not None
            k += 1
        for i in range(LAYERS):
            assert same(D[0][i][3 * G:5 * G], p[0][i][1 * G:3 * G])
        del s, imp, job
    finally:
        a.close()


def test_kda_import_forms_all_slots():
    """The static-slot import writes exactly what r_kda_scatter writes, at each of the 17 KDA slots."""
    g = torch.Generator().manual_seed(9)
    convs = [torch.randn(17, 3, 3072, generator=g).to(torch.bfloat16) for _ in range(2)]
    ssms = [torch.randn(17, 8, 128, 128, generator=g) for _ in range(2)]
    gconv = torch.randn(2, 1, 3, 3072, generator=g).to(torch.bfloat16)
    gssm = torch.randn(2, 1, 8, 128, 128, generator=g)
    for slot in range(17):
        dst = torch.tensor([slot], dtype=torch.int32)
        want = clone([convs, ssms])
        E.r_kda_scatter(*want, dst, gconv, gssm)
        assert not same(want[1][0][slot], ssms[0][slot])
        got = clone([convs, ssms])
        assert torch.equal(E.r_kda_unpack_static(*got, dst, gconv, gssm, slot), dst)
        assert all(same(a, b) for a, b in zip(got[0] + got[1], want[0] + want[1])), slot


def test_kda_import_fallback(capsys):
    """The import is the static form; a static region that fails to compile turns it to r_kda_scatter for good, with
    a loud line, and the bytes stay equal; an execution error is raised, not fallen back from."""
    from torch._dynamo.exc import BackendCompilerFailed

    p = pools(11)
    ref, x = clone(p), xfer(p)
    calls = []

    def compile_fn(name, fn):
        def broken(*a):
            calls.append(name)
            raise BackendCompilerFailed(fn, RuntimeError("neuronx-cc compilation exit 70"), None)

        return broken if name.startswith("pd_kda_unpack_s") else fn

    x._compile = compile_fn
    assert x.kda_form == "static" and x.kda_fallback is None
    _, cb, sb = x.staging_tail(0)
    cb.copy_(torch.randn(cb.shape).to(cb.dtype))
    sb.copy_(torch.randn(sb.shape))
    x.unpack_kda(0, 3)
    assert calls == ["pd_kda_unpack_s3"] and x.kda_form == "scatter" and "BackendCompilerFailed" in x.kda_fallback
    assert "PD_KDA_FALLBACK pd_kda_unpack_s3" in capsys.readouterr().out
    E.r_kda_scatter(ref[4], ref[5], torch.tensor([3], dtype=torch.int32), cb, sb)
    assert all(same(a, b) for a, b in zip(p[4] + p[5], ref[4] + ref[5]))
    x.unpack_kda(0, 5, "static")  # after a fallback "static" is the scatter too: no second compile
    assert calls == ["pd_kda_unpack_s3"] and x.static_slots() == []

    def nrt_error(*a):
        raise RuntimeError("NRT exec")

    y = xfer(pools(12))
    y._compile = lambda name, fn: nrt_error if name.startswith("pd_kda_unpack_s") else fn
    with pytest.raises(RuntimeError, match="NRT exec"):
        y.unpack_kda(0, 1)
    assert y.kda_fallback is None and y.kda_form == "static"
    z = xfer(pools(13))
    z.unpack_kda(0, 2)
    z.unpack_kda(1, 6)
    assert z.static_slots() == [2, 6] and z.kda_fallback is None
