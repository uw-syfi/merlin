"""CPU: plan 57's hand-off transport (engine/pd_wire.py, service/pd_arena.py, service/pd_rank.ArenaIO and the
hand-off self-tests) over plan 48's real export / import (engine/pd_export.py) on test_pd_export's engine shells
(TP4 x kv_shards 2, a bf16 and an fp32 GDN conv state, one QSA layer, a PLE conv pool, optionally the MTP layer).

Every core's record of request A's delta goes engine -> pd_wire bytes in a memfd arena at a router-sized extent ->
another engine's import, and must match test_pd_export's direct import bitwise (rows, ring, state, the next chunk);
the geometry derived from the pools predicts the packed size exactly; the router's ngram_ctx convention equals the
export's; the startup self-tests pass on the real export / import code (safeguard 1 must not fail on a test bug).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export as X
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.service import pd_arena
from merlin.serving.qwen3_8_flash_next.service import pd_rank

from .test_pd_export import (A_CHUNKS, ID, NEXT, QSA_LAYER, S, TP, _assert_same, _chunk, _dest, _next_chunk_same,
                             _rows, _shell, _source, _two_shards)  # noqa: F401 - _two_shards: autouse fixture

END = sum(A_CHUNKS)


def _engine(e):
    """Give a test_pd_export shell the Engine methods the service's adapters call."""
    e.export_request = lambda r, c0=0, meta=None: X.export_record(e, r, c0, meta, **ID)
    e.import_request = lambda meta, arrays, group, r=None, rid=None, prefix=None: X.import_record(
        e, meta, arrays, group=group, r=r, rid=rid, prefix=prefix, **ID)
    e.new_request = lambda group=0, rid=None, prefix=None: e.state.allocs[group].new_request(rid, prefix)
    e.alloc = lambda g: e.state.allocs[g]
    e.release = lambda r: e.state.allocs[r.group].release(r)
    e.ecfg = SimpleNamespace(**vars(e.ecfg), pd_mtp="qsa_cache.Lmtp" in e.state.pools)
    return e


@pytest.fixture
def arenas():
    a = pd_arena.create(TP, 64 * pd_arena.UNIT)
    yield a
    for x in a:
        x.close()


@pytest.mark.parametrize("mtp", [False, True])
def test_geometry_from_the_real_pools_sizes_every_record_exactly(mtp):
    for t in range(TP):
        src, ra = _source(t, mtp=mtp)
        if mtp:
            ra.drafts = [777]
        geom = pd_wire.geometry(src)
        assert pd_wire.layer_args(geom) == X.record_layers(src)
        meta, arrays = X.export_record(src, ra, meta={"session": None}, **ID)
        specs = {n: (d, tuple(s)) for n, d, s in pd_wire.array_specs(geom, 0, END, t)}
        assert specs == {n: (str(a.dtype).removeprefix("torch."), tuple(a.shape)) for n, a in arrays.items()}
        assert pd_wire.check(meta, arrays, geom) == []
        buf = bytearray(pd_wire.record_nbytes(geom, 0, END, t))
        assert pd_wire.pack(buf, 0, len(buf), meta, arrays, geom) == len(buf)
        assert len(buf) <= pd_wire.extent_nbytes(geom, 0, END, TP)


@pytest.mark.parametrize("mtp", [False, True])
def test_arena_transport_imports_bitwise(arenas, mtp):
    """Every core: export through ArenaIO into its arena at the router's extent, import through ArenaIO from the
    same bytes into another engine (a decode-side ring of 8 with MTP): bitwise equal to the source, next chunk too."""
    handles = pd_arena.handles(arenas, spawning=False)
    alloc = pd_arena.ExtentAllocator(arenas[0].nbytes // pd_arena.UNIT)
    geom = pd_wire.geometry(_shell(0, mtp=mtp))
    off, nbytes = alloc.alloc(pd_wire.extent_nbytes(geom, 0, END, TP))
    for t in range(TP):
        src, ra = _source(t, mtp=mtp)
        _engine(src)
        if mtp:
            ra.drafts = [777]
        io_p = pd_rank.ArenaIO(src, SimpleNamespace(arenas=handles))
        seq = SimpleNamespace(req=ra, rid=ra.rid, temperature=0.0, top_k=0, top_p=1.0, seed=None)
        n = io_p.export_to_arena(seq, dict(rid=ra.rid, c0=0, offset=off, nbytes=nbytes))
        assert 0 < n <= nbytes
        tokens = list(range(1000, 1000 + END))  # the router's import record (pd_runtime._prefill_exported)
        imp = dict(op="import", rid=ra.rid, c0=0, c1=END, offset=off, nbytes=nbytes, y1=4242,
                   drafts=[777] if mtp else [], ngram_ctx=tokens[END - 2:END], emit_y1=True)
        dst = _engine(_dest(t, ring=2 * Q.RATIO if mtp else Q.RATIO, mtp=mtp))
        io_d = pd_rank.ArenaIO(dst, SimpleNamespace(arenas=handles))
        rd = io_d.import_from_arena(SimpleNamespace(rid=ra.rid), imp, group=0, prefix=None)
        assert (rd.seq_len, rd.next_tok, rd.drafts) == (END, 4242, [777] if mtp else [])
        for L in ((QSA_LAYER, "mtp") if mtp else (QSA_LAYER,)):
            _assert_same(_rows(src, ra, END, L), _rows(dst, rd, END, L), ("arena", t, L))
        _next_chunk_same(src, ra, dst, rd, ("arena next chunk", t))
        assert pd_arena.touched_bytes(arenas[t]) > 0  # the record was written into arena t


def test_arena_import_refuses_a_record_of_another_request(arenas):
    handles = pd_arena.handles(arenas, spawning=False)
    src, ra = _source(1)
    _engine(src)
    io_p = pd_rank.ArenaIO(src, SimpleNamespace(arenas=handles))
    io_p.export_to_arena(SimpleNamespace(req=ra, temperature=0.0, top_k=0, top_p=1.0, seed=None),
                         dict(rid=ra.rid, c0=0, offset=0, nbytes=20 * pd_arena.UNIT))
    dst = _engine(_dest(1))
    io_d = pd_rank.ArenaIO(dst, SimpleNamespace(arenas=handles))
    imp = dict(rid=ra.rid, c0=0, c1=END, offset=0, nbytes=20 * pd_arena.UNIT, y1=4243, drafts=[],
               ngram_ctx=[1000 + END - 2, 1000 + END - 1])
    with pytest.raises(ValueError, match="y1"):
        io_d.import_from_arena(SimpleNamespace(rid=ra.rid), imp, group=0, prefix=None)


@pytest.mark.parametrize("mtp", [False, True])
def test_startup_selftests_pass_on_the_real_export_and_import(arenas, mtp):
    handles = pd_arena.handles(arenas, spawning=False)
    for t in range(TP):
        pre = _engine(_shell(t, mtp=mtp))
        out = pd_rank.selftest_export(pre, pd_rank.ArenaIO(pre, SimpleNamespace(arenas=handles)), log=lambda *a: 0)
        assert out["ok"] and all(not a.requests for a in pre.state.allocs)
        dec = _engine(_shell(t, ring=2 * Q.RATIO if mtp else Q.RATIO, mtp=mtp))
        out = pd_rank.selftest_import(dec, pd_rank.ArenaIO(dec, SimpleNamespace(arenas=handles)), log=lambda *a: 0)
        assert out["ok"] and out["roundtrip"] and all(not a.requests for a in dec.state.allocs)


def test_pd_record_schema_is_plan_56s():
    """The record schema stays plan 56's file unchanged (sha-256 of engine/pd_record.py at 33a9680 and 103a4a3)."""
    import hashlib
    from pathlib import Path

    h = hashlib.sha256(Path(PR.__file__).read_bytes()).hexdigest()
    assert h == "739c08d9086ffcb7b1460439792c085e813b72cf9cffca0f8b6f140d9b4e0137"
