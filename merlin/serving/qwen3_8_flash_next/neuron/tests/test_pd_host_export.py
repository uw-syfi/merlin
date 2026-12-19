"""CPU: plan 96's host-sourced P->D export (pd_export.ExportPacker's host job). A request's own blocks below c_h are
copied from the rank's host tier (HostKV units) instead of gathered from the device; the extent's bytes must equal
pd_wire.pack of export_record's record of the same request bit for bit (padding included), for random (c0, c_h, c1),
every TP rank of a kv_shards-2 group (both shards), bf16 / FP8 / mixed-dtype QSA pools (the host unit's dtype groups
reorder the pools; its string-sorted layers differ from the record's numeric order), the raw arena and the zstd-coded
store (EngineConfig.host_codec), before and after encoding, on a HostPlane worker or inline."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export as X
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire
from merlin.serving.qwen3_8_flash_next.neuron.engine.host_plane import HostPlane
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as qsa_sh

BF, F8 = torch.bfloat16, torch.float8_e4m3fn
TP, S = 4, 2
NB, NS = 160, 6  # pool rows per shard; state slots
HC = 8  # host slice (HostKV.chunk): several slices per export
XC = 2  # device export chunk (blocks per gather)
LAYERS = ("L3", "L11", "Lmtp")  # HostKV orders them L11, L3, Lmtp (sorted names); the record L3, L11, mtp
HK, HV, DK, DV = 8, 24, 16, 16
CFG = SimpleNamespace(eos_token_id=7, ngram_size=3, gdn_num_k_heads=HK, gdn_num_v_heads=HV, gdn_k_dim=DK,
                      gdn_v_dim=DV)
ECFG = SimpleNamespace(tp=TP, num_slots=NS, num_blocks=NB, kv_shards=S, snapshot_bank=0, slots_per_request=1)
DIMS = gdn_ops.GDNDims(hidden=64, hk=HK // TP, hv=HV // TP, dk=DK, dv=DV, kconv=4)
ID = dict(compile_fn=lambda f: f)
DTYPES = {"bf16": (BF, None), "fp8": (F8, None), "mixed": (F8, BF)}  # (k / v, comp)


@pytest.fixture(autouse=True)
def _two_shards():
    old = qsa_sh.KV_SHARDS
    qsa_sh.configure(S)
    yield
    qsa_sh.configure(old)


def _fill(p: torch.Tensor, g: torch.Generator) -> None:
    p.copy_((torch.randn(p.shape, generator=g) * 0.5).to(p.dtype))  # finite values in every dtype


def shell(tp_rank: int, dtypes: str = "fp8", codec=None, seed: int = 0) -> SimpleNamespace:
    """A prefill core's pools (3 QSA layers + GDN / PLE state, random contents), allocators for 2 groups and its host
    tier (HostKV over the engine's pool order; codec: None raw, or True: zstd-coded KV)."""
    kd, cd = DTYPES[dtypes]
    g = torch.Generator().manual_seed(seed * 100 + tp_rank)
    pools = {}
    for L in LAYERS:
        c = Q.new_cache(NB, 1, "cpu", dtype=kd, comp_dtype=cd)
        for p in c.values():
            _fill(p, g)
        pools[f"qsa_cache.{L}"] = c
    for i, dt in ((0, BF), (2, torch.float32)):
        pools[f"gdn_conv.L{i}"], pools[f"gdn_ssm.L{i}"] = gdn_ops.new_state_pools(NS, DIMS, "cpu", dt)
        _fill(pools[f"gdn_conv.L{i}"], g)
        _fill(pools[f"gdn_ssm.L{i}"], g)
    pools["ple_conv.L2"] = torch.zeros(NS, 9, 64, dtype=BF)
    _fill(pools["ple_conv.L2"], g)
    caches = {k: p for k, p in pools.items() if k.startswith("qsa_cache.")}
    kv = [caches[k][kind] for k in sorted(caches) for kind in H.HOST_KV_KINDS_NORAW]  # Engine's host tier order
    slot = {k: v for k, v in pools.items() if k.startswith(("gdn_", "ple_"))}
    unit = sum(p[0].numel() * p.element_size() for p in kv)
    host = H.HostKV(kv, slot, {}, shard=tp_rank % S, shards=S, budget_bytes=4 * NB * unit, device="cpu",
                    compile_fn=lambda f: f, wait_fn=lambda x: None, chunk=HC, log=lambda *a: None, coded=bool(codec))
    return SimpleNamespace(ecfg=ECFG, cfg=CFG, state=SimpleNamespace(pools=pools, allocs=[Alloc(ECFG, CFG, gg)
                                                                                           for gg in range(2)]),
                           own=0, kv_shards=S, kv_shard=tp_rank % S, tp_rank=tp_rank, rank=tp_rank, world=2 * TP,
                           n_groups=2, _h2d=lambda t: t, launches=0, host=host)


def request(sh, c1: int, other: int = 37):
    """Request A of c1 tokens in group 0 after another request's blocks (A's block ids interleave)."""
    a = sh.state.allocs[0]
    rb = a.new_request()
    a.ensure_blocks(rb, other * 32)
    ra = a.new_request()
    a.ensure_blocks(ra, c1)
    a.advance(ra, [1000 + i for i in range(c1)])
    ra.next_tok, ra.drafts = 4242, [17]
    return ra


def spill(sh, ra, nblk: int, hb0: int = 5000) -> list[int]:
    """A's first nblk blocks into the host tier (each rank its own shard's); their host ids by logical block."""
    hbs = [hb0 + j for j in range(nblk)]
    sh.host.spill([(ra.blocks[j], hbs[j]) for j in range(nblk)])
    sh.host.flush_spills()
    return hbs


def garbage(n: int, seed: int) -> bytearray:
    return bytearray(torch.randint(0, 256, (n,), generator=torch.Generator().manual_seed(seed),
                                   dtype=torch.uint8).numpy().tobytes())


def want_bytes(sh, ra, c0: int, geom, off: int, cap: int, seed: int):
    m, arrays = X.export_record(sh, ra, c0, meta={"session": "s0", "seed": 3}, **ID)
    buf = garbage(off + cap, seed)
    return buf, pd_wire.pack(buf, off, cap, m, arrays, geom)


def host_export(sh, ra, c0: int, c_h: int, hbs: list, geom, off: int, cap: int, seed: int, plane=None,
                copy_into: bool = False, budget: float = 0.0):
    """export2's final form with the host span: a begin without chunks (host job started), then one chunk launched
    per piece, each piece reading what the earlier ones launched; finish."""
    buf = garbage(off + cap, seed)
    b = X.export_record_begin(sh, ra, c0, meta={"session": "s0", "seed": 3}, chunks=0, chunk=XC,
                              host=dict(c_h=c_h, hbs=hbs[c0 // 32:c_h // 32]), **ID)
    pk = X.ExportPacker(sh, b, buf, off, cap, geom, tick=0, copy_into=copy_into, host_plane=plane,
                        host_stage=[None])
    tick = 0
    while X.export_chunks_left(b["job"]):
        tick += 1
        X.export_more(sh, b["job"], 1)
        pk.queue(tick)
        pk.piece(budget, tick - 1)
    while pk.piece(budget):
        pass
    n = pk.finish()
    return buf, n, pk, b


def spans(rng: random.Random, k: int):
    """k random (c0, c_h, c1): c0 and c_h 32-aligned, c0 < c_h < c1 (a restore leaves a token to compute)."""
    out = [(0, 32, 33), (0, 64 * 32, 64 * 32 + 1), (32, 9 * 32, 9 * 32 + 31)]  # edges: one block, a full slice
    while len(out) < k:
        c1 = rng.randrange(40, 70 * 32)
        c_h = 32 * rng.randrange(1, (c1 - 1) // 32 + 1)
        c0 = 32 * rng.randrange(0, c_h // 32)
        out.append((c0, c_h, c1))
    return out[:k]


@pytest.mark.parametrize("codec", [None, True], ids=["raw", "coded"])
@pytest.mark.parametrize("dtypes", ["fp8", "mixed", "bf16"])
def test_host_sourced_export_is_pack_of_export_record(codec, dtypes):
    """For random (c0, c_h, c1) and every TP rank: the extent's bytes with the host span equal pack(export_record) of
    the same request bit for bit; the device reads only the own blocks from c_h on (plus state and open keys); the
    host job copies exactly the own blocks of [c0, c_h)."""
    rng = random.Random(f"{codec}-{dtypes}")
    plane = HostPlane("test-export-host")
    try:
        for t in range(TP):
            sh = shell(t, dtypes, codec, seed=len(dtypes))
            for i, (c0, c_h, c1) in enumerate(spans(rng, 6)):
                ra = request(sh, c1, other=3 + i)
                hbs = spill(sh, ra, c_h // 32, hb0=10_000 * (i + 1))
                if codec is True and i % 2:
                    assert sh.host.codec.drain(30.0)  # encoded records too (the others: raw records before encoding)
                geom = pd_wire.geometry_from_pools(sh.state.pools, S)
                cap = pd_wire.record_nbytes(geom, c0, c1, t) + 512
                off = 64 * (i % 3)
                want, n = want_bytes(sh, ra, c0, geom, off, cap, seed=i)
                got, n2, pk, b = host_export(sh, ra, c0, c_h, hbs, geom, off, cap, seed=i,
                                             plane=plane if i % 3 else None, copy_into=bool(i % 2))
                own_host = [j for j in range(c0 // 32, c_h // 32) if j % S == t % S]
                assert n2 == n and b["job"] == {}
                assert bytes(got) == bytes(want), (t, c0, c_h, c1)
                assert pk.hstats["rows"] == pk.n_host == len(own_host)
                unit_cols = sum(w for _, w in X._host_unit_cols(sh.host, [sh.state.pools[f"qsa_cache.{L}"][k]
                                                                          for L in LAYERS for k in X.KINDS]))
                assert pk.hstats["bytes"] == len(own_host) * unit_cols
                sh.host.free_ids(hbs, [])
                for a in sh.state.allocs:
                    for r in list(a.requests.values()):
                        a.release(r)
            if codec is True:
                assert sh.host.codec._inline is None  # the export decoded one block per call: no shared pool use
                sh.host.codec.close()
    finally:
        plane.close()


def test_the_host_job_reads_coded_kv_one_block_per_call():
    """decodes_kv: KV records decoded on reads (plan 71's CodedStore coding KV records) make the host job read one
    block per call (decoded on its own thread); raw KV (the arena) is read a slice per call. host_slice_rows with
    coded_one calls rows_from once per block, with each block's source slice."""
    N = SimpleNamespace
    assert X.decodes_kv(N(codec=N(code_kv=True)))
    assert not X.decodes_kv(N(codec=N(code_kv=False)))
    assert not X.decodes_kv(N(codec=None))
    calls = []
    h = N(rows_from=lambda src, buf, n: calls.append((list(src), buf.shape[0], n)))
    buf = torch.zeros(5, 4, dtype=torch.uint8)
    X.host_slice_rows(h, [7, 8, 9], 3, buf, True)
    assert calls == [([7], 1, 1), ([8], 1, 1), ([9], 1, 1)]
    calls.clear()
    X.host_slice_rows(h, [7, 8, 9], 3, buf, False)
    assert calls == [([7, 8, 9], 5, 3)]


def test_device_reads_shrink_to_the_tail():
    """The device-read bytes of a host-sourced export: the state, the open keys and the own blocks of [c_h, c1) only
    (the KV rows below c_h come from the host)."""
    t, c0, c_h, c1 = 1, 0, 40 * 32, 44 * 32 + 5
    sh = shell(t)
    ra = request(sh, c1)
    hbs = spill(sh, ra, c_h // 32)
    geom = pd_wire.geometry_from_pools(sh.state.pools, S)
    cap = pd_wire.record_nbytes(geom, c0, c1, t)
    _, _, pk_dev, _ = host_export(sh, ra, c0, c0, hbs, geom, 0, cap, seed=1)  # c_h = c0: no host span
    _, _, pk, _ = host_export(sh, ra, c0, c_h, hbs, geom, 0, cap, seed=1)
    per_block = pk.hstats["bytes"] // pk.n_host
    assert pk_dev.n_host == 0 and pk.n_host == 20
    assert pk_dev.stats["bytes"] - pk.stats["bytes"] == 20 * per_block


def test_host_rows_refuse_a_misaligned_span_and_the_dict_path():
    sh = shell(0)
    ra = request(sh, 300)
    hbs = spill(sh, ra, 9)
    for c0, c_h in ((0, 16), (16, 64), (0, 320), (64, 32)):
        with pytest.raises(ValueError, match="host export"):
            X.export_record_begin(sh, ra, c0, chunks=0, chunk=XC, host=dict(c_h=c_h, hbs=hbs[c0 // 32:c_h // 32]),
                                  **ID)
    with pytest.raises(ValueError, match="host export"):  # one host id short
        X.export_record_begin(sh, ra, 0, chunks=0, chunk=XC, host=dict(c_h=256, hbs=hbs[:7]), **ID)
    b = X.export_record_begin(sh, ra, 0, chunk=XC, host=dict(c_h=256, hbs=hbs[:8]), **ID)
    with pytest.raises(ValueError, match="ExportPacker only"):
        X.export_record_finish(sh, b)


def test_host_job_cancel_stops_between_slices_and_finish_joins():
    """host_cancel: the job stops at its next slice and is waited for (nothing writes the extent afterwards); a job
    still running at finish is joined there (its rows counted, the record complete)."""
    import threading

    t, c0, c_h, c1 = 0, 0, 60 * 32, 61 * 32
    sh = shell(t)
    ra = request(sh, c1)
    hbs = spill(sh, ra, c_h // 32)
    geom = pd_wire.geometry_from_pools(sh.state.pools, S)
    cap = pd_wire.record_nbytes(geom, c0, c1, t)
    gate, entered = threading.Event(), threading.Event()
    real = H.HostKV.rows_from
    calls = []

    def slow(self, src, buf, n):
        calls.append(n)
        entered.set()
        gate.wait(5.0)
        return real(self, src, buf, n)

    plane = HostPlane("test-cancel")
    try:
        import unittest.mock as um

        with um.patch.object(H.HostKV, "rows_from", slow):
            buf = garbage(cap, 3)
            b = X.export_record_begin(sh, ra, c0, chunks=0, chunk=XC, host=dict(c_h=c_h, hbs=hbs[:c_h // 32]), **ID)
            pk = X.ExportPacker(sh, b, buf, 0, cap, geom, host_plane=plane, host_stage=[None])
            assert pk.host_busy() and entered.wait(5.0)  # the worker is in its first slice
            pk._hstop[0] = True  # as host_cancel sets it, before the worker's next slice
            gate.set()
            pk.host_cancel()
            assert not pk.host_busy() and len(calls) == 1  # 30 own rows = 4 slices of 8: stopped after the first
            gate.clear()
            calls.clear()
            want, n = want_bytes(sh, ra, c0, geom, 0, cap, seed=3)
            buf = garbage(cap, 3)
            b = X.export_record_begin(sh, ra, c0, meta={"session": "s0", "seed": 3}, chunk=XC,
                                      host=dict(c_h=c_h, hbs=hbs[:c_h // 32]), **ID)
            pk = X.ExportPacker(sh, b, buf, 0, cap, geom, host_plane=plane, host_stage=[None])
            threading.Timer(0.05, gate.set).start()
            assert pk.finish() == n and pk.hstats["waits"] == 1 and len(calls) == 4
            assert bytes(buf) == bytes(want)
    finally:
        plane.close()


def test_host_export_of_a_freed_unit_raises():
    t, c0, c_h, c1 = 0, 0, 20 * 32, 21 * 32
    sh = shell(t)
    ra = request(sh, c1)
    hbs = spill(sh, ra, c_h // 32)
    sh.host.free_ids(hbs[4:6], [])  # a unit gone under the export (never with the export hold)
    geom = pd_wire.geometry_from_pools(sh.state.pools, S)
    cap = pd_wire.record_nbytes(geom, c0, c1, t)
    with pytest.raises(KeyError):  # inline: at once (HostKV.restore_src on the calling thread)
        b = X.export_record_begin(sh, ra, c0, chunk=XC, host=dict(c_h=c_h, hbs=hbs), **ID)
        X.ExportPacker(sh, b, bytearray(cap), 0, cap, geom)


class _HostShellEngine:
    """The Engine's hand-off and host-tier methods (engine.py) over a CPU shell: what pd_rank.selftest_host_export
    calls."""

    def __init__(self, sh):
        self.sh, self.host = sh, sh.host
        self.tp_rank, self.n_groups, self.own = sh.tp_rank, sh.n_groups, sh.own
        self.calls = []  # (op, group, host ids): the host tier calls, in order

    def import_request(self, meta, arrays, group, r=None, rid=None, prefix=None):
        return X.import_record(self.sh, meta, arrays, group=group, r=r, rid=rid, prefix=prefix, **ID)

    def export_request_begin(self, r, c0=0, meta=None, chunks=None, host=None):
        return X.export_record_begin(self.sh, r, c0, meta, chunks=chunks, chunk=XC, host=host, **ID)

    def export_request_more(self, b, k):
        X.export_more(self.sh, b["job"], k)

    def export_request_packer(self, b, buf, offset, cap, geom, tick=0, copy_into=False, host_plane=None,
                              host_stage=None):
        return X.ExportPacker(self.sh, b, buf, offset, cap, geom, tick=tick, copy_into=copy_into,
                              host_plane=host_plane, host_stage=host_stage)

    def host_spill(self, group, pairs, state=None):
        self.calls.append(("spill", group, [hb for _, hb in pairs]))
        if group == self.own:
            self.sh.host.spill(pairs, state)

    def host_free(self, group, hbs, hss):
        self.calls.append(("free", group, list(hbs)))
        if group == self.own:
            self.sh.host.free_ids(hbs, hss)

    def alloc(self, g):
        return self.sh.state.allocs[g]

    def release(self, r):
        self.sh.state.allocs[r.group].release(r)


@pytest.mark.parametrize("t", [0, 1])
@pytest.mark.parametrize("dtypes, codec", [("fp8", None), ("mixed", True), ("bf16", True)])
def test_startup_self_test_exports_both_ways_and_catches_a_wrong_host_row(t, dtypes, codec, monkeypatch):
    """pd_rank.selftest_host_export (the served prefill ranks' start-up check of plan 96): a synthetic record imported
    into both groups, its first blocks spilled to the rank's host tier (raw or zstd-coded KV records, coded first),
    exported from the device alone and host-sourced, byte-equal; every block and host unit free again after.
    One wrong byte in a host slice fails it (RuntimeError naming the arrays) and frees everything too."""
    from merlin.serving.qwen3_8_flash_next.service import pd_rank

    sh = shell(t, dtypes, codec=codec, seed=4)
    eng = _HostShellEngine(sh)
    io = SimpleNamespace(wire=pd_wire, geom=pd_wire.geometry_from_pools(sh.state.pools, S), S=S, tp=TP)
    plane = HostPlane("selftest-export-host")
    ax = SimpleNamespace(piece_s=1e-9, copy_into=bool(t), chunk=XC,
                         chunks=lambda c0, c1: X.import_chunks(c0, c1, S, XC), host_plane=lambda: plane,
                         hstage=[None])
    logs = []
    try:
        free = [a.free_counts() for a in sh.state.allocs]
        out = pd_rank.selftest_host_export(eng, io, ax, log=logs.append)
        assert out["ok"] and len(out["spans"]) == 2
        for sp in out["spans"]:
            assert sp["host"]["host_rows"] > 0 and sp["host"]["dev_bytes"] < sp["device"]["dev_bytes"]
            assert sp["host"]["chunks"] < sp["device"]["chunks"]
        assert [a.free_counts() for a in sh.state.allocs] == free and not sh.host.blocks
        # every group's spill then every group's free, in group order, each with its own ids (a replicated sequence)
        assert [(op, g) for op, g, _ in eng.calls] == [("spill", 0), ("spill", 1), ("free", 0), ("free", 1)]
        ids = [set(x) for op, _, x in eng.calls[:2]]
        assert not ids[0] & ids[1] and [set(x) for _, _, x in eng.calls[2:]] == ids
        real = X.host_slice_rows

        def wrong(h, src, n, buf, coded_one):
            real(h, src, n, buf, coded_one)
            buf[n - 1, 5] ^= 0x10  # one bit of one byte of the slice's last row

        monkeypatch.setattr(X, "host_slice_rows", wrong)
        with pytest.raises(RuntimeError, match="host-sourced record differs"):
            pd_rank.selftest_host_export(eng, io, ax, log=logs.append)
        assert any("MISMATCH" in str(x) for x in logs)
        assert [a.free_counts() for a in sh.state.allocs] == free and not sh.host.blocks
    finally:
        plane.close()
        if sh.host.codec is not None:
            sh.host.codec.close()
