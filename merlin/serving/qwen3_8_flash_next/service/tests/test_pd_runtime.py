"""Plan 57's P/D runtime on CPU: arenas, the wire format, the retention trie, the AGENTX_PD16 profile and the
supervisor's groups, then the whole protocol in process: the real router (pd_runtime), the real pool schedulers
(pd_prefill_sched, pd_decode_sched) with the real arena adapters (pd_rank.ArenaIO over memfd arenas) on the stub
engines of pd_fake_engine (outputs depend on every KV position: a lost, misplaced or stale block changes them).

The in-process harness runs prefill0 with 2 DP groups (2 rank objects, stepped in order), prefill1 with 1, decode
with 1 (TP 1, kv_shards 1). The multi-rank SPMD path (gloo worlds, TP 2, kv_shards 2, the decode collective) runs in
test_pd_service.py through the real supervisor.
"""

from __future__ import annotations

import json
import os
import random
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire
from merlin.serving.qwen3_8_flash_next.service import pd_arena
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler, RetentionTrie, SynAccept
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import TRACE_FIELDS, TRACE_STATS, PDPrefillScheduler
from merlin.serving.qwen3_8_flash_next.service.pd_rank import (ArenaIO, AsyncExport, AsyncImport, parse_pd_records,
                                                                selftest_export, selftest_import)
from merlin.serving.qwen3_8_flash_next.service.pd_runtime import PDRouter, early_finish_enabled
from merlin.serving.qwen3_8_flash_next.service.profiles import CORES_PER_CHIP, PROFILES, AgentXPD16Profile, PoolSpec
from merlin.serving.qwen3_8_flash_next.service.protocol import join_records

from .fake_engine import fake_alloc
from .pd_fake_engine import build_record, fake_geometry, fake_pool_profiles, make_engine, pd_expected

EOS = [7]


# ---------------------------------------------------------------------------------------------- arena
def test_extent_allocator_first_fit_coalesces_and_refuses():
    a = pd_arena.ExtentAllocator(10, unit=100)
    x = a.alloc(250)  # 3 units
    y = a.alloc(100)
    z = a.alloc(401)  # 5 units
    assert (x, y, z) == ((0, 300), (300, 100), (400, 500)) and a.used == 9
    assert a.alloc(201) is None and a.counters["refused"] == 1  # 1 unit left: backpressure
    a.free(y[0])
    a.free(x[0])
    a.check()
    assert a.largest_free() == 4 and a.alloc(400) == (0, 400)  # the freed runs coalesced
    a.free(0)
    a.free(z[0])
    a.check()
    assert a.used == 0 and a._starts == [0] and a.peak == 9 and a.high == 9
    with pytest.raises(AssertionError):
        a.free(0)


def test_extent_allocator_random_invariants():
    rng = random.Random(5)
    a = pd_arena.ExtentAllocator(200, unit=8)
    live = []
    for _ in range(3000):
        if live and rng.random() < 0.45:
            a.free(live.pop(rng.randrange(len(live)))[0])
        else:
            got = a.alloc(rng.randint(1, 8 * 30))
            if got is not None:
                live.append(got)
        a.check()
        spans = sorted(live)
        assert all(s0 + n0 <= s1 for (s0, n0), (s1, _) in zip(spans, spans[1:]))
    for off, _ in live:
        a.free(off)
    a.check()
    assert a.used == 0 and a.free_units() == 200


def test_memfd_arenas_attach_and_share_bytes():
    arenas = pd_arena.create(2, 4 * pd_arena.UNIT)
    try:
        hs = pd_arena.handles(arenas, spawning=False)
        peer = pd_arena.attach(hs[1])
        peer.view[100:104] = b"abcd"
        # sparse: only written pages are committed (a shmem read fault commits a page too: nobody reads unwritten
        # arena bytes)
        assert pd_arena.touched_bytes(arenas[1]) == 4096 and pd_arena.touched_bytes(arenas[0]) == 0
        assert bytes(arenas[1].view[100:104]) == b"abcd" and bytes(arenas[0].view[100:104]) == b"\0" * 4
        peer.close()
    finally:
        for a in arenas:
            a.close()


@pytest.mark.parametrize("path", ["libc", "syscall"])
def test_memfd_without_os_memfd_create(monkeypatch, path):
    """Job 214: the harness image's conda Python (3.14, built against an old glibc sysroot) has no os.memfd_create;
    the arenas then come from libc's memfd_create, else the raw syscall: real memfds either way."""
    import ctypes

    monkeypatch.delattr(os, "memfd_create", raising=False)
    if path == "syscall":
        real = ctypes.CDLL

        class NoSymbol:  # a libc without the memfd_create symbol (glibc < 2.27)
            def __init__(self, *a, **k):
                self.syscall = real(*a, **k).syscall

        monkeypatch.setattr(ctypes, "CDLL", NoSymbol)
    arenas = pd_arena.create(2, 4 * pd_arena.UNIT)
    try:
        assert os.readlink(f"/proc/self/fd/{arenas[1].fd}").startswith("/memfd:flashnext-pd-arena1")
        peer = pd_arena.attach(pd_arena.handles(arenas, spawning=False)[1])
        peer.view[8:12] = b"wxyz"
        assert bytes(arenas[1].view[8:12]) == b"wxyz" and pd_arena.touched_bytes(arenas[1]) == 4096
        peer.close()
    finally:
        for a in arenas:
            a.close()


# ---------------------------------------------------------------------------------------------- wire
def _record(c0, c1, tp_rank, S=2, tp=4):
    r = SimpleNamespace(rid=5, next_tok=11, drafts=[12], ngram_ctx=[3, 4], blocks=list(range(1, 100)))
    rnd = random.Random(c1)

    def vals(_r, p):
        return (rnd.getrandbits(64), p % 1000)

    return build_record(dict(tp_rank=tp_rank, kv_shards=S, tp=tp), r, c0, c1, vals, 0xABCDEF, dict(seed=9))


@pytest.mark.parametrize("c0,c1", [(0, 98), (64, 64 + 33), (32, 1000), (0, 4)])
def test_wire_pack_unpack_roundtrip_and_size(c0, c1):
    geom = fake_geometry(2)
    arena = pd_arena.create(1, 64 * pd_arena.UNIT)[0]
    try:
        off = 3 * pd_arena.UNIT
        for t in range(4):
            meta, arrays = _record(c0, c1, t)
            assert pd_wire.check(meta, arrays, geom) == []
            n = pd_wire.record_nbytes(geom, c0, c1, t)
            assert pd_wire.pack(arena.view, off, n, meta, arrays, geom) == n
            assert n <= pd_wire.extent_nbytes(geom, c0, c1, 4)
            m2, a2 = pd_wire.unpack(arena.view, off)
            assert m2 == json.loads(json.dumps(meta)) and set(a2) == set(arrays)
            for k, v in arrays.items():
                assert a2[k].dtype == v.dtype and a2[k].shape == v.shape and torch.equal(a2[k], v), k
            assert pd_wire.check(m2, a2) == [] and pd_wire.check(m2, a2, geom) == []
            del a2
        with pytest.raises(ValueError, match="does not fit"):
            pd_wire.pack(arena.view, off, n - 64, meta, arrays, geom)
        bad = dict(arrays)
        bad["kv.0.k"] = bad["kv.0.k"][:-1] if len(bad["kv.0.k"]) else torch.zeros(1, 32, 1, 256, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="kv.0.k"):
            pd_wire.pack(arena.view, off, n, meta, bad, geom)
        with pytest.raises(ValueError, match="no hand-off record"):
            pd_wire.read_header(arena.view, 0)
    finally:
        arena.close()


def test_wire_geometry_from_pools_matches_pd_export_naming():
    pools = {"qsa_cache.L3": dict(k=torch.zeros(9, 32, 1, 256, dtype=torch.bfloat16),
                                  v=torch.zeros(9, 32, 1, 256, dtype=torch.bfloat16),
                                  comp=torch.zeros(9, 8, 128, dtype=torch.bfloat16),
                                  raw=torch.zeros(9, 4, 128, dtype=torch.bfloat16)),
             "gdn_conv.L0": torch.zeros(5, 3, 7, dtype=torch.float32),
             "gdn_ssm.L0": torch.zeros(5, 12, 128, 128, dtype=torch.float32),
             "ple_conv.L1": torch.zeros(5, 2, dtype=torch.bfloat16)}
    pools["qsa_cache.Lmtp"] = dict(pools["qsa_cache.L3"])
    g = pd_wire.geometry_from_pools(pools, 2)
    assert g["kv_layers"] == ["3", "mtp"] and g["kv_shards"] == 2
    assert g["state"] == [["gdn.0.conv", [3, 7], "float32"], ["gdn.0.ssm", [12, 128, 128], "float32"],
                          ["ple.1.conv", [2], "bfloat16"]]
    assert pd_wire.layer_args(g) == dict(attn_layers=["3"], gdn_layers=["0"], ple_layers=["1"], mtp=True)
    names = [n for n, _, _ in pd_wire.array_specs(g, 0, 100, 1)]
    assert set(names) == set(PR.names(["3"], ["0"], ["1"], mtp=True))


# ---------------------------------------------------------------------------------------------- retention trie
def test_retention_trie_match_pin_evict():
    al = fake_alloc(group=0, kv_shards=2, num_blocks=64, tp=2, world=2)
    tr = RetentionTrie(al)
    r = al.new_request(1)
    al.ensure_blocks(r, 160)
    toks = list(range(1000, 1160))
    assert tr.insert(toks, r.blocks, 128, step=1) == 4
    al.release(r)  # the trie keeps its 4 blocks; the 5th returns
    assert sum(al.free_counts()) == 2 * 63 - 4
    assert [n.depth for n in tr.match(toks[:129])] == [32, 64, 96, 128]
    assert tr.match(toks[:128])[-1].depth == 96  # one prompt token is always left
    assert tr.match(toks[:40] + [1]).__len__() == 1
    full = tr.match(toks[:129])  # 4 nodes, logical blocks 0..3: shards 0, 1, 0, 1
    assert tr.affordable(full, [2, 2]) == full and tr.affordable(full, [1, 2]) == full[:2]
    assert tr.affordable(full, [0, 5]) == [] and tr.affordable(full, [2, 1]) == full[:3]
    path = tr.match(toks[:100])
    tr.pin(path, step=2)
    tr.pin(path[:1], step=2)  # a shared node counts once
    assert tr.pinned == [2, 1]
    assert tr.affordable(full, [2, 1]) == full[:3]  # the pinned nodes cost nothing; the 4th would exceed shard 1
    assert tr.affordable(full, [2, 2]) == full
    tr.unpin(path[:1])
    assert tr.pinned == [2, 1]
    assert tr.reclaimable() == [0, 1] or tr.reclaimable() == [1, 0]  # only the unpinned leaf block (depth 128)
    v = tr.victim()
    assert v.depth == 128
    tr.evict(v)
    assert tr.victim() is None  # the rest is pinned
    tr.unpin(path)
    assert tr.pinned == [0, 0]
    while (v := tr.victim()) is not None:
        tr.evict(v)
    assert tr.n_nodes == 0 and sum(al.free_counts()) == 2 * 63


def test_syn_accept_converges_to_the_frozen_al():
    syn = SynAccept(2.06, 2)
    for _ in range(500):
        a = [syn.plan() for _ in range(3)]
        syn.settle([x + 1 for x in a])
    assert abs(syn.committed / syn.steps - 2.06) < 0.01


# ---------------------------------------------------------------------------------------------- profile / supervisor
def test_agentx_pd16_config_and_pools(monkeypatch, tmp_path):
    P = PROFILES["AGENTX_PD16"]  # plan 48's PD_PREFILL_4C_MTP and plan 56's PD_DECODE_8C with the deployment's overrides
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-63")
    cfg = P.config_json()
    want = dict(profile="AGENTX_PD16", chips=16, cores=64, bench_concurrency=144, max_context=262144,
                kv_dtype="bf16", prefix_cache=True, mtp_draft_tokens=2, mtp_al=2.06)
    for k, v in want.items():
        assert type(cfg[k]) is type(v) and cfg[k] == v, (k, cfg[k])
    for k in ("weight_dtype", "activation_dtype", "replicas", "tp", "dp", "ep", "prefill_buckets", "decode_buckets",
              "context_buckets", "max_num_seqs"):
        assert k in cfg, k
    pools = cfg["pools"]
    assert [(p["name"], p["role"], p["chips"], p["world"], p["instances"]) for p in pools] == [
        ("prefill0", "prefill", [0, 1, 2, 3], 16, 1), ("prefill1", "prefill", [4, 5, 6, 7], 16, 1),
        ("decode", "decode", list(range(8, 16)), 32, 1)]
    assert all(CORES_PER_CHIP * len(p["chips"]) == p["instances"] * p["world"] for p in pools)
    assert json.loads(json.dumps(cfg)) == cfg
    pre, dec = P.pool_profile("prefill"), P.pool_profile("decode")
    assert pre.host_kv_bytes == 16 << 30 and pre.engine_kwargs()["pd_mtp"] and pre.sample_k == 64
    assert max(dec.context_buckets) == 262144 and P.sample_k == min(pre.sample_k, dec.sample_k) == 20
    assert (cfg["tp"], cfg["dp"], cfg["ep"], cfg["kv_shards"], cfg["max_num_seqs"]) == (4, 8, 32, 2, 8)
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig

    ep, ed = EngineConfig(**pre.engine_kwargs()), EngineConfig(**dec.engine_kwargs())  # both engines' validation
    assert (ep.tp, ep.kv_shards, ep.pd_mtp, ep.mtp_k, ep.sample_k) == (4, 2, True, 0, 64)
    assert (ed.tp, ed.kv_shards, ed.mtp_k, ed.sample_k, ed.kv_sink) == (4, 2, 2, 20, True)
    assert ed.context_buckets == (16384, 65536, 131072, 262144)
    # region granularity is the engine profile's own (plan 48: layer regions for prefill), never the deployment's
    assert pre.granularity == PROFILES["PD_PREFILL_4C_MTP"].granularity == ep.granularity == "layer"
    assert (dec.granularity, dec.decode_granularity) == (ed.granularity, ed.decode_granularity) == ("layer", "block")
    assert P.context_error(262144 - 10, 7) is None and P.context_error(262144 - 10, 8) is not None
    from merlin.serving.qwen3_8_flash_next.service import supervisor as S

    sup = S.Supervisor(S.parse_args(["--profile", "AGENTX_PD16", "--port", "40001", "--log-dir", str(tmp_path)]),
                       None, None, None)
    sup.place()
    assert sup.pd and sup.replicas == 3 and sup.cores == list(range(64))
    assert [(g.name, g.role, g.world, g.cores[0], g.cores[-1], g.chips) for g in sup.groups] == [
        ("prefill0", "prefill", 16, 0, 15, [0, 1, 2, 3]), ("prefill1", "prefill", 16, 16, 31, [4, 5, 6, 7]),
        ("decode", "decode", 32, 32, 63, list(range(8, 16)))]
    assert sup.comm_ports == [20000, 22000, 24000] and len(set(sup.gloo_ports)) == 3
    assert [g.first for g in sup.groups] == [0, 16, 32]
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-31")
    with pytest.raises(ValueError, match="needs 64"):
        P.config_json()


def test_agentx_pd16_without_decode_profile_fails_at_launch_not_import(monkeypatch):
    monkeypatch.delitem(PROFILES, "PD_DECODE_8C", raising=False)
    with pytest.raises(KeyError, match="PD_DECODE_8C"):
        PROFILES["AGENTX_PD16"].config_json()


# ---------------------------------------------------------------------------------------------- in-process harness
class Frontend:
    def __init__(self):
        self.tokens, self.reasons, self.admits, self.cancelled = {}, {}, {}, []
        self.ready = None

    def set_ready_info(self, k, info):
        self.ready = info

    def on_leader(self, k, kind, items, t):
        if kind == "tokens":
            for rid, toks, reason in items:
                assert rid not in self.reasons, f"tokens after the end of {rid}"
                self.tokens.setdefault(rid, []).extend(toks)
                if reason is not None:
                    self.reasons[rid] = reason
        elif kind == "admit":
            for rid, chip, cached in items:
                self.admits[rid] = (chip, cached)
        elif kind == "cancelled":
            self.cancelled.extend(items)


class Pool:
    def __init__(self, k, name, role, profile, nranks, handles, emit_cb, async_handoff=False, **sched_kw):
        self.k, self.name, self.role, self.profile = k, name, role, profile
        self.queue, self.ranks = [], []
        for r in range(nranks):
            eng, ecfg = make_engine(profile, role, r, nranks)
            io = ArenaIO(eng, SimpleNamespace(arenas=handles))
            emit = (lambda kind, items, t: emit_cb(k, kind, items, t)) if r == 0 else None
            if role == "prefill":
                sched = PDPrefillScheduler(eng, ecfg, profile=profile, max_num_seqs=profile.max_num_seqs,
                                           max_batch_tokens=profile.max_batch_tokens, emit=emit,
                                           exporter=io.export_to_arena, sync=None,
                                           exporter_async=AsyncExport(io) if async_handoff else None)
            else:
                sched = PDDecodeScheduler(eng, ecfg, profile=profile, max_num_seqs=profile.max_num_seqs, emit=emit,
                                          importer=io.import_from_arena, sync=None,
                                          stager=AsyncImport(io) if async_handoff else None, **sched_kw)
            self.ranks.append((sched, eng, io))
        self.chips = list(range(4 * k, 4 * k + max(1, profile.attn_dp)))

    def put(self, raw):
        self.queue.append(raw)

    def step(self) -> bool:
        raws, self.queue = self.queue, []
        recs = parse_pd_records(join_records(raws)) if raws else []
        busy = bool(recs)
        for sched, _, _ in self.ranks:
            info = sched.step(recs)
            busy |= info is not None
        return busy

    @property
    def sched(self):
        return self.ranks[0][0]


class Harness:
    # decode_blocks: 1,023 allocatable blocks (NULL and SINK excluded), so the decode pin budget (the blocks beyond one
    # max_context = 16k request's 513) leaves 510 blocks for retention matches; at <= 515 nothing may be pinned
    def __init__(self, arena_units=4096, first_token="decode", decode_seqs=4, decode_blocks=1025, accept_mode="real",
                 prefill_blocks=513, al=None, decode_dp=1, async_handoff=False):
        pre2, dec = fake_pool_profiles(tp=1, dp=decode_dp, kv_shards=1, decode_seqs=decode_seqs,
                                       decode_blocks=decode_blocks, prefill_blocks=prefill_blocks, prefill_dp=2)
        pre1, _ = fake_pool_profiles(tp=1, dp=1, kv_shards=1, prefill_blocks=prefill_blocks)
        self.arenas = pd_arena.create(1, arena_units * pd_arena.UNIT)
        handles = pd_arena.handles(self.arenas, spawning=False)
        self.fe = Frontend()
        prof = SimpleNamespace(first_token=first_token, draft_tokens=2)
        self.groups = [SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0, 1]),
                       SimpleNamespace(index=1, name="prefill1", role="prefill", chips=[2]),
                       SimpleNamespace(index=2, name="decode", role="decode", chips=[3])]
        self.pools = [Pool(0, "prefill0", "prefill", pre2, 2, handles, self._emit, async_handoff=async_handoff),
                      Pool(1, "prefill1", "prefill", pre1, 1, handles, self._emit, async_handoff=async_handoff),
                      Pool(2, "decode", "decode", dec, decode_dp, handles, self._emit, accept_mode=accept_mode,
                           al=al, async_handoff=async_handoff)]
        self.router = PDRouter(prof, self.groups, self.arenas, self.pools, log=lambda *a: None, fail=self._fail)
        self.router.attach(self.fe, None)
        for p in self.pools:
            eng, ecfg = p.ranks[0][1], p.ranks[0][1].ecfg
            self.router.on_ready(p.k, dict(pd=dict(role=p.role, geometry=eng.pd_geometry(), tp=ecfg.tp,
                                                   kv_shards=ecfg.kv_shards, mtp_k=ecfg.mtp_k)))
        self.router.start_serving()
        self.next_rid = 0
        self.failed = []

    def _fail(self, msg, **kw):
        self.failed.append(msg)

    def _emit(self, k, kind, items, t):
        self.router.on_leader(k, kind, items, t)

    def submit(self, prompt, max_new, temperature=0.0, seed=None, affinity=None, ignore_eos=True, pd=None):
        rid = self.next_rid
        self.next_rid += 1
        rec = dict(op="new", rid=rid, request_id=f"r{rid}", prompt=list(prompt), max_new=max_new,
                   ignore_eos=ignore_eos, eos=EOS, temperature=temperature, top_k=20, top_p=1.0, seed=seed,
                   affinity=affinity)
        if pd is not None:
            rec["pd"] = pd
        self.router.inbox.put(json.dumps(rec).encode())
        return rid

    def cancel(self, rid):
        self.router.inbox.put(json.dumps(dict(op="cancel", rid=rid)).encode())

    def step(self, n=1):
        for _ in range(n):
            for p in self.pools:
                p.step()

    def run(self, rids, limit=2000):
        for _ in range(limit):
            if all(r in self.fe.reasons or r in self.fe.cancelled for r in rids):
                return
            self.step()
        raise AssertionError(f"not done: {[r for r in rids if r not in self.fe.reasons]}, router "
                             f"{self.router.stats()['states']}")

    def drain(self, limit=50):
        for _ in range(limit):
            self.step()
        assert not self.router.reqs and not self.router.backlog, self.router.stats()["states"]
        assert self.router.alloc.used == 0, self.router.alloc.stats()
        for p in self.pools:
            for sched, eng, _ in p.ranks:
                assert not sched.live, (p.name, list(sched.live))
                if p.role == "prefill":
                    assert not sched.ready and not sched.exports
        assert not self.failed, self.failed

    def close(self):
        for a in self.arenas:
            a.close()


@pytest.fixture(params=["sync", "async"])
def harness(request):
    """The in-process service, with the synchronous hand-off and with FLASHNEXT_PD_ASYNC_HANDOFF's (every harness
    test runs both: the same streams, the same cleanup)."""
    hs = []

    def make(**kw):
        kw.setdefault("async_handoff", request.param == "async")
        h = Harness(**kw)
        hs.append(h)
        return h

    yield make
    for h in hs:
        h.close()


def prompt_of(seed, n):
    rnd = random.Random(seed)
    return [rnd.randrange(100, 50000) for _ in range(n)]


def test_pd_requests_match_the_model_and_drain_balanced(harness):
    h = harness()
    reqs = [(prompt_of(i, n), m) for i, (n, m) in enumerate([(300, 9), (77, 5), (1000, 14), (33, 3), (520, 1),
                                                             (2049, 6)])]
    rids = [h.submit(p, m) for p, m in reqs]
    h.run(rids)
    for rid, (p, m) in zip(rids, reqs):
        assert h.fe.tokens[rid] == pd_expected(p, m), rid
        assert h.fe.reasons[rid] == "length"
    h.drain()
    c = h.router.counters
    n = len(reqs) - 1  # the one-token request ends at the prefill (early finish): no hand-off
    assert c["imports"] == n and c["full_transfers"] == n and c["early_finish"] == 1
    assert c["placed_least"] == len(reqs) and {h.router.reqs.get(r) for r in rids} == {None}
    used = {p.name: p.sched.counters["exports"] for p in h.pools[:2]}
    assert all(v > 0 for v in used.values()), used  # both prefill pools served
    st = h.router.stats()
    assert st["arena"]["peak_units"] > 0 and st["latency_ms"]["handoff_ms"]["n"] == n
    dec = h.pools[2].sched
    assert dec.spec["drafted_tokens"] == 2 * dec.spec["verify_steps"] > 0
    assert dec.spec["verify_steps"] <= dec.spec["committed_tokens"] <= 3 * dec.spec["verify_steps"]


def test_pd_prefill_step_trace_accounts_every_carrying_step(harness):
    h = harness()
    reqs = [(prompt_of(950 + i, n), 4) for i, n in enumerate([300, 1000, 2049, 77])]
    rids = [h.submit(p, m) for p, m in reqs]
    h.run(rids)
    h.drain()
    for pool in h.pools[:2]:
        sched = pool.sched
        tr = list(sched.step_trace)
        assert len(tr) == sched.counters["prefill_carrying_steps"] and set(tr[0]) == set(TRACE_FIELDS)
        assert sum(e["rows"] for e in tr) == sched.counters["prefill_tokens"]
        assert all(0 < e["ctx_min"] <= e["ctx_max"] and e["reqs"] <= e["segs"] for e in tr)
        assert sum(e["ready"] for e in tr) == sched.counters["ready"]
        assert sum(e["exports"] for e in tr) <= sched.counters["exports"]  # exports on step-less boundaries too
        assert sched.stats()["step_trace"] == tr[-TRACE_STATS:]
        assert sched.wall["sched"] >= 0 and abs(sum(e["sched_ms"] for e in tr) / 1e3 - sched.wall["sched"]) < 1e-3
        for e in tr:  # per chip [segments, rows, deepest end] add up to the step's
            assert len(e["chips"]) == sched.G and sum(ch[0] for ch in e["chips"]) == e["segs"]
            assert sum(ch[1] for ch in e["chips"]) == e["rows"] and max(ch[2] for ch in e["chips"]) == e["ctx_max"]
            assert 0 <= e["build_ms"] <= e["pw_ms"] <= e["step_ms"] and e["tgt_launch_ms"] == 0.0
            assert e["ac_find_ms"] + e["ac_evict_ms"] + e["ac_snapshot_ms"] + e["ac_insert_ms"] <= e["ac_ms"] + 1e-3
            assert e["cpu_ms"] >= 0 and e["gc_n"] >= 0 and e["profile"] is None and e["mtp_launch_ms"] is None
        cw = sched.stats()["chunk_wall_s"]
        assert set(cw) == {"find", "evict", "snapshot", "insert"} and sched.counters["snapshots"] > 0


def test_pd_prefill_rank_spread_and_region_timeline(harness, monkeypatch):
    """Every RANK_GATHER_EVERY carrying steps the ranks' rows are gathered (here a stand-in: this rank and a copy 5 ms
    slower) into per-step wall spreads; one step in region_every keeps the engine's region timeline."""
    from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS

    monkeypatch.setattr(PS, "RANK_GATHER_EVERY", 2)
    h = harness()
    calls = []

    def gather(rows):
        calls.append(len(rows))
        return [rows, [[r[0], r[1] + 5.0] + r[2:] for r in rows]]

    for pool in h.pools[:2]:
        for sched, _, _ in pool.ranks:
            sched.gather, sched.region_every = gather, 3
    rids = [h.submit(prompt_of(990 + i, n), 4) for i, n in enumerate([3000, 2500, 1800, 4000])]
    h.run(rids)
    h.drain()
    for pool in h.pools[:2]:
        sched = pool.sched
        n = sched.counters["prefill_carrying_steps"]
        sp = sched.stats()["rank_spread"]
        assert n >= 2 and len(sp) == n - n % 2 and all(c == 2 for c in calls)
        steps = {e["step"]: e for e in sched.step_trace}
        for e in sp:
            assert e["ranks"] == 2 and e["steps_agree"] and e["slow_rank"] == 1
            assert e["pw_max"] == e["pw_min"] + 5.0 == steps[e["step"]]["pw_ms"] + 5.0
        rt = sched.stats()["region_trace"]
        assert rt is not None and rt["step"] in steps and [ev[3] for ev in rt["events"]] == ["fake_prefill",
                                                                                               "fake_head"]
        assert all(0 <= ev[4] <= ev[5] <= rt["pw_ms"] + 1e-3 for ev in rt["events"])
        assert pool.ranks[0][1].region_trace is None  # sampled steps only


class StubProfiler:
    def __init__(self, fail_start=False):
        self.calls, self.fail_start = [], fail_start

    def start(self, root):
        if self.fail_start:
            raise RuntimeError("no device")
        self.calls.append(("start", root))

    def stop(self):
        self.calls.append(("stop",))


def test_pd_prefill_profile_trigger_profiles_n_steps_on_every_rank(harness, tmp_path):
    """The router's trigger file -> one record op "profile" to prefill0 -> every rank starts its profiler at the same
    carrying step, records each region launch, stops after `steps` steps and writes its launch record; once."""
    h = harness()
    profs = []
    for pool in h.pools[:2]:
        for r, (sched, _, _) in enumerate(pool.ranks):
            sched.profiler, sched.rank = StubProfiler(), r
            profs.append((pool.name, r, sched))
    trig = tmp_path / "trigger.json"
    h.router.profile_trigger = str(trig)
    assert not h.router.check(__import__("time").monotonic()) and h.router.profile_sent is None
    trig.write_text(json.dumps(dict(pool="prefill0", steps=2, dir=str(tmp_path / "prof"))))
    h.router.check(__import__("time").monotonic())
    assert h.router.profile_sent["op"] == "profile" and h.router.stats()["profile_sent"]["pool"] == "prefill0"
    h.router.profile_sent = None  # a second firing reaches the pool, which refuses it (one per lifetime)
    h.router.check(__import__("time").monotonic())
    rids = [h.submit(prompt_of(1010 + i, n), 4) for i, n in enumerate([4000, 3500, 3000, 2600])]
    h.run(rids)
    h.drain()
    for name, r, sched in profs:
        st = sched.stats()["profile"]
        if name == "prefill1":
            assert st is None and sched.profiler.calls == []
            continue
        assert st["state"] == "done" and st["done"] == 2 and st["stop_step"] > st["start_step"], st
        root = tmp_path / "prof" / f"r{r}"
        assert sched.profiler.calls == [("start", str(root)), ("stop",)]
        d = json.loads(root.with_suffix(".json").read_text())
        assert d["rank"] == r and [m[3] for m in d["marks"]] == [e["step"] for e in sched.step_trace
                                                                 if e["profile"] == "on"]
        assert [x[2] for x in d["rec"]] == ["fake_prefill", "fake_head"] * 2 and st["launches"] == 4
        assert sched.eng.progress is None
    # the same carrying step on both ranks of prefill0
    p0 = [sched.stats()["profile"]["start_step"] for name, _, sched in profs if name == "prefill0"]
    assert len(set(p0)) == 1


def test_pd_prefill_profile_failure_never_stops_the_pool(harness, tmp_path):
    h = harness()
    for sched, eng, _ in h.pools[0].ranks:
        sched.profiler = StubProfiler(fail_start=True)
    h.pools[0].put(json.dumps(dict(op="profile", rid=0, steps=3, dir=str(tmp_path))).encode())
    rid = h.submit(prompt_of(1020, 2000), 4)
    h.run([rid])
    h.drain()
    st = h.pools[0].sched.stats()["profile"]
    assert st["state"] == "failed" and "no device" in st["error"] and h.fe.tokens[rid] == pd_expected(
        prompt_of(1020, 2000), 4)
    # a profiled step that raises stops the profiler before the error propagates
    sched, eng, _ = h.pools[1].ranks[0]
    sched.profiler = StubProfiler()
    sched.apply([dict(op="profile", rid=0, steps=3, dir=str(tmp_path / "b"))])
    real = eng.prefill_windows
    eng.prefill_windows = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("device error"))
    h.pools[1].put(json.dumps(dict(op="new", rid=99, request_id="r99", prompt=prompt_of(1021, 600), max_new=4,
                                   ignore_eos=True, eos=EOS, temperature=0.0, top_k=20, top_p=1.0, seed=None,
                                   affinity=None)).encode())
    with pytest.raises(RuntimeError, match="device error"):
        h.pools[1].step()
    eng.prefill_windows = real
    assert sched.profiler.calls[-1] == ("stop",) and sched.prof["state"] == "failed"


def test_pd_multi_turn_hits_decode_retention_then_survives_eviction(harness):
    h = harness()
    p1 = prompt_of(1, 700)
    r1 = h.submit(p1, 40, affinity="conv")
    h.run([r1])
    o1 = h.fe.tokens[r1]
    assert o1 == pd_expected(p1, 40)
    h.drain()
    # turn 2: the whole history plus a new user turn: decode retention gives c_d > 0, prefill its snapshot
    p2 = p1 + o1 + prompt_of(2, 90)
    r2 = h.submit(p2, 20, affinity="conv")
    h.run([r2])
    assert h.fe.tokens[r2] == pd_expected(p2, 20)
    c = h.router.counters
    assert c["cd_hits"] == 1 and c["cd_tokens"] == 736  # decode kept turn 1's KV to 32 * floor(739 / 32)
    assert h.fe.admits[r2][1] == 672  # the prefill pool restored turn 1's snapshot (32 * floor((700 - 4) / 32))
    assert c["placed_sticky"] == 1
    h.drain()
    # turn 3 with decode retention gone (forced c_d = 0): a full transfer, still exact
    dec = h.pools[2].sched
    for tr in dec.tries:
        while (v := tr.victim()) is not None:
            tr.evict(v)
    p3 = p2 + h.fe.tokens[r2] + prompt_of(3, 40)
    r3 = h.submit(p3, 12, affinity="conv")
    h.run([r3])
    assert h.fe.tokens[r3] == pd_expected(p3, 12)
    assert h.router.counters["full_transfers"] == 2
    h.drain()


def test_pd_pool_migration_keeps_outputs_exact(harness):
    """A session whose next turn lands on the other prefill pool (no sticky hint, no prefix hint there) recomputes
    its prompt there and still streams the model's tokens; decode retention still hits."""
    h = harness()
    p1 = prompt_of(11, 400)
    r1 = h.submit(p1, 30)
    h.run([r1])
    h.drain()
    first_pool = h.router.counters["placed_least"]
    h.router.hints.clear()  # forget where the prefix lives: the next turn goes by load
    busy = h.submit(prompt_of(12, 3000), 2)  # load the pool the session was on (prefill0)
    p2 = p1 + h.fe.tokens[r1] + prompt_of(13, 50)
    r2 = h.submit(p2, 10)
    h.run([busy, r2])
    assert h.fe.tokens[r2] == pd_expected(p2, 10) and first_pool == 1
    assert h.fe.admits[r1][0] in (0, 1) and h.fe.admits[r2] == (2, 0)  # prefill1 (chip 2) recomputed everything
    assert h.router.counters["cd_hits"] == 1  # decode retention still served turn 1's KV
    h.drain()


def test_pd_sampled_requests_continue_the_uniforms_across_pools(harness):
    h = harness()
    p = prompt_of(4, 260)
    ra = h.submit(p, 12, temperature=0.8, seed=77)
    rb = h.submit(p, 12, temperature=0.8)  # no seed: the rid keys the uniforms
    h.run([ra, rb])
    assert h.fe.tokens[ra] == pd_expected(p, 12, "s77")
    assert h.fe.tokens[rb] == pd_expected(p, 12, f"r{rb}")
    assert h.fe.tokens[ra] != pd_expected(p, 12)
    h.drain()


def test_pd_first_token_at_prefill_end(harness):
    h = harness(first_token="prefill")
    p = prompt_of(5, 200)
    r = h.submit(p, 8)
    r1 = h.submit(prompt_of(6, 90), 1)  # done at y1: never imported
    h.run([r, r1])
    assert h.fe.tokens[r] == pd_expected(p, 8) and h.fe.tokens[r1] == pd_expected(prompt_of(6, 90), 1)
    assert h.router.counters["early_finish"] == 1 and h.router.counters["imports"] == 1
    h.drain()


def test_pd_one_token_request_finishes_at_prefill_and_seeds_the_next_turn(harness):
    """Early finish (FLASHNEXT_PD_EARLY_FINISH, default on): max_tokens 1 ends at the prefill pool's y1 with no
    extent, export or import; the decode pool only dropped its announce. The session's next turn restores the prefill
    pool's snapshot of turn 1 (the release is an export's) and moves its whole prompt to decode (c_d 0)."""
    h = harness()
    assert h.router.early_finish and h.router.stats()["early_finish"]
    p1 = prompt_of(960, 700)
    r1 = h.submit(p1, 1, affinity="s")
    h.run([r1])
    assert h.fe.tokens[r1] == pd_expected(p1, 1) and h.fe.reasons[r1] == "length"
    c = h.router.counters
    assert c["early_finish"] == 1 and c["exports"] == c["imports"] == 0 and h.router.alloc.stats()["allocs"] == 0
    dec = h.pools[2].sched
    assert dec.counters["announced"] == dec.counters["cancelled"] == 1 and dec.counters["imported"] == 0
    assert h.router.stats()["latency_ms"]["ttft_ms"]["n"] == 1
    h.drain()
    assert dec.tries[0].pinned == [0] and dec.tries[0].cached_tokens == 0  # nothing reached decode
    p2 = p1 + h.fe.tokens[r1] + prompt_of(961, 60)
    r2 = h.submit(p2, 12, affinity="s")
    h.run([r2])
    assert h.fe.tokens[r2] == pd_expected(p2, 12)
    assert h.fe.admits[r2][1] == 672  # the prefill pool restored turn 1's snapshot (32 * floor((700 - 4) / 32))
    assert c["full_transfers"] == 1 and c["cd_hits"] == 0
    h.drain()


def test_pd_early_finish_off_keeps_one_token_requests_on_the_decode_path(harness, monkeypatch):
    monkeypatch.setenv("FLASHNEXT_PD_EARLY_FINISH", "0")
    assert not early_finish_enabled() and early_finish_enabled({})
    h = harness()
    assert not h.router.early_finish
    p1 = prompt_of(960, 700)
    r1 = h.submit(p1, 1)
    h.run([r1])
    assert h.fe.tokens[r1] == pd_expected(p1, 1) and h.fe.reasons[r1] == "length"  # the same token either way
    c = h.router.counters
    assert c["early_finish"] == 0 and c["exports"] == c["imports"] == 1
    h.drain()
    assert h.pools[2].sched.tries[0].cached_tokens == 672  # decode retained [0, 32 floor(700 / 32))


def test_pd_cancel_at_every_stage_frees_everything(harness):
    """Random cancels over a loaded service (small arena: a backlog; two decode slots: an import queue) hit every
    request state; afterwards nothing leaks (extents, prefill/decode requests, router entries), finished requests are
    exact and cancelled ones streamed a prefix of their tokens."""
    h = harness(arena_units=16, decode_seqs=2, decode_blocks=257)
    h.router.early_finish = False  # one-token requests take the decode path too: more requests reach every stage
    rng = random.Random(9)
    reqs, hit = {}, set()
    for i in range(24):
        p, m = prompt_of(100 + i, rng.choice([90, 400, 1100, 1500])), rng.choice([1, 4, 30])
        reqs[h.submit(p, m)] = (p, m)
        if i % 3 == 2:
            h.step(rng.randrange(1, 4))
    pending = list(reqs)
    for _ in range(400):
        for rid in list(pending):
            R = h.router.reqs.get(rid)
            if R is not None and not R.cancelling and rng.random() < 0.08:
                stage = ("backlog" if R in h.router.backlog else f"{R.p_state}/{R.d_state}")
                hit.add(stage)
                h.cancel(rid)
                pending.remove(rid)
        h.step()
        if not h.router.reqs:
            break
    h.drain()
    for rid, (p, m) in reqs.items():
        toks = h.fe.tokens.get(rid, [])
        assert toks == pd_expected(p, m)[:len(toks)], rid
        if rid not in h.fe.cancelled:
            assert len(toks) == m and h.fe.reasons[rid] == "length", rid
    assert {"prefill/announced", "backlog", "exporting/announced", "done/importing", "done/running"} <= hit, hit


def test_pd_backpressure_waits_for_arena_space(harness):
    h = harness(arena_units=8)  # one 1.2-1.4k-token record (6-7 units of the stub's 2-layer geometry) at a time
    reqs = [(prompt_of(40 + i, 1200 + 50 * i), 6) for i in range(5)]
    rids = [h.submit(p, m) for p, m in reqs]
    h.run(rids)
    for rid, (p, m) in zip(rids, reqs):
        assert h.fe.tokens[rid] == pd_expected(p, m)
    st = h.router.stats()
    assert h.router.counters["backpressure"] > 0 and st["arena"]["peak_units"] <= 8
    assert st["latency_ms"]["backlog_ms"]["n"] == h.router.counters["backpressure"]
    h.drain()


def test_pd_shared_prefix_routes_to_its_pool(harness):
    """Isolation probe shape: a primed prefix, then concurrent conversations on it all go to the pool that holds it
    and reuse it (prefill cached >= 90% of the prefix)."""
    h = harness()
    prefix = prompt_of(50, 1500)
    r0 = h.submit(prefix + prompt_of(51, 4), 4)  # its snapshot (1472) lies inside the shared prefix
    h.run([r0])
    h.drain()
    rids = [h.submit(prefix + prompt_of(60 + i, 40), 6, affinity=f"iso{i}") for i in range(4)]
    h.run(rids)
    assert h.router.counters["placed_prefix"] == 4
    for i, rid in enumerate(rids):
        assert h.fe.admits[rid][1] >= 0.9 * len(prefix)
        assert h.fe.tokens[rid] == pd_expected(prefix + prompt_of(60 + i, 40), 6)
    h.drain()


def test_pd_decode_admission_waits_for_slots_and_kv(harness):
    h = harness(decode_seqs=2, decode_blocks=161)  # 160 blocks = 5k tokens of decode KV, 2 running
    reqs = [(prompt_of(70 + i, 1100), 30) for i in range(5)]
    rids = [h.submit(p, m) for p, m in reqs]
    h.run(rids)
    for rid, (p, m) in zip(rids, reqs):
        assert h.fe.tokens[rid] == pd_expected(p, m)
    dec = h.pools[2].sched
    assert dec.counters["admit_waits"] > 0 and dec.counters["evictions_for_admission"] > 0
    h.drain()


def test_pd_decode_admission_reserves_kv_tokens_not_slots(harness):
    """PD_DECODE_8C's shape scaled down: 8 slots per chip but KV for only 4 requests at full depth (B8 x 131k tokens
    per chip against 262k requests). A mix of full-depth and short requests: never more than 4 full-depth ones run
    at once (each reserves prompt + max_new + MTP rows of KV at admission), the short ones fill the free slots beside
    them, and every output is exact."""
    long_n, short_n, m = 8000, 300, 40
    per_long = -(-(long_n + m + 4) // 32)  # 252 blocks (kv_shards 1; + max(L, 2k) = 4 rows)
    per_short = -(-(short_n + m + 4) // 32)
    h = harness(decode_seqs=8, decode_blocks=1 + 4 * per_long + 4 * per_short + 5, prefill_blocks=1025)
    reqs = [(prompt_of(300 + i, long_n), m) for i in range(4)] + [(prompt_of(310 + i, short_n), m) for i in range(4)]
    reqs += [(prompt_of(320 + i, long_n), m) for i in range(2)]
    rids = [h.submit(p, n) for p, n in reqs]
    dec = h.pools[2].sched
    admit = dec.admit
    dec.admit = lambda: []  # hold decode admission until every import is queued: then only capacity decides
    for _ in range(3000):
        if sum(len(q) for q in dec.queue) == len(reqs):
            break
        h.step()
    dec.admit = admit
    peak_long = peak_all = kv_bound = 0
    for _ in range(3000):
        run, q = dec.running[0] + dec.importing[0], dec.queue[0]  # admitted: running, or importing (async)
        n_long = sum(len(s.prompt) == long_n for s in run)
        peak_long, peak_all = max(peak_long, n_long), max(peak_all, len(run))
        # a full-depth request waits with free slots: its KV reservation, not the slot count, holds it back
        kv_bound += bool(q and len(q[0].prompt) == long_n and len(run) < dec.max_seqs and n_long == 4)
        if all(r in h.fe.reasons for r in rids):
            break
        h.step()
    for rid, (p, n) in zip(rids, reqs):
        assert h.fe.tokens[rid] == pd_expected(p, n), rid
    assert peak_long == 4 and peak_all > 4 and kv_bound > 0, (peak_long, peak_all, kv_bound)
    h.drain()


@pytest.mark.parametrize("budget", ["on", "off"])
def test_pd_decode_pins_never_block_the_fifo_head(harness, budget):
    """Job 220's deadlock, scaled down: a chip's retention holds 4 sessions' turn 1 (63 blocks each); their turn 2s
    are announced (each pins its match) and a fresh 12k-token request reaches the chip's import queue first (its
    import landed while the turn 2s were still prefilling). The head needs 376 of the chip's 613 blocks; without a pin
    budget ("off": job 220's code) the 4 pins (252 blocks) leave 361 free and nothing reclaimable: the head never
    fits, the turn 2s wait behind it, nothing runs, and the router's progress watchdog fails the service with its
    dump. With the budget (613 blocks - one 16k request's 513 = 100) the second turn 2 pins only 37 blocks and the
    last two none (c_d 0, full transfers): the head is admitted, then everything else, every output exact."""
    h = harness(decode_seqs=8, decode_blocks=2 + 513 + 100, prefill_blocks=1025)
    dec = h.pools[2].sched
    assert dec.pin_budget == [100]
    if budget == "off":
        for sched, _, _ in h.pools[2].ranks:
            sched.pin_budget = [10 ** 9]
    lanes = [prompt_of(900 + i, 2000) for i in range(4)]
    r1 = [h.submit(p, 40, affinity=f"lane{i}") for i, p in enumerate(lanes)]
    h.run(r1)
    h.drain()
    assert dec.tries[0].cached_tokens == 4 * 2016 and dec.tries[0].pinned == [0]
    admit = dec.admit
    dec.admit = lambda: []  # hold decode admission until every import is queued
    p2 = [p + h.fe.tokens[r] + prompt_of(910 + i, 50) for i, (p, r) in enumerate(zip(lanes, r1))]
    r2 = [h.submit(p, 10, affinity=f"lane{i}") for i, p in enumerate(p2)]
    big = prompt_of(920, 12000)
    rb = h.submit(big, 20)
    for _ in range(3000):
        if len(dec.queue[0]) == 5:
            break
        h.step()
    q = dec.queue[0]
    q.sort(key=lambda s: s.rid != rb)  # the fresh request's import first (prefill timing decides this order)
    c_d = [s.c_d for s in sorted(q[1:], key=lambda s: s.rid)]  # in announce order
    assert q[0].rid == rb and c_d == ([2016, 1184, 0, 0] if budget == "on" else [2016] * 4)
    dec.admit = admit
    if budget == "off":
        for _ in range(300):
            h.step()
        assert not dec.running[0] and len(dec.queue[0]) == 5 and dec.queue[0][0].rid == rb
        assert dec.tries[0].pinned == [4 * 63] and dec.counters["admit_waits"] > 0
        stuck_since = h.router.last_progress
        for _ in range(100):
            h.step()
        assert h.router.last_progress == stuck_since  # no progress event while deadlocked
        for t, fails in ((stuck_since + h.router.progress_s - 1, False), (stuck_since + h.router.progress_s + 1, True)):
            h.router.heartbeat = {k: t for k in h.router.heartbeat}  # the leaders' statistics keep coming
            assert h.router.check(t) == fails
        assert len(h.failed) == 1 and h.failed[0].startswith("no progress for")
        return
    h.run(r2 + [rb])
    for r, p in zip(r2, p2):
        assert h.fe.tokens[r] == pd_expected(p, 10), r
    assert h.fe.tokens[rb] == pd_expected(big, 20)
    assert dec.counters["pin_truncated"] == 3 and dec.counters["pin_truncated_tokens"] == 832 + 2 * 2016
    assert h.router.counters["cd_hits"] == 2 and h.router.counters["full_transfers"] == 4 + 3
    h.drain()
    assert dec.tries[0].pinned == [0]


def test_pd_synthetic_acceptance_holds_the_frozen_al(harness):
    h = harness(accept_mode="synthetic", al=2.06)
    rids = [h.submit(prompt_of(80 + i, 150), 120) for i in range(4)]
    h.run(rids)
    sp = h.pools[2].sched.spec
    assert sp["drafted_tokens"] == 2 * sp["verify_steps"]
    assert abs(sp["committed_tokens"] / sp["verify_steps"] / 2.06 - 1) < 0.02
    assert all(len(h.fe.tokens[r]) == 120 for r in rids)
    h.drain()


def test_pd_debug_knobs_pin_pool_and_group_and_keep_exact_acceptance(harness):
    """The job driver's smoke knobs (FLASHNEXT_PD_DEBUG=1 at the frontend): "pd" pins the prefill pool and the decode
    group, and "accept": "real" keeps a request's exact acceptance inside a synthetic-acceptance pool, beside forced
    requests in the same steps; the forced requests' error diffusion counts only their own verifies."""
    h = harness(accept_mode="synthetic", al=2.06)
    h.router.debug = True
    real = [(prompt_of(400 + i, 300 + 37 * i), 60, dict(pool=i % 2, chip=0, accept="real")) for i in range(6)]
    forced = [(prompt_of(450 + i, 280), 90, None) for i in range(4)]
    rids = [h.submit(p, n, pd=pd) for p, n, pd in real + forced]
    h.run(rids)
    for rid, (p, n, _) in zip(rids, real):
        assert h.fe.tokens[rid] == pd_expected(p, n), rid
    for rid, (_, n, _) in zip(rids[len(real):], forced):
        assert len(h.fe.tokens[rid]) == n
    done = {d["rid"]: d for d in h.router.debug_done}
    for rid, (p, _, pd) in zip(rids, real):
        assert (done[rid]["pool"], done[rid]["group_d"]) == (f"prefill{pd['pool']}", pd["chip"]), done[rid]
        assert done[rid]["prompt"] == len(p) and done[rid]["c1"] == len(p)
    syn = h.pools[2].sched.syn
    assert abs(syn.committed / syn.steps / 2.06 - 1) < 0.03, (syn.committed, syn.steps)
    h.drain()


def test_pd_debug_chip_pin_overrides_the_choice():
    """Decode group choice under the knob: the pinned group (its own retention match), whatever the load; out of
    range is an error."""
    _, dec = fake_pool_profiles(tp=1, dp=2, kv_shards=1)
    eng, ecfg = make_engine(dec, "decode", 0, 2, collective=lambda x: x)
    sched = PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, accept_mode="real")

    def new(rid, pd=None):
        rec = dict(op="new", rid=rid, request_id=f"r{rid}", prompt=prompt_of(rid, 100), max_new=8, ignore_eos=True,
                   eos=EOS)
        return dict(rec, pd=pd) if pd else rec

    ann, _ = sched.apply([new(0), new(1), new(2, dict(chip=1)), new(3, dict(chip=1)), new(4, dict(chip=1))])
    assert [(rid, g) for rid, g, _ in ann] == [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1)]
    with pytest.raises(ValueError, match="pd.chip 2"):
        sched.apply([new(5, dict(chip=2))])


def test_pd_debug_knobs_are_off_unless_enabled(monkeypatch):
    from merlin.serving.qwen3_8_flash_next.service import protocol as P
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    body = dict(request_id="x", token_ids=[5, 6, 7], max_new_tokens=4, pd=dict(chip=1, accept="real"))
    monkeypatch.delenv("FLASHNEXT_PD_DEBUG", raising=False)
    with pytest.raises(P.InvalidRequest, match="unknown fields"):
        P.validate_generate(dict(body), PROFILES["AGENTX_PD16"])
    monkeypatch.setenv("FLASHNEXT_PD_DEBUG", "1")
    req = P.validate_generate(dict(body), PROFILES["AGENTX_PD16"])
    rec = json.loads(P.new_record(3, req))
    assert rec["pd"] == dict(chip=1, accept="real") and "temperature" not in rec
    req = P.validate_generate(dict(body, pd=dict(sample=[1.0, 20, 0.95], seed=7)), PROFILES["AGENTX_PD16"])
    rec = json.loads(P.new_record(4, req))
    assert (rec["temperature"], rec["top_k"], rec["top_p"], rec["seed"]) == (1.0, 20, 0.95, 7)
    for bad in (dict(chip=-1), dict(accept="synthetic"), dict(sample=[0.0, 20, 0.9]), dict(other=1), [1]):
        with pytest.raises(P.InvalidRequest):
            P.validate_generate(dict(body, pd=bad), PROFILES["AGENTX_PD16"])
    with pytest.raises(P.InvalidRequest, match="P/D profile"):
        P.validate_generate(dict(body), PROFILES["AGENTX_2CHIP"])
    plain = P.validate_generate(dict(request_id="y", token_ids=[5], max_new_tokens=2), PROFILES["AGENTX_PD16"])
    assert "pd" not in json.loads(P.new_record(5, plain))


def test_decode_role_warms_the_mtp_self_test_prefill_shape():
    """plan 56's decode_pd.mtp_self_test prefills one chunk at the smallest context bucket: the decode pool warms
    ("prefill", 512, 16384) beside its decode shapes when the self-test runs, and only then."""
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import role_shapes
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    dec = PROFILES["AGENTX_PD16"].pool_profile("decode")
    plain = role_shapes(dec, "decode", 32)
    assert plain and all(s[0] == "decode" for s in plain) and ("decode", 8, 16384) in plain
    assert ("decode", 8, 262144) in plain
    assert role_shapes(dec, "decode", 32, mtp_selftest=True) == [("prefill", 512, 16384)] + plain


def test_mtp_margin_probe_records_tokens_and_margins_per_arm():
    """pd_rank.mtp_margin_probe on a stub engine (tp 1, 2 groups, k 2): the traced decode steps' logits give each
    emitted token its verify row's top-1 and margin, arms split where the group's request objects change, and the
    self-test's failure (problems) is recorded, not raised."""
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import mtp_margin_probe

    V, L = 50, 3

    class Eng:
        own, ecfg = 1, SimpleNamespace(mtp_k=2, tp=1)

        def decode_step(self, batches, B=None, C=None, accept=None, trace=False):
            assert trace
            lg = torch.zeros(len(batches[self.own]) * L, V)
            out = []
            for g, reqs in enumerate(batches):
                og = []
                for b, r in enumerate(reqs):
                    r.n += 1
                    toks = [10 + r.n, 20 + r.n] if accept is None else [30 + r.n]
                    og.append(toks)
                    if g == self.own:
                        for j, t in enumerate(toks):
                            lg[b * L + j, t] = 5.0 + j
                            lg[b * L + j, 0] = 4.5 if r.n == 2 else 0.0
                out.append(og)
            return out, dict(logits_local=lg)

    def self_test(eng, log=None, step=None):
        for arm in range(4):  # fresh requests per arm, as decode_pd.mtp_self_test
            reqs = [[SimpleNamespace(n=0) for _ in range(2)] for _ in range(2)]
            for _ in range(2):
                step(reqs, B=8, accept=None if arm in (0, 3) else [[0, 0], [0, 0]])
        e = RuntimeError("MTP protocol self-test failed: exact: group 1 tokens differ from group 0's")
        e.self_test_report = dict(problems=["exact: group 1 tokens differ from group 0's"])
        raise e

    res = mtp_margin_probe(Eng(), self_test, n_tokens=3)
    assert res["group"] == 1 and res["passed"] is False
    assert res["problems"] == ["exact: group 1 tokens differ from group 0's"]
    assert list(res["arms"]) == ["exact", "replay", "zero", "short"]
    assert res["arms"]["exact"][0] == [[11, 11, 5.0], [21, 21, 6.0], [12, 12, 0.5]]  # step 2: runner-up at 4.5
    assert res["arms"]["zero"][1] == [[31, 31, 5.0], [32, 32, 0.5]]


def test_mtp_self_test_mode_env():
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import mtp_selftest_mode

    assert mtp_selftest_mode({}) == "report"
    assert [mtp_selftest_mode({"FLASHNEXT_PD_MTP_SELFTEST": m}) for m in ("gate", "report", "off")] == \
        ["gate", "report", "off"]
    with pytest.raises(ValueError, match="gate, report or off"):
        mtp_selftest_mode({"FLASHNEXT_PD_MTP_SELFTEST": "warn"})


def test_pd_synthetic_needs_an_engine_accept_hook():
    _, dec = fake_pool_profiles(tp=1, dp=1, kv_shards=1)
    eng, ecfg = make_engine(dec, "decode", 0, 1)
    eng.decode_step = lambda batches, B=None, C=None, trace=False, sampling=None: None
    with pytest.raises(RuntimeError, match="accept"):
        PDDecodeScheduler(eng, ecfg, profile=dec, max_num_seqs=4, accept_mode="synthetic")


def test_serve_pd_refuses_synthetic_acceptance_before_warmup(monkeypatch):
    """A measure launch (FLASHNEXT_MTP_ACCEPT=synthetic) on a decode engine without decode_step(accept=) fails before
    the decode pool warms up (no compile of minutes first)."""
    from merlin.serving.qwen3_8_flash_next.service import pd_rank

    _, dec = fake_pool_profiles(tp=1, dp=1, kv_shards=1)
    eng, ecfg = make_engine(dec, "decode", 0, 1)
    eng.decode_step = lambda batches, B=None, C=None, trace=False, sampling=None: None
    eng.warmup = lambda *a, **k: (_ for _ in ()).throw(AssertionError("warmed up first"))
    monkeypatch.setenv("FLASHNEXT_MTP_ACCEPT", "synthetic")
    spec = SimpleNamespace(role="decode", profile_obj=dec, arenas=None)
    with pytest.raises(RuntimeError, match="accept"):
        pd_rank.serve_pd(eng, ecfg, spec, block=32, barrier=lambda: None, log=lambda *a: None)


def test_handoff_selftests_pass_on_the_stub_engines():
    pre, dec = fake_pool_profiles(tp=1, dp=2, kv_shards=1)
    arenas = pd_arena.create(1, 64 * pd_arena.UNIT)
    try:
        hs = pd_arena.handles(arenas, spawning=False)
        for rank in range(2):
            eng, _ = make_engine(pre, "prefill", rank, 2)
            out = selftest_export(eng, ArenaIO(eng, SimpleNamespace(arenas=hs)), log=lambda *a: None)
            assert out["ok"] and all(not a.requests for a in eng.allocs)
        eng, _ = make_engine(dec, "decode", 0, 2, collective=lambda x: x)
        out = selftest_import(eng, ArenaIO(eng, SimpleNamespace(arenas=hs)), log=lambda *a: None)
        assert out["ok"] and out["roundtrip"] and all(not a.requests for a in eng.allocs)
    finally:
        for a in arenas:
            a.close()


def test_parse_pd_records_rejects_unknown_ops():
    assert parse_pd_records(b'[{"op": "export", "rid": 3}]')[0]["op"] == "export"
    with pytest.raises(ValueError):
        parse_pd_records(b'[{"op": "step", "rid": 3}]')


def test_pd_async_import_rounds_join_after_the_final_and_cancel_while_importing():
    """FLASHNEXT_PD_ASYNC_HANDOFF on the in-process service: a 1000-token import (32 blocks; the stub's 2-block chunks,
    2 per step) runs in 8 rounds, one per step on alternating staging sets, its final in the last; the request joins
    the batch in the step after (8 steps after admission), its extent stays allocated until then, and its stream is
    exact. A request cancelled half-way through its rounds gets no further round, is acked and frees everything."""
    h = Harness(async_handoff=True)
    try:
        dec = h.pools[2].sched
        fake = dec.stager.st
        p = prompt_of(900, 1000)
        rid = h.submit(p, 6)
        seen = held = 0
        for _ in range(2000):
            if dec.importing[0]:
                seen += 1
                held += h.router.alloc.used > 0
            if rid in h.fe.reasons:
                break
            h.step()
        assert h.fe.tokens[rid] == pd_expected(p, 6)
        rounds = [x for x in fake.issued if x[1] or x[2]]
        assert len(rounds) == 8 and all(len(w) == 2 for _, w, _ in rounds), rounds
        assert [f for _, _, f in rounds] == [[]] * 7 + [[rid]]
        assert [par for par, _, _ in rounds] == [rounds[0][0], 1 - rounds[0][0]] * 4  # one round per step
        assert seen == held == 8 and list(dec.samples["join_steps"]) == [8]
        assert dec.counters["async_chunks"] == 16 and dec.counters["async_finals"] == 1
        p2 = prompt_of(901, 1000)
        r2 = h.submit(p2, 50)
        for _ in range(2000):
            if dec.importing[0] and dec.importing[0][0].issued >= 8:
                break
            h.step()
        n_issued = len(fake.issued)
        h.cancel(r2)
        h.drain()
        assert r2 in h.fe.cancelled and r2 not in h.fe.tokens
        assert all(r2 not in [j for j, _ in w] for _, w, _ in fake.issued[n_issued:])  # no round after the cancel
        r3 = h.submit(prompt_of(902, 100), 3)
        h.run([r3])
        assert h.fe.tokens[r3] == pd_expected(prompt_of(902, 100), 3)
        h.drain()
    finally:
        h.close()


def test_pd_async_export_reads_back_inside_the_next_step_and_keeps_the_blocks_until_then():
    """FLASHNEXT_PD_ASYNC_HANDOFF on the prefill pools: every export launches at the boundary and is read back and packed
    inside that step (the stub builds the record at the read-back and asserts the request still holds its blocks: a
    release before it would also hand them to the step's new requests); the exported acks follow the step; outputs
    are exact. A chunk budget of 0 sends every export down the synchronous path instead, with the same outputs."""
    for budget in (None, 0):
        h = Harness(async_handoff=True)
        try:
            if budget is not None:
                for p in h.pools[:2]:
                    for sched, _, _ in p.ranks:
                        sched.exporter_async.max_chunks = budget
            reqs = [(prompt_of(950 + i, n), m) for i, (n, m) in enumerate([(300, 5), (1000, 4), (77, 3), (2049, 6),
                                                                           (520, 2), (700, 7)])]
            rids = [h.submit(p, m) for p, m in reqs]
            h.run(rids)
            for rid, (p, m) in zip(rids, reqs):
                assert h.fe.tokens[rid] == pd_expected(p, m), (budget, rid)
            ax = [sched.async_export for p in h.pools[:2] for sched, _, _ in p.ranks]
            if budget is None:
                assert sum(a["exports"] for a in ax) > 0 and all(a["sync_exports"] == 0 for a in ax)
                tr = [t for a in ax for t in a["trace"]]
                assert tr and all(t["finish_ms"] >= 0 and t["exports"] >= 1 for t in tr)
            else:
                assert all(a["exports"] == 0 for a in ax)
                assert sum(p.sched.async_export["sync_exports"] for p in h.pools[:2]) == len(reqs)  # the leaders
            h.drain()
        finally:
            h.close()
