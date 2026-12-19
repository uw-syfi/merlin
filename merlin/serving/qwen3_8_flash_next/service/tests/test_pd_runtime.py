"""Plan 57's P/D runtime on CPU: arenas, the wire format, the retention trie, the AGENTX_PD16 profile and the
supervisor's groups, then the whole protocol in process: the real router (pd_runtime), the real pool schedulers
(pd_prefill_sched, pd_decode_sched) with the real arena adapters (pd_rank.ArenaIO over memfd arenas) on the stub
engines of pd_fake_engine (outputs depend on every KV position: a lost, misplaced or stale block changes them).

The in-process harness runs prefill0 with 2 DP groups (2 rank objects, stepped in order), prefill1 with 1, decode
with 1 (TP 1, kv_shards 1). The multi-rank SPMD path (gloo worlds, TP 2, kv_shards 2, the decode collective) runs in
test_pd_service.py through the real supervisor.
"""

from __future__ import annotations

import collections
import gc
import json
import os
import random
import struct
from array import array
from types import SimpleNamespace

import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR
from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire
from merlin.serving.qwen3_8_flash_next.service import pd_arena, prompt_slab
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import (DSeq, PDDecodeScheduler, RetentionTrie,
                                                                         SynAccept)
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import TRACE_FIELDS, TRACE_STATS, PDPrefillScheduler
from merlin.serving.qwen3_8_flash_next.service.pd_rank import (ArenaIO, AsyncExport, AsyncImport, parse_pd_records,
                                                                pd_record_parser, selftest_export, selftest_import)
from merlin.serving.qwen3_8_flash_next.service.pd_runtime import PDRouter, early_finish_enabled
from merlin.serving.qwen3_8_flash_next.service.profiles import CORES_PER_CHIP, PROFILES, AgentXPD16Profile, PoolSpec
from merlin.serving.qwen3_8_flash_next.service.frontend import block_hashes
from merlin.serving.qwen3_8_flash_next.service.protocol import append_ph, join_records, strip_ph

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


def _role_geometry(ecfg, cfg, ple_window: int):
    """pd_wire.geometry_from_pools of the StateManager pools this EngineConfig builds, on the meta device (plan 57's
    service/pd_geometry.role_geometry: one KV head per QSA layer stands in, kv_rows is not compared)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.state import StateManager
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops

    def lw_of(attn: bool, ple: bool) -> dict:
        lw = {"kind": "qsa" if attn else "gdn"}
        if attn:
            lw["qsa"] = {"k_proj": torch.empty(qsa_ops.HEAD_DIM, 1, device="meta")}
        if ple:
            lw["ple"] = {}
        return lw

    w = {"layers": {i: lw_of(cfg.is_attention(i), i in cfg.ple_layer_ids) for i in range(cfg.num_hidden_layers)}}
    if getattr(ecfg, "mtp", False) or getattr(ecfg, "load_mtp", False):
        w["mtp"] = lw_of(True, False)
    st = StateManager(ecfg, cfg, w, torch.device("meta"))
    return pd_wire.geometry_from_pools(st.pools, ecfg.kv_shards, ple_window)


def test_pd16_roles_report_one_record_geometry(tmp_path):
    """j238 / plan 57's gate (service/pd_geometry, d6ce4c9): AGENTX_PD16's decode pool (G1's gdn_win / gdn_pend pools,
    the PLE window's 12 PLE rows) reported 145 state entries against the prefill's 73 and was refused at ready. The
    record geometry is pd_wire.STATE_POOLS with the PLE record rows (ple_window_rows of each role's EngineConfig): both
    roles report the same kv layers, shards and state; without the PLE window term the decode's 12 rows still differ."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
    from merlin.serving.qwen3_8_flash_next.neuron.engine.synth_checkpoint import TEXT_CONFIG
    from merlin.serving.qwen3_8_flash_next.reference.config import TextConfig

    (tmp_path / "config.json").write_text(json.dumps(dict(text_config=TEXT_CONFIG)))
    cfg = TextConfig.from_model_dir(str(tmp_path))
    p = PROFILES["AGENTX_PD16"]
    pe = EngineConfig(**p.pool_profile("prefill").engine_kwargs())
    de = EngineConfig(**p.pool_profile("decode").engine_kwargs())
    assert de.ple_window and de.impls.get("gdn_decode") == "g1" and not getattr(pe, "ple_window", False)
    pg = _role_geometry(pe, cfg, pd_wire.ple_window_rows(pe))
    dg = _role_geometry(de, cfg, pd_wire.ple_window_rows(de))
    assert pd_wire.ple_window_rows(de) == de.mtp_k + 1 and pd_wire.ple_window_rows(pe) == 0
    assert (pg["kv_layers"], pg["kv_shards"], pg["state"]) == (dg["kv_layers"], dg["kv_shards"], dg["state"])
    assert len(pg["state"]) == 2 * sum(not cfg.is_attention(i) for i in range(cfg.num_hidden_layers)) + len(
        cfg.ple_layer_ids)
    raw = _role_geometry(de, cfg, 0)
    assert [e for e in raw["state"] if e not in pg["state"]] == [
        [n, [cfg.ple_conv_state_len + de.mtp_k + 1] + sh[1:], dt] for n, sh, dt in pg["state"] if n.startswith("ple.")]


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
    assert pre.host_kv_bytes == 21 << 30 and pre.engine_kwargs()["pd_mtp"] and pre.sample_k == 64  # job C's tier
    assert max(dec.context_buckets) == 262144 and P.sample_k == min(pre.sample_k, dec.sample_k) == 20
    assert (cfg["tp"], cfg["dp"], cfg["ep"], cfg["kv_shards"], cfg["max_num_seqs"]) == (4, 8, 32, 2, 8)  # B10 out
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
        self.places = {}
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
            for rid, chip, cached, place in items:
                self.admits[rid] = (chip, cached)
                self.places[rid] = place
        elif kind == "cancelled":
            self.cancelled.extend(items)
        elif kind == "place":  # FLASHNEXT_PD_KV_DIAG: an import's record
            for rid, extra in items:
                self.places[rid] = dict(self.places.get(rid) or {}, **extra)


class Pool:
    def __init__(self, k, name, role, profile, nranks, handles, emit_cb, async_handoff=False, slab=None, **sched_kw):
        self.k, self.name, self.role, self.profile = k, name, role, profile
        self.queue, self.ranks = [], []
        # as serve_pd: msgspec where the pool's profile sets record_msgspec (plans 105 / 118: the 200M pools)
        self.parse = pd_record_parser(role, bool(getattr(profile, "record_msgspec", False)))
        # plan 121 (FLASHNEXT_PROMPT_SLAB=1): as serve_pd, the pool resolves the records' prompt references (one
        # SlabReader per pool here: the pool's ranks share its parsed records)
        self.parse = prompt_slab.slab_parser(self.parse, slab, as_list=role == "prefill")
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
        recs = self.parse(join_records(raws)) if raws else []
        busy = bool(recs)
        for sched, _, _ in self.ranks:
            info = sched.step(recs)
            busy |= info is not None
        return busy

    @property
    def sched(self):
        return self.ranks[0][0]


class Harness:
    PREFILL_FIELDS = None  # PDPrefillProfile fields of both prefill pools (a test sets them: export_per_group, ...)

    # decode_blocks: 1,023 allocatable blocks (NULL and SINK excluded), so the decode pin budget (the blocks beyond one
    # max_context = 16k request's 513) leaves 510 blocks for retention matches; at <= 515 nothing may be pinned
    def __init__(self, arena_units=4096, first_token="decode", decode_seqs=4, decode_blocks=1025, accept_mode="real",
                 prefill_blocks=513, al=None, decode_dp=1, async_handoff=False, prefill_host_units=0,
                 router_placement="cost"):
        pre2, dec = fake_pool_profiles(tp=1, dp=decode_dp, kv_shards=1, decode_seqs=decode_seqs,
                                       decode_blocks=decode_blocks, prefill_blocks=prefill_blocks, prefill_dp=2)
        pre1, _ = fake_pool_profiles(tp=1, dp=1, kv_shards=1, prefill_blocks=prefill_blocks)
        if prefill_host_units:  # the prefill pools' host KV tier (units of the fake's UNIT_BYTES per rank)
            from dataclasses import replace

            from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES

            pre2, pre1 = (replace(p, host_kv_bytes=prefill_host_units * UNIT_BYTES) for p in (pre2, pre1))
        if self.PREFILL_FIELDS:
            from dataclasses import replace

            pre2, pre1 = (replace(p, **self.PREFILL_FIELDS) for p in (pre2, pre1))
        self.arenas = pd_arena.create(1, arena_units * pd_arena.UNIT)
        handles = pd_arena.handles(self.arenas, spawning=False)
        # plan 121: FLASHNEXT_PROMPT_SLAB=1 sends prompts through the slab (its size and hold from the environment)
        self.slab = (prompt_slab.PromptSlab(prompt_slab.slab_bytes(), hold=prompt_slab.hold_s())
                     if prompt_slab.slab_of() else None)
        readers = [prompt_slab.SlabReader(pd_arena.handles([self.slab.arena], spawning=False)[0])
                   for _ in range(3)] if self.slab is not None else [None] * 3
        self.fe = Frontend()
        # the router's deployment: the served cost placement unless `router_placement` says "hint" (main's)
        prof = SimpleNamespace(first_token=first_token, draft_tokens=2, router_placement=router_placement)
        self.groups = [SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0, 1]),
                       SimpleNamespace(index=1, name="prefill1", role="prefill", chips=[2]),
                       SimpleNamespace(index=2, name="decode", role="decode", chips=[3])]
        self.pools = [Pool(0, "prefill0", "prefill", pre2, 2, handles, self._emit, async_handoff=async_handoff,
                           slab=readers[0]),
                      Pool(1, "prefill1", "prefill", pre1, 1, handles, self._emit, async_handoff=async_handoff,
                           slab=readers[1]),
                      Pool(2, "decode", "decode", dec, decode_dp, handles, self._emit, accept_mode=accept_mode,
                           al=al, async_handoff=async_handoff, slab=readers[2])]
        self.readers = [r for r in readers if r is not None]
        self.router = PDRouter(prof, self.groups, self.arenas, self.pools, log=lambda *a: None, fail=self._fail)
        self.router.slab = self.slab
        self.router.attach(self.fe, None)
        for p in self.pools:
            eng, ecfg = p.ranks[0][1], p.ranks[0][1].ecfg
            self.router.on_ready(p.k, dict(pd=dict(role=p.role, geometry=eng.pd_geometry(), tp=ecfg.tp,
                                                   kv_shards=ecfg.kv_shards, mtp_k=ecfg.mtp_k)))
        self.router.start_serving()
        self.next_rid = 0
        self.failed = []
        # plan 105: records carry block hashes, as the deployment's frontend's with record_hashes (the replays' key)
        self.record_hashes = os.environ.get("FLASHNEXT_RECORD_HASHES", "0") == "1"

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
        hashes = block_hashes(rec["prompt"]) if self.record_hashes else None
        pt = self.slab.put(rec["prompt"]) if self.slab is not None else None
        if pt is not None:  # plan 121: as the frontend's records, "pt" in the place of "prompt"
            rec = {("pt" if k == "prompt" else k): (pt if k == "prompt" else v) for k, v in rec.items()}
        raw = json.dumps(rec).encode()
        self.router.inbox.put(append_ph(raw, hashes) if self.record_hashes else raw)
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
                    assert not sched.ready and not sched.exports and not getattr(sched, "exporting", None)
                else:  # FLASHNEXT_PD_ANNOUNCE=soft: no hint outlives its request
                    assert not sched.soft_hints, (p.name, list(sched.soft_hints))
                    assert all(nd.hints == 0 for tr in sched.tries for nd in _trie_nodes(tr)), p.name
        assert not self.failed, self.failed
        if self.slab is not None:  # every retired request's region freed: only the held ones still allocated
            sl, st = self.slab, self.slab.stats()
            held = sum(sl.alloc._used[(off - prompt_slab.UNIT) // prompt_slab.UNIT] for _, off in sl.held)
            assert st["frees"] == st["puts"] and st["alloc"]["used_units"] == held, st

    def close(self):
        for a in self.arenas:
            a.close()
        for r in self.readers:
            r.close()
        if self.slab is not None:
            self.slab.close()


def _trie_nodes(tr):
    stack = list(tr.root.children.values())
    while stack:
        nd = stack.pop()
        stack.extend(nd.children.values())
        yield nd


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
        census = {"pc", "pc_free", "pc_mov", "pc_use"} if sched.place_census is not None else set()  # plan 102's
        assert len(tr) == sched.counters["prefill_carrying_steps"] and set(tr[0]) == set(TRACE_FIELDS) | census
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
            assert 0 <= e["restore_ms"] + e["admit_evict_ms"] <= e["sched_ms"] + 1e-2
        cw = sched.stats()["chunk_wall_s"]
        assert set(cw) == {"find", "evict", "snapshot", "insert"} and sched.counters["snapshots"] > 0


def test_pd_prefill_rank_spread_and_region_timeline(harness, monkeypatch):
    """Every RANK_GATHER_EVERY carrying steps the ranks' rows are gathered (here a stand-in: this rank and a copy 5 ms
    slower, whose boundary also spent 7 ms more in host-tier restores) into per-step wall spreads and the host skew's
    attribution (Job E: the copy is the slowest rank by host time, slow in restores); one step in region_every keeps
    the engine's region timeline."""
    from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS

    monkeypatch.setattr(PS, "RANK_GATHER_EVERY", 2)
    h = harness()
    calls = []

    def gather(rows):
        calls.append(len(rows))
        width = len(PS.RANK_FIELDS) + (len(PS.RESTORE_RANK_FIELDS) if PS.restore_diag_of() else 0)  # plan 111
        assert all(len(r) == width for r in rows)
        return [rows, [[r[0], r[1] + 5.0] + r[2:9] + [r[9] + 7.0, r[10], r[11] + 7.0] + r[12:] for r in rows]]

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
            assert e["host_slow_rank"] == 1 and e["slow_op"] == "restore" and e["slow_op_ms"] == 3.5, e
            assert e["skew"]["restore"] == 3.5 and e["skew"]["pre_other"] == 0.0 == e["skew"]["between"], e
            assert e["host_max"] - e["host_med"] == pytest.approx(3.5, abs=2e-3) and e["pre_max"] - e["pre_med"] == \
                pytest.approx(3.5, abs=2e-3)
            st = steps[e["step"]]
            assert e["between_max"] == st["between_ms"] and set(e["skew"]) == set(PS.SKEW_OPS)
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
    # the placement record (requests.jsonl `place`): router sticky, pool scheduler prefix, a device hit, no host
    pl1, pl2 = h.fe.places[r1], h.fe.places[r2]
    assert pl1["route"] == "least" and pl1["why"] == "free" and pl1["dev"] == pl1["host"] == 0
    assert pl2["route"] == "sticky" and pl2["why"] == "prefix" and pl2["pool"] == pl1["pool"]
    assert (pl2["dev"], pl2["host"], pl2["restore"], pl2["dev_best"]) == (672, 0, 0, 672)
    assert pl2["chip"] == h.fe.admits[r2][0] and pl2["group"] == pl1["group"] and pl2["away"] == 0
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
    assert h.fe.places[r2]["pool"] == "prefill1" and h.fe.places[r2]["route"] == "least"
    assert h.fe.places[r1]["pool"] == "prefill0"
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


def test_pd_announce_at_prefilled_pins_only_from_ready_to_import(harness, monkeypatch):
    """FLASHNEXT_PD_ANNOUNCE=prefilled: the decode pool hears of a request only once its prefill is done, so while a
    turn prefills the decode holds no announce and no pin for it; its retention match is taken then (turn 2: c_d >
    0); a turn whose retention was evicted while it prefilled is a full transfer (c_d 0), exact either way. A
    one-token request and a request cancelled while it prefills never reach the decode pool."""
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    h = harness()
    assert h.router.announce == "prefilled"
    dec = h.pools[2].sched
    assert not dec.rid_ordered
    p1 = prompt_of(1100, 2100)
    r1 = h.submit(p1, 30, affinity="a")
    h.run([r1])
    h.drain()
    p2 = p1 + h.fe.tokens[r1] + prompt_of(1101, 3000)  # a long delta: several prefill steps
    r2 = h.submit(p2, 20, affinity="a")
    prefilling = 0
    for _ in range(2000):
        R = h.router.reqs.get(r2)
        if r2 in h.fe.reasons or R is None:
            break
        if R.p_state == "prefill":
            prefilling += 1
            assert not R.announced and r2 not in dec.live and sum(dec.announced) == 0
            assert all(sum(tr.pinned) == 0 for tr in dec.tries)
        h.step()
    assert prefilling > 1 and h.fe.tokens[r2] == pd_expected(p2, 20)
    c = h.router.counters
    assert c["cd_hits"] == 1 and c["cd_tokens"] == (2100 + 30 - 1) // 32 * 32
    h.drain()
    # turn 3: the retention evicted while it prefills -> full transfer
    p3 = p2 + h.fe.tokens[r2] + prompt_of(1102, 500)
    r3 = h.submit(p3, 12, affinity="a")
    h.step()
    assert not h.router.reqs[r3].announced
    for tr in dec.tries:
        while (v := tr.victim()) is not None:
            tr.evict(v)
    h.run([r3])
    assert h.fe.tokens[r3] == pd_expected(p3, 12) and c["full_transfers"] == 2 and c["cd_hits"] == 1
    # a one-token request ends at the prefill and a request cancelled in prefill: neither reaches the decode pool
    announced = dec.counters["announced"]
    r4 = h.submit(prompt_of(1103, 700), 1)
    r5 = h.submit(prompt_of(1104, 6000), 50)
    h.step()
    h.cancel(r5)
    h.run([r4])
    h.drain()
    assert h.fe.tokens[r4] == pd_expected(prompt_of(1103, 700), 1) and r5 in h.fe.cancelled
    assert dec.counters["announced"] == announced and c["early_finish"] == 1


@pytest.mark.parametrize("announce", ["arrival", "prefilled", "soft"])
def test_pd_pins_held_through_the_prefill_wait_starve_decode(harness, announce, monkeypatch):
    """Job 224 in miniature (no pin budget, to isolate the pins' lifetime): 4 sessions' turn 1 are retained on the
    decode chip (63 blocks each); their turn 2s wait in prefill0's queue (admission held, as job 224's waited ~88 s)
    while a fresh 12k-token request is prefilled on prefill1 and imported. Announced at arrival, the 4 waiting turn
    2s pin 252 of the chip's 613 blocks: the fresh request (376 blocks) cannot be admitted while they wait. Announced
    at "prefilled", nothing is pinned during the wait: the fresh request is admitted (evicting the tail of the
    retention) and finishes; then the turn 2s finish on what is left of their matches (shorter c_d or a full
    transfer), every output exact. Soft: as "prefilled" (its hints never pin; these 2,016-token matches are below
    MATCH_MIN: not hinted)."""
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", announce)
    h = harness(decode_seqs=8, decode_blocks=2 + 513 + 100, prefill_blocks=1025)
    dec = h.pools[2].sched
    for sched, _, _ in h.pools[2].ranks:
        sched.pin_budget = [10 ** 9]
    lanes = [prompt_of(1200 + i, 2000) for i in range(4)]
    r1 = [h.submit(p, 40, affinity=f"l{i}", pd={"pool": 0}) for i, p in enumerate(lanes)]
    h.run(r1)
    h.drain()
    assert dec.tries[0].cached_tokens == 4 * 2016
    held = [(sched, sched.admit) for sched, _, _ in h.pools[0].ranks]
    for sched, _ in held:
        sched.admit = lambda: []
    p2 = [p + h.fe.tokens[r] + prompt_of(1210 + i, 50) for i, (p, r) in enumerate(zip(lanes, r1))]
    r2 = [h.submit(p, 10, affinity=f"l{i}", pd={"pool": 0}) for i, p in enumerate(p2)]
    big = prompt_of(1220, 12000)
    rb = h.submit(big, 20, pd={"pool": 1})
    for _ in range(1500):
        if rb in h.fe.reasons:
            break
        h.step()
    if announce == "arrival":
        assert rb not in h.fe.reasons and dec.tries[0].pinned == [4 * 63] and not dec.running[0]
        assert [s.rid for s in dec.queue[0]] == [rb] and dec.counters["admit_waits"] > 0
        return
    assert h.fe.tokens[rb] == pd_expected(big, 20) and dec.tries[0].pinned == [0]
    for sched, admit in held:
        sched.admit = admit
    h.run(r2)
    for r, p in zip(r2, p2):
        assert h.fe.tokens[r] == pd_expected(p, 10), r
    c = h.router.counters
    assert c["cd_hits"] + c["full_transfers"] == 4 + 1 + 4 and c["full_transfers"] >= 5
    assert c["cd_tokens"] < 4 * 2016  # the fresh request's admission evicted (the tail of) some retention
    h.drain()
    assert dec.tries[0].pinned == [0]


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


@pytest.mark.parametrize("announce", ["arrival", "prefilled", "soft"])
def test_pd_cancel_at_every_stage_frees_everything(harness, announce, monkeypatch):
    """Random cancels over a loaded service (small arena: a backlog; two decode slots: an import queue) hit every
    request state; afterwards nothing leaks (extents, prefill/decode requests, router entries), finished requests are
    exact and cancelled ones streamed a prefix of their tokens. With FLASHNEXT_PD_ANNOUNCE=prefilled a request in
    prefill is not announced yet ("prefill/announcing"), and its cancel still reaches the frontend."""
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", announce)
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
            if R is None or R.cancelling:
                continue
            stage = ("backlog" if R in h.router.backlog else f"{R.p_state}/{R.d_state}")
            # a stage not cancelled in yet is cancelled more eagerly: the coverage does not hinge on the step timing
            # (export2's later releases keep requests longer in backlog / exporting)
            if rng.random() < (0.5 if stage not in hit else 0.08):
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
    if announce == "arrival":
        assert {"prefill/announced", "backlog", "exporting/announced", "done/importing", "done/running"} <= hit, hit
    else:  # the export waits for the decode's announced reply ("ready/announcing"): the cancels may miss its window
        assert {"prefill/announcing", "backlog", "done/importing", "done/running"} <= hit, hit
    cancelled = [r for r in reqs if r not in h.fe.reasons]
    assert sorted(cancelled) == sorted(h.fe.cancelled), (cancelled, h.fe.cancelled)


@pytest.mark.parametrize("announce", ["arrival", "prefilled", "soft"])
def test_pd_multi_turn_sessions_under_kv_and_arena_pressure(harness, announce, monkeypatch):
    """8 agent sessions x 3 turns, concurrent, over a decode chip whose KV holds ~4 sessions' histories and a small
    arena (a backlog): retention is pinned, truncated by the pin budget, evicted for admission and re-matched. Every
    turn finishes exactly, the router never fails (no stall, no progress watchdog), nothing leaks and no pin
    outlives its request (nor a soft hint: Harness.drain). Announced at "prefilled" (or "soft"), no request in prefill
    ever holds a decode announce or pin."""
    _pressure(harness, announce, monkeypatch)


def _pressure(harness, announce, monkeypatch) -> dict:
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", announce)
    h = harness(arena_units=24, decode_seqs=4, decode_blocks=1 + 513 + 120, prefill_blocks=1025)
    dec = h.pools[2].sched
    rng = random.Random(17)
    prompts = {i: prompt_of(1300 + i, rng.choice([1500, 2400, 3500])) for i in range(8)}
    turn = dict.fromkeys(prompts, 0)
    live = {h.submit(p, rng.choice([8, 24]), affinity=f"s{i}"): i for i, p in prompts.items()}
    max_new = {}
    for rid in live:
        max_new[rid] = h.router.reqs[rid].rec["max_new"]
    done = 0
    for _ in range(8000):
        if not live:
            break
        h.step()
        if announce != "arrival":
            for R in h.router.reqs.values():
                if R.p_state == "prefill":
                    assert not R.announced and R.rid not in dec.live, R.rid
        for rid in [r for r in live if r in h.fe.reasons]:
            i = live.pop(rid)
            p = prompts[i]
            assert h.fe.tokens[rid] == pd_expected(p, max_new[rid]), (i, turn[i])
            done += 1
            turn[i] += 1
            if turn[i] < 3:
                prompts[i] = p + h.fe.tokens[rid] + prompt_of(1400 + 10 * i + turn[i], rng.choice([200, 700]))
                nrid = h.submit(prompts[i], rng.choice([8, 24]), affinity=f"s{i}")
                max_new[nrid] = h.router.reqs[nrid].rec["max_new"]
                live[nrid] = i
    assert done == 24 and not live
    c = h.router.counters
    assert c["imports"] == 24 and c["cd_hits"] > 0 and not h.failed
    assert c["backpressure"] > 0 and dec.counters["evictions_for_admission"] > 0
    h.drain()
    assert all(sum(tr.pinned) == 0 for tr in dec.tries) and sum(dec.announced) == 0
    return dict(c, hinted=dec.counters["hinted"], hinted_evictions=dec.tries[0].counters["hinted_evictions"],
                evictions=dec.tries[0].counters["evictions"])


def test_pd_soft_announce_under_pressure_against_prefilled_and_arrival(harness, monkeypatch):
    """The pressure test's 24 turns in each mode: soft hints the returning sessions' matches (each next turn arrives
    as its previous one finishes), so its evictions take the sessions' last turns first: it transfers no more full
    prompts than "prefilled" and reuses at least as many retained tokens; "arrival" pins through the prefill wait."""
    got = {m: _pressure(harness, m, monkeypatch) for m in ("arrival", "prefilled", "soft")}
    print({m: {k: c[k] for k in ("cd_hits", "cd_tokens", "full_transfers", "hinted", "hinted_evictions",
                                  "evictions")} for m, c in got.items()})
    s, p = got["soft"], got["prefilled"]
    assert s["hinted"] > 0 and got["prefilled"]["hinted"] == got["arrival"]["hinted"] == 0
    assert s["full_transfers"] <= p["full_transfers"] and s["cd_tokens"] >= p["cd_tokens"]
    assert s["hinted_evictions"] < s["evictions"]


@pytest.mark.parametrize("announce", ["prefilled", "soft"])
def test_pd_soft_hint_keeps_queued_sessions_retention(harness, announce, monkeypatch):
    """Job 224's queue wait with deep matches (no pin budget, to isolate eviction order): 4 sessions (A) retain
    2,432 tokens each (>= MATCH_MIN), then 3 other sessions (B, never coming back) retain theirs, more recently used.
    A's turn 2s wait in prefill0's queue while a fresh 6k-token request on prefill1 needs ~108 retained blocks.
    "prefilled": least recently used first evicts A's (older) retention, so A's turn 2s import shorter matches. Soft:
    A's matches are hinted at arrival, so B's go first and A's turn 2s import all 4 x 2,432 tokens; nothing is
    pinned during the wait in either mode, the fresh request is admitted, every output is exact and no hint leaks."""
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", announce)
    h = harness(decode_seqs=8, decode_blocks=2 + 513 + 100, prefill_blocks=1025)
    dec = h.pools[2].sched
    for sched, _, _ in h.pools[2].ranks:
        sched.pin_budget = [10 ** 9]
    la = [prompt_of(1500 + i, 2400) for i in range(4)]
    lb = [prompt_of(1600 + i, 2400) for i in range(3)]
    ra = [h.submit(p, 40, affinity=f"a{i}", pd={"pool": 0}) for i, p in enumerate(la)]
    h.run(ra)
    h.drain()
    rb0 = [h.submit(p, 40, affinity=f"b{i}", pd={"pool": 0}) for i, p in enumerate(lb)]
    h.run(rb0)
    h.drain()
    assert dec.tries[0].cached_tokens == 7 * 2432 and dec.tries[0].counters["evictions"] == 0
    held = [(sched, sched.admit) for sched, _, _ in h.pools[0].ranks]
    for sched, _ in held:
        sched.admit = lambda: []
    p2 = [p + h.fe.tokens[r] + prompt_of(1510 + i, 50) for i, (p, r) in enumerate(zip(la, ra))]
    r2 = [h.submit(p, 10, affinity=f"a{i}", pd={"pool": 0}) for i, p in enumerate(p2)]
    big = prompt_of(1620, 6000)
    rbig = h.submit(big, 20, pd={"pool": 1})
    h.run([rbig])
    assert h.fe.tokens[rbig] == pd_expected(big, 20) and dec.tries[0].pinned == [0]
    ev = dec.tries[0].counters["evictions"]
    assert ev >= 100 and dec.counters["hinted"] == (4 if announce == "soft" else 0)
    for sched, admit in held:
        sched.admit = admit
    cd0 = h.router.counters["cd_tokens"]
    h.run(r2)
    for r, p in zip(r2, p2):
        assert h.fe.tokens[r] == pd_expected(p, 10), r
    cd = h.router.counters["cd_tokens"] - cd0
    if announce == "soft":
        assert cd == 4 * 2432 and dec.tries[0].counters["hinted_evictions"] == 0
    else:
        assert cd <= 4 * 2432 - 32 * ev
    h.drain()
    assert not dec.soft_hints and dec.tries[0].pinned == [0]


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
    """FLASHNEXT_PD_ASYNC_HANDOFF on the prefill pools: every export launches and is read back and packed in the
    step's pieces (export2's final form: no launch at the boundary; a read can carry into the next step, whose retire
    then releases it) (the stub builds the record at the read-back and asserts the request still holds its blocks: a
    release before it would also hand them to the step's new requests); the exported acks follow the step; outputs
    are exact. A chunk budget of 0 without spill sends every export down the synchronous path instead, with the same
    outputs."""
    for budget in (None, 0):
        h = Harness(async_handoff=True)
        try:
            if budget is not None:  # spill off: the orders beyond the budget export synchronously
                for p in h.pools[:2]:
                    for sched, _, _ in p.ranks:
                        sched.exporter_async.max_chunks, sched.exporter_async.spill = budget, False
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
                assert tr and all(t["finish_ms"] >= 0 and (t["exports"] >= 1 or t.get("released", 0) >= 1)
                                  for t in tr)
            else:
                assert all(a["exports"] == 0 for a in ax)
                assert sum(p.sched.async_export["sync_exports"] for p in h.pools[:2]) == len(reqs)  # the leaders
            h.drain()
        finally:
            h.close()


def _export_harness(monkeypatch, cap: int, piece_s: float | None = None, per_group: bool = False):
    """The async hand-off harness with 2-block export chunks (kv_shards 1: a 64-token chunk) and `cap` units per step
    (per DP group with per_group: the pools' export_per_group); piece_s: the export2 piece budget (None: AsyncExport's
    default; 0: a round's readback in one piece, the old path)."""
    from .pd_fake_engine import FakePDPrefillEngine

    monkeypatch.setattr(FakePDPrefillEngine, "EXPORT_CHUNK", 2)
    monkeypatch.setattr(Harness, "PREFILL_FIELDS", dict(export_per_group=per_group))
    h = Harness(async_handoff=True)
    for p in h.pools[:2]:
        for sched, eng, _ in p.ranks:
            sched.exporter_async.max_chunks, sched.exporter_async.chunk = cap, 2
            if piece_s is not None:
                sched.exporter_async.piece_s = piece_s
            sched.step = _tagged_step(sched, eng)
    return h


def _tagged_step(sched, eng):
    """sched.step that tags the stub engine with the step's number first (its export_rounds then merge one step's
    launches into one round, as export2's final form launches a chunk per piece)."""
    step = sched.step

    def tagged(records):
        eng.step_tag = sched.step_no + 1
        return step(records)
    return tagged


def _export_pieces(h) -> dict:
    """rid -> [(items read, items left)] of each export2 piece (the exporting core's FakeExportPacker logs them)."""
    out = {}
    for p in h.pools[:2]:
        for _, eng, _ in p.ranks:
            for rid, n, left in getattr(eng, "export_pieces", []):
                out.setdefault(rid, []).append((n, left))
    return out


def _export_rounds(h) -> dict:
    """rid -> the chunks of each of its export rounds (the exporting core's stub logs them)."""
    out = {}
    for p in h.pools[:2]:
        for _, eng, _ in p.ranks:
            for rid, k in getattr(eng, "export_rounds", []):
                out.setdefault(rid, []).append(k)
    return out


@pytest.mark.parametrize("per_group", [False, True])
def test_pd_async_export_spills_rounds_across_steps(monkeypatch, per_group):
    """Plan 57 Job D: an export of more chunks than a step's units (max_chunks: a 64-block chunk one unit, a new
    export's state slot one) launches in rounds at the next steps' boundaries, each read back inside its step (the
    stub asserts at every round, read and finish that the request still holds its blocks). The exports in flight
    continue first; no step launches more than max_chunks units (main's budget, shared by the DP groups), or more than
    max_chunks units of one DP group with the pools' export_per_group; only a final round acks and releases; nothing
    exports synchronously; outputs are exact; the counters (rounds, spilled, max_rounds) match the rounds launched."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

    cap = 5
    h = _export_harness(monkeypatch, cap, per_group=per_group)
    try:
        reqs = [(prompt_of(970 + i, n), m) for i, (n, m) in enumerate([(1000, 4), (300, 5), (77, 3), (2049, 6),
                                                                       (130, 2), (700, 3)])]
        rids = [h.submit(p, m) for p, m in reqs]
        h.run(rids)
        for rid, (p, m) in zip(rids, reqs):
            assert h.fe.tokens[rid] == pd_expected(p, m), rid
        ax = [p.sched.async_export for p in h.pools[:2]]  # the leaders (replicated: every group's exports)
        assert all(a["sync_exports"] == 0 for a in ax) and sum(a["exports"] for a in ax) == len(reqs)
        if per_group:
            assert all(t["units_max_group"] <= cap for a in ax for t in a["trace"])
        else:
            assert all(t["units"] <= cap and "units_max_group" not in t for a in ax for t in a["trace"])
        rounds = _export_rounds(h)
        assert sorted(sum(v) for v in rounds.values()) == sorted(import_chunks(0, len(p), 1, 2) for p, _ in reqs)
        assert all(v[0] <= cap - 1 and max(v) <= cap for v in rounds.values()), rounds
        assert sum(a["rounds"] for a in ax) == sum(map(len, rounds.values()))
        assert sum(a["spilled"] for a in ax) == sum(len(v) > 1 for v in rounds.values()) >= 4
        assert max(a["max_rounds"] for a in ax) == max(map(len, rounds.values())) >= 7  # 2049: 33 chunks
        h.drain()
    finally:
        h.close()


@pytest.mark.parametrize("piece_s", [1e-9, 0.004])
def test_pd_async_export_pieces_spill_across_steps(monkeypatch, piece_s):
    """export2: the rounds of Job D's spill (cap 5, 2-block chunks) read back in time-boxed pieces between the step's
    region launches (1e-9: one tensor per piece). The same rounds as the old path (piece_s 0), outputs exact; every
    round is read inside its step (no round's items left at a step's end: each export's pieces end with 0 left
    before its next round is launched); the counters: pieces per step, the longest piece, the exposed ms (after the
    step's regions) per step, in the trace and the stats."""
    # the 2049-token request's 7 rounds run while the 6k prompts keep the steps going (rounds of a step with no
    # prefill rows are read whole: the alone path)
    reqs = [(prompt_of(1970 + i, n), m) for i, (n, m) in enumerate([(2049, 6), (1000, 4), (300, 5), (130, 2),
                                                                    (6000, 2), (6100, 2), (5900, 2)])]
    got = {}
    for ps in (0.0, piece_s):
        h = _export_harness(monkeypatch, 5, ps)
        try:
            rids = [h.submit(p, m) for p, m in reqs]
            h.run(rids)
            for rid, (p, m) in zip(rids, reqs):
                assert h.fe.tokens[rid] == pd_expected(p, m), rid
            got[ps] = (sorted(map(tuple, _export_rounds(h).values())), _export_pieces(h),
                       [pool.sched.async_export for pool in h.pools[:2]], h.pools[0].sched.stats()["async_export"])
            h.drain()
        finally:
            h.close()
    assert got[0.0][0] == got[piece_s][0]  # the same rounds: pieces change the readback only
    assert got[0.0][1] == {}  # the old path: no pieces
    pieces, ax, st = got[piece_s][1:]
    from .pd_fake_engine import FakeExportPacker

    rounds = _export_rounds(h)
    for rid, ps in pieces.items():
        assert all(n >= 1 for n, _ in ps)
        items = sum(n for n, _ in ps)
        assert items == FakeExportPacker.ITEMS * sum(rounds[rid]) + 1, (rid, items)  # every chunk + the state slot
        if piece_s < 1e-6:  # one tensor per piece, but a step with no prefill rows reads a round whole (alone)
            assert all(n == 1 or left == 0 for n, left in ps), (rid, ps)
        assert sum(left == 0 for _, left in ps) == len(rounds[rid])  # each round read to its end in its step
    r0 = min(pieces)  # the 2049-token request: 33 chunks in 7 rounds over 7 steps, every one inside a prefill step
    assert len(rounds[r0]) == 7
    if piece_s < 1e-6:
        assert all(n == 1 for n, _ in pieces[r0]) and len(pieces[r0]) == FakeExportPacker.ITEMS * 33 + 1
    np_, nr = sum(a["pieces"] for a in ax), sum(a["rounds"] for a in ax)
    assert np_ > nr if piece_s < 1e-6 else np_ > 0
    tr = [t for a in ax for t in a["trace"]]
    assert all({"pieces", "max_piece_ms", "exposed_ms"} <= set(t) for t in tr) and sum(t["pieces"] for t in tr) > 0
    assert {"piece_ms", "pieces", "max_piece_ms", "exposed_s"} <= set(st) and st["piece_ms"] == round(1e3 * piece_s, 3)
    assert {"exposed_ms", "pieces"} <= set(st["latency_ms"])


def test_pd_async_export_cap_boundary(monkeypatch):
    """The unit budget at its edge (max_chunks 4, 2-block chunks, one request at a time): an export of 3 chunks (+ its
    state slot = 4 units) is one round; 4 chunks spill the last to the next step ([3, 1]); 5: [3, 2]."""
    h = _export_harness(monkeypatch, 4)
    try:
        for i, (n, want) in enumerate([(150, [3]), (192, [3]), (193, [3, 1]), (256, [3, 1]), (257, [3, 2])]):
            before = _export_rounds(h)
            p = prompt_of(980 + i, n)
            rid = h.submit(p, 2)
            h.run([rid])
            assert h.fe.tokens[rid] == pd_expected(p, 2)
            new = [v for r, v in _export_rounds(h).items() if r not in before]
            assert new == [want], (n, new)
        ax = [p.sched.async_export for p in h.pools[:2]]
        assert sum(a["spilled"] for a in ax) == 3 and sum(a["sync_exports"] for a in ax) == 0
        h.drain()
    finally:
        h.close()


@pytest.mark.parametrize("piece_s", [0.0, 1e-9])
def test_pd_async_export_cancel_between_rounds(monkeypatch, piece_s):
    """A cancel that arrives while a request's export is between rounds drops it: its blocks and slot return (drain),
    no record is acked, and the next request exports and decodes exactly. export2 (piece_s 1e-9: a tensor per
    piece): the dropped export's packer reads nothing after the cancel (its last piece was before it)."""
    h = _export_harness(monkeypatch, 3, piece_s)
    try:
        r1 = h.submit(prompt_of(990, 2049), 5)
        for _ in range(2000):
            if any(sched.exporting for p in h.pools[:2] for sched, _, _ in p.ranks):
                break
            h.step()
        else:
            raise AssertionError("the export never spilled")
        before = len(_export_pieces(h).get(r1, []))
        assert (before > 0) == (piece_s > 0)
        h.cancel(r1)
        h.run([r1])
        assert r1 in h.fe.cancelled and r1 not in h.fe.reasons
        pieces = _export_pieces(h).get(r1, [])
        assert len(pieces) <= before + 3 * 2 * 3, pieces  # at most the round of the step the cancel crossed
        assert not pieces or pieces[-1][1] == 0 or len(pieces) == before  # no half-read round left behind
        p2 = prompt_of(991, 300)
        r2 = h.submit(p2, 3)
        h.run([r2])
        assert h.fe.tokens[r2] == pd_expected(p2, 3)
        h.drain()
    finally:
        h.close()


def test_gc_meter_summary_never_walks_the_frozen_heap(monkeypatch):
    """Plan 66: GcMeter.summary() runs in the leaders' 0.5 s stats emit; gc.get_freeze_count() there walked ~1.07 M
    frozen objects on CPython 3.14 (~142 ms per prefill step boundary, ~30 ms per decode step). It reports the count
    stored once after warm_rank's gc.freeze(), never calls get_freeze_count, and takes < 1 ms with 1 M objects
    frozen."""
    import gc
    import time

    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import GcMeter

    keep = [[] for _ in range(1_000_000)]  # gc-tracked objects
    old = GcMeter.frozen
    gc.freeze()
    try:
        n = gc.get_freeze_count()
        assert n >= 1_000_000
        GcMeter.note_frozen(n)

        def walk():
            raise AssertionError("summary() called gc.get_freeze_count()")

        monkeypatch.setattr(gc, "get_freeze_count", walk)
        m = GcMeter.get()
        m.summary()
        t = []
        for _ in range(20):
            t0 = time.perf_counter()
            out = m.summary()
            t.append(time.perf_counter() - t0)
        assert out["frozen"] == n and min(t) < 1e-3, (out["frozen"], n, min(t))
    finally:
        monkeypatch.undo()
        gc.unfreeze()
        GcMeter.frozen = old
    del keep


def test_sync_gc_collects_fully_when_the_step_count_crosses_its_interval(monkeypatch):
    """FLASHNEXT_PD_GC_SYNC (pd_rank.SyncGc): automatic collection off; a young collection after every serve-loop
    iteration and a full one when the executed-step count (replicated: the same on every rank) crosses a multiple of
    the interval: idle iterations (the count unchanged) never collect fully."""
    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import GC_BIN_NAMES, GcMeter
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import GC_SYNC_EVERY, SyncGc, gc_sync_every

    env = "FLASHNEXT_PD_GC_SYNC"
    assert gc_sync_every("prefill", {}) == 0 and gc_sync_every("decode", {env: "0"}) == 0
    assert (gc_sync_every("prefill", {env: "1"}), gc_sync_every("decode", {env: "1"})) == (
        GC_SYNC_EVERY["prefill"], GC_SYNC_EVERY["decode"]) == (128, 1024)
    assert [gc_sync_every(r, {env: "3,7"}) for r in ("prefill", "decode")] == [3, 7]
    assert gc_sync_every("decode", {env: "5"}) == 5
    with pytest.raises(ValueError):
        gc_sync_every("prefill", {env: "0,4"})
    meter = GcMeter()  # a second meter (the process's own is GcMeter.get()): sees the real collections below
    was = gc.isenabled()
    try:
        gc.collect(0)
        gc.collect()
        sm = meter.summary()
        assert sm["n"] >= 2 and sm["full_n"] >= 1 and sum(sm["hist"].values()) == sm["n"]
        assert list(sm["hist"]) == list(GC_BIN_NAMES) and sm["full_max_ms"] >= 0
        calls = []
        monkeypatch.setattr(gc, "collect", lambda generation=2: calls.append(generation) or 0)
        s = SyncGc(4)
        assert not gc.isenabled()
        steps = [0, 0, 1, 2, 3, 3, 4, 4, 5, 9, 12, 12]
        full = [s.after_step(n) for n in steps]
        assert full == [False] * 6 + [True, False, False, True, True, False]
        assert calls == [2 if f else 0 for f in full]
    finally:
        gc.callbacks.remove(meter._cb)
        if was:
            gc.enable()


def test_gc_stats_report_the_meter_and_the_interval():
    """The leaders' stats "gc" (pd_rank.gc_stats, built at every stats emit): the process's GC pauses since start
    (GcMeter.summary, `frozen` is warm_rank's count) and the synchronized interval; stored counts only, so building
    them walks nothing (plan 116: no gc.get_freeze_count per emit)."""
    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import GcMeter
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import gc_stats

    meter = GcMeter()
    was = gc.isenabled()
    gc.disable()  # no automatic collection between the two summaries
    try:
        for every in (0, 2):
            assert gc_stats(meter, every) == dict(meter.summary(), sync_every=every)
    finally:
        gc.callbacks.remove(meter._cb)
        if was:
            gc.enable()


def test_stats_period_is_read_per_pool():
    """Plan 116 (item 4): FLASHNEXT_PD_STATS_PERIOD_S ("" / one value / "P,D"; an empty side keeps the default,
    replica.STATS_PERIOD_S = 0.5 s for both pools; each in (0, 10] s), and the job driver's /state freshness wait that
    follows it (pd16_job.state_fresh_s: a leader's period + the router's 0.5 s push + 0.5 s; today's 1.5 s at the
    default, never less)."""
    from merlin.serving.qwen3_8_flash_next.service import pd16_job as J
    from merlin.serving.qwen3_8_flash_next.service.protocol import STATS_PERIOD_ENV, stats_period_s
    from merlin.serving.qwen3_8_flash_next.service.replica import STATS_PERIOD_S

    def both(v):
        env = {} if v is None else {STATS_PERIOD_ENV: v}
        return [stats_period_s(r, STATS_PERIOD_S, env) for r in ("prefill", "decode")]

    assert STATS_PERIOD_S == 0.5 and both(None) == both("") == both(" ") == [0.5, 0.5]
    assert both("1") == [1.0, 1.0] and both("0.5,2") == [0.5, 2.0] and both(",2") == [0.5, 2.0]
    assert both("1.5,") == [1.5, 0.5] and both(" 0.25 , 10 ") == [0.25, 10.0]
    for bad in ("0", "-1,2", "0.5,0", "11", "0.5,10.5", "x", "0.5;2", "nan", "inf"):
        with pytest.raises(ValueError):
            both(bad)

    def fresh(v):
        return J.state_fresh_s({} if v is None else {STATS_PERIOD_ENV: v})

    assert fresh(None) == fresh("0.5") == fresh("") == J.STATE_FRESH_S == 1.5
    assert fresh("0.5,2") == 3.0 and fresh("3,0.5") == 4.0 and fresh("0.1") == 1.5


def test_rank_env_exports_the_profile_switches_while_the_ranks_spawn(monkeypatch):
    """supervisor.rank_env (the supervisor's spawn): inside, os.environ holds the profile's rank switches
    (AgentXPD16Profile.rank_env) that the service's own environment leaves unset, so the spawned ranks read them as
    variables; a variable already set wins. Afterwards os.environ is as before. It yields what the ranks get (for
    provenance). A profile without rank switches exports nothing."""
    import dataclasses

    from merlin.serving.qwen3_8_flash_next.service import supervisor as SV
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, RANK_ENV

    for _, k in RANK_ENV:
        monkeypatch.delenv(k, raising=False)
    p = dataclasses.replace(PROFILES["AGENTX_PD16"], announce="soft", gc_sync=(2, 3), async_handoff=True)
    monkeypatch.setenv("FLASHNEXT_PD_GC_SYNC", "4,5")
    logs = []
    with SV.rank_env(p, log=logs.append) as got:
        assert got == dict(FLASHNEXT_PD_ANNOUNCE="soft", FLASHNEXT_PD_ASYNC_HANDOFF="1", FLASHNEXT_PD_GC_SYNC="4,5")
        assert [os.environ.get(k) for k in got] == ["soft", "1", "4,5"]
    assert "FLASHNEXT_PD_ANNOUNCE" not in os.environ and "FLASHNEXT_PD_ASYNC_HANDOFF" not in os.environ
    assert os.environ["FLASHNEXT_PD_GC_SYNC"] == "4,5" and len(logs) == 1 and "overrides" in logs[0], logs
    for prof in (PROFILES["AGENTX_PD16"], PROFILES["AGENTX_2CHIP"]):
        before = dict(os.environ)
        with SV.rank_env(prof, log=logs.append) as got:
            assert got == {} and dict(os.environ) == before
    assert len(logs) == 1


def test_a_set_variable_wins_even_empty_at_the_router_as_at_the_ranks(monkeypatch):
    """rank_env leaves a variable the service was started with to the ranks even when it is empty
    (os.environ.setdefault), so the supervisor's readers take a set variable over the profile's field even when it is
    empty too: with FLASHNEXT_PD_ANNOUNCE="" the router (PDRouter.announce) and the decode leader (announce_mode()
    in the ranks' environment, as pd_decode_sched reads it) both announce at arrival, not at the served profile's
    "soft"; unset, both take the profile's. The supervisor's own switches read an empty variable as main does:
    FLASHNEXT_SUPERVISOR_GC="" is off, FLASHNEXT_NUMA_DECODE_CPU_FRAC="" the default share."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.service import numa_place, protocol
    from merlin.serving.qwen3_8_flash_next.service import supervisor as SV
    from merlin.serving.qwen3_8_flash_next.service.pd_runtime import PDRouter
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES, RANK_ENV, profile_env

    for _, k in RANK_ENV:
        monkeypatch.delenv(k, raising=False)
    p = PROFILES["AGENTX_PD16_200M_B24_K3_T4096"]
    groups = [SimpleNamespace(index=0, name="prefill0", role="prefill", chips=[0]),
              SimpleNamespace(index=1, name="decode", role="decode", chips=[1])]
    for value, want in ((None, "soft"), ("", "arrival"), ("prefilled", "prefilled")):
        if value is None:
            monkeypatch.delenv(protocol.ANNOUNCE_ENV, raising=False)
        else:
            monkeypatch.setenv(protocol.ANNOUNCE_ENV, value)
        with SV.rank_env(p) as ranks_env:
            ranks = protocol.announce_mode()  # the decode leader's view of its environment
        assert ranks_env[protocol.ANNOUNCE_ENV] == (p.announce if value is None else value)
        router = PDRouter(p, groups, [], [], log=lambda *a: None).announce
        assert router == ranks == protocol.announce_mode(profile_env(p)) == want, (value, router, ranks)
    for value, threshold2, frac in ((None, 30, 0.4), ("", None, numa_place.DEFAULT_DECODE_CPU_FRAC)):
        for k in (SV.SUPERVISOR_GC_ENV, numa_place.DECODE_CPU_FRAC_ENV):
            if value is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, value)
        assert SV.supervisor_gc(default=p.supervisor_gc) == threshold2, value
        assert numa_place.decode_cpu_frac(p) == frac, value


def test_supervisor_gc_freezes_only_start_up_state(monkeypatch):
    """Plan 116 (item 6): the deployment's supervisor_gc (None: CPython's collector as is), overridden by
    FLASHNEXT_SUPERVISOR_GC when set ("" / "0" / "off": off; "freeze" / "freeze:<n>"). freeze_for_serving (the supervisor, once at ready) collects start-up's garbage, freezes what
    start-up built (gone from gc.get_objects(): full collections no longer scan it), counts it once and sets the
    generation-2 threshold; objects made after it (a request's) stay collectable, and a cycle among them is still
    collected. With a stream or a request already in flight it freezes nothing."""
    from merlin.serving.qwen3_8_flash_next.service import supervisor as SV

    env = SV.SUPERVISOR_GC_ENV
    assert all(SV.supervisor_gc({env: v} if v is not None else {}) is None for v in (None, "", "0", "off", " off "))
    assert SV.supervisor_gc({env: "freeze"}) == SV.SUPERVISOR_GC_THRESHOLD2 == 100
    assert SV.supervisor_gc({env: "freeze:40"}) == 40 and SV.supervisor_gc({env: " freeze:7 "}) == 7
    for bad in ("1", "on", "thaw", "freeze:", "freeze:0", "freeze:x", "freeze:-3", "freeze:1.5"):
        with pytest.raises(ValueError):
            SV.supervisor_gc({env: bad})
    assert SV.supervisor_gc({}, default=30) == 30  # the profile's
    assert SV.supervisor_gc({env: ""}, default=30) is None and SV.supervisor_gc({env: " "}, default=30) is None  # set
    assert SV.supervisor_gc({env: "off"}, default=30) is None and SV.supervisor_gc({env: "freeze:7"}, default=30) == 7
    was, old, n0 = gc.isenabled(), gc.get_threshold(), gc.get_freeze_count()  # (this interpreter starts with some)
    start = [[i] for i in range(1000)]  # state start-up built
    loop = []
    loop.append(loop)
    del loop  # start-up's garbage: collected at the freeze, never frozen
    try:
        assert SV.freeze_for_serving(100, streams=1, requests=0)["skipped"] and gc.get_threshold() == old
        assert SV.freeze_for_serving(100, streams=0, requests=2)["skipped"] and gc.get_freeze_count() == n0
        info = SV.freeze_for_serving(100, streams=0, requests=0)
        req = [[0]]  # a request's objects, made after the freeze
        ids = {id(o) for o in gc.get_objects()}  # generations 0-2: not the permanent one
        assert id(start) not in ids and id(start[0]) not in ids and id(req) in ids and id(req[0]) in ids
        assert info["frozen"] >= n0 + 1000 and info["collected"] >= 1 and info["streams"] == info["requests"] == 0, info
        assert info["threshold_was"] == list(old) and info["threshold"] == [old[0], old[1], 100], info
        assert gc.get_threshold() == (old[0], old[1], 100) and gc.isenabled() == was
        cyc = [req]
        cyc.append(cyc)
        del cyc
        assert gc.collect() >= 1  # a request's garbage cycle: still collected
    finally:
        gc.unfreeze()
        gc.set_threshold(*old)
    del start


def test_pd_async_exports_finish_in_pieces_or_after_a_single_call(harness):
    """The async export's in-step host work comes in pieces (one export per between() call, True while exports
    remain: Engine.HostPieces between the step's region launches). An engine that calls between() only once still
    exports every record: the scheduler finishes the rest after prefill_windows, before the release. Exact outputs."""
    h = harness(async_handoff=True)
    calls = []
    for sched, eng, _ in h.pools[0].ranks + h.pools[1].ranks:
        if sched.exporter_async is not None:  # export2: one tensor per piece, so the rest runs after the regions
            sched.exporter_async.piece_s = 1e-9
        orig = eng.prefill_windows

        def once(*a, between=None, _orig=orig, **k):
            if between is not None:
                calls.append(1)
                return _orig(*a, between=lambda: (between(), None)[1], **k)  # one piece, then "done"
            return _orig(*a, **k)
        eng.prefill_windows = once
    reqs = [(prompt_of(1500 + i, 300 + 37 * i), 6) for i in range(8)]
    rids = [h.submit(p, m) for p, m in reqs]
    h.run(rids)
    for rid, (p, m) in zip(rids, reqs):
        assert h.fe.tokens[rid] == pd_expected(p, m), rid
    ax = [sched.async_export for sched, _, _ in h.pools[0].ranks + h.pools[1].ranks if sched.async_export]
    assert calls and sum(a["exports"] for a in ax) > 0
    assert all(a["exposed_s"] > 0 for a in ax if a["rounds"])  # the rest ran after the regions: exposed
    assert all(t["exposed_ms"] > 0 for a in ax for t in a["trace"])
    h.drain()


def _host_sessions(h, seed=23):
    """6 sessions x 3 turns (2.4-3.5k tokens, growing to <= 4.8k) over prefill groups of 6k tokens: device evictions spill
    to the host tier and later turns restore from it. Returns {(session, turn): tokens}."""
    rng = random.Random(seed)
    prompts = {i: prompt_of(2300 + i, rng.choice([2400, 3000, 3500])) for i in range(6)}
    turn = dict.fromkeys(prompts, 0)
    live = {h.submit(p, 6, affinity=f"s{i}"): i for i, p in prompts.items()}
    out = {}
    for _ in range(20000):
        if not live:
            break
        h.step()
        for rid in [r for r in live if r in h.fe.reasons]:
            i = live.pop(rid)
            assert h.fe.tokens[rid] == pd_expected(prompts[i], 6), (i, turn[i])
            out[(i, turn[i])] = list(h.fe.tokens[rid])
            turn[i] += 1
            if turn[i] < 3:
                # short follow-ups too: a restored request whose prompt ends within its first step reads its whole
                # context in that step (the fake checks every position at a request's last chunk)
                # per (session, turn), not from the shared rng: a run whose turns finish in another order (plan 87's
                # multi-step restores) builds the same prompts
                extra = random.Random(seed * 1000 + 10 * i + turn[i]).choice([60, 150, 300, 600])
                prompts[i] = prompts[i] + h.fe.tokens[rid] + prompt_of(2400 + 10 * i + turn[i], extra)
                live[h.submit(prompts[i], 6, affinity=f"s{i}")] = i
    assert not live and len(out) == 18
    return out


def test_pd_post_launch_loop_ends_with_threaded_restores_pending(monkeypatch):
    """j314: after its region launches Engine.prefill_windows calls between() while it returns True; with a threaded
    stager's restore still on the worker, between() returned True (rs_more), so the launch thread polled tick + piece
    until the worker was done (the GIL taken from the worker: ~200 ms per slice, steps held open for seconds). Now
    between() sees no launch since its previous call (Engine.launches) and stops for the restores: the post-launch
    loop ends at once (POST_MAX fails one that spins), _restores_issued drains them blocking (late slices), and every
    turn's tokens equal the synchronous run's. The fake: 4 region launches per step, 30 ms of worker per fill; the
    synchronous hand-off (its restores outlast a step's launches: the asynchronous one's finish before)."""
    from .fake_engine import FakeEngine
    from .pd_fake_engine import FakePDPrefillEngine

    monkeypatch.setattr(FakeEngine, "restore_stage_s", 0.03)
    monkeypatch.setattr(FakePDPrefillEngine, "REGIONS", 4)
    monkeypatch.setattr(FakePDPrefillEngine, "POST_MAX", 200)  # the export pieces' own post-launch calls fit
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", mode)
        h = Harness(async_handoff=False, prefill_blocks=193, prefill_host_units=4000)
        try:
            runs[mode] = _host_sessions(h)
            scheds = [sched for p in h.pools[:2] for sched, _, _ in p.ranks]
            if mode == "1":
                st = [s.stager for s in scheds if s.stager is not None]
                assert sum(x.stats["restores"] for x in st) > 0
                engs = [s.eng for s in scheds]
                assert sum(getattr(e, "post_pending", 0) for e in engs) > 0, "no restore outlasted a step's launches"
                assert sum(x.stats["slices_late"] for x in st) > 0
                assert all(not tr.host.restoring for s in scheds for tr in s.tries)
            h.drain()
        finally:
            h.close()
    assert runs["0"] == runs["1"]


@pytest.mark.parametrize("stage_s,step_slices", [(0.0, 24), (0.004, 24), (0.004, 1)])
def test_pd_async_host_restores_match_the_synchronous_ones(harness, monkeypatch, stage_s, step_slices):
    """Plan 62, FLASHNEXT_PD_ASYNC_RESTORE=1: the prefill pools queue each host restore's fill (the fake engine's
    stager defers its block copies; a window reading the blocks before them reads no bits) and issue it in the
    step's between pieces; the restored request computes from the next step. Every turn's tokens equal the synchronous
    run's and the model's, the same requests restore from the host, and the held entries are released each step.
    Plan 87: a host-plane worker stages the fills (stage_s each: some finish after the step's launches, so the drain
    waits for them), pieces apply the finished ones; the same outputs. Multi-step restores (step_slices 1: every
    restore of 2+ slices is ready 2-3 steps on): the fills not due go on in the next steps' pieces (carried), the
    requests wait for their ready step on every rank, the same outputs, and every held entry is released once its
    restore is issued (stage 2, the worker's spills, needs the engine's HostKV: the fake has none)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H

    from .fake_engine import FakeEngine

    monkeypatch.setattr(H, "RESTORE_MAX_STEPS", 3)  # multi-step on (off by default after j312)
    monkeypatch.setattr(H, "RESTORE_STEP_SLICES", step_slices)
    monkeypatch.setattr(FakeEngine, "restore_stage_s", stage_s)
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", mode)
        h = harness(prefill_blocks=193, prefill_host_units=4000)
        runs[mode] = _host_sessions(h)
        scheds = [sched for p in h.pools[:2] for sched, _, _ in p.ranks]
        restores = sum(tr.host.counters["host_restores"] for s in scheds for tr in s.tries)
        assert restores > 0, "the workload never restored from the host tier"
        if mode == "1":
            assert all(s.stager is not None and s.stager.stats["slices"] == s.stager.stats["restores"] > 0
                       or s.stager.stats["restores"] == 0 for s in scheds)
            assert sum(s.stager.stats["restores"] for s in scheds) > 0
            assert all(not tr.host.restoring for s in scheds for tr in s.tries) and not any(s.restoring for s in scheds)
            tr = [r for s in scheds for r in s.step_trace]
            assert all(r["restore_slices"] is not None and r["restore_issue_ms"] >= 0 for r in tr)
            assert all(r["plane_busy_ms"] is not None for r in tr)
            assert all(r["restore_slices"] >= 0 for r in tr)  # (the kept trace may hold no restore step)
            multi = sum(s.restore_counters["multi_step"] for s in scheds)
            assert (multi > 0) == (step_slices == 1), multi
            if step_slices == 1:
                assert sum(s.stager.carried for s in scheds) > 0, "no fill went on past its admission step"
            assert all(s.restore_counters["max_steps"] <= H.RESTORE_MAX_STEPS for s in scheds)
            assert all(s.stats()["async_restore"]["max_steps_limit"] == H.RESTORE_MAX_STEPS for s in scheds)
        else:
            assert all(s.stager is None for s in scheds)
        h.drain()
    assert runs["0"] == runs["1"]


@pytest.mark.parametrize("own", ["0", "1"])
def test_pd_own_restore_marks_with_group_local_stagers(harness, monkeypatch, own):
    """Plan 111 (PDPrefillScheduler.own_marks): group-local stagers (FakeEngine.stager_local: a rank's stager queues
    only its own group's fills, with the per-group tally, as an engine's split-layout RestoreStager; the other groups'
    fills are done at admission) and multi-step restores whose fills outlast the step's launches (30 ms each on the
    worker: the step-end drain waits for them). Under today's drain rule and the own-marks rule every turn's tokens
    equal the synchronous run's (a window that read a fill's blocks before the fill was issued would read no bits),
    every held entry is released, the tally always accounts for the stager's fills (own_marks_off 0), the own-marks
    rule never drains a fill before its batch is due (forced_slices 0), and with the diagnostics on the rank rows carry
    RESTORE_RANK_FIELDS. (This workload's restores never overlap across groups, so both rules drain alike here; the
    rule's own effect is driven through the scheduler's code in test_restore_own_marks.)"""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import host_kv as H
    from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS

    from .fake_engine import FakeEngine

    monkeypatch.setattr(H, "RESTORE_MAX_STEPS", 3)
    monkeypatch.setattr(H, "RESTORE_STEP_SLICES", 1)
    monkeypatch.setattr(FakeEngine, "restore_stage_s", 0.03)
    monkeypatch.setattr(FakeEngine, "stager_local", True)
    monkeypatch.setattr(PS, "RANK_GATHER_EVERY", 2)
    monkeypatch.setenv("FLASHNEXT_PD_KV_DIAG", "1")
    monkeypatch.setattr(PS.PDPrefillScheduler, "own_marks", own == "1")
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("FLASHNEXT_PD_ASYNC_RESTORE", mode)
        h = harness(prefill_blocks=193, prefill_host_units=4000)
        rows = []

        def gather(r):
            rows.extend(r)
            return [r]

        for p in h.pools[:2]:
            for sched, _, _ in p.ranks:
                sched.gather = gather
        runs[mode] = _host_sessions(h)
        scheds = [sched for p in h.pools[:2] for sched, _, _ in p.ranks]
        assert sum(tr.host.counters["host_restores"] for s in scheds for tr in s.tries) > 0
        if mode == "1":
            assert all(s.stager.added_by is not None and s.restore_own == (own == "1") for s in scheds)
            assert all(not tr.host.restoring for s in scheds for tr in s.tries) and not any(s.restoring for s in scheds)
            assert all(s.restore_counters["own_marks_off"] == 0 for s in scheds)
            assert sum(s.restore_counters["multi_step"] for s in scheds) > 0
            assert sum(s.stager.stats["slices_late"] for s in scheds) > 0, "no fill outlasted a step's launches"
            if own == "1":
                assert all(s.restore_counters["forced_slices"] == 0 for s in scheds)
            assert rows and all(len(r) == len(PS.RANK_FIELDS) + len(PS.RESTORE_RANK_FIELDS) for r in rows)
            sp = [e for s in scheds for e in s.rank_spread]
            assert sp and all("restore_issue_max" in e and "restore_forced_max" in e for e in sp)
        h.drain()
    assert runs["0"] == runs["1"]


def test_profile_region_map_covers_the_split_back_keys():
    """The prefill profile's region-name map and the step / region traces' fwd_key at plan 60's split back: the 262k
    bucket's target forward runs ("prefill", 1, "h2") with per-window qsa_back_h0 / h1 regions, and its MTP window
    step ("mtp_prefill", 1, "h2"), so the map lists those keys' regions next to ("prefill", 1)'s and ("mtp_prefill",
    1)'s; only keys whose regions the engine compiled (Engine.regions compiles on a miss); an engine without
    prefill_key / mtp_prefill_key (fakes, older engines) keeps ("prefill", 1) / ("mtp_prefill", 1). Plan 81's front-only
    MTP step ("mtp_prefill", 1, "front") with Engine.mtp_front_only, once built."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS

    assert [PS.region_key_label(k) for k in (("prefill", 1), ("prefill", 1, "h2"), ("mtp_prefill", 1),
                                             ("mtp_prefill", 1, "h2"), ("prefill", 2),
                                             ("mtp_prefill", 1, "front"))] == [
        "prefill", "prefill.h2", "mtp_prefill", "mtp_prefill.h2", "prefill.L2", "mtp_prefill.front"]
    gran = {"prefill": "layer", "mtp_prefill": "block"}
    ecfg = SimpleNamespace(context_buckets=(16384, 65536, 131072, 262144), granularity_for=gran.__getitem__)
    eng = SimpleNamespace(ecfg=ecfg, prefill_key=lambda C: ("prefill", 1, "h2") if C == 262144 else ("prefill", 1),
                          mtp_prefill_key=lambda C: ("mtp_prefill", 1, "h2") if C == 262144 else ("mtp_prefill", 1),
                          _region_cache={("layer", ("prefill", 1)): [], ("layer", ("prefill", 1, "h2")): [],
                                         ("block", ("mtp_prefill", 1)): [], ("block", ("mtp_prefill", 1, "h2")): [],
                                         ("layer", ("prefill", 1), ("x",)): []})
    assert PS.profiled_region_keys(eng, mtp=True) == [("prefill", 1), ("prefill", 1, "h2"), ("mtp_prefill", 1),
                                                      ("mtp_prefill", 1, "h2")]
    assert PS.profiled_region_keys(eng, mtp=False) == [("prefill", 1), ("prefill", 1, "h2")]
    eng.mtp_front_only = True  # plan 81: + the front-only MTP step's key, once built
    assert ("mtp_prefill", 1, "front") not in PS.profiled_region_keys(eng, mtp=True)
    eng._region_cache[("block", ("mtp_prefill", 1, "front"))] = []
    assert ("mtp_prefill", 1, "front") in PS.profiled_region_keys(eng, mtp=True)
    assert ("mtp_prefill", 1, "front") not in PS.profiled_region_keys(eng, mtp=False)
    del eng.mtp_front_only
    eng._region_cache = {("layer", ("prefill", 1)): [], ("op", ("prefill", 1, "h2")): []}  # h2 not built at layer
    assert PS.profiled_region_keys(eng, mtp=True) == [("prefill", 1)]
    assert [PS._fwd_key(eng, C) for C in (65536, 262144, None)] == ["prefill", "prefill.h2", None]
    old = SimpleNamespace(ecfg=ecfg)
    assert PS.profiled_region_keys(old, mtp=True) == [("prefill", 1), ("mtp_prefill", 1)]
    assert PS._fwd_key(old, 262144) == "prefill"


def _prefill_engines(h):
    return [eng for p in h.pools[:2] for _, eng, _ in p.ranks]


def _export_reads(h) -> list:
    """(rid, launch tick, upto, launch position, read position) of every item the exporting cores read (positions:
    (prefill_windows call, between call in it; -1 outside it))."""
    return [r for eng in _prefill_engines(h) for r in getattr(eng, "export_reads", [])]


@pytest.mark.parametrize("lag", [0, 2])
def test_pd_export2_final_form_launches_in_pieces_and_reads_behind_waited_regions(monkeypatch, lag):
    """Plan 57 Job E (export2's final form): the boundary only plans (no export launch inside begin_exports: the stub
    asserts it); each piece launches at most one chunk (a begin or a KV chunk); an item launched inside a step is read
    only lag + 1 between calls later at the earliest (Engine.run_regions waits on the region lag back, so the read
    never waits behind the step's queued regions); outputs exact; the rounds are Job D's (the same plan); the trace
    counts the launches and their longest."""
    from .pd_fake_engine import FakePDPrefillEngine

    in_plan = [False]
    real_plan = PDPrefillScheduler._xplan

    def plan(self):
        in_plan[0] = True
        try:
            return real_plan(self)
        finally:
            in_plan[0] = False
    real_more = FakePDPrefillEngine.export_request_more
    launches = []

    def more(self, b, k):
        assert not in_plan[0], "an export launch at the step boundary"
        if k:
            launches.append((id(self), getattr(self, "pw_n", 0), getattr(self, "bcalls", -1) if
                             getattr(self, "in_pw", False) else -1, k))
        return real_more(self, b, k)
    monkeypatch.setattr(PDPrefillScheduler, "_xplan", plan)
    monkeypatch.setattr(FakePDPrefillEngine, "export_request_more", more)
    monkeypatch.setattr(FakePDPrefillEngine, "prefill_wait_lag", lag, raising=False)
    reqs = [(prompt_of(2970 + i, n), m) for i, (n, m) in enumerate([(2049, 6), (1000, 4), (300, 5), (6000, 2),
                                                                    (6100, 2)])]
    h = _export_harness(monkeypatch, 5, 1e-9)
    try:
        rids = [h.submit(p, m) for p, m in reqs]
        h.run(rids)
        for rid, (p, m) in zip(rids, reqs):
            assert h.fe.tokens[rid] == pd_expected(p, m), rid
        assert launches and all(k == 1 for *_, k in launches)  # a chunk per launch
        per_call = collections.Counter((e, pw, bc) for e, pw, bc, _ in launches if bc >= 0)
        assert max(per_call.values()) == 1  # at most one launch per piece
        reads = _export_reads(h)
        same = [r for r in reads if r[3][0] == r[4][0] and r[3][1] >= 0 and r[4][1] >= 0]
        assert same and all(r[4][1] - r[3][1] >= lag + 1 for r in same), [r for r in same if r[4][1] - r[3][1] <= lag]
        assert all(r[1] <= r[2] for r in reads)
        rounds = _export_rounds(h)
        from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import import_chunks

        assert sorted(sum(v) for v in rounds.values()) == sorted(import_chunks(0, len(p), 1, 2) for p, _ in reqs)
        assert all(max(v) <= 5 for v in rounds.values())
        ax = [p.sched.async_export for p in h.pools[:2]]
        tr = [t for a in ax for t in a["trace"]]
        assert sum(t["launches"] for t in tr) > 0 and all(t["max_launch_ms"] >= 0 for t in tr)
        assert all(a["sync_exports"] == 0 for a in ax) and sum(a["exports"] for a in ax) == len(reqs)
        h.drain()
    finally:
        h.close()


def test_pd_export2_final_form_carries_reads_across_steps_and_defers_the_release(monkeypatch):
    """A step with fewer between calls than the export's pieces (the stub's BETWEEN_MAX 3, one tensor per piece):
    the step's planned launches and the reads carried from earlier steps are done after its regions (due in that
    step), its own unread items carry into the next step, whose retire releases the export (one step later: the
    trace's `deferred`, the stats' `deferred`); every read happens while the request still holds its blocks (the stub
    asserts it), outputs are exact, and no item stays unread past the step after its launch."""
    from .pd_fake_engine import FakePDPrefillEngine

    monkeypatch.setattr(FakePDPrefillEngine, "BETWEEN_MAX", 3)
    reqs = [(prompt_of(3970 + i, n), m) for i, (n, m) in enumerate([(1000, 4), (2049, 3), (300, 5), (6000, 2),
                                                                    (6100, 2), (5900, 2)])]
    h = _export_harness(monkeypatch, 5, 1e-9)
    try:
        rids = [h.submit(p, m) for p, m in reqs]
        h.run(rids)
        for rid, (p, m) in zip(rids, reqs):
            assert h.fe.tokens[rid] == pd_expected(p, m), rid
        reads = _export_reads(h)
        assert any(r[4][0] > r[3][0] for r in reads)  # some items carried into a later step
        lead = [p.sched for p in h.pools[:2]]
        st = [s.stats()["async_export"] for s in lead]
        assert sum(x["deferred"] for x in st) > 0 and sum(x["exports"] for x in st) == len(reqs)
        tr = [t for s in lead for t in s.async_export["trace"]]
        assert any(t["deferred"] for t in tr) and any(t["carried_items"] for t in tr)
        assert all(not s.exporting for s in lead)
        h.drain()
    finally:
        h.close()


def test_pd_export2_final_form_releases_only_what_every_rank_agrees_on(monkeypatch):
    """The release's flag agreement (agree: the pool's all_reduce MIN, replacing the barrier): a final export one rank
    reports not done is not released at that step's retire but at the next one, with the same outputs; the agreement
    sees the same candidates on every rank of the pool."""
    h = _export_harness(monkeypatch, 5, 1e-9)
    seen = collections.defaultdict(list)
    first = {}  # (pool, rid) -> the step it was first a candidate (the same on every rank)
    for p in h.pools[:2]:
        for sched, _, _ in p.ranks:
            def agree(flags, sched=sched, pool=id(p)):
                cand = [e.s.rid for e in sched.exporting if e.final]
                seen[(pool, sched.step_no)].append(cand)
                out = list(flags)
                for i, rid in enumerate(cand):
                    at = first.setdefault((pool, rid), sched.step_no)
                    if rid % 2 == 0 and at == sched.step_no:  # every even rid is held back once, on every rank
                        out[i] = 0
                return out

            sched.agree = agree
    reqs = [(prompt_of(4970 + i, n), m) for i, (n, m) in enumerate([(300, 4), (500, 3), (77, 5), (1000, 2)])]
    try:
        rids = [h.submit(p, m) for p, m in reqs]
        h.run(rids)
        for rid, (p, m) in zip(rids, reqs):
            assert h.fe.tokens[rid] == pd_expected(p, m), rid
        assert all(len({tuple(c) for c in v}) == 1 for v in seen.values())  # the same candidates on every rank
        st = [p.sched.stats()["async_export"] for p in h.pools[:2]]
        assert sum(x["deferred"] for x in st) == sum(r % 2 == 0 for r in rids)
        h.drain()
    finally:
        h.close()


def test_pd_ple_prefetch_predicts_the_next_window_step(harness):
    """PDPrefillScheduler.predict_windows, the PLE prefetch's input (plan 57 Job E): before each step it sets
    eng.ple_next to its guess of the next step's windows of the rank's group (window index, tokens, n-gram context).
    With nothing admitted, finished or restored in between the guess is exactly that step's windows, contexts as
    Engine.prefill_windows derives them (the request's ngram_ctx, then its earlier chunks); a wrong guess only misses.
    Outputs exact."""
    from types import SimpleNamespace

    h = harness()
    log = collections.defaultdict(list)  # engine -> [(guess set before the step, the step's actual windows)]
    for p in h.pools[:2]:
        for _, eng, _ in p.ranks:
            eng.ple_prefetch_on, eng.ple_next = True, None
            eng.cfg = SimpleNamespace(ngram_size=3, eos_token_id=-1)

            def pw(windows, *a, _real=eng.prefill_windows, _eng=eng, **k):
                act, ctx = [], {}
                for w, it in enumerate(windows[_eng.own]):
                    if it is not None:
                        r, chunk = it
                        c = ctx.get(r.rid, list(r.ngram_ctx))
                        act.append((w, tuple(chunk), tuple(c[-2:])))
                        ctx[r.rid] = (c + list(chunk))[-2:]
                guess = {(w, tuple(t), tuple(c)) for w, t, c in (_eng.ple_next or [])}
                _eng.ple_next = None  # the engine takes it
                log[id(_eng)].append((guess, set(act)))
                return _real(windows, *a, **k)

            eng.prefill_windows = pw
    reqs = [(prompt_of(2600 + i, 2400 + 300 * i), 3) for i in range(3)]
    rids = [h.submit(p, m) for p, m in reqs]
    h.run(rids)
    for rid, (p, m) in zip(rids, reqs):
        assert h.fe.tokens[rid] == pd_expected(p, m), rid
    exact = guessed = hit = 0
    for steps in log.values():
        for (guess, _), (_, act) in zip(steps, steps[1:]):
            guessed += len(guess)
            hit += len(guess & act)
            exact += bool(guess) and guess == act
    assert guessed and exact >= 3 and hit >= 0.6 * guessed, (exact, hit, guessed)
    h.drain()


def test_pd_export_copy_into_is_on_by_default(monkeypatch):
    """j267 priced it (0.18 vs 0.23 ms per MiB): export2 reads KV items straight into the arena extent unless
    FLASHNEXT_PD_EXPORT_COPY_INTO=0 (the A/B switch); the pool's stats say which. Outputs exact either way."""
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import EXPORT_COPY_INTO_ENV

    for env, want in ((None, True), ("0", False)):
        if env is None:
            monkeypatch.delenv(EXPORT_COPY_INTO_ENV, raising=False)
        else:
            monkeypatch.setenv(EXPORT_COPY_INTO_ENV, env)
        h = Harness(async_handoff=True)
        p = prompt_of(77, 1500)
        rid = h.submit(p, 4)
        h.run([rid])
        assert h.fe.tokens[rid] == pd_expected(p, 4)
        for sched, _, _ in h.pools[0].ranks + h.pools[1].ranks:
            assert sched.exporter_async.copy_into is want and sched.stats()["async_export"]["copy_into"] is want
        h.drain()


# ---------------------------------------------------------------------------------------------- Job G' observability
def test_silent_pool_kill_limit_waits_out_the_ranks_exec_timeout():
    """Job 314: the router failed a silent decode pool at 300 s while its ranks' NRT execution timeout was 900 s, so
    no NEFF was named. The kill limit is past the ranks' timeout (NEURON_RT_EXEC_TIMEOUT, else launch.py's 900 s
    without the execution barrier) + EXEC_MARGIN_S, at least the dump limit; FLASHNEXT_PD_POOL_KILL_S sets it."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import EXEC_TIMEOUT_DEFAULT_S
    from merlin.serving.qwen3_8_flash_next.service.pd_runtime import (EXEC_MARGIN_S, rank_exec_timeout_s,
                                                                      silent_kill_s)

    assert EXEC_TIMEOUT_DEFAULT_S == 900 and EXEC_MARGIN_S == 60.0
    assert rank_exec_timeout_s({}) == 900.0 and silent_kill_s(300.0, {}) == 960.0
    assert rank_exec_timeout_s({"NEURON_RT_EXEC_TIMEOUT": "180"}) == 180.0
    assert silent_kill_s(300.0, {"NEURON_RT_EXEC_TIMEOUT": "180"}) == 300.0  # 180 s already below the dump limit
    assert silent_kill_s(300.0, {"NEURON_RT_EXEC_TIMEOUT": "1800"}) == 1860.0
    assert rank_exec_timeout_s({"FLASHNEXT_EXEC_BARRIER": "1"}) is None
    assert silent_kill_s(300.0, {"FLASHNEXT_EXEC_BARRIER": "1"}) == 300.0  # the runtime's own default: not known
    assert silent_kill_s(4.0, {"FLASHNEXT_PD_POOL_KILL_S": "10"}) == 10.0
    assert silent_kill_s(300.0, {"FLASHNEXT_PD_POOL_KILL_S": "10"}) == 300.0


def test_silent_pool_dumps_at_the_stall_limit_and_fails_past_the_kill_limit(harness):
    """A decode leader that stops reporting while the prefill leaders go on: one stall dump at stall_s (the
    supervisor's rank dump through on_stall, no failure), nothing more until kill_s, then a second dump and the
    failure. The no-progress rule does not fire while a leader is silent (it would fail before the NEFF timeout); a
    leader that speaks again re-arms the dump; with every leader speaking, no progress dumps then fails."""
    h = harness()
    r = h.router
    calls = []
    r.on_stall = lambda reason, dump: calls.append((reason, dump)) or dict(n=len(calls))
    r.stall_s, r.kill_s, r.progress_s = 300.0, 960.0, 300.0
    rid = h.submit(prompt_of(990, 300), 20)  # in flight, never stepped
    t0 = r.last_progress = 1000.0
    dec = r.decode

    def at(t, dec_last=t0):
        r.heartbeat = {k: (dec_last if k == dec else t) for k in r.heartbeat}
        return r.check(t)

    for t, n, fails in ((t0 + 299, 0, False), (t0 + 301, 1, False), (t0 + 600, 1, False), (t0 + 959, 1, False)):
        assert at(t) == fails and len(calls) == n and not h.failed, (t, calls)
    reason, dump = calls[0]
    assert reason.startswith("pool decode (decode) leader silent for 301s") and "fail at 960s" in reason
    assert dump["pools"]["decode"]["heartbeat_age_s"] == 301.0 and dump["pools"]["prefill0"]["heartbeat_age_s"] == 0
    assert dump["router"]["inflight"] == 1 and dump["ranks"] == dict(n=1)
    assert at(t0 + 961) and len(calls) == 2 and "failing (limit 960s)" in calls[1][0]
    assert len(h.failed) == 1 and h.failed[0].startswith("pool decode (decode) leader silent for 961s")
    # a leader back before the limit: no failure, and the next silence dumps again
    h.failed.clear()
    calls.clear()
    assert not at(t0 + 100, dec_last=t0 + 100) and r.silent_dumped is None and not calls
    assert not at(t0 + 301) and len(calls) == 1
    r.last_progress = t0 + 350
    assert not at(t0 + 400, dec_last=t0 + 400) and r.silent_dumped is None
    assert not at(t0 + 750, dec_last=t0 + 400) and len(calls) == 2  # silent 350 s: dumped again, not failed
    assert not h.failed  # 400 s without progress, but the silence rule decides
    # every leader speaking, no progress for progress_s: one dump, then the failure
    calls.clear()
    assert at(t0 + 800, dec_last=t0 + 800) and len(calls) == 1 and calls[0][0].startswith("no progress for 450s")
    assert h.failed and h.failed[-1].startswith("no progress for 450s") and rid in r.reqs


def test_rank_dump_failure_does_not_hide_the_stall(harness):
    h = harness()
    r = h.router

    def broken(reason, dump):
        raise OSError("disk full")

    r.on_stall = broken
    d = r.take_dump("test", r.last_progress)
    assert d["ranks"] == dict(error="OSError: disk full") and d["reason"] == "test"


def test_pd_decode_step_trace_and_flight_record(harness):
    """The decode pool's step trace (stats step_trace, DTRACE_FIELDS; in the router's stall dump) and its flight
    record (the scheduler's step, stage, per-group note; the bucket from the engine when it records one)."""
    from merlin.serving.qwen3_8_flash_next.service import flight
    from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import DTRACE_FIELDS, DTRACE_STATS

    h = harness(decode_dp=2, decode_seqs=4)
    sched, eng, _ = h.pools[2].ranks[0]
    slot = flight.FlightSlot()
    eng.flight = flight.FlightRecorder(slot)
    rids = [h.submit(prompt_of(1000 + i, 150 + 40 * i), 25) for i in range(5)]
    h.run(rids)
    tr = sched.stats()["step_trace"]
    assert tr and len(tr) <= DTRACE_STATS and all(set(row) == set(DTRACE_FIELDS) for row in tr)
    assert [row["step"] for row in tr] == sorted({row["step"] for row in tr})
    L = sched.L
    for row in tr:
        assert len(row["groups"]) == 2 and sum(g[0] for g in row["groups"]) >= 1
        assert all(g[1] == g[0] * L and (g[2] > 0) == (g[0] > 0) for g in row["groups"])
        assert row["B"] == max(g[0] for g in row["groups"]) and row["C"] is None  # the stub's record: B = nmax
        assert row["step_ms"] >= 0 and row["sched_ms"] >= 0 and row["dec_wait_ms"] is not None
        assert row["last_region"] == "" and row["last_wait"] == ""  # the stub launches no regions
    assert max(sum(g[0] for g in row["groups"]) for row in tr) >= 2  # steps with several requests
    assert sum(row["admitted"] for row in tr) <= len(rids) and sum(row["joined"] for row in tr) <= len(rids)
    assert sum(row["finished"] for row in tr) == len(rids)
    rec = flight.read_slot(slot)
    assert rec["step"] == sched.step_no and rec["stage"] in ("apply", "admit", "decode", "import", "retire")
    assert rec["pid"] > 0
    # the stall dump carries the decode pool's last trace rows
    h.router.pool_stats[2] = sched.stats()
    d = h.router.stall_dump()
    assert d["pools"]["decode"]["step_trace"] == tr[-16:]
    h.drain()


def test_pd_kv_diag_composition_victim_classes_and_import_records(harness, monkeypatch):
    """FLASHNEXT_PD_KV_DIAG (plan 95, diagnostic only): under the pressure test's sessions, every decode chip's KV
    composition adds up (trie + own + orphan + free = its allocatable blocks), the retention's evictions split into
    shared (a live request's prefix: frees nothing) and idle victims, and every import's record (c_d, c1, chip,
    hand-off stages) reaches the request's placement record. Without the flag none of it exists."""
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", "prefilled")
    monkeypatch.delenv("FLASHNEXT_PD_KV_DIAG", raising=False)  # the "off" half, also when a suite runs with it on
    off = harness()
    rid = off.submit(prompt_of(5, 600), 8)
    off.run([rid])
    g0 = off.pools[2].sched.stats()["groups"][0]
    assert "kv" not in g0 and "evicted_shared" not in off.pools[2].sched.stats()["retention"]
    assert "kv" not in (off.fe.places.get(rid) or {}) and not off.router.kv_diag
    off.drain()

    monkeypatch.setenv("FLASHNEXT_PD_KV_DIAG", "1")
    h = harness(arena_units=24, decode_seqs=4, decode_blocks=1 + 513 + 120, prefill_blocks=1025)
    dec = h.pools[2].sched
    al = dec.eng.alloc(0)
    cap = al.shards * (dec.ecfg.num_blocks - al.first_block)
    rng = random.Random(17)
    prompts = {i: prompt_of(1300 + i, rng.choice([1500, 2400, 3500])) for i in range(8)}
    turn = dict.fromkeys(prompts, 0)
    live = {h.submit(p, rng.choice([8, 24]), affinity=f"s{i}"): i for i, p in prompts.items()}
    rids, orphan_seen = list(live), 0
    for step in range(8000):
        if not live:
            break
        h.step()
        if step % 5 == 0:
            for gi, g in enumerate(dec.stats()["groups"]):
                kv = g["kv"]
                assert kv["trie"] + kv["own"] + kv["orphan"] + kv["free"] == cap, kv
                # the residual is exactly the live prefixes' blocks the trie no longer holds (no other holder)
                live_g = [x for x in list(dec.running[gi]) + list(dec.importing[gi]) + dec.dead if x.chip == gi]
                held = dec.eng.alloc(gi).trie_held
                assert kv["orphan"] == len({b for x in live_g if x.req is not None
                                            for b in x.req.blocks[:x.c_d // 32] if b not in held}), kv
                assert kv["orphan"] >= 0 and 0 <= kv["trie_shared"] <= kv["trie"] and kv["pinned"] <= kv["trie"], kv
                assert kv["live"] == g["running"] + g["importing"], (kv, g)
                orphan_seen = max(orphan_seen, kv["orphan"])
        for rid in [r for r in live if r in h.fe.reasons]:
            i = live.pop(rid)
            turn[i] += 1
            if turn[i] < 3:
                prompts[i] = prompts[i] + h.fe.tokens[rid] + prompt_of(1400 + 10 * i + turn[i], rng.choice([200, 700]))
                nrid = h.submit(prompts[i], rng.choice([8, 24]), affinity=f"s{i}")
                live[nrid] = i
                rids.append(nrid)
    assert not live and not h.failed
    ret = dec.stats()["retention"]
    assert ret["evictions"] > 0 and ret["evicted_shared"] + ret["evicted_idle"] == ret["evictions"], ret
    # both classes occur here: admission evicts live requests' prefixes too (they free nothing; orphans meanwhile)
    assert ret["evicted_shared"] > 0 and ret["evicted_idle"] > 0 and orphan_seen > 0, (ret, orphan_seen)
    for cls in ("evicted_shared", "evicted_idle"):  # the per chip counts add up to the pool's
        assert sum(g["kv"][cls] for g in dec.stats()["groups"]) == ret[cls]
    for rid in rids:
        kv = h.fe.places[rid]["kv"]
        assert kv["c1"] >= kv["c_d"] >= 0 and kv["chip_d"] is not None, kv
        assert all(kv[k] is not None and kv[k] >= 0 for k in ("to_order_ms", "order_to_exported_ms",
                                                              "exported_to_imported_ms")), kv
    assert sum(1 for rid in rids if h.fe.places[rid]["kv"]["c_d"] > 0) == h.router.counters["cd_hits"]
    h.drain()
    for g in dec.stats()["groups"]:
        assert g["kv"]["own"] == g["kv"]["orphan"] == 0 and g["kv"]["live"] == 0


# ---------------------------------------------------------------------------------------------- plan 105: msgspec
def _same(a, b, path="$"):
    """Equal values of identical types, recursively: an int is not a float or a bool, -0.0 is not 0.0, dict keys in
    the same order."""
    assert type(a) is type(b), (path, type(a), type(b))
    if type(a) is dict:
        assert list(a) == list(b), path
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif type(a) is list:
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif type(a) is float:
        assert struct.pack("<d", a) == struct.pack("<d", b) or (a != a and b != b), (path, a, b)
    else:
        assert a == b, (path, a, b)


def _outcome(parse, payload):
    try:
        return "ok", parse(payload)
    except Exception as e:  # noqa: BLE001 - the error itself is compared
        return "error", (type(e), str(e))


def test_msgspec_parse_equal(monkeypatch):
    """Plan 105 (the profile's record_msgspec; the 200M pools): the msgspec parse returns what parse_pd_records returns
    (equal values of identical types, recursively) for every P/D op, served-shaped chat records (250k-token prompts,
    None / int seeds, 0.95 / 1.0 / 0.0 floats, escaped strings, empty eos, block hashes at +-(2^63 - 1)), and
    payloads msgspec refuses but json accepts (a lone surrogate in a /generate request_id, NaN); a payload neither
    accepts raises the same ValueError. Only pools whose profile sets record_msgspec parse with msgspec; without
    msgspec the field stops the rank at start-up."""
    pytest.importorskip("msgspec")
    import sys

    from merlin.serving.qwen3_8_flash_next.service import pd_rank as RK
    from merlin.serving.qwen3_8_flash_next.service.protocol import (ChatRequest, GenerateRequest, cancel_record,
                                                                    chat_record, new_record)

    fast = RK.msgspec_pd_parser()
    rng = random.Random(105)
    big = 2 ** 63 - 1

    def chat(rid, n, **kw):
        req = dict(messages=[], tools=None, chat_template_kwargs={}, max_tokens=None, ignore_eos=False,
                   temperature=0.95, top_k=20, top_p=1.0, seed=None, stream=True, include_usage=False)
        req.update(kw)
        return chat_record(rid, f"chatcmpl-{rid:032x}", [rng.randrange(0, 151000) for _ in range(n)], 7,
                           ChatRequest(**req), f"conv-{rid}")

    hashes = [big, -big, 0, -1, -2, 1 << 62] + [rng.randrange(-big, big) for _ in range(3000)]
    records = [
        chat(1, 250_000), chat(2, 93_600, seed=7, temperature=1.0, top_p=0.95), chat(3, 1, temperature=0.0),
        chat(4, 4096, seed=0, ignore_eos=True), chat(5, 33, temperature=1e-7, top_p=0.5),
        chat_record(6, "chatcmpl-6", [5, 6], 1, ChatRequest([], None, {}, 1, False, 0.6, 1, 1.0, big, False, False),
                    "caf\u00e9 \" \\ \t \u0000 \u00ff"),
        new_record(7, GenerateRequest("gen-7", [1, 2, 3], 4, True, [], None)),
        new_record(8, GenerateRequest("gen-\u00e9-8", [9] * 100, 2, False, [151643, 151645], None,
                                      dict(pool=1, chip=0, accept="real", sample=[0.7, 20, 0.95], seed=3))),
        cancel_record(9),
        json.dumps(dict(op="export", rid=10, c0=4096, offset=123 << 20, nbytes=(1 << 33) + 5),
                   separators=(",", ":")).encode(),
        json.dumps(dict(op="import", rid=11, c0=0, c1=93_600, offset=0, nbytes=1 << 30, y1=151644, drafts=[1, 2, 3],
                        ngram_ctx=[7, 8], emit_y1=True), separators=(",", ":")).encode(),
        json.dumps(dict(op="profile", rid=0, steps=10, dir="/tmp/prof dir/\u00e9"), separators=(",", ":")).encode(),
        json.dumps(dict(op="host_cap", rid=0, cap_units=12345, phys_units=6789), separators=(",", ":")).encode(),
        json.dumps(dict(op="hint", rid=12, prompt=list(range(5000))), separators=(",", ":")).encode(),
        chat(13, 3200)[:-1] + b',"ph":' + json.dumps(hashes, separators=(",", ":")).encode() + b"}",
        json.dumps(dict(op="new", rid=14, x=-0.0, y=0.1 + 0.2, z=[1e-310, 1.7976931348623157e308, -5e-324]),
                   separators=(",", ":")).encode(),
    ]
    payloads = [join_records([r]) for r in records] + [join_records(records), join_records(records[::-1])]
    # msgspec refuses these and json accepts them: they go to parse_pd_records, so they parse exactly as before
    surrogate = new_record(15, GenerateRequest("gen-\ud800", [1], 1, False, [], None))
    assert b"\\ud800" in surrogate
    nan = b'[{"op":"new","rid":16,"temperature":NaN}]'
    payloads += [join_records([surrogate]), nan, join_records([surrogate] + records[:3])]
    # neither accepts these: the same ValueError
    bad = [b"[", join_records(records[:2])[:-7], b'[{"op":"new","rid":1}]\xff', b'[{"op":"new","rid":"\xff"}]',
           b'{"op":"new","rid":1}', b'[{"op":"step","rid":1}]', b'[{"op":"new","rid":1.0}]',
           b'[{"op":"new","rid":true}]', b'[{"op":"new"}]', b'[[]]', b'[1,2]', b"", b'[{"op":"new","rid":1}] x']
    for p in payloads + bad:
        want, got = _outcome(parse_pd_records, p), _outcome(fast, p)
        assert want[0] == got[0], (p[:60], want, got)
        if want[0] == "ok":
            _same(want[1], got[1])
        else:
            assert want[1] == got[1] and issubclass(want[1][0], ValueError), (p[:60], want, got)
    import msgspec

    for p in payloads[:-3]:  # msgspec itself parsed these (no fall-back)
        msgspec.json.decode(p)
    for p in payloads[-3:]:
        with pytest.raises(msgspec.DecodeError):
            msgspec.json.decode(p)
    assert _outcome(parse_pd_records, nan)[1][0]["temperature"] != _outcome(parse_pd_records, nan)[1][0]["temperature"]
    # the pool's parser: msgspec where its profile sets record_msgspec, else parse_pd_records
    assert RK.pd_record_parser("prefill") is parse_pd_records and RK.pd_record_parser("decode") is parse_pd_records
    assert RK.pd_record_parser("prefill", True) is not parse_pd_records
    monkeypatch.setitem(sys.modules, "msgspec", None)  # not installed: the field stops the rank at start-up
    with pytest.raises(ImportError):
        RK.pd_record_parser("prefill", True)
    assert RK.pd_record_parser("prefill") is parse_pd_records
    # the step trace's parse_ms: timed_parse adds the parse's host seconds to the scheduler's boundary timers
    sched = SimpleNamespace(boundary=dict(parse_s=0.0))
    assert RK.timed_parse(parse_pd_records, sched)(payloads[0])[0]["rid"] == 1 and sched.boundary["parse_s"] > 0
    assert RK.timed_parse(parse_pd_records, SimpleNamespace()) is parse_pd_records


# ---------------------------------------------------------------------------------------------- plan 105: P/D flags
PLAN105_ENV = dict(FLASHNEXT_SCHED_REMATCH="1", FLASHNEXT_SCHED_KEYS="1", FLASHNEXT_RECORD_MSGSPEC="1",
                   FLASHNEXT_RECORD_HASHES="1")


def plan105_fields_of(monkeypatch, env) -> None:
    """Plan 105's scheduler switches are the prefill pools' profile fields sched_rematch / sched_keys (the served
    pools'); a replay's `env` keys FLASHNEXT_SCHED_REMATCH / FLASHNEXT_SCHED_KEYS = "1" set them on every pool."""
    from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AX

    monkeypatch.setattr(AX, "sched_rematch_of", lambda profile: env.get("FLASHNEXT_SCHED_REMATCH") == "1")
    monkeypatch.setattr(AX, "sched_keys_of", lambda profile: env.get("FLASHNEXT_SCHED_KEYS") == "1")


def _served_sessions(h, seed=105, n_sessions=8, turns=4):
    """Served-shaped traffic: agentic sessions whose turn k + 1 re-sends turn k's prompt, its output and a tool result
    (2-4k tokens growing to <= 5k over prefill groups of 6k: device evictions spill to the host tier and later turns
    restore; a turn past 5k pulls back to an earlier prefix), subagent forks that re-send a cut of a session's prompt
    (at any token) with new tokens and no key, bursts that queue requests behind busy groups, and cancels. Returns
    ({(session, turn) or ("fork", rid): tokens} of the requests that ran, the cancelled rids)."""
    rng = random.Random(seed)
    prompts = {i: prompt_of(5000 + i, rng.choice([2000, 2600, 3300, 4000])) for i in range(n_sessions)}
    turn = dict.fromkeys(prompts, 0)
    live = {h.submit(p, 4, affinity=f"s{i}"): i for i, p in prompts.items()}
    forks, cancelled, out = {}, set(), {}
    for step in range(20000):
        if not live and not forks:
            break
        h.step()
        if step % 7 == 3 and len(forks) < 4:  # a subagent fork of a running session's prompt
            src = prompts[rng.randrange(n_sessions)]
            p = src[:rng.randint(1, min(len(src), 4100))] + prompt_of(9000 + step, rng.randint(40, 900))
            forks[h.submit(p, 3)] = p
        if step % 23 == 11 and live:  # a cancel (it may land before, during or after its prefill)
            rid = rng.choice(sorted(live))
            h.cancel(rid)
            cancelled.add(rid)
        for rid in [r for r in forks if r in h.fe.reasons or r in h.fe.cancelled]:
            p = forks.pop(rid)
            assert h.fe.tokens[rid] == pd_expected(p, 3)
            out[("fork", rid)] = list(h.fe.tokens[rid])
        for rid in [r for r in live if r in h.fe.reasons or r in h.fe.cancelled]:
            i = live.pop(rid)
            if rid in h.fe.reasons and rid not in cancelled:
                assert h.fe.tokens[rid] == pd_expected(prompts[i], 4), (i, turn[i])
                out[(i, turn[i])] = list(h.fe.tokens[rid])
                tail = h.fe.tokens[rid]
            else:
                tail = []
            turn[i] += 1
            if turn[i] < turns:
                r2 = random.Random(seed * 1000 + 10 * i + turn[i])
                p = prompts[i] + tail + prompt_of(7000 + 10 * i + turn[i], r2.choice([60, 150, 300, 600, 1200]))
                prompts[i] = p if len(p) <= 5000 else p[:r2.randint(500, 3500)] + prompt_of(8000 + i, 300)
                live[h.submit(prompts[i], 4, affinity=f"s{i}")] = i
    assert not live and not forks
    return out, cancelled


def msgspec_parse_of(monkeypatch, env) -> None:
    """Plans 105 / 118: the msgspec record parse is the pools' profile field record_msgspec; a replay's `env` keys
    FLASHNEXT_RECORD_MSGSPEC / FLASHNEXT_DECODE_RECORD_MSGSPEC = "1" set it on the prefill / decode pools (Pool)."""
    from merlin.serving.qwen3_8_flash_next.service import pd_rank as RK

    roles = {role for role, key in (("prefill", "FLASHNEXT_RECORD_MSGSPEC"),
                                    ("decode", "FLASHNEXT_DECODE_RECORD_MSGSPEC")) if env.get(key) == "1"}
    monkeypatch.setitem(globals(), "pd_record_parser",
                        lambda role, msgspec=False: RK.pd_record_parser(role, msgspec or role in roles))


def _pd_replay(monkeypatch, env, async_handoff=False):
    """The served-shaped sessions through the in-process P/D service with plan 105's flags `env` (the rest off),
    recording every prefill rank's per-step composition (the windows: rid, chunk length and tokens per window), every
    event the pools sent the router, the bytes of every export record in the arena and every record a pool received."""
    for k in (*PLAN105_ENV, "FLASHNEXT_DECODE_RECORD_MSGSPEC"):  # plan 118's decode-rank parse: off unless in env
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    msgspec_parse_of(monkeypatch, env)
    from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AX

    monkeypatch.setattr(AX, "host_prune_of", lambda profile: True)  # the served prefill pools' host_prune
    monkeypatch.setattr(AX, "branch_snapshot_of", lambda profile, env=None: True)  # and branch snapshots
    plan105_fields_of(monkeypatch, env)
    h = Harness(async_handoff=async_handoff, prefill_blocks=193, prefill_host_units=4000)
    log = dict(windows=[], events=[], exports=[], inbox={p.name: [] for p in h.pools},
               records={p.name: [] for p in h.pools})
    # plan 121: each record as it reached its pool, prompt references resolved (while their regions are live)
    reader = (prompt_slab.SlabReader(pd_arena.handles([h.slab.arena], spawning=False)[0])
              if h.slab is not None else None)
    if reader is not None:
        h.readers.append(reader)
    try:
        for p in h.pools[:2]:
            for r, (sched, eng, io) in enumerate(p.ranks):
                def windows(wins, _pw=eng.prefill_windows, _at=(p.name, r), **kw):
                    log["windows"].append((_at, kw.get("C"), [(g, w, it[0].rid, len(it[1]), hash(tuple(it[1])))
                                                               for g, ws in enumerate(wins)
                                                               for w, it in enumerate(ws) if it is not None]))
                    return _pw(wins, **kw)

                eng.prefill_windows = windows
        for p in h.pools:
            def put(raw, _put=p.put, _name=p.name):
                log["inbox"][_name].append(raw)
                rec = json.loads(raw)
                log["records"][_name].append(rec if reader is None else
                                             prompt_slab.resolve_records([rec], reader, as_list=True)[0])
                return _put(raw)

            p.put = put
        on_leader, view = h.router.on_leader, h.pools[0].ranks[0][2].arena.view

        def events(k, kind, items, t):
            if kind != "stats":
                log["events"].append((k, kind, repr(items)))
            if kind == "exported":  # the export records as the pool wrote them into the arena
                for it in items:
                    R = h.router.reqs.get(it[0])
                    if R is not None and R.extent is not None and it[2]:
                        log["exports"].append((k, it[0], R.extent[0], bytes(view[R.extent[0]:R.extent[0] + it[2]])))
            return on_leader(k, kind, items, t)

        h.router.on_leader = events
        out, cancelled = _served_sessions(h)
        h.drain()
        scheds = [sched for p in h.pools[:2] for sched, _, _ in p.ranks]
        st = dict(out=out, cancelled=cancelled, hints=list(h.router.hints.items()),
                  router=dict(h.router.counters),
                  host=sum(tr.host.counters["host_restores"] for s in scheds for tr in s.tries),
                  spills=sum(tr.host.counters["host_spills"] for s in scheds for tr in s.tries),
                  branch=sum(s.counters["snapshots_branch"] for s in scheds),
                  boundary=[dict(s.boundary) for s in scheds], parse=[p.parse for p in h.pools],
                  slab=h.slab.stats() if h.slab is not None else None)
        return log, st
    finally:
        h.close()


@pytest.mark.parametrize("async_handoff", [False, True])
def test_flags_identical_pd_pool_replay(monkeypatch, async_handoff):
    """Plan 105 on the P/D path: served-shaped sessions (multi-turn, forks, cancels, host-tier spills and restores,
    branch snapshots) give the same per-step compositions on every prefill rank, the same pool events (admissions
    with their placement detail, prefilled, exported, tokens, cancels), byte-identical export records and the same
    records to the decode pool, with every flag on (and each alone) as with all off; the prefill pools received the
    same records plus their block hashes."""
    base_log, base = _pd_replay(monkeypatch, {}, async_handoff)
    assert base["host"] > 0 and base["spills"] > 0 and base["branch"] > 0 and base["cancelled"], base
    assert len(base_log["exports"]) > 20 and len(base_log["windows"]) > 100
    assert base["parse"][0] is parse_pd_records
    # each flag alone and all four (the asynchronous hand-off: all four only, its steps cost more); plan 118: the
    # decode ranks' msgspec parse with all four
    configs = ([] if async_handoff else [{k: v} for k, v in PLAN105_ENV.items()]) + [PLAN105_ENV]
    configs.append(dict(PLAN105_ENV, FLASHNEXT_DECODE_RECORD_MSGSPEC="1"))
    for env in configs:
        log, st = _pd_replay(monkeypatch, env, async_handoff)
        for key in ("windows", "events", "exports"):
            a, b = base_log[key], log[key]
            assert len(a) == len(b) and a == b, (env, key, len(a), len(b),
                                                 next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None))
        assert log["inbox"]["decode"] == base_log["inbox"]["decode"], env  # the decode pool's bytes
        for name in ("prefill0", "prefill1"):
            want = base_log["inbox"][name]
            got = log["inbox"][name]
            if env.get("FLASHNEXT_RECORD_HASHES") == "1":  # the same records, new ones carrying their block hashes
                assert [strip_ph(r) if b'"ph":[' in r else r for r in got] == want
                news = [r for r in got if json.loads(r)["op"] == "new"]
                assert news and all(json.loads(r)["ph"] == block_hashes(json.loads(r)["prompt"]) for r in news)
            else:
                assert got == want
        for key in ("out", "cancelled", "hints", "router", "host", "spills", "branch"):
            assert st[key] == base[key], (env, key)
        b = st["boundary"]
        if env.get("FLASHNEXT_SCHED_REMATCH") == "1":
            assert sum(x["rewalk_n"] for x in b) < sum(x["rewalk_n"] for x in base["boundary"]), env
        if env.get("FLASHNEXT_SCHED_KEYS") == "1":
            assert all(x["keys_s"] > 0 for x in b), env
        if env.get("FLASHNEXT_RECORD_MSGSPEC") == "1":
            assert st["parse"][0] is not parse_pd_records, env
        # the decode ranks: msgspec only under plan 118's flag
        assert (st["parse"][2] is parse_pd_records) is (env.get("FLASHNEXT_DECODE_RECORD_MSGSPEC") != "1"), env


@pytest.mark.parametrize("async_handoff", [False, True])
def test_plan105_flags_identical_under_snapshot_align(monkeypatch, async_handoff):
    """Plan 108 (integration): plan 107's snapshot_align "window" moves the prefill pools' main snapshots to
    window boundaries (_main_depth, inside _plan_snapshots, whose KV-path walks plan 105 times). On the same
    served-shaped sessions window mode moves snapshots here (the compositions differ from the default's), and plan
    105's flags (each alone and all four; the asynchronous hand-off: all four) decide under it exactly as with them
    off: the same per-step compositions, pool events, export bytes, decode records and counters."""
    import importlib.util

    from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AX

    moved = []
    main_depth = AX.AgentXScheduler._main_depth

    def spy(self, S, base):
        M = main_depth(self, S, base)
        moved.append(S - M)
        return M

    monkeypatch.setattr(AX.AgentXScheduler, "_main_depth", spy)
    monkeypatch.setattr(AX, "snapshot_align_of", lambda profile: "off")  # the prefill pools' snapshot_align
    off_log, _ = _pd_replay(monkeypatch, {}, async_handoff)
    assert moved and not any(moved)
    monkeypatch.setattr(AX, "snapshot_align_of", lambda profile: "window")  # the served pools'
    moved.clear()
    base_log, base = _pd_replay(monkeypatch, {}, async_handoff)
    assert sum(1 for m in moved if m) > 0 and base_log["windows"] != off_log["windows"], sum(1 for m in moved if m)
    configs = ([] if async_handoff else [{k: v} for k, v in PLAN105_ENV.items()]) + [PLAN105_ENV]
    if importlib.util.find_spec("msgspec") is None:  # FLASHNEXT_RECORD_MSGSPEC needs msgspec (the image has it)
        configs = [e for e in ({k: v for k, v in e.items() if k != "FLASHNEXT_RECORD_MSGSPEC"} for e in configs) if e]
    for env in configs:
        log, st = _pd_replay(monkeypatch, env, async_handoff)
        for key in ("windows", "events", "exports"):
            a, b = base_log[key], log[key]
            assert a == b, (env, key, len(a), len(b), next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None))
        assert log["inbox"]["decode"] == base_log["inbox"]["decode"], env
        for name in ("prefill0", "prefill1"):
            got = [strip_ph(r) if b'"ph":[' in r else r for r in log["inbox"][name]]
            assert got == base_log["inbox"][name], (env, name)
        for key in ("out", "cancelled", "hints", "router", "host", "spills", "branch"):
            assert st[key] == base[key], (env, key)


def test_router_hashes_identical_placement(monkeypatch):
    """Plan 105 (the deployment's record_hashes): the router places with the record's block hashes exactly as with
    its own (the same pool and route per request, the same hints map, the same sticky map), forwards each prefill pool
    the record with its hashes and the decode pool today's bytes; a short, corrupted or malformed ph is refused
    (ValueError) before the router changes anything, and a prefill rank refuses one too."""
    rng = random.Random(7)
    sessions = [prompt_of(100 + i, rng.choice([700, 1500, 3000])) for i in range(4)]
    recs = []
    for rid in range(40):  # turns of sessions (prefix extensions), forks, unrelated prompts; with and without keys
        i = rng.randrange(4)
        r = rng.random()
        if r < 0.5:
            sessions[i] = sessions[i] + prompt_of(1000 + rid, rng.randint(1, 400))
            p, aff = sessions[i], (f"s{i}" if rng.random() < 0.7 else None)
        elif r < 0.8:
            p, aff = sessions[i][:rng.randint(1, len(sessions[i]))] + prompt_of(2000 + rid, 50), None
        else:
            p, aff = prompt_of(3000 + rid, rng.randint(1, 2500)), None
        recs.append(dict(op="new", rid=rid, request_id=f"r{rid}", prompt=p, max_new=3, ignore_eos=True, eos=EOS,
                         temperature=0.0, top_k=20, top_p=1.0, seed=None, affinity=aff))
    runs = {}
    for flag in ("0", "1"):
        h = Harness(prefill_blocks=193)
        h.record_hashes = flag == "1"  # the deployment's record_hashes, as the frontend's
        try:
            sent = {p.name: [] for p in h.pools}
            for p in h.pools:
                p.put = sent[p.name].append  # what the router forwards (nothing runs: placement only)
            for rec in recs:
                raw = json.dumps(rec).encode()
                h.router.inbox.put(append_ph(raw, block_hashes(rec["prompt"])) if h.record_hashes else raw)
            R = h.router
            runs[flag] = dict(place=[(rid, x.pool, x.route) for rid, x in sorted(R.reqs.items())],
                              hints=list(R.hints.items()), sticky=list(R.sticky.items()), counters=dict(R.counters),
                              sent=sent)
            if flag == "1":
                rec = dict(recs[3], rid=100)
                raw = json.dumps(rec).encode()
                good = block_hashes(rec["prompt"])
                assert len(good) > 2
                before = (len(R.reqs), list(R.hints.items()), [len(v) for v in sent.values()])
                for bad in (good[:-1], good + [5], [good[0] + 1] + good[1:], good[:-1] + [good[-1] ^ 1],
                            [str(x) for x in good]):
                    with pytest.raises(ValueError):
                        R.inbox.put(append_ph(raw, bad))
                    assert (len(R.reqs), list(R.hints.items()), [len(v) for v in sent.values()]) == before
                sched = h.pools[0].sched
                for i, bad in enumerate((good[:-1], [good[0] + 1] + good[1:], good[:-1] + [good[-1] ^ 1])):
                    with pytest.raises(ValueError, match="record hashes"):
                        sched.apply([dict(rec, rid=101 + i, ph=bad)])
                    assert 101 + i not in sched.live
                sched.apply([dict(rec, rid=104, ph=good)])  # the good hashes: taken as the prompt's prefix hashes
                assert sched.live[104].phash is not None and sched.live[104].phash == good
        finally:
            h.close()
    off, on = runs["0"], runs["1"]
    assert on["place"] == off["place"] and on["hints"] == off["hints"] and on["sticky"] == off["sticky"]
    assert on["counters"] == off["counters"] and on["counters"]["placed_prefix"] > 0
    assert len({pool for _, pool, _ in off["place"]}) == 2 and {r for _, _, r in off["place"]} >= {"sticky", "prefix"}
    assert on["sent"]["decode"] == off["sent"]["decode"] and len(off["sent"]["decode"]) == len(recs)
    for name in ("prefill0", "prefill1"):
        assert [strip_ph(r) for r in on["sent"][name]] == off["sent"][name]
        assert all(json.loads(r)["ph"] == block_hashes(json.loads(r)["prompt"]) for r in on["sent"][name])


@pytest.mark.parametrize("announce,flags", [("arrival", ""), ("soft", ""), ("arrival", "hashes"),
                                           ("soft", "hashes-msgspec")])
def test_prompt_slab_pd_pool_replay_is_identical(monkeypatch, announce, flags):
    """Plan 121 stage 2a (FLASHNEXT_PROMPT_SLAB=1, a hold of 0 s: regions reused as soon as requests retire): the
    served-shaped sessions (multi-turn, forks, cancels, host-tier spills and restores, branch snapshots; soft hints at
    arrival under FLASHNEXT_PD_ANNOUNCE=soft; plan 105's record hashes and msgspec prefill parse as served) give the
    same per-step compositions on every prefill rank, the same pool events, byte-identical export records, the same
    outputs and the same router decisions as with prompts inline. Every prompt-carrying record (new, the announce, the
    soft hint) went by reference and resolved to the record the inline run sent; the decode pool held its prompts as
    uint32 arrays; every region was freed."""
    if "msgspec" in flags:
        pytest.importorskip("msgspec")
    monkeypatch.setenv("FLASHNEXT_PD_ANNOUNCE", announce)
    for k in (prompt_slab.SLAB_ENV, prompt_slab.HOLD_ENV, prompt_slab.SLAB_GB_ENV):
        monkeypatch.delenv(k, raising=False)
    env = dict(FLASHNEXT_RECORD_HASHES="1" if "hashes" in flags else "0",
               FLASHNEXT_RECORD_MSGSPEC="1" if "msgspec" in flags else "0")
    base_log, base = _pd_replay(monkeypatch, env)
    assert base["slab"] is None and base["cancelled"] and base["host"] > 0 and base["branch"] > 0
    decode_types = []  # the decode pool's prompts (its announces and soft hints): arrays, not lists
    real_hint, real_dseq = PDDecodeScheduler._hint, DSeq.__init__

    def hint(self, rec, _real=real_hint):
        decode_types.append(("hint", type(rec["prompt"])))
        return _real(self, rec)

    def dseq(self, rec, _real=real_dseq):
        decode_types.append(("announce", type(rec["prompt"])))
        return _real(self, rec)

    monkeypatch.setattr(PDDecodeScheduler, "_hint", hint)
    monkeypatch.setattr(DSeq, "__init__", dseq)
    log, st = _pd_replay(monkeypatch, {**env, prompt_slab.SLAB_ENV: "1", prompt_slab.HOLD_ENV: "0",
                                       prompt_slab.SLAB_GB_ENV: "0.25"})
    for key in ("windows", "events", "exports"):
        a, b = base_log[key], log[key]
        assert len(a) == len(b) and a == b, (key, len(a), len(b),
                                             next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None))
    for key in ("out", "cancelled", "hints", "router", "host", "spills", "branch"):
        assert st[key] == base[key], key
    for name in ("prefill0", "prefill1", "decode"):
        assert log["records"][name] == base_log["records"][name], name
        for raw, rec in zip(log["inbox"][name], log["records"][name]):
            if rec["op"] in ("new", "hint"):
                sent = json.loads(raw)
                assert "pt" in sent and "prompt" not in sent, (name, raw[:200])
                assert ("ph" in sent) is (env["FLASHNEXT_RECORD_HASHES"] == "1" and name != "decode"), name
    sl = st["slab"]
    news = sum(1 for r in log["records"]["prefill0"] + log["records"]["prefill1"] if r["op"] == "new")
    assert sl["puts"] == news and sl["frees"] == news and sl["inline"] == 0 and sl["reused"] == news, sl
    assert sl["alloc"]["used_units"] == 0 and sl["alloc"]["allocs"] == news, sl
    want = {("announce", array)} | ({("hint", array)} if announce == "soft" else set())
    assert set(decode_types) == want, set(decode_types)
