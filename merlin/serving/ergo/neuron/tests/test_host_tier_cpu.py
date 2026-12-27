"""The KV host tier is allocated at start-up (neuron/engine/host_tier.py): serving traffic that keeps it full allocates
nothing, stays bitwise equal to per-page run_ops, and an allocation while serving is counted and reaches /state."""

from __future__ import annotations

import ctypes
import logging
import random
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.ergo.neuron.engine import host_tier as HT, neuron_ops as NO  # noqa: E402
from merlin.serving.ergo.neuron.tests.test_kv_slab_cpu import _compare, _ops  # noqa: E402
from merlin.serving.ergo.service import settings as S  # noqa: E402
from merlin.serving.ergo.service.kvcache import WINDOW_PAGES  # noqa: E402
from merlin.serving.ergo.service.scheduler import make_scheduler  # noqa: E402

PROF = replace(S.PROFILES["STUB_SMALL"], global_pages=24, local_pages=24, host_pages=48, host_local_pages=12, max_seqs=4,
               max_decode_rows=4, prefill_chunk=512, admit_hit_first=True)


def _serve(monkeypatch, prof, check=None, seed=7):
    """The real scheduler and prefix cache over a tight pool and a full host tier, with returning turns and cancels.
    -> (per-page ops, slab ops with the tier of `prof` reserved, its counters)"""
    sched = make_scheduler(PROF, groups=1)
    monkeypatch.setattr(NO, "KV_SLAB", True)
    monkeypatch.setattr(NO, "KV_SLAB_CHUNK_BYTES", 1)  # (a page per chunk: a slot past the reserve is a new chunk)
    ref, slab = _ops(True), _ops(True)
    counts = (ctypes.c_double * HT.SLOTS)()
    slab.kv_slab_selfcheck()  # (as served: the warm-up uses the tier, then it is reserved)
    slab.reserve_host_tier(prof, (), counts)
    for i in ref.pools:
        for a, b in zip(ref.pools[i], slab.pools[i]):
            NO.HostArena._u8(a).copy_(NO.HostArena._u8(b))
    rng, rid, live, n = random.Random(seed), 0, set(), dict(spill=0, fill=0, hfree=0)
    chats = [[rng.randrange(10, 5000) for _ in range(896)] for _ in range(12)]
    for _ in range(4):
        for p in chats:
            rid += 1
            sched.add(rid, list(p), max_tokens=3, ignore_eos=True)
            live.add(rid)
            p += [rng.randrange(10, 5000) for _ in range(128)]
        while not sched.idle():
            if live and rng.random() < 0.08:
                r = rng.choice(sorted(live))
                live.discard(r)
                sched.cancel(r)
                continue
            b = sched.schedule()
            if b is None:
                break
            ops = b.ops[0] if b.ops else []
            for o in ops:
                n[o[0]] += 1
            monkeypatch.setattr(NO, "KV_SLAB", False)
            ref.run_ops(list(ops))
            monkeypatch.setattr(NO, "KV_SLAB", True)
            slab.run_ops(list(ops))
            for r, _, fin in sched.complete(b, {s.rid: 42 for s in b.seqs if s.sample}):
                if fin is not None:
                    live.discard(r)
            kv = sched.kv[0]
            kv.check()
            assert len(kv.host_lids) <= PROF.host_local_pages and kv.host_used <= PROF.host_pages
            wins = [h for x in (*kv.nodes.values(), *kv.host.values()) for h in x.host_window or ()]
            assert sorted(wins) == sorted(kv.host_lids)
            if check:
                check(slab)
    assert min(n.values()) >= 50, n
    return ref, slab, counts


def test_a_full_tier_allocates_nothing_while_serving(monkeypatch):
    regions = []
    real = HT.region

    def region(nbytes, *a, **k):
        regions.append(nbytes)
        return real(nbytes, *a, **k)
    monkeypatch.setattr(HT, "region", region)
    seen = []
    ref, slab, counts = _serve(monkeypatch, PROF, check=lambda ops: seen.append(len(regions)))
    assert len(set(seen)) == 1, "host memory was allocated after the start-up"
    _compare(ref, slab)
    s = HT.summary(counts)
    assert s["grown_chunks"] == 0 and s["grown_max_rank_s"] == 0
    assert s["peak_slots"]["g"] >= 40 and s["peak_slots"]["l"] == 12, s  # (it was full)
    assert counts[0] == slab.host_tier_bytes(PROF) == 48 * slab._arena("g").page_bytes + 12 * slab._arena("l").page_bytes


def test_growth_while_serving_is_counted_and_right(monkeypatch, caplog):
    """A tier reserved too small: the bytes stay right, and the counters and the log say that it grew."""
    with caplog.at_level(logging.WARNING, logger="ergo.service"):
        ref, slab, counts = _serve(monkeypatch, replace(PROF, host_pages=20, host_local_pages=4))
    _compare(ref, slab)
    s = HT.summary(counts)
    assert s["grown_chunks"] == sum(len(A.chunks) - A.reserved for A in slab._arenas.values()) > 0
    assert s["grown_max_rank_s"] >= 0 and "HOST TIER GREW" in caplog.text


def test_a_window_that_runs_out_of_slots_ends_instead_of_growing(monkeypatch):
    """Every entry of a full tier is replaced inside one step: its freed slots serve the later spills."""
    monkeypatch.setattr(NO, "KV_SLAB", True)
    monkeypatch.setattr(NO, "KV_SLAB_CHUNK_BYTES", 1)
    ref, slab = _ops(True), _ops(True)
    slab.reserve_host_tier(replace(PROF, host_pages=6, host_local_pages=4))
    ops = [("spill", "g", i, i) for i in range(6)]
    for i in range(20):
        ops += [("hfree", i % 6), ("spill", "g", 6 + i, i % 6)]
    monkeypatch.setattr(NO, "KV_SLAB", False)
    ref.run_ops(list(ops))
    monkeypatch.setattr(NO, "KV_SLAB", True)
    slab.run_ops(list(ops))
    _compare(ref, slab)
    assert slab._arenas["g"].grown == 0 and len(slab._arenas["g"].chunks) == 6
    monkeypatch.setattr(NO.HostArena, "full", lambda self: False)  # (without the rule the same step grows the tier)
    slab.run_ops(list(ops))
    assert slab._arenas["g"].grown > 0


def test_region_is_aligned_zero_and_resident():
    n = 3 * HT.HUGE + 12345
    r0 = _rss()
    t = HT.region(n, cpus=range(100_000, 100_001))  # (CPUs that do not exist: touched without placement)
    assert t.shape == (n,) and t.data_ptr() % HT.HUGE == 0 and not t.any()
    big = HT.region(64 * 2**20)
    assert _rss() - r0 >= 64 * 2**20 and big.numel() == 64 * 2**20


def _rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


def test_the_tier_is_refused_when_it_does_not_fit(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal: 2000 kB\nMemFree: 10 kB\nMemAvailable:    1048576 kB\nCached: 900 kB\n")
    assert HT.mem_available(f) == 2**30  # (not MemFree: the page cache is reclaimable)
    HT.check_fits(100 * HT.GIB, 100 * HT.GIB + HT.MARGIN_BYTES)
    with pytest.raises(RuntimeError, match=r"needs 100 GiB, 200 GiB are available .* 128 GiB must stay free"):
        HT.check_fits(100 * HT.GIB, 200 * HT.GIB)


def test_c32_reserves_its_whole_tier(monkeypatch):
    """Sizes of the served profile, without allocating them; huge pages are asked for by the tier alone."""
    p = S.get("C32")
    env = dict(i.split("=", 1) for i in p.env.split(";"))
    assert env["ERGO_KV_SLAB"] == "1" and "THP_MEM_ALLOC_ENABLE" not in env
    assert (p.host_pages, p.host_local_pages) == (20000, 1260) and p.host_local_pages % WINDOW_PAGES == 0
    page = dict(g=16 * NO.PAGE * 2 * 132, l=48 * NO.PAGE * 2 * 256)
    gib = 64 * (p.host_pages * page["g"] + p.host_local_pages * page["l"]) / HT.GIB
    assert 880 < gib < 881  # before rounding up to chunks
    ops = NO.NeuronOps.__new__(NO.NeuronOps)
    monkeypatch.setattr(NO, "KV_SLAB", False)
    assert ops.host_tier_slots(p) == {}
    monkeypatch.setattr(NO, "KV_SLAB", True)
    assert ops.host_tier_slots(p) == dict(g=20000, l=1260)


def test_the_counters_reach_the_state(monkeypatch):
    """NeuronRunner reserves on every rank, and rank 0 reports the sum over the shared array."""
    import multiprocessing as mp

    import torch.distributed as dist

    from merlin.serving.ergo.neuron.engine.runner import NeuronRunner

    monkeypatch.setattr(NO, "KV_SLAB", True)
    monkeypatch.setattr(HT, "core_nodes", lambda log: {})
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *a, **k: None)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    r = NeuronRunner.__new__(NeuronRunner)
    r.prof, r.cores, r.tier = PROF, [0], mp.get_context("spawn").RawArray("d", HT.SLOTS)
    r.layout = type("L", (), dict(world=1))
    r.engine = type("E", (), dict(ops=_ops(True)))
    monkeypatch.setattr(HT, "mem_available", lambda: HT.MARGIN_BYTES)
    with pytest.raises(RuntimeError, match="does not fit in host memory"):
        r._reserve_host_tier(logging.getLogger("t"))
    monkeypatch.setattr(HT, "mem_available", lambda: 2 * HT.MARGIN_BYTES)
    r._reserve_host_tier(logging.getLogger("t"))
    assert r.tier[0] == r.engine.ops.host_tier_bytes(PROF) > 0
    A = r.engine.ops._arenas["g"]
    for h in range(len(A.chunks) * A.CH + 1):
        A.alloc(h)
    r.engine.ops.run_ops([])
    s = r.host_tier()
    assert s["grown_chunks"] == 1 and s["peak_slots"]["g"] == A.next


def test_the_bench_runs(tmp_path):
    import json

    from merlin.serving.ergo.bench import host_tier_bench as B

    a = ["--out", str(tmp_path), "--ranks", "2", "--gib", "0.07", "--pages", "4", "--gap-ms", "0", "--temp-mib", "1"]
    assert B.main([*a, "--floor-gib", "1"]) == 0
    arms = {x["arm"]: x for x in json.loads((tmp_path / "host_tier_bench.json").read_text())["arms"]}
    assert set(arms) == set(B.ARMS) and all(x["ms_per_page"] > 0 for x in arms.values())
    assert arms["grow"]["chunk_ms"]["n"] > 0 and arms["reserve"]["chunk_ms"]["n"] == 0
    assert B.main([*a, "--floor-gib", "100000000"]) == 5
