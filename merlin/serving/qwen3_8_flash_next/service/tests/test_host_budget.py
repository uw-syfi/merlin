"""service/host_budget.py: the host tier guard's arithmetic and the per-rank host-memory report (plan 62)."""

import os

import pytest

from merlin.serving.qwen3_8_flash_next.service import host_budget as HB

GB, GiB = 10**9, 1 << 30
RAW, NORAW = 465_920, 452_608  # one block's host bytes per rank with / without the raw-key ring rows


def j224(unit, state_units, **kw):
    """Job 224's numbers: residual 359.7 GB (peak, standing in for private at ready + growth), arenas 4 x 51.54 GB,
    async-restore staging 14.8 GB, 32 tier ranks."""
    kw = dict(dict(arenas=206.2 * GB, tier_ranks=32, unit_bytes=unit, reservation=32 * GiB, state_units=state_units,
                   reserve=0.0, staging=14.8 * GB), **kw)
    return HB.guard(359.7 * GB, **kw)


def test_guard_on_job_224s_numbers():
    g = j224(RAW, 64)
    assert g["per_rank"] == pytest.approx(759.3 * GB / 32)
    assert g["cap_units"] == int(759.3 * GB / 32) // RAW == 50_927
    assert g["tier_bytes"] / GiB == pytest.approx(22.10, abs=0.01) and not g["floor"] and not g["ceiling"]
    assert g["peak_private"] <= 1340 * GB and g["peak_private"] > 1340 * GB - 32 * RAW
    n = j224(NORAW, 66)
    assert n["cap_units"] == 52_425 and n["cap_units"] / g["cap_units"] == pytest.approx(RAW / NORAW, rel=1e-4)
    assert n["cap_units"] / 36_873 == pytest.approx(1.42, abs=0.01)  # vs today's 16 GiB raw tier
    line = HB.fmt_guard(g)
    assert "22.10 GiB per rank" in line and "359.7 private at ready" in line


def test_guard_reserve_and_clamps():
    base = j224(RAW, 64)
    r = j224(RAW, 64, reserve=60 * GB)  # the default serving-growth reserve
    assert base["cap_units"] - r["cap_units"] == pytest.approx(60 * GB / 32 / RAW, abs=1)
    assert j224(RAW, 64, reservation=16 * GiB)["cap_units"] == 16 * GiB // RAW  # never above the reservation
    assert j224(RAW, 64, reservation=16 * GiB)["ceiling"]
    lo = HB.guard(1500 * GB, arenas=0, tier_ranks=32, unit_bytes=RAW, reservation=32 * GiB, state_units=64)
    assert lo["floor"] and lo["cap_units"] == 2 * 64 + 2 and lo["free"] < 0  # over the cap already: the floor


def test_the_reserve_comes_from_the_profile_unless_the_env_overrides(monkeypatch):
    """Plan 67: AGENTX_PD16's profile holds the reserve (no launch flag; Job F: 63 GB beside 4 x 28 GB arenas, was
    95 beside 4 x 20); FLASHNEXT_HOST_RESERVE_GB still overrides it, and a profile without one keeps RESERVE_GB."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES

    monkeypatch.delenv("FLASHNEXT_HOST_RESERVE_GB", raising=False)
    assert PROFILES["AGENTX_PD16"].host_reserve_gb == 63.0
    assert HB.guard_params(PROFILES["AGENTX_PD16"])["reserve"] == 63 * GB
    assert HB.guard_params()["reserve"] == HB.guard_params(object())["reserve"] == HB.RESERVE_GB * GB
    monkeypatch.setenv("FLASHNEXT_HOST_RESERVE_GB", "90")
    assert HB.guard_params(PROFILES["AGENTX_PD16"])["reserve"] == 90 * GB


def test_guard_params_from_env(monkeypatch):
    monkeypatch.setenv("FLASHNEXT_HOST_RESERVE_GB", "25")
    monkeypatch.delenv("FLASHNEXT_HOST_RAM_CAP_GB", raising=False)
    p = HB.guard_params()
    assert p == dict(cap=1400 * GB, margin=60 * GB, reserve=25 * GB)
    monkeypatch.setenv(HB.GUARD_ENV, "0")
    assert not HB.guard_enabled()


def test_proc_readers_on_this_process():
    assert HB.private_bytes(os.getpid()) > 0 and HB.private_bytes(2**30) == 0
    tot, n = HB.tree_private_bytes()
    assert n >= 1 and tot >= HB.private_bytes(os.getpid()) * 0.5
    m = HB.rank_memory(trim=True)
    assert m["status"]["RssAnon"] > 0 and m["pss"]["Pss_Anon"] > 0 and m["threads"] >= 1
    assert set(m["anon"]) == {"heap", "stack", "big", "mid", "small", "n_big"} and "trim" in m
    if m["malloc"] is not None:
        assert m["malloc"]["in_use"] > 0
    assert HB.fmt_rank_memory(m).startswith("host memory at ready: RssAnon")


def test_anon_regions_classifies_mappings(tmp_path):
    def mapping(start, name, anon_kb):
        return (f"{start:x}-{start + 0x1000:x} rw-p 00000000 00:00 0    {name}\n"
                f"Size:            {anon_kb} kB\nRss:             {anon_kb} kB\nAnonymous:       {anon_kb} kB\n"
                "VmFlags: rd wr mr mw me ac sd\n")
    txt = (mapping(0x1000, "[heap]", 3 << 20) + mapping(0x10000, "", 100 << 10) + mapping(0x20000, "", 2 << 10)
           + mapping(0x30000, "", 8) + mapping(0x40000, "[stack]", 132) + mapping(0x50000, "/usr/lib/libc.so.6", 0))
    p = tmp_path / "smaps"
    p.write_text(txt)
    a = HB.anon_regions(str(p))
    K = 1024
    assert a == dict(heap=(3 << 20) * K, stack=132 * K, big=(100 << 10) * K, mid=(2 << 10) * K, small=8 * K, n_big=1)


def test_malloc_arena_env(monkeypatch):
    monkeypatch.delenv(HB.ARENA_ENV, raising=False)
    assert HB.apply_malloc_env() is None
    monkeypatch.setenv(HB.ARENA_ENV, "8")
    monkeypatch.delenv(HB.MMAP_ENV, raising=False)
    assert HB.apply_malloc_env() in ({"arena_max": 8}, None)  # None only without glibc


# ---------------------------------------------------------------------------------------------- the host_cap record
def spilled_tier(n_entries=5, cap_units=200):
    """A HostTier (4 shards, 5 state units) holding n_entries spilled 960-token entries of distinct sessions."""
    from merlin.serving.qwen3_8_flash_next.service.tests import test_host_tier as T

    al, tr, host, io = T.setup(cap_units=cap_units)
    for k in range(n_entries):
        t = T.toks(1000, 100 + k)
        r = T.req(al, 1000, rid=k)
        e = tr.insert(r.blocks, t, 960, k + 1, t[958:960], step=k + 1)
        al.release(r)
        tr.evict(e)
    assert len(host.entries) == n_entries
    return tr, host, io


class RecEng:
    def __init__(self):
        self.caps = []

    def host_set_cap(self, units):
        self.caps.append(units)


def test_apply_host_cap_drops_down_to_the_cap_and_raises_it():
    from types import SimpleNamespace

    tr, host, io = spilled_tier()
    used = list(host.used)
    assert max(used) == 5 * (8 + 5)  # 30 blocks over 4 shards (8, 8, 7, 7) + one state per entry and shard
    sched = SimpleNamespace(tries=[tr], eng=RecEng(), host_layout=dict(cap_units=200, reserve_units=300,
                                                                       state_units=5, unit_bytes=RAW))
    r = HB.apply_host_cap(sched, 30)
    # LRU: the three oldest entries go, their blocks and states freed on the host; two (26 units) fit in 30
    assert r == dict(cap_units=30, drops=3) and len(host.entries) == 2 and max(host.used) == 26
    assert host.cap_units == 30 and sched.eng.caps == [30] and sched.host_layout["cap_units"] == 30
    assert sum(len(c[2]) for c in io.calls if c[0] == "free") == 3 and len(io.states) == 2
    assert HB.apply_host_cap(sched, 300) == dict(cap_units=300, drops=0) and host.cap_units == 300
    with pytest.raises(ValueError, match="outside"):
        HB.apply_host_cap(sched, 301)
    with pytest.raises(ValueError, match="outside"):
        HB.apply_host_cap(sched, 5)
    off = SimpleNamespace(tries=[], eng=None, host_layout=None)
    assert HB.apply_host_cap(off, 30) is None  # a pool without a tier ignores the record


def test_prefill_pool_applies_the_host_cap_record_on_every_rank():
    """The record through the prefill pool's parser and scheduler (fake engine, host tier on, 2 ranks): every rank's
    HostTier and engine store take the cap; a cap below what the tier holds drops entries first, identically."""
    import json
    from dataclasses import replace

    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.protocol import join_records
    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles, make_engine

    pre, _ = fake_pool_profiles(tp=1, dp=2, kv_shards=1, prefill_blocks=129)
    pre = replace(pre, host_kv_bytes=400 * UNIT_BYTES)
    ranks = []
    for r in range(2):
        eng, ecfg = make_engine(pre, "prefill", r, 2, log=lambda *a: None)
        sched = PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=pre.max_num_seqs,
                                   max_batch_tokens=pre.max_batch_tokens, exporter=lambda *a, **k: None, rank=r)
        ranks.append((sched, eng))
    assert ranks[0][0].host_layout["cap_units"] == 400
    rec = json.dumps(dict(op="host_cap", rid=0, cap_units=250), separators=(",", ":")).encode()
    recs = parse_pd_records(join_records([rec]))
    for sched, eng in ranks:
        sched.apply(recs)
        assert sched.host_layout["cap_units"] == 250 and eng.host_cap == 250
        assert all(tr.host.cap_units == 250 for tr in sched.tries)
        assert eng.calls[-1]["op"] == "host_set_cap"


def test_host_tier_holds_restored_entries_until_released():
    """Async restores (plan 62): with hold_restores an entry restored this step is never a victim (its fill reads
    the host later in the step) and the spill's worst case counts it, until release_restores."""
    tr, host, io = spilled_tier(n_entries=3, cap_units=40)
    host.hold_restores = True
    oldest = min(host.entries, key=lambda he: he.last_used)
    host.touch(oldest, step=0)  # restored "this step", still the least recently used
    oldest.last_used = -1
    assert host.restoring == [oldest]
    assert host.victim() is not oldest and host.victim() is not None
    assert all(host.victim(keep=he) is not oldest for he in host.entries)
    host.release_restores()
    assert host.victim() is oldest and not host.restoring
