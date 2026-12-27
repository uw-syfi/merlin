"""Scheduler + paged KV + prefix cache + host tier against the CPU stub runner (no server, no tokenizer)."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.kvcache import chain_hashes
from merlin.serving.ergo.service.scheduler import Scheduler, make_scheduler
from merlin.serving.ergo.service.stub import ErgoStubRunner, expected

PAGE = 128


def run(sched: Scheduler, runner: ErgoStubRunner, max_steps: int = 100000) -> dict:
    outs: dict[int, list] = {}
    fins: dict[int, str] = {}
    for _ in range(max_steps):
        b = sched.schedule()
        if b is None:
            if not sched.waiting:
                break
            raise AssertionError("waiting requests but nothing schedulable")
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
            if fin:
                fins[rid] = fin
        for kv in sched.kv:
            kv.check()
    return dict(outs=outs, fins=fins)


def mk(prof: S.Profile, groups: int = 2):
    sched = Scheduler(prof, groups)
    runner = ErgoStubRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs)
    runner.prefill_s = runner.decode_s = 0.0
    return sched, runner


def prompts(n, seed=0, lo=1, hi=3000):
    rng = random.Random(seed)
    return [[rng.randrange(3, 30000) for _ in range(rng.randrange(lo, hi))] for _ in range(n)]


@pytest.mark.parametrize("mixed", [False, True])
def test_outputs_match_reference(mixed):
    prof = replace(S.PROFILES["STUB"], mixed=mixed, prefill_chunk=512)
    sched, runner = mk(prof)
    ps = prompts(12, seed=1)
    for i, p in enumerate(ps):
        sched.add(i, p, max_tokens=5 + i, ignore_eos=True)
    res = run(sched, runner)
    for i, p in enumerate(ps):
        assert res["outs"][i] == expected(p, 5 + i), i
        assert res["fins"][i] == "length"
    for kv in sched.kv:  # everything not cached went back to the pools
        assert kv.free_g() + len(kv.nodes) == kv.n_g


def test_prefix_reuse_multi_turn():
    prof = S.PROFILES["STUB"]
    sched, runner = mk(prof)
    rng = random.Random(7)
    base = [rng.randrange(3, 30000) for _ in range(1500)]
    hist = {0: list(base), 1: [5] + base[1:]}
    rid = 0
    for turn in range(4):
        for s in (0, 1):
            p = hist[s]
            sched.add(rid, p, max_tokens=7, ignore_eos=True)
            res = run(sched, runner)
            assert res["outs"][rid] == expected(p, 7)
            cached = sched.stats["cached_tokens"]
            rid += 1
            hist[s] = p + res["outs"][rid - 1] + [rng.randrange(3, 30000) for _ in range(300 + 50 * turn)]
    st = sched.state()
    hits = sum(k["hits"] for k in st["kv"])
    assert hits == 6, st  # every follow-up turn hit; the first turn of each session missed
    assert cached > 0


def test_salt_isolates():
    prof = S.PROFILES["STUB"]
    sched, runner = mk(prof)
    p = prompts(1, seed=3, lo=1000, hi=1001)[0]
    sched.add(0, p, 3, True)
    run(sched, runner)
    sched.add(1, p + [9, 9], 3, True, salt="other")
    run(sched, runner)
    assert sum(k["hits"] for k in sched.state()["kv"]) == 0
    sched.add(2, p + [9, 9], 3, True)
    res = run(sched, runner)
    assert sum(k["hits"] for k in sched.state()["kv"]) == 1
    assert res["outs"][2] == expected(p + [9, 9], 3)


def test_eviction_and_host_tier():
    """Small pools force eviction; the host tier brings evicted prefixes back bitwise."""
    prof = replace(S.PROFILES["STUB_SMALL"], max_context=16384, global_pages=40)
    sched, runner = mk(prof, groups=1)
    rng = random.Random(11)
    sessions = [[rng.randrange(3, 30000) for _ in range(1200 + 300 * i)] for i in range(4)]
    rid = 0
    for turn in range(3):
        for i in range(4):
            p = sessions[i]
            sched.add(rid, p, 4, True)
            res = run(sched, runner)
            assert res["outs"][rid] == expected(p, 4), (turn, i)
            sessions[i] = p + res["outs"][rid] + [rng.randrange(3, 30000) for _ in range(150)]
            rid += 1
    st = sched.state()["kv"][0]
    assert st["evictions"] > 0 and st["spills"] > 0 and st["fills"] > 0, st
    assert st["hits"] >= 4, st


def test_cancel_releases():
    prof = S.PROFILES["STUB"]
    sched, runner = mk(prof)
    for i, p in enumerate(prompts(6, seed=5)):
        sched.add(i, p, 50, True)
    for _ in range(5):
        b = sched.schedule()
        sched.complete(b, runner.step(b))
    for i in range(6):
        sched.cancel(i)
    assert sched.idle()
    for kv in sched.kv:
        kv.check()
        assert kv.free_g() + len(kv.nodes) == kv.n_g


def test_prompt_multiple_of_page():
    """A prompt of exactly k * 128 tokens inserts k pages (j150: the hash list was one page short -> IndexError)."""
    prof = S.PROFILES["STUB"]
    sched, runner = mk(prof)
    p = prompts(1, seed=9, lo=1024, hi=1025)[0]
    assert len(p) == 1024
    sched.add(0, p, 3, True)
    res = run(sched, runner)
    assert res["outs"][0] == expected(p, 3)
    sched.add(1, p + [7], 3, True)
    res = run(sched, runner)
    assert res["outs"][1] == expected(p + [7], 3)
    assert sum(k["hits"] for k in sched.state()["kv"]) == 1


def _env(name):
    return dict(item.split("=", 1) for item in filter(None, S.get(name).env.split(";")))


def test_device_profiles_env_and_options():
    """C1 and C32 parse cleanly and carry their best-path engine options and env vars."""
    for name in ("C1", "C32"):
        env = _env(name)
        assert env["ERGO_MOE_ONE_COPY"] == "1", name
        rows = [int(x) for x in env["ERGO_DECODE_ROWS"].split(",")]
        assert rows == sorted(rows), name
        opts = dict(o.split("=", 1) for o in S.get(name).engine_options.split(";"))
        assert opts["moe_decode"] == "nki" and opts["moe_prefill"] == "nki2", name
        assert opts["local_attn"] == ("fused" if name == "C1" else "nkiv"), name
    assert min(int(x) for x in _env("C32")["ERGO_DECODE_ROWS"].split(",")) >= 8


def test_c1_and_c32_profile_config():
    """C1 uses block=16, step pipelining, precomputed gates, and pipelined DSPARK; C32 uses block=1, FP8 KV, and
    batched DSPARK by default."""
    p1 = S.get("C1")
    o1 = dict(o.split("=", 1) for o in p1.engine_options.split(";"))
    assert o1["block"] == "16" and o1["local_attn"] == "fused"
    e1 = _env("C1")
    assert e1["ERGO_DECODE_ROWS"].split(",")[0] == "1" and e1["ERGO_DECODE_ATTN_ROWS"].split(",")[0] == "8"
    assert e1["ERGO_GATE_PRE"] == "1" and e1["ERGO_PIPELINE"] == "1"
    assert p1.dspark_n == 3 and p1.dspark_batch == 2 and p1.dspark_track_per_group == 1
    assert o1["block_rows"] == "32:2" and p1.global_pages == 1850
    assert p1.sp_prefill and p1.sp_resume_min == 1024
    assert e1["ERGO_DSPARK_WINDOW"] == "32768" and e1["ERGO_DSPARK_AHEAD"] == "1"
    assert e1["ERGO_DECODE_ROWS"].split(",")[1] == e1["ERGO_MOE_DECODE_MAX_ROWS"] == "32"
    assert e1["ERGO_MOE_DECODE_1PASS"] == "1" and e1["ERGO_CP_SHARED_S"] == "4"

    p32 = S.get("C32F8")
    o32 = dict(o.split("=", 1) for o in p32.engine_options.split(";"))
    assert o32["block"] == "1" and o32["local_attn"] == "torch" and o32["cp_prefill_flat"] == "2"
    e32 = _env("C32F8")
    assert e32.get("ERGO_PIPELINE", "0") == "0"
    assert e32["ERGO_CP_FLAT_PAGES"] == "64"
    assert e32["ERGO_WARMUP_TRANSITIONS"] == "1" and e32["ERGO_WARMUP_PAST_GATE"] == "1"
    assert p32.dspark_n == 3 and p32.dspark_batch == 1 and "ERGO_DSPARK_WINDOW" not in e32
    from merlin.serving.ergo.service.spec_batch import BatchSpecScheduler
    assert isinstance(make_scheduler(p32, 4, 64, 32, host_pages=8, max_seqs=8), BatchSpecScheduler)


def test_c32_dspark_batch_row_buckets(monkeypatch):
    """C32F8 (FP8 C32 with batched DSPARK): 16 / 32 decode row buckets, one-pass decode MoE, shared KV read,
    BF16 draft rings (no RING8), 3600 global pages; plain decode one override away (dspark_n=0 -> 3900 pages)."""
    env = _env("C32F8")
    assert env["ERGO_DECODE_ROWS"] == "8,16,32,64,256,1024" and "ERGO_DECODE_ATTN_ROWS" not in env
    assert env["ERGO_MOE_DECODE_1PASS"] == "1" and env["ERGO_MOE_DECODE_MAX_ROWS"] == "32"
    assert env["ERGO_CP_SHARED_S"] == "4" and "ERGO_CP_SHARED_LOOP" not in env
    assert "ERGO_DSPARK_RING8" not in env
    assert env["ERGO_MOE_ONE_COPY"] == "1"
    assert S.get("C32F8").global_pages == 3600 and S.PROFILES["C32F8"].global_pages == 3900
    monkeypatch.setenv("ERGO_PROFILE_OVERRIDES", "dspark_n=0")
    p = S.get("C32F8")
    env = _env("C32F8")
    assert p.global_pages == 3900 and env["ERGO_DECODE_ROWS"] == "8,64,256,1024"
    assert "ERGO_MOE_DECODE_1PASS" not in env and "ERGO_DSPARK_RING8" not in env and "ERGO_CP_SHARED_S" not in env
    assert type(make_scheduler(p, 4, 64, 32, host_pages=8, max_seqs=8)) is Scheduler


def test_state_reports_admission_waits():
    """state(): admission-wait percentiles (s from add to admission) and the oldest waiting request (C32 capacity)."""
    prof = replace(S.PROFILES["STUB"], max_seqs=1)
    sched, runner = mk(prof, groups=1)
    for i, p in enumerate(prompts(3, seed=11, lo=50, hi=100)):
        sched.add(i, p, 3, True)
    b = sched.schedule()
    st = sched.state()
    assert st["admit_wait"]["n"] == 1 and st["waiting"] == 2 and st["oldest_waiting_s"] >= 0
    sched.complete(b, runner.step(b))
    run(sched, runner)
    st = sched.state()
    assert st["admit_wait"]["n"] == 3 and st["admit_wait"]["max_s"] >= st["admit_wait"]["p50_s"] >= 0


def test_admit_skip_lets_small_requests_pass_a_blocked_one():
    """admit_skip_s: a prompt too long for the free KV no longer blocks smaller ones behind it, until it has waited
    admit_skip_s (then FIFO again); 0 = strict FIFO (today)."""
    import time as _t
    for skip, expect_small in ((0.0, False), (3600.0, True)):
        prof = replace(S.PROFILES["STUB"], global_pages=40, local_pages=64, max_seqs=4, admit_skip_s=skip,
                       prefix_cache=False, prefill_chunk=512)
        sched, runner = mk(prof, groups=1)
        big, small, huge = prompts(1, seed=1, lo=3000, hi=3001)[0], prompts(1, seed=2, lo=300, hi=301)[0], \
            prompts(1, seed=3, lo=3500, hi=3501)[0]
        sched.add(0, big, 4, True)     # ~24 of 40 pages
        sched.schedule()                # admitted
        sched.add(1, huge, 4, True)    # ~28 pages: does not fit next to rid 0
        sched.add(2, small, 4, True)   # 3 pages: fits
        sched.admit()
        assert (2 in [r.rid for rs in sched.running for r in rs]) == expect_small, skip
        assert 1 in [r.rid for r in sched.waiting]
    # aged: past admit_skip_s the blocked request is FIFO again
    prof = replace(prof, admit_skip_s=0.01)
    sched, runner = mk(prof, groups=1)
    sched.add(0, big, 4, True)
    sched.schedule()
    sched.add(1, huge, 4, True)
    _t.sleep(0.02)
    sched.add(2, small, 4, True)
    sched.admit()
    assert [r.rid for r in sched.waiting] == [1, 2]


def test_admit_hit_first_orders_cached_prefixes_first():
    """admit_hit_first: a waiting request whose prefix is cached is admitted before an older cold one (default off:
    FIFO); outputs stay exact."""
    base = prompts(1, seed=21, lo=900, hi=901)[0]
    cold = prompts(1, seed=22, lo=700, hi=701)[0]
    for hit_first in (False, True):
        prof = replace(S.PROFILES["STUB"], max_seqs=1, prefill_chunk=512, admit_hit_first=hit_first)
        sched, runner = mk(prof, groups=1)
        sched.add(0, base, 2, True)
        run(sched, runner)                       # base's prompt is now cached
        sched.add(1, cold, 2, True)              # older, cold
        sched.add(2, base + [5, 6, 7], 2, True)  # newer, reuses base's prefix
        b = sched.schedule()
        first = b.seqs[0].rid
        assert first == (2 if hit_first else 1), (hit_first, first)
        assert (sched.reqs[2].cached > 0) == hit_first
        outs = {}
        for rid, tok, _ in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
        for rid, toks in run(sched, runner)["outs"].items():
            outs.setdefault(rid, []).extend(toks)
        assert outs[2] == expected(base + [5, 6, 7], 2) and outs[1] == expected(cold, 2)


def test_c32_profile_gated_split():
    """C32F8 (FP8 C32 fallback) runs the FP8 gated KV split at 3900 global pages per rank (3600 with batched DSPARK)
    with a 24576-page host tier and capacity-aware SP scheduling."""
    from merlin.serving.ergo.neuron.engine import layout as LY
    p = S.get("C32F8")
    lay = LY.get(p.layout)
    assert p.layout == "v1cpsg8-c32" and S.PROFILES["C32F8"].global_pages == 3900 and p.global_pages == 3600
    assert lay.kv_split and lay.global_kv_dtype == "fp8"
    assert p.host_pages == 24576 and p.sp_oldest and p.admit_hit_first and p.admit_dedup and p.admit_skip_s == 600
    assert p.decode_target_ms == 600 and p.sp_resume_min == 2048 and p.admit_age_s == 0


def test_c32b8_is_the_e4m1_bundle():
    """j1030 / 55ed1fc: C32B8 preserves the 8-slot 6-bit E4M1 bundle = C32E4S (v1cpsg8-c32-e4m1-s2000, 10,400 pages,
    2,000 split pages/rank) + dspark_n=6 + block_rows=32:2 + pre_rowcoll=1."""
    from dataclasses import fields
    from merlin.serving.ergo.neuron.engine.runner import SHARDS_FOR
    from merlin.serving.ergo.service.spec_batch import BatchSpecScheduler

    a, f8 = S.PROFILES["C32B8"], S.PROFILES["C32F8"]
    p, env = S.get("C32B8"), _env("C32B8")
    assert p.layout == "v1cpsg8-c32-e4m1-s2000" and SHARDS_FOR[p.layout] == "v1-c32-e4m1-exact"
    assert p.global_pages == 10400 and a.global_pages == a.dspark_batch_global_pages == 10400
    assert p.dspark_n == 6 and p.dspark_batch == 1 and "ERGO_DSPARK_WINDOW" not in env
    eo = p.engine_options.split(";")
    f8_eo = f8.engine_options.split(";")
    assert eo[:len(f8_eo)] == f8_eo
    assert eo[len(f8_eo):] == ["block_rows=32:2", "pre_rowcoll=1"]
    assert env == _env("C32F8")
    diff = {x.name for x in fields(a) if getattr(a, x.name) != getattr(f8, x.name)}
    assert diff == {"name", "layout", "global_pages", "dspark_batch_global_pages", "dspark_n", "engine_options"}, diff
    assert isinstance(make_scheduler(p, 4, 64, 32, host_pages=8, max_seqs=8), BatchSpecScheduler)


def test_c32_is_the_c32s16_switch():
    """j1046 / fbdaee8 + #105: default C32 is s16mixk = C32S16 (16 slots/group, 256 local pages, 16 DP-local drafter
    slots/group, 6,943 global pages) + ERGO_KV_SLAB=1 + THP_MEM_ALLOC_ENABLE=1 + dspark_adaptive (n=3/n=6 mix) +
    ERGO_CP_SHARED_S=7 + ERGO_CP_FLAT_BANKS=2 + local_attn=nkiv, differing from C32S16 only in those fields."""
    from dataclasses import fields
    from merlin.serving.ergo.service.spec_batch import BatchSpecScheduler

    a, s16 = S.PROFILES["C32"], S.PROFILES["C32S16"]
    p, env = S.get("C32"), _env("C32")
    assert (p.layout, p.global_pages, p.max_seqs, p.local_pages, p.dspark_n, p.dspark_track_per_group) == (
        "v1cpsg8-c32-e4m1-s2000", 6943, 16, 256, 6, 16,
    )
    assert p.dspark_track_per_group >= p.max_seqs and env["ERGO_DSPARK_TRACK_PER_GROUP"] == "16"
    assert p.dspark_adaptive and env["ERGO_DSPARK_ADAPTIVE"] == "1"
    assert env["ERGO_KV_SLAB"] == "1" and env["THP_MEM_ALLOC_ENABLE"] == "1"
    assert env["ERGO_CP_SHARED_S"] == "7" and env["ERGO_CP_FLAT_BANKS"] == "2"
    opts = dict(o.split("=", 1) for o in p.engine_options.split(";"))
    s16_opts = dict(o.split("=", 1) for o in s16.engine_options.split(";"))
    assert opts["local_attn"] == "nkiv" and s16_opts["local_attn"] == "torch"
    assert {k: v for k, v in opts.items() if k != "local_attn"} == {k: v for k, v in s16_opts.items() if k != "local_attn"}
    e16 = _env("C32S16")
    assert {k: v for k, v in env.items() if k not in ("ERGO_KV_SLAB", "THP_MEM_ALLOC_ENABLE", "ERGO_DSPARK_ADAPTIVE",
                                                     "ERGO_CP_SHARED_S", "ERGO_CP_FLAT_BANKS")} == \
        {k: v for k, v in e16.items() if k != "ERGO_CP_SHARED_S"}
    diff = {x.name for x in fields(a) if getattr(a, x.name) != getattr(s16, x.name)}
    assert diff == {"name", "dspark_adaptive", "env", "dspark_batch_env", "engine_options"}, diff
    sched = make_scheduler(p, 4, 64, 32, host_pages=8, max_seqs=16)
    assert isinstance(sched, BatchSpecScheduler) and sched.adaptive


def test_decode_target_raises_decode_share():
    """decode_target_ms: from measured step times (note_step), enough decode steps per prefill step that a decoding
    request's time per token stays within the target; 0 = prefill_every (alternation)."""
    prof = replace(S.PROFILES["STUB"], prefill_chunk=512, max_seqs=4, decode_target_ms=0.0)
    sched = Scheduler(prof, 1)
    sched.note_step("prefill", 0.8)
    sched.note_step("decode", 0.18)
    assert sched._prefill_every() == 1
    sched.prof = replace(prof, decode_target_ms=400.0)
    assert sched._prefill_every() == 4          # ceil(0.8 / (0.4 - 0.18))
    sched.prof = replace(prof, decode_target_ms=150.0)
    assert sched._prefill_every() == 16         # target below one decode step: capped
    # end to end on the stub: a decoding request and a long prefill; decode steps between prefill steps = 4
    sched, runner = mk(replace(prof, decode_target_ms=400.0), groups=1)
    sched.note_step("prefill", 0.8)
    sched.note_step("decode", 0.18)
    a, b = prompts(1, seed=31, lo=200, hi=201)[0], prompts(1, seed=32, lo=4000, hi=4001)[0]
    sched.add(0, a, 40, True)
    while sched.reqs[0].prefilling:
        x = sched.schedule()
        sched.complete(x, runner.step(x))
    sched.add(1, b, 2, True)
    kinds = []
    for _ in range(20):
        x = sched.schedule()
        kinds.append(x.kind)
        sched.complete(x, runner.step(x))
    s = "".join("p" if k != "decode" else "d" for k in kinds)
    assert "pddddp" in s and "pdp" not in s, s


def test_admit_dedup_waits_for_the_inflight_prefill():
    """admit_dedup: a request whose prompt starts with the whole prompt of one still prefilling waits for it, then
    reuses its pages (default off: both prefill the same tokens); outputs stay exact."""
    p = prompts(1, seed=41, lo=6000, hi=6001)[0]
    for dedup in (False, True):
        prof = replace(S.PROFILES["STUB"], prefill_chunk=512, max_seqs=4, admit_dedup=dedup)
        sched, runner = mk(prof, groups=2)
        sched.add(0, p, 2, True)
        sched.add(1, p + [9, 9], 2, True)   # the same prompt + 2 tokens (a duplicate turn)
        res = run(sched, runner)
        assert res["outs"][0] == expected(p, 2) and res["outs"][1] == expected(p + [9, 9], 2)
        cached = sched.stats["cached_tokens"]
        assert (cached >= 5888) == dedup, (dedup, cached)
        assert (sched.stats.get("admit_dedup_waits", 0) > 0) == dedup


def test_admit_age_bounds_starvation():
    """admit_age_s: a cold request waiting longer than admit_age_s goes ahead of younger cached ones under
    admit_hit_first (default 0: hit order only)."""
    import time as _t
    base = prompts(1, seed=61, lo=900, hi=901)[0]
    cold = prompts(1, seed=62, lo=700, hi=701)[0]
    for age in (0.0, 0.01):
        prof = replace(S.PROFILES["STUB"], max_seqs=1, prefill_chunk=512, admit_hit_first=True, admit_age_s=age)
        sched, runner = mk(prof, groups=1)
        sched.add(0, base, 2, True)
        run(sched, runner)
        sched.add(1, cold, 2, True)               # older, cold
        _t.sleep(0.02)
        sched.add(2, base + [5, 6, 7], 2, True)   # newer, cached prefix
        b = sched.schedule()
        assert b.seqs[0].rid == (1 if age else 2), (age, b.seqs[0].rid)


def test_admit_age_keeps_hit_order():
    """admit_age_hits (default on, with admit_hit_first): when the cold and the cached request have both waited past
    admit_age_s, the cached one still goes first; off: the aged set is purely oldest first (j397's FIFO warm-up)."""
    import time as _t
    base = prompts(1, seed=61, lo=900, hi=901)[0]
    cold = prompts(1, seed=62, lo=700, hi=701)[0]
    for hits in (True, False):
        prof = replace(S.PROFILES["STUB"], max_seqs=1, prefill_chunk=512, admit_hit_first=True, admit_age_s=0.01,
                       admit_age_hits=hits)
        sched, runner = mk(prof, groups=1)
        sched.add(0, base, 2, True)
        run(sched, runner)
        sched.add(1, cold, 2, True)               # older, cold
        sched.add(2, base + [5, 6, 7], 2, True)   # newer, cached prefix
        _t.sleep(0.03)                            # both aged
        b = sched.schedule()
        assert b.seqs[0].rid == (2 if hits else 1), (hits, b.seqs[0].rid)


@pytest.mark.parametrize("cp", [1, 4])
def test_concurrent_miss_pins_cached_parent(cp):
    """Two requests with the same prompt prefix prefill concurrently in one group (a concurrent miss): the second's
    insert keeps the first's cached prefix pages and caches its own suffix below them. It pins those parents while
    it runs, so no refcount-1 page sits above a held page (KVGroup.check after every step) and evictable() never
    counts a page that cannot be evicted (j458: OutOfPages after admission)."""
    base = prompts(1, seed=81, lo=640, hi=641)[0]
    a, b = base + [7] * 200, base + [9] * 300
    groups = 1 if cp == 1 else 4
    prof = replace(S.PROFILES["STUB"], max_seqs=4, prefill_chunk=256, global_pages=64)
    sched = Scheduler(prof, groups, cp=cp)
    runner = ErgoStubRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs)
    runner.prefill_s = runner.decode_s = 0.0
    want = {}
    sched.add(0, a, 2, True)
    want[0] = expected(a, 2)
    for rid, p in enumerate(prompts(groups - 1, seed=82, lo=300, hi=301), start=1):  # one per other group
        sched.add(rid, p, 2, True)
        want[rid] = expected(p, 2)
    sched.add(9, b, 60, True)  # lands with request 0 (cold, ties -> group 0); still decoding after 0 released
    want[9] = expected(b, 60)
    r = run(sched, runner)
    assert r["outs"] == want
    assert sum(len(kv.nodes) for kv in sched.kv) >= 5 + 1 + 2  # base pages once + both suffixes


@pytest.mark.parametrize("cp", [1])  # (CP: tests/test_cp_stub.py - the plain stub's memory is per group)
def test_out_of_pages_preempts_not_crash(cp):
    """An allocation that fails for an admitted request (pages leaked under the scheduler's accounting) preempts the
    most recently admitted request and requeues it with its generated tokens: outputs stay exact, stats count it."""
    groups = 1 if cp == 1 else 4
    prof = replace(S.PROFILES["STUB"], max_seqs=4, prefill_chunk=256, global_pages=48)
    sched = Scheduler(prof, groups, cp=cp)
    runner = ErgoStubRunner(groups, prof.global_pages, prof.local_pages, prof.max_seqs)
    runner.prefill_s = runner.decode_s = 0.0
    ps = prompts(2 * groups, seed=91, lo=900, hi=1400)
    for rid, p in enumerate(ps):
        sched.add(rid, p, 300, True)
    outs = {}
    for _ in range(12):  # admitted, prefilling / decoding
        b = sched.schedule()
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
    gp = sched.kv[0].gpool
    stolen = []  # leak every free page behind the scheduler's back (an accounting bug's effect)
    for k, f in enumerate(gp.free):
        while f:
            q = f.pop()
            gp.ref[q] = 1
            stolen.append(q)
    for _ in range(100000):
        b = sched.schedule()
        if b is None:
            break
        for rid, tok, fin in sched.complete(b, runner.step(b)):
            outs.setdefault(rid, []).append(tok)
        if stolen and sched.stats.get("preempted", 0) >= 1:  # give the pages back once it preempted
            for q in stolen:
                gp.ref[q] = 0
                gp.free[gp.smap.key_of(q)].append(q)
            stolen = []
    assert sched.stats.get("preempted", 0) >= 1, sched.stats
    for rid, p in enumerate(ps):  # emitted before + after the preemption = the reference
        assert outs[rid] == expected(p, 300), rid
    assert sched.idle()


def test_prefill_seqs_per_group_caps_pieces():
    """prefill_seqs_per_group=1 (C32): no step carries two requests' prefill pieces in one group; outputs exact."""
    assert S.get("C32").prefill_seqs_per_group == 1 and S.PROFILES["STUB"].prefill_seqs_per_group == 0
    for cap in (0, 1):
        prof = replace(S.PROFILES["STUB"], max_seqs=4, prefill_chunk=512, prefill_seqs_per_group=cap)
        sched, runner = mk(prof, groups=1)
        ps = prompts(4, seed=93, lo=100, hi=300)  # short prompts: several fit one chunk
        for rid, p in enumerate(ps):
            sched.add(rid, p, 5, True)
        multi, outs = 0, {}
        while (b := sched.schedule()) is not None:
            pre = [s for s in b.seqs if s.n > 1 or not s.sample]
            multi += len({s.rid for s in pre}) > 1
            for rid, tok, fin in sched.complete(b, runner.step(b)):
                outs.setdefault(rid, []).append(tok)
        assert outs == {rid: expected(p, 5) for rid, p in enumerate(ps)}
        assert (multi > 0) if cap == 0 else (multi == 0), (cap, multi)


def test_frontend_absent_max_tokens_defaults_to_kv_span():
    """Upstream 907671e: when one group's KV span is below max_context (e.g. C32 v4 741,376 < 1,048,576), an absent
    max_tokens defaults to min(max_context, kv_tokens) - len(prompt) instead of returning 400, while an explicit
    max_tokens exceeding kv_tokens is still rejected with 400."""
    import asyncio
    from types import SimpleNamespace

    from merlin.serving.ergo.service.frontend import Service

    svc = object.__new__(Service)
    svc.ready, svc.stopping = True, False
    svc.prof = replace(S.PROFILES["STUB"], max_context=1_048_576, greedy_default=True)
    svc.replicas = [SimpleNamespace(info={"kv": {"global_pages": 4, "cp": 1}})]  # kv_tokens = 512
    svc.tok_pool = None
    submitted = []

    def fake_encode(chat, body):
        return list(range(body["_n"])), False

    def fake_submit(ids, max_tokens, ignore_eos, cache_salt):
        submitted.append((len(ids), max_tokens))
        return SimpleNamespace()

    async def fake_respond(request, req, chat, p, n_prompt, thinking):
        return SimpleNamespace(status=200, text="ok")

    svc._encode = fake_encode
    svc.submit = fake_submit
    svc._respond = fake_respond

    class FakeReq:
        def __init__(self, body):
            self._body = body

        async def json(self):
            return self._body

    async def run_cases():
        r_over = await svc._generate(FakeReq({"_n": 20, "max_completion_tokens": 700_000}), chat=True)
        r_def = await svc._generate(FakeReq({"_n": 20}), chat=True)
        r_small = await svc._generate(FakeReq({"_n": 20, "max_completion_tokens": 7}), chat=True)
        r_too_long = await svc._generate(FakeReq({"_n": 600}), chat=True)
        return r_over, r_def, r_small, r_too_long

    r_over, r_def, r_small, r_too_long = asyncio.run(run_cases())
    assert r_over.status == 400 and "kv capacity" in r_over.text.lower()
    assert r_def.status == 200 and r_small.status == 200
    assert r_too_long.status == 400 and "kv capacity" in r_too_long.text.lower() and "max_tokens" not in r_too_long.text
    assert submitted == [(20, 492), (20, 7)]


def test_c1_long_follow_up_prefills_over_all_groups():
    """C1 sp_resume_min=1024: a prefix-hit follow-up with >= 1024 uncached tokens runs SP prefill (one piece per DP
    group, helper rings filled by one lsync); a shorter one stays in its group. Outputs equal plain greedy."""
    from merlin.serving.ergo.dspark.stub import SpecStubRunner, expected
    prof = replace(S.get("C1"), global_pages=96, local_pages=64, host_pages=0, max_context=16384)
    base = prompts(1, seed=5, lo=4096, hi=4097)[0]
    tail = prompts(1, seed=6, lo=3000, hi=3001)[0]
    for uncached, sp in ((900, False), (3000, True)):
        runner = SpecStubRunner(4, 96, 64, prof.max_seqs, n=prof.dspark_n)
        cap = runner.kv_capacity()
        sched = make_scheduler(prof, 4, cap["global_pages"], cap["local_pages"], max_seqs=cap["max_seqs"], cp=cap["cp"])
        outs, groups = {}, []

        def drain(rid):
            while sched.reqs:
                b = sched.schedule()
                if b.kind == "prefill" and rid == 1:
                    groups.append(len({s.group for s in b.seqs}))
                for r, tok, _ in sched.complete(b, runner.step(b)):
                    outs.setdefault(r, []).append(tok)
        sched.add(0, base, 4, True)
        drain(0)
        sched.add(1, base + tail[:uncached], 6, True)
        drain(1)
        assert set(groups) == ({4} if sp else {1}), (uncached, groups)
        assert sched.stats.get("sp_resumes", 0) == int(sp)
        assert outs[1] == expected(base + tail[:uncached], 6)
        assert sched.out_l == [0] * 4
        for kv in sched.kv:
            kv.check()
