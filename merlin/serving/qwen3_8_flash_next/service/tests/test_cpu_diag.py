"""cpu_diag (FLASHNEXT_CPU_DIAG=1): off by default; on, every process writes cumulative CPU / thread / GC / timer
rows and sampled stacks, and the instrumented service paths fill their timers (the real supervisor, router and
serve loops over the P/D stub ranks)."""

import functools
import gc
import json
import threading
import time

import pytest

from merlin.serving.qwen3_8_flash_next.service import cpu_diag


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(cpu_diag, "_DIAG", None)
    yield
    d = cpu_diag._DIAG
    if d is not None:
        d.close()
        d.thread.join(5)
        if d._gc_cb in gc.callbacks:
            gc.callbacks.remove(d._gc_cb)


def test_off_by_default(tmp_path, fresh):
    assert cpu_diag.start(tmp_path, "p", env={}) is None
    assert cpu_diag.get() is None
    assert not (tmp_path / cpu_diag.DIR).exists()
    assert cpu_diag.start(tmp_path, "p", env={cpu_diag.ENV: "0"}) is None


def busy_worker(stop):
    x = 0
    while not stop.is_set():
        x += sum(range(2000))


def test_rows_threads_gc_timers_and_stacks(tmp_path, fresh):
    env = {cpu_diag.ENV: "1", cpu_diag.PERIOD_ENV: "0.2", cpu_diag.STACK_HZ_ENV: "50", cpu_diag.STACK_S_ENV: "1",
           cpu_diag.STACK_PROCS_ENV: "all"}
    d = cpu_diag.start(tmp_path, "p", env=env)
    assert d is not None and cpu_diag.get() is d and cpu_diag.start(tmp_path, "p", env=env) is d
    stop = threading.Event()
    th = threading.Thread(target=busy_worker, args=(stop,), name="busy-one")
    th.start()
    for i in range(5):
        d.add("x.step", 0.002 * i)
        d.count("x.bytes", 100)
    gc.collect()
    time.sleep(1.6)
    stop.set()
    th.join()
    time.sleep(0.5)
    d.close()
    d.thread.join(5)
    rows = [json.loads(x) for x in (tmp_path / cpu_diag.DIR / "p.jsonl").read_text().splitlines()]
    assert len(rows) >= 5
    last = rows[-1]
    assert last["proc"] == "p" and last["cpu"]["user_s"] > 0
    assert last["timers"]["x.step"][:2] == [5, pytest.approx(0.02)] and last["counters"]["x.bytes"] == 500
    assert sum(last["timers"]["x.step"][3:]) == 5
    assert last["gc"][2][0] >= 1 and last["gc"][2][1] > 0
    busy = max((t["user_s"] + t["sys_s"] for r in rows for t in r["threads"] if t["name"] == "busy-one"), default=0)
    assert busy > 0.3, rows[len(rows) // 2]["threads"]
    stacks = [json.loads(x) for x in (tmp_path / cpu_diag.DIR / "p.stacks.jsonl").read_text().splitlines()]
    seen = {}
    for s in stacks:
        for k, v in s["stacks"].items():
            seen[k] = seen.get(k, 0) + v
    assert any(k.startswith("busy-one;") and "busy_worker" in k for k in seen), list(seen)[:5]
    assert not any(k.startswith("cpu-diag;") for k in seen)
    summ = cpu_diag.summarize(tmp_path / cpu_diag.DIR)["p"]
    assert summ["cores"] > 0.2 and any(name == "busy-one" for _, name, _ in summ["threads"]), summ
    assert any(len(r["threads"]) < r["n_threads"] for r in rows[1:])  # rows after the first list changed threads only


def test_gc_rows_count_what_each_generation_frees(tmp_path, fresh):
    """Plan 116 (item 1): per generation, the collections, their pauses and what they freed (gc.callbacks' collected
    and uncollectable; freeing = the collections that freed any object; max = the most one freed) in every row (gc,
    gc_freed), per process over a window in summarize()'s gc rows and summed per pool in gc_pools (main --gc)."""
    path = tmp_path / cpu_diag.DIR
    path.mkdir()
    d = cpu_diag.Diag(path, "decode_r0", stack_hz=0.0)
    d._write("decode_r0.jsonl", d.sample())
    for gen, collected, unc in [(0, 0, 0), (0, 3, 0), (0, 0, 0), (2, 10, 1), (1, 0, 0), (0, 2, 0)]:
        d._gc_cb("start", dict(generation=gen))
        d._gc_cb("stop", dict(generation=gen, collected=collected, uncollectable=unc))
    d._gc_cb("stop", dict(generation=0, collected=99, uncollectable=0))  # a stop without its start: not counted
    row = d.sample()
    assert [g[0] for g in row["gc"]] == [4, 1, 1] and all(sum(g[3:]) == g[0] for g in row["gc"])
    assert row["gc_freed"] == [dict(collected=5, uncollectable=0, freeing=2, max=3),
                               dict(collected=0, uncollectable=0, freeing=0, max=0),
                               dict(collected=10, uncollectable=1, freeing=1, max=10)]
    time.sleep(0.05)
    d._write("decode_r0.jsonl", row)
    e = cpu_diag.Diag(path, "decode_r1", stack_hz=0.0)  # a second decode rank, and a prefill rank
    e._write("decode_r1.jsonl", e.sample())
    d2 = cpu_diag.Diag(path, "prefill0_r0", stack_hz=0.0)
    d2._write("prefill0_r0.jsonl", d2.sample())
    for x in (e, d2):
        x._gc_cb("start", dict(generation=0))
        x._gc_cb("stop", dict(generation=0, collected=7, uncollectable=0))
    time.sleep(0.05)
    e._write("decode_r1.jsonl", e.sample())
    d2._write("prefill0_r0.jsonl", d2.sample())
    summ = cpu_diag.summarize(path)
    g0, g1, g2 = summ["decode_r0"]["gc"]
    assert (g0["gen"], g0["n"], g0["collected"], g0["uncollectable"], g0["freeing"]) == (0, 4, 5, 0, 2), g0
    assert g0["per_collection"] == 1.25 and g0["max_collected_run"] == 3 and g0["mean_ms"] is not None, g0
    assert (g1["n"], g1["collected"], g1["per_collection"]) == (1, 0, 0.0) and g2["uncollectable"] == 1, (g1, g2)
    assert summ["decode_r0"]["gc_s_per_s"] >= 0 and g0["pause_s"] >= 0
    pools = cpu_diag.gc_pools(summ)
    assert set(pools) == {"decode", "prefill0"}
    dg = pools["decode"][0]
    assert (dg["ranks"], dg["n"], dg["collected"], dg["freeing"], dg["max_collected_run"]) == (2, 5, 12, 3, 7), dg
    assert dg["per_collection"] == 2.4 and pools["prefill0"][0]["collected"] == 7 and pools["decode"][2]["n"] == 1
    # rows written before plan 116 (no gc_freed): the pauses still summarize, the object counts are None
    rows = [dict(d.sample(), proc="supervisor") for _ in range(2)]
    rows[1]["t"] = rows[0]["t"] + 1.0
    for r in rows:
        r.pop("gc_freed")
    (path / "supervisor.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sg = cpu_diag.summarize(path)["supervisor"]["gc"][0]
    assert sg["n"] == 0 and sg["collected"] is None and sg["per_collection"] is None
    assert cpu_diag.gc_pools(cpu_diag.summarize(path))["supervisor"][0]["collected"] is None


def test_gc_counts_follow_real_collections(tmp_path, fresh):
    """The process's real collections through gc.callbacks: cyclic garbage freed by a full collection is counted in
    generation 2 (collected >= the cycles dropped), a young collection with no garbage counts as one that freed
    nothing; main --gc prints the per-pool and per-process GC rows."""
    import contextlib
    import io

    path = tmp_path / cpu_diag.DIR
    path.mkdir()
    d = cpu_diag.Diag(path, "p_r0", stack_hz=0.0)
    gc.callbacks.append(d._gc_cb)
    was = gc.isenabled()
    gc.disable()
    try:
        gc.collect()
        before = d.sample()
        a = None
        for _ in range(1000):
            a = []
            a.append(a)  # a self-referencing list: garbage that only the collector frees once dropped
        del a
        gc.collect()
        mid = d.sample()
        assert mid["gc_freed"][2]["collected"] - before["gc_freed"][2]["collected"] >= 1000, mid["gc_freed"]
        assert mid["gc_freed"][2]["freeing"] == before["gc_freed"][2]["freeing"] + 1
        keep = [[] for _ in range(100)]  # reachable: a young collection now frees nothing
        gc.collect(0)
        after = d.sample()
        assert keep and after["gc"][0][0] == mid["gc"][0][0] + 1
        assert after["gc_freed"][0]["collected"] == mid["gc_freed"][0]["collected"], after["gc_freed"]
    finally:
        gc.callbacks.remove(d._gc_cb)
        if was:
            gc.enable()
    d._write("p_r0.jsonl", before)
    time.sleep(0.01)
    d._write("p_r0.jsonl", dict(after, t=time.time()))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cpu_diag.main([str(path), "--gc"])
    out = json.loads(buf.getvalue())
    assert set(out) == {"pools", "procs"} and out["pools"]["p"][2]["collected"] >= 1000, out
    assert out["procs"]["p_r0"][2]["n"] == 1 and out["procs"]["p_r0"][0]["n"] == 1, out


def test_served_paths_fill_their_timers(tmp_path, fresh):
    from merlin.serving.qwen3_8_flash_next.service import lifecycle
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_service import Service, prompt_of

    svc = Service(tmp_path, options=dict(arena_units=48, lookahead=True),
                  env={cpu_diag.ENV: "1", cpu_diag.PERIOD_ENV: "0.5", cpu_diag.STACK_HZ_ENV: "20",
                       cpu_diag.STACK_S_ENV: "2", "FLASHNEXT_PD_ANNOUNCE": "prefilled",
                       "FLASHNEXT_PD_GC_SYNC": "2,3"})
    try:
        svc.wait_ready()
        for i in range(3):
            toks, reason = svc.generate(f"r{i}", prompt_of(i, 300), 8)
            assert len(toks) == 8 and reason == "length"
        time.sleep(3.0)
    finally:
        assert svc.stop() == lifecycle.EXIT_OK, svc.output()[-3000:]
    out = tmp_path / "logs" / "service" / cpu_diag.DIR
    names = {p.name for p in out.glob("*.jsonl")}
    assert "supervisor.jsonl" in names and "prefill0_r0.jsonl" in names and "decode_r0.jsonl" in names, names

    def last(proc):
        return json.loads((out / f"{proc}.jsonl").read_text().splitlines()[-1])

    sup = last("supervisor")["timers"]
    for k in ("router.loads", "router.hash", "router.place", "router.put", "loop.lag"):
        assert sup.get(k, [0])[0] >= 1, (k, sorted(sup))
    assert any(k.startswith("loop.leader_msg.") for k in sup), sorted(sup)
    pre = last("prefill0_r0")
    for k in ("exchange.drain", "exchange.header", "serve.exchange", "serve.step", "serve.gc", "serve.iter",
              "serve.stats_build", "serve.stats_put"):
        assert pre["timers"].get(k, [0])[0] >= 1, (k, sorted(pre["timers"]))
    assert pre["counters"].get("exchange.records", 0) >= 1 and pre["counters"].get("exchange.bytes", 0) > 0
    follower = last("prefill0_r1")
    assert follower["timers"]["exchange.parse"][0] >= 1 and "exchange.drain" not in follower["timers"]
    dec = last("decode_r0")["timers"]
    assert dec.get("serve.gc", [0])[0] >= 1 and dec.get("exchange.parse", [0])[0] >= 1, sorted(dec)
    assert (out / "supervisor.stacks.jsonl").exists() and (out / "prefill0_r0.stacks.jsonl").exists()
    assert not (out / "prefill0_r2.stacks.jsonl").exists()  # default: the supervisor and ranks 0 and 1 only
    summ = cpu_diag.summarize(out)
    assert set(summ) >= {"supervisor", "prefill0_r0", "decode_r0"}
    # plan 116: every rank's rows say what its collections freed, per generation (warm_rank's full collection, then
    # SyncGc's: FLASHNEXT_PD_GC_SYNC); a generation's collections that freed something are some of its collections
    for proc in ("prefill0_r0", "prefill0_r1", "decode_r0", "decode_r3"):
        row = last(proc)
        assert [set(g) for g in row["gc_freed"]] == [{"collected", "uncollectable", "freeing", "max"}] * 3, row
        n = [g[0] for g in row["gc"]]
        assert sum(n) >= 1 and all(f["freeing"] <= k for f, k in zip(row["gc_freed"], n)), (proc, row["gc"])
    g0 = summ["decode_r0"]["gc"][0]
    assert g0["gen"] == 0 and g0["collected"] is not None and g0["uncollectable"] is not None, g0
    assert set(cpu_diag.gc_pools(summ)) >= {"supervisor", "prefill0", "prefill1", "decode"}


@pytest.mark.parametrize("hdr_np", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_exchange_timers_keep_the_inbox_counts(reader, hdr_np, tmp_path, fresh):
    """With the timers on, RecordExchange's leader drain is still plan 97's box (poll, or FLASHNEXT_INBOX_READER's
    reader thread buffer): the records come back parsed in order, the box notes every exchange as it does without the
    timers (ops, exchange wall, parse; the step-trace fields), and the drain, join, broadcasts and parse fill theirs;
    the same with plan 121's numpy header view (hdr_np)."""
    import queue

    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.replica import RecordExchange

    d = cpu_diag.start(tmp_path, "p", env={cpu_diag.ENV: "1", cpu_diag.STACK_HZ_ENV: "0"})
    assert d is not None
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        q = queue.Queue()
        exch = RecordExchange(True, q, parse=parse_pd_records, reader=reader, hdr_np=hdr_np)
        assert exch.box.reader is reader and (exch.hdr is not None) is hdr_np
        recs = [dict(op="new", rid=1, prompt=[1, 2, 3]), dict(op="export", rid=1, c0=0, offset=0, nbytes=64),
                dict(op="cancel", rid=1)]
        for r in recs:
            q.put(json.dumps(r).encode())
        got, t0 = [], time.monotonic()
        while len(got) < 3 and time.monotonic() - t0 < 10:
            got += exch.exchange(True)
        assert got == recs
        row = exch.box.take_trace()
        assert row["inbox_n"] == 3 and row["inbox_ops"] == {"new": 1, "export": 1, "cancel": 1}, row
        assert row["inbox_parse_ms"] is not None and row["inbox_x_ms"] >= row["inbox_parse_ms"], row
        assert exch.exchange(False) == []  # no record: the box still notes the exchange (no parse)
        row = exch.box.take_trace()
        assert row["inbox_drains"] == 1 and row["inbox_x_ms"] is not None and row["inbox_parse_ms"] is None, row
        st = exch.box.stats()
        assert st["mode"] == ("reader" if reader else "poll") and st["records"] == 3, st
        assert st["ops"] == {"new": 1, "export": 1, "cancel": 1} and st["exchange_s"] >= st["parse_s"], st
    finally:
        dist.destroy_process_group()
    tm, ct = d.timers, d.counters
    assert tm["exchange.drain"][0] == 1 and tm["exchange.drain_idle"][0] >= 1, sorted(tm)
    for k in ("exchange.join", "exchange.header", "exchange.payload", "exchange.parse"):
        assert tm[k][0] >= 1, (k, sorted(tm))
    assert ct["exchange.records"] == ct["exchange.parsed"] == 3 and ct["exchange.bytes"] > 0, ct


def test_record_hashes_ride_the_diag_copies(tmp_path, fresh, monkeypatch):
    """Plan 108 (integration): plan 105's record_hashes changes the frontend's chat-record put and the
    router's on_frontend, and FLASHNEXT_CPU_DIAG times both on copies of their own (the frontend's diag branch; the
    router's timers around its parse, hashing, placement and put). With the timers on, the frontend puts the chat
    record with its block hashes ("ph", the last field) exactly as without them, and the router places each record
    with them, forwards the prefill pool the record with ph and announces the decode pool today's bytes, exactly as
    without the timers; chat.* and router.* fill. With record_hashes off the bytes are today's either way."""
    import asyncio
    import random

    from merlin.serving.qwen3_8_flash_next.service.frontend import block_hashes
    from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
    from merlin.serving.qwen3_8_flash_next.service.protocol import append_ph, chat_record, strip_ph, validate_chat
    from merlin.serving.qwen3_8_flash_next.service.tests import test_pd_runtime as TP
    from merlin.serving.qwen3_8_flash_next.service.tests.test_frontend import CHAT, Tok, Writer, frontend

    ids = list(range(2000, 2000 + 32 * 70 + 5))  # 70 whole blocks

    def chat_put(flag):
        """The bytes the frontend puts into its replica inbox for one chat request, and today's record bytes."""
        async def run():
            fe = frontend(tmp_path)
            fe.record_hashes = flag == "1"  # the deployment's record_hashes
            fe.ready, fe.detok_tok = True, Tok()
            chat = validate_chat(dict(CHAT), PROFILES["X"])
            monkeypatch.setattr(fe, "_tokenize", lambda body: (chat, list(ids), block_hashes(ids)))
            task = asyncio.ensure_future(fe._chat(asyncio.StreamReader(), Writer(), b"{}", {"x-correlation-id": "c"},
                                                  0.0))
            while not (fe.inboxes[0] or fe.inboxes[1]):
                await asyncio.sleep(0)
            k = 0 if fe.inboxes[0] else 1
            raw = fe.inboxes[k][0]
            rec = json.loads(raw)
            fe.on_leader(k, "tokens", [(rec["rid"], [7], "length")], 1.0)
            await task
            return raw, chat_record(rec["rid"], rec["request_id"], ids, rec["max_new"], chat, "c")

        return asyncio.run(run())

    rng = random.Random(108)
    sessions = [TP.prompt_of(100 + i, rng.choice([700, 1500, 3000])) for i in range(4)]
    recs = []
    for rid in range(30):  # session turns (prefix extensions) with and without keys, and unrelated prompts
        i = rng.randrange(4)
        if rng.random() < 0.7:
            sessions[i] = sessions[i] + TP.prompt_of(1000 + rid, rng.randint(1, 400))
            p, aff = sessions[i], (f"s{i}" if rng.random() < 0.7 else None)
        else:
            p, aff = TP.prompt_of(3000 + rid, rng.randint(1, 2500)), None
        recs.append(dict(op="new", rid=rid, request_id=f"r{rid}", prompt=p, max_new=3, ignore_eos=True, eos=TP.EOS,
                         temperature=0.0, top_k=20, top_p=1.0, seed=None, affinity=aff))

    def route(flag):
        """The router's placement of `recs` (nothing runs) and the bytes it forwards to each pool."""
        h = TP.Harness(prefill_blocks=193)
        h.record_hashes = flag == "1"  # the deployment's record_hashes, as the frontend's
        try:
            sent = {p.name: [] for p in h.pools}
            for p in h.pools:
                p.put = sent[p.name].append
            for rec in recs:
                raw = json.dumps(rec).encode()
                h.router.inbox.put(append_ph(raw, block_hashes(rec["prompt"])) if flag == "1" else raw)
            R = h.router
            return dict(place=[(rid, x.pool, x.route) for rid, x in sorted(R.reqs.items())],
                        hints=list(R.hints.items()), sticky=list(R.sticky.items()), counters=dict(R.counters),
                        sent=sent)
        finally:
            h.close()

    off = {f: (chat_put(f), route(f)) for f in ("0", "1")}  # the timers off (the `fresh` fixture)
    d = cpu_diag.start(tmp_path, "p", env={cpu_diag.ENV: "1", cpu_diag.STACK_HZ_ENV: "0"})
    assert d is not None and cpu_diag.get() is d
    on = {f: (chat_put(f), route(f)) for f in ("0", "1")}
    for f in ("0", "1"):
        for runs in (off, on):
            (raw, want), _ = runs[f]
            if f == "1":
                assert raw == append_ph(want, block_hashes(ids)) and strip_ph(raw) == want
            else:
                assert raw == want and b'"ph"' not in raw
        assert on[f][1] == off[f][1], f  # placement, hints, sticky map, counters and every forwarded byte
    pl = on["1"][1]
    assert pl["sent"]["decode"] == on["0"][1]["sent"]["decode"] and len(pl["sent"]["decode"]) == len(recs)
    for name in ("prefill0", "prefill1"):
        assert [strip_ph(r) for r in pl["sent"][name]] == on["0"][1]["sent"][name]
    tm = d.timers
    assert tm["chat.record"][0] == tm["chat.put"][0] == 2, sorted(tm)  # one chat request per flag value
    for k in ("router.loads", "router.hash", "router.place", "router.put"):
        assert tm[k][0] == 2 * len(recs), (k, tm[k])


@pytest.mark.parametrize("hdr_np", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_exchange_parse_is_timed_once_per_field(reader, hdr_np, tmp_path, fresh):
    """Plan 108 (integration): three timers see the record parse of a P/D rank's exchange, each under its own key
    and each once per exchange that parses: plan 105's sched.boundary["parse_s"] (pd_rank.timed_parse; the prefill step
    trace's parse_ms), FLASHNEXT_CPU_DIAG's exchange.parse (RecordExchange._exchange_diag) and plan 97's inbox
    (inbox_parse_ms, stats parse_s). The parse runs once per exchange, with the timers off and on, in poll and reader
    mode, with and without plan 121's numpy header view (hdr_np), and the parsed records are json's (with plan 105's
    msgspec parse when msgspec is importable)."""
    import collections
    import importlib.util
    import queue
    from types import SimpleNamespace

    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service import pd_rank as RK
    from merlin.serving.qwen3_8_flash_next.service.replica import RecordExchange

    class Counted(dict):  # counts the writes of each key: a field timed twice per parse would be written twice
        def __init__(self, **kw):
            super().__init__(**kw)
            self.sets = collections.Counter()

        def __setitem__(self, k, v):
            self.sets[k] += 1
            super().__setitem__(k, v)

    inner = (RK.pd_record_parser("prefill", True) if importlib.util.find_spec("msgspec")
             else RK.parse_pd_records)
    recs = [dict(op="new", rid=1, prompt=list(range(100, 200)), ph=[-(2 ** 63 - 1), 2 ** 63 - 1, 0]),
            dict(op="export", rid=1, c0=0, offset=0, nbytes=64), dict(op="cancel", rid=1)]

    def run(exch_parse, sched, calls):
        q = queue.Queue()
        exch = RecordExchange(True, q, parse=exch_parse, reader=reader, hdr_np=hdr_np)
        assert (exch.hdr is not None) is hdr_np
        got, rows = [], []
        for r in recs:
            q.put(json.dumps(r).encode())
            t0 = time.monotonic()
            n = len(calls)
            while len(calls) == n and time.monotonic() - t0 < 10:  # one parse per record (the reader may lag)
                got += exch.exchange(True)
            rows.append(exch.box.take_trace())
        assert exch.exchange(False) == [] and len(calls) == len(recs)  # an empty exchange parses nothing
        rows.append(exch.box.take_trace())
        return got, rows, exch.box.stats()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        out = {}
        for diag in (False, True):
            if diag:
                d = cpu_diag.start(tmp_path, "p", env={cpu_diag.ENV: "1", cpu_diag.STACK_HZ_ENV: "0"})
                assert d is not None
            calls = []
            sched = SimpleNamespace(boundary=Counted(parse_s=0.0))

            def parse(payload, _calls=calls):
                _calls.append(len(payload))
                return inner(payload)

            out[diag] = run(RK.timed_parse(parse, sched), sched, calls)
            got, rows, st = out[diag]
            assert got == recs, (diag, got)
            assert sched.boundary.sets["parse_s"] == len(calls) == len(recs), (diag, sched.boundary.sets, calls)
            assert sched.boundary["parse_s"] > 0
            assert [r["inbox_parse_ms"] is not None for r in rows] == [True] * len(recs) + [False], rows
            assert st["ops"] == {"new": 1, "export": 1, "cancel": 1}, st
        tm = cpu_diag.get().timers
        assert tm["exchange.parse"][0] == len(recs), tm["exchange.parse"]  # the parsing exchanges with the timers on
    finally:
        dist.destroy_process_group()


# ------------------------------------------------------------------ plan 121 step 0b: collective stamps (Diag.sync)
X_COLS = ["k", "in", "h0", "h1", "p0", "p1", "out", "bytes", "idle"]
A_COLS = ["k", "in", "c0", "c1", "out", "flags"]


def test_sync_stamps_are_written_per_period_and_read_back(tmp_path, fresh):
    """Diag.sync keeps each collective call's stamps with its index per kind; the diag thread writes them to
    cpu_diag/sync/<proc>.jsonl as integer microseconds after the line's base (each period, and once more when the
    diagnostics close), and load_sync reads them back to the microsecond. The counter rows' readers (summarize, a
    glob of cpu_diag/*.jsonl) never see the sync lines."""
    d = cpu_diag.start(tmp_path, "pool_r1", env={cpu_diag.ENV: "1", cpu_diag.STACK_HZ_ENV: "0",
                                                 cpu_diag.PERIOD_ENV: "0.2", cpu_diag.SYNC_ENV: "1"})
    assert d is not None and d.sync_on
    m = time.monotonic()
    xs = [(m + 1e-3 * i, m + 1e-3 * i + 2e-4, m + 1e-3 * i + 7e-4, None, None, m + 1e-3 * i + 9e-4, 0, i % 2)
          for i in range(3)]
    xs.append((m + 0.01, m + 0.0102, m + 0.0105, m + 0.0106, m + 0.0111, m + 0.012, 4096, 0))
    as_ = [(m + 0.02 + i, m + 0.0201 + i, m + 0.0251 + i, m + 0.0252 + i, 3) for i in range(2)]
    for row in xs:
        d.sync("x", *row)
    for row in as_:
        d.sync("a", *row)
    time.sleep(0.8)  # a period writes the first line
    as_.append((m + 5, m + 5.001, m + 5.002, m + 5.003, 3))
    d.sync("a", *as_[-1])  # written when the diagnostics close
    d.close()
    d.thread.join(5)
    out = tmp_path / cpu_diag.DIR
    lines = [json.loads(x) for x in (out / cpu_diag.SYNC_DIR / "pool_r1.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["cols"] == dict(x=X_COLS, a=A_COLS) and lines[1]["cols"] == dict(a=A_COLS)
    assert [r[0] for r in lines[0]["x"]] == [0, 1, 2, 3] and [r[0] for r in lines[0]["a"]] == [0, 1]
    assert [r[0] for r in lines[1]["a"]] == [2] and "x" not in lines[1]
    assert all(type(v) is int for r in lines[0]["x"] for v in r if v is not None) and lines[0]["x"][0][4] is None
    got = cpu_diag.load_sync(out)["pool_r1"]
    for kind, rows in (("x", xs), ("a", as_)):
        assert sorted(got[kind]) == list(range(len(rows)))
        ns = cpu_diag.SYNC_STAMPS[kind]
        for k, row in enumerate(rows):
            for a, b in zip(got[kind][k][:ns], row[:ns]):
                assert (a is None and b is None) or abs(a - b) <= 1.5e-6, (kind, k, a, b)
            assert got[kind][k][ns:] == row[ns:] and len(got[kind][k]) == len(row)
    assert abs(got["off"] - (time.time() - time.monotonic())) < 1.0
    assert set(cpu_diag.summarize(out)) == {"pool_r1"} and {p.name for p in out.glob("*.jsonl")} == {"pool_r1.jsonl"}


@pytest.mark.parametrize("sync", [None, "0"])
def test_sync_stamps_are_off_by_default(tmp_path, fresh, sync):
    env = {cpu_diag.ENV: "1", cpu_diag.STACK_HZ_ENV: "0"} | ({cpu_diag.SYNC_ENV: sync} if sync is not None else {})
    d = cpu_diag.start(tmp_path, "p", env=env)
    assert d is not None and not d.sync_on
    d.sync("x", 1.0, 1.0, 1.0, None, None, 1.0, 0, 0)
    assert d.take_sync() == {} and not (tmp_path / cpu_diag.DIR / cpu_diag.SYNC_DIR).exists()


def _sync_files(path, procs: dict) -> None:
    """procs: proc -> {kind: [stamp rows]} written as Diag.sync would (one line per proc)."""
    (path / cpu_diag.SYNC_DIR).mkdir(parents=True, exist_ok=True)
    for proc, kinds in procs.items():
        d = cpu_diag.Diag(path, proc)
        for kind, rows in kinds.items():
            for r in rows:
                d.sync(kind, *r)
        d.write_sync()


def test_sync_summary_splits_arrival_skew_from_the_rest(tmp_path):
    """Synthetic 4-rank pools with known waits. Pool p: two agrees (rank 3 arrives 10 ms after the others and every
    rank ends 1 ms after it; then no skew, 2 ms each), a header broadcast whose root arrives 8 ms late, and an idle
    exchange (left out unless idle=True). Pool q: a header broadcast where rank 2 arrives 6 ms late and rank 3 (its
    child under the lowest-bit tree) waits for it: the pool bound (0.819) is above the lowest-bit tree's (0.723), and
    the root's and the highest-bit tree's are 0."""
    T = 1000.0
    ms = 1e-3

    def agree(arrive, end):
        return (arrive - 0.5 * ms, arrive, end, end + 0.1 * ms, 3)

    def hdr(arrive, end, idle=0):
        return (arrive - 0.2 * ms, arrive, end, None, None, end + 0.05 * ms, 0, idle)

    p = {f"p_r{r}": dict(a=[agree(T + (10 * ms if r == 3 else 0.0), T + 11 * ms), agree(T + 1, T + 1 + 2 * ms)],
                         x=[hdr(T + 2 + (8 * ms if r == 0 else 0.0), T + 2 + (8.2 * ms if r == 0 else 9 * ms)),
                            hdr(T + 3 + (5 * ms if r == 0 else 0.0), T + 3 + 5.1 * ms, idle=1)])
         for r in range(4)}
    q_end = {0: 0.3, 1: 0.5, 2: 6.5, 3: 7.0}
    q = {f"q_r{r}": dict(x=[hdr(T + (6 * ms if r == 2 else 0.0), T + q_end[r] * ms)]) for r in range(4)}
    _sync_files(tmp_path, {**p, **q})
    s = cpu_diag.sync_summary(tmp_path)
    assert set(s) == {"p", "q"} and s["p"]["ranks"] == [0, 1, 2, 3] and s["p"]["calls"] == dict(x=1, a=2)
    assert s["p"]["idle_calls"] == 1 and s["q"]["idle_calls"] == 0
    assert cpu_diag.sync_summary(tmp_path, idle=True)["p"]["header"]["calls"] == 2
    near = functools.partial(pytest.approx, abs=2e-3)
    ag = s["p"]["agree"]
    assert ag["calls"] == 2 and ag["wait_ms"] == near(5.25) and ag["skew_ms"] == near(3.75)
    assert ag["after_ms"] == near(1.5) and ag["skew_share"] == near(30 / 42)
    assert ag["spread_ms"] == near(5.0) and ag["crit_after_ms"] == near(1.5)
    assert ag["leader"] == near(dict(w_ms=6.5, skew_ms=5.0, after_ms=1.5, pre_ms=0.5))
    assert ag["followers"]["w_ms"] == near(29 / 6) and ag["followers"]["skew_ms"] == near(20 / 6)
    assert [r for r, *_ in ag["per_rank"]] == [0, 1, 2, 3] and [x for _, *x in ag["per_rank"]] == [
        near([6.5, 5.0, 1.5]), near([6.5, 5.0, 1.5]), near([6.5, 5.0, 1.5]), near([1.5, 0.0, 1.5])]
    assert "root_share" not in ag
    hp = s["p"]["header"]
    assert hp["calls"] == 1 and hp["wait_ms"] == near(6.8) and hp["skew_share"] == near(24 / 27.2)
    assert hp["root_share"] == hp["tree_low_share"] == hp["tree_high_share"] == hp["skew_share"]
    assert s["p"]["payload"] == dict(calls=0) and s["p"]["exchange_ms"] == near(7.05)
    hq = s["q"]["header"]
    assert hq["skew_share"] == near(6.8 / 8.3) and hq["tree_low_share"] == near(6 / 8.3)
    assert hq["root_share"] == 0.0 and hq["tree_high_share"] == 0.0 and s["q"]["calls"] == dict(x=1, a=0)
    t0 = T + 0.5 + (time.time() - time.monotonic())  # unix: only the second agree's entry is after it
    assert cpu_diag.sync_summary(tmp_path, t0=t0)["p"]["agree"]["calls"] == 1


def test_sync_stamps_align_over_a_3_rank_world(tmp_path):
    """Three spawn processes on one gloo world with FLASHNEXT_CPU_DIAG on: 12 steps of one exchange (a record on odd
    steps) and one agree each; at step k rank k % 3 starts its exchange 0.1 s late and rank (k + 1) % 3 its agree.
    Every rank parses the same records and agrees the same flags; every call of every rank is stamped in order (the
    payload phase only with a payload); and the stamps are causal across the processes (one host clock), which also
    checks the call alignment: no rank's all_reduce ends before every rank started it, no follower has the header or
    the payload before the root started sending it. sync_summary sees the injected lateness as skew."""
    from . import exch_world as W

    steps, late = 12, 0.1
    delays = [({k % 3: late}, {(k + 1) % 3: late}) for k in range(steps)]
    res = W.run_sync_world(str(tmp_path / "store"), str(tmp_path), 3, steps, delays)
    want = [[dict(op="cancel", rid=k)] if k % 2 else [] for k in range(steps)]
    for r in range(3):
        assert res[r]["got"] == want and res[r]["agreed"] == [[1, 0, 1]] * steps and res[r]["diag_errors"] == 0
    out = tmp_path / cpu_diag.DIR
    data = cpu_diag.load_sync(out)
    assert set(data) == {"pool_r0", "pool_r1", "pool_r2"}
    for r in range(3):
        x, a = data[f"pool_r{r}"]["x"], data[f"pool_r{r}"]["a"]
        assert sorted(x) == list(range(steps)) and sorted(a) == list(range(steps))
        for k in range(steps):
            i, h0, h1, p0, p1, o, n, idle = x[k]
            assert i <= h0 <= h1 <= o and (n > 0) is (k % 2 == 1) and idle == 0, (r, k, x[k])
            assert (p0 is None and p1 is None) if not n else h1 <= p0 <= p1 <= o, (r, k, x[k])
            i, c0, c1, o, nf = a[k]
            assert i <= c0 <= c1 <= o and nf == 3, (r, k, a[k])
    for k in range(steps):
        rows = [data[f"pool_r{r}"]["a"][k] for r in range(3)]
        assert min(row[2] for row in rows) >= max(row[1] for row in rows), (k, rows)
        root = data["pool_r0"]["x"][k]
        for r in (1, 2):
            row = data[f"pool_r{r}"]["x"][k]
            assert row[2] >= root[1] and (row[4] >= root[3] if k % 2 else True), (k, r, row, root)
    s = cpu_diag.sync_summary(out)["pool"]
    assert s["ranks"] == [0, 1, 2] and s["calls"] == dict(x=steps, a=steps)
    assert s["header"]["calls"] == steps and s["payload"]["calls"] == steps // 2
    ag, hd = s["agree"], s["header"]
    assert ag["spread_ms"] >= 0.6e3 * late and ag["skew_share"] > 0.5, ag
    assert hd["skew_share"] >= hd["tree_low_share"] >= hd["root_share"] > 0.2, hd


@pytest.mark.parametrize("ring", [False, True])
def test_served_collectives_are_stamped_and_aligned(tmp_path, fresh, ring):
    """The P/D stub service in E2E9's loops (async hand-off: export2's agree; prefilled announce; decode and prefill
    lookahead; the inbox reader; plan 121's header view) with FLASHNEXT_CPU_DIAG on: every rank of every pool writes
    its collective stamps, sync_summary aligns each pool's exchanges (and the prefill pools' agrees) over its four
    ranks (the busy ones; idle_calls counts the idle leader's), the aligned calls are causal, and the counter rows'
    summary is unchanged by the sync directory. The same through plan 121's ring (FLASHNEXT_SHM_RING=exchange,agree:
    the header phase is the ring's publish or wait, and no payload goes through Gloo)."""
    from concurrent.futures import ThreadPoolExecutor

    from merlin.serving.qwen3_8_flash_next.service import lifecycle
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import pd_expected
    from merlin.serving.qwen3_8_flash_next.service.tests.test_pd_service import Service, prompt_of

    svc = Service(tmp_path, options=dict(arena_units=48, lookahead=True),
                  env={cpu_diag.ENV: "1", cpu_diag.SYNC_ENV: "1", cpu_diag.PERIOD_ENV: "0.5", cpu_diag.STACK_HZ_ENV: "0",
                       "FLASHNEXT_PD_ASYNC_HANDOFF": "1", "FLASHNEXT_PD_ANNOUNCE": "prefilled",
                       "FLASHNEXT_PD_GC_SYNC": "2,3", "FLASHNEXT_INBOX_READER": "1",
                       "FLASHNEXT_EXCH_HDR_NP": "1", "FLASHNEXT_SHM_RING": "exchange,agree" if ring else "0"})
    try:
        svc.wait_ready()
        reqs = [(f"y{i}", prompt_of(60 + i, 1200), 8) for i in range(8)]  # concurrent: both prefill pools get some
        with ThreadPoolExecutor(len(reqs)) as ex:
            outs = list(ex.map(lambda a: svc.generate(*a), reqs))
        assert [o[0] for o in outs] == [pd_expected(p, m) for _, p, m in reqs]
        time.sleep(2.0)  # the ranks' next sync lines
    finally:
        assert svc.stop() == lifecycle.EXIT_OK, svc.output()[-3000:]
    out = tmp_path / "logs" / "service" / cpu_diag.DIR
    s = cpu_diag.sync_summary(out)
    assert set(s) == {"prefill0", "prefill1", "decode"}, sorted(s)
    data = cpu_diag.load_sync(out)
    for pool, v in s.items():
        assert v["ranks"] == [0, 1, 2, 3] and v["calls"]["x"] > 0 and v["header"]["calls"] == v["calls"]["x"], v
        assert (v["payload"]["calls"] > 0) is not ring, (pool, v)
        assert (v["calls"]["a"] > 0) is (pool != "decode"), (pool, v["calls"])
        rows = {r: data[f"{pool}_r{r}"] for r in range(4)}
        for kind in ("x", "a"):
            ks = set.intersection(*(set(rows[r][kind]) for r in range(4)))
            assert len(ks) == v["calls"][kind] + (v["idle_calls"] if kind == "x" else 0)
            for k in ks:
                if kind == "a":
                    assert min(rows[r]["a"][k][2] for r in range(4)) >= max(rows[r]["a"][k][1] for r in range(4))
                else:
                    assert all(rows[r]["x"][k][2] >= rows[0]["x"][k][1] for r in (1, 2, 3)), (pool, k)
    assert not any(".sync" in p or "sync" == p for p in cpu_diag.summarize(out)), sorted(cpu_diag.summarize(out))
