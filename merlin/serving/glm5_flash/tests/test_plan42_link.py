"""glm-agentx-uc-c32 plan 42 (step 2): one busy leader exchange drains a whole frame of the largest prompt.

The production pieces in one process: frontend.Replica.send (the asyncio writer the router writes every frame with,
never draining) on a socketpair whose router end link.router_link tuned, the kernel, and worker.Leader.events(
idle=False) over link.LeaderLink (a busy exchange: one recv(0)). The frontend's event loop runs only between two
exchanges, so an exchange reads exactly what the kernel held for the router when it began (the drain law without the
served frontend's concurrent refill, which can only add to it):
- the kernel holds a whole worst-case frame (a 1,048,576-token context at 5 B per pickled id) for the router at the
  8 MiB grant, the leader end's SO_RCVBUF untouched, and not at the kernel default;
- a frame of the corpus's largest prompt (990,016 tokens at ~3.15 B per id) takes one exchange at 8 MiB and many at
  the default, the worst-case frame one, and a backlog of three largest frames (more than 8 MiB) two;
- the counters: the leader's (bytes per busy exchange, exchanges per frame, end offsets) through its report to the
  frontend's LinkTx, matched by end offset with the send times (age at read and at application, per kind), with the
  wave gate's held adds, a cancel of one and the closed link's stop; their cost per exchange;
- the multi-process P/D service on the CPU stub: /state replicas[i].link after a session, beside the keys the
  evaluator reads (active_requests, spec).
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time

import pytest

from merlin.serving.glm5_flash.service import link, worker
from merlin.serving.glm5_flash.service import settings as S

CMAX = S.PROFILES["AGENTX_UC_C32"].cmax  # 1,048,576: the served max_context
CORPUS_MAX = 990_016  # the corpus builder's input cap (its largest request: 989,824 tokens)


def ids_like_code(n: int) -> list[int]:
    """n token ids that pickle to ~3.15 B each (every 50th below 256: 2 B, every 12th from 65,536: 5 B, the rest 3 B),
    at the top of the 2.9-3.1 B per token measured on the corpus's code-heavy text."""
    return [i % 256 if i % 50 == 0 else 65536 + (i * 7919) % 89000 if i % 12 == 1 else 256 + (i * 104729) % 65280
            for i in range(n)]


def worst_ids(n: int) -> list[int]:
    return [65536 + (i * 7919) % 89000 for i in range(n)]  # every id 5 B pickled


def granted_8mib() -> int:
    """What Linux grants for an 8 MiB router end: twice the asked 4 MiB, capped at twice net.core.wmem_max."""
    try:
        wmem_max = int(open("/proc/sys/net/core/wmem_max").read())
    except OSError:
        return link.LINK_SNDBUF
    return min(link.LINK_SNDBUF, 2 * wmem_max)


class _Svc:
    stopping = False
    prof = S.PROFILES["AGENTX_UC_C32"]

    def __init__(self):
        self.msgs = []

    def on_message(self, rep, msg):
        self.msgs.append(msg)


class _Sched:
    """The Leader's view of a scheduler (these tests apply no event): continuous (no wave gate) or a wave of 2."""

    def __init__(self, continuous=True):
        self.continuous = continuous

    def wave_capacity(self):
        return 2

    def idle(self):
        return not self.continuous


async def _link(want: int, continuous=True):
    """(frontend replica, leader) over a fresh socketpair, the router end tuned by link.router_link(want) as
    frontend.Replica.spawn does (the leader in this process: the socket's fd instead of the inherited one)."""
    from merlin.serving.glm5_flash.service import frontend

    fsock, lsock = socket.socketpair()
    rep = frontend.Replica(_Svc(), 0, 1)
    rep.tx = link.router_link(fsock, lsock, CMAX, want)
    rep.sock = fsock
    await rep.start_link()
    lead = worker.Leader(link.LeaderLink(lsock.detach()), _Sched(continuous), lambda *a: None)
    return rep, lead


async def _refill(rep) -> None:
    """Let the frontend's transport move what it holds into the kernel buffer the exchange emptied."""
    tr = rep.writer.transport
    before = tr.get_write_buffer_size()
    for _ in range(1000):
        if before == 0 or tr.get_write_buffer_size() < before:
            return
        await asyncio.sleep(0)
    raise AssertionError("the transport did not refill the kernel buffer")


async def _exchanges(rep, lead, n_msgs: int, limit: int = 2000):
    """Busy exchanges (each followed by its step's after_events) until n_msgs messages arrived -> (messages, count)."""
    got, xs = [], 0
    while len(got) < n_msgs:
        assert xs < limit, (xs, len(got))
        got += lead.events(idle=False)
        lead.after_events([])
        xs += 1
        await _refill(rep)
    return got, xs


async def _close(rep, lead) -> None:
    rep.svc.stopping = True
    rep.writer.close()
    lead.link.sock.close()
    await asyncio.sleep(0)


async def _until(cond, what: str) -> None:
    for _ in range(10000):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError(what)


# ---------------------------------------------------------------------------------------------- the buffer
def test_max_frame_bounds_every_prompt_frame():
    msg = ("pd_import", 2 ** 31 - 1, worst_ids(CMAX - 1), 1, True, tuple(range(12)), {"arena": 1, "offset": 1 << 40})
    n = len(link.frame(msg))
    assert n <= link.max_frame(CMAX) < n + 8192


@pytest.mark.parametrize("want", [0, link.LINK_SNDBUF], ids=["default", "8MiB"])
def test_kernel_holds_a_whole_worst_case_frame_only_at_8mib(want):
    """Writes into the router end with nobody reading, until the kernel refuses: the bytes it holds for the router
    (AF_UNIX stream: queued on the leader under the router's SO_SNDBUF alone; the leader's SO_RCVBUF stays at the
    default)."""
    fsock, lsock = socket.socketpair()
    rcvbuf = lsock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    tx = link.router_link(fsock, lsock, CMAX, want)
    fsock.setblocking(False)
    held, chunk = 0, b"\0" * 65536
    try:
        while True:
            held += fsock.send(chunk)
    except BlockingIOError:
        pass
    finally:
        fsock.close()
        lsock.close()
    assert tx.leader_bufs["rcvbuf"] == rcvbuf and tx.max_frame == link.max_frame(CMAX)
    print(f"router SO_SNDBUF {tx.sndbuf} B: the kernel held {held} B; one worst-case frame {tx.max_frame} B")
    if want:
        assert tx.sndbuf == granted_8mib()
        if tx.sndbuf < link.LINK_SNDBUF:
            pytest.skip(f"net.core.wmem_max grants only {tx.sndbuf} B")
        assert not tx.short and held >= tx.max_frame
    else:
        assert tx.short and held < tx.max_frame


def test_router_link_reports_a_short_grant():
    """A kernel that grants less (wmem_max below 4 MiB): router_link never fails, LinkTx.short flags it."""
    fsock, lsock = socket.socketpair()
    try:
        tx = link.router_link(fsock, lsock, CMAX, want=0)
        assert tx.short and tx.sndbuf < tx.max_frame and tx.want == 0
        tx = link.router_link(fsock, lsock, 1000, want=0)  # (a short context's frames fit the default)
        assert not tx.short
    finally:
        fsock.close()
        lsock.close()


# ---------------------------------------------------------------------------------------------- the drain
CASES = {"largest": (ids_like_code, CORPUS_MAX, 1), "worst": (worst_ids, CMAX - 1, 1),
         "three_largest": (ids_like_code, CORPUS_MAX, 3)}  # (ids, prompt tokens, frames)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("want", [0, link.LINK_SNDBUF], ids=["default", "8MiB"])
def test_busy_exchanges_per_frame(case, want):
    pytest.importorskip("aiohttp")
    make, n_tok, n_frames = CASES[case]
    prompts = [make(n_tok)] * n_frames
    msgs = [("add", 100 + k, ids, 300, True, len(ids) - 3, "salt") for k, ids in enumerate(prompts)]
    sizes = [len(link.frame(m)) for m in msgs]

    async def go():
        rep, lead = await _link(want)
        if want and rep.tx.sndbuf < link.LINK_SNDBUF:
            pytest.skip(f"net.core.wmem_max grants only {rep.tx.sndbuf} B")
        for m in msgs:
            rep.send(m)
        got, xs = await _exchanges(rep, lead, len(msgs))
        rep.tx.report(lead.lm.report())
        state = rep.tx.state()
        await _close(rep, lead)
        return got, xs, state

    got, xs, st = asyncio.run(go())
    assert [g[1] for g in got] == [m[1] for m in msgs] and all(g[2] == m[2] for g, m in zip(got, msgs))
    lead_tot = st["leader"]
    print(f"{case} at SO_SNDBUF {st['sndbuf']}: frames {sizes} B ({sizes[0] / len(prompts[0]):.2f} B/token), "
          f"{xs} busy exchanges, read per exchange {st['read_bytes']}, exchanges per frame {st['exchanges_per_frame']}")
    assert st["frames_sent"] == len(msgs) and st["bytes_sent"] == sum(sizes) == lead_tot["bytes"]
    assert lead_tot["busy"] == lead_tot["exchanges"] == xs and st["read_bytes"]["n"] == lead_tot["busy_read"] == xs
    assert st["exchanges_per_frame"]["n"] == len(msgs) and st["unmatched"] == 0
    assert st["age_ms_by_kind"]["add"]["n"] == len(msgs) and st["age_ms"]["max"] >= st["read_age_ms"]["max"] >= 0
    if want:
        assert 3.0e6 < sizes[0] < 5.3e6 and st["tx_backlog"]["max"] == 0  # (the kernel took every frame at its write)
        if case == "three_largest":  # more than the kernel holds: the third frame's tail waits for the next exchange
            assert sum(sizes) > link.LINK_SNDBUF and xs == 2 and lead_tot["busy_partial"] == 1
            assert st["exchanges_per_frame"]["max"] == 2 and st["exchanges_per_frame"]["p50"] == 1
        else:  # one exchange reads the whole frame
            assert xs == 1 and st["read_bytes"]["max"] == sizes[0] and lead_tot["busy_partial"] == 0
            assert st["exchanges_per_frame"]["max"] == 1
    else:  # the default buffer: about one buffer per exchange
        assert xs >= sum(sizes) // 500_000 and st["read_bytes"]["max"] < 600_000
        assert st["exchanges_per_frame"]["max"] >= sizes[0] // 500_000 and lead_tot["busy_partial"] >= xs - len(msgs)
        assert st["tx_backlog"]["max"] > 0 if len(msgs) > 1 else st["tx_backlog"]["max"] == 0


# ---------------------------------------------------------------------------------------------- the counters
def test_frames_of_one_chunk_held_adds_cancel_and_stop():
    """Small frames (several per recv chunk) through the wave gate: a held add's record waits for its release, a held
    add cancelled is never applied (its cancel is), and the closed link's stop carries no record. Ages are matched by
    end offset and kept per kind."""
    pytest.importorskip("aiohttp")

    async def go():
        rep, lead = await _link(link.LINK_SNDBUF, continuous=False)
        lm = lead.lm
        rep.send(("add", 1, list(range(1000, 1100)), 4, True))
        assert lead.events(idle=False) == [] and len(lead.held) == 1 and list(lm.held) == [1]
        lead.after_events([])
        assert lm.frames == [] and lm.batch == []
        rep.send(("cancel", 1))
        assert lead.events(idle=False) == [] and not lead.held and lm.held == {}
        lead.after_events([])
        assert len(lm.frames) == 1
        await _until(lambda: ("freed", [1]) in rep.svc.msgs, "the held add's cancel is answered at once")
        for rid in (2, 3):
            rep.send(("add", rid, list(range(2000, 2100)), 4, True))
        ev = lead.events(idle=False)  # two frames in one chunk; the wave of two is released at once
        assert [m[1] for m in ev] == [2, 3] and lm.held == {}
        lead.after_events([])
        assert len(lm.frames) == 3 and [f[1] for f in lm.frames] == [1, 1, 1]
        rep.tx.report(lead.lm.report())
        st = rep.tx.state()
        rep.svc.stopping = True
        rep.writer.close()  # the closed link's stop: no record, nothing applied
        for _ in range(1000):
            ev = lead.events(idle=False)
            if ev:
                break
            await asyncio.sleep(0)
        assert ev == [("stop",)]
        lead.after_events([])
        st_after = lead.lm.report()
        lead.link.sock.close()
        return st, st_after

    st, st_after = asyncio.run(go())
    assert {k: v["n"] for k, v in st["age_ms_by_kind"].items()} == {"add": 2, "cancel": 1}
    assert st["frames_sent"] == 4 and st["unmatched"] == 0 and st["leader"]["frames"] == 4
    assert st["exchanges_per_frame"] == dict(n=3, p50=1, p90=1, max=1)
    assert st_after["frames"] == [] and st_after["read"] == []


def test_meter_spans_count_exchanges_across_partial_frames():
    """LinkMeter alone, fed like LeaderLink.recv: a frame whose bytes arrive over three exchanges spans 3, the
    frames completed in a later chunk start where the previous one ended."""
    fb = link.FrameBuffer(ends=True)
    lm = link.LinkMeter(fb)
    a, b, c = (link.frame(("pd_export", k, {"x": bytes(4000)})) for k in (1, 2, 3))
    stream = a + b + c
    cuts = [0, 1500, 3000, len(a) + 100, len(stream)]  # a over 3 exchanges, then b and c in the 4th

    for lo, hi in zip(cuts, cuts[1:]):
        lm.begin(True)
        lm.chunk(hi - lo)
        if fb.feed(stream[lo:hi]):
            lm.decoded()
        lm.end()
        for m in [("pd_export",)] * len(lm.recs):
            lm.take(m)
        lm.applied()
    rep = lm.report()
    assert [f[0] for f in rep["frames"]] == [len(a), len(a) + len(b), len(stream)]
    assert [f[1] for f in rep["frames"]] == [3, 2, 1]
    assert rep["read"] == [1500, 1500, len(a) + 100 - 3000, len(stream) - len(a) - 100]
    assert rep["totals"]["busy_partial"] == 3 and rep["totals"]["frames"] == 3


def test_counter_cost_per_exchange():
    """The always-on counters cost microseconds per busy exchange (no data) and per small frame (a few per step)."""
    pytest.importorskip("aiohttp")

    async def go():
        rep, lead = await _link(link.LINK_SNDBUF)
        n = 20000

        def loop(k):
            t = time.perf_counter()
            for _ in range(k):
                lead.events(idle=False)
                lead.after_events([])
            return (time.perf_counter() - t) / k

        lm = lead.lm
        off, on = [], []
        for _ in range(3):  # interleaved: without and with the meter
            lead.lm = None
            off.append(loop(n))
            lead.lm = lm
            on.append(loop(n))
        t = time.perf_counter()
        k = 2000
        for i in range(k):
            lm.begin(True)
            lm.chunk(100)
            lm.recs.append((i, 1, 0.0))
            lm.take(("pd_export", i))
            lm.end()
            lm.applied()
        per_frame = (time.perf_counter() - t) / k
        lm.report()
        await _close(rep, lead)
        return min(off), min(on), per_frame

    off, on, per_frame = asyncio.run(go())
    print(f"busy exchange without data: {off * 1e6:.2f} us without the meter, {on * 1e6:.2f} us with it; "
          f"meter work per exchange with one frame {per_frame * 1e6:.2f} us")
    assert on - off < 50e-6 and per_frame < 50e-6


# ---------------------------------------------------------------------------------------------- the service
def test_service_state_reports_the_link_counters(tmp_path, monkeypatch, caplog):
    """The P/D service on the CPU stub (worker processes, the real link): one start-up line per link with the granted
    sizes; after a 3-turn session /state carries replicas[i].link for both pools (the 8 MiB grant, frames read in one
    exchange, ages per kind matching the router's counts) beside active_requests and spec, the only keys the
    evaluator reads from /state."""
    from test_pd_runtime import PD, _drained, _generate, _service, _session

    caplog.set_level(logging.INFO, logger="merlin.serving.glm5_flash.service")
    turns = _session(seed=2, n1=7000)

    async def scenario(svc):
        st0 = json.loads((await svc.h_state(None)).body)
        for ids, safe in turns:
            await _generate(svc, ids, 9, safe, "sess")
        assert await _drained(svc)
        t0 = time.monotonic()  # (a pool's last link report rides its next stats message: the idle transition's)
        while any(r.tx.leader.get("bytes") != r.tx.bytes for r in svc.replicas) and time.monotonic() - t0 < 30:
            await asyncio.sleep(0.05)
        return st0, json.loads((await svc.h_state(None)).body)

    code, out = _service(PD, tmp_path, monkeypatch, scenario)
    assert code == 0, code
    st0, st = out["result"]
    assert st["active_requests"] == 0 and set(st["spec"]) >= {"verify_steps", "committed_tokens", "drafted_tokens"}
    P, D = (r["link"] for r in st["replicas"])
    assert all("link" in r for r in st0["replicas"])
    c = st["pd"]["counters"]
    for lk in (P, D):
        assert lk["sndbuf"] == granted_8mib() and lk["max_frame"] == link.max_frame(CMAX)
        assert lk["unmatched"] == 0 and lk["leader"]["bytes"] == lk["bytes_sent"]
        # (a ~40 KB frame is queued as two skbs: a busy exchange may read the first before the writer queues the next)
        assert lk["exchanges_per_frame"]["p50"] == 1 and lk["exchanges_per_frame"]["max"] <= 2
        assert lk["age_ms"]["p50"] >= lk["read_age_ms"]["p50"] >= 0 and lk["tx_backlog"]["max"] == 0
    assert P["frames_sent"] == c["requests"] + c["exports"] and D["frames_sent"] == c["imports"]
    assert {k: v["n"] for k, v in P["age_ms_by_kind"].items()} == {"add": c["requests"], "pd_export": c["exports"]}
    assert {k: v["n"] for k, v in D["age_ms_by_kind"].items()} == {"pd_import": c["imports"]}
    lines = [r.getMessage() for r in caplog.records if " link: " in r.getMessage()]
    assert [ln.split(" link: ")[0] for ln in lines] == ["replica 0", "replica 1"]  # once per link, at spawn
    assert all(f"SO_SNDBUF {granted_8mib()} B granted" in ln for ln in lines)
    assert not any("smaller than one frame" in r.getMessage() for r in caplog.records)
