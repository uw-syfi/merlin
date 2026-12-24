"""glm-agentx-uc-c32 plan 42 step 3: the P/D prefill pool's late exchange (worker.Leader.late_events, worker.serve).

- LeaderLink's bounded read and pending bytes; Leader.late_events alone over a real link with a hand-made step
  history (time.perf_counter launches): no wait and an empty batch while the step key has too few steps or averages
  under the floor; otherwise the read at launch + LATE_FRAC x the key's average, never past the end of its shortest
  recent step minus the guard and fixed cost; the pending bytes only when their estimated cost still ends by then (a
  frame that would not stays for the next step's exchange, which reads it whole); the counters;
- worker.serve() of a one-rank prefill pool on the CPU stub (stub prefill steps of 400 or 300 ms, a gloo world of 1),
  the test as its frontend: an add that arrives mid-step is planned into the next step with the late exchange and
  into the one after without it (Profile.late_exchange off); a 3.1 MB add that arrives mid-step of a 300 ms step is
  left to the next step's exchange; 14 frames of 0.06-3.1 MB at random phases never make a collect start late (the
  stub's own step deadlines); and the residual the fail-safe cannot see, measured: a step that suddenly runs at half
  its key's history is held until 75% of the history (once, then a quarter of that, then never), counted in
  link.late.held;
- the multi-process P/D service on the stub (4-rank pools over gloo, 300 ms prefill steps), as served: every prefill
  rank runs both exchanges in lockstep (the stub's tokens, a clean stop), and /state's link block counts it.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import socket
import threading
import time
import types

import pytest

from merlin.serving.glm5_flash.service import link, pd_roles, worker
from merlin.serving.glm5_flash.service import settings as S

PROF = "AGENTX_UC_C32_PD_P"
CMAX = S.PROFILES[PROF].cmax
KEY_SHAPE = ("prefill", 2048, 32768)
perf = time.perf_counter


def ids_like_code(n: int, seed: int = 0) -> list[int]:
    return [(i + seed) % 256 if i % 50 == 0 else 65536 + (i * 7919 + seed) % 89000 if i % 12 == 1
            else 256 + (i * 104729 + seed) % 65280 for i in range(n)]


class _Sched:
    """The Leader's view of a continuous scheduler (no event is applied here)."""

    continuous = True
    stats = types.SimpleNamespace(decode_ctx_hist={}, spec_rows_hist={})
    waiting: list = []
    max_rows = 8

    def wave_capacity(self):
        return 8

    def idle(self):
        return False

    def n_admitted(self):
        return 0


def _lead(history_ms=(), avg_ms=None):
    """(router socket, leader over the other end, a prefill plan) with the plan's step key at `history_ms`."""
    fsock, lsock = socket.socketpair()
    link.router_link(fsock, lsock, CMAX)
    lead = worker.Leader(link.LeaderLink(lsock.detach()), _Sched(), lambda *a: None)
    lead.t_stats = float("inf")  # (no 2 s stats report: it would ship and clear the meter's lists)
    plan = types.SimpleNamespace(kind="prefill", shape=KEY_SHAPE, ops=None)
    if history_ms:
        st = worker._StepTime(history_ms[0] / 1e3)
        for ms in history_ms[1:]:
            st.add(ms / 1e3)
        if avg_ms is not None:
            st.avg = avg_ms / 1e3
        lead.steps[lead.step_key(plan)] = st
    return fsock, lead, plan


# ---------------------------------------------------------------------------------------------- the link
def test_bounded_read_and_pending_bytes():
    fsock, lead, _ = _lead()
    a, b = link.frame(("pd_export", 1, {"x": 1})), link.frame(("add", 2, list(range(500)), 4, True))
    fsock.sendall(a + b)
    ll = lead.link
    assert ll.pending() == (len(a) + len(b), 0)
    assert ll.recv(0.0, limit=len(a) + 10) == [("pd_export", 1, {"x": 1})]  # (b cut after 10 bytes)
    assert ll.pending() == (len(b) - 10, 10)
    assert [m[1] for m in ll.recv(0.0)] == [2] and ll.pending() == (0, 0)
    fsock.close()


# ---------------------------------------------------------------------------------------------- Leader.late_events
def test_skipped_without_history_or_under_the_floor():
    fsock, lead, plan = _lead()
    fsock.sendall(link.frame(("add", 1, [5] * 100, 4, True)))
    for hist in ((), (400, 400), (200, 200, 200)):  # no history, 2 < LATE_MIN_STEPS steps, 200 ms < the floor
        if hist:
            lead.steps[lead.step_key(plan)] = st = worker._StepTime(hist[0] / 1e3)
            for ms in hist[1:]:
                st.add(ms / 1e3)
        t = perf()
        assert lead.late_events(plan, t) == [] and perf() - t < 0.02 and lead.late_run is None
    lm = lead.lm
    assert (lm.n_late_skip, lm.n_late, lm.rx) == (3, 0, 0)  # (the frame is left for the next exchange)
    assert [m[1] for m in lead.events(False)] == [1]
    fsock.close()


def test_reads_at_the_fraction_of_the_average_and_counts():
    fsock, lead, plan = _lead((400, 400, 400))
    fr = link.frame(("add", 1, [5] * 1000, 4, True))
    fsock.sendall(fr)
    t0 = perf()
    out = lead.late_events(plan, t0)
    dt = perf() - t0
    assert [m[1] for m in out] == [1] and S.LATE_FRAC * 0.4 - 0.005 <= dt < S.LATE_FRAC * 0.4 + 0.05, dt
    lead.after_events([])  # (the step's batch is applied: the frame's record is stamped)
    lm = lead.lm
    assert (lm.n_late, lm.n_late_frames, lm.late_bytes, lm.n_late_budget) == (1, 1, len(fr), 0)
    assert len(lm.frames) == 1
    t_c = perf()
    lead.after_step(plan, [], t0, t_c, t_c + 0.09)  # collect started before the shortest step's end: no overrun
    assert lm.over == [0.0] and lead.late_run is None and len(lead.steps[lead.step_key(plan)].recent) == 4
    fsock.close()


def test_read_timed_by_the_shortest_recent_step_when_shorter():
    """A key whose average is 1 s but whose shortest recent step is 400 ms: the read comes at LATE_FRAC x 400 ms, not
    LATE_FRAC x 1 s (which would be past the end of a 400 ms step)."""
    fsock, lead, plan = _lead((1000, 1000, 400), avg_ms=1000)
    fsock.sendall(link.frame(("add", 1, [5] * 10, 4, True)))
    t0 = perf()
    out = lead.late_events(plan, t0)
    dt = perf() - t0
    assert [m[1] for m in out] == [1] and S.LATE_FRAC * 0.4 - 0.005 <= dt < S.LATE_FRAC * 0.4 + 0.05, dt
    fsock.close()


@pytest.mark.parametrize("tokens,fits", [(160_000, True), (990_016, False)])
def test_pending_bytes_read_only_if_their_cost_fits(tokens, fits):
    """The step (shortest recent 400 ms) launched 300 ms ago: 95 ms are left before its end minus the guard. A 0.5 MB
    add (2 ms + 30 ms at LATE_NS_PER_BYTE) is read; a 3.1 MB one (189 ms) is left whole for the next exchange."""
    fsock, lead, plan = _lead((400, 400, 400))
    fr = link.frame(("add", 7, ids_like_code(tokens), 300, True, tokens - 3, "s"))
    fsock.sendall(fr)
    t0 = perf() - 0.30
    out = lead.late_events(plan, t0)
    lm = lead.lm
    assert perf() - t0 < 0.30 + (0.1 if fits else 0.02)  # (no wait: the read time had passed)
    if fits:
        assert [m[1] for m in out] == [7] and lm.n_late_budget == 0 and lm.late_bytes == len(fr)
    else:
        assert out == [] and lm.n_late_budget == 1 and lm.late_bytes == 0 and lead.link.pending() == (len(fr), 0)
        ev = lead.events(False)  # the next step's exchange reads it whole
        assert [m[1] for m in ev] == [7] and lm.read == [len(fr)]
    assert lm.n_late == 1
    fsock.close()


# ---------------------------------------------------------------------------------------------- worker.serve()
class _Front:
    """The test as the frontend of an in-process prefill pool: frames to its leader, and its messages back (stats:
    the link report's late totals and overrun samples accumulated)."""

    def __init__(self, fsock):
        self.sock, self.msgs, self.late, self.over, self.wait = fsock, [], {}, [], []
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def send(self, msg):
        self.sock.sendall(link.frame(msg))

    def _read(self):
        buf = link.FrameBuffer()
        while True:
            try:
                data = self.sock.recv(1 << 20)
            except OSError:
                return
            if not data:
                return
            for m in buf.feed(data):
                self.msgs.append(m)
                if m[0] == "stats" and m[1].get("link"):
                    self.late = m[1]["link"]["late"]
                    self.over += m[1]["link"]["over"]
                    self.wait += m[1]["link"]["wait"]


def _until(cond, what, timeout=60.0):
    t = time.monotonic()
    while not cond():
        assert time.monotonic() - t < timeout, what
        time.sleep(0.002)


def _pool(monkeypatch, step_ms: int, late: str, scenario):
    """worker.serve() of a one-rank AGENTX_UC_C32_PD_P prefill pool (the CPU stub, stub prefill steps of step_ms, a
    gloo world of 1) in a thread, its late exchange on ("1", as served) or off ("0": the profile's switch,
    Profile.late_exchange); scenario(front, launches, collects, eng) drives it. launches: (monotonic time, first
    prompt token per group, the step's deadline); collects: (monotonic time collect began, the step's deadline)."""
    pytest.importorskip("torch")
    import torch.distributed as dist

    from merlin.serving.glm5_flash.service import pd_xfer
    from merlin.serving.glm5_flash.service.stub import StubEngine

    for k, v in {S.STUB_FLAG: "1", S.PROFILE_ENV: PROF, pd_roles.ROLE_ENV: "prefill",
                 "GLM_STUB_PREFILL_MS": str(step_ms)}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setitem(S.PROFILES, PROF, dataclasses.replace(S.PROFILES[PROF], late_exchange=late == "1"))
    monkeypatch.setattr(pd_xfer, "_ATTACHED", {})
    arenas = [pd_xfer.Arena.create(64 << 20, "glm_pd_arena_t42")]
    monkeypatch.setenv(pd_xfer.ARENAS_ENV, pd_xfer.arenas_env(arenas))
    prof = S.PROFILES[PROF]
    ecfg = dataclasses.replace(S.engine_config(world=1, tp=1, prof=prof), mtp_k=3)
    eng = StubEngine(ecfg, 0, 1, log=lambda *a: None)
    launches, collects = [], []
    launch0, collect0 = eng.prefill_launch, eng.collect

    def launch(items):
        h = launch0(items)
        launches.append((time.monotonic(), [None if it is None else eng.prompts[(g, it.slot)][0]
                                            for g, it in enumerate(items)], h.deadline))
        return h

    def collect(h):
        collects.append((time.monotonic(), h.deadline))
        return collect0(h)

    eng.prefill_launch, eng.collect = launch, collect
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    fsock, lsock = socket.socketpair()
    link.router_link(fsock, lsock, CMAX)
    front = _Front(fsock)
    err = []

    def run():
        try:
            worker.serve(eng, ecfg, 0, link.LeaderLink(lsock.detach()), S.warm_shapes(ecfg), lambda *a: None,
                         prof.rows_per_group)
        except BaseException as e:  # noqa: BLE001 - reported by the test
            err.append(e)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        out = scenario(front, launches, collects, eng)
    finally:
        front.send(("stop",))
        th.join(60)
        gc.enable()  # (serve froze and disabled the collector)
        gc.unfreeze()
        dist.destroy_process_group()
        fsock.close()
        for a in arenas:
            a.close()
    assert not th.is_alive() and not err, err
    return out


def _prompt(n: int, seed: int) -> list[int]:
    return [1000 + seed] + [(1000 + seed * 104729 + 7919 * i) % 150000 for i in range(1, n)]


def _mid_step(launches, k: int, at: float):
    """Wait for launch k, then until `at` s into it; -> k (or a later launch if that one was missed)."""
    _until(lambda: len(launches) > k, f"launch {k}")
    while time.monotonic() > launches[k][0] + at + 0.05:  # (missed: the next one)
        k += 1
        _until(lambda: len(launches) > k, f"launch {k}")
    time.sleep(max(0.0, launches[k][0] + at - time.monotonic()))
    return k


@pytest.mark.parametrize("late,steps_later", [("1", 1), ("0", 2)])
def test_an_add_arriving_mid_step_is_planned_one_step_earlier(monkeypatch, late, steps_later):
    """A (14,000 tokens: 7 chunks of one step key) prefills; B arrives 100 ms into A's 4th step (the key has 3 steps
    of history, the step is 400 ms). With the late exchange B is read at 300 ms and planned into the next step;
    without it B waits for the next step's exchange and is planned into the step after."""

    def scenario(front, launches, collects, eng):
        front.send(("add", 1, _prompt(14_000, 1), 4, True, None, "a"))
        k = _mid_step(launches, 3, 0.10)
        front.send(("add", 2, _prompt(700, 2), 4, True, None, "b"))
        _until(lambda: any(1002 in ls[1] for ls in launches), "B's first chunk")
        j = next(i for i, ls in enumerate(launches) if 1002 in ls[1])
        return k, j, [max(0.0, t - dl) for t, dl in collects]

    k, j, late_ms = _pool(monkeypatch, 400, late, scenario)
    print(f"late exchange {late}: B arrived 100 ms into step {k}, its first chunk ran in step {j}; collect lateness "
          f"max {1e3 * max(late_ms):.2f} ms over {len(late_ms)} steps")
    assert j - k == steps_later, (k, j)
    assert max(late_ms) < 0.015, late_ms  # (no collect began more than 15 ms after its step's end)


def test_a_frame_too_large_for_the_window_waits_and_collect_is_never_late(monkeypatch):
    """300 ms steps: the late exchange reads at 225 ms with 70 ms left before the end minus the guard. C, a 3.1 MB add
    (189 ms at LATE_NS_PER_BYTE), arrives 100 ms into a step: the late exchange leaves it (a budget refusal) and the
    next step's exchange reads it; no collect begins more than a few ms after its step's end (the stub's deadline)."""

    big = link.frame(("add", 3, ids_like_code(990_016, 3), 4, True, None, "c"))  # (built before the step it is sent in)

    def scenario(front, launches, collects, eng):
        front.send(("add", 1, _prompt(14_000, 1), 4, True, None, "a"))
        _mid_step(launches, 3, 0.10)
        front.sock.sendall(big)
        n = len(launches)
        _until(lambda: len(launches) > n + 6, "six more steps")
        _until(lambda: front.late.get("budget", 0) >= 1, "a stats report with the budget refusal")
        return dict(front.late), list(front.over), [max(0.0, t - dl) for t, dl in collects]

    late, over, late_ms = _pool(monkeypatch, 300, "1", scenario)
    print(f"late totals {late}; overrun bound max {max(over):.2f} ms over {len(over)} late exchanges; collect "
          f"lateness max {1e3 * max(late_ms):.2f} ms over {len(late_ms)} steps")
    assert late["budget"] >= 1 and late["count"] >= 2 and late["skipped"] >= 3 and late["held"] == 0, late
    assert max(late_ms) < 0.015, late_ms
    assert over and max(over) < 15.0, over


def test_frames_of_every_size_at_random_phases_never_make_collect_late(monkeypatch):
    """Stress, 300 ms steps: 14 add frames of 20k-990k tokens (0.06-3.1 MB) sent at seeded random phases over ~30
    steps. The late exchange reads the ones that fit its window and leaves the rest; no collect begins more than
    15 ms after its step's end, and the leader's overrun bound stays under 15 ms."""
    import random

    rng = random.Random(42)
    sizes = [20_000, 80_000, 160_000, 320_000, 500_000, 700_000, 990_016] * 2
    rng.shuffle(sizes)
    frames = [link.frame(("add", 100 + i, ids_like_code(n, i), 4, True, None, f"s{i}")) for i, n in enumerate(sizes)]

    def scenario(front, launches, collects, eng):
        front.send(("add", 1, _prompt(60_000, 1), 4, True, None, "a"))
        _until(lambda: len(launches) > 4, "A's fifth step")
        for fr in frames:
            time.sleep(rng.uniform(0.05, 0.6))
            front.sock.sendall(fr)
        n = len(launches)
        _until(lambda: len(launches) > n + 8, "eight more steps")
        _until(lambda: front.late.get("count", 0) >= 15, "a stats report after the frames")
        return dict(front.late), list(front.over), list(front.wait), [max(0.0, t - dl) for t, dl in collects]

    late, over, wait, late_ms = _pool(monkeypatch, 300, "1", scenario)
    print(f"stress: late totals {late}; overrun bound p50 / max {sorted(over)[len(over) // 2]:.2f} / {max(over):.2f} "
          f"ms over {len(over)} late exchanges; collect's wait after them (the margin) min / p50 {min(wait):.1f} / "
          f"{sorted(wait)[len(wait) // 2]:.1f} ms; collect lateness max {1e3 * max(late_ms):.2f} ms over "
          f"{len(late_ms)} steps")
    assert late["frames"] >= 1 and late["budget"] >= 1 and late["held"] == 0, late
    assert max(late_ms) < 0.015, sorted(late_ms)[-5:]
    assert max(over) < 15.0 and min(wait) > S.LATE_HELD_MS, (sorted(over)[-5:], sorted(wait)[:5])


def test_a_step_far_shorter_than_its_key_history_is_the_residual(monkeypatch):
    """The fail-safe's one assumption, measured: a step key's device step does not suddenly run under LATE_FRAC of
    its shortest recent step. Here the stub's 400 ms steps drop to 200 ms mid-prompt (one NEFF does not do this on the
    device): the first such step's collect starts ~100 ms late (the read at 0.75 x 400), the next ~25 ms (the key's
    shortest step relearned at 300: the read at 225), then never (shortest 200: the read at 150). link.late.held
    counts the steps whose collect had nothing left to wait for; the overrun bound (relative to the shortest recent
    step) cannot see them."""

    def scenario(front, launches, collects, eng):
        front.send(("add", 1, _prompt(30_000, 1), 4, True, None, "a"))  # (15 chunks of one key)
        _until(lambda: len(launches) > 6, "A's seventh step")
        eng.step_s["prefill"] = 0.2  # (from the next launch)
        n = len(launches)
        _until(lambda: len(launches) > n + 5, "five more steps")
        _until(lambda: front.late.get("held", 0) >= 2, "a stats report with the held collects")
        return n, dict(front.late), [max(0.0, t - dl) for t, dl in collects]

    n, late, late_ms = _pool(monkeypatch, 400, "1", scenario)
    after = [round(1e3 * x, 1) for x in late_ms[n:n + 5]]
    print(f"residual: collect lateness (ms) in the five steps after a 400 -> 200 ms drop {after}; late totals {late}")
    assert max(late_ms[:n]) < 0.015 and 70 < after[0] < 130 and after[1] < 50 and max(after[2:]) < 15, after
    assert late["held"] >= 2, late


# ---------------------------------------------------------------------------------------------- the service
def test_service_prefill_ranks_exchange_in_lockstep(tmp_path, monkeypatch):
    """The P/D service on the stub (4-rank pools over gloo, 300 ms prefill steps), its profiles as served (the late
    exchange on the prefill pool only): two concurrent 3-turn sessions give the stub's tokens and the service stops
    cleanly while every prefill rank runs both exchanges; /state counts them (link.late), none on the decode pool."""
    from test_pd_runtime import PD, _drained, _generate, _service, _session, stub_out

    sessions = [_session(seed=s, n1=9000) for s in (4, 5)]

    async def scenario(svc):
        import asyncio

        async def run(turns, salt):
            out = []
            for ids, safe in turns:
                toks, fin, _ = await _generate(svc, ids, 7, safe, salt)
                out.append((toks, fin))
            return out

        res = await asyncio.gather(*(run(t, f"s{i}") for i, t in enumerate(sessions)))
        assert await _drained(svc)
        return res, json.loads((await svc.h_state(None)).body)

    code, out = _service(PD, tmp_path, monkeypatch, scenario, extra={"GLM_STUB_PREFILL_MS": "300"})
    assert code == 0, code
    res, st = out["result"]
    for turns, got in zip(sessions, res):
        assert got == [(stub_out(ids, 7), "length") for ids, _ in turns]
    P, D = (r["link"]["late"] for r in st["replicas"])
    print(f"prefill pool link.late {P}")
    assert D["count"] == D["skipped"] == 0
    assert P["count"] >= 1 and P["skipped"] >= 1 and P["held"] == 0 and P["overrun_ms"]["max"] < 15.0, P
    assert P["collect_wait_ms"]["min"] > S.LATE_HELD_MS, P
