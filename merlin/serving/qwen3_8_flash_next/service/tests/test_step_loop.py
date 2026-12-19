"""step_loop.run_lookahead on its own, with toy step sources of one forward kind each (a decode worker's pure decode
steps, whose inputs need the previous step's ids; a prefill worker's pure chunk steps, which do not): the host
order of the hooks, side() inside the launch, token-dependent steps falling back, and the same outputs as a
synchronous loop."""

from __future__ import annotations

import pytest

from merlin.serving.qwen3_8_flash_next.service.step_loop import HOOKS, run_lookahead


class Plan:
    def __init__(self, n, token_dep):
        self.n, self.token_dep, self.ids = n, token_dep, None


class Toy:
    """Steps 1..n_steps; a step's forward launches with the previous step's ids (decode) or without (chunks); a
    "device" result is visible only after readback_step. token_dep_every: every k-th step a token can finish."""

    def __init__(self, n_steps=12, decode=True, token_dep_every=0):
        self.n_steps, self.decode, self.k = n_steps, decode, token_dep_every
        self.next_n, self.log, self.out, self.last_ids, self.device = 1, [], [], 0, {}
        self.overlap = dict(ahead=0, fallback=0)
        self.booked = set()

    def idle(self):
        return False

    def schedule_step(self, records):
        self.log.append(("schedule", self.next_n))
        if self.next_n > self.n_steps:
            return None, [("records", list(records))]
        p = Plan(self.next_n, bool(self.k) and self.next_n % self.k == 0)
        self.next_n += 1
        return p, [("records", list(records))]

    def prepare_step(self, p):
        self.log.append(("prepare", p.n))

    def launch_step(self, p, side, flush):
        if self.decode:  # needs the previous step's ids: they were read back already
            assert self.last_ids == p.n - 1, (p.n, self.last_ids)
        self.log.append(("launch", p.n))
        self.device[p.n] = p.n  # the forward's ids, readable only after readback_step
        flush()
        side(p)

    def book_step(self, p):
        assert p.ids is None, "booked after the read-back"
        self.booked.add(p.n)
        self.log.append(("book", p.n))

    def readback_step(self, p):
        p.ids = self.device.pop(p.n)
        self.last_ids = p.ids
        self.log.append(("readback", p.n))

    def finish_step(self, p, on_step):
        self.out.append(p.ids)
        if on_step is not None:
            on_step(p, p.ts, p.t_x, p.n_records)

    def emit_events(self, events):
        self.log.append(("events",))

    def done(self):
        return self.next_n > self.n_steps and not self.device


def sync_outputs(n):
    return list(range(1, n + 1))


@pytest.mark.parametrize("decode", [True, False])
@pytest.mark.parametrize("k", [0, 3])
def test_pure_steps_match_sync(decode, k):
    src = Toy(decode=decode, token_dep_every=k)
    assert all(callable(getattr(src, h)) for h in HOOKS)
    steps = []
    run_lookahead(src, lambda idle: [], on_step=lambda *a: steps.append(a[0]), stop=src.done)
    assert src.out == sync_outputs(src.n_steps)
    assert [p.n for p in steps if p is not None] == sync_outputs(src.n_steps)
    n_dep = src.n_steps // k if k else 0
    assert src.overlap == dict(ahead=src.n_steps - n_dep, fallback=n_dep)
    log = src.log
    for n in range(1, src.n_steps + 1):
        launch = log.index(("launch", n))
        if n > 1:  # the previous step is read back right before this launch
            assert log.index(("readback", n - 1)) < launch
        if not (k and n % k == 0):  # booked and its successor scheduled + prepared while it runs, before its read-back
            rb = log.index(("readback", n))
            assert launch < log.index(("book", n)) < log.index(("schedule", n + 1)) < rb
            if n < src.n_steps:
                assert log.index(("prepare", n + 1)) < rb
        else:  # token-dependent: read back before the next exchange, never booked at launch
            assert n not in src.booked
            if n < src.n_steps:
                assert log.index(("readback", n)) < log.index(("schedule", n + 1))
