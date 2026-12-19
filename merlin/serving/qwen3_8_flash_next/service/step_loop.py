"""The one-step-lookahead serving loop (plan 37; the P/D decode pool's source is plan 68's pd_decode_lookahead),
independent of what a step holds.

`run_lookahead(src, exchange, ...)` drives any step source: while step N runs on the device, the host books N's
outcome-fixed state transitions and schedules and prepares step N + 1; N's ids are read back only right before N + 1
is launched. The source decides what a step is (the colocated AgentX scheduler's decode + chunk steps; a prefill
worker's pure chunk steps or a decode worker's pure decode steps would implement the same hooks), where in its launch
the host is free (`side`), and which steps a token value can finish (`plan.token_dep`: those run synchronously, their
read-back and bookkeeping before the next exchange). Torch-free.

The source's hooks, all called on the serving thread, in this order per step:

    idle() -> bool                         nothing runs or waits (the leader may block in exchange for a request)
    schedule_step(records) -> (plan | None, events)
                                           apply the records, admit, compose; no device work but admission copies.
                                           plan has the attributes token_dep, ts, t_x, n_records (set here)
    prepare_step(plan)                     plan's token-independent inputs, while the previous step runs
    launch_step(plan, side, flush)         launch plan's forwards: flush() once the forward that needs the previous
                                           step's ids is launched (frontend events overlap the device), side(plan)
                                           exactly once, after the last launch, while the device still runs
    book_step(plan)                        plan's outcome-fixed state transitions, applied at launch
    readback_step(plan)                    read plan's ids back (a token_dep plan's transitions happen here)
    finish_step(plan, on_step)             emit plan's tokens and close its timeline entry
    emit_events(events)                    the schedule's frontend events (cancels, admissions)

and the counter dict `overlap` (ahead: steps whose successor was scheduled while they ran; fallback: token_dep steps).
Every state transition happens in the synchronous loop's order, so the engine call sequence is the synchronous one;
only the host's position relative to the device moves.
"""

from __future__ import annotations

import time

HOOKS = ("idle", "schedule_step", "prepare_step", "launch_step", "book_step", "readback_step", "finish_step",
         "emit_events")


def run_lookahead(src, exchange, on_step=None, background=None, stop=None) -> None:
    """Serve until stop() (never in production). exchange(idle) -> the step's records; on_step(info | None, ts, t_x,
    n_records) once per step; background() once per step, overlapped with the device; stop() reads source state only
    (it is also checked while a step's ids are being computed)."""
    pending = None  # the launched step whose ids are not read back yet
    ahead = None  # (plan | None, events, ts, t_x, n_records): the next step, scheduled while `pending` runs

    def schedule(idle: bool):
        ts = time.perf_counter()
        records = exchange(idle)
        t_x = time.perf_counter()
        p, events = src.schedule_step(records)
        if p is not None:
            p.ts, p.t_x, p.n_records = ts, t_x, len(records)
        return p, events, ts, t_x, len(records)

    def side(p) -> None:
        """Host work while p runs on the device: p's outcome-fixed bookkeeping, then the next step.
        When `src.book_after_exchange` is True (PDDecodeLookahead), runs `schedule(False)` (gloo broadcast) BEFORE
        `book_step(p)` (chip-local `st.issue()` H2D copy) so non-importing ranks do not stall behind the importing
        chip inside the broadcast while preserving identical device queue ordering and parity."""
        nonlocal ahead
        if p.token_dep:  # a token value of p can end a row: the next step waits for p's read-back
            src.overlap["fallback"] += 1
            return
        src.overlap["ahead"] += 1
        rec = getattr(src, "record_side", None)
        book_after = bool(getattr(src, "book_after_exchange", False))
        if not book_after:
            t0 = time.perf_counter()
            src.book_step(p)
            if rec is not None:
                rec("book_ms", 1e3 * (time.perf_counter() - t0))
        if stop is not None and stop():
            if book_after:
                t0 = time.perf_counter()
                src.book_step(p)
                if rec is not None:
                    rec("book_ms", 1e3 * (time.perf_counter() - t0))
            return
        ahead = schedule(False)
        if rec is not None:
            rec("exch_ms", 1e3 * (ahead[3] - ahead[2]))
        if book_after:
            t0 = time.perf_counter()
            src.book_step(p)
            if rec is not None:
                rec("book_ms", 1e3 * (time.perf_counter() - t0))
        if ahead[0] is not None:
            t0 = time.perf_counter()
            src.prepare_step(ahead[0])
            if rec is not None:
                rec("prep_ms", 1e3 * (time.perf_counter() - t0))
        if background is not None:
            t0 = time.perf_counter()
            background()
            if rec is not None:
                rec("bg_ms", 1e3 * (time.perf_counter() - t0))

    while True:
        if ahead is None:
            if pending is not None:  # token-dependent: read back and finished before the next exchange
                src.readback_step(pending)
                src.finish_step(pending, on_step)
                pending = None
            if stop is not None and stop():
                return
            ahead = schedule(src.idle())
        p, events, ts, t_x, n_rec = ahead
        ahead = None
        prev, pending = pending, None
        if prev is not None:  # the previous step's ids: p's forwards need them
            src.readback_step(prev)

        def flush(prev=prev, events=events):
            """Frontend events in the synchronous order: prev's tokens, then p's cancels and admissions."""
            if prev is not None:
                src.finish_step(prev, on_step)
            if events:
                src.emit_events(events)

        if p is None:  # nothing runnable
            flush()
            if on_step is not None:
                on_step(None, ts, t_x, n_rec)
            if background is not None:
                background()
            continue
        src.launch_step(p, side, flush)
        pending = p
