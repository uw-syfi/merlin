"""flight.py (plan 57 Job G'): the per-rank flight record the supervisor reads while a rank is blocked, and the stall
stack dump (faulthandler on SIGUSR1)."""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import signal
import time

from merlin.serving.qwen3_8_flash_next.service import flight


def _blocked_rank(arr, index, log_dir, ready):
    """A rank that registers its stack dump, records a decode step whose readback never returns and blocks in C."""
    flight.register_stack_dump(log_dir, "decode", 1)
    fl = flight.FlightRecorder(arr[index])
    fl.step(7, "apply")
    fl.stage("decode", "reqs 16,8 ctx 201000,90000")
    fl.shape(16, 262144)
    for k, name in enumerate(("decode.L0", "decode.L1", "mtp_decode.r0")):
        fl.launch("decode" if k < 2 else "mtp_decode", k, name)
    fl.wait_begin("mtp_decode", "readback")
    ready.set()
    time.sleep(120)  # blocked outside the interpreter, as a rank inside the runtime's wait


def test_flight_record_and_stack_dump_of_a_blocked_rank(tmp_path):
    ctx = mp.get_context("spawn")
    arr = flight.make_slots(ctx, 2)
    ready = ctx.Event()
    p = ctx.Process(target=_blocked_rank, args=(arr, 1, str(tmp_path), ready))
    p.start()
    try:
        assert ready.wait(60)
        time.sleep(0.3)
        idle, rec = flight.read_slots(arr, [("decode", 0, 0), ("decode", 1, 1)])
        assert idle["pid"] == 0 and idle["step"] == 0 and idle["step_age_s"] is None and not idle["waiting"]
        assert rec["pid"] == p.pid and rec["step"] == 7 and rec["stage"] == "decode" and rec["B"] == 16
        assert rec["C"] == 262144 and rec["launches"] == 3 and rec["region"] == "mtp_decode.r0" and rec["k"] == 2
        assert rec["phase"] == "mtp_decode" and rec["note"] == "reqs 16,8 ctx 201000,90000"
        assert rec["wait"] == "mtp_decode:readback" and rec["waiting"] and rec["wait_s"] >= 0.3
        assert rec["launch_age_s"] >= 0.3 and rec["stage_age_s"] >= rec["launch_age_s"]
        out = flight.dump_stacks(tmp_path, [("decode", 1, p.pid)], "test stall", env={flight.PYSPY_ENV: "0"})
        text = flight.stack_file(tmp_path, "decode", 1).read_text()
        assert "=== stack dump: test stall" in text and "in _blocked_rank" in text, text
        assert out["ranks"][0]["stack_bytes"] > 0 and out["pyspy"] in ("off", "not on PATH") and out["s"] < 2.5
        assert p.is_alive()  # the dump does not stop the rank
        again = flight.dump_stacks(tmp_path, [("decode", 1, p.pid)], "second", env={flight.PYSPY_ENV: "0"})
        assert again["ranks"][0]["stack_bytes"] > 0
        assert flight.stack_file(tmp_path, "decode", 1).read_text().count("=== stack dump:") == 2
    finally:
        p.kill()
        p.join()
    gone = flight.dump_stacks(tmp_path, [("decode", 1, p.pid)], "after exit", wait_s=0.2, env={flight.PYSPY_ENV: "0"})
    assert "ProcessLookupError" in gone["ranks"][0]["error"]  # a rank that already exited: recorded, never raised


def test_recorder_fields_and_torn_free_reads():
    """A plain FlightSlot (the engine-level tests' recorder): truncation to the field sizes, the readback span once it
    ended, a new step clearing the step's launches and bucket, wrap_wait recording run_region_list's waits."""
    slot = flight.FlightSlot()
    fl = flight.FlightRecorder(slot)
    fl.step(1, "decode", "x" * 300)
    fl.launch("decode", 0, "r" * 100)
    fl.shape(8, 65536)
    fl.wait_begin("decode", "readback")
    time.sleep(0.02)
    fl.wait_end()
    r = flight.read_slot(slot)
    assert len(r["note"]) == 95 and len(r["region"]) == 47 and r["B"] == 8 and r["C"] == 65536
    assert not r["waiting"] and r["wait_s"] >= 0.02
    seen = []
    w = fl.wrap_wait(lambda x: seen.append((x, flight.read_slot(slot)["waiting"])), "prefill")
    w("t")
    assert seen == [("t", True)] and flight.read_slot(slot)["wait"] == "prefill:region"
    fl.step(2)
    r = flight.read_slot(slot)
    assert (r["step"], r["stage"], r["launches"], r["B"], r["C"], r["note"]) == (2, "step", 0, 0, 0, "")
    assert ctypes.sizeof(flight.FlightSlot) <= 512


def test_registration_never_leaves_the_signal_fatal(tmp_path, monkeypatch):
    """A stacks file that cannot be opened falls back to stderr; a faulthandler that refuses the signal leaves it
    ignored (the default action of SIGUSR1 would terminate the rank)."""
    prev = signal.getsignal(flight.STACK_SIGNAL)
    try:
        bad = tmp_path / "file"
        bad.write_text("")
        assert flight.register_stack_dump(bad, "decode", 0) is None  # log dir under a regular file: stderr

        def refuse(*a, **k):
            raise RuntimeError("no")

        monkeypatch.setattr(flight.faulthandler, "register", refuse)
        assert flight.register_stack_dump(tmp_path, "decode", 0) is None
        assert signal.getsignal(flight.STACK_SIGNAL) == signal.SIG_IGN
    finally:
        flight.faulthandler.unregister(flight.STACK_SIGNAL)
        signal.signal(flight.STACK_SIGNAL, prev if prev is not None else signal.SIG_DFL)
