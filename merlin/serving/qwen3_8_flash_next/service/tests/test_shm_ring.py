"""Plan 121 step 1: the P/D pools' shared-memory control ring (shm_ring.py, native/shmring.cpp; FLASHNEXT_SHM_RING).
A pool on a host that cannot build or load the ring's library runs on Gloo (start-up vote, one log line), and the job
driver's gate reports it."""

from __future__ import annotations

import json
import random
import struct
import threading
import time
import zlib

import pytest

from merlin.serving.qwen3_8_flash_next.service import native_trie as nt
from merlin.serving.qwen3_8_flash_next.service import pd_arena, shm_ring
from merlin.serving.qwen3_8_flash_next.service.shm_ring import RingError, ShmRing

from .exch_world import run_ring_procs, run_ring_world
from .test_native_trie import native_fault


@pytest.fixture(scope="module")
def libs():
    return shm_ring.load()


def make(world, cap=64 * 1024, nidx=8, kmax=16, head=0):
    a = shm_ring.create(world, "test-ring", cap=cap, nidx=nidx, kmax=kmax, head=head)
    return a, pd_arena.handles([a], spawning=False)[0]


def ranks(h, world, libs, **kw):
    return [ShmRing(h, r, world, libs=libs, **kw) for r in range(world)]


def threads(fns) -> list:
    """Run fns concurrently; their results (an exception is returned, not raised)."""
    out = [None] * len(fns)

    def run(i):
        try:
            out[i] = fns[i]()
        except Exception as e:  # noqa: BLE001 - returned to the test
            out[i] = e

    ts = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(fns))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert not any(t.is_alive() for t in ts)
    return out


def payloads_of(seed, n, cap):
    rnd = random.Random(seed)
    edge = [0, 1, 63, 64, 65, cap // 2, cap // 2 + 1, cap // 2 - 1, cap // 3, 0]
    sizes = edge + [rnd.choice([rnd.randrange(0, 200), rnd.randrange(0, cap // 2 + 1000)])
                    for _ in range(n - len(edge))]
    return [rnd.randbytes(s) for s in sizes]


def test_flag_values():
    assert shm_ring.ring_parts({}) == frozenset() and shm_ring.ring_parts({shm_ring.RING_ENV: "off"}) == frozenset()
    assert shm_ring.ring_parts({shm_ring.RING_ENV: "exchange,agree"}) == {"exchange", "agree"}
    assert shm_ring.ring_parts({shm_ring.RING_ENV: " agree "}) == {"agree"}
    for bad in ("exchange,gloo", "1", ",", "cdll", "exchange,pydll", "exchange,pydll,cdll"):
        with pytest.raises(ValueError):
            shm_ring.ring_parts({shm_ring.RING_ENV: bad})
    # j754's value: "cdll" names the one binding (ctypes.CDLL), accepted and changing nothing
    assert shm_ring.ring_parts({shm_ring.RING_ENV: "exchange,agree,cdll"}) == {"exchange", "agree"}
    # unset: the deployment profile's parts (a sequence or a string); a set variable overrides them, even empty (as
    # the ranks read it: supervisor.rank_env exports only what the service's environment does not hold)
    assert shm_ring.ring_parts({}, default=("exchange", "agree")) == {"exchange", "agree"}
    assert shm_ring.ring_parts({}, default="agree") == {"agree"}
    assert shm_ring.ring_parts({shm_ring.RING_ENV: ""}, default="agree") == frozenset()
    assert shm_ring.ring_parts({shm_ring.RING_ENV: "0"}, default=("exchange", "agree")) == frozenset()
    assert shm_ring.ring_parts({shm_ring.RING_ENV: "agree"}, default=("exchange", "agree")) == {"agree"}
    assert shm_ring.ring_parts({}, default=None) == frozenset()
    assert shm_ring.check_every_of({}) == 256 and shm_ring.check_every_of({shm_ring.CHECK_ENV: "8"}) == 8
    with pytest.raises(ValueError):
        shm_ring.check_every_of({shm_ring.CHECK_ENV: "0"})


def test_the_header_is_checked(libs):
    a, h = make(3)
    r = ShmRing(h, 0, 3, libs=libs)
    assert r.info()["cap"] == 64 * 1024 and r.max_msg == 32 * 1024 and r.kmax == 16 and r.nidx == 8
    r.close()
    with pytest.raises(RingError, match="header"):
        ShmRing(h, 1, 4, libs=libs)  # another pool's world
    with pytest.raises(RingError, match="header"):
        ShmRing(pd_arena.ArenaHandle(0, h.nbytes - 4096, h.proc_path), 1, 3, libs=libs)
    a.view[0] ^= 1
    with pytest.raises(RingError, match="header"):
        ShmRing(h, 1, 3, libs=libs)
    a.close()


def _leader(ring, payloads):
    def run():
        for p in payloads:
            ring.publish(p, big=len(p) > ring.max_msg)
        return ring.state()
    return run


def _follower(ring, n, pause=None, seed=0):
    def run():
        rnd, got = random.Random(seed), []
        for _ in range(n):
            if pause and rnd.random() < pause:
                time.sleep(rnd.choice([0.0005, 0.002]))
            got.append(ring.receive())
        return got, ring.state()
    return run


def _check(payloads, got):
    for i, (p, (b, n, crc)) in enumerate(zip(payloads, got)):
        assert n == len(p) and crc == zlib.crc32(p), i
        if len(p) > 32 * 1024:
            assert b is None, i  # a big one: length and crc32 only (its bytes go through Gloo)
        else:
            assert type(b) is bytes and b == p, i


def test_messages_arrive_in_order_over_the_ring_end_with_back_pressure(libs):
    """A writer and three followers (one of them pausing): every follower gets every payload, in order, byte for byte
    (empty ones, ones of exactly half the ring, big ones as length and crc32), across many passes over the ring's end
    (the head starts just before it); the writer waited for space (8 index slots, 64 KiB) and never overwrote a message
    a follower had not consumed; every rank ends with the same digest."""
    a, h = make(4, head=64 * 1024 - 3000)
    rs = ranks(h, 4, libs, spin_us=30, timeout_s=60)
    assert all(r.info()["binding"] == shm_ring.BINDING == "cdll" for r in rs)
    payloads = payloads_of(7, 600, 64 * 1024)
    assert sum(map(len, payloads)) > 50 * 64 * 1024
    out = threads([_leader(rs[0], payloads), _follower(rs[1], 600), _follower(rs[2], 600, pause=0.05, seed=2),
                   _follower(rs[3], 600, pause=0.01, seed=3)])
    for x in out:
        assert not isinstance(x, Exception), x
    for got, state in out[1:]:
        _check(payloads, got)
        assert state == out[0]
    assert rs[0].counters["full"] > 0 and rs[0].counters["big"] == sum(len(p) > 32 * 1024 for p in payloads)
    assert sum(r.counters["sleeps"] for r in rs[1:]) > 0
    for r in rs:
        r.close()
    a.close()


def test_messages_and_agrees_across_processes(libs):
    """The same through four spawned processes (the deployment's shape: separate mappings, cross-process futexes)."""
    a, h = make(4, head=64 * 1024 - 100)
    payloads = payloads_of(11, 250, 64 * 1024)
    agrees = _agrees(5, 40, 4, 16)
    res = run_ring_procs(4, h, payloads, [x[0] for x in agrees], {2: set(range(0, 250, 9))})
    for r in (1, 2, 3):
        _check(payloads, res[r]["got"])
    for r in range(4):
        assert res[r]["agreed"] == [x[1] for x in agrees]
        assert res[r]["state"] == res[0]["state"]
    assert res[0]["info"]["full"] > 0 and {res[r]["info"]["binding"] for r in range(4)} == {"cdll"}
    a.close()


def _agrees(seed, n, world, kmax):
    """n agrees: (every rank's flags, their element-wise MIN)."""
    rnd = random.Random(seed)
    vals = (0, 1, 1, -(1 << 63), (1 << 63) - 1, -1, 5)
    out = []
    for i in range(n):
        k = [0, 1, kmax][i] if i < 3 else rnd.randrange(0, kmax + 1)
        flags = [[rnd.choice(vals) for _ in range(k)] for _ in range(world)]
        out.append((flags, [min(f[j] for f in flags) for j in range(k)]))
    return out


def test_agree_is_the_element_wise_minimum(libs):
    """Five ranks, 300 agrees (0 to kmax flags, int64 extremes), arrivals in every order (random pauses): every rank
    gets exactly all_reduce(MIN)'s result, generation after generation (the two slot sets alternate)."""
    a, h = make(5)
    rs = ranks(h, 5, libs, timeout_s=60)
    agrees = _agrees(3, 300, 5, 16)

    def run(r):
        def go():
            rnd = random.Random(r)
            out = []
            for flags, _ in agrees:
                if rnd.random() < 0.05:
                    time.sleep(0.001)
                out.append(rs[r].agree(flags[r]))
            return out
        return go

    out = threads([run(r) for r in range(5)])
    for x in out:
        assert x == [m for _, m in agrees]
    assert len({tuple(r.state()) for r in rs}) == 1 and rs[0].gen == 300
    for r in rs:
        r.close()
    a.close()


def test_agree_flag_counts_must_match(libs):
    a, h = make(2)
    r0, r1 = ranks(h, 2, libs, timeout_s=30)
    out = threads([lambda: r0.agree([1, 1]), lambda: (time.sleep(0.05), r1.agree([1]))[1]])
    assert all(isinstance(x, RingError) for x in out), out
    assert any("different flag counts" in str(x) for x in out) and r0.aborted() is not None
    a.close()


def test_a_missing_leader_times_out(libs):
    a, h = make(2)
    f = ShmRing(h, 1, 2, libs=libs, timeout_s=0.3)
    t0 = time.monotonic()
    with pytest.raises(RingError, match="no message 1 from the leader"):
        f.receive()
    assert 0.3 <= time.monotonic() - t0 < 5 and f.aborted() == (1, shm_ring.E_TIMEOUT)
    a.close()


def test_an_abort_wakes_every_waiter_at_once(libs):
    """Followers asleep in the ring (no message) and a rank waiting in an agree: one rank's failure aborts the ring
    and every one of them raises within a slice, naming the failing rank, instead of waiting for its timeout."""
    a, h = make(3)
    rs = ranks(h, 3, libs, timeout_s=600)

    def fail():
        time.sleep(0.3)
        with pytest.raises(RingError):
            rs[0].fail(shm_ring.E_CRC, "an injected failure")
        return time.monotonic()

    t0 = time.monotonic()
    out = threads([fail, lambda: rs[1].receive(), lambda: rs[2].agree([1])])
    assert isinstance(out[1], RingError) and isinstance(out[2], RingError), out
    assert "aborted by rank 0" in str(out[1]) and "crc32" in str(out[1])
    assert time.monotonic() - t0 < 3
    a.close()


def test_corruption_and_gaps_are_fatal(libs):
    a, h = make(2)
    w, f = ranks(h, 2, libs, timeout_s=5)
    w.publish(b"0123456789" * 10)
    off = struct.unpack_from("<Q", a.view, shm_ring.O_DATA)[0]
    a.view[off + 17] ^= 0x20  # a byte of the message changes after its crc32 was taken
    with pytest.raises(RingError, match="crc32"):
        f.receive()
    a.close()
    a, h = make(2)
    w, f = ranks(h, 2, libs, timeout_s=5)
    w.publish(b"abc")
    w.publish(b"def")
    idx = struct.unpack_from("<Q", a.view, shm_ring.O_IDX)[0]
    struct.pack_into("<Q", a.view, idx + shm_ring.ENTRY * 2, 9)  # message 2's slot names another message
    assert f.receive()[0] == b"abc"
    with pytest.raises(RingError, match="sequence gap"):
        f.receive()
    a.close()


def test_big_messages_carry_their_length_and_crc(libs):
    a, h = make(2)
    w, f = ranks(h, 2, libs, timeout_s=5)
    big = bytes(range(256)) * 200
    w.publish(big, big=True)
    got, n, crc = f.receive()
    assert got is None and n == len(big) and crc == zlib.crc32(big)
    f.check_big(big, crc)
    with pytest.raises(RingError, match="crc32"):
        f.check_big(big[:-1] + b"\0", crc)
    with pytest.raises(RingError):
        w.publish(b"x" * (w.max_msg + 1))  # a big payload must be sent as one
    a.close()


# ---------------------------------------------------------------------------------------------- with Gloo
def _batches(seed):
    rnd = random.Random(seed)
    out = []
    for k in range(40):
        recs = [dict(op="new", rid=k * 10 + j, prompt=[rnd.randrange(150_000) for _ in range(rnd.choice([1, 300,
                                                                                                         9000]))])
                for j in range(rnd.choice([0, 0, 1, 3]))]
        if k % 7 == 3:
            recs.append(dict(op="cancel", rid=k))
        out.append(recs)
    out[20] = [dict(op="new", rid=999, prompt=list(range(150_000)))]  # > half of the 1 MiB ring: through Gloo
    return out


@pytest.mark.parametrize("world", [2, 4])
def test_ring_and_gloo_give_the_same_records_and_agrees(tmp_path, world):
    """Start-up (attach, vote, self-test against Gloo over the ring's end, vote) picks the ring; then the same records
    (empty steps, cancels, a 1 MB payload through Gloo's broadcast) and agrees through the ring and through Gloo give
    every rank identical records and results; the pool cross-checked its digests every 4 exchanges."""
    a, h = make(world, cap=1 << 20, nidx=16, kmax=8, head=(1 << 20) - 5000)
    batches = _batches(1)
    agrees = [x[0] for x in _agrees(9, 30, world, 8)]
    res = run_ring_world(str(tmp_path / "store"), world, h, batches, agrees, dict(check_every=4))
    for r in range(world):
        info = res[r]["info"]
        assert info["transport"] == "ring" and info["self_test"]["ok"] and info["self_test"]["ring"], info
        assert info["binding"] == "cdll", info
        assert info["self_test"]["payloads"] == 64 and info["self_test"]["agrees"] == 64
        assert res[r]["ring"] == res[r]["gloo"] == res[0]["gloo"]
        assert res[r]["ring_agreed"] == res[r]["gloo_agreed"] == [m for _, m in _agrees(9, 30, world, 8)]
        st = res[r]["ring_state"]
        assert st["checks"] == len(batches) // 4 and st["big"] == 1, st
    a.close()


def test_a_rank_that_cannot_attach_sends_the_pool_to_gloo(tmp_path):
    a, h = make(3, cap=1 << 20, nidx=16, kmax=8)
    batches = _batches(2)[:10]
    res = run_ring_world(str(tmp_path / "store"), 3, h, batches, [], dict(bad_handle=2))
    for r in range(3):
        info = res[r]["info"]
        assert info["transport"] == "gloo" and not info["attached"], info
        assert res[r]["ring"] == res[r]["gloo"] == res[0]["gloo"]
    assert "header" in res[2]["info"]["self_test"]["error"]
    a.close()


def test_a_self_test_mismatch_sends_the_pool_to_gloo(tmp_path):
    a, h = make(3, cap=1 << 20, nidx=16, kmax=8)
    res = run_ring_world(str(tmp_path / "store"), 3, h, _batches(3)[:10], [], dict(self_test=1))
    for r in range(3):
        info = res[r]["info"]
        assert info["transport"] == "gloo" and info["attached"] and not info["self_test"]["ok"], info
        assert res[r]["ring"] == res[r]["gloo"] == res[0]["gloo"]
    assert "differ" in res[1]["info"]["self_test"]["error"]
    a.close()


@pytest.mark.parametrize("kind", ["missing_cxx", "compile_fails", "dlopen_fails"])
def test_a_pool_whose_host_cannot_build_the_ring_runs_on_gloo(tmp_path, monkeypatch, kind):
    """Every rank of a pool on a host that cannot build or load the ring's library (each rank process builds it at
    start-up): the vote sends the pool to Gloo, the leader and each failing rank log one FALLBACK line with the
    reason, and the pool's records and agrees are Gloo's, the same on every rank."""
    monkeypatch.setenv(nt.NATIVE_DIR_ENV, str(tmp_path / "build"))
    why = native_fault(kind, tmp_path, monkeypatch, lambda: nt.build(shm_ring.SRC, name="shmring"))
    a, h = make(3, cap=1 << 20, nidx=16, kmax=8)
    batches = _batches(5)[:10]
    agrees = [x[0] for x in _agrees(6, 8, 3, 8)]
    res = run_ring_world(str(tmp_path / "store"), 3, h, batches, agrees)
    for r in range(3):
        info = res[r]["info"]
        assert info["transport"] == "gloo" and not info["attached"] and "build" not in info, info
        err = info["self_test"]["error"]
        assert err.startswith("attach: RingBuildError") and why in err, err
        falls = [x for x in res[r]["logs"] if "FALLBACK" in x]
        assert len(falls) == 1 and falls[0].startswith("shm ring: FALLBACK to Gloo") and why in falls[0], res[r]["logs"]
        assert res[r]["ring"] == res[r]["gloo"] == res[0]["gloo"]
        assert res[r]["ring_agreed"] == res[r]["gloo_agreed"] == res[0]["gloo_agreed"]
    a.close()


def test_the_gate_reports_a_fallback(tmp_path, monkeypatch, capsys):
    """python -m ...shm_ring on a host without a compiler: SHM_RING_FALLBACK with the reason and exit 0 (pd16_job
    records it; the pools will run on Gloo)."""
    monkeypatch.setattr(shm_ring, "_LIBS", None)
    monkeypatch.setenv(nt.NATIVE_DIR_ENV, str(tmp_path / "build"))
    monkeypatch.setenv("CXX", str(tmp_path / "no-such-g++"))
    assert shm_ring.gate_main() == 0
    out = capsys.readouterr().out
    rep = json.loads(next(x for x in out.splitlines() if x.startswith("SHM_RING_FALLBACK ")).split(" ", 1)[1])
    assert "--version failed" in rep["fallback"] and "SHM_RING_OK" not in out, out
    assert out.count("shm ring: FALLBACK to Gloo") == 1 and shm_ring._LIBS is None


def test_a_diverged_rank_is_fatal_for_the_pool(tmp_path):
    a, h = make(3, cap=1 << 20, nidx=16, kmax=8)
    out = run_ring_world(str(tmp_path / "store"), 3, h, _batches(4)[:12], [],
                         dict(check_every=4, diverge=1, diverge_at=5), errors_ok=True)
    assert sorted(out["errors"]) == [0, 1, 2], out["errors"]
    assert all("diverged" in e for e in out["errors"].values()), out["errors"]
    a.close()


def test_local_test_and_the_job_driver_gate(tmp_path, libs):
    """shm_ring.local_test (threads on one served-size ring, over its end), and pd16_job's pre-launch gate: flag off,
    nothing; on, the build and the local test in a subprocess with the service's environment (its report goes to the
    summary); a bad value raises before the service starts; a host that cannot build the library is recorded, not
    failed (every pool will run on Gloo)."""
    import os

    from merlin.serving.qwen3_8_flash_next.service import native_trie as nt
    from merlin.serving.qwen3_8_flash_next.service import pd16_job as J

    rep = shm_ring.local_test(world=4, n=24, libs=libs)
    assert rep["ok"] and rep["wrapped"] and rep["messages"] == 24 and rep["binding"] == "cdll", rep
    env = dict(os.environ, **{nt.NATIVE_DIR_ENV: str(tmp_path / "build")})
    assert J.shm_ring_gate(dict(env, **{shm_ring.RING_ENV: "0"})) is None
    rep = J.shm_ring_gate(dict(env, **{shm_ring.RING_ENV: "exchange,agree"}))
    i = rep["info"]
    assert rep["value"] == "exchange,agree" and i["built"] and i["ok"] and i["path"].startswith(str(tmp_path)), rep
    assert i["payloads"] == i["agrees"] == shm_ring.SELFTEST_N and i["wrapped"] and i["binding"] == "cdll", rep
    assert J.shm_ring_gate(dict(env, **{shm_ring.RING_ENV: "exchange,agree,cdll"}))["info"]["binding"] == "cdll"
    with pytest.raises(ValueError):
        J.shm_ring_gate(dict(env, **{shm_ring.RING_ENV: "1"}))
    rep = J.shm_ring_gate(dict(env, **{shm_ring.RING_ENV: "agree", "CXX": str(tmp_path / "no-such-g++"),
                                       nt.NATIVE_DIR_ENV: str(tmp_path / "build2")}))
    assert "info" not in rep and "no-such-g++" in rep["fallback"], rep
