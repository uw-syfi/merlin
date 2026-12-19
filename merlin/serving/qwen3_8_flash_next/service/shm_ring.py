"""Plan 121 step 1: the P/D pools' shared-memory control ring (the profile's shm_ring; FLASHNEXT_SHM_RING overrides).

Today a pool's record exchange (replica.RecordExchange) is two Gloo broadcasts per step (the payload's length, then
the payload) and a prefill pool's export agree (pd_rank.agree_flags) one Gloo all_reduce(MIN). Every Gloo call
releases the GIL (taking it back waits up to the 5 ms switch interval behind another thread), a follower allocates a
receive tensor per payload (torch.empty drops the GIL too), and the broadcast tree makes leaves wait for their
parents. The ring carries both through one memfd per pool (native/shmring.cpp), created by the supervisor (`create`)
and handed to the pool's ranks like the PLE rings (RankSpec.shm_ring):
- exchange: the leader writes each exchange's payload (the exact bytes it would broadcast) as one message with its
  length and crc32; every follower copies it out (bytes: what Gloo's path hands the parser), checks the crc32 and marks
  it consumed. One writer and one sequence give every rank the same payloads in the same order. A payload larger than
  half the ring goes through Gloo's broadcast as today (its message carries its length and crc32, checked after).
- agree: each rank writes its flags into its slot; the last arriver computes the MIN: all_reduce(MIN)'s result. A
  call with more than KMAX flags goes through Gloo (every rank has the same count).
Every entry point is called through ctypes.CDLL, so each call releases the GIL and takes it back (the operator
addendum's binding; plan 121's contention bench, j746, chose it over ctypes.PyDLL's). Waits spin for at most SPIN_US
(30 us, without the GIL), then sleep on a futex in SLICE_S slices, checking the deadline (torch.distributed's default
timeout, as the Gloo calls) and Python's signals between slices. The flag's word "cdll" (j754's value) is accepted and
changes nothing.

Safety:
- start-up (`setup`, every rank of the pool, before the warm-up): a Gloo vote that every rank attached the ring (built
  the library, mapped the memfd, checked its header); then the self-test: SELFTEST_N payloads (over the ring's end:
  the supervisor starts the writer's head SELFTEST_WRAP bytes before it) and SELFTEST_N agrees, each through the ring
  and through Gloo, compared with the expected values on every rank; then a Gloo all_reduce(MIN) of the verdicts
  picks the pool's transport. Any failure on any rank (a host that cannot build or load the library included): Gloo
  for the whole run, logged (ready info `shm_ring`).
- runtime: a timeout, a crc32 mismatch, a sequence gap or an agree whose ranks sent different flag counts raises
  RingError (fatal, with a diagnostic) after aborting the ring, so the pool's other ranks stop at once instead of
  waiting for their timeout; every CHECK_EVERY exchanges one Gloo all_reduce of every rank's (messages, payload digest,
  agrees, agree digest) cross-checks the pool (FLASHNEXT_SHM_RING_CHECK_EVERY), and a mismatch is fatal.
The library is plan 114's build (native_trie.build: g++ -O3 -shared -fPIC -std=c++17, a sha-tagged file in the build
directory under flock). `python -m ...shm_ring` (gate_main) builds it, loads it and runs local_test (a pool of threads
on one ring): pd16_job.shm_ring_gate runs that before the service starts. It prints SHM_RING_FALLBACK when this host
cannot build or load the library (the pools will run on Gloo).
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import random
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

from . import native_trie, pd_arena

RING_ENV = "FLASHNEXT_SHM_RING"  # comma-separated parts: exchange, agree ("cdll" is accepted); "" / "0": none
CHECK_ENV = "FLASHNEXT_SHM_RING_CHECK_EVERY"  # exchanges between two Gloo cross-checks of the pool (default 256)
PARTS = ("exchange", "agree")
BINDING = "cdll"  # every entry point through ctypes.CDLL (the GIL released during each call)
SRC = Path(__file__).resolve().parent / "native" / "shmring.cpp"
ABI_VERSION = 1
MAGIC = 0x31474E4952534E46  # "FNSRING1"
VERSION = 1
RING_BYTES = 64 << 20  # the message ring of each pool
NIDX = 256  # messages a follower may lag
KMAX = 256  # flags per agree through the ring
SPIN_US = 30
SLICE_S = 0.05
CHECK_EVERY = 256
SELFTEST_N = 64
SELFTEST_WRAP = 1 << 20  # the writer's head starts this far before the ring's end: the self-test crosses it
SELFTEST_TIMEOUT_S = 60.0
F_BIG = 1

# header offsets (native/shmring.cpp)
O_MAGIC, O_VERSION, O_WORLD, O_CAP, O_NIDX, O_KMAX = 0, 8, 12, 16, 24, 28
O_IDX, O_AGREE, O_DATA, O_TOTAL, O_WSEQ, O_WHEAD = 32, 40, 48, 56, 64, 72
O_ABORT, O_RSEQ, LINE, ENTRY = 192, 576, 64, 32

E_FULL, E_ABORT, E_SEQ, E_ARG, E_HDR, E_FLAGS = -1, -2, -3, -4, -5, -6
E_TIMEOUT, E_CRC, E_DIVERGED, E_PEER = -100, -101, -102, -103  # raised from Python (abort codes)
ERRORS = {E_FULL: "the ring is full", E_ABORT: "aborted", E_SEQ: "a sequence gap (an index slot holds another "
          "message, or an agree saw more arrivals than ranks)", E_ARG: "a bad argument", E_HDR: "a header mismatch",
          E_FLAGS: "an agree whose ranks sent different flag counts", E_TIMEOUT: "a timeout", E_CRC: "a crc32 mismatch",
          E_DIVERGED: "ranks diverged (digest cross-check)", E_PEER: "a peer's failure"}


class RingError(RuntimeError):
    pass


class RingBuildError(RingError):
    """This host cannot build or load the ring's library (no compiler, a failed compile, a build directory that cannot
    be created or written, a failed dlopen): the pools run on Gloo."""


def ring_parts(env=None, default=None) -> frozenset:
    """FLASHNEXT_SHM_RING -> its parts: a comma-separated subset of PARTS (the word "cdll", the one binding, is
    accepted: j754's value); "", "0", "off": no ring. Unset: `default`, the deployment profile's shm_ring (the same
    words, as a sequence or one string; None: no ring). A variable that is set wins even when empty, as the ranks read
    it (supervisor.rank_env exports only what the service's environment does not hold), so the supervisor creates the
    rings exactly when the ranks attach them. Anything else raises ValueError."""
    v = (os.environ if env is None else env).get(RING_ENV)
    if v is None and default is not None:
        v = default if isinstance(default, str) else ",".join(default)
    v = (v or "").strip().lower()
    if v in ("", "0", "off", "false", "none"):
        return frozenset()
    words = [w.strip() for w in v.split(",") if w.strip()]
    parts = frozenset(w for w in words if w in PARTS)
    if not parts or any(w not in PARTS and w != BINDING for w in words):
        raise ValueError(f"{RING_ENV}={v!r}: expected a comma-separated subset of {', '.join(PARTS)}")
    return parts


def check_every_of(env=None) -> int:
    v = ((os.environ if env is None else env).get(CHECK_ENV) or "").strip()
    n = int(v) if v else CHECK_EVERY
    if n < 1:
        raise ValueError(f"{CHECK_ENV}={v!r}: expected exchanges >= 1")
    return n


def _up(x: int, a: int = LINE) -> int:
    return (x + a - 1) // a * a


def layout(world: int, cap: int = RING_BYTES, nidx: int = NIDX, kmax: int = KMAX) -> dict:
    if world < 1 or cap < 2 * LINE or cap % LINE or nidx < 2 or kmax < 0:
        raise ValueError(f"shm ring layout: world {world}, cap {cap}, nidx {nidx}, kmax {kmax}")
    idx = _up(O_RSEQ + LINE * world)
    agree = _up(idx + ENTRY * nidx)
    data = _up(agree + 8 * (2 * world * (kmax + 1) + 2 * kmax))
    return dict(world=world, cap=cap, nidx=nidx, kmax=kmax, idx=idx, agree=agree, data=data, total=data + cap)


def stamp(view, geo: dict, head: int = 0) -> None:
    """Write a fresh ring's header into `view` (zeros elsewhere: no message, no agree); the writer's head at `head`."""
    struct.pack_into("<QIIQII", view, 0, MAGIC, VERSION, geo["world"], geo["cap"], geo["nidx"], geo["kmax"])
    struct.pack_into("<QQQQ", view, O_IDX, geo["idx"], geo["agree"], geo["data"], geo["total"])
    struct.pack_into("<Q", view, O_WHEAD, head)
    struct.pack_into("<Ii", view, O_ABORT, 0, -1)


def create(world: int, name: str, cap: int = RING_BYTES, nidx: int = NIDX, kmax: int = KMAX,
           head: int | None = None) -> pd_arena.Arena:
    """The supervisor's ring for a pool of `world` ranks: a memfd, sized and stamped (pages are touched as used)."""
    geo = layout(world, cap, nidx, kmax)
    fd = pd_arena.memfd_create(name)
    os.ftruncate(fd, geo["total"])
    a = pd_arena.Arena(0, geo["total"], fd).map()
    stamp(a.view, geo, cap - SELFTEST_WRAP if head is None and cap > 2 * SELFTEST_WRAP else head or 0)
    return a


# ---------------------------------------------------------------------------------------------- the library
_P, _I, _U = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint32
_SIGS = dict(sr_abi_version=([], _I), sr_check=([_P, _I, _I], _I), sr_publish=([_P, ctypes.c_char_p, _I, _U, _U], _I),
             sr_space_token=([_P], _I),
             sr_read=([_P, _I, _I, _P], _I), sr_consume=([_P, _I, _I], _I), sr_agree=([_P, _I, _I, _P, _I, _I, _P], _I),
             sr_agree_wait=([_P, _I, _I, _I, _P], _I), sr_abort=([_P, _I, _I], _I), sr_abort_state=([_P, _P], _I),
             sr_space_sleep=([_P, _I, _I], _I), sr_sleep=([_P, _I, _I], _I), sr_agree_sleep=([_P, _I, _I], _I))
_LOCK = threading.Lock()
_LIBS = None


def load(log=None) -> tuple:
    """(lib, build record): the ring library through ctypes.CDLL, built once per host (plan 114's native_trie.build:
    shmring-<tag>.so) and loaded once per process. RingBuildError when this host cannot build or load it."""
    global _LIBS
    with _LOCK:
        if _LIBS is None:
            try:
                rec = native_trie.build(SRC, name="shmring")
            except (native_trie.NativeBuildError, OSError) as e:
                raise RingBuildError(f"{RING_ENV}: cannot build {SRC.name}: {e}") from e
            except native_trie.NativeTrieError as e:
                raise RingError(f"{RING_ENV}: building {SRC.name} failed: {e}") from e
            try:
                lib = ctypes.CDLL(rec["path"])
            except OSError as e:
                raise RingBuildError(f"{RING_ENV}: cannot load {rec['path']}: {e}") from e
            for name, (args, res) in _SIGS.items():
                fn = getattr(lib, name)
                fn.argtypes, fn.restype = args, res
            if lib.sr_abi_version() != ABI_VERSION:
                raise RingError(f"{RING_ENV}: {rec['path']} has ABI {lib.sr_abi_version()}, this module needs "
                                f"{ABI_VERSION}")
            _LIBS = (lib, rec)
            if log is not None:
                log(f"shm ring: {rec['path']} ({rec['version']}; {'built' if rec['built'] else 'cached'} in "
                    f"{rec['s']} s)")
        return _LIBS


def default_timeout_s() -> float:
    from torch.distributed.constants import default_pg_timeout

    return default_pg_timeout.total_seconds()


class ShmRing:
    """A rank's view of its pool's ring: publish / receive (exchange), agree, cross_check (Gloo), abort."""

    def __init__(self, handle, rank: int, world: int, spin_us: int | None = None, timeout_s: float | None = None,
                 libs=None):
        self.lib, self.build = libs or load()
        self.rank, self.world, self.leader = rank, world, rank == 0
        fd = pd_arena.attach_fd(handle)
        try:
            self.mm = mmap.mmap(fd, handle.nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self.nbytes = handle.nbytes
        self.cbuf = (ctypes.c_char * self.nbytes).from_buffer(self.mm)
        self.base = ctypes.addressof(self.cbuf)
        if self.lib.sr_check(self.base, self.nbytes, world) != 0:
            got = struct.unpack_from("<QIIQ", self.mm, 0)
            self.close()
            raise RingError(f"{RING_ENV}: the ring's header {got} does not match ABI {ABI_VERSION}, {self.nbytes} B "
                            f"and {world} ranks")
        self.cap, self.nidx, self.kmax = (struct.unpack_from("<Q", self.mm, O_CAP)[0],
                                          *struct.unpack_from("<II", self.mm, O_NIDX))
        self.max_msg = self.cap // 2
        self.spin_ns = 1000 * (SPIN_US if spin_us is None else spin_us)
        self.slice_ns = int(SLICE_S * 1e9)
        self.timeout_s = default_timeout_s() if timeout_s is None else timeout_s
        self.seq = 0  # messages published (leader) or consumed (followers)
        self.gen = 0  # agrees
        self.digest = self.adigest = 0
        self.ent = (ctypes.c_int64 * 4)()
        self.st = (ctypes.c_int64 * 3)()
        self.ain = (ctypes.c_int64 * max(1, self.kmax))()
        self.aout = (ctypes.c_int64 * max(1, self.kmax))()
        self.counters = dict(messages=0, bytes=0, big=0, sleeps=0, full=0, agrees=0, agree_sleeps=0, checks=0)
        self.check_every = check_every_of()  # exchanges between two cross-checks (RecordExchange._exchange_ring)

    # -------------------------------------------------------------------------------------------- errors
    def abort(self, code: int) -> None:
        self.lib.sr_abort(self.base, self.rank, code)

    def aborted(self) -> tuple | None:
        """(rank, code) of the ring's abort, or None."""
        return (int(self.st[1]), int(self.st[2])) if self.lib.sr_abort_state(self.base, self.st) else None

    def fail(self, code: int, what: str):
        """Abort the ring (the pool's other ranks stop at once) and raise RingError."""
        prior = self.aborted()
        self.abort(code)
        if prior is not None and code in (E_ABORT, E_PEER):
            raise RingError(f"{RING_ENV} (rank {self.rank}/{self.world}): {what}: aborted by rank {prior[0]} "
                            f"({ERRORS.get(prior[1], prior[1])})")
        raise RingError(f"{RING_ENV} (rank {self.rank}/{self.world}): {what}: {ERRORS.get(code, code)}")

    # -------------------------------------------------------------------------------------------- exchange
    def _note(self, seq: int, n: int, crc: int) -> None:
        self.digest = zlib.crc32(struct.pack("<QQI", seq, n, crc), self.digest)
        c = self.counters
        c["messages"] += 1
        c["bytes"] += n

    def publish(self, payload: bytes, big: bool = False) -> int:
        """The leader: payload as message seq + 1 (big: its length and crc32 only; the bytes go through Gloo)."""
        n, crc, flags = len(payload), zlib.crc32(payload), F_BIG if big else 0
        lib = self.lib
        r = lib.sr_publish(self.base, payload, n, crc, flags)
        if r == E_FULL:  # back-pressure: a follower still holds the space; sleep until one consumes
            deadline = time.monotonic() + self.timeout_s
            while True:
                token = lib.sr_space_token(self.base)
                r = lib.sr_publish(self.base, payload, n, crc, flags)
                if r != E_FULL:
                    break
                self.counters["full"] += 1
                if time.monotonic() > deadline:
                    self.fail(E_TIMEOUT, f"message {self.seq + 1}: no space for {self.timeout_s:.0f} s")
                if lib.sr_space_sleep(self.base, token, self.slice_ns) < 0:
                    self.fail(E_ABORT, f"waiting for space for message {self.seq + 1}")
        if r < 0:
            self.fail(r, f"publishing message {self.seq + 1} ({n} B)")
        if r != self.seq + 1:
            self.fail(E_SEQ, f"published message {r} after {self.seq}")
        self.seq = r
        self.counters["big"] += int(big)
        self._note(r, n, crc)
        return r

    def receive(self) -> tuple:
        """A follower: the next message, (payload bytes, or None for a big one, its length, its crc32)."""
        want = self.seq + 1
        ent, lib = self.ent, self.lib
        r = lib.sr_read(self.base, want, self.spin_ns, ent)
        if r == 0:
            self.counters["sleeps"] += 1
            deadline = time.monotonic() + self.timeout_s
            while r == 0:
                r = lib.sr_sleep(self.base, want, self.slice_ns)
                if r == 1:
                    r = lib.sr_read(self.base, want, 0, ent)
                elif r == 0 and time.monotonic() > deadline:
                    self.fail(E_TIMEOUT, f"no message {want} from the leader in {self.timeout_s:.0f} s")
        if r < 0:
            self.fail(r, f"reading message {want}")
        off, n, crc, flags = ent
        payload = None
        if not flags & F_BIG:
            payload = self.mm[off:off + n]
            if zlib.crc32(payload) != crc:
                self.fail(E_CRC, f"message {want} ({n} B at {off})")
        lib.sr_consume(self.base, self.rank, want)
        self.seq = want
        self.counters["big"] += int(payload is None)
        self._note(want, n, crc)
        return payload, n, crc

    def check_big(self, raw: bytes, crc: int) -> None:
        """A big message's bytes, received through Gloo: the crc32 its ring message carries (a mismatch: fatal)."""
        if zlib.crc32(raw) != crc:
            self.fail(E_CRC, f"message {self.seq} ({len(raw)} B through Gloo)")

    # -------------------------------------------------------------------------------------------- agree
    def agree(self, flags: list) -> list:
        """Every rank's flags MIN-reduced element-wise (all_reduce(MIN)); at most kmax flags."""
        k = len(flags)
        if k > self.kmax:
            raise ValueError(f"shm ring agree: {k} flags > {self.kmax}")
        self.gen += 1
        g, ain, aout, lib = self.gen, self.ain, self.aout, self.lib
        for i, f in enumerate(flags):
            ain[i] = f
        r = lib.sr_agree(self.base, self.rank, g, ain, k, self.spin_ns, aout)
        if r == 0:
            self.counters["agree_sleeps"] += 1
            deadline = time.monotonic() + self.timeout_s
            while r == 0:
                r = lib.sr_agree_sleep(self.base, g, self.slice_ns)
                if r == 1:
                    r = lib.sr_agree_wait(self.base, g, k, 0, aout)
                elif r == 0 and time.monotonic() > deadline:
                    self.fail(E_TIMEOUT, f"agree {g}: not every rank arrived in {self.timeout_s:.0f} s")
        if r < 0:
            self.fail(r, f"agree {g} ({k} flags)")
        out = aout[:k]
        self.adigest = zlib.crc32(struct.pack(f"<QQ{k}q", g, k, *out), self.adigest)
        self.counters["agrees"] += 1
        return out

    # -------------------------------------------------------------------------------------------- cross-check
    def state(self) -> list:
        return [self.seq, self.digest, self.gen, self.adigest]

    def cross_check(self) -> None:
        """One Gloo all_reduce over the pool: every rank consumed the same messages and agrees (a mismatch: fatal)."""
        import torch
        import torch.distributed as dist

        v = self.state()
        t = torch.tensor(v + [-x for x in v], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        lo = t.tolist()
        if lo[:4] != [-x for x in lo[4:]]:
            self.fail(E_DIVERGED, f"min {lo[:4]} max {[-x for x in lo[4:]]}, this rank {v}")
        self.counters["checks"] += 1

    def info(self) -> dict:
        return dict(binding=BINDING, nbytes=self.nbytes, cap=self.cap, max_msg=self.max_msg, nidx=self.nidx,
                    kmax=self.kmax, spin_us=self.spin_ns // 1000, slice_ms=self.slice_ns // 1_000_000,
                    timeout_s=self.timeout_s,
                    check_every=self.check_every,
                    seq=self.seq, gen=self.gen, **self.counters)

    def close(self) -> None:
        self.cbuf = None
        try:
            self.mm.close()
        except BufferError:
            pass


# ---------------------------------------------------------------------------------------------- start-up
def _payloads(seed: int, n: int) -> list:
    """The self-test's payloads (the same on every rank): edge sizes, then sizes up to 256 KiB."""
    rnd = random.Random(seed)
    sizes = [0, 1, 63, 64, 65, 4095, 4096, 4097]
    sizes += [rnd.randrange(0, 1 << 18) for _ in range(max(0, n - len(sizes)))]
    return [rnd.randbytes(s) for s in sizes[:n]]


def _agree_flags(seed: int, i: int, world: int, kmax: int) -> list:
    """The self-test's agree i: every rank's flags (rank r's at [r]): 0/1 flags and a few int64 extremes."""
    rnd = random.Random(seed * 1_000_003 + i)
    k = min(kmax, rnd.choice([0, 1, 2, 3, 7, 32, kmax]) if i < 7 else rnd.randrange(0, 41))
    vals = (0, 1, 1, 1, -(1 << 63), (1 << 63) - 1, -1, 2)
    return [[rnd.choice(vals) for _ in range(k)] for _ in range(world)]


def self_test(ring: ShmRing | None, rank: int, world: int, n: int = SELFTEST_N, seed: int = 121) -> dict:
    """SELFTEST_N payloads and agrees through the ring (unless `ring` is None: this rank failed to attach, or an
    earlier step failed) and through Gloo, each compared with its expected value on this rank. Every Gloo call is made
    whatever happens to the ring, so the ranks' collectives stay aligned; a ring failure aborts the ring, so the
    other ranks' ring waits end at once. Returns this rank's verdict and evidence."""
    import torch
    import torch.distributed as dist

    t0 = time.perf_counter()
    err, ok_ring, ok_gloo, nbytes = None, ring is not None, True, 0

    def ring_step(fn, what):
        nonlocal ok_ring, err
        if not ok_ring:
            return None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - the verdict says it; the pool falls back to Gloo
            ok_ring, err = False, f"{what}: {type(e).__name__}: {e}"
            if ring is not None:
                ring.abort(E_PEER)
            return None

    for i, p in enumerate(_payloads(seed, n)):
        nbytes += len(p)
        if rank == 0:
            ring_step(lambda: ring.publish(p), f"payload {i}")
            dist.broadcast(torch.frombuffer(bytearray(p), dtype=torch.uint8) if p else
                           torch.empty(0, dtype=torch.uint8), 0)
        else:
            got = ring_step(lambda: ring.receive(), f"payload {i}")
            if got is not None and (got[0] != p or got[1] != len(p)):
                ok_ring, err = False, f"payload {i}: the ring's {got[1]} B differ from the expected {len(p)} B"
                ring.abort(E_PEER)
            buf = torch.empty(len(p), dtype=torch.uint8)
            dist.broadcast(buf, 0)
            ok_gloo &= buf.numpy().tobytes() == p
    for i in range(n):
        allf = _agree_flags(seed, i, world, ring.kmax if ring is not None else KMAX)
        want = [min(v[j] for v in allf) for j in range(len(allf[0]))] if allf and allf[0] else []
        mine = allf[rank]
        got = ring_step(lambda: ring.agree(mine), f"agree {i}")
        if got is not None and got != want:
            ok_ring, err = False, f"agree {i}: the ring's {got} differ from the expected {want}"
            ring.abort(E_PEER)
        t = torch.tensor(mine, dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        ok_gloo &= t.tolist() == want
    return dict(ok=ok_ring and ok_gloo, ring=ok_ring, gloo=ok_gloo, error=err, payloads=n, bytes=nbytes, agrees=n,
                s=round(time.perf_counter() - t0, 3))


def _vote(ok: bool) -> bool:
    import torch
    import torch.distributed as dist

    t = torch.tensor([int(ok)], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def setup(handle, rank: int, world: int, parts: frozenset, log=None, n: int = SELFTEST_N) -> tuple:
    """Every rank of a pool, before the warm-up (Gloo collectives: the same call on every rank): the ring attached,
    self-tested and voted on. Returns (ring or None: Gloo for the whole run, ready info). On a fallback the leader logs
    one line, and so does every other rank that failed itself (its reason)."""
    t0 = time.perf_counter()
    ring, err = None, None
    try:
        ring = ShmRing(handle, rank, world, timeout_s=SELFTEST_TIMEOUT_S, libs=load(log=log if rank == 0 else None))
    except Exception as e:  # noqa: BLE001 - the vote below decides; this rank's reason goes to the ready info
        err = f"attach: {type(e).__name__}: {e}"
    attached = _vote(ring is not None)
    rep = self_test(ring if attached else None, rank, world, n=n)
    ok = attached and _vote(rep["ok"])
    info = dict(parts=sorted(parts), binding=BINDING, transport="ring" if ok else "gloo", attached=attached,
                self_test=dict(rep, error=err or rep["error"]), s=round(time.perf_counter() - t0, 3))
    if ring is not None:
        info["build"] = dict(sha256=ring.build["sha256"], compiler=ring.build["version"], built=ring.build["built"],
                             s=ring.build["s"])
    if not ok:
        if ring is not None:
            ring.close()
        mine = info["self_test"]["error"]
        if log is not None and (rank == 0 or mine):
            why = f"rank {rank}: {mine}" if mine else "another rank failed (the vote)"
            log(f"shm ring: FALLBACK to Gloo for the whole run ({why})")
        return None, info
    ring.timeout_s = default_timeout_s()  # the self-test's short timeout ends here
    info.update(ring.info())
    if log is not None and rank == 0:
        log(f"shm ring: {sorted(parts)} through the ring ({world} ranks, {ring.cap >> 20} MiB, spin "
            f"{ring.spin_ns // 1000} us); self-test passed: {rep}")
    return ring, info


def local_test(world: int = 3, n: int = SELFTEST_N, seed: int = 121, libs=None) -> dict:
    """The job driver's gate (pd16_job.shm_ring_gate: python -m ...shm_ring): the library built and loaded here, and a
    pool of `world` ranks as threads of this process on one ring of the served size: self_test's payloads (over the
    ring's end) and agrees, each compared with its expected value on every rank. RingError on any difference."""
    libs = libs or load()
    t0 = time.perf_counter()
    arena = create(world, "flashnext-ring-gate")
    h = pd_arena.handles([arena], spawning=False)[0]
    rings = [ShmRing(h, r, world, timeout_s=SELFTEST_TIMEOUT_S, libs=libs) for r in range(world)]
    pays, errs = _payloads(seed, n), [None] * world

    def run(r: int) -> None:
        ring = rings[r]
        try:
            for i, p in enumerate(pays):
                if r == 0:
                    ring.publish(p)
                elif ring.receive()[0] != p:
                    raise RingError(f"payload {i} ({len(p)} B) differs")
            for i in range(n):
                allf = _agree_flags(seed, i, world, ring.kmax)
                want = [min(v[j] for v in allf) for j in range(len(allf[0]))] if allf and allf[0] else []
                got = ring.agree(allf[r])
                if got != want:
                    raise RingError(f"agree {i}: {got} differ from the expected {want}")
        except Exception as e:  # noqa: BLE001 - reported below; the abort ends the other ranks' waits
            errs[r] = f"rank {r}: {type(e).__name__}: {e}"
            ring.abort(E_PEER)

    ts = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(2 * SELFTEST_TIMEOUT_S)
    hung = [r for r, t in enumerate(ts) if t.is_alive()]
    info = rings[0].info()
    wrapped = struct.unpack_from("<Q", arena.view, O_WHEAD)[0] > rings[0].cap
    if not hung:
        for ring in rings:
            ring.close()
        arena.close()
    errs = [e for e in errs if e] + [f"rank {r} hung" for r in hung]
    if errs or not wrapped:
        raise RingError(f"{RING_ENV}: the local test failed: {'; '.join(errs) or 'the payloads did not cross the end'}")
    b = libs[1]
    return dict(ok=True, binding=BINDING, world=world, payloads=n, agrees=n, bytes=sum(map(len, pays)), wrapped=wrapped,
                path=b["path"], sha256=b["sha256"], version=b["version"], built=b["built"], build_s=b["s"],
                s=round(time.perf_counter() - t0, 3), messages=info["messages"])


def gate_main() -> int:
    """python -m ...shm_ring (pd16_job.shm_ring_gate): build, load and test here. Prints SHM_RING_OK {local_test's
    report}, or SHM_RING_FALLBACK {"fallback": the reason} when this host cannot build or load the library (the pools
    will run on Gloo); SHM_RING_FAIL and exit 1 when the library fails its test."""
    t0 = time.perf_counter()
    try:
        libs = load(log=print)
    except RingBuildError as e:
        print(f"shm ring: FALLBACK to Gloo (every pool): {native_trie.one_line(e)}", flush=True)
        print("SHM_RING_FALLBACK", json.dumps(dict(fallback=str(e), s=round(time.perf_counter() - t0, 3))),
              flush=True)
        return 0
    try:
        rep = local_test(libs=libs)
    except Exception as e:  # noqa: BLE001 - the gate fails the job with this
        print(f"SHM_RING_FAIL {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("SHM_RING_OK", json.dumps(rep, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(gate_main())
