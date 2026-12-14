"""Plan 57 Job E on CPU: the window steps' PLE rows embedded once per TP group (ple_host.SharedEmbed) instead of once
per TP rank, and the table's residency (HostNgramTable.make_resident).

SharedEmbed runs in tp real processes over one memfd ring passed by the spawn (as the supervisor passes its rings,
service pd_arena.create_rings / export_rings): every rank's result of every step must be bitwise its own full
HostNgramTable.embed (random windows, padded tails, pad windows, EOS, uneven window splits, a step larger than the
ring), the first-call check must refuse a rank whose rows differ, a missing peer must raise within the first-call
limit, not hang, and nothing may be created under /dev/shm (a container's 64 MiB tmpfs: j273's SIGBUS)."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable, SharedEmbed
from merlin.serving.qwen3_8_flash_next.service import pd_arena
from merlin.serving.qwen3_8_flash_next.neuron.ops import fp8 as fp8_ops

EOS = 248044


def fake_table(seed=0, shards=6, rows=3000, dim=160, scale=0.0123):
    """A HostNgramTable over in-memory shards of random E4M3 bytes (test_host_overhead.fake_table)."""
    g = np.random.default_rng(seed)
    t = HostNgramTable.__new__(HostNgramTable)
    t.cfg = SimpleNamespace(eos_token_id=EOS, ngram_size=3, heads_per_ngram=8, split_ngram_parts=shards)
    t.shards = [g.integers(0, 256, (rows, dim), dtype=np.uint8) for _ in range(shards)]
    t.shard_rows, t.dim, t.num_rows = rows, dim, rows * shards
    t.scale = scale
    t.lut = fp8_ops.decode_lut(scale)
    t.multipliers = g.integers(1, 1 << 44, 3, dtype=np.int64)
    sizes = g.integers(rows * shards // 32, rows * shards // 16, 16, dtype=np.int64)
    t.sizes = sizes
    t.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    return t


def windows(step, W, T):
    """The step's window tokens [W, T] and contexts [W, 2] (every rank draws the same): chunks with padded tails,
    a pad window, an EOS inside a chunk."""
    g = np.random.default_rng(1000 + step)
    toks = g.integers(0, 150_000, (W, T))
    ctx = g.integers(0, 150_000, (W, 2))
    for w in range(W):
        n = int(g.integers(0, T + 1))
        toks[w, n:] = 0
        if n == 0:
            ctx[w] = EOS
    if T > 4:
        toks[0, 2] = EOS
    return toks, ctx


def _rank(ring, tp, r, rows, plan, seed, q):
    try:
        fd = pd_arena.attach_fd(ring)  # the descriptor the spawn passed (DupFd), as a served rank's
        t = fake_table(seed)
        sh = SharedEmbed(t, fd, tp, r, rows, log=lambda *a: None, wait_s=60.0, first_wait_s=60.0)
        bad = []
        for step, (W, T) in enumerate(plan):
            toks, ctx = windows(step, W, T)
            got, want = sh.embed(toks, ctx), t.embed(toks, ctx)
            if got.shape != want.shape or not torch.equal(got.view(torch.int16), want.view(torch.int16)):
                bad.append(step)
        q.put((r, "ok", bad, dict(sh.stats, ring=os.readlink(f"/proc/self/fd/{fd}"))))
    except Exception as e:  # noqa: BLE001
        q.put((r, "error", f"{type(e).__name__}: {e}", None))


def shm_names() -> set:
    return {n for n in os.listdir("/dev/shm") if "flashnext" in n} if os.path.isdir("/dev/shm") else set()


def run_group(tp, rows, plan, seeds=None):
    ring = pd_arena.create_rings(1, "flashnext-ple-test-g")[0]
    before = shm_names()
    try:
        ctx = mp.get_context("spawn")  # fork under an xdist worker whose torch threads already ran hangs
        q = ctx.Queue()
        h = pd_arena.handles([ring])[0]
        ps = [ctx.Process(target=_rank, args=(h, tp, r, rows, plan, (seeds or [0] * tp)[r], q)) for r in range(tp)]
        for p in ps:
            p.start()
        out = sorted(q.get(timeout=120) for _ in ps)
        for p in ps:
            p.join(30)
        return out, shm_names() - before
    finally:
        os.close(ring.fd)


@pytest.mark.parametrize("tp, plan", [
    (4, [(4, 64)] * 7),  # the served shape: 4 windows per chip, one per TP rank
    (4, [(3, 64), (6, 32), (4, 64), (1, 128)]),  # uneven splits: a rank with no window, a 1-window step
    (2, [(4, 64), (8, 64), (4, 64)]),  # (8, 64): 512 rows > the 256-row ring, embedded locally on every rank
])
def test_shared_rows_are_bitwise_each_ranks_own_embed(tp, plan):
    out, new_shm = run_group(tp, 256, plan)
    for r, status, bad, stats in out:
        assert status == "ok" and bad == [], (r, status, bad)
        assert stats["calls"] == len(plan) and stats["local"] == sum(W * T > 256 for W, T in plan), stats
        assert stats["ring"].startswith("/memfd:flashnext-ple-test-g0"), stats  # every rank maps the one memfd
    assert new_shm == set(), new_shm  # nothing under /dev/shm


def test_first_call_check_refuses_a_rank_with_other_rows():
    out, _ = run_group(4, 256, [(4, 64)], seeds=[0, 0, 0, 1])  # rank 3 reads another table
    assert all(status == "error" and "check failed" in msg for _, status, msg, _ in out), out


def test_a_missing_peer_raises_within_the_first_call_limit_and_later_the_step_limit():
    """j273: ranks waited 900 s at the first call for peers dead of SIGBUS. The first call (the check) now gives up
    after first_wait_s; a later step after wait_s."""
    t = fake_table()
    ring = pd_arena.create_rings(1, "flashnext-ple-test-g")[0]
    try:
        sh = SharedEmbed(t, ring.fd, 2, 0, 256, log=lambda *a: None, wait_s=0.6, first_wait_s=0.2)
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="TP peers missing at step 1 after 0 s"):
            sh.embed(*windows(0, 4, 64))
        assert time.perf_counter() - t0 < 5
        sh.checked = True  # past the check (as if the peer had come): the step limit applies
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="TP peers missing at step 2 after 1 s"):
            sh.embed(*windows(1, 4, 64))
        assert 0.6 <= time.perf_counter() - t0 < 5
        assert sh.path.startswith("PLE ring fd ") and "/memfd:flashnext-ple-test-g0" in sh.path, sh.path
    finally:
        os.close(ring.fd)


def test_make_resident_populates_and_locks(tmp_path):
    """A file-backed shard (the checkpoint's np.memmap): populated, and locked when the memlock limit allows it."""
    t = fake_table()
    path = tmp_path / "shard.bin"
    path.write_bytes(np.random.default_rng(3).integers(0, 256, 3000 * 160, dtype=np.uint8).tobytes())
    t.shards = [np.memmap(path, dtype=np.uint8, mode="r", shape=(3000, 160))]
    logs = []
    rep = t.make_resident(lock=True, log=logs.append)
    assert rep["bytes"] == 480_000 and rep["populated"] == 480_000, rep
    assert rep["locked"] == 480_000 or any(e.startswith("mlock") for e in rep["errors"]), rep
    assert logs and logs[0].startswith("PLE table resident: 0.0 of 0.0 GB populated")
    rep = t.make_resident(lock=False, log=logs.append)
    assert rep["locked"] == 0 and rep["populated"] == 480_000


def test_prefetched_windows_are_reused_bitwise_and_self_checked():
    """PLE prefetch (plan 57 Job E): windows embedded ahead on the table's prefetch thread are reused at the next build
    only on an exact tokens + context match, the rest embedded there; the output is bitwise embed's. A newer job's
    windows replace the older ones; the first PREFETCH_CHECKS builds that reuse rows compare the whole step with a
    fresh embed and raise on a difference."""
    t = fake_table(3)
    nt, nc = windows(1, 4, 64)
    want = t.embed(nt, nc).view(torch.int16)
    assert torch.equal(t.embed_windows(nt, nc).view(torch.int16), want)  # no prefetch yet: embed
    t.prefetch_windows(nt[:3], nc[:3])  # three of the step's four windows guessed
    t.prefetch_windows(nt[:0], nc[:0])  # nothing to embed: no job
    assert torch.equal(t.embed_windows(nt, nc).view(torch.int16), want)
    ps = t.pf_stats
    assert (ps["jobs"], ps["windows"], ps["hits"], ps["misses"], ps["checked"]) == (1, 3, 3, 1, 1), ps
    c2 = nc.copy()
    c2[:, 0] += 1  # the same tokens after another context: no reuse
    t.prefetch_windows(nt, c2)
    assert torch.equal(t.embed_windows(nt, nc).view(torch.int16), want)
    assert (ps["hits"], ps["misses"], ps["checked"]) == (3, 5, 1), ps
    t.prefetch_windows(nt, nc)
    rows, _ = t._pf["futs"][-1].result()
    next(iter(rows.values()))[3] ^= 1  # a reused row corrupted: the self-test (one check left) refuses it
    with pytest.raises(RuntimeError, match="PLE prefetch: reused rows"):
        t.embed_windows(nt, nc)
    t.prefetch_windows(nt, nc)  # past the checks: reused as is (the key pins the inputs)
    assert torch.equal(t.embed_windows(nt, nc).view(torch.int16), want) and ps["hits"] == 3 + 4 + 4
