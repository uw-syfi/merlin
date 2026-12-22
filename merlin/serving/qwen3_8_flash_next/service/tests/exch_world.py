"""A small gloo world of spawn processes for replica.RecordExchange and pd_rank.agree_flags (plan 121).

- rank_main / run_world (test_exch_hdr_np.py, step 0a): rank 0 feeds its inbox with fixed record batches (poll
  drain), every rank exchanges them, one exchange per batch, and returns what it parsed and the header tensor's bytes
  after each exchange. `runs[rank]` lists the rank's FLASHNEXT_EXCH_HDR_NP setting (hdr_np) for each run: one
  RecordExchange per run on the same world, so ranks may differ within a run.
- sync_main / run_sync_world (test_cpu_diag.py, step 0b): FLASHNEXT_CPU_DIAG on in every rank (cpu_diag.start, its
  directory shared), then `steps` steps of one exchange (a record on odd steps) and one agree_flags each, with
  per-step injected lateness `delays[k] = ({rank: s before the exchange}, {rank: s before the agree})`; the ranks
  close their diagnostics, so every call's stamps reach DIR/cpu_diag/sync/pool_r<rank>.jsonl.
- ring_main / run_ring_world (test_shm_ring.py, step 1): FLASHNEXT_SHM_RING's start-up (shm_ring.setup: attach, vote,
  self-test against Gloo, vote) on a ring the test created, then the same record batches and agrees through the
  ring (RecordExchange(ring=...), pd_rank.ring_agree) and through Gloo, per rank; `fault` injects one rank's failure
  (a bad handle, a wrong self-test payload, a diverged digest).
- ring_proc_main / run_ring_procs (test_shm_ring.py): processes on a ring without Gloo: the leader publishes the
  payloads, every follower receives them (optional pauses), every rank runs the agrees; returns what each rank saw.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import time


def _torch():
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def rank_main(rank: int, world: int, store: str, runs: list, batches: list, q) -> None:
    _torch()
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.replica import RecordExchange

    out = []
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        try:
            for hdr_np in runs[rank]:
                inbox = queue.Queue() if rank == 0 else None
                exch = RecordExchange(rank == 0, inbox, parse=parse_pd_records, hdr_np=hdr_np)
                got, hdrs = [], []
                for batch in batches:
                    if rank == 0:
                        for r in batch:
                            inbox.put(json.dumps(r).encode())
                    got.append(exch.exchange(False))
                    hdrs.append(exch.header.numpy().tobytes())
                same = exch.hdr is None or exch.hdr.__array_interface__["data"][0] == exch.header.data_ptr()
                out.append(dict(hdr_np=exch.hdr is not None, got=got, hdrs=hdrs, view_is_tensor=same))
        finally:
            dist.destroy_process_group()
        q.put((rank, out, None))
    except Exception as e:  # noqa: BLE001 - reported to the test
        q.put((rank, out, f"{type(e).__name__}: {e}"))


def sync_main(rank: int, world: int, store: str, log_dir: str, steps: int, delays: list, q) -> None:
    _torch()
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service import cpu_diag
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import agree_flags, parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.replica import RecordExchange

    out = dict(got=[], agreed=[])
    try:
        D = cpu_diag.start(log_dir, f"pool_r{rank}", env={cpu_diag.ENV: "1", cpu_diag.STACK_HZ_ENV: "0",
                                                         cpu_diag.PERIOD_ENV: "0.3", cpu_diag.SYNC_ENV: "1"})
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        try:
            inbox = queue.Queue() if rank == 0 else None
            exch = RecordExchange(rank == 0, inbox, parse=parse_pd_records)
            for k in range(steps):
                before_x, before_a = delays[k]
                if rank == 0 and k % 2:
                    inbox.put(json.dumps(dict(op="cancel", rid=k)).encode())
                time.sleep(before_x.get(rank, 0.0))
                out["got"].append(exch.exchange(False))
                time.sleep(before_a.get(rank, 0.0))
                out["agreed"].append(agree_flags([1, int(rank % 2 == 0), 1]))
        finally:
            dist.destroy_process_group()
        D.close()
        D.thread.join(10)
        out["diag_errors"] = D.counters.get("diag_errors", 0)
        q.put((rank, out, None))
    except Exception as e:  # noqa: BLE001 - reported to the test
        q.put((rank, out, f"{type(e).__name__}: {e}"))


def ring_main(rank: int, world: int, store: str, handle, batches: list, agrees: list, fault: dict, q) -> None:
    _torch()
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.service import shm_ring
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import agree_flags, parse_pd_records, ring_agree
    from merlin.serving.qwen3_8_flash_next.service.replica import RecordExchange

    out = dict(info=None, ring=[], gloo=[], ring_agreed=[], gloo_agreed=[], logs=[])
    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        try:
            if fault.get("bad_handle") == rank:  # this rank cannot attach: another size than the ring's
                handle = type(handle)(handle.index, handle.nbytes - 4096, handle.proc_path, None)
            if fault.get("self_test") == rank:  # this rank's ring hands one self-test payload back changed
                real = shm_ring.ShmRing.receive

                def receive(self, _n=[0]):
                    p, n, crc = real(self)
                    _n[0] += 1
                    return (p[:-1] + bytes([p[-1] ^ 1]) if _n[0] == 9 and p else p), n, crc

                shm_ring.ShmRing.receive = receive
            ring, out["info"] = shm_ring.setup(handle, rank, world, frozenset(shm_ring.PARTS), log=out["logs"].append)
            if fault.get("self_test") == rank:
                shm_ring.ShmRing.receive = real
            if ring is not None:
                ring.check_every = fault.get("check_every", ring.check_every)
            for key, r in (("ring", ring), ("gloo", None)):
                inbox = queue.Queue() if rank == 0 else None
                exch = RecordExchange(rank == 0, inbox, parse=parse_pd_records, ring=r)
                agree = ring_agree(r) if r is not None else agree_flags
                for k, batch in enumerate(batches):
                    if rank == 0:
                        for rec in batch:
                            inbox.put(json.dumps(rec).encode())
                    if r is not None and fault.get("diverge") == rank and k == fault.get("diverge_at"):
                        r.digest ^= 1  # this rank's view of the messages differs from the pool's
                    out[key].append(exch.exchange(False))
                    if k < len(agrees):
                        out[key + "_agreed"].append(agree(agrees[k][rank]))
                if r is not None:
                    out["ring_state"] = r.info()
        finally:
            dist.destroy_process_group()
        q.put((rank, out, None))
    except Exception as e:  # noqa: BLE001 - reported to the test
        q.put((rank, out, f"{type(e).__name__}: {e}"))


def run_ring_world(store: str, world: int, handle, batches: list, agrees: list, fault: dict | None = None,
                   timeout: float = 180.0, errors_ok: bool = False) -> dict:
    return _run(ring_main, world, (store, handle, batches, agrees, fault or {}), timeout, errors_ok=errors_ok)


def ring_proc_main(rank: int, world: int, handle, payloads: list, agrees: list, pauses: dict, q) -> None:
    from merlin.serving.qwen3_8_flash_next.service import shm_ring

    out = dict(got=[], agreed=[])
    try:
        ring = shm_ring.ShmRing(handle, rank, world, timeout_s=60.0)
        for i, p in enumerate(payloads):
            if rank == 0:
                ring.publish(p, big=len(p) > ring.max_msg)
            else:
                if i in pauses.get(rank, ()):
                    time.sleep(0.02)
                got, n, crc = ring.receive()
                out["got"].append((got, n, crc))
        for flags in agrees:
            out["agreed"].append(ring.agree(flags[rank]))
        out["state"], out["info"] = ring.state(), ring.info()
        q.put((rank, out, None))
    except Exception as e:  # noqa: BLE001 - reported to the test
        q.put((rank, out, f"{type(e).__name__}: {e}"))


def run_ring_procs(world: int, handle, payloads: list, agrees: list, pauses: dict, timeout: float = 120.0) -> dict:
    return _run(ring_proc_main, world, (handle, payloads, agrees, pauses), timeout)


def _run(target, world: int, args: tuple, timeout: float, errors_ok: bool = False) -> dict:
    """rank -> its result; raises when a rank failed or did not report in time."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=target, args=(r, world, *args, q), daemon=True) for r in range(world)]
    for p in ps:
        p.start()
    res, errs = {}, {}
    try:
        for _ in range(world):
            rank, out, err = q.get(timeout=timeout)
            res[rank] = out
            if err is not None:
                errs[rank] = err
    finally:
        for p in ps:
            p.join(30)
            if p.is_alive():
                p.kill()
    if errs and not errors_ok:
        raise RuntimeError(f"ranks failed: {errs}")
    if errors_ok:
        return dict(res=res, errors=errs)
    return res


def run_world(store: str, runs: list, batches: list, timeout: float = 180.0) -> dict:
    return _run(rank_main, len(runs), (store, runs, batches), timeout)


def run_sync_world(store: str, log_dir: str, world: int, steps: int, delays: list, timeout: float = 180.0) -> dict:
    return _run(sync_main, world, (store, log_dir, steps, delays), timeout)
