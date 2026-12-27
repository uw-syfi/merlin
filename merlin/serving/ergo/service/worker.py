"""One replica's worker process: the scheduler loop around a model runner.

    python -m merlin.serving.ergo.service.worker --profile P --replica R --link-fd FD [--parent-pid PID]

Builds the runner for the profile (`stub`: `ergo.service.stub.ErgoStubRunner`; `neuron`:
`ergo.neuron.engine.runner.NeuronRunner`, which owns the replica's Neuron ranks), warms it up, then loops: drain frontend
messages (add / cancel / state / stop), `schedule()` a step, run it, `complete()` it, send the tokens. The frontend never
imports torch; the worker imports it only through the Neuron runner.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

from merlin.serving.ergo.neuron.engine import layout as LY

from . import settings as S
from .link import LeaderLink
from .scheduler import Scheduler, make_scheduler
from .steploop import StepLoop


def make_runner(prof: S.Profile, lay: LY.LayoutConfig, replica: int):
    if prof.runner == "stub":
        if getattr(prof, "dspark_n", 0):  # TEST-ONLY: CP pages + DSPARK verify steps (ergo/dspark/stub.py)
            from merlin.serving.ergo.dspark.stub import SpecStubRunner

            return SpecStubRunner(lay.attn_dp, prof.global_pages, prof.local_pages, prof.max_seqs, n=prof.dspark_n)
        from .stub import ErgoStubRunner

        return ErgoStubRunner(lay.attn_dp, prof.global_pages, prof.local_pages, prof.max_seqs)
    if prof.runner == "ref":
        from merlin.serving.ergo.neuron.engine.runner import RefRunner, ref_model_dir

        return RefRunner(ref_model_dir(), lay, prof.global_pages, prof.local_pages, prof.max_seqs)
    if prof.runner == "neuron":
        from merlin.serving.ergo.neuron.engine.runner import NeuronRunner

        return NeuronRunner(prof, lay, replica)
    raise ValueError(f"unknown runner {prof.runner!r}")


SCHED_KNOBS = ("prefill_chunk", "max_decode_rows", "mixed", "prefill_every", "decode_target_ms", "sticky_tokens",
               "prefix_cache", "sp_prefill", "sp_oldest", "admit_skip_s", "admit_hit_first", "admit_dedup",
               "admit_least_work", "sp_resume_min", "admit_age_s", "admit_age_hits", "prefill_seqs_per_group",
               "preempt_oop")


def apply_option(sched: Scheduler, runner, key: str, value) -> dict:
    """A runtime knob on the loaded replica: scheduler policy fields of the profile (prefill_chunk only while idle:
    it sizes the per-request local-page reservation) or an engine option (runner.set_option)."""
    from dataclasses import replace

    if key in SCHED_KNOBS:
        cur = getattr(sched.prof, key)
        v = (value in (True, 1, "1", "true", "True")) if isinstance(cur, bool) else type(cur)(value)
        if key == "prefill_chunk" and not sched.idle():
            raise RuntimeError("prefill_chunk changes only while the replica is idle")
        sched.prof = replace(sched.prof, **{key: v})
        if key == "prefill_chunk":
            from merlin.serving.ergo.neuron.engine.batch import PAGE_TOKENS, RING_PAGES
            sched.lres = RING_PAGES + -(-v // PAGE_TOKENS) + 1
            sched.sp_lres = RING_PAGES + -(-sched.groups * v // PAGE_TOKENS) + 1
        return {"scheduler": {k: getattr(sched.prof, k) for k in SCHED_KNOBS}}
    return {"engine": runner.set_option(key, value)}


def serve(prof: S.Profile, replica: int, link: LeaderLink, parent_pid: int | None = None) -> int:
    lay = LY.get(prof.layout)
    runner = make_runner(prof, lay, replica)
    t0 = time.monotonic()

    def progress(done, total, label):
        link.send(("warm", done, total, label, time.monotonic() - t0))

    try:
        for item in filter(None, (os.environ.get("ERGO_ENGINE_OPTIONS") or prof.engine_options).split(";")):
            k, _, v = item.partition("=")  # start-up engine options (before warm-up: their graphs get compiled)
            runner.set_option(k.strip(), int(v) if v.strip().isdigit() else v.strip())
        runner.warmup(progress)
        cap = runner.kv_capacity()
    except Exception as exc:  # noqa: BLE001
        link.send(("error", "warmup", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"))
        return 4
    sched = make_scheduler(prof, cap["groups"], cap["global_pages"], cap["local_pages"], max_seqs=cap["max_seqs"],
                      cp=cap.get("cp", 1),
                      split_from=cap.get("split_from"), split_rep=cap.get("split_rep"))
    link.send(("ready", dict(replica=replica, layout=lay.to_dict(), kv=cap, warmup_s=round(time.monotonic() - t0, 1))))
    last_stats = 0.0
    loop = StepLoop(runner)  # serial, or pipelined with ERGO_PIPELINE=1

    def drain():  # the in-flight step (pipelined) completes before anything changes the engine / scheduler
        out = loop.drain(sched)
        if out:
            link.send(("tok", out))

    while True:
        tl = time.monotonic()
        msgs = link.recv(0.0 if not sched.idle() else 0.05)
        for m in msgs:
            if m[0] in ("set", "reset", "stop"):
                drain()
            if m[0] == "add":
                _, rid, ids, max_tokens, ignore_eos, salt = m
                sched.add(rid, ids, max_tokens, ignore_eos, salt)
            elif m[0] == "cancel":
                if sched.cancel(m[1]):
                    link.send(("freed", [m[1]]))
            elif m[0] == "set":
                _, key, value, token = m
                try:
                    res = apply_option(sched, runner, key, value)
                    link.send(("setok", token, res))
                except Exception as exc:  # noqa: BLE001 - reported to the admin caller
                    link.send(("setok", token, {"error": f"{type(exc).__name__}: {exc}"}))
            elif m[0] == "reset":
                try:
                    if hasattr(runner, "reset"):
                        runner.reset()
                    sched = make_scheduler(sched.prof, cap["groups"], cap["global_pages"], cap["local_pages"],
                                      max_seqs=cap["max_seqs"],
                      cp=cap.get("cp", 1),
                      split_from=cap.get("split_from"), split_rep=cap.get("split_rep"))
                    link.send(("setok", m[1], {"reset": True}))
                except Exception as exc:  # noqa: BLE001
                    link.send(("setok", m[1], {"error": f"{type(exc).__name__}: {exc}"}))
            elif m[0] == "stop":
                runner.close()
                return 0
        if parent_pid and os.getppid() != parent_pid:
            return 3  # the frontend died
        loop.loop_s += time.monotonic() - tl  # (frontend messages, stats; the step trace's loop_ms)
        try:
            out = loop.tick(sched)
            if out:
                ts_ = time.monotonic()
                link.send(("tok", out))
                loop.loop_s += time.monotonic() - ts_
        except Exception as exc:  # noqa: BLE001
            link.send(("error", "serve", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}"))
            return 3
        now = time.monotonic()
        if now - last_stats > 1.0:
            last_stats = now
            extra = {k: getattr(runner, k)() for k in ("late_graphs", "host_tier") if hasattr(runner, k)}
            link.send(("stats", {**sched.state(), **extra}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--replica", type=int, default=0)
    ap.add_argument("--link-fd", type=int, required=True)
    ap.add_argument("--parent-pid", type=int, default=0)
    a = ap.parse_args(argv)
    link = LeaderLink(a.link_fd)
    sys.exit(serve(S.get(a.profile), a.replica, link, a.parent_pid or None))


if __name__ == "__main__":
    main()
