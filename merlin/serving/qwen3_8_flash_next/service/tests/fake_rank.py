"""Test-only rank target: the real rank setup, seed `launch._worker` (real gloo world), real warmup/readiness
sequence, record broadcast and scheduler, with `FakeEngine` instead of the frozen engine.

Options (dict passed by the test launcher): step_s, warmup_s, call_log_dir, crash={replica, rank, phase[,
after_calls]}, grandchild={replica, rank, pid_file}, warm_fail.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.service import lifecycle
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.rank import prepare_rank_process
from merlin.serving.qwen3_8_flash_next.service.replica import RankSpec, rank_logger, set_phase, warm_and_serve

from .fake_engine import BLOCK, FakeConfig, FakeEngine

GRANDCHILD = ("import signal, time\n"
              "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
              "time.sleep(3600)\n")


def _mine(opt, spec: RankSpec) -> bool:
    return bool(opt) and opt.get("replica") == spec.replica and opt.get("rank") == spec.rank


def fake_rank_entry(spec: RankSpec) -> None:
    prepare_rank_process(spec)
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import _worker

    _worker(fake_rank_main, spec.rank, list(spec.cores), spec.gloo_port, spec, root=spec.work_root)


def fake_rank_main(rank: int, world: int, spec: RankSpec) -> None:
    opts = spec.options or {}
    set_phase(spec, lifecycle.PHASE_CONSTRUCT)
    log = rank_logger(spec)
    crash = opts.get("crash") if _mine(opts.get("crash"), spec) else None
    if crash and crash["phase"] == "construct":
        os._exit(3)
    grandchild = opts.get("grandchild")
    if _mine(grandchild, spec):
        # Same process group, not detached: an orphan once this rank dies that ignores the group SIGTERM.
        child = subprocess.Popen([sys.executable, "-c", GRANDCHILD])
        Path(grandchild["pid_file"]).write_text(str(child.pid))
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier

    profile = PROFILES[spec.profile]
    ecfg = FakeConfig(**profile.engine_kwargs())
    call_log = None
    if opts.get("call_log_dir"):
        call_log = Path(opts["call_log_dir"]) / f"calls_k{spec.replica}_r{spec.rank}.jsonl"
    eng = FakeEngine(ecfg, rank, world, log=log, n_groups=profile.attn_dp, step_s=opts.get("step_s", 0.0),
                     call_log=call_log, warmup_s=opts.get("warmup_s", 0.0), crash=crash,
                     warm_fail=bool(opts.get("warm_fail")) and rank == 0 and spec.replica == 0)
    warm_and_serve(eng, ecfg, spec, block=BLOCK, barrier=barrier, log=log, extra_ready=dict(fake_engine=True))
