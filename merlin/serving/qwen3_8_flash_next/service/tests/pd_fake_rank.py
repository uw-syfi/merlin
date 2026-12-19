"""Test-only P/D rank target: the real rank setup (`launch._worker`: real gloo world per pool), the real P/D rank
path (pd_rank.serve_pd: warm-up, hand-off self-test, readiness, record broadcast, arena I/O, the pool schedulers),
with the stub engines of pd_fake_engine instead of the Neuron engine.

Options (dict passed by the test launcher): hang={pool, rank, after} (that rank's engine stops in its `after`-th
step: the pool watchdog test).
"""

from __future__ import annotations

import time

from merlin.serving.qwen3_8_flash_next.service import lifecycle
from merlin.serving.qwen3_8_flash_next.service.pd_rank import serve_pd
from merlin.serving.qwen3_8_flash_next.service.rank import prepare_rank_process
from merlin.serving.qwen3_8_flash_next.service.replica import RankSpec, rank_logger, set_phase, spec_profile

from .fake_engine import BLOCK
from .pd_fake_engine import make_engine


def pd_fake_rank_entry(spec: RankSpec) -> None:
    prepare_rank_process(spec)
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import _worker

    _worker(pd_fake_rank_main, spec.rank, list(spec.cores), spec.gloo_port, spec, root=spec.work_root)


def _hang_after(eng, method: str, after: int, log) -> None:
    real = getattr(eng, method)
    calls = [0]

    def wrapped(*a, **kw):
        calls[0] += 1
        if calls[0] >= after:
            log(f"test: {method} hangs (call {calls[0]})")
            time.sleep(3600)
        return real(*a, **kw)

    setattr(eng, method, wrapped)


def pd_fake_rank_main(rank: int, world: int, spec: RankSpec) -> None:
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier

    opts = spec.options or {}
    set_phase(spec, lifecycle.PHASE_CONSTRUCT)
    log = rank_logger(spec)
    eng, ecfg = make_engine(spec_profile(spec), spec.role, rank, world, log=log)
    hang = opts.get("hang")
    if hang and hang.get("pool") == spec.pool and hang.get("rank") == rank:
        _hang_after(eng, "prefill_windows" if spec.role == "prefill" else "decode_step", int(hang["after"]), log)
    if opts.get("pool_check_fail") and spec.role == "decode" and rank == 1:  # as qsa_sharded.decode_pool_check raises

        def bad_pool_check(log=print):
            raise RuntimeError("qsa decode pool check failed (rows 24, C 262144): the attention kernel reads wrong "
                               "keys / values in 1 of 13 QSA layers' pools: qsa_cache.L7: 1 bad 64-block chunks, "
                               "blocks [24001]")

        eng.decode_pool_check = bad_pool_check

    if opts.get("lookahead") and spec.role == "decode":  # plan 68's lookahead loop: the fake has the engine's halves
        ecfg.decode_chain = "block"

        def lookahead_self_test(log=print):
            return dict(passed=True, fake=True, steps=0, prep=dict(eng.lookahead_stats), sync_equal=True)

        eng.lookahead_self_test = lookahead_self_test

    def mtp_selftest(eng, log=None):
        rep = dict(fake=True, groups=eng.n_groups)
        if opts.get("mtp_selftest_fail"):  # a protocol failure as decode_pd.mtp_self_test raises it
            e = RuntimeError("MTP protocol self-test failed: exact: group 1 tokens differ from group 0's")
            e.self_test_report = dict(rep, passed=False)
            raise e
        return rep

    serve_pd(eng, ecfg, spec, block=BLOCK, barrier=barrier, log=log, extra_ready=dict(fake_engine=True),
             mtp_selftest=mtp_selftest)
