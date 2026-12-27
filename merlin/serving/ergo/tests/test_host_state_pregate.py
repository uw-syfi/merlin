"""CPU Host State-Machine Pre-Gate for Ergo (#103, #104, #105, #106).

Runs Ergo's *real* production `BatchSpecScheduler` / `DSparkScheduler`, `KVGroup` host-tier cache,
and `NeuronOps` (`HostArena` / `ERGO_KV_SLAB v3` windowed batching) strictly on CPU to catch the
host-side regressions that caused major sim-to-real misses on 1-hour AgentX runs:

1. #105 / j1048 untracked plain decode: `dspark_track_per_group < max_seqs` left 8.3% of decode rows
   untracked. Enforces `dspark_track_per_group >= max_seqs` on C32 profiles and 0% untracked decode
   under 64-sequence concurrency.
2. #105 / j1033 plain fallback: fixed `n=6` overflows the 32-row verify bucket (>20% plain fallback);
   `dspark_adaptive` and `dspark_alloc_time` keep plain fallback tightly bounded.
3. #104 / j1048 host-KV slab LIFO flush regression: drives real returning-turn eviction/refill ops
   from `BatchSpecScheduler` + `KVGroup` into `NeuronOps.run_ops` (`KV_SLAB=True` v3 vs per-page
   reference), asserting bitwise parity and multi-page spill/fill batching (never collapsing back to
   slab v2's ~1.1 pages/batch).
4. #103 / j1049 C1 subagent fan-out & #106 s16mixk cost model: verifies `agentx-c1-subagents`
   exposes C1's concurrent-subagent plain-decode degradation and `ErgoCostConfig.c32_s16mixk()`
   tracks slab v2 (3.5 ms/op) -> v3 (1.0 ms/op) -> bench (0.35 ms/op) paging recovery.
"""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.sim.replay import build_synthetic_trace, run_replay_with_diagnostics


def test_pregate_c32_zero_untracked_decode():
    """#105 / #106: every batched C32 profile tracks >= max_seqs per DP group and produces 0% untracked
    decode rows under full 64-sequence occupancy (unlike j1048's pg=10 or global max_track=32)."""
    for name in ("C32", "C32S16", "C32B8", "C32F8"):
        p = S.get(name)
        assert p.dspark_track_per_group >= p.max_seqs, (name, p.dspark_track_per_group, p.max_seqs)
        assert f"ERGO_DSPARK_TRACK_PER_GROUP={p.dspark_track_per_group}" in p.env

    trace = build_synthetic_trace("agentx-c32-pressure", seed=19)
    _, diag_fixed = run_replay_with_diagnostics("C32", trace)
    assert diag_fixed.decode_seq_steps > 500
    assert diag_fixed.untracked_decode_seq_steps == 0, diag_fixed

    # Regression proof: j1048's misconfigured pg=10 and legacy global max_track=32 both leak untracked rows.
    _, diag_pg10 = run_replay_with_diagnostics("C32", trace, profile_overrides={"dspark_track_per_group": 10})
    _, diag_g32 = run_replay_with_diagnostics(
        "C32", trace, profile_overrides={"dspark_track_per_group": 0, "dspark_max_track": 32}
    )
    assert diag_pg10.untracked_decode_pct > 5.0, diag_pg10
    assert diag_g32.untracked_decode_pct > 15.0, diag_g32


def test_pregate_adaptive_and_alloc_time_bound_plain_fallback():
    """#105 / #106: under 64-sequence C32 concurrency, fixed n=6 overflows the 32-row verify bucket (j1033);
    dspark_adaptive and dspark_alloc_time eliminate budget-overflow plain fallback (leaving only max_tokens tails)."""
    trace = build_synthetic_trace("agentx-c32-pressure", seed=23)
    _, diag_fixed_n6 = run_replay_with_diagnostics("C32", trace, profile_overrides={"dspark_adaptive": False})
    _, diag_adaptive = run_replay_with_diagnostics("C32", trace, profile_overrides={"dspark_adaptive": True})
    _, diag_alloc = run_replay_with_diagnostics(
        "C32", trace, profile_overrides={"dspark_adaptive": True, "dspark_alloc_time": True}
    )
    assert diag_fixed_n6.plain_decode_pct > 25.0, diag_fixed_n6
    assert diag_adaptive.plain_decode_pct < diag_fixed_n6.plain_decode_pct - 10.0, (diag_fixed_n6, diag_adaptive)
    assert diag_alloc.plain_decode_pct < diag_fixed_n6.plain_decode_pct - 10.0, (diag_fixed_n6, diag_alloc)
    assert diag_adaptive.untracked_decode_seq_steps == 0
    assert diag_alloc.untracked_decode_seq_steps == 0


def test_pregate_scheduler_to_host_arena_slab_v3_batching_and_parity(monkeypatch):
    """#104 / #106: feed real returning-turn StepBatch.ops from BatchSpecScheduler + KVGroup directly into
    NeuronOps.run_ops (KV_SLAB=True v3 vs eager per-page reference). Asserts bitwise page parity and
    multi-page spill/fill batching across LIFO host-id reuse (preventing j1048's 1.1-page flush bug)."""
    torch = pytest.importorskip("torch")
    from merlin.serving.ergo.dspark.accept import SpecOut
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.tests.test_kv_slab_cpu import _compare, _ops
    from merlin.serving.ergo.service.scheduler import make_scheduler

    # Build a 1-group real BatchSpecScheduler + KVGroup with tight device global pages (24) and host tier (192)
    # so returning turns force heavy LIFO spill / fill / hfree traffic across real prefix cache nodes.
    prof = replace(
        S.PROFILES["STUB_SMALL"],
        global_pages=24,
        local_pages=32,
        host_pages=192,
        max_seqs=4,
        max_decode_rows=4,
        prefill_chunk=512,
        dspark_n=3,
        dspark_batch=1,
        dspark_track_per_group=4,
        dspark_batch_rows=16,
        admit_hit_first=True,
    )
    sched = make_scheduler(prof, groups=1, global_pages=24, local_pages=32, host_pages=192, max_seqs=4)

    rng = random.Random(31)
    # Wave 1: run all 10 turn-1 sessions first so early sessions spill to the host tier as later sessions fill
    # the 24-page device pool. Wave 2: submit all 10 returning turn-2 sessions (longest-evicted first) to force
    # real kvcache.take() LIFO fill + spill + hfree waves through HostArena windowed batching.
    sessions = [[rng.randrange(10, 5000) for _ in range(896)] for _ in range(10)]
    turn2_wave = [p + [rng.randrange(10, 5000) for _ in range(256)] for p in sessions]
    for idx, p in enumerate(sessions):
        sched.add(idx + 1, p, max_tokens=4, ignore_eos=True)

    # Replay through real NeuronOps (FP8 global pool, 32 device pages >= 24 + scratch).
    ref, slab = _ops(fp8=True), _ops(fp8=True)
    spill_batches: list[int] = []
    fill_batches: list[int] = []
    orig_flush = NO.NeuronOps._slab_flush

    def _spy_flush(self, kind, pool, run):
        if pool == "g":
            (spill_batches if kind == "spill" else fill_batches).append(len(run))
        return orig_flush(self, kind, pool, run)

    monkeypatch.setattr(NO.NeuronOps, "_slab_flush", _spy_flush)

    def _drain():
        steps = 0
        while not sched.idle() and steps < 5000:
            b = sched.schedule()
            if b is None:
                break
            gops = b.ops[0]
            if gops:
                monkeypatch.setattr(NO, "KV_SLAB", False)
                ref.run_ops(list(gops))
                monkeypatch.setattr(NO, "KV_SLAB", True)
                slab.run_ops(list(gops))
            toks = {}
            spec = b.spec or {}
            by_rid: dict[int, list] = {}
            for s in b.seqs:
                if s.sample:
                    by_rid.setdefault(s.rid, []).append(s)
            for rid, ss in by_rid.items():
                if rid in spec:
                    info = spec[rid]
                    if info.get("drafts") is not None and len(ss) > 1:
                        d = list(info["drafts"])
                        toks[rid] = SpecOut(d + [42], [43, 44, 45])
                    else:
                        toks[rid] = SpecOut([42], [43, 44, 45])
                else:
                    toks[rid] = 42
            sched.complete(b, toks)
            sched.kv[0].check()
            steps += 1

    _drain()
    for idx, p2 in enumerate(turn2_wave):
        sched.add(100 + idx, p2, max_tokens=4, ignore_eos=True)
    _drain()

    assert sched.idle()
    _compare(ref, slab)
    total_spills = sum(spill_batches)
    total_fills = sum(fill_batches)
    assert total_spills >= 60 and total_fills >= 30, (total_spills, total_fills)
    mean_spill = total_spills / len(spill_batches)
    mean_fill = total_fills / len(fill_batches)
    # Slab v2 collapsed to ~1.1-1.2 pages/batch on this exact kvcache.take() LIFO stream; v3 must batch cleanly.
    assert mean_spill >= 4.0 and mean_fill >= 4.0, (mean_spill, mean_fill, spill_batches[:10], fill_batches[:10])


def test_pregate_c1_subagents_keep_speculating():
    """#103 / #106: agentx-c1-subagents reproduces j1049's plain-decode collapse under concurrent subagents on the
    lone-request path alone (dspark_batch=0); C1's batched verify steps keep nearly every decode row speculative."""
    trace = build_synthetic_trace("agentx-c1-subagents", seed=5)
    lone_sum, lone_diag = run_replay_with_diagnostics("C1", build_synthetic_trace("single-long", seed=3))
    old_sum, old_diag = run_replay_with_diagnostics("C1", trace, profile_overrides={"dspark_batch": 0})
    new_sum, new_diag = run_replay_with_diagnostics("C1", trace)
    assert lone_sum.completed_requests == 2
    assert old_sum.completed_requests == new_sum.completed_requests == 10
    assert lone_diag.plain_decode_pct < 20.0, lone_diag
    assert old_diag.plain_decode_pct > 25.0, old_diag
    assert old_diag.interactivity_p90_tok_s < lone_diag.interactivity_p90_tok_s, (lone_diag, old_diag)
    assert new_diag.plain_decode_pct < 10.0 and new_diag.untracked_decode_seq_steps == 0, new_diag


def test_pregate_s16mixk_cost_model_captures_slab_v2_vs_v3_recovery():
    """#104 / #106: calibrated ErgoCostConfig.c32_s16mixk() shows monotonic recovery from j1048 slab v2
    (3.5 ms/op) -> PR #98 slab v3 (1.0 ms/op) -> target bench rate (0.35 ms/op) under host-KV paging pressure."""
    trace = build_synthetic_trace("agentx-c32-pressure", seed=11)
    # Tight global pool (384 pages across 4 groups) forces real host-KV paging during replay.
    ov = {"global_pages": 384, "dspark_batch_global_pages": 384, "host_pages": 4096}
    v2, d_v2 = run_replay_with_diagnostics(
        "C32S16", trace, profile_overrides=ov, cost_overrides={"host_kv_fill_ms_per_page": 3.5, "host_kv_spill_ms_per_page": 3.5}
    )
    v3, d_v3 = run_replay_with_diagnostics("C32S16", trace, profile_overrides=ov)
    bench, _ = run_replay_with_diagnostics(
        "C32S16", trace, profile_overrides=ov, cost_overrides={"host_kv_fill_ms_per_page": 0.35, "host_kv_spill_ms_per_page": 0.35}
    )
    assert d_v2.total_kv_ops > 100 and d_v3.total_kv_ops > 100, (d_v2, d_v3)
    assert v2.tok_per_s_per_chip < v3.tok_per_s_per_chip < bench.tok_per_s_per_chip, (
        v2.tok_per_s_per_chip, v3.tok_per_s_per_chip, bench.tok_per_s_per_chip,
    )
