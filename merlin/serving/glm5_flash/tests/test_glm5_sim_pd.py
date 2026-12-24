"""glm-agentx-uc-c32 plan 13: the sim's P/D deployment (`sim/pd_runner.py`), measured-table import
(`sim/measured_tables.py`), the calibration-003c cost preset, plan 8's keep-on-hit model and the harness's salt /
progress options, on CPU with synthetic weka-format traces (no corpus content in the repository). The full-corpus
reproductions (colocated vs j16, P/D vs the design prototype) are calibration-004's (merlin.records)."""

from __future__ import annotations

import dataclasses
import hashlib
import heapq
import json
import random

import pytest

from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, PrefixCache
from merlin.serving.glm5_flash.sim import agentx_corpus as AC
from merlin.serving.glm5_flash.sim import agentx_harness as H
from merlin.serving.glm5_flash.sim import measured_tables as MT
from merlin.serving.glm5_flash.sim import pd_runner as PD
from merlin.serving.glm5_flash.sim.cost_model import (C003C_PREFILL_MS, C003C_SPEC16_MS, C003C_VARIANTS,
                                                      PIPELINED_TO_SYNC_MS, Glm5CostConfig, Glm5CostModel)
from merlin.serving.glm5_flash.sim.sim_runner import HOST_HIT_RULES, keep_on_host_hit, pin_host_hit
from merlin.sim.schema import StepSummary

PROF = S.PROFILES["AGENTX_UC_C32"]


def _cm(**ov):
    cfg = Glm5CostConfig.agentx_c003c()
    return Glm5CostModel(cfg.with_overrides(ov) if ov else cfg)


def _runner(pd=None, **kw):
    return PD.PDSimRunner(PROF, cost_model=_cm(), pd=pd or PD.PDConfig.proto(), **kw)


def _req(t, blocks, out=50, api=2.0):
    return {"type": "normal", "t": t, "in": 64 * len(blocks), "out": out, "hash_ids": list(blocks), "api_time": api,
            "model": "m"}


def _session(tid, n_turns, base, *, gap=5.0, step=3, start_blocks=8, sub_at=None):
    reqs, blocks, t = [], list(range(base, base + start_blocks)), 0.0
    for k in range(n_turns):
        reqs.append(_req(t, blocks, out=40 + 7 * (k % 5)))
        if sub_at is not None and k == sub_at:
            sub = list(range(base, base + 8)) + [base + 5000]
            inner = [_req(t + 3.0 + 4 * j, sub + list(range(base + 5001, base + 5002 + 2 * j)), out=30) for j in range(3)]
            reqs.append({"type": "subagent", "t": t + 2.5, "agent_id": f"{tid}-a", "duration_ms": 13000.0,
                         "requests": inner})
            t += 15.0
        blocks = blocks + list(range(base + 100 + k * step, base + 100 + (k + 1) * step))
        t += gap
    return {"id": tid, "block_size": 64, "requests": reqs}


def _corpus(tmp_path, n=3, long_blocks=0):
    rows = [_session(f"t{i:03d}", 24 + 4 * i, 10_000 * (i + 1), sub_at=6 + i) for i in range(n)]
    if long_blocks:  # one deep session (its prompts past 262,144 tokens: the deep chunk / verify buckets)
        rows.append(_session("tlong", 6, 900_000, gap=20.0, step=40, start_blocks=long_blocks))
    p = tmp_path / "traces.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


# ------------------------------------------------------------------------------------------------------ cost model
def test_c003c_preset_is_the_calibrations_tables_and_variants():
    cfg = Glm5CostConfig.agentx_c003c()
    assert dict(((t, c), ms) for t, c, ms in cfg.prefill_step_ms_override) == C003C_PREFILL_MS
    assert {c: ms for _, c, ms in cfg.verify_step_ms_override} == C003C_SPEC16_MS
    assert cfg.prefill_regime == "agentx_j7" and cfg.pipelined and cfg.dev_snap_ms == 12.9
    for v in range(1, len(C003C_VARIANTS)):
        cv = Glm5CostConfig.agentx_c003c(v)
        (k, val), = C003C_VARIANTS[v].items()
        assert getattr(cv, k) == val and cv.name.endswith(f"-v{v}")
        assert dataclasses.replace(cv, name=cfg.name, **{k: getattr(cfg, k)}) == cfg
    deep = Glm5CostModel(Glm5CostConfig.agentx_c003c(deep2048="central"))  # plan 10's estimated deep 2048 rows
    assert deep.prefill_step_ms(2048, 1048576) == 1389.0 and deep.prefill_step_ms(2048, 196608) == 757.1
    assert deep._end_credit[(2048, 393216)] == 0.1 and _cm().prefill_step_ms(2048, 1048576) != 1389.0
    from merlin.serving.glm5_flash.sim.replay import COST_PRESETS

    assert COST_PRESETS["agentx_c003c_deep2048_pes"]().prefill_step_ms_override[-1] == (2048, 1048576, 1575.0)


def _verify(b, c, n, busy=4):
    return StepSummary(step_kind="verify", groups_total=4, groups_busy=busy, decode_rows=4 * n, decode_seqs=n,
                       verify_blocks=n, draft_tokens=3, max_context=c, mean_context=c,
                       extra={"shape_b": b, "shape_c": c, "pipelined": True})


def test_verify_rows_table_prices_its_bucket_and_leaves_16_rows():
    base = _cm()
    rows32 = _cm(verify_step_ms_override="16x32768:52.5;16x131072:62.7;16x262144:64.6;16x393216:68.5;"
                                         "16x1048576:81.7;32x786432:110.0;32x1048576:122.0")
    assert rows32.verify_rows_table() == {32: {786432: 110.0, 1048576: 122.0}} and base.verify_rows_table() == {}
    for c in (131072, 1048576):  # the 16-row table is unchanged
        assert rows32.price_step(_verify(16, c, 16)).total_ms == base.price_step(_verify(16, c, 16)).total_ms
    full = rows32.price_step(_verify(32, 1048576, 32))  # full width: the table - the pipelining credit (6.12 ms)
    assert full.total_ms == pytest.approx(122.0 - PIPELINED_TO_SYNC_MS)
    half = rows32.price_step(_verify(32, 1048576, 16))  # half the rows live: the live-row credit, 7 ms x 1/2
    assert half.total_ms == pytest.approx(122.0 - PIPELINED_TO_SYNC_MS - 3.5)
    assert rows32.price_step(_verify(32, 917504, 32)).total_ms == pytest.approx(116.0 - PIPELINED_TO_SYNC_MS)
    # a bucket without a table keeps the i15 formula (what the colocated profiles price): a 24-row table moves no
    # 32-row price
    rows24 = _cm(verify_step_ms_override="16x32768:52.5;16x131072:62.7;16x262144:64.6;16x393216:68.5;"
                                         "16x1048576:81.7;24x1048576:100.0")
    assert rows24.price_step(_verify(32, 1048576, 32)).total_ms == base.price_step(_verify(32, 1048576, 32)).total_ms
    assert rows24.price_step(_verify(24, 1048576, 24)).total_ms == pytest.approx(100.0 - PIPELINED_TO_SYNC_MS)


# -------------------------------------------------------------------------------------------------------- hand-off
def test_handoff_bytes_per_rank_and_modes():
    r = _runner()
    r.prompt_len[7], r._cached_by_rid[7] = 123_021, 120_000
    per_rank = (123_021 * 26738688 / 2048 + 18452480 * 8) / 8
    exp_s, imp_s, lat = r.handoff_s(7)
    assert (exp_s, imp_s, lat) == (per_rank / 3.0e9, per_rank / 3.8e9, 0.0)
    assert 0.07 < exp_s < 0.08 and r._pages_per_rank(7) == 8  # 61 logical pages: 8 on the most loaded rank
    r.pd = dataclasses.replace(r.pd, xfer="delta")
    assert r.handoff_s(7)[0] == pytest.approx((3021 * 26738688 / 2048 + 18452480 * 8) / 8 / 3.0e9)
    r.pd = dataclasses.replace(r.pd, xfer="zero")
    assert r.handoff_s(7) == (0.0, 0.0, 0.0)
    r.pd = dataclasses.replace(r.pd, xfer="full", block=False, stream=True)
    tail = (3021 * 26738688 / 2048 + 18452480 * 8) / 8
    assert r.handoff_s(7)[2] == pytest.approx(tail / 3.0e9 + tail / 3.8e9)


# ----------------------------------------------------------------------------------------------------- decode pool
def _push(r, rid, ctx, want, t=0.0, imp_s=0.0):
    ds = r.dpool.sched
    ds.seq += 1
    r.prompt_len[rid], r.want[rid], r._arrived_s[rid] = ctx, want, 0.0
    heapq.heappush(ds.ready, (t, ds.seq, dict(rid=rid, ctx=ctx, out=0, want=want, imp_s=imp_s, t_ready=t)))
    r.dpool.active_rids.add(rid)


def test_decode_pool_seats_least_loaded_and_arena():
    r = _runner(PD.PDConfig.proto(d_seats=2, d_arena_tokens=600_000))
    for rid in range(1, 12):
        _push(r, rid, 100_000 if rid != 5 else 450_000, 1000)
    r._admit_d()
    ds = r.dpool.sched
    assert [len(g) for g in ds.live] == [2, 2, 2, 2] and len(ds.queue) == 3  # 2 seats per group: 8 seated
    assert [q["rid"] for q in ds.live[0]] == [1, 5]  # least loaded (requests, then arena use, then index)
    assert ds.used[0] == 100_000 + 1008 + 450_000 + 1008  # context + output + 8
    big = _runner(PD.PDConfig.proto(d_seats=8, d_arena_tokens=600_000))
    for rid, ctx in ((1, 500_000), (2, 500_000), (3, 500_000), (4, 500_000), (5, 500_000)):
        _push(big, rid, ctx, 100)
    big._admit_d()
    dsb = big.dpool.sched
    assert [len(g) for g in dsb.live] == [1, 1, 1, 1] and len(dsb.queue) == 1  # no arena room left: it waits
    q = dsb.queue[0]
    assert q["rid"] == 5 and all(u + 500_108 > 600_000 for u in dsb.used)


@pytest.mark.parametrize("first", ["admit", "iter"])
def test_first_token_at_admission_or_first_iteration(first):
    r = _runner(PD.PDConfig.proto(first_token=first))
    _push(r, 1, 200_000, 40, t=1.0, imp_s=0.05)
    r.dpool.clock.advance_to(1.0)
    r.step_decode()  # admits at 1.0 (+ the blocking import), runs one iteration
    q = r.dpool.sched.live[0][0]
    t_admit = 1.05
    if first == "admit":
        assert r._first_tok_s[1] == pytest.approx(t_admit) and q["out"] == 1 + 3  # y1, then AL 3's first step
    else:
        now = r.dpool.clock.now_s  # y1 after the first iteration (its prompt-tail pair commits y1 alone)
        assert r._first_tok_s[1] == now and now > t_admit + 0.03 and q["out"] == 1
    steps, comm = r.dpool.sched.stats.spec_verify_steps, r.dpool.sched.stats.spec_committed_tokens
    while not r.dpool.sched.idle():
        r.step_decode()
    assert r._out_counts[1] == 40 and r._completed == 1 and len(r._tpots_ms) == 1
    st = r.dpool.sched.stats
    assert abs(st.spec_committed_tokens / st.spec_verify_steps - 3.0) < 0.15 and steps == 1 and comm in (1, 3)


def test_row_bucket_follows_the_fullest_group_and_prices():
    r = _runner(PD.PDConfig.proto(d_rows=(16, 24, 32), d_row_model="plan11"))
    for rid in range(1, 7):  # 6 requests: groups 2 / 2 / 1 / 1 -> 16 rows
        _push(r, rid, 250_000, 10_000)
    r.step_decode()
    assert r.d_rows_hist == {16: 1} and r.busy_by_row.keys() == {"verify16 x262144"}
    for rid in range(7, 17):  # 16 requests: 4 per group -> 16 rows; then 5 in group 0 -> 24
        _push(r, rid, 250_000, 10_000, t=r.dpool.clock.now_s)
    r.step_decode()
    assert r.d_rows_hist == {16: 2}
    _push(r, 17, 250_000, 10_000, t=r.dpool.clock.now_s)
    r.step_decode()
    assert r.d_rows_hist == {16: 2, 24: 1} and [len(g) for g in r.dpool.sched.live] == [5, 4, 4, 4]
    live = [q for g in r.dpool.sched.live for q in g]
    ctxs = [q["ctx"] + q["out"] for q in live]
    c16 = r._v16(64, ctxs, 262144, 4).total_ms
    assert r.price_iteration(live, ctxs, 262144, 4, 24).total_ms == pytest.approx(
        c16 + 0.75 * 8 + 1.40e-3 * 8 * (262144 - 32768) / 1024)
    proto = _runner()  # the prototype: 32 rows = the full-width 16-row step + the i15 formula's (32 - 16)-row delta
    i15 = proto.cost_model._i15_shares
    d32 = (i15._price_decode_or_verify(_verify(32, 1048576, 32)).total_ms
           - i15._price_decode_or_verify(_verify(16, 1048576, 16)).total_ms)
    assert d32 > 20.0 and proto.row_delta_ms(32, 1048576) == d32 and proto.row_delta_ms(24, 1048576) == d32 / 2


def test_decode_pool_waits_for_the_next_handoff_bounded_by_prefill_and_arrivals():
    r = _runner()
    _push(r, 1, 50_000, 20, t=5.0)
    r.arrival_hint = lambda: 3.0
    r.step_decode()  # idle: to the harness's next send first
    assert r.dpool.clock.now_s == 3.0 and not r.dpool.sched.n_live()
    r.arrival_hint = None
    r.step_decode()
    assert r.dpool.clock.now_s == 5.0 and r.dpool.sched.n_live() == 1


# ----------------------------------------------------------------------------------------------------- the replay
def test_pd_replay_runs_the_window_to_the_end(tmp_path):
    p = _corpus(tmp_path, n=3)
    res = H.run_corpus_window(PROF, _cm(), corpus=p, entries=3, lanes=2, window_s=120.0, grace_s=30.0,
                              deployment="pd", pd=PD.pd_preset("proto"))
    assert res["deployment"] == "pd" and res["requests"] > 0 and res["tput_per_chip"] > 0
    for k in ("ttft_ms_p50", "ttft_ms_p90", "tpot_ms_p50", "tpot_ms_p90"):
        assert res[k] > 0
    pd = res["pd"]
    assert pd["d_iters"] > 0 and pd["handoffs"] > 0 and pd["d_busy_s"] > 0 and pd["p_block_s"] > 0
    assert res["chips"] == 16 and res["verify_steps"] > 0 and res["prefill_steps"] > 0
    window = [r for r in res["window_requests"] if r["phase"] == "profiling"]
    assert all(r["done"] is not None for r in window if r["sent"] < 60.0)  # nothing is lost between the pools
    colo = H.run_corpus_window(PROF, _cm(), corpus=p, entries=3, lanes=2, window_s=120.0, grace_s=30.0)
    assert colo["deployment"] == "colocated" and "pd" not in colo


@pytest.mark.parametrize("rung", list(PD.LADDER))
def test_ladder_rungs_run_on_deep_prompts(tmp_path, rung):
    p = _corpus(tmp_path, n=2, long_blocks=4700)  # ~300k-token prompts: the 2048 x deep / 131k-ladder shapes
    cm = Glm5CostModel(Glm5CostConfig.agentx_c003c(deep2048="central")) if PD.pd_preset(rung).p_profile else _cm()
    res = H.run_corpus_window(PROF, cm, corpus=p, entries=3, lanes=3, window_s=120.0, grace_s=30.0,
                              deployment="pd", pd=PD.pd_preset(rung), keep_host=True, salt="conv")
    assert res["requests"] > 0 and res["pd"]["d_iters"] > 0
    rows = res["busy_by_row_pct"]
    if PD.pd_preset(rung).p_profile:  # plan 10: 2048-row chunks past 262,144 (no 1024 / 512 deep chunks)
        assert any(k.startswith("prefill 2048x393216") for k in rows)
        assert not any(k.startswith(("prefill 1024x", "prefill 512x393216")) for k in rows)


def test_shortest_remaining_first_pick():
    r = _runner(PD.pd_preset("pd8_10"))
    rep = r.replicas[0]
    rng = random.Random(3)
    for rid, n in ((1, 9000), (2, 9000), (3, 9000), (4, 9000), (5, 60000), (6, 5000)):
        r.submit(rid, [rng.randrange(100, 150_000) for _ in range(n)], 10, 0.0, safe=n - 64, replica=0)
    g0 = rep.sched.groups[0]
    assert [s.rid for s in g0] == [1, 5]  # the 5th joins group 0 (fewest live: ties to the lowest group)
    r._pick_shortest(rep)
    assert rep.sched.rr[0] == 0  # 1 has 9k left, 5 has 60k
    r.step_replica(rep)  # rid 1's first chunk
    r._pick_shortest(rep)
    assert rep.sched.rr[0] == 0  # still the shortest remaining


def test_salt_conv_salts_each_stream_and_keep_host_is_set(tmp_path):
    p = _corpus(tmp_path, n=2)
    hr = H.HarnessReplay(PROF, _cm(), AC.load_corpus(p), lanes=2, salt="conv", keep_host=True, window_s=60.0)
    seen = []
    orig = hr.runner.submit

    def rec(rid, ids, out, **kw):
        seen.append(kw["salt"])
        return orig(rid, ids, out, **kw)

    hr.runner.submit = rec
    res = hr.run()
    assert seen and all(isinstance(s, tuple) and s[0] == "conv" and len(s) == 3 for s in seen)
    assert len({s[1] for s in seen}) >= 2 and res["salt"] == "conv" and res["keep_host"]
    with pytest.raises(ValueError, match="salt"):
        H.HarnessReplay(PROF, _cm(), AC.load_corpus(p), lanes=1, salt="lane")


def test_progress_at_given_times_matches_the_checkpoints(tmp_path):
    p = _corpus(tmp_path, n=3)
    res = H.run_corpus_window(PROF, _cm(), corpus=p, entries=3, lanes=2, window_s=600.0, grace_s=30.0,
                              progress_s=(300.0, 293.16))
    a, b = res["progress"]
    assert a["tput_per_chip"] == res["checkpoints"][0]["tput_per_chip"] and a["requests"] == res["checkpoints"][0]["requests"]
    assert b["t_s"] == 293.16 and b["requests"] <= a["requests"]


# ------------------------------------------------------------------------------------------------- keep-on-hit
def _text(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(100, 150_000) for _ in range(n)]


@pytest.mark.parametrize("rule", ["live", "consume", "keep"])
def test_host_hit_rule_is_pinned_whatever_the_live_cache_does(rule):
    """The host-tier hit rule is the replayed run's (sim_runner.pin_host_hit), not the live PrefixCache's: "consume"
    (before plan 8: j74, j96) forgets the hit's host entry; "keep" (plan 8, 34544d51: j75, j95) keeps it indexed and
    most recent. This tree's PrefixCache is plan 8's ("live" keeps: the rule j74 / j96's replays took from it on
    integration D1's tree, the leak calibration 008's worker located)."""
    c = PrefixCache(2, 64 * PAGE, 4, host_bytes=10 ** 6, page_bytes=1000, snap_bytes=100)
    if rule == "keep":
        keep_on_host_hit(c)  # (= pin_host_hit(c, True))
    elif rule == "consume":
        pin_host_hit(c, False)
    p = _text(71, 40000)
    d = c.admit(1, p, None, 39998, 20 * PAGE, lambda g: True)
    assert c.snapshot(d.entry, 36864) is not None
    c.release(d.entry)
    c._evict(d.entry)
    c.take_ops()
    q = p[:36865] + _text(72, 3000)
    d2 = c.admit(2, q, None, len(q) - 2, 22 * PAGE, lambda g: True)
    assert d2.kind == "host" and d2.r == 36864 and d2.ops[-1][0] == "fill_snap"
    if rule == "consume":  # the entry is gone: a later turn cannot reload it
        assert not c.hosts[0] and c.host_used == [0, 0] and c.host_lookup(p, None, 36864) == []
    else:  # the entry stays indexed (MRU) and a later turn may reload it again
        assert len(c.hosts[0]) == 1 and c.host_used[0] > 0 and c.host_lookup(p, None, 36864)[0][0] == 36864
        assert next(iter(c.hosts[0].values())).used == c.tick
    assert getattr(c, "host_hit", "keep") == ("keep" if rule == "live" else rule)
    c.check()


@pytest.mark.parametrize("rule", ["live", "consume", "keep"])
def test_host_hit_rules_order_the_admissions_own_spills(rule):
    """Where the two rules part: a host hit whose extent drops an idle device entry that spills, with room on the host
    tier for one entry. "consume" forgets the hit's entry first, so the dropped entry's spill takes its bytes
    (7205ebac); "keep" never drops the kept entry, so that spill is skipped (34544d51). One group, a 40-page arena,
    20,000 host bytes (an 18-page entry costs 18,100)."""
    c = PrefixCache(1, 40 * PAGE, 4, host_bytes=20_000, page_bytes=1000, snap_bytes=100)
    if rule != "live":
        pin_host_hit(c, rule == "keep")
    ok = lambda g: True  # noqa: E731
    pa, pb = _text(81, 40000), _text(82, 40000)
    da = c.admit(1, pa, None, 39998, 20 * PAGE, ok)
    assert c.snapshot(da.entry, 36864) is not None
    c.release(da.entry)
    c._evict(da.entry)  # A's prefix -> the host tier (18 pages: 18,100 B)
    db = c.admit(2, pb, None, 39998, 22 * PAGE, ok)
    assert c.snapshot(db.entry, 36864) is not None
    c.release(db.entry)  # B stays idle on the device (pages 1-22 of 39)
    c.take_ops()
    (ha,) = c.hosts[0].values()
    q = pa[:36865] + _text(83, 3000)
    d = c.admit(3, q, None, len(q) - 2, 22 * PAGE, ok)  # A's next turn: a host hit that must drop B
    assert d.kind == "host" and d.r == 36864 and not c.entries[0].get(db.entry.eid)
    spilled = [h for h in c.hosts[0].values() if h is not ha]
    if rule == "consume":
        assert ha.hid not in c.hosts[0] and len(spilled) == 1 and spilled[0].valid == 36864
        assert c.host_used[0] == spilled[0].nbytes == 18_100 and c.stats["host_spills"] == 2
        assert c.host_lookup(pb, None, 36864)[0][0] == 36864 and c.host_lookup(pa, None, 36864) == []
    else:
        assert list(c.hosts[0]) == [ha.hid] and c.host_used[0] == ha.nbytes and c.stats["host_spills"] == 1
        assert c.host_lookup(pa, None, 36864)[0][0] == 36864 and c.host_lookup(pb, None, 36864) == []
    c.check()


def test_runner_pins_the_replayed_runs_host_hit_rule():
    """Glm5SimRunner (colocated) and PDSimRunner (its prefill pool) bind keep_host's rule on every replica's cache:
    without keep_host the rule before plan 8, with it plan 8's, on this tree whose PrefixCache keeps."""
    from merlin.serving.glm5_flash.sim.sim_runner import Glm5SimRunner

    for runner, keep in ((Glm5SimRunner(PROF, _cm()), False), (Glm5SimRunner(PROF, _cm(), keep_host=True), True),
                         (_runner(), False), (_runner(keep_host=True), True)):
        caches = [r.sched.cache for r in runner.replicas if getattr(r.sched, "cache", None) is not None]
        assert caches and all(c.host_bytes for c in caches)
        assert {c.host_hit for c in caches} == {"keep" if keep else "consume"}
        assert {c.keep_on_hit for c in caches} == {keep}
        assert all("_place_host" in vars(c) for c in caches)  # (bound on the instance: the live method never runs)
    assert HOST_HIT_RULES == ("consume", "keep")


# --------------------------------------------------------------------------------------------- measured tables
def _write_table(tmp_path, name, body, source=b"measured rows\n"):
    src = tmp_path / f"{name}.src"
    src.write_bytes(source)
    d = {"format": MT.FORMAT, "job": "j52", "source": {"file": src.name, "sha256": hashlib.sha256(source).hexdigest()},
         **body}
    t = tmp_path / f"{name}.json"
    t.write_text(json.dumps(d))
    return t


def test_tables_import_with_job_and_sha256(tmp_path):
    pre = _write_table(tmp_path, "pre", {"kind": "prefill_steps", "basis": "warm",
                                         "rows": [[2048, 262144, 800.0], [2048, 1048576, 1250.0]]})
    ver = _write_table(tmp_path, "ver", {"kind": "verify_steps", "basis": "pipelined",
                                         "rows": [[16, 786432, 72.0], [32, 786432, 104.0], [24, 786432, 89.0]]})
    hand = _write_table(tmp_path, "hand", {"kind": "handoff", "basis": "probe",
                                           "handoff": {"out_gbps_rank": 3.1, "in_gbps_rank": 3.6, "overlap": True,
                                                       "p_inflation": 0.02, "exposed_kda_ms": 1.5}})
    tables = [MT.load_table(x) for x in (pre, ver, hand)]
    assert all(t.source_verified for t in tables) and {t.job for t in tables} == {"j52"}
    cfg, pd, prov = MT.apply_tables(tables, Glm5CostConfig.agentx_c003c(), PD.PDConfig.proto())
    rows = {(t, c): ms for t, c, ms in cfg.prefill_step_ms_override}
    assert rows[(2048, 262144)] == pytest.approx(800.0 * 1.11) and rows[(512, 1048576)] == 839.2  # others kept
    v = {(b, c): ms for b, c, ms in cfg.verify_step_ms_override}
    assert v[(32, 786432)] == pytest.approx(104.0 + PIPELINED_TO_SYNC_MS) and v[(16, 1048576)] == 81.7
    cm = Glm5CostModel(cfg)
    assert cm.price_step(_verify(32, 786432, 32)).total_ms == pytest.approx(104.0)  # pipelined, full width
    assert set(cm.verify_rows_table()) == {24, 32}
    assert (pd.out_bps_rank, pd.in_bps_rank, pd.block, pd.p_inflation, pd.exposed_kda_ms) == (3.1e9, 3.6e9, False,
                                                                                            0.02, 1.5)
    assert [x["table_sha256"] for x in prov] == [hashlib.sha256(x.read_bytes()).hexdigest() for x in (pre, ver, hand)]
    r = PD.PDSimRunner(PROF, cost_model=cm, pd=pd)
    assert r._row_tables == {24, 32}  # the decode pool prices its 24 / 32-row buckets from the table


def test_tables_refuse_missing_job_bad_sha_and_a_changed_source(tmp_path):
    t = _write_table(tmp_path, "pre", {"kind": "prefill_steps", "basis": "warm", "rows": [[2048, 262144, 800.0]]})
    d = json.loads(t.read_text())
    for patch, msg in (({"job": ""}, "job"), ({"job": "pr-10"}, "job"), ({"source": {"file": "x"}}, "sha256"),
                       ({"basis": "guess"}, "basis"), ({"kind": "steps"}, "kind"), ({"rows": [[2048, 1.5, 1]]}, "row"),
                       ({"format": "v0"}, "format")):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({**d, **patch}))
        with pytest.raises(ValueError, match=msg):
            MT.load_table(bad)
    (tmp_path / "pre.src").write_bytes(b"edited\n")
    with pytest.raises(ValueError, match="sha256"):
        MT.load_table(t)
    (tmp_path / "pre.src").unlink()
    assert MT.load_table(t).source_verified is None  # not at hand: recorded unchecked
    hand = _write_table(tmp_path, "hand", {"kind": "handoff", "basis": "probe", "handoff": {"overlap": True}})
    with pytest.raises(ValueError, match="deployment pd"):
        MT.apply_tables([MT.load_table(hand)], Glm5CostConfig.agentx_c003c(), None)


def test_cli_runs_pd_with_tables_and_reports_interactivity(tmp_path, capsys):
    from merlin.serving.glm5_flash.sim.replay import main

    p = _corpus(tmp_path, n=2)
    ver = _write_table(tmp_path, "ver", {"kind": "verify_steps", "basis": "pipelined", "rows": [[32, 1048576, 110.0]]})
    out = tmp_path / "res.json"
    assert main(["--profile", "AGENTX_UC_C32", "--trace", "agentx-corpus", "--corpus", str(p), "--entries", "2",
                 "--lanes", "2", "--window", "60", "--grace", "30", "--cost-preset", "agentx_c003c", "--salt", "conv",
                 "--keep-host", "--deployment", "pd", "--pd-preset", "pd8_10_11", "--pd", "d32_scale=1.0",
                 "--table", str(ver), "--progress-at", "30,60", "--json-out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "TTFT p50/p90=" in text and "TPOT p50/p90=" in text and "P/D: decode iterations=" in text
    assert "table verify_steps from j52" in text
    res = json.loads(out.read_text())["baseline"]
    assert res["deployment"] == "pd" and res["tables"][0]["job"] == "j52" and len(res["progress"]) == 2
    assert res["pd"]["config"]["d_rows"] == [16, 24, 32]
