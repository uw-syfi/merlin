"""CPU tests of the measured step laws and the closed-loop AgentX replay (a made-up corpus; no run or corpus data)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.sim import ErgoCostConfig, ErgoCostModel, agentx
from merlin.serving.ergo.sim.agentx_harness import HarnessReplay
from merlin.serving.ergo.sim.sim_runner import AcceptProcess, ForcedAccept, build_engine
from merlin.sim.schema import StepSummary


def _verify(contexts: list[int], rows: int = 16, **extra) -> StepSummary:
    n = len(contexts)
    return StepSummary("verify", 4, 4, decode_rows=4 * n, decode_seqs=n, verify_blocks=n, draft_tokens=3,
                       max_context=max(contexts), mean_context=sum(contexts) // n,
                       extra={"context_tokens": sum(contexts), "max_group_rows": rows, **extra})


def test_profile_maps_to_the_served_table():
    for name in ("C32", "C32S16", "C32B8"):
        cfg = ErgoCostConfig.from_profile(name)
        assert cfg == ErgoCostConfig.c32_served() and not cfg.decode_a_out_sync_bug and cfg.decode_moe_1pass
    assert ErgoCostConfig.from_profile("C1") == ErgoCostConfig.c1_dspark()
    assert ErgoCostConfig.from_profile("C32E4") == ErgoCostConfig.c32_dspark()
    assert ErgoCostConfig.from_profile("C32", dspark_on=False) == ErgoCostConfig.c32_plain()


def test_one_long_context_does_not_price_the_batch():
    m = ErgoCostModel(ErgoCostConfig.c32_law())
    mixed = m.price_step(_verify([600_000] + [80_000] * 23)).total_ms
    even = m.price_step(_verify([(600_000 + 23 * 80_000) // 24] * 24)).total_ms
    assert mixed == pytest.approx(even, rel=1e-3)  # only the sum counts
    assert mixed == pytest.approx(129.9 + 14.33 * 2.44, rel=0.01)  # (the j1048 law)
    assert m.price_step(_verify([600_000] * 24)).total_ms > mixed + 100
    # the component table (older profiles) follows each sequence's own context as well
    old = ErgoCostModel(ErgoCostConfig.c32_dspark())
    assert old.price_step(_verify([600_000] + [80_000] * 23)).total_ms < 0.6 * old.price_step(
        _verify([600_000] * 24)).total_ms


def test_c1_lone_verify_plain_and_shared_steps():
    m = ErgoCostModel(ErgoCostConfig.c1_dspark())
    plain = lambda n: StepSummary("decode", 4, n, decode_rows=n, decode_seqs=n, max_context=100_000,  # noqa: E731
                                  mean_context=100_000, extra={"context_tokens": 100_000 * n})
    assert m.price_step(_verify([200_000], rows=1)).total_ms == pytest.approx(55.9, abs=0.2)
    assert m.price_step(plain(1)).total_ms == pytest.approx(52.4, abs=0.2)
    assert m.price_step(plain(4)).total_ms == pytest.approx(62.4, abs=0.2)


def test_paging_and_the_j1048_only_term_are_separate():
    served, run = ErgoCostModel(ErgoCostConfig.c32_served()), ErgoCostModel(ErgoCostConfig.c32_j1048())
    added = ErgoCostConfig.c32_served().prefill_added_ms  # (code newer than the law)
    pre = StepSummary("prefill", 4, 4, True, prefill_tokens=4096, prefill_chunk=1024, mean_context=100_000,
                      extra={"piece_context": 400_000, "after_decode": True})
    assert served.price_step(pre).total_ms == pytest.approx(715.5 + 80.6 + 95.2 + 40.0 - 48.2 + added, abs=0.5)
    # (no pipelined loop then)
    assert run.price_step(pre).total_ms - served.price_step(pre).total_ms == pytest.approx(290.0 + 48.2 - added, abs=0.1)
    paged = replace(pre, host_kv_fills=100, host_kv_spills=100)
    assert served.price_step(paged).total_ms - served.price_step(pre).total_ms == pytest.approx(200 * 0.145)


def test_compaction_stalls_prefill_steps_and_paging_once_the_host_tier_grows():
    calm, full = ErgoCostModel(ErgoCostConfig.c32_served()), ErgoCostModel(ErgoCostConfig.c32_compaction())
    pre = StepSummary("prefill", 4, 4, True, prefill_tokens=4096, prefill_chunk=1024, mean_context=100_000,
                      host_kv_fills=60, host_kv_spills=40, extra={"piece_context": 400_000})
    late = replace(pre, extra={**pre.extra, "host_tier_used": True})
    assert full.price_step(pre).total_ms == calm.price_step(pre).total_ms == calm.price_step(late).total_ms
    cost = full.price_step(late)
    assert cost.breakdown["compaction_stall"] == pytest.approx(235.0 + 100 * 0.27)
    assert cost.total_ms - calm.price_step(late).total_ms == pytest.approx(262.0)
    dec = _verify([80_000] * 24, host_tier_used=True)
    assert full.price_step(dec).total_ms == calm.price_step(dec).total_ms


def test_the_kv_pool_is_split_as_served():
    """The served config's `max_span_pages` (pages one context can take, in the short-context and the split part)."""
    for name, span in (("C32", 18_048), ("C1", 7_372)):
        _, sched = build_engine(S.get(name), ErgoCostModel(ErgoCostConfig.from_profile(name)))
        assert sched.max_span_pages() == span


def test_accept_process_is_reproducible_and_differs_between_requests():
    def rate(p: AcceptProcess, rid: int) -> float:
        return sum(p.accept(rid, 3) for _ in range(400)) / 400

    a, b = AcceptProcess(0), AcceptProcess(0)
    rates = [rate(a, r) for r in range(60)]
    assert rates == [rate(b, r) for r in range(60)]
    assert 1.7 < sum(rates) / 60 < 2.4
    assert max(rates) - min(rates) > 0.4


def test_forced_acceptance_holds_its_mean_for_every_request_and_length():
    p = ForcedAccept(seed=1)
    for rid in range(5):
        for n, al in enumerate(ForcedAccept.LENGTHS, 1):
            ks = [p.accept(rid, n) for _ in range(500)]
            assert sum(ks) / 500 + 1 == pytest.approx(al, abs=0.004) and max(ks) - min(ks) <= 1 and max(ks) <= n
    with pytest.raises(ValueError):
        ForcedAccept((2.5,))
    kw = dict(lanes=4, window_s=120.0, grace_s=30.0, warmup_per_lane=2)
    slow, fast = (agentx.run_agentx("C32", _corpus(), accept=a, **kw) for a in ((1.0,) * 6, "forced"))
    assert fast["tpot_ms_p50"] < 0.6 * slow["tpot_ms_p50"]


def test_prefill_moe_layer_matches_the_device_bench_and_moves_the_step_by_its_own_ms():
    m = ErgoCostModel(ErgoCostConfig.c32_served())
    for rows, ms in ((4096, 6.16), (2048, 5.03), (1024, 4.51)):
        assert m.prefill_moe_layer_ms(rows, 4) == pytest.approx(ms, abs=0.03)
    pre = StepSummary("prefill", 4, 4, True, prefill_tokens=4096, prefill_chunk=1024, mean_context=100_000,
                      extra={"piece_context": 400_000})
    # 1 ms less per layer: 63 layers, of which the step overlaps 10 %
    faster = ErgoCostModel(ErgoCostConfig.c32_served().with_overrides({"prefill_moe_coll_ms": 0.45}))
    assert m.price_step(pre).total_ms - faster.price_step(pre).total_ms == pytest.approx(56.7, abs=0.1)


def _corpus(traces: int = 4, turns: int = 14) -> list[dict]:
    """Agent-like traces: a growing context, 2 s apart, one two-request subagent."""
    rows = []
    for t in range(traces):
        reqs, now = [], 0.0
        for k in range(turns):
            n = 40 + 6 * k
            reqs.append({"type": "n", "t": now, "api_time": 3.0, "model": "m", "in": 64 * n, "out": 40,
                         "hash_ids": list(range(1, n + 1))})
            now += 5.0
            if k == turns // 2:
                inner = [{"type": "n", "t": now + 4.0 * i, "api_time": 2.0, "model": "s", "in": 64 * (20 + i),
                          "out": 20, "hash_ids": list(range(5000, 5020 + i))} for i in range(2)]
                reqs.append({"type": "subagent", "t": now, "duration_ms": 8000, "agent_id": f"a{t}",
                             "requests": inner})
                now += 10.0
        rows.append({"id": f"trace{t}", "requests": reqs})
    return rows


@pytest.mark.parametrize("profile,lanes", [("C32", 6), ("C1", 1)])
def test_closed_loop_window(profile: str, lanes: int):
    kw = dict(lanes=lanes, window_s=120.0, grace_s=30.0, warmup_per_lane=4)
    r = agentx.run_agentx(profile, _corpus(), **kw)
    assert r["primers"] >= lanes and r["warmup_requests"] == r["primers"] + 4 * lanes
    assert r["requests"] > 5 and r["rejected"] == 0 and r["traces_drawn"] >= lanes
    assert 0.3 < r["hit_rate"] < 1.0  # predicted by the scheduler's own cache, from the prompts
    done = [q for q in r["window_requests"] if q["phase"] == "profiling" and q["done"]]
    assert all(q["out"] == q["osl"] and q["last"] >= q["first"] > q["sent"] >= 0.0 for q in done)
    assert r["tok_per_s_per_chip"] == pytest.approx(sum(q["isl"] + q["out"] for q in done) / r["duration_s"] / 16)
    again = agentx.run_agentx(profile, _corpus(), **kw)
    assert again["tok_per_s_per_chip"] == r["tok_per_s_per_chip"]
    slow = agentx.run_agentx(profile, _corpus(), cost_overrides={"host_gap_prefill_ms": 3000.0}, **kw)
    assert slow["ttft_s_p50"] > r["ttft_s_p50"] and slow["tok_per_s_per_chip"] < r["tok_per_s_per_chip"]


def test_page_count_is_an_input():
    kw = dict(lanes=6, window_s=120.0, grace_s=30.0, warmup_per_lane=4)
    base = agentx.run_agentx("C32", _corpus(), **kw)
    small = agentx.run_agentx("C32", _corpus(), global_pages=2_080, **kw)  # 79 of them for short contexts
    assert base["global_pages"] == S.get("C32").global_pages and small["global_pages"] == 2_080
    assert small["steps"]["pages"] > base["steps"]["pages"]


def test_flat_chains_of_one_tree_share_a_cache_salt_but_not_the_roots():
    """Two worker chains of a trace sent the same prompt, and the second one read it from the cache in the runs."""
    h = SimpleNamespace(phase="warmup", rid=0, fe_ms=0.0, fe_us=0.0, deliver=[], meta={}, prompt=lambda tree, tr: [1])

    def salt(tid: int, kind: str):
        streams = [SimpleNamespace(kind=kind, turns=[SimpleNamespace(osl=1)])]
        HarnessReplay.submit(h, SimpleNamespace(tid=tid, plan=SimpleNamespace(streams=streams)), 0, 0, 0.0, primer=True)
        return h.deliver.pop()[2][2]

    assert salt(1, "fa") == salt(1, "fa") != salt(2, "fa")
    assert salt(1, "main") == salt(1, "sa") != salt(1, "fa")


def test_a_request_above_the_kv_span_is_refused_and_its_stream_goes_on():
    prof = replace(S.get("C1"), max_context=5_000)  # turns of 2,560 .. 7,552 tokens
    r = agentx.run_agentx(prof, _corpus(), lanes=1, window_s=120.0, grace_s=30.0, warmup_per_lane=2)
    assert r["rejected"] > 0 and r["requests"] > 0
    assert max(q["isl"] + q["osl"] for q in r["window_requests"] if q["done"]) <= 5_000


def test_cli(tmp_path, capsys):
    path, out = tmp_path / "corpus.jsonl", tmp_path / "out.json"
    path.write_text("".join(json.dumps(r) + "\n" for r in _corpus()), encoding="utf-8")
    assert agentx.main(["--profile", "C32", "--corpus", str(path), "--entries", "4", "--lanes", "4", "--window-s", "60",
                        "--cost", "host_kv_fill_ms_per_page=0.7", "--accept", "forced", "--json-out", str(out)]) == 0
    assert "tok/s/chip" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))[0]["profile"] == "C32"
