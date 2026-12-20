"""FLASHNEXT_PD_TURN1_MARGINS in plan 57's job A driver (service/pd16_job.py), on CPU: the report-only turn-1 margin
probe (Smoke.turn1_margins) on a stub client that answers one-token requests as the served sampler would, its spec,
its runner step and its log line; the S-P4 suite's output and the verdict are those without it."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd16_job as J


class _Turn1Cli:
    """A fake /generate: a fixed stream per prompt (f). A one-token request whose prompt is a stream's prompt plus
    j of its tokens (j >= 0) answers as the served sampler would (ops/sampling.sample_rows with top_k 2: top-1 iff
    sigmoid(m / T) > u), with top-1 f(P, j), top-2 FLIP + j and margin NEAR at NEAR_AT, CLEAR_M elsewhere."""
    FLIP, NEAR, CLEAR_M, NEAR_AT = 300, 0.25, 5.0, (0, 3)

    def __init__(self):
        self.seen, self.done, self.calls = [], [], []

    @staticmethod
    def f(P, j):
        return 100 + (len(P) + 7 * j) % 50

    def generate(self, rid, prompt, max_new, pd=None, **_):
        self.calls.append(dict(rid=rid, n=len(prompt), max_new=max_new, **pd))
        base = [P for P in self.seen if len(prompt) >= len(P) and prompt[:len(P)] == P]
        if max_new == 1 and base:
            P = max(base, key=len)
            j = len(prompt) - len(P)
            m = self.NEAR if j in self.NEAR_AT else self.CLEAR_M
            top1, top2 = self.f(P, j), self.FLIP + j
            tok = top1
            if "sample" in pd:
                T, u = pd["sample"][0], J.output_uniform(pd["seed"])
                tok = top1 if 1.0 / (1.0 + math.exp(-m / T)) > u else top2
            toks = [tok]
        else:
            self.seen.append(list(prompt))
            toks = [self.f(prompt, j) for j in range(max_new)]
        self.done.append(dict(request_id=rid, cached=0, c_d=0))
        return dict(tokens=toks, reason="length")

    def state(self):
        return dict(replicas=[dict(stats=dict(router=dict(debug_done=list(self.done), inflight=0)))])


def _smoke(cli, turn_tokens=12):
    sm = J.Smoke.__new__(J.Smoke)
    sm.a = SimpleNamespace(turn_tokens=turn_tokens, turn_ctx=2048, turn_repeats=1, margin_steps=J.MARGIN_STEPS)
    sm.cli, sm.tok, sm.G, sm.P, sm.n = cli, J.Tok("bytes"), 8, 2, 0
    sm.fresh_s = 0.0  # settle(): the stub's state is always current
    return sm


@pytest.mark.parametrize("raw,want", [
    (None, None), ("", None), (" ", None), ("0", None), ("off", None), ("OFF", None),
    ("all", dict(all=True, full=[])), ("1", dict(all=True, full=[])), ("on", dict(all=True, full=[])),
    ("all,k0,k4", dict(all=True, full=[0, 4])), ("k4,k0,k4", dict(all=False, full=[0, 4])),
    (" all , K12 ", dict(all=True, full=[12])),
])
def test_spec(raw, want):
    assert J.turn1_margin_spec(raw) == want


@pytest.mark.parametrize("raw", ["4", "0,4", "all,4", "k", "k-1", "kx", "all,", "yes", "k0;k4"])
def test_spec_refuses_anything_else(raw):
    with pytest.raises(ValueError, match="FLASHNEXT_PD_TURN1_MARGINS"):
        J.turn1_margin_spec(raw)


def test_parse_args_stops_a_bad_spec_before_the_service(monkeypatch):
    monkeypatch.delenv(J.TURN1_MARGINS_ENV, raising=False)
    J.parse_args([])
    monkeypatch.setenv(J.TURN1_MARGINS_ENV, "all,k0,k4")
    J.parse_args([])
    monkeypatch.setenv(J.TURN1_MARGINS_ENV, "0,4")
    with pytest.raises(SystemExit):
        J.parse_args([])


def test_turn1_margins_every_position_once_per_prefill_pool():
    cli = _Turn1Cli()
    sm = _smoke(cli)
    mt = sm.s_multiturn()
    res = sm.turn1_margins(J.turn1_margin_spec("all,k0,k4"))
    want_places = [dict(turn1=dict(pool=0, chip=0), turn3=dict(pool=1, chip=1), single=dict(pool=0, chip=2)),
                   dict(turn1=dict(pool=1, chip=4), turn3=dict(pool=0, chip=5), single=dict(pool=1, chip=6))]
    assert [s["session"] for s in res["sessions"]] == [0, 1]
    assert res["probed"] == 2 * 2 * 12 and res["seed"] == J.margin_seed()[0]
    steps = J.MARGIN_STEPS
    # per session and prefill pool (single shares turn1's pool: not probed again): k0 and k4 (full bracket) and k3
    # (a screened near-tie) bisect, 9 clear positions cost greedy + one draw at CLEAR
    assert res["requests"] == 2 * 2 * (3 * (3 + steps) + 9 * 2)
    for s, places, ms in zip(res["sessions"], want_places, mt["sessions"]):
        assert s["placements"] == places and s["prompt"] == ms["prompt"][0] and len(s["turn1"]) == 12
        assert s["aliases"] == dict(single="turn1") and sorted(s["sides"]) == ["turn1", "turn3"]
        for side, rows in s["sides"].items():
            assert [r["k"] for r in rows] == list(range(12)), side
            for r in rows:
                k = r["k"]
                assert r["generated"] == s["turn1"][k] and r["generated_is_top1"] and r["consistent"], (side, r)
                assert r["bracket_hi"] == (J.MARGIN_HI if k in (0, 4) else J.CLEAR)
                if k in _Turn1Cli.NEAR_AT:
                    assert r["near_tie"] and r["top2"] == _Turn1Cli.FLIP + k and r["requests"] == 3 + steps
                    assert r["margin_lo"] < _Turn1Cli.NEAR <= r["margin_hi"] and abs(r["margin"] / 0.25 - 1) < 0.05
                elif k == 4:  # a clear position with the full bracket: its margin, bisected
                    assert r["near_tie"] is False and r["requests"] == 3 + steps and r["top2"] == _Turn1Cli.FLIP + k
                    assert r["margin_lo"] < _Turn1Cli.CLEAR_M <= r["margin_hi"]
                else:  # screened and clear: m > CLEAR from one draw
                    assert r["near_tie"] is False and r["requests"] == 2 and r["margin_lo"] == J.CLEAR
                    assert r["margin_hi"] is None and r["margin"] is None and r["top2"] is None
    assert sorted((x["session"], x["side"], x["k"]) for x in res["near_ties"]) == sorted(
        (si, side, k) for si in (0, 1) for side in ("turn1", "turn3") for k in _Turn1Cli.NEAR_AT)
    probes = [c for c in cli.calls if "-t1m-" in c["rid"]]  # every probe request: one token, on its placement
    assert {c["rid"].split("-")[3] for c in probes} == {"turn1", "turn3"}
    assert len(probes) == res["requests"] and all(c["max_new"] == 1 and c["accept"] == "real" for c in probes)
    for c in probes:
        si, side = int(c["rid"].split("-")[1][2:]), c["rid"].split("-")[3]
        assert (c["pool"], c["chip"]) == tuple(want_places[si][side].values()), c
        assert ("sample" in c) == ("seed" in c) and (c.get("sample") or [0, 2, 1.0])[1:] == [2, 1.0]
    brief = J.turn1_brief(dict(res, seconds=1.0))
    assert brief["requests"] == res["requests"] and brief["near_ties"] == 8 and brief["seconds"] == 1.0
    assert sorted(brief["full"]) == sorted(f"s{si} k{k} {side}" for si in (0, 1) for k in (0, 4)
                                           for side in ("turn1", "turn3"))
    assert brief["full"]["s1 k0 turn1"][:2] == [res["sessions"][1]["turn1"][0], _Turn1Cli.FLIP]


def test_listed_positions_only_and_past_the_end():
    sm = _smoke(_Turn1Cli())
    sm.s_multiturn()
    res = sm.turn1_margins(J.turn1_margin_spec("k4,k99"))
    for s in res["sessions"]:
        assert {side: [r["k"] for r in rows] for side, rows in s["sides"].items()} == dict(turn1=[4], turn3=[4])
    assert res["probed"] == 4 and res["near_ties"] == []


def test_report_only(monkeypatch):
    """The probe runs after the suites: the multiturn suite's output is the one without it, and the verdict's kills,
    flags and the AgentX gate read nothing of it."""
    sm = _smoke(_Turn1Cli())
    mt = sm.s_multiturn()
    ref = copy.deepcopy(mt)
    S = dict(suites=dict(multiturn=mt), kills=[], flags=[])
    S0 = copy.deepcopy(S)
    S["turn1_margins"] = J.turn1_margins_step(sm, True, J.turn1_margin_spec("all,k0,k4"))
    assert mt == ref and S["turn1_margins"]["probed"] == 48 and S["turn1_margins"]["seconds"] >= 0
    J.verdict(S)
    J.verdict(S0)
    assert (S["kills"], S["flags"]) == (S0["kills"], S0["flags"])
    assert J.bench_gate(S) == J.bench_gate(S0)
    fresh = _smoke(_Turn1Cli())
    assert fresh.s_multiturn() == ref  # the same stub without the probe: S-P4 unchanged


def test_step_records_a_failure_and_a_skip():
    class Boom:
        def turn1_margins(self, spec):
            raise RuntimeError("no service")

    r = J.turn1_margins_step(Boom(), True, dict(all=True, full=[]))
    assert r["error"] == "RuntimeError: no service" and "seconds" in r
    assert J.turn1_brief(r) == dict(error="RuntimeError: no service", skipped=None, seconds=r["seconds"])
    r = J.turn1_margins_step(Boom(), False, dict(all=True, full=[]))
    assert r["skipped"] == "service not alive"
    sm = _smoke(_Turn1Cli())  # the multiturn suite did not run (or failed before turn 1)
    assert sm.turn1_margins(dict(all=True, full=[])) == dict(skipped="the multiturn suite recorded no turn 1")
