"""S-P4's divergence probes in plan 57's job A driver (service/pd16_job.py), on CPU: the margin probe against the
served sampler, its seed's uniform against the scheduler's, and the multiturn suite's repeats and probe on a stub
client whose turn 3 flips one near-tie token."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd16_job as J


def test_margin_seed_is_the_schedulers_output_uniform():
    from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler

    seed, ell = J.margin_seed()
    u = J.output_uniform(seed)
    assert abs(ell - math.log(u / (1 - u))) < 1e-12 and abs(ell - 1.0) < 0.05
    s = SimpleNamespace(temperature=0.5, top_k=2, top_p=1.0, seed=seed, rid="r1")
    assert AgentXScheduler.sampling(None, s, 0)[3] == u  # the prefill head's y1 (PDPrefillScheduler: sampling(s, 0))


@pytest.mark.parametrize("m", [5e-4, 0.004, 0.3, 0.95, 1.2, 2.5, 10.0, 50.0])
def test_margin_probe_recovers_the_sampler_margin(m):
    """probe_margin against the served sampler (ops/sampling.sample_rows) on candidates with a known top-1 / top-2
    margin: the bracket holds m within the bisection's resolution and the other id seen is the top-2."""
    torch = pytest.importorskip("torch")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import sampling as samp_ops

    seed, ell = J.margin_seed()
    u = J.output_uniform(seed)
    v = torch.tensor([[20.0, 20.0 - m, 17.0 - m, 15.0 - m]], dtype=torch.float32)
    ids = torch.tensor([[11, 22, 33, 44]], dtype=torch.int32)

    def draw(T):
        samp = torch.tensor([[T, 2.0, 1.0, u]], dtype=torch.float32)
        return int(samp_ops.sample_rows(v, ids, samp, torch.tensor([11], dtype=torch.int32), 4)[0])

    r = J.probe_margin(lambda: 11, draw, ell)
    assert r["top1"] == 11 and r["consistent"], r
    assert len(r["draws"]) == (1 if m > J.MARGIN_HI else 2 if m <= J.MARGIN_LO else 2 + J.MARGIN_STEPS)
    if m > J.MARGIN_HI:
        assert r["margin_lo"] == J.MARGIN_HI and r["margin_hi"] is None and r["top2"] is None
        assert r["near_tie"] is False and r["margin"] is None
    elif m <= J.MARGIN_LO:
        assert r["margin_hi"] == J.MARGIN_LO and r["margin_lo"] is None and r["top2"] == 22 and r["near_tie"]
    else:
        assert r["margin_lo"] * 0.999 <= m <= r["margin_hi"] * 1.001, r
        assert r["margin_hi"] / r["margin_lo"] < 1.05 and abs(r["margin"] / m - 1) < 0.05
        assert r["top2"] == 22 and r["near_tie"] == (m <= 1.0)


class _PairCli:
    """A fake /generate for S-P4: a fixed stream per prompt (f), except that the first request on pool 0 / chip 5
    (session 1's turn 3) emits FLIP + j at output 6. A one-token request continues a stream seen before at its
    position j and answers as the served sampler would with top-1 f(P, j), top-2 FLIP + j and margin MARGIN.
    /state lists every finished request's cached / c_d (the longest earlier prefix on its pool / chip, in blocks)."""
    FLIP, MARGIN = 300, 0.25

    def __init__(self):
        self.seen, self.done, self.by_pool, self.by_chip, self.flipped = [], [], {}, {}, False

    @staticmethod
    def f(P, j):
        return 100 + (len(P) + 7 * j) % 50

    @staticmethod
    def _hit(prev, prompt):
        best = 0
        for q in prev:
            n = 0
            for a, b in zip(q, prompt):
                if a != b:
                    break
                n += 1
            best = max(best, n)
        return best // 32 * 32

    def generate(self, rid, prompt, max_new, pd=None, **_):
        pool, chip = pd["pool"], pd["chip"]
        base = [P for P in self.seen if len(prompt) > len(P) and prompt[:len(P)] == P]
        if max_new == 1 and base:
            P = max(base, key=len)
            j = len(prompt) - len(P)
            top1, top2 = self.f(P, j), self.FLIP + j
            tok = top1
            if "sample" in pd:
                T, u = pd["sample"][0], J.output_uniform(pd["seed"])
                tok = top1 if 1.0 / (1.0 + math.exp(-self.MARGIN / T)) > u else top2
            toks = [tok]
        else:
            self.seen.append(list(prompt))
            toks = [self.f(prompt, j) for j in range(max_new)]
            if (pool, chip) == (0, 5) and not self.flipped:
                self.flipped = True
                toks[6] = self.FLIP + 6
        self.done.append(dict(request_id=rid, cached=self._hit(self.by_pool.get(pool, []), prompt),
                              c_d=self._hit(self.by_chip.get(chip, []), prompt)))
        self.by_pool.setdefault(pool, []).append(list(prompt) + toks)
        self.by_chip.setdefault(chip, []).append(list(prompt) + toks)
        return dict(tokens=toks, reason="length")

    def state(self):
        return dict(replicas=[dict(stats=dict(router=dict(debug_done=list(self.done), inflight=0)))])


def test_multiturn_repeats_and_probes_the_first_divergence(monkeypatch):
    sm = J.Smoke.__new__(J.Smoke)
    sm.a = SimpleNamespace(turn_tokens=12, turn_ctx=2048, turn_repeats=3, margin_steps=J.MARGIN_STEPS)
    sm.cli, sm.tok, sm.G, sm.P, sm.n = _PairCli(), J.Tok("bytes"), 8, 2, 0
    sm.fresh_s = 0.0  # settle(): the stub's state is always current
    out = sm.s_multiturn()
    assert out["mechanics_ok"] and not out["outputs_equal"] and out["repeats_equal"], out
    s0, s1 = out["sessions"]
    assert s0["turn3_vs_single_equal"] and s0["at_divergence"] is None and s0["margin_probe"] is None
    assert s0["self_consistent"] == dict(turn3=True, single=True)
    assert s1["pools"] == [1, 1, 0, 1] and s1["groups"] == [4, 4, 5, 6] and s1["first_divergence"] == 6
    assert s1["c_d"][2] == 0 and s1["digests"]["turn3"] != s1["digests"]["single"]
    reps = s1["repeats"]  # the flip was the original's only: every repeat pair is equal, turn 3 differs from it
    assert len(reps) == 3 and all(r["equal"] and r["turn3"]["vs_first"] == 6 for r in reps), reps
    assert all(r["single"]["vs_first"] is None and r["turn3"]["c_d"] > 0 for r in reps)
    assert s1["self_consistent"] == dict(turn3=False, single=True)
    at = s1["at_divergence"]
    assert at["k"] == 6 and at["source"] == "original" and at["window_from"] == 4
    assert at["turn3"][2] == _PairCli.FLIP + 6 and at["single"][2] != at["turn3"][2]
    assert at["turn3"][:2] == at["single"][:2] and len(at["prefix_digest"]) == 16
    assert at["turn3_digest"] == s1["digests"]["turn3"] and at["single_digest"] == s1["digests"]["single"]
    mp = s1["margin_probe"]
    assert mp["k"] == 6 and mp["seed"] == J.margin_seed()[0]
    for name in ("turn3", "single"):
        r = mp[name]
        assert r["top2"] == _PairCli.FLIP + 6 and r["consistent"] and r["near_tie"], (name, r)
        assert r["margin_lo"] < _PairCli.MARGIN <= r["margin_hi"] and r["requests"] == 3 + J.MARGIN_STEPS
    assert mp["turn3"]["generated"] == _PairCli.FLIP + 6 and not mp["turn3"]["generated_is_top1"]
    assert mp["single"]["generated_is_top1"] and mp["single"]["top1"] == at["single"][2]
    assert out["probes"] == [dict(session=1, k=6, source="original",
                                  **{n: {x: mp[n][x] for x in ("top1", "top2", "margin", "near_tie")}
                                     for n in ("turn3", "single")})]
    tail = J.sp4_detail(out)
    assert tail.startswith(" [session 1 at token 6: margins turn3 0.2") and "repeats equal True" in tail, tail


def test_multiturn_keeps_token_ids_only_under_kv_diag(monkeypatch):
    """FLASHNEXT_PD_KV_DIAG (plan 95): S-P4 keeps every turn's output ids, the turn-3 / single-shot prompt and each
    repeat side's ids next to their digests; the suite's verdicts and every other field are those without it."""
    outs = {}
    for on in (False, True):
        monkeypatch.setattr(J, "KV_DIAG", on)
        sm = J.Smoke.__new__(J.Smoke)
        sm.a = SimpleNamespace(turn_tokens=12, turn_ctx=2048, turn_repeats=3, margin_steps=J.MARGIN_STEPS)
        sm.cli, sm.tok, sm.G, sm.P, sm.n = _PairCli(), J.Tok("bytes"), 8, 2, 0
        sm.fresh_s = 0.0
        outs[on] = sm.s_multiturn()
    on, off = outs[True], outs[False]
    for s in on["sessions"]:
        ids = s.pop("token_ids")
        assert J.digest(ids["turn3"]) == s["digests"]["turn3"] and J.digest(ids["single"]) == s["digests"]["single"]
        assert len(ids["turn1"]) == len(ids["turn2"]) == 12 and len(ids["prompt"]) == s["prompt"][-1]
        p1, p2 = s["prompt"][0], s["prompt"][1]  # turns 1-2's prompts are its prefixes, each turn's output after them
        assert ids["prompt"][p1:p1 + 12] == ids["turn1"] and ids["prompt"][p2:p2 + 12] == ids["turn2"]
        for r in s["repeats"]:
            for name in ("turn3", "single"):
                assert J.digest(r[name].pop("tokens")) == r[name]["digest"]
    assert on == off
