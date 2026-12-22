"""main's profiles take main's host decisions: AGENTX_2CHIP (the 2-chip task's profile, host tier on), X (four DP
groups) and AGENTX_PD16's prefill pool (PDPrefillScheduler, host tier on) are each driven over the fake engine with a
fixed synthetic request stream, and every decision they hand the engine and the frontend must equal what
origin/main 51d52440 decides on the same stream (data/main_host_decisions.json.gz).

The stream is plain random token ids (no corpus text): closed-loop multi-turn sessions over two shared system
prompts, subagent fan-outs that arrive together, affinity keys and cancels, at a capacity reduced so that it evicts
from every class, moves snapshots to the bank, spills to the host tier and restores from it. The decision log holds,
step by step: the arrivals, placements and admissions (group, restored depth; a wait is the step a request is
admitted at), prefill chunks and their shapes, decode batches, snapshots (depth, bank or slot), slot frees and bank
moves, host spills / restores / frees (block lists longer than 8 as their length, ends and a SHA-256 prefix), cancels
and finishes, each step's allocator occupancy, and main's end-of-run counters.

The harness uses only APIs origin/main already had: the reference is this file run as a script on main's tree,
`PYTHONPATH=<origin/main checkout> python test_host_decisions.py <out.json.gz>` (the same bytes on every run). Only a
deliberate change of main's profiles' host decisions regenerates it, from the new base."""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import os
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.serving.qwen3_8_flash_next.service.agentx_scheduler import AgentXScheduler
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import BLOCK, UNIT_BYTES, FakeConfig, FakeEngine

FIXTURE = Path(__file__).parent / "data" / "main_host_decisions.json.gz"
# profile -> (DP groups of one replica, engine overrides that put the stream near capacity)
CASES = {
    "AGENTX_2CHIP": (1, dict(num_blocks=1025, num_slots=10, snapshot_bank=6, host_kv_bytes=2400 * UNIT_BYTES)),
    "X": (4, dict(num_blocks=513, num_slots=8, snapshot_bank=6)),
}
# P/D deployment -> its prefill pool's engine overrides (PDPrefillScheduler; exports are stubbed)
PD_CASES = {
    "AGENTX_PD16": dict(num_blocks=769, num_slots=8, host_kv_bytes=1600 * UNIT_BYTES,
                        host_kv_reserve_bytes=1600 * UNIT_BYTES),
}
MAX_STEPS = 20000


def _toks(rng, n):
    return [rng.randrange(1000, 200000) for _ in range(n)]


class Stream:
    """Closed-loop sessions: each turn's prompt extends the session's conversation (the previous prompt, a synthetic
    reply and a new user message); sessions share two system prompts; some turns fan out into three subagents that
    share the parent context and arrive together; some requests are cancelled a few steps after arrival; a
    conversation that would outgrow `max_prompt` restarts from its system prompt. A session's next turn arrives
    `think` steps after its previous one ended. Every draw happens in a fixed order per session, so the records depend
    only on the scheduler's (deterministic) finish steps."""

    def __init__(self, seed=0, sessions=8, turns=6, max_prompt=20000, max_new=(8, 40)):
        rng = random.Random(seed)
        self.systems = [_toks(rng, 3000), _toks(rng, 1504)]
        self.max_prompt = max_prompt
        self.sessions = []
        for i in range(sessions):
            srng = random.Random(seed * 7919 + i)
            plan = []
            for t in range(turns):
                r = srng.random()
                kind = "fan" if (t > 0 and r < 0.25) else ("cancel" if r > 0.9 else "one")
                plan.append(dict(kind=kind, user=srng.choice((24, 160, 700, 2100, 5200)),
                                 reply=srng.randrange(40, 400), think=srng.randrange(0, 4),
                                 max_new=srng.randrange(*max_new), cancel_after=srng.randrange(1, 12),
                                 kids=[srng.choice((96, 900, 3000)) for _ in range(3)]))
            sysp = self.systems[i % 2]
            self.sessions.append(dict(rng=srng, plan=plan, turn=0, ctx=sysp + _toks(srng, srng.randrange(200, 4000)),
                                      sys=sysp, due=2 * i, open=set(), aff=f"s{i}"))
        self.next_rid = 0
        self.cancels = {}  # step -> [rid]
        self.owner = {}  # rid -> session

    def done(self):
        return all(s["turn"] >= len(s["plan"]) and not s["open"] for s in self.sessions) and not self.cancels

    def _rec(self, s, prompt, max_new):
        rid = self.next_rid
        self.next_rid += 1
        self.owner[rid] = s
        s["open"].add(rid)
        return dict(op="new", rid=rid, request_id=f"req-{rid}", prompt=prompt, max_new=max_new, ignore_eos=True,
                    eos=[], temperature=0.0, top_k=1, top_p=1.0, seed=None, affinity=s["aff"])

    def records(self, step):
        out = [dict(op="cancel", rid=rid) for rid in self.cancels.pop(step, [])]
        for s in self.sessions:
            if s["open"] or s["turn"] >= len(s["plan"]) or s["due"] != step:
                continue
            p = s["plan"][s["turn"]]
            rng = s["rng"]
            grow = p["user"] + (max(p["kids"]) if p["kind"] == "fan" else 0) + p["max_new"] + 64
            if len(s["ctx"]) + grow > self.max_prompt:
                s["ctx"] = s["sys"] + _toks(rng, rng.randrange(200, 4000))  # a new conversation on the same system
            base = s["ctx"] + _toks(rng, p["user"])
            if p["kind"] == "fan":
                for k in p["kids"]:
                    out.append(self._rec(s, base + _toks(rng, k), p["max_new"]))
            else:
                out.append(self._rec(s, base, p["max_new"]))
                if p["kind"] == "cancel":
                    self.cancels.setdefault(step + p["cancel_after"], []).append(out[-1]["rid"])
            s["ctx"] = base + _toks(rng, p["reply"])
        return out

    def ended(self, rid, step):
        s = self.owner.pop(rid, None)
        if s is None:
            return
        s["open"].discard(rid)
        if not s["open"]:
            s["due"] = step + 1 + s["plan"][s["turn"]]["think"]
            s["turn"] += 1


def _squash(v):
    """A list longer than 8 as ["#", its length, a SHA-256 prefix of its JSON, its first and last items]."""
    if isinstance(v, (list, tuple)) and len(v) > 8:
        h = hashlib.sha256(json.dumps(v, separators=(",", ":")).encode()).hexdigest()[:12]
        return ["#", len(v), h, v[0], v[-1]]
    return v


def _call(c):
    """An engine call without its allocator snapshot, sampled tokens or prompt tokens."""
    op = c["op"]
    if op == "prefill" and "C" in c:
        return [op, c["T"], c["C"], [None if it is None else it[:2] for it in c["items"]]]
    if op == "decode" and "batches" in c:
        return [op, c["B"], c["C"], c["batches"]]
    return [op] + [_squash(c[k]) for k in sorted(c) if k not in ("op", "alloc", "sampling", "out")]


def _stats(sched) -> dict:
    """The end-of-run counters: every scheduler counter (placements by kind, snapshots and their skips by reason,
    evictions by cause, admissions, steps), the prefix caches' and host tiers' counters, the cached tokens."""
    st = sched.stats()
    return dict(counters=dict(sched.counters), placement=st["placement"], prefix_cache=st["prefix_cache"],
                cached_tokens=st["cached_tokens"])


def decision_log(name: str, seed: int = 0) -> dict:
    """AgentXScheduler over PROFILES[name] (its engine kwargs and scheduler knobs, CASES' capacity)."""
    groups, over = CASES[name]
    profile = PROFILES[name]
    kw = profile.engine_kwargs()
    kw.update(over)
    known = inspect.signature(FakeConfig.__init__).parameters
    cfg = FakeConfig(**{k: v for k, v in kw.items() if k in known})  # the fake models no dtypes
    eng = FakeEngine(cfg, 0, profile.world, n_groups=groups, grid=profile.grid())
    ev = []
    sched = AgentXScheduler(eng, cfg, profile=profile, block=BLOCK,
                            emit=lambda kind, items, t: ev.append((kind, items)), **profile.scheduler_knobs())
    stream = Stream(seed=seed, max_prompt=min(20000, profile.max_context // 2))
    steps = []
    for step in range(MAX_STEPS):
        recs = stream.records(step)
        n0, e0 = len(eng.calls), len(ev)
        sched.step(recs)
        events = []
        for kind, items in ev[e0:]:
            if kind == "tokens":
                fin = [[rid, reason] for rid, toks, reason in items if reason is not None]
                for rid, _ in fin:
                    stream.ended(rid, step)
                if fin:
                    events.append(["finished", fin])
            elif kind == "cancelled":
                for rid in items:
                    stream.ended(rid, step)
                events.append(["cancelled", list(items)])
            else:
                events.append([kind, [list(x) for x in items]])
        calls = [_call(c) for c in eng.calls[n0:]]
        if recs or events or calls:
            arrived = [[r["rid"], len(r["prompt"]), r["max_new"]] if r["op"] == "new" else ["cancel", r["rid"]]
                       for r in recs]
            steps.append([step, arrived, events, calls, eng._alloc_state()])
        if stream.done() and sched.idle():
            break
    else:
        raise AssertionError(f"{name}: the stream did not drain in {MAX_STEPS} steps")
    return dict(profile=name, steps=steps, stats=_stats(sched))


def pd_decision_log(name: str, seed: int = 0) -> dict:
    """The prefill pool of P/D deployment `name`: PDPrefillScheduler over the fake prefill engine (rank 0), with
    PD_CASES' capacity; a request is exported (stub exporter, no decode side) the step after it is prefilled."""
    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import make_engine

    pre = replace(PROFILES[name].pool_profile("prefill"), **PD_CASES[name])
    eng, ecfg = make_engine(pre, "prefill", 0, pre.world, log=lambda *a: None)
    ev = []
    sched = PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=pre.max_num_seqs,
                               max_batch_tokens=pre.max_batch_tokens,
                               emit=lambda kind, items, t: ev.append((kind, items)),
                               exporter=lambda *a, **k: None, rank=0, log=lambda *a: None)
    stream = Stream(seed=seed, max_prompt=min(20000, pre.max_context // 2), max_new=(0, 1))
    exports, steps = [], []
    for step in range(MAX_STEPS):
        recs = stream.records(step) + exports
        exports = []
        n0, e0 = len(eng.calls), len(ev)
        sched.step(recs)
        events = []
        for kind, items in ev[e0:]:
            if kind == "prefilled":
                rids = [it[0] for it in items]
                exports += [dict(op="export", rid=rid, c0=0, offset=0, nbytes=0) for rid in rids]
                events.append([kind, rids])
            elif kind == "exported":
                rids = [it[0] for it in items]
                for rid in rids:
                    stream.ended(rid, step)
                events.append([kind, rids])
            elif kind == "cancelled":
                for rid in items:
                    stream.ended(rid, step)
                events.append([kind, list(items)])
            elif kind == "admit":
                events.append([kind, [list(x[:3]) for x in items]])
        calls = [_call(c) for c in eng.calls[n0:]]
        if recs or events or calls:
            arrived = [[r["rid"], len(r["prompt"])] if r["op"] == "new" else [r["op"], r["rid"]] for r in recs]
            steps.append([step, arrived, events, calls, eng._alloc_state()])
        if stream.done() and sched.idle() and not exports:
            break
    else:
        raise AssertionError(f"{name}: the stream did not drain in {MAX_STEPS} steps")
    return dict(profile=name, pool="prefill", steps=steps, stats=_stats(sched))


def log_of(name: str) -> dict:
    out = decision_log(name) if name in CASES else pd_decision_log(name)
    return json.loads(json.dumps(out, default=list))  # tuples as lists, as the fixture holds them


def _keeps(want, got, at: str) -> None:
    """Every counter main reports keeps main's value; a dict may gain counters main does not have."""
    if isinstance(want, dict):
        assert isinstance(got, dict), at
        for k, v in want.items():
            assert k in got, f"{at}.{k}: gone"
            _keeps(v, got[k], f"{at}.{k}")
    else:
        assert got == want, (at, want, got)


@pytest.mark.parametrize("name", [*CASES, *PD_CASES])
def test_mains_profiles_take_mains_host_decisions(name, monkeypatch):
    for k in [k for k in os.environ if k.startswith("FLASHNEXT_")]:  # no override of any scheduler knob
        monkeypatch.delenv(k)
    with gzip.open(FIXTURE, "rt") as f:
        want = json.load(f)[name]
    got = log_of(name)
    for a, b in zip(got["steps"], want["steps"]):
        assert a == b, (f"{name}: step {b[0]} differs from origin/main's\n main: {json.dumps(b)[:1500]}\n"
                        f" here: {json.dumps(a)[:1500]}")
    assert len(got["steps"]) == len(want["steps"]), (len(got["steps"]), len(want["steps"]))
    _keeps(want["stats"], got["stats"], name)


def main(path):
    out = {name: log_of(name) for name in (*CASES, *PD_CASES)}
    raw = json.dumps(out, separators=(",", ":")).encode()
    with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:  # reproducible bytes
        g.write(raw)
    for name, log in out.items():
        print(name, "steps", len(log["steps"]))


if __name__ == "__main__":
    main(sys.argv[1])
