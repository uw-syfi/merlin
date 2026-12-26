"""Closed-loop AgentX runs (warm-up, one-hour window) of Ergo's real scheduler and KV cache on the virtual clock.

`agentx_harness` replays the harness (lanes seeded at t*, primers, accelerated warm-up, handoff, recorded think times,
subagent and flat branches with their joins, recycling, idle caps) on `agentx_corpus`; this module puts one Ergo engine
under it: nothing about the served stream is read from a run, so cache hits, request gaps, paging and queueing are
predictions.

Per request: TTFT and latency count from the harness's send; TPOT = (last - first token) / (output - 1); P90
interactivity = 1000 / p90 TPOT. tok/s/chip = (input + output tokens of the requests finished by window + grace) /
(window + grace if any request was cut, else the last response) / chips.

Draft acceptance is an input: "real" (`AcceptProcess`, fitted on recorded blocks), "forced" (`ForcedAccept`: the fixed
tokens per verify step of SemiAnalysis's speed runs), or a tuple of such lengths for 1, 2, ... drafts.

Not modeled: the served tokens' text, harness dispatch latency, failures other than the
frontend's span check. C1's ahead-dispatched verify blocks are priced by their measured step interval, not simulated.

  python -m merlin.serving.ergo.sim.agentx --profile C32 --corpus traces.jsonl [--accept forced] [--seeds 3]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.kvcache import PAGE
from merlin.sim.schema import StepCostModel

from . import agentx_corpus as AC
from .agentx_harness import GRACE_S, WINDOW_S, HarnessReplay
from .cost_model import ErgoCostConfig, ErgoCostModel
from .sim_runner import AcceptProcess, ForcedAccept, build_engine

ENTRIES = 393  # the one-hour tasks' corpus entries
LANES = {"C1": 1}  # else 32
# The client's request_ack - request_start (ms, us per prompt token: body read, chat template, tokenizer): j1049's fit;
# at C32 it varies more (median 0.14 s, mean 0.46 s), against a TTFT of seconds.
FRONTEND = (9.0, 1.05)
TEMPLATE_TOKENS = 103  # measured ISL less the corpus' (median, both jobs): the chat template's


def percentile(xs: list[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    i = (len(s) - 1) * p / 100.0
    lo = int(i)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (i - lo)


class ErgoEngine:
    """One Ergo replica as `HarnessReplay` drives it."""

    STALL_S, MAX_STALLS = 0.005, 1_000_000

    def __init__(self, prof: S.Profile, cost_model: StepCostModel, *,
                 accept: AcceptProcess | ForcedAccept | None = None, scheduler_factory: Any = None):
        self.runner, self.sched = build_engine(prof, cost_model, accept=accept, scheduler_factory=scheduler_factory)
        self.cost_model, self.chips, self.accept = cost_model, self.runner.timing.chips, accept
        self.clock = self.runner.timing.clock
        self.span = min(self.sched.max_span_pages() * PAGE, prof.max_context)
        self.records: dict[int, dict[str, Any]] = {}
        self.live: set[int] = set()
        self.counts: Counter = Counter()  # step kinds, paging, and where decoding rows went
        self.seconds: Counter = Counter()  # step kind -> busy seconds
        self.breakdown_s: Counter = Counter()
        self.stalls = 0
        self.rejected: set[int] = set()  # above the KV span: the frontend's HTTP 400
        self._refuse: list[int] = []

    def idle(self) -> bool:
        return not self._refuse and self.sched.idle()

    def submit(self, rid: int, ids: list[int], out: int, *, arrive_s: float, salt: Any = None) -> None:
        if self.idle():
            self.clock.advance_to(arrive_s)
        self.records[rid] = dict(first_token_s=None, last_token_s=None, output_tokens=0, cached_tokens=0)
        if len(ids) + out > self.span:
            self.rejected.add(rid)
            self._refuse.append(rid)
            return
        self.live.add(rid)
        self.sched.add(rid, ids, out, ignore_eos=True, salt=None if salt is None else str(salt))

    def step(self) -> list[int]:
        if self._refuse:
            refused, self._refuse = self._refuse, []
            return refused
        sched = self.sched
        batch = sched.schedule()
        if batch is None:  # (live requests, nothing to run: the service's loop polls)
            self.stalls += 1
            if self.stalls > self.MAX_STALLS:
                raise RuntimeError(f"scheduler stalled: {sched.state()}")
            self.clock.advance_to(self.clock.now_s + self.STALL_S)
            return []
        cached = {s.rid: sched.reqs[s.rid].cached for s in batch.seqs if s.sample and s.rid in sched.reqs}
        toks = self.runner.step(batch)
        cost, summ = self.runner.last_cost, self.runner.last_summary
        self.counts[summ.step_kind] += 1
        self.counts["pages"] += summ.host_kv_fills + summ.host_kv_spills
        self.counts["rows_verified"] += summ.verify_blocks
        self.counts["seqs_decoded"] += summ.decode_seqs
        self.seconds[summ.step_kind] += cost.total_ms / 1e3
        for k, v in cost.breakdown.items():
            self.breakdown_s[k] += v / 1e3
        if hasattr(sched, "note_step"):
            sched.note_step(batch.kind, cost.total_ms / 1e3)
        finished, now = [], self.clock.now_s
        for rid, _tok, fin in sched.complete(batch, toks):
            rec = self.records[rid]
            if rec["first_token_s"] is None:
                rec["first_token_s"], rec["cached_tokens"] = now, cached.get(rid, 0)
            rec["last_token_s"] = now
            rec["output_tokens"] += 1
            if fin is not None:
                finished.append(rid)
                self.live.discard(rid)
                if self.accept is not None:
                    self.accept.forget(rid)
        return finished


class ErgoHarnessReplay(HarnessReplay):
    """`HarnessReplay` with the run's accounting."""

    def result(self) -> dict[str, Any]:
        eng, t0, end = self.engine, self.t0, self.window_s + self.grace_s
        reqs = []
        for rid, m in self.meta.items():
            tree, rec = self.trees[m["tree"]], eng.records.get(rid) or {}
            tr = tree.plan.streams[m["sid"]].turns[m["k"]]
            first, last = rec.get("first_token_s"), rec.get("last_token_s")
            reqs.append(dict(trace=tree.plan.trace_id, src=list(tr.src), kind=m["kind"], lane=tree.lane,
                             phase="primer" if m["primer"] else "warmup" if m["warm"] else "profiling",
                             sent=m["sent"] - t0, isl=m["len"], osl=tr.osl, out=rec.get("output_tokens", 0),
                             cached=rec.get("cached_tokens", 0), first=None if first is None else first - t0,
                             last=None if last is None else last - t0, rejected=rid in eng.rejected,
                             done=last is not None and rid not in eng.live and last - t0 <= end))
        res = summarize(reqs, end, eng.chips)
        res.update(lanes=self.lanes, entries=len(self.plans), traces_drawn=self.next_trace,
                   warmup_requests=sum(r["phase"] != "profiling" for r in reqs),
                   primers=sum(r["phase"] == "primer" for r in reqs), warmup_s=t0, stalls=eng.stalls,
                   steps={k: v - self.at_counts[k] for k, v in eng.counts.items()},
                   busy_s={k: v - self.at_seconds[k] for k, v in eng.seconds.items()},
                   breakdown_s={k: v - self.at_breakdown[k] for k, v in eng.breakdown_s.items()},
                   window_requests=reqs)
        return res

    def start_window(self, t0: float) -> None:
        eng = self.engine
        self.at_counts, self.at_seconds = Counter(eng.counts), Counter(eng.seconds)
        self.at_breakdown = Counter(eng.breakdown_s)
        super().start_window(t0)


def summarize(reqs: list[dict[str, Any]], end_s: float, chips: int) -> dict[str, Any]:
    """The harness's accounting."""
    prof = [r for r in reqs if r["phase"] == "profiling" and not r["rejected"]]
    done = [r for r in prof if r["done"]]
    duration = end_s if len(done) < len(prof) else max((r["last"] for r in done), default=end_s)
    ttft = [r["first"] - r["sent"] for r in done]
    tpot = [1e3 * (r["last"] - r["first"]) / (r["out"] - 1) for r in done if r["out"] > 1]
    isl = sum(r["isl"] for r in done)
    p50, p90 = percentile(tpot, 50), percentile(tpot, 90)
    return dict(
        requests=len(done), cut=len(prof) - len(done), rejected=sum(r["rejected"] for r in reqs), duration_s=duration,
        input_tokens=isl, output_tokens=sum(r["out"] for r in done),
        tok_per_s_per_chip=sum(r["isl"] + r["out"] for r in done) / duration / chips,
        hit_rate=sum(r["cached"] for r in done) / isl if isl else 0.0,
        tpot_ms_p50=p50, tpot_ms_p90=p90, median_interactivity=1e3 / p50 if p50 else 0.0,
        p90_interactivity=1e3 / p90 if p90 else 0.0,
        ttft_s_p50=percentile(ttft, 50), ttft_s_p90=percentile(ttft, 90),
        by_kind=dict(Counter(r["kind"] for r in done)),
    )


def run_agentx(profile: str | S.Profile, rows: list[dict], *, lanes: int | None = None, cost: Any = None,
               cost_overrides: dict[str, Any] | None = None, accept: str | tuple[float, ...] = "real",
               accept_seed: int = 0, global_pages: int | None = None, scheduler_factory: Any = None,
               **harness: Any) -> dict[str, Any]:
    """One run of `profile` (as served: `settings.get`) on the corpus rows; `global_pages`: the
    device pool per rank instead of the profile's; `harness`: `ErgoHarnessReplay`'s options."""
    prof = S.get(profile) if isinstance(profile, str) else profile
    if global_pages is not None:
        prof = replace(prof, global_pages=global_pages)
    cfg = cost or ErgoCostConfig.from_profile(prof.name, dspark_on=prof.dspark_n > 0)
    if cost_overrides:
        cfg = cfg.with_overrides(cost_overrides)
    if accept == "real":
        process = AcceptProcess(accept_seed)
    else:
        process = ForcedAccept(ForcedAccept.LENGTHS if accept == "forced" else accept, accept_seed)
    engine = ErgoEngine(prof, ErgoCostModel(cfg), accept=process if prof.dspark_n > 0 else None,
                        scheduler_factory=scheduler_factory)
    replay = ErgoHarnessReplay(engine, rows, lanes=lanes or LANES.get(prof.name, 32),
                               **{"frontend": FRONTEND, "template_tokens": TEMPLATE_TOKENS, **harness})
    replay.run()
    res = replay.result()
    res.update(profile=prof.name, global_pages=prof.global_pages, cost_model=cfg.name, accept=accept,
               accept_seed=accept_seed)
    return res


def main(argv: list[str] | None = None) -> int:
    from .replay import _parse_kv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="C32")
    ap.add_argument("--override", action="append", default=[], help="profile field, key=value")
    ap.add_argument("--cost", action="append", default=[], help="cost table field, key=value")
    ap.add_argument("--corpus", type=Path, help="default: the pinned corpus in the Hugging Face cache")
    ap.add_argument("--entries", type=int, default=ENTRIES)
    ap.add_argument("--lanes", type=int)
    ap.add_argument("--global-pages", type=int, help="device KV pages per rank (default: the profile's)")
    ap.add_argument("--window-s", type=float, default=WINDOW_S)
    ap.add_argument("--grace-s", type=float, default=GRACE_S)
    ap.add_argument("--accept", default="real",
                    help="real | forced | tokens per verify step for 1, 2, ... drafts, comma-separated")
    ap.add_argument("--seeds", type=int, default=1, help="acceptance seeds (the corpus and the lanes stay the same)")
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args(argv)
    prof = S.get(a.profile)
    if a.override:
        prof = replace(prof, **{k: type(getattr(prof, k))(v) for k, v in _parse_kv(a.override).items()})
    accept = a.accept if a.accept in ("real", "forced") else tuple(float(x) for x in a.accept.split(","))
    rows = AC.load_corpus(a.corpus, a.entries)
    out = []
    for seed in range(a.seeds):
        r = run_agentx(prof, rows, lanes=a.lanes, cost_overrides=_parse_kv(a.cost) or None, accept=accept,
                       accept_seed=seed, global_pages=a.global_pages, window_s=a.window_s, grace_s=a.grace_s)
        out.append(r)
        print(f"{prof.name} [{r['cost_model']}, {a.accept}, {r['global_pages']} pages] seed {seed}: "
              f"{r['tok_per_s_per_chip']:.1f} tok/s/chip, P90 "
              f"{r['p90_interactivity']:.2f} tok/s/user (median {r['median_interactivity']:.2f}), TTFT p50 "
              f"{r['ttft_s_p50']:.1f} s p90 {r['ttft_s_p90']:.1f} s, hit {100 * r['hit_rate']:.1f} %, "
              f"{r['requests']} requests, {r['cut']} cut, {r['rejected']} rejected")
    if a.json_out:
        a.json_out.write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
