"""CPU scheduler-in-the-loop replay & A/B comparison CLI for Ergo.

Drives Ergo's *real* production `Scheduler` / `DSparkScheduler` / `BatchSpecScheduler` + `KVGroup`
prefix cache on a deterministic `VirtualClock` (injected into both `ErgoSimRunner` and `Scheduler`
so time-based policies like `admit_skip_s` and `admit_age_s` evaluate in simulated time!).

Supports:
  - Built-in multi-turn traces: `single-long`, `agentx-mini`, `agentx-medium`, `agentx-long`
  - Custom JSON trace files (with optional `after_rid` / `think_s` closed-loop turn dependencies)
  - ServingStudioSim `text-generation-session-execution-v2` `.csv` trace files

Examples:
    # Baseline C32 batched DSPARK replay with component breakdown (pure CPU, <1 s):
    python -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini

    # A/B comparison: impact of b54630c fresh-output throttle fix + j578 flat decode v2:
    python -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-long \\
        --compare-cost decode_a_out_sync_bug=false,decode_cp_flat_v2=true

    # Project a 1-chip kernel benchmark JSONL onto full 16-chip C32:
    python -m merlin.serving.ergo.sim.replay --profile C32 --trace agentx-mini \\
        --compare-bench /tmp/my_moe_prefill.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from merlin.serving.ergo.neuron.engine import layout as LY
from merlin.serving.ergo.service import settings as S
from merlin.serving.ergo.service.scheduler import make_scheduler
from merlin.sim.runner import ReplaySummary

from .cost_model import ErgoCostConfig, ErgoCostModel
from .sim_runner import ErgoSimRunner


@dataclass(frozen=True)
class TraceEvent:
    """Single arrival event in a deterministic replay workload.

    When `after_rid` is set, this turn arrives `think_s` seconds after `after_rid`
    completes (closed-loop multi-turn agentic dependency, matching AgentX).
    """

    rid: int
    arrive_s: float
    prompt_ids: list[int]
    max_tokens: int
    after_rid: int | None = None
    think_s: float = 0.0


def build_synthetic_trace(name: str, seed: int = 42) -> list[TraceEvent]:
    """Generate deterministic multi-turn prefix-sharing agentic traces (pure Python)."""
    rng = random.Random(seed)
    events: list[TraceEvent] = []
    rid = 1

    if name == "single-long":
        base = [rng.randrange(100, 50_000) for _ in range(4096)]
        events.append(TraceEvent(rid=1, arrive_s=0.0, prompt_ids=base, max_tokens=64))
        events.append(
            TraceEvent(
                rid=2,
                arrive_s=0.0,
                prompt_ids=base + [rng.randrange(100, 50_000) for _ in range(512)],
                max_tokens=64,
                after_rid=1,
                think_s=0.5,
            )
        )
        return events

    if name == "agentx-long":
        # 32-lane multi-turn C32 workload (24k-98k context, ~78% cache hit, 192-640 output tokens)
        # exercising KV capacity pressure, CP4 global attention, and batched DSPARK concurrency.
        shared_sys = [rng.randrange(100, 50_000) for _ in range(4096)]
        for lane in range(32):
            init_len = rng.choice([24576, 40960, 65536, 98304])
            history = list(shared_sys) + [rng.randrange(100, 50_000) for _ in range(init_len - len(shared_sys))]
            prev_rid: int | None = None
            for turn in range(5):
                out_len = rng.choice([192, 320, 448, 640]) if turn > 0 else 64
                events.append(
                    TraceEvent(
                        rid=rid,
                        arrive_s=lane * 1.5 if turn == 0 else 0.0,
                        prompt_ids=list(history),
                        max_tokens=out_len,
                        after_rid=prev_rid,
                        think_s=0.0 if turn == 0 else rng.uniform(1.5, 6.0),
                    )
                )
                prev_rid = rid
                rid += 1
                delta = rng.choice([1024, 2048, 3072, 6144])
                history = history + [rng.randrange(100, 50_000) for _ in range(delta)]
        return events

    if name == "agentx-c1-subagents":
        # 1 depth-0 lane that fans out concurrent depth-1 subagents (reproducing j1049's subagent overlap
        # where C1's serial DSparkScheduler drops concurrent sequences to plain decode).
        history = [rng.randrange(100, 50_000) for _ in range(4096)]
        prev_rid = None
        for turn in range(6):
            d0_rid = rid
            rid += 1
            events.append(
                TraceEvent(
                    rid=d0_rid,
                    arrive_s=0.0,
                    prompt_ids=list(history),
                    max_tokens=96,
                    after_rid=prev_rid,
                    think_s=0.0 if turn == 0 else 0.2,
                )
            )
            if turn in (1, 2, 3, 4):
                sub_prompt = list(history[:2048]) + [rng.randrange(100, 50_000) for _ in range(1536)]
                sub_rid = rid
                rid += 1
                events.append(
                    TraceEvent(
                        rid=sub_rid,
                        arrive_s=0.0,
                        prompt_ids=sub_prompt,
                        max_tokens=80,
                        after_rid=prev_rid,
                        think_s=0.25,
                    )
                )
            prev_rid = d0_rid
            history = history + [rng.randrange(100, 50_000) for _ in range(512)]
        return events

    if name == "agentx-c32-pressure":
        # 64-lane returning-turn C32 workload (16 active slots/group across 4 DP groups) exercising
        # dspark_track_per_group capacity and host-KV eviction/refill waves.
        shared_sys = [rng.randrange(100, 50_000) for _ in range(2048)]
        for lane in range(64):
            history = list(shared_sys) + [rng.randrange(100, 50_000) for _ in range(6144)]
            prev_rid = None
            for turn in range(2):
                events.append(
                    TraceEvent(
                        rid=rid,
                        arrive_s=lane * 0.02 if turn == 0 else 0.0,
                        prompt_ids=list(history),
                        max_tokens=40 if turn == 0 else 48,
                        after_rid=prev_rid,
                        think_s=0.0 if turn == 0 else 0.5,
                    )
                )
                prev_rid = rid
                rid += 1
                history = history + [rng.randrange(100, 50_000) for _ in range(1024)]
        return events

    if name == "agentx-mini":
        n_lanes, turns_per_lane, init_len, delta_len, out_len = 8, 3, 2048, 512, 32
    elif name == "agentx-medium":
        n_lanes, turns_per_lane, init_len, delta_len, out_len = 16, 4, 4096, 1024, 64
    else:
        raise ValueError(
            f"Unknown trace {name!r}; choices: single-long, agentx-mini, agentx-medium, agentx-long, "
            "agentx-c1-subagents, agentx-c32-pressure"
        )

    shared_sys = [rng.randrange(100, 50_000) for _ in range(512)]
    for lane in range(n_lanes):
        history = list(shared_sys) + [rng.randrange(100, 50_000) for _ in range(init_len - len(shared_sys))]
        prev_rid = None
        for turn in range(turns_per_lane):
            events.append(
                TraceEvent(
                    rid=rid,
                    arrive_s=lane * 0.25 if turn == 0 else 0.0,
                    prompt_ids=list(history),
                    max_tokens=out_len,
                    after_rid=prev_rid,
                    think_s=0.0 if turn == 0 else 1.5,
                )
            )
            prev_rid = rid
            rid += 1
            history = history + [rng.randrange(100, 50_000) for _ in range(delta_len)]
    return events


def load_session_csv(
    path: Path,
    *,
    max_sessions: int = 32,
    max_rounds: int = 8,
    max_context: int = 200_000,
    max_output: int = 512,
    seed: int = 42,
) -> list[TraceEvent]:
    """Load ServingStudioSim `text-generation-session-execution-v2` CSV into `TraceEvent`s."""
    by_sess: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            by_sess[row["session_id"]].append(row)

    rng = random.Random(seed)
    events: list[TraceEvent] = []
    rid = 1
    for lane_idx, sid in enumerate(sorted(by_sess)[:max_sessions]):
        rounds = sorted(by_sess[sid], key=lambda r: int(r.get("round_idx", 0)))[:max_rounds]
        lane_toks: list[int] = []
        prev_rid: int | None = None
        for r_idx, row in enumerate(rounds):
            pref = int(row.get("prefix_len", 0))
            inp = int(row.get("input_len", 1))
            out = max(1, min(max_output, int(row.get("output_len", 1))))
            tot = pref + inp
            if tot + out > max_context:
                scale = max(0.05, (max_context - out - 128) / max(1, tot))
                pref = int(pref * scale) // 128 * 128
                inp = max(128, int(inp * scale))
            if pref > len(lane_toks):
                lane_toks.extend(rng.randrange(100, 50_000) for _ in range(pref - len(lane_toks)))
            prompt = lane_toks[:pref] + [rng.randrange(100, 50_000) for _ in range(max(1, inp))]
            lane_toks = prompt
            arrive_s = float(row.get("arrival_time_ms", 0.0)) / 1000.0 if r_idx == 0 else 0.0
            if r_idx == 0 and arrive_s == 0.0:
                arrive_s = lane_idx * 0.5
            think_s = min(30.0, float(row.get("tool_wait_after_ms", 0.0)) / 1000.0) if r_idx > 0 else 0.0
            events.append(
                TraceEvent(
                    rid=rid,
                    arrive_s=arrive_s,
                    prompt_ids=prompt,
                    max_tokens=out,
                    after_rid=prev_rid,
                    think_s=think_s,
                )
            )
            prev_rid = rid
            rid += 1
    return events


def load_trace(path: Path, *, seed: int = 42) -> list[TraceEvent]:
    """Load either a JSON trace list or a ServingStudioSim session-execution-v2 `.csv`."""
    if path.suffix.lower() == ".csv":
        return load_session_csv(path, seed=seed)
    raw = json.loads(path.read_text(encoding="utf-8"))
    events: list[TraceEvent] = []
    for idx, item in enumerate(raw, 1):
        after = item.get("after_rid")
        events.append(
            TraceEvent(
                rid=int(item.get("rid", idx)),
                arrive_s=float(item.get("arrive_s", 0.0)),
                prompt_ids=[int(x) for x in item["prompt_ids"]],
                max_tokens=int(item["max_tokens"]),
                after_rid=int(after) if after is not None else None,
                think_s=float(item.get("think_s", 0.0)),
            )
        )
    events.sort(key=lambda e: (e.arrive_s, e.rid))
    return events


def _parse_kv(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        for part in item.split(","):
            if not part.strip():
                continue
            k, _, v = part.partition("=")
            out[k.strip()] = v.strip()
    return out


@dataclass(frozen=True)
class ReplayDiagnostics:
    """Scheduler-level host state-machine diagnostics captured during CPU replay (#106)."""

    decode_seq_steps: int = 0
    verify_seq_steps: int = 0
    plain_fallback_seq_steps: int = 0
    untracked_decode_seq_steps: int = 0
    max_step_kv_ops: int = 0
    total_kv_ops: int = 0
    interactivity_p50_tok_s: float = 0.0
    interactivity_p90_tok_s: float = 0.0

    @property
    def plain_decode_pct(self) -> float:
        return (100.0 * self.plain_fallback_seq_steps / self.decode_seq_steps) if self.decode_seq_steps > 0 else 0.0

    @property
    def untracked_decode_pct(self) -> float:
        return (100.0 * self.untracked_decode_seq_steps / self.decode_seq_steps) if self.decode_seq_steps > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decode_seq_steps": self.decode_seq_steps,
            "verify_seq_steps": self.verify_seq_steps,
            "plain_fallback_seq_steps": self.plain_fallback_seq_steps,
            "untracked_decode_seq_steps": self.untracked_decode_seq_steps,
            "plain_decode_pct": round(self.plain_decode_pct, 2),
            "untracked_decode_pct": round(self.untracked_decode_pct, 2),
            "max_step_kv_ops": self.max_step_kv_ops,
            "total_kv_ops": self.total_kv_ops,
            "interactivity_p50_tok_s": round(self.interactivity_p50_tok_s, 2),
            "interactivity_p90_tok_s": round(self.interactivity_p90_tok_s, 2),
        }


def run_replay_with_diagnostics(
    profile_name: str,
    trace: list[TraceEvent],
    *,
    profile_overrides: dict[str, Any] | None = None,
    cost_overrides: dict[str, Any] | None = None,
    bench_paths: list[Path | str] | None = None,
    mean_accept_drafts: float = 2.0,
    max_steps: int = 200_000,
) -> tuple[ReplaySummary, ReplayDiagnostics]:
    """Replay `trace` through Ergo's real scheduler and return both `ReplaySummary` and `ReplayDiagnostics`."""
    prof = S.PROFILES[profile_name]
    if profile_overrides:
        kw = {}
        for k, v in profile_overrides.items():
            cur = getattr(prof, k)
            kw[k] = (str(v).lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
        prof = replace(prof, **kw)
    if prof.dspark_batch > 0 and prof.dspark_n > 0 and prof.dspark_batch_global_pages > 0:
        prof = replace(prof, global_pages=prof.dspark_batch_global_pages)

    lay = LY.get(prof.layout)
    dspark_on = prof.dspark_n > 0
    cost_cfg = ErgoCostConfig.from_profile(profile_name, dspark_on=dspark_on)
    if cost_overrides:
        cost_cfg = cost_cfg.with_overrides(cost_overrides)
    cost_model = ErgoCostModel(cost_cfg)
    for bp in bench_paths or ():
        cost_model = cost_model.with_bench_rows(bp)

    cp = lay.attn_dp if lay.global_cp_over_dp else lay.attn_cp
    split_from = (lay.kv_split_from // 128) if (lay.kv_split and lay.kv_split_from) else None
    split_rep = lay.kv_split_rep_pages if (lay.kv_split and lay.kv_split_rep_pages) else None
    runner = ErgoSimRunner(
        groups=lay.attn_dp,
        global_pages=prof.global_pages,
        local_pages=prof.local_pages,
        max_seqs=prof.max_seqs,
        cost_model=cost_model,
        chips=cost_cfg.chips,
        cp=cp,
        split_from=split_from,
        split_rep=split_rep,
        dspark_n=prof.dspark_n,
        mean_accept_drafts=mean_accept_drafts,
    )
    cap = runner.kv_capacity()
    sched = make_scheduler(
        prof,
        cap["groups"],
        cap["global_pages"],
        cap["local_pages"],
        max_seqs=cap["max_seqs"],
        cp=cap.get("cp", 1),
        split_from=cap.get("split_from"),
        split_rep=cap.get("split_rep"),
        clock=lambda: runner.timing.clock.now_s,
    )

    ready_queue: list[TraceEvent] = sorted((e for e in trace if e.after_rid is None), key=lambda e: (e.arrive_s, e.rid))
    waiting_dep: dict[int, list[TraceEvent]] = {}
    for e in trace:
        if e.after_rid is not None:
            waiting_dep.setdefault(e.after_rid, []).append(e)
    steps = 0
    decode_seq_steps = 0
    verify_seq_steps = 0
    plain_fallback_seq_steps = 0
    untracked_decode_seq_steps = 0
    max_step_kv_ops = 0
    total_kv_ops = 0

    while (ready_queue or waiting_dep or not sched.idle()) and steps < max_steps:
        now = runner.timing.clock.now_s
        while ready_queue and ready_queue[0].arrive_s <= now:
            ev = ready_queue.pop(0)
            sched.add(ev.rid, ev.prompt_ids, ev.max_tokens, ignore_eos=True)
            runner.timing.note_arrival(ev.rid, len(ev.prompt_ids))

        batch = sched.schedule()
        if batch is None:
            if ready_queue:
                runner.timing.clock.advance_to(ready_queue[0].arrive_s)
                continue
            break

        decode_rids = {s.rid for s in batch.seqs if s.n == 1}
        if decode_rids:
            spec = getattr(batch, "spec", None) or {}
            tracked = getattr(sched, "tracked", None)
            if tracked is None:
                t_one = getattr(sched, "track", None)
                tracked_set = {t_one} if t_one is not None else set()
            else:
                tracked_set = tracked
            for rid in decode_rids:
                decode_seq_steps += 1
                info = spec.get(rid)
                if info is not None and info.get("drafts") is not None:
                    verify_seq_steps += 1
                else:
                    plain_fallback_seq_steps += 1
                    if dspark_on and rid not in tracked_set:
                        untracked_decode_seq_steps += 1
        step_kv_ops = sum(1 for gops in batch.ops for op in gops if op[0] in ("fill", "spill"))
        total_kv_ops += step_kv_ops
        if step_kv_ops > max_step_kv_ops:
            max_step_kv_ops = step_kv_ops

        cached_by_rid = {s.rid: sched.reqs[s.rid].cached for s in batch.seqs if s.sample and s.rid in sched.reqs}
        toks = runner.step(batch)
        if runner.last_cost is not None and hasattr(sched, "note_step"):
            sched.note_step(batch.kind, runner.last_cost.total_ms / 1e3)
        done = sched.complete(batch, toks)
        counts: dict[int, int] = {}
        finished: set[int] = set()
        for rid, _tok, fin in done:
            counts[rid] = counts.get(rid, 0) + 1
            if fin is not None:
                finished.add(rid)
        for rid, cnt in counts.items():
            runner.timing.note_tokens(
                rid,
                count=cnt,
                cached_tokens=cached_by_rid.get(rid, 0),
                finished=rid in finished,
            )
        for rid in finished:
            for dep in waiting_dep.pop(rid, ()):
                ready_queue.append(
                    TraceEvent(
                        rid=dep.rid,
                        arrive_s=runner.timing.clock.now_s + dep.think_s,
                        prompt_ids=dep.prompt_ids,
                        max_tokens=dep.max_tokens,
                    )
                )
            ready_queue.sort(key=lambda e: (e.arrive_s, e.rid))
        steps += 1

    summary = runner.timing.summary()
    diag = ReplayDiagnostics(
        decode_seq_steps=decode_seq_steps,
        verify_seq_steps=verify_seq_steps,
        plain_fallback_seq_steps=plain_fallback_seq_steps,
        untracked_decode_seq_steps=untracked_decode_seq_steps,
        max_step_kv_ops=max_step_kv_ops,
        total_kv_ops=total_kv_ops,
        interactivity_p50_tok_s=(1000.0 / summary.itl_ms_p50) if summary.itl_ms_p50 > 0 else 0.0,
        interactivity_p90_tok_s=(1000.0 / summary.itl_ms_p90) if summary.itl_ms_p90 > 0 else 0.0,
    )
    return summary, diag


def run_replay(
    profile_name: str,
    trace: list[TraceEvent],
    *,
    profile_overrides: dict[str, Any] | None = None,
    cost_overrides: dict[str, Any] | None = None,
    bench_paths: list[Path | str] | None = None,
    mean_accept_drafts: float = 2.0,
    max_steps: int = 200_000,
) -> ReplaySummary:
    """Replay `trace` through Ergo's real scheduler on `ErgoSimRunner`'s virtual clock."""
    summary, _ = run_replay_with_diagnostics(
        profile_name,
        trace,
        profile_overrides=profile_overrides,
        cost_overrides=cost_overrides,
        bench_paths=bench_paths,
        mean_accept_drafts=mean_accept_drafts,
        max_steps=max_steps,
    )
    return summary


def _print_single(label: str, s: ReplaySummary, diag: ReplayDiagnostics | None = None) -> None:
    d = s.to_dict()
    print(f"=== {label} ({d['model_name']}) ===")
    print(
        f"  tok/s/chip={d['tok_per_s_per_chip']:.1f}  out_tok/s/chip={d['output_tok_per_s_per_chip']:.2f}  "
        f"wall={d['wall_s']:.2f}s  completed={d['completed_requests']}"
    )
    print(
        f"  prefill={d['prefill_tok_per_s_busy']:.0f} tok/s ({d['prefill_device_s']:.2f}s, "
        f"SP={d['sp_prefill_steps']} lone={d['lone_prefill_steps']})  "
        f"decode={d['mean_decode_step_ms']:.1f} ms/step ({d['decode_device_s']:.2f}s)  "
        f"cache_read={d['cache_read_pct']:.1f}%"
    )
    print(
        f"  TTFT p50/p90={d['ttft_ms_p50']:.0f}/{d['ttft_ms_p90']:.0f} ms  "
        f"ITL p50/p90={d['itl_ms_p50']:.1f}/{d['itl_ms_p90']:.1f} ms  "
        f"host_kv fills/spills={d['host_kv_fills']}/{d['host_kv_spills']}"
    )
    if diag is not None:
        print(
            f"  interactivity p50/p90={diag.interactivity_p50_tok_s:.2f}/{diag.interactivity_p90_tok_s:.2f} tok/s/user  "
            f"plain_decode={diag.plain_decode_pct:.1f}%  untracked={diag.untracked_decode_pct:.1f}%  "
            f"max_step_kv_ops={diag.max_step_kv_ops}"
        )
    bd = d.get("breakdown_s") or {}
    tot = sum(bd.values())
    if tot > 0:
        parts = [f"{k}={100.0 * v / tot:.1f}%({v:.1f}s)" for k, v in sorted(bd.items(), key=lambda kv: -kv[1]) if v > 0]
        print("  breakdown: " + ", ".join(parts[:8]))


def _print_diff(base: ReplaySummary, cand: ReplaySummary) -> None:
    def pct(a: float, b: float) -> str:
        if a == 0:
            return "n/a"
        return f"{100.0 * (b - a) / a:+.1f}%"

    print("\n=== A/B Comparison (Candidate vs Baseline) ===")
    rows = [
        ("tok/s/chip", base.tok_per_s_per_chip, cand.tok_per_s_per_chip),
        ("wall_s", base.wall_s, cand.wall_s),
        ("prefill tok/s busy", base.prefill_tok_per_s_busy, cand.prefill_tok_per_s_busy),
        ("mean decode step ms", base.mean_decode_step_ms, cand.mean_decode_step_ms),
        ("TTFT p50 ms", base.ttft_ms_p50, cand.ttft_ms_p50),
        ("ITL p50 ms", base.itl_ms_p50, cand.itl_ms_p50),
    ]
    print(f"{'metric':22s} {'baseline':>12s} {'candidate':>12s} {'delta':>10s}")
    for name, a, b in rows:
        print(f"{name:22s} {a:12.2f} {b:12.2f} {pct(a, b):>10s}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ergo CPU scheduler-in-the-loop replay & A/B projection")
    ap.add_argument("--profile", default="C32", choices=sorted(S.PROFILES))
    ap.add_argument("--trace", default="agentx-mini", help="Built-in trace name or JSON/CSV file path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile-override", action="append", default=[], help="k=v profile override(s)")
    ap.add_argument("--cost-override", action="append", default=[], help="k=v ErgoCostConfig override(s)")
    ap.add_argument("--bench", action="append", default=[], help="Baseline 1-chip L1 JSONL file(s)")
    ap.add_argument("--compare-cost", action="append", default=[], help="Candidate cost override(s) for A/B")
    ap.add_argument("--compare-profile", action="append", default=[], help="Candidate profile override(s) for A/B")
    ap.add_argument("--compare-bench", action="append", default=[], help="Candidate 1-chip L1 JSONL file(s) for A/B")
    ap.add_argument("--mean-accept", type=float, default=2.0, help="Mean accepted drafts per verify block")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)

    tp = Path(ns.trace)
    trace = load_trace(tp, seed=ns.seed) if tp.exists() else build_synthetic_trace(ns.trace, seed=ns.seed)
    base_prof_ov = _parse_kv(ns.profile_override)
    base_cost_ov = _parse_kv(ns.cost_override)

    base, base_diag = run_replay_with_diagnostics(
        ns.profile,
        trace,
        profile_overrides=base_prof_ov,
        cost_overrides=base_cost_ov,
        bench_paths=ns.bench,
        mean_accept_drafts=ns.mean_accept,
    )
    _print_single("Baseline", base, base_diag)
    out_obj: dict[str, Any] = {"baseline": base.to_dict(), "baseline_diagnostics": base_diag.to_dict()}

    if ns.compare_cost or ns.compare_profile or ns.compare_bench:
        cand_prof_ov = {**base_prof_ov, **_parse_kv(ns.compare_profile)}
        cand_cost_ov = {**base_cost_ov, **_parse_kv(ns.compare_cost)}
        cand, cand_diag = run_replay_with_diagnostics(
            ns.profile,
            trace,
            profile_overrides=cand_prof_ov,
            cost_overrides=cand_cost_ov,
            bench_paths=list(ns.bench) + list(ns.compare_bench),
            mean_accept_drafts=ns.mean_accept,
        )
        _print_single("Candidate", cand, cand_diag)
        _print_diff(base, cand)
        out_obj["candidate"] = cand.to_dict()
        out_obj["candidate_diagnostics"] = cand_diag.to_dict()

    if ns.json_out is not None:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        ns.json_out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
