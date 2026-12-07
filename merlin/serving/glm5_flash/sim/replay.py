"""CPU scheduler-in-the-loop replay & A/B projection CLI for GLM-5.3-Flash.

Drives GLM-5.3-Flash's *real* production `ReplicaScheduler`, `PrefixCache`, host-DRAM tier,
prefill coalescing, decode priority, and MTP `SynAccept` error diffusion on a virtual clock
using `Glm5SimRunner` + `Glm5CostModel`.

Examples:
    # Official R18 C64 8k1k wave replay (pure CPU, ~0.5 s):
    python -m merlin.serving.glm5_flash.sim.replay --profile C64 --mtp-k 0 --trace 8k1k-c64

    # R19 what-if: how much does 0.8x decode MoE unlock at C64 and C128?
    python -m merlin.serving.glm5_flash.sim.replay --profile C64 --mtp-k 0 --trace 8k1k-mini \\
        --compare-cost decode_moe_scale=0.8

    # AgentX 1M long-context replay with real PrefixCache + host-DRAM tier + coalescing:
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-mini

    # Project a 1-chip L1 kernel bench JSONL onto full 16-chip serving:
    python -m merlin.serving.glm5_flash.sim.replay --profile C64 --mtp-k 0 --trace 8k1k-mini \\
        --compare-bench /tmp/my_moe.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from merlin.serving.glm5_flash.service import settings as S
from merlin.sim.runner import ReplaySummary

from .cost_model import Glm5CostConfig, Glm5CostModel
from .sim_runner import Glm5SimRunner


@dataclass(frozen=True)
class TraceEvent:
    """Single request arrival in a deterministic replay workload.

    When `after_rid` is set, this request arrives `think_s` seconds after `after_rid`
    completes (closed-loop concurrency / multi-turn agentic session).
    """

    rid: int
    arrive_s: float
    prompt_ids: list[int]
    max_tokens: int
    after_rid: int | None = None
    think_s: float = 0.0
    safe: int | None = None
    session_id: int | None = None


def _prompt_tokens(rng: random.Random, length: int) -> list[int]:
    return [rng.randrange(100, 150_000) for _ in range(length)]


def build_synthetic_trace(name: str, seed: int = 42) -> list[TraceEvent]:
    """Generate deterministic InferenceX 8k1k or AgentX multi-turn traces (pure Python)."""
    rng = random.Random(seed)
    events: list[TraceEvent] = []

    if name in ("8k1k-mini", "8k1k-c64", "8k1k-c128"):
        # InferenceX 8k1k closed-loop benchmark: ISL ~ U[0.8*8192, 8192], OSL ~ U[0.8*1024, 1024].
        if name == "8k1k-mini":
            conc, waves = 16, 2
        elif name == "8k1k-c64":
            conc, waves = 64, 4
        else:
            conc, waves = 128, 3
        rid = 1
        for lane in range(conc):
            prev_rid: int | None = None
            for w in range(waves):
                isl = rng.randint(6554, 8192)
                osl = rng.randint(819, 1024)
                events.append(
                    TraceEvent(
                        rid=rid,
                        arrive_s=0.0,
                        prompt_ids=_prompt_tokens(rng, isl),
                        max_tokens=osl,
                        after_rid=prev_rid,
                        think_s=0.0,
                        session_id=lane,
                    )
                )
                prev_rid = rid
                rid += 1
        return events

    if name == "c1-long":
        # Single-lane AgentX C1 long-context multi-turn session with prefix reuse.
        base = _prompt_tokens(rng, 24_576)
        prev_rid = None
        for turn in range(4):
            prompt = list(base)
            # Leave 64-token uncached suffix past safe point (matches chat template generation prompt).
            safe = len(prompt) - 64
            events.append(
                TraceEvent(
                    rid=turn + 1,
                    arrive_s=0.0,
                    prompt_ids=prompt,
                    max_tokens=128,
                    after_rid=prev_rid,
                    think_s=0.0 if turn == 0 else 0.5,
                    safe=safe,
                    session_id=0,
                )
            )
            prev_rid = turn + 1
            base = base + _prompt_tokens(rng, 4096)
        return events

    if name == "1chip-mini":
        # Compact 2-group multi-turn trace tailored for `TRN2_1CHIP` (cmax=16384).
        n_lanes, turns, init_len, delta_len, out_len = 4, 3, 2560, 1024, 48
    elif name == "agentx-mini":
        n_lanes, turns, init_len, delta_len, out_len = 16, 3, 6144, 2048, 64
    elif name == "agentx-long":
        # Full 32-lane multi-turn AgentX workload exercising prefix cache, host tier & coalescing.
        n_lanes, turns, init_len, delta_len, out_len = 32, 4, 24_576, 8192, 128
    else:
        raise ValueError(
            f"Unknown trace {name!r}; choices: 8k1k-mini, 8k1k-c64, 8k1k-c128, "
            "agentx-mini, agentx-long, c1-long, 1chip-mini"
        )

    rid = 1
    for lane in range(n_lanes):
        # Distinct per-session prefix marker so cross-session reuse stays isolated (matches AgentX).
        history = [100 + lane] + _prompt_tokens(rng, init_len - 1)
        prev_rid = None
        for turn in range(turns):
            safe = len(history) - 64
            events.append(
                TraceEvent(
                    rid=rid,
                    arrive_s=lane * 0.25 if turn == 0 else 0.0,
                    prompt_ids=list(history),
                    max_tokens=out_len,
                    after_rid=prev_rid,
                    think_s=0.0 if turn == 0 else 1.0,
                    safe=safe,
                    session_id=lane,
                )
            )
            prev_rid = rid
            rid += 1
            history = history + _prompt_tokens(rng, delta_len)
    return events


def load_trace(path: Path, *, max_requests: int = 0) -> list[TraceEvent]:
    """Load a replay trace from JSON or ServingStudioSim CSV (`text-generation-independent` / session v2)."""
    if path.suffix.lower() == ".csv":
        return _load_csv_trace(path, max_requests=max_requests)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if max_requests > 0:
        raw = raw[:max_requests]
    events: list[TraceEvent] = []
    for idx, item in enumerate(raw, 1):
        events.append(
            TraceEvent(
                rid=int(item.get("rid", idx)),
                arrive_s=float(item.get("arrive_s", 0.0)),
                prompt_ids=[int(x) for x in item["prompt_ids"]],
                max_tokens=int(item["max_tokens"]),
                after_rid=int(item["after_rid"]) if item.get("after_rid") is not None else None,
                think_s=float(item.get("think_s", 0.0)),
                safe=int(item["safe"]) if item.get("safe") is not None else None,
                session_id=int(item["session_id"]) if item.get("session_id") is not None else None,
            )
        )
    events.sort(key=lambda e: (e.arrive_s, e.rid))
    return events


def _load_csv_trace(path: Path, *, max_requests: int = 0) -> list[TraceEvent]:
    """Load a ServingStudioSim CSV trace into deterministic synthetic token streams."""
    rng = random.Random(101)
    events: list[TraceEvent] = []
    session_hist: dict[str, list[int]] = {}
    session_prev: dict[str, int] = {}
    session_ids: dict[str, int] = {}

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, 1):
            if max_requests > 0 and len(events) >= max_requests:
                break
            inp = int(float(row.get("input_tokens") or row.get("prompt_tokens") or 1024))
            out = max(1, int(float(row.get("output_tokens") or row.get("max_tokens") or 64)))
            ts_ms = float(row.get("timestamp") or row.get("arrival_ms") or 0.0)
            sid = row.get("session_id") or row.get("conversation_id")
            if sid:
                sid_int = session_ids.setdefault(sid, len(session_ids))
                hist = session_hist.get(sid)
                if hist is None:
                    hist = [500 + sid_int] + _prompt_tokens(rng, max(1, inp - 1))
                elif inp > len(hist):
                    hist = hist + _prompt_tokens(rng, inp - len(hist))
                else:
                    hist = hist[:inp]
                session_hist[sid] = hist
                prev = session_prev.get(sid)
                session_prev[sid] = idx
                think_s = float(row.get("think_time_ms") or 0.0) / 1e3
                events.append(
                    TraceEvent(
                        rid=idx,
                        arrive_s=ts_ms / 1e3 if prev is None else 0.0,
                        prompt_ids=list(hist),
                        max_tokens=out,
                        after_rid=prev,
                        think_s=think_s,
                        safe=max(0, len(hist) - 64),
                        session_id=sid_int,
                    )
                )
            else:
                events.append(
                    TraceEvent(
                        rid=idx,
                        arrive_s=ts_ms / 1e3,
                        prompt_ids=_prompt_tokens(rng, max(1, inp)),
                        max_tokens=out,
                        session_id=idx,
                    )
                )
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


def _apply_profile_overrides(prof: S.Profile, overrides: dict[str, Any]) -> S.Profile:
    kw: dict[str, Any] = {}
    for k, v in overrides.items():
        if not hasattr(prof, k):
            raise KeyError(f"Unknown Profile field {k!r}")
        cur = getattr(prof, k)
        if isinstance(cur, bool):
            kw[k] = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        elif isinstance(cur, tuple):
            parts = [int(x) for x in str(v).replace(":", ",").split(",") if x.strip()]
            kw[k] = tuple(parts)
        elif cur is None:
            kw[k] = None if str(v).lower() == "none" else int(v)
        else:
            kw[k] = type(cur)(v)
    return replace(prof, **kw)


def run_replay(
    profile_name: str,
    trace: list[TraceEvent],
    *,
    profile_overrides: dict[str, Any] | None = None,
    cost_preset: str | None = None,
    cost_overrides: dict[str, Any] | None = None,
    bench_paths: list[Path | str] | None = None,
    mtp_k: int | None = None,
    mtp_al: float | None = None,
    max_steps: int = 200_000,
) -> tuple[ReplaySummary, dict[str, Any]]:
    """Replay `trace` through GLM-5.3-Flash's real `ReplicaScheduler` on a virtual clock."""
    prof = S.PROFILES[profile_name]
    if profile_overrides:
        prof = _apply_profile_overrides(prof, profile_overrides)

    eff_mtp_k = prof.mtp_k if mtp_k is None else int(mtp_k)
    presets = {
        "r13": Glm5CostConfig.r13_8k1k,
        "r14": Glm5CostConfig.r14_8k1k,
        "r17": Glm5CostConfig.r17_8k1k,
        "r18": Glm5CostConfig.r18_8k1k,
        "r18_mtp": Glm5CostConfig.r18_8k1k_mtp,
        "agentx": Glm5CostConfig.agentx_uc_c32,
        "agentx_c1": Glm5CostConfig.agentx_c1,
        "1chip": Glm5CostConfig.trn2_1chip,
    }
    if cost_preset:
        if cost_preset not in presets:
            raise KeyError(f"Unknown cost preset {cost_preset!r}; choices: {sorted(presets)}")
        cost_cfg = presets[cost_preset]()
    else:
        cost_cfg = Glm5CostConfig.from_profile(profile_name, mtp_k=eff_mtp_k)
    if cost_overrides:
        cost_cfg = cost_cfg.with_overrides(cost_overrides)

    cost_model = Glm5CostModel(cost_cfg)
    for bp in bench_paths or ():
        cost_model = cost_model.with_bench_rows(bp)

    runner = Glm5SimRunner(prof, cost_model=cost_model, mtp_k=eff_mtp_k, mtp_al=mtp_al)

    ready_queue: list[TraceEvent] = sorted(
        (e for e in trace if e.after_rid is None),
        key=lambda e: (e.arrive_s, e.rid),
    )
    waiting_dep: dict[int, list[TraceEvent]] = {}
    for e in trace:
        if e.after_rid is not None:
            waiting_dep.setdefault(e.after_rid, []).append(e)

    steps = 0
    while (ready_queue or waiting_dep or not runner.idle()) and steps < max_steps:
        # Determine earliest active replica clock.
        active_reps = [r for r in runner.replicas if not r.sched.idle()]
        next_step_t = min((r.clock.now_s for r in active_reps), default=float("inf"))

        # Check earliest pending wave release time on idle replicas with held requests.
        wave_reps = [(runner.next_wave_release_s(r), r) for r in runner.replicas]
        wave_reps = [(t, r) for t, r in wave_reps if t is not None]
        next_wave_t = min((t for t, _ in wave_reps), default=float("inf"))

        next_arr_t = ready_queue[0].arrive_s if ready_queue else float("inf")
        t_event = min(next_step_t, next_wave_t, next_arr_t)
        if t_event == float("inf"):
            break

        # 1. Deliver all ready arrivals at or before t_event.
        if ready_queue and ready_queue[0].arrive_s <= t_event + 1e-12:
            while ready_queue and ready_queue[0].arrive_s <= t_event + 1e-12:
                ev = ready_queue.pop(0)
                runner.submit(
                    ev.rid,
                    ev.prompt_ids,
                    ev.max_tokens,
                    arrive_s=ev.arrive_s,
                    safe=ev.safe,
                    session_id=ev.session_id,
                )
            continue

        # 2. Release any idle replica's wave whose quiet/cap window has elapsed.
        if wave_reps and next_wave_t <= next_step_t + 1e-12:
            for t, r in wave_reps:
                if t <= next_wave_t + 1e-12:
                    runner._maybe_release_wave(r, now_s=t, force=True)
            continue

        # 3. Advance the earliest active replica by one engine step.
        rep = min(active_reps, key=lambda r: (r.clock.now_s, r.replica_id))
        finished = runner.step_replica(rep)
        for rid in finished:
            for dep in waiting_dep.pop(rid, ()):
                ready_queue.append(
                    TraceEvent(
                        rid=dep.rid,
                        arrive_s=rep.clock.now_s + dep.think_s,
                        prompt_ids=dep.prompt_ids,
                        max_tokens=dep.max_tokens,
                        safe=dep.safe,
                        session_id=dep.session_id,
                    )
                )
            if finished:
                ready_queue.sort(key=lambda e: (e.arrive_s, e.rid))
        steps += 1

    return runner.summary(), runner.scheduler_stats()


def _print_single(label: str, s: ReplaySummary, stats: dict[str, Any]) -> None:
    d = s.to_dict()
    print(f"=== {label} ({d['model_name']}, replicas={stats['replicas']}, mtp_k={stats['mtp_k']}) ===")
    print(
        f"  tok/s/chip={d['tok_per_s_per_chip']:.2f}  interactivity={stats['interactivity_tok_s_user']:.2f} tok/s/user  "
        f"wall={d['wall_s']:.2f}s  completed={d['completed_requests']}"
    )
    print(
        f"  prefill={d['prefill_tok_per_s_busy']:.0f} tok/s/rep ({d['prefill_steps']} steps)  "
        f"decode={d['mean_decode_step_ms']:.2f} ms/step ({d['decode_steps'] + d['verify_steps']} steps)  "
        f"cache_read={d['cache_read_pct']:.1f}%"
    )
    print(
        f"  TTFT p50/p90={d['ttft_ms_p50']:.0f}/{d['ttft_ms_p90']:.0f} ms  "
        f"TPOT p50={stats['tpot_ms_p50']:.2f} ms  ITL p50/p90={d['itl_ms_p50']:.1f}/{d['itl_ms_p90']:.1f} ms"
    )
    if stats["host_tier_hits"] or stats["host_tier_spills"] or stats["held_iters"]:
        print(
            f"  prefix_hits={stats['cache_hits']}  host_hits={stats['host_tier_hits']}  "
            f"host_spills={stats['host_tier_spills']}  coalesce_held_iters={stats['held_iters']}  "
            f"unwarmed={stats['unwarmed_shapes']}"
        )
    tot_bd = sum(s.breakdown_s.values())
    if tot_bd > 0:
        ranked = sorted(s.breakdown_s.items(), key=lambda kv: -kv[1])
        top = ", ".join(f"{k}={100.0 * v / tot_bd:.1f}%" for k, v in ranked[:5] if v > 0)
        print(f"  top_components: {top}")


def _print_diff(base: ReplaySummary, bstats: dict[str, Any], cand: ReplaySummary, cstats: dict[str, Any]) -> None:
    def pct(a: float, b: float) -> str:
        if a == 0:
            return "n/a"
        return f"{100.0 * (b - a) / a:+.1f}%"

    print("\n=== A/B Comparison (Candidate vs Baseline) ===")
    rows = [
        ("tok/s/chip", base.tok_per_s_per_chip, cand.tok_per_s_per_chip),
        ("interactivity tok/s/u", bstats["interactivity_tok_s_user"], cstats["interactivity_tok_s_user"]),
        ("wall_s", base.wall_s, cand.wall_s),
        ("mean decode step ms", base.mean_decode_step_ms, cand.mean_decode_step_ms),
        ("TPOT p50 ms", bstats["tpot_ms_p50"], cstats["tpot_ms_p50"]),
        ("TTFT p50 ms", base.ttft_ms_p50, cand.ttft_ms_p50),
    ]
    print(f"{'metric':24s} {'baseline':>12s} {'candidate':>12s} {'delta':>10s}")
    for name, a, b in rows:
        print(f"{name:24s} {a:12.2f} {b:12.2f} {pct(a, b):>10s}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.3-Flash CPU scheduler-in-the-loop replay & A/B projection")
    ap.add_argument("--profile", default="C64", choices=sorted(S.PROFILES))
    ap.add_argument("--trace", default="8k1k-mini", help="Built-in trace name or JSON/CSV file path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-requests", type=int, default=0, help="Optional cap on loaded file trace requests")
    ap.add_argument("--mtp-k", type=int, default=None, choices=[0, 1, 3], help="Override profile MTP draft length")
    ap.add_argument("--mtp-al", type=float, default=None, help="Override synthetic MTP acceptance length")
    ap.add_argument("--cost-preset", default=None, help="Optional cost preset (r13, r14, r17, r18, r18_mtp, agentx, agentx_c1, 1chip)")
    ap.add_argument("--profile-override", action="append", default=[], help="k=v Profile override(s)")
    ap.add_argument("--cost-override", action="append", default=[], help="k=v Glm5CostConfig override(s)")
    ap.add_argument("--bench", action="append", default=[], help="Baseline 1-chip L1 bench JSONL file(s)")
    ap.add_argument("--compare-cost", action="append", default=[], help="Candidate cost override(s) for A/B")
    ap.add_argument("--compare-profile", action="append", default=[], help="Candidate profile override(s) for A/B")
    ap.add_argument("--compare-bench", action="append", default=[], help="Candidate 1-chip L1 bench JSONL file(s)")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)

    tp = Path(ns.trace)
    trace = load_trace(tp, max_requests=ns.max_requests) if tp.exists() else build_synthetic_trace(ns.trace, seed=ns.seed)
    base_prof_ov = _parse_kv(ns.profile_override)
    base_cost_ov = _parse_kv(ns.cost_override)

    base, bstats = run_replay(
        ns.profile,
        trace,
        profile_overrides=base_prof_ov,
        cost_preset=ns.cost_preset,
        cost_overrides=base_cost_ov,
        bench_paths=ns.bench,
        mtp_k=ns.mtp_k,
        mtp_al=ns.mtp_al,
    )
    _print_single("Baseline", base, bstats)
    out_obj: dict[str, Any] = {"baseline": {**base.to_dict(), "scheduler": bstats}}

    if ns.compare_cost or ns.compare_profile or ns.compare_bench:
        cand_prof_ov = {**base_prof_ov, **_parse_kv(ns.compare_profile)}
        cand_cost_ov = {**base_cost_ov, **_parse_kv(ns.compare_cost)}
        cand, cstats = run_replay(
            ns.profile,
            trace,
            profile_overrides=cand_prof_ov,
            cost_preset=ns.cost_preset,
            cost_overrides=cand_cost_ov,
            bench_paths=list(ns.bench) + list(ns.compare_bench),
            mtp_k=ns.mtp_k,
            mtp_al=ns.mtp_al,
        )
        _print_single("Candidate", cand, cstats)
        _print_diff(base, bstats, cand, cstats)
        out_obj["candidate"] = {**cand.to_dict(), "scheduler": cstats}

    if ns.json_out is not None:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        ns.json_out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
