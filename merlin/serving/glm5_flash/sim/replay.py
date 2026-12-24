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

    # The glm-agentx-uc-c32 headline: the seeded uncapped AgentX trace (corpus statistics, `agentx_uc.py`) in the
    # harness's warm-up + 900 s window, priced from check j7 (`cost_model.py`); A/B a what-if row of the step table:
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-uc --window 900 --seed 42 \\
        --compare-cost "prefill_step_ms_override=512x393216:650;512x524288:700;512x1048576:1250"

    # Calibration 002 (the glm-agentx-uc-c32 / -c1 headlines): the agentx-harness run replayed from the pinned corpus
    # (`agentx_harness.py`: primers at t*, the 10-request-per-lane warm-up, the handoff, recycling, fan-out); a run's own
    # tables as overrides; or a measured run's request stream, closed loop:
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --profile-override coalesce=3:8 \
        --trace agentx-corpus --corpus traces.jsonl --window 900
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C1 --trace agentx-corpus --grace 600
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --profile-override coalesce=3:8 \
        --trace agentx-export --export profile_export.jsonl --corpus traces.jsonl

    # Calibration 004 (glm-agentx-uc-c32 plan 13): calibration 003c's costs with per-conversation prefix salts reproduce
    # j16 (colocated); the 8P:8D P/D deployment (`pd_runner.py`) at a ladder rung, priced from measured tables
    # (`measured_tables.py`), with plan 8's keep-on-hit; --progress-at: the cumulative tok/s/chip at j16's rt times too:
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --cost-preset agentx_c003c --salt conv --window 3600 --entries 112 --progress-at 293.16,593.23,893.33,3595.15
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --cost-preset agentx_c003c_deep2048 --salt conv --keep-host --deployment pd --pd-preset pd8_10_11 \
        --table verify32.json  # (--variant 1..3: calibration 003c's chaos variants)

    # Calibration 005 (plan 13's follow-up): the same rungs priced from the measured P/D tables (plan 11 j53's decode
    # pool, plan 10 j40's deep prefill steps and 156-page arena, plan 12 j50 / j54's hand-off); the first P/D E2E is
    # pd8_10_11_12_c24 (the decode pool capped at 16 | 24 rows); --calibration 004 (the default) keeps every earlier line:
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --calibration 005 --salt conv --keep-host --entries 48 --window 900 --deployment pd --pd-preset pd8_10_11_12_c24

    # Calibration 006 (plan 13, against the first measured E2Es j74 / j75): P/D with the runtime's hand-off as integration
    # B ran it (pd_runner RUNTIME_HANDOFF: export paced by the prefill steps, held prefill slots, first-fit hand-off
    # arenas, paced import, join drains, every first token from the decode pool), the decode pool's in-run excess fitted
    # to j75, the prefill pool's 8 GiB host tier, aiperf's phase duration and the primers' arrival by prompt length;
    # integration C's decode pool with --cost-preset agentx_c006_pd_c; colocated = the result head 629d74a9's own path
    # (check j7's prefill rows, j74's in-run verify, coalescing 3:8):
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --calibration 006 --salt conv --keep-host --entries 48 --window 900 --deployment pd --pd-preset pd8_10_11_12_c24
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --calibration 006 --salt conv --entries 48 --window 900  # (--primer-order <a run's profile_export.jsonl>)

    # Calibration 007 (plan 13, against integration D1's j95, B's j75 and main's j96): 006 + the export event one
    # prefill step after pd_ready, the decode pool's stripe first-fit arena (pd_runner C007_RUNTIME) and the frontend's
    # pre-submit time (--frontend 11,2.5); integration D1 = --pd-preset pd_d1 --cost-preset agentx_c006_pd_cp (plan 31's
    # threaded export, plan 34); colocated = main 51d52440's path (agentx_c007_main, coalescing 4:32):
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --calibration 007 --salt conv --keep-host --entries 48 --window 900 --deployment pd --pd-preset pd_d1 \
        --cost-preset agentx_c006_pd_cp
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C32 --trace agentx-corpus --corpus traces.jsonl \
        --calibration 007 --salt conv --entries 48 --window 900

    # The full-hour runs' predictions (bench/agentx_run.py): the window's running tok/s/chip every 300 s, the lanes
    # from the profile's bench_concurrency (C1: --grace 600):
    python -m merlin.serving.glm5_flash.sim.replay --profile AGENTX_UC_C16 --trace agentx-uc --window 3600 --seed 42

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

from . import agentx_harness, agentx_uc
from .cost_model import C003C_VARIANTS, HEAD_629D74A9_COALESCE, Glm5CostConfig, Glm5CostModel
from .measured_tables import MeasuredTable, apply_tables, load_table
from .pd_runner import C007_FRONTEND, CALIBRATIONS, LADDER, PDConfig, pd_preset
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

    if name == "agentx-sticky":
        # Issue 19: session turnover over-subscribes DP groups -> sticky waits + low-group prefill steps.
        return build_agentx_sticky_trace(seed)
    if name == "agentx-uc":
        raise ValueError("agentx-uc is generated on demand per lane: run it with run_agentx_uc (CLI --trace agentx-uc)")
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
            "agentx-mini, agentx-long, agentx-sticky, agentx-uc, c1-long, 1chip-mini"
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


def build_agentx_sticky_trace(
    seed: int = 42,
    *,
    n_lanes: int = 32,
    sessions: int = 3,
    turns: int = 24,
    init_len: tuple[int, int] = (16_384, 49_152),
    delta_len: tuple[int, int] = (4_608, 18_432),
    out_len: tuple[int, int] = (320, 1_280),
    think_s: tuple[float, float] = (0.5, 6.0),
) -> list[TraceEvent]:
    """Issue 19: a closed-loop AgentX-like agent workload whose DP prefill packing can be studied in the replay.

    Each of `n_lanes` lanes runs `sessions` agent sessions one after the other; a session is `turns` requests on one
    growing history (a task prompt of U[init_len] tokens, then each turn appends its tool output / file reads of
    U[delta_len] tokens and asks for U[out_len] tokens after U[think_s] s of tool time). Turns hit the session's cached
    prefix (sticky to its DP group), so a turn whose group is full waits although another group may have room: the
    pattern behind j17 / j37's 2.09 of 4 groups per prefill step and 4.9 s/req sticky wait (issue 19). Token ids are
    synthetic; the per-session marker keeps sessions' prefixes disjoint.

    The defaults (2,304 requests, ~4 min of CPU) are calibrated so `AGENTX_UC_C32` with MTP k=3 lands near j17 / j37:
    cache read 91.9% (j: 92.4%), 2.25 groups per prefill step (2.09), real/shape rows 50.5% (53.8%), sticky wait
    5.08 s/req (4.9) of which 4.56 s/req had another group free. With one session per lane (`sessions=1`) the packing
    gap stays (2.22 groups, 51.5%) but the sticky wait drops to 1.61 s/req (0.65 free): the free-group wait comes mostly
    from session turnover."""
    rng = random.Random(seed)
    events: list[TraceEvent] = []
    rid = 1
    for lane in range(n_lanes):
        prev_rid: int | None = None
        for sess in range(sessions):
            history = [100 + (lane * sessions + sess) % 50_000] + _prompt_tokens(rng, rng.randint(*init_len) - 1)
            for turn in range(turns):
                first = prev_rid is None
                events.append(
                    TraceEvent(
                        rid=rid,
                        arrive_s=lane * 0.25 if first else 0.0,
                        prompt_ids=list(history),
                        max_tokens=rng.randint(*out_len),
                        after_rid=prev_rid,
                        think_s=0.0 if first else rng.uniform(*think_s),
                        safe=len(history) - 64,
                        session_id=lane * sessions + sess,
                    )
                )
                prev_rid = rid
                rid += 1
                history = history + _prompt_tokens(rng, rng.randint(*delta_len))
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


# Issue 19 option A (glm-agentx-uc-c32 plan 14): each 32-core replica as TP16 x DP2 instead of TP8 x DP4 -- 8 request
# slots and 32 verify rows per group, every prefill row bucket doubled (4096 chunk, 2048 long, 1024 huge / small: the
# per-rank shapes of TP8's), the arena CP-16 striped (the same physical pages per rank: 2x the logical tokens per group),
# 16 half-size KDA snapshot slots per group (the same HBM per rank), coalesce G2 H8. The cost model prices it with the
# j41 TP16 / TP8 step ratios (Glm5CostConfig.wide_tp_*). `--option-a` / `--compare-option-a` apply both.
OPTION_A_PROFILE = {"tp": 16, "slots": 9, "rows_per_group": 8, "chunk": 4096, "spec_rows": "32", "arena_cp": 16,
                    "long_chunk": 2048, "huge_chunk": 1024, "small_prefill": "1024", "coalesce": "2,8",
                    "kda_snaps": 16}
OPTION_A_COST = {"tp": 16, "dp": 2, "arena_cp": 16}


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


COST_PRESETS = {
    "r13": Glm5CostConfig.r13_8k1k,
    "r14": Glm5CostConfig.r14_8k1k,
    "r17": Glm5CostConfig.r17_8k1k,
    "r18": Glm5CostConfig.r18_8k1k,
    "r18_mtp": Glm5CostConfig.r18_8k1k_mtp,
    "agentx": Glm5CostConfig.agentx_uc_c32,
    "agentx_merged": Glm5CostConfig.agentx_merged,
    "agentx_i15": Glm5CostConfig.agentx_i15,
    "agentx_c003c": Glm5CostConfig.agentx_c003c,
    # + plan 10's estimated deep 2048-row prefill steps (its prefill-only replica's chunk ladder; `PLAN10_DEEP2048_MS`)
    "agentx_c003c_deep2048": lambda: Glm5CostConfig.agentx_c003c(deep2048="central"),
    "agentx_c003c_deep2048_opt": lambda: Glm5CostConfig.agentx_c003c(deep2048="optimistic"),
    "agentx_c003c_deep2048_pes": lambda: Glm5CostConfig.agentx_c003c(deep2048="pessimistic"),
    # calibration 005 (`--calibration 005` / `005w` picks these): plan 10 j40's deep 2048-row steps and the verify rows of
    # cost_model.c005_verify_rows: the P/D decode pool from plan 11 j53 (slots form; _warm: its warm form), the colocated
    # replicas j16's 16-row fit + j53's 24 / 32-row increments
    "agentx_c005_pd": lambda: Glm5CostConfig.agentx_c005("pd", "slots"),
    "agentx_c005_pd_warm": lambda: Glm5CostConfig.agentx_c005("pd", "warm"),
    "agentx_c005": lambda: Glm5CostConfig.agentx_c005("colocated", "slots"),
    "agentx_c005_warm": lambda: Glm5CostConfig.agentx_c005("colocated", "warm"),
    # calibration 006 (`--calibration 006` picks these): the P/D pools with the decode pool's in-run excess fitted to j75,
    # and the result head 629d74a9's own serving path (j7 prefill rows, j74's in-run verify; coalescing (3, 8))
    "agentx_c006_pd": lambda: Glm5CostConfig.agentx_c006("pd"),
    "agentx_c006_pd_c": lambda: Glm5CostConfig.agentx_c006("pd_c"),  # integration C's decode pool (fuse 2 + pass)
    "agentx_c006_pd_cp": lambda: Glm5CostConfig.agentx_c006("pd_cp"),  # C-prime / D1 (fuse 2 only; plans 31 / 35)
    "agentx_c006_pd_cj88": lambda: Glm5CostConfig.agentx_c006("pd_cj88"),  # C-prime + the pass at j88's deltas (D2)
    "agentx_c006_head": lambda: Glm5CostConfig.agentx_c006("head"),
    # calibration 007 (`--calibration 007`): the P/D presets above (cost side unchanged; C-prime / D1 price with
    # agentx_c006_pd_cp) and, colocated, main 51d52440's own path (j96): calibration 005's colocated costs (j16's
    # tables, main b6818f5b's serving path) with the profile's coalescing (4, 32)
    "agentx_c007_main": lambda: Glm5CostConfig.agentx_c005("colocated", "slots"),
    "agentx_c1": Glm5CostConfig.agentx_c1,
    "1chip": Glm5CostConfig.trn2_1chip,
}


def _profile_and_cost_model(
    profile_name: str,
    *,
    profile_overrides: dict[str, Any] | None,
    cost_preset: str | None,
    cost_overrides: dict[str, Any] | None,
    bench_paths: list[Path | str] | None,
    mtp_k: int | None,
) -> tuple[S.Profile, Glm5CostModel, int]:
    prof = S.PROFILES[profile_name]
    if profile_overrides:
        prof = _apply_profile_overrides(prof, profile_overrides)
    eff_mtp_k = prof.mtp_k if mtp_k is None else int(mtp_k)
    if cost_preset:
        if cost_preset not in COST_PRESETS:
            raise KeyError(f"Unknown cost preset {cost_preset!r}; choices: {sorted(COST_PRESETS)}")
        cost_cfg = COST_PRESETS[cost_preset]()
    else:
        cost_cfg = Glm5CostConfig.from_profile(profile_name, mtp_k=eff_mtp_k)
    if cost_overrides:
        cost_cfg = cost_cfg.with_overrides(cost_overrides)
    cost_model = Glm5CostModel(cost_cfg)
    for bp in bench_paths or ():
        cost_model = cost_model.with_bench_rows(bp)
    return prof, cost_model, eff_mtp_k


def run_agentx_uc(
    profile_name: str,
    *,
    seed: int = 42,
    window_s: float = agentx_uc.WINDOW_S,
    grace_s: float = agentx_uc.GRACE_S,
    lanes: int | None = None,
    profile_overrides: dict[str, Any] | None = None,
    cost_preset: str | None = None,
    cost_overrides: dict[str, Any] | None = None,
    bench_paths: list[Path | str] | None = None,
    mtp_k: int | None = None,
    mtp_al: float | None = None,
    xmove: bool = False,
) -> dict[str, Any]:
    """The seeded agentx-uc trace in the harness's warm-up + window (`agentx_uc.py`), `lanes` lanes (default: the
    profile's bench_concurrency): the window's tok/s/chip and its 300 s checkpoints, realized lengths, TTFT, TPOT /
    interactivity and per-component busy time."""
    prof, cost_model, eff_mtp_k = _profile_and_cost_model(
        profile_name, profile_overrides=profile_overrides, cost_preset=cost_preset, cost_overrides=cost_overrides,
        bench_paths=bench_paths, mtp_k=mtp_k)
    return agentx_uc.run_agentx_uc_window(prof, cost_model, seed=seed, lanes=lanes, window_s=window_s,
                                          grace_s=grace_s, mtp_k=eff_mtp_k, mtp_al=mtp_al, xmove=xmove)


def run_agentx_corpus(
    profile_name: str,
    *,
    corpus: Path | str | None = None,
    export: Path | str | None = None,
    entries: int | None = None,
    seed: int = 42,
    window_s: float = agentx_uc.WINDOW_S,
    grace_s: float = agentx_uc.GRACE_S,
    lanes: int | None = None,
    profile_overrides: dict[str, Any] | None = None,
    cost_preset: str | None = None,
    cost_overrides: dict[str, Any] | None = None,
    bench_paths: list[Path | str] | None = None,
    mtp_k: int | None = None,
    mtp_al: float | None = None,
    xmove: bool = False,
    snap_align: int | None = None,
    salt: str = "tree",
    keep_host: bool = False,
    deployment: str = "colocated",
    pd: PDConfig | None = None,
    tables: list[Path | str | MeasuredTable] | tuple = (),
    progress_s: tuple = (),
    phase_duration: bool = False,
    primer_order: Any = None,
    frontend: tuple = (0.0, 0.0),
) -> dict[str, Any]:
    """Calibration 002: the agentx-harness run replayed from the pinned corpus (`agentx_harness.run_corpus_window`),
    or, with `export`, a measured run's request stream (its profile_export.jsonl) closed loop. snap_align: the prefix
    cache's snapshot alignment, when the served code set another than the service's default (glm5-trn2 j42: 64).
    Plan 13: salt / keep_host / deployment / pd / progress_s (`agentx_harness` "Options"); tables: measured table files
    (`measured_tables`) pricing the cost model and the P/D hand-off (their provenance in the result's "tables")."""
    prof, cost_model, eff_mtp_k = _profile_and_cost_model(
        profile_name, profile_overrides=profile_overrides, cost_preset=cost_preset, cost_overrides=cost_overrides,
        bench_paths=bench_paths, mtp_k=mtp_k)
    if deployment == "pd" and pd is None:
        pd = PDConfig.proto()
    provenance: list[dict[str, Any]] = []
    if tables:
        loaded = [t if isinstance(t, MeasuredTable) else load_table(t) for t in tables]
        cfg, pd, provenance = apply_tables(loaded, cost_model.cfg, pd if deployment == "pd" else None)
        cost_model = Glm5CostModel(cfg)
        for bp in bench_paths or ():
            cost_model = cost_model.with_bench_rows(bp)
    if export is not None:
        if deployment != "colocated" or salt != "tree" or keep_host:
            raise ValueError("the export replay runs the colocated deployment with tree salts only")
        res = agentx_harness.run_export_window(prof, cost_model, export, corpus=corpus, window_s=window_s,
                                               grace_s=grace_s, mtp_k=eff_mtp_k, mtp_al=mtp_al, snap_align=snap_align,
                                               phase_duration=phase_duration)
        res.update(seed=seed, lanes=prof.concurrency)
        return res
    res = agentx_harness.run_corpus_window(prof, cost_model, corpus=corpus, entries=entries, lanes=lanes, seed=seed,
                                           window_s=window_s, grace_s=grace_s, mtp_k=eff_mtp_k, mtp_al=mtp_al,
                                           xmove=xmove, snap_align=snap_align, salt=salt, keep_host=keep_host,
                                           deployment=deployment, pd=pd, progress_s=progress_s,
                                           phase_duration=phase_duration, primer_order=primer_order,
                                           frontend=frontend)
    if provenance:
        res["tables"] = provenance
    return res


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
    xmove: bool = False,
) -> tuple[ReplaySummary, dict[str, Any]]:
    """Replay `trace` through GLM-5.3-Flash's real `ReplicaScheduler` on a virtual clock. xmove: issue 19's cross-group
    prefix migration on sticky waits (sim-only, `PrefixCache(xmove=True)`)."""
    prof, cost_model, eff_mtp_k = _profile_and_cost_model(
        profile_name, profile_overrides=profile_overrides, cost_preset=cost_preset, cost_overrides=cost_overrides,
        bench_paths=bench_paths, mtp_k=mtp_k)
    runner = Glm5SimRunner(prof, cost_model=cost_model, mtp_k=eff_mtp_k, mtp_al=mtp_al, xmove=xmove)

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
    if stats.get("prefill_steps_by_groups") and len(stats["prefill_steps_by_groups"]) > 1:
        print(
            f"  dp_packing: prefill_steps_by_groups={stats['prefill_steps_by_groups']}  "
            f"groups_mean={stats['prefill_groups_mean']:.2f}  real/shape={stats['prefill_real_shape_pct']:.1f}%  "
            f"sticky_wait={stats['sticky_wait_s_per_req']:.2f} s/req "
            f"(other group free {stats['sticky_wait_free_group_s_per_req']:.2f})  waited_reqs={stats['sticky_wait_reqs']}"
            + (f"  xmoves={stats['xmoves']} ({stats['xmoved_pages']} pages)" if stats.get("xmoves") else "")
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


def _print_window(label: str, res: dict[str, Any], window_s: float, grace_s: float) -> None:
    trace = "agentx-corpus" if "handoff_streams" in res else "agentx-uc"
    dep = f", {res['deployment']}, salt {res['salt']}{', keep-on-hit' if res.get('keep_host') else ''}" \
        if "deployment" in res else ""
    print(f"=== {label} ({res['cost_model']}, {trace} seed {res['seed']}, {res['lanes']} lanes, window "
          f"{window_s:.0f} s + {grace_s:.0f} s grace{dep}) ===")
    if res["window_start_s"] is None:
        print("  the warm-up did not finish: no window")
        return
    print(f"  tok/s/chip={res['tput_per_chip']:.1f}  requests={res['requests']}  duration={res['duration_s']:.1f} s  "
          f"window opens at t={res['window_start_s']:.0f} s")
    print(f"  ISL p50/p90={res['isl_p50']:.0f}/{res['isl_p90']:.0f}  >524k={100.0 * res['isl_gt_524k']:.1f}%  "
          f"OSL p50={res['osl_p50']:.0f}  TTFT p50/p90={res['ttft_ms_p50']:.0f}/{res['ttft_ms_p90']:.0f} ms")
    print(f"  TPOT p50/p90={res['tpot_ms_p50']:.1f}/{res['tpot_ms_p90']:.1f} ms  interactivity p50/p90="
          f"{res['median_intvty']:.1f}/{res['p90_intvty']:.1f} tok/s/user")
    print("  running tok/s/chip (requests, P90 interactivity) at " + "  ".join(
        f"{c['t_s'] / 60:.0f} min {c['tput_per_chip']:.0f} ({c['requests']}, {c['p90_intvty']:.1f})"
        for c in res["checkpoints"]))
    if res.get("progress"):
        print("  cumulative tok/s/chip (requests) at " + "  ".join(
            f"{c['t_s']:.2f} s {c['tput_per_chip']:.1f} ({c['requests']})" for c in res["progress"]))
    pd = res.get("pd")
    if pd:
        print(f"  P/D: decode iterations={pd['d_iters']} (rows {pd['d_rows_hist']})  live mean/max="
              f"{pd['d_live_mean']:.2f}/{pd['d_live_max']}  decode busy={pd['d_busy_s']:.1f} s  blocked P/D="
              f"{pd['p_block_s']:.1f}/{pd['d_block_s']:.1f} s  hand-offs={pd['handoffs']} (p50 "
              f"{(pd['xfer_s_p50'] or 0) * 1e3:.0f} ms)  seat wait={pd['d_queue_wait_s']:.1f} s")
    for t in res.get("tables", ()):
        print(f"  table {t['kind']} from {t['job']} ({t['source_file']} sha256 {t['source_sha256'][:12]}..., "
              f"{'checked' if t['source_verified'] else 'not checked'})")
    print(f"  in window: prefill steps={res['prefill_steps']} (by busy groups {res['prefill_steps_by_groups']})  "
          f"verify steps={res['verify_steps']}  spec_al={res['spec_al']}  prefix hits={res['cache_hits']} "
          f"(host tier {res['host_tier_hits']})")
    pct = res["breakdown_pct"]
    groups = {"prefill": [k for k in pct if k.startswith("prefill_")],
              "verify": [k for k in pct if k.startswith("decode_") or k == "mtp_draft"],
              "host + KV ops": [k for k in pct if k.startswith("host_")]}
    for name, keys in groups.items():
        parts = ", ".join(f"{k.split('_', 1)[1] if k.startswith(('prefill_', 'decode_')) else k} {pct[k]:.1f}"
                          for k in keys)
        print(f"  busy {name} {sum(pct[k] for k in keys):.1f}%: {parts}")


def _primer_order(ns: argparse.Namespace):
    """--primer-order: lane | length | a measured run's profile_export.jsonl (its order); default: calibration 006
    "length", else "lane" (calibrations <= 005 unchanged)."""
    v = ns.primer_order or ("length" if ns.calibration in ("006", "007") else "lane")
    if v in ("lane", "length"):
        return v
    return agentx_harness.primer_order_of(v)


def _frontend(ns: argparse.Namespace) -> tuple:
    """--frontend MS,US: the frontend's pre-submit time (agentx_harness `frontend`); default: calibration 007's
    C007_FRONTEND, else none."""
    if ns.frontend:
        ms, us = (float(x) for x in ns.frontend.split(","))
        return (ms, us)
    return C007_FRONTEND if ns.calibration == "007" else (0.0, 0.0)


def _main_agentx_uc(ns: argparse.Namespace, base_prof_ov: dict[str, Any], base_cost_ov: dict[str, Any]) -> int:
    kw = dict(seed=ns.seed, window_s=ns.window, grace_s=ns.grace, lanes=ns.lanes, cost_preset=ns.cost_preset,
              mtp_k=ns.mtp_k, mtp_al=ns.mtp_al)
    run_agentx_uc = globals()["run_agentx_uc"]
    if ns.calibration != "004":
        if ns.trace not in ("agentx-corpus", "agentx-export"):
            raise SystemExit("--calibration 005 / 005w needs --trace agentx-corpus (or agentx-export)")
        ok = {"006": ("agentx_c006",), "007": ("agentx_c006", "agentx_c007")}.get(ns.calibration, ())
        if ns.cost_preset and not ns.cost_preset.startswith(ok or ("-",)):
            raise SystemExit(f"--calibration {ns.calibration} sets the cost preset (agentx_c00*): drop --cost-preset "
                             "(006 takes an agentx_c006* one: agentx_c006_pd_c = integration C's decode pool; 007 an "
                             "agentx_c006* / agentx_c007* one: agentx_c006_pd_cp = C-prime / D1)")
        if ns.calibration == "006":  # P/D: the runtime hand-off (pd_runner calibrate_pd); colocated: the head 629d74a9
            kw["cost_preset"] = ns.cost_preset or ("agentx_c006_pd" if ns.deployment == "pd" else "agentx_c006_head")
            if ns.deployment != "pd" and "coalesce" not in base_prof_ov:
                base_prof_ov = {**base_prof_ov, "coalesce": ":".join(map(str, HEAD_629D74A9_COALESCE))}
        elif ns.calibration == "007":  # P/D: 006 + the export event / decode arena (C007_RUNTIME); colocated: main
            kw["cost_preset"] = ns.cost_preset or ("agentx_c006_pd" if ns.deployment == "pd" else "agentx_c007_main")
            if ns.deployment != "pd" and "coalesce" not in base_prof_ov and kw["cost_preset"] == "agentx_c006_head":
                base_prof_ov = {**base_prof_ov, "coalesce": ":".join(map(str, HEAD_629D74A9_COALESCE))}
        else:
            kw["cost_preset"] = (("agentx_c005_pd" if ns.deployment == "pd" else "agentx_c005")
                                 + ("_warm" if ns.calibration == "005w" else ""))
    if ns.trace in ("agentx-corpus", "agentx-export"):
        if ns.trace == "agentx-export" and ns.export is None:
            raise SystemExit("--trace agentx-export needs --export <profile_export.jsonl>")
        pd = None
        if ns.deployment == "pd":
            pd = pd_preset(ns.pd_preset, ns.calibration).with_overrides(_parse_kv(ns.pd))
        progress = tuple(float(x) for x in ns.progress_at.split(",") if x.strip()) if ns.progress_at else ()
        extra = dict(corpus=ns.corpus, entries=ns.entries, export=ns.export if ns.trace == "agentx-export" else None,
                     snap_align=ns.snap_align, salt=ns.salt, keep_host=ns.keep_host, deployment=ns.deployment, pd=pd,
                     tables=list(ns.table), progress_s=progress, phase_duration=ns.calibration in ("006", "007"),
                     primer_order=_primer_order(ns), frontend=_frontend(ns))

        def run_agentx_uc(profile_name, **k):  # noqa: F811 -- the corpus / export modes share the A/B driver
            return run_agentx_corpus(profile_name, **extra, **k)
    elif ns.deployment != "colocated" or ns.salt != "tree" or ns.keep_host or ns.table or ns.progress_at:
        raise SystemExit("--deployment / --salt / --keep-host / --table / --progress-at need --trace agentx-corpus")
    base = run_agentx_uc(ns.profile, profile_overrides=base_prof_ov, cost_overrides=base_cost_ov,
                         bench_paths=ns.bench, xmove=ns.xmove, **kw)
    base["calibration"] = ns.calibration
    _print_window("Baseline", base, ns.window, ns.grace)
    out_obj: dict[str, Any] = {"baseline": base}
    if ns.compare_cost or ns.compare_profile or ns.compare_bench or ns.compare_xmove or ns.compare_option_a:
        a_prof, a_cost = (OPTION_A_PROFILE, OPTION_A_COST) if ns.compare_option_a else ({}, {})
        cand = run_agentx_uc(
            ns.profile, profile_overrides={**base_prof_ov, **a_prof, **_parse_kv(ns.compare_profile)},
            cost_overrides={**base_cost_ov, **a_cost, **_parse_kv(ns.compare_cost)},
            bench_paths=list(ns.bench) + list(ns.compare_bench), xmove=ns.xmove or ns.compare_xmove, **kw)
        cand["calibration"] = ns.calibration
        _print_window("Candidate", cand, ns.window, ns.grace)
        a, b = base["tput_per_chip"], cand["tput_per_chip"]
        print(f"\n=== A/B (same seed) ===\n  tok/s/chip {a:.1f} -> {b:.1f} ({100.0 * (b - a) / a:+.1f}%)" if a else "")
        out_obj["candidate"] = cand
    if ns.json_out is not None:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        ns.json_out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GLM-5.3-Flash CPU scheduler-in-the-loop replay & A/B projection")
    ap.add_argument("--profile", default="C64", choices=sorted(S.PROFILES))
    ap.add_argument("--trace", default="8k1k-mini",
                    help="Built-in trace name (agentx-corpus / agentx-export: calibration 002's harness replay; "
                         "agentx-uc: calibration 001's generator; infx-8k1k: the InferenceX 8k1k client run) or "
                         "JSON/CSV file path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-requests", type=int, default=0, help="Optional cap on loaded file trace requests")
    ap.add_argument("--mtp-k", type=int, default=None, choices=[0, 1, 3], help="Override profile MTP draft length")
    ap.add_argument("--mtp-al", type=float, default=None, help="Override synthetic MTP acceptance length")
    ap.add_argument("--cost-preset", default=None, help="Optional cost preset (r13, r14, r17, r18, r18_mtp, agentx (j7), agentx_merged (j7 + DSA union / plan 1 + base in-run verify), agentx_i15, agentx_c1, 1chip)")
    ap.add_argument("--profile-override", action="append", default=[], help="k=v Profile override(s)")
    ap.add_argument("--cost-override", action="append", default=[], help="k=v Glm5CostConfig override(s)")
    ap.add_argument("--bench", action="append", default=[], help="Baseline 1-chip L1 bench JSONL file(s)")
    ap.add_argument("--compare-cost", action="append", default=[], help="Candidate cost override(s) for A/B")
    ap.add_argument("--compare-profile", action="append", default=[], help="Candidate profile override(s) for A/B")
    ap.add_argument("--compare-bench", action="append", default=[], help="Candidate 1-chip L1 bench JSONL file(s)")
    ap.add_argument("--xmove", action="store_true", help="Issue 19: cross-group prefix migration on sticky waits (sim-only)")
    ap.add_argument("--compare-xmove", action="store_true", help="Candidate = baseline + --xmove (A/B)")
    ap.add_argument("--option-a", action="store_true", help="Issue 19 option A: TP16 x DP2 layout (OPTION_A_PROFILE / _COST)")
    ap.add_argument("--compare-option-a", action="store_true", help="Candidate = baseline + --option-a (A/B)")
    ap.add_argument("--window", type=float, default=agentx_uc.WINDOW_S, help="agentx-uc: measurement window (s)")
    ap.add_argument("--grace", type=float, default=agentx_uc.GRACE_S, help="agentx-uc: grace after the window (s)")
    ap.add_argument("--lanes", type=int, default=None,
                    help="agentx-uc: harness lanes (default: the profile's bench_concurrency)")
    ap.add_argument("--corpus", type=Path, default=None,
                    help="agentx-corpus / agentx-export: the pinned corpus' traces.jsonl (default: the Hugging Face "
                         "hub cache snapshot, sha256-checked)")
    ap.add_argument("--entries", type=int, default=None,
                    help="agentx-corpus: --conversation-num-dataset-entries (default: 48 at C32, 8 at C1)")
    ap.add_argument("--export", type=Path, default=None, help="agentx-export: a run's agentx/profile_export.jsonl")
    ap.add_argument("--infx-task", default=None, help="infx-8k1k: a final measure's expectation (glm-8k1k-c<N>)")
    ap.add_argument("--infx-preset", default=None, help="infx-8k1k: an in-service step table (infx_8k1k.PRESETS)")
    ap.add_argument("--snap-align", type=int, default=None,
                    help="agentx-corpus / agentx-export: the prefix cache's snapshot alignment (default: the service's, "
                         "2048; glm5-trn2 plan 12 runs served 64)")
    ap.add_argument("--variant", type=int, default=0, choices=range(len(C003C_VARIANTS)),
                    help="calibration 003c's chaos variant (cost overrides C003C_VARIANTS[n]: the replay's own spread)")
    ap.add_argument("--salt", default="tree", choices=["tree", "conv"],
                    help="agentx-corpus: the prefix cache's salt per tree, or per conversation stream (calibration 004)")
    ap.add_argument("--keep-host", action="store_true",
                    help="agentx-corpus: the replayed run's host-tier hit rule is plan 8's keep-on-hit (a host-tier "
                         "hit keeps its host entry: integration B onwards, j75 / j95); without it the rule before plan "
                         "8 (the hit consumes the entry: the head j74, main j96). The sim binds the rule itself "
                         "(sim_runner.pin_host_hit), whatever the live tree's PrefixCache does")
    ap.add_argument("--deployment", default="colocated", choices=["colocated", "pd"],
                    help="agentx-corpus: the profile's colocated replicas, or 8P:8D prefill / decode pools (pd_runner)")
    ap.add_argument("--pd-preset", default="proto", choices=["proto"] + list(LADDER),
                    help="--deployment pd: the P/D config (proto: the design prototype; pd8 .. pd8_10_11_12: the "
                         "roadmap-006 ladder rungs; plan15: plan 15's frozen design)")
    ap.add_argument("--pd", action="append", default=[], help="--deployment pd: k=v PDConfig override(s)")
    ap.add_argument("--calibration", default="004", choices=list(CALIBRATIONS),
                    help="agentx-corpus: 004 = the cost preset and P/D preset as given (calibration 004's ladder); "
                         "005 = calibration 005, measured P/D tables (cost preset agentx_c005_pd / agentx_c005, "
                         "plan 12's j50 / j54 hand-off, plan 10's 156-page arena; set no --cost-preset); "
                         "005w = 005 with j53's warm-form verify rows; 006 = calibration 006: P/D with the runtime's "
                         "hand-off (pd_runner RUNTIME_HANDOFF, j75) and the decode pool's in-run excess (agentx_c006_pd); "
                         "colocated = the result head 629d74a9's own path (agentx_c006_head, coalescing 3:8); 007 = "
                         "calibration 007: 006 + the export event a prefill step after pd_ready, the decode pool's "
                         "stripe first-fit arena (C007_RUNTIME, j95) and the frontend's pre-submit time; colocated = "
                         "main 51d52440's path (agentx_c007_main, coalescing 4:32; j96)")
    ap.add_argument("--primer-order", default=None,
                    help="agentx-corpus: the arrival order of the primers sent at once: lane | length (shortest prompt "
                         "first, the client's encoding order) | a measured run's profile_export.jsonl (its own order); "
                         "default: length with --calibration 006 / 007, else lane")
    ap.add_argument("--frontend", default=None,
                    help="agentx-corpus: the frontend's pre-submit time 'MS,US' (ms + us per prompt token: the "
                         "request reaches the service that long after its send; TTFT counts from the send); default: "
                         "calibration 007's 11,2.5, else 0,0")
    ap.add_argument("--table", action="append", default=[], type=Path,
                    help="agentx-corpus: a measured table file (measured_tables.py: job id + source sha256)")
    ap.add_argument("--progress-at", default=None,
                    help="agentx-corpus: comma-separated window times (s) to report the cumulative tok/s/chip at too "
                         "(a measured run's progress-line rt, e.g. j16's 293.16,593.23,893.33,3595.15)")
    ap.add_argument("--json-out", type=Path, default=None)
    ns = ap.parse_args(argv)

    base_prof_ov = {**(OPTION_A_PROFILE if ns.option_a else {}), **_parse_kv(ns.profile_override)}
    base_cost_ov = {**(OPTION_A_COST if ns.option_a else {}), **C003C_VARIANTS[ns.variant], **_parse_kv(ns.cost_override)}
    if ns.trace in ("agentx-uc", "agentx-corpus", "agentx-export"):
        return _main_agentx_uc(ns, base_prof_ov, base_cost_ov)
    if ns.trace == "infx-8k1k":  # the InferenceX 8k1k client run on in-service step tables (calibration-8k1k-001)
        from .infx_8k1k import main_cli

        return main_cli(ns, base_prof_ov)
    tp = Path(ns.trace)
    trace = load_trace(tp, max_requests=ns.max_requests) if tp.exists() else build_synthetic_trace(ns.trace, seed=ns.seed)

    base, bstats = run_replay(
        ns.profile,
        trace,
        profile_overrides=base_prof_ov,
        cost_preset=ns.cost_preset,
        cost_overrides=base_cost_ov,
        bench_paths=ns.bench,
        mtp_k=ns.mtp_k,
        mtp_al=ns.mtp_al,
        xmove=ns.xmove,
    )
    _print_single("Baseline", base, bstats)
    out_obj: dict[str, Any] = {"baseline": {**base.to_dict(), "scheduler": bstats}}

    if ns.compare_cost or ns.compare_profile or ns.compare_bench or ns.compare_xmove or ns.compare_option_a:
        a_prof, a_cost = (OPTION_A_PROFILE, OPTION_A_COST) if ns.compare_option_a else ({}, {})
        cand_prof_ov = {**base_prof_ov, **a_prof, **_parse_kv(ns.compare_profile)}
        cand_cost_ov = {**base_cost_ov, **a_cost, **_parse_kv(ns.compare_cost)}
        cand, cstats = run_replay(
            ns.profile,
            trace,
            profile_overrides=cand_prof_ov,
            cost_preset=ns.cost_preset,
            cost_overrides=cand_cost_ov,
            bench_paths=list(ns.bench) + list(ns.compare_bench),
            mtp_k=ns.mtp_k,
            mtp_al=ns.mtp_al,
            xmove=ns.xmove or ns.compare_xmove,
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
