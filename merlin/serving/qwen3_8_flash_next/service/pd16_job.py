"""Plan 57 job A: the AGENTX_PD16 P/D deployment end to end on the node, one service launch.

    python -m merlin.serving.qwen3_8_flash_next.service.pd16_job --out DIR [--concurrency 144] [--duration 900]

1. **Launch**: the production service, as the evaluator's measure launches it (`python -m
   merlin.serving.qwen3_8_flash_next.service --profile AGENTX_PD16`, FLASHNEXT_MTP_ACCEPT=synthetic with the frozen
   AL table), plus FLASHNEXT_PD_DEBUG=1. That env enables the smoke's per-request knobs (/generate "pd": the prefill
   pool, the decode group, exact acceptance, sampling; protocol.pd_debug_knobs). No served profile, check or measure
   sets it, and the AgentX phase never sends the knobs. Readiness: /health ready within --ready-timeout (three compile
   sets: decode cold ~1,000 s with the 262k bucket, prefill in parallel; plus the decode MTP protocol self-test, in
   --mtp-selftest mode: report by default, a failure recorded and flagged, the smoke's per-group grading decides).
2. **Smoke**: every request carries knobs (exact acceptance; pd_record.check at import).
   - S-P2 / S-P3: the evaluator's 5 oracle sequences (264 graded positions) on every decode group (prefill pool g % 2),
     teacher-forced by resynchronisation. Each sequence is generated greedily; at the first token that differs from
     the oracle, the request is dropped and restarted from the prompt plus the oracle's tokens through that position.
     So every graded position is the P/D path's top-1 after the oracle's prefix: a request's first token comes from
     the prefill head, the rest from decode.
     - S-P3: the oracle bar per group (0 strong misses at oracle margin >= 4, clear agreement >= 0.95).
     - S-P2: against the AGENTX_2CHIP control (data/pd16_control_j192.json: per position the control's top-1 and its
       own top-2 margin), every disagreement must sit where the control's margin is < 1 (the margin protocol).
       Also y1 (position 0) on every sequence and group, and the cross-group differences with their margins.
   - Passkeys: 64k (groups 0-3) and 131k (groups 4-7), greedy, >= 64 tokens (a think block may come first). The
     decoded text must contain the key; the 64k answers are also compared with the control's 24 greedy tokens.
   - S-P4: 3-turn sessions.
     - Turn 2 runs on turn 1's pool and group: decode retention (c_d > 0) and a prefill cache hit.
     - Turn 3 runs on the other pool and another group: a pool migration, c_d = 0.
     - Turn 3's output is compared with a single-shot of its prompt on a third group.
     - The pair is run again --turn-repeats times (same prompt and placement; the caches hold the earlier runs):
       per repeat the pair's divergence and each side's against its original, with token digests.
     - At the first divergence (the original pair's, else a repeat's): both sides' tokens around it, digests, and
       each side's top-1 / top-2 logit margin there (probe_margin: teacher-forced one-token requests, greedy and
       top_k 2 sampled with a known uniform, bisection on the temperature). Report only: the flag carries them.
   - S-P5: sampled AL on plan 51's natural control (6 thinking-on coding questions, 4 requests per group = 32) x
     512 tokens (temperature 1, top_k 20, top_p 0.95), twice. S-P5a, real acceptance (the knob; plan 51's natural
     AL): the aggregate in [1.85, 2.27], every decode group >= 1.85. S-P5b, synthetic (no knob, as AgentX is
     served): 2.06 +- 2% on every decode group (its stats' counters) and in aggregate (/state spec delta), with
     synthetic verifies counted on every group (verify_steps > real_verify_steps).
   - S-P6: isolation. One primed ~89k-token prefix, then 16 conversations on it at once, each asking its own key
     (96 tokens), placed by the router itself. Bars: prefill reuse >= 90% of the prefix and no answer holding
     another conversation's key; whether each answer holds its own key is reported (a think block may come first),
     and decode takes only the delta beyond its retention match.
   - S-P1: every smoke record passed pd_record.check at import (a failure stops the service), and at drain the arena
     holds no extent and the router no request.
3. **AgentX**, only when the smoke settled decode (bench_gate: S-P5 in band on every group, S-P2 passed on every
   group; else the job stops before it and says why): the evaluator's own agentx_bench.run (its argv, corpus
   checks and InferenceX metrics) at --concurrency for --duration s. /state is sampled every 10 s, and the spec
   delta (synthetic AL) is taken around the run. Every sample is appended to state_samples.jsonl as it is taken (a
   cancelled or hung job keeps them), with each prefill pool's step trace, rank spread and region timeline entries
   new since the previous sample. With --profile-after S (default 600; 0: off) the driver writes the service's
   profile trigger S s into AIPerf's warm-up (never once the profiling phase started): --profile-pool's ranks take
   an NRT system profile (system_profile only) of --profile-steps carrying steps under service/profile_<pool>/; after
   the service stops, each rank's executions are exported beside its launch record (neuron-explorer) for offline
   per-region attribution. The neuron driver's device memory counters (sysfs) are read at ready and after AgentX.
4. **summary.json**:
   - the frozen prediction (8,382 tok/s/chip at C144 B8 synchronous; go >= 7,500, kill < 6,000);
   - the smoke per group and readiness;
   - peak host memory (the service tree's anonymous + shmem PSS) and MemAvailable;
   - the hand-off (export ms, bytes), decode stalls (import-step ms), admission wait (import queue -> admitted),
     the KV reserved per request, and chat requests without a token limit.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EVAL = ROOT / ".vibesys/evaluators/qwen-flash-next"
ORACLE_DIR = EVAL / "reference/oracle"
ORACLE_NAMES = ("code", "france", "long", "sky", "story")
CONTROL = Path(__file__).resolve().parent / "data/pd16_control_j192.json"
SERVICE_MODULE = "merlin.serving.qwen3_8_flash_next.service"
PD_GEOMETRY_MODULE = "merlin.serving.qwen3_8_flash_next.service.pd_geometry"
STRONG, CLEAR, CONTROL_LOW = 4.0, 1.0, 1.0  # oracle strong / clear margins; the control's low-margin bound (S-P2)
CLEAR_BAR = 0.95
PASSKEY = "68417"  # bench_pd_prefill / bench_pd_decode: the same prompt as the j192 control's
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
AL_BAND = (1.85, 2.27)
SAMP = [1.0, 20, 0.95]  # the checkpoint's generation_config (the AgentX request's missing temperature)
AL_TABLE = {"1": 1.65, "2": 2.06, "3": 2.32, "4": 2.47, "5": 2.59, "6": 2.66}  # the contract's frozen table
PREDICTION = dict(tput_per_chip=8382.0, go=7500.0, kill=6000.0, concurrency=144, decode_batch=8,
                  note="plan 57's frozen prediction for job A: C144, B8 per decode chip, synchronous steps")
STATE_FRESH_S = 1.5  # leaders publish statistics every 0.5 s; the router pushes them every 0.5 s
# FLASHNEXT_PD_KV_DIAG=1 (protocol.kv_diag_enabled, plan 95; diagnostic only): the state samples keep the decode pool's
# per chip KV composition (decode.kv_groups) and S-P4 keeps every turn's token ids (sessions[i].token_ids, the
# repeats' per side `tokens`) next to their digests, for replaying flagged positions offline
KV_DIAG = os.environ.get("FLASHNEXT_PD_KV_DIAG", "") == "1"
TURN_REPEATS = 3  # S-P4: each turn-3 / single-shot pair is run again this many times (same prompt and placement)
MARGIN_LO, MARGIN_HI, MARGIN_STEPS = 1e-3, 32.0, 8  # S-P4 margin probe: bracket (logits) and bisection steps
MARGIN_SEED_BASE = 9_100_000  # seeds scanned for the probe's uniform
# FLASHNEXT_PD_TURN1_MARGINS (report only; E2E15, plan 168's TO DO): after the last suite and before AgentX, the
# top-1 / top-2 logit margin at turn-1 output positions of the multiturn suite's sessions (Smoke.turn1_margins; summary
# turn1_margins), read as S-P4's margin probe reads one: teacher-forced one-token requests (the prefill head's y1),
# greedy, then top_k 2 draws at bisected temperatures with one seed, once on each prefill pool of a session (turn 1's,
# which the single-shot shares, and turn 3's). Request knobs only: no served program changes.
# Unset, empty, "0" or "off": off. Else a comma list of "all" ("1" / "on"): every turn-1 position, screened with the
# bracket [MARGIN_LO, CLEAR] (a clear position costs 2 requests, a near-tie is bisected), and "k<N>": output position
# N of every session with S-P4's bracket [MARGIN_LO, MARGIN_HI]; e.g. "all,k0,k4". No suite, flag, kill or gate reads
# the result.
TURN1_MARGINS_ENV = "FLASHNEXT_PD_TURN1_MARGINS"
NEURON_SYSFS = Path("/sys/devices/virtual/neuron_device")


# ---------------------------------------------------------------------------------------------- helpers
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


class Client:
    """The service's HTTP surface (stdlib only)."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port

    def get(self, path: str, timeout: float = 30.0):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            c.close()

    def state(self) -> dict:
        return self.get("/state")[1]

    def generate(self, rid: str, prompt: list, max_new: int, *, pd: dict | None = None, ignore_eos: bool = True,
                 stop_unless=None, timeout: float = 1800.0) -> dict:
        """Stream one /generate request. stop_unless(i, token) -> bool: drop the request (close the connection: the
        service cancels it) at the first token for which it is False. Returns tokens, finish reason, timings."""
        body = dict(request_id=rid, token_ids=prompt, max_new_tokens=max_new, ignore_eos=ignore_eos)
        if pd is not None:
            body["pd"] = pd
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        t0 = time.monotonic()
        toks, reason, t_first, dropped = [], None, None, False
        try:
            c.request("POST", "/generate", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"/generate {rid}: HTTP {r.status} {r.read()[:300]!r}")
            while True:
                line = r.readline()
                if not line:
                    break
                ev = json.loads(line)
                new = ev.get("token_ids") or []
                if new and t_first is None:
                    t_first = time.monotonic() - t0
                for t in new:
                    toks.append(t)
                    if stop_unless is not None and not stop_unless(len(toks) - 1, t):
                        dropped = True
                        break
                if dropped:
                    break
                if ev.get("done"):
                    reason = ev.get("finish_reason")
                    break
        finally:
            c.close()
        return dict(tokens=toks, reason=reason, dropped=dropped, ttft_s=t_first, wall_s=time.monotonic() - t0)


def state_delta(a: dict, b: dict) -> dict:
    """Numeric leaves of b - a (nested dicts), for counter families."""
    out = {}
    for k, v in b.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and isinstance(a.get(k), (int, float)):
            out[k] = v - a[k]
        elif isinstance(v, dict) and isinstance(a.get(k), dict):
            d = state_delta(a[k], v)
            if d:
                out[k] = d
    return out


def router_stats(st: dict) -> dict:
    reps = st.get("replicas") or [{}]
    return ((reps[0].get("stats") or {}).get("router")) or {}


def _prefill_pools_from_state(st: dict) -> tuple[str, ...]:
    """Prefill pool names present in a /state response (supports 2-pool 8P:8D and 3-pool 12P:4D)."""
    rep = (st.get("replicas") or [{}])[0]
    pools = (rep.get("stats") or {}).get("pools") or (rep.get("ready") or {}).get("pools") or {}
    found = sorted(n for n in pools if n.startswith("prefill"))
    return tuple(found) if found else ("prefill0", "prefill1")


def _prefill_pools_from_samples(states: list) -> tuple[str, ...]:
    """Prefill pool names across sampled state rows (supports 1x8P, 2x4P, and 3x4P topologies)."""
    names: set[str] = set()
    for s in states:
        names.update((s.get("prefill") or {}).keys())
    return tuple(sorted(names)) if names else ("prefill0", "prefill1")


def pool_stats(st: dict, name: str) -> dict:
    reps = st.get("replicas") or [{}]
    return (((reps[0].get("stats") or {}).get("pools")) or {}).get(name) or {}


def al_per_group(p0: dict, p1: dict, real: bool = True) -> dict:
    """Each decode chip's AL over a window: the delta of its stats groups[g].spec counters (real: the
    exact-acceptance requests' only; else all requests')."""
    out = {}
    pre = "real_" if real else ""
    g0 = {x["group"]: x.get("spec") or {} for x in p0.get("groups") or []}
    for x in p1.get("groups") or []:
        a, b = g0.get(x["group"], {}), x.get("spec") or {}
        v = (b.get(pre + "verify_steps") or 0) - (a.get(pre + "verify_steps") or 0)
        c = (b.get(pre + "committed_tokens") or 0) - (a.get(pre + "committed_tokens") or 0)
        rv = (b.get("real_verify_steps") or 0) - (a.get("real_verify_steps") or 0)
        out[str(x["group"])] = dict(verify_steps=v, committed_tokens=c, al=round(c / v, 4) if v else None,
                                    real_verify_steps=rv)
    return out


ACCEPT_TAG = "PD decode acceptance: "  # pd_rank.ACCEPT_TAG


def check_acceptance(log_text: str, n_cores: int, mode: str, table: dict) -> dict:
    """Every decode core's start-up acceptance line (pd_rank: mode, k, frozen AL) against the configured mode: all
    n_cores present, all the configured mode, and under synthetic the frozen table's AL for their k."""
    rows = []
    for line in log_text.splitlines():
        i = line.find(ACCEPT_TAG)
        if i >= 0:
            head, _, body = line[i + len(ACCEPT_TAG):].partition(" {")
            try:
                rows.append(dict(json.loads("{" + body), where=head.strip()))
            except ValueError:
                rows.append(dict(where=head.strip(), error="unparsable"))
    bad = [r for r in rows if r.get("mode") != mode
           or (mode == "synthetic" and r.get("al") != float(table.get(str(r.get("k")), -1)))]
    seen = sorted({(r.get("mode"), r.get("k"), r.get("al")) for r in rows})
    return dict(cores=len(rows), expected=n_cores, mode=mode, seen=[list(x) for x in seen], disagree=bad[:8],
                ok=len(rows) == n_cores and not bad)


PROBE_TAG = "MTP self-test margin probe group "


def read_probes(log_text: str) -> dict:
    """The decode pool's margin-probe lines (pd_rank.mtp_margin_probe, one per DP group) from the service log."""
    out = {}
    for line in log_text.splitlines():
        i = line.find(PROBE_TAG)
        if i >= 0:
            g, _, body = line[i + len(PROBE_TAG):].partition(": ")
            try:
                out[g.strip()] = json.loads(body)
            except ValueError:
                out[g.strip()] = dict(error="unparsable probe line")
    return out


def probe_summary(probes: dict) -> dict:
    """Every first difference of the traced self-test: between arms of one group (vs exact) and between groups (exact
    arm vs group 0), with both sides' [token, top1, margin]. Both margins small (< CLEAR): a near-tie; either >= CLEAR
    (with the token its row's top-1): not explained by numerics."""
    diffs = []
    arms = {g: p.get("arms") or {} for g, p in probes.items() if isinstance(p, dict) and p.get("arms")}

    def first(a, b):
        for i, (x, y) in enumerate(zip(a, b)):
            if x[0] != y[0]:
                return i
        return None

    def row(kind, g, b, i, x, y, ref):
        m = [x[2] if x[0] == x[1] else None, y[2] if y[0] == y[1] else None]
        diffs.append(dict(kind=kind, group=g, request=b, i=i, got=x, ref=y, ref_of=ref,
                          max_margin=max([v for v in m if v is not None], default=None)))

    for g, a in sorted(arms.items()):
        ex = a.get("exact") or []
        for name, rs in a.items():
            if name == "exact":
                continue
            for b, (r, e) in enumerate(zip(rs, ex)):
                i = first(r, e)
                if i is not None:
                    row(name, g, b, i, r[i], e[i], "exact")
    base = (arms.get("0") or {}).get("exact") or []
    for g, a in sorted(arms.items()):
        if g == "0":
            continue
        for b, (r, e) in enumerate(zip(a.get("exact") or [], base)):
            i = first(r, e)
            if i is not None:
                row("cross_group", g, b, i, r[i], e[i], "group 0 exact")
    ms = [d["max_margin"] for d in diffs if d["max_margin"] is not None]
    return dict(groups=sorted(arms), differences=len(diffs), max_margin=max(ms) if ms else None,
                near_ties_only=bool(diffs) and all(m < CLEAR for m in ms) and len(ms) == len(diffs),
                errors={g: p.get("error") for g, p in probes.items() if isinstance(p, dict) and p.get("error")},
                at=diffs[:40])


def bench_gate(S: dict) -> str | None:
    """Plan 57 job A's rule (lead, after job 215): no C144 run unless decode is settled downstream: S-P5's real AL
    in band on every decode group, and no oracle position where the P/D path differs from the control while the
    control's own margin is >= 1 (S-P2, per group). Returns the reason to stop, or None."""
    su = S.get("suites") or {}
    al, o = su.get("al") or {}, su.get("oracle") or {}
    why = []
    if not al or al.get("error") or not al.get("passed"):
        why.append(f"S-P5: {al.get('error') or 'AL out of band per group: ' + json.dumps(al.get('groups'))}")
    if not o or o.get("error"):
        why.append(f"oracle: {o.get('error') or 'not run'}")
    else:
        if not o.get("s2_passed", False):  # an oracle miss where the P/D path agrees with the control is not one
            bad = {g: [x for x in v["s2"].get("at", []) if x["control_margin"] >= CONTROL_LOW][:3]
                   for g, v in (o.get("groups") or {}).items() if not (v.get("s2") or {}).get("passed", True)}
            why.append(f"S-P2: differences from the control where the control's margin >= 1: {json.dumps(bad)}")
    return "; ".join(why) or None


def debug_done(st: dict) -> dict:
    return {d["request_id"]: d for d in router_stats(st).get("debug_done", []) if d.get("request_id")}


class Tok:
    """Text <-> ids: the checkpoint's tokenizer, or (CPU tests) a byte tokenizer."""

    def __init__(self, model_dir: str | None):
        self.fake = model_dir in (None, "", "bytes")
        if not self.fake:
            from merlin.serving.qwen3_8_flash_next.reference.generate import load_tokenizer

            self.tok = load_tokenizer(model_dir)

    def encode(self, text: str) -> list[int]:
        if self.fake:
            return [b + 3 for b in text.encode()]
        return list(self.tok.encode(text).ids)  # as bench_pd_prefill.prepare (the control's prompts)

    def decode(self, ids) -> str:
        if self.fake:
            return bytes(max(0, min(255, i - 3)) for i in ids).decode(errors="replace")
        return self.tok.decode(list(ids), skip_special_tokens=False)


def passkey_prompt(tok: Tok, ctx: int, key: str = PASSKEY) -> list[int]:
    """bench_pd_prefill.prepare's passkey prompt for context `ctx` (ctx - 1024 tokens): the j192 control's at 64k."""
    fill = tok.encode(FILLER)
    k = tok.encode(f" The pass key is {key}. Remember it. {key} is the pass key.")
    q = tok.encode(" What is the pass key? The pass key is")
    n_fill = ctx - 1024 - len(k) - len(q)
    body = (fill * (n_fill // len(fill) + 1))[:n_fill]
    return body[:n_fill // 2] + k + body[n_fill // 2:] + q


def filler_prompt(tok: Tok, n: int) -> list[int]:
    fill = tok.encode(FILLER)
    return (fill * (n // len(fill) + 1))[:n]


def load_oracle(oracle_dir: Path) -> dict:
    out = {}
    for name in ORACLE_NAMES:
        d = json.loads((Path(oracle_dir) / f"{name}.json").read_text())
        out[name] = dict(prompt=d["prompt_ids"], want=d["output_ids"], margins=d["margins"])
    return out


def load_control(path: Path) -> dict:
    d = json.loads(Path(path).read_text())
    rows = {(n, i): (got, m) for n, i, got, m in d["oracle"]["rows"]}
    return dict(rows=rows, passkey=d.get("passkey"), source=d.get("source"))


# ---------------------------------------------------------------------------------------------- grading (pure)
def grade_oracle(rows: list[dict]) -> dict:
    """bench_pd_prefill.grade: the oracle bar over graded positions (each row: want, got, margin = the oracle's)."""
    strong = [x for x in rows if x["margin"] >= STRONG]
    clear = [x for x in rows if x["margin"] >= CLEAR]
    miss = [x for x in strong if x["got"] != x["want"]]
    ca = sum(x["got"] == x["want"] for x in clear) / max(len(clear), 1)
    return dict(positions=len(rows), strong=len(strong), strong_misses=len(miss),
                strong_miss_at=[(x["name"], x["i"]) for x in miss][:10], clear_agreement=round(ca, 4),
                all_agreement=round(sum(x["got"] == x["want"] for x in rows) / max(len(rows), 1), 4),
                passed=not miss and ca >= CLEAR_BAR)


def grade_control(rows: list[dict]) -> dict:
    """The margin protocol against the AGENTX_2CHIP control: every disagreement where the control's own margin is
    >= CONTROL_LOW fails; y1 = position 0 of each sequence."""
    dis = [x for x in rows if x.get("control_got") is not None and x["got"] != x["control_got"]]
    hard = [x for x in dis if x["control_margin"] >= CONTROL_LOW]
    y1 = [x for x in rows if x["i"] == 0]
    return dict(compared=sum(x.get("control_got") is not None for x in rows), disagreements=len(dis),
                high_margin=len(hard),
                at=[dict(name=x["name"], i=x["i"], got=x["got"], control=x["control_got"],
                         control_margin=x["control_margin"], oracle_margin=x["margin"], src=x.get("src"))
                    for x in dis][:24],
                y1_equal=all(x["got"] == x.get("control_got") for x in y1), passed=not hard)


def first_divergence(got: list, ref: list):
    for i, (a, b) in enumerate(zip(got, ref)):
        if a != b:
            return i
    return None


def pair_divergence(a: list, b: list):
    """First differing index of two token lists, or the shorter length when one is a strict prefix; None if equal."""
    k = first_divergence(a, b)
    return k if k is not None or len(a) == len(b) else min(len(a), len(b))


def sp4_end_of_turn(turn3: list, single: list, k) -> dict:
    """S-P4, report only: each side's first natural end-of-turn token (profiles.NATURAL_EOS: im_end / endoftext),
    whether the two agree on it, and whether the first divergence k lies after the first one of either side. Logit
    offsets after a turn has ended are the model's own sensitivity at chat-structure positions (probe-st: CPU
    FP8/bf16-level noise swings them as much), so such a divergence is not a decode-numerics difference."""
    from .profiles import NATURAL_EOS

    eot = {n: next((i for i, t in enumerate(toks) if t in NATURAL_EOS), None)
           for n, toks in (("turn3", turn3), ("single", single))}
    ends = [e for e in eot.values() if e is not None]
    return dict(eot, equal=eot["turn3"] == eot["single"],
                divergence_after_end=k is not None and bool(ends) and k > min(ends))


def digest(tokens: list) -> str:
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()[:16]


def output_uniform(seed: int, n: int = 0) -> float:
    """The scheduler's uniform for output index n of a request with this seed (AgentXScheduler.sampling,
    PDDecodeScheduler.sampling_rows: random.Random(f"s{seed}:{n}"))."""
    return random.Random(f"s{seed}:{n}").random()


def margin_seed(base: int = MARGIN_SEED_BASE, n: int = 4096) -> tuple[int, float]:
    """A seed whose output-0 uniform u has logit(u) = ln(u / (1 - u)) closest to 1: (seed, logit)."""
    best = None
    for seed in range(base, base + n):
        u = output_uniform(seed)
        if 0.0 < u < 1.0:
            ell = math.log(u / (1.0 - u))
            if best is None or abs(ell - 1.0) < abs(best[1] - 1.0):
                best = (seed, ell)
    return best


def probe_margin(greedy, draw, ell: float, lo: float = MARGIN_LO, hi: float = MARGIN_HI,
                 steps: int = MARGIN_STEPS) -> dict:
    """The top-1 / top-2 logit margin m of one position, from token ids only. greedy() -> the position's greedy id
    (top-1); draw(T) -> the id sampled at temperature T with top_k 2, top_p 1 and a seed whose uniform has logit
    ell. ops/sampling.sample_rows keeps the two candidates and inverts their CDF, so the draw is top-1 iff
    sigmoid(m / T) > u, i.e. iff m > T * ell: a draw at T = tau / ell tests m > tau. Bisection (geometric) on tau
    in [lo, hi]. Returns top1, top2 (the one other id seen; None if none or several, see other_ids), the bracket
    margin_lo < m <= margin_hi (an open side None: m > hi or m <= lo), margin (the bracket's geometric middle),
    near_tie (m <= CLEAR; None if the bracket straddles it), consistent (at most one other id, and the draws are
    monotone in tau: a repeatable position) and the draws [tau, id]."""
    top1, draws = greedy(), []

    def above(tau: float) -> bool:
        tok = draw(tau / ell)
        draws.append([float(f"{tau:.6g}"), tok])
        return tok == top1

    a = b = None
    if above(hi):
        a = hi
    elif not above(lo):
        b = lo
    else:
        a, b = lo, hi
        for _ in range(steps):
            c = math.sqrt(a * b)
            if above(c):
                a = c
            else:
                b = c
    others = {t for _, t in draws if t != top1}
    ups = sorted(draws)
    monotone = all(not (x[1] != top1 and y[1] == top1) for x, y in zip(ups, ups[1:]))
    rnd = (lambda x: None if x is None else float(f"{x:.4g}"))
    near = True if b is not None and b <= CLEAR else (False if a is not None and a >= CLEAR else None)
    return dict(top1=top1, top2=next(iter(others)) if len(others) == 1 else None, other_ids=sorted(others),
                margin_lo=rnd(a), margin_hi=rnd(b), margin=rnd(math.sqrt(a * b)) if a and b else None,
                near_tie=near, consistent=len(others) <= 1 and monotone, draws=draws)


def turn1_margin_spec(raw: str | None) -> dict | None:
    """FLASHNEXT_PD_TURN1_MARGINS parsed: None (off) or dict(all=screen every turn-1 position, full=the positions that
    get S-P4's full bracket). ValueError on anything else: parse_args stops the job before the service starts."""
    raw = (raw or "").strip()
    if raw.lower() in ("", "0", "off"):
        return None
    every, full = False, set()
    for item in raw.split(","):
        x = item.strip().lower()
        if x in ("all", "1", "on"):
            every = True
        elif len(x) > 1 and x[0] == "k" and x[1:].isdigit():
            full.add(int(x[1:]))
        else:
            raise ValueError(f"{TURN1_MARGINS_ENV}={raw!r}: a comma list of 'all' and 'k<N>' (output position N), "
                             f"e.g. 'all,k0,k4'; unset, '0' or 'off' is off")
    return dict(all=every, full=sorted(full))


def turn1_brief(res: dict) -> dict:
    """The log line of Smoke.turn1_margins: its cost, its near-ties and every full-bracket position's margin."""
    if not isinstance(res, dict) or "sessions" not in res:
        return {k: res.get(k) for k in ("error", "skipped", "seconds")} if isinstance(res, dict) else {}
    full = {}
    for s in res["sessions"]:
        for side, rows in s["sides"].items():
            for r in rows:
                if r["bracket_hi"] == MARGIN_HI:
                    full[f"s{s['session']} k{r['k']} {side}"] = [r["top1"], r["top2"], r["margin_lo"], r["margin_hi"]]
    return dict(requests=res["requests"], probed=res["probed"], near_ties=len(res["near_ties"]),
                seconds=res.get("seconds"), full=full)


def turn1_margins_step(smoke, alive: bool, spec: dict) -> dict:
    """The runner's FLASHNEXT_PD_TURN1_MARGINS step after the last suite (report only): Smoke.turn1_margins, timed.
    A failure is recorded, never raised: the AgentX phase runs as without the probe."""
    t0 = time.monotonic()
    if not alive:
        res = dict(skipped="service not alive")
    else:
        try:
            res = smoke.turn1_margins(spec)
        except Exception as e:  # noqa: BLE001 - report only
            traceback.print_exc()
            res = dict(error=f"{type(e).__name__}: {e}")
    res["seconds"] = round(time.monotonic() - t0, 1)
    return res


def cross_group(rows_by_group: dict) -> list:
    """Positions where the decode groups' top-1 differ (identical prompts on every group), with the margins."""
    by_pos = {}
    for g, rows in rows_by_group.items():
        for x in rows:
            by_pos.setdefault((x["name"], x["i"]), {})[g] = x
    out = []
    for (name, i), per in sorted(by_pos.items()):
        vals = {g: x["got"] for g, x in per.items()}
        if len(set(vals.values())) > 1:
            x0 = next(iter(per.values()))
            out.append(dict(name=name, i=i, got=vals, oracle_margin=x0["margin"],
                            control_margin=x0.get("control_margin")))
    return out


# ---------------------------------------------------------------------------------------------- host memory
def _tree(sid: int) -> list[int]:
    pids = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == sid:  # session id (the service starts its own session)
                pids.append(int(p))
        except (OSError, IndexError, ValueError):
            continue
    return pids


def _private_bytes(pid: int) -> int:
    """Anonymous + shmem PSS (the evaluator's host_private definition)."""
    try:
        txt = Path(f"/proc/{pid}/smaps_rollup").read_text()
    except OSError:
        return 0
    n = 0
    for line in txt.splitlines():
        if line.startswith(("Pss_Anon:", "Pss_Shmem:")):
            n += int(line.split()[1]) * 1024
    return n


def _descendants(root: int, exclude_sid: int | None = None) -> list[int]:
    """Every live descendant of `root` (by parent pid), leaves first, except processes of session `exclude_sid` and
    their descendants (the service's own session)."""
    kids: dict[int, list[int]] = {}
    sids: dict[int, int] = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            kids.setdefault(int(fields[1]), []).append(int(p))
            sids[int(p)] = int(fields[3])
        except (OSError, IndexError, ValueError):
            continue
    out, stack = [], list(kids.get(root, []))
    while stack:
        q = stack.pop()
        if exclude_sid is not None and sids.get(q) == exclude_sid:
            continue
        out.append(q)
        stack.extend(kids.get(q, []))
    return out[::-1]


def kill_client_tree(exclude_sid: int | None, root: int | None = None) -> list[int]:
    """SIGKILL every descendant of this driver (`root`) outside the service's session: the AgentX client (AIPerf and
    its workers). The service itself keeps running (its requests are cancelled by the disconnects). The pids killed."""
    pids = _descendants(os.getpid() if root is None else root, exclude_sid)
    for q in pids:
        try:
            os.kill(q, signal.SIGKILL)
        except OSError:
            pass
    return pids


def mem_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


class Sampler(threading.Thread):
    """Every `period` s: MemAvailable, the service tree's private PSS, and (when `client` is set) /state; each /state
    row is appended to `path` (JSONL) when set."""

    def __init__(self, period: float = 15.0, path: Path | None = None):
        super().__init__(daemon=True)
        self.period, self.sid, self.client, self.path = period, None, None, path
        self.trace_step: dict[str, float] = {}  # per prefill pool: the last step / time already sampled
        self.stop_ev = threading.Event()
        self.mem = dict(mem_available_before=mem_available(), mem_available_min=None, private_peak=0,
                        private_peak_unix=None, processes_peak=0, samples=0)
        # the host memory guard: the service tree's private bytes above guard_bytes (0: off) -> guard_hit (once) and
        # on_guard(guard_hit) (the driver: stop the AgentX client); checked every sample
        self.guard_bytes, self.guard_hit, self.on_guard = 0, None, None
        self.private_now = None
        self.states: list = []
        self.lock = threading.Lock()
        self.pools: list | None = None  # /config's pools: each sample then reads their device memory (sysfs)

    def run(self):
        while not self.stop_ev.wait(self.period):
            try:
                self.sample()
            except Exception as e:  # noqa: BLE001 - a sampler never stops the job
                log(f"sampler: {type(e).__name__}: {e}")

    def sample(self):
        avail = mem_available()
        m = self.mem
        m["samples"] += 1
        m["mem_available_min"] = avail if m["mem_available_min"] is None else min(m["mem_available_min"], avail)
        if self.sid is not None:
            pids = _tree(self.sid)
            tot = sum(_private_bytes(p) for p in pids)
            self.private_now = tot
            if tot > m["private_peak"]:
                m.update(private_peak=tot, private_peak_unix=time.time())
            m["processes_peak"] = max(m["processes_peak"], len(pids))
            if self.guard_bytes and tot > self.guard_bytes and self.guard_hit is None:
                self.guard_hit = dict(private_bytes=tot, guard_bytes=self.guard_bytes, unix=time.time(),
                                      mem_available=avail, processes=len(pids))
                log(f"MEMORY GUARD: service private {tot / 1e9:.1f} GB > {self.guard_bytes / 1e9:.1f} GB")
                if self.on_guard is not None:
                    self.on_guard(self.guard_hit)
        hbm = None
        if self.pools:
            dm = device_mem(pools=self.pools, categories=False)
            hbm = {n: v["max_gb"] for n, v in (dm or {}).get("pools", {}).items()} or None
        if self.client is not None:
            st = self.client.state()
            r, dec = router_stats(st), pool_stats(st, "decode")
            row = dict(t=time.time(), hbm=hbm, mem=dict(private=self.private_now, avail=avail),
                       active=st.get("active_requests"), waiting=st.get("waiting_requests"),
                       frontend=st.get("frontend"), spec=st.get("spec"), steps=st.get("steps"),
                       step_wall_s=st.get("step_wall_s"), prefix_cache=st.get("prefix_cache"),
                       router=dict(counters=r.get("counters"), backlog=r.get("backlog"), inflight=r.get("inflight"),
                                   arena=r.get("arena"), latency_ms=r.get("latency_ms")),
                       decode=dict(running=dec.get("running"), waiting=dec.get("waiting"), pd=dec.get("pd"),
                                   step_wall_s=dec.get("step_wall_s"), latency_ms=dec.get("latency_ms"),
                                   groups=[(g.get("running"), g.get("queued"), g.get("announced"),
                                            sum(g.get("free_blocks") or []), sum(g.get("pinned_blocks") or []))
                                           for g in dec.get("groups", [])],
                                   retention=dec.get("retention"), gc=dec.get("gc"),
                                   async_handoff=dec.get("async_handoff"), arena_io=dec.get("arena_io"),
                                   # plan 100 (decode rungs): the rung's steps per bucket, switches, placement
                                   **({"decode_rungs": dec["decode_rungs"]} if dec.get("decode_rungs") else {}),
                                   **({"kv_groups": [dict(g.get("kv") or {}, running=g.get("running"),
                                                          queued=g.get("queued"), announced=g.get("announced"),
                                                          retained_tokens=g.get("retained_tokens"))
                                                     for g in dec.get("groups", [])]} if KV_DIAG else {})),
                       prefill={n: dict(pd=pool_stats(st, n).get("pd"), step_wall_s=pool_stats(st, n).get(
                           "step_wall_s"), steps=pool_stats(st, n).get("steps"),
                                        async_export=pool_stats(st, n).get("async_export"),
                                        arena_io=pool_stats(st, n).get("arena_io"),
                                        step_trace=self._new_trace(n, pool_stats(st, n).get("step_trace")),
                                        rank_spread=self._new_trace(n + "/rank", pool_stats(st, n).get(
                                            "rank_spread")),
                                        region_trace=self._new_trace(n + "/region", [
                                            pool_stats(st, n).get("region_trace") or {}]),
                                        profile=pool_stats(st, n).get("profile"),
                                        chunk_wall_s=pool_stats(st, n).get("chunk_wall_s"),
                                        admit_wall_s=pool_stats(st, n).get("admit_wall_s"),
                                        prefix_cache=pool_stats(st, n).get("prefix_cache"),
                                        gc=pool_stats(st, n).get("gc"),
                                        # plan 71's coded tier (None when raw): host_codec_readout reads it here
                                        # (j299's attribution.host_codec was null: the samples did not carry it)
                                        host_codec=pool_stats(st, n).get("host_codec"),
                                        # plan 167 (FLASHNEXT_HOST_RELINK=1 only): host_relink_readout reads it here
                                        **({"relink": pool_stats(st, n)["relink"]}
                                           if pool_stats(st, n).get("relink") is not None else {}),
                                        # Job F: the leader's /proc/vmstat NUMA intervals (its deque keeps 64)
                                        numa_balance=self._new_trace(n + "/numa", pool_stats(st, n).get(
                                            "numa_balance"), key="t"))
                                for n in _prefill_pools_from_state(st)})
            with self.lock:
                self.states.append(row)
            if self.path is not None:
                with open(self.path, "a") as f:
                    f.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")

    def _new_trace(self, pool: str, trace, key: str = "step") -> list:
        """The entries of a per-step list (dicts with `key`: "step", or "t" for the NUMA intervals) not sampled
        before, keyed by `pool`."""
        last = self.trace_step.get(pool, 0)
        new = [e for e in (trace or []) if e.get(key, 0) > last]
        if new:
            self.trace_step[pool] = new[-1][key]
        return new


def device_mem(root: Path = NEURON_SYSFS, pools: list | None = None, categories: bool = True) -> dict | None:
    """The neuron driver's current device memory (sysfs bytes) per logical core and per pool; None without the sysfs
    tree. Read from each counter's `total`: the current bytes neuron/engine/dryrun.HbmPeak samples for
    bench_pd_decode's hbm_phase_gb (`present` read ~4 KB on a core holding 25 GB of tensors and `peak` is the
    driver's lifetime peak: job 224). A logical core (LNC2) sums physical cores 2 (c % 4) and 2 (c % 4) + 1 of device
    c // 4. `pools` ([{name, chips}], /config's): per pool, the max over its chips' logical cores of the total and of
    the tensor bytes, and (with `categories`) the per-category bytes of its fullest core."""
    dirs = sorted(root.glob("neuron*/neuron_core*/stats/memory_usage/device_mem"))
    if not dirs:
        return None

    def num(p: Path) -> int:
        try:
            return int(p.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return 0

    cores: dict[int, dict] = {}
    for d in dirs:
        dev, pc = int(d.parents[3].name[len("neuron"):]), int(d.parents[2].name[len("neuron_core"):])
        row = cores.setdefault(dev * 4 + pc // 2, dict(total=0, tensors=0, cat={}))
        row["total"] += num(d / "total")
        row["tensors"] += num(d / "tensors" / "total")
        if categories:
            for c in d.iterdir():
                if c.is_dir():
                    row["cat"][c.name] = row["cat"].get(c.name, 0) + num(c / "total")

    def gb(x: int) -> float:
        return round(x / 1e9, 3)

    out = dict(cores=len(cores), max_gb=gb(max(r["total"] for r in cores.values())), pools={})
    for p in pools or []:
        mine = {c: cores[c] for ch in p.get("chips") or [] for c in range(4 * ch, 4 * ch + 4) if c in cores}
        if not mine:
            continue
        top = max(mine, key=lambda c: mine[c]["total"])
        out["pools"][p["name"]] = dict(cores=len(mine), max_gb=gb(mine[top]["total"]), core=top,
                                       tensors_max_gb=gb(max(r["tensors"] for r in mine.values())),
                                       min_gb=gb(min(r["total"] for r in mine.values())))
        if categories:
            out["pools"][p["name"]]["categories_gb"] = {k: gb(v) for k, v in sorted(mine[top]["cat"].items()) if v}
    return out


def hbm_window_max(states: list, t0: float | None = None) -> dict:
    """Per pool, the max over the sampler's rows (from unix time t0) of its fullest logical core's device memory."""
    out: dict = {}
    for row in states:
        if t0 is not None and row.get("t", 0) < t0:
            continue
        for name, v in (row.get("hbm") or {}).items():
            out[name] = max(out.get(name, 0.0), v)
    return out


class ProfileTrigger(threading.Thread):
    """Item 6 of the trace (plan 57 job B): once AIPerf's warm-up phase has run `after` s (its client log's "Phase
    warmup ... started"), write the service's profile trigger (pd_runtime.PROFILE_TRIGGER_ENV), unless the profiling
    phase has started: the profile's pool stall stays out of the scored window. Once."""

    def __init__(self, client_log: Path, trigger: Path, after: float, steps: int, pool: str, prof_dir: Path,
                 poll: float = 5.0):
        super().__init__(daemon=True)
        self.client_log, self.trigger, self.after, self.steps = client_log, trigger, after, steps
        self.pool, self.prof_dir, self.poll = pool, prof_dir, poll
        self.stop_ev = threading.Event()
        self.result = dict(after_s=after, steps=steps, pool=pool, warmup_seen_unix=None, fired_unix=None,
                           skipped=None)

    def phases(self) -> tuple:
        try:
            text = self.client_log.read_text(errors="replace")
        except OSError:
            return False, False
        return "Phase warmup (warmup) started" in text, "Phase profiling (profiling) started" in text

    def run(self):
        r = self.result
        while not self.stop_ev.wait(self.poll):
            warm, prof = self.phases()
            if prof:
                r["skipped"] = "the profiling phase started first"
                break
            if warm and r["warmup_seen_unix"] is None:
                r["warmup_seen_unix"] = time.time()
            if r["warmup_seen_unix"] is not None and time.time() - r["warmup_seen_unix"] >= self.after:
                tmp = self.trigger.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(pool=self.pool, steps=self.steps, dir=str(self.prof_dir))))
                os.replace(tmp, self.trigger)
                r["fired_unix"] = time.time()
                log(f"profile trigger written: {self.pool}, {self.steps} steps, "
                    f"{r['fired_unix'] - r['warmup_seen_unix']:.0f} s into the warm-up")
                break
        if r["fired_unix"] is None and r["skipped"] is None:
            r["skipped"] = "the AgentX run ended first"


def export_profiles(prof_dir: Path, deadline: float, workers: int = 4) -> dict:
    """After the service stopped: each rank's NRT system profile (prof_dir/r<rank>) -> its executions (engine.profile.
    export_executions, neuron-explorer) into prof_dir/r<rank>.json beside the rank's launch record, for analyze_rank-
    style attribution offline. Never raises."""
    roots = sorted(p for p in prof_dir.glob("r*") if p.is_dir())
    if not roots:
        return dict(ranks=0)
    try:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.profile import export_executions
    except Exception as e:  # noqa: BLE001
        return dict(ranks=len(roots), error=f"import: {type(e).__name__}: {e}"[:300])

    def one(root: Path):
        if deadline - time.monotonic() < 300:  # an export takes well under that; never start one past it
            return root.name, "skipped: out of time"
        try:
            ex = export_executions(root)
            j = root.with_suffix(".json")
            d = json.loads(j.read_text()) if j.exists() else {}
            d["executions"] = ex
            j.write_text(json.dumps(d, default=str))
            return root.name, len(ex)
        except Exception as e:  # noqa: BLE001
            return root.name, f"{type(e).__name__}: {e}"[:200]

    with ThreadPoolExecutor(workers) as ex_:
        res = dict(ex_.map(one, roots))
    return dict(ranks=len(roots), executions=res)


# ---------------------------------------------------------------------------------------------- service
# Plan 57 Job F: the served state of the assembled items' switches that have no profile or in-module default, set in
# the service's environment before --env K=V (which wins): a late NO-GO flips its entry here or passes --env.
# Plan 71's lossless host tier codec (j290 GO) is the served prefill pools' field (PDPrefillProfile.host_codec).
SERVED_ENV: dict = {}
# Every Job F switch -> its value when the environment leaves it unset (None: the profile's), as summary["switches"]
# records them: async restores (plan 62, --async-restore), the hand-off arenas' size and the RAM guard's reserve
# (Job F: 28 GB / 63 GB). The union pad-row mask (plan 62 (g), j291) is the prefill pool profile's
# (PDPrefillProfile.union_pad_rows).
JOB_F_SWITCHES = dict(FLASHNEXT_PD_ASYNC_RESTORE="0",
                      FLASHNEXT_PD_ARENA_GB=None, FLASHNEXT_HOST_RESERVE_GB=None,
                      # Track A: NUMA per-role CPU split
                      FLASHNEXT_NUMA_SPLIT_ROLES=None,
                      # plan 164: the arenas' / PLE shards' / slab's VMA split (MiB) and the malloc policy's trim
                      # threshold (bytes at exec, or late:bytes after the RAM guard); None: the profile's
                      # (vma_split_mb, malloc_trim_threshold; off unless set)
                      FLASHNEXT_PD_ARENA_SPLIT_MB=None, FLASHNEXT_MALLOC_TRIM_THRESHOLD=None,
                      # plan 114: the native decode retention tries and prefill tiers ("dec,tier"; off unless set)
                      FLASHNEXT_NATIVE_TRIE="0",
                      # plan 121: the prompt slab (None: unset, the profile's prompt_slab) and the pools'
                      # shared-memory ring (off unless set)
                      FLASHNEXT_PROMPT_SLAB=None, FLASHNEXT_SHM_RING="0")
# Job G's decode-batch switch (--decode-batch 16): the profile it serves; summary["switches"]["profile"] records it
B16_PROFILE = "AGENTX_PD16_B16"
B16_V2G_PROFILE = "AGENTX_PD16_B16_V2G"  # --decode-moe v2g: plan 86 stage 2's hook, off by default


SHM_RING_MODULE = "merlin.serving.qwen3_8_flash_next.service.shm_ring"


def shm_ring_gate(env: dict) -> dict | None:
    """Plan 121: when the ranks' environment names ring parts (FLASHNEXT_SHM_RING), build and load the ring's
    library and run a pool of threads through one ring here first (shm_ring.local_test), as native_trie_gate does: a
    bad value or a failed test fails the job before the service starts. A host that cannot build or load the library
    (no compiler, a failed compile or dlopen) is recorded, not failed (the report's "fallback": the reason): every pool
    will run on Gloo. (Past this gate a pool that fails its start-up self-test falls back to Gloo too, recorded in
    ready_info pools.<pool>.pd.shm_ring.)"""
    from .shm_ring import RING_ENV, ring_parts

    v = env.get(RING_ENV, "").strip()
    if not ring_parts({RING_ENV: v}):
        return None
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-m", SHM_RING_MODULE], env=env, capture_output=True, text=True,
                           timeout=900, cwd=str(ROOT))
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"{RING_ENV}={v}: the shm ring's build / test timed out") from e
    tag = "SHM_RING_OK "
    line = next((x for x in p.stdout.splitlines() if x.startswith(tag)), None)
    fb = next((x for x in p.stdout.splitlines() if x.startswith("SHM_RING_FALLBACK ")), None)
    if p.returncode == 0 and line is None and fb is not None:
        rep = dict(value=v, s=round(time.monotonic() - t0, 1), fallback=json.loads(fb.split(" ", 1)[1])["fallback"])
        log(f"shm ring gate: FALLBACK to Gloo for every pool (this host cannot build or load the ring): "
            f"{' '.join(rep['fallback'].split())[:500]}")
        return rep
    if p.returncode != 0 or line is None:
        out = (p.stdout + p.stderr).strip()
        raise RuntimeError(f"{RING_ENV}={v}: the shm ring's build / test failed (exit {p.returncode}):\n{out[-4000:]}")
    rep = dict(value=v, s=round(time.monotonic() - t0, 1), info=json.loads(line[len(tag):]))
    i = rep["info"]
    log(f"shm ring gate passed in {rep['s']} s: {i['path']} ({i['version']}, {'built' if i['built'] else 'cached'}); "
        f"{i['binding']}, {i['world']} threads, {i['payloads']} payloads and {i['agrees']} agrees")
    return rep


NATIVE_TRIE_MODULE = "merlin.serving.qwen3_8_flash_next.service.native_trie"


def native_trie_gate(env: dict) -> dict | None:
    """Plan 114: when the service's environment names native tries (FLASHNEXT_NATIVE_TRIE), build, load and self-test
    them here first, in the job's container with the ranks' environment (the compiler is found as the ranks will
    find it: $CXX, else g++ on PATH), so an ABI or self-test mismatch fails the job before the service starts, not
    after its warm-up. The ranks then load the cached build (and self-test it again). A host that cannot build or load
    a stage's library is recorded, not failed (the report's "fallback": {stage: record}): its ranks will serve the
    exact Python tries or tiers."""
    v = env.get("FLASHNEXT_NATIVE_TRIE", "").strip()
    if v.lower() in ("", "0", "off", "none", "false", "no"):
        return None
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-m", NATIVE_TRIE_MODULE], env=env, capture_output=True, text=True,
                           timeout=900, cwd=str(ROOT))
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"FLASHNEXT_NATIVE_TRIE={v}: the native trie's build / self-test timed out") from e
    line = next((x for x in p.stdout.splitlines() if x.startswith(("NATIVE_TRIE_OK ", "NATIVE_TRIE_FALLBACK "))),
                None)
    if p.returncode != 0 or line is None:
        out = (p.stdout + p.stderr).strip()
        raise RuntimeError(f"FLASHNEXT_NATIVE_TRIE={v}: the native trie's build / self-test failed "
                           f"(exit {p.returncode}):\n{out[-4000:]}")
    rep = dict(value=v, s=round(time.monotonic() - t0, 1), info=json.loads(line.split(" ", 1)[1]))
    i = rep["info"]
    for name, b in (("dec", i if "path" in i else None), ("tier", i.get("tier"))):  # plan 114 stages 1 and 3
        if b is not None:
            log(f"native trie gate ({name}) passed in {rep['s']} s: {b['path']} ({b['version']}, "
                f"{'built' if b['built'] else 'cached'}); self-test {b['self_test']}")
    if i.get("fallback"):  # this host cannot build or load a stage's library: its ranks serve the Python twins
        rep["fallback"] = i["fallback"]
        for name, f in sorted(i["fallback"].items()):
            log(f"native trie gate ({name}): FALLBACK to the Python {'tries' if name == 'dec' else 'tiers'}: "
                f"{' '.join(f['reason'].split())[:500]}")
    return rep


def pool_native(ready_info: dict | None) -> dict:
    """Plan 114: each pool's native stage after its ranks' start-up load, from its ready info: "<stage>:native", or
    "<stage>:py" (the host could not build or load the library: the Python fallback); None: no native stage."""
    out = {}
    for k, v in ((ready_info or {}).get("pools") or {}).items():
        pd = v.get("pd") or {}
        x = pd.get("native_trie") or pd.get("native_tier")
        out[k] = None if x is None else f"{x['stages']}:{x.get('backend', 'native')}"
    return out


def state_fresh_s(env) -> float:
    """The wait before a /state that must hold every pool's statistics as of now (Smoke.settle, the AgentX phase's end
    counters): a leader's next emit (its pool's FLASHNEXT_PD_STATS_PERIOD_S in the service's environment `env`, plan
    116; replica.STATS_PERIOD_S = 0.5 s by default), the router's push (0.5 s) and 0.5 s of margin: STATE_FRESH_S at
    the default period, 3 s at "0.5,2"."""
    from .protocol import stats_period_s
    from .replica import STATS_PERIOD_S

    p = max(stats_period_s(r, STATS_PERIOD_S, env) for r in ("prefill", "decode"))
    return max(STATE_FRESH_S, round(p + STATE_FRESH_S - STATS_PERIOD_S, 3))


class Service:
    def __init__(self, a, out: Path):
        self.a, self.out = a, out
        self.port = a.port or _free_port()
        self.client = Client("127.0.0.1", self.port)
        self.proc = None
        self.native_trie = None
        self.fresh_s = STATE_FRESH_S  # launch(): state_fresh_s of the service's environment

    def launch(self) -> None:
        a = self.a
        (self.out / "service").mkdir(parents=True, exist_ok=True)
        from .profiles import PROFILES, env_value, profile_env

        env = dict(os.environ, FLASHNEXT_PD_DEBUG="1", FLASHNEXT_MTP_ACCEPT=a.accept_mode,
                   FLASHNEXT_MTP_AL_TABLE=json.dumps(AL_TABLE), FLASHNEXT_PD_MTP_SELFTEST=a.mtp_selftest)
        # the hand-off switches given on the command line override the profile's (profiles.RANK_ENV: the service
        # exports those to its ranks itself)
        for k, v in (("FLASHNEXT_PD_ASYNC_HANDOFF", a.async_handoff), ("FLASHNEXT_PD_ANNOUNCE", a.announce),
                     ("FLASHNEXT_PD_GC_SYNC", a.gc_sync), ("FLASHNEXT_PD_ASYNC_RESTORE", a.async_restore)):
            if v is not None:
                env[k] = env_value(v)
        if a.profile_after > 0:
            env["FLASHNEXT_PD_PROFILE_TRIGGER"] = str(self.out / "service" / "profile_trigger.json")
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for k, v in SERVED_ENV.items():
            env.setdefault(k, v)  # the job's own environment and --env still win
        for kv in a.env:
            k, _, v = kv.partition("=")
            env[k] = v
        prof = PROFILES.get(a.profile)
        ranks = profile_env(prof, env)  # what the service's ranks see: this environment, then the profile's switches
        self.switches = dict({k: ranks.get(k, d) for k, d in JOB_F_SWITCHES.items()}, profile=a.profile)
        log(f"switches: {json.dumps(self.switches)}")
        self.shm_ring = shm_ring_gate(ranks)
        self.native_trie = native_trie_gate(ranks)
        self.fresh_s = state_fresh_s(ranks)  # plan 116: the leaders' statistics period sets how old /state may be
        if self.fresh_s != STATE_FRESH_S:
            log(f"state freshness wait {self.fresh_s} s (FLASHNEXT_PD_STATS_PERIOD_S "
                f"{ranks.get('FLASHNEXT_PD_STATS_PERIOD_S')!r})")
        cmd = [sys.executable, "-m", a.service_module, "--profile", a.profile, "--host", "127.0.0.1", "--port",
               str(self.port), "--log-dir", str(self.out / "service")]
        write(self.out / "launch.json", dict(command=cmd, env={k: env[k] for k in sorted(env) if k.startswith(
            ("FLASHNEXT_", "NEURON_RT_VISIBLE", "QWEN_"))}, profile_rank_env=prof.rank_env() if hasattr(
                prof, "rank_env") else {}, started_unix=time.time()))
        self.log = (self.out / "service.log").open("w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
                                     env=env, cwd=str(ROOT))
        log(f"service launched: pid {self.proc.pid}, port {self.port}")

    def wait_ready(self, timeout: float) -> float:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"service exited {self.proc.returncode} before ready; see service.log")
            try:
                st, h = self.client.get("/health", timeout=10)
                if st == 200 and isinstance(h, dict) and h.get("ready") is True:
                    return time.monotonic() - t0
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(2.0)
        raise TimeoutError(f"service not ready in {timeout:.0f} s")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> dict:
        if self.proc is None:
            return {}
        out = dict(returncode_before_stop=self.proc.poll())
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=30)
                out["killed"] = True
        out["returncode"] = self.proc.returncode
        self.log.close()
        return out


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------------------------- smoke suites
class Smoke:
    def __init__(self, a, svc: Service, tok: Tok, out: Path, groups: int, pools: int):
        self.a, self.svc, self.cli, self.tok, self.out = a, svc, svc.client, tok, out
        self.fresh_s = svc.fresh_s  # settle(): the wait for the leaders' statistics (state_fresh_s)
        self.G, self.P = groups, pools
        self.n = 0

    def rid(self, tag: str) -> str:
        self.n += 1
        return f"pd16-{tag}-{self.n}"

    def settle(self) -> dict:
        """Wait until the router holds no request, then a fresh /state."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            st = self.cli.state()
            if not st.get("active_requests") and not router_stats(st).get("inflight"):
                break
            time.sleep(0.5)
        time.sleep(self.fresh_s)
        return self.cli.state()

    def pool_of(self, g: int) -> int:
        return g % self.P

    # -------------------------------------------------------------- S-P2 / S-P3
    def teacher_forced(self, name: str, o: dict, g: int) -> dict:
        want, prompt = o["want"], o["prompt"]
        got, src, restarts, rids, i = [None] * len(want), [None] * len(want), 0, [], 0
        while i < len(want):
            rid = self.rid(f"tf-{name}-g{g}")
            rids.append(rid)
            base = i
            res = self.cli.generate(rid, prompt + want[:i], len(want) - i,
                                    pd=dict(pool=self.pool_of(g), chip=g, accept="real"),
                                    stop_unless=lambda j, t, b=base: t == want[b + j])
            toks = res["tokens"]
            if not toks:
                raise RuntimeError(f"{rid}: no tokens ({res['reason']})")
            for j, t in enumerate(toks):
                got[i + j], src[i + j] = t, ("prefill" if j == 0 else "decode")
            i += len(toks)
            if res["dropped"]:
                restarts += 1
            elif len(toks) < len(want) - base:
                raise RuntimeError(f"{rid}: {len(toks)} tokens, finish {res['reason']}")
        return dict(got=got, src=src, restarts=restarts, rids=rids)

    def s_oracle(self) -> dict:
        oracle, control = load_oracle(self.a.oracle_dir), load_control(self.a.control)
        jobs = [(name, g) for g in range(self.G) for name in ORACLE_NAMES]
        with ThreadPoolExecutor(max_workers=min(len(jobs), self.a.workers)) as ex:
            res = dict(zip(jobs, ex.map(lambda ng: self.teacher_forced(ng[0], oracle[ng[0]], ng[1]), jobs)))
        st = self.settle()
        dd = debug_done(st)
        by_group, out = {}, dict(groups={})
        for g in range(self.G):
            rows = []
            for name in ORACLE_NAMES:
                o, r = oracle[name], res[(name, g)]
                for i, (w, m) in enumerate(zip(o["want"], o["margins"])):
                    cg = control["rows"].get((name, i))
                    rows.append(dict(name=name, i=i, want=w, got=r["got"][i], margin=m, src=r["src"][i],
                                     control_got=cg[0] if cg else None, control_margin=cg[1] if cg else None))
            by_group[g] = rows
            placed = [dd[x] for name in ORACLE_NAMES for x in res[(name, g)]["rids"]
                      if x in dd and dd[x].get("group_d") is not None]
            s3, s2 = grade_oracle(rows), grade_control(rows)
            out["groups"][g] = dict(
                s3=s3, s2=s2, restarts=sum(res[(n, g)]["restarts"] for n in ORACLE_NAMES),
                decode_graded=sum(x["src"] == "decode" for x in rows),
                prefill_graded=sum(x["src"] == "prefill" for x in rows),
                misses=[dict(name=x["name"], i=x["i"], want=x["want"], got=x["got"], oracle_margin=x["margin"],
                             control_got=x["control_got"], control_margin=x["control_margin"], src=x["src"])
                        for x in rows if x["got"] != x["want"]][:24],
                placement_ok=all(p["group_d"] == g and p["pool"] == f"prefill{self.pool_of(g)}" for p in placed),
                placed=len(placed))
        out["cross_group"] = cross_group(by_group)
        out["cross_group_high_control_margin"] = sum(
            1 for x in out["cross_group"] if (x["control_margin"] or 0) >= CONTROL_LOW)
        out["s3_passed"] = all(v["s3"]["passed"] for v in out["groups"].values())
        out["s2_passed"] = all(v["s2"]["passed"] for v in out["groups"].values())
        out["y1_equal_all"] = all(v["s2"]["y1_equal"] for v in out["groups"].values())
        out["placement_ok"] = all(v["placement_ok"] for v in out["groups"].values())
        out["control"] = control["source"]
        return out

    # -------------------------------------------------------------- passkeys
    def s_passkey(self) -> dict:
        control = load_control(self.a.control).get("passkey") or {}
        ctxs = self.a.passkey_ctx
        jobs = [(g, ctxs[0] if g < max(1, self.G // 2) else ctxs[-1]) for g in range(self.G)]
        prompts = {c: passkey_prompt(self.tok, c) for c in set(ctxs)}

        def one(job):
            g, c = job
            return self.cli.generate(self.rid(f"pk{c}-g{g}"), prompts[c], self.a.passkey_tokens, ignore_eos=False,
                                     pd=dict(pool=self.pool_of(g), chip=g, accept="real"))

        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            res = list(ex.map(one, jobs))
        out = dict(groups={}, tokens=self.a.passkey_tokens)
        for (g, c), r in zip(jobs, res):
            text = self.tok.decode(r["tokens"])
            row = dict(ctx=c, prompt=len(prompts[c]), found=PASSKEY in text, text=text[-200:], n=len(r["tokens"]),
                       reason=r["reason"], ttft_s=round(r["ttft_s"] or 0, 2))
            if control.get("ctx") == c and control.get("ids"):
                ref = control["ids"]
                k = first_divergence(r["tokens"], ref)
                row["vs_control"] = dict(compared=min(len(ref), len(r["tokens"])), first_divergence=k,
                                         control_margin_there=None if k is None else control["margins"][k],
                                         ok=k is None or control["margins"][k] < CONTROL_LOW)
            out["groups"][g] = row
        out["passed"] = all(v["found"] for v in out["groups"].values())
        out["vs_control_ok"] = all(v.get("vs_control", {}).get("ok", True) for v in out["groups"].values())
        return out

    # -------------------------------------------------------------- S-P4
    def s_multiturn(self) -> dict:
        n_out, out = self.a.turn_tokens, dict(sessions=[])
        self.mt_turn1 = []  # each session's turn 1 and placements, for turn1_margins (read nowhere else)
        sessions = [(0, 1 % self.G, 2 % self.G, 0)]
        if self.G >= 6:
            sessions.append((4, 5, 6, 1 % self.P))
        for si, (g1, g2, g3, p1) in enumerate(sessions):
            p2 = (p1 + 1) % self.P
            base = self.tok.encode(f" Session {si} of the P/D smoke. ") + passkey_prompt(self.tok, self.a.turn_ctx,
                                                                                         key=f"{7310 + si}")
            u = [self.tok.encode(f" Turn {t}: continue, and repeat the pass key.") for t in (2, 3)]
            rows, prompt = [], base
            for t, (g, p) in enumerate([(g1, p1), (g1, p1), (g2, p2)]):
                if t:
                    prompt = prompt + rows[-1]["tokens"] + u[t - 1]
                rid = self.rid(f"mt{si}-t{t + 1}")
                r = self.cli.generate(rid, prompt, n_out, pd=dict(pool=p, chip=g, accept="real"))
                rows.append(dict(rid=rid, group=g, pool=p, prompt=len(prompt), tokens=r["tokens"]))
                self.settle()
            rid = self.rid(f"mt{si}-single")
            single = self.cli.generate(rid, prompt, n_out, pd=dict(pool=p1, chip=g3, accept="real"))
            dd = debug_done(self.settle())
            info = [dd.get(x["rid"], {}) for x in rows] + [dd.get(rid, {})]
            k = first_divergence(rows[-1]["tokens"], single["tokens"])
            s = dict(groups=[g1, g1, g2, g3], pools=[p1, p1, p2, p1],
                     c_d=[i.get("c_d") for i in info], cached=[i.get("cached") for i in info],
                     prompt=[x["prompt"] for x in rows] + [len(prompt)],
                     turn2_retention=(info[1].get("c_d") or 0) > 0,
                     turn2_prefill_hit=(info[1].get("cached") or 0) > 0,
                     turn3_cold_decode=info[2].get("c_d") == 0,
                     turn3_vs_single_equal=k is None and len(rows[-1]["tokens"]) == len(single["tokens"]),
                     first_divergence=k, end_of_turn=sp4_end_of_turn(rows[-1]["tokens"], single["tokens"], k))
            first = dict(turn3=rows[-1]["tokens"], single=single["tokens"])
            sides = dict(turn3=dict(pool=p2, chip=g2), single=dict(pool=p1, chip=g3))
            s["digests"] = {name: digest(t) for name, t in first.items()}
            if KV_DIAG:  # every turn's output ids, and the turn-3 / single-shot prompt (turns 1-2: its prefixes)
                s["token_ids"] = dict(turn1=list(rows[0]["tokens"]), turn2=list(rows[1]["tokens"]),
                                      turn3=list(rows[2]["tokens"]), single=list(single["tokens"]), prompt=list(prompt))
            reps, pairs = self.turn_repeats(si, prompt, n_out, sides, first)
            s["repeats"] = reps
            s["repeats_equal"] = all(r["equal"] for r in reps)
            s["self_consistent"] = {name: all(r[name]["vs_first"] is None for r in reps) for name in sides}
            # the divergence the probe reads: the original pair's, else the first repeat pair's that differs
            kd = src = a = b = None
            for src_i, (a_i, b_i) in [("original", (first["turn3"], first["single"]))] + [
                    (f"repeat {i + 1}", x) for i, x in enumerate(pairs)]:
                kd = pair_divergence(a_i, b_i)
                if kd is not None:
                    src, a, b = src_i, a_i, b_i
                    break
            s["at_divergence"] = None if kd is None else dict(
                k=kd, source=src, prefix_digest=digest(a[:kd]), turn3_digest=digest(a), single_digest=digest(b),
                turn3=a[max(0, kd - 2):kd + 4], single=b[max(0, kd - 2):kd + 4], window_from=max(0, kd - 2))
            s["margin_probe"] = None
            if kd is not None and self.a.margin_steps > 0:
                s["margin_probe"] = self.margin_probe(si, prompt, kd, sides, dict(turn3=a, single=b))
            out["sessions"].append(s)
            self.mt_turn1.append(dict(session=si, prompt=list(base), tokens=list(rows[0]["tokens"]),
                                      sides=dict(turn1=dict(pool=p1, chip=g1), **sides)))
        out["mechanics_ok"] = all(s["turn2_retention"] and s["turn2_prefill_hit"] and s["turn3_cold_decode"]
                                  for s in out["sessions"])
        out["outputs_equal"] = all(s["turn3_vs_single_equal"] for s in out["sessions"])
        # the flag's measure: positions after the first end-of-turn of either side are excluded (report only)
        out["outputs_equal_in_turn"] = all(s["turn3_vs_single_equal"] or s["end_of_turn"]["divergence_after_end"]
                                           for s in out["sessions"])
        out["end_of_turn_agreement"] = all(s["end_of_turn"]["equal"] for s in out["sessions"])
        out["repeats_equal"] = all(s["repeats_equal"] for s in out["sessions"])
        out["probes"] = [dict(session=i, k=s["margin_probe"]["k"], source=s["at_divergence"]["source"],
                              **{n: {x: s["margin_probe"][n][x] for x in ("top1", "top2", "margin", "near_tie")}
                                 for n in ("turn3", "single")})
                         for i, s in enumerate(out["sessions"]) if s["margin_probe"]]
        return out

    def turn_repeats(self, si: int, prompt: list, n_out: int, sides: dict, first: dict) -> tuple[list, list]:
        """S-P4's pair (turn 3 on its pool and group; the single-shot on turn 1's pool and a third group) run again
        --turn-repeats times with the same prompt and placement. The prefix cache and decode retention hold the
        earlier runs, so a repeat's cached / c_d differ from the original's (recorded per side). Per repeat: the
        pair's own divergence and each side's divergence from its original (None: equal), digests, cached, c_d."""
        reps, pairs = [], []
        for r in range(self.a.turn_repeats):
            got, rids = {}, {}
            for name, v in sides.items():
                rids[name] = self.rid(f"mt{si}-r{r + 1}-{name}")
                got[name] = self.cli.generate(rids[name], prompt, n_out,
                                              pd=dict(pool=v["pool"], chip=v["chip"], accept="real"))["tokens"]
                self.settle()
            dd = debug_done(self.cli.state())
            kd = pair_divergence(got["turn3"], got["single"])
            reps.append(dict(equal=kd is None, first_divergence=kd,
                             **{name: dict(digest=digest(t), vs_first=pair_divergence(t, first[name]),
                                           cached=dd.get(rids[name], {}).get("cached"),
                                           c_d=dd.get(rids[name], {}).get("c_d"),
                                           **({"tokens": list(t)} if KV_DIAG else {}))
                                for name, t in got.items()}))
            pairs.append((got["turn3"], got["single"]))
        return reps, pairs

    def margin_probe(self, si: int, prompt: list, k: int, sides: dict, toks: dict) -> dict:
        """Each side's top-1 / top-2 logit margin at output position k (probe_margin): teacher-forced requests of
        prompt + the common tokens [:k], one output token each (the prefill head's y1 on the side's pool, as
        decode_pd.oracle_margins reads the prefill path), greedy for top-1, then sampled with top_k 2 at the
        bisection's temperatures and one fixed seed (margin_seed). Both sides run at once."""
        seed, ell = margin_seed()
        pre = prompt + toks["turn3"][:k]

        def side(name: str, pool: int, chip: int) -> dict:
            n = [0]

            def one(**knobs):
                n[0] += 1
                r = self.cli.generate(f"pd16-mt{si}-mp-{name}-{n[0]}", pre, 1,
                                      pd=dict(pool=pool, chip=chip, accept="real", **knobs))
                return (r["tokens"] or [None])[0]

            res = probe_margin(one, lambda T: one(sample=[T, 2, 1.0], seed=seed), ell, steps=self.a.margin_steps)
            gen = toks[name][k] if k < len(toks[name]) else None
            return dict(res, generated=gen, generated_is_top1=gen == res["top1"], requests=n[0])

        with ThreadPoolExecutor(len(sides)) as ex:
            futs = {name: ex.submit(side, name, v["pool"], v["chip"]) for name, v in sides.items()}
            res = {name: f.result() for name, f in futs.items()}
        self.settle()
        return dict(k=k, seed=seed, logit_u=round(ell, 6), **res)

    def turn1_margins(self, spec: dict) -> dict:
        """FLASHNEXT_PD_TURN1_MARGINS (report only; run after the last suite): the top-1 / top-2 logit margin at turn-1
        output positions of every multiturn session, by probe_margin as margin_probe reads one (teacher-forced
        requests of turn 1's prompt + its output [:k], one output token each: the prefill head's y1; greedy, then
        top_k 2 draws at the bisection's temperatures with margin_seed's seed), once on each prefill pool of the
        session's placements: turn 1's (side turn1) and S-P4's turn 3's (turn3). The single-shot's pool is turn 1's,
        and a one-token request's y1 never reaches the decode group that pd.chip pins, so a side on a pool already
        probed is not probed again; aliases names the side measured for it (j785 prefilled turn 1, the single-shot
        and its S-P4 probe on one chip: prefill0 chip 1, prefill1 chip 7). spec["all"]: every turn-1 position with
        the screening bracket [MARGIN_LO, CLEAR] (a clear position, m > CLEAR, costs 2 requests); spec["full"]
        positions: S-P4's bracket [MARGIN_LO, MARGIN_HI]. One thread per session and pool. Each row: the in-turn
        token at k (generated), whether the probe's top-1 is it, and probe_margin's fields."""
        recorded = getattr(self, "mt_turn1", None) or []
        if not recorded:
            return dict(skipped="the multiturn suite recorded no turn 1")
        seed, ell = margin_seed()
        full = set(spec["full"])

        def run(s: dict, side: str, pool: int, chip: int, ks: list) -> tuple[list, int]:
            n, rows = [0], []
            for k in ks:
                pre = s["prompt"] + s["tokens"][:k]

                def one(pre=pre, **knobs):
                    n[0] += 1
                    r = self.cli.generate(f"pd16-mt{s['session']}-t1m-{side}-{n[0]}", pre, 1,
                                          pd=dict(pool=pool, chip=chip, accept="real", **knobs))
                    return (r["tokens"] or [None])[0]

                hi = MARGIN_HI if k in full else CLEAR
                n0 = n[0]
                res = probe_margin(one, lambda T: one(sample=[T, 2, 1.0], seed=seed), ell, hi=hi,
                                   steps=self.a.margin_steps)
                gen = s["tokens"][k]
                rows.append(dict(k=k, bracket_hi=hi, generated=gen, generated_is_top1=gen == res["top1"],
                                 requests=n[0] - n0, **res))
            return rows, n[0]

        jobs, aliases = [], []
        for i, s in enumerate(recorded):
            n_tok = len(s["tokens"])
            ks = sorted(set(range(n_tok) if spec["all"] else ()) | {k for k in full if k < n_tok})
            probed, alias = {}, {}  # prefill pool -> the side probed there; side -> the side measured for it
            for side, v in s["sides"].items():
                if v["pool"] in probed:
                    alias[side] = probed[v["pool"]]
                    continue
                probed[v["pool"]] = side
                jobs.append((i, side, v["pool"], v["chip"], ks))
            aliases.append(alias)
        with ThreadPoolExecutor(len(jobs)) as ex:
            futs = [ex.submit(run, recorded[i], side, pool, chip, ks) for i, side, pool, chip, ks in jobs]
            got = [f.result() for f in futs]
        self.settle()
        out = dict(spec=spec, seed=seed, logit_u=round(ell, 6), steps=self.a.margin_steps,
                   brackets=dict(screen=[MARGIN_LO, CLEAR], full=[MARGIN_LO, MARGIN_HI]), sessions=[], near_ties=[],
                   requests=sum(c for _, c in got), probed=sum(len(r) for r, _ in got))
        for s, alias in zip(recorded, aliases):
            out["sessions"].append(dict(session=s["session"], placements=s["sides"], aliases=alias,
                                        prompt=len(s["prompt"]), turn1_digest=digest(s["tokens"]),
                                        turn1=list(s["tokens"]), sides={}))
        for (i, side, *_), (rows, _) in zip(jobs, got):
            s = recorded[i]
            out["sessions"][i]["sides"][side] = rows
            for r in rows:
                if r["near_tie"] is not False:  # m <= CLEAR, or a bracket that straddles it
                    out["near_ties"].append(dict(session=s["session"], side=side, k=r["k"], generated=r["generated"],
                                                 top1=r["top1"], top2=r["top2"], margin=r["margin"],
                                                 margin_lo=r["margin_lo"], margin_hi=r["margin_hi"]))
        return out

    # -------------------------------------------------------------- S-P5
    def al_prompts(self) -> list:
        """Plan 51's natural control (bench_pd_decode.CODING: 6 thinking-on coding questions, rendered by the
        checkpoint's chat template as the frontend does; plan 51 measured sampled AL_2 1.96-2.16), 4 per group."""
        from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_pd_decode import CODING

        if self.tok.fake:
            coding = [self.tok.encode(q) for q in CODING]
        else:
            from transformers import AutoTokenizer

            hf = AutoTokenizer.from_pretrained(self.a.model_dir)
            coding = []
            for q in CODING:
                ids = hf.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                             tokenize=True)
                if isinstance(ids, dict) or hasattr(ids, "keys"):
                    ids = ids["input_ids"]
                ids = list(ids)
                coding.append([int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)])
        return [coding[i % len(coding)] for i in range(4 * self.G)]

    def s_al(self) -> dict:
        """Two phases on the same 4-per-group prompts (sampled as AgentX): real (exact acceptance, the debug knob:
        plan 51's natural AL, reported per group, not gating) then synthetic (no accept knob: the pool's frozen
        acceptance, as the measure serves AgentX). The synthetic AL must be the target +- tol on every decode group and
        in aggregate (lead, after j217): what the scorer's /state spec check needs, per chip."""
        prompts = self.al_prompts()
        out = {}
        for phase in ("real", "synthetic"):
            st0 = self.settle()

            def one(i, phase=phase):
                g = i % self.G
                pd = dict(pool=self.pool_of(g), chip=g, sample=SAMP, seed=5700 + i + (0 if phase == "real" else 97))
                if phase == "real":
                    pd["accept"] = "real"
                return self.cli.generate(self.rid(f"al-{phase}-g{g}"), prompts[i], self.a.al_tokens, pd=pd)

            with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
                res = list(ex.map(one, range(len(prompts))))
            st1 = self.settle()
            s0, s1 = st0.get("spec") or {}, st1.get("spec") or {}
            d = {k: (s1.get(k) or 0) - (s0.get(k) or 0) for k in ("verify_steps", "committed_tokens", "drafted_tokens")}
            al = d["committed_tokens"] / d["verify_steps"] if d["verify_steps"] else None
            groups = al_per_group(pool_stats(st0, "decode"), pool_stats(st1, "decode"), real=phase == "real")
            log(f"S-P5 {phase} AL {None if al is None else round(al, 4)}; per decode group: "
                + ", ".join(f"g{g} {v['al']}" for g, v in sorted(groups.items())))
            out[phase] = dict(requests=len(res), tokens=sum(len(r["tokens"]) for r in res), spec_delta=d,
                              accept_mode=s1.get("accept_mode"), al=None if al is None else round(al, 4),
                              groups=groups)
        lo, hi = band = tuple(self.a.al_band)
        r = out["real"]  # S-P5a: the aggregate in plan 51's real-AL band, every group >= its lower edge
        r.update(band=band, in_band=r["al"] is not None and lo <= r["al"] <= hi,
                 groups_ok=len(r["groups"]) == self.G and all(v["al"] is not None and v["al"] >= lo
                                                              for v in r["groups"].values()))
        tgt, tol = self.a.al_target, self.a.al_tol
        sy = out["synthetic"]  # S-P5b: the frozen AL on every group and in aggregate, from synthetic verifies

        def ok(v):
            return v is not None and abs(v / tgt - 1) <= tol

        sy.update(target=tgt, tol=tol, aggregate_ok=ok(sy["al"]),
                  groups_ok=len(sy["groups"]) == self.G and all(ok(v["al"]) for v in sy["groups"].values()),
                  synthetic_ran=all(v["verify_steps"] > v["real_verify_steps"] for v in sy["groups"].values()))
        p5a = r["in_band"] and r["groups_ok"]
        p5b = (sy["accept_mode"] == "synthetic" and sy["aggregate_ok"] and sy["groups_ok"] and sy["synthetic_ran"]
               and sy["spec_delta"]["drafted_tokens"] > 0)
        return dict(real=r, synthetic=sy, al=sy["al"], al_real=r["al"], groups=sy["groups"],
                    accept_mode=sy["accept_mode"], p5a_passed=p5a, p5b_passed=p5b, passed=p5a and p5b)

    # -------------------------------------------------------------- S-P6
    def s_isolation(self) -> dict:
        n, shared = self.a.iso_n, self.a.iso_shared
        prefix = self.tok.encode(" Shared context of the isolation probe.") + filler_prompt(self.tok, shared)
        prefix = prefix[:shared]
        st0 = self.settle()
        # 2 tokens: a one-token primer would end at the prefill (early finish) and leave decode retention cold
        primer = self.cli.generate(self.rid("iso-primer"), prefix + self.tok.encode(" Ready?"), 2,
                                   pd=dict(accept="real"))
        self.settle()
        keys = [f"{31000 + 977 * k}" for k in range(n)]
        rids = [self.rid(f"iso-{k}") for k in range(n)]

        def one(k):
            q = self.tok.encode(f" Conversation {k}: my own pass key is {keys[k]}. What is my own pass key? It is")
            return self.cli.generate(rids[k], prefix + q, self.a.iso_tokens, ignore_eos=False, pd=dict(accept="real"))

        with ThreadPoolExecutor(max_workers=n) as ex:
            res = list(ex.map(one, range(n)))
        st1 = self.settle()
        dd = debug_done(st1)
        rows = []
        for k, (rid, r) in enumerate(zip(rids, res)):
            i = dd.get(rid, {})
            text = self.tok.decode(r["tokens"])
            rows.append(dict(cached=i.get("cached"), c_d=i.get("c_d"), c1=i.get("c1"), pool=i.get("pool"),
                             group=i.get("group_d"), own_key=keys[k] in text,
                             other_key=any(x in text for j, x in enumerate(keys) if j != k), text=text[-120:]))
        reuse = sum(min(x["cached"] or 0, shared) for x in rows) / (shared * n)
        dec_delta = [x["c1"] - x["c_d"] for x in rows if x["c1"] is not None and x["c_d"] is not None]
        return dict(conversations=n, shared=shared, primer_tokens=len(primer["tokens"]),
                    prefill_reuse=round(reuse, 4), reuse_ok=reuse >= 0.90,
                    decode_c_d_hits=sum((x["c_d"] or 0) > 0 for x in rows),
                    decode_delta_tokens=dict(max=max(dec_delta, default=None), min=min(dec_delta, default=None)),
                    own_key=sum(x["own_key"] for x in rows), other_key=sum(x["other_key"] for x in rows),
                    pools=sorted({x["pool"] for x in rows if x["pool"]}), rows=rows,
                    router_delta=state_delta(router_stats(st0).get("counters", {}),
                                             router_stats(st1).get("counters", {})),
                    all_own_key=all(x["own_key"] for x in rows),
                    passed=reuse >= 0.90 and not any(x["other_key"] for x in rows))  # own key: reported (lead, j217)

    # -------------------------------------------------------------- S-P1
    def s_records(self) -> dict:
        st = self.settle()
        r, dec = router_stats(st), pool_stats(st, "decode")
        arena = r.get("arena") or {}
        io = dec.get("arena_io") or {}
        out = dict(router_inflight=r.get("inflight"), backlog=r.get("backlog"),
                   arena_used_units=arena.get("used_units"), arena_live_extents=arena.get("live_extents"),
                   arena_peak_units=arena.get("peak_units"),
                   exports=(r.get("counters") or {}).get("exports"), imports=(r.get("counters") or {}).get("imports"),
                   cancels=(r.get("counters") or {}).get("cancels"),
                   decode_rank0_checked=io.get("checked"), decode_rank0_imports=io.get("imports"),
                   service_alive=self.svc.alive())
        out["passed"] = (out["service_alive"] and not out["router_inflight"] and not out["backlog"]
                         and not out["arena_used_units"] and not out["arena_live_extents"]
                         and (out["decode_rank0_checked"] or 0) > 0)
        return out


# ---------------------------------------------------------------------------------------------- AgentX phase
def agentx_phase(a, svc: Service, sampler: Sampler, out: Path, deadline: float) -> dict:
    sys.path.insert(0, str(EVAL))
    import agentx_bench  # the shared evaluator's harness driver (read-only use)
    import contract as C

    m = dict(C.AGENTX_MEASUREMENT, concurrency=a.concurrency, benchmark_duration_s=a.duration)
    d = out / "agentx_run"
    d.mkdir(parents=True, exist_ok=True)
    budget = deadline - time.monotonic() - a.stop_margin
    if budget < a.duration + 600:
        return dict(skipped=f"{budget:.0f} s left of the job, need >= {a.duration + 600} s")
    st0 = svc.client.state()
    sampler.client = svc.client
    t0 = time.time()
    trig = None
    if a.profile_after > 0:
        trig = ProfileTrigger(d / "client.log", out / "service" / "profile_trigger.json", a.profile_after,
                              a.profile_steps, a.profile_pool, out / "service" / f"profile_{a.profile_pool}")
        trig.start()
    kw = {}
    if a.agentx_mock:  # CPU tests: the evaluator's mock_agentx stand-in, no corpus check
        def argv(base, mm, model, tokenizer, odir):
            return [sys.executable, str(EVAL / "mock_agentx.py"), "profile", "--url", base, "--model", model,
                    "--tokenizer", tokenizer, "--concurrency", str(mm["concurrency"]), "--benchmark-duration",
                    str(mm["benchmark_duration_s"]), "--output-artifact-dir", str(odir), "--public-dataset",
                    mm["public_dataset"], "--random-seed", str(mm["random_seed"]), "--num-dataset-entries",
                    str(mm["num_dataset_entries"]), "--benchmark-grace-period", str(mm["benchmark_grace_period_s"]),
                    "--mock-seconds", str(a.agentx_mock)]
        kw = dict(argv=argv, corpus_check=lambda mm: {})
    try:
        metrics = agentx_bench.run(f"http://127.0.0.1:{svc.port}", m, a.model_name, a.model_dir, d, budget,
                                   a.chips, **kw)
        err = None
    except Exception as e:  # noqa: BLE001 - recorded; the service-side numbers below still stand
        metrics, err = None, f"{type(e).__name__}: {e}"
        traceback.print_exc()
    if trig is not None:
        trig.stop_ev.set()
        trig.join(timeout=30)
    sampler.client = None
    time.sleep(svc.fresh_s)
    st1 = svc.client.state()
    s0, s1 = st0.get("spec") or {}, st1.get("spec") or {}
    spec = {k: (s1.get(k) or 0) - (s0.get(k) or 0) for k in ("verify_steps", "committed_tokens", "drafted_tokens")}
    res = dict(measurement={k: m[k] for k in ("concurrency", "benchmark_duration_s", "public_dataset",
                                              "num_dataset_entries", "random_seed")},
               started_unix=t0, wall_s=round(time.time() - t0, 1), error=err, metrics=metrics, spec_delta=spec,
               al=round(spec["committed_tokens"] / spec["verify_steps"], 4) if spec["verify_steps"] else None,
               al_groups=al_per_group(pool_stats(st0, "decode"), pool_stats(st1, "decode"), real=False),
               accept_mode=s1.get("accept_mode"), state_after=st1, state_before=st0,
               profile_trigger=trig.result if trig is not None else None,
               profile={n: pool_stats(st1, n).get("profile") for n in _prefill_pools_from_state(st1)})
    per = ", ".join(f"g{g} {v['al']} (real verifies {v['real_verify_steps']})"
                    for g, v in sorted(res["al_groups"].items()))
    log(f"AgentX AL {res['al']} (accept {res['accept_mode']}); per decode group: {per}")
    return res


def numa_summary(st: dict) -> dict:
    """The service's NUMA placement at ready (numa_place): the supervisor's plan and arena prefault (router stats
    `numa`) and per pool its ranks' nodes, allowed CPUs, memory policies and placement errors (ready info `numa`)."""
    rep = (st.get("replicas") or [{}])[0]
    ready = (rep.get("ready") or {}).get("pools") or {}
    router = ((rep.get("stats") or {}).get("router") or rep.get("router") or {}).get("numa")
    pools = {}
    for name, info in ready.items():
        nm = (info or {}).get("numa") or {}
        nodes = [n for n in nm.get("node") or [] if n is not None]
        pools[name] = dict(ranks=len(nm.get("node") or []), nodes=sorted(set(nodes)), cpus=nm.get("cpus"),
                           policy=nm.get("policy"), errors=nm.get("errors"))
    return dict(plan=router, pools=pools)


def attribution(states: list, chips: int) -> dict:
    """Service-side rates over the AgentX window from the /state samples (independent of the harness exports)."""
    if len(states) < 2:
        return {}
    a, b = states[0], states[-1]
    dt = b["t"] - a["t"]
    fa, fb = a.get("frontend") or {}, b.get("frontend") or {}
    gen = (fb.get("generation_tokens") or 0) - (fa.get("generation_tokens") or 0)
    pro = (fb.get("prompt_tokens") or 0) - (fa.get("prompt_tokens") or 0)
    out = dict(window_s=round(dt, 1), generation_tps=round(gen / dt, 1), prompt_tps=round(pro / dt, 1),
               total_tps_per_chip=round((gen + pro) / dt / chips, 1))
    occ = [s["decode"]["running"] for s in states if s.get("decode", {}).get("running") is not None]
    if occ:
        out["decode_running_mean"] = round(sum(occ) / len(occ), 2)
    wait = [s["decode"]["waiting"] for s in states if s.get("decode", {}).get("waiting") is not None]
    if wait:
        out["decode_waiting_mean"] = round(sum(wait) / len(wait), 2)
    for name in _prefill_pools_from_samples(states):
        wa = (a.get("prefill", {}).get(name) or {}).get("step_wall_s") or {}
        wb = (b.get("prefill", {}).get(name) or {}).get("step_wall_s") or {}
        if name not in ("prefill0", "prefill1") and not (wa or wb):
            continue
        busy = sum(v for v in state_delta(wa, wb).values() if isinstance(v, (int, float)))
        out[f"{name}_busy_frac"] = round(busy / dt, 3)
    wa, wb = a.get("decode", {}).get("step_wall_s") or {}, b.get("decode", {}).get("step_wall_s") or {}
    out["decode_wall_frac"] = {k: round(v / dt, 3) for k, v in state_delta(wa, wb).items()}
    out["router_latency_ms_end"] = (b.get("router") or {}).get("latency_ms")
    out["decode_latency_ms_end"] = (b.get("decode") or {}).get("latency_ms")
    out["router_counters_delta"] = state_delta((a.get("router") or {}).get("counters") or {},
                                               (b.get("router") or {}).get("counters") or {})
    out["arena_end"] = (b.get("router") or {}).get("arena")
    out["arena"] = arena_readout(a, b)
    out["async_handoff"] = async_readout(a, b)
    out["prefill_trace"] = prefill_trace_summary(states)
    out["rank_skew"] = rank_skew_summary(states)
    out["host_codec"] = host_codec_readout(a, b)
    out["host_census"] = host_census_readout(states)
    rl = host_relink_readout(a, b)
    if rl is not None:  # plan 167 (FLASHNEXT_HOST_RELINK=1)
        out["host_relink"] = rl
    return out


def rank_skew_summary(states: list) -> dict:
    """Per prefill pool, the cross-rank host skew per step from the sampled rank_spread entries that carry plan 57
    Job E's fields (pd_prefill_sched.rank_skew), means over the steps:
    - host_skew_ms: host_max - host_med (host = pre + build + between + after-chunk wall of a rank), with p50 / p90;
      pre_skew_ms: pre_max - pre_med (the boundary before prefill_windows, what the other ranks wait out at their
      first collective);
    - skew_ms: per host op (pd_prefill_sched.SKEW_OPS) max - median over the ranks;
    - slow_op: per op, the share of steps whose slowest rank (by host time) was slowest in it (its largest excess
      over that op's median) and the mean excess on those steps;
    - between_max_ms / between_med_ms, build_ple_max_ms, build_h2d_max_ms, ple_wait_max_ms: the means of the maxima;
    - with the per-rank detail (pd_prefill_sched.rank_lists): ple_split_max_ms (ids / gather / decode, the mean of the
      per-step maxima), minflt (per-step max over ranks: mean / p90 / max; median rank's mean), majflt_max,
      export_steps (share of steps with an exporting rank), export_host_max_ms (on those steps: the mean of the top
      exporter's host time) and export_mb_max (its mean MB written), and build_rank_spread_ms (mean of per-step
      max - min build over the ranks);
    - numa_balance: the leader's /proc/vmstat NUMA balancing rates (hint faults, migrated pages per second: means).
    Empty for a pool whose entries predate the fields."""
    out = {}
    for n in _prefill_pools_from_samples(states):
        es = [e for s in states for e in ((s.get("prefill") or {}).get(n) or {}).get("rank_spread") or []
              if "skew" in e]
        if not es:
            continue
        mean = (lambda xs: round(sum(xs) / len(xs), 2) if xs else None)
        hs = sorted(e["host_max"] - e["host_med"] for e in es)
        slow = {}
        for e in es:
            slow.setdefault(e["slow_op"], []).append(e["slow_op_ms"])
        out[n] = dict(steps=len(es), host_skew_ms=mean(hs), host_skew_ms_p50=round(hs[len(hs) // 2], 2),
                      host_skew_ms_p90=round(hs[min(len(hs) - 1, int(0.9 * len(hs)))], 2),
                      pre_skew_ms=mean([e["pre_max"] - e["pre_med"] for e in es]),
                      skew_ms={k: mean([e["skew"][k] for e in es]) for k in es[0]["skew"]},
                      slow_op={k: dict(share=round(len(v) / len(es), 3), excess_ms=mean(v))
                               for k, v in sorted(slow.items(), key=lambda kv: -len(kv[1]))},
                      between_max_ms=mean([e["between_max"] for e in es]),
                      between_med_ms=mean([e["between_med"] for e in es]),
                      build_ple_max_ms=mean([e["build_ple_max"] for e in es]),
                      build_h2d_max_ms=mean([e["build_h2d_max"] for e in es]),
                      ple_wait_max_ms=mean([e["ple_wait_max"] for e in es]))
        pr = [e for e in es if "per_rank" in e]
        if pr:
            fl = sorted(e["minflt_max"] for e in pr)
            ex = [e for e in pr if e["exporters"]]
            out[n].update(
                ple_split_max_ms={k: mean([max(e["per_rank"][f"ple_{k}"]) for e in pr]) for k in ("ids", "gather",
                                                                                                  "decode")},
                minflt=dict(max_mean=mean(fl), max_p90=fl[min(len(fl) - 1, int(0.9 * len(fl)))], max=fl[-1],
                            med_mean=mean([e["minflt_med"] for e in pr])),
                majflt_max=max(e["majflt_max"] for e in pr), export_steps=round(len(ex) / len(pr), 3),
                export_host_max_ms=mean([e["exporters"][0][2] for e in ex]),
                export_mb_max=mean([e["export_mb_max"] for e in ex]),
                build_rank_spread_ms=mean([max(e["per_rank"]["build"]) - min(e["per_rank"]["build"]) for e in pr]))
        nb = list({x["t"]: x for s in states  # each sample repeats the last intervals: one per interval
                   for x in ((s.get("prefill") or {}).get(n) or {}).get("numa_balance") or []}.values())
        if nb:
            out[n]["numa_balance"] = dict(intervals=len(nb), hint_faults_per_s=mean([x["hint_faults_per_s"] for x in nb]),
                                          hint_local_share=mean([x["hint_local_share"] for x in nb
                                                                 if x.get("hint_local_share") is not None]),
                                          migrated_per_s=mean([x["migrated_per_s"] for x in nb]),
                                          pte_updates_per_s=mean([x["pte_updates_per_s"] for x in nb]))
    return out


def host_codec_readout(a: dict, b: dict) -> dict | None:
    """Plan 71's coded host tier (PDPrefillProfile.host_codec), per prefill pool, over the AgentX window: the leader
    rank's store (coded ratio of what it encoded, restored units read raw / decoded inline, encode / inline
    thread-seconds per window second, raw backlog and overflow peaks, physical pages), every rank's logical /
    physical bytes at the last gather and r, and the cap requests and records. None when the tier is raw."""
    out = {}
    for n in _prefill_pools_from_samples([a, b]):
        ca = (a.get("prefill", {}).get(n) or {}).get("host_codec") or {}
        cb = (b.get("prefill", {}).get(n) or {}).get("host_codec")
        if not cb:
            continue
        sa, sb = ca.get("store") or {}, cb.get("store") or {}
        d = {k: v - (sa.get(k) or 0) for k, v in sb.items() if isinstance(v, (int, float))}
        dt = (b.get("t") or 0) - (a.get("t") or 0)
        ranks = (cb.get("ranks") or {}).get("ranks") or []
        lp = [round(lg / p, 4) for p, lg, *_ in ranks if p > 0]
        lay = cb.get("layout") or {}
        out[n] = dict(r=lay.get("r"), phys_units=lay.get("phys_units"),
                      ratio_encoded=round(d.get("encoded_raw_bytes", 0) / d["encoded_bytes"], 4)
                      if d.get("encoded_bytes") else None,
                      gets=dict(raw=d.get("get_raw", 0), inline=d.get("get_inline", 0)),
                      busy=dict(encode=round(d.get("encode_s", 0) / dt, 4) if dt else None,
                                inline=round(d.get("inline_s", 0) / dt, 4) if dt else None),
                      raw_backlog_peak=sb.get("raw_backlog_peak"), overflow_peak=sb.get("overflow_peak"),
                      usage_end=cb.get("usage"), logical_over_physical=lp,
                      logical_over_physical_min=min(lp) if lp else None,
                      cap_requests=len(cb.get("requests") or []), cap_applied=(cb.get("applied") or [])[-4:])
    return out or None


RELINK_WINDOW_KEYS = ("computed_blocks", "dup_blocks", "spilled_blocks", "eligible", "relinks", "blocks", "conflicts",
                      "skipped")
RELINK_VERIFY_KEYS = ("verify_samples", "verify_pairs", "verify_resolved", "verify_blocks", "verify_equal",
                      "verify_mismatch", "verify_void", "verify_open")


def host_relink_readout(a: dict, b: dict) -> dict | None:
    """Plan 167's relink (FLASHNEXT_HOST_RELINK=1), per prefill pool, from the leader's stats `relink`
    (pd_prefill_sched._relink_stats) at the AgentX window's first and last samples: the mode, the verify period and the
    kill at the end; over the window the pool's computed blocks, the duplicate and spilled host blocks (with
    FLASHNEXT_HOST_CENSUS=1, else None), duplicates per computed block and per spilled block, and the relinks
    (eligible inserts, relinks, relinked blocks, conflicts, verify samples skipped); the verify counters at the end
    (samples, block pairs, samples resolved on every rank of their group, blocks compared, bit-identical, mismatching
    samples, void samples, records open). None when the relink is off."""
    out = {}
    for n in _prefill_pools_from_samples([a, b]):
        ra = (a.get("prefill", {}).get(n) or {}).get("relink") or {}
        rb = (b.get("prefill", {}).get(n) or {}).get("relink")
        if not rb:
            continue
        d = {k: rb[k] - (ra.get(k) or 0) if rb.get(k) is not None else None for k in RELINK_WINDOW_KEYS}
        comp, dup, sp = d["computed_blocks"], d["dup_blocks"], d["spilled_blocks"]
        out[n] = dict(mode=rb.get("mode"), verify_every=rb.get("verify_every"), kill=rb.get("kill"),
                      window=dict(d, dup_per_computed=round(dup / comp, 4) if dup is not None and comp else None,
                                  dup_per_spilled=round(dup / sp, 4) if dup is not None and sp else None),
                      verify={k: rb.get(k) for k in RELINK_VERIFY_KEYS})
    return out or None


def host_census_readout(states: list) -> dict | None:
    """Plan 99's host-tier census (FLASHNEXT_HOST_CENSUS=1; prefix_cache.HostCensus), per prefill pool and DP group:
    every census row the samples carried (one per ~30 s, prefix_cache.host.census, deduplicated by its time `t`),
    oldest first. Row fields: HostCensus.row. None when the census is off."""
    out = {}
    for n in _prefill_pools_from_samples(states):
        by: dict = {}
        for s in states:
            pc = ((s.get("prefill") or {}).get(n) or {}).get("prefix_cache") or {}
            for g, rows in (((pc.get("host") or {}).get("census") or {}).get("groups") or {}).items():
                for r in rows:
                    by.setdefault(str(g), {})[r["t"]] = r
        if by:
            out[n] = {g: [v[t] for t in sorted(v)] for g, v in sorted(by.items())}
    return out or None


def prefill_trace_summary(states: list) -> dict:
    """Per prefill pool, over the sampled step traces: steps, rows per step, step / sched / export ms, the host tier's
    spills and restores, and the steps per context bucket (one bucket per step: its deepest window decides)."""
    out = {}
    for n in _prefill_pools_from_samples(states):
        tr = [e for s in states for e in ((s.get("prefill") or {}).get(n) or {}).get("step_trace") or []]
        if not tr:
            continue
        ms = sorted(e["step_ms"] for e in tr)
        by = {}
        for e in tr:
            d = by.setdefault(str(e.get("bucket")), dict(steps=0, rows=0, step_ms=0.0))
            d["steps"] += 1
            d["rows"] += e["rows"]
            d["step_ms"] += e["step_ms"]
        out[n] = dict(steps=len(tr), first_step=tr[0]["step"], last_step=tr[-1]["step"],
                      rows_mean=round(sum(e["rows"] for e in tr) / len(tr), 1),
                      step_ms_mean=round(sum(ms) / len(ms), 2), step_ms_p50=ms[len(ms) // 2],
                      step_ms_p90=ms[min(len(ms) - 1, int(0.9 * len(ms)))],
                      sched_ms_sum=round(sum(e["sched_ms"] for e in tr), 1),
                      export_ms_sum=round(sum(e["export_ms"] for e in tr), 1),
                      spill_blocks=sum(e.get("spill_blocks", 0) for e in tr),
                      restore_tokens=sum(e.get("restore_tokens", 0) for e in tr),
                      buckets={k: dict(steps=v["steps"], rows_mean=round(v["rows"] / v["steps"], 1),
                                       step_ms_mean=round(v["step_ms"] / v["steps"], 2)) for k, v in sorted(by.items())})
    return out


def arena_readout(a: dict, b: dict) -> dict | None:
    """The hand-off arenas over the AgentX window (router state at its first and last sample): capacity and high water
    (units and GB per TP rank's arena), the allocator's refusals (an extent that did not fit: the request waited in
    the router's backlog, in prefill HBM; backpressure, never a failure) at the end and in the window, the router's
    backpressure count in the window and the backlog wait (ms percentiles). None without a router arena."""
    ra, rb = a.get("router") or {}, b.get("router") or {}
    end = rb.get("arena")
    if not end:
        return None
    start = ra.get("arena") or {}
    unit = end.get("unit_bytes") or 0
    cap, high = end.get("capacity_units") or 0, end.get("high_water_units") or 0
    return dict(capacity_units=cap, capacity_gb=round(cap * unit / 1e9, 2), high_water_units=high,
                high_water_gb=round(high * unit / 1e9, 2), high_water_frac=round(high / cap, 3) if cap else None,
                refused=end.get("refused", 0), refused_window=end.get("refused", 0) - start.get("refused", 0),
                backpressure_window=(rb.get("counters") or {}).get("backpressure", 0)
                - (ra.get("counters") or {}).get("backpressure", 0),
                backlog_ms=(rb.get("latency_ms") or {}).get("backlog_ms"))


def async_readout(a: dict, b: dict) -> dict | None:
    """The H2D / D2H concurrency question of the async hand-off (FLASHNEXT_PD_ASYNC_HANDOFF), from two /state samples:
    decode steps with this rank's own staging vs without (if the copies overlap the step, the two are alike), the
    staged MB per round, the issue (copy + put launch) and barrier times; per prefill pool, the readback + pack inside
    the step against the step. None when the service ran the synchronous hand-off."""
    db = b.get("decode") or {}
    if not db.get("async_handoff"):
        return None
    lat = db.get("latency_ms") or {}
    pa, pb = (a.get("decode") or {}).get("pd") or {}, db.get("pd") or {}
    ia, ib = (a.get("decode") or {}).get("arena_io") or {}, db.get("arena_io") or {}
    rounds = (pb.get("async_rounds") or 0) - (pa.get("async_rounds") or 0)
    own_rounds = (ib.get("rounds") or 0) - (ia.get("rounds") or 0)
    p50 = lambda k: (lat.get(k) or {}).get("p50")  # noqa: E731
    staged, unstaged = p50("decode_step_ms_staged"), p50("decode_step_ms_unstaged")
    own_mb = ((ib.get("staged_bytes") or 0) - (ia.get("staged_bytes") or 0)) / 1e6 / own_rounds if own_rounds else None
    out = dict(staging_bytes=db["async_handoff"].get("staging_bytes"), rounds=rounds,
               pool_mb_per_round=round(((pb.get("async_bytes") or 0) - (pa.get("async_bytes") or 0)) / 1e6 / rounds, 1)
               if rounds else None, leader_rounds=own_rounds, leader_mb_per_round=None if own_mb is None else
               round(own_mb, 1), decode_step_ms_p50_staged=staged, decode_step_ms_p50_unstaged=unstaged,
               ms_per_staged_mb=round((staged - unstaged) / own_mb, 3) if staged and unstaged and own_mb else None,
               issue_ms=lat.get("issue_ms"), barrier_ms=lat.get("barrier_ms"), join_steps=lat.get("join_steps"))
    for n in _prefill_pools_from_samples([a, b]):
        ax = ((b.get("prefill") or {}).get(n) or {}).get("async_export") or {}
        lx = ax.get("latency_ms") or {}
        x0 = ((a.get("prefill") or {}).get(n) or {}).get("async_export") or {}
        ne, nr = ax.get("exports") or 0, ax.get("rounds")  # cumulative (as j243's), then the window's own (plan 57 D)
        win = {k: (ax.get(k) or 0) - (x0.get(k) or 0) for k in ("exports", "sync_exports", "rounds", "spilled",
                                                                 "pieces", "exposed_s")}
        out[n] = dict(exports=ax.get("exports"), sync_exports=ax.get("sync_exports"), max_chunks=ax.get("max_chunks"),
                      rounds=nr, rounds_per_export=round(nr / ne, 3) if nr is not None and ne else None,
                      spilled_exports=ax.get("spilled"), max_rounds=ax.get("max_rounds"),
                      window=dict(win, rounds_per_export=round(win["rounds"] / win["exports"], 3) if win["exports"]
                                  else None),
                      launch_ms=lx.get("launch_ms"), finish_ms=lx.get("finish_ms"), step_ms=lx.get("step_ms"),
                      barrier_ms=lx.get("barrier_ms"),
                      # export2 (plan 57): the readback in time-boxed pieces between the step's region launches
                      piece_ms=ax.get("piece_ms"), max_piece_ms=ax.get("max_piece_ms"),
                      pieces_per_round=round(win["pieces"] / win["rounds"], 2) if win["rounds"] else None,
                      exposed_ms=lx.get("exposed_ms"), pieces_per_step=lx.get("pieces"))
        out[n]["window"]["exposed_s"] = round(out[n]["window"]["exposed_s"], 3)
    return out


# ---------------------------------------------------------------------------------------------- main
SUITES = ("oracle", "passkey", "multiturn", "al", "isolation", "records")
BRIEF = ("passed", "s2_passed", "s3_passed", "y1_equal_all", "error", "seconds", "al", "prefill_reuse",
         "mechanics_ok", "outputs_equal", "repeats_equal", "probes")


def sp4_detail(mt: dict) -> str:
    """The flag's tail: per differing session, the divergence, both sides' probed margins and the repeats."""
    out = []
    for i, s in enumerate(mt.get("sessions") or []):
        if s.get("turn3_vs_single_equal", True):
            continue
        mp = s.get("margin_probe") or {}
        m = {n: (mp.get(n) or {}).get("margin") for n in ("turn3", "single")}
        out.append(f"session {i} at token {s.get('first_divergence')}: margins turn3 {m['turn3']} single "
                   f"{m['single']}, repeats equal {s.get('repeats_equal')}, self-consistent {s.get('self_consistent')}")
    return f" [{'; '.join(out)}]" if out else ""


def decode_shape_gate(a, S: dict) -> None:
    """Before launch: the decode pool's self-test shape (decode_shapes.check) into S["decode_shape"]; with no device
    pass on record, refuse raises (the job ends before the service starts: j233 lost its slot to a decode self-test
    that failed at Engine construct on an untested pool shape) and warn adds a flag."""
    mode = a.decode_shape_check
    if mode == "auto":
        mode = "refuse" if a.service_module == SERVICE_MODULE else "off"
    if mode == "off":
        S["decode_shape"] = dict(mode=mode)
        return
    from .decode_shapes import check
    from .profiles import PROFILES

    ds = dict(check(PROFILES[a.profile]), mode=mode)
    S["decode_shape"] = ds
    if ds["gap"] is None:
        if ds["key"] is not None:
            log(f"decode self-test shape {ds['key']}: device-validated by {ds['validated_by']}")
        return
    log("!" * 100 + f"\nDECODE SHAPE NOT DEVICE-VALIDATED ({mode}): {ds['gap']}\n" + "!" * 100)
    if ds["failed_by"] is not None:  # a known device failure: warn does not run it (off does not check)
        raise RuntimeError(ds["gap"])
    if mode == "refuse":
        raise RuntimeError(f"{ds['gap']} (--decode-shape-check warn runs it anyway)")
    S["flags"].append(f"decode shape not device-validated: {ds['gap']}")


SIM_SELFTEST_MODULE = "merlin.serving.qwen3_8_flash_next.service.sim_selftest"


def sim_self_test_gate(a, S: dict, timeout: float = 900.0) -> None:
    """Before launch: the served decode self-test in the NKI CPU simulator (service/sim_selftest.py, ~45 s, a
    subprocess: the simulator and the kernels' import never live in the driver) into S["sim_self_test"]. A kernel
    mismatch refuses the launch (a logic regression at the served shape); a skip (no nki) or a crash of the check
    itself is a flag, not a refusal. It cannot catch a device-only fault (j233, j236 pass it)."""
    mode = a.sim_self_test
    if mode == "auto":
        mode = "on" if a.service_module == SERVICE_MODULE else "off"
    if mode == "off":
        S["sim_self_test"] = dict(status="off")
        return
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-m", a.sim_self_test_module, "--profile", a.profile],
                           capture_output=True, text=True, timeout=timeout)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        res = json.loads(lines[-1]) if lines else dict(status="error", returncode=p.returncode,
                                                        tail=(p.stdout + p.stderr)[-2000:])
    except subprocess.TimeoutExpired:
        res = dict(status="error", reason=f"timed out after {timeout:.0f} s")
    res["wall_s"] = round(time.monotonic() - t0, 1)
    S["sim_self_test"] = res
    log(f"simulated served decode self-test: {res['status']} ({res['wall_s']} s) "
        f"{res.get('key') or res.get('reason') or ''}")
    if res["status"] == "fail":
        raise RuntimeError(f"simulated served decode self-test failed: {res.get('error')}")
    if res["status"] != "pass":
        S["flags"].append(f"simulated decode self-test {res['status']}: "
                          f"{res.get('reason') or res.get('tail', '')[-300:]}")


def pd_geometry_gate(a, S: dict, timeout: float = 600.0) -> None:
    """Before launch: the P/D record-geometry check of the profile on the CPU (service/pd_geometry.py, a subprocess:
    the engine modules' import never lives in the driver) into S["pd_geometry"]. A mismatch between the prefill's
    export geometry and the decode's refuses the launch (j238 passed construct and compiled for 20 min, then the
    router's ready check refused the decode's G1 / PLE-window state rows); warn runs it anyway with a flag. A crash
    of the check itself is a flag, not a refusal. The same check builds every pool's warm-up programs (stage lists
    and region groupings, no compile: pd_geometry.programs); one that cannot be built refuses the launch the same
    way (j255: every decode rank raised KeyError 'fused_decode' building its MTP self-test's prefill program, 7 min
    into start-up)."""
    mode = a.pd_geometry_check
    if mode == "auto":
        mode = "refuse" if a.service_module == SERVICE_MODULE else "off"
    if mode == "off":
        S["pd_geometry"] = dict(status="off")
        return
    t0 = time.monotonic()
    cmd = [sys.executable, "-m", a.pd_geometry_module, "--profile", a.profile]
    if a.model_dir and os.path.isfile(os.path.join(a.model_dir, "config.json")):
        cmd += ["--model-dir", a.model_dir]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        res = json.loads(lines[-1]) if lines else dict(status="error", returncode=p.returncode,
                                                        tail=(p.stdout + p.stderr)[-2000:])
    except subprocess.TimeoutExpired:
        res = dict(status="error", reason=f"timed out after {timeout:.0f} s")
    res["wall_s"], res["mode"] = round(time.monotonic() - t0, 1), mode
    S["pd_geometry"] = res
    log(f"P/D record geometry check: {res['status']} ({res['wall_s']} s, model config "
        f"{res.get('model_config')}, state entries {res.get('state_entries')}, warm-up programs "
        f"{res.get('programs')})")
    if res["status"] == "fail":
        diff = "; ".join(f"{d.get('name') or d['field']}: " + (f"program {d['error']}" if "error" in d else
                                                               f"prefill {d.get('prefill')} decode {d.get('decode')}")
                         for d in res["diff"][:6]) + (f"; ... {len(res['diff'])} entries" if len(res["diff"]) > 6
                                                     else "")
        log("!" * 100 + f"\nP/D RECORD GEOMETRY MISMATCH ({mode}): {diff}\n" + "!" * 100)
        if mode == "refuse":
            raise RuntimeError(f"P/D record geometry mismatch (the decode would refuse the prefill's records at "
                               f"ready): {diff} (--pd-geometry-check warn runs it anyway)")
        S["flags"].append(f"P/D record geometry mismatch: {diff}")
    elif res["status"] != "pass":
        S["flags"].append(f"P/D record geometry check {res['status']}: "
                          f"{res.get('reason') or res.get('tail', '')[-300:]}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or "pd16_job_out")
    ap.add_argument("--profile", default="AGENTX_PD16")
    ap.add_argument("--decode-batch", type=int, choices=(8, 16), default=8,
                    help="Job G's decode-batch switch: 8 serves --profile as given (AGENTX_PD16: B8); 16 serves "
                         "AGENTX_PD16_B16 (decode buckets 8 / 16, plan 65's v2 decode MoE) and refuses any other "
                         "--profile")
    ap.add_argument("--decode-moe", choices=("v2", "v2g"), default="v2",
                    help="with --decode-batch 16, the decode MoE: v2 (plan 65, AGENTX_PD16_B16) or plan 86's v2g "
                         "(AGENTX_PD16_B16_V2G, which exists only once plan 86 stage 2 is merged)")
    ap.add_argument("--decode-shape-check", choices=("auto", "refuse", "warn", "off"), default="auto",
                    help="the decode pool's self-test shape against decode_shapes.VALIDATED before launch: refuse "
                         "(no launch) or warn (a flag) when no device run passed it; auto: refuse for the real "
                         "service module, off for any other (a fake engine runs no device self-test)")
    ap.add_argument("--sim-self-test", choices=("auto", "on", "off"), default="auto",
                    help="before launch, the served decode self-test in the NKI CPU simulator (service/sim_selftest, "
                         "~45 s; a mismatch refuses the launch): auto = on for the real service module")
    ap.add_argument("--sim-self-test-module", default=SIM_SELFTEST_MODULE, help=argparse.SUPPRESS)
    ap.add_argument("--pd-geometry-check", choices=("auto", "refuse", "warn", "off"), default="auto",
                    help="before launch, the prefill's and the decode's P/D record geometry from the profile on the "
                         "CPU (service/pd_geometry, ~1 min): refuse (no launch) or warn (a flag) on a mismatch; "
                         "auto: refuse for the real service module, off for any other")
    ap.add_argument("--pd-geometry-module", default=PD_GEOMETRY_MODULE, help=argparse.SUPPRESS)
    ap.add_argument("--service-module", default=SERVICE_MODULE)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the service (repeatable)")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--accept-mode", default="synthetic", choices=("synthetic", "real"))
    ap.add_argument("--mtp-selftest", default="report", choices=("gate", "report", "off"),
                    help="the decode pool's MTP protocol self-test (FLASHNEXT_PD_MTP_SELFTEST): report = a failure is "
                         "recorded (ready info, a flag) and the job goes on to the smoke, whose per-group oracle "
                         "grading by margins judges decode (job 215 died on it at start-up)")
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"),
                    help="the tokenizer's directory; 'bytes' = a byte tokenizer (CPU tests)")
    ap.add_argument("--model-name", default="Qwen/Qwen3.8-Flash-Next-FP8")
    ap.add_argument("--oracle-dir", type=Path, default=ORACLE_DIR)
    ap.add_argument("--control", type=Path, default=CONTROL)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--ready-timeout", type=float, default=3600.0)
    ap.add_argument("--job-seconds", type=float, default=150 * 60, help="the job's timeout (budget for the bench)")
    ap.add_argument("--stop-margin", type=float, default=420.0, help="seconds kept for the shutdown and outputs")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--passkey-ctx", type=lambda s: [int(x) for x in s.split(",")], default=[65536, 131072])
    ap.add_argument("--passkey-tokens", type=int, default=64)
    ap.add_argument("--turn-ctx", type=int, default=6144)
    ap.add_argument("--turn-tokens", type=int, default=48)
    ap.add_argument("--turn-repeats", type=int, default=TURN_REPEATS,
                    help="S-P4: run each turn-3 / single-shot pair again this many times (0: off)")
    ap.add_argument("--margin-steps", type=int, default=MARGIN_STEPS,
                    help="S-P4: bisection steps of the margin probe at the first divergence (0: no probe)")
    ap.add_argument("--al-tokens", type=int, default=512)
    ap.add_argument("--al-band", type=lambda v: [float(x) for x in v.split(",")], default=None,
                    help="S-P5's band for the real AL (defaults to AL_BAND for K=2, else [0.90, 1.10] * al_target; "
                         "CPU tests: the stub's 1.0)")
    ap.add_argument("--al-target", type=float, default=None,
                    help="S-P5's synthetic AL target (defaults to the profile's mtp_al, e.g. 2.06 for K=2, 2.32 for "
                         "K=3, 2.47 for K=4), per decode group and aggregate")
    ap.add_argument("--al-tol", type=float, default=0.02, help="S-P5's relative tolerance on the synthetic AL")
    ap.add_argument("--iso-n", type=int, default=16)
    ap.add_argument("--iso-shared", type=int, default=89000)
    ap.add_argument("--iso-tokens", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=144)
    ap.add_argument("--duration", type=int, default=900,
                    help="AgentX seconds (AIPerf's agentx scenario refuses < 900 without --unsafe-override: j218)")
    ap.add_argument("--async-handoff", action=argparse.BooleanOptionalAction, default=None,
                    help="FLASHNEXT_PD_ASYNC_HANDOFF=1 (--no-async-handoff: 0): imports in rounds inside the decode "
                         "steps, exports read back inside the next prefill step (default: the profile's "
                         "async_handoff, else the synchronous hand-off)")
    ap.add_argument("--mem-guard-gb", type=float, default=1370.0,
                    help="host memory guard: the service tree's private memory (anon + shmem PSS, the evaluator's "
                         "host_private) above this many GB stops the AgentX client and records why (0: off; the task's "
                         "cap is 1,400 GB)")
    ap.add_argument("--async-restore", action=argparse.BooleanOptionalAction, default=None,
                    help="FLASHNEXT_PD_ASYNC_RESTORE=1 (plan 62; --no-async-restore: 0): the prefill pools' host-tier "
                    "restores issued in the step's launch pieces (host_kv.RestoreStager) instead of synchronously at "
                    "admission (default: the profile's async_restore, else off)")
    ap.add_argument("--gc-sync", default=None,
                    help="FLASHNEXT_PD_GC_SYNC (pd_rank.SyncGc): '' off (job 224), 1 (128 / 1024 executed steps "
                         "between full collections in prefill / decode pools, on every rank at once) or 'P,D' "
                         "(default: the profile's gc_sync, else off)")
    ap.add_argument("--announce", choices=("arrival", "prefilled", "soft"), default=None,
                    help="FLASHNEXT_PD_ANNOUNCE: when the router announces a request to the decode pool (which pins "
                         "its retention match until the import): at arrival (job 224) or once its prefill is done "
                         "(job C: prefilled; soft: plus an eviction-priority hint of the match at arrival, no pin; "
                         "default: the profile's announce, else arrival)")
    ap.add_argument("--chips", type=int, default=16)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--agentx-mock", type=float, default=0.0, help="CPU tests: mock_agentx for this many seconds")
    ap.add_argument("--sample-period", type=float, default=10.0)
    ap.add_argument("--profile-after", type=float, default=600.0,
                    help="NRT system profile of --profile-steps carrying steps of --profile-pool's 16 ranks this many "
                         "seconds into AIPerf's warm-up (never in the profiling phase; 0: off)")
    ap.add_argument("--profile-steps", type=int, default=10)
    ap.add_argument("--profile-pool", default="prefill0")
    ap.add_argument("--job", default="A", help="the plan's job letter, recorded in summary.json")
    ap.add_argument("--prediction", default="",
                    help="JSON over the frozen PREDICTION (job A's): tput_per_chip, go, kill and a note, e.g. job C's "
                         "simulator prediction frozen in its submit note")
    a = ap.parse_args(argv)
    try:
        turn1_margin_spec(os.environ.get(TURN1_MARGINS_ENV))  # a bad value stops the job before the service starts
    except ValueError as e:
        ap.error(str(e))
    if a.decode_batch == 16:
        if a.profile not in ("AGENTX_PD16", B16_PROFILE, B16_V2G_PROFILE):
            ap.error(f"--decode-batch 16 serves {B16_PROFILE}, not --profile {a.profile}")
        a.profile = B16_V2G_PROFILE if a.decode_moe == "v2g" else B16_PROFILE
    if a.decode_moe == "v2g":
        from .profiles import PROFILES

        if a.decode_batch != 16:
            ap.error("--decode-moe v2g needs --decode-batch 16 (v2g is plan 86's B16 decode MoE)")
        if B16_V2G_PROFILE not in PROFILES:
            ap.error(f"--decode-moe v2g: no {B16_V2G_PROFILE} (plan 86 stage 2, PD_DECODE_8C_B16_V2G, is not merged)")
    if a.al_target is None:
        from .profiles import PROFILES

        prof = PROFILES.get(a.profile)
        a.al_target = float(getattr(prof, "mtp_al", AL_TABLE["2"]))
    if a.al_band is None:
        a.al_band = (list(AL_BAND) if abs(a.al_target - AL_TABLE["2"]) < 1e-6
                     else [round(0.90 * a.al_target, 2), round(1.10 * a.al_target, 2)])
    return a


NUMA_BALANCING = Path("/proc/sys/kernel/numa_balancing")


def numa_balancing_gate(S: dict, path: Path = NUMA_BALANCING) -> None:
    """Plan 57 Job F, pre-launch: the host's kernel.numa_balancing (the container reads the host's value). j288 ran
    with 1: the scanner kept marking the prefill ranks' large host tier and about 2/3 of their minor faults were hint
    faults on pages already local; Job F's prediction assumes the user's 0. Recorded in summary["numa_balancing"]; a
    value other than 0 (or an unreadable one) is a flag, never a kill, so a reboot or a revert shows up beside the
    numbers."""
    try:
        v = path.read_text().strip()
    except OSError as e:
        v = None
        S["flags"].append(f"kernel.numa_balancing unreadable ({type(e).__name__}: {e}); Job F assumes 0")
    S["numa_balancing"] = v
    if v is not None and v != "0":
        S["flags"].append(f"kernel.numa_balancing={v} on the host (Job F assumes 0): NUMA hint faults on the prefill "
                          f"ranks' host tier are back (j288: ~2/3 of their minor faults)")
    log(f"kernel.numa_balancing: {v}")


def main(argv=None) -> int:
    a = parse_args(argv)
    t_start = time.monotonic()
    deadline = t_start + a.job_seconds
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = dict(PREDICTION, **json.loads(a.prediction)) if a.prediction else dict(PREDICTION)
    S = dict(plan=57, job=a.job, prediction=pred, started_unix=time.time(), args=vars(a), suites={}, kills=[],
             flags=[])
    sampler = Sampler(a.sample_period, out / "state_samples.jsonl")
    sampler.guard_bytes = int(a.mem_guard_gb * 1e9)

    def on_guard(hit):  # during AgentX (the sampler polls the service only then): stop the client, keep the service
        if sampler.client is not None:
            hit["killed_client_pids"] = kill_client_tree(sampler.sid)
            log(f"MEMORY GUARD: AgentX client stopped ({len(hit['killed_client_pids'])} processes)")

    sampler.on_guard = on_guard
    sampler.start()
    svc = Service(a, out)

    def save():
        S["memory"] = dict(sampler.mem)
        S["elapsed_s"] = round(time.monotonic() - t_start, 1)
        write(out / "summary.json", S)

    try:
        numa_balancing_gate(S)
        decode_shape_gate(a, S)
        pd_geometry_gate(a, S)
        sim_self_test_gate(a, S)
        svc.launch()
        sampler.sid = svc.proc.pid
        S["switches"] = svc.switches
        if svc.native_trie is not None:
            S["native_trie"] = svc.native_trie
        if svc.shm_ring is not None:
            S["shm_ring"] = svc.shm_ring
        S["ready_s"] = round(svc.wait_ready(a.ready_timeout), 1)
        log(f"service ready in {S['ready_s']} s")
        S["config"] = svc.client.get("/config")[1]
        st = svc.client.state()
        S["ready_info"] = (st.get("replicas") or [{}])[0].get("ready")
        if svc.shm_ring is not None:  # plan 121: each pool's transport after its start-up self-test (ring or gloo)
            S["shm_ring"]["pools"] = {k: ((v.get("pd") or {}).get("shm_ring") or {}).get("transport")
                                      for k, v in ((S["ready_info"] or {}).get("pools") or {}).items()}
            log(f"shm ring transport per pool: {json.dumps(S['shm_ring']['pools'])}")
        if svc.native_trie is not None:  # plan 114: each pool's tries or tiers after its start-up load
            S["native_trie"]["pools"] = pool_native(S["ready_info"])
            log(f"native trie backend per pool: {json.dumps(S['native_trie']['pools'])}")
        S["numa"] = numa_summary(st)
        log(f"NUMA placement: {json.dumps(S['numa'])}")
        write(out / "state_ready.json", st)
        S["device_mem"] = dict(ready=device_mem(pools=S["config"].get("pools")))
        sampler.pools = S["config"].get("pools")
        at_ready = {k: v.get("max_gb") for k, v in (S["device_mem"]["ready"] or {}).get("pools", {}).items()}
        log(f"device memory at ready (GB, fullest core per pool): {json.dumps(at_ready)}")
        svc_log = (out / "service.log").read_text(errors="replace")
        dec_cfg = next((p for p in S["config"].get("pools", []) if p.get("role") == "decode"), {})
        S["acceptance"] = check_acceptance(svc_log, int(dec_cfg.get("world") or 0), a.accept_mode, AL_TABLE)
        log(f"decode acceptance per core: {json.dumps(S['acceptance'])}")
        if not S["acceptance"]["ok"]:  # refuse: the measure would score a different acceptance than configured
            raise RuntimeError(f"decode cores disagree with FLASHNEXT_MTP_ACCEPT={a.accept_mode}: "
                               f"{json.dumps(S['acceptance'])}")
        probes = read_probes(svc_log)
        if probes:  # report mode after a failed MTP self-test: the traced re-run's margins, one line per DP group
            S["mtp_probe"] = dict(summary=probe_summary(probes), groups=probes)
            write(out / "mtp_probe.json", S["mtp_probe"])
            brief = {k: v for k, v in S["mtp_probe"]["summary"].items() if k != "at"}
            log(f"MTP self-test margin probe: {json.dumps(brief)}")
        dec = next((p for p in S["config"].get("pools", []) if p.get("role") == "decode"), {})
        groups = int(dec.get("dp") or dec.get("world", 4) // max(1, dec.get("tp") or 4))
        pools = sum(1 for p in S["config"].get("pools", []) if p.get("role") == "prefill")
        tok = Tok(a.model_dir)
        smoke = Smoke(a, svc, tok, out, groups, pools)
        S["layout"] = dict(decode_groups=groups, prefill_pools=pools)
        save()
        for name in [x for x in a.suites.split(",") if x]:
            if not svc.alive():
                S["suites"][name] = dict(error="service not alive")
                continue
            t0 = time.monotonic()
            log(f"suite {name}")
            try:
                S["suites"][name] = getattr(smoke, f"s_{name}")()
            except Exception as e:  # noqa: BLE001 - one suite's failure is recorded, the others still run
                traceback.print_exc()
                S["suites"][name] = dict(error=f"{type(e).__name__}: {e}")
            S["suites"][name]["seconds"] = round(time.monotonic() - t0, 1)
            brief = {k: v for k, v in S["suites"][name].items() if k in BRIEF}
            log(f"suite {name}: {json.dumps(brief)}")
            save()
        t1m = turn1_margin_spec(os.environ.get(TURN1_MARGINS_ENV))
        if t1m is not None:  # report only, after every suite: no suite, flag, kill or gate reads it
            log(f"turn-1 margins (report only): {json.dumps(t1m)}")
            S["turn1_margins"] = turn1_margins_step(smoke, svc.alive(), t1m)
            log(f"turn-1 margins: {json.dumps(turn1_brief(S['turn1_margins']))}")
            save()
        gate = bench_gate(S) if not a.no_bench else None
        if sampler.guard_hit is not None:
            S["agentx"] = dict(skipped=f"memory guard before AgentX: {json.dumps(sampler.guard_hit)}")
            log("AgentX phase SKIPPED: memory guard")
        elif gate:
            S["agentx"] = dict(skipped=f"decode not settled by the smoke (stop before C144, hand back): {gate}")
            log(f"AgentX phase SKIPPED: {gate}")
        elif not a.no_bench and svc.alive():
            log("AgentX phase")
            S["agentx"] = agentx_phase(a, svc, sampler, out, deadline)
            if sampler.guard_hit is not None:  # the guard stopped the client mid-run: the result is not a number
                S["agentx"]["memory_guard"] = sampler.guard_hit
            with sampler.lock:
                states = list(sampler.states)
            write(out / "state_timeline.json", states)
            S["attribution"] = attribution(states, a.chips)
            if (S["attribution"] or {}).get("arena"):
                log("arena: " + json.dumps(S["attribution"]["arena"]))
            ah = (S["attribution"] or {}).get("async_handoff") or {}
            for n in _prefill_pools_from_samples(states):
                if ah.get(n):
                    log(f"async export {n}: " + json.dumps({k: ah[n].get(k) for k in (
                        "max_chunks", "exports", "sync_exports", "rounds", "rounds_per_export", "spilled_exports",
                        "max_rounds", "piece_ms", "pieces_per_round", "max_piece_ms", "exposed_ms", "window")}))
            for n, v in ((S["attribution"] or {}).get("rank_skew") or {}).items():
                log(f"rank skew {n}: " + json.dumps({k: v.get(k) for k in (
                    "steps", "host_skew_ms", "pre_skew_ms", "skew_ms", "slow_op", "between_max_ms", "build_ple_max_ms",
                    "build_h2d_max_ms", "ple_wait_max_ms")}))
            S.setdefault("device_mem", {})["after_agentx"] = device_mem(pools=S["config"].get("pools"))
            S["device_mem"]["agentx_max_gb"] = hbm_window_max(states, S["agentx"].get("started_unix"))
            log(f"device memory over AgentX (max per pool): {json.dumps(S['device_mem']['agentx_max_gb'])}")
            save()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        S["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            if svc.alive():
                write(out / "state_final.json", svc.client.state())
        except Exception:  # noqa: BLE001
            pass
        S["service_stop"] = svc.stop()
        sampler.stop_ev.set()
        if a.profile_after > 0 and (out / "service" / f"profile_{a.profile_pool}").is_dir():
            S["profile_export"] = export_profiles(out / "service" / f"profile_{a.profile_pool}",
                                                  deadline - a.stop_margin / 2)
            log(f"profile export: {json.dumps(S['profile_export'])[:400]}")
        verdict(S)
        save()
        log("summary: " + json.dumps(dict(kills=S["kills"], flags=S["flags"], go=S.get("go"),
                                          tput_per_chip=S.get("tput_per_chip"))))
    return 0


def verdict(S: dict) -> None:
    """Kill lines and flags (the lead reads them; no number here is a measure)."""
    kills, flags, su = S["kills"], S["flags"], S["suites"]
    mst = (((S.get("ready_info") or {}).get("pools") or {}).get("decode") or {}).get("mtp_selftest")
    if mst and not mst.get("ok"):
        ps = (S.get("mtp_probe") or {}).get("summary") or {}
        flags.append(f"decode MTP protocol self-test failed (report mode): {mst.get('error')}; traced re-run: "
                     f"{ps.get('differences')} differences, max margin {ps.get('max_margin')}, near-ties only "
                     f"{ps.get('near_ties_only')}")
    if S.get("error"):
        kills.append(f"job error: {S['error']}")
    o = su.get("oracle") or {}
    if o.get("error") or not o.get("s3_passed", True):
        bad = [g for g, v in o.get("groups", {}).items() if not v["s3"]["passed"]]
        kills.append(f"S-P3 oracle bar fails: {o.get('error') or bad}")
    if o and not o.get("error") and not o.get("s2_passed", True):
        flags.append("S-P2: a disagreement with the control at control margin >= 1 (see suites.oracle.groups.*.s2)")
    if o and not o.get("error") and not o.get("y1_equal_all", True):
        flags.append("S-P2: y1 differs from the control on some sequence / group")
    pk = su.get("passkey") or {}
    if pk.get("error") or not pk.get("passed", True):
        bad = [g for g, v in pk.get("groups", {}).items() if not v["found"]]
        kills.append(f"passkey missing: {pk.get('error') or bad}")
    for name, key in (("multiturn", "mechanics_ok"), ("al", "passed"), ("isolation", "passed"), ("records", "passed")):
        v = su.get(name) or {}
        if v.get("error") or (v and not v.get(key, True)):
            kills.append(f"{name}: {v.get('error') or key + ' false'}")
    mt = su.get("multiturn") or {}
    if mt and not mt.get("error") and not mt.get("outputs_equal_in_turn", mt.get("outputs_equal", True)):
        flags.append("S-P4: turn 3 differs from its single-shot (see first_divergence)" + sp4_detail(mt))
    ax = S.get("agentx") or {}
    m = ax.get("metrics") or {}
    if ax:
        tpc = m.get("tput_per_chip")
        S["tput_per_chip"] = tpc
        g = ax.get("memory_guard")
        if g:
            kills.append(f"memory guard: service private {g['private_bytes'] / 1e9:.1f} GB > "
                         f"{g['guard_bytes'] / 1e9:.1f} GB; AgentX client stopped (no number)")
            S["go"] = False
        elif ax.get("skipped") or ax.get("error") or not m:
            kills.append(f"AgentX phase: {ax.get('skipped') or ax.get('error') or 'no metrics'}")
        else:
            if not m.get("valid"):
                flags.append(f"AgentX run invalid: {m.get('invalid_reasons')}")
            pred = S.get("prediction") or PREDICTION
            S["go"] = bool(tpc and tpc >= pred["go"])
            if tpc is not None and tpc < pred["kill"]:
                kills.append(f"tput_per_chip {tpc:.0f} < kill {pred['kill']:.0f} (attribute it)")
            S["vs_prediction"] = None if not tpc else round(tpc / pred["tput_per_chip"], 4)
        al_target = ((S.get("args") or {}).get("al_target")
                     or (S.get("config") or {}).get("mtp_al")
                     or AL_TABLE["2"])
        al_tol = (S.get("args") or {}).get("al_tol", 0.02)
        if ax.get("al") is not None and abs(ax["al"] - al_target) > al_tol * al_target:
            flags.append(f"AgentX synthetic AL {ax['al']} outside {al_tol * 100:.0f}% of {al_target}")
    fe = ((ax.get("state_after") or {}).get("frontend") or {})
    if fe.get("chat_no_limit"):
        flags.append(f"{fe['chat_no_limit']} chat requests without a token limit (reserved max_context)")


if __name__ == "__main__":
    sys.exit(main())
