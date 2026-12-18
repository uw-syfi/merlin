"""The AgentX corpus as the agentx-harness replays it: trace plans, read at run time from a pinned weka corpus (no
corpus content lives in the repository), and the harness's seeded start points. Shared by every model stack's
simulator (first written for GLM-5.3-Flash's glm-agentx-uc-c32 calibration 002).

Two corpora are pinned: the uncapped one (`CORPUS`, GLM's 1M-context runs) and the 256k-capped one (`CORPUS_256K`,
the aiperf public dataset `semianalysis_cc_traces_weka_062126_256k` that 262k-context models replay).

The harness (agentx-harness 1.0.13, aiperf scenario `agentx`, loader `semianalysis_cc_traces_weka`) turns each corpus
trace into a tree of replay streams; this module rebuilds that tree with the loader's rules:
  - the selection: the first `entries` traces of the file (sorted by id; the task's --conversation-num-dataset-entries);
  - the root stream: the trace's top-level requests in (t, index) order, minus the flat worker chains split off by the
    hash-id LCP chain detection (phase 1: extend the deepest finished same-model tail that is a full prefix, else
    fork; phase 2: splice compaction seams back), with a leading prefix-disjoint preamble re-attached to the root;
  - subagent streams: each subagent entry's inner requests, split by the same detection into sibling child streams;
  - branches: subagents (and, separately, flat chains) grouped by (the last root turn before them = the spawning turn,
    the first later root turn at or after their recorded end = the join turn; None: background), dispatched with the
    spawning turn when recorded as starting before it ended, else when it completes (`agentx_harness`);
  - per-stream delays: the recorded idle gap t_k - (t_{k-1} + api_{k-1}), at least 0 (end to start);
  - the cross-stream frontier: a request also waits for every other stream's latest request recorded as finished
    before it started (replay_dependencies.infer_cross_stream_predecessors), within its replay scope (the root and its
    flat chains; each subagent and its own chains);
  - t*: per lane, uniform in [25 %, 75 %] of the trace's recorded time span, from numpy's PCG64 seeded with
    sha256(f"{seed}:{trace_id}:{lane}") (reproduced bit-exactly here in pure Python: `Pcg64`).
Requests keep the corpus' input and output lengths (the measured ISL is the corpus' plus the chat template, +23 tokens
median on j40; the measured OSL equals the corpus' on 99.8 % of the requests) and their hash ids (64-token blocks)
become the prompt's token ids, so the prefix cache sees the corpus' sharing.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

CORPUS_REPO = "semianalysisai/cc-traces-weka-062126"
CORPUS_REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
CORPUS_SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"  # traces.jsonl (the HF LFS blob)
BLOCK = 64  # the corpus' block_size (tokens per hash id)
START_LO, START_HI = 0.25, 0.75  # the agentx scenario's trajectory start ratios
SEED = 42  # the agentx scenario's random_seed
JOIN_EPS_S = 1e-3
EPS_S = 1e-6
SEAM_MAX_GAP_S = 3600.0
SEAM_MIN_OVERLAP = 0.5
TITLE_GEN_MAX_OUT = 64




@dataclass(frozen=True)
class CorpusSpec:
    """A pinned corpus file: its name, the sha256 of its traces.jsonl, and (when it is a Hugging Face dataset) the
    repository and revision the harness downloads it from."""
    name: str
    sha256: str
    repo: str | None = None
    revision: str | None = None
    traces: int | None = None  # rows in the file


CORPUS = CorpusSpec("cc-traces-weka-062126", CORPUS_SHA256, CORPUS_REPO, CORPUS_REVISION, 393)
# The 256k variant (aiperf `--public-dataset semianalysis_cc_traces_weka_062126_256k`): the same 393 traces keeping only
# the requests whose input fits 256k tokens (68,266 of 98,827; max 255,808, p50 88,768, p90 204,288 input tokens). No
# Hugging Face snapshot path is pinned: pass its traces.jsonl (--corpus).
CORPUS_256K = CorpusSpec("semianalysis_cc_traces_weka_062126_256k",
                         "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef", traces=393)


def default_corpus_path(spec: CorpusSpec = CORPUS) -> Path:
    """The pinned corpus in the Hugging Face hub cache (where the harness downloads it)."""
    if spec.repo is None or spec.revision is None:
        raise FileNotFoundError(f"corpus {spec.name} has no Hugging Face snapshot path: pass its traces.jsonl")
    hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return (hf_home / "hub" / f"datasets--{spec.repo.replace('/', '--')}" / "snapshots" / spec.revision
            / "traces.jsonl")


# ----------------------------------------------------------------------------------------------------------- seeding
_M32, _M64, _M128 = (1 << 32) - 1, (1 << 64) - 1, (1 << 128) - 1
_PCG_MULT = 0x2360ED051FC65DA44385DF649FCCF645


def _seed_words(seed: int) -> list[int]:
    """numpy SeedSequence(seed).generate_state(4, uint64): pool size 4, no spawn key."""
    ent = []
    while True:
        ent.append(seed & _M32)
        seed >>= 32
        if not seed:
            break
    h = 0x43B0D7E5

    def hashmix(v: int) -> int:
        nonlocal h
        v = (v ^ h) & _M32
        h = (h * 0x931E8875) & _M32
        v = (v * h) & _M32
        return v ^ (v >> 16)

    def mix(x: int, y: int) -> int:
        r = (0xCA01F9DD * x - 0x4973F715 * y) & _M32
        return r ^ (r >> 16)

    pool = [hashmix(ent[i] if i < len(ent) else 0) for i in range(4)]
    for s in range(4):
        for d in range(4):
            if s != d:
                pool[d] = mix(pool[d], hashmix(pool[s]))
    for s in range(4, len(ent)):
        for d in range(4):
            pool[d] = mix(pool[d], hashmix(ent[s]))
    hb, w = 0x8B51F9DD, []
    for i in range(8):
        v = (pool[i % 4] ^ hb) & _M32
        hb = (hb * 0x58F38DED) & _M32
        v = (v * hb) & _M32
        w.append(v ^ (v >> 16))
    return [w[2 * i] | (w[2 * i + 1] << 32) for i in range(4)]


class Pcg64:
    """numpy.random.default_rng(seed) (PCG64, XSL-RR output), bit-exact for `random` and `uniform`."""

    def __init__(self, seed: int):
        v = _seed_words(seed)
        self.inc = ((((v[2] << 64) | v[3]) << 1) | 1) & _M128
        self.state = 0
        self._step()
        self.state = (self.state + ((v[0] << 64) | v[1])) & _M128
        self._step()

    def _step(self) -> None:
        self.state = (self.state * _PCG_MULT + self.inc) & _M128

    def next64(self) -> int:
        self._step()
        s = self.state
        x, rot = ((s >> 64) ^ s) & _M64, s >> 122
        return ((x >> rot) | (x << ((64 - rot) & 63))) & _M64

    def random(self) -> float:
        return (self.next64() >> 11) * (1.0 / 9007199254740992.0)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.random()


def lane_seed(base: int, trace_id: str, lane: int) -> int:
    """aiperf trajectory_source._seed_for_trace_lane."""
    return int.from_bytes(hashlib.sha256(f"{base}:{trace_id}:{lane}".encode()).digest()[:8], "big")


# ------------------------------------------------------------------------------------------------------------ plans
@dataclass
class Turn:
    t: float  # recorded start (s, the root trace's clock)
    end: float  # t + api_time (missing or negative api_time: 0)
    isl: int
    osl: int  # max_tokens: the recorded output, at least 1
    hashes: tuple[int, ...]
    model: str | None
    src: tuple[int, int]  # (outer index, inner index or -1)


@dataclass
class Stream:
    sid: int  # 0: the root
    kind: str  # main | sa | fa
    turns: list[Turn]
    branch: int | None = None
    offset_s: float = 0.0  # turn 0's recorded offset from its branch's start
    scope: str = ""  # the frontier's scope: "" for the root and its flat chains, a subagent's agent id for its chains


@dataclass
class Branch:
    spawn_turn: int  # root turn that spawns the branch (when sent, or when completed: `agentx_harness`)
    join_turn: int | None  # root turn gated on all its streams (None: background)
    start: float
    streams: list[int] = field(default_factory=list)


@dataclass
class TracePlan:
    trace_id: str
    streams: list[Stream]
    branches: list[Branch]
    spawns: dict[int, list[int]]  # root turn -> branches it spawns
    joins: dict[int, list[int]]  # root turn -> branches it waits for
    preds: dict[tuple[int, int], tuple[tuple[int, int], ...]]  # cross-stream frontier
    t_lo: float
    t_hi: float

    def delay_s(self, sid: int, k: int) -> float:
        """The recorded end-to-start gap before turn k of stream sid (turn 0 of a child: its branch offset)."""
        st = self.streams[sid]
        if k == 0:
            return st.offset_s
        prev, cur = st.turns[k - 1], st.turns[k]
        return max(0.0, cur.t - prev.end)


def _lcp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    lo, hi = 0, min(len(a), len(b))
    if hi and a[:hi] == b[:hi]:
        return hi
    while lo < hi:  # a[:lo] == b[:lo] and a[:hi] != b[:hi]
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class _Chain:
    __slots__ = ("reqs", "fork_parent", "fork_outer", "depth", "fork_t", "spliced", "tail_outer", "tail", "tail_end",
                 "tail_model")

    def __init__(self, fork_parent=None, fork_outer=None, depth=0, fork_t=0.0):
        self.reqs: list[tuple[int, Turn]] = []
        self.fork_parent, self.fork_outer, self.depth, self.fork_t = fork_parent, fork_outer, depth, fork_t
        self.spliced: int | None = None
        self.tail_outer, self.tail, self.tail_end, self.tail_model = -1, (), 0.0, ""


def _split_preamble(items: list[tuple[int, Turn]]) -> tuple[list, list]:
    """weka_trace._split_off_preamble: a leading prefix-disjoint request (title generation or a fully block-disjoint
    one-shot) does not found the main chain."""
    if len(items) < 2:
        return [], items
    ordered = sorted(items, key=lambda it: (it[1].t, it[0]))
    oi, req = ordered[0]
    if not req.hashes:
        return [], items
    rest = ordered[1:]
    if any(o.hashes and o.hashes[0] == req.hashes[0] for _, o in rest):
        return [], items
    if req.osl > TITLE_GEN_MAX_OUT:
        blocks: set[int] = set()
        for _, o in rest:
            blocks.update(o.hashes)
        if not blocks.isdisjoint(req.hashes):
            return [], items
    return [(oi, req)], sorted(rest, key=lambda it: it[0])


def detect_chains(items: list[tuple[int, Turn]]) -> tuple[list[tuple[int, Turn]], list[list[tuple[int, Turn]]]]:
    """weka_agent_chains.detect_agent_chains on (index, request) pairs, with the loader's preamble rule: returns the main
    chain (preamble re-attached, (t, index) order) and the worker chains (by first request)."""
    preamble, normals = _split_preamble(items)
    if not normals:
        return sorted(preamble, key=lambda it: (it[1].t, it[0])), []
    ordered = sorted(normals, key=lambda it: (it[1].t, it[0]))
    chains: list[_Chain] = []
    chain_of: dict[int, int] = {}
    forks_by_tail: dict[int, list[int]] = {}
    req_by: dict[int, Turn] = {}

    def append(ci: int, oi: int, r: Turn) -> None:
        c = chains[ci]
        c.reqs.append((oi, r))
        chain_of[oi] = ci
        if r.hashes:
            c.tail_outer, c.tail, c.tail_end, c.tail_model = oi, r.hashes, r.end, r.model or ""

    for oi, r in ordered:  # phase 1
        req_by[oi] = r
        if not r.hashes:
            if not chains:
                chains.append(_Chain())
            chains[0].reqs.append((oi, r))
            chain_of[oi] = 0
            continue
        if not chains:
            chains.append(_Chain())
            append(0, oi, r)
            continue
        best, best_len, hn = None, -1, len(r.hashes)
        for ci, c in enumerate(chains):
            tl = len(c.tail)
            if tl == 0 or tl > hn or tl <= best_len or c.tail_model != (r.model or ""):
                continue
            if c.tail_end > r.t + EPS_S or c.tail[-1] != r.hashes[tl - 1]:
                continue
            if r.hashes[:tl] == c.tail:
                best, best_len = ci, tl
        if best is not None:
            append(best, oi, r)
            continue
        parent, key = None, (0, 0)
        for ci, c in enumerate(chains):
            if c.tail:
                d = _lcp(c.tail, r.hashes)
                if d and (d, len(c.tail)) > key:
                    parent, key = ci, (d, len(c.tail))
        if parent is None and all(not c.tail for c in chains):
            append(0, oi, r)
            continue
        fork_outer = chains[parent].tail_outer if parent is not None else None
        chains.append(_Chain(parent, fork_outer, key[0], r.t))
        append(len(chains) - 1, oi, r)
        if fork_outer is not None and key[0] > 0:
            forks_by_tail.setdefault(fork_outer, []).append(len(chains) - 1)

    alias: dict[int, int] = {}

    def resolve(i: int) -> int:
        while i in alias:
            i = alias[i]
        return i

    def last_hash_outer(c: _Chain) -> int | None:
        for oi, r in reversed(c.reqs):
            if r.hashes:
                return oi
        return None

    keys = sorted(forks_by_tail)
    processed: set[int] = set()
    while keys:  # phase 2: join seams
        fo = keys.pop(0)
        if fo in processed:
            continue
        processed.add(fo)
        owner = resolve(chain_of[fo])
        oc = chains[owner]
        if last_hash_outer(oc) != fo:
            continue
        tail_req = req_by[fo]
        registered = [ci for ci in forks_by_tail[fo] if chains[ci].spliced is None]
        cands = []
        for ci in registered:
            c = chains[ci]
            first = c.reqs[0][1]
            if c.depth <= 0 or tail_req.end > first.t + EPS_S or (first.model or "") != (tail_req.model or ""):
                continue
            if tail_req.hashes and (first.t - tail_req.end > SEAM_MAX_GAP_S
                                    and c.depth / len(tail_req.hashes) < SEAM_MIN_OVERLAP):
                continue
            cands.append(ci)
        if not cands:
            continue
        el = max(cands, key=lambda ci: (chains[ci].depth, -chains[ci].fork_t, -ci))
        tgt = chains[el]
        oc.reqs.extend(tgt.reqs)
        for oi, _ in tgt.reqs:
            chain_of[oi] = owner
        tgt.spliced = owner
        alias[el] = owner
        new_tail = last_hash_outer(oc)
        if new_tail is None:
            continue
        nt_hash, rekeyed = req_by[new_tail].hashes, False
        for ci in registered:
            c = chains[ci]
            if ci == el or c.spliced is not None:
                continue
            d = _lcp(nt_hash, c.reqs[0][1].hashes)
            if d <= 0:
                continue
            c.fork_outer, c.depth, c.fork_parent = new_tail, d, owner
            forks_by_tail.setdefault(new_tail, []).append(ci)
            rekeyed = True
        if rekeyed:
            processed.discard(new_tail)
            bisect.insort(keys, new_tail)

    main = resolve(chain_of[ordered[0][0]])
    workers = [i for i, c in enumerate(chains) if c.spliced is None and i != main]
    workers.sort(key=lambda i: (chains[i].reqs[0][1].t, chains[i].reqs[0][0]))
    main_reqs = chains[main].reqs
    if preamble:
        main_reqs = preamble + main_reqs
    return sorted(main_reqs, key=lambda it: (it[1].t, it[0])), [chains[i].reqs for i in workers]


def _turn(r: dict, src: tuple[int, int], t: float | None = None) -> Turn:
    t = float(r["t"]) if t is None else t
    api = r.get("api_time")
    api = float(api) if isinstance(api, (int, float)) and api == api and api >= 0 and api != float("inf") else 0.0
    return Turn(t=t, end=t + api, isl=int(r.get("in") or 0), osl=max(1, int(r.get("out") or 0)),
                hashes=tuple(r.get("hash_ids") or ()), model=r.get("model"), src=src)


def build_plan(trace: dict) -> TracePlan:
    """One corpus trace (a parsed traces.jsonl row) -> its replay tree."""
    tops: list[tuple[int, Turn]] = []
    subs: list[tuple[int, dict]] = []
    for oi, r in enumerate(trace["requests"]):
        if r.get("type") == "subagent":
            subs.append((oi, r))
        else:
            tops.append((oi, _turn(r, (oi, -1))))
    main, workers = detect_chains(tops) if len(tops) > 1 else (sorted(tops, key=lambda it: (it[1].t, it[0])), [])
    streams = [Stream(0, "main", [r for _, r in main])]
    pos_of = {oi: k for k, (oi, _) in enumerate(main)}
    t_of = {oi: r.t for oi, r in main}
    branches: list[Branch] = []
    spawns: dict[int, list[int]] = {}
    joins: dict[int, list[int]] = {}

    def join_after(after_outer: int, end: float) -> int | None:
        for oi in sorted(pos_of):
            if oi > after_outer and t_of[oi] + JOIN_EPS_S >= end:
                return pos_of[oi]
        return None

    def add_branch(key, start, child_streams, groups):
        if key not in groups:
            groups[key] = len(branches)
            branches.append(Branch(spawn_turn=key[0], join_turn=key[1], start=start))
            spawns.setdefault(key[0], []).append(groups[key])
            if key[1] is not None:
                joins.setdefault(key[1], []).append(groups[key])
        b = branches[groups[key]]
        b.start = min(b.start, start)
        for st in child_streams:
            st.sid, st.branch = len(streams), groups[key]
            streams.append(st)
            b.streams.append(st.sid)

    sa_groups: dict = {}
    for so, e in subs:
        preceding = max((k for oi, k in pos_of.items() if oi < so), default=None)
        if preceding is None:
            continue  # no spawning parent turn: the loader drops the subagent
        et = float(e["t"])
        inner = []
        for ii, x in enumerate(e.get("requests") or ()):
            xt = float(x["t"])
            inner.append((ii, _turn(x, (so, ii), et + xt if xt + JOIN_EPS_S < et else xt)))
        dur = e.get("duration_ms")
        if isinstance(dur, (int, float)) and dur == dur:
            sa_end = et + max(0.0, dur / 1000.0)
        else:
            sa_end = max((r.end for _, r in inner), default=et)
        if not inner:
            continue
        m, ws = detect_chains(inner) if len(inner) > 1 else (inner, [])
        scope = f"sa:{e.get('agent_id') or so}"
        children = [Stream(0, "sa", [r for _, r in m], scope=scope)] + [Stream(0, "fa", [r for _, r in w], scope=scope)
                                                                         for w in ws]
        add_branch((preceding, join_after(so, sa_end)), et, children, sa_groups)
    fl_groups: dict = {}
    for w in workers:
        first = w[0][0]
        preceding = max((k for oi, k in pos_of.items() if oi < first), default=0)
        end = max(r.end for _, r in w)
        add_branch((preceding, join_after(first, end)), w[0][1].t,
                   [Stream(0, "fa", [r for _, r in sorted(w, key=lambda it: (it[1].t, it[0]))])], fl_groups)
    for st in streams[1:]:
        st.offset_s = max(0.0, st.turns[0].t - branches[st.branch].start)
    ts = [tr.t for st in streams for tr in st.turns]
    return TracePlan(trace["id"], streams, branches, spawns, joins, _frontier(streams), min(ts), max(ts))


def _frontier(streams: list[Stream]) -> dict[tuple[int, int], tuple[tuple[int, int], ...]]:
    """replay_dependencies.infer_cross_stream_predecessors per replay scope (weka_trace._replay_scope_for_session: the
    root with its flat chains; each subagent with its own chains). Measured: on j17 / j21 / j23 / j34 / j37 / j40 / j42
    no flat or root request starts before a same-scope frontier request has finished, while ~50 % of the subagent turns
    start before a sibling subagent's request recorded as finished earlier (a different scope) has finished."""
    out: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    if len(streams) < 2:
        return out
    for st in streams:
        for k, tr in enumerate(st.turns):
            front = []
            for o in streams:
                if o.sid == st.sid or o.scope != st.scope:
                    continue
                best = None
                for j, c in enumerate(o.turns):
                    if c.t < tr.t and c.end <= tr.t:
                        if best is None or (c.end, c.t, j) > (best[2], best[1], best[0][1]):
                            best = ((o.sid, j), c.t, c.end)
                if best is not None:
                    front.append(best)
            keep = tuple(sorted(a[0] for a in front if not any(a[1] < b[1] and a[2] <= b[1] for b in front if b is not a)))
            if keep:
                out[(st.sid, k)] = keep
    return out


def load_corpus(path: Path | str | None = None, entries: int | None = None, *, verify: bool = True,
                spec: CorpusSpec | None = None) -> list[dict]:
    """The first `entries` traces of the pinned corpus file (raw rows). verify: check the file's sha256 against the
    pinned one: the default path's always, an explicit path's only when `spec` names the corpus it must be (a test
    corpus is not a pinned one)."""
    p = Path(path) if path is not None else default_corpus_path(spec or CORPUS)
    if not p.exists():
        raise FileNotFoundError(f"AgentX corpus not found at {p}: download {CORPUS_REPO}@{CORPUS_REVISION} "
                                "(the agentx-harness cache) or pass --corpus")
    want = (spec or CORPUS).sha256 if path is None else (spec.sha256 if spec is not None else None)
    if verify and want is not None:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            raise ValueError(f"{p}: sha256 {h.hexdigest()} is not the pinned corpus' {want}")
    rows = []
    with p.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if entries is not None and len(rows) >= entries:
                    break
    return rows


def t_star(plan: TracePlan, lane: int, seed: int = SEED) -> float:
    """The lane's snapshot time (s, the trace's clock): aiperf's uniform draw in ms over [25 %, 75 %] of the span."""
    lo_ms, hi_ms = plan.t_lo * 1000.0, plan.t_hi * 1000.0
    a, b = lo_ms + START_LO * (hi_ms - lo_ms), lo_ms + START_HI * (hi_ms - lo_ms)
    return Pcg64(lane_seed(seed, plan.trace_id, lane)).uniform(a, b) / 1000.0
