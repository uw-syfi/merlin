"""Replicated, deterministic per-replica scheduler (pure Python: no torch, no clocks).

Every rank of a replica owns one `ReplicaScheduler` and feeds it the same event batches and the same greedy ids at the
same step boundaries, so every rank plans the same steps (the engine's collectives require identical launches).
Time-based decisions (the wave quiet window) are made by the leader only and reach the scheduler as events.

Policy, decode-protected waves with a lockstep first token:
- `add` events wait in a FIFO until the replica holds no request at all; then all waiting requests are admitted at
  once (one wave), each to the least-loaded DP group (ties to the lowest index), at most `max_rows` per group.
- A request of L >= 2 prompt tokens prefills only `prompt[:L-1]`; the wave's first decode step feeds the last prompt
  token at position L-1 and its output is generated token 1, so every request of a wave gets its first token from the
  same decode step and decodes in lockstep (the prefill head output of a chunk ending at L-2 is never used). A
  one-token prompt prefills it (a slot's KDA state is reset only by a chunk starting at 0) and the prefill emits token 1.
- A replica step is a prefill step while any admitted request still has prefill left: one chunk per group,
  round-robin over the group's prefilling requests. Only when every admitted request has finished its prefill do
  decode steps run, so no prefill chunk ever runs while a request of the replica is decoding (`steps_mixed` stays 0).
- A request finishes on EOS (counted in its tokens) unless `ignore_eos`, or at `max_tokens`; `cancel` frees its slot
  at the next step boundary.

Plan 4 (i15), pipelined decode: `plan_next(plan)` plans decode step n+1 from step n's plan BEFORE step n's ids are known
(the worker launches it, tokens gathered on device from step n's output, then collects step n). Its rows are step n's
rows that are still live and will not reach `max_tokens` at step n, in the same order (`Plan.src`: each row's index in
step n's group batch); a row that ends at step n on EOS (or is cancelled while step n+1 is in flight) is a "zombie" of
step n+1: `apply_tokens` drops its token (its request has already finished; nothing more is emitted) and its one extra
state write lands in its own slot, which only a later wave reuses (admission waits for an empty replica and the worker
collects the in-flight step before it launches anything else). `plan_next` returns None (the worker then plans the next
step synchronously) when no row continues or the decode row bucket would change.

AgentX stage 0 (`continuous=True`, the AGENTX_* profiles; design study 001 section 5): continuous admission and a
token arena.
- An `add` is admitted as soon as some DP group has a free request slot and room in its DSA token arena
  (`EngineConfig.arena_tokens`) for the request's whole span (prompt + max_tokens + the verify's overshoot, rounded up
  to whole 2048-token pages: `Seq.base`, `Seq.alloc`), to the least-loaded such group (ties to the lowest index), in
  FIFO order (a request that fits nowhere yet holds the queue: no starvation of long prompts). Finishing or cancelling
  frees the slot and the pages at once. A zombie row's writes (a request that ended while a later iteration was in
  flight) land before anything a later request writes there: the device runs launches in order, and a newly admitted
  request only prefills after the in-flight work.
- AgentX stage 1 (`prefix`, the AGENTX_* profiles): the arena is managed by a `prefix_cache.PrefixCache` (prefix reuse
  across requests inside each DP group: see that module). An admitted request may start its prefill at a reuse point r
  > 0 (`Seq.cached`), after the ops its admission queued (an arena page copy, the restore of a KDA snapshot into its
  slot) have run; its prefill splits a chunk at its safe point S (`Seq.snap_at`) and queues the KDA snapshot of S. The
  queued ops ride the next plan the scheduler hands out (`Plan.ops`, per group, run by the engine before the plan's
  step). Finishing / cancelling hands the request's extent back to the cache (pages past its snapshot are freed).
- Prefill chunks and decode steps / iterations alternate while both have work: a prefill step, then one decode step
  (or MTP iteration), then the next prefill step, ...; `prefill_pending()` tells the worker to stop pipelining so that
  the next step is planned synchronously. A request's first decode step (or fresh MTP iteration, whose other blocks
  restart from host state with dummy drafts) follows its last prefill chunk.
- glm-agentx-c22 plan 5, cross-group prefill coalescing (`coalesce=(G, H)`, H > 0; None / H 0: the alternation above
  alone): while some request decodes, a prefill step starts only when >= G DP groups have a pending chunk, or some
  pending chunk has waited >= H decode iterations (`Seq.held`, counted when an iteration is APPLIED, so it is the same
  on every rank: no clocks), or nothing decodes. Until then `prefill_pending()` is False, so the pipelined decode /
  spec iterations keep running (one iteration in flight: a chunk is planned at most H + 2 iterations after it became
  ready). When a prefill step runs, every group with a pending chunk joins it, as before. SchedStats counts the steps
  by active groups, the real against the shape's rows, the tail steps (longest chunk <= TAIL_ROWS) and the decode
  iterations run while a chunk was held (held_iters).
- glm-agentx-uc-c32 plan 6 (plan 2's host tier with plan 3's coalescing): queued host-tier copies (spill / fill and
  their snapshot ops, HOST_COPY_KINDS) never ride a pipelined step. While the hold keeps chunks back, decode stays
  pipelined, so an admission's fills (or an eviction's spills) would otherwise run while the previous step is still in
  flight; instead `plan_next` / `plan_spec_next` return None when such ops are queued, the in-flight step is collected,
  and the ops run before the next synchronously planned step (a held decode / spec iteration or the coalesced prefill),
  as with the plain alternation: every fill has landed before the prefill that reads its pages, and the staging copies
  never overlap a step's buffers. A pure function of scheduler state, so every rank decides alike.

The latency layout's cross-half wavefront prefill (`xhalf`; C1, `EngineConfig.prefill_xhalf`; glm5-trn2 00974375 plan 6):
a request on a half-0 group 2 pg whose prefill is exactly two chunks (chunk < pre <= 2 chunk) and has not started,
while the half-1 group 2 pg + 1 of the same DP group holds no request, prefills both chunks in ONE step: chunk 1 as
group 2 pg's item and chunk 2 as group 2 pg + 1's item with `follow` set (same slot, the sequential chunk 2's tokens
and nxt); the engine runs them as a layer wavefront across the halves. Group 2 pg + 1 holds no Seq for it (its plan
entry is None); the step's shape is the sequential chunk 2's. Stats: xhalf_steps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

from .prefix_cache import safe_point
from .settings import CHUNK  # the default prefill chunk (round 13: 4096)

# gpu-mtp plan 4 stage 3 (MTP k = 1, engine/spec.py): with `spec` the decode phase of a wave runs speculative
# ITERATIONS instead of decode steps. One iteration per launch verifies every live request's draft (2 rows per
# request: pair i of a DP group = request slot i + 1) and commits a + 1 tokens (a in {0, 1}, decided on device). The
# worker keeps one iteration in flight: `plan_spec_next(prev)` plans iteration n + 1 before n's tokens are read (live
# = not done and n_out + 1 < max_tokens with the n_out known; a pair whose request ends at n (EOS, or 2 tokens reaching
# max_tokens) rides n + 1 as a zombie: its tokens are dropped and it is not counted), and `apply_spec(plan, info)`
# commits n's tokens, truncated at EOS / max_tokens. The planning reads only committed (read-back) state, so it is
# the same in both accept modes; the synthetic mode only fills each planned pair's a_in from `SynAccept`.


class SynAccept:
    """Deterministic error diffusion of the synthetic acceptance (task glm-8k1k-i15-gpu-mtp, GLM_MTP_ACCEPT=synthetic):
    each planned verify of a live pair commits n = clamp(round(AL (S + 1) - C), 1, k + 1) tokens (a = n - 1), S / C
    the run's counted verify steps / committed tokens plus the planned, not yet read iterations' (pending). When an
    iteration is read, its pending share is replaced by what it really counted (zombies and truncated steps included),
    so C / S stays within ~1 / S of AL. A fresh request's first verify (dummy draft) commits 1 (a 0)."""

    def __init__(self, al: float, k: int = 1):
        assert k >= 1 and 1.0 <= al <= k + 1, (k, al)
        self.al, self.k = float(al), k
        self.steps = self.committed = 0  # counted (read) totals
        self.p_steps = self.p_comm = 0  # planned, not yet read

    def plan_a(self, dummy: bool) -> int:
        n = 1 if dummy else int(self.al * (self.steps + self.p_steps + 1) - (self.committed + self.p_comm) + 0.5)
        n = min(max(n, 1), self.k + 1)
        self.p_steps += 1
        self.p_comm += n
        return n - 1

    def settle(self, planned_steps: int, planned_comm: int, steps: int, committed: int) -> None:
        self.p_steps -= planned_steps
        self.p_comm -= planned_comm
        self.steps += steps
        self.committed += committed


class PrefillChunk(NamedTuple):  # duck-types engine.PrefillItem
    slot: int
    start: int
    ids: list
    nxt: int = 0  # gpu-mtp plan 4 stage 3c: the prompt token after the chunk (the MTP fill's last row; 0 if none)
    base: int = 0  # AgentX stage 0: the request's arena offset (0 without an arena)
    follow: bool = False  # the half-1 chunk of a cross-half wavefront pair (module docstring; engine.PrefillItem)


class DecodeRow(NamedTuple):  # duck-types engine.DecodeRow
    slot: int
    pos: int
    token: int
    base: int = 0  # AgentX stage 0: the request's arena offset


# plan 6: host-tier ops that move device data (xexport / ximport: issue 19 xmove through host shm, sim-only)
HOST_COPY_KINDS = ("spill", "spill_snap", "fill", "fill_snap", "xexport", "xexport_snap", "ximport", "ximport_snap")
TAIL_ROWS = 128  # plan 5: a prefill step whose longest chunk has at most this many rows is a tail step (SchedStats)
ARENA_PAGE = 2048  # = glmflash.neuron.ops.dsa.ARENA_PAGE (no torch import here): the arena allocation granule
ARENA_SCRATCH = 2048  # = dsa.ARENA_SCRATCH: tokens [0, 2048) of every arena are the padded rows' scratch


def arena_span(n_prompt: int, max_tokens: int, k: int, gran: int = ARENA_PAGE) -> int:
    """Arena tokens a request may write: every position < prompt + max_tokens, plus the verify's overshoot (the last
    iteration's k + 1 rows and one zombie iteration), rounded up to whole allocation granules (pages; AgentX stage 3a:
    stripes of arena_cp pages on a CP-striped arena)."""
    need = n_prompt + max_tokens + 2 * (k + 1) + 8
    return -(-need // gran) * gran


@dataclass(eq=False)
class Seq:
    rid: int
    prompt: list
    max_tokens: int
    ignore_eos: bool
    group: int = -1
    slot: int = -1
    pre: int = 0  # prompt tokens to prefill: L - 1 (the first decode step feeds the last one), or L when L == 1
    pos: int = 0  # prompt tokens prefilled so far
    n_out: int = 0  # generated tokens, EOS included
    last: int = 0  # the token the next decode step feeds: prompt[-1] first, then the last generated token
    done: bool = False  # finished or cancelled (plan 4: a pipelined step's row of a done request is a zombie)
    kj: int = 0  # gpu-mtp plan 4: index (0 .. KDA_RING - 1) of the request's current KDA slot among its own (host mirror)
    tail: bool = False  # gpu-mtp plan 4 stage 3c: prefilled prompt[:L - 2]; its first iteration is the prompt-tail pair
    base: int = 0  # AgentX stage 0: the request's arena offset (a multiple of ARENA_PAGE)
    alloc: int = 0  # AgentX stage 0: its arena tokens (0: none held)
    safe: int = 0  # AgentX stage 1: prompt tokens before the chat template's generation prompt (the snapshot bound)
    salt: object = None  # AgentX stage 1: the request's cache_salt (reuse only between equal salts)
    entry: object = None  # AgentX stage 1: its prefix_cache.Entry (the arena extent it writes)
    snap_at: int = 0  # AgentX stage 1: the position whose KDA state it snapshots (0: none)
    cached: int = 0  # AgentX stage 1: the reuse point its prefill started from (usage cached_tokens)
    place: object = None  # AgentX stage 1 debug (GLM_DEBUG_PLACE): the DP group the request must run in, None: any
    held: int = 0  # plan 5: decode iterations applied since its pending chunk became ready (admission / last chunk)


@dataclass
class Plan:
    kind: str  # "prefill" | "decode"
    seqs: list  # prefill: Seq | None per group; decode: list[Seq] per group
    items: list  # engine inputs: PrefillChunk | None per group; list[DecodeRow] per group
    shape: tuple  # (kind, T or B, C): the engine's compiled shape
    src: list | None = None  # plan 4 (`plan_next`): per group, each row's index in the previous step's group batch
    spec: dict | None = None  # gpu-mtp plan 4: the spec iteration's per-group pair arrays (see `_plan_spec`)
    ops: list | None = None  # AgentX stage 1: per group the prefix-cache ops to run before this plan's step
    held: bool = False  # plan 5: a decode / spec plan that runs because the coalescing hold kept a pending chunk back
    need_ids: bool = True  # a prefill step whose head ids are used (a prompt's last token is in it; the latency
    #   layout's prefill halves skip their cross-half id exchange otherwise)


@dataclass
class SchedStats:
    waves: int = 0
    wave_rows_total: int = 0  # requests admitted over all waves (wave_rows_mean = wave_rows_total / waves)
    steps_prefill: int = 0
    steps_decode: int = 0
    steps_mixed: int = 0  # steps carrying prefill chunks and decode rows together (never, by construction)
    unwarmed_shapes: int = 0
    max_rows_per_group: int = 0
    finished: int = 0
    cancelled: int = 0
    first_tokens_decode: int = 0  # first generated tokens from a decode step (prompt L >= 2)
    first_tokens_prefill: int = 0  # first generated tokens from a prefill head (prompt L == 1)
    wave_first_token_steps_max: int = 0  # max over waves of the decode steps that emitted a first token
    decode_ctx_hist: dict = field(default_factory=dict)  # decode context bucket -> steps
    steps_pipelined: int = 0  # plan 4: decode steps planned by `plan_next` (tokens fed on device)
    zombie_rows: int = 0  # plan 4: rows of pipelined steps whose request had already finished (token dropped)
    # gpu-mtp plan 4 (CANDIDATE_CONTRACT "MTP", /state.spec): verify steps of live requests (a zombie pair's is not
    # one), the tokens they appended (bonus included, truncation excluded), drafted = verify steps x k; per-a counts
    spec_verify_steps: int = 0
    spec_committed_tokens: int = 0
    spec_drafted_tokens: int = 0
    spec_accept_hist: list = field(default_factory=lambda: [0, 0])
    spec_iterations: int = 0
    # the latency layout's speculative iterations (a decode row's token LIST, `apply_tokens`): the same counters (a
    # list = one verify step of mtp_k drafts, committed = its tokens appended), plus the tokens of lists cut by EOS
    # / max_tokens (the worker debits them from the synthetic acceptance's error diffusion)
    spec_truncated_tokens: int = 0
    # glm-agentx-c22 plan 5 (prefill coalescing): prefill steps by active DP groups (index = groups - 1), the chunk rows
    # they carried (prefilled tokens) against the shape's rows (T x dp), steps whose longest chunk <= TAIL_ROWS, and
    # decode / spec iterations applied while the hold kept a pending chunk back
    prefill_steps_by_groups: list = field(default_factory=list)
    prefill_rows_real: int = 0
    prefill_rows_shape: int = 0
    tail_steps: int = 0
    held_iters: int = 0
    spec_rows_hist: dict = field(default_factory=dict)  # uc-c1 plan 3: verify row bucket B (plan 4: "Bs" solo) -> iters
    defer_steps: int = 0  # glm-agentx-c1-p90 plan 3: decode iterations run while a prefill was deferred
    defer_cap_hits: int = 0  # deferral spells that reached the cap (the alternation resumed)
    xhalf_steps: int = 0  # prefill steps that ran a cross-half wavefront pair (module docstring)
    # glm-agentx-uc-c32 plan 41: a P/D decode pool's admission telemetry (pd_sched.DecodeScheduler; empty elsewhere)
    admit: dict = field(default_factory=dict)


def rows_key(shape: tuple):
    """uc-c1 plan 4: a step shape's row bucket for the stats: B, or "<B>s" for a solo verify ("spec", B, C, "solo")."""
    return f"{shape[1]}s" if len(shape) > 3 and shape[3] == "solo" else shape[1]


class UnwarmedShape(AssertionError):
    pass


class ReplicaScheduler:
    def __init__(self, ecfg, eos_ids, *, chunk: int = CHUNK, max_rows: int | None = None, warmed=None,
                 strict: bool = False, on_admit=None, wave_capacity: int | None = None,
                 spec: dict | None = None, continuous: bool = False, prefix: dict | None = None,
                 coalesce: tuple[int, int] | None = None, defer_steps: int = 0, xhalf: bool = False):
        """spec (gpu-mtp plan 4): {"mode": "real" | "synthetic", "al": float} -> decode as MTP iterations (k =
        ecfg.mtp_k drafts; c8-mtp plan 1: k-generic). continuous (AgentX stage 0): continuous admission and the
        prefill / decode alternation (module docstring); the token arena follows `ecfg.arena_tokens`. prefix (AgentX
        stage 1, continuous + arena only): {"snaps": KDA snapshot slots per group (ecfg.kda_snaps), "copy": bool,
        "sticky": tokens, "align": snapshot alignment} -> prefix reuse (`prefix_cache.PrefixCache`). coalesce (plan 5,
        continuous only): (G, H) -> cross-group prefill coalescing (module docstring); None or H 0: off. The groups are
        the engine's `pgroups` (the latency layout: dp per prefill half, group v = DP group v // halves of half
        v % halves; else dp); the latency layout admits at most `wave_capacity()` requests (its one decode bucket; the
        rest wait in order). xhalf (`EngineConfig.prefill_xhalf`, two prefill halves): the cross-half wavefront pairs
        (module docstring)."""
        self.e = ecfg
        self.continuous = bool(continuous)
        # AgentX stage 3a: on a CP-striped arena (ecfg.arena_cp > 1) the scheduler addresses the LOGICAL arena of
        # arena_cp x arena_tokens tokens per group; extents and the scratch region are whole stripes (gran)
        self.cp = int(getattr(ecfg, "arena_cp", 1) or 1)
        self.gran = ARENA_PAGE * self.cp
        self.arena = int(getattr(ecfg, "arena_tokens", 0) or 0) * self.cp
        self.last_kind = None  # the kind of the last applied step ("prefill" | "decode"): the alternation
        # glm-agentx-c1-p90 plan 3: decode priority (continuous only); defer_n: decode iterations of the current deferral
        # spell (reset when no prefill is pending); past defer_steps the alternation resumes until the spell ends
        self.defer_steps = int(defer_steps) if continuous else 0
        self.defer_n = 0
        self.dp = ecfg.pgroups
        self.chunk = chunk
        self.xhalf = bool(xhalf) and ecfg.halves == 2 and not continuous
        self.max_rows = max_rows or max(ecfg.decode_buckets)
        self.eos = frozenset(eos_ids)
        self.warmed = None if warmed is None else frozenset(warmed)
        self.strict = strict
        self.on_admit = on_admit  # test-only hook (CPU stub engine): on_admit(group, slot, prompt) per admission
        self.wave_cap = wave_capacity  # plan 27: a C<N> profile's per-replica share of N (None: every group full)
        self.groups: list[list[Seq]] = [[] for _ in range(self.dp)]
        # c64-mtp plan 1: with MTP the verify's pair i is request slot i + 1, so a group's slots stop at the largest
        # spec bucket's pair count (C64: 8 pairs = 16 rows; R1 / C128: all 16 slots); the plain decode packs its rows
        # c16-mtp plan 1: k drafts -> k + 1 rows per request (EngineConfig.spec_slots)
        slot_end = ecfg.slots if spec is None else min(ecfg.slots, max(ecfg.spec_rows) // (ecfg.mtp_k + 1) + 1)
        self.free: list[list[int]] = [list(range(1, slot_end)) for _ in range(self.dp)]
        self.rr = [0] * self.dp
        # glm-agentx-uc-c32 plan 10: the prefill-only layout (EngineConfig.pd_prefill) picks each group's chunk
        # shortest-remaining-first (`_pick`), and nothing decodes there: no decode step is ever planned (a request
        # whose prefill is done waits in its slot for the hand-off to the decode replica)
        self.pd_prefill = bool(getattr(ecfg, "pd_prefill", False))
        self.waiting: deque[Seq] = deque()
        self.by_rid: dict[int, Seq] = {}
        self.wave_ft_steps = 0  # decode steps of the current wave that emitted a first token
        self.stats = SchedStats()
        self.stats.prefill_steps_by_groups = [0] * self.dp
        g_, h_ = coalesce if coalesce is not None else (1, 0)
        self.co_groups, self.co_iters = (max(1, int(g_)), max(0, int(h_))) if self.continuous else (1, 0)
        self.spec = spec
        self.space: list[list[list[int]]] = []  # AgentX stage 0: per group the free arena ranges [start, end), sorted
        if self.arena:
            k = int(getattr(ecfg, "mtp_k", 0) or 0)
            assert self.arena % self.gran == 0, (self.arena, self.gran)
            assert self.arena - self.gran >= arena_span(ecfg.cmax, 0, k, self.gran), (
                f"arena of {self.arena} tokens cannot hold one {ecfg.cmax}-token request")
            self.space = [[[self.gran, self.arena]] for _ in range(self.dp)]  # [0, gran): the scratch page(s)
        self.cache = None
        self.ops: list[list[tuple]] = [[] for _ in range(self.dp)]  # AgentX stage 1: ops for the next plan, per group
        self.admit_log: list[tuple] = []  # AgentX stage 1: (rid, cached tokens, DP group) per admission (leader reads)
        if prefix is not None:
            from .prefix_cache import STICKY, PrefixCache

            assert self.continuous and self.arena, "prefix reuse needs continuous admission and the token arena"
            self.cache = PrefixCache(self.dp, self.arena, int(prefix["snaps"]), sticky=int(prefix.get("sticky", STICKY)),
                                     copy=bool(prefix.get("copy", True)), align=int(prefix.get("align", 64)),
                                     gran=self.gran, host_bytes=int(prefix.get("host_bytes", 0)),
                                     page_bytes=int(prefix.get("page_bytes", 0)),
                                     snap_bytes=int(prefix.get("snap_bytes", 0)),
                                     xmove=bool(prefix.get("xmove", False)),  # (issue 19: sim-only)
                                     memo=bool(prefix.get("memo", True)),  # (issue 14: default on)
                                     host_pool_bytes=prefix.get("host_pool_bytes"),  # (plan 44: None, off)
                                     host_node_bytes=prefix.get("host_node_bytes"),  # (c64 plan 17: None, off)
                                     host_nodes=prefix.get("host_nodes", ()))
            self.space = self.cache.free  # (the cache owns the free lists)
            self.take_snapshots = bool(prefix.get("snapshots", True))
        self.syn = None
        if spec is not None:
            self.k = int(getattr(ecfg, "mtp_k", 0))
            assert self.k >= 1 and spec.get("k", self.k) == self.k and spec["mode"] in ("real", "synthetic"), (spec, ecfg)
            self.syn = SynAccept(spec["al"], self.k) if spec["mode"] == "synthetic" else None
            self.stats.spec_accept_hist = [0] * (self.k + 1)
        elif ecfg.decode_layout == "l64" and ecfg.mtp_k:  # the latency layout's speculative loop (`_emit_list`)
            self.stats.spec_accept_hist = [0] * (ecfg.mtp_k + 1)

    def reset_spec_accounting(self) -> None:
        """Start the synthetic error diffusion afresh (the worker calls it when serving starts)."""
        if self.syn is not None:
            self.syn = SynAccept(self.spec["al"], self.k)

    # ------------------------------------------------------------------ state
    def n_admitted(self) -> int:
        return sum(len(g) for g in self.groups)

    def idle(self) -> bool:
        """No request admitted or waiting: the next wave may start."""
        return not self.by_rid

    def wave_capacity(self) -> int:
        """Held requests that start a wave at once: `max_rows` per DP group, bounded by the group's request slots
        and (plan 27, a C<N> profile) by the replica's share of N. Admission itself still fills every group up to
        `max_rows`."""
        full = self.dp * min(self.max_rows, self.e.slots - 1)
        return full if self.wave_cap is None else min(full, self.wave_cap)

    # ------------------------------------------------------------------ events
    def apply_events(self, events) -> list[int]:
        """Apply one broadcast event batch; returns the rids whose state was released by a cancel (unknown rids
        included: a cancel may race with the request's own finish)."""
        freed = []
        for ev in events:
            kind = ev[0]
            if kind == "add":
                _, rid, prompt, max_tokens, ignore_eos = ev[:5]
                assert rid not in self.by_rid, rid
                assert len(prompt) >= 1, rid
                s = Seq(rid, list(prompt), int(max_tokens), bool(ignore_eos))
                # AgentX stage 1: ("add", ..., safe, salt): the prompt length before the generation prompt, cache salt
                s.safe = int(ev[5]) if len(ev) > 5 and ev[5] is not None else len(s.prompt)
                s.salt = ev[6] if len(ev) > 6 else None
                s.place = ev[7] if len(ev) > 7 else None  # (debug, GLM_DEBUG_PLACE: the DP group it must run in)
                s.pre = len(s.prompt) - 1 if len(s.prompt) >= 2 else len(s.prompt)
                if self._tail_pair(s):  # gpu-mtp plan 4 stage 3c: the prompt-tail pair
                    s.pre, s.tail = len(s.prompt) - 2, True
                self.by_rid[rid] = s
                self.waiting.append(s)
            elif kind == "cancel":
                freed.append(ev[1])
                self._cancel(ev[1])
        self._admit()
        return freed

    def _tail_pair(self, s: Seq) -> bool:
        """gpu-mtp plan 4 stage 3c: s prefills prompt[:L - 2] and its first MTP iteration verifies the prompt-tail
        pair (MTP iterations, L >= 3). glm-agentx-uc-c32 plan 15: the P/D pools' schedulers decide it from the
        deployment's MTP (pd_sched.py: the prefill pool runs no iteration, the decode pool's first one is the pair)."""
        return self.spec is not None and len(s.prompt) >= 3

    def _cancel(self, rid: int) -> None:
        s = self.by_rid.pop(rid, None)
        if s is None:
            return
        self.stats.cancelled += 1
        s.done = True
        if s.group < 0:
            self.waiting.remove(s)
            if self.cache is not None:
                self.cache.forget(rid)
        else:
            self.groups[s.group].remove(s)
            self.free[s.group].append(s.slot)
            self._release(s)

    # ------------------------------------------------------------------ AgentX stage 1: prefix reuse
    def _take_ops(self, plan):
        """Attach the queued prefix-cache ops to the plan about to be handed out (None passes through)."""
        if plan is not None and any(self.ops):
            plan.ops, self.ops = self.ops, [[] for _ in range(self.dp)]
        return plan

    def host_copies_queued(self) -> bool:
        """Plan 6: a queued op copies between the host tier and the device (the next plan must not be pipelined)."""
        return any(op[0] in HOST_COPY_KINDS for o in self.ops for op in o)

    def pending_ops(self) -> bool:
        return any(self.ops)

    def take_ops(self) -> list[list[tuple]] | None:
        """The queued ops without a plan (the worker runs them when no plan follows: an idle replica)."""
        if not any(self.ops):
            return None
        ops, self.ops = self.ops, [[] for _ in range(self.dp)]
        return ops

    def _admit_cached(self) -> None:
        """Continuous admission through the prefix cache (`PrefixCache.admit`): FIFO, except that a request waiting
        for its own group (a deep hit there) lets later requests into the other groups; a request with no room anywhere
        holds the rest of the queue (stage 0)."""
        placed = 0
        blocked: set[int] = set()
        keep: deque[Seq] = deque()
        while self.waiting:
            s = self.waiting.popleft()
            if None in blocked:
                keep.append(s)
                continue

            def ok(g, blocked=blocked, s=s):
                return (g not in blocked and bool(self.free[g]) and len(self.groups[g]) < self.max_rows
                        and (s.place is None or g == s.place))

            d = self.cache.admit(s.rid, s.prompt, s.salt, s.pre, self._need(s), ok)
            self._cache_ops()  # (spills of the entries the admission dropped: before its own ops)
            if d.kind == "wait":
                blocked.add(d.group)
                keep.append(s)
                continue
            g = d.group
            self.free[g].sort()  # lowest slot first (verify block i = slot i + 1)
            s.group, s.slot = g, self.free[g].pop(0)
            s.entry, s.base, s.alloc = d.entry, d.entry.base, d.entry.alloc
            s.pos = s.cached = d.r
            S = safe_point(s.safe, s.pre, self.cache.align)
            s.snap_at = S if S > d.r and self.take_snapshots else 0
            self._admit_ops(s, d.ops)
            self.groups[g].append(s)
            self.admit_log.append((s.rid, s.cached, g))
            if self.on_admit is not None:
                self.on_admit(g, s.slot, s.prompt, s.pos)
            placed += 1
        self.waiting = keep
        if placed:
            self.stats.waves += 1
            self.stats.wave_rows_total += placed

    def _admit_ops(self, s: Seq, ops: list) -> None:
        """Queue an admission's own ops (the restore's KDA slot: the request's own, its prefill writes KDA slot j 0)."""
        for op in ops:
            self.ops[s.group].append(op if op[0] not in ("restore", "fill_snap", "ximport_snap") else
                                     (op[0], op[1], self.e.kslot(s.slot, 0)))

    def _cache_ops(self) -> None:
        """Plan 2 (host tier): the ops the cache queued while dropping entries (spills, host frees), in order."""
        for g, o in enumerate(self.cache.take_ops()):
            self.ops[g] += o

    def _snapshot(self, s: Seq) -> None:
        idx = self.cache.snapshot(s.entry, s.pos)
        self._cache_ops()  # (the spill of an entry whose snapshot slot is reused: before the snap op)
        if idx is not None:
            self.ops[s.group].append(("snap", self.e.kslot(s.slot, 0), idx))

    # ------------------------------------------------------------------ AgentX stage 0: the token arena
    def _need(self, s: Seq) -> int:
        return arena_span(len(s.prompt), s.max_tokens, int(getattr(self.e, "mtp_k", 0) or 0), self.gran)

    def _fit(self, g: int, need: int) -> int | None:
        """First fit of `need` tokens in group g's arena -> base, or None."""
        for lo, hi in self.space[g]:
            if hi - lo >= need:
                return lo
        return None

    def _take(self, g: int, base: int, need: int) -> None:
        """Take [base, base + need) of group g's arena: the start of a free range (first fit) or a part inside one
        (plan 41: the decode-only admission's placement at the top of a free range)."""
        for i, (lo, hi) in enumerate(self.space[g]):
            if lo == base:
                if hi - lo == need:
                    del self.space[g][i]
                else:
                    self.space[g][i][0] = lo + need
                return
            if lo < base and base + need <= hi:
                self.space[g][i:i + 1] = [[lo, base]] + ([[base + need, hi]] if base + need < hi else [])
                return
        raise AssertionError((g, base, need, self.space[g]))

    def _release(self, s: Seq) -> None:
        """Return a request's arena pages (merged with its free neighbours)."""
        if self.cache is not None:  # AgentX stage 1: the extent goes back to the cache (kept while it has a snapshot)
            if s.entry is not None:
                self.cache.release(s.entry)
                s.entry = None
            s.alloc = 0
            return
        if not self.arena or not s.alloc:
            return
        sp = self.space[s.group]
        sp.append([s.base, s.base + s.alloc])
        sp.sort()
        merged = [sp[0]]
        for lo, hi in sp[1:]:
            if lo == merged[-1][1]:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        self.space[s.group] = merged
        s.alloc = 0

    def arena_free(self) -> list[int]:
        """Free arena tokens per group (0 without an arena; with prefix reuse: not held by any extent)."""
        if self.cache is not None:
            return self.cache.free_tokens()
        return [sum(hi - lo for lo, hi in sp) for sp in self.space] if self.arena else [0] * self.dp

    def prefill_pending(self) -> bool:
        """An admitted request has a chunk to prefill that may run now (the worker stops pipelining decode:
        alternation); plan 5: False while the coalescing hold keeps every pending chunk back."""
        pre = [self._pending(grp) for grp in self.groups]
        return any(pre) and not self._hold(pre, self._decoding())

    def _pending(self, grp: list) -> list:
        """The admitted requests of one group with a chunk that may run now (glm-agentx-uc-c64 plan 10: the prefill pool's
        scheduler leaves out a request whose host-tier reload has not landed)."""
        return [s for s in grp if s.pos < s.pre]

    def _decoding(self) -> bool:
        return self.continuous and not self.pd_prefill and any(s.pos >= s.pre and not s.done for grp in self.groups
                                                               for s in grp)

    def _pick(self, g: int, pending: list) -> Seq:
        """The request whose chunk DP group g runs next among its pending prefills (admission order): round-robin
        (`rr`), or on the prefill-only layout (plan 10) the shortest remaining prefill, ties to the earliest admitted.
        A pure function of scheduler state (every rank plans the same step)."""
        if self.pd_prefill:
            return min(pending, key=lambda s: s.pre - s.pos)
        return pending[self.rr[g] % len(pending)]

    def _hold(self, pre, decoding: bool) -> bool:
        """Plan 5: keep the pending chunks `pre` (per group) back for now: some request decodes, fewer than co_groups
        groups have a chunk and none has waited co_iters decode iterations. A pure function of scheduler state."""
        if not self.co_iters or not decoding or not any(pre):
            return False
        if sum(1 for p in pre if p) >= self.co_groups:
            return False
        return max(s.held for p in pre for s in p) < self.co_iters

    def _count_held(self, plan: Plan) -> None:
        """Plan 5, on an applied decode step / spec iteration: every pending chunk has waited one more iteration."""
        for grp in self.groups:
            for s in grp:
                if s.pos < s.pre and not s.done:
                    s.held += 1
        if plan.held:
            self.stats.held_iters += 1

    def streaming(self) -> bool:
        """An admitted request has finished its prefill and is not done (it emits tokens)."""
        return any(s.pos >= s.pre and not s.done for grp in self.groups for s in grp)

    def deferring(self) -> bool:
        """Plan 3: pending prefill waits behind a streaming request (decode priority, cap not reached)."""
        return bool(self.defer_steps) and self.defer_n < self.defer_steps and self.streaming() and self.prefill_pending()

    def prefill_due(self) -> bool:
        """A prefill step should be planned next (the worker stops pipelining decode)."""
        return self.prefill_pending() and not self.deferring()

    def _count_deferral(self) -> None:
        """After an applied step: end the deferral spell when no prefill is pending, else (a decode iteration) extend
        it while a request streams."""
        if not self.defer_steps:
            return
        if not any(s.pos < s.pre for grp in self.groups for s in grp):
            self.defer_n = 0
            return
        if self.last_kind != "decode":
            return
        if self.streaming() and self.defer_n < self.defer_steps:
            self.defer_n += 1
            self.stats.defer_steps += 1
            if self.defer_n == self.defer_steps:
                self.stats.defer_cap_hits += 1

    def _admit_continuous(self) -> None:
        if self.cache is not None:
            return self._admit_cached()
        placed = 0
        while self.waiting:
            s = self.waiting[0]
            need = self._need(s) if self.arena else 0
            room = [g for g in range(self.dp) if self.free[g] and len(self.groups[g]) < self.max_rows
                    and (not self.arena or self._fit(g, need) is not None)]
            if not room:
                break  # FIFO: the head waits for a slot / pages (a long prompt is never overtaken forever)
            g = min(room, key=lambda k: (len(self.groups[k]), k))
            self.waiting.popleft()
            self.free[g].sort()  # lowest slot first (verify block i = slot i + 1)
            s.group, s.slot = g, self.free[g].pop(0)
            if self.arena:
                s.base = self._fit(g, need)
                self._take(g, s.base, need)
                s.alloc = need
            self.groups[g].append(s)
            if self.on_admit is not None:
                self.on_admit(g, s.slot, s.prompt)
            placed += 1
        if placed:
            self.stats.waves += 1
            self.stats.wave_rows_total += placed

    def _admit(self) -> None:
        if self.continuous:
            return self._admit_continuous()
        if self.n_admitted() or not self.waiting:
            return
        placed = 0
        limit = self.wave_capacity() if self.e.decode_layout == "l64" else None  # its one decode bucket
        while self.waiting and (limit is None or placed < limit):
            room = [g for g in range(self.dp) if self.free[g] and len(self.groups[g]) < self.max_rows]
            if not room:
                break
            g = min(room, key=lambda k: (len(self.groups[k]), k))
            s = self.waiting.popleft()
            if self.spec is not None:  # c8-mtp plan 1: lowest slot first (a verify block per slot 1 .. P: the smallest
                self.free[g].sort()  # row bucket that holds the wave; only verify-capable slots own KDA rings)
            s.group, s.slot = g, self.free[g].pop(0)
            self.groups[g].append(s)
            if self.on_admit is not None:
                self.on_admit(g, s.slot, s.prompt)
            placed += 1
        if placed:
            self.stats.waves += 1
            self.stats.wave_rows_total += placed
            self.wave_ft_steps = 0

    # ------------------------------------------------------------------ steps
    def plan(self) -> Plan | None:
        return self._take_ops(self._plan())

    def _plan(self) -> Plan | None:
        pre = [self._pending(grp) for grp in self.groups]
        decoding = self._decoding()
        hold = self._hold(pre, decoding)  # plan 5: decode on while the pending chunks are held for coalescing
        if any(pre) and not (decoding and self.last_kind == "prefill") and not hold and not self.deferring():
            seqs, items = [], []
            # AgentX stage 0: a step with a chunk past EngineConfig.long_chunk_from runs the small chunk in every group
            heads = [self._pick(g, pre[g]) for g in range(self.dp) if pre[g]]
            step = self.e.chunk_rows([s.pos for s in heads]) if (getattr(self.e, "long_chunk_from", 0)
                                                                 and self.e.long_prefill([s.pos for s in heads])) \
                else self.chunk
            for g in range(self.dp):
                if not pre[g]:
                    seqs.append(None)
                    items.append(None)
                    continue
                s = self._pick(g, pre[g])
                n = min(step, s.pre - s.pos)
                if s.pos < s.snap_at < s.pos + n:  # AgentX stage 1: a chunk ends at the snapshot position
                    n = s.snap_at - s.pos
                seqs.append(s)
                nxt = s.prompt[s.pos + n] if s.pos + n < len(s.prompt) else 0
                items.append(PrefillChunk(s.slot, s.pos, s.prompt[s.pos:s.pos + n], nxt, s.base))
            if self.xhalf and self._pair(seqs, items) is not None:
                self.stats.xhalf_steps += 1
            act = [it for it in items if it is not None]
            plan = Plan("prefill", seqs, items, ("prefill",) + self.e.prefill_shape([(it.start, len(it.ids)) for it in act]),
                        need_ids=any(s is not None and s.pre == len(s.prompt) and s.pos + len(it.ids) == s.pre
                                     for s, it in zip(seqs, items)))
        elif self.pd_prefill:  # plan 10: no decode step on the prefill-only layout
            return None
        elif self.n_admitted() and self.spec is not None:
            plan = self._plan_spec(None)
        elif self.n_admitted():
            # (continuous: a group's prefilling requests stay out of the decode step)
            seqs = [[s for s in grp if s.pos >= s.pre] for grp in self.groups]
            # Position L - 1 + n_out: the first row feeds prompt[-1] at L - 1 (L >= 2), later rows the last token.
            items = [[DecodeRow(s.slot, len(s.prompt) + s.n_out - 1, s.last, s.base) for s in grp] for grp in seqs]
            max_rows = max(len(r) for r in items)
            plan = Plan("decode", seqs, items,
                        ("decode",) + self.e.decode_shape(max_rows, max(r.pos for rows in items for r in rows)))
        else:
            return None
        if hold and plan is not None and plan.kind != "prefill":
            plan.held = True
        if self.warmed is not None and plan.shape not in self.warmed:
            self.stats.unwarmed_shapes += 1
            if self.strict:
                raise UnwarmedShape(plan.shape)
        return plan

    def _pair(self, seqs, items) -> int | None:
        """The cross-half wavefront: turn the first eligible half-0 request into a pair (its chunk 2 as the follow
        item of the half-1 group of its DP group, in place in `items`) -> that half-1 group, or None."""
        for g0 in range(0, self.dp, 2):
            s, g1 = seqs[g0], g0 + 1
            if s is None or items[g1] is not None or self.groups[g1] or s.pos != 0 or s.base:
                continue
            if not self.chunk < s.pre <= 2 * self.chunk or len(items[g0].ids) != self.chunk:
                continue
            e = s.pre
            items[g1] = PrefillChunk(s.slot, self.chunk, s.prompt[self.chunk:e], s.prompt[e] if e < len(s.prompt) else 0,
                                     0, True)
            return g1
        return None

    def plan_next(self, plan: Plan) -> Plan | None:
        """Plan 4: the decode step after the (launched, not yet collected) decode step `plan`, before its ids are
        known: every row of `plan` whose request is still live and will not reach max_tokens with `plan`'s token, at
        the next position, in the same order; the fed tokens come from `plan`'s output on device (`Plan.src`), so the
        rows' `token` is -1. None if no row continues or the row bucket changes (the worker then plans the next step
        after collecting `plan`, with the host's tokens)."""
        if plan.kind != "decode" or (self.continuous and (self.prefill_due() or self.host_copies_queued())):
            return None
        seqs, items, src = [], [], []
        for grp in plan.seqs:
            ks = [i for i, s in enumerate(grp) if not s.done and s.n_out + 1 < s.max_tokens]
            seqs.append([grp[i] for i in ks])
            # after `plan`'s token, n_out is one more: position L - 1 + (n_out + 1)
            items.append([DecodeRow(grp[i].slot, len(grp[i].prompt) + grp[i].n_out, -1, grp[i].base) for i in ks])
            src.append(ks)
        n = max(len(r) for r in items)
        if n == 0:
            return None
        shape = ("decode",) + self.e.decode_shape(n, max(r.pos for rows in items for r in rows))
        if shape[1] != plan.shape[1]:
            return None
        if self.warmed is not None and shape not in self.warmed:
            self.stats.unwarmed_shapes += 1
            if self.strict:
                raise UnwarmedShape(shape)
        self.stats.steps_pipelined += 1
        held = self.continuous and any(s.pos < s.pre for grp in self.groups for s in grp)  # (plan 5: held chunks)
        return self._take_ops(Plan("decode", seqs, items, shape, src, held=held))

    # ------------------------------------------------------------------ gpu-mtp plan 4: spec iterations
    def kall(self, slot: int) -> tuple:
        """The kda_ring KDA slots of request slot `slot` (EngineConfig.kslot); scratch 0 -> all 0."""
        return tuple(self.e.kslot(slot, j) for j in range(self.e.kda_ring))

    def plan_spec_next(self, prev: Plan) -> Plan | None:
        """The iteration after the (launched, not yet read) iteration `prev`, from read-back state only: None if no
        pair stays live (or the row bucket would grow: never within a wave)."""
        if prev.kind != "spec" or (self.continuous and (self.prefill_due() or self.host_copies_queued())):
            return None
        plan = self._plan_spec(prev)
        if plan is not None and plan.shape[1] > prev.shape[1]:
            return None
        if plan is not None:  # plan 5: prefill_pending() is False here, so any pending chunk is held
            plan.held = self.continuous and any(s.pos < s.pre for grp in self.groups for s in grp)
        return self._take_ops(plan)

    def _plan_spec(self, prev: Plan | None) -> Plan | None:
        """A spec iteration plan. prev None: a fresh launch from host state (the wave's first iteration: a request
        that prefilled prompt[:L - 2] verifies its prompt-tail pair (stage 3c); a shorter prompt's row token y = the
        last fed token with a dummy draft = y); else the device-fed iteration after prev. plan.spec: per group, P
        pairs (pair i = slot i + 1): live 0/1, slots (request slot, 0 dead), kall (KDA_RING KDA slots), a_in (the planned a),
        use (1: a = a_in on device: synthetic mode, and the prompt-tail pair in both modes; 0: real acceptance),
        tail, fresh rows (c - 1, y, d1, kj) (prev None)."""
        fresh = prev is None
        pairs = []
        for g, grp in enumerate(self.groups):
            m = {}
            cont = None if fresh else {id(s) for s in prev.seqs[g] if s is not None}
            for s in grp:
                if s.done or s.pos < s.pre or (cont is not None and id(s) not in cont):
                    continue  # (a later wave's request, admitted while a zombie iteration is in flight: not ours)
                if not fresh and s.n_out + 1 >= s.max_tokens:  # ends with prev's tokens for sure
                    continue
                m[s.slot - 1] = s
            pairs.append(m)
        n = max((max(m) + 1 for m in pairs if m), default=0)
        if n == 0:
            return None
        N = self.k + 1  # verify rows per request (c8-mtp plan 1: k drafts)
        P = self.e.bucket(tuple(b // N for b in self.e.spec_rows), n)
        B = N * P
        # rows reach position c - 1 + k (c = the committed length; + N for the in-flight iteration's tokens)
        hi = max(len(s.prompt) + s.n_out + self.k + (0 if fresh else N) for m in pairs for s in m.values())
        Cb = self.e.bucket(self.e.spec_buckets, min(hi, self.e.cmax))
        syn = 1 if self.syn is not None else 0
        sp = {"live": [], "slots": [], "kall": [], "a_in": [], "use": [], "tail": [], "fresh": [] if fresh else None,
              "planned": [0, 0], "base": [], "cont": [] if fresh else None}
        seqs = []
        for m in pairs:
            row = [m.get(i) for i in range(P)]
            seqs.append(row)
            sp["live"].append(tuple(0 if s is None else 1 for s in row))
            sp["slots"].append(tuple(0 if s is None else s.slot for s in row))
            sp["base"].append(tuple(0 if s is None else s.base for s in row))
            sp["kall"].append(tuple(self.kall(0 if s is None else s.slot) for s in row))
            a_in, use, tail = [], [], []
            for s in row:
                a, u, t = 0, syn, 0
                if s is not None and fresh and s.tail:  # stage 3c: the prompt-tail pair, a fixed to 1, commits g1
                    a, u, t = 1, 1, 1
                    if self.syn is not None:
                        sp["planned"][0] += 1
                        sp["planned"][1] += 1
                elif s is not None and self.syn is not None:
                    # AL fix: a fresh launch (after a prefill step drained the pipeline) feeds a continuing request the
                    # real MTP drafts of its last read iteration (sp["cont"], the engine's per-slot copy): only a
                    # request's first verify (n_out 0) has dummy drafts
                    a = self.syn.plan_a(dummy=fresh and s.n_out == 0)
                    sp["planned"][0] += 1
                    sp["planned"][1] += a + 1
                a_in.append(a)
                use.append(u)
                tail.append(t)
            sp["a_in"].append(tuple(a_in))
            sp["use"].append(tuple(use))
            sp["tail"].append(tuple(tail))
            if fresh:
                sp["cont"].append(tuple(1 if s is not None and not s.tail and s.n_out > 0 else 0 for s in row))
                sp["fresh"].append(tuple(  # (c - 1, y, d1 .. dk, kj); dummy drafts repeat the last known token
                    (0,) * (N + 2) if s is None else
                    (len(s.prompt) - 2, s.prompt[-2]) + (s.prompt[-1],) * self.k + (s.kj,) if s.tail else
                    (len(s.prompt) + s.n_out - 1,) + (s.last,) * N + (s.kj,) for s in row))
        # uc-c1 plan 4: only block 0 (slot 1) live in every group at the solo-capable bucket: the solo form
        solo = n == 1 and B == getattr(self.e, "spec_solo_rows", 0)
        plan = Plan("spec", seqs, None, ("spec", B, Cb) + (("solo",) if solo else ()), spec=sp)
        if self.warmed is not None and plan.shape not in self.warmed:
            self.stats.unwarmed_shapes += 1
            if self.strict:
                raise UnwarmedShape(plan.shape)
        if not fresh:
            self.stats.steps_pipelined += 1
        return plan

    def apply_spec(self, plan: Plan, info) -> list[tuple[int, int, str | None]]:
        """Commit a read iteration: info[g][i] = (a, tok0 .. tokk) of block i of group g; a live request appends
        toks[:a + 1], truncated at EOS (unless ignore_eos) / max_tokens. -> (rid, token, finish | None) per token."""
        out = []
        st = self.stats
        st.steps_decode += 1
        st.spec_iterations += 1
        self.last_kind = "decode"
        c = plan.shape[2]
        st.decode_ctx_hist[c] = st.decode_ctx_hist.get(c, 0) + 1
        B = rows_key(plan.shape)  # uc-c1 plan 4: the solo form counts apart ("8s")
        st.spec_rows_hist[B] = st.spec_rows_hist.get(B, 0) + 1
        st.max_rows_per_group = max(st.max_rows_per_group, max(sum(r) for r in plan.spec["live"]))
        steps = committed = first = 0
        for g, row in enumerate(plan.seqs):
            for i, s in enumerate(row):
                if s is None:
                    continue
                a, toks = info[g][i][0], info[g][i][1:]
                assert 0 <= a <= self.k and len(toks) == self.k + 1, (g, i, info[g][i])
                if plan.spec["use"][g][i]:
                    assert a == plan.spec["a_in"][g][i], ("planned a", g, i, a, plan.spec["a_in"][g][i])
                tail = plan.spec["tail"][g][i]
                s.kj = (s.kj + 1 + a) % len(plan.spec["kall"][g][i])  # the device's KDA rotation (spec.next_state)
                if s.done:  # a zombie pair (its request ended at an earlier iteration): dropped, not counted
                    st.zombie_rows += 1
                    continue
                if s.n_out == 0:
                    first += 1
                if tail:  # stage 3c: the prompt-tail pair (toks[0] = prompt[L - 1], accepted by construction)
                    s.tail = False
                n = 0
                for tok in ((toks[1],) if tail else toks[:a + 1]):
                    if s.done:
                        break
                    out.append(self._emit(s, tok))
                    n += 1
                steps += 1
                committed += n
                st.spec_accept_hist[0 if tail else a] += 1
        st.spec_verify_steps += steps
        st.spec_committed_tokens += committed
        st.spec_drafted_tokens += steps * self.k  # k draft tokens per verify
        if self.syn is not None:
            self.syn.settle(plan.spec["planned"][0], plan.spec["planned"][1], steps, committed)
        self._count_held(plan)
        if first:
            st.first_tokens_decode += first
            self.wave_ft_steps += 1
            st.wave_first_token_steps_max = max(st.wave_first_token_steps_max, self.wave_ft_steps)
        self._count_deferral()
        self._admit()
        return out

    def apply_tokens(self, plan: Plan, ids) -> list[tuple[int, int, str | None]]:
        """Apply a collected step's greedy ids; returns (rid, token, finish_reason | None) per emitted token."""
        out = []
        st = self.stats
        self.last_kind = "prefill" if plan.kind == "prefill" else "decode"
        if plan.kind == "prefill":
            st.steps_prefill += 1
            lens = [len(it.ids) for it in plan.items if it is not None]
            if lens:  # plan 5: step occupancy
                st.prefill_steps_by_groups[len(lens) - 1] += 1
                st.prefill_rows_real += sum(lens)
                st.prefill_rows_shape += plan.shape[1] * self.dp
                st.tail_steps += max(lens) <= TAIL_ROWS
            for g, s in enumerate(plan.seqs):
                if s is None:
                    continue
                self.rr[g] += 1
                s.held = 0  # (plan 5: its next chunk, if any, becomes ready now)
                s.pos += len(plan.items[g].ids)
                fol = plan.items[g + 1] if g + 1 < len(plan.items) else None
                if fol is not None and getattr(fol, "follow", False):  # its cross-half pair's chunk 2 ran on half 1
                    s.pos += len(fol.ids)
                if self.cache is not None and s.snap_at and s.pos == s.snap_at and not s.done:
                    self._snapshot(s)
                if s.pos == s.pre:
                    if s.pre == len(s.prompt):  # one-token prompt: the prefill head emits token 1
                        st.first_tokens_prefill += 1
                        out.append(self._emit(s, ids[g]))
                    else:  # the wave's first decode step feeds the last prompt token; this head output is unused
                        s.last = s.prompt[-1]
        else:
            st.steps_decode += 1
            c = plan.shape[2]
            st.decode_ctx_hist[c] = st.decode_ctx_hist.get(c, 0) + 1
            st.max_rows_per_group = max(st.max_rows_per_group, max(len(r) for r in plan.seqs))
            first = 0
            for g, grp in enumerate(plan.seqs):
                for s, tok in zip(grp, ids[g]):
                    if s.done:  # plan 4: a zombie row of a pipelined step (its request already ended): dropped
                        st.zombie_rows += 1
                        continue
                    if s.n_out == 0:
                        first += 1
                    if isinstance(tok, list):  # the latency layout's speculative iteration: its committed tokens
                        out += self._emit_list(s, tok)
                        continue
                    out.append(self._emit(s, tok))
            if first:
                st.first_tokens_decode += first
                self.wave_ft_steps += 1
                st.wave_first_token_steps_max = max(st.wave_first_token_steps_max, self.wave_ft_steps)
            self._count_held(plan)
        self._count_deferral()  # plan 3 (a prefill step that ends the last pending prompt ends the spell too)
        self._admit()
        return out

    def _emit_list(self, s: Seq, toks: list) -> list:
        """One speculative iteration's committed tokens of a decode row (engine/l64_spec.py), emitted in order until
        the request ends (EOS / max_tokens: the rest are dropped); the next decode row feeds the last emitted token at
        the next position, as for one token."""
        out = []
        for t in toks:
            out.append(self._emit(s, int(t)))
            if s.done:
                break
        st = self.stats
        st.spec_verify_steps += 1
        st.spec_committed_tokens += len(out)
        st.spec_drafted_tokens += self.e.mtp_k
        st.spec_truncated_tokens += len(toks) - len(out)
        a = len(toks) - 1
        if a >= len(st.spec_accept_hist):
            st.spec_accept_hist += [0] * (a + 1 - len(st.spec_accept_hist))
        st.spec_accept_hist[a] += 1
        return out

    def _emit(self, s: Seq, tok: int):
        s.n_out += 1
        s.last = tok
        fin = None
        if tok in self.eos and not s.ignore_eos:
            fin = "stop"
        elif s.n_out >= s.max_tokens:
            fin = "length"
        if fin is not None:
            s.done = True
            del self.by_rid[s.rid]
            self.groups[s.group].remove(s)
            self.free[s.group].append(s.slot)
            self._release(s)
            self.stats.finished += 1
        return s.rid, tok, fin


def xhalf_items(ecfg, slot: int, n: int, ids=None, nxt: int = 0, paired: bool = True) -> list:
    """The prefill items of an n-token prefill (T < n <= 2 T, T = the served chunk `ecfg.prefill_buckets[-1]`) on
    scheduler group 0's `slot`: one cross-half wavefront step (paired; chunk 2 as group 1's follow item, as the
    scheduler pairs it) or (paired=False) the two sequential steps' item lists. ids: the n prefilled tokens and any
    after them (default: distinct synthetic tokens); nxt: the token after the n (default ids[n], else 0). Warm-up and
    the startup self-test xhalf_prefill."""
    T = ecfg.prefill_buckets[-1]
    assert T < n <= 2 * T, (n, T)
    ids = [(1000 + 7919 * i) % 150000 for i in range(n + 1)] if ids is None else list(ids)
    if not nxt and len(ids) > n:
        nxt = ids[n]
    G = ecfg.pgroups
    c1 = PrefillChunk(slot, 0, ids[:T], ids[T])
    c2 = PrefillChunk(slot, T, ids[T:n], nxt, 0, paired)
    if paired:
        return [c1, c2] + [None] * (G - 2)
    return [[c1] + [None] * (G - 1), [c2] + [None] * (G - 1)]
