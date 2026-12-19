"""The P/D router (plan 57): the control plane of AGENTX_PD16 in the supervisor process (torch-free, on the
supervisor's asyncio loop), between the frontend and the pools' leaders.

The frontend sees one replica: its records go to `PDRouter.inbox` and the router feeds back the frontend's events
("admit", "tokens", "cancelled", "stats") as replica 0. Per request:

1. **arrive** (frontend `new`): choose the prefill pool, forward the record unchanged to that pool's leader (the
   prefill reserves the prompt) and to the decode leader (`announce`: it picks the chip, matches its retention trie,
   pins the match and answers `announced(rid, chip, c_d)`, c_d a multiple of 32 below the prompt length). The prefill
   does not wait for c_d. With FLASHNEXT_PD_ANNOUNCE=prefilled (protocol.announce_mode) the announce waits for step
   2 instead: a match is then pinned only from `prefilled` to its import, not through the prefill queue (job 224:
   ~120 announced requests waiting ~88 s for their prefill pinned up to 75% of the decode KV and starved its
   admission), at the cost of one decode-leader round trip before the export; a turn whose retention was evicted
   meanwhile matches what is left (a shorter c_d, or 0: a full transfer). The decode pool then sees rids in prefill-completion order, and a request
   cancelled or finished early before step 2 never reaches it (the prefill's ack ends it).
   FLASHNEXT_PD_ANNOUNCE=soft: announced at "prefilled" as well, but at arrival the router sends the decode leader a
   soft `hint` (the prompt): its retention match is evicted after every unhinted block, never pinned (admission is
   never held by it); a hinted request that ends before its announce gets a decode cancel (no ack) that clears it.
   Pool choice (the deployment's `router_placement`): the request's X-Correlation-ID as a stickiness hint (the pool
   of its previous turn), then "hint" (main's, the default): the pool holding the deepest token prefix of the prompt
   (block-hash hints every 16 blocks and at the snapshot point, as the frontend's replica hints: a shared prefix is
   routed to where it was computed), else the pool with the fewest queued prompt tokens; "cost" (the served
   deployment's): the pool of least cost, its queued uncached tokens plus the prompt's tokens past its hinted prefix
   (PDRouter._place). Cache keys are token prefixes only; the correlation id never keys a cache.
2. **prefilled** (prefill: prompt done, y1 sampled, d1 drafted; the announce now if at "prefilled"): once `announced`
   is in too, allocate one arena extent
   (pd_arena.ExtentAllocator: the same offset in every TP rank's arena, sized by pd_wire.extent_nbytes for the
   prefill geometry and [c_d, c1)) and send `export(rid, c_d, offset, nbytes)` to the prefill leader. No extent free:
   the request waits in the backlog (FIFO) and stays in prefill HBM (backpressure); every freed extent retries it.
3. **exported** (prefill: every core's record is in its arena, the request released there): send `import(rid, c0,
   c1, offset, nbytes, y1, drafts, ngram_ctx)` to the decode leader (FIFO admission on the announced chip).
4. **imported** (decode: the chip's cores read their records): free the extent. The decode pool streams y1 at that
   point (`first_token` "decode", standard P/D) and every later token; with `first_token` "prefill" the router streams
   y1 at step 2 instead (the A/B knob).
   **Early finish**: a request whose whole output is y1 (max_tokens <= 1, or a stop y1 without ignore_eos) ends at step
   2 in either mode: the router streams y1 with its finish reason and cancels it in both pools (no extent, export or
   import). The prefill pool's release is the one an export ends with, so the session's snapshots stay in its trie and
   host tier for the next turn; the decode pool drops its announce (and its pin). FLASHNEXT_PD_EARLY_FINISH=0 keeps
   such requests on the decode path under `first_token` "decode" (y1 streamed at import).
5. **cancel** (frontend): forwarded to the prefill pool while it holds the request and to the decode pool always; the
   extent is freed only when its bytes can no longer be read or written (`exported` or the prefill's `cancelled` ack
   before an import was sent; `imported` or the decode's `cancelled` ack after).

`watch`: a pool whose leader has sent nothing (its statistics come every 0.5 s even when idle) for `stall_s` while
serving (FLASHNEXT_PD_POOL_STALL_S, default 300 s) gets a stall dump: the router's and the pools' last state (each
pool's last statistics, the decode pool's step trace included) and the supervisor's rank dump (`on_stall`: every
rank's flight record and stack, flight.py), logged and written under LOG_DIR/service/stalls/. The service fails once
the silence reaches `silent_kill_s` (FLASHNEXT_PD_POOL_KILL_S; default the ranks' NRT execution timeout
(NEURON_RT_EXEC_TIMEOUT, else launch.py's 900 s) + EXEC_MARGIN_S, at least `stall_s`), after a second rank dump: a NEFF
that hangs times out in its rank first, which then exits naming it (the router's 300 s used to kill the service before
the 900 s timeout: job 314). A service with requests in flight that made no progress (no prefill admission,
prefilled, exported, imported, token or cancel-ack event from any pool) for `progress_s`
(FLASHNEXT_PD_PROGRESS_STALL_S, default 300 s; 0 disables) while every leader still sends its statistics (job 220: a
decode admission deadlock) fails at once, after the same dump; while a leader is silent the silence rule decides.
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import time

from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

from . import cpu_diag
from .frontend import HINT_EVERY, HINT_MAX, STICKY_MAX, block_hashes, snapshot_blocks
from .pd_arena import ExtentAllocator, UNIT, touched_bytes
from .profiles import BLOCK_SIZE, CORES_PER_CHIP
from .prefix_cache import check_ph
from .prompt_slab import prompt_len
from .protocol import announce_mode, kv_diag_enabled, pd_debug_enabled, strip_ph

STALL_S = float(os.environ.get("FLASHNEXT_PD_POOL_STALL_S", "") or 300.0)
PROGRESS_STALL_S = float(os.environ.get("FLASHNEXT_PD_PROGRESS_STALL_S", "") or 300.0)
# The router's placement of new requests (the deployment's `router_placement`): "hint" is main's, "cost" the served
# deployment's (module docstring, step 1; PDRouter._place)
ROUTER_PLACEMENTS = ("hint", "cost")
# The cost placement's prefix hints: per-pool bitmasks recorded every ROUTER_HINT_EVERY blocks (128 tokens) and at
# the snapshot point, matched by a scan of every block (_hint_depth, _hint_depths), at most ROUTER_HINT_MAX of them.
# Corpus-tuned (a corpus replay sweep chose a stride of 4 with the full scan), the served value. main's placement
# records every frontend.HINT_EVERY (16) blocks and the last, and keeps frontend.HINT_MAX hints.
ROUTER_HINT_EVERY = 4
ROUTER_HINT_MAX = 1 << 22
# The cost placement ignores a pool's hinted prefix shorter than this (a chat template or tool header shared across
# sessions). Tuned on AgentX replays, easy to change in one place; the served value
ROUTER_MIN_HINT_TOKENS = 1024
POOL_KILL_ENV = "FLASHNEXT_PD_POOL_KILL_S"
EXEC_MARGIN_S = 60.0  # past the ranks' NRT execution timeout: the timed-out rank's exit comes first


def rank_exec_timeout_s(env=None) -> float | None:
    """The ranks' NRT execution timeout: NEURON_RT_EXEC_TIMEOUT (they inherit the service's environment), else
    launch.py's default without the execution barrier; None with it (the runtime's own default)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import EXEC_TIMEOUT_DEFAULT_S

    env = os.environ if env is None else env
    if env.get("NEURON_RT_EXEC_TIMEOUT"):
        return float(env["NEURON_RT_EXEC_TIMEOUT"])
    if env.get("FLASHNEXT_EXEC_BARRIER", "0") != "1":
        return float(EXEC_TIMEOUT_DEFAULT_S)
    return None


def silent_kill_s(stall_s: float, env=None) -> float:
    """When a silent pool fails the service: FLASHNEXT_PD_POOL_KILL_S, else past the ranks' execution timeout."""
    env = os.environ if env is None else env
    if env.get(POOL_KILL_ENV):
        return max(stall_s, float(env[POOL_KILL_ENV]))
    ex = rank_exec_timeout_s(env)
    return stall_s if ex is None else max(stall_s, ex + EXEC_MARGIN_S)
# a JSON file {"pool": "prefill0", "steps": 10, "dir": ...}: once it exists (the job driver writes it during the AgentX
# warm-up), the watchdog sends that prefill pool one record op "profile" (pd_prefill_sched: an NRT system profile of
# the next `steps` carrying steps on every rank, under dir); once per service lifetime
PROFILE_TRIGGER_ENV = "FLASHNEXT_PD_PROFILE_TRIGGER"
EARLY_FINISH_ENV = "FLASHNEXT_PD_EARLY_FINISH"


def early_finish_enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(EARLY_FINISH_ENV, "1") != "0"
WATCH_PERIOD_S = 5.0
STALL_TRACE = 16  # the decode pool's last step-trace rows in a stall dump
# pool events that mean a request moved (`announced` does not: it comes on arrival, whatever the pools' state)
PROGRESS_EVENTS = frozenset(("admit", "prefilled", "exported", "imported", "tokens", "cancelled"))
STATS_PUSH_S = 0.5


class RouterInbox:
    """What the frontend takes for replica 0's inbox: put(record bytes) runs the router on the caller's thread (the
    supervisor's event loop)."""

    def __init__(self, router):
        self.router = router

    def put(self, raw: bytes) -> None:
        self.router.on_frontend(raw)


class Req:
    __slots__ = ("rid", "rec", "raw", "pool", "chip_p", "chip_d", "group_d", "c_d", "c1", "y1", "drafts", "cached",
                 "est_uncached", "extent", "p_state", "d_state", "cancelling", "import_sent", "t_arrive", "t_ready",
                 "t_export", "t_exported", "t_imported", "done_early", "announced", "route", "hinted", "t_announced")

    def __init__(self, rid: int, rec: dict, raw: bytes):
        self.rid, self.rec, self.raw = rid, rec, raw
        self.pool = self.chip_p = self.chip_d = self.group_d = None
        self.route = None  # why the router chose the pool: pin / sticky / prefix / least
        self.c_d = self.c1 = self.y1 = None
        self.drafts: list = []
        self.cached = 0
        self.est_uncached = prompt_len(rec)
        self.extent = None
        self.p_state = "prefill"  # prefill -> ready -> exporting -> done
        self.d_state = "announcing"  # announcing -> announced -> importing -> running -> done
        self.cancelling = self.import_sent = self.done_early = False
        self.announced = False  # the record was sent to the decode pool (its announce)
        self.hinted = False  # FLASHNEXT_PD_ANNOUNCE=soft: the decode pool holds a soft hint of its retention match
        self.t_arrive = time.monotonic()
        self.t_ready = self.t_export = self.t_exported = self.t_imported = self.t_announced = None


def _pcts(xs) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return dict(n=len(s), p50=s[len(s) // 2], p90=s[min(len(s) - 1, int(0.9 * len(s)))], max=s[-1])


class PDRouter:
    def __init__(self, profile, groups, arenas, inboxes, *, log=print, fail=None, options=None, stall_s=None,
                 progress_s=None, kill_s=None, idle_pool_s=None, min_hint_tokens=None, on_stall=None):
        self.profile, self.groups, self.arenas, self.inboxes = profile, groups, arenas, inboxes
        self.log, self.fail_cb = log, fail
        self.prefill = [g.index for g in groups if g.role == "prefill"]
        dec = [g.index for g in groups if g.role == "decode"]
        assert self.prefill and len(dec) == 1, [(g.name, g.role) for g in groups]
        self.decode = dec[0]
        self.alloc = ExtentAllocator(arenas[0].nbytes // UNIT) if arenas else None
        self.arena_top: dict = {}  # prefill group index -> its extents from the arena's top (numa_place halves)
        self.arena_chip_top: dict = {}  # prefill chip id -> top half (1x8P single multi-node prefill pool)
        self.numa: dict | None = None  # the supervisor's NUMA placement report (numa_place)
        self._last_hint_tokens: int = 0
        self.first_token = getattr(profile, "first_token", "decode")
        assert self.first_token in ("decode", "prefill"), self.first_token
        self.early_finish = early_finish_enabled()
        self.announce = announce_mode(default=getattr(profile, "announce", None))  # the decode leader: rank_env
        self.stall_s = STALL_S if stall_s is None else stall_s
        self.progress_s = PROGRESS_STALL_S if progress_s is None else progress_s
        self.kill_s = silent_kill_s(self.stall_s) if kill_s is None else max(self.stall_s, kill_s)
        # the idle-pool watchdog (check): the deployment's idle_pool_s, 0 off (main's)
        self.idle_pool_s = float(getattr(profile, "idle_pool_s", 0.0) if idle_pool_s is None else idle_pool_s)
        self.placement = getattr(profile, "router_placement", "hint")
        if self.placement not in ROUTER_PLACEMENTS:
            raise ValueError(f"router_placement {self.placement!r}: expected one of {ROUTER_PLACEMENTS}")
        self.cost = self.placement == "cost"
        self.min_hint_tokens = max(0, int(ROUTER_MIN_HINT_TOKENS if min_hint_tokens is None else min_hint_tokens))
        self.exec_timeout_s = rank_exec_timeout_s()
        # the supervisor's rank dump (reason, router dump) -> summary: flight records and stacks (flight.py)
        self.on_stall = on_stall
        self.silent_dumped = None  # the silent pool whose stall dump was taken (cleared when every leader speaks)
        self.dumps = 0
        self.last_progress = time.monotonic()
        self.profile_trigger = os.environ.get(PROFILE_TRIGGER_ENV) or None
        self.profile_sent = None
        self.inbox = RouterInbox(self)
        self.reqs: dict[int, Req] = {}
        self.backlog: collections.deque = collections.deque()
        self.ready_info: dict[int, dict] = {}
        self.geom = None
        self.tp = None
        self.sticky: collections.OrderedDict = collections.OrderedDict()
        # Block prefix hash -> "hint": the last prefill pool that saw that block (main's); "cost": a bitmask of the
        # prefill pools (1 << k) that have seen it, so _place compares matched prefix depth across every pool and a
        # common system-prompt / tool-header prefix never pins all cold traffic onto whichever pool saw it first.
        self.hints: collections.OrderedDict = collections.OrderedDict()
        self.hint_every: int = ROUTER_HINT_EVERY if self.cost else HINT_EVERY
        self.pool_stats: dict[int, dict | None] = {g.index: None for g in groups}
        self.heartbeat = {g.index: time.monotonic() for g in groups}
        self._pf_last_steps: dict[int, int] = {}
        self._pf_last_step_t: dict[int, float] = {}
        self._pf_idle_since: dict[int, float | None] = {k: None for k in self.prefill}
        self.serving = False
        self.frontend = None
        self.loop = None
        # plan 121 (FLASHNEXT_PROMPT_SLAB=1): the supervisor's prompt_slab.PromptSlab. Records then carry "pt" (the
        # prompt's slab reference) and the router reads the prompt there; it frees the region when it retires the
        # request (_maybe_cleanup)
        self.slab = None
        self.last_push = 0.0
        self.samples = {k: collections.deque(maxlen=4096) for k in ("handoff_ms", "export_ms", "import_wait_ms",
                                                                     "backlog_ms", "ttft_ms")}
        self.counters = dict(requests=0, cancels=0, placed_sticky=0, placed_prefix=0, placed_least=0, exports=0,
                             export_bytes=0, imports=0, cd_hits=0, cd_tokens=0, full_transfers=0, backpressure=0,
                             early_finish=0, delta_tokens=0, soft_hints=0)
        # FLASHNEXT_PD_DEBUG=1 (the job driver's smoke only): a request's "pd" knobs pin its prefill pool, and /state
        # lists the last finished requests' placement and hand-off (`debug_done`)
        self.debug = pd_debug_enabled()
        # FLASHNEXT_PD_KV_DIAG: each import's c_d / c1 and hand-off times go into the request's record (`place.kv`)
        self.kv_diag = kv_diag_enabled()
        self.debug_done: collections.deque = collections.deque(maxlen=512)
        self.route = None  # the last _place's reason
        self.host_guard = None  # the RAM guard's arithmetic and cap (send_host_cap), in the ready summary
        # plan 164 late (FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B): the supervisor's per-process report of the trim
        # threshold (host_budget.late_trim_report), in the ready summary; None (absent there) otherwise
        self.malloc_late = None

    def attach(self, frontend, loop) -> None:
        self.frontend, self.loop = frontend, loop

    def fail(self, msg: str, **kw) -> None:
        self.log(f"router: {msg}")
        if self.fail_cb is not None:
            self.fail_cb(msg, **kw)

    # ------------------------------------------------------------------------------------------ readiness
    def on_ready(self, k: int, info: dict) -> None:
        pd = info.get("pd") or {}
        g = self.groups[k]
        if pd.get("role") != g.role:
            raise ValueError(f"{g.name} reported role {pd.get('role')!r}, expected {g.role!r}")
        self.ready_info[k] = info
        if g.role == "prefill":
            geom = pd["geometry"]
            if self.geom is not None and json.dumps(geom, sort_keys=True) != json.dumps(self.geom, sort_keys=True):
                raise ValueError(f"{g.name}'s record geometry differs from the other prefill pool's")
            self.geom, self.tp = geom, pd["tp"]
        dec = self.ready_info.get(self.decode)
        pre = next((self.ready_info[i] for i in self.prefill if i in self.ready_info), None)
        if dec is not None and pre is not None:
            dg, pg = dec["pd"]["geometry"], pre["pd"]["geometry"]
            if (dg["kv_layers"] != pg["kv_layers"] or dg["state"] != pg["state"] or dg["kv_shards"] != pg["kv_shards"]
                    or (dg.get("kv_rows") and pg.get("kv_rows") and dg["kv_rows"] != pg["kv_rows"])):
                raise ValueError(f"decode record geometry {dg['kv_layers']} / kv_shards {dg['kv_shards']} does not take "
                                 f"the prefill's {pg['kv_layers']} / {pg['kv_shards']}")
            if dec["pd"]["tp"] != pre["pd"]["tp"]:
                raise ValueError(f"decode TP {dec['pd']['tp']} != prefill TP {pre['pd']['tp']} (arena of TP rank t)")
            want = getattr(self.profile, "draft_tokens", 0)
            if dec["pd"]["mtp_k"] != want:
                raise ValueError(f"decode engine mtp_k {dec['pd']['mtp_k']} != the deployment's {want} draft tokens")

    def send_host_cap(self, cap_units: int, guard: dict | None = None) -> None:
        """The supervisor's RAM guard (host_budget.py): one record op host_cap to every prefill pool, queued before
        any request record (start_serving follows), so every rank applies it at its first step boundary."""
        self.host_guard = dict(guard or {}, cap_units=int(cap_units))
        raw = json.dumps(dict(op="host_cap", rid=0, cap_units=int(cap_units)), separators=(",", ":")).encode()
        for k in self.prefill:
            self.inboxes[k].put(raw)

    def send_malloc_late(self, threshold: int) -> None:
        """Plan 164 late (host_budget.LATE_PREFIX): one record op "malloc" to every pool, prefill and decode, queued
        behind the guard's host_cap and ahead of any request record (start_serving follows the supervisor's check):
        every rank sets glibc's trim threshold at that exchange (pd_rank.LateTrim)."""
        raw = json.dumps(dict(op="malloc", rid=0, trim_threshold=int(threshold)), separators=(",", ":")).encode()
        for k in [*self.prefill, self.decode]:
            self.inboxes[k].put(raw)

    def start_serving(self) -> None:
        now = time.monotonic()
        for k in self.heartbeat:
            self.heartbeat[k] = now
        self.last_progress = now
        self._pf_last_steps.clear()
        self._pf_last_step_t.clear()
        self._pf_idle_since = {k: None for k in self.prefill}
        self.serving = True
        # each pool's full impl dict (EngineConfig.impls: the kernels it serves) rides along; the rest of its config
        # and its warmed shapes stay out of /state
        summary = dict(pools={self.groups[k].name: {kk: v for kk, v in info.items() if kk not in ("config", "shapes")}
                              | {"impls": (info.get("config") or {}).get("impls")}
                              for k, info in sorted(self.ready_info.items())},
                       arena=self.alloc.stats() if self.alloc else None, first_token=self.first_token,
                       early_finish=self.early_finish, announce=self.announce, host_guard=self.host_guard)
        if self.malloc_late is not None:  # plan 164 late: every process's trim threshold, checked before serving
            summary["malloc_late"] = self.malloc_late
        if self.frontend is not None:
            self.frontend.set_ready_info(0, summary)
        for k, info in sorted(self.ready_info.items()):
            self.log(f"router: {self.groups[k].name} impls {json.dumps((info.get('config') or {}).get('impls'))}")
        self.log(f"router serving: prefill pools {[self.groups[i].name for i in self.prefill]}, decode "
                 f"{self.groups[self.decode].name}, arena {self.alloc.capacity if self.alloc else 0} units of "
                 f"{UNIT} B per TP rank, first token at {self.first_token}, early finish "
                 f"{'on' if self.early_finish else 'off'}, announce at {self.announce}; watchdog: silent pool dump "
                 f"at {self.stall_s:.0f}s, fail at {self.kill_s:.0f}s (ranks' NRT exec timeout "
                 f"{self.exec_timeout_s if self.exec_timeout_s is None else round(self.exec_timeout_s)}s), "
                 f"no-progress fail at {self.progress_s:.0f}s, idle-prefill-pool fail "
                 f"{f'at {self.idle_pool_s:.0f}s' if self.idle_pool_s > 0 else 'off'}; placement {self.placement}"
                 f"{f' (min_hint_tokens={self.min_hint_tokens})' if self.cost else ''}")

    def _chip(self, k: int, group: int) -> int:
        """The chip of DP group `group` of pool k (its leader core's chip; ranks g * tp .. of the pool's cores)."""
        G = self.groups[k]
        cores = getattr(G, "cores", None)
        tp = (self.ready_info.get(k) or {}).get("pd", {}).get("tp")
        if cores and tp:
            return cores[group * tp] // CORES_PER_CHIP
        return G.chips[min(group, len(G.chips) - 1)]

    # ------------------------------------------------------------------------------------------ placement
    def _hint_depth(self, hashes, last: int | None = None, pool: int | None = None) -> tuple[int | None, int]:
        """Deepest hinted block matching `hashes` (restricted to `pool` when given) -> (pool, matched_tokens).
        Checks every block index descending so any earlier request's `last` hint (not necessarily aligned to
        hint_every) is matched."""
        hints_get = self.hints.get
        if pool is not None:
            bit = 1 << pool
            for j in range(len(hashes) - 1, -1, -1):
                mask = hints_get(hashes[j])
                if mask and (mask & bit):
                    return pool, (j + 1) * BLOCK_SIZE
            return None, 0
        for j in range(len(hashes) - 1, -1, -1):
            mask = hints_get(hashes[j])
            if mask:
                for k in self.prefill:
                    if mask & (1 << k):
                        return k, (j + 1) * BLOCK_SIZE
        return None, 0

    def _hint_depths(self, hashes, plen: int) -> dict[int, int]:
        """Single descending scan returning `{pool: min(plen, matched_tokens)}` for every prefill pool."""
        matched: dict[int, int] = {}
        prefill = self.prefill
        need = len(prefill)
        if not need or not hashes:
            return {k: 0 for k in prefill}
        hints_get = self.hints.get
        for j in range(len(hashes) - 1, -1, -1):
            mask = hints_get(hashes[j])
            if mask:
                depth = min(plen, (j + 1) * BLOCK_SIZE)
                for k in prefill:
                    if k not in matched and (mask & (1 << k)):
                        matched[k] = depth
                        if len(matched) == need:
                            return matched
        for k in prefill:
            matched.setdefault(k, 0)
        return matched

    def _tokens(self, rec: dict):
        """The record's prompt tokens: the list, or (plan 121) a uint32 view of its slab region."""
        pt = rec.get("pt")
        return rec["prompt"] if pt is None else self.slab.tokens(pt)

    def _place_hint(self, rec: dict, hashes) -> int:
        """main's placement (origin/main's PDRouter._place; router_placement "hint"): the pin, the affinity's pool,
        the pool of the deepest hinted block (every HINT_EVERY blocks and the snapshot point), else the fewest prompt
        tokens in prefill, ready or exporting."""
        pin = (rec.get("pd") or {}).get("pool")
        if pin is not None:  # debug knob (the frontend accepts "pd" only under FLASHNEXT_PD_DEBUG=1)
            if not 0 <= pin < len(self.prefill):
                raise ValueError(f"request {rec['rid']}: pd.pool {pin} outside the {len(self.prefill)} prefill pools")
            self.route = "pin"
            return self.prefill[pin]
        aff = rec.get("affinity")
        if aff is not None and aff in self.sticky:
            self.sticky.move_to_end(aff)
            self.counters["placed_sticky"] += 1
            self.route = "sticky"
            return self.sticky[aff]
        last = snapshot_blocks(prompt_len(rec)) - 1
        for j in range(len(hashes) - 1, -1, -1):
            if (j + 1) % HINT_EVERY and j != last:
                continue
            k = self.hints.get(hashes[j])
            if k is not None:
                self.counters["placed_prefix"] += 1
                self.route = "prefix"
                return k
        self.counters["placed_least"] += 1
        self.route = "least"
        queued = {k: 0 for k in self.prefill}
        for R in self.reqs.values():
            if R.p_state in ("prefill", "ready", "exporting"):
                queued[R.pool] += prompt_len(R.rec)
        return min(self.prefill, key=lambda k: (queued[k], k))

    def _place(self, rec: dict, hashes) -> int:
        if not self.cost:
            return self._place_hint(rec, hashes)
        plen = prompt_len(rec)
        last = snapshot_blocks(plen) - 1
        pin = (rec.get("pd") or {}).get("pool")
        if pin is not None:  # debug knob (the frontend accepts "pd" only under FLASHNEXT_PD_DEBUG=1)
            if not 0 <= pin < len(self.prefill):
                raise ValueError(f"request {rec['rid']}: pd.pool {pin} outside the {len(self.prefill)} prefill pools")
            self.route = "pin"
            k = self.prefill[pin]
            _, matched = self._hint_depth(hashes, last, k)
            self._last_hint_tokens = min(plen, matched)
            return k
        aff = rec.get("affinity")
        if aff is not None and aff in self.sticky:
            self.sticky.move_to_end(aff)
            self.counters["placed_sticky"] += 1
            self.route = "sticky"
            k = self.sticky[aff]
            _, matched = self._hint_depth(hashes, last, k)
            self._last_hint_tokens = min(plen, matched)
            return k
        # Cost-based placement over pure exact token-prefix hints:
        #   cost(k) = queued_uncached[k] + max(0, plen - eff_matched[k])
        # Shallow matches (< min_hint_tokens) are zeroed in eff_matched so shared chat-template/system headers
        # do not bias sequential cold arrivals, and per-pool bitmasks guarantee once every pool sees a shared
        # prefix of any length its advantage cancels out automatically. Deep matches (e.g. subagent forks)
        # still co-locate on the warm pool unless its backlog exceeds the saved recompute.
        matched_map = self._hint_depths(hashes, plen)
        mh = self.min_hint_tokens
        eff = {k: (m if m >= mh else 0) for k, m in matched_map.items()}
        queued = {k: 0 for k in self.prefill}
        counts = {k: 0 for k in self.prefill}
        for R in self.reqs.values():
            if R.p_state == "prefill":
                queued[R.pool] += R.est_uncached
                counts[R.pool] += 1
        n_p = len(self.prefill)
        k = min(self.prefill, key=lambda p: (queued[p] + max(0, plen - eff[p]), counts[p], p))
        self._last_hint_tokens = matched_map[k]
        if eff[k] > 0 and (n_p == 1 or eff[k] > min(eff.values())):
            self.counters["placed_prefix"] += 1
            self.route = "prefix"
        else:
            self.counters["placed_least"] += 1
            self.route = "least"
        return k

    def _remember(self, k: int, rec: dict, hashes) -> None:
        aff = rec.get("affinity")
        if aff is not None:
            self.sticky[aff] = k
            self.sticky.move_to_end(aff)
            while len(self.sticky) > STICKY_MAX:
                self.sticky.popitem(last=False)
        last = snapshot_blocks(prompt_len(rec)) - 1
        if not self.cost:  # main's hints: the last pool per hinted block
            for j, h in enumerate(hashes):
                if (j + 1) % HINT_EVERY == 0 or j == last:
                    self.hints[h] = k
                    self.hints.move_to_end(h)
            while len(self.hints) > HINT_MAX:
                self.hints.popitem(last=False)
            return
        he = self.hint_every
        bit = 1 << k
        hints = self.hints
        for j, h in enumerate(hashes):
            if (j + 1) % he == 0 or j == last:
                hints[h] = hints.get(h, 0) | bit
                hints.move_to_end(h)
        while len(hints) > ROUTER_HINT_MAX:
            hints.popitem(last=False)

    # ------------------------------------------------------------------------------------------ frontend side
    def on_frontend(self, raw: bytes) -> None:
        D = cpu_diag.get()
        if D is not None:
            t0 = time.perf_counter()
        rec = json.loads(raw)
        rid = rec["rid"]
        if rec["op"] == "new":
            if D is not None:
                t1 = time.perf_counter()
                D.add("router.loads", t1 - t0)
                D.count("router.record_bytes", len(raw))
            # plan 105 (the deployment's record_hashes): the frontend's block hashes ride as the last field "ph". They
            # place the request (checked: ValueError when they do not chain), the prefill pool gets them with the
            # record, and decode gets the record without them (R.raw: today's bytes). FLASHNEXT_CPU_DIAG's router.hash
            # then times the check and the strip instead of the block hashes
            ph = rec.pop("ph", None)
            if ph is not None:
                check_ph(self._tokens(rec), ph)
            if not self.reqs:
                self.last_progress = time.monotonic()  # nothing was in flight: the clock starts now
            R = Req(rid, rec, raw if ph is None else strip_ph(raw))
            hashes = block_hashes(self._tokens(rec)) if ph is None else ph
            if D is not None:
                t2 = time.perf_counter()
                D.add("router.hash", t2 - t1)
            R.pool = self._place(rec, hashes)
            R.route = self.route
            R.est_uncached = max(0, prompt_len(rec) - self._last_hint_tokens)
            self._remember(R.pool, rec, hashes)
            self.reqs[rid] = R
            self.counters["requests"] += 1
            if D is not None:
                t3 = time.perf_counter()
                D.add("router.place", t3 - t2)
            self.inboxes[R.pool].put(raw)
            if D is not None:
                D.add("router.put", time.perf_counter() - t3)
            if self.announce == "arrival":
                self._announce(R)
            elif self.announce == "soft":
                self._soft_hint(R)
            return
        R = self.reqs.get(rid)
        if R is None or R.cancelling:
            return
        R.cancelling = True
        self.counters["cancels"] += 1
        if R in self.backlog:
            self.backlog.remove(R)
        if R.p_state != "done":
            self.inboxes[R.pool].put(raw)
        if R.d_state != "done":
            if R.announced:
                self.inboxes[self.decode].put(raw)
            else:  # never announced: the decode pool holds no request of it (a soft hint at most: cleared, no ack)
                if R.hinted:
                    self.inboxes[self.decode].put(raw)
                R.d_state = "done"
        self._maybe_cleanup(R)

    def _announce(self, R: Req) -> None:
        R.announced = True
        self.inboxes[self.decode].put(R.raw)

    def _soft_hint(self, R: Req) -> None:
        R.hinted = True
        self.counters["soft_hints"] += 1
        pt = R.rec.get("pt")  # plan 121: the slab reference, else the prompt inline
        rec = dict(op="hint", rid=R.rid, prompt=R.rec["prompt"]) if pt is None else dict(op="hint", rid=R.rid, pt=pt)
        if R.rec.get("pd"):
            rec["pd"] = R.rec["pd"]
        self.inboxes[self.decode].put(json.dumps(rec, separators=(",", ":")).encode())

    def _to_frontend(self, kind: str, items, t: float) -> None:
        if self.frontend is not None and items:
            self.frontend.on_leader(0, kind, items, t)

    # ------------------------------------------------------------------------------------------ pool side
    def on_leader(self, k: int, kind: str, items, t: float) -> None:
        self.heartbeat[k] = time.monotonic()
        if kind == "stats":
            self.pool_stats[k] = items
            if time.monotonic() - self.last_push >= STATS_PUSH_S:
                self._push_stats(t)
            return
        if kind in PROGRESS_EVENTS:
            self.last_progress = self.heartbeat[k]
        role = self.groups[k].role
        handler = getattr(self, f"_{role}_{kind}", None)
        if handler is None:
            raise ValueError(f"router: unexpected {kind!r} event from {self.groups[k].name}")
        handler(k, items, t)

    def _prefill_admit(self, k: int, items, t: float) -> None:
        """(rid, group, cached[, detail]) -> the frontend's (rid, chip, cached, place): `place` is the request's
        placement record (requests.jsonl): pool, chip, group, the router's reason (route: pin / sticky / prefix /
        least) and the pool scheduler's admission detail (agentx_scheduler Seq.adm: why prefix / sticky / free /
        moved, the device / host hit split, restored tokens, a moved request's reason)."""
        out = []
        for item in items:
            rid, g, cached = item[0], item[1], item[2]
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.chip_p, R.cached = self._chip(k, g), cached
            R.est_uncached = max(0, prompt_len(R.rec) - cached)
            place = dict(item[3] or {}) if len(item) > 3 else {}
            place.update(pool=self.groups[k].name, chip=R.chip_p, group=g, route=R.route)
            out.append((rid, R.chip_p, cached, place))
        self._to_frontend("admit", out, t)

    def _prefill_host_cap_req(self, k: int, items, t: float) -> None:
        """Plan 71 (host_codec_ctl.py): a coded host tier's leader asks for a new cap: one host_cap record with the
        logical and the physical units to that pool; every rank applies it at the same step boundary."""
        for it in items:
            raw = json.dumps(dict(op="host_cap", rid=0, cap_units=int(it["cap_units"]),
                                  phys_units=int(it["phys_units"])), separators=(",", ":")).encode()
            self.inboxes[k].put(raw)
            self.counters["host_cap_reqs"] = self.counters.get("host_cap_reqs", 0) + 1

    def _prefill_prefilled(self, k: int, items, t: float) -> None:
        now = time.monotonic()
        for rid, g, c1, y1, drafts, cached in items:
            R = self.reqs.get(rid)
            if R is None or R.p_state != "prefill":
                continue
            R.p_state, R.c1, R.y1, R.drafts, R.t_ready = "ready", c1, y1, list(drafts), now
            if R.cancelling:
                continue
            rec = R.rec
            reason = ("eos" if (not rec["ignore_eos"] and y1 in set(rec["eos"])) else
                      "length" if rec["max_new"] <= 1 else None)
            early = reason is not None and (self.first_token == "prefill" or self.early_finish)
            if self.first_token == "prefill" or early:
                self.samples["ttft_ms"].append(1e3 * (now - R.t_arrive))
                self._to_frontend("tokens", [(rid, [y1], reason)], t)
                if early:  # done at y1: release both pools (their acks clean up)
                    R.done_early = True
                    self.counters["early_finish"] += 1
                    cancel = json.dumps({"op": "cancel", "rid": rid}).encode()
                    R.cancelling = True
                    self.inboxes[R.pool].put(cancel)
                    if R.announced or R.hinted:  # a soft hint only: the cancel clears it (no ack)
                        self.inboxes[self.decode].put(cancel)
                    if not R.announced:  # announce "prefilled" / "soft": the decode pool holds no request of it
                        R.d_state = "done"
                    continue
            if not R.announced:  # announce "prefilled": the decode pins its match from here to the import
                self._announce(R)
            self._try_export(R)

    def _prefill_exported(self, k: int, items, t: float) -> None:
        now = time.monotonic()
        for rid, ok, nbytes in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.p_state, R.t_exported = "done", now
            self.counters["exports"] += 1
            self.counters["export_bytes"] += nbytes or 0
            if R.t_export is not None:
                self.samples["export_ms"].append(1e3 * (now - R.t_export))
            if R.cancelling or R.d_state == "done":
                self._free(R)
                self._maybe_cleanup(R)
                continue
            rec = R.rec
            prompt = self._tokens(rec)
            imp = dict(op="import", rid=rid, c0=R.c_d, c1=R.c1, offset=R.extent[0], nbytes=R.extent[1], y1=R.y1,
                       drafts=R.drafts, ngram_ctx=list(prompt[max(0, R.c1 - 2):R.c1]),
                       emit_y1=self.first_token == "decode")
            R.import_sent, R.d_state = True, "importing"
            self.inboxes[self.decode].put(json.dumps(imp, separators=(",", ":")).encode())

    def _prefill_cancelled(self, k: int, items, t: float) -> None:
        out = []
        for rid in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.p_state = "done"
            if not R.import_sent:
                self._free(R)
            if not R.announced and not R.done_early:  # the decode pool never heard of it: this is the last ack
                out.append(rid)
            self._maybe_cleanup(R)
        self._to_frontend("cancelled", out, t)

    def _decode_announced(self, k: int, items, t: float) -> None:
        for rid, chip, c_d in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.chip_d, R.group_d, R.c_d, R.d_state = self._chip(k, chip), chip, c_d, "announced"
            if self.kv_diag:
                R.t_announced = time.monotonic()
            if not R.cancelling:
                self._try_export(R)

    def _decode_imported(self, k: int, items, t: float) -> None:
        now = time.monotonic()
        for rid, chip in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.d_state, R.t_imported = "running", now
            self.counters["imports"] += 1
            self.counters["delta_tokens"] += R.c1 - R.c_d
            if R.c_d:
                self.counters["cd_hits"] += 1
                self.counters["cd_tokens"] += R.c_d
            else:
                self.counters["full_transfers"] += 1
            self.samples["handoff_ms"].append(1e3 * (now - R.t_ready))
            if R.t_exported is not None:
                self.samples["import_wait_ms"].append(1e3 * (now - R.t_exported))
            if self.first_token == "decode":
                self.samples["ttft_ms"].append(1e3 * (now - R.t_arrive))
            if self.kv_diag:
                self._to_frontend("place", [(rid, dict(kv=self._kv_record(R)))], t)
            self._free(R)

    @staticmethod
    def _kv_record(R: Req) -> dict:
        """FLASHNEXT_PD_KV_DIAG: one import (diagnostic only): the decode match c_d and the prefill's c1 (tokens),
        the decode chip, and the hand-off's stages in ms (router clock): prefilled -> announced (the decode
        leader's inbox and step), the later of the two -> export order (the arena backlog), order -> exported (the
        prefill leader's inbox, its export budget and the export), exported -> imported."""
        def ms(a, b):
            return None if a is None or b is None else round(1e3 * (b - a), 1)

        ts = [x for x in (R.t_ready, R.t_announced) if x is not None]
        start = max(ts) if ts else None
        return dict(c_d=R.c_d, c1=R.c1, chip_d=R.chip_d, ready_to_announced_ms=ms(R.t_ready, R.t_announced),
                    to_order_ms=ms(start, R.t_export), order_to_exported_ms=ms(R.t_export, R.t_exported),
                    exported_to_imported_ms=ms(R.t_exported, R.t_imported))

    def _decode_tokens(self, k: int, items, t: float) -> None:
        self._to_frontend("tokens", items, t)
        for rid, toks, reason in items:
            if reason is not None:
                R = self.reqs.get(rid)
                if R is not None:
                    R.d_state = "done"
                    self._maybe_cleanup(R)

    def _decode_cancelled(self, k: int, items, t: float) -> None:
        out = []
        for rid in items:
            R = self.reqs.get(rid)
            if R is None:
                continue
            R.d_state = "done"
            if R.import_sent:  # dropped from the import queue unread, or imported then cancelled (freed already)
                self._free(R)
            if not R.done_early:
                out.append(rid)
            self._maybe_cleanup(R)
        self._to_frontend("cancelled", out, t)

    # ------------------------------------------------------------------------------------------ arena
    def _try_export(self, R: Req) -> bool:
        if R.p_state != "ready" or R.d_state != "announced" or R.cancelling or R.extent is not None:
            return False
        if self.backlog and self.backlog[0] is not R:
            self._wait(R)  # FIFO: an earlier request is waiting for an extent
            return False
        nbytes = pd_wire.extent_nbytes(self.geom, R.c_d, R.c1, self.tp)
        if nbytes > self.alloc.capacity * self.alloc.unit:
            self.fail(f"request {R.rid}'s hand-off record of [{R.c_d}, {R.c1}) needs {nbytes} B per TP rank, more "
                      f"than the {self.alloc.capacity * self.alloc.unit} B arena")
            return False
        top = self.arena_chip_top.get(R.chip_p, self.arena_top.get(R.pool, False))
        ext = self.alloc.alloc(nbytes, top=top)
        if ext is None:
            self._wait(R)
            return False
        if self.backlog and self.backlog[0] is R:
            self.backlog.popleft()
            self.samples["backlog_ms"].append(1e3 * (time.monotonic() - R.t_export))
        R.extent, R.p_state, R.t_export = ext, "exporting", time.monotonic()
        rec = dict(op="export", rid=R.rid, c0=R.c_d, offset=ext[0], nbytes=ext[1])
        self.inboxes[R.pool].put(json.dumps(rec, separators=(",", ":")).encode())
        return True

    def _wait(self, R: Req) -> None:
        if R not in self.backlog:
            self.backlog.append(R)
            R.t_export = time.monotonic()  # the backlog wait counts until the export is sent
            self.counters["backpressure"] += 1

    def _free(self, R: Req) -> None:
        if R.extent is None:
            return
        self.alloc.free(R.extent[0])
        R.extent = None
        while self.backlog:
            head = self.backlog[0]
            if head.cancelling or head.p_state != "ready" or head.extent is not None:
                self.backlog.popleft()
                continue
            if not self._try_export(head):
                break

    def _maybe_cleanup(self, R: Req) -> None:
        if R.p_state == "done" and R.d_state == "done" and R.extent is None:
            if self.reqs.pop(R.rid, None) is R and "pt" in R.rec:
                self.slab.free(R.rec["pt"])  # plan 121: reused after the slab's hold
            if self.debug:
                self.debug_done.append(dict(
                    request_id=R.rec.get("request_id"), rid=R.rid, pool=self.groups[R.pool].name, chip_p=R.chip_p,
                    chip_d=R.chip_d, group_d=R.group_d, prompt=prompt_len(R.rec), cached=R.cached, c_d=R.c_d,
                    c1=R.c1, cancelled=R.cancelling and not R.done_early,
                    handoff_ms=None if R.t_imported is None else round(1e3 * (R.t_imported - R.t_ready), 2)))

    # ------------------------------------------------------------------------------------------ statistics
    def stats(self) -> dict:
        states = collections.Counter(f"{R.p_state}/{R.d_state}" for R in self.reqs.values())
        return dict(counters=dict(self.counters), inflight=len(self.reqs), backlog=len(self.backlog),
                    early_finish=self.early_finish, announce=self.announce,
                    states=dict(states), arena=self.alloc.stats() if self.alloc else None,
                    arena_touched_bytes=[touched_bytes(a) for a in self.arenas],
                    latency_ms={k: _pcts(list(v)) for k, v in self.samples.items()},
                    heartbeat_age_s={self.groups[k].name: round(time.monotonic() - v, 1)
                                     for k, v in self.heartbeat.items()},
                    first_token=self.first_token, profile_sent=self.profile_sent, numa=self.numa,
                    **({"prompt_slab": self.slab.stats()} if self.slab is not None else {}),
                    **({"debug_done": list(self.debug_done)} if self.debug else {}))

    def _push_stats(self, t: float) -> None:
        self.last_push = time.monotonic()
        pools = {self.groups[k].name: st for k, st in self.pool_stats.items()}
        pre = [self.pool_stats[k] for k in self.prefill if self.pool_stats[k]]
        dec = self.pool_stats[self.decode] or {}

        def summed(name):
            acc = collections.Counter()
            for st in pre:
                for key, v in (st.get(name) or {}).items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        acc[key] += v
            return dict(acc)

        merged = dict(prefix_cache=summed("prefix_cache"), placement=dict(
            sticky=self.counters["placed_sticky"], prefix=self.counters["placed_prefix"],
            least_loaded=self.counters["placed_least"]), steps=summed("steps"), step_wall_s=summed("step_wall_s"),
            router=self.stats(), pools=pools)
        if dec.get("spec") is not None:
            merged["spec"] = dec["spec"]
        self._to_frontend("stats", merged, t)

    # ------------------------------------------------------------------------------------------ watchdog
    async def watch(self, stop_event) -> None:
        period = min(WATCH_PERIOD_S, self.stall_s / 4,
                     *([self.progress_s / 4] if self.progress_s > 0 else []),
                     *([self.idle_pool_s / 4] if self.idle_pool_s > 0 else []))
        while not stop_event.is_set():
            await asyncio.sleep(period)
            if self.serving and self.check(time.monotonic()):
                return

    def check(self, now: float) -> bool:
        """One watchdog pass; True when it failed the service."""
        if self.profile_trigger and self.profile_sent is None:
            self._profile_poll()
        silent = [(now - last, k) for k, last in self.heartbeat.items() if now - last > self.stall_s]
        if silent:
            idle, k = max(silent)
            g = self.groups[k]
            what = (f"pool {g.name} ({g.role}) leader silent for {idle:.0f}s while serving ({len(self.reqs)} "
                    f"requests in flight)")
            if self.silent_dumped != g.name:
                self.silent_dumped = g.name
                self.take_dump(f"{what}; dump at {self.stall_s:.0f}s, fail at {self.kill_s:.0f}s", now)
            if idle > self.kill_s:
                dump = self.take_dump(f"{what}; failing (limit {self.kill_s:.0f}s)", now)
                self.fail(f"{what} (dump at {self.stall_s:.0f}s, limit {self.kill_s:.0f}s)", pool=g.name,
                          ranks=dump.get("ranks"))
                return True
            return False
        if self.silent_dumped is not None:
            # A previously silent leader resumed; don't charge silence duration to the idle-pool timer.
            self._pf_idle_since = {k: None for k in self.prefill}
        self.silent_dumped = None
        if self.idle_pool_s > 0 and len(self.prefill) > 1:
            # Fail fast if a live prefill pool does 0 carrying steps for idle_pool_s while unpinned requests wait
            # in prefill on another prefill pool that IS actively stepping (catches asymmetric router starvation
            # that the silent-pool watchdog misses, while deferring global hangs to progress_s).
            unpinned_waiting = sum(
                1 for R in self.reqs.values() if R.p_state == "prefill" and R.route != "pin" and R.chip_p is None
            )
            cur_map: dict[int, int] = {}
            advanced: set[int] = set()
            for k in self.prefill:
                st = self.pool_stats.get(k)
                if st is None:
                    self._pf_idle_since[k] = None
                    continue
                steps_d = st.get("steps") or {}
                cur_steps = int(steps_d.get("prefill_carrying", steps_d.get("prefill", 0)))
                prev_steps = self._pf_last_steps.get(k)
                self._pf_last_steps[k] = cur_steps
                cur_map[k] = cur_steps
                if prev_steps is not None and cur_steps > prev_steps:
                    self._pf_last_step_t[k] = now
                    advanced.add(k)
            for k in self.prefill:
                if k not in cur_map or unpinned_waiting <= 0 or k in advanced:
                    self._pf_idle_since[k] = None
                    continue
                other_waiting = any(
                    R.p_state == "prefill" and R.route != "pin" and R.chip_p is None and R.pool != k
                    for R in self.reqs.values()
                )
                if not other_waiting:
                    self._pf_idle_since[k] = None
                    continue
                since = self._pf_idle_since.get(k)
                if since is None:
                    self._pf_idle_since[k] = now
                elif now - since > self.idle_pool_s:
                    other_active = any(
                        j != k and self._pf_last_step_t.get(j, -1.0) >= since for j in self.prefill
                    )
                    if not other_active:
                        continue
                    g = self.groups[k]
                    msg = (f"pool {g.name} (prefill) idle for {now - since:.0f}s (steps stuck at {cur_map[k]}) "
                           f"while {unpinned_waiting} unpinned request(s) wait on another prefill pool")
                    dump = self.take_dump(msg, now)
                    self.fail(f"{msg} (limit {self.idle_pool_s:.0f}s; counters {dump['router']['counters']})",
                              pool=g.name, dump=dump)
                    return True
        if self.progress_s > 0 and self.reqs and now - self.last_progress > self.progress_s:
            msg = f"no progress for {now - self.last_progress:.0f}s with {len(self.reqs)} requests in flight"
            dump = self.take_dump(msg, now)
            self.fail(f"{msg} (limit {self.progress_s:.0f}s; states {dump['router']['states']})", pool=None,
                      dump=dump)
            return True
        return False

    def take_dump(self, reason: str, now: float | None = None) -> dict:
        """The stall dump: the router's and pools' state, then the supervisor's rank dump (flight records, stacks);
        logged. Never raises."""
        self.dumps += 1
        dump = self.stall_dump(now)
        dump["reason"] = reason
        if self.on_stall is not None:
            try:
                dump["ranks"] = self.on_stall(reason, dump)
            except Exception as e:  # noqa: BLE001 - a failed rank dump must not hide the stall itself
                dump["ranks"] = dict(error=f"{type(e).__name__}: {e}")
        self.log(f"router: stall dump {self.dumps} ({reason}) {json.dumps(dump, default=str, separators=(',', ':'))}")
        return dump

    def _profile_poll(self) -> None:
        """PROFILE_TRIGGER_ENV: once the file exists, one record op "profile" to its prefill pool (never fatal)."""
        if not os.path.exists(self.profile_trigger):
            return
        try:
            with open(self.profile_trigger) as f:
                spec = json.load(f)
            name = spec.get("pool") or "prefill0"
            k = next(g.index for g in self.groups if g.name == name and g.role == "prefill")
            rec = dict(op="profile", rid=0, steps=int(spec.get("steps") or 10), dir=str(spec["dir"]))
        except Exception as e:  # noqa: BLE001 - a bad trigger is logged, the service runs on
            self.profile_sent = dict(error=f"{type(e).__name__}: {e}"[:300], t=time.time())
            self.log(f"router: profile trigger refused: {self.profile_sent['error']}")
            return
        self.inboxes[k].put(json.dumps(rec, separators=(",", ":")).encode())
        self.profile_sent = dict(rec, pool=name, t=time.time())
        self.log(f"router: profile request to {name}: {json.dumps(rec)}")

    def stall_dump(self, now: float | None = None) -> dict:
        """The router's state and each pool's last statistics, compacted to what explains a hang."""
        pools = {}
        now = time.monotonic() if now is None else now
        for k, st in self.pool_stats.items():
            st = st or {}
            keep = ("step", "running", "waiting", "waiting_free", "groups", "pd", "steps", "retention")
            pools[self.groups[k].name] = {kk: st.get(kk) for kk in keep if kk in st}
            pools[self.groups[k].name]["heartbeat_age_s"] = round(now - self.heartbeat[k], 1)
            if st.get("step_trace") and self.groups[k].role == "decode":  # the last decode steps before the stall
                pools[self.groups[k].name]["step_trace"] = st["step_trace"][-STALL_TRACE:]
        r = self.stats()
        return dict(router={k: r[k] for k in ("inflight", "backlog", "states", "arena", "counters")}, pools=pools)
