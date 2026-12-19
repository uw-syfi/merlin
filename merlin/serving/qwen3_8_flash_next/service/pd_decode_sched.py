"""The decode pool's replicated scheduler (plan 57, `PDDecodeScheduler`) on plan 56's decode engine (PD_DECODE_8C:
DP8 x TP4, one DP group per chip, MTP k = 2, sampled verify).

Every rank applies the leader's broadcast records at the step boundary in the same order, so every decision below
is a deterministic function of the records and the replicated state (no clock enters one).

- **announce** (record op `new`: the frontend's record of a new request, forwarded by the router when the request
  arrives, while it prefills elsewhere): choose the chip, match that chip's retention trie and pin the matched path
  (pin counts, no allocation); the leader emits `announced` [(rid, chip, c_d)] within one step. c_d is a whole number
  of 32-token blocks below the prompt's length (at least one prompt token is always transferred).
  Chip: the deepest retention match when it is at least `MATCH_MIN` tokens, else (and on ties) the least loaded chip
  ((running + queued + announced) / max_num_seqs), then the most free KV blocks, then the lowest index. Under plan
  100's decode rungs (decode_rungs.py) a chip at the placement cap (the smallest decode rung holding the
  pool's load spread evenly; none at the top rung) gives the request to the best chip under the cap, and each decode
  step runs the pool's rung (grows at once, shrinks after RUNG_HOLD steps that fit a lower one).
  **Pin budget**: the chip's pinned retention blocks stay within `pin_budget` per KV shard = its blocks minus the
  blocks of the largest admissible request ([0, max_context + max(L, 2k)), at most the whole chip); a deeper match
  is pinned only as far as the budget allows (c_d shrinks; counters pin_truncated / pin_truncated_tokens). Without
  it, pins of requests still prefilling (or queued behind) could hold a chip's KV so that its FIFO head never fits:
  nothing would drain, the arena would fill with queued records and both prefill pools would stall behind it (job
  220, AgentX C144 warmup). With it, once the chip's running and importing requests drain, its free plus unpinned
  retained blocks are >= the head's need: the head is always admitted eventually.
- **import** (record op `import`: the router's, once the prefill pool exported [c_d, c1) into arena extent `offset`):
  the request queues on its chip (FIFO). Admission: fewer than max_num_seqs running, the state slots of one request,
  and the KV blocks of its whole life [c_d, c1 + max_new + max(L, 2k)) beyond the pinned prefix (the verify rows and the
  MTP draft passes' writes past the last token, plan 56's 6b04013); unpinned retained paths are
  evicted least recently used first (leaves only), and only when that makes the request fit (else it waits, FIFO).
  Admitted requests are imported by every rank (`importer`: the chip's cores read their arena's record and run the
  engine's import into blocks of the chip's allocator sharing the pinned prefix), then `sync()` (the pool's gloo
  barrier: no core reads the extent any more) and the leader emits `imported` [(rid, chip)] (the router frees the
  extent) and the first token y1 (the record's; output index 0) unless the router already streamed it
  (`first_token` "prefill").
- **async import** (FLASHNEXT_PD_ASYNC_HANDOFF=1: `stager`, pd_rank.AsyncImport): admission is the same, but its import
  is bookkeeping only (the blocks, the slot, the request's host fields) and the request waits in `importing`. Every
  step plans one round per chip (`_plan_round`: up to stager.per_step 64-block chunks FIFO over the chip's importing
  requests, then at most one final: open keys and state), a function of the replicated state, and the chip's cores
  launch it inside the decode step (Engine.decode_step between=: after its launches, before its readback; alone
  when nothing runs) into staging buffers, without waiting. A request joins the running set in the step after its
  final (its puts run before that step's regions: executions retire in order). After that step's readback the
  launches before it have run: `sync()`, then the leader emits `imported` (the router frees the extent) and y1. A
  request cancelled while importing gets no further rounds; it is released and acked the same way.
- **decode**: one `Engine.decode_step` per step over every running request (the first verify of an imported request
  carries [y1, d1] and a repeated pad row: plan 56's short-draft rule). Sampling: per request L = k + 1 tuples, row j
  with the uniform of output index n_out + j (the request's key: seed, else rid, as AgentXScheduler.sampling; the
  prefill sampled output 0). `FLASHNEXT_MTP_ACCEPT=synthetic` (the measure): each verify commits n = clamp(round(AL
  (S + 1) - C), 1, k + 1) tokens (S / C: the pool's verify steps / committed tokens so far; error diffusion to the
  frozen AL), passed to the engine as `accept`; "real" (the check): exact acceptance.
  /state `spec` counters: verify_steps, drafted_tokens (k per verify), committed_tokens (per verify, after the
  max_tokens / stop cut). Per chip (stats `groups[g].spec`): the same two counts over all requests and over the
  exact-acceptance ones (`real_*`: under synthetic acceptance only the debug "accept": "real" requests), so a smoke
  reads each chip's real AL.
- **retention**: a finished request's blocks [0, 32 floor(seq_len / 32)) (prompt and accepted outputs) go into its
  chip's `RetentionTrie` (KV only: no state; a match is any block boundary of a path) and the request is released.
  A cancelled request is released without retention.
- **soft hint** (FLASHNEXT_PD_ANNOUNCE=soft; record op `hint`: the router's at arrival, the announce itself still at
  "prefilled"): the deepest retention match of the prompt (at least `MATCH_MIN` tokens, on any chip; pd.chip's when
  set) is marked as a queued session's: eviction for admission takes unhinted leaves first, then hinted ones, least
  recently used first in each class. A hint never pins: hinted blocks stay reclaimable, so admission is never held by
  it. Cleared at the request's import or cancel (the router sends a cancel for a hinted request that ends before its
  announce; it gets no ack: the pool holds no request for it).
- **Step trace** (plan 57 Job G'; stats `step_trace`: the last DTRACE_STATS of a DTRACE_KEEP ring, one dict per decode
  step, keys in DTRACE_FIELDS): the bucket the engine ran (B, C: one per step, SPMD over every group), per group
  [requests, live rows (requests x L), deepest seq_len before the step], the step's admitted / joined / finished
  requests, the host time before the step (records, admission, imports: sched_ms) and decode_step's wall (step_ms)
  split into the verify and MTP forwards' launch and readback wait (Engine.forwards), the region launches, the last
  region launched and the last wait (the rank's flight record, Engine.flight: None without one), the async import
  round's issue and barrier. The rank's flight record (service/flight.py) is updated at every stage of the step
  (apply, admit, decode with the per-group requests, retire / barrier), so a step that never returns is still named.
"""

from __future__ import annotations

import collections
import heapq
import inspect
import json
import os
import random
import time
from array import array
from collections import namedtuple

from .decode_rungs import make_rungs
from .native_trie import u32 as native_u32
from .prefix_cache import BLOCK
from .protocol import announce_mode, kv_diag_enabled
from .scheduler import StepInfo, clip

MATCH_MIN = 2048  # tokens: a shallower retention match does not pull a request to a busier chip
DTRACE_KEEP = 512  # decode steps kept (step trace)
DTRACE_STATS = 128  # the last of them in each stats() (pushed every 0.5 s: ~5 steps; /state is read every 10 s)
DTRACE_FIELDS = ("step", "t", "B", "C", "groups", "admitted", "joined", "finished", "sched_ms", "step_ms",
                 "dec_launch_ms", "dec_wait_ms", "mtp_launch_ms", "mtp_wait_ms", "mtp_passes", "launches",
                 "last_region", "last_wait", "issue_ms", "barrier_ms")
# the AgentX contract's frozen acceptance lengths per draft length (the evaluator passes FLASHNEXT_MTP_AL_TABLE)
AL_TABLE_DEFAULT = {1: 1.65, 2: 2.06, 3: 2.32, 4: 2.47, 5: 2.59, 6: 2.66}
Prefix = namedtuple("Prefix", "depth blocks ngram_ctx")  # state.Alloc.new_request's prefix (KV only, no slot)


def _pcts(xs) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return dict(n=len(s), p50=round(s[len(s) // 2], 3), p90=round(s[min(len(s) - 1, int(0.9 * len(s)))], 3),
                max=round(s[-1], 3), mean=round(sum(s) / len(s), 3))


def mtp_accept_mode(env=None) -> str:
    mode = (os.environ if env is None else env).get("FLASHNEXT_MTP_ACCEPT", "") or "real"
    if mode not in ("real", "synthetic"):
        raise ValueError(f"FLASHNEXT_MTP_ACCEPT must be 'real' or 'synthetic', got {mode!r}")
    return mode


def mtp_al(k: int, env=None) -> float:
    """The frozen acceptance length of k drafts: FLASHNEXT_MTP_AL_TABLE (the evaluator's) else the contract's."""
    raw = (os.environ if env is None else env).get("FLASHNEXT_MTP_AL_TABLE", "")
    return float(json.loads(raw)[str(k)]) if raw else float(AL_TABLE_DEFAULT[k])


def check_accept_hook(eng) -> None:
    """FLASHNEXT_MTP_ACCEPT=synthetic forces each request's accepted drafts through decode_step(..., accept=)."""
    if "accept" not in inspect.signature(eng.decode_step).parameters:
        raise RuntimeError("FLASHNEXT_MTP_ACCEPT=synthetic needs Engine.decode_step(..., accept=) (forced "
                           "acceptance per request); this engine has none")


class SynAccept:
    """Deterministic error diffusion of the synthetic acceptance (as glm5_flash's SynAccept, settled at once: the
    decode steps here are synchronous)."""

    def __init__(self, al: float, k: int):
        assert k >= 1 and 1.0 <= al <= k + 1, (al, k)
        self.al, self.k = float(al), k
        self.steps = self.committed = 0
        self.p_steps = self.p_comm = 0

    def plan(self) -> int:
        """Accepted drafts a (committed n = a + 1) of the next verify of the step being composed."""
        n = int(self.al * (self.steps + self.p_steps + 1) - (self.committed + self.p_comm) + 0.5)
        n = min(max(n, 1), self.k + 1)
        self.p_steps += 1
        self.p_comm += n
        return n - 1

    def settle(self, committed: list[int]) -> None:
        self.p_steps = self.p_comm = 0
        self.steps += len(committed)
        self.committed += sum(committed)


# ---------------------------------------------------------------------------------------------- retention trie
class _Node:
    __slots__ = ("key", "block", "parent", "children", "pins", "last", "depth", "hints", "gen")

    def __init__(self, key, block, parent, depth):
        self.key, self.block, self.parent, self.depth = key, block, parent, depth
        self.children: dict = {}
        self.pins = 0
        self.last = 0
        self.hints = 0  # soft hints of queued sessions (FLASHNEXT_PD_ANNOUNCE=soft): evicted after unhinted nodes
        self.gen = 0  # lazy-deletion generation in RetentionTrie._heap


class RetentionTrie:
    """KV-only retention of one decode chip: a trie of exact 32-token block tuples, one physical block per node (the
    trie holds one reference per node block through the chip's allocator). A match is the deepest node on the
    tokens' path with depth < len(tokens); a pin holds a path (no eviction); eviction removes the least recently used
    unpinned leaf (its block returns to the free lists unless a live request still shares it).

    FLASHNEXT_NATIVE_TRIE=dec (plan 114; default off): RetentionTrie(alloc) builds the exact native twin instead
    (native_trie.NativeRetentionTrie: the same decisions, nodes in C++, no Python objects per node); backend="py"
    forces this class (the native twin's self-test reference), backend="native" the twin."""

    backend = "py"

    def __new__(cls, alloc=None, *args, backend: str | None = None, **kw):
        if cls is RetentionTrie and backend != "py":
            from . import native_trie

            if backend == "native" or (backend is None and native_trie.decode_native()):
                return native_trie.NativeRetentionTrie(alloc)
            if backend is not None:
                raise ValueError(f"RetentionTrie backend {backend!r}: expected 'py' or 'native'")
        return super().__new__(cls)

    def __init__(self, alloc, *, backend: str | None = None):
        self.alloc = alloc
        self.root = _Node(None, None, None, 0)
        self.leaves: set = set()
        self._heap: list = []  # lazy min-heap of (hints > 0, last, depth, block, gen, node) for O(log L) victim()
        self._gen = 0
        self.n_nodes = 0
        self.version = 0
        self.pinned = [0] * alloc.shards  # nodes with pins > 0 per KV shard (their blocks are not reclaimable)
        self._pinned_nodes: set = set()
        self._pin_version = 0
        self._fast_reclaim = hasattr(alloc, "trie_hold") and getattr(alloc, "counted_trie", None) is None
        if self._fast_reclaim:
            alloc.counted_trie = self
        self._reclaim_cache = None  # ((trie_version, pin_version, sole_version), tuple[int, ...])
        self.counters = dict(inserts=0, inserted_blocks=0, evictions=0, matches=0, matched_tokens=0,
                             hinted_evictions=0)
        self.diag = kv_diag_enabled()
        if self.diag:  # FLASHNEXT_PD_KV_DIAG: evictions by victim class (blocks)
            # shared: a live (importing / running) request holds the block in its prefix, so evicting it frees
            # nothing (the block stays the request's, outside the trie: an orphan); idle: the trie's alone (freed)
            self.counters.update(evicted_shared=0, evicted_idle=0)

    def _walk(self, tokens, limit: int, keys: list | None = None):
        node, path = self.root, []
        for j in range(limit // BLOCK):
            ch = node.children
            if not ch:
                break
            if keys is not None:
                if j == len(keys):
                    keys.append(tuple(tokens[j * BLOCK:(j + 1) * BLOCK]))
                key = keys[j]
            else:
                key = tuple(tokens[j * BLOCK:(j + 1) * BLOCK])
            child = ch.get(key)
            if child is None:
                break
            node = child
            path.append(node)
        return path

    def match(self, tokens, keys: list | None = None) -> list:
        """The path (nodes) of the deepest retained prefix of tokens with depth < len(tokens)."""
        n = len(tokens)
        return self._walk(tokens, ((n - 1) // BLOCK) * BLOCK if n else 0, keys=keys)

    def path_blocks(self, path) -> list:
        """The blocks of a path's nodes (a pinned prefix's, for the import)."""
        return [nd.block for nd in path]

    def pin(self, path, step: int) -> None:
        S = self.alloc.shards
        for nd in path:
            if nd.pins == 0:
                self.pinned[nd.block % S] += 1
                self._pinned_nodes.add(nd)
                self._pin_version += 1
            nd.pins += 1
            nd.last = step
        if path:
            self.counters["matches"] += 1
            self.counters["matched_tokens"] += path[-1].depth

    def _push_leaf(self, nd) -> None:
        """Push a live unpinned leaf onto `_heap` (bumping `nd.gen` so stale entries are ignored lazily)."""
        if nd.parent is None or nd.children or nd.pins != 0:
            return
        self._gen += 1
        g = self._gen
        nd.gen = g
        heap = self._heap
        heapq.heappush(heap, (nd.hints > 0, nd.last, nd.depth, nd.block, g, nd))
        if len(heap) > 4 * len(self.leaves) + 1024:
            heap[:] = [it for it in heap if it[5].gen == it[4] and it[5].pins == 0
                       and not it[5].children and it[5].parent is not None]
            heapq.heapify(heap)

    def unpin(self, path) -> None:
        S = self.alloc.shards
        for nd in path:
            assert nd.pins > 0, "unpin of an unpinned retention node"
            nd.pins -= 1
            if nd.pins == 0:
                self.pinned[nd.block % S] -= 1
                self._pinned_nodes.discard(nd)
                self._pin_version += 1
        if path:
            self._push_leaf(path[-1])

    def hint(self, path) -> None:
        for nd in path:
            nd.hints += 1
        if path and path[-1].hints == 1:
            self._push_leaf(path[-1])

    def unhint(self, path) -> None:
        """Every node of a hinted path, evicted or not (an evicted node is garbage: its count no longer matters)."""
        for nd in path:
            assert nd.hints > 0, "unhint of an unhinted retention node"
            nd.hints -= 1
        if path and path[-1].hints == 0:
            self._push_leaf(path[-1])

    def affordable(self, path, budget) -> list:
        """The longest prefix of `path` (a match) whose pinning keeps every shard's pinned nodes <= budget[shard]
        (the nodes already pinned cost nothing: a pinned node's ancestors are pinned too)."""
        S = self.alloc.shards
        extra = [0] * S
        for j, nd in enumerate(path):
            if nd.pins == 0:
                sh = nd.block % S
                if self.pinned[sh] + extra[sh] >= budget[sh]:
                    return path[:j]
                extra[sh] += 1
        return path

    def insert(self, tokens, blocks, depth: int, step: int) -> int:
        """Retain tokens[:depth] held in blocks[:depth / 32] (a finished request's own lineage). Existing nodes keep
        their blocks (the request's duplicate blocks are then freed by its release). Returns the new nodes."""
        assert depth % BLOCK == 0 and len(blocks) >= depth // BLOCK and len(tokens) >= depth
        node, new = self.root, []
        for j in range(depth // BLOCK):
            key = tuple(tokens[j * BLOCK:(j + 1) * BLOCK])
            child = node.children.get(key)
            if child is None:
                child = _Node(key, blocks[j], node, (j + 1) * BLOCK)
                node.children[key] = child
                self.leaves.discard(node)
                self.leaves.add(child)
                new.append(blocks[j])
            child.last = step
            node = child
        self._push_leaf(node)
        if new:
            if self._fast_reclaim:
                held = self.alloc.trie_held
                if any(b in held for b in new):
                    self._fast_reclaim = False
                    self.alloc.trie_held.clear()
                    self.alloc.sole = [0] * self.alloc.shards
                    self.alloc.sole_version += 1
                    self.alloc.incref(new)
                else:
                    self.alloc.trie_hold(new)
            else:
                self.alloc.incref(new)
            self.n_nodes += len(new)
            self.version += 1
            self.counters["inserts"] += 1
            self.counters["inserted_blocks"] += len(new)
        return len(new)

    def victim(self):
        """The unpinned leaf to evict: unhinted before hinted, then least recently used, then the shallowest, then the
        lowest block id (a replicated tie-break: `leaves` is a set of nodes, whose iteration order follows their
        addresses, which can differ between ranks' processes; leaves of equal recency and depth could then be evicted
        in a different order on different ranks). O(log L) amortized via `_heap`."""
        heap = self._heap
        while heap:
            _, _, _, _, gen, nd = heap[0]
            if nd.gen == gen and nd.pins == 0 and not nd.children and nd.parent is not None:
                return nd
            heapq.heappop(heap)
        return None

    def evict(self, nd) -> None:
        assert not nd.children and nd.pins == 0
        if self.diag:
            self.counters["evicted_shared" if self.alloc.refcount(nd.block) > 1 else "evicted_idle"] += 1
        parent = nd.parent
        del parent.children[nd.key]
        nd.parent = None  # break parent <-> children cycle so refcounting frees evicted nodes immediately
        nd.gen = -1
        self.leaves.discard(nd)
        if parent is not self.root and not parent.children:
            self.leaves.add(parent)
            self._push_leaf(parent)
        if self._fast_reclaim and nd.block in self.alloc.trie_held:
            self.alloc.trie_release([nd.block])
        else:
            self.alloc.decref([nd.block])
        self.n_nodes -= 1
        self.version += 1
        self.counters["evictions"] += 1
        self.counters["hinted_evictions"] += nd.hints > 0

    def reclaimable(self) -> list[int]:
        """Blocks per shard that evicting every unpinned node would free (trie-only references, off pinned paths)."""
        if self._fast_reclaim:
            key = (self.version, self._pin_version, self.alloc.sole_version)
            cached = self._reclaim_cache
            if cached is not None and cached[0] == key:
                return list(cached[1])
            S = self.alloc.shards
            out = list(self.alloc.sole)
            if self._pinned_nodes:
                refs = self.alloc.refs
                for nd in self._pinned_nodes:
                    if refs.get(nd.block, 0) == 1:
                        out[nd.block % S] -= 1
            self._reclaim_cache = (key, tuple(out))
            return out
        S = self.alloc.shards
        out = [0] * S
        stack = list(self.root.children.values())
        while stack:
            nd = stack.pop()
            stack.extend(nd.children.values())
            if nd.pins == 0 and self.alloc.refcount(nd.block) == 1:
                out[nd.block % S] += 1
        return out

    @property
    def cached_tokens(self) -> int:
        return self.n_nodes * BLOCK


# ---------------------------------------------------------------------------------------------- the scheduler
class DSeq:
    __slots__ = ("rid", "request_id", "prompt", "max_new", "ignore_eos", "eos", "temperature", "top_k", "top_p",
                 "seed", "chip", "path", "c_d", "imp", "req", "n_out", "out", "state", "pd", "real", "t_queued",
                 "job", "issued", "join_at", "t_admit", "u32")

    def __init__(self, rec: dict):
        self.rid = rec["rid"]
        self.request_id = rec.get("request_id")
        self.prompt = rec["prompt"]
        self.max_new = rec["max_new"]
        self.ignore_eos = rec["ignore_eos"]
        self.eos = frozenset(rec["eos"])
        self.temperature = float(rec.get("temperature", 0.0) or 0.0)
        self.top_k = int(rec.get("top_k", 1) or 1)
        self.top_p = float(rec.get("top_p", 1.0) if rec.get("top_p") is not None else 1.0)
        self.seed = rec.get("seed")
        self.chip = None
        self.path = []
        self.c_d = 0
        self.imp = None
        self.req = None
        self.n_out = 0
        self.out: list = []
        self.state = "announced"
        self.pd = rec.get("pd") or {}  # debug knobs (FLASHNEXT_PD_DEBUG=1 at the frontend): chip, accept
        self.real = self.pd.get("accept") == "real"  # exact acceptance under FLASHNEXT_MTP_ACCEPT=synthetic
        self.t_queued = None
        self.job, self.issued, self.join_at, self.t_admit = None, 0, None, None  # the async import (stager)
        self.u32 = None  # the prompt as the native tries' uint32 buffer (FLASHNEXT_NATIVE_TRIE=dec), made once


def _ctx(s: DSeq) -> list:
    """The import prefix's n-gram context: the 2 prompt tokens before c_d, as a list (plan 121: a slab prompt is an
    array('I'))."""
    ctx = s.prompt[s.c_d - 2:s.c_d]
    return ctx.tolist() if isinstance(ctx, array) else ctx


class PDDecodeScheduler:
    def __init__(self, eng, ecfg, *, profile, max_num_seqs: int, block: int = BLOCK, emit=None, trace: bool = False,
                 clock=time.time, importer=None, sync=None, accept_mode: str | None = None, al: float | None = None,
                 stager=None, **_):
        assert block == BLOCK
        self.eng, self.ecfg, self.profile = eng, ecfg, profile
        self.G = eng.n_groups
        self.k = ecfg.mtp_k
        self.L = self.k + 1
        # positions a decode step may write past seq_len: the verify rows (L) and the MTP draft passes 2..k at up to
        # seq_len + 2k - 1 (Engine.decode_step allocates through seq_len + max(L, 2k)): reserved at admission
        self.span = max(self.L, 2 * self.k)
        self.max_seqs = min(max_num_seqs, max(profile.decode_buckets))
        self.max_context = max(profile.context_buckets)
        # plan 100 (decode rungs, decode_rungs.py): the pool's decode rung and the placement cap; None: off
        self.rungs = make_rungs(profile, self.G, self.max_seqs)
        self.emit, self.trace, self.clock = emit, trace, clock
        self.importer, self.sync = importer, sync
        self.stager = stager  # FLASHNEXT_PD_ASYNC_HANDOFF (pd_rank.AsyncImport): imports in rounds inside the steps
        self.importing: list[list[DSeq]] = [[] for _ in range(self.G)]
        self.dead: list[DSeq] = []  # cancelled while importing: released and acked after their launches have run
        self._round = None
        self.tries = [RetentionTrie(eng.alloc(g)) for g in range(self.G)]
        # FLASHNEXT_NATIVE_TRIE=dec (plan 114): the native twin; the same decisions (RetentionTrie's docstring)
        self.native = getattr(self.tries[0], "backend", "py") == "native"
        al0 = eng.alloc(0)
        cap = [ecfg.num_blocks - al0.first_block] * al0.shards  # allocatable blocks per shard (NULL / SINK excluded)
        reserve = al0.blocks_needed(0, min(self.max_context + self.span, sum(cap) * BLOCK))
        self.pin_budget = [max(0, c - r) for c, r in zip(cap, reserve)]
        self.live: dict[int, DSeq] = {}
        self.soft_hints: dict[int, tuple] = {}  # rid -> (chip, hinted path): FLASHNEXT_PD_ANNOUNCE=soft
        self.queue: list[list[DSeq]] = [[] for _ in range(self.G)]
        self.running: list[list[DSeq]] = [[] for _ in range(self.G)]
        self.announced = [0] * self.G
        self.step_no = 0
        self.last_rid = -1
        # announced at arrival, rids come in increasing order; at "prefilled", in prefill-completion order (each rid
        # still once: the router announces a request at most once)
        self.rid_ordered = announce_mode() == "arrival"
        self.accept_mode = accept_mode or (mtp_accept_mode() if self.k else "real")
        self.syn = None
        if self.k and self.accept_mode == "synthetic":
            check_accept_hook(eng)
            self.syn = SynAccept(al if al is not None else mtp_al(self.k), self.k)
        self.spec = dict(verify_steps=0, committed_tokens=0, drafted_tokens=0)
        self.spec_g = [dict(verify_steps=0, committed_tokens=0, real_verify_steps=0, real_committed_tokens=0)
                       for _ in range(self.G)]
        self.counters = dict(announced=0, imported=0, finished=0, cancelled=0, retained=0, retained_blocks=0,
                             evictions_for_admission=0, cd_hits=0, cd_tokens=0, full_transfers=0, steps=0,
                             pin_truncated=0, pin_truncated_tokens=0, hints=0, hinted=0, hinted_tokens=0,
                             decode_steps=0, import_steps=0, generation_tokens=0, first_tokens=0, admit_waits=0)
        self.wall = dict(decode=0.0, imports=0.0, sched=0.0)
        # diagnostics only (no decision reads them): import queue -> admission, decode-step wall, import-step wall,
        # the KV tokens reserved at admission (c1 + max_new + L)
        self.samples = {k: collections.deque(maxlen=4096) for k in ("admit_wait_ms", "decode_step_ms",
                                                                     "import_step_ms", "reserved_tokens")}
        if stager is not None:  # per decode step: the H2D concurrency question (staged bytes against the step time)
            self.counters.update(async_rounds=0, async_chunks=0, async_finals=0, async_bytes=0)
            self.samples.update({k: collections.deque(maxlen=4096) for k in (
                "join_steps", "decode_step_ms_staged", "decode_step_ms_unstaged", "issue_ms", "barrier_ms")})
            self.async_trace = collections.deque(maxlen=512)
        self.step_trace = collections.deque(maxlen=DTRACE_KEEP)

    # ------------------------------------------------------------------------------------------ records
    def idle(self) -> bool:
        return not any(self.running) and not any(self.queue) and not any(self.importing) and not self.dead

    def _toks(self, s: DSeq):
        """The prompt as the tries take it: the list, or (native tries) its uint32 buffer, converted once."""
        if not self.native:
            return s.prompt
        if s.u32 is None:
            s.u32 = native_u32(s.prompt)
        return s.u32

    def _choose_chip(self, s: DSeq):
        pin = s.pd.get("chip")
        if pin is not None:  # debug knob: the smoke grades every decode group on the same prompts
            if not 0 <= pin < self.G:
                raise ValueError(f"request {s.rid}: pd.chip {pin} outside the decode pool's {self.G} groups")
            return pin, self.tries[pin].match(self._toks(s))
        best = None
        keys: list | None = None if self.native else []
        toks = self._toks(s)
        cands = None if self.rungs is None else []
        for g in range(self.G):
            path = self.tries[g].match(toks, keys=keys)
            depth = path[-1].depth if path else 0
            load = len(self.running[g]) + len(self.importing[g]) + len(self.queue[g]) + self.announced[g]
            free = sum(self.eng.alloc(g).free_counts())
            key = (-(depth if depth >= MATCH_MIN else 0), load, -free, g)
            if cands is not None:
                cands.append((key, g, path, load))
            if best is None or key < best[0]:
                best = (key, g, path)
        if cands is not None:
            return self._place_capped(best, cands)
        return best[1], best[2]

    def _place_capped(self, best, cands):
        """Plan 100's placement cap (DecodeRungs.place): the chosen chip, unless its load is at the cap (the smallest
        rung holding the pool's load spread evenly; none at the top rung) while another chip is under it: then the
        best chip under the cap by the same key (the retained prefix on the first chip is not used: c_d shrinks to
        the new chip's match)."""
        g = self.rungs.place([x[0] for x in cands], [x[3] for x in cands])
        if g == best[1]:
            return best[1], best[2]
        alt = cands[g]
        d0 = best[2][-1].depth if best[2] else 0
        if d0 >= MATCH_MIN:  # its first chip held a retained prefix (a c_d hit there)
            c = self.rungs.counters
            c["diverted_hits"] += 1
            c["diverted_tokens"] += d0 - (alt[2][-1].depth if alt[2] else 0)
        return g, alt[2]

    def _hint(self, rec) -> None:
        """A queued session's soft hint: its deepest retention match (>= MATCH_MIN tokens; pd.chip's chip when set)."""
        rid = rec["rid"]
        self.counters["hints"] += 1
        if rid in self.soft_hints or rid in self.live:
            return
        pin = (rec.get("pd") or {}).get("chip")
        best = None
        keys: list | None = None if self.native else []
        toks = native_u32(rec["prompt"]) if self.native else rec["prompt"]
        for g in ([pin] if pin is not None and 0 <= pin < self.G else range(self.G)):
            path = self.tries[g].match(toks, keys=keys)
            if path and path[-1].depth >= MATCH_MIN and (best is None or path[-1].depth > best[1][-1].depth):
                best = (g, path)
        if best is not None:
            self.tries[best[0]].hint(best[1])
            self.soft_hints[rid] = best
            self.counters["hinted"] += 1
            self.counters["hinted_tokens"] += best[1][-1].depth

    def _unhint(self, rid) -> None:
        h = self.soft_hints.pop(rid, None)
        if h is not None:
            self.tries[h[0]].unhint(h[1])

    def apply(self, records) -> tuple[list, list]:
        """Returns (announced [(rid, chip, c_d)], cancelled [rid])."""
        announced, cancelled = [], []
        for rec in records:
            op, rid = rec["op"], rec["rid"]
            if op == "hint":
                self._hint(rec)
            elif op == "new":
                if rid in self.live or (self.rid_ordered and rid <= self.last_rid):
                    raise ValueError(f"engine request id {rid} is not increasing (last {self.last_rid}) or is live")
                self.last_rid = max(self.last_rid, rid)
                s = DSeq(rec)
                if len(s.prompt) + s.max_new + self.L > self.max_context:
                    raise ValueError(f"request {rid} exceeds the decode pool's {self.max_context}-token context")
                s.chip, path = self._choose_chip(s)
                s.path = self.tries[s.chip].affordable(path, self.pin_budget)
                s.c_d = s.path[-1].depth if s.path else 0
                if len(s.path) < len(path):
                    self.counters["pin_truncated"] += 1
                    self.counters["pin_truncated_tokens"] += path[-1].depth - s.c_d
                self.tries[s.chip].pin(s.path, self.step_no)
                self.announced[s.chip] += 1
                self.live[rid] = s
                announced.append((rid, s.chip, s.c_d))
                self.counters["announced"] += 1
            elif op == "import":
                self._unhint(rid)
                s = self.live.get(rid)
                if s is None:  # cancelled after the router sent the import: the cancel ack frees the extent
                    continue
                assert s.state == "announced", (rid, s.state)
                if rec["c0"] != s.c_d:
                    raise ValueError(f"import of request {rid} from c0={rec['c0']}, announced c_d={s.c_d}")
                s.imp, s.state, s.t_queued = rec, "queued", time.perf_counter()
                self.announced[s.chip] -= 1
                self.queue[s.chip].append(s)
            elif op == "cancel":
                self._unhint(rid)
                s = self.live.pop(rid, None)
                if s is None:
                    continue
                if s.state == "announced":
                    self.announced[s.chip] -= 1
                    self.tries[s.chip].unpin(s.path)
                elif s.state == "queued":
                    self.queue[s.chip].remove(s)
                    self.tries[s.chip].unpin(s.path)
                elif s.state == "importing":  # its issued rounds may still read the arena: release and ack later
                    self.importing[s.chip].remove(s)
                    self.dead.append(s)
                    self.counters["cancelled"] += 1
                    continue
                else:
                    self.running[s.chip].remove(s)
                    self.eng.release(s.req)
                cancelled.append(rid)
                self.counters["cancelled"] += 1
            else:
                raise ValueError(f"decode pool: unexpected record op {op!r}")
        return announced, cancelled

    # ------------------------------------------------------------------------------------------ admission
    @staticmethod
    def _fits(free, need) -> bool:
        return all(f >= n for f, n in zip(free, need))

    def _try_admit(self, s: DSeq) -> bool:
        g = s.chip
        if len(self.running[g]) + len(self.importing[g]) >= self.max_seqs:
            return False
        al, tr = self.eng.alloc(g), self.tries[g]
        if len(al.free_slots) < self.ecfg.slots_per_request:
            return False
        if getattr(al, "comp_slots", 0) > 0 and not al.free_comp_slots:
            return False
        total = s.imp["c1"] + s.max_new + self.span
        need = al.blocks_needed(s.c_d // BLOCK, total)
        if not self._fits(al.free_counts(), need):
            if not self._fits([f + r for f, r in zip(al.free_counts(), tr.reclaimable())], need):
                return False
            if self.native:
                # one eviction frees at most one block, so the loop below cannot fit before `deficit` evictions:
                # evicting exactly that many victims in one call is the loop's own sequence (native_trie.evict_lru)
                while not self._fits(al.free_counts(), need):
                    deficit = sum(max(0, n - f) for f, n in zip(al.free_counts(), need))
                    got = tr.evict_lru(deficit)
                    self.counters["evictions_for_admission"] += got
                    assert got == deficit, "reclaimable retention blocks were not released"
                return True
            while not self._fits(al.free_counts(), need):
                v = tr.victim()
                assert v is not None, "reclaimable retention blocks were not released"
                tr.evict(v)
                self.counters["evictions_for_admission"] += 1
        return True

    def admit(self) -> list[DSeq]:
        """FIFO per chip; returns the requests to import this step (every rank imports them in this order)."""
        out = []
        for g in range(self.G):
            while self.queue[g]:
                s = self.queue[g][0]
                if not self._try_admit(s):
                    self.counters["admit_waits"] += 1
                    break
                self.queue[g].pop(0)
                out.append(s)
                self.samples["admit_wait_ms"].append(1e3 * (time.perf_counter() - s.t_queued))
                self.samples["reserved_tokens"].append(s.imp["c1"] + s.max_new + self.span)
                # the import below allocates: account for it before the next admission of this chip
                if self.stager is None:
                    self._import(s)
                else:
                    self._begin(s)
        return out

    def _import(self, s: DSeq) -> None:
        g, rec = s.chip, s.imp
        prefix = None
        if s.c_d:
            prefix = Prefix(s.c_d, self.tries[g].path_blocks(s.path), _ctx(s))
        r = self.importer(s, rec, g, prefix)
        self.tries[g].unpin(s.path)
        assert r.seq_len == rec["c1"], (s.rid, r.seq_len, rec["c1"])
        self.eng.alloc(g).ensure_blocks(r, rec["c1"] + s.max_new + self.span)
        s.req, s.state = r, "running"
        s.n_out = 0
        self.running[g].append(s)
        self._count_import(s)

    def _count_import(self, s: DSeq) -> None:
        c = self.counters
        c["imported"] += 1
        if s.c_d:
            c["cd_hits"] += 1
            c["cd_tokens"] += s.c_d
        else:
            c["full_transfers"] += 1

    # ------------------------------------------------------------------------------------------ async import
    def _begin(self, s: DSeq) -> None:
        """Admission under the stager: import_request's bookkeeping now (every rank), the bytes in later rounds."""
        g, rec = s.chip, s.imp
        prefix = Prefix(s.c_d, self.tries[g].path_blocks(s.path), _ctx(s)) if s.c_d else None
        r, job = self.stager.begin(s, rec, g, prefix)
        self.tries[g].unpin(s.path)
        assert r.seq_len == rec["c1"], (s.rid, r.seq_len, rec["c1"])
        self.eng.alloc(g).ensure_blocks(r, rec["c1"] + s.max_new + self.span)
        s.req, s.job, s.issued, s.join_at, s.state, s.t_admit = r, job, 0, None, "importing", self.step_no
        self.importing[g].append(s)

    def _join(self) -> list[DSeq]:
        """The requests whose final round ran in the previous step join the running set (in admission order)."""
        out = []
        for g in range(self.G):
            keep = []
            for s in self.importing[g]:
                if s.join_at is not None and s.join_at <= self.step_no:
                    s.state, s.n_out = "running", 0
                    self.running[g].append(s)
                    self._count_import(s)
                    self.samples["join_steps"].append(self.step_no - s.t_admit)
                    out.append(s)
                else:
                    keep.append(s)
            self.importing[g] = keep
        return out

    def _plan_round(self) -> list:
        """This step's round per chip: (work [(job, chunk)], finals [job]): up to stager.per_step chunks FIFO over
        the chip's importing requests, then at most one final (open keys and state); a request joins in the step after
        its final. A function of the replicated state only: every rank plans the same rounds."""
        rnd = []
        for g in range(self.G):
            work, fin, budget = [], [], self.stager.per_step
            for s in self.importing[g]:
                if s.join_at is not None:
                    continue
                n = s.job.n_chunks
                while budget and s.issued < n:
                    work.append((s.job, s.issued))
                    s.issued += 1
                    budget -= 1
                if s.issued == n and not fin:
                    fin.append(s.job)
                    s.join_at = self.step_no + 1
                if not budget:
                    break
            rnd.append((work, fin))
        return rnd

    def _peek_next_round(self) -> list:
        """Read-only prediction of this rank's own group's next import round (for HostPlane background pre-packing
        into host slot `(step + 1) % 3` while the current decode step runs on NeuronCore). Mutates nothing."""
        st = self.stager
        own = getattr(self.eng, "own", 0)
        if st is None or own >= self.G or not self.importing[own]:
            return []
        work, fin, budget = [], [], st.per_step
        for s in self.importing[own]:
            if s.join_at is not None:
                continue
            issued = s.issued
            n = s.job.n_chunks
            while budget and issued < n:
                work.append((s.job, issued))
                issued += 1
                budget -= 1
            if issued == n and not fin:
                fin.append(s.job)
            if not budget:
                break
        return [(own, work, fin)] if (work or fin) else []

    def _prefetch_round(self, rnd, step_no: int) -> None:
        st = self.stager
        if st is None or not hasattr(st, "prefetch"):
            return
        own = getattr(self.eng, "own", 0)
        if own < len(rnd):
            work, fin = rnd[own]
            if work or fin:
                st.prefetch(own, work, fin, step_no % 3)

    def _prefetch_next(self, step_no: int) -> None:
        st = self.stager
        if st is None or not hasattr(st, "prefetch"):
            return
        for g, work, fin in self._peek_next_round():
            st.prefetch(g, work, fin, step_no % 3)

    def _issue(self, rnd, step_no: int | None = None) -> None:
        """Launch this step's round (the importing chip's cores; elsewhere a no-op): inside the decode step, after its
        launches (Engine.decode_step between=), or alone when no request runs."""
        t0 = time.perf_counter()
        st = self.stager
        pool = own = 0
        c = self.counters
        sno = self.step_no if step_no is None else step_no
        parity = sno % 2
        use_hslot = hasattr(st, "prefetch")
        hslot = sno % 3
        for g, (work, fin) in enumerate(rnd):
            if not work and not fin:
                continue
            pool += len(work) * st.chunk_bytes + len(fin) * st.final_bytes
            c["async_chunks"] += len(work)
            c["async_finals"] += len(fin)
            own += (st.issue(g, work, fin, parity, hslot=hslot) if use_hslot
                    else st.issue(g, work, fin, parity))[1]
        if pool:
            c["async_rounds"] += 1
            c["async_bytes"] += pool
        self._round = dict(step=sno, pool_bytes=pool, own_bytes=own,
                           issue_ms=round(1e3 * (time.perf_counter() - t0), 3), barrier_ms=0.0)

    def _retire(self, joined: list, first: list, decoded: bool, dead=None, rd=None) -> None:
        """After the step's readback: the launches issued before this step's decode step have run (executions retire in
        order), so the joined requests' extents and the cancelled ones can go. Barrier only when no decode step was
        read back (`not decoded`) or on cancelled-while-importing (`dead`): after a decoded join, NeuronCore's
        in-order queue and the step's world collective already guarantee every rank completed all prior import puts.
        dead / rd: the step's cancelled-while-importing requests and round record."""
        if dead is None:
            dead, self.dead = self.dead, []
        rd = self._round if rd is None else rd
        if joined or dead:
            t0 = time.perf_counter()
            if dead and hasattr(self.stager, "flush_prefetch"):
                self.stager.flush_prefetch()
            if not decoded:  # no decode step was read back: complete this rank's launches explicitly
                self.stager.drain()
            if self.sync is not None and (not decoded or dead):
                self.sync()
            rd["barrier_ms"] = round(1e3 * (time.perf_counter() - t0), 3)
            self.samples["barrier_ms"].append(rd["barrier_ms"])
            for s in dead:
                self.eng.release(s.req)
            if self.emit is not None:
                t = self.clock()
                if joined:
                    self.emit("imported", [(s.rid, s.chip) for s in joined], t)
                    self.emit("tokens", first, t)
                if dead:
                    self.emit("cancelled", [s.rid for s in dead], t)
        if rd["pool_bytes"]:
            self.samples["issue_ms"].append(rd["issue_ms"])
        self.async_trace.append(rd)

    # ------------------------------------------------------------------------------------------ decode
    def _key(self, s: DSeq) -> str:
        return f"s{s.seed}" if s.seed is not None else f"r{s.rid}"

    def sampling_rows(self, s: DSeq):
        """L tuples (temperature, top_k, top_p, u): row j samples output index n_out + j."""
        if s.temperature <= 0.0:
            return None
        key = self._key(s)
        return [(s.temperature, s.top_k, s.top_p, random.Random(f"{key}:{s.n_out + j}").random())
                for j in range(self.L)]

    def _retain_release(self, s: DSeq) -> None:
        r = s.req
        out = s.out[:max(0, r.seq_len - len(s.prompt))]
        if self.native:
            toks = self._toks(s) + native_u32(out)
        elif isinstance(s.prompt, array):  # plan 121: a slab prompt (uint32): the same tokens, so the same keys
            toks = s.prompt + native_u32(out)
        else:
            toks = s.prompt + out
        depth = (min(r.seq_len, len(toks)) // BLOCK) * BLOCK  # a stop cut may emit fewer tokens than it processed
        if depth:
            n = self.tries[s.chip].insert(toks, r.blocks, depth, self.step_no)
            self.counters["retained"] += 1
            self.counters["retained_blocks"] += n
        self.eng.release(r)

    def step(self, records) -> StepInfo | None:
        eng, emit = self.eng, self.emit
        t_start = time.perf_counter()
        self.step_no += 1
        fl = getattr(eng, "flight", None)
        if fl is not None:
            fl.step(self.step_no, "apply")
        announced, cancelled = self.apply(records)
        t_i = time.perf_counter()
        asy = self.stager is not None
        joined = self._join() if asy else []
        if fl is not None:
            fl.stage("admit")
        imported = self.admit()  # async: admitted (bookkeeping only), joining after their rounds
        if imported and self.sync is not None and not asy:
            if fl is not None:
                fl.stage("barrier")
            self.sync()  # every core of the pool has read its record out of the arena
        self.wall["imports"] += time.perf_counter() - t_i
        if imported and not asy:
            self.samples["import_step_ms"].append(1e3 * (time.perf_counter() - t_i))
        finished = []
        first = []
        for s in (joined if asy else imported):
            if s.imp.get("emit_y1", True):
                toks, reason = clip(s, [s.imp["y1"]])
            else:  # the router streamed y1 at prefill end
                s.n_out = 1
                toks, reason = [], ("eos" if (not s.ignore_eos and s.imp["y1"] in s.eos) else
                                    ("length" if s.n_out >= s.max_new else None))
            s.out.extend([s.imp["y1"]])
            first.append((s.rid, toks, reason))
            if reason is not None:
                finished.append(s)
        self.counters["first_tokens"] += len(joined if asy else imported)
        if emit is not None:
            t = self.clock()
            if announced:
                emit("announced", announced, t)
            if cancelled:
                emit("cancelled", cancelled, t)
            if imported and not asy:
                emit("imported", [(s.rid, s.chip) for s in imported], t)
                emit("tokens", first, t)
        for s in finished:
            self._finish(s)
        finished = []
        dec = [list(self.running[g]) for g in range(self.G)]
        rnd = self._plan_round() if asy else None
        if not any(dec):
            if asy:
                if fl is not None:
                    fl.stage("import")
                self._issue(rnd)
                self._retire(joined, first, decoded=False)
            if imported or joined:
                self.counters["import_steps"] += 1
            return None
        groups = [[len(d), len(d) * self.L, max((s.req.seq_len for s in d), default=0)] for d in dec]
        if fl is not None:
            fl.stage("decode", "reqs " + ",".join(str(x[0]) for x in groups) + " ctx " +
                     ",".join(str(x[2]) for x in groups))
        self.counters["steps"] += 1
        info = StepInfo()
        info.t_exec = time.perf_counter()
        launches0 = eng.launches if self.trace else 0
        eng.forwards = []
        for g in range(self.G):
            al = eng.alloc(g)
            for s in dec[g]:
                al.assert_writable(s.req, s.req.seq_len, s.req.seq_len + self.span)
        kw = dict(sampling=[[self.sampling_rows(s) for s in d] for d in dec])
        if self.syn is not None:  # a debug "accept": "real" request keeps exact acceptance (None)
            kw["accept"] = [[None if s.real else self.syn.plan() for s in d] for d in dec]
        if asy:  # this step's round launches behind the decode step's regions, while it runs
            kw["between"] = lambda: self._issue(rnd)
        if self.rungs is not None:  # the pool's rung for this step (plan 100)
            kw["B"] = self.rungs.step(max(len(d) for d in dec))
        launches_s = eng.launches
        res = eng.decode_step([[s.req for s in d] for d in dec], **kw)
        self.counters["decode_steps"] += 1
        t_dec = time.perf_counter()
        if asy:  # before this step's tokens: the joined requests' imported acks and first tokens come first
            if fl is not None:
                fl.stage("retire")
            self._retire(joined, first, decoded=True)
        t = self.clock()
        out, committed, committed_syn, emitted = [], [], [], 0
        for g in range(self.G):
            for s, toks in zip(dec[g], res[g]):
                toks, reason = clip(s, toks)
                s.out.extend(toks)
                committed.append(len(toks))
                sg = self.spec_g[g]
                sg["verify_steps"] += 1
                sg["committed_tokens"] += len(toks)
                if not s.real:
                    committed_syn.append(len(toks))
                if s.real or self.syn is None:
                    sg["real_verify_steps"] += 1
                    sg["real_committed_tokens"] += len(toks)
                out.append((s.rid, toks, reason))
                emitted += len(toks)
                if reason is not None:
                    finished.append(s)
        if self.syn is not None:
            self.syn.settle(committed_syn)
        sp = self.spec
        sp["verify_steps"] += len(committed)
        sp["committed_tokens"] += sum(committed)
        sp["drafted_tokens"] += self.k * len(committed)
        if emit is not None:
            emit("tokens", out, t)
        for s in finished:
            self._finish(s)
        info.t_end = time.perf_counter()
        self.samples["decode_step_ms"].append(1e3 * (info.t_end - info.t_exec))
        if asy:
            rd = self._round
            rd["decode_ms"] = round(1e3 * (t_dec - info.t_exec), 3)  # launches + this rank's issue + readback
            self.samples["decode_step_ms_staged" if rd["own_bytes"] else "decode_step_ms_unstaged"].append(
                rd["decode_ms"])
        self._trace_step(groups, eng.forwards, eng.launches - launches_s, len(imported), len(joined), len(finished),
                         t_start, info.t_exec, t_dec, fl)
        self.counters["generation_tokens"] += emitted
        self.wall["decode"] += info.t_end - info.t_exec
        self.wall["sched"] += info.t_exec - t_start
        info.n_dec = [len(d) for d in dec]
        info.n_pre = [0] * self.G
        info.emitted = emitted
        info.admitted = len(imported)
        info.cancelled = len(cancelled)
        info.finished = len(finished)
        if self.trace:
            info.launches = eng.launches - launches0
            info.forwards = eng.forwards
        else:
            info.launches, info.forwards = 0, None
        return info

    def _trace_step(self, groups, fwd, launches, admitted, joined, finished, t_start, t_exec, t_dec, fl) -> None:
        """One step trace row (diagnostics only: no decision reads it)."""
        fwd = fwd or []
        dec = [f for f in fwd if f.get("phase") == "decode"]
        mtp = [f for f in fwd if f.get("phase") == "mtp_decode"]

        def ms(fs, k):
            return round(sum(f.get(k) or 0.0 for f in fs), 3) if fs else None

        B = dec[0].get("B") if dec else (fl.s.B if fl is not None else None)
        C = dec[0].get("C") if dec else (fl.s.C if fl is not None else None)
        rd = self._round if self.stager is not None else None
        self.step_trace.append(dict(
            step=self.step_no, t=round(self.clock(), 3), B=B, C=C, groups=groups, admitted=admitted, joined=joined,
            finished=finished, sched_ms=round(1e3 * (t_exec - t_start), 3), step_ms=round(1e3 * (t_dec - t_exec), 3),
            dec_launch_ms=ms(dec, "launch_ms"), dec_wait_ms=ms(dec, "wait_ms"), mtp_launch_ms=ms(mtp, "launch_ms"),
            mtp_wait_ms=ms(mtp, "wait_ms"), mtp_passes=len(mtp), launches=launches,
            last_region=fl.s.region.decode("ascii", "replace") if fl is not None else None,
            last_wait=fl.s.wait.decode("ascii", "replace") if fl is not None else None,
            issue_ms=rd.get("issue_ms") if rd else None, barrier_ms=rd.get("barrier_ms") if rd else None))

    def _finish(self, s: DSeq) -> None:
        self.running[s.chip].remove(s)
        self._retain_release(s)
        del self.live[s.rid]
        self.counters["finished"] += 1

    # ------------------------------------------------------------------------------------------ diagnostics
    def _kv_composition(self, g: int) -> dict:
        """FLASHNEXT_PD_KV_DIAG: chip g's KV blocks by holder (diagnostic only). trie: retained nodes, of which
        trie_shared are also in a live request's prefix; own: the live (importing / running / cancelled-while-
        importing) requests' blocks past their c_d (allocated at admission); orphan: allocated blocks in neither, i.e.
        prefix blocks a live request still holds after the trie evicted their node; pinned: trie nodes pinned by
        announced requests; free. trie + own + orphan + free = the chip's allocatable blocks. live / live_tokens: the
        live requests and their tokens (seq_len). evicted_shared / evicted_idle: the chip's evictions by victim class
        so far (RetentionTrie.evict). Blocks of BLOCK tokens throughout."""
        al, tr = self.eng.alloc(g), self.tries[g]
        live = list(self.running[g]) + list(self.importing[g]) + [s for s in self.dead if s.chip == g]
        live = [s for s in live if s.req is not None]
        own = sum(max(0, len(s.req.blocks) - s.c_d // BLOCK) for s in live)
        if tr._fast_reclaim:
            shared = tr.n_nodes - sum(al.sole)
        elif self.native:
            shared = sum(al.refcount(b) > 1 for b in tr.node_blocks())
        else:
            stack, shared = list(tr.root.children.values()), 0
            while stack:
                nd = stack.pop()
                stack.extend(nd.children.values())
                shared += al.refcount(nd.block) > 1
        free = sum(al.free_counts())
        cap = al.shards * (self.ecfg.num_blocks - al.first_block)
        return dict(trie=tr.n_nodes, trie_shared=shared, own=own, orphan=cap - free - tr.n_nodes - own,
                    pinned=sum(tr.pinned), free=free, live=len(live), live_tokens=sum(s.req.seq_len for s in live),
                    evicted_shared=tr.counters["evicted_shared"], evicted_idle=tr.counters["evicted_idle"])

    def _native_stats(self) -> dict:
        """FLASHNEXT_NATIVE_TRIE=dec: the backend and the native tries' memory (all chips)."""
        info = [t.native_info() for t in self.tries]
        return dict(backend="native", native_bytes=sum(i["bytes"] for i in info),
                    native_slots=sum(i["slots"] for i in info), native_compactions=sum(i["compactions"] for i in info))

    def stats(self) -> dict:
        eng = self.eng
        groups = []
        for g in range(self.G):
            al = eng.alloc(g)
            groups.append(dict(group=g, running=len(self.running[g]), queued=len(self.queue[g]),
                               importing=len(self.importing[g]),
                               announced=self.announced[g], free_blocks=list(al.free_counts()),
                               free_slots=len(al.free_slots), retained_tokens=self.tries[g].cached_tokens,
                               pinned_blocks=list(self.tries[g].pinned),
                               live_tokens=sum(s.req.seq_len for s in self.running[g]), spec=dict(self.spec_g[g]),
                               **({"kv": self._kv_composition(g)} if self.tries[g].diag else {})))
        c = dict(self.counters)
        extra = {}
        if self.stager is not None:
            st = self.stager
            extra["async_handoff"] = dict(per_step=st.per_step, chunk_bytes=st.chunk_bytes,
                                          final_bytes=st.final_bytes, staging_bytes=st.staging_bytes,
                                          importing=sum(len(x) for x in self.importing),
                                          trace=list(self.async_trace)[-64:])
        if self.rungs is not None:
            extra["decode_rungs"] = self.rungs.stats()
        return extra | dict(step=self.step_no, running=sum(len(r) for r in self.running),
                    waiting=sum(len(q) for q in self.queue), groups=groups,
                    spec=dict(accept_mode=self.accept_mode, draft_tokens=self.k, **self.spec),
                    retention=dict(cached_tokens=sum(t.cached_tokens for t in self.tries), pin_budget=self.pin_budget,
                                   soft_hints=len(self.soft_hints),
                                   **{k: sum(t.counters[k] for t in self.tries) for k in self.tries[0].counters},
                                   **(self._native_stats() if self.native else {})),
                    requests=dict(announced=c["announced"], imported=c["imported"], finished=c["finished"],
                                  cancelled=c["cancelled"]),
                    pd=dict(role="decode", **c), tokens=dict(generation=c["generation_tokens"]),
                    steps=dict(total=c["steps"], decode=c["decode_steps"]), step_wall_s=dict(self.wall),
                    latency_ms={k: _pcts(list(v)) for k, v in self.samples.items()},
                    step_trace=list(self.step_trace)[-DTRACE_STATS:])
