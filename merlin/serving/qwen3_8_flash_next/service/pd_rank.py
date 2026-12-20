"""Inside one rank of a P/D pool (plan 57): the production rank target of AGENTX_PD16 and its serving loop.

Every rank is one process on one logical core constructing exactly one Engine (rank.py's contract) of its pool's
engine profile (RankSpec.profile_obj: PD_PREFILL_4C_MTP or PD_DECODE_8C with the deployment's overrides), in its
pool's own gloo world and NRT collective world (the supervisor's group placement). Then:

- **Warm-up** of the role's shapes only (prefill: the window step (+ the MTP window step) at every context bucket;
  decode: every decode (B, C) with its MTP regions), the slot-reset regions, and (prefill) the snapshot / host-tier
  copy regions; then (decode, opt-in EngineConfig.decode_pool_check) the **whole-pool check**: every block of every QSA
  layer's k / v pools read once by the decode attention kernel against a host reference, the rank refusing to serve
  on any mismatch (FLASHNEXT_PD_POOL_CHECK=0 skips it); then the **hand-off self-test** (safeguard 1, before the
  startup barrier, on by default): the prefill
  exports a request of every DP group through the compiled export regions, packs and unpacks it through the wire
  format and compares the bytes and the pd_record schema; the decode imports a synthetic record of its own geometry
  into every DP group and, where the engine can export, exports it back and compares it bitwise; then (decode, MTP)
  plan 56's `decode_pd.mtp_self_test`: forced acceptance (`decode_step(accept=)`) and the short [y1, d1] first verify
  against exact acceptance on every DP group (its prefill chunk at the smallest context bucket is warmed for it).
  A mismatch raises (the rank exits non-zero; the supervisor fails the service with the phase).
- **Serving**: the leader broadcasts the router's records (`PDRecordExchange`: ops new / cancel / export / import;
  its inbox drain is inbox.LeaderInbox, with FLASHNEXT_INBOX_READER=1 a reader thread (plan 97), counted in stats
  `arena_io.inbox` and in every step-trace row's `inbox_*` fields);
  every rank runs its pool's scheduler (pd_prefill_sched / pd_decode_sched) with the arena adapters below, the
  leader emits the scheduler's events and its statistics every 0.5 s (the router's pool heartbeat). Every rank keeps
  its flight record (flight.py, RankSpec.flight: the engine's region launches and waits, the scheduler's step and
  stage) from warm-up on, for the supervisor's stall dump.
- **Arenas**: rank r maps the arena of its TP rank t = eng.tp_rank (pd_arena.attach; the supervisor's memfd).
  `export_to_arena`: the request's group's cores run Engine.export_request (pd_record of [c0, c1)) and pack it at the
  router's extent. `import_from_arena`: the importing chip's cores unpack their record (zero-copy views of the arena),
  check it against the router's import record, and import it (`engine_import`: plan 48's compiled
  Engine.import_request when the engine has it, else plan 56's eager decode_pd.import_request); the other ranks
  import the meta only (their allocators stay replicated).
"""

from __future__ import annotations

import gc
import json
import os
import time

from . import cpu_diag, flight, host_budget, lifecycle, native_trie, numa_place, prompt_slab, shm_ring
from . import pd_decode_lookahead as PDLA
from .decode_rungs import RUNG_HOLD
from .inbox import TraceTap
from .pd_decode_sched import PDDecodeScheduler, check_accept_hook, mtp_accept_mode, mtp_al
from .pd_prefill_sched import GcMeter, PDPrefillScheduler, run_restore_agree_self_test, run_spill_carry_self_test
from .protocol import stats_period_s
from .rank import prepare_rank_process
from .replica import (STATS_PERIOD_S, RankSpec, RecordExchange, rank_logger, set_phase, spec_profile, warm_rank)

# hint: ANNOUNCE=soft (decode); malloc: plan 164 late, the trim threshold (LateTrim: it never reaches a scheduler)
PD_OPS = ("new", "cancel", "export", "import", "profile", "host_cap", "hint", "malloc")
CHECK_RECORDS = os.environ.get("FLASHNEXT_PD_CHECK_RECORDS", "") == "1"  # pd_record.check on every import
SELFTEST = os.environ.get("FLASHNEXT_PD_SELFTEST", "1") != "0"
# the decode engine's whole-pool check at ready (EngineConfig.decode_pool_check, on in PD_DECODE_8C): "0" skips it
POOL_CHECK = os.environ.get("FLASHNEXT_PD_POOL_CHECK", "1") != "0"
# plan 56's MTP protocol self-test on decode pools (under SELFTEST): "report" (default: a failure is logged with its
# report and recorded in the ready info, start-up continues), "gate" (a failure fails start-up) or "off". Report by
# default since job 217: the self-test's arms and groups differ at positions where one side's margin is up to 5.6
# logits, while the same prefixes in different batch compositions already differ by up to 6.9 logits of margin (p99
# 3.9), and the same service passed the teacher-forced oracle on every decode group (0 strong misses, clear agreement
# 1.0, no difference from the AGENTX_2CHIP control at control margin >= 1); a 1-logit bar cannot gate start-up yet
MTP_SELFTEST_ENV = "FLASHNEXT_PD_MTP_SELFTEST"
ACCEPT_TAG = "PD decode acceptance: "  # one line per decode core at start-up (the job driver checks them all)
MTP_PROBE_ENV = "FLASHNEXT_PD_MTP_PROBE"  # "1": after a reported failure, mtp_margin_probe's traced re-run (job 217)
# the overlapped hand-off (plan 57): "1" imports in rounds inside the decode steps (pd_decode_sched "async import") and
# exports with the gathers' readback inside the next prefill step; default off (the synchronous hand-off)
ASYNC_HANDOFF_ENV = "FLASHNEXT_PD_ASYNC_HANDOFF"
# per chip and decode step: 2 x 64 blocks per core = 8,192 tokens at kv_shards 2 (PDDecodeProfile.import_chunks_per_step
# sets a pool's own)
IMPORT_CHUNKS_PER_STEP = 2
# prefill: the gathers of one step's async export rounds stay on the device until their readback inside the step. At
# most this many units per core per step: a 64-block KV chunk (13 QSA layers x 64 x 34,816 B = 28.97 MB) or a new
# export's state slot (29.60 MB). From j243's device memory (prefill cores, GB = 1e9): ready 17.594; the step's own
# transient +0.368 (the plateau of 60 samples with no export in flight); the two highest samples +0.524 / +0.515 =
# that + ~5 units. 17.594 + 0.368 + 21 x 0.0296 = 18.584 <= 18.6 (22: 18.613). An export larger than what is left of
# a step's units continues in the next steps' rounds (pd_prefill_sched.begin_exports; AsyncExport.spill).
EXPORT_ASYNC_CHUNKS = 21
EXPORT_MAX_CHUNKS_ENV = "FLASHNEXT_PD_EXPORT_MAX_CHUNKS"  # override prefill async export max units/step (default 21)
# export2: an async export's readback in time-boxed pieces between the step's region launches (pd_export.ExportPacker:
# one tensor read ~1 MB / ~0.5 ms, packed straight into the arena extent), at most this long per piece (ms; one item
# past it at most). 0 or FLASHNEXT_PD_EXPORT_PIECE_MS=0: a round's whole readback in one piece (export_request_read /
# export_request_finish + pd_wire.pack, as plan 57's Job D)
EXPORT_PIECE_MS = 4.0
# export2's final form: KV items are read from their device output straight into the arena extent (dst.copy_(t): no
# host intermediate, no fresh mmap of a > 4 MiB temporary under plan 67's malloc policy). j267: 0.18 ms per MiB vs
# 0.23 for .cpu() then a copy (p50), a whole chunk tensor by tensor 7.26 vs 7.59 ms. "0": .cpu() then a copy (A/B)
EXPORT_COPY_INTO_ENV = "FLASHNEXT_PD_EXPORT_COPY_INTO"


# the prefill pools' one-shot profile (record op "profile"): "nrt" (default: NrtProfiler) or "dry" (CPU tests: no
# profiler calls, the rank's launch record and step marks are still written)
PROFILER_ENV = "FLASHNEXT_PD_PROFILER"


class NrtProfiler:
    """The prefill pool's one-shot NRT system profile, bench_pd_prefill's capture (j213's analyze_rank input):
    `system_profile` only on the rank's core, never DGE notifications (they leak device memory)."""

    MODES = ("system_profile",)

    def __init__(self):
        self.rt = None

    def start(self, root: str) -> None:
        import torch

        rt = torch.classes.neuron.Runtime()
        rt.start_profiling(root, list(self.MODES), [0], None, None)
        self.rt = rt

    def stop(self) -> None:
        rt, self.rt = self.rt, None
        if rt is not None:
            rt.stop_profiling()


class DryProfiler:
    def start(self, root: str) -> None:
        pass

    def stop(self) -> None:
        pass


def make_profiler(env=None):
    mode = (os.environ if env is None else env).get(PROFILER_ENV, "nrt")
    return DryProfiler() if mode == "dry" else NrtProfiler()


def gather_rows(rows: list) -> list:
    """Every rank's rows (the same count and width on every rank) over the pool's gloo world: one all_gather."""
    import torch
    import torch.distributed as dist

    t = torch.tensor(rows, dtype=torch.float64)
    parts = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, t)
    return [p.tolist() for p in parts]


def agree_flags(flags: list) -> list:
    """Every rank's 0/1 flags AND-ed over the pool's gloo world (one all_reduce MIN; also the barrier the export
    release needs): the prefill scheduler's `agree` (export2's final form). FLASHNEXT_CPU_DIAG (plan 121 step 0b):
    the call's time.monotonic() stamps (cpu_diag.Diag.sync "a": entry, the all_reduce's start and end, exit; the
    flag count) for cpu_diag.sync_summary's split of its wait into arrival skew and the rest."""
    import torch
    import torch.distributed as dist

    D = cpu_diag.get()
    if D is None:
        t = torch.tensor([int(f) for f in flags], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return [int(x) for x in t.tolist()]
    mono = time.monotonic
    m_in = mono()
    t = torch.tensor([int(f) for f in flags], dtype=torch.int64)
    m_c0 = mono()
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    m_c1 = mono()
    out = [int(x) for x in t.tolist()]
    D.sync("a", m_in, m_c0, m_c1, mono(), len(flags))
    return out


def ring_agree(ring):
    """agree_flags through the pool's shared-memory ring (plan 121 step 1, FLASHNEXT_SHM_RING=agree; shm_ring.py):
    the same MIN, the same barrier. A call with more than ring.kmax flags goes through Gloo (agree_flags): every rank
    has the same count. FLASHNEXT_CPU_DIAG: agree_flags' sync stamps (c0 / c1: the ring's arrival and result)."""

    def agree(flags: list) -> list:
        if len(flags) > ring.kmax:
            return agree_flags(flags)
        D = cpu_diag.get()
        if D is None:
            return ring.agree([int(f) for f in flags])
        mono = time.monotonic
        m_in = mono()
        vals = [int(f) for f in flags]
        m_c0 = mono()
        out = ring.agree(vals)
        m_c1 = mono()
        D.sync("a", m_in, m_c0, m_c1, mono(), len(flags))
        return out

    return agree


def async_handoff(env=None) -> bool:
    v = (os.environ if env is None else env).get(ASYNC_HANDOFF_ENV, "") or "0"
    if v not in ("0", "1"):
        raise ValueError(f"{ASYNC_HANDOFF_ENV} must be 0 or 1, got {v!r}")
    return v == "1"


def export_max_chunks(env=None) -> int:
    """Prefill async export max units per chip per step: FLASHNEXT_PD_EXPORT_MAX_CHUNKS when set, else EXPORT_ASYNC_CHUNKS."""
    v = (os.environ if env is None else env).get(EXPORT_MAX_CHUNKS_ENV, "").strip()
    n = int(v) if v else EXPORT_ASYNC_CHUNKS
    if n < 1:
        raise ValueError(f"{EXPORT_MAX_CHUNKS_ENV}={v!r}: max chunks must be >= 1")
    return n


def mtp_selftest_mode(env=None) -> str:
    v = (os.environ if env is None else env).get(MTP_SELFTEST_ENV, "report")
    if v not in ("gate", "report", "off"):
        raise ValueError(f"{MTP_SELFTEST_ENV}={v!r}: must be gate, report or off")
    return v


def check_pd_records(records) -> list:
    if type(records) is not list:
        raise ValueError("record payload must be a JSON list")
    for r in records:
        if type(r) is not dict or r.get("op") not in PD_OPS or type(r.get("rid")) is not int:
            raise ValueError(f"malformed P/D record {r!r}")
    return records


def parse_pd_records(payload: bytes) -> list:
    return check_pd_records(json.loads(payload.decode("utf-8")))


def msgspec_pd_parser():
    """parse_pd_records over msgspec.json (no UTF-8 decode copy), then the same checks. msgspec builds the same
    values and types as json.loads (dicts in key order, ints of any size, the same floats); a payload it refuses
    goes to parse_pd_records, so what json accepts (a lone surrogate escape, NaN) parses exactly as before, and what
    neither accepts raises parse_pd_records' ValueError. ImportError when msgspec is missing."""
    import msgspec

    decode, refused = msgspec.json.Decoder().decode, msgspec.DecodeError

    def parse(payload: bytes) -> list:
        try:
            records = decode(payload)
        except refused:
            return parse_pd_records(payload)
        return check_pd_records(records)

    return parse


def pd_record_parser(role: str, msgspec: bool = False):
    """The record parse of a P/D rank: msgspec_pd_parser() (msgspec's JSON decoder: the same objects, about twice as
    fast on long prompts) when its pool's profile sets record_msgspec (the 200M pools': plan 105 on the prefill ranks,
    plan 118 on the decode ranks; built at start-up, so a missing msgspec stops the rank there), else
    parse_pd_records."""
    assert role in ("prefill", "decode"), role
    return msgspec_pd_parser() if msgspec else parse_pd_records


def timed_parse(parse, sched):
    """`parse`, adding its host seconds to sched.boundary["parse_s"] (the prefill step trace's parse_ms, plan 105)
    when the scheduler keeps them; `parse` itself otherwise."""
    b = getattr(sched, "boundary", None)
    if b is None:
        return parse

    def run(payload: bytes) -> list:
        t0 = time.perf_counter()
        try:
            return parse(payload)
        finally:
            b["parse_s"] += time.perf_counter() - t0

    return run


class LateTrim:
    """Plan 164 late (FLASHNEXT_MALLOC_TRIM_THRESHOLD=late:B; host_budget.LATE_PREFIX): this rank's glibc trim
    threshold, set at the record op "malloc" that the supervisor sends every pool once the host tier guard has sized
    the tiers, ahead of any request record. Every rank parses every payload, so every rank of the pool calls mallopt
    at the same exchange; the op never reaches the scheduler. What mallopt took goes to the rank's log and to its slot
    of spec.malloc_late (B, else host_budget.LATE_*), which the supervisor checks for every rank before it serves.
    Then the exchange parses as before: exch.parse is the scheduler's parse again."""

    def __init__(self, exch, spec, log=print):
        self.exch, self.spec, self.log = exch, spec, log
        self.inner = exch.parse
        self.want = host_budget.late_trim_threshold()  # this rank's late:B (0: its environment has no late mode)
        self.result: dict | None = None
        exch.parse = self.parse

    def parse(self, payload: bytes) -> list:
        records = self.inner(payload)
        if not any(r["op"] == "malloc" for r in records):
            return records
        for r in records:
            if r["op"] == "malloc":
                self.apply(int(r["trim_threshold"]))
        self.exch.parse = self.inner
        return [r for r in records if r["op"] != "malloc"]

    def apply(self, nbytes: int) -> int:
        if nbytes == self.want:
            res = host_budget.set_trim_threshold(nbytes)
            code = host_budget.late_slot_code(res)
        else:  # the record and this rank's environment disagree: nothing set, the supervisor fails the service
            res = dict(pid=os.getpid(), trim_threshold=nbytes, error=f"this rank's late threshold is {self.want}")
            code = host_budget.LATE_MISMATCH
        self.result = dict(res, slot=code)
        self.spec.malloc_late[self.spec.index] = code
        took = res["mallopt"] if "mallopt" in res else res["error"]
        self.log(f"late malloc: mallopt(M_TRIM_THRESHOLD, {nbytes}) = {took} (pid {res['pid']}, after the host tier "
                 f"guard): {'in force' if code == nbytes else 'NOT in force (' + host_budget.LATE_CODES[code] + ')'}")
        return code


# ---------------------------------------------------------------------------------------------- engine adapters
def engine_import(eng, meta: dict, arrays, group: int, rid: int, prefix):
    """Import one pd_record into DP group `group` (every rank calls it; arrays only on the group's cores)."""
    if hasattr(eng, "import_request"):  # plan 48's compiled fixed-shape regions (pd_export.import_record)
        return eng.import_request(meta, arrays, group, r=None, rid=rid, prefix=prefix)
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd  # plan 56's eager path

    own = group == eng.own
    return decode_pd.import_request(eng.state.pools if own else None, eng.alloc(group), meta,
                                    arrays if own else None, eng.kv_shard, prefix)


def import_meta(rec: dict, tp: int, kv_shards: int) -> dict:
    """The meta every rank of the importing pool passes (the router's import record; tp_rank None off-group)."""
    return dict(version=1, rid=rec["rid"], session=None, c0=rec["c0"], c1=rec["c1"], y1=rec["y1"],
                drafts=list(rec["drafts"]), ngram_ctx=list(rec["ngram_ctx"]), temperature=rec.get("temperature", 0.0),
                top_k=rec.get("top_k", 0), top_p=rec.get("top_p", 1.0), seed=rec.get("seed") or 0, tp=tp,
                kv_shards=kv_shards, tp_rank=None)


class ArenaIO:
    """The rank's side of the hand-off: its arena and the engine's record geometry."""

    def __init__(self, eng, spec: RankSpec, log=print):
        from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

        from . import pd_arena

        self.eng, self.wire, self.log = eng, pd_wire, log
        self.arena = pd_arena.attach(spec.arenas[eng.tp_rank]) if spec.arenas else None
        self.geom = pd_wire.geometry(eng)
        self.tp, self.S = eng.ecfg.tp, eng.kv_shards
        self.counters = dict(exports=0, export_bytes=0, export_s=0.0, imports=0, import_s=0.0, checked=0)

    @staticmethod
    def export_meta(s) -> dict:
        return dict(session=None, temperature=s.temperature, top_k=s.top_k, top_p=s.top_p,
                    seed=s.seed if s.seed is not None else 0)

    def export_to_arena(self, s, rec) -> int | None:
        eng = self.eng
        if s.req.group != eng.own:
            return None
        t0 = time.perf_counter()
        m, arrays = eng.export_request(s.req, rec["c0"], self.export_meta(s))
        n = self.wire.pack(self.arena.view, rec["offset"], rec["nbytes"], m, arrays, self.geom)
        self.counters["exports"] += 1
        self.counters["export_bytes"] += n
        self.counters["export_s"] += time.perf_counter() - t0
        return n

    def import_from_arena(self, s, rec, group: int, prefix):
        eng = self.eng
        t0 = time.perf_counter()
        meta, arrays = self.arena_record(s, rec, group)
        r = engine_import(eng, meta, arrays, group, s.rid, prefix)
        self.counters["imports"] += 1
        self.counters["import_s"] += time.perf_counter() - t0
        return r

    def arena_record(self, s, rec, group: int):
        """The import's (meta, arrays): the router's meta, and on the importing chip's cores their arena record (zero-copy
        views), checked against it."""
        eng = self.eng
        meta, arrays = import_meta(rec, self.tp, self.S), None
        if group == eng.own:
            m, arrays = self.wire.unpack(self.arena.view, rec["offset"])
            for key in ("rid", "c0", "c1", "y1", "drafts"):
                if m[key] != meta[key]:
                    raise ValueError(f"arena record of request {rec['rid']} at {rec['offset']}: {key} {m[key]!r}, "
                                     f"router {meta[key]!r}")
            if list(m["ngram_ctx"]) != meta["ngram_ctx"]:
                raise ValueError(f"arena record of request {rec['rid']}: ngram_ctx {m['ngram_ctx']} != "
                                 f"{meta['ngram_ctx']}")
            if CHECK_RECORDS or getattr(s, "pd", None):  # every record, or a debug-knob (smoke) request's
                errs = self.wire.check(m, arrays)
                if errs:
                    raise ValueError(f"arena record of request {rec['rid']} fails pd_record.check: {errs[:4]}")
                self.counters["checked"] += 1
            meta = m
        return meta, arrays


class AsyncExport:
    """The prefill scheduler's `exporter_async` (FLASHNEXT_PD_ASYNC_HANDOFF): `begin` launches the export's gathers at
    the step boundary (Engine.export_request_begin), `finish` reads them back and packs the record into the arena
    inside the next prefill step (Engine.prefill_windows between=). spill (the default): an export of more chunks than
    a step's max_chunks units launches in rounds (`begin` with its first round's chunks, `more` at each later step's
    boundary, `read` back inside that step; `finish` after its final round); False: such orders export synchronously
    at the boundary (pd_prefill_sched.run_exports). Other groups' ranks: no-ops. export2 (piece_s > 0, the default:
    EXPORT_PIECE_MS): `begin` also starts the record's ExportPacker on its arena extent; `piece` reads a round's
    launched tensors back for up to a budget (the scheduler's time-boxed pieces between the step's region launches),
    `read` drains a round, `finish` reads what is left and writes the header (no record dict, no pd_wire.pack).

    export2's final form (piece_s > 0; plan 57 Job E): the scheduler calls `begin(s, rec, 0, tick)` and `launch(b,
    1, tick)` inside its pieces too (no export launch at the step boundary), and `piece(b, budget, upto)` reads only
    what was launched at a tick <= upto (behind a waited region). Counters: launches, launch time, the longest launch
    and piece."""

    def __init__(self, io: ArenaIO, max_chunks: int | None = None, spill: bool = True,
                 piece_ms: float | None = None):
        from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_export

        if max_chunks is None:
            max_chunks = export_max_chunks()
        self.io, self.eng, self.max_chunks, self.spill = io, io.eng, max_chunks, spill
        self.chunk = pd_export.CHUNK  # blocks per gather (the engine's export_begin chunk)
        self.chunks = lambda c0, c1: pd_export.import_chunks(c0, c1, io.S, self.chunk)  # per core: the busiest shard's
        if piece_ms is None:
            env = os.environ.get("FLASHNEXT_PD_EXPORT_PIECE_MS")
            piece_ms = EXPORT_PIECE_MS if env in (None, "") else float(env)
        self.piece_s = piece_ms / 1e3 if piece_ms > 0 and hasattr(io.eng, "export_request_packer") else 0.0
        self.copy_into = os.environ.get(EXPORT_COPY_INTO_ENV, "1") != "0"
        io.counters.update(export_launch_s=0.0, export_read_s=0.0, export_pieces=0, export_max_piece_s=0.0,
                           export_launches=0, export_max_launch_s=0.0)
        # plan 96 (the pool profile's host_export): host-sourced exports' host rows run on a HostPlane of their own
        # (created at the first one; never the restore stager's worker) through one reused staging buffer
        self.hplane = None
        self.hstage: list = [None]
        self.last = None  # the last finished export's packer stats (dev_bytes, host_bytes, host_rows, host_wait_s)
        io.counters.update(export_host=0, export_host_rows=0, export_host_bytes=0, export_dev_bytes=0,
                           export_host_busy_s=0.0, export_host_wait_s=0.0, export_host_waits=0,
                           export_host_cancels=0)

    def _launched(self, t0: float, n: int) -> None:
        d = time.perf_counter() - t0
        c = self.io.counters
        c["export_launch_s"] += d
        c["export_launches"] += n
        c["export_max_launch_s"] = max(c["export_max_launch_s"], d)

    def host_plane(self):
        """Plan 96: the host-sourced exports' worker (created on first use)."""
        if self.hplane is None:
            from merlin.serving.qwen3_8_flash_next.neuron.engine.host_plane import HostPlane

            self.hplane = HostPlane(f"export-host-r{self.eng.rank}")
        return self.hplane

    def begin(self, s, rec, chunks: int | None = None, tick: int = 0, host: dict | None = None):
        """host: plan 96's host-sourced span {"c_h", "hbs"} (export2 only): the own blocks below c_h are copied from
        this rank's host tier on the export host plane; the gathers cover the rest."""
        if s.req.group != self.eng.own:
            return None
        t0 = time.perf_counter()
        io = self.io
        if host is not None and not self.piece_s:
            raise ValueError("a host-sourced export (plan 96) needs export2's packer (FLASHNEXT_PD_EXPORT_PIECE_MS > 0)")
        if host is None:  # the same call as before plan 96
            b = self.eng.export_request_begin(s.req, rec["c0"], io.export_meta(s), chunks=chunks)
        else:
            b = self.eng.export_request_begin(s.req, rec["c0"], io.export_meta(s), chunks=chunks, host=host)
        if self.piece_s:  # export2: read back in pieces straight into the record's extent
            kw = dict(tick=tick, copy_into=True) if self.copy_into else dict(tick=tick)
            if host is not None:
                kw.update(host_plane=self.host_plane(), host_stage=self.hstage)
            b["packer"] = self.eng.export_request_packer(b, io.arena.view, rec["offset"], rec["nbytes"], io.geom,
                                                         **kw)
        self._launched(t0, 1 + (chunks or 0))
        return b

    def host_busy(self, b) -> bool:
        """Plan 96: b's host rows are still being copied (on the export host plane)."""
        p = None if b is None else b.get("packer")
        return p is not None and p.host_busy()

    def host_join(self, b) -> float:
        """Plan 96: wait for b's host rows; the seconds waited (0 when they were done)."""
        p = None if b is None else b.get("packer")
        if p is None:
            return 0.0
        d = p.host_join()
        self.io.counters["export_read_s"] += d  # the launch thread's export time (its host-wait share in hstats)
        return d

    def cancel(self, b) -> None:
        """An export dropped before its finish (its request cancelled): stop and wait for its host rows (plan 96), so
        nothing writes its extent or reads its host units afterwards."""
        p = None if b is None else b.get("packer")
        if p is not None and getattr(p, "hjob", None) is not None:
            p.host_cancel()
            self.io.counters["export_host_cancels"] += 1

    def launch(self, b, k: int, tick: int) -> None:
        """export2's final form: launch b's next k KV chunks (one piece) and queue them at `tick`."""
        if b is not None:
            t0 = time.perf_counter()
            self.eng.export_request_more(b, k)
            if "packer" in b:
                b["packer"].queue(tick)
            self._launched(t0, k)

    def ready(self, b, upto: float) -> bool:
        return b is not None and "packer" in b and b["packer"].ready(upto)

    def piece(self, b, budget_s: float, upto: float = float("inf")) -> bool:
        """export2: one time-boxed piece of b's launched readback (items launched at a tick <= upto); True while
        launched items remain."""
        if b is None or "packer" not in b:
            return False
        t0 = time.perf_counter()
        more = b["packer"].piece(budget_s, upto)
        d = time.perf_counter() - t0
        c = self.io.counters
        c["export_read_s"] += d
        c["export_pieces"] += 1
        c["export_max_piece_s"] = max(c["export_max_piece_s"], d)
        return more

    def more(self, b, k: int) -> None:
        if b is not None:
            t0 = time.perf_counter()
            self.eng.export_request_more(b, k)
            self._launched(t0, k)

    def read(self, b) -> None:
        if b is not None:
            t0 = time.perf_counter()
            if "packer" in b:
                while b["packer"].piece(float("inf")):
                    pass
            else:
                self.eng.export_request_read(b)
            self.io.counters["export_read_s"] += time.perf_counter() - t0

    def finish(self, s, rec, b) -> int | None:
        if b is None:
            return None
        io = self.io
        t0 = time.perf_counter()
        if "packer" in b:
            p = b.pop("packer")
            n = p.finish()
            t1 = time.perf_counter()
            hs, st = getattr(p, "hstats", None), getattr(p, "stats", None)
            if n is not None and hs is not None and st is not None:  # plan 96's split: device-read bytes vs
                c = io.counters  # host-sourced bytes, the host job's time
                c["export_dev_bytes"] += st.get("bytes", 0)
                if p.n_host:
                    c["export_host"] += 1
                    c["export_host_rows"] += hs["rows"]
                    c["export_host_bytes"] += hs["bytes"]
                    c["export_host_busy_s"] += hs["busy_s"]
                    c["export_host_wait_s"] += hs["wait_s"]
                    c["export_host_waits"] += hs["waits"]
                self.last = dict(dev_bytes=st.get("bytes", 0), host_bytes=hs["bytes"], host_rows=hs["rows"],
                                 host_wait_s=hs["wait_s"], host_busy_s=hs["busy_s"])
        else:
            m, arrays = self.eng.export_request_finish(b)
            t1 = time.perf_counter()
            n = io.wire.pack(io.arena.view, rec["offset"], rec["nbytes"], m, arrays, io.geom)
        c = io.counters
        c["exports"] += 1
        c["export_bytes"] += n
        c["export_read_s"] += t1 - t0
        c["export_s"] += time.perf_counter() - t0
        return n


class AsyncImport:
    """The decode scheduler's `stager` (FLASHNEXT_PD_ASYNC_HANDOFF): the engine's ImportStager (staging buffers
    allocated once, here) over the rank's arena."""

    def __init__(self, io: ArenaIO, per_step: int = IMPORT_CHUNKS_PER_STEP):
        self.io, self.eng = io, io.eng
        self.st = io.eng.import_stager(per_step)
        self.per_step, self.chunk_bytes, self.final_bytes = per_step, self.st.chunk_bytes, self.st.final_bytes
        self.staging_bytes = self.st.staging_bytes
        io.counters.update(staged_bytes=0, issue_s=0.0, rounds=0)

    def begin(self, s, rec, group: int, prefix):
        t0 = time.perf_counter()
        meta, arrays = self.io.arena_record(s, rec, group)
        job = self.st.begin(meta, arrays, group, rid=s.rid, prefix=prefix)
        c = self.io.counters
        c["imports"] += 1
        c["import_s"] += time.perf_counter() - t0
        return job.r, job

    def prefetch(self, group: int, work, finals, hslot: int) -> None:
        if group != self.eng.own:
            return
        if hasattr(self.st, "prefetch"):
            self.st.prefetch(work, finals, hslot)

    def flush_prefetch(self) -> None:
        if hasattr(self.st, "flush_prefetch"):
            self.st.flush_prefetch()

    def issue(self, group: int, work, finals, parity: int, hslot: int | None = None):
        if group != self.eng.own:
            return None, 0
        t0 = time.perf_counter()
        out, n = (self.st.issue(work, finals, parity, hslot=hslot)
                  if (hslot is not None and hasattr(self.st, "prefetch"))
                  else self.st.issue(work, finals, parity))
        c = self.io.counters
        c["staged_bytes"] += n
        c["issue_s"] += time.perf_counter() - t0
        c["rounds"] += 1
        return out, n

    def drain(self) -> None:
        self.st.drain()

    def close(self) -> None:
        if hasattr(self.st, "close"):
            self.st.close()


# ---------------------------------------------------------------------------------------------- self-tests
def _bitwise_equal(a, b) -> bool:
    import torch

    a, b = a.detach().cpu(), b.detach().cpu()
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.view(torch.uint8) if a.numel() else a,
                                                                          b.view(torch.uint8) if b.numel() else b))


def _selftest_equal(eng, k: str, a, b) -> bool:
    """Bitwise equality for selftest_import / selftest_export_rounds round-trip checks; for a TP-stream-sharded PLE
    conv pool, compares this rank's owned stream slice (the pool stores only this rank's slice of the full wire tensor)."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_wire

    f = pd_wire.ple_shard_factor(eng.ecfg, getattr(getattr(eng, "cfg", None), "hc_count", 4))
    if f > 1 and k.startswith("ple.") and k.endswith(".conv"):
        c = a.shape[-1] // f
        s = slice(eng.tp_rank * c, (eng.tp_rank + 1) * c)
        return a.shape == b.shape and a.dtype == b.dtype and _bitwise_equal(a[..., s], b[..., s])
    return _bitwise_equal(a, b)


def selftest_export(eng, io: ArenaIO, log, aexp: AsyncExport | None = None, host_export: bool = False) -> dict:
    """Prefill: export a 3-block request of every DP group through the compiled regions, wire round trip, schema.
    With the async hand-off (aexp): the export's two halves (gathers launched, then read back) give the same record
    bit for bit, and `selftest_export_rounds` (an export in rounds at the served cap). host_export: the pool
    profile's (plan 96), with export2 and a host tier: `selftest_host_export` too."""
    c0, c1 = 32, 98  # a fresh partial-group tail: the open raw keys are exported too
    t0 = time.perf_counter()
    reqs = []
    for g in range(eng.n_groups):  # every rank allocates in every group: the allocators stay replicated
        r = eng.new_request(group=g, rid=-1000 - g)
        eng.alloc(g).ensure_blocks(r, c1)
        r.seq_len, r.next_tok, r.drafts = c1, 0, [0] if getattr(eng.ecfg, "pd_mtp", False) else []
        reqs.append(r)
    try:
        r = reqs[eng.own]
        m, arrays = eng.export_request(r, c0, dict(session=None))
        errs = io.wire.check(m, arrays, io.geom)
        if errs:
            raise RuntimeError(f"hand-off self-test: the exported record fails pd_record.check: {errs[:4]}")
        n = io.wire.record_nbytes(io.geom, c0, c1, eng.tp_rank)
        buf = bytearray(n)
        io.wire.pack(buf, 0, n, m, arrays, io.geom)
        m2, a2 = io.wire.unpack(buf, 0)
        bad = [k for k in arrays if not _bitwise_equal(arrays[k], a2[k])]
        if bad or m2 != json.loads(json.dumps(m)):
            raise RuntimeError(f"hand-off self-test: wire round trip differs in {bad[:4]}")
        del a2
        if aexp is not None:
            m3, a3 = eng.export_request_finish(eng.export_request_begin(r, c0, dict(session=None)))
            bad = [k for k in arrays if not _bitwise_equal(arrays[k], a3[k])]
            if bad or m3 != m:
                raise RuntimeError(f"hand-off self-test: the async export's halves differ in {bad[:4]}")
    finally:
        for r in reqs:
            eng.release(r)
    if aexp is not None:  # the engine's import writes the record (the CPU stand-in engines have none)
        rounds = selftest_export_rounds(eng, io, aexp) if hasattr(eng, "import_request") else dict(rounds_test=None)
    out = dict(selftest="export", ok=True, bytes=n, ms=round(1e3 * (time.perf_counter() - t0), 1))
    if aexp is not None:
        out["async"] = dict(max_chunks=aexp.max_chunks, spill=aexp.spill, **rounds)
        if host_export and aexp.piece_s and getattr(eng, "host", None) is not None \
                and hasattr(eng, "import_request"):  # plan 96: wherever the pool's exports read the host tier
            out["host_export"] = selftest_host_export(eng, io, aexp, log)
    log(f"hand-off self-test passed: {out}")
    return out


def selftest_export_rounds(eng, io: ArenaIO, aexp: AsyncExport) -> dict:
    """Prefill, async hand-off: a synthetic record of max_chunks chunks per core (seeded rows, the open group's raw
    keys, the state) imported into every DP group, then exported as pd_prefill_sched.begin_exports spills it over two
    steps: the step's full units (max_chunks - 1 chunks + the state slot) launched and read back, then the last chunk
    (launched after the readback, as at the next step's boundary) and export_request_finish; the record bitwise the
    imported one. export2 (aexp.piece_s): the same rounds again through the piecewise packer (engine
    export_request_packer: each round read back in pieces of piece_s at most, straight into a scratch extent; the
    header last) and the unpacked record bitwise the imported one, its meta export_request_finish's; then export2's
    final form (a chunk launched per piece, reads only behind earlier launches, carried across a step; copy_into
    when AsyncExport has it), bitwise too."""
    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import BLOCK

    k = aexp.max_chunks
    c0, c1 = 0, k * aexp.chunk * io.S * BLOCK - 30  # k chunks per core; the open group's 2 raw keys
    t0 = time.perf_counter()
    meta, arrays = synthetic_record(io, eng.tp_rank, c0, c1, 4321 + eng.tp_rank, -4000)
    reqs = [engine_import(eng, meta if g == eng.own else dict(meta, tp_rank=None), arrays if g == eng.own else None,
                          g, -4000 - g, None) for g in range(eng.n_groups)]
    piece_s = getattr(aexp, "piece_s", 0.0) if hasattr(eng, "export_request_packer") else 0.0
    out = {}
    try:
        n = aexp.chunks(c0, c1)

        def in_rounds(packer=None):
            rounds = [k - 1]
            b = eng.export_request_begin(reqs[eng.own], c0, dict(session=None), chunks=k - 1)
            pk = None if packer is None else packer(b)
            while sum(rounds) < n:
                if pk is None:
                    eng.export_request_read(b)
                else:
                    while pk.piece(piece_s):
                        pass
                rounds.append(min(k, n - sum(rounds)))
                eng.export_request_more(b, rounds[-1])
            return rounds, b, pk

        rounds, b, _ = in_rounds()
        m_back, back = eng.export_request_finish(b)
        bad = [key for key in arrays if not _selftest_equal(eng, key, arrays[key], back[key])]
        if bad:
            raise RuntimeError(f"hand-off self-test: import -> export in rounds {rounds} differs in {bad[:4]}")
        del back
        if piece_s:
            t1 = time.perf_counter()
            nb = io.wire.record_nbytes(io.geom, c0, c1, eng.tp_rank)
            buf = bytearray(nb)
            pieces, b, pk = in_rounds(lambda b: eng.export_request_packer(b, buf, 0, nb, io.geom))
            got = pk.finish()
            m2, a2 = io.wire.unpack(buf, 0)
            bad = [key for key in arrays if not _selftest_equal(eng, key, arrays[key], a2[key])]
            if got != nb or bad or m2 != json.loads(json.dumps(m_back)):
                raise RuntimeError(f"hand-off self-test: the piecewise export in rounds {pieces} differs in "
                                   f"{bad[:4] or ['meta' if got == nb else f'bytes {got} != {nb}']}")
            del a2
            st = pk.stats
            out = dict(pieces_test=st["pieces"], pieces_items=st["items"],
                       pieces_max_ms=round(1e3 * st["max_piece_s"], 3),
                       pieces_ms=round(1e3 * (time.perf_counter() - t1), 1))
            # export2's final form, as pd_prefill_sched's pieces run it: the begin launches no chunk, then one chunk
            # per piece, each piece reading only what earlier pieces launched (ticks), over two steps' rounds (the
            # first step's unread items carried into the second's); AsyncExport's copy mode (copy_into: device ->
            # extent). The unpacked record bitwise the imported one, its meta export_request_finish's.
            t2 = time.perf_counter()
            buf2 = bytearray(nb)
            b = eng.export_request_begin(reqs[eng.own], c0, dict(session=None), chunks=0)
            kw = dict(copy_into=True) if getattr(aexp, "copy_into", False) else {}
            pk = eng.export_request_packer(b, buf2, 0, nb, io.geom, tick=0, **kw)
            for tick in range(1, n + 1):
                eng.export_request_more(b, 1)
                pk.queue(tick)
                if tick != k - 1:  # the first round's last piece reads nothing: its items carry
                    pk.piece(piece_s, tick - 1)
            while pk.piece(piece_s):
                pass
            got = pk.finish()
            m3, a3 = io.wire.unpack(buf2, 0)
            bad = [key for key in arrays if not _selftest_equal(eng, key, arrays[key], a3[key])]
            if got != nb or bad or m3 != json.loads(json.dumps(m_back)):
                raise RuntimeError(f"hand-off self-test: export2's final form (a chunk per piece, reads behind "
                                   f"launches, copy_into {bool(kw)}) differs in "
                                   f"{bad[:4] or ['meta' if got == nb else f'bytes {got} != {nb}']}")
            del a3
            st = pk.stats
            out.update(final_form_pieces=st["pieces"], final_form_items=st["items"], final_form_copy_into=bool(kw),
                       final_form_max_ms=round(1e3 * st["max_piece_s"], 3),
                       final_form_ms=round(1e3 * (time.perf_counter() - t2), 1))
    finally:
        for r in reqs:
            eng.release(r)
    return dict(rounds_test=rounds, rounds_chunks=n, rounds_tokens=c1 - c0,
                rounds_ms=round(1e3 * (time.perf_counter() - t0), 1), **out)


def selftest_host_export(eng, io: ArenaIO, aexp: AsyncExport, log=print) -> dict:
    """Plan 96 (the pool profile's host_export), on this rank's real host tier and export host plane: a synthetic
    record (selftest_export_rounds') imported into every DP group, its first blocks spilled to the host tier as a
    restore leaves them (the tier's units: the raw arena or the KV codec's records, coded first), then exported as
    export2's final form runs it (begin, a chunk per piece, the header last) twice per span: from the device alone,
    and with [c0, c_h) packed from the host units on the export host plane (the device chunks of [c_h, c1) only). The
    two records must be identical byte for byte; a difference raises (naming the arrays and both digests) and stops
    the rank before it serves. Spans: c0 0 and c0 inside the host span (2 slices and a part of one per shard: the
    host job's slices, the partial last one, the record's row offsets). The spill and the free run for every DP group
    in order, with each group's own host ids, as the replicated scheduler's do (only the own group's ranks copy)."""
    import hashlib

    from merlin.serving.qwen3_8_flash_next.neuron.engine.pd_export import BLOCK

    h = eng.host
    S, C = io.S, h.chunk
    kb = (2 * C + 3) * S  # host blocks (global)
    c_h = kb * BLOCK
    c1 = c_h + 3 * S * BLOCK - 30  # a device tail past c_h; the open group's raw keys
    t0 = time.perf_counter()
    meta, arrays = synthetic_record(io, eng.tp_rank, 0, c1, 9601 + eng.tp_rank, -4100)
    reqs = [engine_import(eng, meta if g == eng.own else dict(meta, tp_rank=None), arrays if g == eng.own else None,
                          g, -4100 - g, None) for g in range(eng.n_groups)]
    r = reqs[eng.own]
    ids = [[(1 << 40) + g * kb + j for j in range(kb)] for g in range(eng.n_groups)]  # far from the scheduler's ids
    hbs = ids[eng.own]
    spilled = []
    out = dict(selftest="host_export", ok=True, host_blocks=kb, c1=c1, spans=[])
    kw = dict(copy_into=True) if getattr(aexp, "copy_into", False) else {}
    try:
        for g, rq in enumerate(reqs):
            eng.host_spill(g, list(zip(rq.blocks[:kb], ids[g])))
            spilled.append(g)
        if hasattr(h, "flush_spills"):
            h.flush_spills()
        codec = getattr(h, "codec", None)
        if codec is not None and getattr(codec, "code_kv", False):
            if not codec.drain(120):  # the host export decodes coded KV records
                raise RuntimeError("host export self-test: the KV codec did not code the spilled blocks in 120 s")
        for c0 in (0, 2 * S * BLOCK + S * BLOCK):
            nb = io.wire.record_nbytes(io.geom, c0, c1, eng.tp_rank)
            bufs, stats = [], {}
            for host in (None, dict(c_h=c_h, hbs=hbs[c0 // BLOCK:kb])):
                buf = bytearray(nb)
                b = eng.export_request_begin(r, c0, dict(session=None), chunks=0, host=host)
                pkw = kw if host is None else dict(kw, host_plane=aexp.host_plane(), host_stage=aexp.hstage)
                pk = eng.export_request_packer(b, buf, 0, nb, io.geom, tick=0, **pkw)
                n = aexp.chunks(c0 if host is None else c_h, c1)
                for tick in range(1, n + 1):
                    eng.export_request_more(b, 1)
                    pk.queue(tick)
                    pk.piece(aexp.piece_s, tick - 1)
                while pk.piece(aexp.piece_s):
                    pass
                got = pk.finish()
                if got != nb:
                    raise RuntimeError(f"host export self-test: c0 {c0}, host {host is not None}: {got} B, not {nb}")
                bufs.append(buf)
                stats["host" if host is not None else "device"] = dict(dev_bytes=pk.stats["bytes"], chunks=n,
                                                                        host_rows=pk.hstats["rows"])
            if bufs[0] != bufs[1]:
                _, a0 = io.wire.unpack(bufs[0], 0)
                _, a1 = io.wire.unpack(bufs[1], 0)
                bad = {k: (hashlib.sha256(bytes(_u8(a0[k]))).hexdigest()[:16],
                           hashlib.sha256(bytes(_u8(a1[k]))).hexdigest()[:16])
                       for k in sorted(set(a0) | set(a1)) if k not in a0 or k not in a1 or not _bitwise_equal(a0[k], a1[k])}
                log(f"host export self-test MISMATCH (c0 {c0}, c_h {c_h}, c1 {c1}): arrays (device sha256, host sha256)"
                    f" {bad}; first differing byte {next(i for i, (x, y) in enumerate(zip(bufs[0], bufs[1])) if x != y)}")
                raise RuntimeError(f"plan 96 host export self-test: the host-sourced record differs from the device "
                                   f"one (c0 {c0}, c_h {c_h}, c1 {c1}) in {list(bad)[:8]}")
            if stats["host"]["host_rows"] <= 0 or stats["host"]["dev_bytes"] >= stats["device"]["dev_bytes"]:
                raise RuntimeError(f"host export self-test: no host rows or no fewer device bytes: {stats}")
            out["spans"].append(dict(c0=c0, c_h=c_h, bytes=nb, **stats))
    finally:
        for g in spilled:
            eng.host_free(g, ids[g], [])
        for rq in reqs:
            eng.release(rq)
    out["ms"] = round(1e3 * (time.perf_counter() - t0), 1)
    log(f"host export self-test passed: {out}")
    return out


def _u8(a):
    import torch

    t = a.detach().cpu().contiguous().reshape(-1)
    return t.view(torch.uint8).numpy() if t.numel() else b""


def synthetic_record(io: ArenaIO, tp_rank: int, c0: int, c1: int, seed: int, rid: int) -> tuple[dict, dict]:
    """A pd_record (meta, arrays) of the rank's geometry over [c0, c1): seeded random rows, pd_record's zero
    conventions (+0.0: a bitwise round trip)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.engine import pd_record as PR

    gen = torch.Generator().manual_seed(seed)
    arrays = {}
    for name, dt, shape in io.wire.array_specs(io.geom, c0, c1, tp_rank):
        dtype = getattr(torch, dt)
        if name.endswith(".blocks"):
            arrays[name] = torch.tensor(PR.owned_blocks(c0, c1, tp_rank % io.S, io.S), dtype=torch.int64)
        elif name.endswith(".pos"):
            arrays[name] = torch.tensor(PR.open_positions(c1, tp_rank % io.S, io.S), dtype=torch.int64)
        else:
            arrays[name] = (torch.rand(shape, generator=gen) - 0.5).to(dtype)
    for L in io.geom["kv_layers"]:  # pd_record's zero conventions (+0.0: a bitwise round trip): rows past c1,
        jb = arrays[f"kv.{L}.blocks"]  # compressed groups not complete below c1
        tok = (jb[:, None] * PR.BLOCK + torch.arange(PR.BLOCK)[None]) < c1
        for kind in ("k", "v"):
            a = arrays[f"kv.{L}.{kind}"]
            m = tok.view(len(jb), PR.BLOCK, 1, 1).expand_as(a)
            arrays[f"kv.{L}.{kind}"] = torch.where(m, a, torch.zeros_like(a))
        glast = jb[:, None] * PR.BLOCK + torch.arange(PR.GPB)[None] * PR.RATIO + PR.RATIO - 1
        a = arrays[f"kv.{L}.comp"]
        m = (glast < c1 // PR.RATIO * PR.RATIO).view(len(jb), PR.GPB, 1).expand_as(a)
        arrays[f"kv.{L}.comp"] = torch.where(m, a, torch.zeros_like(a))
    return dict(version=PR.VERSION, rid=rid, session=None, c0=c0, c1=c1, y1=0, drafts=[0], ngram_ctx=[0, 0],
                temperature=0.0, top_k=0, top_p=1.0, seed=0, tp=io.tp, kv_shards=io.S, tp_rank=tp_rank), arrays


def selftest_import(eng, io: ArenaIO, log, aimp: AsyncImport | None = None) -> dict:
    """Decode: import a synthetic record of the engine's own geometry into every DP group; export it back where the
    engine can, and compare bitwise. With the async hand-off (aimp): the same record again through the staging rounds
    (ImportStager, its buffers and launches), exported back and compared bitwise too."""
    c0, c1 = 0, 98
    t0 = time.perf_counter()
    meta, arrays = synthetic_record(io, eng.tp_rank, c0, c1, 1234 + eng.tp_rank, -2000)
    reqs, back = [], None
    for g in range(eng.n_groups):
        own = g == eng.own
        m = meta if own else dict(meta, tp_rank=None)
        reqs.append(engine_import(eng, m, arrays if own else None, g, -2000 - g, None))
    try:
        if hasattr(eng, "export_request"):
            m2, back = eng.export_request(reqs[eng.own], c0, dict(session=None))
            bad = [k for k in arrays if not _selftest_equal(eng, k, arrays[k], back[k])]
            if bad:
                raise RuntimeError(f"hand-off self-test: import -> export differs in {bad[:4]}")
    finally:
        for r in reqs:
            eng.release(r)
    out = dict(selftest="import", ok=True, roundtrip=back is not None)
    if aimp is not None:
        jobs = [aimp.st.begin(meta if g == eng.own else dict(meta, tp_rank=None), arrays if g == eng.own else None, g,
                              rid=-3000 - g) for g in range(eng.n_groups)]
        try:
            job, nxt, parity = jobs[eng.own], 0, 0
            while True:  # the decode scheduler's rounds, each completed before its set is reused (no decode steps)
                work = [(job, c) for c in range(nxt, min(job.n_chunks, nxt + aimp.per_step))]
                nxt += len(work)
                fin = [job] if nxt == job.n_chunks else []
                if hasattr(aimp.st, "prefetch"):
                    aimp.st.prefetch(work, fin, parity)
                    aimp.st.issue(work, fin, parity, hslot=parity)
                else:
                    aimp.st.issue(work, fin, parity)
                aimp.st.drain()
                parity ^= 1
                if fin:
                    break
            if hasattr(eng, "export_request"):
                _, back2 = eng.export_request(job.r, c0, dict(session=None))
                bad = [k for k in arrays if not _selftest_equal(eng, k, arrays[k], back2[k])]
                if bad:
                    raise RuntimeError(f"hand-off self-test: staged import -> export differs in {bad[:4]}")
        finally:
            for j in jobs:
                eng.release(j.r)
        out["async"] = dict(chunks=job.n_chunks, staging_bytes=aimp.staging_bytes)
    out["ms"] = round(1e3 * (time.perf_counter() - t0), 1)
    log(f"hand-off self-test passed: {out}")
    return out


# ---------------------------------------------------------------------------------------------- rank target
def rank_entry(spec: RankSpec) -> None:
    """multiprocessing target (spawn context)."""
    prepare_rank_process(spec)
    from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import _worker

    _worker(rank_main, spec.rank, list(spec.cores), spec.gloo_port, spec, root=spec.work_root)


def rank_main(rank: int, world: int, spec: RankSpec) -> None:
    set_phase(spec, lifecycle.PHASE_CONSTRUCT)
    log = rank_logger(spec)
    try:
        from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
        from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine
        from merlin.serving.qwen3_8_flash_next.neuron.engine.launch import barrier
        from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK

        ecfg = EngineConfig(**spec_profile(spec).engine_kwargs())
        eng = Engine(ecfg, rank, world, log=log)
        serve_pd(eng, ecfg, spec, block=BLOCK, barrier=barrier, log=log)
    except BaseException as e:
        phase = lifecycle.PHASE_NAMES.get(spec.phases[spec.index], "?")
        log(f"rank failed in phase {phase}: {type(e).__name__}: {e}")
        raise


def role_shapes(profile, role: str, block: int, mtp_selftest: bool = False) -> list:
    kind = "prefill" if role == "prefill" else "decode"
    shapes = [s for s in profile.warmup_shapes(block) if s[0] == kind]
    if mtp_selftest:  # decode_pd.mtp_self_test prefills its prompts in one chunk at the smallest context bucket
        extra = ("prefill", max(profile.prefill_buckets), min(profile.context_buckets))
        shapes = ([] if extra in shapes else [extra]) + shapes
    return shapes


def _compact(rep, limit: int = 4000):
    """A self-test report small enough for the ready info (/state): whole, else its scalar fields."""
    try:
        if len(json.dumps(rep, default=str)) <= limit:
            return rep
    except (TypeError, ValueError):
        pass
    return {k: v for k, v in rep.items() if isinstance(v, (int, float, str, bool))} if isinstance(rep, dict) else None


def mtp_margin_probe(eng, mtp_fn, n_tokens: int = 24) -> dict:
    """Report mode, after a failed MTP protocol self-test: run it once more with every decode step traced
    (`decode_step(trace=True)`: the engine's debug logits of the verify rows, this rank's vocab shard, gathered over
    the TP group here) and record for this rank's DP group, per arm and request, every emitted token with its verify
    row's top-1 and top-1 - top-2 logit margin: [token, top1, margin] (token != top1 only for a forced draft). A
    divergence between arms or groups where both margins are small is a near-tie; a large margin there is a protocol
    bug. Every rank runs the same steps and collectives. An arm starts where this group's first request object
    changes (each arm makes fresh requests)."""
    import torch
    import torch.distributed as dist

    from merlin.serving.qwen3_8_flash_next.neuron.engine.decode_pd import MTP_TEST_ARMS

    L, own, tp = eng.ecfg.mtp_k + 1, eng.own, eng.ecfg.tp
    arms, cur = [], dict(first=None, rows=None)

    def step(batches, B=None, C=None, accept=None, **kw):
        out, tr = eng.decode_step(batches, B=B, C=C, accept=accept, trace=True, **kw)
        lg = tr["logits_local"].float()
        if tp > 1:
            parts = [torch.empty_like(lg) for _ in range(tp)]
            dist.all_gather(parts, lg.contiguous(), group=eng._tpg)
            lg = torch.cat(parts, dim=1)
        v, i = lg.topk(2, dim=-1)
        top1, marg = i[:, 0].tolist(), (v[:, 0] - v[:, 1]).tolist()
        mine = batches[own]
        if mine:
            if cur["first"] is not mine[0]:
                cur["first"], cur["rows"] = mine[0], [[] for _ in mine]
                arms.append(cur["rows"])
            for b, o in enumerate(out[own]):
                cur["rows"][b] += [[int(t), int(top1[b * L + j]), round(float(marg[b * L + j]), 3)]
                                   for j, t in enumerate(o)]
        return out

    res = dict(group=own, passed=True, problems=None)
    try:
        mtp_fn(eng, log=lambda *a, **k: None, step=step)
    except RuntimeError as e:
        rep = getattr(e, "self_test_report", None) or {}
        res.update(passed=False, problems=rep.get("problems"))
    res["arms"] = {name: [r[:n_tokens] for r in rows] for name, rows in zip(MTP_TEST_ARMS, arms)}
    return res


GC_SYNC_ENV = "FLASHNEXT_PD_GC_SYNC"
GC_SYNC_EVERY = dict(prefill=128, decode=1024)  # executed steps between full collections: ~2 min each (j224's pace)


def gc_sync_every(role: str, env=None) -> int:
    """FLASHNEXT_PD_GC_SYNC: "" or "0" (off: CPython's automatic collector, job 224), "1" (GC_SYNC_EVERY) or "P,D"
    (executed steps between full collections in prefill / decode pools)."""
    v = (os.environ if env is None else env).get(GC_SYNC_ENV, "").strip()
    if v in ("", "0"):
        return 0
    if v == "1":
        return GC_SYNC_EVERY[role]
    p, _, d = v.partition(",")
    n = int(p if role == "prefill" else (d or p))
    if n < 1:
        raise ValueError(f"{GC_SYNC_ENV}={v!r}: steps must be >= 1")
    return n


class SyncGc:
    """Job 224: CPython's full collections paused one rank at a time (up to ~700 ms as the serving heap grew; the
    steps' slowest-rank pauses summed to 2.3-2.6% of the prefill pools' wall) and each stalled its pool's collectives.
    With FLASHNEXT_PD_GC_SYNC the automatic collector is off once serving starts (replica.warm_rank froze the start-up
    heap): after every serve-loop iteration a young collection (generation 0: what the iteration allocated), and when
    the scheduler's executed-step count (counters["steps"], replicated: equal on every rank after every iteration)
    crosses a multiple of `every`, a full collection on every rank at once, between steps: one pool stall per interval
    instead of one per rank. Idle iterations execute no step, so an idle pool never runs a full collection."""

    def __init__(self, every: int, log=None):
        self.every, self.last = every, 0
        gc.disable()
        if log is not None:
            log(f"gc: automatic collection off; young collection per iteration, full every {every} executed steps")

    def after_step(self, steps: int) -> bool:
        """True when this call ran a full collection."""
        full = steps // self.every != self.last // self.every
        self.last = steps
        if full:
            gc.collect()
        else:
            gc.collect(0)
        return full


def gc_stats(gcm, every: int) -> dict:
    """The leaders' stats "gc" (serve_pd's stats(), every emit): this process's GC pauses since start (GcMeter.summary,
    whose `frozen` is warm_rank's count) and the synchronized interval. Reads stored counts only: no
    gc.get_freeze_count() here (plan 116: it walks the whole permanent generation)."""
    return dict(gcm.summary(), sync_every=every)


def _emit_stats_diag(D, emit, stats) -> None:
    """The leader's stats emit with FLASHNEXT_CPU_DIAG timers: building the dict, then the outbox put (its pickling
    runs on the queue's feeder thread: that thread's CPU in cpu_diag's per-thread rows)."""
    t0 = time.perf_counter()
    st = stats()
    t1 = time.perf_counter()
    emit("stats", st, time.time())
    D.add("serve.stats_build", t1 - t0)
    D.add("serve.stats_put", time.perf_counter() - t1)


def _serve_loop_diag(D, exch, sched, sgc, fl, leader, emit, stats, last: float,
                     period: float = STATS_PERIOD_S) -> None:
    """serve_pd's step loop (no lookahead) with FLASHNEXT_CPU_DIAG timers: the exchange, the scheduler step, the
    synchronized GC and the stats emit of every iteration (serve.iter: the whole iteration); the leader emits its
    statistics every `period` s (serve_pd: FLASHNEXT_PD_STATS_PERIOD_S)."""
    pc = time.perf_counter
    while True:
        t0 = pc()
        if fl is not None:
            fl.stage("exchange")
        records = exch.exchange(sched.idle())
        t1 = pc()
        sched.step(records)
        t2 = pc()
        if sgc is not None:
            if fl is not None:
                fl.stage("gc")
            sgc.after_step(sched.counters["steps"])
        t3 = pc()
        if leader and time.monotonic() - last >= period:
            _emit_stats_diag(D, emit, stats)
            last = time.monotonic()
        t4 = pc()
        D.add("serve.exchange", t1 - t0)
        D.add("serve.step", t2 - t1)
        D.add("serve.gc", t3 - t2)
        D.add("serve.iter", t4 - t0)


def serve_pd(eng, ecfg, spec: RankSpec, *, block: int, barrier, log, extra_ready=None, mtp_selftest="default") -> None:
    """mtp_selftest: "default" (decode pools with MTP, under FLASHNEXT_PD_SELFTEST: plan 56's
    decode_pd.mtp_self_test, with its prefill shape warmed), None (off) or a callable (eng, log=) -> report.
    FLASHNEXT_PD_MTP_SELFTEST (mtp_selftest_mode): report (default), gate or off."""
    profile = spec_profile(spec)
    role = spec.role
    assert role in ("prefill", "decode"), role
    parse = pd_record_parser(role, bool(getattr(profile, "record_msgspec", False)))  # msgspec: from start-up on
    period = stats_period_s(role, STATS_PERIOD_S)  # plan 116: the leader's statistics period (likewise read early)
    # plan 121 (FLASHNEXT_PROMPT_SLAB=1): records carry prompts by slab reference; the rank maps the slab read-only,
    # checks its header here (before the warm-up) and resolves every reference when it parses: decode ranks get the
    # prompt as array('I') (plan 114's DSeq.u32 as is), prefill ranks as a list (stage 2a)
    slab = prompt_slab.SlabReader(spec.prompt_slab) if getattr(spec, "prompt_slab", None) is not None else None
    parse = prompt_slab.slab_parser(parse, slab, as_list=role == "prefill")
    # plan 121 step 1 (FLASHNEXT_SHM_RING=exchange,agree): the pool's record exchange and export agree through its
    # shared-memory ring (shm_ring.py), attached and self-tested against Gloo here, before the warm-up, on every rank
    # of the pool; a failure on any rank: Gloo for the whole run (ready info pd.shm_ring)
    ring, ring_info, parts = None, None, shm_ring.ring_parts()
    if parts and getattr(spec, "shm_ring", None) is not None:
        import torch.distributed as dist

        ring, ring_info = shm_ring.setup(spec.shm_ring, spec.rank, dist.get_world_size(), parts, log=log)
    # the rank's flight record (flight.py: every region launch and wait from here on, warm-up included; the scheduler's
    # step, stage and note while serving), read by the supervisor's stall dump
    fl = flight.attach(spec, eng)
    if fl is not None:
        fl.step(0, "warmup")
    rungs = None
    if role == "decode" and getattr(profile, "decode_rungs", False):
        # plan 100 (decode_rungs.py): the warm-up below covers the lower rungs at the served context buckets only;
        # every decode step from here on (the self-tests' included) launches a warmed (B, C)
        eng.decode_grid = profile.grid().decode
        rungs = dict(ladder=sorted(profile.decode_buckets), hold=getattr(profile, "decode_rung_hold", RUNG_HOLD),
                     warmed=sorted(eng.decode_grid))
        log(f"decode rungs: {json.dumps(rungs)}")
    accept = None
    if role == "decode":
        # every decode core states the acceptance it will serve, before the warm-up (the job driver refuses a service
        # whose cores disagree with the configured mode); the scheduler below must match it
        accept = dict(mode=mtp_accept_mode() if ecfg.mtp_k else "real", k=ecfg.mtp_k)
        accept["al"] = mtp_al(ecfg.mtp_k) if accept["mode"] == "synthetic" else None
        log(f"{ACCEPT_TAG}rank {getattr(spec, 'rank', None)} group {getattr(eng, 'own', None)} {json.dumps(accept)}")
    if role == "decode" and ecfg.mtp_k and mtp_accept_mode() == "synthetic":
        check_accept_hook(eng)  # before the warm-up: a measure launch must not compile for minutes and then fail
    # plan 114: FLASHNEXT_NATIVE_TRIE=dec serves the decode pool's retention tries natively. The library is built
    # (g++ -O3 -shared -fPIC: the image's compiler), loaded and self-tested here, before the warm-up. A host that
    # cannot build or load it serves the exact Python tries (native_trie.fallback: one log line, the same decisions;
    # ready info backend "py"); an ABI or self-test mismatch raises. Every role validates the value.
    native = tier = None
    stages = native_trie.native_stages()
    if "dec" in stages and role == "decode":
        native_trie.load(log=log)
        native = native_trie.info() or native_trie.fallback()
    if "tier" in stages and role == "prefill":  # plan 114 stage 3: the prefill pools' prefix caches and host tiers
        from . import native_tier

        native_tier.load(log=log)
        tier = native_tier.info() or native_tier.fallback()
    plan141 = {}
    if role == "decode":
        # plan 141 (served: FLASHNEXT_DECODE_PLE_NATIVE=1 and FLASHNEXT_DECODE_OWN_FIRST=1, the served deployment's
        # ple_native and own_first): with the native PLE embed on, build, load and self-test it here, then the served
        # chain's PLE rows on every decode bucket against the Python worker's, before the warm-up (any failure raises:
        # the rank never serves without)
        from merlin.serving.qwen3_8_flash_next.neuron.engine import ple_native

        nat = ple_native.serve_native(eng, log=log)
        if nat is not None:
            plan141["ple_native"] = nat
    io = ArenaIO(eng, spec, log=log)
    aimp = (AsyncImport(io, per_step=getattr(profile, "import_chunks_per_step", IMPORT_CHUNKS_PER_STEP))
            if role == "decode" and async_handoff() else None)  # staging allocated once, here
    aexp = AsyncExport(io) if role == "prefill" and async_handoff() else None
    if aimp is not None:
        log(f"async hand-off: decode staging {aimp.staging_bytes} B per core (2 sets x {aimp.per_step} chunks x "
            f"{aimp.chunk_bytes} B + 2 finals x {aimp.final_bytes} B)")
    mtp_fn = None
    mtp_mode = mtp_selftest_mode()
    if SELFTEST and role == "decode" and ecfg.mtp_k and mtp_selftest is not None and mtp_mode != "off":
        if mtp_selftest == "default":
            from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd

            mtp_fn = decode_pd.mtp_self_test
        else:
            mtp_fn = mtp_selftest
    # plan 68: the decode chain's one-step-lookahead loop (pd_decode_lookahead), and its start-up self-test
    lookahead = role == "decode" and PDLA.enabled(eng, aimp is not None)
    la_test = lookahead and SELFTEST
    if role == "decode" and ple_native.own_first_enabled():
        # plan 141 stage 2 (served: FLASHNEXT_DECODE_OWN_FIRST=1, the served deployment's own_first): the own group's
        # commits first at each read-back of the lookahead loop (the only loop it applies to: refused without it).
        # Its host self-test runs here on every served bucket (raises on a difference); the lookahead self-test below
        # runs its lookahead pass own-first on the device against the synchronous passes (a difference raises).
        if not lookahead:
            raise RuntimeError(f"{ple_native.OWN_FIRST_ENV}=1 needs the decode lookahead loop "
                               f"(the async hand-off and the decode chain)")
        plan141["own_first"] = dict(host_self_test=ple_native.enable_own_first(eng, log=log), device_self_test=la_test)

    def pool_check():
        """Every QSA layer's k / v pools read through the decode kernel (Engine.decode_pool_check), first: it leaves
        the pools zero and needs no request live. A mismatch raises: the rank refuses to serve."""
        if role != "decode" or not POOL_CHECK:
            return dict(pool_check=None)
        rep = eng.decode_pool_check(log=log)
        if rep is None:
            return dict(pool_check=None)
        return dict(pool_check=dict(ok=rep["ok"], s=rep["s"], rows=rep["rows"], C=rep["C"],
                                    layers=len(rep["layers"]), blocks=max(r["blocks"] for r in rep["layers"].values())))

    def selftest():
        pc = pool_check()
        if role == "prefill":  # plan 172 (the pool profile's spill_carry; None when off): carried spill chunks read
            sc = run_spill_carry_self_test(eng, profile, log=log)  # back bit for bit; RuntimeError: the rank refuses
            if sc is not None:
                pc["spill_carry_selftest"] = sc
        if role == "prefill":  # plan 173 (the pool profile's restore_agree; None when off): a postponed restore read
            ra = run_restore_agree_self_test(eng, profile, log=log)  # back bit for bit; RuntimeError: the rank refuses
            if ra is not None:
                pc["restore_agree_selftest"] = ra
        if not SELFTEST:
            return dict(pd_selftest=None, **pc)
        hx = bool(getattr(profile, "host_export", False))  # plan 96's start-up check where the pool exports from host
        out = dict(pc, pd_selftest=selftest_export(eng, io, log, aexp, host_export=hx) if role == "prefill" else
                   selftest_import(eng, io, log, aimp))
        if role == "prefill" and getattr(eng, "mtp_front_only", False):
            # plan 81: the front-only MTP step against the full one, bit for bit (RuntimeError: the rank refuses)
            rep = eng.mtp_front_only_self_test(log=log)
            out["mtp_front_selftest"] = {k: rep[k] for k in ("ok", "front_steps", "blocks", "s")}
        if mtp_fn is not None:
            t0 = time.perf_counter()
            try:
                rep = mtp_fn(eng, log=log)  # raises RuntimeError on a protocol mismatch (report on the exception)
            except Exception as e:
                full = getattr(e, "self_test_report", None)
                rep = _compact(full)
                log(f"MTP protocol self-test FAILED ({mtp_mode}): {type(e).__name__}: {e}; report "
                    f"{json.dumps(full, default=str)}")
                if mtp_mode != "report":
                    raise
                out["mtp_selftest"] = dict(ok=False, mode=mtp_mode, s=round(time.perf_counter() - t0, 1),
                                           error=f"{type(e).__name__}: {e}", report=rep)
                if os.environ.get(MTP_PROBE_ENV) == "1":  # opt-in (job 217's evidence run): a traced re-run
                    t1 = time.perf_counter()
                    try:  # the margins at the differences; a crash is not re-run
                        if not isinstance(e, RuntimeError) or getattr(e, "self_test_report", None) is None:
                            raise RuntimeError("no margin probe: the self-test did not finish with a report")
                        probe = mtp_margin_probe(eng, mtp_fn)
                    except Exception as pe:  # noqa: BLE001 - the probe is evidence only; start-up goes on
                        probe = dict(group=eng.own, error=f"{type(pe).__name__}: {pe}")
                    probe["s"] = round(time.perf_counter() - t1, 1)
                    if eng.tp_rank == 0:  # one line per DP group (the job driver collects them from the service log)
                        log(f"MTP self-test margin probe group {eng.own}: {json.dumps(probe, default=str)}")
                    out["mtp_selftest"]["probe"] = probe
            else:
                out["mtp_selftest"] = dict(ok=True, mode=mtp_mode, s=round(time.perf_counter() - t0, 1),
                                           report=_compact(rep))
                log(f"MTP protocol self-test passed in {out['mtp_selftest']['s']} s")
        if la_test:  # a mismatch raises: every rank serves the same loop
            out["lookahead_selftest"] = PDLA.run_self_test(eng, log=log)
        return out

    shapes = role_shapes(profile, role, block,
                         mtp_selftest=(mtp_fn is not None and mtp_selftest == "default") or la_test)
    ready = warm_rank(eng, ecfg, spec, block=block, barrier=barrier, log=log, shapes=shapes,
                      copy_regions=role == "prefill", before_barrier=selftest)
    ready["pd"] = dict(role=role, pool=spec.pool, geometry=io.geom, tp=io.tp, kv_shards=io.S,
                       arena_index=eng.tp_rank, arena_bytes=io.arena.nbytes if io.arena else None,
                       window=getattr(ecfg, "prefill_window", None), pd_mtp=bool(getattr(ecfg, "pd_mtp", False)),
                       mtp_k=ecfg.mtp_k, sample_k=ecfg.sample_k, accept=accept,
                       host_test_released=getattr(eng, "host_test_released", None),
                       async_handoff=dict(per_step=aimp.per_step, chunk_bytes=aimp.chunk_bytes,
                                          final_bytes=aimp.final_bytes, staging_bytes=aimp.staging_bytes)
                       if aimp is not None else dict(max_chunks=aexp.max_chunks) if aexp is not None else None)
    ready["pd"]["lookahead"] = lookahead
    if plan141:  # plan 141's native PLE embed / own-first on: their start-up self-tests
        ready["pd"]["plan141"] = plan141
    ready["pd"]["prompt_slab"] = slab.info() if slab is not None else None  # plan 121
    ready["pd"]["shm_ring"] = ring_info  # plan 121 step 1: the transport, the self-test, the build
    for key, stage, nat in (("native_trie", "dec", native), ("native_tier", "tier", tier)):
        if nat is not None and nat.get("backend") == "py":  # plan 114: the host could not build or load the library
            ready["pd"][key] = dict(stages=stage, backend="py", fallback=nat["reason"])
        elif nat is not None:
            ready["pd"][key] = dict(stages=stage, sha256=nat["sha256"], compiler=nat["version"], built=nat["built"],
                                    build_s=nat["s"], self_test=nat["self_test"])
    ready["pd"]["stats_period_s"] = period
    if rungs is not None:
        ready["pd"]["decode_rungs"] = rungs
    ready.update(extra_ready or {})
    # every rank's NUMA placement (node, allowed CPUs, memory policy: numa_place.place_rank at spawn), gathered once
    ready["numa"] = numa_place.pool_report(log)
    leader = spec.rank == 0
    emit = None
    if leader:
        put = spec.outbox.put

        def emit(kind, items, t):
            put((kind, items, t))

    trace = leader and spec.timeline
    if role == "prefill":
        sched = PDPrefillScheduler(eng, ecfg, profile=profile, max_num_seqs=profile.max_num_seqs,
                                   max_batch_tokens=profile.max_batch_tokens, block=block, emit=emit, trace=trace,
                                   exporter=io.export_to_arena, sync=barrier, exporter_async=aexp,
                                   gather=gather_rows, profiler=make_profiler(), rank=spec.rank, log=log,
                                   agree=ring_agree(ring) if ring is not None and "agree" in parts else agree_flags)
    else:
        sched = PDDecodeScheduler(eng, ecfg, profile=profile, max_num_seqs=profile.max_num_seqs, block=block,
                                  emit=emit, trace=trace, importer=io.import_from_arena, sync=barrier, stager=aimp)
        got = dict(mode=sched.accept_mode, k=sched.k, al=sched.syn.al if sched.syn is not None else None)
        if got != accept:
            raise RuntimeError(f"decode rank {spec.rank}: the scheduler serves acceptance {got}, stated {accept}")
    exch = RecordExchange(leader, spec.inbox if leader else None, parse=timed_parse(parse, sched),
                          ring=ring if ring is not None and "exchange" in parts else None)
    if getattr(spec, "malloc_late", None) is not None:  # plan 164 late: the trim threshold at the supervisor's record
        LateTrim(exch, spec, log=log)
    if leader:
        # plan 97: the leader's inbox drain (poll, or FLASHNEXT_INBOX_READER=1's reader thread); every step-trace row
        # also carries its inbox since the previous row (records, bytes, ops, qsize at the drains: inbox.TraceTap) and
        # sched_waiting, the requests the scheduler holds unadmitted after the step (prefill: its waiting list; decode:
        # its import queues): where a backlog that is not in the inbox waits
        def trace_extra(box=exch.box):
            w = getattr(sched, "waiting", None)
            q = getattr(sched, "queue", None) if w is None else None
            return dict(box.take_trace(), sched_waiting=len(w) if w is not None else
                        sum(len(x) for x in q) if q is not None else None)

        sched.step_trace = TraceTap(sched.step_trace, trace_extra)
        ready["pd"]["inbox"] = dict(mode="reader" if exch.box.reader else "poll", step_bytes=exch.box.step_bytes)
        ready["pd"]["exch_hdr_np"] = exch.hdr is not None  # plan 121 step 0a (FLASHNEXT_EXCH_HDR_NP)
        spec.outbox.put(("ready", ready, time.time()))

    gcm = GcMeter.get()  # this process's GC pauses since start (stats "gc"); SyncGc: FLASHNEXT_PD_GC_SYNC
    every = gc_sync_every(role)
    sgc = SyncGc(every, log=log if leader else None) if every else None

    src = PDLA.lookahead_source(sched) if lookahead else None

    def stats():
        st = sched.stats()
        st["arena_io"] = dict(io.counters)
        if aimp is not None and hasattr(aimp.st, "pack_stats"):
            st["arena_io"]["async_pack"] = dict(aimp.st.pack_stats)
        if exch.box is not None:  # the leader's inbox counts (in arena_io: the job driver samples it for every pool)
            st["arena_io"]["inbox"] = exch.box.stats()
        st["gc"] = gc_stats(gcm, every)  # stored counts only (plan 116: no freeze-count walk per emit)
        if src is not None:
            st["lookahead"] = src.stats()
        if ring is not None:
            st["shm_ring"] = ring.info()
        return st

    if leader:
        emit("stats", stats(), time.time())
        if period != STATS_PERIOD_S:
            log(f"stats: emitted every {period:g} s (FLASHNEXT_PD_STATS_PERIOD_S)")
    last = time.monotonic()
    set_phase(spec, lifecycle.PHASE_SERVING)
    try:
        if src is not None:
            def exchange_fl(idle: bool):
                if fl is not None:
                    fl.stage("exchange")
                return exch.exchange(idle)

            def background():  # once per step, while the step runs on the device
                nonlocal last
                D = cpu_diag.get()
                t0 = time.perf_counter() if D is not None else 0.0
                if sgc is not None:
                    if fl is not None:
                        fl.stage("gc")
                    sgc.after_step(sched.counters["steps"])
                if D is not None:
                    D.add("serve.gc", time.perf_counter() - t0)
                if leader and time.monotonic() - last >= period:
                    if D is not None:
                        _emit_stats_diag(D, emit, stats)
                    else:
                        emit("stats", stats(), time.time())
                    last = time.monotonic()

            PDLA.serve(src, exchange_fl, background=background)
            return
        if cpu_diag.get() is not None:
            _serve_loop_diag(cpu_diag.get(), exch, sched, sgc, fl, leader, emit, stats, last, period)
            return
        while True:
            if fl is not None:
                fl.stage("exchange")
            records = exch.exchange(sched.idle())
            sched.step(records)
            if sgc is not None:
                if fl is not None:
                    fl.stage("gc")
                sgc.after_step(sched.counters["steps"])
            if leader and time.monotonic() - last >= period:
                emit("stats", stats(), time.time())
                last = time.monotonic()
    finally:
        if aimp is not None:
            aimp.close()
