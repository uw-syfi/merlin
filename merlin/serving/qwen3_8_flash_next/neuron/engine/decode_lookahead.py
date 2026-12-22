"""The decode chain's lookahead halves (plan 68): the P/D decode pool launches step N + 1 right after reading step N's
`chain.out` back, and does N's host work (emits, finishes, the join barrier, import rounds, the schedule of N + 2)
while N + 1 runs on the device (service/pd_decode_lookahead.py over service/step_loop.run_lookahead).

The chain reads back once per step (Engine._chain_step: verify, device acceptance, MTP passes 1..k in one forward), so
the only serial host path is: read N's ids, commit them (acceptance, slots, next tokens, drafts), build N + 1's
token-dependent inputs (ids, positions, the G1 / PLE window rows, PLE, sampling rows, drafts, forced counts) and launch.

- `prepare(eng, batches)`: a composed step's token-independent inputs (block tables at the predicted context bucket,
  slots / out_slots with one state slot per request, the MoE row masks), built while the previous step runs. Their CPU
  sources are held with the prepared step (not in eng._hold, which the next launch drops): the hold ring's second
  stage. A launch whose rows, bucket or context bucket differ from the prepared ones (a request finished or was
  cancelled by the step in flight, a context bucket crossed) rebuilds them (`stats` prep_miss).
- `launch(eng, batches, ...)`: the live rows of the step (the scheduler drops rows finished by the previous step: dead
  rows ride as padding, masked out of MoE) after the previous step's read-back; the previous step's input copies are
  complete then, so eng._hold restarts with this step's prepared and new sources.
- `complete(eng, h)`: the one read of `chain.out` and the commits (Engine._chain_complete), exactly the synchronous
  chain step's.
- `self_test(eng)`: start-up check before ready (on by default, safeguard 1 in spirit): a few chain steps on fixed
  prompts, once synchronously (decode_step) and once in the lookahead order (each step's static inputs prepared
  while the previous step runs, launched after its read-back, a request finishing mid-run dropped at launch); every
  step's chain input bytes and read-back ids must be bitwise equal (`input_digests`); a mismatch raises.

Plan 118: `PrepPatcher` (the chain's prepare; a test engine with its own `_decode_static` and `set_prep_patch(eng,
False)` keep the plain prepare above). The prepared inputs split in two: the own
group's statics (block tables, comp_slots, slots / out_slots, g1_slots / g1_cwr: `Engine._decode_static`), keyed by
(B, C, the own group's requests), and the MoE row masks, keyed by (B, every group's row count). A finish, admit or
cancel in another group (most of the misses: `_key` holds every group's count) then rebuilds only the masks (numpy,
`program.moe_live_rows_np`), and an own-group change patches the block table in place: per (B, C) two parity CPU
tables whose request rows are rewritten only where the request's `_bt_entry` changed, in today's row order (the
rows compacted, padded with the engine's pad row), then one H2D (no torch.stack). A launch whose rows differ from the
prepared ones (a request that the step in flight finished) keeps the prepared own statics when its own rows are
unchanged (masks only) and patches them otherwise (the table and slots deferred to their first reader region, as
today's rebuild); a launch at another B patches that B's table; a launch at another C rebuilds (today's path). Every
build writes the parity its slot family wrote two builds before, never one the step in flight reads; a prepared
step's inputs are used only while their parity is unwritten since (`gen`). Exactness: `patch_self_test` at start-up
(own and other-group finishes, admit, cancel, B and C shifts, two prepares in one step: every input's device bytes
against a fresh build) and FLASHNEXT_DECODE_PREP_PATCH_CHECK=N (every Nth patched input set against a fresh CPU build
of the same rows: `Engine._decode_static` over the allocators' block tables and `program.moe_live_rows`); a mismatch
raises.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import time
from collections import OrderedDict, deque

import torch

from . import program as prog
from .config import pick_bucket, warmed_shape

_PREP_H2D_MAX_TAGS = 2
_PREP_H2D_MAX_BYTES = 4 << 20  # covers block_tables up to B=32 L=4 C=262144 (2 MiB)
_UNSET = object()


def chain_on(eng) -> bool:
    """The engine runs its MTP decode step as the device chain (the lookahead halves exist for it only)."""
    return getattr(eng.ecfg, "decode_chain", None) is not None and eng.ecfg.mtp_k > 0


def stats(eng) -> dict:
    st = eng.__dict__.get("lookahead_stats")
    if st is None:
        st = eng.lookahead_stats = dict(prepared=0, prep_hit=0, prep_miss=0, prep_cache_hit=0, unprepared=0,
                                        launches=0)
    return st


def _own_rows(own) -> tuple:
    """The own group's part of `_key`: its requests, their ids, block-list endpoints/lengths, state slots (when
    single-slot) and F3 comp_slots."""
    return tuple((id(r), getattr(r, "rid", None), len(r.blocks),
                  r.blocks[0] if r.blocks else -1, r.blocks[-1] if r.blocks else -1,
                  r.slot if len(r.slots) <= 1 else None, getattr(r, "comp_slot", 0))
                 for r in own)


def _key(eng, batches, B: int, C: int) -> tuple:
    """What a prepared step's static inputs depend on: B, C, the groups' row counts (the MoE masks) and this group's
    requests (`_own_rows`)."""
    return (B, C, tuple(len(b) for b in batches), _own_rows(batches[eng.own]))


def prepare(eng, batches, B: int | None = None, C: int | None = None, pending=None) -> dict:
    """The token-independent inputs of a chain step composed of `batches` (per DP group its requests), built while
    the previous step runs. pending: ids (id(req)) of the requests in the step in flight (they may still commit up
    to L tokens before this step: the context bucket is predicted at the most), None = every request.
    Steady-state hits reuse the previous prepared device tensors when `_key` is unchanged (~95%+ of steps: zero
    `torch.stack` of 1 MB block tables and zero `_h2d` DMAs)."""
    assert chain_on(eng), "lookahead halves: the decode chain only"
    _commit_rest(eng)  # plan 141 own-first: the step before's deferred commits precede this prepare
    L = eng.ecfg.mtp_k + 1
    nmax = max(len(b) for b in batches)
    B = B or pick_bucket(eng.ecfg.decode_buckets, nmax)
    if C is None:
        C = eng._ctx_bucket(max(r.seq_len + L + (L if pending is None or id(r) in pending else 0)
                                for b in batches for r in b))
    grid = getattr(eng, "decode_grid", None)
    if grid is not None:  # the launch moves (B, C) the same way (Engine._decode_begin)
        B, C = warmed_shape(grid, B, C)
    if patch_on(eng):
        return _patcher(eng).prepare(eng, batches, B, L, C)
    key = _key(eng, batches, B, C)
    h2d_fn = getattr(eng, "_h2d", None)
    cache = eng.__dict__.get("_prep_cache")
    if cache is not None and cache["key"] == key and cache["h2d"] == h2d_fn:
        s = stats(eng)
        s["prepared"] += 1
        s["prep_cache_hit"] = s.get("prep_cache_hit", 0) + 1
        return dict(key=key, inputs=cache["inputs"], hold=cache["hold"])
    saved, eng._hold = eng._hold, []
    from . import engine as eng_mod

    use_prep_reuse = not eng_mod._DEBUG_DUMP and eng.__dict__.get("_h2d_reuse_ctx") is None
    prep_max = max(eng_mod.H2D_REUSE_MAX_BYTES, _PREP_H2D_MAX_BYTES)
    saved_max = eng.__dict__.get("_h2d_reuse_max", _UNSET)
    prep_parity = 0
    if use_prep_reuse:
        pbanks = eng.__dict__.get("_prep_h2d_banks")
        if pbanks is None:
            pbanks = eng._prep_h2d_banks = OrderedDict()
        ptag = (B, C)
        if ptag in pbanks:
            pbanks.move_to_end(ptag)
        else:
            while len(pbanks) >= _PREP_H2D_MAX_TAGS:
                pbanks.popitem(last=False)
            pbanks[ptag] = ({}, {})
        prep_parity = eng.__dict__.get("_prep_h2d_parity", 0)
        eng._h2d_reuse_ctx = (pbanks[ptag][prep_parity], {})
        eng._h2d_reuse_max = prep_max
    try:
        st = eng._decode_static(list(batches[eng.own]), B, L, C) | eng._chain_masks(batches, B, L)
        if use_prep_reuse:
            eng._prep_h2d_parity = prep_parity ^ 1
    finally:
        if use_prep_reuse:
            eng._h2d_reuse_ctx = None
            if saved_max is _UNSET:
                eng.__dict__.pop("_h2d_reuse_max", None)
            else:
                eng._h2d_reuse_max = saved_max
        hold, eng._hold = eng._hold, saved
    eng._prep_cache = dict(key=key, inputs=st, hold=hold, h2d=h2d_fn)
    stats(eng)["prepared"] += 1
    return dict(key=key, inputs=st, hold=hold)


def launch(eng, batches, sampling=None, accept=None, prep=None, B: int | None = None, C: int | None = None) -> dict:
    """Launch a chain step of the live rows `batches` (the previous step was read back). Same arguments and inputs
    as Engine.decode_step's chain path; prep: `prepare`'s dict for this step (used when its rows, B and C match)."""
    assert chain_on(eng), "lookahead halves: the decode chain only"
    # Keep previous step's CPU hold alive until _chain_launch returns so its deallocation never delays Region 0 start.
    _prev_hold, eng._hold = eng._hold, []
    B, C, rows = eng._decode_begin(batches, B, C)
    st = stats(eng)
    st["launches"] += 1
    static = deferred = used = None
    pp = eng.__dict__.get("_prep_patcher") if (prep is not None and "own" in prep and patch_on(eng)) else None
    if prep is None:
        st["unprepared"] += 1
    elif prep["key"] == _key(eng, batches, B, C) and (pp is None or pp.valid(prep["own"], prep["mask"])):
        static = prep["inputs"]
        eng._hold.extend(prep["hold"])  # released at the next launch, after this step's read-back
        st["prep_hit"] += 1
        used = (prep["own"], prep["mask"]) if pp is not None else None
    else:
        st["prep_miss"] += 1
        if pp is not None:
            eng._hold.extend(prep["hold"])  # the prepared sources stay held through this step
            static, deferred, used = pp.at_launch(eng, batches, B, C, prep)
    samp = sampling[eng.own] if sampling is not None else None
    if deferred:
        out = eng._chain_launch(batches, rows, B, C, samp, accept, static=static, deferred_static=deferred)
    else:
        out = eng._chain_launch(batches, rows, B, C, samp, accept, static=static)
    if pp is not None:
        pp.launched(eng, used, batches, B, C)
    _commit_rest(eng)  # plan 141 own-first: the other groups' commits, now that this step's regions are queued
    del _prev_hold
    return out


def _commit_rest(eng) -> None:
    fn = getattr(eng, "commit_rest", None)
    if fn is not None:
        fn()


def complete(eng, h: dict):
    """Read the step's chain.out and commit (per group, per request the emitted tokens). Under plan 141's own-first
    (Engine._own_first) the other groups' commits wait for the next launch (`_commit_rest`); their ids are final."""
    out = eng._chain_complete(h, own_first=True)
    pp = eng.__dict__.get("_prep_patcher")
    if pp is not None:
        pp.inflight = ()  # the step's inputs were read: its parities may be written again
    return out


# ----------------------------------------------------------------------------- plan 118: the prepare patcher
PREP_PATCH_CHECK_ENV = "FLASHNEXT_DECODE_PREP_PATCH_CHECK"  # N > 0: every Nth patched input set checked on CPU
MASK_KEYS = frozenset(("moe_live", "chain.moe_live"))
_TABLE_TAGS = 4  # (B, C) block tables kept (LRU)
_MASK_TAGS = 4  # (B, L) mask slot families kept (LRU)
_I32 = torch.int32


def prep_patch_check_every(env=None) -> int:
    v = ((os.environ if env is None else env).get(PREP_PATCH_CHECK_ENV) or "").strip()
    n = int(v) if v else 0
    if n < 0:
        raise ValueError(f"{PREP_PATCH_CHECK_ENV}={v!r}: must be >= 0")
    return n


def patch_on(eng) -> bool:
    """The engine prepares through PrepPatcher unless `set_prep_patch` switched it off (the bench's flag arms) or it
    has its own input builders (a test engine overriding `_decode_static` keeps the plain prepare)."""
    d = eng.__dict__
    return (bool(d.get("_prep_patch_on", True)) and "_decode_static" not in d and "_decode_static_kv" not in d
            and "_decode_slots" not in d)


def set_prep_patch(eng, on: bool, check: int | None = None) -> None:
    """Switch the patcher (the bench's flag arms; between steps, none in flight): its state and the plain prepare's
    cache are dropped. check: FLASHNEXT_DECODE_PREP_PATCH_CHECK's N for this engine."""
    eng._prep_patch_on = bool(on)
    if check is not None:
        eng._prep_patch_check = int(check)
    eng.__dict__.pop("_prep_patcher", None)
    eng._prep_cache = None


def _patcher(eng) -> "PrepPatcher":
    pp = eng.__dict__.get("_prep_patcher")
    if pp is None:
        pp = eng._prep_patcher = PrepPatcher(eng)
    return pp


def _count(s: dict, k: str, v=1) -> None:
    s[k] = s.get(k, 0) + v


class _Slots:
    """Two parity sets of device copies (H2D reuse banks, one per parity) of one input family at one shape tag,
    written alternately (`PrepPatcher._take`); gen[q] counts parity q's writes."""

    def __init__(self):
        self.banks, self.gen, self.q = ({}, {}), [0, 0], 0


class _Table(_Slots):
    """The own group's block table at one (B, C): per parity a CPU source [B L, W] int32 (the H2D source, patched in
    place) and per request slot the `_bt_entry` tensor whose L rows it holds (the identity compared: the entry
    tensor of an unchanged request is the same object; a held reference, so no id is reused)."""

    def __init__(self, B: int, L: int, W: int):
        super().__init__()
        self.B, self.L = B, L
        self.cpu = [torch.zeros((B * L, W), dtype=_I32) for _ in range(2)]
        self.np = [t.numpy() for t in self.cpu]
        self.ids = [[None] * B for _ in range(2)]

    def fill(self, q: int, entries: list) -> int:
        """Parity q's source := the entries' rows, each repeated L times; rewrites only the request slots whose
        entry changed. Returns their count."""
        cur, a, L = self.ids[q], self.np[q], self.L
        n = 0
        for i, e in enumerate(entries):
            if cur[i] is not e:
                a[i * L:(i + 1) * L] = e.numpy()
                cur[i] = e
                n += 1
        return n


class PrepPatcher:
    """Plan 118 (module docstring). A build record: dict(key, inputs (device), cpu (each input's CPU source),
    ref (slot family, parity, gen)); `own` / `mask` the latest of each, reused while their key holds."""

    def __init__(self, eng):
        from . import engine as eng_mod

        self.reuse = not eng_mod._DEBUG_DUMP
        self.max_b = max(eng_mod.H2D_REUSE_MAX_BYTES, _PREP_H2D_MAX_BYTES)
        self.np_masks = "_moe_live" not in eng.__dict__ and "_chain_masks" not in eng.__dict__ and \
            getattr(eng, "lay", None) is not None
        self.g1 = None
        self.tables: OrderedDict = OrderedDict()
        self.mslots: OrderedDict = OrderedDict()
        self.own = self.mask = None
        self.inflight = ()  # [(slot family, parity)] the launched step not yet read back reads
        c = eng.__dict__.get("_prep_patch_check")
        self.check_every = prep_patch_check_every() if c is None else int(c)
        self.n_sets = 0

    # ---- slots
    def _take(self, fam: _Slots) -> int:
        """The parity to write: the one after the family's last write, unless the step in flight reads it (two
        builds between launches: the self-test's double prepare)."""
        q = fam.q
        if any(f is fam and fq == q for f, fq in self.inflight):
            q ^= 1
        fam.q = q ^ 1
        fam.gen[q] += 1
        return q

    @staticmethod
    def _valid1(rec) -> bool:
        fam, q, gen = rec["ref"]
        return fam.gen[q] == gen

    def valid(self, *recs) -> bool:
        return all(r is not None and self._valid1(r) for r in recs)

    def _table(self, eng, B: int, L: int, C: int) -> _Table:
        tag = (B, C)
        t = self.tables.get(tag)
        if t is None:
            while len(self.tables) >= _TABLE_TAGS:
                self.tables.popitem(last=False)
            t = self.tables[tag] = _Table(B, L, eng._block_table_t(None, C).numel())
        else:
            self.tables.move_to_end(tag)
        return t

    def _mfam(self, B: int, L: int) -> _Slots:
        tag = (B, L)
        f = self.mslots.get(tag)
        if f is None:
            while len(self.mslots) >= _MASK_TAGS:
                self.mslots.popitem(last=False)
            f = self.mslots[tag] = _Slots()
        else:
            self.mslots.move_to_end(tag)
        return f

    @contextlib.contextmanager
    def _into(self, eng, fam: _Slots, q: int, cursors: dict, cpu: dict):
        """eng._h2d into parity q's bank (H2D reuse on) or fresh device copies, recording each output's CPU source
        (cpu: id(device tensor) -> source)."""
        d = eng.__dict__
        prev = {k: d[k] for k in ("_h2d", "_h2d_reuse_ctx", "_h2d_reuse_max") if k in d}
        orig = eng._h2d

        def h2d(t):
            out = orig(t)
            cpu[id(out)] = t
            return out

        eng._h2d = h2d
        eng._h2d_reuse_ctx = (fam.banks[q], cursors) if self.reuse else None
        eng._h2d_reuse_max = self.max_b
        try:
            yield
        finally:
            for k in ("_h2d", "_h2d_reuse_ctx", "_h2d_reuse_max"):
                if k in prev:
                    d[k] = prev[k]
                else:
                    d.pop(k, None)

    @staticmethod
    def _named(inp: dict, cpu: dict) -> dict:
        return {k: cpu.get(id(v)) for k, v in inp.items()}

    # ---- builds
    def _single(self, own) -> bool:
        return all(len(r.slots) <= 1 for r in own)

    def _uses_g1(self, eng) -> bool:
        if self.g1 is None:
            from . import decode_pd

            self.g1 = bool(decode_pd.uses_g1(eng.ecfg))
        return self.g1

    def _begin_own(self, eng, own, B: int, L: int, C: int, okey) -> dict:
        t = self._table(eng, B, L, C)
        q = self._take(t)
        return dict(key=okey, inputs={}, cpu={}, ref=(t, q, t.gen[q]), B=B, C=C, L=L, own=list(own), cursors={},
                    parts=set(), rows=0)

    def _own_part(self, eng, rec: dict, part: str) -> dict:
        """One part of an own build into its parity: "kv" (the table patched, block_tables + comp_slots), "slots"
        (slots / out_slots) or "g1" (g1_slots / g1_cwr), as Engine._decode_static composes them."""
        t, q, _ = rec["ref"]
        own, B, L, C = rec["own"], rec["B"], rec["L"], rec["C"]
        src = {}
        with self._into(eng, t, q, rec["cursors"], src):
            if part == "kv":
                pad = eng._block_table_t(None, C)
                rec["rows"] += t.fill(q, [eng._block_table_t(r, C) for r in own] + [pad] * (B - len(own)))
                inp = eng._decode_static_kv(own, B, L, C, bt=t.cpu[q])
            elif part == "slots":
                inp = eng._decode_slots(own, B, L)
            else:
                from . import decode_pd

                assert L == eng.ecfg.mtp_k + 1, (L, eng.ecfg.mtp_k)
                g1s = decode_pd.g1_static([(r.slots or [r.slot])[0] for r in own], B, L, eng.ecfg.num_slots)
                inp = {k: eng._h2d(v) for k, v in g1s.items()}
        rec["inputs"].update(inp)
        rec["cpu"].update(self._named(inp, src))
        rec["parts"].add(part)
        return inp

    def _parts(self, eng, own) -> tuple:
        if not self._single(own):
            return ("kv",)
        return ("kv", "slots", "g1") if self._uses_g1(eng) else ("kv", "slots")

    def build_own(self, eng, own, B: int, L: int, C: int, okey) -> dict:
        rec = self._begin_own(eng, own, B, L, C, okey)
        for part in self._parts(eng, own):
            self._own_part(eng, rec, part)
        self.own = rec
        return rec

    def masks(self, eng, counts: tuple, B: int, L: int) -> dict:
        """The MoE masks of a step with `counts` rows per group: the latest build while its key holds, else built
        (numpy) into the next parity of the (B, L) family."""
        key = (B, L, counts)
        m = self.mask
        s = stats(eng)
        if m is not None and m["key"] == key and self._valid1(m):
            _count(s, "pp_mask_reuse")
            return m
        fam = self._mfam(B, L)
        q = self._take(fam)
        src = {}
        with self._into(eng, fam, q, {}, src):
            if self.np_masks:
                lay, T = eng.lay, B * L
                a1 = torch.from_numpy(prog.moe_live_rows_np(lay, [c * L for c in counts], T,
                                                            unique=prog.dedup_rows(lay, T)))
                a2 = torch.from_numpy(prog.moe_live_rows_np(lay, list(counts), B, unique=prog.dedup_rows(lay, B)))
                inp = {"moe_live": eng._h2d(a1), "chain.moe_live": eng._h2d(a2)}
            else:  # a test engine's own masks
                inp = eng._chain_masks([range(c) for c in counts], B, L)
        m = self.mask = dict(key=key, inputs=inp, cpu=self._named(inp, src), ref=(fam, q, fam.gen[q]))
        _count(s, "pp_mask_build")
        return m

    # ---- the lookahead halves
    def prepare(self, eng, batches, B: int, L: int, C: int) -> dict:
        t0 = time.perf_counter()
        s = stats(eng)
        own = list(batches[eng.own])
        okey = (B, C, _own_rows(own))
        counts = tuple(len(b) for b in batches)
        saved, eng._hold = eng._hold, []
        try:
            o = self.own
            if o is not None and o["key"] == okey and self._valid1(o):
                _count(s, "pp_own_reuse")
            else:
                o = self.build_own(eng, own, B, L, C, okey)
                _count(s, "pp_own_build")
                _count(s, "pp_rows", o["rows"])
            m = self.masks(eng, counts, B, L)
        finally:
            hold, eng._hold = eng._hold, saved
        prep = dict(key=(B, C, counts, okey[2]), inputs=dict(o["inputs"]) | m["inputs"], hold=hold, own_key=okey,
                    counts=counts, B=B, C=C, own=o, mask=m)
        s["prepared"] += 1
        _count(s, "pp_prepare_s", time.perf_counter() - t0)
        self._maybe_check(eng, batches, B, L, C, (o, m), "prepare")
        return prep

    def at_launch(self, eng, batches, B: int, C: int, prep: dict):
        """A launch whose rows (or B, C) differ from the prepared ones -> (static, deferred_static, records): the
        prepared own statics with the live counts' masks; an own-group change patched (table and slots deferred to
        their first reader region, g1 before Region 0); another C: (None, None, None), today's rebuild."""
        t0 = time.perf_counter()
        s = stats(eng)
        L = eng.ecfg.mtp_k + 1
        try:
            if C != prep["C"]:
                _count(s, "pp_rebuild")
                return None, None, None
            own = list(batches[eng.own])
            okey = (B, C, _own_rows(own))
            m = self.masks(eng, tuple(len(b) for b in batches), B, L)
            o = prep["own"]
            if not (okey == prep["own_key"] and self._valid1(o)):
                o = self.own
                if not (o is not None and o["key"] == okey and self._valid1(o)):
                    o = None
            if o is not None:
                _count(s, "pp_mask_only")
                return dict(o["inputs"]) | m["inputs"], None, (o, m)
            _count(s, "pp_own_patch" if B == prep["B"] else "pp_b_shift")
            rec = self._begin_own(eng, own, B, L, C, okey)
            parts = self._parts(eng, own)
            static = dict(m["inputs"])
            if "g1" in parts:  # before Region 0: _chain_launch picks g1_dynamic when g1_slots / g1_cwr are static
                static.update(self._own_part(eng, rec, "g1"))
            deferred = [(engine_defer_keys("kv"), lambda: self._own_part(eng, rec, "kv"))]
            if "slots" in parts:
                deferred.append((engine_defer_keys("slots"), lambda: self._own_part(eng, rec, "slots")))
            rec["want"] = set(parts)
            return static, deferred, (rec, m)
        finally:
            _count(s, "pp_launch_s", time.perf_counter() - t0)

    def launched(self, eng, used, batches, B: int, C: int) -> None:
        """After the launch: the parities its static inputs live in are in flight until `complete`; a launch-time
        own build that ran whole becomes the latest (reused by the next prepare)."""
        if used is None:  # today's rebuild (another C) or no prepared step: nothing of the patcher's is read
            self.inflight = ()
            return
        o, m = used
        if "want" in o:
            if o["parts"] == o.pop("want"):
                self.own = o
            else:  # a part never built (no region read it): never reused
                fam, q, _ = o["ref"]
                fam.gen[q] += 1
        self.inflight = (o["ref"][:2], m["ref"][:2])
        self._maybe_check(eng, batches, B, eng.ecfg.mtp_k + 1, C, used, "launch")

    # ---- exactness
    def _maybe_check(self, eng, batches, B, L, C, recs, where: str) -> None:
        if self.check_every <= 0:
            return
        self.n_sets += 1
        if self.n_sets % self.check_every:
            return
        bad = check_static(eng, batches, B, L, C, recs)
        s = stats(eng)
        _count(s, "pp_checks")
        if bad:
            _count(s, "pp_check_fail")
            e = RuntimeError(f"plan 118 prepare patcher ({where}): patched inputs differ from a fresh build in "
                             f"{bad[:4]}")
            e.check_report = dict(where=where, bad=bad, B=B, C=C, counts=[len(b) for b in batches])
            raise e


def engine_defer_keys(part: str) -> frozenset:
    from . import engine as eng_mod

    return eng_mod._DEFER_STATIC_KV if part == "kv" else eng_mod._DEFER_SLOTS


def fresh_static(eng, batches, B: int, L: int, C: int) -> dict:
    """A fresh CPU build of a step's static inputs (the reference of PREP_PATCH_CHECK and the self-test):
    Engine._decode_static over block tables built from the allocators (no `_bt_entry` cache; the engine's pad row)
    and Engine._chain_masks (program.moe_live_rows), every eng._h2d the identity."""
    own = list(batches[eng.own])
    rows = [torch.tensor(eng.state.allocs[r.group].block_table(r, C, eng.kv_shard), dtype=_I32) for r in own]
    null = eng._block_table_t(None, C)
    bt = torch.stack([t for t in rows for _ in range(L)] + [null] * (L * (B - len(own))))
    d = eng.__dict__
    prev = {k: d[k] for k in ("_h2d", "_h2d_reuse_ctx", "_hold") if k in d}
    eng._h2d, eng._h2d_reuse_ctx, eng._hold = (lambda t: t), None, []
    try:
        return eng._decode_static(own, B, L, C, bt=bt) | eng._chain_masks(batches, B, L)
    finally:
        for k in ("_h2d", "_h2d_reuse_ctx", "_hold"):
            if k in prev:
                d[k] = prev[k]
            else:
                d.pop(k, None)


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    return (a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
            and a.reshape(-1).view(torch.uint8).numpy().tobytes() == b.reshape(-1).view(torch.uint8).numpy().tobytes())


def check_static(eng, batches, B: int, L: int, C: int, recs, device: bool = False) -> list:
    """The names whose patched input (recs: the own and mask build records; device: the device tensors read back,
    else their CPU sources) differs from `fresh_static` of the same rows, or that only one side has."""
    ref = fresh_static(eng, batches, B, L, C)
    got = {}
    for rec in recs:
        got.update(rec["inputs"] if device else rec["cpu"])
    bad = sorted(set(ref) ^ set(got))
    bad += [k for k in sorted(set(ref) & set(got)) if not _same(ref[k], got[k])]
    return bad


def _ref_bytes(recs) -> dict:
    """name -> the device input's bytes now (the self-test's in-flight check)."""
    out = {}
    for rec in recs:
        for k, v in rec["inputs"].items():
            out[k] = None if v is None else bytes(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return out


def patch_self_test(eng, log=print, n_req: int = 6) -> dict:
    """Start-up check of the patcher (safeguard 1 in spirit), host builds only (no forward): every DP group gets n_req
    requests of distinct depths (every rank allocates alike), then a scripted sequence of prepare / launch / complete
    through the patcher's own code: steady hits, a dead row in another group
    (masks only) and in the own group (launch-time patch), an admit and a cancel (prepare-time patch), B shifts at
    prepare and at launch, another C at prepare and at launch, an emptied group, and two prepares between launches.
    Every prepared and launched input set (device bytes read back) must equal `fresh_static` of its rows, and a
    launched step's inputs must be unchanged when it completes. Raises RuntimeError (`self_test_report`) on a
    mismatch; the allocators and the patcher are restored.
    Under a warmed grid (Engine.decode_grid, plan 100's decode rungs: the lower rungs at the served
    context buckets only) every step prepares, launches and is checked at the warmed shape the served prepare and
    Engine._decode_begin move it to, and the script runs at warmed shapes: C1 a context bucket warmed at both B (the
    B shifts stay B shifts), C2 another one warmed at the larger B."""
    assert chain_on(eng), "patcher self-test: the decode chain only"
    from .config import pick_bucket as _pick

    G, own_g = eng.n_groups, eng.own
    L = eng.ecfg.mtp_k + 1
    bs = sorted(eng.ecfg.decode_buckets)
    Bh, Bl = bs[-1], (bs[-2] if len(bs) > 1 else bs[-1])
    cs = sorted(eng.ecfg.context_buckets)
    grid = getattr(eng, "decode_grid", None)
    if grid is None:
        C1, C2 = cs[0], (cs[1] if len(cs) > 1 else cs[0])
    else:
        both = [c for c in cs if (Bl, c) in grid and (Bh, c) in grid]
        C1 = both[0] if both else cs[0]
        oth = [c for c in cs if c != C1 and (Bh, c) in grid]
        C2 = oth[0] if oth else C1

    def shape(B, C):
        """The (B, C) a step of bucket B at context bucket C prepares and launches at (`prepare`, _decode_begin)."""
        return (B, C) if grid is None else warmed_shape(grid, B, C)
    n_req = max(2, min(n_req, Bl - 1))
    saved = _alloc_saved(eng)
    st0 = dict(stats(eng))
    prev_pp = eng.__dict__.pop("_prep_patcher", None)
    prev_on = eng.__dict__.get("_prep_patch_on")
    eng._prep_patch_on = True
    prev_hold = eng._hold
    t0 = time.time()
    rep = dict(steps=0, classes={}, B=[Bl, Bh], C=[C1, C2])
    made = []
    fails = []

    def mk(g, depth):
        r = eng.new_request(group=g)
        eng.state.allocs[g].ensure_blocks(r, depth)
        r.seq_len = depth
        made.append(r)
        return r

    def chk(what, batches, B, C, recs):
        bad = check_static(eng, batches, B, L, C, recs, device=True)
        if bad:
            fails.append(dict(step=rep["steps"], what=what, bad=bad[:6], B=B, C=C, counts=[len(b) for b in batches]))

    def step(what, composed, live=None, B=None, C=None, Bl_=None, Cl=None, double=False):
        """prepare(composed) [twice], launch(live) at (Bl_, Cl), checks; complete."""
        pp = _patcher(eng)
        live = composed if live is None else live
        B, C = shape(B or _pick(eng.ecfg.decode_buckets, max(len(b) for b in composed)), C or C1)
        prep = prepare(eng, composed, B=B, C=C)
        chk(f"{what}: prepare", composed, B, C, (prep["own"], prep["mask"]))
        if double:  # a second prepare of another composition before the launch: the step in flight stays intact
            prep = prepare(eng, composed, B=B, C=C)
        Bx, Cx = shape(Bl_ or B, Cl or C)
        k0 = dict(stats(eng))
        eng._hold = []
        if prep["key"] == _key(eng, live, Bx, Cx) and pp.valid(prep["own"], prep["mask"]):
            used, deferred = (prep["own"], prep["mask"]), None
        else:
            _, deferred, used = pp.at_launch(eng, live, Bx, Cx, prep)
        cls = sorted(k for k, v in stats(eng).items() if k.startswith("pp_") and v != k0.get(k, 0)
                     and k in ("pp_mask_only", "pp_own_patch", "pp_b_shift", "pp_rebuild")) or ["hit"]
        for c in cls:
            rep["classes"][c] = rep["classes"].get(c, 0) + 1
        if used is None:  # another C at launch: today's rebuild (the forward self-test covers it)
            pp.launched(eng, None, live, Bx, Cx)
            rep["steps"] += 1
            return
        for _, fn in deferred or ():  # the regions' materialization, in order
            fn()
        pp.launched(eng, used, live, Bx, Cx)
        chk(f"{what}: launch", live, Bx, Cx, used)
        inflight = _ref_bytes(used)
        rep["steps"] += 1
        return live, Bx, Cx, used, inflight

    def done(x):
        if x is None:
            return
        live, Bx, Cx, used, before = x
        if _ref_bytes(used) != before:
            fails.append(dict(step=rep["steps"], what="in-flight inputs overwritten before complete",
                              B=Bx, C=Cx))
        _patcher(eng).inflight = ()

    try:
        eng.__dict__.pop("_prep_patcher", None)
        groups = [[mk(g, 97 + 64 * i + 13 * g) for i in range(n_req)] for g in range(G)]
        other = (own_g + 1) % G
        b = [list(x) for x in groups]
        x = step("steady", b, B=Bh)
        done(x)
        x = step("steady again", b, B=Bh)
        done(x)
        live = [list(x_) for x_ in b]
        live[other] = live[other][1:]
        x = step("other-group dead row", b, live, B=Bh)
        done(x)
        b = live
        live = [list(x_) for x_ in b]
        live[own_g] = live[own_g][:2] + live[own_g][3:]
        x = step("own dead row", b, live, B=Bh)
        done(x)
        b = live
        b[own_g] = b[own_g] + [mk(own_g, 300)]
        b[other] = b[other] + [mk(other, 333)]
        x = step("admit", b, B=Bh)
        done(x)
        b[own_g] = b[own_g][1:]
        x = step("cancel", b, B=Bh)
        done(x)
        x = step("B shift at prepare", b, B=Bl)
        done(x)
        x = step("B shift at launch", b, B=Bh, Bl_=Bl)
        done(x)
        x = step("back to the larger B", b, B=Bh)
        done(x)
        x = step("another C at prepare", b, B=Bh, C=C2)
        done(x)
        x = step("another C at launch", b, B=Bh, C=C2, Cl=C1)
        done(x)
        live = [list(x_) for x_ in b]
        live[other] = []
        x = step("emptied group", b, live, B=Bh)
        done(x)
        b = live
        x = step("own group empty", [[] if g == own_g else list(b[g]) for g in range(G)], B=Bh)
        done(x)
        x = step("own group back", b, B=Bh)
        # two prepares while x is in flight: its inputs must survive
        y = [list(x_) for x_ in b]
        y[own_g] = y[own_g][:-1]
        Bd, Cd = shape(Bh, C1)
        step_prep = prepare(eng, y, B=Bd, C=Cd)
        chk("double prepare 1", y, Bd, Cd, (step_prep["own"], step_prep["mask"]))
        y2 = [list(x_) for x_ in y]
        y2[own_g] = y2[own_g][1:]
        step_prep2 = prepare(eng, y2, B=Bd, C=Cd)
        chk("double prepare 2", y2, Bd, Cd, (step_prep2["own"], step_prep2["mask"]))
        done(x)
    finally:
        for r in made:
            try:
                eng.release(r)
            except Exception:  # noqa: BLE001 - restored below regardless
                pass
        _alloc_restore(eng, saved)
        eng.__dict__.pop("_prep_patcher", None)
        if prev_pp is not None:
            eng._prep_patcher = prev_pp
        if prev_on is None:
            eng.__dict__.pop("_prep_patch_on", None)
        else:
            eng._prep_patch_on = prev_on
        eng._hold = prev_hold
        st = stats(eng)
        rep["prep"] = {k: v - st0.get(k, 0) for k, v in st.items() if k.startswith("pp_") and v != st0.get(k, 0)}
        eng.lookahead_stats = st0
    rep.update(passed=not fails, s=round(time.time() - t0, 2))
    if fails:
        rep["fails"] = fails[:8]
        log(f"[rank {getattr(eng, 'rank', '?')}] PREP PATCH SELF-TEST FAILED: {rep}")
        e = RuntimeError(f"plan 118 prepare patcher self-test: {len(fails)} mismatches (first: {fails[0]})")
        e.self_test_report = rep
        raise e
    log(f"[rank {getattr(eng, 'rank', '?')}] prepare patcher self-test passed: {rep['steps']} steps, every input "
        f"bitwise equal to a fresh build (classes {rep['classes']}) ({rep['s']} s)")
    return rep


# ------------------------------------------------------------------------------------------ start-up self-test
def _digest(t: torch.Tensor) -> str:
    t = t.detach().contiguous()
    raw = t.reshape(-1).view(torch.uint8)
    return f"{tuple(t.shape)}:{t.dtype}:" + hashlib.sha1(raw.numpy().tobytes()).hexdigest()[:16]


class input_digests:
    """Context manager: records, per chain forward the engine launches, the digest of every step input that came
    through eng._h2d (its CPU source's bytes), sorted by name. `steps`: one sorted [(name, digest)] per forward."""

    def __init__(self, eng):
        self.eng, self.steps, self._dig = eng, [], {}

    def __enter__(self):
        eng, dig = self.eng, self._dig
        eng._prep_cache = None
        eng.__dict__.pop("_prep_patcher", None)  # plan 118: every patched input built in here, through h2d below
        self._h2d, self._rr = eng._h2d, eng.run_regions

        def h2d(t, _orig=self._h2d):
            d = _orig(t)
            dig[id(d)] = (d, _digest(t))  # the device tensor is kept: its id cannot be reused while recorded
            return d

        is_eng_rr = (getattr(self._rr, "__func__", None) is getattr(type(eng), "run_regions", None)
                     or bool(getattr(self._rr, "_is_engine_run_regions", False)))

        def rr(key, inputs, *a, _orig=self._rr, _is_eng=is_eng_rr, **kw):
            env = _orig(key, inputs, *a, **kw)
            if key[0] == prog.CHAIN_PHASE:
                seen = eng._keep if (_is_eng and isinstance(getattr(eng, "_keep", None), dict)) else inputs
                self.steps.append(sorted((n, dig[id(v)][1]) for n, v in seen.items() if id(v) in dig))
            return env

        rr._is_engine_run_regions = is_eng_rr
        eng._h2d, eng.run_regions = h2d, rr
        return self

    def __exit__(self, *exc):
        self.eng._h2d, self.eng.run_regions = self._h2d, self._rr
        self.eng._prep_cache = None
        self.eng.__dict__.pop("_prep_patcher", None)
        self._dig.clear()
        return False


def _alloc_saved(eng) -> list:
    """Every group allocator's bookkeeping, restored by `_alloc_restore` (each pass allocates the same slots and
    blocks, so the passes' block tables and slots are byte-equal)."""
    return [dict(free_slots=list(a.free_slots), free_comp_slots=list(a.free_comp_slots),
                 free_bank=list(a.free_bank), _free=[deque(f) for f in a._free],
                 refs=dict(a.refs), requests=dict(a.requests), _next=a._next, trie_held=set(a.trie_held),
                 sole=list(a.sole), sole_version=a.sole_version) for a in eng.state.allocs]


def _alloc_restore(eng, saved: list) -> None:
    for a, d in zip(eng.state.allocs, saved):
        for k, v in d.items():
            setattr(a, k, [deque(f) for f in v] if k == "_free" else v.copy() if hasattr(v, "copy") else v)


SELF_TEST_STEPS = 6
SELF_TEST_QUOTAS = (4, 64, 64)  # request 0 of every group finishes after >= 4 tokens: a dead row in the next step


def self_test(eng, n_steps: int = SELF_TEST_STEPS, quotas=SELF_TEST_QUOTAS, log=print, B: int | None = None,
              seed: int = 68, C: int | None = None) -> dict:
    """Start-up check of the lookahead order on the device (module docstring). Every DP group decodes the same
    len(quotas) copy prompts (decode_pd.copy_prompt, one prefill chunk each at the smallest context bucket); request
    i stops once it emitted >= quotas[i] tokens (the next step runs without it). Request 1 of every group runs with
    forced acceptance (accept= 1 every step: the device's acc_force), the others with exact acceptance. Passes: sync,
    lookahead, then (only when their ids differ) sync again; the lookahead pass must equal one of the sync passes
    bitwise in every step's chain inputs and emitted tokens (the first starts from the device memory the self-test
    found, the second from the lookahead pass's: a request's unwritten tail positions differ). The allocators are
    restored after every pass. Runs on every rank (collective forwards; every rank sees every group's ids, so every
    rank decides alike whether to run the third pass; the inputs compared are the rank's own group's).
    Needs the prefill shape (max prefill bucket, min context bucket) and the decode chain at (B, C) warmed (C: the
    decode steps' context bucket, default the requests' own: the smallest; the bench passes the largest, the served
    shape whose block tables are the longest). Raises RuntimeError on a mismatch (the report as `self_test_report`)."""
    from . import decode_pd

    assert chain_on(eng), "lookahead self-test: the decode chain only"
    G = eng.n_groups
    n_req = len(quotas)
    B = B or max(eng.ecfg.decode_buckets)
    T = max(eng.ecfg.prefill_buckets)
    Cp = min(eng.ecfg.context_buckets)
    prompts = [decode_pd.copy_prompt(61, 7, seed + i, head=20, pool=decode_pd.COPY_WORDS) for i in range(n_req)]
    assert n_req <= B and all(len(p) + (eng.ecfg.mtp_k + 1) * n_steps < min(T, Cp) for p in prompts), (n_req, B, T, Cp)
    saved = _alloc_saved(eng)
    fwds = getattr(eng, "forwards", None)
    stats0, n_fwd = dict(eng.stats), len(fwds or ())
    ofs = eng.__dict__.get("own_first_stats")  # plan 141 own-first's served-step counts: not the self-test's
    ofs0 = dict(ofs) if ofs is not None else None

    def accept_of(batches):
        return [[1 if r.lt_i == 1 else None for r in rs] for rs in batches]

    def run(lookahead: bool) -> dict:
        reqs = [[eng.new_request(group=g) for _ in range(n_req)] for g in range(G)]
        out = dict(ids=[], steps=None)
        try:
            for i in range(n_req):
                eng.prefill_step([(reqs[g][i], prompts[i]) for g in range(G)], T=T, C=Cp)
            for g in range(G):
                for i, r in enumerate(reqs[g]):
                    r.lt_i, r.lt_n = i, 0
            live = [list(rs) for rs in reqs]

            def commit(res, batches):
                out["ids"].append([[list(o) for o in og] for og in res])
                for rs, og in zip(batches, res):
                    for r, o in zip(rs, og):
                        r.lt_n += len(o)
                return [[r for r in rs if r.lt_n < quotas[r.lt_i]] for rs in batches]

            with input_digests(eng) as dg:
                if not lookahead:
                    for _ in range(n_steps):
                        live = commit(eng.decode_step(live, B=B, C=C, accept=accept_of(live)), live)
                else:
                    batches = live
                    h = launch(eng, batches, accept=accept_of(batches), prep=prepare(eng, batches, B=B, C=C), B=B,
                               C=C)
                    for _ in range(n_steps - 1):
                        composed = batches  # the next step's composition, decided before this step's read-back
                        prep = prepare(eng, composed, B=B, C=C, pending={id(r) for rs in batches for r in rs})
                        live = commit(complete(eng, h), batches)
                        batches = [[r for r in rs if any(r is x for x in lv)] for rs, lv in zip(composed, live)]
                        h = launch(eng, batches, accept=accept_of(batches), prep=prep, B=B, C=C)
                    commit(complete(eng, h), batches)
                    _commit_rest(eng)  # plan 141 own-first: the last read-back's deferred commits
            out["steps"] = dg.steps
            return out
        finally:
            eng.__dict__.pop("_own_first_rest", None)  # a pass that raised: its requests are released below
            for rs in reqs:
                for r in rs:
                    eng.release(r)
            _alloc_restore(eng, saved)

    t0 = time.time()
    st0 = dict(stats(eng))
    try:
        ref = run(False)
        got = run(True)
        # decided on the ids alone: every rank has every group's (its inputs are its own group's)
        ref2 = None if got["ids"] == ref["ids"] else run(False)
    finally:
        _alloc_restore(eng, saved)
        eng.stats.clear()
        eng.stats.update(stats0)
        if fwds is not None:
            del fwds[n_fwd:]
        if ofs0 is not None:  # the lookahead pass's own-first read-backs (deferred: the other groups' commits)
            of_def = ofs.get("deferred", 0) - ofs0.get("deferred", 0)
            ofs.clear()
            ofs.update(ofs0)
    st = {k: v - st0.get(k, 0) for k, v in stats(eng).items()}
    eng.lookahead_stats = st0  # the self-test's halves do not count as served steps
    ok = got == ref or got == ref2
    rep = dict(passed=ok, steps=len(got["steps"]), n_req=n_req, quotas=list(quotas), B=B, C=C or Cp,
               sync_equal=ref2 is None or ref2 == ref, prep=st, s=round(time.time() - t0, 1),
               own_first=bool(eng.__dict__.get("_own_first")), own_first_deferred=of_def if ofs0 is not None else None)
    if not ok:
        bad = next((i for i, (x, y) in enumerate(zip(ref["steps"], got["steps"])) if x != y), None)
        rep.update(first_input_diff=bad, ids_sync=ref["ids"][:n_steps], ids_lookahead=got["ids"][:n_steps],
                   inputs_sync=ref["steps"][bad] if bad is not None else None,
                   inputs_lookahead=got["steps"][bad] if bad is not None else None)
        log(f"[rank {getattr(eng, 'rank', '?')}] LOOKAHEAD SELF-TEST FAILED: {rep}")
        e = RuntimeError(f"decode lookahead self-test: the lookahead pass differs from the synchronous passes "
                         f"(first input difference at step {bad})")
        e.self_test_report = rep
        raise e
    log(f"[rank {getattr(eng, 'rank', '?')}] decode lookahead self-test passed: {rep['steps']} chain steps, inputs "
        f"and ids bitwise equal (B={B} C={rep['C']}, prepared {st['prep_hit']} hit / {st['prep_miss']} rebuilt; "
        f"sync passes {'equal' if rep['sync_equal'] else 'differ'}) ({rep['s']} s)")
    if patch_on(eng):  # plan 118: the patcher's own scripted check (raises on a mismatch)
        rep["patch"] = patch_self_test(eng, log=log)
    return rep
