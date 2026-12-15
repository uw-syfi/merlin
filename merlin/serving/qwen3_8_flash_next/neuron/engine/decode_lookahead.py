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
"""

from __future__ import annotations

import hashlib
import time
from collections import deque

import torch

from . import program as prog
from .config import pick_bucket


def chain_on(eng) -> bool:
    """The engine runs its MTP decode step as the device chain (the lookahead halves exist for it only)."""
    return getattr(eng.ecfg, "decode_chain", None) is not None and eng.ecfg.mtp_k > 0


def stats(eng) -> dict:
    st = eng.__dict__.get("lookahead_stats")
    if st is None:
        st = eng.lookahead_stats = dict(prepared=0, prep_hit=0, prep_miss=0, prep_cache_hit=0, unprepared=0,
                                        launches=0)
    return st


def _key(eng, batches, B: int, C: int) -> tuple:
    """What a prepared step's static inputs depend on: B, C, the groups' row counts (the MoE masks) and this group's
    requests, their ids, block-list endpoints/lengths, state slots (when single-slot) and F3 comp_slots."""
    return (B, C, tuple(len(b) for b in batches),
            tuple((id(r), getattr(r, "rid", None), len(r.blocks),
                   r.blocks[0] if r.blocks else -1, r.blocks[-1] if r.blocks else -1,
                   r.slot if len(r.slots) <= 1 else None, getattr(r, "comp_slot", 0))
                  for r in batches[eng.own]))


def prepare(eng, batches, B: int | None = None, C: int | None = None, pending=None) -> dict:
    """The token-independent inputs of a chain step composed of `batches` (per DP group its requests), built while
    the previous step runs. pending: ids (id(req)) of the requests in the step in flight (they may still commit up
    to L tokens before this step: the context bucket is predicted at the most), None = every request.
    Steady-state hits reuse the previous prepared device tensors when `_key` is unchanged (~95%+ of steps: zero
    `torch.stack` of 1 MB block tables and zero `_h2d` DMAs)."""
    assert chain_on(eng), "lookahead halves: the decode chain only"
    L = eng.ecfg.mtp_k + 1
    nmax = max(len(b) for b in batches)
    B = B or pick_bucket(eng.ecfg.decode_buckets, nmax)
    if C is None:
        C = eng._ctx_bucket(max(r.seq_len + L + (L if pending is None or id(r) in pending else 0)
                                for b in batches for r in b))
    key = _key(eng, batches, B, C)
    h2d_fn = getattr(eng, "_h2d", None)
    cache = eng.__dict__.get("_prep_cache")
    if cache is not None and cache["key"] == key and cache["h2d"] == h2d_fn:
        s = stats(eng)
        s["prepared"] += 1
        s["prep_cache_hit"] = s.get("prep_cache_hit", 0) + 1
        return dict(key=key, inputs=cache["inputs"], hold=cache["hold"])
    saved, eng._hold = eng._hold, []
    try:
        st = eng._decode_static(list(batches[eng.own]), B, L, C) | eng._chain_masks(batches, B, L)
    finally:
        hold, eng._hold = eng._hold, saved
    eng._prep_cache = dict(key=key, inputs=st, hold=hold, h2d=h2d_fn)
    stats(eng)["prepared"] += 1
    return dict(key=key, inputs=st, hold=hold)


def launch(eng, batches, sampling=None, accept=None, prep=None, B: int | None = None, C: int | None = None) -> dict:
    """Launch a chain step of the live rows `batches` (the previous step was read back). Same arguments and inputs
    as Engine.decode_step's chain path; prep: `prepare`'s dict for this step (used when its rows, B and C match)."""
    assert chain_on(eng), "lookahead halves: the decode chain only"
    eng._hold = []  # the previous step's ids were read: its input copies are complete
    B, C, rows = eng._decode_begin(batches, B, C)
    st = stats(eng)
    st["launches"] += 1
    static = None
    if prep is None:
        st["unprepared"] += 1
    elif prep["key"] == _key(eng, batches, B, C):
        static = prep["inputs"]
        eng._hold.extend(prep["hold"])  # released at the next launch, after this step's read-back
        st["prep_hit"] += 1
    else:
        st["prep_miss"] += 1
    samp = sampling[eng.own] if sampling is not None else None
    return eng._chain_launch(batches, rows, B, C, samp, accept, static=static)


def complete(eng, h: dict):
    """Read the step's chain.out and commit (per group, per request the emitted tokens)."""
    return eng._chain_complete(h)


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
        self._h2d, self._rr = eng._h2d, eng.run_regions

        def h2d(t, _orig=self._h2d):
            d = _orig(t)
            dig[id(d)] = (d, _digest(t))  # the device tensor is kept: its id cannot be reused while recorded
            return d

        def rr(key, inputs, *a, _orig=self._rr, **kw):
            if key[0] == prog.CHAIN_PHASE:
                self.steps.append(sorted((n, dig[id(v)][1]) for n, v in inputs.items() if id(v) in dig))
            return _orig(key, inputs, *a, **kw)

        eng._h2d, eng.run_regions = h2d, rr
        return self

    def __exit__(self, *exc):
        self.eng._h2d, self.eng.run_regions = self._h2d, self._rr
        self.eng._prep_cache = None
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
            out["steps"] = dg.steps
            return out
        finally:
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
    st = {k: v - st0.get(k, 0) for k, v in stats(eng).items()}
    eng.lookahead_stats = st0  # the self-test's halves do not count as served steps
    ok = got == ref or got == ref2
    rep = dict(passed=ok, steps=len(got["steps"]), n_req=n_req, quotas=list(quotas), B=B, C=C or Cp,
               sync_equal=ref2 is None or ref2 == ref, prep=st, s=round(time.time() - t0, 1))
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
    return rep
