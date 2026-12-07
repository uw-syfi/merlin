"""Test-only stand-in exposing the Engine API surface the service uses, with seed `Alloc` semantics.

No torch, no device. Tokens are a deterministic function of (prompt, output index), so the expected output of any
request is known independently of batching: output token i is `fake_token(prompt_key(prompt), i)`. With mtp_k=1
a decode forward emits 1 or 2 tokens (a deterministic "draft acceptance"), like the real verify step.
"""

from __future__ import annotations

import json
import os
import time

BLOCK = 32
NULL_BLOCK = 0
EOS_ID = 248044  # TextConfig.eos_token_id (n-gram context padding in the real Alloc)
NGRAM_SIZE = 3
MASK = 2**64 - 1


def prompt_key(tokens, key: int = 0xCBF29CE484222325) -> int:
    for t in tokens:
        key = ((key ^ int(t)) * 0x100000001B3) & MASK
    return key


def _mix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def fake_token(key: int, i: int) -> int:
    return 1000 + _mix(key ^ (i * 0xD6E8FEB86659FD93 & MASK)) % 199000


def fake_accept(key: int, i: int) -> bool:
    """Whether the draft for output index i + 1 is accepted when index i is the pending verify row."""
    return _mix(key + 7 * i + 3) % 4 != 0


def expected_output(prompt, max_new: int, ignore_eos: bool = True, eos=()):
    """(tokens, finish_reason) the service must stream for a request served by the fake engine."""
    key = prompt_key(prompt)
    out = [fake_token(key, i) for i in range(max_new)]
    if not ignore_eos:
        for i, t in enumerate(out):
            if t in eos:
                return out[: i + 1], "eos"
    return out, "length"


def pick_bucket(buckets, n: int) -> int:  # same contract as engine config.pick_bucket
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")


class FakeConfig:
    """The EngineConfig fields the service reads, with EngineConfig's defaults for the rest of to_dict()."""

    def __init__(self, layers=(0, 1, 2, 3), tp=8, ep=8, world=None, dp_mode="replicate", mtp_k=0, load_mtp=True,
                 tp_collective="all_reduce", moe_dispatch="all_gather", moe_a2a_cf=0.0, granularity="layer",
                 prefill_buckets=(128, 512, 2048), decode_buckets=(1, 2, 4, 8, 16, 32, 64),
                 context_buckets=(512, 2048, 4096, 8192, 32768), num_slots=72, num_blocks=2048, pad_token=0):
        self.layers, self.tp, self.ep, self.world = tuple(layers), tp, ep, world or tp
        self.dp_mode, self.mtp_k, self.load_mtp = dp_mode, mtp_k, load_mtp
        self.tp_collective, self.moe_dispatch, self.moe_a2a_cf = tp_collective, moe_dispatch, moe_a2a_cf
        self.granularity, self.pad_token = granularity, pad_token
        self.prefill_buckets = tuple(sorted(prefill_buckets))
        self.decode_buckets = tuple(sorted(decode_buckets))
        self.context_buckets = tuple(sorted(context_buckets))
        self.num_slots, self.num_blocks = num_slots, num_blocks
        self.impls = {}

    @property
    def dp(self):
        return self.world // self.tp

    @property
    def slots_per_request(self):
        return self.mtp_k + 1

    @property
    def mtp(self):
        return self.mtp_k > 0

    def to_dict(self):
        return dict(model_dir="fake", layers=self.layers, tp=self.tp, ep=self.ep, world=self.world,
                    dp_mode=self.dp_mode, mtp_k=self.mtp_k, load_mtp=self.load_mtp, tp_collective=self.tp_collective,
                    moe_dispatch=self.moe_dispatch, moe_a2a_cf=self.moe_a2a_cf, exec_barrier=False,
                    granularity=self.granularity, impls=dict(self.impls), prefill_buckets=self.prefill_buckets,
                    decode_buckets=self.decode_buckets, context_buckets=self.context_buckets,
                    num_slots=self.num_slots, num_blocks=self.num_blocks, pad_token=self.pad_token)


class FakeRequest:
    def __init__(self, rid, slot, slots, group):
        self.rid, self.slot, self.slots, self.group = rid, slot, slots, group
        self.seq_len = 0
        self.blocks: list = []
        self.ngram_ctx = [EOS_ID] * (NGRAM_SIZE - 1)
        self.next_tok = None
        self.drafts: list = []
        self.key = prompt_key([])
        self.n_emitted = 0
        self.follow = None
        self.prompt_done = False


class FakeAlloc:
    """Seed state.Alloc semantics (slot and block free lists, requests by rid)."""

    def __init__(self, ecfg, group=0):
        self.ecfg, self.group = ecfg, group
        self.free_slots = list(range(1, ecfg.num_slots))
        self.free_blocks = list(range(1, ecfg.num_blocks))
        self.requests: dict = {}
        self._next = 0

    def new_request(self, rid=None):
        n = self.ecfg.slots_per_request
        slots = [self.free_slots.pop(0) for _ in range(n)]
        rid = self._next if rid is None else rid
        r = FakeRequest(rid, slots[0], slots, self.group)
        self._next += 1
        self.requests[r.rid] = r
        return r

    def release(self, r):
        self.free_slots.extend(r.slots or [r.slot])
        self.free_blocks.extend(r.blocks)
        r.blocks = []
        self.requests.pop(r.rid, None)

    def ensure_blocks(self, r, n_tokens):
        need = -(-n_tokens // BLOCK)
        while len(r.blocks) < need:
            r.blocks.append(self.free_blocks.pop(0))


class FakeEngine:
    def __init__(self, ecfg, rank, world, device=None, group=None, log=print, *, n_groups=None, step_s=0.0,
                 call_log=None, warmup_s=0.0, crash=None, warm_fail=False):
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.n_groups = n_groups or ecfg.dp
        self.own = rank * self.n_groups // max(world, 1)
        self.allocs = [FakeAlloc(ecfg, g) for g in range(self.n_groups)]
        self.forwards: list = []
        self.launches = 0
        self.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
        self.weight_bytes = 0
        self.pool_bytes = 0
        self.step_s, self.warmup_s, self.crash, self.warm_fail = step_s, warmup_s, crash, warm_fail
        self.calls: list = []
        self.call_log = call_log
        self.n_forwards = 0
        self.resets = 0

    # ---- bookkeeping
    def _alloc_state(self):
        return [[len(a.free_slots), len(a.free_blocks), len(a.requests)] for a in self.allocs]

    def _record(self, row):
        row["alloc"] = self._alloc_state()
        self.calls.append(row)
        if self.call_log:
            with open(self.call_log, "a") as f:
                f.write(json.dumps(row) + "\n")
        if row["op"] in ("prefill", "decode"):
            self.n_forwards += 1
            if self.crash and self.crash.get("phase") == "serving" and self.n_forwards >= self.crash.get("after_calls", 1):
                os._exit(7)

    def alloc(self, g):
        return self.allocs[g]

    # ---- requests
    def new_request(self, group=0, rid=None):
        r = self.allocs[group].new_request(rid)
        if group == self.own:
            self.resets += 1
            self.launches += 1
        self._record(dict(op="new", group=group, rid=r.rid, slots=list(r.slots)))
        return r

    def release(self, r):
        self.allocs[r.group].release(r)
        self._record(dict(op="release", group=r.group, rid=r.rid))

    # ---- steps
    def prefill_step(self, items, follow=None, T=None, C=None, trace=False):
        assert len(items) == self.n_groups and not trace
        follow = follow or [None] * self.n_groups
        lens = [len(it[1]) for it in items if it is not None]
        T = T or pick_bucket(self.ecfg.prefill_buckets, max(lens))
        C = C or pick_bucket(self.ecfg.context_buckets, max(it[0].seq_len + T for it in items if it is not None))
        for g, it in enumerate(items):
            if it is not None:
                r, chunk = it
                assert r.group == g and chunk and not r.prompt_done, (g, r.rid)
                assert r.follow is None or chunk[0] == r.follow, "chunk does not continue the previous follow token"
                self.allocs[r.group].ensure_blocks(r, r.seq_len + len(chunk))
        if self.step_s:
            time.sleep(self.step_s)
        nxt = []
        for g, it in enumerate(items):
            if it is None:
                nxt.append(None)
                continue
            r, chunk = it
            r.key = prompt_key(chunk, r.key)
            r.seq_len += len(chunk)
            r.follow = follow[g]
            if follow[g] is None:
                r.prompt_done = True
                r.n_emitted = 1
                r.next_tok = fake_token(r.key, 0)
                r.drafts = [fake_token(r.key ^ 1, 1)] if self.ecfg.mtp_k else []
                nxt.append(r.next_tok)
            else:
                nxt.append(fake_token(r.key ^ 2, r.seq_len))  # provisional id of a non-final chunk
        self.launches += 2 if self.ecfg.mtp_k else 1
        self.forwards.append(dict(phase="prefill", L=1, T=T, C=C, B=1, rows=T, n_regions=1, wall_ms=0.0))
        drafts = None
        if self.ecfg.mtp_k:
            self.forwards.append(dict(phase="mtp_prefill", L=1, T=T, C=C, B=1, rows=T, n_regions=1, wall_ms=0.0))
            drafts = [None if it is None else [0] for it in items]
        self._record(dict(op="prefill", T=T, C=C, follow=list(follow),
                          items=[None if it is None else [it[0].rid, len(it[1]), it[1][0], it[1][-1]] for it in items],
                          out=nxt))
        return nxt, drafts

    def decode_step(self, batches, B=None, C=None, trace=False):
        assert len(batches) == self.n_groups and not trace
        k = self.ecfg.mtp_k
        L = k + 1
        B = B or pick_bucket(self.ecfg.decode_buckets, max(len(b) for b in batches))
        C = C or pick_bucket(self.ecfg.context_buckets, max(r.seq_len + L for b in batches for r in b))
        for g, b in enumerate(batches):
            for r in b:
                assert r.group == g and r.prompt_done, (g, r.rid)
                assert len(r.drafts) == k
                self.allocs[r.group].ensure_blocks(r, r.seq_len + L)
        if self.step_s:
            time.sleep(self.step_s)
        out = []
        for g, reqs in enumerate(batches):
            og = []
            for r in reqs:
                i = r.n_emitted
                toks = [fake_token(r.key, i)]
                if k and fake_accept(r.key, i):
                    toks.append(fake_token(r.key, i + 1))
                j = len(toks) - 1
                r.seq_len += 1 + j
                r.n_emitted += len(toks)
                if L > 1:
                    r.slot = r.slots[j]
                r.next_tok = toks[-1]
                r.drafts = [fake_token(r.key ^ 1, r.n_emitted)] if k else []
                self.stats["drafted"] += k
                self.stats["accepted"] += j
                self.stats["verify_rows"] += 1
                og.append(toks)
            out.append(og)
        self.launches += 2 if k else 1
        self.forwards.append(dict(phase="decode", L=L, B=B, C=C, rows=B * L, n_regions=1, wall_ms=0.0))
        if k:
            self.forwards.append(dict(phase="mtp_decode", L=1, B=B, C=C, rows=B * L, n_regions=1, wall_ms=0.0))
        self._record(dict(op="decode", B=B, C=C, batches=[[r.rid for r in b] for b in batches], out=out))
        return out

    def warmup(self, shapes, log=None, compile_only=False):
        log = log or self.log
        if self.crash and self.crash.get("phase") == "warmup":
            os._exit(5)
        for phase, n, C in shapes:
            msg = "ok"
            if self.warm_fail and phase == "decode" and n == 16:
                msg = "FAILED (injected)"
            log(f"[rank {self.rank}] warm {phase} n={n} C={C} L={self.ecfg.mtp_k + 1} {msg} (0s)")
        if self.warmup_s:
            time.sleep(self.warmup_s)
        self.forwards.clear()
