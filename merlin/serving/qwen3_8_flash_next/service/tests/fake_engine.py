"""Test-only stand-in exposing the Engine API surface the service uses, over the engine's real host allocator.

No device and no forward: the group allocators are the engine's own `state.Alloc` (slots, per-shard KV free lists,
refcounts, owner-only write asserts, snapshot-bank handles), so every allocation the schedulers make is checked by
the production bookkeeping. Tokens are a deterministic function of the request's FULL token history: the request key
is a chained FNV hash of every prompt token processed (a restored request resumes from the key stored with its
snapshot), so output token i of a greedy request is `fake_token(prompt_key(prompt), i)` however the prompt was
chunked or restored; a restore from a wrong snapshot (other tokens, blocks or n-gram context) changes the output and
trips asserts. With mtp_k=1 a decode forward emits 1 or 2 tokens (a deterministic "draft acceptance"), like the real
verify step. A sampled request (temperature > 0) draws from a salted key, so its tokens differ from greedy ones.

KV and state bits (plan 8, the host tier): every forward also writes a deterministic per-block "bits" value into each
KV block it touches (a hash of the request's computation lineage `r.lin`, which mixes every chunk's (start, end,
tokens): two computations of the same tokens with other chunk cuts give other bits, as BF16 kernel-order effects
would), and a snapshot records the request's `lin` and the bits of the blocks it attended (`kvsig`). A device restore
asserts the shared blocks still hold those bits; a host restore (`new_request_host`) writes the spilled bits into
fresh blocks and asserts they are exactly the bits its state was computed with (a lineage mix-up trips it). The host
store keeps per-shard unit counts and asserts every shard stays within the budget (`host_kv_bytes`).
"""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK, Alloc

NULL_BLOCK = 0
EOS_ID = 248044  # TextConfig.eos_token_id (n-gram context padding)
NGRAM_SIZE = 3
TEXT_CFG = SimpleNamespace(eos_token_id=EOS_ID, ngram_size=NGRAM_SIZE)  # the TextConfig fields Alloc reads
MASK = 2**64 - 1
SAMPLE_SALT = 0x5A5A5A5A5A5A5A5A
SLOT_BYTES = 36 * (1280 * 3 * 2 + 6 * 128 * 128 * 4) + 9 * 4 * 2560 * 2  # one GDN/PLE state slot per rank (TP 8)
UNIT_BYTES = 12 * (2 * 32 * 256 + 8 * 128 + 4 * 128) * 2  # one block's k, v, compressed keys and 4-entry raw-key
#                                                           ring per rank (12 QSA layers, TP 8, kv_heads 1)
HOST_CHUNK = 64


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


def bits(*xs) -> int:
    """Deterministic 64-bit mix of ints (the fake engine's KV / state "bits")."""
    h = 0x84222325CBF29CE4
    for x in xs:
        h = _mix(h ^ (int(x) & MASK))
    return h


def fake_accept(key: int, i: int) -> bool:
    """Whether the draft for output index i + 1 is accepted when index i is the pending verify row."""
    return _mix(key + 7 * i + 3) % 4 != 0


def expected_output(prompt, max_new: int, ignore_eos: bool = True, eos=(), sampled: bool = False):
    """(tokens, finish_reason) the service must stream for a request served by the fake engine."""
    key = prompt_key(prompt) ^ (SAMPLE_SALT if sampled else 0)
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
                 decode_granularity=None, prefill_buckets=(128, 512, 2048), decode_buckets=(1, 2, 4, 8, 16, 32, 64),
                 context_buckets=(512, 2048, 4096, 8192, 32768), num_slots=72, num_blocks=2048, pad_token=0,
                 kv_shards=1, snapshot_bank=0, sample_k=0, model_dir="fake", ple_table="device",
                 gdn_conv_dtype="bf16", host_kv_bytes=0, prefill_wait_lag=0, impls=None, kv_dtype="bf16",
                 comp_dtype="bf16", gdn_ssm_dtype="fp32"):
        self.layers, self.tp, self.ep, self.world = tuple(layers), tp, ep, world or tp
        self.dp_mode, self.mtp_k, self.load_mtp = dp_mode, mtp_k, load_mtp
        self.tp_collective, self.moe_dispatch, self.moe_a2a_cf = tp_collective, moe_dispatch, moe_a2a_cf
        self.granularity, self.decode_granularity, self.pad_token = granularity, decode_granularity, pad_token
        self.prefill_buckets = tuple(sorted(prefill_buckets))
        self.decode_buckets = tuple(sorted(decode_buckets))
        self.context_buckets = tuple(sorted(context_buckets))
        self.num_slots, self.num_blocks, self.kv_shards = num_slots, num_blocks, kv_shards
        self.snapshot_bank, self.sample_k = snapshot_bank, sample_k
        self.model_dir, self.ple_table, self.gdn_conv_dtype = model_dir, ple_table, gdn_conv_dtype
        self.host_kv_bytes, self.prefill_wait_lag = host_kv_bytes, prefill_wait_lag
        self.impls = dict(impls or {})  # AGENTX_2CHIP's engine_kwargs pass its kernel set (the service never reads it)
        # the cache dtypes AgentXFP8Profile.engine_kwargs pass (EngineConfig's defaults; the service never reads them)
        self.kv_dtype, self.comp_dtype, self.gdn_ssm_dtype = kv_dtype, comp_dtype, gdn_ssm_dtype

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
        return dict(model_dir=self.model_dir, layers=self.layers, tp=self.tp, ep=self.ep, world=self.world,
                    dp_mode=self.dp_mode, mtp_k=self.mtp_k, load_mtp=self.load_mtp, tp_collective=self.tp_collective,
                    moe_dispatch=self.moe_dispatch, moe_a2a_cf=self.moe_a2a_cf, exec_barrier=False,
                    granularity=self.granularity, decode_granularity=self.decode_granularity,
                    impls=dict(self.impls), prefill_buckets=self.prefill_buckets,
                    decode_buckets=self.decode_buckets, context_buckets=self.context_buckets,
                    num_slots=self.num_slots, num_blocks=self.num_blocks, pad_token=self.pad_token,
                    kv_shards=self.kv_shards, snapshot_bank=self.snapshot_bank, sample_k=self.sample_k,
                    ple_table=self.ple_table, gdn_conv_dtype=self.gdn_conv_dtype,
                    host_kv_bytes=self.host_kv_bytes, prefill_wait_lag=self.prefill_wait_lag)


def fake_alloc(group: int = 0, **cfg) -> Alloc:
    """One DP group's real allocator over a FakeConfig(**cfg)."""
    return Alloc(FakeConfig(**cfg), TEXT_CFG, group)


class FakePlaneStager:
    """host_kv.RestoreStager (plan 87's host-plane worker) over deferred fake fills: a host-plane worker stages each
    fill (stage_s of sleep: the gather / decode / H2D), a piece applies the fills the worker finished, in
    order, never waiting for it; drain(upto) waits (the launch thread's scatter launches) for the fills up to fill
    `upto` (plan 87 multi-step: the rest go on in the next step). A failing stage (fail_at: the restore index) raises
    on the worker, and the launch thread's next piece / drain raises HostPlaneError."""

    added_by = None  # plan 111: the per-group tally ({} on a group-local stager: FakeEngine.stager_local)

    def __init__(self, stage_s=0.0, fail_at=None):
        from merlin.serving.qwen3_8_flash_next.neuron.engine.host_plane import HostPlane

        self.stage_s, self.fail_at = stage_s, fail_at
        self.plane = HostPlane(name="fake-host-plane")
        self.staging = []
        self.added = self.issued = 0
        self.carried = 0  # fills still staged at a step boundary (multi-step restores)
        self.stats = dict(restores=0, slices=0, steps=0, pieces=0, slices_late=0, ready_wait_s=0.0,
                          worker_busy_s=0.0)

    @property
    def pending(self):
        return bool(self.staging)

    @staticmethod
    def _stage(fn, stage_s, fail):
        if stage_s:
            time.sleep(stage_s)
        if fail:
            raise RuntimeError("fake restore stage failed")
        return fn

    def add(self, fn, group=None):
        k = self.stats["restores"]
        self.staging.append(self.plane.submit(self._stage, fn, self.stage_s, k == self.fail_at, name=f"fake {k}"))
        self.stats["restores"] += 1
        self.added += 1
        if self.added_by is not None:
            self.added_by[group] = self.added

    def new_step(self):
        self.carried += len(self.staging)
        self.stats["steps"] += 1

    def tick(self):
        self.stats["pieces"] += 1

    def piece(self, paced=True):
        self.plane.check()
        while self.staging and (self.staging[0].done or not paced):
            job = self.staging.pop(0)
            t = time.perf_counter()
            fn = self.plane.result(job)
            if not paced:
                self.stats["ready_wait_s"] += time.perf_counter() - t
                self.stats["slices_late"] += 1
            fn()
            self.stats["slices"] += 1
            self.issued += 1
            if not paced:
                break
        self.stats["worker_busy_s"] = self.plane.stats["busy_s"]
        return self.pending

    def drain(self, upto=None, deadline=None):
        """RestoreStager.drain: deadline (plan 173, a time.perf_counter() time): the finished fills at once, then waits
        for the worker no longer than that; False when a fill up to `upto` is still staged then."""
        while self.staging and (upto is None or self.issued < upto):
            if deadline is not None and not self.plane.wait_until(self.staging[0], deadline):
                self.stats["drain_capped"] = self.stats.get("drain_capped", 0) + 1
                return False
            self.piece(paced=False)
        return True

    def close(self):
        self.plane.close()


class FakeEngine:
    def __init__(self, ecfg, rank, world, device=None, group=None, log=print, *, n_groups=None, step_s=0.0,
                 call_log=None, warmup_s=0.0, crash=None, warm_fail=False, grid=None):
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.n_groups = n_groups or ecfg.dp
        self.own = rank * self.n_groups // max(world, 1)
        self.allocs = [Alloc(ecfg, TEXT_CFG, g) for g in range(self.n_groups)]
        self.snapshots = [dict() for _ in range(self.n_groups)]  # handle -> (key, depth, blocks, ngram_ctx)
        self.forwards: list = []
        self.launches = 0
        self.stats = {"drafted": 0, "accepted": 0, "verify_rows": 0}
        self.weight_bytes = 0
        self.pool_bytes = 0
        self.step_s, self.warmup_s, self.crash, self.warm_fail = step_s, warmup_s, crash, warm_fail
        self.grid = grid  # profile Grid: every step shape must be a warmed one
        self.calls: list = []
        self.call_log = call_log
        self.n_forwards = 0
        self.resets = 0
        self.copies = 0
        self.bank_copies = 0  # slot -> bank (snapshots, moves) and bank -> slot (restores) copies of the own group
        self.kv = [dict() for _ in range(self.n_groups)]  # global block -> bits of what it holds
        # host tier: per group hb -> (shard, bits), hs -> snapshot tuple, units per shard
        hb_ = getattr(ecfg, "host_kv_bytes", 0)
        self.host_cap = hb_ // UNIT_BYTES if hb_ else 0
        self.state_units = -(-SLOT_BYTES // UNIT_BYTES)
        self.host_blocks = [dict() for _ in range(self.n_groups)]
        self.host_states = [dict() for _ in range(self.n_groups)]
        self.host_units = [[0] * ecfg.kv_shards for _ in range(self.n_groups)]
        self.host_peak = 0
        self.host_restores = 0
        self.census_out: list = []  # plan 99: finished census comparisons (group, sid, blocks, equal, differing)
        # plans 126 / 172 (the spill carry, a P/D prefill pool's spill_carry): this rank's queued spill copies (its
        # own group's, as HostKV's): seq -> [seq, group, [(gb, hb)]], indexed by (group, gb) and (group, hb); a write
        # to a queued block, or a read of a queued host block, before its launch is a fence violation (counted, then
        # AssertionError)
        self._dq: dict = {}
        self._dq_gb: dict = {}
        self._dq_hb: dict = {}
        self._dq_seq = 0
        self.spill_defer_on = False
        self.spill_room = None  # queued copies a pump call may launch at most (None: its max_n): a full in-flight cap
        self.defer_stats = dict(chunks=0, blocks=0, pumped=0, fenced_w=0, fenced_r=0, ended=0, cancelled_blocks=0,
                                valve=0, launch_s=0.0, yielded=0)
        self.carry_yield = False  # plan 172's yield (the fake copies at once: its pumped and valve launches counted)
        self.defer_violations = 0
        # plan 172 (carry): the queued copies' blocks (this fake holds every shard: global blocks), the step clock and
        # each queued copy's decision step (seq -> step), the launches' ages, the chunks carried past their step
        self._dq_step = 0
        self._dq_at: dict = {}
        self.carry_ages: list = []
        self.carry_counts = dict(carried=0, steps=0, queued_blocks_max=0)

    # ---- bookkeeping
    def _alloc_state(self):
        return [[len(a.free_slots), sum(a.free_counts()), len(a.requests), len(a.free_bank)] for a in self.allocs]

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

    def _kv_write(self, r, a: int, b: int, digest: int):
        """Positions [a, b) of r were computed: advance its lineage and rewrite the bits of the blocks touched."""
        r.lin = bits(r.lin, a, b, digest)
        kv = self.kv[r.group]
        for j in range(a // BLOCK, -(-b // BLOCK)):
            gb = r.blocks[j]
            if self._dq_gb:
                self._dq_check_write(r.group, gb)
            kv[gb] = bits(kv.get(gb, 0) if BLOCK * j < a else 0, r.lin, j)

    def _sig(self, group, blocks):
        kv = self.kv[group]
        return [kv.get(b) for b in blocks]

    # ---- requests
    def new_request(self, group=0, rid=None, prefix=None):
        al = self.allocs[group]
        if prefix is not None:
            snap = self.snapshots[group].get(prefix.slot)
            assert snap is not None, f"restore from handle {prefix.slot} that holds no snapshot"
            key, depth, blocks, ctx, lin, kvsig = snap
            assert prefix.depth == depth, (prefix.depth, depth)
            assert list(prefix.blocks) == blocks[: depth // BLOCK], "prefix blocks differ from the snapshot's"
            assert list(prefix.ngram_ctx) == ctx, "n-gram context differs from the snapshot's"
            assert self._sig(group, prefix.blocks) == kvsig, "a shared block no longer holds the snapshot's bits"
        r = al.new_request(rid, prefix)
        r.key = prompt_key([]) if prefix is None else self.snapshots[group][prefix.slot][0]
        r.lin = bits(0x1234) if prefix is None else self.snapshots[group][prefix.slot][4]
        r.n_emitted, r.follow, r.prompt_done, r.sampled = 0, None, False, False
        if group == self.own:
            self.launches += 1
            if prefix is None:
                self.resets += 1
            elif al.is_bank(prefix.slot):
                self.bank_copies += 1
            else:
                self.copies += 1
        self._record(dict(op="new", group=group, rid=r.rid, slots=list(r.slots), depth=r.seq_len,
                          src_slot=None if prefix is None else prefix.slot))
        return r

    def release(self, r):
        self.allocs[r.group].release(r)
        self._record(dict(op="release", group=r.group, rid=r.rid))

    def snapshot(self, r, bank=False):
        al = self.allocs[r.group]
        slot = al.alloc_bank() if bank else al.alloc_slot()
        assert r.seq_len % BLOCK == 0, r.seq_len
        blocks = list(r.blocks[: r.seq_len // BLOCK])
        self.snapshots[r.group][slot] = (r.key, r.seq_len, blocks, list(r.ngram_ctx), r.lin,
                                         self._sig(r.group, blocks))
        if r.group == self.own:
            self.launches += 1
            self.bank_copies += bank
            self.copies += not bank
        self._record(dict(op="snapshot", group=r.group, rid=r.rid, slot=slot, depth=r.seq_len, bank=bool(bank)))
        return slot

    def move_to_bank(self, group, slot):
        al = self.allocs[group]
        assert not al.is_bank(slot) and slot in self.snapshots[group], slot
        handle = al.alloc_bank()
        self.snapshots[group][handle] = self.snapshots[group].pop(slot)
        al.free_slot(slot)
        if group == self.own:
            self.launches += 1
            self.bank_copies += 1
        self._record(dict(op="move_to_bank", group=group, slot=slot, handle=handle))
        return handle

    def free_slot(self, group, slot):
        assert slot in self.snapshots[group], f"free of handle {slot} that holds no snapshot"
        del self.snapshots[group][slot]
        self.allocs[group].free_slot(slot)
        self._record(dict(op="free_slot", group=group, slot=slot))

    # ---- steps
    def prefill_step(self, items, follow=None, T=None, C=None, trace=False, sampling=None):
        assert len(items) == self.n_groups and not trace
        follow = follow or [None] * self.n_groups
        sampling = sampling or [None] * self.n_groups
        lens = [len(it[1]) for it in items if it is not None]
        T = T or pick_bucket(self.ecfg.prefill_buckets, max(lens))
        C = C or pick_bucket(self.ecfg.context_buckets, max(it[0].seq_len + len(it[1]) for it in items if it is not None))
        if self.grid is not None:
            assert (T, C) in self.grid.prefill, f"prefill shape T={T} C={C} is not warmed"
        for g, it in enumerate(items):
            if it is not None:
                r, chunk = it
                assert r.group == g and chunk and not r.prompt_done, (g, r.rid)
                assert r.follow is None or chunk[0] == r.follow, "chunk does not continue the previous follow token"
                al = self.allocs[r.group]
                al.ensure_blocks(r, r.seq_len + len(chunk))
                al.assert_writable(r, r.seq_len, r.seq_len + len(chunk))
        if self.step_s:
            time.sleep(self.step_s)
        nxt = []
        for g, it in enumerate(items):
            if it is None:
                nxt.append(None)
                continue
            r, chunk = it
            r.key = prompt_key(chunk, r.key)
            self._kv_write(r, r.seq_len, r.seq_len + len(chunk), prompt_key(chunk))
            r.seq_len += len(chunk)
            r.ngram_ctx = (r.ngram_ctx + list(chunk))[-(NGRAM_SIZE - 1):]
            r.follow = follow[g]
            if follow[g] is None:
                r.prompt_done = True
                r.n_emitted = 1
                r.sampled = bool(sampling[g] is not None and sampling[g][0] > 0)
                r.next_tok = fake_token(r.key ^ (SAMPLE_SALT if r.sampled else 0), 0)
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
        row = dict(op="prefill", T=T, C=C, follow=list(follow),
                   items=[None if it is None else [it[0].rid, len(it[1]), it[1][0], it[1][-1]] for it in items],
                   out=nxt)
        if any(s is not None for s in sampling):
            row["sampling"] = [None if s is None else list(s) for s in sampling]
        self._record(row)
        return nxt, drafts

    def decode_step(self, batches, B=None, C=None, trace=False, sampling=None):
        assert len(batches) == self.n_groups and not trace
        k = self.ecfg.mtp_k
        L = k + 1
        B = B or pick_bucket(self.ecfg.decode_buckets, max(len(b) for b in batches))
        C = C or pick_bucket(self.ecfg.context_buckets, max(r.seq_len + L for b in batches for r in b))
        if self.grid is not None:
            assert (B, C) in self.grid.decode, f"decode shape B={B} C={C} is not warmed"
        for g, b in enumerate(batches):
            for r in b:
                assert r.group == g and r.prompt_done, (g, r.rid)
                assert len(r.drafts) == k
                al = self.allocs[r.group]
                al.ensure_blocks(r, r.seq_len + L)
                al.assert_writable(r, r.seq_len, r.seq_len + L)
        if self.step_s:
            time.sleep(self.step_s)
        out = []
        for reqs in batches:
            og = []
            for r in reqs:
                i = r.n_emitted
                key = r.key ^ (SAMPLE_SALT if r.sampled else 0)
                toks = [fake_token(key, i)]
                if k and fake_accept(r.key, i):
                    toks.append(fake_token(key, i + 1))
                j = len(toks) - 1
                self._kv_write(r, r.seq_len, r.seq_len + 1 + j, prompt_key([r.next_tok] + toks[:j]))
                r.ngram_ctx = (r.ngram_ctx + [r.next_tok] + toks[:j])[-(NGRAM_SIZE - 1):]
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
        row = dict(op="decode", B=B, C=C, batches=[[r.rid for r in b] for b in batches], out=out)
        if sampling is not None:
            row["sampling"] = [[list(x) if x else None for x in s] for s in sampling]
        self._record(row)
        return out

    def warmup(self, shapes, log=None, compile_only=False):
        log = log or self.log
        if self.crash and self.crash.get("phase") == "warmup":
            os._exit(5)
        for sh in shapes:
            phase, n, C = sh[:3]
            msg = "ok"
            if self.warm_fail and phase == "decode" and n == max(self.ecfg.decode_buckets):
                msg = "FAILED (injected)"
            log(f"[rank {self.rank}] warm {phase} n={n} C={C} L={self.ecfg.mtp_k + 1} {msg} (0s)")
        if self.warmup_s:
            time.sleep(self.warmup_s)
        self.forwards.clear()

    # ---- host tier
    def host_layout(self):
        if not self.host_cap:
            return None
        return dict(unit_bytes=UNIT_BYTES, state_bytes=SLOT_BYTES, state_units=self.state_units,
                    cap_units=self.host_cap, chunk=HOST_CHUNK, shards=self.ecfg.kv_shards)

    def host_set_cap(self, units):
        """Engine.host_set_cap: the scheduler dropped host entries down to the cap first (asserted for every group)."""
        assert all(u <= units for us in self.host_units for u in us), (self.host_units, units)
        self.host_cap = int(units)
        self._record(dict(op="host_set_cap", units=int(units)))

    def _host_check(self, group):
        units = self.host_units[group]
        assert all(u <= self.host_cap for u in units), f"host tier over budget: {units} > {self.host_cap}"
        self.host_peak = max(self.host_peak, max(units))

    def host_spill(self, group, pairs, state=None, defer=False):
        S = self.ecfg.kv_shards
        hbk, hst, units = self.host_blocks[group], self.host_states[group], self.host_units[group]
        q = defer and self.spill_defer_on and group == self.own  # plan 126: this rank's copies queue
        for gb, hb in pairs:
            assert hb not in hbk and gb in self.kv[group], (hb, gb)
            assert self.allocs[group].refcount(gb) >= 1, f"spill of free block {gb}"
            if q:
                hbk[hb] = (gb % S, None)  # the bits at its launch
            else:
                self._host_copy(group, gb, hb)
            units[gb % S] += 1
        if q and pairs:
            self._dq_add(group, pairs)
        if state is not None:
            handle, hs = state
            assert hs not in hst and handle in self.snapshots[group], (hs, handle)
            hst[hs] = self.snapshots[group][handle]
            for s in range(S):
                units[s] += self.state_units
        self._host_check(group)
        if group == self.own:
            self.launches += 1
        self._record(dict(op="host_spill", group=group, pairs=[list(p) for p in pairs],
                          state=None if state is None else list(state)))

    def _host_copy(self, group, gb, hb):
        """A spill copy of block gb into host block hb (pd_fake_engine's P/D fake also copies its per-position
        values)."""
        self.host_blocks[group][hb] = (gb % self.ecfg.kv_shards, self.kv[group][gb])

    def host_free(self, group, hbs, hss):
        hbk, hst, units = self.host_blocks[group], self.host_states[group], self.host_units[group]
        if self._dq_hb:
            self._dq_cancel(group, hbs)
        for hb in hbs:
            s, _ = hbk.pop(hb)
            units[s] -= 1
        for hs in hss:
            del hst[hs]
            for s in range(len(units)):
                units[s] -= self.state_units
        assert all(u >= 0 for u in units), units
        self._record(dict(op="host_free", group=group, hbs=list(hbs), hss=list(hss)))

    def host_census_compare(self, group, sid, pairs):
        """Engine.host_census_compare (plan 99): the own group's sampled duplicate blocks against their twins, here
        their lineage bits (every shard: the fake holds them all), done at once; differing "bytes" = differing
        blocks."""
        if group != self.own:
            return
        hbk = self.host_blocks[group]
        if self._dq_hb:  # HostKV.census_compare's read fence
            self._dq_fence_hb(group, [x for p in pairs for x in p])
        got = [(hbk[a][1], hbk[b][1]) for a, b in pairs if a in hbk and b in hbk]
        eq = sum(x == y for x, y in got)
        self.census_out.append((group, sid, len(got), eq, len(got) - eq))
        self._record(dict(op="host_census_compare", group=group, sid=sid, pairs=[list(p) for p in pairs]))

    def host_census_drain(self):
        out = list(self.census_out)
        self.census_out.clear()
        return out

    def host_stager(self):
        """Engine.host_stager: with FLASHNEXT_PD_ASYNC_RESTORE=1 and a host tier, new_request_host defers its block
        copies to FakePlaneStager's worker: a window that read the blocks before them would read other bits."""
        if os.environ.get("FLASHNEXT_PD_ASYNC_RESTORE") != "1" or not self.host_cap:
            return None
        if getattr(self, "stager", None) is None:
            self.stager = FakePlaneStager(stage_s=self.restore_stage_s)
            if self.stager_local:
                self.stager.added_by = {}
        return self.stager

    restore_stage_s = 0.0  # FakePlaneStager's per-fill worker time (tests of the drain's wait set it)
    # plan 111: the stager queues only this rank's own group's fills (with the per-group tally), as an engine's
    # split-layout RestoreStager does; the other groups' fills (the fake holds every group's KV) are done at admission
    stager_local = False

    def new_request_host(self, group, rid, prefix):
        S = self.ecfg.kv_shards
        al = self.allocs[group]
        key, depth, _, ctx, lin, kvsig = self.host_states[group][prefix.hs]
        assert prefix.depth == depth and depth % BLOCK == 0 and len(prefix.hbs) == depth // BLOCK, (prefix.depth, depth)
        assert list(prefix.ngram_ctx) == ctx, "n-gram context differs from the spilled state's"
        r = al.new_request(rid)
        al.ensure_blocks(r, depth)
        kv, hbk = self.kv[group], self.host_blocks[group]
        blocks = list(r.blocks[: depth // BLOCK])
        if self._dq_hb:  # plan 126: RestoreStager.add's read fence, and the targets' write fence (their bits go now)
            self._dq_fence_hb(group, prefix.hbs)
            self._dq_fence_gb(group, blocks)
        pairs = [(hbk[hb], gb, j) for j, (hb, gb) in enumerate(zip(prefix.hbs, r.blocks))]  # read the host now

        def fill():
            for (shard, b), gb, j in pairs:
                assert shard == gb % S == j % S, (shard, gb, j)
                kv[gb] = b
            assert self._sig(group, blocks) == kvsig, \
                "restored KV bits differ from the ones the restored state was computed with (lineage mix-up)"

        stager = getattr(self, "stager", None)
        if stager is not None and (not self.stager_local or group == self.own):
            for gb in blocks:  # until the pieces run, the fresh blocks hold no bits
                kv.pop(gb, None)
            stager.add(fill, group=group)
        else:
            fill()
        r.seq_len = depth
        r.ngram_ctx = ([EOS_ID] * (NGRAM_SIZE - 1) + list(ctx))[-(NGRAM_SIZE - 1):]
        r.key, r.lin = key, lin
        r.n_emitted, r.follow, r.prompt_done, r.sampled = 0, None, False, False
        self.host_restores += 1
        if group == self.own:
            self.launches += 1
        self._record(dict(op="new_host", group=group, rid=r.rid, slots=list(r.slots), depth=depth, hs=prefix.hs,
                          hbs=list(prefix.hbs)))
        return r

    def warm_host(self):
        self._record(dict(op="warm_host", on=bool(self.host_cap)))

    # ---- plans 126 / 172: queued spill copies (Engine.host_spill_* over host_kv.HostKV's queue, fences and carry)
    def _dq_add(self, group, pairs):
        for i in range(0, len(pairs), HOST_CHUNK):
            self._dq_seq += 1
            rec = [self._dq_seq, group, [tuple(p) for p in pairs[i:i + HOST_CHUNK]]]
            self._dq[rec[0]] = rec
            self._dq_at[rec[0]] = self._dq_step
            for gb, hb in rec[2]:
                self._dq_gb.setdefault((group, gb), set()).add(rec[0])
                self._dq_hb[(group, hb)] = rec[0]
            self.defer_stats["chunks"] += 1
            self.defer_stats["blocks"] += len(rec[2])
        cc = self.carry_counts
        cc["queued_blocks_max"] = max(cc["queued_blocks_max"], self.host_spill_queued_blocks())

    def _dq_launch(self, seq, why):
        t_in = time.perf_counter()
        rec = self._dq.pop(seq)
        age = self._dq_step - self._dq_at.pop(seq)
        self.carry_ages.append(age)
        self.carry_counts["carried"] += age > 0
        g = rec[1]
        for gb, hb in rec[2]:
            ss = self._dq_gb[(g, gb)]
            ss.discard(seq)
            if not ss:
                del self._dq_gb[(g, gb)]
            del self._dq_hb[(g, hb)]
            self._host_copy(g, gb, hb)
        self.defer_stats[why] += 1
        self.defer_stats["yielded"] += self.carry_yield and why in ("pumped", "valve")
        self.defer_stats["launch_s"] += time.perf_counter() - t_in  # plan 172: the launch thread's wall

    def _dq_fence_gb(self, group, gbs):
        seqs = set()
        for gb in gbs:
            seqs |= self._dq_gb.get((group, gb), set())
        for seq in sorted(seqs):
            self._dq_launch(seq, "fenced_w")

    def _dq_fence_hb(self, group, hbs):
        seqs = {self._dq_hb[(group, hb)] for hb in hbs if (group, hb) in self._dq_hb}
        for seq in sorted(seqs):
            self._dq_launch(seq, "fenced_r")

    def _dq_cancel(self, group, hbs):
        for hb in hbs:
            seq = self._dq_hb.pop((group, hb), None)
            if seq is None:
                continue
            rec = self._dq[seq]
            i = next(i for i, p in enumerate(rec[2]) if p[1] == hb)
            gb, _ = rec[2].pop(i)
            ss = self._dq_gb[(group, gb)]
            ss.discard(seq)
            if not ss:
                del self._dq_gb[(group, gb)]
            if not rec[2]:
                del self._dq[seq]
                del self._dq_at[seq]
            self.defer_stats["cancelled_blocks"] += 1

    def _dq_check_write(self, group, gb):
        if (group, gb) in self._dq_gb:
            self.defer_violations += 1
            raise AssertionError(f"plan 126 fence violation: block {gb} of group {group} written before its queued "
                                 f"spill copy launched")

    def host_spill_deferrable(self):
        return bool(self.host_cap)

    def host_spill_defer(self, on):
        self.spill_defer_on = bool(on)

    def host_spill_queued(self):
        return len(self._dq)

    def host_spill_fence_write(self, group, blocks):
        if group == self.own and self._dq:
            self._dq_fence_gb(group, blocks)

    def host_spill_drain(self):
        for seq in list(self._dq):
            self._dq_launch(seq, "ended")

    def host_spill_defer_stats(self):
        return dict(self.defer_stats, queued=len(self._dq), violations=self.defer_violations)

    # ---- plan 172 (carry): the fake's queue in its blocks (every shard's: the fake holds them all)
    def host_spill_carry(self, max_n):
        n = max_n if self.spill_room is None else min(max_n, self.spill_room)
        b = 0
        for seq in list(self._dq)[:n]:
            b += len(self._dq[seq][2])
            self._dq_launch(seq, "pumped")
        return b

    def host_spill_queued_blocks(self):
        return sum(len(rec[2]) for rec in self._dq.values())

    def host_spill_carry_step(self):
        self._dq_step += 1
        self.carry_counts["steps"] += 1

    def host_spill_valve(self, keep):
        n = 0
        while self._dq and self.host_spill_queued_blocks() > keep:
            self._dq_launch(next(iter(self._dq)), "valve")
            n += 1
        return n

    def host_spill_launch_s(self):
        return float(self.defer_stats.get("launch_s", 0.0))

    def host_spill_yield(self, on):
        self.carry_yield = bool(on)

    def host_spill_carry_stats(self):
        a = sorted(self.carry_ages)
        return dict(self.carry_counts, queued=len(self._dq), queued_blocks=self.host_spill_queued_blocks(),
                    launches=len(a), age_max=a[-1] if a else None, age_p99=a[int(0.99 * (len(a) - 1))] if a else None)

    def warm_copy(self):
        self.launches += 4 if self.allocs[0].bank else 2
        self._record(dict(op="warm_copy", bank=self.allocs[0].bank))

    def kv_layout(self):
        S, nb, bank = self.ecfg.kv_shards, self.ecfg.num_blocks, self.ecfg.snapshot_bank
        return dict(kv_shards=S, block_size=BLOCK, num_blocks=nb, kv_blocks_per_group=(nb - 1) * S,
                    kv_tokens_per_group=(nb - 1) * S * BLOCK, num_slots=self.ecfg.num_slots,
                    sample_k=self.ecfg.sample_k, snapshot_bank=bank, snapshot_bank_bytes=bank * SLOT_BYTES,
                    state_slot_bytes=SLOT_BYTES)
