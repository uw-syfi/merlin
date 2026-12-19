"""Per-request state: GDN conv/ssm pool slots, QSA paged KV + indexer cache, PLE conv state + n-gram context.

Device pools (per rank, per layer):
  GDN   conv [S, C_rank, 3] bf16 or fp32 (gdn_conv_dtype), ssm [S, HV_rank, 128, 128] fp32 (ops/gdn.py)
        G1 (gdn_decode "g1"): + window [S, 3 + L, C_rank], pend [S, 2 128 PW] fp32 (engine/decode_pd.py)
  PLE   conv [S, 9, HC*H] bf16 token-major (ops/ple.py ple_short_conv)
  QSA   k/v [NB, 32, Hkv_rank, 256], raw-key ring [NB, R, 128], comp [NB, 8, 128] (ops/qsa.py new_cache)
Slot 0 is the scratch slot (padded decode rows read/write it); block 0 is the NULL block; with EngineConfig.kv_sink
(sharded cache) local block 1 is the SINK: every discarded write goes there and it is never allocated.
Every slot index is shared by all GDN layers and the PLE layer of one request.
Host bookkeeping: `Request` (seq_len, slot, blocks, n-gram context, token history).

Sharded QSA cache (EngineConfig.kv_shards = S > 1, ops/qsa_sharded.py): every rank's pools hold num_blocks LOCAL
blocks (block 0 = NULL); a DP group's KV capacity is (num_blocks - 1) * S blocks of 32 tokens. Global block id
gb = S * local + shard; logical block j of a request must live on shard j % S (blocks[j] % S == j % S). The host
allocator keeps one free list per shard and a refcount per allocated global block: a block is shared by every
request and prefix-cache entry that references it (incref / decref); it is writable only while its refcount is 1
(`assert_writable`). With S = 1 (unsharded) global ids are local ids and the behaviour is the seed's.
No QSA pool is allocated for the MTP layer when mtp_k == 0 and pd_mtp is off (the MTP stages are never built then).

Snapshot bank (EngineConfig.snapshot_bank = B > 0): B prefix-snapshot entries per rank in separate device tensors,
one per GDN conv/ssm and PLE conv pool, each entry laid out like one slot ([B, ...] instead of [num_slots, ...]).
No forward region reads them (the forward programs and every pool shape they see are unchanged); only the
slot -> bank and bank -> slot copy regions (engine.py) do. State handles: slots are 1 .. num_slots - 1 (0 = scratch),
bank entries are num_slots .. num_slots + B - 1 (`Alloc.is_bank`); a prefix-cache entry stores either kind.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd
from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import ple as ple_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as qsa_fpd

BLOCK = qsa_ops.BLOCK_SIZE


@dataclass
class Request:
    rid: int
    slot: int                     # current state slot (GDN conv/ssm + PLE conv of every layer)
    seq_len: int = 0              # tokens processed by the target (KV / state written)
    blocks: list = field(default_factory=list)
    ngram_ctx: list = field(default_factory=list)  # last ngram_size-1 tokens (EOS-padded)
    tokens: list = field(default_factory=list)
    slots: list = field(default_factory=list)  # MTP: k+1 candidate slots (verify writes the state after token j
                                               # to slots[j]; the slot of the last accepted token becomes `slot`)
    drafts: list = field(default_factory=list)  # MTP draft tokens for the next verify step
    group: int = 0                # attention-DP group
    next_tok: int | None = None   # pending input token (last emitted, not yet processed)
    g1_acc: int = 0               # G1 (gdn_decode "g1"): tokens the previous verify step committed (0: fresh)
    comp_slot: int = 0            # F3: active decode comp_slot id (0 = pad/unused, 1..S_COMP-1 = active/staged)
    n_drafted: int = 0            # cumulative MTP drafts offered across verify steps
    n_accepted: int = 0           # cumulative MTP drafts accepted across verify steps


class Alloc:
    """Host-side allocator of one attention-DP group (slots, KV blocks, requests). Every rank keeps one per group
    (the SPMD scheduler is replicated, so all ranks make identical allocations); only the own group's pools exist
    on a rank's device."""

    def __init__(self, ecfg, cfg, group: int = 0):
        self.ecfg, self.cfg, self.group = ecfg, cfg, group
        self.shards = ecfg.kv_shards
        self.free_slots = list(range(1, ecfg.num_slots))
        self.comp_slots = qsa_fpd.comp_slot_count(ecfg) if qsa_fpd.comp_slot_enabled(ecfg) else 0
        self.free_comp_slots = list(range(1, self.comp_slots))  # F3: slot 0 = pad/dummy; freed on release()
        self.bank = ecfg.snapshot_bank
        self.free_bank = list(range(ecfg.num_slots, ecfg.num_slots + self.bank))  # bank entry handles
        # local ids per shard: block 0 = NULL, and with kv_sink block 1 = SINK (qsa_sharded.SINK_BLOCK), never allocated
        self.first_block = 2 if getattr(ecfg, "kv_sink", False) else 1
        self._free = [deque(range(self.first_block, ecfg.num_blocks)) for _ in range(self.shards)]
        self.refs: dict[int, int] = {}  # global block id -> refcount (allocated blocks only)
        self.requests: dict[int, Request] = {}
        self._next = 0
        # prefix-cache counters (service/prefix_cache.py): the blocks the group's trie holds a reference on
        # (trie_hold / trie_release) and, per shard, how many of them only the trie holds (refcount 1), kept on every
        # refcount transition so the trie's reclaimable() needs no node scan; sole_version changes with `sole`
        self.trie_held: set[int] = set()
        self.sole = [0] * self.shards
        self.sole_version = 0
        self.counted_trie = None  # the PrefixCache these counters belong to (one per allocator)

    # ---- blocks
    @property
    def free_blocks(self) -> list[int]:
        """Free global block ids, interleaved over the shards (free_blocks[j] % shards == j % shards), so the first
        n entries are a valid block list for logical blocks 0..n-1 (calibration / profiling borrow them)."""
        S = self.shards
        if S == 1:
            return list(self._free[0])
        n = min(len(f) for f in self._free)
        cols = [list(f)[:n] for f in self._free]
        return [cols[s][i] * S + s for i in range(n) for s in range(S)]

    def free_counts(self) -> list[int]:
        return [len(f) for f in self._free]

    def blocks_needed(self, have_blocks: int, n_tokens: int) -> list[int]:
        """New blocks per shard to grow a block list of `have_blocks` entries to cover n_tokens tokens."""
        need = [0] * self.shards
        for j in range(have_blocks, -(-n_tokens // BLOCK)):
            need[j % self.shards] += 1
        return need

    def refcount(self, block: int) -> int:
        return self.refs.get(block, 0)

    def incref(self, blocks):
        refs, held = self.refs, self.trie_held
        for b in blocks:
            n = refs.get(b, 0)
            assert n >= 1, f"incref of unallocated block {b}"
            refs[b] = n + 1
            if n == 1 and b in held:  # a trie-only block gains a holder
                self.sole[b % self.shards] -= 1
                self.sole_version += 1

    def decref(self, blocks) -> list[int]:
        freed = []
        refs, held = self.refs, self.trie_held
        for b in blocks:
            n = refs[b] - 1
            if n:
                refs[b] = n
                if n == 1 and b in held:  # only the trie holds it now
                    self.sole[b % self.shards] += 1
                    self.sole_version += 1
            else:
                del refs[b]
                self._free[b % self.shards].append(b // self.shards)
                freed.append(b)
        return freed

    def trie_hold(self, blocks):
        """The prefix trie takes a reference on new node blocks (each on one node only). incref needs a held block
        (refcount >= 1: the inserting request's), so no block is the trie's alone here and `sole` is unchanged; it
        moves in incref / decref (a trie-held block's 1 <-> 2 transitions) and trie_release."""
        self.incref(blocks)
        for b in blocks:
            assert b not in self.trie_held, f"block {b} is already on a trie node"
            self.trie_held.add(b)

    def trie_release(self, blocks) -> list[int]:
        """The prefix trie drops pruned nodes' references (returns the blocks that went back to the free lists)."""
        for b in blocks:
            self.trie_held.remove(b)
            if self.refs[b] == 1:
                self.sole[b % self.shards] -= 1
                self.sole_version += 1
        return self.decref(blocks)

    def ensure_blocks(self, r: Request, n_tokens: int):
        need = -(-n_tokens // BLOCK)
        S = self.shards
        while len(r.blocks) < need:
            s = len(r.blocks) % S
            assert self._free[s], f"group {self.group}: KV shard {s} has no free block"
            b = self._free[s].popleft() * S + s
            self.refs[b] = 1
            r.blocks.append(b)

    def assert_writable(self, r: Request, start: int, end: int):
        """Owner-only writes: every block covering positions [start, end) is held by `r` alone (refcount 1)."""
        for j in range(start // BLOCK, -(-end // BLOCK)):
            if j >= len(r.blocks):
                break
            b = r.blocks[j]
            assert self.refs.get(b, 0) == 1, (
                f"write to shared block {b} (logical {j}, refcount {self.refs.get(b, 0)}) by request {r.rid}")

    def block_table(self, r: Request | None, ctx_bucket: int, shard: int = 0) -> list[int]:
        """Device block table of `r` for context bucket C: global ids (unsharded, C // 32 entries) or this shard's
        LOCAL ids (sharded, C // (32 * shards) entries); NULL padded."""
        S = self.shards
        bl = r.blocks if r is not None else []
        if S == 1:
            maxb = ctx_bucket // BLOCK
            bl = bl[:maxb]
            return bl + [qsa_ops.NULL_BLOCK] * (maxb - len(bl))
        out = []
        for j in range(shard, ctx_bucket // BLOCK, S):
            if j < len(bl):
                assert bl[j] % S == shard, (j, bl[j], shard)
                out.append(bl[j] // S)
            else:
                out.append(qsa_ops.NULL_BLOCK)
        return out

    # ---- slots / requests
    def alloc_slot(self) -> int:
        return self.free_slots.pop(0)

    def is_bank(self, handle: int) -> bool:
        """A state handle >= num_slots names snapshot-bank entry handle - num_slots."""
        return handle >= self.ecfg.num_slots

    def alloc_bank(self) -> int:
        return self.free_bank.pop(0)

    def free_slot(self, slot: int):
        """Return a state handle: a slot, or a bank entry (handle >= num_slots)."""
        if self.is_bank(slot):
            assert slot < self.ecfg.num_slots + self.bank and slot not in self.free_bank, slot
            self.free_bank.append(slot)
            return
        assert slot != 0 and slot not in self.free_slots, slot
        self.free_slots.append(slot)

    def new_request(self, rid: int | None = None, prefix=None) -> Request:
        n = self.ecfg.slots_per_request
        slots = [self.free_slots.pop(0) for _ in range(n)]
        comp_slot = 0
        if self.comp_slots > 0:
            assert self.free_comp_slots, f"group {self.group}: no free comp_slot (S_COMP={self.comp_slots})"
            comp_slot = self.free_comp_slots.pop(0)
        rid = self._next if rid is None else rid
        r = Request(rid, slots[0], ngram_ctx=[self.cfg.eos_token_id] * (self.cfg.ngram_size - 1), slots=slots,
                    comp_slot=comp_slot)
        r.group = self.group
        if prefix is not None:
            # 32-aligned: the shared blocks stay read-only and the raw-key ring (ops/qsa.py) starts a fresh group
            assert prefix.depth % BLOCK == 0 and len(prefix.blocks) == prefix.depth // BLOCK, prefix.depth
            r.blocks = list(prefix.blocks)
            self.incref(r.blocks)
            r.seq_len = prefix.depth
            k = self.cfg.ngram_size - 1
            r.ngram_ctx = ([self.cfg.eos_token_id] * k + list(prefix.ngram_ctx))[-k:]
        self._next += 1
        self.requests[r.rid] = r
        return r

    def release(self, r: Request):
        self.free_slots.extend(r.slots or [r.slot])
        if r.comp_slot:
            assert r.comp_slot not in self.free_comp_slots, r.comp_slot
            self.free_comp_slots.append(r.comp_slot)
            r.comp_slot = 0
        self.decref(r.blocks)
        r.blocks = []
        self.requests.pop(r.rid, None)

    # capacity (scheduler admission)
    def can_admit(self, n_tokens: int) -> bool:
        need = self.blocks_needed(0, n_tokens)
        return (len(self.free_slots) >= self.ecfg.slots_per_request
                and (self.comp_slots == 0 or len(self.free_comp_slots) >= 1)
                and all(len(f) >= n for f, n in zip(self._free, need)))

    def advance(self, r: Request, tokens: list[int]):
        n = len(tokens)
        r.seq_len += n
        r.tokens.extend(tokens)
        k = self.cfg.ngram_size - 1
        if k > 0:
            if n >= k:
                r.ngram_ctx = list(tokens[-k:])
            elif n > 0:
                ng = r.ngram_ctx
                if len(ng) >= k:
                    r.ngram_ctx = ng[n - k:] + list(tokens)
                else:
                    r.ngram_ctx = (ng + list(tokens))[-k:]
            else:
                r.ngram_ctx = r.ngram_ctx[-k:]
        else:
            r.ngram_ctx = (r.ngram_ctx + list(tokens))[-k:]


class StateManager:
    """Device pools of this rank (its attention-DP group's requests) + one host Alloc per group."""

    def __init__(self, ecfg, cfg, weights, device, n_groups: int = 1, own_group: int = 0):
        self.ecfg, self.cfg, self.device = ecfg, cfg, device
        self.pools: dict = {}
        tp = ecfg.tp
        layers = dict(weights["layers"])
        if "mtp" in weights and getattr(ecfg, "mtp_pool", ecfg.mtp):  # MTP off: its cache would never be used
            layers["mtp"] = weights["mtp"]
        for i, lw in layers.items():
            if lw["kind"] == "gdn":
                dims = gdn_ops.gdn_dims(cfg, tp)
                conv_dtype = torch.float32 if ecfg.gdn_conv_dtype == "fp32" else torch.bfloat16
                ssm_dtype = torch.bfloat16 if getattr(ecfg, "gdn_ssm_dtype", "fp32") == "bf16" else torch.float32
                conv, ssm = gdn_ops.new_state_pools(ecfg.num_slots, dims, device, conv_dtype, ssm_dtype=ssm_dtype)
                self.pools[f"gdn_conv.L{i}"] = conv
                self.pools[f"gdn_ssm.L{i}"] = ssm
                if decode_pd.uses_g1(ecfg):  # G1's window and pending record (engine/decode_pd.py); ssm is shared
                    win, pend = decode_pd.g1_new_pools(ecfg.num_slots, dims, ecfg.mtp_k + 1, device, conv_dtype)
                    self.pools[f"gdn_win.L{i}"] = win
                    self.pools[f"gdn_pend.L{i}"] = pend
            else:
                qw = lw["qsa"]
                kvh = (qw["k_proj"].shape[0] if "k_proj" in qw else qsa_ops.qkv_idx_splits(qw)[1]) // qsa_ops.HEAD_DIM
                kv_dt = torch.float8_e4m3fn if getattr(ecfg, "kv_dtype", "bf16") == "fp8" else torch.bfloat16
                comp_dt = torch.float8_e4m3fn if getattr(ecfg, "comp_dtype", "bf16") == "fp8" else torch.bfloat16
                qc = qsa_ops.new_cache(
                    ecfg.num_blocks, kvh, device, dtype=kv_dt, ring=qsa_ops.ring_width(ecfg.mtp_k),
                    comp_dtype=comp_dt)
                if qsa_fpd.comp_slot_enabled(ecfg):
                    # F3 decode-only slot-contiguous compressed-key slab (0 extra wire bytes; slot 0 = pad)
                    s_comp = qsa_fpd.comp_slot_count(ecfg)
                    max_nlb = max(ecfg.context_buckets) // (qsa_ops.BLOCK_SIZE * ecfg.kv_shards)
                    qc["comp_slot"] = torch.zeros(
                        s_comp, max_nlb, qsa_ops.BLOCK_SIZE // qsa_ops.RATIO, qsa_ops.IDX_DIM,
                        dtype=comp_dt, device=device)
                self.pools[f"qsa_cache.L{i}"] = qc
            if "ple" in lw:  # ple_window: + the previous verify's L conv inputs (decode_pd.ple_window_*)
                L = cfg.ple_conv_state_len + (ecfg.mtp_k + 1 if getattr(ecfg, "ple_window", False) else 0)
                ple_f = ple_ops.ple_tp_shard_factor(tp, cfg.hc_count, getattr(ecfg, "ple_tp_shard", False))
                self.pools[f"ple_conv.L{i}"] = torch.zeros(
                    ecfg.num_slots, L, (cfg.hc_count // ple_f) * cfg.hidden_size, dtype=torch.bfloat16, device=device)
        # snapshot bank: one [B, ...] tensor per state pool (never a forward-region input)
        nb = ecfg.snapshot_bank
        self.bank = {k: torch.zeros((nb,) + tuple(p.shape[1:]), dtype=p.dtype, device=device)
                     for k, p in self.pools.items() if k.startswith(("gdn_", "ple_"))} if nb else {}
        self.allocs = [Alloc(ecfg, cfg, g) for g in range(n_groups)]
        self.own = own_group

    def pool_bytes(self) -> int:
        n = 0
        for p in self.pools.values():
            for t in (p.values() if isinstance(p, dict) else [p]):
                n += t.numel() * t.element_size()
        return n

    def bank_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.bank.values())

    def slot_bytes(self) -> int:
        """Bytes of one state slot (= one bank entry) on this rank."""
        return sum(p[0].numel() * p.element_size() for k, p in self.pools.items() if k.startswith(("gdn_", "ple_")))

    def kv_pool_bytes(self) -> int:
        n = 0
        for k, p in self.pools.items():
            if k.startswith("qsa_cache."):
                n += sum(t.numel() * t.element_size() for t in p.values())
        return n

    # ---- single-group (slice / replicate) convenience API
    @property
    def free_blocks(self):
        return self.allocs[self.own].free_blocks

    @property
    def free_slots(self):
        return self.allocs[self.own].free_slots

    def alloc_of(self, r: Request | None) -> Alloc:
        return self.allocs[getattr(r, "group", self.own) if r is not None else self.own]

    def new_request(self, group: int | None = None, rid: int | None = None, prefix=None) -> Request:
        return self.allocs[self.own if group is None else group].new_request(rid, prefix)

    def release(self, r: Request):
        self.alloc_of(r).release(r)

    def ensure_blocks(self, r: Request, n_tokens: int):
        self.alloc_of(r).ensure_blocks(r, n_tokens)

    def block_table(self, r: Request | None, ctx_bucket: int) -> list[int]:
        return self.allocs[0].block_table(r, ctx_bucket)

    def advance(self, r: Request, tokens: list[int]):
        self.allocs[0].advance(r, tokens)


# ---- state copies (each compiled as one region by the engine; bit-exact row copies)
def copy_slot(pools: dict, src, dst):
    """Prefix snapshot / restore: every GDN conv/ssm and PLE conv pool row src -> dst (bit-exact copy)."""
    for p in pools.values():
        p[dst] = p[src]
    return dst + 0


def slot_to_bank(pools: dict, bank: dict, src, dst):
    """Prefix snapshot into the bank: every GDN conv/ssm and PLE conv pool row src -> bank entry dst (bit-exact)."""
    for k, p in pools.items():
        bank[k][dst] = p[src]
    return dst + 0


def bank_to_slot(bank: dict, pools: dict, src, dst):
    """Prefix restore from the bank: bank entry src -> every GDN conv/ssm and PLE conv pool row dst (bit-exact)."""
    for k, p in pools.items():
        p[dst] = bank[k][src]
    return dst + 0
