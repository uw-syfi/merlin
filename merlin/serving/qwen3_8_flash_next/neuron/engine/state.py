"""Per-request state: GDN conv/ssm pool slots, QSA paged KV + indexer cache, PLE conv state + n-gram context.

Device pools (per rank, per layer):
  GDN   conv [S, C_rank, 3] bf16, ssm [S, HV_rank, 128, 128] fp32       (ops/gdn.py new_state_pools)
  PLE   conv [S, 9, HC*H] bf16 token-major (ops/ple.py ple_short_conv)
  QSA   k/v [NB, 32, Hkv_rank, 256], raw [NB, 32, 128], comp [NB, 8, 128] (ops/qsa.py new_cache)
Slot 0 is the scratch slot (padded decode rows read/write it); block 0 is the NULL block.
Every slot index is shared by all GDN layers and the PLE layer of one request.
Host bookkeeping: `Request` (seq_len, slot, blocks, n-gram context, token history).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as gdn_ops
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as qsa_ops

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


class Alloc:
    """Host-side allocator of one attention-DP group (slots, KV blocks, requests). Every rank keeps one per group
    (the SPMD scheduler is replicated, so all ranks make identical allocations); only the own group's pools exist
    on a rank's device."""

    def __init__(self, ecfg, cfg, group: int = 0):
        self.ecfg, self.cfg, self.group = ecfg, cfg, group
        self.free_slots = list(range(1, ecfg.num_slots))
        self.free_blocks = list(range(1, ecfg.num_blocks))
        self.requests: dict[int, Request] = {}
        self._next = 0

    def new_request(self, rid: int | None = None) -> Request:
        n = self.ecfg.slots_per_request
        slots = [self.free_slots.pop(0) for _ in range(n)]
        rid = self._next if rid is None else rid
        r = Request(rid, slots[0], ngram_ctx=[self.cfg.eos_token_id] * (self.cfg.ngram_size - 1), slots=slots)
        r.group = self.group
        self._next += 1
        self.requests[r.rid] = r
        return r

    def release(self, r: Request):
        self.free_slots.extend(r.slots or [r.slot])
        self.free_blocks.extend(r.blocks)
        r.blocks = []
        self.requests.pop(r.rid, None)

    # capacity (scheduler admission)
    def can_admit(self, n_tokens: int) -> bool:
        return (len(self.free_slots) >= self.ecfg.slots_per_request
                and len(self.free_blocks) >= -(-n_tokens // BLOCK))

    def blocks_needed(self, r: Request, n_tokens: int) -> int:
        return max(0, -(-n_tokens // BLOCK) - len(r.blocks))

    def ensure_blocks(self, r: Request, n_tokens: int):
        need = -(-n_tokens // BLOCK)
        while len(r.blocks) < need:
            r.blocks.append(self.free_blocks.pop(0))

    def block_table(self, r: Request | None, ctx_bucket: int) -> list[int]:
        maxb = ctx_bucket // BLOCK
        bl = (r.blocks if r is not None else [])[:maxb]
        return bl + [qsa_ops.NULL_BLOCK] * (maxb - len(bl))

    def advance(self, r: Request, tokens: list[int]):
        r.seq_len += len(tokens)
        r.tokens.extend(tokens)
        k = self.cfg.ngram_size - 1
        r.ngram_ctx = (r.ngram_ctx + list(tokens))[-k:]


class StateManager:
    """Device pools of this rank (its attention-DP group's requests) + one host Alloc per group."""

    def __init__(self, ecfg, cfg, weights, device, n_groups: int = 1, own_group: int = 0):
        self.ecfg, self.cfg, self.device = ecfg, cfg, device
        self.pools: dict = {}
        tp = ecfg.tp
        layers = dict(weights["layers"])
        if "mtp" in weights:
            layers["mtp"] = weights["mtp"]
        for i, lw in layers.items():
            if lw["kind"] == "gdn":
                dims = gdn_ops.gdn_dims(cfg, tp)
                conv, ssm = gdn_ops.new_state_pools(ecfg.num_slots, dims, device)
                self.pools[f"gdn_conv.L{i}"] = conv
                self.pools[f"gdn_ssm.L{i}"] = ssm
            else:
                kvh = lw["qsa"]["k_proj"].shape[0] // qsa_ops.HEAD_DIM
                self.pools[f"qsa_cache.L{i}"] = qsa_ops.new_cache(ecfg.num_blocks, kvh, device)
            if "ple" in lw:
                L = cfg.ple_conv_state_len
                self.pools[f"ple_conv.L{i}"] = torch.zeros(
                    ecfg.num_slots, L, cfg.hc_count * cfg.hidden_size, dtype=torch.bfloat16, device=device)
        self.allocs = [Alloc(ecfg, cfg, g) for g in range(n_groups)]
        self.own = own_group

    def pool_bytes(self) -> int:
        n = 0
        for p in self.pools.values():
            for t in (p.values() if isinstance(p, dict) else [p]):
                n += t.numel() * t.element_size()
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

    def new_request(self, group: int | None = None, rid: int | None = None) -> Request:
        return self.allocs[self.own if group is None else group].new_request(rid)

    def release(self, r: Request):
        self.alloc_of(r).release(r)

    def ensure_blocks(self, r: Request, n_tokens: int):
        self.alloc_of(r).ensure_blocks(r, n_tokens)

    def block_table(self, r: Request | None, ctx_bucket: int) -> list[int]:
        return self.allocs[0].block_table(r, ctx_bucket)

    def advance(self, r: Request, tokens: list[int]):
        self.allocs[0].advance(r, tokens)
