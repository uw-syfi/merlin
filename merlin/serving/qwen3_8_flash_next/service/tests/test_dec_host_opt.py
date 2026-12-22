"""CPU tests for Track C Deliverables 2 & 3 (service side):
  1. RetentionTrie.reclaimable() O(1) exact parity vs brute-force tree walk across 200+ randomized transitions
     (insert, pin, unpin, shared requests, evict, multi-shard, duplicate-block fallback).
  2. RetentionTrie.match() shared block-tuple cache across 8 chips matches unshared match() bit-for-bit.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK, Alloc
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FPD
from merlin.serving.qwen3_8_flash_next.service import decode_shapes
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler, RetentionTrie


def _brute_reclaimable(tr: RetentionTrie) -> list[int]:
    S = tr.alloc.shards
    out = [0] * S
    stack = list(tr.root.children.values())
    while stack:
        nd = stack.pop()
        stack.extend(nd.children.values())
        if nd.pins == 0 and tr.alloc.refcount(nd.block) == 1:
            out[nd.block % S] += 1
    return out


def _make_alloc(shards: int = 2, num_blocks: int = 256):
    ecfg = EngineConfig(layers=(0,), tp=2 * shards, ep=2 * shards, kv_shards=shards, kv_sink=True,
                        num_blocks=num_blocks, num_slots=64, decode_buckets=(16,), prefill_buckets=(512,),
                        context_buckets=(16384,))
    cfg = SimpleNamespace(eos_token_id=2, ngram_size=3)
    return Alloc(ecfg, cfg, group=0)


def test_retention_trie_reclaimable_o1_matches_bruteforce():
    """200+ randomized insert / pin / unpin / shared-request / evict operations on 2-shard Alloc."""
    al = _make_alloc(shards=2, num_blocks=256)
    tr = RetentionTrie(al)
    assert tr._fast_reclaim is True
    rng = random.Random(42)

    live_reqs = []
    pinned_paths = []
    prompts = [
        [rng.randrange(10, 50) for _ in range(BLOCK * 6)] for _ in range(8)
    ]

    for step in range(1, 220):
        op = rng.random()
        if op < 0.35 and len(live_reqs) < 20 and min(al.free_counts()) >= 10:
            base = rng.choice(prompts)
            toks = base[:BLOCK * rng.randint(1, 4)] + [rng.randrange(100, 9999) for _ in range(BLOCK * 2)]
            path = tr.match(toks)
            pref = None
            if path:
                pref = SimpleNamespace(depth=path[-1].depth, blocks=[nd.block for nd in path], ngram_ctx=[2, 2])
            r = al.new_request(prefix=pref)
            al.ensure_blocks(r, len(toks))
            r.seq_len = len(toks)
            live_reqs.append((r, toks))
        elif op < 0.60 and live_reqs:
            idx = rng.randrange(len(live_reqs))
            r, toks = live_reqs.pop(idx)
            depth = (len(toks) // BLOCK) * BLOCK
            tr.insert(toks, r.blocks, depth, step)
            al.release(r)
        elif op < 0.78 and tr.n_nodes > 0:
            base = rng.choice(prompts)
            path = tr.match(base + [99999])
            if path:
                tr.pin(path, step)
                pinned_paths.append(path)
        elif op < 0.90 and pinned_paths:
            path = pinned_paths.pop(rng.randrange(len(pinned_paths)))
            tr.unpin(path)
        else:
            v = tr.victim()
            if v is not None:
                tr.evict(v)

        want = _brute_reclaimable(tr)
        got1 = tr.reclaimable()
        got2 = tr.reclaimable()  # cache hit
        assert got1 == want and got2 == want, (step, got1, got2, want)


def test_retention_trie_shared_match_keys_across_chips():
    """Shared lazy block-tuple cache matches standalone match() across 8 chips."""
    tries = [RetentionTrie(_make_alloc(shards=2, num_blocks=128)) for _ in range(8)]
    rng = random.Random(7)
    prompt = [rng.randrange(10, 50000) for _ in range(BLOCK * 12 + 5)]

    for g, depth_blks in ((2, 4), (5, 10), (7, 6)):
        al = tries[g].alloc
        r = al.new_request()
        al.ensure_blocks(r, depth_blks * BLOCK)
        tries[g].insert(prompt, r.blocks, depth_blks * BLOCK, step=1)
        al.release(r)

    shared_keys = []
    for g in range(8):
        p_shared = tries[g].match(prompt, keys=shared_keys)
        p_plain = tries[g].match(prompt)
        assert [nd.block for nd in p_shared] == [nd.block for nd in p_plain]
    # Maximum match across chips was 10 blocks -> at most 11 block keys sliced once (instead of 8x).
    assert len(shared_keys) <= 11
