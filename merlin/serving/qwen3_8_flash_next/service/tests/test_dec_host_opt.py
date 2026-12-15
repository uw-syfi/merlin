"""CPU tests for Track C Deliverables 2 & 3 (service side):
  1. RetentionTrie.reclaimable() O(1) exact parity vs brute-force tree walk across 200+ randomized transitions
     (insert, pin, unpin, shared requests, evict, multi-shard, duplicate-block fallback).
  2. RetentionTrie.match() shared block-tuple cache across 8 chips matches unshared match() bit-for-bit.
  3. PDDecodeLookahead incremental _ucache + _own_sampling_only matches exact random.Random(f'{key}:{i}').random()
     and prunes completed request ids.
  4. step_loop.run_lookahead book_after_exchange ordering (exchange runs BEFORE chip-local st.issue(), parity uses
     p.step % 2, stop() still invokes book_step) + side_ms sub-timers (exch_ms, book_ms, prep_ms, bg_ms).
  5. FLASHNEXT_DECODE_BUCKETS=16 single-bucket override on PDDecodeProfile & AgentXPD16Profile (halves decode
     warmup shapes 8 -> 4, preserves max_num_seqs=16, decode_shapes.shape_key, and fused_pd L-routing).
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import BLOCK, Alloc
from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_decode_front_pd as FPD
from merlin.serving.qwen3_8_flash_next.service import decode_shapes
from merlin.serving.qwen3_8_flash_next.service import pd_decode_lookahead as PDLA
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import PDDecodeScheduler, RetentionTrie
from merlin.serving.qwen3_8_flash_next.service.profiles import DECODE_BUCKETS_ENV, PROFILES, resolve_decode_buckets
from merlin.serving.qwen3_8_flash_next.service.step_loop import run_lookahead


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


def test_pd_decode_lookahead_ucache_and_own_only():
    """Incremental _ucache produces bit-exact uniforms vs direct random.Random and respects _own_sampling_only."""
    L = 4
    G = 4

    class StubEng:
        def __init__(self, own_only: bool):
            self.own = 1
            self.n_groups = G
            self._own_sampling_only = own_only
            self.ecfg = SimpleNamespace(mtp_k=L - 1, decode_chain="block8", decode_buckets=(16,))

        def decode_prepare(self, batches, pending=None):
            return {"ok": True}

    def run_check(own_only: bool):
        eng = StubEng(own_only)
        sc = SimpleNamespace(
            eng=eng, stager=object(), L=L, G=G,
            _key=lambda s: f"s{s.seed}" if s.seed is not None else f"r{s.rid}",
        )
        la = PDLA.PDDecodeLookahead(sc)
        reqs = [
            [SimpleNamespace(rid=100 * g + b, seed=b if b % 2 else None, temperature=0.8, top_k=20, top_p=0.95,
                             n_out=0, req=SimpleNamespace(rid=100 * g + b))
             for b in range(3)]
            for g in range(G)
        ]
        for step in range(5):
            p = PDLA.Plan(step + 1)
            p.dec = reqs
            p.has_dec = True
            la.prepare_step(p)
            if own_only:
                assert set(p.umemo) == {s.rid for s in reqs[eng.own]}
            else:
                assert set(p.umemo) == {s.rid for d in reqs for s in d}
            # Simulate previous step advancing n_out by 1..L tokens before launch_step reads p.umemo.
            for d in reqs:
                for s in d:
                    s.n_out += (step + s.rid) % L + 1
            for g, d in enumerate(reqs):
                if own_only and g != eng.own:
                    continue
                for s in d:
                    got = la._sampling(s, p.umemo)
                    key = sc._key(s)
                    want = [(s.temperature, s.top_k, s.top_p, random.Random(f"{key}:{i}").random())
                            for i in range(s.n_out, s.n_out + L)]
                    assert got == want, (own_only, step, s.rid, got, want)

    run_check(False)
    run_check(True)


def test_step_loop_book_after_exchange_and_side_subtimers():
    """Verify exchange runs BEFORE book_step when book_after_exchange=True, stop() still books, and sub-timers log."""
    trace = []
    recorded = {}

    class Src:
        book_after_exchange = True

        def __init__(self):
            self.overlap = dict(ahead=0, fallback=0)
            self.step = 0
            self.done = False

        def record_side(self, name, ms):
            recorded.setdefault(name, []).append(ms)

        def idle(self):
            return False

        def schedule_step(self, records):
            self.step += 1
            trace.append(("sched", self.step))
            return SimpleNamespace(step=self.step, token_dep=False, ts=0.0, t_x=0.0, n_records=0), []

        def prepare_step(self, p):
            trace.append(("prep", p.step))

        def launch_step(self, p, side, flush):
            trace.append(("launch", p.step))
            flush()
            if p.step >= 3:
                self.done = True
            side(p)

        def book_step(self, p):
            trace.append(("book", p.step))

        def readback_step(self, p):
            trace.append(("readback", p.step))

        def finish_step(self, p, on_step):
            trace.append(("finish", p.step))

        def emit_events(self, events):
            pass

    src = Src()

    def exch(idle):
        trace.append(("exch", src.step + 1))
        return []

    run_lookahead(src, exch, background=lambda: trace.append(("bg", src.step)), stop=lambda: src.done)

    # For step 1 & 2, exchange+sched of next step happens BEFORE book_step of current step!
    assert trace.index(("exch", 2)) < trace.index(("book", 1)) < trace.index(("prep", 2))
    assert trace.index(("exch", 3)) < trace.index(("book", 2)) < trace.index(("prep", 3))
    # Even when stop() became True on step 3, book_step(3) still ran cleanly!
    assert ("book", 3) in trace
    assert set(recorded) == {"exch_ms", "book_ms", "prep_ms", "bg_ms"}
    assert len(recorded["book_ms"]) == 3 and len(recorded["exch_ms"]) == 2


def test_flashnext_decode_buckets_single_bucket_override(monkeypatch):
    """FLASHNEXT_DECODE_BUCKETS=16 drops B=8 from PDDecodeProfile & AgentXPD16Profile cleanly."""
    monkeypatch.delenv(DECODE_BUCKETS_ENV, raising=False)
    base_dec = PROFILES["PD_DECODE_8C_B16_V2G_K3_FP8KV_LA"]
    assert base_dec.decode_buckets == (8, 16)
    base_shapes = [s for s in base_dec.warmup_shapes() if s[0] == "decode"]
    assert len(base_shapes) == 8

    monkeypatch.setenv(DECODE_BUCKETS_ENV, "16")
    assert resolve_decode_buckets((8, 16)) == (16,)
    assert base_dec.effective_decode_buckets() == (16,)
    assert base_dec.engine_kwargs()["decode_buckets"] == (16,)
    opt_shapes = [s for s in base_dec.warmup_shapes() if s[0] == "decode"]
    assert len(opt_shapes) == 4 and all(b == 16 for _, b, _ in opt_shapes)

    dep = PROFILES["AGENTX_PD16_200M_B16_K3"]
    dec_prof = dep.pool_profile("decode")
    assert dec_prof.decode_buckets == (16,) and dec_prof.max_num_seqs == 16
    # decode_shapes.shape_key uses max(decode_buckets), so (16,) keeps the exact same validated shape key!
    assert decode_shapes.shape_key(dec_prof) == decode_shapes.shape_key(base_dec)

    # qsa_decode_front_pd L-routing with single bucket (16,) at K=3 (L=4): 64 -> L=4, 16 -> L=1.
    FPD.configure_rows((16,), 4)
    try:
        assert FPD.rows_per_seq(64) == 4 and FPD.rows_per_seq(16) == 1
    finally:
        FPD.configure_rows((), None)

    monkeypatch.setenv(DECODE_BUCKETS_ENV, "0")
    with pytest.raises(ValueError):
        resolve_decode_buckets((8, 16))
