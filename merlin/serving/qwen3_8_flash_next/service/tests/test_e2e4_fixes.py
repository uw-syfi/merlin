"""Unit tests for E2E4-derived fixes (per-group export budget, predict_windows peek, RetentionTrie heap,
ple_host multi-window pad skip)."""
from __future__ import annotations

import importlib.util
import random
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_STUB = importlib.util.find_spec("libtorch_neuronx_lite") is None
if _STUB:
    sys.modules["libtorch_neuronx_lite"] = types.ModuleType("libtorch_neuronx_lite")

from merlin.serving.qwen3_8_flash_next.neuron.engine import engine as eng_mod  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine import program as prog  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.config import EngineConfig  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.ple_host import HostNgramTable  # noqa: E402
from merlin.serving.qwen3_8_flash_next.neuron.engine.state import Alloc  # noqa: E402

if _STUB:
    del sys.modules["libtorch_neuronx_lite"]
from merlin.serving.qwen3_8_flash_next.service.pd_decode_sched import RetentionTrie
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler, _Export


def _brute_victim(tr: RetentionTrie):
    best, bk = None, None
    for nd in tr.leaves:
        if nd.pins == 0:
            k = (nd.hints > 0, nd.last, nd.depth, nd.block)
            if bk is None or k < bk:
                best, bk = nd, k
    return best


def test_retention_trie_heap_victim_matches_bruteforce_and_breaks_cycles():
    rng = random.Random(2026)
    ecfg = EngineConfig(layers=(0,), tp=4, ep=4, kv_shards=2, kv_sink=True,
                        num_blocks=256, num_slots=64, decode_buckets=(16,), prefill_buckets=(512,),
                        context_buckets=(16384,))
    al = Alloc(ecfg, SimpleNamespace(eos_token_id=2, ngram_size=3), group=0)
    tr = RetentionTrie(al)
    seqs = []
    pinned = []
    hinted = []
    for step in range(1, 350):
        op = rng.random()
        if op < 0.35 and sum(al.free_counts()) > 16:
            # New or extending sequence (1..6 blocks)
            nblk = rng.randint(1, 6)
            if seqs and rng.random() < 0.6:
                base = rng.choice(seqs)
                keep = rng.randint(1, min(len(base) // 32, max(1, nblk - 1))) * 32
                toks = list(base[:keep]) + [rng.randint(0, 99999) for _ in range(nblk * 32 + 1 - keep)]
            else:
                toks = [rng.randint(0, 99999) for _ in range(nblk * 32 + 1)]
            r = al.new_request()
            al.ensure_blocks(r, len(toks))
            tr.insert(toks, r.blocks, (len(toks) // 32) * 32, step=step)
            al.release(r)
            seqs.append(toks)
        elif op < 0.50 and seqs:
            toks = rng.choice(seqs)
            p = tr.match(toks)
            if p:
                tr.pin(p, step=step)
                pinned.append(p)
        elif op < 0.65 and pinned:
            p = pinned.pop(rng.randrange(len(pinned)))
            tr.unpin(p)
        elif op < 0.78 and seqs:
            toks = rng.choice(seqs)
            p = tr.match(toks)
            if p:
                tr.hint(p)
                hinted.append(p)
        elif op < 0.88 and hinted:
            p = hinted.pop(rng.randrange(len(hinted)))
            tr.unhint(p)
        else:
            v = tr.victim()
            vb = _brute_victim(tr)
            assert v is vb, (v, vb)
            if v is not None:
                tr.evict(v)
                assert v.parent is None and v.gen == -1
        # Victim must remain exact and idempotent across repeated peeks.
        v1, v2, vb = tr.victim(), tr.victim(), _brute_victim(tr)
        assert v1 is v2 is vb
    for p in pinned:
        tr.unpin(p)
    for p in hinted:
        tr.unhint(p)
    while (v := tr.victim()) is not None:
        assert v is _brute_victim(tr)
        tr.evict(v)
    assert tr.n_nodes == 0 and sum(al.free_counts()) == 2 * (256 - al.first_block)


def test_xplan_per_group_budget_does_not_starve_other_groups():
    sched = PDPrefillScheduler.__new__(PDPrefillScheduler)
    sched.G = 4
    sched.step_no = 7
    sched.export_per_group = True  # the pool profile's export_per_group (the served deployment's prefill pools)
    sched.exporting = []
    sched.ready = {}
    sched.exports = []
    sched.wall = {"export": 0.0}
    sched._xtick = 0
    sched.async_export = {"samples": {"launch_ms": []}}

    class _FakeAx:
        max_chunks = 5
        spill = True
        piece_s = 0.004
        eng = SimpleNamespace(own=1)

        @staticmethod
        def chunks(c0, c1):
            return max(1, (c1 - c0) // 32)

    sched.exporter_async = _FakeAx()
    # Two requests for group 0 (each 4 chunks -> 5 units, so 2nd must wait), plus 1 each for groups 1, 2, 3 (4 chunks).
    for rid, g in [(1, 0), (2, 0), (3, 1), (4, 2), (5, 3)]:
        s = SimpleNamespace(rid=rid, group=g, prompt=list(range(128)),
                            req=SimpleNamespace(group=g, seq_len=128))
        sched.ready[rid] = s
        sched.exports.append({"rid": rid, "c0": 0})
    begun = sched._xplan()
    started_rids = [e.s.rid for e in begun]
    assert started_rids == [1, 3, 4, 5], started_rids
    assert [r["rid"] for r in sched.exports] == [2]
    assert sched._ax["units"] == 20 and sched._ax["units_max_group"] == 5
    assert [e.local for e in begun] == [False, True, False, False]
    assert [e.final for e in begun] == [True, True, True, True]
    # Next step drains rid=2.
    sched.exporting = [e for e in sched.exporting if not e.final]
    begun2 = sched._xplan()
    assert [e.s.rid for e in begun2] == [2]
    assert sched._ax["units"] == 5 and sched._ax["units_max_group"] == 5


def test_predict_windows_includes_finishing_restore_and_waiting_dev():
    sched = PDPrefillScheduler.__new__(PDPrefillScheduler)
    sched.W, sched.window, sched.step_no = 4, 4, 10
    sched.min_snapshot_gain = 100
    sched.stager = object()
    sched.eng = SimpleNamespace(cfg=SimpleNamespace(ngram_size=3, eos_token_id=99))

    # Running seq finishing this step (adv=4 -> done=8 == len 8)
    s_done = SimpleNamespace(rid=1, in_prefill=True, done_prompt=4, prompt=list(range(8)), cuts=[])
    # Restoring seq ready at step 11 (next step): must be included
    s_rest_ok = SimpleNamespace(rid=2, in_prefill=True, done_prompt=4, prompt=list(range(10, 18)), cuts=[])
    # Restoring seq ready at step 12: must be skipped
    s_rest_late = SimpleNamespace(rid=3, in_prefill=True, done_prompt=4, prompt=list(range(20, 28)), cuts=[])
    sched.running = [[s_done, s_rest_ok, s_rest_late]]
    sched.restoring = {2: 11, 3: 12}

    # Waiting: host-hit (deferred by stager -> skipped), wrong target (skipped), dev-hit target 0 (included!)
    w_host = SimpleNamespace(rid=4, target=0, prompt=list(range(2000)),
                             memo={0: [1, None, 1, SimpleNamespace(depth=1024)]})
    w_other = SimpleNamespace(rid=5, target=1, prompt=list(range(100, 112)), memo={})
    w_dev = SimpleNamespace(rid=6, target=0, prompt=list(range(200, 212)),
                            memo={0: [1, SimpleNamespace(depth=4), 1, None]})
    sched.waiting = [w_host, w_other, w_dev]
    sched.host_gain_ok = staticmethod(lambda hd, dd: hd - dd >= 512)

    got = sched.predict_windows([(s_done, 0, 4)], g=0)
    assert [(w, toks) for w, toks, _ in got] == [
        (0, [14, 15, 16, 17]),
        (1, [204, 205, 206, 207]),
        (2, [208, 209, 210, 211]),
    ], got


def test_ple_embed_windows_all_miss_splits_per_window_for_pad_skip():
    tbl = HostNgramTable.__new__(HostNgramTable)
    tbl.cfg = SimpleNamespace(ngram_size=3, heads_per_ngram=1)
    tbl.dim = 4
    tbl._pf = dict(futs=[], rows={}, checks=1)
    tbl.pf_stats = dict(jobs=0, windows=0, hits=0, misses=0, wait_s=0.0, max_wait_s=0.0, job_s=0.0, checked=0)
    seen_shapes = []

    def fake_embed(tokens, ctx, tm=None, out=None):
        seen_shapes.append(tuple(tokens.shape))
        B, T = tokens.shape
        D = 8
        res = torch.zeros((B * T, D), dtype=torch.bfloat16) if out is None else out
        res.fill_(float(tokens[0, 0]))
        return res

    tbl._embed = fake_embed
    toks = np.zeros((2, 16), dtype=np.int64)
    toks[1, :] = 7
    ctx = np.zeros((2, 2), dtype=np.int64)
    out = torch.empty((32, 8), dtype=torch.bfloat16)
    got = tbl.embed_windows(toks, ctx, out=out)
    assert got is out
    assert seen_shapes == [(1, 16), (1, 16)], seen_shapes
    assert tbl._pf["checks"] == 1  # not burned on all-miss
    assert (got[:16] == 0).all() and (got[16:] == 7).all()

