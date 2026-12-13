"""ERGO_KV_SLAB v2 (e52cf51 / 62cc43b): host-tier spills/fills as one synchronous contiguous slab per batch per pool
kind across kvcache.take()'s hfree interleave — bitwise equal to per-page run_ops for BF16 and FP8 pools, slot reuse
and reset, bucket cutting, hazard flushing, and warm_kvops self-check."""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")


def _ops(fp8: bool):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO
    from merlin.serving.ergo.neuron.engine.layout import LayoutConfig
    from merlin.serving.ergo.neuron.engine.synth import Synth
    from merlin.serving.ergo.reference.config import tiny_config

    cfg = tiny_config(local_attention_window=512, num_hidden_layers=4, vocab_size=1024)
    lay = LayoutConfig(name="cpu1", replicas=1, attn_tp=1, attn_dp=1, moe_ep=1, dense_tp=1, lm_tp=1, cores=1)
    coll = NO.Coll({k: None for k in ("attn_tp", "dense_tp", "lm_tp", "moe_ep", "world")})
    ops = NO.NeuronOps(cfg, lay, 0, Synth(cfg, seed=3), 32, 32, coll, torch.device("cpu"), log=lambda *a: None)
    g = torch.Generator().manual_seed(5)
    for i in ops.pools:
        if fp8 and ops.L[i]["kind"] == "global":  # E4M3 bytes (no NaN codes) + per-slot scales
            K = ops.pools[i][0]
            b8 = [torch.randint(0, 127, K.shape, generator=g, dtype=torch.uint8)
                  | (torch.randint(0, 2, K.shape, generator=g, dtype=torch.uint8) << 7) for _ in range(2)]
            ops.pools[i] = (tuple(b.view(torch.float8_e4m3fn) for b in b8)
                            + tuple(torch.rand(K.shape[0], generator=g) for _ in range(2)))
            continue
        for t in ops.pools[i]:
            t.copy_(torch.randn(t.shape, generator=g).to(t.dtype))
    return ops


def _ops_list():
    ops = [("spill", "g", 3, "a"), ("spill", "g", 5, "b"), ("spill", "l", 2, "c"), ("hfree", "zz"),
           ("fill", "g", "a", 7), ("fill", "g", "b", 8), ("fill", "l", "c", 9), ("spill", "g", 7, "d"),
           ("fill", "g", "d", 3), ("hfree", "b"), ("spill", "g", 9, "e")]
    ops += [("spill", "g", p_, f"s{p_}") for p_ in range(31)]
    ops += [("fill", "g", f"s{p_}", 30 - p_) for p_ in range(31)]
    ops += [("spill", "l", p_, f"l{p_}") for p_ in range(12)] + [("fill", "l", f"l{p_}", 20 - p_) for p_ in range(12)]
    return ops


def _u8(t):
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t.contiguous().view(torch.uint8)


def _setup_host(K):
    return [("spill", "g", i, f"old{i}") for i in range(K)] + [("spill", "g", K + i, f"h{i}") for i in range(K)]


def _take_like(K):
    ops = []
    for i in range(K):
        ops += [("hfree", f"old{i}"), ("spill", "g", i, f"a{i}"), ("fill", "g", f"h{i}", i), ("hfree", f"h{i}")]
    ops += [("spill", "l", 3, "w0"), ("hfree", "w0")]
    return ops


def _compare(ref, slab):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    for i in ref.pools:
        for a, b in zip(ref.pools[i], slab.pools[i]):
            n = a.shape[0] - NO.PAGE
            assert a.dtype == b.dtype and torch.equal(_u8(a[:n]), _u8(b[:n])), i
    live = sorted(str(h) for A in slab._arenas.values() for h in A.slot)
    assert sorted(str(h) for h in ref.host) == live
    for hid, layers in ref.host.items():
        A = next(A for A in slab._arenas.values() if hid in A.slot)
        for la, lb in zip(layers, A.read(hid)):
            for a, b in zip(la, lb):
                assert a.dtype == b.dtype and torch.equal(_u8(a), _u8(b)), hid


@pytest.mark.parametrize("fp8,cap_mb", [(False, None), (True, None), (True, 0.05)])
def test_slab_bitwise_vs_per_page(fp8, cap_mb, monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_BATCH_PAGES", (8, 16))
    if cap_mb is not None:
        monkeypatch.setattr(NO, "KV_BATCH_BYTES", int(cap_mb * 2**20))
    lst = _ops_list()
    ref, slab = _ops(fp8), _ops(fp8)
    monkeypatch.setattr(NO, "KV_SLAB", False)
    ref.run_ops(list(lst))
    monkeypatch.setattr(NO, "KV_SLAB", True)
    slab.run_ops(list(lst))
    _compare(ref, slab)
    assert not slab.host


def test_slab_slots_reuse_and_reset(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    ops = _ops(True)
    ops.run_ops([("spill", "g", 3, "a"), ("spill", "g", 4, "b")])
    A = ops._arenas["g"]
    sa = A.slot["a"]
    ops.run_ops([("hfree", "a"), ("spill", "g", 5, "c")])
    assert "a" not in A.slot and A.slot["c"] == sa and A.next == 2
    ops.reset()
    assert not A.slot and sorted(A.free) == [0, 1]
    ops.run_ops([("spill", "g", 6, "d")])
    assert A.slot["d"] in (0, 1) and A.next == 2


def test_warm_kvops_builds_the_slab_staging(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    ops = _ops(True)
    ops.warm_kvops()
    for pool in ("g", "l"):
        A = ops._arenas[pool]
        assert sorted(A.stage) == ops._kv_buckets(pool)
        assert all(t.is_contiguous() for ts in A.stage.values() for t in ts)


def test_page_and_host_ids_do_not_collide(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    ops = _ops(False)
    calls = []
    orig = ops._slab_flush
    monkeypatch.setattr(ops, "_slab_flush", lambda kind, pool, run: (calls.append((kind, len(run))), orig(kind, pool, run)))
    ops.run_ops([("spill", "g", 3, 5), ("spill", "g", 5, 6), ("spill", "g", 6, 7)])
    ops.run_ops([("fill", "g", 5, 9), ("fill", "g", 6, 5), ("fill", "g", 7, 10)])
    assert calls == [("spill", 3), ("fill", 3)]


def test_selfcheck_passes_and_logs(monkeypatch, caplog):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    ops = _ops(True)
    logs = []
    ops.log = lambda *a: logs.append(" ".join(str(x) for x in a))
    before = {i: [t.clone() for t in ops.pools[i]] for i in ops.pools}
    with caplog.at_level(logging.WARNING, logger="ergo.service"):
        ops.warm_kvops()
    assert [l_ for l_ in logs if "KV_SLAB SELFCHECK" in l_] and all("PASS" in l_ for l_ in logs if "KV_SLAB SELFCHECK" in l_)
    assert {p_ for p_ in ("g", "l") if any(f"SELFCHECK {p_}:" in l_ for l_ in logs)} == {"g", "l"}
    assert sum("KV_SLAB SELFCHECK" in r.getMessage() and "PASS" in r.getMessage() for r in caplog.records) == 2
    for i in ops.pools:
        for a, b in zip(before[i], ops.pools[i]):
            n = a.shape[0] - NO.PAGE
            assert torch.equal(_u8(a[:n]), _u8(b[:n])), i
    assert all(not A.slot for A in ops._arenas.values())


def test_selfcheck_fails_the_start_on_wrong_bytes(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    monkeypatch.setattr(NO.HostArena, "get", lambda self, slots, stg: None)
    ops = _ops(False)
    ops.log = lambda *a: None
    with pytest.raises(RuntimeError, match="KV_SLAB SELFCHECK FAIL"):
        ops.warm_kvops()


@pytest.mark.parametrize("fp8", [False, True])
def test_v2_take_interleave_bitwise_and_one_batch_each(fp8, monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    K = 12
    ref, slab = _ops(fp8), _ops(fp8)
    monkeypatch.setattr(NO, "KV_SLAB", False)
    ref.run_ops(_setup_host(K))
    ref.run_ops(_take_like(K))
    monkeypatch.setattr(NO, "KV_SLAB", True)
    slab.run_ops(_setup_host(K))
    calls = []
    orig = slab._slab_flush
    monkeypatch.setattr(slab, "_slab_flush", lambda kind, pool, run: (calls.append((kind, pool, len(run))), orig(kind, pool, run)))
    slab.run_ops(_take_like(K))
    assert calls == [("spill", "g", K), ("spill", "l", 1), ("fill", "g", K)]
    _compare(ref, slab)
    assert "w0" not in slab._arenas["l"].slot and not any(f"h{i}" in slab._arenas["g"].slot for i in range(K))


def test_v3_reused_hid_after_hfree_stays_one_window_and_reads_back_bitwise(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    lst = [("spill", "g", 1, "h"), ("spill", "g", 2, "x")]
    ops2 = [("fill", "g", "h", 5), ("hfree", "h"), ("spill", "g", 6, "h"), ("fill", "g", "x", 7), ("hfree", "x")]
    ref, slab = _ops(True), _ops(True)
    monkeypatch.setattr(NO, "KV_SLAB", False)
    ref.run_ops(lst)
    ref.run_ops(ops2)
    monkeypatch.setattr(NO, "KV_SLAB", True)
    slab.run_ops(lst)
    calls = []
    of = slab._slab_flush
    monkeypatch.setattr(slab, "_slab_flush", lambda kind, pool, run: (calls.append((kind, len(run))), of(kind, pool, run)))
    slab.run_ops(ops2)
    assert calls == [("spill", 1), ("fill", 2)]  # one window: the reused hid forces no flush
    _compare(ref, slab)


def test_v3_window_reorder_equals_sequential_on_random_streams(monkeypatch):
    import random

    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    for seed in range(12):
        rng = random.Random(seed)
        stream, live = [], {}
        for _ in range(160):
            r = rng.random()
            if r < .4 or not live:
                hid = rng.choice([f"h{rng.randrange(14)}"])
                stream.append(("spill", "g", rng.randrange(30), hid))
                live[hid] = 1
            elif r < .75:
                hid = rng.choice(sorted(live))
                stream.append(("fill", "g", hid, rng.randrange(30)))
            else:
                hid = rng.choice(sorted(live))
                stream.append(("hfree", hid))
                del live[hid]
        ref, slab = _ops(seed % 2 == 0), _ops(seed % 2 == 0)
        monkeypatch.setattr(NO, "KV_SLAB", False)
        ref.run_ops(list(stream))
        monkeypatch.setattr(NO, "KV_SLAB", True)
        monkeypatch.setattr(NO, "KV_BATCH_PAGES", (4, 8))
        slab.run_ops(list(stream))
        _compare(ref, slab)


def test_v2_spill_of_a_pending_fill_target_flushes(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    lst = [("spill", "g", 1, "h")]
    ops2 = [("fill", "g", "h", 7), ("spill", "g", 7, "h2"), ("hfree", "h")]
    ref, slab = _ops(False), _ops(False)
    monkeypatch.setattr(NO, "KV_SLAB", False)
    ref.run_ops(lst)
    ref.run_ops(ops2)
    monkeypatch.setattr(NO, "KV_SLAB", True)
    slab.run_ops(lst)
    slab.run_ops(ops2)
    _compare(ref, slab)


def test_v2_batches_are_cut_at_the_largest_bucket(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    monkeypatch.setattr(NO, "KV_BATCH_PAGES", (4, 8))
    slab = _ops(False)
    calls = []
    orig = slab._slab_flush
    monkeypatch.setattr(slab, "_slab_flush", lambda kind, pool, run: (calls.append((kind, len(run))), orig(kind, pool, run)))
    slab.run_ops([("spill", "g", p_, f"s{p_}") for p_ in range(20)])
    assert calls == [("spill", 8), ("spill", 8), ("spill", 4)]


def test_v3_error_in_a_flush_or_in_planning_closes_the_window(monkeypatch):
    from merlin.serving.ergo.neuron.engine import neuron_ops as NO

    monkeypatch.setattr(NO, "KV_SLAB", True)
    ops = _ops(False)
    ops.run_ops([("spill", "g", 1, "a")])
    A = ops._arenas["g"]
    of = ops._slab_flush
    monkeypatch.setattr(ops, "_slab_flush", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        ops.run_ops([("spill", "g", 2, "b"), ("hfree", "a")])
    assert A.hold is None
    monkeypatch.setattr(ops, "_slab_flush", of)
    with pytest.raises(KeyError):  # planning error: a fill of a hid that is not stored
        ops.run_ops([("spill", "g", 3, "c"), ("fill", "g", "nope", 4)])
    assert A.hold is None
    n = len(A.free)
    ops.run_ops([("hfree", "c")])  # outside a window: freed at once
    assert len(A.free) == n + 1 and A.hold is None
