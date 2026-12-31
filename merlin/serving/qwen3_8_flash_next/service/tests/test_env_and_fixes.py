"""Regression tests for centralized `service.env` helpers and post-#202 Qwen P/D fixes."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine.host_codec import CodedStore
from merlin.serving.qwen3_8_flash_next.service import env as E
from merlin.serving.qwen3_8_flash_next.service import flight
from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler


def test_env_helpers_parsing_and_validation():
    m = {"B1": "1", "B0": "0", "BX": "yes", "I": "42", "F": "3.5", "S": "  hi  ", "EMPTY": "  "}
    assert E.env_bool("B1", False, m) is True
    assert E.env_bool("B0", True, m) is False
    assert E.env_bool("BX", True, m) is True
    assert E.env_bool("BX", False, m) is False
    assert E.env_bool("MISSING", True, m) is True
    assert E.env_bool("EMPTY", True, m) is True
    with pytest.raises(ValueError, match="must be 0 or 1"):
        E.env_bool("BX", False, m, strict=True)

    assert E.env_int("I", 0, m, min_value=1, max_value=100) == 42
    assert E.env_int("EMPTY", 7, m) == 7
    with pytest.raises(ValueError, match="must be >="):
        E.env_int("I", 0, m, min_value=50)
    with pytest.raises(ValueError, match="expected an integer"):
        E.env_int("F", 0, m)

    assert E.env_float("F", 0.0, m, min_value=0.0, max_value=10.0) == 3.5
    assert E.env_str("S", "default", m) == "hi"
    assert E.env_str("EMPTY", "default", m) == "default"

    assert E.env_choice("EMPTY", ("a", "b"), "b", m, empty_wins_default="a") == "a"
    assert E.env_choice("MISSING", ("a", "b"), "b", m, empty_wins_default="a") == "b"
    with pytest.raises(ValueError, match="expected one of"):
        E.env_choice("S", ("a", "b"), "a", m)


def test_flight_recorder_cache_key_width_and_wait_ordering():
    slot = flight.FlightSlot()
    rec = flight.FlightRecorder(slot)
    long_name = "a" * 30
    # Writing the same string to a 48-byte field and then a 16-byte field must not raise ValueError
    # or corrupt the wider cached value.
    rec.launch("prefill", 0, long_name)
    assert slot.region == long_name.encode("ascii")
    rec.stage(long_name)
    assert slot.stage == (b"a" * 15)
    rec.launch("prefill", 1, long_name)
    assert slot.region == long_name.encode("ascii")

    # wait_begin -> wait_end -> wait_begin must never yield negative wait_s.
    rec.wait_begin("decode", "region")
    rec.wait_end()
    rec.wait_begin("decode", "region")
    snap = flight.read_slot(slot)
    assert snap["waiting"] is True
    assert snap["wait_s"] >= 0.0


def test_coded_store_overflow_and_heap_cleanup_on_concurrent_free():
    from merlin.serving.qwen3_8_flash_next.neuron.engine.host_codec import PAGE

    arena = np.zeros(8 * PAGE, dtype=np.uint8)
    store = CodedStore(arena, 4096, [], limit_bytes=8 * PAGE, encode_threads=0, inline_threads=1, start=False)
    try:
        raw = np.arange(4096, dtype=np.uint8)
        # Case 1: heap allocation returns None (overflow `new.arr`), key freed concurrently -> overflow stays 0.
        store.put("b", [1], raw.reshape(1, 4096))
        blob = store.recs["b"][1]
        blob.pins += 1
        orig_alloc = store.heap.alloc

        def racing_alloc_none(n):
            store.recs["b"].pop(1, None)
            return None

        store.heap.alloc = racing_alloc_none
        try:
            store._encode_one("b", 1, blob)
        finally:
            store.heap.alloc = orig_alloc
        assert store.overflow == 0, f"overflow underflowed to {store.overflow}"

        # Case 2: heap allocation succeeds (`new.pages`), key freed concurrently -> pages returned to heap cleanly.
        store.put("b", [2], raw.reshape(1, 4096))
        blob2 = store.recs["b"][2]
        blob2.pins += 1
        used_before = store.heap.used

        def racing_alloc_pages(n):
            pages = orig_alloc(n)
            store.recs["b"].pop(2, None)
            return pages

        store.heap.alloc = racing_alloc_pages
        try:
            store._encode_one("b", 2, blob2)
        finally:
            store.heap.alloc = orig_alloc
        assert store.heap.used == used_before
        assert store.overflow == 0
    finally:
        store.close()


def test_h2d_holds_contiguous_copy_and_accepts_str_dev(monkeypatch):
    if "libtorch_neuronx_lite" not in sys.modules:
        monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite", types.ModuleType("libtorch_neuronx_lite"))
    from merlin.serving.qwen3_8_flash_next.neuron.engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._hold = []
    eng.dev = "cpu"
    eng._h2d_reuse_ctx = ({}, {})
    eng._h2d_reuse_max = 1 << 20

    non_contig = torch.arange(16, dtype=torch.int32).view(4, 4).t()
    assert not non_contig.is_contiguous()
    out1 = eng._h2d(non_contig)
    out2 = eng._h2d(non_contig)
    assert torch.equal(out1, non_contig) and torch.equal(out2, non_contig)
    # Held references must be contiguous buffers (safe for async H2D DMA).
    assert len(eng._hold) == 2 and all(t.is_contiguous() for t in eng._hold)


def test_cancel_while_restoring_drains_stager_before_release():
    class _FakeStager:
        def __init__(self):
            self.drains = 0

        def drain(self):
            self.drains += 1

    sched = PDPrefillScheduler.__new__(PDPrefillScheduler)
    sched.exports = []
    sched.ready = {}
    sched.exporting = []
    sched.host_export = None
    sched.stager = _FakeStager()
    sched.restoring = {7: 3}

    order = []

    def fake_super_apply(self_obj, base):
        order.append(("super_apply", sched.stager.drains))
        return [7]

    orig_drain = sched.stager.drain

    def tracked_drain():
        orig_drain()
        order.append(("drain", sched.stager.drains))

    sched.stager.drain = tracked_drain
    # Call PDPrefillScheduler.apply with AgentXScheduler.apply patched cleanly.
    from merlin.serving.qwen3_8_flash_next.service import agentx_scheduler as AX

    orig_apply = AX.AgentXScheduler.apply
    AX.AgentXScheduler.apply = fake_super_apply
    try:
        cancelled = sched.apply([{"op": "cancel", "rid": 7}])
    finally:
        AX.AgentXScheduler.apply = orig_apply

    assert cancelled == [7]
    assert sched.stager.drains == 1
    assert 7 not in sched.restoring
    assert order == [("drain", 1), ("super_apply", 1)]


def test_vma_split_does_not_count_failed_first_madvise():
    from merlin.serving.qwen3_8_flash_next.service import vma_split

    class _FailMM:
        def __len__(self):
            return 16 << 20

        def madvise(self, *args):
            raise OSError("EPERM")

    before_m = vma_split.STATS["mappings"]
    before_p = vma_split.STATS["pieces"]
    pieces = vma_split.split(_FailMM(), chunk=1 << 20, log=lambda _msg: None)
    assert pieces == 1
    assert vma_split.STATS["mappings"] == before_m
    assert vma_split.STATS["pieces"] == before_p
