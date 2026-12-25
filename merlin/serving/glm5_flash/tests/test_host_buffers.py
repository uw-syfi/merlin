"""service/host_buffers.py (glm-agentx-uc-c64 plan 17): the threaded host tier's memory goes back to the host when freed,
and is never handed out while a tensor over it lives."""

from __future__ import annotations

import gc
import threading
import types

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.glm5_flash.service import host_tier  # noqa: E402
from merlin.serving.glm5_flash.service.host_buffers import HostBuffers  # noqa: E402

MIB = 2 ** 20
N = 4 * MIB  # bf16 elements of a test page: 8 MiB


def _rss() -> int:
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("RssAnon")) * 1024


def test_a_mapping_is_reused_only_after_its_last_view():
    b = HostBuffers(64 * MIB)
    p = b.tensor((2, N // 2), torch.bfloat16)
    p.fill_(3)
    view, at = p[1, 5:9], p.data_ptr()
    del p
    gc.collect()
    q = b.tensor((N,), torch.bfloat16)
    assert q.data_ptr() != at and b.stats == dict(mapped=2, reused=0, unmapped=0)
    q.fill_(7)
    assert view.tolist() == [3.0] * 4
    del view
    r = b.tensor((N,), torch.bfloat16)
    assert r.data_ptr() == at and b.stats["reused"] == 1 and b.kept == 0
    assert q[0] == 7 and r.shape == (N,)


def test_past_the_cap_memory_goes_back_to_the_host():
    b = HostBuffers(16 * MIB)
    base = _rss()
    pages = [b.tensor((N,), torch.bfloat16).fill_(1) for _ in range(12)]
    assert _rss() - base > 90 * MIB
    while pages:
        pages.pop()
        b.settle()
    assert b.kept == 16 * MIB and b.stats["unmapped"] == 10 and _rss() - base < 24 * MIB
    a, c = b.tensor((N,), torch.bfloat16), b.tensor((N // 2,), torch.bfloat16)  # (another size: its own mapping)
    assert b.stats == dict(mapped=13, reused=1, unmapped=10) and len({a.data_ptr(), c.data_ptr()}) == 2


def test_a_tensor_may_die_on_another_thread():
    b = HostBuffers(8 * MIB)
    box = [b.tensor((N,), torch.bfloat16) for _ in range(3)]
    t = threading.Thread(target=box.clear)
    t.start()
    t.join()
    assert len(b.back) == 3 and b.stats["unmapped"] == 0  # (nothing unmapped there)
    b.settle()
    assert not b.back and b.stats["unmapped"] == 2 and b.kept == 8 * MIB


def _lane(keep):
    dev = host_tier.DeviceStore.__new__(host_tier.DeviceStore)
    dev.geom = types.SimpleNamespace(page_elems=N, layer_elems=N // 4, layers=4)
    dev.kda = [torch.zeros(3, dtype=torch.bfloat16), torch.zeros(2, 5)]
    dev.bufs = HostBuffers(keep)
    return host_tier.Lane(0, dev, None, None)


def _store(lane, hid, v):
    pages, views = lane.dev.host_pages(2)
    kda = lane.dev.host_kda(lane.dev.kda)
    for x in views + kda:
        x.fill_(v)
    lane.store[hid] = {"pages": {0: pages}, "kda": kda}


def test_the_lanes_entries_live_in_the_buffers():
    """A dropped entry a reload still reads keeps its bytes while new entries are written; then its memory is reused."""
    lane = _lane(1 << 30)
    _store(lane, 1, 1.0)
    held = lane._entry(1)
    lane._drop(1)
    assert not lane.store and lane.dev.bufs.kept == 0
    _store(lane, 2, 2.0)
    assert lane.dev.bufs.stats["reused"] == 0
    assert all(bool((p == 1).all()) for p in held["pages"][0]) and bool((held["kda"][1] == 1).all())
    assert [tuple(k.shape) for k in held["kda"]] == [(3,), (2, 5)]
    del held
    _store(lane, 3, 3.0)
    assert lane.dev.bufs.stats["reused"] == 4
    assert all(bool((p == 2).all()) for p in lane.store[2]["pages"][0])
    lane._drop(2)
    lane._drop(3)
    assert lane.dev.bufs.kept == sum(len(m) for ms in lane.dev.bufs.free.values() for m in ms) > 0
