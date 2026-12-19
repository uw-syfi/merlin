"""Plan 121 step 0a: FLASHNEXT_EXCH_HDR_NP=1 stores and loads the record exchange's 1-int64 header through a numpy view
of the header tensor's memory (replica.header_view) instead of torch indexing, which releases the GIL around its copy.

The view is the tensor (the same address; a value stored through either side reads back through the other), and the
exchange moves exactly today's bytes: over a 3-rank gloo world every rank parses the leader's records in order and
holds the same 8 header bytes after each exchange, whichever ranks use the view (a leader with the view and followers
without, and the reverse, interoperate: the wire is unchanged). Also end to end over the P/D stub service (12 rank
processes) with the flag on: every request exact.
"""

from __future__ import annotations

import json
import struct

import pytest

from merlin.serving.qwen3_8_flash_next.service import replica as R
from merlin.serving.qwen3_8_flash_next.service.protocol import join_records

from . import exch_world as W


def test_flag_values():
    assert R.exch_hdr_np_of({}) is False and R.exch_hdr_np_of({R.EXCH_HDR_NP_ENV: "0"}) is False
    assert R.exch_hdr_np_of({R.EXCH_HDR_NP_ENV: ""}) is False and R.exch_hdr_np_of({R.EXCH_HDR_NP_ENV: " 1 "}) is True
    for bad in ("2", "yes", "true"):
        with pytest.raises(ValueError):
            R.exch_hdr_np_of({R.EXCH_HDR_NP_ENV: bad})


def test_header_view_is_the_tensor():
    import numpy as np
    import torch

    h = torch.zeros(1, dtype=torch.int64)
    h[0] = 77
    v = R.header_view(h)
    assert int(h[0]) == 77 and int(v[0]) == 77  # the check's sentinels leave the tensor's value as it was
    assert v.__array_interface__["data"][0] == h.data_ptr() and np.shares_memory(v, h.numpy())
    for n in (0, 1, 255, 256, 65_536, 1 << 20, 917_504, 123_456_789, 2 ** 63 - 1):
        v[0] = n  # what the leader stores before the header broadcast
        assert int(h[0]) == n and h.numpy().tobytes() == struct.pack("<q", n)
        t = torch.zeros(1, dtype=torch.int64)
        t[0] = n  # today's store: the same 8 bytes
        assert t.numpy().tobytes() == h.numpy().tobytes()
    h[0] = 4242  # what a broadcast writes into the tensor, read through the view
    assert int(v[0]) == 4242 and type(int(v[0])) is int
    for bad in (torch.zeros(1, dtype=torch.float64), torch.zeros(2, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32)):
        with pytest.raises(RuntimeError):
            R.header_view(bad)


def _batches() -> list:
    big = dict(op="new", rid=1, request_id="r1", prompt=list(range(1000, 1000 + 120_000)), max_new=3,
               ignore_eos=True, eos=[2], temperature=0.0, top_k=20, top_p=1.0, seed=None, affinity="s1")
    small = [dict(op="new", rid=2 + i, prompt=[5, 6, 7 + i], max_new=1) for i in range(40)]
    return [
        [],
        [big],
        [dict(op="export", rid=1, c0=0, offset=0, nbytes=64), dict(op="cancel", rid=7)],
        [],
        small,
        [dict(op="import", rid=3, chip=1, nbytes=1 << 20)],
        [],
        [big, dict(op="cancel", rid=1)] + small[:3],
    ]


def test_exchange_moves_the_same_bytes_over_a_3_rank_world(tmp_path):
    """Four runs on one 3-rank gloo world: all torch (today), all views, a viewing leader with torch followers and a
    torch leader with viewing followers. Every rank of every run parses exactly the leader's records, batch by batch,
    and holds the header bytes struct.pack('<q', len(payload)) after each exchange (0 for an empty step); the view
    still is the header tensor after the broadcasts."""
    batches = _batches()
    runs = [(False, False, False), (True, True, True), (True, False, False), (False, True, True)]
    res = W.run_world(str(tmp_path / "store"), [[run[r] for run in runs] for r in range(3)], batches)
    want_hdrs = [struct.pack("<q", len(join_records([json.dumps(r).encode() for r in b])) if b else 0)
                 for b in batches]
    for k, run in enumerate(runs):
        for rank in range(3):
            got = res[rank][k]
            assert got["hdr_np"] is run[rank] and got["view_is_tensor"], (k, rank)
            assert got["got"] == batches, (k, rank)
            assert got["hdrs"] == want_hdrs, (k, rank, got["hdrs"])


def test_served_requests_are_exact_with_the_header_view(tmp_path):
    """The P/D stub service (12 rank processes, three gloo worlds; async hand-off, prefilled announce, decode and
    prefill lookahead, reader: the E2E launch's loops) with FLASHNEXT_EXCH_HDR_NP=1: every pool's leader reports the
    view in its ready info, and concurrent requests are exact."""
    from concurrent.futures import ThreadPoolExecutor

    from merlin.serving.qwen3_8_flash_next.service import lifecycle

    from .pd_fake_engine import pd_expected
    from .test_pd_service import Service, prompt_of

    svc = Service(tmp_path, options=dict(arena_units=48, lookahead=True),
                  env={R.EXCH_HDR_NP_ENV: "1", "FLASHNEXT_PD_ASYNC_HANDOFF": "1",
                       "FLASHNEXT_PD_ANNOUNCE": "prefilled", "FLASHNEXT_PD_GC_SYNC": "2,3",
                       "FLASHNEXT_INBOX_READER": "1"})
    try:
        svc.wait_ready()
        reqs = [(f"h{i}", prompt_of(700 + i, n), m) for i, (n, m) in enumerate(
            [(300, 9), (77, 5), (1000, 14), (33, 3), (520, 1), (2049, 6), (700, 40), (64, 64)])]
        with ThreadPoolExecutor(len(reqs)) as ex:
            outs = list(ex.map(lambda a: svc.generate(*a), reqs))
        for (rid, p, m), (toks, reason) in zip(reqs, outs):
            assert toks == pd_expected(p, m) and reason == "length", rid
        ready = svc.router()["replicas"][0]["ready"]["pools"]
        assert {name: info["pd"]["exch_hdr_np"] for name, info in ready.items()} == dict(
            prefill0=True, prefill1=True, decode=True)
    finally:
        assert svc.stop() == lifecycle.EXIT_OK, svc.output()[-3000:]
