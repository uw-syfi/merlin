"""The coded host tier's capacity (plan 71, service/host_codec_ctl.py): logical caps over physical budgets in the
replicated HostTier, the host_cap record on a coded pool (the RAM guard's physical units; the controller's both),
the leader's cap decisions from every rank's gathered usage, the router's record, and the decode-ahead targets the
prefill scheduler hands to its engines."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import host_codec_ctl as CC

from .test_host_budget import RecEng, spilled_tier

NORAW = 452_608


class CodedRecEng(RecEng):
    def __init__(self):
        super().__init__()
        self.phys = []

    def host_set_phys(self, units):
        self.phys.append(units)


def coded_layout(cap=130, phys=100, reserve=300, r=1.3):
    return dict(cap_units=cap, reserve_units=reserve, state_units=5, unit_bytes=NORAW,
                codec=dict(phys_units=phys, reserve_units=int(reserve * 1.6), r=r, r0=1.3, r_max=1.6, page=4096))


def test_raw_tiers_keep_the_plan_62_record():
    tr, host, io = spilled_tier()
    sched = SimpleNamespace(tries=[tr], eng=RecEng(), host_layout=dict(cap_units=200, reserve_units=300, state_units=5,
                                                                       unit_bytes=NORAW))
    assert CC.apply_cap(sched, dict(op="host_cap", cap_units=30)) == dict(cap_units=30, drops=3)
    assert not CC.coded(sched)


def test_guard_record_on_a_coded_tier_is_physical_and_drops_replicated():
    """The RAM guard's host_cap (cap_units = physical units): logical = floor(phys x r); two ranks' tiers holding the
    same entries drop the same ones (the bookkeeping stays identical), every engine takes both budgets."""
    ranks = []
    for _ in range(2):
        tr, host, io = spilled_tier(n_entries=5, cap_units=200)
        sched = SimpleNamespace(tries=[tr], eng=CodedRecEng(), host_layout=coded_layout(cap=200, phys=154, r=1.3))
        ranks.append((sched, host))
    for sched, host in ranks:
        r = CC.apply_cap(sched, dict(op="host_cap", cap_units=30))  # 30 physical units -> 39 logical
        assert r == dict(cap_units=39, phys_units=30, drops=2, r=1.3)
        assert host.cap_units == 39 and sched.eng.caps == [39] and sched.eng.phys == [30]
        assert sched.host_layout["cap_units"] == 39 and sched.host_layout["codec"]["phys_units"] == 30
    assert [e.hs for e in ranks[0][1].entries] == [e.hs for e in ranks[1][1].entries]
    # the controller's record: both numbers
    sched, host = ranks[0]
    r = CC.apply_cap(sched, dict(op="host_cap", cap_units=60, phys_units=40))
    assert r["cap_units"] == 60 and r["phys_units"] == 40 and r["r"] == 1.5 and host.cap_units == 60
    with pytest.raises(ValueError, match="physical"):
        CC.apply_cap(sched, dict(op="host_cap", cap_units=60, phys_units=301))
    with pytest.raises(ValueError, match="logical"):
        CC.apply_cap(sched, dict(op="host_cap", cap_units=481, phys_units=300))
    with pytest.raises(ValueError, match="logical"):
        CC.apply_cap(sched, dict(op="host_cap", cap_units=5, phys_units=40))


def test_want_cap_lowers_at_once_raises_slowly_and_ignores_empty_ranks():
    hl = coded_layout(cap=130, phys=100)
    U = NORAW
    low = 0.05 * 130 * U
    assert CC.want_cap(hl, [[0.7 * low, low, 0, 0]]) is None  # under MIN_FILL: no evidence yet
    full = 120 * U
    # f 0.70 on the worst rank: target 0.97 / 0.70 x 100 = 138 -> raise by at most 2 % (132)
    w = CC.want_cap(hl, [[0.65 * full, full, 0, 0], [0.70 * full, full, 0, 0]])
    assert w == dict(cap_units=132, phys_units=100, f=0.7, ranks=2)
    # f 0.80: target 121 < 130: lower at once
    assert CC.want_cap(hl, [[0.80 * full, full, 0, 0]])["cap_units"] == 121
    # within the hysteresis: nothing
    assert CC.want_cap(hl, [[0.97 / 1.3 * full, full, 0, 0]]) is None
    # an overflowed heap: down >= 2 % whatever f says
    assert CC.want_cap(hl, [[0.70 * full, full, 1, 0]])["cap_units"] == 127
    # clamps: r_max and r_min
    assert CC.want_cap(coded_layout(cap=160, phys=100), [[0.30 * full, full, 0, 0]]) is None  # at r_max 1.6
    assert CC.want_cap(hl, [[1.5 * full, full, 0, 0]])["cap_units"] == 100


def test_router_turns_a_request_into_one_host_cap_record():
    from queue import SimpleQueue

    from merlin.serving.qwen3_8_flash_next.service.pd_runtime import PDRouter

    fake = SimpleNamespace(inboxes={3: SimpleQueue()}, counters={})
    PDRouter._prefill_host_cap_req(fake, 3, [dict(cap_units=77, phys_units=60)], 0.0)
    rec = json.loads(fake.inboxes[3].get())
    assert rec == dict(op="host_cap", rid=0, cap_units=77, phys_units=60) and fake.counters["host_cap_reqs"] == 1


# --------------------------------------------------------------------------------- the prefill scheduler, coded
def coded_pool(n_ranks=2, host_units=400):
    from merlin.serving.qwen3_8_flash_next.service.pd_prefill_sched import PDPrefillScheduler
    from merlin.serving.qwen3_8_flash_next.service.tests.fake_engine import UNIT_BYTES
    from merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_engine import fake_pool_profiles, make_engine

    pre, _ = fake_pool_profiles(tp=1, dp=2, kv_shards=1, prefill_blocks=129)
    pre = replace(pre, host_kv_bytes=host_units * UNIT_BYTES)
    ranks, events = [], []
    for r in range(n_ranks):
        eng, ecfg = make_engine(pre, "prefill", r, n_ranks, log=lambda *a: None)
        base = eng.host_layout

        def layout(base=base):
            hl = base()
            return dict(hl, reserve_units=hl["cap_units"],
                        codec=dict(phys_units=int(hl["cap_units"] / 1.3), reserve_units=int(hl["cap_units"] * 1.6),
                                   r=1.3, r0=1.3, r_max=1.6, page=4096))

        eng.host_layout = layout
        eng.phys, eng.prefetches, eng.usage = [], [], dict(phys_bytes=0, logical_bytes=0, overflow_bytes=0,
                                                           raw_records=0)
        eng.host_set_phys = eng.phys.append
        eng.host_prefetch = lambda g, t, eng=eng: eng.prefetches.append((g, [(list(h), s) for h, s in t]))
        eng.host_codec_usage = lambda eng=eng: dict(eng.usage)
        eng.host_codec_stats = lambda: dict(puts=0)
        sched = PDPrefillScheduler(eng, ecfg, profile=pre, max_num_seqs=pre.max_num_seqs,
                                   max_batch_tokens=pre.max_batch_tokens, exporter=lambda *a, **k: None, rank=r,
                                   emit=(lambda kind, items, t: events.append((kind, items))) if r == 0 else None)
        ranks.append((sched, eng))
    return ranks, events, UNIT_BYTES


def test_coded_pool_applies_records_and_the_leader_requests_caps():
    from merlin.serving.qwen3_8_flash_next.service.pd_rank import parse_pd_records
    from merlin.serving.qwen3_8_flash_next.service.protocol import join_records

    ranks, events, U = coded_pool()
    assert all(CC.coded(s) for s, _ in ranks)
    guard = json.dumps(dict(op="host_cap", rid=0, cap_units=300), separators=(",", ":")).encode()
    for sched, eng in ranks:
        sched.apply(parse_pd_records(join_records([guard])))
        assert sched.host_layout["cap_units"] == 390 and eng.phys == [300]
        assert all(tr.host.cap_units == 390 for tr in sched.tries)
    # the gather: rank 1 codes worse (f 0.8) -> the leader asks for 0.97 / 0.8 x 300 = 363
    per = [[0.70 * 380 * U, 380 * U, 0, 0], [0.80 * 380 * U, 380 * U, 0, 0]]
    lead = ranks[0][0]
    lead.gather = lambda rows: [[per[0]], [per[1]]]
    lead._codec_gather()
    assert events == [("host_cap_req", [dict(cap_units=363, phys_units=300)])]
    lead._codec_gather()  # in flight: no second request
    assert len(events) == 1
    rec = json.dumps(dict(op="host_cap", rid=0, cap_units=363, phys_units=300), separators=(",", ":")).encode()
    for sched, eng in ranks:
        sched.apply(parse_pd_records(join_records([rec])))
        assert sched.host_layout["cap_units"] == 363 and sched.host_layout["codec"]["r"] == 1.21
    st = lead.stats()["host_codec"]
    assert st["requests"][0]["cap_units"] == 363 and st["applied"][-1]["cap_units"] == 363


def test_scheduler_hands_queued_host_targets_to_the_decode_ahead():
    ranks, _, _ = coded_pool(n_ranks=1)
    sched, eng = ranks[0]
    he = [SimpleNamespace(hbs=[10 + k, 20 + k], hs=k) for k in range(6)]
    seqs = [SimpleNamespace(target=k % 2, memo={k % 2: [0, None, 0, he[k % 6] if k < 10 else None]})
            for k in range(12)]
    seqs.append(SimpleNamespace(target=0, memo={}))  # not looked up yet: no target, and no trie walk for it
    sched.waiting = seqs
    sched._lookup = None  # never called (memoized matches only)
    sched._host_prefetch()
    got = dict(eng.prefetches)
    # group 0: requests 0, 2, 4, 6 (entries 0, 2, 4, 0 -> 0 once), 8 (entry 2 again): at most PREFETCH_ENTRIES
    assert got[0] == [([10, 20], 0), ([12, 22], 2), ([14, 24], 4)]
    assert got[1] == [([11, 21], 1), ([13, 23], 3), ([15, 25], 5)]
