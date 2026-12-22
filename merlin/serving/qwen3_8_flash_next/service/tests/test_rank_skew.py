"""Plan 57 Job E: the cross-rank host skew's attribution on CPU. pd_prefill_sched.rank_skew turns one step's
gathered rank rows (RANK_FIELDS) into its rank_spread skew fields (the slowest rank by host time and the op that
made it slow); pd16_job.rank_skew_summary averages them per pool for summary.json."""

from __future__ import annotations

import pytest

from merlin.serving.qwen3_8_flash_next.service import pd16_job as J
from merlin.serving.qwen3_8_flash_next.service import pd_prefill_sched as PS


def row(step, pre=20.0, build=30.0, between=10.0, restore=0.0, spill=0.0, export=5.0, ple=8.0, h2d=4.0, ac=6.0,
        wait=0.0, ids=1.0, gather=4.0, decode=2.0, minflt=100, majflt=0, export_mb=0.0, export_host=0.0):
    r = dict(step=step, pw_ms=800.0, step_ms=820.0, cpu_ms=900.0, gc_n=0, gc_ms=0.0, gc_max_ms=0.0, gc_full=1,
             build_ms=build, pre_ms=pre, between_ms=between, restore_ms=restore, spill_ms=spill, export_ms=export,
             build_ple_ms=ple, build_h2d_ms=h2d, ac_ms=ac, ple_wait_ms=wait, ple_ids_ms=ids, ple_gather_ms=gather,
             ple_decode_ms=decode, minflt=minflt, majflt=majflt, export_mb=export_mb, export_host_ms=export_host)
    assert list(r) == list(PS.RANK_FIELDS)
    return list(r.values())


@pytest.mark.parametrize("slow, op, excess", [
    (dict(pre=170.0, restore=150.0), "restore", 150.0),
    (dict(pre=120.0, spill=100.0), "spill", 100.0),
    (dict(pre=95.0, export=80.0), "export_begin", 75.0),
    (dict(between=130.0), "between", 120.0),
    (dict(build=90.0, ple=68.0), "build_ple", 60.0),
    (dict(build=60.0, h2d=34.0), "build_h2d", 30.0),
    (dict(build=75.0), "build_other", 45.0),
    (dict(pre=60.0), "pre_other", 40.0),
    (dict(ac=56.0), "ac", 50.0),
])
def test_the_slowest_rank_is_attributed_to_its_op(slow, op, excess):
    vals = [row(7) for _ in range(15)] + [row(7, **slow)]
    sk = PS.rank_skew(vals)
    assert sk["host_slow_rank"] == 15 and sk["slow_op"] == op and sk["slow_op_ms"] == pytest.approx(excess), sk
    base = dict(pre=20.0, build=30.0, between=10.0, ac=6.0)  # host = pre + build + between + ac
    assert sk["skew"][op] == pytest.approx(excess) and sk["host_max"] - sk["host_med"] == pytest.approx(
        sum(v - base[k] for k, v in slow.items() if k in base))
    others = {k: v for k, v in sk["skew"].items() if k != op}
    assert all(v >= 0 for v in others.values()) and set(sk["skew"]) == set(PS.SKEW_OPS)


def test_maxima_and_medians_over_every_rank():
    vals = [row(3, between=b, ple=p, h2d=h, wait=w) for b, p, h, w in
            [(10, 8, 4, 0.1), (12, 9, 5, 0.2), (40, 7, 4, 3.0), (11, 8, 30, 0.0)]]
    sk = PS.rank_skew(vals)
    assert sk["between_max"] == 40 and sk["between_med"] == 11.5 and sk["build_ple_max"] == 9
    assert sk["build_h2d_max"] == 30 and sk["ple_wait_max"] == 3.0


def test_summary_per_pool():
    def entry(step, vals):
        return dict(step=step, pre_max=max(v[9] for v in vals), pre_med=20.0, **PS.rank_skew(vals))

    restore = [row(1) for _ in range(3)] + [row(1, pre=120.0, restore=100.0)]
    between = [row(2) for _ in range(3)] + [row(2, between=60.0)]
    states = [dict(prefill=dict(prefill0=dict(rank_spread=[entry(1, restore), entry(2, between)]),
                                prefill1=dict(rank_spread=[dict(step=1, pre_max=1.0, pre_med=1.0)])))]
    sk = J.rank_skew_summary(states)
    assert list(sk) == ["prefill0"]  # prefill1's entries predate the fields
    s = sk["prefill0"]
    assert s["steps"] == 2 and s["slow_op"] == dict(restore=dict(share=0.5, excess_ms=100.0),
                                                    between=dict(share=0.5, excess_ms=50.0))
    assert s["host_skew_ms"] == pytest.approx((100.0 + 50.0) / 2) and s["pre_skew_ms"] == pytest.approx(50.0)
    assert s["skew_ms"]["restore"] == 50.0 and s["skew_ms"]["between"] == 25.0 and s["between_max_ms"] == 35.0
    # the per-rank detail: PLE split maxima, faults, the exporting steps; the leader's NUMA rates, one per interval
    assert s["ple_split_max_ms"] == dict(ids=1.0, gather=4.0, decode=2.0) and s["export_steps"] == 0.0
    assert s["minflt"]["max"] == 100 and s["majflt_max"] == 0 and s["export_host_max_ms"] is None
    exp = [row(3) for _ in range(3)] + [row(3, between=50.0, export_mb=300.0, export_host=44.0, minflt=9000)]
    nb = [dict(t=10.0, s=20.0, hint_faults_per_s=4000, hint_local_share=0.9, migrated_per_s=300, pte_updates_per_s=8000),
          dict(t=30.0, s=20.0, hint_faults_per_s=2000, hint_local_share=0.9, migrated_per_s=100, pte_updates_per_s=4000)]
    pool = dict(rank_spread=[entry(1, restore), entry(3, exp)], numa_balance=nb)
    s = J.rank_skew_summary([dict(prefill=dict(prefill0=pool)), dict(prefill=dict(prefill0=pool))])["prefill0"]
    assert s["export_steps"] == 0.5 and s["export_host_max_ms"] == 44.0 and s["export_mb_max"] == 300.0
    assert s["minflt"]["max"] == 9000 and s["numa_balance"] == dict(intervals=2, hint_faults_per_s=3000.0,
                                                                    hint_local_share=0.9, migrated_per_s=200.0,
                                                                    pte_updates_per_s=6000.0)


def test_per_rank_detail_names_the_exporters_and_the_fault_spike():
    """prof-258's asks: per-rank build (not only the max), the PLE split, page faults, and the exporting ranks with
    the bytes they wrote (largest export host time first); ranks without export work are not exporters."""
    vals = [row(9, build=30.0 + r) for r in range(16)]
    vals[5] = row(9, build=95.0, gather=60.0, minflt=250_000, majflt=3)  # a gather spike with a fault storm
    vals[12] = row(9, between=48.0, export_mb=212.5, export_host=46.0)
    vals[13] = row(9, between=40.0, export_mb=212.5, export_host=41.0)
    sk = PS.rank_skew(vals)
    pr = sk["per_rank"]
    assert pr["build"][5] == 95.0 and pr["build"][3] == 33.0 and len(pr["build"]) == 16
    assert pr["ple_gather"][5] == 60.0 and pr["ple_ids"][0] == 1.0 and pr["minflt"][5] == 250_000
    assert sk["minflt_max"] == 250_000 and sk["minflt_med"] == 100 and sk["majflt_max"] == 3
    assert sk["exporters"] == [[12, 212.5, 46.0], [13, 212.5, 41.0]] and sk["export_mb_max"] == 212.5
    assert pr["host"][12] == pytest.approx(20.0 + 30.0 + 48.0 + 6.0)


def test_rows_of_an_older_width_skip_the_per_rank_detail():
    vals = [row(4)[:18] for _ in range(4)]
    sk = PS.rank_skew(vals)
    assert "per_rank" not in sk and "exporters" not in sk and sk["host_slow_rank"] == 0
