"""The coded host tier's capacity (plan 71; EngineConfig.host_codec, neuron/engine/host_codec.py).

Two budgets per prefill rank. The replicated HostTier (prefix_cache.py) counts LOGICAL units exactly as before (a
block = 1 unit, a state = state_units), identical on every rank, so its spills and drops stay deterministic. Each
rank's coded store holds PHYSICAL bytes (coded records in 4 KiB pages), which differ per rank. The logical cap is
the physical budget times r:

    cap_units = floor(phys_units x r)

phys_units is the RAM guard's tier per rank (host_budget.py; its record op host_cap carries cap_units = physical
units on a coded tier, and every rank takes logical = floor(phys x r) with the current r, R0 at start). r moves with
what the ranks measure: every RANK_GATHER_EVERY carrying steps each rank's (physical bytes, logical bytes) go round
the pool (pd_prefill_sched: one gloo all_gather); the leader computes

    f = max over ranks with >= MIN_FILL of the cap in use (physical / logical)    (the worst coded fraction)
    target = floor(TARGET x phys_units / f), within [R_MIN, R_MAX] x phys_units

and, when it differs, asks the router (leader event `host_cap_req`) for a host_cap record carrying both numbers; every
rank applies it at the same step boundary (`apply_cap`: HostTier.set_cap drops entries in victim order, then the
engines' HostKV.set_cap / set_phys). Lower at once, raise by at most RAISE per update. A rank whose heap is full
before the cap comes down spills into an overflow outside the heap (counted in the store's stats; it raises f).
"""

from __future__ import annotations

from . import host_budget

TARGET = 0.97  # physical use at a full logical cap, worst rank
RAISE = 1.02  # at most +2 % per update
MIN_FILL = 0.10  # a rank's fraction counts once it holds this share of the logical cap
HYST = 0.005  # no request for a change smaller than this


def coded(sched) -> bool:
    hl = getattr(sched, "host_layout", None)
    return hl is not None and hl.get("codec") is not None


def apply_cap(sched, rec: dict) -> dict | None:
    """Record op host_cap on every rank of a prefill pool. Raw tiers: host_budget.apply_host_cap. Coded tiers: rec
    without phys_units is the RAM guard's (cap_units = physical units; logical = floor(phys x current r)); with
    phys_units (the controller's) both are given."""
    hl = sched.host_layout
    if hl is None:
        return None
    cod = hl.get("codec")
    if cod is None:
        return host_budget.apply_host_cap(sched, int(rec["cap_units"]))
    if rec.get("phys_units") is None:
        phys = int(rec["cap_units"])
        units = int(phys * cod["r"])
    else:
        phys, units = int(rec["phys_units"]), int(rec["cap_units"])
    if not 0 < phys <= hl["reserve_units"]:
        raise ValueError(f"host_cap: {phys} physical units outside (0, {hl['reserve_units']}]")
    if not hl["state_units"] < units <= cod["reserve_units"]:
        raise ValueError(f"host_cap {units} logical units outside ({hl['state_units']}, {cod['reserve_units']}]")
    drops = sum(tr.host.set_cap(units) for tr in sched.tries if tr.host is not None)
    sched.eng.host_set_cap(units)
    sched.eng.host_set_phys(phys)
    sched.host_layout = dict(hl, cap_units=units, codec=dict(cod, phys_units=phys, r=round(units / phys, 4)))
    return dict(cap_units=units, phys_units=phys, drops=drops, r=round(units / phys, 4))


def want_cap(hl: dict, per_rank) -> dict | None:
    """The leader's decision from every rank's [phys_bytes, logical_bytes, overflow_bytes, raw_records]: dict(
    cap_units, phys_units, f, ranks) to request, or None to keep the cap."""
    cod = hl["codec"]
    P, U, cur = int(cod["phys_units"]), int(hl["unit_bytes"]), int(hl["cap_units"])
    fs = [p / lg for p, lg, *_ in per_rank if lg >= MIN_FILL * cur * U and lg > 0]
    if not fs:
        return None
    f = max(fs)
    lo, hi = int(P * cod.get("r_min", 1.0)), min(int(P * cod["r_max"]), int(cod["reserve_units"]))
    target = max(lo, min(hi, int(TARGET * P / f)))
    if any(o > 0 for _, _, o, *_ in per_rank):  # a heap overflowed: come down at least 2 %
        target = min(target, int(cur * 0.98))
    if target < cur * (1 - HYST):
        new = max(lo, target)
    elif target > cur * (1 + HYST):
        new = min(target, int(cur * RAISE))
    else:
        return None
    if new == cur or new <= hl["state_units"]:
        return None
    return dict(cap_units=new, phys_units=P, f=round(f, 4), ranks=len(fs))
