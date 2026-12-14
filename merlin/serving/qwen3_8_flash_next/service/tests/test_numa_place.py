"""Plan 57 Job E on CPU: NUMA placement of the P/D service (numa_place). The core table from neuron-ls, the
supervisor's plan (per rank its node, per prefill pool its arena end), a rank's CPUs and memory policy, the arena
halves bound to their nodes and prefaulted, and the allocator's top end."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import stat
from types import SimpleNamespace

import pytest

from merlin.serving.qwen3_8_flash_next.service import numa_place as NP
from merlin.serving.qwen3_8_flash_next.service import pd_arena


def online_nodes() -> list:
    try:
        return NP.parse_cpulist(open("/sys/devices/system/node/online").read().strip())
    except OSError:
        return [0]


def fake_neuron_ls(tmp_path, devices) -> str:
    """An executable printing `neuron-ls -j` JSON for devices [(cores, node)]."""
    rows = [dict(neuron_device=i, numa_node=str(node), neuroncore_ids=list(cores),
                 cpu_affinity=NP.fmt_cpulist(NP.node_cpus(node))) for i, (cores, node) in enumerate(devices)]
    p = tmp_path / "neuron-ls"
    p.write_text("#!/bin/sh\ncat <<'EOF'\n" + json.dumps(rows) + "\nEOF\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def groups():
    g = lambda i, name, role, cores: SimpleNamespace(index=i, name=name, role=role, cores=tuple(cores))  # noqa: E731
    return [g(0, "prefill0", "prefill", range(0, 4)), g(1, "prefill1", "prefill", range(4, 8)),
            g(2, "decode", "decode", range(8, 16))]


def test_cpulists_round_trip():
    assert NP.parse_cpulist("0-3,8, 10-11") == [0, 1, 2, 3, 8, 10, 11] and NP.parse_cpulist("") == []
    assert NP.fmt_cpulist([11, 0, 1, 2, 3, 8, 10]) == "0-3,8,10-11"


def test_plan_puts_each_rank_on_its_devices_node_and_the_prefill_pools_on_arena_ends(tmp_path, monkeypatch):
    """trn2-like: prefill0's chip on node 1, prefill1's on node 0, decode on both. The plan's rank placement is the
    core's node and CPUs; the arena's low half is prefill0's node, the high half prefill1's (it allocates from the
    top). Off by the profile, by FLASHNEXT_NUMA_PLACE=0, and (reported) when neuron-ls fails."""
    nodes = online_nodes()
    a, b = nodes[-1], nodes[0]
    monkeypatch.setenv("FLASHNEXT_NEURON_LS", fake_neuron_ls(tmp_path, [(range(0, 4), a), (range(4, 8), b),
                                                                         (range(8, 12), b), (range(12, 16), a)]))
    monkeypatch.delenv(NP.ENV, raising=False)
    sp = NP.plan_service(SimpleNamespace(numa_place=True), groups(), log=lambda *x: None)
    assert sp.on and sp.rank(2) == (a, tuple(NP.node_cpus(a))) and sp.rank(5)[0] == b and sp.rank(13)[0] == a
    rep = sp.report()
    assert rep["pools"] == dict(prefill0=[a], prefill1=[b], decode=sorted({a, b}))
    if a != b:
        assert sp.arena_nodes == [a, b] and sp.arena_top == {0: False, 1: True}
        assert rep["ranks_per_node"] == {str(a): 8, str(b): 8}
    else:  # one node: nothing to split
        assert sp.arena_nodes == [] and sp.arena_top == {}
    assert not NP.plan_service(SimpleNamespace(numa_place=False), groups()).on
    monkeypatch.setenv(NP.ENV, "0")
    off = NP.plan_service(SimpleNamespace(numa_place=True), groups())
    assert not off.on and off.rank(2) is None and off.reason == f"{NP.ENV}=0"
    monkeypatch.delenv(NP.ENV)
    monkeypatch.setenv("FLASHNEXT_NEURON_LS", str(tmp_path / "missing"))
    off = NP.plan_service(SimpleNamespace(numa_place=True), groups(), log=lambda *x: None)
    assert not off.on and "neuron-ls" in off.reason


def _eperm(*a, **kw):
    raise PermissionError(1, "Operation not permitted")


def _placed(placement, q, seccomp=False):
    if seccomp:  # Docker's default seccomp profile without CAP_SYS_NICE (j273): the mempolicy calls are refused
        NP.set_mempolicy = NP.get_mempolicy = NP.mbind = _eperm
    rep = NP.place_rank(placement)
    q.put((rep, sorted(os.sched_getaffinity(0)), None if seccomp else NP.get_mempolicy()))


def _in_child(placement, seccomp=False):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_placed, args=(placement, q, seccomp))
    p.start()
    out = q.get(timeout=60)
    p.join(30)
    return out


def test_a_rank_takes_its_nodes_cpus_and_a_preferred_policy():
    """place_rank in a fresh process: CPUs = its node's CPUs it was allowed, MPOL_PREFERRED on the node (no
    NUMA-balancing scan: the policy lacks MPOL_F_MOF); a node none of whose CPUs it may use is reported, untouched."""
    allowed = os.sched_getaffinity(0)
    node = next(n for n in online_nodes() if set(NP.node_cpus(n)) & allowed)
    rep, cpus, pol = _in_child((node, tuple(NP.node_cpus(node))))
    assert rep["error"] is None and rep["node"] == node and rep["policy"] == f"preferred:{node}", rep
    assert set(cpus) == set(NP.node_cpus(node)) & allowed and pol == ("preferred", [node])
    other = [n for n in online_nodes() if not set(NP.node_cpus(n)) & allowed]
    if other:
        rep, cpus, pol = _in_child((other[0], tuple(NP.node_cpus(other[0]))))
        assert "CPUs allowed" in rep["error"] and set(cpus) == allowed and pol[0] == "default", rep
    rep, _, _ = _in_child(None)  # no placement: the report only
    assert rep["node"] is None and rep["policy"] == "default" and rep["error"] is None


def test_a_rank_refused_the_mempolicy_calls_reports_what_it_got():
    """In a container whose seccomp refuses set_mempolicy / get_mempolicy (j273's image): the rank stays pinned to
    its node's CPUs and reports that node, no policy (unreadable, not the "preferred" it asked for) and both errors."""
    allowed = os.sched_getaffinity(0)
    node = next(n for n in online_nodes() if set(NP.node_cpus(n)) & allowed)
    rep, cpus, _ = _in_child((node, tuple(NP.node_cpus(node))), seccomp=True)
    assert rep["node"] == node and set(cpus) == set(NP.node_cpus(node)) & allowed, rep
    assert rep["policy"] is None and rep["cpus"] == NP.fmt_cpulist(cpus), rep
    assert "set_mempolicy: PermissionError" in rep["error"] and "get_mempolicy: PermissionError" in rep["error"], rep


def test_unbound_arena_halves_are_placed_by_first_touch_from_their_nodes(monkeypatch):
    """mbind refused (a container's seccomp): ArenaPlacement still prefaults every page, from threads pinned to each
    half's node, so first touch (default policy: local) puts the half there; the report says so. Halves on a node
    none of whose CPUs this process may use are reported unpinned (the test runs under taskset)."""
    monkeypatch.setattr(NP, "mbind", _eperm)
    nodes = online_nodes()
    lo, hi = nodes[0], nodes[-1]
    arenas = pd_arena.create(2, 64 * pd_arena.UNIT)
    logs = []
    try:
        ap = NP.ArenaPlacement(arenas, [lo, hi], threads=2, log=logs.append)
        ap.start()
        rep = ap.join()
        assert not rep["bound"] and rep["placed"] == "first-touch" and rep["populated"] == 2 * 64 * pd_arena.UNIT, rep
        assert rep["errors"] == ["bind: PermissionError: [Errno 1] Operation not permitted"], rep
        assert rep["done_s"] is not None and rep["wait_s"] is not None and rep["s"] >= rep["done_s"], rep
        assert "first touch" in logs[0] and logs[-1].startswith("arena NUMA placement: "), logs
        allowed = os.sched_getaffinity(0)
        for n in {lo, hi}:
            assert rep["pinned"][str(n)] == bool(set(NP.node_cpus(n)) & allowed), rep
        assert all(pd_arena.touched_bytes(a) >= a.nbytes for a in arenas)
        maps = open("/proc/self/numa_maps").read().splitlines()
        for a in arenas:  # unbound: one VMA per arena, its pages per node (each pinned half's pages on its node)
            import ctypes
            import re

            base = ctypes.addressof(ctypes.c_char.from_buffer(a.mm))
            half = a.nbytes // 2 // 4096 * 4096
            line = next(x for x in maps if x.startswith(format(base, "x") + " "))
            assert "bind:" not in line, line
            per = {int(n): int(c) for n, c in re.findall(r" N(\d+)=(\d+)", line)}
            assert sum(per.values()) == a.nbytes // 4096, line
            want = {}
            for node, pages in ((lo, half // 4096), (hi, (a.nbytes - half) // 4096)):
                if rep["pinned"][str(node)]:
                    want[node] = want.get(node, 0) + pages
            for node, pages in want.items():
                assert per.get(node, 0) >= pages, (line, want)
    finally:
        for a in arenas:
            a.close()
            os.close(a.fd)


def test_arena_halves_are_bound_to_their_nodes_and_prefaulted():
    """ArenaPlacement: each arena's low half on nodes[0], high half on nodes[1] (mbind on the shared mapping: the
    memfd's policy), every page committed (st_blocks) by the background prefault; /proc numa_maps shows it."""
    nodes = online_nodes()
    lo, hi = nodes[0], nodes[-1]
    arenas = pd_arena.create(2, 64 * pd_arena.UNIT)
    try:
        ap = NP.ArenaPlacement(arenas, [lo, hi], threads=2, log=lambda *x: None)
        ap.start()
        rep = ap.join()
        assert rep["bound"] and not rep["errors"] and rep["populated"] == 2 * 64 * pd_arena.UNIT, rep
        assert rep["placed"] == "bind", rep
        assert all(pd_arena.touched_bytes(a) >= a.nbytes for a in arenas)
        maps = open("/proc/self/numa_maps").read().splitlines()
        for a in arenas:
            import ctypes

            base = ctypes.addressof(ctypes.c_char.from_buffer(a.mm))
            half = a.nbytes // 2 // 4096 * 4096
            for addr, node in ((base, lo), (base + half, hi)):
                line = next(x for x in maps if x.startswith(format(addr, "x") + " "))
                assert f"bind:{node}" in line and f"N{node}=" in line, line
    finally:
        for a in arenas:
            a.close()
            os.close(a.fd)


def test_the_allocator_hands_out_both_ends():
    """ExtentAllocator.alloc(top=True): the highest free run's top units; the two ends share the capacity, frees
    coalesce, the invariants hold; top_water_units reports the top end's mark."""
    al = pd_arena.ExtentAllocator(100, unit=1)
    a = al.alloc(10)
    b = al.alloc(20, top=True)
    assert a == (0, 10) and b == (80, 20)
    c = al.alloc(70, top=True)
    assert c == (10, 70) and al.alloc(1) is None and al.alloc(1, top=True) is None
    al.check()
    al.free(80)
    assert al.alloc(5, top=True) == (95, 5) and al.alloc(5) == (80, 5)
    al.check()
    for off in (0, 10, 95, 80):
        al.free(off)
    al.check()
    st = al.stats()
    assert al.used == 0 and st["high_water_units"] == 85 and st["top_water_units"] == 90, st


@pytest.mark.parametrize("top", [False, True])
def test_random_two_ended_allocation_keeps_the_invariants(top):
    import random

    rng = random.Random(5)
    al = pd_arena.ExtentAllocator(500, unit=1)
    live = []
    for _ in range(3000):
        if live and rng.random() < 0.45:
            al.free(live.pop(rng.randrange(len(live)))[0])
        else:
            e = al.alloc(rng.randint(1, 40), top=top and rng.random() < 0.5)
            if e is not None:
                live.append(e)
        al.check()
    spans = sorted(live)
    assert all(x[0] + x[1] <= y[0] for x, y in zip(spans, spans[1:]))
