"""glm-agentx-uc-c64 plan 17: the host prefix tier's node budgets (PrefixCache host_node_bytes) and the host-memory checks
and lines (service/host_memory.py). Pure Python on CPU; j26's memory numbers are sar's (GiB)."""

from __future__ import annotations

import types

import pytest

from merlin.serving.glm5_flash.service import frontend as F
from merlin.serving.glm5_flash.service import host_memory as M
from merlin.serving.glm5_flash.service import pd_roles
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, PrefixCache
from merlin.serving.glm5_flash.tests import test_plan44_host_pool as P44

GIB = 2 ** 30
DEP, P = "AGENTX_UC_C64", "AGENTX_UC_C64_PD_P"
KEPT = int(S.HOST_KEEP_GB * 32)  # GiB of freed tier memory the pool keeps
POOL = int(S.AGENTX_UC_C64_PD_P_HOST_POOL_GB)  # (the tests follow the profile's size)
NODES = (1, 1, 0, 0)
COST = 10 * P44.HPAGE + P44.HSNAP  # a 20,000-token entry


def cache(node=None, pool=None, cap=10 ** 6, pages=32) -> PrefixCache:
    kw = {} if node is None else dict(host_node_bytes=node, host_nodes=NODES)
    return PrefixCache(4, pages * PAGE, 4, host_bytes=cap, page_bytes=P44.HPAGE, snap_bytes=P44.HSNAP,
                       host_pool_bytes=pool, **kw)


# ---------------------------------------------------------------------------------------------- the node budgets
def test_a_full_node_drops_its_own_oldest_and_leaves_the_other_alone():
    c = cache(node=3 * COST, pool=6 * COST)
    first = P44._spilled(c, 1, 1, 2)[1]  # the oldest entry of all, on the other node
    a = P44._spilled(c, 2, 2, 0)[1]
    P44._spilled(c, 3, 3, 1), P44._spilled(c, 4, 4, 1)
    assert c.host_used == [COST, 2 * COST, COST, 0] and not c.stats["host_node_drops"]
    P44._spilled(c, 5, 5, 1)  # node 1 full: group 0's entry is its oldest
    assert c.host_used == [0, 3 * COST, COST, 0] and c.stats["host_node_drops"] == 1
    assert a.hid not in c.hosts[0] and first.hid in c.hosts[2]
    assert c.stats["host_pool_drops"] == 0
    c.check()


def test_the_pool_budget_alone_lets_one_node_hold_it_all():
    """What the node budgets prevent."""
    for node, want in ((None, 6 * COST), (3 * COST, 3 * COST)):
        c = cache(node=node, pool=6 * COST)
        for i in range(8):
            P44._spilled(c, i + 1, i + 1, i % 2)
        assert sum(c.host_used[:2]) == want and c.host_used[2:] == [0, 0]
        c.check()


def test_the_entry_being_reloaded_is_never_dropped_by_the_node_budget():
    """Plan 8's kept entry: a spill that fits its node only without it is skipped, and nothing is dropped. On the other
    node the kept entry does not count."""
    c = cache(node=2 * COST - 1)
    _, keep = P44._spilled(c, 1, 1, 0)
    for g, stays in ((1, 0), (2, COST)):
        e = P44._idle(c, 10 + g, 10 + g, g)
        c._spill(e, keep=keep)
        assert c.host_used[g] == stays and keep.hid in c.hosts[0] and not c.stats["host_drops"]
    c.check()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_budgets_hold_after_every_op_and_every_rank_decides_alike(seed):
    kw = dict(dp=4, arena=48, snaps=3, host=40000, pool=70000)
    a, b = P44._cache(**kw), P44._cache(**kw, memo=False)
    for c in (a, b):
        c.host_node_bytes, c.host_nodes = 35000, NODES
        c.stats["host_node_drops"] = 0
        check, c.checked = c.check, 0
        take = c.take_ops

        def take_ops(c=c, take=take, check=check):
            check()
            c.checked += 1
            return take()

        c.take_ops = take_ops
    assert P44._drive(a, seed) == P44._drive(b, seed)
    assert a.checked and a.stats["host_node_drops"] == b.stats["host_node_drops"] > 0


def test_budgets_that_never_bind_change_no_decision():
    a, b = P44._cache(pool=70000), P44._cache(pool=70000)
    b.host_node_bytes, b.host_nodes = 10 ** 9, NODES
    b.stats["host_node_drops"] = 0
    assert P44._drive(a) == P44._drive(b) and b.stats.pop("host_node_drops") == 0
    assert a.stats == b.stats


def test_the_served_budgets(monkeypatch):
    monkeypatch.setattr(S, "MTP_K", 1)
    p = S.PROFILES[P]
    cfg = S.prefix_config(S.engine_config(prof=p), p)
    assert (cfg["host_bytes"], cfg["host_node_bytes"], cfg["host_pool_bytes"]) == (POOL * GIB // 16, POOL * GIB // 16, POOL * GIB // 8)
    assert cfg["host_nodes"] == NODES and 2 * p.host_node_gb == p.host_pool_gb == POOL
    with_node = {n for n, q in S.PROFILES.items() if q.host_node_gb is not None}
    assert with_node == {q.pd[0] for q in S.PROFILES.values() if q.pd and q.name.startswith("AGENTX_UC_C64")}
    c32 = S.PROFILES["AGENTX_UC_C32_PD_P"]
    assert "host_node_bytes" not in S.prefix_config(S.engine_config(prof=c32), c32)


# ---------------------------------------------------------------------------------------------- the checks
def test_j26_is_refused_at_both_checks_and_the_new_tier_is_not():
    import dataclasses

    p = S.PROFILES[P]
    old = dataclasses.replace(p, host_pool_gb=1024.0, host_node_gb=512.0)
    for avail, ready in ((1300, False), (1088, True)):  # its log's line; sar at its ready line
        halves = {0: avail * GIB // 2, 1: avail * GIB // 2}
        with pytest.raises(RuntimeError, match="too little"):
            S.host_memory_check(old, avail * GIB, halves, ready=ready)
        line = S.host_memory_check(p, avail * GIB, halves, ready=ready)
        assert ("at ready" in line) == ready and "node 1:" in line


def test_one_short_node_is_refused():
    p = S.PROFILES[P]
    with pytest.raises(RuntimeError, match=f"too little on a NUMA node; the largest host_node_gb .* is {POOL // 2 - 1}"):
        S.host_memory_check(p, 1300 * GIB, {0: 802 * GIB, 1: (POOL // 2 + KEPT // 2 + 74) * GIB}, ready=True)
    S.host_memory_check(p, 1300 * GIB, {0: 801 * GIB, 1: (POOL // 2 + KEPT // 2 + 75) * GIB}, ready=True)


def test_node_available_sums_to_the_hosts(tmp_path):
    for n, (free, file) in enumerate(((100, 50), (10, 40))):
        d = tmp_path / f"node{n}"
        d.mkdir()
        (d / "meminfo").write_text(f"Node {n} MemFree: {free} kB\nNode {n} Active(file): {file} kB\n"
                                   f"Node {n} Inactive(file):   0 kB\nNode {n} SReclaimable: 4 kB\n")
    nodes = M.node_meminfo(str(tmp_path))
    assert list(nodes) == [0, 1]
    got = M.node_available(200 * 1024, nodes)
    assert got == {0: 150 * 1024, 1: 50 * 1024} and M.node_available(5, {}) == {}


def _replica(node_of=None):
    cores = pd_roles.pool_cores(0, "prefill", 32, 8)
    node_of = node_of or pd_roles.core_node
    return types.SimpleNamespace(index=0, world=32, cores=cores, procs=[], pd=dict(
        role="prefill", place={c: {pd_roles.NODE_ENV: str(node_of(c))} for c in cores}))


def test_the_ranks_must_run_on_the_nodes_the_budgets_assume():
    p = S.PROFILES[P]
    M.check_nodes(p, _replica())
    with pytest.raises(RuntimeError, match="rank 0 .* runs on node 0, not 1"):
        M.check_nodes(p, _replica(lambda c: 1 - pd_roles.core_node(c)))
    r = _replica()
    r.pd["place"] = {}  # (neuron-ls failed: nothing is placed)
    with pytest.raises(RuntimeError, match="runs on node None"):
        M.check_nodes(p, r)
    M.check_nodes(S.PROFILES["AGENTX_UC_C32_PD_P"], r)  # (no node budget: no rule)


@pytest.mark.parametrize("avail, ok", [(1088, True), (POOL + 192, False)])
def test_the_service_is_not_ready_on_a_short_host(monkeypatch, avail, ok):
    monkeypatch.setattr(M, "meminfo", lambda *a: {"MemAvailable": avail * GIB})
    monkeypatch.setattr(M, "node_available", lambda a: {0: a // 2, 1: a // 2})
    monkeypatch.setattr(S, "stub_enabled", lambda: False)
    svc = F.Service.__new__(F.Service)
    svc.ready = svc.stopping = False
    svc.t0, svc.exit_code, svc.stop_event = 0.0, 0, None
    svc.prof, svc.replicas = S.PROFILES[DEP], [_replica()]
    svc.mark_ready()
    assert svc.ready is ok and svc.exit_code == (0 if ok else F.EXIT_WARMUP_FAILED)


# ---------------------------------------------------------------------------------------------- while serving
def _watch(states: list, prof=DEP):
    """states: (host GiB, node 0's, node 1's) per read."""
    it = iter(states)

    def read():
        a, n0, n1 = next(it)
        m = {n: {"MemFree": v * GIB, "Active(file)": 0, "Inactive(file)": 0} for n, v in ((0, n0), (1, n1))}
        return {"MemAvailable": a * GIB, "Shmem": 64 * GIB}, m

    return M.Watch(S.PROFILES[prof], [], read=read, parts=lambda r: {"prefill ranks": 900 * GIB})


def test_low_memory_lines():
    w = _watch([(300, 150, 150), (149, 75, 74), (148, 74, 74), (147, 74, 73), (260, 40, 220), (260, 130, 130)])
    out = w.poll(0.0)
    assert [x for x, _ in out] == [False] and "prefill ranks 900" in out[0][1] and "least 300 GiB" in out[0][1]
    assert w.poll(4.0) == []  # (one read per READ_EVERY_S)
    out = w.poll(5.0)
    assert [x for x, _ in out] == [True, False] and "LOW on the host: MemAvailable 149" in out[0][1]
    assert w.poll(10.0) == []  # (still low: a warning per LOW_EVERY_S)
    out = w.poll(36.0)
    assert [x for x, _ in out] == [True] and "147" in out[0][1]
    out = w.poll(70.0)  # one node alone
    assert "LOW on node 0:" in out[0][1] and "LOW on the host" not in out[0][1]
    out = w.poll(75.0)
    assert out[0] == (False, "host memory no longer low: MemAvailable 260 GiB (node 0: 130, node 1: 130)")


def test_only_checked_deployments_watch():
    w = _watch([], prof="AGENTX_UC_C32")
    assert not w.on and w.poll(0.0) == []


def test_components(tmp_path, monkeypatch):
    for pid, kb in (("11", 5), ("12", 7), ("77", 3), ("self", 2)):
        d = tmp_path / pid
        d.mkdir()
        (d / "status").write_text(f"Name: x\nRssAnon:\t {kb} kB\nRssFile: 9 kB\nRssShmem:\t 1 kB\n")
    (tmp_path / "meminfo").write_text("AnonPages: 100 kB\n")
    r = types.SimpleNamespace(pd=dict(role="prefill"), index=0,
                              procs=[types.SimpleNamespace(pid=11), types.SimpleNamespace(pid=12),
                                     types.SimpleNamespace(pid=13)])  # (13: already gone)
    got = {k: v // 1024 for k, v in M.components([r], str(tmp_path)).items()}
    assert got == {"prefill ranks": 12, "frontend": 2, "others here": 3, "elsewhere": 83}
    assert M.rss("11", str(tmp_path)) == (5 * 1024, 1024)


def test_every_c64_deployment_has_the_node_budgets_and_c32_keeps_its_tier():
    seen = 0
    for name, prof in S.PROFILES.items():
        if name.startswith("AGENTX_UC_C64") and prof.pd:
            p, seen = S.PROFILES[prof.pd[0]], seen + 1
            assert (p.host_pool_gb, p.host_node_gb, p.host_tier_gb) == (POOL, POOL / 2, POOL / 16), name
            assert (p.host_reserve_gb, p.host_ready_gb) == (400.0, 200.0), name
    assert seen
    c = S.PROFILES["AGENTX_UC_C32_PD_P"]
    assert (c.host_pool_gb, c.host_node_gb, c.host_tier_gb, c.host_ready_gb) == (512.0, None, 32.0, None)


def test_the_line_shows_each_groups_held_and_grown(monkeypatch):
    now = {p: 10 * GIB for p in range(32)}
    monkeypatch.setattr(M, "rss", lambda p, root="/proc": (now[p], 0))
    procs = [types.SimpleNamespace(pid=p) for p in range(32)]
    d = types.SimpleNamespace(index=1, pd=dict(role="decode"), stats=dict(prefix_cache=dict(host_used=[0] * 4)), procs=[])
    r = types.SimpleNamespace(index=0, pd=dict(role="prefill"), stats={}, procs=procs)
    base = {}
    assert M.held_and_grown([d, r], base) == ""  # (no stats yet)
    r.stats = dict(prefix_cache=dict(host_used=[24 * GIB, 0, 8 * GIB, 0]))
    M.held_and_grown([d, r], base)
    now[3] += 25 * GIB
    now[31] += GIB // 2
    assert M.held_and_grown([d, r], base).endswith("group 0 24.0 / 25.0, group 1 0.0 / 0.0, group 2 8.0 / 0.0, group 3 0.0 / 0.5")
