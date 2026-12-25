"""glm-agentx-uc-c64 plan 17: the host's memory while the service runs (no torch, no Neuron runtime: the frontend's).

j26 ran out: rank 0's check (`settings.host_memory_check`, plan 2) runs after its self-test, long before the rest of the
start-up, the client and the host prefix tier take their memory. Here:
- `node_available`: each NUMA node's part of MemAvailable;
- `check_ready`: the check once more, with every pool ready and the tier still empty (frontend.Service.mark_ready), on
  the total and on each node; and that the ranks run on the nodes the tier's node budgets assume;
- `Watch`: while serving, a warning whenever the host or a node is low, and every LINE_EVERY_S a line with what each
  component holds.
"""

from __future__ import annotations

import glob
import os
import re

from . import pd_roles
from . import settings as S

GIB = 2 ** 30
LOW_GIB = 150.0  # MemAvailable below which serving warns (a node: HOST_NODE_SHARE of it)
READ_EVERY_S, LOW_EVERY_S, LINE_EVERY_S = 5.0, 30.0, 300.0


def fields(text: str) -> dict:
    """{name: bytes} of /proc/meminfo's or a node's meminfo lines."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"(?:Node \d+ )?\s*(\S+):\s+(\d+) kB", line)
        if m:
            out[m[1]] = int(m[2]) * 1024
    return out


def meminfo(path: str = "/proc/meminfo") -> dict:
    with open(path) as f:
        return fields(f.read())


def node_meminfo(root: str = "/sys/devices/system/node") -> dict:
    """{node: its meminfo}, empty where sysfs does not show the nodes."""
    out = {}
    for p in glob.glob(os.path.join(root, "node[0-9]*", "meminfo")):
        with open(p) as f:
            out[int(re.search(r"node(\d+)$", os.path.dirname(p))[1])] = fields(f.read())
    return dict(sorted(out.items()))


def node_available(available: int, nodes: dict | None = None) -> dict:
    """{node: bytes}: MemAvailable by node. The kernel gives it for the host only: a node counts its free memory, its page
    cache and its reclaimable slab, and the kernel's allowance (sum - available) is split evenly, so the sum is
    `available`."""
    nodes = node_meminfo() if nodes is None else nodes
    raw = {n: m["MemFree"] + m["Active(file)"] + m["Inactive(file)"] + m.get("SReclaimable", 0) for n, m in nodes.items()}
    off = (sum(raw.values()) - available) / len(raw) if raw else 0
    return {n: int(v - off) for n, v in raw.items()}


def tier_profile(prof):
    """The profile that holds the deployment's host tier: its prefill pool's, or its own."""
    return S.PROFILES[prof.pd[0]] if prof.pd else prof


def check_nodes(prof, replica) -> None:
    """The node budgets' groups run where pd_roles' table says: a rank elsewhere would fill the other node."""
    if prof.host_node_gb is None or replica.pd is None or not pd_roles.table_applies(replica.world, pd_roles.TP):
        return
    for rank, core in enumerate(replica.cores):
        want = pd_roles.group_node(replica.pd["role"], rank // pd_roles.TP, replica.world, pd_roles.TP)
        got = replica.pd["place"].get(core, {}).get(pd_roles.NODE_ENV)
        if got != str(want):
            raise RuntimeError(f"host memory: {prof.name} has a host tier budget per NUMA node, and rank {rank} (core "
                               f"{core}) runs on node {got}, not {want}")


def check_ready(prof, replicas) -> str | None:
    """The ready service's line (None: this deployment has no check); raises RuntimeError where it does not fit."""
    p = tier_profile(prof)
    if p.host_ready_gb is None:
        return None
    check_nodes(p, replicas[0])
    avail = meminfo()["MemAvailable"]
    return S.host_memory_check(p, avail, node_available(avail), ready=True)


def rss(pid: int | str, root: str = "/proc") -> tuple[int, int]:
    """(anonymous, shared) resident bytes of a process, (0, 0) once it is gone."""
    try:
        with open(f"{root}/{pid}/status") as f:
            m = fields_status(f.read())
    except OSError:
        return 0, 0
    return m.get("RssAnon", 0), m.get("RssShmem", 0)


def fields_status(text: str) -> dict:
    return {m[1]: int(m[2]) * 1024 for m in re.finditer(r"^(Rss\w+):\s+(\d+) kB", text, re.M)}


def components(replicas, root: str = "/proc") -> dict:
    """{component: anonymous resident bytes}: each pool's ranks, this process, every other process this container shows
    (the benchmark's client is one of them) and the rest of the host's (other containers)."""
    pools, seen = {}, {os.getpid()}
    for r in replicas:
        name = r.pd["role"] + " ranks" if r.pd else f"replica {r.index} ranks"
        pids = [p.pid for p in r.procs]
        seen |= set(pids)
        pools[name] = sum(rss(p, root)[0] for p in pids)
    pools["frontend"] = rss("self", root)[0]
    pools["others here"] = sum(rss(p, root)[0] for p in os.listdir(root) if p.isdigit() and int(p) not in seen)
    pools["elsewhere"] = max(0, meminfo(f"{root}/meminfo").get("AnonPages", 0) - sum(pools.values()))
    return pools


def held_and_grown(replicas, base: dict) -> str:
    """Per DP group of the pool with the host tier: the tier's bytes per rank by the prefix cache's account (its leader's
    last stats) and the most a rank of the group has grown since the first call (`base`, filled then: the tier empty). A
    gap above HOST_KEEP_GB, the client's few in-flight copies aside, is memory the budgets do not see."""
    for r in replicas:
        used = ((r.stats or {}).get("prefix_cache") or {}).get("host_used")
        if used is None or (r.pd and r.pd["role"] != "prefill"):
            continue
        now = [rss(p.pid)[0] for p in r.procs]
        first = base.setdefault(r.index, now)
        tp = len(now) // len(used)
        grown = [max(a - b for a, b in zip(now[g * tp:(g + 1) * tp], first[g * tp:(g + 1) * tp], strict=True))
                 for g in range(len(used))]
        return "; host tier per rank, held / grown since ready: " + ", ".join(
            f"group {g} {u / GIB:.1f} / {v / GIB:.1f}" for g, (u, v) in enumerate(zip(used, grown, strict=True)))
    return ""


def gib(v: float) -> str:
    return f"{v / GIB:.0f}"


class Watch:
    """The serving-time lines: `poll(now)` -> [(warning?, text)], at most one file read per READ_EVERY_S."""

    def __init__(self, prof, replicas, read=None, parts=components):
        self.on = tier_profile(prof).host_ready_gb is not None
        self.replicas, self.parts = replicas, parts
        self.read = read or (lambda: (meminfo(), node_meminfo()))
        self.t_read = self.t_low = self.t_line = float("-inf")
        self.low = False
        self.base: dict = {}  # `held_and_grown`'s
        self.least: tuple[float, dict] | None = None  # the least MemAvailable so far, with its nodes'

    def poll(self, now: float) -> list[tuple[bool, str]]:
        if not self.on or now - self.t_read < READ_EVERY_S:
            return []
        self.t_read = now
        m, nodes = self.read()
        avail = m["MemAvailable"]
        per = node_available(avail, nodes)
        if self.least is None or avail < self.least[0]:
            self.least = avail, per
        text = lambda a, p: f"{gib(a)} GiB (" + ", ".join(f"node {n}: {gib(v)}" for n, v in p.items()) + ")"  # noqa: E731
        why = ["the host"] if avail < LOW_GIB * GIB else []
        why += [f"node {n}" for n, v in per.items() if v < S.HOST_NODE_SHARE * LOW_GIB * GIB]
        out = []
        if why and now - self.t_low >= LOW_EVERY_S:
            self.t_low = now
            out.append((True, f"host memory LOW on {', '.join(why)}: MemAvailable {text(avail, per)}; lines "
                              f"{LOW_GIB:.0f} for the host, {S.HOST_NODE_SHARE * LOW_GIB:.0f} for a node"))
        if self.low and not why:
            out.append((False, f"host memory no longer low: MemAvailable {text(avail, per)}"))
        if (why and not self.low) or now - self.t_line >= LINE_EVERY_S:
            self.t_line = now
            free = ", ".join(f"node {n}: {gib(x['MemFree'])}" for n, x in nodes.items())
            out.append((False, f"host memory: MemAvailable {text(avail, per)}, least {text(*self.least)}; free {free}; "
                               f"shared {gib(m.get('Shmem', 0))}; anonymous: "
                               + ", ".join(f"{k} {gib(v)}" for k, v in self.parts(self.replicas).items())
                               + held_and_grown(self.replicas, self.base)))
        self.low = bool(why)
        return out
