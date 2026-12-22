"""NUMA placement of the P/D service (plan 57 Job E): each rank process on its Neuron device's node, the hand-off
arenas' halves bound to the prefill pools' nodes and prefaulted.

Why. CPU microbenchmarks on the trn2.48xlarge host (2 nodes x 96 CPUs; Neuron devices 0-3 and 12-15 on node 1, 4-11
on node 0):
- The kernel's NUMA balancing (numa_balancing=1, the host's default) scans the pages of every process under the
  default memory policy and hint-faults them. 64 MB copies sweeping 8 GB ran at 4.5-4.7 GB/s with 73-80k minor faults
  per second. After set_mempolicy(MPOL_PREFERRED, own node) the same copies ran at 5.3 GB/s with 0 faults. The scanner
  skips VMAs whose policy lacks MPOL_F_MOF, and only the default policy carries it, so an explicit policy exempts the
  process. No sysfs change is needed.
- Remote memory costs 12-29 % of a resident copy's rate (5.1 GB/s local; 4.5 with a remote source, 4.0 with a remote
  destination, 3.65 with both). First-touch page faults halve the rate (2.3 GB/s into fresh pages).

What.
- core_table: logical NeuronCore -> its device, node and the node's CPUs, from `neuron-ls -j` (neuroncore_ids,
  numa_node, cpu_affinity). Read once in the supervisor (plan_service); without it placement is off and the reason
  is reported.
- place_rank: the first thing a spawned rank does (rank.prepare_rank_process), before torch, the host tier, the
  arenas' mappings or any staging buffer. It sets sched_setaffinity to its node's CPUs (those it was allowed), then
  set_mempolicy(MPOL_PREFERRED, node). Children (neuronx-cc) inherit both.
- ArenaPlacement: the supervisor binds arena halves to the two prefill pools' nodes with mbind(MPOL_BIND) on its
  shared mapping. That sets the memfd's shared policy, which every mapper's page faults follow. Pool A's half is low,
  pool B's high. The router allocates pool A's extents first fit from the bottom and pool B's from the top
  (ExtentAllocator.alloc(top=True)), so a prefill rank writes its records into pages of its own node. Every page is
  then prefaulted (MADV_POPULATE_WRITE) by threads pinned to the half's node. This runs in the background while the
  ranks load, and is joined before serving. Shared VMAs without MPOL_F_MOF are not scanned either.
- Off for an A/B: FLASHNEXT_NUMA_PLACE=0. On only where the profile says (AgentXPD16Profile.numa_place).

Containers. Docker's default seccomp profile refuses mbind, set_mempolicy and get_mempolicy without CAP_SYS_NICE
(EPERM; j273). sched_setaffinity and madvise are allowed. There a rank keeps its CPU pinning and default (local)
memory policy, and reports exactly that: node = the node of its pinned CPUs, policy = what get_mempolicy says or None
when unreadable, never a policy it failed to set. The arena halves are then placed by first touch: the prefault
threads run pinned to each half's node, so MADV_POPULATE_WRITE allocates the half's pages there (default policy:
local), and the report says bound false, placed "first-touch".
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import threading
import time

ENV = "FLASHNEXT_NUMA_PLACE"
SPLIT_ROLES_ENV = "FLASHNEXT_NUMA_SPLIT_ROLES"  # "1": split shared NUMA node CPUs disjointly between prefill & decode
DECODE_CPU_FRAC_ENV = "FLASHNEXT_NUMA_DECODE_CPU_FRAC"  # fraction of shared node CPUs for decode (default 1/3)
DEFAULT_DECODE_CPU_FRAC = 1.0 / 3.0
NEURON_LS = "/opt/aws/neuron/bin/neuron-ls"
MPOL_PREFERRED, MPOL_BIND = 1, 2
MPOL_NAMES = {0: "default", 1: "preferred", 2: "bind", 3: "interleave", 4: "local", 5: "preferred_many",
              6: "weighted_interleave"}
MADV_POPULATE_WRITE = 23  # Linux >= 5.14
_SYSCALLS = {"x86_64": dict(mbind=237, set_mempolicy=238, get_mempolicy=239),
             "aarch64": dict(mbind=235, get_mempolicy=236, set_mempolicy=237)}
POPULATE_CHUNK = 256 << 20  # bytes per MADV_POPULATE_WRITE call
POPULATE_THREADS = 8  # prefault threads per node
RANK_REPORT: dict | None = None  # place_rank's report in this process (the rank's ready info)


def enabled(profile) -> bool:
    return bool(getattr(profile, "numa_place", False)) and os.environ.get(ENV, "1") != "0"


def split_roles_enabled(profile=None, env=None) -> bool:
    """Whether to partition a shared NUMA node's CPUs disjointly between prefill and decode ranks."""
    v = (os.environ if env is None else env).get(SPLIT_ROLES_ENV, "").strip()
    if v:
        return v == "1"
    return bool(getattr(profile, "numa_split_roles", False))


def decode_cpu_frac(profile=None, env=None) -> float:
    """The decode ranks' share of a shared node's CPUs under the role split, clamped to [1/8, 3/4]:
    FLASHNEXT_NUMA_DECODE_CPU_FRAC when the environment sets it (even to "": DEFAULT_DECODE_CPU_FRAC, as on main),
    else the deployment profile's numa_decode_cpu_frac, else DEFAULT_DECODE_CPU_FRAC."""
    v = (os.environ if env is None else env).get(DECODE_CPU_FRAC_ENV)
    if v is None:
        f = getattr(profile, "numa_decode_cpu_frac", None) or DEFAULT_DECODE_CPU_FRAC
    else:
        f = float(v) if v.strip() else DEFAULT_DECODE_CPU_FRAC
    return min(0.75, max(0.125, f))


def _split_node_cpus(cpus: list[int], dec_frac: float) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split a NUMA node's sorted CPU list into disjoint (prefill_cpus, decode_cpus).
    When the list is two equal-length contiguous runs (typical x86 SMT siblings, e.g. 0-47,96-143),
    split both halves at the same index so decode and prefill share zero physical SMT cores."""
    cs = sorted(set(cpus))
    runs: list[list[int]] = []
    for c in cs:
        if runs and c == runs[-1][-1] + 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    if len(runs) == 2 and len(runs[0]) == len(runs[1]) and len(runs[0]) >= 2:
        half = len(runs[0])
        dec_half = max(1, min(half - 1, int(round(half * dec_frac))))
        cut = half - dec_half
        return tuple(runs[0][:cut] + runs[1][:cut]), tuple(runs[0][cut:] + runs[1][cut:])
    n_dec = max(2, min(len(cs) - 2, int(round(len(cs) * dec_frac))))
    return tuple(cs[:-n_dec]), tuple(cs[-n_dec:])


def parse_cpulist(s) -> list:
    """"0-3,8,10-11" -> [0, 1, 2, 3, 8, 10, 11]."""
    out = []
    for part in str(s or "").replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def fmt_cpulist(cpus) -> str:
    """[0, 1, 2, 3, 8] -> "0-3,8"."""
    cpus, out = sorted(set(cpus)), []
    for c in cpus:
        if out and c == out[-1][1] + 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in out)


def node_cpus(node: int) -> list:
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        return parse_cpulist(f.read().strip())


def core_table(neuron_ls: str | None = None, timeout: float = 60.0) -> dict:
    """{logical core: dict(device, node, cpus)} from `neuron-ls -j`. Raises on a failure (plan_service reports it)."""
    exe = neuron_ls or os.environ.get("FLASHNEXT_NEURON_LS") or NEURON_LS
    r = subprocess.run([exe, "-j"], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} -j exited {r.returncode}: {r.stderr.strip()[:200]}")
    out = {}
    for d in json.loads(r.stdout):
        node = int(d["numa_node"])
        cpus = tuple(parse_cpulist(d.get("cpu_affinity"))) or tuple(node_cpus(node))
        for c in d["neuroncore_ids"]:
            out[int(c)] = dict(device=int(d["neuron_device"]), node=node, cpus=cpus)
    if not out:
        raise RuntimeError(f"{exe} -j listed no NeuronCores")
    return out


# ---------------------------------------------------------------------------------------------- syscalls
_LIBC = []


def _lib():
    if not _LIBC:
        lib = ctypes.CDLL(None, use_errno=True)
        lib.syscall.restype = ctypes.c_long
        lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.append(lib)
    return _LIBC[0]


def _syscall(name: str, *args) -> int:
    nr = _SYSCALLS.get(platform.machine(), {}).get(name)
    if nr is None:
        raise OSError(f"{name}: no syscall number for {platform.machine()}")
    r = _lib().syscall(ctypes.c_long(nr), *args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, f"{name}: {os.strerror(e)}")
    return r


def _mask(node: int):
    m = (ctypes.c_ulong * 16)()  # 1024 nodes
    m[node // 64] = 1 << (node % 64)
    return m


def set_mempolicy(mode: int, node: int) -> None:
    _syscall("set_mempolicy", ctypes.c_int(mode), _mask(node), ctypes.c_ulong(1024 + 1))


def get_mempolicy() -> tuple:
    """(policy name, [nodes]) of the calling thread."""
    mode, m = ctypes.c_int(0), (ctypes.c_ulong * 16)()
    _syscall("get_mempolicy", ctypes.byref(mode), m, ctypes.c_ulong(1024 + 1), ctypes.c_void_p(0), ctypes.c_ulong(0))
    nodes = [i for i in range(1024) if m[i // 64] >> (i % 64) & 1]
    return MPOL_NAMES.get(mode.value & 0xFF, str(mode.value)), nodes


def mbind(addr: int, length: int, mode: int, node: int) -> None:
    _syscall("mbind", ctypes.c_void_p(addr), ctypes.c_ulong(length), ctypes.c_int(mode), _mask(node),
             ctypes.c_ulong(1024 + 1), ctypes.c_uint(0))


def populate_write(addr: int, length: int) -> None:
    """Prefault [addr, addr + length) writable (pages allocated under the mapping's policy; GIL released)."""
    if _lib().madvise(addr, length, MADV_POPULATE_WRITE) != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"madvise(MADV_POPULATE_WRITE): {os.strerror(e)}")


# ---------------------------------------------------------------------------------------------- the service
class ServicePlacement:
    """The supervisor's plan: per rank core its (node, cpus); per prefill pool/chip the arena end it allocates from."""

    def __init__(self, on: bool, reason: str | None = None, table: dict | None = None, groups=(), *,
                 split_roles: bool = False, decode_cpu_frac: float = DEFAULT_DECODE_CPU_FRAC):
        self.on, self.reason, self.table = on and table is not None, reason, table or {}
        self.groups = list(groups)
        self.pool_nodes = {}  # group index -> sorted nodes of its cores
        for g in self.groups:
            self.pool_nodes[g.index] = sorted({self.table[c]["node"] for c in g.cores if c in self.table})
        pre = [g for g in self.groups if g.role == "prefill"]
        self.arena_nodes: list = []  # [low half's node, high half's node] when prefill pools span 2 nodes
        self.arena_top: dict = {}  # prefill group index -> allocates from the top (the high half)
        self.arena_chip_top: dict = {}  # prefill chip id -> allocates from the top (single multi-node pool: 1x8P)
        if self.on and len(pre) >= 2 and all(len(self.pool_nodes[g.index]) == 1 for g in pre):
            # Preserve pre[0]'s node as low half (backward-compatible for 2 pools) and the other node as high half
            # when prefill pools span exactly 2 NUMA nodes (e.g., 2 x 4P on nodes {1, 0}, or 3 x 4P on {1, 0, 0}).
            seen_nodes = []
            for g in pre:
                n = self.pool_nodes[g.index][0]
                if n not in seen_nodes:
                    seen_nodes.append(n)
            if len(seen_nodes) == 2:
                lo, hi = seen_nodes
                self.arena_nodes = [lo, hi]
                self.arena_top = {g.index: (self.pool_nodes[g.index][0] == hi) for g in pre}
        elif self.on and len(pre) == 1 and len(self.pool_nodes[pre[0].index]) == 2:
            # Single multi-node prefill pool (e.g. 1x8P spanning nodes {1, 0}): keep chip 0's node as low half,
            # the other node as high half, and route arena extents per prefill chip so every export is NUMA-local.
            seen_nodes = []
            for c in pre[0].cores:
                n = self.table.get(c, {}).get("node")
                if n is not None and n not in seen_nodes:
                    seen_nodes.append(n)
            if len(seen_nodes) == 2:
                lo, hi = seen_nodes
                self.arena_nodes = [lo, hi]
                self.arena_top = {pre[0].index: False}
                for c in pre[0].cores:
                    e = self.table.get(c)
                    if e is not None:
                        self.arena_chip_top[c // 4] = (e["node"] == hi)
        # Optional disjoint CPU partitioning when prefill and decode share a NUMA node (stops prefill host-tier /
        # PLE / zstd threads from preempting decode's latency-sensitive ranks and vice versa).
        self.split_roles = bool(split_roles) and self.on
        self.role_cpus: dict[tuple[int, str], tuple[int, ...]] = {}
        if self.split_roles:
            roles_on_node: dict[int, set[str]] = {}
            cpus_on_node: dict[int, set[int]] = {}
            for g in self.groups:
                for c in g.cores:
                    e = self.table.get(c)
                    if e is not None:
                        roles_on_node.setdefault(e["node"], set()).add(g.role)
                        cpus_on_node.setdefault(e["node"], set()).update(e["cpus"])
            for node, roles in roles_on_node.items():
                cs = sorted(cpus_on_node.get(node, ()))
                if {"prefill", "decode"} <= roles and len(cs) >= 4:
                    pre_c, dec_c = _split_node_cpus(cs, decode_cpu_frac)
                    self.role_cpus[(node, "prefill")] = pre_c
                    self.role_cpus[(node, "decode")] = dec_c

    def rank(self, core: int, role: str | None = None):
        """A rank's placement (node, cpus) for its RankSpec, or None."""
        e = self.table.get(core) if self.on else None
        if e is None:
            return None
        node = e["node"]
        if role is not None and (node, role) in self.role_cpus:
            return (node, self.role_cpus[(node, role)])
        return (node, tuple(e["cpus"]))

    def report(self) -> dict:
        nodes = {}
        for e in self.table.values():
            nodes.setdefault(e["node"], set()).update(e["cpus"])
        per_node = {}
        for g in self.groups:
            for n in self.pool_nodes.get(g.index, []):
                per_node.setdefault(n, 0)
                per_node[n] += sum(1 for c in g.cores if self.table.get(c, {}).get("node") == n)
        out = dict(on=self.on, reason=self.reason, pools={g.name: self.pool_nodes.get(g.index) for g in self.groups},
                   ranks_per_node={str(n): k for n, k in sorted(per_node.items())},
                   cpus_per_node={str(n): len(c) for n, c in sorted(nodes.items())},
                   arena_nodes=self.arena_nodes,
                   arena_top={self.groups[k].name: v for k, v in self.arena_top.items()})
        if self.arena_chip_top:
            out["arena_chip_top"] = {str(ch): v for ch, v in sorted(self.arena_chip_top.items())}
        if self.role_cpus:
            out["split_roles"] = True
            out["role_cpus"] = {f"n{n}:{role}": fmt_cpulist(cs) for (n, role), cs in sorted(self.role_cpus.items())}
        return out


def plan_service(profile, groups, log=print) -> ServicePlacement:
    """The supervisor's placement plan (P/D): off unless the profile asks and FLASHNEXT_NUMA_PLACE != 0; off with the
    reason when neuron-ls cannot say where the cores sit or a core of the service is missing from it."""
    if not getattr(profile, "numa_place", False):
        return ServicePlacement(False, "profile")
    if os.environ.get(ENV, "1") == "0":
        return ServicePlacement(False, f"{ENV}=0")
    try:
        table = core_table()
    except Exception as e:  # noqa: BLE001 - placement is an optimization: serve without it
        log(f"NUMA placement off: {type(e).__name__}: {e}")
        return ServicePlacement(False, f"neuron-ls: {type(e).__name__}: {e}")
    missing = [c for g in groups for c in g.cores if c not in table]
    if missing:
        log(f"NUMA placement off: cores {missing[:8]} not in neuron-ls")
        return ServicePlacement(False, f"cores {missing[:8]} not in neuron-ls")
    sp = ServicePlacement(True, None, table, groups, split_roles=split_roles_enabled(profile),
                          decode_cpu_frac=decode_cpu_frac(profile))
    log(f"NUMA placement: {json.dumps(sp.report())}")
    return sp


def place_rank(placement) -> dict:
    """In a spawned rank, before any big allocation: CPUs of its node (those it was allowed) and MPOL_PREFERRED of
    that node. placement: (node, cpus) or None (only the report). Never raises: a failure is reported. The report
    holds what the rank got: node = the node whose CPUs it is pinned to (None when not pinned), cpus = its affinity,
    policy = get_mempolicy's answer (None when unreadable, as in a container that refuses the call: then the
    policy is the default one, whatever set_mempolicy was asked), error = the first failure."""
    global RANK_REPORT
    out = dict(node=None, cpus=None, policy=None, error=None)
    errors = []
    try:
        if placement is not None:
            node, cpus = int(placement[0]), set(placement[1])
            allowed = os.sched_getaffinity(0)
            mine = (cpus & allowed) or None
            if mine is None:
                errors.append(f"none of node {node}'s CPUs allowed ({fmt_cpulist(allowed)})")
            else:
                os.sched_setaffinity(0, mine)
                out["node"] = node
                try:
                    set_mempolicy(MPOL_PREFERRED, node)
                except Exception as e:  # noqa: BLE001 - a container's seccomp: EPERM (pinned, default policy)
                    errors.append(f"set_mempolicy: {type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"{type(e).__name__}: {e}")
    try:
        out["cpus"] = fmt_cpulist(os.sched_getaffinity(0))
    except Exception as e:  # noqa: BLE001
        errors.append(f"report: {type(e).__name__}: {e}")
    try:
        pol, nodes = get_mempolicy()
        out["policy"] = pol if not nodes else f"{pol}:{fmt_cpulist(nodes)}"
    except Exception as e:  # noqa: BLE001
        errors.append(f"get_mempolicy: {type(e).__name__}: {e}")
    out["error"] = "; ".join(errors) or None
    RANK_REPORT = out
    return out


def pool_report(log=None) -> dict:
    """Every rank of this pool's place_rank report (gloo all_gather_object over the pool's world; every rank calls
    it at the same point) -> {node, cpus, policy, errors} lists in rank order; this rank's own without a process
    group."""
    mine = dict(RANK_REPORT or place_rank(None))
    rows = [mine]
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rows = [None] * dist.get_world_size()
            dist.all_gather_object(rows, mine)
    except Exception as e:  # noqa: BLE001 - telemetry
        if log is not None:
            log(f"NUMA report gather failed: {type(e).__name__}: {e}")
    return dict(node=[r.get("node") for r in rows], cpus=sorted({r.get("cpus") for r in rows}, key=str),
                policy=sorted({r.get("policy") for r in rows}, key=str),
                errors=[r.get("error") for r in rows if r.get("error")])


class ArenaPlacement:
    """Bind the arenas' halves to the prefill pools' nodes and prefault every page in the background (start), joined
    before serving (join). nodes: [low half's node, high half's node]."""

    def __init__(self, arenas, nodes, threads: int = POPULATE_THREADS, log=print):
        self.arenas, self.nodes, self.threads, self.log = arenas, list(nodes), int(threads), log
        self.report = dict(nodes=self.nodes, bytes=sum(a.nbytes for a in arenas), bound=False, placed=None,
                           pinned={}, populated=0, done_s=None, s=None, wait_s=None, errors=[])
        self._ts: list = []
        self._t0 = None

    def bind(self) -> None:
        for a in self.arenas:
            base = ctypes.addressof(ctypes.c_char.from_buffer(a.mm))
            half = a.nbytes // 2 // 4096 * 4096
            mbind(base, half, MPOL_BIND, self.nodes[0])
            mbind(base + half, a.nbytes - half, MPOL_BIND, self.nodes[1])
        self.report["bound"] = True

    def start(self) -> None:
        try:
            self.bind()
            self.report["placed"] = "bind"
        except Exception as e:  # noqa: BLE001 - unbound (a container's seccomp: EPERM): placed by first touch
            self.report["errors"].append(f"bind: {type(e).__name__}: {e}")
            self.report["placed"] = "first-touch"
            self.log(f"arena NUMA bind failed ({e}); the prefault threads place the halves by first touch from "
                     f"their nodes' CPUs")
        work = {n: [] for n in set(self.nodes)}
        for a in self.arenas:
            base = ctypes.addressof(ctypes.c_char.from_buffer(a.mm))
            half = a.nbytes // 2 // 4096 * 4096
            for lo, hi, node in ((0, half, self.nodes[0]), (half, a.nbytes, self.nodes[1])):
                work[node] += [(base + o, min(POPULATE_CHUNK, hi - o)) for o in range(lo, hi, POPULATE_CHUNK)]
        lock = threading.Lock()
        self._t0 = time.perf_counter()

        def run(node: int) -> None:
            pinned = False
            try:
                mine = set(node_cpus(node)) & os.sched_getaffinity(0)
                if mine:
                    os.sched_setaffinity(0, mine)
                    pinned = True
            except OSError:
                pass
            with lock:  # per node: did every prefault thread run on the node's CPUs (first touch places pages)
                self.report["pinned"][str(node)] = self.report["pinned"].get(str(node), True) and pinned
            while True:
                with lock:
                    if not work[node]:  # the prefault's own duration (join's wait_s: what serving waited for it)
                        self.report["done_s"] = max(self.report.get("done_s") or 0.0,
                                                    round(time.perf_counter() - self._t0, 2))
                        return
                    addr, n = work[node].pop()
                try:
                    populate_write(addr, n)
                except OSError as e:
                    with lock:
                        self.report["errors"].append(f"populate: {e}")
                        work[node].clear()
                    return
                with lock:
                    self.report["populated"] += n

        for node in work:
            for i in range(self.threads):
                t = threading.Thread(target=run, args=(node,), name=f"arena-prefault-n{node}-{i}", daemon=True)
                t.start()
                self._ts.append(t)

    def join(self) -> dict:
        t0 = time.perf_counter()
        for t in self._ts:
            t.join()
        if self._t0 is not None and self.report["s"] is None:
            self.report["s"] = round(time.perf_counter() - self._t0, 2)
            self.report["wait_s"] = round(time.perf_counter() - t0, 2)
            self.log(f"arena NUMA placement: {json.dumps(self.report)}")
        return self.report
