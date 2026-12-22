"""glm-agentx-uc-c32 plan 15: the P/D pools' roles and placement (pure data and os calls; no torch).

ONE table, `PD_CHIPS`, places both pools of a 16-chip trn2.48xlarge P/D deployment: pool rank r runs on logical core
4 * chips[r // 4] + r % 4 (LNC2: 4 logical cores per chip). Everything else follows from it, `CHIP_NODE` (the host's
Neuron devices 0-3 and 12-15 sit on NUMA node 1, 4-11 on node 0) and `SWITCH_PAIRS` (the chips behind one PCIe x8
uplink, plan 12's j44).

The layout: the prefill pool on chips 0-7, the decode pool on chips 8-15, both in order: each pool's TP8 cells
(ranks 8 g .. 8 g + 7 on chips 2 g, 2 g + 1 of its 8) and its world / EP32 group are exactly those of today's colocated
replicas 0 and 1 (main's make_groups over cores [32 k, 32 k + 32)), so no new collective group shape (no 2-rank
cross-chip group; nothing spans the pools) and no pool's collectives cross the other pool's chips.
Alternatives weighed (the hand-off is TP rank t -> TP rank t through host memory, never a collective):
- the decode pool in the order 12-15, 8-11 (its DP group g on prefill group g's NUMA node; the same TP cells and the
  same world-ring neighbour pairs, rotated): j44 measured the hand-off across nodes at no cost (-4.6% .. +2.5%), so it
  buys nothing for a new rank order;
- one prefill and one decode TP8 group per 4-chip block (P on {0,1} {4,5} {8,9} {12,13}, D on {2,3} {6,7} {10,11}
  {14,15}): each switch pair then carries P out and D in at once (opposite directions: <= 5.5%) instead of two exports
  or two imports (same direction: about half each chip's rate when both run). It keeps the TP cells but spreads each
  pool's world group over all four blocks: a new group shape whose collectives would cross the other pool's chips. The
  simulator prices the hand-off rate at -1.7% even at 0.71 GB/s/rank, so the proven groups win; it is a one-line
  change of this table if the measured pool busy shares ever show the hand-off binding.
The decode admission prefers, on a tie, the decode groups on the prefill group's node (`near_groups`), and the router
puts each extent in its prefill group's node's arena (`arena_of`), where the prefill ranks write it.

NUMA placement of a pool's ranks follows Qwen's service/numa_place.py convention, when the pool's profile asks
(`Profile.numa_place`; GLM_PD_NUMA=0: off; never on the CPU stub): the frontend reads `neuron-ls -j` once
(`core_table`: each logical core's device, NUMA node and that node's CPUs) and gives each rank its node and CPUs minus
the profile's `cpu_exclude` (a cpulist; none by default); the rank's first act, before torch (`place_rank`), pins to
them and asks set_mempolicy(MPOL_PREFERRED, node) (Docker's seccomp refuses it: the rank keeps the default local
policy, which its pinned first touches follow) and reports what it got (`RANK_REPORT`: the pool leader's ready info).
On a host without the table's layout (another world) the pools take the identity cores.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess

ROLE_ENV = "GLM_PD_ROLE"  # set by the frontend for a P/D pool's ranks: "prefill" | "decode"
CPUS_ENV, NODE_ENV = "GLM_PD_CPUS", "GLM_PD_NODE"  # set by the frontend: the rank's CPUs and node (before torch)
NUMA_ENV = "GLM_PD_NUMA"  # "0": no placement (an A/B)
NEURON_LS = "/opt/aws/neuron/bin/neuron-ls"
MPOL_PREFERRED = 1
_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}
RANK_REPORT: dict | None = None  # place_rank's report in this process
CORES_PER_CHIP = 4
POOL_WORLD = 32  # the table's pools: 8 chips x 4 LNC2 cores
TP = 8
PD_CHIPS = {"prefill": (0, 1, 2, 3, 4, 5, 6, 7), "decode": (8, 9, 10, 11, 12, 13, 14, 15)}
CHIP_NODE = (1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1)  # Neuron device -> NUMA node (trn2.48xlarge)
SWITCH_PAIRS = ((0, 3), (1, 2), (4, 7), (5, 6), (8, 11), (9, 10), (12, 15), (13, 14))  # one PCIe x8 uplink each (j44)


def role() -> str | None:
    r = os.environ.get(ROLE_ENV) or None
    assert r in (None, "prefill", "decode"), (ROLE_ENV, r)
    return r


def table_applies(world: int, tp: int) -> bool:
    return world == POOL_WORLD and tp == TP


def pool_cores(pool: int, role_: str, world: int, tp: int) -> list[int]:
    """Pool `pool`'s logical core per rank: the table's on its layout, else the identity cores of pool index `pool`."""
    if not table_applies(world, tp):
        return list(range(pool * world, (pool + 1) * world))
    chips = PD_CHIPS[role_]
    return [CORES_PER_CHIP * chips[r // CORES_PER_CHIP] + r % CORES_PER_CHIP for r in range(world)]


def core_node(core: int) -> int:
    return CHIP_NODE[core // CORES_PER_CHIP]


def group_node(role_: str, g: int, world: int, tp: int) -> int | None:
    """The NUMA node of DP group g of a pool (its TP cell's chips are on one node), None off the table."""
    if not table_applies(world, tp):
        return None
    nodes = {core_node(c) for c in pool_cores(0, role_, world, tp)[g * tp:(g + 1) * tp]}
    assert len(nodes) == 1, (role_, g, nodes)
    return nodes.pop()


def near_groups(world: int, tp: int):
    """near(prefill group) -> the decode groups on its node (DecodeScheduler's tie-break), None off the table."""
    if not table_applies(world, tp):
        return None
    dp = world // tp
    table = {g: frozenset(h for h in range(dp) if group_node("decode", h, world, tp) == group_node("prefill", g, world,
                                                                                                    tp))
             for g in range(dp)}
    return table.__getitem__


def arena_of(p_group: int, world: int, tp: int) -> int:
    """The hand-off arena (index) of a prefill group's extents: its node's (one arena per node on the table's
    layout), else 0."""
    n = group_node("prefill", p_group, world, tp)
    return 0 if n is None else n


def parse_cpulist(s) -> list[int]:
    out = []
    for part in str(s or "").replace(" ", "").split(","):
        if part:
            a, _, b = part.partition("-")
            out += range(int(a), int(b or a) + 1)
    return out


def fmt_cpulist(cpus) -> str:
    cpus, out = sorted(set(cpus)), []
    for c in cpus:
        if out and c == out[-1][1] + 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in out)


def node_cpus(node: int) -> list[int]:
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        return parse_cpulist(f.read().strip())


def core_table(neuron_ls: str | None = None, timeout: float = 60.0) -> dict:
    """{logical core: (device, node, cpus)} from `neuron-ls -j` (numa_node, cpu_affinity). Raises on a failure."""
    exe = neuron_ls or NEURON_LS
    r = subprocess.run([exe, "-j"], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} -j exited {r.returncode}: {r.stderr.strip()[:200]}")
    out = {}
    for d in json.loads(r.stdout):
        node = int(d["numa_node"])
        cpus = tuple(parse_cpulist(d.get("cpu_affinity"))) or tuple(node_cpus(node))
        for c in d["neuroncore_ids"]:
            out[int(c)] = (int(d["neuron_device"]), node, cpus)
    if not out:
        raise RuntimeError(f"{exe} -j listed no NeuronCores")
    return out


def core_table_or_none(log=print) -> dict | None:
    """`core_table`, or None with the reason logged (placement is an optimization: the pools serve without it)."""
    try:
        return core_table()
    except Exception as e:  # noqa: BLE001
        log(f"P/D NUMA placement off: neuron-ls: {type(e).__name__}: {e}")
        return None


def placement_env(core: int, prof, table: dict | None, stub: bool) -> dict:
    """The frontend's env for a pool rank on `core`: its node and its node's CPUs minus prof.cpu_exclude, when the
    profile asks (numa_place), GLM_PD_NUMA is not 0 and neuron-ls placed the core; else none."""
    if stub or not getattr(prof, "numa_place", False) or os.environ.get(NUMA_ENV, "1") == "0" or not table:
        return {}
    if core not in table:
        return {}
    _, node, cpus = table[core]
    ex = set(parse_cpulist(getattr(prof, "cpu_exclude", "")))
    keep = [c for c in cpus if c not in ex]
    return {CPUS_ENV: fmt_cpulist(keep), NODE_ENV: str(node)} if keep else {}


def place_rank(log=print) -> dict:
    """A pool rank's first act (before torch): pin to GLM_PD_CPUS (those of them it is allowed) and prefer GLM_PD_NODE's
    memory. Never raises; the report holds what the rank got: cpus (its affinity), node (None when not pinned), policy
    ("preferred" or None when refused: a container's seccomp; the default local policy then), error."""
    global RANK_REPORT
    want, node = parse_cpulist(os.environ.get(CPUS_ENV, "")), os.environ.get(NODE_ENV)
    out, errors = dict(cpus=None, node=None, policy=None, error=None), []
    try:
        if want:
            mine = set(want) & os.sched_getaffinity(0)
            if mine:
                os.sched_setaffinity(0, mine)
                out["node"] = int(node) if node else None
            else:
                errors.append(f"none of {fmt_cpulist(want)} allowed")
        out["cpus"] = fmt_cpulist(os.sched_getaffinity(0))
    except OSError as e:
        errors.append(f"{type(e).__name__}: {e}")
    if out["node"] is not None:
        try:
            lib = ctypes.CDLL(None, use_errno=True)
            lib.syscall.restype = ctypes.c_long
            mask = (ctypes.c_ulong * 16)()
            mask[out["node"] // 64] = 1 << (out["node"] % 64)
            if lib.syscall(ctypes.c_long(_SET_MEMPOLICY[platform.machine()]), ctypes.c_int(MPOL_PREFERRED), mask,
                           ctypes.c_ulong(1024 + 1)) < 0:
                e = ctypes.get_errno()
                raise OSError(e, os.strerror(e))
            out["policy"] = "preferred"
        except (OSError, KeyError) as e:
            errors.append(f"set_mempolicy: {e}")
    out["error"] = "; ".join(errors) or None
    RANK_REPORT = out
    if want:
        log(f"P/D rank placement: {out}")
    return out
