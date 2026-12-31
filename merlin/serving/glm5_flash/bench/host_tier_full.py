"""glm-agentx-uc-c64 plan 17: the host's memory with the served prefix tier FULL (one job, 64 cores, the harness image).

Question: with AGENTX_UC_C64's host tier full and the benchmark's client running, how much memory do the host and each
NUMA node keep, and do the tier's copies stay as fast?

The real service (frontend, both pools, every start-up check) and then the real client. Only the ranks' entry point
differs (`rank_worker`): a request whose cache_salt starts with SALT makes every prefill rank change the tier at that
request's admission, the same way on every rank. A fill adds the oldest-used entries the prefix cache could hold, until a
budget of the served config stops it (PrefixCache's cap, node and pool), each with its host tensors allocated on the rank's
helper thread as a spill's are, and every page written. So the client's own spills find a full tier and drop these entries
first, through the served path.
Phases: ready (tier empty); n1: the groups of node 1 full, the others empty (the worst case for a node); n0: the reverse;
full: every group; client: `agentx profile` as the measure runs it, stopped after --client-s. Each phase after ready ends
with the tier's round trips (host_tier.round_trip, 3 times, on every rank at once).
Per phase: MemAvailable, each node's, and each component's resident memory per node from /proc/<pid>/numa_maps, with the
even-split question answered for all that is not the tier.

Safety: `Guard` reads the host every GUARD_S and kills the service and the client below FLOOR_GB; a filling rank stops at
FILL_FLOOR_GB; a phase that would end below the floor is not started.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from merlin.serving.glm5_flash.service import host_memory as M
from merlin.serving.glm5_flash.service import pd_roles
from merlin.serving.glm5_flash.service import settings as S

MODULE, WORKER = "merlin.serving.glm5_flash.bench.host_tier_full", "merlin.serving.glm5_flash.service.worker"
SALT, MARK = "host-tier-full:", "HOSTFULL "
GIB, GB = 2 ** 30, 10 ** 9
FLOOR_GB, FILL_FLOOR_GB, NODE_FLOOR_GIB, GUARD_S = 150.0, 165.0, 15.0, 0.5
ENTRY_PAGES = 10  # pages per rank of one entry (j3's mean: 10.6)
TRIPS = 3
HOST_GIB, NODE_GIB, SPEED, FULL = 250.0, 75.0, 0.8, 0.97
LINES = (
    f"frozen before data. INVALID: a phase did not hold {FULL:g} of its groups' budget, a round trip was not bit for bit, or "
    f"the client had an error or no answer. KILL: the guard fired (MemAvailable < {FLOOR_GB:g} GB or a node < "
    f"{NODE_FLOOR_GIB:g} GiB). PASS: from the first fill to the end MemAvailable >= {HOST_GIB:g} GiB and each node >= "
    f"{NODE_GIB:g} GiB, and with the tier full the median rank spills and fills at >= {SPEED:g} of its start-up rate. Else MISS, "
    "with each line missed. Reported, no line: the split per component, the client's last 20 minutes extrapolated by an hour")


# ---------------------------------------------------------------------------------------------- the ranks' side
def fits(cache, g: int, cost: int) -> bool:
    """Whether the served budgets hold one more entry of `cost` in group g without a drop."""
    used, node, pool = cache.host_used, cache.host_node_bytes, cache.host_pool_bytes
    return (used[g] + cost <= cache.host_bytes and (pool is None or sum(used) + cost <= pool)
            and (node is None or sum(used[k] for k in cache.node_groups(g)) + cost <= node))


def add_entries(cache, groups) -> list:
    """The accounting of a fill, the same on every rank: entries of ENTRY_PAGES pages per rank, round robin over the groups
    while the budgets hold them, each less recently used than any served one. -> the new entries."""
    from array import array

    from merlin.serving.glm5_flash.service.prefix_cache import PAGE, HostEntry

    n = ENTRY_PAGES * cache.cp
    cost, new, todo = cache._host_cost(n), [], list(groups)
    while todo:
        for g in list(todo):
            if not fits(cache, g, cost):
                todo.remove(g)
                continue
            h = HostEntry(cache.next_hid, g, array("i", [h0 := cache.next_hid]) * (n * PAGE), f"{SALT}{h0}", n * PAGE, n,
                          cost, used=0)
            cache.next_hid += 1
            cache.hosts[g][h.hid] = h
            cache.host_used[g] += cost
            new.append(h)
    return new


def size(t) -> int:
    return len(t) if isinstance(t, (bytes, bytearray)) else t.numel() * t.element_size()


def held(lane) -> int:
    """The bytes of a lane's host entries."""
    return sum(size(t) for e in lane.store.values() for t in [p for c in e["pages"].values() for p in c] + list(e["kda"]))


def fill_store(lane, hids: list, src, available=None) -> int:
    """On the rank's helper thread: each entry's host tensors, allocated and written as a spill's. -> bytes written."""
    from merlin.serving.glm5_flash.service.prefix_cache import HOST_PAGES

    available = available or (lambda: M.meminfo()["MemAvailable"])
    nb = 0
    for hid in hids:
        if available() < FILL_FLOOR_GB * GB:
            raise MemoryError(f"host tier fill stopped: MemAvailable {available() / GB:.0f} GB < {FILL_FLOOR_GB:.0f}")
        pages = {}
        for c, i in enumerate(range(0, ENTRY_PAGES, HOST_PAGES)):
            pages[c], _ = lane.dev.host_pages(min(HOST_PAGES, ENTRY_PAGES - i))
            for p in pages[c]:
                p[:] = src
                nb += size(p)
        kda = lane.dev.host_kda(lane.dev.kda)
        for t in kda:
            t[:] = t.new_ones(()) if hasattr(t, "new_ones") else b"kda"
            nb += size(t)
        lane.store[hid] = {"pages": pages, "kda": kda}
    return nb


def act(cache, xfer, eng, ecfg, rank: int, spec: dict, log) -> dict:
    """One phase's change at an admission, on every rank: {"drop": groups, "fill": groups, "trips": n}."""
    from merlin.serving.glm5_flash.service import host_tier

    lane, t0, out = xfer.host.lanes.get(xfer.g), time.time(), dict(rank=rank, group=xfer.g, phase=spec["phase"])
    gone = [h for g in spec.get("drop", ()) for h in list(cache.hosts[g].values())]
    for h in gone:
        cache._host_forget(h)
    futs = [xfer.pool().submit(lane._drop, h.hid) for h in gone if h.group == xfer.g]
    new = add_entries(cache, spec.get("fill", ()))
    mine = [h.hid for h in new if h.group == xfer.g]
    if hasattr(lane.dev, "geom"):
        import torch

        src = torch.randn(lane.dev.geom.page_elems, generator=torch.Generator().manual_seed(rank)).to(torch.bfloat16)
    else:  # (the CPU stub's pages are bytes)
        src = b"page" * 256
    futs.append(xfer.pool().submit(fill_store, lane, mine, src))
    nb = [f.result(timeout=900) for f in futs][-1]
    out.update(entries=len(cache.hosts[xfer.g]), used=list(cache.host_used), wrote=nb, fill_s=round(time.time() - t0, 1),
               tensors=held(lane))
    if spec.get("trips"):  # (they write the last pages of the arena and snapshot slot 1: no idle entry may own those)
        for ents in cache.entries:
            for e in [e for e in ents.values() if e.owner is None]:
                cache._evict(e, spill=False)
        xfer.drain()
        need = 2 * (host_tier.WAVE_PAGES + 3) * cache.gran
        lo, hi = cache.free[xfer.g][-1]
        assert hi == cache.ntok and hi - lo >= need and 1 in cache.snap_free[xfer.g], (cache.free, cache.snap_free)
        out["trips"] = [host_tier.round_trip(eng, ecfg, rank, log) for _ in range(spec["trips"])]
    return out


def hook(attach, log=print):
    """pd_xfer.attach_rank, with the prefill pool's cache admitting SALT requests through `act` first (once each)."""

    def attach_rank(sched, eng, ecfg, rank, *a, **kw):
        x = attach(sched, eng, ecfg, rank, *a, **kw)
        if sched.role != "prefill":
            return x
        cache, seen = sched.cache, set()
        admit = cache.admit

        def admitted(rid, prompt, salt, *b, **kb):
            if isinstance(salt, str) and salt.startswith(SALT) and salt not in seen:
                seen.add(salt)
                log(MARK + json.dumps(act(cache, x, eng, ecfg, rank, json.loads(salt[len(SALT):]), log)))
                cache.version += 1
            return admit(rid, prompt, salt, *b, **kb)

        cache.admit = admitted
        return x

    return attach_rank


def rank_worker(argv: list) -> None:
    from merlin.serving.glm5_flash.service import pd_xfer, worker

    pd_xfer.attach_rank = hook(pd_xfer.attach_rank, lambda s: print(s, flush=True))
    worker.main(argv)


def serve(argv: list) -> None:
    """The service's own main, its ranks started through this module."""
    from merlin.serving.glm5_flash.service import frontend

    popen = frontend.subprocess.Popen

    def spawn(cmd, *a, **kw):
        cmd = list(cmd)
        if WORKER in cmd:
            i = cmd.index(WORKER)
            cmd[i:i + 1] = [MODULE, "rank"]
        return popen(cmd, *a, **kw)

    frontend.subprocess = type("P", (), {**vars(subprocess), "Popen": staticmethod(spawn)})
    frontend.main(argv)


# ---------------------------------------------------------------------------------------------- the host's side
_NODE = re.compile(r"\bN(\d+)=(\d+)")


def numa_maps(text: str) -> dict:
    """{(kind, node): bytes} of one /proc/<pid>/numa_maps; kinds: anon, arena (the hand-off's shared memory), file."""
    out: dict = defaultdict(int)
    for line in text.splitlines():
        size = re.search(r"kernelpagesize_kB=(\d+)", line)
        f = re.search(r"\bfile=(\S+)", line)
        kind = "anon" if f is None else "arena" if "memfd" in f[1] else "file"
        for n, pages in _NODE.findall(line):
            out[kind, int(n)] += int(pages) * 1024 * (int(size[1]) if size else 4)
    return dict(out)


def descendants(pid: int) -> list[int]:
    kids = defaultdict(list)
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                kids[int(Path(f"/proc/{d}/stat").read_text().rsplit(")", 1)[1].split()[1])].append(int(d))
            except (OSError, IndexError, ValueError):
                pass
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids[p]
    return out


def per_node(pids) -> dict:
    """{kind: {node: GiB}} summed over the processes (shared pages once per process that maps them)."""
    def one(p):
        try:
            return numa_maps(Path(f"/proc/{p}/numa_maps").read_text())
        except OSError:
            return {}

    tot: dict = defaultdict(lambda: defaultdict(float))
    with ThreadPoolExecutor(8) as ex:
        for m in ex.map(one, pids):
            for (kind, n), v in m.items():
                tot[kind][n] += v / GIB
    return {k: {n: round(v, 1) for n, v in sorted(d.items())} for k, d in tot.items()}


def components(service: int, client: int | None) -> dict:
    """{component: pids}: the ranks of each pool, the frontend, the client's tree, this process."""
    out: dict = defaultdict(list)
    for p in descendants(service):
        try:
            cmd = Path(f"/proc/{p}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        r = int(cmd[cmd.index(b"--replica") + 1]) if b"--replica" in cmd else None
        out["frontend" if r is None else S.PD_ROLES[r] + " ranks"].append(p)
    if client:
        out["client"] = descendants(client)
    out["this script"] = [os.getpid()]
    return dict(out)


def snapshot(service: int, client: int | None, tier: dict) -> dict:
    """The host now: totals, nodes, components per node, and all but the tier per node. tier: {node: bytes}."""
    m, nodes = M.meminfo(), M.node_meminfo()
    avail = M.node_available(m["MemAvailable"], nodes)
    g = lambda v: round(v / GIB, 1)  # noqa: E731
    out = dict(available=g(m["MemAvailable"]), node_available={n: g(v) for n, v in avail.items()},
               node={n: {k: g(x.get(k, 0)) for k in ("MemFree", "AnonPages", "Shmem", "FilePages", "PageTables",
                                                     "SUnreclaim")} for n, x in nodes.items()},
               parts={k: per_node(p) for k, p in components(service, client).items()},
               tier={n: g(v) for n, v in tier.items()})
    out["rest_unavailable"] = {n: round(g(nodes[n]["MemTotal"]) - g(avail[n]) - out["tier"].get(n, 0.0), 1) for n in nodes}
    ours = {n: sum(p.get("anon", {}).get(n, 0) for p in out["parts"].values()) for n in nodes}
    out["other_containers_anon"] = {n: round(g(nodes[n]["AnonPages"]) - v, 1) for n, v in ours.items()}
    return out


class Guard(threading.Thread):
    """Samples the host every GUARD_S, keeps the least per phase, and kills the process groups below the floor."""

    def __init__(self, path: Path, read=None, kill=os.killpg):
        super().__init__(daemon=True)
        self.path, self.kill, self.phase, self.pgids, self.fired = path, kill, "start", [], None
        self.read = read or (lambda: (lambda a: (a, M.node_available(a)))(M.meminfo()["MemAvailable"]))
        self.least: dict = {}
        self.series: list = []  # (time, phase, host GiB, nodes' GiB), one per 10 s
        self.done = threading.Event()

    def sample(self, now: float) -> None:
        avail, nodes = self.read()
        a, per = avail / GIB, {n: v / GIB for n, v in nodes.items()}
        least = self.least.setdefault(self.phase, [a, dict(per)])
        least[0] = min(least[0], a)
        least[1] = {n: min(v, least[1].get(n, v)) for n, v in per.items()}
        if not self.series or now - self.series[-1][0] >= 10:
            self.series.append((now, self.phase, round(a, 1), {n: round(v, 1) for n, v in per.items()}))
            with open(self.path, "a") as f:
                f.write(json.dumps(self.series[-1]) + "\n")
        if self.fired is None and (avail < FLOOR_GB * GB or min(per.values(), default=1e9) < NODE_FLOOR_GIB):
            self.fired = dict(phase=self.phase, available=round(a, 1), nodes={n: round(v, 1) for n, v in per.items()})
            for p in self.pgids:
                try:
                    self.kill(p, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    def run(self) -> None:
        while not self.done.wait(GUARD_S):
            self.sample(time.time())


def slope(series: list, span: float = 1200.0) -> float | None:
    """GiB per hour of MemAvailable over the client phase's last `span` seconds (least squares)."""
    pts = [(t, a) for t, ph, a, _ in series if ph == "client"]
    pts = [(t, a) for t, a in pts if t >= pts[-1][0] - span]
    if len(pts) < 10:
        return None
    mt, ma = statistics.fmean(t for t, _ in pts), statistics.fmean(a for _, a in pts)
    return 3600 * sum((t - mt) * (a - ma) for t, a in pts) / sum((t - mt) ** 2 for t, _ in pts)


def limit(prof, groups, nodes) -> dict:
    """{node: GiB} the served budgets let these groups hold together (all of a node's groups or none of them)."""
    left, out = prof.host_pool_gb, {}
    for n in sorted({nodes[g] for g in groups}):
        k = sum(1 for g in groups if nodes[g] == n)
        out[n] = min(k * prof.host_tier_gb * pd_roles.TP, left, prof.host_node_gb or left)
        left -= out[n]
    return out


def verdict(res: dict) -> dict:
    """LINES on the results."""
    if res.get("fired"):
        return dict(verdict="KILL", why=[f"the guard fired: {res['fired']}"])
    bad, miss = [], []
    for name, p in res["phases"].items():
        if p.get("want") and p["held"] < FULL * p["want"]:
            bad.append(f"{name}: the tier held {p['held']:.0f} of {p['want']:.0f} GiB")
        if not all(t["ok"] for r in p.get("ranks", []) for t in r.get("trips", [])):
            bad.append(f"{name}: a round trip differs")
    c = res.get("client") or {}
    if not c.get("returned") or c.get("errors"):
        bad.append(f"client: {c}")
    if bad:
        return dict(verdict="INVALID", why=bad)
    for name, (a, per) in res["least"].items():
        if name in ("start", "ready"):
            continue
        if a < HOST_GIB:
            miss.append(f"{name}: MemAvailable {a:.0f} GiB")
        miss += [f"{name}: node {n} {v:.0f} GiB" for n, v in per.items() if v < NODE_GIB]
    for k in ("spill_GBps", "fill_GBps"):
        base = statistics.median(res["startup"][k])
        got = statistics.median(t[k] for r in res["phases"]["full"]["ranks"] for t in r["trips"])
        res.setdefault("speed", {})[k] = dict(startup=base, full=got)
        if got < SPEED * base:
            miss.append(f"{k} {got:.2f} against {base:.2f} at start-up")
    return dict(verdict="MISS" if miss else "PASS", why=miss)


def http(url: str, body=None, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def marks(logs: Path, phase: str) -> list:
    out = []
    for p in sorted(logs.glob("rank_r0_*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith(MARK) and (d := json.loads(line[len(MARK):]))["phase"] == phase:
                out.append(d)
    return out


def startup_rates(logs: Path) -> dict:
    """The start-up round trips' rates, per rank (the tier empty)."""
    out: dict = dict(spill_GBps=[], fill_GBps=[])
    for p in sorted(logs.glob("rank_r0_*.log")):
        m = re.search(r"threaded host tier PASS.*'spill_GBps': ([\d.]+), 'fill_GBps': ([\d.]+)", p.read_text(errors="replace"))
        if m:
            out["spill_GBps"].append(float(m[1])), out["fill_GBps"].append(float(m[2]))
    return out


def client_command(task_dir: Path, base: str, out: Path) -> tuple[list, dict]:
    """The measure stage's own client command and environment (the task's locked evaluator, read only)."""
    from merlin.serving.glm5_flash.bench import agentx_run

    sys.path.insert(0, str(agentx_run.verify_lock(task_dir)))
    sys.dont_write_bytecode = True
    import agentx_bench
    import contract as contracts

    m = contracts.load(task_dir)["measurement"]
    m["benchmark_duration_s"] = json.loads((task_dir / "c64.json").read_text())["benchmark_duration_s"]
    agentx_bench.verify_corpus(m)
    mmap = tempfile.mkdtemp(prefix="agentx-mmap-")  # (as the evaluator: not among the job's artifacts)
    return (agentx_bench.command(base, m, "zai-org/GLM-5.3-Flash", os.environ.get("GLM_MODEL_DIR", "/model"),
                                 out / "agentx"), agentx_bench.harness_env(mmap))


def service_command(profile: str, port: int, logs: Path) -> list:
    return [sys.executable, "-m", MODULE, "serve", "--profile", profile, "--host", "127.0.0.1", "--port", str(port),
            "--log-dir", str(logs)]


def client_state(log: Path) -> dict:
    """The client's last progress line: requests returned and errors."""
    t = log.read_text(errors="replace") if log.is_file() else ""
    m = re.findall(r"returned=(\d+)/\d+.*?errors=(\d+)", t)
    return dict(returned=int(m[-1][0]), errors=int(m[-1][1])) if m else dict(returned=0, errors=0)


def main(a) -> int:
    out = Path(a.out).resolve()
    logs = out / "service"
    logs.mkdir(parents=True)
    prof = S.PROFILES[a.profile]
    p = S.PROFILES[prof.pd[0]]
    nodes = [pd_roles.group_node("prefill", g, pd_roles.POOL_WORLD, pd_roles.TP) for g in range(4)]
    on = lambda n: [g for g in range(4) if nodes[g] == n]  # noqa: E731
    print("LINES", LINES, flush=True)
    if a.dry:
        print("client", client_command(Path(a.task_dir).resolve(), "http://127.0.0.1:1", out)[0])
    print("budgets (GiB): pool", p.host_pool_gb, "node", p.host_node_gb, "cap per rank", p.host_tier_gb, "groups' nodes",
          nodes, flush=True)
    if a.dry:
        print("service", service_command(a.profile, 1, logs), "snapshot", json.dumps(snapshot(os.getpid(), None, {})))
        return 0
    res: dict = dict(lines=LINES, profile=a.profile, phases={}, client=None)
    guard = Guard(out / "memory.jsonl")
    guard.sample(time.time())
    if guard.fired:
        print(f"the host is short before the start: {guard.fired}")
        return 2
    guard.start()
    from merlin.serving.glm5_flash.service.frontend import _free_port

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, GLM_MTP_ACCEPT="synthetic")
    svc = subprocess.Popen(service_command(a.profile, port, logs), stdout=open(out / "service.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True, env=env)
    guard.pgids.append(svc.pid)
    client = None
    try:
        t0 = time.time()
        while True:
            if svc.poll() is not None:
                raise RuntimeError(f"the service exited {svc.returncode} before it was ready")
            if time.time() - t0 > a.ready_s:
                raise RuntimeError(f"the service was not ready after {a.ready_s:.0f} s")
            try:
                if http(base + "/health")["ready"]:
                    break
            except OSError:  # (not listening yet, or 503: warming up)
                pass
            time.sleep(a.poll_s)
        res["ready_s"] = round(time.time() - t0)
        guard.phase = "ready"
        res["startup"] = startup_rates(logs)

        def shot(name, tier, **kw):
            snap = snapshot(svc.pid, client.pid if client else None, tier)
            res["phases"][name] = dict(kw, snapshot=snap)
            print(name, json.dumps(res["phases"][name] | {"ranks": len(kw.get("ranks", []))}), flush=True)
            (out / "result.json").write_text(json.dumps(res, indent=1))
            return snap

        now = shot("ready", {})
        want: dict = {}
        for name, drop, fill in (("n1", [], on(1)), ("n0", on(1), on(0)), ("full", on(0), [0, 1, 2, 3])):
            want = limit(p, fill, nodes)
            if now["available"] - sum(want.values()) < FILL_FLOOR_GB * GB / GIB:
                raise RuntimeError(f"phase {name} would leave {now['available'] - sum(want.values()):.0f} GiB: not started")
            guard.phase = name
            spec = dict(phase=name, drop=drop, fill=fill, trips=TRIPS)
            http(base + "/v1/completions", dict(model="zai-org/GLM-5.3-Flash", prompt="The host tier.", max_tokens=1,
                                                cache_salt=SALT + json.dumps(spec)), timeout=1200)
            ranks = marks(logs, name)
            tier = defaultdict(int)
            for r in ranks:
                tier[nodes[r["group"]]] += r["tensors"]
            shot(name, tier, want=sum(want.values()), held=sum(tier.values()) / GIB, ranks=ranks)
        cmd, cenv = client_command(Path(a.task_dir).resolve(), base, out)
        guard.phase = "client"
        client = subprocess.Popen(cmd, stdout=open(out / "client.log", "w"), stderr=subprocess.STDOUT, env=cenv,
                                  start_new_session=True)
        guard.pgids.append(client.pid)
        t0, mid = time.time(), False
        while time.time() - t0 < a.client_s and guard.fired is None:
            if svc.poll() is not None or client.poll() is not None:
                break
            if not mid and time.time() - t0 > a.client_s / 2:
                mid = True
                shot("client_mid", tier)
            time.sleep(a.poll_s)
        alive = svc.poll() is None and client.poll() is None
        state = http(base + "/state", timeout=60)["replicas"][0] if alive else {}
        res["client"] = dict(client_state(out / "client.log"), alive=alive)
        if not alive:
            res["client"]["errors"] = res["client"].get("errors") or f"service {svc.poll()}, client {client.poll()}"
        res["served"] = {k: state.get(k) for k in ("xfer", "prefix_cache")}
        shot("client_end", tier)
        res["slope_gib_per_h"] = slope(guard.series)
    except Exception as e:  # noqa: BLE001 - the verdict says what is missing
        res["error"] = f"{type(e).__name__}: {e}"
        print("ERROR", res["error"], flush=True)
    finally:
        guard.done.set()
        for proc in (client, svc):
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
    res.update(fired=guard.fired, least=guard.least)
    if res.get("error") and not guard.fired:
        res["result"] = dict(verdict="INVALID", why=[res["error"]])
    else:
        res["result"] = verdict(res)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res["result"]), "least", json.dumps(guard.least), "speed", json.dumps(res.get("speed")), "slope",
          res.get("slope_gib_per_h"), flush=True)
    return 0 if res["result"]["verdict"] == "PASS" else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["rank"]:
        rank_worker(sys.argv[2:])
    elif sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--profile", default="AGENTX_UC_C64")
        ap.add_argument("--task-dir", default=".vibesys/tasks/glm-agentx-uc-c64")
        ap.add_argument("--ready-s", type=float, default=4200)
        ap.add_argument("--client-s", type=float, default=2700)
        ap.add_argument("--dry", action="store_true")  # the commands and one snapshot of this host, nothing started
        ap.add_argument("--poll-s", type=float, default=3)
        sys.exit(main(ap.parse_args()))
