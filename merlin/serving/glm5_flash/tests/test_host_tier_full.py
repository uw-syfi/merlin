"""bench/host_tier_full.py (glm-agentx-uc-c64 plan 17's device test) on CPU: the fill against the served prefix cache and
the real host-tier lane, the whole bench against a stand-in service and client, its guard and its verdicts, and the real
multi-process service on the CPU stub with the bench's rank entry point."""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from merlin.serving.glm5_flash.bench import host_tier_full as B
from merlin.serving.glm5_flash.service import settings as S
from merlin.serving.glm5_flash.service.prefix_cache import PAGE, PrefixCache

GIB = 2 ** 30
POOL = int(S.AGENTX_UC_C64_PD_P_HOST_POOL_GB)  # (the tests follow the profile's size)


# ---------------------------------------------------------------------------------------------- the ranks' side
class _Dev:
    """A rank's host side of `DeviceStore`, pages of 64 floats."""

    def __init__(self):
        import torch

        self.geom = types.SimpleNamespace(page_elems=64)
        self.kda = [torch.zeros(3, dtype=torch.bfloat16), torch.zeros(2)]

    def host_pages(self, n):
        import torch

        return [torch.empty(64, dtype=torch.bfloat16) for _ in range(n)], None

    def settle(self):
        pass

    def host_kda(self, outs):
        import torch

        return [torch.empty(tuple(o.shape), dtype=o.dtype) for o in outs]


def _rank(rank):
    """(cache, xfer) of a rank whose group is `rank`: 4 groups, 40 entries of ENTRY_PAGES pages per node."""
    from merlin.serving.glm5_flash.service import host_tier

    page, snap = 128, 14
    cost = B.ENTRY_PAGES * page + snap
    c = PrefixCache(4, 64 * 8 * PAGE, 4, gran=8 * PAGE, host_bytes=40 * cost, page_bytes=page, snap_bytes=snap,
                    host_pool_bytes=80 * cost, host_node_bytes=40 * cost, host_nodes=(1, 1, 0, 0))
    ex = ThreadPoolExecutor(1)
    x = types.SimpleNamespace(g=rank, pool=lambda: ex, drain=lambda: None)
    x.host = types.SimpleNamespace(lanes={rank: host_tier.Lane(rank, _Dev(), x, None)})
    return c, x


def _act(monkeypatch, ranks, spec):
    monkeypatch.setattr(B.M, "meminfo", lambda *a: {"MemAvailable": 10 ** 12})
    return [B.act(c, x, None, None, x.g, spec, print) for c, x in ranks]


def test_the_phases_fill_what_the_budgets_hold(monkeypatch):
    ranks = [_rank(g) for g in range(4)]
    cost = ranks[0][0]._host_cost(B.ENTRY_PAGES * 8)
    for spec, want in ((dict(phase="n1", fill=[0, 1]), [20, 20, 0, 0]),
                       (dict(phase="n0", drop=[0, 1], fill=[2, 3]), [0, 0, 20, 20]),
                       (dict(phase="full", drop=[2, 3], fill=[0, 1, 2, 3]), [20] * 4)):
        out = _act(monkeypatch, ranks, spec)
        for o, (c, x) in zip(out, ranks, strict=True):
            assert o["used"] == [n * cost for n in want] == c.host_used  # (every rank: the same accounting)
            assert o["tensors"] == want[x.g] * cost and o["entries"] == want[x.g]  # (and its own group's bytes)
            assert o["wrote"] == want[x.g] * cost
            c.check()


def test_a_served_spill_replaces_a_filled_entry(monkeypatch):
    ranks = [_rank(g) for g in range(4)]
    _act(monkeypatch, ranks, dict(phase="full", fill=[0, 1, 2, 3]))
    for c, _ in ranks:
        p = list(range(5, 20005))
        d = c.admit(1, p, None, 19998, 16 * PAGE, lambda g: g == 0)
        assert d.kind == "miss" and c.snapshot(d.entry, 19968) is not None
        c.release(d.entry)
        c._evict(d.entry)
        kinds = [[op[0] for op in ops] for ops in c.take_ops()]
        assert "hdrop" in kinds[0] + kinds[1] and not kinds[2] and not kinds[3]
        assert c.stats["host_node_drops"] >= 1 and c.stats["host_pool_drops"] == 0
        c.check()


def test_round_trips_run_only_on_free_pages(monkeypatch):
    """An idle entry gives up the arena's last pages and snapshot 1 before the trips write there; a live one stops them."""
    from merlin.serving.glm5_flash.service import host_tier

    monkeypatch.setattr(host_tier, "WAVE_PAGES", 4)
    monkeypatch.setattr(host_tier, "round_trip", lambda *a: dict(ok=True))
    c, x = _rank(0)
    d = c.admit(1, list(range(5, 20005)), None, 19998, 16 * PAGE, lambda g: g == 0)
    assert c.snapshot(d.entry, 19968) == 1
    with pytest.raises(AssertionError):
        _act(monkeypatch, [(c, x)], dict(phase="full", trips=2))
    c.release(d.entry)
    out = _act(monkeypatch, [(c, x)], dict(phase="full", fill=[0, 1, 2, 3], trips=2))
    assert out[0]["trips"] == [dict(ok=True)] * 2 and not c.entries[0] and 1 in c.snap_free[0]
    assert c.free[0] == [[c.gran, c.ntok]] and c.stats["host_spills"] == 0
    c.check()


def test_a_fill_stops_above_the_floor(monkeypatch):
    _, x = _rank(0)
    lane = x.host.lanes[0]
    left = iter([10 ** 12, 10 ** 12, 1, 1])
    import torch

    with pytest.raises(MemoryError, match="fill stopped"):
        B.fill_store(lane, [1, 2, 3], torch.ones(64, dtype=torch.bfloat16), available=lambda: next(left))
    assert sorted(lane.store) == [1, 2]


def test_only_the_marked_request_acts_and_once(monkeypatch):
    c, x = _rank(1)
    calls = []
    monkeypatch.setattr(B, "act", lambda *a: calls.append(a[5]) or {"phase": "n1"})
    sched = types.SimpleNamespace(role="prefill", cache=c)
    assert B.hook(lambda *a, **k: x, lambda s: None)(sched, None, None, 0) is x
    ok, no = (lambda g: True), (lambda g: False)
    salt = B.SALT + json.dumps(dict(phase="n1", fill=[0, 1]))
    c.admit(1, list(range(300)), "other", 298, 8 * PAGE, ok)
    assert calls == []
    assert c.admit(2, list(range(300)), salt, 298, 8 * PAGE, no).kind == "wait"
    c.admit(2, list(range(300)), salt, 298, 8 * PAGE, ok)
    assert calls == [dict(phase="n1", fill=[0, 1])]


# ---------------------------------------------------------------------------------------------- the host's side
def test_numa_maps():
    t = ("7f01 default anon=100 dirty=100 N0=60 N1=40 kernelpagesize_kB=4\n"
         "7f02 default file=/memfd:arena0\\040(deleted) dirty=2 N1=2 kernelpagesize_kB=4\n"
         "7f03 default file=/usr/lib/x.so mapped=3 N0=3 kernelpagesize_kB=4\n7f04 default\n"
         "7f05 default huge anon=1 N0=1 kernelpagesize_kB=2048\n")
    k = {a: v // 1024 for a, v in B.numa_maps(t).items()}
    assert k == {("anon", 0): 240 + 2048, ("anon", 1): 160, ("arena", 1): 8, ("file", 0): 12}


def test_limits_of_the_served_profile():
    p, nodes = S.PROFILES["AGENTX_UC_C64_PD_P"], [1, 1, 0, 0]
    assert B.limit(p, [0, 1], nodes) == {1: POOL / 2} and B.limit(p, [0, 1, 2, 3], nodes) == {0: POOL / 2, 1: POOL / 2}
    import dataclasses

    one = dataclasses.replace(p, host_node_gb=None)
    assert B.limit(one, [0, 1], nodes) == {1: POOL}


def test_the_guard_kills_below_either_floor(tmp_path):
    for a, nodes, fires in ((151e9, {0: 60e9, 1: 91e9}, False), (149e9, {0: 60e9, 1: 89e9}, True),
                            (400e9, {0: 10e9, 1: 390e9}, True)):
        killed = []
        g = B.Guard(tmp_path / "m", read=lambda a=a, n=nodes: (a, n), kill=lambda p, s: killed.append((p, s)))
        g.pgids = [7, 8]
        g.sample(0.0), g.sample(1.0)
        assert killed == ([(7, signal.SIGKILL), (8, signal.SIGKILL)] if fires else []) and bool(g.fired) is fires


def _good():
    trip = dict(ok=True, spill_GBps=2.6, fill_GBps=4.6)
    ph = dict(want=848, held=847.0, ranks=[dict(trips=[trip])])
    return dict(phases=dict(ready={}, full=ph), client=dict(returned=50, errors=0), fired=None,
                startup=dict(spill_GBps=[2.7], fill_GBps=[4.7]),
                least=dict(ready=[1000, {0: 1, 1: 1}], full=[260, {0: 130, 1: 130}], client=[255, {0: 120, 1: 135}]))


@pytest.mark.parametrize("change, want", [
    ({}, "PASS"), ({"fired": {"phase": "full"}}, "KILL"), ({"client": {"returned": 0, "errors": 0}}, "INVALID"),
    ({"client": {"returned": 5, "errors": 1}}, "INVALID"), ({"held": 800.0}, "INVALID"), ({"ok": False}, "INVALID"),
    ({"least": [249, {0: 120, 1: 129}]}, "MISS"), ({"least": [260, {0: 74, 1: 186}]}, "MISS"),
    ({"fill_GBps": 3.0}, "MISS")])
def test_verdicts(change, want):
    r = copy.deepcopy(_good())
    full = r["phases"]["full"]
    for k, v in change.items():
        if k == "held":
            full["held"] = v
        elif k == "least":
            r["least"]["client"] = v
        elif k in ("ok", "fill_GBps"):
            full["ranks"][0]["trips"][0][k] = v
        else:
            r[k] = v
    got = B.verdict(r)
    assert got["verdict"] == want and bool(got["why"]) == (want != "PASS"), got


FAKE = r'''
import http.server, json, sys, time
logs, salt, mark = sys.argv[2], sys.argv[3], sys.argv[4]
trip = dict(ok=True, spill_GBps=2.6, fill_GBps=4.6)
out = open(logs + "/rank_r0_00.log", "a")
print("threaded host tier PASS: spill -> fill: {'spill_GBps': 2.65, 'fill_GBps': 4.65, 'seconds': 1}", file=out, flush=True)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.send(dict(ready=True) if self.path == "/health" else dict(replicas=[dict(xfer={"a": 1})]))
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); s = json.loads(b["cache_salt"][len(salt):])
        for g in range(4):
            n = GIB if g in s["fill"] else 0
            print(mark + json.dumps(dict(phase=s["phase"], group=g, tensors=n, trips=[trip])), file=out, flush=True)
        self.send({})
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''.replace("GIB", str(POOL // 4 * GIB))
CLIENT = "import time\nprint('Phase warmup progress | returned=5/707 | sent=67 | errors=0', flush=True)\ntime.sleep(99)"


@pytest.mark.parametrize("avail, want", [(1200, "PASS"), (POOL + 100, "INVALID"), (130, None)])
def test_the_bench_end_to_end_on_a_stand_in(tmp_path, monkeypatch, avail, want):
    monkeypatch.setattr(B.M, "meminfo", lambda *a: {"MemAvailable": avail * GIB})
    monkeypatch.setattr(B.M, "node_available", lambda a, n=None: {0: a // 2, 1: a // 2})
    node = {k: 0 for k in ("MemFree", "AnonPages")} | {"MemTotal": 1000 * GIB}
    monkeypatch.setattr(B.M, "node_meminfo", lambda *a: {0: node, 1: node})
    monkeypatch.setattr(B, "service_command", lambda prof, port, logs: [
        sys.executable, "-c", FAKE, str(port), str(logs), B.SALT, B.MARK])
    monkeypatch.setattr(B, "client_command", lambda *a: ([sys.executable, "-c", CLIENT], dict(os.environ)))
    a = argparse.Namespace(out=str(tmp_path / "o"), profile="AGENTX_UC_C64", task_dir=".", ready_s=60, client_s=3,
                           poll_s=0.2, dry=False)
    rc = B.main(a)
    if want is None:
        assert rc == 2 and not (tmp_path / "o" / "service.log").exists()  # (short before the start: nothing launched)
        return
    r = json.loads((tmp_path / "o" / "result.json").read_text())
    assert r["result"]["verdict"] == want and rc == (0 if want == "PASS" else 1), r["result"]
    if want == "PASS":
        assert list(r["phases"]) == ["ready", "n1", "n0", "full", "client_mid", "client_end"]
        assert [r["phases"][k]["held"] for k in ("n1", "n0", "full")] == [POOL / 2, POOL / 2, POOL] and r["served"]["xfer"] == {"a": 1}
    else:
        assert "phase full would leave" in r["result"]["why"][0]


def test_the_real_service_on_the_stub_fills_at_an_admission(tmp_path):
    """The bench's service and rank entry points on stub ranks: two phases by request over HTTP; every prefill rank reports
    each once, with the same accounting, and the service still answers."""
    pytest.importorskip("aiohttp")
    if not os.path.isdir(os.environ.get("GLM_MODEL_DIR", "/model")):
        pytest.skip("no tokenizer")
    from merlin.serving.glm5_flash.service.frontend import _free_port

    port, logs = _free_port(), tmp_path / "logs"
    logs.mkdir()
    env = dict(os.environ, GLM_SERVICE_TEST_STUB="1", GLM_HOST_TIER_GB="0.05", GLM_STUB_PREFILL_MS="0",
               GLM_STUB_DECODE_MS="0", GLM_STUB_DECODE16_MS="0", GLM_RANK_THREADS="1")
    with open(tmp_path / "service.log", "w") as f:
        p = subprocess.Popen(B.service_command("AGENTX_UC_C64", port, logs), stdout=f, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.time()
        while True:
            assert p.poll() is None and time.time() - t0 < 600, (tmp_path / "service.log").read_text()[-3000:]
            try:
                if B.http(base + "/health")["ready"]:
                    break
            except OSError:
                pass
            time.sleep(1)
        for spec in (dict(phase="n1", fill=[0, 1]), dict(phase="full", drop=[0, 1], fill=[0, 1, 2, 3])):
            body = dict(model="zai-org/GLM-5.3-Flash", prompt="The host tier.", max_tokens=1)
            assert B.http(base + "/v1/completions", dict(body, cache_salt=B.SALT + json.dumps(spec)), 120)["choices"]
            assert B.http(base + "/v1/completions", body, 120)["choices"]
            got = B.marks(logs, spec["phase"])
            assert len(got) == len(list(logs.glob("rank_r0_*.log"))) and len({json.dumps(r["used"]) for r in got}) == 1
            assert [n > 0 for n in got[0]["used"]] == [g in spec["fill"] for g in range(4)]
            assert all((r["entries"] > 0) == (r["group"] in spec["fill"]) for r in got)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(60)
