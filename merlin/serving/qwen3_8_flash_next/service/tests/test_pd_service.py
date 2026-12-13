"""Plan 57's P/D service end to end on CPU: the real supervisor (three pools with their own gloo worlds), frontend,
router, memfd arenas, rank path (pd_rank.serve_pd: warm-up, hand-off self-tests, record broadcast, arena I/O, the
pool schedulers with a gloo barrier per hand-off batch) over the stub engines (pd_fake_engine: TP 2 x DP 2 per
pool, kv_shards 2, a decode collective per step). 12 rank processes; about 10 s per service launch.
"""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import http.client
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from merlin.serving.qwen3_8_flash_next.service import lifecycle

from .pd_fake_engine import pd_expected

ROOT = Path(__file__).resolve().parents[5]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Service:
    def __init__(self, tmp: Path, options: dict | None = None, env: dict | None = None):
        self.port = _free_port()
        self.log_dir = tmp / "logs"
        self.out = open(tmp / "service.out", "w")
        e = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", FLASHNEXT_RANK_THREADS="1",
                 NEURON_RT_VISIBLE_CORES="0-11", FLASHNEXT_FAKE_PD_OPTIONS=json.dumps(options or {}))
        e.update(env or {})
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "merlin.serving.qwen3_8_flash_next.service.tests.pd_fake_service",
             "--profile", "AGENTX_PD16", "--host", "127.0.0.1", "--port", str(self.port), "--log-dir",
             str(self.log_dir)], env=e, stdout=self.out, stderr=subprocess.STDOUT, start_new_session=True)
        self.tmp = tmp

    def output(self) -> str:
        self.out.flush()
        return (self.tmp / "service.out").read_text()

    def wait_ready(self, timeout=180.0) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise AssertionError(f"service exited {self.proc.returncode}:\n{self.output()[-4000:]}")
            try:
                if self.get("/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.5)
        raise AssertionError(f"service not ready in {timeout}s:\n{self.output()[-4000:]}")

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            c.close()

    def generate(self, rid, prompt, max_new, timeout=120):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("POST", "/generate", json.dumps(dict(request_id=rid, token_ids=prompt, max_new_tokens=max_new,
                                                           ignore_eos=True)), {"Content-Type": "application/json"})
            r = c.getresponse()
            body = r.read().decode()
            assert r.status == 200, (r.status, body)
            toks, reason = [], None
            for line in body.splitlines():
                ev = json.loads(line)
                toks += ev["token_ids"]
                reason = ev.get("finish_reason", reason)
            return toks, reason
        finally:
            c.close()

    def router(self, settle=1.5) -> dict:
        time.sleep(settle)  # the router's statistics reach the frontend every 0.5 s with the leaders' stats
        return self.get("/state")[1]

    def stop(self, timeout=120.0) -> int:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
            raise AssertionError("service did not stop within the SIGTERM budget")
        finally:
            self.out.close()


def prompt_of(seed, n):
    rnd = random.Random(seed)
    return [rnd.randrange(100, 50000) for _ in range(n)]


@pytest.fixture(scope="module", params=["sync", "async"])
def service(tmp_path_factory, request):
    """One service per hand-off mode: the synchronous one and FLASHNEXT_PD_ASYNC_HANDOFF=1 (imports in rounds inside
    the decode steps, exports read back inside the next prefill step); the tests below hold for both."""
    svc = Service(tmp_path_factory.mktemp("pd_service"), options=dict(arena_units=48),
                  env=dict(FLASHNEXT_PD_ASYNC_HANDOFF="1" if request.param == "async" else "0"))
    svc.mode = request.param
    try:
        svc.wait_ready()
        yield svc
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])
        # every rank exited with the supervisor (prctl death signal + group stop): nothing of the tree remains
        out = subprocess.run(["pgrep", "-s", str(svc.proc.pid)], capture_output=True, text=True).stdout.split()
        assert not out, out


def test_config_reports_the_pools(service):
    status, cfg = service.get("/config")
    assert status == 200 and cfg["profile"] == "FAKE_PD16" and cfg["disaggregated"] is True
    assert cfg["chips"] == 3 and cfg["cores"] == 12 and cfg["mtp_draft_tokens"] == 2 and cfg["mtp_al"] == 2.06
    assert [(p["name"], p["role"], p["chips"], p["world"], p["instances"]) for p in cfg["pools"]] == [
        ("prefill0", "prefill", [0], 4, 1), ("prefill1", "prefill", [1], 4, 1), ("decode", "decode", [2], 4, 1)]
    st = service.get("/state")[1]
    ready = st["replicas"][0]["ready"]
    assert set(ready["pools"]) == {"prefill0", "prefill1", "decode"}
    for name, info in ready["pools"].items():
        assert info["pd"]["role"] == ("decode" if name == "decode" else "prefill")
        assert info["pd_selftest"]["ok"] and info["pd"]["kv_shards"] == 2 and info["pd"]["tp"] == 2
        assert info["impls"] == {}  # every pool states its EngineConfig.impls in full (the fake profiles set none)
    dec = ready["pools"]["decode"]
    pre = [ready["pools"][n] for n in ("prefill0", "prefill1")]
    if service.mode == "async":  # the staging buffers, the staged import's and the export halves' self-tests
        assert dec["pd"]["async_handoff"]["staging_bytes"] > 0 and dec["pd_selftest"]["async"]["chunks"] >= 1
        assert all(p["pd"]["async_handoff"]["max_chunks"] == 16 and p["pd_selftest"]["async"] for p in pre)
    else:
        assert dec["pd"]["async_handoff"] is None and "async" not in dec["pd_selftest"]
        assert all(p["pd"]["async_handoff"] is None and "async" not in p["pd_selftest"] for p in pre)


def test_concurrent_requests_are_exact(service):
    reqs = [(f"c{i}", prompt_of(i, n), m) for i, (n, m) in enumerate(
        [(300, 9), (77, 5), (1000, 14), (33, 3), (520, 1), (2049, 6), (700, 40), (1500, 20), (64, 64), (257, 2)])]
    with ThreadPoolExecutor(len(reqs)) as ex:
        outs = list(ex.map(lambda a: service.generate(*a), reqs))
    for (rid, p, m), (toks, reason) in zip(reqs, outs):
        assert toks == pd_expected(p, m), rid
        assert reason == "length", rid
    st = service.router()
    router = st["replicas"][0]["stats"]["router"]
    assert router["inflight"] == 0 and router["arena"]["used_units"] == 0
    assert st["spec"]["drafted_tokens"] == 2 * st["spec"]["verify_steps"] > 0
    pools = st["replicas"][0]["stats"]["pools"]
    assert pools["prefill0"]["pd"]["exports"] > 0 and pools["prefill1"]["pd"]["exports"] > 0
    d = pools["decode"]
    if service.mode == "async":  # exports read back inside the steps; imports ran in rounds (2-block chunks)
        ax = [pools[n]["async_export"] for n in ("prefill0", "prefill1")]
        assert sum(a["exports"] for a in ax) == sum(pools[n]["pd"]["exports"] for n in ("prefill0", "prefill1"))
        assert all(a["sync_exports"] == 0 for a in ax) and any(a["latency_ms"]["finish_ms"] for a in ax)
        assert d["pd"]["async_chunks"] > d["pd"]["imported"] > 0 and d["pd"]["async_finals"] >= d["pd"]["imported"]
        assert d["latency_ms"]["join_steps"]["n"] > 0 and d["async_handoff"]["importing"] == 0
        assert d["latency_ms"]["import_step_ms"].get("n", 0) == 0
    else:
        assert "async_handoff" not in d and d["latency_ms"]["import_step_ms"].get("n", 0) > 0


def test_multi_turn_reuses_decode_retention(service):
    p1 = prompt_of(500, 2100)  # a retained match >= pd_decode_sched.MATCH_MIN (2048) steers the decode chip
    o1, _ = service.generate("t1", p1, 30)
    before = service.router()["replicas"][0]["stats"]["router"]["counters"]
    p2 = p1 + o1 + prompt_of(501, 70)
    o2, _ = service.generate("t2", p2, 25)
    assert o1 == pd_expected(p1, 30) and o2 == pd_expected(p2, 25)
    after = service.router()["replicas"][0]["stats"]["router"]["counters"]
    assert after["cd_hits"] == before["cd_hits"] + 1
    assert after["cd_tokens"] - before["cd_tokens"] == (2100 + 30 - 1) // 32 * 32


def test_one_token_request_ends_at_the_prefill(service):
    before = service.router()["replicas"][0]["stats"]["router"]["counters"]
    p = prompt_of(510, 900)
    o, reason = service.generate("one", p, 1)
    assert o == pd_expected(p, 1) and reason == "length"
    after = service.router()["replicas"][0]["stats"]["router"]["counters"]
    assert after["early_finish"] == before["early_finish"] + 1 and after["imports"] == before["imports"]
    assert after["exports"] == before["exports"]


def test_client_disconnect_cancels_and_frees(service):
    s = socket.create_connection(("127.0.0.1", service.port))
    body = json.dumps(dict(request_id="gone", token_ids=prompt_of(600, 1200), max_new_tokens=3000, ignore_eos=True))
    s.sendall(f"POST /generate HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
    buf = b""
    while b"token_ids" not in buf:  # the first streamed token: the request is decoding
        buf += s.recv(65536)
    s.close()
    for _ in range(40):
        router = service.router(0.5)["replicas"][0]["stats"]["router"]
        if router["inflight"] == 0:
            break
    assert router["inflight"] == 0 and router["arena"]["used_units"] == 0, router
    assert router["counters"]["cancels"] >= 1
    toks, _ = service.generate("after", prompt_of(601, 100), 5)  # still serving
    assert toks == pd_expected(prompt_of(601, 100), 5)


def test_a_hung_pool_fails_the_whole_service(tmp_path):
    svc = Service(tmp_path, options=dict(hang=dict(pool="decode", rank=1, after=3)),
                  env=dict(FLASHNEXT_PD_POOL_STALL_S="4"))
    try:
        svc.wait_ready()
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(lambda: svc.generate("h", prompt_of(700, 200), 50, timeout=60))
            code = svc.proc.wait(60)
            with pytest.raises(Exception):
                fut.result()
        out = svc.output()
        assert code == lifecycle.EXIT_INTERNAL, (code, out[-3000:])
        assert "pool decode (decode) leader silent" in out, out[-3000:]
    finally:
        svc.stop()


@pytest.mark.parametrize("mode", ["gate", "report"])
def test_a_failed_mtp_self_test_gates_or_reports(tmp_path, mode):
    """Plan 56's decode MTP protocol self-test failing (as on jobs 215 and 217): gate fails start-up with the report in
    the log; report (the default since job 217) records it in the decode pool's ready info and serves."""
    svc = Service(tmp_path, options=dict(mtp_selftest_fail=True), env=dict(FLASHNEXT_PD_MTP_SELFTEST=mode))
    try:
        if mode == "gate":
            code = svc.proc.wait(180)
            out = svc.output()
            assert code == lifecycle.EXIT_WARMUP, (code, out[-3000:])
            assert "MTP protocol self-test FAILED (gate)" in out and '"passed": false' in out, out[-3000:]
            return
        svc.wait_ready()
        ready = svc.get("/state")[1]["replicas"][0]["ready"]["pools"]["decode"]["mtp_selftest"]
        assert ready["ok"] is False and ready["mode"] == "report" and "group 1 tokens differ" in ready["error"]
        assert ready["report"]["passed"] is False
        assert "probe" not in ready  # the traced re-run is opt-in (FLASHNEXT_PD_MTP_PROBE=1)
        toks, _ = svc.generate("m", prompt_of(710, 120), 16)
        assert toks == pd_expected(prompt_of(710, 120), 16)
    finally:
        svc.stop()
