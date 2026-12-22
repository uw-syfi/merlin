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
import tempfile
import time
import http.client
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from merlin.serving.qwen3_8_flash_next.service import lifecycle
from merlin.serving.qwen3_8_flash_next.service.pd_rank import EXPORT_ASYNC_CHUNKS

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
        self.env = e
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

    def router(self, settle=None) -> dict:
        """/state once the leaders' statistics caught up: they reach the frontend every 0.5 s (the router's push of
        the leaders' stats, emitted every 0.5 s unless FLASHNEXT_PD_STATS_PERIOD_S says otherwise: the job driver's
        wait, pd16_job.state_fresh_s, 1.5 s at the default)."""
        if settle is None:
            from merlin.serving.qwen3_8_flash_next.service.pd16_job import state_fresh_s

            settle = state_fresh_s(self.env)
        time.sleep(settle)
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


def rank_dirs(svc) -> list[str]:
    """Every rank's working folder (/proc/<pid>/cwd of provenance.json's rank pids) and their folder: one fresh
    qfn_r<rank>_* folder per rank, all inside the supervisor's qfn_svc_* folder under TMPDIR (plan 145)."""
    prov = json.loads((svc.log_dir / "service" / "provenance.json").read_text())
    ranks = [(r, pid) for g in prov["replicas"] for r, pid in enumerate(g["rank_pids"])]
    dirs = [os.readlink(f"/proc/{pid}/cwd") for _, pid in ranks]
    assert len(set(dirs)) == len(dirs) == 12, dirs
    assert all(os.path.basename(d).startswith(f"qfn_r{r}_") for (r, _), d in zip(ranks, dirs)), dirs
    roots = {os.path.dirname(d) for d in dirs}
    assert len(roots) == 1, roots
    root = roots.pop()
    assert os.path.basename(root).startswith("qfn_svc_") and os.path.dirname(root) == tempfile.gettempdir(), root
    return dirs + [root]


def prompt_of(seed, n):
    rnd = random.Random(seed)
    return [rnd.randrange(100, 50000) for _ in range(n)]


@pytest.fixture(scope="module", params=["sync", "async", "async-prefilled", "async-prefilled-lookahead",
                                        "async-prefilled-lookahead-reader",
                                        "async-soft-lookahead-reader-slab", "async-soft-lookahead-reader-slab-ring"])
def service(tmp_path_factory, request):
    """One service per hand-off mode: the synchronous one and FLASHNEXT_PD_ASYNC_HANDOFF=1 (imports in rounds inside
    the decode steps, exports read back inside the next prefill step), the latter also with
    FLASHNEXT_PD_ANNOUNCE=prefilled (job C's: the decode pool hears of a request once its prompt is done), and that
    under plan 68's one-step-lookahead decode loop (pd_decode_lookahead: the decode engine "runs the chain"), and that
    with plan 97's leader inbox reader thread (FLASHNEXT_INBOX_READER=1); and plan
    121's prompt slab (FLASHNEXT_PROMPT_SLAB=1: prompts by reference) under the soft announce (a hint at arrival, the
    announce at "prefilled"), the decode lookahead and the reader; and with it plan 121's shared-memory ring
    (FLASHNEXT_SHM_RING=exchange,agree,cdll, the served binding: every pool's exchange and the prefill export agree,
    cross-checked through Gloo every 8 exchanges); the tests below hold for all seven."""
    mode, *rest = request.param.split("-")
    announce = "prefilled" if "prefilled" in rest else "soft" if "soft" in rest else ""
    lookahead = "lookahead" in rest
    reader = "reader" in rest
    slab = "slab" in rest
    ring = "ring" in rest
    gc_sync = "2,3" if announce else ""  # job C's variant also collects in step with the pool (pd_rank.SyncGc)
    svc = Service(tmp_path_factory.mktemp("pd_service"), options=dict(arena_units=48, lookahead=lookahead),
                  env=dict(FLASHNEXT_PD_ASYNC_HANDOFF="1" if mode == "async" else "0",
                           FLASHNEXT_PD_ANNOUNCE=announce or "arrival", FLASHNEXT_PD_GC_SYNC=gc_sync,
                           FLASHNEXT_INBOX_READER="1" if reader else "0",
                           FLASHNEXT_PROMPT_SLAB="1" if slab else "0",
                           FLASHNEXT_SHM_RING="exchange,agree,cdll" if ring else "0",
                           FLASHNEXT_SHM_RING_CHECK_EVERY="8"))
    svc.mode, svc.announce, svc.gc_sync, svc.lookahead = mode, announce or "arrival", gc_sync, lookahead
    svc.reader, svc.slab, svc.ring = reader, slab, ring
    try:
        svc.wait_ready()
        svc.rank_dirs = rank_dirs(svc)
        yield svc
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])
        # every rank exited with the supervisor (prctl death signal + group stop): nothing of the tree remains
        out = subprocess.run(["pgrep", "-s", str(svc.proc.pid)], capture_output=True, text=True).stdout.split()
        assert not out, out
        # nor of the ranks' working folders (the ranks end on SIGTERM; the supervisor removes its folder of them)
        left = [d for d in getattr(svc, "rank_dirs", []) if os.path.exists(d)]
        assert not left, left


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
    assert ready["announce"] == service.announce
    dec = ready["pools"]["decode"]
    pre = [ready["pools"][n] for n in ("prefill0", "prefill1")]
    if service.mode == "async":  # the staging buffers, the staged import's and the export halves' self-tests
        assert dec["pd"]["async_handoff"]["staging_bytes"] > 0 and dec["pd_selftest"]["async"]["chunks"] >= 1
        assert all(p["pd"]["async_handoff"]["max_chunks"] == EXPORT_ASYNC_CHUNKS == 21 for p in pre)
        assert all(p["pd_selftest"]["async"]["spill"] and p["pd_selftest"]["async"]["max_chunks"] == 21 for p in pre)
    else:
        assert dec["pd"]["async_handoff"] is None and "async" not in dec["pd_selftest"]
        assert all(p["pd"]["async_handoff"] is None and "async" not in p["pd_selftest"] for p in pre)
    assert dec["pd"]["lookahead"] is service.lookahead  # plan 68: the decode loop, and its start-up self-test
    assert (dec.get("lookahead_selftest") or {}).get("ok") is (True if service.lookahead else None)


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
    if service.lookahead:  # every decode step launched under the previous one's host work, none synchronously
        la = d["lookahead"]
        assert la["overlap"]["fallback"] == 0 and la["overlap"]["ahead"] >= d["pd"]["decode_steps"] > 0, la
        assert la["prepare"]["launches"] == d["pd"]["decode_steps"] and la["prepare"]["unprepared"] == 0, la
    else:
        assert "lookahead" not in d


def test_prompts_travel_through_the_slab(service):
    """Plan 121 stage 2a: with FLASHNEXT_PROMPT_SLAB=1 every rank attached the slab (its header checked before the
    warm-up), every request's prompt went by reference (none inline), the outputs are exact, and every retired
    request's region is held for reuse; without it, no slab anywhere."""
    pools = service.get("/state")[1]["replicas"][0]["ready"]["pools"]
    for name, info in pools.items():
        sl = info["pd"]["prompt_slab"]
        assert (sl is not None) is service.slab, (name, sl)
        if sl is not None:
            assert sl["bytes"] == 2 * 2**30 and sl["unit"] == 4096 and sl["version"] == 1, sl
    before = service.router()["replicas"][0]["stats"]["router"].get("prompt_slab")
    assert (before is not None) is service.slab
    # (not a 1-token prompt with an import: the router's n-gram context [t0] differs from the export's [eos, t0] and
    # the decode pool refuses the record, with or without the slab)
    reqs = [(f"sl{i}", prompt_of(1100 + i, n), m) for i, n, m in ((0, 11_000, 3), (1, 2, 2), (2, 2049, 9))]
    with ThreadPoolExecutor(len(reqs)) as ex:
        outs = list(ex.map(lambda a: service.generate(*a, timeout=240), reqs))
    assert [o[0] for o in outs] == [pd_expected(p, m) for _, p, m in reqs]
    if not service.slab:
        return
    after = service.router()["replicas"][0]["stats"]["router"]["prompt_slab"]
    assert after["puts"] - before["puts"] == len(reqs) and after["inline"] == 0, (before, after)
    assert after["put_tokens"] - before["put_tokens"] == 11_000 + 2 + 2049
    assert after["frees"] == after["puts"] and after["held"] + after["reused"] == after["frees"], after


def test_pools_exchange_through_the_shm_ring(service):
    """Plan 121 step 1: with FLASHNEXT_SHM_RING=exchange,agree,cdll every pool attached its ring, passed the self-test
    against Gloo (64 payloads over the ring's end, 64 agrees) and serves through it: the outputs are exact, every rank
    of every pool consumed the same messages (the Gloo cross-checks every 8 exchanges passed) and the prefill pools'
    export agrees went through it; without the flag, no ring anywhere."""
    reqs = [(f"rg{i}", prompt_of(1300 + i, n), m) for i, n, m in ((0, 9000, 5), (1, 40, 3), (2, 3000, 8), (3, 700, 2))]
    with ThreadPoolExecutor(len(reqs)) as ex:
        outs = list(ex.map(lambda a: service.generate(*a, timeout=240), reqs))
    assert [o[0] for o in outs] == [pd_expected(p, m) for _, p, m in reqs]
    rep = service.router()["replicas"][0]
    for name in ("prefill0", "prefill1", "decode"):
        info = rep["ready"]["pools"][name]["pd"]["shm_ring"]
        st = rep["stats"]["pools"][name].get("shm_ring")
        if not service.ring:
            assert info is None and st is None, (name, info, st)
            continue
        assert info["transport"] == "ring" and info["parts"] == ["agree", "exchange"], (name, info)
        assert info["binding"] == st["binding"] == "cdll", (name, info, st)
        assert info["self_test"]["ok"] and info["self_test"]["payloads"] == 64 and info["build"]["sha256"], info
        assert st["messages"] > 0 and st["checks"] > 0 and st["check_every"] == 8, (name, st)
        if name != "decode":  # export2's agree (the stub's async hand-off)
            assert st["agrees"] > 0, (name, st)


def test_a_host_without_a_compiler_serves_on_the_fallbacks(tmp_path):
    """Plans 114 and 121 on a host that cannot build the native libraries ($CXX names a missing compiler), with the
    served deployment's native host paths (native tries and tiers, rings for exchange and agree, the slab): the
    service still starts. Every rank falls back with one log line (the rings to Gloo by the pool's vote, the tries and
    tiers to their exact Python twins), every pool's ready info and the supervisor's ready line name the fallback,
    and the outputs are exact."""
    svc = Service(tmp_path, options=dict(arena_units=48),
                  env=dict(FLASHNEXT_NATIVE_TRIE="dec,tier", FLASHNEXT_SHM_RING="exchange,agree,cdll",
                           FLASHNEXT_PROMPT_SLAB="1", FLASHNEXT_EXCH_HDR_NP="1", CXX="/nonexistent/g++",
                           FLASHNEXT_NATIVE_DIR=str(tmp_path / "native")))
    try:
        svc.wait_ready()
        reqs = [(f"nc{i}", prompt_of(1500 + i, n), m) for i, n, m in ((0, 3000, 5), (1, 40, 3))]
        with ThreadPoolExecutor(len(reqs)) as ex:
            outs = list(ex.map(lambda a: svc.generate(*a, timeout=240), reqs))
        assert [o[0] for o in outs] == [pd_expected(p, m) for _, p, m in reqs]
        pools = svc.router()["replicas"][0]["ready"]["pools"]
        for name in ("prefill0", "prefill1", "decode"):
            pd = pools[name]["pd"]
            assert pd["shm_ring"]["transport"] == "gloo", (name, pd["shm_ring"])
            nat = pd["native_trie" if name == "decode" else "native_tier"]
            assert nat["backend"] == "py" and "/nonexistent/g++" in nat["fallback"], (name, nat)
        out = svc.output()
        for name in ("prefill0", "prefill1", "decode"):
            line = next(x for x in out.splitlines() if f"{name} (" in x and ") ready: " in x)
            assert "FALLBACK shm ring -> Gloo" in line and "-> Python" in line, line
        assert out.count("native trie: FALLBACK to the Python tries") == 4, out[-3000:]  # the decode pool's ranks
        assert out.count("native tier: FALLBACK to the Python tiers") == 8, out[-3000:]  # the prefill pools' ranks
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])


def test_pools_report_their_gc_pauses(service):
    """Every pool's leader reports its process's GC pauses since start (histogram, full collections); with
    FLASHNEXT_PD_GC_SYNC the automatic collector is off and full collections ran at the step intervals."""
    for i in range(3):
        p = prompt_of(700 + i, 1500)
        assert service.generate(f"gc{i}", p, 8)[0] == pd_expected(p, 8)
    pools = service.router()["replicas"][0]["stats"]["pools"]
    fulls = 0
    for name in ("prefill0", "prefill1", "decode"):
        g, total = pools[name]["gc"], pools[name]["steps"]["total"]  # the same stats() call: consistent
        assert sum(g["hist"].values()) == g["n"] and g["frozen"] > 0, (name, g)  # warm_rank froze the start-up heap
        if service.gc_sync:  # one full collection per crossing of the executed-step count (>=: start-up ones)
            every = 3 if name == "decode" else 2
            assert g["sync_every"] == every and not g["auto"] and g["full_n"] >= total // every, (name, g, total)
            fulls += g["full_n"]
            if name != "decode":  # every rank collected at the same executed steps: equal counts at every gather
                sp = pools[name]["rank_spread"]
                assert all(e["gc_full_agree"] and e["ranks"] == 4 for e in sp), sp
        else:
            assert g["sync_every"] == 0 and g["auto"], (name, g)
    assert fulls >= 1 or not service.gc_sync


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
        # the default settle, as every other read here: the router pushes its statistics on a leader's emit, at
        # least STATS_PUSH_S (0.5 s) after its last push, so a 0.5 s read could still return the push from before
        # this request (inflight 0, cancels 0) and end this loop
        router = service.router()["replicas"][0]["stats"]["router"]
        if router["inflight"] == 0:
            break
    assert router["inflight"] == 0 and router["arena"]["used_units"] == 0, router
    assert router["counters"]["cancels"] >= 1, router
    toks, _ = service.generate("after", prompt_of(601, 100), 5)  # still serving
    assert toks == pd_expected(prompt_of(601, 100), 5)


def test_prompts_larger_than_the_inbox_pipe_are_exact(service):
    """Records larger than the leader inbox's 64 KiB pipe (11,000 token ids: ~66 kB of JSON; the feeder blocks
    mid-record until the leader reads), a burst of them with short ones between, and an early finish."""
    reqs = [(f"big{i}", prompt_of(800 + i, 11_000 if i % 2 == 0 else 400), 1 if i == 3 else 4) for i in range(6)]
    with ThreadPoolExecutor(len(reqs)) as ex:
        outs = list(ex.map(lambda a: service.generate(*a, timeout=240), reqs))
    for (rid, p, m), (toks, reason) in zip(reqs, outs):
        assert toks == pd_expected(p, m) and reason == "length", rid
    router = service.router()["replicas"][0]["stats"]["router"]
    assert router["inflight"] == 0 and router["arena"]["used_units"] == 0, router


def test_leaders_report_their_inbox(service):
    """Plan 97: every pool leader counts its inbox drains (stats arena_io.inbox; ready pd.inbox names the mode: poll,
    or the reader thread under FLASHNEXT_INBOX_READER=1): every record it drained was parsed and counted by op, none
    is left upstream or in a reader's buffer once the service is idle, and every prefill step-trace row carries the
    drains since the previous row."""
    reqs = [(f"ib{i}", prompt_of(900 + i, 1200), 6) for i in range(8)]  # concurrent: both prefill pools get some
    with ThreadPoolExecutor(len(reqs)) as ex:
        outs = list(ex.map(lambda a: service.generate(*a), reqs))
    assert [o[0] for o in outs] == [pd_expected(p, m) for _, p, m in reqs]
    rep = service.router()["replicas"][0]
    mode = "reader" if service.reader else "poll"
    for name in ("prefill0", "prefill1", "decode"):
        assert rep["ready"]["pools"][name]["pd"]["inbox"] == dict(
            mode=mode, step_bytes=16 << 20 if service.reader else None)
        ib = rep["stats"]["pools"][name]["arena_io"]["inbox"]
        assert ib["mode"] == mode and ib["records"] > 0 and sum(ib["ops"].values()) == ib["records"], (name, ib)
        assert ib["q_now"] == 0 and ib["drains"] >= rep["stats"]["pools"][name]["steps"]["total"], (name, ib)
        assert ib["ops"].get("import" if name == "decode" else "new", 0) > 0, (name, ib)
        if service.reader:
            assert ib["read"] == ib["records"] and ib["buffered"] == 0 and ib["error"] is None, (name, ib)
        else:
            assert "read" not in ib, (name, ib)
        if name == "decode":  # every decode step's row carries the fields too (the import queues as sched_waiting)
            tr = rep["stats"]["pools"][name]["step_trace"]
            assert tr and all("inbox_n" in r and type(r["sched_waiting"]) is int for r in tr), tr[-3:]
            continue
        assert ib["ops"].get("export", 0) > 0, (name, ib)
        tr = rep["stats"]["pools"][name]["step_trace"]
        assert tr and all(r["inbox_drains"] >= 1 and r["inbox_n"] >= 0 and "inbox_q" in r for r in tr), tr[-3:]
        assert sum(r["inbox_n"] for r in tr) <= ib["records"] and any(r["inbox_n"] for r in tr), tr[-3:]
        assert all((r["inbox_buf"] is None) is (not service.reader) for r in tr), tr[-3:]
        assert all(type(r["sched_waiting"]) is int and r["sched_waiting"] >= 0 for r in tr), tr[-3:]
        assert tr[-1]["sched_waiting"] == 0  # idle: nothing left unadmitted


@pytest.mark.parametrize("ring", [False, True])
def test_a_hung_pool_fails_the_whole_service(tmp_path, ring):
    """A decode rank that never returns from its decode step (rank 1; its leader then waits in the step's collective):
    at FLASHNEXT_PD_POOL_STALL_S the router takes a stall dump (the pools' state and the supervisor's rank dump: every
    rank's flight record and faulthandler stack, written under service/stalls/ and service/stacks/) without failing;
    at FLASHNEXT_PD_POOL_KILL_S (default: past the ranks' NRT execution timeout, so that a hung NEFF times out and is
    named first) a second dump, then the service fails. The same with plan 121's ring (the other ranks then wait in
    the ring's futex sleeps, not in Gloo)."""
    svc = Service(tmp_path, options=dict(hang=dict(pool="decode", rank=1, after=3)),
                  env=dict(FLASHNEXT_PD_POOL_STALL_S="4", FLASHNEXT_PD_POOL_KILL_S="10", FLASHNEXT_STALL_PYSPY="0",
                           FLASHNEXT_SHM_RING="exchange,agree,cdll" if ring else "0"))
    try:
        svc.wait_ready()
        dirs = rank_dirs(svc)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(lambda: svc.generate("h", prompt_of(700, 200), 50, timeout=60))
            code = svc.proc.wait(60)
            with pytest.raises(Exception):
                fut.result()
        out = svc.output()
        assert code == lifecycle.EXIT_INTERNAL, (code, out[-3000:])
        assert not [d for d in dirs if os.path.exists(d)]  # a failed service removes its ranks' folders too
        assert "pool decode (decode) leader silent" in out, out[-3000:]
        assert "watchdog: silent pool dump at 4s, fail at 10s" in out, out[-3000:]
        i1, i2 = out.index("router: stall dump 1 ("), out.index("router: stall dump 2 (")
        assert "fail at 10s" in out[i1:i2] and "failing (limit 10s)" in out[i2:], out[i1:i1 + 600]
        assert out.index("FATAL") > i2  # both dumps before the service fails
        sdir = svc.log_dir / "service"
        dumps = [json.loads((sdir / "stalls" / f"stall_{n}.json").read_text()) for n in (1, 2)]
        for d in dumps:
            fl = {(r["pool"], r["rank"]): r for r in d["flight"]}
            assert len(fl) == 12 and all(r["pid"] > 0 for r in fl.values())  # 3 pools x 4 ranks
            hung = fl[("decode", 1)]
            assert hung["stage"] == "decode" and hung["note"].startswith("reqs ") and hung["stage_age_s"] >= 3.0, hung
            # the first dump comes at the first watchdog tick past the 4 s stall limit, but the router records the
            # heartbeat age rounded to 0.1 s: an age in (4.0, 4.05) reads 4.0
            assert d["router"]["pools"]["decode"]["heartbeat_age_s"] >= 4.0 and d["router"]["reason"].startswith(
                "pool decode (decode) leader silent")
            assert d["stacks"]["pyspy"] in ("off", "not on PATH")
            assert sum(1 for r in d["stacks"]["ranks"] if r.get("stack_bytes")) == 12, d["stacks"]
        stacks = (sdir / "stacks" / "decode_r1.txt").read_text()
        assert stacks.count("=== stack dump: stall dump") == 2 and " in wrapped" in stacks, stacks[-2000:]
        assert "stacks 12/12 live ranks" in out, out[-3000:]
        fail = json.loads((sdir / "failure.json").read_text())
        assert fail["ranks"]["file"].endswith("stall_2.json") and fail["ranks"]["stacks_dumped"] == 12
    finally:
        svc.stop()


def test_outbox_reader_logs_every_exception():
    """supervisor._read_outbox (job 314: a reader thread that died silently would look like a silent leader): a message
    that fails to unpickle is logged with its traceback and skipped, the reader goes on; a torn-down queue ends it,
    logged unless the service is stopping; a leader message whose handling raises is logged with its traceback."""
    from types import SimpleNamespace

    from merlin.serving.qwen3_8_flash_next.service.supervisor import Supervisor

    class Q:
        def __init__(self, items):
            self.items = list(items)

        def get(self):
            it = self.items.pop(0)
            if isinstance(it, BaseException):
                raise it
            return it

    def make(items, stopping=False):
        sup = Supervisor.__new__(Supervisor)
        sup.outboxes, sup.groups = [Q(items)], [SimpleNamespace(name="decode")]
        sup.exit_code = 0 if stopping else None
        sup.stop_signal = sup.stop_event = None
        logs, calls = [], []
        sup.log = logs.append
        sup.loop = SimpleNamespace(call_soon_threadsafe=lambda fn, *a: calls.append(a))
        return sup, logs, calls

    sup, logs, calls = make([AttributeError("Can't get attribute 'X'"), ("stats", {}, 1.0), EOFError("closed")])
    sup._read_outbox(0)
    assert calls == [(0, ("stats", {}, 1.0))] and len(logs) == 2, logs
    assert logs[0].startswith("outbox reader of decode: message 1 dropped: AttributeError") and "Traceback" in logs[0]
    assert logs[1].startswith("outbox reader of decode ended: EOFError: closed")
    sup, logs, calls = make([ValueError("Queue <q> is closed")])
    sup._read_outbox(0)
    assert logs == ["outbox reader of decode ended: ValueError: Queue <q> is closed"]
    sup, logs, calls = make([EOFError()], stopping=True)
    sup._read_outbox(0)
    assert logs == []  # torn down by the shutdown: not an error

    def boom(k, msg):
        raise KeyError("rid 5")

    sup._dispatch_leader_message = boom
    sup._on_leader_message(0, ("tokens", [], 0.0))
    assert logs[0].startswith("leader message of group 0 failed: KeyError: 'rid 5'") and "Traceback" in logs[0]


def test_a_failed_decode_pool_check_refuses_to_serve(tmp_path):
    """Plan 56's whole-pool check at ready (Engine.decode_pool_check) failing on one decode rank: start-up fails in
    warm-up with the bad layer and blocks in the log (the service never serves wrong keys). The check is opt-in
    (EngineConfig.decode_pool_check, off in the served profiles: test_a_failed_mtp_self_test_gates_or_reports)."""
    svc = Service(tmp_path, options=dict(pool_check_fail=True))
    try:
        code = svc.proc.wait(180)
        out = svc.output()
        assert code == lifecycle.EXIT_WARMUP, (code, out[-3000:])
        assert "qsa decode pool check failed" in out and "qsa_cache.L7" in out and "24001" in out, out[-3000:]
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
        assert svc.get("/state")[1]["replicas"][0]["ready"]["pools"]["decode"]["pool_check"] is None  # opt-in: off
        toks, _ = svc.generate("m", prompt_of(710, 120), 16)
        assert toks == pd_expected(prompt_of(710, 120), 16)
    finally:
        svc.stop()


def test_numa_placement_end_to_end(tmp_path):
    """Plan 57 Job E: with the profile's numa_place on (the fake's option) and a core table (a fake neuron-ls: the
    first prefill chip on the node whose CPUs this test may use, the second prefill chip on another node when the
    host has one, the decode chip with the first), the real supervisor places every rank at spawn: the ready info
    reports each pool's ranks' nodes, CPUs and MPOL_PREFERRED policies (a rank whose node's CPUs are not allowed is
    reported, not moved: node None, what it got); the arenas' halves are bound to the two prefill pools' nodes and prefaulted before serving,
    the second pool allocating from the top. Outputs exact."""
    from merlin.serving.qwen3_8_flash_next.service import numa_place as NP

    from .test_numa_place import fake_neuron_ls, online_nodes

    allowed = os.sched_getaffinity(0)
    nodes = online_nodes()
    a = next(n for n in nodes if set(NP.node_cpus(n)) & allowed)
    b = next((n for n in nodes if n != a), a)
    exe = fake_neuron_ls(tmp_path, [(range(0, 4), a), (range(4, 8), b), (range(8, 12), a)])
    svc = Service(tmp_path, options=dict(arena_units=48, numa_place=True), env=dict(FLASHNEXT_NEURON_LS=exe))
    try:
        svc.wait_ready()
        rng = random.Random(3)
        reqs = {f"n{i}": (prompt_of(4000 + i, rng.choice([300, 900, 1500])), 5) for i in range(10)}
        with ThreadPoolExecutor(5) as ex:
            got = dict(zip(reqs, ex.map(lambda kv: svc.generate(kv[0], *kv[1]), reqs.items())))
        for rid, (p, m) in reqs.items():
            assert got[rid] == (pd_expected(p, m), "length"), rid
        st = svc.router()
        rep = st["replicas"][0]
        pools = rep["ready"]["pools"]
        assert pools["prefill0"]["numa"]["node"] == [a] * 4 and pools["prefill0"]["numa"]["policy"] == [f"preferred:{a}"]
        assert pools["decode"]["numa"]["policy"] == [f"preferred:{a}"] and not pools["decode"]["numa"]["errors"]
        p1 = pools["prefill1"]["numa"]
        if b != a:  # prefill1's node: its CPUs are not this test's to use, reported and left alone (on no node)
            assert p1["node"] == [None] * 4 and len(p1["errors"]) == 4 and p1["policy"] == ["default"], p1
        else:
            assert p1["node"] == [b] * 4, p1
        r = rep["stats"]["router"]
        plan = r["numa"]
        assert plan["on"] and plan["pools"] == dict(prefill0=[a], prefill1=[b], decode=[a]), plan
        if b != a:
            ar = plan["arenas"]
            assert plan["arena_top"] == dict(prefill0=False, prefill1=True) and ar["bound"] and not ar["errors"], ar
            assert ar["populated"] == ar["bytes"] > 0 and ar["s"] is not None, ar
            assert r["arena_touched_bytes"] == [48 * pd_arena_unit()] * len(r["arena_touched_bytes"])
            assert r["arena"]["top_water_units"] > 0 and r["arena"]["high_water_units"] > 0, r["arena"]
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])


def pd_arena_unit() -> int:
    from merlin.serving.qwen3_8_flash_next.service.pd_arena import UNIT

    return UNIT


def _served_pools(svc, tag: str, n: int = 6, base: int = 800) -> dict:
    """n concurrent requests (spread over both prefill pools by the router's least-queued rule), outputs exact; then
    the pools' statistics from /state."""
    reqs = {f"{tag}{i}": prompt_of(base + i, 600 + 150 * i) for i in range(n)}
    with ThreadPoolExecutor(n) as ex:
        got = dict(zip(reqs, ex.map(lambda kv: svc.generate(kv[0], kv[1], 8), reqs.items())))
    for rid, p in reqs.items():
        assert got[rid] == (pd_expected(p, 8), "length"), rid
    return svc.router()["replicas"][0]["stats"]["pools"]


def test_the_deployments_rank_switches_reach_the_ranks(tmp_path):
    """The served pattern (profiles.RANK_ENV, supervisor.rank_env): a deployment that sets its rank switches as fields,
    with none of their variables in the service's environment, serves as those variables would. The router announces
    softly (its own field), the decode pool runs the async hand-off's lookahead loop, the pools' leaders emit their
    statistics at the deployment's periods, and the service's own FLASHNEXT_PD_GC_SYNC overrides the deployment's
    gc_sync. Provenance records what the ranks got. Outputs exact."""
    from merlin.serving.qwen3_8_flash_next.service.profiles import RANK_ENV

    assert not any(os.environ.get(k) for _, k in RANK_ENV), "the test's environment sets a rank switch"
    dep = dict(announce="soft", async_handoff=True, gc_sync=[2, 3], stats_period_s=[1.0, 2.0])
    svc = Service(tmp_path, options=dict(arena_units=48, lookahead=True, deployment=dep),
                  env=dict(FLASHNEXT_PD_GC_SYNC="4,5"))
    try:
        svc.wait_ready()
        rep = svc.get("/state")[1]["replicas"][0]
        assert rep["ready"]["announce"] == "soft", rep["ready"].keys()
        assert {n: p["pd"]["stats_period_s"] for n, p in rep["ready"]["pools"].items()} == dict(
            prefill0=1.0, prefill1=1.0, decode=2.0)
        pools = _served_pools(svc, "rk", base=950)
        assert pools["decode"]["lookahead"]["on"] is True, pools["decode"].keys()
        assert {n: pools[n]["gc"]["sync_every"] for n in ("prefill0", "prefill1", "decode")} == dict(
            prefill0=4, prefill1=4, decode=5)
        prov = json.loads((svc.log_dir / "service" / "provenance.json").read_text())
        assert prov["rank_env"] == dict(FLASHNEXT_PD_ANNOUNCE="soft", FLASHNEXT_PD_ASYNC_HANDOFF="1",
                                        FLASHNEXT_PD_GC_SYNC="4,5", FLASHNEXT_PD_STATS_PERIOD_S="1,2"), prov["rank_env"]
        assert not any(k in prov["env"] for k in ("FLASHNEXT_PD_ANNOUNCE", "FLASHNEXT_PD_ASYNC_HANDOFF"))
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])


@pytest.mark.parametrize("loop", ["plain", "diag", "lookahead"])
def test_stats_period_is_per_pool(tmp_path, loop):
    """Plan 116 (item 4): FLASHNEXT_PD_STATS_PERIOD_S=1,2: the prefill pools' leaders emit their statistics every 1 s
    and the decode pool's every 2 s instead of every 0.5 s, from the plain serve loops, the FLASHNEXT_CPU_DIAG loops
    or (decode) the lookahead's background(); each pool's ready info states its period. Seen at /state while idle: every emit carries a new GC count
    (FLASHNEXT_PD_GC_SYNC: a young collection every iteration). Requests are served
    exactly, and the harness's wait (pd16_job.state_fresh_s: 3 s) reads the decode pool's final counters."""
    la = loop == "lookahead"
    env = dict(FLASHNEXT_PD_ASYNC_HANDOFF="1" if la else "0", FLASHNEXT_PD_ANNOUNCE="prefilled",
               FLASHNEXT_PD_GC_SYNC="2,3", FLASHNEXT_PD_STATS_PERIOD_S="1,2")
    if loop.endswith("diag"):
        env.update(FLASHNEXT_CPU_DIAG="1")
    svc = Service(tmp_path, options=dict(arena_units=48, lookahead=la), env=env)
    try:
        svc.wait_ready()
        rep = svc.get("/state")[1]["replicas"][0]
        assert {n: p["pd"]["stats_period_s"] for n, p in rep["ready"]["pools"].items()} == dict(
            prefill0=1.0, prefill1=1.0, decode=2.0), rep["ready"]["pools"].keys()

        def pools_now():  # each pool's latest statistics at /state (None until its leader's first emit is pushed)
            return ((svc.get("/state")[1]["replicas"][0].get("stats") or {}).get("pools") or {})

        t0 = time.monotonic()
        while not all(pools_now().get(n) for n in ("prefill0", "prefill1", "decode")):
            assert time.monotonic() - t0 < 30, pools_now()
            time.sleep(0.1)
        seen, t0 = dict(prefill0=set(), prefill1=set(), decode=set()), time.monotonic()
        while time.monotonic() - t0 < 6.0:
            pools = pools_now()
            for n, v in seen.items():
                v.add(pools[n]["gc"]["n"])
            time.sleep(0.05)
        n_seen = {n: len(v) for n, v in seen.items()}
        # at most one value per emit (the router pushes the latest): in 6 s <= 4 decode and <= 7 prefill values (every
        # 0.5 s: ~12 each on a quiet host); at least one new one (a loaded host stretches the leaders' iterations)
        assert 2 <= n_seen["decode"] <= 5 and all(2 <= n_seen[n] <= 9 for n in ("prefill0", "prefill1")), n_seen
        before = svc.router()["replicas"][0]["stats"]["pools"]["decode"]["requests"]["finished"]
        pools = _served_pools(svc, "sp", base=1000)
        assert pools["decode"]["requests"]["finished"] == before + 6, pools["decode"]["requests"]
        assert pools["decode"]["lookahead"]["on"] is True if la else "lookahead" not in pools["decode"]
        assert svc.env["FLASHNEXT_PD_STATS_PERIOD_S"] == "1,2"
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, svc.output()[-3000:])
    logs = [(tmp_path / "service.out").read_text()] + [f.read_text() for f in (tmp_path / "logs").rglob("*.log")]
    for period, leaders in (("1", 2), ("2", 1)):  # the prefill pools' leaders, the decode pool's
        assert sum(t.count(f"stats: emitted every {period} s (FLASHNEXT_PD_STATS_PERIOD_S)") for t in logs) == leaders
    assert loop.endswith("diag") == (tmp_path / "logs" / "service" / "cpu_diag" / "decode_r0.jsonl").exists()


def test_supervisor_gc_freeze_runs_before_serving(tmp_path):
    """Plan 116 (item 6): FLASHNEXT_SUPERVISOR_GC=freeze: at ready, before the frontend answers its first request
    (503 until then: no stream and no router request exists at the freeze), the supervisor collects and freezes its
    start-up heap once and sets the generation-2 threshold to 100; the log has the freeze before "service ready";
    provenance.json records it; requests are served exactly."""
    svc = Service(tmp_path, options=dict(arena_units=48), env=dict(FLASHNEXT_SUPERVISOR_GC="freeze"))
    try:
        svc.wait_ready()
        prov = json.loads((tmp_path / "logs" / "service" / "provenance.json").read_text())
        g = prov["supervisor_gc"]
        assert g["mode"] == "freeze" and "skipped" not in g and g["frozen"] > 0 and g["streams"] == g["requests"] == 0
        assert g["threshold"][2] == 100 and g["threshold"][:2] == g["threshold_was"][:2], g
        _served_pools(svc, "sg", base=1100)
        out = svc.output()
        assert out.count("supervisor gc: ") == 1 and out.index("supervisor gc: ") < out.index("service ready after")
    finally:
        code = svc.stop()
        assert code == lifecycle.EXIT_OK, (code, (tmp_path / "service.out").read_text()[-3000:])
