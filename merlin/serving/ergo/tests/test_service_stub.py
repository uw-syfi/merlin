"""The real service (frontend + worker + scheduler) on the CPU stub runner, in the AgentX request shape:
streaming chat without a temperature, ignore_eos, max_completion_tokens, include_usage with cached_tokens, multi-turn
sessions with prefix reuse, cache_salt isolation, concurrent staggered arrivals, errors, clean SIGTERM.

The stub's outputs are a deterministic function of the KV it reads (`ergo.service.stub.expected`), so every output is
checked token-exactly through /v1/completions with token-id prompts and through chat text decoding."""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from merlin.serving.ergo.config import meta_dir

ROOT = Path(__file__).resolve().parents[4]
try:
    META = meta_dir()
except FileNotFoundError:
    META = None
pytestmark = pytest.mark.skipif(META is None or not (META / "tokenizer.json").is_file(), reason="no Ergo tokenizer")
MODEL = "Amazon-FMR/Ergo"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Service:
    def __init__(self, tmp: Path, profile="STUB", **env):
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        e = dict(os.environ, PYTHONPATH=str(ROOT), ERGO_STUB_PREFILL_MS="2", ERGO_STUB_DECODE_MS="1", **env)
        self.log = open(tmp / "service.log", "wb")
        self.p = subprocess.Popen([sys.executable, "-m", "merlin.serving.ergo.service", "--profile", profile, "--port", str(self.port),
                                   "--log-dir", str(tmp / "logs")], env=e, cwd=str(ROOT), stdout=self.log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        self.tmp = tmp

    def wait_ready(self, timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            assert self.p.poll() is None, (self.tmp / "service.log").read_text()[-3000:]
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(0.2)
        raise TimeoutError((self.tmp / "service.log").read_text()[-3000:])

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
        try:
            return self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(self.p.pid, signal.SIGKILL)
            return None


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read())


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def stream(base, path, body):
    """POST with stream=True; -> dict(text, reasoning, content, chunks, usage, finish_reason)."""
    body = dict(body, stream=True)
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    out = dict(text="", reasoning="", content="", chunks=0, usage=None, finish_reason=None, roles=[])
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                out["usage"] = obj["usage"]
            for c in obj.get("choices", []):
                out["chunks"] += 1
                if "text" in c:
                    out["text"] += c["text"] or ""
                d = c.get("delta") or {}
                if "role" in d:
                    out["roles"].append(d["role"])
                out["reasoning"] += d.get("reasoning_content") or ""
                out["content"] += d.get("content") or ""
                if c.get("finish_reason"):
                    out["finish_reason"] = c["finish_reason"]
    return out


@pytest.fixture(scope="module")
def tok():
    from merlin.serving.ergo.service.tokenizer import ErgoTokenizer
    return ErgoTokenizer(META)


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    s = Service(tmp_path_factory.mktemp("svc"))
    s.wait_ready()
    yield s
    rc = s.stop()
    assert rc == 0, (s.tmp / "service.log").read_text()[-3000:]


def test_protocol(svc, tok):
    from merlin.serving.ergo.service.stub import expected
    cfg = get(svc.base, "/config")
    assert cfg["max_context"] == 1048576 and cfg["prefix_cache"]
    assert get(svc.base, "/v1/models")["data"][0]["max_model_len"] == 1048576
    msgs = [{"role": "user", "content": "def g(x):\n    return x + 1\n"}]
    r = stream(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=19,
                                                      ignore_eos=True, stream_options={"include_usage": True}))
    ids = tok.apply_chat_template(msgs)
    assert r["usage"]["completion_tokens"] == 19 and r["usage"]["prompt_tokens"] == len(ids), r
    assert r["finish_reason"] == "length" and r["roles"] == ["assistant"]
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert r["reasoning"] == tok.decode(expected(ids, 19)) and r["content"] == ""  # stub never closes <ctrl1>
    code, body = post(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, temperature=0.7))
    assert code == 400 and "greedy" in body
    code, body = post(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=1048576))
    assert code == 400 and "maximum context" in body.lower()
    code, body = post(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=5,
                                                             ignore_eos=True))
    assert code == 200, body
    obj = json.loads(body)
    assert obj["usage"]["completion_tokens"] == 5 and obj["choices"][0]["message"]["reasoning_content"]


def test_completions_exact_and_concurrent(svc, tok):
    from merlin.serving.ergo.service.stub import expected
    rng = random.Random(3)
    prompts = [[rng.randrange(1000, 30000) for _ in range(rng.randrange(1, 2500))] for _ in range(20)]
    out = [None] * len(prompts)

    def one(i):
        time.sleep(0.05 * i)
        out[i] = stream(svc.base, "/v1/completions", dict(model=MODEL, prompt=prompts[i], max_tokens=10 + i,
                                                          ignore_eos=True, stream_options={"include_usage": True}))

    th = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=300)
    for i, r in enumerate(out):
        assert r is not None and r["usage"]["completion_tokens"] == 10 + i and r["finish_reason"] == "length", (i, r)
        assert r["text"] == tok.decode(expected(prompts[i], 10 + i)), i


def test_multi_turn_prefix_reuse(svc, tok):
    from merlin.serving.ergo.service.stub import expected
    body = "".join(f"def f{i}(x):\n    return x * {i} + {i * i}\n" for i in range(300))
    sessions = {}
    for tag in ("aaaaaaaaaaaa", "bbbbbbbbbbbb"):  # AgentX-style cache-bust markers: sessions differ in a marker only
        msgs = [{"role": "user", "content": f"[rid:{tag}]\n\n" + body + "\nWhat does f7 return?"}]
        r = stream(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=12,
                                                          ignore_eos=True, stream_options={"include_usage": True}))
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r["usage"]
        sessions[tag] = (msgs, r)
    for turn in range(3):
        for tag, (msgs, r) in list(sessions.items()):
            prev = r["usage"]["prompt_tokens"]
            msgs = msgs + [{"role": "assistant", "content": "It returns x * 7 + 49." * (turn + 1),
                            "reasoning_content": "f7 is defined above."},
                           {"role": "user", "content": "".join(f"g{turn}_{i} = {i}\n" for i in range(40 + 30 * turn))}]
            r = stream(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=12,
                                                              ignore_eos=True, stream_options={"include_usage": True}))
            c = r["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert 0 < c <= prev and prev - c < 128 + 64 and c % 128 == 0, (tag, turn, c, prev)
            ids = tok.apply_chat_template(msgs)
            assert r["reasoning"] == tok.decode(expected(ids, 12)), (tag, turn)
            sessions[tag] = (msgs, r)
    msgs, r = sessions["aaaaaaaaaaaa"]
    r2 = stream(svc.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=12,
                                                       ignore_eos=True, cache_salt="other-tenant",
                                                       stream_options={"include_usage": True}))
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == 0 and r2["reasoning"] == r["reasoning"]
    for _ in range(30):  # the worker reports its stats once a second
        st = get(svc.base, "/state")
        if sum(k["hits"] for rep in st["replicas"] for k in rep["kv"]) >= 6:
            break
        time.sleep(0.2)
    assert sum(k["hits"] for rep in st["replicas"] for k in rep["kv"]) >= 6, st


def test_admin_set_runtime_knobs(svc):
    code, body = post(svc.base, "/admin/set", {"key": "max_decode_rows", "value": 4})
    assert code == 200 and json.loads(body)["replicas"][0]["scheduler"]["max_decode_rows"] == 4, body
    code, body = post(svc.base, "/admin/set", {"key": "mixed", "value": True})
    assert code == 200 and json.loads(body)["replicas"][0]["scheduler"]["mixed"] is True
    code, body = post(svc.base, "/admin/set", {"key": "profile", "value": True})  # an engine option (stub accepts)
    assert code == 200, body
    r = stream(svc.base, "/v1/completions", dict(model=MODEL, prompt=[1000 + i for i in range(300)], max_tokens=5,
                                                 ignore_eos=True))
    assert r["finish_reason"] == "length"
    post(svc.base, "/admin/set", {"key": "mixed", "value": False})
    post(svc.base, "/admin/set", {"key": "max_decode_rows", "value": 8})


def test_admin_reset_fresh(svc):
    """POST /admin/reset: a cached prefix reports cached_tokens > 0 before and == 0 after; counters back to launch."""
    msgs = [{"role": "user", "content": "".join(f"line {i}\n" for i in range(400))}]
    body = dict(model=MODEL, messages=msgs, max_completion_tokens=3, ignore_eos=True,
                stream_options={"include_usage": True})
    stream(svc.base, "/v1/chat/completions", body)
    r = stream(svc.base, "/v1/chat/completions", body)
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    code, out = post(svc.base, "/admin/reset", {})
    assert code == 200 and json.loads(out) == {"reset": True}, out
    st = get(svc.base, "/state")
    assert st["active_requests"] == 0
    r = stream(svc.base, "/v1/chat/completions", body)
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r["usage"]
    cfg = get(svc.base, "/config")
    assert cfg["kv_dtype"] == "bfloat16" and cfg["cores"] == 4 and "bench_concurrency" in cfg
    post(svc.base, "/admin/reset", {})


def test_return_token_ids(svc, tok):
    """`return_token_ids` (vLLM's field) on completions: every chunk carries the ids it covers; in order they are the
    generated tokens; their decode equals the streamed text."""
    from merlin.serving.ergo.service.stub import expected
    prompt = [1000 + 3 * i for i in range(200)]
    body = dict(model=MODEL, prompt=prompt, max_tokens=17, ignore_eos=True, stream=True, return_token_ids=True)
    req = urllib.request.Request(svc.base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    ids, text = [], ""
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                for c in json.loads(line[6:]).get("choices", []):
                    ids += c.get("token_ids", [])
                    text += c.get("text") or ""
    assert ids == expected(prompt, 17) and tok.decode(ids) == text
    code, out = post(svc.base, "/v1/completions", dict(body, stream=False))
    assert code == 200 and json.loads(out)["choices"][0]["token_ids"] == ids


def test_pipelined_service_exact(tmp_path, tok):
    """The worker with ERGO_PIPELINE=1 (StepLoop: step N + 1 launched before N's tokens are read) streams the same
    tokens as the stub model's reference, lone and concurrent."""
    from merlin.serving.ergo.service.stub import expected
    s = Service(tmp_path, ERGO_PIPELINE="1")
    s.wait_ready()
    try:
        rng = random.Random(7)
        prompts = [[rng.randrange(1000, 30000) for _ in range(rng.randrange(1, 1500))] for _ in range(6)]
        r0 = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=prompts[0], max_tokens=40, ignore_eos=True))
        assert r0["text"] == tok.decode(expected(prompts[0], 40)) and r0["finish_reason"] == "length"
        out = [None] * len(prompts)

        def one(i):
            time.sleep(0.03 * i)
            out[i] = stream(s.base, "/v1/completions", dict(model=MODEL, prompt=prompts[i], max_tokens=12 + 3 * i,
                                                            ignore_eos=True))

        th = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for t in th:
            t.start()
        for t in th:
            t.join(timeout=300)
        for i, r in enumerate(out):
            assert r is not None and r["text"] == tok.decode(expected(prompts[i], 12 + 3 * i)), i
    finally:
        assert s.stop() == 0, (tmp_path / "service.log").read_text()[-3000:]


def test_kv_span_below_max_context(tmp_path, tok):
    """When one group's KV span is below the profile's max_context (1,048,576): a request without max_tokens defaults
    to what the KV can hold and runs; one whose prompt + max_tokens fits max_context but not the KV span is refused at
    once (400), never left waiting."""
    s = Service(tmp_path, ERGO_PROFILE_OVERRIDES="global_pages=4")
    try:
        s.wait_ready()
        msgs = [{"role": "user", "content": "def g(x):\n    return x + 1\n"}]
        code, body = post(s.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=700000))
        assert code == 400 and "kv capacity" in body.lower(), body
        code, body = post(s.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs))  # no max_tokens: runs
        assert code == 200, body
        long_msgs = [{"role": "user", "content": "def g(x):\n    return x + 1\n" * 120}]
        code, body = post(s.base, "/v1/chat/completions", dict(model=MODEL, messages=long_msgs))
        assert code == 400 and "kv capacity" in body.lower() and "max_tokens" not in body, body
        code, body = post(s.base, "/v1/chat/completions", dict(model=MODEL, messages=msgs, max_completion_tokens=7,
                                                               ignore_eos=True))
        assert code == 200 and json.loads(body)["usage"]["completion_tokens"] == 7, body
    finally:
        s.stop()


def test_min_kv_context_refuses_start(tmp_path):
    """A profile whose per-group KV capacity is below min_kv_context does not start (exit 6, reason logged)."""
    s = Service(tmp_path, ERGO_PROFILE_OVERRIDES="min_kv_context=1000000000")
    try:
        rc = s.p.wait(timeout=60)
    finally:
        s.stop()
    assert rc == 6, (tmp_path / "service.log").read_text()[-2000:]
    assert "below the profile's min_kv_context" in (tmp_path / "service.log").read_text()
