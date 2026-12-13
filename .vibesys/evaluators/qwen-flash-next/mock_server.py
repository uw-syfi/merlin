"""CPU mock of the Qwen3.8-Flash-Next AgentX service contract, for the evaluator's static self-tests only (never a
measurement, never a reference). It needs `transformers` and the model's tokenizer files, nothing else.

It speaks the whole HTTP surface of CONTRACT-agentx.md (/health, /config, /state, /v1/models, /generate, streaming
/v1/chat/completions with usage and cached_tokens), writes the constructor-audit rows of a 2 x 32-rank layout to
QWEN_CONSTRUCTOR_AUDIT (or of one replica on NEURON_RT_VISIBLE_CORES), and "generates" with a stand-in model: the CPU oracle's tokens on an oracle prompt (teacher
forcing included), the last pass key in the prompt on any other prompt, filler after that; requests without
temperature are sampled (the oracle's second choice first). A prefix cache over every prompt it has seen reports
cached_tokens in 64-token blocks.

--bug NAME makes it misbehave in one way, so the self-test can show that the probe meant to catch it fails:
  greedy-default   serves requests without temperature greedily
  oracle-drift     answers the oracle's second choice at every 8th high-margin position
  stale-prefix     answers the pass key of the cached prompt it shares >= 50% of its tokens with
  cross-talk       answers the pass key of the previous request that had one (state of another session)
  cached-overreport  reports every prompt token after the first request as cached
  overflow-500     answers a context overflow with HTTP 500
  window           sees only the last 4,096 prompt tokens
  wrong-cores      constructs one engine rank on a core outside its NEURON_RT_VISIBLE_CORES range

With NEURON_RT_VISIBLE_CORES=a-b (a deployment replica) it audits one replica of b - a + 1 ranks on exactly those cores
and declares their chips in /config.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "Qwen/Qwen3.8-Flash-Next-FP8"
EOS = (248046, 248044)
VOCAB = 248320
MAX_CONTEXT = 262144
BLOCK = 64
KEY = re.compile(r"pass key is (\d+)")


def common_prefix(a, b):
    """Longest common prefix of two arrays: gallop to the first mismatching power of two, then bisect."""
    n = min(len(a), len(b))
    lo, step = 0, 64
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, step * 2
    else:
        return n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo + (a[lo] == b[lo])


class Mock:
    def __init__(self, args):
        from transformers import AutoTokenizer
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.tokenizer)
        self.refs = {}
        for p in sorted(Path(args.oracle).glob("*.json")):
            r = json.loads(p.read_text())
            self.refs[p.stem] = r
        self.filler = self.tok(" ok", add_special_tokens=False).input_ids
        self.lock = threading.Lock()
        self.prompts = []           # (array of ids, answer key or None)
        self.active_streams = set()
        self.served = 0

    # ------------------------------------------------------------------ the stand-in model
    def oracle_match(self, ids):
        for r in self.refs.values():
            p, o = r["prompt_ids"], r["output_ids"]
            k = len(ids) - len(p)
            if 0 <= k <= len(o) and ids[:len(p)] == p and ids[len(p):] == o[:k]:
                return r, k
        return None, 0

    def cached(self, a):
        best, key = 0, None
        for q, qk in self.prompts:
            n = common_prefix(a, q)
            if n > best:
                best, key = n, qk
        return best, key

    def answer_key(self, ids):
        seen = ids[-4096:] if self.args.bug == "window" else ids
        keys = KEY.findall(self.tok.decode(seen))
        return keys[-1] if keys else None

    def generate(self, ids, n, ignore_eos, eos, sampled, rid):
        """Returns (tokens, finish_reason, prompt_tokens, cached_tokens)."""
        a = array("l", ids)
        with self.lock:
            hit, prior_key = self.cached(a)
            first = self.served == 0
            self.served += 1
        cached = (hit // BLOCK) * BLOCK
        if self.args.bug == "cached-overreport" and not first:
            cached = len(ids)
        ref, k = self.oracle_match(ids)
        out = []
        key = None
        if ref is not None:
            for i in range(k, len(ref["output_ids"])):
                t = ref["output_ids"][i]
                if sampled and i == k:
                    t = ref["top2_ids"][i]          # the oracle's second choice at each position
                elif self.args.bug == "oracle-drift" and ref["margins"][i] >= 4 and i % 8 == 0:
                    t = ref["top2_ids"][i]
                out.append(t)
                if sampled and i == k:
                    break           # a sampled path leaves the oracle: filler from here
        else:
            key = self.answer_key(ids)
            if self.args.bug == "stale-prefix" and prior_key and hit >= 0.5 * len(ids):
                key = prior_key
            if self.args.bug == "cross-talk":
                with self.lock:
                    others = [qk for _, qk in reversed(self.prompts) if qk and qk != key]
                if others:
                    key = others[0]
            if key:
                out = self.tok(" " + key, add_special_tokens=False).input_ids + [EOS[0]]
            if sampled:
                out = self.filler * 2 + out
        while len(out) < n:
            out += self.filler
        tokens, reason = [], "length"
        for t in out[:n]:
            if not ignore_eos and t in eos:
                tokens.append(t)
                reason = "eos"
                break
            tokens.append(t)
        with self.lock:
            self.prompts.append((a, key))
        return tokens, reason, len(ids), cached

    def config(self):
        a = self.args
        cores, world = layout()
        replicas = len(cores) // world
        return dict(profile=a.profile, model=MODEL, layers=48, max_context=MAX_CONTEXT, kv_dtype="bf16",
                    prefix_cache=True, bench_concurrency=a.concurrency, weight_dtype="fp8-checkpoint",
                    activation_dtype="bf16", chips=len(cores) // 4, cores=len(cores), replicas=replicas,
                    tp=8, dp=world // 8 if world >= 8 else 1, ep=world,
                    prefill_buckets=[512, 2048], decode_buckets=[1, 2, 4, 8, 16, 32],
                    context_buckets=[8192, 65536, 262144], max_num_seqs=max(a.concurrency, 1), mtp_draft_tokens=0)


def layout():
    """The cores this mock 'runs' on: NEURON_RT_VISIBLE_CORES as a range a-b (a deployment replica: one replica of
    world = its cores, rank r on core a + r), else the whole node as 2 x 32 ranks."""
    v = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    if "-" in v:
        a, b = (int(x) for x in v.split("-"))
        return list(range(a, b + 1)), b - a + 1
    return list(range(64)), 32


def write_audit(path, bug=""):
    if not path:
        return
    cores, world = layout()
    if bug == "wrong-cores":            # one rank lands outside the replica's own chips
        cores = cores[:-1] + [(cores[-1] + 4) % 64]
    with open(path, "a") as f:
        for i, core in enumerate(cores):
            f.write(json.dumps(dict(type="constructed", rank=i % world, world=world, visible_cores=str(core),
                                    config=dict(layers=list(range(48)), world=world, model_dir="/model"),
                                    weight_bytes=128 * 10**9 // world, pool_bytes=10**10, pid=os.getpid())) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    mock: Mock = None

    def log_message(self, *a):
        pass

    def send_json(self, code, value):
        raw = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        m = self.mock
        if self.path == "/health":
            return self.send_json(200, {"ready": True})
        if self.path == "/config":
            return self.send_json(200, m.config())
        if self.path == "/state":
            with m.lock:
                return self.send_json(200, {"active_requests": len(m.active_streams)})
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model",
                                                                    "max_model_len": MAX_CONTEXT}]})
        self.send_json(404, {"error": "not found"})

    def body(self):
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def chunked(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def stream_open(self, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def do_POST(self):
        m = self.mock
        try:
            body = self.body()
        except (ValueError, TypeError, KeyError):
            return self.send_json(400, {"error": "invalid JSON"})
        if self.path == "/generate":
            return self.generate(body)
        if self.path == "/v1/chat/completions":
            return self.chat(body)
        self.send_json(404, {"error": "not found"})

    def track(self, rid, on):
        with self.mock.lock:
            if on:
                self.mock.active_streams.add(rid)
            else:
                self.mock.active_streams.discard(rid)

    def generate(self, b):
        m = self.mock
        ok_ids = lambda v, empty: (isinstance(v, list) and (empty or v) and
                                   all(type(t) is int and 0 <= t < VOCAB for t in v))
        if (type(b) is not dict or type(b.get("request_id")) is not str or not ok_ids(b.get("token_ids"), False)
                or type(b.get("max_new_tokens")) is not int or b["max_new_tokens"] < 1
                or type(b.get("ignore_eos", False)) is not bool or not ok_ids(b.get("eos_token_ids", list(EOS)), True)):
            return self.send_json(422, {"error": "invalid request"})
        if len(b["token_ids"]) + b["max_new_tokens"] > MAX_CONTEXT:
            return self.send_json(400, {"error": "exceeds the maximum context length"})
        rid = "g-" + b["request_id"] + "-" + str(time.monotonic_ns())
        tokens, reason, _, _ = m.generate(b["token_ids"], b["max_new_tokens"], b.get("ignore_eos", False),
                                          b.get("eos_token_ids", list(EOS)), False, rid)
        self.track(rid, True)
        try:
            self.stream_open("application/x-ndjson")
            for t in tokens:
                self.chunked((json.dumps(dict(request_id=b["request_id"], token_ids=[t], done=False)) + "\n").encode())
                time.sleep(m.args.token_delay)
            self.chunked((json.dumps(dict(request_id=b["request_id"], token_ids=[], done=True,
                                          finish_reason=reason)) + "\n").encode())
            self.chunked(b"")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.track(rid, False)

    def chat(self, b):
        m = self.mock
        msgs, n = b.get("messages"), b.get("max_completion_tokens", b.get("max_tokens"))
        if not isinstance(msgs, list) or not msgs or type(n) is not int or n < 1:
            return self.send_json(400, {"error": {"message": "invalid request", "type": "BadRequestError"}})
        kwargs = b.get("chat_template_kwargs") or {}
        ids = m.tok.apply_chat_template(msgs, tools=b.get("tools"), add_generation_prompt=True, tokenize=True, **kwargs)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = list(ids)
        if len(ids) + n > MAX_CONTEXT:
            code = 500 if m.args.bug == "overflow-500" else 400
            return self.send_json(code, {"error": {"message": f"This model's maximum context length is {MAX_CONTEXT} "
                                                              f"tokens; the request has {len(ids)} + {n}.",
                                                   "type": "BadRequestError"}})
        temperature = b.get("temperature")
        sampled = temperature is None and m.args.bug != "greedy-default" or (temperature not in (None, 0, 0.0))
        rid = "chatcmpl-mock-" + str(time.monotonic_ns())
        tokens, reason, prompt, cached = m.generate(ids, n, bool(b.get("ignore_eos")), EOS, sampled, rid)
        self.track(rid, True)
        try:
            self.stream_open("text/event-stream")

            def send(obj):
                self.chunked(b"data: " + json.dumps(obj).encode() + b"\n\n")
            emitted, shown = "", []
            for i, t in enumerate(tokens):
                if t in EOS and reason == "eos":
                    break
                shown.append(t)
                full = m.tok.decode(shown)
                if full.endswith("�"):
                    continue
                piece, emitted = full[len(emitted):], full
                if piece:
                    send({"id": rid, "object": "chat.completion.chunk", "model": MODEL,
                          "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
                time.sleep(m.args.token_delay)
            send({"id": rid, "object": "chat.completion.chunk", "model": MODEL,
                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if reason == "eos" else "length"}]})
            if (b.get("stream_options") or {}).get("include_usage"):
                send({"id": rid, "object": "chat.completion.chunk", "model": MODEL, "choices": [],
                      "usage": {"prompt_tokens": prompt, "completion_tokens": len(tokens),
                                "total_tokens": prompt + len(tokens),
                                "prompt_tokens_details": {"cached_tokens": cached}}})
            self.chunked(b"data: [DONE]\n\n")
            self.chunked(b"")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.track(rid, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--oracle", default=str(Path(__file__).resolve().parent / "reference" / "oracle"))
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--bug", default=os.environ.get("QWEN_MOCK_BUG", ""))
    ap.add_argument("--token-delay", type=float, default=0.001)
    args = ap.parse_args()
    random.seed(0)
    mock = Mock(args)
    write_audit(os.environ.get("QWEN_CONSTRUCTOR_AUDIT"), args.bug)
    Handler.mock = mock
    ThreadingHTTPServer.request_queue_size = 256      # listen backlog: C16+ clients connect at once
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    import signal
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=server.shutdown).start())
    server.serve_forever()


if __name__ == "__main__":
    main()
