"""Frontend logic without sockets or a real tokenizer: routes per profile, chat rendering (SSE and JSON), the stop
token, leader events (2-, 3- and 4-tuple admits), chat replica placement, /state and /metrics."""

import asyncio
import json
import random

from merlin.serving.qwen3_8_flash_next.service.frontend import (Detokenizer, Frontend, Stream, block_hashes,
                                                                chat_renderer)
from merlin.serving.qwen3_8_flash_next.service.profiles import NATURAL_EOS, PROFILES
from merlin.serving.qwen3_8_flash_next.service.protocol import validate_chat

CHAT = dict(messages=[{"role": "user", "content": "hi"}], max_completion_tokens=4)


class Tok:
    """Byte-level stand-in: token t < 256 is the byte t; multi-byte UTF-8 characters span several tokens."""

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class Inbox(list):
    put = list.append


def frontend(tmp_path, name="X"):
    return Frontend(PROFILES[name], [Inbox(), Inbox()], tmp_path, log=lambda *a: None)


def stream(fe, kind="chat", replica=0, prompt_len=10):
    st = fe._new_stream(kind, "c1", replica, prompt_len, 8, False, 0.0)
    return st


def test_detokenizer_holds_incomplete_utf8():
    d = Detokenizer(Tok())
    e_acute = list("é".encode())
    assert d.add(ord("a")) == "a" and d.add(e_acute[0]) == "" and d.add(e_acute[1]) == "é" and d.flush() == ""


def test_chat_stream_and_json_rendering(tmp_path):
    async def run():
        fe = frontend(tmp_path)
        st = stream(fe)
        fe.on_leader(0, "admit", [(st.rid, 2, 32)], 1.0)
        fe.on_leader(0, "tokens", [(st.rid, [ord("h"), ord("i")], None), (st.rid, [NATURAL_EOS[0]], "eos")], 2.0)
        assert st.engine_done and st.n_tokens == 2 and st.cached_tokens == 32 and st.group == 2
        events = []
        while not st.queue.empty():
            events.append(st.queue.get_nowait())
        assert events == [("tokens", [ord("h"), ord("i")]), ("done", "eos")]  # the stop token is dropped
        req = validate_chat(dict(CHAT, stream=True, stream_options={"include_usage": True}), PROFILES["X"])
        render = chat_renderer(st, req, Detokenizer(Tok()))
        raw = b"".join(render(k, v) for k, v in events).decode()
        chunks = [json.loads(b[6:]) for b in raw.split("\n\n") if b.startswith("data: {")]
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "hi"
        assert chunks[-1]["usage"]["completion_tokens"] == 2 and raw.endswith("data: [DONE]\n\n")
        assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 32
        req = validate_chat(dict(CHAT), PROFILES["X"])
        render = chat_renderer(st, req, Detokenizer(Tok()))
        assert render("tokens", [ord("o"), ord("k")]) == b""
        head, body = render("done", "length").split(b"\r\n\r\n", 1)
        obj = json.loads(body)
        assert head.startswith(b"HTTP/1.1 200 OK") and obj["choices"][0]["message"]["content"] == "ok"
        assert obj["choices"][0]["finish_reason"] == "length" and obj["usage"]["completion_tokens"] == 2

    asyncio.run(run())


def test_seed_admit_tuples_and_generate_counts(tmp_path):
    async def run():
        fe = frontend(tmp_path, "A")
        st = stream(fe, kind="generate")
        fe.on_leader(0, "admit", [(st.rid, 5)], 1.0)  # the seed scheduler emits (rid, group)
        assert st.group == 5 and st.cached_tokens == 0 and fe.metrics["prefix_queries"] == 10
        fe.on_leader(0, "tokens", [(st.rid, [7, NATURAL_EOS[0]], "eos")], 2.0)
        assert st.n_tokens == 2  # /generate keeps the stop token

    asyncio.run(run())


def test_pd_admit_place_is_logged(tmp_path):
    """P/D: the router's 4-tuple admit carries the placement record; the request's log row keeps it as `place` (rows
    of 2- and 3-tuple admits have no `place` key)."""
    async def run():
        fe = frontend(tmp_path)
        st, plain = stream(fe), stream(fe)
        place = dict(pool="prefill1", chip=5, group=1, route="sticky", why="moved", dev=0, host=4096, restore=4096)
        fe.on_leader(0, "admit", [(st.rid, 5, 4096, place), (plain.rid, 3, 0)], 1.0)
        assert st.place == place and st.cached_tokens == 4096 and plain.place is None
        for s in (st, plain):
            s.closed = True
        fe.on_leader(0, "tokens", [(st.rid, [7], "length"), (plain.rid, [8], "length")], 2.0)
        fe.requests_log.flush()
        rows = [json.loads(x) for x in (tmp_path / "requests.jsonl").read_text().splitlines()]
        assert rows[0]["place"] == place and rows[0]["cached_tokens"] == 4096 and "place" not in rows[1]

    asyncio.run(run())


class Writer:
    def __init__(self):
        self.data = bytearray()

    def write(self, b):
        self.data += b

    async def drain(self):
        pass


def test_agentx_generate_without_replica_is_routed(tmp_path):
    """The AgentX contract's /generate body has no replica (the evaluator's gen_spec): the frontend routes it to the
    least-loaded replica and streams the NDJSON events back."""
    async def run():
        fe = frontend(tmp_path, "AGENTX_2CHIP")
        fe.ready = True
        stream(fe, replica=0)  # replica 0 busy -> the request goes to replica 1
        body = json.dumps(dict(request_id="probe-prefix", token_ids=[1, 2, 3], max_new_tokens=2, ignore_eos=True,
                               eos_token_ids=[248046, 248044])).encode()
        w = Writer()
        task = asyncio.ensure_future(fe._generate(asyncio.StreamReader(), w, body, 0.0))
        while not fe.inboxes[1]:
            await asyncio.sleep(0)
        rec = json.loads(fe.inboxes[1][0])
        assert rec["request_id"] == "probe-prefix" and not fe.inboxes[0] and fe.counts["rejected"] == 0
        fe.on_leader(1, "tokens", [(rec["rid"], [7, 8], "length")], 1.0)
        await task
        lines = [json.loads(x) for x in bytes(w.data).replace(b"\r", b"").split(b"\n") if x.startswith(b"{")]
        assert lines[0] == dict(request_id="probe-prefix", token_ids=[7, 8], done=False)
        assert lines[-1] == dict(request_id="probe-prefix", token_ids=[], done=True, finish_reason="length")

    asyncio.run(run())


def test_chat_placement_sticky_then_prefix_hint_then_least_loaded(tmp_path):
    async def run():
        fe = frontend(tmp_path)
        ids = list(range(1000, 1000 + 32 * 40))
        h = block_hashes(ids)
        assert fe._choose_replica(None, h, len(ids)) == 0 and fe.placement["least_loaded"] == 1
        fe._remember(1, "conv", h, len(ids))
        assert fe._choose_replica("conv", [], 5) == 1 and fe.placement["sticky"] == 1
        longer = ids + list(range(5000, 5100))
        assert fe._choose_replica(None, block_hashes(longer), len(longer)) == 1 and fe.placement["prefix_hint"] == 1
        stream(fe, replica=0)
        assert fe._choose_replica(None, block_hashes([1] * 64), 64) == 1  # least loaded

    asyncio.run(run())


def replica_trace(fe, n: int = 320, seed: int = 7) -> str:
    """A fixed synthetic stream through _choose_replica / _remember (random token ids, no corpus text): sessions that
    open on one of three shared system prompts or on a cold prompt (some under 16 blocks) and grow turn by turn,
    subagent forks that cut a session's prompt at any token, affinity keys on about half of them, and one open stream
    per request that closes at random. Per request: the replica and its route's initial (s sticky, p prefix_hint,
    l least_loaded)."""
    rng = random.Random(seed)

    def toks(m):
        return [rng.randrange(1000, 60000) for _ in range(m)]

    systems = [toks(m) for m in (700, 1500, 2600)]
    sessions, live, out = [], [], []
    for i in range(n):
        r = rng.random()
        if not sessions or r < 0.3:  # a new session
            head = systems[rng.randrange(3)] if rng.random() < 0.5 else toks(rng.randrange(40, 1200))
            s = [head + toks(rng.randrange(40, 400)), f"s{i}" if rng.random() < 0.5 else None]
            sessions.append(s)
        elif r < 0.5:  # a subagent fork of a session's prompt
            parent = sessions[rng.randrange(len(sessions))][0]
            cut = rng.randrange(min(len(parent), 64), len(parent) + 1)
            s = [parent[:cut] + toks(rng.randrange(20, 600)), f"f{i}" if rng.random() < 0.5 else None]
            sessions.append(s)
        else:  # a session's next turn
            s = sessions[rng.randrange(len(sessions))]
            s[0] = s[0] + toks(rng.randrange(30, 900))
        prompt, affinity = s
        before = dict(fe.placement)
        h = block_hashes(prompt)
        k = fe._choose_replica(affinity, h, len(prompt))
        fe._remember(k, affinity, h, len(prompt))
        out.append(f"{k}{next(x for x in ('sticky', 'prefix_hint', 'least_loaded') if fe.placement[x] > before[x])[0]}")
        live.append(stream(fe, replica=k))
        for st in [st for st in live if rng.random() < 0.06]:
            live.remove(st)
            del fe.streams[(st.replica, st.rid)]
    return "".join(out)


# replica_trace's result on AGENTX_PD16_COLOC, recorded with the merlin package of origin/main before this PR stack
# (the stack must not change the frontend's placement)
MAIN_COLOC_TRACE = (
    "0l0p0p0p0p1l2l0p0p1p3l4l1p3p3p1p2s0s5l0p1p0p2l6l3p4p2p7l1p2p1s4p2p5s6s2p3p0l4p2s4p4p1p4p0s4p2p7l1l3s"
    "4p2s0s0p4p5l3p2s6l3s5l3p4p4s4p4s5p3p1l2p2p0p0s1l2p2p3p2p3p4p7l2p1p4s3p2s2p3p2p0s1s5s1p6l4p2p2s2s1s3p"
    "0s0p2p4p4p4p4p2s2s3p4p5l3p6l1s4s0l7l0l2s4p3p2p5l4p4p0p3p2s1p7s6l4p7l4p7p3l2s4s3s0l2p6s5s7p2p4p4p1l3l"
    "3s7s6s4p1l3p1p3p3p5l0l6s2l1s3p4p6s6s0l2p1l1s3p1s3p4p1p4s5l6l0l2p4l0s6l4p4p4s2p0p4p2p2p5s3p4p2p2p7p3l"
    "0l7p1p4p6l2p0l4p5s3p0l5s4l4p7l4p1s0l4p4s2p3l1p4p2s0l1s3p6p4s3p0p0p4p4p1l0s5s3p4p3p3p3p7p3p2p0p1p5l3p"
    "7p2s4s4p0l3p1l2p5p6l6s2p2p4p3p4p3p4p4p2p5s3p1s2p5l4p6p3p0s5l3p2p4p4s2p2p3p3p5p2s0l7l0p2p4p5l0s3p1l6l"
    "0l4s1l2p2p5l6l4s7p3s4p0l4p2p2s2p1p6p4p3p"
)


def test_replica_choice_is_mains_on_a_multi_replica_deployment(tmp_path):
    """main's placement for the non-P/D replicas (AGENTX_PD16_COLOC: 8 x AGENTX_2CHIP): a hint every HINT_EVERY (16)
    blocks and at the snapshot point, the latest replica per hint, and a lookup of those blocks and the request's own
    snapshot point only. The P/D router's cost placement keeps its own stride and full scan (pd_runtime
    ROUTER_HINT_EVERY; test_branch_snapshot)."""
    prof = PROFILES["AGENTX_PD16_COLOC"]

    async def run():
        fe = Frontend(prof, [Inbox() for _ in range(prof.replicas)], tmp_path, log=lambda *a: None)
        return replica_trace(fe)

    trace = asyncio.run(run())
    assert prof.replicas == 8 and len(set(trace[0::2])) == 8 and set(trace[1::2]) == set("spl")  # every route
    assert trace == MAIN_COLOC_TRACE


def test_state_and_metrics_views(tmp_path):
    async def run():
        fe = frontend(tmp_path)
        fe.on_leader(0, "stats", dict(prefix_cache=dict(snapshots=3, bank_used=2, evictions_class4_leaf=1),
                                      placement=dict(prefix=4)), 0.0)
        fe.on_leader(1, "stats", dict(prefix_cache=dict(snapshots=1)), 0.0)
        state = fe.state_json()
        assert state["prefix_cache"]["snapshots"] == 4 and state["placement"] == {"prefix": 4}
        assert state["kv_tokens_per_group"] == 1048576 and state["kv_shards"] == 4
        text = fe.metrics_text()
        assert 'flashnext:prefix_cache_snapshots_total{model_name="Qwen/Qwen3.8-Flash-Next"} 4' in text
        assert 'class="class4_leaf"} 1' in text and "vllm:prefix_cache_hits_total" in text

    asyncio.run(run())


def test_stream_slots_are_complete():
    st = Stream("chat", "x", 0, 0, 1, 1, False, 0.0)
    assert st.cached_tokens is None and st.n_tokens == 0 and not st.closed


def test_pd_place_event_adds_fields_to_the_logged_place(tmp_path):
    """P/D, FLASHNEXT_PD_KV_DIAG: the router's `place` event (rid, fields) adds to the request's placement record (its
    import's c_d / c1 and hand-off times under `kv`); the logged row carries both."""
    async def run():
        fe = frontend(tmp_path)
        st = stream(fe)
        place = dict(pool="prefill0", chip=1, group=1, route="least")
        fe.on_leader(0, "admit", [(st.rid, 1, 0, place)], 1.0)
        kv = dict(c_d=4096, c1=70000, chip_d=9, ready_to_announced_ms=80.0, to_order_ms=2.0,
                  order_to_exported_ms=900.0, exported_to_imported_ms=150.0)
        fe.on_leader(0, "place", [(st.rid, dict(kv=kv)), (10 ** 9, dict(kv=kv))], 1.5)  # an unknown rid: ignored
        assert st.place == dict(place, kv=kv) and place.get("kv") is None
        st.closed = True
        fe.on_leader(0, "tokens", [(st.rid, [7], "length")], 2.0)
        fe.requests_log.flush()
        row = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[0])
        assert row["place"] == dict(place, kv=kv)

    asyncio.run(run())


def test_record_hashes_bytes(tmp_path, monkeypatch):
    """Plan 105 (the deployment's record_hashes): off, a chat record's bytes are a12d1846's; on, the frontend puts
    the same bytes with "ph" (its tokenizer thread's block_hashes = prefix_cache.prefix_hashes of the prompt) as the
    last field, base[:-1] + b',"ph":[...]}', and strip_ph gives back the base bytes."""
    import pytest

    from merlin.serving.qwen3_8_flash_next.service.prefix_cache import prefix_hashes
    from merlin.serving.qwen3_8_flash_next.service.protocol import ChatRequest, append_ph, chat_record, strip_ph

    req = ChatRequest(messages=[{"role": "user", "content": "hi"}], tools=None, chat_template_kwargs={},
                      max_tokens=None, ignore_eos=False, temperature=0.95, top_k=20, top_p=1.0, seed=None,
                      stream=True, include_usage=False)
    prompt = list(range(151000, 151070))
    base = (b'{"op":"new","rid":7,"request_id":"chatcmpl-0123456789abcdef0123456789abcdef","prompt":['
            + b",".join(str(t).encode() for t in prompt)
            + b'],"max_new":9,"ignore_eos":false,"eos":[248046,248044],"temperature":0.95,"top_k":20,"top_p":1.0,'
            b'"seed":null,"affinity":"caf\\u00e9-1"}')  # a12d1846's chat_record of this request
    assert chat_record(7, "chatcmpl-0123456789abcdef0123456789abcdef", prompt, 9, req, "café-1") == base
    h = block_hashes(prompt)
    on = append_ph(base, h)
    assert on == base[:-1] + b',"ph":[' + b",".join(str(x).encode() for x in h) + b"]}" and len(h) == 2
    assert strip_ph(on) == base and json.loads(on)["ph"] == h == prefix_hashes(prompt)
    short = chat_record(8, "c8", [1, 2], 1, req, None)  # no whole block: an empty list
    assert append_ph(short, []) == short[:-1] + b',"ph":[]}' and strip_ph(append_ph(short, [])) == short
    with pytest.raises(ValueError):
        append_ph(on, h)  # already carries ph
    with pytest.raises(ValueError):
        strip_ph(base)
    # the deployment's record_hashes: on for the served deployment only
    names = ("X", "AGENTX_2CHIP", "AGENTX_PD16", "AGENTX_PD16_200M_B24_K3_T4096")
    assert [Frontend(PROFILES[n], [Inbox()], tmp_path, log=lambda *a: None).record_hashes for n in names] == [
        False, False, False, True]

    ids = list(range(2000, 2000 + 32 * 70 + 5))  # 70 whole blocks

    async def put(flag):
        fe = frontend(tmp_path)
        fe.record_hashes = flag == "1"  # the deployment's record_hashes
        fe.ready, fe.detok_tok = True, Tok()
        chat = validate_chat(dict(CHAT), PROFILES["X"])
        monkeypatch.setattr(fe, "_tokenize", lambda body: (chat, list(ids), block_hashes(ids)))
        task = asyncio.ensure_future(fe._chat(asyncio.StreamReader(), Writer(), b"{}", {"x-correlation-id": "c"},
                                              0.0))
        while not (fe.inboxes[0] or fe.inboxes[1]):
            await asyncio.sleep(0)
        k = 0 if fe.inboxes[0] else 1
        raw = fe.inboxes[k][0]
        rec = json.loads(raw)
        fe.on_leader(k, "tokens", [(rec["rid"], [7], "length")], 1.0)
        await task
        want = chat_record(rec["rid"], rec["request_id"], ids, rec["max_new"], chat, "c")
        return raw, want

    raw, want = asyncio.run(put("0"))
    assert raw == want and b'"ph"' not in raw
    raw, want = asyncio.run(put("1"))
    assert raw == append_ph(want, block_hashes(ids)) and strip_ph(raw) == want
    assert json.loads(raw)["ph"] == prefix_hashes(ids) and len(json.loads(raw)["ph"]) == 70


def test_tool_call_string_arguments_render_and_prefix_cache_equivalence(tmp_path):
    """Issue #169: OpenAI wire-format string `tool_calls[].function.arguments` normalizes to dict in the tokenizer
    thread so Qwen's `tool_call.arguments|items` template renders identically to dict arguments with unchanged turn-2
    prefix-cache hit depth."""
    from concurrent.futures import Future

    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    import pytest

    from merlin.serving.qwen3_8_flash_next.service.protocol import InvalidRequest, normalize_tool_call_arguments
    from merlin.serving.qwen3_8_flash_next.service import tokenize_memo as TM

    # Minimal Qwen-style template exercising `tool_call.arguments|items` (raises TypeError on str).
    tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        "{%- for m in messages -%}"
        "<|im_start|>{{ m.role }}\n"
        "{%- if m.content %}{{ m.content }}{% endif -%}"
        "{%- if m.tool_calls -%}"
        "{%- for tc in m.tool_calls -%}"
        "{%- set f = tc.function if tc.function is defined else tc -%}"
        "<tool_call><function={{ f.name }}>"
        "{%- for k, v in f.arguments|items %}<parameter={{ k }}>{{ v }}</parameter>{% endfor -%}"
        "</function></tool_call>"
        "{%- endfor -%}"
        "{%- endif -%}"
        "<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif -%}"
    )

    class _JinjaTok:
        def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=True, **kw):
            text = tmpl.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)
            return list(text.encode("utf-8")) if tokenize else text

    fe = frontend(tmp_path)
    fut: Future = Future()
    fut.set_result(None)
    fe.tok_loaded = fut
    fe.tok_pool.put(_JinjaTok())

    # Long enough user turn to span multiple 32-token blocks so prefix-cache hit depth on turn 2 is non-zero.
    user_turn = {"role": "user", "content": "Read README.md and summarize all sections carefully. " * 6}
    turn1_body = json.dumps({"messages": [user_turn], "max_completion_tokens": 8}).encode()
    _, ids_t1, hashes_t1 = fe._tokenize(turn1_body)
    assert len(hashes_t1) >= 8

    # 3-turn tool conversation: string arguments (OpenAI wire format) vs dict arguments.
    msgs_str = [
        user_turn,
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": '{"path": "README.md", "limit": 50}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "# Merlin\nFast Trainium serving."},
    ]
    msgs_dict = [
        user_turn,
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": {"path": "README.md", "limit": 50}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "# Merlin\nFast Trainium serving."},
    ]
    orig_args_ref = msgs_str[1]["tool_calls"][0]["function"]["arguments"]

    req_s, ids_s, hashes_s = fe._tokenize(json.dumps({"messages": msgs_str, "max_completion_tokens": 8}).encode())
    req_d, ids_d, hashes_d = fe._tokenize(json.dumps({"messages": msgs_dict, "max_completion_tokens": 8}).encode())
    assert ids_s == ids_d
    assert hashes_s == hashes_d
    # Turn-2 prefix-cache hit depth against turn 1 is identical.
    hit_s = sum(1 for a, b in zip(hashes_t1, hashes_s) if a == b)
    hit_d = sum(1 for a, b in zip(hashes_t1, hashes_d) if a == b)
    assert hit_s == hit_d >= 8
    # TokenizeMemo helpers also produce identical text and ids.
    tok = _JinjaTok()
    assert TM.render(tok, req_s) == TM.render(tok, req_d)
    assert TM.full_ids(tok, req_s) == ids_d
    # Caller dict was not mutated in place.
    assert msgs_str[1]["tool_calls"][0]["function"]["arguments"] == orig_args_ref
    assert isinstance(msgs_str[1]["tool_calls"][0]["function"]["arguments"], str)

    # Empty/whitespace string arguments become {} (vLLM behavior).
    empty_msgs = [
        user_turn,
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "ping", "arguments": "  "}}]},
        {"role": "tool", "tool_call_id": "c0", "content": "pong"},
    ]
    _, ids_empty, _ = fe._tokenize(json.dumps({"messages": empty_msgs, "max_completion_tokens": 4}).encode())
    assert b"<function=ping></function>" in bytes(ids_empty)

    # Malformed JSON or non-dict JSON strings pass through unchanged -> 400 chat template failed.
    for bad in ("{not valid json", "[1, 2, 3]"):
        bad_msgs = [
            user_turn,
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "cb", "type": "function", "function": {"name": "f", "arguments": bad}}]},
        ]
        norm = normalize_tool_call_arguments(bad_msgs)
        assert norm is bad_msgs  # zero-copy passthrough
        with pytest.raises(InvalidRequest) as exc:
            fe._tokenize(json.dumps({"messages": bad_msgs, "max_completion_tokens": 4}).encode())
        assert exc.value.status == 400 and "chat template failed" in exc.value.message
        assert jinja2  # keep import used
