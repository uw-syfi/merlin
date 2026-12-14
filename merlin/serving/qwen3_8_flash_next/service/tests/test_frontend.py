"""Frontend logic without sockets or a real tokenizer: routes per profile, chat rendering (SSE and JSON), the stop
token, leader events (2-, 3- and 4-tuple admits), chat replica placement, /state and /metrics."""

import asyncio
import json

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
