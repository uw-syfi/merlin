"""CPU tests for issue #172: chat parameter validation, `stop`, `reasoning_effort`, and `cache_salt` on Qwen."""

from __future__ import annotations

import asyncio
import json

import pytest

from merlin.serving.qwen3_8_flash_next.service.frontend import (
    Detokenizer,
    Frontend,
    StopMatcher,
    block_hashes,
    chat_renderer,
)
from merlin.serving.qwen3_8_flash_next.service.prefix_cache import PrefixCache, check_ph
from merlin.serving.qwen3_8_flash_next.service.profiles import PROFILES
from merlin.serving.qwen3_8_flash_next.service.protocol import InvalidRequest, chat_record, validate_chat


class _ByteTok:
    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class _Inbox(list):
    put = list.append


class _Writer:
    def __init__(self):
        self.data = bytearray()

    def write(self, b):
        self.data += b

    async def drain(self):
        pass


BASE = {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 16}


def test_agentx_shape_and_neutral_values_accepted():
    # AgentX benchmark request shape + benign metadata fields stay accepted.
    agentx = {
        "model": "qwen3_8_flash_next",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "max_completion_tokens": 64,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
        "user": "tenant-1",
        "metadata": {"trace": "abc"},
    }
    req = validate_chat(agentx, PROFILES["X"])
    assert req.stream is True and req.include_usage is True and req.stop == () and req.cache_salt is None

    # Explicit neutral values for all guarded parameters are accepted.
    neutral = dict(
        BASE,
        presence_penalty=0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        min_p=0,
        logit_bias={},
        n=1,
        best_of=1,
        logprobs=False,
        top_logprobs=None,
        tool_choice="auto",
        parallel_tool_calls=True,
        response_format={"type": "text"},
        stop=None,
        reasoning_effort=None,
        cache_salt="",
    )
    req2 = validate_chat(neutral, PROFILES["X"])
    assert req2.stop == () and req2.cache_salt is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("presence_penalty", 0.5),
        ("frequency_penalty", -0.2),
        ("repetition_penalty", 1.1),
        ("min_p", 0.05),
        ("logit_bias", {"42": 1.0}),
        ("n", 2),
        ("best_of", 2),
        ("logprobs", True),
        ("top_logprobs", 3),
        ("tool_choice", "required"),
        ("tool_choice", "none"),
        ("tool_choice", {"type": "function", "function": {"name": "read_file"}}),
        ("parallel_tool_calls", False),
        ("response_format", {"type": "json_object"}),
        ("response_format", {"type": "json_schema", "json_schema": {"name": "s"}}),
    ],
)
def test_unsupported_non_neutral_params_rejected_400(field, value):
    with pytest.raises(InvalidRequest) as exc:
        validate_chat(dict(BASE, **{field: value}), PROFILES["X"])
    assert exc.value.status == 400 and field in exc.value.message


def test_reasoning_effort_mapping_and_validation():
    for effort in ("low", "medium", "xhigh"):
        req = validate_chat(dict(BASE, reasoning_effort=effort), PROFILES["X"])
        assert req.chat_template_kwargs["reasoning_effort"] == effort

    # Explicit chat_template_kwargs.reasoning_effort takes precedence; caller dict is not mutated.
    orig_kw = {"enable_thinking": True}
    req = validate_chat(dict(BASE, reasoning_effort="low", chat_template_kwargs=orig_kw), PROFILES["X"])
    assert req.chat_template_kwargs == {"enable_thinking": True, "reasoning_effort": "low"}
    assert "reasoning_effort" not in orig_kw

    with pytest.raises(InvalidRequest) as exc:
        validate_chat(dict(BASE, reasoning_effort="invalid"), PROFILES["X"])
    assert exc.value.status == 400


def test_stop_matcher_streaming_nonstreaming_and_engine_cancel(tmp_path):
    # StopMatcher splits across tokens properly.
    m = StopMatcher(["</end>", "\n\n"])
    assert m.feed("hi<", False) == ("hi", False)
    assert m.feed("/en", False) == ("", False)
    assert m.feed("d>extra", False) == ("", True)

    async def run(stream_mode: bool):
        fe = Frontend(PROFILES["X"], [_Inbox(), _Inbox()], tmp_path, log=lambda *a: None)
        fe.ready = True
        fe.detok_tok = _ByteTok()
        req = validate_chat(dict(BASE, stream=stream_mode, stop=["STOP", "\n\n"]), PROFILES["X"])
        st = fe._new_stream("chat", "chatcmpl-stop", 0, 12, 16, False, 0.0)
        # Feed tokens splitting "STOP" across chunks without sending engine `done` -> frontend must cancel engine.
        st.queue.put_nowait(("tokens", [ord(c) for c in "hello ST"]))
        st.queue.put_nowait(("tokens", [ord(c) for c in "OP world"]))
        writer = _Writer()
        head = b"HTTP/1.1 200 OK\r\n\r\n" if stream_mode else None
        await fe._respond(asyncio.StreamReader(), writer, st, head, chat_renderer(st, req, Detokenizer(_ByteTok())))
        # Engine was not done, so cancel record must have been sent to replica 0's inbox.
        assert st.cancel_sent is True
        assert len(fe.inboxes[0]) == 1 and json.loads(fe.inboxes[0][0]) == {"op": "cancel", "rid": st.rid}
        return writer.data.decode()

    # Streaming mode
    sse = asyncio.run(run(True))
    chunks = [json.loads(line[6:]) for line in sse.splitlines() if line.startswith("data: {")]
    emitted = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert emitted == "hello "
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert "data: [DONE]" in sse

    # Non-streaming mode
    raw_http = asyncio.run(run(False))
    obj = json.loads(raw_http.split("\r\n\r\n", 1)[1])
    assert obj["choices"][0]["message"]["content"] == "hello "
    assert obj["choices"][0]["finish_reason"] == "stop"


def test_cache_salt_isolates_hashes_and_prefix_cache():
    ids = list(range(100, 100 + 96 + 5))
    h_none = block_hashes(ids)
    h_a = block_hashes(ids, "tenant-a")
    h_b = block_hashes(ids, "tenant-b")
    assert h_a != h_none and h_b != h_none and h_a != h_b
    assert h_a == block_hashes(ids, "tenant-a")

    # check_ph validates salted chains and rejects mismatched salts.
    check_ph(ids, h_a, salt="tenant-a")
    with pytest.raises(ValueError):
        check_ph(ids, h_a, salt="tenant-b")
    with pytest.raises(ValueError):
        check_ph(ids, h_a, salt=None)

    # chat_record omits "salt" when None and includes it when set.
    req_plain = validate_chat(BASE, PROFILES["X"])
    req_salted = validate_chat(dict(BASE, cache_salt="tenant-a"), PROFILES["X"])
    assert b'"salt"' not in chat_record(1, "r1", ids, 8, req_plain, None)
    assert json.loads(chat_record(2, "r2", ids, 8, req_salted, None))["salt"] == "tenant-a"

    # PrefixCache isolates salted tenants from each other and from unsalted entries.
    class _Alloc:
        def incref(self, blocks):
            pass

        def decref(self, blocks):
            pass

    tr = PrefixCache(0, _Alloc(), lambda _s: None)
    e_a = tr.insert([0, 1, 2], ids, 96, 0, ids[94:96], 1, salt="tenant-a")
    assert e_a is not None
    assert tr.match(ids, salt="tenant-a") is e_a
    assert tr.match(ids, salt="tenant-b") is None
    assert tr.match(ids, salt=None) is None


def test_agentx_scheduler_cache_salt_isolation():
    from .test_agentx_scheduler import drain, make, new, prompt

    sched, _eng, ev = make()
    p = prompt(1000, 42)
    # Turn 1 with tenant-a -> caches prefix under salt "tenant-a".
    r0 = new(0, p, 4)
    r0["salt"] = "tenant-a"
    drain(sched, [r0])
    # Same prompt with tenant-b -> must NOT hit tenant-a's cache (cached_tokens == 0).
    r1 = new(1, p, 4)
    r1["salt"] = "tenant-b"
    drain(sched, [r1])
    # Same prompt with tenant-a -> MUST hit tenant-a's cached prefix.
    r2 = new(2, p, 4)
    r2["salt"] = "tenant-a"
    drain(sched, [r2])
    admits = {rid: cached for kind, items in ev if kind == "admit" for rid, _g, cached in items}
    assert admits[0] == 0
    assert admits[1] == 0
    assert admits[2] > 0
