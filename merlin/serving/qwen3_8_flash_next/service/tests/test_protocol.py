"""Strict /generate and chat validation, NDJSON / SSE events and leader records."""

import json

import pytest

from merlin.serving.qwen3_8_flash_next.service.profiles import NATURAL_EOS, PROFILES
from merlin.serving.qwen3_8_flash_next.service.protocol import (ChatChunks, InvalidRequest, cancel_record, chat_budget,
                                                                chat_record, decode_body, done_event, error_body,
                                                                join_records, new_record, parse_records, token_event,
                                                                validate_chat, validate_generate)

A = PROFILES["A"]
X = PROFILES["X"]
MAXC = X.max_context
SAMPLE_K = X.sample_k
CHAT = dict(model="Qwen/Qwen3.8-Flash-Next", messages=[{"role": "user", "content": "hi"}], max_completion_tokens=4)
VALID = dict(request_id="r1", token_ids=[1, 2, 3], max_new_tokens=6, ignore_eos=True, eos_token_ids=[248046],
             replica=0)


def test_valid_request_and_defaults():
    req = validate_generate(dict(VALID), A)
    assert (req.request_id, req.token_ids, req.max_new_tokens, req.ignore_eos, req.eos_token_ids, req.replica) == (
        "r1", [1, 2, 3], 6, True, [248046], 0)
    minimal = {k: VALID[k] for k in ("request_id", "token_ids", "max_new_tokens", "replica")}
    req = validate_generate(minimal, A)
    assert req.ignore_eos is False and req.eos_token_ids == list(NATURAL_EOS)
    assert validate_generate(dict(VALID, eos_token_ids=[]), A).eos_token_ids == []


EVALUATOR_BADS = [dict(VALID, token_ids=[]), dict(VALID, token_ids=[-1]), dict(VALID, token_ids=[248320]),
                  dict(VALID, token_ids=[True]), dict(VALID, max_new_tokens=0), dict(VALID, replica=2),
                  dict(VALID, ignore_eos="true"), dict(VALID, token_ids=[1] * 16384, max_new_tokens=1)]
MORE_BADS = [dict(VALID, max_new_tokens=True), dict(VALID, max_new_tokens=2.0), dict(VALID, max_new_tokens=-3),
             dict(VALID, replica=False), dict(VALID, replica=-1), dict(VALID, ignore_eos=1),
             dict(VALID, eos_token_ids=[True]), dict(VALID, eos_token_ids=[248320]), dict(VALID, eos_token_ids="x"),
             dict(VALID, request_id=1), dict(VALID, request_id=""), dict(VALID, token_ids="123"),
             dict(VALID, token_ids=[1.0]), dict(VALID, extra=True), [1, 2], "x", None,
             {k: v for k, v in VALID.items() if k != "token_ids"}]


@pytest.mark.parametrize("body", EVALUATOR_BADS + MORE_BADS)
def test_invalid_requests_rejected_with_400_or_422(body):
    with pytest.raises(InvalidRequest) as e:
        validate_generate(body, A)
    assert e.value.status in (400, 422)


def test_agentx_generate_body_has_no_replica():
    """CONTRACT-agentx.md: the /generate body is request_id, token_ids, max_new_tokens, ignore_eos, eos_token_ids, and
    the service routes it; replica stays required by the seed contract (profile A)."""
    body = {k: v for k, v in VALID.items() if k != "replica"}
    for P in (X, PROFILES["AGENTX_2CHIP"]):
        assert validate_generate(dict(body), P, 1).replica is None
        assert validate_generate(dict(body, replica=0), P, 1).replica == 0
        for bad in (dict(body, replica=1), dict(body, replica=None), dict(body, replica=True),
                    dict(body, token_ids=[1] * (P.max_context + 1), max_new_tokens=1)):
            with pytest.raises(InvalidRequest) as e:
                validate_generate(bad, P, 1)
            assert e.value.status in (400, 422)
    with pytest.raises(InvalidRequest, match="missing field 'replica'"):
        validate_generate(dict(body), A)


@pytest.mark.parametrize("raw", [b"{", b'{"a": NaN}', b'{"a": Infinity}', b'{"a": 1, "a": 2}', b"\xff"])
def test_malformed_json_is_400(raw):
    with pytest.raises(InvalidRequest) as e:
        decode_body(raw)
    assert e.value.status == 400


def test_events_are_compact_json_lines():
    assert token_event("x", [5, 6]) == b'{"request_id":"x","token_ids":[5,6],"done":false}\n'
    assert done_event("x", "eos") == b'{"request_id":"x","token_ids":[],"done":true,"finish_reason":"eos"}\n'
    assert json.loads(token_event('q"\n', [1])) == {"request_id": 'q"\n', "token_ids": [1], "done": False}


def test_records_roundtrip_in_order():
    req = validate_generate(dict(VALID), A)
    payload = join_records([new_record(3, req), cancel_record(2), cancel_record(3)])
    assert parse_records(payload) == [
        dict(op="new", rid=3, request_id="r1", prompt=[1, 2, 3], max_new=6, ignore_eos=True, eos=[248046]),
        dict(op="cancel", rid=2), dict(op="cancel", rid=3)]
    with pytest.raises(ValueError):
        parse_records(b'[{"op": "drop", "rid": 1}]')


# ------------------------------------------------------------------------------------------------ chat (profile X)
def test_chat_defaults_and_fields():
    req = validate_chat(dict(CHAT), X)
    assert (req.temperature, req.top_k, req.top_p, req.seed, req.max_tokens, req.ignore_eos) == (
        1.0, 20, 0.95, None, 4, False)
    assert req.stream is False and req.include_usage is False and req.tools is None
    req = validate_chat(dict(CHAT, max_completion_tokens=None, max_tokens=9, temperature=0, top_k=-1, seed=3,
                             stream=True, stream_options={"include_usage": True}, unknown_field={"x": 1},
                             chat_template_kwargs={"enable_thinking": False}), X)
    assert req.max_tokens == 9 and req.temperature == 0.0 and req.seed == 3 and req.stream and req.include_usage
    assert req.chat_template_kwargs == {"enable_thinking": False}
    parts = [{"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
             {"role": "user", "content": "u"},
             {"role": "assistant", "content": None,
              "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
             {"role": "tool", "content": "result", "tool_call_id": "1"}]
    assert validate_chat(dict(CHAT, messages=parts), X).messages == parts


CHAT_BADS = [dict(CHAT, messages=[]), dict(CHAT, max_completion_tokens=0), dict(CHAT, max_tokens=-1,
             max_completion_tokens=None), dict(CHAT, max_completion_tokens=True), dict(CHAT, messages="hi"),
             dict(CHAT, messages=[{"role": "robot", "content": "x"}]), dict(CHAT, messages=[{"role": "user"}]),
             dict(CHAT, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]),
             dict(CHAT, temperature=-0.5), dict(CHAT, top_p=0), dict(CHAT, top_p=1.5), dict(CHAT, top_k=0),
             dict(CHAT, top_k=-1), dict(CHAT, top_k=SAMPLE_K + 1), dict(CHAT, top_k=2.0), dict(CHAT, seed="1"),
             dict(CHAT, stream="yes"), dict(CHAT, ignore_eos="true"), dict(CHAT, tools={"a": 1}),
             dict(CHAT, chat_template_kwargs=[1]), dict(CHAT, chat_template_kwargs={"tokenize": False}), [1], None]


@pytest.mark.parametrize("body", CHAT_BADS)
def test_invalid_chat_rejected_with_400(body):
    with pytest.raises(InvalidRequest) as e:
        validate_chat(body, X)
    assert e.value.status == 400


def test_sampling_exactness_rule():
    # greedy ignores top_k entirely; sampling needs 1 <= top_k <= sample_k (exact sampling or 400)
    assert validate_chat(dict(CHAT, temperature=0.0, top_k=-1), X).top_k == -1
    assert validate_chat(dict(CHAT, temperature=0.7, top_k=SAMPLE_K), X).top_k == SAMPLE_K
    assert validate_chat(dict(CHAT, temperature=0.7, top_k=1), X).top_k == 1
    with pytest.raises(InvalidRequest):  # a greedy-only profile refuses sampling
        validate_chat(dict(CHAT, temperature=0.7, top_k=1), A)


def test_chat_budget_and_overflow_message():
    req = validate_chat(dict(CHAT, max_completion_tokens=None), X)
    assert chat_budget(req, 1000, X) == MAXC - 1000  # default max_context - prompt_tokens
    assert chat_budget(validate_chat(dict(CHAT, max_completion_tokens=7), X), 1000, X) == 7
    for prompt, n in ((MAXC, None), (MAXC - 3, 4), (MAXC + 10, None)):
        with pytest.raises(InvalidRequest) as e:
            chat_budget(validate_chat(dict(CHAT, max_completion_tokens=n), X), prompt, X)
        assert e.value.status == 400 and "maximum context length" in e.value.message
        assert "maximum context length" in error_body(400, e.value.message)["error"]["message"]


def _events(raw: bytes):
    out = []
    for block in raw.decode().split("\n\n"):
        if not block:
            continue
        assert block.startswith("data: ")
        payload = block[6:]
        out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def test_sse_chunks():
    c = ChatChunks("chatcmpl-1", created=5)
    raw = c.token("Hel") + c.token("") + c.token("lo") + c.finish("stop") + c.usage(10, 3, 4) + c.done()
    ev = _events(raw)
    assert [e["choices"][0]["delta"] for e in ev[:3]] == [{"role": "assistant", "content": "Hel"}, {"content": ""},
                                                          {"content": "lo"}]
    assert all(e["object"] == "chat.completion.chunk" and e["id"] == "chatcmpl-1" for e in ev[:5])
    assert ev[3]["choices"][0]["finish_reason"] == "stop" and ev[3]["choices"][0]["delta"] == {}
    assert ev[4]["choices"] == [] and ev[4]["usage"] == {
        "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 4}}
    assert ev[5] == "[DONE]"
    assert _events(ChatChunks("c", created=1).finish("length"))[0]["choices"][0]["delta"] == {"role": "assistant"}


def test_chat_records_carry_sampling_and_affinity():
    chat = validate_chat(dict(CHAT, temperature=0.5, top_k=7, top_p=0.9, seed=11), X)
    recs = parse_records(join_records([chat_record(4, "c4", [9, 8], 5, chat, "corr"), cancel_record(4)]))
    assert recs[0] == dict(op="new", rid=4, request_id="c4", prompt=[9, 8], max_new=5, ignore_eos=False,
                           eos=list(NATURAL_EOS), temperature=0.5, top_k=7, top_p=0.9, seed=11, affinity="corr")
    assert recs[1] == dict(op="cancel", rid=4)
