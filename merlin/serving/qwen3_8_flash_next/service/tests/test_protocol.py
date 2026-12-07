"""Strict /generate validation, NDJSON events and leader records."""

import json

import pytest

from merlin.serving.qwen3_8_flash_next.service.profiles import NATURAL_EOS, PROFILES
from merlin.serving.qwen3_8_flash_next.service.protocol import (InvalidRequest, cancel_record, decode_body, done_event, join_records,
                                        new_record, parse_records, token_event, validate_generate)

A = PROFILES["A"]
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
