"""Wire formats: strict /generate validation, NDJSON stream events and the leader's record broadcast.

Validation happens in the frontend before any IPC, with exact JSON types: `type(x) is int` (a bool is not an
int), no coercion. An invalid request never reaches a replica inbox, so it never reaches the engine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .profiles import NATURAL_EOS, VOCAB_SIZE, Profile

MAX_BODY_BYTES = 16 * 2**20


class InvalidRequest(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _pairs(rows):
    out = {}
    for key, value in rows:
        if key in out:
            raise InvalidRequest(400, f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _constant(name):
    raise InvalidRequest(400, f"non-finite JSON number {name}")


def decode_body(raw: bytes):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InvalidRequest(400, "body is not UTF-8") from None
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except json.JSONDecodeError as e:
        raise InvalidRequest(400, f"malformed JSON: {e.msg}") from None


@dataclass(frozen=True)
class GenerateRequest:
    request_id: str
    token_ids: list
    max_new_tokens: int
    ignore_eos: bool
    eos_token_ids: list
    replica: int


def _is_int(x) -> bool:
    return type(x) is int


def _token_list(name, value, nonempty):
    if type(value) is not list:
        raise InvalidRequest(422, f"{name} must be a list of integers")
    if nonempty and not value:
        raise InvalidRequest(422, f"{name} must be nonempty")
    for x in value:
        if type(x) is not int:
            raise InvalidRequest(422, f"{name} must contain only integers (JSON numbers without bools)")
        if not 0 <= x < VOCAB_SIZE:
            raise InvalidRequest(422, f"{name} contains {x}, outside the vocabulary [0, {VOCAB_SIZE})")
    return value


FIELDS = ("request_id", "token_ids", "max_new_tokens", "ignore_eos", "eos_token_ids", "replica")


def validate_generate(body, profile: Profile, replicas: int = 2) -> GenerateRequest:
    """POST /generate body -> GenerateRequest, or InvalidRequest(400/422)."""
    if type(body) is not dict:
        raise InvalidRequest(422, "body must be a JSON object")
    unknown = sorted(set(body) - set(FIELDS))
    if unknown:
        raise InvalidRequest(422, f"unknown fields {unknown}")
    for name in ("request_id", "token_ids", "max_new_tokens", "replica"):
        if name not in body:
            raise InvalidRequest(422, f"missing field {name!r}")
    request_id = body["request_id"]
    if type(request_id) is not str or not request_id:
        raise InvalidRequest(422, "request_id must be a nonempty string")
    token_ids = _token_list("token_ids", body["token_ids"], nonempty=True)
    max_new = body["max_new_tokens"]
    if not _is_int(max_new) or max_new < 1:
        raise InvalidRequest(422, "max_new_tokens must be a positive integer")
    ignore_eos = body.get("ignore_eos", False)
    if type(ignore_eos) is not bool:
        raise InvalidRequest(422, "ignore_eos must be a boolean")
    eos = body.get("eos_token_ids", list(NATURAL_EOS))
    eos = _token_list("eos_token_ids", eos, nonempty=False)
    replica = body["replica"]
    if not _is_int(replica) or not 0 <= replica < replicas:
        raise InvalidRequest(422, f"replica must be an integer in [0, {replicas})")
    error = profile.context_error(len(token_ids), max_new)
    if error:
        raise InvalidRequest(422, error)
    return GenerateRequest(request_id, token_ids, max_new, ignore_eos, eos, replica)


# ---------------------------------------------------------------------------------------- stream events
def _dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def token_event(request_id: str, tokens) -> bytes:
    return (_dumps({"request_id": request_id, "token_ids": list(tokens), "done": False}) + "\n").encode()


def done_event(request_id: str, reason: str) -> bytes:
    return (_dumps({"request_id": request_id, "token_ids": [], "done": True, "finish_reason": reason})
            + "\n").encode()


# ---------------------------------------------------------------------------------------- leader records
def new_record(rid: int, req: GenerateRequest) -> bytes:
    """One `new` record, pre-encoded by the frontend; the leader joins records without re-encoding them."""
    return _dumps({"op": "new", "rid": rid, "request_id": req.request_id, "prompt": req.token_ids,
                   "max_new": req.max_new_tokens, "ignore_eos": req.ignore_eos,
                   "eos": req.eos_token_ids}).encode()


def cancel_record(rid: int) -> bytes:
    return _dumps({"op": "cancel", "rid": rid}).encode()


def join_records(raws) -> bytes:
    return b"[" + b",".join(raws) + b"]"


def parse_records(payload: bytes) -> list:
    records = json.loads(payload.decode("utf-8"))
    if type(records) is not list:
        raise ValueError("record payload must be a JSON list")
    for r in records:
        if type(r) is not dict or r.get("op") not in ("new", "cancel") or type(r.get("rid")) is not int:
            raise ValueError(f"malformed record {r!r}")
    return records
