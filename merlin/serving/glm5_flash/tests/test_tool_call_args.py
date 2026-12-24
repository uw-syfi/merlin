"""CPU tests for issue #169: OpenAI wire-format string `tool_calls[].function.arguments` on GLM-5.3-Flash."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from merlin.serving.glm5_flash.service.frontend import (
    BadRequest,
    RouteTable,
    Service,
    normalize_tool_call_arguments,
)


class _GlmJinjaTok:
    """Minimal GLM-5.3-Flash chat template exercising `_args.items()` (fails with UndefinedError on str)."""

    def __init__(self):
        self._tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
            "{%- for m in messages -%}"
            "<|{{ m.role }}|>"
            "{%- if m.content %}{{ m.content }}{% endif -%}"
            "{%- if m.tool_calls -%}"
            "{%- for tc in m.tool_calls -%}"
            "{%- set f = tc.function if tc.function is defined else tc -%}"
            "{%- set _args = f.arguments -%}"
            "<tool_call>{{ f.name }}"
            "{%- for k, v in _args.items() %}<arg_key>{{ k }}</arg_key><arg_value>{{ v }}</arg_value>{% endfor -%}"
            "</tool_call>"
            "{%- endfor -%}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt %}<|assistant|>{% endif -%}"
        )

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, **kwargs):
        text = self._tmpl.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)
        if tokenize:
            return list(text.encode("utf-8"))
        return text

    def __call__(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=list(text.encode("utf-8")))


def _make_frontend(prefix: bool = True) -> Service:
    fe = Service.__new__(Service)
    fe.toks = queue.Queue()
    fe.toks.put(_GlmJinjaTok())
    fe.vocab = 256
    fe.prefix = prefix
    fe.routes = RouteTable()
    return fe


def test_glm_tool_call_string_arguments_render_and_prefix_cache_equivalence():
    fe = _make_frontend(prefix=True)
    user_turn = {"role": "user", "content": "Inspect README.md and summarize the architecture in detail. " * 12}

    ids_t1, safe_t1 = fe._encode(True, {"messages": [user_turn]})
    assert safe_t1 is not None and safe_t1 < len(ids_t1)
    keys_t1 = fe.routes.keys(ids_t1)
    assert len(keys_t1) >= 2
    fe.routes.record(keys_t1, replica=0)

    msgs_str = [
        user_turn,
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": '{"path": "README.md", "lines": 40}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "# Merlin"},
    ]
    msgs_dict = [
        user_turn,
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": {"path": "README.md", "lines": 40}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "# Merlin"},
    ]

    ids_s, safe_s = fe._encode(True, {"messages": msgs_str})
    ids_d, safe_d = fe._encode(True, {"messages": msgs_dict})
    assert ids_s == ids_d
    assert safe_s == safe_d

    # Turn-2 prefix-cache hit depth and routing match identically.
    keys_s = fe.routes.keys(ids_s)
    keys_d = fe.routes.keys(ids_d)
    assert keys_s == keys_d
    assert fe.routes.lookup(keys_s) == fe.routes.lookup(keys_d) == 0
    hit_s = sum(1 for a, b in zip(keys_t1, keys_s) if a == b)
    hit_d = sum(1 for a, b in zip(keys_t1, keys_d) if a == b)
    assert hit_s == hit_d >= 2

    # Caller message was not mutated in place.
    assert isinstance(msgs_str[1]["tool_calls"][0]["function"]["arguments"], str)


def test_glm_tool_call_empty_and_malformed_arguments():
    fe = _make_frontend(prefix=False)
    empty_msgs = [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "ping", "arguments": ""}}]},
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
    ]
    ids, _ = fe._encode(True, {"messages": empty_msgs})
    assert b"<tool_call>ping</tool_call>" in bytes(ids)

    for bad in ("{bad json", "[1, 2]"):
        bad_msgs = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "cb", "type": "function", "function": {"name": "f", "arguments": bad}}]},
        ]
        assert normalize_tool_call_arguments(bad_msgs) is bad_msgs
        with pytest.raises(BadRequest, match="chat template failed"):
            fe._encode(True, {"messages": bad_msgs})
