"""CPU tests for issue #172: GLM-5.3-Flash `_params` validation and `reasoning_effort` mapping."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import pytest

from merlin.serving.glm5_flash.service.frontend import BadRequest, Service, _params


def test_glm_neutral_and_agentx_params_accepted():
    p = _params(
        {
            "model": "glm",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "max_completion_tokens": 32,
            "ignore_eos": True,
            "stream_options": {"include_usage": True},
            "min_p": 0,
            "logprobs": False,
            "top_logprobs": None,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "reasoning_effort": "high",
        },
        chat=True,
        greedy_default=True,
    )
    assert p["max_tokens"] == 32 and p["stream"] is True and p["include_usage"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_p", 0.1),
        ("logprobs", True),
        ("top_logprobs", 2),
        ("tool_choice", "required"),
        ("tool_choice", "none"),
        ("parallel_tool_calls", False),
        ("response_format", {"type": "json_object"}),
        ("reasoning_effort", "medium"),
    ],
)
def test_glm_unsupported_params_rejected(field, value):
    with pytest.raises(BadRequest, match=field):
        _params({"temperature": 0, field: value}, chat=True, greedy_default=True)


def test_glm_reasoning_effort_forwarded_to_template():
    seen = {}

    class _Tok:
        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kwargs):
            seen.update(kwargs)
            return "ok"

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[1, 2])

    fe = Service.__new__(Service)
    fe.toks = queue.Queue()
    fe.toks.put(_Tok())
    fe.vocab = 100
    fe.prefix = False
    ids, _ = fe._encode(True, {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"})
    assert ids == [1, 2] and seen["reasoning_effort"] == "low"
