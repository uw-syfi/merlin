"""CPU tests for issue #172: Amazon Ergo `_params` validation for unsupported non-neutral fields."""

from __future__ import annotations

import pytest

from merlin.serving.ergo.service.frontend import BadRequest, _params


def test_ergo_neutral_and_agentx_params_accepted():
    p = _params(
        {
            "model": "ergo",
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
        },
        chat=True,
        greedy_default=True,
    )
    assert p["max_tokens"] == 32 and p["stream"] is True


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
    ],
)
def test_ergo_unsupported_params_rejected(field, value):
    with pytest.raises(BadRequest, match=field):
        _params({"temperature": 0, field: value}, chat=True, greedy_default=True)
