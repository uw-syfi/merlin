"""Model-agnostic serving backend protocol for `merlin.serving.*`.

Each serving stack (`merlin/serving/ergo`, `merlin/serving/glm5_flash`, `merlin/serving/qwen3_tts`, etc.) owns its own
NKI kernels, KV cache, scheduler, and simulator. Implementing this thin contract lets shared
benchmarks, health checks, and RL rollout clients talk to any stack uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol, runtime_checkable


@dataclass
class GenerateRequest:
    """Normalized generation request passed from an OpenAI frontend to a serving backend."""

    request_id: str
    model: str
    prompt_token_ids: list[int]
    max_tokens: int
    temperature: float = 0.0
    ignore_eos: bool = False
    stop: list[str] = field(default_factory=list)
    stream: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageStats:
    """Token accounting returned with every completed generation."""

    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
        }


@dataclass
class StreamDelta:
    """Incremental output emitted by a serving backend."""

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    usage: UsageStats | None = None


@dataclass
class BackendState:
    """Snapshot exposed on `GET /state` and `GET /health` for telemetry and eval harnesses."""

    model: str
    ready: bool
    profile: str = ""
    active_requests: int = 0
    queued_requests: int = 0
    kv_utilization: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ServingBackend(Protocol):
    """Minimal contract implemented by any `merlin.serving.<model>` engine."""

    @property
    def model_id(self) -> str: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def state(self) -> BackendState: ...

    def generate(self, req: GenerateRequest) -> AsyncIterator[StreamDelta]: ...
