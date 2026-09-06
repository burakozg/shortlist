"""The boundary between this application and any model provider.

Only modules under `shortlist/llm/` may import litellm or instructor. Everything
else depends on `StructuredLLM`, which is a Protocol — so tests substitute a
`FakeLLM` with no network, no key and no monkeypatching of a vendor SDK, and
swapping providers is a change to one file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(Exception):
    """Every tier in the chain failed.

    A distinct type because the caller's correct response is to *defer* — leave
    the work queued and say so — rather than to record a failure against the
    thing it was working on. A model outage is not a bad decision.
    """


@dataclass(frozen=True, slots=True)
class CallMeta:
    """What a call cost and how it got there. Written to `metric_events`."""

    model: str
    prompt_version: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    fallback_used: bool = False
    validation_retries: int = 0
    attempted: tuple[str, ...] = ()


class StructuredLLM(Protocol):
    """Ask a model for an instance of ``response_model``, or raise."""

    async def complete_structured(
        self,
        *,
        chain: str,
        system: str,
        user: str,
        response_model: type[T],
        prompt_version: str = "",
    ) -> tuple[T, CallMeta]: ...
