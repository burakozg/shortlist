"""Defer importing the model stack until something actually needs a model.

`import litellm` pulls in tokenizers, tiktoken and a large dependency tree. On a
developer's machine that is a second; on the NAS this deploys to — 7.8 GB of
RAM, load average above 10, page cache long since evicted — it is minutes of
disk-bound faulting, during which the application has started listening but has
not finished its lifespan.

The visible effect is worse than slow. The container reports *unhealthy*, the
deploy probe times out, and `./deploy` fails on an app that was going to be
fine. A reachability probe cannot tell that apart from a crash, so the deploy
aims the investigation at the wrong subsystem — which is exactly the failure the
homelab notes describe costing an hour once already.

So: nothing imports litellm at start-up. The first turn or extraction pays the
import, in the foreground, where somebody is already waiting for an answer and a
few extra seconds is invisible. `/healthz` answers immediately either way, which
is what the probe and the healthcheck are actually asking about.
"""

from __future__ import annotations

import sqlite3
from typing import Any, TypeVar

from pydantic import BaseModel

from ..config import Settings
from ..logging_setup import get_logger
from .base import CallMeta, Reply

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LazyLLM:
    """A `StructuredLLM` and `ChatLLM` that builds itself on first use."""

    def __init__(self, settings: Settings, conn: sqlite3.Connection | None = None) -> None:
        self._settings = settings
        self._conn = conn
        self._client: Any | None = None

    def _real(self) -> Any:
        if self._client is None:
            import time

            started = time.monotonic()
            from .client import LitellmLLM

            self._client = LitellmLLM(self._settings, self._conn)
            log.info("llm.loaded", seconds=round(time.monotonic() - started, 1))
        return self._client

    async def complete_structured(
        self,
        *,
        chain: str,
        system: str,
        user: str,
        response_model: type[T],
        prompt_version: str = "",
        decision_id: str | None = None,
    ) -> tuple[T, CallMeta]:
        result: tuple[T, CallMeta] = await self._real().complete_structured(
            chain=chain,
            system=system,
            user=user,
            response_model=response_model,
            prompt_version=prompt_version,
            decision_id=decision_id,
        )
        return result

    async def complete_with_tools(
        self,
        *,
        chain: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        decision_id: str | None = None,
    ) -> tuple[Reply, CallMeta]:
        result: tuple[Reply, CallMeta] = await self._real().complete_with_tools(
            chain=chain, messages=messages, tools=tools, decision_id=decision_id
        )
        return result

    @property
    def loaded(self) -> bool:
        """Whether the model stack has been imported yet. For /healthz."""
        return self._client is not None
