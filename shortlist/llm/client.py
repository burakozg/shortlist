"""The only module that talks to a model provider.

litellm for transport, instructor for structured output, and the fallback chain
walked by hand rather than handed to litellm's Router. That last choice is the
one worth explaining: the trigger set here includes *"the model returned
something that failed validation twice"*, which is not a transport failure and
which Router cannot express. A chain that only fails over on HTTP errors sits
there retrying a model that is answering promptly and wrongly.

`Mode.MD_JSON` rather than `Mode.JSON` — ported from video-digest, where the
comment records that fenced JSON from Anthropic models otherwise burned every
retry on every endpoint and reported a whole tier as unavailable.

Endpoint cooldowns are process-local and deliberately unpersisted: a cooldown
that survives a restart turns "slow for a minute" into "unavailable", and if
every endpoint is cooling the walk runs the full chain anyway rather than
refusing.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, TypeVar

import instructor
import litellm
from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..logging_setup import get_logger
from ..utils import iso_now
from .base import CallMeta, LLMUnavailable, Reply, ToolCall

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

#: Validation failures on one endpoint before moving to the next. Two, because
#: one is noise and three is a minute of waiting for a model that has already
#: shown it cannot produce this shape.
MAX_VALIDATION_RETRIES = 2

#: Seconds an endpoint is skipped after a transport failure.
ENDPOINT_COOLDOWN_S = 60


class LitellmLLM:
    """A `StructuredLLM` over litellm + instructor."""

    def __init__(self, settings: Settings, conn: sqlite3.Connection | None = None) -> None:
        self._cfg = settings
        self._conn = conn
        self._cooling: dict[str, float] = {}
        # litellm chats to stdout by default, which in a JSON log is noise that
        # looks like an error.
        litellm.suppress_debug_info = True
        litellm.drop_params = True

    # -- cooldown bookkeeping -------------------------------------------------

    def _is_cooling(self, model: str) -> bool:
        until = self._cooling.get(model)
        return until is not None and until > time.monotonic()

    def _cool(self, model: str) -> None:
        self._cooling[model] = time.monotonic() + self._cfg.llm.endpoint_cooldown_s

    def _chain(self, name: str) -> list[Any]:
        tiers = getattr(self._cfg.llm, name, None)
        if not tiers:
            raise LLMUnavailable(f"no llm.{name} chain configured")
        warm = [t for t in tiers if not self._is_cooling(t.model)]
        # All cooling: walk the whole chain anyway. A cooldown must never turn
        # slow into unavailable.
        return warm or list(tiers)

    # -- credentials ----------------------------------------------------------

    def _api_key_for(self, model: str) -> str | None:
        if model.startswith("openrouter/"):
            key = self._cfg.openrouter_api_key
        elif model.startswith("anthropic/") or model.startswith("claude"):
            key = self._cfg.anthropic_api_key
        else:
            key = None
        return key.get_secret_value() if key else None

    # -- telemetry ------------------------------------------------------------

    def _record(self, meta: CallMeta, decision_id: str | None) -> None:
        """Cost and latency into `metric_events`. Never fails a call."""
        if self._conn is None:
            return
        try:
            self._conn.execute(
                "INSERT INTO metric_events (kind, decision_id, value, meta, created_at) "
                "VALUES ('llm_call', ?, ?, ?, ?)",
                (
                    decision_id,
                    meta.cost_usd or 0.0,
                    json.dumps(
                        {
                            "model": meta.model,
                            "prompt_version": meta.prompt_version,
                            "latency_ms": meta.latency_ms,
                            "input_tokens": meta.input_tokens,
                            "output_tokens": meta.output_tokens,
                            "fallback_used": meta.fallback_used,
                            "validation_retries": meta.validation_retries,
                            "attempted": list(meta.attempted),
                        }
                    ),
                    iso_now(),
                ),
            )
            self._conn.commit()
        except Exception:  # pragma: no cover - telemetry must never break a run
            log.warning("llm.telemetry_failed", exc_info=True)

    # -- the call -------------------------------------------------------------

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
        client = instructor.from_litellm(litellm.acompletion, mode=instructor.Mode.MD_JSON)
        # `Any` rather than instructor's re-exported OpenAI TypedDicts: those
        # describe one provider's wire format, and litellm's whole job is to
        # accept this shape for all of them. Pinning to them here would make a
        # correct call a type error.
        messages: list[Any] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        attempted: list[str] = []
        retries = 0
        last_error: Exception | None = None

        for index, tier in enumerate(self._chain(chain)):
            attempted.append(tier.model)
            started = time.monotonic()
            try:
                # instructor types `create_with_completion` by its sync return
                # even when built from an async completion function, so the
                # awaitable it actually hands back does not match the stub.
                result, raw = await client.chat.completions.create_with_completion(  # type: ignore[misc]
                    model=tier.model,
                    messages=messages,
                    response_model=response_model,
                    max_tokens=tier.max_tokens,
                    temperature=tier.temperature,
                    api_key=self._api_key_for(tier.model),
                    api_base=tier.api_base,
                    timeout=self._cfg.llm.request_timeout_s,
                    max_retries=MAX_VALIDATION_RETRIES,
                )
            except ValidationError as exc:
                # The model answered, promptly, with the wrong shape — twice.
                # A different model is the right next move; retrying this one is
                # not, which is exactly the case a Router cannot express.
                retries += MAX_VALIDATION_RETRIES
                last_error = exc
                log.warning("llm.validation_failed", model=tier.model, chain=chain)
                continue
            except Exception as exc:
                self._cool(tier.model)
                last_error = exc
                log.warning(
                    "llm.tier_failed", model=tier.model, chain=chain, error=type(exc).__name__
                )
                continue

            meta = CallMeta(
                model=tier.model,
                prompt_version=prompt_version,
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=getattr(getattr(raw, "usage", None), "prompt_tokens", None),
                output_tokens=getattr(getattr(raw, "usage", None), "completion_tokens", None),
                cost_usd=_cost_of(raw),
                fallback_used=index > 0,
                validation_retries=retries,
                attempted=tuple(attempted),
            )
            self._record(meta, decision_id)
            log.info(
                "llm.call",
                model=meta.model,
                chain=chain,
                prompt_version=prompt_version,
                latency_ms=meta.latency_ms,
                input_tokens=meta.input_tokens,
                output_tokens=meta.output_tokens,
                fallback_used=meta.fallback_used,
            )
            return result, meta

        raise LLMUnavailable(
            f"every tier in llm.{chain} failed ({', '.join(attempted)}): {last_error}"
        ) from last_error

    async def complete_with_tools(
        self,
        *,
        chain: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        decision_id: str | None = None,
    ) -> tuple[Reply, CallMeta]:
        """One conversational turn. Same fallback walk, no instructor.

        instructor is for "give me an instance of this model". Here the model is
        allowed to answer in prose *or* ask for a tool, and forcing that through
        a response schema would take away the first option.
        """
        attempted: list[str] = []
        last_error: Exception | None = None

        for index, tier in enumerate(self._chain(chain)):
            attempted.append(tier.model)
            started = time.monotonic()
            try:
                raw = await litellm.acompletion(
                    model=tier.model,
                    messages=messages,
                    tools=tools or None,
                    tool_choice="auto" if tools else None,
                    max_tokens=tier.max_tokens,
                    temperature=tier.temperature,
                    api_key=self._api_key_for(tier.model),
                    api_base=tier.api_base,
                    timeout=self._cfg.llm.request_timeout_s,
                )
            except Exception as exc:
                self._cool(tier.model)
                last_error = exc
                log.warning(
                    "llm.tier_failed", model=tier.model, chain=chain, error=type(exc).__name__
                )
                continue

            message = raw.choices[0].message
            calls: list[ToolCall] = []
            for call in getattr(message, "tool_calls", None) or []:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except ValueError:
                    # A model that emits unparseable arguments has asked for
                    # nothing usable. Skipping the call and letting it try again
                    # beats crashing a turn on someone else's JSON.
                    log.warning("llm.bad_tool_arguments", tool=call.function.name)
                    continue
                calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))

            meta = CallMeta(
                model=tier.model,
                prompt_version="chat",
                latency_ms=int((time.monotonic() - started) * 1000),
                input_tokens=getattr(getattr(raw, "usage", None), "prompt_tokens", None),
                output_tokens=getattr(getattr(raw, "usage", None), "completion_tokens", None),
                cost_usd=_cost_of(raw),
                fallback_used=index > 0,
                attempted=tuple(attempted),
            )
            self._record(meta, decision_id)
            log.info(
                "llm.chat",
                model=meta.model,
                latency_ms=meta.latency_ms,
                tools_called=len(calls),
                input_tokens=meta.input_tokens,
                output_tokens=meta.output_tokens,
            )
            return Reply(content=message.content or "", tool_calls=tuple(calls)), meta

        raise LLMUnavailable(
            f"every tier in llm.{chain} failed ({', '.join(attempted)}): {last_error}"
        ) from last_error


def _cost_of(raw: object) -> float | None:
    """Best-effort spend for one call. Never raises; a missing price is None.

    Local and self-hosted endpoints have no price, and litellm's catalogue lags
    new model ids by days — neither is a reason to fail a call that succeeded.
    """
    try:
        cost = litellm.completion_cost(completion_response=raw)
    except Exception:
        return None
    return float(cost) if cost else None
