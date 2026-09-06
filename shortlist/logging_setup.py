"""Structured logging: JSON to stdout, secrets redacted, healthchecks silent.

Three things this owns, each of which was a real problem somewhere in the
sibling projects rather than a precaution:

* **Redaction is a processor, not a discipline.** Any key whose name looks like
  a credential is replaced before rendering, so a future `log.info(..., **row)`
  cannot leak an API key by accident.
* **`_NEVER_REDACT` exists because the naive rule ate real data.** A substring
  match on ``token`` also matches ``input_tokens`` and ``output_tokens``, which
  are exactly the numbers the cost telemetry is for.
* **Healthcheck access lines are dropped.** Docker probes this container every
  30 s forever; without the filter an idle system produces a log consisting
  entirely of its own liveness checks, and the interesting line is never the
  one you can see. ``SHORTLIST_LOG_HEALTHCHECKS=1`` puts them back.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import MutableMapping
from typing import Any, Final

import structlog

#: Substrings that mark a value as a credential.
_SECRET_HINTS: Final = (
    "api_key",
    "apikey",
    "password",
    "secret",
    "token",
    "authorization",
    "credential",
)

#: Keys that match a hint but are not secrets. Token *counts* are the point of
#: the LLM telemetry; redacting them would leave a cost log that records no cost.
_NEVER_REDACT: Final = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "tokens",
        "prompt_tokens",
        "completion_tokens",
    }
)

#: Fields that are legitimately huge — a fetched page, a prompt, a document
#: serialization. Kept, but truncated: a log line that scrolls for a screen is
#: not read, and the first 500 characters are what identifies it anyway.
_BULK_KEYS: Final = frozenset({"body", "text", "prompt", "content", "document", "snippet"})
_BULK_LIMIT: Final = 500

REDACTED: Final = "***"


def _redact(_logger: Any, _name: str, event: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    for key, value in list(event.items()):
        lowered = key.lower()
        if lowered in _NEVER_REDACT:
            continue
        if any(hint in lowered for hint in _SECRET_HINTS):
            event[key] = REDACTED
        elif lowered in _BULK_KEYS and isinstance(value, str) and len(value) > _BULK_LIMIT:
            event[key] = f"{value[:_BULK_LIMIT]}… (+{len(value) - _BULK_LIMIT} chars)"
    return event


class _DropHealthchecks(logging.Filter):
    """Suppress uvicorn access lines for the liveness endpoint."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return "/healthz" not in message


def configure(level: str = "INFO", *, json_logs: bool = True) -> None:
    """Install the logging configuration. Idempotent; safe to call in tests."""
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer() if json_logs else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _redact,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )

    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level.upper(), force=True)
    if os.environ.get("SHORTLIST_LOG_HEALTHCHECKS", "") not in ("1", "true", "yes"):
        logging.getLogger("uvicorn.access").addFilter(_DropHealthchecks())


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger


def secret_state(value: object) -> str:
    """'set' or 'unset' — how a credential is allowed to appear in a log."""
    return "set" if value else "unset"
