"""Settings you can change from the browser, and the ones you deliberately cannot.

Stored as a plain JSON file beside the database, fed into the settings chain
*below* the environment (see `config.settings_customise_sources`). Three
properties, each of which exists because the obvious alternative goes wrong:

**An explicit allow-list.** `OVERRIDABLE_KEYS` names what a form may touch.
Everything else — where the database is, which port to bind, which address the
container has, and every secret — stays environment-only. Not because a browser
form is untrusted, but because a topology setting changed from a browser is a
setting that disagrees with the deploy that set it, and the disagreement only
surfaces at the next restart.

**Validated on write, not on boot.** A change is applied to a copy of the
settings and re-validated through the same pydantic models before it is stored,
so a bad value is rejected at the API with a reason. Storing it and discovering
it as a start-up crash means the console can brick the application it is part of.

**Applied at the next restart, and the console says so.** Nothing here reaches
into a running object. The API reports stored-versus-booted for every key, so a
value that has been saved but is not yet in effect looks different from one that
is — which is the whole reason vault-ask's admin page is trustworthy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from .logging_setup import get_logger

log = get_logger(__name__)

FILENAME: Final = "overrides.json"

#: What the console may set, as dotted paths into `Settings`.
#:
#: `llm.chat` and `llm.extract` are whole lists rather than `llm.chat.0.model`:
#: pydantic-settings deep-merges dicts across sources but replaces lists, so a
#: partial list override would silently drop the fallback tier.
OVERRIDABLE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "llm.chat",
        "llm.extract",
        "search.provider",
        "search.max_results",
        "search.max_credits_per_turn",
        "search.monthly_credit_cap",
        "decide.unknown_policy",
        "decide.min_coverage_warn",
        "decide.tie_band",
        "decide.certainty_snippet",
        "fetch.per_domain_interval_s",
        "logging.level",
    }
)


def path_for(data_dir: Path) -> Path:
    return data_dir / FILENAME


def load(data_dir: Path) -> dict[str, Any]:
    """The stored overrides as a nested dict, ready for the settings source.

    A malformed file is ignored rather than fatal. The alternative is an
    application that will not start because of a value it was only ever offered
    as a convenience, and the log line is enough to find it.
    """
    path = path_for(data_dir)
    if not path.is_file():
        return {}
    try:
        flat = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        log.warning("overrides.unreadable", path=str(path), exc_info=True)
        return {}
    if not isinstance(flat, dict):
        return {}
    return nest({k: v for k, v in flat.items() if k in OVERRIDABLE_KEYS})


def load_flat(data_dir: Path) -> dict[str, Any]:
    """The stored overrides as the dotted-key mapping the API reports."""
    path = path_for(data_dir)
    if not path.is_file():
        return {}
    try:
        flat = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return (
        {k: v for k, v in flat.items() if k in OVERRIDABLE_KEYS} if isinstance(flat, dict) else {}
    )


def nest(flat: dict[str, Any]) -> dict[str, Any]:
    """`{"llm.chat": [...]}` becomes `{"llm": {"chat": [...]}}`."""
    out: dict[str, Any] = {}
    for dotted, value in flat.items():
        cursor = out
        parts = dotted.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return out


def current(settings: Any, key: str) -> Any:
    """What the *running* application has for ``key``. For stored-vs-booted."""
    cursor: Any = settings
    for part in key.split("."):
        cursor = getattr(cursor, part, None)
        if cursor is None:
            return None
    if isinstance(cursor, list):
        return [
            item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else item
            for item in cursor
        ]
    return cursor


def normalised(settings: Any, key: str, saved: Any) -> Any:
    """``saved`` as the running application would actually hold it.

    Needed because the two sides of the stored-vs-booted comparison are not the
    same shape. A stored `[{"model": "…"}]` becomes a list of full tiers once
    pydantic fills in `max_tokens` and `temperature`, so comparing the raw
    stored value against the running one reports drift that does not exist —
    and the console's "waiting for a restart" banner never clears, which is
    exactly as untrustworthy as a banner that never appears.
    """
    section, _, field = key.partition(".")
    current_section = getattr(settings, section, None)
    if current_section is None or not hasattr(current_section, "model_dump"):
        return saved
    try:
        rebuilt = type(current_section)(**{**current_section.model_dump(), field: saved})
    except (ValueError, TypeError):
        return saved  # it would not boot; let it read as drift rather than agreement
    value = getattr(rebuilt, field, saved)
    if isinstance(value, list):
        return [
            item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else item
            for item in value
        ]
    return value


def save(data_dir: Path, flat: dict[str, Any]) -> None:
    path = path_for(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written whole and renamed: a half-written overrides file is one the
    # application refuses to start with, which is a poor trade for a setting.
    temporary = path.with_suffix(".json.new")
    temporary.write_text(json.dumps(flat, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    log.info("overrides.saved", keys=sorted(flat))


def rejected(key: str) -> str | None:
    """Why ``key`` may not be set from a browser, or None if it may."""
    if key in OVERRIDABLE_KEYS:
        return None
    if any(part in key for part in ("api_key", "password", "secret", "token")):
        return "secrets are environment-only and never editable from a browser"
    if key.split(".")[0] in ("api", "data_dir", "scheduler"):
        return (
            "deployment topology comes from the environment, so that it agrees "
            "with the deploy that set it"
        )
    return "not an overridable setting"


def validate(settings: Any, flat: dict[str, Any]) -> None:
    """Raise ValueError if these overrides would not produce a valid config.

    Checked against the *running* settings' own section models rather than by
    re-reading config.yaml from disk. Re-loading looked equivalent and is not:
    it validates against whatever the file says, which is a different baseline
    from what the application is actually running, and it fails outright when
    the caller supplied its settings directly instead of from a file.
    """
    sections: dict[str, dict[str, Any]] = {}
    for key, value in flat.items():
        section, _, field = key.partition(".")
        if not field:
            raise ValueError(f"{key}: only sectioned settings are overridable")
        sections.setdefault(section, {})[field] = value

    for section, patch in sections.items():
        current = getattr(settings, section, None)
        if current is None or not hasattr(current, "model_dump"):
            raise ValueError(f"{section}: not a settings section")
        # The section's own pydantic model does the checking, so a console
        # write is rejected by exactly the rules a start-up would apply.
        type(current)(**{**current.model_dump(), **patch})
