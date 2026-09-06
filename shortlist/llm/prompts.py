"""Versioned prompts as files, rendered with Jinja2.

A prompt lives at `prompts/<name>_v<N>.md`, split on `## SYSTEM` and `## USER`.
The version is **bumped by adding a file, never by editing one in place**: the
version string is recorded with every call, so a stored spec sheet can be traced
to the exact instructions that produced it. Editing `_v1` after it has run makes
that record a lie.

`StrictUndefined` is deliberate: a template variable nobody passed raises,
rather than rendering an empty string. A prompt silently missing the user's
brief still produces confident, plausible output — which is the worst failure
mode available here.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, StrictUndefined

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"

_SECTION = re.compile(r"^##\s+(SYSTEM|USER)\s*$", re.MULTILINE)

_env = Environment(undefined=StrictUndefined, autoescape=False, trim_blocks=True)  # noqa: S701


class PromptError(Exception):
    """A prompt file is missing or malformed. A startup-class problem."""


@lru_cache(maxsize=64)
def _load(name: str, version: int) -> tuple[str, str]:
    path = PROMPT_DIR / f"{name}_v{version}.md"
    if not path.is_file():
        raise PromptError(f"no prompt file at {path}")
    text = path.read_text(encoding="utf-8")
    parts = _SECTION.split(text)
    # split() gives [preamble, 'SYSTEM', body, 'USER', body]
    sections: dict[str, str] = {}
    for label, body in zip(parts[1::2], parts[2::2], strict=True):
        sections[label] = body.strip()
    if "SYSTEM" not in sections or "USER" not in sections:
        raise PromptError(f"{path} needs both a '## SYSTEM' and a '## USER' section")
    return sections["SYSTEM"], sections["USER"]


def render(name: str, version: int, **context: Any) -> tuple[str, str, str]:
    """Return (system, user, version_string) for ``name`` at ``version``."""
    system_template, user_template = _load(name, version)
    system = _env.from_string(system_template).render(**context)
    user = _env.from_string(user_template).render(**context)
    return system, user, f"{name}_v{version}"


def format_profile(prefs: list[dict[str, Any]]) -> str:
    """The standing profile as prompt text.

    A near-port of podcast-digest's `format_interest_profile`, and the single
    mechanism that keeps this application category-agnostic at the model
    boundary: what the user cares about is *data rendered into the prompt*, never
    a branch in the code.
    """
    active = [p for p in prefs if p.get("active", 1)]
    if not active:
        return "(nothing recorded yet)"
    lines = []
    for pref in sorted(active, key=lambda p: -int(p["weight"])):
        stance = str(pref.get("stance", "neutral"))
        detail = f" — {pref['description']}" if pref.get("description") else ""
        marker = {"require": "MUST", "avoid": "MUST NOT", "like": "prefers", "dislike": "dislikes"}
        prefix = marker.get(stance, "cares about")
        lines.append(f"- weight {pref['weight']}/10 · {prefix} **{pref['label']}**{detail}")
    return "\n".join(lines)


def clear_cache() -> None:
    _load.cache_clear()
