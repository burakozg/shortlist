"""Small shared helpers with no dependencies on the rest of the package."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import UTC, datetime

#: Characters that survive slugification, after accent folding.
_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


def utcnow() -> datetime:
    return datetime.now(UTC)


def today() -> str:
    """Today as `YYYY-MM-DD`, for prompts that must not guess the year."""
    return datetime.now(UTC).strftime("%Y-%m-%d")


def iso_now() -> str:
    """The single timestamp format written to the database.

    Seconds resolution with an explicit offset. Every `*_at` column stores this,
    so ordering is lexicographic and comparisons never need parsing.
    """
    return utcnow().isoformat(timespec="seconds")


def parse_iso(value: str | None) -> datetime | None:
    """Parse a stored timestamp, or None when it is absent or unreadable.

    Returns None rather than raising: a malformed timestamp in one row must
    render as "unknown age", not take down the page that lists it.
    """
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def slugify(value: str, *, max_length: int = 60) -> str:
    """A lowercase ASCII slug. Accents fold rather than vanish.

    ``Sennheiser Momentum 4 Trådlös`` becomes ``sennheiser-momentum-4-tradlos``
    — dropping non-ASCII instead would give ``tradls``, which is a different
    word and a worse identity key.
    """
    folded = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return _SLUG_STRIP.sub("-", folded.lower()).strip("-")[:max_length].strip("-")


def short_hash(value: str, *, length: int = 8) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def decision_id(title: str) -> str:
    """A stable, readable, URL-safe id.

    Slug plus a hash of the title, because two decisions about headphones a year
    apart should not collide, and a bare counter makes URLs meaningless.
    """
    slug = slugify(title, max_length=40) or "decision"
    return f"{slug}-{short_hash(title + iso_now())}"


def content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
