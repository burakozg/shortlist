"""How old a fact is, and how loudly to say so.

Ported from `homelab/status/render.py`, which exists because the failure mode of
a dashboard is not being wrong — it is being old and looking current. The same
applies with more force here: a price is a number that was true at a moment, and
rendering one without its age invites a decision based on last month's discount.

The tone this returns feeds two places. The UI mutes and badges by it, and
`decide.scoring` folds `stale` into a cell's certainty — so an old value quietly
carries less weight in the ranking instead of counting as fresh evidence.
"""

from __future__ import annotations

from typing import Final, Literal

from ..utils import parse_iso, utcnow

Tone = Literal["fresh", "aging", "stale", "never"]

#: Hours past which a fact of each kind is drawn as stale rather than reported.
#: A price moves daily; a datasheet does not move at all.
STALE_HOURS: Final[dict[str, int]] = {
    "price": 24,
    "availability": 24,
    "spec": 24 * 180,
    "judgement": 24 * 90,
}

#: Fraction of the threshold at which a fact starts being flagged as aging.
AGING_AT: Final = 0.5


def age_hours(iso: str | None) -> float:
    """Hours since ``iso``, or infinity when it never happened or is unreadable.

    Infinity rather than an exception or a zero: an unparseable timestamp means
    "we do not know when this was true", which is the same practical situation
    as "never", and definitely not "just now".
    """
    parsed = parse_iso(iso)
    if parsed is None:
        return float("inf")
    return (utcnow() - parsed).total_seconds() / 3600


def tone(iso: str | None, kind: str = "spec", *, stale_hours: dict[str, int] | None = None) -> Tone:
    hours = age_hours(iso)
    if hours == float("inf"):
        return "never"
    threshold = (stale_hours or STALE_HOURS).get(kind, STALE_HOURS["spec"])
    if hours >= threshold:
        return "stale"
    if hours >= threshold * AGING_AT:
        return "aging"
    return "fresh"


def is_stale(
    iso: str | None, kind: str = "spec", *, stale_hours: dict[str, int] | None = None
) -> bool:
    """Whether this fact should be discounted in the ranking.

    `never` counts as stale: a value with no timestamp has no claim to being
    current, and treating it as fresh is exactly the error this module exists to
    prevent.
    """
    return tone(iso, kind, stale_hours=stale_hours) in ("stale", "never")


def humanize(iso: str | None) -> str:
    """'3 h sedan' / '9 d sedan'. Swedish, because the prices are."""
    hours = age_hours(iso)
    if hours == float("inf"):
        return "aldrig kontrollerat"
    if hours < 1:
        minutes = max(1, int(hours * 60))
        return f"{minutes} min sedan"
    if hours < 48:
        return f"{int(hours)} h sedan"
    days = int(hours / 24)
    if days < 60:
        return f"{days} d sedan"
    return f"{days // 30} mån sedan"
