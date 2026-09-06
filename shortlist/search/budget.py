"""The credit ledger.

Every call is written down, including the free ones. A cap computed from a
counter somebody remembered to increment is an estimate; a cap computed from
rows is a fact, and this one has to be a fact because overspending it costs
money and under-spending it costs answers.

Cached calls are recorded with `credits = 0` on purpose. They are the reason the
bill stays small, and a ledger that only showed the expensive calls would hide
how well the cache is working.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ..utils import iso_now, utcnow


def month_key() -> str:
    """The grouping key for the monthly cap. UTC, so it does not move twice a year."""
    return utcnow().strftime("%Y-%m")


def record(
    conn: sqlite3.Connection,
    *,
    provider: str,
    query: str,
    credits: int,
    results: int,
    cached: bool,
    decision_id: str | None = None,
    turn_id: int | None = None,
    error: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO search_calls (provider, query, decision_id, turn_id, credits, results, "
        "cached, month, error, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            provider,
            query,
            decision_id,
            turn_id,
            credits,
            results,
            1 if cached else 0,
            month_key(),
            error,
            iso_now(),
        ),
    )


def spent_this_month(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT COALESCE(SUM(credits), 0) AS n FROM search_calls WHERE month = ?", (month_key(),)
    ).fetchone()
    return int(row["n"])


def spent_in_turn(conn: sqlite3.Connection, turn_id: int) -> int:
    row = conn.execute(
        "SELECT COALESCE(SUM(credits), 0) AS n FROM search_calls WHERE turn_id = ?", (turn_id,)
    ).fetchone()
    return int(row["n"])


def summary(conn: sqlite3.Connection, cap: int) -> dict[str, Any]:
    """What the admin page shows, and what /healthz reports."""
    row = conn.execute(
        "SELECT COALESCE(SUM(credits), 0) AS spent, COUNT(*) AS calls, "
        "       COALESCE(SUM(cached), 0) AS from_cache "
        "FROM search_calls WHERE month = ?",
        (month_key(),),
    ).fetchone()
    spent = int(row["spent"])
    calls = int(row["calls"])
    return {
        "month": month_key(),
        "spent": spent,
        "cap": cap,
        "remaining": max(0, cap - spent),
        "calls": calls,
        "served_from_cache": int(row["from_cache"]),
        # The number worth watching: it is what keeps a decision inside its
        # budget when the conversation circles back to a candidate.
        "cache_hit_rate": round(int(row["from_cache"]) / calls, 3) if calls else 0.0,
    }
