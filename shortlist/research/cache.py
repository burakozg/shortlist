"""The page cache. This, not cleverness, is what keeps the credit bill small.

TTL is by *role*, because the same machinery serves things that age at wildly
different rates: an offer page is a price and moves daily, a manufacturer spec
page is a datasheet and does not move at all. A single TTL would either re-fetch
datasheets pointlessly or serve last month's price as today's.

A stale entry is kept rather than deleted, so a re-fetch can be conditional —
`If-None-Match` against a stored ETag turns most refreshes into a 304 and a few
hundred bytes.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from ..decide.staleness import age_hours
from ..utils import content_hash, iso_now

DEFAULT_TTL_HOURS: dict[str, int] = {
    "offer": 6,
    "spec": 24 * 30,
    "review": 24 * 30,
    "roundup": 24 * 7,
    "search_result": 24 * 7,
    "unknown": 24,
}


@dataclass(frozen=True, slots=True)
class CachedPage:
    url: str
    final_url: str | None
    status: int | None
    body: str
    text: str
    jsonld: list[Any]
    etag: str | None
    last_modified: str | None
    fetched_at: str
    fresh: bool


def _key(url: str) -> str:
    return content_hash(url)


def get(
    conn: sqlite3.Connection,
    url: str,
    *,
    role: str = "unknown",
    ttl_hours: dict[str, int] | None = None,
) -> CachedPage | None:
    """The cached page for ``url``, fresh or not.

    Returns stale entries too, flagged: the caller wants them for conditional
    revalidation, and a stale page is still better evidence than nothing when a
    site has started refusing us.
    """
    row = conn.execute("SELECT * FROM page_cache WHERE url_hash = ?", (_key(url),)).fetchone()
    if row is None:
        return None
    ttl = (ttl_hours or DEFAULT_TTL_HOURS).get(role, DEFAULT_TTL_HOURS["unknown"])
    try:
        blocks = json.loads(row["jsonld"] or "[]")
    except ValueError:
        blocks = []
    return CachedPage(
        url=str(row["url"]),
        final_url=row["final_url"],
        status=row["http_status"],
        body=row["body"] or "",
        text=row["text"] or "",
        jsonld=blocks,
        etag=row["etag"],
        last_modified=row["last_modified"],
        fetched_at=str(row["fetched_at"]),
        fresh=age_hours(row["fetched_at"]) < ttl,
    )


def put(
    conn: sqlite3.Connection,
    url: str,
    *,
    role: str,
    final_url: str | None,
    status: int | None,
    content_type: str | None,
    body: str,
    text: str,
    jsonld: list[Any],
    etag: str | None,
    last_modified: str | None,
    error: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO page_cache (url_hash, url, final_url, role, http_status, content_type, "
        "body, text, jsonld, etag, last_modified, bytes, error, fetched_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(url_hash) DO UPDATE SET "
        "  final_url=excluded.final_url, role=excluded.role, http_status=excluded.http_status, "
        "  content_type=excluded.content_type, body=excluded.body, text=excluded.text, "
        "  jsonld=excluded.jsonld, etag=excluded.etag, last_modified=excluded.last_modified, "
        "  bytes=excluded.bytes, error=excluded.error, fetched_at=excluded.fetched_at",
        (
            _key(url),
            url,
            final_url,
            role,
            status,
            content_type,
            body,
            text,
            json.dumps(jsonld),
            etag,
            last_modified,
            len(body.encode("utf-8")),
            error,
            iso_now(),
        ),
    )


def touch(conn: sqlite3.Connection, url: str) -> None:
    """Mark a cached page as revalidated without rewriting its body.

    What a 304 means: the content is unchanged, so only its age resets.
    """
    conn.execute("UPDATE page_cache SET fetched_at = ? WHERE url_hash = ?", (iso_now(), _key(url)))


def sweep(conn: sqlite3.Connection, *, ttl_hours: dict[str, int] | None = None) -> int:
    """Drop entries well past their TTL. Returns how many went.

    Deliberately lenient — ten times the TTL — because a stale body is the
    fallback when a site starts blocking us, and throwing it away the moment it
    expires would trade a small disk saving for the only evidence left.
    """
    ttls = ttl_hours or DEFAULT_TTL_HOURS
    removed = 0
    for row in conn.execute("SELECT url_hash, role, fetched_at FROM page_cache").fetchall():
        limit = ttls.get(str(row["role"]), DEFAULT_TTL_HOURS["unknown"]) * 10
        if age_hours(row["fetched_at"]) > limit:
            conn.execute("DELETE FROM page_cache WHERE url_hash = ?", (row["url_hash"],))
            removed += 1
    return removed
