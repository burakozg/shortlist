"""Polite, cached fetching. The layer between `net.py` and everything else.

`net.py` decides whether a URL is *safe* to fetch. This decides whether it is
*acceptable* to fetch it right now, and what to do when a site says no — which
is a question about the database (what did we last see from this domain?) and
about time, neither of which belongs in a stateless guard.

**Being blocked is the expected case, not the exception.** `elgiganten.se`
answered HTTP 429 to a plain fetch while this was being planned;
`webhallen.com`'s robots.txt allows product pages. So a refusal is recorded on
the source, degrades that one fact to whatever the search snippet said, and
never fails the work that asked for it.

Three rules, all of them about not being a nuisance:

* robots.txt is honoured, cached for a day. A `Disallow` means *use the
  snippet*, not *fail* — we simply do not have that page.
* One request per domain per `fetch.per_domain_interval_s`, and a global
  concurrency cap.
* Consecutive 403/429/503 put a domain on a doubling cooldown. After a few, the
  caller is told the domain is blocked so it can prefer a different retailer
  rather than keep knocking.

The user-agent is honest and says what this is. A site that blocks it gets the
snippet path; it does not get lied to.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import timedelta
from types import TracebackType
from urllib.robotparser import RobotFileParser

import httpx

from .. import net
from ..config import Settings
from ..decide.staleness import age_hours
from ..logging_setup import get_logger
from ..utils import content_hash, iso_now, parse_iso, utcnow
from . import cache, extract, trust

log = get_logger(__name__)

#: Statuses that mean "you are being refused", as opposed to "that page is gone".
#: A 404 is information about a URL; these are information about *us*.
BLOCKING_STATUS = frozenset({401, 403, 429, 503})


@dataclass(frozen=True, slots=True)
class Fetched:
    url: str
    final_url: str
    status: int | None
    text: str
    jsonld: list[object] = field(default_factory=list)
    title: str = ""
    body: str = ""
    from_cache: bool = False
    #: True when we did not get the page and will not get it soon: robots said
    #: no, the domain is cooling, or it answered with a refusal.
    blocked: bool = False
    #: Human-readable reason, stored on the source so the UI can explain a gap.
    note: str = ""
    #: When the page was actually retrieved — which for a cache hit is not now.
    #: Facts extracted from it inherit this, so staleness reflects the page's
    #: age rather than the moment somebody happened to read it.
    fetched_at: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.text) and not self.blocked


class Fetcher:
    """Owns the client, the rate limits and the domain state for one process."""

    def __init__(self, settings: Settings, conn: sqlite3.Connection) -> None:
        self._cfg = settings
        self._conn = conn
        self._client: httpx.AsyncClient | None = None
        self._gate = asyncio.Semaphore(settings.fetch.global_concurrency)
        # Monotonic and in memory. `domain_state.last_request_at` is persisted
        # too, but only for the admin page: it has second resolution, which is
        # too coarse to pace a two-second interval against.
        self._last_request: dict[str, float] = {}
        self._domain_locks: dict[str, asyncio.Lock] = {}

    async def __aenter__(self) -> Fetcher:
        self._client = net.build_client(
            timeout=self._cfg.fetch.timeout_s, user_agent=self._cfg.fetch.user_agent
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- domain bookkeeping ---------------------------------------------------

    def _state(self, domain: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self._conn.execute(
            "SELECT * FROM domain_state WHERE domain = ?", (domain,)
        ).fetchone()
        return row

    def _blocked_until(self, domain: str) -> str | None:
        row = self._state(domain)
        if row is None or not row["blocked_until"]:
            return None
        until = parse_iso(row["blocked_until"])
        return row["blocked_until"] if until and until > utcnow() else None

    def _record_failure(self, domain: str, status: int | None, retry_after: str | None) -> None:
        row = self._state(domain)
        failures = int(row["consecutive_failures"]) + 1 if row else 1
        # 2, 4, 8, 16 … minutes, capped. A site that is refusing does not want
        # to be asked again in a second, and asking anyway is how a soft block
        # becomes a hard one.
        minutes = float(min(2**failures, self._cfg.fetch.max_cooldown_minutes))
        if retry_after and retry_after.isdigit():
            # The server said how long. Believe it when it asks for longer.
            minutes = max(minutes, int(retry_after) / 60)
        until = (utcnow() + timedelta(minutes=minutes)).isoformat(timespec="seconds")
        self._conn.execute(
            "INSERT INTO domain_state (domain, consecutive_failures, blocked_until, last_status) "
            "VALUES (?,?,?,?) ON CONFLICT(domain) DO UPDATE SET "
            "  consecutive_failures=excluded.consecutive_failures, "
            "  blocked_until=excluded.blocked_until, last_status=excluded.last_status",
            (domain, failures, until, status),
        )
        log.warning(
            "fetch.domain_cooling",
            domain=domain,
            status=status,
            failures=failures,
            minutes=minutes,
        )

    def _record_success(self, domain: str, status: int | None) -> None:
        self._conn.execute(
            "INSERT INTO domain_state (domain, consecutive_failures, blocked_until, "
            "last_status, last_request_at) VALUES (?, 0, NULL, ?, ?) "
            "ON CONFLICT(domain) DO UPDATE SET consecutive_failures = 0, blocked_until = NULL, "
            "  last_status = excluded.last_status, last_request_at = excluded.last_request_at",
            (domain, status, iso_now()),
        )

    def is_blocked(self, url: str) -> bool:
        """Whether the caller should prefer a different source for this fact."""
        return self._blocked_until(net.registrable_domain(url)) is not None

    # -- robots ---------------------------------------------------------------

    async def _robots_allows(self, url: str) -> bool:
        if not self._cfg.fetch.respect_robots:
            return True
        domain = net.registrable_domain(url)
        row = self._state(domain)
        body = row["robots"] if row else None
        if row is None or age_hours(row["robots_fetched_at"]) > self._cfg.fetch.robots_ttl_hours:
            body = await self._fetch_robots(url)
            self._conn.execute(
                "INSERT INTO domain_state (domain, robots, robots_fetched_at) VALUES (?,?,?) "
                "ON CONFLICT(domain) DO UPDATE SET robots = excluded.robots, "
                "  robots_fetched_at = excluded.robots_fetched_at",
                (domain, body, iso_now()),
            )
        if not body:
            # No robots.txt, or we could not read it. The convention is that
            # absence means allowed, and inventing a prohibition would make an
            # unreachable file indistinguishable from a refusal.
            return True
        parser = RobotFileParser()
        parser.parse(body.splitlines())
        return bool(parser.can_fetch(self._cfg.fetch.user_agent, url))

    async def _fetch_robots(self, url: str) -> str:
        assert self._client is not None
        parsed = httpx.URL(url)
        robots_url = str(parsed.copy_with(path="/robots.txt", query=None, fragment=None))
        try:
            result = await net.fetch_text(self._client, robots_url, max_bytes=200_000)
        except (net.UrlRejected, net.DownloadTooLarge, httpx.HTTPError):
            return ""
        return result.body if result.status == 200 else ""

    # -- pacing ---------------------------------------------------------------

    async def _wait_turn(self, domain: str) -> None:
        lock = self._domain_locks.setdefault(domain, asyncio.Lock())
        async with lock:
            interval = self._cfg.fetch.per_domain_interval_s
            last = self._last_request.get(domain)
            if last is not None:
                delay = interval - (time.monotonic() - last)
                if delay > 0:
                    await asyncio.sleep(delay)
            self._last_request[domain] = time.monotonic()

    # -- the fetch ------------------------------------------------------------

    async def fetch(self, url: str, *, role: str = "unknown", force: bool = False) -> Fetched:
        """Get ``url``, from the cache when possible. Never raises for a site's
        behaviour — only a programming error gets out of here."""
        assert self._client is not None, "use Fetcher as an async context manager"
        domain = net.registrable_domain(url) or url

        cached = cache.get(self._conn, url, role=role, ttl_hours=self._cfg.fetch.page_ttl_hours)
        if cached and cached.fresh and not force:
            return Fetched(
                url=url,
                final_url=cached.final_url or url,
                status=cached.status,
                text=cached.text,
                jsonld=cached.jsonld,
                body=cached.body,
                from_cache=True,
                fetched_at=cached.fetched_at,
            )

        if not trust.is_fetchable(url, self._cfg.trust):
            return self._refused(url, cached, "aggregator — read as a search result, not fetched")

        blocked_until = self._blocked_until(domain)
        if blocked_until:
            return self._refused(url, cached, f"{domain} is cooling until {blocked_until}")

        if not await self._robots_allows(url):
            return self._refused(url, cached, f"{domain}/robots.txt disallows this path")

        headers: dict[str, str] = {}
        if cached and cached.etag:
            headers["If-None-Match"] = cached.etag
        elif cached and cached.last_modified:
            headers["If-Modified-Since"] = cached.last_modified

        async with self._gate:
            await self._wait_turn(domain)
            try:
                result = await net.fetch_text(
                    self._client,
                    url,
                    max_bytes=self._cfg.fetch.max_page_bytes,
                    headers=headers,
                )
            except net.UrlRejected as exc:
                return self._refused(url, cached, f"refused: {exc}")
            except net.DownloadTooLarge as exc:
                return self._refused(url, cached, f"too large: {exc}")
            except httpx.HTTPError as exc:
                self._record_failure(domain, None, None)
                return self._refused(url, cached, f"unreachable: {type(exc).__name__}")

        if result.status == 304 and cached:
            cache.touch(self._conn, url)
            self._record_success(domain, 304)
            log.debug("fetch.revalidated", url=url)
            return Fetched(
                url=url,
                final_url=cached.final_url or url,
                status=200,
                text=cached.text,
                jsonld=cached.jsonld,
                body=cached.body,
                from_cache=True,
                fetched_at=iso_now(),
            )

        if result.status in BLOCKING_STATUS:
            self._record_failure(domain, result.status, result.retry_after)
            return self._refused(url, cached, f"{domain} answered HTTP {result.status}")

        if result.status >= 400:
            # A 404 is about the URL, not about us: no cooldown, and no reason
            # to stop asking this domain other things.
            self._record_success(domain, result.status)
            return self._refused(url, cached, f"HTTP {result.status}")

        blocks = extract.json_ld_blocks(result.body)
        text = extract.readable_text(result.body)
        cache.put(
            self._conn,
            url,
            role=role,
            final_url=result.final_url,
            status=result.status,
            content_type=result.content_type,
            body=result.body,
            text=text,
            jsonld=blocks,
            etag=result.etag,
            last_modified=result.last_modified,
        )
        self._record_success(domain, result.status)

        # A 200 is not the same as a page. Client-rendered sites answer with a
        # shell — webhallen.com sends 80 KB of JavaScript, a <div id="app"> and
        # 44 characters of text — and treating that as a successful fetch is the
        # worst available outcome, because it fails silently. The body is still
        # cached (no reason to ask again soon), but the caller is told.
        if len(text) < self._cfg.fetch.min_useful_chars and not extract.find_product(blocks):
            log.info("fetch.thin", url=url, chars=len(text), bytes=len(result.body))
            return Fetched(
                url=url,
                final_url=result.final_url,
                status=result.status,
                text="",
                jsonld=blocks,
                title=extract.title_of(result.body),
                body=result.body,
                blocked=True,
                note=(
                    f"{domain} rendered nothing server-side "
                    f"({len(text)} characters in {len(result.body):,} bytes) — "
                    "the page is built in the browser, so there is nothing here to read"
                ),
                fetched_at=iso_now(),
            )

        log.info("fetch.ok", url=url, status=result.status, bytes=len(result.body), role=role)
        return Fetched(
            url=url,
            final_url=result.final_url,
            status=result.status,
            text=text,
            jsonld=blocks,
            title=extract.title_of(result.body),
            body=result.body,
            fetched_at=iso_now(),
        )

    def _refused(self, url: str, cached: cache.CachedPage | None, note: str) -> Fetched:
        """Blocked, but not empty-handed if we have seen the page before.

        A stale body beats nothing: it is what we actually observed, it carries
        its own timestamp, and the staleness machinery already knows how to
        discount it.
        """
        log.info("fetch.blocked", url=url, note=note, had_cache=cached is not None)
        return Fetched(
            url=url,
            final_url=cached.final_url or url if cached else url,
            status=cached.status if cached else None,
            text=cached.text if cached else "",
            jsonld=cached.jsonld if cached else [],
            body=cached.body if cached else "",
            from_cache=cached is not None,
            blocked=True,
            note=note,
            fetched_at=cached.fetched_at if cached else None,
        )

    # -- provenance -----------------------------------------------------------

    def record_source(
        self,
        did: str,
        result: Fetched,
        *,
        role: str = "unknown",
        brand: str = "",
        snippet: str = "",
        title: str = "",
    ) -> int:
        """Write (or update) the `sources` row this fetch corresponds to.

        Every fact points at one of these. A blocked fetch still gets a row —
        with its note and whatever snippet we had — because "we tried and were
        refused" is provenance too, and the cell that falls back to the snippet
        has to be able to say where the snippet came from.
        """
        tier = trust.tier_of(result.url, self._cfg.trust, brand=brand)
        self._conn.execute(
            "INSERT INTO sources (decision_id, url, final_url, domain, title, role, trust_tier, "
            "http_status, fetched_at, content_hash, snippet, blocked, note, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(decision_id, url) DO UPDATE SET "
            "  final_url=excluded.final_url, title=excluded.title, role=excluded.role, "
            "  trust_tier=excluded.trust_tier, http_status=excluded.http_status, "
            "  fetched_at=excluded.fetched_at, content_hash=excluded.content_hash, "
            "  snippet=CASE WHEN excluded.snippet != '' THEN excluded.snippet "
            "               ELSE sources.snippet END, "
            "  blocked=excluded.blocked, note=excluded.note",
            (
                did,
                result.url,
                result.final_url,
                net.registrable_domain(result.url),
                title or result.title,
                role,
                trust.tier_number(tier),
                result.status,
                iso_now() if not result.blocked else None,
                content_hash(result.body) if result.body else None,
                snippet,
                1 if result.blocked else 0,
                result.note,
                iso_now(),
            ),
        )
        row = self._conn.execute(
            "SELECT id FROM sources WHERE decision_id = ? AND url = ?", (did, result.url)
        ).fetchone()
        return int(row["id"])

    def record_snippet_source(
        self, did: str, *, url: str, title: str, snippet: str, brand: str = ""
    ) -> int:
        """A source we never fetched: a search engine's extract of a page.

        Its own method rather than a flag on `record_source`, because the two
        describe different things. That one records an attempt to read a page
        and how it went; this records that a third party summarised a page for
        us and we used their summary. `fetched_at` stays NULL — nothing was
        fetched — and the role says `search_result`, which is what makes a cell
        filled this way visibly weaker in the UI.
        """
        tier = trust.tier_of(url, self._cfg.trust, brand=brand)
        self._conn.execute(
            "INSERT INTO sources (decision_id, url, final_url, domain, title, role, trust_tier, "
            "http_status, fetched_at, snippet, blocked, note, created_at) "
            "VALUES (?,?,NULL,?,?, 'search_result', ?, NULL, NULL, ?, 0, ?, ?) "
            "ON CONFLICT(decision_id, url) DO UPDATE SET "
            "  title=CASE WHEN excluded.title != '' THEN excluded.title ELSE sources.title END, "
            "  snippet=CASE WHEN excluded.snippet != '' THEN excluded.snippet "
            "               ELSE sources.snippet END, "
            "  note=excluded.note",
            (
                did,
                url,
                net.registrable_domain(url),
                title,
                trust.tier_number(tier),
                snippet,
                "read from a search extract; the page itself was not fetched",
                iso_now(),
            ),
        )
        row = self._conn.execute(
            "SELECT id FROM sources WHERE decision_id = ? AND url = ?", (did, url)
        ).fetchone()
        return int(row["id"])
