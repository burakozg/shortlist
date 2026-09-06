"""Web search behind one interface, with a ledger.

The provider layer is ported from `vault_ask/web.py`, including the two things
that make it work: a `PROVIDER_KEYS` map so the runtime and the admin console
can never disagree about whether a provider is usable, and dispatch resolved at
call time rather than bound at import — a module-level dict captures the
function objects once, so replacing one for a test would leave the table
pointing at the original and the substitution would be silently ineffective.

What is new here is the **ledger**. vault-ask spends a credit per question and
counts nothing; this app has a monthly cap that has to be a fact rather than an
estimate, so every call — including the ones served from cache, which cost
nothing — is written down.

Never raises. A dead provider degrades a turn to "I could not search", which the
model then says out loud, rather than failing the conversation.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass

import httpx

from ..config import PROVIDER_ENV, Settings
from ..logging_setup import get_logger
from ..utils import content_hash, iso_now, utcnow
from . import budget

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class WebResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    results: list[WebResult]
    credits: int
    cached: bool
    #: Set when nothing was searched, and why. The model is told this verbatim
    #: so it can explain the limit instead of inventing an answer.
    refusal: str = ""


def _search_tavily(cfg: Settings, query: str, limit: int) -> list[WebResult]:
    """Built for retrieval rather than for humans: returns cleaned extracts.

    `search_depth: "basic"` only. `advanced` costs two credits for a better
    extract, and at 1000 free credits a month the halving is not worth it.
    """
    response = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {cfg.provider_key('tavily')}"},
        json={
            "query": query,
            "max_results": limit,
            "search_depth": "basic",
            "country": cfg.search.country,
        },
        timeout=cfg.search.timeout_s,
    )
    response.raise_for_status()
    return [
        WebResult(
            title=str(row.get("title") or "").strip(),
            url=str(row.get("url") or "").strip(),
            snippet=str(row.get("content") or "").strip(),
        )
        for row in response.json().get("results", [])
        if row.get("url")
    ]


def _search_brave(cfg: Settings, query: str, limit: int) -> list[WebResult]:
    """An independent index rather than a Google/Bing reseller.

    Second, not first: Brave retired its free tier in February 2026, so a new
    account needs a card before it returns anything.
    """
    response = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": cfg.provider_key("brave") or "",
        },
        params={"q": query, "count": limit, "country": "SE"},
        timeout=cfg.search.timeout_s,
    )
    response.raise_for_status()
    rows = (response.json().get("web") or {}).get("results", [])
    return [
        WebResult(
            title=str(row.get("title") or "").strip(),
            url=str(row.get("url") or "").strip(),
            snippet=str(row.get("description") or "").strip(),
        )
        for row in rows
        if row.get("url")
    ]


def _provider_impl(provider: str) -> Callable[[Settings, str, int], list[WebResult]] | None:
    """Resolve the implementation at call time, not at import time.

    A module-level dict would capture the function objects once, so replacing
    one — a test double, a future runtime swap — would leave the dispatch table
    pointing at the original and the substitution silently ineffective.
    """
    return {"tavily": _search_tavily, "brave": _search_brave}.get(provider)


def _cache_key(provider: str, query: str, limit: int, country: str) -> str:
    return content_hash(f"{provider}|{query.strip().lower()}|{limit}|{country}")


def _from_cache(conn: sqlite3.Connection, key: str, ttl_hours: int) -> list[WebResult] | None:
    row = conn.execute("SELECT * FROM search_cache WHERE query_hash = ?", (key,)).fetchone()
    if row is None:
        return None
    from ..decide.staleness import age_hours  # local: avoids a cycle at import

    if age_hours(row["fetched_at"]) > ttl_hours:
        return None
    return [WebResult(**item) for item in json.loads(row["results"])]


async def search(
    conn: sqlite3.Connection,
    cfg: Settings,
    query: str,
    *,
    decision_id: str | None = None,
    turn_id: int | None = None,
    turn_spent: int = 0,
    max_results: int | None = None,
) -> SearchOutcome:
    """Search, or explain why not. Never raises.

    Both caps are enforced *before* the call, and a refusal is returned to the
    caller as text rather than as an exception — the model is expected to relay
    it, which is the only way a limit becomes visible to the person who set it.
    """
    if not cfg.search.enabled:
        return SearchOutcome([], 0, False, refusal="web search is switched off in config")

    provider = cfg.search.provider
    impl = _provider_impl(provider)
    if impl is None or not cfg.provider_available(provider):
        env = PROVIDER_ENV.get(provider, "its API key")
        return SearchOutcome(
            [], 0, False, refusal=f"no usable search provider — set {env} to enable it"
        )

    limit = max_results or cfg.search.max_results
    key = _cache_key(provider, query, limit, cfg.search.country)
    cached = _from_cache(conn, key, cfg.search.cache_ttl_hours)
    if cached is not None:
        budget.record(
            conn,
            provider=provider,
            query=query,
            credits=0,
            results=len(cached),
            cached=True,
            decision_id=decision_id,
            turn_id=turn_id,
        )
        return SearchOutcome(cached, 0, True)

    if turn_spent >= cfg.search.max_credits_per_turn:
        return SearchOutcome(
            [],
            0,
            False,
            refusal=(
                f"this turn has already used its {cfg.search.max_credits_per_turn} searches — "
                "answer with what you have, or ask me to keep going"
            ),
        )
    used = budget.spent_this_month(conn)
    if used >= cfg.search.monthly_credit_cap:
        return SearchOutcome(
            [],
            0,
            False,
            refusal=(
                f"the monthly search budget is spent ({used}/{cfg.search.monthly_credit_cap}) — "
                "it resets on the first, or raise search.monthly_credit_cap"
            ),
        )

    try:
        results = await asyncio.wait_for(
            asyncio.to_thread(impl, cfg, query, limit), timeout=cfg.search.timeout_s
        )
    except TimeoutError:
        budget.record(
            conn,
            provider=provider,
            query=query,
            credits=1,
            results=0,
            cached=False,
            decision_id=decision_id,
            turn_id=turn_id,
            error="timeout",
        )
        return SearchOutcome([], 1, False, refusal=f"{provider} did not answer in time")
    except Exception as exc:
        log.warning("search.failed", provider=provider, query=query, exc_info=True)
        budget.record(
            conn,
            provider=provider,
            query=query,
            credits=1,
            results=0,
            cached=False,
            decision_id=decision_id,
            turn_id=turn_id,
            error=type(exc).__name__,
        )
        return SearchOutcome([], 1, False, refusal=f"{provider} failed: {type(exc).__name__}")

    # Recorded *first*, before anything else can fail. The credit is spent the
    # moment the provider answers, so any bookkeeping between that and the
    # ledger write is a chance to spend money without counting it — which is
    # exactly what happened here: a crash in the cache write below lost nine
    # charged searches out of eleven, and the cap silently stopped being a fact.
    budget.record(
        conn,
        provider=provider,
        query=query,
        credits=1,
        results=len(results),
        cached=False,
        decision_id=decision_id,
        turn_id=turn_id,
    )
    conn.execute(
        "INSERT INTO search_cache (query_hash, provider, query, params, results, fetched_at) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(query_hash) DO UPDATE SET "
        "  results = excluded.results, fetched_at = excluded.fetched_at",
        (
            key,
            provider,
            query,
            json.dumps({"limit": limit, "country": cfg.search.country}),
            # asdict, not __dict__: WebResult is slots=True and so has no
            # instance dict at all. Every *successful* search crashed on this
            # line, and no test caught it because none of them had a real key.
            json.dumps([asdict(r) for r in results]),
            iso_now(),
        ),
    )
    log.info("search.ok", provider=provider, query=query, results=len(results))
    return SearchOutcome(results, 1, False)


def cached_result_for(conn: sqlite3.Connection, url: str) -> WebResult | None:
    """The search result we ourselves recorded for ``url``, if any.

    The extract used as evidence must come from here rather than from anything
    the model hands over. Otherwise "the search extract says 40 hours" becomes
    something it can simply assert, and the quote check — which compares against
    exactly this text — would be checking a claim against itself.

    Newest first: a query run later saw a fresher page.
    """
    target = url.rstrip("/")
    for row in conn.execute("SELECT results FROM search_cache ORDER BY fetched_at DESC"):
        for item in json.loads(row["results"]):
            if str(item.get("url", "")).rstrip("/") == target:
                return WebResult(**item)
    return None


def month_key() -> str:
    return utcnow().strftime("%Y-%m")
