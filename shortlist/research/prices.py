"""What something costs, where that was seen, and when.

The ladder, best first. Each rung records which one produced the number, so a
weak price is visibly weak rather than indistinguishable from a strong one:

    jsonld          0.95   schema.org/Product.offers — declared data
    microdata       0.85   the same vocabulary in HTML attributes
    og              0.75   Open Graph product tags
    search_snippet  0.40   a price read out of prose, when nothing else exists
    manual          1.00   you typed it

**No LLM rung.** The plan had one between `og` and `search_snippet`, for pages
that state a price in prose but declare nothing. It is left out on cost: a
refresh across ten open decisions is a few hundred price checks a day, and
paying for a model call on each — every day, forever — to catch the minority of
readable pages that carry no structured data is a bad trade. The sites that let
us in mostly declare their prices; the ones that do not mostly refuse the fetch
entirely, and those reach the snippet rung anyway.

**Two tables, not one.** An `offer_target` is a URL to re-check; a
`price_history` row is something observed at a moment. Collapsing them would
lose either the ability to refresh or the ability to say what a thing used to
cost, and the second is what makes "is this actually a good price" answerable.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from ..config import Settings
from ..logging_setup import get_logger
from ..net import registrable_domain
from ..utils import iso_now
from . import extract, trust
from .fetch import Fetched, Fetcher

log = get_logger(__name__)

#: How much each rung's answer is worth. Not tunable from config: these are
#: properties of the extraction method, not preferences.
CONFIDENCE: dict[str, float] = {
    "jsonld": 0.95,
    "microdata": 0.85,
    "og": 0.75,
    "llm_page": 0.60,
    "search_snippet": 0.40,
    "manual": 1.0,
}


@dataclass(frozen=True, slots=True)
class PriceObservation:
    price_min: float
    price_max: float
    currency: str
    method: str
    availability: str | None = None
    seller: str | None = None
    #: NULL rather than a guess. Swedish consumer sites quote incl. moms and
    #: some B2B sites do not; comparing the two silently is a real error, and
    #: no page states it in a way worth trusting.
    includes_vat: bool | None = None

    @property
    def confidence(self) -> float:
        return CONFIDENCE.get(self.method, 0.4)

    @property
    def is_range(self) -> bool:
        return self.price_min != self.price_max


def _from_offer(offer: extract.Offer, method: str) -> PriceObservation | None:
    low = offer.low if offer.low is not None else offer.high
    high = offer.high if offer.high is not None else offer.low
    if low is None or high is None:
        return None
    # A zero is a placeholder, not a price: several retailers emit
    # `"price": "0"` for items they are not currently selling.
    if low <= 0:
        return None
    return PriceObservation(
        price_min=min(low, high),
        price_max=max(low, high),
        currency=offer.currency,
        method=method,
        availability=offer.availability,
        seller=offer.seller,
    )


def observe_page(page: Fetched) -> PriceObservation | None:
    """Walk the ladder over one fetched page, stopping at the first answer."""
    product = extract.find_product(page.jsonld)
    if product:
        for offer in extract.offers_of(product):
            observation = _from_offer(offer, "jsonld")
            if observation:
                return observation
    if page.body:
        for reader, method in (
            (extract.microdata_offer, "microdata"),
            (extract.og_offer, "og"),
        ):
            found = reader(page.body)
            if found is not None:
                observation = _from_offer(found, method)
                if observation:
                    return observation
    return None


def observe_snippet(text: str) -> PriceObservation | None:
    """The last rung: a price out of prose. See `extract.price_in_text` for the
    two rules that keep it from confidently reading a shipping threshold."""
    offer = extract.price_in_text(text)
    return _from_offer(offer, "search_snippet") if offer else None


def record(
    conn: sqlite3.Connection,
    *,
    candidate_id: int,
    observation: PriceObservation,
    source_id: int | None = None,
    offer_target_id: int | None = None,
    retailer: str = "",
    domain: str = "",
    observed_at: str | None = None,
) -> int:
    """Append one observation. History is append-only; nothing is overwritten."""
    cursor = conn.execute(
        "INSERT INTO price_history (candidate_id, offer_target_id, source_id, retailer, domain, "
        "price_min, price_max, currency, includes_vat, availability, method, confidence, "
        "observed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            candidate_id,
            offer_target_id,
            source_id,
            retailer or observation.seller or "",
            domain,
            observation.price_min,
            observation.price_max,
            observation.currency,
            None if observation.includes_vat is None else int(observation.includes_vat),
            observation.availability,
            observation.method,
            observation.confidence,
            observed_at or iso_now(),
        ),
    )
    return int(cursor.lastrowid or 0)


def add_target(
    conn: sqlite3.Connection,
    *,
    candidate_id: int,
    url: str,
    retailer: str = "",
    added_by: str = "search",
) -> int:
    """Remember a URL worth re-checking.

    This is what makes a refresh free: it re-reads pages we already know about
    rather than searching for them again.
    """
    domain = registrable_domain(url)
    conn.execute(
        "INSERT INTO offer_targets (candidate_id, url, domain, retailer, added_by, created_at) "
        "VALUES (?,?,?,?,?,?) ON CONFLICT(candidate_id, url) DO UPDATE SET active = 1",
        (candidate_id, url, domain, retailer or domain, added_by, iso_now()),
    )
    row = conn.execute(
        "SELECT id FROM offer_targets WHERE candidate_id = ? AND url = ?", (candidate_id, url)
    ).fetchone()
    return int(row["id"])


async def read_target(
    conn: sqlite3.Connection,
    settings: Settings,
    fetcher: Fetcher,
    *,
    did: str,
    target: sqlite3.Row,
    brand: str = "",
) -> tuple[PriceObservation | None, int | None]:
    """Re-read one stored offer URL. Costs no search credits.

    Reads and records the *target's* health — when it was last checked, whether
    it is failing — but does not write the price. That goes through the change
    layer like everything else, so a price observation appears in the timeline
    and can be undone.

    A refused page falls through to whatever the search engine last extracted of
    it, which for several Swedish retailers is the only price there will ever be.
    """
    from ..search import base as search  # local: avoids a cycle at import

    url = str(target["url"])
    page = await fetcher.fetch(url, role="offer")
    observation = observe_page(page) if page.ok else None
    source_id: int | None = None

    if observation is not None:
        source_id = fetcher.record_source(did, page, role="offer", brand=brand)
        status = "ok"
    else:
        cached = search.cached_result_for(conn, url)
        if cached is not None:
            observation = observe_snippet(f"{cached.title} {cached.snippet}")
            if observation is not None:
                source_id = fetcher.record_snippet_source(
                    did, url=url, title=cached.title, snippet=cached.snippet, brand=brand
                )
        status = "ok" if observation is not None else ("blocked" if page.blocked else "gone")

    conn.execute(
        "UPDATE offer_targets SET last_checked_at = ?, last_status = ?, "
        "consecutive_failures = CASE WHEN ? = 'ok' THEN 0 ELSE consecutive_failures + 1 END "
        "WHERE id = ?",
        (iso_now(), status, status, target["id"]),
    )
    if observation is None:
        log.info("price.no_reading", url=url, status=status, note=page.note)
    else:
        log.info(
            "price.observed",
            url=url,
            price=observation.price_min,
            method=observation.method,
            candidate_id=int(target["candidate_id"]),
        )
    return observation, source_id


def offer_targets_from_results(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    candidate_id: int,
    results: list[tuple[str, str]],
    limit: int = 3,
) -> list[int]:
    """Turn search results into things to re-check.

    Only Swedish retail and comparison domains: a review site's URL is not a
    place to buy, and following everything would fill the refresh schedule with
    pages that never carry a price.
    """
    added: list[int] = []
    for _title, url in results:
        if len(added) >= limit:
            break
        tier = trust.tier_of(url, settings.trust)
        if tier not in ("retailer_se", "aggregator", "manufacturer"):
            continue
        added.append(
            add_target(
                conn,
                candidate_id=candidate_id,
                url=url,
                retailer=registrable_domain(url),
            )
        )
    return added
