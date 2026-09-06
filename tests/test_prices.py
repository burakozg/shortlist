"""Prices: the extraction ladder, history, staleness, and the refresh.

The theme is that a price is a number that was true at a moment. Most of these
tests are about the app saying which moment, and about it refusing to pretend an
old number is a current one.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from datetime import timedelta

import httpx
import pytest
import respx

from shortlist import changes, net, store
from shortlist.config import Settings
from shortlist.research import extract, prices, refresh
from shortlist.research.fetch import Fetcher
from shortlist.utils import utcnow
from tests.helpers import product_page


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(net, "_resolve", fake_resolve)


@pytest.fixture
async def fetcher(settings: Settings, conn: sqlite3.Connection) -> AsyncIterator[Fetcher]:
    settings.fetch.per_domain_interval_s = 0
    settings.trust.retailer_se = ["komplett.se", "elgiganten.se"]
    async with Fetcher(settings, conn) as instance:
        yield instance


@pytest.fixture
def decision(conn: sqlite3.Connection) -> str:
    with conn:
        did = store.create_decision(conn, title="Headphones", brief="under 3000 kr")
    changes.user_edit(
        conn,
        did,
        kind="set_criterion",
        payload={
            "key": "price",
            "label": "Price",
            "weight": 8,
            "kind": "price",
            "attribute_key": None,
            "direction": "lower_better",
        },
    )
    changes.user_edit(
        conn, did, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    return did


def candidate(conn: sqlite3.Connection, did: str) -> int:
    return int(store.list_candidates(conn, did)[0]["id"])


def ago(hours: float) -> str:
    return (utcnow() - timedelta(hours=hours)).isoformat(timespec="seconds")


# ── the ladder ───────────────────────────────────────────────────────────────


def test_json_ld_is_the_top_rung() -> None:
    page = type(
        "P",
        (),
        {"jsonld": extract.json_ld_blocks(product_page(price=3490)), "body": product_page()},
    )()
    observation = prices.observe_page(page)  # type: ignore[arg-type]
    assert observation is not None
    assert observation.price_min == 3490.0
    assert observation.method == "jsonld"
    assert observation.confidence == 0.95
    assert observation.availability == "InStock"
    assert observation.includes_vat is None, "never guessed"


def test_microdata_is_read_when_there_is_no_json_ld() -> None:
    html = """<div itemscope itemtype="https://schema.org/Product">
      <span itemprop="price" content="2990">2 990 kr</span>
      <meta itemprop="priceCurrency" content="SEK">
      <link itemprop="availability" href="https://schema.org/InStock">
    </div>"""
    page = type("P", (), {"jsonld": [], "body": html})()
    observation = prices.observe_page(page)  # type: ignore[arg-type]
    assert observation is not None
    assert (observation.price_min, observation.method) == (2990.0, "microdata")
    assert observation.availability == "InStock"


def test_open_graph_is_the_last_declared_rung() -> None:
    html = (
        '<meta property="product:price:amount" content="1495"><meta '
        'property="product:price:currency" content="SEK">'
    )
    page = type("P", (), {"jsonld": [], "body": html})()
    observation = prices.observe_page(page)  # type: ignore[arg-type]
    assert observation is not None
    assert (observation.price_min, observation.method) == (1495.0, "og")


def test_a_zero_price_is_a_placeholder_not_a_bargain() -> None:
    """Several retailers emit `"price": "0"` for things they are not selling."""
    page = type("P", (), {"jsonld": extract.json_ld_blocks(product_page(price=0)), "body": ""})()
    assert prices.observe_page(page) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sony WH-1000XM5. Pris 2 990 kr. Fri frakt över 500 kr.", 2990.0),
        ("Fri frakt över 500 kr. Priset är 2 990 kr.", 2990.0),
        ("Nu 1.495:-", 1495.0),
        # Ambiguous: two plausible prices, so nothing rather than a coin toss.
        ("Ord. pris 3 490 kr, nu 2 990 kr", None),
        ("Från 1 990 kr", None),
        ("Inga priser här", None),
    ],
)
def test_the_snippet_rung_refuses_rather_than_guesses(text: str, expected: float | None) -> None:
    observation = prices.observe_snippet(text)
    assert (observation.price_min if observation else None) == expected
    if observation:
        assert observation.confidence == 0.4, "the weakest rung, and it says so"


def test_an_aggregate_offer_stays_a_range() -> None:
    html = """<script type="application/ld+json">{"@type":"Product","name":"X",
      "offers":{"@type":"AggregateOffer","lowPrice":"2990","highPrice":"3490",
      "priceCurrency":"SEK"}}</script>"""
    page = type("P", (), {"jsonld": extract.json_ld_blocks(html), "body": html})()
    observation = prices.observe_page(page)  # type: ignore[arg-type]
    assert observation is not None
    assert (observation.price_min, observation.price_max) == (2990.0, 3490.0)
    assert observation.is_range


# ── history and staleness ────────────────────────────────────────────────────


def test_history_is_append_only_and_current_is_the_cheapest(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate(conn, decision)
    for domain, price, when in (
        ("elgiganten.se", 3490.0, ago(48)),
        ("elgiganten.se", 2990.0, ago(2)),
        ("komplett.se", 3190.0, ago(1)),
    ):
        prices.record(
            conn,
            candidate_id=cid,
            observation=prices.PriceObservation(price, price, "SEK", "jsonld"),
            domain=domain,
            retailer=domain,
            observed_at=when,
        )
    conn.commit()

    assert len(store.price_history(conn, cid)) == 3, "nothing is overwritten"
    current = store.current_prices(conn, decision)[cid]
    assert current["price_min"] == 2990.0, "the cheapest current offer, not the newest"


def test_a_price_is_never_shown_without_its_age(
    conn: sqlite3.Connection, settings: Settings, decision: str
) -> None:
    cid = candidate(conn, decision)
    prices.record(
        conn,
        candidate_id=cid,
        observation=prices.PriceObservation(2990.0, 2990.0, "SEK", "jsonld"),
        domain="komplett.se",
        retailer="komplett.se",
        observed_at=ago(2),
    )
    conn.commit()
    cell = store.build_price_observations(conn, decision)[cid]
    assert cell.display == "2 990 kr · komplett.se"
    assert cell.fetched_at is not None
    assert not cell.stale


def test_a_day_old_price_is_discounted_rather_than_trusted(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate(conn, decision)
    prices.record(
        conn,
        candidate_id=cid,
        observation=prices.PriceObservation(2990.0, 2990.0, "SEK", "jsonld"),
        domain="komplett.se",
        observed_at=ago(30),
    )
    conn.commit()
    cell = store.build_price_observations(conn, decision)[cid]
    assert cell.stale, "past 24 h it is drawn as stale"
    assert cell.status == "known", "still usable, just discounted"


def test_a_months_old_price_becomes_unknown_not_a_warning(
    conn: sqlite3.Connection, decision: str
) -> None:
    """A three-month-old price is not a weak fact about today, it is a fact
    about February. Letting it keep scoring ranks a shortlist on prices that no
    longer exist."""
    cid = candidate(conn, decision)
    prices.record(
        conn,
        candidate_id=cid,
        observation=prices.PriceObservation(2990.0, 2990.0, "SEK", "jsonld"),
        domain="komplett.se",
        observed_at=ago(24 * 90),
    )
    conn.commit()
    cell = store.build_price_observations(conn, decision, unknown_after_hours=24 * 14)[cid]
    assert cell.status == "unknown"
    assert "too old to use" in cell.display
    assert "kr" in cell.display, "the number is still shown, just not used"


def test_a_snippet_price_carries_less_weight_than_a_declared_one(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate(conn, decision)
    prices.record(
        conn,
        candidate_id=cid,
        observation=prices.PriceObservation(2990.0, 2990.0, "SEK", "search_snippet"),
        domain="elgiganten.se",
        observed_at=ago(1),
    )
    conn.commit()
    assert store.build_price_observations(conn, decision)[cid].certainty == 0.4


# ── the refresh ──────────────────────────────────────────────────────────────


@respx.mock
async def test_a_refresh_re_reads_stored_urls_and_costs_no_credits(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    respx.get("https://komplett.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    route = respx.get("https://komplett.se/p/1").mock(
        return_value=httpx.Response(200, html=product_page(price=2990))
    )
    cid = candidate(conn, decision)
    with conn:
        prices.add_target(conn, candidate_id=cid, url="https://komplett.se/p/1")

    result = await refresh.refresh_decision(conn, settings, fetcher, did=decision)
    assert (result.checked, result.observed, result.blocked) == (1, 1, 0)
    assert result.applied, "record_price is in auto_apply_kinds by default"
    assert route.called
    # Not one search credit: a refresh re-reads URLs it already knows.
    assert conn.execute("SELECT COUNT(*) FROM search_calls").fetchone()[0] == 0

    history = store.price_history(conn, cid)
    assert len(history) == 1 and history[0]["price_min"] == 2990.0


@respx.mock
async def test_a_second_refresh_gives_a_second_observation(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """Two runs, two rows, and a chart. History is the point."""
    respx.get("https://komplett.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://komplett.se/p/1").mock(
        return_value=httpx.Response(200, html=product_page(price=3490))
    )
    cid = candidate(conn, decision)
    with conn:
        prices.add_target(conn, candidate_id=cid, url="https://komplett.se/p/1")
    await refresh.refresh_decision(conn, settings, fetcher, did=decision)

    # A day later, on sale — and past the offer cache's six-hour TTL.
    conn.execute("UPDATE page_cache SET fetched_at = ?", (ago(24),))
    conn.commit()
    respx.get("https://komplett.se/p/1").mock(
        return_value=httpx.Response(200, html=product_page(price=2790))
    )
    await refresh.refresh_decision(conn, settings, fetcher, did=decision)

    history = store.price_history(conn, cid)
    assert [row["price_min"] for row in history] == [2790.0, 3490.0]
    assert store.current_prices(conn, decision)[cid]["price_min"] == 2790.0


@respx.mock
async def test_a_blocked_shop_is_recorded_as_blocked_not_as_a_failure(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    respx.get("https://elgiganten.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://elgiganten.se/p/1").mock(return_value=httpx.Response(429))
    cid = candidate(conn, decision)
    with conn:
        prices.add_target(conn, candidate_id=cid, url="https://elgiganten.se/p/1")

    result = await refresh.refresh_decision(conn, settings, fetcher, did=decision)
    assert (result.checked, result.observed, result.blocked) == (1, 0, 1)
    target = conn.execute("SELECT * FROM offer_targets WHERE candidate_id = ?", (cid,)).fetchone()
    assert target["last_status"] == "blocked"
    assert target["consecutive_failures"] == 1
    assert target["last_checked_at"], "it was tried, and the row says when"


@respx.mock
async def test_a_blocked_shop_falls_back_to_its_search_extract(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """The measured reality: for elgiganten.se this is the only price there is."""
    respx.get("https://elgiganten.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://elgiganten.se/p/1").mock(return_value=httpx.Response(429))
    cid = candidate(conn, decision)
    with conn:
        prices.add_target(conn, candidate_id=cid, url="https://elgiganten.se/p/1")
    conn.execute(
        "INSERT INTO search_cache (query_hash, provider, query, results, fetched_at) "
        "VALUES ('h','tavily','sony pris',?,?)",
        (
            '[{"title": "Sony WH-1000XM5 | Elgiganten", "url": "https://elgiganten.se/p/1",'
            ' "snippet": "Sony WH-1000XM5. Pris 2 890 kr."}]',
            ago(1),
        ),
    )
    conn.commit()

    result = await refresh.refresh_decision(conn, settings, fetcher, did=decision)
    assert result.observed == 1
    history = store.price_history(conn, cid)
    assert history[0]["price_min"] == 2890.0
    assert history[0]["method"] == "search_snippet"
    assert history[0]["confidence"] == 0.4


@respx.mock
async def test_a_recorded_price_can_be_undone(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """Auto-applied is not unaccountable: it lands in the timeline like anything
    else, and undoing an append is a delete."""
    respx.get("https://komplett.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://komplett.se/p/1").mock(
        return_value=httpx.Response(200, html=product_page(price=2990))
    )
    cid = candidate(conn, decision)
    with conn:
        prices.add_target(conn, candidate_id=cid, url="https://komplett.se/p/1")
    result = await refresh.refresh_decision(conn, settings, fetcher, did=decision)
    assert result.changeset_id is not None

    entry = changes.timeline(conn, decision)[0]
    assert entry["origin"] == "scheduler"
    assert "2990 SEK" in entry["description"]

    changes.revert_changeset(conn, decision, result.changeset_id)
    assert store.price_history(conn, cid) == []


@respx.mock
async def test_turning_off_auto_apply_makes_a_refresh_wait(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    settings.changes.auto_apply_kinds = []
    respx.get("https://komplett.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://komplett.se/p/1").mock(
        return_value=httpx.Response(200, html=product_page(price=2990))
    )
    cid = candidate(conn, decision)
    with conn:
        prices.add_target(conn, candidate_id=cid, url="https://komplett.se/p/1")

    result = await refresh.refresh_decision(conn, settings, fetcher, did=decision)
    assert result.observed == 1 and not result.applied
    assert store.price_history(conn, cid) == [], "nothing landed"
    assert len(changes.open_changesets(conn, decision)) == 1, "it is waiting as a card"


def test_the_sparkline_series_is_the_best_price_per_day(
    conn: sqlite3.Connection, decision: str
) -> None:
    """A raw series interleaves shops and draws a saw-tooth about *which shop
    was checked when*, not about the price moving. The daily minimum is also
    what the cell shows, so the line and the number above it agree."""
    cid = candidate(conn, decision)
    for domain, price, when in (
        ("komplett.se", 3490.0, ago(26)),
        ("elgiganten.se", 2890.0, ago(26)),
        ("komplett.se", 2690.0, ago(1)),
        ("elgiganten.se", 2890.0, ago(1)),
    ):
        prices.record(
            conn,
            candidate_id=cid,
            observation=prices.PriceObservation(price, price, "SEK", "jsonld"),
            domain=domain,
            observed_at=when,
        )
    conn.commit()

    rows = conn.execute(
        "SELECT substr(observed_at, 1, 10) AS day, MIN(price_min) AS price "
        "FROM price_history WHERE candidate_id = ? GROUP BY day ORDER BY day",
        (cid,),
    ).fetchall()
    assert [row["price"] for row in rows] == [2890.0, 2690.0], (
        "two days, each the cheapest shop that day"
    )
