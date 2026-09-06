"""Fetching, extraction and provenance.

Most of these are about what happens when a site says no, because that is the
normal case rather than the exceptional one.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from shortlist import net, store
from shortlist.config import Settings
from shortlist.research import cache, extract, trust
from shortlist.research.fetch import Fetcher
from tests.helpers import product_page


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return {"nas.internal": ["10.0.0.150"]}.get(host, ["93.184.216.34"])

    monkeypatch.setattr(net, "_resolve", fake_resolve)


@pytest.fixture
async def fetcher(settings: Settings, conn: sqlite3.Connection) -> AsyncIterator[Fetcher]:
    # No waiting between requests: the pacing is real code, but a two-second
    # sleep per test would make the suite useless.
    settings.fetch.per_domain_interval_s = 0
    async with Fetcher(settings, conn) as instance:
        yield instance


def allow_robots(url: str = "https://webhallen.com/robots.txt", body: str = "") -> None:
    respx.get(url).mock(return_value=httpx.Response(200, text=body or "User-agent: *\nAllow: /"))


# ── extraction ───────────────────────────────────────────────────────────────


def test_json_ld_yields_the_product_its_identity_and_its_price() -> None:
    blocks = extract.json_ld_blocks(product_page())
    product = extract.find_product(blocks)
    assert product is not None
    identity = extract.identity_of(product)
    assert identity["brand"] == "Sony"
    assert identity["gtin"] == "4548736134621"
    offers = extract.offers_of(product)
    assert offers[0].low == offers[0].high == 3490.0
    assert offers[0].availability == "InStock"
    assert offers[0].seller == "Webhallen"
    # Never guessed: Swedish consumer sites quote incl. moms and some B2B sites
    # do not, so an unstated VAT status stays unstated.
    assert offers[0].includes_vat is None


def test_an_aggregate_offer_is_a_range_not_a_price() -> None:
    html = """<script type="application/ld+json">
    {"@type": "Product", "name": "X", "offers": {"@type": "AggregateOffer",
     "lowPrice": "2990", "highPrice": "3490", "priceCurrency": "SEK"}}</script>"""
    product = extract.find_product(extract.json_ld_blocks(html))
    assert product is not None
    offer = extract.offers_of(product)[0]
    assert (offer.low, offer.high) == (2990.0, 3490.0)


def test_a_graph_wrapper_and_a_broken_block_are_both_survivable() -> None:
    html = """
    <script type="application/ld+json">{"@graph": [{"@type": "WebSite"},
      {"@type": "Product", "name": "In a graph"}]}</script>
    <script type="application/ld+json">{ this is not json </script>
    """
    product = extract.find_product(extract.json_ld_blocks(html))
    assert product is not None and product["name"] == "In a graph"


def test_readable_text_keeps_the_spec_table_and_drops_the_furniture() -> None:
    text = extract.readable_text(product_page())
    assert "Speltid: 30 h" in text, "a table row must survive as label: value"
    assert "Vikt: 250 g" in text
    assert "Meny som inte är innehåll" not in text, "nav is not content"


def test_the_quote_check_is_whitespace_and_case_tolerant_and_nothing_more() -> None:
    page = extract.readable_text(product_page())
    assert extract.appears_in("30 h", page)
    assert extract.appears_in("SPELTID:  30 H", page)
    # A plausible fabrication that is simply not on the page.
    assert not extract.appears_in("40 h", page)
    assert not extract.appears_in("", page)


# ── trust ────────────────────────────────────────────────────────────────────


def test_tiers_come_from_config_not_from_code(settings: Settings) -> None:
    settings.trust.retailer_se = ["webhallen.com"]
    settings.trust.review = ["rtings.com"]
    assert trust.tier_of("https://www.webhallen.com/p/1", settings.trust) == "retailer_se"
    assert trust.tier_of("https://rtings.com/x", settings.trust) == "review"
    assert trust.tier_of("https://someblog.example/x", settings.trust) == "other"
    # Tier 1 is derived from the brand, because no fixed list could know it.
    assert trust.tier_of("https://sony.se/p", settings.trust, brand="Sony") == "manufacturer"


def test_aggregators_are_read_as_results_not_fetched(settings: Settings) -> None:
    settings.trust.aggregator = ["prisjakt.nu"]
    assert not trust.is_fetchable("https://www.prisjakt.nu/produkt.php?p=1", settings.trust)
    assert trust.is_fetchable("https://webhallen.com/p/1", settings.trust)


# ── fetching ─────────────────────────────────────────────────────────────────


@respx.mock
async def test_a_good_fetch_is_parsed_cached_and_sourced(
    fetcher: Fetcher, conn: sqlite3.Connection
) -> None:
    allow_robots()
    respx.get("https://webhallen.com/p/1").mock(
        return_value=httpx.Response(200, html=product_page(), headers={"ETag": '"v1"'})
    )
    with conn:
        did = store.create_decision(conn, title="H", brief="b")

    result = await fetcher.fetch("https://webhallen.com/p/1", role="spec")
    assert result.ok and not result.blocked
    assert "Speltid: 30 h" in result.text
    assert extract.find_product(result.jsonld) is not None

    with conn:
        source_id = fetcher.record_source(did, result, role="spec", brand="Sony")
    row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    assert row["domain"] == "webhallen.com"
    assert row["blocked"] == 0 and row["http_status"] == 200
    assert row["fetched_at"], "a successful fetch is dated"

    # Second call is free and does not touch the network.
    respx.get("https://webhallen.com/p/1").mock(side_effect=AssertionError("should be cached"))
    again = await fetcher.fetch("https://webhallen.com/p/1", role="spec")
    assert again.from_cache and again.text == result.text


@respx.mock
async def test_a_429_blocks_the_domain_and_degrades_rather_than_failing(
    fetcher: Fetcher, conn: sqlite3.Connection
) -> None:
    """The elgiganten.se path, which is the normal case and not an outage."""
    allow_robots("https://elgiganten.se/robots.txt")
    respx.get("https://elgiganten.se/p/1").mock(return_value=httpx.Response(429))
    with conn:
        did = store.create_decision(conn, title="H", brief="b")

    result = await fetcher.fetch("https://elgiganten.se/p/1", role="offer")
    assert result.blocked and result.text == ""
    assert "429" in result.note
    assert fetcher.is_blocked("https://elgiganten.se/anything"), "the domain is now cooling"

    with conn:
        source_id = fetcher.record_source(
            did, result, role="offer", snippet="Sony WH-1000XM5 – 2 990 kr"
        )
    row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    assert row["blocked"] == 1
    assert "429" in row["note"], "the UI can say why this cell is weaker"
    assert row["snippet"] == "Sony WH-1000XM5 – 2 990 kr", "the fallback evidence is kept"


@respx.mock
async def test_a_cooling_domain_is_not_asked_again(fetcher: Fetcher) -> None:
    allow_robots("https://elgiganten.se/robots.txt")
    respx.get("https://elgiganten.se/p/1").mock(return_value=httpx.Response(429))
    await fetcher.fetch("https://elgiganten.se/p/1")

    route = respx.get("https://elgiganten.se/p/2").mock(
        side_effect=AssertionError("must not knock while cooling")
    )
    result = await fetcher.fetch("https://elgiganten.se/p/2")
    assert result.blocked and "cooling" in result.note
    assert not route.called


@respx.mock
async def test_robots_disallow_means_use_the_snippet_not_fail(fetcher: Fetcher) -> None:
    allow_robots("https://strict.example/robots.txt", "User-agent: *\nDisallow: /p/")
    route = respx.get("https://strict.example/p/1").mock(
        side_effect=AssertionError("robots said no")
    )
    result = await fetcher.fetch("https://strict.example/p/1")
    assert result.blocked and "robots.txt" in result.note
    assert not route.called
    # And the domain is not punished: robots is a rule, not a refusal.
    assert not fetcher.is_blocked("https://strict.example/other")


@respx.mock
async def test_a_missing_robots_file_means_allowed(fetcher: Fetcher) -> None:
    respx.get("https://open.example/robots.txt").mock(return_value=httpx.Response(404))
    respx.get("https://open.example/p/1").mock(
        return_value=httpx.Response(200, html=product_page())
    )
    assert (await fetcher.fetch("https://open.example/p/1")).ok


@respx.mock
async def test_a_redirect_into_the_lan_is_refused_and_recorded(fetcher: Fetcher) -> None:
    allow_robots("https://webhallen.com/robots.txt")
    respx.get("https://webhallen.com/p/9").mock(
        return_value=httpx.Response(302, headers={"location": "https://nas.internal/admin"})
    )
    result = await fetcher.fetch("https://webhallen.com/p/9")
    assert result.blocked
    assert "non-public address" in result.note


@respx.mock
async def test_an_oversized_page_is_refused_not_truncated(
    fetcher: Fetcher, settings: Settings
) -> None:
    settings.fetch.max_page_bytes = 10_000
    allow_robots()
    respx.get("https://webhallen.com/huge").mock(
        return_value=httpx.Response(200, text="x" * 50_000, headers={"content-type": "text/html"})
    )
    result = await fetcher.fetch("https://webhallen.com/huge")
    assert result.blocked and "too large" in result.note


@respx.mock
async def test_a_304_refreshes_the_age_without_refetching_the_body(
    fetcher: Fetcher, conn: sqlite3.Connection, settings: Settings
) -> None:
    allow_robots()
    respx.get("https://webhallen.com/p/2").mock(
        return_value=httpx.Response(200, html=product_page(), headers={"ETag": '"v1"'})
    )
    first = await fetcher.fetch("https://webhallen.com/p/2", role="offer")
    assert first.ok

    # Force past the TTL so a conditional request actually goes out.
    conn.execute(
        "UPDATE page_cache SET fetched_at = '2020-01-01T00:00:00+00:00' WHERE url = ?",
        ("https://webhallen.com/p/2",),
    )
    route = respx.get("https://webhallen.com/p/2").mock(return_value=httpx.Response(304))
    second = await fetcher.fetch("https://webhallen.com/p/2", role="offer")
    assert route.called
    assert second.status == 200 and second.text == first.text
    # The last call, not the first: respx keeps one route object per pattern, so
    # calls[0] is still the original unconditional fetch.
    assert "If-None-Match" in route.calls[-1].request.headers
    entry = cache.get(conn, "https://webhallen.com/p/2", role="offer")
    assert entry is not None and entry.fresh, "a 304 resets the age, nothing else"


@respx.mock
async def test_a_404_does_not_punish_the_domain(fetcher: Fetcher) -> None:
    """A 404 is information about a URL; a 429 is information about us."""
    allow_robots()
    respx.get("https://webhallen.com/gone").mock(return_value=httpx.Response(404))
    result = await fetcher.fetch("https://webhallen.com/gone")
    assert result.blocked and "404" in result.note
    assert not fetcher.is_blocked("https://webhallen.com/other")


@respx.mock
async def test_an_aggregator_is_never_fetched(fetcher: Fetcher, settings: Settings) -> None:
    settings.trust.aggregator = ["prisjakt.nu"]
    route = respx.get("https://prisjakt.nu/p/1").mock(
        side_effect=AssertionError("aggregators are search results only")
    )
    result = await fetcher.fetch("https://prisjakt.nu/p/1")
    assert result.blocked and "aggregator" in result.note
    assert not route.called


@respx.mock
async def test_a_client_rendered_page_is_a_refusal_not_a_success(fetcher: Fetcher) -> None:
    """Measured against webhallen.com: HTTP 200, 80 KB of JavaScript bundle,
    a `<div id="app">`, and 44 characters of text.

    Reporting that as a good fetch is the worst outcome available — it fails
    silently, and the extractor then works from nothing and finds nothing.
    """
    allow_robots()
    shell = (
        "<html><head><title>För gamers | Webhallen</title></head>"
        "<body><div id='app'></div>"
        "<script>" + "var x=1;" * 5000 + "</script></body></html>"
    )
    respx.get("https://webhallen.com/spa").mock(return_value=httpx.Response(200, html=shell))
    result = await fetcher.fetch("https://webhallen.com/spa", role="spec")
    assert result.blocked
    assert "rendered nothing server-side" in result.note
    assert result.text == ""
    # Not a strike against the domain: it answered politely, it just answers in
    # JavaScript. Other pages there may well carry JSON-LD.
    assert not fetcher.is_blocked("https://webhallen.com/other")


@respx.mock
async def test_a_thin_page_that_still_carries_json_ld_is_kept(fetcher: Fetcher) -> None:
    """The exception that makes the rule usable: a shell with structured data in
    it is exactly the case JSON-LD-first was chosen for."""
    allow_robots()
    thin = (
        '<html><head><script type="application/ld+json">'
        '{"@type":"Product","name":"Sony WH-1000XM5","offers":'
        '{"@type":"Offer","price":"3490","priceCurrency":"SEK"}}'
        "</script></head><body><div id='app'></div></body></html>"
    )
    respx.get("https://webhallen.com/thin").mock(return_value=httpx.Response(200, html=thin))
    result = await fetcher.fetch("https://webhallen.com/thin", role="offer")
    assert not result.blocked
    assert extract.find_product(result.jsonld) is not None
