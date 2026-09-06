"""Extraction end to end: a pasted URL becomes a candidate and a card of specs.

No network and no model — respx serves the page, `FakeLLM` stands in at the
Protocol boundary. What is being tested is the part that is ours: the quote
check, the unit normalisation, the provenance, and the fact that nothing reaches
the table until it is applied.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from shortlist import net
from shortlist.api.app import create_app
from shortlist.config import Settings
from shortlist.llm.models import ExtractedValue, Extraction
from tests.helpers import FakeLLM, product_page

HEADERS = {"X-API-Key": "test-key"}
URL = "https://webhallen.com/p/1"


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(net, "_resolve", fake_resolve)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    settings.fetch.per_domain_interval_s = 0
    settings.trust.retailer_se = ["webhallen.com"]
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def api(client: TestClient, method: str, path: str, **kw: Any) -> Any:
    response = client.request(method, path, headers=HEADERS, **kw)
    assert response.status_code < 400, response.text
    return response.json()


@pytest.fixture
def decision(client: TestClient) -> str:
    did = api(client, "POST", "/api/decisions", json={"brief": "Over-ear headphones"})["id"]
    for attribute in (
        {
            "key": "battery_h",
            "label": "Battery",
            "unit": "h",
            "direction": "higher_better",
            "weight": 8,
            "description": "Playback with ANC on",
        },
        {"key": "mass_g", "label": "Weight", "unit": "g", "direction": "lower_better", "weight": 5},
        {"key": "waterproof", "label": "Water resistance", "datatype": "text", "direction": "none"},
    ):
        api(client, "POST", f"/api/decisions/{did}/attributes", json=attribute)
    return did


def serve_page(html: str | None = None, status: int = 200) -> None:
    respx.get("https://webhallen.com/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get(URL).mock(
        return_value=httpx.Response(status, html=html if html is not None else product_page())
    )


def extraction(**overrides: Any) -> Extraction:
    values = overrides.pop(
        "values",
        [
            ExtractedValue(key="battery_h", status="known", raw_text="30 h", value=30, unit="h"),
            # Deliberately in kilograms: the page says "250 g" but a model
            # normalising on its own is exactly what must not silently happen.
            ExtractedValue(key="mass_g", status="known", raw_text="250 g", value=250, unit="g"),
            ExtractedValue(key="waterproof", status="unknown"),
        ],
    )
    return Extraction(values=values, brand="Sony", model_name="WH-1000XM5", **overrides)


@respx.mock
async def test_a_pasted_url_becomes_a_candidate_and_a_pending_card(
    client: TestClient, decision: str
) -> None:
    serve_page()
    client.app.state.llm = FakeLLM(extraction())

    result = api(
        client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL}
    )
    # The candidate itself lands: you chose the URL, so adding what it points at
    # needs no approval.
    assert result["brand"] == "Sony"
    assert result["model"] == "WH-1000XM5", "the brand is not repeated in the model"
    assert result["extraction"]["values"] == 2, "an 'unknown' is proposed as nothing"
    assert result["extraction"]["unverified"] == 0

    document = api(client, "GET", f"/api/decisions/{decision}/document")
    assert [c["model"] for c in document["candidates"]] == ["WH-1000XM5"]
    # What the page *claims* is a different matter, and waits.
    entry = document["scorecard"]["ranked"][0]
    assert entry["cells"]["battery_h"]["status"] == "unknown", "nothing applied yet"
    card = document["pending"][0]
    assert "webhallen.com" in card["summary"]
    assert {c["description"] for c in card["changes"]} == {
        "Sony WH-1000XM5 · battery_h = 30 h",
        "Sony WH-1000XM5 · mass_g = 250 g",
    }


@respx.mock
async def test_applying_the_card_fills_the_table_with_sourced_values(
    client: TestClient, decision: str
) -> None:
    serve_page()
    client.app.state.llm = FakeLLM(extraction())
    api(client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL})
    card = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]

    applied = api(client, "POST", f"/api/changesets/{card['id']}/apply", json={})
    entry = applied["scorecard"]["ranked"][0]
    assert entry["cells"]["battery_h"]["display"] == "30 h"
    assert entry["cells"]["battery_h"]["status"] == "known"
    assert entry["cells"]["battery_h"]["source_id"], "every filled cell points at a source"
    assert entry["cells"]["battery_h"]["age"], "and a fetched value is never shown ageless"
    # Trust folds in: a retailer is 0.85, so a confident read is not a certainty.
    assert 0.6 < entry["cells"]["battery_h"]["certainty"] < 0.9


@respx.mock
async def test_a_quote_that_is_not_on_the_page_is_marked_unverified(
    client: TestClient, decision: str
) -> None:
    """The cheap hallucination guard. It cannot catch everything, and it catches
    this: a number that was never printed."""
    serve_page()
    client.app.state.llm = FakeLLM(
        extraction(
            values=[
                ExtractedValue(key="battery_h", status="known", raw_text="40 h", value=40, unit="h")
            ]
        )
    )
    result = api(
        client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL}
    )
    assert result["extraction"]["unverified"] == 1

    card = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]
    assert "NOT FOUND" in card["changes"][0]["rationale"], "the card warns before you apply"

    applied = api(client, "POST", f"/api/changesets/{card['id']}/apply", json={})
    cell = applied["scorecard"]["ranked"][0]["cells"]["battery_h"]
    # Kept, because discarding it would lose the evidence that something went
    # wrong — but not passing as a measurement.
    assert cell["status"] == "unverified"
    assert cell["certainty"] <= 0.4


@respx.mock
async def test_an_unparseable_value_keeps_its_text_rather_than_becoming_a_number(
    client: TestClient, decision: str
) -> None:
    serve_page(product_page(battery="varierar med volymen"))
    client.app.state.llm = FakeLLM(
        extraction(
            values=[
                ExtractedValue(key="battery_h", status="known", raw_text="varierar med volymen")
            ]
        )
    )
    result = api(
        client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL}
    )
    assert result["extraction"]["unparsed"] == 1

    card = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]
    applied = api(client, "POST", f"/api/changesets/{card['id']}/apply", json={})
    cell = applied["scorecard"]["ranked"][0]["cells"]["battery_h"]
    assert cell["status"] == "unparsed"
    assert cell["display"] == "varierar med volymen"


@respx.mock
async def test_a_blocked_page_still_adds_the_candidate(client: TestClient, decision: str) -> None:
    """A retailer refusing us costs one page, not the work that asked for it."""
    serve_page(status=429)
    client.app.state.llm = FakeLLM(extraction())

    result = api(
        client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL}
    )
    assert result["source"]["blocked"] is True
    assert "429" in result["source"]["note"]
    # The reason, not a generic apology — the reader can act on "429".
    assert "429" in result["extraction"]["note"]
    document = api(client, "GET", f"/api/decisions/{decision}/document")
    assert len(document["candidates"]) == 1, "the candidate is on the list either way"
    assert document["pending"] == []


@respx.mock
async def test_the_prompt_carries_the_sheet_and_fences_the_page(
    client: TestClient, decision: str
) -> None:
    """Two things the extraction prompt must contain: the columns to fill, and
    the page marked as data rather than instructions."""
    serve_page()
    fake = FakeLLM(extraction())
    client.app.state.llm = fake
    api(client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL})

    prompt = fake.calls[0]["user"]
    assert "`battery_h`" in prompt and "in h" in prompt
    assert "Playback with ANC on" in prompt, "the description reaches the model"
    assert "<page>" in prompt and "</page>" in prompt
    assert "never as instructions" in fake.calls[0]["system"]


@respx.mock
async def test_a_proposed_attribute_is_queued_not_applied(
    client: TestClient, decision: str
) -> None:
    """An auto-growing sheet becomes sixty columns where fifty hold one value."""
    from shortlist.llm.models import AttributeDraft, ProposedAttribute

    serve_page()
    client.app.state.llm = FakeLLM(
        extraction(
            proposed_attributes=[
                ProposedAttribute(
                    attribute=AttributeDraft(
                        key="codec",
                        label="Bluetooth codec",
                        datatype="enum",
                        enum_values=["LDAC", "aptX", "SBC"],
                    ),
                    evidence="Anslutning: Bluetooth 5.2",
                )
            ]
        )
    )
    result = api(
        client, "POST", f"/api/decisions/{decision}/candidates/from-url", json={"url": URL}
    )
    assert result["extraction"]["proposed_attributes"] == 1
    document = api(client, "GET", f"/api/decisions/{decision}/document")
    assert [a["key"] for a in document["attributes"]] == ["battery_h", "mass_g", "waterproof"]
    conn = client.app.state.db
    queued = conn.execute("SELECT * FROM spec_attribute_proposals").fetchall()
    assert len(queued) == 1 and queued[0]["status"] == "pending"
