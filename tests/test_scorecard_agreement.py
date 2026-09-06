"""The guard against the two scoring implementations drifting apart.

The score exists twice on purpose: Python computes it for the API, tests and
export, and the page recomputes it from the same payload so a slider is instant
with no round trip. The risk is obvious — one of them grows a rule the other
does not, and the ranking on screen stops matching the ranking anyone can
reproduce.

This test re-implements the *browser's* half literally, as the four lines of
arithmetic decision.html performs, and asserts it lands on the server's own
number. If the page ever needs more than this to compute a score, the extra
logic belongs on the server, and this test is where that becomes visible.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from shortlist import store
from shortlist.api.app import create_app
from shortlist.config import Settings

HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def browser_score(entry: dict[str, Any], weights: dict[str, int]) -> tuple[float | None, float]:
    """Exactly what decision.html does. Keep the two in step by hand."""
    numerator = 0.0
    denominator = 0.0
    known = 0.0
    applicable = 0.0
    for key, cell in entry["cells"].items():
        weight = weights.get(key, 0)
        if weight <= 0:
            continue
        if cell["status"] == "not_applicable":
            continue
        applicable += weight
        certainty = cell["certainty"]
        utility = cell["u"] if cell["u"] is not None else 0.0
        numerator += weight * certainty * utility
        denominator += weight * certainty
        if cell["status"] not in ("unknown", "unparsed"):
            known += weight * certainty
    score = numerator / denominator if denominator > 0 else None
    coverage = known / applicable if applicable > 0 else 0.0
    return score, coverage


def test_the_browsers_arithmetic_reproduces_the_servers(client: TestClient) -> None:
    """A messy fixture on purpose: unknowns, an unparsed cell, a not-applicable,
    a boolean, a stale-free manual entry and a zero-weight criterion."""
    decision = client.post(
        "/api/decisions", headers=HEADERS, json={"brief": "A laptop for travel"}
    ).json()
    did = decision["id"]
    conn = client.app.state.db

    for attribute in (
        {
            "key": "battery_h",
            "label": "Battery",
            "unit": "h",
            "direction": "higher_better",
            "weight": 9,
        },
        {"key": "mass_g", "label": "Mass", "unit": "g", "direction": "lower_better", "weight": 7},
        {
            "key": "ports",
            "label": "Ports",
            "datatype": "integer",
            "direction": "higher_better",
            "weight": 3,
        },
        {
            "key": "touchbar",
            "label": "Touch bar",
            "datatype": "boolean",
            "direction": "lower_better",
            "weight": 0,
        },
    ):
        assert (
            client.post(
                f"/api/decisions/{did}/attributes", headers=HEADERS, json=attribute
            ).status_code
            == 201
        )

    ids = []
    for brand, model in (("Apple", "MBA 15"), ("Dell", "XPS 13"), ("Framework", "13")):
        ids.append(
            client.post(
                f"/api/decisions/{did}/candidates",
                headers=HEADERS,
                json={"brand": brand, "model": model},
            ).json()["id"]
        )
    a, b, c = ids

    entries = {
        a: {"battery_h": "18 h", "mass_g": "1,51 kg", "ports": "2"},
        b: {"battery_h": "12 h", "mass_g": "1240 g"},  # ports unknown
        c: {"battery_h": "grim", "mass_g": "1,3 kg", "ports": "4"},  # unparsed battery
    }
    for cid, cells in entries.items():
        for key, text in cells.items():
            client.put(
                f"/api/candidates/{cid}/specs/{key}", headers=HEADERS, json={"raw_text": text}
            )
    # One cell that genuinely does not apply.
    client.put(
        f"/api/candidates/{c}/specs/ports",
        headers=HEADERS,
        json={"raw_text": "", "status": "not_applicable"},
    )
    # And one stale, fetched value — the certainty discount has to survive the
    # trip through the payload too.
    attribute_id = next(
        int(row["id"]) for row in store.list_attributes(conn, did) if row["key"] == "battery_h"
    )
    store.set_spec_value(
        conn,
        candidate_id=b,
        attribute_id=attribute_id,
        value_num=12.0,
        raw_text="12 h",
        extracted_by="llm",
        fetched_at="2020-01-01T00:00:00+00:00",
    )

    card = client.get(f"/api/decisions/{did}/scorecard", headers=HEADERS).json()
    weights = card["weights"]
    assert card["ranked"], "nothing to compare"

    for entry in card["ranked"] + card["excluded"]:
        score, coverage = browser_score(entry, weights)
        assert score == pytest.approx(entry["score"]), f"score drift on {entry['candidate_id']}"
        assert coverage == pytest.approx(entry["coverage"]), (
            f"coverage drift on {entry['candidate_id']}"
        )

    # And the fixture really did exercise the awkward states.
    statuses = {cell["status"] for entry in card["ranked"] for cell in entry["cells"].values()}
    assert {"known", "unknown", "unparsed", "not_applicable"} <= statuses
    stale = [entry for entry in card["ranked"] if entry["cells"]["battery_h"]["stale"]]
    assert stale, "the stale discount should be visible in the payload"
