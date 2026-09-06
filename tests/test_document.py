"""The living document end to end, with no model and no network.

This is the P1 promise: a real comparison can be built, ranked and re-weighted
entirely by hand. Nothing here touches an LLM or the web, which is also why the
suite needs no keys.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from shortlist.api.app import create_app
from shortlist.config import Settings

HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def api(client: TestClient, method: str, path: str, **kw: Any) -> Any:
    response = client.request(method, path, headers=HEADERS, **kw)
    assert response.status_code < 400, response.text
    return response.json()


@pytest.fixture
def headphones(client: TestClient) -> str:
    """A real decision: three over-ear headphones, hand-entered."""
    decision = api(
        client,
        "POST",
        "/api/decisions",
        json={"brief": "Over-ear headphones under 3000 kr, mostly for calls on the train."},
    )
    did = decision["id"]
    # No model is configured in tests, so the sheet is ours to build.
    assert decision["sheet_status"].startswith("skipped")

    for attribute in (
        {
            "key": "battery_h",
            "label": "Battery",
            "unit": "h",
            "direction": "higher_better",
            "weight": 6,
        },
        {
            "key": "weight_g",
            "label": "Weight",
            "unit": "g",
            "direction": "lower_better",
            "weight": 4,
        },
        {
            "key": "anc",
            "label": "Noise cancelling",
            "datatype": "boolean",
            "direction": "higher_better",
            "weight": 10,
        },
    ):
        api(client, "POST", f"/api/decisions/{did}/attributes", json=attribute)

    for brand, model in (
        ("Sony", "WH-1000XM5"),
        ("Bose", "QC Ultra"),
        ("Sennheiser", "Momentum 4"),
    ):
        api(
            client,
            "POST",
            f"/api/decisions/{did}/candidates",
            json={"brand": brand, "model": model},
        )
    return did


def candidate_ids(client: TestClient, did: str) -> list[int]:
    return [c["id"] for c in api(client, "GET", f"/api/decisions/{did}/document")["candidates"]]


def test_a_new_decision_has_a_thread_and_no_sheet_without_a_model(client: TestClient) -> None:
    decision = api(client, "POST", "/api/decisions", json={"brief": "A cargo bike for two kids"})
    document = api(client, "GET", f"/api/decisions/{decision['id']}/document")
    assert document["attributes"] == []
    assert document["candidates"] == []
    # The title falls back to the brief rather than being blank.
    assert "cargo bike" in document["decision"]["title"]


def test_adding_an_attribute_gives_every_candidate_a_row(
    client: TestClient, headphones: str
) -> None:
    """Absence and unknown are different things; the table is never ragged."""
    document = api(client, "GET", f"/api/decisions/{headphones}/document")
    ranked = document["scorecard"]["ranked"]
    assert len(ranked) == 3
    for entry in ranked:
        assert set(entry["cells"]) == {"battery_h", "weight_g", "anc"}
        assert all(cell["status"] == "unknown" for cell in entry["cells"].values())

    # And a *later* attribute backfills the candidates that already existed.
    api(
        client,
        "POST",
        f"/api/decisions/{headphones}/attributes",
        json={"key": "price_class", "label": "Class", "datatype": "text", "direction": "none"},
    )
    document = api(client, "GET", f"/api/decisions/{headphones}/document")
    assert all(
        e["cells"]["price_class"]["scored"] is False for e in document["scorecard"]["ranked"]
    ), "an attribute with no weight is shown but not scored"


def test_units_are_normalised_on_entry(client: TestClient, headphones: str) -> None:
    """'1,5 kg' typed into a gram field is stored as 1500, and still displays
    as what was typed."""
    api(
        client,
        "POST",
        f"/api/decisions/{headphones}/attributes",
        json={
            "key": "case_mass",
            "label": "Case",
            "unit": "g",
            "direction": "lower_better",
            "weight": 2,
        },
    )
    cid = candidate_ids(client, headphones)[0]
    result = api(
        client, "PUT", f"/api/candidates/{cid}/specs/case_mass", json={"raw_text": "1,5 kg"}
    )
    assert result["value"] == 1500.0

    document = api(client, "GET", f"/api/decisions/{headphones}/document")
    cell = next(e for e in document["scorecard"]["ranked"] if e["candidate_id"] == cid)
    assert cell["cells"]["case_mass"]["display"] == "1,5 kg", "the page keeps the words typed"


def test_an_unparseable_entry_is_kept_not_coerced(client: TestClient, headphones: str) -> None:
    cid = candidate_ids(client, headphones)[0]
    result = api(
        client,
        "PUT",
        f"/api/candidates/{cid}/specs/battery_h",
        json={"raw_text": "depends on volume"},
    )
    assert result["status"] == "unparsed"
    document = api(client, "GET", f"/api/decisions/{headphones}/document")
    entry = next(e for e in document["scorecard"]["ranked"] if e["candidate_id"] == cid)
    # Shown as typed, and not scored as a number.
    assert entry["cells"]["battery_h"]["display"] == "depends on volume"
    assert entry["cells"]["battery_h"]["status"] == "unparsed"


def test_a_full_comparison_ranks_and_re_ranks_on_weights(
    client: TestClient, headphones: str
) -> None:
    """The P1 verification, as a test: enter three candidates, rank them, then
    move a slider and watch the order change without re-researching anything."""
    sony, bose, sennheiser = candidate_ids(client, headphones)
    data = {
        sony: {"battery_h": "30 h", "weight_g": "250 g", "anc": "ja"},
        bose: {"battery_h": "24 h", "weight_g": "254 g", "anc": "ja"},
        sennheiser: {"battery_h": "60 h", "weight_g": "293 g", "anc": "nej"},
    }
    for cid, cells in data.items():
        for key, text in cells.items():
            api(client, "PUT", f"/api/candidates/{cid}/specs/{key}", json={"raw_text": text})

    card = api(client, "GET", f"/api/decisions/{headphones}/scorecard")
    order = [e["candidate_id"] for e in card["ranked"]]
    # ANC is weighted 10 and Sennheiser lacks it, so it loses despite the best
    # battery in the field.
    assert order[-1] == sennheiser
    assert all(e["coverage"] == 1.0 for e in card["ranked"])

    # Now say battery is all that matters.
    card = api(
        client,
        "POST",
        f"/api/decisions/{headphones}/weights",
        json={"weights": {"battery_h": 10, "weight_g": 0, "anc": 0}},
    )
    assert card["ranked"][0]["candidate_id"] == sennheiser, "re-weighting re-ranks"
    # Zeroed criteria keep their slider — one that vanished at zero could never
    # be brought back — but they contribute no cells and no score.
    assert card["weights"] == {"battery_h": 10, "weight_g": 0, "anc": 0}
    # The zeroed attributes keep their values in the payload, flagged as
    # unscored — a slider dragged to zero must not look like data going missing.
    cells = card["ranked"][0]["cells"]
    assert cells["battery_h"]["scored"] is True
    assert cells["weight_g"]["scored"] is False
    assert cells["weight_g"]["display"] != "—", "the value is still there to read"


def test_a_partly_researched_candidate_is_visibly_less_covered(
    client: TestClient, headphones: str
) -> None:
    sony, bose, _ = candidate_ids(client, headphones)
    for key, text in (("battery_h", "30 h"), ("weight_g", "250 g"), ("anc", "ja")):
        api(client, "PUT", f"/api/candidates/{sony}/specs/{key}", json={"raw_text": text})
    api(client, "PUT", f"/api/candidates/{bose}/specs/anc", json={"raw_text": "ja"})

    card = api(client, "GET", f"/api/decisions/{headphones}/scorecard")
    coverage = {e["candidate_id"]: e["coverage"] for e in card["ranked"]}
    assert coverage[sony] == 1.0
    assert coverage[bose] < card["min_coverage_warn"], "the UI must be able to flag this"
    # And the band is exactly the unresolved weight: battery (6) and mass (4) of
    # a total of 20 are unknown, so half the ranking is still a guess.
    bose_entry = next(e for e in card["ranked"] if e["candidate_id"] == bose)
    assert bose_entry["best"] - bose_entry["worst"] == pytest.approx(10 / 20)


def test_a_hard_constraint_excludes_without_hiding(client: TestClient, headphones: str) -> None:
    sony, bose, _ = candidate_ids(client, headphones)
    api(
        client,
        "POST",
        f"/api/decisions/{headphones}/attributes",
        json={
            "key": "mass_g",
            "label": "Mass",
            "unit": "g",
            "direction": "lower_better",
            "weight": 3,
        },
    )
    # Added directly: constraint creation over HTTP arrives with the brief in P4.
    from shortlist import store

    conn = client.app.state.db
    store.add_constraint(
        conn, headphones, label="Under 260 g", subject="mass_g", op="max", value_num=260
    )
    for cid, mass in ((sony, "250 g"), (bose, "340 g")):
        api(client, "PUT", f"/api/candidates/{cid}/specs/mass_g", json={"raw_text": mass})

    card = api(client, "GET", f"/api/decisions/{headphones}/scorecard")
    assert [e["candidate_id"] for e in card["excluded"]] == [bose]
    failed = next(c for c in card["excluded"][0]["constraints"] if c["outcome"] == "fail")
    assert failed["label"] == "Under 260 g", "what was ruled out, and why, stays visible"
    # The third candidate has no mass recorded, so it is neither excluded nor
    # silently passed.
    unknown = [
        e for e in card["ranked"] if any(c["outcome"] == "unknown" for c in e["constraints"])
    ]
    assert len(unknown) == 1


def test_rejecting_a_candidate_removes_it_from_the_comparison(
    client: TestClient, headphones: str
) -> None:
    sony, bose, _ = candidate_ids(client, headphones)
    api(
        client,
        "PATCH",
        f"/api/candidates/{bose}",
        json={"status": "rejected", "reject_reason": "already own one"},
    )
    document = api(client, "GET", f"/api/decisions/{headphones}/document")
    assert bose not in [c["id"] for c in document["candidates"]]
    assert sony in [c["id"] for c in document["candidates"]]


def test_unknown_decision_is_404(client: TestClient) -> None:
    assert client.get("/api/decisions/nope/document", headers=HEADERS).status_code == 404
