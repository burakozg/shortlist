"""The diff layer over HTTP: cards, partial apply, undo, and version drift."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from shortlist import changes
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
def decision(client: TestClient) -> str:
    did = api(client, "POST", "/api/decisions", json={"brief": "A cargo bike"})["id"]
    api(
        client,
        "POST",
        f"/api/decisions/{did}/attributes",
        json={
            "key": "range_km",
            "label": "Range",
            "unit": "km",
            "direction": "higher_better",
            "weight": 7,
        },
    )
    return did


def test_a_user_edit_lands_in_the_timeline_and_moves_the_version(
    client: TestClient, decision: str
) -> None:
    before = api(client, "GET", f"/api/decisions/{decision}")["document_version"]
    api(client, "POST", f"/api/decisions/{decision}/candidates", json={"model": "Urban Arrow"})
    document = api(client, "GET", f"/api/decisions/{decision}/document")
    assert document["decision"]["document_version"] > before
    assert document["timeline"][0]["origin"] == "user"
    assert document["timeline"][0]["description"] == "Add Urban Arrow"


def test_a_pending_proposal_shows_as_a_card_and_changes_nothing(
    client: TestClient, decision: str
) -> None:
    conn = client.app.state.db
    changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Three to consider",
        drafts=[
            changes.ChangeDraft(
                kind="add_candidate",
                payload={"brand": "Riese & Müller", "model": "Load 75"},
                rationale="carries two kids and is serviceable here",
                certainty=0.8,
            ),
            changes.ChangeDraft(kind="add_candidate", payload={"model": "Babboe City"}),
        ],
    )
    conn.commit()

    document = api(client, "GET", f"/api/decisions/{decision}/document")
    assert document["candidates"] == []
    card = document["pending"][0]
    assert card["summary"] == "Three to consider"
    assert card["changes"][0]["rationale"].startswith("carries two kids")
    assert card["changes"][0]["certainty"] == 0.8


def test_applying_a_subset_leaves_the_card_open(client: TestClient, decision: str) -> None:
    conn = client.app.state.db
    changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Two",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"model": "Load 75"}),
            changes.ChangeDraft(kind="add_candidate", payload={"model": "Babboe City"}),
        ],
    )
    conn.commit()
    card = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]
    first = card["changes"][0]["id"]

    result = api(
        client, "POST", f"/api/changesets/{card['id']}/apply", json={"change_ids": [first]}
    )
    assert result["state"] == "partial"
    assert result["problems"] == {}
    # The scorecard comes back with the answer, so the page needs no second call.
    assert len(result["scorecard"]["ranked"]) == 1

    still = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]
    assert [c["state"] for c in still["changes"]] == ["applied", "pending"]


def test_a_change_the_document_outgrew_is_named_not_swallowed(
    client: TestClient, decision: str
) -> None:
    conn = client.app.state.db
    cid = api(client, "POST", f"/api/decisions/{decision}/candidates", json={"model": "Load 75"})[
        "id"
    ]
    changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Specs",
        drafts=[
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={"candidate_id": cid, "attribute_key": "range_km", "raw_text": "60 km"},
            ),
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={"candidate_id": cid, "attribute_key": "removed", "raw_text": "9"},
            ),
        ],
    )
    conn.commit()
    card = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]

    result = api(client, "POST", f"/api/changesets/{card['id']}/apply", json={})
    assert len(result["problems"]) == 1
    assert "removed" in next(iter(result["problems"].values()))
    entry = next(e for e in result["scorecard"]["ranked"] if e["candidate_id"] == cid)
    assert entry["cells"]["range_km"]["display"] == "60 km", "the valid sibling still landed"


def test_reject_closes_the_card_without_touching_the_document(
    client: TestClient, decision: str
) -> None:
    conn = client.app.state.db
    changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="One",
        drafts=[changes.ChangeDraft(kind="add_candidate", payload={"model": "Babboe City"})],
    )
    conn.commit()
    card = api(client, "GET", f"/api/decisions/{decision}/document")["pending"][0]

    assert (
        api(client, "POST", f"/api/changesets/{card['id']}/reject", json={})["state"] == "rejected"
    )
    document = api(client, "GET", f"/api/decisions/{decision}/document")
    assert document["candidates"] == []
    assert document["pending"] == []


def test_undo_puts_a_typo_back(client: TestClient, decision: str) -> None:
    """Undo is for your own edits too, which is most of why they go through the
    same machinery as the assistant's."""
    cid = api(client, "POST", f"/api/decisions/{decision}/candidates", json={"model": "Load 75"})[
        "id"
    ]
    api(client, "PUT", f"/api/candidates/{cid}/specs/range_km", json={"raw_text": "60 km"})
    typo = api(client, "PUT", f"/api/candidates/{cid}/specs/range_km", json={"raw_text": "600 km"})

    reverted = api(client, "POST", f"/api/changesets/{typo['changeset_id']}/revert")
    entry = next(e for e in reverted["scorecard"]["ranked"] if e["candidate_id"] == cid)
    assert entry["cells"]["range_km"]["display"] == "60 km"
    assert reverted["state"] == "reverted"


def test_reverting_a_pending_changeset_is_a_conflict_not_a_500(
    client: TestClient, decision: str
) -> None:
    conn = client.app.state.db
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="One",
        drafts=[changes.ChangeDraft(kind="add_candidate", payload={"model": "Babboe City"})],
    )
    conn.commit()
    response = client.post(f"/api/changesets/{changeset_id}/revert", headers=HEADERS)
    assert response.status_code == 409
    assert "nothing applied" in response.json()["detail"]


def test_an_unknown_changeset_is_404(client: TestClient) -> None:
    assert client.post("/api/changesets/9999/apply", headers=HEADERS, json={}).status_code == 404
