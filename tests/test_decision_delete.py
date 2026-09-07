"""Removing a decision: archive (reversible) and delete (not).

The interesting assertion is not that the rows go — one cascading DELETE does
that — but that the two ledgers stay. A monthly credit cap you can reset by
deleting the decision that spent the credits is not a cap.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from shortlist import store
from shortlist.api.app import create_app
from shortlist.config import Settings
from shortlist.utils import iso_now

HEAD = {"X-API-Key": "test-key"}


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _populated(conn: sqlite3.Connection) -> str:
    """A decision with something in every table a delete has to reach."""
    did = store.create_decision(conn, title="Headphones", brief="under 3000 kr")
    thread = conn.execute("SELECT id FROM threads WHERE decision_id = ?", (did,)).fetchone()["id"]
    conn.execute(
        "INSERT INTO turns (thread_id, role, content, document_version, created_at) "
        "VALUES (?,?,?,?,?)",
        (thread, "user", "find me some", 0, iso_now()),
    )
    attribute = store.add_attribute(
        conn,
        did,
        key="weight",
        label="Weight",
        datatype="number",
        unit="g",
        dimension="mass",
        direction="lower_better",
    )
    candidate = store.add_candidate(conn, did, brand="Sony", model="WH-1000XM5")
    conn.execute(
        "INSERT INTO price_history (candidate_id, method, price_min, price_max, observed_at) "
        "VALUES (?,?,?,?,?)",
        (candidate, "jsonld", 2450.0, 2450.0, iso_now()),
    )
    # The ledgers, which must survive.
    conn.execute(
        "INSERT INTO search_calls (provider, query, decision_id, credits, month, created_at) "
        "VALUES (?,?,?,?,?,?)",
        ("tavily", "bästa hörlurar", did, 1, "2026-09", iso_now()),
    )
    conn.execute(
        "INSERT INTO metric_events (kind, decision_id, value, created_at) VALUES (?,?,?,?)",
        ("llm_call", did, 1.0, iso_now()),
    )
    conn.commit()
    assert attribute and candidate
    return did


def test_delete_removes_the_decision_and_everything_under_it(
    client: TestClient, conn: sqlite3.Connection
) -> None:
    did = _populated(client.app.state.db)

    response = client.delete(f"/api/decisions/{did}", headers=HEAD)
    assert response.status_code == 200
    removed = response.json()["removed"]
    assert removed["candidates"] == 1
    assert removed["turns"] == 1
    assert removed["prices"] == 1
    assert removed["attributes"] == 1

    db = client.app.state.db
    assert db.execute("SELECT COUNT(*) c FROM decisions WHERE id = ?", (did,)).fetchone()["c"] == 0
    for table in ("candidates", "spec_attributes", "changesets", "sources", "threads"):
        count = db.execute(f"SELECT COUNT(*) c FROM {table} WHERE decision_id = ?", (did,))
        assert count.fetchone()["c"] == 0, table
    # The cascade has to reach the grandchildren too, not just the direct rows.
    assert db.execute("SELECT COUNT(*) c FROM price_history").fetchone()["c"] == 0
    assert db.execute("SELECT COUNT(*) c FROM turns").fetchone()["c"] == 0
    assert db.execute("SELECT COUNT(*) c FROM spec_values").fetchone()["c"] == 0


def test_deleting_a_decision_does_not_refund_its_credits(client: TestClient) -> None:
    """The spend really happened. Tidying up must not move the monthly cap."""
    did = _populated(client.app.state.db)
    client.delete(f"/api/decisions/{did}", headers=HEAD)

    db = client.app.state.db
    assert db.execute("SELECT COUNT(*) c FROM search_calls").fetchone()["c"] == 1
    assert db.execute("SELECT COUNT(*) c FROM metric_events").fetchone()["c"] == 1


def test_deleting_something_that_is_not_there_is_a_404(client: TestClient) -> None:
    assert client.delete("/api/decisions/nope-1234", headers=HEAD).status_code == 404


def test_delete_needs_the_api_key(client: TestClient) -> None:
    did = _populated(client.app.state.db)
    assert client.delete(f"/api/decisions/{did}").status_code == 401
    assert client.app.state.db.execute("SELECT COUNT(*) c FROM decisions").fetchone()["c"] == 1


def test_archive_hides_it_and_restore_brings_it_back(client: TestClient) -> None:
    did = _populated(client.app.state.db)

    assert client.post(f"/api/decisions/{did}/archive", headers=HEAD).status_code == 200
    assert [d["id"] for d in client.get("/api/decisions", headers=HEAD).json()] == []
    assert [d["id"] for d in client.get("/api/decisions/archived", headers=HEAD).json()] == [did]
    # Nothing was destroyed, which is the whole point of offering it.
    assert (
        client.app.state.db.execute(
            "SELECT COUNT(*) c FROM candidates WHERE decision_id = ?", (did,)
        ).fetchone()["c"]
        == 1
    )

    client.post(f"/api/decisions/{did}/archive?restore=true", headers=HEAD)
    assert [d["id"] for d in client.get("/api/decisions", headers=HEAD).json()] == [did]


def test_the_list_reports_what_a_row_would_take_with_it(client: TestClient) -> None:
    """The confirm dialog is only honest if these counts are."""
    _populated(client.app.state.db)
    row = client.get("/api/decisions", headers=HEAD).json()[0]
    assert row["candidate_count"] == 1
    assert row["turn_count"] == 1, "tool rows are not messages the person wrote or read"
