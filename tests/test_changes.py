"""The diff layer: propose, apply some, reject the rest, and undo.

The property worth being strict about is the last one. An undo that
*reconstructs* prior state is a second implementation of every change kind, and
it drifts. These tests assert the stored row comes back byte-identical.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from typing import Any

import pytest

from shortlist import changes, store
from shortlist.changes import kinds
from shortlist.changes.kinds import ChangeRejected


@pytest.fixture
def decision(conn: sqlite3.Connection) -> str:
    with conn:
        did = store.create_decision(conn, title="Headphones", brief="under 3000 kr")
    changes.user_edit(
        conn,
        did,
        kind="add_attribute",
        payload={
            "key": "battery_h",
            "label": "Battery",
            "unit": "h",
            "datatype": "number",
            "direction": "higher_better",
        },
    )
    changes.user_edit(
        conn,
        did,
        kind="set_criterion",
        payload={"key": "battery_h", "label": "Battery", "weight": 8, "attribute_key": "battery_h"},
    )
    changes.user_edit(
        conn, did, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    return did


def candidate_id(conn: sqlite3.Connection, did: str) -> int:
    return int(store.list_candidates(conn, did)[0]["id"])


def spec_row(conn: sqlite3.Connection, cid: int) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM spec_values v JOIN spec_attributes a ON a.id = v.attribute_id "
        "WHERE v.candidate_id = ? AND a.key = 'battery_h'",
        (cid,),
    ).fetchone()
    return dict(row)


def version(conn: sqlite3.Connection, did: str) -> int:
    return int(store.get_decision(conn, did)["document_version"])  # type: ignore[index]


# ── proposing ────────────────────────────────────────────────────────────────


def test_a_proposal_writes_nothing_to_the_document(conn: sqlite3.Connection, decision: str) -> None:
    """The load-bearing property: proposing is not a weakened form of writing."""
    before_version = version(conn, decision)
    before_count = len(store.list_candidates(conn, decision))

    changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Two more to consider",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"}),
            changes.ChangeDraft(
                kind="add_candidate", payload={"brand": "Sennheiser", "model": "M4"}
            ),
        ],
    )
    assert len(store.list_candidates(conn, decision)) == before_count
    assert version(conn, decision) == before_version

    pending = changes.list_changesets(conn, decision, state="pending")
    assert len(pending) == 1
    assert [c["state"] for c in pending[0]["changes"]] == ["pending", "pending"]
    # Each row carries a description so a card renders without re-deriving it.
    assert pending[0]["changes"][0]["description"] == "Add Bose QC"


def test_an_unknown_kind_is_refused_at_propose_time(
    conn: sqlite3.Connection, decision: str
) -> None:
    with pytest.raises(ValueError, match="unknown change kind"):
        changes.propose(
            conn,
            decision,
            origin="assistant",
            summary="?",
            drafts=[changes.ChangeDraft(kind="drop_database", payload={})],
        )


def test_an_empty_changeset_is_not_a_proposal(conn: sqlite3.Connection, decision: str) -> None:
    with pytest.raises(ValueError, match="no changes"):
        changes.propose(conn, decision, origin="assistant", summary="", drafts=[])


# ── applying ─────────────────────────────────────────────────────────────────


def test_apply_lands_everything_and_bumps_the_version_once(
    conn: sqlite3.Connection, decision: str
) -> None:
    before = version(conn, decision)
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Two more",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"}),
            changes.ChangeDraft(
                kind="add_candidate", payload={"brand": "Sennheiser", "model": "M4"}
            ),
        ],
    )
    result = changes.apply_changeset(conn, decision, changeset_id)
    assert result.state == "applied"
    assert len(result.applied) == 2
    assert len(store.list_candidates(conn, decision)) == 3
    # One version per operation, not per change: the number is what a turn
    # records as "what I was looking at", so it counts edits, not rows.
    assert version(conn, decision) == before + 1


def test_a_partial_apply_leaves_the_rest_pending(conn: sqlite3.Connection, decision: str) -> None:
    """The common case: an extraction proposes a dozen cells and one is wrong."""
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Two more",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"}),
            changes.ChangeDraft(
                kind="add_candidate", payload={"brand": "Sennheiser", "model": "M4"}
            ),
        ],
    )
    pending = changes.list_changesets(conn, decision, state="pending")[0]
    first = pending["changes"][0]["id"]

    result = changes.apply_changeset(conn, decision, changeset_id, change_ids=[first])
    assert result.state == "partial"
    models = {c["model"] for c in store.list_candidates(conn, decision)}
    assert "QC" in models and "M4" not in models

    still_pending = changes.list_changesets(conn, decision, state="partial")[0]
    states = [c["state"] for c in still_pending["changes"]]
    assert states == ["applied", "pending"]


def test_applying_a_changeset_twice_is_refused(conn: sqlite3.Connection, decision: str) -> None:
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="One",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"})
        ],
    )
    changes.apply_changeset(conn, decision, changeset_id)
    with pytest.raises(ChangeRejected, match="nothing pending"):
        changes.apply_changeset(conn, decision, changeset_id)


def test_a_stale_change_is_reported_not_silently_skipped(
    conn: sqlite3.Connection, decision: str
) -> None:
    """A proposal made against an older document must say so, loudly enough to
    read, while its still-valid siblings go through."""
    cid = candidate_id(conn, decision)
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Specs",
        drafts=[
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "30 h"},
            ),
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={"candidate_id": cid, "attribute_key": "gone", "raw_text": "12"},
            ),
        ],
    )
    result = changes.apply_changeset(conn, decision, changeset_id)
    assert len(result.applied) == 1
    assert "gone" in next(iter(result.problems.values()))
    assert spec_row(conn, cid)["value_num"] == 30.0


def test_an_apply_is_atomic(
    conn: sqlite3.Connection, decision: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A half-landed changeset with no record of which half is worse than a
    refused one, so an unexpected failure rolls the whole apply back."""
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Two",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"}),
            changes.ChangeDraft(
                kind="add_candidate", payload={"brand": "Sennheiser", "model": "M4"}
            ),
        ],
    )
    original = kinds.KINDS["add_candidate"]
    calls = {"n": 0}

    def explode(c: sqlite3.Connection, d: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk on fire")
        return original.apply(c, d, payload)

    patched = dict(kinds.KINDS)
    patched["add_candidate"] = dataclasses.replace(original, apply=explode)
    monkeypatch.setattr(kinds, "KINDS", patched)
    with pytest.raises(RuntimeError, match="disk on fire"):
        changes.apply_changeset(conn, decision, changeset_id)

    # Neither candidate landed, and the first one's success was rolled back too.
    assert len(store.list_candidates(conn, decision)) == 1


# ── rejecting ────────────────────────────────────────────────────────────────


def test_reject_leaves_the_document_alone_but_keeps_the_record(
    conn: sqlite3.Connection, decision: str
) -> None:
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="One",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"})
        ],
    )
    result = changes.reject_changeset(conn, decision, changeset_id)
    assert result.state == "rejected"
    assert len(store.list_candidates(conn, decision)) == 1
    # A declined proposal is information; it is not deleted.
    stored = changes.list_changesets(conn, decision)[0]
    assert stored["changes"][0]["state"] == "rejected"


# ── reverting ────────────────────────────────────────────────────────────────


def test_revert_restores_a_spec_value_byte_for_byte(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate_id(conn, decision)
    changes.user_edit(
        conn,
        decision,
        kind="set_spec_value",
        payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "30 h"},
    )
    before = spec_row(conn, cid)

    result = changes.user_edit(
        conn,
        decision,
        kind="set_spec_value",
        payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "24 h"},
    )
    assert spec_row(conn, cid)["value_num"] == 24.0

    changes.revert_changeset(conn, decision, result.changeset_id)
    after = spec_row(conn, cid)
    # Everything but the bookkeeping timestamp, which necessarily moves.
    ignore = {"updated_at"}
    assert {k: v for k, v in after.items() if k not in ignore} == {
        k: v for k, v in before.items() if k not in ignore
    }


def test_revert_of_an_insert_removes_it_and_its_dependents(
    conn: sqlite3.Connection, decision: str
) -> None:
    result = changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Bose", "model": "QC"}
    )
    added = next(c for c in store.list_candidates(conn, decision) if c["model"] == "QC")
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM spec_values WHERE candidate_id = ?", (added["id"],)
        ).fetchone()[0]
        == 1
    )

    changes.revert_changeset(conn, decision, result.changeset_id)
    assert "QC" not in {c["model"] for c in store.list_candidates(conn, decision)}
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM spec_values WHERE candidate_id = ?", (added["id"],)
        ).fetchone()[0]
        == 0
    )


def test_revert_of_a_status_change_puts_the_old_status_back(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate_id(conn, decision)
    result = changes.user_edit(
        conn,
        decision,
        kind="set_candidate_status",
        payload={"candidate_id": cid, "status": "rejected", "reject_reason": "too heavy"},
    )
    assert store.list_candidates(conn, decision) == []

    changes.revert_changeset(conn, decision, result.changeset_id)
    revived = store.list_candidates(conn, decision)[0]
    assert revived["status"] == "accepted"
    assert revived["reject_reason"] is None


def test_revert_undoes_in_reverse_order(conn: sqlite3.Connection, decision: str) -> None:
    """Two edits to one cell in one changeset: undoing them forwards would leave
    the *first* value standing, not the original."""
    cid = candidate_id(conn, decision)
    changes.user_edit(
        conn,
        decision,
        kind="set_spec_value",
        payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "10 h"},
    )
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="Twice",
        drafts=[
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "20 h"},
            ),
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "30 h"},
            ),
        ],
    )
    changes.apply_changeset(conn, decision, changeset_id)
    assert spec_row(conn, cid)["value_num"] == 30.0

    changes.revert_changeset(conn, decision, changeset_id)
    assert spec_row(conn, cid)["value_num"] == 10.0, "reverted to before the changeset, not mid-way"


def test_reverting_nothing_is_refused(conn: sqlite3.Connection, decision: str) -> None:
    changeset_id = changes.propose(
        conn,
        decision,
        origin="assistant",
        summary="One",
        drafts=[
            changes.ChangeDraft(kind="add_candidate", payload={"brand": "Bose", "model": "QC"})
        ],
    )
    with pytest.raises(ChangeRejected, match="nothing applied"):
        changes.revert_changeset(conn, decision, changeset_id)


def test_re_adding_a_rejected_candidate_revives_it_rather_than_duplicating(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate_id(conn, decision)
    changes.user_edit(
        conn,
        decision,
        kind="set_candidate_status",
        payload={"candidate_id": cid, "status": "rejected", "reject_reason": "no"},
    )
    changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    live = store.list_candidates(conn, decision)
    assert len(live) == 1 and live[0]["id"] == cid, "reconsidering is not a duplicate"


# ── the timeline ─────────────────────────────────────────────────────────────


def test_the_timeline_explains_every_value_including_hand_edits(
    conn: sqlite3.Connection, decision: str
) -> None:
    cid = candidate_id(conn, decision)
    changes.user_edit(
        conn,
        decision,
        kind="set_spec_value",
        payload={"candidate_id": cid, "attribute_key": "battery_h", "raw_text": "30 h"},
    )
    entries = changes.timeline(conn, decision)
    assert entries[0]["origin"] == "user"
    assert "battery_h = 30 h" in entries[0]["description"]
    # And the fixture's own setup is in there too — nothing reaches the document
    # without leaving a line.
    kinds_seen = {e["kind"] for e in entries}
    assert {"add_attribute", "set_criterion", "add_candidate", "set_spec_value"} <= kinds_seen


def test_a_reverted_change_stays_in_the_timeline_marked_as_such(
    conn: sqlite3.Connection, decision: str
) -> None:
    result = changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Bose", "model": "QC"}
    )
    changes.revert_changeset(conn, decision, result.changeset_id)
    reverted = [e for e in changes.timeline(conn, decision) if e["state"] == "reverted"]
    assert len(reverted) == 1
    assert reverted[0]["description"] == "Add Bose QC"
