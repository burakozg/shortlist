"""Proposing, applying, rejecting and reverting changesets.

Transactions live here, not in `store`. An apply is all-or-nothing over the
changes it was asked for: a proposal that is half-landed, with no record of
which half, is worse than one that was refused.

`document_version` moves once per *operation*, not once per change. It is the
number a turn records as "what I was reasoning against", so it should count
edits the reader would recognise as edits.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from ..logging_setup import get_logger
from ..utils import iso_now
from . import kinds as kinds_module
from .kinds import ChangeRejected

# Resolved through the module on every lookup, never bound at import. A
# module-level `from .kinds import KINDS` captures the dict object once, so
# substituting the registry — a test double, a future runtime extension — would
# leave this pointing at the original and the substitution would be silently
# ineffective. vault_ask/web.py carries the same note for the same reason.

log = get_logger(__name__)


@dataclass(slots=True)
class ChangeDraft:
    """One proposed edit, before it has an id or a place in a changeset."""

    kind: str
    payload: dict[str, Any]
    rationale: str = ""
    source_id: int | None = None
    certainty: float = 0.0
    #: Filled in from the registry at propose time so a card can be rendered
    #: without re-deriving it.
    description: str = field(default="", repr=False)


@dataclass(frozen=True, slots=True)
class ApplyResult:
    changeset_id: int
    applied: tuple[int, ...]
    rejected: tuple[int, ...]
    #: change id -> why it could not be applied.
    problems: dict[int, str]
    document_version: int
    state: str


def _bump_version(conn: sqlite3.Connection, did: str) -> int:
    conn.execute(
        "UPDATE decisions SET document_version = document_version + 1, updated_at = ? WHERE id = ?",
        (iso_now(), did),
    )
    row = conn.execute("SELECT document_version FROM decisions WHERE id = ?", (did,)).fetchone()
    return int(row["document_version"])


def propose(
    conn: sqlite3.Connection,
    did: str,
    *,
    origin: str,
    summary: str,
    drafts: list[ChangeDraft],
    turn_id: int | None = None,
) -> int:
    """Record a changeset as pending. Writes nothing to the document."""
    if not drafts:
        raise ValueError("a changeset with no changes is not a proposal")
    for draft in drafts:
        if draft.kind not in kinds_module.KINDS:
            raise ValueError(f"unknown change kind {draft.kind!r}")

    cursor = conn.execute(
        "INSERT INTO changesets (decision_id, turn_id, origin, state, summary, created_at) "
        "VALUES (?,?,?,'pending',?,?)",
        (did, turn_id, origin, summary, iso_now()),
    )
    changeset_id = int(cursor.lastrowid or 0)
    for seq, draft in enumerate(drafts):
        kind = kinds_module.KINDS[draft.kind]
        target_type, target_key = kind.target(conn, did, draft.payload)
        description = draft.description or kind.describe(conn, did, draft.payload)
        conn.execute(
            "INSERT INTO changes (changeset_id, seq, kind, target_type, target_key, "
            "payload_json, rationale, source_id, certainty, state) "
            "VALUES (?,?,?,?,?,?,?,?,?,'pending')",
            (
                changeset_id,
                seq,
                draft.kind,
                target_type,
                target_key,
                json.dumps({"payload": draft.payload, "description": description}),
                draft.rationale,
                draft.source_id,
                draft.certainty,
            ),
        )
    return changeset_id


def _payload_of(row: sqlite3.Row) -> dict[str, Any]:
    stored: dict[str, Any] = json.loads(row["payload_json"])
    return dict(stored["payload"])


def apply_changeset(
    conn: sqlite3.Connection,
    did: str,
    changeset_id: int,
    *,
    change_ids: list[int] | None = None,
) -> ApplyResult:
    """Apply some or all of a changeset, atomically.

    ``change_ids`` of None means all still-pending changes. Anything left
    pending after a partial apply stays pending: a card you took two rows from
    is still a card with rows on it.
    """
    rows = conn.execute(
        "SELECT * FROM changes WHERE changeset_id = ? AND state = 'pending' ORDER BY seq",
        (changeset_id,),
    ).fetchall()
    wanted = [r for r in rows if change_ids is None or int(r["id"]) in set(change_ids)]
    if not wanted:
        raise ChangeRejected("nothing pending to apply in this changeset")

    applied: list[int] = []
    problems: dict[int, str] = {}
    with conn:  # one transaction: all of these land, or none of them do
        for row in wanted:
            kind = kinds_module.KINDS[row["kind"]]
            payload = _payload_of(row)
            try:
                before = kind.capture(conn, did, payload)
                hints = kind.apply(conn, did, payload)
            except ChangeRejected as exc:
                # The document moved under the proposal. Record why and skip it
                # rather than failing the whole card — the other rows may still
                # be exactly right.
                problems[int(row["id"])] = str(exc)
                continue
            conn.execute(
                "UPDATE changes SET state = 'applied', before_json = ? WHERE id = ?",
                (json.dumps({"before": before, "hints": hints}), row["id"]),
            )
            applied.append(int(row["id"]))

        remaining = conn.execute(
            "SELECT COUNT(*) AS n FROM changes WHERE changeset_id = ? AND state = 'pending'",
            (changeset_id,),
        ).fetchone()["n"]
        state = "applied" if remaining == 0 else "partial"
        conn.execute(
            "UPDATE changesets SET state = ?, applied_at = ? WHERE id = ?",
            (state, iso_now(), changeset_id),
        )
        version = _bump_version(conn, did) if applied else _current_version(conn, did)

    log.info(
        "changes.applied",
        decision_id=did,
        changeset_id=changeset_id,
        applied=len(applied),
        skipped=len(problems),
        document_version=version,
    )
    return ApplyResult(
        changeset_id=changeset_id,
        applied=tuple(applied),
        rejected=(),
        problems=problems,
        document_version=version,
        state=state,
    )


def _current_version(conn: sqlite3.Connection, did: str) -> int:
    row = conn.execute("SELECT document_version FROM decisions WHERE id = ?", (did,)).fetchone()
    return int(row["document_version"]) if row else 0


def reject_changeset(
    conn: sqlite3.Connection, did: str, changeset_id: int, *, change_ids: list[int] | None = None
) -> ApplyResult:
    """Decline changes. The record stays — a rejected proposal is information."""
    with conn:
        if change_ids is None:
            conn.execute(
                "UPDATE changes SET state = 'rejected' "
                "WHERE changeset_id = ? AND state = 'pending'",
                (changeset_id,),
            )
        else:
            conn.executemany(
                "UPDATE changes SET state = 'rejected' WHERE id = ? AND state = 'pending'",
                [(cid,) for cid in change_ids],
            )
        remaining = conn.execute(
            "SELECT COUNT(*) AS n FROM changes WHERE changeset_id = ? AND state = 'pending'",
            (changeset_id,),
        ).fetchone()["n"]
        any_applied = conn.execute(
            "SELECT COUNT(*) AS n FROM changes WHERE changeset_id = ? AND state = 'applied'",
            (changeset_id,),
        ).fetchone()["n"]
        state = "partial" if remaining or any_applied else "rejected"
        conn.execute("UPDATE changesets SET state = ? WHERE id = ?", (state, changeset_id))
    return ApplyResult(
        changeset_id=changeset_id,
        applied=(),
        rejected=tuple(change_ids or []),
        problems={},
        document_version=_current_version(conn, did),
        state=state,
    )


def revert_changeset(conn: sqlite3.Connection, did: str, changeset_id: int) -> ApplyResult:
    """Undo everything this changeset applied, newest change first.

    Reverse order matters: two changes touching the same target must be undone
    in the opposite order to the one that produced them, or the second undo puts
    back a state the first had already replaced.
    """
    rows = conn.execute(
        "SELECT * FROM changes WHERE changeset_id = ? AND state = 'applied' ORDER BY seq DESC",
        (changeset_id,),
    ).fetchall()
    if not rows:
        raise ChangeRejected("nothing applied in this changeset to revert")

    reverted: list[int] = []
    with conn:
        for row in rows:
            kind = kinds_module.KINDS[row["kind"]]
            stored = json.loads(row["before_json"] or "{}")
            kind.restore(conn, did, stored.get("before"), stored.get("hints", {}), _payload_of(row))
            conn.execute("UPDATE changes SET state = 'reverted' WHERE id = ?", (row["id"],))
            reverted.append(int(row["id"]))
        conn.execute("UPDATE changesets SET state = 'reverted' WHERE id = ?", (changeset_id,))
        version = _bump_version(conn, did)

    log.info("changes.reverted", decision_id=did, changeset_id=changeset_id, changes=len(reverted))
    return ApplyResult(
        changeset_id=changeset_id,
        applied=(),
        rejected=tuple(reverted),
        problems={},
        document_version=version,
        state="reverted",
    )


def user_edit(
    conn: sqlite3.Connection,
    did: str,
    *,
    kind: str,
    payload: dict[str, Any],
    rationale: str = "",
) -> ApplyResult:
    """One edit made by the person, recorded and applied in a single step.

    Your own edits go through the same machinery as the assistant's proposals —
    not because they need approving, but because it means one timeline explains
    every value in the document, and the undo works for your typos too.
    """
    changeset_id = propose(
        conn,
        did,
        origin="user",
        summary=kinds_module.KINDS[kind].describe(conn, did, payload),
        drafts=[ChangeDraft(kind=kind, payload=payload, rationale=rationale, certainty=1.0)],
    )
    return apply_changeset(conn, did, changeset_id)


# ── reading ──────────────────────────────────────────────────────────────────


def _render(conn: sqlite3.Connection, changeset: sqlite3.Row) -> dict[str, Any]:
    changes = []
    for row in conn.execute(
        "SELECT * FROM changes WHERE changeset_id = ? ORDER BY seq", (changeset["id"],)
    ):
        stored = json.loads(row["payload_json"])
        changes.append(
            {
                "id": int(row["id"]),
                "kind": row["kind"],
                "target_type": row["target_type"],
                "target_key": row["target_key"],
                "description": stored.get("description", ""),
                "payload": stored.get("payload", {}),
                "rationale": row["rationale"],
                "source_id": row["source_id"],
                "certainty": row["certainty"],
                "state": row["state"],
            }
        )
    return {
        "id": int(changeset["id"]),
        "origin": changeset["origin"],
        "state": changeset["state"],
        "summary": changeset["summary"],
        "turn_id": changeset["turn_id"],
        "created_at": changeset["created_at"],
        "applied_at": changeset["applied_at"],
        "changes": changes,
    }


def list_changesets(
    conn: sqlite3.Connection, did: str, *, state: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    if state:
        rows = conn.execute(
            "SELECT * FROM changesets WHERE decision_id = ? AND state = ? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (did, state, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM changesets WHERE decision_id = ? ORDER BY created_at DESC, id DESC "
            "LIMIT ?",
            (did, limit),
        ).fetchall()
    return [_render(conn, row) for row in rows]


def open_changesets(conn: sqlite3.Connection, did: str) -> list[dict[str, Any]]:
    """Changesets that still have something to act on.

    Defined by their *rows*, not by the changeset's own state. Selecting on
    `state = 'pending'` looked equivalent and was not: a partial apply moves the
    changeset to 'partial', so a card you took two rows from vanished from the
    page with its remaining rows still waiting — unreachable, and looking as
    though they had been applied.
    """
    rows = conn.execute(
        "SELECT cs.* FROM changesets cs "
        "WHERE cs.decision_id = ? AND EXISTS ("
        "  SELECT 1 FROM changes c WHERE c.changeset_id = cs.id AND c.state = 'pending') "
        "ORDER BY cs.created_at, cs.id",
        (did,),
    ).fetchall()
    return [_render(conn, row) for row in rows]


def timeline(conn: sqlite3.Connection, did: str, *, limit: int = 40) -> list[dict[str, Any]]:
    """What changed, when, and which turn proposed it — newest first."""
    rows = conn.execute(
        "SELECT c.id, c.kind, c.state, c.payload_json, c.rationale, cs.id AS changeset_id, "
        "       cs.origin, cs.applied_at, cs.turn_id "
        "FROM changes c JOIN changesets cs ON cs.id = c.changeset_id "
        "WHERE cs.decision_id = ? AND c.state IN ('applied','reverted') "
        # `applied_at` alone is not an ordering: timestamps are second-resolution
        # and a handful of edits routinely land inside one second, which left
        # the timeline in whatever order SQLite felt like. The changeset id
        # breaks the tie monotonically.
        "ORDER BY cs.applied_at DESC, cs.id DESC, c.seq DESC LIMIT ?",
        (did, limit),
    ).fetchall()
    return [
        {
            "change_id": int(row["id"]),
            "changeset_id": int(row["changeset_id"]),
            "kind": row["kind"],
            "state": row["state"],
            "origin": row["origin"],
            "description": json.loads(row["payload_json"]).get("description", ""),
            "rationale": row["rationale"],
            "at": row["applied_at"],
            "turn_id": row["turn_id"],
        }
        for row in rows
    ]
