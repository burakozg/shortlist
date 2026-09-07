"""Reads and writes over the SQLite schema.

Plain functions taking a connection, not a repository object: there is one
database, one process and one connection, and an abstraction over that would be
ceremony. Everything returns dicts or the `decide.scoring` dataclasses, so the
API layer does no SQL and the scoring layer does no I/O.

The one rule enforced here rather than left to callers: **a candidate always has
a row for every attribute on the sheet.** `ensure_spec_rows` is called wherever
either side of that pair is created, so "we never looked" and "it does not
apply" stay distinguishable in the table instead of both rendering as a gap.

**Nothing here commits.** These are statements; transactions belong to the
caller, which is almost always `changes.service`. A store function that
committed made a partial apply impossible to roll back — half a changeset would
land and the other half would not, with no way to tell afterwards which.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

from .decide import staleness
from .decide.scoring import Constraint, Criterion, Observation, Status
from .utils import content_hash, decision_id, iso_now, slugify


def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(row) for row in cursor.fetchall()]


# ── decisions ────────────────────────────────────────────────────────────────


def create_decision(
    conn: sqlite3.Connection, *, title: str, brief: str, unknown_policy: str = "neutral"
) -> str:
    now = iso_now()
    did = decision_id(title)
    conn.execute(
        "INSERT INTO decisions (id, title, brief_text, brief_hash, unknown_policy, "
        "created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (did, title, brief, content_hash(brief), unknown_policy, now, now),
    )
    conn.execute("INSERT INTO threads (decision_id, created_at) VALUES (?,?)", (did, now))
    return did


def list_decisions(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT d.*, "
            "  (SELECT COUNT(*) FROM candidates c "
            "   WHERE c.decision_id = d.id AND c.status != 'rejected') AS candidate_count "
            "  , (SELECT COUNT(*) FROM turns t JOIN threads th ON th.id = t.thread_id "
            "     WHERE th.decision_id = d.id AND t.role != 'tool') AS turn_count "
            "FROM decisions d WHERE d.status != 'archived' "
            "ORDER BY d.updated_at DESC"
        )
    )


def get_decision(conn: sqlite3.Connection, did: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM decisions WHERE id = ?", (did,)).fetchone()
    return dict(row) if row else None


def list_archived_decisions(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return _rows(
        conn.execute("SELECT * FROM decisions WHERE status = 'archived' ORDER BY updated_at DESC")
    )


def set_decision_status(conn: sqlite3.Connection, did: str, status: str) -> bool:
    """Archive or restore. Reversible, and nothing is destroyed — a decision you
    have finished with should leave the list without leaving the database."""
    cursor = conn.execute(
        "UPDATE decisions SET status = ?, updated_at = ? WHERE id = ?", (status, iso_now(), did)
    )
    return cursor.rowcount > 0


#: What a delete takes with it, counted before the row goes so the API can say.
#: `search_calls` and `metric_events` are deliberately absent: they have no
#: foreign key to `decisions` and they survive, because the credits and the
#: tokens were really spent and the monthly cap must not reset because you
#: tidied up a test run.
_DELETE_COUNTS: dict[str, str] = {
    "candidates": "SELECT COUNT(*) FROM candidates WHERE decision_id = ?",
    "attributes": "SELECT COUNT(*) FROM spec_attributes WHERE decision_id = ?",
    "turns": (
        "SELECT COUNT(*) FROM turns t JOIN threads th ON th.id = t.thread_id "
        "WHERE th.decision_id = ?"
    ),
    "sources": "SELECT COUNT(*) FROM sources WHERE decision_id = ?",
    "prices": (
        "SELECT COUNT(*) FROM price_history p JOIN candidates c ON c.id = p.candidate_id "
        "WHERE c.decision_id = ?"
    ),
    "changesets": "SELECT COUNT(*) FROM changesets WHERE decision_id = ?",
}


def delete_decision(conn: sqlite3.Connection, did: str) -> dict[str, int] | None:
    """Delete a decision and everything hanging off it. None if there is no such
    decision.

    One statement does it: every table that references `decisions` declares
    ON DELETE CASCADE, and `db.connect` turns foreign keys on, so the chain runs
    all the way down to `spec_value_sources` and `run_steps`. Counting first is
    not bookkeeping — it is what lets the caller say what was removed, which is
    the only apology available for an irreversible button.
    """
    if conn.execute("SELECT 1 FROM decisions WHERE id = ?", (did,)).fetchone() is None:
        return None
    removed = {
        name: int(conn.execute(sql, (did,)).fetchone()[0]) for name, sql in _DELETE_COUNTS.items()
    }
    conn.execute("DELETE FROM decisions WHERE id = ?", (did,))
    return removed


def touch_decision(conn: sqlite3.Connection, did: str) -> None:
    conn.execute("UPDATE decisions SET updated_at = ? WHERE id = ?", (iso_now(), did))


# ── the standing profile ─────────────────────────────────────────────────────


def list_profile_prefs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return _rows(
        conn.execute("SELECT * FROM profile_prefs WHERE active = 1 ORDER BY weight DESC, key")
    )


# ── the spec sheet ───────────────────────────────────────────────────────────


def list_attributes(conn: sqlite3.Connection, did: str) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT * FROM spec_attributes WHERE decision_id = ? AND active = 1 "
            "ORDER BY sort_order, id",
            (did,),
        )
    )


def add_attribute(
    conn: sqlite3.Connection,
    did: str,
    *,
    key: str,
    label: str,
    datatype: str,
    unit: str | None = None,
    dimension: str = "none",
    direction: str = "none",
    description: str = "",
    enum_values: Sequence[str] | None = None,
    extraction_hint: str = "",
    added_by: str = "user",
    sort_order: int | None = None,
) -> int:
    now = iso_now()
    if sort_order is None:
        row = conn.execute(
            "SELECT COALESCE(MAX(sort_order), -1) + 1 AS n FROM spec_attributes "
            "WHERE decision_id = ?",
            (did,),
        ).fetchone()
        sort_order = int(row["n"])
    cursor = conn.execute(
        "INSERT INTO spec_attributes (decision_id, key, label, description, datatype, unit, "
        "dimension, direction, enum_values, extraction_hint, added_by, sort_order, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            did,
            key,
            label,
            description,
            datatype,
            unit,
            dimension,
            direction,
            json.dumps(list(enum_values)) if enum_values else None,
            extraction_hint,
            added_by,
            sort_order,
            now,
        ),
    )
    attribute_id = int(cursor.lastrowid or 0)
    # Every existing candidate immediately has a row for the new attribute —
    # 'unknown', flagged for backfill, rather than an absence.
    for candidate in list_candidates(conn, did):
        _ensure_cell(conn, candidate["id"], attribute_id, needs_backfill=True)
    touch_decision(conn, did)
    return attribute_id


def _ensure_cell(
    conn: sqlite3.Connection, candidate_id: int, attribute_id: int, *, needs_backfill: bool = False
) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO spec_values "
        "(candidate_id, attribute_id, status, needs_backfill, updated_at) "
        "VALUES (?,?, 'unknown', ?, ?)",
        (candidate_id, attribute_id, 1 if needs_backfill else 0, iso_now()),
    )


def ensure_spec_rows(conn: sqlite3.Connection, did: str) -> None:
    """Every (candidate, attribute) pair has a row. Idempotent, cheap, and the
    reason the comparison table is never ragged."""
    attributes = [a["id"] for a in list_attributes(conn, did)]
    for candidate in list_candidates(conn, did):
        for attribute_id in attributes:
            _ensure_cell(conn, candidate["id"], attribute_id)


# ── criteria and constraints ─────────────────────────────────────────────────


def list_criteria(conn: sqlite3.Connection, did: str) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT * FROM criteria WHERE decision_id = ? AND active = 1 ORDER BY weight DESC, id",
            (did,),
        )
    )


def upsert_criterion(
    conn: sqlite3.Connection,
    did: str,
    *,
    key: str,
    label: str,
    weight: int,
    kind: str = "attribute",
    attribute_key: str | None = None,
    direction: str = "higher_better",
    target_value: float | None = None,
    tolerance: float | None = None,
    preferred_order: Sequence[str] | None = None,
    description: str = "",
    origin: str = "user",
) -> None:
    now = iso_now()
    conn.execute(
        "INSERT INTO criteria (decision_id, key, label, description, kind, attribute_key, "
        "direction, target_value, tolerance, preferred_order, weight, origin, "
        "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(decision_id, key) DO UPDATE SET "
        "  label=excluded.label, description=excluded.description, kind=excluded.kind, "
        "  attribute_key=excluded.attribute_key, direction=excluded.direction, "
        "  target_value=excluded.target_value, tolerance=excluded.tolerance, "
        "  preferred_order=excluded.preferred_order, weight=excluded.weight, "
        "  active=1, updated_at=excluded.updated_at",
        (
            did,
            key,
            label,
            description,
            kind,
            attribute_key,
            direction,
            target_value,
            tolerance,
            json.dumps(list(preferred_order)) if preferred_order else None,
            weight,
            origin,
            now,
            now,
        ),
    )


def set_weights(
    conn: sqlite3.Connection, did: str, weights: Mapping[str, int], note: str = ""
) -> None:
    """Persist slider positions, and record the move.

    The history row is the point: "why did I pick this" has to survive the next
    time someone drags a slider to see what happens.
    """
    for key, weight in weights.items():
        conn.execute(
            "UPDATE criteria SET weight = ?, updated_at = ? WHERE decision_id = ? AND key = ?",
            (max(0, min(10, int(weight))), iso_now(), did, key),
        )
    conn.execute(
        "INSERT INTO criteria_history (decision_id, weights, note, created_at) VALUES (?,?,?,?)",
        (did, json.dumps(dict(weights)), note, iso_now()),
    )
    touch_decision(conn, did)


def list_constraints(conn: sqlite3.Connection, did: str) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT * FROM constraints WHERE decision_id = ? AND active = 1 ORDER BY id", (did,)
        )
    )


def add_constraint(
    conn: sqlite3.Connection,
    did: str,
    *,
    label: str,
    subject: str,
    op: str,
    value_num: float | None = None,
    value_text: str | None = None,
    unit: str | None = None,
    hard: bool = True,
) -> int:
    cursor = conn.execute(
        "INSERT INTO constraints (decision_id, label, subject, op, value_num, value_text, unit, "
        "hard, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (did, label, subject, op, value_num, value_text, unit, 1 if hard else 0, iso_now()),
    )
    touch_decision(conn, did)
    return int(cursor.lastrowid or 0)


def list_overrides(conn: sqlite3.Connection, did: str) -> list[tuple[int, int]]:
    rows = conn.execute(
        "SELECT o.constraint_id, o.candidate_id FROM constraint_overrides o "
        "JOIN constraints c ON c.id = o.constraint_id WHERE c.decision_id = ?",
        (did,),
    ).fetchall()
    return [(int(r["constraint_id"]), int(r["candidate_id"])) for r in rows]


# ── candidates ───────────────────────────────────────────────────────────────


def list_candidates(
    conn: sqlite3.Connection, did: str, *, include_rejected: bool = False
) -> list[dict[str, Any]]:
    clause = "" if include_rejected else " AND status NOT IN ('rejected','merged')"
    return _rows(
        conn.execute(
            f"SELECT * FROM candidates WHERE decision_id = ?{clause} ORDER BY id",  # noqa: S608
            (did,),
        )
    )


def add_candidate(
    conn: sqlite3.Connection,
    did: str,
    *,
    brand: str,
    model: str,
    variant: str = "",
    origin: str = "user_name",
    status: str = "accepted",
    rationale: str = "",
    manufacturer_url: str | None = None,
) -> int:
    now = iso_now()
    identity = f"{slugify(brand) or 'unknown'}/{slugify(model)}"
    cursor = conn.execute(
        "INSERT INTO candidates (decision_id, brand, model, variant, identity_key, origin, "
        "status, rationale, manufacturer_url, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            did,
            brand,
            model,
            variant,
            identity,
            origin,
            status,
            rationale,
            manufacturer_url,
            now,
            now,
        ),
    )
    candidate_id = int(cursor.lastrowid or 0)
    for attribute in list_attributes(conn, did):
        _ensure_cell(conn, candidate_id, int(attribute["id"]))
    touch_decision(conn, did)
    return candidate_id


def set_candidate_status(
    conn: sqlite3.Connection, candidate_id: int, status: str, reason: str = ""
) -> None:
    conn.execute(
        "UPDATE candidates SET status = ?, reject_reason = ?, updated_at = ? WHERE id = ?",
        (status, reason or None, iso_now(), candidate_id),
    )


# ── spec values ──────────────────────────────────────────────────────────────


def set_spec_value(
    conn: sqlite3.Connection,
    *,
    candidate_id: int,
    attribute_id: int,
    status: str = "known",
    value_num: float | None = None,
    value_text: str | None = None,
    value_bool: bool | None = None,
    raw_text: str | None = None,
    raw_unit: str | None = None,
    normalize_error: str | None = None,
    certainty: float = 1.0,
    source_id: int | None = None,
    extracted_by: str = "manual",
    prompt_version: str = "",
    fetched_at: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO spec_values (candidate_id, attribute_id, status, value_num, value_text, "
        "value_bool, raw_text, raw_unit, normalize_error, certainty, source_id, extracted_by, "
        "prompt_version, fetched_at, needs_backfill, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?) "
        "ON CONFLICT(candidate_id, attribute_id) DO UPDATE SET "
        "  status=excluded.status, value_num=excluded.value_num, value_text=excluded.value_text, "
        "  value_bool=excluded.value_bool, raw_text=excluded.raw_text, raw_unit=excluded.raw_unit, "
        "  normalize_error=excluded.normalize_error, certainty=excluded.certainty, "
        "  source_id=excluded.source_id, extracted_by=excluded.extracted_by, "
        "  prompt_version=excluded.prompt_version, fetched_at=excluded.fetched_at, "
        "  needs_backfill=0, updated_at=excluded.updated_at",
        (
            candidate_id,
            attribute_id,
            status,
            value_num,
            value_text,
            None if value_bool is None else int(value_bool),
            raw_text,
            raw_unit,
            normalize_error,
            certainty,
            source_id,
            extracted_by,
            prompt_version,
            fetched_at or iso_now(),
            iso_now(),
        ),
    )


def spec_values(conn: sqlite3.Connection, did: str) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT v.*, a.key AS attribute_key, a.unit, a.datatype "
            "FROM spec_values v "
            "JOIN spec_attributes a ON a.id = v.attribute_id "
            "JOIN candidates c ON c.id = v.candidate_id "
            "WHERE a.decision_id = ? AND a.active = 1 AND c.status NOT IN ('rejected','merged')",
            (did,),
        )
    )


def count_pending_changes(conn: sqlite3.Connection, did: str) -> int:
    """Proposals still waiting. Told to the model so it does not pile more on."""
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM changes c JOIN changesets cs ON cs.id = c.changeset_id "
        "WHERE cs.decision_id = ? AND c.state = 'pending'",
        (did,),
    ).fetchone()
    return int(row["n"])


# ── assembling the scoring inputs ────────────────────────────────────────────


def _display(row: Mapping[str, Any]) -> str:
    """What the cell shows. The raw text wins when there is one.

    A page that printed "up to 30 h" should keep saying that, with 30 stored
    behind it for the arithmetic — collapsing it to "30 h" quietly drops the
    manufacturer's hedge.
    """
    if row["status"] in ("unknown", "not_applicable"):
        return "—" if row["status"] == "unknown" else "n/a"
    if row["raw_text"]:
        return str(row["raw_text"])
    if row["value_bool"] is not None:
        return "Ja" if row["value_bool"] else "Nej"
    if row["value_num"] is not None:
        number = float(row["value_num"])
        text = f"{number:g}"
        return f"{text} {row['unit']}" if row["unit"] else text
    return str(row["value_text"] or "—")


def build_observations(
    conn: sqlite3.Connection, did: str, *, stale_hours: Mapping[str, int] | None = None
) -> dict[int, dict[str, Observation]]:
    """candidate id -> criterion/attribute key -> a cell scoring can use."""
    thresholds = dict(stale_hours or staleness.STALE_HOURS)
    result: dict[int, dict[str, Observation]] = {}
    for row in spec_values(conn, did):
        stale = staleness.is_stale(row["fetched_at"], "spec", stale_hours=thresholds)
        # A hand-entered value is never stale: the person typing it is the
        # source, and asking them to re-confirm it every 180 days would be
        # theatre. Only fetched facts age.
        if row["extracted_by"] == "manual":
            stale = False
        # The column carries a CHECK constraint listing exactly the Status
        # literals, so the database guarantees what the annotation claims.
        status: Status = row["status"]
        result.setdefault(int(row["candidate_id"]), {})[str(row["attribute_key"])] = Observation(
            status=status,
            value=row["value_num"],
            text=row["value_text"],
            boolean=None if row["value_bool"] is None else bool(row["value_bool"]),
            certainty=float(row["certainty"]),
            stale=stale,
            display=_display(row),
            source_id=row["source_id"],
            fetched_at=row["fetched_at"],
        )
    return result


def build_criteria(conn: sqlite3.Connection, did: str) -> list[Criterion]:
    criteria: list[Criterion] = []
    for row in list_criteria(conn, did):
        order = json.loads(row["preferred_order"]) if row["preferred_order"] else []
        criteria.append(
            Criterion(
                # A criterion scores an attribute, so the key it looks up is the
                # attribute's — they are usually the same, and when they are not
                # the criterion is the one that must bend.
                key=str(row["attribute_key"] or row["key"]),
                label=str(row["label"]),
                weight=int(row["weight"]),
                direction=row["direction"],
                target_value=row["target_value"],
                tolerance=row["tolerance"],
                preferred_order=order,
            )
        )
    return criteria


def build_constraints(conn: sqlite3.Connection, did: str) -> list[Constraint]:
    return [
        Constraint(
            id=int(row["id"]),
            label=str(row["label"]),
            subject=str(row["subject"]),
            op=row["op"],
            value_num=row["value_num"],
            value_text=row["value_text"],
            hard=bool(row["hard"]),
        )
        for row in list_constraints(conn, did)
    ]


# ── prices ───────────────────────────────────────────────────────────────────

#: The key a `kind='price'` criterion scores against. Not an attribute: price
#: has its own refresh cadence, its own history and one value per retailer, and
#: forcing it onto the spec sheet would give it a single value with a single
#: timestamp — destroying exactly what makes it worth tracking.
PRICE_KEY = "price"


def price_history(
    conn: sqlite3.Connection, candidate_id: int, limit: int = 200
) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT p.*, s.url AS source_url FROM price_history p "
            "LEFT JOIN sources s ON s.id = p.source_id "
            # `observed_at` alone is not an ordering: it has second resolution
            # and two refreshes can land inside one second, which then returns
            # the older reading first.
            "WHERE p.candidate_id = ? ORDER BY p.observed_at DESC, p.id DESC LIMIT ?",
            (candidate_id, limit),
        )
    )


def current_prices(conn: sqlite3.Connection, did: str) -> dict[int, dict[str, Any]]:
    """The cheapest current offer per candidate, from the `current_offers` view.

    Cheapest rather than most recent: several retailers are checked, and the
    question a shortlist answers is what this costs, not what the last shop
    looked at happened to charge. The retailer is carried along so the cell can
    say where.
    """
    best: dict[int, dict[str, Any]] = {}
    for row in _rows(
        conn.execute(
            "SELECT o.* FROM current_offers o JOIN candidates c ON c.id = o.candidate_id "
            "WHERE c.decision_id = ? ORDER BY o.price_min",
            (did,),
        )
    ):
        best.setdefault(int(row["candidate_id"]), row)
    return best


def build_price_observations(
    conn: sqlite3.Connection,
    did: str,
    *,
    stale_hours: Mapping[str, int] | None = None,
    unknown_after_hours: int = 24 * 14,
) -> dict[int, Observation]:
    """One `price` cell per candidate, aged.

    Past `unknown_after_hours` a price is reported as **unknown**, not as a
    number with a warning on it. A three-month-old price is not a weak fact
    about today, it is a fact about February, and letting it keep scoring would
    rank a shortlist on prices that no longer exist.
    """
    thresholds = dict(stale_hours or staleness.STALE_HOURS)
    out: dict[int, Observation] = {}
    for candidate_id, row in current_prices(conn, did).items():
        age = staleness.age_hours(row["observed_at"])
        where = row["retailer"] or row["domain"] or "unknown seller"
        low, high = float(row["price_min"]), float(row["price_max"] or row["price_min"])
        shown = (
            f"{low:,.0f}".replace(",", " ")
            if low == high
            else (f"{low:,.0f}–{high:,.0f}".replace(",", " "))
        )
        if age > unknown_after_hours:
            out[candidate_id] = Observation(
                status="unknown",
                display=f"{shown} kr — too old to use ({staleness.humanize(row['observed_at'])})",
                fetched_at=row["observed_at"],
                source_id=row["source_id"],
                stale=True,
            )
            continue
        out[candidate_id] = Observation(
            status="known",
            # Scored on the low end: it is what you would actually pay.
            value=low,
            display=f"{shown} kr · {where}",
            certainty=float(row["confidence"]),
            stale=staleness.is_stale(row["observed_at"], "price", stale_hours=thresholds),
            source_id=row["source_id"],
            fetched_at=row["observed_at"],
        )
    return out
