"""The schema opens, is idempotent, and enforces what it claims to."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from shortlist import db
from shortlist.utils import iso_now


def test_connect_creates_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "shortlist.db"
    first = db.connect(path)
    first.close()
    # Re-running the whole SCHEMA on every connect is the migration strategy;
    # if any statement were missing IF NOT EXISTS this would raise.
    second = db.connect(path)
    version = second.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    assert int(version["value"]) == db.SCHEMA_VERSION
    second.close()


def test_wal_and_foreign_keys_are_on(conn: sqlite3.Connection) -> None:
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def _make_decision(conn: sqlite3.Connection, decision_id: str = "d1") -> str:
    now = iso_now()
    conn.execute(
        "INSERT INTO decisions (id, title, created_at, updated_at) VALUES (?,?,?,?)",
        (decision_id, "Headphones", now, now),
    )
    return decision_id


def test_profile_is_a_single_row(conn: sqlite3.Connection) -> None:
    now = iso_now()
    conn.execute("INSERT INTO profile (id, created_at, updated_at) VALUES (1,?,?)", (now, now))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO profile (id, created_at, updated_at) VALUES (2,?,?)", (now, now))


def test_cascade_removes_a_decisions_children(conn: sqlite3.Connection) -> None:
    """Deleting a decision must not leave orphan candidates behind."""
    did = _make_decision(conn)
    now = iso_now()
    conn.execute(
        "INSERT INTO candidates (decision_id, model, identity_key, created_at, updated_at) "
        "VALUES (?,?,?,?,?)",
        (did, "WH-1000XM5", "sony/wh-1000xm5", now, now),
    )
    conn.execute("DELETE FROM decisions WHERE id = ?", (did,))
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0


def test_gtin_is_unique_per_decision_but_null_is_free(conn: sqlite3.Connection) -> None:
    """A partial unique index: two unknown GTINs are not a collision.

    The whole reason the index is `WHERE gtin IS NOT NULL` — most candidates
    never get one, and a plain UNIQUE would let the second of them fail.
    """
    did = _make_decision(conn)
    now = iso_now()
    for model in ("a", "b"):
        conn.execute(
            "INSERT INTO candidates (decision_id, model, identity_key, created_at, updated_at) "
            "VALUES (?,?,?,?,?)",
            (did, model, f"x/{model}", now, now),
        )
    conn.execute("UPDATE candidates SET gtin='0123456789012' WHERE model='a'")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE candidates SET gtin='0123456789012' WHERE model='b'")


def test_current_offers_view_reports_the_latest_per_retailer(conn: sqlite3.Connection) -> None:
    """The view is what makes "current price" underivable from anything but history."""
    did = _make_decision(conn)
    now = iso_now()
    cur = conn.execute(
        "INSERT INTO candidates (decision_id, model, identity_key, created_at, updated_at) "
        "VALUES (?,?,?,?,?)",
        (did, "WH-1000XM5", "sony/wh-1000xm5", now, now),
    )
    cid = cur.lastrowid
    rows = [
        (cid, "elgiganten.se", 3499.0, "2026-09-01T06:00:00+00:00"),
        (cid, "elgiganten.se", 2999.0, "2026-09-05T06:00:00+00:00"),
        (cid, "netonnet.se", 3199.0, "2026-09-03T06:00:00+00:00"),
    ]
    conn.executemany(
        "INSERT INTO price_history "
        "(candidate_id, domain, price_min, price_max, method, observed_at) "
        "VALUES (?,?,?,?, 'jsonld', ?)",
        [(c, d, p, p, t) for c, d, p, t in rows],
    )
    current = {
        row["domain"]: row["price_min"]
        for row in conn.execute("SELECT * FROM current_offers ORDER BY domain")
    }
    assert current == {"elgiganten.se": 2999.0, "netonnet.se": 3199.0}
    # And the superseded observation is still there, because history is the record.
    assert conn.execute("SELECT COUNT(*) FROM price_history").fetchone()[0] == 3


def test_spec_value_status_is_constrained(conn: sqlite3.Connection) -> None:
    """'known' and 'unknown' are different rows, and neither is a typo away."""
    did = _make_decision(conn)
    now = iso_now()
    cand = conn.execute(
        "INSERT INTO candidates (decision_id, model, identity_key, created_at, updated_at) "
        "VALUES (?,?,?,?,?)",
        (did, "m", "b/m", now, now),
    ).lastrowid
    attr = conn.execute(
        "INSERT INTO spec_attributes (decision_id, key, label, datatype, created_at) "
        "VALUES (?,?,?,?,?)",
        (did, "battery_h", "Battery life", "number", now),
    ).lastrowid
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO spec_values (candidate_id, attribute_id, status, updated_at) "
            "VALUES (?,?,?,?)",
            (cand, attr, "probably", now),
        )
