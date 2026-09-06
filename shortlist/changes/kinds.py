"""What a change can be, and how each one is applied and undone.

One `Kind` per verb. Adding a verb means adding an entry here and nothing else —
the service layer, the API and the UI are all generic over this registry.

**`before_json` is captured at apply time, never at propose time.** A proposal
made against version 7 and reviewed at version 9 must undo to what was actually
replaced, not to what the document happened to look like when the model
suggested it. That is also why `apply` returns *hints*: an insert has no prior
state to capture, and its undo needs the id the insert produced.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .. import store
from ..decide import units
from ..research import identity
from ..utils import iso_now, slugify

Payload = dict[str, Any]
Before = dict[str, Any] | None


class ChangeRejected(ValueError):
    """The change cannot be applied to the document as it now stands.

    Raised rather than silently skipped: a proposal that no longer fits — its
    candidate was deleted, its attribute renamed — is something the person
    approving it should be told about.
    """


@dataclass(frozen=True, slots=True)
class Kind:
    name: str
    #: A stable (type, key) pair naming what this change touches, for grouping
    #: and for showing the reader what a card is about.
    target: Callable[[sqlite3.Connection, str, Payload], tuple[str, str]]
    #: The state that will be replaced. None means "this did not exist".
    capture: Callable[[sqlite3.Connection, str, Payload], Before]
    #: Perform it. Returns whatever undo will need that capture could not know.
    apply: Callable[[sqlite3.Connection, str, Payload], dict[str, Any]]
    #: Put it back. `before` is the capture result; `hints` is the apply result.
    restore: Callable[[sqlite3.Connection, str, Before, dict[str, Any], Payload], None]
    #: One line for the card and the timeline.
    describe: Callable[[sqlite3.Connection, str, Payload], str]


def _row(cursor: sqlite3.Cursor) -> dict[str, Any] | None:
    found = cursor.fetchone()
    return dict(found) if found else None


def _identity(payload: Payload) -> str:
    brand = slugify(str(payload.get("brand", ""))) or "unknown"
    return f"{brand}/{slugify(str(payload['model']))}"


# ── add_candidate ────────────────────────────────────────────────────────────


def _candidate_target(_c: sqlite3.Connection, _d: str, payload: Payload) -> tuple[str, str]:
    variant = slugify(str(payload.get("variant", "")))
    return "candidate", f"{_identity(payload)}{'#' + variant if variant else ''}"


def _candidate_capture(conn: sqlite3.Connection, did: str, payload: Payload) -> Before:
    return _row(
        conn.execute(
            "SELECT * FROM candidates WHERE decision_id = ? AND identity_key = ? AND variant = ?",
            (did, _identity(payload), payload.get("variant", "")),
        )
    )


def _candidate_apply(conn: sqlite3.Connection, did: str, payload: Payload) -> dict[str, Any]:
    existing = _candidate_capture(conn, did, payload)
    if existing:
        # Re-proposing something already rejected is a request to reconsider it,
        # not a duplicate. Bring it back rather than creating a second row that
        # would then need merging.
        conn.execute(
            "UPDATE candidates SET status = ?, rationale = ?, updated_at = ? WHERE id = ?",
            (
                payload.get("status", "accepted"),
                payload.get("rationale", ""),
                iso_now(),
                existing["id"],
            ),
        )
        return {"id": int(existing["id"]), "existed": True}
    candidate_id = store.add_candidate(
        conn,
        did,
        brand=str(payload.get("brand", "")),
        model=str(payload["model"]),
        variant=str(payload.get("variant", "")),
        origin=str(payload.get("origin", "user_name")),
        status=str(payload.get("status", "accepted")),
        rationale=str(payload.get("rationale", "")),
        manufacturer_url=payload.get("manufacturer_url"),
    )
    if payload.get("gtin") or payload.get("mpn"):
        conn.execute(
            "UPDATE candidates SET gtin = ?, mpn = ? WHERE id = ?",
            (payload.get("gtin") or None, payload.get("mpn") or None, candidate_id),
        )
    # The duplicate check runs here rather than at propose time, because a merge
    # proposal needs both ids and one of them does not exist until now. Only the
    # uncertain band raises anything: an exact match was already folded in above,
    # and a clear non-match is a different product.
    parsed = identity.parse(str(payload.get("brand", "")), str(payload["model"]))
    other, reason, score = identity.find_match(
        conn,
        did,
        identity=parsed,
        gtin=str(payload.get("gtin") or ""),
        # Not optional: the row has just been inserted, so without this it
        # matches itself at 1.0 and every duplicate check silently passes.
        exclude_id=candidate_id,
    )
    if other is not None and reason == "ask":
        existing_row = _row(
            conn.execute("SELECT brand, model FROM candidates WHERE id = ?", (other,))
        )
        theirs = f"{existing_row['brand']} {existing_row['model']}" if existing_row else ""
        mine = f"{payload.get('brand', '')} {payload['model']}"
        why = f"the names are {score:.0%} alike"
        if identity.differs_only_in_digits(mine, theirs):
            why += (
                " — but they differ only in a number, which usually means a "
                "different generation rather than the same product"
            )
        identity.propose_merge(conn, did, other, candidate_id, score, why)
    return {"id": candidate_id, "existed": False}


def _candidate_restore(
    conn: sqlite3.Connection, _d: str, before: Before, hints: dict[str, Any], _p: Payload
) -> None:
    if not hints.get("existed"):
        # Cascades take the spec rows with it, which is right: they only ever
        # described this candidate.
        conn.execute("DELETE FROM candidates WHERE id = ?", (hints["id"],))
        return
    assert before is not None
    conn.execute(
        "UPDATE candidates SET status = ?, rationale = ?, updated_at = ? WHERE id = ?",
        (before["status"], before["rationale"], iso_now(), hints["id"]),
    )


def _candidate_describe(_c: sqlite3.Connection, _d: str, payload: Payload) -> str:
    name = " ".join(
        part for part in (payload.get("brand"), payload["model"], payload.get("variant")) if part
    )
    return f"Add {name}"


# ── set_candidate_status ─────────────────────────────────────────────────────


def _status_capture(conn: sqlite3.Connection, _d: str, payload: Payload) -> Before:
    return _row(
        conn.execute(
            "SELECT status, reject_reason FROM candidates WHERE id = ?", (payload["candidate_id"],)
        )
    )


def _status_apply(conn: sqlite3.Connection, _d: str, payload: Payload) -> dict[str, Any]:
    if _status_capture(conn, _d, payload) is None:
        raise ChangeRejected(f"candidate {payload['candidate_id']} no longer exists")
    conn.execute(
        "UPDATE candidates SET status = ?, reject_reason = ?, updated_at = ? WHERE id = ?",
        (
            payload["status"],
            payload.get("reject_reason") or None,
            iso_now(),
            payload["candidate_id"],
        ),
    )
    return {}


def _status_restore(
    conn: sqlite3.Connection, _d: str, before: Before, _h: dict[str, Any], payload: Payload
) -> None:
    assert before is not None
    conn.execute(
        "UPDATE candidates SET status = ?, reject_reason = ?, updated_at = ? WHERE id = ?",
        (before["status"], before["reject_reason"], iso_now(), payload["candidate_id"]),
    )


def _status_describe(conn: sqlite3.Connection, _d: str, payload: Payload) -> str:
    row = _row(
        conn.execute("SELECT brand, model FROM candidates WHERE id = ?", (payload["candidate_id"],))
    )
    name = f"{row['brand']} {row['model']}".strip() if row else f"#{payload['candidate_id']}"
    return f"Mark {name} as {payload['status']}"


# ── add_attribute ────────────────────────────────────────────────────────────


def _attribute_capture(conn: sqlite3.Connection, did: str, payload: Payload) -> Before:
    return _row(
        conn.execute(
            "SELECT * FROM spec_attributes WHERE decision_id = ? AND key = ?",
            (did, payload["key"]),
        )
    )


def _attribute_apply(conn: sqlite3.Connection, did: str, payload: Payload) -> dict[str, Any]:
    existing = _attribute_capture(conn, did, payload)
    # The dimension is derived from the unit rather than trusted from the
    # payload, so the two can never disagree — that agreement is what makes
    # "1.5 kg" reliably become grams.
    dimension = units.dimension_of(payload.get("unit")) or "none"
    if existing:
        conn.execute(
            "UPDATE spec_attributes SET label = ?, description = ?, datatype = ?, unit = ?, "
            "dimension = ?, direction = ?, enum_values = ?, extraction_hint = ?, active = 1 "
            "WHERE id = ?",
            (
                payload.get("label", existing["label"]),
                payload.get("description", ""),
                payload.get("datatype", existing["datatype"]),
                payload.get("unit"),
                dimension,
                payload.get("direction", "none"),
                json.dumps(payload["enum_values"]) if payload.get("enum_values") else None,
                payload.get("extraction_hint", ""),
                existing["id"],
            ),
        )
        return {"id": int(existing["id"]), "existed": True}
    attribute_id = store.add_attribute(
        conn,
        did,
        key=str(payload["key"]),
        label=str(payload.get("label", payload["key"])),
        datatype=str(payload.get("datatype", "number")),
        unit=payload.get("unit"),
        dimension=dimension,
        direction=str(payload.get("direction", "none")),
        description=str(payload.get("description", "")),
        enum_values=payload.get("enum_values") or None,
        extraction_hint=str(payload.get("extraction_hint", "")),
        added_by=str(payload.get("added_by", "user")),
    )
    return {"id": attribute_id, "existed": False}


def _attribute_restore(
    conn: sqlite3.Connection, _d: str, before: Before, hints: dict[str, Any], _p: Payload
) -> None:
    if not hints.get("existed"):
        conn.execute("DELETE FROM spec_attributes WHERE id = ?", (hints["id"],))
        return
    assert before is not None
    conn.execute(
        "UPDATE spec_attributes SET label = ?, description = ?, datatype = ?, unit = ?, "
        "dimension = ?, direction = ?, enum_values = ?, extraction_hint = ?, active = ? "
        "WHERE id = ?",
        (
            before["label"],
            before["description"],
            before["datatype"],
            before["unit"],
            before["dimension"],
            before["direction"],
            before["enum_values"],
            before["extraction_hint"],
            before["active"],
            hints["id"],
        ),
    )


# ── set_spec_value ───────────────────────────────────────────────────────────


def _spec_ids(conn: sqlite3.Connection, did: str, payload: Payload) -> tuple[int, int]:
    attribute = _row(
        conn.execute(
            "SELECT id FROM spec_attributes WHERE decision_id = ? AND key = ?",
            (did, payload["attribute_key"]),
        )
    )
    if attribute is None:
        raise ChangeRejected(f"the sheet has no attribute {payload['attribute_key']!r} any more")
    return int(payload["candidate_id"]), int(attribute["id"])


def _spec_capture(conn: sqlite3.Connection, did: str, payload: Payload) -> Before:
    candidate_id, attribute_id = _spec_ids(conn, did, payload)
    return _row(
        conn.execute(
            "SELECT * FROM spec_values WHERE candidate_id = ? AND attribute_id = ?",
            (candidate_id, attribute_id),
        )
    )


def parse_cell(text: str, attribute: dict[str, Any]) -> dict[str, Any]:
    """Typed or extracted text into a stored value, or a reason it could not be.

    Shared by the hand-entry path and the extraction path on purpose: a value a
    person types and a value a page yields go through exactly the same
    normalisation, so a comparison cannot depend on which door a number came in.
    """
    datatype = str(attribute["datatype"])
    stripped = text.strip()
    if datatype == "boolean":
        truthy = stripped.lower() in ("yes", "ja", "true", "y", "1", "✓")
        falsy = stripped.lower() in ("no", "nej", "false", "n", "0", "-", "—")
        if not (truthy or falsy):
            return {"status": "unparsed", "normalize_error": f"{text!r} is not a yes or a no"}
        return {"status": "known", "value_bool": truthy}
    if datatype in ("number", "integer"):
        try:
            value = units.parse_quantity(stripped, attribute["unit"])
        except units.ConversionError as exc:
            return {"status": "unparsed", "normalize_error": str(exc)}
        return {"status": "known", "value_num": value}
    return {"status": "known", "value_text": stripped}


def _spec_apply(conn: sqlite3.Connection, did: str, payload: Payload) -> dict[str, Any]:
    candidate_id, attribute_id = _spec_ids(conn, did, payload)
    attribute = _row(conn.execute("SELECT * FROM spec_attributes WHERE id = ?", (attribute_id,)))
    assert attribute is not None
    text = str(payload.get("raw_text") or "").strip()
    requested = str(payload.get("status", "known"))

    if requested not in ("known", "unverified") or not text:
        store.set_spec_value(
            conn,
            candidate_id=candidate_id,
            attribute_id=attribute_id,
            status="not_applicable" if requested == "not_applicable" else "unknown",
            raw_text=text or None,
            extracted_by=str(payload.get("extracted_by", "manual")),
            source_id=payload.get("source_id"),
        )
        return {}

    parsed = parse_cell(text, attribute)
    # 'unverified' means the extractor quoted text that is not on the page. The
    # value is still stored — throwing it away would lose the evidence that
    # something went wrong — but it must not sit in the table looking like a
    # measurement, so the status travels with it and scoring discounts it.
    if requested == "unverified" and parsed["status"] == "known":
        parsed["status"] = "unverified"
    store.set_spec_value(
        conn,
        candidate_id=candidate_id,
        attribute_id=attribute_id,
        raw_text=text,
        certainty=float(payload.get("certainty", 1.0)),
        source_id=payload.get("source_id"),
        extracted_by=str(payload.get("extracted_by", "manual")),
        prompt_version=str(payload.get("prompt_version", "")),
        fetched_at=payload.get("fetched_at"),
        **parsed,
    )
    return {}


def _spec_restore(
    conn: sqlite3.Connection, did: str, before: Before, _h: dict[str, Any], payload: Payload
) -> None:
    candidate_id, attribute_id = _spec_ids(conn, did, payload)
    if before is None:
        # There was no row at all — which only happens if the pair was created
        # by this same change. Put it back to the honest default.
        store.set_spec_value(
            conn, candidate_id=candidate_id, attribute_id=attribute_id, status="unknown"
        )
        return
    conn.execute(
        "UPDATE spec_values SET status = ?, value_num = ?, value_text = ?, value_bool = ?, "
        "raw_text = ?, raw_unit = ?, normalize_error = ?, certainty = ?, source_id = ?, "
        "extracted_by = ?, prompt_version = ?, fetched_at = ?, updated_at = ? "
        "WHERE candidate_id = ? AND attribute_id = ?",
        (
            before["status"],
            before["value_num"],
            before["value_text"],
            before["value_bool"],
            before["raw_text"],
            before["raw_unit"],
            before["normalize_error"],
            before["certainty"],
            before["source_id"],
            before["extracted_by"],
            before["prompt_version"],
            before["fetched_at"],
            iso_now(),
            candidate_id,
            attribute_id,
        ),
    )


def _spec_describe(conn: sqlite3.Connection, _d: str, payload: Payload) -> str:
    row = _row(
        conn.execute("SELECT brand, model FROM candidates WHERE id = ?", (payload["candidate_id"],))
    )
    name = f"{row['brand']} {row['model']}".strip() if row else f"#{payload['candidate_id']}"
    value = payload.get("raw_text") or payload.get("status", "unknown")
    return f"{name} · {payload['attribute_key']} = {value}"


# ── set_criterion ────────────────────────────────────────────────────────────


def _criterion_capture(conn: sqlite3.Connection, did: str, payload: Payload) -> Before:
    return _row(
        conn.execute(
            "SELECT * FROM criteria WHERE decision_id = ? AND key = ?", (did, payload["key"])
        )
    )


def _criterion_apply(conn: sqlite3.Connection, did: str, payload: Payload) -> dict[str, Any]:
    existing = _criterion_capture(conn, did, payload)
    store.upsert_criterion(
        conn,
        did,
        key=str(payload["key"]),
        label=str(payload.get("label", payload["key"])),
        weight=int(payload["weight"]),
        kind=str(payload.get("kind", "attribute")),
        attribute_key=payload.get("attribute_key", payload["key"]),
        direction=str(payload.get("direction", "higher_better")),
        target_value=payload.get("target_value"),
        tolerance=payload.get("tolerance"),
        preferred_order=payload.get("preferred_order"),
        description=str(payload.get("description", "")),
        origin=str(payload.get("origin", "user")),
    )
    return {"existed": existing is not None}


def _criterion_restore(
    conn: sqlite3.Connection, did: str, before: Before, hints: dict[str, Any], payload: Payload
) -> None:
    if not hints.get("existed"):
        conn.execute(
            "DELETE FROM criteria WHERE decision_id = ? AND key = ?", (did, payload["key"])
        )
        return
    assert before is not None
    conn.execute(
        "UPDATE criteria SET label = ?, description = ?, kind = ?, attribute_key = ?, "
        "direction = ?, target_value = ?, tolerance = ?, preferred_order = ?, weight = ?, "
        "active = ?, updated_at = ? WHERE decision_id = ? AND key = ?",
        (
            before["label"],
            before["description"],
            before["kind"],
            before["attribute_key"],
            before["direction"],
            before["target_value"],
            before["tolerance"],
            before["preferred_order"],
            before["weight"],
            before["active"],
            iso_now(),
            did,
            payload["key"],
        ),
    )


def _criterion_describe(_c: sqlite3.Connection, _d: str, payload: Payload) -> str:
    return f"Weight {payload.get('label', payload['key'])} at {payload['weight']}/10"


# ── add_constraint ───────────────────────────────────────────────────────────


def _constraint_apply(conn: sqlite3.Connection, did: str, payload: Payload) -> dict[str, Any]:
    constraint_id = store.add_constraint(
        conn,
        did,
        label=str(payload["label"]),
        subject=str(payload["subject"]),
        op=str(payload["op"]),
        value_num=payload.get("value_num"),
        value_text=payload.get("value_text"),
        unit=payload.get("unit"),
        hard=bool(payload.get("hard", True)),
    )
    return {"id": constraint_id}


def _constraint_restore(
    conn: sqlite3.Connection, _d: str, _b: Before, hints: dict[str, Any], _p: Payload
) -> None:
    conn.execute("DELETE FROM constraints WHERE id = ?", (hints["id"],))


# ── record_price ─────────────────────────────────────────────────────────────
#
# Append-only, which is why this is the one kind `changes.auto_apply_kinds`
# lists by default: an observation overwrites nothing, and requiring approval
# would mean the document is stale exactly whenever nobody has logged in. It
# still goes through the change layer, so it appears in the timeline and can be
# undone — and emptying that config setting makes it wait like everything else.


def _price_apply(conn: sqlite3.Connection, _d: str, payload: Payload) -> dict[str, Any]:
    from ..research.prices import PriceObservation, record  # local: avoids a cycle

    observation = PriceObservation(
        price_min=float(payload["price_min"]),
        # `or` rather than a default: a payload carrying an explicit null for
        # price_max is the common case for a single-price offer, and .get()
        # would hand that null straight to float().
        price_max=float(payload.get("price_max") or payload["price_min"]),
        currency=str(payload.get("currency", "SEK")),
        method=str(payload.get("method", "manual")),
        availability=payload.get("availability"),
        seller=payload.get("retailer"),
    )
    row_id = record(
        conn,
        candidate_id=int(payload["candidate_id"]),
        observation=observation,
        source_id=payload.get("source_id"),
        offer_target_id=payload.get("offer_target_id"),
        retailer=str(payload.get("retailer", "")),
        domain=str(payload.get("domain", "")),
        observed_at=payload.get("observed_at"),
    )
    return {"id": row_id}


def _price_restore(
    conn: sqlite3.Connection, _d: str, _b: Before, hints: dict[str, Any], _p: Payload
) -> None:
    # Undoing an append is a delete. Nothing was replaced, so there is nothing
    # to put back — which is exactly why this kind is safe to auto-apply.
    conn.execute("DELETE FROM price_history WHERE id = ?", (hints["id"],))


def _price_describe(conn: sqlite3.Connection, _d: str, payload: Payload) -> str:
    row = _row(
        conn.execute("SELECT brand, model FROM candidates WHERE id = ?", (payload["candidate_id"],))
    )
    name = f"{row['brand']} {row['model']}".strip() if row else f"#{payload['candidate_id']}"
    low = float(payload["price_min"])
    high = float(payload.get("price_max") or low)
    span = f"{low:.0f}" if low == high else f"{low:.0f}-{high:.0f}"
    where = payload.get("retailer") or payload.get("domain") or "somewhere"
    return f"{name}: {span} {payload.get('currency', 'SEK')} at {where}"


# ── the registry ─────────────────────────────────────────────────────────────


def _none(_c: sqlite3.Connection, _d: str, _p: Payload) -> Before:
    return None


KINDS: dict[str, Kind] = {
    "add_candidate": Kind(
        name="add_candidate",
        target=_candidate_target,
        capture=_candidate_capture,
        apply=_candidate_apply,
        restore=_candidate_restore,
        describe=_candidate_describe,
    ),
    "set_candidate_status": Kind(
        name="set_candidate_status",
        target=lambda _c, _d, p: ("candidate", str(p["candidate_id"])),
        capture=_status_capture,
        apply=_status_apply,
        restore=_status_restore,
        describe=_status_describe,
    ),
    "add_attribute": Kind(
        name="add_attribute",
        target=lambda _c, _d, p: ("attribute", str(p["key"])),
        capture=_attribute_capture,
        apply=_attribute_apply,
        restore=_attribute_restore,
        describe=lambda _c, _d, p: f"Add attribute {p.get('label', p['key'])}",
    ),
    "set_spec_value": Kind(
        name="set_spec_value",
        target=lambda _c, _d, p: ("spec", f"{p['candidate_id']}:{p['attribute_key']}"),
        capture=_spec_capture,
        apply=_spec_apply,
        restore=_spec_restore,
        describe=_spec_describe,
    ),
    "set_criterion": Kind(
        name="set_criterion",
        target=lambda _c, _d, p: ("criterion", str(p["key"])),
        capture=_criterion_capture,
        apply=_criterion_apply,
        restore=_criterion_restore,
        describe=_criterion_describe,
    ),
    "record_price": Kind(
        name="record_price",
        target=lambda _c, _d, p: ("price", f"{p['candidate_id']}:{p.get('domain', '')}"),
        capture=lambda _c, _d, _p: None,
        apply=_price_apply,
        restore=_price_restore,
        describe=_price_describe,
    ),
    "add_constraint": Kind(
        name="add_constraint",
        target=lambda _c, _d, p: ("constraint", str(p["label"])),
        capture=_none,
        apply=_constraint_apply,
        restore=_constraint_restore,
        describe=lambda _c, _d, p: f"Require {p['label']}",
    ),
}
