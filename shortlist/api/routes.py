"""HTTP surface for the living document.

Everything here hangs off `api_router`, which carries the API-key dependency, so
no route in this file can be reached unauthenticated.

**No route writes to the document directly.** Every mutation goes through
`changes.user_edit`, which records it as a changeset and applies it in one step.
Your own edits do not need approving — but routing them through the same
machinery as the assistant's proposals means one timeline explains every value
in the document, and undo works for a typo as well as for a bad suggestion.

The scorecard's shape is the other design decision worth reading. It returns the
*ingredients* — a utility and a certainty per cell — not a finished score, and
the page does the weighted sum itself. Sliders are then instant with no round
trip and nothing re-researched, while the part with judgement in it (turning
"1 495 kr" into a utility of 0.83) stays server-side and fully inspectable.
`tests/test_scorecard_agreement.py` pins the two implementations together.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Annotated, Any, Literal

from fastapi import Body, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from .. import changes, net, overrides, store
from ..agent import context as agent_context
from ..agent import loop as agent_loop
from ..agent import runner
from ..changes.kinds import ChangeRejected
from ..decide import staleness, units
from ..decide.scoring import Thresholds, score
from ..llm import catalogue
from ..llm.base import LLMUnavailable
from ..llm.models import SpecSheet
from ..logging_setup import get_logger
from ..research import enrich, identity, prices, refresh
from ..search import budget
from ..utils import iso_now, slugify, utcnow
from .app import api_router

log = get_logger(__name__)


def _db(request: Request) -> sqlite3.Connection:
    conn: sqlite3.Connection | None = getattr(request.app.state, "db", None)
    if conn is None:  # pragma: no cover — lifespan always opens it
        raise HTTPException(status_code=503, detail="database is not open")
    return conn


def _decision_or_404(conn: sqlite3.Connection, did: str) -> dict[str, Any]:
    decision = store.get_decision(conn, did)
    if decision is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such decision")
    return decision


def _thresholds(request: Request) -> Thresholds:
    cfg = request.app.state.settings.decide
    return Thresholds(
        certainty_stale=cfg.certainty_stale,
        certainty_unknown=cfg.certainty_unknown,
        certainty_conflicting=cfg.certainty_conflicting,
        certainty_unverified=cfg.certainty_unverified,
        min_coverage_warn=cfg.min_coverage_warn,
        tie_band=cfg.tie_band,
        outlier_min_n=cfg.outlier_min_n,
        outlier_iqr_k=cfg.outlier_iqr_k,
    )


def _edit(conn: sqlite3.Connection, did: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """One user edit, recorded and applied. Turns a stale proposal into a 409."""
    try:
        result = changes.user_edit(conn, did, kind=kind, payload=payload)
    except ChangeRejected as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if result.problems:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=next(iter(result.problems.values()))
        )
    return {"changeset_id": result.changeset_id, "document_version": result.document_version}


# ── decisions ────────────────────────────────────────────────────────────────


class NewDecision(BaseModel):
    brief: str = Field(min_length=3, max_length=8000)


@api_router.get("/decisions")
async def list_decisions(request: Request) -> list[dict[str, Any]]:
    return store.list_decisions(_db(request))


@api_router.get("/decisions/archived")
async def list_archived(request: Request) -> list[dict[str, Any]]:
    return store.list_archived_decisions(_db(request))


@api_router.post("/decisions/{did}/archive")
async def archive_decision(request: Request, did: str, restore: bool = False) -> dict[str, Any]:
    """Take a decision off the list without destroying it, or put it back.

    The reversible half of the pair. Anything with real research in it should
    come here rather than to DELETE.
    """
    conn = _db(request)
    with conn:
        if not store.set_decision_status(conn, did, "comparing" if restore else "archived"):
            raise HTTPException(status_code=404, detail=f"no decision {did!r}")
    return {"id": did, "status": "comparing" if restore else "archived"}


@api_router.delete("/decisions/{did}")
async def delete_decision(request: Request, did: str) -> dict[str, Any]:
    """Delete a decision and everything belonging to it. Not reversible.

    Reports what it removed. The credit and token ledgers are not part of it and
    do not move: that spend really happened, and a monthly cap that could be
    reset by deleting the decision that spent it would not be a cap.
    """
    conn = _db(request)
    with conn:
        removed = store.delete_decision(conn, did)
    if removed is None:
        raise HTTPException(status_code=404, detail=f"no decision {did!r}")
    log.info("decision.deleted", decision_id=did, **removed)
    return {"deleted": did, "removed": removed}


@api_router.post("/decisions", status_code=status.HTTP_201_CREATED)
async def create_decision(request: Request, body: NewDecision) -> dict[str, Any]:
    """Create a decision and, if a model is reachable, draft its spec sheet.

    A model outage does not block this. The decision is created either way and
    the sheet can be built by hand — which is also how the whole thing is tested
    without a key. `sheet_status` says which happened, so the page can tell the
    user rather than leaving them looking at an empty table wondering.
    """
    conn = _db(request)
    settings = request.app.state.settings
    brief = body.brief.strip()

    sheet: SpecSheet | None = None
    sheet_status = "skipped: no model configured"
    llm = getattr(request.app.state, "llm", None)
    if llm is not None:
        from ..llm import prompts  # local: keeps prompt loading off the import path

        system, user, version = prompts.render(
            "spec_sheet",
            1,
            brief=brief,
            profile=prompts.format_profile(store.list_profile_prefs(conn)),
            market="SE",
            currency="SEK",
        )
        try:
            sheet, _meta = await llm.complete_structured(
                chain="extract",
                system=system,
                user=user,
                response_model=SpecSheet,
                prompt_version=version,
            )
            sheet_status = "drafted"
        except LLMUnavailable as exc:
            log.warning("decision.sheet_deferred", error=str(exc))
            sheet_status = "deferred: no model reachable — add attributes by hand"

    title = (sheet.title if sheet else brief.split("\n")[0][:80]) or "Untitled decision"
    with conn:
        did = store.create_decision(
            conn, title=title, brief=brief, unknown_policy=settings.decide.unknown_policy
        )

    if sheet is not None:
        # The drafted sheet arrives as a changeset like anything else, so the
        # timeline starts with "this is where the columns came from" rather than
        # with a table that appeared from nowhere.
        drafts: list[changes.ChangeDraft] = []
        known_keys = {a.key for a in sheet.attributes}
        for order, attribute in enumerate(sheet.attributes):
            drafts.append(
                changes.ChangeDraft(
                    kind="add_attribute",
                    payload={
                        "key": attribute.key,
                        "label": attribute.label,
                        "description": attribute.description,
                        "datatype": attribute.datatype,
                        "unit": attribute.unit,
                        "direction": attribute.direction,
                        "enum_values": attribute.enum_values,
                        "extraction_hint": attribute.extraction_hint,
                        "added_by": "initial",
                        "sort_order": order,
                    },
                    certainty=1.0,
                )
            )
        for criterion in sheet.criteria:
            drafts.append(
                changes.ChangeDraft(
                    kind="set_criterion",
                    payload={
                        "key": criterion.key,
                        "label": criterion.label,
                        "weight": criterion.weight,
                        # A criterion naming an attribute that is not on the
                        # sheet cannot be scored from a spec value; it is kept
                        # as a judgement so the weight is not silently lost.
                        "kind": "attribute" if criterion.key in known_keys else "judgement",
                        "attribute_key": criterion.key if criterion.key in known_keys else None,
                        "direction": criterion.direction,
                        "target_value": criterion.target_value,
                        "tolerance": criterion.tolerance,
                        "description": criterion.rationale,
                        "origin": "llm",
                    },
                    rationale=criterion.rationale,
                )
            )
        for constraint in sheet.constraints:
            drafts.append(
                changes.ChangeDraft(
                    kind="add_constraint",
                    payload={
                        "label": constraint.label,
                        "subject": constraint.subject,
                        "op": constraint.op,
                        "value_num": constraint.value_num,
                        "value_text": constraint.value_text,
                        "unit": constraint.unit,
                    },
                    rationale="stated in the brief",
                )
            )
        changeset_id = changes.propose(
            conn,
            did,
            origin="assistant",
            summary=f"Draft spec sheet for {sheet.category}",
            drafts=drafts,
        )
        # Applied immediately: without a sheet there is no document to review a
        # proposal against, so holding this one back would present an empty
        # table and a card explaining what it would have contained.
        changes.apply_changeset(conn, did, changeset_id)

    decision = _decision_or_404(conn, did)
    return {**decision, "sheet_status": sheet_status}


@api_router.get("/decisions/{did}")
async def get_decision(request: Request, did: str) -> dict[str, Any]:
    return _decision_or_404(_db(request), did)


@api_router.get("/decisions/{did}/document")
async def get_document(request: Request, did: str) -> dict[str, Any]:
    """Everything the workbench renders, in one call."""
    conn = _db(request)
    decision = _decision_or_404(conn, did)
    return {
        "decision": decision,
        "attributes": store.list_attributes(conn, did),
        "criteria": store.list_criteria(conn, did),
        "constraints": store.list_constraints(conn, did),
        "candidates": store.list_candidates(conn, did),
        "scorecard": _scorecard_payload(request, did),
        "pending": changes.open_changesets(conn, did),
        "timeline": changes.timeline(conn, did),
        "sheet_proposals": [
            {
                "id": int(row["id"]),
                "candidate_id": int(row["candidate_id"]),
                "proposed": json.loads(row["proposed"]),
                "evidence": row["evidence"],
            }
            for row in conn.execute(
                "SELECT * FROM spec_attribute_proposals "
                "WHERE decision_id = ? AND status = 'pending' ORDER BY id",
                (did,),
            )
        ],
        "merge_proposals": [
            {
                "id": int(row["id"]),
                "left_id": int(row["left_id"]),
                "right_id": int(row["right_id"]),
                "similarity": row["similarity"],
                "reason": row["reason"],
            }
            for row in conn.execute(
                "SELECT * FROM merge_proposals "
                "WHERE decision_id = ? AND status = 'pending' ORDER BY id",
                (did,),
            )
        ],
    }


# ── the spec sheet ───────────────────────────────────────────────────────────


class NewAttribute(BaseModel):
    key: str = Field(min_length=1, max_length=60, pattern=r"^[a-z0-9_]+$")
    label: str = Field(min_length=1, max_length=80)
    datatype: Literal["number", "integer", "boolean", "enum", "text"] = "number"
    unit: str | None = None
    direction: Literal["higher_better", "lower_better", "target", "none"] = "none"
    description: str = ""
    enum_values: list[str] = Field(default_factory=list)
    weight: int | None = Field(default=None, ge=0, le=10)


@api_router.post("/decisions/{did}/attributes", status_code=status.HTTP_201_CREATED)
async def add_attribute(request: Request, did: str, body: NewAttribute) -> dict[str, Any]:
    conn = _db(request)
    _decision_or_404(conn, did)
    result = _edit(conn, did, "add_attribute", body.model_dump())
    if body.weight is not None and body.direction != "none":
        _edit(
            conn,
            did,
            "set_criterion",
            {
                "key": body.key,
                "label": body.label,
                "weight": body.weight,
                "attribute_key": body.key,
                "direction": body.direction,
            },
        )
    return {**result, "dimension": units.dimension_of(body.unit) or "none"}


# ── candidates ───────────────────────────────────────────────────────────────


class NewCandidate(BaseModel):
    brand: str = Field(default="", max_length=80)
    model: str = Field(min_length=1, max_length=120)
    variant: str = Field(default="", max_length=80)


@api_router.post("/decisions/{did}/candidates", status_code=status.HTTP_201_CREATED)
async def add_candidate(request: Request, did: str, body: NewCandidate) -> dict[str, Any]:
    conn = _db(request)
    _decision_or_404(conn, did)
    result = _edit(
        conn,
        did,
        "add_candidate",
        {
            "brand": body.brand.strip(),
            "model": body.model.strip(),
            "variant": body.variant.strip(),
        },
    )
    # Looked up by identity rather than "the newest row": re-adding something
    # previously rejected revives the existing candidate instead of inserting,
    # and returning the wrong id there would silently point the page at a
    # different product.
    identity = f"{slugify(body.brand.strip()) or 'unknown'}/{slugify(body.model.strip())}"
    row = conn.execute(
        "SELECT id FROM candidates WHERE decision_id = ? AND identity_key = ? AND variant = ?",
        (did, identity, body.variant.strip()),
    ).fetchone()
    return {**result, "id": int(row["id"])}


class CandidatePatch(BaseModel):
    status: Literal["proposed", "accepted", "rejected", "pinned"]
    reject_reason: str = ""


@api_router.patch("/candidates/{candidate_id}")
async def patch_candidate(
    request: Request, candidate_id: int, body: CandidatePatch
) -> dict[str, Any]:
    conn = _db(request)
    did = _decision_of_candidate(conn, candidate_id)
    return _edit(
        conn,
        did,
        "set_candidate_status",
        {
            "candidate_id": candidate_id,
            "status": body.status,
            "reject_reason": body.reject_reason,
        },
    )


def _decision_of_candidate(conn: sqlite3.Connection, candidate_id: int) -> str:
    row = conn.execute(
        "SELECT decision_id FROM candidates WHERE id = ?", (candidate_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no such candidate")
    return str(row["decision_id"])


# ── spec values ──────────────────────────────────────────────────────────────


class SpecInput(BaseModel):
    """What a person types into a cell.

    Deliberately one free-text field plus a status, rather than a typed value:
    the page shows a spec table, and "1,5 kg" is what a spec table contains.
    Parsing it in the change layer means the same normalisation runs for a hand
    entry and for an extracted one.
    """

    raw_text: str = ""
    status: Literal["known", "unknown", "not_applicable"] = "known"


@api_router.put("/candidates/{candidate_id}/specs/{attribute_key}")
async def set_spec(
    request: Request, candidate_id: int, attribute_key: str, body: SpecInput
) -> dict[str, Any]:
    conn = _db(request)
    did = _decision_of_candidate(conn, candidate_id)
    result = _edit(
        conn,
        did,
        "set_spec_value",
        {
            "candidate_id": candidate_id,
            "attribute_key": attribute_key,
            "raw_text": body.raw_text,
            "status": body.status,
        },
    )
    stored = conn.execute(
        "SELECT v.status, v.value_num FROM spec_values v "
        "JOIN spec_attributes a ON a.id = v.attribute_id "
        "WHERE v.candidate_id = ? AND a.key = ?",
        (candidate_id, attribute_key),
    ).fetchone()
    return {**result, "status": stored["status"], "value": stored["value_num"]}


# ── changesets ───────────────────────────────────────────────────────────────


def _changeset_decision(conn: sqlite3.Connection, changeset_id: int) -> str:
    row = conn.execute(
        "SELECT decision_id FROM changesets WHERE id = ?", (changeset_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no such changeset")
    return str(row["decision_id"])


class ChangeSelection(BaseModel):
    #: Omit to mean "all of the pending ones". Naming a subset is a partial
    #: apply, which is the common case: a spec extraction proposes a dozen cells
    #: and one of them is wrong.
    change_ids: list[int] | None = None


@api_router.get("/decisions/{did}/changesets")
async def get_changesets(
    request: Request, did: str, state: str | None = None
) -> list[dict[str, Any]]:
    conn = _db(request)
    _decision_or_404(conn, did)
    return changes.list_changesets(conn, did, state=state)


@api_router.get("/decisions/{did}/timeline")
async def get_timeline(request: Request, did: str) -> list[dict[str, Any]]:
    conn = _db(request)
    _decision_or_404(conn, did)
    return changes.timeline(conn, did)


@api_router.post("/changesets/{changeset_id}/apply")
async def post_apply(
    request: Request, changeset_id: int, body: ChangeSelection | None = None
) -> dict[str, Any]:
    conn = _db(request)
    did = _changeset_decision(conn, changeset_id)
    try:
        result = changes.apply_changeset(
            conn, did, changeset_id, change_ids=body.change_ids if body else None
        )
    except ChangeRejected as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {
        "changeset_id": result.changeset_id,
        "state": result.state,
        "applied": list(result.applied),
        # Named rather than swallowed: a proposal the document has outgrown is
        # something the person approving it should see.
        "problems": {str(k): v for k, v in result.problems.items()},
        "document_version": result.document_version,
        "scorecard": _scorecard_payload(request, did),
    }


@api_router.post("/changesets/{changeset_id}/reject")
async def post_reject(
    request: Request, changeset_id: int, body: ChangeSelection | None = None
) -> dict[str, Any]:
    conn = _db(request)
    did = _changeset_decision(conn, changeset_id)
    result = changes.reject_changeset(
        conn, did, changeset_id, change_ids=body.change_ids if body else None
    )
    return {"changeset_id": result.changeset_id, "state": result.state}


@api_router.post("/changesets/{changeset_id}/revert")
async def post_revert(request: Request, changeset_id: int) -> dict[str, Any]:
    conn = _db(request)
    did = _changeset_decision(conn, changeset_id)
    try:
        result = changes.revert_changeset(conn, did, changeset_id)
    except ChangeRejected as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {
        "changeset_id": result.changeset_id,
        "state": result.state,
        "document_version": result.document_version,
        "scorecard": _scorecard_payload(request, did),
    }


# ── weights and scoring ──────────────────────────────────────────────────────


@api_router.post("/decisions/{did}/weights")
async def post_weights(
    request: Request,
    did: str,
    weights: Annotated[dict[str, int], Body(embed=True)],
) -> dict[str, Any]:
    """Persist slider positions.

    Deliberately *not* a changeset. Weights are continuous, exploratory and
    undone by dragging back; a timeline entry per slider tick would bury the
    entries that matter under noise. `criteria_history` is the purpose-built log
    for them. An assistant proposing a weight change still goes through
    `set_criterion` like everything else.
    """
    conn = _db(request)
    _decision_or_404(conn, did)
    with conn:
        store.set_weights(conn, did, weights)
    return _scorecard_payload(request, did)


@api_router.get("/decisions/{did}/scorecard")
async def get_scorecard(request: Request, did: str) -> dict[str, Any]:
    conn = _db(request)
    _decision_or_404(conn, did)
    return _scorecard_payload(request, did)


def _scorecard_payload(request: Request, did: str) -> dict[str, Any]:
    conn = _db(request)
    settings = request.app.state.settings
    decision = _decision_or_404(conn, did)
    candidates = store.list_candidates(conn, did)
    criteria = store.build_criteria(conn, did)
    observations = store.build_observations(conn, did, stale_hours=settings.decide.stale_hours)
    # Price is not on the spec sheet, so it arrives separately and is merged in
    # under its own key. A `kind='price'` criterion scores against it, and a
    # `subject='price'` constraint reads the same cell.
    for candidate_id, cell in store.build_price_observations(
        conn,
        did,
        stale_hours=settings.decide.stale_hours,
        unknown_after_hours=settings.decide.price_unknown_hours,
    ).items():
        observations.setdefault(candidate_id, {})[store.PRICE_KEY] = cell
    constraints = store.build_constraints(conn, did)

    card = score(
        candidates=[int(c["id"]) for c in candidates],
        criteria=criteria,
        observations=observations,
        constraints=constraints,
        overrides=store.list_overrides(conn, did),
        unknown_policy=decision["unknown_policy"],
        thresholds=_thresholds(request),
    )

    weights = {c.key: c.weight for c in criteria}

    def render(entry: Any) -> dict[str, Any]:
        cells: dict[str, dict[str, Any]] = {
            key: {
                "u": cell.u,
                "certainty": cell.certainty,
                "status": cell.status,
                "display": cell.display,
                "stale": cell.stale,
                "age": staleness.humanize(cell.fetched_at) if cell.fetched_at else None,
                "source_id": cell.source_id,
                "scored": True,
            }
            for key, cell in entry.cells.items()
        }
        # Attributes with no weight are scored by nothing, so `score()` never
        # produces a cell for them — but the value is still worth showing. A
        # reference row is often what settles an argument, and dropping it made
        # a criterion dragged to zero look like data that had gone missing.
        for key, observation in observations.get(entry.candidate_id, {}).items():
            if key in cells:
                continue
            cells[key] = {
                "u": None,
                "certainty": 0.0,
                "status": observation.status,
                "display": observation.display,
                "stale": observation.stale,
                "age": staleness.humanize(observation.fetched_at)
                if observation.fetched_at
                else None,
                "source_id": observation.source_id,
                "scored": False,
            }
        return {
            "candidate_id": entry.candidate_id,
            "score": entry.score,
            "coverage": entry.coverage,
            "best": entry.best,
            "worst": entry.worst,
            "excluded": entry.excluded,
            "cells": cells,
            "constraints": [
                {
                    "id": c.constraint_id,
                    "label": c.label,
                    "outcome": c.outcome,
                    "overridden": c.overridden,
                }
                for c in entry.constraints
            ],
        }

    # The best price per day, not every observation. A raw series interleaves
    # shops — 2890 at one, 3490 at another, 2890 again — and draws a saw-tooth
    # that is about which shop was checked when, not about the price moving.
    # The daily minimum is also what the cell shows, so the line and the number
    # above it agree.
    #
    # A compact series per candidate rather than a request each: eight
    # candidates on a LAN is eight round trips for a sparkline, and the whole
    # history of a decision is a few dozen numbers.
    series: dict[int, list[dict[str, Any]]] = {}
    for row in conn.execute(
        "SELECT p.candidate_id, substr(p.observed_at, 1, 10) AS day, "
        "       MIN(p.price_min) AS price, p.domain, p.method "
        "FROM price_history p JOIN candidates c ON c.id = p.candidate_id "
        "WHERE c.decision_id = ? GROUP BY p.candidate_id, day ORDER BY day",
        (did,),
    ):
        series.setdefault(int(row["candidate_id"]), []).append(
            {
                "price": row["price"],
                "at": row["day"],
                "domain": row["domain"],
                "method": row["method"],
            }
        )

    return {
        "generated_at": iso_now(),
        "document_version": decision["document_version"],
        "price_key": store.PRICE_KEY,
        "price_series": {str(k): v for k, v in series.items()},
        # The browser recomputes score and coverage from these on every slider
        # move: score = Σ(w·c·u) / Σ(w·c). The server's own numbers above are
        # the same formula over the same inputs.
        "weights": weights,
        "ranges": {k: list(v) for k, v in card.ranges.items()},
        "too_close": card.too_close,
        "min_coverage_warn": settings.decide.min_coverage_warn,
        "unknown_policy": decision["unknown_policy"],
        "ranked": [render(entry) for entry in card.ranked],
        "excluded": [render(entry) for entry in card.excluded],
    }


# ── research: adding a candidate from a page ─────────────────────────────────


class CandidateFromUrl(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    #: Fill the spec sheet from the same page in the same trip. On by default
    #: because a URL pasted into a comparison is almost always pasted *for* its
    #: specs; off is for "just add it, I will look later".
    extract: bool = True


@api_router.post("/decisions/{did}/candidates/from-url", status_code=status.HTTP_201_CREATED)
async def add_candidate_from_url(
    request: Request, did: str, body: CandidateFromUrl
) -> dict[str, Any]:
    """Paste a product page; get a candidate and a card of proposed specs.

    The candidate itself is applied immediately — you chose the URL, so adding
    what it points at needs no approval. What the *page claims* is a different
    matter, and arrives as a proposal like any other extraction.
    """
    conn = _db(request)
    _decision_or_404(conn, did)
    fetcher = getattr(request.app.state, "fetcher", None)
    if fetcher is None:  # pragma: no cover — lifespan always builds one
        raise HTTPException(status_code=503, detail="fetcher is not available")

    page = await fetcher.fetch(body.url, role="spec")
    if not net.permits(body.url):
        raise HTTPException(status_code=400, detail="that is not an http(s) URL")

    identity = enrich.identity_from_page(page)
    model_name = identity.get("name") or body.url
    brand = identity.get("brand", "")
    # A JSON-LD name usually repeats the brand ("Sony WH-1000XM5"); dropping the
    # duplicate keeps the table readable without losing anything.
    if brand and model_name.lower().startswith(brand.lower()):
        model_name = model_name[len(brand) :].strip(" -–")

    result = _edit(
        conn,
        did,
        "add_candidate",
        {
            "brand": brand,
            "model": model_name[:120],
            "origin": "user_url",
            "manufacturer_url": page.final_url,
        },
    )
    row = conn.execute(
        "SELECT id FROM candidates WHERE decision_id = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
        (did,),
    ).fetchone()
    candidate_id = int(row["id"])

    response: dict[str, Any] = {
        **result,
        "id": candidate_id,
        "brand": brand,
        "model": model_name,
        "source": {
            "url": page.final_url,
            "blocked": page.blocked,
            "note": page.note,
            "from_cache": page.from_cache,
        },
    }
    if page.blocked or not page.text:
        # Recorded, not raised: the candidate is on the list, we simply could
        # not read the page. The reader can type the specs or point at another.
        response["extraction"] = {"note": page.note or "no readable content on that page"}
        return response

    llm = getattr(request.app.state, "llm", None)
    if not body.extract or llm is None:
        response["extraction"] = {"note": "no model configured — enter specs by hand"}
        return response

    enriched = await enrich.enrich_from_page(
        conn,
        request.app.state.settings,
        llm,
        fetcher,
        did=did,
        candidate_id=candidate_id,
        url=page.final_url,
        page=page,
    )
    response["extraction"] = {
        "changeset_id": enriched.changeset_id,
        "values": enriched.values,
        "unverified": enriched.unverified,
        "unparsed": enriched.unparsed,
        "proposed_attributes": enriched.proposed_attributes,
        "note": enriched.note,
    }
    return response


# ── the conversation ─────────────────────────────────────────────────────────


class NewTurn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


@api_router.get("/decisions/{did}/thread")
async def get_thread(request: Request, did: str) -> list[dict[str, Any]]:
    conn = _db(request)
    _decision_or_404(conn, did)
    thread_id = agent_context.thread_id_for(conn, did)
    return [
        {
            "id": int(row["id"]),
            "role": row["role"],
            "content": row["content"],
            "tools": json.loads(row["tool_calls_json"] or "[]"),
            "document_version": int(row["document_version"]),
            "credits_spent": int(row["credits_spent"]),
            "created_at": row["created_at"],
        }
        for row in conn.execute("SELECT * FROM turns WHERE thread_id = ? ORDER BY id", (thread_id,))
    ]


@api_router.post("/decisions/{did}/turns")
async def post_turn(request: Request, did: str, body: NewTurn) -> StreamingResponse:
    """Send a message; stream back what happens.

    Server-sent events rather than a single response, because a research turn
    spends most of its time searching and reading. Watching "searching Swedish
    retailers" then "read komplett.se" is the useful signal; the answer arrives
    at the end.
    """
    conn = _db(request)
    _decision_or_404(conn, did)
    llm = getattr(request.app.state, "llm", None)
    fetcher = getattr(request.app.state, "fetcher", None)
    if fetcher is None:  # pragma: no cover — lifespan always builds one
        raise HTTPException(status_code=503, detail="fetcher is not available")
    if llm is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="no model is configured — set SHORTLIST_OPENROUTER_API_KEY or "
            "SHORTLIST_ANTHROPIC_API_KEY",
        )
    scorecard = _scorecard_payload(request, did)

    def events() -> AsyncIterator[agent_loop.Event]:
        return agent_loop.run_turn(
            conn,
            request.app.state.settings,
            llm,
            fetcher,
            did=did,
            message=body.message,
            scorecard=scorecard,
            # The same client serves both protocols; passed explicitly so the
            # staging tools' dependency on an extractor is visible here rather
            # than reached for out of app.state deep inside a tool.
            extractor=llm,
        )

    try:
        run = runner.start(did, events)
    except runner.AlreadyRunning as exc:
        # Not an error the page should hide: a second POST while one is in
        # flight would spend a second turn's credits against the same document.
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return StreamingResponse(
        runner.stream(run),
        media_type="text/event-stream",
        # Without these a reverse proxy will happily buffer the whole stream and
        # deliver it as one lump at the end, which looks exactly like a hang.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api_router.get("/decisions/{did}/turns/active")
async def get_active_turn(request: Request, did: str) -> dict[str, Any]:
    """Whether a turn is in flight, so a page that comes back can rejoin it."""
    run = runner.active(did)
    if run is None:
        return {"running": False, "events": 0}
    return {"running": run.running, "events": len(run.events)}


@api_router.get("/decisions/{did}/turns/stream")
async def attach_to_turn(request: Request, did: str) -> StreamingResponse:
    """Re-attach to a turn already in progress, replayed from its first event.

    This is the half that makes the detached run visible. Backgrounding a tab on
    a phone drops the POST's connection; coming back reconnects here and sees
    everything that happened while the screen was off.
    """
    run = runner.active(did)
    if run is None:
        raise HTTPException(status_code=404, detail="no recent turn for this decision")
    return StreamingResponse(
        runner.stream(run),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@api_router.get("/admin/budget")
async def get_budget(request: Request) -> dict[str, Any]:
    conn = _db(request)
    return budget.summary(conn, request.app.state.settings.search.monthly_credit_cap)


# ── sheet and merge proposals ────────────────────────────────────────────────


@api_router.post("/sheet-proposals/{proposal_id}/accept")
async def accept_sheet_proposal(request: Request, proposal_id: int) -> dict[str, Any]:
    """Promote a proposed attribute onto the sheet, then fill it from the cache.

    The backfill is cache-only by design: adding a column must not silently
    trigger a round of searching, or "yes, that is worth comparing" stops being
    a cheap decision. Candidates whose sources are not cached simply stay
    unknown for the new column, which the table already shows honestly.
    """
    conn = _db(request)
    row = conn.execute(
        "SELECT * FROM spec_attribute_proposals WHERE id = ?", (proposal_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no such proposal")
    if row["status"] != "pending":
        raise HTTPException(status_code=409, detail=f"already {row['status']}")

    did = str(row["decision_id"])
    draft = json.loads(row["proposed"])
    result = _edit(conn, did, "add_attribute", {**draft, "added_by": "llm_amendment"})
    with conn:
        conn.execute(
            "UPDATE spec_attribute_proposals SET status = 'accepted', resolved_at = ? WHERE id = ?",
            (iso_now(), proposal_id),
        )

    backfilled: list[int] = []
    llm = getattr(request.app.state, "llm", None)
    fetcher = getattr(request.app.state, "fetcher", None)
    if llm is not None and fetcher is not None:
        backfilled = await enrich.backfill_attribute(
            conn,
            request.app.state.settings,
            llm,
            fetcher,
            did=did,
            attribute_key=str(draft["key"]),
        )
    return {**result, "key": draft["key"], "backfilled_changesets": backfilled}


@api_router.post("/sheet-proposals/{proposal_id}/reject")
async def reject_sheet_proposal(request: Request, proposal_id: int) -> dict[str, str]:
    conn = _db(request)
    with conn:
        conn.execute(
            "UPDATE spec_attribute_proposals SET status = 'rejected', resolved_at = ? "
            "WHERE id = ? AND status = 'pending'",
            (iso_now(), proposal_id),
        )
    return {"status": "rejected"}


class MergeResolution(BaseModel):
    action: Literal["merge", "keep_separate"]
    #: Which of the pair survives. Defaults to the older row, which is usually
    #: the one already researched.
    keep_id: int | None = None


@api_router.post("/merge-proposals/{proposal_id}/resolve")
async def resolve_merge(
    request: Request, proposal_id: int, body: MergeResolution
) -> dict[str, Any]:
    conn = _db(request)
    row = conn.execute("SELECT * FROM merge_proposals WHERE id = ?", (proposal_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no such proposal")
    if row["status"] != "pending":
        raise HTTPException(status_code=409, detail=f"already {row['status']}")

    if body.action == "keep_separate":
        with conn:
            conn.execute(
                "UPDATE merge_proposals SET status = 'kept_separate' WHERE id = ?", (proposal_id,)
            )
        return {"status": "kept_separate"}

    keep = body.keep_id or int(row["left_id"])
    drop = int(row["right_id"]) if keep == int(row["left_id"]) else int(row["left_id"])
    with conn:
        identity.merge(conn, keep, drop)
        conn.execute("UPDATE merge_proposals SET status = 'merged' WHERE id = ?", (proposal_id,))
    return {"status": "merged", "kept": keep, "dropped": drop}


# ── prices ───────────────────────────────────────────────────────────────────


@api_router.get("/candidates/{candidate_id}/prices")
async def get_prices(request: Request, candidate_id: int) -> dict[str, Any]:
    """Everything observed for one candidate, newest first, plus its targets."""
    conn = _db(request)
    _decision_of_candidate(conn, candidate_id)
    history = store.price_history(conn, candidate_id)
    return {
        "history": [
            {
                **row,
                "age": staleness.humanize(row["observed_at"]),
                "stale": staleness.is_stale(
                    row["observed_at"],
                    "price",
                    stale_hours=request.app.state.settings.decide.stale_hours,
                ),
            }
            for row in history
        ],
        "targets": [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM offer_targets WHERE candidate_id = ? ORDER BY id",
                (candidate_id,),
            )
        ],
    }


class NewOfferTarget(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    retailer: str = ""


@api_router.post("/candidates/{candidate_id}/offer-targets", status_code=status.HTTP_201_CREATED)
async def add_offer_target(
    request: Request, candidate_id: int, body: NewOfferTarget
) -> dict[str, Any]:
    conn = _db(request)
    _decision_of_candidate(conn, candidate_id)
    with conn:
        target_id = prices.add_target(
            conn,
            candidate_id=candidate_id,
            url=body.url,
            retailer=body.retailer,
            added_by="user",
        )
    return {"id": target_id}


class ManualPrice(BaseModel):
    price: float = Field(gt=0)
    retailer: str = ""
    currency: str = "SEK"


@api_router.put("/candidates/{candidate_id}/price")
async def set_price(request: Request, candidate_id: int, body: ManualPrice) -> dict[str, Any]:
    """A price you saw yourself. Full confidence, and dated now."""
    conn = _db(request)
    did = _decision_of_candidate(conn, candidate_id)
    return _edit(
        conn,
        did,
        "record_price",
        {
            "candidate_id": candidate_id,
            "price_min": body.price,
            "price_max": body.price,
            "currency": body.currency,
            "method": "manual",
            "retailer": body.retailer,
            "domain": body.retailer,
        },
    )


@api_router.post("/decisions/{did}/prices/refresh")
async def post_refresh(request: Request, did: str) -> dict[str, Any]:
    conn = _db(request)
    _decision_or_404(conn, did)
    fetcher = getattr(request.app.state, "fetcher", None)
    if fetcher is None:  # pragma: no cover — lifespan always builds one
        raise HTTPException(status_code=503, detail="fetcher is not available")
    result = await refresh.refresh_decision(conn, request.app.state.settings, fetcher, did=did)
    return {
        "checked": result.checked,
        "observed": result.observed,
        "blocked": result.blocked,
        "changeset_id": result.changeset_id,
        "applied": result.applied,
        "scorecard": _scorecard_payload(request, did),
    }


# ── admin: settings and models ───────────────────────────────────────────────


@api_router.get("/admin/models")
async def get_models(request: Request) -> dict[str, Any]:
    """What the console may choose from, and what is running now."""
    settings = request.app.state.settings
    return {
        "verified_on": catalogue.VERIFIED_ON,
        "chains": {
            chain: {
                "running": [tier.model for tier in getattr(settings.llm, chain)],
                "options": [
                    {
                        "id": model.litellm_id,
                        "label": model.label,
                        "price_in": model.price_in,
                        "price_out": model.price_out,
                        "cost_hint": model.cost_hint,
                        "context": model.context,
                        "note": model.note,
                        "open_weight": model.open_weight,
                    }
                    for model in catalogue.options(chain)
                ],
            }
            for chain in ("chat", "extract")
        },
    }


@api_router.get("/admin/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    """Every overridable key: what is stored, what is running, and whether the
    two agree. A saved value that is not yet in effect must not look like one
    that is."""
    settings = request.app.state.settings
    stored = overrides.load_flat(settings.data_dir)
    rows = []
    pending = False
    for key in sorted(overrides.OVERRIDABLE_KEYS):
        running = overrides.current(settings, key)
        saved = stored.get(key)
        differs = key in stored and overrides.normalised(settings, key, saved) != running
        pending = pending or differs
        rows.append({"key": key, "running": running, "stored": saved, "pending_restart": differs})
    return {"settings": rows, "pending_restart": pending}


class SettingsPatch(BaseModel):
    #: Dotted keys from OVERRIDABLE_KEYS. Anything else is refused with a reason.
    values: dict[str, Any]


@api_router.put("/admin/settings")
async def put_settings(request: Request, body: SettingsPatch) -> dict[str, Any]:
    """Store overrides, after checking they would actually boot.

    Validated by re-running the same pydantic models the application starts
    with, so a bad value is rejected here with a reason rather than discovered
    as a start-up crash — a console that can brick its own application is worse
    than no console.
    """
    settings = request.app.state.settings

    for key in body.values:
        why = overrides.rejected(key)
        if why is not None:
            raise HTTPException(status_code=422, detail=f"{key}: {why}")

    # A model has to be one we offer. Free text is accepted by every validator
    # here and then fails at the first real call, looking like an outage.
    for chain in ("chat", "extract"):
        tiers = body.values.get(f"llm.{chain}")
        if tiers is None:
            continue
        if not isinstance(tiers, list) or not tiers:
            raise HTTPException(status_code=422, detail=f"llm.{chain} must be a non-empty list")
        for tier in tiers:
            model = (tier or {}).get("model") if isinstance(tier, dict) else None
            if not model or not catalogue.is_offered(chain, str(model)):
                raise HTTPException(
                    status_code=422,
                    detail=f"{model!r} is not offered for the {chain} chain",
                )

    merged = {**overrides.load_flat(settings.data_dir), **body.values}
    try:
        overrides.validate(settings, body.values)
    except (ValidationError, ValueError) as exc:
        detail = exc.errors()[0] if isinstance(exc, ValidationError) else str(exc)
        raise HTTPException(status_code=422, detail=f"would not start: {detail}") from exc

    overrides.save(settings.data_dir, merged)
    return {
        "saved": sorted(body.values),
        "pending_restart": True,
        "note": "Stored. It takes effect when the container restarts — ./deploy apply.",
    }


@api_router.get("/admin/usage")
async def get_usage(request: Request, days: int = 30) -> dict[str, Any]:
    """Token consumption and what it cost, by model and by day.

    Costed from the catalogue's own verified prices rather than from the
    `cost_usd` recorded at call time: litellm's price table lags new OpenRouter
    ids by days and returns zero for ones it does not know, which on a usage
    page is indistinguishable from a call that was free. `recorded_cost` is kept
    alongside so the two can be compared.
    """
    conn = _db(request)
    since = (utcnow() - timedelta(days=max(1, min(days, 365)))).isoformat(timespec="seconds")

    totals = {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "recorded_cost_usd": 0.0,
        "unpriced_calls": 0,
    }
    by_model: dict[str, dict[str, Any]] = {}
    by_day: dict[str, dict[str, Any]] = {}
    by_decision: dict[str, dict[str, Any]] = {}

    for row in conn.execute(
        "SELECT * FROM metric_events WHERE kind = 'llm_call' AND created_at >= ? "
        "ORDER BY created_at",
        (since,),
    ):
        try:
            meta = json.loads(row["meta"] or "{}")
        except ValueError:
            continue
        model = str(meta.get("model") or "unknown")
        tokens_in = int(meta.get("input_tokens") or 0)
        tokens_out = int(meta.get("output_tokens") or 0)
        cost = catalogue.cost_of(model, tokens_in, tokens_out)
        day = str(row["created_at"])[:10]

        totals["calls"] += 1
        totals["input_tokens"] += tokens_in
        totals["output_tokens"] += tokens_out
        totals["recorded_cost_usd"] += float(row["value"] or 0)
        if cost is None:
            totals["unpriced_calls"] += 1
        else:
            totals["cost_usd"] += cost

        for bucket, key in ((by_model, model), (by_day, day)):
            entry = bucket.setdefault(
                key, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            )
            entry["calls"] += 1
            entry["input_tokens"] += tokens_in
            entry["output_tokens"] += tokens_out
            entry["cost_usd"] += cost or 0.0

        if row["decision_id"]:
            entry = by_decision.setdefault(
                str(row["decision_id"]), {"calls": 0, "cost_usd": 0.0, "title": ""}
            )
            entry["calls"] += 1
            entry["cost_usd"] += cost or 0.0

    for decision_id, entry in by_decision.items():
        found = store.get_decision(conn, decision_id)
        entry["title"] = found["title"] if found else decision_id

    searches = conn.execute(
        "SELECT COUNT(*) AS calls, COALESCE(SUM(credits), 0) AS credits, "
        "       COALESCE(SUM(cached), 0) AS cached "
        "FROM search_calls WHERE created_at >= ?",
        (since,),
    ).fetchone()

    def rows(bucket: dict[str, dict[str, Any]], label: str) -> list[dict[str, Any]]:
        return sorted(
            ({label: k, **v} for k, v in bucket.items()),
            key=lambda r: -float(r["cost_usd"]),
        )

    return {
        "since": since,
        "days": days,
        "totals": totals,
        "by_model": rows(by_model, "model"),
        "by_day": sorted(({"day": k, **v} for k, v in by_day.items()), key=lambda r: r["day"]),
        "by_decision": rows(by_decision, "decision_id"),
        "search": {
            "calls": int(searches["calls"]),
            "credits": int(searches["credits"]),
            "from_cache": int(searches["cached"]),
        },
        "priced_from": catalogue.VERIFIED_ON,
    }
