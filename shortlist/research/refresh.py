"""Re-checking prices. The one job that runs on a schedule.

**It costs no search credits.** A refresh re-reads URLs already stored as
`offer_targets`; it never searches for them again. That is the whole reason the
targets table exists, and it is what makes a daily refresh across every open
decision affordable.

Observations go through the change layer like everything else, so they appear in
the timeline and can be undone — but `changes.auto_apply_kinds` lists
`record_price` by default, so a scheduled run applies its own findings. The
justification is narrow and worth restating: an observation is append-only and
timestamped, so it overwrites nothing, and gating it behind approval would mean
the document is stale exactly whenever nobody has logged in. Empty that setting
and a refresh waits like every other proposal.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from uuid import uuid4

from .. import changes, store
from ..config import Settings
from ..logging_setup import get_logger
from ..utils import iso_now
from . import prices
from .fetch import Fetcher

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RefreshResult:
    decision_id: str
    checked: int
    observed: int
    blocked: int
    changeset_id: int | None
    applied: bool


async def refresh_decision(
    conn: sqlite3.Connection,
    settings: Settings,
    fetcher: Fetcher,
    *,
    did: str,
) -> RefreshResult:
    """Re-check every active offer URL for one decision."""
    # uuid, not a hash of the timestamp: `iso_now()` has second resolution, and
    # two refreshes inside one second — a fast decision, a retry, a test — then
    # collide on the primary key and crash the run.
    run_id = f"price-{did}-{uuid4().hex[:12]}"
    with conn:
        conn.execute(
            "INSERT INTO runs (id, decision_id, kind, status, started_at, created_at) "
            "VALUES (?,?, 'price_refresh', 'running', ?, ?)",
            (run_id, did, iso_now(), iso_now()),
        )

    targets = conn.execute(
        "SELECT t.*, c.brand FROM offer_targets t JOIN candidates c ON c.id = t.candidate_id "
        "WHERE c.decision_id = ? AND t.active = 1 AND c.status NOT IN ('rejected','merged') "
        "ORDER BY t.last_checked_at IS NOT NULL, t.last_checked_at",
        (did,),
    ).fetchall()

    drafts: list[changes.ChangeDraft] = []
    blocked = 0
    for target in targets:
        observation, source_id = await prices.read_target(
            conn, settings, fetcher, did=did, target=target, brand=str(target["brand"])
        )
        conn.commit()
        if observation is None:
            blocked += 1
            continue
        drafts.append(
            changes.ChangeDraft(
                kind="record_price",
                payload={
                    "candidate_id": int(target["candidate_id"]),
                    "price_min": observation.price_min,
                    "price_max": observation.price_max,
                    "currency": observation.currency,
                    "method": observation.method,
                    "availability": observation.availability,
                    "retailer": str(target["retailer"]),
                    "domain": str(target["domain"]),
                    "source_id": source_id,
                    "offer_target_id": int(target["id"]),
                    "observed_at": iso_now(),
                },
                rationale=f"read from {target['domain']} via {observation.method}",
                source_id=source_id,
                certainty=observation.confidence,
            )
        )

    changeset_id: int | None = None
    applied = False
    if drafts:
        with conn:
            changeset_id = changes.propose(
                conn,
                did,
                origin="scheduler",
                summary=f"{len(drafts)} prices re-checked",
                drafts=drafts,
            )
        if "record_price" in settings.changes.auto_apply_kinds:
            changes.apply_changeset(conn, did, changeset_id)
            applied = True

    with conn:
        conn.execute(
            "UPDATE runs SET status = 'done', finished_at = ?, fetches = ? WHERE id = ?",
            (iso_now(), len(targets), run_id),
        )
    log.info(
        "refresh.done",
        decision_id=did,
        checked=len(targets),
        observed=len(drafts),
        blocked=blocked,
        applied=applied,
    )
    return RefreshResult(did, len(targets), len(drafts), blocked, changeset_id, applied)


async def refresh_all(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher
) -> list[RefreshResult]:
    """Every decision that is still being decided.

    Archived and decided decisions are skipped: their prices are history, and
    re-checking them would spend the politeness budget on questions nobody is
    asking.
    """
    results = []
    for decision in store.list_decisions(conn):
        if decision["status"] in ("decided", "archived"):
            continue
        results.append(await refresh_decision(conn, settings, fetcher, did=str(decision["id"])))
    return results
