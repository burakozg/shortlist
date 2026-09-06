"""Turning a fetched page into proposed spec values.

The pipeline is short and every step exists to keep a wrong answer visible
rather than plausible:

    fetch → record the source → extract against the sheet → verify the quote
          → normalise the unit → propose

**The quote check is the cheapest useful defence there is.** Every extracted
value has to include the text as the page printed it, and that text has to
actually appear in the page. A fabricated specification fails it and is
downgraded to `unverified` with its certainty cut, rather than sitting in the
table looking like a measurement. It does not catch a plausible number lifted
from the wrong row of the right table — nothing cheap does — which is why every
cell links to its source and its raw text.

Nothing here writes. It returns a pending changeset, because extraction is the
assistant proposing and the reader deciding.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from .. import changes, net, store
from ..changes import kinds
from ..config import Settings
from ..decide import units
from ..llm.base import LLMUnavailable, StructuredLLM
from ..llm.models import Extraction
from ..logging_setup import get_logger
from ..utils import iso_now
from . import extract, trust
from .fetch import Fetched, Fetcher

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class EnrichResult:
    changeset_id: int | None
    source_id: int | None
    values: int
    unverified: int
    unparsed: int
    proposed_attributes: int
    note: str = ""


def format_sheet(attributes: list[dict[str, Any]]) -> str:
    """The spec sheet as prompt text.

    Rendered from data rather than templated per category — the same mechanism
    podcast-digest uses for its interest profile, and the reason this works for
    headphones and cars without a branch anywhere.
    """
    if not attributes:
        return "(the sheet is empty — return no values)"
    lines = []
    for attribute in attributes:
        bits = [f"- `{attribute['key']}` — {attribute['label']}"]
        if attribute["unit"]:
            bits.append(f"in {attribute['unit']}")
        bits.append(f"({attribute['datatype']})")
        if attribute["description"]:
            bits.append(f": {attribute['description']}")
        if attribute["extraction_hint"]:
            bits.append(f"— usually printed as {attribute['extraction_hint']}")
        lines.append(" ".join(bits))
    return "\n".join(lines)


def _certainty(model_confidence: float, tier: str, cfg: Settings) -> float:
    """How much this value's evidence is worth.

    Two independent judgements multiplied: how sure the model is that it found
    the right field, and how much the site it came from is worth. A confident
    read of a forum post is still a forum post.
    """
    return max(0.0, min(1.0, model_confidence * trust.weight_of(tier, cfg.trust)))


async def enrich_from_page(
    conn: sqlite3.Connection,
    settings: Settings,
    llm: StructuredLLM,
    fetcher: Fetcher,
    *,
    did: str,
    candidate_id: int,
    url: str,
    page: Fetched | None = None,
) -> EnrichResult:
    """Read ``url`` for ``candidate_id`` and propose what it says."""
    from ..llm import prompts  # local: keeps prompt loading off the import path

    candidate = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
    if candidate is None:
        raise ValueError(f"no candidate {candidate_id}")

    fetched = page or await fetcher.fetch(url, role="spec")
    source_id = fetcher.record_source(did, fetched, role="spec", brand=str(candidate["brand"]))
    conn.commit()

    if not fetched.text:
        return EnrichResult(None, source_id, 0, 0, 0, 0, note=fetched.note or "no page content")

    attributes = store.list_attributes(conn, did)
    by_key = {a["key"]: a for a in attributes}
    name = f"{candidate['brand']} {candidate['model']}".strip()

    system, user, version = prompts.render(
        "extract_specs",
        1,
        sheet=format_sheet(attributes),
        candidate=name,
        url=fetched.final_url,
        page=fetched.text,
    )
    try:
        extraction, _meta = await llm.complete_structured(
            chain="extract",
            system=system,
            user=user,
            response_model=Extraction,
            prompt_version=version,
        )
    except LLMUnavailable as exc:
        log.warning("enrich.deferred", candidate_id=candidate_id, error=str(exc))
        return EnrichResult(None, source_id, 0, 0, 0, 0, note="no model reachable")

    tier = trust.tier_of(fetched.final_url, settings.trust, brand=str(candidate["brand"]))
    drafts: list[changes.ChangeDraft] = []
    unverified = unparsed = 0

    for value in extraction.values:
        attribute = by_key.get(value.key)
        if attribute is None:
            # The model answered about a column that is not on the sheet. Not an
            # error worth surfacing — just not something this table has room for.
            continue
        if value.status != "known" or not value.raw_text.strip():
            if value.status == "not_applicable":
                drafts.append(
                    changes.ChangeDraft(
                        kind="set_spec_value",
                        payload={
                            "candidate_id": candidate_id,
                            "attribute_key": value.key,
                            "status": "not_applicable",
                            "extracted_by": "llm",
                            "source_id": source_id,
                        },
                        rationale="the page says this does not apply",
                        source_id=source_id,
                        certainty=1.0,
                    )
                )
            # A plain 'unknown' is proposed as nothing at all: the cell already
            # reads unknown, and a card full of "still don't know" is noise.
            continue

        verified = extract.appears_in(value.raw_text, fetched.text)
        if not verified:
            unverified += 1
            log.warning(
                "enrich.unverified",
                candidate_id=candidate_id,
                key=value.key,
                quoted=value.raw_text[:80],
            )

        certainty = _certainty(value.confidence, tier, settings)
        if not verified:
            certainty = min(certainty, settings.decide.certainty_unverified)

        # Parsed here only to *report* whether it will land as a number; the
        # change layer parses it again on apply, from the same function, so the
        # stored value cannot disagree with what the card showed.
        parsed = kinds.parse_cell(value.raw_text, dict(attribute))
        if parsed["status"] == "unparsed":
            unparsed += 1

        drafts.append(
            changes.ChangeDraft(
                kind="set_spec_value",
                payload={
                    "candidate_id": candidate_id,
                    "attribute_key": value.key,
                    "raw_text": value.raw_text,
                    "status": "known" if verified else "unverified",
                    "certainty": certainty,
                    "source_id": source_id,
                    "extracted_by": "llm",
                    "prompt_version": version,
                    "fetched_at": fetched.fetched_at,
                },
                rationale=(
                    "quoted from the page"
                    if verified
                    else "NOT FOUND on the page — treat with suspicion"
                ),
                source_id=source_id,
                certainty=certainty,
            )
        )

    for proposal in extraction.proposed_attributes:
        conn.execute(
            "INSERT INTO spec_attribute_proposals (decision_id, candidate_id, proposed, "
            "evidence, source_id, status, created_at) VALUES (?,?,?,?,?, 'pending', ?)",
            (
                did,
                candidate_id,
                proposal.attribute.model_dump_json(),
                proposal.evidence,
                source_id,
                iso_now(),
            ),
        )

    if not drafts:
        conn.commit()
        return EnrichResult(
            None,
            source_id,
            0,
            unverified,
            unparsed,
            len(extraction.proposed_attributes),
            note="the page stated none of the sheet's attributes",
        )

    with conn:
        changeset_id = changes.propose(
            conn,
            did,
            origin="assistant",
            summary=(
                f"{len(drafts)} values for {name} from {net.registrable_domain(fetched.final_url)}"
            ),
            drafts=drafts,
        )
    log.info(
        "enrich.proposed",
        candidate_id=candidate_id,
        values=len(drafts),
        unverified=unverified,
        unparsed=unparsed,
        source=fetched.final_url,
    )
    return EnrichResult(
        changeset_id,
        source_id,
        len(drafts),
        unverified,
        unparsed,
        len(extraction.proposed_attributes),
    )


def identity_from_page(fetched: Fetched) -> dict[str, str]:
    """Brand, model and GTIN from a product page's JSON-LD, if it has any.

    Falls back to the page title, which is wrong often enough that the caller
    should let the reader correct it — but is right often enough to save typing.
    """
    product = extract.find_product(fetched.jsonld)
    if product:
        found = extract.identity_of(product)
        if found.get("name"):
            return found
    title = fetched.title
    # "Sony WH-1000XM5 Trådlösa hörlurar | Elgiganten" — everything after a pipe
    # or an en dash is the retailer talking about itself.
    for separator in ("|", " – ", " - ", "»"):
        if separator in title:
            title = title.split(separator)[0]
    return {"name": title.strip()}


def normalise_preview(raw_text: str, attribute: dict[str, Any]) -> float | None:
    """What this text will become, for showing on the card before it is applied."""
    try:
        return units.parse_quantity(raw_text, attribute.get("unit"))
    except units.ConversionError:
        return None
