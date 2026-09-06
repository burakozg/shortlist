"""Turning evidence into proposed spec values.

Two doors in, one path after that:

    a fetched page      ┐
                        ├→ extract against the sheet → verify the quote
    a search extract    ┘   → normalise the unit → propose

**Why a search extract is a first-class source here.** The plan called for
search to supply URLs and for the content to come from our own fetching. That
did not survive contact with the Swedish retail web: measured on 2026-09-06,
`elgiganten.se` answers 429, `netonnet.se` and `inet.se` answer 403, and
`webhallen.com`, `power.se` and `sony.se` — the manufacturer — return a
JavaScript shell with nothing in it. For much of the market the search engine's
extract is the only evidence there is. It is a fragment chosen by a third party,
so it is capped at `decide.certainty_snippet` rather than at a page's certainty,
and the cell records where it came from. Weaker evidence, clearly labelled,
beats a gap.

**The model never types a specification.** It points at a source; the extractor
reads it. That is what makes the quote check meaningful — a value invented
rather than read has no text to appear in, and is stored as `unverified` with
its certainty cut. It does not catch a plausible number lifted from the wrong
row of the right table; nothing cheap does, which is why every cell links to its
source and its raw text.

Nothing here writes to the document. It returns pending changesets, because
extraction is the assistant proposing and the reader deciding.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from .. import changes, net, store
from ..changes import kinds
from ..config import Settings
from ..llm.base import LLMUnavailable, StructuredLLM
from ..llm.models import Extraction
from ..logging_setup import get_logger
from ..utils import iso_now
from . import cache, extract, trust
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


async def _extract_and_stage(
    conn: sqlite3.Connection,
    settings: Settings,
    llm: StructuredLLM,
    *,
    did: str,
    candidate_id: int,
    text: str,
    url: str,
    source_id: int,
    source_label: str,
    brand: str,
    fetched_at: str | None,
    certainty_cap: float = 1.0,
    only_keys: set[str] | None = None,
) -> EnrichResult:
    """The shared path.

    ``certainty_cap`` is what this *kind* of evidence is worth at best: 1.0 for
    a page we read ourselves, `decide.certainty_snippet` for a fragment a search
    engine chose. The model's own confidence and the source's trust tier
    multiply into it, so a confident read of a forum snippet stays cheap.
    """
    from ..llm import prompts  # local: keeps prompt loading off the import path

    candidate = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
    if candidate is None:
        raise ValueError(f"no candidate {candidate_id}")

    attributes = store.list_attributes(conn, did)
    # A backfill asks about one column. Narrowing the *sheet* rather than
    # filtering the answer keeps the prompt small and stops the model
    # re-proposing values for cells that already have them.
    if only_keys is not None:
        attributes = [a for a in attributes if a["key"] in only_keys]
    by_key = {a["key"]: a for a in attributes}
    name = f"{candidate['brand']} {candidate['model']}".strip()

    system, user, version = prompts.render(
        "extract_specs", 1, sheet=format_sheet(attributes), candidate=name, url=url, page=text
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

    tier = trust.tier_of(url, settings.trust, brand=brand)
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
                        rationale=f"{source_label} says this does not apply",
                        source_id=source_id,
                        certainty=1.0,
                    )
                )
            # A plain 'unknown' is proposed as nothing at all: the cell already
            # reads unknown, and a card full of "still don't know" is noise.
            continue

        verified = extract.appears_in(value.raw_text, text)
        if not verified:
            unverified += 1
            log.warning(
                "enrich.unverified",
                candidate_id=candidate_id,
                key=value.key,
                quoted=value.raw_text[:80],
            )

        certainty = min(
            certainty_cap, max(0.0, value.confidence * trust.weight_of(tier, settings.trust))
        )
        if not verified:
            certainty = min(certainty, settings.decide.certainty_unverified)

        # Parsed here only to *report* whether it will land as a number; the
        # change layer parses it again on apply, from the same function, so the
        # stored value cannot disagree with what the card showed.
        if kinds.parse_cell(value.raw_text, dict(attribute))["status"] == "unparsed":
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
                    "fetched_at": fetched_at,
                },
                rationale=(
                    f"quoted from {source_label}"
                    if verified
                    else f"NOT FOUND in {source_label} — treat with suspicion"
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
            note=f"{source_label} stated none of the sheet's attributes",
        )

    with conn:
        changeset_id = changes.propose(
            conn,
            did,
            origin="assistant",
            summary=f"{len(drafts)} values for {name} from {source_label}",
            drafts=drafts,
        )
    log.info(
        "enrich.proposed",
        candidate_id=candidate_id,
        values=len(drafts),
        unverified=unverified,
        unparsed=unparsed,
        source=url,
        certainty_cap=certainty_cap,
    )
    return EnrichResult(
        changeset_id,
        source_id,
        len(drafts),
        unverified,
        unparsed,
        len(extraction.proposed_attributes),
    )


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
    candidate = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
    if candidate is None:
        raise ValueError(f"no candidate {candidate_id}")
    brand = str(candidate["brand"])

    fetched = page or await fetcher.fetch(url, role="spec")
    source_id = fetcher.record_source(did, fetched, role="spec", brand=brand)
    conn.commit()

    if not fetched.text:
        return EnrichResult(None, source_id, 0, 0, 0, 0, note=fetched.note or "no page content")

    return await _extract_and_stage(
        conn,
        settings,
        llm,
        did=did,
        candidate_id=candidate_id,
        text=fetched.text,
        url=fetched.final_url,
        source_id=source_id,
        source_label=net.registrable_domain(fetched.final_url) or "the page",
        brand=brand,
        fetched_at=fetched.fetched_at,
        certainty_cap=1.0,
    )


async def enrich_from_snippet(
    conn: sqlite3.Connection,
    settings: Settings,
    llm: StructuredLLM,
    fetcher: Fetcher,
    *,
    did: str,
    candidate_id: int,
    url: str,
    title: str,
    snippet: str,
) -> EnrichResult:
    """Read a search engine's extract, for the pages that cannot be fetched.

    Recorded against a source whose role is `search_result` and capped at
    `decide.certainty_snippet`, so a cell filled this way is visibly weaker than
    one read off a page — and visibly better than the gap it replaces.
    """
    candidate = conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
    if candidate is None:
        raise ValueError(f"no candidate {candidate_id}")
    brand = str(candidate["brand"])

    source_id = fetcher.record_snippet_source(
        did, url=url, title=title, snippet=snippet, brand=brand
    )
    conn.commit()
    if not snippet.strip():
        return EnrichResult(None, source_id, 0, 0, 0, 0, note="the search result had no extract")

    return await _extract_and_stage(
        conn,
        settings,
        llm,
        did=did,
        candidate_id=candidate_id,
        # The title goes in with the extract: it is often where the model number
        # and the capacity live, and the extract alone can be ambiguous about
        # which variant it describes.
        text=f"{title}\n\n{snippet}",
        url=url,
        source_id=source_id,
        source_label=f"a search extract of {net.registrable_domain(url) or url}",
        brand=brand,
        fetched_at=iso_now(),
        certainty_cap=settings.decide.certainty_snippet,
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


async def backfill_attribute(
    conn: sqlite3.Connection,
    settings: Settings,
    llm: StructuredLLM,
    fetcher: Fetcher,
    *,
    did: str,
    attribute_key: str,
) -> list[int]:
    """Fill a newly accepted attribute for the candidates already researched.

    **From the cache only.** Promoting an attribute must not silently cost a
    round of searching — that is the difference between "yes, add that column"
    being a cheap decision and an expensive one. A candidate whose sources are
    not in the page cache simply stays unknown for the new column, which the
    table already shows honestly.

    Returns the changesets proposed, one per candidate.
    """
    attribute = conn.execute(
        "SELECT * FROM spec_attributes WHERE decision_id = ? AND key = ?", (did, attribute_key)
    ).fetchone()
    if attribute is None:
        return []

    proposed: list[int] = []
    for candidate in store.list_candidates(conn, did):
        source = conn.execute(
            "SELECT s.* FROM sources s "
            "JOIN spec_values v ON v.source_id = s.id "
            "WHERE s.decision_id = ? AND v.candidate_id = ? AND s.role IN ('spec','offer') "
            "ORDER BY s.fetched_at DESC LIMIT 1",
            (did, candidate["id"]),
        ).fetchone()
        if source is None:
            continue
        page = cache.get(conn, str(source["url"]), role="spec", ttl_hours={"spec": 24 * 3650})
        if page is None or not page.text:
            continue

        result = await _extract_and_stage(
            conn,
            settings,
            llm,
            did=did,
            candidate_id=int(candidate["id"]),
            text=page.text,
            url=str(source["url"]),
            source_id=int(source["id"]),
            source_label=f"{net.registrable_domain(str(source['url']))} (from cache)",
            brand=str(candidate["brand"]),
            fetched_at=page.fetched_at,
            certainty_cap=1.0,
            only_keys={attribute_key},
        )
        if result.changeset_id:
            proposed.append(result.changeset_id)
    log.info("enrich.backfilled", decision_id=did, attribute=attribute_key, proposed=len(proposed))
    return proposed
