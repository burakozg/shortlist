"""The tools that propose.

Every one of these ends in `changes.propose`, which writes to `changesets` and
`changes` and to nothing else. There is no path from here to the document —
applying is a separate act the reader performs. A tool that returns
`staged: 3 changes` has changed nothing anyone can see in the table.

**The model never types a specification.** There is deliberately no
`set_spec_value` tool. It calls `research_candidate`, which reads a source and
runs the extractor, so every proposed value is a quote that can be checked
against the text it came from. A tool that let the model supply values directly
would make the quote check meaningless — there would be nothing to check
against — and that check is most of what stands between a comparison and
plausible fiction.

What the model *is* trusted to supply is judgement: which products are worth
comparing, what weight something deserves, what the brief implies as a limit.
Those are proposals a person reads and decides on, which is the right shape for
a judgement.
"""

from __future__ import annotations

from typing import Any

from ... import changes
from ...logging_setup import get_logger
from ...research import enrich, identity
from ...search import base as search
from .read import ToolContext

log = get_logger(__name__)

DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "propose_candidates",
            "description": (
                "Suggest products worth comparing. They do not join the shortlist "
                "until the person accepts them, so propose the ones you can "
                "justify rather than everything you found. Give each a reason in "
                "their terms, not the manufacturer's."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "maxItems": 8,
                        "items": {
                            "type": "object",
                            "properties": {
                                "brand": {"type": "string"},
                                "model": {"type": "string"},
                                "variant": {
                                    "type": "string",
                                    "description": "Colour or capacity, if it matters",
                                },
                                "rationale": {
                                    "type": "string",
                                    "description": "One line on why this one, for them",
                                },
                            },
                            "required": ["model", "rationale"],
                        },
                    }
                },
                "required": ["candidates"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "research_candidate",
            "description": (
                "Read a source about one candidate and propose what it says for "
                "every column on the sheet. This is the only way values reach the "
                "table — you cannot enter them yourself, because each one has to "
                "be a quote that can be checked against its source. Give the URL "
                "of a product or spec page. If the page cannot be fetched, a "
                "search extract of it is used instead, at lower confidence — so "
                "search for the page first, then pass its URL here."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "url": {"type": "string", "description": "The page to read"},
                },
                "required": ["candidate_id", "url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_criteria",
            "description": (
                "Suggest how much something should weigh, or a criterion the "
                "sheet is missing. Use it when what they have said does not match "
                "the weights — not to tidy up. A weight is theirs to set."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "criteria": {
                        "type": "array",
                        "maxItems": 6,
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {
                                    "type": "string",
                                    "description": "The attribute key this scores",
                                },
                                "label": {"type": "string"},
                                "weight": {"type": "integer", "minimum": 0, "maximum": 10},
                                "direction": {
                                    "type": "string",
                                    "enum": ["higher_better", "lower_better", "target"],
                                },
                                "rationale": {"type": "string"},
                            },
                            "required": ["key", "label", "weight", "rationale"],
                        },
                    }
                },
                "required": ["criteria"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_constraint",
            "description": (
                "Suggest a hard limit — a budget, a required feature. Only from "
                "something they actually said. A limit you inferred from what is "
                "typical is not their limit, and a candidate excluded by an "
                "invented constraint is one they never get to see."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "e.g. 'Under 3000 kr'"},
                    "subject": {
                        "type": "string",
                        "description": "An attribute key, or 'price'",
                    },
                    "op": {
                        "type": "string",
                        "enum": [
                            "max",
                            "min",
                            "equals",
                            "one_of",
                            "contains",
                            "is_true",
                            "is_false",
                        ],
                    },
                    "value_num": {"type": "number"},
                    "value_text": {"type": "string"},
                    "rationale": {"type": "string", "description": "What they said"},
                },
                "required": ["label", "subject", "op", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_candidate_status",
            "description": (
                "Suggest taking something off the shortlist, or putting it back. "
                "Say why: 'fails the budget by 400 kr' is useful, 'not a good "
                "fit' is not."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "status": {
                        "type": "string",
                        "enum": ["accepted", "rejected", "pinned"],
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["candidate_id", "status", "rationale"],
            },
        },
    },
]


async def dispatch(context: ToolContext, name: str, arguments: dict[str, Any]) -> str:
    handler = {
        "propose_candidates": _propose_candidates,
        "research_candidate": _research_candidate,
        "propose_criteria": _propose_criteria,
        "propose_constraint": _propose_constraint,
        "propose_candidate_status": _propose_status,
    }.get(name)
    if handler is None:
        return f"There is no tool called {name!r}."
    try:
        return await handler(context, arguments)
    except Exception as exc:
        log.warning("tool.failed", tool=name, error=type(exc).__name__, exc_info=True)
        return f"That tool failed ({type(exc).__name__}). Try a different approach."


def _staged(count: int, what: str) -> str:
    return (
        f"Staged {count} {what}. Nothing has changed in the document — they are "
        "waiting for the person to accept or decline. Tell them what you proposed "
        "and why; do not say you have added anything."
    )


async def _propose_candidates(context: ToolContext, arguments: dict[str, Any]) -> str:
    rows = arguments.get("candidates") or []
    if not rows:
        return "No candidates given."

    drafts: list[changes.ChangeDraft] = []
    notes: list[str] = []
    for row in rows:
        brand = str(row.get("brand", "")).strip()
        model = str(row.get("model", "")).strip()
        if not model:
            continue
        parsed = identity.parse(brand, model)
        existing, reason, score = identity.find_match(
            context.conn, context.decision_id, identity=parsed
        )
        if existing is not None and reason in ("gtin", "mpn", "identity_key", "similarity"):
            notes.append(f"{brand} {model} is already on the list (matched by {reason})")
            continue
        drafts.append(
            changes.ChangeDraft(
                kind="add_candidate",
                payload={
                    "brand": brand,
                    "model": parsed.model or model,
                    "variant": str(row.get("variant", "")).strip() or parsed.variant,
                    "origin": "llm",
                    "status": "accepted",
                    "rationale": str(row.get("rationale", "")),
                },
                rationale=str(row.get("rationale", "")),
                certainty=0.8,
            )
        )
        if existing is not None and reason == "ask":
            # Close enough to be a duplicate, far enough to be a different model.
            # The merge proposal itself is raised when the candidate is applied,
            # since it needs both ids; this just warns before that happens.
            notes.append(
                f"{brand} {model} looks {score:.0%} like something already on the "
                "list — if they accept it, a merge will be queued to confirm."
            )

    if not drafts:
        return "Nothing new to propose. " + " ".join(notes)

    with context.conn:
        changes.propose(
            context.conn,
            context.decision_id,
            origin="assistant",
            summary=f"{len(drafts)} candidates to consider",
            drafts=drafts,
            turn_id=context.turn_id,
        )
    return _staged(len(drafts), "candidates") + (" " + " ".join(notes) if notes else "")


async def _research_candidate(context: ToolContext, arguments: dict[str, Any]) -> str:
    """Read a source about a candidate and stage what it says.

    Fetch first, search extract second. The fallback is not a nicety: several
    Swedish retailers and at least one manufacturer give an honest fetcher
    nothing, so without it those candidates simply have no specifications.
    """
    candidate_id = int(arguments.get("candidate_id", 0))
    url = str(arguments.get("url", "")).strip()
    if not url.startswith(("http://", "https://")):
        return "That is not an http(s) URL."
    if context.llm is None:
        return "No extraction model is configured, so I cannot read values off a page."

    page = await context.fetcher.fetch(url, role="spec")
    context.conn.commit()

    if page.ok:
        result = await enrich.enrich_from_page(
            context.conn,
            context.settings,
            context.llm,
            context.fetcher,
            did=context.decision_id,
            candidate_id=candidate_id,
            url=url,
            page=page,
        )
        origin = "the page"
    else:
        # The page refused or rendered nothing. Fall back to what the search
        # engine extracted — from *our* cache, never from anything the model
        # supplies, so an extract cannot be invented.
        cached = search.cached_result_for(context.conn, url)
        if cached is None:
            return (
                f"Could not read {url} — {page.note}. There is no search extract of it "
                "either; search for the page first, then try again."
            )
        result = await enrich.enrich_from_snippet(
            context.conn,
            context.settings,
            context.llm,
            context.fetcher,
            did=context.decision_id,
            candidate_id=candidate_id,
            url=url,
            title=cached.title,
            snippet=cached.snippet,
        )
        origin = f"a search extract ({page.note})"

    if not result.values:
        return f"Read {origin} and found nothing on the sheet. {result.note}"

    parts = [_staged(result.values, f"values from {origin}")]
    if result.unverified:
        parts.append(
            f"{result.unverified} of them quote text that is NOT in the source and are "
            "marked unverified — say so."
        )
    if result.unparsed:
        parts.append(f"{result.unparsed} could not be read as numbers and stay as text.")
    if result.proposed_attributes:
        parts.append(f"{result.proposed_attributes} new attributes are queued for the sheet.")
    return " ".join(parts)


async def _propose_criteria(context: ToolContext, arguments: dict[str, Any]) -> str:
    rows = arguments.get("criteria") or []
    drafts = [
        changes.ChangeDraft(
            kind="set_criterion",
            payload={
                "key": str(row["key"]),
                "label": str(row["label"]),
                "weight": int(row["weight"]),
                "attribute_key": str(row["key"]),
                "direction": str(row.get("direction", "higher_better")),
                "origin": "llm",
            },
            rationale=str(row.get("rationale", "")),
            certainty=0.7,
        )
        for row in rows
        if row.get("key") and row.get("label") is not None
    ]
    if not drafts:
        return "No criteria given."
    with context.conn:
        changes.propose(
            context.conn,
            context.decision_id,
            origin="assistant",
            summary=f"{len(drafts)} changes to what matters",
            drafts=drafts,
            turn_id=context.turn_id,
        )
    return _staged(len(drafts), "weight changes")


async def _propose_constraint(context: ToolContext, arguments: dict[str, Any]) -> str:
    with context.conn:
        changes.propose(
            context.conn,
            context.decision_id,
            origin="assistant",
            summary=f"A hard limit: {arguments.get('label')}",
            drafts=[
                changes.ChangeDraft(
                    kind="add_constraint",
                    payload={
                        "label": str(arguments["label"]),
                        "subject": str(arguments["subject"]),
                        "op": str(arguments["op"]),
                        "value_num": arguments.get("value_num"),
                        "value_text": arguments.get("value_text"),
                    },
                    rationale=str(arguments.get("rationale", "")),
                    certainty=0.8,
                )
            ],
            turn_id=context.turn_id,
        )
    return _staged(1, "constraint")


async def _propose_status(context: ToolContext, arguments: dict[str, Any]) -> str:
    with context.conn:
        changes.propose(
            context.conn,
            context.decision_id,
            origin="assistant",
            summary=str(arguments.get("rationale") or "A change to the shortlist"),
            drafts=[
                changes.ChangeDraft(
                    kind="set_candidate_status",
                    payload={
                        "candidate_id": int(arguments["candidate_id"]),
                        "status": str(arguments["status"]),
                        "reject_reason": str(arguments.get("rationale", "")),
                    },
                    rationale=str(arguments.get("rationale", "")),
                    certainty=0.8,
                )
            ],
            turn_id=context.turn_id,
        )
    return _staged(1, "change to the shortlist")
