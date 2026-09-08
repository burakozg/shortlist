"""The tools that only read.

This module **imports no writer**. Not `store`'s setters, not `changes`, not
anything that touches the document. That is the enforcement: the assistant's
inability to alter the shortlist is a property of what is reachable from here,
not of anyone remembering to be careful.

Every tool returns a string, because that is what goes back to the model, and
because a string can carry a refusal — "the monthly budget is spent" — as
naturally as it carries a result. A tool that raised would take the turn down
with it; a tool that says why it did nothing lets the model relay that.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

from ...config import Settings
from ...decide import staleness
from ...llm.base import StructuredLLM
from ...logging_setup import get_logger
from ...research import extract, trust
from ...research.fetch import Fetcher
from ...search import base as search

log = get_logger(__name__)

#: How much of a fetched page goes back to the model. Enough to hold a spec
#: table, short enough that three fetches in one turn do not fill the context.
PAGE_EXCERPT_CHARS = 6000


@dataclass(slots=True)
class ToolContext:
    """Everything the tools are allowed to touch. Note what is absent."""

    conn: sqlite3.Connection
    settings: Settings
    fetcher: Fetcher
    decision_id: str
    turn_id: int
    document: str
    #: What the person actually typed this turn. Only used to tell a URL they
    #: pasted from one the model wrote from memory — both arrive at the tools
    #: as a plain string, and only one of them is worth fetching.
    message: str = ""
    #: The structured-output model, for tools that read a source and extract
    #: against the sheet. Not a writer: extraction produces proposals.
    llm: StructuredLLM | None = None
    #: Credits spent so far in this turn, enforced before every search.
    credits_spent: int = 0
    #: Whether a web search has actually run this turn. Candidate discovery
    #: checks it: a shortlist proposed from memory is a shortlist of the
    #: previous generation, and everything downstream treats it as current.
    searched: bool = False
    #: How many searches have run this turn, for the nudge in `_search_web`.
    searches_this_turn: int = 0
    #: tool name -> how many times it has thrown this turn. The loop watches
    #: this: an iteration cap alone does not stop a model re-sending the whole
    #: document to a tool that is broken, which cost about $0.30 the first time
    #: it happened in production.
    failures: dict[str, int] = field(default_factory=dict)


#: The JSON schemas the model sees. Descriptions are prompt text and are worth
#: writing as carefully as the system prompt: this is where the model learns
#: that reading the document is free and searching is not.
DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": (
                "Re-read the shortlist as it stands. Free, and always current. "
                "You were given it at the start of this turn, so you only need "
                "this if you have done something that might have changed it."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web. Costs one credit from a small monthly budget, so "
                "search when the document cannot answer the question, not before. "
                "Results are Swedish-weighted. Returns titles, URLs and extracts — "
                "the extract is often enough on its own, and for the several "
                "Swedish retailers that refuse to be fetched it is all there is."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The search phrase. Swedish for availability and price, "
                            "English for specifications and reviews."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Read one web page. Free — pages are cached — but it fails often "
                "and that is normal: elgiganten.se answers 429, netonnet.se and "
                "inet.se answer 403, and several Swedish sites including sony.se "
                "build their pages in the browser so there is nothing to read. "
                "When it comes back blocked, use the search extract instead and "
                "say so. Do not retry the same page."
            ),
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "The full https:// URL"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "price_history",
            "description": (
                "What a candidate has cost, over time, from what has been recorded. "
                "Free. Use it before calling a price good or bad — a discount is "
                "only a discount against what it usually is."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "integer"},
                },
                "required": ["candidate_id"],
            },
        },
    },
]


async def dispatch(context: ToolContext, name: str, arguments: dict[str, Any]) -> str:
    """Run one tool. Returns what the model is told, refusals included."""
    handler = {
        "read_document": _read_document,
        "search_web": _search_web,
        "fetch_page": _fetch_page,
        "price_history": _price_history,
    }.get(name)
    if handler is None:
        return f"There is no tool called {name!r}."
    try:
        return await handler(context, arguments)
    except Exception as exc:
        context.failures[name] = context.failures.get(name, 0) + 1
        log.warning(
            "tool.failed",
            tool=name,
            error=type(exc).__name__,
            times=context.failures[name],
            exc_info=True,
        )
        return f"That tool failed ({type(exc).__name__}). Try a different approach."


async def _read_document(context: ToolContext, _arguments: dict[str, Any]) -> str:
    return context.document


async def _search_web(context: ToolContext, arguments: dict[str, Any]) -> str:
    query = str(arguments.get("query", "")).strip()
    if not query:
        return "No query given."
    outcome = await search.search(
        context.conn,
        context.settings,
        query,
        decision_id=context.decision_id,
        turn_id=context.turn_id,
        turn_spent=context.credits_spent,
    )
    context.credits_spent += outcome.credits
    context.conn.commit()
    if outcome.refusal:
        return f"Search did not run: {outcome.refusal}"
    context.searched = True
    if not outcome.results:
        return f"No results for {query!r}."

    context.searches_this_turn += 1
    lines = [
        f"{len(outcome.results)} results for {query!r}" + (" (cached)" if outcome.cached else "")
    ]
    if context.searches_this_turn >= 3:
        # Steering by prompt alone did not hold: three separate wordings still
        # produced eight searches and no proposal. A reminder delivered at the
        # moment of the behaviour works where an instruction at the top of the
        # turn does not.
        lines.insert(
            0,
            f"[You have searched {context.searches_this_turn} times this turn. Stop "
            "searching and act on what you have — propose the candidates, or answer. "
            "Research that ends in a paragraph has produced nothing.]",
        )
    for result in outcome.results:
        tier = trust.tier_of(result.url, context.settings.trust)
        note = "" if trust.is_fetchable(result.url, context.settings.trust) else " [not fetchable]"
        lines.append(f"\n- {result.title}\n  {result.url}  ({tier}){note}\n  {result.snippet}")
    return "\n".join(lines)


async def _fetch_page(context: ToolContext, arguments: dict[str, Any]) -> str:
    url = str(arguments.get("url", "")).strip()
    if not url.startswith(("http://", "https://")):
        return "That is not an http(s) URL."
    result = await context.fetcher.fetch(url, role="spec")
    context.conn.commit()
    if result.blocked:
        return f"Could not read {url} — {result.note}. Use the search extract instead."

    parts = [f"{url} ({'cached' if result.from_cache else 'fetched'}, {result.fetched_at})"]
    product = extract.find_product(result.jsonld)
    if product:
        # Structured data first: it is the part that is not a guess.
        identity = extract.identity_of(product)
        parts.append(f"Structured product data: {identity}")
        for offer in extract.offers_of(product):
            span = (
                f"{offer.low:.0f}"
                if offer.low == offer.high
                else f"{offer.low:.0f}–{offer.high:.0f}"
            )
            parts.append(
                f"Offer: {span} {offer.currency}, availability {offer.availability}, "
                f"seller {offer.seller}. VAT status not stated."
            )
    excerpt = result.text[:PAGE_EXCERPT_CHARS]
    if len(result.text) > PAGE_EXCERPT_CHARS:
        excerpt += f"\n… (truncated from {len(result.text):,} characters)"
    # Fenced and labelled: everything inside is a third party talking, and the
    # system prompt has already said what that means.
    parts.append(f'\n<page-content untrusted="true">\n{excerpt}\n</page-content>')
    return "\n".join(parts)


async def _price_history(context: ToolContext, arguments: dict[str, Any]) -> str:
    candidate_id = arguments.get("candidate_id")
    rows = context.conn.execute(
        "SELECT * FROM price_history WHERE candidate_id = ? ORDER BY observed_at DESC LIMIT 30",
        (candidate_id,),
    ).fetchall()
    if not rows:
        return "No prices have been recorded for that candidate yet."
    lines = []
    for row in rows:
        span = (
            f"{row['price_min']:.0f}"
            if row["price_min"] == row["price_max"]
            else f"{row['price_min']:.0f}–{row['price_max']:.0f}"
        )
        lines.append(
            f"- {span} {row['currency']} at {row['retailer'] or row['domain']}, "
            f"{staleness.humanize(row['observed_at'])} "
            f"(via {row['method']}, availability {row['availability'] or 'unknown'})"
        )
    return "\n".join(lines)
