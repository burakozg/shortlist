"""One turn of the conversation.

The loop is deliberately not token-streamed. What a research turn actually does
for twenty seconds is search and read pages, and *"searching Swedish retailers
for the XM5"* then *"read komplett.se"* is more informative than watching words
appear. Events are streamed instead; token streaming can be added later without
changing anything else here.

Two limits, both of which end the turn gracefully rather than by failing:

* `agent.max_tool_iterations` — a model that keeps calling tools is told to
  answer with what it has. A loop that could run forever on someone else's
  budget is not a loop worth having.
* `search.max_credits_per_turn` — enforced inside the search tool, which returns
  the refusal as text so the model relays it.

Every turn is written to `turns`, including the tool calls, so the thread can be
replayed and so a changeset can point at the turn that proposed it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .. import store
from ..config import Settings
from ..llm.base import ChatLLM, LLMUnavailable, StructuredLLM
from ..logging_setup import get_logger
from ..research.fetch import Fetcher
from ..utils import iso_now
from . import context as context_module
from .tools import read as read_tools
from .tools import stage as stage_tools

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Event:
    """One thing worth telling the page about, mid-turn."""

    type: str  # tool | message | error | done
    data: dict[str, Any]

    def sse(self) -> str:
        return f"event: {self.type}\ndata: {json.dumps(self.data)}\n\n"


#: Shown in the thread while a tool runs. Written here rather than in the tool
#: so the wording stays consistent and the tools stay about their own job.
TOOL_LABELS = {
    "read_document": "re-reading the shortlist",
    "search_web": "searching",
    "fetch_page": "reading",
    "price_history": "checking price history",
    "propose_candidates": "proposing candidates",
    "research_candidate": "researching",
    "propose_criteria": "proposing weights",
    "propose_constraint": "proposing a limit",
    "propose_candidate_status": "proposing a shortlist change",
}


#: Which module owns which tool. The split is the enforcement, not a filing
#: convention: `read` cannot reach a writer at all, and `stage` can reach only
#: the changeset builder.
def _dispatcher(name: str) -> Any:
    if any(d["function"]["name"] == name for d in stage_tools.DEFINITIONS):
        return stage_tools.dispatch
    return read_tools.dispatch


def _tool_definitions() -> list[dict[str, Any]]:
    return read_tools.DEFINITIONS + stage_tools.DEFINITIONS


def _label(name: str, arguments: dict[str, Any]) -> str:
    detail = arguments.get("query") or arguments.get("url") or ""
    base = TOOL_LABELS.get(name, name)
    return f"{base} {detail}".strip()


def _record_turn(
    conn: sqlite3.Connection,
    thread_id: int,
    *,
    role: str,
    content: str,
    document_version: int,
    tool_calls: list[dict[str, Any]] | None = None,
    credits: int = 0,
) -> int:
    cursor = conn.execute(
        "INSERT INTO turns (thread_id, role, content, tool_calls_json, document_version, "
        "credits_spent, created_at) VALUES (?,?,?,?,?,?,?)",
        (
            thread_id,
            role,
            content,
            json.dumps(tool_calls or []),
            document_version,
            credits,
            iso_now(),
        ),
    )
    return int(cursor.lastrowid or 0)


async def run_turn(
    conn: sqlite3.Connection,
    settings: Settings,
    llm: ChatLLM,
    fetcher: Fetcher,
    *,
    did: str,
    message: str,
    scorecard: dict[str, Any],
    extractor: StructuredLLM | None = None,
) -> AsyncIterator[Event]:
    """Drive one exchange, yielding events as it goes."""
    decision = store.get_decision(conn, did)
    if decision is None:  # pragma: no cover — the route checks first
        yield Event("error", {"message": "no such decision"})
        return
    version = int(decision["document_version"])
    thread_id = context_module.thread_id_for(conn, did)

    with conn:
        user_turn_id = _record_turn(
            conn, thread_id, role="user", content=message, document_version=version
        )

    messages = context_module.build_messages(
        conn,
        settings,
        did=did,
        thread_id=thread_id,
        scorecard=scorecard,
        message=message,
    )
    tool_context = read_tools.ToolContext(
        conn=conn,
        settings=settings,
        fetcher=fetcher,
        decision_id=did,
        turn_id=user_turn_id,
        document=context_module.serialise_document(conn, did, scorecard),
        message=message,
        llm=extractor,
    )

    answer = ""
    used_tools: list[dict[str, Any]] = []
    for _iteration in range(settings.agent.max_tool_iterations):
        try:
            reply, _meta = await llm.complete_with_tools(
                chain="chat", messages=messages, tools=_tool_definitions()
            )
        except LLMUnavailable as exc:
            log.warning("turn.llm_unavailable", decision_id=did, error=str(exc))
            yield Event(
                "error",
                {"message": "No model is reachable right now. Nothing was changed."},
            )
            return

        if not reply.tool_calls:
            answer = reply.content
            break

        # The assistant's own turn has to go back in the transcript before the
        # tool results, or the provider rejects a tool message with nothing to
        # attach to.
        messages.append(
            {
                "role": "assistant",
                "content": reply.content or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                    for call in reply.tool_calls
                ],
            }
        )
        if reply.content:
            yield Event("message", {"text": reply.content, "partial": True})

        for call in reply.tool_calls:
            label = _label(call.name, call.arguments)
            yield Event("tool", {"name": call.name, "label": label, "state": "running"})
            result = await _dispatcher(call.name)(tool_context, call.name, call.arguments)
            used_tools.append({"name": call.name, "arguments": call.arguments})
            yield Event(
                "tool",
                {
                    "name": call.name,
                    "label": label,
                    "state": "done",
                    "credits": tool_context.credits_spent,
                },
            )
            if result.startswith("Staged "):
                # The page reloads on this: proposals appear as cards, and the
                # table stays exactly as it was, which is the point.
                yield Event("staged", {"summary": result.split(".")[0]})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        # Futility, as distinct from the iteration cap. A model handed a broken
        # tool will keep trying it, and every retry re-sends the whole document
        # — measured at 14 calls and roughly $0.30 for one turn against a tool
        # that could not have succeeded. Stop, and say why, rather than spend
        # the rest of the budget proving it.
        worst = max(tool_context.failures.values(), default=0)
        total = sum(tool_context.failures.values())
        if (
            total >= settings.agent.max_tool_failures
            or worst >= settings.agent.max_failures_per_tool
        ):
            broken = sorted(tool_context.failures, key=lambda k: -tool_context.failures[k])
            log.warning(
                "turn.tools_failing",
                decision_id=did,
                failures=dict(tool_context.failures),
                iterations=_iteration + 1,
            )
            yield Event(
                "tool",
                {
                    "name": "__giving_up__",
                    "label": f"stopped retrying — {', '.join(broken)} keeps failing",
                    "state": "done",
                    "credits": tool_context.credits_spent,
                },
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Stop. These tools are failing repeatedly this turn: "
                        f"{', '.join(broken)}. Do not call them again. Answer now with "
                        "what you already have, say plainly that the tools were broken "
                        "rather than that the information does not exist, and do not "
                        "fill the gap from memory."
                    ),
                }
            )
            try:
                reply, _meta = await llm.complete_with_tools(
                    chain="chat", messages=messages, tools=[]
                )
                answer = reply.content
            except LLMUnavailable:
                answer = (
                    "Several tools failed this turn and I could not summarise. Nothing was changed."
                )
            break
    else:
        # Ran out of iterations. Ask for an answer rather than truncating: a turn
        # that ends mid-investigation with nothing said is the worst outcome.
        messages.append(
            {
                "role": "user",
                "content": (
                    "You have used all the tool calls available this turn. "
                    "Answer with what you have, and say what is still unresolved."
                ),
            }
        )
        try:
            reply, _meta = await llm.complete_with_tools(chain="chat", messages=messages, tools=[])
            answer = reply.content
        except LLMUnavailable:
            answer = "I ran out of steps this turn and could not summarise. Ask me again."

    with conn:
        _record_turn(
            conn,
            thread_id,
            role="assistant",
            content=answer,
            document_version=version,
            tool_calls=used_tools,
            credits=tool_context.credits_spent,
        )

    log.info(
        "turn.done",
        decision_id=did,
        tools=len(used_tools),
        credits=tool_context.credits_spent,
        document_version=version,
    )
    yield Event("message", {"text": answer, "partial": False})
    yield Event(
        "done",
        {
            "credits": tool_context.credits_spent,
            "tools": len(used_tools),
            "document_version": version,
        },
    )
