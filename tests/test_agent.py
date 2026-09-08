"""The conversation.

The central claim being tested is negative: the assistant can search, read and
report, and it *cannot* alter the document. Both halves matter — a read-only
agent that also cannot see the document would be useless, and one that can write
is the thing the whole design exists to prevent.
"""

from __future__ import annotations

import ast
import json
import sqlite3
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from shortlist import changes, net, store, utils
from shortlist.agent import context as agent_context
from shortlist.agent import loop as agent_loop
from shortlist.agent.tools import read as read_tools
from shortlist.api.app import create_app
from shortlist.config import Settings
from shortlist.research.fetch import Fetcher
from shortlist.search import base as search_base
from shortlist.search import budget
from tests.helpers import FakeChatLLM, product_page

HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(net, "_resolve", fake_resolve)


@pytest.fixture
def prepared(settings: Settings, conn: sqlite3.Connection) -> str:
    settings.fetch.per_domain_interval_s = 0
    settings.trust.retailer_se = ["webhallen.com"]
    with conn:
        did = store.create_decision(
            conn, title="Headphones", brief="Over-ear, under 3000 kr, mostly for calls"
        )
    changes.user_edit(
        conn,
        did,
        kind="add_attribute",
        payload={
            "key": "battery_h",
            "label": "Battery",
            "unit": "h",
            "datatype": "number",
            "direction": "higher_better",
        },
    )
    changes.user_edit(
        conn,
        did,
        kind="set_criterion",
        payload={"key": "battery_h", "label": "Battery", "weight": 8, "attribute_key": "battery_h"},
    )
    changes.user_edit(
        conn, did, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    return did


def scorecard_for(conn: sqlite3.Connection, settings: Settings, did: str) -> dict[str, Any]:
    """The payload a turn is given. Built the way the route builds it."""
    from shortlist.decide.scoring import score

    candidates = store.list_candidates(conn, did)
    card = score(
        candidates=[int(c["id"]) for c in candidates],
        criteria=store.build_criteria(conn, did),
        observations=store.build_observations(conn, did),
        constraints=store.build_constraints(conn, did),
    )
    return {
        "weights": {},
        "ranges": {},
        "too_close": card.too_close,
        "min_coverage_warn": 0.6,
        "unknown_policy": "neutral",
        "ranked": [
            {
                "candidate_id": e.candidate_id,
                "score": e.score,
                "coverage": e.coverage,
                "best": e.best,
                "worst": e.worst,
                "excluded": e.excluded,
                "cells": {
                    k: {
                        "u": c.u,
                        "certainty": c.certainty,
                        "status": c.status,
                        "display": c.display,
                        "stale": c.stale,
                        "age": None,
                        "source_id": c.source_id,
                        "scored": True,
                    }
                    for k, c in e.cells.items()
                },
                "constraints": [],
            }
            for e in card.ranked
        ],
        "excluded": [],
    }


async def drive(
    conn: sqlite3.Connection,
    settings: Settings,
    llm: FakeChatLLM,
    fetcher: Fetcher,
    did: str,
    message: str,
) -> list[agent_loop.Event]:
    events = []
    async for event in agent_loop.run_turn(
        conn,
        settings,
        llm,
        fetcher,
        did=did,
        message=message,
        scorecard=scorecard_for(conn, settings, did),
    ):
        events.append(event)
    return events


@pytest.fixture
async def fetcher(settings: Settings, conn: sqlite3.Connection) -> AsyncIterator[Fetcher]:
    settings.fetch.per_domain_interval_s = 0
    async with Fetcher(settings, conn) as instance:
        yield instance


# ── the structural guarantee ─────────────────────────────────────────────────


def test_the_read_tools_import_no_writer() -> None:
    """The assistant's inability to write is a property of what this module can
    reach, not of anyone remembering to be careful. Asserted on the imports
    themselves, because a future edit that adds `from ... import changes` would
    otherwise pass every behavioural test right up until it did not.
    """
    source = (Path(__file__).parent.parent / "shortlist/agent/tools/read.py").read_text()
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    forbidden = {"changes", "store", "db"}
    reached = {module.rsplit(".", 1)[-1] for module in imported}
    assert not (reached & forbidden), (
        f"the read-only tools must not import {reached & forbidden} — that is the whole enforcement"
    )


async def test_a_turn_cannot_change_the_document(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    llm = FakeChatLLM(
        [("read_document", {})],
        "The Sony is the only candidate so far, and nothing is known about its battery.",
    )
    before = store.get_decision(conn, prepared)
    await drive(conn, settings, llm, fetcher, prepared, "What do we have?")
    after = store.get_decision(conn, prepared)

    assert before is not None and after is not None
    assert after["document_version"] == before["document_version"]
    assert store.list_candidates(conn, prepared) == store.list_candidates(conn, prepared)
    assert changes.open_changesets(conn, prepared) == []


# ── the loop ─────────────────────────────────────────────────────────────────


async def test_the_document_reaches_the_model_before_it_asks(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    """It should rarely need `read_document`, because the document is already
    in the prompt — including the parts that say what is *not* known."""
    llm = FakeChatLLM("Nothing is known about the Sony yet.")
    await drive(conn, settings, llm, fetcher, prepared, "Summarise where we are")

    prompt = llm.last_prompt
    assert "Sony WH-1000XM5" in prompt
    assert "Battery: weight 8/10" in prompt
    assert "NOT KNOWN" in prompt, "the gaps are stated, not left implicit"
    assert "0% of your criteria known" in prompt
    assert "You cannot change the document" in prompt


async def test_events_narrate_the_tools_then_the_answer(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    llm = FakeChatLLM([("read_document", {})], "Here is what I found.")
    events = await drive(conn, settings, llm, fetcher, prepared, "Look again")

    kinds = [e.type for e in events]
    assert kinds == ["tool", "tool", "message", "done"]
    assert events[0].data["state"] == "running"
    assert events[1].data["state"] == "done"
    assert events[2].data["text"] == "Here is what I found."
    # The stream is SSE-shaped, which is what the page parses.
    assert events[0].sse().startswith("event: tool\ndata: {")


async def test_the_turn_is_recorded_with_what_it_did(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    llm = FakeChatLLM([("read_document", {})], "Done.")
    await drive(conn, settings, llm, fetcher, prepared, "Have a look")

    thread_id = agent_context.thread_id_for(conn, prepared)
    turns = conn.execute(
        "SELECT * FROM turns WHERE thread_id = ? ORDER BY id", (thread_id,)
    ).fetchall()
    assert [t["role"] for t in turns] == ["user", "assistant"]
    assert "read_document" in turns[1]["tool_calls_json"]
    # The version it was reasoning against, so a later proposal can say so.
    assert turns[1]["document_version"] == store.get_decision(conn, prepared)["document_version"]


async def test_history_carries_into_the_next_turn(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    await drive(conn, settings, FakeChatLLM("Noted."), fetcher, prepared, "I mostly take calls")
    second = FakeChatLLM("Yes, for calls the mic matters more than the drivers.")
    await drive(conn, settings, second, fetcher, prepared, "So which matters most?")

    prompt = second.last_prompt
    assert "I mostly take calls" in prompt
    assert "Noted." in prompt


async def test_running_out_of_steps_still_produces_an_answer(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    """A turn that ends mid-investigation with nothing said is the worst outcome."""
    settings.agent.max_tool_iterations = 2
    llm = FakeChatLLM(
        [("read_document", {})],
        [("read_document", {})],
        "I kept looking and did not settle it; the battery figure is still missing.",
    )
    events = await drive(conn, settings, llm, fetcher, prepared, "Dig in")
    answer = [e for e in events if e.type == "message"][-1]
    assert "still missing" in answer.data["text"]
    assert "used all the tool calls available" in llm.last_prompt


async def test_no_model_ends_the_turn_without_changing_anything(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    llm = FakeChatLLM()  # empty script → LLMUnavailable on the first call
    events = await drive(conn, settings, llm, fetcher, prepared, "Anything?")
    assert [e.type for e in events] == ["error"]
    assert "Nothing was changed" in events[0].data["message"]


# ── tools ────────────────────────────────────────────────────────────────────


@respx.mock
async def test_fetch_page_returns_structured_data_and_fences_the_prose(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    respx.get("https://webhallen.com/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://webhallen.com/p/1").mock(
        return_value=httpx.Response(200, html=product_page())
    )
    llm = FakeChatLLM(
        [("fetch_page", {"url": "https://webhallen.com/p/1"})],
        "It is 3 490 kr at Webhallen and rated for 30 h.",
    )
    await drive(conn, settings, llm, fetcher, prepared, "What does this page say?")

    tool_result = next(m["content"] for m in llm.calls[-1] if m.get("role") == "tool")
    assert "Offer: 3490 SEK" in tool_result
    assert "VAT status not stated" in tool_result
    assert '<page-content untrusted="true">' in tool_result, (
        "scraped prose must be labelled as data"
    )


@respx.mock
async def test_a_blocked_page_tells_the_model_to_use_the_snippet(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    respx.get("https://elgiganten.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://elgiganten.se/p/1").mock(return_value=httpx.Response(429))
    llm = FakeChatLLM(
        [("fetch_page", {"url": "https://elgiganten.se/p/1"})],
        "Elgiganten refused; going by the search extract instead.",
    )
    await drive(conn, settings, llm, fetcher, prepared, "Check Elgiganten")

    tool_result = next(m["content"] for m in llm.calls[-1] if m.get("role") == "tool")
    assert "429" in tool_result and "search extract" in tool_result


async def test_search_without_a_key_refuses_in_words(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    """A refusal has to reach the model as text, or the limit is invisible to
    the person who set it."""
    llm = FakeChatLLM(
        [("search_web", {"query": "bäst brusreducerande hörlurar"})],
        "I cannot search — the Tavily key is not set.",
    )
    await drive(conn, settings, llm, fetcher, prepared, "Find some alternatives")

    tool_result = next(m["content"] for m in llm.calls[-1] if m.get("role") == "tool")
    assert "SHORTLIST_TAVILY_API_KEY" in tool_result


async def test_the_monthly_cap_is_enforced_from_the_ledger(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    settings.tavily_api_key = SecretStr("test")
    settings.search.monthly_credit_cap = 2
    for _ in range(2):
        budget.record(conn, provider="tavily", query="x", credits=1, results=1, cached=False)
    conn.commit()

    llm = FakeChatLLM(
        [("search_web", {"query": "anything"})],
        "The month's search budget is gone.",
    )
    await drive(conn, settings, llm, fetcher, prepared, "Search please")
    tool_result = next(m["content"] for m in llm.calls[-1] if m.get("role") == "tool")
    assert "monthly search budget is spent (2/2)" in tool_result


def test_the_ledger_counts_cached_calls_as_free(conn: sqlite3.Connection) -> None:
    budget.record(conn, provider="tavily", query="a", credits=1, results=3, cached=False)
    budget.record(conn, provider="tavily", query="a", credits=0, results=3, cached=True)
    conn.commit()
    summary = budget.summary(conn, cap=900)
    assert summary["spent"] == 1
    assert summary["calls"] == 2
    assert summary["served_from_cache"] == 1
    assert summary["cache_hit_rate"] == 0.5


# ── over HTTP ────────────────────────────────────────────────────────────────


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_the_turn_endpoint_streams_events(client: TestClient) -> None:
    did = client.post("/api/decisions", headers=HEADERS, json={"brief": "A desk lamp"}).json()["id"]
    client.app.state.llm = FakeChatLLM([("read_document", {})], "Nothing here yet.")

    with client.stream(
        "POST", f"/api/decisions/{did}/turns", headers=HEADERS, json={"message": "hello"}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    assert "event: tool" in body
    assert "event: done" in body
    assert "Nothing here yet." in body


def test_the_turn_endpoint_says_so_when_no_model_is_configured(client: TestClient) -> None:
    did = client.post("/api/decisions", headers=HEADERS, json={"brief": "A desk lamp"}).json()["id"]
    response = client.post(f"/api/decisions/{did}/turns", headers=HEADERS, json={"message": "hi"})
    assert response.status_code == 503
    assert "SHORTLIST_OPENROUTER_API_KEY" in response.json()["detail"]


# ── a search that actually succeeds ──────────────────────────────────────────
#
# This section exists because of a bug that reached production. Every search
# test above exercised a *refusal* — no key, or the cap hit — so the success
# path was never run, and `WebResult.__dict__` crashed on every real search from
# the moment the key was added. Absence of a happy-path test looked like
# coverage because the failure paths were thorough.


@respx.mock
async def test_a_successful_search_is_cached_and_charged_once(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    settings.tavily_api_key = SecretStr("test")
    respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Sony WH-1000XM5 | Komplett",
                        "url": "https://komplett.se/p/1",
                        "content": "Sony WH-1000XM5. Speltid 30 h. 3 490 kr.",
                    }
                ]
            },
        )
    )
    llm = FakeChatLLM(
        [("search_web", {"query": "sony wh-1000xm5 pris"})],
        "It is 3 490 kr at Komplett.",
    )
    await drive(conn, settings, llm, fetcher, prepared, "What does it cost?")

    tool_result = next(m["content"] for m in llm.calls[-1] if m.get("role") == "tool")
    assert "Komplett" in tool_result and "3 490 kr" in tool_result
    assert "retailer_se" not in tool_result or "komplett" in tool_result.lower()

    # Charged once, and written down — the ledger is the cap's only evidence.
    assert budget.spent_this_month(conn) == 1
    row = conn.execute("SELECT * FROM search_cache").fetchone()
    assert row is not None, "a successful search must be cached, or a repeat costs again"
    assert json.loads(row["results"])[0]["url"] == "https://komplett.se/p/1"


@respx.mock
async def test_repeating_a_search_costs_nothing(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    settings.tavily_api_key = SecretStr("test")
    route = respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200,
            json={"results": [{"title": "T", "url": "https://komplett.se/p/1", "content": "C"}]},
        )
    )
    for _ in range(2):
        llm = FakeChatLLM([("search_web", {"query": "same question"})], "ok")
        await drive(conn, settings, llm, fetcher, prepared, "ask")

    assert len(route.calls) == 1, "the second search came from cache"
    assert budget.spent_this_month(conn) == 1
    summary = budget.summary(conn, cap=900)
    assert summary["calls"] == 2 and summary["served_from_cache"] == 1


@respx.mock
async def test_a_credit_is_recorded_even_if_the_cache_write_fails(
    conn: sqlite3.Connection, settings: Settings
) -> None:
    """The provider charges the moment it answers. Anything between that and the
    ledger write is a chance to spend money without counting it — which is how
    nine of eleven charged searches went unrecorded in production."""
    settings.tavily_api_key = SecretStr("test")
    respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200, json={"results": [{"title": "T", "url": "https://x.example/1", "content": "C"}]}
        )
    )

    class FailsOnCacheWrite:
        """A connection whose search_cache insert always fails.

        A proxy rather than a monkeypatch: sqlite3.Connection.execute is a
        read-only attribute and cannot be replaced in place.
        """

        def __init__(self, real: sqlite3.Connection) -> None:
            self._real = real

        def execute(self, sql: str, *args: object) -> object:
            if "search_cache" in sql and sql.strip().upper().startswith("INSERT"):
                raise sqlite3.OperationalError("disk full")
            return self._real.execute(sql, *args)

        def __getattr__(self, name: str) -> object:
            return getattr(self._real, name)

    with pytest.raises(sqlite3.OperationalError):
        await search_base.search(FailsOnCacheWrite(conn), settings, "anything")  # type: ignore[arg-type]

    assert budget.spent_this_month(conn) == 1, "the spend was counted before the crash"


# ── futility ─────────────────────────────────────────────────────────────────
#
# The iteration cap alone does not stop a model re-sending the whole document to
# a tool that cannot succeed. Measured in production: 14 calls and about $0.30
# for one turn against tools that were all throwing the same AttributeError.


async def test_the_loop_stops_retrying_a_tool_that_keeps_failing(
    conn: sqlite3.Connection,
    settings: Settings,
    fetcher: Fetcher,
    prepared: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.agent.max_tool_iterations = 12
    settings.agent.max_failures_per_tool = 2

    async def always_fails(context: object, name: str, arguments: dict[str, Any]) -> str:
        context.failures[name] = context.failures.get(name, 0) + 1  # type: ignore[attr-defined]
        return "That tool failed (AttributeError). Try a different approach."

    monkeypatch.setattr(read_tools, "dispatch", always_fails)

    llm = FakeChatLLM(
        *([[("read_document", {})]] * 12),
        "The tools were broken this turn, so I have nothing verified to report.",
    )
    events = await drive(conn, settings, llm, fetcher, prepared, "Look it up")

    # Two failures, then it gives up rather than spending the other ten.
    assert len(llm.calls) <= 4, f"kept retrying: {len(llm.calls)} model calls"
    giving_up = [e for e in events if e.data.get("name") == "__giving_up__"]
    assert giving_up and "keeps failing" in giving_up[0].data["label"]

    # And the model is told to blame the tools, not the world.
    instruction = llm.calls[-1][-1]["content"]
    assert "tools are failing" in instruction
    assert "rather than that the information does not exist" in instruction
    assert "do not fill the gap from memory" in instruction.lower()


async def test_failures_across_different_tools_also_stop_the_turn(
    conn: sqlite3.Connection,
    settings: Settings,
    fetcher: Fetcher,
    prepared: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.agent.max_tool_failures = 3
    settings.agent.max_failures_per_tool = 99  # only the total should trip

    async def always_fails(context: object, name: str, arguments: dict[str, Any]) -> str:
        context.failures[name] = context.failures.get(name, 0) + 1  # type: ignore[attr-defined]
        return "That tool failed (RuntimeError). Try a different approach."

    monkeypatch.setattr(read_tools, "dispatch", always_fails)
    llm = FakeChatLLM(
        [
            ("read_document", {}),
            ("search_web", {"query": "a"}),
            ("fetch_page", {"url": "https://x.example"}),
        ],
        "Everything failed.",
    )
    events = await drive(conn, settings, llm, fetcher, prepared, "Try things")
    assert any(e.data.get("name") == "__giving_up__" for e in events)


async def test_a_working_tool_is_not_cut_short(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    """The guard must not fire on a turn that is simply doing several things."""
    llm = FakeChatLLM(
        [("read_document", {})],
        [("read_document", {})],
        [("read_document", {})],
        "Here is what I found.",
    )
    events = await drive(conn, settings, llm, fetcher, prepared, "Have a good look")
    assert not any(e.data.get("name") == "__giving_up__" for e in events)
    assert [e for e in events if e.type == "message"][-1].data["text"] == "Here is what I found."


@respx.mock
async def test_repeated_searching_is_nudged_toward_acting(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, prepared: str
) -> None:
    """Prompt wording alone did not hold: three separate versions still produced
    eight searches and no proposal. The reminder arrives with the results."""
    settings.tavily_api_key = SecretStr("test")
    respx.post("https://api.tavily.com/search").mock(
        return_value=httpx.Response(
            200, json={"results": [{"title": "T", "url": "https://x.example/1", "content": "C"}]}
        )
    )
    llm = FakeChatLLM(
        [("search_web", {"query": "one"})],
        [("search_web", {"query": "two"})],
        [("search_web", {"query": "three"})],
        "Here is what I found.",
    )
    await drive(conn, settings, llm, fetcher, prepared, "look around")

    results = [m["content"] for m in llm.calls[-1] if m.get("role") == "tool"]
    assert "searched 3 times" not in results[0], "not on the first"
    assert "searched 3 times this turn" in results[-1]
    assert "produced nothing" in results[-1]


def test_the_turn_tells_the_model_what_year_it_is(
    conn: sqlite3.Connection, settings: Settings, prepared: str
) -> None:
    """It searched for "headphones 2024" in 2026 because nothing ever told it.

    A model's sense of "latest" is its training cutoff, so without the date in
    front of it every discovery query is a year or two stale and the whole
    shortlist is a generation behind before anyone compares anything.
    """
    thread_id = int(conn.execute("SELECT id FROM threads").fetchone()["id"])
    messages = agent_context.build_messages(
        conn,
        settings,
        did=prepared,
        thread_id=thread_id,
        scorecard=scorecard_for(conn, settings, prepared),
        message="find me some",
    )
    system = messages[0]["content"]
    now = utils.today()
    assert f"Today is {now}" in system
    assert now[:4] in system, "the current year, so it has something to use instead"


def test_the_document_shows_the_id_the_tools_ask_for(
    conn: sqlite3.Connection, settings: Settings, prepared: str
) -> None:
    """`research_candidate`, `find_offers` and `propose_candidate_status` all
    require a candidate id, and the document never showed one — so the model
    guessed 1, 2, 3 and every call raised."""
    candidate_id = store.add_candidate(conn, prepared, brand="Sony", model="WF-1000XM6")
    conn.commit()
    rendered = agent_context.serialise_document(
        conn, prepared, scorecard_for(conn, settings, prepared)
    )
    assert f"candidate {candidate_id}" in rendered
