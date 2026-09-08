"""The staging tools, and the search-extract path they depend on.

Two claims under test. That a proposal is still only a proposal — the tools end
in `changes.propose` and nothing else. And that a value can reach the table from
a search extract when the page itself refuses, which is not a nicety: it is the
only route for most of the Swedish retail web.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from shortlist import changes, net, store
from shortlist.agent.tools import read as read_tools
from shortlist.agent.tools import stage
from shortlist.config import Settings
from shortlist.llm.models import ExtractedValue, Extraction
from shortlist.research import identity
from shortlist.research.fetch import Fetcher
from shortlist.search import base as search
from tests.helpers import FakeLLM, product_page


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(net, "_resolve", fake_resolve)


@pytest.fixture
async def fetcher(settings: Settings, conn: sqlite3.Connection) -> AsyncIterator[Fetcher]:
    settings.fetch.per_domain_interval_s = 0
    settings.trust.retailer_se = ["elgiganten.se", "komplett.se"]
    async with Fetcher(settings, conn) as instance:
        yield instance


@pytest.fixture
def decision(conn: sqlite3.Connection) -> str:
    with conn:
        did = store.create_decision(conn, title="Headphones", brief="under 3000 kr")
        # A real turn: changesets carry a foreign key to it, and a fabricated id
        # would pass here while failing in production.
        thread = conn.execute("SELECT id FROM threads WHERE decision_id = ?", (did,)).fetchone()
        conn.execute(
            "INSERT INTO turns (id, thread_id, role, content, document_version, created_at) "
            "VALUES (1, ?, 'user', 'go', 0, '2026-09-06T10:00:00+00:00')",
            (thread["id"],),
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
    return did


def context(
    conn: sqlite3.Connection,
    settings: Settings,
    fetcher: Fetcher,
    did: str,
    llm: Any = None,
    message: str = "",
) -> read_tools.ToolContext:
    return read_tools.ToolContext(
        conn=conn,
        settings=settings,
        fetcher=fetcher,
        decision_id=did,
        turn_id=1,
        document="(the document)",
        message=message,
        llm=llm,
    )


# ── proposing is not writing ─────────────────────────────────────────────────


async def test_proposed_candidates_do_not_join_the_shortlist(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    reply = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "propose_candidates",
        {
            "candidates": [
                {"brand": "Sony", "model": "WH-1000XM5", "rationale": "best mic for calls"},
                {"brand": "Bose", "model": "QuietComfort Ultra", "rationale": "quieter"},
            ]
        },
    )
    assert reply.startswith("Staged 2 candidates")
    assert "do not say you have added anything" in reply, (
        "the tool tells the model how to report itself"
    )
    assert store.list_candidates(conn, decision) == []

    card = changes.open_changesets(conn, decision)[0]
    assert card["origin"] == "assistant"
    assert card["changes"][0]["rationale"] == "best mic for calls"


async def test_a_candidate_already_on_the_list_is_not_proposed_twice(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    reply = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "propose_candidates",
        {
            "candidates": [
                {"brand": "Sony", "model": "WH-1000XM5 Trådlösa hörlurar", "rationale": "again"}
            ]
        },
    )
    assert "already on the list" in reply
    assert changes.open_changesets(conn, decision) == []


async def test_there_is_no_tool_for_typing_a_specification() -> None:
    """The model points at a source; the extractor reads it. A tool that took
    values directly would make the quote check meaningless — there would be
    nothing to check them against."""
    names = {d["function"]["name"] for d in stage.DEFINITIONS}
    assert "set_spec_value" not in names
    assert "research_candidate" in names


# ── identity ─────────────────────────────────────────────────────────────────


def test_retailer_noise_is_stripped_and_variants_split_out() -> None:
    parsed = identity.parse("Sony", "Sony WH-1000XM5 Trådlösa hörlurar Svart | Elgiganten")
    assert parsed.model == "WH-1000XM5"
    assert parsed.variant.lower() == "svart"
    assert parsed.key == "sony/wh-1000xm5"


def test_the_same_product_named_two_ways_reaches_one_key() -> None:
    a = identity.parse("Sony", "Sony WH-1000XM5 Trådlösa hörlurar")
    b = identity.parse("Sony", "WH-1000XM5 – Svart")
    assert a.key == b.key


def test_a_near_miss_asks_instead_of_merging(conn: sqlite3.Connection, decision: str) -> None:
    """Merging 'Pro' into 'Pro Max' on a string ratio destroys the comparison
    and is invisible afterwards, so the uncertain band raises a proposal."""
    changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Apple", "model": "AirPods Pro"}
    )
    changes.user_edit(
        conn,
        decision,
        kind="add_candidate",
        payload={"brand": "Apple", "model": "AirPods Pro Max"},
    )
    live = store.list_candidates(conn, decision)
    assert len(live) == 2, "neither was silently folded into the other"
    proposals = conn.execute("SELECT * FROM merge_proposals WHERE status = 'pending'").fetchall()
    assert len(proposals) == 1
    assert 0.8 <= proposals[0]["similarity"] < 1.0


def test_merging_fills_gaps_without_overwriting(conn: sqlite3.Connection, decision: str) -> None:
    changes.user_edit(conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "A"})
    changes.user_edit(conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "B"})
    keep, drop = (int(c["id"]) for c in store.list_candidates(conn, decision))
    changes.user_edit(
        conn,
        decision,
        kind="set_spec_value",
        payload={"candidate_id": keep, "attribute_key": "battery_h", "raw_text": "30 h"},
    )
    changes.user_edit(
        conn,
        decision,
        kind="set_spec_value",
        payload={"candidate_id": drop, "attribute_key": "battery_h", "raw_text": "99 h"},
    )
    with conn:
        identity.merge(conn, keep, drop)

    row = conn.execute(
        "SELECT value_num FROM spec_values WHERE candidate_id = ?", (keep,)
    ).fetchone()
    assert row["value_num"] == 30.0, "the survivor's own researched value stands"
    assert [c["id"] for c in store.list_candidates(conn, decision)] == [keep]


# ── research_candidate, and the extract fallback ─────────────────────────────


def extraction() -> Extraction:
    return Extraction(
        values=[
            ExtractedValue(key="battery_h", status="known", raw_text="30 h", value=30, unit="h")
        ],
        brand="Sony",
        model_name="WH-1000XM5",
    )


@respx.mock
async def test_research_candidate_reads_the_page_when_it_can(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    respx.get("https://komplett.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://komplett.se/p/1").mock(return_value=httpx.Response(200, html=product_page()))
    changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    cid = int(store.list_candidates(conn, decision)[0]["id"])

    reply = await stage.dispatch(
        context(
            conn,
            settings,
            fetcher,
            decision,
            llm=FakeLLM(extraction()),
            message="read https://komplett.se/p/1",
        ),
        "research_candidate",
        {"candidate_id": cid, "url": "https://komplett.se/p/1"},
    )
    assert "Staged 1 values from the page" in reply
    card = changes.open_changesets(conn, decision)[0]
    assert card["changes"][0]["certainty"] > settings.decide.certainty_snippet, (
        "a page we read ourselves outranks an extract"
    )


@respx.mock
async def test_a_blocked_page_falls_back_to_our_own_search_extract(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """The measured reality: elgiganten.se answers 429, so the extract is the
    only evidence there is."""
    respx.get("https://elgiganten.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://elgiganten.se/p/1").mock(return_value=httpx.Response(429))
    changes.user_edit(
        conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "WH-1000XM5"}
    )
    cid = int(store.list_candidates(conn, decision)[0]["id"])

    # A search we ran earlier in the conversation, cached the way the real one is.
    conn.execute(
        "INSERT INTO search_cache (query_hash, provider, query, results, fetched_at) "
        "VALUES ('h', 'tavily', 'sony wh-1000xm5 pris', ?, '2026-09-06T10:00:00+00:00')",
        (
            '[{"title": "Sony WH-1000XM5 | Elgiganten", '
            '"url": "https://elgiganten.se/p/1", '
            '"snippet": "Sony WH-1000XM5 tr\\u00e5dl\\u00f6sa h\\u00f6rlurar. '
            'Speltid 30 h med brusreducering. 2 990 kr."}]',
        ),
    )
    conn.commit()

    reply = await stage.dispatch(
        context(conn, settings, fetcher, decision, llm=FakeLLM(extraction())),
        "research_candidate",
        {"candidate_id": cid, "url": "https://elgiganten.se/p/1"},
    )
    assert "search extract" in reply and "429" in reply

    card = changes.open_changesets(conn, decision)[0]
    change = card["changes"][0]
    assert change["certainty"] <= settings.decide.certainty_snippet, (
        "a fragment someone else chose is worth less than a page"
    )
    # And the source says what it is, so the cell can show it.
    source = conn.execute("SELECT * FROM sources WHERE id = ?", (change["source_id"],)).fetchone()
    assert source["role"] == "search_result"
    assert source["fetched_at"] is None, "nothing was fetched, and the row says so"
    assert "not fetched" in source["note"]


@respx.mock
async def test_no_extract_and_no_page_says_so_rather_than_guessing(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    respx.get("https://elgiganten.se/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nAllow: /")
    )
    respx.get("https://elgiganten.se/p/2").mock(return_value=httpx.Response(429))
    changes.user_edit(conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": "X"})
    cid = int(store.list_candidates(conn, decision)[0]["id"])

    reply = await stage.dispatch(
        context(
            conn,
            settings,
            fetcher,
            decision,
            llm=FakeLLM(extraction()),
            message="read https://elgiganten.se/p/2",
        ),
        "research_candidate",
        {"candidate_id": cid, "url": "https://elgiganten.se/p/2"},
    )
    assert "no search extract of it" in reply
    assert changes.open_changesets(conn, decision) == []


def test_the_extract_must_be_one_we_recorded(conn: sqlite3.Connection) -> None:
    """The fallback reads from our own search cache, never from anything the
    model supplies — otherwise "the extract says 40 hours" is something it can
    simply assert, and the quote check compares a claim against itself."""
    conn.execute(
        "INSERT INTO search_cache (query_hash, provider, query, results, fetched_at) "
        "VALUES ('h', 'tavily', 'q', ?, '2026-09-06T10:00:00+00:00')",
        ('[{"title": "T", "url": "https://a.example/p", "snippet": "S"}]',),
    )
    conn.commit()
    assert search.cached_result_for(conn, "https://a.example/p") is not None
    # Trailing slashes are the same page; a URL nobody searched for is not.
    assert search.cached_result_for(conn, "https://a.example/p/") is not None
    assert search.cached_result_for(conn, "https://b.example/p") is None


def test_consecutive_generations_are_never_merged_silently(
    conn: sqlite3.Connection, decision: str
) -> None:
    """The most dangerous pair there is: WH-1000XM4 and WH-1000XM5 score 93%
    similar and are different products. A shortlist that folded one into the
    other would show one's price against the other's battery."""
    for model in ("WH-1000XM4", "WH-1000XM5"):
        changes.user_edit(
            conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": model}
        )
    assert len(store.list_candidates(conn, decision)) == 2

    proposal = conn.execute("SELECT * FROM merge_proposals").fetchone()
    assert proposal is not None, "it should still ask"
    assert "differ only in a number" in proposal["reason"], (
        "the reason names the thing that matters"
    )


def test_a_punctuation_variant_also_only_asks(conn: sqlite3.Connection, decision: str) -> None:
    """97% similar and genuinely the same product — but there is no threshold
    that admits this and rejects the 93% one, so it asks too."""
    for model in ("WH-1000XM5", "WH1000XM5"):
        changes.user_edit(
            conn, decision, kind="add_candidate", payload={"brand": "Sony", "model": model}
        )
    proposal = conn.execute("SELECT * FROM merge_proposals").fetchone()
    assert proposal is not None
    assert proposal["similarity"] > 0.9


def test_unrelated_products_are_not_asked_about(conn: sqlite3.Connection, decision: str) -> None:
    for brand, model in (("Sony", "WH-1000XM5"), ("Sennheiser", "Momentum 4")):
        changes.user_edit(
            conn, decision, kind="add_candidate", payload={"brand": brand, "model": model}
        )
    assert conn.execute("SELECT COUNT(*) FROM merge_proposals").fetchone()[0] == 0


# ── discovery searches rather than remembers ─────────────────────────────────


async def test_discovering_candidates_without_searching_is_refused(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """A shortlist from memory is a shortlist of the previous generation, and
    everything downstream then researches, prices and ranks it as current."""
    reply = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "propose_candidates",
        {
            "candidates": [
                {"model": "Sony WH-1000XM4", "rationale": "a"},
                {"model": "Bose QC45", "rationale": "b"},
                {"model": "Jabra Elite 85h", "rationale": "c"},
            ]
        },
    )
    assert "without having searched" in reply
    assert "skew a generation old" in reply
    assert changes.open_changesets(conn, decision) == [], "nothing was staged"


async def test_naming_one_or_two_yourself_still_works(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """ "Add the XM5" must not require a search — the person already knows."""
    reply = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "propose_candidates",
        {"candidates": [{"brand": "Sony", "model": "WH-1000XM5", "rationale": "you asked"}]},
    )
    assert reply.startswith("Staged 1 candidates")


async def test_after_a_search_discovery_is_allowed(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    ctx = context(conn, settings, fetcher, decision)
    ctx.searched = True  # what _search_web sets once results come back
    reply = await stage.dispatch(
        ctx,
        "propose_candidates",
        {
            "candidates": [
                {"model": "A", "rationale": "a"},
                {"model": "B", "rationale": "b"},
                {"model": "C", "rationale": "c"},
            ]
        },
    )
    assert reply.startswith("Staged 3 candidates")


async def test_a_wrong_candidate_id_answers_with_the_right_ones(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """It guessed 1, 2, 3 because nothing ever showed it an id.

    Three ValueErrors tripped the futility guard and the turn ended with six
    pages read and nothing filed. A tool that names the valid ids turns that
    into a retry.
    """
    candidate_id = store.add_candidate(conn, decision, brand="Sony", model="WF-1000XM6")
    conn.commit()

    answer = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "research_candidate",
        {"candidate_id": 999, "url": "https://x.example/a"},
    )
    assert "There is no candidate 999" in answer
    assert f"{candidate_id} = Sony WF-1000XM6" in answer, "it must be able to retry"


async def test_the_missing_spec_tool_explains_itself(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """It said "I've staged the update" having called nothing.

    There is deliberately no tool for typing a value — every one has to be a
    quote checked against its page. Discovered as a bare "no such tool", that
    reads as a glitch and the model claims the write happened anyway. Named, it
    is a rule with a route around it.
    """
    answer = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "set_spec_value",
        {"candidate_id": 1, "key": "mic_quality", "value": "10 sensors"},
    )
    assert "no tool called 'set_spec_value'" in answer
    assert "research_candidate" in answer, "it needs to be told the route that works"
    assert "deliberately" in answer


async def test_a_url_nobody_found_is_refused_before_it_is_fetched(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """It wrote `soundguys.com/anker-soundcore-liberty-5-pro-review/` from memory.

    That is a 404 that looks exactly like a real review URL. The fetch failed,
    there was no search extract to fall back on because nothing had searched for
    it, and the turn ended in prose with nothing staged.
    """
    cid = store.add_candidate(conn, decision, brand="Anker", model="Liberty 5 Pro")
    conn.commit()

    answer = await stage.dispatch(
        context(conn, settings, fetcher, decision),
        "research_candidate",
        {"candidate_id": cid, "url": "https://www.soundguys.com/invented-review/"},
    )
    assert "no record of" in answer
    assert "Search for the page first" in answer


async def test_a_url_the_person_pasted_is_fetched(
    conn: sqlite3.Connection, settings: Settings, fetcher: Fetcher, decision: str
) -> None:
    """Their URL is theirs to be wrong about. Only the model's memory is suspect."""
    cid = store.add_candidate(conn, decision, brand="Anker", model="Liberty 5 Pro")
    conn.commit()
    ctx = context(
        conn, settings, fetcher, decision, message="look at https://soundcore.com/liberty-5-pro"
    )
    assert stage._url_is_known(ctx, "https://soundcore.com/liberty-5-pro")
    assert not stage._url_is_known(ctx, "https://soundcore.com/something-else")
    assert cid
