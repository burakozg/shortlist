"""A turn must outlive the connection that started it.

The bug this covers: the turn ran inside the SSE response generator, so closing
the tab cancelled it mid-await. Four searches had been paid for, the fifth model
call was cut off, and nothing was written — no assistant turn, no error, no log
line. The page came back showing a question with no answer under it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from shortlist.agent import runner
from shortlist.agent.loop import Event


@pytest.fixture(autouse=True)
def _clean() -> AsyncIterator[None]:
    runner._runs.clear()
    yield
    runner._runs.clear()


async def test_the_turn_finishes_after_the_reader_goes_away() -> None:
    """The reader stops mid-stream; the work continues and completes."""
    reached_the_end = asyncio.Event()

    async def slow() -> AsyncIterator[Event]:
        yield Event("tool", {"name": "search_web", "state": "done"})
        await asyncio.sleep(0.05)  # the client leaves during this
        yield Event("message", {"text": "six candidates", "partial": False})
        reached_the_end.set()

    run = runner.start("d1", slow)

    # Read one frame, then abandon the stream exactly as a closed tab does.
    stream = runner.stream(run)
    assert "search_web" in await anext(stream)
    await stream.aclose()

    await asyncio.wait_for(run.finished.wait(), timeout=2)
    assert reached_the_end.is_set(), "the work was cancelled with the connection"
    assert any(e.type == "message" for e in run.events)


async def test_reattaching_replays_everything_that_was_missed() -> None:
    """Coming back has to show the tool calls the phone slept through."""
    release = asyncio.Event()

    async def turn() -> AsyncIterator[Event]:
        yield Event("tool", {"name": "search_web", "state": "done"})
        yield Event("tool", {"name": "propose_candidates", "state": "done"})
        await release.wait()
        yield Event("message", {"text": "done", "partial": False})

    runner.start("d2", turn)
    await asyncio.sleep(0.01)

    frames: list[str] = []

    async def rejoin() -> None:
        async for frame in runner.stream(runner.active("d2")):
            frames.append(frame)

    reader = asyncio.create_task(rejoin())
    await asyncio.sleep(0.01)
    release.set()
    await asyncio.wait_for(reader, timeout=2)

    body = "".join(frames)
    assert "search_web" in body, "replayed from the first event, not from now"
    assert "propose_candidates" in body
    assert "done" in body


async def test_a_second_turn_is_refused_while_one_is_running() -> None:
    """Otherwise a reconnect spends a second turn's credits on the same document."""
    release = asyncio.Event()

    async def turn() -> AsyncIterator[Event]:
        await release.wait()
        yield Event("message", {"text": "hi", "partial": False})

    runner.start("d3", turn)
    with pytest.raises(runner.AlreadyRunning):
        runner.start("d3", turn)

    release.set()
    await asyncio.wait_for(runner.active("d3").finished.wait(), timeout=2)
    # Once it is finished the decision is free again.
    runner.start("d3", turn)
    release.set()


async def test_a_failing_turn_reports_rather_than_vanishing() -> None:
    async def broken() -> AsyncIterator[Event]:
        yield Event("tool", {"name": "search_web", "state": "done"})
        raise RuntimeError("openrouter said no")

    run = runner.start("d4", broken)
    frames = [frame async for frame in runner.stream(run)]

    assert run.finished.is_set()
    assert any("openrouter said no" in frame for frame in frames)
    assert any(e.type == "error" for e in run.events)


async def test_a_finished_run_is_still_readable_for_a_while() -> None:
    """A phone that slept through the whole turn still gets the answer."""

    async def quick() -> AsyncIterator[Event]:
        yield Event("message", {"text": "six candidates", "partial": False})

    run = runner.start("d5", quick)
    await asyncio.wait_for(run.finished.wait(), timeout=2)

    assert runner.active("d5") is not None
    frames = [frame async for frame in runner.stream(runner.active("d5"))]
    assert any("six candidates" in frame for frame in frames)


async def test_shutdown_stops_what_is_still_running() -> None:
    async def forever() -> AsyncIterator[Event]:
        yield Event("tool", {"name": "search_web", "state": "running"})
        await asyncio.Event().wait()

    runner.start("d6", forever)
    await asyncio.sleep(0.01)
    await runner.shutdown()
    assert runner.active("d6") is None
