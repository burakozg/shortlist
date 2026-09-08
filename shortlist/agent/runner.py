"""Turns that outlive the connection that started them.

A research turn takes a minute or two of searching and reading. It used to run
*inside* the SSE response generator, which meant Starlette cancelled it the
moment the browser went away — and a phone browser goes away for all sorts of
reasons that are not "the user gave up": switching tabs, locking the screen, a
backgrounded tab being suspended to save power.

The failure was silent and expensive. Four searches ran, four credits were
spent, the fifth model call was cut off mid-await, and nothing was written: no
assistant turn, no error, no log line. Coming back to the page showed the
question with no answer under it and no indication that anything had happened.

So the run is a task, and the response is a *view* of it. Three consequences,
each of which is the point rather than a side effect:

**Disconnecting does not cancel it.** The task is created with
`asyncio.create_task` and holds no reference to the request, so the turn
finishes and persists whatever it produced.

**Events are buffered, so re-attaching replays from the beginning.** A client
that reconnects sees the tool calls it missed rather than joining a stream
already in progress and inferring the rest.

**One run per decision.** Without this, a reconnect that could not tell a
running turn from a finished one would start a second turn against the same
document — which is how two duplicate decisions appeared during testing, each
having spent real credits.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from ..logging_setup import get_logger
from .loop import Event

log = get_logger(__name__)

#: How long a finished run's events stay readable. Long enough that a phone
#: that slept through the whole turn still gets the answer streamed back when it
#: wakes; short enough that a long session does not accumulate transcripts it
#: has already written to the database anyway.
RETAIN = timedelta(minutes=15)


@dataclass
class Run:
    """One turn in flight, and everything it has said so far."""

    decision_id: str
    events: list[Event] = field(default_factory=list)
    #: Bumped on every append so subscribers can wait rather than poll.
    tick: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    finished_at: datetime | None = None

    @property
    def running(self) -> bool:
        return not self.finished.is_set()

    def _append(self, event: Event) -> None:
        self.events.append(event)
        self.tick.set()


_runs: dict[str, Run] = {}


def _prune() -> None:
    cutoff = datetime.now(UTC) - RETAIN
    for did, run in list(_runs.items()):
        if run.finished_at is not None and run.finished_at < cutoff:
            del _runs[did]


def active(decision_id: str) -> Run | None:
    """The run for this decision, finished or not, while it is still retained."""
    _prune()
    return _runs.get(decision_id)


def start(decision_id: str, make_events: Callable[[], AsyncIterator[Event]]) -> Run:
    """Begin a turn as a detached task. Raises if one is already running."""
    _prune()
    existing = _runs.get(decision_id)
    if existing is not None and existing.running:
        raise AlreadyRunning(decision_id)

    run = Run(decision_id=decision_id)
    _runs[decision_id] = run

    async def drive() -> None:
        try:
            async for event in make_events():
                run._append(event)
        except asyncio.CancelledError:
            # Only reached on shutdown now that the client cannot cancel us.
            run._append(Event("error", {"message": "the turn was stopped"}))
            raise
        except Exception as exc:
            log.exception("turn.failed", decision_id=decision_id)
            run._append(Event("error", {"message": f"{type(exc).__name__}: {exc}"}))
        finally:
            run.finished_at = datetime.now(UTC)
            run.finished.set()
            run.tick.set()

    run.task = asyncio.create_task(drive(), name=f"turn:{decision_id}")
    return run


async def stream(run: Run) -> AsyncIterator[str]:
    """Every event from the start, then live ones until the turn ends.

    Replaying from index 0 rather than from "now" is what makes reconnecting
    useful: a client that missed four tool calls sees four tool calls.
    """
    index = 0
    while True:
        while index < len(run.events):
            yield run.events[index].sse()
            index += 1
        if run.finished.is_set():
            return
        run.tick.clear()
        # A heartbeat as well as a wait: an SSE connection through a proxy that
        # sees nothing for a minute is a connection something will close.
        try:
            await asyncio.wait_for(run.tick.wait(), timeout=15)
        except TimeoutError:
            yield ": still working\n\n"


async def shutdown() -> None:
    """Cancel anything still running, at the end of the process's life."""
    tasks = [run.task for run in _runs.values() if run.task is not None and run.running]
    for task in tasks:
        task.cancel()
    for task in tasks:
        # Shutdown must never raise: whatever a cancelled turn was in the middle
        # of, the process is going down and there is nobody left to tell.
        try:
            await task
        except (asyncio.CancelledError, Exception):
            log.info("turn.cancelled_at_shutdown", task=task.get_name())
    _runs.clear()


class AlreadyRunning(RuntimeError):
    def __init__(self, decision_id: str) -> None:
        super().__init__(f"a turn is already running for {decision_id!r}")
        self.decision_id = decision_id
