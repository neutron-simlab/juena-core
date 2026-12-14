"""A streamed agent run that is always stopped cleanly, however its response ends.

sse-starlette serves each response inside an anyio cancel scope. When the
client disconnects or the server shuts down, that scope cancels the request,
and it keeps cancelling it at every later ``await``. An agent run directly
inside that response breaks in two ways:

- Cancelled while waiting for the next event: LangGraph's cleanup cancels its
  running node tasks and then waits for them, and that wait is cut short too.
- Cancelled while sending an event: the generator feeding the response is
  paused at a ``yield``, so its ``finally`` never runs.

Either way a node keeps running after its stream is gone: it keeps calling the
model, keeps the conversation reserved, and its tracing spans end after the
server has flushed its tracer.

So the response owns the run. The agent's generator runs in an ordinary
asyncio task of its own, outside the cancel scope. Whatever ends the response,
its exit cancels that task once, waits for the cleanup in a shielded scope (one
the outer cancellation cannot interrupt) up to a deadline, and only then
releases the conversation.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TypeVar

import anyio
from sse_starlette import EventSourceResponse
from starlette.types import Message, Receive, Scope, Send
from juena_core.server.run_control import RunControl
from juena_core.server.streaming.run_report import RunReporter

__all__ = ["CLEANUP_SECONDS", "AgentStreamResponse", "run_in_own_task"]

T = TypeVar("T")

#: How long a stopped run may take to unwind before the response ends anyway.
#: Past it the run is cancelled once more. Applications waiting for external
#: executors extend this bound and their server's graceful-shutdown window.
CLEANUP_SECONDS = 5.0

_ITEM, _ERROR, _DONE = "item", "error", "done"


@asynccontextmanager
async def run_in_own_task(
    source: AsyncIterator[T], *, cleanup_seconds: float = CLEANUP_SECONDS,
    control: RunControl | None = None,
) -> AsyncGenerator[AsyncIterator[T], None]:
    """Run ``source`` in its own task while the context is open; yield its items.

    Leaving the context, for any reason, cancels the task and waits for it.
    An error in ``source`` is raised by the iterator, exactly as iterating
    ``source`` directly would have raised it. The queue is unbounded, so the
    run is never held back by a slow client; a chat's events are small.

    Args:
        source: The run's events.
        cleanup_seconds: How long to wait for the task to unwind on exit.
        control: The run's control, if run controls are on. Its snapshots are
            sent with the events, and the run is finalized when it ends.

    Yields:
        An iterator over ``source``'s items.
    """

    queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
    if control is not None:
        control.notify = lambda payload: queue.put_nowait((_ITEM, json.dumps(payload)))
        queue.put_nowait((_ITEM, json.dumps({"type":"thread", "thread_id":control.thread_id})))
        queue.put_nowait((_ITEM, json.dumps(control.snapshot())))

    async def pump() -> None:
        completed = False
        try:
            if control is not None:
                control.check()
            async for item in source:
                if control is not None:
                    control.check()
                    control.observe(json.loads(item))
                queue.put_nowait((_ITEM, item))
            completed = True
        except asyncio.CancelledError as error:
            if control is None:
                queue.put_nowait((_ERROR, error))
                raise
        except BaseException as error:
            if control is not None:
                control.failure = control.failure or "The response failed"
            queue.put_nowait((_ERROR, error))
            raise
        finally:
            if control is not None:
                await control.finalize(completed)
                # Enqueue directly so the terminal event precedes EOF.
                queue.put_nowait((_ITEM, json.dumps(control.snapshot())))
            queue.put_nowait((_DONE, None))

    async def items() -> AsyncGenerator[T, None]:
        while True:
            kind, value = await queue.get()
            if kind == _ERROR:
                raise value  # type: ignore[misc]
            if kind == _DONE:
                return
            yield value  # type: ignore[misc]

    task = asyncio.create_task(pump())
    if control is not None:
        control.task = task
    events = items()
    try:
        yield events
    finally:
        if control is not None and not task.done():
            control.stop()
        elif not task.done():
            task.cancel()
        with anyio.move_on_after(cleanup_seconds, shield=True):
            await asyncio.gather(task, return_exceptions=True)
            # It may be paused at a `yield` the response never came back for.
            await events.aclose()
        if control is not None and not task.done():
            control.cleanup_failed = True
            control.finish("failed", "Response cleanup did not finish")


async def _observed(source: AsyncIterator[str], reporter: RunReporter) -> AsyncGenerator[str, None]:
    """Pass ``source`` through, telling ``reporter`` what it produced and how it ended."""

    try:
        async for item in source:
            reporter.observe(json.loads(item))
            yield item
    except asyncio.CancelledError:
        reporter.ended("cancelled")
        raise
    except Exception:
        reporter.ended("failed")
        raise
    reporter.ended("completed")


class AgentStreamResponse(EventSourceResponse):
    """An SSE response that owns its agent run, from first event to cleanup.

    ``on_close`` runs last, after the run has been stopped and cleaned up.
    It runs however the response ended: finished, client gone, or server
    stopping. Just before it, the run's report goes to the tracer, because
    only then are the run's final state and its delivery known.
    """

    def __init__(
        self,
        source: AsyncIterator[str],
        *,
        on_close: Callable[[], None],
        cleanup_seconds: float = CLEANUP_SECONDS,
        control: RunControl | None = None,
        reporter: RunReporter | None = None,
    ) -> None:
        """Initialize the response.

        Args:
            source: The run's SSE payloads.
            on_close: Called last, after the run has been stopped and cleaned up.
            cleanup_seconds: How long to wait for the run to unwind.
            control: The run's control, if run controls are on.
            reporter: Collects the run's report for the tracer, if any.
        """

        if reporter is not None:
            source = _observed(source, reporter)
        super().__init__(source)
        self._source = source
        self._on_close = on_close
        self._cleanup_seconds = cleanup_seconds
        self._control = control
        self._reporter = reporter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve the response with the run in its own task, then call ``on_close``."""

        reporter = self._reporter
        if reporter is not None:
            inner = send

            async def send(message: Message) -> None:
                await inner(message)
                if message["type"] == "http.response.body":
                    reporter.sent(message.get("body", b""))

        try:
            async with run_in_own_task(
                self._source, cleanup_seconds=self._cleanup_seconds, control=self._control,
            ) as events:
                self.body_iterator = events
                await super().__call__(scope, receive, send)
        finally:
            try:
                if reporter is not None:
                    reporter.finish(self._control.state if self._control else None)
            finally:
                self._on_close()
