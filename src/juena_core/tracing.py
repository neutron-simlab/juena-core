"""Let the application attach its tracer to every agent run.

LangSmith needs nothing from here: LangChain switches it on from environment
variables. A tracer that works as a callback handler, such as Langfuse, has to
travel in the run's ``RunnableConfig`` instead. Core builds that config, so the
application hands core one function that says what each run should carry.
Core never imports a tracing vendor itself.

When a chat run it streams ends, core reports how it ended and when its first
answer went out: the response knows both, the tracer's callbacks do not.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig

from juena_core.log import get_logger

__all__ = [
    "RunOutcome",
    "RunReport",
    "RunTracing",
    "TracingHook",
    "attach_tracing",
    "configure_tracing",
    "report_run",
    "with_tracing",
]

logger = get_logger(__name__)

#: How a chat run ended, as its client was told. ``provider_failed`` is an
#: error the application's ``invocation_error`` mapper recognised, which in
#: JüNA includes a missing or rejected personal key; ``failed`` is any other
#: failure, including one after the answer, such as saving the history.
RunOutcome = Literal[
    "completed",
    "awaiting_approval",
    "awaiting_answer",
    "cancelled",
    "provider_failed",
    "failed",
]


@dataclass(frozen=True, slots=True)
class RunReport:
    """How one chat run ended, for the application's tracer.

    Carries no conversation text, so a tracer may record all of it.

    Attributes:
        operation: ``"stream"`` for a new turn, ``"resume"`` for an answer to
            an approval or a question.
        outcome: How the run ended.
        server_first_answer_seconds: Server time to first answer: seconds
            from the route accepting the request (body received, caller
            authorized) until the first answer frame was handed to the ASGI
            server. None if no answer was sent. What the browser shows needs
            a client-side measurement.
        error_class: For ``provider_failed``, the exception's class name.
        status: For ``provider_failed``, the provider's HTTP error status, if
            it had one.
    """

    operation: str
    outcome: RunOutcome
    server_first_answer_seconds: float | None = None
    error_class: str | None = None
    status: int | None = None


@dataclass(frozen=True, slots=True)
class RunTracing:
    """What one run carries for the application's tracer.

    Attributes:
        callbacks: Callback handlers added to the run's config.
        metadata: Metadata merged into the run's config.
        on_finished: Called once with a :class:`RunReport` when the response
            of a chat run streamed by core's API has ended. Synchronous and
            must return quickly; an exception is logged and ignored.
    """

    callbacks: Sequence[BaseCallbackHandler] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    on_finished: Callable[[RunReport], None] | None = None


#: Called as ``hook(thread_id=..., user_id=...)`` once per run.
TracingHook = Callable[..., RunTracing]

_hook: TracingHook | None = None


def configure_tracing(hook: TracingHook) -> None:
    """Install the application's tracing hook, once, at startup.

    Same rule as ``configure()``: repeating the same hook is harmless, but a
    second, different hook would silently change what earlier runs reported.

    Args:
        hook: Called once per run with ``thread_id`` and ``user_id``.

    Raises:
        RuntimeError: A different hook was already installed.
    """

    global _hook
    if _hook is not None and _hook is not hook:
        raise RuntimeError("configure_tracing() has already been called")
    _hook = hook


def attach_tracing(
    config: RunnableConfig, *, thread_id: str, user_id: str
) -> tuple[RunnableConfig, RunTracing | None]:
    """Return ``config`` plus the hook's callbacks and metadata, and the hook's result.

    A plain dict merge, not LangChain's ``merge_configs``: that calls
    ``ensure_config``, which also copies in the config of whatever run is
    active in the caller's context -- exactly what a detached run must not
    inherit.

    Args:
        config: The run's config.
        thread_id: Conversation the run belongs to.
        user_id: User the run belongs to.

    Returns:
        The new config and the hook's :class:`RunTracing`, or ``config``
        itself and None when no hook is installed.
    """

    if _hook is None:
        return config, None
    tracing = _hook(thread_id=thread_id, user_id=user_id)
    traced: RunnableConfig = {
        **config,
        "callbacks": [*(config.get("callbacks") or []), *tracing.callbacks],
        "metadata": {**(config.get("metadata") or {}), **tracing.metadata},
    }
    return traced, tracing


def with_tracing(
    config: RunnableConfig, *, thread_id: str, user_id: str
) -> RunnableConfig:
    """Return ``config`` plus the hook's callbacks and metadata for this run.

    Args:
        config: The run's config.
        thread_id: Conversation the run belongs to.
        user_id: User the run belongs to.

    Returns:
        A new config, or ``config`` itself when no hook is installed.
    """

    return attach_tracing(config, thread_id=thread_id, user_id=user_id)[0]


def report_run(tracing: RunTracing | None, report: RunReport) -> None:
    """Tell the run's tracer how the run ended.

    A failing callback never fails the run: it is logged by class only, since
    its message could quote anything the callback touched. The callback is
    synchronous, so a ``CancelledError`` from it was raised by the callback
    itself: a real cancellation of the request is delivered at its next
    ``await``, after this returns, and is not affected.

    Args:
        tracing: What the hook returned for this run, if anything.
        report: How the run ended.
    """

    if tracing is None or tracing.on_finished is None:
        return
    try:
        tracing.on_finished(report)
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - a tracer outage must not fail the run
        logger.warning(
            "tracing.report_failed operation=%s error_class=%s",
            report.operation,
            type(exc).__name__,
        )
