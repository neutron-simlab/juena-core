"""How one streamed chat run ended, told once to the application's tracer.

The response that streams a run owns its terminal outcome: the run control's
final state, which can still turn ``failed`` after the answer when saving the
history fails, or, without run controls, how the run's own task ended. So the
report is sent from there, once the response is over, and its first-answer time
is taken when the answer frame is handed to the ASGI server, not when the
agent produced it: the response queue lets the agent run ahead of delivery.
"""

from __future__ import annotations

import json
from time import monotonic
from typing import Any

from juena_core.log import safe_error_fields
from juena_core.tracing import RunOutcome, RunReport, RunTracing, report_run

__all__ = ["RunReporter"]

#: Stream payloads that pause a run until the user answers.
_PAUSED: dict[str, RunOutcome] = {
    "approval_required": "awaiting_approval",
    "clarification_required": "awaiting_answer",
}


def _has_text(value: Any) -> bool:
    """Whether ``value`` is a string with something other than whitespace."""

    return isinstance(value, str) and bool(value.strip())


def _is_answer(payload: Any) -> bool:
    """Whether ``payload`` shows the user answer text.

    Leading whitespace a model streams first shows nothing, so it does not
    count. Only detection: the payload is sent exactly as produced.

    Args:
        payload: One stream payload.

    Returns:
        True for an answer token or answer message with visible text.
    """

    if not isinstance(payload, dict):
        return False
    kind = payload.get("type")
    if kind == "token":
        return _has_text(payload.get("content"))
    if kind == "message":
        message = payload.get("content") or {}
        return message.get("type") == "ai" and _has_text(message.get("content"))
    return False


class RunReporter:
    """Collect one run's outcome and server time to first answer; report once.

    Created when the route accepts the request, which starts the clock. The
    endpoint sets :attr:`tracing` once the hook is attached; without it nothing
    is reported.
    """

    def __init__(self, operation: str) -> None:
        """Start the clock.

        Args:
            operation: ``"stream"`` or ``"resume"``.
        """

        self.operation = operation
        self.tracing: RunTracing | None = None
        self._started = monotonic()
        self._first_answer: float | None = None
        self._error: dict[str, Any] | None = None
        self._paused: RunOutcome | None = None
        self._failed = False
        self._task_state: str | None = None
        self._reported = False

    @property
    def wanted(self) -> bool:
        """Whether a tracer callback will receive the report.

        Extra work done only for the report is skipped when nobody gets it.
        """

        return self.tracing is not None and self.tracing.on_finished is not None

    def provider_failed(self, exc: BaseException) -> None:
        """Note that the application mapped the run's error to a message.

        Args:
            exc: The error. Only its class and HTTP status are kept.
        """

        self._error = safe_error_fields(exc)

    def observe(self, payload: dict[str, Any]) -> None:
        """Note an error or a pause among the payloads the run produced.

        Args:
            payload: One stream payload.
        """

        kind = payload.get("type")
        if kind == "error":
            self._failed = True
        elif kind in _PAUSED:
            self._paused = _PAUSED[kind]

    def shown(self, payload: dict[str, Any] | None) -> None:
        """Note the pending interrupt the client is shown after a pause.

        Chosen by ``/pending-interrupt``'s rule, so the paused outcome names the
        same next action even when the turn paused for several things.

        Args:
            payload: The interrupt's SSE payload, or None.
        """

        kind = payload.get("type") if payload is not None else None
        if kind in _PAUSED:
            self._paused = _PAUSED[kind]

    def ended(self, state: str) -> None:
        """Note how the run's own task ended, for runs without run controls.

        Args:
            state: ``completed``, ``cancelled`` or ``failed``.
        """

        self._task_state = state

    def sent(self, body: bytes) -> None:
        """Note one body chunk handed to the ASGI server.

        Args:
            body: The chunk: SSE frames, one JSON payload per ``data:`` line.
        """

        if self._first_answer is not None:
            return
        for line in body.splitlines():
            if not line.startswith(b"data: "):
                continue
            try:
                payload = json.loads(line[len(b"data: ") :])
            except ValueError:
                continue
            if _is_answer(payload):
                self._first_answer = monotonic() - self._started
                return

    def finish(self, control_state: str | None) -> None:
        """Report the run's terminal outcome, once.

        Args:
            control_state: The run control's final state, or None without run
                controls.
        """

        if self._reported:
            return
        self._reported = True
        state = control_state if control_state is not None else self._own_state()
        if state == "completed":
            outcome: RunOutcome = "completed"
        elif state == "paused":
            # Only an approval or a question pauses a run.
            outcome = self._paused or "awaiting_answer"
        elif state == "cancelled":
            outcome = "cancelled"
        else:
            outcome = "provider_failed" if self._error else "failed"
        error = self._error if outcome == "provider_failed" else {}
        status = error.get("status")
        report_run(
            self.tracing,
            RunReport(
                self.operation,
                outcome,
                server_first_answer_seconds=self._first_answer,
                error_class=error.get("error_class"),
                status=status if isinstance(status, int) else None,
            ),
        )

    def _own_state(self) -> str:
        """The terminal state of a run without run controls, as its client saw it."""

        if self._task_state == "completed":
            if self._failed:
                return "failed"
            return "paused" if self._paused else "completed"
        # A task that never reported its end was stopped with the response.
        return self._task_state or "cancelled"
