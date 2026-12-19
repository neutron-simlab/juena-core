"""Turn LangGraph stream events into the SSE events the UI consumes.

Two rules shape this module:

1. Only the supervisor's tokens are the answer. A subagent's tokens are its
   internal reasoning; streaming them makes the UI show text that is later
   replaced by the real answer.
2. Tool calls and results are activity, not transcript. Results are large, the
   model has already read them, and rendering them buries the answer. Each
   call becomes one readable ``status`` line when the model makes it, marked
   finished or failed when its result is back -- never the result itself,
   unless payloads are explicitly enabled.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)

from juena_core.log import get_logger
from juena_core.server.errors import MessageProcessingError, StreamingError
from juena_core.server.interrupts import UNSUPPORTED_INTERRUPT, interrupt_event
from juena_core.server.streaming import events
from juena_core.server.streaming.handlers import (
    extract_interrupts,
    extract_update_messages,
    is_subagent_namespace,
    subagent_segment,
    token_text,
)
from juena_core.server.streaming.tool_labels import ToolLabel, describe_tool_call
from juena_core.server.utils import langchain_to_chat_message

logger = get_logger(__name__)

__all__ = ["StreamPolicy", "StreamEventProcessor"]


@dataclass(frozen=True, slots=True)
class StreamPolicy:
    """What an application's execution machinery contributes to the stream.

    Every field names things core cannot know, and every one defaults to empty
    so a core-only application streams correctly without declaring anything.

    Attributes:
        custom_event_types: Payload types forwarded from the ``custom`` stream
            mode. An allowlist, not a filter: that mode carries whatever any
            middleware or library chose to write, so forwarding by default
            would put internal payloads on a user's wire.
        silent_tools: Tools whose output never reaches the client, not even
            when ``STREAM_TOOL_PAYLOADS`` is on for debugging. Their step is
            still listed in the activity log, as every tool's is, without the
            output. A sandbox ``execute`` tool, whose output may be very large
            or binary-like, is a typical entry.
        tool_labels: Lines describing the application's own tools in the
            activity log; see :mod:`juena_core.server.streaming.tool_labels`.
    """

    custom_event_types: frozenset[str] = field(default_factory=frozenset)
    silent_tools: frozenset[str] = field(default_factory=frozenset)
    tool_labels: Mapping[str, ToolLabel] = field(default_factory=dict)


def _tool_failed(message: ToolMessage) -> bool:
    """Whether a tool result reports a failure.

    deepagents' ``execute`` returns a failing command as an ordinary result
    and puts the exit code in ``artifact``, so ``status`` alone would show a
    crashed or timed-out script as a success.
    """

    artifact = message.artifact if isinstance(message.artifact, dict) else {}
    return message.status == "error" or artifact.get("exit_code") not in (None, 0)


class StreamEventProcessor:
    """Processor for LangGraph stream events."""

    def __init__(
        self,
        agent: Any,
        config: Any,
        run_id: str,
        user_input_message: str,
        *,
        include_tool_payloads: bool = False,
        ignored_interrupt_ids: set[str] | None = None,
        policy: StreamPolicy | None = None,
    ) -> None:
        """Initialize a processor for one run.

        Args:
            agent: The compiled graph being streamed.
            config: The run's config.
            run_id: The run's id, set on every message sent.
            user_input_message: The text the user typed; the echoed human
                message that matches it is not sent back.
            include_tool_payloads: Also send tool results as messages, for
                debugging.
            ignored_interrupt_ids: Interrupts not to announce, such as the one
                being resumed.
            policy: The application's stream policy.
        """

        self.agent = agent
        self.config = config
        self.run_id = run_id
        self.user_input_message = user_input_message
        self.include_tool_payloads = include_tool_payloads
        self.ignored_interrupt_ids = frozenset(ignored_interrupt_ids or ())
        self.policy = policy or StreamPolicy()

        # Messages already sent this run, keyed by LangChain message id.
        # `updates` only emits new messages -- including on a resumed thread --
        # so this guards against the same message arriving twice within one run,
        # not against replayed history.
        self._streamed_message_ids: set[str] = set()
        self._streamed_interrupt_ids: set[str] = set()

        # Tracks the last status emitted so identical ones are not repeated.
        self._last_status: tuple[str, str] | None = None

        # Which specialist runs in each subagent namespace, and which of the
        # supervisor's `task` calls started it, by `subagent_segment`. Only a
        # subagent's `messages` chunks carry this, in their metadata; its
        # `updates` and `custom` events are matched to it by namespace.
        self._specialists: dict[str, dict[str, Any]] = {}

    def _parse_stream_event(self, stream_event: Any) -> tuple[str, Any, Any]:
        """Split a raw stream event into (stream_mode, event, node_path)."""

        if isinstance(stream_event, dict) and {"type", "data"}.issubset(stream_event):
            return stream_event["type"], stream_event["data"], stream_event.get("ns")
        if not isinstance(stream_event, tuple):
            raise StreamingError(f"Unexpected stream event type: {type(stream_event)}")

        if len(stream_event) == 3:
            # subgraphs=True: (node_path, stream_mode, event)
            node_path, stream_mode, event = stream_event
            return stream_mode, event, node_path

        stream_mode, event = stream_event
        return stream_mode, event, None

    def _status(self, phase: str, label: str, **extra: Any) -> dict[str, Any] | None:
        """Build a status event, or None when it repeats the previous one."""

        key = (phase, label)
        if key == self._last_status:
            return None
        self._last_status = key
        return events.status_event(phase, label, **extra)

    def _learn_specialist(self, node_path: Any, metadata: Mapping[str, Any] | None) -> None:
        """Remember which specialist sent a subagent's ``messages`` chunk.

        deepagents puts the subagent's name in ``lc_agent_name`` and the id of
        the ``task`` call that started it in ``lc_subagent_tool_call_id``. The
        first chunk in a namespace decides, so a deeper agent's chunk cannot
        relabel the specialist it runs in.

        Args:
            node_path: The chunk's namespace.
            metadata: The chunk's metadata.
        """

        metadata = metadata or {}
        segment = subagent_segment(node_path)
        parent = metadata.get("lc_subagent_tool_call_id")
        if segment and parent and segment not in self._specialists:
            self._specialists[segment] = {
                "agent": metadata.get("lc_agent_name"),
                "parent_tool_call_id": parent,
            }

    def _specialist(self, node_path: Any) -> dict[str, Any]:
        """The fields that name the specialist an event came from.

        Args:
            node_path: The event's namespace.

        Returns:
            ``agent`` and ``parent_tool_call_id``, or nothing for the
            supervisor and for a specialist not yet known.
        """

        return self._specialists.get(subagent_segment(node_path) or "", {})

    async def process_event(self, stream_event: Any) -> AsyncGenerator[dict[str, Any], None]:
        """Process one stream event, yielding SSE payload dicts.

        A failure while processing becomes an ``error`` payload instead of
        ending the stream.

        Args:
            stream_event: One event from ``agent.astream``.

        Yields:
            The payloads the client should receive for this event.
        """

        try:
            stream_mode, event, node_path = self._parse_stream_event(stream_event)
            from_subagent = is_subagent_namespace(node_path)

            if stream_mode == "custom":
                if (
                    isinstance(event, dict)
                    and event.get("type") in self.policy.custom_event_types
                ):
                    yield {**event, **self._specialist(node_path)}
                return

            if stream_mode == "messages":
                if from_subagent:
                    self._learn_specialist(node_path, event[1])
                    # Subagent reasoning is activity, not the answer.
                    status = self._status(events.PHASE_RESEARCHING, "Consulting a specialist…")
                    if status:
                        yield status
                    return

                text = token_text(event)
                if text:
                    status = self._status(events.PHASE_DONE, "")
                    if status:
                        yield status
                    yield events.token_event(text)
                return

            if stream_mode == "updates":
                for interrupt in extract_interrupts(event):
                    if (
                        interrupt.id in self.ignored_interrupt_ids
                        or interrupt.id in self._streamed_interrupt_ids
                    ):
                        continue
                    payload = interrupt_event(interrupt)
                    self._streamed_interrupt_ids.add(interrupt.id)
                    yield payload if payload is not None else events.error_event(UNSUPPORTED_INTERRUPT)
                specialist = self._specialist(node_path)
                for message in extract_update_messages(event):
                    async for payload in self._handle_message(message, from_subagent, specialist):
                        yield payload

        except Exception as e:
            logger.error(f"Error processing stream event: {e}", exc_info=True)
            error = StreamingError("Failed to process stream event", details={"error": str(e)})
            yield events.error_event(error.message)

    async def _handle_message(
        self, message: BaseMessage, from_subagent: bool, specialist: Mapping[str, Any]
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Convert one complete message into the events the client should see.

        Args:
            message: The message.
            from_subagent: Whether a subagent sent it.
            specialist: The fields naming that subagent, added to its steps;
                empty for the supervisor.

        Yields:
            The payloads for the client.
        """

        try:
            if isinstance(message, SystemMessage):
                return

            # Summarization deletes old turns by emitting `RemoveMessage` into
            # the same stream. It is an instruction to the state, not something
            # a person reads, and rendering it would show the user an error
            # instead of their answer.
            if isinstance(message, RemoveMessage):
                return

            if isinstance(message, ToolMessage):
                tool_name = getattr(message, "name", None) or "tool"
                yield events.status_event(
                    events.PHASE_TOOL,
                    f"Ran {tool_name}",
                    tool=tool_name,
                    tool_call_id=message.tool_call_id,
                    failed=_tool_failed(message),
                    from_subagent=from_subagent,
                    **specialist,
                )
                if not self.include_tool_payloads or tool_name in self.policy.silent_tools:
                    return

            # Announced as the model makes them, before they run, so the
            # activity log says what is happening rather than what happened.
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    yield events.status_event(
                        events.PHASE_TOOL_CALL,
                        describe_tool_call(call["name"], call.get("args"), self.policy.tool_labels),
                        tool=call["name"],
                        tool_call_id=call.get("id"),
                        from_subagent=from_subagent,
                        **specialist,
                    )

            chat_message = langchain_to_chat_message(message)
            chat_message.run_id = str(self.run_id)

            # A specialist's final report is input to the supervisor, not an
            # answer for the user; the supervisor synthesizes from it. Human
            # messages inside a specialist are server reminders, not the user.
            if from_subagent and chat_message.type in ("ai", "human"):
                return

            # Echo of the user's own turn.
            if chat_message.type == "human" and chat_message.content == self.user_input_message:
                return
            if chat_message.type == "system":
                return

            # Tool-call announcements carry no content of their own.
            if (
                chat_message.type == "ai"
                and chat_message.tool_calls
                and not (chat_message.content or "").strip()
            ):
                return

            message_id = chat_message.id
            if message_id:
                if message_id in self._streamed_message_ids:
                    return
                self._streamed_message_ids.add(message_id)

            yield events.message_event(chat_message)

        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
            error = MessageProcessingError(
                "Failed to process message",
                message_type=type(message).__name__,
                details={"error": str(e)},
            )
            yield events.error_event(error.message)
