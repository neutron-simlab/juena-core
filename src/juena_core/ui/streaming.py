"""The Streamlit side of the server-sent-event (SSE) contract.

The stream loop, the chunk classifiers and the cards that answer an interrupt
live here. The page itself, including the composer and what it offers before
the first message, belongs to each application.

What an application supplies, so that core does not assume it:

``custom_status``
    A renderer for each of the application's own status events. Core knows
    only its own ``status`` event.

``approval``
    An :class:`ApprovalCard` with the application's interrupt kind name and
    the card's wording. ``None`` means the application registers no approval
    kind. Core always draws the question card itself, because ``ask_user`` is
    core's.

``session state``
    Read and written under the names in :data:`SESSION_KEYS`. The page and
    this module share these names, so renaming one on either side breaks the
    other silently.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from juena_core.clients.base import AgentClientError
from juena_core.schema.interrupts import CLARIFICATION_KIND
from juena_core.schema.server import ChatMessage
from juena_core.ui.run_stream import get_stream_controller, start_resume
from juena_core.ui.components import (
    activity_line,
    activity_summary,
    finalize_streaming_message,
    render_streaming_token,
)

__all__ = [
    "SESSION_KEYS",
    "ApprovalCard",
    "ActivityLog",
    "process_stream_chunk",
    "is_status_chunk",
    "is_approval_chunk",
    "is_interrupt_chunk",
    "is_artifact_chunk",
    "apply_status_chunk",
    "stream_and_display_response",
    "stream_and_display_resume",
    "render_pending_interrupt",
    "render_running_response",
    "update_instruction_messages",
]

#: The fixed ``st.session_state`` names this module shares with the page. The
#: page owns the first five; the rest are this module's bookkeeping. Not listed:
#: ``run_controls`` (the page sets it to turn on stop and steer),
#: ``composer_run_state``, and the per-card keys built from each interrupt id.
SESSION_KEYS = (
    "client",
    "thread_id",
    "messages",
    "selected_model",
    "selected_provider",
    "pending_approvals",
    "approval_checked_threads",
    "filesystem_refresh",
    "pending_activity",
)

StatusRenderer = Callable[[Any, dict[str, Any]], None]


class ActivityLog:
    """The steps of one turn, one line each, inside the status box.

    A tool call's line is drawn when the model makes the call and redrawn in
    place when its result is back. Each step is a plain dict -- ``id``,
    ``label``, ``state`` (``running``/``done``/``failed``, or ``None`` for a
    note) and ``nested`` -- so :attr:`steps` can wait in session state while a
    turn is paused for the user, and be kept on the answer once it ends.

    It is also what an application's status renderer receives, so it offers
    the two calls those renderers make on a status box: :meth:`write` adds a
    note and :meth:`update` relabels the box.

    ``status`` may be ``None``: the log then only keeps the steps, and the
    caller draws them. The live view of a steerable reply does that, because it
    redraws everything every 0.25 s (see ``_render_response_fragment``).
    """

    def __init__(self, status: Any, steps: Iterable[dict[str, Any]] = ()) -> None:
        """Initialize the log.

        Args:
            status: The ``st.status`` box to draw into, or None to keep the steps only.
            steps: Steps carried over from the part of the turn before a pause.
        """
        self._status = status
        self._slots: list[Any] = []
        self._complete = False
        self.steps: list[dict[str, Any]] = []
        for step in steps:
            self._add(dict(step))

    def start(self, step_id: str | None, label: str, nested: bool) -> None:
        """Show a tool call the model has just made.

        Args:
            step_id: The tool call's id. A known id relabels its line.
            label: The line's text.
            nested: Whether a specialist made the call.
        """
        if self._complete:
            # The answer had begun, then the model reached for another tool.
            self.update(label="Working…", state="running", expanded=True)
        index = self._index(step_id)
        if index is None:
            self._add({"id": step_id, "label": label, "state": "running", "nested": nested})
            return
        # A resumed turn can announce the call it paused on again, and an
        # edited command arrives under the same id with new arguments.
        self.steps[index]["label"] = label
        self._redraw(index)

    def finish(self, step_id: str | None, label: str, failed: bool, nested: bool) -> None:
        """Mark a tool call finished, or failed, once its result is back.

        Args:
            step_id: The tool call's id.
            label: The line's text.
            failed: Whether the call failed.
            nested: Whether a specialist made the call.
        """
        state = "failed" if failed else "done"
        index = self._index(step_id)
        if index is None:
            # Its call was announced in a stream this page no longer holds.
            self._add({"id": step_id, "label": label, "state": state, "nested": nested})
            return
        self.steps[index]["state"] = state
        self._redraw(index)

    def write(self, text: str) -> None:
        """Add a note, such as why a sandbox run failed.

        Args:
            text: The note.
        """
        self._add({"id": None, "label": str(text), "state": None, "nested": False})

    def update(self, **kwargs: Any) -> None:
        """Relabel, open or close the status box.

        Args:
            **kwargs: Passed to the status box's ``update``. ``state="complete"``
                also records that the answer has begun.
        """
        if "state" in kwargs:
            self._complete = kwargs["state"] == "complete"
        if self._status is not None:
            self._status.update(**kwargs)

    def _index(self, step_id: str | None) -> int | None:
        if step_id:
            for index, step in enumerate(self.steps):
                if step["id"] == step_id:
                    return index
        return None

    def _add(self, step: dict[str, Any]) -> None:
        self.steps.append(step)
        if self._status is not None:
            self._slots.append(self._status.empty())
            self._redraw(len(self.steps) - 1)

    def _redraw(self, index: int) -> None:
        if self._status is not None:
            self._slots[index].markdown(activity_line(self.steps[index]))


def _default_limits_caption(limits: Mapping[str, Any]) -> str:
    """Describe what a pending action is allowed to do.

    Core cannot phrase this: the limits are whatever the application's server
    put in the card, so it prints them rather than claiming any of them.
    """
    return " · ".join(
        f"{key.replace('_', ' ')}: {value}" for key, value in limits.items() if value
    )


@dataclass(frozen=True, slots=True)
class ApprovalCard:
    """How to render and resume one application's approval interrupt.

    ``kind`` has no default on purpose. It is the discriminator the
    application registered with
    :func:`~juena_core.server.interrupts.register_interrupt_kind` and composed
    into ``create_app(resume_input=...)``; core inventing a name here would
    send a resume body the server's union rejects.

    Attributes:
        kind: The interrupt kind the application registered.
        heading: The card's title.
        decision_status: The caption on the spent card, per decision, so a
            deactivated card still says why it went quiet.
        format_limits: Turns the card's limits into its caption.
    """

    kind: str
    heading: str = "Allow this action?"
    decision_status: Mapping[str, str] = field(
        default_factory=lambda: {
            "approve": "Running…",
            "edit": "Running the edited action…",
            "reject": "Cancelled.",
        }
    )
    format_limits: Callable[[Mapping[str, Any]], str] = _default_limits_caption


def _session_list(key: str) -> list[Any]:
    value = st.session_state.get(key)
    return value if isinstance(value, list) else []


def _newest_per_workspace_file(items: list[Any]) -> list[Any]:
    """Keep only the latest live artifact for each workspace file.

    A file rewritten during one answer streams one artifact event per version.
    Events arrive in registration order, so the last one per path is current;
    events without a workspace path are kept as they are.
    """
    def path_of(item: Any) -> str | None:
        return (item.get("workspace_path") or None) if isinstance(item, dict) else None

    last_index = {path_of(item): index for index, item in enumerate(items)}
    kept = []
    for index, item in enumerate(items):
        path = path_of(item)
        if path is None or last_index[path] == index:
            kept.append(item)
    return kept


def _replace_message_by_id(messages: list[Any], chunk: ChatMessage) -> bool:
    """Overwrite an already-held message carrying the same id as *chunk*.

    Returns whether a slot was found. Messages without an id cannot be
    correlated, so they always count as new.
    """
    message_id = getattr(chunk, "id", None)
    if not message_id:
        return False
    for index, existing in enumerate(messages):
        if isinstance(existing, ChatMessage) and existing.id == message_id:
            messages[index] = chunk
            return True
    return False


def process_stream_chunk(
    chunk: Any,
    client: Any,
    response_text: str,
    received_complete_message: bool,
    message_placeholder: Any,
    messages: list[Any],
    pending_artifacts: list[dict[str, Any]] | None = None,
    *, render: bool = True,
) -> tuple[str, bool]:
    """Fold one content chunk into the transcript and the placeholder.

    Args:
        chunk: A complete message or a token event.
        client: The API client, which recognises token events.
        response_text: The answer text so far.
        received_complete_message: Whether a complete answer has arrived;
            later tokens are then ignored.
        message_placeholder: The page slot the answer is drawn into.
        messages: The transcript. A message with a known id replaces its copy.
        pending_artifacts: Files streamed before the answer; they are merged
            into it and the list is cleared.
        render: Whether to draw. False only updates the state.

    Returns:
        The updated ``(response_text, received_complete_message)``.
    """
    if isinstance(chunk, ChatMessage):
        content_str = str(chunk.content) if chunk.content is not None else ""
        if content_str.strip().lower() == "start":
            return response_text, received_complete_message

        # Only a complete assistant message supersedes the incremental answer
        # tokens. A tool payload may be streamed before the assistant starts;
        # treating that as the completed answer makes every later token vanish
        # from the live placeholder when STREAM_TOOL_PAYLOADS is enabled.
        if chunk.type == "ai":
            received_complete_message = True
        if chunk.type == "ai" and pending_artifacts:
            stored = chunk.custom_data.get("artifacts") or []
            stored_by_id = {
                item.get("artifact_id"): item
                for item in stored
                if isinstance(item, dict) and item.get("artifact_id")
            }
            live_by_id = {
                item.get("artifact_id"): item
                for item in _newest_per_workspace_file(pending_artifacts)
                if isinstance(item, dict) and item.get("artifact_id")
            }
            # Stored metadata is authoritative and keeps its order, while a
            # live event may carry content bytes or a newly-created artifact
            # that was not attached to the final message. Keep the union.
            artifact_ids = [*stored_by_id, *(key for key in live_by_id if key not in stored_by_id)]
            chunk.custom_data["artifacts"] = [
                {**stored_by_id.get(artifact_id, {}), **live_by_id.get(artifact_id, {})}
                for artifact_id in artifact_ids
            ]
            pending_artifacts.clear()
        # Resuming an interrupt replays the node that was interrupted, so the
        # stream can re-send a message this session already holds. Correlate on
        # the id the server copies from LangChain and overwrite in place, or the
        # transcript grows a second copy and its artifacts are drawn twice in
        # one script run -- which Streamlit rejects as a duplicate widget key.
        if not _replace_message_by_id(messages, chunk):
            messages.append(chunk)

        if chunk.type == "ai":
            if render and chunk.custom_data.get("artifacts"):
                finalize_streaming_message(
                    message_placeholder,
                    chunk.content,
                    chunk.custom_data,
                )
            elif render:
                finalize_streaming_message(message_placeholder, chunk.content)
            response_text = chunk.content

        return response_text, received_complete_message

    if client.is_token_message(chunk):
        if not received_complete_message:
            token_content = client.get_token_content(chunk) or ""
            if token_content:
                response_text += token_content
                if render:
                    render_streaming_token(response_text, message_placeholder)
        return response_text, received_complete_message

    return response_text, received_complete_message


def is_status_chunk(chunk: Any, extra_types: Iterable[str] = ()) -> bool:
    """Whether a chunk reports agent activity rather than content.

    Args:
        chunk: One streamed event.
        extra_types: An application's own status event types, e.g.
            ``{"sandbox_status"}``.

    Returns:
        True for a ``status`` event or one of ``extra_types``.
    """
    return isinstance(chunk, dict) and chunk.get("type") in {"status", *extra_types}


def is_approval_chunk(chunk: Any) -> bool:
    """Whether a chunk asks the user to confirm an action before it runs.

    Args:
        chunk: One streamed event.

    Returns:
        True for an ``approval_required`` event.
    """
    return isinstance(chunk, dict) and chunk.get("type") == "approval_required"


def is_interrupt_chunk(chunk: Any) -> bool:
    """Whether a chunk pauses the turn to wait on the user.

    Args:
        chunk: One streamed event.

    Returns:
        True for an approval or a clarification request.
    """
    return isinstance(chunk, dict) and chunk.get("type") in {
        "approval_required",
        "clarification_required",
    }


def is_artifact_chunk(chunk: Any) -> bool:
    """Whether a chunk carries one generated file.

    Args:
        chunk: One streamed event.

    Returns:
        True for an ``artifact`` event.
    """
    return isinstance(chunk, dict) and chunk.get("type") == "artifact"


def apply_status_chunk(
    activity: ActivityLog,
    chunk: dict[str, Any],
    custom_status: Mapping[str, StatusRenderer] | None = None,
) -> None:
    """Reflect an activity event in the status box.

    A tool call becomes a line in the activity log, and its result marks that
    line finished, so the transcript stays free of raw tool payloads. An
    application's own status event is handed to the renderer it registered in
    ``custom_status``.

    Args:
        activity: The turn's activity log.
        chunk: The status event.
        custom_status: Renderers for the application's own status events, by type.
    """
    chunk_type = chunk.get("type", "")
    renderer = (custom_status or {}).get(chunk_type)
    if renderer is not None:
        renderer(activity, chunk)
        return

    phase = chunk.get("phase", "")
    label = chunk.get("label", "")
    nested = bool(chunk.get("from_subagent"))

    if phase == "tool_call":
        activity.start(chunk.get("tool_call_id"), label, nested)
        return

    if phase == "tool":
        activity.finish(chunk.get("tool_call_id"), label, bool(chunk.get("failed")), nested)
        return

    if phase == "done":
        # First answer token: collapse the activity log and get out of the way.
        activity.update(label="Done", state="complete", expanded=False)
        return

    if label:
        activity.update(label=label)


def _stream_and_display_chunks(
    chunks: Iterable[Any],
    message_placeholder: Any,
    should_rerun: bool = True,
    custom_status: Mapping[str, StatusRenderer] | None = None,
) -> None:
    """Consume new-turn or resume chunks through one UI path."""
    custom_status = custom_status or {}
    initial_message_count = len(st.session_state.messages)
    response_text = ""
    received_complete_message = False
    pending_artifacts: list[dict[str, Any]] = []
    waiting_for_user = False
    thread_id = st.session_state.get("thread_id")
    checked_threads = set(st.session_state.get("approval_checked_threads") or ())
    checked_threads.discard(thread_id)
    st.session_state.approval_checked_threads = checked_threads
    # A turn that paused for the user left its steps here. The resumed stream
    # starts from them, so the whole turn reads as one log.
    paused_activity = dict(st.session_state.get("pending_activity") or {})
    carried = paused_activity.pop(thread_id, None) or {}
    st.session_state.pending_activity = paused_activity
    started = time.monotonic()

    try:
        # The box goes above the answer, both inside the slot the page reserved.
        with message_placeholder.container():
            status = st.status("Thinking…", expanded=True)
            answer = st.empty()
        activity = ActivityLog(status, carried.get("steps") or ())
        with status:
            for chunk in chunks:
                if is_status_chunk(chunk, custom_status):
                    apply_status_chunk(activity, chunk, custom_status)
                    continue
                if is_artifact_chunk(chunk):
                    pending_artifacts.append(chunk)
                    continue
                if is_interrupt_chunk(chunk):
                    approvals = dict(st.session_state.get("pending_approvals") or {})
                    approvals[st.session_state.thread_id] = chunk
                    st.session_state.pending_approvals = approvals
                    waiting_for_user = True
                    activity.update(
                        label=(
                            "Waiting for confirmation"
                            if is_approval_chunk(chunk)
                            else "Waiting for your answer"
                        ),
                        expanded=False,
                    )
                    continue

                response_text, received_complete_message = process_stream_chunk(
                    chunk,
                    st.session_state.client,
                    response_text,
                    received_complete_message,
                    answer,
                    st.session_state.messages,
                    pending_artifacts,
                )

            record = {
                "steps": activity.steps,
                "seconds": (carried.get("seconds") or 0) + time.monotonic() - started,
            }
            if waiting_for_user:
                if activity.steps:
                    paused_activity = dict(st.session_state.get("pending_activity") or {})
                    paused_activity[thread_id] = record
                    st.session_state.pending_activity = paused_activity
            else:
                activity.update(
                    label=activity_summary(record) if activity.steps else "Done",
                    state="complete",
                    expanded=False,
                )

        if response_text and not received_complete_message:
            custom_data = (
                {"artifacts": _newest_per_workspace_file(pending_artifacts)}
                if pending_artifacts
                else {}
            )
            if custom_data:
                finalize_streaming_message(answer, response_text, custom_data)
            else:
                finalize_streaming_message(answer, response_text)
            st.session_state.messages.append(
                ChatMessage(type="ai", content=response_text, custom_data=custom_data)
            )
        elif (
            not response_text
            # A complete message has already been drawn into the placeholder by
            # process_stream_chunk. Drawing it again in the same run re-registers
            # its artifact download buttons under keys Streamlit still holds.
            and not received_complete_message
            and len(st.session_state.messages) > initial_message_count
        ):
            last_msg = st.session_state.messages[-1]
            if isinstance(last_msg, ChatMessage) and last_msg.type == "ai":
                if last_msg.custom_data.get("artifacts"):
                    finalize_streaming_message(
                        answer,
                        last_msg.content,
                        last_msg.custom_data,
                    )
                else:
                    finalize_streaming_message(answer, last_msg.content)

        if not waiting_for_user and activity.steps:
            # Kept on the answer for this browser session, where the transcript
            # draws it after the rerun. The server stores no log.
            for message in reversed(st.session_state.messages[initial_message_count:]):
                if isinstance(message, ChatMessage) and message.type == "ai":
                    message.custom_data["activity"] = record
                    break

        refresh = st.session_state.setdefault("filesystem_refresh", {})
        refresh[thread_id] = refresh.get(thread_id, 0) + 1
        if should_rerun:
            st.rerun()

    except AgentClientError as exc:
        st.error(f"Error communicating with server: {exc}")
        st.session_state.messages.append(ChatMessage(type="ai", content=f"Error: {exc}"))
    except Exception as exc:  # noqa: BLE001 - a page must not die on one bad turn
        st.error(f"Unexpected error: {exc}")
        st.session_state.messages.append(
            ChatMessage(type="ai", content=f"Unexpected error: {exc}")
        )


def stream_and_display_response(
    message: str,
    message_placeholder: Any,
    should_rerun: bool = True,
    attachments: list[Any] | None = None,
    *,
    custom_status: Mapping[str, StatusRenderer] | None = None,
) -> None:
    """Start a user turn and stream its activity and final answer.

    Args:
        message: The user's message.
        message_placeholder: The page slot the reply is drawn into.
        should_rerun: Whether to rerun the page when the reply ends.
        attachments: Files sent with the message, if any.
        custom_status: Renderers for the application's own status events, by type.
    """
    chunks = st.session_state.client.stream(
        message=message,
        thread_id=st.session_state.thread_id,
        provider=st.session_state.selected_provider,
        model=st.session_state.selected_model,
        attachments=attachments,
        level=st.session_state.get("selected_level"),
    )
    _stream_and_display_chunks(chunks, message_placeholder, should_rerun, custom_status)


def stream_and_display_resume(
    interrupt: dict[str, Any],
    message_placeholder: Any,
    *,
    kind: str,
    custom_status: Mapping[str, StatusRenderer] | None = None,
    **fields: Any,
) -> None:
    """Answer a pending interrupt and stream the rest of the turn.

    ``kind`` and ``fields`` go straight to
    :meth:`~juena_core.clients.base.BaseAgentClient.resume_stream`, so an
    application resumes its own registered interrupt without core naming it.
    With ``run_controls`` set in the session, the rest of the turn is read in
    the background instead.

    Args:
        interrupt: The pending interrupt being answered.
        message_placeholder: The page slot the reply is drawn into.
        kind: The interrupt kind the server resumes it as.
        custom_status: Renderers for the application's own status events, by type.
        **fields: The answer's fields for that kind.
    """
    thread_id = st.session_state.thread_id
    interrupt_id = str(interrupt.get("interrupt_id") or "")
    approvals = dict(st.session_state.get("pending_approvals") or {})
    approvals.pop(thread_id, None)
    st.session_state.pending_approvals = approvals
    checked_threads = set(st.session_state.get("approval_checked_threads") or ())
    checked_threads.discard(thread_id)
    st.session_state.approval_checked_threads = checked_threads

    if st.session_state.get("run_controls", False):
        start_resume(interrupt, kind=kind, **fields)
        return

    def resume_chunks():
        try:
            yield from st.session_state.client.resume_stream(
                thread_id=thread_id,
                interrupt_id=interrupt_id,
                kind=kind,
                provider=st.session_state.selected_provider,
                model=st.session_state.selected_model,
                **fields,
            )
        except Exception:
            # The interrupt is pending again, so its card has to accept a click
            # again on the next run.
            current = dict(st.session_state.get("pending_approvals") or {})
            current[thread_id] = interrupt
            st.session_state.pending_approvals = current
            st.session_state.pop(_decision_key(thread_id, interrupt_id), None)
            st.session_state.pop(_answer_key(thread_id, interrupt_id), None)
            raise

    _stream_and_display_chunks(resume_chunks(), message_placeholder, True, custom_status)


def _decision_key(thread_id: str, interrupt_id: str) -> str:
    """Session-state key holding the decision already taken on an interrupt."""
    return f"interrupt_decision:{thread_id}:{interrupt_id}"


def _answer_key(thread_id: str, interrupt_id: str) -> str:
    """Session-state key holding a clarification answer being submitted."""

    return f"clarify_answer:{thread_id}:{interrupt_id}"


def _render_approval_card(
    approval: dict[str, Any],
    command: str,
    card: ApprovalCard,
    *,
    allowed: set[str],
    keys: str,
    disabled: bool,
    show_editor: bool,
    status: str = "",
) -> tuple[str | None, str | None, bool]:
    """Draw the confirmation card once.

    Returns ``(decision, edited_command, edit_clicked)``. With ``disabled`` set
    every control is greyed out, which lets the caller redraw the card as an
    inert copy of itself the moment a decision is taken.
    """
    st.subheader(card.heading)
    description = str(approval.get("description") or "").strip()
    if description:
        st.write(description)
    st.code(command, language="bash")
    if caption := card.format_limits(approval.get("limits") or {}):
        st.caption(caption)

    run_col, edit_col, cancel_col = st.columns(3)
    run_clicked = run_col.button(
        "Run",
        icon=":material/play_arrow:",
        type="primary",
        key=f"approval_run:{keys}",
        use_container_width=True,
        disabled=disabled or "approve" not in allowed,
    )
    edit_clicked = edit_col.button(
        "Edit",
        icon=":material/edit:",
        key=f"approval_edit_button:{keys}",
        use_container_width=True,
        disabled=disabled or "edit" not in allowed,
    )
    cancel_clicked = cancel_col.button(
        "Cancel",
        icon=":material/close:",
        key=f"approval_cancel:{keys}",
        use_container_width=True,
        disabled=disabled or "reject" not in allowed,
    )

    edited_command: str | None = None
    edit_confirmed = False
    if show_editor or edit_clicked:
        edited_command = st.text_area(
            "Command",
            value=command,
            key=f"approval_command:{keys}",
            height=140,
            disabled=disabled,
        )
        edit_confirmed = st.button(
            "Run edited command",
            icon=":material/play_arrow:",
            type="primary",
            key=f"approval_edit_confirm:{keys}",
            disabled=disabled,
        )

    if status:
        st.caption(status)

    decision = "approve" if run_clicked else "reject" if cancel_clicked else None
    if edit_confirmed:
        decision = "edit"
    return decision, edited_command, edit_clicked


def _render_question_card(
    clarification: dict[str, Any],
    *,
    keys: str,
    disabled: bool,
    status: str = "",
) -> str | None:
    """Draw the question card once, returning the user's answer when given.

    Mirrors :func:`_render_approval_card`: with ``disabled`` set every control
    is greyed out so the caller can redraw an inert copy while the turn
    resumes.
    """
    asked_by = str(clarification.get("asked_by") or "").strip()
    st.subheader("A question for you")
    if asked_by:
        st.caption(f"asked by `{asked_by}`")
    st.write(str(clarification.get("question") or ""))

    options = [
        str(option) for option in (clarification.get("options") or []) if str(option).strip()
    ]
    chosen: str | None = None
    if options:
        for index, (column, option) in enumerate(zip(st.columns(len(options)), options)):
            if column.button(
                option,
                key=f"clarify_option:{keys}:{index}",
                use_container_width=True,
                disabled=disabled,
            ):
                chosen = option

    typed = st.text_area(
        "Other…" if options else "Your answer",
        key=f"clarify_text:{keys}",
        height=90,
        disabled=disabled,
        placeholder="Answer in your own words",
    )
    sent = st.button(
        "Send",
        icon=":material/send:",
        type="primary",
        key=f"clarify_send:{keys}",
        disabled=disabled,
    )
    if status:
        st.caption(status)

    if chosen:
        return chosen
    return typed.strip() if sent and typed and typed.strip() else None


def _render_pending_clarification(
    clarification: dict[str, Any],
    custom_status: Mapping[str, StatusRenderer] | None,
) -> bool:
    """Render the question card and resume the turn once it is answered."""
    interrupt_id = str(clarification.get("interrupt_id") or "")
    if not interrupt_id:
        return False
    answer_key = _answer_key(st.session_state.thread_id, interrupt_id)
    answered = str(st.session_state.get(answer_key) or "")

    slot = st.empty()
    with slot.container(border=True):
        answer = _render_question_card(
            clarification,
            keys=interrupt_id,
            disabled=bool(answered),
            status="Answered. Continuing…" if answered else "",
        )
    if not answer:
        return False

    st.session_state[answer_key] = answer
    with slot.container(border=True):
        _render_question_card(
            clarification,
            keys=f"{interrupt_id}:answered",
            disabled=True,
            status=f"Answered: {answer}",
        )

    with st.chat_message("assistant"):
        stream_and_display_resume(
            clarification,
            st.empty(),
            kind=CLARIFICATION_KIND,
            custom_status=custom_status,
            answer=answer,
        )
    return True


def _render_pending_approval(
    approval: dict[str, Any],
    card: ApprovalCard,
    custom_status: Mapping[str, StatusRenderer] | None,
) -> bool:
    """Render the confirmation card and resume the turn once decided."""
    interrupt_id = str(approval.get("interrupt_id") or "")
    if not interrupt_id:
        return False
    if approval.get("actions"):
        return _render_pending_approval_batch(approval, card, custom_status)
    command = str(approval.get("command") or "")
    allowed = set(approval.get("allowed_decisions") or ("approve", "edit", "reject"))
    edit_key = f"approval_editing:{st.session_state.thread_id}:{interrupt_id}"
    decision_key = _decision_key(st.session_state.thread_id, interrupt_id)
    decided = str(st.session_state.get(decision_key) or "")

    # The card lives in a placeholder so a decision can redraw it in place as a
    # dead control: Streamlit keeps the widgets on screen while the resumed turn
    # streams, and a second click would abort that stream mid-flight.
    slot = st.empty()
    with slot.container(border=True):
        decision, edited_command, edit_clicked = _render_approval_card(
            approval,
            command,
            card,
            allowed=allowed,
            keys=interrupt_id,
            disabled=bool(decided),
            show_editor=bool(st.session_state.get(edit_key, False)),
            status=card.decision_status.get(decided, ""),
        )

    if edit_clicked:
        st.session_state[edit_key] = True
    if decision is None:
        return False

    st.session_state[decision_key] = decision
    decided_command = edited_command if decision == "edit" and edited_command else command
    with slot.container(border=True):
        _render_approval_card(
            approval,
            decided_command,
            card,
            allowed=allowed,
            keys=f"{interrupt_id}:decided",
            disabled=True,
            show_editor=False,
            status=card.decision_status.get(decision, ""),
        )

    with st.chat_message("assistant"):
        stream_and_display_resume(
            approval,
            st.empty(),
            kind=card.kind,
            custom_status=custom_status,
            decision=decision,
            edited_command=edited_command if decision == "edit" else None,
        )
    return True


def _render_pending_approval_batch(
    approval: dict[str, Any],
    card: ApprovalCard,
    custom_status: Mapping[str, StatusRenderer] | None,
) -> bool:
    """Review every command before resuming the single saved interrupt."""
    interrupt_id = approval["interrupt_id"]
    actions = approval["actions"]
    decision_key = _decision_key(st.session_state.thread_id, interrupt_id)
    submitted = st.session_state.get(decision_key)
    decisions = []
    labels = {"approve": "Run", "edit": "Edit", "reject": "Cancel"}
    slot = st.empty()
    with slot.container(border=True):
        st.subheader(card.heading)
        st.caption("Review each command, then submit all decisions to continue.")
        for index, action in enumerate(actions):
            command = str(action.get("command") or "")
            st.write(f"Command {index + 1}")
            st.code(command, language="bash")
            if description := action.get("description"):
                st.caption(description)
            if caption := card.format_limits(action.get("limits") or {}):
                st.caption(caption)
            if submitted:
                decisions.append(submitted[index])
                st.caption(card.decision_status.get(submitted[index]["decision"], ""))
                continue
            choice = st.selectbox(
                f"Decision for command {index + 1}",
                options=action.get("allowed_decisions") or ["approve", "edit", "reject"],
                format_func=labels.get,
                index=None,
                key=f"approval_choice:{st.session_state.thread_id}:{interrupt_id}:{index}",
            )
            decision = {"decision": choice}
            if choice == "edit":
                decision["edited_command"] = st.text_area(
                    "Edited command", value=command,
                    key=f"approval_command:{st.session_state.thread_id}:{interrupt_id}:{index}",
                    height=140,
                )
            decisions.append(decision)
        complete = all(
            item["decision"] and (
                item["decision"] != "edit" or item.get("edited_command", "").strip()
            ) for item in decisions
        )
        submit = st.button(
            "Submit decisions", type="primary",
            key=f"approval_submit:{st.session_state.thread_id}:{interrupt_id}",
            disabled=bool(submitted) or not complete,
        )
    if not submit or submitted or not complete:
        return False

    st.session_state[decision_key] = decisions
    # Remove the live controls before opening a stream; a second click would
    # otherwise rerun the page and cancel the resumed specialist.
    with slot.container(border=True):
        for action, decision in zip(actions, decisions):
            st.code(decision.get("edited_command", action["command"]), language="bash")
            st.caption(card.decision_status.get(decision["decision"], ""))
    with st.chat_message("assistant"):
        stream_and_display_resume(
            approval, st.empty(), kind=card.kind,
            custom_status=custom_status, decisions=decisions,
        )
    return True


def render_pending_interrupt(
    *,
    approval: ApprovalCard | None = None,
    custom_status: Mapping[str, StatusRenderer] | None = None,
) -> bool:
    """Render controls for the current thread's pending question or approval.

    ``approval`` is ``None`` for an application that registers no approval
    kind. A pending approval is then not drawn, because core has no kind name
    to resume it with. The question card needs no such argument, because
    ``ask_user`` is core's own.

    Args:
        approval: How to draw and resume the application's approval card.
        custom_status: Renderers for the application's own status events, by type.

    Returns:
        Whether a card, or a warning that it could not be restored, was drawn,
        so the page can skip its composer.
    """
    approvals = st.session_state.get("pending_approvals") or {}
    pending = approvals.get(st.session_state.thread_id)
    checked_threads = set(st.session_state.get("approval_checked_threads") or ())
    if (
        pending is None
        and _session_list("messages")
        and st.session_state.thread_id not in checked_threads
    ):
        try:
            pending = st.session_state.client.get_pending_interrupt(
                st.session_state.thread_id,
                provider=st.session_state.selected_provider,
                model=st.session_state.selected_model,
            )
        except AgentClientError as exc:
            st.warning(f"Unable to restore what this chat was waiting for: {exc}")
            return True
        else:
            # Cache a successful empty lookup, but let the next script run
            # retry a transient transport/server failure.
            checked_threads.add(st.session_state.thread_id)
            st.session_state.approval_checked_threads = checked_threads
            if isinstance(pending, dict):
                approvals = dict(approvals)
                approvals[st.session_state.thread_id] = pending
                st.session_state.pending_approvals = approvals

    if not isinstance(pending, dict):
        return False
    if pending.get("type") == "clarification_required":
        _render_pending_clarification(pending, custom_status)
        return True
    if pending.get("type") == "approval_required" and approval is not None:
        _render_pending_approval(pending, approval, custom_status)
        return True
    return False


def update_instruction_messages(snapshot):
    """Merge acceptance and delivery echoes into one transcript entry per ID.

    Args:
        snapshot: A ``run`` event, with its ``run_id`` and ``instructions``.
    """
    for item in snapshot.get("instructions", []):
        message = ChatMessage(
            id=f"steering:{snapshot['run_id']}:{item['id']}",
            type="human",
            content=item["text"],
            custom_data={
                "steering": {
                    **item,
                    "instruction_id": item["id"],
                    "run_id": snapshot["run_id"],
                }
            },
        )
        if not _replace_message_by_id(st.session_state.messages, message):
            st.session_state.messages.append(message)


def render_running_response(*, custom_status=None):
    """Mount only while a reader exists; the fragment never waits on HTTP.

    Args:
        custom_status: Renderers for the application's own status events, by type.
    """
    controller = get_stream_controller()
    if (
        controller.thread is not None
        and controller.thread_id == st.session_state.thread_id
    ):
        _render_response_fragment(custom_status=custom_status)


@st.fragment(run_every=0.25)
def _render_response_fragment(*, custom_status=None):
    """Redraw the live reply from the background reader's buffer, four times a second."""
    controller = get_stream_controller()
    view = controller.view
    custom_status = custom_status or {}
    # Ask once, before draining, whether the reader is still running: a
    # finished reader has pushed every event, so this redraw sees the final
    # state. Asked again later, a reader finishing mid-redraw would end the
    # reply with the state read before it (after Stop: "stopping", never
    # "Response stopped."). The next redraw ends it instead.
    running = controller.active
    with st.chat_message("assistant"):
        status = st.status(view.label, expanded=not view.complete)
        # This redraw runs four times a second, even when nothing new
        # arrived. Draw no empty slot to fill later in the same redraw: such a
        # slot can reach the browser on its own, and the answer and the step
        # lines then flicker. So the steps are collected first, then drawn.
        activity = ActivityLog(None, view.steps)
        for chunk in controller.drain():
            if isinstance(chunk, dict) and chunk.get("type") == "run":
                update_instruction_messages(chunk)
            elif isinstance(chunk, dict) and chunk.get("type") == "analysis_files":
                # This acknowledges the current turn. Only an explicit Files
                # panel selection grants a file to subsequent messages.
                continue
            elif is_status_chunk(chunk, custom_status):
                apply_status_chunk(activity, chunk, custom_status)
                view.label = chunk.get("label") or view.label
            elif is_artifact_chunk(chunk):
                view.artifacts.append(chunk)
            elif is_interrupt_chunk(chunk):
                view.interrupt = chunk
                pending = dict(st.session_state.get("pending_approvals") or {})
                pending[controller.thread_id] = chunk
                st.session_state.pending_approvals = pending
            elif isinstance(chunk, dict) and chunk.get("type") == "error":
                controller.error = chunk.get("content", "Response failed")
            else:
                view.text, view.complete = process_stream_chunk(
                    chunk,
                    st.session_state.client,
                    view.text,
                    view.complete,
                    None,
                    st.session_state.messages,
                    view.artifacts,
                    render=False,
                )
                if isinstance(chunk, ChatMessage) and chunk.type == "ai":
                    view.last_message = chunk
        view.steps = activity.steps
        for step in view.steps:
            status.markdown(activity_line(step))
        if view.text:
            finalize_streaming_message(
                st.container(),
                view.text,
                view.last_message.custom_data if view.last_message else {},
            )
        if controller.error:
            st.error(controller.error)
        # Read late, as the composer reads it just after this redraw. Read
        # early, the composer can switch on before this redraw reruns the page
        # for the new state, and that rerun drops a correction sent in between.
        run = controller.run
        labels = {
            "stopping": "Stopping…",
            "cancelled": "Stopped",
            "failed": "Failed",
            "paused": "Waiting for your answer",
        }
        record = {"steps": view.steps, "seconds": time.monotonic() - view.started}
        label = labels.get(
            run.get("state"),
            activity_summary(record)
            if not running and view.steps
            else view.label,
        )
        if controller.error or run.get("error"):
            display_state = "error"
        elif running:
            display_state = "running"
        else:
            display_state = "complete"
        status.update(label=label, state=display_state, expanded=not view.complete)
        if run.get("error"):
            st.error(run["error"])
        for instruction in run.get("instructions", []):
            st.caption(
                {
                    "received": "Received",
                    "applied": "Applied",
                    "not_applied": "Not applied",
                }[instruction["status"]]
                + ": "
                + instruction["text"]
            )
        if running and run.get("run_id"):
            if st.button(
                "Stop",
                disabled=run.get("state") not in {"preparing", "running"},
                key=f"stop:{run['run_id']}",
            ):
                try:
                    controller.run = st.session_state.client.stop_run(
                        controller.thread_id, run["run_id"]
                    )
                    st.rerun(scope="fragment")
                except AgentClientError as exc:
                    st.error(str(exc))

    if not running:
        if controller.error and view.resume_interrupt:
            pending = dict(st.session_state.get("pending_approvals") or {})
            pending[controller.thread_id] = view.resume_interrupt
            st.session_state.pending_approvals = pending
            interrupt_id = view.resume_interrupt["interrupt_id"]
            st.session_state.pop(
                _decision_key(controller.thread_id, interrupt_id), None
            )
            st.session_state.pop(_answer_key(controller.thread_id, interrupt_id), None)
        if controller.error or run.get("error"):
            st.session_state.messages.append(
                ChatMessage(
                    id=f"failed:{run['run_id']}" if run.get("run_id") else None,
                    type="ai",
                    content=controller.error or run["error"],
                    custom_data={"run_status": "failed"},
                )
            )
        if view.text and not view.complete:
            st.session_state.messages.append(
                ChatMessage(
                    type="ai",
                    content=view.text,
                    custom_data={
                        "run_status": run.get("state"),
                        "artifacts": _newest_per_workspace_file(view.artifacts),
                    },
                )
            )
        if run.get("state") == "cancelled":
            st.session_state.messages.append(
                ChatMessage(
                    id=f"stopped:{run['run_id']}",
                    type="ai",
                    content="Response stopped.",
                    custom_data={"run_status": "cancelled"},
                )
            )
        if view.interrupt:
            pending = dict(st.session_state.get("pending_activity") or {})
            pending[controller.thread_id] = {
                "steps": view.steps,
                "seconds": time.monotonic() - view.started,
            }
            st.session_state.pending_activity = pending
        elif view.steps:
            for message in reversed(st.session_state.messages):
                if isinstance(message, ChatMessage) and message.type == "ai":
                    message.custom_data["activity"] = record
                    break
        refresh = st.session_state.setdefault("filesystem_refresh", {})
        refresh[controller.thread_id] = refresh.get(controller.thread_id, 0) + 1
        controller.thread = None
        st.rerun(scope="app")
    state = (run.get("run_id"), run.get("state"))
    if run and st.session_state.get("composer_run_state") != state:
        st.session_state.composer_run_state = state
        st.rerun(scope="app")
