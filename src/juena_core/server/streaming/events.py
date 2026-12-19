"""SSE payload builders for the agent stream.

One place that knows the wire shape, so the frame format is not spelled out as
``f"data: {json.dumps(...)}"`` at a dozen call sites.

Event types on the wire:

``thread``   thread id, emitted once before any content
``token``    an incremental text chunk of the assistant's answer
``message``  a complete message (`ChatMessage` payload)
``status``   agent activity: thinking / researching / a tool call made / a tool
             result back
``error``    a failure the client should surface

Two more are raised by a paused graph and built through the interrupt-kind
registry in :mod:`juena_core.server.interrupts`: ``clarification_required``,
which core owns because ``ask_user`` is core's, and whatever kinds the
application registers.
"""

from __future__ import annotations

from typing import Any

from juena_core.schema.server import ChatMessage

__all__ = [
    "PHASE_THINKING",
    "PHASE_RESEARCHING",
    "PHASE_TOOL_CALL",
    "PHASE_TOOL",
    "PHASE_DONE",
    "thread_event",
    "token_event",
    "message_event",
    "status_event",
    "error_event",
    "clarification_required_event",
    "approval_required_event",
]

# Phases a client can render. `researching` means a subagent is working.
# `tool_call` is sent when a model calls a tool and `tool` when the result is
# back; both carry the call's `tool_call_id`, so a client can show one line per
# step and mark it finished in place. A step taken inside a specialist, and an
# application's custom event sent from one, also carries `agent`, the
# specialist's name, and `parent_tool_call_id`, the supervisor's `task` call
# that started it, so a client can list each specialist's steps under that call.
PHASE_THINKING = "thinking"
PHASE_RESEARCHING = "researching"
PHASE_TOOL_CALL = "tool_call"
PHASE_TOOL = "tool"
PHASE_DONE = "done"


def thread_event(thread_id: str) -> dict[str, Any]:
    """Build the event that tells the client which thread it is on.

    Args:
        thread_id: The conversation thread.

    Returns:
        The ``thread`` payload.
    """

    return {"type": "thread", "thread_id": thread_id}


def token_event(content: str) -> dict[str, Any]:
    """Build the event for one chunk of the answer text.

    Args:
        content: The text chunk.

    Returns:
        The ``token`` payload.
    """

    return {"type": "token", "content": content}


def message_event(message: ChatMessage) -> dict[str, Any]:
    """Build the event for one complete message.

    Args:
        message: The message to send.

    Returns:
        The ``message`` payload, with the message as JSON.
    """

    return {"type": "message", "content": message.model_dump(mode="json")}


def status_event(phase: str, label: str, **extra: Any) -> dict[str, Any]:
    """Build the event for one line of agent activity.

    Args:
        phase: One of the ``PHASE_*`` values.
        label: The line to show.
        **extra: More fields for the payload, such as ``tool_call_id``.

    Returns:
        The ``status`` payload.
    """

    return {"type": "status", "phase": phase, "label": label, **extra}


def error_event(content: str) -> dict[str, Any]:
    """Build the event for a failure the client should show.

    Args:
        content: The message to show.

    Returns:
        The ``error`` payload.
    """

    return {"type": "error", "content": content}


def clarification_required_event(interrupt_id: str, value: dict[str, Any]) -> dict[str, Any]:
    """Surface a question an agent raised with ``ask_user``.

    Args:
        interrupt_id: The pending interrupt's id.
        value: The interrupt's value: the question, who asked it, and any
            options.

    Returns:
        The ``clarification_required`` payload; options that are not strings
        are left out.
    """

    options = value.get("options")
    return {
        "type": "clarification_required",
        "interrupt_id": interrupt_id,
        "asked_by": value.get("asked_by") or "",
        "question": value.get("question") or "",
        "options": [item for item in options if isinstance(item, str)]
        if isinstance(options, list)
        else [],
    }


def approval_required_event(
    interrupt_id: str,
    value: dict[str, Any],
    *,
    extra_limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Surface a pending ``HumanInTheLoopMiddleware`` action for approval.

    The ``action_requests``/``review_configs`` shape is LangChain's, so the
    unpacking is shared here.

    Args:
        interrupt_id: The pending interrupt's id.
        value: The interrupt's value from the middleware.
        extra_limits: What the action is allowed to do, shown on the card.
            Only the application knows this (for example its sandbox's network
            and CPU limits); a fixed text here would be a false promise for
            any other application.

    Returns:
        The ``approval_required`` payload. A batch of several actions lists
        each one under ``actions``.
    """

    action_requests = value.get("action_requests") or []
    review_configs = value.get("review_configs") or []
    if len(action_requests) > 1:
        # Keep the single-command wire shape for existing clients. A batch
        # carries every action in the order the middleware expects decisions.
        return {
            "type": "approval_required",
            "interrupt_id": interrupt_id,
            "actions": [
                approval_required_event(
                    interrupt_id,
                    {
                        "action_requests": [action],
                        "review_configs": review_configs[index:index + 1],
                    },
                    extra_limits=extra_limits,
                )
                for index, action in enumerate(action_requests)
            ],
        }
    action = action_requests[0] if action_requests and isinstance(action_requests[0], dict) else {}
    review = review_configs[0] if review_configs and isinstance(review_configs[0], dict) else {}
    args = action.get("args") if isinstance(action.get("args"), dict) else {}
    description = action.get("description")
    if isinstance(description, str) and "\n\nTool:" in description:
        description = description.split("\n\nTool:", 1)[0]
    return {
        "type": "approval_required",
        "interrupt_id": interrupt_id,
        "action_name": action.get("name"),
        "command": args.get("command"),
        "description": description,
        "limits": {"timeout_seconds": args.get("timeout"), **(extra_limits or {})},
        "allowed_decisions": review.get("allowed_decisions") or [],
    }
