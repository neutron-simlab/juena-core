"""Handlers for the LangGraph stream modes this server subscribes to.

Three modes are consumed:

``updates``   complete messages as each node finishes
``messages``  token chunks from LLM calls
``custom``    bounded status dictionaries written by an application's execution
              machinery. The stream processor forwards only the payload types
              the application declared, and rejects every other custom write.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessageChunk, BaseMessage
from langgraph.types import Interrupt, Overwrite

__all__ = [
    "is_subagent_namespace",
    "subagent_segment",
    "extract_update_messages",
    "extract_interrupts",
    "token_text",
]

# With subgraphs=True the namespace of a subagent contains a `tools:`-prefixed
# segment, because subagents are invoked through the parent's tool node. The
# supervisor streams under `()` and a subagent under `('tools:<task-uuid>',)`.
# The suffix is a task id, not a readable name, so there is nothing here worth
# showing the user.
_SUBAGENT_NAMESPACE_PREFIX = "tools:"


def is_subagent_namespace(node_path: Any) -> bool:
    """Whether a stream event originated inside a subagent rather than the supervisor.

    Args:
        node_path: The event's namespace; empty for the supervisor.

    Returns:
        True when any part of the namespace starts with ``tools:``.
    """

    if not node_path:
        return False
    return any(str(segment).startswith(_SUBAGENT_NAMESPACE_PREFIX) for segment in node_path)


def subagent_segment(node_path: Any) -> str | None:
    """The namespace segment that tells one running subagent from another.

    Two subagents started together run in separate tasks of the supervisor's
    tool node, so each has its own first ``tools:`` segment. Every event from
    inside one subagent, at any depth, shares it.

    Args:
        node_path: The event's namespace; empty for the supervisor.

    Returns:
        The first ``tools:`` segment, or None for the supervisor.
    """

    return next(
        (str(segment) for segment in node_path or () if str(segment).startswith(_SUBAGENT_NAMESPACE_PREFIX)),
        None,
    )


def extract_update_messages(event: dict[str, Any]) -> list[BaseMessage]:
    """Pull the messages out of an ``updates`` event payload.

    Args:
        event: An ``updates`` event, keyed by node name.

    Returns:
        The messages from every node, in order; interrupts are skipped.
    """

    new_messages: list[BaseMessage] = []

    for node, updates in (event or {}).items():
        if node == "__interrupt__":
            continue

        update_messages = (updates or {}).get("messages", [])
        if isinstance(update_messages, Overwrite):
            update_messages = update_messages.value
        if update_messages is None:
            continue
        if isinstance(update_messages, BaseMessage):
            new_messages.append(update_messages)
            continue
        if isinstance(update_messages, list):
            new_messages.extend(m for m in update_messages if isinstance(m, BaseMessage))

    return new_messages


def extract_interrupts(event: dict[str, Any]) -> list[Interrupt]:
    """Return structured LangGraph interrupts from one updates payload.

    Args:
        event: An ``updates`` event.

    Returns:
        The interrupts listed under ``__interrupt__``.
    """

    updates = (event or {}).get("__interrupt__", ())
    return [item for item in updates if isinstance(item, Interrupt)]


def token_text(event: tuple[BaseMessage, dict[str, Any]]) -> str | None:
    """Return the streamable text of a ``messages`` event, or None to skip it.

    Only ``AIMessageChunk`` carries answer text. ``.text`` yields the text
    blocks alone, so tool-call and reasoning blocks never reach the client.

    Args:
        event: A ``messages`` event: the message chunk and its metadata.

    Returns:
        The chunk's text, or None for a chunk that is not an AI chunk, is
        tagged ``skip_stream``, or has no text.
    """

    msg, metadata = event

    if "skip_stream" in (metadata or {}).get("tags", []):
        return None
    if not isinstance(msg, AIMessageChunk):
        return None

    return msg.text or None
