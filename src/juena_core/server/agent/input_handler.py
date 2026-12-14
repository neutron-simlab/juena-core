"""Input preparation for one LangGraph agent run.

LangGraph resumes from its checkpoint automatically when invoked with the same
``thread_id``, so nothing here replays history; it only builds the config, the
runtime context and the single new human turn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from juena_core.log import get_logger
from juena_core.server.agent.registry import _normalize_provider_model
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext
from juena_core.server.chat.input_constants import (
    DISPLAY_ATTACHMENTS_KEY,
    DISPLAY_TEXT_KEY,
)
from juena_core.server.chat.input_types import UploadedAttachment
from juena_core.tracing import RunTracing, attach_tracing

logger = get_logger(__name__)

__all__ = ["AgentRunContext", "AgentInputHandler"]


class AgentRunContext(NamedTuple):
    """The per-run identity of an invocation, independent of its input.

    Attributes:
        config: The LangGraph config for the run, with tracing attached.
        context: The runtime context passed to the graph.
        run_id: The id of this run.
        thread_id: The conversation thread the run belongs to.
    """

    config: RunnableConfig
    context: RuntimeModelContext
    run_id: UUID
    thread_id: str


class AgentInputHandler:
    """Builds the config, context and input for one agent invocation."""

    @staticmethod
    def build_run_context(
        thread_id: str | None = None,
        user_id: str | None = None,
        run_id: UUID | None = None,
        provider: str | None = None,
        model: str | None = None,
        control: Any = None,
        level: str | None = None,
    ) -> AgentRunContext:
        """Build the config and runtime context for one agent run.

        Separate from :meth:`build_input` because staging uploaded files has to
        read the thread's existing state *before* the input is known, and that
        read needs the very same config the run will use.

        Args:
            thread_id: The conversation thread. None starts a new thread.
            user_id: The caller's id, from an authenticated principal. It
                scopes the artifact store, the memory namespace and every
                ownership check, so a missing one is a programming error, not a
                guest session.
            run_id: The id for this run. None generates one.
            provider: The model provider. None means the configured default.
            model: The model name. None means the provider's default.
            control: Handle for steering and stopping the live run, if any.
            level: The turn's thinking level. None means no level.

        Returns:
            The run's config, runtime context, run id and thread id.

        Raises:
            ValueError: ``user_id`` is missing.
        """

        return AgentInputHandler.build_traced_run_context(
            thread_id=thread_id,
            user_id=user_id,
            run_id=run_id,
            provider=provider,
            model=model,
            control=control,
            level=level,
        )[0]

    @staticmethod
    def build_traced_run_context(
        thread_id: str | None = None,
        user_id: str | None = None,
        run_id: UUID | None = None,
        provider: str | None = None,
        model: str | None = None,
        control: Any = None,
        level: str | None = None,
    ) -> tuple[AgentRunContext, RunTracing | None]:
        """:meth:`build_run_context`, plus what the tracing hook returned for the run.

        Core's chat endpoints use it to tell the application's tracer how the
        run ended. Same arguments and errors as :meth:`build_run_context`.

        Returns:
            The run context, and the hook's :class:`RunTracing` or None
            without a hook.
        """

        run_id = run_id or uuid4()
        thread_id = thread_id or str(uuid4())
        if not user_id:
            raise ValueError("A trusted authenticated user_id is required")
        provider, model = _normalize_provider_model(provider, model)

        configurable: dict[str, Any] = {
            "thread_id": thread_id,
            "user_id": user_id,
            "provider": provider,
            "model": model,
        }
        # New turns, resumes and interrupt reads all start here, so this is
        # the one place the application's tracer is attached.
        config, tracing = attach_tracing(
            RunnableConfig(configurable=configurable, run_id=run_id),
            thread_id=thread_id,
            user_id=user_id,
        )
        run = AgentRunContext(
            config=config,
            context=RuntimeModelContext(
                provider=provider,
                model=model,
                thread_id=thread_id,
                user_id=user_id,
                # The same id as `config`'s, carried where a subgraph can see
                # it. See RuntimeModelContext for why both are needed.
                run_id=str(run_id),
                control=control,
                level=level,
            ),
            run_id=run_id,
            thread_id=thread_id,
        )
        return run, tracing

    @staticmethod
    def build_input(
        user_input: str,
        *,
        message_override: str | None = None,
        initial_files: dict[str, Any | None] | None = None,
        display_attachments: Sequence[UploadedAttachment] | None = None,
    ) -> dict[str, Any]:
        """Build the graph input for one human turn.

        Only graph state channels belong here. ``thread_id`` and ``user_id`` are
        not channels of the agent's state schema, so LangGraph drops them and
        logs "Input channel ... not found" for each one on every invocation.
        They already travel in ``config.configurable`` and
        :class:`RuntimeModelContext`.

        When staged inputs replace the content, the model reads the manifest but
        the transcript must still show what the user typed. The checkpointer is
        the only store of message content, so the original text and the upload
        names ride along in ``additional_kwargs``, which LangChain serialises.
        ``langchain_to_chat_message`` unpacks them for both live streaming and
        history replay.

        Args:
            user_input: The text the user typed.
            message_override: Content the model reads instead, such as a
                staged-input manifest. None means the typed text.
            initial_files: The update for the graph's ``files`` channel. None
                leaves the files unchanged.
            display_attachments: Uploads to record on the message so the
                transcript can show them.

        Returns:
            The graph input: one human message and, if given, the file update.
        """

        display_kwargs: dict[str, Any] = {}
        if message_override is not None and message_override != user_input:
            display_kwargs[DISPLAY_TEXT_KEY] = user_input
        if display_attachments:
            display_kwargs[DISPLAY_ATTACHMENTS_KEY] = [
                attachment.display_metadata()
                for attachment in display_attachments
            ]

        input_data: dict[str, Any] = {
            "messages": [
                HumanMessage(
                    content=message_override or user_input,
                    additional_kwargs=display_kwargs,
                )
            ],
        }
        if initial_files is not None:
            input_data["files"] = initial_files
        return input_data
