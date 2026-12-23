"""Shared middleware and backend assembly for supervisors and specialists."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from deepagents.backends import CompositeBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.memory import MemoryMiddleware
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from deepagents.middleware.summarization import create_summarization_middleware
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.exceptions import ModelError
from openai import RateLimitError

from juena_core.agents.backends import (
    FINDINGS_PREFIX,
    MEMORY_SOURCES,
    MEMORY_SYSTEM_PROMPT,
    SUPERVISOR_FILESYSTEM_TOOL_DESCRIPTIONS,
    FindingsStateBackend,
    ReadOnlyFilesystemBackend,
    ReadOnlyInputsStateBackend,
)
from juena_core.agents.delegation import AttachUserMessageMiddleware, with_delegation_boundary
from juena_core.agents.loop_guard import RepeatedToolCallMiddleware
from juena_core.agents.rate_limit import SkipBlockedModelMiddleware, blocked_seconds
from juena_core.agents.steering import SteeringMiddleware
from juena_core.agents.thinking_level import Level, LevelBudgetMiddleware, TurnLevelMiddleware
from juena_core.agents.specialist_outcome import (
    ReportWhenToolsRunOutMiddleware,
    SpecialistOutcomeMiddleware,
)
from juena_core.config import settings
from juena_core.llms_providers import (
    build_chat_model,
    get_available_providers,
    get_default_model,
)
from juena_core.log import get_logger
from juena_core.server.agent.runtime_model_middleware import RuntimeModelMiddleware

logger = get_logger(__name__)

__all__ = [
    "SUPERVISOR_MODEL_CALL_LIMIT",
    "SUPERVISOR_TOOL_CALL_LIMIT",
    "SPECIALIST_TOOL_CALL_LIMIT",
    "BACKGROUND_TOOL_CALL_LIMIT",
    "ASK_USER_CALL_LIMIT",
    "MODEL_MAX_RETRIES",
    "TOOL_MAX_RETRIES",
    "UNATTENDED_NOTICE",
    "SPECIALIST_TASK_DESCRIPTION",
    "PromptResourceError",
    "load_markdown",
    "has_authored_skills",
    "build_specialist_backend",
    "resilience_middleware",
    "build_fallback_models",
    "build_specialist_middleware",
    "build_supervisor_middleware",
]

SUPERVISOR_MODEL_CALL_LIMIT = 50
SUPERVISOR_TOOL_CALL_LIMIT = 100
SPECIALIST_TOOL_CALL_LIMIT = 150
# Specialists have no model-call cap: a larger model may need many calls to think.
# The tool budget bounds a run, and ReportWhenToolsRunOutMiddleware makes the
# specialist report once it is spent instead of ending with nothing.
# Background work gets a wider budget because nobody is watching a spinner.
# The application's wall-clock timeout remains the real bound.
BACKGROUND_TOOL_CALL_LIMIT = 400
# Questions allowed per graph invocation. A resume starts a new invocation.
ASK_USER_CALL_LIMIT = 3
# ModelRetryMiddleware owns retries for agent models, so those models are built
# with max_retries=0; otherwise every middleware attempt also retries in the SDK.
# They also stream, so the provider timeout bounds the gap between tokens rather
# than a whole long answer.
MODEL_MAX_RETRIES = 3
# How long those retries go on (1 + 2 + 4 s); a longer block outlasts them all.
_MODEL_RETRY_SECONDS = 7
# Pinned because an upstream default change must not silently change policy.
TOOL_MAX_RETRIES = 2

_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

UNATTENDED_NOTICE = (
    "You are running unattended, as a background job the user started and then "
    "carried on with their conversation. Nobody is watching this run: `ask_user` "
    "is not available to you here, and neither is an execution backend. Decide "
    "with the evidence you can gather, and put whatever you could not settle in "
    "`limitations` -- an honest gap there is worth far more than a guess, "
    "because the supervisor can act on it and cannot act on a guess.\n\n"
    "Your report is the deliverable. The `/findings/` rule is unchanged here: "
    "write a file only if this objective asked you to, and if it did, the file "
    "itself comes back with the report for whoever is delegated to next."
)

SPECIALIST_TASK_DESCRIPTION = """Delegate a substantive domain task to a specialist.
Give the specialist a self-contained objective with only the relevant user context and
saved preferences. Prefer one specialist; use more only for an explicit comparison or
clearly independent aspects that need different expertise. Resolve an ambiguous request
with ask_user before delegating rather than guessing on the user's behalf.

Every result arrives as a `<specialist_report>` block paired with a
`<verified_by_server>` block. The second block is written by the server from actual
execution evidence and the artifact store; it overrides anything the report claims.

Available specialist types:
{available_agents}
"""


class PromptResourceError(RuntimeError):
    """Raised when a required packaged prompt cannot be loaded."""


def load_markdown(package: str, filename: str) -> str:
    """Load one required Markdown resource and fail loudly when packaging is broken.

    Args:
        package: Package that ships the file.
        filename: File name inside the package.

    Returns:
        The text, ending in exactly one newline.

    Raises:
        PromptResourceError: The file is missing, unreadable or empty.
    """

    try:
        text = resources.files(package).joinpath(filename).read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        raise PromptResourceError(
            f"Unable to load prompt resource {package}:{filename}"
        ) from exc
    if not text.strip():
        raise PromptResourceError(f"Prompt resource {package}:{filename} is empty")
    return text.rstrip() + "\n"


def _valid_skill_file(skill_file: Path) -> bool:
    """Perform the minimum Agent Skills validation needed before enabling middleware."""

    try:
        text = skill_file.read_text(encoding="utf-8")
    except OSError:
        return False
    if not text.startswith("---\n"):
        return False
    try:
        _marker, frontmatter, body = text.split("---", 2)
        metadata = yaml.safe_load(frontmatter)
    except (ValueError, yaml.YAMLError):
        return False
    if not isinstance(metadata, dict):
        return False
    name = metadata.get("name")
    description = metadata.get("description")
    return bool(
        isinstance(name, str)
        and name == skill_file.parent.name
        and len(name) <= 64
        and _SKILL_NAME_RE.fullmatch(name)
        and isinstance(description, str)
        and description.strip()
        and len(description) <= 1024
        and body.strip()
    )


def has_authored_skills(skills_dir: Path | None) -> bool:
    """Return whether a specialist owns at least one valid `SKILL.md`.

    Args:
        skills_dir: Directory with one subdirectory per skill, or ``None``.

    Returns:
        Whether any subdirectory holds a `SKILL.md` that passes validation.
    """

    if skills_dir is None or not skills_dir.is_dir():
        return False
    return any(
        child.is_dir() and _valid_skill_file(child / "SKILL.md")
        for child in skills_dir.iterdir()
    )


def build_specialist_backend(
    *,
    repo_cache_root: Path | None = None,
    skills_dir: Path | None = None,
    workspace_writable: bool = False,
) -> CompositeBackend:
    """Build isolated staged-input, repository, and optional skill routes.

    Args:
        repo_cache_root: Directory served read-only at ``/repos/``; ``None``
            mounts no repositories.
        skills_dir: Directory served read-only at ``/skills/`` when it holds a
            valid skill.
        workspace_writable: Whether the specialist may write to ``/workspace/``.

    Returns:
        The specialist's composite backend.
    """

    routes: dict[str, Any] = {FINDINGS_PREFIX: FindingsStateBackend()}
    from juena_core.filesystem.service import get_filesystem
    if get_filesystem() is not None:
        from juena_core.filesystem.backend import ConversationBackend
        routes["/workspace/"] = ConversationBackend(writable=workspace_writable)
        routes["/inputs/"] = ConversationBackend(root="/inputs")
    if repo_cache_root is not None:
        routes["/repos/"] = ReadOnlyFilesystemBackend(
            root_dir=repo_cache_root,
            virtual_mode=True,
            label="read-only repository",
        )
    if has_authored_skills(skills_dir):
        routes["/skills/"] = ReadOnlyFilesystemBackend(
            root_dir=skills_dir,
            virtual_mode=True,
            label="read-only skill",
        )
    return CompositeBackend(
        default=ReadOnlyInputsStateBackend(), routes=routes,
        artifacts_root="/workspace/.scratch" if get_filesystem() is not None and workspace_writable else "/",
    )


def _may_pass_soon(error: Exception) -> bool:
    """Whether asking the same model again within a few seconds may help."""

    if isinstance(error, RateLimitError):
        return blocked_seconds(error) <= _MODEL_RETRY_SECONDS
    # LangChain's own rule for every other error.
    return not isinstance(error, ModelError) or error.is_retryable


def resilience_middleware(
    fallback_models: Sequence[Any],
    *,
    model_call_limit: int | None,
    tool_call_limit: int,
    ask_user_bound: bool = True,
) -> list[Any]:
    """Build retry, fallback, and per-invocation budget middleware in nesting order.

    ``model_call_limit=None`` leaves the number of model calls open; the tool
    budget still bounds the run.

    Args:
        fallback_models: Models to try, in order, when the primary fails.
        model_call_limit: Model calls allowed per invocation, or ``None``.
        tool_call_limit: Tool calls allowed per invocation.
        ask_user_bound: Whether to cap ``ask_user`` calls as well.

    Returns:
        The middleware, outermost first.
    """

    middleware: list[Any] = []
    if fallback_models:
        middleware.append(ModelFallbackMiddleware(*fallback_models))
    middleware.extend(
        [
            SkipBlockedModelMiddleware(),
            ModelRetryMiddleware(
                max_retries=MODEL_MAX_RETRIES, retry_on=_may_pass_soon, on_failure="error"
            ),
            ToolRetryMiddleware(max_retries=TOOL_MAX_RETRIES),
        ]
    )
    if model_call_limit is not None:
        middleware.append(
            ModelCallLimitMiddleware(run_limit=model_call_limit, exit_behavior="end")
        )
    middleware.append(
        ToolCallLimitMiddleware(run_limit=tool_call_limit, exit_behavior="continue")
    )
    if ask_user_bound:
        middleware.append(
            ToolCallLimitMiddleware(
                tool_name="ask_user",
                run_limit=ASK_USER_CALL_LIMIT,
                exit_behavior="continue",
            )
        )
    return middleware


def build_fallback_models(
    model_specs: Sequence[tuple[str, str]] | None = None,
) -> list[Any]:
    """Build ordered deployment fallbacks independently of the request model.

    Applications with a deliberate model order pass explicit ``(provider,
    model)`` pairs. Callers that omit them retain the provider-level fallback
    configured in :class:`CoreSettings`.

    Args:
        model_specs: ``(provider, model)`` pairs in fallback order; ``None``
            means the default model of ``FALLBACK_PROVIDER``.

    Returns:
        Streaming chat models for the pairs whose provider is configured.
    """

    if model_specs is None:
        fallback_provider = (settings().FALLBACK_PROVIDER or "").strip().lower()
        if not fallback_provider:
            return []
        fallback_model = get_default_model(fallback_provider)
        model_specs = ((fallback_provider, fallback_model),) if fallback_model else ()

    available = get_available_providers()
    fallback_models: list[Any] = []
    for provider, model in model_specs:
        provider = provider.strip().lower()
        model = model.strip()
        if not provider or not model:
            continue
        if not available.get(provider, False):
            logger.warning(
                "Fallback provider '%s' is not configured; skipping model '%s'",
                provider,
                model,
            )
            continue
        logger.info("Model fallback enabled: %s/%s", provider, model)
        fallback_models.append(
            build_chat_model(provider=provider, model=model, streaming=True, max_retries=0)
        )
    return fallback_models


def build_specialist_middleware(
    *,
    backend: BackendProtocol,
    summarizer_model: Any,
    fallback_models: Sequence[Any],
    filesystem_tool_descriptions: Mapping[str, str],
    specialist_name: str,
    skills_dir: Path | None = None,
    skills_label: str = "",
    filesystem_tools: tuple[str, ...] | list[str] | Literal["all"] | None = "all",
    execution_middleware: Sequence[Any] = (),
    interrupt_on: dict[str, Any] | None = None,
    unattended: bool = False,
    levels: Mapping[str, Level] | None = None,
) -> list[Any]:
    """Build the common specialist stack while keeping agent choices local.

    Execution middleware and its approval policy are an all-or-nothing pair.
    Unattended specialists receive neither that pair nor `ask_user`.

    `filesystem_tools` narrows what `FilesystemMiddleware` exposes. It defaults
    to every tool the backend supports (eight, including `execute` and
    `delete`): right for a research specialist that works in a workspace,
    wrong for one whose whole job is a conversation and a single validation
    call. A specialist given tools it will never use spends context on them
    and, on a weaker model, reaches for them. The middleware requires
    `read_file` in any list, so `None` (no filesystem middleware at all) is the
    only way to give none. Use it for a specialist that hands off through a
    typed state channel rather than a `/findings/` file: with no `write_file`
    anywhere in the agent, `read_file` has nothing to read.

    A bare string is rejected: `"read_file"` would otherwise be read as the
    tool names `r`, `e`, `a`, `d`, ...

    Args:
        backend: The specialist's backend, usually from
            :func:`build_specialist_backend`.
        summarizer_model: Model that summarizes the conversation when it grows
            too long.
        fallback_models: Models to try, in order, when the primary fails.
        filesystem_tool_descriptions: Tool name mapped to the description the
            model sees.
        specialist_name: Name used in the report and in steering.
        skills_dir: The specialist's skills directory, or ``None``.
        skills_label: Label for the specialist's skill source.
        filesystem_tools: Tool names to expose, ``"all"``, or ``None`` for no
            filesystem tools.
        execution_middleware: Middleware that runs commands; requires
            ``interrupt_on``.
        interrupt_on: Which tool calls need the user's approval; requires
            ``execution_middleware``.
        unattended: Whether the run is a background job with nobody to ask.
        levels: The application's thinking levels. When the run's context
            names one, its strategy and per-delegation tool budget apply. None
            leaves the stack without levels.

    Returns:
        The middleware, outermost first.

    Raises:
        ValueError: ``filesystem_tools`` is a bare string other than
            ``"all"``, only one of ``execution_middleware`` and
            ``interrupt_on`` is given, or an unattended specialist is given an
            execution backend.
    """

    if isinstance(filesystem_tools, str) and filesystem_tools != "all":
        raise ValueError(
            "filesystem_tools takes a list or tuple of tool names, \"all\", or "
            f"None -- not the bare string {filesystem_tools!r}, whose characters "
            "would each be read as a tool name"
        )

    has_execution = bool(execution_middleware)
    has_interrupt = interrupt_on is not None
    if has_execution != has_interrupt:
        raise ValueError(
            "execution_middleware and interrupt_on must be supplied together"
        )
    if unattended and (has_execution or has_interrupt):
        raise ValueError("unattended specialists cannot mount an execution backend")

    middleware: list[Any] = [
        SpecialistOutcomeMiddleware(specialist_name=specialist_name),
        SteeringMiddleware(specialist_name),
        RepeatedToolCallMiddleware(),
    ]
    if has_authored_skills(skills_dir):
        middleware.append(
            SkillsMiddleware(
                backend=backend,
                sources=[("/skills/", skills_label)],
            )
        )
    if filesystem_tools is not None:
        middleware.append(
            FilesystemMiddleware(
                backend=backend,
                custom_tool_descriptions=dict(filesystem_tool_descriptions),
                max_execute_timeout=settings().EXECUTE_TIMEOUT_SECONDS,
                tools="all" if filesystem_tools == "all" else list(filesystem_tools),
            )
        )
    tool_call_limit = (
        BACKGROUND_TOOL_CALL_LIMIT if unattended else SPECIALIST_TOOL_CALL_LIMIT
    )
    middleware.extend(
        [
            create_summarization_middleware(summarizer_model, backend),
            PatchToolCallsMiddleware(),
            # Before the static limiters: `after_model` hooks run in reverse,
            # so the level decision sees the calls they already refused.
            *([LevelBudgetMiddleware(levels)] if levels else []),
            ReportWhenToolsRunOutMiddleware(tool_call_limit, levels),
            *resilience_middleware(
                fallback_models,
                model_call_limit=None,
                tool_call_limit=tool_call_limit,
                ask_user_bound=not unattended,
            ),
        ]
    )
    if has_execution:
        middleware.extend(execution_middleware)
        middleware.append(HumanInTheLoopMiddleware(interrupt_on=interrupt_on))
    return middleware


def build_supervisor_middleware(
    *,
    backend: BackendProtocol,
    summarizer_model: Any,
    fallback_models: Sequence[Any],
    subagents: Sequence[dict[str, Any]],
    task_description: str = SPECIALIST_TASK_DESCRIPTION,
    extra: Sequence[Any] = (),
    memory_system_prompt: str = MEMORY_SYSTEM_PROMPT,
    model_call_limit: int = SUPERVISOR_MODEL_CALL_LIMIT,
    tool_call_limit: int = SUPERVISOR_TOOL_CALL_LIMIT,
    filesystem_tools: tuple[str, ...] | list[str] | Literal["all"] = "all",
) -> list[Any]:
    """Return the canonical supervisor middleware stack.

    `extra` is the only place an application adds its own middleware. It sits
    after `PatchToolCallsMiddleware` and before `RuntimeModelMiddleware`, so
    the rest of the nesting order stays fixed.

    `filesystem_tools` narrows what `FilesystemMiddleware` exposes, as on
    `build_specialist_middleware`, with the same default. A supervisor that
    works in a workspace wants all eight tools. One whose only way to run
    anything is a single trusted gateway wants neither `execute` nor `delete`:
    they cannot work against a `SupervisorStateBackend`, and `execute` is the
    tool a weaker model reaches for when it decides to run the domain binary
    itself, which that single gateway exists to prevent. There is no `None`
    here: a supervisor without `read_file` could not read the findings its own
    specialists write.

    Args:
        backend: The supervisor's backend, usually from
            :func:`~juena_core.agents.backends.build_supervisor_backend`.
        summarizer_model: Model that summarizes the conversation when it grows
            too long.
        fallback_models: Models to try, in order, when the primary fails.
        subagents: Specialist specs to delegate to.
        task_description: Description of the `task` tool the model sees.
        extra: The application's own middleware.
        memory_system_prompt: Prompt that wraps the user's saved memory.
        model_call_limit: Model calls allowed per invocation.
        tool_call_limit: Tool calls allowed per invocation.
        filesystem_tools: Tool names to expose, or ``"all"``.

    Returns:
        The middleware, outermost first.

    Raises:
        ValueError: ``filesystem_tools`` is a bare string other than ``"all"``.
    """

    if isinstance(filesystem_tools, str) and filesystem_tools != "all":
        raise ValueError(
            "filesystem_tools takes a list or tuple of tool names or \"all\" -- "
            f"not the bare string {filesystem_tools!r}, whose characters would "
            "each be read as a tool name"
        )

    return [
        # Records the turn's thinking level, which a resume reads back.
        TurnLevelMiddleware(),
        RepeatedToolCallMiddleware(),
        FilesystemMiddleware(
            backend=backend,
            custom_tool_descriptions=SUPERVISOR_FILESYSTEM_TOOL_DESCRIPTIONS,
            **({} if filesystem_tools == "all" else {"tools": list(filesystem_tools)}),
        ),
        MemoryMiddleware(
            backend=backend,
            sources=MEMORY_SOURCES,
            system_prompt=memory_system_prompt,
        ),
        SubAgentMiddleware(
            backend=backend,
            subagents=with_delegation_boundary(list(subagents)),
            system_prompt=None,
            task_description=task_description,
        ),
        AttachUserMessageMiddleware(),
        create_summarization_middleware(summarizer_model, backend),
        PatchToolCallsMiddleware(),
        *extra,
        SteeringMiddleware("supervisor"),
        RuntimeModelMiddleware(),
        *resilience_middleware(
            fallback_models,
            model_call_limit=model_call_limit,
            tool_call_limit=tool_call_limit,
        ),
    ]
