"""Thinking levels: how hard a specialist works on one delegation.

The application defines its levels, a tool budget and a strategy each, and
passes them to :func:`~juena_core.agents.specialist_runtime.build_specialist_middleware`.
A turn's level travels in :class:`RuntimeModelContext`. No level means the
agent works as it does without levels.

- :class:`TurnLevelMiddleware` (supervisor) records the turn's level in the
  checkpoint when the turn starts. A resume re-enters only the interrupted
  node, so the record stays, and the resume endpoint reads it back from the
  thread's snapshot with :func:`recorded_turn_level`. A sidebar change or a page reload therefore
  cannot change a paused turn.
- :class:`LevelBudgetMiddleware` (specialist) adds the level's strategy to the
  system prompt and enforces its tool budget. The budget is per delegation,
  including its clarification resumes. The spend is kept in a private,
  checkpointed channel: a fresh invocation sets it to zero, and a resume,
  which does not run ``before_agent`` again, keeps it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse
from langchain.agents.middleware.types import OmitFromInput, PrivateStateAttr
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from typing_extensions import NotRequired

from juena_core.runtime_context import _context_value

__all__ = [
    "LEVEL_BUDGET_REFUSAL",
    "LEVEL_SPENT_KEY",
    "TURN_LEVEL_KEY",
    "Level",
    "LevelBudgetMiddleware",
    "TurnLevelMiddleware",
    "level_for",
    "recorded_turn_level",
]

TURN_LEVEL_KEY = "turn_level"
LEVEL_SPENT_KEY = "level_spent"
#: Tools that do not spend the level budget. ``ask_user`` has its own cap.
EXEMPT_TOOLS = frozenset({"ask_user"})
LEVEL_BUDGET_REFUSAL = (
    "Not run: this task's research budget is spent. Submit the SpecialistReport "
    "now with what you have established, and list what you could not finish "
    "under limitations."
)


@dataclass(frozen=True, slots=True)
class Level:
    """One thinking level as a specialist applies it.

    Attributes:
        label: The name the model reads, such as "Balanced".
        tool_budget: Counted tool calls allowed per delegation. The report is
            forced ``ReportWhenToolsRunOutMiddleware.REPORT_RESERVE`` calls
            before it.
        strategy: How to work at this level, added to the system prompt.
    """

    label: str
    tool_budget: int
    strategy: str


def _context_level(runtime: Any) -> str | None:
    return _context_value(getattr(runtime, "context", None), "level")


def level_for(runtime: Any, levels: Mapping[str, Level] | None) -> Level | None:
    """Return the level the run's context names, or None when there is none.

    Args:
        runtime: The LangGraph runtime of the current call.
        levels: The application's levels by id.

    Returns:
        The level, or None when the context names no level or one that is not
        in ``levels``.
    """

    level_id = _context_level(runtime)
    if not levels or not level_id:
        return None
    return levels.get(level_id)


class TurnLevelState(AgentState):
    """The level the current turn started with; readable, not settable from input."""

    turn_level: NotRequired[Annotated[str | None, OmitFromInput]]


class TurnLevelMiddleware(AgentMiddleware):
    """Record the turn's level in the checkpoint when the turn starts.

    ``None`` is recorded too, so a turn without a level does not inherit the
    previous turn's.
    """

    state_schema = TurnLevelState

    def before_agent(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        """Record the level from the run's context.

        Args:
            state: The agent state.
            runtime: The LangGraph runtime.

        Returns:
            The state update.
        """
        return {TURN_LEVEL_KEY: _context_level(runtime)}

    async def abefore_agent(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        """Async version of :meth:`before_agent`.

        Args:
            state: The agent state.
            runtime: The LangGraph runtime.

        Returns:
            The state update.
        """
        return self.before_agent(state, runtime)


def recorded_turn_level(snapshot: Any) -> str | None:
    """Return the level the thread's current turn started with.

    Takes the snapshot rather than reading one, so a resume that also looks up
    its interrupt reads the checkpoint once.

    Args:
        snapshot: The thread's state, from ``aget_state``.

    Returns:
        The recorded level, or None for a turn without one, including every
        turn recorded before levels existed.
    """

    return (getattr(snapshot, "values", None) or {}).get(TURN_LEVEL_KEY)


class LevelBudgetState(AgentState):
    """Counted tool calls granted in this delegation."""

    level_spent: NotRequired[Annotated[int, PrivateStateAttr]]


class LevelBudgetMiddleware(AgentMiddleware):
    """Apply the context's level: its strategy, and its tool budget as a hard cap.

    After each model call, one ordered decision is made over the model's batch:
    the first calls that fit the remaining budget are granted, and every other
    counted call gets a refusal ``ToolMessage`` under its own ID. LangChain
    dispatches only calls without a ``ToolMessage``, so a refused call never
    runs. Calls another middleware already answered are skipped, so no ID gets
    two answers. The structured report is answered inside the model node, so it
    is never counted or refused.

    List this middleware before the static ``ToolCallLimitMiddleware``s:
    ``after_model`` hooks run in reverse order, so theirs run first.
    """

    state_schema = LevelBudgetState

    def __init__(self, levels: Mapping[str, Level], *, exempt_tools: frozenset[str] = EXEMPT_TOOLS) -> None:
        """Initialize the middleware.

        Args:
            levels: The application's levels by id.
            exempt_tools: Tool names that do not spend the budget.
        """
        super().__init__()
        self.levels = dict(levels)
        self.exempt_tools = exempt_tools

    def before_agent(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        """Start a fresh invocation with nothing spent.

        A delegation through ``task`` gets a fresh subgraph state anyway; a
        specialist invoked directly on a checkpointed thread would otherwise
        carry the previous invocation's spend.

        Args:
            state: The agent state.
            runtime: The LangGraph runtime.

        Returns:
            The state update.
        """
        return {LEVEL_SPENT_KEY: 0}

    async def abefore_agent(self, state: AgentState, runtime: Any) -> dict[str, Any]:
        """Async version of :meth:`before_agent`.

        Args:
            state: The agent state.
            runtime: The LangGraph runtime.

        Returns:
            The state update.
        """
        return self.before_agent(state, runtime)

    def _with_strategy(self, request: ModelRequest) -> ModelRequest:
        level = level_for(request.runtime, self.levels)
        if level is None:
            return request
        section = f"## How hard to work on this task: {level.label}\n\n{level.strategy}"
        blocks = list(request.system_message.content_blocks) if request.system_message else []
        if blocks:
            section = f"\n\n{section}"
        blocks.append({"type": "text", "text": section})
        return request.override(system_message=SystemMessage(content_blocks=blocks))

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Add the level's strategy to the system prompt.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.
        """
        return handler(self._with_strategy(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
    ) -> ModelResponse:
        """Async version of :meth:`wrap_model_call`.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.
        """
        return await handler(self._with_strategy(request))

    def after_model(self, state: AgentState, runtime: Any) -> dict[str, Any] | None:
        """Grant the batch's calls in order while the budget lasts; refuse the rest.

        Args:
            state: The agent state, ending with the model's message and any
                answers other middleware added to it.
            runtime: The LangGraph runtime.

        Returns:
            The new spend and the refusals, or None when nothing changed.
        """
        level = level_for(runtime, self.levels)
        if level is None:
            return None
        messages = state["messages"]
        for index in range(len(messages) - 1, -1, -1):
            if isinstance(messages[index], AIMessage):
                break
        else:
            return None
        answered = {m.tool_call_id for m in messages[index + 1:] if isinstance(m, ToolMessage)}
        spent = state.get(LEVEL_SPENT_KEY, 0)
        granted = 0
        refusals: list[ToolMessage] = []
        for call in messages[index].tool_calls:
            if call["id"] in answered or call["name"] in self.exempt_tools:
                continue
            if spent + granted < level.tool_budget:
                granted += 1
            else:
                refusals.append(
                    ToolMessage(
                        content=LEVEL_BUDGET_REFUSAL,
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )
                )
        if not granted and not refusals:
            return None
        update: dict[str, Any] = {LEVEL_SPENT_KEY: spent + granted}
        if refusals:
            update["messages"] = refusals
        return update

    async def aafter_model(self, state: AgentState, runtime: Any) -> dict[str, Any] | None:
        """Async version of :meth:`after_model`.

        Args:
            state: The agent state.
            runtime: The LangGraph runtime.

        Returns:
            The new spend and the refusals, or None when nothing changed.
        """
        return self.after_model(state, runtime)
