"""Thinking levels: a per-delegation tool budget and the turn's own level."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from deepagents.backends import StateBackend
from deepagents.middleware.subagents import CompiledSubAgent, SubAgentMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.agents.specialist_outcome import (
    TOOL_BUDGET_SPENT,
    ReportWhenToolsRunOutMiddleware,
    SpecialistOutcomeMiddleware,
)
from juena_core.agents.thinking_level import (
    LEVEL_BUDGET_REFUSAL,
    LEVEL_SPENT_KEY,
    Level,
    LevelBudgetMiddleware,
    TurnLevelMiddleware,
    recorded_turn_level,
)
from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
from juena_core.schema.agents import SpecialistReport
from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext

RESERVE = ReportWhenToolsRunOutMiddleware.REPORT_RESERVE


@pytest.fixture(autouse=True)
def store(tmp_path):
    value = ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl")
    set_artifact_store_for_tests(value)
    yield value
    set_artifact_store_for_tests(None)


def _context(level: str | None) -> RuntimeModelContext:
    return RuntimeModelContext(provider="blablador", model="fixture", level=level)


def _levels(balanced: int, deep: int) -> dict[str, Level]:
    return {
        "balanced": Level("Balanced", balanced, "Stop once the facts are supported."),
        "deep": Level("Deep", deep, "Cross-check material claims."),
    }


def _call(name: str, call_id: str, **args) -> dict:
    return {"name": name, "args": args, "id": call_id}


def _lookups(prefix: str, count: int) -> AIMessage:
    return AIMessage("", tool_calls=[_call("lookup_value", f"{prefix}-{n}") for n in range(count)])


def _report_call() -> AIMessage:
    return AIMessage("", tool_calls=[_call(
        "SpecialistReport", "structured-report",
        status="completed", finding="The value is 17.", evidence=["Direct evidence"],
    )])


class _Scripted(FakeMessagesListChatModel):
    """Replays fixed replies and keeps every prompt it was sent."""

    prompts: list = []

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        self.prompts.append(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)


class _ResearchUntilTold(FakeMessagesListChatModel):
    """Researches on every call until told the budget is spent, then reports.

    Decides from the prompt alone, so concurrent runs can share it.
    """

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        if messages[-1].content == TOOL_BUDGET_SPENT:
            reply = _report_call()
        else:
            reply = AIMessage("", tool_calls=[_call("lookup_value", f"lookup-{uuid4()}")])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _specialist(model, levels, *, tool_call_limit: int = 150, checkpointer=None, tools=()):
    """A specialist with the budget middleware in the order core builds it."""

    executed: list[str] = []

    @tool
    def lookup_value() -> str:
        """Return the stored value."""
        executed.append("lookup")
        return "17"

    agent = create_agent(
        model=model,
        tools=[lookup_value, *tools],
        response_format=ToolStrategy(SpecialistReport),
        middleware=[
            SpecialistOutcomeMiddleware(specialist_name="specialist"),
            LevelBudgetMiddleware(levels),
            ReportWhenToolsRunOutMiddleware(tool_call_limit, levels),
            ToolCallLimitMiddleware(run_limit=tool_call_limit, exit_behavior="continue"),
        ],
        context_schema=RuntimeModelContext,
        checkpointer=checkpointer,
    )
    return agent, executed


def test_a_batch_crossing_the_budget_runs_only_the_calls_with_slots() -> None:
    """Two calls, then a batch of twelve against a budget of thirteen: eleven
    of the batch run, the twelfth is refused under its own ID, and the run
    still ends in a verified report."""
    model = _Scripted(responses=[_lookups("a", 2), _lookups("b", 12), _report_call()], prompts=[])
    agent, executed = _specialist(model, _levels(balanced=RESERVE + 3, deep=150))

    result = agent.invoke({"messages": [HumanMessage("Find the value.")]}, context=_context("balanced"))

    assert len(executed) == RESERVE + 3
    replies = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    by_id: dict[str, list[ToolMessage]] = {}
    for reply in replies:
        by_id.setdefault(reply.tool_call_id, []).append(reply)
    assert all(len(answers) == 1 for answers in by_id.values())
    assert [m.tool_call_id for m in replies if m.content == LEVEL_BUDGET_REFUSAL] == ["b-11"]
    assert model.prompts[-1][-1].content == TOOL_BUDGET_SPENT
    assert "STATUS: VERIFIED" in result["messages"][-1].content


def test_a_call_another_limiter_answered_is_neither_counted_nor_answered_again() -> None:
    middleware = LevelBudgetMiddleware(_levels(balanced=3, deep=150))
    state = {
        "messages": [
            HumanMessage("Find it."),
            AIMessage("", tool_calls=[
                _call("lookup_value", "c-1"), _call("tavily_search", "c-2"),
                _call("ask_user", "c-3", question="Which?"), _call("lookup_value", "c-4"),
                _call("lookup_value", "c-5"),
            ]),
            ToolMessage("Tool call limit exceeded.", tool_call_id="c-2", name="tavily_search", status="error"),
        ],
        LEVEL_SPENT_KEY: 1,
    }

    class _Runtime:
        context = _context("balanced")

    update = middleware.after_model(state, _Runtime())

    # c-2 was answered, ask_user is exempt: c-1 and c-4 take the last two slots.
    assert update[LEVEL_SPENT_KEY] == 3
    assert [(m.tool_call_id, m.content) for m in update["messages"]] == [("c-5", LEVEL_BUDGET_REFUSAL)]


@pytest.mark.asyncio
async def test_concurrent_levels_on_one_compiled_graph_keep_their_own_budgets() -> None:
    """One compiled graph serves every request: the budget is read per call,
    never set on the graph. No level keeps the stack's own limit."""
    agent, _ = _specialist(
        _ResearchUntilTold(responses=[AIMessage("unused")]),
        _levels(balanced=RESERVE + 2, deep=RESERVE + 5),
        tool_call_limit=RESERVE + 3,
    )

    async def run(level):
        result = await agent.ainvoke({"messages": [HumanMessage("Find the value.")]}, context=_context(level))
        lookups = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.content == "17"]
        assert "STATUS: VERIFIED" in result["messages"][-1].content
        return len(lookups)

    # Deep's budget is larger than the static limit, which stays the ceiling.
    assert await asyncio.gather(run("balanced"), run("deep"), run(None)) == [2, 3, 3]


def test_the_level_strategy_is_added_to_the_system_prompt_only_with_a_level() -> None:
    def system_text(level):
        model = _Scripted(responses=[_report_call()], prompts=[])
        agent, _ = _specialist(model, _levels(balanced=40, deep=150))
        agent.invoke({"messages": [HumanMessage("Find the value.")]}, context=_context(level))
        first = model.prompts[0][0]
        return first.text if isinstance(first, SystemMessage) else ""

    assert "## How hard to work on this task: Deep\n\nCross-check material claims." in system_text("deep")
    assert "How hard to work" not in system_text(None)


@pytest.mark.asyncio
async def test_a_paused_delegation_keeps_its_level_and_spend_and_the_next_starts_fresh() -> None:
    """Deep -> clarification -> resume without a level, as the UI sends it.
    The server recovers the turn's level; the paused specialist keeps what it
    spent; the next delegation starts from zero."""
    seen: list[tuple[str | None, int]] = []

    class Record(AgentMiddleware):
        async def awrap_model_call(self, request, handler):  # noqa: ANN001
            seen.append((request.runtime.context.level, request.state.get(LEVEL_SPENT_KEY, 0)))
            return await handler(request)

    @tool
    def lookup_value() -> str:
        """Return the stored value."""
        return "17"

    specialist = create_agent(
        _Scripted(responses=[
            _lookups("a", 3),
            AIMessage("", tool_calls=[_call("ask_user", "ask-1", question="Which one?")]),
            AIMessage("first done"),
            _lookups("b", 1),
            AIMessage("second done"),
        ], prompts=[]),
        tools=[lookup_value, build_ask_user_tool("specialist")],
        middleware=[LevelBudgetMiddleware(_levels(balanced=40, deep=150)), Record()],
        context_schema=RuntimeModelContext,
    )
    supervisor = create_agent(
        _Scripted(responses=[
            AIMessage("", tool_calls=[_call("task", "t-1", description="one", subagent_type="spec")]),
            AIMessage("", tool_calls=[_call("task", "t-2", description="two", subagent_type="spec")]),
            AIMessage("all done"),
        ], prompts=[]),
        tools=[],
        middleware=[
            TurnLevelMiddleware(),
            SubAgentMiddleware(backend=StateBackend, subagents=[
                CompiledSubAgent(name="spec", description="A specialist.", runnable=specialist),
            ]),
        ],
        context_schema=RuntimeModelContext,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "thread-1"}}

    await supervisor.ainvoke({"messages": [HumanMessage("Go.")]}, config, context=_context("deep"))
    pending = (await supervisor.aget_state(config)).interrupts
    assert len(pending) == 1

    level = recorded_turn_level(await supervisor.aget_state(config))
    assert level == "deep"
    result = await supervisor.ainvoke(
        Command(resume={pending[0].id: "the first"}), config, context=_context(level)
    )

    assert result["messages"][-1].content == "all done"
    # ask_user spends nothing; the resume keeps 3; the second task starts at 0.
    assert seen == [("deep", 0), ("deep", 3), ("deep", 3), ("deep", 0), ("deep", 1)]

    # The next turn records its own level, None included.
    await supervisor.ainvoke({"messages": [HumanMessage("Again.")]}, config, context=_context(None))
    assert recorded_turn_level(await supervisor.aget_state(config)) is None



def test_a_checkpointed_specialist_resets_its_spend_per_invocation_and_keeps_it_across_a_resume() -> None:
    """A specialist invoked directly on one thread, as an application may:
    each fresh invocation starts at zero, and a clarification resume keeps
    what the paused invocation spent."""
    seen: list[int] = []

    class Record(AgentMiddleware):
        def wrap_model_call(self, request, handler):  # noqa: ANN001
            seen.append(request.state.get(LEVEL_SPENT_KEY, 0))
            return handler(request)

    levels = _levels(balanced=RESERVE + 2, deep=150)
    model = _Scripted(responses=[
        _lookups("a", 1), _lookups("b", 1), _report_call(),
        _lookups("c", 1), AIMessage("", tool_calls=[_call("ask_user", "ask-1", question="Which one?")]),
        _lookups("d", 1), _report_call(),
    ], prompts=[])

    @tool
    def lookup_value() -> str:
        """Return the stored value."""
        return "17"

    agent = create_agent(
        model=model,
        tools=[lookup_value, build_ask_user_tool("specialist")],
        response_format=ToolStrategy(SpecialistReport),
        middleware=[
            SpecialistOutcomeMiddleware(specialist_name="specialist"),
            LevelBudgetMiddleware(levels),
            ReportWhenToolsRunOutMiddleware(150, levels),
            Record(),
        ],
        context_schema=RuntimeModelContext,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "specialist-thread"}}
    context = _context("balanced")

    agent.invoke({"messages": [HumanMessage("Find the value.")]}, config, context=context)
    agent.invoke({"messages": [HumanMessage("Find it again.")]}, config, context=context)
    [pending] = agent.get_state(config).interrupts
    result = agent.invoke(Command(resume={pending.id: "the first"}), config, context=context)

    # First: 0, 1, then the report at 2. Second, fresh: 0, 1 at the question,
    # 1 again after the resume, then the report at 2.
    assert seen == [0, 1, 2, 0, 1, 1, 2]
    assert model.prompts[2][-1].content == TOOL_BUDGET_SPENT
    assert model.prompts[-1][-1].content == TOOL_BUDGET_SPENT
    assert "STATUS: VERIFIED" in result["messages"][-1].content

@pytest.mark.asyncio
async def test_a_thread_from_before_levels_has_no_recorded_level() -> None:
    agent = create_agent(
        _Scripted(responses=[AIMessage("Hello.")], prompts=[]),
        tools=[],
        checkpointer=InMemorySaver(),
    )
    await agent.ainvoke({"messages": [HumanMessage("Hi.")]}, {"configurable": {"thread_id": "old"}})

    assert recorded_turn_level(await agent.aget_state({"configurable": {"thread_id": "old"}})) is None
    assert recorded_turn_level(await agent.aget_state({"configurable": {"thread_id": "never-used"}})) is None


def test_the_specialist_stack_has_the_level_budget_only_when_levels_are_given(configured) -> None:
    from juena_core.agents.specialist_runtime import build_specialist_backend, build_specialist_middleware

    def names(levels):
        stack = build_specialist_middleware(
            backend=build_specialist_backend(),
            summarizer_model=FakeMessagesListChatModel(responses=[AIMessage("summary")]),
            fallback_models=[],
            filesystem_tool_descriptions={},
            specialist_name="specialist",
            levels=levels,
        )
        return [type(m).__name__ for m in stack]

    with_levels = names(_levels(balanced=40, deep=150))
    assert with_levels.index("LevelBudgetMiddleware") < with_levels.index("ToolCallLimitMiddleware")
    assert "LevelBudgetMiddleware" not in names(None)
