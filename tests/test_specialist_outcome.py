"""The research package a specialist hands back, and what the server verifies."""

import io
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from PIL import Image

from juena_core.schema.agents import SpecialistReport
from juena_core.agents.specialist_outcome import (
    REPORT_REMINDER_KEY,
    ExecutionEvidenceMiddleware,
    SpecialistOutcomeMiddleware,
)
from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (12, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path):
    value = ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl")
    set_artifact_store_for_tests(value)
    yield value
    set_artifact_store_for_tests(None)


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(
        context=SimpleNamespace(user_id="user-a", thread_id="thread-a"),
        config={"run_id": "run-1"},
    )


def _state(**updates) -> dict:
    state = {
        "messages": [HumanMessage("Explain the result.")],
        "structured_response": SpecialistReport(
            status="completed",
            finding="Verified finding.",
            evidence=["Direct test evidence"],
        ),
    }
    state.update(updates)
    return state


def _package(middleware, state) -> str:
    update = middleware.after_agent(state, _runtime())
    assert update["structured_response"] is None
    return update["messages"][0].text


def test_progress_sentence_without_structured_report_fails_closed(store) -> None:
    """A run that died mid-sentence must not read as a result."""

    middleware = SpecialistOutcomeMiddleware(specialist_name="software-specialist")
    state = {
        "messages": [
            HumanMessage("Use JScatter to fit data and generate sas_fit.png."),
            AIMessage("Now let me check the jscatter skill documentation:"),
        ]
    }

    package = _package(middleware, state)

    assert "STATUS: UNVERIFIED" in package
    assert "returned no structured report" in package
    assert "Result artifacts delivered: none." in package
    assert "Do not report results, values, plots, or file names" in package
    # The stranded sentence must not be forwarded as if it were the answer.
    assert "Now let me check" not in package


def test_report_and_server_facts_travel_together(store) -> None:
    middleware = SpecialistOutcomeMiddleware(specialist_name="software-specialist")

    package = _package(middleware, _state())

    assert "<specialist_report>" in package and "</specialist_report>" in package
    assert "<verified_by_server>" in package and "</verified_by_server>" in package
    assert "Finding: Verified finding." in package
    assert "STATUS: VERIFIED" in package
    assert package.index("<specialist_report>") < package.index("<verified_by_server>")


def test_a_run_where_every_command_failed_is_unverified(store) -> None:
    middleware = SpecialistOutcomeMiddleware(specialist_name="software-specialist")
    state = _state(
        execution_events=[
            {"graph_run_id": "run-1", "command": "python run.py", "status": "failed", "exit_code": 1}
        ],
    )

    failed = _package(middleware, state)
    state["execution_events"].append(
        {"graph_run_id": "run-1", "command": "python run.py", "status": "completed", "exit_code": 0}
    )
    recovered = _package(middleware, state)

    assert "STATUS: UNVERIFIED" in failed
    assert "Every execution in this run failed" in failed
    # A failed first attempt followed by a successful retry is a success.
    assert "STATUS: VERIFIED" in recovered
    assert "failed (exit 1), completed (exit 0)" in recovered


def test_a_refused_export_alone_does_not_condemn_the_run(store) -> None:
    """`skipped` never reached the worker, so it is not a failed command."""

    middleware = SpecialistOutcomeMiddleware(specialist_name="software-specialist")
    state = _state(
        execution_events=[
            {"graph_run_id": "run-1", "command": "base64 /workspace/outputs/p.png", "status": "skipped", "exit_code": 0}
        ],
    )

    package = _package(middleware, state)

    assert "STATUS: VERIFIED" in package
    assert "Every execution in this run failed" not in package


def test_only_artifacts_from_this_run_are_reported(store) -> None:
    middleware = SpecialistOutcomeMiddleware(specialist_name="software-specialist")
    store.register_artifact(
        user_id="user-a",
        thread_id="thread-a",
        run_id="old",
        filename="earlier.png",
        content=_png(),
    )
    baseline = middleware.before_agent({}, _runtime())
    state = _state(**baseline)

    before = _package(middleware, state)
    store.register_artifact(
        user_id="user-a",
        thread_id="thread-a",
        run_id="run-1",
        filename="sas_fit.png",
        content=_png(),
    )
    after = _package(middleware, state)

    assert "Result artifacts delivered: none." in before
    assert "sas_fit.png (image" in after
    assert "earlier.png" not in after


def test_undelivered_output_is_reported_and_left_for_the_root(store) -> None:
    middleware = SpecialistOutcomeMiddleware(specialist_name="software-specialist")
    store.note_undelivered("user-a", "thread-a", "fit.png", "invalid PNG")

    package = _package(middleware, _state())

    assert "Produced but NOT delivered" in package
    assert "fit.png: invalid PNG" in package
    assert "fit.png was not delivered: invalid PNG" in package
    # Peeked, never drained: the root response boundary still owns delivery.
    assert store.drain_undelivered("user-a", "thread-a") == [("fit.png", "invalid PNG")]


def test_blocked_status_is_passed_through_rather_than_failed(store) -> None:
    middleware = SpecialistOutcomeMiddleware(specialist_name="neutron-research-specialist")
    state = _state(
        structured_response=SpecialistReport(
            status="blocked",
            finding="The staged file has no q column.",
        )
    )

    package = _package(middleware, state)

    assert "STATUS: VERIFIED" in package
    assert "Status: blocked" in package


def test_real_agent_delivers_the_package_as_its_final_message(store) -> None:
    """Clearing `structured_response` must route the package through the message path."""

    class _ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    agent = create_agent(
        model=_ToolModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "SpecialistReport",
                            "args": {
                                "status": "completed",
                                "finding": "Verified finding.",
                                "evidence": ["Direct evidence"],
                                "actions": [],
                                "limitations": [],
                            },
                            "id": "structured-report",
                        }
                    ],
                )
            ]
        ),
        tools=[],
        response_format=ToolStrategy(SpecialistReport),
        middleware=[SpecialistOutcomeMiddleware(specialist_name="specialist")],
    )

    result = agent.invoke({"messages": [("user", "Explain the result.")]})

    assert result["structured_response"] is None
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    assert "Finding: Verified finding." in final.text
    assert "STATUS: VERIFIED" in final.text


class _ScriptedModel(FakeMessagesListChatModel):
    """Replays fixed replies in order and counts how often it was called."""

    calls: int = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return super()._generate(messages, stop, run_manager, **kwargs)


def _report_call() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "SpecialistReport",
                "args": {"status": "completed", "finding": "The value is 17.", "evidence": ["Direct evidence"]},
                "id": "structured-report",
            }
        ],
    )


@tool
def lookup_value() -> str:
    """Return the stored value."""
    return "17"


def _specialist_agent(model, *extra_middleware):
    # A real specialist always has tools. Without any, LangChain itself keeps
    # calling the model until a structured response appears.
    return create_agent(
        model=model,
        tools=[lookup_value],
        response_format=ToolStrategy(SpecialistReport),
        middleware=[SpecialistOutcomeMiddleware(specialist_name="specialist"), *extra_middleware],
    )


def _reminders(result) -> list:
    return [m for m in result["messages"] if m.additional_kwargs.get(REPORT_REMINDER_KEY)]


def test_plain_text_answer_gets_one_reminder_and_then_reports(store) -> None:
    model = _ScriptedModel(responses=[AIMessage("The value is 17."), _report_call()])

    result = _specialist_agent(model).invoke({"messages": [("user", "What is the value?")]})

    assert len(_reminders(result)) == 1
    assert model.calls == 2
    assert "STATUS: VERIFIED" in result["messages"][-1].text
    assert "Finding: The value is 17." in result["messages"][-1].text


def test_a_second_plain_answer_still_fails_closed(store) -> None:
    model = _ScriptedModel(
        responses=[AIMessage("First plain answer."), AIMessage("Second plain answer."), _report_call()]
    )

    result = _specialist_agent(model).invoke({"messages": [("user", "What is the value?")]})

    assert len(_reminders(result)) == 1
    assert model.calls == 2  # the report that would come third is never requested
    final = result["messages"][-1].text
    assert "STATUS: UNVERIFIED" in final
    assert "returned no structured report" in final


def test_the_call_budget_still_bounds_the_reminder(store) -> None:
    """The reminder's extra model call goes through the call limit like any other."""

    model = _ScriptedModel(responses=[AIMessage("Plain answer."), _report_call()])
    limit = ModelCallLimitMiddleware(run_limit=1, exit_behavior="end")

    result = _specialist_agent(model, limit).invoke({"messages": [("user", "What is the value?")]})

    assert model.calls == 1
    assert "STATUS: UNVERIFIED" in result["messages"][-1].text


def test_a_report_on_the_first_call_gets_no_reminder(store) -> None:
    model = _ScriptedModel(responses=[_report_call()])

    result = _specialist_agent(model).invoke({"messages": [("user", "What is the value?")]})

    assert _reminders(result) == []
    assert model.calls == 1


def _execution(run_id: str, status: str, exit_code: int) -> dict:
    return {
        "graph_run_id": run_id,
        "command": f"run {run_id}",
        "status": status,
        "exit_code": exit_code,
    }


def test_root_evidence_is_scoped_to_each_of_two_consecutive_turns(store) -> None:
    middleware = ExecutionEvidenceMiddleware(agent_name="vitess")
    first_runtime = SimpleNamespace(
        context={"user_id": "user-a", "thread_id": "thread-a"},
        config={"run_id": "graph-one"},
    )
    second_runtime = SimpleNamespace(
        context={"user_id": "user-a", "thread_id": "thread-a"},
        config={"run_id": "graph-two"},
    )
    first_event = _execution("graph-one", "completed", 0)
    second_event = _execution("graph-two", "failed", 7)

    first = middleware.after_agent(
        {
            "messages": [AIMessage("first answer")],
            "execution_events": [first_event],
        },
        first_runtime,
    )
    second = middleware.after_agent(
        {
            "messages": [
                first["messages"][0],
                HumanMessage("run the second one"),
                AIMessage("second answer"),
            ],
            # A checkpointed list reducer retains the first turn.
            "execution_events": [first_event, second_event],
        },
        second_runtime,
    )

    first_text = first["messages"][0].text
    second_text = second["messages"][0].text
    assert "completed (exit 0)" in first_text
    assert "failed (exit 7)" in second_text
    assert "completed (exit 0)" not in second_text
    assert second_text.count("<verified_by_server>") == 1


def test_root_evidence_does_not_relabel_an_old_run_as_current(store) -> None:
    middleware = ExecutionEvidenceMiddleware()
    update = middleware.after_agent(
        {
            "messages": [AIMessage("ordinary answer")],
            "execution_events": [_execution("old-run", "completed", 0)],
        },
        SimpleNamespace(context={}, config={"run_id": "new-run"}),
    )

    assert update is None


@pytest.mark.asyncio
async def test_checkpointed_execution_history_is_filtered_on_real_consecutive_turns(
    store,
) -> None:
    class _ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
            return self

    class _ExecutionWriter(AgentMiddleware):
        async def awrap_tool_call(self, request, handler):  # noqa: ANN001, ANN202
            result = await handler(request)
            message = result if isinstance(result, ToolMessage) else None
            graph_run_id = str(request.runtime.execution_info.run_id)
            event = _execution(
                graph_run_id,
                "completed" if request.tool_call["args"]["succeed"] else "failed",
                0 if request.tool_call["args"]["succeed"] else 9,
            )
            update = getattr(result, "update", None)
            merged = dict(update) if isinstance(update, dict) else {}
            if message is not None:
                merged["messages"] = [message]
            merged["execution_events"] = [event]
            return replace(result, update=merged) if isinstance(result, Command) else Command(
                update=merged
            )

    @tool
    def execute(succeed: bool) -> str:
        """Execute one measured operation."""

        return "done" if succeed else "failed"

    def call(succeed: bool, call_id: str) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "execute",
                    "args": {"succeed": succeed},
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        )

    agent = create_agent(
        model=_ToolModel(
            responses=[
                call(True, "first-call"),
                AIMessage("first answer"),
                call(False, "second-call"),
                AIMessage("second answer"),
            ]
        ),
        tools=[execute],
        middleware=[_ExecutionWriter(), ExecutionEvidenceMiddleware(agent_name="vitess")],
        context_schema=dict,
        checkpointer=InMemorySaver(),
    )
    thread = "two-execution-turns"
    first_run = uuid4()
    second_run = uuid4()
    first = await agent.ainvoke(
        {"messages": [HumanMessage("first")]},
        {"configurable": {"thread_id": thread}, "run_id": first_run},
        context={"user_id": "user-a", "thread_id": thread},
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage("second")]},
        {"configurable": {"thread_id": thread}, "run_id": second_run},
        context={"user_id": "user-a", "thread_id": thread},
    )

    assert "completed (exit 0)" in first["messages"][-1].text
    assert "failed (exit 9)" in second["messages"][-1].text
    assert "completed (exit 0)" not in second["messages"][-1].text


class _ToolHungryModel(FakeMessagesListChatModel):
    """Calls `lookup_value` whenever it is offered, like a model that keeps
    researching; it can only report when no other tool is bound."""

    offered: list[list[str]] = []
    last_prompts: list[str] = []

    def bind_tools(self, tools, **kwargs):
        self.offered.append([getattr(t, "name", None) or t["function"]["name"] for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult

        self.last_prompts.append(str(messages[-1].content))
        if "lookup_value" in self.offered[-1]:
            reply = AIMessage(content="", tool_calls=[
                {"name": "lookup_value", "args": {}, "id": f"lookup-{len(self.offered)}"}
            ])
        else:
            reply = _report_call()
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_a_spent_tool_budget_ends_in_a_report_not_an_empty_run() -> None:
    """With no model-call cap, the tool budget bounds a specialist. Once it is
    spent, the next call may only submit the report, so the run ends with what
    the specialist found instead of looping on refused tools."""
    from langchain.agents.middleware import ToolCallLimitMiddleware

    from juena_core.agents.specialist_outcome import (
        TOOL_BUDGET_SPENT,
        ReportWhenToolsRunOutMiddleware,
    )

    limit = ReportWhenToolsRunOutMiddleware.REPORT_RESERVE + 2  # two research calls
    model = _ToolHungryModel(responses=[AIMessage(content="unused")], offered=[], last_prompts=[])
    agent = _specialist_agent(
        model,
        ReportWhenToolsRunOutMiddleware(tool_call_limit=limit),
        ToolCallLimitMiddleware(run_limit=limit, exit_behavior="continue"),
    )

    result = agent.invoke({"messages": [HumanMessage(content="Find the value.")]})

    tool_replies = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.content for m in tool_replies if m.name == "lookup_value"] == ["17", "17"]
    # The report is not refused by the tool limit it was forced to respect.
    assert not any("limit exceeded" in str(m.content) for m in tool_replies)
    assert model.offered[-1] == ["SpecialistReport"]
    assert model.last_prompts[-1] == TOOL_BUDGET_SPENT
    final = result["messages"][-1].content
    assert "STATUS: VERIFIED" in final
    assert "The value is 17." in final


def _lookup_call(n: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "lookup_value", "args": {}, "id": f"lookup-{n}"}])


def _filed_specialist(model):
    from deepagents.middleware.filesystem import FilesystemMiddleware

    from juena_core.agents.specialist_runtime import build_specialist_backend

    return _specialist_agent(model, FilesystemMiddleware(backend=build_specialist_backend()))


def test_a_researched_report_is_saved_to_findings_for_the_next_task() -> None:
    """The server keeps the report itself. Left to the supervisor to ask for a
    finding, after long research it often did not."""
    model = _ScriptedModel(responses=[*[_lookup_call(n) for n in range(3)], _report_call()])

    result = _filed_specialist(model).invoke(
        {"messages": [HumanMessage(content="Find the value.")], "files": {}}
    )

    note = result["files"]["/findings/the-value-is-17.md"]["content"]
    assert note.startswith("# The value is 17.")
    assert "the server did not verify it" in note
    assert "Status: completed" in note
    assert "## Objective\n\nFind the value." in note
    assert "## Evidence\n\n- Direct evidence" in note
    assert "Report saved for later work: /findings/the-value-is-17.md" in result["messages"][-1].content


def test_a_short_lookup_or_a_note_the_specialist_wrote_is_not_copied() -> None:
    short = _ScriptedModel(responses=[_lookup_call(0), _report_call()])
    wrote_own = _ScriptedModel(responses=[
        *[_lookup_call(n) for n in range(3)],
        AIMessage(content="", tool_calls=[{
            "name": "write_file", "id": "note",
            "args": {"file_path": "/findings/value.md", "content": "The value is 17."},
        }]),
        _report_call(),
    ])

    for model, expected in ((short, set()), (wrote_own, {"/findings/value.md"})):
        result = _filed_specialist(model).invoke(
            {"messages": [HumanMessage(content="Find the value.")], "files": {}}
        )
        assert {p for p in result["files"] if p.startswith("/findings/")} == expected
        assert "Report saved for later work" not in result["messages"][-1].content



def test_a_findings_write_the_budget_refused_still_gets_the_saved_report() -> None:
    """A requested write is not a written note. When the level budget refuses
    it, the server keeps its own copy, as it does when no note was asked for."""
    from deepagents.middleware.filesystem import FilesystemMiddleware

    from juena_core.agents.specialist_runtime import build_specialist_backend
    from juena_core.agents.thinking_level import LEVEL_BUDGET_REFUSAL, Level, LevelBudgetMiddleware
    from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext

    batch = AIMessage(content="", tool_calls=[
        *[{"name": "lookup_value", "args": {}, "id": f"lookup-{n}"} for n in range(3)],
        {"name": "write_file", "id": "note",
         "args": {"file_path": "/findings/requested.md", "content": "The value is 17."}},
    ])
    agent = create_agent(
        model=_ScriptedModel(responses=[batch, _report_call()]),
        tools=[lookup_value],
        response_format=ToolStrategy(SpecialistReport),
        middleware=[
            SpecialistOutcomeMiddleware(specialist_name="specialist"),
            FilesystemMiddleware(backend=build_specialist_backend()),
            LevelBudgetMiddleware({"balanced": Level("Balanced", 3, "Be brief.")}),
        ],
        context_schema=RuntimeModelContext,
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Find the value.")], "files": {}},
        context=RuntimeModelContext(provider="blablador", model="fixture", level="balanced"),
    )

    refusal = next(m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "note")
    assert refusal.content == LEVEL_BUDGET_REFUSAL
    assert {p for p in result["files"] if p.startswith("/findings/")} == {"/findings/the-value-is-17.md"}
    assert "Report saved for later work: /findings/the-value-is-17.md" in result["messages"][-1].content

def test_the_saved_report_crosses_back_to_the_supervisor() -> None:
    from juena_core.agents.delegation import SpecialistDelegate

    model = _ScriptedModel(responses=[*[_lookup_call(n) for n in range(3)], _report_call()])
    delegate = SpecialistDelegate(_filed_specialist(model), name="specialist")

    returned = delegate.invoke({"messages": [HumanMessage(content="Find the value.")], "files": {}})

    assert list(returned["files"]) == ["/findings/the-value-is-17.md"]
