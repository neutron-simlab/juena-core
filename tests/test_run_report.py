"""What core tells the application's tracer when a chat run ends.

The tracer's callbacks see model and tool calls but not what the user saw: a
pause for an answer, a stop, a mapped provider failure, or the moment the first
answer text went out. The stream knows each, so it reports them through
``RunTracing.on_finished``. These tests drive the real HTTP routes.
"""

from __future__ import annotations

import asyncio
import io
import logging
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI, Request
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from test_steering import ScriptedModel

from juena_core import tracing
from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
from juena_core.log import RedactingFormatter, bind_log_context, current_request_id
from juena_core.server.api import endpoints
from juena_core.server.database.connection import get_db_session
from juena_core.server.run_control import RunRegistry
from juena_core.server.service import RequestLogContext
from juena_core.tracing import RunReport, RunTracing, configure_tracing, report_run

OWNER = UUID("00000000-0000-0000-0000-000000000001")


class ProviderError(Exception):
    pass


class FailingModel(ScriptedModel):
    """A chat model whose provider refuses every call."""

    async def _agenerate(self, *args, **kwargs):
        raise ProviderError("refused")

    def _generate(self, *args, **kwargs):
        raise ProviderError("refused")


def _map(exc: Exception) -> str | None:
    return "The provider refused." if isinstance(exc, ProviderError) else None


@pytest.fixture
def reports(monkeypatch):
    """Install a hook whose runs record their reports, with the request id seen."""

    monkeypatch.setattr(tracing, "_hook", None)
    seen: list[tuple[RunReport, str | None]] = []

    def hook(*, thread_id: str, user_id: str) -> RunTracing:
        return RunTracing(on_finished=lambda report: seen.append((report, current_request_id())))

    configure_tracing(hook)
    return seen


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    """An app serving ``graph`` through the real stream and resume routes."""

    async def ensure(session, user_id, thread_id, agent_id, **kwargs):
        return SimpleNamespace(thread_id=thread_id, updated_at=None)

    async def owned(session, user_id, thread_id, *, agent_id):
        return await ensure(session, user_id, thread_id, agent_id)

    async def prepare(*args, **kwargs):
        return None

    class Session:
        async def commit(self):
            pass

    async def session():
        yield Session()

    async def principal(request: Request):
        return SimpleNamespace(id=OWNER)

    monkeypatch.setattr(endpoints, "ensure_owned_chat", ensure)
    monkeypatch.setattr(endpoints, "get_owned_chat", owned)
    monkeypatch.setattr(endpoints, "prepare_code_chat_turn_inputs", prepare)
    set_artifact_store_for_tests(ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl"))

    def build(graph, *, invocation_error=_map, run_controls=False):
        async def get_agent(*args, **kwargs):
            return graph

        monkeypatch.setattr(endpoints, "get_agent", get_agent)
        app = FastAPI()
        app.dependency_overrides[get_db_session] = session
        app.include_router(
            endpoints.build_api_router(
                principal, invocation_error=invocation_error, run_controls=run_controls
            )
        )
        app.add_middleware(RequestLogContext)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture")

    yield build
    set_artifact_store_for_tests(None)


def _answering(*messages: AIMessage):
    return create_agent(ScriptedModel(responses=list(messages)), tools=[], checkpointer=InMemorySaver())


@pytest.mark.asyncio
async def test_a_completed_turn_reports_when_its_answer_first_appeared(
    configured, reports, make_app
) -> None:
    async with make_app(_answering(AIMessage(content="The peak is at 0.12."))) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert "The peak is at 0.12." in response.text
    [(report, request_id)] = reports
    assert (report.operation, report.outcome) == ("stream", "completed")
    assert report.first_text_seconds is not None and report.first_text_seconds >= 0
    # The callback runs inside the request, so it can name the request.
    assert request_id == response.headers["x-request-id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invocation_error", "outcome"), [(_map, "provider_failed"), (None, "failed")]
)
async def test_a_failed_turn_reports_whether_the_provider_failed(
    configured, reports, make_app, invocation_error, outcome
) -> None:
    graph = create_agent(FailingModel(responses=[]), tools=[], checkpointer=InMemorySaver())
    async with make_app(graph, invocation_error=invocation_error) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert '"type": "error"' in response.text
    [(report, _)] = reports
    assert (report.operation, report.outcome, report.first_text_seconds) == (
        "stream",
        outcome,
        None,
    )


@pytest.mark.asyncio
async def test_a_question_pauses_the_turn_and_its_answer_is_reported_as_a_resume(
    configured, reports, make_app
) -> None:
    ask = AIMessage(
        content="",
        tool_calls=[{"name": "ask_user", "args": {"question": "Which range?"}, "id": "ask-1"}],
    )
    graph = create_agent(
        ScriptedModel(responses=[ask, AIMessage(content="Using the low range.")]),
        tools=[build_ask_user_tool("juena")],
        checkpointer=InMemorySaver(),
    )
    async with make_app(graph) as client:
        paused = await client.post("/juena/stream", json={"thread_id": "t", "message": "fit"})
        assert "clarification_required" in paused.text
        pending = (await client.get("/threads/t/pending-interrupt?agent_id=juena")).json()["clarification"]
        resumed = await client.post(
            "/juena/resume",
            json={
                "kind": "clarification",
                "thread_id": "t",
                "interrupt_id": pending["interrupt_id"],
                "answer": "low",
            },
        )

    assert "Using the low range." in resumed.text
    [(first, _), (second, _)] = reports
    assert (first.operation, first.outcome, first.first_text_seconds) == (
        "stream",
        "awaiting_answer",
        None,
    )
    assert (second.operation, second.outcome) == ("resume", "completed")
    assert second.first_text_seconds is not None


@pytest.mark.asyncio
async def test_a_stopped_turn_reports_cancelled(
    configured, reports, make_app, monkeypatch
) -> None:
    entered = asyncio.Event()

    @tool
    async def search() -> str:
        """Wait until the run is stopped."""
        entered.set()
        await asyncio.Event().wait()
        return "never"

    call = AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "s"}])
    graph = create_agent(
        ScriptedModel(responses=[call, AIMessage(content="never")]),
        tools=[search],
        checkpointer=InMemorySaver(),
    )
    registry = RunRegistry()
    monkeypatch.setattr(endpoints, "RunRegistry", lambda: registry)
    async with make_app(graph, run_controls=True) as client:
        turn = asyncio.create_task(
            client.post("/juena/stream", json={"thread_id": "t", "message": "search"})
        )
        await asyncio.wait_for(entered.wait(), 3)
        run = next(iter(registry.runs.values()))
        assert (await client.post(f"/threads/t/runs/{run.id}/stop")).status_code == 202
        await asyncio.wait_for(turn, 5)

    [(report, _)] = reports
    assert (report.operation, report.outcome, report.first_text_seconds) == (
        "stream",
        "cancelled",
        None,
    )


@pytest.mark.asyncio
async def test_a_failing_report_callback_leaves_the_answer_intact(
    configured, monkeypatch, make_app
) -> None:
    monkeypatch.setattr(tracing, "_hook", None)

    def broken(report: RunReport) -> None:
        raise RuntimeError("tracer down for Ada Lovelace")

    configure_tracing(lambda *, thread_id, user_id: RunTracing(on_finished=broken))
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(RedactingFormatter())
    tracing.logger.addHandler(handler)
    try:
        async with make_app(_answering(AIMessage(content="Done."))) as client:
            response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})
    finally:
        tracing.logger.removeHandler(handler)

    assert "Done." in response.text
    assert '"type": "error"' not in response.text
    line = output.getvalue()
    assert "tracing.report_failed operation=stream error_class=RuntimeError" in line
    assert "Ada Lovelace" not in line


@pytest.mark.parametrize(
    ("payloads", "outcome"),
    [
        ([{"type": "approval_required"}], "awaiting_approval"),
        ([{"type": "clarification_required"}], "awaiting_answer"),
        ([{"type": "error"}, {"type": "approval_required"}], "failed"),
        ([{"type": "approval_required"}, {"type": "error"}], "failed"),
        ([{"type": "status"}, {"type": "token", "content": "x"}], "completed"),
    ],
)
def test_an_error_is_final_and_a_pause_replaces_completed(payloads, outcome) -> None:
    current = "completed"
    for payload in payloads:
        current = endpoints._outcome_after(payload, current)
    assert current == outcome


@pytest.mark.parametrize(
    ("payload", "visible"),
    [
        ({"type": "token", "content": "Hello"}, True),
        ({"type": "token", "content": ""}, False),
        ({"type": "message", "content": {"type": "ai", "content": "Answer"}}, True),
        ({"type": "message", "content": {"type": "ai", "content": ""}}, False),
        ({"type": "message", "content": {"type": "tool", "content": "result"}}, False),
        ({"type": "status", "content": "Thinking…"}, False),
    ],
)
def test_only_answer_text_counts_as_the_first_visible_text(payload, visible) -> None:
    assert endpoints._is_answer_text(payload) is visible


def test_report_run_without_tracing_or_callback_does_nothing() -> None:
    report = RunReport("stream", "completed")
    report_run(None, report)
    report_run(RunTracing(), report)


def test_current_request_id_names_only_a_bound_request() -> None:
    assert current_request_id() is None
    with bind_log_context(request_id="req-7"):
        assert current_request_id() == "req-7"
    with bind_log_context():
        assert current_request_id() is None
    assert current_request_id() is None
