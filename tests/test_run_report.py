"""What core tells the application's tracer when a chat run ends.

The tracer's callbacks see model and tool calls but not what the client was
told: a pause for an answer, a stop, a mapped provider failure, a history save
that failed after the answer, or when the first answer frame went out. The
response that owns the run knows each, so it reports them through
``RunTracing.on_finished`` once it is over. Most tests drive the real routes,
with and without run controls, and compare the report with what the client
received.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from time import monotonic
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI, Request
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from test_steering import ScriptedModel

from juena_core import tracing
from juena_core.agents.ask_user import build_ask_user_tool
from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
from juena_core.log import RedactingFormatter, bind_log_context, current_request_id
from juena_core.server import interrupts as interrupts_module
from juena_core.server.api import endpoints
from juena_core.server.database.connection import get_db_session
from juena_core.server.interrupts import register_interrupt_kind
from juena_core.server.run_control import RunRegistry
from juena_core.server.service import RequestLogContext
from juena_core.server.streaming import run_report
from juena_core.server.streaming.events import approval_required_event
from juena_core.server.streaming.own_task import AgentStreamResponse
from juena_core.server.streaming.run_report import RunReporter
from juena_core.tracing import RunReport, RunTracing, configure_tracing, report_run

OWNER = UUID("00000000-0000-0000-0000-000000000001")
MODES = pytest.mark.parametrize("run_controls", [False, True], ids=["plain", "run-controls"])


class ProviderError(Exception):
    status_code = 429


class FailingModel(ScriptedModel):
    """A chat model whose provider refuses every call."""

    async def _agenerate(self, *args, **kwargs):
        raise ProviderError("refused")

    def _generate(self, *args, **kwargs):
        raise ProviderError("refused")


def _map(exc: Exception) -> str | None:
    return "The provider refused." if isinstance(exc, ProviderError) else None


def _final_state(text: str) -> str | None:
    """The last run state the client was sent, under run controls."""

    states = [
        payload["state"]
        for line in text.splitlines()
        if line.startswith("data: ")
        and (payload := json.loads(line[len("data: ") :])).get("type") == "run"
    ]
    return states[-1] if states else None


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

    registry = RunRegistry()
    monkeypatch.setattr(endpoints, "RunRegistry", lambda: registry)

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
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://fixture"
        )
        client.registry = registry
        client.asgi_app = app
        return client

    yield build
    set_artifact_store_for_tests(None)


def _answering(*messages: AIMessage):
    return create_agent(ScriptedModel(responses=list(messages)), tools=[], checkpointer=InMemorySaver())


def _asking_graph():
    """A graph that asks the user a question, then answers."""

    ask = AIMessage(
        content="",
        tool_calls=[{"name": "ask_user", "args": {"question": "Which range?"}, "id": "ask-1"}],
    )
    return create_agent(
        ScriptedModel(responses=[ask, AIMessage(content="Using the low range.")]),
        tools=[build_ask_user_tool("juena")],
        checkpointer=InMemorySaver(),
    )


def _blocked_graph(entered: asyncio.Event):
    """A graph whose tool waits until the run is stopped."""

    @tool
    async def search() -> str:
        """Wait until the run is stopped."""
        entered.set()
        await asyncio.Event().wait()
        return "never"

    call = AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "s"}])
    return create_agent(
        ScriptedModel(responses=[call, AIMessage(content="never")]),
        tools=[search],
        checkpointer=InMemorySaver(),
    )


@pytest.mark.asyncio
@MODES
async def test_a_completed_turn_reports_when_its_answer_was_sent(
    configured, reports, make_app, run_controls
) -> None:
    graph = _answering(AIMessage(content="The peak is at 0.12."))
    async with make_app(graph, run_controls=run_controls) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert "The peak is at 0.12." in response.text
    [(report, request_id)] = reports
    assert (report.operation, report.outcome, report.error_class) == ("stream", "completed", None)
    assert report.server_first_answer_seconds is not None
    # The report comes from inside the request, so it can name the request.
    assert request_id == response.headers["x-request-id"]


@pytest.mark.asyncio
@MODES
@pytest.mark.parametrize("mapped", [True, False], ids=["mapped", "unmapped"])
async def test_a_failed_turn_reports_whether_the_provider_failed_and_maps_once(
    configured, reports, make_app, run_controls, mapped
) -> None:
    calls = []

    def invocation_error(exc: Exception) -> str | None:
        calls.append(type(exc).__name__)
        return _map(exc) if mapped else None

    graph = create_agent(FailingModel(responses=[]), tools=[], checkpointer=InMemorySaver())
    async with make_app(graph, invocation_error=invocation_error, run_controls=run_controls) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert '"type": "error"' in response.text
    assert calls == ["ProviderError"]
    [(report, _)] = reports
    expected = ("provider_failed", "ProviderError", 429) if mapped else ("failed", None, None)
    assert (report.outcome, report.error_class, report.status) == expected
    assert report.server_first_answer_seconds is None
    if run_controls:
        assert _final_state(response.text) == "failed"


@pytest.mark.asyncio
async def test_the_mapper_runs_once_without_a_tracing_hook(
    configured, make_app, monkeypatch
) -> None:
    monkeypatch.setattr(tracing, "_hook", None)
    calls = []

    def invocation_error(exc: Exception) -> str | None:
        calls.append(exc)
        return _map(exc)

    graph = create_agent(FailingModel(responses=[]), tools=[], checkpointer=InMemorySaver())
    async with make_app(graph, invocation_error=invocation_error) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert "The provider refused." in response.text
    assert len(calls) == 1


@pytest.mark.asyncio
@MODES
async def test_a_failed_preparation_is_reported_once_the_hook_is_attached(
    configured, reports, make_app, monkeypatch, run_controls
) -> None:
    async def prepare(*args, **kwargs):
        raise ValueError("That upload is not a PDF")

    monkeypatch.setattr(endpoints, "prepare_code_chat_turn_inputs", prepare)
    async with make_app(_answering(AIMessage(content="never")), run_controls=run_controls) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert '"type": "error"' in response.text
    [(report, _)] = reports
    assert (report.operation, report.outcome) == ("stream", "failed")


@pytest.mark.asyncio
async def test_a_history_save_failing_after_the_answer_is_reported_as_failed(
    configured, reports, make_app, monkeypatch
) -> None:
    async def fail(control):
        raise RuntimeError("checkpoint store down")

    monkeypatch.setattr("juena_core.server.run_control._reconcile", fail)
    graph = _answering(AIMessage(content="The peak is at 0.12."))
    async with make_app(graph, run_controls=True) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})

    assert "The peak is at 0.12." in response.text
    assert _final_state(response.text) == "failed"
    [(report, _)] = reports
    assert report.outcome == "failed"
    # The answer did go out before the run failed.
    assert report.server_first_answer_seconds is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "outcome"), [(None, "cancelled"), ("Analysis stopped: sandbox lost.", "failed")]
)
async def test_a_stopped_turn_reports_what_the_run_registry_recorded(
    configured, reports, make_app, failure, outcome
) -> None:
    entered = asyncio.Event()
    async with make_app(_blocked_graph(entered), run_controls=True) as client:
        turn = asyncio.create_task(
            client.post("/juena/stream", json={"thread_id": "t", "message": "search"})
        )
        await asyncio.wait_for(entered.wait(), 3)
        run = next(iter(client.registry.runs.values()))
        if failure is None:
            assert (await client.post(f"/threads/t/runs/{run.id}/stop")).status_code == 202
        else:
            # What OpenSandbox does when the sandbox fails under a run.
            run.stop(failure=failure)
        response = await asyncio.wait_for(turn, 5)

    assert _final_state(response.text) == run.state == outcome
    [(report, _)] = reports
    assert (report.operation, report.outcome, report.server_first_answer_seconds) == (
        "stream",
        outcome,
        None,
    )


@pytest.mark.asyncio
@MODES
async def test_a_question_pauses_the_turn_and_its_answer_is_reported_as_a_resume(
    configured, reports, make_app, run_controls
) -> None:
    async with make_app(_asking_graph(), run_controls=run_controls) as client:
        paused = await client.post("/juena/stream", json={"thread_id": "t", "message": "fit"})
        assert "clarification_required" in paused.text
        pending = (await client.get("/threads/t/pending-interrupt?agent_id=juena")).json()
        resumed = await client.post(
            "/juena/resume",
            json={
                "kind": "clarification",
                "thread_id": "t",
                "interrupt_id": pending["clarification"]["interrupt_id"],
                "answer": "low",
            },
        )

    assert "Using the low range." in resumed.text
    [(first, _), (second, _)] = reports
    assert (first.operation, first.outcome, first.server_first_answer_seconds) == (
        "stream",
        "awaiting_answer",
        None,
    )
    assert (second.operation, second.outcome) == ("resume", "completed")
    assert second.server_first_answer_seconds is not None


@pytest.mark.asyncio
@MODES
@pytest.mark.parametrize("approval_first", [True, False], ids=["approval-first", "question-first"])
async def test_a_turn_paused_for_approval_and_question_reports_what_the_client_is_shown(
    configured, reports, make_app, monkeypatch, run_controls, approval_first
) -> None:
    monkeypatch.setattr(interrupts_module, "_interrupt_kinds", dict(interrupts_module._interrupt_kinds))
    register_interrupt_kind(
        "test_approval",
        event=lambda pending: (
            approval_required_event(pending.id, pending.value)
            if pending.value.get("kind") == "test_approval"
            else None
        ),
        resume=lambda **kwargs: Command(resume={}),
    )

    @tool
    def plot() -> str:
        """Ask for approval to run the plot."""
        interrupt(
            {
                "kind": "test_approval",
                "action_requests": [{"name": "execute", "args": {}, "description": "Plot"}],
                "review_configs": [{"allowed_decisions": ["approve", "reject"]}],
            }
        )
        return "plotted"

    calls = [
        {"name": "plot", "args": {}, "id": "plot-1"},
        {"name": "ask_user", "args": {"question": "Which range?"}, "id": "ask-1"},
    ]
    graph = create_agent(
        ScriptedModel(
            responses=[AIMessage(content="", tool_calls=calls if approval_first else calls[::-1])]
        ),
        tools=[plot, build_ask_user_tool("juena")],
        checkpointer=InMemorySaver(),
    )
    async with make_app(graph, run_controls=run_controls) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "go"})
        shown = (await client.get("/threads/t/pending-interrupt?agent_id=juena")).json()

    assert "approval_required" in response.text and "clarification_required" in response.text
    [slot] = [name for name, value in shown.items() if value is not None]
    [(report, _)] = reports
    assert report.outcome == {"approval": "awaiting_approval", "clarification": "awaiting_answer"}[slot]


@pytest.mark.asyncio
@MODES
async def test_a_failed_pause_lookup_keeps_the_question_and_the_turn(
    configured, reports, make_app, monkeypatch, run_controls
) -> None:
    real = endpoints._shown_interrupt
    calls: list[int] = []

    async def times_out_once(agent, config):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError
        return await real(agent, config)

    monkeypatch.setattr(endpoints, "_shown_interrupt", times_out_once)
    async with make_app(_asking_graph(), run_controls=run_controls) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "fit"})
        shown = (await client.get("/threads/t/pending-interrupt?agent_id=juena")).json()

    assert len(calls) == 2, "the tracer's read failed, then the route's succeeded"
    assert "clarification_required" in response.text
    assert '"type": "error"' not in response.text
    assert shown["clarification"] is not None
    if run_controls:
        assert _final_state(response.text) == "paused"
    [(report, _)] = reports
    assert report.outcome == "awaiting_answer"


@pytest.mark.asyncio
@MODES
@pytest.mark.parametrize("hook", ["none", "without-callback"])
async def test_without_a_report_callback_the_pause_is_not_looked_up(
    configured, make_app, monkeypatch, run_controls, hook
) -> None:
    monkeypatch.setattr(tracing, "_hook", None)
    if hook == "without-callback":
        configure_tracing(lambda *, thread_id, user_id: RunTracing())
    calls: list[int] = []

    async def counted(agent, config):
        calls.append(1)
        raise AssertionError("looked up for nobody")

    monkeypatch.setattr(endpoints, "_shown_interrupt", counted)
    async with make_app(_asking_graph(), run_controls=run_controls) as client:
        response = await client.post("/juena/stream", json={"thread_id": "t", "message": "fit"})

    assert "clarification_required" in response.text
    assert '"type": "error"' not in response.text
    assert calls == []


@pytest.mark.asyncio
@MODES
async def test_a_client_leaving_during_the_pause_lookup_still_cancels_the_run(
    configured, reports, make_app, monkeypatch, run_controls
) -> None:
    entered = asyncio.Event()

    async def blocked(agent, config):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(endpoints, "_shown_interrupt", blocked)
    async with make_app(_asking_graph(), run_controls=run_controls) as client:
        app = client.asgi_app
    body = json.dumps({"thread_id": "t", "message": "fit"}).encode()
    gone = asyncio.Event()
    requested: list[bool] = []

    async def receive() -> dict:
        if not requested:
            requested.append(True)
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message) -> None:
        pass

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/juena/stream",
        "raw_path": b"/juena/stream",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"host", b"fixture")],
        "client": ("127.0.0.1", 1),
        "server": ("fixture", 80),
    }
    served = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(entered.wait(), 3)
    gone.set()
    await asyncio.wait_for(served, 5)

    [(report, _)] = reports
    assert report.outcome == "cancelled"


@pytest.mark.asyncio
@MODES
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_a_failing_report_callback_leaves_the_turn_intact(
    configured, monkeypatch, make_app, run_controls, error
) -> None:
    monkeypatch.setattr(tracing, "_hook", None)

    def broken(report: RunReport) -> None:
        raise error("tracer down for Ada Lovelace")

    configure_tracing(lambda *, thread_id, user_id: RunTracing(on_finished=broken))
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(RedactingFormatter())
    tracing.logger.addHandler(handler)
    try:
        async with make_app(_answering(AIMessage(content="Done.")), run_controls=run_controls) as client:
            response = await client.post("/juena/stream", json={"thread_id": "t", "message": "hi"})
    finally:
        tracing.logger.removeHandler(handler)

    assert response.status_code == 200
    assert "Done." in response.text
    assert '"type": "error"' not in response.text
    if run_controls:
        assert _final_state(response.text) == "completed"
    line = output.getvalue()
    assert f"tracing.report_failed operation=stream error_class={error.__name__}" in line
    assert "Ada Lovelace" not in line


def _scope() -> dict:
    return {"type": "http", "method": "POST", "path": "/stream", "headers": [], "query_string": b""}


async def _never_disconnects() -> dict:
    await asyncio.Event().wait()
    return {"type": "http.disconnect"}  # pragma: no cover


@pytest.mark.asyncio
async def test_the_first_answer_is_timed_when_handed_to_the_server_not_when_produced() -> None:
    """The agent runs ahead of a slow client; the report must wait for delivery."""

    finished: list[float] = []

    async def source():
        yield json.dumps({"type": "status", "content": "Thinking…"})
        yield json.dumps({"type": "token", "content": "Hello"})
        finished.append(monotonic())

    seen: list[RunReport] = []
    reporter = RunReporter("stream")
    reporter.tracing = RunTracing(on_finished=seen.append)
    response = AgentStreamResponse(source(), on_close=lambda: None, reporter=reporter)
    delivered: list[float] = []

    async def send(message) -> None:
        if b'"token"' in message.get("body", b""):
            await asyncio.sleep(0.3)  # the client is slow to take it
            delivered.append(monotonic())

    await response(_scope(), _never_disconnects, send)

    [report] = seen
    assert finished[0] < delivered[0] - 0.25, "the agent should have finished first"
    assert report.outcome == "completed"
    assert report.server_first_answer_seconds is not None
    assert report.server_first_answer_seconds >= 0.3


@pytest.mark.asyncio
async def test_leading_whitespace_does_not_start_the_first_answer_clock() -> None:
    produced = [
        {"type": "token", "content": " \n"},
        {"type": "token", "content": "hello"},
    ]

    async def source():
        yield json.dumps(produced[0])
        await asyncio.sleep(0.2)
        yield json.dumps(produced[1])

    seen: list[RunReport] = []
    reporter = RunReporter("stream")
    reporter.tracing = RunTracing(on_finished=seen.append)
    response = AgentStreamResponse(source(), on_close=lambda: None, reporter=reporter)
    sent: list[dict] = []

    async def send(message) -> None:
        for line in message.get("body", b"").splitlines():
            if line.startswith(b"data: "):
                sent.append(json.loads(line[len(b"data: ") :]))

    await response(_scope(), _never_disconnects, send)

    [report] = seen
    assert report.server_first_answer_seconds is not None
    assert report.server_first_answer_seconds >= 0.2
    # Detection only: what was streamed is sent unchanged.
    assert sent == produced


@pytest.mark.asyncio
async def test_a_cancelled_response_stays_cancelled_when_the_callback_raises_cancelled() -> None:
    first_sent = asyncio.Event()

    async def source():
        yield json.dumps({"type": "status", "content": "Thinking…"})
        await asyncio.Event().wait()
        yield ""  # pragma: no cover

    seen: list[RunReport] = []

    def on_finished(report: RunReport) -> None:
        seen.append(report)
        raise asyncio.CancelledError

    closed: list[bool] = []
    reporter = RunReporter("stream")
    reporter.tracing = RunTracing(on_finished=on_finished)
    response = AgentStreamResponse(source(), on_close=lambda: closed.append(True), reporter=reporter)

    async def send(message) -> None:
        if message.get("body"):
            first_sent.set()

    task = asyncio.create_task(response(_scope(), _never_disconnects, send))
    await asyncio.wait_for(first_sent.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert closed == [True]
    assert [(r.outcome, r.server_first_answer_seconds) for r in seen] == [("cancelled", None)]


@pytest.mark.parametrize(
    ("payload", "visible"),
    [
        ({"type": "token", "content": "Hello"}, True),
        ({"type": "token", "content": ""}, False),
        ({"type": "token", "content": " \n\t"}, False),
        ({"type": "token", "content": "\n hi"}, True),
        ({"type": "message", "content": {"type": "ai", "content": "Answer"}}, True),
        ({"type": "message", "content": {"type": "ai", "content": ""}}, False),
        ({"type": "message", "content": {"type": "ai", "content": "  \n"}}, False),
        ({"type": "message", "content": {"type": "tool", "content": "result"}}, False),
        ({"type": "status", "content": "Thinking…"}, False),
        ("not a payload", False),
    ],
)
def test_only_answer_text_counts_as_the_first_answer(payload, visible) -> None:
    assert run_report._is_answer(payload) is visible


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
