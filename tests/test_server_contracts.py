"""Server contracts that hold without a database.

The application surface core promises: which routes exist, which tables it
owns, what it refuses to serve, and how the pieces behind the routes behave.
Anything that needs a live Postgres is in ``test_server_routes_postgres.py``.
"""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command, Interrupt
from starlette.datastructures import Headers, UploadFile

from juena_core import config as config_module
from juena_core.artifacts import ARTIFACT_MESSAGE_KEY, ArtifactStore, set_artifact_store_for_tests
from juena_core.schema.interrupts import CLARIFICATION_KIND, ClarificationResumeInput
from juena_core.server import interrupts as interrupts_module
from juena_core.server.agent import registry as registry_module
from juena_core.server.agent.input_handler import AgentInputHandler
from juena_core.server.agent.registry import get_agent, get_default_agent, list_registered_agents
from juena_core.server.api.endpoints import DEFAULT_CLOSING_NOTE
from juena_core.server.chat.input_constants import DISPLAY_TEXT_KEY
from juena_core.server.chat.inputs import prepare_code_chat_turn_inputs
from juena_core.server.chat.input_utils import build_inputs_manifest
from juena_core.server.database.models import Base
from juena_core.server.errors import AgentNotFoundError
from juena_core.server.identity import local_principal, session_principal
from juena_core.server.interrupts import (
    ResumeError,
    build_resume_command,
    classify_interrupt,
    interrupt_event,
    register_interrupt_kind,
    registered_interrupt_kinds,
)
from juena_core.server.service import create_app
from juena_core.server.streaming.processor import StreamEventProcessor, StreamPolicy
from juena_core.server.utils import langchain_to_chat_message

#: Every path ``create_app`` must serve. ``pending-approval`` is the older
#: spelling of ``pending-interrupt``, kept so a client built before the
#: clarification kind keeps working.
EXPECTED_ROUTES = {
    "/chats",
    "/chats/{thread_id}",
    "/stream",
    "/stream_with_files",
    "/resume",
    "/{agent_id}/stream",
    "/{agent_id}/stream_with_files",
    "/{agent_id}/resume",
    "/threads/{thread_id}",
    "/threads/{thread_id}/pending-interrupt",
    "/threads/{thread_id}/pending-approval",
    "/artifacts/{artifact_id}",
    "/health",
}

def route_paths(app: Any) -> set[str]:
    """Every path the application serves.

    Read from the OpenAPI schema rather than by walking ``app.routes``: since
    FastAPI 0.141 an included router is one opaque ``_IncludedRouter`` entry
    there, so ``sorted(r.path for r in app.routes)`` sees only ``/health``.
    The schema is the public surface and flattens inclusion.
    """

    return set(app.openapi()["paths"])


# --------------------------------------------------------------------------
# The application surface
# --------------------------------------------------------------------------


def test_create_app_serves_exactly_the_documented_routes(local) -> None:
    assert route_paths(create_app(principal=local)) == EXPECTED_ROUTES


def test_nothing_under_auth_is_served(local) -> None:
    """SAML is not here. An application that has one adds its own router."""

    assert not [path for path in route_paths(create_app(principal=local)) if "/auth" in path]


def test_an_application_router_is_included(local) -> None:
    from fastapi import APIRouter

    extra = APIRouter(prefix="/auth", tags=["auth"])

    @extra.get("/me")
    async def me() -> dict:
        return {}

    app = create_app(principal=local, extra_routers=(extra,))
    assert "/auth/me" in route_paths(app)


def _resume_body_schema(app: Any) -> dict:
    return app.openapi()["paths"]["/resume"]["post"]["requestBody"]["content"]["application/json"][
        "schema"
    ]


def test_the_resume_body_defaults_to_the_clarification_arm_alone(local) -> None:
    """An application with no other interrupt kind gets a union of one.

    Offering an approval arm it can never raise would describe a pause that
    cannot happen — and would accept a body no registered kind can resume.
    """

    schema = _resume_body_schema(create_app(principal=local))
    assert schema["$ref"].endswith("/ClarificationResumeInput")


def test_an_application_supplies_its_own_resume_union(local) -> None:
    """The union is a parameter because its arms are the application's: core
    cannot name an approval whose model lives in an application."""

    from typing import Annotated, Literal

    from pydantic import Field

    from juena_core.schema.interrupts import ResumeBase

    class ApprovalResumeInput(ResumeBase):
        kind: Literal["execute_approval"] = "execute_approval"
        decision: Literal["approve", "edit", "reject"]

    union = Annotated[
        ApprovalResumeInput | ClarificationResumeInput, Field(discriminator="kind")
    ]
    schema = _resume_body_schema(create_app(principal=local, resume_input=union))
    assert set(schema["discriminator"]["mapping"]) == {"execute_approval", "clarification"}


def test_extra_lifespans_unwind_before_the_agents_they_may_be_using(configured, monkeypatch) -> None:
    """An application's own shutdown runs first; `shutdown_agents` runs last.

    An application's shutdown may still be using an agent, for example while it
    waits for specialists running detached from any request. Closing the agents
    first would pull their clients out from under work still finishing.

    The database lifespan stays open around both, so agents still close before
    the pools they may be using.
    """

    import contextlib

    from juena_core.server import service as service_module

    events: list[str] = []

    @contextlib.asynccontextmanager
    async def noop():
        yield

    @contextlib.asynccontextmanager
    async def application_work():
        try:
            yield
        finally:
            events.append("extra lifespan exited")

    async def record_shutdown():
        events.append("agents closed")

    for name in ("database_lifespan", "checkpointer_lifespan", "store_lifespan"):
        monkeypatch.setattr(service_module, name, noop)
    monkeypatch.setattr(service_module, "shutdown_agents", record_shutdown)

    # A real identity provider, so no `users` row is upserted at startup:
    # this test is about ordering, and the database lifespans are stubbed.
    app = create_app(principal=session_principal, extra_lifespans=(application_work,))

    async def run() -> None:
        async with app.router.lifespan_context(app):
            events.append("serving")

    asyncio.run(run())

    assert events == ["serving", "extra lifespan exited", "agents closed"]


def test_core_owns_exactly_three_tables() -> None:
    """A model never imported is never created, and fails at first write.

    Pinning the set is what turns that into a failing test instead of a
    missing table discovered by a user.
    """

    assert set(Base.metadata.tables) == {"users", "auth_sessions", "chats"}


def test_importing_the_service_registers_no_agent() -> None:
    """Registering an agent requires importing *its* module, not this one."""

    assert list_registered_agents() == []


def test_serving_without_a_registered_default_fails_loudly(configured) -> None:
    """And says what to do, rather than reporting a missing agent."""

    with pytest.raises(RuntimeError, match="must import its agent module") as excinfo:
        get_default_agent()
    assert not isinstance(excinfo.value, AgentNotFoundError)


def test_registering_a_default_rebinds_it(configured, monkeypatch) -> None:
    monkeypatch.setattr(registry_module, "_agent_factories", {})
    monkeypatch.setattr(registry_module, "DEFAULT_AGENT", None)

    async def factory(provider: str, model: str):  # pragma: no cover - never called
        raise AssertionError

    registry_module.register_agent_factory("simulator", factory, set_as_default=True)
    assert get_default_agent() == "simulator"


@pytest.mark.asyncio
async def test_concurrent_first_requests_build_one_agent(configured, monkeypatch) -> None:
    """The process cache must not leak one of two simultaneous builds."""

    monkeypatch.setattr(registry_module, "_agent_registry", {})
    monkeypatch.setattr(registry_module, "_agent_factories", {})
    monkeypatch.setattr(registry_module, "_agent_creation_locks", {})
    monkeypatch.setattr(registry_module, "DEFAULT_AGENT", None)

    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()
    graph = object()

    async def factory(provider: str, model: str):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return object(), graph

    registry_module.register_agent_factory("simulator", factory, set_as_default=True)
    first = asyncio.create_task(get_agent("simulator"))
    await started.wait()
    second = asyncio.create_task(get_agent("simulator"))
    await asyncio.sleep(0)
    release.set()

    assert await asyncio.gather(first, second) == [graph, graph]
    assert calls == 1


# --------------------------------------------------------------------------
# The publication guard
# --------------------------------------------------------------------------


def test_create_app_refuses_a_fixed_principal_on_a_published_api(
    monkeypatch, settings_factory
) -> None:
    """The second gate: an application may build its principal before it
    decides how to serve it, and this is the moment the port is about to open."""

    monkeypatch.setattr(config_module, "_settings", settings_factory())
    principal = local_principal(user_id=uuid4())

    monkeypatch.setattr(
        config_module, "_settings", settings_factory(API_PUBLISHED=True)
    )
    with pytest.raises(RuntimeError, match="API_PUBLISHED"):
        create_app(principal=principal)


def test_create_app_refuses_a_fixed_principal_on_a_non_loopback_bind(
    monkeypatch, settings_factory
) -> None:
    monkeypatch.setattr(config_module, "_settings", settings_factory())
    principal = local_principal(user_id=uuid4())

    monkeypatch.setattr(
        config_module, "_settings", settings_factory(BIND_HOST="0.0.0.0")
    )
    with pytest.raises(RuntimeError, match="BIND_HOST"):
        create_app(principal=principal)


def test_a_real_identity_provider_stays_publishable(monkeypatch, settings_factory) -> None:
    """Publishing the API is exactly what a real identity provider is for."""

    monkeypatch.setattr(
        config_module,
        "_settings",
        settings_factory(API_PUBLISHED=True, BIND_HOST="0.0.0.0"),
    )
    assert route_paths(create_app(principal=session_principal)) == EXPECTED_ROUTES


# --------------------------------------------------------------------------
# The interrupt-kind registry
# --------------------------------------------------------------------------


def _clarification(question: str = "Which sample?", interrupt_id: str = "i-1") -> Interrupt:
    return Interrupt(value={"kind": CLARIFICATION_KIND, "question": question}, id=interrupt_id)


def test_core_registers_only_the_clarification_kind() -> None:
    assert registered_interrupt_kinds() == [CLARIFICATION_KIND]


def test_a_clarification_is_classified_and_rendered() -> None:
    interrupt = _clarification()
    assert classify_interrupt(interrupt) == CLARIFICATION_KIND
    payload = interrupt_event(interrupt)
    assert payload == {
        "type": "clarification_required",
        "interrupt_id": "i-1",
        "asked_by": "",
        "question": "Which sample?",
        "options": [],
    }


def test_an_unregistered_interrupt_is_neither_classified_nor_rendered() -> None:
    """A HumanInTheLoop approval reaches core unrecognised until an
    application registers it — which is what keeps the sandbox out of here."""

    approval = Interrupt(value={"action_requests": [{"name": "execute"}]}, id="i-2")
    assert classify_interrupt(approval) is None
    assert interrupt_event(approval) is None


def test_a_malformed_clarification_is_not_rendered() -> None:
    assert interrupt_event(Interrupt(value={"kind": CLARIFICATION_KIND}, id="i-3")) is None
    assert interrupt_event(Interrupt(value="not a dict", id="i-4")) is None


def test_an_application_kind_is_rendered_and_resumed(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(interrupts_module, "_interrupt_kinds", {})

    def event(interrupt: Interrupt) -> dict | None:
        if not isinstance(interrupt.value, dict) or "action_requests" not in interrupt.value:
            return None
        return {"type": "approval_required", "interrupt_id": interrupt.id}

    def resume(*, interrupt: Interrupt, user_id: str, payload: Any) -> Command:
        return Command(resume={payload.interrupt_id: {"decisions": [payload.decision]}})

    register_interrupt_kind("execute_approval", event=event, resume=resume)

    approval = Interrupt(value={"action_requests": [{"name": "execute"}]}, id="i-5")
    assert classify_interrupt(approval) == "execute_approval"
    assert interrupt_event(approval)["type"] == "approval_required"


@pytest.mark.asyncio
async def test_resume_refuses_an_unregistered_kind(configured) -> None:
    class Payload:
        kind = "nonexistent"
        interrupt_id = "i-6"
        thread_id = "t-1"

    with pytest.raises(ResumeError, match="No interrupt kind is registered"):
        await build_resume_command(agent=None, config={}, user_id="u", payload=Payload())


@pytest.mark.asyncio
async def test_resume_refuses_a_reply_for_a_different_kind(configured, monkeypatch) -> None:
    """A clarification answer must not resume an approval, or vice versa."""

    class _Task:
        interrupts = (Interrupt(value={"action_requests": []}, id="i-7"),)

    class _Snapshot:
        tasks = (_Task(),)

    class _Agent:
        async def aget_state(self, config):
            return _Snapshot()

    payload = ClarificationResumeInput(
        kind="clarification", thread_id="t-1", interrupt_id="i-7", answer="yes"
    )
    with pytest.raises(ResumeError, match="not a pending clarification"):
        await build_resume_command(agent=_Agent(), config={}, user_id="u", payload=payload)


@pytest.mark.asyncio
async def test_a_stale_interrupt_id_is_refused(configured) -> None:
    class _Snapshot:
        tasks = ()

    class _Agent:
        async def aget_state(self, config):
            return _Snapshot()

    payload = ClarificationResumeInput(
        kind="clarification", thread_id="t-1", interrupt_id="gone", answer="yes"
    )
    with pytest.raises(ResumeError, match="stale"):
        await build_resume_command(agent=_Agent(), config={}, user_id="u", payload=payload)


@pytest.mark.asyncio
async def test_a_snapshot_the_caller_already_read_is_not_read_again(configured, tmp_path) -> None:
    """The resume endpoint reads the checkpoint once, for the turn's level and
    for the interrupt alike."""
    set_artifact_store_for_tests(ArtifactStore(tmp_path / "a", tmp_path / "audit.jsonl"))
    try:

        class _Task:
            interrupts = (_clarification(interrupt_id="i-9"),)

        class _Snapshot:
            tasks = (_Task(),)

        class _Agent:
            async def aget_state(self, config):
                raise AssertionError("the snapshot was read again")

        payload = ClarificationResumeInput(
            kind="clarification", thread_id="t-1", interrupt_id="i-9", answer="yes"
        )
        command = await build_resume_command(
            agent=_Agent(), config={}, user_id="u", payload=payload, snapshot=_Snapshot()
        )
        assert command.resume == {"i-9": "yes"}
    finally:
        set_artifact_store_for_tests(None)


@pytest.mark.asyncio
async def test_a_clarification_resumes_with_the_users_own_words(configured, tmp_path) -> None:
    set_artifact_store_for_tests(ArtifactStore(tmp_path / "a", tmp_path / "audit.jsonl"))
    try:

        class _Task:
            interrupts = (_clarification(interrupt_id="i-8"),)

        class _Snapshot:
            tasks = (_Task(),)

        class _Agent:
            async def aget_state(self, config):
                return _Snapshot()

        payload = ClarificationResumeInput(
            kind="clarification", thread_id="t-1", interrupt_id="i-8", answer="  the cold one  "
        )
        command = await build_resume_command(
            agent=_Agent(), config={}, user_id="u", payload=payload
        )
        assert command.resume == {"i-8": "the cold one"}
    finally:
        set_artifact_store_for_tests(None)


# --------------------------------------------------------------------------
# The stream policy
# --------------------------------------------------------------------------


async def _collect(processor: StreamEventProcessor, event: Any) -> list[dict]:
    return [payload async for payload in processor.process_event(event)]


def _processor(**policy: Any) -> StreamEventProcessor:
    return StreamEventProcessor(
        agent=None, config={}, run_id="r-1", user_input_message="", policy=StreamPolicy(**policy)
    )


@pytest.mark.asyncio
async def test_a_custom_payload_is_forwarded_only_when_declared() -> None:
    """The custom channel carries whatever any middleware wrote, so forwarding
    by default would put internal payloads on a user's wire."""

    event = ("custom", {"type": "sandbox_status", "status": "running"})

    assert await _collect(_processor(), event) == []
    forwarded = await _collect(
        _processor(custom_event_types=frozenset({"sandbox_status"})), event
    )
    assert forwarded == [{"type": "sandbox_status", "status": "running"}]


@pytest.mark.asyncio
async def test_an_undeclared_custom_type_is_dropped_even_alongside_a_declared_one() -> None:
    processor = _processor(custom_event_types=frozenset({"sandbox_status"}))
    assert await _collect(processor, ("custom", {"type": "debug_dump", "rows": 10_000})) == []


@pytest.mark.asyncio
async def test_a_tool_result_becomes_a_status_event() -> None:
    message = ToolMessage(content="42 rows", tool_call_id="c-1", name="search")
    payloads = await _collect(_processor(), ("updates", {"tools": {"messages": [message]}}))
    assert payloads == [
        {
            "type": "status",
            "phase": "tool",
            "label": "Ran search",
            "tool": "search",
            "tool_call_id": "c-1",
            "failed": False,
            "from_subagent": False,
        }
    ]


@pytest.mark.asyncio
async def test_a_silent_tool_shows_its_step_and_none_of_its_output() -> None:
    """Its output may be huge or binary-like; that the step finished is not."""

    message = ToolMessage(content="\x00" * 5000, tool_call_id="c-2", name="execute")
    processor = _processor(silent_tools=frozenset({"execute"}))
    payloads = await _collect(processor, ("updates", {"tools": {"messages": [message]}}))

    assert [(p["phase"], p["tool_call_id"]) for p in payloads] == [("tool", "c-2")]
    assert "\x00" not in str(payloads)


# --------------------------------------------------------------------------
# Message conversion
# --------------------------------------------------------------------------


def test_a_staged_human_turn_renders_what_the_user_typed() -> None:
    """The model reads the manifest; the transcript shows the typed text."""

    message = HumanMessage(
        content="Inspect `/inputs` before answering.",
        additional_kwargs={DISPLAY_TEXT_KEY: "why is my beam divergent?"},
    )
    assert langchain_to_chat_message(message).content == "why is my beam divergent?"


def test_artifacts_recorded_on_an_ai_message_survive_conversion() -> None:
    message = AIMessage(
        content="Here is the plot.",
        additional_kwargs={ARTIFACT_MESSAGE_KEY: [{"artifact_id": "a-1", "kind": "image"}]},
    )
    converted = langchain_to_chat_message(message)
    assert converted.custom_data["artifacts"] == [{"artifact_id": "a-1", "kind": "image"}]


def test_an_unsupported_message_type_is_refused() -> None:
    with pytest.raises(ValueError, match="Unsupported message type"):
        langchain_to_chat_message(object())  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Run context and manifests
# --------------------------------------------------------------------------


def test_a_run_requires_an_authenticated_user(configured) -> None:
    with pytest.raises(ValueError, match="trusted authenticated user_id is required"):
        AgentInputHandler.build_run_context(thread_id="t-1", user_id=None)


def test_a_run_context_carries_identity_into_the_graph(configured) -> None:
    run = AgentInputHandler.build_run_context(thread_id="t-1", user_id="u-1")
    assert run.config["configurable"]["thread_id"] == "t-1"
    assert run.context.user_id == "u-1"
    assert run.context.thread_id == "t-1"


def test_the_manifest_closing_note_is_the_applications() -> None:
    """Core's default states a fact. What an agent should *do* with these
    paths depends on what that agent can reach, so it is passed in."""

    manifest = build_inputs_manifest(
        "help", (), None, has_thread_uploads=True, closing_note="Ask the simulator first."
    )
    assert manifest.endswith("Ask the simulator first.")
    assert DEFAULT_CLOSING_NOTE not in manifest


@pytest.mark.asyncio
async def test_workspace_view_matches_the_files_sent_to_the_graph() -> None:
    """A process-backed workspace sees manifests and turn helpers too."""

    class Agent:
        async def aget_state(self, config):
            return SimpleNamespace(values={"files": {}})

    upload = UploadFile(
        file=io.BytesIO(b"print('uploaded')\n"),
        filename="uploaded.py",
        headers=Headers({"content-type": "text/x-python"}),
    )
    prepared = await prepare_code_chat_turn_inputs(
        Agent(),  # type: ignore[arg-type]
        config={},  # type: ignore[arg-type]
        message="Please inspect this.\n```python\nprint('pasted')\n```",
        attachments=[upload],
        closing_note="Inspect every staged file.",
    )

    assert prepared is not None
    assert prepared.workspace_files == {
        path: file_data
        for path, file_data in prepared.files_update.items()
        if file_data is not None
    }
    assert set(prepared.workspace_files) == {
        "/inputs/current_code.py",
        "/inputs/current_message.txt",
        "/inputs/uploads/uploaded.py",
        "/inputs/uploads_manifest.md",
    }


# --------------------------------------------------------------------------
# Thread deletion
# --------------------------------------------------------------------------


def test_thread_activity_keeps_deletion_and_writers_apart() -> None:
    from juena_core.server.api.endpoints import ThreadActivity

    activity = ThreadActivity()

    assert activity.reserve_run("thread-1") is True
    assert activity.reserve_run("thread-1") is True
    assert activity.reserve_delete("thread-1") is False

    activity.release_run("thread-1")
    assert activity.reserve_delete("thread-1") is False
    activity.release_run("thread-1")

    assert activity.reserve_delete("thread-1") is True
    assert activity.reserve_run("thread-1") is False
    assert activity.reserve_delete("thread-1") is False

    activity.release_delete("thread-1")
    assert activity.reserve_run("thread-1") is True
    activity.release_run("thread-1")


def test_delete_thread_endpoint_refuses_an_active_thread(
    configured, monkeypatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from juena_core.server.api import endpoints as api_endpoints
    from juena_core.server.api.endpoints import ThreadActivity, build_api_router
    from juena_core.server.database.connection import get_db_session

    user_id = uuid4()
    deleted: list[str] = []

    class _Session:
        async def delete(self, value: Any) -> None:
            deleted.append(value.thread_id)

        async def commit(self) -> None:
            deleted.append("committed")

    async def fake_get_owned_chat(session, owner_id, thread_id, agent_id=None):
        return SimpleNamespace(thread_id=thread_id, user_id=owner_id)

    monkeypatch.setattr(api_endpoints, "get_owned_chat", fake_get_owned_chat)
    activity = ThreadActivity()
    assert activity.reserve_run("thread-123") is True
    app = FastAPI()
    app.include_router(
        build_api_router(
            local_principal(user_id=user_id),
            thread_activity=activity,
        )
    )
    app.dependency_overrides[get_db_session] = lambda: _Session()
    try:
        with TestClient(app) as client:
            response = client.delete("/threads/thread-123")
    finally:
        activity.release_run("thread-123")

    assert response.status_code == 409
    assert response.json() == {"detail": "Thread has an active operation"}
    assert deleted == []


def test_delete_thread_endpoint_removes_persisted_state(configured, monkeypatch, tmp_path) -> None:
    """Deleting a conversation empties every store that kept part of it.

    A thread leaves traces in three places, and the route is the only thing
    that knows about all of them: the checkpointer holds the graph state, the
    artifact store holds generated files, and an application may have staged
    input files in a workspace. Forgetting one leaves a user's data behind
    after they asked for it to be gone, which no per-store test would notice.
    """

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from juena_core.server.api import endpoints as api_endpoints
    from juena_core.server.api.endpoints import ThreadWorkspace, build_api_router
    from juena_core.server.database.connection import get_db_session

    user_id = uuid4()
    deleted: dict[str, Any] = {}

    class _Checkpointer:
        async def adelete_thread(self, thread_id: str) -> None:
            deleted["checkpointer"] = thread_id

    class _Session:
        async def delete(self, value: Any) -> None:
            deleted["chat"] = value.thread_id

        async def commit(self) -> None:
            deleted["committed"] = True

    async def fake_get_owned_chat(session, owner_id, thread_id, agent_id=None):
        return SimpleNamespace(thread_id=thread_id, user_id=owner_id)

    async def fake_delete_workspace(*, user_id: str, thread_id: str) -> None:
        deleted["workspace"] = (user_id, thread_id)

    store = ArtifactStore(root=tmp_path / "artifacts", audit_file=tmp_path / "audit.jsonl")
    monkeypatch.setattr(api_endpoints, "get_owned_chat", fake_get_owned_chat)
    monkeypatch.setattr(api_endpoints, "get_checkpointer", lambda: _Checkpointer())
    set_artifact_store_for_tests(store)
    reference = store.register_artifact(
        user_id=str(user_id),
        thread_id="thread-123",
        run_id=None,
        filename="analysis.py",
        content=b"print('ok')\n",
    )

    app = FastAPI()
    app.include_router(
        build_api_router(
            local_principal(user_id=user_id),
            workspace=ThreadWorkspace(delete=fake_delete_workspace),
        )
    )
    app.dependency_overrides[get_db_session] = lambda: _Session()
    try:
        with TestClient(app) as client:
            response = client.delete("/threads/thread-123")
        remaining = store.get(str(user_id), reference.artifact_id)
    finally:
        set_artifact_store_for_tests(None)

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "thread_id": "thread-123",
        "message": "Thread thread-123 deleted successfully",
    }
    assert deleted["checkpointer"] == "thread-123"
    assert deleted["workspace"] == (str(user_id), "thread-123")
    assert deleted["chat"] == "thread-123"
    assert deleted["committed"] is True
    assert remaining is None


def test_delete_thread_endpoint_reports_workspace_cleanup_failure(
    configured, monkeypatch, tmp_path
) -> None:
    """A surviving workspace must not be reported as a successful deletion."""

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from juena_core.server.api import endpoints as api_endpoints
    from juena_core.server.api.endpoints import (
        ThreadActivity,
        ThreadWorkspace,
        build_api_router,
    )
    from juena_core.server.database.connection import get_db_session

    user_id = uuid4()
    deleted: dict[str, Any] = {}

    class _Checkpointer:
        async def adelete_thread(self, thread_id: str) -> None:
            deleted["checkpointer"] = thread_id

    class _Session:
        async def delete(self, value: Any) -> None:
            deleted["chat"] = value.thread_id

        async def commit(self) -> None:
            deleted["committed"] = True

    async def fake_get_owned_chat(session, owner_id, thread_id, agent_id=None):
        return SimpleNamespace(thread_id=thread_id, user_id=owner_id)

    async def fail_delete_workspace(*, user_id: str, thread_id: str) -> None:
        raise OSError("workspace is still mounted")

    monkeypatch.setattr(api_endpoints, "get_owned_chat", fake_get_owned_chat)
    monkeypatch.setattr(api_endpoints, "get_checkpointer", lambda: _Checkpointer())
    set_artifact_store_for_tests(
        ArtifactStore(root=tmp_path / "artifacts", audit_file=tmp_path / "audit.jsonl")
    )

    activity = ThreadActivity()
    app = FastAPI()
    app.include_router(
        build_api_router(
            local_principal(user_id=user_id),
            workspace=ThreadWorkspace(delete=fail_delete_workspace),
            thread_activity=activity,
        )
    )
    app.dependency_overrides[get_db_session] = lambda: _Session()
    try:
        with TestClient(app) as client:
            response = client.delete("/threads/thread-123")
    finally:
        set_artifact_store_for_tests(None)

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to delete thread state"}
    assert deleted == {}
    assert activity.reserve_run("thread-123") is True
    activity.release_run("thread-123")


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("with_files", [True, False])
def test_new_message_cannot_replace_a_paused_turn(configured, monkeypatch, supported, with_files):
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.types import interrupt

    from juena_core.server.api import endpoints as api_endpoints
    from juena_core.server.database.connection import get_db_session

    def ask(state):
        answer = interrupt({"kind": "clarification" if supported else "unknown", "question": "Which sample?"})
        return {"messages": [AIMessage(content=str(answer))]}

    builder = StateGraph(MessagesState)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "paused"}}
    graph.invoke({"messages": [HumanMessage(content="original request")]}, config)
    before = graph.get_state(config)

    monkeypatch.setattr(api_endpoints, "get_agent", AsyncMock(return_value=graph))
    owned = AsyncMock(return_value=SimpleNamespace(thread_id="paused"))
    monkeypatch.setattr(api_endpoints, "ensure_owned_chat", owned)
    monkeypatch.setattr(api_endpoints, "get_owned_chat", owned)
    stage = AsyncMock()
    app = FastAPI()
    app.include_router(api_endpoints.build_api_router(
        local_principal(user_id=uuid4()), workspace=api_endpoints.ThreadWorkspace(stage=stage),
    ))
    app.dependency_overrides[get_db_session] = lambda: SimpleNamespace(commit=AsyncMock())
    with TestClient(app) as client:
        if with_files:
            response = client.post("/test/stream_with_files", data={
                "thread_id": "paused", "message": "continue",
            }, files={"attachments": ("sample.txt", b"new data", "text/plain")})
        else:
            response = client.post("/test/stream", json={"thread_id": "paused", "message": "continue"})
        assert '"type": "error"' in response.text
        assert ("pending" if supported else "paused") in response.text
        restored = client.get("/threads/paused/pending-interrupt", params={"agent_id": "test"})
        assert restored.status_code == (200 if supported else 409)
        if supported:
            assert restored.json()["clarification"]["question"] == "Which sample?"
        else:
            assert "paused" in restored.json()["detail"]
    stage.assert_not_called()
    after = graph.get_state(config)
    assert after.values == before.values
    assert after.tasks == before.tasks


@pytest.mark.parametrize("origin", ["*", "https://*.example", "https://example/path", "null"])
def test_browser_cors_rejects_nonexplicit_origins(local, origin):
    with pytest.raises(ValueError, match="explicit HTTP origins"):
        create_app(principal=local, browser_origins=(origin,))


def test_browser_cors_allows_only_configured_credentialed_origin(local):
    from fastapi.testclient import TestClient
    client = TestClient(create_app(principal=local, browser_origins=("http://localhost:9501",)))
    headers = {"Origin": "http://localhost:9501", "Access-Control-Request-Method": "PUT",
               "Access-Control-Request-Headers": "content-type"}
    response = client.options("/threads/test/filesystem/file", headers=headers)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:9501"
    assert response.headers["access-control-allow-credentials"] == "true"
    response = client.options("/threads/test/filesystem/file", headers={**headers, "Origin": "https://evil.example"})
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


# --------------------------------------------------------------------------
# The browser-origin guard
#
# A browser attaches the session cookie to any request aimed at this server,
# including one a *different* website asked it to send. Browsers treat every
# host under one parent domain as the same "site", so the cookie's SameSite
# rule does not stop a page on a neighbouring intranet host. What does is the
# ``Origin`` header: the browser states which page sent the request, and the
# server refuses a request that changes something unless that page is its own.
# --------------------------------------------------------------------------

OUR_ORIGIN = "https://juena.example"


def _guarded_client(principal, **create_app_arguments: Any):
    """A real ``create_app`` plus two application routes that need no database."""

    from fastapi import APIRouter
    from fastapi.testclient import TestClient

    extra = APIRouter(prefix="/auth")

    @extra.post("/logout")
    async def logout() -> dict:
        return {"reached": "logout"}

    @extra.post("/acs")
    async def assertion_consumer_service() -> dict:
        return {"reached": "acs"}

    return TestClient(create_app(
        principal=principal, browser_origins=(OUR_ORIGIN,), extra_routers=(extra,),
        **create_app_arguments,
    ))


def _is_origin_refusal(response) -> bool:
    return response.status_code == 403 and response.json()["detail"]["code"] == "origin_not_allowed"


@pytest.mark.parametrize("origin", [
    "https://other.example",            # a neighbouring website
    "http://juena.example",             # our host name, but not over HTTPS
    "https://juena.example.evil.test",  # only starts like ours
    "null",                             # a sandboxed frame hides where it is from
])
def test_a_foreign_page_cannot_post_to_the_application(local, origin) -> None:
    response = _guarded_client(local).post("/auth/logout", headers={"Origin": origin})

    assert _is_origin_refusal(response)


def test_a_foreign_page_cannot_start_a_run_with_a_form_upload(local) -> None:
    """The route a plain HTML form can reach: multipart needs no browser pre-check."""

    response = _guarded_client(local).post(
        "/stream_with_files",
        data={"message": "do something on this user's account"},
        files={"attachments": ("notes.txt", b"hello", "text/plain")},
        headers={"Origin": "https://other.example", "Sec-Fetch-Site": "same-site"},
    )

    assert _is_origin_refusal(response)


def test_a_browser_request_that_hides_its_origin_is_refused(local) -> None:
    """Only a browser sends ``Sec-Fetch-Site``, and a browser always knows its origin."""

    response = _guarded_client(local).post("/auth/logout", headers={"Sec-Fetch-Site": "cross-site"})

    assert _is_origin_refusal(response)


def test_our_own_page_and_server_side_clients_still_post(local) -> None:
    client = _guarded_client(local)

    from_our_page = client.post("/auth/logout", headers={"Origin": OUR_ORIGIN})
    # The Streamlit server calls the API with httpx, which sends neither header.
    from_python = client.post("/auth/logout")

    assert from_our_page.json() == {"reached": "logout"}
    assert from_python.json() == {"reached": "logout"}


def test_reading_is_never_refused_by_origin(local) -> None:
    response = _guarded_client(local).get("/health", headers={"Origin": "https://other.example"})

    assert response.status_code == 200


def test_an_exempt_path_accepts_a_foreign_origin(local) -> None:
    """An identity provider posts the sign-in result from its own website."""

    headers = {"Origin": "https://idp.example"}

    refused = _guarded_client(local).post("/auth/acs", headers=headers)
    exempted = _guarded_client(local, origin_exempt_paths=("/auth/acs",))

    assert _is_origin_refusal(refused)
    assert exempted.post("/auth/acs", headers=headers).json() == {"reached": "acs"}
    assert _is_origin_refusal(exempted.post("/auth/logout", headers=headers))


@pytest.mark.parametrize("content_type", [None, "text/plain"])
def test_a_json_route_refuses_a_body_that_is_not_declared_as_json(local, content_type) -> None:
    """Why the JSON routes were never reachable from a foreign page.

    A browser lets any page send a body with no content type, or as plain text,
    without asking the server first. Declaring it as JSON makes the browser ask,
    and the answer is no. That only helps while the server refuses to read an
    undeclared body as JSON, which is a FastAPI default this test pins.
    """

    from fastapi.testclient import TestClient

    from juena_core.server.database.connection import get_db_session

    app = create_app(principal=local)
    app.dependency_overrides[get_db_session] = lambda: SimpleNamespace()
    headers = {"Content-Type": content_type} if content_type else {}

    response = TestClient(app).post("/stream", content=b'{"message": "hello"}', headers=headers)

    assert response.status_code == 422


def test_a_new_conversation_cannot_take_a_reserved_thread_id(local) -> None:
    """A client names its own thread, and the checkpointer keys state by that name.

    Applications also checkpoint work no user owns under prefixed names, such
    as ``research:<job id>`` for background research. Without
    this refusal a caller who knew such a name could register it as their own
    conversation and read the state stored under it.
    """

    from fastapi.testclient import TestClient

    from juena_core.server.database.connection import get_db_session

    class _EmptyDatabase:
        added: list[Any] = []

        async def get(self, model: Any, key: Any) -> None:
            return None

        def add(self, row: Any) -> None:
            self.added.append(row)

        async def flush(self) -> None:
            return None

        async def commit(self) -> None:
            return None

    database = _EmptyDatabase()
    app = create_app(principal=local)
    app.dependency_overrides[get_db_session] = lambda: database

    response = TestClient(app).post(
        "/chats", json={"agent_id": "test", "thread_id": "research:7b0e7c6e-0d5c-4d0a-9a43-1f2f6f1d2c11"}
    )

    assert response.status_code == 404
    assert database.added == []
