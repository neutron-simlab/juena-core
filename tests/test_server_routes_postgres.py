"""Core's routes, through a real application against a real Postgres.

Requires the throwaway database:
``docker compose -f tests/compose.postgres.yml up -d --wait``

These do not skip when Postgres is unreachable. The properties here are about
what the running application does — whether the lifespan wrote a row before
serving, whether a route refuses a thread belonging to another agent — and a
skip would turn "not measured" into "passed".

The agent registered here is a two-node graph, not a model. Every property
under test is decided before the graph is invoked, or by the checkpointer after
it is; none of it depends on what a language model would say.
"""

from __future__ import annotations

from pathlib import Path
from datetime import timedelta
import json
from typing import TypedDict
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from juena_core import config as config_module
from juena_core.config import CoreSettings
from juena_core.schema.llm_models import BlabladorModelName
from juena_core.server.agent import registry as registry_module
from juena_core.server.database import connection as connection_module
from juena_core.server.database.checkpointer import get_checkpointer
from juena_core.server.database.models import Base, Chat, User, utc_now
from juena_core.server.identity import local_principal
from juena_core.server.service import create_app

DSN = "postgresql://juena_core_test:juena_core_test@127.0.0.1:55432/juena_core_test"

SIMULATOR = "simulator"
ADVANCED = "advanced_mode"


def make_settings(**overrides: object) -> CoreSettings:
    values: dict[str, object] = {
        "OPENAI_API_KEY": None,
        "BLABLADOR_API_KEY": None,
        "BLABLADOR_BASE_URL": None,
        "MAX_TOKENS": 10_000,
        "TIMEOUT_SECONDS": 60,
        "MAX_RETRIES": 3,
        "DEFAULT_PROVIDER": "blablador",
        "DEFAULT_MODEL": BlabladorModelName.GPT_OSS.value,
        "OPENAI_AVAILABLE_MODELS": None,
        "BLABLADOR_AVAILABLE_MODELS": None,
        "OPENAI_DEFAULT_MODEL": "gpt-4o-mini",
        "BLABLADOR_DEFAULT_MODEL": BlabladorModelName.GPT_OSS.value,
        "STREAM_TOOL_PAYLOADS": False,
        "DATABASE_URL": DSN,
        "DATABASE_POOL_MAX_SIZE": 5,
        "SESSION_TTL_HOURS": 8,
        "FALLBACK_PROVIDER": None,
        "EXECUTE_TIMEOUT_SECONDS": 600,
        "ARTIFACT_ROOT": Path("/tmp/juena-core-route-artifacts"),
        "AUDIT_FILE": Path("/tmp/juena-core-route-artifacts/audit.jsonl"),
        "LOG_LEVEL": "INFO",
        "BIND_HOST": "127.0.0.1",
        "API_PUBLISHED": False,
    }
    values.update(overrides)
    return CoreSettings(**values)  # type: ignore[arg-type]


class _State(TypedDict):
    messages: list


def _noop(state: _State) -> dict:
    return {}


async def _agent_factory(provider: str, model: str):
    """Compile against the live checkpointer, as a real factory does.

    A factory runs on the first request, inside the lifespan, so
    ``get_checkpointer()`` is available — and without it ``aget_state`` raises
    "No checkpointer set", which is what a pending-interrupt lookup calls.
    """

    graph = StateGraph(_State)
    graph.add_node("noop", _noop)
    graph.add_edge(START, "noop")
    graph.add_edge("noop", END)
    return object(), graph.compile(checkpointer=get_checkpointer())


@pytest.fixture
def user_id() -> UUID:
    return uuid4()


@pytest.fixture
def client(monkeypatch, user_id, request, tmp_path):
    """A running application, with the schema rebuilt from nothing."""

    monkeypatch.setattr(config_module, "_settings", make_settings())
    monkeypatch.setattr(registry_module, "_agent_registry", {})
    monkeypatch.setattr(registry_module, "_agent_factories", {})
    monkeypatch.setattr(registry_module, "DEFAULT_AGENT", None)
    registry_module.register_agent_factory(SIMULATOR, _agent_factory, set_as_default=True)
    registry_module.register_agent_factory(ADVANCED, _agent_factory)

    filesystem = None
    if getattr(request, "param", False):
        from juena_core.filesystem import service
        from juena_core.filesystem.storage import WorkspaceStore
        filesystem = service.ConversationFilesystem(WorkspaceStore(tmp_path / "workspaces"), identity_secret="postgres-tests-identity-secret-32-characters")
        monkeypatch.setattr(service, "_filesystem", filesystem)
        registry_module.register_agent_factory(SIMULATOR, _filesystem_agent_factory, set_as_default=True)
    upload_policy = None
    conversion = None
    if getattr(request, "param", None) in {"tiff", "analysis"}:
        from deepagents.middleware.filesystem import FilesystemState
        from juena_core.schema.upload_limits import UploadPolicy
        formats = {".tif", ".tiff"}
        if request.param == "analysis":
            from juena_core.server.chat.pdf_conversion import PdfConversion
            formats.add(".pdf")
            conversion = PdfConversion(lambda raw, name: "converted text", timeout_seconds=5)
        upload_policy = UploadPolicy(binary_suffixes=frozenset(formats), max_binary_bytes=64 * 1024**2, max_total_bytes=96 * 1024**2)
        async def binary_factory(provider, model):
            graph = StateGraph(FilesystemState)
            graph.add_node("noop", _noop)
            graph.add_edge(START, "noop")
            graph.add_edge("noop", END)
            return object(), graph.compile(checkpointer=get_checkpointer())
        registry_module.register_agent_factory(SIMULATOR, binary_factory, set_as_default=True)
    if getattr(request, "param", None) == "levels":
        _SEEN_LEVELS.clear()
        registry_module.register_agent_factory(SIMULATOR, _level_agent_factory, set_as_default=True)
    from juena_core.server.api.endpoints import ThreadWorkspace
    analysis = getattr(request, "param", None) == "analysis"
    app = create_app(principal=local_principal(user_id=user_id), title="test-app", filesystem=filesystem,
                     upload_policy=upload_policy, pdf_conversion=conversion, run_controls=analysis, workspace=ThreadWorkspace(analysis=analysis))
    with TestClient(app) as running:
        yield running


@pytest.fixture(autouse=True)
def _empty_schema():
    """Drop and rebuild the tables around each test, synchronously."""

    import psycopg

    def reset() -> None:
        with psycopg.connect(DSN, autocommit=True) as connection:
            connection.execute("DROP SCHEMA public CASCADE")
            connection.execute("CREATE SCHEMA public")

    reset()
    yield
    reset()


def _create_chat(client: TestClient, agent_id: str) -> str:
    response = client.post("/chats", json={"agent_id": agent_id, "title": "T"})
    assert response.status_code == 201, response.text
    return response.json()["thread_id"]


async def _filesystem_agent_factory(provider: str, model: str):
    from deepagents.middleware.filesystem import FilesystemState
    from langgraph.types import interrupt
    from juena_core.agents.specialist_runtime import build_specialist_backend
    from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext

    backend = build_specialist_backend(workspace_writable=True)

    async def observe(state):
        if "cancel" in state["messages"][-1].content:
            import asyncio
            await asyncio.sleep(60)
        if "pause" in state["messages"][-1].content:
            interrupt({"kind": "clarification", "question": "Continue?"})
        read = await backend.aread("/workspace/uploads/code.py")
        assert read.error is None, read.error
        # A nested working file appears without registration as a chat artifact.
        await backend.awrite("/workspace/nested/observed.py", read.file_data["content"])
        written = await backend.awrite("/findings/committed.md", "Specialist observation")
        assert written.error is None, written.error
        return {}

    graph = StateGraph(FilesystemState, context_schema=RuntimeModelContext)
    graph.add_node("observe", observe)
    graph.add_edge(START, "observe")
    graph.add_edge("observe", END)
    return object(), graph.compile(checkpointer=get_checkpointer())


@pytest.mark.parametrize("client", [True], indirect=True)
def test_shared_files_through_real_stream_checkpoint_and_deletion(client, user_id):
    from juena_core.filesystem import get_filesystem
    from juena_core.filesystem.storage import WorkspaceOwnershipError
    thread_id = _create_chat(client, SIMULATOR)
    base = f"/threads/{thread_id}/filesystem"
    content = b"\xef\xbb\xbfvalue = 42\r\n"
    response = client.post(f"/{SIMULATOR}/stream_with_files", data={
        "thread_id": thread_id, "message": "Inspect this file",
    }, files=[("attachments", ("code.py", content, "text/plain"))])
    assert response.status_code == 200, response.text
    assert '"type": "error"' not in response.text, response.text
    assert client.get(base + "/download", params={"path": "/workspace/nested/observed.py"}).content == content.replace(b"\r\n", b"\n")
    preview = client.get(base + "/file", params={"path": "/workspace/uploads/code.py"}).json()
    assert preview["editable"] is True
    payload = {"path": preview["path"], "revision": preview["revision"], "text": "value = 99\n"}
    assert client.put(base + "/file", json=payload).status_code == 200
    assert client.put(base + "/file", json=payload).status_code == 409
    assert client.get(base + "/file", params={"path": "/findings/committed.md"}).json()["editable"] is False
    fs = get_filesystem()
    files = fs.for_thread(str(user_id), thread_id)
    with files.guard(operation=True, shared=True):
        assert client.delete(f"/threads/{thread_id}").status_code == 409
    fs.active_workspaces = lambda: {files.workspace_id}
    assert client.delete(f"/threads/{thread_id}").status_code == 409
    fs.active_workspaces = set
    assert client.delete(f"/threads/{thread_id}").status_code == 200
    assert client.get(base).status_code == 404
    with pytest.raises(WorkspaceOwnershipError):
        files.ensure()


@pytest.mark.parametrize("client", ["tiff"], indirect=True)
def test_tiff_and_dat_survive_stream_history_reopen_and_deletion(client, user_id):
    from juena_core.filesystem import get_filesystem

    thread_id = _create_chat(client, SIMULATOR)
    base = f"/threads/{thread_id}"
    data = b"II\x2a\x00\x08\x00\x00\x00\xff\x00"
    response = client.post(f"/{SIMULATOR}/stream_with_files", data={"thread_id": thread_id, "message": "Inspect"}, files=[
        ("attachments", ("detector.TIFF", data, "application/octet-stream")),
        ("attachments", ("curve.dat", b"0 1\n", "text/plain")),
    ])
    assert response.status_code == 200 and '"type": "error"' not in response.text, response.text
    history = client.get(f"/chats/{thread_id}").json()["messages"]
    attached = next(m["custom_data"]["attachments"] for m in history if m.get("custom_data", {}).get("attachments"))
    assert attached[0] == {"name": "detector.TIFF", "size_bytes": len(data), "media_type": "image/tiff"}
    assert attached[1]["chars"] == 4
    assert client.get(base + "/filesystem/download", params={"path": "/workspace/uploads/detector.TIFF"}).content == data
    # Follow-up turns carry paths, not binary file data. Reopening history keeps the attachment metadata.
    follow = client.post(f"/{SIMULATOR}/stream", json={"thread_id": thread_id, "message": "Use it again"})
    assert follow.status_code == 200 and '"type": "error"' not in follow.text, follow.text
    assert client.get(f"/chats/{thread_id}").json()["messages"][0]["custom_data"]["attachments"] == attached
    other = get_filesystem().for_thread("another-user", thread_id)
    other.ensure()
    with pytest.raises(FileNotFoundError):
        other.read("/workspace/uploads/detector.TIFF", {})
    assert client.delete(base).status_code == 200
    assert client.get(base + "/filesystem/download", params={"path": "/workspace/uploads/detector.TIFF"}).status_code == 404


@pytest.mark.parametrize("client", [True], indirect=True)
def test_checkpointed_interrupt_blocks_edits_after_stream_returns(client, user_id):
    from juena_core.filesystem import get_filesystem
    thread_id = _create_chat(client, SIMULATOR)
    files = get_filesystem().for_thread(str(user_id), thread_id)
    files.ensure()
    path = files.add_upload("code.py", b"original")
    response = client.post(f"/{SIMULATOR}/stream", json={"thread_id": thread_id, "message": "pause"})
    assert response.status_code == 200, response.text
    assert "clarification_required" in response.text
    result = client.put(f"/threads/{thread_id}/filesystem/file", json={
        "path": path, "text": "changed", "revision": files.preview(path, {})["revision"],
    })
    assert result.status_code == 409, result.text
    assert files.store.paused(files.workspace_id)


def test_delta_files_survive_handoff_snapshots_and_restart(monkeypatch, user_id, tmp_path):
    from deepagents.backends.utils import create_file_data
    from deepagents.middleware.filesystem import FilesystemState
    from langchain_core.messages import AIMessage, HumanMessage

    from juena_core.agents.backends import FindingsStateBackend
    from juena_core.agents.delegation import SpecialistDelegate
    from juena_core.filesystem.service import ConversationFilesystem
    from juena_core.filesystem.storage import WorkspaceStore

    monkeypatch.setattr(config_module, "_settings", make_settings())
    monkeypatch.setattr(registry_module, "_agent_registry", {})
    monkeypatch.setattr(registry_module, "_agent_factories", {})
    filesystem = ConversationFilesystem(
        WorkspaceStore(tmp_path / "files"), identity_secret="delta-test-identity-secret-32-characters",
    )

    async def factory(provider, model):
        async def record(state):
            backend = FindingsStateBackend()
            result = await backend.awrite("/note.md", "Specialist evidence")
            assert result.error is None
            return {"messages": [AIMessage(content="Recorded the finding.")]}

        specialist = StateGraph(FilesystemState)
        specialist.add_node("record", record)
        specialist.add_edge(START, "record")
        specialist.add_edge("record", END)
        parent = StateGraph(FilesystemState)
        parent.add_node("delegate", SpecialistDelegate(specialist.compile(), name="specialist"))
        parent.add_edge(START, "delegate")
        parent.add_edge("delegate", END)
        return object(), parent.compile(checkpointer=get_checkpointer())

    registry_module.register_agent_factory(SIMULATOR, factory, set_as_default=True)
    thread_id = None
    expected_input = "pasted input"

    def assert_files(client):
        base = f"/threads/{thread_id}/filesystem"
        listing = client.get(base, params={"path": "/findings"})
        assert listing.status_code == 200, listing.text
        assert [entry["path"] for entry in listing.json()["entries"]] == ["/findings/note.md"]
        for path, text in (("/findings/note.md", "Specialist evidence"),
                           ("/inputs/message.txt", expected_input)):
            preview = client.get(base + "/file", params={"path": path})
            assert preview.status_code == 200, preview.text
            assert preview.json()["text"] == text
            assert preview.json()["editable"] is False
            assert client.get(base + "/download", params={"path": path}).content == text.encode()
            assert client.put(base + "/file", json={
                "path": path, "text": "overwrite", "revision": "a" * 64,
            }).status_code == 403
        # Migration must see legacy uploads in the reconstructed state too.
        assert client.get(base + "/download", params={
            "path": "/workspace/uploads/legacy.txt",
        }).content == b"legacy bytes"
        assert client.get(base + "/download", params={
            "path": "/inputs/uploads/legacy.txt",
        }).content == b"legacy bytes"

    # A second lifespan recreates the connection pool, saver, and compiled agent.
    for restart in (False, True):
        app = create_app(principal=local_principal(user_id=user_id), filesystem=filesystem)
        with TestClient(app) as client:
            if restart:
                assert_files(client)
                continue
            thread_id = _create_chat(client, SIMULATOR)
            config = {"configurable": {"thread_id": thread_id}}

            async def seed():
                graph = await registry_module.get_agent(SIMULATOR)
                await graph.ainvoke({"messages": [HumanMessage(content="Record evidence")], "files": {
                    "/inputs/message.txt": create_file_data(expected_input),
                    "/inputs/uploads/legacy.txt": create_file_data("legacy bytes"),
                }}, config)
                raw = await get_checkpointer().aget(config)
                assert not raw["channel_values"].get("files")

            client.portal.call(seed)
            assert_files(client)

            async def update_inputs():
                graph = await registry_module.get_agent(SIMULATOR)
                # Cross the real FilesystemState's 50-step snapshot interval,
                # then leave a newer delta that raw snapshot reads would miss.
                for number in range(55):
                    await graph.aupdate_state(config, {"files": {
                        "/inputs/message.txt": create_file_data(f"revision {number}"),
                    }})

            client.portal.call(update_inputs)
            expected_input = "revision 54"
            assert_files(client)


# --------------------------------------------------------------------------
# Startup
# --------------------------------------------------------------------------


def test_the_lifespan_creates_the_fixed_principals_row_before_serving(client, user_id) -> None:
    """Without this the first conversation fails on ``chats.user_id``.

    The chat is created through the real route with no manual call to
    ``ensure_principal_row``, so a lifespan that skipped it would show up here
    as a foreign-key violation rather than as a passing test.
    """

    thread_id = _create_chat(client, SIMULATOR)

    factory = connection_module.get_session_factory()

    async def stored() -> User | None:
        async with factory() as session:
            return await session.get(User, user_id)

    import asyncio

    assert asyncio.run(stored()) is not None
    assert client.get(f"/chats/{thread_id}").status_code == 200


def test_health_reports_the_application_not_the_package(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["details"]["service"] == "test-app"


# --------------------------------------------------------------------------
# A thread belongs to one agent
# --------------------------------------------------------------------------


def test_a_chat_records_the_agent_that_created_it(client) -> None:
    thread_id = _create_chat(client, SIMULATOR)
    assert client.get(f"/chats/{thread_id}").json()["agent_id"] == SIMULATOR


def test_listing_can_be_narrowed_to_one_agent(client) -> None:
    simulator_thread = _create_chat(client, SIMULATOR)
    advanced_thread = _create_chat(client, ADVANCED)

    everything = {chat["thread_id"] for chat in client.get("/chats").json()}
    narrowed = [chat["thread_id"] for chat in client.get(f"/chats?agent_id={ADVANCED}").json()]

    assert everything == {simulator_thread, advanced_thread}
    assert narrowed == [advanced_thread]


def test_authorizing_a_message_touches_chat_recency(client) -> None:
    """A new turn makes its conversation the most recent one in the list."""

    older = _create_chat(client, SIMULATOR)
    newer = _create_chat(client, SIMULATOR)
    factory = connection_module.get_session_factory()

    async def age_chats() -> None:
        async with factory() as session:
            older_chat = await session.get(Chat, older)
            newer_chat = await session.get(Chat, newer)
            assert older_chat is not None and newer_chat is not None
            older_chat.updated_at = utc_now() - timedelta(days=2)
            newer_chat.updated_at = utc_now() - timedelta(days=1)
            await session.commit()

    import asyncio

    asyncio.run(age_chats())
    assert client.get(f"/chats?agent_id={SIMULATOR}").json()[0]["thread_id"] == newer

    response = client.post(
        f"/{SIMULATOR}/stream",
        json={"message": "touch this thread", "thread_id": older},
    )
    assert response.status_code == 200
    assert client.get(f"/chats?agent_id={SIMULATOR}").json()[0]["thread_id"] == older


def test_streaming_another_agents_thread_is_not_found(client) -> None:
    thread_id = _create_chat(client, SIMULATOR)
    response = client.post(f"/{ADVANCED}/stream", json={"message": "hi", "thread_id": thread_id})
    assert response.status_code == 404
    assert response.json()["detail"] == "Chat not found"


def test_streaming_with_files_under_another_agent_is_not_found(client) -> None:
    thread_id = _create_chat(client, SIMULATOR)
    response = client.post(
        f"/{ADVANCED}/stream_with_files",
        data={"message": "hi", "thread_id": thread_id},
    )
    assert response.status_code == 404


def test_resuming_under_another_agent_is_not_found(client) -> None:
    thread_id = _create_chat(client, SIMULATOR)
    response = client.post(
        f"/{ADVANCED}/resume",
        json={
            "kind": "clarification",
            "thread_id": thread_id,
            "interrupt_id": "i-1",
            "answer": "yes",
        },
    )
    assert response.status_code == 404


def test_a_pending_interrupt_lookup_under_another_agent_is_not_found(client) -> None:
    """So a card raised by one agent cannot be answered into the other."""

    thread_id = _create_chat(client, SIMULATOR)
    response = client.get(f"/threads/{thread_id}/pending-interrupt?agent_id={ADVANCED}")
    assert response.status_code == 404


def test_the_owning_agent_reaches_its_own_thread(client) -> None:
    """The mirror of the four refusals: the checks reject a mismatch, not
    everything."""

    thread_id = _create_chat(client, SIMULATOR)
    response = client.get(f"/threads/{thread_id}/pending-interrupt?agent_id={SIMULATOR}")
    assert response.status_code == 200
    assert response.json() == {"approval": None, "clarification": None}


def test_reusing_a_thread_id_under_another_agent_is_not_found(client) -> None:
    """Ownership is checked on creation too, not only on lookup."""

    thread_id = _create_chat(client, SIMULATOR)
    response = client.post("/chats", json={"agent_id": ADVANCED, "thread_id": thread_id})
    assert response.status_code == 404


# --------------------------------------------------------------------------
# Deletion
# --------------------------------------------------------------------------


def test_a_thread_is_deleted_whichever_agent_owns_it(client) -> None:
    """The path carries no agent, and a caller may delete a conversation of
    theirs under any of them."""

    thread_id = _create_chat(client, ADVANCED)
    assert client.delete(f"/threads/{thread_id}").status_code == 200
    assert client.get(f"/chats/{thread_id}").status_code == 404


def test_deleting_an_unknown_thread_is_not_found(client) -> None:
    assert client.delete(f"/threads/{uuid4()}").status_code == 404


def test_the_workspace_hook_runs_on_delete(monkeypatch, user_id) -> None:
    """An application that materialises files outside graph state gets told to
    clean them up."""

    from juena_core.server.api.endpoints import ThreadWorkspace

    monkeypatch.setattr(config_module, "_settings", make_settings())
    monkeypatch.setattr(registry_module, "_agent_registry", {})
    monkeypatch.setattr(registry_module, "_agent_factories", {})
    monkeypatch.setattr(registry_module, "DEFAULT_AGENT", None)
    registry_module.register_agent_factory(SIMULATOR, _agent_factory, set_as_default=True)

    deleted: list[tuple[str, str]] = []

    async def remove(*, user_id: str, thread_id: str) -> None:
        deleted.append((user_id, thread_id))

    app = create_app(
        principal=local_principal(user_id=user_id),
        workspace=ThreadWorkspace(delete=remove),
    )
    with TestClient(app) as client:
        thread_id = _create_chat(client, SIMULATOR)
        assert client.delete(f"/threads/{thread_id}").status_code == 200

    assert deleted == [(str(user_id), thread_id)]


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------


def test_an_unknown_artifact_is_not_found(client) -> None:
    assert client.get(f"/artifacts/{uuid4()}").status_code == 404


@pytest.mark.parametrize("client", [True], indirect=True)
def test_deleted_conversation_identity_is_refused_by_create_and_stream(client, user_id):
    thread_id = _create_chat(client, SIMULATOR)
    assert client.delete(f"/threads/{thread_id}").status_code == 200
    assert client.get(f"/chats/{thread_id}").status_code == 410
    response = client.post("/chats", json={"thread_id": thread_id, "agent_id": SIMULATOR, "title": "stale tab"})
    assert response.status_code == 410, response.text
    response = client.post(f"/{SIMULATOR}/stream", json={"thread_id": thread_id, "message": "stale tab"})
    assert response.status_code == 410, response.text
    assert response.json()["detail"]["code"] == "conversation_deleted"
    assert all(chat["thread_id"] != thread_id for chat in client.get("/chats").json())
    assert _create_chat(client, SIMULATOR) != thread_id


@pytest.mark.parametrize("client", [True], indirect=True)
def test_begin_turn_waits_for_short_file_panel_operation(client, user_id):
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep
    from juena_core.filesystem import get_filesystem
    thread_id = _create_chat(client, SIMULATOR)
    files = get_filesystem().for_thread(str(user_id), thread_id)
    files.ensure()
    files.add_upload("code.py", b"print(1)")
    with ThreadPoolExecutor(max_workers=1) as pool:
        with files.guard():
            response = pool.submit(client.post, f"/{SIMULATOR}/stream", json={"thread_id": thread_id, "message": "Inspect"})
            sleep(0.1)
            assert not response.done()
        result = response.result(timeout=10)
    assert result.status_code == 200
    assert '"type": "error"' not in result.text, result.text


@pytest.mark.parametrize("client", [True], indirect=True)
@pytest.mark.parametrize("during_send", [False, True])
def test_cancelled_stream_releases_operation_and_does_not_pin_scratch(client, user_id, during_send):
    import asyncio
    import json
    import os
    from juena_core.filesystem import get_filesystem
    thread_id = _create_chat(client, SIMULATOR)
    files = get_filesystem().for_thread(str(user_id), thread_id)
    files.ensure()
    files.path("/workspace/.scratch/temp.py").write_text("temporary")
    body = json.dumps({"thread_id": thread_id, "message": "cancel this response"}).encode()

    async def disconnect():
        received = False
        first, left = asyncio.Event(), asyncio.Event()
        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            await left.wait()
            return {"type": "http.disconnect"}
        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                first.set()
                if during_send:
                    await asyncio.Event().wait()
        scope = {"type": "http", "http_version": "1.1", "method": "POST",
                 "scheme": "http", "path": f"/{SIMULATOR}/stream", "root_path": "",
                 "query_string": b"", "headers": [(b"content-type", b"application/json")],
                 "server": ("localhost", 80), "client": ("127.0.0.1", 1)}
        serving = asyncio.create_task(client.app(scope, receive, send))
        await asyncio.wait_for(first.wait(), 5)
        await asyncio.sleep(0.1)
        left.set()
        await asyncio.wait_for(serving, 5)
    client.portal.call(disconnect)
    assert not files.store.paused(files.workspace_id)
    with files.guard(operation=True):
        pass
    os.utime(files.store.workspace_root(files.workspace_id), (1, 1))
    assert files.store.cleanup_expired(set()) == 1


@pytest.mark.parametrize("client", [True], indirect=True)
def test_create_waits_for_deletion_then_rechecks_tombstone(client, user_id):
    from concurrent.futures import ThreadPoolExecutor
    from time import sleep
    from juena_core.filesystem import get_filesystem
    thread_id = str(uuid4())
    files = get_filesystem().for_thread(str(user_id), thread_id)
    files.ensure()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with files.guard(operation=True):
            create = pool.submit(client.post, "/chats", json={"thread_id": thread_id, "agent_id": SIMULATOR})
            sleep(0.1)
            assert not create.done()
            files.store.delete(files.workspace_id, files.tenant_id)
        assert create.result(timeout=5).status_code == 410
    assert all(chat["thread_id"] != thread_id for chat in client.get("/chats").json())


# --------------------------------------------------------------------------
# Thinking levels: the turn owns its level
# --------------------------------------------------------------------------

#: The level each model call of the level agent saw, in order.
_SEEN_LEVELS: list[str | None] = []


async def _level_agent_factory(provider: str, model: str):
    """A supervisor-shaped agent that records the level every model call sees.

    Each turn asks one question with ``ask_user``, then answers once resumed.
    """

    from deepagents.middleware.filesystem import FilesystemState
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from juena_core.agents.ask_user import build_ask_user_tool
    from juena_core.agents.thinking_level import TurnLevelMiddleware
    from juena_core.server.agent.runtime_model_middleware import RuntimeModelContext

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
            return self

    class SeeLevel(AgentMiddleware):
        # The `files` channel, so an upload can be staged as on the real agent.
        state_schema = FilesystemState

        async def awrap_model_call(self, request, handler):  # noqa: ANN001
            _SEEN_LEVELS.append(request.runtime.context.level)
            return await handler(request)

    ask = {"name": "ask_user", "args": {"question": "Which one?"}, "id": "ask-1"}
    graph = create_agent(
        Model(responses=[AIMessage("", tool_calls=[ask]), AIMessage("Done.")]),
        tools=[build_ask_user_tool(SIMULATOR)],
        middleware=[TurnLevelMiddleware(), SeeLevel()],
        context_schema=RuntimeModelContext,
        checkpointer=get_checkpointer(),
    )
    return object(), graph


def _resume(client: TestClient, thread_id: str) -> None:
    pending = client.get(f"/threads/{thread_id}/pending-interrupt").json()["clarification"]
    response = client.post("/resume", json={
        "kind": "clarification", "thread_id": thread_id,
        "interrupt_id": pending["interrupt_id"], "answer": "the first",
    })
    assert response.status_code == 200, response.text
    assert "Done." in response.text


@pytest.mark.parametrize("client", ["levels"], indirect=True)
def test_a_resume_runs_at_the_level_its_turn_started_with(client) -> None:
    """The resume sends no level, as the UI's does: the server reads the
    turn's own from the checkpoint. The next turn uses whatever it is sent."""
    thread_id = _create_chat(client, SIMULATOR)
    response = client.post("/stream", json={"thread_id": thread_id, "message": "go", "level": "deep"})
    assert response.status_code == 200, response.text
    assert "clarification_required" in response.text

    _resume(client, thread_id)
    response = client.post("/stream", json={"thread_id": thread_id, "message": "again"})
    assert response.status_code == 200, response.text

    assert _SEEN_LEVELS == ["deep", "deep", None]


@pytest.mark.parametrize("client", ["levels"], indirect=True)
def test_a_turn_with_an_upload_carries_its_level_through_staging_and_resume(client) -> None:
    """The browser's upload path: a real multipart body with a file."""
    thread_id = _create_chat(client, SIMULATOR)
    response = client.post(
        "/stream_with_files",
        data={"thread_id": thread_id, "message": "go", "level": "balanced"},
        files=[("attachments", ("curve.dat", b"0 1\n", "text/plain"))],
    )
    assert response.status_code == 200 and '"type": "error"' not in response.text, response.text
    _resume(client, thread_id)

    assert _SEEN_LEVELS == ["balanced", "balanced"]
    history = client.get(f"/chats/{thread_id}").json()["messages"]
    attached = next(m["custom_data"]["attachments"] for m in history if m.get("custom_data", {}).get("attachments"))
    assert attached[0]["name"] == "curve.dat"


@pytest.mark.parametrize("client", ["levels"], indirect=True)
def test_an_unknown_level_is_refused_and_an_omitted_one_means_none(client) -> None:
    thread_id = _create_chat(client, SIMULATOR)
    assert client.post("/stream", json={"thread_id": thread_id, "message": "go", "level": "quick"}).status_code == 422
    response = client.post("/stream_with_files", data={"thread_id": thread_id, "message": "go", "level": "quick"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported level: quick"
    assert _SEEN_LEVELS == []

    response = client.post("/stream_with_files", data={"thread_id": thread_id, "message": "go", "level": " "})
    assert response.status_code == 200, response.text
    assert _SEEN_LEVELS == [None]


def _frames(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


def _record_analysis_runs(monkeypatch):
    """Return the inputs of every analysis run the API prepares, in order."""
    from juena_core.sandbox import opensandbox_run

    seen = []

    class Recording(opensandbox_run.OpenSandboxRun):
        def __init__(self, control, files, inputs):
            seen.append(list(inputs))
            super().__init__(control, files, inputs)

    monkeypatch.setattr(opensandbox_run, "OpenSandboxRun", Recording)
    return seen


def _last_human(client: TestClient, thread_id: str):
    async def read():
        graph = await registry_module.get_agent(SIMULATOR)
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        return [m for m in state.values["messages"] if m.type == "human"][-1]

    return client.portal.call(read)


@pytest.mark.parametrize("client", ["analysis"], indirect=True)
def test_eligible_uploads_reach_later_messages_and_named_files_are_required(client, user_id, monkeypatch):
    pytest.importorskip("opensandbox")
    from juena_core.filesystem import service
    from pdf_samples import text_pdf

    seen = _record_analysis_runs(monkeypatch)
    thread_id = _create_chat(client, SIMULATOR)
    data = {"thread_id": thread_id, "message": "Fit the scan"}
    scan, markdown = "/workspace/uploads/scan.csv", "/workspace/uploads/paper.pdf.md"
    first = client.post("/stream_with_files", data=data, files={"attachments": ("scan.csv", b"1\n2\n9\n", "text/plain")})
    assert not any(f["type"] == "error" for f in _frames(first)), first.text
    # Another day: no attachment, and nothing chosen in the browser.
    later = client.post("/stream", json={**data, "message": "now the median"})
    assert not any(f["type"] == "error" for f in _frames(later)), later.text
    assert seen == [[{"path": scan, "required": False}]] * 2
    human = _last_human(client, thread_id)
    assert human.additional_kwargs["analysis_files"] == [{"path": scan, "required": False}]
    assert f'Read-only analysis inputs (exact paths): ["{scan}"]' in human.content

    files = service.get_filesystem().for_thread(str(user_id), thread_id)
    fit = "/workspace/outputs/fit params.json"
    files.store.put(files.workspace_id, fit, b"{}", create=True)
    client.post("/stream_with_files", data=data,
                files={"attachments": ("paper.pdf", text_pdf(["Neutron scattering"]), "application/pdf")})
    assert seen[-1] == [{"path": markdown, "required": False}, {"path": scan, "required": False}]
    named = client.post("/stream", json={**data, "message": 'refit @"/workspace/outputs/fit params.json" with @paper.pdf'})
    assert not any(f["type"] == "error" for f in _frames(named)), named.text
    assert seen[-1] == [{"path": fit, "required": True}, {"path": markdown, "required": True},
                        {"path": scan, "required": False}]

    # A named file that cannot be analysed refuses the message, which is not stored.
    with open(files.path("/workspace/uploads/big.tif", write=True), "wb") as handle:
        handle.truncate(64 * 1024**2 + 1)
    stored = len(client.get(f"/chats/{thread_id}").json()["messages"])
    refused = _frames(client.post("/stream", json={**data, "message": "inspect @big.tif"}))
    assert [f["content"] for f in refused if f["type"] == "error"] == ["@big.tif is over the 64 MiB per-file limit"]
    assert len(client.get(f"/chats/{thread_id}").json()["messages"]) == stored

    # An older client's grant, even an empty one, is refused rather than widened.
    for grant in ([{"path": scan, "revision": "0" * 64}], []):
        for response in (
            client.post("/stream", json={**data, "selected_files": grant}),
            client.post("/stream_with_files", data={**data, "selected_files": json.dumps(grant)}),
        ):
            assert response.status_code == 422 and "selected_files is no longer supported" in response.text
    assert client.post("/stream", json=data).status_code == 200


async def _pausing_factory(provider: str, model: str):
    from deepagents.middleware.filesystem import FilesystemState
    from langgraph.types import interrupt

    def ask(state):
        interrupt({"kind": "clarification", "question": "Continue?"})
        return {}

    graph = StateGraph(FilesystemState)
    graph.add_node("ask", ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    return object(), graph.compile(checkpointer=get_checkpointer())


@pytest.mark.parametrize("client", ["analysis"], indirect=True)
def test_a_resumed_turn_keeps_its_inputs_including_an_older_revision_grant(client, user_id, monkeypatch):
    pytest.importorskip("opensandbox")
    from juena_core.filesystem import service

    registry_module.register_agent_factory(SIMULATOR, _pausing_factory, set_as_default=True)
    seen = _record_analysis_runs(monkeypatch)

    def resume(thread_id):
        pending = client.get(f"/threads/{thread_id}/pending-interrupt").json()["clarification"]
        response = client.post("/resume", json={"kind": "clarification", "thread_id": thread_id,
                                                 "interrupt_id": pending["interrupt_id"], "answer": "yes"})
        assert response.status_code == 200 and '"type": "error"' not in response.text, response.text

    thread_id = _create_chat(client, SIMULATOR)
    files = service.get_filesystem().for_thread(str(user_id), thread_id)
    files.ensure()
    fit = "/workspace/outputs/fit.json"
    revision = files.store.put(files.workspace_id, fit, b"{}", create=True)
    paused = client.post("/stream", json={"thread_id": thread_id, "message": f"refit @{fit}"})
    assert "clarification_required" in paused.text, paused.text
    resume(thread_id)
    assert seen == [[{"path": fit, "required": True}]] * 2

    # A turn paused by the previous release stored {path: revision}.
    older = _create_chat(client, SIMULATOR)

    async def pause_with_an_older_grant():
        graph = await registry_module.get_agent(SIMULATOR)
        await graph.ainvoke({"messages": [HumanMessage(content="refit", additional_kwargs={
            "analysis_files": {fit: revision}})]}, {"configurable": {"thread_id": older}})

    client.portal.call(pause_with_an_older_grant)
    resume(older)
    assert seen[-1] == [{"path": fit, "required": True, "revision": revision}]


async def _asks_twice_factory(provider: str, model: str):
    """A supervisor whose specialist asks two questions before it reports."""
    from deepagents.backends import StateBackend
    from deepagents.middleware.subagents import SubAgentMiddleware
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    from juena_core.agents.ask_user import build_ask_user_tool
    from juena_core.agents.delegation import with_delegation_boundary
    from juena_core.agents.steering import SteeringMiddleware

    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
            _SEEN_BY_MODELS.append([(m.type, m.content) for m in messages])
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def call(name: str, **args: object) -> AIMessage:
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": str(uuid4())}])

    specialist = create_agent(
        Model(responses=[
            call("ask_user", question="Which shape?", options=["Sphere", "Cylinder"]),
            call("ask_user", question="Which q unit?"),
            AIMessage("report"),
        ]),
        tools=[build_ask_user_tool("specialist")],
        middleware=[SteeringMiddleware("specialist")],
    )
    boundary = with_delegation_boundary([{"name": "specialist", "description": "fits", "runnable": specialist}])
    supervisor = create_agent(
        Model(responses=[call("task", subagent_type="specialist", description="fit"), AIMessage("Done.")]),
        middleware=[
            SteeringMiddleware("supervisor"),
            SubAgentMiddleware(backend=lambda runtime: StateBackend(runtime), subagents=boundary),
        ],
        checkpointer=get_checkpointer(),
    )
    return object(), supervisor


_SEEN_BY_MODELS: list[list[tuple[str, str]]] = []


def test_answered_questions_stay_in_the_history_but_are_not_sent_to_a_model(client) -> None:
    """The specialist's questions are in no message of the conversation itself."""
    registry_module.register_agent_factory(SIMULATOR, _asks_twice_factory, set_as_default=True)
    _SEEN_BY_MODELS.clear()
    thread_id = _create_chat(client, SIMULATOR)

    def history() -> list[tuple[str, str | None]]:
        messages = client.get(f"/chats/{thread_id}").json()["messages"]
        return [(m["content"], m["custom_data"].get("answered_question", {}).get("question")) for m in messages]

    def answer(text: str) -> str:
        pending = client.get(f"/threads/{thread_id}/pending-interrupt").json()["clarification"]
        response = client.post("/resume", json={"kind": "clarification", "thread_id": thread_id,
                                                 "interrupt_id": pending["interrupt_id"], "answer": text})
        assert '"type": "error"' not in response.text, response.text
        return response.text

    client.post("/stream", json={"thread_id": thread_id, "message": "Fit my data"})
    assert history() == [("Fit my data", None)]

    assert "Which q unit?" in answer("Sphere")
    assert history() == [("Fit my data", None), ("Sphere", "Which shape?")]

    assert "Done." in answer("1/Å")
    complete = [("Fit my data", None), ("Sphere", "Which shape?"), ("1/Å", "Which q unit?"), ("Done.", None)]
    assert history() == complete

    client.post("/stream", json={"thread_id": thread_id, "message": "Thanks"})
    assert history()[:5] == [*complete, ("Thanks", None)]
    assert not [seen for seen in _SEEN_BY_MODELS if ("human", "Sphere") in seen]
