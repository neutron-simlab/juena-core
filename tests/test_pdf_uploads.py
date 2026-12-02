"""PDF uploads publish with their Markdown, or not at all, before the graph starts."""

import asyncio
import io
import json
import threading
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI, Request, UploadFile
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
from juena_core.filesystem.service import ConversationFilesystem
from juena_core.filesystem.storage import WorkspaceStore
from juena_core.schema.upload_limits import UploadPolicy
from juena_core.server.api import endpoints
from juena_core.server.chat.inputs import normalize_uploaded_attachments, prepare_code_chat_turn_inputs
from juena_core.server.chat.pdf_conversion import PdfConversion
from juena_core.server.chat.repository import ChatNotFoundError
from juena_core.server.database.connection import get_db_session
from juena_core.server.run_control import RunRegistry
from pdf_samples import text_pdf
from test_steering import ScriptedModel

PDF = text_pdf(["Neutron scattering"])
POLICY = UploadPolicy(binary_suffixes=frozenset({".pdf"}), max_binary_bytes=64 * 1024, max_total_bytes=128 * 1024)
OWNER = UUID("00000000-0000-0000-0000-000000000001")


def markdown_of(content: bytes, name: str) -> str:
    return f"# {name}\n\nconverted"


def conversion(convert=markdown_of):
    return PdfConversion(convert, timeout_seconds=5)


def upload(name, content):
    return UploadFile(io.BytesIO(content), filename=name, size=len(content))


@pytest.fixture
def files(tmp_path):
    fs = ConversationFilesystem(WorkspaceStore(tmp_path / "files"), identity_secret="test-secret-that-is-at-least-32-characters")
    result = fs.for_thread("alice", "conversation")
    result.ensure()
    return result


async def normalize(files, *uploads, convert=markdown_of, statuses=None):
    return await normalize_uploaded_attachments(
        list(uploads), thread_files=files, upload_policy=POLICY,
        pdf_conversion=conversion(convert), on_status=statuses.append if statuses is not None else None,
    )


def listing(files):
    return sorted(p.name for p in files.path("/workspace/uploads").iterdir())


def test_policy_accepts_pdf_and_still_refuses_other_binary_types():
    assert ".pdf" in UploadPolicy(binary_suffixes=frozenset({".pdf", ".tif"})).binary_suffixes
    with pytest.raises(ValueError, match="TIFF and PDF"):
        UploadPolicy(binary_suffixes=frozenset({".png"}))


def test_router_refuses_pdf_uploads_without_a_conversion(tmp_path):
    filesystem = ConversationFilesystem(WorkspaceStore(tmp_path), identity_secret="test-secret-that-is-at-least-32-characters")
    with pytest.raises(ValueError, match="PDF conversion"):
        endpoints.build_api_router(lambda: None, filesystem=filesystem, upload_policy=POLICY)


@pytest.mark.asyncio
async def test_pdf_and_its_markdown_publish_together_and_reach_the_manifest(files):
    async def state(**kwargs):
        return SimpleNamespace(values={"files": {}})

    statuses = []
    prepared = await prepare_code_chat_turn_inputs(
        SimpleNamespace(aget_state=state), {}, "summarize", [upload("paper.pdf", PDF)],
        closing_note="Read the paper", thread_files=files, upload_policy=POLICY,
        pdf_conversion=conversion(), on_status=statuses.append,
    )
    attachment = prepared.attachments[0]
    assert attachment.staged_path == "/workspace/uploads/paper.pdf"
    assert attachment.markdown_path == "/workspace/uploads/paper.pdf.md"
    assert attachment.media_type == "application/pdf"
    assert attachment.display_metadata()["markdown_path"] == attachment.markdown_path
    assert files.read(attachment.staged_path, {}) == PDF
    assert files.read(attachment.markdown_path, {}) == b"# paper.pdf\n\nconverted"
    assert "/workspace/uploads/paper.pdf (from paper.pdf, " in prepared.message_override
    assert "; Markdown: /workspace/uploads/paper.pdf.md)" in prepared.message_override
    assert statuses == ["Converting paper.pdf to Markdown…"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [upload("fake.pdf", b"not a pdf"), upload("broken.dat", b"\xff\x00")])
async def test_refused_batch_publishes_nothing_and_reports_no_conversion(files, bad):
    statuses = []
    with pytest.raises(ValueError, match="PDF header|UTF-8"):
        await normalize(files, upload("good.pdf", PDF), bad, statuses=statuses)
    assert not files.path("/workspace/uploads").exists()
    assert statuses == []


@pytest.mark.asyncio
async def test_failed_conversion_publishes_nothing(files):
    def refuse(content, name):
        raise ValueError(f"'{name}' has no extractable text")

    with pytest.raises(ValueError, match="no extractable text"):
        await normalize(files, upload("notes.dat", b"1 2\n"), upload("scan.pdf", PDF), convert=refuse)
    assert not files.path("/workspace/uploads").exists()


@pytest.mark.asyncio
async def test_pdf_followed_by_text_keeps_metadata_paired(files):
    result, _ = await normalize(files, upload("paper.pdf", PDF), upload("data.dat", b"1 2\n"))
    assert [(a.staged_path, a.markdown_path) for a in result] == [
        ("/workspace/uploads/paper.pdf", "/workspace/uploads/paper.pdf.md"),
        ("/workspace/uploads/data.dat", None),
    ]
    assert listing(files) == ["data.dat", "paper.pdf", "paper.pdf.md"]


@pytest.mark.asyncio
async def test_existing_markdown_name_moves_the_whole_pair(files):
    files.add_upload("paper.pdf.md", b"my own notes")
    for expected in ("paper_2.pdf", "paper_3.pdf"):
        result, _ = await normalize(files, upload("paper.pdf", PDF))
        assert result[0].markdown_path == f"/workspace/uploads/{expected}.md"
    assert files.read("/workspace/uploads/paper.pdf.md", {}) == b"my own notes"
    assert listing(files) == ["paper.pdf.md", "paper_2.pdf", "paper_2.pdf.md", "paper_3.pdf", "paper_3.pdf.md"]


@pytest.mark.asyncio
async def test_user_markdown_and_pdf_in_one_batch_never_share_a_name(files):
    result, _ = await normalize(files, upload("paper.pdf", PDF), upload("paper.pdf.md", b"mine"))
    assert [a.staged_path for a in result] == ["/workspace/uploads/paper.pdf", "/workspace/uploads/paper.pdf_2.md"]
    assert files.read("/workspace/uploads/paper.pdf.md", {}).startswith(b"# paper.pdf")
    assert files.read("/workspace/uploads/paper.pdf_2.md", {}) == b"mine"

    other = files.store
    fresh = ConversationFilesystem(other, identity_secret="test-secret-that-is-at-least-32-characters").for_thread("alice", "other")
    fresh.ensure()
    result, _ = await normalize(fresh, upload("paper.pdf.md", b"mine"), upload("paper.pdf", PDF))
    assert [(a.staged_path, a.markdown_path) for a in result] == [
        ("/workspace/uploads/paper.pdf.md", None),
        ("/workspace/uploads/paper_2.pdf", "/workspace/uploads/paper_2.pdf.md"),
    ]
    assert fresh.read("/workspace/uploads/paper.pdf.md", {}) == b"mine"


@pytest.mark.asyncio
async def test_quota_failure_on_the_markdown_rolls_back_the_pair(files):
    files.add_upload("keep.dat", b"old")
    files.store.limit_bytes = len(b"old") + len(PDF) + 4
    with pytest.raises(ValueError, match="quota"):
        await normalize(files, upload("paper.pdf", PDF))
    assert listing(files) == ["keep.dat"]


@pytest.mark.asyncio
async def test_markdown_installed_then_failing_still_rolls_back_both_files(files, monkeypatch):
    files.add_upload("keep.dat", b"old")
    put = files.store.put

    def install_then_fail(workspace_id, path, content, **kwargs):
        revision = put(workspace_id, path, content, **kwargs)
        if path.endswith(".md"):
            raise OSError("usage update failed")
        return revision

    monkeypatch.setattr(files.store, "put", install_then_fail)
    with pytest.raises(OSError, match="usage update"):
        await normalize(files, upload("paper.pdf", PDF))
    assert listing(files) == ["keep.dat"]
    assert files.read("/workspace/uploads/keep.dat", {}) == b"old"


# The run, end to end: a new chat's first message carries a PDF.


@pytest.fixture
def app_factory(configured, monkeypatch, tmp_path):
    set_artifact_store_for_tests(ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl"))
    registry = RunRegistry()
    monkeypatch.setattr(endpoints, "RunRegistry", lambda: registry)
    graph = create_agent(ScriptedModel(responses=[AIMessage(content="answer")] * 4), checkpointer=InMemorySaver())

    async def get_agent(*args, **kwargs):
        return graph

    async def ensure(session, user_id, thread_id, agent_id, **kwargs):
        if user_id != OWNER:
            raise ChatNotFoundError
        return SimpleNamespace(thread_id=thread_id, updated_at=None)

    async def owned(session, user_id, thread_id, *, agent_id):
        return await ensure(session, user_id, thread_id, agent_id)

    class Session:
        async def commit(self):
            pass

    async def session():
        yield Session()

    async def principal(request: Request):
        return SimpleNamespace(id=OWNER)

    monkeypatch.setattr(endpoints, "get_agent", get_agent)
    monkeypatch.setattr(endpoints, "ensure_owned_chat", ensure)
    monkeypatch.setattr(endpoints, "get_owned_chat", owned)
    filesystem = ConversationFilesystem(WorkspaceStore(tmp_path / "files"), identity_secret="test-secret-that-is-at-least-32-characters")

    def build(convert):
        app = FastAPI()
        app.dependency_overrides[get_db_session] = session
        app.include_router(endpoints.build_api_router(
            principal, filesystem=filesystem, upload_policy=POLICY,
            pdf_conversion=conversion(convert), run_controls=True,
        ))
        return SimpleNamespace(app=app, graph=graph, registry=registry, filesystem=filesystem)

    yield build
    set_artifact_store_for_tests(None)


def frames(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def post_pdf(client, thread_id):
    return client.post(
        "/juena/stream_with_files", data={"message": "summarize", "thread_id": thread_id},
        files=[("attachments", ("paper.pdf", PDF, "application/pdf"))],
    )


class Blocking:
    def __init__(self, error=None):
        self.started, self.release, self.error = threading.Event(), threading.Event(), error

    def __call__(self, content, name):
        self.started.set()
        self.release.wait(10)
        if self.error:
            raise ValueError(self.error)
        return "# converted"


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["stop", "failure"])
async def test_new_chat_stopped_or_refused_while_converting_leaves_no_history(app_factory, ending):
    convert = Blocking(error="'paper.pdf' has no extractable text" if ending == "failure" else None)
    fixture = app_factory(convert)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fixture.app), base_url="http://fixture") as client:
            pending = asyncio.create_task(post_pdf(client, "new-chat"))
            await asyncio.to_thread(convert.started.wait, 3)
            run = next(iter(fixture.registry.runs.values()))
            base = f"/threads/new-chat/runs/{run.id}"
            assert (await client.get(base)).json()["state"] == "preparing"
            steer = await client.post(base + "/steer", json={"instruction_id": "one", "text": "focus on tables"})
            assert steer.status_code == 409 and "not ready" in steer.json()["detail"]
            # Ordinary chats on other threads go on while the PDF converts.
            other = await asyncio.wait_for(client.post("/juena/stream", json={"thread_id": "other", "message": "hi"}), 5)
            assert any(f.get("content", {}).get("content") == "answer" for f in frames(other) if f["type"] == "message")
            if ending == "stop":
                assert (await client.post(base + "/stop")).status_code == 202
            convert.release.set()
            response = await asyncio.wait_for(pending, 5)
            final = (await client.get(base)).json()
    finally:
        convert.release.set()
    assert final["state"] == ("cancelled" if ending == "stop" else "failed")
    assert final["instructions"] == []
    assert await fixture.graph.checkpointer.aget_tuple({"configurable": {"thread_id": "new-chat"}}) is None
    files = fixture.filesystem.for_thread(str(OWNER), "new-chat")
    assert not files.path("/workspace/uploads").exists()
    if ending == "failure":
        assert any(f["type"] == "error" and "no extractable text" in f["content"] for f in frames(response))


@pytest.mark.asyncio
async def test_conversion_status_precedes_running_state_and_thinking(app_factory):
    fixture = app_factory(markdown_of)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fixture.app), base_url="http://fixture") as client:
        response = await post_pdf(client, "new-chat")
    sequence = [
        f.get("state") if f["type"] == "run" else f.get("label")
        for f in frames(response) if f["type"] in {"run", "status"}
    ]
    converting = sequence.index("Converting paper.pdf to Markdown…")
    assert sequence[:converting] == ["preparing"]
    # The running snapshot is scheduled on the loop, so it may follow "Thinking…".
    assert min(sequence.index("running"), sequence.index("Thinking…")) > converting
    assert sequence[-1] == "completed"
    files = fixture.filesystem.for_thread(str(OWNER), "new-chat")
    assert files.read("/workspace/uploads/paper.pdf.md", {}) == b"# paper.pdf\n\nconverted"
    assert await fixture.graph.checkpointer.aget_tuple({"configurable": {"thread_id": "new-chat"}}) is not None
