"""The session reader stays alive across page reruns and closes on release."""

import asyncio
import json
import threading

import httpx
from fastapi import FastAPI
from starlette.responses import StreamingResponse

from juena_core.clients.base import BaseAgentClient
from juena_core.ui.run_stream import StreamController


def test_reader_receives_without_streamlit_and_close_cancels_a_blocked_connection(
    monkeypatch,
):
    entered, cancelled = threading.Event(), threading.Event()
    app = FastAPI()

    @app.post("/juena/stream")
    async def stream():
        async def source():
            entered.set()
            try:
                await asyncio.Event().wait()
                yield ""
            finally:
                cancelled.set()

        return StreamingResponse(source(), media_type="text/event-stream")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda: real_client(transport=httpx.ASGITransport(app=app)),
    )
    controller = StreamController()
    client = BaseAgentClient("http://fixture", agent="juena")
    controller.start("thread", client.astream("original"))
    try:
        assert entered.wait(3)
        assert controller.active
        assert controller.drain() == []  # Reading the view does not restart HTTP.
        assert controller.active
    finally:
        controller.close()
    assert cancelled.is_set()
    assert not controller.active
    assert not controller.thread.is_alive()


def test_controller_reports_http_failure_and_can_start_a_fresh_reader(monkeypatch):
    app = FastAPI()
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda: real_client(transport=httpx.ASGITransport(app=app)),
    )
    controller = StreamController()
    client = BaseAgentClient("http://fixture", agent="juena")
    for _ in range(2):
        controller.start("thread", client.astream("original"))
        controller.thread.join(timeout=3)
        assert not controller.active
        chunks = controller.drain()
        assert len(chunks) == 1 and chunks[0]["type"] == "error"
        assert "404" in controller.error or "Not Found" in controller.error
    controller.close()


def test_a_new_message_sends_the_selected_level_and_a_resume_sends_none(monkeypatch) -> None:
    """The level belongs to the turn: the server recovers it on resume, so a
    sidebar change while a turn is paused cannot alter it."""
    from types import SimpleNamespace

    from juena_core.ui import run_stream

    sent: dict = {}

    class Client:
        def astream(self, *args, **kwargs):
            sent["new"] = kwargs
            return iter(())

        def aresume_stream(self, **kwargs):
            sent["resume"] = kwargs
            return iter(())

    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    class Controller:
        view = SimpleNamespace(steps=[], started=0.0)

        def start(self, *args, **kwargs):
            pass

    state = State(client=Client(), selected_model="m", selected_provider="blablador", thread_id="t", selected_level="deep")
    monkeypatch.setattr(run_stream, "st", SimpleNamespace(session_state=state, rerun=lambda: None))
    monkeypatch.setattr(run_stream, "get_stream_controller", Controller)

    run_stream.start_response("hello")
    state.selected_level = "balanced"
    run_stream.start_resume({"interrupt_id": "i-1"}, kind="clarification", answer="yes")

    assert sent["new"] == {"level": "deep"}
    assert "level" not in sent["resume"]


class _State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_an_upload_acknowledged_before_a_chat_switch_lands_in_its_own_chat(monkeypatch):
    """Switching chats closes the reader; the acknowledgement must not go with it."""
    from types import SimpleNamespace

    from juena_core.ui import filesystem, streaming

    upload = {"/workspace/uploads/scan.csv": "a" * 64}
    app = FastAPI()

    @app.post("/juena/stream")
    async def stream():
        async def source():
            # httpx's in-process transport delivers a body only when it ends.
            yield "data: " + json.dumps({"type": "analysis_files", "thread_id": "one", "files": upload}) + "\n\n"

        return StreamingResponse(source(), media_type="text/event-stream")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda: real_client(transport=httpx.ASGITransport(app=app)))
    controller = StreamController()
    controller.start("one", BaseAgentClient("http://fixture", agent="juena").astream("fit it"))
    controller.thread.join(timeout=3)
    # What chat_interface.render_chat_interface does when the visible chat
    # changes: the buffer is never drawn again.
    controller.close()
    controller.thread = None
    assert all(chunk.get("type") != "analysis_files" for chunk in controller.drain())

    other = {"/workspace/other.csv": "b" * 64}
    state = _State(thread_id="two", analysis_selection={"two": dict(other)})
    for module in (streaming, filesystem):
        monkeypatch.setattr(module, "st", SimpleNamespace(session_state=state))
    monkeypatch.setattr(streaming, "get_stream_controller", lambda: controller)
    streaming.render_running_response()

    assert state.analysis_selection == {"one": upload, "two": other}
    assert controller.take_selection_events() == []


def test_a_removed_file_is_left_out_of_the_next_message(monkeypatch) -> None:
    from types import SimpleNamespace

    from juena_core.ui import filesystem, run_stream

    sent = {}

    class Client:
        def astream(self, *args, **kwargs):
            sent.update(kwargs)
            return iter(())

    class Controller:
        def start(self, *args, **kwargs):
            pass

    scan, fit = "/workspace/uploads/scan.csv", "/workspace/fit.py"
    state = _State(client=Client(), selected_model="m", selected_provider="blablador", thread_id="t",
                   analysis_selection={"t": {scan: "a" * 64, fit: "b" * 64}, "u": {scan: "a" * 64}})
    for module in (run_stream, filesystem):
        monkeypatch.setattr(module, "st", SimpleNamespace(session_state=state, rerun=lambda: None))
    monkeypatch.setattr(run_stream, "get_stream_controller", Controller)

    filesystem.remove_analysis_file("t", scan)
    run_stream.start_response("now the median")

    assert sent["selected_files"] == [{"path": fit, "revision": "b" * 64}]
    assert state.analysis_selection["u"] == {scan: "a" * 64}  # Another chat keeps its own.
