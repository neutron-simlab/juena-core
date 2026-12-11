"""Authenticated selection, admission, recovery and atomic output publication."""

import asyncio
import hashlib
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest

from juena_core import config
from juena_core.artifacts import ArtifactStore
from juena_core.filesystem.service import ConversationFilesystem
from juena_core.filesystem.storage import WorkspaceStore
from juena_core.sandbox import config as sandbox_config
from juena_core.sandbox.selection import SelectionChanged, read_selection, snapshot
from juena_core.schema.server import AnalysisFile
from juena_core.server.run_control import RunControl


@pytest.fixture
def fs(tmp_path):
    return ConversationFilesystem(
        WorkspaceStore(tmp_path / "chats", limit_bytes=1000000, idle_ttl_seconds=900),
        identity_secret="f" * 32,
    )


def test_selection_defaults_to_this_turn_and_rejects_stale_or_private_inputs(fs):
    files = fs.for_thread("user", "thread")
    files.ensure()
    first, second = "/workspace/uploads/a.tif", "/workspace/uploads/b.tif"
    for path in (first, second):
        files.store.put(files.workspace_id, path, path.encode(), create=True)
    revision = read_selection(files, first)[1]
    assert snapshot(files, [], [second]) == {second: hashlib.sha256(second.encode()).hexdigest()}
    assert snapshot(files, [AnalysisFile(path=first, revision=revision)], []) == {first: revision}
    files.store.put(files.workspace_id, first, b"changed")
    with pytest.raises(ValueError, match="changed"):
        snapshot(files, [AnalysisFile(path=first, revision=revision)], [])
    for path in (
        "/inputs/a",
        "/workspace/.scratch/key",
        "/workspace/uploads/../a",
        "/workspace/conversation_history/a",
    ):
        with pytest.raises(ValueError):
            read_selection(files, path)
    with pytest.raises(ValueError):
        read_selection(fs.for_thread("other-user", "thread"), first)


def test_a_stale_selection_reports_every_changed_file_and_the_saved_uploads(fs, monkeypatch):
    files = fs.for_thread("user", "thread")
    files.ensure()
    scan, fit, gone = "/workspace/scan.csv", "/workspace/fit.py", "/workspace/old.csv"
    upload = "/workspace/uploads/background.csv"
    for path in (scan, fit, gone, upload):
        files.store.put(files.workspace_id, path, path.encode(), create=True)
    selected = [AnalysisFile(path=path, revision=read_selection(files, path)[1]) for path in (scan, fit, gone)]
    files.store.put(files.workspace_id, scan, b"1\n2\n9\n")
    files.store.put(files.workspace_id, fit, b"edited")
    files.path(gone).unlink()

    with pytest.raises(SelectionChanged) as caught:
        snapshot(files, selected, [upload])

    digest = lambda data: hashlib.sha256(data).hexdigest()
    assert caught.value.changed == [scan, fit, gone]
    assert caught.value.files == {upload: digest(upload.encode()), scan: digest(b"1\n2\n9\n"),
                                  fit: digest(b"edited"), gone: None}
    assert str(caught.value) == ("Selected files changed. Select them again: /workspace/scan.csv, "
                                 "/workspace/fit.py. Selected file is unavailable: /workspace/old.csv")
    # Limits are still plain errors, reported before any file is read.
    monkeypatch.setattr("juena_core.sandbox.selection.MAX_SELECTED_FILES", 1)
    with pytest.raises(ValueError, match="Too many") as limited:
        snapshot(files, [], [scan, fit])
    assert not isinstance(limited.value, SelectionChanged)
    # A missing upload is not the user's stale choice.
    with pytest.raises(ValueError, match="unavailable") as missing:
        snapshot(files, [], [gone])
    assert not isinstance(missing.value, SelectionChanged)


@pytest.fixture
def provider(tmp_path, fs, settings_factory, monkeypatch):
    pytest.importorskip("opensandbox")
    import juena_core.artifacts as artifacts
    import juena_core.filesystem.service as service
    from juena_core.sandbox import opensandbox_backend as backend
    from juena_core.sandbox import opensandbox_run as lifecycle

    dsn = "postgresql://juena_core_test:juena_core_test@127.0.0.1:55432/juena_core_test"
    schema = "osb_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute("CREATE SCHEMA " + schema)
    url = dsn + "?options=-csearch_path%3D" + schema
    # Register the optional ORM model in a separate process, as an enabled API
    # would. Other core tests exercise the default application in this process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from sqlalchemy import create_engine; "
            "from juena_core.sandbox.session_model import OpenSandboxRun; "
            "OpenSandboxRun.__table__.create(create_engine(sys.argv[1]))",
            url.replace("postgresql://", "postgresql+psycopg://"),
        ],
        check=True,
    )
    staging = tmp_path / "selected"
    staging.mkdir()
    provider = sandbox_config.OpenSandboxSettings(
        "localhost:8091", "secret", "image", staging, staging
    )
    settings = sandbox_config.SandboxRuntimeSettings(
        True, "f" * 32, tmp_path, concurrency=1, opensandbox=provider
    )
    monkeypatch.setattr(sandbox_config, "_sandbox_settings", settings)
    monkeypatch.setattr(config, "_settings", settings_factory(DATABASE_URL=url))
    monkeypatch.setattr(lifecycle, "storage_status", lambda *args: {"bounded": True})
    monkeypatch.setattr(service, "get_filesystem", lambda: fs)
    store = ArtifactStore(tmp_path / "artifacts", tmp_path / "audit")
    monkeypatch.setattr(backend, "get_artifact_store", lambda: store)
    monkeypatch.setattr(artifacts, "get_artifact_store", lambda: store)
    running = {}

    def create(*_args, **kwargs):
        sandbox = Mock(id=str(uuid4()))
        sandbox.commands.run.return_value = SimpleNamespace(
            error=None, exit_code=0, text="verified"
        )
        running[sandbox.id] = (kwargs, sandbox)
        sandbox.destroy.side_effect = lambda: running.pop(sandbox.id)
        return sandbox

    @contextmanager
    def manager(_config):
        def listing(f):
            return SimpleNamespace(
                sandbox_infos=[
                    SimpleNamespace(id=k, metadata=v[0]["metadata"])
                    for k, v in running.items()
                    if v[0]["metadata"] == f.metadata
                ]
            )

        yield SimpleNamespace(list_sandbox_infos=listing, kill_sandbox=running.pop)

    monkeypatch.setattr(lifecycle.SandboxSync, "create", create)
    monkeypatch.setattr(lifecycle.SandboxManagerSync, "create", manager)
    try:
        yield SimpleNamespace(
            lifecycle=lifecycle, backend=backend, running=running, store=store, staging=staging
        )
    finally:
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute("DROP SCHEMA " + schema + " CASCADE")


@pytest.mark.asyncio
async def test_one_slot_selected_mount_reuse_and_restart_cleanup(fs, provider):
    control = RunControl(user_id="one", thread_id="one")
    files = fs.for_thread("one", "one")
    files.ensure()
    path = "/workspace/a.txt"
    revision = files.store.put(files.workspace_id, path, b"one", create=True)
    run = provider.lifecycle.OpenSandboxRun(control, files, {path: revision})
    other = provider.lifecycle.OpenSandboxRun(
        RunControl(user_id="two", thread_id="two"), fs.for_thread("two", "two"), {}
    )
    assert not list(provider.staging.iterdir()) and not provider.running
    with run.operation() as sandbox:
        args, _ = provider.running[sandbox.id]
        (volume,) = args["volumes"]
        assert (
            volume.mount_path == path
            and volume.read_only
            and Path(volume.host.path).read_bytes() == b"one"
        )
        assert (
            args["metadata"] == {"juena-run": control.id}
            and args["network_policy"].default_action == "deny"
        )
    with pytest.raises(ValueError, match="busy"), other.operation():
        pass
    with run.operation() as same:
        assert same is sandbox
    # Loss of the API session releases its advisory lock. Recovery kills this
    # provider ID by the original run metadata, without replaying a command.
    run.db.close()
    provider.lifecycle.recover_runs()
    assert not provider.running and not list(provider.staging.iterdir())
    with other.operation():
        assert len(provider.running) == 1
    other.close()


@pytest.mark.asyncio
async def test_publication_is_atomic_and_unchanged_results_are_not_duplicated(
    fs, provider, monkeypatch
):
    control = RunControl(user_id="one", thread_id="one")
    files = fs.for_thread("one", "one")
    files.ensure()
    run = provider.lifecycle.OpenSandboxRun(control, files, {})
    first, second = (
        "/workspace/outputs/analysis/report.json",
        "/workspace/outputs/analysis/reproduce.py",
    )
    data = {first: b'{"value": 2}', second: b"print(2)"}
    listing = json.dumps([[p, len(d), 100] for p, d in data.items()])
    monkeypatch.setattr(
        provider.backend,
        "_command",
        lambda *args: SimpleNamespace(output=listing, exit_code=0, truncated=False),
    )
    monkeypatch.setattr(provider.backend, "_read", lambda _, p, _limit: data[p])
    with run.operation() as sandbox:
        original = provider.store.register_artifact

        def fail_second(**kwargs):
            if kwargs["filename"] == "reproduce.py":
                raise OSError("disk full")
            return original(**kwargs)

        monkeypatch.setattr(provider.store, "register_artifact", fail_second)
        with pytest.raises(OSError):
            provider.backend._publish(run, sandbox)
        assert not files.path(first).exists()
        assert provider.store.drain_events("one", "one") == []
        monkeypatch.setattr(provider.store, "register_artifact", original)
        refs = provider.backend._publish(run, sandbox)
        assert len(refs) == 2 and files.read(second, {}) == data[second]
        assert not provider.backend._publish(run, sandbox)
        assert len(provider.store.claim_for_message("one", "one")) == 2
    run.close()


@pytest.mark.asyncio
async def test_stop_before_admission_and_failed_quota_leave_no_workload(fs, provider, monkeypatch):
    control = RunControl(user_id="one", thread_id="one")
    run = provider.lifecycle.OpenSandboxRun(control, fs.for_thread("one", "one"), {})
    monkeypatch.setattr(provider.lifecycle, "storage_status", lambda *args: {"bounded": False})
    with pytest.raises(ValueError, match="bounded"), run.operation():
        pass
    control.stop()
    with pytest.raises(asyncio.CancelledError), run.operation():
        pass
    run.close()
    assert not provider.running and not list(provider.staging.iterdir())


@pytest.mark.asyncio
async def test_stop_during_publication_rolls_back_the_batch(fs, provider, monkeypatch):
    control = RunControl(user_id="user", thread_id="thread")
    files = fs.for_thread("user", "thread")
    run = provider.lifecycle.OpenSandboxRun(control, files, {})
    paths = ["/workspace/outputs/first.json", "/workspace/outputs/second.json"]
    listing = json.dumps([[path, 2, 1] for path in paths])
    monkeypatch.setattr(
        provider.backend,
        "_command",
        lambda *args: SimpleNamespace(output=listing, exit_code=0, truncated=False),
    )
    monkeypatch.setattr(provider.backend, "_read", lambda *args: b"{}")
    register = provider.store.register_artifact

    def stop_after_first(**kwargs):
        ref = register(**kwargs)
        control.stop()
        return ref

    monkeypatch.setattr(provider.store, "register_artifact", stop_after_first)
    with pytest.raises(asyncio.CancelledError), run.operation() as sandbox:
        provider.backend._publish(run, sandbox)
    run.close()
    assert all(not files.path(path).exists() for path in paths)
    assert provider.store.drain_events("user", "thread") == []
    assert not provider.running


@pytest.mark.asyncio
async def test_lost_create_response_reconciles_by_metadata_without_replaying(
    fs, provider, monkeypatch
):
    control = RunControl(user_id="user", thread_id="thread")
    run = provider.lifecycle.OpenSandboxRun(control, fs.for_thread("user", "thread"), {})
    create = provider.lifecycle.SandboxSync.create

    def lost_response(*args, **kwargs):
        create(*args, **kwargs)
        raise TimeoutError("provider response lost")

    monkeypatch.setattr(provider.lifecycle.SandboxSync, "create", lost_response)
    with pytest.raises(TimeoutError), run.operation():
        pytest.fail("No workload should be dispatched")
    assert len(provider.running) == 1
    with pytest.raises(RuntimeError, match="closed"), run.operation():
        pytest.fail("An uncertain create should not be retried")
    run.close()
    assert not provider.running and run.admission_released()


@pytest.mark.asyncio
async def test_write_sends_permission_digits_to_execd(fs, provider, monkeypatch):
    control = RunControl(user_id="owner", thread_id="chat")
    run = provider.lifecycle.OpenSandboxRun(control, fs.for_thread("owner", "chat"), {})
    monkeypatch.setattr(provider.backend, "_publish", lambda *args: [])
    try:
        path = "/workspace/outputs/script.py"
        result, = provider.backend.OpenSandboxBackend(run).upload_files([(path, b"print(1)")])
        assert result.error is None
        run.sandbox.files.write_file.assert_called_once_with(path, b"print(1)", mode=600)
    finally:
        run.close()


@pytest.mark.asyncio
async def test_failed_write_stops_retries_and_persists_reason(fs, provider):
    from langchain_core.messages import AIMessage
    from unittest.mock import AsyncMock
    from opensandbox.exceptions import SandboxApiException

    control = RunControl(user_id="owner", thread_id="chat")
    run = provider.lifecycle.OpenSandboxRun(control, fs.for_thread("owner", "chat"), {})
    control.analysis_run = run
    control.agent = AsyncMock()
    control.config = {"configurable": {"thread_id": "chat"}}
    control.agent.aget_state.return_value = SimpleNamespace(values={"messages": []}, tasks=[])
    backend = provider.backend.OpenSandboxBackend(run)
    path = "/workspace/outputs/script.py"
    with run.operation() as sandbox:
        sandbox.files.write_file.side_effect = SandboxApiException("private upstream payload", status_code=400)
    try:
        with pytest.raises(asyncio.CancelledError):
            backend.upload_files([(path, b"print(1)")])
        with pytest.raises(asyncio.CancelledError):
            backend.execute("python /workspace/outputs/script.py")
        sandbox.files.write_file.assert_called_once()
        assert sandbox.commands.run.call_count == 1  # guest storage check only
        await control.finalize(False)
        assert control.state == "failed" and "HTTP 400" in control.error and path in control.error
        messages = control.agent.aupdate_state.await_args_list[0].args[1]["messages"]
        assert isinstance(messages[-1], AIMessage) and messages[-1].content == control.error
        assert "private upstream payload" not in control.error
    finally:
        run.close()
