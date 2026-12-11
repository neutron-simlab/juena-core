"""Analysis inputs, admission, recovery and atomic output publication."""

import asyncio
import hashlib
import json
import os
import stat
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
from juena_core.sandbox import selection
from juena_core.sandbox.selection import analysis_inputs, mention_for, read_selection, stored_inputs
from juena_core.server.run_control import RunControl

MiB = 1024**2


@pytest.fixture
def fs(tmp_path):
    return ConversationFilesystem(
        WorkspaceStore(tmp_path / "chats", limit_bytes=1000000, idle_ttl_seconds=900),
        identity_secret="f" * 32,
    )


@pytest.fixture
def files(fs):
    files = fs.for_thread("user", "thread")
    files.ensure()
    return files


def put(files, path, data=b"x", *, size=None, age=0):
    """Write a file directly; ``size`` makes a sparse file, ``age`` an older one."""
    target = files.path(path, write=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        target.write_bytes(data)
    else:
        with open(target, "wb") as handle:
            handle.truncate(size)
    stamp = 1_700_000_000 - age
    os.utime(target, (stamp, stamp))
    return path


def test_each_token_names_exactly_one_file_and_other_text_is_ignored(files):
    upload = put(files, "/workspace/uploads/fit.json")
    top = put(files, "/workspace/fit.json")
    spaced = put(files, "/workspace/outputs/fit params.json")
    nested = put(files, "/workspace/uploads/old/scan.csv")
    assert [mention_for(path) for path in (upload, top, spaced, nested)] == [
        "@fit.json", "@/workspace/fit.json", '@"/workspace/outputs/fit params.json"',
        "@/workspace/uploads/old/scan.csv",
    ]
    # What the picker and "Ask about this file" write resolves to that file only.
    for path in (upload, top, spaced, nested):
        assert analysis_inputs(files, f"compare {mention_for(path)} please").named == [path]
    plan = analysis_inputs(files, "use @fit.json, then @/workspace/fit.json). Ask @someone, not me@fit.json")
    assert plan.named == [upload, top] and plan.defaults == []
    assert mention_for('/workspace/a"b') is None and mention_for("/inputs/notes.md") is None


def test_pdfs_reach_analysis_only_as_their_markdown(files):
    put(files, "/workspace/uploads/paper.pdf")
    markdown = put(files, "/workspace/uploads/paper.pdf.md")
    put(files, "/workspace/uploads/scan.pdf")
    assert analysis_inputs(files, "summarise @paper.pdf").named == [markdown]
    assert analysis_inputs(files, "@paper.pdf and @paper.pdf.md").named == [markdown]
    assert analysis_inputs(files, "").defaults == [markdown]
    with pytest.raises(ValueError, match="^@scan.pdf is available to analysis only as its Markdown"):
        analysis_inputs(files, "read @scan.pdf")


def test_a_named_file_that_cannot_be_used_refuses_the_message_with_its_reason(files, monkeypatch):
    put(files, "/workspace/uploads/big.tif", size=selection.MAX_FILE_BYTES + 1)
    parts = [put(files, f"/workspace/uploads/part{i}.tif", size=60 * MiB) for i in range(5)]
    history = put(files, "/workspace/conversation_history/turn.md")
    with pytest.raises(ValueError, match="^@big.tif is over the 64 MiB per-file limit$"):
        analysis_inputs(files, "look at @big.tif")
    with pytest.raises(ValueError, match=r"^@part0.tif, .*@part4.tif together exceed the 256 MiB analysis limit$"):
        analysis_inputs(files, " ".join(mention_for(path) for path in parts))
    with pytest.raises(ValueError, match="cannot be used in analysis"):
        analysis_inputs(files, f"read {mention_for(history)}")
    monkeypatch.setattr(selection, "MAX_SELECTED_FILES", 1)
    with pytest.raises(ValueError, match="at most 1 files"):
        analysis_inputs(files, "@part0.tif @part1.tif")


def test_large_uploads_fill_the_budget_newest_first_after_the_named_one(files):
    frames = [put(files, f"/workspace/uploads/frame-{i}.tif", size=60 * MiB, age=i) for i in range(5)]
    huge = put(files, "/workspace/uploads/huge.tif", size=selection.MAX_FILE_BYTES + 1, age=10)
    plan = analysis_inputs(files, "what changed?")
    assert plan.defaults == frames[:4]
    assert plan.omitted == {selection.TOTAL: [frames[4]], selection.PER_FILE: [huge]}
    plan = analysis_inputs(files, "compare @frame-4.tif with the newest")
    assert plan.named == [frames[4]] and plan.defaults == frames[:3]
    assert plan.omitted == {selection.TOTAL: [frames[3]], selection.PER_FILE: [huge]}
    assert plan.inputs()[0] == {"path": frames[4], "required": True}
    assert "1 left out because the 256 MiB total for one analysis was used up; 1 over the 64 MiB per-file limit" in plan.describe()


def test_many_small_uploads_are_bounded_in_number_and_in_what_the_model_reads(files):
    for i in range(150):
        put(files, f"/workspace/uploads/s{i:03}.csv", age=i)
    plan = analysis_inputs(files, "")
    assert len(plan.defaults) == 100 and plan.defaults[0] == "/workspace/uploads/s000.csv"
    assert len(plan.omitted[selection.COUNT]) == 50
    text = plan.describe()
    assert text.count("/workspace/uploads/s") == 20 + 10
    assert "and 80 more in /workspace/uploads" in text and "and 40 more" in text
    assert "50 past the 100-file limit for automatic inputs" in text


def test_choosing_inputs_reads_no_file_content(files, monkeypatch):
    put(files, "/workspace/uploads/scan.csv", b"1\n2\n9\n")
    put(files, "/workspace/outputs/fit.json")

    def refuse(*args, **kwargs):
        raise AssertionError("content read while choosing inputs")

    opened = Path.open

    def open_owner_only(path, *args, **kwargs):
        if path.name != ".owner":  # The ownership check reads only its marker.
            refuse()
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(files, "read", refuse)
    monkeypatch.setattr(Path, "open", open_owner_only)
    monkeypatch.setattr(Path, "read_bytes", refuse)
    plan = analysis_inputs(files, "fit @/workspace/outputs/fit.json")
    assert plan.named == ["/workspace/outputs/fit.json"] and plan.defaults == ["/workspace/uploads/scan.csv"]


def test_inputs_are_private_to_their_conversation(fs, files):
    put(files, "/workspace/uploads/scan.csv")
    plan = analysis_inputs(fs.for_thread("other-user", "thread"), "@scan.csv")
    assert plan.named == plan.defaults == [] and not plan.describe()
    for path in ("/inputs/a", "/workspace/.scratch/key", "/workspace/uploads/../a",
                 "/workspace/conversation_history/a"):
        with pytest.raises(ValueError):
            read_selection(files, path)


def test_older_turns_keep_their_revision_grants():
    assert stored_inputs({"/workspace/a.csv": "a" * 64}) == [
        {"path": "/workspace/a.csv", "required": True, "revision": "a" * 64}]
    inputs = [{"path": "/workspace/uploads/a.csv", "required": False}]
    assert stored_inputs(inputs) == inputs and stored_inputs(None) == []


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


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.asyncio
async def test_one_slot_mounts_the_uploads_folder_and_named_files_read_only(fs, provider):
    control = RunControl(user_id="one", thread_id="one")
    files = fs.for_thread("one", "one")
    files.ensure()
    scan = put(files, "/workspace/uploads/scan.csv", b"1\n2\n9\n")
    old = put(files, "/workspace/uploads/old/scan.csv", b"old")
    fit = put(files, "/workspace/outputs/fit.json", b"{}")
    inputs = [{"path": old, "required": True}, {"path": fit, "required": True},
              {"path": scan, "required": False}]
    run = provider.lifecycle.OpenSandboxRun(control, files, inputs)
    other = provider.lifecycle.OpenSandboxRun(
        RunControl(user_id="two", thread_id="two"), fs.for_thread("two", "two"), []
    )
    assert not list(provider.staging.iterdir()) and not provider.running
    with run.operation() as sandbox:
        args, _ = provider.running[sandbox.id]
        uploads, output = args["volumes"]
        folder = Path(uploads.host.path)
        assert (uploads.mount_path, output.mount_path) == ("/workspace/uploads", fit)
        assert uploads.read_only and output.read_only
        assert (folder / "scan.csv").read_bytes() == b"1\n2\n9\n"
        assert (folder / "old" / "scan.csv").read_bytes() == b"old"
        assert Path(output.host.path).read_bytes() == b"{}"
        # Owner-writable folders, so cleanup can remove them; the mounts are read-only.
        assert mode(folder) == mode(folder / "old") == 0o755
        assert mode(folder / "scan.csv") == mode(Path(output.host.path)) == 0o444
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
    with other.operation() as sandbox:
        (uploads,) = provider.running[sandbox.id][0]["volumes"]
        # Python sees the same folder even when the chat has no uploads.
        assert uploads.mount_path == "/workspace/uploads" and not list(Path(uploads.host.path).iterdir())
    other.close()
    assert not provider.running and not list(provider.staging.iterdir()) and other.admission_released()


@pytest.mark.asyncio
async def test_a_missing_named_file_stops_the_analysis_and_a_missing_upload_is_reported(
    fs, provider, monkeypatch
):
    control = RunControl(user_id="one", thread_id="one")
    files = fs.for_thread("one", "one")
    files.ensure()
    scan = put(files, "/workspace/uploads/scan.csv")
    background = put(files, "/workspace/uploads/background.csv")
    run = provider.lifecycle.OpenSandboxRun(control, files, [{"path": background, "required": True}])
    files.path(background).unlink()
    with pytest.raises(asyncio.CancelledError), run.operation():
        pytest.fail("The analysis must not start without a named file")
    assert control.failure == "Analysis stopped: /workspace/uploads/background.csv is no longer available."
    assert not provider.running and not list(provider.staging.iterdir()) and run.admission_released()

    control = RunControl(user_id="one", thread_id="one")
    run = provider.lifecycle.OpenSandboxRun(
        control, files, [{"path": background, "required": False}, {"path": scan, "required": False}]
    )
    monkeypatch.setattr(
        provider.backend, "_command",
        lambda *args: SimpleNamespace(output="2.0", exit_code=0, truncated=False),
    )
    monkeypatch.setattr(provider.backend, "_publish", lambda *args: [])
    backend = provider.backend.OpenSandboxBackend(run)
    try:
        first, second = backend.execute("python median.py"), backend.execute("python median.py")
        assert first.output == (
            "Not staged for this analysis: /workspace/uploads/background.csv is no longer available.\n2.0"
        )
        assert second.output == "2.0" and control.failure is None
        assert [p.name for p in (provider.staging / control.id / "uploads").iterdir()] == ["scan.csv"]
    finally:
        run.close()


@pytest.mark.asyncio
async def test_an_older_turn_s_changed_revision_stops_its_resumed_analysis(fs, provider):
    control = RunControl(user_id="one", thread_id="one")
    files = fs.for_thread("one", "one")
    files.ensure()
    path = "/workspace/a.txt"
    revision = files.store.put(files.workspace_id, path, b"one", create=True)
    files.store.put(files.workspace_id, path, b"two")
    run = provider.lifecycle.OpenSandboxRun(control, files, stored_inputs({path: revision}))
    with pytest.raises(asyncio.CancelledError), run.operation():
        pass
    assert control.failure == "Analysis stopped: /workspace/a.txt changed after it was chosen for analysis."
    assert not provider.running and run.admission_released()

    control = RunControl(user_id="one", thread_id="one")
    current = hashlib.sha256(b"two").hexdigest()
    run = provider.lifecycle.OpenSandboxRun(control, files, stored_inputs({path: current}))
    with run.operation() as sandbox:
        _, output = provider.running[sandbox.id][0]["volumes"]
        assert output.mount_path == path and Path(output.host.path).read_bytes() == b"two"
    run.close()


@pytest.mark.asyncio
async def test_writes_into_the_inputs_are_refused_without_ending_the_turn(fs, provider, monkeypatch):
    control = RunControl(user_id="owner", thread_id="chat")
    files = fs.for_thread("owner", "chat")
    files.ensure()
    fit = put(files, "/workspace/outputs/fit.json", b"{}")
    run = provider.lifecycle.OpenSandboxRun(control, files, [{"path": fit, "required": True}])
    monkeypatch.setattr(provider.backend, "_publish", lambda *args: [])
    try:
        refused = [
            "/workspace/uploads/x.csv", fit, "/workspace/uploads", "/workspace/uploads/",
            "/workspace/./uploads", "/workspace//uploads/x.csv", "/workspace/outputs//fit.json",
        ]
        results = provider.backend.OpenSandboxBackend(run).upload_files(
            [(path, b"1") for path in refused] + [("/workspace/outputs/new.py", b"")]
        )
        assert [r.error for r in results] == ["permission_denied"] * len(refused) + [None]
        run.sandbox.files.write_file.assert_called_once_with("/workspace/outputs/new.py", b"", mode=600)
        assert control.failure is None and not control.cancelled.is_set()
    finally:
        run.close()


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
