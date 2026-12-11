"""Deep Agents file and command operations on a run-owned OpenSandbox."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shlex
import time
from contextlib import closing
from datetime import timedelta
from pathlib import PurePosixPath
from uuid import UUID, uuid4, uuid5

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from opensandbox.exceptions import SandboxApiException
from opensandbox.models.execd import RunCommandOpts
from psycopg.types.json import Json

from juena_core.artifacts import MAX_ARTIFACT_BYTES_PER_TURN, get_artifact_store
from juena_core.filesystem.storage import assert_safe_path
from juena_core.sandbox.backend import _artifact_note
from juena_core.sandbox.config import sandbox_settings
from juena_core.sandbox.constants import (
    COLLECTED_EXTENSIONS,
    MAX_ARTIFACT_BYTES,
    MAX_ARTIFACTS_PER_EXECUTION,
    MAX_FILE_ARTIFACT_BYTES,
    MAX_FILE_ARTIFACTS_PER_EXECUTION,
)
from juena_core.sandbox.evidence import record_sandbox_execution
from juena_core.sandbox.selection import MAX_FILE_BYTES, UPLOADS, selected_path

__all__ = ["OpenSandboxBackend"]

logger = logging.getLogger(__name__)
# Scan inside the guest. The API independently checks every path and byte limit.
# Filename counts and lengths are bounded before returning through the SDK.
_LIST_OUTPUTS = """
import json, os, stat
base = '/workspace/outputs'
rows = []
for root, dirs, names in os.walk(base):
    for name in names:
        path = os.path.join(root, name)
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            continue
        rows.append((path, info.st_size, info.st_mtime_ns))
        if len(rows) > 128:
            raise ValueError('Too many output files')
print(json.dumps(rows))
"""


def _read(sandbox, path, limit):
    data = bytearray()
    # Stop reading at the client even if a provider ignores its Range header.
    with closing(sandbox.files.read_bytes_stream(path, chunk_size=65536)) as chunks:
        for chunk in chunks:
            data.extend(chunk[: limit + 1 - len(data)])
            if len(data) > limit:
                break
    return bytes(data)


def _command(run, sandbox, command, timeout, limit):
    log = f"/tmp/juena-{uuid4().hex}.log"
    # Drain even after the cap. A verbose scientific program keeps its exit
    # status and neither the provider's log store nor the API buffers its stream.
    pipeline = (
        f"bash -c {shlex.quote(command)} 2>&1 | "
        f"{{ head -c {limit + 1} > {log}; cat >/dev/null; }}; exit ${{PIPESTATUS[0]}}"
    )
    job = sandbox.commands.run(
        shlex.join(["bash", "-c", pipeline]),
        opts=RunCommandOpts(
            background=True, working_directory="/workspace", timeout=timedelta(seconds=timeout)
        ),
    )
    if not job.id:
        raise RuntimeError("Missing provider command identifier")
    run.db.execute(
        "UPDATE opensandbox_runs SET command_id=%s WHERE run_id=%s", (job.id, run.control.id)
    )
    deadline = time.monotonic() + timeout
    while True:
        run.control.check()
        status = sandbox.commands.get_command_status(job.id)
        if status.running is False:
            break
        if time.monotonic() >= deadline:
            run.unusable = True
            sandbox.commands.interrupt(job.id)
            raise TimeoutError("Sandbox command timed out")
        run.control.cancelled.wait(0.1)
    run.db.execute("UPDATE opensandbox_runs SET command_id=NULL WHERE run_id=%s", (run.control.id,))
    data = _read(sandbox, log, limit)
    sandbox.files.delete_files([log])
    return ExecuteResponse(
        output=data[:limit].decode("utf-8", "replace"),
        exit_code=status.exit_code,
        truncated=len(data) > limit,
    )


def _publish(run, sandbox):
    listing = _command(run, sandbox, shlex.join(["python", "-I", "-c", _LIST_OUTPUTS]), 15, 65536)
    if listing.exit_code != 0 or listing.truncated:
        raise ValueError("Output directory exceeds collection limits")
    pending = {}
    seen = {}
    images = total = 0
    for path, size, modified in json.loads(listing.output):
        selected_path(path)
        if not path.startswith("/workspace/outputs/"):
            raise ValueError("Invalid output path")
        if path in run.inputs or run.published.get(path) == (size, modified):
            continue
        name = PurePosixPath(path)
        limit = MAX_FILE_ARTIFACT_BYTES
        if name.suffix.lower() not in COLLECTED_EXTENSIONS:
            raise ValueError(f"Unsupported output type: {name.name}")
        if name.suffix.lower() == ".png":
            limit = MAX_ARTIFACT_BYTES
            images += 1
        if images > MAX_ARTIFACTS_PER_EXECUTION or len(pending) >= MAX_FILE_ARTIFACTS_PER_EXECUTION:
            raise ValueError("Too many files in one result")
        run.control.check()
        if (
            type(size) is not int
            or size < 0
            or size > limit
            or total + size > MAX_ARTIFACT_BYTES_PER_TURN
        ):
            raise ValueError("Output exceeds its publication size limit")
        content = _read(sandbox, path, size)
        if len(content) != size:
            raise ValueError("Output changed during collection")
        seen[path] = (size, modified)
        if run.digests.get(path) == hashlib.sha256(content).digest():
            continue
        total += len(content)
        pending[path] = content
    if not pending:
        run.published.update(seen)
        return []
    store = get_artifact_store()
    files, control = run.files, run.control
    refs, created = [], []
    ids = {
        p: uuid5(UUID(control.id), p + hashlib.sha256(data).hexdigest())
        for p, data in pending.items()
    }
    with files.guard():
        files.ensure()
        destinations = {}
        for path, identifier in ids.items():
            dest = PurePosixPath(path)
            if files.path(path, write=True).exists():
                dest = dest.with_name(f"{dest.stem}-{identifier.hex[:12]}{dest.suffix}")
            if files.path(str(dest), write=True).exists() or identifier in run.artifact_ids:
                raise ValueError(f"Result already exists: {dest.name}")
            if str(dest) in destinations.values():
                raise ValueError("Duplicate output destination")
            destinations[path] = str(dest)
        journal = {
            "user": control.user_id,
            "thread": control.thread_id,
            "outputs": [
                [destinations[p], hashlib.sha256(data).hexdigest(), str(ids[p])]
                for p, data in pending.items()
            ],
        }
        run.db.execute(
            "UPDATE opensandbox_runs SET publication=%s WHERE run_id=%s",
            (Json(journal), control.id),
        )
        with store.publication(control.user_id, control.thread_id, list(ids.values())):
            try:
                for path, content in pending.items():
                    control.check()
                    dest = destinations[path]
                    created.append(files.path(dest, write=True))
                    files.store.put(files.workspace_id, dest, content, create=True)
                    refs.append(
                        store.register_artifact(
                            user_id=control.user_id,
                            thread_id=control.thread_id,
                            run_id=control.id,
                            filename=PurePosixPath(path).name,
                            workspace_path=dest,
                            content=content,
                            identifier=ids[path],
                        )
                    )
                with control.lock:
                    control.check()
                    run.db.execute(
                        "UPDATE opensandbox_runs SET publication=NULL WHERE run_id=%s",
                        (control.id,),
                    )
            except BaseException:
                files.store.invalidate_usage(files.workspace_id)
                for target in created:
                    target.unlink(missing_ok=True)
                run.db.execute(
                    "UPDATE opensandbox_runs SET publication=NULL WHERE run_id=%s", (control.id,)
                )
                raise
            run.artifact_ids.update(ids.values())
            run.digests.update({p: hashlib.sha256(data).digest() for p, data in pending.items()})
            run.published.update(seen)
    return refs


class OpenSandboxBackend:
    """Execute commands and collect validated outputs for one authenticated run."""

    def __init__(self, run):
        self.run = run

    @property
    def id(self):
        return self.run.control.id

    def execute(self, command, *, timeout=None):
        config = sandbox_settings()
        run = self.run
        refs = []
        try:
            with run.operation() as sandbox:
                result = _command(
                    run,
                    sandbox,
                    command,
                    max(
                        1,
                        min(
                            timeout or config.execution_timeout_seconds,
                            config.execution_timeout_seconds,
                        ),
                    ),
                    config.max_output_bytes,
                )
                if result.exit_code == 0:
                    refs = _publish(run, sandbox)
                status = "completed" if result.exit_code == 0 else "failed"
                if note := run.skipped_note():
                    result.output = note + "\n" + result.output
        except (ValueError, TimeoutError) as exc:
            status = "timed_out" if isinstance(exc, TimeoutError) else "failed"
            result = ExecuteResponse(output=str(exc), exit_code=1)
        except Exception:
            logger.exception("OpenSandbox operation failed run=%s", run.control.id)
            run.unusable = True
            status = "unavailable"
            result = ExecuteResponse(
                output="OpenSandbox operation failed. Start a new analysis turn.", exit_code=1
            )
        record_sandbox_execution(
            command=command,
            status=status,
            exit_code=result.exit_code,
            truncated=bool(result.truncated),
            artifact_ids=[r.artifact_id for r in refs],
            artifact_filenames=[r.filename for r in refs],
        )
        if refs:
            result.output += "\n" + _artifact_note(refs, [], succeeded=True)
        return result

    def upload_files(self, files):
        if sum(len(data) for _, data in files) > MAX_FILE_BYTES:
            return [
                FileUploadResponse(path=path, error="transfer limit exceeded") for path, _ in files
            ]
        responses = []
        with self.run.operation() as sandbox:
            for path, data in files:
                logical = assert_safe_path(path)
                self.run.control.check()
                # The inputs and the uploads folder are read-only mounts;
                # writing one would fail in the provider and end the turn.
                if (
                    str(logical) in self.run.inputs
                    or logical.is_relative_to(UPLOADS)
                    or not path.startswith(("/workspace/", "/tmp/"))
                    or len(data) > MAX_FILE_BYTES
                ):
                    responses.append(FileUploadResponse(path=path, error="permission_denied"))
                    continue
                try:
                    # execd parses the wire value as octal digits, like chmod(1).
                    sandbox.files.write_file(path, data, mode=600)
                except Exception as exc:
                    self.run.unusable = True
                    detail = type(exc).__name__
                    if isinstance(exc, SandboxApiException) and exc.status_code is not None:
                        detail += f", HTTP {exc.status_code}"
                    reason = f"OpenSandbox failed to write {path} ({detail}). Start a new analysis turn."
                    logger.exception("OpenSandbox write failed run=%s path=%s", self.id, path)
                    self.run.control.stop(failure=reason)
                    raise asyncio.CancelledError from exc
                responses.append(FileUploadResponse(path=path))
            _publish(self.run, sandbox)
        return responses

    def download_files(self, paths):
        responses = []
        remaining = MAX_FILE_BYTES
        with self.run.operation() as sandbox:
            for path in paths:
                assert_safe_path(path)
                self.run.control.check()
                if not path.startswith(("/workspace/", "/tmp/")):
                    responses.append(FileDownloadResponse(path=path, error="permission_denied"))
                    continue
                content = _read(sandbox, path, remaining)
                if len(content) > remaining:
                    responses.append(
                        FileDownloadResponse(path=path, error="transfer limit exceeded")
                    )
                else:
                    remaining -= len(content)
                    responses.append(FileDownloadResponse(path=path, content=content))
        return responses
