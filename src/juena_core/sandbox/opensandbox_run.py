"""One private OpenSandbox per admitted foreground response."""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import threading
from contextlib import contextmanager
from datetime import timedelta
from uuid import UUID

import psycopg
from opensandbox import SandboxManagerSync, SandboxSync
from opensandbox.config import ConnectionConfigSync
from opensandbox.exceptions import SandboxApiException
from opensandbox.models.sandboxes import Host, NetworkPolicy, SandboxFilter, Volume

from juena_core.config import settings
from juena_core.sandbox.config import sandbox_settings
from juena_core.sandbox.jobs import database_url
from juena_core.sandbox.selection import (
    MAX_SELECTED_BYTES,
    UPLOADS,
    read_selection,
    selected_path,
)

__all__ = ["OpenSandboxRun", "recover_runs", "connection_config"]

# The production service stores inputs and all Podman graph data on one
# size- and inode-bounded filesystem. Verify both views before admitting work.
MAX_STORAGE_INODES = 131072


def storage_status(path, limit_bytes):
    stat = os.statvfs(path)
    size = stat.f_blocks * stat.f_frsize
    return {
        "bytes": size,
        "inodes": stat.f_files,
        "bounded": 0 < size <= limit_bytes and 0 < stat.f_files <= MAX_STORAGE_INODES,
    }


def _verify_guest_storage(sandbox, limit):
    check = (
        "import os,sys; assert os.getuid() != 0; "
        "stats=[os.statvfs(p) for p in ('/','/workspace','/tmp')]; "
        "assert all(0 < s.f_blocks*s.f_frsize <= int(sys.argv[1]) and "
        "0 < s.f_files <= int(sys.argv[2]) for s in stats); print('verified')"
    )
    result = sandbox.commands.run(
        shlex.join(["python", "-I", "-c", check, str(limit), str(MAX_STORAGE_INODES)])
    )
    if result.error or result.exit_code not in (0, None) or result.text.strip() != "verified":
        raise ValueError("OpenSandbox workload storage or user identity failed verification")


# Serializes only slot admission. Each active API session also holds a distinct
# PostgreSQL session lock so another process can clean up after a crash.
_ADMISSION = 724016223548026383


def connection_config():
    provider = sandbox_settings().opensandbox
    return ConnectionConfigSync(
        domain=provider.domain,
        protocol=provider.protocol,
        api_key=provider.api_key,
        request_timeout=timedelta(seconds=10),
    )


def _database():
    return psycopg.connect(
        database_url(settings().DATABASE_URL), autocommit=True, connect_timeout=5
    )


def _remove_stage(run_id):
    root = sandbox_settings().opensandbox.staging_root / str(UUID(str(run_id)))
    if root.exists():
        shutil.rmtree(root)


def _reap(db):
    rows = db.execute(
        "SELECT run_id, sandbox_id, expires_at < now() FROM opensandbox_runs"
    ).fetchall()
    for run_id, sandbox_id, expired in rows:
        key = str(run_id)
        if not db.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)
        ).fetchone()[0]:
            continue
        try:
            # The live owner may have finished between the SELECT and the lock.
            if not db.execute(
                "SELECT 1 FROM opensandbox_runs WHERE run_id=%s", (run_id,)
            ).fetchone():
                continue
            with SandboxManagerSync.create(connection_config()) as manager:
                found = manager.list_sandbox_infos(SandboxFilter(metadata={"juena-run": key}))
                for item in found.sandbox_infos:
                    if item.metadata.get("juena-run") != key:
                        raise RuntimeError("Unexpected provider ownership metadata")
                    manager.kill_sandbox(item.id)
            # A timed-out create may still arrive at the provider. Keep its slot
            # and files until its lifetime ends if no ID has ever been observed.
            if sandbox_id or found.sandbox_infos or expired:
                _rollback_publication(db, run_id)
                _remove_stage(run_id)
                db.execute("DELETE FROM opensandbox_runs WHERE run_id=%s", (run_id,))
        finally:
            db.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


def _rollback_publication(db, run_id):
    """Undo an interrupted batch before releasing its slot after restart."""
    from hashlib import sha256

    from juena_core.artifacts import get_artifact_store
    from juena_core.filesystem.service import get_filesystem

    row = db.execute(
        "SELECT publication FROM opensandbox_runs WHERE run_id=%s", (run_id,)
    ).fetchone()
    if not row or not row[0]:
        return
    journal = row[0]
    files = get_filesystem().for_thread(journal["user"], journal["thread"])
    store = get_artifact_store()
    with files.guard():
        files.store.invalidate_usage(files.workspace_id)
        for path, digest, identifier in journal["outputs"]:
            target = files.path(selected_path(path), write=True)
            if target.is_file() and target.stat().st_size <= 10 * 1024**2:
                if sha256(target.read_bytes()).hexdigest() == digest:
                    target.unlink()
            store.discard_unpublished(journal["user"], UUID(identifier))
    db.execute("UPDATE opensandbox_runs SET publication=NULL WHERE run_id=%s", (run_id,))


def active_workspaces():
    with _database() as db:
        return {row[0] for row in db.execute("SELECT workspace_id FROM opensandbox_runs")}


def recover_runs():
    with _database() as db:
        _reap(db)


class OpenSandboxRun:
    """Own the provider sandbox, database admission and staged input copies."""

    def __init__(self, control, files, inputs):
        """Prepare a run that stages its inputs only when a tool first needs them.

        Args:
            control: The foreground run.
            files: The thread's conversation filesystem.
            inputs: ``{path, required, revision?}`` from
                :func:`~juena_core.sandbox.selection.stored_inputs`.
        """
        self.control = control
        self.files = files
        self.inputs = {item["path"]: item for item in inputs}
        self.skipped = []
        self.lock = threading.Lock()
        self.sandbox = None
        self.db = None
        self.unusable = False
        self.published = {}
        self.digests = {}
        self.artifact_ids = set()

    def _open(self):
        config = sandbox_settings()
        provider = config.opensandbox
        key = self.control.id
        lifetime = config.execution_timeout_seconds + 120
        self.control.check()
        if not storage_status(provider.staging_root, config.workspace_limit_bytes)["bounded"]:
            raise ValueError("OpenSandbox staging requires the bounded runtime filesystem")
        db = _database()
        try:
            _reap(db)
            with db.transaction():
                db.execute("SELECT pg_advisory_xact_lock(%s)", (_ADMISSION,))
                count, busy = db.execute(
                    "SELECT count(*), coalesce(bool_or(tenant_id=%s OR workspace_id=%s), false) "
                    "FROM opensandbox_runs",
                    (self.files.tenant_id, self.files.workspace_id),
                ).fetchone()
                if count >= config.concurrency or busy:
                    raise ValueError(
                        "Sandbox capacity is busy. Try again after the active analysis finishes."
                    )
                db.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))
                db.execute(
                    "INSERT INTO opensandbox_runs (run_id,tenant_id,workspace_id,expires_at) "
                    "VALUES (%s,%s,%s,now()+%s)",
                    (
                        key,
                        self.files.tenant_id,
                        self.files.workspace_id,
                        timedelta(seconds=lifetime + 90),
                    ),
                )
        except BaseException:
            db.close()
            raise
        self.db = db
        attempted = False
        try:
            root = provider.staging_root / key
            root.mkdir(mode=0o750)
            # Directories stay writable by their owner so cleanup can remove
            # them; the guest mounts are what make the inputs read-only.
            uploads = root / "uploads"
            uploads.mkdir()
            uploads.chmod(0o755)
            volumes = [
                Volume(
                    name="uploads",
                    host=Host(path=str(provider.host_staging_root / key / "uploads")),
                    mount_path=UPLOADS,
                    read_only=True,
                )
            ]
            remaining = MAX_SELECTED_BYTES
            with self.files.guard(shared=True):
                for index, (path, item) in enumerate(self.inputs.items()):
                    self.control.check()
                    try:
                        data, revision = read_selection(self.files, path, remaining)
                        if item.get("revision") not in (None, revision):
                            raise ValueError(f"{path} changed after it was chosen for analysis")
                    except ValueError as exc:
                        if item["required"]:
                            self.control.stop(failure=f"Analysis stopped: {exc}.")
                            raise asyncio.CancelledError from exc
                        self.skipped.append(str(exc))
                        continue
                    remaining -= len(data)
                    if path.startswith(UPLOADS + "/"):
                        target = uploads / path[len(UPLOADS) + 1 :]
                        for folder in reversed(target.relative_to(uploads).parents[:-1]):
                            if not (uploads / folder).exists():
                                (uploads / folder).mkdir()
                                (uploads / folder).chmod(0o755)
                    else:
                        name = f"input-{index}"
                        target = root / name
                        volumes.append(
                            Volume(
                                name=name,
                                host=Host(path=str(provider.host_staging_root / key / name)),
                                mount_path=path,
                                read_only=True,
                            )
                        )
                    target.write_bytes(data)
                    target.chmod(0o444)
            self.control.check()
            attempted = True
            self.sandbox = SandboxSync.create(
                provider.image,
                entrypoint=["sleep", "infinity"],
                timeout=timedelta(seconds=lifetime),
                ready_timeout=timedelta(seconds=60),
                metadata={"juena-run": key},
                resource={"cpu": config.cpu_limit, "memory": config.memory_limit},
                network_policy=NetworkPolicy(default_action="deny", egress=[]),
                volumes=volumes,
                connection_config=connection_config(),
            )
            db.execute(
                "UPDATE opensandbox_runs SET sandbox_id=%s WHERE run_id=%s", (self.sandbox.id, key)
            )
            _verify_guest_storage(self.sandbox, config.workspace_limit_bytes)
        except BaseException:
            self.unusable = True
            if not attempted:
                _remove_stage(key)
                db.execute("DELETE FROM opensandbox_runs WHERE run_id=%s", (key,))
            raise

    @contextmanager
    def operation(self):
        with self.control.operation(), self.lock:
            self.control.check()
            if self.unusable:
                raise RuntimeError("Analysis environment closed. Start a new turn.")
            if self.sandbox is None:
                self._open()
            else:
                # A later tool may need a full command timeout, regardless of
                # how long the model spent planning between calls.
                self.sandbox.renew(
                    timedelta(seconds=sandbox_settings().execution_timeout_seconds + 120)
                )
            self.control.check()
            try:
                yield self.sandbox
            except (TimeoutError, OSError):
                self.unusable = True
                raise
            except ValueError:
                raise
            except Exception:
                self.unusable = True
                raise

    def skipped_note(self):
        """Return, once, which automatic inputs could not be staged."""
        note, self.skipped = self.skipped, []
        return f"Not staged for this analysis: {'; '.join(note)}." if note else ""

    def admission_released(self):
        """Whether the reconciler has confirmed cleanup and released this slot."""
        with _database() as db:
            return not db.execute(
                "SELECT 1 FROM opensandbox_runs WHERE run_id=%s", (self.control.id,)
            ).fetchone()

    def close(self):
        with self.lock:
            self.unusable = True
            if self.db is None:
                return
            try:
                if self.sandbox is not None:
                    try:
                        self.sandbox.destroy()
                    except SandboxApiException as exc:
                        if exc.status_code != 404:
                            raise
                    _rollback_publication(self.db, self.control.id)
                    _remove_stage(self.control.id)
                    self.db.execute(
                        "DELETE FROM opensandbox_runs WHERE run_id=%s", (self.control.id,)
                    )
            finally:
                self.db.close()
                self.db = None
            if self.sandbox is None:
                # Match uncertain creates by their trusted metadata immediately.
                recover_runs()
                if not self.admission_released():
                    raise RuntimeError("Sandbox creation is awaiting provider reconciliation")
