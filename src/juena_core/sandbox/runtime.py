"""Runtime identity resolution and tenant-scoped specialist backends."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deepagents.backends import CompositeBackend
from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox
from deepagents.backends.utils import file_data_to_string
from langgraph.config import get_config
from langgraph.runtime import get_runtime

from juena_core.agents.backends import (
    FINDINGS_PREFIX,
    FindingsStateBackend,
    ReadOnlyFilesystemBackend,
)
from juena_core.filesystem.service import get_filesystem
from juena_core.filesystem.backend import ConversationBackend
from juena_core.config import settings as core_settings
from juena_core.runtime_context import _context_value
from juena_core.sandbox.backend import PodmanSandboxBackend, ReadOnlySandboxInputsBackend
from juena_core.sandbox.config import sandbox_enabled, sandbox_settings
from juena_core.sandbox.jobs import SandboxJobs, tenant_id_for, workspace_id_for
from juena_core.sandbox.workspace import WorkspaceStore
from juena_core.server.run_control import control_from

__all__ = [
    "RuntimePodmanSandboxBackend",
    "runtime_sandbox_backend",
    "sandbox_enabled",
    "get_workspace_store",
    "set_workspace_store_for_tests",
    "get_sandbox_jobs",
    "set_sandbox_jobs_for_tests",
    "close_sandbox_jobs",
    "sandbox_lifespan",
    "build_sandbox_backend",
    "stage_runtime_inputs",
    "delete_runtime_workspace",
]


@dataclass(frozen=True, slots=True)
class _SandboxIdentity:
    """Who a sandbox call runs for, with their hashed tenant and workspace ids."""

    user_id: str
    thread_id: str
    run_id: str | None
    tenant_id: str
    workspace_id: str

    @classmethod
    def from_runtime(cls, runtime: Any) -> "_SandboxIdentity":
        """Read the identity from the graph runtime; raise ``RuntimeError`` if it is incomplete."""
        context = getattr(runtime, "context", None)
        user_id = _context_value(context, "user_id")
        thread_id = _context_value(context, "thread_id")
        if not user_id or not thread_id:
            raise RuntimeError("Sandbox execution requires authenticated user_id and thread_id")
        config = getattr(runtime, "config", None)
        if config is None:
            try:
                config = get_config()
            except (KeyError, RuntimeError):
                config = {}
        execution_info = getattr(runtime, "execution_info", None)
        run_id = getattr(execution_info, "run_id", None)
        if not run_id:
            run_id = config.get("run_id") if hasattr(config, "get") else None
        secret = sandbox_settings().identity_secret
        if not secret:
            raise RuntimeError("Sandbox identity secret is unavailable")
        return cls(
            user_id=user_id,
            thread_id=thread_id,
            run_id=str(run_id) if run_id else None,
            tenant_id=tenant_id_for(user_id, secret),
            workspace_id=workspace_id_for(user_id, thread_id, secret),
        )


_workspace_store: WorkspaceStore | None = None


def get_workspace_store() -> WorkspaceStore:
    """Return the store that holds workspace files.

    Returns:
        The shared conversation filesystem's store when one is configured,
        otherwise one built from the sandbox settings.
    """
    global _workspace_store
    if get_filesystem() is not None:
        return get_filesystem().store
    config = sandbox_settings()
    if _workspace_store is None or _workspace_store.root != config.workspace_root:
        _workspace_store = WorkspaceStore(
            config.workspace_root,
            limit_bytes=config.workspace_limit_bytes,
            idle_ttl_seconds=config.idle_ttl_seconds,
        )
    return _workspace_store


def set_workspace_store_for_tests(store: WorkspaceStore | None) -> None:
    """Replace the cached workspace store, for tests.

    Args:
        store: The store to use, or None to build a new one on next use.
    """
    global _workspace_store
    _workspace_store = store


# The application's shared connection pool. It lives here rather than in
# `jobs.py` so that the standalone worker, which imports `jobs.py`, never pulls
# in — or has to satisfy — the application's configuration.
_jobs: SandboxJobs | None = None
_jobs_lock = threading.Lock()


def get_sandbox_jobs() -> SandboxJobs:
    """Return the application's job queue, opening it on first use.

    Returns:
        The queue shared by every request in this process.

    Raises:
        RuntimeError: The sandbox is not configured or not enabled, or
            ``DATABASE_URL`` is not set.
    """
    global _jobs
    if _jobs is not None:
        return _jobs
    config = sandbox_settings()
    if not config.enabled:
        raise RuntimeError("Sandbox execution is disabled")
    database_url = core_settings().DATABASE_URL
    if not database_url:
        raise RuntimeError("Sandbox jobs need DATABASE_URL")
    with _jobs_lock:
        if _jobs is None:
            jobs = SandboxJobs(
                database_url,
                concurrency=config.concurrency,
            )
            jobs.open()
            _jobs = jobs
    return _jobs


def set_sandbox_jobs_for_tests(jobs: SandboxJobs | None) -> None:
    """Replace the shared job queue, for tests.

    Args:
        jobs: The queue to use, or None to open a new one on next use.
    """
    global _jobs
    _jobs = jobs


def close_sandbox_jobs() -> None:
    """Close the shared job queue if it is open."""
    global _jobs
    if _jobs is not None:
        _jobs.close()
        _jobs = None


@asynccontextmanager
async def sandbox_lifespan() -> AsyncGenerator[None, None]:
    """Close the lazily opened application-side queue during API shutdown.

    Yields:
        Control while the API runs.
    """

    if sandbox_enabled() and sandbox_settings().opensandbox is not None:
        from juena_core.sandbox.opensandbox_run import recover_runs

        async def reconcile():
            while True:
                try:
                    await asyncio.to_thread(recover_runs)
                except Exception:
                    logging.getLogger(__name__).exception("OpenSandbox reconciliation will retry")
                await asyncio.sleep(30)

        task = asyncio.create_task(reconcile())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    else:
        try:
            yield
        finally:
            close_sandbox_jobs()


class _RuntimeSandboxBackend(BaseSandbox):
    """Resolve the tool backend inside the current LangGraph execution context."""

    @property
    def id(self) -> str:
        """The current conversation's workspace id."""
        return self._resolve().id

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a command in the current conversation's sandbox.

        Args:
            command: The shell command to run.
            timeout: Seconds to allow. None means the configured limit.

        Returns:
            The provider's command result.
        """
        return self._resolve().execute(command, timeout=timeout)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write files into the current conversation's workspace.

        Args:
            files: ``(path, content)`` pairs.

        Returns:
            One response per file, in order.
        """
        return self._resolve().upload_files(files)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read files from the current conversation's workspace.

        Args:
            paths: The files to read.

        Returns:
            One response per path, in order.
        """
        return self._resolve().download_files(paths)


class RuntimePodmanSandboxBackend(_RuntimeSandboxBackend):
    """Resolve the tenant-bound Podman sandbox from the active graph runtime."""

    @staticmethod
    def _resolve() -> PodmanSandboxBackend:
        """Build the backend for the conversation of the running graph."""
        runtime = get_runtime()
        identity = _SandboxIdentity.from_runtime(runtime)
        control = control_from(runtime.context)
        return PodmanSandboxBackend(
            jobs=get_sandbox_jobs(),
            workspaces=get_workspace_store(),
            tenant_id=identity.tenant_id,
            workspace_id=identity.workspace_id,
            user_id=identity.user_id,
            thread_id=identity.thread_id,
            # Delegated graphs have their own config; Stop owns the root run.
            run_id=control.id if control is not None else identity.run_id,
            control=control,
        )


class RuntimeOpenSandboxBackend(_RuntimeSandboxBackend):
    """Delegate Deep Agents file tools and execution to the authenticated root run."""

    @staticmethod
    def _resolve():
        from juena_core.sandbox.opensandbox_backend import OpenSandboxBackend
        context = get_runtime().context
        control = control_from(context)
        if (control is None or control.analysis_run is None
                or control.user_id != _context_value(context, "user_id")
                or control.thread_id != _context_value(context, "thread_id")):
            raise RuntimeError("Analysis requires an authenticated foreground run")
        return OpenSandboxBackend(control.analysis_run)


def runtime_sandbox_backend():
    if sandbox_settings().opensandbox is not None:
        return RuntimeOpenSandboxBackend()
    return RuntimePodmanSandboxBackend()


def build_sandbox_backend(
    *,
    repo_cache_root: Path | None,
    skills_dir: Path | None,
    has_skills: bool,
) -> CompositeBackend:
    """Build a specialist's backend: the sandbox by default, plus read-only routes.

    Args:
        repo_cache_root: Folder of cloned repositories served at ``/repos/``, or None.
        skills_dir: Folder of skills served at ``/skills/``, or None.
        has_skills: Whether ``skills_dir`` holds any skills; ``/skills/`` is
            mounted only then.

    Returns:
        A backend that runs commands in the sandbox and keeps findings in graph
        state. With the shared conversation filesystem, ``/workspace/`` and
        ``/inputs/`` are served from it.

    Raises:
        RuntimeError: Sandbox execution is not enabled.
    """
    if not sandbox_enabled():
        raise RuntimeError("Cannot build a sandbox backend while SANDBOX_ENABLED is false")

    sandbox = runtime_sandbox_backend()
    routes: dict[str, Any] = {
        "/inputs/": ReadOnlySandboxInputsBackend(sandbox),
        # Graph state, never the container: the sandbox root is read-only
        # (`Errno 30: Read-only file system`), and a background specialist runs
        # with no sandbox at all, so it could not see findings stored there.
        FINDINGS_PREFIX: FindingsStateBackend(),
    }
    if get_filesystem() is not None and sandbox_settings().opensandbox is None:
        routes["/workspace/"] = ConversationBackend(writable=True)
        routes["/inputs/"] = ConversationBackend(root="/inputs")
    if repo_cache_root is not None:
        routes["/repos/"] = ReadOnlyFilesystemBackend(
            root_dir=repo_cache_root,
            virtual_mode=True,
            label="read-only repository",
        )
    if skills_dir is not None and has_skills:
        routes["/skills/"] = ReadOnlyFilesystemBackend(
            root_dir=skills_dir,
            virtual_mode=True,
            label="read-only skill",
        )
    return CompositeBackend(
        default=sandbox,
        routes=routes,
        # Deep Agents stores oversized tool output and conversation summaries
        # beneath this root. The sandbox root filesystem is intentionally
        # read-only; `/workspace` is its only writable area.
        artifacts_root="/workspace/.scratch",
    )


async def stage_runtime_inputs(
    *,
    user_id: str,
    thread_id: str,
    files: dict[str, Any],
) -> None:
    """Copy a run's ``/inputs/`` files into the conversation's workspace.

    Does nothing when neither the shared conversation filesystem nor the
    sandbox is enabled.

    Args:
        user_id: The signed-in user.
        thread_id: The conversation.
        files: The run's files by path; only those under ``/inputs/`` are staged.

    Raises:
        RuntimeError: The workspace is busy, or the sandbox identity secret is missing.
    """
    filesystem = get_filesystem()
    if filesystem is not None:
        thread_files = filesystem.for_thread(user_id, thread_id)
        def stage_shared():
            with thread_files.guard():
                filesystem.assert_idle(thread_files.workspace_id)
                thread_files.migrate(files)
                aliases = thread_files.aliases()
                staged = [(path, file_data_to_string(data).encode("utf-8"))
                          for path, data in files.items()
                          if path.startswith("/inputs/") and data is not None and path not in aliases]
                staged.extend((old, thread_files.read(new, {})) for old, new in thread_files.aliases(live_only=True).items())
                thread_files.store.stage_inputs(thread_files.workspace_id, thread_files.tenant_id, staged)
        await asyncio.to_thread(stage_shared)
        return
    if not sandbox_enabled():
        return
    secret = sandbox_settings().identity_secret
    if not secret:
        raise RuntimeError("Sandbox identity secret is unavailable")
    tenant_id = tenant_id_for(user_id, secret)
    workspace_id = workspace_id_for(user_id, thread_id, secret)
    staged: list[tuple[str, bytes]] = []
    for path, file_data in sorted(files.items()):
        if not path.startswith("/inputs/") or file_data is None:
            continue
        staged.append((path, file_data_to_string(file_data).encode("utf-8")))
    jobs = get_sandbox_jobs()

    def stage() -> None:
        with jobs.workspace_guard(workspace_id) as available:
            if not available:
                raise RuntimeError("Sandbox workspace is busy")
            get_workspace_store().stage_inputs(workspace_id, tenant_id, staged)

    await asyncio.to_thread(stage)


async def delete_runtime_workspace(*, user_id: str, thread_id: str) -> None:
    """Delete the conversation's sandbox workspace, unless a job is using it.

    Does nothing with the shared conversation filesystem or with the sandbox
    disabled.

    Args:
        user_id: The signed-in user.
        thread_id: The conversation.

    Raises:
        RuntimeError: The sandbox identity secret is missing.
    """
    if get_filesystem() is not None:
        return
    if not sandbox_enabled():
        return
    secret = sandbox_settings().identity_secret
    if not secret:
        raise RuntimeError("Sandbox identity secret is unavailable")
    tenant_id = tenant_id_for(user_id, secret)
    workspace_id = workspace_id_for(user_id, thread_id, secret)
    jobs = get_sandbox_jobs()

    def delete() -> None:
        with jobs.workspace_guard(workspace_id) as available:
            if available:
                get_workspace_store().delete(workspace_id, tenant_id)

    await asyncio.to_thread(delete)
