"""Configuration boundary for the optional sandbox runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "SandboxRuntimeSettings",
    "OpenSandboxSettings",
    "configure_sandbox",
    "sandbox_settings",
    "sandbox_enabled",
]


@dataclass(frozen=True, slots=True)
class OpenSandboxSettings:
    """Private service address and two views of the selected-file staging directory."""

    domain: str
    api_key: str = field(repr=False)
    image: str
    staging_root: Path
    host_staging_root: Path
    protocol: str = "http"


@dataclass(frozen=True, slots=True)
class SandboxRuntimeSettings:
    """Application-side settings for job submission and workspace staging.

    Worker-only limits are read by ``SandboxWorkerSettings`` in ``executor``.
    Values repeated here must match the worker deployment; the API uses them
    for admission, timeouts, and the human approval card.

    Attributes:
        enabled: Whether the application offers sandbox execution at all.
        identity_secret: The key that turns user and thread ids into tenant and
            workspace ids. At least 32 characters when ``enabled``.
        workspace_root: The folder that holds every conversation's workspace.
        concurrency: How many jobs may be active at once; more are refused as busy.
        execution_timeout_seconds: The longest a single command may run.
        max_output_bytes: How much of a command's output is kept.
        workspace_limit_bytes: The most a single workspace may hold.
        idle_ttl_seconds: How long an unused workspace is kept.
        cpu_limit: The CPU limit shown on the approval card.
        memory_limit: The memory limit shown on the approval card.
    """

    enabled: bool
    identity_secret: str | None
    workspace_root: Path
    concurrency: int = 4
    execution_timeout_seconds: int = 600
    max_output_bytes: int = 100_000
    workspace_limit_bytes: int = 5 * 1024**3
    idle_ttl_seconds: int = 24 * 3600
    cpu_limit: str = "2"
    memory_limit: str = "4g"
    opensandbox: OpenSandboxSettings | None = None


_sandbox_settings: SandboxRuntimeSettings | None = None


def _validate(value: SandboxRuntimeSettings) -> None:
    provider = value.opensandbox
    if value.enabled and provider is not None:
        if not (provider.domain and provider.api_key and provider.image):
            raise ValueError("OpenSandbox requires a domain, API key and scientific image")
        if provider.protocol not in {"https", "http"} or "/" in provider.domain:
            raise ValueError("Invalid OpenSandbox service address")
        if not (provider.staging_root.is_absolute() and provider.host_staging_root.is_absolute()):
            raise ValueError("OpenSandbox staging paths must be absolute")
    if value.concurrency < 1:
        raise ValueError("sandbox concurrency must be at least 1")
    if value.execution_timeout_seconds <= 0:
        raise ValueError("sandbox execution timeout must be positive")
    if value.max_output_bytes <= 0:
        raise ValueError("sandbox max output bytes must be positive")
    if value.workspace_limit_bytes <= 0:
        raise ValueError("sandbox workspace limit must be positive")
    if value.idle_ttl_seconds <= 0:
        raise ValueError("sandbox idle TTL must be positive")
    if value.enabled and len(value.identity_secret or "") < 32:
        raise ValueError(
            "sandbox identity secret must contain at least 32 characters when enabled"
        )


def configure_sandbox(settings_: SandboxRuntimeSettings) -> None:
    """Install sandbox settings before constructing the FastAPI application.

    Import the selected provider's ORM model before the application creates
    its tables. OpenSandbox uses ``opensandbox_runs`` for admission and
    recovery. The Podman worker uses the ``sandbox_jobs`` queue.

    Args:
        settings_: The settings to install.

    Raises:
        ValueError: A setting is out of range.
        RuntimeError: Different settings were installed already.
    """

    _validate(settings_)
    global _sandbox_settings
    if _sandbox_settings is not None and _sandbox_settings != settings_:
        raise RuntimeError("configure_sandbox() has already been called")
    _sandbox_settings = settings_
    if settings_.enabled and settings_.opensandbox is not None:
        from juena_core.sandbox import session_model as _sessions  # noqa: F401
    elif settings_.enabled:
        from juena_core.sandbox import models as _models  # noqa: F401


def sandbox_settings() -> SandboxRuntimeSettings:
    """Return the installed sandbox settings.

    Returns:
        The settings passed to ``configure_sandbox``.

    Raises:
        RuntimeError: ``configure_sandbox`` has not been called.
    """

    if _sandbox_settings is None:
        raise RuntimeError("configure_sandbox() has not been called")
    return _sandbox_settings


def sandbox_enabled() -> bool:
    """Return whether an explicitly configured sandbox is enabled.

    Returns:
        False when ``configure_sandbox`` has not been called.
    """

    return bool(_sandbox_settings is not None and _sandbox_settings.enabled)
