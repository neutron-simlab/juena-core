"""One durable admission per live OpenSandbox environment."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import JSON, DateTime, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from juena_core.server.database.models import Base

__all__ = ["OpenSandboxRun"]


class OpenSandboxRun(Base):
    __tablename__ = "opensandbox_runs"

    run_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), unique=True)
    workspace_id: Mapped[str] = mapped_column(String(64), unique=True)
    sandbox_id: Mapped[str | None]
    publication: Mapped[dict | None] = mapped_column(JSON)
    command_id: Mapped[str | None]
    # Keep an uncertain creation admitted through its maximum provider lifetime.
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
