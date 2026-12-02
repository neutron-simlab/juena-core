"""Staging typed snippets and uploaded attachments into agent state.

One turn's uploads become files under ``/inputs/uploads/`` in the graph's file
state, plus a manifest the model is told to read. Nothing here knows how those
files reach a shell or another program: that is the application's
``ThreadWorkspace``, and it reads :attr:`PreparedCodeChatInputs.workspace_files`.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import replace
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

from deepagents.backends.utils import create_file_data
from fastapi import UploadFile
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from juena_core.filesystem.service import ThreadFiles
from juena_core.log import get_logger
from juena_core.schema.upload_limits import (
    MAX_ATTACHMENT_BYTES,
    UploadPolicy,
    validate_attachments,
)
from juena_core.server.chat.input_constants import (
    INPUTS_PREFIX as _INPUTS_PREFIX,
)
from juena_core.server.chat.input_constants import (
    UPLOADS_MANIFEST_PATH as _UPLOADS_MANIFEST_PATH,
)
from juena_core.server.chat.input_constants import (
    UPLOADS_PREFIX as _UPLOADS_PREFIX,
)
from juena_core.server.chat.input_types import PreparedCodeChatInputs, UploadedAttachment
from juena_core.server.chat.pdf_conversion import PdfConversion
from juena_core.server.chat.input_utils import (
    build_inputs_manifest,
    build_uploads_manifest,
    extract_pasted_code_context,
)
from juena_core.server.chat.input_utils import (
    is_persistent_input_path as _is_persistent_input_path,
)
from juena_core.server.chat.input_utils import (
    staged_code_path,
)

logger = get_logger(__name__)

__all__ = [
    "sanitize_uploaded_filename",
    "normalize_uploaded_attachments",
    "get_existing_input_files",
    "prepare_code_chat_turn_inputs",
]

# Read in chunks so an oversized upload is refused after one chunk rather than
# after the whole body has been buffered into memory.
_UPLOAD_CHUNK_BYTES = 64 * 1024


def sanitize_uploaded_filename(filename: str | None) -> str:
    """Return a safe leaf filename for staging under ``/inputs/uploads``.

    Args:
        filename: The name the client sent, if any.

    Returns:
        The last part of the name with unsafe characters replaced by ``_``, or
        ``upload.txt`` when nothing usable is left.
    """

    original = Path(filename or "upload.txt").name
    if original in {"", ".", ".."}:
        original = "upload.txt"

    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", original).lstrip(".")
    if not sanitized:
        sanitized = "upload.txt"
    return sanitized


def _dedupe_staged_name(filename: str, taken_names: set[str]) -> str:
    stem = Path(filename).stem or "upload"
    suffix = Path(filename).suffix
    candidate = filename
    index = 2

    while candidate in taken_names:
        candidate = f"{stem}_{index}{suffix}"
        index += 1

    taken_names.add(candidate)
    return candidate


async def _read_upload_bounded(
    upload: UploadFile, filename: str, max_bytes: int = MAX_ATTACHMENT_BYTES,
    remaining_bytes: int | None = None,
) -> bytes:
    """Read *upload* into memory, refusing anything over the per-file limit.

    Starlette reports ``size`` for multipart uploads, so the common oversized
    case is rejected without reading at all. The chunked loop is the fallback
    for streams that do not report a size: it stops one chunk past the limit
    instead of buffering the entire body first.
    """

    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        raise ValueError(
            f"File '{filename}' exceeds the {max_bytes / 1024**2:g} MiB per-file limit."
        )
    if isinstance(declared_size, int) and remaining_bytes is not None and declared_size > remaining_bytes:
        raise ValueError("Attachments exceed the combined upload limit.")

    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(_UPLOAD_CHUNK_BYTES):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(
                f"File '{filename}' exceeds the {max_bytes / 1024**2:g} MiB per-file limit."
            )
        if remaining_bytes is not None and total > remaining_bytes:
            raise ValueError("Attachments exceed the combined upload limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_upload_text(raw: bytes, filename: str) -> str:
    # Strict decoding is what tells text from binary. Decoding with
    # errors="replace" and rejecting U+FFFD instead would also reject valid
    # UTF-8 files that contain a replacement character.
    #
    # "utf-8-sig" strips a byte-order mark a Windows editor may have written.
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File '{filename}' must be a valid UTF-8 text file.") from exc

    if "\x00" in decoded:
        raise ValueError(f"File '{filename}' must be a valid UTF-8 text file.")
    return decoded


async def normalize_uploaded_attachments(
    attachments: Sequence[UploadFile] | None,
    *,
    existing_upload_paths: Sequence[str] | None = None,
    allowed_suffixes: Collection[str] | None = None,
    preserve_bytes: bool = False,
    upload_policy: UploadPolicy | None = None,
    thread_files: ThreadFiles | None = None,
    pdf_conversion: PdfConversion | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[list[UploadedAttachment], dict[str, Any]]:
    """Validate a complete batch before publishing text state or workspace bytes.

    Binary uploads are opt-in and never enter graph file state. A PDF is
    converted to Markdown before anything is published, and the Markdown is
    published next to it as ``<path>.md``; a refused conversion refuses the
    whole batch.

    Args:
        attachments: The uploaded files. All are closed before this returns.
        existing_upload_paths: Upload paths already staged on the thread, so
            new names do not collide with them.
        allowed_suffixes: The older, text-only way to set accepted extensions;
            pass it or ``upload_policy``, not both.
        preserve_bytes: Keep text exactly as uploaded, including a byte-order
            mark.
        upload_policy: Which text and binary uploads are accepted, and their
            size limits.
        thread_files: The thread's persistent files. When given, uploads are
            written there instead of into graph state.
        pdf_conversion: Converts PDF uploads to Markdown; required when the
            batch has one.
        on_status: Told when the batch waits for, or starts, a conversion.

    Returns:
        The accepted attachments, and the graph file-state update for them.

    Raises:
        ValueError: The batch is refused: by the upload policy, for its size,
            for text that is not valid UTF-8, for an invalid TIFF or PDF
            header, or because a PDF could not be converted.
    """

    uploads = list(attachments or [])
    files_update: dict[str, Any] = {}
    normalized: list[UploadedAttachment] = []
    taken_names = {
        Path(path).name
        for path in (existing_upload_paths or [])
        if isinstance(path, str) and path.startswith(_UPLOADS_PREFIX)
    }

    try:
        if upload_policy is not None and allowed_suffixes is not None:
            raise ValueError("Specify upload_policy or allowed_suffixes, not both")
        policy = upload_policy or UploadPolicy(
            **({"text_suffixes": frozenset(allowed_suffixes)} if allowed_suffixes is not None else {})
        )
        errors = validate_attachments(
            [(u.filename or "upload.txt", getattr(u, "size", None)) for u in uploads],
            upload_policy=policy,
        )
        if errors:
            raise ValueError(" ".join(errors))
        has_pdf = any(
            Path(sanitize_uploaded_filename(u.filename)).suffix.lower() == ".pdf" for u in uploads
        ) and ".pdf" in policy.binary_suffixes
        if has_pdf and pdf_conversion is None:
            raise ValueError("PDF uploads require a PDF conversion")
        payloads: list[tuple[str, bytes, bytes | None]] = []
        # Admission comes before any upload is read, so a request waiting for a
        # conversion slot holds none of its files' bytes.
        async with pdf_conversion.admit(on_status) if has_pdf else nullcontext() as slot:
            total = 0
            for index, upload in enumerate(uploads, start=1):
                original_name = upload.filename or f"upload_{index}.txt"
                sanitized_name = sanitize_uploaded_filename(original_name)
                staged_name = _dedupe_staged_name(sanitized_name, taken_names)
                suffix = Path(sanitized_name).suffix.lower()
                binary = suffix in policy.binary_suffixes
                if binary and thread_files is None:
                    raise ValueError("Binary uploads require a conversation filesystem")
                raw = await _read_upload_bounded(
                    upload, original_name, policy.file_limit(sanitized_name), policy.max_total_bytes - total,
                )
                total += len(raw)
                text = None
                if suffix == ".pdf" and binary:
                    if not raw.startswith(b"%PDF-"):
                        raise ValueError(f"File '{original_name}' has an invalid PDF header.")
                    media_type = "application/pdf"
                elif binary:
                    classic = raw.startswith((b"II\x2a\x00", b"MM\x00\x2a")) and len(raw) >= 8
                    big = raw.startswith((b"II\x2b\x00\x08\x00\x00\x00", b"MM\x00\x2b\x00\x08\x00\x00")) and len(raw) >= 16
                    if not (classic or big):
                        raise ValueError(f"File '{original_name}' has an invalid TIFF header.")
                    media_type = "image/tiff"
                else:
                    text = _decode_upload_text(raw, original_name)
                    if preserve_bytes:
                        text = raw.decode("utf-8")
                    media_type = "text/plain"
                staged_path = f"{_UPLOADS_PREFIX}{staged_name}"
                if thread_files is None:
                    files_update[staged_path] = create_file_data(text)
                payloads.append((staged_name, raw, None))
                normalized.append(UploadedAttachment(
                    original_filename=original_name, staged_path=staged_path,
                    char_count=len(text) if text is not None else None,
                    size_bytes=len(raw), media_type=media_type,
                ))
            for index, attachment in enumerate(normalized):
                if attachment.media_type == "application/pdf":
                    if on_status is not None:
                        on_status(f"Converting {attachment.original_filename} to Markdown…")
                    name, raw, _ = payloads[index]
                    payloads[index] = (name, raw, await slot.run(raw, attachment.original_filename))
        if thread_files is not None and payloads:
            async with thread_files.aguard():
                paths = thread_files.add_uploads(payloads)
            normalized = [
                replace(
                    upload, staged_path=path,
                    markdown_path=f"{path}.md" if payload[2] is not None else None,
                )
                for upload, path, payload in zip(normalized, paths, payloads)
            ]
        return normalized, files_update
    finally:
        for upload in uploads:
            await upload.close()


async def get_existing_input_files(
    agent: CompiledStateGraph,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Return the current staged ``/inputs`` files for the active thread.

    Args:
        agent: The compiled graph.
        config: The run's config, naming the thread.

    Returns:
        The thread's files under ``/inputs``, or an empty dict when the state
        cannot be read.
    """

    try:
        state: Any = await agent.aget_state(config=config)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.warning("Failed to inspect existing staged inputs: %s", exc)
        return {}

    values = getattr(state, "values", {}) or {}
    files = values.get("files", {}) or {}
    return {
        path: file_data
        for path, file_data in files.items()
        if isinstance(path, str) and path.startswith(_INPUTS_PREFIX)
    }


async def prepare_code_chat_turn_inputs(
    agent: CompiledStateGraph,
    config: RunnableConfig,
    message: str,
    attachments: Sequence[UploadFile] | None = None,
    *,
    closing_note: str,
    allowed_suffixes: Collection[str] | None = None,
    thread_files: ThreadFiles | None = None,
    upload_policy: UploadPolicy | None = None,
    pdf_conversion: PdfConversion | None = None,
    on_status: Callable[[str], None] | None = None,
) -> PreparedCodeChatInputs | None:
    """Prepare staged ``/inputs`` files and a manifest for one chat turn.

    Args:
        agent: The compiled graph.
        config: The run's config, naming the thread.
        message: The text the user typed.
        attachments: Files uploaded with this turn.
        closing_note: Last paragraph of the manifest.
        allowed_suffixes: The older, text-only way to set accepted extensions.
        thread_files: The thread's persistent files, if the application has
            them.
        upload_policy: Which uploads are accepted, and their size limits.
        pdf_conversion: Converts PDF uploads to Markdown.
        on_status: Told when the turn waits for, or starts, a conversion.

    Returns:
        The message override and file updates for this turn, or None when the
        turn has nothing to stage or clear.

    Raises:
        ValueError: An upload is refused.
    """

    existing_files = await get_existing_input_files(agent, config)
    existing_upload_paths = sorted(
        path for path in existing_files if path.startswith(_UPLOADS_PREFIX)
    )
    files_update: dict[str, Any | None] = {
        path: None for path in existing_files if not _is_persistent_input_path(path)
    }

    if thread_files is not None:
        async with thread_files.aguard():
            thread_files.migrate(existing_files)
    uploaded, uploaded_updates = await normalize_uploaded_attachments(
        attachments,
        existing_upload_paths=existing_upload_paths,
        allowed_suffixes=allowed_suffixes,
        preserve_bytes=thread_files is not None,
        upload_policy=upload_policy,
        thread_files=thread_files,
        pdf_conversion=pdf_conversion,
        on_status=on_status,
    )
    files_update.update(uploaded_updates)
    if thread_files is not None:
        async with thread_files.aguard():
            upload_dir = thread_files.path("/workspace/uploads")
            existing_upload_paths = sorted(
                f"/workspace/uploads/{p.name}" for p in upload_dir.iterdir()
                if p.is_file() and not p.is_symlink()
            ) if upload_dir.is_dir() else []
        # Disk is authoritative. Legacy paths remain readable via the alias map.
        for path in list(files_update):
            if path.startswith(_UPLOADS_PREFIX):
                del files_update[path]
        for path in existing_files:
            if path.startswith(_UPLOADS_PREFIX):
                files_update[path] = None
    has_thread_uploads = bool(existing_upload_paths or uploaded)

    uploads_manifest = build_uploads_manifest(existing_files, existing_upload_paths, uploaded)
    if thread_files is not None and existing_upload_paths:
        uploads_manifest = ("# Conversation uploads\n\n" + "\n".join(
            f"- `{path}`" for path in existing_upload_paths
        ), None)
    if uploads_manifest is not None:
        manifest_content, manifest_created_at = uploads_manifest
        files_update[_UPLOADS_MANIFEST_PATH] = create_file_data(
            manifest_content, created_at=manifest_created_at
        )

    pasted_context = extract_pasted_code_context(message)
    has_turn_inputs = bool(uploaded or pasted_context is not None)
    if has_turn_inputs:
        files_update["/inputs/current_message.txt"] = create_file_data(message)
        if pasted_context and pasted_context.contains_code:
            files_update[staged_code_path(pasted_context)] = create_file_data(pasted_context.code)
        if pasted_context and pasted_context.contains_error:
            files_update["/inputs/current_error.txt"] = create_file_data(
                pasted_context.error_text
            )

    # Materialise exactly the state update the graph is about to receive, so
    # this comes after the manifest and turn helper files are added. Computed
    # earlier, a workspace read by a separate process would get only the raw
    # upload.
    workspace_files = dict(existing_files)
    for path, file_data in files_update.items():
        if file_data is None:
            workspace_files.pop(path, None)
        else:
            workspace_files[path] = file_data

    if has_turn_inputs or has_thread_uploads:
        return PreparedCodeChatInputs(
            message_override=build_inputs_manifest(
                message,
                uploaded,
                pasted_context,
                has_thread_uploads=has_thread_uploads,
                closing_note=closing_note,
                uploads_prefix="/workspace/uploads/" if thread_files else _UPLOADS_PREFIX,
            ),
            files_update=files_update,
            attachments=tuple(uploaded),
            workspace_files=workspace_files,
        )

    if files_update:
        return PreparedCodeChatInputs(
            message_override=message,
            files_update=files_update,
            attachments=tuple(uploaded),
            workspace_files=workspace_files,
        )

    return None
