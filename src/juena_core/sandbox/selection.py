"""Validate the exact revision and size of each foreground analysis input."""

from hashlib import sha256

from juena_core.filesystem.storage import assert_safe_path

__all__ = ["read_selection", "snapshot", "selected_path"]

MAX_SELECTED_FILES = 16
MAX_SELECTED_BYTES = 96 * 1024**2
MAX_FILE_BYTES = 64 * 1024**2


def selected_path(path: str) -> str:
    logical = assert_safe_path(path)
    if (
        str(logical) != path
        or len(logical.parts) < 3
        or logical.parts[1] != "workspace"
        or any(part.startswith(".") for part in logical.parts[2:])
        or logical.parts[2] == "conversation_history"
        or len(path) > 4096
        or any(ord(char) < 32 for char in path)
    ):
        raise ValueError("Select a regular conversation file under /workspace")
    return path


def read_selection(files, path: str, remaining: int = MAX_FILE_BYTES) -> tuple[bytes, str]:
    limit = min(MAX_FILE_BYTES, remaining)
    try:
        data = files.read(selected_path(path), {}, limit=limit + 1)
    except FileNotFoundError as exc:
        raise ValueError(f"Selected file is unavailable: {path}") from exc
    if len(data) > limit:
        raise ValueError("Analysis selection exceeds its file or total byte limit")
    return data, sha256(data).hexdigest()


def snapshot(files, selected, uploads) -> dict[str, str]:
    revisions = dict.fromkeys(uploads)
    for item in selected:
        if revisions.get(item.path) not in (None, item.revision):
            raise ValueError("Conflicting revisions for one selected file")
        revisions[item.path] = item.revision
    if len(revisions) > MAX_SELECTED_FILES:
        raise ValueError("Too many files selected for analysis")
    remaining = MAX_SELECTED_BYTES
    with files.guard(shared=True):
        for path, expected in revisions.items():
            content, revision = read_selection(files, path, remaining)
            if expected is not None and revision != expected:
                raise ValueError(f"Selected file changed. Select it again: {path}")
            revisions[path] = revision
            remaining -= len(content)
    return revisions
