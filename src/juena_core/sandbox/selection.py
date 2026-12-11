"""Validate the exact revision and size of each foreground analysis input."""

from hashlib import sha256

from juena_core.filesystem.storage import assert_safe_path

__all__ = ["SelectionChanged", "read_selection", "snapshot", "selected_path"]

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


class SelectionChanged(ValueError):
    """Selected files changed or disappeared after they were selected.

    Raised only after every file was read, so one answer can name them all.

    Attributes:
        files: The current revision of every selected and uploaded file, or
            None for a selected file that is gone.
        changed: The selected paths whose revision no longer matches.
    """

    def __init__(self, files: dict[str, str | None], changed: list[str]) -> None:
        stale = [path for path in changed if files[path] is not None]
        gone = [path for path in changed if files[path] is None]
        parts = []
        if stale:
            many = len(stale) > 1
            parts.append(f"Selected file{'s' if many else ''} changed. "
                         f"Select {'them' if many else 'it'} again: {', '.join(stale)}")
        if gone:
            parts.append(f"Selected file is unavailable: {', '.join(gone)}")
        super().__init__(". ".join(parts))
        self.files, self.changed = files, changed


def snapshot(files, selected, uploads) -> dict[str, str]:
    expected = dict.fromkeys(uploads)
    for item in selected:
        if expected.get(item.path) not in (None, item.revision):
            raise ValueError("Conflicting revisions for one selected file")
        expected[item.path] = item.revision
    if len(expected) > MAX_SELECTED_FILES:
        raise ValueError("Too many files selected for analysis")
    revisions: dict[str, str | None] = {}
    remaining = MAX_SELECTED_BYTES
    with files.guard(shared=True):
        for path, wanted in expected.items():
            try:
                content, revisions[path] = read_selection(files, path, remaining)
            except ValueError as exc:
                # read_selection reports a missing file as a ValueError from
                # FileNotFoundError. A missing upload is still a plain error.
                if wanted is None or not isinstance(exc.__cause__, FileNotFoundError):
                    raise
                revisions[path] = None
                continue
            remaining -= len(content)
    changed = [path for path, wanted in expected.items()
               if wanted is not None and revisions[path] != wanted]
    if changed:
        raise SelectionChanged(revisions, changed)
    return revisions
