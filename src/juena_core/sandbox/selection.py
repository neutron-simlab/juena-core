"""Choose the conversation files a foreground analysis can read.

Eligible uploads from the chat are available automatically, within the limits
below. A file the user names with ``@`` in the message is required: the
analysis gets exactly that file, or the user is told why it cannot.

``@name`` names ``/workspace/uploads/name``; ``@/workspace/...`` names that
exact path; either may be quoted, ``@"a b.csv"``, when it contains spaces. A
token that names no file is ordinary text.
"""

import json
import re
from dataclasses import dataclass, field
from hashlib import sha256

from juena_core.filesystem.storage import assert_safe_path

__all__ = [
    "UPLOADS",
    "AnalysisPlan",
    "analysis_inputs",
    "mention_for",
    "read_selection",
    "selected_path",
    "stored_inputs",
]

UPLOADS = "/workspace/uploads"
MAX_SELECTED_FILES = 16
MAX_DEFAULT_FILES = 100
MAX_SELECTED_BYTES = 256 * 1024**2
MAX_FILE_BYTES = 64 * 1024**2
# How many paths the model is shown; the rest are counted.
LISTED_DEFAULTS = 20
LISTED_OMITTED = 10

PER_FILE = "over the 64 MiB per-file limit"
TOTAL = "left out because the 256 MiB total for one analysis was used up"
COUNT = f"past the {MAX_DEFAULT_FILES}-file limit for automatic inputs"

_MENTION = re.compile(r'(?<!\S)@(?:"([^"]+)"|(\S+))')
_TRAILING = ".,;:!?)]}'"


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
        raise ValueError(f"{path} is no longer available") from exc
    if len(data) > limit:
        raise ValueError(f"{path} is {PER_FILE if limit == MAX_FILE_BYTES else TOTAL}")
    return data, sha256(data).hexdigest()


def mention_for(path: str) -> str | None:
    """Return the ``@`` token that names ``path``, or None if it cannot be named.

    Args:
        path: A file under ``/workspace``.

    Returns:
        ``@name`` for a file directly in the uploads folder, otherwise
        ``@/workspace/...``; quoted when it contains whitespace.
    """
    if not path.startswith("/workspace/") or '"' in path or any(ord(c) < 32 for c in path):
        return None
    parent, _, name = path.rpartition("/")
    token = name if parent == UPLOADS else path
    return f'@"{token}"' if any(c.isspace() for c in token) else f"@{token}"


def _resolve(files, token: str) -> str | None:
    path = token if token.startswith("/") else f"{UPLOADS}/{token}"
    if not path.startswith("/workspace/"):
        return None
    try:
        return path if files.path(path).is_file() else None
    except (ValueError, PermissionError):
        return None


def _mentions(files, message: str) -> list[str]:
    found = []
    for match in _MENTION.finditer(message):
        quoted, bare = match.groups()
        for token in [quoted] if quoted else [bare, bare.rstrip(_TRAILING)]:
            if token and (path := _resolve(files, token)):
                if path not in found:
                    found.append(path)
                break
    return found


@dataclass
class AnalysisPlan:
    """The files one analysis turn may read.

    Attributes:
        named: Files the message names, in order. Each one is required.
        defaults: Eligible uploads that fit the limits, newest first.
        omitted: Uploads left out, by reason.
    """

    named: list[str] = field(default_factory=list)
    defaults: list[str] = field(default_factory=list)
    omitted: dict[str, list[str]] = field(default_factory=dict)

    def inputs(self) -> list[dict]:
        """Return the inputs to stage and to store with the turn."""
        return ([{"path": path, "required": True} for path in self.named]
                + [{"path": path, "required": False} for path in self.defaults])

    def describe(self) -> str:
        """Return what the model is told; its length is bounded."""
        lines = []
        shown = self.named + self.defaults[:LISTED_DEFAULTS]
        if shown:
            line = "Read-only analysis inputs (exact paths): " + json.dumps(shown)
            if (more := len(self.defaults) - LISTED_DEFAULTS) > 0:
                line += f", and {more} more in {UPLOADS}"
            lines.append(line)
        if self.omitted:
            counts = "; ".join(f"{len(paths)} {reason}" for reason, paths in self.omitted.items())
            paths = [path for group in self.omitted.values() for path in group]
            line = f"Not available to analysis ({counts}): " + json.dumps(paths[:LISTED_OMITTED])
            if len(paths) > LISTED_OMITTED:
                line += f", and {len(paths) - LISTED_OMITTED} more"
            lines.append(line + ". The user can name one with @ unless it is over the per-file limit.")
        return "\n".join(lines)


def analysis_inputs(files, message: str) -> AnalysisPlan:
    """Choose this turn's analysis inputs from file sizes; no content is read.

    Args:
        files: The thread's conversation filesystem, held under its guard.
        message: The user's message, whose ``@`` tokens name required files.

    Returns:
        The named files, then the newest eligible uploads that fit.

    Raises:
        ValueError: A named file cannot be analysed; the message says why.
    """
    plan = AnalysisPlan()
    try:
        files.store.check_owner(files.workspace_id, files.tenant_id)
    except FileNotFoundError:
        return plan  # Nothing has been saved in this chat yet.
    total = 0
    for path in _mentions(files, message):
        token = mention_for(path) or path
        if path.lower().endswith(".pdf"):
            if _resolve(files, path + ".md") is None:
                raise ValueError(f"{token} is available to analysis only as its Markdown "
                                 "conversion, which is missing")
            path += ".md"
        if path in plan.named:
            continue
        try:
            selected_path(path)
        except ValueError:
            raise ValueError(f"{token} cannot be used in analysis") from None
        size = files.path(path).stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(f"{token} is {PER_FILE}")
        plan.named.append(path)
        total += size
    if len(plan.named) > MAX_SELECTED_FILES:
        raise ValueError(f"A message can name at most {MAX_SELECTED_FILES} files for analysis")
    if total > MAX_SELECTED_BYTES:
        names = ", ".join(mention_for(path) or path for path in plan.named)
        raise ValueError(f"{names} together exceed the 256 MiB analysis limit")

    uploads = []
    folder = files.path(UPLOADS)
    for item in folder.iterdir() if folder.is_dir() else ():
        path = f"{UPLOADS}/{item.name}"
        if (item.name.lower().endswith(".pdf") or path in plan.named
                or item.is_symlink() or not item.is_file()):
            continue
        try:
            selected_path(path)
        except ValueError:
            continue
        stat = item.stat()
        uploads.append((-stat.st_mtime, path, stat.st_size))
    for _, path, size in sorted(uploads):
        if size > MAX_FILE_BYTES:
            reason = PER_FILE
        elif len(plan.defaults) >= MAX_DEFAULT_FILES:
            reason = COUNT
        elif total + size > MAX_SELECTED_BYTES:
            reason = TOTAL
        else:
            plan.defaults.append(path)
            total += size
            continue
        plan.omitted.setdefault(reason, []).append(path)
    return plan


def stored_inputs(grants) -> list[dict]:
    """Return the inputs a turn stored, including older revision grants.

    Args:
        grants: A turn's ``analysis_files``: a list of inputs, or, before
            uploads were available automatically, ``{path: revision}`` for
            files the user chose, which still have to match.

    Returns:
        Inputs with ``path``, ``required`` and an optional ``revision``.
    """
    if isinstance(grants, dict):
        return [{"path": path, "required": True, "revision": revision}
                for path, revision in grants.items()]
    return list(grants or ())
