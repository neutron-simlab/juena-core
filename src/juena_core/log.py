"""Consistent, import-safe logging configuration for :mod:`juena_core`.

Every line ends with the request and user it belongs to (``[req=… user=…]``)
and passes through :func:`redact` before it is written. Tracebacks keep the
exception classes and frame locations but, unless enabled, not the exception
messages. Redaction is a second line of defence: code must still not log
secrets or user content in the first place. Upstream error text in particular
is logged only as the fields :func:`safe_error_fields` allows.

An application calls :func:`configure_logging` once at startup. From then on
it owns the console: earlier console handlers are replaced or brought under
the same format and level policy.
"""

from __future__ import annotations

import contextvars
import logging
import re
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any

__all__ = [
    "LOG_FORMAT",
    "LOG_DATE_FORMAT",
    "SECURITY_LOGGER",
    "LogContext",
    "RedactingFormatter",
    "bind_log_context",
    "configure_logging",
    "current_request_id",
    "get_logger",
    "log_model_failure",
    "redact",
    "safe_error_fields",
    "security_event",
    "set_log_user",
    "setup_logger",
    "silence",
]

#: The line before redaction. :class:`RedactingFormatter` appends
#: ``[req=… user=…]`` after redacting, so no message can consume or forge it.
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

#: Logins, first sign-ins and credential changes. Kept at INFO whatever
#: ``LOG_LEVEL`` says, so an administrator can always find them.
SECURITY_LOGGER = "juena.security"

#: Loggers that follow ``LOG_LEVEL``. Everything else, mostly third-party
#: libraries, is written only from WARNING up, or ``LOG_LEVEL`` if higher.
_APP_LOGGERS = ("juena", "juena_core", "uvicorn")
_LIBRARY_LEVEL = logging.WARNING

#: Set by :func:`configure_logging`.
_configured_level: int | None = None
_exception_messages = False

#: Logger namespaces :func:`silence` discards.
_silenced: set[str] = set()


def _get_log_level(level: int | str | None = None) -> int:
    """Convert a level to its logging constant.

    ``None`` means the level :func:`configure_logging` installed, else core's
    configured ``LOG_LEVEL``, read only when this function is called. Before
    an application configures core, logging safely defaults to ``INFO``.
    """

    if level is None:
        if _configured_level is not None:
            return _configured_level

        from juena_core.config import settings

        try:
            level = settings().LOG_LEVEL
        except RuntimeError:
            level = "INFO"

    if isinstance(level, int):
        return level

    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    return level_map.get(level.upper(), logging.INFO)


# ---------------------------------------------------------------------------
# Request context
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LogContext:
    """What every log line written during one request or job names.

    Mutable on purpose: the request starts before anyone knows who is calling,
    and the identity dependency fills in ``user_id`` on this same object, so
    work the request spawns sees it too.
    """

    request_id: str = "-"
    user_id: str = "-"


_log_context: contextvars.ContextVar[LogContext | None] = contextvars.ContextVar(
    "juena_log_context", default=None
)


@contextmanager
def bind_log_context(*, request_id: str = "-", user_id: str = "-") -> Iterator[LogContext]:
    """Name the request and user for every line logged inside the block.

    Used by the request middleware and by background jobs. The previous
    context is restored on exit, even when the block raises.

    Args:
        request_id: The request or job id.
        user_id: The user, if already known.

    Yields:
        The bound context.
    """

    context = LogContext(request_id=request_id, user_id=user_id)
    token = _log_context.set(context)
    try:
        yield context
    finally:
        _log_context.reset(token)


def current_request_id() -> str | None:
    """Return the id of the request or job being handled.

    Lets a tracer record the id an administrator sees in the logs.

    Returns:
        The id, or None outside a request or job.
    """

    context = _log_context.get()
    if context is None or context.request_id == "-":
        return None
    return context.request_id


def set_log_user(user_id: object) -> None:
    """Record the authenticated user on the current request's context.

    Does nothing outside a bound context, so it never leaks into another
    request's lines.

    Args:
        user_id: The user's id.
    """

    context = _log_context.get()
    if context is not None:
        context.user_id = str(user_id)


class _ContextFilter(logging.Filter):
    """Copy the current request and user onto each record."""

    def filter(self, record: logging.LogRecord) -> bool:
        context = _log_context.get()
        record.request_id = context.request_id if context else "-"
        record.user_id = context.user_id if context else "-"
        return True


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

REDACTED = "[REDACTED]"

_SAML_DOCUMENT = re.compile(
    r"<(?:[\w-]+:)?(Response|Assertion|EncryptedAssertion|AuthnRequest|LogoutRequest|LogoutResponse)\b"
    r".*?</(?:[\w-]+:)?\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_SAML_FRAGMENT = re.compile(
    r"<(?:[\w-]+:)?(NameID|SignatureValue|DigestValue|X509Certificate|AttributeValue|CipherValue)\b"
    r".*?</(?:[\w-]+:)?\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
# A truncated document has no closing tag: drop everything after it opens.
_SAML_UNCLOSED = re.compile(
    r"<(?:[\w-]+:)?(?:Response|Assertion|EncryptedAssertion|AuthnRequest|LogoutRequest|LogoutResponse)\b.*",
    re.IGNORECASE | re.DOTALL,
)
# A whole quoted string, honouring backslash escapes, on one line.
_QUOTED = r""""(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'"""
# The key's own closing quote, if any, then the separator.
_SEPARATOR = r"""(["']?\s*[=:]\s*)"""
# A cookie header holds several cookies: the whole value goes, quoted or not.
_COOKIE_HEADER = re.compile(
    r"\b(Set-Cookie|Cookie)" + _SEPARATOR + "(" + _QUOTED + r"|[^\r\n]*)",
    re.IGNORECASE,
)
_AUTH_SCHEME = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)
_URL_CREDENTIALS = re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@", re.IGNORECASE)
_SECRET_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")
_SENSITIVE_FIELD = re.compile(
    r"\b(SAMLRequest|SAMLResponse|RelayState|SigAlg|Signature|"
    r"[\w-]*(?:token|secret|passw(?:or)?d|api[_-]?key|apikey|session|cookie|authorization)[\w-]*)"
    + _SEPARATOR
    + "("
    + _QUOTED
    + r"""|[^\s"'&,;)}\]]+)""",
    re.IGNORECASE,
)


def _masked_value(match: re.Match[str]) -> str:
    """Keep the key, separator and any quotes; replace the whole value."""

    value = match[3]
    quote = value[0] if value[:1] in {'"', "'"} else ""
    return f"{match[1]}{match[2]}{quote}{REDACTED}{quote}"


def redact(text: str) -> str:
    """Mask credentials and SAML payloads in text about to be logged.

    Covers SAML documents and their sensitive elements, whole cookie headers,
    ``Bearer``/``Basic`` credentials, ``sk-`` style keys, credentials in URLs
    and the whole value of token/secret/password/key/session fields in query
    strings, JSON and reprs, quoted values included. It cannot recognise
    personal data in prose.

    Args:
        text: Log text, traceback included.

    Returns:
        The text with those values replaced by ``[REDACTED]``.
    """

    text = _SAML_DOCUMENT.sub(f"{REDACTED} SAML", text)
    text = _SAML_FRAGMENT.sub(f"{REDACTED} SAML", text)
    text = _SAML_UNCLOSED.sub(f"{REDACTED} SAML", text)
    text = _COOKIE_HEADER.sub(_masked_value, text)
    text = _AUTH_SCHEME.sub(lambda m: f"{m[1]} {REDACTED}", text)
    text = _URL_CREDENTIALS.sub(lambda m: f"{m[1]}{REDACTED}@", text)
    text = _SECRET_KEY.sub(f"sk-{REDACTED}", text)
    text = _SENSITIVE_FIELD.sub(_masked_value, text)
    return text


def _type_name(cls: type[BaseException]) -> str:
    module = cls.__module__
    return cls.__qualname__ if module in {"builtins", "__main__"} else f"{module}.{cls.__qualname__}"


def _traceback_without_messages(exc: BaseException) -> str:
    """Render an exception chain as classes and frames, with no messages.

    Exception text can carry a prompt, a file's contents or a key, at any
    level of the chain, so every cause and context loses its message and its
    notes. The frames are source locations and source lines.
    """

    lines: list[str] = []
    seen: set[int] = set()

    def emit(current: BaseException) -> None:
        seen.add(id(current))
        cause, context = current.__cause__, current.__context__
        if cause is not None and id(cause) not in seen:
            emit(cause)
            lines.append("\nThe above exception was the direct cause of the following exception:\n\n")
        elif (
            context is not None
            and not current.__suppress_context__
            and id(context) not in seen
        ):
            emit(context)
            lines.append("\nDuring handling of the above exception, another exception occurred:\n\n")
        if current.__traceback__ is not None:
            lines.append("Traceback (most recent call last):\n")
            lines.extend(traceback.StackSummary.extract(traceback.walk_tb(current.__traceback__)).format())
        lines.append(f"{_type_name(type(current))} (message withheld)\n")
        if isinstance(current, BaseExceptionGroup):
            for number, member in enumerate(current.exceptions, start=1):
                if id(member) not in seen:
                    lines.append(f"\n+---------------- {number} ----------------\n")
                    emit(member)

    emit(exc)
    return "".join(lines).rstrip("\n")


class RedactingFormatter(logging.Formatter):
    """The shared format: redacted text, then ``[req=… user=…]``.

    Redacting the final text, not ``record.msg``, also covers arguments,
    tracebacks and stack information. The suffix is appended afterwards, so a
    message cannot consume or forge it. Line breaks inside the message are
    escaped: the journal stores each line as its own entry, so a request path
    or file name containing one could otherwise forge a line. A traceback is
    always rendered here, never taken from another handler's cache.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:
        original = record.message
        record.message = original.replace("\r", "\\r").replace("\n", "\\n")
        try:
            return super().formatMessage(record)
        finally:
            record.message = original

    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None] | tuple[None, None, None],
    ) -> str:
        if not _exception_messages and ei[1] is not None:
            return _traceback_without_messages(ei[1])
        return super().formatException(ei)  # type: ignore[arg-type]

    def format(self, record: logging.LogRecord) -> str:
        cached = record.exc_text
        record.exc_text = None
        try:
            text = redact(super().format(record))
        finally:
            record.exc_text = cached
        request_id = getattr(record, "request_id", "-")
        user_id = getattr(record, "user_id", "-")
        first, newline, rest = text.partition("\n")
        return f"{first} [req={request_id} user={user_id}]{newline}{rest}"


def _in_namespace(name: str, namespace: str) -> bool:
    return name == namespace or name.startswith(f"{namespace}.")


def _is_app_logger(name: str) -> bool:
    return any(_in_namespace(name, root) for root in _APP_LOGGERS)


class _LevelPolicy(logging.Filter):
    """Enforce the level policy where a record is written.

    A propagated record reaches an ancestor's handlers without passing the
    ancestor's level, so a library logger set to INFO would otherwise write
    INFO through the root handler.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        level = _get_log_level()
        if _is_app_logger(record.name):
            return record.levelno >= level
        return record.levelno >= max(level, _LIBRARY_LEVEL)


class _SilencedFilter(logging.Filter):
    """Drop records from a namespace :func:`silence` named.

    On every handler core manages, so a child logger that writes through its
    own handler instead of propagating is silenced too.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not any(_in_namespace(record.name, name) for name in _silenced)


def _owned(handler: logging.Handler) -> bool:
    return isinstance(handler.formatter, RedactingFormatter)


def _adopt(handler: logging.Handler) -> None:
    """Bring a handler under the shared format, context and level policy."""

    handler.setFormatter(RedactingFormatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    for kind in (_SilencedFilter, _ContextFilter, _LevelPolicy):
        if not any(isinstance(item, kind) for item in handler.filters):
            handler.addFilter(kind())


def _make_handler(level: int = logging.NOTSET) -> logging.StreamHandler:
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(RedactingFormatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    handler.addFilter(_SilencedFilter())
    handler.addFilter(_ContextFilter())
    return handler


def _reaches_root(logger: logging.Logger) -> bool:
    current: logging.Logger | None = logger
    while current is not None:
        if not current.propagate:
            return False
        current = current.parent
    return True


def _writes_to_console(handler: logging.Handler) -> bool:
    stream = getattr(handler, "stream", None)
    return isinstance(handler, logging.StreamHandler) and stream in {
        sys.stderr,
        sys.stdout,
        sys.__stderr__,
        sys.__stdout__,
    }


# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------


def setup_logger(logger: logging.Logger, level: int | str | None = None) -> None:
    """Configure *logger* once with the shared format and requested level.

    A logger that already has a handler is left alone. A logger set up
    without an explicit level follows ``LOG_LEVEL``, including a later
    :func:`configure_logging`. :data:`SECURITY_LOGGER` is always ``INFO``,
    whoever sets it up first.

    Args:
        logger: The logger to configure.
        level: Level name or number; ``None`` means the configured
            ``LOG_LEVEL``, or ``INFO`` before core is configured.
    """

    if logger.handlers:
        return
    if logger.name == SECURITY_LOGGER:
        level = logging.INFO

    resolved_level = _get_log_level(level)
    logger.addHandler(_make_handler(resolved_level))
    logger.setLevel(resolved_level)
    logger.propagate = False
    logger._juena_follows_log_level = level is None  # type: ignore[attr-defined]


def get_logger(name: str, level: int | str | None = None) -> logging.Logger:
    """Return a consistently configured logger named *name*.

    Args:
        name: Logger name, usually ``__name__``.
        level: Level name or number; ``None`` means the configured
            ``LOG_LEVEL``.

    Returns:
        The named logger, configured on first use.
    """

    logger = logging.getLogger(name)
    setup_logger(logger, level)
    return logger


class _HealthCheckFilter(logging.Filter):
    """Drop uvicorn's access line for a successful ``/health`` request.

    The container health check calls it every 30 seconds; a failed check is
    still logged.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) != 5:
            return True
        path, status = str(args[2]), args[4]
        is_health = path == "/health" or path.startswith("/health?")
        return not (is_health and isinstance(status, int) and status < 400)


def configure_logging(level: int | str | None = None, *, exception_messages: bool = False) -> None:
    """Take over the process's console logging with the shared policy.

    Call once at application startup, after importing the modules whose
    loggers already exist; calling again re-applies the policy.

    - One root handler writes everything that reaches the root. Console
      handlers installed earlier on the root, for example by
      ``logging.basicConfig``, are removed so nothing is written twice or
      unredacted.
    - Console handlers that libraries attached to their own loggers are
      removed when their records also reach the root handler, and otherwise
      get the shared format and level policy.
    - Core's and the application's loggers (``juena``, ``juena_core``,
      ``uvicorn``) write from ``level`` up, including core loggers created
      before this call; every other logger writes from WARNING, or ``level``
      if higher, whatever level it sets itself.
    - Successful ``/health`` access lines are dropped.

    Args:
        level: The application's ``LOG_LEVEL``; ``None`` reads core's setting.
        exception_messages: Keep exception messages in tracebacks, redacted.
            Off by default: in production only exception classes and frame
            locations are written.
    """

    global _configured_level, _exception_messages
    _configured_level = None
    resolved_level = _get_log_level(level)
    _configured_level = resolved_level
    _exception_messages = exception_messages

    root = logging.getLogger()
    for handler in list(root.handlers):
        if not _owned(handler) and _writes_to_console(handler):
            root.removeHandler(handler)
    ours = [handler for handler in root.handlers if getattr(handler, "_juena_root", False)]
    if not ours:
        handler = _make_handler()
        handler._juena_root = True  # type: ignore[attr-defined]
        root.addHandler(handler)
        ours = [handler]
    for handler in ours:
        if not any(isinstance(item, _LevelPolicy) for item in handler.filters):
            handler.addFilter(_LevelPolicy())
    root.setLevel(max(resolved_level, _LIBRARY_LEVEL))

    for name in _APP_LOGGERS:
        logging.getLogger(name).setLevel(resolved_level)
    for logger in list(logging.root.manager.loggerDict.values()):
        if not isinstance(logger, logging.Logger):
            continue
        if getattr(logger, "_juena_follows_log_level", False):
            logger.setLevel(resolved_level)
            for handler in logger.handlers:
                if _owned(handler):
                    handler.setLevel(resolved_level)
        for handler in list(logger.handlers):
            if _owned(handler) or not _writes_to_console(handler):
                continue
            if _reaches_root(logger):
                logger.removeHandler(handler)
            else:
                _adopt(handler)

    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, _HealthCheckFilter) for item in access.filters):
        access.addFilter(_HealthCheckFilter())


def silence(*names: str) -> None:
    """Discard everything the named loggers and their children write.

    For libraries that log payloads at any level, such as a SAML library that
    logs assertions when verification fails. The application logs its own
    fixed reason codes instead.

    Every handler core manages also drops these namespaces, so a child logger
    with its own console handler is silent as well, provided it existed when
    :func:`configure_logging` brought that handler under management.

    Args:
        names: Logger names.
    """

    _silenced.update(names)
    for name in names:
        logger = logging.getLogger(name)
        logger.handlers = [logging.NullHandler()]
        logger.propagate = False


# ---------------------------------------------------------------------------
# Events with fixed shapes
# ---------------------------------------------------------------------------

_EVENT_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")
_UNSAFE_VALUE_CHARS = re.compile(r"[^A-Za-z0-9._@:+/-]+")
_MAX_FIELD_LENGTH = 128


def _field_value(value: object) -> str:
    """Render one event field so it cannot break or forge a log line."""

    text = _UNSAFE_VALUE_CHARS.sub("_", str(value))
    return text[:_MAX_FIELD_LENGTH] or "-"


def security_event(event: str, *, level: int = logging.INFO, **fields: object) -> None:
    """Log one security event as ``event key=value ...`` on ``juena.security``.

    Values are reduced to a safe character set and truncated, so a crafted
    email address or name cannot add a line or a field of its own.

    Args:
        event: A stable dotted name, such as ``login.success``.
        level: The level to log at.
        fields: The event's fields.

    Raises:
        ValueError: The event name is not a dotted lower-case name.
    """

    if not _EVENT_NAME.fullmatch(event):
        raise ValueError(f"not a dotted event name: {event!r}")
    detail = " ".join(f"{key}={_field_value(value)}" for key, value in fields.items())
    get_logger(SECURITY_LOGGER, logging.INFO).log(level, "%s %s", event, detail)


def safe_error_fields(exc: BaseException) -> dict[str, Any]:
    """Describe an upstream error without its text.

    Provider error messages can carry a prompt, a request body or a key, so
    only the exception class and an HTTP error status are kept.

    Args:
        exc: The exception.

    Returns:
        ``error_class`` and ``status`` (an HTTP error status, or ``"-"``).
    """

    status = getattr(exc, "status_code", None)
    if not (isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599):
        status = "-"
    return {"error_class": type(exc).__name__, "status": status}


def log_model_failure(logger: logging.Logger, operation: str, exc: BaseException) -> None:
    """Log a model call the application turned into a user-facing message.

    The one shape every such failure has, so ``model.call_failed`` finds them
    all. The request and user come from the log context.

    Args:
        logger: The caller's logger.
        operation: What was running, such as ``stream``, ``resume`` or ``research``.
        exc: The provider's exception. Only :func:`safe_error_fields` is logged.
    """

    fields = safe_error_fields(exc)
    logger.warning(
        "model.call_failed operation=%s error_class=%s status=%s",
        _field_value(operation),
        fields["error_class"],
        fields["status"],
    )
