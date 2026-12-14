"""Consistent, import-safe logging configuration for :mod:`juena_core`.

Every line names the request and user it belongs to (``[req=… user=…]``), and
passes through :func:`redact` before it is written. Redaction is a second line
of defence: code must still not log secrets or user content in the first
place. Upstream error text in particular is logged only as the fields
:func:`safe_error_fields` allows.
"""

from __future__ import annotations

import contextvars
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LOG_FORMAT",
    "LOG_DATE_FORMAT",
    "SECURITY_LOGGER",
    "LogContext",
    "RedactingFormatter",
    "bind_log_context",
    "configure_logging",
    "get_logger",
    "log_model_failure",
    "redact",
    "safe_error_fields",
    "security_event",
    "set_log_user",
    "setup_logger",
    "silence",
]

LOG_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s "
    "[req=%(request_id)s user=%(user_id)s]"
)
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

#: Logins, first sign-ins and credential changes. Kept at INFO whatever
#: ``LOG_LEVEL`` says, so an administrator can always find them.
SECURITY_LOGGER = "juena.security"

#: Loggers that follow ``LOG_LEVEL``. Everything else, mostly third-party
#: libraries, logs only warnings and errors through the root handler.
_APP_LOGGERS = ("juena", "juena_core", "uvicorn")


def _get_log_level(level: int | str | None = None) -> int:
    """Convert a level to its logging constant.

    Configuration is read only when this function is called. Before an
    application configures core, logging safely defaults to ``INFO``.
    """

    if level is None:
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
_COOKIE_HEADER = re.compile(r"\b(Set-Cookie|Cookie)(\s*[:=]\s*)[^\r\n]*", re.IGNORECASE)
_AUTH_SCHEME = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)
_URL_CREDENTIALS = re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@", re.IGNORECASE)
_SECRET_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")
_SENSITIVE_FIELD = re.compile(
    r"\b(SAMLRequest|SAMLResponse|RelayState|SigAlg|Signature|"
    r"[\w-]*(?:token|secret|passw(?:or)?d|api[_-]?key|apikey|session|cookie|authorization)[\w-]*)"
    r"([\"']?\s*[=:]\s*[\"']?)([^\s\"'&,;)}\]]+)",
    re.IGNORECASE,
)

REDACTED = "[REDACTED]"


def redact(text: str) -> str:
    """Mask credentials and SAML payloads in text about to be logged.

    Covers SAML documents and their sensitive elements, cookie headers,
    ``Bearer``/``Basic`` credentials, ``sk-`` style keys, credentials in URLs
    and the values of token/secret/password/key/session fields in query
    strings, JSON and reprs. It cannot recognise personal data in prose.

    Args:
        text: A formatted log line, traceback included.

    Returns:
        The text with those values replaced by ``[REDACTED]``.
    """

    text = _SAML_DOCUMENT.sub(f"{REDACTED} SAML", text)
    text = _SAML_FRAGMENT.sub(f"{REDACTED} SAML", text)
    text = _SAML_UNCLOSED.sub(f"{REDACTED} SAML", text)
    text = _COOKIE_HEADER.sub(lambda m: f"{m[1]}{m[2]}{REDACTED}", text)
    text = _AUTH_SCHEME.sub(lambda m: f"{m[1]} {REDACTED}", text)
    text = _URL_CREDENTIALS.sub(lambda m: f"{m[1]}{REDACTED}@", text)
    text = _SECRET_KEY.sub(f"sk-{REDACTED}", text)
    text = _SENSITIVE_FIELD.sub(lambda m: f"{m[1]}{m[2]}{REDACTED}", text)
    return text


class RedactingFormatter(logging.Formatter):
    """The shared format, with :func:`redact` applied to the whole record.

    Redacting the final text, not ``record.msg``, also covers arguments,
    tracebacks and stack information.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def _make_handler(level: int = logging.NOTSET) -> logging.Handler:
    handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(RedactingFormatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    handler.addFilter(_ContextFilter())
    return handler


# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------


def setup_logger(logger: logging.Logger, level: int | str | None = None) -> None:
    """Configure *logger* once with the shared format and requested level.

    A logger that already has a handler is left alone.

    Args:
        logger: The logger to configure.
        level: Level name or number; ``None`` means the configured
            ``LOG_LEVEL``, or ``INFO`` before core is configured.
    """

    if logger.handlers:
        return

    resolved_level = _get_log_level(level)
    logger.addHandler(_make_handler(resolved_level))
    logger.setLevel(resolved_level)
    logger.propagate = False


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


def configure_logging(level: int | str | None = None) -> None:
    """Route every logger in the process through the shared, redacting format.

    Call once at application startup. Loggers made with :func:`get_logger`
    keep their own handler. The rest, including the standard ``logging``
    loggers in core and every library, reach one root handler: core's and the
    application's at ``level``, libraries at WARNING and above. Repeated calls
    add nothing.

    Args:
        level: The application's ``LOG_LEVEL``; ``None`` reads core's setting.
    """

    resolved_level = _get_log_level(level)
    root = logging.getLogger()
    if not any(getattr(handler, "_juena_root", False) for handler in root.handlers):
        handler = _make_handler()
        handler._juena_root = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(logging.WARNING)
    for name in _APP_LOGGERS:
        logging.getLogger(name).setLevel(resolved_level)

    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, _HealthCheckFilter) for item in access.filters):
        access.addFilter(_HealthCheckFilter())


def silence(*names: str) -> None:
    """Discard everything the named loggers and their children write.

    For libraries that log payloads at any level, such as a SAML library that
    logs assertions when verification fails. The application logs its own
    fixed reason codes instead.

    Args:
        names: Logger names.
    """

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
