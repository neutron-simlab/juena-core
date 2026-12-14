"""What the logs actually say: final formatted lines, not log records.

A record is not what reaches the journal: the formatter, and its redaction,
runs after. ``caplog`` checks records with pytest's own format, so each test
here points core's real handler at a buffer and reads what an administrator
would read.
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI, Request
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from juena_core import log as log_module
from juena_core.artifacts import ArtifactStore, set_artifact_store_for_tests
from juena_core.log import (
    SECURITY_LOGGER,
    RedactingFormatter,
    bind_log_context,
    configure_logging,
    get_logger,
    log_model_failure,
    safe_error_fields,
    security_event,
    set_log_user,
    silence,
)
from juena_core.server.api import endpoints
from juena_core.server.database.connection import get_db_session
from juena_core.server.service import RequestLogContext
from test_steering import ScriptedModel

NAME = "Ada Lovelace"
PROMPT = "unpublished beamtime plan"
KEY = "sk-SENTINELKEY0123456789"


@contextmanager
def written_by(*loggers: logging.Logger) -> Iterator[io.StringIO]:
    """Capture what these loggers' own handlers write, fully formatted.

    Only core's handlers, recognised by their formatter: pytest attaches its
    capture handlers to every non-propagating logger as well, and those
    write unredacted records in pytest's format.
    """

    buffer = io.StringIO()
    previous: list[tuple[logging.StreamHandler, object]] = []
    for logger in loggers:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and isinstance(
                handler.formatter, RedactingFormatter
            ):
                previous.append((handler, handler.setStream(buffer)))
    try:
        yield buffer
    finally:
        for handler, stream in previous:
            if stream is not None:
                handler.setStream(stream)


def fresh_logger(level: str = "DEBUG") -> logging.Logger:
    return get_logger(f"juena_core.tests.{uuid4().hex}", level)


@pytest.fixture
def root_logging():
    """Undo ``configure_logging``'s process-wide changes after the test."""

    root = logging.getLogger()
    names = ("juena", "juena_core", "uvicorn", "uvicorn.access")
    saved = (
        list(root.handlers),
        root.level,
        {name: logging.getLogger(name).level for name in names},
        list(logging.getLogger("uvicorn.access").filters),
    )
    yield
    handlers, level, levels, access_filters = saved
    root.handlers = handlers
    root.setLevel(level)
    for name, value in levels.items():
        logging.getLogger(name).setLevel(value)
    logging.getLogger("uvicorn.access").filters = access_filters


def root_handler() -> logging.Handler:
    return next(h for h in logging.getLogger().handlers if getattr(h, "_juena_root", False))


# ---------------------------------------------------------------------------
# Redaction is the second layer: it must hold on the final text.
# ---------------------------------------------------------------------------


def test_secrets_are_absent_from_formatted_messages_and_tracebacks() -> None:
    logger = fresh_logger()
    saml = (
        '<samlp:Response ID="r1"><saml:Assertion><saml:NameID>SENTINEL-NAMEID</saml:NameID>'
        "<ds:SignatureValue>SENTINELSIG</ds:SignatureValue></saml:Assertion></samlp:Response>"
    )

    with written_by(logger) as output:
        try:
            raise RuntimeError(
                f"upstream said Authorization: Bearer SENTINELBEARER123 and api_key='{KEY}'"
            )
        except RuntimeError:
            logger.exception(
                "callback failed /auth/sls?SAMLRequest=SENTINELSAML&RelayState=SENTINELRELAY with %s",
                saml,
            )
        logger.error("headers Cookie: juena_session=SENTINELCOOKIE; other=SENTINELOTHER")
        logger.error('payload {"password": "SENTINELPASSWORD", "token": "SENTINELTOKEN"}')
        logger.error("clone https://user:SENTINELURLPASS@example.org/repo.git")
        logger.error("partial <saml:Assertion><saml:Subject>SENTINELTRUNCATED")

    text = output.getvalue()
    for sentinel in (
        "SENTINELBEARER123",
        KEY,
        "SENTINELKEY",
        "SENTINELSAML",
        "SENTINELRELAY",
        "SENTINEL-NAMEID",
        "SENTINELSIG",
        "SENTINELCOOKIE",
        "SENTINELOTHER",
        "SENTINELPASSWORD",
        "SENTINELTOKEN",
        "SENTINELURLPASS",
        "SENTINELTRUNCATED",
    ):
        assert sentinel not in text
    assert "Traceback (most recent call last)" in text
    assert "RuntimeError" in text
    assert "[REDACTED]" in text


# ---------------------------------------------------------------------------
# Provider failures: diagnosable from the safe fields alone (PR 1 gate).
# ---------------------------------------------------------------------------


class ProviderError(Exception):
    """Shaped like ``openai.APIStatusError``: a message and an HTTP status."""

    def __init__(self, message: str, status_code: object) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, 429), (503, 503), (200, "-"), (True, "-"), ("429", "-"), (None, "-")],
)
def test_only_an_http_error_status_is_kept(status: object, expected: object) -> None:
    fields = safe_error_fields(ProviderError(f"{NAME} {KEY}", status))

    assert fields == {"error_class": "ProviderError", "status": expected}


def test_a_model_failure_line_names_request_and_user_but_not_the_upstream_text() -> None:
    logger = fresh_logger()

    with written_by(logger) as output, bind_log_context(request_id="req-1", user_id="user-1"):
        log_model_failure(logger, "stream", ProviderError(f"{NAME}: {PROMPT} {KEY}", 429))

    line = output.getvalue()
    assert "WARNING - model.call_failed operation=stream error_class=ProviderError status=429" in line
    assert line.rstrip().endswith("[req=req-1 user=user-1]")
    for sentinel in (NAME, PROMPT, KEY):
        assert sentinel not in line


class FailingModel(ScriptedModel):
    """A chat model whose provider refuses every call, after a short delay."""

    async def _agenerate(self, *args, **kwargs):
        await asyncio.sleep(0.01)
        raise ProviderError(f"Rate limit for {NAME}; prompt '{PROMPT}'; key {KEY}", 429)

    def _generate(self, *args, **kwargs):
        raise ProviderError(f"Rate limit for {NAME}; prompt '{PROMPT}'; key {KEY}", 429)

    async def _astream(self, *args, **kwargs):
        await asyncio.sleep(0.01)
        raise ProviderError(f"Rate limit for {NAME}; prompt '{PROMPT}'; key {KEY}", 429)
        yield  # pragma: no cover - makes this an async generator

    def _stream(self, *args, **kwargs):
        raise ProviderError(f"Rate limit for {NAME}; prompt '{PROMPT}'; key {KEY}", 429)
        yield  # pragma: no cover


@pytest.mark.asyncio
async def test_concurrent_failing_streams_each_log_their_own_request_and_user(
    configured, monkeypatch, tmp_path
) -> None:
    """The gate for PR 1, through the real stream endpoint and middleware.

    Eight users stream at once; each provider call fails with a message that
    carries a name, a prompt and a key. Each user must get the mapped message,
    and the log must hold one ``model.call_failed`` line per request, naming
    that request's own id and user, with none of the upstream text.
    """

    graph = create_agent(FailingModel(responses=[]), tools=[], checkpointer=InMemorySaver())

    async def get_agent(*args, **kwargs):
        return graph

    async def ensure(session, user_id, thread_id, agent_id, **kwargs):
        return SimpleNamespace(thread_id=thread_id, updated_at=None)

    async def prepare(*args, **kwargs):
        return None

    class Session:
        async def commit(self):
            pass

    async def session():
        yield Session()

    async def principal(request: Request):
        user = UUID(request.headers["x-user"])
        set_log_user(user)
        return SimpleNamespace(id=user)

    def invocation_error(exc: Exception) -> str | None:
        return "Blablador is rate limiting your requests." if isinstance(exc, ProviderError) else None

    monkeypatch.setattr(endpoints, "get_agent", get_agent)
    monkeypatch.setattr(endpoints, "ensure_owned_chat", ensure)
    monkeypatch.setattr(endpoints, "prepare_code_chat_turn_inputs", prepare)
    set_artifact_store_for_tests(ArtifactStore(tmp_path / "artifacts", tmp_path / "audit.jsonl"))
    app = FastAPI()
    app.dependency_overrides[get_db_session] = session
    app.include_router(endpoints.build_api_router(principal, invocation_error=invocation_error))
    app.add_middleware(RequestLogContext)

    users = [uuid4() for _ in range(8)]
    try:
        with written_by(endpoints.logger) as output:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://fixture"
            ) as client:
                responses = await asyncio.gather(
                    *(
                        client.post(
                            "/juena/stream",
                            headers={"x-user": str(user)},
                            json={"thread_id": f"thread-{index}", "message": "hello"},
                        )
                        for index, user in enumerate(users)
                    )
                )
    finally:
        set_artifact_store_for_tests(None)

    expected = {
        response.headers["x-request-id"]: str(user)
        for response, user in zip(responses, users, strict=True)
    }
    assert len(expected) == len(users), "every request needs its own id"
    for response in responses:
        assert "Blablador is rate limiting your requests." in response.text

    lines = [line for line in output.getvalue().splitlines() if "model.call_failed" in line]
    logged = {}
    for line in lines:
        assert "operation=stream error_class=ProviderError status=429" in line
        context = line[line.rindex("[req=") :]
        request_id = context.removeprefix("[req=").split(" ")[0]
        logged[request_id] = context.split("user=")[1].rstrip("]")
    assert logged == expected
    text = output.getvalue()
    for sentinel in (NAME, PROMPT, KEY):
        assert sentinel not in text
    assert log_module._log_context.get() is None


# ---------------------------------------------------------------------------
# Request context: bound per request, reset however the request ends.
# ---------------------------------------------------------------------------


def _http_scope() -> dict:
    return {"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""}


async def _receive() -> dict:
    return {"type": "http.request", "body": b"", "more_body": False}


@pytest.mark.asyncio
async def test_a_streamed_response_carries_one_id_in_its_header_and_every_line() -> None:
    logger = fresh_logger()
    sent: list[dict] = []

    async def app(scope, receive, send):
        set_log_user("user-1")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        for chunk in (b"one", b"two"):
            logger.info("sent chunk")
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(message):
        sent.append(message)

    with written_by(logger) as output:
        await RequestLogContext(app)(_http_scope(), _receive, send)

    headers = dict(sent[0]["headers"])
    request_id = headers[b"x-request-id"].decode()
    lines = output.getvalue().splitlines()
    assert len(lines) == 2
    assert all(line.endswith(f"[req={request_id} user=user-1]") for line in lines)
    assert log_module._log_context.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [RuntimeError("boom"), asyncio.CancelledError()])
async def test_the_context_is_reset_when_a_request_fails_or_is_cancelled(ending) -> None:
    logger = fresh_logger()

    async def app(scope, receive, send):
        set_log_user("user-1")
        logger.info("before the end")
        raise ending

    async def send(message):
        pass

    with written_by(logger) as output:
        with pytest.raises(type(ending)):
            await RequestLogContext(app)(_http_scope(), _receive, send)
        logger.info("after the request")

    before, after = output.getvalue().splitlines()
    assert "user=user-1]" in before and "[req=-" not in before
    assert after.endswith("[req=- user=-]")


@pytest.mark.asyncio
async def test_background_jobs_keep_their_own_context() -> None:
    logger = fresh_logger()
    release = asyncio.Event()

    async def job(number: int) -> None:
        with bind_log_context(request_id=f"research:{number}", user_id=f"user-{number}"):
            await release.wait()
            logger.info("job finished")

    with written_by(logger) as output:
        tasks = [asyncio.create_task(job(number)) for number in range(3)]
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(*tasks)
        logger.info("outside any job")

    lines = output.getvalue().splitlines()
    assert sorted(line[line.rindex("[") :] for line in lines[:3]) == [
        f"[req=research:{number} user=user-{number}]" for number in range(3)
    ]
    assert lines[3].endswith("[req=- user=-]")


def test_setting_a_user_outside_a_request_changes_nothing() -> None:
    logger = fresh_logger()

    with written_by(logger) as output:
        set_log_user("stray")
        logger.info("no request")

    assert output.getvalue().rstrip().endswith("[req=- user=-]")


# ---------------------------------------------------------------------------
# Security events
# ---------------------------------------------------------------------------


def test_a_crafted_value_cannot_add_a_line_or_a_field() -> None:
    security_logger = get_logger(SECURITY_LOGGER)

    with written_by(security_logger) as output:
        security_event(
            "login.failed",
            reason="wrong_browser",
            email="a@example.org\n2026-01-01 00:00:00 - juena.security - INFO - login.success user_id=evil",
        )

    text = output.getvalue()
    assert text.count("\n") == 1
    assert "INFO - login.failed reason=wrong_browser email=a@example.org_" in text
    assert " user_id=evil" not in text


def test_security_events_need_a_stable_dotted_name() -> None:
    with pytest.raises(ValueError):
        security_event("Login failed for someone")


def test_security_events_stay_visible_at_warning_level(root_logging) -> None:
    configure_logging("WARNING")
    security_logger = get_logger(SECURITY_LOGGER)

    with written_by(security_logger) as output:
        security_event("login.success", user_id="user-1")

    assert "INFO - login.success user_id=user-1" in output.getvalue()


# ---------------------------------------------------------------------------
# Process-wide configuration
# ---------------------------------------------------------------------------


def test_configured_root_logging_formats_libraries_and_core_modules(root_logging) -> None:
    configure_logging("INFO")
    configure_logging("INFO")
    root = logging.getLogger()
    assert sum(getattr(handler, "_juena_root", False) for handler in root.handlers) == 1

    library = logging.getLogger(f"somelibrary.{uuid4().hex}")
    core_module = logging.getLogger(f"juena_core.plain.{uuid4().hex}")
    with written_by(root) as output, bind_log_context(request_id="req-9", user_id="user-9"):
        library.info("library detail that should stay quiet")
        library.warning("library warning token=SENTINELLIBTOKEN")
        core_module.info("core progress")

    text = output.getvalue()
    assert "library detail" not in text
    assert "WARNING - library warning token=[REDACTED] [req=req-9 user=user-9]" in text
    assert "SENTINELLIBTOKEN" not in text
    assert "INFO - core progress [req=req-9 user=user-9]" in text


@pytest.mark.parametrize(
    ("path", "status", "kept"),
    [
        ("/health", 200, False),
        ("/health?probe=1", 204, False),
        ("/health", 503, True),
        ("/healthz", 200, True),
        ("/threads", 200, True),
    ],
)
def test_only_successful_health_checks_leave_the_access_log(
    root_logging, path: str, status: int, kept: bool
) -> None:
    configure_logging("INFO")
    access = logging.getLogger("uvicorn.access")
    record = access.makeRecord(
        access.name, logging.INFO, __file__, 0, '%s - "%s %s HTTP/%s" %d',
        ("10.0.0.1:5000", "GET", path, "1.1", status), None,
    )

    assert bool(access.filter(record)) is kept


def test_a_silenced_library_writes_nothing_at_any_level(root_logging) -> None:
    configure_logging("DEBUG")
    name = f"fakesaml{uuid4().hex}"
    silence(name)

    with written_by(logging.getLogger()) as output:
        logging.getLogger(f"{name}.response").error(
            "verification failed <saml:Assertion><saml:NameID>SENTINELNAMEID</saml:NameID>"
        )
        logging.getLogger(f"{name}.response").info("subject SENTINELSUBJECT")

    assert output.getvalue() == ""
