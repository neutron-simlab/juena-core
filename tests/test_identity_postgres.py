"""Persistence and identity, against a real Postgres.

Requires the throwaway database:
``docker compose -f tests/compose.postgres.yml up -d --wait``

These do not skip when Postgres is unreachable. Every property here is about
what the database actually does — which columns exist, which constraint
fires, whether a foreign key resolves — and a skip would turn "not measured"
into "passed".
"""

from __future__ import annotations

import asyncio
import inspect as inspect_module
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import inspect, text
from test_log_safety import written_by

from juena_core.config import CoreSettings
from juena_core.log import SECURITY_LOGGER, bind_log_context, get_logger
from juena_core.schema.llm_models import BlabladorModelName
from juena_core.server import identity as identity_module
from juena_core.server.chat.repository import (
    ChatNotFoundError,
    chat_to_dict,
    ensure_owned_chat,
    get_owned_chat,
    list_owned_chats,
)
from juena_core.server.database import connection as connection_module
from juena_core.server.database.models import Base, Chat, User
from juena_core.server.identity import (
    Principal,
    create_auth_session,
    ensure_principal_row,
    fixed_principal,
    hash_session_token,
    local_principal,
    refuse_published_api,
    revoke_auth_session,
    revoke_sessions_for_subject,
    session_principal,
    upsert_principal,
    upsert_principal_with_creation,
)

DSN = "postgresql://juena_core_test:juena_core_test@127.0.0.1:55432/juena_core_test"


def make_settings(**overrides: object) -> CoreSettings:
    values: dict[str, object] = {
        "OPENAI_API_KEY": None,
        "BLABLADOR_API_KEY": None,
        "BLABLADOR_BASE_URL": None,
        "MAX_TOKENS": 10_000,
        "TIMEOUT_SECONDS": 60,
        "MAX_RETRIES": 3,
        "DEFAULT_PROVIDER": "blablador",
        "DEFAULT_MODEL": BlabladorModelName.GPT_OSS.value,
        "OPENAI_AVAILABLE_MODELS": None,
        "BLABLADOR_AVAILABLE_MODELS": None,
        "OPENAI_DEFAULT_MODEL": "gpt-4o-mini",
        "BLABLADOR_DEFAULT_MODEL": BlabladorModelName.GPT_OSS.value,
        "STREAM_TOOL_PAYLOADS": False,
        "DATABASE_URL": DSN,
        "DATABASE_POOL_MAX_SIZE": 5,
        "SESSION_TTL_HOURS": 8,
        "FALLBACK_PROVIDER": None,
        "EXECUTE_TIMEOUT_SECONDS": 600,
        "ARTIFACT_ROOT": Path("/tmp/juena-core-test-artifacts"),
        "AUDIT_FILE": Path("/tmp/juena-core-test-artifacts/audit.jsonl"),
        "LOG_LEVEL": "INFO",
        "BIND_HOST": "127.0.0.1",
        "API_PUBLISHED": False,
    }
    values.update(overrides)
    return CoreSettings(**values)  # type: ignore[arg-type]


@asynccontextmanager
async def _running_database(config: CoreSettings):
    """``database_lifespan`` with core settings installed for its duration."""

    original = connection_module.settings
    connection_module.settings = lambda: config  # type: ignore[assignment]
    try:
        async with connection_module.database_lifespan() as engine:
            yield engine
    finally:
        connection_module.settings = original  # type: ignore[assignment]


@pytest_asyncio.fixture
async def database(monkeypatch):
    """A live schema, dropped and rebuilt so each test starts from nothing."""

    config = make_settings()
    monkeypatch.setattr(identity_module, "settings", lambda: config)
    async with _running_database(config) as engine:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
            await connection.run_sync(Base.metadata.create_all)
        yield engine


@pytest_asyncio.fixture
async def db_session(database):
    factory = connection_module.get_session_factory()
    async with factory() as session:
        yield session


async def _principal(session, *, subject: str = "subject-1") -> Principal:
    principal = await upsert_principal(
        session,
        subject=subject,
        issuer="https://idp.example/entity",
        email="scientist@example.org",
        display_name="A Scientist",
    )
    await session.commit()
    return principal


@pytest.mark.asyncio
async def test_renamed_attributes_keep_their_original_columns(database) -> None:
    """``create_all`` never renames a column, so renamed attributes map to existing ones."""

    async with database.connect() as connection:
        columns = await connection.run_sync(
            lambda sync: {column["name"] for column in inspect(sync).get_columns("users")}
        )

    assert {"saml_subject", "idp_entity_id"} <= columns
    assert not {"subject", "issuer"} & columns


@pytest.mark.asyncio
async def test_chats_record_their_agent_and_refuse_null(database) -> None:
    async with database.connect() as connection:
        agent_column = await connection.run_sync(
            lambda sync: next(
                column
                for column in inspect(sync).get_columns("chats")
                if column["name"] == "agent_id"
            )
        )

    assert agent_column["nullable"] is False


@pytest.mark.asyncio
async def test_session_round_trip_and_revocation(db_session) -> None:
    principal = await _principal(db_session)
    token = await create_auth_session(db_session, principal)
    await db_session.commit()

    resolved = await session_principal(session_token=token, session=db_session)
    assert resolved == principal
    assert resolved.issuer == "https://idp.example/entity"

    stored = await db_session.execute(
        text("SELECT token_hash FROM auth_sessions WHERE user_id = :user_id"),
        {"user_id": principal.id},
    )
    assert stored.scalar_one() == hash_session_token(token)

    await revoke_auth_session(db_session, token)
    await db_session.commit()
    with pytest.raises(Exception) as excinfo:
        await session_principal(session_token=token, session=db_session)
    assert excinfo.value.status_code == 401


@pytest.mark.asyncio
async def test_resolving_a_session_names_the_caller_in_the_log_context(db_session) -> None:
    principal = await _principal(db_session)
    token = await create_auth_session(db_session, principal)
    await db_session.commit()

    with bind_log_context(request_id="req-1") as context:
        await session_principal(session_token=token, session=db_session)

    assert context.user_id == str(principal.id)


@pytest.mark.asyncio
async def test_only_the_first_sign_in_reports_a_created_user(db_session) -> None:
    first, created = await upsert_principal_with_creation(
        db_session, subject="new", issuer="urn:idp"
    )
    await db_session.commit()
    again, created_again = await upsert_principal_with_creation(
        db_session, subject="new", issuer="urn:idp"
    )
    await db_session.commit()

    assert created is True
    assert created_again is False
    assert again.id == first.id


@pytest.mark.asyncio
async def test_concurrent_first_sign_ins_create_one_user_and_both_succeed(database) -> None:
    """The second insert waits on the first's uncommitted row, then sees it.

    Without the savepoint, the loser's unique-constraint failure would end its
    transaction, and the person's second browser would get an error.
    """

    factory = connection_module.get_session_factory()
    async with factory() as first_session, factory() as second_session:
        first, first_created = await upsert_principal_with_creation(
            first_session, subject="racing", issuer="urn:idp"
        )
        second_task = asyncio.create_task(
            upsert_principal_with_creation(second_session, subject="racing", issuer="urn:idp")
        )
        await asyncio.sleep(0.3)
        assert not second_task.done(), "the second insert should wait on the first"
        await first_session.commit()
        second, second_created = await asyncio.wait_for(second_task, 5)
        await second_session.commit()

    assert (first_created, second_created) == (True, False)
    assert second.id == first.id
    async with factory() as session:
        count = await session.execute(
            text("SELECT count(*) FROM users WHERE saml_subject = 'racing'")
        )
        assert count.scalar_one() == 1


@pytest.mark.asyncio
async def test_a_rolled_back_first_sign_in_leaves_no_user(db_session) -> None:
    _, created = await upsert_principal_with_creation(
        db_session, subject="gone", issuer="urn:idp"
    )
    await db_session.rollback()

    count = await db_session.execute(
        text("SELECT count(*) FROM users WHERE saml_subject = 'gone'")
    )
    assert created is True
    assert count.scalar_one() == 0


@pytest.mark.asyncio
async def test_upsert_principal_still_returns_just_the_principal(db_session) -> None:
    """JüNA-Lab uses the result directly, as in ``alice.id``."""

    principal = await upsert_principal(db_session, subject="lab", issuer="urn:idp")

    assert isinstance(principal, Principal)
    assert isinstance(principal.id, UUID)


async def _deactivate(session, principal: Principal) -> None:
    await session.execute(
        text("UPDATE users SET is_active = false WHERE id = :id"), {"id": principal.id}
    )
    await session.commit()


async def _refusal(session, token: str) -> tuple[int, str, str]:
    """The public answer to ``token`` and what the security log said."""

    security_logger = get_logger(SECURITY_LOGGER)
    with written_by(security_logger) as output, pytest.raises(HTTPException) as excinfo:
        await session_principal(session_token=token, session=session)
    return excinfo.value.status_code, excinfo.value.detail, output.getvalue()


@pytest.mark.asyncio
async def test_a_live_session_of_an_inactive_user_is_refused_like_an_unknown_one(
    db_session,
) -> None:
    principal = await _principal(db_session)
    token = await create_auth_session(db_session, principal)
    await db_session.commit()
    await _deactivate(db_session, principal)

    refused = await _refusal(db_session, token)
    unknown = await _refusal(db_session, "no-such-token")

    assert refused[:2] == unknown[:2] == (401, "Invalid or expired session")
    assert f"WARNING - session.refused_inactive user_id={principal.id}" in refused[2]
    assert unknown[2] == ""


@pytest.mark.asyncio
async def test_an_account_deactivated_elsewhere_is_refused_though_its_user_is_loaded(
    db_session,
) -> None:
    """The request's session still holds the user, loaded while active.

    Core's sessions keep loaded attributes across commits, and a query does
    not overwrite them, so the held ``User`` still says active.
    """

    principal = await _principal(db_session)
    token = await create_auth_session(db_session, principal)
    await db_session.commit()
    await session_principal(session_token=token, session=db_session)
    held = await db_session.get(User, principal.id)
    async with connection_module.get_session_factory()() as other:
        await _deactivate(other, principal)
    assert held.is_active is True, "the held user should still say active"

    status_code, detail, logged = await _refusal(db_session, token)

    assert (status_code, detail) == (401, "Invalid or expired session")
    assert logged.count("session.refused_inactive") == 1
    assert f"WARNING - session.refused_inactive user_id={principal.id}" in logged


@pytest.mark.asyncio
async def test_a_dead_session_of_an_inactive_user_logs_no_refusal(db_session) -> None:
    """Only a session that would otherwise work says the account is still in use."""

    principal = await _principal(db_session)
    token = await create_auth_session(db_session, principal)
    await db_session.commit()
    await revoke_auth_session(db_session, token)
    await _deactivate(db_session, principal)

    assert await _refusal(db_session, token) == (401, "Invalid or expired session", "")


@pytest.mark.asyncio
async def test_signing_in_removes_expired_sessions(db_session) -> None:
    """Nothing else deletes a session row, so without this the table only grows."""

    principal = await _principal(db_session)
    expired = await create_auth_session(db_session, principal)
    live = await create_auth_session(db_session, principal)
    await db_session.execute(
        text("UPDATE auth_sessions SET expires_at = now() - interval '1 minute' WHERE token_hash = :hash"),
        {"hash": hash_session_token(expired)},
    )
    await db_session.commit()

    newest = await create_auth_session(db_session, principal)
    await db_session.commit()

    stored = await db_session.execute(text("SELECT token_hash FROM auth_sessions"))
    assert set(stored.scalars()) == {hash_session_token(live), hash_session_token(newest)}


@pytest.mark.asyncio
async def test_a_reserved_thread_id_cannot_become_a_conversation(db_session) -> None:
    principal = await _principal(db_session)

    with pytest.raises(ChatNotFoundError):
        await ensure_owned_chat(db_session, principal.id, "research:job-1", "simulator")

    stored = await db_session.execute(text("SELECT count(*) FROM chats"))
    assert stored.scalar_one() == 0


@pytest.mark.asyncio
async def test_revoking_a_subject_closes_every_live_session(db_session) -> None:
    principal = await _principal(db_session)
    first = await create_auth_session(db_session, principal)
    second = await create_auth_session(db_session, principal)
    await db_session.commit()

    assert await revoke_sessions_for_subject(db_session, principal.subject) == 2
    await db_session.commit()

    for token in (first, second):
        with pytest.raises(Exception) as excinfo:
            await session_principal(session_token=token, session=db_session)
        assert excinfo.value.status_code == 401


@pytest.mark.asyncio
async def test_a_chat_belongs_to_one_agent(db_session) -> None:
    principal = await _principal(db_session)

    chat = await ensure_owned_chat(db_session, principal.id, None, "simulator")
    await db_session.commit()
    assert chat.agent_id == "simulator"
    assert chat_to_dict(chat)["agent_id"] == "simulator"

    # Same thread, same owner, other graph: refused as missing, not as denied.
    with pytest.raises(ChatNotFoundError):
        await ensure_owned_chat(db_session, principal.id, chat.thread_id, "advanced_mode")
    with pytest.raises(ChatNotFoundError):
        await get_owned_chat(db_session, principal.id, chat.thread_id, agent_id="advanced_mode")

    assert await get_owned_chat(db_session, principal.id, chat.thread_id, agent_id="simulator")


@pytest.mark.asyncio
async def test_another_users_thread_is_missing_rather_than_forbidden(db_session) -> None:
    owner = await _principal(db_session, subject="owner")
    intruder = await _principal(db_session, subject="intruder")
    chat = await ensure_owned_chat(db_session, owner.id, None, "simulator")
    await db_session.commit()

    with pytest.raises(ChatNotFoundError):
        await ensure_owned_chat(db_session, intruder.id, chat.thread_id, "simulator")


@pytest.mark.asyncio
async def test_listing_separates_the_agents(db_session) -> None:
    principal = await _principal(db_session)
    await ensure_owned_chat(db_session, principal.id, "thread-sim", "simulator")
    await ensure_owned_chat(db_session, principal.id, "thread-batch", "advanced_mode")
    await db_session.commit()

    everything = await list_owned_chats(db_session, principal.id)
    simulator_only = await list_owned_chats(db_session, principal.id, agent_id="simulator")

    assert {chat.thread_id for chat in everything} == {"thread-sim", "thread-batch"}
    assert [chat.thread_id for chat in simulator_only] == ["thread-sim"]


@pytest.mark.asyncio
async def test_local_principal_can_own_a_conversation_after_row_upsert(database) -> None:
    """The upsert alone; ``test_server_routes_postgres.py`` covers it at startup."""

    user_id = uuid4()
    dependency = local_principal(user_id=user_id, display_name="Local User")
    principal = fixed_principal(dependency)
    assert principal is not None
    assert await dependency() is principal

    await ensure_principal_row(principal)

    factory = connection_module.get_session_factory()
    async with factory() as session:
        assert await session.get(User, user_id) is not None
        session.add(Chat(thread_id="local-thread", user_id=user_id, agent_id="simulator"))
        await session.commit()


@pytest.mark.asyncio
async def test_principal_row_upsert_is_idempotent_and_catches_a_changed_id(database) -> None:
    principal = Principal(
        id=uuid4(), subject="local", issuer="local", email=None, display_name=None
    )
    await ensure_principal_row(principal)
    await ensure_principal_row(principal)

    moved = Principal(
        id=uuid4(), subject="local", issuer="local", email=None, display_name=None
    )
    with pytest.raises(RuntimeError, match="does not match the stored id"):
        await ensure_principal_row(moved)


def test_a_fixed_principal_refuses_a_published_api(monkeypatch) -> None:
    monkeypatch.setattr(identity_module, "settings", lambda: make_settings(API_PUBLISHED=True))
    with pytest.raises(RuntimeError, match="API_PUBLISHED"):
        local_principal(user_id=uuid4())


def test_a_fixed_principal_refuses_a_non_loopback_bind(monkeypatch) -> None:
    monkeypatch.setattr(identity_module, "settings", lambda: make_settings(BIND_HOST="0.0.0.0"))
    with pytest.raises(RuntimeError, match="BIND_HOST"):
        local_principal(user_id=uuid4())


def test_a_real_provider_is_not_subject_to_the_fixed_principal_guard(monkeypatch) -> None:
    """Publishing the API is exactly what a real identity provider is for."""

    monkeypatch.setattr(identity_module, "settings", lambda: make_settings(API_PUBLISHED=True))
    assert fixed_principal(session_principal) is None
    refuse_published_api(session_principal)


def test_reading_a_chat_cannot_skip_the_agent_check_by_omission() -> None:
    """A default here would let a resume route drop the check silently."""

    parameter = inspect_module.signature(get_owned_chat).parameters["agent_id"]
    assert parameter.default is inspect_module.Parameter.empty
    assert parameter.kind is inspect_module.Parameter.KEYWORD_ONLY


def test_the_session_cookie_name_is_unchanged() -> None:
    assert identity_module.SESSION_COOKIE_NAME == "juena_session"


def test_principal_ids_are_uuids() -> None:
    principal = Principal(
        id=uuid4(), subject="s", issuer="i", email=None, display_name=None
    )
    assert isinstance(principal.id, UUID)
