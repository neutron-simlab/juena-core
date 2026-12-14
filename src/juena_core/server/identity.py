"""Identity: who a request belongs to, and who owns a thread.

Core defines the shape of an authenticated caller and the session storage
behind it. It does not define how anyone signs in. An application passes a
dependency that returns a :class:`Principal`: one backed by its identity
provider (such as SAML), or :func:`local_principal` if it has none.

Core's own code uses only ``Principal.id``, which becomes
``RuntimeModelContext.user_id`` and every ``user_id`` foreign key.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from fastapi import Cookie, Depends, HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from juena_core.config import settings
from juena_core.log import get_logger, security_event, set_log_user
from juena_core.server.database.connection import get_db_session, get_session_factory
from juena_core.server.database.models import AuthSession, User, utc_now

logger = get_logger(__name__)

__all__ = [
    "SESSION_COOKIE_NAME",
    "Principal",
    "hash_session_token",
    "upsert_principal",
    "upsert_principal_with_creation",
    "create_auth_session",
    "revoke_auth_session",
    "revoke_sessions_for_subject",
    "session_principal",
    "local_principal",
    "fixed_principal",
    "refuse_published_api",
    "ensure_principal_row",
]

#: A live cookie name. Renaming it signs every existing session out.
SESSION_COOKIE_NAME = "juena_session"

#: Set by :func:`local_principal` on the dependency it returns, carrying the
#: principal itself. One attribute answers both questions the server asks:
#: whether this dependency authenticates anybody, and which ``users`` row has
#: to exist before it can own a conversation.
_FIXED_PRINCIPAL_ATTR = "__juena_core_fixed_principal__"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


@dataclass(frozen=True, slots=True)
class Principal:
    """One authenticated caller, however the application authenticated them.

    Attributes:
        id: The caller's ``users`` row id, the only field core itself uses.
        subject: Opaque within ``issuer``, such as a SAML NameID.
        issuer: Opaque identity-provider id, such as a SAML entity id.
        email: The caller's email address, if known.
        display_name: The name to show, if known.
    """

    id: UUID
    subject: str
    issuer: str
    email: str | None
    display_name: str | None


#: What ``create_app`` accepts as its identity provider. FastAPI resolves it as
#: a dependency, so it may be a plain function or a coroutine function.
PrincipalDependency = Callable[..., Awaitable[Principal] | Principal]


def hash_session_token(token: str) -> str:
    """Hash a session token for storage and lookup.

    Args:
        token: The token from the session cookie.

    Returns:
        The token's SHA-256 hex digest.
    """

    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _to_principal(user: User) -> Principal:
    return Principal(
        id=user.id,
        subject=user.subject,
        issuer=user.issuer,
        email=user.email,
        display_name=user.display_name,
    )


async def _find_user(session: AsyncSession, *, issuer: str, subject: str) -> User | None:
    result = await session.execute(
        select(User).where(User.issuer == issuer, User.subject == subject)
    )
    return result.scalar_one_or_none()


async def upsert_principal(
    session: AsyncSession,
    *,
    subject: str,
    issuer: str,
    email: str | None = None,
    display_name: str | None = None,
) -> Principal:
    """Record a caller's identity provider details, creating the row if new.

    Takes the fields rather than an identity object, because the object that
    carries them is the application's: a SAML assertion, for example, or
    nothing at all where :func:`local_principal` is used. To also learn
    whether the row was created, use :func:`upsert_principal_with_creation`.

    Args:
        session: The database session. Changes are flushed, not committed.
        subject: The caller's id within the issuer.
        issuer: The identity provider's id.
        email: The caller's email address, if known.
        display_name: The name to show, if known.

    Returns:
        The caller as a :class:`Principal`.
    """

    principal, _ = await upsert_principal_with_creation(
        session, subject=subject, issuer=issuer, email=email, display_name=display_name
    )
    return principal


async def upsert_principal_with_creation(
    session: AsyncSession,
    *,
    subject: str,
    issuer: str,
    email: str | None = None,
    display_name: str | None = None,
) -> tuple[Principal, bool]:
    """:func:`upsert_principal`, also saying whether this call created the row.

    Two first sign-ins of the same person can race. The insert runs in a
    savepoint, so the loser updates the winner's row instead of failing, and
    only one of them reports the row as created. Nothing is logged here: the
    caller has not committed yet, so it logs once its commit succeeds.

    Args:
        session: The database session. Changes are flushed, not committed.
        subject: The caller's id within the issuer.
        issuer: The identity provider's id.
        email: The caller's email address, if known.
        display_name: The name to show, if known.

    Returns:
        The caller as a :class:`Principal`, and whether this call created
        their ``users`` row.
    """

    user = await _find_user(session, issuer=issuer, subject=subject)
    now = utc_now()
    created = False
    if user is None:
        try:
            async with session.begin_nested():
                user = User(
                    issuer=issuer,
                    subject=subject,
                    email=email,
                    display_name=display_name,
                    last_login_at=now,
                )
                session.add(user)
            created = True
        except IntegrityError:
            # Another sign-in inserted this person after our read.
            user = await _find_user(session, issuer=issuer, subject=subject)
            if user is None:
                raise
    if not created:
        user.email = email
        user.display_name = display_name
        user.last_login_at = now
        user.updated_at = now
    await session.flush()
    return _to_principal(user), created


async def create_auth_session(session: AsyncSession, principal: Principal) -> str:
    """Issue one session token and store only its hash.

    Args:
        session: The database session. Changes are flushed, not committed.
        principal: The caller the session is for.

    Returns:
        The new token, to put in the session cookie.
    """

    token = secrets.token_urlsafe(32)
    now = utc_now()
    # Nothing else removes a session row. An expired one can never
    # authenticate again, so each sign-in clears them out.
    await session.execute(delete(AuthSession).where(AuthSession.expires_at <= now))
    session.add(
        AuthSession(
            token_hash=hash_session_token(token),
            user_id=principal.id,
            created_at=now,
            last_seen_at=now,
            expires_at=now + timedelta(hours=settings().SESSION_TTL_HOURS),
        )
    )
    await session.flush()
    return token


async def revoke_sessions_for_subject(session: AsyncSession, subject: str) -> int:
    """Revoke every live session for a subject.

    Used by provider-initiated single logout, where the application is told
    who to sign out but never sees their cookie.

    Args:
        session: The database session. Changes are flushed, not committed.
        subject: The subject to sign out.

    Returns:
        How many sessions were revoked.
    """

    now = utc_now()
    result = await session.execute(
        select(AuthSession)
        .join(User, User.id == AuthSession.user_id)
        .where(
            User.subject == subject,
            AuthSession.revoked_at.is_(None),
            AuthSession.expires_at > now,
        )
    )
    revoked = 0
    for auth_session in result.scalars():
        auth_session.revoked_at = now
        revoked += 1
    if revoked:
        await session.flush()
    return revoked


async def revoke_auth_session(session: AsyncSession, token: str) -> None:
    """Revoke the session a token belongs to, unless it is already revoked.

    Args:
        session: The database session. Changes are flushed, not committed.
        token: The token from the session cookie.
    """

    result = await session.execute(
        select(AuthSession).where(AuthSession.token_hash == hash_session_token(token))
    )
    auth_session = result.scalar_one_or_none()
    if auth_session is not None and auth_session.revoked_at is None:
        auth_session.revoked_at = utc_now()
        await session.flush()


async def session_principal(
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    session: AsyncSession = Depends(get_db_session),
) -> Principal:
    """Resolve the session cookie to a principal, or refuse the request.

    A FastAPI dependency. It also records when the session was last used.

    Args:
        session_token: The session cookie's value.
        session: The database session.

    Returns:
        The signed-in caller.

    Raises:
        HTTPException: 401 when the cookie is missing, or its session is
            unknown, revoked, expired or belongs to an inactive user.
    """

    if not session_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )

    now = utc_now()
    # ``is_active`` is selected as its own column: a ``User`` this session
    # already holds keeps its loaded attributes, so ``user.is_active`` could
    # still say active after another session deactivated the account.
    result = await session.execute(
        select(AuthSession, User, User.is_active)
        .join(User, User.id == AuthSession.user_id)
        .where(
            AuthSession.token_hash == hash_session_token(session_token),
            AuthSession.revoked_at.is_(None),
            AuthSession.expires_at > now,
        )
    )
    row = result.one_or_none()
    if row is not None and not row[2]:
        # A live session of a deactivated account gets the same answer as an
        # unknown one, but an administrator can see that it is still in use.
        security_event("session.refused_inactive", level=logging.WARNING, user_id=row[1].id)
        row = None
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session"
        )
    auth_session, user, _ = row
    auth_session.last_seen_at = now
    await session.commit()
    set_log_user(user.id)
    return _to_principal(user)


def local_principal(
    *,
    user_id: UUID,
    subject: str = "local",
    issuer: str = "local",
    email: str | None = None,
    display_name: str | None = None,
) -> PrincipalDependency:
    """Return a dependency with one fixed principal, for a single-user deployment.

    It goes exactly where a real provider's dependency would, so adding a real
    sign-in later replaces this callable without changing any route.

    Args:
        user_id: Supplied by the application and stable across restarts: it is
            the ``users`` row, the owner of every thread, and the memory
            namespace. A value generated per process would orphan yesterday's
            conversations.
        subject: The principal's subject.
        issuer: The principal's issuer.
        email: The principal's email address, if any.
        display_name: The name to show, if any.

    Returns:
        A dependency that always returns the same principal.

    Raises:
        RuntimeError: The API is published (see :func:`refuse_published_api`):
            a provider that lets everyone in must never be reachable from the
            network.
    """

    principal = Principal(
        id=user_id,
        subject=subject,
        issuer=issuer,
        email=email,
        display_name=display_name,
    )

    async def dependency() -> Principal:
        set_log_user(principal.id)
        return principal

    setattr(dependency, _FIXED_PRINCIPAL_ATTR, principal)
    refuse_published_api(dependency)
    return dependency


def fixed_principal(dependency: PrincipalDependency) -> Principal | None:
    """Return the principal behind a fixed dependency.

    Args:
        dependency: An identity dependency.

    Returns:
        The fixed principal, or ``None`` for a real provider.
    """

    return getattr(dependency, _FIXED_PRINCIPAL_ATTR, None)


def refuse_published_api(dependency: PrincipalDependency) -> None:
    """Refuse a fixed principal paired with an API anyone else can reach.

    Called at construction — by :func:`local_principal` and again by
    ``create_app`` — rather than from a dependency, because a dependency runs
    on a request: it would fail the first call rather than refuse to boot, and
    by then the port is already open.

    Args:
        dependency: The identity dependency. Only a fixed principal is checked.

    Raises:
        RuntimeError: ``API_PUBLISHED`` is true, or ``BIND_HOST`` is not a
            loopback address.
    """

    if fixed_principal(dependency) is None:
        return

    config = settings()
    if config.API_PUBLISHED:
        raise RuntimeError(
            "local_principal authenticates nobody and API_PUBLISHED is true. "
            "Publish only the UI; leave the API on container loopback."
        )
    if config.BIND_HOST not in _LOOPBACK_HOSTS:
        raise RuntimeError(
            f"local_principal authenticates nobody and BIND_HOST is {config.BIND_HOST!r}. "
            f"Bind the API to loopback ({', '.join(sorted(_LOOPBACK_HOSTS))})."
        )


async def ensure_principal_row(principal: Principal) -> None:
    """Create the ``users`` row a fixed principal only claims to have.

    A real identity provider writes this row when somebody signs in. A fixed
    principal never signs in, so the row is written at startup, before the
    application serves; without it the first conversation fails on the
    ``chats.user_id`` foreign key. Call it inside ``database_lifespan``, which
    owns the session factory.

    Args:
        principal: The fixed principal.

    Raises:
        RuntimeError: A row with this issuer and subject already exists under
            a different id.
    """

    factory = get_session_factory()
    async with factory() as session:
        existing = await session.execute(
            select(User).where(User.issuer == principal.issuer, User.subject == principal.subject)
        )
        user = existing.scalar_one_or_none()
        if user is None:
            session.add(
                User(
                    id=principal.id,
                    issuer=principal.issuer,
                    subject=principal.subject,
                    email=principal.email,
                    display_name=principal.display_name,
                    last_login_at=utc_now(),
                )
            )
            logger.info("Created the users row for the configured local principal")
        elif user.id != principal.id:
            # Changing the configured id while keeping the same subject would
            # otherwise surface as a unique-constraint violation on insert,
            # which says nothing about the cause.
            raise RuntimeError(
                f"The configured principal id {principal.id} does not match the stored "
                f"id {user.id} for subject {principal.subject!r}. Restore the original "
                "id, or delete the existing user and its conversations."
            )
        await session.commit()
