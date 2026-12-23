"""Leave a model alone while its provider blocks it for too many requests.

Blablador counts requests per key and per model name. Going over the limit is
answered with 429 and blocks that model for the key: 60 seconds the first time,
120 for every request that comes too early. Asking again therefore only keeps
the model blocked, while a backup model has a limit of its own.
https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_rate_limits
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from time import monotonic
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from openai import RateLimitError

from juena_core.log import get_logger
from juena_core.runtime_context import _context_value

__all__ = ["SkipBlockedModelMiddleware", "blocked_seconds"]

logger = get_logger(__name__)

# When each model may be asked again, and the refusal to repeat until then.
# Shared by every agent in this process, because the provider blocks a key and
# not an agent. Separate processes or replicas each learn of a block themselves.
_BLOCKED: dict[tuple[Any, ...], tuple[float, Any]] = {}


def blocked_seconds(refusal: RateLimitError) -> float:
    """Return how long the provider asks to be left alone.

    Args:
        refusal: The provider's 429.

    Returns:
        The seconds in its ``Retry-After`` header, or 60 without one.
    """

    return float(refusal.response.headers.get("Retry-After", 60))


def _key(request: Any) -> tuple[Any, ...]:
    """Name what the provider counts: one key's use of one model."""

    model = request.model
    # A callable key is looked up per user; any other key is shared by all.
    personal = callable(getattr(model, "openai_api_key", None))
    return (
        _context_value(getattr(request.runtime, "context", None), "user_id") if personal else None,
        getattr(model, "openai_api_base", None),
        getattr(model, "model_name", None),
    )


def _refuse_if_blocked(key: tuple[Any, ...]) -> None:
    """Raise the provider's refusal again while the block lasts."""

    until, response = _BLOCKED.get(key, (0.0, None))
    if monotonic() < until:
        raise RateLimitError("The model is still blocked", response=response, body=None)


def _remember(key: tuple[Any, ...], refusal: RateLimitError) -> None:
    """Record the block, without the conversation the refused request held."""

    seconds = blocked_seconds(refusal)
    response, request = refusal.response, refusal.response.request
    _BLOCKED[key] = (
        monotonic() + seconds,
        type(response)(
            response.status_code,
            headers={"Retry-After": str(seconds)},
            request=type(request)(request.method, request.url),
        ),
    )
    logger.warning("Model %s refused with 429; not asking it for %.0f s", key[-1], seconds)


class SkipBlockedModelMiddleware(AgentMiddleware):
    """Refuse calls to a blocked model at once, so that a backup answers.

    Belongs inside ``ModelFallbackMiddleware``, which then moves on to the next
    model, and outside ``ModelRetryMiddleware``.
    """

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        """Call the model unless its provider blocks it.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.

        Raises:
            RateLimitError: The model is blocked, or refused just now.
        """

        key = _key(request)
        _refuse_if_blocked(key)
        try:
            return handler(request)
        except RateLimitError as refusal:
            _remember(key, refusal)
            raise

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        """Async version of :meth:`wrap_model_call`.

        Args:
            request: The model request.
            handler: Calls the model.

        Returns:
            The model's response.

        Raises:
            RateLimitError: The model is blocked, or refused just now.
        """

        key = _key(request)
        _refuse_if_blocked(key)
        try:
            return await handler(request)
        except RateLimitError as refusal:
            _remember(key, refusal)
            raise
