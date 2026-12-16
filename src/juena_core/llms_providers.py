"""LLM construction for the supported providers.

Both providers currently expose the OpenAI Chat Completions API. Blablador
therefore uses LangChain's OpenAI chat model with a custom base URL, extended
to keep the model's reasoning between tool calls.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI

from juena_core.config import settings
from juena_core.schema.llm_models import (
    BLABLADOR_MAX_MODEL_LEN,
    BLABLADOR_REQUESTS_PER_SECOND,
    Provider,
    get_default_model_for_provider,
    get_models_for_provider,
)

__all__ = [
    "get_available_providers",
    "build_chat_model",
    "get_available_models",
    "get_default_model",
    "format_model_name",
]

_PROVIDERS: tuple[str, ...] = (Provider.OPENAI.value, Provider.BLABLADOR.value)


def _is_available(provider: str) -> bool:
    """Return whether *provider* has the credentials it requires."""

    config = settings()
    if provider == Provider.OPENAI.value:
        return bool((config.OPENAI_API_KEY or "").strip())
    if provider == Provider.BLABLADOR.value:
        return bool(
            (callable(config.BLABLADOR_API_KEY) or (config.BLABLADOR_API_KEY or "").strip())
            and (config.BLABLADOR_BASE_URL or "").strip()
        )
    return False


def get_available_providers() -> dict[str, bool]:
    """Return availability for every provider this build can construct.

    Returns:
        Provider name mapped to whether its credentials are configured.
    """

    return {name: _is_available(name) for name in _PROVIDERS}


def _model_kwargs(
    provider: str,
    model: str,
    temperature: float,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Build the ``init_chat_model`` keyword arguments for a provider."""

    config = settings()
    kwargs: dict[str, Any] = {
        "model_provider": Provider.OPENAI.value,
        "temperature": temperature,
        "max_tokens": overrides.get("max_tokens", config.MAX_TOKENS),
        "timeout": overrides.get("timeout", config.TIMEOUT_SECONDS),
        "max_retries": overrides.get("max_retries", config.MAX_RETRIES),
    }

    if provider == Provider.BLABLADOR.value:
        kwargs["api_key"] = config.BLABLADOR_API_KEY
        kwargs["base_url"] = config.BLABLADOR_BASE_URL
        context_window = BLABLADOR_MAX_MODEL_LEN.get(model)
        if context_window is not None:
            kwargs["profile"] = {
                "max_input_tokens": context_window - kwargs["max_tokens"]
            }
        requests_per_second = BLABLADOR_REQUESTS_PER_SECOND.get(model)
        if requests_per_second is not None:
            kwargs["rate_limiter"] = _rate_limiter(model, requests_per_second)
    else:
        kwargs["api_key"] = config.OPENAI_API_KEY

    if "streaming" in overrides:
        kwargs["streaming"] = overrides["streaming"]
        if overrides["streaming"]:
            # A custom base_url turns usage reporting off for streamed calls;
            # token counting and summarization need it.
            kwargs["stream_usage"] = True

    return kwargs


# One limiter per rate-limited model, shared by every client of that model in
# this process. Separate processes or replicas each pace on their own.
_RATE_LIMITERS: dict[str, InMemoryRateLimiter] = {}


def _rate_limiter(model: str, requests_per_second: float) -> InMemoryRateLimiter:
    return _RATE_LIMITERS.setdefault(
        model, InMemoryRateLimiter(requests_per_second=requests_per_second)
    )


def same_model(first: Any, second: Any) -> bool:
    """True when two chat models call the same model at the same endpoint.

    Settings such as max_tokens or timeout do not make a model different: a
    fallback that only changes them fails the same way as the primary.

    Args:
        first: One chat model.
        second: The other chat model.

    Returns:
        Whether both name the same model at the same base URL.
    """

    name = getattr(first, "model_name", None)
    return name is not None and (
        name == getattr(second, "model_name", None)
        and getattr(first, "openai_api_base", None)
        == getattr(second, "openai_api_base", None)
    )


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that keeps a thinking model's reasoning between tool calls.

    Blablador's servers return the model's hidden reasoning next to its reply,
    named ``reasoning_content`` or ``reasoning`` depending on the server.
    ChatOpenAI follows the official OpenAI API and drops both. A thinking model
    then sees its earlier tool calls without the thoughts that led to them and
    starts its thinking over at every step.

    This class stores the reasoning in ``additional_kwargs["reasoning_content"]``,
    where LangChain expects it, and sends it back on earlier assistant messages
    as ``reasoning``, the name every Blablador model reads.
    """

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
        if generation is not None and choices:
            _keep_reasoning(generation.message, choices[0].get("delta") or {})
        return generation

    def _create_chat_result(
        self,
        response: Any,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        response_dict = (
            response
            if isinstance(response, dict)
            else response.model_dump(
                exclude={"choices": {"__all__": {"message": {"parsed"}}}},
                warnings=False,
            )
        )
        for generation, choice in zip(result.generations, response_dict["choices"]):
            _keep_reasoning(generation.message, choice["message"])
        return result

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        for message, sent in zip(messages, payload["messages"], strict=True):
            if isinstance(message, AIMessage):
                if reasoning := message.additional_kwargs.get("reasoning_content"):
                    sent["reasoning"] = reasoning
        return payload


def _keep_reasoning(message: BaseMessage, fields: dict[str, Any]) -> None:
    """Copy a server's reasoning field from *fields* onto *message*."""

    if reasoning := fields.get("reasoning_content") or fields.get("reasoning"):
        message.additional_kwargs["reasoning_content"] = reasoning


def _build(
    provider: str,
    model: str,
    temperature: float,
    overrides: dict[str, Any],
) -> BaseChatModel:
    kwargs = _model_kwargs(provider, model, temperature, overrides)
    if provider == Provider.BLABLADOR.value:
        kwargs.pop("model_provider")
        return ReasoningChatOpenAI(model=model, **kwargs)
    return init_chat_model(model, **kwargs)


@lru_cache(maxsize=32)
def _build_cached(
    provider: str,
    model: str,
    temperature: float,
    override_items: tuple[tuple[str, Any], ...],
) -> BaseChatModel:
    """Build once per configuration so model-owned HTTP pools are reused."""

    return _build(provider, model, temperature, dict(override_items))


def build_chat_model(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    **overrides: Any,
) -> BaseChatModel:
    """Create a configured chat model for a supported provider.

    Models are cached per configuration, so their HTTP connection pools are
    reused; overrides that cannot be hashed skip the cache.

    Args:
        provider: Provider name; ``None`` means ``DEFAULT_PROVIDER``.
        model: Model name; ``None`` means ``DEFAULT_MODEL``.
        temperature: Sampling temperature.
        **overrides: ``max_tokens``, ``timeout``, ``max_retries`` or
            ``streaming``, replacing the configured value.

    Returns:
        The chat model.

    Raises:
        ValueError: The provider is not supported.
    """

    config = settings()
    provider = (provider or config.DEFAULT_PROVIDER).lower()
    model = model or config.DEFAULT_MODEL

    if provider not in _PROVIDERS:
        raise ValueError(
            f"Unknown provider: {provider}. Available: {', '.join(_PROVIDERS)}"
        )

    override_items = tuple(sorted(overrides.items()))
    try:
        hash(override_items)
    except TypeError:
        return _build(provider, model, temperature, overrides)
    return _build_cached(provider, model, temperature, override_items)


def get_available_models(provider: str) -> list[str]:
    """Return models allowed for *provider*, applying its configured filter.

    Args:
        provider: Provider name.

    Returns:
        The provider's models that the filter names, all of them when the
        filter is empty or names none, or an empty list for an unknown
        provider.
    """

    config = settings()
    provider = provider.lower()

    try:
        all_models = get_models_for_provider(Provider(provider))
    except ValueError:
        return []

    configured_filter = None
    if provider == Provider.OPENAI.value:
        configured_filter = config.OPENAI_AVAILABLE_MODELS
    elif provider == Provider.BLABLADOR.value:
        configured_filter = config.BLABLADOR_AVAILABLE_MODELS

    if configured_filter:
        # Some provider-owned model identifiers contain commas themselves.
        # Match complete known identifiers at list boundaries rather than
        # splitting and corrupting those identifiers.
        configured_filter = configured_filter.strip()
        filtered = [
            item
            for item in all_models
            if re.search(
                rf"(?:^|,\s*){re.escape(item)}(?:\s*,|$)",
                configured_filter,
            )
        ]
        return filtered if filtered else all_models

    return all_models


def get_default_model(provider: str) -> str:
    """Return the embedding application's configured provider default.

    Args:
        provider: Provider name.

    Returns:
        The configured default model, or ``""`` for an unknown provider.
    """

    config = settings()
    provider = provider.lower()
    if provider == Provider.OPENAI.value:
        return config.OPENAI_DEFAULT_MODEL
    if provider == Provider.BLABLADOR.value:
        return config.BLABLADOR_DEFAULT_MODEL
    return ""


def format_model_name(provider: str, model: str) -> str:
    """Format a provider model identifier for display.

    Args:
        provider: Provider name.
        model: Model identifier.

    Returns:
        The display name for a Blablador model, otherwise ``model`` unchanged.
    """

    if provider.lower() == Provider.BLABLADOR.value:
        from juena_core.schema.llm_models import get_blablador_model_display_name

        return get_blablador_model_display_name(model)
    return model
