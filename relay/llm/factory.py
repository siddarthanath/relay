# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from typing import Literal, get_args

# Private Library
from relay.llm import providers
from relay.llm.base import BaseLlm

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

LlmModelProviderTypes = Literal["google", "openai", "anthropic", "openrouter"]

# The providers Relay supports, derived from the Literal above so there is one source of truth.
SUPPORTED_PROVIDERS: tuple[str, ...] = get_args(LlmModelProviderTypes)


class LlmProviderFactory:
    """Factory for creating LLM provider instances."""

    # Built-in providers are held by class name and imported on first use, so that an SDK
    # is only needed for the providers in use.
    _PROVIDER_REGISTRY: dict[str, type[BaseLlm] | str] = {
        "anthropic": "AnthropicLlm",
        "google": "GoogleLlm",
        "openai": "OpenAILlm",
        "openrouter": "OpenRouterLlm",
    }

    @classmethod
    def create(
        cls,
        provider: LlmModelProviderTypes,
        api_key: str,
        model_name: str | None = None,
    ) -> BaseLlm:
        """Create an LLM provider instance.

        Args:
            provider:   Model provider ("google", "openai", "anthropic", "openrouter")
            api_key:    API key for the provider
            model_name: Model name override; pass None to call list_models() first

        Returns:
            Initialised LLM provider instance.

        Raises:
            ValueError:  If the provider is not supported
            ImportError: If the provider's SDK is not installed

        """
        if provider not in cls._PROVIDER_REGISTRY:
            raise ValueError(f"Unsupported provider: '{provider}'")

        provider_class = cls._PROVIDER_REGISTRY[provider]
        if isinstance(provider_class, str):
            provider_class = getattr(providers, provider_class)
        return provider_class(api_key=api_key, model_name=model_name)

    @classmethod
    def register_provider(
        cls,
        provider: LlmModelProviderTypes,
        provider_class: type[BaseLlm],
    ) -> None:
        """Register a custom LLM provider."""
        cls._PROVIDER_REGISTRY[provider] = provider_class
