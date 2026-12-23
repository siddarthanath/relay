# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import os
from pathlib import Path

# Private Library
from relay.llm.base import BaseLlm
from relay.llm.factory import LlmProviderFactory, LlmModelProviderTypes
from relay.llm.models import DEFAULT_MODEL_TIERS
from relay.llm.schemas import ModelTier
from relay.utils.file import load_env_file

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Maps known env var names → provider identifiers. GEMINI_API_KEY is treated as an alias for google.
_ENV_KEY_MAP: dict[str, LlmModelProviderTypes] = {
    "ANTHROPIC_API_KEY": "anthropic",
    "OPENAI_API_KEY": "openai",
    "GOOGLE_API_KEY": "google",
    "GEMINI_API_KEY": "google",
    "OPENROUTER_API_KEY": "openrouter",
}


class LlmProviderRegistry:
    """Ready-to-use LLMs for every provider with an API key in the environment or a .env file.

    Pick a model by tier or by name; each one is created on first use, then reused
    until it is closed.
    """

    def __init__(
        self,
        env_file: str | Path | None = None,
        model_tiers: dict[LlmModelProviderTypes, dict[ModelTier | str, str]] | None = None,
    ) -> None:
        """Initialise the registry.

        Args:
            env_file: Optional path to a .env file. Variables already set in the
                         environment are NOT overwritten (os.environ.setdefault semantics).
            model_tiers: Optional overrides of DEFAULT_MODEL_TIERS, as provider →
                         {tier → model name}. Tiers left out keep their default model.

        Raises:
            FileNotFoundError: If env_file is provided but does not exist.
            ValueError: If model_tiers contains an unknown tier.
        """
        if env_file is not None:
            load_env_file(Path(env_file))

        self._api_keys: dict[str, str] = {}
        for env_var, provider in _ENV_KEY_MAP.items():
            if api_key := os.environ.get(env_var):
                self._api_keys.setdefault(provider, api_key)

        self._model_tiers = {provider: dict(tiers) for provider, tiers in DEFAULT_MODEL_TIERS.items()}
        for provider, overrides in (model_tiers or {}).items():
            tiers = self._model_tiers.setdefault(provider, {})
            tiers.update({ModelTier(tier): model for tier, model in overrides.items()})

        self._instances: dict[tuple[str, str], BaseLlm] = {}

    def get(
        self,
        provider: LlmModelProviderTypes,
        tier: ModelTier | str | None = None,
        *,
        model: str | None = None,
    ) -> BaseLlm:
        """Return an LLM for the provider, chosen by tier or by model name.

        Args:
            provider: One of "anthropic", "openai", "google", "openrouter".
            tier: Capability tier (ModelTier or its string value). Defaults to fast, the cheapest.
            model: Exact model name, passed to the provider as is. Use instead of tier.

        Returns:
            Ready-to-use BaseLlm instance, shared by every caller of the same provider and
            model until it is closed.

        Raises:
            KeyError: If the provider has no API key.
            ValueError: If both tier and model are given, or the tier is unknown.
        """
        if tier is not None and model is not None:
            raise ValueError("Pass either tier or model, not both.")
        if provider not in self._api_keys:
            available = self.available or ["none — check your API keys"]
            raise KeyError(f"No API key for provider='{provider}'. Available: {available}")

        model = model or self._model_tiers[provider][ModelTier(tier or ModelTier.fast)]
        key = (provider, model)
        if key not in self._instances or self._instances[key].closed:
            self._instances[key] = LlmProviderFactory.create(
                provider=provider,
                api_key=self._api_keys[provider],
                model_name=model,
            )
        return self._instances[key]

    @property
    def available(self) -> list[str]:
        """List of provider names that have an API key."""
        return list(self._api_keys)

    def tiers_for(self, provider: LlmModelProviderTypes) -> dict[ModelTier, str]:
        """Return the model behind each of a provider's tiers."""
        return dict(self._model_tiers[provider])
