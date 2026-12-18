# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import os
from pathlib import Path
from typing import Dict, List

# Private Library
from relay.llm.base import BaseLlm
from relay.llm.factory import LlmProviderFactory, LlmModelProviderTypes
from relay.llm.schemas import ModelTier
from relay.utils.file import load_env_file

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Maps known env var names → provider identifiers. GEMINI_API_KEY is treated as an alias for google.
_ENV_KEY_MAP: Dict[str, LlmModelProviderTypes] = {
    "ANTHROPIC_API_KEY": "anthropic",
    "OPENAI_API_KEY": "openai",
    "GOOGLE_API_KEY": "google",
    "GEMINI_API_KEY": "google",
    "OPENROUTER_API_KEY": "openrouter",
}


def _tier_value(tier: "ModelTier | str") -> str:
    """Normalise a tier (enum member or plain string) to its string value."""
    return tier.value if isinstance(tier, ModelTier) else str(tier)


class LlmProviderRegistry:
    """Pre-instantiated LLM registry populated from environment variables or a .env file,
    utilising the factory
    """

    def __init__(
        self,
        env_file: str | Path | None = None,
        model_names: Dict[LlmModelProviderTypes, str] | None = None,
        model_tiers: Dict[LlmModelProviderTypes, Dict["ModelTier | str", str]] | None = None,
    ) -> None:
        """Initialise the registry.

        Args:
            env_file: Optional path to a .env file. Variables already set in the
                         environment are NOT overwritten (os.environ.setdefault semantics).
            model_names: Optional mapping of provider → model name override, e.g.
                         {"anthropic": "claude-opus-4-6", "openai": "gpt-4o"}.
                         Providers omitted here will have model_name=None (call
                         list_models() on the instance to discover available models).
            model_tiers: Optional mapping of provider → {tier → model name}, letting a
                         caller select a model by capability rather than by name, e.g.
                         {"anthropic": {ModelTier.cheap: "claude-haiku-4-5",
                                        ModelTier.premium: "claude-opus-4-6"}}.
                         Model ids are caller-supplied (never hardcoded here) so they do
                         not go stale. Each (provider, tier) is pre-instantiated when the
                         provider's API key is present; fetch one with get(provider, tier).

        Raises:
            FileNotFoundError: If env_file is provided but does not exist.
        """
        self._model_names: Dict[str, str] = model_names or {}
        self._model_tiers: Dict[str, Dict["ModelTier | str", str]] = model_tiers or {}
        self._instances: Dict[str, BaseLlm] = {}
        self._tier_instances: Dict[tuple[str, str], BaseLlm] = {}

        if env_file is not None:
            load_env_file(Path(env_file))

        self._build()

    def get(self, provider: LlmModelProviderTypes, tier: "ModelTier | str | None" = None) -> BaseLlm:
        """Return a pre-instantiated LLM for the requested provider (optionally a tier).

        Args:
            provider: One of "anthropic", "openai", "google", "openrouter".
            tier: Optional capability tier (ModelTier or its string value), chosen by task
                  difficulty. When given, returns the instance bound to that provider's tier
                  model; the tier must have been supplied via model_tiers. When omitted, the
                  provider's "standard" tier is used if one is configured, otherwise the
                  provider's default (model_names) instance.

        Returns:
            Ready-to-use BaseLlm instance.

        Raises:
            KeyError: If no instance is registered for this provider (missing API key or
                      unsupported provider), or the requested tier was not configured.
        """
        # No tier → default to the "standard" tier when this provider has one, else the
        # provider's default (model_names) instance.
        if tier is None:
            standard_key = (provider, ModelTier.standard.value)
            if standard_key in self._tier_instances:
                return self._tier_instances[standard_key]
            if provider not in self._instances:
                available = list(self._instances) or ["none — check your API keys"]
                raise KeyError(
                    f"No registered instance for provider='{provider}'. "
                    f"Available: {available}"
                )
            return self._instances[provider]

        key = (provider, _tier_value(tier))
        if key not in self._tier_instances:
            available = self.tiers_for(provider) or ["none — configure model_tiers"]
            raise KeyError(
                f"No '{_tier_value(tier)}' tier for provider='{provider}'. "
                f"Available tiers: {available}"
            )
        return self._tier_instances[key]

    @property
    def available(self) -> List[str]:
        """List of provider names currently registered."""
        return list(self._instances.keys())

    def tiers_for(self, provider: LlmModelProviderTypes) -> List[str]:
        """List the tier names registered for a provider (empty if none)."""
        return [tier for (prov, tier) in self._tier_instances if prov == provider]

    def _build(self) -> None:
        for env_var, provider in _ENV_KEY_MAP.items():
            api_key = os.environ.get(env_var)
            if not api_key:
                continue
            if provider not in self._instances:
                self._instances[provider] = LlmProviderFactory.create(
                    provider=provider,
                    api_key=api_key,
                    model_name=self._model_names.get(provider),
                )
            for tier, model in self._model_tiers.get(provider, {}).items():
                key = (provider, _tier_value(tier))
                if key in self._tier_instances:
                    continue
                self._tier_instances[key] = LlmProviderFactory.create(
                    provider=provider,
                    api_key=api_key,
                    model_name=model,
                )
