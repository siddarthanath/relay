# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import os
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

# Third Party Library
import pytest

# Private Library
from relay.llm.factory import SUPPORTED_PROVIDERS
from relay.llm.models import DEFAULT_MODEL_TIERS
from relay.llm.registry import LlmProviderRegistry
from relay.llm.schemas import ModelTier
from relay.llm.providers.anthropic import AnthropicLlm
from relay.llm.providers.google import GoogleLlm
from relay.llm.providers.openai import OpenAILlm
from relay.llm.providers.openrouter import OpenRouterLlm

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Helpers

_ALL_CLASSES = [
    AnthropicLlm,
    GoogleLlm,
    OpenAILlm,
    OpenRouterLlm,
]


def _patch_all_clients():
    return [patch.object(cls, "_create_client", return_value=MagicMock()) for cls in _ALL_CLASSES]


@pytest.fixture(autouse=True)
def _no_real_clients():
    with ExitStack() as stack:
        for p in _patch_all_clients():
            stack.enter_context(p)
        yield


def _registry_with_all_keys(monkeypatch, **kwargs) -> LlmProviderRegistry:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "goog-fake")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")
    return LlmProviderRegistry(**kwargs)


class TestLlmProviderRegistry:
    def test_empty_when_no_env_keys(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        registry = LlmProviderRegistry()
        assert registry.available == []

    def test_get_on_empty_registry_raises(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        registry = LlmProviderRegistry()
        with pytest.raises(KeyError):
            registry.get("anthropic")

    def test_registers_one_instance_for_each_key(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert "anthropic" in registry.available
        assert "openai" in registry.available
        assert "google" in registry.available

    def test_get_returns_provider_instance(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert isinstance(registry.get("anthropic"), AnthropicLlm)

    def test_get_google(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert isinstance(registry.get("google"), GoogleLlm)

    def test_get_openai(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert isinstance(registry.get("openai"), OpenAILlm)

    def test_openrouter_key_registers(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")
        registry = LlmProviderRegistry()
        assert isinstance(registry.get("openrouter"), OpenRouterLlm)

    def test_get_missing_provider_raises_key_error(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        registry = LlmProviderRegistry()
        with pytest.raises(KeyError):
            registry.get("openai")

    def test_gemini_key_registers_as_google(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
        registry = LlmProviderRegistry()
        assert "google" in registry.available

    def test_gemini_key_does_not_register_twice(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "goog-fake")
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
        registry = LlmProviderRegistry()
        google_entries = [k for k in registry.available if k == "google"]
        assert len(google_entries) == 1  # exactly one, not two

    def test_env_file_loaded(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("ANTHROPIC_API_KEY=sk-from-file\n")
        registry = LlmProviderRegistry(env_file=env_file)
        assert "anthropic" in registry.available

    def test_env_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            LlmProviderRegistry(env_file=tmp_path / "missing.env")

    def test_env_file_does_not_overwrite_existing_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-shell")
        env_file = tmp_path / ".env"
        env_file.write_text("ANTHROPIC_API_KEY=sk-from-file\n")
        registry = LlmProviderRegistry(env_file=env_file)
        # setdefault semantics: the pre-existing shell value must win over the file value.
        assert os.environ["ANTHROPIC_API_KEY"] == "sk-from-shell"
        assert "anthropic" in registry.available

    def test_available_returns_list_of_provider_names(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        for entry in registry.available:
            assert isinstance(entry, str)
            assert entry in ("anthropic", "openai", "google", "openrouter")


class TestModelSelection:
    @pytest.mark.parametrize("provider", SUPPORTED_PROVIDERS)
    def test_every_provider_has_every_default_tier(self, provider, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert set(registry.tiers_for(provider)) == set(ModelTier)

    def test_tier_resolves_to_its_default_model(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        llm = registry.get("google", ModelTier.powerful)
        assert isinstance(llm, GoogleLlm)
        assert llm.model_name == DEFAULT_MODEL_TIERS["google"][ModelTier.powerful]
        assert registry.get("google", "powerful") is llm  # plain string works too

    def test_no_tier_means_balanced(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert registry.get("openai") is registry.get("openai", ModelTier.balanced)

    def test_override_changes_only_that_tier(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers={"openai": {"fast": "my-model"}})
        defaults = DEFAULT_MODEL_TIERS["openai"]
        assert registry.tiers_for("openai") == {**defaults, ModelTier.fast: "my-model"}
        assert registry.get("openai", ModelTier.fast).model_name == "my-model"
        assert defaults[ModelTier.fast] != "my-model"  # the shared defaults are untouched

    def test_model_name_passed_straight_through(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        llm = registry.get("anthropic", model="claude-brand-new")
        assert llm.model_name == "claude-brand-new"
        assert registry.get("anthropic", model="claude-brand-new") is llm

    def test_tier_and_model_together_rejected(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        with pytest.raises(ValueError, match="not both"):
            registry.get("openai", ModelTier.fast, model="gpt-x")

    def test_unknown_tier_rejected(self, monkeypatch):
        with pytest.raises(ValueError):
            _registry_with_all_keys(monkeypatch).get("openai", "light")
        with pytest.raises(ValueError):
            _registry_with_all_keys(monkeypatch, model_tiers={"openai": {"light": "gpt-x"}})
