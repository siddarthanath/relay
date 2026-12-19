# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import os
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

# Third Party Library
import pytest

# Private Library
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


def _registry_with_all_keys(monkeypatch, **kwargs) -> LlmProviderRegistry:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "goog-fake")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")
    with ExitStack() as stack:
        for p in _patch_all_clients():
            stack.enter_context(p)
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
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry()
        assert isinstance(registry.get("openrouter"), OpenRouterLlm)

    def test_get_missing_provider_raises_key_error(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry()
        with pytest.raises(KeyError):
            registry.get("openai")

    def test_gemini_key_registers_as_google(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry()
        assert "google" in registry.available

    def test_gemini_key_does_not_register_twice(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "goog-fake")
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry()
        google_entries = [k for k in registry.available if k == "google"]
        assert len(google_entries) == 1  # exactly one, not two

    def test_model_names_passed_through(self, monkeypatch):
        registry = _registry_with_all_keys(
            monkeypatch,
            model_names={"anthropic": "claude-opus-4-6", "openai": "gpt-4o"},
        )
        assert registry.get("anthropic").model_name == "claude-opus-4-6"
        assert registry.get("openai").model_name == "gpt-4o"

    def test_env_file_loaded(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("ANTHROPIC_API_KEY=sk-from-file\n")
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry(env_file=env_file)
        assert "anthropic" in registry.available

    def test_env_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            LlmProviderRegistry(env_file=tmp_path / "missing.env")

    def test_env_file_does_not_overwrite_existing_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-shell")
        env_file = tmp_path / ".env"
        env_file.write_text("ANTHROPIC_API_KEY=sk-from-file\n")
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry(env_file=env_file)
        # setdefault semantics: the pre-existing shell value must win over the file value.
        assert os.environ["ANTHROPIC_API_KEY"] == "sk-from-shell"
        assert "anthropic" in registry.available

    def test_available_returns_list_of_provider_names(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        for entry in registry.available:
            assert isinstance(entry, str)
            assert entry in ("anthropic", "openai", "google", "openrouter")


_TIERS = {
    "anthropic": {
        ModelTier.light: "claude-haiku-4-5",
        ModelTier.standard: "claude-sonnet-4-5",
        ModelTier.powerful: "claude-opus-4-6",
    },
    "google": {ModelTier.light: "gemini-2.5-flash", ModelTier.powerful: "gemini-2.5-pro"},
    "openrouter": {"standard": "openai/gpt-4o-mini"},
}


class TestLlmProviderRegistryTiers:
    def test_tier_resolves_to_tier_model(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        assert registry.get("anthropic", ModelTier.light).model_name == "claude-haiku-4-5"
        assert registry.get("anthropic", ModelTier.powerful).model_name == "claude-opus-4-6"

    def test_tier_accepts_plain_string(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        assert registry.get("anthropic", "light").model_name == "claude-haiku-4-5"

    def test_tier_works_across_providers(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        assert registry.get("google", ModelTier.powerful).model_name == "gemini-2.5-pro"
        assert registry.get("openrouter", "standard").model_name == "openai/gpt-4o-mini"

    def test_tier_returns_correct_provider_type(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        assert isinstance(registry.get("google", ModelTier.light), GoogleLlm)

    def test_no_tier_defaults_to_standard(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        # anthropic configures a "standard" tier, so no-tier get() resolves to it.
        assert registry.get("anthropic").model_name == "claude-sonnet-4-5"

    def test_no_tier_falls_back_to_base_without_standard(self, monkeypatch):
        registry = _registry_with_all_keys(
            monkeypatch,
            model_names={"google": "gemini-default"},
            model_tiers=_TIERS,  # google has light/powerful but no standard
        )
        assert registry.get("google").model_name == "gemini-default"

    def test_unconfigured_tier_raises_key_error(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        with pytest.raises(KeyError):
            registry.get("openrouter", ModelTier.powerful)  # only "standard" configured

    def test_tier_without_provider_key_raises(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with ExitStack() as stack:
            for p in _patch_all_clients():
                stack.enter_context(p)
            registry = LlmProviderRegistry(model_tiers=_TIERS)
        with pytest.raises(KeyError):
            registry.get("anthropic", ModelTier.light)

    def test_tiers_for_lists_configured_tiers(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch, model_tiers=_TIERS)
        assert sorted(registry.tiers_for("anthropic")) == ["light", "powerful", "standard"]

    def test_tiers_for_empty_when_none_configured(self, monkeypatch):
        registry = _registry_with_all_keys(monkeypatch)
        assert registry.tiers_for("anthropic") == []
