# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from importlib import import_module
from typing import TYPE_CHECKING

# Private Library
if TYPE_CHECKING:
    from relay.llm.providers.anthropic import AnthropicLlm as AnthropicLlm
    from relay.llm.providers.google import GoogleLlm as GoogleLlm
    from relay.llm.providers.openai import OpenAILlm as OpenAILlm
    from relay.llm.providers.openrouter import OpenRouterLlm as OpenRouterLlm

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Provider class -> (its module, the extra that installs its SDK).
_PROVIDER_CLASSES = {
    "AnthropicLlm": ("anthropic", "anthropic"),
    "GoogleLlm": ("google", "google"),
    "OpenAILlm": ("openai", "openai"),
    "OpenRouterLlm": ("openrouter", "openai"),
}


def __getattr__(name: str):
    """Import a provider class on first use, so only the SDKs in use need to be installed."""
    if name not in _PROVIDER_CLASSES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    provider, extra = _PROVIDER_CLASSES[name]
    try:
        module = import_module(f"{__name__}.{provider}")
    except ImportError as exc:
        raise ImportError(
            f"The '{provider}' provider needs the '{extra}' extra: install relay[{extra}]"
        ) from exc
    return getattr(module, name)
