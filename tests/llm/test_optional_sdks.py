# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import subprocess
import sys

# Third Party Library
import pytest

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

SDK_MODULES = {"anthropic": "anthropic", "google": "google.genai", "openai": "openai"}
PROVIDER_EXTRAS = {"anthropic": "anthropic", "google": "google", "openai": "openai", "openrouter": "openai"}

# Runs in a fresh interpreter, because this one has already imported every SDK.
# None in sys.modules makes Python treat a module as not installed.
SCRIPT = """
import sys
for module in sys.argv[2:]:
    sys.modules[module] = None
from relay.llm import *
from relay.llm import LlmProviderFactory
print(type(LlmProviderFactory.create(sys.argv[1], "fake-key")).__name__)
"""


def _create_without(provider: str, missing: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", SCRIPT, provider, *missing], capture_output=True, text=True)


@pytest.mark.parametrize("provider, extra", PROVIDER_EXTRAS.items())
class TestOptionalSdks:
    def test_provider_works_with_only_its_own_sdk(self, provider, extra):
        others = [module for name, module in SDK_MODULES.items() if name != extra]
        result = _create_without(provider, others)
        assert result.returncode == 0, result.stderr

    def test_missing_sdk_names_the_extra_to_install(self, provider, extra):
        result = _create_without(provider, [SDK_MODULES[extra]])
        assert result.returncode != 0
        assert f"ImportError: The '{provider}' provider needs the '{extra}' extra" in result.stderr


def test_unknown_name_is_still_an_import_error():
    with pytest.raises(ImportError, match="cannot import name"):
        from relay.llm import NoSuchLlm  # noqa: F401
