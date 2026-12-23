# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

# Third Party Library

# Private Library
from relay.llm.base import MAX_RETRIES
from relay.llm.providers.openrouter import OpenRouterLlm
from relay.llm.providers.openai import OpenAILlm
from relay.llm.schemas import LlmMessage, LlmRequest, LlmResponse, Role

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Helpers

def _llm(model_name="openai/gpt-4o-mini", base_url=None) -> OpenRouterLlm:
    with patch.object(OpenRouterLlm, "_create_client", return_value=MagicMock()):
        return OpenRouterLlm(api_key="fake-key", model_name=model_name, base_url=base_url)


def _request(**kwargs) -> LlmRequest:
    defaults = dict(messages=[LlmMessage(role=Role.user, content="Hello")])
    return LlmRequest(**(defaults | kwargs))


def _mock_generate_response(content="Hi there", model="openai/gpt-4o-mini", finish_reason="stop"):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.choices[0].finish_reason = finish_reason
    resp.model = model
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    resp.usage.total_tokens = 15
    resp.usage.completion_tokens_details = None
    return resp


class TestOpenRouterLlmInit:
    def test_model_provider_is_openrouter(self):
        # Must NOT inherit OpenAI's "openai" provider name.
        assert _llm().model_provider == "openrouter"

    def test_subclasses_openai(self):
        assert isinstance(_llm(), OpenAILlm)

    def test_default_base_url(self):
        assert _llm()._base_url == OpenRouterLlm.DEFAULT_BASE_URL

    def test_base_url_override(self):
        llm = _llm(base_url="https://proxy.example/api/v1")
        assert llm._base_url == "https://proxy.example/api/v1"


class TestOpenRouterClientWiring:
    def test_client_created_with_base_url(self):
        with patch("relay.llm.providers.openrouter.AsyncOpenAI") as mock_client:
            OpenRouterLlm(api_key="fake-key", model_name="openai/gpt-4o-mini")
        mock_client.assert_called_once_with(
            api_key="fake-key", base_url=OpenRouterLlm.DEFAULT_BASE_URL, max_retries=MAX_RETRIES
        )

    def test_client_created_with_custom_base_url(self):
        with patch("relay.llm.providers.openrouter.AsyncOpenAI") as mock_client:
            OpenRouterLlm(api_key="fake-key", base_url="https://proxy.example/api/v1")
        mock_client.assert_called_once_with(
            api_key="fake-key", base_url="https://proxy.example/api/v1", max_retries=MAX_RETRIES
        )


class TestOpenRouterGenerate:
    def test_generate_runs_through_inherited_pipeline(self):
        # OpenRouter overrides only __init__ and _create_client; the full generate path is
        # OpenAI's (tested in test_openai.py). One smoke test guards that the inheritance
        # wiring still produces a response through OpenRouter's client.
        llm = _llm()
        llm._client.chat.completions.create = AsyncMock(return_value=_mock_generate_response())
        response = asyncio.run(llm._generate(_request()))
        assert isinstance(response, LlmResponse)
