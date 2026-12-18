# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

# Third Party Library
import pytest

# Private Library
from relay.llm.providers.openrouter import OpenRouterLlm
from relay.llm.providers.openai import OpenAILlm
from relay.llm.schemas import LlmMessage, LlmRequest, LlmResponse, Role, ImagePart
from relay.llm.errors import BadRequestError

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
    return resp


SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "required": ["score"],
    "additionalProperties": False,
}


class TestOpenRouterLlmInit:
    def test_model_provider_is_openrouter(self):
        # Must NOT inherit OpenAI's "openai" provider name.
        assert _llm().model_provider == "openrouter"

    def test_model_name_set(self):
        assert _llm("anthropic/claude-3.5-sonnet").model_name == "anthropic/claude-3.5-sonnet"

    def test_model_name_none(self):
        assert _llm(model_name=None).model_name is None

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
            api_key="fake-key", base_url=OpenRouterLlm.DEFAULT_BASE_URL
        )

    def test_client_created_with_custom_base_url(self):
        with patch("relay.llm.providers.openrouter.AsyncOpenAI") as mock_client:
            OpenRouterLlm(api_key="fake-key", base_url="https://proxy.example/api/v1")
        mock_client.assert_called_once_with(
            api_key="fake-key", base_url="https://proxy.example/api/v1"
        )


class TestOpenRouterInheritsOpenAIBehaviour:
    def test_convert_messages_inherited(self):
        llm = _llm()
        result = llm._convert_messages([LlmMessage(role=Role.user, content="Hello")])
        assert result == [{"role": "user", "content": "Hello"}]

    def test_image_conversion_inherited(self):
        llm = _llm()
        msg = LlmMessage(role=Role.user, content=[ImagePart(mime_type="image/png", data="YWJj")])
        result = llm._convert_messages([msg])
        assert result == [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}],
        }]

    def test_structured_output_kwargs_inherited(self):
        llm = _llm()
        kwargs = llm._build_kwargs(_request(structured_output_schema=SCHEMA))
        assert kwargs["response_format"]["type"] == "json_schema"
        assert kwargs["response_format"]["json_schema"]["schema"] == SCHEMA


class TestOpenRouterGenerate:
    def test_returns_llm_response(self):
        llm = _llm()
        llm._client.chat.completions.create = AsyncMock(return_value=_mock_generate_response())
        response = asyncio.run(llm._generate(_request()))
        assert isinstance(response, LlmResponse)

    def test_usage_mapped(self):
        llm = _llm()
        llm._client.chat.completions.create = AsyncMock(return_value=_mock_generate_response())
        response = asyncio.run(llm._generate(_request()))
        assert response.usage.total_tokens == 15

    def test_structured_populated_and_validated(self):
        llm = _llm()
        llm._client.chat.completions.create = AsyncMock(
            return_value=_mock_generate_response(content='{"score": 7}')
        )
        response = asyncio.run(llm._generate(_request(structured_output_schema=SCHEMA)))
        assert response.structured == {"score": 7}

    def test_non_conforming_raises_bad_request(self):
        llm = _llm()
        llm._client.chat.completions.create = AsyncMock(
            return_value=_mock_generate_response(content='{"score": "high"}')
        )
        with pytest.raises(BadRequestError):
            asyncio.run(llm._generate(_request(structured_output_schema=SCHEMA)))
