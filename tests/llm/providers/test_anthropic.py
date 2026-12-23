# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

# Third Party Library
import pytest
import httpx
import anthropic

# Private Library
from relay.llm.providers.anthropic import AnthropicLlm
from relay.llm.schemas import LlmMessage, LlmRequest, LlmResponse, Role, ImagePart, DEFAULT_MAX_TOKENS
from relay.llm.errors import RateLimitError, AuthError, OverloadedError, BadRequestError, ProviderError

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Helpers

async def _aiter(*items):
    for item in items:
        yield item


async def _collect(gen):
    return [item async for item in gen]


def _llm(model_name="claude-opus-4-6") -> AnthropicLlm:
    with patch.object(AnthropicLlm, "_create_client", return_value=MagicMock()):
        return AnthropicLlm(api_key="fake-key", model_name=model_name)


def _request(**kwargs) -> LlmRequest:
    defaults = dict(messages=[LlmMessage(role=Role.user, content="Hello")])
    return LlmRequest(**(defaults | kwargs))


def _mock_generate_response(content="Hi there", model="claude-opus-4-6", stop_reason="end_turn"):
    resp = MagicMock()
    resp.content = [MagicMock(type="text", text=content)]
    resp.model = model
    resp.stop_reason = stop_reason
    resp.usage = anthropic.types.Usage(input_tokens=10, output_tokens=5)
    return resp


class TestAnthropicLlmInit:
    def test_model_provider_set(self):
        llm = _llm()
        assert llm.model_provider == "anthropic"


class TestSdkAnthropicConvertMessages:
    def test_user_message_included(self):
        llm = _llm()
        msgs = [LlmMessage(role=Role.user, content="Hello")]
        result = llm._convert_messages(msgs)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_assistant_message_included(self):
        llm = _llm()
        msgs = [LlmMessage(role=Role.assistant, content="Hi")]
        result = llm._convert_messages(msgs)
        assert result == [{"role": "assistant", "content": "Hi"}]

    def test_system_message_excluded(self):
        llm = _llm()
        msgs = [
            LlmMessage(role=Role.system, content="You are helpful."),
            LlmMessage(role=Role.user, content="Hello"),
        ]
        result = llm._convert_messages(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "user"

    def test_empty_messages(self):
        llm = _llm()
        assert llm._convert_messages([]) == []

    def test_mixed_messages_order_preserved(self):
        llm = _llm()
        msgs = [
            LlmMessage(role=Role.user, content="First"),
            LlmMessage(role=Role.assistant, content="Second"),
            LlmMessage(role=Role.user, content="Third"),
        ]
        result = llm._convert_messages(msgs)
        assert [r["content"] for r in result] == ["First", "Second", "Third"]


class TestSdkAnthropicPayload:
    def test_includes_messages(self):
        llm = _llm()
        request = _request()
        kwargs = llm._payload(request)
        assert "messages" in kwargs

    def test_system_prompt_included_when_set(self):
        llm = _llm()
        request = _request(system_prompt="Be concise.")
        kwargs = llm._payload(request)
        assert kwargs["system"] == "Be concise."

    def test_system_prompt_absent_when_not_set(self):
        llm = _llm()
        kwargs = llm._payload(_request())
        assert "system" not in kwargs

    def test_max_tokens_uses_request_default(self):
        # Anthropic no longer carries its own fallback; the request's bounded default flows through.
        llm = _llm()
        kwargs = llm._payload(_request())
        assert kwargs["max_tokens"] == DEFAULT_MAX_TOKENS

    def test_max_tokens_used_when_set(self):
        llm = _llm()
        kwargs = llm._payload(_request(max_tokens=512))
        assert kwargs["max_tokens"] == 512


class TestSdkAnthropicGenerate:
    def test_maps_response_fields(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(
            return_value=_mock_generate_response(content="Answer", model="claude-opus-4-6", stop_reason="end_turn")
        )
        response = asyncio.run(llm._generate(_request()))
        assert isinstance(response, LlmResponse)
        assert response.content == "Answer"
        assert response.model == "claude-opus-4-6"
        assert response.finish_reason == "end_turn"

    def test_usage_mapped(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(return_value=_mock_generate_response())
        response = asyncio.run(llm._generate(_request()))
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 5
        assert response.usage.total_tokens == 15


SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "required": ["score"],
    "additionalProperties": False,
}


def _status_error(status: int) -> anthropic.APIStatusError:
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIStatusError("boom", response=httpx.Response(status, request=req), body=None)


class TestSdkAnthropicStructuredOutput:
    def test_schema_sent_as_output_format(self):
        kwargs = _llm()._payload(_request(structured_output_schema=SCHEMA))
        assert kwargs["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}
        assert "tool_choice" not in kwargs  # current Claude models reject a forced tool

    def test_schema_closed_as_claude_requires(self):
        open_schema = {name: value for name, value in SCHEMA.items() if name != "additionalProperties"}
        kwargs = _llm()._payload(_request(structured_output_schema=open_schema))
        assert kwargs["output_config"]["format"]["schema"]["additionalProperties"] is False
        assert "additionalProperties" not in open_schema  # the caller's schema is untouched

    def test_unsupported_schema_raises_bad_request(self):
        with pytest.raises(BadRequestError):
            _llm()._payload(_request(structured_output_schema={"type": "object", "properties": {"a": {}}}))

    def test_no_output_config_without_schema_or_effort(self):
        assert "output_config" not in _llm()._payload(_request())

    def test_structured_populated_and_validated(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(return_value=_mock_generate_response('{"score": 7}'))
        response = asyncio.run(llm._generate(_request(structured_output_schema=SCHEMA)))
        assert response.structured == {"score": 7}
        assert json.loads(response.content) == {"score": 7}

    def test_structured_none_without_schema(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(return_value=_mock_generate_response())
        response = asyncio.run(llm._generate(_request()))
        assert response.structured is None

    def test_non_conforming_raises_bad_request(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(return_value=_mock_generate_response('{"score": "high"}'))
        with pytest.raises(BadRequestError):
            asyncio.run(llm._generate(_request(structured_output_schema=SCHEMA)))

    def test_non_json_raises_bad_request(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(return_value=_mock_generate_response())
        with pytest.raises(BadRequestError):
            asyncio.run(llm._generate(_request(structured_output_schema=SCHEMA)))


class TestSdkAnthropicImageConversion:
    def test_image_part_native_shape(self):
        llm = _llm()
        msg = LlmMessage(role=Role.user, content=[ImagePart(mime_type="image/png", data="YWJj")])
        result = llm._convert_messages([msg])
        assert result == [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "YWJj"},
            }],
        }]

    def test_mixed_text_and_image(self):
        llm = _llm()
        msg = LlmMessage(role=Role.user, content=[{"type": "text", "text": "look"}, {"type": "image", "mime_type": "image/jpeg", "data": "AAAA"}])
        blocks = llm._convert_messages([msg])[0]["content"]
        assert blocks[0] == {"type": "text", "text": "look"}
        assert blocks[1]["type"] == "image"


class TestSdkAnthropicErrorMapping:
    def test_429_maps_to_rate_limit(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(side_effect=_status_error(429))
        with pytest.raises(RateLimitError):
            asyncio.run(llm._generate(_request()))

    def test_401_maps_to_auth(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(side_effect=_status_error(401))
        with pytest.raises(AuthError):
            asyncio.run(llm._generate(_request()))

    def test_529_maps_to_overloaded(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(side_effect=_status_error(529))
        with pytest.raises(OverloadedError):
            asyncio.run(llm._generate(_request()))

    def test_400_maps_to_bad_request(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(side_effect=_status_error(400))
        with pytest.raises(BadRequestError):
            asyncio.run(llm._generate(_request()))

    def test_500_maps_to_provider_error(self):
        llm = _llm()
        llm._client.messages.create = AsyncMock(side_effect=_status_error(500))
        with pytest.raises(ProviderError):
            asyncio.run(llm._generate(_request()))


class TestSdkAnthropicStream:
    def test_yields_text_chunks(self):
        llm = _llm()
        mock_stream_obj = MagicMock()
        mock_stream_obj.text_stream = _aiter("Hello", " world")
        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_stream_obj)
        mock_cm.__aexit__ = AsyncMock(return_value=False)
        llm._client.messages.stream.return_value = mock_cm

        chunks = asyncio.run(_collect(llm._stream(_request())))
        assert chunks == ["Hello", " world"]

    def test_stream_via_generate(self):
        llm = _llm()
        mock_stream_obj = MagicMock()
        mock_stream_obj.text_stream = _aiter("Hi")
        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_stream_obj)
        mock_cm.__aexit__ = AsyncMock(return_value=False)
        llm._client.messages.stream.return_value = mock_cm

        async def _run():
            gen = await llm.generate(_request(), stream=True)
            return [c async for c in gen]

        chunks = asyncio.run(_run())
        assert chunks == ["Hi"]
