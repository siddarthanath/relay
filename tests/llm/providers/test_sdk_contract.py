# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
import json
import socket
import ssl
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock

# Third Party Library
import pytest

# Private Library
from relay.llm import (
    AnthropicLlm, Effort, GoogleLlm, LlmMessage, LlmProviderRegistry, LlmRequest, OpenAILlm, OpenRouterLlm, Role,
)
from relay.llm.base import MAX_RETRIES, TIMEOUT_SECONDS
from relay.llm.errors import AuthError, BadRequestError, OverloadedError, ProviderError, RateLimitError, TimeoutError
from relay.llm.schemas import DEFAULT_MAX_TOKENS

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #
# These tests run the real SDK clients and fake only the network, so they catch any mismatch
# between Relay and an SDK (method names, retries, paging) that a mocked client would accept.

PROVIDERS = [OpenAILlm, OpenRouterLlm, AnthropicLlm, GoogleLlm]
OPENAI_LIKE = [OpenAILlm, OpenRouterLlm]
SSL_CONTEXT = ssl.create_default_context()  # slow to build, so every client shares one


@pytest.fixture
def network(monkeypatch):
    """Answer every SDK request with ``network.reply`` and record it in ``network.requests``.

    Newer SDKs use httpx2 and older ones httpx, so both are faked. A reply is ``(status, options)``
    for the library's Response class, or the name of a library exception to raise.
    """
    net = SimpleNamespace(requests=[], reply=None)

    def fake(library):
        async def handle(_transport, request):
            await request.aread()
            net.requests.append(request)
            reply = net.reply(request)
            if isinstance(reply, str):
                raise getattr(library, reply)("boom")
            status, options = reply
            return library.Response(status, **options)

        return handle

    def no_real_traffic(*_args, **_kwargs):
        raise AssertionError("a test tried to reach the real network")

    for name in ("httpx", "httpx2"):
        if find_spec(name):
            library = import_module(name)
            monkeypatch.setattr(library.AsyncHTTPTransport, "handle_async_request", fake(library))
    monkeypatch.setattr(ssl, "create_default_context", lambda *_args, **_kwargs: SSL_CONTEXT)
    monkeypatch.setattr(socket, "getaddrinfo", no_real_traffic)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())  # no real retry delays
    return net


def _llm(cls):
    return cls(api_key="fake-key", model_name="some-model")


def _request(**kwargs) -> LlmRequest:
    return LlmRequest(messages=[LlmMessage(role=Role.user, content="Hello")], **kwargs)


def _error(status):
    body = {"error": {"message": "boom", "code": status, "status": "X"}}
    return lambda _request: (status, {"json": body, "headers": {"retry-after-ms": "1"}})


def _success(cls, text="Hi"):
    """A minimal success in the provider's wire format; ``text=None`` means no visible output."""
    if cls in OPENAI_LIKE:
        body = {
            "id": "1", "object": "chat.completion", "created": 1, "model": "some-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
    elif cls is AnthropicLlm:
        thinking = {"type": "thinking", "thinking": "hmm", "signature": "s"}
        body = {
            "id": "1", "type": "message", "role": "assistant", "model": "some-model", "stop_reason": "end_turn",
            "content": [thinking] + ([{"type": "text", "text": text}] if text else []),
            "usage": {"input_tokens": 1, "output_tokens": 2},
        }
    else:
        parts = [{"text": text}] if text else []
        body = {
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": parts}}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3},
        }
    return lambda _request: (200, {"json": body})


async def _stream(llm):
    return [chunk async for chunk in await llm.generate(_request(), stream=True)]


@pytest.mark.parametrize("cls", PROVIDERS)
class TestGenerate:
    def test_success(self, cls, network):
        network.reply = _success(cls)
        response = asyncio.run(_llm(cls).generate(_request()))
        assert response.content == "Hi"
        assert response.usage.total_tokens == 3

    def test_no_visible_text_is_empty_string(self, cls, network):
        network.reply = _success(cls, text=None)
        assert asyncio.run(_llm(cls).generate(_request())).content == ""

    def test_temperature_sent_only_when_set(self, cls, network):
        network.reply = _success(cls)
        llm = _llm(cls)

        async def _run():
            await llm.generate(_request())
            await llm.generate(_request(temperature=0.0))

        asyncio.run(_run())
        default, explicit = (r.content.decode() for r in network.requests)
        assert "temperature" not in default
        assert "temperature" in explicit


@pytest.mark.parametrize("cls", PROVIDERS)
class TestRetries:
    def test_gives_up_after_max_retries(self, cls, network):
        network.reply = _error(429)
        with pytest.raises(RateLimitError):
            asyncio.run(_llm(cls).generate(_request()))
        assert len(network.requests) == 1 + MAX_RETRIES

    def test_recovers_after_a_failure(self, cls, network):
        network.reply = lambda r: (_error(503) if len(network.requests) == 1 else _success(cls))(r)
        assert asyncio.run(_llm(cls).generate(_request())).content == "Hi"

    def test_stream_is_retried_and_error_mapped(self, cls, network):
        network.reply = _error(429)
        with pytest.raises(RateLimitError):
            asyncio.run(_stream(_llm(cls)))
        assert len(network.requests) == 1 + MAX_RETRIES

    def test_auth_error_not_retried(self, cls, network):
        network.reply = _error(401)
        with pytest.raises(AuthError):
            asyncio.run(_llm(cls).generate(_request()))
        assert len(network.requests) == 1


@pytest.mark.parametrize("cls", PROVIDERS)
@pytest.mark.parametrize(("failure", "expected"), [("ReadTimeout", TimeoutError), ("ConnectError", ProviderError)])
class TestNetworkFailures:
    def test_generate(self, cls, failure, expected, network):
        network.reply = lambda _request: failure
        with pytest.raises(expected):
            asyncio.run(_llm(cls).generate(_request()))

    def test_stream(self, cls, failure, expected, network):
        network.reply = lambda _request: failure
        with pytest.raises(expected):
            asyncio.run(_stream(_llm(cls)))


@pytest.mark.parametrize("cls", PROVIDERS)
class TestContextManager:
    def test_closes_client(self, cls, network):
        network.reply = _success(cls)
        llm = _llm(cls)

        async def _run():
            async with llm as entered:
                assert entered is llm
                await llm.generate(_request())
            with pytest.raises(Exception):
                await llm.generate(_request())

        asyncio.run(_run())
        assert len(network.requests) == 1  # nothing reached the network after close

    def test_does_not_swallow_exceptions(self, cls, network):
        async def _run():
            async with _llm(cls):
                raise ValueError("caller bug")

        with pytest.raises(ValueError, match="caller bug"):
            asyncio.run(_run())

    def test_stays_open_until_the_last_user_leaves(self, cls, network):
        network.reply = _success(cls)
        llm = _llm(cls)

        async def _run():
            async with llm:
                async with llm:
                    pass
                assert (await llm.generate(_request())).content == "Hi"
            assert llm.closed

        asyncio.run(_run())


@pytest.mark.parametrize("provider", ["openai", "openrouter", "anthropic", "google"])
def test_registry_replaces_a_closed_client(provider, network, monkeypatch):
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "fake-key")
    registry = LlmProviderRegistry()
    network.reply = _success(type(registry.get(provider)))

    async def _run():
        for _ in range(2):
            async with registry.get(provider) as llm:
                assert registry.get(provider) is llm  # still shared while open
                assert (await llm.generate(_request())).content == "Hi"

    asyncio.run(_run())


@pytest.mark.parametrize("cls", PROVIDERS)
class TestListModels:
    def test_sorted_across_pages(self, cls, network):
        def reply(_request):
            first = len(network.requests) == 1
            if cls in OPENAI_LIKE:  # not paged
                models = [{"id": i, "object": "model", "created": 1, "owned_by": "x"} for i in ("b", "a")]
                body = {"object": "list", "data": models}
            elif cls is AnthropicLlm:
                model_id = "b" if first else "a"
                model = {"id": model_id, "type": "model", "display_name": "x", "created_at": "2025-01-01T00:00:00Z"}
                body = {"data": [model], "has_more": first, "first_id": model_id, "last_id": model_id}
            else:
                body = {"models": [{"name": "models/b" if first else "models/a"}]}
                if first:
                    body["nextPageToken"] = "next"
            return (200, {"json": body})

        network.reply = reply
        assert asyncio.run(_llm(cls).list_models()) == ["a", "b"]

    def test_errors_are_mapped(self, cls, network):
        network.reply = _error(401)
        with pytest.raises(AuthError):
            asyncio.run(_llm(cls).list_models())


def test_anthropic_sampling_reaches_the_request_body(network):
    network.reply = _success(AnthropicLlm)
    asyncio.run(_llm(AnthropicLlm).generate(_request(temperature=0.5, top_p=0.9, top_k=40)))
    body = json.loads(network.requests[0].content)
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.5, 0.9, 40)


@pytest.mark.parametrize("cls", OPENAI_LIKE)
def test_stream_skips_chunks_without_choices(cls, network):
    def chunk(choices):
        body = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": choices}
        return f"data: {json.dumps(body)}\n\n"

    text = chunk([{"index": 0, "delta": {"content": "Hi"}}]) + chunk([]) + "data: [DONE]\n\n"
    network.reply = lambda _r: (200, {"text": text, "headers": {"content-type": "text/event-stream"}})
    assert asyncio.run(_stream(_llm(cls))) == ["Hi"]


@pytest.mark.parametrize(("cls", "sent", "absent"), [
    (OpenAILlm, "max_completion_tokens", "max_tokens"),
    (OpenRouterLlm, "max_tokens", "max_completion_tokens"),
])
def test_output_cap_parameter_name(cls, sent, absent, network):
    network.reply = _success(cls)
    asyncio.run(_llm(cls).generate(_request()))
    body = json.loads(network.requests[0].content)
    assert body[sent] == DEFAULT_MAX_TOKENS
    assert absent not in body


class TestEffort:
    """Effort in each provider's own wire format."""

    @staticmethod
    def _body(cls, network, **kwargs):
        network.reply = _success(cls)
        asyncio.run(_llm(cls).generate(_request(**kwargs)))
        return json.loads(network.requests[0].content)

    @pytest.mark.parametrize("effort", [Effort.low, Effort.medium, Effort.high])
    def test_levels(self, effort, network):
        level = effort.value
        assert self._body(OpenAILlm, network, effort=effort)["reasoning_effort"] == level
        network.requests.clear()
        assert self._body(OpenRouterLlm, network, effort=effort)["reasoning"] == {"effort": level}
        network.requests.clear()
        body = self._body(AnthropicLlm, network, effort=effort)
        assert (body["thinking"], body["output_config"]) == ({"type": "adaptive"}, {"effort": level})
        network.requests.clear()
        config = self._body(GoogleLlm, network, effort=effort)["generationConfig"]
        assert config["thinkingConfig"] == {"thinking_level": level.upper()}

    def test_none_turns_thinking_off(self, network):
        assert self._body(OpenAILlm, network, effort=Effort.none)["reasoning_effort"] == "none"
        network.requests.clear()
        assert self._body(OpenRouterLlm, network, effort=Effort.none)["reasoning"] == {"effort": "none"}
        network.requests.clear()
        body = self._body(AnthropicLlm, network, effort=Effort.none)
        assert body["thinking"] == {"type": "disabled"}
        assert "output_config" not in body

    def test_google_rejects_none_before_sending(self, network):
        with pytest.raises(BadRequestError, match="cannot turn thinking off"):
            self._body(GoogleLlm, network, effort=Effort.none)
        assert network.requests == []

    @pytest.mark.parametrize("cls", PROVIDERS)
    def test_nothing_sent_when_unset(self, cls, network):
        body = json.dumps(self._body(cls, network))
        assert not any(word in body for word in ("reasoning", "thinking", "effort"))

    def test_anthropic_effort_and_schema_share_output_config(self, network):
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        network.reply = _success(AnthropicLlm, text='{"n": 1}')
        request = _request(effort=Effort.low, structured_output_schema=schema)
        assert asyncio.run(_llm(AnthropicLlm).generate(request)).structured == {"n": 1}
        assert set(json.loads(network.requests[0].content)["output_config"]) == {"effort", "format"}


@pytest.mark.parametrize(("cls", "usage"), [
    (OpenAILlm, {"completion_tokens": 9, "total_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 7}}),
    (OpenRouterLlm, {"completion_tokens": 9, "total_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 7}}),
    (AnthropicLlm, {"output_tokens": 9, "output_tokens_details": {"thinking_tokens": 7}}),
    (GoogleLlm, {"candidatesTokenCount": 2, "thoughtsTokenCount": 7, "totalTokenCount": 10}),
])
def test_thinking_tokens_are_separate_from_visible_output(cls, usage, network):
    status, options = _success(cls)(None)
    options["json"]["usageMetadata" if cls is GoogleLlm else "usage"].update(usage)
    network.reply = lambda _request: (status, options)
    result = asyncio.run(_llm(cls).generate(_request())).usage
    assert (result.prompt_tokens, result.completion_tokens, result.thinking_tokens, result.total_tokens) == (1, 2, 7, 10)


@pytest.mark.parametrize("cls", PROVIDERS)
class TestRequestBasics:
    def test_system_prompt_and_messages_all_sent(self, cls, network):
        network.reply = _success(cls)
        messages = [LlmMessage(role=Role.system, content="Rule B"), LlmMessage(role=Role.user, content="Hello")]
        asyncio.run(_llm(cls).generate(LlmRequest(system_prompt="Rule A", messages=messages)))
        body = network.requests[0].content.decode()
        assert body.count("Rule A") == body.count("Rule B") == 1

    def test_has_a_timeout(self, cls, network):
        network.reply = _success(cls)
        asyncio.run(_llm(cls).generate(_request()))
        assert network.requests[0].extensions["timeout"]["read"] == TIMEOUT_SECONDS

    def test_large_max_tokens_accepted_without_streaming(self, cls, network):
        network.reply = _success(cls)
        assert asyncio.run(_llm(cls).generate(_request(max_tokens=64_000))).content == "Hi"

    @pytest.mark.parametrize("stream", [False, True])
    def test_missing_model_name_rejected_before_sending(self, cls, stream, network):
        with pytest.raises(BadRequestError, match="model name"):
            asyncio.run(cls(api_key="fake-key").generate(_request(), stream=stream))
        assert network.requests == []


# What pydantic generates for nested models, optional fields and constants, plus integer enums.
RICH_SCHEMA = {
    "type": "object",
    "$defs": {"Item": {"type": "object", "properties": {"n": {"type": "integer", "enum": [0, 1]}}, "required": ["n"]}},
    "properties": {
        "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "version": {"type": "integer", "const": 1},
    },
    "required": ["items", "note", "version"],
    "additionalProperties": False,
}


@pytest.mark.parametrize("cls", PROVIDERS)
class TestStructuredOutput:
    def test_rich_schema(self, cls, network):
        data = {"items": [{"n": 1}], "note": None, "version": 1}
        network.reply = _success(cls, text=json.dumps(data))
        response = asyncio.run(_llm(cls).generate(_request(structured_output_schema=RICH_SCHEMA)))
        assert response.structured == data

    def test_top_level_list(self, cls, network):
        network.reply = _success(cls, text="[1, 2]")
        schema = {"type": "array", "items": {"type": "integer"}}
        assert asyncio.run(_llm(cls).generate(_request(structured_output_schema=schema))).structured == [1, 2]

    def test_cut_off_output_says_why(self, cls, network):
        network.reply = _success(cls, text='{"items": ')
        with pytest.raises(BadRequestError, match=r"(?i)finish reason: (stop|end_turn)"):
            asyncio.run(_llm(cls).generate(_request(structured_output_schema=RICH_SCHEMA)))


@pytest.mark.parametrize(("cls", "event", "expected"), [
    (OpenAILlm, 'data: {"error": {"message": "boom", "type": "server_error", "code": "server_error"}}', ProviderError),
    (OpenRouterLlm, 'data: {"error": {"message": "boom", "code": 429}}', RateLimitError),
    (AnthropicLlm, 'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "boom"}}',
     OverloadedError),
    (GoogleLlm, 'data: {"error": {"message": "boom", "code": 503, "status": "UNAVAILABLE"}}', OverloadedError),
])
def test_error_in_the_middle_of_a_stream_is_typed(cls, event, expected, network):
    network.reply = lambda _r: (200, {"text": f"{event}\n\n", "headers": {"content-type": "text/event-stream"}})
    with pytest.raises(expected):
        asyncio.run(_stream(_llm(cls)))


def test_google_invalid_key_is_an_auth_error(network):
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]
    error = {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT", "details": details}
    network.reply = lambda _request: (400, {"json": {"error": error}})
    with pytest.raises(AuthError):
        asyncio.run(_llm(GoogleLlm).generate(_request()))


@pytest.mark.parametrize(("body", "expected"), [
    ({"error": {"message": "upstream busy", "code": 503}}, OverloadedError),
    ({"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": []}, ProviderError),
])
def test_openrouter_success_status_without_choices(body, expected, network):
    network.reply = lambda _request: (200, {"json": body})
    with pytest.raises(expected):
        asyncio.run(_llm(OpenRouterLlm).generate(_request()))


def test_openrouter_missing_usage_is_zero(network):
    status, options = _success(OpenRouterLlm)(None)
    del options["json"]["usage"]
    network.reply = lambda _request: (status, options)
    assert asyncio.run(_llm(OpenRouterLlm).generate(_request())).usage.total_tokens == 0
