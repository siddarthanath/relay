# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from collections.abc import AsyncIterator

# Third Party Library
import anthropic
from anthropic import AsyncAnthropic

# Private Library
from relay.llm.base import BaseLlm, MAX_RETRIES, TIMEOUT_SECONDS
from relay.llm.schemas import Effort, LlmMessage, LlmRequest, LlmResponse, Usage, Role, ImagePart
from relay.llm.errors import BadRequestError
from relay.utils.http import HTTP_CONNECTION_ERRORS, HTTP_TIMEOUT_ERRORS

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

class AnthropicLlm(BaseLlm):
    """Anthropic Claude LLM provider implementation."""

    _TIMEOUT_ERRORS = (anthropic.APITimeoutError, *HTTP_TIMEOUT_ERRORS)
    _STATUS_ERRORS = (anthropic.APIStatusError,)
    _CONNECTION_ERRORS = (anthropic.APIConnectionError, *HTTP_CONNECTION_ERRORS)

    # An error in the middle of a stream arrives under the stream's own 200 status, so only its
    # type says what went wrong.
    _STATUS_BY_ERROR_TYPE = {
        "invalid_request_error": 400,
        "authentication_error": 401,
        "permission_error": 403,
        "rate_limit_error": 429,
        "overloaded_error": 529,
    }

    def __init__(self, api_key: str, model_name: str | None = None) -> None:
        super().__init__("anthropic", api_key, model_name)

    def _create_client(self, api_key: str):
        # An explicit timeout also stops the SDK refusing large max_tokens without streaming.
        return AsyncAnthropic(api_key=api_key, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS)

    def _status_code(self, exc: Exception) -> int | None:
        status = super()._status_code(exc)
        if status == 200 and isinstance(exc.body, dict):
            return self._STATUS_BY_ERROR_TYPE.get((exc.body.get("error") or {}).get("type"))
        return status

    async def _call(self, request: LlmRequest):
        return await self._client.messages.create(**self._payload(request))

    async def _raw_stream(self, request: LlmRequest) -> AsyncIterator[str]:
        async with self._client.messages.stream(**self._payload(request)) as stream:
            async for text in stream.text_stream:
                yield text

    def _to_response(self, raw, request: LlmRequest) -> LlmResponse:
        # Text is not always the first block, and there may be none (e.g. budget exhausted).
        content = "".join(block.text for block in raw.content if block.type == "text")
        structured = None
        if request.structured_output_schema is not None:
            # The json_schema output format returns the JSON as the message text.
            structured = self._parse_structured_text(
                content, request.structured_output_schema, raw.stop_reason
            )
        return LlmResponse(
            content=content,
            model=raw.model,
            finish_reason=raw.stop_reason,
            usage=self._usage(raw.usage),
            structured=structured,
        )

    @staticmethod
    def _usage(um) -> Usage:
        """Build typed usage from Anthropic's ``usage`` object.

        Anthropic reports no total, so it is summed. It counts thinking inside
        ``output_tokens``, so that is split out here. The breakdown is read from a dump
        because older SDKs have no typed field for it.
        """
        details = um.model_dump().get("output_tokens_details") or {}
        thinking = details.get("thinking_tokens") or 0
        return Usage(
            prompt_tokens=um.input_tokens,
            completion_tokens=um.output_tokens - thinking,
            total_tokens=um.input_tokens + um.output_tokens,
            thinking_tokens=thinking,
        )

    @staticmethod
    def _output_schema(schema: dict) -> dict:
        """Adapt a JSON schema to the subset Claude accepts.

        The SDK moves unsupported constraints into descriptions; Relay still validates the
        response against the caller's original schema.
        """
        try:
            return anthropic.transform_schema(schema)
        except (ValueError, AssertionError) as e:
            raise BadRequestError(f"Claude does not support this structured_output_schema: {e}") from e

    def _payload(self, request: LlmRequest) -> dict:
        kwargs = {
            **self._base_kwargs(request),
            "messages": self._convert_messages(request.messages),
        }
        if system := self._system_text(request):
            kwargs["system"] = system
        # Newer SDKs dropped the sampling arguments, though some models still accept them, so
        # they go in the request body. A model that does not accept them answers with a 400.
        kwargs.pop("temperature", None)
        sampling = {"temperature": request.temperature, "top_p": request.top_p, "top_k": request.top_k}
        sampling = {name: value for name, value in sampling.items() if value is not None}
        if sampling:
            kwargs["extra_body"] = sampling
        output_config = {}
        if request.effort is Effort.none:
            kwargs["thinking"] = {"type": "disabled"}
        elif request.effort is not None:
            # Some models only think when asked to, so effort alone would not be enough.
            kwargs["thinking"] = {"type": "adaptive"}
            output_config["effort"] = request.effort.value
        if request.structured_output_schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": self._output_schema(request.structured_output_schema),
            }
        if output_config:
            kwargs["output_config"] = output_config
        return kwargs

    def _convert_messages(self, messages: list[LlmMessage]) -> list[dict]:
        # System messages go in the top-level system param (see _system_text) - exclude here.
        converted: list[dict] = []
        for msg in messages:
            if msg.role == Role.system:
                continue
            # Plain-string messages keep the original string-content shape (backward-compat);
            # multimodal messages emit Anthropic's native content-block list.
            if isinstance(msg.content, str):
                converted.append({"role": msg.role.value, "content": msg.content})
            else:
                converted.append({"role": msg.role.value, "content": self._content_parts(msg)})
        return converted

    def _content_parts(self, msg: LlmMessage) -> list[dict]:
        blocks: list[dict] = []
        for part in self._parts(msg):
            if isinstance(part, ImagePart):
                # Anthropic image block: base64 source with media_type + data.
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": part.mime_type, "data": part.data},
                })
            else:
                blocks.append({"type": "text", "text": part.text})
        return blocks

    async def _list_models(self) -> list[str]:
        return [m.id async for m in self._client.models.list()]
