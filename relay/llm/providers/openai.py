# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from collections.abc import AsyncIterator

# Third Party Library
import openai
from openai import AsyncOpenAI

# Private Library
from relay.llm.base import BaseLlm, MAX_RETRIES, TIMEOUT_SECONDS
from relay.llm.schemas import Effort, LlmMessage, LlmRequest, LlmResponse, Usage, ImagePart
from relay.utils.http import HTTP_CONNECTION_ERRORS, HTTP_TIMEOUT_ERRORS

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

class OpenAILlm(BaseLlm):
    """OpenAI LLM provider implementation."""

    _TIMEOUT_ERRORS = (openai.APITimeoutError, *HTTP_TIMEOUT_ERRORS)
    # The SDK's base class: an error in the middle of a stream is raised as a plain APIError.
    _STATUS_ERRORS = (openai.APIError,)
    _CONNECTION_ERRORS = HTTP_CONNECTION_ERRORS

    # OpenAI deprecated max_tokens, and its reasoning models reject it outright.
    _MAX_TOKENS_PARAM = "max_completion_tokens"

    def __init__(self, api_key: str, model_name: str | None = None) -> None:
        super().__init__("openai", api_key, model_name)

    def _create_client(self, api_key: str):
        return AsyncOpenAI(api_key=api_key, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS)

    async def _call(self, request: LlmRequest):
        return await self._client.chat.completions.create(**self._payload(request))

    async def _raw_stream(self, request: LlmRequest) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(**self._payload(request), stream=True)
        async for chunk in stream:
            # Some chunks (usage, keep-alives) carry no choices.
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def _to_response(self, raw, request: LlmRequest) -> LlmResponse:
        # None when the model emits no visible text (e.g. the budget went on reasoning).
        content = raw.choices[0].message.content or ""
        structured = None
        if request.structured_output_schema is not None:
            # json_schema response_format returns the JSON as the message content.
            structured = self._parse_structured_text(
                content, request.structured_output_schema, raw.choices[0].finish_reason
            )
        return LlmResponse(
            content=content,
            model=raw.model,
            finish_reason=raw.choices[0].finish_reason,
            usage=self._usage(raw.usage),
            structured=structured,
        )

    @staticmethod
    def _usage(um) -> Usage:
        """Build typed usage from OpenAI's ``usage`` object.

        OpenAI counts reasoning inside ``completion_tokens``, so it is split out here. Some
        models behind OpenRouter report no usage, which is recorded as zero.
        """
        if um is None:
            return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        details = um.completion_tokens_details
        thinking = (details.reasoning_tokens if details else 0) or 0
        return Usage(
            prompt_tokens=um.prompt_tokens,
            completion_tokens=um.completion_tokens - thinking,
            total_tokens=um.total_tokens,
            thinking_tokens=thinking,
        )

    @staticmethod
    def _effort_kwargs(effort: Effort) -> dict:
        """Translate effort into request arguments (overridden where the API differs)."""
        return {"reasoning_effort": effort.value}

    def _payload(self, request: LlmRequest) -> dict:
        kwargs = {
            **self._base_kwargs(request),
            "messages": self._build_messages(request),
        }
        kwargs[self._MAX_TOKENS_PARAM] = kwargs.pop("max_tokens")
        if request.effort is not None:
            kwargs.update(self._effort_kwargs(request.effort))
        if request.top_p is not None:
            kwargs["top_p"] = request.top_p
        if request.frequency_penalty is not None:
            kwargs["frequency_penalty"] = request.frequency_penalty
        if request.presence_penalty is not None:
            kwargs["presence_penalty"] = request.presence_penalty
        if request.structured_output_schema is not None:
            # OpenAI's json_schema response_format. strict is left off so arbitrary
            # caller schemas (which may not set additionalProperties/required) are
            # accepted; Relay validates the response with jsonschema regardless.
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": request.structured_output_schema,
                },
            }
        return kwargs

    def _build_messages(self, request: LlmRequest) -> list[dict]:
        messages = self._convert_messages(request.messages)
        if request.system_prompt:
            messages = [{"role": "system", "content": request.system_prompt}] + messages
        return messages

    def _convert_messages(self, messages: list[LlmMessage]) -> list[dict]:
        # OpenAI accepts system role natively - no exclusion needed.
        converted: list[dict] = []
        for msg in messages:
            # Plain-string messages keep string content (backward-compat); multimodal
            # messages emit OpenAI's content-part list (text + image_url data URLs).
            if isinstance(msg.content, str):
                converted.append({"role": msg.role.value, "content": msg.content})
            else:
                converted.append({"role": msg.role.value, "content": self._content_parts(msg)})
        return converted

    def _content_parts(self, msg: LlmMessage) -> list[dict]:
        parts: list[dict] = []
        for part in self._parts(msg):
            if isinstance(part, ImagePart):
                # OpenAI takes images as a base64 data URL under image_url.
                data_url = f"data:{part.mime_type};base64,{part.data}"
                parts.append({"type": "image_url", "image_url": {"url": data_url}})
            else:
                parts.append({"type": "text", "text": part.text})
        return parts

    async def _list_models(self) -> list[str]:
        return [m.id async for m in self._client.models.list()]
