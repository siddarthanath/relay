# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from collections.abc import AsyncIterator
from typing import List, Dict

# Third Party Library
import httpx
import openai
from openai import AsyncOpenAI

# Private Library
from relay.llm.base import BaseLlm, STRUCTURED_OUTPUT_NAME
from relay.llm.schemas import LlmMessage, LlmRequest, LlmResponse, Usage, ImagePart

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

class OpenAILlm(BaseLlm):
    """OpenAI LLM provider implementation."""

    _TIMEOUT_ERRORS = (openai.APITimeoutError, httpx.TimeoutException)
    _STATUS_ERRORS = (openai.APIStatusError,)
    _CONNECTION_ERRORS = (openai.APIConnectionError,)

    def __init__(self, api_key: str, model_name: str | None = None) -> None:
        super().__init__("openai", api_key, model_name)

    def _create_client(self, api_key: str):
        return AsyncOpenAI(api_key=api_key)

    async def _call(self, request: LlmRequest):
        return await self._client.chat.completions.create(**self._payload(request))

    async def _raw_stream(self, request: LlmRequest) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(**self._payload(request), stream=True)
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def _to_response(self, raw, request: LlmRequest) -> LlmResponse:
        content = raw.choices[0].message.content
        structured = None
        if request.structured_output_schema is not None:
            # json_schema response_format returns the JSON as the message content.
            structured = self._parse_structured_text(content, request.structured_output_schema)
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

        ``thinking_tokens`` stays 0 here; reasoning-model reasoning-token accounting
        (``completion_tokens_details.reasoning_tokens``) is wired in the v2 thinking work.
        """
        return Usage(
            prompt_tokens=um.prompt_tokens,
            completion_tokens=um.completion_tokens,
            total_tokens=um.total_tokens,
        )

    def _payload(self, request: LlmRequest) -> Dict:
        kwargs = {
            **self._base_kwargs(request),
            "messages": self._build_messages(request),
        }
        if request.top_p is not None:
            kwargs["top_p"] = request.top_p
        if request.frequency_penalty is not None:
            kwargs["frequency_penalty"] = request.frequency_penalty
        if request.presence_penalty is not None:
            kwargs["presence_penalty"] = request.presence_penalty
        if request.structured_output_schema is not None:
            # OpenAI's json_schema response_format. strict is left off so arbitrary
            # marking schemas (which may not set additionalProperties/required) are
            # accepted; Relay validates the response with jsonschema regardless.
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": STRUCTURED_OUTPUT_NAME,
                    "schema": request.structured_output_schema,
                },
            }
        return kwargs

    def _build_messages(self, request: LlmRequest) -> List[Dict]:
        messages = self._convert_messages(request.messages)
        if request.system_prompt:
            messages = [{"role": "system", "content": request.system_prompt}] + messages
        return messages

    def _convert_messages(self, messages: List[LlmMessage]) -> List[Dict]:
        # OpenAI accepts system role natively - no exclusion needed.
        converted: List[Dict] = []
        for msg in messages:
            # Plain-string messages keep string content (backward-compat); multimodal
            # messages emit OpenAI's content-part list (text + image_url data URLs).
            if isinstance(msg.content, str):
                converted.append({"role": msg.role.value, "content": msg.content})
            else:
                converted.append({"role": msg.role.value, "content": self._content_parts(msg)})
        return converted

    def _content_parts(self, msg: LlmMessage) -> List[Dict]:
        parts: List[Dict] = []
        for part in self._parts(msg):
            if isinstance(part, ImagePart):
                # OpenAI takes images as a base64 data URL under image_url.
                data_url = f"data:{part.mime_type};base64,{part.data}"
                parts.append({"type": "image_url", "image_url": {"url": data_url}})
            else:
                parts.append({"type": "text", "text": part.text})
        return parts

    async def list_models(self) -> List[str]:
        models = await self._client.models.list()
        return sorted([m.id for m in models.data])
