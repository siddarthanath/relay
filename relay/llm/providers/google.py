# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from collections.abc import AsyncIterator

# Third Party Library
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

# Private Library
from relay.llm.base import BaseLlm, MAX_RETRIES, TIMEOUT_SECONDS
from relay.llm.schemas import Effort, LlmMessage, LlmRequest, LlmResponse, Usage, Role, ImagePart
from relay.llm.errors import BadRequestError
from relay.utils.http import HTTP_CONNECTION_ERRORS, HTTP_TIMEOUT_ERRORS

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

class GoogleLlm(BaseLlm):
    """Google Gemini LLM provider implementation."""

    _TIMEOUT_ERRORS = HTTP_TIMEOUT_ERRORS
    _STATUS_ERRORS = (genai_errors.APIError,)
    # genai's APIError only covers responses it received; a transport failure (host
    # unreachable) surfaces as a raw HTTP-library error. Timeout is a TransportError subclass but
    # is matched first in _errors(), so the rest map to ProviderError like the other providers.
    _CONNECTION_ERRORS = HTTP_CONNECTION_ERRORS

    def __init__(self, api_key: str, model_name: str | None = None) -> None:
        super().__init__("google", api_key, model_name)

    def _create_client(self, api_key: str):
        # genai does not retry unless asked, and counts attempts rather than retries.
        retry = types.HttpRetryOptions(attempts=MAX_RETRIES + 1)
        options = types.HttpOptions(retry_options=retry, timeout=TIMEOUT_SECONDS * 1000)  # milliseconds
        return genai.Client(api_key=api_key, http_options=options)

    async def _close_client(self) -> None:
        # genai holds separate async and sync clients; closing one leaves the other open.
        await self._client.aio.aclose()
        self._client.close()

    def _status_code(self, exc: Exception) -> int | None:
        # Gemini answers an invalid API key with a 400 rather than a 401.
        if "API_KEY_INVALID" in str(exc):
            return 401
        # google-genai exposes the HTTP status on `.code` rather than `.status_code`.
        return getattr(exc, "code", None)

    async def _call(self, request: LlmRequest):
        return await self._client.aio.models.generate_content(
            model=self.model_name,
            contents=self._convert_messages(request.messages),
            config=self._payload(request),
        )

    async def _raw_stream(self, request: LlmRequest) -> AsyncIterator[str]:
        stream = await self._client.aio.models.generate_content_stream(
            model=self.model_name,
            contents=self._convert_messages(request.messages),
            config=self._payload(request),
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text

    def _to_response(self, raw, request: LlmRequest) -> LlmResponse:
        # ``raw.text`` is None when a thinking model spends its whole budget reasoning and emits no
        # visible output — coalesce so the (str) contract and JSON parsing never see None.
        text = raw.text or ""
        reason = raw.candidates[0].finish_reason if raw.candidates else None
        finish_reason = reason.name if reason else "unknown"
        structured = None
        if request.structured_output_schema is not None:
            # response_mime_type=application/json guarantees raw.text is JSON.
            structured = self._parse_structured_text(text, request.structured_output_schema, finish_reason)
        return LlmResponse(
            content=text,
            model=self.model_name,
            finish_reason=finish_reason,
            usage=self._usage(raw.usage_metadata),
            structured=structured,
        )

    @staticmethod
    def _usage(um) -> Usage:
        """Build typed usage from Gemini's ``usage_metadata``, robust to thinking models.

        Every count can be missing or ``None``: non-thinking models omit ``thoughts_token_count``;
        thinking models can return ``None`` for ``candidates_token_count``. All are coalesced to 0.
        ``completion_tokens`` is the **visible output only**; ``thinking_tokens`` is the separate
        reasoning count (0 for non-thinking models). Both are billed at the output rate — the caller
        prices ``completion + thinking`` — and ``total = prompt + completion + thinking``.
        """
        prompt = (getattr(um, "prompt_token_count", 0) or 0) if um else 0
        completion = (getattr(um, "candidates_token_count", 0) or 0) if um else 0
        thinking = (getattr(um, "thoughts_token_count", 0) or 0) if um else 0
        total = ((getattr(um, "total_token_count", 0) or 0) if um else 0) or (
            prompt + completion + thinking
        )
        return Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            thinking_tokens=thinking,
        )

    def _payload(self, request: LlmRequest) -> types.GenerateContentConfig:
        base = self._base_kwargs(request)
        config_kwargs = dict(
            temperature=base.get("temperature"),
            max_output_tokens=base["max_tokens"],
            top_p=request.top_p,
            top_k=request.top_k,
            system_instruction=self._system_text(request),
        )
        if request.effort is Effort.none:
            # Gemini has no off switch; its lowest level still thinks (and bills for it).
            raise BadRequestError("Gemini models cannot turn thinking off. Use Effort.low or leave effort unset.")
        if request.effort is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel[request.effort.name.upper()]
            )
        if request.structured_output_schema is not None:
            # response_json_schema takes standard JSON Schema; the older response_schema takes only
            # an OpenAPI subset, and the SDK crashes on anything outside it.
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = request.structured_output_schema
        return types.GenerateContentConfig(**config_kwargs)

    def _convert_messages(self, messages: list[LlmMessage]) -> list[dict]:
        # System messages go in system_instruction (see _system_text) - exclude here.
        return [
            {
                "role": "model" if msg.role == Role.assistant else "user",
                "parts": self._content_parts(msg),
            }
            for msg in messages if msg.role != Role.system
        ]

    def _content_parts(self, msg: LlmMessage) -> list[dict]:
        # A plain-string message stays a single {"text": ...} part (backward-compat);
        # images become Gemini `inline_data` parts (base64 data + mime_type).
        parts: list[dict] = []
        for part in self._parts(msg):
            if isinstance(part, ImagePart):
                parts.append({"inline_data": {"mime_type": part.mime_type, "data": part.data}})
            else:
                parts.append({"text": part.text})
        return parts

    async def _list_models(self) -> list[str]:
        return [m.name.removeprefix("models/") async for m in await self._client.aio.models.list()]
