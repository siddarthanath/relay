# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library

# Third Party Library
from openai import AsyncOpenAI

# Private Library
from relay.llm.base import BaseLlm, MAX_RETRIES, TIMEOUT_SECONDS
from relay.llm.providers.openai import OpenAILlm
from relay.llm.schemas import Effort, LlmRequest, LlmResponse

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

class OpenRouterLlm(OpenAILlm):
    """OpenRouter LLM provider implementation.

    OpenRouter exposes an OpenAI-compatible Chat Completions API that fronts many
    models (Anthropic, Google, OpenAI, DeepSeek, Llama, …) behind a single key, so
    callers can route an easy question to a cheap model and a hard one to a premium
    model without a new integration. Only the client's ``base_url`` and the provider
    identity differ from OpenAI; message conversion, structured output, streaming,
    retries and error mapping are all inherited.

    ``model_name`` takes an OpenRouter-namespaced id, e.g. ``"openai/gpt-6-luna"``,
    ``"anthropic/claude-sonnet-5.6"`` or ``"google/gemini-4-neon"``.

    Why a subclass and not just OpenAILlm with a different base_url: the two are the
    same on the wire, so nothing here is reimplemented. The thin subclass exists only
    to keep its own provider identity ("openrouter", not "openai") and to let the
    factory/registry wire it from OPENROUTER_API_KEY through the same uniform
    (api_key, model_name) path as every other provider — no base_url special-casing.
    """

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

    # OpenRouter's own name for the output cap, translated per upstream model.
    _MAX_TOKENS_PARAM = "max_tokens"

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        base_url: str | None = None,
    ) -> None:
        # Stored before BaseLlm.__init__ runs, since it triggers _create_client below.
        self._base_url = base_url or self.DEFAULT_BASE_URL
        # Skip OpenAILlm.__init__ (which hardcodes the "openai" provider name) and set
        # our own provider identity directly.
        BaseLlm.__init__(self, "openrouter", api_key, model_name)

    def _create_client(self, api_key: str):
        return AsyncOpenAI(
            api_key=api_key, base_url=self._base_url, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS
        )

    def _status_code(self, exc: Exception) -> int | None:
        # Mid-stream errors have no HTTP status, but OpenRouter puts the upstream one in the body.
        body = getattr(exc, "body", None)
        return super()._status_code(exc) or (body.get("code") if isinstance(body, dict) else None)

    def _to_response(self, raw, request: LlmRequest) -> LlmResponse:
        if not raw.choices:
            # An upstream failure can arrive as a 200 whose body holds an error, not choices.
            error = getattr(raw, "error", None) or {}
            message = error.get("message") or "OpenRouter returned no choices"
            raise self._error_for_status(error.get("code"), Exception(message))
        return super()._to_response(raw, request)

    @staticmethod
    def _effort_kwargs(effort: Effort) -> dict:
        # OpenRouter's own field, which it translates per upstream model.
        return {"extra_body": {"reasoning": {"effort": effort.value}}}
