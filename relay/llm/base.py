# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
import json
import random
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import contextmanager
from typing import Literal, overload, List, Dict

# Third Party Library
import jsonschema

# Private Library
from relay.llm.schemas import LlmMessage, LlmRequest, LlmResponse, ContentPart, TextPart
from relay.llm.errors import (
    RelayError,
    AuthError,
    RateLimitError,
    OverloadedError,
    BadRequestError,
    TimeoutError,
    ProviderError,
)

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Errors on which a retry may succeed. Auth/BadRequest are deterministic failures and are never retried.
RETRYABLE_ERRORS = (RateLimitError, OverloadedError, TimeoutError)

# Retry policy: a couple of attempts with exponential backoff + jitter, capped.
_MAX_ATTEMPTS = 3
_BASE_DELAY = 0.5
_MAX_DELAY = 8.0

# Canonical name for the structured-output artifact: the forced tool (Anthropic) and the
# json_schema response format (OpenAI). One constant so the providers never drift apart.
STRUCTURED_OUTPUT_NAME = "structured_output"


class BaseLlm(ABC):
    """Abstract base class for LLM providers.

    Callers use only the public surface: ``generate()``, ``list_models()``, the
    ``async with`` context manager, and the ``model_provider`` / ``model_name`` attributes.
    Everything else is a protected template-method hook that a concrete provider fills in
    (``_create_client``, ``_payload``, ``_call``, ``_raw_stream``, ``_to_response``,
    ``_convert_messages``, ``_content_parts``). The orchestration here — retries, error
    mapping, and the generate/stream flow — is identical for every provider.
    """

    # SDK exception types each provider maps onto Relay's typed errors; overridden per provider.
    _TIMEOUT_ERRORS: tuple[type[Exception], ...] = ()
    _STATUS_ERRORS: tuple[type[Exception], ...] = ()
    _CONNECTION_ERRORS: tuple[type[Exception], ...] = ()

    def __init__(self, model_provider: str, api_key: str, model_name: str | None = None) -> None:
        self.model_provider = model_provider
        self.model_name = model_name
        # Sync construction of the provider SDK client; closed via the context manager.
        self._client = self._create_client(api_key)

    # ───────────────────────────── Public API ───────────────────────────── #

    async def __aenter__(self) -> "BaseLlm":
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb) -> bool:
        if hasattr(self._client, "aclose"):
            await self._client.aclose()
        return False

    @overload
    async def generate(self, request: LlmRequest, stream: Literal[False] = ...) -> LlmResponse: ...
    @overload
    async def generate(self, request: LlmRequest, stream: Literal[True]) -> AsyncIterator[str]: ...

    async def generate(self, request: LlmRequest, stream: bool = False) -> LlmResponse | AsyncIterator[str]:
        """Generate a response from the LLM.

        Args:
            request: LLM request with messages and generation parameters.
            stream: Whether to stream response chunks (default: False).

        Returns:
            If stream=False: an LlmResponse with the complete generated content.
            If stream=True: an AsyncIterator yielding content chunks as strings.

        Raises:
            RelayError: Typed, provider-agnostic errors (rate limit, auth, etc.).
        """
        return self._stream(request) if stream else await self._generate_with_retries(request)

    @abstractmethod
    async def list_models(self) -> List[str]:
        """Return the provider's available model ids, sorted."""
        raise NotImplementedError("Subclasses must implement this method")

    # ───────────────────────────── Orchestration (shared) ───────────────────────────── #

    async def _generate_with_retries(self, request: LlmRequest) -> LlmResponse:
        """Run the non-streaming generate with exponential backoff + jitter on retryable errors."""
        last_error: RelayError | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                return await self._generate(request)
            except RETRYABLE_ERRORS as e:
                last_error = e
                if attempt == _MAX_ATTEMPTS - 1:
                    raise
                delay = min(_MAX_DELAY, _BASE_DELAY * (2 ** attempt)) + random.uniform(0, 0.25)
                await asyncio.sleep(delay)
        # Loop always returns or raises; this satisfies type-checkers.
        assert last_error is not None
        raise last_error

    async def _generate(self, request: LlmRequest) -> LlmResponse:
        """One non-streaming call: SDK request → typed LlmResponse (errors mapped)."""
        with self._errors():
            raw = await self._call(request)
        return self._to_response(raw, request)

    async def _stream(self, request: LlmRequest) -> AsyncIterator[str]:
        """Yield text chunks from the provider's stream, with SDK errors mapped to RelayError."""
        with self._errors():
            async for text in self._raw_stream(request):
                yield text

    @contextmanager
    def _errors(self):
        """Map this provider's SDK exceptions onto Relay's typed error hierarchy.

        Timeout is checked before connection because some SDKs model a timeout as a
        subclass of their connection error.
        """
        try:
            yield
        except self._TIMEOUT_ERRORS as e:
            raise TimeoutError(str(e)) from e
        except self._STATUS_ERRORS as e:
            raise self._error_for_status(self._status_code(e), e) from e
        except self._CONNECTION_ERRORS as e:
            raise ProviderError(str(e)) from e

    def _status_code(self, exc: Exception) -> int | None:
        """Read the HTTP status off a provider status error (overridden where the SDK differs)."""
        return getattr(exc, "status_code", None)

    def _base_kwargs(self, request: LlmRequest) -> dict:
        """Common generation parameters shared across all providers."""
        return {
            "model": self.model_name,
            "temperature": request.temperature,
            "max_tokens":  request.max_tokens,
        }

    # ───────────────────────────── Shared multimodal / structured helpers ───────────────────────────── #

    @staticmethod
    def _parts(message: LlmMessage) -> List[ContentPart]:
        """Normalise a message's content into a list of parts.

        A plain-string content is treated as a single text part, preserving
        backward-compatibility for text-only callers.
        """
        if isinstance(message.content, str):
            return [TextPart(text=message.content)]
        return message.content

    @staticmethod
    def _validate_structured(data: dict, schema: dict) -> dict:
        """Validate ``data`` against ``schema``; raise BadRequestError if it does not conform."""
        try:
            jsonschema.validate(instance=data, schema=schema)
        except jsonschema.ValidationError as e:
            raise BadRequestError(
                f"Structured output did not conform to the requested schema: {e.message}"
            ) from e
        except jsonschema.SchemaError as e:
            raise BadRequestError(f"Invalid structured_output_schema: {e.message}") from e
        return data

    @classmethod
    def _parse_structured_text(cls, text: str, schema: dict) -> dict:
        """Parse a JSON string returned by the model and validate it against the schema."""
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError) as e:
            raise BadRequestError("Structured output was not valid JSON") from e
        return cls._validate_structured(data, schema)

    # ───────────────────────────── Shared error mapping ───────────────────────────── #

    @staticmethod
    def _error_for_status(status: int | None, exc: Exception) -> RelayError:
        """Map an HTTP status code to the appropriate typed Relay error.

        429 → RateLimitError; 401/403 → AuthError; 529/503/overloaded → OverloadedError;
        400 → BadRequestError; anything else → ProviderError.
        """
        message = str(exc)
        if status == 429:
            return RateLimitError(message)
        if status in (401, 403):
            return AuthError(message)
        if status in (529, 503):
            return OverloadedError(message)
        if status == 400:
            return BadRequestError(message)
        return ProviderError(message)

    # ───────────────────────────── Provider hooks ───────────────────────────── #

    @abstractmethod
    def _create_client(self, api_key: str):
        """Create and return the provider-specific SDK client."""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def _payload(self, request: LlmRequest):
        """Build the provider-shaped request (kwargs dict or config object)."""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    async def _call(self, request: LlmRequest):
        """Make the single non-streaming SDK call and return its raw response."""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    async def _raw_stream(self, request: LlmRequest) -> AsyncGenerator[str, None]:
        """Yield text chunks from the provider's streaming call."""
        raise NotImplementedError("Subclasses must implement this method")
        yield  # makes this an async generator in the ABC, matching subclass contract

    @abstractmethod
    def _to_response(self, raw, request: LlmRequest) -> LlmResponse:
        """Translate a raw SDK response into a typed LlmResponse."""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def _convert_messages(self, messages: List[LlmMessage]) -> List[Dict]:
        """Convert Relay messages into the provider's message shape."""
        raise NotImplementedError("Subclasses must implement this method")
