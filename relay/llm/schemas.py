# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from typing import Literal, Annotated
from enum import StrEnum

# Third Party Library
from pydantic import BaseModel, Field

# Private Library

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# Default output ceiling. Every request is bounded (max_tokens is never None) so a caller can
# compute a worst-case budget — input_tokens + max_tokens — before sending. Thinking tokens
# count towards it, so raise it for long or heavily reasoned output.
DEFAULT_MAX_TOKENS = 8192


class Role(StrEnum):
    user = "user"
    assistant = "assistant"
    system = "system"


class ModelTier(StrEnum):
    """Which model to use, chosen by capability rather than by name.

    Each provider's tiers map to concrete models in ``DEFAULT_MODEL_TIERS``, which
    ``LlmProviderRegistry(model_tiers=...)`` can override. ``balanced`` is the default.
    """

    fast = "fast"
    balanced = "balanced"
    powerful = "powerful"


class Effort(StrEnum):
    """How hard the chosen model should think, independent of which model it is.

    Not every model accepts every level (many cannot turn thinking off, so they reject
    ``none``); an unsupported level raises ``BadRequestError``.
    """

    none = "none"
    low = "low"
    medium = "medium"
    high = "high"


class TextPart(BaseModel):
    """A plain-text part of a multimodal message."""

    type: Literal["text"] = "text"
    text: str = Field(description="Text content")


class ImagePart(BaseModel):
    """An image part of a multimodal message.

    ``data`` holds the raw image bytes already base64-encoded as an ASCII string
    (the same representation every provider ultimately wants on the wire).
    """

    type: Literal["image"] = "image"
    mime_type: str = Field(description="Image media type, e.g. 'image/png' or 'image/jpeg'")
    data: str = Field(description="Base64-encoded image bytes")


# Discriminated on ``type`` so pydantic can parse plain dicts into the right part.
ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


class LlmMessage(BaseModel):
    """Single message in conversation history.

    ``content`` accepts either a plain string (a single text part, kept for full
    backward-compatibility) or a list of :class:`ContentPart` for multimodal input.
    """

    role: Role = Field(
        description="Message role: user, assistant, or system"
    )
    content: str | list[ContentPart] = Field(
        description="Message content: plain text or a list of text/image parts"
    )

class LlmRequest(BaseModel):
    """Request to LLM provider.

    User-provided parameters for a single generation request. API keys are not part
    of a request; they are supplied when the provider instance is created.
    """

    # Required user inputs
    messages: list[LlmMessage] = Field(
        description="Conversation history including current user message"
    )

    # Generation parameters (user can override defaults)
    temperature: float | None = Field(
        default=None, ge=0.0, le=2.0,
        description="Sampling temperature; None uses the model's own default (some reasoning models reject any value)",
    )
    max_tokens: int = Field(
        default=DEFAULT_MAX_TOKENS,
        ge=1,
        description="Maximum output tokens, including thinking (always bounded, so worst-case cost is known before the call)",
    )
    effort: Effort | None = Field(
        default=None, description="How hard the model should think; None uses the model's own default"
    )

    # Advanced features
    system_prompt: str | None  = None
    structured_output_schema: dict | None = Field(
        default=None, description="JSON schema for structured output generation"
    )

    # Provider-specific parameters (optional, provider-dependent)
    top_p: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Nucleus sampling (OpenAI, Google)"
    )
    top_k: int | None = Field(
        default=None, ge=1, description="Top-k sampling (Google only)"
    )
    frequency_penalty: float | None = Field(
        default=None, ge=-2.0, le=2.0, description="Frequency penalty (OpenAI only)"
    )
    presence_penalty: float | None = Field(
        default=None, ge=-2.0, le=2.0, description="Presence penalty (OpenAI only)"
    )

class Usage(BaseModel):
    """Typed token-usage stats.

    This is the token-tracking contract and is built identically across every
    provider adapter, so callers can rely on the same shape regardless of backend.
    """

    prompt_tokens: int = Field(description="Input tokens (billed at the input rate)")
    completion_tokens: int = Field(
        description="Visible output tokens (billed at the output rate); excludes thinking"
    )
    total_tokens: int = Field(description="Total tokens (prompt + completion + thinking)")
    thinking_tokens: int = Field(
        default=0,
        description="Reasoning tokens, distinct from completion; billed at the output rate; 0 for non-thinking models",
    )

class LlmResponse(BaseModel):
    """Response from LLM provider."""

    content: str = Field(description="Generated response text (raw text, even when structured output was requested)")
    model: str = Field(description="Model identifier used")
    finish_reason: str = Field(description="Why generation stopped (e.g., 'stop', 'length')")
    usage: Usage = Field(description="Typed token usage stats")
    structured: dict | list | None = Field(
        default=None,
        description="Parsed + schema-validated JSON when a structured_output_schema was requested; None otherwise",
    )
