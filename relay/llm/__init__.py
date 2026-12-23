from typing import TYPE_CHECKING

from relay.llm import providers
from relay.llm.base import BaseLlm
from relay.llm.factory import LlmProviderFactory, LlmModelProviderTypes, SUPPORTED_PROVIDERS
from relay.llm.models import DEFAULT_MODEL_TIERS
from relay.llm.registry import LlmProviderRegistry
from relay.llm.schemas import (
    LlmMessage,
    LlmRequest,
    LlmResponse,
    Usage,
    Role,
    ModelTier,
    Effort,
    ContentPart,
    TextPart,
    ImagePart,
)
from relay.llm.errors import (
    RelayError,
    AuthError,
    RateLimitError,
    OverloadedError,
    BadRequestError,
    TimeoutError,
    ProviderError,
)

if TYPE_CHECKING:
    from relay.llm.providers import (
        AnthropicLlm as AnthropicLlm,
        GoogleLlm as GoogleLlm,
        OpenAILlm as OpenAILlm,
        OpenRouterLlm as OpenRouterLlm,
    )

# The provider classes are left out, because `import *` would then need every SDK installed.
__all__ = [
    "LlmMessage",
    "LlmRequest",
    "LlmResponse",
    "Usage",
    "Role",
    "ModelTier",
    "Effort",
    "DEFAULT_MODEL_TIERS",
    "ContentPart",
    "TextPart",
    "ImagePart",
    "BaseLlm",
    "LlmProviderFactory",
    "LlmProviderRegistry",
    "LlmModelProviderTypes",
    "SUPPORTED_PROVIDERS",
    "RelayError",
    "AuthError",
    "RateLimitError",
    "OverloadedError",
    "BadRequestError",
    "TimeoutError",
    "ProviderError",
]


def __getattr__(name: str):
    """Import a provider class (such as ``OpenAILlm``) on first use."""
    if name.endswith("Llm"):
        return getattr(providers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
