# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Private Library
from relay.llm.factory import LlmModelProviderTypes
from relay.llm.schemas import ModelTier

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# The model behind each tier when the caller does not choose one. Only these ids are kept here;
# any other model is reachable by name. A weekly CI job fails if one is retired.
DEFAULT_MODEL_TIERS: dict[LlmModelProviderTypes, dict[ModelTier, str]] = {
    "anthropic": {
        ModelTier.fast: "claude-haiku-5-5",
        ModelTier.balanced: "claude-sonnet-5-6",
        ModelTier.powerful: "claude-opus-5-6",
    },
    "google": {
        ModelTier.fast: "gemini-3.5-flash-lite",
        ModelTier.balanced: "gemini-4-neon",
        ModelTier.powerful: "gemini-4-carbon",
    },
    "openai": {
        ModelTier.fast: "gpt-6-luna",
        ModelTier.balanced: "gpt-6.2-sol",
        ModelTier.powerful: "gpt-6.3-astra",
    },
    "openrouter": {
        ModelTier.fast: "particle-ai/particle-1:free",  # free, so sometimes rate limited
        ModelTier.balanced: "anthropic/claude-sonnet-5.6",
        ModelTier.powerful: "anthropic/claude-opus-5.6",
    },
}
