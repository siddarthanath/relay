"""Checks against the real provider APIs. They cost a little money, so they only run on request:

    uv run pytest -m live

Keys come from the environment or a .env file in the repo root. Providers without a key are skipped.
"""

# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import asyncio
import base64
import os
import struct
import zlib
from pathlib import Path
from unittest.mock import patch

# Third Party Library
import pytest

# Private Library
from relay.llm import (
    AuthError,
    BadRequestError,
    DEFAULT_MODEL_TIERS,
    Effort,
    ImagePart,
    LlmMessage,
    LlmProviderFactory,
    LlmProviderRegistry,
    LlmRequest,
    LlmResponse,
    ModelTier,
    Role,
    SUPPORTED_PROVIDERS,
    TextPart,
)

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

pytestmark = [pytest.mark.live, pytest.mark.parametrize("provider", SUPPORTED_PROVIDERS)]

ENV_FILE = Path(__file__).parents[2] / ".env"

# OpenRouter's own router to its free models. The paid models behind OpenRouter's tiers are the
# same ones the other providers' tests call directly.
MODEL_TIERS = {"openrouter": dict.fromkeys(ModelTier, "openrouter/free")}

CITY_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "continent": {"type": "string", "enum": ["Africa", "Asia", "Europe", "Oceania"]},
        "vowels": {"type": "integer", "enum": [1, 2, 3], "description": "Number of vowels in the city name"},
        "landmarks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["city", "continent", "vowels", "landmarks"],
    "additionalProperties": False,
}


@pytest.fixture(scope="module")
def registry() -> LlmProviderRegistry:
    with patch.dict(os.environ):  # keeps the keys out of every other test's environment
        return LlmProviderRegistry(env_file=ENV_FILE if ENV_FILE.exists() else None, model_tiers=MODEL_TIERS)


@pytest.fixture
def get_llm(registry, provider):
    """Return a function that opens the provider's model for a tier."""
    if provider not in registry.available:
        pytest.skip(f"no API key for {provider}")
    return lambda tier=ModelTier.fast: registry.get(provider, tier)


def _ask(content, **kwargs) -> LlmRequest:
    return LlmRequest(messages=[LlmMessage(role=Role.user, content=content)], **kwargs)


def _generate(llm, request: LlmRequest) -> LlmResponse:
    async def _run():
        async with llm:
            return await llm.generate(request)

    return asyncio.run(_run())


def _red_png(size: int = 64) -> str:
    """Build a plain red square as a base64 PNG."""

    def _chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = (b"\x00" + b"\xff\x00\x00" * size) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


@pytest.mark.parametrize("tier", ModelTier)
def test_every_tier_answers_and_reports_usage(get_llm, tier):
    response = _generate(get_llm(tier), _ask("What is the capital of France? Answer in one word."))
    assert "paris" in response.content.lower()
    usage = response.usage
    assert usage.prompt_tokens > 0 and usage.completion_tokens > 0
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens + usage.thinking_tokens


def test_stream(get_llm):
    async def _run():
        async with get_llm() as llm:
            request = _ask("Count from 1 to 50, separated by spaces.")
            return [chunk async for chunk in await llm.generate(request, stream=True)]

    chunks = asyncio.run(_run())
    assert len(chunks) > 1
    assert "50" in "".join(chunks)


def test_structured_output(get_llm):
    request = _ask("Describe Paris, with two landmarks.", structured_output_schema=CITY_SCHEMA)
    structured = _generate(get_llm(), request).structured  # already validated against the schema
    assert structured["city"] == "Paris"
    assert structured["continent"] == "Europe"


@pytest.mark.parametrize("effort", [Effort.low, Effort.medium, Effort.high])
def test_effort(get_llm, effort):
    assert "391" in _generate(get_llm(), _ask("What is 17 * 23?", effort=effort)).content


def test_effort_none_is_accepted_or_refused_clearly(get_llm):
    try:
        response = _generate(get_llm(), _ask("What is 17 * 23?", effort=Effort.none))
    except BadRequestError:
        return  # documented: many models cannot turn thinking off
    assert response.usage.thinking_tokens == 0


def test_system_prompt_and_history(get_llm):
    request = LlmRequest(
        system_prompt="Always answer in capital letters.",
        messages=[
            LlmMessage(role=Role.user, content="My favourite fruit is the mango."),
            LlmMessage(role=Role.assistant, content="GOOD CHOICE."),
            LlmMessage(role=Role.user, content="Which fruit did I say I like? Answer in one word."),
        ],
    )
    assert "MANGO" in _generate(get_llm(), request).content


def test_image(get_llm):
    content = [TextPart(text="What colour is this image? Answer in one word."),
               ImagePart(mime_type="image/png", data=_red_png())]
    assert "red" in _generate(get_llm(), _ask(content)).content.lower()


def test_default_models_are_listed(get_llm, provider):
    async def _run():
        async with get_llm() as llm:
            return await llm.list_models()

    assert set(DEFAULT_MODEL_TIERS[provider].values()) <= set(asyncio.run(_run()))


def test_wrong_key_is_an_auth_error(provider):
    # Needs no real key, and costs nothing.
    model = DEFAULT_MODEL_TIERS[provider][ModelTier.fast]
    with pytest.raises(AuthError):
        _generate(LlmProviderFactory.create(provider, "not-a-real-key", model), _ask("Hi"))
