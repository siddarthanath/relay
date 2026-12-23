# Relay 🔁

> A minimal unified Python interface for LLMs.

One request schema. One response schema. Swap providers without touching your application code.


## Why

- Building with LLMs always ends up with the same problem - every provider has a different SDK, a different message format, a different streaming interface. Switching from OpenAI to Anthropic means rewriting your entire LLM layer.
- Relay standardises this into one request schema and one response schema. Swap providers by changing one string. The rest of your code doesn't move.

Providers are implemented on top of their official **SDKs**, wrapped behind a single typed interface.

![alt text](docs/relay_st.gif)


## Install

### Approach 1: Clone
```bash
git clone https://github.com/siddarthanath/relay
cd relay
uv sync --all-extras
```

This needs [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python version.

### Approach 2: pip
```bash
pip install "relay[all] @ git+https://github.com/siddarthanath/relay"
```

To install only the SDKs you use, replace `all` with one or more extras, for example `relay[openai,google]`:

| Extra | Providers |
|---|---|
| `openai` | `openai`, `openrouter` |
| `anthropic` | `anthropic` |
| `google` | `google` |

> Relay is not on PyPI. `pip install relay` installs a different project with the same name.


## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Relay architecture: User/App → Construction (Registry, Factory) → BaseLlm → Providers (Anthropic, OpenAI, Google, OpenRouter) → External LLM APIs" width="100%">
</p>

> The diagram above is a static SVG so it renders on GitHub. For a pannable / zoomable
> version, open [`docs/architecture.html`](docs/architecture.html) in a browser.


## Usage

### 1a. Basic generation

Use the **factory** when you supply the API key yourself at call time:

```python
# Imports
from relay.llm import LlmProviderFactory
from relay.llm.schemas import LlmRequest, LlmMessage, Role
# Arrange (LLM creation)
llm = LlmProviderFactory.create(provider="google",
                                api_key="AIza...",
                                model_name="gemini-3.5-flash-lite")
request = LlmRequest(messages=[LlmMessage(role=Role.user, 
                                          content="Explain transformers in one paragraph.")
                              ])
# Act (LLM generation)
response = await llm.generate(request)
print(response.content)
```

Use the **registry** when keys live in a `.env` file - configure once, fetch anywhere:

```python
# Imports
from relay.llm import LlmProviderRegistry
from relay.llm.schemas import LlmRequest, LlmMessage, Role
# Arrange (LLM creation)
registry = LlmProviderRegistry(env_file=".env")
llm = registry.get("google")
request  = LlmRequest(messages=[LlmMessage(role=Role.user, 
                                           content="Explain transformers in one paragraph.")
                               ])
# Act (LLM generation)
response = await llm.generate(request)
print(response.content)
```

### 1b. Context manager

Use `async with` to ensure the underlying HTTP client is closed when you're done:

```python
# Imports
from relay.llm import LlmProviderFactory
from relay.llm.schemas import LlmRequest, LlmMessage, Role
# Arrange (LLM creation)
llm = LlmProviderFactory.create(provider="openai",
                                api_key="sk-...",
                                model_name="gpt-6-luna")
request = LlmRequest(messages=[LlmMessage(role=Role.user,
                                          content="Explain transformers in one paragraph.")
                              ])
# Act (LLM generation) — client is closed automatically on exit
async with llm:
    response = await llm.generate(request)
    print(response.content)
```


### 2. Listing available models

```python
llm = LlmProviderFactory.create(provider="google", 
                                api_key="AIza...")
models = await llm.list_models()
print(models)
```

### 3. Streaming

```python
async for chunk in await llm.generate(request, stream=True):
    print(chunk, end="", flush=True)
```

### 4. System prompts

```python
request = LlmRequest(messages=[LlmMessage(role=Role.user, 
                                          content="Summarise this.")
                              ],
                     system_prompt="You are a concise technical writer.")
```

### 5. Switching providers

```python
# Same request, different provider — no other changes needed
llm = LlmProviderFactory.create(provider="anthropic", 
                                api_key="sk-ant-...", 
                                model_name="claude-sonnet-5-6")
response = await llm.generate(request)
```

### 6. One key, many models

OpenRouter is an OpenAI-compatible gateway, so it works like any other provider — the
model id is namespaced, and `OPENROUTER_API_KEY` is picked up by the registry:

```python
llm = LlmProviderFactory.create(provider="openrouter",
                                api_key="sk-or-...",
                                model_name="anthropic/claude-sonnet-5.6")
response = await llm.generate(request)
```

Some models are free, and their names end in `:free`. The default (`fast`) model is one of them. Free models are sometimes rate limited (`RateLimitError`), and their providers may keep or train on your prompts, so check before sending private data. To list them all:

```python
free_models = [name for name in await llm.list_models() if name.endswith(":free")]
```

### 7. Choosing a model and effort

There are two separate choices: **which model** answers, and **how hard** it thinks.

```python
from relay.llm import Effort, LlmProviderRegistry, ModelTier

registry = LlmProviderRegistry(env_file=".env")

# Which model: by tier, or by exact name
llm = registry.get("anthropic")                               # fast (the default, and the cheapest)
llm = registry.get("anthropic", ModelTier.powerful)
llm = registry.get("anthropic", model="claude-fable-5-2")     # any model the provider offers

# How hard it thinks: none, low, medium or high
request = LlmRequest(messages=[LlmMessage(role=Role.user, content="Prove that √2 is irrational.")],
                     effort=Effort.high)
```

Each tier has a default model:

| Provider | `fast` | `balanced` | `powerful` |
|---|---|---|---|
| `anthropic` | `claude-haiku-5-5` | `claude-sonnet-5-6` | `claude-opus-5-6` |
| `google` | `gemini-3.5-flash-lite` | `gemini-4-neon` | `gemini-4-carbon` |
| `openai` | `gpt-6-luna` | `gpt-6.2-sol` | `gpt-6.3-astra` |
| `openrouter` | `particle-ai/particle-1:free` | `anthropic/claude-sonnet-5.6` | `anthropic/claude-opus-5.6` |

These defaults change as providers release and retire models. To pin your own, override any
tier; the rest keep their defaults:

```python
registry = LlmProviderRegistry(model_tiers={"openai": {ModelTier.fast: "gpt-6.1-terra"}})
```

Leave `effort` unset to use the model's own default. Not every model accepts every level: many
cannot turn thinking off, so they reject `Effort.none` with a `BadRequestError`. Thinking
counts towards `max_tokens` and is reported as `response.usage.thinking_tokens`.


## Interfaces

Relay ships with two ready-made example interfaces (in `examples/`) for interacting with any provider directly.

**CLI**
```bash
uv run examples/cli.py
```

**Streamlit app**
```bash
uv run streamlit run examples/streamlit_app.py
```

Both prompt for provider and API key at launch - nothing hardcoded, nothing stored. The Streamlit app offers the default model for each tier, and can load every other model the provider has.

> The CLI needs the `cli` extra and the Streamlit app needs the `ui` extra. `uv sync --all-extras` installs both.


## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks and releases.


## Citation

If you use Relay in your work, please cite:

```text
@software{relay2026,
  author = {Siddartha Nath},
  title = {Relay: A Minimal Unified Python Interface for LLMs},
  year = {2026},
  url = {https://github.com/siddarthanath/relay}
}
```