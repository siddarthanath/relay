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
pip install -e .
```

### Approach 2: pip
```bash
pip install "relay[all] @ git+https://github.com/siddarthanath/relay"
```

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
                                model_name="gemini-2.5-flash")
request = LlmRequest(messages=[LlmMessage(role=Role.user, 
                                          content="Explain transformers in one paragraph.")
                              ],
                     temperature=0.7)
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
                               ],
                      temperature=0.7)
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
                                model_name="gpt-4o")
request = LlmRequest(messages=[LlmMessage(role=Role.user,
                                          content="Explain transformers in one paragraph.")
                              ],
                     temperature=0.7)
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
                                model_name="claude-sonnet-4-20250514")
response = await llm.generate(request)
```

### 6. One key, many models

OpenRouter is an OpenAI-compatible gateway, so it works like any other provider — the
model id is namespaced, and `OPENROUTER_API_KEY` is picked up by the registry:

```python
llm = LlmProviderFactory.create(provider="openrouter",
                                api_key="sk-or-...",
                                model_name="anthropic/claude-3.5-sonnet")
response = await llm.generate(request)
```

### 7. Model tiers

Map a capability tier (single axis, by difficulty) — `light`, `standard`, `powerful` — to 
a concrete model **per provider** (model ids stay yours, so they never go stale), then 
fetch by tier. Route an easy task to `light` and a hard one to `powerful` without touching 
call sites. `standard` is the default when no tier is passed:

```python
from relay.llm import LlmProviderRegistry, ModelTier

registry = LlmProviderRegistry(
    env_file=".env",
    model_tiers={
        "anthropic": {
            ModelTier.light:    "claude-haiku-4-5",
            ModelTier.standard: "claude-sonnet-4-5",
            ModelTier.powerful: "claude-opus-4-6",
        },
        "google": {
            ModelTier.light:    "gemini-2.5-flash",
            ModelTier.standard: "gemini-2.5-flash",
            ModelTier.powerful: "gemini-2.5-pro",
        },
    },
)

light = registry.get("anthropic", ModelTier.light)       # easy tasks
powerful = registry.get("google", ModelTier.powerful)    # hard tasks
default = registry.get("anthropic")                       # → standard tier
```


## Interfaces

Relay ships with two ready-made example interfaces (in `examples/`) for interacting with any provider directly.

**CLI**
```bash
python examples/cli.py
```

**Streamlit app**
```bash
streamlit run examples/streamlit_app.py
```

Both prompt for provider and API key at launch - nothing hardcoded, nothing stored. The Streamlit app pulls a live model list from the provider so you always see what's available.

> The CLI needs the `cli` extra (`pip install -e ".[cli]"`) and the Streamlit app needs the `ui` extra (`pip install -e ".[ui]"`). Both are included in `all`.


## Contributing

Install the dev tools and the commit message hook once per clone:

```bash
pip install -e ".[all,dev]"
git config core.hooksPath .githooks
```

Commit subjects use `type: message`, for example `fix: close the client on exit`. CI runs lint, tests (oldest and newest supported dependencies), a build, a link check and a secret scan on every pull request.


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