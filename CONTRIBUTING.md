# Contributing

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Set up once per clone:

```bash
uv sync --all-extras                    # Python, dependencies and dev tools, from uv.lock
git config core.hooksPath .githooks     # commit message hook
```

Then, day to day:

```bash
uv run pytest
uv run ruff check relay/ tests/ examples/
uv lock --upgrade                       # move the locked dependencies to their newest versions
```

Commit subjects use `type: message`, for example `fix: close the client on exit`. CI runs lint, tests (oldest and newest supported dependencies), a build, a link check and a secret scan on every pull request.

## Live tests

The normal tests never touch the network. A separate set calls the real provider APIs, and is worth running before a release or after changing a provider:

```bash
uv run pytest -m live                   # every provider that has a key
uv run pytest -m live -k anthropic      # one provider
```

Put the keys in a `.env` file in the repo root (git ignores it). Providers without a key are skipped. The calls are billed to your accounts, and use each provider's cheapest default model to keep that small. OpenRouter's is a free model, so rerun a test that fails with `RateLimitError`.

```text
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
OPENAI_API_KEY=...
OPENROUTER_API_KEY=...
```

## Releasing

1. Run `uv version --bump minor` (or `patch`), which updates `pyproject.toml` and `uv.lock`.
2. Open a pull request. Write the highlights and any breaking changes in its description.
3. Merge it. CI tags the version and publishes a GitHub Release, with that description at the top of the notes.
