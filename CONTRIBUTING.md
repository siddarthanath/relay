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

## Releasing

1. Run `uv version --bump minor` (or `patch`), which updates `pyproject.toml` and `uv.lock`.
2. Open a pull request. Write the highlights and any breaking changes in its description.
3. Merge it. CI tags the version and publishes a GitHub Release, with that description at the top of the notes.
