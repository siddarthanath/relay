"""Fail if a model in DEFAULT_MODEL_TIERS is missing or deprecated in the models.dev catalogue."""

# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import sys

# Third Party Library
import httpx

# Private Library
from relay.llm import DEFAULT_MODEL_TIERS

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

CATALOGUE_URL = "https://models.dev/api.json"


def find_problems(catalogue: dict) -> list[str]:
    """Describe every default model the catalogue lists as deprecated or does not list."""
    problems = []
    for provider, tiers in DEFAULT_MODEL_TIERS.items():
        for tier, model in tiers.items():
            entry = catalogue[provider]["models"].get(model)
            if entry is None:
                problems.append(f"{provider} {tier.value}: {model} is not listed")
            elif entry.get("status") == "deprecated":
                problems.append(f"{provider} {tier.value}: {model} is deprecated")
    return problems


if __name__ == "__main__":
    response = httpx.get(CATALOGUE_URL, timeout=60, follow_redirects=True)
    response.raise_for_status()
    sys.exit("\n".join(find_problems(response.json())) or 0)
