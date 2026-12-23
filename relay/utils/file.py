# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
import os
import re
from pathlib import Path

# Private Library

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

def load_env_file(path: str | Path) -> None:
    """This function parses a .env file and inject variables into os.environ (setdefault semantics).

    Args:
        path (str | Path): The file path to the env containing variables.

    Raises:
        FileNotFoundError: If .env file is not found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f".env file not found: {path}")
    with open(path, encoding="utf-8-sig") as f:  # -sig drops the BOM some Windows editors add
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip().removeprefix("export ").strip(), value.strip()
            if value[:1] in ('"', "'"):
                value = value[1:].partition(value[0])[0]  # up to the closing quote
            else:
                value = re.split(r"(?:^|\s)#", value)[0].rstrip()  # drop a trailing comment
            os.environ.setdefault(key, value)
