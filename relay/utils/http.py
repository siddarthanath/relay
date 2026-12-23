# ───────────────────────────────────────────────────── Imports ────────────────────────────────────────────────────── #

# Standard Library
from importlib import import_module
from importlib.util import find_spec

# ────────────────────────────────────────────────────── Code ──────────────────────────────────────────────────────── #

# The provider SDKs moved from httpx to httpx2 in their newer releases. The two libraries have
# separate exception classes, so match the errors of whichever ones are installed.
_HTTP_LIBRARIES = [import_module(name) for name in ("httpx", "httpx2") if find_spec(name)]

HTTP_TIMEOUT_ERRORS: tuple[type[Exception], ...] = tuple(lib.TimeoutException for lib in _HTTP_LIBRARIES)
HTTP_CONNECTION_ERRORS: tuple[type[Exception], ...] = tuple(lib.TransportError for lib in _HTTP_LIBRARIES)
