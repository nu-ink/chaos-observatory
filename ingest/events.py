"""Complete, flushed JSONL records emitted by the collection thread."""

import json
import re
import sys
from typing import Any
from urllib.parse import urlsplit, urlunsplit


def _safe_url(match: re.Match[str]) -> str:
    try:
        parts = urlsplit(match.group())
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parts.port is not None:
            host += f":{parts.port}"
        return urlunsplit(
            (parts.scheme, host, parts.path, "REDACTED" if parts.query else "", "")
        )
    except ValueError:
        return "[invalid URL redacted]"


def _safe_value(value: Any) -> Any:
    if isinstance(value, str):
        return re.sub(r"https?://[^\s'\"<>]+", _safe_url, value)
    if isinstance(value, dict):
        return {key: _safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    return value


def emit_event(event: dict[str, Any], *, error: bool = False) -> None:
    """Write JSON plus LF in one call, then flush before switching streams.

    Collection code owns emission; retrieval workers do not call this function.
    URL credentials, query values and fragments are omitted from diagnostics.
    Raw collection records and the source registry are not changed.
    """
    stream = sys.stderr if error else sys.stdout
    stream.write(
        json.dumps(_safe_value(event), ensure_ascii=False, allow_nan=False) + "\n"
    )
    stream.flush()
