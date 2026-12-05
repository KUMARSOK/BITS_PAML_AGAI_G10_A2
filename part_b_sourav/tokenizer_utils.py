"""Lightweight token counter using tiktoken with deterministic fallback."""

from __future__ import annotations

try:
    import tiktoken  # type: ignore
except ImportError:  # pragma: no cover
    tiktoken = None


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Return meaningful token count for prompt text."""
    if not text or not text.strip():
        return 0
    if tiktoken is not None:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    return max(1, int(len(text.split()) * 1.3))

