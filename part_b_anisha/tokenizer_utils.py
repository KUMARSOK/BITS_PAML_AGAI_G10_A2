"""Shared, self-contained token counting utility for Part B.

Kept independent of `src/` so this folder can be lifted into its own
individual Git repository later, per the assignment's Part B structure.
"""

from __future__ import annotations

try:
    import tiktoken  # type: ignore

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover
    tiktoken = None
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken's cl100k_base when available, else approximate by words."""
    if not text:
        return 0
    if _ENCODING is not None:
        return len(_ENCODING.encode(text))
    return max(1, len(text.split()))
