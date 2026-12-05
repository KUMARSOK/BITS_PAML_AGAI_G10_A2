"""Verifies >= 4,000 meaningful tokens total and >= 500 tokens per prompt (latest versions)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from part_b_sourav.registry.registry import PromptRegistry
from part_b_sourav.tokenizer_utils import count_tokens

MIN_TOKENS_PER_PROMPT = 500
MIN_TOTAL_TOKENS = 4000


def count_prompt_tokens(registry: PromptRegistry, prompt_name: str, version: str) -> int:
    payload = registry.get(prompt_name, version)
    text = f"{payload.get('system', '')}\n{payload.get('template', '')}"
    return count_tokens(text)


def main() -> int:
    registry = PromptRegistry()
    total_tokens = 0
    failures = []
    print(f"{'Prompt':32} {'Version':10} {'Tokens':>8}")
    print("-" * 54)
    for name in registry.list_prompts():
        latest = registry.latest_version(name)
        tokens = count_prompt_tokens(registry, name, latest)
        total_tokens += tokens
        status = "OK" if tokens >= MIN_TOKENS_PER_PROMPT else "FAIL"
        print(f"{name:32} {latest:10} {tokens:>8}  [{status}]")
        if tokens < MIN_TOKENS_PER_PROMPT:
            failures.append(f"{name} ({latest}) has {tokens} tokens, need >= {MIN_TOKENS_PER_PROMPT}.")

    print("-" * 54)
    print(f"{'TOTAL (latest versions)':43} {total_tokens:>8}")
    if total_tokens < MIN_TOTAL_TOKENS:
        failures.append(f"Total tokens is {total_tokens}, need >= {MIN_TOTAL_TOKENS}.")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"\nAll prompts satisfy >= {MIN_TOKENS_PER_PROMPT} tokens each and >= {MIN_TOTAL_TOKENS} tokens total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

