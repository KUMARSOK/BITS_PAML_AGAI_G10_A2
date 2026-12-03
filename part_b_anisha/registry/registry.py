"""Versioned Prompt Registry for Part B (Member 3: Anisha / Northwind Service Desk).

Loads prompt YAML files from registry/prompts/, exposes semantic-version-aware
lookups, and renders a (system, user) message pair ready to send to any
OpenAI-compatible chat completions endpoint.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

_VERSION_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def _version_key(version: str) -> Tuple[int, int, int]:
    """Parse a 'vMAJOR.MINOR.PATCH' string into a sortable tuple."""
    match = _VERSION_RE.match(version)
    if not match:
        raise ValueError(f"Prompt version must look like 'v1.0.0', got: {version!r}")
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


class PromptNotFoundError(KeyError):
    """Raised when a prompt name or version is not present in the registry."""


class PromptRegistry:
    """Loads and serves every versioned prompt definition in `prompts/*.yaml`."""

    def __init__(self, prompts_dir: Path | str | None = None) -> None:
        self.prompts_dir = Path(prompts_dir) if prompts_dir else PROMPTS_DIR
        self._prompts: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        """(Re)load every YAML file in prompts_dir into memory."""
        self._prompts.clear()
        for yaml_path in sorted(self.prompts_dir.glob("*.yaml")):
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            name = data.get("prompt_name")
            if not name:
                raise ValueError(f"{yaml_path} is missing a 'prompt_name' key.")
            self._prompts[name] = data

    def list_prompts(self) -> List[str]:
        return sorted(self._prompts.keys())

    def list_versions(self, prompt_name: str) -> List[str]:
        spec = self._get_spec(prompt_name)
        return sorted(spec["versions"].keys(), key=_version_key)

    def latest_version(self, prompt_name: str) -> str:
        return self.list_versions(prompt_name)[-1]

    def _get_spec(self, prompt_name: str) -> Dict[str, Any]:
        if prompt_name not in self._prompts:
            raise PromptNotFoundError(
                f"Unknown prompt '{prompt_name}'. Available: {self.list_prompts()}"
            )
        return self._prompts[prompt_name]

    def get(self, prompt_name: str, version: str = "latest") -> Dict[str, Any]:
        """Return the raw version payload (system, template, model_variants, changelog)."""
        spec = self._get_spec(prompt_name)
        resolved = self.latest_version(prompt_name) if version == "latest" else version
        if resolved not in spec["versions"]:
            raise PromptNotFoundError(
                f"Unknown version '{version}' for prompt '{prompt_name}'. "
                f"Available: {self.list_versions(prompt_name)}"
            )
        payload = dict(spec["versions"][resolved])
        payload["prompt_name"] = prompt_name
        payload["version"] = resolved
        payload["output_schema"] = spec.get("output_schema")
        return payload

    def model_variant(self, prompt_name: str, version: str, model_family: str) -> Dict[str, Any]:
        """Return the model_variants[model_family] block for a given prompt version."""
        payload = self.get(prompt_name, version)
        variants = payload.get("model_variants", {})
        if model_family not in variants:
            raise PromptNotFoundError(
                f"Model family '{model_family}' not configured for prompt "
                f"'{prompt_name}' version '{payload['version']}'. Available: {list(variants)}"
            )
        return variants[model_family]

    def render(self, prompt_name: str, version: str = "latest", **template_vars: Any) -> Dict[str, str]:
        """Render {system, user} messages by substituting template_vars into the template."""
        payload = self.get(prompt_name, version)
        system_msg = str(payload.get("system", "")).strip()
        template = str(payload.get("template", ""))
        try:
            user_msg = template.format(**template_vars)
        except KeyError as exc:
            raise ValueError(
                f"Missing template variable {exc} for prompt '{prompt_name}' version '{payload['version']}'."
            ) from exc
        return {"system": system_msg, "user": user_msg.strip()}
