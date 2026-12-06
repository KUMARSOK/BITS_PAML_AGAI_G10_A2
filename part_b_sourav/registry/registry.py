"""Versioned Prompt Registry for Part B (Member 1: Sourav / Nimbus Cloud Ops)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_VERSION_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def _version_key(version: str) -> Tuple[int, int, int]:
    match = _VERSION_RE.match(version)
    if not match:
        raise ValueError(f"Prompt version must match 'vMAJOR.MINOR.PATCH', got: {version!r}")
    return tuple(int(p) for p in match.groups())  # type: ignore[return-value]


class PromptNotFoundError(KeyError):
    """Raised when a prompt name, version, or model variant does not exist."""


class PromptRegistry:
    """Loads versioned YAML prompts and renders system/user messages."""

    def __init__(self, prompts_dir: Path | str | None = None) -> None:
        self.prompts_dir = Path(prompts_dir) if prompts_dir else PROMPTS_DIR
        self._prompts: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        self._prompts.clear()
        for yaml_path in sorted(self.prompts_dir.glob("*.yaml")):
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            name = data.get("id") or data.get("prompt_name")
            if not name:
                raise ValueError(f"{yaml_path} is missing 'id' / 'prompt_name'.")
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
            raise PromptNotFoundError(f"Unknown prompt '{prompt_name}'. Available: {self.list_prompts()}")
        return self._prompts[prompt_name]

    def get(
        self,
        prompt_name: str,
        version: str = "latest",
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return a versioned prompt entry, optionally resolving a model_variant."""
        spec = self._get_spec(prompt_name)
        resolved = self.latest_version(prompt_name) if version == "latest" else version
        if resolved not in spec["versions"]:
            raise PromptNotFoundError(
                f"Unknown version '{version}' for '{prompt_name}'. Available: {self.list_versions(prompt_name)}"
            )
        payload = dict(spec["versions"][resolved])
        payload["id"] = spec.get("id", prompt_name)
        payload["prompt_name"] = prompt_name
        payload["version"] = resolved
        payload["owner"] = spec.get("owner")
        payload["task_type"] = spec.get("task_type")
        payload["description"] = spec.get("description")
        payload["input_schema"] = spec.get("input_schema")
        payload["output_schema"] = spec.get("output_schema")
        if model is not None:
            variants = payload.get("model_variants", {})
            if model in variants:
                payload["selected_model_variant"] = variants[model]
            else:
                matched = next(
                    (v for v in variants.values() if v.get("model_name") == model),
                    None,
                )
                if matched is None:
                    raise PromptNotFoundError(
                        f"Model '{model}' missing for '{prompt_name}' '{resolved}'."
                    )
                payload["selected_model_variant"] = matched
        return payload

    def model_variant(self, prompt_name: str, version: str, model_family: str) -> Dict[str, Any]:
        payload = self.get(prompt_name, version)
        variants = payload.get("model_variants", {})
        if model_family not in variants:
            raise PromptNotFoundError(
                f"Model family '{model_family}' missing for '{prompt_name}' '{payload['version']}'."
            )
        return variants[model_family]

    def render(self, prompt_name: str, version: str = "latest", **template_vars: Any) -> Dict[str, str]:
        payload = self.get(prompt_name, version)
        system_msg = str(payload.get("system", "")).strip()
        template = str(payload.get("template", ""))
        try:
            user_msg = template.format(**template_vars)
        except KeyError as exc:
            raise ValueError(
                f"Missing template variable {exc} for '{prompt_name}' version '{payload['version']}'."
            ) from exc
        return {"system": system_msg, "user": user_msg.strip()}

