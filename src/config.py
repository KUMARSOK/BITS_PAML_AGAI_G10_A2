"""Configuration and ontology loader for BITS_PAML_AGAI_G10_A2 Part A."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None


DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_scalar(raw: str) -> Any:
    """Convert a YAML scalar token into bool, int, float, or str."""
    value = raw.strip()
    if not value:
        return ""
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    low = value.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _strip_inline_comment(line: str) -> str:
    """Remove unquoted trailing # comments."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_fallback(text: str) -> Dict[str, Any]:
    """Minimal YAML subset parser for configs when PyYAML is unavailable."""
    raw_lines = text.splitlines()
    tokens: List[Tuple[int, str]] = []
    idx = 0
    while idx < len(raw_lines):
        cleaned = _strip_inline_comment(raw_lines[idx])
        if cleaned.strip():
            indent = len(cleaned) - len(cleaned.lstrip(" "))
            tokens.append((indent, cleaned.strip()))
        idx += 1

    def parse_block(pos: int, base_indent: int) -> Tuple[Any, int]:
        if pos >= len(tokens):
            return {}, pos
        if tokens[pos][1].startswith("- "):
            items: List[Any] = []
            while pos < len(tokens) and tokens[pos][0] == base_indent and tokens[pos][1].startswith("- "):
                items.append(_parse_scalar(tokens[pos][1][2:]))
                pos += 1
            return items, pos

        mapping: Dict[str, Any] = {}
        while pos < len(tokens):
            indent, content = tokens[pos]
            if indent < base_indent:
                break
            if indent > base_indent:
                pos += 1
                continue
            if ":" not in content:
                pos += 1
                continue
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            pos += 1
            if rest == "|":
                block_lines: List[str] = []
                if pos < len(tokens):
                    block_indent = tokens[pos][0]
                    while pos < len(tokens) and tokens[pos][0] >= block_indent:
                        block_lines.append(tokens[pos][1])
                        pos += 1
                mapping[key] = "\n".join(block_lines)
            elif rest == "":
                if pos < len(tokens) and tokens[pos][0] > indent:
                    child, pos = parse_block(pos, tokens[pos][0])
                    mapping[key] = child
                else:
                    mapping[key] = {}
            else:
                mapping[key] = _parse_scalar(rest)
        return mapping, pos

    parsed, _ = parse_block(0, tokens[0][0] if tokens else 0)
    return parsed if isinstance(parsed, dict) else {}


def load_yaml_file(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file using PyYAML if available, else the fallback parser."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    raw = file_path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(raw)
        return loaded if isinstance(loaded, dict) else {}
    return _parse_yaml_fallback(raw)


def load_app_config(
    config_path: str | Path | None = None,
    ontology_path: str | Path | None = None,
    prompts_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Load combined Part A application config, ontology, and prompt templates."""
    cfg_file = Path(config_path) if config_path else DEFAULT_REPO_ROOT / "configs" / "config.yaml"
    ont_file = Path(ontology_path) if ontology_path else DEFAULT_REPO_ROOT / "configs" / "ontology.yaml"
    prm_file = Path(prompts_path) if prompts_path else DEFAULT_REPO_ROOT / "configs" / "prompts_part_a.yaml"

    config = load_yaml_file(cfg_file)
    config["ontology"] = load_yaml_file(ont_file)
    config["prompts"] = load_yaml_file(prm_file)
    return config
