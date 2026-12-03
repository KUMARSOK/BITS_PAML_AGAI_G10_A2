"""Evaluation metrics for Part B: schema validity, task-metric scoring against
golden labels, latency percentiles, token usage, and rough cost estimation.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ValidationError


def validate_output(output_model: type[BaseModel], raw_json: Dict[str, Any]) -> Tuple[Optional[BaseModel], Optional[str]]:
    """Validate a raw dict against a Pydantic output model. Returns (instance, error_str)."""
    try:
        return output_model.model_validate(raw_json), None
    except ValidationError as exc:
        return None, str(exc)


def repair_prompt_suffix(error_text: str) -> str:
    """Build a short repair instruction appended to the user message on a retry."""
    return (
        "\n\nYour previous response was INVALID. Validation error:\n"
        f"{error_text}\n"
        "Return ONLY a corrected JSON object that fixes every violation above, with no "
        "extra commentary."
    )


def score_against_expected(task: str, predicted: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    """Generic per-case task-metric scorer.

    Conventions in `expected`:
      - "<field>": exact-match comparison against predicted[field].
      - "<field>_options": predicted[field] must be IN this list (ambiguous-case leniency).
      - "<field>_any": only checks predicted[field] is present/truthy-typed (no value assertion).
      - "min_detected_pii": predicted["detected_pii"] must have length >= this value.
      - "must_mask_types": every listed PII type must appear in predicted["detected_pii"][*]["type"].
    """
    checks: Dict[str, bool] = {}

    if "min_detected_pii" in expected:
        detected = predicted.get("detected_pii", [])
        checks["min_detected_pii"] = len(detected) >= int(expected["min_detected_pii"])

    if "must_mask_types" in expected:
        detected_types = {e.get("type") for e in predicted.get("detected_pii", [])}
        required_types = set(expected["must_mask_types"])
        checks["must_mask_types"] = required_types.issubset(detected_types)

    for key, value in expected.items():
        if key in ("min_detected_pii", "must_mask_types"):
            continue
        if key.endswith("_options"):
            field = key[: -len("_options")]
            checks[key] = predicted.get(field) in value
        elif key.endswith("_any"):
            field = key[: -len("_any")]
            checks[key] = field in predicted
        else:
            checks[key] = predicted.get(key) == value

    total = len(checks) or 1
    passed = sum(1 for v in checks.values() if v)
    return {"checks": checks, "task_metric_score": round(passed / total, 3)}


def compute_latency_percentiles(latencies_sec: List[float]) -> Dict[str, float]:
    if not latencies_sec:
        return {"p50_latency_sec": 0.0, "p95_latency_sec": 0.0}
    ordered = sorted(latencies_sec)
    p50 = statistics.median(ordered)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {"p50_latency_sec": round(p50, 4), "p95_latency_sec": round(p95, 4)}


def estimate_cost_usd(input_tokens: int, output_tokens: int, cost_per_1k: float) -> float:
    return round(((input_tokens + output_tokens) / 1000.0) * cost_per_1k, 6)
