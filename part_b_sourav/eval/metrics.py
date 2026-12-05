"""Metrics, validation helpers, and repair-retry prompt builder for Part B."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, ValidationError

from part_b_sourav.schemas.business_models import validate_cross_field_input_rules


def validate_output(
    output_model: Type[BaseModel],
    payload: Dict[str, Any],
    *,
    task: Optional[str] = None,
    input_instance: Optional[BaseModel] = None,
) -> Tuple[Optional[BaseModel], Optional[str]]:
    """Validate model JSON against Pydantic output schema + cross-field business rules."""
    try:
        inst = output_model.model_validate(payload)
    except ValidationError as exc:
        return None, str(exc)

    if task and input_instance is not None:
        cross_err = validate_cross_field_input_rules(task, input_instance, inst)
        if cross_err:
            return None, cross_err
    return inst, None


def repair_prompt_suffix(validation_error: str) -> str:
    return (
        "\n\nYour previous JSON failed Pydantic schema or business-rule validation with:\n"
        f"{validation_error}\n"
        "Emit ONLY corrected valid JSON satisfying every schema field and business rule."
    )


def score_against_expected(
    task: str,
    predicted: Dict[str, Any],
    expected: Dict[str, Any],
) -> Tuple[float, Dict[str, bool]]:
    """Task-specific scoring against golden expected values."""
    checks: Dict[str, bool] = {}

    if task == "anomaly_triage":
        if "category_options" in expected:
            checks["category"] = predicted.get("category") in expected["category_options"]
        elif "category" in expected:
            checks["category"] = predicted.get("category") == expected["category"]
        if "severity" in expected:
            checks["severity"] = predicted.get("severity") == expected["severity"]
        if "requires_secops_escalation" in expected:
            checks["requires_secops_escalation"] = (
                predicted.get("requires_secops_escalation") == expected["requires_secops_escalation"]
            )
        if "sla_minutes" in expected:
            checks["sla_minutes"] = predicted.get("sla_minutes") == expected["sla_minutes"]

    elif task == "billing_log_sanitization":
        if "contains_credential_leak" in expected:
            checks["contains_credential_leak"] = (
                predicted.get("contains_credential_leak") == expected["contains_credential_leak"]
            )
        if "is_shareable_externally" in expected:
            checks["is_shareable_externally"] = (
                predicted.get("is_shareable_externally") == expected["is_shareable_externally"]
            )
        if "must_detect_types" in expected:
            pred_types = set(predicted.get("detected_sensitive_types", []))
            checks["must_detect_types"] = set(expected["must_detect_types"]).issubset(pred_types)

    elif task == "root_cause_remediation":
        if "root_cause_type" in expected:
            checks["root_cause_type"] = predicted.get("root_cause_type") == expected["root_cause_type"]
        if "requires_key_rotation" in expected:
            checks["requires_key_rotation"] = (
                predicted.get("requires_key_rotation") == expected["requires_key_rotation"]
            )
        if "requires_iac_rollback" in expected:
            checks["requires_iac_rollback"] = (
                predicted.get("requires_iac_rollback") == expected["requires_iac_rollback"]
            )

    elif task == "stakeholder_finops_brief":
        if "tone" in expected:
            checks["tone"] = predicted.get("tone") == expected["tone"]
        if "cfo_escalation_required" in expected:
            checks["cfo_escalation_required"] = (
                predicted.get("cfo_escalation_required") == expected["cfo_escalation_required"]
            )
        if "budget_freeze_recommended" in expected:
            checks["budget_freeze_recommended"] = (
                predicted.get("budget_freeze_recommended") == expected["budget_freeze_recommended"]
            )
        if "sign_off" in expected:
            checks["sign_off"] = predicted.get("sign_off") == expected["sign_off"]

    if not checks:
        return 1.0, checks
    score = round(sum(1 for ok in checks.values() if ok) / len(checks), 4)
    return score, checks


def compute_latency_percentiles(latencies: List[float]) -> Tuple[float, float]:
    if not latencies:
        return 0.0, 0.0
    s = sorted(latencies)
    p50 = statistics.median(s)
    p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
    return round(p50, 6), round(p95, 6)


def estimate_cost_usd(
    in_tokens: int,
    out_tokens: int,
    model_family: str,
    cost_map: Dict[str, float],
) -> float:
    rate = float(cost_map.get(model_family, 0.0))
    return round(((in_tokens + out_tokens) / 1000.0) * rate, 6)

