"""One-command CLI evaluation runner for Part B (Member 3: Anisha).

Usage:
    python evaluate.py --model mock --task ticket_classification
    python evaluate.py --model mock                 # run every task's golden cases
    python evaluate.py --model qwen --prompt-version v1.1.0 --task ticket_classification
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT))

from pydantic import ValidationError

from part_b_anisha.eval.metrics import (
    compute_latency_percentiles,
    estimate_cost_usd,
    repair_prompt_suffix,
    score_against_expected,
    validate_output,
)
from part_b_anisha.models.model_clients import build_client, load_model_config
from part_b_anisha.registry.registry import PromptRegistry
from part_b_anisha.schemas.business_models import TASK_SCHEMAS

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_golden(task: Optional[str] = None) -> List[Dict[str, Any]]:
    cases = [json.loads(ln) for ln in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if task:
        cases = [c for c in cases if c["task"] == task]
    return cases


def _extract_json(raw_text: str) -> Dict[str, Any]:
    start, end = raw_text.find("{"), raw_text.rfind("}") + 1
    if start == -1 or end <= start:
        raise ValueError(f"No JSON object found in model output: {raw_text[:200]!r}")
    return json.loads(raw_text[start:end])


def run_case(
    case: Dict[str, Any],
    registry: PromptRegistry,
    client: Any,
    prompt_version: str,
    model_family: str,
) -> Dict[str, Any]:
    task = case["task"]
    input_model, output_model = TASK_SCHEMAS[task]
    base_row = {
        "case_id": case["case_id"],
        "task": task,
        "adversarial": case.get("adversarial", False),
        "adversarial_category": case.get("adversarial_category"),
        "model_family": model_family,
        "prompt_version": prompt_version,
    }

    # 1. Input-schema validation gate (mirrors request validation ahead of any model call).
    try:
        validated_input = input_model.model_validate(case["input"])
    except ValidationError as exc:
        expected_rejection = bool(case.get("expect_input_schema_rejection", False))
        return {
            **base_row,
            "input_rejected": True,
            "expected_input_rejection": expected_rejection,
            "input_rejection_matches_expectation": expected_rejection,
            "schema_valid_first_pass": None,
            "schema_valid_after_repair": None,
            "task_metric_score": None,
            "latency_sec": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": str(exc)[:300],
        }

    if case.get("expect_input_schema_rejection"):
        return {
            **base_row,
            "input_rejected": False,
            "expected_input_rejection": True,
            "input_rejection_matches_expectation": False,
            "schema_valid_first_pass": None,
            "schema_valid_after_repair": None,
            "task_metric_score": None,
            "latency_sec": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": "Expected input schema rejection but input validated successfully.",
        }

    template_vars = validated_input.model_dump()
    rendered = registry.render(task, prompt_version, **template_vars)

    # 2. First-pass model call + output schema validation.
    resp1 = client.complete(task, rendered["system"], rendered["user"], template_vars)
    try:
        parsed1 = _extract_json(resp1.raw_text)
    except ValueError:
        parsed1 = {}
    instance1, error1 = validate_output(output_model, parsed1)
    schema_valid_first_pass = instance1 is not None

    # 3. One repair-retry turn when the first pass fails schema validation.
    schema_valid_after_repair = schema_valid_first_pass
    final_instance = instance1
    total_latency = resp1.latency_sec
    total_in_tokens, total_out_tokens = resp1.input_tokens, resp1.output_tokens

    if not schema_valid_first_pass:
        repaired_user = rendered["user"] + repair_prompt_suffix(error1 or "Unknown validation error.")
        resp2 = client.complete(task, rendered["system"], repaired_user, template_vars)
        total_latency += resp2.latency_sec
        total_in_tokens += resp2.input_tokens
        total_out_tokens += resp2.output_tokens
        try:
            parsed2 = _extract_json(resp2.raw_text)
        except ValueError:
            parsed2 = {}
        instance2, error2 = validate_output(output_model, parsed2)
        schema_valid_after_repair = instance2 is not None
        final_instance = instance2 or instance1

    task_metric: Dict[str, Any] = {"task_metric_score": None, "checks": {}}
    if final_instance is not None and case.get("expected"):
        task_metric = score_against_expected(task, final_instance.model_dump(), case["expected"])

    return {
        **base_row,
        "input_rejected": False,
        "expected_input_rejection": False,
        "input_rejection_matches_expectation": True,
        "schema_valid_first_pass": schema_valid_first_pass,
        "schema_valid_after_repair": schema_valid_after_repair,
        "task_metric_score": task_metric.get("task_metric_score"),
        "checks": task_metric.get("checks"),
        "latency_sec": round(total_latency, 6),
        "input_tokens": total_in_tokens,
        "output_tokens": total_out_tokens,
        "error": None if schema_valid_after_repair else (error1 or "schema validation failed"),
    }


def run_evaluation(model: str = "mock", task: Optional[str] = None, prompt_version: str = "latest") -> Dict[str, Any]:
    registry = PromptRegistry()
    config = load_model_config()
    client = build_client(model, config)
    cases = load_golden(task)
    if not cases:
        raise ValueError(f"No golden cases found for task={task!r} in {GOLDEN_PATH}")

    rows: List[Dict[str, Any]] = []
    for case in cases:
        resolved_version = registry.latest_version(case["task"]) if prompt_version == "latest" else prompt_version
        rows.append(run_case(case, registry, client, resolved_version, model))

    scored_rows = [r for r in rows if r["task_metric_score"] is not None]
    schema_rows = [r for r in rows if r["schema_valid_first_pass"] is not None]
    input_gate_rows = [r for r in rows if r["expected_input_rejection"]]

    cost_per_1k = float(config.get("cost_per_1k_tokens_usd", {}).get(model, 0.0))
    summary = {
        "model": model,
        "task_filter": task,
        "prompt_version": prompt_version,
        "total_cases": len(rows),
        "input_schema_gate_cases": len(input_gate_rows),
        "input_schema_gate_pass_rate": (
            round(sum(r["input_rejection_matches_expectation"] for r in input_gate_rows) / len(input_gate_rows), 3)
            if input_gate_rows
            else None
        ),
        "schema_validity_first_pass_rate": (
            round(sum(r["schema_valid_first_pass"] for r in schema_rows) / len(schema_rows), 3) if schema_rows else None
        ),
        "schema_validity_after_repair_rate": (
            round(sum(r["schema_valid_after_repair"] for r in schema_rows) / len(schema_rows), 3) if schema_rows else None
        ),
        "avg_task_metric_score": (
            round(sum(r["task_metric_score"] for r in scored_rows) / len(scored_rows), 3) if scored_rows else None
        ),
        **compute_latency_percentiles([r["latency_sec"] for r in rows]),
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "estimated_cost_usd": estimate_cost_usd(
            sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows), cost_per_1k
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = task or "all_tasks"
    if prompt_version != "latest":
        suffix = f"{suffix}_{prompt_version}"
    out_json = RESULTS_DIR / f"eval_{model}_{suffix}.json"
    out_csv = RESULTS_DIR / f"eval_{model}_{suffix}_per_case.csv"
    out_json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "case_id", "task", "adversarial", "adversarial_category", "input_rejected",
            "expected_input_rejection", "input_rejection_matches_expectation",
            "schema_valid_first_pass", "schema_valid_after_repair", "task_metric_score",
            "latency_sec", "input_tokens", "output_tokens", "model_family", "prompt_version", "error",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2))
    print(f"Saved {out_json} and {out_csv}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part B one-command evaluation CLI (Member 3: Anisha)")
    parser.add_argument("--model", default="mock", choices=["mock", "qwen", "deepseek", "gpt_oss"])
    parser.add_argument(
        "--task",
        default=None,
        choices=["ticket_classification", "pii_redaction_compliance", "root_cause_resolution", "customer_response_drafting"],
    )
    parser.add_argument("--prompt-version", default="latest")
    args = parser.parse_args()
    run_evaluation(model=args.model, task=args.task, prompt_version=args.prompt_version)
