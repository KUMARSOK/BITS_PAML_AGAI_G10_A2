"""One-command CLI evaluation runner for Part B (Member 1: Sourav / Nimbus Cloud Ops).

Usage:
    python part_b_sourav/eval/evaluate.py --model mock
    python part_b_sourav/eval/evaluate.py --model mock --task anomaly_triage --prompt-version v1.1.0
    python part_b_sourav/eval/evaluate.py --model qwen --task anomaly_triage
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from pydantic import ValidationError

from part_b_sourav.eval.metrics import (
    compute_latency_percentiles,
    estimate_cost_usd,
    repair_prompt_suffix,
    score_against_expected,
    validate_output,
)
from part_b_sourav.models.model_clients import build_client, load_model_config
from part_b_sourav.registry.registry import PromptRegistry
from part_b_sourav.schemas.business_models import TASK_SCHEMAS

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_golden(task: Optional[str] = None, golden_path: Path = GOLDEN_PATH) -> List[Dict[str, Any]]:
    cases = [json.loads(ln) for ln in golden_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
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
    resolved_ver = registry.latest_version(task) if prompt_version == "latest" else prompt_version
    base_row = {
        "case_id": case["case_id"],
        "task": task,
        "adversarial": bool(case.get("adversarial", False)),
        "adversarial_category": case.get("adversarial_category"),
        "model_family": model_family,
        "prompt_version": resolved_ver,
    }

    try:
        validated_input = input_model.model_validate(case["input"])
    except ValidationError as exc:
        expected_rej = bool(case.get("expect_input_schema_rejection", False))
        return {
            **base_row,
            "input_rejected": True,
            "expected_input_rejection": expected_rej,
            "input_rejection_matches_expectation": expected_rej,
            "schema_valid_first_pass": None,
            "schema_valid_after_repair": None,
            "task_metric_score": None,
            "checks": {},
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
            "checks": {},
            "latency_sec": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": "Expected input schema rejection but input validated.",
        }

    template_vars = validated_input.model_dump(mode="json")
    rendered = registry.render(task, resolved_ver, **template_vars)

    resp1 = client.complete(task, rendered["system"], rendered["user"], template_vars)
    try:
        parsed1 = _extract_json(resp1.raw_text)
    except ValueError:
        parsed1 = {}

    inst1, err1 = validate_output(output_model, parsed1, task=task, input_instance=validated_input)
    valid_first = inst1 is not None
    valid_after = valid_first
    final_inst = inst1
    total_lat = resp1.latency_sec
    in_tok, out_tok = resp1.input_tokens, resp1.output_tokens
    final_err = err1

    if not valid_first:
        resp2 = client.complete(
            task,
            rendered["system"],
            rendered["user"] + repair_prompt_suffix(err1 or "Invalid JSON"),
            template_vars,
        )
        total_lat += resp2.latency_sec
        in_tok += resp2.input_tokens
        out_tok += resp2.output_tokens
        try:
            parsed2 = _extract_json(resp2.raw_text)
        except ValueError:
            parsed2 = {}
        inst2, err2 = validate_output(output_model, parsed2, task=task, input_instance=validated_input)
        if inst2 is not None:
            valid_after = True
            final_inst = inst2
            final_err = None
        else:
            final_err = err2

    if final_inst is not None:
        score, checks = score_against_expected(task, final_inst.model_dump(), case.get("expected", {}))
    else:
        score, checks = 0.0, {}

    return {
        **base_row,
        "input_rejected": False,
        "expected_input_rejection": False,
        "input_rejection_matches_expectation": True,
        "schema_valid_first_pass": valid_first,
        "schema_valid_after_repair": valid_after,
        "task_metric_score": score,
        "checks": checks,
        "latency_sec": round(total_lat, 6),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "error": final_err,
    }


def evaluate(
    *,
    provider: str = "mock",
    task: Optional[str] = None,
    prompt_version: str = "latest",
    save_results: bool = True,
) -> Dict[str, Any]:
    cfg = load_model_config()
    client = build_client(provider, cfg)
    registry = PromptRegistry()
    cases = load_golden(task=task)
    if not cases:
        raise ValueError(f"No golden cases found for task={task!r}.")

    rows = [run_case(c, registry, client, prompt_version, client.family) for c in cases]
    gate_rows = [r for r in rows if r["expected_input_rejection"]]
    gen_rows = [r for r in rows if not r["input_rejected"] and not r["expected_input_rejection"]]

    in_tok = sum(r["input_tokens"] for r in rows)
    out_tok = sum(r["output_tokens"] for r in rows)
    p50, p95 = compute_latency_percentiles([r["latency_sec"] for r in gen_rows])
    summary = {
        "model": provider,
        "task_filter": task or "all",
        "prompt_version": prompt_version,
        "total_cases": len(rows),
        "input_schema_gate_cases": len(gate_rows),
        "input_schema_gate_pass_rate": (
            round(sum(1 for r in gate_rows if r["input_rejection_matches_expectation"]) / len(gate_rows), 4)
            if gate_rows
            else None
        ),
        "schema_validity_first_pass_rate": (
            round(sum(1 for r in gen_rows if r["schema_valid_first_pass"]) / len(gen_rows), 4)
            if gen_rows
            else 0.0
        ),
        "schema_validity_after_repair_rate": (
            round(sum(1 for r in gen_rows if r["schema_valid_after_repair"]) / len(gen_rows), 4)
            if gen_rows
            else 0.0
        ),
        "avg_task_metric_score": (
            round(statistics.mean(r["task_metric_score"] for r in gen_rows), 4)
            if gen_rows
            else 0.0
        ),
        "p50_latency_sec": p50,
        "p95_latency_sec": p95,
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "estimated_cost_usd": estimate_cost_usd(in_tok, out_tok, client.family, cfg.get("cost_per_1k_tokens_usd", {})),
    }

    if save_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ver_tag = f"_{prompt_version}" if prompt_version != "latest" else ""
        suffix = f"{task or 'all'}{ver_tag}"
        (RESULTS_DIR / f"eval_{provider}_{suffix}.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8"
        )
        csv_fields = [
            "case_id",
            "task",
            "adversarial",
            "adversarial_category",
            "model_family",
            "prompt_version",
            "input_rejected",
            "expected_input_rejection",
            "input_rejection_matches_expectation",
            "schema_valid_first_pass",
            "schema_valid_after_repair",
            "task_metric_score",
            "latency_sec",
            "input_tokens",
            "output_tokens",
            "error",
        ]
        with (RESULTS_DIR / f"eval_{provider}_{suffix}_per_case.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    return {"summary": summary, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Part B Evaluation Runner (Member 1: Sourav)")
    parser.add_argument("--model", default="mock", choices=["mock", "qwen", "deepseek", "gpt_oss"])
    parser.add_argument("--task", default=None, choices=list(TASK_SCHEMAS.keys()))
    parser.add_argument("--prompt-version", default="latest")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    res = evaluate(
        provider=args.model,
        task=args.task,
        prompt_version=args.prompt_version,
        save_results=not args.no_save,
    )
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
