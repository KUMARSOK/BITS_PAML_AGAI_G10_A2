"""Generates the <=8-page Part B technical report for Member 1 (Sourav)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from part_b_sourav.registry.registry import PromptRegistry
from part_b_sourav.token_count import count_prompt_tokens

RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"
OUTPUT_DOCX = Path(__file__).resolve().parents[1] / "Part_B_Report_Sourav.docx"
TASKS = [
    "anomaly_triage",
    "billing_log_sanitization",
    "root_cause_remediation",
    "stakeholder_finops_brief",
]


def load_json(name: str) -> dict:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def add_table(doc: Document, headers: list, rows: list) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    for idx, text in enumerate(headers):
        table.rows[0].cells[idx].text = text
    for row in rows:
        cells = table.add_row().cells
        for idx, val in enumerate(row):
            cells[idx].text = str(val)
    doc.add_paragraph("")


def build_report() -> None:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)

    registry = PromptRegistry()

    title = doc.add_heading("PCAM* ZG516 Applied Generative AI — Assignment 2 (Part B, Individual)", level=0)
    title.runs[0].font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    doc.add_paragraph("Member 1: Sourav | Repo: KUMARSOK/BITS_PAML_AGAI_G10_A2/part_b_sourav | Nimbus Cloud Ops")

    doc.add_heading("1. Organisation, Use Case & Data Statement", level=1)
    doc.add_paragraph(
        "Simulated organisation: Nimbus Cloud Ops, a fictitious multi-cloud FinOps & SRE operations team. "
        "The workflow chains four versioned prompts into a Cloud/FinOps Cost Anomaly & Incident Triage "
        "Assistant: (1) Anomaly Triage & SLA Assignment, (2) Billing Log Sanitization & Credential Compliance, "
        "(3) Root-Cause & Remediation Planning, and (4) Executive Stakeholder FinOps Brief Drafting. All data "
        "in data/golden_set.jsonl is 100% synthetic with masked identifiers (see DATA_STATEMENT.md); zero real "
        "PII and zero closed/proprietary model APIs are used."
    )

    doc.add_heading("2. Versioned Prompt Registry (>= 4,000 tokens, >= 500/prompt)", level=1)
    prompt_rows, total_tokens = [], 0
    for name in registry.list_prompts():
        latest = registry.latest_version(name)
        tokens = count_prompt_tokens(registry, name, latest)
        total_tokens += tokens
        prompt_rows.append([name, ", ".join(registry.list_versions(name)), latest, tokens])
    add_table(doc, ["Prompt", "Versions", "Latest", "Tokens (latest)"], prompt_rows)
    doc.add_paragraph(f"Total tokens across latest versions: {total_tokens} (requirement: >= 4000).")

    doc.add_heading("3. Pydantic v2 Schemas & Business-Rule Validators", level=1)
    add_table(doc, ["Task", "Output Model", "Key Business Rules Enforced"], [
        ["Anomaly Triage", "AnomalyTriageOutput", "sla_minutes matches severity matrix; cryptomining_security forces SecOps escalation + SEV1/SEV2; prod >=2x spike >=$1k cannot be SEV4_low"],
        ["Billing Log Sanitization", "BillingSanitizationOutput", "sanitized_log rejects raw AKIA keys, Bearer/sk- tokens, emails, IPv4s, 12-digit IDs; credential leak forces is_shareable_externally=False"],
        ["Root-Cause & Remediation", "RootCauseOutput", "compromised_iam_key forces requires_key_rotation=True; insufficient_telemetry caps confidence<=0.35 and savings=0.0"],
        ["Stakeholder FinOps Brief", "StakeholderBriefOutput", "sign_off is immutable; executive_summary cites event_id; SEV1_critical forces executive_urgent + CFO escalation + budget freeze"],
    ])

    doc.add_heading("4. Golden Set (>= 20 cases, >= 4 adversarial)", level=1)
    golden_path = Path(__file__).resolve().parents[1] / "data" / "golden_set.jsonl"
    cases = [json.loads(ln) for ln in golden_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task: dict = {}
    for c in cases:
        by_task.setdefault(c["task"], {"total": 0, "adversarial": 0})
        by_task[c["task"]]["total"] += 1
        by_task[c["task"]]["adversarial"] += int(bool(c.get("adversarial")))
    add_table(doc, ["Task", "Total Cases", "Adversarial Cases"], [
        [t, by_task.get(t, {}).get("total", 0), by_task.get(t, {}).get("adversarial", 0)] for t in TASKS
    ])
    doc.add_paragraph(
        f"Total: {len(cases)} cases, {sum(int(bool(c.get('adversarial'))) for c in cases)} adversarial "
        "(categories: injection, missing_field, ambiguous, out_of_scope)."
    )

    doc.add_heading("5. Cross-Model Evaluation Results (3 Open-Weight Families vs. Mock)", level=1)
    doc.add_paragraph(
        "All three required open-weight families—Qwen (qwen2.5:3b), DeepSeek-R1 (deepseek-r1:1.5b), "
        "and OpenAI gpt-oss-20b (gpt-oss:20b)—were evaluated live via local Ollama on all 24 golden cases "
        "(22 generation + 2 input-schema gate) on a 16 GB RAM CPU host."
    )
    model_rows = []
    for label, fname in [
        ("mock (offline simulator)", "eval_mock_all.json"),
        ("qwen (qwen2.5:3b)", "eval_qwen_all.json"),
        ("deepseek (deepseek-r1:1.5b)", "eval_deepseek_all.json"),
        ("gpt_oss (gpt-oss:20b)", "eval_gpt_oss_all.json"),
    ]:
        s = load_json(fname).get("summary", {})
        model_rows.append([
            label,
            s.get("input_schema_gate_pass_rate", "TBD"),
            s.get("schema_validity_first_pass_rate", "TBD"),
            s.get("schema_validity_after_repair_rate", "TBD"),
            s.get("avg_task_metric_score", "TBD"),
            f"{s.get('p50_latency_sec', 'TBD')} / {s.get('p95_latency_sec', 'TBD')}",
            f"{s.get('total_input_tokens', 'TBD')} / {s.get('total_output_tokens', 'TBD')}",
        ])
    add_table(doc, ["Model Family", "Input Gate", "1st-Pass Valid", "Post-Repair Valid", "Avg Metric", "P50 / P95 (s)", "In / Out Tokens"], model_rows)

    def _task_scores(fname: str) -> dict:
        out: dict = {}
        for r in load_json(fname).get("rows", []):
            if not r.get("input_rejected") and not r.get("expected_input_rejection"):
                out.setdefault(r["task"], []).append(r)
        return out

    by_model_task = {
        m: _task_scores(f"eval_{m}_all.json")
        for m in ("qwen", "deepseek", "gpt_oss")
    }
    eval_rows = []
    for t in TASKS:
        row = [t]
        for m in ("qwen", "deepseek", "gpt_oss"):
            rs = by_model_task[m].get(t, [])
            if rs:
                v2 = round(sum(1 for r in rs if r["schema_valid_after_repair"]) / len(rs), 4)
                sc = round(sum(r["task_metric_score"] for r in rs) / len(rs), 4)
                row.append(f"{sc} (valid={v2})")
            else:
                row.append("TBD")
        eval_rows.append(row)
    add_table(doc, ["Task", "qwen2.5:3b (Score / Valid)", "deepseek-r1:1.5b (Score / Valid)", "gpt-oss:20b (Score / Valid)"], eval_rows)

    doc.add_heading("6. Failure Analysis (>= 3 Observed Engineering Cases)", level=1)
    add_table(doc, ["ID", "Category", "Observed Failure Mode", "Root Cause", "Implemented / Recommended Mitigation"], [
        ["FB-01 (FIN-GC-07 / 14 / 16)", "business_rule_and_repair", "qwen2.5:3b failed 1st pass on FIN-GC-07 (confidence > 0.50); gpt-oss:20b failed 1st pass on FIN-GC-14/16 (root_cause_remediation).", "First-pass JSON occasionally misses domain caps or required boolean flags under 0-temperature single-shot generation.", "Automatic Pydantic repair-retry fed the exact validation error back, recovering 1.0 post-repair validity on both models."],
        ["FB-02 (FIN-GC-02/05)", "reasoning_tag_truncation", "deepseek-r1:1.5b failed JSON extraction on 7/22 cases (0.6818 post-repair validity, 174.34s P95).", "Verbose <think>...</think> chains consumed 27,977 output tokens (9.5x Qwen) and hit max_output_tokens=1200 before closing JSON.", "Hold deepseek-r1:1.5b at canary stage; use qwen2.5:3b (CPU) or gpt-oss:20b (GPU) for production JSON workloads."],
        ["FB-03 (FIN-GC-11 & 19)", "policy_drift", "gpt-oss:20b marked FIN-GC-11 (masked email+IP) as is_shareable_externally=True; both qwen and gpt-oss mapped FIN-GC-19 out_of_scope to insufficient_telemetry.", "Model reasoned that masked PII makes logs externally shareable, overriding defense-in-depth rule; zero-savings semantics overlapped.", "Enforce deterministic regex/entity post-check (shareable=False if any entity detected) and add negative routing example in v1.1.0."],
    ])

    doc.add_heading("7. Migration Plan & Per-Prompt Model Selection (Day 13)", level=1)
    doc.add_paragraph(
        "See MIGRATION_PLAN.md for full regression gates and rollback steps. Evidence-based selection: "
        "promote qwen2.5:3b for billing_log_sanitization (1.0), root_cause_remediation (0.9444), and "
        "stakeholder_finops_brief (1.0) because it is the only model meeting the <90s P95 latency gate on CPU (48.72s). "
        "Pin gpt-oss:20b as canary for anomaly_triage (1.0 task metric, 0.9697 overall) once GPU-hosted so P95 < 90s; "
        "reject deepseek-r1:1.5b due to 174.34s P95 and 0.6818 post-repair validity."
    )

    doc.add_heading("8. AI-Assistant Usage Declaration & Individual Lessons Learned", level=1)
    doc.add_paragraph(
        "AI-Assistant Usage Declaration: An AI coding assistant was used under direct supervision by Sourav "
        "(Member 1) to accelerate scaffolding of the prompt registry, Pydantic schema validators, evaluation "
        "harness, and report generator; all FinOps domain rules, prompt specifications, golden cases, and "
        "validation tests were reviewed and verified by the author."
    )
    doc.add_paragraph(
        "Lessons Learned (Sourav, M1): Treating Pydantic @model_validator checks and cross-field input/output "
        "invariants as first-class contract gates caught subtle failure modes—such as Python Enum stringification "
        "mismatches and prompt-injection attempts targeting immutable executive sign-offs—that standard JSON "
        "schema checks alone miss. Decoupling prompt versions (YAML) from open-weight endpoint configuration "
        "enables reproducible CI validation offline and clean canary promotion when live weights are attached."
    )

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOCX))
    print(f"Generated {OUTPUT_DOCX}")


if __name__ == "__main__":
    build_report()

