"""Generates the <=8-page Part B technical report (DOCX + PDF) for Member 1 (Sourav)."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from part_b_sourav.registry.registry import PromptRegistry
from part_b_sourav.token_count import count_prompt_tokens

PART_B_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PART_B_DIR / "eval" / "results"
DIAGRAM_PATH = Path(__file__).resolve().parent / "workflow_diagram.png"
OUTPUT_DOCX = PART_B_DIR / "Part_B_Report_Sourav.docx"
OUTPUT_PDF = PART_B_DIR / "report.pdf"

TASKS = [
    ("anomaly_triage", "Classifier + SLA", "AnomalyTriageInput", "AnomalyTriageOutput"),
    ("billing_log_sanitization", "Extractor + Redactor", "BillingSanitizationInput", "BillingSanitizationOutput"),
    ("root_cause_remediation", "Diagnostician + Planner", "RootCauseInput", "RootCauseOutput"),
    ("stakeholder_finops_brief", "Executive Brief Writer", "StakeholderBriefInput", "StakeholderBriefOutput"),
]


def load_json(name: str) -> Dict[str, Any]:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def render_workflow_diagram(out_path: Path = DIAGRAM_PATH) -> Path:
    """Render a crisp 4-prompt Nimbus Cloud Ops workflow diagram to PNG via PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=920, height=230)
    navy = (0.11, 0.21, 0.36)
    slate = (0.24, 0.33, 0.45)
    fill_step = (0.94, 0.96, 0.99)
    fill_gate = (0.90, 0.97, 0.93)
    border_gate = (0.14, 0.52, 0.32)
    text_dark = (0.10, 0.12, 0.16)

    page.insert_text(
        (20, 22),
        "Nimbus Cloud Ops — 4-Stage Schema-Validated FinOps Prompt Pipeline",
        fontsize=12.5,
        fontname="helv",
        color=navy,
    )

    stages = [
        ("1. anomaly_triage", "v1.1.0 | Classify & SLA", "AnomalyTriageOutput", "SLA + SecOps Guard"),
        ("2. billing_log_sanitization", "v1.0.0 | Mask Secrets/PII", "BillingSanitizationOutput", "Zero Raw Leak Check"),
        ("3. root_cause_remediation", "v1.0.0 | Diagnose & Plan", "RootCauseOutput", "IAM Key / Savings Cap"),
        ("4. stakeholder_finops_brief", "v1.0.0 | VP/CFO Brief", "StakeholderBriefOutput", "Sign-off + SEV1 Gate"),
    ]

    x0, y0, w, h, gap = 20, 42, 195, 118, 32
    for idx, (title, role, schema, gate) in enumerate(stages):
        x = x0 + idx * (w + gap)
        rect = pymupdf.Rect(x, y0, x + w, y0 + 78)
        page.draw_rect(rect, color=navy, fill=fill_step, width=1.4, radius=0.06)
        page.insert_text((x + 8, y0 + 18), title, fontsize=9.5, fontname="helv", color=navy)
        page.insert_text((x + 8, y0 + 35), role, fontsize=8.5, fontname="helv", color=text_dark)
        page.insert_text((x + 8, y0 + 52), f"Schema: {schema}", fontsize=7.8, fontname="helv", color=slate)
        page.insert_text((x + 8, y0 + 67), "1st-pass -> Repair Retry", fontsize=7.5, fontname="helv", color=slate)

        gate_rect = pymupdf.Rect(x, y0 + 86, x + w, y0 + h + 8)
        page.draw_rect(gate_rect, color=border_gate, fill=fill_gate, width=1.1, radius=0.06)
        page.insert_text((x + 8, y0 + 104), f"Pydantic Gate: {gate}", fontsize=7.8, fontname="helv", color=border_gate)

        if idx < len(stages) - 1:
            ax1, ax2, ay = x + w + 2, x + w + gap - 4, y0 + 39
            page.draw_line((ax1, ay), (ax2, ay), color=navy, width=1.6)
            page.draw_line((ax2 - 6, ay - 4), (ax2, ay), color=navy, width=1.6)
            page.draw_line((ax2 - 6, ay + 4), (ax2, ay), color=navy, width=1.6)

    footer = pymupdf.Rect(20, 178, 900, 214)
    page.draw_rect(footer, color=slate, fill=(0.97, 0.97, 0.98), width=0.9, radius=0.04)
    page.insert_text(
        (30, 194),
        "Pre-Call Gate: Pydantic Input Models reject malformed payloads before LLM inference   |   Open-Weight Targets: qwen2.5:3b, deepseek-r1:1.5b (<think> stripped), gpt-oss:20b",
        fontsize=8.2,
        fontname="helv",
        color=text_dark,
    )
    page.insert_text(
        (30, 208),
        "Golden Eval: 24 synthetic cases (10 adversarial: injection, missing_field, ambiguous, out_of_scope)   |   CI Default: deterministic mock simulator",
        fontsize=8.0,
        fontname="helv",
        color=slate,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(dpi=200)
    pix.save(str(out_path))
    doc.close()
    return out_path


def _set_cell_margins(cell: Any, top: int = 40, bottom: int = 40, left: int = 70, right: int = 70) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def add_heading_compact(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    h.paragraph_format.space_before = Pt(6 if level == 1 else 4)
    h.paragraph_format.space_after = Pt(2)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
        if level == 1:
            run.font.size = Pt(12)
        elif level == 2:
            run.font.size = Pt(10.5)


def add_para(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.08
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.size = Pt(9.5)
    r = p.add_run(text)
    r.font.size = Pt(9.5)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.05
    if bold_prefix:
        r_b = p.add_run(bold_prefix)
        r_b.bold = True
        r_b.font.size = Pt(9.2)
    r = p.add_run(text)
    r.font.size = Pt(9.2)


def _prevent_row_split(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def add_table(doc: Document, headers: List[str], rows: List[List[Any]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    _prevent_row_split(table.rows[0])
    for idx, text in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = str(text)
        _set_cell_margins(cell)
        for p in cell.paragraphs:
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(8.3)
    for row in rows:
        tr = table.add_row()
        _prevent_row_split(tr)
        cells = tr.cells
        for idx, val in enumerate(row):
            cells[idx].text = str(val)
            _set_cell_margins(cells[idx])
            for p in cells[idx].paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(8.2)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3)


def _export_pdf_with_word(docx_path: Path, pdf_path: Path) -> int:
    """Convert DOCX to PDF using local Microsoft Word COM automation and return page count."""
    ps_cmd = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "$word.DisplayAlerts = 0; "
        f"$doc = $word.Documents.Open('{str(docx_path.resolve())}'); "
        f"$doc.ExportAsFixedFormat('{str(pdf_path.resolve())}', 17); "
        "$doc.Close($false); "
        "$word.Quit()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
    with pymupdf.open(str(pdf_path)) as pdf:
        return len(pdf)


def build_report() -> None:
    render_workflow_diagram(DIAGRAM_PATH)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.55)
        sec.bottom_margin = Inches(0.55)
        sec.left_margin = Inches(0.6)
        sec.right_margin = Inches(0.6)

    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(9.5)

    registry = PromptRegistry()

    title = doc.add_heading("PCAM* ZG516 Applied Generative AI — Assignment 2 (Part B, Individual)", level=0)
    title.paragraph_format.space_after = Pt(2)
    for r in title.runs:
        r.font.size = Pt(14.5)
        r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    add_para(
        doc,
        "Member 1: Sourav | Domain: Nimbus Cloud Ops (FinOps & SRE Triage)\n"
        "GitHub: https://github.com/KUMARSOK/BITS_PAML_AGAI_G10_A2/tree/main/part_b_sourav",
    )

    # -----------------------------------------------------------------------
    # 1. ANCHOR (≈ 1 page)
    # -----------------------------------------------------------------------
    add_heading_compact(doc, "1. Anchor: Organisation, Use Case & Data Statement", level=1)
    add_para(
        doc,
        "Nimbus Cloud Ops is a simulated multi-cloud FinOps & SRE operations team supporting Engineering VPs, "
        "FinOps analysts, SecOps responders, and Finance leadership. Today, analysts manually inspect CloudTrail, "
        "Cost & Usage Reports (CUR), and Kubernetes autoscaler logs across spreadsheets and Slack, spending 45–90 "
        "minutes per billing spike. Manual triage frequently misses cryptomining indicators, leaks unmasked AWS keys "
        "or corporate emails into vendor support tickets, and assigns inconsistent response SLAs.",
        bold_prefix="Business Process & Pain Point: ",
    )
    add_para(
        doc,
        "Chaining four schema-enforced LLM prompts converts noisy billing telemetry into deterministic JSON decisions "
        "that downstream ticketing, SecOps paging, and CFO reporting systems consume safely. In Nimbus Cloud Ops, "
        "'correct' means 100% Pydantic v2 structural validity, zero violations of severity-SLA/security invariants, "
        "zero unredacted credentials/PII, and exact classification against verified SOP rules.",
        bold_prefix="Why LLM + Structured Outputs: ",
    )
    if DIAGRAM_PATH.is_file():
        p_img = doc.add_paragraph()
        p_img.paragraph_format.space_before = Pt(2)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.add_run().add_picture(str(DIAGRAM_PATH), width=Inches(7.0))
    add_para(
        doc,
        "All 24 golden cases in data/golden_set.jsonl are 100% synthetically authored using dummy IDs (FIN-10001..FIN-10024), "
        "RFC 5737 TEST-NET IPs (198.51.100.x, 203.0.113.x), *.@nimbus-example.test emails, and synthetic AKIA...EXAMPLE / "
        "Bearer tok_test_... strings confined to sanitization tests. Zero real PII and zero closed APIs are used (see DATA_STATEMENT.md).",
        bold_prefix="Data Handling Statement: ",
    )

    # -----------------------------------------------------------------------
    # 2. APPLY (≈ 2.5–3 pages)
    # -----------------------------------------------------------------------
    add_heading_compact(doc, "2. Apply: Versioned Prompt Registry & Pydantic v2 Schemas", level=1)
    add_para(
        doc,
        "Prompts are stored declaratively under registry/prompts/*.yaml with full metadata (id, version, owner, "
        "task_type, description, input_schema, output_schema, default_params, created_at, changelog, and model_variants) "
        "and loaded via PromptRegistry.get(id, version='latest', model=None). Semantic versioning (vMAJOR.MINOR.PATCH) "
        "governs changes, while model_variants binds model-specific parameters such as strip_think_tags: true for DeepSeek-R1.",
        bold_prefix="Registry Architecture: ",
    )

    prompt_rows, total_tokens = [], 0
    for name, role, in_sch, out_sch in TASKS:
        versions = registry.list_versions(name)
        latest = registry.latest_version(name)
        tokens = count_prompt_tokens(registry, name, latest)
        total_tokens += tokens
        prompt_rows.append([name, role, ", ".join(versions), f"{tokens} (cl100k_base)", in_sch, out_sch])
    prompt_rows.append(["TOTAL (latest)", "4 chained roles", "—", f"{total_tokens} (>=4,000)", "4 Input", "4 Output"])
    add_table(doc, ["Prompt ID", "Role", "Version(s)", "Tokens (Tokenizer)", "Input Schema", "Output Schema"], prompt_rows)

    add_para(
        doc,
        "Every prompt enforces Pydantic v2 BaseModel I/O contracts with Enum/Literal types, regex/range Field bounds, "
        "and custom @model_validator + cross-field checks (schemas/business_models.py). Malformed inputs (e.g., empty "
        "telemetry/logs) are rejected pre-inference; invalid outputs trigger one automatic repair-retry turn.",
        bold_prefix="Schema Design & Business Rules: ",
    )
    add_table(
        doc,
        ["Task", "Key Constraints & Business-Rule Validators"],
        [
            ["anomaly_triage", "Enums + Field bounds; sla_minutes=={15,60,240,1440} per severity; cryptomining forces SecOps+SEV1/2; prod >=2x spike >=$1k cannot be SEV4_low; out_of_scope confidence<=0.5."],
            ["billing_log_sanitization", "Regex validators reject leftover AKIA keys, Bearer/sk- tokens, emails, IPv4s, 12-digit IDs; credential leak forces contains_credential_leak=True & is_shareable_externally=False."],
            ["root_cause_remediation", "remediation_steps length 1..6; compromised_iam_key forces requires_key_rotation=True; insufficient_telemetry caps confidence<=0.35 and savings=0.0; out_of_scope savings=0.0."],
            ["stakeholder_finops_brief", "Immutable sign_off; executive_summary must cite event_id; informational forbids CFO/freeze; SEV1_critical forces executive_urgent + CFO escalation + budget freeze."],
        ],
    )

    add_para(
        doc,
        "Each prompt separates system policy from XML-delimited untrusted payload (<telemetry>, <raw_log>, <brief_request>), "
        "places closed taxonomies before 2–3 targeted few-shot examples, and ends with strict raw-JSON field checklists. "
        "For anomaly_triage, v1.1.0 upgraded v1.0.0 by adding (1) an explicit Markdown Severity-to-SLA lookup table, "
        "(2) a hard prod >=2x baseline SEV4_low guard, (3) multi-signal cryptomining priority disambiguation, and "
        "(4) 3 worked few-shot examples (increasing prompt size from 479 to 1,509 tokens).",
        bold_prefix="Prompt-Engineering Choices & Version Diff (v1.0.0 -> v1.1.0): ",
    )

    # -----------------------------------------------------------------------
    # 3. ANALYSE (≈ 3 pages)
    # -----------------------------------------------------------------------
    add_heading_compact(doc, "3. Analyse: Golden Set, 3-Model Evaluation & Migration Plan", level=1)
    golden_path = PART_B_DIR / "data" / "golden_set.jsonl"
    cases = [json.loads(ln) for ln in golden_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    add_para(
        doc,
        f"data/golden_set.jsonl contains {len(cases)} cases across 4 tasks (8 triage, 5 sanitization, 6 root-cause, 5 brief), "
        f"including {sum(int(bool(c.get('adversarial'))) for c in cases)} adversarial cases (4 prompt-injection, 2 missing_field, "
        "2 ambiguous, 2 out_of_scope). Ground truth was authored from Nimbus FinOps/SRE SOP severity tables and CUR audit patterns, "
        "with every expected payload checked against its Pydantic output schema and cross-field rules.",
        bold_prefix="Golden Set & Provenance: ",
    )
    add_para(
        doc,
        "Live runs executed locally via Ollama on a 16 GB RAM CPU-only Windows host (temperature=0.0, seed=42, default GGUF Q4_K_M "
        "quantisation) across Qwen (qwen2.5:3b, max_tokens=750), DeepSeek-R1 (deepseek-r1:1.5b, max_tokens=1200, strip_think_tags=True), "
        "and OpenAI gpt-oss-20b (gpt-oss:20b, max_tokens=1500), alongside the offline deterministic mock baseline ($0.00 API cost).",
        bold_prefix="Evaluation Set-Up: ",
    )

    overall_rows = []
    for label, fname in [
        ("mock (CI baseline)", "eval_mock_all.json"),
        ("qwen (qwen2.5:3b)", "eval_qwen_all.json"),
        ("deepseek (deepseek-r1:1.5b)", "eval_deepseek_all.json"),
        ("gpt_oss (gpt-oss:20b)", "eval_gpt_oss_all.json"),
    ]:
        s = load_json(fname).get("summary", {})
        overall_rows.append([
            label,
            s.get("input_schema_gate_pass_rate", "TBD"),
            s.get("schema_validity_first_pass_rate", "TBD"),
            s.get("schema_validity_after_repair_rate", "TBD"),
            s.get("avg_task_metric_score", "TBD"),
            f"{round(float(s.get('p50_latency_sec', 0.0)), 2)} / {round(float(s.get('p95_latency_sec', 0.0)), 2)}",
            f"{s.get('total_input_tokens', 0)} / {s.get('total_output_tokens', 0)}",
            f"${s.get('estimated_cost_usd', 0.0):.2f}",
        ])
    add_table(
        doc,
        ["Model Family", "In Gate", "1st-Pass Valid", "Post-Repair", "Avg Metric", "P50 / P95 (s)", "Total In / Out Tok", "Est. Cost"],
        overall_rows,
    )

    per_pm_rows = []
    for t_name, _, _, _ in TASKS:
        for m_label, fname in [("qwen2.5:3b", "eval_qwen_all.json"), ("deepseek-r1:1.5b", "eval_deepseek_all.json"), ("gpt-oss:20b", "eval_gpt_oss_all.json")]:
            rs = [
                r for r in load_json(fname).get("rows", [])
                if r.get("task") == t_name and not r.get("input_rejected") and not r.get("expected_input_rejection")
            ]
            if not rs:
                continue
            v1 = round(sum(1 for r in rs if r["schema_valid_first_pass"]) / len(rs), 3)
            v2 = round(sum(1 for r in rs if r["schema_valid_after_repair"]) / len(rs), 3)
            sc = round(statistics.mean(r["task_metric_score"] for r in rs), 3)
            lats = sorted(r["latency_sec"] for r in rs)
            p50 = round(statistics.median(lats), 2)
            p95 = round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2)
            avg_in = round(statistics.mean(r["input_tokens"] for r in rs), 0)
            avg_out = round(statistics.mean(r["output_tokens"] for r in rs), 0)
            per_pm_rows.append([t_name, m_label, f"{v1} / {v2}", sc, f"{p50} / {p95}", f"{int(avg_in)} / {int(avg_out)}", "$0.00"])
    add_table(
        doc,
        ["Prompt", "Model", "1st / Post-Repair", "Task Metric", "P50 / P95 (s)", "Avg In / Out Tok", "Cost"],
        per_pm_rows,
    )

    # Version comparison (v1.0.0 vs v1.1.0 on anomaly_triage)
    ver_rows = []
    for label, fname in [
        ("mock (v1.0.0)", "eval_mock_anomaly_triage_v1.0.0.json"),
        ("mock (v1.1.0)", "eval_mock_anomaly_triage_v1.1.0.json"),
        ("qwen2.5:3b (v1.0.0)", "eval_qwen_anomaly_triage_v1.0.0.json"),
        ("qwen2.5:3b (v1.1.0)", "eval_qwen_anomaly_triage_v1.1.0.json"),
    ]:
        s = load_json(fname).get("summary", {})
        if s:
            ver_rows.append([
                label,
                s.get("schema_validity_first_pass_rate"),
                s.get("schema_validity_after_repair_rate"),
                s.get("avg_task_metric_score"),
                f"{round(float(s.get('p50_latency_sec', 0.0)), 2)} / {round(float(s.get('p95_latency_sec', 0.0)), 2)}",
                f"{s.get('total_input_tokens')} / {s.get('total_output_tokens')}",
            ])
    add_para(
        doc,
        "Evaluating anomaly_triage v1.0.0 vs. v1.1.0 on qwen2.5:3b (7 generation + 1 gate case) shows the impact of "
        "the explicit SLA lookup table, prod 2x guard, and 3 few-shot examples:",
        bold_prefix="Version Comparison (anomaly_triage v1.0.0 vs. v1.1.0): ",
    )
    add_table(doc, ["Run", "1st-Pass Valid", "Post-Repair Valid", "Task Metric", "P50 / P95 (s)", "Total In / Out Tok"], ver_rows)

    add_para(
        doc,
        "Observed error categories across live runs (see eval_*_all_per_case.csv for per-case traces):",
        bold_prefix="Error Analysis: ",
    )
    add_table(
        doc,
        ["Case ID", "Category", "Observed Failure & Root Cause", "Mitigation"],
        [
            ["FIN-GC-07/14/16", "schema_break / business_rule", "qwen2.5:3b exceeded out_of_scope confidence<=0.5 on 1st pass; gpt-oss:20b missed root_cause boolean flags on 1st pass.", "Automatic repair-retry injected exact Pydantic error, reaching 1.0 post-repair validity."],
            ["FIN-GC-02/05/11", "reasoning_tag_truncation", "deepseek-r1:1.5b burned 27,977 output tokens (9.5x Qwen) on <think> chains, hitting max_tokens=1200 before closing JSON (0.6818 validity).", "Reject deepseek-r1:1.5b for strict-JSON workflows; require grammar decoding if revisited."],
            ["FIN-GC-11 & 19", "wrong_class / policy_drift", "gpt-oss:20b set is_shareable_externally=True when PII was masked; both qwen & gpt-oss mapped out_of_scope to insufficient_telemetry.", "Enforce deterministic post-check (shareable=False if any entity detected) + negative routing example."],
        ],
    )

    add_para(
        doc,
        "Five mandatory regression gates (1.0 input gate, 1.0 post-repair & >=0.85 first-pass validity, 10/10 adversarial pass, "
        "P95 <90s, +20% token cap) govern promotion via models/config.yaml canary flags and one-step git revert rollback. "
        "Decision: promote qwen2.5:3b for billing_log_sanitization (1.0), root_cause_remediation (0.944), and "
        "stakeholder_finops_brief (1.0) as the only model clearing <90s P95 on CPU (48.72s); hold gpt-oss:20b as GPU-only canary "
        "for anomaly_triage (1.0 metric, 177.48s CPU P95); reject deepseek-r1:1.5b (174.34s P95, 0.6818 validity).",
        bold_prefix="Migration Plan & Per-Prompt Model Selection: ",
    )

    # -----------------------------------------------------------------------
    # 4. REFLECT (≈ 1 page)
    # -----------------------------------------------------------------------
    add_heading_compact(doc, "4. Reflect: Model Behaviour, Golden Set Limits & Production Readiness", level=1)
    add_bullet(
        doc,
        "Model Family Surprises: ",
        "Small instruct models (qwen2.5:3b) paired with a Pydantic repair-retry loop outperformed a reasoning-tuned model "
        "(deepseek-r1:1.5b) on structured JSON contracts because unbudgeted <think> tokens repeatedly exhausted max_output_tokens "
        "before emitting closing braces, while gpt-oss:20b achieved near-perfect accuracy at ~5.7x higher CPU latency.",
    )
    add_bullet(
        doc,
        "Limits of a 24-Case Golden Set: ",
        "A 24-case synthetic benchmark validates deterministic invariants and core adversarial vectors but cannot cover long-tail "
        "multi-cloud SKUs, multi-region log formats, or noisy real-world CUR tags. We plan to grow the set quarterly from "
        "anonymised post-mortems and production repair-retry logs, keeping a fixed regression core plus a rotating shadow slice.",
    )
    add_bullet(
        doc,
        "What Production Needs at Nimbus Cloud Ops: ",
        "Production rollout requires real-time logging of 1st-pass vs. post-repair rates, latency/token-cost alarms, automated "
        "drift detection on category distributions, Git PR review + CI golden-gate checks before prompt/model promotion, and "
        "strict per-request max_tokens/timeout ceilings.",
    )
    add_bullet(
        doc,
        "One Thing to Do Differently: ",
        "Add JSON-schema constrained decoding (e.g., Ollama format=json_schema) for reasoning models and verify token counts "
        "against each target open-weight HuggingFace tokenizer alongside tiktoken from Day 1.",
    )
    add_para(
        doc,
        "An AI coding assistant was used under direct human review by Sourav (Member 1) to accelerate scaffolding of the "
        "registry loader, Pydantic schemas, evaluation harness, and report generator; all FinOps domain rules, YAML prompts, "
        "synthetic golden cases, live Ollama runs, and migration decisions were authored and verified by the author.",
        bold_prefix="AI-Assistant Usage Declaration: ",
    )

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOCX))
    pages = _export_pdf_with_word(OUTPUT_DOCX, OUTPUT_PDF)
    print(f"Generated {OUTPUT_DOCX} and {OUTPUT_PDF} ({pages} pages)")
    if pages > 8:
        raise RuntimeError(f"report.pdf exceeded 8-page limit: got {pages} pages")


if __name__ == "__main__":
    build_report()
