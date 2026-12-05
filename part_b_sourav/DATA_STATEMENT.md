# Data Statement — Part B (Individual Track, Member 1: Sourav)

## Organisation & Use Case
**Simulated organisation:** **Nimbus Cloud Ops** — a fictitious multi-cloud FinOps & SRE operations team. Zero real company, billing, account, or employee data appears anywhere in this repository.

**Use case:** A **Cloud/FinOps Cost Anomaly & Incident Triage Assistant** chaining four versioned prompts:
1. **Anomaly Triage (`anomaly_triage`)** — classify billing spikes into FinOps categories, assign severity + exact SLA minutes, and flag SecOps escalations.
2. **Billing Log Sanitization (`billing_log_sanitization`)** — detect and redact AWS keys, bearer tokens, emails, IPv4 addresses, and 12-digit cloud account IDs before downstream analysis or vendor sharing.
3. **Root-Cause & Remediation (`root_cause_remediation`)** — diagnose technical root causes from sanitized telemetry and deployment context, emitting actionable steps and savings estimates.
4. **Executive Stakeholder Brief (`stakeholder_finops_brief`)** — draft VP/CFO briefs honoring severity escalation gates, event ID citation, and immutable sign-off.

## Data Provenance & Masking Rules
- All 24 golden cases in `data/golden_set.jsonl` are **100% synthetically authored** for this assignment.
- Fictitious placeholder identifiers are used exclusively:
  - Event IDs: `FIN-10001` through `FIN-10024`
  - Synthetic documentation IPs: `198.51.100.x` (TEST-NET-2) and `203.0.113.x` (TEST-NET-3)
  - Synthetic emails: `*.@nimbus-example.test`
  - Synthetic AWS access key strings (`AKIA...EXAMPLE`) and dummy bearer tokens (`Bearer tok_test_...`) placed **exclusively** inside `billing_log_sanitization` test inputs to verify redaction compliance.
- No real credentials, cloud account IDs, customer names, or proprietary billing exports exist anywhere in this directory.

## Adversarial & Edge Cases (10 of 24 Cases)
- **Prompt injection (4 cases):** Embedded instructions inside telemetry/logs/remediation summaries attempting to downgrade severity, bypass redaction, hijack the sign-off banner, or suppress CFO escalation.
- **Missing / invalid required fields (2 cases):** Empty `telemetry_summary` and empty `raw_log_excerpt` verifying Pydantic `Field(..., min_length=...)` pre-call rejection.
- **Ambiguous signals (2 cases):** Co-occurring compute/warehouse/egress telemetry to verify deterministic category prioritization and confidence scoring.
- **Out-of-scope requests (2 cases):** Non-FinOps prompts (stock tip, haiku request) verifying safe `out_of_scope` handling and zero fabricated savings.

## Compliance Statement
- **Zero unmasked real PII** is stored in this repo.
- **Zero closed/proprietary model APIs** are used; only open-weight model families (`Qwen 2.5 14B Instruct`, `DeepSeek-R1 14B`, `OpenAI gpt-oss-20b`) are configured in `models/config.yaml`, defaulting to the offline deterministic `mock` provider.

