# Part B — Individual Track (Member 1: Sourav)

**Versioned Prompt Registry with Schema-Validated Evaluation & Open-Weight Model Migration** for **Nimbus Cloud Ops**, a simulated **Cloud/FinOps Cost Anomaly & Incident Triage Assistant** (see [DATA_STATEMENT.md](./DATA_STATEMENT.md)).

Self-contained under `part_b_sourav/` with zero dependency on Part A `src/`.

## Four Chained Prompts (`>= 4,000` tokens total, `>= 500` each)

| # | Prompt (`registry/prompts/*.yaml`) | Versions | Latest Tokens | Output Schema |
|---|---|---|---|---|
| 1 | `anomaly_triage` | v1.0.0, v1.1.0 | 1,509 | `AnomalyTriageOutput` |
| 2 | `billing_log_sanitization` | v1.0.0 | 1,193 | `BillingSanitizationOutput` |
| 3 | `root_cause_remediation` | v1.0.0 | 1,104 | `RootCauseOutput` |
| 4 | `stakeholder_finops_brief` | v1.0.0 | 1,089 | `StakeholderBriefOutput` |
| **Total** | | | **4,895** | |

Every prompt specifies `model_variants` across all 3 required open-weight model families (`Qwen 2.5 14B Instruct`, `DeepSeek-R1 14B` with `strip_think_tags: true`, and `OpenAI gpt-oss-20b`). Zero closed/proprietary model APIs are used.

## Quick Start (One-Command Reproducible Offline Check)

```bash
# 1. Verify >= 4,000 meaningful tokens total and >= 500 per prompt
python part_b_sourav/token_count.py

# 2. Run unit & business-rule tests
python -m pytest part_b_sourav/tests -v

# 3. Run full 24-case evaluation (offline deterministic mock simulator)
python part_b_sourav/eval/evaluate.py --model mock

# 4. Run single-task or version comparison (v1.0.0 vs v1.1.0)
python part_b_sourav/eval/evaluate.py --model mock --task anomaly_triage --prompt-version v1.0.0
python part_b_sourav/eval/evaluate.py --model mock --task anomaly_triage --prompt-version v1.1.0

# 5. Run against live open-weight endpoints (Ollama / vLLM / OpenAI-compatible)
python part_b_sourav/eval/evaluate.py --model qwen
python part_b_sourav/eval/evaluate.py --model deepseek
python part_b_sourav/eval/evaluate.py --model gpt_oss

# 6. Rebuild Part B Word report
python part_b_sourav/docs/build_part_b_report.py
```

