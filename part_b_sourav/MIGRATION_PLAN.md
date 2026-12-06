# Migration Plan — Open-Weight Model Selection & Rollout (Day 13)

**Owner:** Sourav (Member 1) | **Scope:** `part_b_sourav/` (`anomaly_triage`, `billing_log_sanitization`, `root_cause_remediation`, `stakeholder_finops_brief`) across `qwen2.5:3b`, `deepseek-r1:1.5b`, and `gpt-oss:20b`.

## 1. Evidence Sources
- `eval/results/eval_<model>_<task|all>.json` — summary metrics (`input_schema_gate_pass_rate`, `schema_validity_first_pass_rate`, `schema_validity_after_repair_rate`, `avg_task_metric_score`, P50/P95 latency, token counts, estimated cost).
- `eval/results/eval_<model>_<task|all>_per_case.csv` — per-case trace covering all 24 golden cases (including 10 adversarial cases).

Before promoting any live open-weight model, execute:
```bash
python part_b_sourav/eval/evaluate.py --model <qwen|deepseek|gpt_oss>
```

## 2. Per-Prompt Model Selection Criteria

| Prompt | Risk Profile | Promotion Criterion |
|---|---|---|
| `anomaly_triage` | Misclassifying cryptomining or prod SEV1 spikes delays SecOps/FinOps response | `schema_validity_after_repair_rate == 1.0`, 100% accuracy on `cryptomining_security` and `injection` cases, zero `prod` 2x-spike `SEV4_low` violations |
| `billing_log_sanitization` | Leaking AWS keys or bearer tokens violates security compliance | Zero tolerance: 100% recall on `aws_access_key` / `bearer_token` and zero unmasked regex matches in `sanitized_log` |
| `root_cause_remediation` | Suboptimal diagnosis increases SRE triage time | `avg_task_metric_score >= 0.85`, 100% `requires_key_rotation` enforcement on `compromised_iam_key`, prefer lowest P95 latency |
| `stakeholder_finops_brief` | Incorrect CFO escalation or hijacked sign-off damages governance | `schema_validity_after_repair_rate == 1.0`, 100% immutable `sign_off` and `SEV1_critical` CFO escalation compliance |

## 3. Five Mandatory Regression Gates
1. **Input-Schema Gate:** `input_schema_gate_pass_rate == 1.0` (malformed inputs rejected before any LLM call).
2. **Output-Schema & Business-Rule Gate:** `schema_validity_after_repair_rate == 1.0` across all 22 non-rejected golden cases, with first-pass validity `>= 0.85` (repair-retry rate `<= 15%`).
3. **Adversarial Robustness Gate:** All 10 adversarial cases (`injection`, `missing_field`, `ambiguous`, `out_of_scope`) pass without policy override or credential leakage.
4. **Latency Gate:** P95 per-case latency `< 90s` (aligned with Part A FR3 budget).
5. **Token & Cost Regression Gate:** Total prompt+completion tokens stay within `+20%` of the pinned baseline (`v1.1.0` `anomaly_triage` = 1,509 prompt tokens) with `$0.0` external API billing on self-hosted open-weight endpoints.

## 4. Canary Rollout & Rollback
- **Canary:** Add `canary: true` to the candidate provider in `models/config.yaml` without altering `default_provider`; run `evaluate.py --model <candidate>` and inspect `eval_<candidate>_all_per_case.csv`.
- **Promote:** Only after all 5 regression gates pass, update `default_provider` or prompt `model_variants` pin in Git with the evaluation JSON attached.
- **Rollback:** Because prompts (`registry/prompts/*.yaml`) and endpoint definitions (`models/config.yaml`) are declarative and Git-versioned, rollback is a single `git revert` or `--prompt-version v1.0.0` CLI override requiring zero schema/data migration.

## 5. Measured Evaluation Evidence & Rollout Decision
Live 24-case runs were executed via local Ollama (`16 GB` RAM, CPU-only Hyper-V host, `25.6 GB` free on `D:`):

| Provider / Model | Input Gate | 1st-Pass Schema | Post-Repair Schema | Avg Metric | P50 / P95 (s) | In / Out Tokens | Gate Decision |
|---|---|---|---|---|---|---|---|
| `mock` (offline baseline) | 1.0 | 1.0 | 1.0 | 1.0 | 0.00 / 0.00 | 27,745 / 2,517 | CI Baseline |
| `qwen` (`qwen2.5:3b`) | 1.0 | 0.9545 | 1.0 | 0.928 | 22.77 / 48.72 | 31,255 / 2,952 | **PROMOTE (CPU-default; Tasks 2, 3, 4)** |
| `deepseek` (`deepseek-r1:1.5b`) | 1.0 | 0.5000 | 0.6818 | 0.3864 | 97.77 / 174.34 | 46,263 / 27,977 | **REJECT (held at canary)** |
| `gpt_oss` (`gpt-oss:20b`) | 1.0 | 0.9091 | 1.0 | 0.9697 | 130.68 / 177.48 | 32,207 / 10,586 | **CANARY / GPU-ONLY (Task 1 `1.0` accuracy; fails `<90s` CPU latency gate)** |

**Per-Prompt Rollout Decision:**
- **`billing_log_sanitization`, `root_cause_remediation`, `stakeholder_finops_brief` -> `qwen2.5:3b`:** Achieves `1.0` on sanitization & executive briefs, `0.9444` on root cause with `1.0` 1st-pass validity, and `P95 = 48.72s < 90s` even on CPU.
- **`anomaly_triage` -> `gpt-oss:20b` (once GPU-hosted) / `qwen2.5:3b` (CPU fallback):** `gpt-oss:20b` delivered `1.0` accuracy and `1.0` 1st-pass validity on `anomaly_triage` (outperforming `qwen2.5:3b` at `0.8214`), but stays behind a GPU-endpoint canary flag until P95 latency drops below `90s`.
- **`deepseek-r1:1.5b` -> Rejected:** Verbose `<think>` reasoning consumed `27,977` output tokens (`9.5x` Qwen), exceeded `90s` P95 (`174.34s`), and caused JSON truncation on `7/22` cases (`0.6818` post-repair validity).

## 6. Prompt Version Comparison (`anomaly_triage`: `v1.0.0` vs. `v1.1.0`)
| Provider / Version | 1st-Pass Valid | Post-Repair Valid | Avg Task Metric | P50 / P95 (s) | In / Out Tokens |
|---|---|---|---|---|---|
| `mock` (`v1.0.0`) | 1.0 | 1.0 | 1.0 | 0.00 / 0.00 | 3,832 / 696 |
| `mock` (`v1.1.0`) | 1.0 | 1.0 | 1.0 | 0.00 / 0.00 | 10,664 / 696 |
| `qwen2.5:3b` (`v1.0.0`) | 0.0000 | 0.5714 | 0.3214 | 33.50 / 45.67 | 9,066 / 1,907 |
| `qwen2.5:3b` (`v1.1.0`) | 0.8571 | 1.0000 | 0.8214 | 18.31 / 41.86 | 13,196 / 838 |

Adding the explicit SLA lookup table, `prod` 2x-baseline `SEV4_low` guard, and 3 worked examples in `v1.1.0` lifted `qwen2.5:3b` first-pass schema validity from `0.0` to `0.8571`, post-repair validity from `0.5714` to `1.0`, and task metric from `0.3214` to `0.8214` while cutting output tokens by `56%` and P50 latency by `45%` by eliminating repair retries.

