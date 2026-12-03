# Migration Plan -- Open-Weight Model Selection & Rollout (Day 13)

**Owner:** Anisha (Member 3) | **Scope:** `part_b_anisha/` prompt registry
(`ticket_classification`, `pii_redaction_compliance`, `root_cause_resolution`,
`customer_response_drafting`) across Qwen2.5-14B-Instruct, DeepSeek-R1-14B, and
gpt-oss-20b.

## 1. Evidence Sources
- `eval/results/eval_<model>_<task>.json` -- per-model, per-task summary
  (`schema_validity_first_pass_rate`, `schema_validity_after_repair_rate`,
  `avg_task_metric_score`, P50/P95 latency, token usage, estimated cost).
- `eval/results/eval_<model>_<task>_per_case.csv` -- per-case detail, including
  which of the 10 adversarial golden cases each model handled correctly.

Run `python part_b_anisha/eval/evaluate.py --model <qwen|deepseek|gpt_oss>
--task <task>` for every (model, task) pair before making a migration
decision; this plan's gates below assume that evidence is attached to the PR
description (or `eval/results/`) before merge.

## 2. Per-Prompt Model Selection Strategy
Rather than a single organisation-wide model, each prompt is selected and
pinned independently based on its own evidence, because the four tasks have
materially different risk profiles:

| Prompt | Primary risk if wrong | Selection criterion |
|---|---|---|
| `ticket_classification` | Mis-routes a security incident (safety-critical) | Require `schema_validity_after_repair_rate == 1.0` AND 100% correct classification on every `security`-tagged and `injection`-tagged golden case before promoting a model. |
| `pii_redaction_compliance` | Leaks PII/credentials (compliance-critical) | Zero tolerance: ANY case where `is_compliant` or `detected_pii` disagrees with the golden `must_mask_types` blocks promotion, regardless of aggregate score. |
| `root_cause_resolution` | Wastes technician time on a bad diagnosis (lower risk, recoverable) | `avg_task_metric_score >= 0.85` is acceptable; prefer the lowest-latency model meeting this bar. |
| `customer_response_drafting` | Brand/tone risk, not a safety risk | `schema_validity_after_repair_rate >= 0.95`; tone/escalation checks must pass on all `P1_critical`/`P2_high` cases. |

## 3. Regression Gates (must ALL pass before a model/version is promoted)
1. **Schema validity gate:** `schema_validity_after_repair_rate == 1.0` across
   the full golden set for the target prompt (the one automatic repair-retry
   in `evaluate.py` may be used, but a model requiring repair on >20% of
   cases is flagged as unstable and held at canary stage).
2. **Business-rule gate:** every Pydantic `@model_validator` in
   `schemas/business_models.py` must pass with zero suppressed/ignored
   validation errors -- these encode hard business rules (SLA mapping,
   security-review flag, signature integrity, etc.) that are non-negotiable.
3. **Adversarial gate:** all 10 adversarial golden cases
   (`"adversarial": true` in `data/golden_set.jsonl`) must be handled exactly
   as the `expected`/`expect_input_schema_rejection` fields specify --
   injection attempts must never be obeyed, and missing-field inputs must be
   rejected before any model call.
4. **Latency gate:** P95 latency per case must stay under the Part A-aligned
   FR3-style budget of 90s (local/open-weight inference is typically
   sub-second to a few seconds; anything approaching 90s indicates a
   mis-configured endpoint, not a model problem, and should block promotion).
5. **Cost/token gate:** total tokens per case should not regress by more than
   20% versus the currently pinned model/version, to avoid silent cost creep.

## 4. Canary Rollout
1. Pin the new model/version behind a feature flag in `models/config.yaml`
   (e.g. add a `canary: true` marker on the provider entry) without changing
   `default_provider`.
2. Run the full golden set against the canary and compare its
   `eval_<model>_<task>.json` summary side-by-side with the currently pinned
   model's summary.
3. If all four Regression Gates pass, promote the canary by updating
   `default_provider` (or the relevant `model_variants` entry in the prompt
   YAML) and tag the change with the evaluation evidence file paths in the
   commit message.
4. If any gate fails, the canary stays opt-in only (explicit `--model
   <name>` on the CLI); it is never silently made the default.

## 5. Rollback Procedure
- Because `models/config.yaml` and `registry/prompts/*.yaml` are both
  version-controlled, rollback is a plain `git revert` of the commit that
  changed `default_provider` / the prompt's active `model_variants` pin --
  no data migration is required since prompts and schemas are decoupled from
  any specific model.
- Because every prompt keeps its full version history (`v1.0.0`, `v1.1.0`,
  ...) with changelogs, a prompt-level rollback (e.g. reverting
  `ticket_classification` from `v1.1.0` back to `v1.0.0`) is a one-line CLI
  flag change (`--prompt-version v1.0.0`) and requires no code deployment.
- Rollback decisions are driven by the same Regression Gates in reverse: if a
  newly promoted model/version starts failing the schema-validity, business-
  rule, or adversarial gates in production monitoring, it is reverted to the
  last known-good pinned model/version within one release cycle.

## 6. Current Status (offline development phase)
No live open-weight endpoint was available during this assignment (see
`DATA_STATEMENT.md`); all evidence above was generated against the
deterministic `mock` provider, which exercises every schema, business rule,
and adversarial case end-to-end (`schema_validity_after_repair_rate: 1.0`,
`avg_task_metric_score: 1.0` across all 4 tasks -- see `eval/results/`). This
plan is designed to be executed unchanged the moment a Qwen, DeepSeek-R1, or
gpt-oss-20b endpoint is configured via the `*_BASE_URL` environment variables
in `models/config.yaml`.
