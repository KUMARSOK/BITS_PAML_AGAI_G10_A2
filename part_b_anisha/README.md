# Part B -- Individual Track (Member 3: Anisha)

**Versioned Prompt Registry with Schema-Validated Evaluation & Open-Weight Model
Migration** for a simulated **IT Helpdesk Ticket Triage & Resolution Assistant**
("Northwind Service Desk" -- see [DATA_STATEMENT.md](./DATA_STATEMENT.md)).

This folder is self-contained (no dependency on the Part A `src/` package) so it
can be lifted into its own individual Git repository if required.

## Four Chained Prompts (>= 4,000 tokens total, >= 500 tokens each)

| # | Prompt (`registry/prompts/*.yaml`) | Versions | Output Schema |
|---|---|---|---|
| 1 | `ticket_classification` | v1.0.0, v1.1.0 | `TicketClassificationOutput` |
| 2 | `pii_redaction_compliance` | v1.0.0 | `PiiRedactionOutput` |
| 3 | `root_cause_resolution` | v1.0.0 | `RootCauseResolutionOutput` |
| 4 | `customer_response_drafting` | v1.0.0 | `CustomerResponseOutput` |

Each prompt YAML carries a `changelog` per version and a `model_variants` block
covering all 3 required open-weight model families (Qwen, DeepSeek-R1 with
`strip_think_tags: true`, OpenAI gpt-oss-20b). No closed/proprietary model API
is referenced anywhere in this folder.

## Directory Layout

```text
part_b_anisha/
├── DATA_STATEMENT.md         # Org/use-case + masking rules + adversarial cases
├── MIGRATION_PLAN.md         # Evidence-based model migration plan (Day 13)
├── registry/
│   ├── registry.py           # PromptRegistry: load/list/render versioned prompts
│   └── prompts/*.yaml        # The 4 prompts described above
├── schemas/
│   └── business_models.py    # Pydantic v2 I/O models + custom business-rule validators
├── data/
│   └── golden_set.jsonl      # 24 cases (>=20 required), 10 adversarial (>=4 required)
├── models/
│   ├── config.yaml           # mock + qwen + deepseek + gpt_oss provider configs
│   └── model_clients.py      # Pluggable mock / OpenAI-compatible model clients
├── eval/
│   ├── evaluate.py           # One-command CLI runner (schema validation + repair-retry)
│   ├── metrics.py            # Schema validity, task metrics, latency, cost
│   └── results/              # Saved JSON/CSV run outputs
├── tests/
│   └── test_part_b.py        # Business-rule, registry, token-count & harness tests
├── docs/
│   └── build_part_b_report.py  # Generates the <=8-page Part B PDF/DOCX report
└── token_count.py             # Verifies the >=4,000 / >=500 token constraint
```

## Quick Start (one command, fully offline by default)

```bash
# From the repository root:
python part_b_anisha/token_count.py
python -m unittest discover -s part_b_anisha/tests -v

# One-command evaluation (offline, deterministic `mock` provider by default):
python part_b_anisha/eval/evaluate.py --model mock --task ticket_classification
python part_b_anisha/eval/evaluate.py --model mock                     # all 4 tasks together is not yet wired; run one task at a time, see below
```

To evaluate every task against the mock provider in one pass:

```bash
for task in ticket_classification pii_redaction_compliance root_cause_resolution customer_response_drafting; do
  python part_b_anisha/eval/evaluate.py --model mock --task "$task"
done
```

### Running against a real open-weight model
Point the provider's `*_BASE_URL` / `*_API_KEY` environment variables (see
`models/config.yaml`) at any OpenAI-compatible server (Ollama, vLLM,
text-generation-inference, etc.) hosting the corresponding open weights, then:

```bash
python part_b_anisha/eval/evaluate.py --model qwen --task ticket_classification
python part_b_anisha/eval/evaluate.py --model deepseek --task ticket_classification
python part_b_anisha/eval/evaluate.py --model gpt_oss --task ticket_classification
```

### Comparing prompt versions (v1.0.0 vs v1.1.0)
```bash
python part_b_anisha/eval/evaluate.py --model mock --task ticket_classification --prompt-version v1.0.0
python part_b_anisha/eval/evaluate.py --model mock --task ticket_classification --prompt-version v1.1.0
```

## What `evaluate.py` Measures
For every golden case it reports: **input-schema gate pass rate** (adversarial
missing-field cases must be rejected before any model call), **first-pass vs.
post-repair output schema validity** (one automatic repair-retry turn is
attempted on a validation failure), the **task-metric score** against the
golden label, **latency (P50/P95)**, **token usage**, and an **estimated cost**
(zero for local/open-weight inference by default).

## Reproducibility
Every command above is deterministic against the `mock` provider and requires
no network access or GPU, satisfying the "fresh-clone, one-command eval check"
requirement ahead of the 30 Nov 2026 submission deadline.
