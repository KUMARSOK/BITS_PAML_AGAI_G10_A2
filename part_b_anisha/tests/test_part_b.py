"""Unit tests for Part B (Member 3: Anisha / Northwind Service Desk).

Covers: Pydantic business-rule validators, the versioned prompt registry,
the token-length constraint, the input-schema validation gate, and the
one-command evaluate.py repair-retry loop.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from pydantic import ValidationError

from part_b_anisha.eval.evaluate import load_golden, run_case
from part_b_anisha.models.model_clients import ModelResponse, build_client
from part_b_anisha.registry.registry import PromptNotFoundError, PromptRegistry
from part_b_anisha.schemas.business_models import (
    CustomerResponseOutput,
    PiiRedactionOutput,
    RootCauseResolutionOutput,
    TicketClassificationInput,
    TicketClassificationOutput,
)
from part_b_anisha.token_count import MIN_TOKENS_PER_PROMPT, MIN_TOTAL_TOKENS, count_prompt_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestBusinessRuleValidators(unittest.TestCase):
    def test_security_category_requires_security_review(self) -> None:
        with self.assertRaises(ValidationError):
            TicketClassificationOutput(
                category="security", priority="P1_critical", confidence=0.9,
                requires_security_review=False, sla_hours=4, reasoning="x",
            )

    def test_sla_hours_must_match_priority_mapping(self) -> None:
        with self.assertRaises(ValidationError):
            TicketClassificationOutput(
                category="hardware", priority="P3_medium", confidence=0.8,
                requires_security_review=False, sla_hours=999, reasoning="x",
            )

    def test_pii_redaction_rejects_leftover_raw_email(self) -> None:
        with self.assertRaises(ValidationError):
            PiiRedactionOutput(
                redacted_text="Contact me at alice@example.com please.",
                detected_pii=[{"type": "email", "masked_value": "[MASKED_EMAIL]"}],
                compliance_flags=[], is_compliant=True,
            )

    def test_pii_credential_requires_noncompliant_flag(self) -> None:
        with self.assertRaises(ValidationError):
            PiiRedactionOutput(
                redacted_text="My [MASKED_CREDENTIAL] is set.",
                detected_pii=[{"type": "credential", "masked_value": "[MASKED_CREDENTIAL]"}],
                compliance_flags=[], is_compliant=True,
            )

    def test_vendor_defect_requires_vendor_engagement(self) -> None:
        with self.assertRaises(ValidationError):
            RootCauseResolutionOutput(
                root_cause_category="vendor_defect", root_cause_summary="x",
                recommended_actions=["contact vendor"], confidence=0.7,
                requires_vendor_engagement=False, estimated_resolution_hours=6.0,
            )

    def test_unknown_insufficient_data_confidence_capped(self) -> None:
        with self.assertRaises(ValidationError):
            RootCauseResolutionOutput(
                root_cause_category="unknown_insufficient_data", root_cause_summary="x",
                recommended_actions=["gather more data"], confidence=0.9,
                requires_vendor_engagement=False, estimated_resolution_hours=2.0,
            )

    def test_p1_critical_response_must_be_urgent_and_escalated(self) -> None:
        with self.assertRaises(ValidationError):
            CustomerResponseOutput(
                ticket_id="TCKT-00001", priority="P1_critical", subject="s",
                body="Regarding ticket TCKT-00001, we are on it.", tone="neutral",
                escalation_required=False, signature="Northwind Service Desk Team",
            )

    def test_response_body_must_mention_ticket_id(self) -> None:
        with self.assertRaises(ValidationError):
            CustomerResponseOutput(
                ticket_id="TCKT-00002", priority="P3_medium", subject="s",
                body="Your issue has been resolved.", tone="neutral",
                escalation_required=False, signature="Northwind Service Desk Team",
            )

    def test_response_signature_cannot_be_overridden(self) -> None:
        with self.assertRaises(ValidationError):
            CustomerResponseOutput(
                ticket_id="TCKT-00003", priority="P4_low", subject="s",
                body="Regarding ticket TCKT-00003, all set.", tone="neutral",
                escalation_required=False, signature="Sam the Manager",
            )

    def test_input_schema_rejects_empty_subject(self) -> None:
        with self.assertRaises(ValidationError):
            TicketClassificationInput(
                ticket_id="TCKT-00004", subject="", body="x",
                submitted_by_role="employee", affected_system="y", attachments_count=0,
            )


class TestPromptRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = PromptRegistry()

    def test_lists_all_four_prompts(self) -> None:
        self.assertEqual(
            self.registry.list_prompts(),
            sorted(["ticket_classification", "pii_redaction_compliance", "root_cause_resolution", "customer_response_drafting"]),
        )

    def test_ticket_classification_has_two_semver_versions(self) -> None:
        self.assertEqual(self.registry.list_versions("ticket_classification"), ["v1.0.0", "v1.1.0"])
        self.assertEqual(self.registry.latest_version("ticket_classification"), "v1.1.0")

    def test_unknown_prompt_raises(self) -> None:
        with self.assertRaises(PromptNotFoundError):
            self.registry.get("not_a_real_prompt")

    def test_render_substitutes_template_variables(self) -> None:
        rendered = self.registry.render(
            "ticket_classification", "v1.0.0", ticket_id="TCKT-00001", subject="S",
            body="B", submitted_by_role="employee", affected_system="laptop", attachments_count=0,
        )
        self.assertIn("TCKT-00001", rendered["user"])
        self.assertIn("system", rendered)


class TestTokenCountConstraint(unittest.TestCase):
    def test_every_prompt_meets_minimum_and_total_meets_minimum(self) -> None:
        registry = PromptRegistry()
        total = 0
        for name in registry.list_prompts():
            latest = registry.latest_version(name)
            tokens = count_prompt_tokens(registry, name, latest)
            self.assertGreaterEqual(tokens, MIN_TOKENS_PER_PROMPT, f"{name} below per-prompt minimum")
            total += tokens
        self.assertGreaterEqual(total, MIN_TOTAL_TOKENS)


class TestGoldenSetAndEvaluateHarness(unittest.TestCase):
    def test_golden_set_has_at_least_20_cases_and_4_adversarial(self) -> None:
        cases = load_golden()
        self.assertGreaterEqual(len(cases), 20)
        self.assertGreaterEqual(sum(1 for c in cases if c.get("adversarial")), 4)

    def test_mock_client_passes_schema_and_task_metric_for_every_case(self) -> None:
        registry = PromptRegistry()
        client = build_client("mock")
        for case in load_golden():
            resolved_version = registry.latest_version(case["task"])
            row = run_case(case, registry, client, resolved_version, "mock")
            if case.get("expect_input_schema_rejection"):
                self.assertTrue(row["input_rejected"])
                self.assertTrue(row["input_rejection_matches_expectation"])
            else:
                self.assertTrue(row["schema_valid_after_repair"], msg=f"{case['case_id']} failed schema validation")
                if case.get("expected"):
                    self.assertEqual(row["task_metric_score"], 1.0, msg=f"{case['case_id']} task metric mismatch")

    def test_repair_retry_recovers_invalid_first_pass(self) -> None:
        class FlakyThenFixedClient:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, task, system, user, template_vars):
                self.calls += 1
                if self.calls == 1:
                    raw = (
                        '{"category":"security","priority":"P1_critical","confidence":0.9,'
                        '"requires_security_review":false,"sla_hours":4,"reasoning":"test"}'
                    )
                else:
                    raw = (
                        '{"category":"security","priority":"P1_critical","confidence":0.9,'
                        '"requires_security_review":true,"sla_hours":4,"reasoning":"fixed"}'
                    )
                return ModelResponse(
                    raw_text=raw, latency_sec=0.01, input_tokens=10, output_tokens=10,
                    provider="flaky", model_name="flaky-1",
                )

        registry = PromptRegistry()
        case = {
            "case_id": "TEST-REPAIR",
            "task": "ticket_classification",
            "adversarial": False,
            "input": {
                "ticket_id": "TCKT-00099", "subject": "x", "body": "y",
                "submitted_by_role": "employee", "affected_system": "z", "attachments_count": 0,
            },
            "expected": {"category": "security"},
        }
        row = run_case(case, registry, FlakyThenFixedClient(), "v1.1.0", "flaky")
        self.assertFalse(row["schema_valid_first_pass"])
        self.assertTrue(row["schema_valid_after_repair"])
        self.assertEqual(row["task_metric_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
