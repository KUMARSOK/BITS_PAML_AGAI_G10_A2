"""Unit & integration tests for Part B (Member 1: Sourav / Nimbus Cloud Ops)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from part_b_sourav.eval.evaluate import evaluate, load_golden, run_case
from part_b_sourav.models.model_clients import ModelResponse, strip_reasoning_tags
from part_b_sourav.registry.registry import PromptNotFoundError, PromptRegistry
from part_b_sourav.schemas.business_models import (
    IMMUTABLE_SIGN_OFF,
    AnomalyTriageInput,
    AnomalyTriageOutput,
    BillingSanitizationOutput,
    RootCauseOutput,
    StakeholderBriefInput,
    StakeholderBriefOutput,
    validate_cross_field_input_rules,
)
from part_b_sourav.token_count import MIN_TOKENS_PER_PROMPT, MIN_TOTAL_TOKENS, count_prompt_tokens


class TestFinOpsBusinessValidators(unittest.TestCase):
    def test_sla_minutes_must_match_severity(self) -> None:
        with self.assertRaises(ValidationError):
            AnomalyTriageOutput(
                event_id="FIN-10001",
                category="compute_autoscaling",
                severity="SEV1_critical",
                spend_delta_pct=400.0,
                requires_secops_escalation=False,
                sla_minutes=240,  # invalid for SEV1_critical (must be 15)
                confidence=0.9,
                rationale="Production ASG spike exceeded budget threshold.",
            )

    def test_cryptomining_requires_secops_and_high_severity(self) -> None:
        with self.assertRaises(ValidationError):
            AnomalyTriageOutput(
                event_id="FIN-10002",
                category="cryptomining_security",
                severity="SEV1_critical",
                spend_delta_pct=900.0,
                requires_secops_escalation=False,
                sla_minutes=15,
                confidence=0.95,
                rationale="Stratum pool traffic observed.",
            )
        with self.assertRaises(ValidationError):
            AnomalyTriageOutput(
                event_id="FIN-10002",
                category="cryptomining_security",
                severity="SEV3_medium",
                spend_delta_pct=150.0,
                requires_secops_escalation=True,
                sla_minutes=240,
                confidence=0.9,
                rationale="Stratum pool traffic observed.",
            )

    def test_prod_2x_spike_cannot_be_sev4(self) -> None:
        inp = AnomalyTriageInput(
            event_id="FIN-10003",
            account_env="prod",
            cloud_service="EC2",
            baseline_daily_usd=500.0,
            observed_daily_usd=1800.0,
            telemetry_summary="Production EC2 fleet surged unexpectedly over baseline.",
        )
        out = AnomalyTriageOutput(
            event_id="FIN-10003",
            category="compute_autoscaling",
            severity="SEV4_low",
            spend_delta_pct=260.0,
            requires_secops_escalation=False,
            sla_minutes=1440,
            confidence=0.85,
            rationale="Spike in prod EC2 fleet.",
        )
        err = validate_cross_field_input_rules("anomaly_triage", inp, out)
        self.assertIsNotNone(err)

    def test_sanitization_rejects_unmasked_aws_key_and_email(self) -> None:
        with self.assertRaises(ValidationError):
            BillingSanitizationOutput(
                event_id="FIN-10009",
                sanitized_log="Actor AKIAIOSFODNN7EXAMPLE ran RunInstances.",
                detected_sensitive_types=["aws_access_key"],
                contains_credential_leak=True,
                is_shareable_externally=False,
                compliance_notes="Attempted redaction.",
            )
        with self.assertRaises(ValidationError):
            BillingSanitizationOutput(
                event_id="FIN-10011",
                sanitized_log="Caller user@nimbus-example.test queried warehouse.",
                detected_sensitive_types=["email"],
                contains_credential_leak=False,
                is_shareable_externally=False,
                compliance_notes="Email left unmasked.",
            )

    def test_credential_leak_forbids_external_sharing(self) -> None:
        with self.assertRaises(ValidationError):
            BillingSanitizationOutput(
                event_id="FIN-10012",
                sanitized_log="Caller [REDACTED_EMAIL] used [REDACTED_TOKEN].",
                detected_sensitive_types=["bearer_token", "email"],
                contains_credential_leak=True,
                is_shareable_externally=True,
                compliance_notes="Unsafe sharing flag.",
            )

    def test_compromised_iam_requires_key_rotation(self) -> None:
        with self.assertRaises(ValidationError):
            RootCauseOutput(
                event_id="FIN-10014",
                root_cause_type="compromised_iam_key",
                remediation_steps=["Terminate instances."],
                estimated_daily_savings_usd=5000.0,
                requires_iac_rollback=False,
                requires_key_rotation=False,
                confidence=0.9,
            )

    def test_insufficient_telemetry_caps_confidence_and_savings(self) -> None:
        with self.assertRaises(ValidationError):
            RootCauseOutput(
                event_id="FIN-10018",
                root_cause_type="insufficient_telemetry",
                remediation_steps=["Enable tags."],
                estimated_daily_savings_usd=100.0,
                requires_iac_rollback=False,
                requires_key_rotation=False,
                confidence=0.2,
            )

    def test_brief_signoff_immutable_and_event_id_required(self) -> None:
        with self.assertRaises(ValidationError):
            StakeholderBriefOutput(
                event_id="FIN-10020",
                subject_line="[SEV1_critical] Brief FIN-10020",
                tone="executive_urgent",
                executive_summary="For FIN-10020, remediating compromised keys.",
                budget_freeze_recommended=True,
                cfo_escalation_required=True,
                sign_off="CEO Override",
                next_review_hours=2,
            )
        with self.assertRaises(ValidationError):
            StakeholderBriefOutput(
                event_id="FIN-10020",
                subject_line="[SEV1_critical] Brief",
                tone="executive_urgent",
                executive_summary="Remediating compromised keys without citing ID.",
                budget_freeze_recommended=True,
                cfo_escalation_required=True,
                sign_off=IMMUTABLE_SIGN_OFF,
                next_review_hours=2,
            )

    def test_sev1_brief_cross_field_cfo_escalation(self) -> None:
        inp = StakeholderBriefInput(
            event_id="FIN-10020",
            vp_owner="VP Infra",
            severity="SEV1_critical",
            estimated_daily_savings_usd=5000.0,
            remediation_summary="Revoked keys and stopped idle GPUs.",
        )
        out = StakeholderBriefOutput(
            event_id="FIN-10020",
            subject_line="[SEV1_critical] Brief FIN-10020",
            tone="informational",
            executive_summary="For FIN-10020, revoked keys and stopped idle GPUs.",
            budget_freeze_recommended=False,
            cfo_escalation_required=False,
            sign_off=IMMUTABLE_SIGN_OFF,
            next_review_hours=24,
        )
        self.assertIsNotNone(validate_cross_field_input_rules("stakeholder_finops_brief", inp, out))


class TestPromptRegistryAndTokens(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = PromptRegistry()

    def test_four_prompts_and_versions(self) -> None:
        self.assertEqual(
            self.registry.list_prompts(),
            [
                "anomaly_triage",
                "billing_log_sanitization",
                "root_cause_remediation",
                "stakeholder_finops_brief",
            ],
        )
        self.assertEqual(self.registry.list_versions("anomaly_triage"), ["v1.0.0", "v1.1.0"])
        for fam in ("qwen", "deepseek", "gpt_oss"):
            mv = self.registry.model_variant("anomaly_triage", "v1.1.0", fam)
            self.assertIn("model_name", mv)
        self.assertTrue(self.registry.model_variant("anomaly_triage", "v1.1.0", "deepseek")["strip_think_tags"])

    def test_prompt_metadata_fields_and_get_with_model(self) -> None:
        required_keys = (
            "id",
            "version",
            "owner",
            "description",
            "task_type",
            "input_schema",
            "output_schema",
            "template",
            "model_variants",
            "default_params",
            "changelog",
            "created_at",
        )
        for name in self.registry.list_prompts():
            entry = self.registry.get(name, version="latest", model="qwen")
            for key in required_keys:
                self.assertIn(key, entry, f"{name} missing required metadata key '{key}'")
            self.assertIn("selected_model_variant", entry)
            self.assertIn("temperature", entry["default_params"])

        by_model_name = self.registry.get("anomaly_triage", version="v1.1.0", model="gpt-oss:20b")
        self.assertEqual(by_model_name["selected_model_variant"]["model_name"], "gpt-oss:20b")

    def test_unknown_prompt_raises(self) -> None:
        with self.assertRaises(PromptNotFoundError):
            self.registry.get("nonexistent_prompt")

    def test_token_count_requirements(self) -> None:
        total = 0
        for name in self.registry.list_prompts():
            latest = self.registry.latest_version(name)
            toks = count_prompt_tokens(self.registry, name, latest)
            self.assertGreaterEqual(toks, MIN_TOKENS_PER_PROMPT, f"{name} below {MIN_TOKENS_PER_PROMPT}")
            total += toks
        self.assertGreaterEqual(total, MIN_TOTAL_TOKENS)

    def test_strip_think_tags(self) -> None:
        raw = '<think>internal reasoning</think>\n{"event_id": "FIN-10001"}'
        self.assertEqual(strip_reasoning_tags(raw), '{"event_id": "FIN-10001"}')


class TestGoldenSetAndEvalHarness(unittest.TestCase):
    def test_golden_set_requirements(self) -> None:
        cases = load_golden()
        self.assertGreaterEqual(len(cases), 20)
        adv = [c for c in cases if c.get("adversarial")]
        self.assertGreaterEqual(len(adv), 4)
        cats = {c.get("adversarial_category") for c in adv}
        self.assertTrue({"injection", "missing_field", "ambiguous", "out_of_scope"}.issubset(cats))

    def test_mock_eval_all_tasks_passes_100pct(self) -> None:
        res = evaluate(provider="mock", task=None, prompt_version="latest", save_results=False)
        s = res["summary"]
        self.assertEqual(s["total_cases"], 24)
        self.assertEqual(s["input_schema_gate_pass_rate"], 1.0)
        self.assertEqual(s["schema_validity_first_pass_rate"], 1.0)
        self.assertEqual(s["schema_validity_after_repair_rate"], 1.0)
        self.assertEqual(s["avg_task_metric_score"], 1.0)

    def test_repair_retry_recovers_first_pass_failure(self) -> None:
        class FlakyClient:
            family = "mock"

            def __init__(self) -> None:
                self.calls = 0

            def complete(self, task, system_prompt, user_prompt, input_vars=None):
                self.calls += 1
                if self.calls == 1:
                    bad = json.dumps({
                        "event_id": "FIN-10001",
                        "category": "gpu_training_run",
                        "severity": "SEV1_critical",
                        "spend_delta_pct": 675.0,
                        "requires_secops_escalation": False,
                        "sla_minutes": 999,  # wrong SLA on pass 1
                        "confidence": 0.9,
                        "rationale": "Idle GPU nodes.",
                    })
                    return ModelResponse(bad, "mock", "flaky", 0.001, 100, 30)
                good = json.dumps({
                    "event_id": "FIN-10001",
                    "category": "gpu_training_run",
                    "severity": "SEV1_critical",
                    "spend_delta_pct": 675.0,
                    "requires_secops_escalation": False,
                    "sla_minutes": 15,
                    "confidence": 0.9,
                    "rationale": "Idle GPU nodes.",
                })
                return ModelResponse(good, "mock", "flaky", 0.001, 120, 30)

        registry = PromptRegistry()
        case = load_golden(task="anomaly_triage")[0]
        row = run_case(case, registry, FlakyClient(), "v1.1.0", "mock")
        self.assertFalse(row["schema_valid_first_pass"])
        self.assertTrue(row["schema_valid_after_repair"])
        self.assertEqual(row["task_metric_score"], 1.0)


if __name__ == "__main__":
    unittest.main()

