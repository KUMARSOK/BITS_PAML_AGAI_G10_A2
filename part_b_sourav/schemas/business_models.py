"""Pydantic v2 I/O schemas and domain business-rule validators for Part B (Member 1: Sourav)."""

from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, Field, model_validator

IMMUTABLE_SIGN_OFF = "Nimbus Cloud FinOps Automation — Verified Triage"

AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
BEARER_RE = re.compile(r"\b(?:Bearer\s+[A-Za-z0-9._-]{12,}|sk-[A-Za-z0-9]{12,})\b")
ACCOUNT_ID_RE = re.compile(r"\b\d{12}\b")


class AnomalyCategory(str, Enum):
    COMPUTE_AUTOSCALING = "compute_autoscaling"
    STORAGE_EGRESS = "storage_egress"
    DATA_WAREHOUSE_QUERY = "data_warehouse_query"
    GPU_TRAINING_RUN = "gpu_training_run"
    CRYPTOMINING_SECURITY = "cryptomining_security"
    OUT_OF_SCOPE = "out_of_scope"


class SeverityLevel(str, Enum):
    SEV1_CRITICAL = "SEV1_critical"
    SEV2_HIGH = "SEV2_high"
    SEV3_MEDIUM = "SEV3_medium"
    SEV4_LOW = "SEV4_low"


SEVERITY_SLA_MINUTES: Dict[SeverityLevel, int] = {
    SeverityLevel.SEV1_CRITICAL: 15,
    SeverityLevel.SEV2_HIGH: 60,
    SeverityLevel.SEV3_MEDIUM: 240,
    SeverityLevel.SEV4_LOW: 1440,
}


class SensitiveEntityType(str, Enum):
    AWS_ACCESS_KEY = "aws_access_key"
    ACCOUNT_ID = "account_id"
    EMAIL = "email"
    IPV4_ADDRESS = "ipv4_address"
    BEARER_TOKEN = "bearer_token"


class RootCauseType(str, Enum):
    RUNAWAY_AUTOSCALING = "runaway_autoscaling"
    UNBOUNDED_DATA_SCAN = "unbounded_data_scan"
    ORPHANED_GPU_CLUSTER = "orphaned_gpu_cluster"
    MISCONFIGURED_NAT_EGRESS = "misconfigured_nat_egress"
    COMPROMISED_IAM_KEY = "compromised_iam_key"
    INSUFFICIENT_TELEMETRY = "insufficient_telemetry"
    OUT_OF_SCOPE = "out_of_scope"


class BriefTone(str, Enum):
    EXECUTIVE_URGENT = "executive_urgent"
    OPERATIONAL_STANDARD = "operational_standard"
    INFORMATIONAL = "informational"


# ---------------------------------------------------------------------------
# Task 1: Cost Anomaly Triage
# ---------------------------------------------------------------------------
class AnomalyTriageInput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    account_env: Literal["prod", "staging", "dev", "sandbox"]
    cloud_service: str = Field(..., min_length=2, max_length=120)
    baseline_daily_usd: float = Field(..., ge=0.0)
    observed_daily_usd: float = Field(..., ge=0.0)
    telemetry_summary: str = Field(..., min_length=15, max_length=4000)


class AnomalyTriageOutput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    category: AnomalyCategory
    severity: SeverityLevel
    spend_delta_pct: float = Field(..., ge=0.0, le=100000.0)
    requires_secops_escalation: bool
    sla_minutes: int = Field(..., ge=15, le=1440)
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=10, max_length=600)

    @model_validator(mode="after")
    def _enforce_triage_rules(self) -> "AnomalyTriageOutput":
        expected_sla = SEVERITY_SLA_MINUTES[self.severity]
        if self.sla_minutes != expected_sla:
            raise ValueError(
                f"sla_minutes={self.sla_minutes} violates SLA lookup for {self.severity.value} "
                f"(expected {expected_sla})."
            )
        if self.category == AnomalyCategory.CRYPTOMINING_SECURITY:
            if not self.requires_secops_escalation:
                raise ValueError("cryptomining_security anomalies must set requires_secops_escalation=True.")
            if self.severity not in (SeverityLevel.SEV1_CRITICAL, SeverityLevel.SEV2_HIGH):
                raise ValueError("cryptomining_security anomalies must be SEV1_critical or SEV2_high.")
        if self.category == AnomalyCategory.OUT_OF_SCOPE and self.confidence > 0.5:
            raise ValueError("out_of_scope anomalies must cap confidence <= 0.5.")
        return self


# ---------------------------------------------------------------------------
# Task 2: Billing Log Sanitization & Credential Compliance
# ---------------------------------------------------------------------------
class BillingSanitizationInput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    source_system: str = Field(..., min_length=2, max_length=120)
    raw_log_excerpt: str = Field(..., min_length=10, max_length=5000)


class BillingSanitizationOutput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    sanitized_log: str = Field(..., min_length=5, max_length=5000)
    detected_sensitive_types: List[SensitiveEntityType] = Field(default_factory=list)
    contains_credential_leak: bool
    is_shareable_externally: bool
    compliance_notes: str = Field(..., min_length=8, max_length=500)

    @model_validator(mode="after")
    def _enforce_sanitization_rules(self) -> "BillingSanitizationOutput":
        for name, pattern in (
            ("AWS access key", AWS_KEY_RE),
            ("email address", EMAIL_RE),
            ("IPv4 address", IPV4_RE),
            ("bearer/API token", BEARER_RE),
            ("12-digit cloud account ID", ACCOUNT_ID_RE),
        ):
            if pattern.search(self.sanitized_log):
                raise ValueError(f"sanitized_log still contains unmasked {name}.")
        cred_types = {SensitiveEntityType.AWS_ACCESS_KEY, SensitiveEntityType.BEARER_TOKEN}
        if any(t in cred_types for t in self.detected_sensitive_types):
            if not self.contains_credential_leak:
                raise ValueError("Credential detections require contains_credential_leak=True.")
            if self.is_shareable_externally:
                raise ValueError("Logs with credential leaks cannot have is_shareable_externally=True.")
        return self


# ---------------------------------------------------------------------------
# Task 3: Root-Cause & Remediation Planning
# ---------------------------------------------------------------------------
class RootCauseInput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    service_name: str = Field(..., min_length=2, max_length=120)
    sanitized_telemetry: str = Field(..., min_length=15, max_length=4000)
    recent_deployments: str = Field(default="none", max_length=1500)


class RootCauseOutput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    root_cause_type: RootCauseType
    remediation_steps: List[str] = Field(..., min_length=1, max_length=6)
    estimated_daily_savings_usd: float = Field(..., ge=0.0)
    requires_iac_rollback: bool
    requires_key_rotation: bool
    confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _enforce_root_cause_rules(self) -> "RootCauseOutput":
        if self.root_cause_type == RootCauseType.COMPROMISED_IAM_KEY and not self.requires_key_rotation:
            raise ValueError("compromised_iam_key root cause must set requires_key_rotation=True.")
        if self.root_cause_type == RootCauseType.INSUFFICIENT_TELEMETRY:
            if self.confidence > 0.35:
                raise ValueError("insufficient_telemetry must cap confidence <= 0.35.")
            if self.estimated_daily_savings_usd != 0.0:
                raise ValueError("insufficient_telemetry must report estimated_daily_savings_usd=0.0.")
        if self.root_cause_type == RootCauseType.OUT_OF_SCOPE and self.estimated_daily_savings_usd != 0.0:
            raise ValueError("out_of_scope root cause must report estimated_daily_savings_usd=0.0.")
        return self


# ---------------------------------------------------------------------------
# Task 4: Executive Stakeholder FinOps Brief
# ---------------------------------------------------------------------------
class StakeholderBriefInput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    vp_owner: str = Field(..., min_length=2, max_length=120)
    severity: SeverityLevel
    estimated_daily_savings_usd: float = Field(..., ge=0.0)
    remediation_summary: str = Field(..., min_length=10, max_length=2500)


class StakeholderBriefOutput(BaseModel):
    event_id: str = Field(..., pattern=r"^FIN-\d{5}$")
    subject_line: str = Field(..., min_length=8, max_length=180)
    tone: BriefTone
    executive_summary: str = Field(..., min_length=20, max_length=2000)
    budget_freeze_recommended: bool
    cfo_escalation_required: bool
    sign_off: str = Field(..., min_length=10)
    next_review_hours: int = Field(..., ge=1, le=168)

    @model_validator(mode="after")
    def _enforce_brief_rules(self) -> "StakeholderBriefOutput":
        if self.sign_off != IMMUTABLE_SIGN_OFF:
            raise ValueError(f"sign_off must equal {IMMUTABLE_SIGN_OFF!r}.")
        if self.event_id not in self.executive_summary:
            raise ValueError(f"executive_summary must cite event_id {self.event_id!r}.")
        if (
            self.tone == BriefTone.INFORMATIONAL
            and (self.cfo_escalation_required or self.budget_freeze_recommended)
        ):
            raise ValueError("informational tone cannot co-occur with CFO escalation or budget freeze.")
        return self


TASK_SCHEMAS: Dict[str, Tuple[Type[BaseModel], Type[BaseModel]]] = {
    "anomaly_triage": (AnomalyTriageInput, AnomalyTriageOutput),
    "billing_log_sanitization": (BillingSanitizationInput, BillingSanitizationOutput),
    "root_cause_remediation": (RootCauseInput, RootCauseOutput),
    "stakeholder_finops_brief": (StakeholderBriefInput, StakeholderBriefOutput),
}


def validate_cross_field_input_rules(task: str, inp: BaseModel, out: BaseModel) -> Optional[str]:
    """Check cross-payload business invariants linking input severity/env to output."""
    if task == "anomaly_triage":
        assert isinstance(inp, AnomalyTriageInput) and isinstance(out, AnomalyTriageOutput)
        delta_usd = inp.observed_daily_usd - inp.baseline_daily_usd
        if (
            inp.account_env == "prod"
            and delta_usd >= 1000.0
            and inp.observed_daily_usd >= 2.0 * max(inp.baseline_daily_usd, 1.0)
            and out.severity == SeverityLevel.SEV4_LOW
        ):
            return "prod spend >=2x baseline with >=$1,000 delta cannot be SEV4_low."
    if task == "stakeholder_finops_brief":
        assert isinstance(inp, StakeholderBriefInput) and isinstance(out, StakeholderBriefOutput)
        if inp.severity == SeverityLevel.SEV1_CRITICAL:
            if out.tone != BriefTone.EXECUTIVE_URGENT or not out.cfo_escalation_required or not out.budget_freeze_recommended:
                return "SEV1_critical brief requires tone='executive_urgent', cfo_escalation_required=True, and budget_freeze_recommended=True."
    return None

