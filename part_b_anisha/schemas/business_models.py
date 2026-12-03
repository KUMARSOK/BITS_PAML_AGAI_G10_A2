"""Pydantic v2 I/O schemas + custom business-rule validators for Part B
(Member 3: Anisha / Northwind Service Desk IT helpdesk triage assistant).

Each of the four chained tasks (classification, PII redaction, root-cause
resolution, customer response drafting) has an Input model (what the prompt
template is rendered with) and an Output model (what the LLM must return as
JSON) enforcing at least one custom @model_validator business rule.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Shared enums & constants
# ---------------------------------------------------------------------------
class TicketCategory(str, Enum):
    HARDWARE = "hardware"
    SOFTWARE = "software"
    NETWORK = "network"
    ACCESS_ACCOUNT = "access_account"
    SECURITY = "security"
    BILLING = "billing"
    OTHER = "other"


class Priority(str, Enum):
    P1_CRITICAL = "P1_critical"
    P2_HIGH = "P2_high"
    P3_MEDIUM = "P3_medium"
    P4_LOW = "P4_low"


SLA_HOURS_BY_PRIORITY = {
    Priority.P1_CRITICAL: 4,
    Priority.P2_HIGH: 8,
    Priority.P3_MEDIUM: 24,
    Priority.P4_LOW: 72,
}


class SubmitterRole(str, Enum):
    EMPLOYEE = "employee"
    CONTRACTOR = "contractor"
    CUSTOMER = "customer"
    VENDOR = "vendor"


TICKET_ID_PATTERN = r"^TCKT-\d{5}$"


# ---------------------------------------------------------------------------
# Task B1 -- Ticket Classification & Priority Assignment
# ---------------------------------------------------------------------------
class TicketClassificationInput(BaseModel):
    """Rendered into registry/prompts/ticket_classification.yaml's template."""

    ticket_id: str = Field(..., pattern=TICKET_ID_PATTERN)
    subject: str = Field(..., min_length=1, max_length=200)
    body: str = Field(..., min_length=1)
    submitted_by_role: SubmitterRole = SubmitterRole.EMPLOYEE
    affected_system: str = Field(default="unspecified", min_length=1)
    attachments_count: int = Field(default=0, ge=0)


class TicketClassificationOutput(BaseModel):
    """Strict output contract the LLM response must validate against."""

    category: TicketCategory
    priority: Priority
    confidence: float = Field(..., ge=0.0, le=1.0)
    requires_security_review: bool
    sla_hours: int = Field(..., gt=0)
    reasoning: str = Field(..., min_length=1, max_length=400)

    @model_validator(mode="after")
    def _enforce_security_and_sla_rules(self) -> "TicketClassificationOutput":
        if self.category == TicketCategory.SECURITY and not self.requires_security_review:
            raise ValueError(
                "Business rule violation: category='security' requires "
                "requires_security_review=True."
            )
        expected_sla = SLA_HOURS_BY_PRIORITY[self.priority]
        if self.sla_hours != expected_sla:
            raise ValueError(
                f"Business rule violation: sla_hours must equal {expected_sla} "
                f"for priority '{self.priority.value}', got {self.sla_hours}."
            )
        return self


# ---------------------------------------------------------------------------
# Task B2 -- PII Redaction & Compliance Check
# ---------------------------------------------------------------------------
class PiiType(str, Enum):
    EMAIL = "email"
    PHONE = "phone"
    SSN_OR_NATIONAL_ID = "ssn_or_national_id"
    CREDIT_CARD = "credit_card"
    FULL_NAME = "full_name"
    IP_ADDRESS = "ip_address"
    CREDENTIAL = "credential"


RAW_PII_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn_or_national_id", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("ip_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


class PiiEntity(BaseModel):
    type: PiiType
    masked_value: str = Field(..., pattern=r"^\[MASKED_[A-Z_]+\]$")


class PiiRedactionInput(BaseModel):
    ticket_id: str = Field(..., pattern=TICKET_ID_PATTERN)
    raw_ticket_text: str = Field(..., min_length=1)


class PiiRedactionOutput(BaseModel):
    redacted_text: str
    detected_pii: List[PiiEntity] = Field(default_factory=list)
    compliance_flags: List[str] = Field(default_factory=list)
    is_compliant: bool

    @model_validator(mode="after")
    def _enforce_redaction_and_compliance_rules(self) -> "PiiRedactionOutput":
        for label, pattern in RAW_PII_PATTERNS:
            if pattern.search(self.redacted_text):
                raise ValueError(
                    f"Business rule violation: redacted_text still contains a raw "
                    f"'{label}'-shaped pattern; every detected entity must be masked."
                )
        has_credential = any(e.type == PiiType.CREDENTIAL for e in self.detected_pii)
        if has_credential and ("credential_exposure" not in self.compliance_flags or self.is_compliant):
            raise ValueError(
                "Business rule violation: detecting a credential requires "
                "compliance_flags to include 'credential_exposure' and is_compliant=False."
            )
        if not self.detected_pii and not self.compliance_flags and not self.is_compliant:
            raise ValueError(
                "Business rule violation: is_compliant must be True when no PII or "
                "compliance flags were detected."
            )
        return self


# ---------------------------------------------------------------------------
# Task B3 -- Root-Cause & Resolution Recommendation
# ---------------------------------------------------------------------------
class RootCauseCategory(str, Enum):
    USER_ERROR = "user_error"
    CONFIGURATION_DRIFT = "configuration_drift"
    SOFTWARE_BUG = "software_bug"
    HARDWARE_FAILURE = "hardware_failure"
    NETWORK_OUTAGE = "network_outage"
    VENDOR_DEFECT = "vendor_defect"
    UNKNOWN_INSUFFICIENT_DATA = "unknown_insufficient_data"


class RootCauseResolutionInput(BaseModel):
    ticket_id: str = Field(..., pattern=TICKET_ID_PATTERN)
    category: TicketCategory
    priority: Priority
    diagnostic_notes: str = Field(..., min_length=1)


class RootCauseResolutionOutput(BaseModel):
    root_cause_category: RootCauseCategory
    root_cause_summary: str = Field(..., min_length=1, max_length=300)
    recommended_actions: List[str] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    requires_vendor_engagement: bool
    estimated_resolution_hours: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def _enforce_vendor_and_confidence_rules(self) -> "RootCauseResolutionOutput":
        if self.root_cause_category == RootCauseCategory.VENDOR_DEFECT and not self.requires_vendor_engagement:
            raise ValueError(
                "Business rule violation: root_cause_category='vendor_defect' "
                "requires requires_vendor_engagement=True."
            )
        if self.root_cause_category == RootCauseCategory.UNKNOWN_INSUFFICIENT_DATA and self.confidence > 0.3:
            raise ValueError(
                "Business rule violation: 'unknown_insufficient_data' root causes "
                "must have confidence <= 0.3."
            )
        return self


# ---------------------------------------------------------------------------
# Task B4 -- Customer-Facing Response Drafting
# ---------------------------------------------------------------------------
class ResponseTone(str, Enum):
    EMPATHETIC = "empathetic"
    NEUTRAL = "neutral"
    URGENT = "urgent"


REQUIRED_SIGNATURE = "Northwind Service Desk Team"


class CustomerResponseInput(BaseModel):
    ticket_id: str = Field(..., pattern=TICKET_ID_PATTERN)
    customer_name: str = Field(..., min_length=1)
    priority: Priority
    root_cause_summary: str = Field(..., min_length=1)
    resolution_steps: str = Field(..., min_length=1)


class CustomerResponseOutput(BaseModel):
    ticket_id: str = Field(..., pattern=TICKET_ID_PATTERN)
    priority: Priority
    subject: str = Field(..., min_length=1, max_length=150)
    body: str = Field(..., min_length=1)
    tone: ResponseTone
    escalation_required: bool
    signature: str

    @model_validator(mode="after")
    def _enforce_tone_escalation_and_signature_rules(self) -> "CustomerResponseOutput":
        if self.priority == Priority.P1_CRITICAL:
            if self.tone != ResponseTone.URGENT:
                raise ValueError("Business rule violation: P1_critical replies must use tone='urgent'.")
            if not self.escalation_required:
                raise ValueError("Business rule violation: P1_critical replies must set escalation_required=True.")
        if self.priority == Priority.P2_HIGH and self.tone == ResponseTone.NEUTRAL:
            raise ValueError("Business rule violation: P2_high replies must not use tone='neutral'.")
        if self.ticket_id not in self.body:
            raise ValueError("Business rule violation: body must mention the ticket_id.")
        if self.signature.strip() != REQUIRED_SIGNATURE:
            raise ValueError(f"Business rule violation: signature must be exactly '{REQUIRED_SIGNATURE}'.")
        return self


# Convenience registry mapping prompt_name -> (InputModel, OutputModel) used by eval/evaluate.py
TASK_SCHEMAS = {
    "ticket_classification": (TicketClassificationInput, TicketClassificationOutput),
    "pii_redaction_compliance": (PiiRedactionInput, PiiRedactionOutput),
    "root_cause_resolution": (RootCauseResolutionInput, RootCauseResolutionOutput),
    "customer_response_drafting": (CustomerResponseInput, CustomerResponseOutput),
}
