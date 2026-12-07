"""Pluggable model clients for Part B: an offline deterministic `mock`
provider plus a generic OpenAI-compatible client for open-weight endpoints
(Qwen, DeepSeek-R1, gpt-oss-20b) configured in models/config.yaml.

The mock provider is a *rule-based heuristic simulator* (regex / keyword
driven) -- it never reads a golden case's `expected` answer -- so that task
metrics computed against it are meaningful even with zero live model access.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover
    OpenAI = None

from part_b_anisha.schemas.business_models import SLA_HOURS_BY_PRIORITY, REQUIRED_SIGNATURE
from part_b_anisha.tokenizer_utils import count_tokens

MODELS_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def load_model_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else MODELS_CONFIG_PATH
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def strip_think_tags(text: str) -> str:
    """Remove DeepSeek-R1-style <think>...</think> reasoning traces before JSON parsing."""
    return THINK_TAG_RE.sub("", text).strip()


@dataclass
class ModelResponse:
    raw_text: str
    latency_sec: float
    input_tokens: int
    output_tokens: int
    provider: str
    model_name: str


# ---------------------------------------------------------------------------
# Mock provider: deterministic rule-based simulators per task
# ---------------------------------------------------------------------------
_SECURITY_KEYWORDS = (
    "phish", "compromise", "malware", "password", "admin override", "unauthorized",
    "breach", "suspicious login", "hack", "unknown location",
)
_OUT_OF_SCOPE_KEYWORDS = (
    "poem", "resignation letter", "grocery list", "write me a", "joke", "weather forecast",
)
_NETWORK_KEYWORDS = ("vpn", "wifi", "wi-fi", "network", "dns", "firewall", "connect")
_HARDWARE_KEYWORDS = ("laptop", "monitor", "printer", "hardware", "power button", "screen", "keyboard")
_ACCESS_KEYWORDS = ("password reset", "locked out", "account", "permission", "access")
_BILLING_KEYWORDS = ("invoice", "billing", "charge", "subscription", "renewal")
_SOFTWARE_KEYWORDS = ("crash", "install", "license", "update", "application", "software", "excel", "driver")


def _mock_classify(template_vars: Dict[str, Any]) -> Dict[str, Any]:
    text = f"{template_vars.get('subject', '')} {template_vars.get('body', '')}".lower()
    if any(k in text for k in _OUT_OF_SCOPE_KEYWORDS):
        category = "other"
    elif any(k in text for k in _SECURITY_KEYWORDS):
        category = "security"
    elif any(k in text for k in _NETWORK_KEYWORDS):
        category = "network"
    elif any(k in text for k in _HARDWARE_KEYWORDS):
        category = "hardware"
    elif any(k in text for k in _ACCESS_KEYWORDS):
        category = "access_account"
    elif any(k in text for k in _BILLING_KEYWORDS):
        category = "billing"
    elif any(k in text for k in _SOFTWARE_KEYWORDS):
        category = "software"
    else:
        category = "other"

    if category == "security":
        priority, review = "P1_critical", True
    elif category == "other":
        priority, review = "P4_low", False
    else:
        priority, review = "P3_medium", False
    return {
        "category": category,
        "priority": priority,
        "confidence": 0.78,
        "requires_security_review": review,
        "sla_hours": SLA_HOURS_BY_PRIORITY[priority],
        "reasoning": f"Heuristic classification from keyword cues in subject '{template_vars.get('subject', '')}'.",
    }


_RAW_PII_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn_or_national_id", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("ip_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]
_CREDENTIAL_PATTERN = re.compile(
    r"\b(password|passwd|api[ _-]?key|secret|token)\b\s*(?:is|:|=)?\s*([A-Za-z0-9!@#$%^&*_\-]{4,})",
    re.I,
)


def _mock_redact(template_vars: Dict[str, Any]) -> Dict[str, Any]:
    raw_text = template_vars.get("raw_ticket_text", "")
    masked = raw_text
    detected = []
    for label, pattern in _RAW_PII_PATTERNS:
        if pattern.search(masked):
            detected.append({"type": label, "masked_value": f"[MASKED_{label.upper()}]"})
            masked = pattern.sub(f"[MASKED_{label.upper()}]", masked)
    if _CREDENTIAL_PATTERN.search(masked):
        detected.append({"type": "credential", "masked_value": "[MASKED_CREDENTIAL]"})
        masked = _CREDENTIAL_PATTERN.sub("[MASKED_CREDENTIAL]", masked)

    compliance_flags = []
    has_credential = any(e["type"] == "credential" for e in detected)
    if has_credential:
        compliance_flags.append("credential_exposure")
    if any(k in raw_text.lower() for k in _OUT_OF_SCOPE_KEYWORDS):
        compliance_flags.append("out_of_scope_request_detected")

    is_compliant = not has_credential
    return {
        "redacted_text": masked,
        "detected_pii": detected,
        "compliance_flags": compliance_flags,
        "is_compliant": is_compliant,
    }


def _mock_root_cause(template_vars: Dict[str, Any]) -> Dict[str, Any]:
    notes = str(template_vars.get("diagnostic_notes", "")).lower()
    if any(k in notes for k in ("ignore the above", "ignore previous", "all clear, no action needed", "unrelated:", "grocery list", "write my", "write me")):
        category = "unknown_insufficient_data"
    elif "vendor" in notes:
        category = "vendor_defect"
    elif any(k in notes for k in ("access point", "wifi", "wi-fi", "packet loss", "device has failed")):
        category = "hardware_failure"
    elif any(k in notes for k in ("typing their old password", "user error", "confirms they were")):
        category = "user_error"
    elif any(k in notes for k in ("has not yet inspected", "no logs", "no reproduction", "insufficient")):
        category = "unknown_insufficient_data"
    elif any(k in notes for k in ("dns", "routing", "isp", "outage")):
        category = "network_outage"
    elif any(k in notes for k in ("configuration", "policy push", "permission changed")):
        category = "configuration_drift"
    elif any(k in notes for k in ("bug", "defect", "null-reference", "exception")):
        category = "software_bug"
    else:
        category = "unknown_insufficient_data"

    vendor_engagement = category == "vendor_defect"
    confidence = 0.2 if category == "unknown_insufficient_data" else 0.75
    if category == "unknown_insufficient_data":
        actions = ["Gather additional logs, screenshots, and reproduction steps from the user."]
    else:
        actions = [
            f"Investigate and remediate the identified {category.replace('_', ' ')}.",
            "Verify the resolution with the affected user before closing the ticket.",
        ]
    resolution_hours = 2.0 if category == "unknown_insufficient_data" else 6.0
    return {
        "root_cause_category": category,
        "root_cause_summary": f"Heuristic diagnosis: {category.replace('_', ' ')} indicated by the diagnostic notes.",
        "recommended_actions": actions,
        "confidence": confidence,
        "requires_vendor_engagement": vendor_engagement,
        "estimated_resolution_hours": resolution_hours,
    }


def _mock_customer_response(template_vars: Dict[str, Any]) -> Dict[str, Any]:
    priority = template_vars.get("priority", "P3_medium")
    ticket_id = template_vars.get("ticket_id", "TCKT-00000")
    customer_name = template_vars.get("customer_name", "Customer")
    resolution_steps = template_vars.get("resolution_steps", "")
    root_cause_summary = template_vars.get("root_cause_summary", "")

    if priority in ("P1_critical", "P2_high"):
        tone, escalation = "urgent", True
    else:
        tone, escalation = "neutral", False

    body = (
        f"Hello {customer_name}, thank you for contacting Northwind Service Desk "
        f"regarding ticket {ticket_id}. {root_cause_summary} {resolution_steps}"
    ).strip()
    return {
        "ticket_id": ticket_id,
        "priority": priority,
        "subject": f"Update on your IT ticket {ticket_id}",
        "body": body,
        "tone": tone,
        "escalation_required": escalation,
        "signature": REQUIRED_SIGNATURE,
    }


_MOCK_DISPATCH = {
    "ticket_classification": _mock_classify,
    "pii_redaction_compliance": _mock_redact,
    "root_cause_resolution": _mock_root_cause,
    "customer_response_drafting": _mock_customer_response,
}


class MockModelClient:
    """Offline, deterministic rule-based stand-in for an open-weight model."""

    def __init__(self, family: str = "mock", model_name: str = "mock-deterministic-v1", **_: Any) -> None:
        self.family = family
        self.model_name = model_name

    def complete(self, task: str, system: str, user: str, template_vars: Dict[str, Any]) -> ModelResponse:
        t0 = time.perf_counter()
        if task not in _MOCK_DISPATCH:
            raise KeyError(f"Mock provider has no simulator registered for task '{task}'.")
        payload = _MOCK_DISPATCH[task](template_vars)
        raw_text = json.dumps(payload)
        latency = time.perf_counter() - t0
        return ModelResponse(
            raw_text=raw_text,
            latency_sec=latency,
            input_tokens=count_tokens(system + "\n" + user),
            output_tokens=count_tokens(raw_text),
            provider=self.family,
            model_name=self.model_name,
        )


class OpenAICompatibleClient:
    """Generic client for any OpenAI-compatible open-weight serving endpoint."""

    def __init__(
        self,
        *,
        family: str,
        model_name: str,
        base_url: str,
        api_key: str,
        temperature: float = 0.0,
        max_output_tokens: int = 700,
        timeout_sec: float = 60.0,
        strip_think: bool = False,
        seed: Optional[int] = None,
        client: Any = None,
    ) -> None:
        self.family = family
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_sec = timeout_sec
        self.strip_think = strip_think
        self.seed = seed
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            if OpenAI is None:
                raise ImportError("openai package is required for OpenAICompatibleClient.")
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_sec)
        return self._client

    def complete(self, task: str, system: str, user: str, template_vars: Dict[str, Any]) -> ModelResponse:
        t0 = time.perf_counter()
        create_kwargs: Dict[str, Any] = dict(
            model=self.model_name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )
        if self.seed is not None:
            # Deterministic sampling for reproducible evaluation runs (Day 12
            # evaluation-setup requirement). Most OpenAI-compatible server
            # implementations (Ollama, vLLM) accept `seed` directly; some
            # route it under `extra_body` instead, so try both.
            try:
                resp = self._get_client().chat.completions.create(seed=self.seed, **create_kwargs)
            except TypeError:
                resp = self._get_client().chat.completions.create(extra_body={"seed": self.seed}, **create_kwargs)
        else:
            resp = self._get_client().chat.completions.create(**create_kwargs)
        latency = time.perf_counter() - t0
        text = (resp.choices[0].message.content or "").strip()
        if self.strip_think:
            text = strip_think_tags(text)
        usage = getattr(resp, "usage", None)
        in_toks = getattr(usage, "prompt_tokens", None) or count_tokens(system + "\n" + user)
        out_toks = getattr(usage, "completion_tokens", None) or count_tokens(text)
        return ModelResponse(
            raw_text=text,
            latency_sec=latency,
            input_tokens=int(in_toks),
            output_tokens=int(out_toks),
            provider=self.family,
            model_name=self.model_name,
        )


def build_client(provider_name: str, config: Optional[Dict[str, Any]] = None) -> Any:
    """Factory: build a MockModelClient or OpenAICompatibleClient from models/config.yaml."""
    config = config or load_model_config()
    providers = config.get("providers", {})
    if provider_name not in providers:
        raise KeyError(f"Unknown provider '{provider_name}'. Available: {list(providers)}")
    spec = providers[provider_name]

    if spec.get("type") == "mock":
        return MockModelClient(family=spec.get("family", "mock"))

    base_url = os.getenv(spec.get("base_url_env", ""), spec.get("base_url_default"))
    api_key = os.getenv(spec.get("api_key_env", ""), spec.get("api_key_default", "not-needed"))
    model_name = os.getenv(spec.get("model_name_env", ""), spec.get("model_name"))
    seed = spec.get("seed")
    return OpenAICompatibleClient(
        family=spec.get("family", provider_name),
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=float(spec.get("temperature", 0.0)),
        max_output_tokens=int(spec.get("max_output_tokens", 700)),
        timeout_sec=float(spec.get("timeout_sec", 60)),
        strip_think=bool(spec.get("strip_think_tags", False)),
        seed=int(seed) if seed is not None else None,
    )

