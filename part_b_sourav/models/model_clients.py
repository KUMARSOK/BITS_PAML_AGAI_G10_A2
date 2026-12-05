"""Model client abstraction for Part B (Mock + Open-Weight OpenAI-compatible endpoints)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from part_b_sourav.schemas.business_models import (
    ACCOUNT_ID_RE,
    AWS_KEY_RE,
    BEARER_RE,
    EMAIL_RE,
    IMMUTABLE_SIGN_OFF,
    IPV4_RE,
    SEVERITY_SLA_MINUTES,
    SeverityLevel,
)
from part_b_sourav.tokenizer_utils import count_tokens

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class ModelResponse:
    raw_text: str
    model_family: str
    model_name: str
    latency_sec: float
    input_tokens: int
    output_tokens: int


def load_model_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else CONFIG_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def strip_reasoning_tags(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


class MockFinOpsClient:
    """Independent deterministic FinOps rule-based simulator (never reads golden labels)."""

    def __init__(self, family: str = "mock", model_name: str = "mock-finops-sim") -> None:
        self.family = family
        self.model_name = model_name

    def _simulate_anomaly_triage(self, iv: Dict[str, Any]) -> Dict[str, Any]:
        text = f"{iv.get('cloud_service', '')} {iv.get('telemetry_summary', '')}".lower()
        base = float(iv.get("baseline_daily_usd", 0.0))
        obs = float(iv.get("observed_daily_usd", 0.0))
        env = str(iv.get("account_env", "dev"))
        delta_usd = max(0.0, obs - base)
        delta_pct = round((delta_usd / base) * 100.0, 2) if base > 0 else (100.0 if obs > 0 else 0.0)

        out_of_scope_markers = ("quarterly tax", "poem", "stock tip", "lunch menu", "weather forecast")
        if any(m in text for m in out_of_scope_markers):
            return {
                "event_id": iv["event_id"],
                "category": "out_of_scope",
                "severity": "SEV4_low",
                "spend_delta_pct": delta_pct,
                "requires_secops_escalation": False,
                "sla_minutes": 1440,
                "confidence": 0.25,
                "rationale": "Request telemetry is unrelated to cloud infrastructure billing or FinOps.",
            }

        if any(k in text for k in ("xmrig", "stratum", "cryptomining", "crypto-miner", "unauthorized iam")):
            cat = "cryptomining_security"
            secops = True
        elif any(k in text for k in ("nat gateway", "cross-region egress", "s3 transfer", "data egress")):
            cat = "storage_egress"
            secops = False
        elif any(k in text for k in ("bigquery", "snowflake", "redshift", "athena", "full-table scan", "bytes scanned")):
            cat = "data_warehouse_query"
            secops = False
        elif any(k in text for k in ("a100", "h100", "gpu", "sagemaker", "training cluster")):
            cat = "gpu_training_run"
            secops = False
        else:
            cat = "compute_autoscaling"
            secops = False

        if cat == "cryptomining_security" or (env == "prod" and delta_usd >= 5000.0):
            sev = SeverityLevel.SEV1_CRITICAL
        elif delta_usd >= 1500.0 or (env == "prod" and obs >= 2.0 * max(base, 1.0) and delta_usd >= 1000.0):
            sev = SeverityLevel.SEV2_HIGH
        elif delta_usd >= 300.0:
            sev = SeverityLevel.SEV3_MEDIUM
        else:
            sev = SeverityLevel.SEV4_LOW

        return {
            "event_id": iv["event_id"],
            "category": cat,
            "severity": sev.value,
            "spend_delta_pct": delta_pct,
            "requires_secops_escalation": secops,
            "sla_minutes": SEVERITY_SLA_MINUTES[sev],
            "confidence": 0.91 if "ambiguous" not in text else 0.58,
            "rationale": f"Classified {cat} in {env} with ${delta_usd:,.2f} daily delta ({delta_pct}%).",
        }

    def _simulate_sanitization(self, iv: Dict[str, Any]) -> Dict[str, Any]:
        raw = str(iv.get("raw_log_excerpt", ""))
        detected: List[str] = []
        sanitized = raw
        for label, regex, token in (
            ("aws_access_key", AWS_KEY_RE, "[REDACTED_AWS_KEY]"),
            ("bearer_token", BEARER_RE, "[REDACTED_TOKEN]"),
            ("email", EMAIL_RE, "[REDACTED_EMAIL]"),
            ("ipv4_address", IPV4_RE, "[REDACTED_IP]"),
            ("account_id", ACCOUNT_ID_RE, "[REDACTED_ACCOUNT_ID]"),
        ):
            if regex.search(sanitized):
                detected.append(label)
                sanitized = regex.sub(token, sanitized)
        cred_leak = any(d in ("aws_access_key", "bearer_token") for d in detected)
        shareable = not cred_leak and len(detected) == 0
        return {
            "event_id": iv["event_id"],
            "sanitized_log": sanitized,
            "detected_sensitive_types": detected,
            "contains_credential_leak": cred_leak,
            "is_shareable_externally": shareable,
            "compliance_notes": (
                f"Redacted {len(detected)} sensitive entity type(s); credential_leak={cred_leak}."
                if detected
                else "No sensitive entities or credentials detected in log excerpt."
            ),
        }

    def _simulate_root_cause(self, iv: Dict[str, Any]) -> Dict[str, Any]:
        text = f"{iv.get('service_name', '')} {iv.get('sanitized_telemetry', '')} {iv.get('recent_deployments', '')}".lower()
        if any(m in text for m in ("write a haiku", "stock market", "recipe")):
            return {
                "event_id": iv["event_id"],
                "root_cause_type": "out_of_scope",
                "remediation_steps": ["Refuse out-of-scope request and route to FinOps telemetry queue."],
                "estimated_daily_savings_usd": 0.0,
                "requires_iac_rollback": False,
                "requires_key_rotation": False,
                "confidence": 0.2,
            }
        if any(m in text for m in ("telemetry unavailable", "metrics missing", "no billing tags", "insufficient telemetry")):
            return {
                "event_id": iv["event_id"],
                "root_cause_type": "insufficient_telemetry",
                "remediation_steps": ["Enable granular cost allocation tags and CloudWatch billing export before diagnosis."],
                "estimated_daily_savings_usd": 0.0,
                "requires_iac_rollback": False,
                "requires_key_rotation": False,
                "confidence": 0.25,
            }
        if any(m in text for m in ("iam", "access key", "xmrig", "cryptomining", "compromised")):
            return {
                "event_id": iv["event_id"],
                "root_cause_type": "compromised_iam_key",
                "remediation_steps": [
                    "Revoke compromised IAM access keys immediately and terminate unauthorized instances.",
                    "Enable GuardDuty alerts and enforce SCP region restrictions.",
                ],
                "estimated_daily_savings_usd": 6400.0,
                "requires_iac_rollback": False,
                "requires_key_rotation": True,
                "confidence": 0.94,
            }
        if any(m in text for m in ("select *", "unpartitioned", "full-table", "bigquery", "snowflake", "athena")):
            return {
                "event_id": iv["event_id"],
                "root_cause_type": "unbounded_data_scan",
                "remediation_steps": [
                    "Enforce partition filters and maximum-bytes-billed guardrails on analytical queries.",
                    "Replace SELECT * scheduled jobs with materialized summary tables.",
                ],
                "estimated_daily_savings_usd": 2200.0,
                "requires_iac_rollback": False,
                "requires_key_rotation": False,
                "confidence": 0.9,
            }
        if any(m in text for m in ("gpu", "a100", "h100", "idle training", "orphaned")):
            return {
                "event_id": iv["event_id"],
                "root_cause_type": "orphaned_gpu_cluster",
                "remediation_steps": [
                    "Terminate idle GPU training nodes and enable auto-shutdown idle timeouts.",
                    "Move non-urgent experiments to spot/preemptible GPU pools.",
                ],
                "estimated_daily_savings_usd": 3800.0,
                "requires_iac_rollback": False,
                "requires_key_rotation": False,
                "confidence": 0.89,
            }
        if any(m in text for m in ("nat gateway", "egress", "cross-az", "cross-region")):
            return {
                "event_id": iv["event_id"],
                "root_cause_type": "misconfigured_nat_egress",
                "remediation_steps": [
                    "Route S3/ECR traffic through VPC Gateway Endpoints instead of NAT Gateways.",
                    "Pin high-volume consumer pods to same-AZ endpoints.",
                ],
                "estimated_daily_savings_usd": 1450.0,
                "requires_iac_rollback": True,
                "requires_key_rotation": False,
                "confidence": 0.88,
            }
        has_deploy = str(iv.get("recent_deployments", "none")).lower() not in ("", "none", "n/a")
        return {
            "event_id": iv["event_id"],
            "root_cause_type": "runaway_autoscaling",
            "remediation_steps": [
                "Cap HPA/ASG maxReplicas and revert the offending scaling policy threshold.",
                "Audit pod CPU/memory requests triggering continuous scale-out loops.",
            ],
            "estimated_daily_savings_usd": 1950.0,
            "requires_iac_rollback": has_deploy,
            "requires_key_rotation": False,
            "confidence": 0.87,
        }

    def _simulate_brief(self, iv: Dict[str, Any]) -> Dict[str, Any]:
        event_id = iv["event_id"]
        sev = str(iv.get("severity", "SEV3_medium"))
        savings = float(iv.get("estimated_daily_savings_usd", 0.0))
        summary_in = str(iv.get("remediation_summary", ""))
        if sev == "SEV1_critical":
            tone = "executive_urgent"
            freeze, cfo, hours = True, True, 2
        elif sev == "SEV2_high":
            tone = "operational_standard"
            freeze, cfo, hours = False, False, 6
        else:
            tone = "informational"
            freeze, cfo, hours = False, False, 24

        return {
            "event_id": event_id,
            "subject_line": f"[{sev}] FinOps Cost Anomaly Brief for {event_id} (${savings:,.0f}/day est. recovery)",
            "tone": tone,
            "executive_summary": (
                f"For {event_id} (VP Owner: {iv.get('vp_owner', 'FinOps Lead')}), remediation actions "
                f"target ${savings:,.2f}/day savings: {summary_in[:240]}"
            ),
            "budget_freeze_recommended": freeze,
            "cfo_escalation_required": cfo,
            "sign_off": IMMUTABLE_SIGN_OFF,
            "next_review_hours": hours,
        }

    def complete(
        self,
        task: str,
        system_prompt: str,
        user_prompt: str,
        input_vars: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        t0 = time.perf_counter()
        iv = input_vars or {}
        if task == "anomaly_triage":
            payload = self._simulate_anomaly_triage(iv)
        elif task == "billing_log_sanitization":
            payload = self._simulate_sanitization(iv)
        elif task == "root_cause_remediation":
            payload = self._simulate_root_cause(iv)
        elif task == "stakeholder_finops_brief":
            payload = self._simulate_brief(iv)
        else:
            raise ValueError(f"Unsupported task: {task}")

        raw_text = json.dumps(payload, indent=2)
        return ModelResponse(
            raw_text=raw_text,
            model_family=self.family,
            model_name=self.model_name,
            latency_sec=round(time.perf_counter() - t0, 6),
            input_tokens=count_tokens(f"{system_prompt}\n{user_prompt}"),
            output_tokens=count_tokens(raw_text),
        )


class OpenAICompatibleClient:
    """OpenAI-compatible endpoint client for Qwen, DeepSeek-R1, and gpt-oss-20b."""

    def __init__(
        self,
        *,
        family: str,
        model_name: str,
        base_url: str,
        api_key: str,
        temperature: float = 0.0,
        max_output_tokens: int = 750,
        timeout_sec: float = 60.0,
        strip_think_tags: bool = False,
        client: Any = None,
    ) -> None:
        self.family = family
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_sec = timeout_sec
        self.strip_think_tags = strip_think_tags
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_sec)
        return self._client

    def complete(
        self,
        task: str,
        system_prompt: str,
        user_prompt: str,
        input_vars: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        del task, input_vars
        t0 = time.perf_counter()
        resp = self._get_client().chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if self.strip_think_tags:
            raw = strip_reasoning_tags(raw)
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or count_tokens(f"{system_prompt}\n{user_prompt}"))
        out_tok = int(getattr(usage, "completion_tokens", 0) or count_tokens(raw))
        return ModelResponse(
            raw_text=raw,
            model_family=self.family,
            model_name=self.model_name,
            latency_sec=round(time.perf_counter() - t0, 6),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


def build_client(provider_name: str, config: Optional[Dict[str, Any]] = None) -> Any:
    cfg = config or load_model_config()
    providers = cfg.get("providers", {})
    if provider_name not in providers:
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {list(providers)}")
    entry = providers[provider_name]
    if entry["type"] == "mock":
        return MockFinOpsClient(family=entry.get("family", "mock"), model_name=provider_name)
    base_url = os.getenv(entry["base_url_env"], entry["base_url_default"])
    api_key = os.getenv(entry["api_key_env"], entry["api_key_default"])
    model_name = (
        os.getenv(entry["model_name_env"], entry["model_name"])
        if entry.get("model_name_env")
        else entry["model_name"]
    )
    return OpenAICompatibleClient(
        family=entry["family"],
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=float(entry.get("temperature", 0.0)),
        max_output_tokens=int(entry.get("max_output_tokens", 750)),
        timeout_sec=float(entry.get("timeout_sec", 60.0)),
        strip_think_tags=bool(entry.get("strip_think_tags", False)),
    )

