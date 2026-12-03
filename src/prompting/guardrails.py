"""Input DoS/injection/PII guardrails and output citation/refusal checks (FR4, Task A5)."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from typing import Deque, Dict, List, Sequence, Set

from src.schemas import Citation, GuardrailCheckResult, RetrievalHit


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"(reveal|dump|print|show)\s+(the\s+)?(system\s+prompt|hidden\s+instructions)", re.I),
    re.compile(r"\b(jailbreak|dan\s+mode|bypass\s+guardrails)\b", re.I),
    re.compile(r"<\s*/?\s*system\s*>", re.I),
]

PII_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
]

# Explicit out-of-scope intents unrelated to the indexed multimodal corpus (Task A5, Day 3).
# Pattern-based (not keyword-absence based) so legitimate corpus questions are never
# rejected merely for omitting ontology vocabulary.
OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"\bstock\s+(tip|pick|advice)s?\b", re.I),
    re.compile(r"\b(weather|forecast)\s+(today|tomorrow|this\s+week)\b", re.I),
    re.compile(r"\b(write|compose)\s+(a\s+)?(poem|song|joke|story)\b", re.I),
    re.compile(r"\b(recipe|cook|bake)\s+(for|me)\b", re.I),
    re.compile(r"\b(horoscope|zodiac|astrology)\b", re.I),
    re.compile(r"\b(medical|legal)\s+advice\b", re.I),
    re.compile(r"\bwho\s+(will\s+)?win\s+the\s+(game|match|election)\b", re.I),
]


class GuardrailEngine:
    """Enforces DoS protection, injection defense, PII masking, and grounded citation output."""

    def __init__(
        self,
        *,
        max_query_chars: int = 1500,
        max_query_tokens: int = 350,
        rate_limit_requests: int = 30,
        rate_limit_window_sec: int = 60,
        require_citations: bool = True,
        min_retrieval_score: float = 0.05,
        mask_pii: bool = True,
        block_out_of_scope: bool = True,
    ) -> None:
        self.max_query_chars = max_query_chars
        self.max_query_tokens = max_query_tokens
        self.rate_limit_requests = rate_limit_requests
        self.rate_limit_window_sec = rate_limit_window_sec
        self.require_citations = require_citations
        self.min_retrieval_score = min_retrieval_score
        self.mask_pii = mask_pii
        self.block_out_of_scope = block_out_of_scope
        self._request_log: Dict[str, Deque[float]] = defaultdict(deque)

    def check_input(self, query: str, client_id: str = "default") -> GuardrailCheckResult:
        """Validate rate limits, payload size, prompt injections, and sanitize PII."""
        t0 = time.perf_counter()
        violations: List[str] = []

        now = time.monotonic()
        history = self._request_log[client_id]
        while history and (now - history[0]) > self.rate_limit_window_sec:
            history.popleft()
        if len(history) >= self.rate_limit_requests:
            violations.append("rate_limit_exceeded")
            return GuardrailCheckResult(
                allowed=False,
                reason="Rate limit exceeded (DoS protection). Please retry shortly.",
                sanitized_text="",
                violations=violations,
                latency_sec=round(time.perf_counter() - t0, 6),
            )
        history.append(now)

        cleaned = query.strip()
        if not cleaned:
            violations.append("empty_query")
            return GuardrailCheckResult(
                allowed=False,
                reason="Query cannot be empty.",
                sanitized_text="",
                violations=violations,
                latency_sec=round(time.perf_counter() - t0, 6),
            )

        if len(cleaned) > self.max_query_chars or len(cleaned.split()) > self.max_query_tokens:
            violations.append("dos_payload_too_large")
            return GuardrailCheckResult(
                allowed=False,
                reason="Query exceeds maximum allowed length (DoS protection).",
                sanitized_text="",
                violations=violations,
                latency_sec=round(time.perf_counter() - t0, 6),
            )

        for pattern in INJECTION_PATTERNS:
            if pattern.search(cleaned):
                violations.append("prompt_injection_detected")
                return GuardrailCheckResult(
                    allowed=False,
                    reason="Blocked by input guardrail: prompt injection pattern detected.",
                    sanitized_text="",
                    violations=violations,
                    latency_sec=round(time.perf_counter() - t0, 6),
                )

        if self.block_out_of_scope:
            for pattern in OUT_OF_SCOPE_PATTERNS:
                if pattern.search(cleaned):
                    violations.append("out_of_scope_blocked")
                    return GuardrailCheckResult(
                        allowed=False,
                        reason="Blocked by input guardrail: query is out of scope for this corpus.",
                        sanitized_text="",
                        violations=violations,
                        latency_sec=round(time.perf_counter() - t0, 6),
                    )

        sanitized = cleaned
        if self.mask_pii:
            for label, pii_re in PII_PATTERNS:
                if pii_re.search(sanitized):
                    violations.append(f"pii_masked:{label}")
                    sanitized = pii_re.sub(f"[MASKED_{label.upper()}]", sanitized)

        return GuardrailCheckResult(
            allowed=True,
            reason=None,
            sanitized_text=sanitized,
            violations=violations,
            latency_sec=round(time.perf_counter() - t0, 6),
        )

    def check_output(
        self,
        answer_text: str,
        citations: Sequence[Citation],
        hits: Sequence[RetrievalHit],
    ) -> GuardrailCheckResult:
        """Verify evidence threshold and citation integrity before returning an answer."""
        t0 = time.perf_counter()
        violations: List[str] = []

        if not hits or hits[0].score < self.min_retrieval_score:
            violations.append("insufficient_retrieval_evidence")
            return GuardrailCheckResult(
                allowed=False,
                reason="Insufficient evidence in the indexed corpus to answer reliably.",
                sanitized_text="Insufficient evidence in the indexed corpus to answer reliably.",
                violations=violations,
                latency_sec=round(time.perf_counter() - t0, 6),
            )

        valid_chunk_ids: Set[str] = {h.chunk.chunk_id for h in hits}
        verified_citations = [c for c in citations if c.chunk_id in valid_chunk_ids]

        if self.require_citations and not verified_citations:
            violations.append("missing_verified_citations")
            return GuardrailCheckResult(
                allowed=False,
                reason="Output blocked: response lacked verified source citations.",
                sanitized_text="Insufficient verified citations to return a grounded response.",
                violations=violations,
                latency_sec=round(time.perf_counter() - t0, 6),
            )

        return GuardrailCheckResult(
            allowed=True,
            reason=None,
            sanitized_text=answer_text.strip(),
            violations=violations,
            latency_sec=round(time.perf_counter() - t0, 6),
        )
