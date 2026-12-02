"""Unified Pydantic v2 (with stdlib fallback) schemas for Part A."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

try:
    from pydantic import BaseModel, Field, model_validator  # type: ignore
    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover
    HAS_PYDANTIC = False


ModalityType = Literal["text", "table", "image"]
SensitivityType = Literal["public", "internal_sanitized", "restricted"]


if HAS_PYDANTIC:

    class DocumentChunk(BaseModel):
        """Standardized multimodal chunk emitted by Member 2 and indexed by Member 1."""

        chunk_id: str = Field(..., min_length=1)
        doc_id: str = Field(..., min_length=1)
        source: str = Field(..., min_length=1)
        page: int = Field(..., ge=1)
        doc_type: str = Field(default="pdf", min_length=1)
        modality: ModalityType = Field(default="text")
        section: str = Field(default="body")
        topic: str = Field(default="general")
        sensitivity: SensitivityType = Field(default="public")
        content: str = Field(..., min_length=1)
        token_count: int = Field(default=0, ge=0)
        metadata: Dict[str, Any] = Field(default_factory=dict)

        @model_validator(mode="after")
        def _populate_token_count(self) -> "DocumentChunk":
            if self.token_count == 0 and self.content.strip():
                self.token_count = max(1, len(self.content.split()))
            return self

    class Citation(BaseModel):
        """Strict source citation required on grounded answers."""

        chunk_id: str = Field(..., min_length=1)
        source: str = Field(..., min_length=1)
        page: int = Field(..., ge=1)
        modality: ModalityType = Field(default="text")
        snippet: str = Field(default="")

    class GroundedAnswer(BaseModel):
        """Validated pipeline output payload with refusal and citation invariants."""

        question: str = Field(..., min_length=1)
        answer: str = Field(..., min_length=1)
        citations: List[Citation] = Field(default_factory=list)
        refused: bool = Field(default=False)
        refusal_reason: Optional[str] = Field(default=None)

        @model_validator(mode="after")
        def _enforce_citation_rule(self) -> "GroundedAnswer":
            if not self.refused and not self.citations:
                raise ValueError("Non-refused GroundedAnswer must include at least one citation.")
            if self.refused and not self.refusal_reason:
                self.refusal_reason = "Insufficient verified evidence or blocked by guardrail."
            return self

    class RetrievalHit(BaseModel):
        """Scored retrieval hit returned by the hybrid multimodal store."""

        chunk: DocumentChunk
        score: float = Field(..., ge=0.0)
        dense_score: float = Field(default=0.0, ge=0.0)
        bm25_score: float = Field(default=0.0, ge=0.0)

    class ConversationTurn(BaseModel):
        """Short-term memory turn stored per session."""

        role: Literal["user", "assistant"]
        content: str = Field(..., min_length=1)
        cited_sources: List[str] = Field(default_factory=list)

    class GuardrailCheckResult(BaseModel):
        """Result of input/output safety, DoS, and grounding checks."""

        allowed: bool
        reason: Optional[str] = None
        sanitized_text: str = ""
        violations: List[str] = Field(default_factory=list)
        latency_sec: float = Field(default=0.0, ge=0.0)

    class GoldenQuestion(BaseModel):
        """Schema for every ground-truth Q&A item in eval/golden_set_part_a.jsonl."""

        question_id: str = Field(..., pattern=r"^Q\d{2}$")
        split: Literal["dev", "test"]
        modality: Literal["text", "table", "image"]
        question: str = Field(..., min_length=10)
        expected_answer: str = Field(..., min_length=3)
        source_doc: str
        page_number: int = Field(..., ge=1)
        difficulty: Literal["single_hop", "multi_hop"] = "single_hop"

    class RAGTraceResult(BaseModel):
        """Standardized output contract returned by src/pipelines/rag_pipeline.py."""

        question: str
        answer: str
        retrieved_docs: List[str]
        retrieved_pages: List[int] = Field(default_factory=list)
        citations: List[str] = Field(default_factory=list)
        input_tokens: int = Field(..., ge=0)
        output_tokens: int = Field(..., ge=0)
        guardrail_latency_sec: float = Field(0.0, ge=0.0)
        total_latency_sec: float = Field(0.0, ge=0.0)
        blocked_by_guardrail: bool = False
        error: Optional[str] = None

else:  # pragma: no cover

    class _CompatModel:
        def model_dump(self) -> Dict[str, Any]:
            return asdict(self)

        @classmethod
        def model_validate(cls, data: Dict[str, Any]) -> Any:
            return cls(**data)

    @dataclass
    class DocumentChunk(_CompatModel):
        chunk_id: str
        doc_id: str
        source: str
        page: int
        doc_type: str = "pdf"
        modality: str = "text"
        section: str = "body"
        topic: str = "general"
        sensitivity: str = "public"
        content: str = ""
        token_count: int = 0
        metadata: Dict[str, Any] = field(default_factory=dict)

        def __post_init__(self) -> None:
            if not self.chunk_id or not self.doc_id or not self.source:
                raise ValueError("chunk_id, doc_id, and source must be non-empty.")
            if self.page < 1:
                raise ValueError("page must be >= 1.")
            if self.modality not in ("text", "table", "image"):
                raise ValueError(f"Unsupported modality: {self.modality}")
            if self.sensitivity not in ("public", "internal_sanitized", "restricted"):
                raise ValueError(f"Unsupported sensitivity: {self.sensitivity}")
            if not self.content.strip():
                raise ValueError("content must be non-empty.")
            if self.token_count == 0:
                self.token_count = max(1, len(self.content.split()))

    @dataclass
    class Citation(_CompatModel):
        chunk_id: str
        source: str
        page: int
        modality: str = "text"
        snippet: str = ""

        def __post_init__(self) -> None:
            if self.page < 1:
                raise ValueError("Citation page must be >= 1.")

    @dataclass
    class GroundedAnswer(_CompatModel):
        question: str
        answer: str
        citations: List[Citation] = field(default_factory=list)
        refused: bool = False
        refusal_reason: Optional[str] = None

        def __post_init__(self) -> None:
            normalized_citations: List[Citation] = []
            for item in self.citations:
                if isinstance(item, dict):
                    normalized_citations.append(Citation(**item))
                else:
                    normalized_citations.append(item)
            self.citations = normalized_citations
            if not self.refused and not self.citations:
                raise ValueError("Non-refused GroundedAnswer must include at least one citation.")
            if self.refused and not self.refusal_reason:
                self.refusal_reason = "Insufficient verified evidence or blocked by guardrail."

    @dataclass
    class RetrievalHit(_CompatModel):
        chunk: DocumentChunk
        score: float
        dense_score: float = 0.0
        bm25_score: float = 0.0

    @dataclass
    class ConversationTurn(_CompatModel):
        role: str
        content: str
        cited_sources: List[str] = field(default_factory=list)

    @dataclass
    class GuardrailCheckResult(_CompatModel):
        allowed: bool
        reason: Optional[str] = None
        sanitized_text: str = ""
        violations: List[str] = field(default_factory=list)
        latency_sec: float = 0.0

    @dataclass
    class GoldenQuestion(_CompatModel):
        question_id: str
        split: str
        modality: str
        question: str
        expected_answer: str
        source_doc: str
        page_number: int
        difficulty: str = "single_hop"

        def __post_init__(self) -> None:
            if not re.match(r"^Q\d{2}$", self.question_id):
                raise ValueError(f"Invalid question_id: {self.question_id}")
            if self.split not in ("dev", "test"):
                raise ValueError(f"Invalid split: {self.split}")
            if self.modality not in ("text", "table", "image"):
                raise ValueError(f"Invalid modality: {self.modality}")
            if self.page_number < 1:
                raise ValueError("page_number must be >= 1.")

    @dataclass
    class RAGTraceResult(_CompatModel):
        question: str
        answer: str
        retrieved_docs: List[str]
        retrieved_pages: List[int] = field(default_factory=list)
        citations: List[str] = field(default_factory=list)
        input_tokens: int = 0
        output_tokens: int = 0
        guardrail_latency_sec: float = 0.0
        total_latency_sec: float = 0.0
        blocked_by_guardrail: bool = False
        error: Optional[str] = None