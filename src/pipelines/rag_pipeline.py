"""End-to-end guarded multimodal RAG pipeline (Member 1 integration)."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.config import load_app_config
from src.ingestion.multimodal_parser import estimate_tokens
from src.prompting.guardrails import GuardrailEngine
from src.prompting.optimizer import render_prompt
from src.retrieval.hybrid_store import HybridMultimodalStore, ShortTermMemory
from src.schemas import Citation, DocumentChunk, GroundedAnswer, RetrievalHit


def _default_grounded_synthesizer(
    question: str,
    hits: Sequence[RetrievalHit],
    rendered_prompt: Dict[str, str],
) -> str:
    """Deterministic extractive synthesizer when no external LLM backend is attached."""
    if not hits:
        return "Insufficient evidence in the indexed corpus."
    q_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    ranked_sentences: List[tuple[int, str, RetrievalHit]] = []

    for hit in hits[:3]:
        raw_lines = [ln.strip() for ln in re.split(r"(?<=[.!?])\s+|\n+", hit.chunk.content) if ln.strip()]
        for ln in raw_lines:
            ln_terms = set(re.findall(r"[a-z0-9]+", ln.lower()))
            overlap = len(q_terms & ln_terms)
            ranked_sentences.append((overlap, ln, hit))

    ranked_sentences.sort(key=lambda item: (item[0], item[2].score), reverse=True)
    selected: List[str] = []
    seen_lines: set[str] = set()
    for _, sentence, hit in ranked_sentences[:3]:
        if sentence not in seen_lines:
            seen_lines.add(sentence)
            selected.append(f"{sentence} [{hit.chunk.source}, p.{hit.chunk.page}]")

    if not selected:
        top = hits[0].chunk
        return f"{top.content[:240]} [{top.source}, p.{top.page}]"
    return " ".join(selected)


class MultimodalRAGPipeline:
    """Orchestrates Guardrails -> Memory -> Filtered Hybrid Retrieval -> Prompting -> Citations."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        store: Optional[HybridMultimodalStore] = None,
        guardrails: Optional[GuardrailEngine] = None,
        memory: Optional[ShortTermMemory] = None,
        generator_fn: Optional[Callable[[str, Sequence[RetrievalHit], Dict[str, str]], str]] = None,
    ) -> None:
        self.config = config or load_app_config()
        ret_cfg = self.config.get("retrieval", {})
        grd_cfg = self.config.get("guardrails", {})
        gen_cfg = self.config.get("generation", {})

        self.top_k = int(ret_cfg.get("top_k", 5))
        self.active_variant = str(gen_cfg.get("active_prompt_variant", "jinja2_ontology"))
        self.prompt_variants = self.config.get("prompts", {}).get("variants", {})
        self.blocked_sensitivities = tuple(grd_cfg.get("sensitivity_blocklist", ["restricted"]))

        self.store = store or HybridMultimodalStore(
            dense_weight=float(ret_cfg.get("dense_weight", 0.55)),
            bm25_weight=float(ret_cfg.get("bm25_weight", 0.45)),
            rrf_k=int(ret_cfg.get("rrf_k", 60)),
            candidate_pool_k=int(ret_cfg.get("candidate_pool_k", 15)),
            enable_cache=bool(ret_cfg.get("enable_query_cache", True)),
            cache_max_entries=int(ret_cfg.get("cache_max_entries", 256)),
        )
        self.guardrails = guardrails or GuardrailEngine(
            max_query_chars=int(grd_cfg.get("max_query_chars", 1500)),
            max_query_tokens=int(grd_cfg.get("max_query_tokens", 350)),
            rate_limit_requests=int(grd_cfg.get("rate_limit_requests", 30)),
            rate_limit_window_sec=int(grd_cfg.get("rate_limit_window_sec", 60)),
            require_citations=bool(grd_cfg.get("require_citations", True)),
            min_retrieval_score=float(grd_cfg.get("min_retrieval_score", 0.05)),
        )
        self.memory = memory or ShortTermMemory(window_turns=int(ret_cfg.get("memory_window_turns", 4)))
        self.generator_fn = generator_fn or _default_grounded_synthesizer
        self._response_cache: Dict[str, Dict[str, Any]] = {}

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Index multimodal chunks into the hybrid retrieval store and clear response cache."""
        self._response_cache.clear()
        return self.store.index_chunks(chunks)

    def run(
        self,
        question: str,
        *,
        session_id: str = "default",
        filters: Optional[Dict[str, Any]] = None,
        prompt_variant: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Execute end-to-end guarded retrieval and generation, returning telemetry for eval."""
        t0 = time.perf_counter()

        in_check = self.guardrails.check_input(question, client_id=session_id)
        if not in_check.allowed:
            return {
                "question": question,
                "answer": in_check.reason or "Blocked by input guardrail.",
                "citations": [],
                "retrieved_docs": [],
                "retrieved_chunks": [],
                "input_tokens": estimate_tokens(question),
                "output_tokens": estimate_tokens(in_check.reason or ""),
                "guardrail_sec": in_check.latency_sec,
                "latency_sec": round(time.perf_counter() - t0, 6),
                "refused": True,
                "violations": in_check.violations,
                "cache_hit": False,
            }

        sanitized_q = in_check.sanitized_text
        variant = prompt_variant or self.active_variant
        cache_key = f"{sanitized_q.lower()}|{variant}|{sorted((filters or {}).items())}"
        if use_cache and not self.memory.get_history(session_id) and cache_key in self._response_cache:
            cached = dict(self._response_cache[cache_key])
            cached["cache_hit"] = True
            cached["guardrail_sec"] = in_check.latency_sec
            cached["latency_sec"] = round(time.perf_counter() - t0, 6)
            return cached

        hits = self.store.search(
            sanitized_q,
            top_k=self.top_k,
            filters=filters,
            blocked_sensitivities=self.blocked_sensitivities,
        )

        context_blocks = [
            f"[{h.chunk.source}, p.{h.chunk.page} | {h.chunk.modality}] {h.chunk.content}"
            for h in hits
        ]
        context_text = "\n".join(context_blocks) if context_blocks else "(no retrieved chunks)"
        history_text = self.memory.format_history(session_id)

        if self.prompt_variants and variant in self.prompt_variants:
            rendered = render_prompt(
                self.prompt_variants,
                variant,
                question=sanitized_q,
                context=context_text,
                history=history_text,
            )
        else:
            rendered = {
                "system": "Answer strictly from context with [source, p.page] citations.",
                "user": f"{context_text}\n\nQuestion: {sanitized_q}",
            }

        raw_answer = self.generator_fn(sanitized_q, hits, rendered)
        citations = [
            Citation(
                chunk_id=h.chunk.chunk_id,
                source=h.chunk.source,
                page=h.chunk.page,
                modality=h.chunk.modality,
                snippet=h.chunk.content[:140],
            )
            for h in hits
        ]

        out_check = self.guardrails.check_output(raw_answer, citations, hits)
        total_guardrail_sec = round(in_check.latency_sec + out_check.latency_sec, 6)

        if not out_check.allowed:
            grounded = GroundedAnswer(
                question=sanitized_q,
                answer=out_check.sanitized_text,
                citations=[],
                refused=True,
                refusal_reason=out_check.reason,
            )
        else:
            grounded = GroundedAnswer(
                question=sanitized_q,
                answer=out_check.sanitized_text,
                citations=citations,
                refused=False,
            )

        retrieved_docs: List[str] = []
        for h in hits:
            if h.chunk.source not in retrieved_docs:
                retrieved_docs.append(h.chunk.source)

        in_tokens = estimate_tokens(rendered["system"] + "\n" + rendered["user"])
        out_tokens = estimate_tokens(grounded.answer)

        if not grounded.refused:
            self.memory.add_turn(session_id, "user", sanitized_q)
            self.memory.add_turn(session_id, "assistant", grounded.answer, cited_sources=retrieved_docs)

        result: Dict[str, Any] = {
            "question": sanitized_q,
            "answer": grounded.answer,
            "citations": [c.model_dump() for c in grounded.citations],
            "retrieved_docs": retrieved_docs,
            "retrieved_chunks": [h.chunk.chunk_id for h in hits],
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "guardrail_sec": total_guardrail_sec,
            "latency_sec": round(time.perf_counter() - t0, 6),
            "refused": grounded.refused,
            "violations": in_check.violations + out_check.violations,
            "cache_hit": False,
        }
        if use_cache and not grounded.refused and len(self.memory.get_history(session_id)) <= 2:
            self._response_cache[cache_key] = dict(result)
        return result
