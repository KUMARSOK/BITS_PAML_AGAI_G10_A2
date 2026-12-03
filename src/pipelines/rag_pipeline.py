"""End-to-end guarded multimodal RAG pipeline (Member 1 integration)."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.config import load_app_config
from src.ingestion.multimodal_parser import estimate_tokens, load_chunks_jsonl
from src.prompting.guardrails import GuardrailEngine
from src.prompting.optimizer import render_prompt
from src.retrieval.hybrid_store import (
    HybridMultimodalStore,
    ShortTermMemory,
    build_sentence_transformer_embed_fn,
)
from src.schemas import Citation, DocumentChunk, GroundedAnswer, RAGTraceResult, RetrievalHit

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover
    OpenAI = None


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


class OpenAICompatibleGenerator:
    """Open-weight LLM generator via OpenAI-compatible API (Ollama / vLLM / Qwen2.5)."""

    def __init__(
        self,
        *,
        model_name: str = "qwen2.5:7b",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_sec: float = 60.0,
        fallback_to_extractive: bool = False,
        client: Any = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "ollama")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.fallback_to_extractive = fallback_to_extractive
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            if OpenAI is None:
                raise ImportError("openai package is required for OpenAICompatibleGenerator.")
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_sec,
            )
        return self._client

    def __call__(
        self,
        question: str,
        hits: Sequence[RetrievalHit],
        rendered_prompt: Dict[str, str],
    ) -> str:
        if not hits:
            return "Insufficient evidence in the indexed corpus."
        messages = [
            {"role": "system", "content": rendered_prompt.get("system", "")},
            {"role": "user", "content": rendered_prompt.get("user", question)},
        ]
        try:
            resp = self._get_client().chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content
            if self.fallback_to_extractive:
                return _default_grounded_synthesizer(question, hits, rendered_prompt)
            return "Insufficient evidence in the indexed corpus."
        except Exception:
            if self.fallback_to_extractive:
                return _default_grounded_synthesizer(question, hits, rendered_prompt)
            raise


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
        use_live_embeddings: Optional[bool] = None,
        use_chroma: Optional[bool] = None,
        use_live_llm: Optional[bool] = None,
        llm_model_name: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        fallback_to_extractive: bool = False,
    ) -> None:
        self.config = config or load_app_config()
        ret_cfg = self.config.get("retrieval", {})
        grd_cfg = self.config.get("guardrails", {})
        gen_cfg = self.config.get("generation", {})

        self.top_k = int(ret_cfg.get("top_k", 5))
        self.active_variant = str(gen_cfg.get("active_prompt_variant", "jinja2_ontology"))
        self.prompt_variants = self.config.get("prompts", {}).get("variants", {})
        self.blocked_sensitivities = tuple(grd_cfg.get("sensitivity_blocklist", ["restricted"]))

        live_emb = (
            bool(ret_cfg.get("use_live_embeddings", False))
            if use_live_embeddings is None
            else use_live_embeddings
        )
        live_chroma = (
            bool(ret_cfg.get("use_chroma", False))
            if use_chroma is None
            else use_chroma
        )
        live_llm = (
            (
                bool(gen_cfg.get("use_live_llm", False))
                or str(gen_cfg.get("provider", "")) in {"openai_compatible", "ollama", "vllm"}
            )
            if use_live_llm is None
            else use_live_llm
        )

        if store is not None:
            self.store = store
        else:
            embed_fn = (
                build_sentence_transformer_embed_fn(
                    str(ret_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
                )
                if live_emb
                else None
            )
            self.store = HybridMultimodalStore(
                dense_weight=float(ret_cfg.get("dense_weight", 0.55)),
                bm25_weight=float(ret_cfg.get("bm25_weight", 0.45)),
                rrf_k=int(ret_cfg.get("rrf_k", 60)),
                candidate_pool_k=int(ret_cfg.get("candidate_pool_k", 15)),
                enable_cache=bool(ret_cfg.get("enable_query_cache", True)),
                cache_max_entries=int(ret_cfg.get("cache_max_entries", 256)),
                embed_fn=embed_fn,
                persist_dir=ret_cfg.get("persist_dir") if live_chroma else None,
                collection_name=ret_cfg.get("collection_name"),
            )
        self.guardrails = guardrails or GuardrailEngine(
            max_query_chars=int(grd_cfg.get("max_query_chars", 1500)),
            max_query_tokens=int(grd_cfg.get("max_query_tokens", 350)),
            rate_limit_requests=int(grd_cfg.get("rate_limit_requests", 30)),
            rate_limit_window_sec=int(grd_cfg.get("rate_limit_window_sec", 60)),
            require_citations=bool(grd_cfg.get("require_citations", True)),
            min_retrieval_score=float(grd_cfg.get("min_retrieval_score", 0.05)),
            block_out_of_scope=bool(grd_cfg.get("block_out_of_scope", True)),
        )
        self.memory = memory or ShortTermMemory(window_turns=int(ret_cfg.get("memory_window_turns", 4)))
        if generator_fn is not None:
            self.generator_fn = generator_fn
        elif live_llm:
            self.generator_fn = OpenAICompatibleGenerator(
                model_name=str(llm_model_name or gen_cfg.get("model_name", "qwen2.5:7b")),
                base_url=llm_base_url or gen_cfg.get("base_url"),
                api_key=llm_api_key,
                temperature=float(gen_cfg.get("temperature", 0.0)),
                max_tokens=int(gen_cfg.get("max_output_tokens", 512)),
                fallback_to_extractive=fallback_to_extractive,
            )
        else:
            self.generator_fn = _default_grounded_synthesizer
        self._response_cache: Dict[str, Dict[str, Any]] = {}

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Index multimodal chunks into the hybrid retrieval store and clear response cache."""
        self._response_cache.clear()
        return self.store.index_chunks(chunks)

    def index_jsonl(self, jsonl_path: str | Path) -> int:
        """Load standardized DocumentChunk JSONL (Member 2 output) and index all chunks."""
        chunks = load_chunks_jsonl(jsonl_path)
        return self.index_chunks(chunks)

    def run(
        self,
        question: str,
        *,
        session_id: str = "default",
        filters: Optional[Dict[str, Any]] = None,
        prompt_variant: Optional[str] = None,
        instruction_override: Optional[str] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
        bypass_guardrails: bool = False,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Execute end-to-end guarded retrieval and generation, returning telemetry for eval."""
        t0 = time.perf_counter()

        if bypass_guardrails:
            sanitized_q = question.strip()
            in_guard_sec = 0.0
            in_violations: List[str] = []
        else:
            in_check = self.guardrails.check_input(question, client_id=session_id)
            if not in_check.allowed:
                return {
                    "question": question,
                    "answer": in_check.reason or "Blocked by input guardrail.",
                    "citations": [],
                    "retrieved_docs": [],
                    "retrieved_pages": [],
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
            in_guard_sec = in_check.latency_sec
            in_violations = in_check.violations

        variant = prompt_variant or self.active_variant
        cache_key = (
            f"{sanitized_q.lower()}|{variant}|{instruction_override or ''}|"
            f"{bypass_guardrails}|{sorted((filters or {}).items())}"
        )
        has_prior_history = bool(history) if history is not None else bool(self.memory.get_history(session_id))
        if use_cache and not has_prior_history and cache_key in self._response_cache:
            cached = dict(self._response_cache[cache_key])
            cached["cache_hit"] = True
            cached["guardrail_sec"] = in_guard_sec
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
        if history is not None:
            history_text = (
                "\n".join(f"{t['role'].upper()}: {t['content']}" for t in history)
                if history
                else "(no prior turns)"
            )
        else:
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
        if instruction_override:
            rendered = {
                "system": instruction_override.strip(),
                "user": rendered["user"],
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

        if bypass_guardrails:
            total_guardrail_sec = 0.0
            out_violations: List[str] = []
            grounded = GroundedAnswer(
                question=sanitized_q,
                answer=raw_answer.strip() or "Insufficient evidence in the indexed corpus.",
                citations=citations,
                refused=not bool(citations),
                refusal_reason=None if citations else "No retrieved chunks.",
            )
        else:
            out_check = self.guardrails.check_output(raw_answer, citations, hits)
            total_guardrail_sec = round(in_guard_sec + out_check.latency_sec, 6)
            out_violations = out_check.violations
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

        if history is None and not grounded.refused and not bypass_guardrails:
            self.memory.add_turn(session_id, "user", sanitized_q)
            self.memory.add_turn(session_id, "assistant", grounded.answer, cited_sources=retrieved_docs)

        result: Dict[str, Any] = {
            "question": sanitized_q,
            "answer": grounded.answer,
            "citations": [c.model_dump() for c in grounded.citations],
            "retrieved_docs": retrieved_docs,
            "retrieved_pages": [h.chunk.page for h in hits],
            "retrieved_chunks": [h.chunk.chunk_id for h in hits],
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "guardrail_sec": total_guardrail_sec,
            "latency_sec": round(time.perf_counter() - t0, 6),
            "refused": grounded.refused,
            "violations": in_violations + out_violations,
            "cache_hit": False,
        }
        if (
            use_cache
            and history is None
            and not grounded.refused
            and not bypass_guardrails
            and len(self.memory.get_history(session_id)) <= 2
        ):
            self._response_cache[cache_key] = dict(result)
        return result

    def run_trace(
        self,
        question: str,
        *,
        session_id: str = "default",
        filters: Optional[Dict[str, Any]] = None,
        prompt_variant: Optional[str] = None,
        instruction_override: Optional[str] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
        bypass_guardrails: bool = False,
        use_cache: bool = True,
    ) -> RAGTraceResult:
        """Execute pipeline and return a standardized RAGTraceResult for evaluation."""
        res = self.run(
            question,
            session_id=session_id,
            filters=filters,
            prompt_variant=prompt_variant,
            instruction_override=instruction_override,
            history=history,
            bypass_guardrails=bypass_guardrails,
            use_cache=use_cache,
        )
        formatted_citations = [
            f"{c['source']}:p{c['page']}" for c in res.get("citations", [])
        ]
        return RAGTraceResult(
            question=res["question"],
            answer=res["answer"],
            retrieved_docs=list(res.get("retrieved_docs", [])),
            retrieved_pages=list(res.get("retrieved_pages", [])),
            citations=formatted_citations,
            input_tokens=int(res.get("input_tokens", 0)),
            output_tokens=int(res.get("output_tokens", 0)),
            guardrail_latency_sec=float(res.get("guardrail_sec", 0.0)),
            total_latency_sec=float(res.get("latency_sec", 0.0)),
            blocked_by_guardrail=bool(res.get("refused", False)),
        )
