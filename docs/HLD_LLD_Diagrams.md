# High-Level & Low-Level Design (Task A3) — Group G10

**Author:** Member 1 — Sourav (Tech Lead / Architect)

## 1. High-Level Architecture (HLD)

```mermaid
flowchart LR
    U[User Query] --> IG[Input Guardrail: DoS / Rate Limit / Injection / PII]
    IG -->|Blocked| REF[Refusal Response + Guardrail Telemetry]
    IG -->|Allowed| CACHE{Query Cache Hit?}
    CACHE -->|Yes| OUT[Return Cached GroundedAnswer]
    CACHE -->|No| MEM[Short-Term Conversation Memory]
    MEM --> RET[Hybrid Multimodal Store: Metadata Filter + Dense + BM25 RRF]
    CORPUS[(100+ PDF/PPT Corpus)] --> PARSE[Multimodal Parser: Text + Tables + Diagram OCR]
    PARSE --> RET
    RET --> PRM[Prompt Renderer: 5 Ablation Variants / DSPy Optimized]
    PRM --> GEN[Grounded Generator]
    GEN --> OG[Output Guardrail: Evidence Threshold + Citation Check]
    OG --> TEL[Latency / Token / Consistency Telemetry]
    TEL --> OUT
```

## 2. Low-Level Request Sequence (LLD)

```mermaid
sequenceDiagram
    participant Caller
    participant Pipeline as MultimodalRAGPipeline
    participant Guard as GuardrailEngine
    participant Mem as ShortTermMemory
    participant Store as HybridMultimodalStore
    participant Gen as GroundedSynthesizer

    Caller->>Pipeline: run(question, session_id, filters)
    Pipeline->>Guard: check_input(question, client_id)
    alt DoS / Prompt Injection / Empty
        Guard-->>Pipeline: allowed=False (guardrail_sec)
        Pipeline-->>Caller: refused=True
    else Allowed (PII masked)
        Pipeline->>Mem: format_history(session_id)
        Pipeline->>Store: search(sanitized_q, top_k, filters)
        Store-->>Pipeline: top-k RetrievalHits (RRF fused)
        Pipeline->>Gen: generate(sanitized_q, hits, rendered_prompt)
        Gen-->>Pipeline: raw_answer
        Pipeline->>Guard: check_output(raw_answer, citations, hits)
        Guard-->>Pipeline: allowed=True/False (guardrail_sec)
        Pipeline->>Mem: add_turn(user, assistant)
        Pipeline-->>Caller: GroundedAnswer + latency + tokens + guardrail_sec
    end
```

## 3. Constraint-to-Design Mapping (FR1–FR5, NFR1–NFR2)

| Constraint | Requirement | Implementing Module(s) | Verification Mechanism |
| --- | --- | --- | --- |
| **FR1** | Multi-document multimodal ingestion (PDF/PPT text, tables, images) | `src/ingestion/multimodal_parser.py`, `src/schemas.py` | Standardized `DocumentChunk` JSONL with `modality` in `{text, table, image}` |
| **FR2** | Searchable text + tables + diagrams with source/page citations | `src/retrieval/hybrid_store.py`, `src/schemas.py` | Metadata-filtered RRF search + mandatory `Citation` validation |
| **FR3** | End-to-end P95 latency `< 90s` | `src/retrieval/hybrid_store.py`, `src/pipelines/rag_pipeline.py` | Bounded `top_k=5`, `candidate_pool_k=15`, LRU query/response cache |
| **FR4** | DoS + guardrails `< 6s` overhead | `src/prompting/guardrails.py` | Sliding-window rate limit, payload cap, regex injection/PII, `guardrail_sec` timer |
| **FR5** | Self-improving prompt loop (`>= 3` iterations, dev/test split) | `src/prompting/optimizer.py`, `configs/prompts_part_a.yaml` | `SelfImprovingPromptOptimizer` on Dev split only; 5 ablation templates |
| **NFR1** | `>= 5`-run consistency check | `eval/evaluate_part_a.py`, `src/pipelines/rag_pipeline.py` | Deterministic `temperature=0.0` + `benchmark_pipeline(..., consistency_runs=5)` |
| **NFR2** | Token optimization vs. naive whole-page baseline | `src/pipelines/rag_pipeline.py`, `eval/evaluate_part_a.py` | Chunk budgeting (`512` tokens) + `avg_input_tokens` / `avg_output_tokens` logs |
