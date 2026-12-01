# BITS_PAML_AGAI_G10_A2 — Multimodal Document Retrieval System (Part A)

**Course:** PCAM* ZG516 Applied Generative AI (BITS WILP) — Assignment 2, Group G10
**Tech Lead / Architect (Member 1):** Sourav (`KUMARSOK`)

## Overview
Part A implements a guarded, hybrid multimodal Retrieval-Augmented Generation (RAG) system designed for a corpus of 100+ PDFs and PowerPoint decks containing text, tables, and diagrams.

### Key Architectural Constraints (FR1–FR5, NFR1–NFR2)
- **FR1 / FR2 (Multimodal Searchability):** Unified ingestion and metadata-filtered hybrid retrieval across `text`, `table`, and `image` (OCR/diagram) chunks with strict source/page citations.
- **FR3 (Latency):** End-to-end P95 latency `< 90s` with query/context caching and bounded top-k fusion.
- **FR4 (DoS & Guardrails):** Rate-limiting, input length/complexity checks, prompt-injection & PII filtering, and output citation/refusal enforcement with `< 6s` guardrail overhead.
- **FR5 (Self-Improving Prompt Loop):** Iterative prompt optimization (dev split only, `>= 3` iterations) alongside prompt ablation variants (`zero_shot`, `f_string`, `three_shot`, `jinja2_ontology`, `react_create`).
- **NFR1 (Consistency):** Deterministic retrieval/synthesis support for `>= 5`-run consistency benchmarking.
- **NFR2 (Token Optimization):** Top-k context budgeting and token tracking compared against a naive full-page baseline.

## Repository Structure
```text
BITS_PAML_AGAI_G10_A2/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── config.yaml
│   ├── ontology.yaml
│   └── prompts_part_a.yaml
├── src/
│   ├── config.py
│   ├── schemas.py
│   ├── ingestion/multimodal_parser.py
│   ├── retrieval/hybrid_store.py
│   ├── prompting/guardrails.py
│   ├── prompting/optimizer.py
│   └── pipelines/rag_pipeline.py
├── eval/
│   ├── golden_set_part_a.jsonl
│   ├── evaluate_part_a.py
│   └── results/
├── notebooks/
│   └── Part_A_End_to_End_Demo.ipynb
├── docs/
│   └── HLD_LLD_Diagrams.md
└── tests/
    └── test_part_a_pipeline.py
```

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Verification Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Run Part A Evaluation Harness
```bash
python -m eval.evaluate_part_a --golden eval/golden_set_part_a.jsonl --runs 5 --output eval/results/part_a_benchmark.json
```

### Team Branching Rules
- Never push directly to `main` after initial Day 1 setup.
- Use member feature branches: `feat/m1-*`, `feat/m2-*`, `feat/m3-*`, `feat/m4-*`.
