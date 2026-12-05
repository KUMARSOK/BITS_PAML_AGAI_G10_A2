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

## Member 2 Day 1 corpus inventory (E1)

The corpus covers **U.S. energy markets and electricity**. It contains 113 distinct official U.S. Energy Information Administration publications, including 86 PDFs and 27 native PowerPoint decks. The collection includes short-term outlooks, state energy tables, electricity reports, and long-term outlook charts and model documentation. Instructor approval was confirmed for Day 2. [Annual Energy Outlook archive](https://www.eia.gov/outlooks/aeo/archive.php) · [Short-Term Energy Outlook archive](https://www.eia.gov/outlooks/steo/outlook.php) · [State Energy Data System](https://www.eia.gov/state/seds/seds-data-complete.php) · [EIA reuse policy](https://www.eia.gov/about/copyrights_reuse.php)

- [E1 inventory CSV](eval/results/exp_e1_corpus_inventory.csv) lists the title, publication date or year, source URL, local filename, SHA-256, and content counts for each document.
- [E1 summary JSON](eval/results/exp_e1_corpus_summary.json) records the corpus totals, the screening method, and examples checked against the original files.

The inventory covers 2,553 PDF pages and 535 slides. Across the corpus, 82 documents showed table evidence and 79 showed visual evidence. The PowerPoint decks contain 708 native chart objects. PDF table counts use numbered headings, and PDF visual counts use captions and layout signals.

The raw corpus is kept in the Git-ignored `data/raw_corpus/` directory. From the repository root, the following command restores missing files from their publisher URLs and verifies the recorded hashes. A checksum mismatch may indicate that a publisher has updated a source.

```bash
python - <<'PY'
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

with Path("eval/results/exp_e1_corpus_inventory.csv").open(encoding="utf-8", newline="") as inventory:
    for row in csv.DictReader(inventory):
        path = Path("data/raw_corpus") / row["source"]
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(row["source_url"], timeout=90) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise SystemExit(f"Checksum mismatch for {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(path)
PY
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

### Member 2 Day 2 multimodal parsing

After restoring the corpus, install Tesseract and its English data. LibreOffice is required for legacy `.ppt` files. For DocLayout-YOLO, install the optional packages below and download the published DocStructBench checkpoint linked by the project. [DocLayout-YOLO project](https://github.com/opendatalab/DocLayout-YOLO) · [DocStructBench checkpoint](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench/blob/main/doclayout_yolo_docstructbench_imgsz1024.pt)

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-eng
pip install 'doclayout-yolo==0.0.4' 'huggingface-hub<1'
python -m src.ingestion.parse_corpus --yolo-weights /path/to/doclayout_yolo_docstructbench_imgsz1024.pt
```

The command writes `data/processed_chunks.jsonl` with one `DocumentChunk` per line. Source paths match the E1 inventory, and page and slide numbers are one-based. The PDF parser uses native text and table geometry, runs YOLO on pages with numbered figure captions and on scanned pages, and applies OCR to raster diagrams. The PowerPoint parser reads editable tables and cached chart values and uses OCR on embedded picture crops. Complex or image-only PDF tables may require review. Use `--corpus` and `--output` for a separate sample export.

### Member 2 final corpus, E2 and index rebuild

Run the handoff against the approved raw files and the Day 2 JSONL. The comparison fixes the chunks, BM25 settings, and retrieval depth while comparing two CPU embeddings on the development split. The rebuild scores the persisted Chroma vectors with exact cosine similarity and uses the chunk ID to break tied dense scores.

```bash
python -m eval.member2_handoff prepare
python -m eval.member2_handoff compare
python -m eval.member2_handoff verify
```

The selected encoder and Chroma collection are stored together under `vectorstore/member2/<selected>/`. Use `load_frozen_pipeline(Path("vectorstore/member2"))` from `eval.member2_handoff` to open the winning index. Supply a fresh `--work` path for a separate comparison or a fresh `--rebuilt` path to repeat the independent rebuild. The [Member 2 handoff](docs/Member_2_Part_A_Handoff.md) links the final E1 inventory, E2 measurements, and cited FR2 examples. The [Colab notebook](notebooks/Part_A_Member_2_Rebuild.ipynb) runs the same rebuild check.

### 3. Run Part A Evaluation Harness
```bash
python -m eval.evaluate_part_a --golden eval/golden_set_part_a.jsonl --runs 5 --output eval/results/part_a_benchmark.json
```

### Team Branching Rules
- Never push directly to `main` after initial Day 1 setup.
- Use member feature branches: `feat/m1-*`, `feat/m2-*`, `feat/m3-*`, `feat/m4-*`.
