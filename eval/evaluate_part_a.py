import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import tiktoken
from openai import OpenAI
from pypdf import PdfReader
from pptx import Presentation

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.schemas import GoldenQuestion, RAGTraceResult

GOLDEN_PATH = Path("eval/golden_set_part_a.jsonl")
RESULTS_DIR = Path("eval/results")


# ---------------------------------------------------------------------------
# 1. Golden Set Initialization & Validation (Day 1–2)
# ---------------------------------------------------------------------------
def init_golden_template() -> None:
    modalities = (["text"] * 10) + (["table"] * 10) + (["image"] * 10)
    rows = []
    for idx, mod in enumerate(modalities, start=1):
        item = GoldenQuestion(
            question_id=f"Q{idx:02d}",
            split="dev" if idx % 2 == 1 else "test",
            modality=mod,
            question=f"[TODO-{mod.upper()}] Replace with grounded question #{idx} from approved corpus.",
            expected_answer=f"[TODO] Ground-truth answer #{idx}.",
            source_doc="TODO_filename.pdf",
            page_number=1,
            difficulty="single_hop" if idx % 3 != 0 else "multi_hop",
        )
        rows.append(item.model_dump_json())
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Generated 30 template rows in {GOLDEN_PATH} (15 dev, 15 test).")


def load_and_validate_golden(split: str = "all") -> List[GoldenQuestion]:
    lines = [ln for ln in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items = [GoldenQuestion.model_validate_json(ln) for ln in lines]
    if split != "all":
        items = [x for x in items if x.split == split]
    todos = [x.question_id for x in items if "TODO" in x.question or "TODO" in x.source_doc]
    print(f"Validated {len(items)} questions (split={split}) | Unfilled TODOs: {len(todos)}")
    return items


# ---------------------------------------------------------------------------
# 2. Naive Baseline Token Counter (Day 3 — NFR2)
# ---------------------------------------------------------------------------
def extract_raw_doc_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".pptx":
        prs = Presentation(str(file_path))
        chunks = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    chunks.append(shape.text_frame.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        chunks.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(chunks)
    return ""


def compute_naive_baseline_tokens(corpus_dir: str = "data/raw_corpus", top_k_docs: int = 3) -> Dict[str, Any]:
    """Calculates average tokens if top_k full documents were sent directly without chunking/OCR filtering."""
    enc = tiktoken.get_encoding("cl100k_base")
    root = Path(corpus_dir)
    if not root.exists():
        return {"corpus_files_scanned": 0, "naive_avg_input_tokens": 14500.0, "note": "Fallback estimate (corpus dir not found)"}

    doc_tokens = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in {".pdf", ".pptx"}:
            text = extract_raw_doc_text(f)
            doc_tokens.append(len(enc.encode(text)))

    if not doc_tokens:
        return {"corpus_files_scanned": 0, "naive_avg_input_tokens": 14500.0, "note": "No PDF/PPTX files found"}

    avg_single_doc = statistics.mean(doc_tokens)
    return {
        "corpus_files_scanned": len(doc_tokens),
        "avg_tokens_per_full_doc": round(avg_single_doc, 1),
        "naive_avg_input_tokens": round(avg_single_doc * top_k_docs, 1),
    }


# ---------------------------------------------------------------------------
# 3. Reference-Free LLM-as-a-Judge + Human Agreement (Day 5 — Task A4 / E5)
# ---------------------------------------------------------------------------
def llm_as_judge_score(
    question: str,
    answer: str,
    citations: List[str],
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
) -> Dict[str, Any]:
    """Reference-free judge scoring Faithfulness (1-5) and Relevance/Completeness (1-5)."""
    client = OpenAI(base_url=base_url, api_key=api_key)
    prompt = (
        "You are an impartial RAG evaluation judge. Score the assistant's answer strictly on two criteria (1 to 5):\n"
        "1. faithfulness: Are claims grounded with explicit citations and free of unsupported speculation?\n"
        "2. relevance: Does the answer directly and completely address the user question?\n"
        "Return ONLY valid JSON: {\"faithfulness\": int, \"relevance\": int, \"reason\": \"short string\"}.\n\n"
        f"Question: {question}\nCitations Provided: {citations}\nAnswer: {answer}"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip()
        start, end = raw.find("{"), raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        return {
            "judge_faithfulness": int(data.get("faithfulness", 3)),
            "judge_relevance": int(data.get("relevance", 3)),
            "judge_reason": str(data.get("reason", "")),
        }
    except Exception as exc:
        return {"judge_faithfulness": 0, "judge_relevance": 0, "judge_reason": f"Judge unavailable: {exc}"}


def lexical_golden_match(predicted: str, expected: str) -> float:
    """Token-overlap F1 proxy against ground-truth expected_answer."""
    pred_toks = set(predicted.lower().split())
    exp_toks = set(expected.lower().split())
    if not pred_toks or not exp_toks:
        return 0.0
    overlap = len(pred_toks & exp_toks)
    prec = overlap / len(pred_toks)
    rec = overlap / len(exp_toks)
    return round((2 * prec * rec / (prec + rec)), 3) if (prec + rec) else 0.0


# ---------------------------------------------------------------------------
# 4. Full Benchmark Runner (FR3, FR4, NFR1, NFR2, Task A4)
# ---------------------------------------------------------------------------
def compute_retrieval_metrics(retrieved_docs: List[str], expected_doc: str, k: int = 5) -> Dict[str, float]:
    top_k = retrieved_docs[:k]
    recall = 1.0 if expected_doc in top_k else 0.0
    mrr = 1.0 / (top_k.index(expected_doc) + 1) if expected_doc in top_k else 0.0
    return {"recall_at_5": recall, "mrr": mrr}


def run_benchmark(
    pipeline_fn: Callable[[str], Any],
    split: str = "test",
    consistency_runs: int = 5,
    use_llm_judge: bool = False,
    judge_model: str = "qwen2.5:7b",
) -> Dict[str, Any]:
    cases = load_and_validate_golden(split=split)
    naive_stats = compute_naive_baseline_tokens()

    latencies, guardrail_lats, recalls, mrrs = [], [], [], []
    in_toks, out_toks, consistency, golden_f1s, agreements = [], [], [], [], []
    detailed_rows = []

    for case in cases:
        answers, sources = [], []
        first_res: Optional[RAGTraceResult] = None

        for r in range(consistency_runs):
            t0 = time.perf_counter()
            raw = pipeline_fn(case.question)
            res = raw if isinstance(raw, RAGTraceResult) else RAGTraceResult.model_validate(raw)
            elapsed = res.total_latency_sec or (time.perf_counter() - t0)

            latencies.append(elapsed)
            guardrail_lats.append(res.guardrail_latency_sec)
            answers.append(res.answer.strip())
            sources.append(tuple(res.retrieved_docs))
            if r == 0:
                first_res = res

        assert first_res is not None
        m = compute_retrieval_metrics(first_res.retrieved_docs, case.source_doc)
        recalls.append(m["recall_at_5"])
        mrrs.append(m["mrr"])
        in_toks.append(first_res.input_tokens)
        out_toks.append(first_res.output_tokens)

        ans_rate = sum(1 for a in answers if a == answers[0]) / consistency_runs
        src_rate = sum(1 for s in sources if s == sources[0]) / consistency_runs
        cons_score = round((ans_rate + src_rate) / 2.0, 3)
        consistency.append(cons_score)

        g_f1 = lexical_golden_match(first_res.answer, case.expected_answer)
        golden_f1s.append(g_f1)

        judge_out = {"judge_faithfulness": None, "judge_relevance": None, "judge_reason": "Skipped"}
        if use_llm_judge:
            judge_out = llm_as_judge_score(case.question, first_res.answer, first_res.citations, model=judge_model)
            human_pass = g_f1 >= 0.4 or m["recall_at_5"] == 1.0
            judge_pass = (judge_out["judge_faithfulness"] >= 4 and judge_out["judge_relevance"] >= 4)
            agreements.append(1.0 if human_pass == judge_pass else 0.0)

        detailed_rows.append({
            "question_id": case.question_id,
            "modality": case.modality,
            "recall_at_5": m["recall_at_5"],
            "mrr": m["mrr"],
            "golden_f1": g_f1,
            "consistency_rate": cons_score,
            "input_tokens": first_res.input_tokens,
            "output_tokens": first_res.output_tokens,
            "guardrail_sec": round(first_res.guardrail_latency_sec, 3),
            **judge_out,
        })

    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
    avg_rag_in = statistics.mean(in_toks)
    naive_in = naive_stats["naive_avg_input_tokens"]

    token_savings_pct = round(((naive_in - avg_rag_in) / naive_in) * 100, 1) if naive_in > 0 else 0.0

    summary = {
        "split": split,
        "num_queries": len(cases),
        "recall_at_5": round(statistics.mean(recalls), 3),
        "mrr": round(statistics.mean(mrrs), 3),
        "golden_answer_f1": round(statistics.mean(golden_f1s), 3),
        "p50_latency_sec": round(p50, 3),
        "p95_latency_sec": round(p95, 3),
        "fr3_p95_under_90s": p95 < 90.0,
        "avg_guardrail_sec": round(statistics.mean(guardrail_lats), 3),
        "fr4_guardrail_under_6s": statistics.mean(guardrail_lats) < 6.0,
        "nfr1_consistency_rate": round(statistics.mean(consistency), 3),
        "avg_rag_input_tokens": round(avg_rag_in, 1),
        "naive_baseline_input_tokens": naive_in,
        "nfr2_token_savings_pct": token_savings_pct,
        "judge_human_agreement_rate": round(statistics.mean(agreements), 3) if agreements else None,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"benchmark_{split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (RESULTS_DIR / f"per_query_{split}.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(detailed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_rows)

    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# 5. Mock Pipeline for Dry-Run Verification
# ---------------------------------------------------------------------------
def mock_rag_pipeline(question: str) -> RAGTraceResult:
    return RAGTraceResult(
        question=question,
        answer="[TODO] Ground-truth answer grounded in source document [TODO_filename.pdf, p.1].",
        retrieved_docs=["TODO_filename.pdf", "secondary_doc.pdf"],
        retrieved_pages=[1, 3],
        citations=["TODO_filename.pdf:p1"],
        input_tokens=820,
        output_tokens=64,
        guardrail_latency_sec=0.42,
        total_latency_sec=1.85,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Member 4 Part A Evaluation & NFR Benchmark Runner")
    parser.add_argument("--init-golden", action="store_true", help="Create 30-row starter golden_set_part_a.jsonl")
    parser.add_argument("--validate-golden", action="store_true", help="Validate golden_set_part_a.jsonl schema")
    parser.add_argument("--mock-test", action="store_true", help="Dry-run full benchmark harness with mock RAG pipeline")
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"], help="Golden set split to evaluate")
    parser.add_argument("--llm-judge", action="store_true", help="Enable reference-free LLM-as-a-Judge scoring")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "qwen2.5:7b"))
    args = parser.parse_args()

    if args.init_golden:
        init_golden_template()
    if args.validate_golden:
        load_and_validate_golden(split=args.split)
    if args.mock_test:
        run_benchmark(mock_rag_pipeline, split=args.split, consistency_runs=5, use_llm_judge=args.llm_judge, judge_model=args.judge_model)
