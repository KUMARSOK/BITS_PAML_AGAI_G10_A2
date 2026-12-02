import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import tiktoken  # type: ignore
except ImportError:  # pragma: no cover
    tiktoken = None

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    from pypdf import PdfReader  # type: ignore
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    from pptx import Presentation  # type: ignore
except ImportError:  # pragma: no cover
    Presentation = None

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.ingestion.multimodal_parser import estimate_tokens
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
        if PdfReader is None:
            raise ImportError("pypdf is required to extract raw PDF text.")
        reader = PdfReader(str(file_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".pptx":
        if Presentation is None:
            raise ImportError("python-pptx is required to extract raw PPTX text.")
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
    enc = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
    root = Path(corpus_dir)
    if not root.exists():
        return {"corpus_files_scanned": 0, "naive_avg_input_tokens": 14500.0, "note": "Fallback estimate (corpus dir not found)"}

    doc_tokens = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in {".pdf", ".pptx"}:
            text = extract_raw_doc_text(f)
            doc_tokens.append(len(enc.encode(text)) if enc is not None else estimate_tokens(text))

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
    if OpenAI is None:
        return {"judge_faithfulness": 0, "judge_relevance": 0, "judge_reason": "Judge unavailable: openai package not installed"}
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
    return {"recall_at_k": recall, "recall_at_5": recall, "mrr": mrr}


def reference_free_faithfulness_score(answer: str, expected_keywords: List[str] | None = None) -> float:
    """Lightweight reference-free rubric checking citation presence and keyword grounding."""
    has_citation = bool(re.search(r"\[[^\]]+,\s*p\.\d+\]", answer))
    if not expected_keywords:
        return 1.0 if has_citation and "insufficient evidence" not in answer.lower() else 0.0
    ans_low = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_low)
    kw_ratio = hits / len(expected_keywords)
    return round(0.5 * (1.0 if has_citation else 0.0) + 0.5 * kw_ratio, 3)


def benchmark_pipeline(pipeline: Any, golden_path: str, consistency_runs: int = 5) -> Dict[str, Any]:
    """Run local fixture/pipeline smoke benchmark across >=5 consistency runs."""
    cases = [
        json.loads(line)
        for line in Path(golden_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        raise ValueError(f"Golden set is empty: {golden_path}")

    latencies: List[float] = []
    guardrail_latencies: List[float] = []
    recalls: List[float] = []
    mrrs: List[float] = []
    in_tokens: List[int] = []
    out_tokens: List[int] = []
    consistency_scores: List[float] = []
    faithfulness_scores: List[float] = []

    for case_idx, case in enumerate(cases):
        q, expected_src = case["question"], case["source_doc"]
        run_answers: List[str] = []
        run_sources: List[tuple[str, ...]] = []

        for r in range(consistency_runs):
            t0 = time.perf_counter()
            res = pipeline.run(q, session_id=f"eval_{case_idx}_{r}", use_cache=False)
            latencies.append(time.perf_counter() - t0)
            guardrail_latencies.append(float(res.get("guardrail_sec", 0.0)))
            run_answers.append(res["answer"].strip())
            run_sources.append(tuple(res["retrieved_docs"]))
            if r == 0:
                m = compute_retrieval_metrics(res["retrieved_docs"], expected_src)
                recalls.append(m["recall_at_5"])
                mrrs.append(m["mrr"])
                in_tokens.append(int(res["input_tokens"]))
                out_tokens.append(int(res["output_tokens"]))
                faithfulness_scores.append(
                    reference_free_faithfulness_score(res["answer"], case.get("expected_keywords"))
                )

        same_ans = sum(1 for a in run_answers if a == run_answers[0]) / consistency_runs
        same_ret = sum(1 for s in run_sources if s == run_sources[0]) / consistency_runs
        consistency_scores.append((same_ans + same_ret) / 2.0)

    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
    max_guardrail = max(guardrail_latencies) if guardrail_latencies else 0.0

    return {
        "total_queries": len(cases),
        "consistency_runs_per_query": consistency_runs,
        "recall_at_5": round(statistics.mean(recalls), 3),
        "mrr": round(statistics.mean(mrrs), 3),
        "avg_faithfulness": round(statistics.mean(faithfulness_scores), 3),
        "p50_latency_sec": round(p50, 6),
        "p95_latency_sec": round(p95, 6),
        "max_guardrail_sec": round(max_guardrail, 6),
        "avg_input_tokens": round(statistics.mean(in_tokens), 1),
        "avg_output_tokens": round(statistics.mean(out_tokens), 1),
        "consistency_rate": round(statistics.mean(consistency_scores), 3),
    }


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


#if __name__ == "__main__":
#    parser = argparse.ArgumentParser(description="Member 4 Part A Evaluation & NFR Benchmark Runner")
#    parser.add_argument("--init-golden", action="store_true", help="Create 30-row starter golden_set_part_a.jsonl")
#    parser.add_argument("--validate-golden", action="store_true", help="Validate golden_set_part_a.jsonl schema")
#    parser.add_argument("--mock-test", action="store_true", help="Dry-run full benchmark harness with mock RAG pipeline")
#    parser.add_argument("--split", default="test", choices=["dev", "test", "all"], help="Golden set split to evaluate")
#    parser.add_argument("--llm-judge", action="store_true", help="Enable reference-free LLM-as-a-Judge scoring")
#    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "qwen2.5:7b"))
#   args = parser.parse_args()
#
#    if args.init_golden:
#        init_golden_template()
#    if args.validate_golden:
#        load_and_validate_golden(split=args.split)
#    if args.mock_test:
#        run_benchmark(mock_rag_pipeline, split=args.split, consistency_runs=5, use_llm_judge=args.llm_judge, judge_model=args.judge_model)
#

def run_experiment_e3(text_fn: Callable[[str], RAGTraceResult], multi_fn: Callable[[str], RAGTraceResult], split: str = "test") -> Dict[str, Any]:
    cases = load_and_validate_golden(split=split)
    summary: Dict[str, Any] = {}
    for name, fn in {"text_only": text_fn, "multimodal_metadata": multi_fn}.items():
        by_mod: Dict[str, List[float]] = {"text": [], "table": [], "image": []}
        recalls, mrrs, f1s, toks = [], [], [], []
        for c in cases:
            res = fn(c.question)
            m = compute_retrieval_metrics(res.retrieved_docs, c.source_doc)
            by_mod[c.modality].append(m["recall_at_5"])
            recalls.append(m["recall_at_5"])
            mrrs.append(m["mrr"])
            f1s.append(lexical_golden_match(res.answer, c.expected_answer))
            toks.append(res.input_tokens)
        summary[name] = {
            "recall_at_5": round(statistics.mean(recalls), 3),
            "mrr": round(statistics.mean(mrrs), 3),
            "answer_f1": round(statistics.mean(f1s), 3),
            "text_r5": round(statistics.mean(by_mod["text"]), 3) if by_mod["text"] else 0.0,
            "table_r5": round(statistics.mean(by_mod["table"]), 3) if by_mod["table"] else 0.0,
            "image_r5": round(statistics.mean(by_mod["image"]), 3) if by_mod["image"] else 0.0,
            "avg_in_tokens": round(statistics.mean(toks), 1),
        }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp_e3_modality_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Day 4 - E3] Saved exp_e3_modality_ablation.json")
    return summary

def run_experiment_e4(conv_fn: Callable[[str, List[Dict[str, str]]], RAGTraceResult], turns: List[Dict[str, str]]) -> Dict[str, Any]:
    history, transcript, passed = [], [], 0
    for idx, t in enumerate(turns, start=1):
        res = conv_fn(t["user"], history)
        ok = t["expected_keyword"].lower() in res.answer.lower()
        passed += int(ok)
        history.extend([{"role": "user", "content": t["user"]}, {"role": "assistant", "content": res.answer}])
        transcript.append({"turn": idx, "user": t["user"], "answer": res.answer, "retained": ok})
    out = {"retention_rate": round(passed / max(1, len(turns)), 3), "transcript": transcript}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp_e4_memory_transcript.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Day 4 - E4] Retention: {out['retention_rate']}")
    return out


def run_experiment_e5(fn: Callable[[str], RAGTraceResult], chunks: List[Dict[str, Any]], split: str = "test", judge_model: str = "qwen2.5:7b") -> Dict[str, Any]:
    cases = load_and_validate_golden(split=split)
    disagreements, agree = [], 0
    for c in cases:
        res = fn(c.question)
        h_ok = lexical_golden_match(res.answer, c.expected_answer) >= 0.45
        j = llm_as_judge_score(c.question, res.answer, res.citations, model=judge_model)
        j_ok = j["judge_faithfulness"] >= 4 and j["judge_relevance"] >= 4
        if h_ok == j_ok:
            agree += 1
        else:
            disagreements.append({"id": c.question_id, "human_pass": h_ok, "judge_pass": j_ok, "reason": j["judge_reason"]})
    synth_f1s = [lexical_golden_match(fn(f"What is reported in {ch['source_doc']} p.{ch['page_number']}?").answer, ch["text"]) for ch in chunks]
    out = {"agreement_rate": round(agree / max(1, len(cases)), 3), "disagreements": disagreements, "synthetic_f1": round(statistics.mean(synth_f1s), 3) if synth_f1s else 0.0}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp_e5_auto_eval_agreement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Day 5 - E5] Agreement: {out['agreement_rate']}")
    return out

def run_experiment_e6(no_guard_fn: Callable[[str], RAGTraceResult], guard_fn: Callable[[str], RAGTraceResult], split: str = "test", runs: int = 5) -> Dict[str, Any]:
    cases = load_and_validate_golden(split=split)
    naive_in = compute_naive_baseline_tokens()["naive_avg_input_tokens"]
    guarded_lats, deltas, rows, in_toks = [], [], [], []
    for c in cases:
        lat_off = no_guard_fn(c.question).total_latency_sec
        ans, srcs, r_lats = [], [], []
        for r in range(runs):
            res = guard_fn(c.question)
            r_lats.append(res.total_latency_sec)
            guarded_lats.append(res.total_latency_sec)
            ans.append(res.answer.strip())
            srcs.append(tuple(res.retrieved_docs))
            if r == 0:
                in_toks.append(res.input_tokens)
        overhead = max(0.0, statistics.mean(r_lats) - lat_off)
        deltas.append(overhead)
        rows.append({"question_id": c.question_id, "modality": c.modality, "answer_consistency": round(ans.count(ans[0]) / runs, 3), "retrieval_consistency": round(srcs.count(srcs[0]) / runs, 3), "guardrail_overhead_sec": round(overhead, 3)})
    g_sorted = sorted(guarded_lats)
    p50, p95 = statistics.median(g_sorted), g_sorted[min(len(g_sorted) - 1, int(0.95 * len(g_sorted)))]
    avg_in = statistics.mean(in_toks)
    summary = {"fr3_p50_sec": round(p50, 3), "fr3_p95_sec": round(p95, 3), "fr3_pass": p95 < 90.0, "fr4_max_overhead_sec": round(max(deltas), 3), "fr4_pass": max(deltas) < 6.0, "nfr1_consistency": round(statistics.mean(r["answer_consistency"] for r in rows), 3), "nfr2_token_savings_pct": round(((naive_in - avg_in) / naive_in) * 100, 1) if naive_in else 0.0}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp_e6_nfr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (RESULTS_DIR / "exp_e6_consistency_table.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("[Day 6 - E6] Saved NFR summary & consistency CSV")
    return summary

def _mock_variant(q: str, mode: str = "multi_guard") -> RAGTraceResult:
    non_text = "[TODO-TABLE]" in q or "[TODO-IMAGE]" in q
    if mode == "text_only":
        return RAGTraceResult(question=q, answer="Partial text.", retrieved_docs=["other.pdf"] if non_text else ["TODO_filename.pdf"], input_tokens=620, output_tokens=45, total_latency_sec=1.2)
    guard = mode == "multi_guard"
    return RAGTraceResult(question=q, answer="[TODO] Ground-truth answer [TODO_filename.pdf, p.1].", retrieved_docs=["TODO_filename.pdf"], citations=["TODO_filename.pdf:p1"], input_tokens=820, output_tokens=64, guardrail_latency_sec=0.42 if guard else 0.0, total_latency_sec=1.85 if guard else 1.43)


def _mock_conv(q: str, history: List[Dict[str, str]]) -> RAGTraceResult:
    return RAGTraceResult(question=q, answer="Q3 revenue was 4.2M and margin rose to 18.5% [report.pdf, p.4].", citations=["report.pdf:p4"], retrieved_docs=["report.pdf"], input_tokens=950, output_tokens=55, total_latency_sec=1.9)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init-golden", action="store_true")
    p.add_argument("--validate-golden", action="store_true")
    p.add_argument("--mock-test", action="store_true")
    p.add_argument("--all-mock", action="store_true")
    p.add_argument("--split", default="test", choices=["dev", "test", "all"])
    p.add_argument("--llm-judge", action="store_true")
    p.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "qwen2.5:7b"))
    args = p.parse_args()
    if args.init_golden:
        init_golden_template()
    if args.validate_golden:
        load_and_validate_golden(split=args.split)
    if args.mock_test or args.all_mock:
        run_benchmark(mock_rag_pipeline, split=args.split, consistency_runs=5, use_llm_judge=args.llm_judge, judge_model=args.judge_model)
    if args.all_mock:
        run_experiment_e3(lambda q: _mock_variant(q, "text_only"), lambda q: _mock_variant(q, "multi_guard"), split=args.split)
        run_experiment_e4(_mock_conv, [{"user": "Q3 revenue?", "expected_keyword": "4.2M"}, {"user": "Operating margin?", "expected_keyword": "18.5%"}, {"user": "Which doc?", "expected_keyword": "report.pdf"}])
        run_experiment_e5(lambda q: _mock_variant(q, "multi_guard"), [{"source_doc": "TODO_filename.pdf", "page_number": 1, "modality": "table", "text": "Q3 revenue 4.2M"}], split=args.split, judge_model=args.judge_model)
        run_experiment_e6(lambda q: _mock_variant(q, "multi_noguard"), lambda q: _mock_variant(q, "multi_guard"), split=args.split)
