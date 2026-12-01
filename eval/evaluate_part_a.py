"""Part A Automated Benchmark & NFR Runner (Task A4 / FR3, FR4, NFR1, NFR2)."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List


def compute_retrieval_metrics(retrieved_docs: List[str], expected_doc: str, k: int = 5) -> Dict[str, float]:
    """Compute Recall@k and Mean Reciprocal Rank for a single query."""
    top_k = retrieved_docs[:k]
    recall_at_k = 1.0 if expected_doc in top_k else 0.0
    mrr = 1.0 / (top_k.index(expected_doc) + 1) if expected_doc in top_k else 0.0
    return {"recall_at_k": recall_at_k, "mrr": mrr}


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
    """Run Golden Set evaluation across >=5 consistency runs and capture FR3/FR4/NFR1/NFR2 telemetry."""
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
                recalls.append(m["recall_at_k"])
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part A evaluation benchmark.")
    parser.add_argument("--corpus", default="tests/fixtures/sample_corpus", help="Corpus directory to index.")
    parser.add_argument("--golden", default="eval/golden_set_part_a.jsonl", help="Golden Q&A JSONL path.")
    parser.add_argument("--runs", type=int, default=5, help="Consistency runs per query (NFR1 >= 5).")
    parser.add_argument("--output", default="eval/results/part_a_benchmark.json", help="Output JSON report path.")
    args = parser.parse_args()

    from src.ingestion.multimodal_parser import MultimodalParser
    from src.pipelines.rag_pipeline import MultimodalRAGPipeline

    pipeline = MultimodalRAGPipeline()
    chunks = MultimodalParser().parse_directory(args.corpus)
    pipeline.index_chunks(chunks)

    summary = benchmark_pipeline(pipeline, args.golden, consistency_runs=args.runs)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
