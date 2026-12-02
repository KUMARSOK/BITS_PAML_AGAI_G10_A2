import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.schemas import GoldenQuestion, RAGTraceResult

GOLDEN_PATH = Path("eval/golden_set_part_a.jsonl")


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


def compute_retrieval_metrics(retrieved_docs: List[str], expected_doc: str, k: int = 5) -> Dict[str, float]:
    top_k = retrieved_docs[:k]
    recall = 1.0 if expected_doc in top_k else 0.0
    mrr = 1.0 / (top_k.index(expected_doc) + 1) if expected_doc in top_k else 0.0
    return {"recall_at_5": recall, "mrr": mrr}


def run_benchmark(pipeline_fn, split: str = "test", consistency_runs: int = 5) -> Dict[str, Any]:
    cases = load_and_validate_golden(split=split)
    latencies, guardrail_lats, recalls, mrrs, in_toks, out_toks, consistency = [], [], [], [], [], [], []

    for case in cases:
        answers, sources = [], []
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
                m = compute_retrieval_metrics(res.retrieved_docs, case.source_doc)
                recalls.append(m["recall_at_5"])
                mrrs.append(m["mrr"])
                in_toks.append(res.input_tokens)
                out_toks.append(res.output_tokens)

        ans_rate = sum(1 for a in answers if a == answers[0]) / consistency_runs
        src_rate = sum(1 for s in sources if s == sources[0]) / consistency_runs
        consistency.append((ans_rate + src_rate) / 2.0)

    lat_sorted = sorted(latencies)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]

    summary = {
        "split": split,
        "num_queries": len(cases),
        "recall_at_5": round(statistics.mean(recalls), 3),
        "mrr": round(statistics.mean(mrrs), 3),
        "p50_latency_sec": round(p50, 3),
        "p95_latency_sec": round(p95, 3),
        "avg_guardrail_sec": round(statistics.mean(guardrail_lats), 3),
        "avg_input_tokens": round(statistics.mean(in_toks), 1),
        "avg_output_tokens": round(statistics.mean(out_toks), 1),
        "consistency_rate": round(statistics.mean(consistency), 3),
    }
    Path("eval/results").mkdir(parents=True, exist_ok=True)
    Path(f"eval/results/benchmark_{split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-golden", action="store_true", help="Create 30-row starter golden_set_part_a.jsonl")
    parser.add_argument("--validate-golden", action="store_true", help="Validate golden_set_part_a.jsonl schema")
    args = parser.parse_args()

    if args.init_golden:
        init_golden_template()
    if args.validate_golden:
        load_and_validate_golden()
