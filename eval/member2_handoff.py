"""Compare two full-corpus embeddings and rebuild the Member 2 Chroma handoff."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import chromadb

from src.config import load_app_config
from src.ingestion.multimodal_parser import load_chunks_jsonl, save_chunks_jsonl
from src.ingestion.corpus_embeddings import CONFIGURATIONS, CorpusEncoder, digest
from src.ingestion.prepare_handoff import prepare_chunks
from src.pipelines.rag_pipeline import MultimodalRAGPipeline
from src.retrieval.hybrid_store import HybridMultimodalStore
from src.schemas import GoldenQuestion

GOLDEN = Path("eval/golden_set_part_a.jsonl")
PAGE_OVERRIDES = Path("eval/member2_evidence_pages.json")
INVENTORY = Path("eval/results/exp_e1_corpus_inventory.csv")
RESULTS = Path("eval/results")
COLLECTION = "g10_member2_eia"


def _json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _inventory():
    with INVENTORY.open(newline="", encoding="utf-8") as stream:
        return {row["source"]: row for row in csv.DictReader(stream)}


def _cases():
    inventory = _inventory()
    overrides = json.loads(PAGE_OVERRIDES.read_text(encoding="utf-8"))
    with GOLDEN.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            case = GoldenQuestion.model_validate_json(line)
            details = overrides.get(case.question_id)
            pages = details["evidence_pages"] if details else [case.page_number]
            row = inventory[case.source_doc]
            limit = int(row["pdf_pages"]) + int(row["pptx_slides"])
            if (details and details["original_page"] != case.page_number) or not all(1 <= page <= limit for page in pages):
                raise ValueError(f"Evidence pages must be reviewed for {case.question_id}")
            yield case, pages


def _embedding_texts(chunks):
    return [f"{chunk.source} {chunk.section} {chunk.topic} {chunk.modality} {chunk.content}" for chunk in chunks]


def _build(path: Path, chunks, vectors, encoder, cfg=None):
    if path.exists():
        raise FileExistsError(f"Choose a fresh index directory: {path}")
    client = chromadb.PersistentClient(path=str(path))
    client.get_or_create_collection(
        name=COLLECTION, configuration={"hnsw": {"space": "cosine", "num_threads": 1, "ef_search": 100}},
    )
    store = _store(client, lambda _: vectors, cfg)
    store.index_chunks(chunks)
    store.embed_fn = encoder.queries
    return store


def _store(client, encoder, cfg=None):
    cfg = cfg or load_app_config()["retrieval"]
    return HybridMultimodalStore(
        dense_weight=cfg["dense_weight"], bm25_weight=cfg["bm25_weight"],
        rrf_k=cfg["rrf_k"], candidate_pool_k=cfg["candidate_pool_k"],
        chroma_client=client, collection_name=COLLECTION, embed_fn=encoder,
        enable_cache=False, exact_dense=True,
    )


def _open(path: Path, encoder, cfg=None):
    if not (path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"Frozen Chroma database is missing: {path}")
    store = _store(chromadb.PersistentClient(path=str(path)), encoder, cfg)
    count = store.load_from_chroma()
    if not count:
        raise ValueError(f"No chunks in frozen index: {path}")
    return store


def load_frozen_pipeline(work: Path, results: Path = RESULTS) -> MultimodalRAGPipeline:
    """Open the winning Chroma collection with its fitted query encoder and settings."""
    report = json.loads((results / "exp_e2_preprocessing.json").read_text(encoding="utf-8"))
    name = report["selected"]
    path = work / name
    encoder = CorpusEncoder.load(name, path / "encoder.joblib")
    cfg = load_app_config()
    cfg["retrieval"].update(report["retrieval"])
    return MultimodalRAGPipeline(cfg, store=_open(path, encoder.queries, cfg["retrieval"]), use_live_llm=False)


def _measure(store, cases, key):
    k = load_app_config()["retrieval"]["top_k"]
    rows = []
    for case, pages in cases:
        hits = [hit.chunk for hit in store.search(case.question, top_k=k)]
        matching_pages = {
            hit.page for hit in hits if hit.source == case.source_doc and hit.modality == case.modality
        }
        ranks = [
            index for index, hit in enumerate(hits, 1)
            if hit.source == case.source_doc and hit.modality == case.modality and hit.page in pages
        ]
        source_rank = next((index for index, hit in enumerate(hits, 1) if hit.source == case.source_doc), 0)
        rows.append({
            "configuration": key, "question_id": case.question_id, "modality": case.modality, "top_k": k,
            "source_hit": int(bool(source_rank)), "source_rr": 1 / source_rank if source_rank else 0,
            "gold_page_hit": int(case.page_number in matching_pages),
            "evidence_hit": int(bool(ranks)), "evidence_rr": 1 / ranks[0] if ranks else 0,
            "evidence_page_coverage": len(matching_pages.intersection(pages)) / len(pages),
        })
    return rows


def _signature(store, cases, k):
    return {
        case.question_id: [hit.chunk.chunk_id for hit in store.search(case.question, top_k=k)]
        for case, _ in cases
    }


def _corpus_stats(chunks):
    inventory = _inventory()
    source_counts = Counter(chunk.source for chunk in chunks)
    if source_counts.keys() != inventory.keys() or len(inventory) < 100:
        raise ValueError("Prepared corpus must match the complete E1 inventory.")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("Prepared corpus contains duplicate chunk IDs.")
    page_limits = {source: int(row["pdf_pages"]) + int(row["pptx_slides"]) for source, row in inventory.items()}
    if any(chunk.page > page_limits[chunk.source] for chunk in chunks):
        raise ValueError("Prepared corpus contains a citation outside the source.")
    regions = {
        (chunk.source, chunk.page, chunk.section, chunk.modality) for chunk in chunks
    }
    return {
        "documents": len(inventory),
        "pdf_pages": sum(int(row["pdf_pages"]) for row in inventory.values()),
        "pptx_slides": sum(int(row["pptx_slides"]) for row in inventory.values()),
        "files_by_format": dict(Counter(row["format"] for row in inventory.values())),
        "chunks_by_modality": dict(Counter(chunk.modality for chunk in chunks)),
        "regions_by_modality": dict(Counter(record[-1] for record in regions)),
        "labeled_table_rows": sum(chunk.metadata.get("extraction") == "labeled_table_row" for chunk in chunks),
        "image_chunks_with_native_caption": sum(
            chunk.modality == "image" and bool(chunk.metadata.get("caption")) for chunk in chunks
        ),
    }


def _parsed_inventory(chunks):
    counts = Counter((chunk.source, chunk.modality) for chunk in chunks)
    regions = Counter(
        (source, modality)
        for source, _, _, modality in {(c.source, c.page, c.section, c.modality) for c in chunks}
    )
    for source, row in _inventory().items():
        yield {
            **{key: row[key] for key in ("source", "title", "format", "pdf_pages", "pptx_slides", "sha256", "source_url")},
            **{f"{modality}_chunks": counts[source, modality] for modality in ("text", "table", "image")},
            "table_regions": regions[source, "table"],
            "image_regions": regions[source, "image"],
        }


def _examples(pipeline, chosen):
    selected = {
        "text": ("Q01", "capture, transport, and storage", "CCATS models capture, transport, and storage of energy-related CO₂ across the United States."),
        "table": ("Q18", "Motor gasoline: 25,782", "Alabama's 2024 emissions were 22,850 from coal, 41,799 from natural gas, and 25,782 from motor gasoline, in thousand metric tons."),
        "image": ("Q28", "Large-scale battery storage installations by region", "Figure 2 plots the number of large-scale battery storage installations by region in 2019."),
    }
    examples = []
    for modality, (question_id, marker, answer) in selected.items():
        case, pages = next(pair for pair in _cases() if pair[0].question_id == question_id)
        filters = {"modality": modality, "source": case.source_doc, "page": pages}
        if modality == "table":
            filters["row_label"] = "Alabama"
        result = pipeline.run(case.question, filters=filters, session_id=question_id, use_cache=False)
        hits = pipeline.store.search(case.question, filters=filters, top_k=pipeline.top_k)
        hit = next((hit.chunk for hit in hits if marker.casefold() in hit.chunk.content.casefold()), None)
        if hit is None:
            raise RuntimeError(f"Worked example {question_id} did not retrieve the checked evidence.")
        citation = next((cite for cite in result["citations"] if cite["chunk_id"] == hit.chunk_id), None)
        if citation is None:
            raise RuntimeError(f"Worked example {question_id} did not return the checked citation.")
        excerpt = " ".join(hit.content.split())[:680]
        examples.append({
            "configuration": chosen, "modality": modality, "question": case.question, "worked_answer": answer,
            "pipeline_answer": result["answer"],
            "filters": filters, "citation": citation, "retrieved_evidence": excerpt,
        })
    return examples


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "compare", "verify"))
    parser.add_argument("--work", type=Path, default=Path("vectorstore/member2"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw_corpus"))
    parser.add_argument("--baseline", type=Path, default=Path("data/processed_chunks.jsonl"))
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--rebuilt", type=Path, help="Fresh output directory for the independent rebuild")
    parser.add_argument("--reuse", action="store_true", help="Rescore candidate databases for the same prepared corpus")
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    prepared_path = args.work / "chunks.jsonl"
    if args.action == "prepare":
        for source, row in _inventory().items():
            if digest(args.raw / source) != row["sha256"]:
                raise ValueError(f"Raw corpus differs from the approved inventory: {source}")
        prepared = sorted(
            prepare_chunks(load_chunks_jsonl(args.baseline), args.raw), key=lambda chunk: chunk.chunk_id,
        )
        stats = _corpus_stats(prepared)
        save_chunks_jsonl(prepared, prepared_path)
        _json(args.results / "exp_e1_parsed_corpus.json", {
            **stats, "baseline_sha256": digest(args.baseline), "prepared_sha256": digest(prepared_path),
            "inventory_sha256": digest(INVENTORY),
        })
        _csv(args.results / "exp_e1_parsed_inventory.csv", list(_parsed_inventory(prepared)))
        return
    report = args.results / "exp_e2_preprocessing.json"
    cases = list(_cases())
    chunks = load_chunks_jsonl(prepared_path)
    stats = _corpus_stats(chunks)
    if args.action == "verify":
        record = json.loads(report.read_text(encoding="utf-8"))
        name = record["selected"]
        for path, key in ((prepared_path, "prepared_sha256"), (GOLDEN, "golden_sha256"),
                          (PAGE_OVERRIDES, "evidence_pages_sha256")):
            if digest(path) != record[key]:
                raise ValueError(f"Comparison input changed: {path}. Run the comparison on the new inputs.")
        profile = record["retrieval"]
        k = profile["top_k"]
        pipeline = load_frozen_pipeline(args.work, args.results)
        original_size = pipeline.store.size
        first = _signature(pipeline.store, cases, k)
        examples = _examples(pipeline, name)
        del pipeline
        independent = CorpusEncoder(name)
        vectors = independent.fit(_embedding_texts(chunks))
        rebuilt = _build(args.rebuilt or args.work / f"{name}_rebuilt", chunks, vectors, independent, profile)
        second = _signature(rebuilt, cases, k)
        if original_size != rebuilt.size or first != second:
            changed = [question for question in first if first[question] != second[question]]
            raise RuntimeError(f"Rebuild differed for: {changed}")
        _json(args.results / "member2_rebuild.json", {
            "configuration": name, "chunks": rebuilt.size, "questions": len(first),
            "matching_ordered_top_k": len(first), "top_k": k,
            "prepared_sha256": digest(prepared_path),
            "ranking_sha256": hashlib.sha256(json.dumps(first, sort_keys=True).encode()).hexdigest(),
        })
        _json(args.results / "member2_fr2_examples.json", examples)
        return

    dev = [(case, pages) for case, pages in cases if case.split == "dev"]
    if not dev:
        raise ValueError("The comparison requires grounded development questions.")
    results = []
    per_case = []
    prepared_sha = digest(prepared_path)
    if args.reuse:
        previous = json.loads(report.read_text(encoding="utf-8"))
        if previous["prepared_sha256"] != prepared_sha or previous["embeddings"] != CONFIGURATIONS:
            raise ValueError("Stored candidates were fitted on a different corpus or configuration.")
    for name, spec in CONFIGURATIONS.items():
        path = args.work / name
        if args.reuse:
            encoder = CorpusEncoder.load(name, path / "encoder.joblib")
            store = _open(path, encoder.queries)
            if store.size != len(chunks):
                raise ValueError(f"Incomplete index: {path}")
        else:
            encoder = CorpusEncoder(name)
            print(f"Fitting {name} on {len(chunks)} chunks", flush=True)
            store = _build(path, chunks, encoder.fit(_embedding_texts(chunks)), encoder)
            encoder.save(path / "encoder.joblib")
        rows = _measure(store, dev, name)
        per_case.extend(rows)
        metrics = {
            field: sum(row[field] for row in rows) / len(rows)
            for field in ("source_hit", "source_rr", "gold_page_hit", "evidence_hit", "evidence_rr", "evidence_page_coverage")
        }
        results.append({
            "configuration": name, "embedding_dimensions": spec["dimensions"], "documents": stats["documents"],
            "chunks": len(chunks), "dev_questions": len(rows), "top_k": rows[0]["top_k"],
            **metrics,
        })
        del store, encoder
    best = max(results, key=lambda row: (row["evidence_hit"], row["evidence_rr"], row["source_rr"]))
    _csv(args.results / "exp_e2_embedding_comparison.csv", results)
    _csv(args.results / "exp_e2_per_question.csv", per_case)
    _json(report, {
        "selected": best["configuration"], "collection": COLLECTION, "selection_split": "dev",
        "dense_search": "exact cosine over persisted Chroma vectors",
        "selection_order": ["evidence_hit", "evidence_rr", "source_rr"],
        "prepared_sha256": prepared_sha, "golden_sha256": digest(GOLDEN),
        "evidence_pages_sha256": digest(PAGE_OVERRIDES), "embeddings": CONFIGURATIONS,
        "chunking": {"estimated_token_limit": 512, "overlap": 64},
        "retrieval": {key: load_app_config()["retrieval"][key] for key in (
            "top_k", "candidate_pool_k", "dense_weight", "bm25_weight", "rrf_k",
        )},
        "dependencies": {name: version(name) for name in ("chromadb", "scikit-learn", "joblib", "numpy", "rank-bm25", "PyMuPDF")},
    })
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
