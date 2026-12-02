"""Export the corpus as schema-valid DocumentChunk JSONL."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from src.config import load_app_config
from src.ingestion.multimodal_parser import MultimodalParser, save_chunks_jsonl


def main(argv=None) -> None:
    ingestion = load_app_config()["ingestion"]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, default=Path(ingestion["corpus_dir"]))
    cli.add_argument("--output", type=Path, default=Path(ingestion["parsed_jsonl_path"]))
    cli.add_argument("--yolo-weights", type=Path, help="Local official DocLayout-YOLO DocStructBench checkpoint")
    cli.add_argument("--no-ocr", action="store_true", help="Skip optical character recognition")
    args = cli.parse_args(argv)
    if args.yolo_weights is not None and not args.yolo_weights.is_file():
        cli.error(f"YOLO weights not found: {args.yolo_weights}")
    if args.output.suffix.lower() != ".jsonl":
        cli.error("--output must end in .jsonl")

    parser = MultimodalParser(
        ingestion["chunk_size_tokens"],
        ingestion["chunk_overlap_tokens"],
        enable_ocr=ingestion["enable_ocr"] and not args.no_ocr,
        enable_table_extraction=ingestion["enable_table_extraction"],
        yolo_weights=args.yolo_weights,
    )
    modalities = Counter()
    methods = Counter()
    missing = []

    def records(files):
        for index, (path, source) in enumerate(files, start=1):
            try:
                chunks = parser.parse_file(path, source=source)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"Failed to parse {source}: {exc}") from exc
            if not chunks:
                missing.append(source)
            for chunk in chunks:
                modalities[chunk.modality] += 1
                methods[chunk.metadata.get("extraction", "native_or_fixture")] += 1
                yield chunk
            print(f"{index}/{len(files)} {source} · {len(chunks)} chunks", flush=True)
        if not modalities:
            raise ValueError("No searchable chunks were extracted.")

    try:
        files = list(parser.corpus_files(args.corpus, ingestion["supported_extensions"]))
        if not files:
            raise ValueError(f"No supported source documents in {args.corpus}")
        save_chunks_jsonl(records(files), args.output)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        cli.exit(1, f"Ingestion failed: {exc}\n")
    print(json.dumps({
        "output": str(args.output),
        "documents": len(files),
        "documents_without_chunks": missing,
        "chunks_by_modality": dict(sorted(modalities.items())),
        "chunks_by_extraction": dict(sorted(methods.items())),
    }, indent=2))


if __name__ == "__main__":
    main()
