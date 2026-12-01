"""Multimodal document ingestion and chunking (text, tables, diagram OCR/captions)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from src.schemas import DocumentChunk

try:
    import fitz  # PyMuPDF  # type: ignore
except ImportError:  # pragma: no cover
    fitz = None

try:
    from pptx import Presentation  # type: ignore
except ImportError:  # pragma: no cover
    Presentation = None


def estimate_tokens(text: str) -> int:
    """Fast whitespace/punctuation token approximation matching tiktoken scale."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def chunk_text(text: str, chunk_size_tokens: int = 512, overlap_tokens: int = 64) -> List[str]:
    """Split text into overlapping word-window chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size_tokens:
        return [" ".join(words)]
    step = max(1, chunk_size_tokens - overlap_tokens)
    chunks: List[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_tokens]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size_tokens >= len(words):
            break
    return chunks


def _format_table_rows(rows: Sequence[Sequence[str]]) -> str:
    """Format extracted table cells into Markdown table text."""
    cleaned = [[str(cell or "").strip().replace("\n", " ") for cell in row] for row in rows if any(row)]
    if not cleaned:
        return ""
    header = "| " + " | ".join(cleaned[0]) + " |"
    separator = "| " + " | ".join("---" for _ in cleaned[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in cleaned[1:]]
    return "\n".join([header, separator, *body])


class MultimodalParser:
    """Parses PDFs, PPTX decks, and text/markdown/JSONL files into DocumentChunks."""

    def __init__(
        self,
        chunk_size_tokens: int = 512,
        overlap_tokens: int = 64,
        default_topic: str = "general",
        default_sensitivity: str = "public",
    ) -> None:
        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens
        self.default_topic = default_topic
        self.default_sensitivity = default_sensitivity

    def parse_file(self, file_path: str | Path, topic: Optional[str] = None) -> List[DocumentChunk]:
        """Parse a single supported document into standardized DocumentChunk records."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Corpus file not found: {path}")

        ext = path.suffix.lower()
        doc_topic = topic or self.default_topic
        if ext == ".pdf":
            return self._parse_pdf(path, doc_topic)
        if ext in (".pptx", ".ppt"):
            return self._parse_pptx(path, doc_topic)
        if ext in (".txt", ".md"):
            return self._parse_plain_text(path, doc_topic, doc_type="report")
        if ext == ".jsonl":
            return load_chunks_jsonl(path)
        raise ValueError(f"Unsupported file extension: {ext}")

    def _make_chunks(
        self,
        *,
        doc_id: str,
        source: str,
        page: int,
        doc_type: str,
        modality: str,
        section: str,
        topic: str,
        raw_text: str,
        metadata: Optional[Dict[str, object]] = None,
    ) -> List[DocumentChunk]:
        pieces = chunk_text(raw_text, self.chunk_size_tokens, self.overlap_tokens)
        results: List[DocumentChunk] = []
        for idx, piece in enumerate(pieces):
            results.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_p{page}_{modality}_{idx}",
                    doc_id=doc_id,
                    source=source,
                    page=page,
                    doc_type=doc_type,
                    modality=modality,
                    section=section,
                    topic=topic,
                    sensitivity=self.default_sensitivity,
                    content=piece,
                    token_count=estimate_tokens(piece),
                    metadata=dict(metadata or {}),
                )
            )
        return results

    def _parse_plain_text(self, path: Path, topic: str, doc_type: str) -> List[DocumentChunk]:
        """Parse text/markdown documents, splitting markdown tables & diagram blocks if annotated."""
        raw = path.read_text(encoding="utf-8", errors="replace")
        pages = [p.strip() for p in re.split(r"\n---\s*page\s*\d*\s*---\n", raw, flags=re.I) if p.strip()]
        if not pages:
            pages = [raw.strip()] if raw.strip() else []

        chunks: List[DocumentChunk] = []
        doc_id = path.stem
        for page_num, page_text in enumerate(pages, start=1):
            table_blocks = re.findall(r"((?:\|[^\n]+\|\n?){2,})", page_text)
            remaining = page_text
            for t_idx, tbl in enumerate(table_blocks):
                remaining = remaining.replace(tbl, " ")
                chunks.extend(
                    self._make_chunks(
                        doc_id=doc_id,
                        source=path.name,
                        page=page_num,
                        doc_type=doc_type,
                        modality="table",
                        section=f"table_{t_idx + 1}",
                        topic=topic,
                        raw_text=tbl.strip(),
                    )
                )

            diagram_blocks = re.findall(r"(\[(?:DIAGRAM|IMAGE|CHART)[^\]]*\][^\n]*)", remaining, flags=re.I)
            for d_idx, diag in enumerate(diagram_blocks):
                remaining = remaining.replace(diag, " ")
                chunks.extend(
                    self._make_chunks(
                        doc_id=doc_id,
                        source=path.name,
                        page=page_num,
                        doc_type=doc_type,
                        modality="image",
                        section=f"diagram_{d_idx + 1}",
                        topic=topic,
                        raw_text=diag.strip(),
                    )
                )

            if remaining.strip():
                chunks.extend(
                    self._make_chunks(
                        doc_id=doc_id,
                        source=path.name,
                        page=page_num,
                        doc_type=doc_type,
                        modality="text",
                        section="body",
                        topic=topic,
                        raw_text=remaining.strip(),
                    )
                )
        return chunks

    def _parse_pdf(self, path: Path, topic: str) -> List[DocumentChunk]:
        if fitz is None:
            raise ImportError("PyMuPDF (pymupdf) is required to parse PDF files. Run: pip install pymupdf")
        chunks: List[DocumentChunk] = []
        doc_id = path.stem
        with fitz.open(path) as pdf:
            for page_idx, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    chunks.extend(
                        self._make_chunks(
                            doc_id=doc_id,
                            source=path.name,
                            page=page_idx,
                            doc_type="pdf",
                            modality="text",
                            section="body",
                            topic=topic,
                            raw_text=text,
                        )
                    )
                if hasattr(page, "find_tables"):
                    tables = page.find_tables()
                    for t_idx, table in enumerate(getattr(tables, "tables", [])):
                        md_table = _format_table_rows(table.extract())
                        if md_table:
                            chunks.extend(
                                self._make_chunks(
                                    doc_id=doc_id,
                                    source=path.name,
                                    page=page_idx,
                                    doc_type="pdf",
                                    modality="table",
                                    section=f"table_{t_idx + 1}",
                                    topic=topic,
                                    raw_text=md_table,
                                )
                            )
                images = page.get_images(full=True)
                for img_idx, img in enumerate(images):
                    xref = img[0]
                    caption = f"[IMAGE_REGION page={page_idx} xref={xref}] Embedded figure/diagram on {path.name} page {page_idx}."
                    chunks.extend(
                        self._make_chunks(
                            doc_id=doc_id,
                            source=path.name,
                            page=page_idx,
                            doc_type="pdf",
                            modality="image",
                            section=f"figure_{img_idx + 1}",
                            topic=topic,
                            raw_text=caption,
                            metadata={"xref": xref},
                        )
                    )
        return chunks

    def _parse_pptx(self, path: Path, topic: str) -> List[DocumentChunk]:
        if Presentation is None:
            raise ImportError("python-pptx is required to parse PPTX files. Run: pip install python-pptx")
        chunks: List[DocumentChunk] = []
        doc_id = path.stem
        prs = Presentation(str(path))
        for slide_idx, slide in enumerate(prs.slides, start=1):
            slide_texts: List[str] = []
            for shape_idx, shape in enumerate(slide.shapes):
                if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                    slide_texts.append(shape.text_frame.text.strip())
                if getattr(shape, "has_table", False):
                    rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                    md_table = _format_table_rows(rows)
                    if md_table:
                        chunks.extend(
                            self._make_chunks(
                                doc_id=doc_id,
                                source=path.name,
                                page=slide_idx,
                                doc_type="pptx",
                                modality="table",
                                section=f"slide_{slide_idx}_table_{shape_idx}",
                                topic=topic,
                                raw_text=md_table,
                            )
                        )
                if getattr(shape, "shape_type", None) == 13:  # Picture shape
                    alt_text = getattr(shape, "name", f"image_{shape_idx}")
                    chunks.extend(
                        self._make_chunks(
                            doc_id=doc_id,
                            source=path.name,
                            page=slide_idx,
                            doc_type="pptx",
                            modality="image",
                            section=f"slide_{slide_idx}_image_{shape_idx}",
                            topic=topic,
                            raw_text=f"[SLIDE_IMAGE slide={slide_idx}] {alt_text}",
                        )
                    )
            if slide_texts:
                chunks.extend(
                    self._make_chunks(
                        doc_id=doc_id,
                        source=path.name,
                        page=slide_idx,
                        doc_type="pptx",
                        modality="text",
                        section=f"slide_{slide_idx}",
                        topic=topic,
                        raw_text="\n".join(slide_texts),
                    )
                )
        return chunks

    def parse_directory(self, corpus_dir: str | Path, extensions: Optional[Sequence[str]] = None) -> List[DocumentChunk]:
        """Recursively parse all supported corpus files in a directory."""
        root = Path(corpus_dir)
        if not root.exists():
            raise FileNotFoundError(f"Corpus directory not found: {root}")
        allowed = {e.lower() for e in (extensions or (".pdf", ".pptx", ".ppt", ".txt", ".md", ".jsonl"))}
        all_chunks: List[DocumentChunk] = []
        for file_path in sorted(root.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in allowed:
                all_chunks.extend(self.parse_file(file_path))
        return all_chunks


def save_chunks_jsonl(chunks: Iterable[DocumentChunk], out_path: str | Path) -> Path:
    """Persist DocumentChunk records to JSONL."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")
    return target


def load_chunks_jsonl(path: str | Path) -> List[DocumentChunk]:
    """Load standardized DocumentChunk records from JSONL."""
    src = Path(path)
    chunks: List[DocumentChunk] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunks.append(DocumentChunk.model_validate(json.loads(line)))
    return chunks
