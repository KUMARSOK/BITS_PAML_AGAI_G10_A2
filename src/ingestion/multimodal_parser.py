"""PDF, PowerPoint, and fixture ingestion into standardized multimodal chunks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Iterable, Sequence

from src.ingestion.visuals import VisualExtractor, png_bytes
from src.schemas import DocumentChunk

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF versions before the pymupdf module alias
    try:
        import fitz
    except ImportError:  # pragma: no cover
        fitz = None

try:
    from pptx import Presentation
except ImportError:  # pragma: no cover
    Presentation = None


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
CAPTION_PATTERN = re.compile(r"^(?:fig\.?|figure|diagram|chart)\s*\d", re.I)
DOCUMENT_EXTENSIONS = (".pdf", ".pptx", ".ppt")
SUPPORTED_EXTENSIONS = (*DOCUMENT_EXTENSIONS, ".txt", ".md", ".jsonl")


def estimate_tokens(text: str) -> int:
    """Count word and punctuation tokens as a deterministic approximation."""
    return len(TOKEN_PATTERN.findall(text))


def chunk_text(text: str, chunk_size_tokens: int = 512, overlap_tokens: int = 64) -> list[str]:
    """Split by estimated token offsets while preserving whitespace inside each window."""
    if chunk_size_tokens <= 0 or not 0 <= overlap_tokens < chunk_size_tokens:
        raise ValueError("Chunk size must be positive and overlap must be smaller than the chunk size.")
    matches = list(TOKEN_PATTERN.finditer(text))
    chunks = []
    for start in range(0, len(matches), chunk_size_tokens - overlap_tokens):
        end = min(start + chunk_size_tokens, len(matches))
        chunks.append(text[matches[start].start():matches[end - 1].end()])
        if end == len(matches):
            break
    return chunks


def _format_table_rows(rows: Sequence[Sequence[str | None]]) -> str:
    cleaned = [
        [" ".join(str(cell if cell is not None else "").split()).replace("|", r"\|") for cell in row]
        for row in rows if any(cell is not None and str(cell).strip() for cell in row)
    ]
    if not cleaned:
        return ""
    separator = ["---"] * len(cleaned[0])
    return "\n".join("| " + " | ".join(row) + " |" for row in [cleaned[0], separator, *cleaned[1:]])


def _chunk_table(text: str, size: int, overlap: int, caption: str = "") -> list[str]:
    combined = f"{caption}\n{text}" if caption else text
    if estimate_tokens(combined) <= size:
        return [combined]
    header, separator, *rows = text.splitlines()
    prefix = "\n".join(filter(None, (caption, header, separator)))
    row_budget = size - estimate_tokens(prefix)
    if not rows or row_budget <= overlap:
        return chunk_text(combined, size, overlap)

    windows = []
    pending = []
    pending_tokens = 0
    for row in rows:
        row_tokens = estimate_tokens(row)
        if pending and pending_tokens + row_tokens > row_budget:
            windows.append("\n".join([prefix, *pending]))
            pending = []
            pending_tokens = 0
        if row_tokens > row_budget:
            windows.extend(f"{prefix}\n{piece}" for piece in chunk_text(row, row_budget, overlap))
        else:
            pending.append(row)
            pending_tokens += row_tokens
    if pending:
        windows.append("\n".join([prefix, *pending]))
    return windows


@dataclass
class Region:
    page: int
    modality: str
    section: str
    content: str
    metadata: dict = field(default_factory=dict)


class MultimodalParser:
    def __init__(
        self,
        chunk_size_tokens: int = 512,
        overlap_tokens: int = 64,
        default_topic: str = "general",
        default_sensitivity: str = "public",
        *,
        enable_ocr: bool = True,
        enable_table_extraction: bool = True,
        ocr_language: str = "eng",
        yolo_weights: str | Path | None = None,
    ) -> None:
        if chunk_size_tokens <= 0 or not 0 <= overlap_tokens < chunk_size_tokens:
            raise ValueError("Chunk size must be positive and overlap must be smaller than the chunk size.")
        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens
        self.default_topic = default_topic
        self.default_sensitivity = default_sensitivity
        self.enable_table_extraction = enable_table_extraction
        self.visuals = VisualExtractor(enable_ocr, ocr_language, yolo_weights)

    def parse_file(
        self, file_path: str | Path, topic: str | None = None, *, source: str | None = None
    ) -> list[DocumentChunk]:
        """Parse a document into cited text, table, and image chunks."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        ext = path.suffix.lower()
        if ext == ".jsonl":
            return load_chunks_jsonl(path)
        if ext == ".pdf":
            regions = self._extract_pdf(path)
        elif ext == ".pptx":
            regions = self._extract_pptx(path)
        elif ext == ".ppt":
            executable = shutil.which("libreoffice") or shutil.which("soffice")
            if executable is None:
                raise RuntimeError("LibreOffice is required to convert legacy .ppt files to .pptx.")
            with TemporaryDirectory(prefix="part-a-ppt-") as directory:
                output = Path(directory)
                result = subprocess.run(
                    [executable, f"-env:UserInstallation={(output / 'profile').as_uri()}",
                     "--headless", "--convert-to", "pptx", "--outdir", directory, str(path.resolve())],
                    capture_output=True, text=True, timeout=120, check=False,
                )
                converted = output / f"{path.stem}.pptx"
                if result.returncode or not converted.is_file():
                    raise RuntimeError(f"PowerPoint conversion failed for {path}: {result.stderr or result.stdout}")
                regions = self._extract_pptx(converted)
        elif ext in {".txt", ".md"}:
            regions = self._extract_plain_text(path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
        citation_source = source or path.name
        doc_type = {"pdf": "pdf", "ppt": "pptx", "pptx": "pptx"}.get(ext[1:], "report")
        chunks = []
        for region in regions:
            if not region.content.strip():
                continue
            if region.modality == "table":
                pieces = _chunk_table(region.content, self.chunk_size_tokens, self.overlap_tokens,
                                      str(region.metadata.get("caption", "")))
            else:
                pieces = chunk_text(region.content, self.chunk_size_tokens, self.overlap_tokens)
            for index, content in enumerate(pieces):
                chunks.append(DocumentChunk(
                    chunk_id=f"{citation_source}_p{region.page}_{region.modality}_{region.section}_{index}",
                    doc_id=citation_source,
                    source=citation_source,
                    page=region.page,
                    doc_type=doc_type,
                    modality=region.modality,
                    section=region.section,
                    topic=topic or self.default_topic,
                    sensitivity=self.default_sensitivity,
                    content=content,
                    token_count=estimate_tokens(content),
                    metadata=region.metadata.copy(),
                ))
        return chunks

    def _extract_plain_text(self, path: Path) -> list[Region]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        pages = re.split(r"\n---\s*page\s*\d*\s*---\n", raw, flags=re.I)
        regions = []
        for page, text in enumerate(pages, start=1):
            if self.enable_table_extraction:
                tables = re.findall(r"((?:^\|[^\n]+\|[ \t]*\n?){2,})", text, flags=re.M)
                for index, table in enumerate(tables, start=1):
                    text = text.replace(table, "\n", 1)
                    regions.append(Region(page, "table", f"table_{index}", table.strip()))
            diagrams = re.findall(r"(\[(?:DIAGRAM|IMAGE|CHART)[^\]]*\][^\n]*)", text, flags=re.I)
            for index, diagram in enumerate(diagrams, start=1):
                text = text.replace(diagram, "\n", 1)
                regions.append(Region(page, "image", f"diagram_{index}", diagram))
            if text.strip():
                regions.append(Region(page, "text", "body", text.strip()))
        return regions

    def _pdf_figures(self, page, drawings, embedded, table_boxes, use_layout):
        def is_visual(rect):
            return (
                rect.width >= 85 and rect.height >= 48
                # and 0.015 <= rect.get_area() / page.rect.get_area() < 0.85
                and 0.015 <= (rect.width * rect.height) / max(1.0, page.rect.width * page.rect.height) < 0.85
                # and not any((rect & table).get_area() >= 0.5 * rect.get_area() for table in table_boxes)
                and not any(abs(rect & table) >= 0.5 * abs(rect) for table in table_boxes)
            )

        graphics = [
            item for item in drawings
            if item["rect"].width >= 12 and item["rect"].height >= 12
            #and item["rect"].get_area() < page.rect.get_area() * 0.85
            and abs(item["rect"]) < abs(page.rect) * 0.85
        ]
        raster = [(rect, {"extraction": "embedded_image"}) for rect in embedded if is_visual(rect)]
        vector = []
        if 3 <= len(graphics) <= 125:
            vector = [(rect, {"extraction": "vector_graphics"}) for rect in page.cluster_drawings(drawings=graphics)
                      if is_visual(rect) and sum(rect.intersects(item["rect"]) for item in graphics) >= 3]
        candidates = []
        if self.visuals.weights and use_layout:
            from PIL import Image

            pixmap = page.get_pixmap(dpi=85, annots=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            for (x0, y0, x1, y1), label, confidence in self.visuals.detect(image):
                rect = fitz.Rect(x0 * page.rect.width, y0 * page.rect.height,
                                 x1 * page.rect.width, y1 * page.rect.height)
                if is_visual(rect):
                    candidates.append((rect, {"extraction": "yolo", "layout_label": label,
                                              "detection_confidence": confidence}))

        accepted = []
        for rect, metadata in [*candidates, *raster, *vector]:
            # if not any((rect & other).get_area() >= 0.65 * min(rect.get_area(), other.get_area())
            #           for other, _ in accepted):
            if not any(abs(rect & other) >= 0.65 * min(abs(rect), abs(other))
                        for other, _ in accepted):
                accepted.append((rect, metadata))
        return sorted(accepted, key=lambda item: (item[0].y0, item[0].x0))

    def _extract_pdf(self, path: Path) -> list[Region]:
        if fitz is None:
            raise ImportError("PyMuPDF is required for PDF ingestion.")
        from src.ingestion.pdf_tables import pdf_tables

        regions = []
        with fitz.open(path) as pdf:
            for number, page in enumerate(pdf, start=1):
                if page.rotation:
                    page.set_rotation(0)
                drawings = page.get_drawings()
                words = page.get_text("words", sort=True)
                table_boxes = []
                if self.enable_table_extraction:
                    for index, (rect, rows, caption, method) in enumerate(pdf_tables(page, words, drawings), start=1):
                        table_boxes.append(rect)
                        regions.append(Region(number, "table", f"table_{index}", _format_table_rows(rows), {
                            "bbox": list(rect), "bbox_unit": "pdf_points", "caption": caption, "extraction": method,
                        }))

                embedded = [fitz.Rect(item["bbox"]) & page.rect for item in page.get_image_info()]
                excluded = list(table_boxes)
                use_layout = False
                if self.visuals.weights:
                    lines = (" ".join(word[4] for word in line)
                             for _, line in groupby(words, key=lambda word: (word[5], word[6])))
                    use_layout = (not words and bool(embedded)) or any(
                        CAPTION_PATTERN.match(line) and "....." not in line for line in lines
                    )
                figures = self._pdf_figures(page, drawings, embedded, table_boxes, use_layout)
                for index, (rect, metadata) in enumerate(figures, 1):
                    native = page.get_textbox(rect).strip()
                    # has_raster = any((image & rect).get_area() > 0.35 * rect.get_area() for image in embedded)
                    has_raster = any(((image & rect).width * (image & rect).height) > 0.35 * (rect.width * rect.height) for image in embedded)
                    ocr = ""
                    if self.visuals.enable_ocr and (has_raster or estimate_tokens(native) < 8):
                        crop = page.get_pixmap(dpi=170, clip=rect, annots=False).tobytes("png")
                        ocr = self.visuals.ocr(crop)
                    margin = fitz.Rect(rect.x0 - 10, rect.y1, rect.x1 + 10, rect.y1 + 35) & page.rect
                    caption = next((line.strip() for line in page.get_textbox(margin).splitlines()
                                    if CAPTION_PATTERN.match(line.strip())), "")
                    content = "\n".join(dict.fromkeys(filter(None, (native, ocr, caption))))
                    if content:
                        excluded.append(rect)
                        regions.append(Region(number, "image", f"figure_{index}", content, {
                            **metadata, "bbox": list(rect), "bbox_unit": "pdf_points",
                            "ocr_text_found": bool(ocr),
                        }))

                body_words = [
                    word for word in words
                    if not any(fitz.Point((word[0] + word[2]) / 2, (word[1] + word[3]) / 2) in rect
                               for rect in excluded)
                ]
                text = "\n".join(" ".join(word[4] for word in line)
                                 for _, line in groupby(body_words, key=lambda word: (word[5], word[6])))
                metadata = {"extraction": "native_text"}
                if not words and embedded and self.visuals.enable_ocr:
                    text = self.visuals.ocr(page.get_pixmap(dpi=180, annots=False).tobytes("png"))
                    metadata = {"extraction": "page_ocr"}
                if text.strip():
                    regions.append(Region(number, "text", "body", text, metadata))
        return regions

    def _extract_pptx(self, path: Path) -> list[Region]:
        if Presentation is None:
            raise ImportError("python-pptx is required to parse PowerPoint. Run: pip install python-pptx")
        from pptx.enum.shapes import MSO_SHAPE_TYPE

        from src.ingestion.pptx_charts import chart_evidence

        prs = Presentation(str(path))
        regions = []
        for number, slide in enumerate(prs.slides, start=1):
            def visit(shapes, prefix="", in_group=False):
                body = []
                for index, shape in enumerate(shapes, start=1):
                    key = f"{prefix}{index}"
                    shape_type = shape.shape_type
                    props = shape._element.xpath("./*/p:cNvPr")
                    labels = [props[0].get(name, "").strip() for name in ("title", "descr")] if props else []
                    alt_text = "\n".join(dict.fromkeys(filter(None, labels)))
                    position = {} if in_group else {
                        "bbox": [shape.left, shape.top, shape.left + shape.width, shape.top + shape.height],
                        "bbox_unit": "slide_emu",
                    }
                    if shape_type == MSO_SHAPE_TYPE.GROUP:
                        labels = visit(shape.shapes, prefix=f"{key}_", in_group=True)
                        content = "\n".join(dict.fromkeys(filter(None, [alt_text, *labels])))
                        regions.append(Region(number, "image", f"group_{key}", content, {
                            **position, "extraction": "grouped_shapes", "shape_id": shape.shape_id,
                        }))
                    elif shape_type in {MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.LINKED_PICTURE}:
                        images = [] if shape_type == MSO_SHAPE_TYPE.LINKED_PICTURE else self.visuals.picture_regions(shape)
                        for crop_number, (image, metadata) in enumerate(images, start=1):
                            ocr = self.visuals.ocr(png_bytes(image)) if image is not None and self.visuals.enable_ocr else ""
                            content = "\n".join(dict.fromkeys(filter(None, (alt_text, ocr))))
                            regions.append(Region(number, "image", f"picture_{key}_{crop_number}", content, {
                                **position, **metadata, "shape_id": shape.shape_id, "ocr_text_found": bool(ocr),
                            }))
                        if shape_type == MSO_SHAPE_TYPE.LINKED_PICTURE:
                            regions.append(Region(number, "image", f"picture_{key}", alt_text, {
                                **position, "extraction": "linked_image_alt_text", "shape_id": shape.shape_id,
                            }))
                    elif shape.has_chart:
                        content = "\n".join(filter(None, (alt_text, chart_evidence(shape.chart))))
                        regions.append(Region(number, "image", f"chart_{key}", content, {
                            **position, "extraction": "native_chart", "shape_id": shape.shape_id,
                        }))
                    elif self.enable_table_extraction and shape.has_table:
                        content = _format_table_rows([[cell.text for cell in row.cells] for row in shape.table.rows])
                        regions.append(Region(number, "table", f"table_{key}", content, {
                            **position, "shape_id": shape.shape_id, "extraction": "native_table",
                        }))
                    elif shape.has_text_frame and shape.text.strip():
                        body.append(shape.text.strip())
                return body

            body = visit(slide.shapes)
            if body:
                regions.append(Region(number, "text", "body", "\n".join(body), {"extraction": "native_text"}))
        return regions

    def corpus_files(self, corpus_dir: str | Path, extensions: Sequence[str] | None = None):
        root = Path(corpus_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {root}")
        allowed = {extension.lower() for extension in (SUPPORTED_EXTENSIONS if extensions is None else extensions)}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in allowed:
                yield path, path.relative_to(root).as_posix()

    def parse_directory(
        self, corpus_dir: str | Path, extensions: Sequence[str] | None = None
    ) -> list[DocumentChunk]:
        return [
            chunk
            for path, source in self.corpus_files(corpus_dir, extensions)
            for chunk in self.parse_file(path, source=source)
        ]


def save_chunks_jsonl(chunks: Iterable[DocumentChunk], out_path: str | Path) -> Path:
    """Persist DocumentChunk records to JSONL."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
            temporary_path = Path(stream.name)
            for chunk in chunks:
                stream.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")
        temporary_path.replace(target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return target


def load_chunks_jsonl(path: str | Path) -> list[DocumentChunk]:
    """Load standardized DocumentChunk records from JSONL."""
    with Path(path).open(encoding="utf-8") as fh:
        return [DocumentChunk.model_validate(json.loads(line)) for line in fh if line.strip()]
