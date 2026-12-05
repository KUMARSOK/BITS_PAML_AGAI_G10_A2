"""Attach source captions and row-level evidence to the Day 2 chunk export."""

from __future__ import annotations

import re
from itertools import groupby
from pathlib import Path

from src.ingestion.multimodal_parser import chunk_text, estimate_tokens

FIGURE_TITLE = re.compile(r"^Figure\s+\d+[a-z]?\.(?:\s|$)", re.I)
TABLE_TARGETS = {
    ("aeo_modeling/aeo2026_ccats_assumptions.pdf", 8),
    ("seds_2024/sum_co2_tot.pdf", 1),
}


def _captions(page):
    """Yield numbered native-text figure captions with page-space coordinates."""
    import pymupdf

    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"]).strip()
            if FIGURE_TITLE.match(text) and "....." not in text:
                yield pymupdf.Rect(line["bbox"]), text


def matching_caption(rect, captions):
    """Use the closest caption touching or directly above/below a figure."""
    choices = []
    for box, caption in captions:
        if box.x1 < rect.x0 - 50 or box.x0 > rect.x1 + 50:
            continue
        if box.y1 <= rect.y0:
            gap = rect.y0 - box.y1
        elif box.y0 >= rect.y1:
            gap = box.y0 - rect.y1
        else:
            gap = min(abs(rect.y0 - box.y0), abs(rect.y1 - box.y1))
        if gap <= 45:
            choices.append((gap, box.y0, caption))
    return min(choices)[-1] if choices else ""


def _row_records(chunk, seen):
    """Add column-labeled records for every row of the two error-analysis tables."""
    from src.schemas import DocumentChunk

    markdown = [line for line in chunk.content.splitlines() if line.startswith("|")]
    if len(markdown) < 3:
        return
    headers = [cell.strip() for cell in markdown[0].strip("|").split("|")]
    duplicates = {label for label in headers if headers.count(label) > 1}
    for row_number, row in enumerate(markdown[2:], start=1):
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        if len(cells) != len(headers) or not cells[0] or tuple(cells) in seen:
            continue
        seen.add(tuple(cells))
        fields = [
            f"{label if label not in duplicates else f'{label} (column {index})'}: {value}"
            for index, (label, value) in enumerate(zip(headers[1:], cells[1:]), start=2)
            if label and value
        ]
        if not fields:
            continue
        caption = chunk.metadata.get("caption") or chunk.content.splitlines()[0]
        content = f"{caption}\n{headers[0]}: {cells[0]}\n" + "\n".join(fields)
        yield DocumentChunk.model_validate({
            **chunk.model_dump(),
            "chunk_id": f"{chunk.chunk_id}_row_{row_number}",
            "content": content,
            "token_count": estimate_tokens(content),
            "metadata": {
                **chunk.metadata, "extraction": "labeled_table_row",
                "parent_chunk_id": chunk.chunk_id, "row_label": cells[0],
            },
        })


def prepare_chunks(chunks, raw_dir: Path):
    """Preserve the Day 2 export and emit a separate set of retrieval-ready records."""
    import pymupdf

    for source, records in groupby(chunks, key=lambda chunk: chunk.source):
        records = list(records)
        visual_pages = {
            chunk.page for chunk in records
            if chunk.doc_type == "pdf" and chunk.modality == "image" and chunk.metadata.get("bbox")
        }
        captions = {}
        if visual_pages:
            with pymupdf.open(raw_dir / source) as document:
                for page_number in sorted(visual_pages):
                    page = document[page_number - 1]
                    if page.rotation:
                        page.set_rotation(0)
                    captions[page_number] = list(_captions(page))
        seen_rows = set()
        for chunk in records:
            if chunk.page in captions and chunk.modality == "image" and chunk.metadata.get("bbox"):
                caption = matching_caption(pymupdf.Rect(chunk.metadata["bbox"]), captions[chunk.page])
                if caption:
                    text = chunk.content if chunk.content.startswith(caption) else f"{caption}\n{chunk.content}"
                    for index, content in enumerate(chunk_text(text)):
                        yield chunk.model_copy(update={
                            "chunk_id": chunk.chunk_id if not index else f"{chunk.chunk_id}_caption_{index}",
                            "content": content,
                            "token_count": estimate_tokens(content),
                            "metadata": {**chunk.metadata, "caption": caption},
                        })
                    continue
            yield chunk
            if chunk.modality == "table" and (source, chunk.page) in TABLE_TARGETS:
                yield from _row_records(chunk, seen_rows)
