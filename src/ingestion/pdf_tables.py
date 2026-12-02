"""Extract ruled grids and consistently aligned numeric tables from PDF words."""

from __future__ import annotations

import re
from collections import Counter
from statistics import median

import pymupdf

TABLE_CAPTION = re.compile(r"^table\s+[a-z]{0,4}\s*\d[\w.:-]*\s+", re.I)
NUMERIC_CELL = re.compile(r"^[−+–-]?(?:\(?\d[\d,.]*\)?%?|\([a-z*]+\)|[-–—]+|NA|W)$", re.I)
DOT_LEADER = re.compile(r"\.{3,}")


def _baselines(words):
    """Group text by its vertical baseline, then read each row left to right."""
    rows = []
    for word in sorted(words, key=lambda item: (item[3], item[0])):
        if not rows or word[3] - rows[-1][0][3] > 1.5:
            rows.append([])
        rows[-1].append(word)
    return [sorted(row, key=lambda item: item[0]) for row in rows]


def _position(word):
    return round(word[2] / 2) * 2


def _numeric_words(row):
    return [word for word in row if NUMERIC_CELL.fullmatch(word[4])]


def _column_anchors(candidates):
    counts = Counter(_position(word) for row in candidates for word in _numeric_words(row))
    positions = []
    for x in sorted(counts):
        if not positions or x - positions[-1][-1] > 2:
            positions.append([])
        positions[-1].append(x)
    anchors = []
    for nearby in positions:
        count = sum(counts[x] for x in nearby)
        if count >= max(3, len(candidates) * 0.45):
            anchors.append(sum(x * counts[x] for x in nearby) / count)
    return anchors


def _headers(lines, left, anchors):
    header = [[] for _ in range(len(anchors) + 1)]
    years = []
    used = []
    for row in lines:
        visible = [word for word in row if left - 8 <= word[0] and word[2] <= anchors[-1] + 4]
        tokens = [word[4] for word in visible]
        text = " ".join(tokens)
        if not tokens or "|" in tokens or any(len(word) > 30 for word in tokens) or len(tokens) > len(header) * 2:
            continue
        if row[0][0] < left - 10 and row[-1][2] < (left + anchors[-1]) / 2:
            continue
        if len(visible) <= 2 and visible[-1][2] < anchors[0] - 8:
            continue
        if re.fullmatch(r"(?:\d{4}\s*){2,}(?:Year)?", text):
            years = re.findall(r"\d{4}", text)
            used.extend(visible)
            continue
        if all(re.fullmatch(r"[a-z]", token) for token in tokens):
            continue
        phrases = []
        for word in visible:
            if DOT_LEADER.fullmatch(word[4]):
                continue
            if not phrases or word[0] - phrases[-1][-1][2] > 4:
                phrases.append([])
            phrases[-1].append(word)
        for phrase in phrases:
            right = phrase[-1][2]
            center = (phrase[0][0] + right) / 2
            # Numeric table cells are right-aligned, but headings can span either side of that edge.
            offset = min(10, (anchors[1] - anchors[0]) / 3)
            slot = 0 if center < (left + anchors[0] - offset) / 2 else (
                1 + min(range(len(anchors)), key=lambda index: abs(anchors[index] - offset - center))
            )
            header[slot].extend(word[4] for word in phrase)
            used.extend(phrase)
    headings = [re.sub(r"\b(\w+)(?: \1)+\b", r"\1", " ".join(parts), flags=re.I) for parts in header]
    starts = [
        index for index in range(1, len(headings) - 3)
        if headings[index:index + 4] == ["Q1", "Q2", "Q3", "Q4"]
    ]
    if years and len(years) == len(starts):
        for year, start in zip(years, starts):
            headings[start:start + 4] = [f"{year} {quarter}" for quarter in headings[start:start + 4]]
    return headings, used


def _aligned_table(lines):
    candidates = [row for row in lines if len(_numeric_words(row)) >= 3]
    if len(candidates) < 4:
        return None
    anchors = _column_anchors(candidates)
    if len(anchors) < 3 or min(b - a for a, b in zip(anchors, anchors[1:])) < 8:
        return None
    label_words = [row[0][0] for row in candidates]
    left = median(label_words)
    if any(anchors[0] - row[0][0] <= 23 and abs(row[0][2] - anchors[0]) <= 2 for row in candidates):
        # Year or another numeric row key can align at the left edge.
        anchors = anchors[1:]
    if len(anchors) < 2 or anchors[0] - left < 20:
        return None

    body = []
    for index, row in enumerate(lines):
        cells = [[] for _ in range(len(anchors) + 1)]
        used = []
        for word in row:
            if word[2] < left - 8 or DOT_LEADER.fullmatch(word[4]):
                continue
            if word[2] < anchors[0] - 3:
                cells[0].append(word[4])
                used.append(word)
                continue
            slot = min(range(len(anchors)), key=lambda n: abs(anchors[n] - word[2]))
            if abs(anchors[slot] - word[2]) <= 3 and not cells[slot + 1]:
                cells[slot + 1].append(word[4])
                used.append(word)
        if cells[0] and sum(bool(cell) for cell in cells[1:]) >= max(2, len(anchors) * 0.7):
            body.append((index, [" ".join(cell) for cell in cells], used))
    if len(body) < 4:
        return None

    first_row = body[0][0]
    header_floor = lines[first_row][0][3] - 60
    headings, header_words = _headers([row for row in lines[:first_row] if row[0][3] >= header_floor], left, anchors)
    if not any(headings[1:]):
        return None
    headings[0] = headings[0] or "Row"
    for index in range(1, len(headings)):
        headings[index] = headings[index] or f"Column {index}"
    used = [*header_words, *(word for _, _, row in body for word in row)]
    rect = pymupdf.Rect(min(w[0] for w in used), min(w[1] for w in used),
                        max(w[2] for w in used), max(w[3] for w in used))
    return rect, [headings, *(cells for _, cells, _ in body)]


def _captioned_tables(words):
    lines = _baselines(words)
    captions = []
    for index, row in enumerate(lines):
        # Drop single-letter marginal decoration outside the actual title.
        text = " ".join(word[4] for word in row)
        text = re.sub(r"^[A-Z]\s+(?=table\b)", "", text, flags=re.I)
        if TABLE_CAPTION.match(text) and not DOT_LEADER.search(text):
            captions.append((index, text))
    tables = []
    for position, (index, caption) in enumerate(captions):
        end = captions[position + 1][0] if position + 1 < len(captions) else len(lines)
        rows = lines[index + 1:end]
        if rows:
            for offset, row in enumerate(rows[:3]):
                text = " ".join(word[4] for word in row)
                if row[0][3] - lines[index][0][3] <= 18 and re.match(r"^(?:\(|\d{4}\s+through\b)", text, re.I):
                    caption = f"{caption.rstrip(',')} {text}"
                    rows = rows[offset + 1:]
                    break
        table = _aligned_table(rows)
        if table:
            rect, rows = table
            tables.append((rect, rows, caption, "aligned_columns"))
    return tables, captions


def pdf_tables(page, words, drawings):
    """Use word alignment for dense captioned tables and line geometry for smaller grids."""
    tables, captions = _captioned_tables(words)
    if tables or len(words) > 320:
        return tables
    grid = [
        drawing for drawing in drawings
        if len(drawing["items"]) <= 60 and all(item[0] in {"l", "re"} for item in drawing["items"])
    ]
    if not 2 <= len(grid) <= 250:
        return tables
    options = {"strategy": "lines_strict", "paths": grid, "use_layout": False}
    try:
        finder = page.find_tables(**options)
    except TypeError as exc:
        if "use_layout" not in str(exc):
            raise
        options.pop("use_layout")
        finder = page.find_tables(**options)
    for table in finder.tables:
        rows = table.extract()
        filled = [row for row in rows if sum(bool(cell and cell.strip()) for cell in row) >= 2]
        if table.col_count >= 2 and len(filled) >= 2:
            rect = pymupdf.Rect(table.bbox)
            lines = _baselines(words)
            caption = next((caption for index, caption in reversed(captions)
                            if 0 <= rect.y0 - lines[index][0][3] <= 50), "")
            tables.append((rect, rows, caption, "ruled_grid"))
    return tables
