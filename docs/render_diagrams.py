"""Render clean HLD & LLD architecture diagrams to PNG for Part_A_Technical_Report.docx."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "images"
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _draw_box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    title: str,
    subtitle: str = "",
    fill: str = "#EEF4FB",
    outline: str = "#1B365D",
    title_color: str = "#1B365D",
    sub_color: str = "#334155",
    radius: int = 12,
    width: int = 3,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)
    x1, y1, x2, y2 = xy
    cx = (x1 + x2) // 2
    f_title = _font(FONT_BOLD, 20)
    f_sub = _font(FONT_REG, 16)
    if subtitle:
        draw.text((cx, y1 + 18), title, font=f_title, fill=title_color, anchor="ma")
        draw.multiline_text((cx, y1 + 48), subtitle, font=f_sub, fill=sub_color, anchor="ma", align="center", spacing=4)
    else:
        cy = (y1 + y2) // 2
        draw.text((cx, cy), title, font=f_title, fill=title_color, anchor="mm")


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: str = "#1B365D",
    width: int = 3,
    dashed: bool = False,
    label: str = "",
    label_offset: Tuple[int, int] = (0, -14),
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    if dashed:
        dx, dy = x2 - x1, y2 - y1
        dist = max(1, int((dx * dx + dy * dy) ** 0.5))
        step = 14
        for start in range(0, dist, step * 2):
            end = min(dist, start + step)
            sx = x1 + dx * start / dist
            sy = y1 + dy * start / dist
            ex = x1 + dx * end / dist
            ey = y1 + dy * end / dist
            draw.line((sx, sy, ex, ey), fill=color, width=width)
    else:
        draw.line((x1, y1, x2, y2), fill=color, width=width)

    import math

    angle = math.atan2(y2 - y1, x2 - x1)
    head_len = 13
    a1 = angle + math.radians(155)
    a2 = angle - math.radians(155)
    pts = [
        (x2, y2),
        (x2 + head_len * math.cos(a1), y2 + head_len * math.sin(a1)),
        (x2 + head_len * math.cos(a2), y2 + head_len * math.sin(a2)),
    ]
    draw.polygon(pts, fill=color)

    if label:
        mx = (x1 + x2) // 2 + label_offset[0]
        my = (y1 + y2) // 2 + label_offset[1]
        f_lbl = _font(FONT_BOLD, 15)
        bbox = draw.textbbox((mx, my), label, font=f_lbl, anchor="mm")
        pad = 4
        draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill="#FFFFFF")
        draw.text((mx, my), label, font=f_lbl, fill=color, anchor="mm")


def render_hld(out_path: Path) -> None:
    W, H = 1600, 760
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Header
    draw.text((W // 2, 28), "High-Level Architecture (HLD) — BITS_PAML_AGAI_G10_A2 (Part A)", font=_font(FONT_BOLD, 26), fill="#1B365D", anchor="ma")
    draw.text((W // 2, 62), "Guarded Multimodal RAG Pipeline (FR1-FR5, NFR1-NFR2) | Owner: Member 1 (Sourav)", font=_font(FONT_REG, 17), fill="#475569", anchor="ma")

    # Top row: Query -> Input Guardrail -> Cache -> Memory -> Hybrid Store -> Prompt -> Generator -> Output Guardrail -> Telemetry
    _draw_box(draw, (40, 140, 210, 240), "User Query", "Session + Filters", fill="#F8FAFC", outline="#334155")
    _draw_box(draw, (265, 130, 505, 250), "Input Guardrail", "DoS / Rate Limit\nInjection / PII / OOS", fill="#FEF2F2", outline="#B91C1C", title_color="#991B1B")
    _draw_box(draw, (565, 140, 760, 240), "Query Cache", "LRU Exact Hit\n(Bypass Gen)", fill="#FFFBEB", outline="#B45309", title_color="#92400E")
    _draw_box(draw, (820, 140, 1045, 240), "Short-Term Memory", "4-Turn Sliding\nWindow Context", fill="#EEF2FF", outline="#3730A3", title_color="#312E81")
    _draw_box(draw, (1110, 130, 1550, 250), "Hybrid Multimodal Store", "Metadata Filter + Sensitivity Block\nDense + BM25 RRF Fusion (top_k=5)", fill="#ECFDF5", outline="#047857", title_color="#065F46")

    # Guardrail Blocked branch
    _draw_box(draw, (265, 320, 505, 420), "Refusal Response", "Blocked + Violations\nGuardrail Telemetry", fill="#FFF1F2", outline="#BE123C", title_color="#9F1239")

    # Cache Hit shortcut box
    _draw_box(draw, (565, 320, 760, 420), "Cached Answer", "Zero-Gen Latency\nGroundedAnswer", fill="#FEF3C7", outline="#B45309", title_color="#92400E")

    # Bottom-left Ingestion branch feeding Hybrid Store
    _draw_box(draw, (810, 320, 1090, 430), "113 EIA Docs Corpus", "86 PDFs + 27 PPTX\nDocumentChunk JSONL", fill="#F8FAFC", outline="#475569", title_color="#1E293B")
    _draw_box(draw, (1140, 320, 1420, 430), "Multimodal Parser", "PyMuPDF + python-pptx\nTables + OCR / Diagrams", fill="#F0F9FF", outline="#0369A1", title_color="#0C4A6E")

    # Generation & Output row
    _draw_box(draw, (1110, 520, 1550, 640), "Prompt Renderer", "5 Ablation Variants (E7) + DSPy\nSelf-Improving Loop (E8, Dev)", fill="#F5F3FF", outline="#6D28D9", title_color="#5B21B6")
    _draw_box(draw, (750, 520, 1045, 640), "Grounded Generator", "OpenAI-Compatible LLM\n(Qwen2.5) / Extractive Fallback", fill="#EEF4FB", outline="#1B365D")
    _draw_box(draw, (375, 520, 685, 640), "Output Guardrail", "Min Retrieval Score Check\nCitation & Refusal Enforcement", fill="#FEF2F2", outline="#B91C1C", title_color="#991B1B")
    _draw_box(draw, (40, 520, 310, 640), "Answer + Telemetry", "Citations, P50/P95, Tokens\nConsistency & Guardrail Sec", fill="#ECFDF5", outline="#047857", title_color="#065F46")

    # Arrows
    _draw_arrow(draw, (210, 190), (265, 190))
    _draw_arrow(draw, (505, 190), (565, 190), label="Allowed", label_offset=(0, -18))
    _draw_arrow(draw, (385, 250), (385, 320), color="#BE123C", label="Blocked", label_offset=(44, 0))
    _draw_arrow(draw, (760, 190), (820, 190), label="Miss", label_offset=(0, -18))
    _draw_arrow(draw, (662, 240), (662, 320), color="#B45309", label="Hit", label_offset=(26, 0))
    _draw_arrow(draw, (1045, 190), (1110, 190))

    # Corpus -> Parser -> Hybrid Store
    _draw_arrow(draw, (1090, 375), (1140, 375), color="#0369A1")
    _draw_arrow(draw, (1280, 320), (1280, 250), color="#0369A1", label="JSONL Chunks", label_offset=(62, 0))

    # Hybrid Store -> Prompt Renderer -> Generator -> Output Guardrail -> Answer
    _draw_arrow(draw, (1490, 250), (1490, 520), label="Top-5 Hits", label_offset=(0, 0))
    _draw_arrow(draw, (1110, 580), (1045, 580))
    _draw_arrow(draw, (750, 580), (685, 580))
    _draw_arrow(draw, (375, 580), (310, 580), label="Verified", label_offset=(0, -18))

    # Footer note
    draw.text((W // 2, 715), "Constraints Enforced: FR1 (113 docs), FR2 (text/table/image citations), FR3 (P95 < 90s), FR4 (Guardrails < 6s), FR5 (Dev-only DSPy loop), NFR1 (5-run consistency), NFR2 (token budget)", font=_font(FONT_REG, 15), fill="#475569", anchor="ma")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))


def render_lld(out_path: Path) -> None:
    W, H = 1600, 950
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    draw.text((W // 2, 24), "Low-Level Request Sequence (LLD) — MultimodalRAGPipeline.run()", font=_font(FONT_BOLD, 26), fill="#1B365D", anchor="ma")
    draw.text((W // 2, 58), "End-to-End Guarded Execution & Telemetry Flow | Owner: Member 1 (Sourav)", font=_font(FONT_REG, 17), fill="#475569", anchor="ma")

    actors = [
        ("Caller / Eval", 120),
        ("RAGPipeline", 380),
        ("GuardrailEngine", 650),
        ("ShortTermMemory", 920),
        ("HybridStore", 1190),
        ("Generator", 1450),
    ]

    top_y = 110
    bot_y = 900
    for name, cx in actors:
        _draw_box(draw, (cx - 105, top_y, cx + 105, top_y + 58), name, fill="#EEF4FB", outline="#1B365D", radius=8)
        draw.line((cx, top_y + 58, cx, bot_y), fill="#94A3B8", width=2)

    steps = [
        (210, 120, 380, "1. run(question, session_id, filters)", False, "#1B365D"),
        (260, 380, 650, "2. check_input(question, client_id)", False, "#B91C1C"),
        (315, 650, 380, "3a. [If Blocked] allowed=False + violations + guardrail_sec", True, "#B91C1C"),
        (365, 380, 120, "3b. [If Blocked] return refused=True early", True, "#B91C1C"),
        (430, 380, 380, "4. LRU response cache lookup (if no prior history)", False, "#B45309"),
        (490, 380, 920, "5. format_history(session_id) [last 4 turns]", False, "#3730A3"),
        (545, 380, 1190, "6. search(sanitized_q, top_k=5, blocked_sensitivities)", False, "#047857"),
        (600, 1190, 380, "7. top-k RetrievalHits (Dense + BM25 RRF fusion)", True, "#047857"),
        (655, 380, 1450, "8. render_prompt(jinja2_ontology) + generate(hits)", False, "#1B365D"),
        (710, 1450, 380, "9. raw_answer with [source, p.page] citations", True, "#1B365D"),
        (765, 380, 650, "10. check_output(raw_answer, citations, hits)", False, "#B91C1C"),
        (815, 380, 920, "11. add_turn(user, assistant) [if allowed]", False, "#3730A3"),
        (865, 380, 120, "12. GroundedAnswer + latency + tokens + guardrail_sec", True, "#047857"),
    ]

    f_step = _font(FONT_BOLD, 16)
    for y, x1, x2, label, dashed, color in steps:
        if x1 == x2:
            # Self-call box
            draw.rounded_rectangle((x1 + 8, y - 16, x1 + 430, y + 18), radius=6, fill="#FFFBEB", outline=color, width=2)
            draw.text((x1 + 20, y + 1), label, font=f_step, fill=color, anchor="lm")
        else:
            _draw_arrow(draw, (x1, y), (x2, y), color=color, width=3, dashed=dashed, label=label, label_offset=(0, -16))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))


if __name__ == "__main__":
    render_hld(OUT_DIR / "hld_architecture.png")
    render_lld(OUT_DIR / "lld_sequence.png")
    print(f"Rendered diagrams to {OUT_DIR}")
