"""Regression tests for the Member 2 PDF and PowerPoint JSONL handoff."""

from __future__ import annotations

import importlib.util
import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.ingestion.multimodal_parser import MultimodalParser, load_chunks_jsonl, save_chunks_jsonl
from src.ingestion.parse_corpus import main


def _label_image(label):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (900, 210), "white")
    ImageDraw.Draw(image).text((32, 50), label, font=ImageFont.load_default(size=58), fill="black")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class TestJSONLExport(unittest.TestCase):
    def test_nested_sources_preserve_relative_names_and_stable_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            for location in (corpus / "one", corpus / "two"):
                location.mkdir(parents=True)
                (location / "report.md").write_text("Searchable body with page metadata.", encoding="utf-8")
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            with redirect_stdout(io.StringIO()):
                for target in (first, second):
                    main(["--corpus", str(corpus), "--output", str(target), "--no-ocr"])
            self.assertEqual(first.read_bytes(), second.read_bytes())
            chunks = load_chunks_jsonl(first)
            self.assertEqual([chunk.source for chunk in chunks], ["one/report.md", "two/report.md"])
            self.assertEqual(len({chunk.chunk_id for chunk in chunks}), 2)

    def test_failed_export_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "chunks.jsonl"
            target.write_text("previous\n")

            def failed_chunks():
                yield from ()
                raise ValueError("Document failed.")

            with self.assertRaisesRegex(ValueError, "Document failed"):
                save_chunks_jsonl(failed_chunks(), target)
            self.assertEqual(target.read_text(), "previous\n")


@unittest.skipUnless(importlib.util.find_spec("pymupdf"), "PyMuPDF unavailable")
class TestPDFIngestion(unittest.TestCase):
    def test_same_page_tables_keep_rows_and_unique_ids(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tables.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((36, 35), "Summary of annual capacity")
                for offset, label in ((100, "North depot"), (250, "West depot")):
                    for x in (35, 165, 250):
                        page.draw_line((x, offset), (x, offset + 60))
                    for y in (offset, offset + 30, offset + 60):
                        page.draw_line((35, y), (250, y))
                    for x, y, text in (
                        (45, offset + 20, "Location"), (175, offset + 20, "Capacity"),
                        (45, offset + 50, label), (175, offset + 50, "900 pallets"),
                    ):
                        page.insert_text((x, y), text)
                pdf.save(path)
            chunks = MultimodalParser(enable_ocr=False).parse_file(path)
            tables = [chunk for chunk in chunks if chunk.modality == "table"]
            self.assertEqual(len(tables), 2)
            self.assertEqual(len({chunk.chunk_id for chunk in tables}), 2)
            self.assertIn("| North depot | 900 pallets |", tables[0].content)
            body = next(chunk for chunk in chunks if chunk.modality == "text")
            self.assertIn("Summary of annual capacity", body.content)
            self.assertNotIn("North depot", body.content)

    def test_captioned_borderless_table_preserves_numeric_column_labels(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "borderless.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((40, 45), "Table C9. Regional electric power consumption")
                page.insert_text((40, 61), "(trillion Btu)")
                for x, heading in ((40, "Region"), (135, "Natural gas"), (210, "Coal"), (290, "Wind")):
                    page.insert_text((x, 83), heading)
                for row, place in enumerate(("North", "South", "East", "West", "Central")):
                    y = 103 + row * 14
                    page.insert_text((40, y), place)
                    for x, value in ((159, "215.1"), (219, "310.6"), (294, "190.4")):
                        page.insert_text((x, y), value)
                pdf.save(path)
            [table, *_] = [c for c in MultimodalParser(enable_ocr=False).parse_file(path) if c.modality == "table"]
            self.assertEqual(table.metadata["extraction"], "aligned_columns")
            self.assertIn("Regional electric power consumption (trillion Btu)", table.content)
            self.assertIn("| Region | Natural gas | Coal | Wind |", table.content)
            self.assertIn("| North | 215.1 | 310.6 | 190.4 |", table.content)

    def test_native_figure_caption_excludes_contents_entry(self):
        import pymupdf

        from src.ingestion.prepare_handoff import _captions, matching_caption

        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((40, 80), "Figure 2. Contents entry ................ 7")
            page.insert_text((42, 119), "Figure 2. Battery installations by region")
            captions = list(_captions(page))
            self.assertEqual(
                matching_caption(pymupdf.Rect(40, 125, 490, 320), captions),
                "Figure 2. Battery installations by region",
            )

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract unavailable")
    def test_detected_pdf_crop_and_scanned_page_use_real_ocr(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ocr.pdf"
            with pymupdf.open() as pdf:
                first = pdf.new_page(width=600, height=400)
                first.insert_text((36, 40), "Figure 1. Factory design document")
                first.insert_image(pymupdf.Rect(40, 96, 305, 156), stream=_label_image("Emergency bypass"))
                first.insert_image(pymupdf.Rect(325, 96, 590, 156), stream=_label_image("Control room"))
                scan = pdf.new_page(width=600, height=140)
                scan.insert_image(scan.rect, stream=_label_image("Scanned inspection procedure"))
                pdf.save(path)
            parser = MultimodalParser(yolo_weights=Path(directory) / "fixture.pt")
            prediction = [((0.05, 0.22, 0.52, 0.45), "figure", 0.9)]
            with patch.object(parser.visuals, "detect", side_effect=[prediction, []]):
                chunks = parser.parse_file(path)
            figure = next(chunk for chunk in chunks if chunk.metadata.get("extraction") == "yolo")
            self.assertEqual(figure.page, 1)
            self.assertIn("emergency bypass", figure.content.lower())
            self.assertNotIn("control room", figure.content.lower())
            self.assertTrue(figure.metadata["ocr_text_found"])
            scan_chunk = next(chunk for chunk in chunks if chunk.page == 2)
            self.assertEqual(scan_chunk.modality, "text")
            self.assertIn("scanned inspection procedure", scan_chunk.content.lower())


@unittest.skipUnless(importlib.util.find_spec("pptx"), "python-pptx unavailable")
class TestSlideIngestion(unittest.TestCase):
    def test_native_chart_table_group_and_picture_evidence(self):
        from pptx import Presentation
        from pptx.chart.data import ChartData
        from pptx.enum.chart import XL_CHART_TYPE
        from pptx.util import Inches

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layout.pptx"
            deck = Presentation()
            slide = deck.slides.add_slide(deck.slide_layouts[6])
            slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text = "Plant layout"
            table = slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
            for index, value in enumerate(("Stage", "Throughput", "Conveyor", "40 units per hour")):
                table.cell(index // 2, index % 2).text = value
            data = ChartData()
            data.categories = ["January", "February"]
            data.add_series("Solar", [12, 18])
            slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(3), Inches(4), Inches(2), data)
            group = slide.shapes.add_group_shape()
            group.shapes.add_textbox(Inches(1), Inches(5), Inches(2), Inches(1)).text = "Inlet valve"
            picture = slide.shapes.add_picture(io.BytesIO(_label_image("Safety interlock")), Inches(5), Inches(1))
            picture._element.xpath("./*/p:cNvPr")[0].set("descr", "Safety interlock diagram")
            deck.save(path)
            chunks = MultimodalParser(enable_ocr=False).parse_file(path)
            self.assertEqual({chunk.modality for chunk in chunks}, {"text", "table", "image"})
            self.assertEqual({chunk.page for chunk in chunks}, {1})
            self.assertEqual(len({chunk.chunk_id for chunk in chunks}), len(chunks))
            self.assertIn("Inlet valve", [chunk.content for chunk in chunks if chunk.modality == "image"])
            chart = next(chunk for chunk in chunks if chunk.metadata.get("extraction") == "native_chart")
            self.assertIn("Series: Solar | Category: February | Value: 18", chart.content)
            if shutil.which("tesseract"):
                with_ocr = MultimodalParser().parse_file(path)
                cropped = next(chunk for chunk in with_ocr if chunk.section.startswith("picture_"))
                self.assertTrue(cropped.metadata["ocr_text_found"])
                self.assertIn("safety interlock", cropped.content.lower())
