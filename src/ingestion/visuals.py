"""OCR and optional layout detection for document regions."""

from __future__ import annotations

import io
import hashlib
import shutil
import subprocess
from pathlib import Path


class VisualExtractor:
    def __init__(self, enable_ocr: bool, language: str, yolo_weights: str | Path | None) -> None:
        self.enable_ocr = enable_ocr
        self.language = language
        self.weights = Path(yolo_weights) if yolo_weights else None
        self.model = None
        self._ocr_cache: dict[bytes, str] = {}

    def ocr(self, image: bytes) -> str:
        if not self.enable_ocr:
            return ""
        digest = hashlib.sha256(image).digest()
        if digest in self._ocr_cache:
            return self._ocr_cache[digest]
        executable = shutil.which("tesseract")
        if executable is None:
            raise RuntimeError("Tesseract is required for OCR. Install it or run with --no-ocr.")
        try:
            result = subprocess.run(
                [executable, "stdin", "stdout", "-l", self.language, "--psm", "11"],
                input=image,
                capture_output=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Tesseract took more than 60 seconds on one region.") from exc
        if result.returncode:
            raise RuntimeError(f"Tesseract failed: {result.stderr.decode(errors='replace').strip()}")
        text = result.stdout.decode("utf-8").strip()
        self._ocr_cache[digest] = text
        return text

    def detect(self, image):
        """Return visual regions in normalized coordinates using layout-trained weights."""
        if self.weights is None:
            return []
        if self.model is None:
            if not self.weights.is_file():
                raise FileNotFoundError(f"Layout YOLO weights not found: {self.weights}")
            from doclayout_yolo import YOLOv10

            self.model = YOLOv10(str(self.weights))
        results = self.model.predict(image, device="cpu", imgsz=416, conf=0.25, verbose=False)
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for coords, label, confidence in zip(
                result.boxes.xyxyn.tolist(),
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
            ):
                name = result.names[int(label)]
                if name.lower() in {"picture", "figure", "image", "diagram", "chart", "graphic"}:
                    bbox = tuple(max(0.0, min(1.0, value)) for value in coords)
                    if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                        detections.append((bbox, name, round(confidence, 4)))
        return sorted(detections, key=lambda entry: (entry[0][1], entry[0][0], entry))

    def picture_regions(self, shape):
        """Yield each rendered PowerPoint picture crop and its extraction metadata."""
        from PIL import Image, UnidentifiedImageError

        metadata = {"extraction": "embedded_image"}
        if not self.enable_ocr or shape.width < 700_000 or shape.height < 300_000:
            yield None, metadata
            return
        try:
            with Image.open(io.BytesIO(shape.image.blob)) as source:
                width, height = source.size
                displayed = source.convert("RGB").crop((
                    round(width * max(0, shape.crop_left)),
                    round(height * max(0, shape.crop_top)),
                    round(width * (1 - max(0, shape.crop_right))),
                    round(height * (1 - max(0, shape.crop_bottom))),
                ))
        except (UnidentifiedImageError, OSError, ValueError):
            yield None, {**metadata, "visual_decode_error": "unsupported or unreadable picture"}
            return
        if displayed.width == 0 or displayed.height == 0:
            yield None, {**metadata, "visual_decode_error": "Empty slide picture crop"}
            return
        if max(displayed.size) > 2000:
            displayed.thumbnail((2000, 2000))
        yield displayed, metadata


def png_bytes(image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
