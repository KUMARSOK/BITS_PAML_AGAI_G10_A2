"""Recover the labels and cached values stored with a native PowerPoint chart."""

from __future__ import annotations

from lxml.etree import QName, XPath


CHART_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
POINTS = XPath(".//c:pt", namespaces={"c": CHART_NS})
VALUES = XPath("./c:v/text()", namespaces={"c": CHART_NS})
AXES = XPath(".//c:valAx/c:title | .//c:catAx/c:title", namespaces={"c": CHART_NS})
AXIS_LABELS = XPath(".//a:t/text()", namespaces={"a": DRAWING_NS})
SERIES = XPath(".//c:ser", namespaces={"c": CHART_NS})
SERIES_NAME = XPath("./c:tx//c:v/text()", namespaces={"c": CHART_NS})


def _point_values(element) -> dict[int, str]:
    values: dict[int, str] = {}
    for point in POINTS(element):
        children = VALUES(point)
        if not children:
            continue
        index = int(point.get("idx"))
        value = children[0].strip()
        if value and value != "#N/A":
            values[index] = f"{values[index]} / {value}" if index in values else value
    return values


def chart_evidence(chart) -> str:
    """Represent chart series as labeled records while preserving cached values."""
    lines = []
    if chart.has_title and chart.chart_title.has_text_frame:
        title = chart.chart_title.text_frame.text.strip()
        if title:
            lines.append(title)
    for element in AXES(chart._chartSpace):
        label = " ".join(AXIS_LABELS(element)).strip()
        if label and label not in lines:
            lines.append(f"Axis: {label}")

    for index, series in enumerate(SERIES(chart._chartSpace), start=1):
        source_name = " ".join(SERIES_NAME(series)).strip()
        name = source_name or str(index)
        columns = {}
        for column in series:
            label = {"cat": "Category", "val": "Value", "xVal": "X", "yVal": "Y", "bubbleSize": "Size"}.get(
                QName(column).localname
            )
            if label:
                values = _point_values(column)
                if values:
                    columns[label] = values
        point_ids = sorted({point for values in columns.values() for point in values})
        if not point_ids and source_name:
            lines.append(f"Series: {name}")
        for point in point_ids:
            fields = [f"{label}: {values[point]}" for label, values in columns.items() if point in values]
            if any(label in columns and point in columns[label] for label in ("Value", "Y")):
                lines.append(" | ".join([f"Series: {name}", *fields]))
    return "\n".join(lines)
