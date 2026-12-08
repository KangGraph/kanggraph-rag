"""Deterministic synthetic raster and PDF fixtures for the KAN-30 spike."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path


def synthetic_image_png() -> bytes:
    """Return a 256px white raster with one unambiguous orange circle."""
    width = height = 256
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            orange = (x - 128) ** 2 + (y - 128) ** 2 <= 62**2
            rows.extend((240, 100, 20) if orange else (255, 255, 255))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def make_multimodal_pdf(path: Path) -> None:
    """Create one text/table page with a synthetic embedded raster image."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import Table, TableStyle

    canvas = Canvas(str(path), pagesize=letter)
    canvas.setTitle("KAN-30 synthetic multimodal fixture")
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(72, 720, "KAN-30 synthetic multimodal fixture")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 694, "Text marker KAN30-TEXT-ALPHA; all content is synthetic.")
    canvas.drawImage(ImageReader(io.BytesIO(synthetic_image_png())), 72, 520, 128, 128)
    canvas.drawString(216, 580, "Raster marker: one orange circle on white.")

    table = Table(
        [["Metric", "Value"], ["Synthetic sample", "17"], ["Visible circles", "1"]],
        colWidths=(170, 110),
        rowHeights=24,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    table.wrapOn(canvas, 300, 100)
    table.drawOn(canvas, 72, 420)
    canvas.showPage()
    canvas.save()
