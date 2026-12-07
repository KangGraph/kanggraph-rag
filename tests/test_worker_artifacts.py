from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeObjectStore
from kanggraph_rag import worker_artifacts
from kanggraph_rag.types import BBox, Chunk, DocIndex
from kanggraph_rag.worker_artifacts import (
    MAX_RENDER_PIXELS,
    MAX_RENDER_SIDE,
    _render_page,
    get_chunk_crop,
    load_index_directory,
    store_page_crops,
)


def _pdf(path: Path) -> None:
    document = canvas.Canvas(str(path), pagesize=letter)
    document.drawString(72, 720, "A real synthetic PDF page")
    document.save()


def test_stores_real_bbox_crop_and_page_fallback(tmp_path):
    pdf_path = tmp_path / "source.pdf"
    _pdf(pdf_path)
    doc_id = "a" * 12
    bbox_chunk = Chunk("a" * 12 + "-p1-0", doc_id, 1, "text", "text", BBox(72, 72, 200, 150))
    page_chunk = Chunk("a" * 12 + "-p1-1", doc_id, 1, "text", "text")
    index = DocIndex(doc_id, "source.pdf", 1, [bbox_chunk, page_chunk], np.zeros((2, 2)), "fake")
    store = FakeObjectStore()
    prefix = "rag/owner/hash/fingerprint/document"

    store_page_crops(store, prefix, pdf_path, index)

    crop_key = f"{prefix}/crops/{bbox_chunk.id}.png"
    page_key = f"{prefix}/pages/1.png"
    assert store.content_types[crop_key] == "image/png"
    assert store.content_types[page_key] == "image/png"
    with Image.open(BytesIO(store.get(crop_key))) as crop:
        assert crop.size[0] < 500 and crop.size[1] < 500
    assert get_chunk_crop(store, prefix, index, bbox_chunk.id) == store.get(crop_key)
    assert get_chunk_crop(store, prefix, index, page_chunk.id) == store.get(page_key)


def test_crop_output_respects_document_pixel_budget(tmp_path, monkeypatch):
    pdf_path = tmp_path / "source.pdf"
    _pdf(pdf_path)
    chunk = Chunk("a" * 12 + "-p1-0", "a" * 12, 1, "text", "text", BBox(72, 72, 200, 150))
    index = DocIndex("a" * 12, "source.pdf", 1, [chunk], np.zeros((1, 2)), "fake")
    store = FakeObjectStore()
    monkeypatch.setattr(worker_artifacts, "MAX_DOCUMENT_CROP_PIXELS", 1)

    with pytest.raises(RuntimeError, match="document crop pixel limit"):
        store_page_crops(store, "rag/owner/hash/fingerprint/document", pdf_path, index)

    assert not store.objects


def test_render_page_caps_pixel_count():
    class Page:
        def __init__(self):
            self.scale = 0.0

        def get_width(self):
            return 1_000_000

        def get_height(self):
            return 10

        def render(self, *, scale):
            self.scale = scale
            return SimpleNamespace(to_pil=lambda: Image.new("RGB", (1, 1)))

    page = Page()
    _, size = _render_page(page)

    assert size == (1_000_000, 10)
    assert page.scale * max(size) <= MAX_RENDER_SIDE
    assert page.scale**2 * size[0] * size[1] <= MAX_RENDER_PIXELS


@pytest.mark.parametrize("width", [0, float("inf")])
def test_render_page_rejects_invalid_dimensions(width):
    class Page:
        def get_width(self):
            return width

        def get_height(self):
            return 100

    with pytest.raises(RuntimeError, match="invalid page size"):
        _render_page(Page())


def test_render_page_rejects_rendered_side_above_limit():
    class Page:
        def get_width(self):
            return 100

        def get_height(self):
            return 100

        def render(self, *, scale):
            return SimpleNamespace(to_pil=lambda: Image.new("RGB", (MAX_RENDER_SIDE + 1, 1)))

    with pytest.raises(RuntimeError, match="exceeds the render limits"):
        _render_page(Page())


def test_index_artifact_restore_rejects_traversal_keys(tmp_path):
    store = FakeObjectStore()
    prefix = "rag/owner/hash/fingerprint/document"
    store.put(f"{prefix}/index/../../escaped.json", b"unsafe", content_type="application/json")

    result = load_index_directory(store, prefix, tmp_path / "restored")

    assert result is None
    assert not (tmp_path / "escaped.json").exists()
