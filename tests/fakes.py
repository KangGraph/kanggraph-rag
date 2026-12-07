"""Fakes shared by the tests: no network, no model downloads."""

import re
import zlib
from types import SimpleNamespace

import numpy as np

from kanggraph_rag.llm import LLMResponse
from kanggraph_rag.object_storage import ObjectNotFound, ObjectTooLarge

PAGE_W, PAGE_H = 612.0, 792.0


class FakeBBox:
    """Bottom-left origin like Docling: ``t`` is above ``b`` (t > b)."""

    def __init__(self, left, top, right, bottom):
        self.l, self.t, self.r, self.b = left, top, right, bottom

    def to_top_left_origin(self, page_height):
        return SimpleNamespace(l=self.l, t=page_height - self.t, r=self.r, b=page_height - self.b)


def item(label, text, pages=(1,), bbox=(72, 700, 200, 680), prov=True, markdown=None):
    provenance = [SimpleNamespace(page_no=p, bbox=FakeBBox(*bbox)) for p in pages] if prov else []
    return SimpleNamespace(
        label=SimpleNamespace(value=label),
        text=text,
        prov=provenance,
        export_to_markdown=lambda doc=None: markdown,
    )


class FakeConverter:
    def __init__(self, items, pages=2):
        self.items, self.pages, self.calls = items, pages, 0

    def convert(self, path):
        self.calls += 1
        pages = {
            p: SimpleNamespace(size=SimpleNamespace(width=PAGE_W, height=PAGE_H))
            for p in range(1, self.pages + 1)
        }
        document = SimpleNamespace(
            pages=pages, iterate_items=lambda: iter((i, 0) for i in self.items)
        )
        return SimpleNamespace(document=document)


def make_pdf(tmp_path, content=b"%PDF-fake one"):
    path = tmp_path / "paper.pdf"
    path.write_bytes(content)
    return path


class FakeEmbedder:
    """Bag of hashed words, L2-normalised: texts sharing words get similar vectors."""

    model_name = "fake-embedder"

    def __init__(self, dim=64):
        self.dim, self.calls, self.texts_seen = dim, 0, []

    def embed(self, texts):
        self.calls += 1
        self.texts_seen.extend(texts)
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                vectors[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class FakeObjectStore:
    def __init__(self):
        self.objects = {}
        self.content_types = {}

    def size(self, key):
        return len(self.get(key))

    def get(self, key):
        try:
            return self.objects[key]
        except KeyError:
            raise ObjectNotFound(key) from None

    def get_limited(self, key, max_bytes):
        content = self.get(key)
        if len(content) > max_bytes:
            raise ObjectTooLarge(key)
        return content

    def put(self, key, data, *, content_type):
        self.objects[key] = data
        self.content_types[key] = content_type

    def list(self, prefix):
        return sorted(key for key in self.objects if key.startswith(prefix))


class FakeLLM:
    def __init__(self, text="ok", model_id="fake/model-1"):
        self.text, self.model_id, self.calls = text, model_id, []

    def complete(self, messages, *, purpose, question_id=None):
        self.calls.append({"messages": messages, "purpose": purpose, "question_id": question_id})
        return LLMResponse(text=self.text, model_id=self.model_id, usage={})
