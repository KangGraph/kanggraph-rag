"""Fakes shared by the tests: no network, no model downloads."""

import hashlib
import re
import zlib
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np

from kanggraph_rag.llm import LLMResponse, LLMStreamDelta, LLMStreamDone
from kanggraph_rag.types import DocumentInventory, InventoryPage
from kanggraph_rag.worker_storage import WorkerChunk, WorkerDocument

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


class FakeLLM:
    def __init__(self, text="ok", model_id="fake/model-1", chunks=None):
        self.text, self.model_id, self.calls = text, model_id, []
        self.chunks = list(chunks) if chunks is not None else None
        self.stream_calls = []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        self.calls.append({"messages": messages, "purpose": purpose, "question_id": question_id})
        return LLMResponse(text=self.text, model_id=self.model_id, usage={})

    def stream(self, messages, *, purpose, question_id=None, attempt=1):
        self.stream_calls.append(
            {"messages": messages, "purpose": purpose, "question_id": question_id}
        )
        pieces = self.chunks if self.chunks is not None else [self.text]
        for piece in pieces:
            if piece:
                yield LLMStreamDelta(piece)
        yield LLMStreamDone(LLMResponse(text="".join(pieces), model_id=self.model_id, usage={}))


class WideEmbedder:
    """One flat vector per text: few chunks and many bytes, so a size cap is easy to cross."""

    model_name = "fake-embedder"

    def __init__(self, dim=4096):
        self.dim, self.calls = dim, 0

    def embed(self, texts):
        self.calls += 1
        return np.ones((len(texts), self.dim), dtype=np.float32)


def wide_vector_document(owner_id, parser_identity, count=240, dim=4096):
    """A worker document whose vector artifact serializes past the worker's 8 MiB cap."""
    digest = hashlib.sha256(f"wide-vector-{count}-{dim}".encode()).hexdigest()
    expires_at = datetime.now(UTC) + timedelta(hours=1)
    inventory = DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic-wide.pdf",
        num_pages=1,
        parser_identity=parser_identity,
        expires_at=expires_at,
        pages=[InventoryPage(page_number=1, markdown="wide")],
    )
    document = WorkerDocument(
        owner_id=owner_id,
        document_id=digest,
        num_pages=1,
        chunks=tuple(
            WorkerChunk(id=f"{digest[:12]}-p1-{index}", page=1, kind="text", text="wide")
            for index in range(count)
        ),
        expires_at=expires_at,
        inventory=inventory,
    )
    return document, WideEmbedder(dim)
