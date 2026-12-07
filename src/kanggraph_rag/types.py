"""Result contract shared by the CLI, the experiment harness (KAN-11) and later configs (B, C).

Conventions every consumer can rely on:

* Pages are 1-based, the same number a PDF viewer shows. MMLongBench-Doc ``evidence_pages``
  use the same base (checked against the PDF text).
* ``BBox`` is in PDF points with the origin at the TOP-LEFT of the page and y growing
  downward. Parsers must convert to this origin so crops and citation previews agree.
* ``cited_*`` is what the answer model claimed. ``retrieved_*`` is what retrieval returned.
  Recall@k page metrics must use ``retrieved_pages``, never ``cited_pages``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np

NOT_ANSWERABLE = "Not answerable"
"""Literal answer for questions the document cannot answer (MMLongBench-Doc has these)."""


@dataclass(frozen=True)
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class Chunk:
    """One citable unit of a document.

    ``id`` is stable across runs: ``<doc_id>-p<page>-<index>``.
    """

    id: str
    doc_id: str
    page: int
    kind: str  # "text" | "table" | "figure"; a figure has no text until KAN-25 captions it
    text: str
    bbox: BBox | None = None
    page_width: float | None = None
    page_height: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**{**data, "bbox": BBox(**data["bbox"]) if data.get("bbox") else None})


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int  # 1 = best


def ranked_pages(retrieved: list[RetrievedChunk]) -> list[int]:
    """Pages of the retrieved chunks, best rank first, each page once."""
    seen: set[int] = set()
    pages: list[int] = []
    for item in sorted(retrieved, key=lambda r: r.rank):
        if item.chunk.page not in seen:
            seen.add(item.chunk.page)
            pages.append(item.chunk.page)
    return pages


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 vectors of shape ``(len(texts), dim)``, L2-normalised."""
        ...


@dataclass(eq=False)
class DocIndex:
    """A searchable document: chunks plus one embedding per chunk."""

    doc_id: str
    filename: str
    num_pages: int
    chunks: list[Chunk]
    vectors: np.ndarray  # (n_chunks, dim), float32, L2-normalised
    embedding_model: str
    storage_dir: str | None = field(default=None, repr=False)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Indices and cosine scores of the ``k`` best chunks, best first."""
        if not self.chunks or k <= 0:
            return []
        scores = self.vectors @ query
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]


@dataclass(frozen=True)
class ParsedDocument:
    """A parsed PDF: the chunks plus what is needed to key a cache on it."""

    doc_id: str  # first 12 hex characters of the PDF's sha256
    sha256: str
    filename: str
    num_pages: int
    chunks: list[Chunk]
    parser: str  # parser name, version and settings; part of the cache key

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedDocument:
        return cls(**{**data, "chunks": [Chunk.from_dict(c) for c in data["chunks"]]})


@dataclass
class AskResult:
    question: str
    answer: str
    cited_chunk_ids: list[str]
    cited_pages: list[int]  # derived from cited_chunk_ids, sorted, unique
    retrieved: list[RetrievedChunk]
    retrieved_pages: list[int]  # ranked_pages(retrieved)
    model_id: str | None  # taken from the API response, not from config
    run_log_path: str | None
    question_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
