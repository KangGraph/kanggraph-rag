"""Result contract shared by the CLI, the experiment harness and later configs (B, C).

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
from datetime import datetime
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    kind: str  # "text" | "table" | "figure"; a figure has no text until captioned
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


class InventoryBBox(BaseModel):
    """Top-left-origin coordinates in PDF points."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def validate_bounds(self) -> InventoryBBox:
        values = (self.x0, self.y0, self.x1, self.y1)
        invalid = not all(np.isfinite(value) for value in values)
        invalid |= self.x0 >= self.x1 or self.y0 >= self.y1
        if invalid:
            raise ValueError("bbox must contain finite, positive PDF-point bounds")
        return self


class InventoryTextBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    text: str
    bbox: InventoryBBox | None = None


class InventoryPage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    width_points: float | None = Field(default=None, gt=0)
    height_points: float | None = Field(default=None, gt=0)
    markdown: str = ""
    blocks: list[InventoryTextBlock] = Field(default_factory=list)


class InventorySection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    level: int = Field(ge=1)
    page_number: int = Field(ge=1)
    bbox: InventoryBBox | None = None
    content: str = ""


class StructuredTable(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: list[list[str | int | float | None]] = Field(default_factory=list)
    csv: str | None = None
    html: str | None = None
    markdown: str | None = None


class DocumentAsset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str = Field(pattern=r"^asset-[0-9]{4,}$")
    type: Literal["figure", "image", "chart", "diagram", "table"]
    page_number: int = Field(ge=1)
    bbox: InventoryBBox | None = None
    caption: str | None = None
    source_caption: str | None = None
    table: StructuredTable | None = None
    object_key: str | None = None
    content_type: str | None = None
    image_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    image_size_bytes: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_table_content(self) -> DocumentAsset:
        if (self.type == "table") != (self.table is not None):
            raise ValueError("table assets must contain structured table content only")
        if self.table is not None and not (
            self.table.rows or self.table.csv or self.table.html or self.table.markdown
        ):
            raise ValueError("table assets must preserve structured content")
        if self.image_sha256 is not None and self.object_key is None:
            raise ValueError("stored image digests require an object key")
        return self


class DocumentInventory(BaseModel):
    """Parser-independent document structure and the shared multimodal asset inventory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=1, ge=1)
    doc_id: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str
    num_pages: int = Field(ge=1)
    parser_identity: str
    expires_at: datetime
    pages: list[InventoryPage]
    sections: list[InventorySection] = Field(default_factory=list)
    assets: list[DocumentAsset] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_page_references(self) -> DocumentInventory:
        if self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None:
            raise ValueError("inventory expiry must include a timezone")
        if [page.page_number for page in self.pages] != list(range(1, self.num_pages + 1)):
            raise ValueError("inventory pages must be contiguous and 1-based")
        if any(asset.page_number > self.num_pages for asset in self.assets) or any(
            section.page_number > self.num_pages for section in self.sections
        ):
            raise ValueError("inventory content references a page outside the document")
        if len({asset.asset_id for asset in self.assets}) != len(self.assets):
            raise ValueError("asset identifiers must be unique")
        return self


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
