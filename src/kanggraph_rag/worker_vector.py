"""Configuration B: hosted vector retrieval over the shared worker inventory.

One artifact per stored document at ``docs/{owner_id}/{sha256}/vectors.json``. It holds the
shared inventory's text, caption and table excerpts with one unit-normalised vector each, so
retrieval uses the same evidence and portable chunk/asset IDs as the KG path.

Nothing here loads a local model: the strategy only accepts the native Cloudflare adapter
provided by the embedding layer, and a missing or inconsistent artifact fails closed instead of
re-embedding.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import MAX_WORKER_INDEX_BYTES, Config, ConfigError, EmbeddingConfig
from .tracker import Tracker
from .types import AskResult, Chunk, DocIndex, Embedder
from .worker_retrieval import WorkerAnswer, WorkerCitation
from .worker_storage import (
    WorkerArtifactError,
    WorkerArtifactTooLarge,
    WorkerChunk,
    WorkerDocument,
)

_VECTOR_SCHEMA_VERSION = 1
_PREFIX_VERSION = "retrieval-prefixes-v1"
_DOCUMENT_PREFIX = "title: {title} | text: {text}"
_QUERY_PREFIX = "task: search result | query: {question}"
_DIMENSION_LIMIT = 4096
_NORM_TOLERANCE = 1e-2


class WorkerVectorError(WorkerArtifactError):
    """Stored vectors are missing, stale, or inconsistent with the document evidence."""


class VectorObjectStore(Protocol):
    """The one stored read this strategy needs; a full worker store also satisfies it."""

    def load_vectors(self, owner_id: str, document_id: str) -> str | None: ...


def require_hosted_embedding(config: EmbeddingConfig) -> None:
    """Config B embeds through the native Cloudflare adapter only, never a local model."""
    if config.provider != "cloudflare":
        raise ConfigError("Vector retrieval requires the Cloudflare embedding provider")


def embedding_fingerprint(config: EmbeddingConfig) -> str:
    settings = "|".join([config.provider, config.model, config.version or "", _PREFIX_VERSION])
    return hashlib.sha256(settings.encode()).hexdigest()


def document_text(title: str, text: str) -> str:
    return _DOCUMENT_PREFIX.format(title=title, text=text)


def query_text(question: str) -> str:
    return _QUERY_PREFIX.format(question=question)


class QuestionEmbedder:
    """Apply the model's documented query prefix without changing the shared adapter."""

    def __init__(self, embedder: Embedder) -> None:
        self.model_name = embedder.model_name
        self._embedder = embedder

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self._embedder.embed([query_text(text) for text in texts])


class WorkerVectorEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    chunk_id: str
    page: int = Field(ge=1)
    asset_id: str | None = None
    vector: list[Any]

    @field_validator("vector")
    @classmethod
    def finite_vector(cls, value: list[Any]) -> list[Any]:
        if not 1 <= len(value) <= _DIMENSION_LIMIT or any(
            not _finite_number(item) for item in value
        ):
            raise ValueError("vector entries must be finite numbers")
        return value


class WorkerVectorArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[1]
    owner_id: str
    document_id: str
    source_sha256: str
    parser_identity: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1, max_length=512)
    embedding_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    dimension: int = Field(ge=0, le=_DIMENSION_LIMIT)
    expires_at: str
    entries: list[WorkerVectorEntry]

    @model_validator(mode="after")
    def valid_entries(self) -> WorkerVectorArtifact:
        if (self.dimension == 0) != (not self.entries):
            raise ValueError("vector dimension does not match its entries")
        if {len(entry.vector) for entry in self.entries} - {self.dimension}:
            raise ValueError("vector widths are inconsistent")
        if len({entry.chunk_id for entry in self.entries}) != len(self.entries):
            raise ValueError("vector chunk identifiers must be unique")
        return self


def build_vector_artifact(
    document: WorkerDocument,
    config: Config,
    embedder: Embedder,
    max_bytes: int = MAX_WORKER_INDEX_BYTES,
) -> str:
    """Embed the stored evidence excerpts and serialize them with the document identity.

    ``max_bytes`` defaults to the private worker's transport cap; an in-process benchmark with
    no artifact to ship may pass a larger bound.
    """
    chunks = document.chunks
    texts = [document_text(document.inventory.filename, chunk.text) for chunk in chunks]
    if chunks:
        vectors = _unit_rows(np.asarray(embedder.embed(texts), dtype=np.float32), len(chunks))
    else:
        vectors = np.zeros((0, 0), dtype=np.float32)
    artifact = WorkerVectorArtifact(
        schema_version=_VECTOR_SCHEMA_VERSION,
        owner_id=document.owner_id,
        document_id=document.document_id,
        source_sha256=document.document_id,
        parser_identity=document.inventory.parser_identity,
        embedding_model=config.vector_embedding.model,
        embedding_fingerprint=embedding_fingerprint(config.vector_embedding),
        dimension=vectors.shape[1],
        expires_at=document.expires_at.isoformat(),
        entries=[
            WorkerVectorEntry(
                chunk_id=chunk.id,
                page=chunk.page,
                asset_id=chunk.asset_id,
                vector=vectors[row].tolist(),
            )
            for row, chunk in enumerate(chunks)
        ],
    )
    encoded = json.dumps(
        artifact.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    if len(encoded.encode("utf-8")) > max_bytes:
        raise WorkerArtifactTooLarge("Document vectors exceed the configured size limit")
    return encoded


def decode_vector_artifact(
    value: str,
    document: WorkerDocument,
    config: Config,
    max_bytes: int = MAX_WORKER_INDEX_BYTES,
) -> np.ndarray:
    """Validate a stored artifact against its document and return vectors in chunk order."""
    artifact = _parse_artifact(value, max_bytes)
    _require_matching_identity(artifact, document, config)
    entries = {entry.chunk_id: entry for entry in artifact.entries}
    if set(entries) != {chunk.id for chunk in document.chunks}:
        raise WorkerVectorError("Stored document vectors do not match the document chunks")
    rows = []
    for chunk in document.chunks:
        entry = entries[chunk.id]
        if entry.page != chunk.page or entry.asset_id != chunk.asset_id:
            raise WorkerVectorError("Stored document vectors do not match the document chunks")
        rows.append(entry.vector)
    vectors = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 0), dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise WorkerVectorError("Stored document vectors must be finite")
    norms = np.linalg.norm(vectors, axis=1)
    if any(abs(norm - 1.0) > _NORM_TOLERANCE for norm in norms):
        raise WorkerVectorError("Stored document vectors are not unit normalised")
    return vectors


def _parse_artifact(value: str, max_bytes: int) -> WorkerVectorArtifact:
    if not isinstance(value, str):
        raise WorkerVectorError("Stored document vectors are invalid")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise WorkerVectorError("Stored document vectors are invalid") from None
    if size > max_bytes:
        raise WorkerVectorError("Stored document vectors are invalid")
    try:
        artifact = WorkerVectorArtifact.model_validate(
            json.loads(value, object_pairs_hook=_unique_object, parse_constant=_reject_constant),
            strict=True,
        )
    except (TypeError, ValueError, RecursionError):
        raise WorkerVectorError("Stored document vectors are invalid") from None
    return artifact


def _require_matching_identity(
    artifact: WorkerVectorArtifact, document: WorkerDocument, config: Config
) -> None:
    try:
        expires_at = datetime.fromisoformat(artifact.expires_at)
    except ValueError:
        raise WorkerVectorError("Stored document vectors are invalid") from None
    if (
        artifact.owner_id != document.owner_id
        or artifact.document_id != document.document_id
        or artifact.source_sha256 != document.document_id
        or artifact.parser_identity != document.inventory.parser_identity
        or expires_at != document.expires_at
        or artifact.embedding_model != config.vector_embedding.model
        or artifact.embedding_fingerprint != embedding_fingerprint(config.vector_embedding)
    ):
        raise WorkerVectorError("Stored document vectors do not match the document")


def load_document_vectors(
    store: VectorObjectStore,
    documents: Sequence[WorkerDocument],
    config: Config,
    tracker: Tracker,
    max_bytes: int = MAX_WORKER_INDEX_BYTES,
) -> DocIndex:
    """Load and validate every document's vectors into one in-memory search index."""
    chunks: list[Chunk] = []
    matrices: list[np.ndarray] = []
    with tracker.stage("worker_vector_load", documents=len(documents)) as meta:
        for document in documents:
            assets = {asset.asset_id: asset for asset in document.inventory.assets}
            for chunk in document.chunks:
                asset = assets.get(chunk.asset_id) if chunk.asset_id else None
                if chunk.asset_id is not None and (
                    asset is None or asset.page_number != chunk.page
                ):
                    raise WorkerVectorError("Stored chunks do not match the inventory assets")
            value = store.load_vectors(document.owner_id, document.document_id)
            if value is None:
                raise WorkerVectorError("Stored document vectors are missing")
            vectors = decode_vector_artifact(value, document, config, max_bytes)
            if document.chunks:
                chunks.extend(_evidence_chunk(document, chunk) for chunk in document.chunks)
                matrices.append(vectors)
        meta["chunks"] = len(chunks)
        meta["dimension"] = matrices[0].shape[1] if matrices else 0
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise WorkerVectorError("Requested documents have colliding evidence identifiers")
    try:
        vectors = (
            np.concatenate(matrices, axis=0) if matrices else np.zeros((0, 0), dtype=np.float32)
        )
    except ValueError:
        raise WorkerVectorError("Stored document vectors have inconsistent dimensions") from None
    first = documents[0]
    # ask() reads only the chunks and its retriever's results when a retriever is supplied.
    return DocIndex(
        doc_id=first.document_id[:12],
        filename=first.inventory.filename,
        num_pages=max(document.num_pages for document in documents),
        chunks=chunks,
        vectors=vectors,
        embedding_model=config.vector_embedding.model,
    )


def worker_answer(result: AskResult, documents: Sequence[WorkerDocument]) -> WorkerAnswer:
    """Map the shared pipeline's cited chunk IDs onto portable worker citations."""
    evidence = {chunk.id: (document, chunk) for document in documents for chunk in document.chunks}
    citations: list[WorkerCitation] = []
    for chunk_id in result.cited_chunk_ids:
        if chunk_id not in evidence:
            raise WorkerVectorError("Answer cited evidence outside the requested documents")
        document, chunk = evidence[chunk_id]
        citations.append(
            WorkerCitation(
                document_id=document.document_id,
                page=chunk.page,
                chunk_id=chunk.id,
                asset_id=chunk.asset_id,
            )
        )
    return WorkerAnswer(answer=result.answer, citations=citations)


def _evidence_chunk(document: WorkerDocument, chunk: WorkerChunk) -> Chunk:
    return Chunk(
        id=chunk.id,
        doc_id=document.document_id[:12],
        page=chunk.page,
        kind=chunk.kind,
        text=chunk.text,
    )


def _unit_rows(matrix: np.ndarray, count: int) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[0] != count or not matrix.shape[1]:
        raise WorkerVectorError("Embedding provider returned an invalid shape")
    if matrix.shape[1] > _DIMENSION_LIMIT or not np.isfinite(matrix).all():
        raise WorkerVectorError("Embedding provider returned invalid vectors")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise WorkerVectorError("Embedding provider returned an empty vector")
    return np.asarray(matrix / norms, dtype=np.float32)


def _finite_number(value: Any) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON constant")
