"""On-disk cache for a ``DocIndex``.

The key covers everything that changes the vectors: the PDF, the parser and its settings,
the chunking size and the embedding model. A change in any of them never reuses an old entry.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from ..config import (
    MAX_WORKER_INDEX_BYTES,
    MAX_WORKER_PAGES,
    ChunkingConfig,
    EmbeddingConfig,
    RetrievalConfig,
)
from ..types import BBox, Chunk, DocIndex

_INDEX_VERSION = 1
_DOC_ID = re.compile(r"^[0-9a-f]{12}$")
_FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")


def index_key(
    sha256: str,
    parser_signature: str,
    chunking: ChunkingConfig,
    embedding: EmbeddingConfig,
    retrieval: RetrievalConfig,
) -> str:
    settings = "|".join(
        [
            parser_signature,
            f"chunk={chunking.max_chars}",
            f"embedding-provider={embedding.provider}",
            f"embedding-model={embedding.model}",
            f"embedding-version={embedding.version}",
            f"embedding-base-url={embedding.base_url}",
            f"seq={embedding.max_seq_length}",
            f"retrieval={retrieval.backend}",
        ]
    )
    return f"{sha256[:12]}-{hashlib.sha256(settings.encode()).hexdigest()[:8]}"


def index_dir(cache_dir: str | Path, key: str) -> Path:
    return Path(cache_dir) / "index" / key


def save_index(directory: Path, index: DocIndex) -> None:
    """Write vectors first and the metadata last, so a half-written entry is never loaded."""
    directory.mkdir(parents=True, exist_ok=True)
    vectors_tmp = directory / "vectors.npy.tmp"
    with vectors_tmp.open("wb") as handle:
        np.save(handle, index.vectors, allow_pickle=False)
    vectors_tmp.replace(directory / "vectors.npy")

    meta = {
        "doc_id": index.doc_id,
        "filename": index.filename,
        "num_pages": index.num_pages,
        "embedding_model": index.embedding_model,
        "chunks": [
            {
                "id": c.id,
                "doc_id": c.doc_id,
                "page": c.page,
                "kind": c.kind,
                "text": c.text,
                "bbox": None
                if c.bbox is None
                else {"x0": c.bbox.x0, "y0": c.bbox.y0, "x1": c.bbox.x1, "y1": c.bbox.y1},
                "page_width": c.page_width,
                "page_height": c.page_height,
            }
            for c in index.chunks
        ],
    }
    meta_tmp = directory / "index.json.tmp"
    meta_tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    meta_tmp.replace(directory / "index.json")
    index.storage_dir = str(directory)


def load_index(directory: Path) -> DocIndex | None:
    meta_file, vectors_file = directory / "index.json", directory / "vectors.npy"
    if not (meta_file.exists() and vectors_file.exists()):
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return DocIndex(
            doc_id=meta["doc_id"],
            filename=meta["filename"],
            num_pages=meta["num_pages"],
            chunks=[Chunk.from_dict(c) for c in meta["chunks"]],
            vectors=np.load(vectors_file, allow_pickle=False),
            embedding_model=meta["embedding_model"],
            storage_dir=str(directory),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


class IndexArtifactError(ValueError):
    """A serialized index is malformed or exceeds the worker contract."""


class IndexArtifactTooLarge(IndexArtifactError):
    """A serialized index exceeds the worker contract's byte limit."""


class StaleIndexArtifact(IndexArtifactError):
    """A serialized index was built with a different parser/embedder fingerprint."""


def serialize_index(index: DocIndex, fingerprint: str) -> str:
    """Serialize only the portable pipeline index; never include its scratch-storage path."""
    _validate_fingerprint(fingerprint)
    vectors = _validate_index(index)
    artifact = {
        "version": _INDEX_VERSION,
        "fingerprint": fingerprint,
        "index": {
            "doc_id": index.doc_id,
            "filename": index.filename,
            "num_pages": index.num_pages,
            "embedding_model": index.embedding_model,
            "chunks": [_chunk_dict(chunk) for chunk in index.chunks],
            "vectors": vectors.tolist(),
        },
    }
    try:
        encoded = json.dumps(artifact, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > MAX_WORKER_INDEX_BYTES:
            raise IndexArtifactTooLarge("Index exceeds the configured size limit")
        return encoded
    except (TypeError, ValueError, UnicodeError) as exc:
        if isinstance(exc, IndexArtifactError):
            raise
        raise IndexArtifactError("Index could not be serialized safely") from None


def deserialize_index(value: str, fingerprint: str) -> DocIndex:
    """Load a bounded, versioned JSON artifact and validate it before use."""
    _validate_fingerprint(fingerprint)
    if not isinstance(value, str):
        raise IndexArtifactError("Index must be a JSON string")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise IndexArtifactError("Index is not valid UTF-8") from None
    if size > MAX_WORKER_INDEX_BYTES:
        raise IndexArtifactTooLarge("Index exceeds the configured size limit")
    try:
        artifact = json.loads(
            value,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, RecursionError, TypeError, ValueError):
        raise IndexArtifactError("Index is not valid JSON") from None
    if not isinstance(artifact, dict) or set(artifact) != {"version", "fingerprint", "index"}:
        raise IndexArtifactError("Index artifact has an invalid shape")
    if type(artifact["version"]) is not int or artifact["version"] != _INDEX_VERSION:
        raise IndexArtifactError("Index artifact version is unsupported")
    _validate_fingerprint_value(artifact["fingerprint"])
    if artifact["fingerprint"] != fingerprint:
        raise StaleIndexArtifact("Index fingerprint is stale")
    index = _index_from_dict(artifact["index"])
    _validate_index(index)
    return index


def _validate_fingerprint(value: str) -> None:
    if not isinstance(value, str) or _FINGERPRINT.fullmatch(value) is None:
        raise IndexArtifactError("Index fingerprint is invalid")


def _validate_fingerprint_value(value: Any) -> None:
    if not isinstance(value, str) or _FINGERPRINT.fullmatch(value) is None:
        raise IndexArtifactError("Index fingerprint is invalid")


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON constant")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _index_from_dict(data: Any) -> DocIndex:
    fields = {"doc_id", "filename", "num_pages", "embedding_model", "chunks", "vectors"}
    if not isinstance(data, dict) or set(data) != fields:
        raise IndexArtifactError("Index metadata has an invalid shape")
    doc_id, filename, pages, model = (
        data["doc_id"],
        data["filename"],
        data["num_pages"],
        data["embedding_model"],
    )
    if not isinstance(doc_id, str) or _DOC_ID.fullmatch(doc_id) is None:
        raise IndexArtifactError("Index document id is invalid")
    if not _safe_filename(filename):
        raise IndexArtifactError("Index filename is invalid")
    if type(pages) is not int or not 1 <= pages <= MAX_WORKER_PAGES:
        raise IndexArtifactError("Index page count is invalid")
    if (
        not isinstance(model, str)
        or not model
        or len(model) > 512
        or any(ord(char) < 32 for char in model)
        or Path(model).is_absolute()
        or PureWindowsPath(model).is_absolute()
    ):
        raise IndexArtifactError("Index embedding model is invalid")
    if not isinstance(data["chunks"], list):
        raise IndexArtifactError("Index chunks are invalid")
    chunks = [_chunk_from_dict(item, doc_id, pages) for item in data["chunks"]]
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise IndexArtifactError("Index chunk ids must be unique")
    raw_vectors = data["vectors"]
    if not isinstance(raw_vectors, list):
        raise IndexArtifactError("Index vectors are invalid")
    if not chunks:
        if raw_vectors:
            raise IndexArtifactError("Empty index has unexpected vectors")
        vectors = np.zeros((0, 0), dtype=np.float32)
    else:
        if len(raw_vectors) != len(chunks) or any(not isinstance(row, list) for row in raw_vectors):
            raise IndexArtifactError("Index vector shape is invalid")
        dimensions = len(raw_vectors[0]) if raw_vectors else 0
        if not 1 <= dimensions <= 4096 or any(len(row) != dimensions for row in raw_vectors):
            raise IndexArtifactError("Index vector dimensions are invalid")
        if any(not _finite_number(value) for row in raw_vectors for value in row):
            raise IndexArtifactError("Index vectors must contain finite numbers")
        try:
            vectors = np.asarray(raw_vectors, dtype=np.float32)
        except (OverflowError, TypeError, ValueError):
            raise IndexArtifactError("Index vectors are invalid") from None
        if not np.isfinite(vectors).all():
            raise IndexArtifactError("Index vectors must contain finite numbers")
    return DocIndex(doc_id, filename, pages, chunks, vectors, model)


def _validate_index(index: DocIndex) -> np.ndarray:
    if not isinstance(index, DocIndex):
        raise IndexArtifactError("Index has an invalid type")
    _index_from_dict(
        {
            "doc_id": index.doc_id,
            "filename": index.filename,
            "num_pages": index.num_pages,
            "embedding_model": index.embedding_model,
            "chunks": [_chunk_dict(chunk) for chunk in index.chunks],
            "vectors": np.asarray(index.vectors).tolist(),
        }
    )
    try:
        vectors = np.asarray(index.vectors, dtype=np.float32)
    except (OverflowError, TypeError, ValueError):
        raise IndexArtifactError("Index vectors are invalid") from None
    if vectors.ndim != 2 or vectors.shape[0] != len(index.chunks):
        raise IndexArtifactError("Index vector shape is invalid")
    if vectors.shape[1] > 4096 or not np.isfinite(vectors).all():
        raise IndexArtifactError("Index vectors must contain finite numbers")
    if not index.chunks and vectors.shape != (0, 0):
        raise IndexArtifactError("Empty index has unexpected vectors")
    return vectors


def _chunk_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "doc_id": chunk.doc_id,
        "page": chunk.page,
        "kind": chunk.kind,
        "text": chunk.text,
        "bbox": None
        if chunk.bbox is None
        else {"x0": chunk.bbox.x0, "y0": chunk.bbox.y0, "x1": chunk.bbox.x1, "y1": chunk.bbox.y1},
        "page_width": chunk.page_width,
        "page_height": chunk.page_height,
    }


def _chunk_from_dict(data: Any, doc_id: str, pages: int) -> Chunk:
    fields = {"id", "doc_id", "page", "kind", "text", "bbox", "page_width", "page_height"}
    if not isinstance(data, dict) or set(data) != fields:
        raise IndexArtifactError("Index chunk has an invalid shape")
    if data["doc_id"] != doc_id or type(data["page"]) is not int or not 1 <= data["page"] <= pages:
        raise IndexArtifactError("Index chunk page is invalid")
    if (
        not isinstance(data["id"], str)
        or re.fullmatch(rf"{re.escape(doc_id)}-p{data['page']}-(0|[1-9][0-9]*)", data["id"]) is None
    ):
        raise IndexArtifactError("Index chunk id is invalid")
    if (
        not isinstance(data["kind"], str)
        or data["kind"] not in {"text", "table", "figure"}
        or not isinstance(data["text"], str)
    ):
        raise IndexArtifactError("Index chunk content is invalid")
    width, height = data["page_width"], data["page_height"]
    if (width is None) != (height is None):
        raise IndexArtifactError("Index page dimensions are incomplete")
    if width is not None and (not _finite_positive(width) or not _finite_positive(height)):
        raise IndexArtifactError("Index page dimensions are invalid")
    box = data["bbox"]
    if box is not None:
        if not isinstance(box, dict) or set(box) != {"x0", "y0", "x1", "y1"}:
            raise IndexArtifactError("Index bounding box is invalid")
        coordinates = [box[key] for key in ("x0", "y0", "x1", "y1")]
        if any(not _finite_nonnegative(value) for value in coordinates):
            raise IndexArtifactError("Index bounding box is invalid")
        if box["x0"] > box["x1"] or box["y0"] > box["y1"]:
            raise IndexArtifactError("Index bounding box is invalid")
        bbox = BBox(**box)
    else:
        bbox = None
    return Chunk(data["id"], doc_id, data["page"], data["kind"], data["text"], bbox, width, height)


def _safe_filename(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 255
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and "\0" not in value
        and all(ord(char) >= 32 for char in value)
    )


def _finite_number(value: Any) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value)
    except OverflowError:
        return False


def _finite_positive(value: Any) -> bool:
    return _finite_number(value) and value > 0


def _finite_nonnegative(value: Any) -> bool:
    return _finite_number(value) and value >= 0
