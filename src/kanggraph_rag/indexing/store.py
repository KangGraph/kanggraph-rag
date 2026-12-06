"""On-disk cache for a ``DocIndex``.

The key covers everything that changes the vectors: the PDF, the parser and its settings,
the chunking size and the embedding model. A change in any of them never reuses an old entry.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..config import ChunkingConfig, EmbeddingConfig, RetrievalConfig
from ..types import Chunk, DocIndex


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
