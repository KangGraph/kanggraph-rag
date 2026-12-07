import json

import numpy as np
import pytest

from kanggraph_rag.config import MAX_WORKER_INDEX_BYTES
from kanggraph_rag.indexing.store import (
    IndexArtifactError,
    IndexArtifactTooLarge,
    StaleIndexArtifact,
    deserialize_index,
    serialize_index,
)
from kanggraph_rag.types import BBox, Chunk, DocIndex

FINGERPRINT = "a" * 64


def _index() -> DocIndex:
    doc_id = "0123456789ab"
    chunks = [
        Chunk(
            f"{doc_id}-p1-0",
            doc_id,
            1,
            "text",
            "A page-one fact.",
            BBox(1, 2, 3, 4),
            612.0,
            792.0,
        ),
        Chunk(f"{doc_id}-p2-0", doc_id, 2, "table", "A page-two fact."),
    ]
    return DocIndex(
        doc_id,
        "source.pdf",
        2,
        chunks,
        np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        "fake-embedder",
        storage_dir="/private/scratch/cache/index",
    )


def test_index_json_roundtrip_is_versioned_finite_and_path_free():
    original = _index()

    serialized = serialize_index(original, FINGERPRINT)
    restored = deserialize_index(serialized, FINGERPRINT)
    artifact = json.loads(serialized)

    assert artifact["version"] == 1
    assert artifact["fingerprint"] == FINGERPRINT
    assert "storage_dir" not in artifact["index"]
    assert "/private/scratch" not in serialized
    assert restored.storage_dir is None
    assert restored.doc_id == original.doc_id
    assert restored.filename == original.filename
    assert restored.num_pages == original.num_pages
    assert restored.chunks == original.chunks
    np.testing.assert_array_equal(restored.vectors, original.vectors)
    assert restored.vectors.dtype == np.float32


def test_index_rejects_stale_fingerprint_and_unknown_version():
    stale = serialize_index(_index(), "b" * 64)
    with pytest.raises(StaleIndexArtifact):
        deserialize_index(stale, FINGERPRINT)

    artifact = json.loads(serialize_index(_index(), FINGERPRINT))
    artifact["version"] = 2
    with pytest.raises(IndexArtifactError, match="version"):
        deserialize_index(json.dumps(artifact), FINGERPRINT)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data["index"].update(filename="../../source.pdf"),
        lambda data: data["index"].update(num_pages=0),
        lambda data: data["index"]["chunks"][0].update(page=3),
        lambda data: data["index"]["chunks"][0].update(id="../../tmp"),
        lambda data: data["index"].update(vectors=[[float("nan"), 0], [1, 0]]),
        lambda data: data["index"].update(vectors=[[1], [1, 0]]),
        lambda data: data["index"]["chunks"][0].update(kind=[]),
    ],
)
def test_index_rejects_unsafe_or_inconsistent_fields(mutate):
    artifact = json.loads(serialize_index(_index(), FINGERPRINT))
    mutate(artifact)

    with pytest.raises(IndexArtifactError):
        deserialize_index(json.dumps(artifact), FINGERPRINT)


def test_index_rejects_duplicate_keys_and_oversized_payload():
    with pytest.raises(IndexArtifactError, match="valid JSON"):
        deserialize_index(
            f'{{"version":1,"version":1,"fingerprint":"{FINGERPRINT}","index":{{}}}}',
            FINGERPRINT,
        )
    with pytest.raises(IndexArtifactTooLarge):
        deserialize_index(" " * (MAX_WORKER_INDEX_BYTES + 1), FINGERPRINT)


def test_serializer_rejects_non_finite_vectors_and_large_artifacts():
    index = _index()
    index.vectors[0, 0] = np.inf
    with pytest.raises(IndexArtifactError):
        serialize_index(index, FINGERPRINT)

    index = _index()
    index.chunks[0] = Chunk(
        index.chunks[0].id,
        index.doc_id,
        1,
        "text",
        "x" * MAX_WORKER_INDEX_BYTES,
    )
    with pytest.raises(IndexArtifactTooLarge):
        serialize_index(index, FINGERPRINT)
