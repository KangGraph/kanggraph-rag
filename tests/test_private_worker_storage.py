import hashlib
import json
from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest
from botocore.exceptions import ClientError

from kanggraph_rag.config import MAX_WORKER_INDEX_BYTES
from kanggraph_rag.types import DocumentAsset, DocumentInventory, InventoryPage, InventoryTextBlock
from kanggraph_rag.worker_storage import (
    MAX_WORKER_GRAPH_BYTES,
    S3WorkerStore,
    WorkerArtifactError,
    WorkerArtifactExpired,
    WorkerArtifactTooLarge,
    chunks_from_inventory,
)

OWNER = "owner-test"


class MemoryS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, ContentType, Metadata=None):
        self.objects[(Bucket, Key)] = {
            "body": bytes(Body),
            "content_type": ContentType,
            "metadata": Metadata or {},
        }

    def get_object(self, *, Bucket, Key):
        value = self.objects.get((Bucket, Key))
        if value is None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "GetObject",
            )
        return {
            "Body": BytesIO(value["body"]),
            "ContentLength": len(value["body"]),
        }

    def head_object(self, *, Bucket, Key):
        value = self.objects.get((Bucket, Key))
        if value is None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "HeadObject",
            )
        return {
            "ContentLength": len(value["body"]),
            "Metadata": value["metadata"],
        }


def _source() -> bytes:
    return b"%PDF-synthetic private source"


def _inventory(source: bytes, *, expires_at=None) -> DocumentInventory:
    import hashlib

    digest = hashlib.sha256(source).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic.pdf",
        num_pages=1,
        parser_identity="hosted-parser-test",
        expires_at=expires_at or datetime.now(UTC) + timedelta(hours=1),
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Page text.",
                blocks=[InventoryTextBlock(kind="text", text="Page text.")],
            )
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="figure",
                page_number=1,
                caption="A synthetic chart.",
            )
        ],
    )


def test_worker_artifacts_use_owner_digest_prefix_and_roundtrip_graph():
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    source = _source()
    inventory = _inventory(source)
    digest = inventory.sha256
    inventory = store.save_inventory(
        OWNER,
        digest,
        inventory.parser_identity,
        inventory,
        {"asset-0001": (b"synthetic-crop", "image/png")},
    )
    chunks = chunks_from_inventory(inventory)

    stored = store.save_document(OWNER, digest, source, inventory, chunks)
    prefix = f"docs/{OWNER}/{digest}"
    keys = {key for _bucket, key in client.objects}
    assert {
        f"{prefix}/source.pdf",
        f"{prefix}/chunks.json",
        f"{prefix}/worker.json",
    } <= keys
    loaded = store.load_document(OWNER, digest)
    assert loaded is not None
    assert store.load_document(OWNER, digest, "different-parser") is None
    assert loaded.owner_id == OWNER
    assert loaded.document_id == digest
    assert loaded.chunks == tuple(chunks)
    assert stored.expires_at == loaded.expires_at
    (asset,) = loaded.inventory.assets
    assert asset.object_key is not None
    assert asset.object_key in keys
    assert asset.object_key.startswith(f"{prefix}/parsers/")
    assert [chunk.id for chunk in loaded.chunks] == [
        f"{digest[:12]}-p1-0",
        f"{digest[:12]}-p1-1",
    ]
    assert [chunk.asset_id for chunk in loaded.chunks] == [None, "asset-0001"]

    client.put_object(
        Bucket="private-test-bucket",
        Key=f"{prefix}/graph.ttl",
        Body=b'@prefix ex: <https://example.org/> . ex:a ex:label "node" .',
        ContentType="text/turtle",
    )
    graph = store.load_graph(OWNER, digest)
    assert graph is not None
    assert len(graph) == 1
    assert store.load_graph("different-owner", digest) is None


def test_worker_storage_rejects_traversal_cross_owner_and_hash_mismatch():
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    source = _source()
    inventory = _inventory(source)
    digest = inventory.sha256
    store.save_document(OWNER, digest, source, inventory, chunks_from_inventory(inventory))

    assert store.load_document("other-owner", digest) is None
    assert store.load_graph("other-owner", digest) is None
    with pytest.raises(ValueError, match="owner and document identifiers"):
        store.load_document("../other-owner", digest)
    with pytest.raises(ValueError, match="owner and document identifiers"):
        store.load_graph(OWNER, "../" + digest)
    with pytest.raises(ValueError, match="do not match"):
        store.save_document(OWNER, "0" * 64, source, inventory, chunks_from_inventory(inventory))


def test_worker_storage_rejects_expired_and_inconsistent_artifacts():
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    source = _source()
    inventory = _inventory(source)
    digest = inventory.sha256
    store.save_document(OWNER, digest, source, inventory, chunks_from_inventory(inventory))
    manifest_key = ("private-test-bucket", f"docs/{OWNER}/{digest}/worker.json")
    manifest = json.loads(client.objects[manifest_key]["body"])
    manifest["owner_id"] = "different-owner"
    client.objects[manifest_key]["body"] = json.dumps(manifest).encode()
    with pytest.raises(WorkerArtifactError, match="manifest"):
        store.load_document(OWNER, digest)

    manifest["owner_id"] = OWNER
    manifest["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    client.objects[manifest_key]["body"] = json.dumps(manifest).encode()
    with pytest.raises(WorkerArtifactExpired):
        store.load_document(OWNER, digest)


def test_optional_graph_read_is_bounded_and_parse_errors_are_safe():
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    source = _source()
    digest = _inventory(source).sha256
    graph_key = ("private-test-bucket", f"docs/{OWNER}/{digest}/graph.ttl")
    client.put_object(
        Bucket="private-test-bucket",
        Key=graph_key[1],
        Body=b"not valid turtle {{{",
        ContentType="text/turtle",
    )
    with pytest.raises(WorkerArtifactError, match="graph is invalid"):
        store.load_graph(OWNER, digest)

    client.objects[graph_key]["body"] = b"x" * (MAX_WORKER_GRAPH_BYTES + 1)
    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        store.load_graph(OWNER, digest)


def test_worker_vector_artifacts_are_owner_scoped_and_bounded():
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    digest = hashlib.sha256(b"synthetic vectors").hexdigest()
    store.save_vectors(OWNER, digest, '{"schema_version":1}')
    key = ("private-test-bucket", f"docs/{OWNER}/{digest}/vectors.json")
    assert key in client.objects
    assert store.load_vectors(OWNER, digest) == '{"schema_version":1}'
    assert store.load_vectors("other-owner", digest) is None
    assert store.load_vectors(OWNER, hashlib.sha256(b"other vectors").hexdigest()) is None
    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        store.save_vectors(OWNER, digest, "x" * (MAX_WORKER_INDEX_BYTES + 1))
    client.objects[key]["body"] = b"\xff"
    with pytest.raises(WorkerArtifactError, match="vectors"):
        store.load_vectors(OWNER, digest)


def test_saved_graph_round_trips_and_matches_the_read_bounds(monkeypatch):
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    digest = hashlib.sha256(b"synthetic graph").hexdigest()
    turtle = (
        "@prefix kg: <https://kanggraph.example/ns#> .\n"
        f"<https://kanggraph.example/id/doc/{digest[:12]}/> a kg:Document .\n"
    )

    store.save_graph(OWNER, digest, turtle)

    key = ("private-test-bucket", f"docs/{OWNER}/{digest}/graph.ttl")
    assert client.objects[key]["content_type"] == "text/turtle"
    graph = store.load_graph(OWNER, digest)
    assert graph is not None
    assert len(graph) == 1
    assert store.load_graph("other-owner", digest) is None
    with pytest.raises(ValueError, match="owner and document identifiers"):
        store.save_graph("../other-owner", digest, turtle)
    with pytest.raises(WorkerArtifactError, match="not valid Turtle"):
        store.save_graph(OWNER, digest, "not turtle {{{")
    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        store.save_graph(OWNER, digest, "x" * (MAX_WORKER_GRAPH_BYTES + 1))
    monkeypatch.setattr("kanggraph_rag.worker_storage.MAX_WORKER_GRAPH_TRIPLES", 0)
    with pytest.raises(WorkerArtifactTooLarge, match="triple limit"):
        store.save_graph(OWNER, digest, turtle)


def test_worker_store_reads_scoped_parser_assets_and_source_pdf_but_refuses_cross_document():
    client = MemoryS3()
    store = S3WorkerStore("private-test-bucket", client)
    source = _source()
    inventory = _inventory(source)
    digest = inventory.sha256
    stored = store.save_inventory(
        OWNER,
        digest,
        inventory.parser_identity,
        inventory,
        {"asset-0001": (b"\x89PNG\r\n\x1a\nsynthetic-crop", "image/png")},
    )
    chunks = chunks_from_inventory(stored)
    store.save_document(OWNER, digest, source, stored, chunks)
    (asset,) = stored.assets
    assert asset.object_key is not None

    # Shared inventories place crops below parsers/<identity-hash>/assets/.
    assert store.load_asset(OWNER, digest, asset.object_key) == b"\x89PNG\r\n\x1a\nsynthetic-crop"
    assert store.load_source(OWNER, digest) == source
    for bad_key in (
        f"docs/other-owner/{digest}/{asset.object_key}",
        f"docs/{OWNER}/{digest}/../source.pdf",
        f"docs/{OWNER}/{digest}/",
    ):
        with pytest.raises(WorkerArtifactError, match="outside the requested document"):
            store.load_asset(OWNER, digest, bad_key)
    with pytest.raises(WorkerArtifactError, match="missing"):
        store.load_source("other-owner", digest)
