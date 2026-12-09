import json
from datetime import UTC, datetime, timedelta

import pytest
from botocore.exceptions import ClientError

from kanggraph_rag.parsing.asset_storage import AssetStorageError, S3AssetStore
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
)


class MemoryBody:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def close(self):
        pass


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.fail_asset_write = False

    def get_object(self, *, Bucket, Key):
        try:
            obj = self.objects[(Bucket, Key)]
        except KeyError:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "GetObject",
            ) from None
        return {"Body": MemoryBody(obj["body"])}

    def head_object(self, *, Bucket, Key):
        try:
            obj = self.objects[(Bucket, Key)]
        except KeyError:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "HeadObject",
            ) from None
        return {
            "ContentLength": len(obj["body"]),
            "Metadata": obj["metadata"],
        }

    def put_object(self, *, Bucket, Key, Body, Metadata=None, **kwargs):
        if self.fail_asset_write and "/assets/" in Key:
            raise ClientError({"Error": {"Code": "InternalError"}}, "PutObject")
        self.objects[(Bucket, Key)] = {"body": Body, "metadata": Metadata or {}}


def inventory(sha256="a" * 64, parser_identity="parser-v1", *, expires_at=None):
    return DocumentInventory(
        doc_id=sha256[:12],
        sha256=sha256,
        filename="synthetic.pdf",
        num_pages=1,
        parser_identity=parser_identity,
        expires_at=expires_at or datetime.now(UTC) + timedelta(hours=24),
        pages=[InventoryPage(page_number=1, width_points=612, height_points=792)],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="chart",
                page_number=1,
                bbox=InventoryBBox(x0=10, y0=20, x1=100, y1=120),
            )
        ],
    )


def test_complete_inventory_cache_is_scoped_by_owner_pdf_and_parser():
    client = MemoryS3()
    store = S3AssetStore("private-test-bucket", client)
    original = inventory()
    stored = store.save_inventory(
        "user-a",
        original.sha256,
        original.parser_identity,
        original,
        {"asset-0001": (b"png", "image/png")},
    )

    assert stored.assets[0].object_key is not None
    assert stored.assets[0].object_key.startswith(f"docs/user-a/{original.sha256}/parsers/")
    assert store.load_inventory("user-a", original.sha256, original.parser_identity) == stored
    assert store.load_inventory("user-b", original.sha256, original.parser_identity) is None
    assert store.load_inventory("user-a", "b" * 64, original.parser_identity) is None
    assert store.load_inventory("user-a", original.sha256, "parser-v2") is None
    assert stored.expires_at > datetime.now(UTC)


def test_expired_inventory_is_a_miss_without_remote_deletion():
    client = MemoryS3()
    store = S3AssetStore("private-test-bucket", client)
    original = inventory()
    stored = store.save_inventory(
        "user-a",
        original.sha256,
        original.parser_identity,
        original,
        {"asset-0001": (b"png", "image/png")},
    )
    key = f"docs/user-a/{original.sha256}/parsers/"
    manifest_key = next(
        object_key
        for bucket, object_key in client.objects
        if (
            bucket == "private-test-bucket"
            and object_key.startswith(key)
            and object_key.endswith("inventory.json")
        )
    )
    manifest = json.loads(client.objects[("private-test-bucket", manifest_key)]["body"])
    expired_at = datetime.now(UTC) - timedelta(seconds=1)
    manifest["expires_at"] = expired_at.isoformat()
    manifest["inventory"]["expires_at"] = expired_at.isoformat()
    client.objects[("private-test-bucket", manifest_key)]["body"] = json.dumps(manifest).encode()

    assert store.load_inventory("user-a", original.sha256, original.parser_identity) is None
    assert any("/assets/" in object_key for _, object_key in client.objects)
    assert stored.expires_at > expired_at


def test_partial_asset_write_never_becomes_a_cache_hit():
    client = MemoryS3()
    store = S3AssetStore("private-test-bucket", client)
    original = inventory()
    client.fail_asset_write = True

    with pytest.raises(AssetStorageError, match="image could not be stored"):
        store.save_inventory(
            "user-a",
            original.sha256,
            original.parser_identity,
            original,
            {"asset-0001": (b"png", "image/png")},
        )

    assert store.load_inventory("user-a", original.sha256, original.parser_identity) is None
    manifest = next(value for _, value in client.objects.items() if value["body"].startswith(b"{"))
    assert json.loads(manifest["body"])["complete"] is False


def test_corrupt_asset_metadata_invalidates_cache():
    client = MemoryS3()
    store = S3AssetStore("private-test-bucket", client)
    original = inventory()
    stored = store.save_inventory(
        "user-a",
        original.sha256,
        original.parser_identity,
        original,
        {"asset-0001": (b"png", "image/png")},
    )
    key = stored.assets[0].object_key
    assert key is not None
    client.objects[("private-test-bucket", key)]["metadata"]["sha256"] = "0" * 64

    assert store.load_inventory("user-a", original.sha256, original.parser_identity) is None


def test_unsafe_owner_identifier_is_rejected_before_storage_access():
    store = S3AssetStore("private-test-bucket", MemoryS3())
    with pytest.raises(ValueError, match="safe opaque identifier"):
        store.load_inventory("../other-user", "a" * 64, "parser-v1")
