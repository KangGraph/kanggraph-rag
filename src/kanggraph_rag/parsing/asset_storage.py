"""Private S3-compatible storage for document asset inventories and image crops."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from ..config import AssetStorageConfig, ConfigError
from ..types import DocumentAsset, DocumentInventory


class AssetStorageError(RuntimeError):
    """An asset object could not be read or written safely."""


class AssetObjectStore(Protocol):
    def load_inventory(
        self, user_id: str, sha256: str, parser_identity: str
    ) -> DocumentInventory | None: ...

    def save_inventory(
        self,
        user_id: str,
        sha256: str,
        parser_identity: str,
        inventory: DocumentInventory,
        images: Mapping[str, tuple[bytes, str]],
    ) -> DocumentInventory: ...


def _safe_user_id(user_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", user_id):
        raise ValueError("user_id must be a safe opaque identifier")
    return user_id


def _prefix(user_id: str, sha256: str, parser_identity: str) -> str:
    user = _safe_user_id(user_id)
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("document digest must be a SHA-256 hex digest")
    parser_tag = hashlib.sha256(parser_identity.encode()).hexdigest()[:16]
    return f"docs/{user}/{sha256}/parsers/{parser_tag}"


def _missing_object(exc: ClientError) -> bool:
    error = exc.response.get("Error", {})
    metadata = exc.response.get("ResponseMetadata", {})
    return (
        error.get("Code") in {"NoSuchKey", "NotFound", "404"}
        or metadata.get("HTTPStatusCode") == 404
    )


class S3AssetStore:
    """Store a complete manifest last, so partial uploads never satisfy a cache lookup."""

    def __init__(self, bucket: str, client: Any) -> None:
        self._bucket = bucket
        self._client = client

    @classmethod
    def from_config(cls, config: AssetStorageConfig) -> S3AssetStore:
        from boto3 import client

        try:
            endpoint, bucket, access_key, secret_key, region = config.settings()
        except ConfigError:
            raise
        try:
            s3 = client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region,
                config=BotoConfig(
                    connect_timeout=5,
                    read_timeout=30,
                    retries={"max_attempts": 2},
                    s3={"addressing_style": "path"},
                ),
            )
        except Exception:
            raise AssetStorageError("Asset storage client could not be configured") from None
        return cls(bucket, s3)

    def load_inventory(
        self, user_id: str, sha256: str, parser_identity: str
    ) -> DocumentInventory | None:
        prefix = _prefix(user_id, sha256, parser_identity)
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=f"{prefix}/inventory.json")
        except ClientError as exc:
            if _missing_object(exc):
                return None
            raise AssetStorageError("Asset inventory could not be read") from None
        except BotoCoreError:
            raise AssetStorageError("Asset inventory could not be read") from None

        body = response["Body"]
        try:
            payload = json.loads(body.read())
        except (OSError, TypeError, ValueError):
            return None
        finally:
            body.close()

        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("complete") is not True
            or payload.get("source_sha256") != sha256
            or payload.get("parser_identity") != parser_identity
        ):
            return None
        try:
            expires_at = datetime.fromisoformat(payload["expires_at"])
            inventory = DocumentInventory.model_validate(payload["inventory"])
        except (KeyError, TypeError, ValueError):
            return None
        if (
            expires_at.tzinfo is None
            or expires_at <= datetime.now(UTC)
            or inventory.expires_at != expires_at
            or inventory.sha256 != sha256
            or inventory.parser_identity != parser_identity
        ):
            return None

        for asset in inventory.assets:
            if asset.type != "table" and not asset.object_key:
                return None
            if asset.object_key is None:
                continue
            expected_key = f"{prefix}/assets/{asset.asset_id}-{asset.image_sha256}"
            if (
                asset.image_sha256 is None
                or asset.image_size_bytes is None
                or not asset.object_key.startswith(expected_key + ".")
                or asset.object_key[len(expected_key) + 1 :] not in {"jpg", "png", "webp", "img"}
            ):
                return None
            try:
                head = self._client.head_object(Bucket=self._bucket, Key=asset.object_key)
            except ClientError as exc:
                if _missing_object(exc):
                    return None
                raise AssetStorageError("Asset object could not be checked") from None
            except BotoCoreError:
                raise AssetStorageError("Asset object could not be checked") from None
            metadata = head.get("Metadata", {})
            if (
                head.get("ContentLength") != asset.image_size_bytes
                or metadata.get("sha256") != asset.image_sha256
            ):
                return None
        return inventory

    def save_inventory(
        self,
        user_id: str,
        sha256: str,
        parser_identity: str,
        inventory: DocumentInventory,
        images: Mapping[str, tuple[bytes, str]],
    ) -> DocumentInventory:
        prefix = _prefix(user_id, sha256, parser_identity)
        if inventory.sha256 != sha256 or inventory.parser_identity != parser_identity:
            raise ValueError("inventory identity does not match its storage key")
        assets = {asset.asset_id: asset for asset in inventory.assets}
        if any(asset_id not in assets for asset_id in images):
            raise ValueError("image payload does not belong to the inventory")
        if any(
            asset.type != "table" and asset.asset_id not in images for asset in inventory.assets
        ):
            raise ValueError("visual assets require their original image bytes")

        manifest_key = f"{prefix}/inventory.json"
        incomplete = {
            "schema_version": 1,
            "complete": False,
            "source_sha256": sha256,
            "parser_identity": parser_identity,
            "expires_at": inventory.expires_at.isoformat(),
            "inventory": inventory.model_dump(mode="json"),
        }
        self._put_json(manifest_key, incomplete)

        updated_assets: list[DocumentAsset] = []
        for asset in inventory.assets:
            image = images.get(asset.asset_id)
            if image is None:
                updated_assets.append(asset)
                continue
            content, content_type = image
            if not content or not content_type.startswith("image/"):
                raise AssetStorageError("Parser returned invalid image data")
            image_sha256 = hashlib.sha256(content).hexdigest()
            extension = {
                "image/jpeg": "jpg",
                "image/png": "png",
                "image/webp": "webp",
            }.get(content_type, "img")
            key = f"{prefix}/assets/{asset.asset_id}-{image_sha256}.{extension}"
            try:
                self._client.put_object(
                    Bucket=self._bucket,
                    Key=key,
                    Body=content,
                    ContentType=content_type,
                    Metadata={"sha256": image_sha256},
                )
            except (ClientError, BotoCoreError):
                raise AssetStorageError("Asset image could not be stored") from None
            updated_assets.append(
                asset.model_copy(
                    update={
                        "object_key": key,
                        "content_type": content_type,
                        "image_sha256": image_sha256,
                        "image_size_bytes": len(content),
                    }
                )
            )

        expires_at = datetime.now(UTC) + timedelta(hours=24)
        stored = inventory.model_copy(update={"assets": updated_assets, "expires_at": expires_at})
        complete = {
            **incomplete,
            "complete": True,
            "expires_at": expires_at.isoformat(),
            "inventory": stored.model_dump(mode="json"),
        }
        self._put_json(manifest_key, complete)
        return stored

    def _put_json(self, key: str, payload: dict[str, Any]) -> None:
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(),
                ContentType="application/json",
            )
        except (ClientError, BotoCoreError):
            raise AssetStorageError("Asset inventory could not be stored") from None
