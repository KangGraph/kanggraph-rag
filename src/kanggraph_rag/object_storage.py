"""Private S3-compatible object access for worker artifacts."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any, Protocol

from botocore.exceptions import ClientError

from .config import ConfigError


class ObjectNotFound(FileNotFoundError):
    pass


class ObjectStoreError(RuntimeError):
    pass


class ObjectTooLarge(ObjectStoreError):
    pass


class ObjectStore(Protocol):
    def size(self, key: str) -> int: ...

    def get(self, key: str) -> bytes: ...

    def get_limited(self, key: str, max_bytes: int) -> bytes: ...

    def put(self, key: str, data: bytes, *, content_type: str) -> None: ...

    def list(self, prefix: str) -> list[str]: ...


class S3ObjectStore:
    def __init__(self, bucket: str, client: Any) -> None:
        self.bucket = bucket
        self._client = client

    @classmethod
    def from_env(cls) -> S3ObjectStore:
        bucket = os.environ.get("RAG_S3_BUCKET")
        access_key = os.environ.get("RAG_S3_ACCESS_KEY_ID")
        secret_key = os.environ.get("RAG_S3_SECRET_ACCESS_KEY")
        endpoint = os.environ.get("RAG_S3_ENDPOINT_URL")
        region = os.environ.get("RAG_S3_REGION")
        if not bucket or not access_key or not secret_key or not endpoint or not region:
            raise ConfigError("RAG_S3_* storage settings are not fully configured")
        import boto3

        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )
        return cls(bucket, client)

    def size(self, key: str) -> int:
        response = self._call(lambda: self._client.head_object(Bucket=self.bucket, Key=key), key)
        return int(response["ContentLength"])

    def get(self, key: str) -> bytes:
        response = self._call(lambda: self._client.get_object(Bucket=self.bucket, Key=key), key)
        return response["Body"].read()

    def get_limited(self, key: str, max_bytes: int) -> bytes:
        response = self._call(lambda: self._client.get_object(Bucket=self.bucket, Key=key), key)
        body = response["Body"]
        try:
            if response.get("ContentLength", 0) > max_bytes:
                raise ObjectTooLarge(key)
            chunks = []
            total = 0
            while chunk := body.read(min(64 * 1024, max_bytes - total + 1)):
                total += len(chunk)
                if total > max_bytes:
                    raise ObjectTooLarge(key)
                chunks.append(chunk)
            return b"".join(chunks)
        except ObjectTooLarge:
            raise
        except Exception as exc:
            raise ObjectStoreError("Private object storage is unavailable") from exc
        finally:
            body.close()

    def put(self, key: str, data: bytes, *, content_type: str) -> None:
        self._call(
            lambda: self._client.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
            ),
            key,
        )

    def list(self, prefix: str) -> list[str]:
        def objects() -> Iterator[str]:
            continuation = None
            while True:
                request = {"Bucket": self.bucket, "Prefix": prefix}
                if continuation:
                    request["ContinuationToken"] = continuation
                page = self._client.list_objects_v2(**request)
                yield from (item["Key"] for item in page.get("Contents", []))
                if not page.get("IsTruncated"):
                    return
                continuation = page["NextContinuationToken"]

        try:
            return list(objects())
        except Exception as exc:
            raise ObjectStoreError("Private object storage is unavailable") from exc

    def _call(self, call: Any, key: str) -> Any:
        try:
            return call()
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"NoSuchKey", "NoSuchBucket", "404", "NotFound"}:
                raise ObjectNotFound(key) from None
            raise ObjectStoreError("Private object storage is unavailable") from exc
        except Exception as exc:
            raise ObjectStoreError("Private object storage is unavailable") from exc
