"""Bounded private artifacts stored below one owner and source-digest prefix."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import MAX_WORKER_INDEX_BYTES, MAX_WORKER_PDF_BYTES, AssetStorageConfig
from .parsing.asset_storage import (
    AssetObjectStore,
    AssetStorageError,
    S3AssetStore,
    _missing_object,
    _safe_user_id,
)
from .types import Chunk, DocumentInventory

MAX_WORKER_GRAPH_BYTES = 4 * 1024 * 1024
MAX_WORKER_GRAPH_TRIPLES = 100_000
_DOCUMENT_ID = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_ID = re.compile(r"^[0-9a-f]{12}-p[1-9][0-9]*-(0|[1-9][0-9]*)$")


class WorkerArtifactError(RuntimeError):
    """Stored worker artifacts are missing, malformed, or unsafe to consume."""


class WorkerArtifactTooLarge(WorkerArtifactError):
    """A stored artifact exceeds its bounded read limit."""


class WorkerArtifactExpired(WorkerArtifactError):
    """The stored document artifacts have expired."""


class WorkerChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    page: int = Field(ge=1)
    kind: str
    text: str
    asset_id: str | None = None

    @field_validator("id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if not _CHUNK_ID.fullmatch(value):
            raise ValueError("chunk identifier is invalid")
        return value


class WorkerManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[1]
    complete: Literal[True]
    owner_id: str
    document_id: str
    source_sha256: str
    parser_identity: str = Field(min_length=1)
    num_pages: int = Field(ge=1, le=10)
    expires_at: str

    @model_validator(mode="after")
    def valid_identity(self) -> WorkerManifest:
        if (
            not _safe_document_identity(self.owner_id, self.document_id)
            or self.source_sha256 != self.document_id
        ):
            raise ValueError("worker manifest identity is invalid")
        return self


class WorkerChunkDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(ge=1, le=1)
    owner_id: str
    document_id: str
    source_sha256: str
    parser_identity: str = Field(min_length=1)
    num_pages: int = Field(ge=1, le=10)
    expires_at: datetime
    chunks: list[WorkerChunk]

    @model_validator(mode="after")
    def valid_identity_and_chunks(self) -> WorkerChunkDocument:
        if not _safe_document_identity(self.owner_id, self.document_id):
            raise ValueError("worker document identity is invalid")
        if self.source_sha256 != self.document_id:
            raise ValueError("worker document digest does not match its identifier")
        if self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None:
            raise ValueError("worker document expiry must include a timezone")
        if len({chunk.id for chunk in self.chunks}) != len(self.chunks):
            raise ValueError("worker chunk identifiers must be unique")
        if any(chunk.page > self.num_pages for chunk in self.chunks):
            raise ValueError("worker chunk page is outside the document")
        if any(not chunk.id.startswith(f"{self.document_id[:12]}-") for chunk in self.chunks):
            raise ValueError("worker chunk belongs to a different document")
        return self


@dataclass(frozen=True)
class WorkerDocument:
    owner_id: str
    document_id: str
    num_pages: int
    chunks: tuple[WorkerChunk, ...]
    expires_at: datetime
    inventory: DocumentInventory
    graph: Any | None = None


class WorkerObjectStore(AssetObjectStore, Protocol):
    def load_document(
        self, owner_id: str, document_id: str, parser_identity: str | None = None
    ) -> WorkerDocument | None: ...

    def save_document(
        self,
        owner_id: str,
        document_id: str,
        source: bytes,
        inventory: DocumentInventory,
        chunks: list[WorkerChunk],
    ) -> WorkerDocument: ...

    def load_graph(self, owner_id: str, document_id: str) -> Any | None: ...

    def save_graph(self, owner_id: str, document_id: str, turtle_text: str) -> None: ...

    def load_source(self, owner_id: str, document_id: str) -> bytes: ...

    def load_asset(self, owner_id: str, document_id: str, object_key: str) -> bytes: ...

    def load_vectors(self, owner_id: str, document_id: str) -> str | None: ...

    def save_vectors(self, owner_id: str, document_id: str, artifact: str) -> None: ...


def _safe_document_identity(owner_id: str, document_id: str) -> bool:
    try:
        return (
            _safe_user_id(owner_id) == owner_id
            and isinstance(document_id, str)
            and _DOCUMENT_ID.fullmatch(document_id) is not None
        )
    except (TypeError, ValueError):
        return False


def _document_prefix(owner_id: str, document_id: str) -> str:
    if not _safe_document_identity(owner_id, document_id):
        raise ValueError("owner and document identifiers are invalid")
    return f"docs/{owner_id}/{document_id}"


def chunks_from_inventory(inventory: DocumentInventory) -> list[WorkerChunk]:
    """Persist stable, page-grounded text and asset excerpts from the shared inventory."""
    next_index: dict[int, int] = {}
    chunks: list[WorkerChunk] = []
    doc_prefix = inventory.sha256[:12]

    def add(page: int, kind: str, text: str, asset_id: str | None = None) -> None:
        text = text.strip()
        if not text:
            return
        index = next_index.get(page, 0)
        next_index[page] = index + 1
        chunks.append(
            WorkerChunk(
                id=f"{doc_prefix}-p{page}-{index}",
                page=page,
                kind=kind,
                text=text,
                asset_id=asset_id,
            )
        )

    for page in inventory.pages:
        text = page.markdown or "\n".join(block.text for block in page.blocks if block.text)
        add(page.page_number, "text", text)
    for asset in inventory.assets:
        text = asset.caption or ""
        if asset.table is not None:
            text = text or asset.table.markdown or asset.table.csv or asset.table.html or ""
        add(asset.page_number, asset.type, text, asset.asset_id)
    return chunks


def evidence_chunks(document: WorkerDocument) -> list[Chunk]:
    """The document's canonical chunks: the same objects vectors rank and a graph node names."""
    return [
        Chunk(
            id=chunk.id,
            doc_id=document.document_id[:12],
            page=chunk.page,
            kind=chunk.kind,
            text=chunk.text,
        )
        for chunk in document.chunks
    ]


class S3WorkerStore(S3AssetStore):
    """Extend the shared owner/SHA object store with bounded worker artifact access."""

    @classmethod
    def from_config(cls, config: AssetStorageConfig) -> S3WorkerStore:
        store = S3AssetStore.from_config(config)
        return cls(store._bucket, store._client)

    def _require_not_expired(self, owner_id: str, document_id: str) -> None:
        """Enforce the manifest's 24-hour expiry for direct artifact reads as well."""
        prefix = _document_prefix(owner_id, document_id)
        manifest = self._read_json(f"{prefix}/worker.json", 64 * 1024, missing_ok=True)
        if manifest is None:
            return
        try:
            manifest = WorkerManifest.model_validate(manifest, strict=True)
            expires_at = datetime.fromisoformat(manifest.expires_at)
        except Exception:
            raise WorkerArtifactError("Stored document manifest is invalid") from None
        if (
            manifest.owner_id != owner_id
            or manifest.document_id != document_id
            or expires_at.tzinfo is None
            or expires_at.utcoffset() is None
        ):
            raise WorkerArtifactError("Stored document manifest is invalid")
        if expires_at <= datetime.now(UTC):
            raise WorkerArtifactExpired("Stored document artifacts have expired")

    def load_document(
        self, owner_id: str, document_id: str, parser_identity: str | None = None
    ) -> WorkerDocument | None:
        prefix = _document_prefix(owner_id, document_id)
        manifest = self._read_json(f"{prefix}/worker.json", 64 * 1024, missing_ok=True)
        if manifest is None:
            return None
        try:
            manifest = WorkerManifest.model_validate(manifest, strict=True)
            expires_at = datetime.fromisoformat(manifest.expires_at)
        except Exception:
            raise WorkerArtifactError("Stored document manifest is invalid") from None
        if manifest.owner_id != owner_id or manifest.document_id != document_id:
            raise WorkerArtifactError("Stored document manifest is invalid")
        if parser_identity is not None and manifest.parser_identity != parser_identity:
            return None
        if expires_at.tzinfo is None or expires_at.utcoffset() is None:
            raise WorkerArtifactError("Stored document manifest is invalid")
        if expires_at <= datetime.now(UTC):
            raise WorkerArtifactExpired("Stored document artifacts have expired")
        num_pages = manifest.num_pages
        source_head = self._head(f"{prefix}/source.pdf")
        if (
            not 0 < source_head.get("ContentLength", 0) <= MAX_WORKER_PDF_BYTES
            or source_head.get("Metadata", {}).get("sha256") != document_id
        ):
            raise WorkerArtifactError("Stored source document is invalid")
        value = self._read_json(f"{prefix}/chunks.json", MAX_WORKER_INDEX_BYTES)
        try:
            chunks_document = WorkerChunkDocument.model_validate(value)
        except Exception:
            raise WorkerArtifactError("Stored document chunks are invalid") from None
        if (
            chunks_document.owner_id != owner_id
            or chunks_document.document_id != document_id
            or chunks_document.source_sha256 != document_id
            or chunks_document.parser_identity != manifest.parser_identity
            or chunks_document.num_pages != num_pages
            or chunks_document.expires_at != expires_at
        ):
            raise WorkerArtifactError("Stored document identity does not match its key")
        inventory = self.load_inventory(owner_id, document_id, manifest.parser_identity)
        if (
            inventory is None
            or inventory.doc_id != document_id[:12]
            or inventory.num_pages != num_pages
            or inventory.expires_at != expires_at
        ):
            raise WorkerArtifactError("Stored shared inventory is missing or invalid")
        return WorkerDocument(
            owner_id=owner_id,
            document_id=document_id,
            num_pages=num_pages,
            chunks=tuple(chunks_document.chunks),
            expires_at=expires_at,
            inventory=inventory,
        )

    def save_document(
        self,
        owner_id: str,
        document_id: str,
        source: bytes,
        inventory: DocumentInventory,
        chunks: list[WorkerChunk],
    ) -> WorkerDocument:
        prefix = _document_prefix(owner_id, document_id)
        if (
            not isinstance(source, bytes)
            or not source
            or len(source) > MAX_WORKER_PDF_BYTES
            or hashlib.sha256(source).hexdigest() != document_id
            or inventory.sha256 != document_id
            or not 1 <= inventory.num_pages <= 10
        ):
            raise ValueError("source and inventory do not match the worker document identity")
        expires_at = inventory.expires_at
        if expires_at <= datetime.now(UTC):
            raise WorkerArtifactExpired("Document inventory has expired")
        payload = WorkerChunkDocument(
            schema_version=1,
            owner_id=owner_id,
            document_id=document_id,
            source_sha256=document_id,
            parser_identity=inventory.parser_identity,
            num_pages=inventory.num_pages,
            expires_at=expires_at,
            chunks=chunks,
        )
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=f"{prefix}/source.pdf",
                Body=source,
                ContentType="application/pdf",
                Metadata={"sha256": document_id},
            )
        except (ClientError, BotoCoreError):
            raise AssetStorageError("Source document could not be stored") from None
        encoded_chunks = json.dumps(
            payload.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if len(encoded_chunks) > MAX_WORKER_INDEX_BYTES:
            raise WorkerArtifactTooLarge("Stored document chunks exceed the size limit")
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=f"{prefix}/chunks.json",
                Body=encoded_chunks,
                ContentType="application/json",
            )
        except (ClientError, BotoCoreError):
            raise AssetStorageError("Document chunks could not be stored") from None
        self._put_json(
            f"{prefix}/worker.json",
            {
                "schema_version": 1,
                "complete": True,
                "owner_id": owner_id,
                "document_id": document_id,
                "source_sha256": document_id,
                "parser_identity": inventory.parser_identity,
                "num_pages": inventory.num_pages,
                "expires_at": expires_at.isoformat(),
            },
        )
        return WorkerDocument(
            owner_id=owner_id,
            document_id=document_id,
            num_pages=inventory.num_pages,
            chunks=tuple(chunks),
            expires_at=expires_at,
            inventory=inventory,
        )

    def load_graph(self, owner_id: str, document_id: str) -> Any | None:
        self._require_not_expired(owner_id, document_id)
        prefix = _document_prefix(owner_id, document_id)
        content = self._read_bytes(f"{prefix}/graph.ttl", MAX_WORKER_GRAPH_BYTES, missing_ok=True)
        if content is None:
            return None
        try:
            from pyoxigraph import RdfFormat, Store, parse

            graph = Store()
            count = 0
            for quad in parse(input=content, format=RdfFormat.TURTLE):
                count += 1
                if count > MAX_WORKER_GRAPH_TRIPLES:
                    raise WorkerArtifactTooLarge("Stored graph exceeds the triple limit")
                graph.add(quad)
            return graph
        except WorkerArtifactTooLarge:
            raise
        except Exception:
            raise WorkerArtifactError("Stored graph is invalid") from None

    def save_graph(self, owner_id: str, document_id: str, turtle_text: str) -> None:
        self._require_not_expired(owner_id, document_id)
        prefix = _document_prefix(owner_id, document_id)
        if not isinstance(turtle_text, str):
            raise ValueError("document graph must be serialized Turtle text")
        encoded = turtle_text.encode("utf-8")
        if not encoded or len(encoded) > MAX_WORKER_GRAPH_BYTES:
            raise WorkerArtifactTooLarge("Stored graph exceeds the size limit")
        try:
            from pyoxigraph import RdfFormat, parse

            triples = sum(1 for _ in parse(input=encoded, format=RdfFormat.TURTLE))
        except Exception:
            raise WorkerArtifactError("Graph text is not valid Turtle") from None
        if triples > MAX_WORKER_GRAPH_TRIPLES:
            raise WorkerArtifactTooLarge("Stored graph exceeds the triple limit")
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=f"{prefix}/graph.ttl",
                Body=encoded,
                ContentType="text/turtle",
            )
        except (ClientError, BotoCoreError):
            raise AssetStorageError("Document graph could not be stored") from None

    def load_source(self, owner_id: str, document_id: str) -> bytes:
        """Read this document's stored source PDF."""
        self._require_not_expired(owner_id, document_id)
        prefix = _document_prefix(owner_id, document_id)
        content = self._read_bytes(f"{prefix}/source.pdf", MAX_WORKER_PDF_BYTES)
        assert content is not None
        return content

    def load_asset(self, owner_id: str, document_id: str, object_key: str) -> bytes:
        """Read one stored crop; the key must stay inside this document's own prefix.

        Shared inventories store crops under ``parsers/<identity-hash>/assets/``, while direct
        inventory uploads may use ``assets/``; both are below the owner/digest document prefix.
        """
        self._require_not_expired(owner_id, document_id)
        prefix = _document_prefix(owner_id, document_id)
        if not isinstance(object_key, str) or not object_key.startswith(prefix + "/"):
            raise WorkerArtifactError("Stored asset key is outside the requested document")
        relative = object_key[len(prefix) + 1 :]
        parts = relative.split("/")
        in_assets = relative.startswith("assets/") or (
            relative.startswith("parsers/") and "/assets/" in relative
        )
        if not relative or not in_assets or any(part in {"", ".", ".."} for part in parts):
            raise WorkerArtifactError("Stored asset key is outside the requested document")
        content = self._read_bytes(object_key, MAX_WORKER_INDEX_BYTES)
        assert content is not None
        return content

    def load_vectors(self, owner_id: str, document_id: str) -> str | None:
        self._require_not_expired(owner_id, document_id)
        prefix = _document_prefix(owner_id, document_id)
        content = self._read_bytes(
            f"{prefix}/vectors.json", MAX_WORKER_INDEX_BYTES, missing_ok=True
        )
        if content is None:
            return None
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkerArtifactError("Stored document vectors are invalid") from None

    def save_vectors(self, owner_id: str, document_id: str, artifact: str) -> None:
        self._require_not_expired(owner_id, document_id)
        prefix = _document_prefix(owner_id, document_id)
        if not isinstance(artifact, str):
            raise ValueError("document vectors must be serialized text")
        encoded = artifact.encode("utf-8")
        if not encoded or len(encoded) > MAX_WORKER_INDEX_BYTES:
            raise WorkerArtifactTooLarge("Stored document vectors exceed the size limit")
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=f"{prefix}/vectors.json",
                Body=encoded,
                ContentType="application/json",
            )
        except (ClientError, BotoCoreError):
            raise AssetStorageError("Document vectors could not be stored") from None

    def _head(self, key: str) -> dict[str, Any]:
        try:
            return self._client.head_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if _missing_object(exc):
                raise WorkerArtifactError("Stored source document is missing") from None
            raise AssetStorageError("Stored source document could not be checked") from None
        except BotoCoreError:
            raise AssetStorageError("Stored source document could not be checked") from None

    def _read_json(self, key: str, limit: int, *, missing_ok: bool = False) -> Any | None:
        content = self._read_bytes(key, limit, missing_ok=missing_ok)
        if content is None:
            return None
        try:
            return json.loads(
                content,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
        except (UnicodeError, ValueError, RecursionError, TypeError):
            raise WorkerArtifactError("Stored worker metadata is invalid") from None

    def _read_bytes(self, key: str, limit: int, *, missing_ok: bool = False) -> bytes | None:
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if missing_ok and _missing_object(exc):
                return None
            if _missing_object(exc):
                raise WorkerArtifactError("Stored worker artifact is missing") from None
            raise AssetStorageError("Stored worker artifact could not be read") from None
        except BotoCoreError:
            raise AssetStorageError("Stored worker artifact could not be read") from None
        body = response["Body"]
        try:
            if response.get("ContentLength", 0) > limit:
                raise WorkerArtifactTooLarge("Stored worker artifact exceeds the size limit")
            output = bytearray()
            while len(output) <= limit:
                block = body.read(min(64 * 1024, limit + 1 - len(output)))
                if not block:
                    break
                output.extend(block)
            if len(output) > limit:
                raise WorkerArtifactTooLarge("Stored worker artifact exceeds the size limit")
            return bytes(output)
        except WorkerArtifactError:
            raise
        except (OSError, TypeError, ValueError):
            raise AssetStorageError("Stored worker artifact could not be read") from None
        finally:
            body.close()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON constant")
