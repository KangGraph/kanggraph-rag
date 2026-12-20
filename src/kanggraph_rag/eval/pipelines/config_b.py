"""Configuration B benchmark adapter: shared inventory, hosted vectors, in process.

The adapter reuses the worker's Configuration B path end to end: ``process_document`` builds the
shared text/table/caption inventory, ``chunks_from_inventory`` derives the same portable chunk and
asset IDs, ``build_vector_artifact``/``load_document_vectors`` persist and validate the hosted
Cloudflare vectors, and the shared ``ask`` call does query embedding, ranking, context budgeting
and answering. Nothing here re-implements retrieval or the answer prompt, and nothing loads a
local embedding model: a missing or inconsistent hosted configuration fails closed.

The private worker's HTTP ceilings (5 MiB / 10 pages) do not apply to an in-process benchmark, so
``[worker]`` in the pipeline TOML is an explicit per-document bound instead. Artifacts live in a
disposable local directory inside the evaluation workspace, never in production object storage.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import kanggraph_rag
from kanggraph_rag import pipeline
from kanggraph_rag.answering import prompt
from kanggraph_rag.config import MAX_WORKER_INDEX_BYTES, PathsConfig, Pricing, load_config
from kanggraph_rag.eval.io import digest, file_hash, inside
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.pipelines.rag import latest_stage_meta
from kanggraph_rag.eval.pipelines.rag_tracker import JournalTracker
from kanggraph_rag.eval.provider_cost import cost_policy
from kanggraph_rag.eval.schemas import Page, PipelineResult
from kanggraph_rag.indexing.embedder import load_embedder
from kanggraph_rag.llm import OpenAICompatibleClient
from kanggraph_rag.parsing.asset_storage import _prefix, _safe_user_id
from kanggraph_rag.parsing.inventory import (
    _caption_client_config,
    _inventory_parser_identity,
    process_document,
)
from kanggraph_rag.retrieval.vector import VectorRetriever
from kanggraph_rag.types import AskResult, DocumentInventory, Embedder
from kanggraph_rag.worker_storage import (
    WorkerArtifactError,
    WorkerArtifactTooLarge,
    WorkerDocument,
    _document_prefix,
    chunks_from_inventory,
)
from kanggraph_rag.worker_vector import (
    QuestionEmbedder,
    build_vector_artifact,
    decode_vector_artifact,
    load_document_vectors,
    require_hosted_embedding,
    worker_answer,
)

STRATEGY = "config-b"
_INVENTORY_LIMIT = 8 * MAX_WORKER_INDEX_BYTES
# The benchmark writes and reads its vector artifacts on local disk, so the private worker's
# 8 MiB HTTP cap does not apply; 64 MiB covers roughly 4,000 vectors at the hosted dimension.
_VECTOR_LIMIT = 64 * 1024 * 1024
_IMAGE_EXTENSIONS = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}
# Benchmark artifacts are pinned by manifest identity (SHA-256 and page count), not by the
# private worker's 24-hour retention window; this future expiry satisfies the shared schema.
_PINNED_EXPIRY = datetime(9999, 12, 31, tzinfo=UTC)


class LocalArtifactStore:
    """File-backed stand-in for the private S3 store: inventories, crops and vectors."""

    def __init__(self, root: Path, max_vector_bytes: int = MAX_WORKER_INDEX_BYTES) -> None:
        self.root = Path(root)
        self.max_vector_bytes = max_vector_bytes

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise WorkerArtifactError("Stored artifact path escapes the cache directory")
        return path

    def _read(self, key: str, limit: int) -> bytes | None:
        path = self._path(key)
        try:
            if not path.is_file():
                return None
            if path.stat().st_size > limit:
                raise WorkerArtifactTooLarge("Stored artifact exceeds the size limit")
            return path.read_bytes()
        except WorkerArtifactError:
            raise
        except OSError:
            raise WorkerArtifactError("Stored artifact could not be read") from None

    def _write(self, key: str, content: bytes) -> None:
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
        except OSError:
            raise WorkerArtifactError("Stored artifact could not be written") from None

    def load_inventory(
        self, user_id: str, sha256: str, parser_identity: str
    ) -> DocumentInventory | None:
        prefix = _prefix(user_id, sha256, parser_identity)
        content = self._read(f"{prefix}/inventory.json", _INVENTORY_LIMIT)
        if content is None:
            return None
        try:
            payload = json.loads(content)
        except (UnicodeDecodeError, ValueError):
            return None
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
            expected = f"{prefix}/assets/{asset.asset_id}-{asset.image_sha256}"
            if (
                asset.image_sha256 is None
                or asset.image_size_bytes is None
                or not asset.object_key.startswith(expected + ".")
                or asset.object_key[len(expected) + 1 :] not in {"jpg", "png", "webp", "img"}
            ):
                return None
            try:
                stored = self._path(asset.object_key)
                if not stored.is_file() or stored.stat().st_size != asset.image_size_bytes:
                    return None
            except (OSError, WorkerArtifactError):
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

        manifest = f"{prefix}/inventory.json"
        incomplete = {
            "schema_version": 1,
            "complete": False,
            "source_sha256": sha256,
            "parser_identity": parser_identity,
            "expires_at": _PINNED_EXPIRY.isoformat(),
            "inventory": inventory.model_dump(mode="json"),
        }
        self._write(manifest, _json_bytes(incomplete))
        updated = []
        for asset in inventory.assets:
            image = images.get(asset.asset_id)
            if image is None:
                updated.append(asset)
                continue
            content, content_type = image
            if not content or not content_type.startswith("image/"):
                raise WorkerArtifactError("Parser returned invalid image data")
            image_sha256 = hashlib.sha256(content).hexdigest()
            extension = _IMAGE_EXTENSIONS.get(content_type, "img")
            key = f"{prefix}/assets/{asset.asset_id}-{image_sha256}.{extension}"
            self._write(key, content)
            updated.append(
                asset.model_copy(
                    update={
                        "object_key": key,
                        "content_type": content_type,
                        "image_sha256": image_sha256,
                        "image_size_bytes": len(content),
                    }
                )
            )
        stored = inventory.model_copy(update={"assets": updated, "expires_at": _PINNED_EXPIRY})
        complete = {**incomplete, "complete": True, "inventory": stored.model_dump(mode="json")}
        self._write(manifest, _json_bytes(complete))
        return stored

    def load_vectors(self, owner_id: str, document_id: str) -> str | None:
        content = self._read(
            f"{_document_prefix(owner_id, document_id)}/vectors.json", self.max_vector_bytes
        )
        if content is None:
            return None
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkerArtifactError("Stored document vectors are invalid") from None

    def save_vectors(self, owner_id: str, document_id: str, artifact: str) -> None:
        if not isinstance(artifact, str):
            raise ValueError("document vectors must be serialized text")
        encoded = artifact.encode("utf-8")
        if not encoded or len(encoded) > self.max_vector_bytes:
            raise WorkerArtifactTooLarge("Stored document vectors exceed the size limit")
        self._write(f"{_document_prefix(owner_id, document_id)}/vectors.json", encoded)


def _ensure_vectors(artifacts, owner_id, worker, config, tracker, embedder):
    stored = artifacts.load_vectors(owner_id, worker.document_id)
    if stored is None:
        if embedder is None:
            embedder = load_embedder(config.vector_embedding, tracker)
        artifact = build_vector_artifact(worker, config, embedder, _VECTOR_LIMIT)
        artifacts.save_vectors(owner_id, worker.document_id, artifact)
    else:
        # Never silently re-buy embeddings for a run whose artifact belongs to this config.
        decode_vector_artifact(stored, worker, config, _VECTOR_LIMIT)
    return embedder


def _frozen_inventory(options):
    frozen = options.get("frozen_inventory")
    if frozen is not None:
        if (
            not isinstance(frozen, dict)
            or set(frozen) != {"source_run", "parser_identity", "manifest_hash", "caption_model"}
            or not all(isinstance(v, str) and v.strip() for v in frozen.values())
        ):
            raise ValueError("invalid frozen inventory provenance")
    return frozen


class ConfigBPipeline:
    mode = "live"
    supports_retrieval = True

    def __init__(self, options: dict, root: Path) -> None:
        allowed = {
            "rag_config_path",
            "artifact_dir",
            "owner_id",
            "reported_cost_policy",
            "frozen_inventory",
        }
        self.frozen_inventory = _frozen_inventory(options)
        if set(options) - allowed:
            raise ValueError("unknown Configuration B adapter option")
        self.root = Path(root)
        self.reported_cost_policy = cost_policy(options.get("reported_cost_policy", "unknown"))
        raw = load_config(inside(self.root, options["rag_config_path"]))
        # Hosted-only gate: Configuration B never loads a local embedding model or falls back.
        require_hosted_embedding(raw.vector_embedding)
        if type(raw.retrieval.top_k) is not int or raw.retrieval.top_k <= 0:
            raise ValueError("retrieval.top_k must be a positive chunk count")
        if type(raw.retrieval.context_max_chars) is not int or raw.retrieval.context_max_chars <= 0:
            raise ValueError("retrieval.context_max_chars must be a positive integer")
        self.config = replace(
            raw,
            paths=PathsConfig(
                cache_dir=str(inside(self.root, raw.paths.cache_dir)),
                runs_dir=str(inside(self.root, raw.paths.runs_dir)),
            ),
        )
        self.owner_id = options.get("owner_id", "eval")
        _safe_user_id(self.owner_id)
        self._artifact_root = inside(self.root, options["artifact_dir"])
        self._artifacts: LocalArtifactStore | None = None
        self.documents: dict[str, WorkerDocument] = {}
        self._tracker: JournalTracker | None = None
        self.llm: OpenAICompatibleClient | None = None
        self.embedder: Embedder | None = None

    @property
    def tracker(self) -> JournalTracker:
        if self._tracker is None:
            raise RuntimeError("bind_tracker must be called before preparing or answering")
        return self._tracker

    @property
    def artifacts(self) -> LocalArtifactStore:
        if self._artifacts is None:
            raise RuntimeError("bind_tracker must be called before preparing or answering")
        return self._artifacts

    def describe(self):
        settings = asdict(self.config)
        settings.pop("paths")
        sources = _implementation_sources()
        common = {
            "llm": settings["llm"],
            "vector_embedding": settings["vector_embedding"],
            "parser": settings["parser"],
            "chunking": settings["chunking"],
            "caption_model": settings["llm"]["model"],
            "caption_settings": settings["asset_caption"],
            "prompt_sha256": file_hash(Path(prompt.__file__)),
            "context_max_chars": self.config.retrieval.context_max_chars,
            "retrieval_top_k_chunks": self.config.retrieval.top_k,
        }
        if self.frozen_inventory:
            common["frozen_inventory"] = self.frozen_inventory
            common["caption_model"] = self.frozen_inventory["caption_model"]
            common["caption_settings"] = {"source_run": self.frozen_inventory["source_run"]}
        return {
            "settings": settings,
            "implementation_hash": digest(sources),
            "comparison_settings": common,
            "strategy": STRATEGY,
            "recall_k_unit": "unique_retrieved_pages_after_context_budget",
            "reported_cost_policy": self.reported_cost_policy,
        }

    def bind_tracker(self, journal, *, run_id, strategy, manifest_hash=None):
        if strategy != STRATEGY:
            raise ValueError(
                f"Configuration B requires strategy '{STRATEGY}'; it is not the legacy baseline"
            )
        # Prepared artifacts are scoped by preparation identity, never by run ID: a fresh run that
        # changes nothing about preparation reuses the paid inventories, crops and vectors with no
        # provider calls, while any change to what decides prepared content forks a new scope
        # instead of merging two identities. Run output and the journal stay per run ID.
        identity = _preparation_identity(self.config, manifest_hash)
        if self.frozen_inventory:
            if manifest_hash != self.frozen_inventory["manifest_hash"]:
                raise ValueError("frozen inventory manifest mismatch")
            identity["frozen_inventory"] = self.frozen_inventory
        self._artifacts = LocalArtifactStore(
            self._artifact_root / _preparation_scope(identity), max_vector_bytes=_VECTOR_LIMIT
        )
        self.documents.clear()
        self._tracker = JournalTracker(
            journal,
            run_id,
            self.config,
            self.reported_cost_policy,
            embedding_pricing=self.config.vector_embedding.pricing,
        )

    def prepare(self, documents):
        start = len(self.tracker.usage)
        try:
            if self.frozen_inventory:
                self.restore(documents)
                return []
            with self.tracker.scope("preparation"):
                for document in documents:
                    self.documents[document.document_id] = self._prepare_document(document)
        except Exception as error:
            raise StageError(str(error), usage=self.tracker.usage[start:]) from error
        return self.tracker.usage[start:]

    def _prepare_document(self, document) -> WorkerDocument:
        path = inside(self.root, document.pdf_path)
        inventory = process_document(
            path,
            self.owner_id,
            self.config,
            tracker=self.tracker,
            store=self.artifacts,
            enforce_worker_limits=False,
            # A benchmark cannot re-buy a whole corpus for one figure whose caption reply spent
            # its budget on reasoning: skip that caption and count it. The worker still fails
            # closed.
            skip_truncated_captions=True,
        )
        worker = self._worker_document(document, inventory)
        self._ensure_vectors(worker)
        return worker

    def _ensure_vectors(self, worker: WorkerDocument) -> None:
        self.embedder = _ensure_vectors(
            self.artifacts,
            self.owner_id,
            worker,
            self.config,
            self.tracker,
            self.embedder,
        )

    def restore(self, documents):
        """Reopen persisted inventory and vectors on resume; every provider call is avoided."""
        for document in documents:
            if document.sha256 is None or document.page_count is None:
                raise ValueError("document is not materialized; cannot restore")
            inventory = self.artifacts.load_inventory(
                self.owner_id,
                document.sha256,
                self.frozen_inventory["parser_identity"]
                if self.frozen_inventory
                else _inventory_parser_identity(self.config),
            )
            if inventory is None:
                raise ValueError(
                    "prepared inventory missing on resume; restore the artifact cache or start"
                    " a new run"
                )
            worker = self._worker_document(document, inventory)
            stored = self.artifacts.load_vectors(self.owner_id, worker.document_id)
            if stored is None:
                raise ValueError(
                    "prepared document vectors missing on resume; restore the artifact cache or"
                    " start a new run"
                )
            decode_vector_artifact(stored, worker, self.config, _VECTOR_LIMIT)
            self.documents[document.document_id] = worker

    def _worker_document(self, document, inventory: DocumentInventory) -> WorkerDocument:
        if (
            document.sha256 is None
            or document.page_count is None
            or inventory.sha256 != document.sha256
            or inventory.num_pages != document.page_count
            or inventory.filename != Path(document.pdf_path).name
        ):
            raise ValueError(
                f"prepared inventory does not match the frozen manifest: {document.document_id}"
            )
        return WorkerDocument(
            owner_id=self.owner_id,
            document_id=document.sha256,
            num_pages=inventory.num_pages,
            chunks=tuple(chunks_from_inventory(inventory)),
            expires_at=inventory.expires_at,
            inventory=inventory,
        )

    def answer(self, request) -> PipelineResult:
        if not request.documents:
            raise ValueError("Configuration B needs at least one document per question")
        workers = []
        evidence = {}
        for document in request.documents:
            prepared = self.documents.get(document.document_id)
            if prepared is None:
                raise ValueError("document was not prepared/restored")
            workers.append(prepared)
            for chunk in prepared.chunks:
                evidence[chunk.id] = (document, prepared, chunk)
        usage_start, event_start = len(self.tracker.usage), len(self.tracker.records)
        delivery = None
        retrieval_trace = None
        try:
            with self.tracker.scope("question", request.sample_id):
                index = load_document_vectors(
                    self.artifacts, workers, self.config, self.tracker, _VECTOR_LIMIT
                )
                if self.embedder is None:
                    self.embedder = load_embedder(self.config.vector_embedding, self.tracker)
                retriever = VectorRetriever(
                    index,
                    QuestionEmbedder(self.embedder),
                    self.tracker,
                    self.config.retrieval.top_k,
                )
                if self.llm is None:
                    self.llm = OpenAICompatibleClient(self.config.llm, self.tracker)
                result = pipeline.ask(
                    index,
                    request.question,
                    config=self.config,
                    tracker=self.tracker,
                    retriever=retriever,
                    llm=self.llm,
                    question_id=request.sample_id,
                    max_context_chars=self.config.retrieval.context_max_chars,
                )
                delivery = latest_stage_meta(self.tracker.records, "context_delivery", event_start)
                retrieval_trace = retriever.trace
                citations = worker_answer(result, workers).citations
                pages = _ranked_pages(result, evidence)
                cited_pages = [
                    Page(
                        document_id=_evidence(evidence, citation.chunk_id)[0].document_id,
                        page_number=citation.page,
                    )
                    for citation in citations
                ]
                retrieved = _retrieved_evidence(result, evidence)
        except Exception as error:
            raise StageError(str(error), usage=self.tracker.usage[usage_start:]) from error
        timings = {}
        for event in self.tracker.records[event_start:]:
            name = event.get("name", event["type"])
            timings[name] = timings.get(name, 0) + event.get("latency_s", 0) * 1000
        return PipelineResult(
            response_text=result.answer,
            retrieved_pages=pages,
            citations=cited_pages,
            usage=self.tracker.usage[usage_start:],
            timings_ms=timings,
            metadata={
                "model_id": result.model_id,
                "cited_chunk_ids": result.cited_chunk_ids,
                "cited_asset_ids": [citation.asset_id for citation in citations],
                "retrieved_evidence": retrieved,
                "retrieved_page_count": len(pages),
                "top_k_chunks": self.config.retrieval.top_k,
                "context_max_chars": self.config.retrieval.context_max_chars,
                "retrieval_trace": retrieval_trace,
                "context_delivery": delivery,
                "answer_context_image_ids": (delivery or {})
                .get("images", {})
                .get("attached_chunk_ids", []),
            },
        )


def _caption_identity(config) -> dict[str, Any]:
    """The caption client fields that decide prepared text, with prices normalised away."""
    fields = asdict(_caption_client_config(config))
    fields.pop("timeout_s", None)
    fields["pricing"] = asdict(Pricing())
    return fields


def _preparation_identity(config, manifest_hash: str | None) -> dict[str, Any]:
    """Everything that decides prepared content: equal identity means equal artifacts."""
    return {
        "manifest": manifest_hash,
        "parser": _inventory_parser_identity(config),
        "chunking": asdict(config.chunking),
        "caption": {
            # Neither a timeout nor a price can change prepared content, so neither may fork the
            # scope: a run that only learns what a call costs must reuse what it already prepared.
            # Prices are normalised rather than dropped so the hash keeps its shape.
            "llm": _caption_identity(config),
            "prompt": file_hash(Path(prompt.__file__)),
        },
        "embedding": {
            "provider": config.vector_embedding.provider,
            "model": config.vector_embedding.model,
        },
        "worker": asdict(config.worker),
    }


def _preparation_scope(identity: Mapping[str, Any]) -> str:
    """A path-safe directory name: the same identity reuses, any change forks the scope."""
    return f"prep-{digest(identity)[:16]}"


def _ranked_pages(result: AskResult, evidence) -> list[Page]:
    """Collapse the ranked retrieved chunks into distinct pages, best rank first."""
    pages: list[Page] = []
    seen: set[tuple[str, int]] = set()
    for item in sorted(result.retrieved, key=lambda item: item.rank):
        document, _worker, chunk = _evidence(evidence, item.chunk.id)
        page = Page(document_id=document.document_id, page_number=chunk.page)
        if page.key() not in seen:
            seen.add(page.key())
            pages.append(page)
    return pages


def _retrieved_evidence(result: AskResult, evidence) -> list[dict[str, Any]]:
    entries = []
    for item in sorted(result.retrieved, key=lambda item: item.rank):
        document, worker, chunk = _evidence(evidence, item.chunk.id)
        asset = None
        if chunk.asset_id is not None:
            # Asset IDs are only unique within one document's inventory.
            asset = next((a for a in worker.inventory.assets if a.asset_id == chunk.asset_id), None)
            if asset is None:
                raise ValueError("retrieved chunk asset is missing from the inventory")
        entries.append(
            {
                "chunk_id": chunk.id,
                "document_id": document.document_id,
                "page": chunk.page,
                "kind": chunk.kind,
                "rank": item.rank,
                "score": item.score,
                "asset_id": chunk.asset_id,
                "bbox": None if asset is None or asset.bbox is None else asset.bbox.model_dump(),
                "crop_key": None if asset is None else asset.object_key,
                "image_sha256": None if asset is None else asset.image_sha256,
            }
        )
    return entries


def _evidence(evidence, chunk_id: str) -> tuple[Any, WorkerDocument, Any]:
    if chunk_id not in evidence:
        raise ValueError("retriever returned a chunk outside the requested documents")
    return evidence[chunk_id]


def _implementation_sources() -> dict[str, str]:
    package = Path(kanggraph_rag.__file__).parent
    sources = {p.relative_to(package).as_posix(): file_hash(p) for p in package.rglob("*.py")}
    lock = package.parents[1] / "uv.lock"
    if lock.is_file():
        sources["uv.lock"] = file_hash(lock)
    return sources


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )
