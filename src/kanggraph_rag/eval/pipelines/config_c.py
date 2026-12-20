"""Configuration C adapter: Configuration B's prepared artifacts, graph retrieval, no vectors.

C reuses B's preparation on purpose. ``config_b._preparation_identity``/``_preparation_scope`` are
imported rather than copied, and C's ``artifact_dir`` points at the same directory, so both
configurations read one inventory per document and one set of crops, and no document is captioned
twice. C's own TOML therefore keeps the ``[vector_embedding]`` stanza that B's identity hashes, even
though C never reads ``vectors.json`` and never loads an embedder: an identity is shared only while
both sides hash the same preparation.

After preparation C extracts entities from page text and the original crops (the extraction cache is
keyed on content only, so a warm cache buys nothing), writes one Turtle graph per document and
persists it beside the inventory. Retrieval is ``GraphRetriever`` over those graphs; the answer
still goes through ``pipeline.ask``, so the prompt, the citation parsing, the retry policy and
``[retrieval].context_max_chars`` are shared with B. C's one deliberate context advantage is that
the original image of a top-ranked asset excerpt rides along, capped by
``[graph].max_image_assets``, and every report must say so: the comparison is not pure-retrieval.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from pyoxigraph import RdfFormat, Store, parse

from kanggraph_rag import pipeline
from kanggraph_rag.answering import prompt
from kanggraph_rag.config import MAX_WORKER_INDEX_BYTES, PathsConfig, load_config
from kanggraph_rag.eval.io import inside
from kanggraph_rag.eval.pipelines import config_b
from kanggraph_rag.eval.pipelines.config_b import LocalArtifactStore
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.pipelines.rag import latest_stage_meta
from kanggraph_rag.eval.pipelines.rag_tracker import JournalTracker
from kanggraph_rag.eval.provider_cost import cost_policy
from kanggraph_rag.eval.schemas import Page, PipelineResult
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import extract_semantics
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.graph.semantic import semantic_payload
from kanggraph_rag.llm import OpenAICompatibleClient
from kanggraph_rag.parsing.asset_storage import _safe_user_id
from kanggraph_rag.parsing.inventory import _inventory_parser_identity, process_document
from kanggraph_rag.retrieval.base import PrecomputedRetriever
from kanggraph_rag.retrieval.graph import GraphRetriever
from kanggraph_rag.types import DocumentInventory, RetrievedChunk
from kanggraph_rag.worker_storage import (
    WorkerArtifactError,
    WorkerArtifactTooLarge,
    WorkerDocument,
    _document_prefix,
    chunks_from_inventory,
    evidence_chunks,
)
from kanggraph_rag.worker_vector import worker_answer

STRATEGY = "config-c"
_CROP_LIMIT = MAX_WORKER_INDEX_BYTES
# The benchmark writes and reads its graph files on local disk, so the private worker's 4 MiB cap
# does not apply; that cap is sized for worker uploads of at most ten pages. The gate's documents
# run to hundreds of pages and the largest measured real graph is 4.22 MiB, so 64 MiB is ~15x the
# observed maximum while still refusing a runaway build.
_GRAPH_LIMIT = 64 * 1024 * 1024
# The same 4.22 MiB graph held about 40,000 triples, under the worker's 100,000; a document several
# times longer could reach it, so the benchmark states its own ceiling rather than inheriting one.
_GRAPH_TRIPLE_LIMIT = 1_000_000


class LocalGraphStore(LocalArtifactStore):
    """B's inventory and crop store plus one bounded graph file per document."""

    def __init__(
        self,
        root: Path,
        max_graph_bytes: int = _GRAPH_LIMIT,
        max_graph_triples: int = _GRAPH_TRIPLE_LIMIT,
        max_vector_bytes: int = MAX_WORKER_INDEX_BYTES,
    ) -> None:
        super().__init__(root, max_vector_bytes=max_vector_bytes)
        self.max_graph_bytes = max_graph_bytes
        self.max_graph_triples = max_graph_triples

    def load_bytes(self, key: str, limit: int = _CROP_LIMIT) -> bytes:
        content = self._read(key, limit)
        if content is None:
            raise WorkerArtifactError("Stored document crop is missing")
        return content

    def load_asset(self, owner_id: str, document_id: str, object_key: str) -> bytes:
        if not object_key.startswith(f"{_document_prefix(owner_id, document_id)}/parsers/"):
            raise WorkerArtifactError("Stored document crop is outside its artifact scope")
        return self.load_bytes(object_key)

    def load_graph(self, owner_id: str, document_id: str) -> str | None:
        prefix = _document_prefix(owner_id, document_id)
        content = self._read(f"{prefix}/graph.ttl", self.max_graph_bytes)
        if content is None:
            return None
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkerArtifactError("Stored document graph is invalid") from None

    def save_graph(self, owner_id: str, document_id: str, turtle_text: str) -> None:
        prefix = _document_prefix(owner_id, document_id)
        if not isinstance(turtle_text, str):
            raise ValueError("document graph must be serialized Turtle text")
        encoded = turtle_text.encode("utf-8")
        if not encoded or len(encoded) > self.max_graph_bytes:
            raise WorkerArtifactTooLarge("Stored graph exceeds the size limit")
        try:
            triples = sum(1 for _ in parse(input=encoded, format=RdfFormat.TURTLE))
        except Exception:
            raise WorkerArtifactError("Graph text is not valid Turtle") from None
        if triples > self.max_graph_triples:
            raise WorkerArtifactTooLarge("Stored graph exceeds the triple limit")
        self._write(f"{prefix}/graph.ttl", encoded)


class ConfigCPipeline:
    mode = "live"
    supports_retrieval = True
    strategy = STRATEGY
    uses_vectors = False
    vector_artifact_limit = MAX_WORKER_INDEX_BYTES

    def __init__(self, options: dict, root: Path) -> None:
        allowed = {
            "rag_config_path",
            "artifact_dir",
            "owner_id",
            "reported_cost_policy",
            "frozen_inventory",
            "frozen_extraction_cache",
        }
        self.frozen_inventory = config_b._frozen_inventory(options)
        frozen_extraction_cache = options.get("frozen_extraction_cache", False)
        if not isinstance(frozen_extraction_cache, bool):
            raise ValueError("frozen_extraction_cache must be a boolean")
        self.frozen_extraction_cache = frozen_extraction_cache
        if set(options) - allowed:
            raise ValueError("unknown Configuration C adapter option")
        self.root = Path(root)
        self.reported_cost_policy = cost_policy(options.get("reported_cost_policy", "unknown"))
        raw = load_config(inside(self.root, options["rag_config_path"]))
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
        self._artifacts: LocalGraphStore | None = None
        self.documents: dict[str, WorkerDocument] = {}
        self._tracker: JournalTracker | None = None
        self.llm: OpenAICompatibleClient | None = None

    @property
    def tracker(self) -> JournalTracker:
        if self._tracker is None:
            raise RuntimeError("bind_tracker must be called before preparing or answering")
        return self._tracker

    @property
    def artifacts(self) -> LocalGraphStore:
        if self._artifacts is None:
            raise RuntimeError("bind_tracker must be called before preparing or answering")
        return self._artifacts

    def describe(self):
        settings = asdict(self.config)
        settings.pop("paths")
        common = {
            "llm": settings["llm"],
            "vector_embedding": settings["vector_embedding"],
            "parser": settings["parser"],
            "chunking": settings["chunking"],
            "caption_model": settings["llm"]["model"],
            "caption_settings": settings["asset_caption"],
            "prompt_sha256": config_b.file_hash(Path(prompt.__file__)),
            "context_max_chars": self.config.retrieval.context_max_chars,
            "retrieval_top_k_chunks": self.config.retrieval.top_k,
        }
        if self.frozen_inventory:
            common["frozen_inventory"] = self.frozen_inventory
            common["caption_model"] = self.frozen_inventory["caption_model"]
            common["caption_settings"] = {"source_run": self.frozen_inventory["source_run"]}
        differences = {
            # Everything a reader needs to see C's advantages and its one context deviation.
            "retrieval": "knowledge-graph",
            "embedding_calls": 0,
            "extraction": settings["extraction"],
            "question_analysis": self.config.graph.question_analysis,
            "answer_context_includes_images": True,
            "answer_context_image_cap": self.config.graph.max_image_assets,
            "answer_context_deviation": (
                "C adds the original image of up to "
                f"{self.config.graph.max_image_assets} top-ranked asset excerpts; B is text-only"
            ),
            "hops": self.config.graph.hops,
            "max_nodes": self.config.graph.max_nodes,
            "max_seeds": self.config.graph.max_seeds,
            "fts_limit": self.config.graph.fts_limit,
            "rerank": self.config.graph.rerank,
        }
        if self.frozen_extraction_cache:
            differences["extraction_cache"] = (
                "frozen (recorded units and residual skips reused without model calls)"
            )
        return {
            "settings": settings,
            "implementation_hash": config_b.digest(config_b._implementation_sources()),
            "comparison_settings": {**common, **differences},
            "strategy": self.strategy,
            "recall_k_unit": "unique_retrieved_pages_after_context_budget",
            "reported_cost_policy": self.reported_cost_policy,
        }

    def bind_tracker(self, journal, *, run_id, strategy, manifest_hash=None):
        if strategy != self.strategy:
            raise ValueError(
                f"Configuration C requires strategy '{self.strategy}'; "
                "it is not the legacy baseline"
            )
        # The scope comes from Configuration B's preparation identity, unchanged and imported: the
        # same manifest, parser, chunking, caption settings and worker bound mean the same prepared
        # directory, so C reads the inventories and crops B already paid for.
        identity = config_b._preparation_identity(self.config, manifest_hash)
        if self.frozen_inventory:
            if manifest_hash != self.frozen_inventory["manifest_hash"]:
                raise ValueError("frozen inventory manifest mismatch")
            identity["frozen_inventory"] = self.frozen_inventory
        scope = config_b._preparation_scope(identity)
        self._artifacts = LocalGraphStore(
            self._artifact_root / scope, max_vector_bytes=self.vector_artifact_limit
        )
        self.documents.clear()
        self._tracker = JournalTracker(
            journal,
            run_id,
            self.config,
            self.reported_cost_policy,
            embedding_pricing=(self.config.vector_embedding.pricing if self.uses_vectors else None),
        )

    def prepare(self, documents):
        start = len(self.tracker.usage)
        try:
            with self.tracker.scope("preparation"):
                for document in documents:
                    self.documents[document.document_id] = self._prepare_document(document)
        except Exception as error:
            raise StageError(str(error), usage=self.tracker.usage[start:]) from error
        return self.tracker.usage[start:]

    def _prepare_document(self, document) -> WorkerDocument:
        inventory = self._inventory(document)
        worker = _worker_document(document, inventory, self.owner_id)
        # The extraction cache is keyed on content only, so rebuilding the graph costs nothing while
        # the cache is warm and no reply is bought twice; the graph itself is model-free.
        if self.frozen_extraction_cache:
            extraction = extract_semantics(
                inventory, {}, self.config, self.tracker, frozen_cache=True
            )
        else:
            extraction = extract_semantics(
                inventory, self._crops(inventory), self.config, self.tracker
            )
        semantic = semantic_payload(inventory, extraction)
        self.artifacts.save_graph(
            self.owner_id,
            worker.document_id,
            build_turtle(inventory, self.owner_id, semantic),
        )
        return worker

    def _inventory(self, document) -> DocumentInventory:
        if self.frozen_inventory:
            # A frozen run can only read the specified original inputs. Never buy replacements.
            if not document.sha256:
                raise ValueError("frozen inventory needs a materialized document")
            inventory = self.artifacts.load_inventory(
                self.owner_id, document.sha256, self.frozen_inventory["parser_identity"]
            )
            if inventory is None:
                raise ValueError("missing or invalid frozen inventory")
            return inventory
        path = inside(self.root, document.pdf_path)
        return process_document(
            path,
            self.owner_id,
            self.config,
            tracker=self.tracker,
            store=self.artifacts,
            enforce_worker_limits=False,
            # Same opt-in as B: a benchmark cannot re-buy a corpus for one caption that spent its
            # whole budget on reasoning. The worker still fails closed.
            skip_truncated_captions=True,
        )

    def _crops(self, inventory: DocumentInventory) -> dict[str, tuple[bytes, str]]:
        """Each visual asset's original crop, which is already stored for the caption path."""
        crops: dict[str, tuple[bytes, str]] = {}
        for asset in inventory.assets:
            if asset.type == "table" or asset.object_key is None or asset.content_type is None:
                continue
            try:
                crops[asset.asset_id] = (
                    self.artifacts.load_bytes(asset.object_key),
                    asset.content_type,
                )
            except WorkerArtifactTooLarge:
                # Extraction counts a unit whose image is unavailable; it never fails the document.
                continue
        return crops

    def restore(self, documents):
        """Reopen persisted inventories and graphs; a missing graph never re-buys extraction."""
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
            worker = _worker_document(document, inventory, self.owner_id)
            if self.artifacts.load_graph(self.owner_id, worker.document_id) is None:
                raise ValueError(
                    "prepared document graph missing on resume; restore the artifact cache or"
                    " start a new run"
                )
            self.documents[document.document_id] = worker

    def answer(self, request) -> PipelineResult:
        if not request.documents:
            raise ValueError("Configuration C needs at least one document per question")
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
        image_trace: dict[str, Any] = {}
        delivery = None
        try:
            with self.tracker.scope("question", request.sample_id):
                store = self._document_graphs(workers)
                retrieved, retriever = self._retrieve(
                    request.question, workers, store, request.sample_id
                )
                if self.llm is None:
                    self.llm = OpenAICompatibleClient(self.config.llm, self.tracker)
                images = self._context_images(retrieved, workers, trace=image_trace)
                result = pipeline.ask(
                    None,
                    request.question,
                    config=self.config,
                    tracker=self.tracker,
                    retriever=PrecomputedRetriever(retrieved),
                    llm=self.llm,
                    question_id=request.sample_id,
                    max_context_chars=self.config.retrieval.context_max_chars,
                    images=images,
                    query_excerpt=self.strategy == STRATEGY,
                )
                delivery = latest_stage_meta(self.tracker.records, "context_delivery", event_start)
                citations = worker_answer(result, workers).citations
                pages = config_b._ranked_pages(result, evidence)
                cited_pages = [
                    Page(
                        document_id=config_b._evidence(evidence, citation.chunk_id)[0].document_id,
                        page_number=citation.page,
                    )
                    for citation in citations
                ]
                retrieved_evidence = config_b._retrieved_evidence(result, evidence)
        except Exception as error:
            raise StageError(str(error), usage=self.tracker.usage[usage_start:]) from error
        context_ids = {item.chunk.id for item in result.retrieved}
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
                "retrieved_evidence": retrieved_evidence,
                "retrieved_page_count": len(pages),
                "top_k_chunks": self.config.retrieval.top_k,
                "context_max_chars": self.config.retrieval.context_max_chars,
                "answer_context_images": sum(1 for image in images if image[0] in context_ids),
                "answer_context_image_ids": (delivery or {})
                .get("images", {})
                .get("attached_chunk_ids", []),
                "answer_context_image_trace": image_trace,
                "context_delivery": delivery,
                # The per-question trace: seeds by source, expansion per hop, final context.
                "kg_trace": retriever.trace,
            },
        )

    def _retrieve(self, question, workers, store, question_id):
        retriever = GraphRetriever(
            store,
            {worker.inventory.doc_id: evidence_chunks(worker) for worker in workers},
            owner_id=self.owner_id,
            config=self.config,
            tracker=self.tracker,
        )
        return retriever.retrieve(question, question_id=question_id), retriever

    def _document_graphs(self, workers: Sequence[WorkerDocument]) -> Store:
        """Load the requested documents' graphs into one store, one named graph per document."""
        store = Store()
        for worker in workers:
            turtle = self.artifacts.load_graph(self.owner_id, worker.document_id)
            if turtle is None:
                raise WorkerArtifactError("Stored document graph is missing")
            load_document_graph(store, document_iri(worker.inventory.doc_id), turtle)
        return store

    def _context_images(
        self,
        retrieved: Sequence[RetrievedChunk],
        workers: Sequence[WorkerDocument],
        *,
        trace: dict[str, Any] | None = None,
    ) -> list[tuple[str, bytes, str]]:
        """Original crops of the best-ranked asset excerpts, capped at ``max_image_assets``."""
        by_chunk: Mapping[str, tuple[WorkerDocument, Any]] = {}
        for worker in workers:
            assets = {asset.asset_id: asset for asset in worker.inventory.assets}
            for chunk in worker.chunks:
                if chunk.asset_id is not None and chunk.asset_id in assets:
                    by_chunk[chunk.id] = (worker, assets[chunk.asset_id])
        if trace is not None:
            trace.update(
                {
                    "cap": self.config.graph.max_image_assets,
                    "candidate_chunk_ids": [],
                    "selected_chunk_ids": [],
                    "dropped_by_cap_chunk_ids": [],
                    "dropped_too_large_chunk_ids": [],
                }
            )
        images: list[tuple[str, bytes, str]] = []
        for item in sorted(retrieved, key=lambda item: item.rank):
            found = by_chunk.get(item.chunk.id)
            if found is None:
                continue
            _worker, asset = found
            if asset.object_key is None or asset.content_type is None:
                continue
            if trace is not None:
                trace["candidate_chunk_ids"].append(item.chunk.id)
            if len(images) >= self.config.graph.max_image_assets:
                if trace is not None:
                    trace["dropped_by_cap_chunk_ids"].append(item.chunk.id)
                continue
            try:
                data = self.artifacts.load_bytes(asset.object_key)
            except WorkerArtifactTooLarge:
                # A crop above the read bound is a missing extra, never a failed question.
                if trace is not None:
                    trace["dropped_too_large_chunk_ids"].append(item.chunk.id)
                continue
            images.append((item.chunk.id, data, asset.content_type))
            if trace is not None:
                trace["selected_chunk_ids"].append(item.chunk.id)
        return images


def _worker_document(document, inventory: DocumentInventory, owner_id: str) -> WorkerDocument:
    """The prepared document, checked against the frozen manifest before any question runs.

    Configuration B is frozen, so its adapter's own copy of this check stays where it is; C must
    fail closed the same way for the same reason.
    """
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
        owner_id=owner_id,
        document_id=document.sha256,
        num_pages=inventory.num_pages,
        chunks=tuple(chunks_from_inventory(inventory)),
        expires_at=inventory.expires_at,
        inventory=inventory,
    )
