"""Replaceable retrieval boundary for private worker requests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pyoxigraph import NamedNode, Quad, Store

from .config import MAX_WORKER_INDEX_BYTES, Config
from .graph.build import document_iri
from .indexing.embedder import load_embedder
from .pipeline import PreparedAnswer, answer_prepared, prepare_answer
from .retrieval.base import PrecomputedRetriever
from .retrieval.graph import GraphRetriever
from .retrieval.vector import VectorRetriever
from .tracker import Tracker
from .types import RetrievedChunk
from .worker_storage import (
    WorkerArtifactError,
    WorkerArtifactTooLarge,
    WorkerDocument,
    evidence_chunks,
)


@dataclass(frozen=True)
class WorkerCitation:
    document_id: str
    page: int
    chunk_id: str
    asset_id: str | None = None


@dataclass(frozen=True)
class WorkerAnswer:
    answer: str
    citations: list[WorkerCitation]


class RetrievalStrategy(Protocol):
    def answer(self, question: str, documents: Sequence[WorkerDocument]) -> WorkerAnswer: ...


class GraphAssetStore(Protocol):
    def load_asset(self, owner_id: str, document_id: str, object_key: str) -> bytes: ...


class HybridArtifactStore(GraphAssetStore, Protocol):
    def load_vectors(self, owner_id: str, document_id: str) -> str | None: ...


class KnowledgeGraphStrategy:
    """Configuration C for the private worker: the stored graph is the only source of evidence.

    There is no vector fallback, by design: a document without a stored graph fails closed instead
    of quietly switching to embeddings. Owner and document scope come from the store and the
    graph's own ``kg:ownerId``, never from a prompt.
    """

    def __init__(self, store: GraphAssetStore, config: Config, tracker: Tracker) -> None:
        self.store = store
        self.config = config
        self.tracker = tracker

    def _graph_retriever(
        self, documents: Sequence[WorkerDocument], graph_store: Store | None = None
    ) -> GraphRetriever:
        if not documents:
            raise WorkerArtifactError("Knowledge graph retrieval needs at least one document")
        store = graph_store if graph_store is not None else Store()
        chunks = {}
        for document in documents:
            if graph_store is None:
                if document.graph is None:
                    raise WorkerArtifactError("Stored document graph is missing")
                _load_named_graph(store, document_iri(document.inventory.doc_id), document.graph)
            chunks[document.inventory.doc_id] = evidence_chunks(document)
        return GraphRetriever(
            store,
            chunks,
            owner_id=documents[0].owner_id,
            config=self.config,
            tracker=self.tracker,
        )

    def prepare(self, question: str, documents: Sequence[WorkerDocument]) -> PreparedAnswer:
        """Load the requested graphs, retrieve and prepare the answer prompt, without generating."""
        retriever = self._graph_retriever(documents)
        retrieved = retriever.retrieve(question)
        return prepare_answer(
            None,
            question,
            config=self.config,
            tracker=self.tracker,
            retriever=PrecomputedRetriever(retrieved),
            max_context_chars=self.config.retrieval.context_max_chars,
            images=self._context_images(retrieved, documents),
            query_excerpt=True,
        )

    def answer(self, question: str, documents: Sequence[WorkerDocument]) -> WorkerAnswer:
        prepared = self.prepare(question, documents)
        result = answer_prepared(prepared, config=self.config, tracker=self.tracker)
        # worker_vector maps an AskResult onto this module's answer types, so it imports them and
        # cannot be imported back at module level.
        from .worker_vector import worker_answer

        return worker_answer(result, documents)

    def _context_images(
        self, retrieved: Sequence[RetrievedChunk], documents: Sequence[WorkerDocument]
    ) -> list[tuple[str, bytes, str]]:
        """The original crops of the best-ranked asset chunks, capped at ``max_image_assets``."""
        by_chunk = {}
        for document in documents:
            assets = {asset.asset_id: asset for asset in document.inventory.assets}
            for chunk in document.chunks:
                if chunk.asset_id is not None and chunk.asset_id in assets:
                    by_chunk[chunk.id] = (document, assets[chunk.asset_id])
        images: list[tuple[str, bytes, str]] = []
        for item in sorted(retrieved, key=lambda item: item.rank):
            if len(images) >= self.config.graph.max_image_assets:
                break
            found = by_chunk.get(item.chunk.id)
            if found is None:
                continue
            document, asset = found
            if asset.object_key is None or asset.content_type is None:
                continue
            try:
                data = self.store.load_asset(
                    document.owner_id, document.document_id, asset.object_key
                )
            except WorkerArtifactTooLarge:
                # A crop above the read bound is a missing extra, never a failed question.
                continue
            images.append((item.chunk.id, data, asset.content_type))
        return images


class HybridKnowledgeGraphStrategy(KnowledgeGraphStrategy):
    """Configuration B vector seeds followed by Configuration C's bounded graph expansion."""

    def __init__(
        self,
        store: HybridArtifactStore,
        config: Config,
        tracker: Tracker,
        *,
        embedder=None,
        embedder_loader=load_embedder,
        max_vector_bytes: int = MAX_WORKER_INDEX_BYTES,
    ) -> None:
        super().__init__(store, config, tracker)
        self.store: HybridArtifactStore = store
        self.embedder = embedder
        self.embedder_loader = embedder_loader
        self.max_vector_bytes = max_vector_bytes

    def retrieve(
        self,
        question: str,
        documents: Sequence[WorkerDocument],
        *,
        graph_store: Store | None = None,
        question_id: str | None = None,
    ) -> tuple[list[RetrievedChunk], GraphRetriever]:
        from .worker_vector import QuestionEmbedder, load_document_vectors, require_hosted_embedding

        require_hosted_embedding(self.config.vector_embedding)
        retriever = self._graph_retriever(documents, graph_store)
        retriever.verify_scope()
        index = load_document_vectors(
            self.store, documents, self.config, self.tracker, self.max_vector_bytes
        )
        if self.embedder is None:
            self.embedder = self.embedder_loader(self.config.vector_embedding, self.tracker)
        vector_retriever = VectorRetriever(
            index,
            QuestionEmbedder(self.embedder),
            self.tracker,
            self.config.retrieval.top_k,
        )
        vector_seeds = vector_retriever.retrieve(question, question_id=question_id)
        retrieved = retriever.retrieve(
            question,
            question_id=question_id,
            vector_seeds=vector_seeds,
            vector_trace=getattr(vector_retriever, "trace", None),
        )
        return retrieved, retriever

    def prepare(self, question: str, documents: Sequence[WorkerDocument]) -> PreparedAnswer:
        """Validate both artifact sets before preparing the shared answer context."""
        retrieved, _retriever = self.retrieve(question, documents)
        return prepare_answer(
            None,
            question,
            config=self.config,
            tracker=self.tracker,
            retriever=PrecomputedRetriever(retrieved),
            max_context_chars=self.config.retrieval.context_max_chars,
            images=self._context_images(retrieved, documents),
        )


def _load_named_graph(store: Store, graph_iri: str, document_graph: Store) -> None:
    """Copy one document's stored graph into its own named graph, so a query sees one request."""
    graph = NamedNode(graph_iri)
    for quad in document_graph:
        store.add(Quad(quad.subject, quad.predicate, quad.object, graph))
