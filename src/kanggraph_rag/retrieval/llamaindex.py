"""LlamaIndex in-memory vector index backed by vectors from the configured embedder."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import QueryBundle, TextNode

from ..tracker import Tracker
from ..types import DocIndex, Embedder, RetrievedChunk

INDEX_DIR = "llamaindex"


def _nodes(index: DocIndex) -> list[TextNode]:
    return [
        TextNode(id_=chunk.id, text=chunk.text, embedding=vector.tolist())
        for chunk, vector in zip(index.chunks, index.vectors, strict=True)
    ]


def _build_vector_index(index: DocIndex, store: StorageContext) -> VectorStoreIndex:
    return VectorStoreIndex(
        _nodes(index),
        storage_context=store,
        embed_model=MockEmbedding(embed_dim=index.vectors.shape[1]),
        show_progress=False,
    )


def persist_vector_index(index: DocIndex, directory: Path) -> None:
    """Persist the LlamaIndex vector store beside the unchanged experiment index format."""
    if index.chunks:
        store = StorageContext.from_defaults()
        _build_vector_index(index, store)
        store.persist(persist_dir=str(directory))


def load_vector_index(index: DocIndex) -> VectorStoreIndex | None:
    if not index.chunks:
        return None
    if index.storage_dir is None:
        return _build_vector_index(index, StorageContext.from_defaults())
    directory = Path(index.storage_dir) / INDEX_DIR
    if not directory.is_dir():
        persist_vector_index(index, directory)
    store = StorageContext.from_defaults(persist_dir=str(directory))
    return cast(
        VectorStoreIndex,
        load_index_from_storage(store, embed_model=MockEmbedding(embed_dim=index.vectors.shape[1])),
    )


class LlamaIndexVectorRetriever:
    def __init__(
        self,
        index: DocIndex,
        embedder: Embedder,
        tracker: Tracker,
        top_k: int,
    ) -> None:
        self._chunks = {chunk.id: chunk for chunk in index.chunks}
        self._index = load_vector_index(index)
        self._embedder = embedder
        self._tracker = tracker
        self._top_k = top_k

    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        if self._index is None:
            return []
        with self._tracker.stage("retrieve", question_id=question_id, top_k=self._top_k) as meta:
            query = self._embedder.embed([question])[0]
            bundle = QueryBundle(query_str=question, embedding=query.tolist())
            matches = self._index.as_retriever(similarity_top_k=self._top_k).retrieve(bundle)
            retrieved = []
            for match in matches:
                chunk = self._chunks.get(match.node.node_id)
                if chunk is None or match.score is None:
                    continue
                retrieved.append(
                    RetrievedChunk(chunk=chunk, score=float(match.score), rank=len(retrieved) + 1)
                )
            meta["hits"] = len(retrieved)
        return retrieved
