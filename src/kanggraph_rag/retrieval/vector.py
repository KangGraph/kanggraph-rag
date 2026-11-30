"""Config B: plain vector search over the document's chunks."""

from __future__ import annotations

from ..tracker import Tracker
from ..types import DocIndex, Embedder, RetrievedChunk


class VectorRetriever:
    def __init__(self, index: DocIndex, embedder: Embedder, tracker: Tracker, top_k: int) -> None:
        self._index = index
        self._embedder = embedder
        self._tracker = tracker
        self._top_k = top_k

    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        with self._tracker.stage("retrieve", question_id=question_id, top_k=self._top_k) as meta:
            query = self._embedder.embed([question])[0]
            hits = self._index.search(query, self._top_k)
            meta["hits"] = len(hits)
        return [
            RetrievedChunk(chunk=self._index.chunks[i], score=score, rank=rank)
            for rank, (i, score) in enumerate(hits, start=1)
        ]
