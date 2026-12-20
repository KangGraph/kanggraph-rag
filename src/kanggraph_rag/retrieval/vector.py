"""Config B: plain vector search over the document's chunks."""

from __future__ import annotations

from typing import Any

from ..tracker import Tracker
from ..types import DocIndex, Embedder, RetrievedChunk

VECTOR_CANDIDATE_LIMIT = 50


class VectorRetriever:
    def __init__(self, index: DocIndex, embedder: Embedder, tracker: Tracker, top_k: int) -> None:
        self._index = index
        self._embedder = embedder
        self._tracker = tracker
        self._top_k = top_k
        self.trace: dict[str, Any] = {}

    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        with self._tracker.stage("retrieve", question_id=question_id, top_k=self._top_k) as meta:
            query = self._embedder.embed([question])[0]
            total = len(self._index.chunks)
            search_limit = min(total, max(self._top_k, VECTOR_CANDIDATE_LIMIT))
            all_hits = self._index.search(query, search_limit) if search_limit > 0 else []
            hits = all_hits[: self._top_k]
            meta["hits"] = len(hits)
            candidate_limit = min(total, VECTOR_CANDIDATE_LIMIT)
            candidates = [
                {
                    "chunk_id": self._index.chunks[index].id,
                    "page": self._index.chunks[index].page,
                    "kind": self._index.chunks[index].kind,
                    "rank": rank,
                    "score": float(score),
                }
                for rank, (index, score) in enumerate(all_hits[:candidate_limit], start=1)
            ]
            if total <= self._top_k:
                deeper = "none_available"
            elif len(candidates) < total:
                deeper = "included_truncated"
            else:
                deeper = "included_all"
            self.trace = {
                "method": "vector",
                "requested_top_k": self._top_k,
                "candidate_limit": candidate_limit,
                "chunks_total": total,
                "candidates": candidates,
                "truncated": len(candidates) < total,
                "beyond_top_k": len(candidates) > self._top_k,
                "deeper_ranks": deeper,
            }
        return [
            RetrievedChunk(chunk=self._index.chunks[i], score=score, rank=rank)
            for rank, (i, score) in enumerate(hits, start=1)
        ]
