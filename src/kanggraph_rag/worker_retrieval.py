"""Replaceable retrieval boundary for private worker requests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .types import NOT_ANSWERABLE
from .worker_storage import WorkerDocument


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


class KnowledgeGraphStrategyStub:
    """Fail closed until real KG retrieval can supply evidence-backed citations."""

    def answer(self, question: str, documents: Sequence[WorkerDocument]) -> WorkerAnswer:
        del question, documents
        return WorkerAnswer(answer=NOT_ANSWERABLE, citations=[])
