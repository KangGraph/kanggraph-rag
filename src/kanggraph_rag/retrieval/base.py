"""The interface configs B and C share. Both must return the same ``RetrievedChunk`` shape."""

from __future__ import annotations

from typing import Protocol

from ..types import RetrievedChunk


class Retriever(Protocol):
    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        """Return the best chunks for ``question``, ranked from 1."""
        ...


class PrecomputedRetriever:
    """Return an already computed ranking unchanged.

    Configuration C ranks graph nodes before it can read the crops those nodes name, so it
    retrieves once and hands that result in through this adapter: ``ask`` owns the prompt, the
    citation parsing and the budget, and nothing is retrieved or paid for twice.
    """

    def __init__(self, retrieved: list[RetrievedChunk]) -> None:
        self.retrieved = retrieved

    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        del question, question_id
        return self.retrieved
