"""The interface configs B and C share. Both must return the same ``RetrievedChunk`` shape."""

from __future__ import annotations

from typing import Protocol

from ..types import RetrievedChunk


class Retriever(Protocol):
    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        """Return the best chunks for ``question``, ranked from 1."""
        ...
