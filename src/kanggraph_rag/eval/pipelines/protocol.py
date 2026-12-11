from typing import Protocol

from kanggraph_rag.eval.schemas import Document, PipelineRequest, PipelineResult, Usage


class Pipeline(Protocol):
    mode: str
    supports_retrieval: bool

    def prepare(self, documents: list[Document]) -> list[Usage]: ...

    def answer(self, request: PipelineRequest) -> PipelineResult: ...


class StageError(Exception):
    """An adapter must attach usage for paid calls even when a stage fails."""

    def __init__(self, message, usage=None, *, retryable=False):
        super().__init__(message)
        self.usage = usage or []
        # A transient failure can clear on its own; the shared retry policy reads this flag.
        self.retryable = retryable
