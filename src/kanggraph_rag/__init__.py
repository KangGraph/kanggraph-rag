"""KangGraph document-QA pipeline and experiment harness."""

from .types import NOT_ANSWERABLE, AskResult, BBox, Chunk, RetrievedChunk, ranked_pages

__version__ = "0.1.0"

__all__ = [
    "NOT_ANSWERABLE",
    "AskResult",
    "BBox",
    "Chunk",
    "RetrievedChunk",
    "ranked_pages",
]
