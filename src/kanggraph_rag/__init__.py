"""KangGraph document-QA pipeline and experiment harness (KAN-6)."""

import sys

from .types import NOT_ANSWERABLE, AskResult, BBox, Chunk, RetrievedChunk, ranked_pages

__all__ = ["NOT_ANSWERABLE", "AskResult", "BBox", "Chunk", "RetrievedChunk", "ranked_pages", "main"]


def main() -> int:
    print("kanggraph-rag: the ask command is not implemented yet (KAN-6 in progress).", file=sys.stderr)
    return 2
