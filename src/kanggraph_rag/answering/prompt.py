"""The answer prompt. The model cites chunk IDs, and we map IDs to pages ourselves."""

from __future__ import annotations

from typing import Any

from ..types import NOT_ANSWERABLE, RetrievedChunk

SYSTEM_PROMPT = (
    "You answer questions about a document using only the excerpts provided. "
    "Each excerpt starts with an ID in square brackets. "
    "Cite every excerpt you rely on by writing its ID in square brackets, "
    "for example [abc123-p3-1]. "
    "Do not use outside knowledge. Be concise. "
    f"If the excerpts do not contain the answer, reply with exactly: {NOT_ANSWERABLE}"
)


def format_excerpt(item: RetrievedChunk) -> str:
    chunk = item.chunk
    return f"[{chunk.id}] (page {chunk.page}, {chunk.kind})\n{chunk.text}"


def build_messages(question: str, retrieved: list[RetrievedChunk]) -> list[dict[str, Any]]:
    excerpts = "\n\n".join(format_excerpt(r) for r in sorted(retrieved, key=lambda r: r.rank))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
    ]
