"""The answer prompt. The model cites chunk IDs, and we map IDs to pages ourselves."""

from __future__ import annotations

import base64
from collections.abc import Sequence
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


def build_messages(
    question: str,
    retrieved: list[RetrievedChunk],
    images: Sequence[tuple[str, bytes, str]] | None = None,
) -> list[dict[str, Any]]:
    """The answer messages; ``images`` are the original crops of cited excerpts, in rank order.

    ``images`` is ``(chunk_id, data, media type)``. With no images the messages are exactly the
    text-only ones every earlier caller sends, so Configuration B is unaffected by this parameter.
    A crop is a message content part, so the model sees the figure itself and still cites the chunk
    ID its excerpt carries.
    """
    excerpts = "\n\n".join(format_excerpt(r) for r in sorted(retrieved, key=lambda r: r.rank))
    prompt = f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"
    if not images:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "Original images of these excerpts, in the order given:"},
    ]
    for chunk_id, data, media_type in images:
        encoded = base64.b64encode(data).decode("ascii")
        content.append({"type": "text", "text": f"[{chunk_id}] original image"})
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}}
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
