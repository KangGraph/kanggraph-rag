"""Merge Docling's small items into chunks worth embedding and citing.

Docling emits one item per paragraph, list item or header, so many are a single line.
Embedding those alone retrieves poorly and gives the answer model almost no context.
"""

from __future__ import annotations

from collections import Counter

from ..types import BBox, Chunk


def _union(boxes: list[BBox]) -> BBox | None:
    if not boxes:
        return None
    return BBox(
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
    )


def merge_chunks(chunks: list[Chunk], max_chars: int) -> list[Chunk]:
    """Merge consecutive same-page text chunks up to ``max_chars``, renumbering the IDs.

    Tables stay on their own. A single item longer than ``max_chars`` is kept whole.
    """
    merged: list[Chunk] = []
    per_page: Counter[int] = Counter()
    group: list[Chunk] = []
    size = 0

    def flush() -> None:
        nonlocal size
        if not group:
            return
        first = group[0]
        index = per_page[first.page]
        per_page[first.page] += 1
        merged.append(
            Chunk(
                id=f"{first.doc_id}-p{first.page}-{index}",
                doc_id=first.doc_id,
                page=first.page,
                kind=first.kind,
                text="\n".join(c.text for c in group),
                bbox=_union([c.bbox for c in group if c.bbox is not None]),
                page_width=first.page_width,
                page_height=first.page_height,
            )
        )
        group.clear()
        size = 0

    for chunk in chunks:
        if chunk.kind != "text":
            flush()
            group.append(chunk)
            flush()
            continue
        if group and (group[0].page != chunk.page or size + 1 + len(chunk.text) > max_chars):
            flush()
        size += len(chunk.text) + (1 if group else 0)
        group.append(chunk)
    flush()
    return merged
