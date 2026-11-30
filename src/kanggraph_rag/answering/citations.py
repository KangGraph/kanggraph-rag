"""Turn the model's bracketed chunk IDs into cited chunks and pages.

Only IDs that were really in the context count. A made-up ID, or a page number the model
wrote itself, never becomes a citation.
"""

from __future__ import annotations

import re

from ..types import NOT_ANSWERABLE

_BRACKETS = re.compile(r"\[([^\[\]]+)\]")
_SEPARATORS = re.compile(r"[,;\s]+")


def parse_citations(answer: str, context_pages: dict[str, int]) -> tuple[list[str], list[int]]:
    """Return ``(cited chunk IDs in order of first mention, sorted unique pages)``."""
    ids: list[str] = []
    for group in _BRACKETS.findall(answer):
        for token in _SEPARATORS.split(group.strip()):
            if token in context_pages and token not in ids:
                ids.append(token)
    return ids, sorted({context_pages[i] for i in ids})


def is_not_answerable(answer: str) -> bool:
    return answer.strip().strip(".").strip().casefold() == NOT_ANSWERABLE.casefold()
