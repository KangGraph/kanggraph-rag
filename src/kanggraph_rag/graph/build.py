"""Build one document's Turtle graph from the shared inventory, without a model call.

Two parser defects are compensated here rather than in ``parsing/inventory.py``: sections restart
on every page there, so membership is rebuilt from the section headings and the reading order of
each page's blocks; and a table or figure also appears as a page block with the same bbox, so the
asset is emitted once and that block is skipped.

With a ``semantic`` payload (KAN-15) the same call also emits that document's entities, its
extracted edges and one ``kg:Evidence`` node per edge. Validating the payload's IRIs here is what
keeps one document's graph from naming another document's nodes.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyoxigraph import Literal, NamedNode, RdfFormat, Triple, serialize

from ..types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventorySection,
    InventoryTextBlock,
)
from ..worker_storage import chunks_from_inventory
from . import ontology as kg

if TYPE_CHECKING:
    # ``semantic`` builds the payload and needs this module's IRI scheme, so only the type is
    # imported here; the payload is a validated Pydantic model, and this module reads its fields.
    from .semantic import SemanticPayload

_DOC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_HEADING_KINDS = {"heading", "title", "section_header"}
_CAPTION = re.compile(r"^\s*(?:fig(?:ure)?|tab(?:le)?)\.?\s*\d+\s*(?:[.:]|$)", re.IGNORECASE)
_DECLARED = re.compile(r"^\s*(fig(?:ure)?|tab(?:le)?)\.?\s*(\d+)\b", re.IGNORECASE)
_REFERENCE = re.compile(r"\b(fig(?:ure)?|tab(?:le)?)\.?\s*(\d+)\b", re.IGNORECASE)
_NO_BBOX = float("inf")


def document_iri(doc_id: str) -> str:
    if not _DOC_ID.fullmatch(doc_id):
        raise ValueError("document id must be a safe IRI path segment")
    return f"{kg.DOCUMENT_BASE}{doc_id}/"


def build_turtle(
    inventory: DocumentInventory, owner_id: str, semantic: SemanticPayload | None = None
) -> str:
    """Return the document's single-graph Turtle; rebuilding the same input is identical."""
    base = document_iri(inventory.doc_id)
    if semantic is not None:
        _validate_semantic(inventory, base, semantic)
    triples: list[Triple] = []

    def add(subject: str, predicate: str, obj: NamedNode | Literal) -> None:
        triples.append(Triple(NamedNode(subject), NamedNode(predicate), obj))

    def add_owner(subject: str) -> None:
        # KAN-16 scopes on these; recording them now costs two triples per node.
        add(subject, kg.OWNER_ID, Literal(owner_id))
        add(subject, kg.DOC_ID, Literal(inventory.doc_id))

    add(base, kg.RDF_TYPE, NamedNode(kg.DOCUMENT))
    add(base, kg.SHA256, Literal(inventory.sha256))
    add(base, kg.FILENAME, Literal(inventory.filename))
    add(base, kg.NUM_PAGES, _integer(inventory.num_pages))
    add(base, kg.PARSER, Literal(inventory.parser_identity))
    add_owner(base)

    stack = _section_layout(inventory)
    section_iris = [f"{base}section/{ordinal}" for ordinal in range(1, len(stack.sections) + 1)]
    for ordinal, section in enumerate(stack.sections):
        iri = section_iris[ordinal]
        add(iri, kg.RDF_TYPE, NamedNode(kg.SECTION))
        add(iri, kg.TITLE, Literal(section.title))
        add(iri, kg.LEVEL, _integer(section.level))
        add_owner(iri)
        parent = stack.parent[ordinal]
        add(base if parent is None else section_iris[parent], kg.CONTAINS, NamedNode(iri))
        for page_number in stack.pages[ordinal]:
            add(iri, kg.CONTAINS, NamedNode(f"{base}page/{page_number}"))

    for page in inventory.pages:
        iri = f"{base}page/{page.page_number}"
        add(iri, kg.RDF_TYPE, NamedNode(kg.PAGE))
        add(iri, kg.PAGE_NUMBER, _integer(page.page_number))
        if page.width_points is not None:
            add(iri, kg.PAGE_WIDTH, _decimal(page.width_points))
        if page.height_points is not None:
            add(iri, kg.PAGE_HEIGHT, _decimal(page.height_points))
        add_owner(iri)
        add(base, kg.CONTAINS, NamedNode(iri))

    chunks = chunks_from_inventory(inventory)
    page_chunks = {chunk.page: chunk.id for chunk in chunks if chunk.asset_id is None}
    asset_chunks = {chunk.asset_id: chunk.id for chunk in chunks if chunk.asset_id is not None}
    asset_boxes = {
        (asset.page_number, asset.bbox) for asset in inventory.assets if asset.bbox is not None
    }
    order = _reading_order(inventory, asset_boxes)

    for page in inventory.pages:
        number = page.page_number
        for index, block in enumerate(page.blocks):
            if (number, block.bbox) in asset_boxes:
                continue
            iri = f"{base}block/p{number}-{index}"
            add(iri, kg.RDF_TYPE, NamedNode(kg.TEXT_BLOCK))
            add(iri, kg.BLOCK_ID, Literal(f"p{number}-{index}"))
            add(iri, kg.BLOCK_KIND, Literal(block.kind))
            add(iri, kg.TEXT, Literal(block.text))
            add(iri, kg.READING_ORDER, _integer(order["block", number, index]))
            chunk = page_chunks.get(number)
            if chunk is not None:
                add(iri, kg.CHUNK_ID, Literal(chunk))
            add_owner(iri)
            add(f"{base}page/{number}", kg.CONTAINS, NamedNode(iri))

    for asset in inventory.assets:
        iri = _asset_iri(base, asset)
        add(iri, kg.RDF_TYPE, NamedNode(kg.ASSET_CLASSES[asset.type]))
        add(iri, kg.ASSET_ID, Literal(asset.asset_id))
        add(iri, kg.PAGE_NUMBER, _integer(asset.page_number))
        add(iri, kg.READING_ORDER, _integer(order["asset", asset.asset_id]))
        if asset.source_caption:
            add(iri, kg.SOURCE_CAPTION, Literal(asset.source_caption))
        if asset.object_key:
            add(iri, kg.OBJECT_KEY, Literal(asset.object_key))
        if asset.bbox is not None:
            for predicate, value in (
                (kg.BBOX_X0, asset.bbox.x0),
                (kg.BBOX_Y0, asset.bbox.y0),
                (kg.BBOX_X1, asset.bbox.x1),
                (kg.BBOX_Y1, asset.bbox.y1),
            ):
                add(iri, predicate, _decimal(value))
        chunk = asset_chunks.get(asset.asset_id)
        if chunk is not None:
            add(iri, kg.CHUNK_ID, Literal(chunk))
        add_owner(iri)
        add(f"{base}page/{asset.page_number}", kg.CONTAINS, NamedNode(iri))

    for block_iri, predicate, target_iri in _reference_edges(inventory, base, asset_boxes):
        add(block_iri, predicate, NamedNode(target_iri))

    if semantic is not None:
        _add_semantics(add, add_owner, base, semantic)

    # A page block and its asset can both name one target; a graph is a set, so drop repeats.
    unique = {(triple.subject, triple.predicate, triple.object): triple for triple in triples}
    output = serialize(unique.values(), format=RdfFormat.TURTLE, prefixes={"kg": kg.KG})
    assert output is not None
    return output.decode("utf-8")


def _validate_semantic(inventory: DocumentInventory, base: str, semantic: SemanticPayload) -> None:
    """Refuse any node this document does not own, and any page it does not have."""
    for entity in semantic.entities:
        if not entity.iri.startswith(f"{base}entity/"):
            raise ValueError("semantic entity IRI is outside this document")
    for edge in semantic.edges:
        if edge.predicate not in kg.EXTRACTED_PREDICATES:
            raise ValueError("semantic edge predicate is not an extracted relation")
        if not edge.subject.startswith(base):
            raise ValueError("semantic edge subject is outside this document")
        # ``sameAs`` is the one edge whose object is another document's entity by design.
        if edge.predicate != kg.SAME_AS and not edge.object.startswith(base):
            raise ValueError("semantic edge object is outside this document")
        if not 1 <= edge.evidence.page <= inventory.num_pages:
            raise ValueError("semantic edge evidence names a page outside the document")
    for subject, obj in semantic.co_occurrences:
        if not (subject.startswith(base) and obj.startswith(base)):
            raise ValueError("co-occurrence names an entity outside this document")


def _add_semantics(add, add_owner, base: str, semantic: SemanticPayload) -> None:
    """Every extracted edge is written directly and described by exactly one evidence node."""
    for entity in semantic.entities:
        add(entity.iri, kg.RDF_TYPE, NamedNode(kg.ENTITY))
        add(entity.iri, kg.LABEL, Literal(entity.label))
        add(entity.iri, kg.NORMALIZED_NAME, Literal(entity.normalized_name))
        for alias in entity.aliases:
            add(entity.iri, kg.ALIAS, Literal(alias))
        add_owner(entity.iri)

    for ordinal, edge in enumerate(semantic.edges, start=1):
        add(edge.subject, edge.predicate, NamedNode(edge.object))
        evidence = f"{base}evidence/{ordinal}"
        add(evidence, kg.RDF_TYPE, NamedNode(kg.EVIDENCE))
        add(evidence, kg.RDF_SUBJECT, NamedNode(edge.subject))
        add(evidence, kg.RDF_PREDICATE, NamedNode(edge.predicate))
        add(evidence, kg.RDF_OBJECT, NamedNode(edge.object))
        add(evidence, kg.IN_DOCUMENT, NamedNode(base))
        add(evidence, kg.ON_PAGE, NamedNode(f"{base}page/{edge.evidence.page}"))
        add(evidence, kg.SOURCE, Literal(edge.evidence.source))
        if edge.evidence.snippet:
            add(evidence, kg.SNIPPET, Literal(edge.evidence.snippet))
        add(evidence, kg.METHOD, Literal(edge.evidence.method))
        if edge.evidence.model_id:
            add(evidence, kg.MODEL_ID, Literal(edge.evidence.model_id))
        add(evidence, kg.CONFIDENCE, _decimal(edge.evidence.confidence))
        add_owner(evidence)

    for subject, obj in semantic.co_occurrences:
        add(subject, kg.CO_OCCURS_WITH, NamedNode(obj))


def _asset_iri(base: str, asset: DocumentAsset) -> str:
    return f"{base}asset/{asset.asset_id}"


def _integer(value: int) -> Literal:
    return Literal(str(value), datatype=NamedNode(kg.XSD_INTEGER))


def _decimal(value: float) -> Literal:
    return Literal(f"{value:.4f}", datatype=NamedNode(kg.XSD_DECIMAL))


def _squashed(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class _SectionLayout:
    """Section membership and nesting rebuilt across page boundaries."""

    sections: list[InventorySection]
    parent: list[int | None]
    pages: list[list[int]]


class _SectionStack:
    def __init__(self, sections: list[InventorySection]) -> None:
        self.sections = sections
        self._parent: list[int | None] = [None] * len(sections)
        self._pages: list[list[int]] = [[] for _ in sections]
        self._open: list[int] = []
        self._next = 0

    @property
    def pending_page(self) -> int:
        return (
            self.sections[self._next].page_number
            if self._next < len(self.sections)
            else sys.maxsize
        )

    def heading_matches(self, page_number: int, block: InventoryTextBlock) -> bool:
        if self._next >= len(self.sections):
            return False
        section = self.sections[self._next]
        return (
            block.kind.strip().lower() in _HEADING_KINDS
            and section.page_number == page_number
            and _squashed(block.text) == _squashed(section.title)
        )

    def start(self, page_number: int) -> None:
        ordinal = self._next
        while self._open and self.sections[self._open[-1]].level >= self.sections[ordinal].level:
            self._open.pop()
        self._parent[ordinal] = self._open[-1] if self._open else None
        self._open.append(ordinal)
        self._next += 1
        self._pages[ordinal].append(page_number)

    def visit(self, page_number: int) -> None:
        for ordinal in self._open:
            if self._pages[ordinal][-1] != page_number:
                self._pages[ordinal].append(page_number)

    def layout(self) -> _SectionLayout:
        return _SectionLayout(self.sections, self._parent, self._pages)


def _section_layout(inventory: DocumentInventory) -> _SectionLayout:
    stack = _SectionStack(inventory.sections)
    for page in inventory.pages:
        number = page.page_number
        # A heading the parser never emitted as a block still starts at its page.
        while stack.pending_page < number:
            stack.start(number)
        for block in page.blocks:
            if stack.heading_matches(number, block):
                stack.start(number)
            stack.visit(number)
    return stack.layout()


def _reading_order(
    inventory: DocumentInventory, asset_boxes: set[tuple[int, InventoryBBox]]
) -> dict[tuple[object, ...], int]:
    """Blocks and assets interleaved by page and top edge, so a page listing reads in order."""
    entries: list[tuple[int, float, int, tuple[object, ...]]] = []
    for page in inventory.pages:
        for index, block in enumerate(page.blocks):
            if (page.page_number, block.bbox) in asset_boxes:
                continue
            top = block.bbox.y0 if block.bbox is not None else _NO_BBOX
            key = ("block", page.page_number, index)
            entries.append((page.page_number, top, len(entries), key))
        for asset in inventory.assets:
            if asset.page_number != page.page_number:
                continue
            top = asset.bbox.y0 if asset.bbox is not None else _NO_BBOX
            key = ("asset", asset.asset_id)
            entries.append((page.page_number, top, len(entries), key))
    entries.sort()
    return {entry[3]: position for position, entry in enumerate(entries, start=1)}


def _declared_numbers(assets: list[DocumentAsset], label: str) -> dict[int, DocumentAsset]:
    """The number an asset states about itself, e.g. ``Table 2: ...`` in its own caption."""
    numbers: dict[int, DocumentAsset] = {}
    for asset in assets:
        for text in (asset.source_caption, asset.caption):
            match = _DECLARED.match(text or "")
            if match and match.group(1).lower().startswith(label[0]):
                numbers.setdefault(int(match.group(2)), asset)
                break
    return numbers


def _reference_edges(
    inventory: DocumentInventory,
    base: str,
    asset_boxes: set[tuple[int, InventoryBBox]],
) -> list[tuple[str, str, str]]:
    """``block refersToFigure|refersToTable asset`` edges for textual references in the text.

    An asset answers to the number its own caption states; otherwise references are matched to
    assets of that kind in reading order, which is a guess the PR records as a known limitation.
    """
    figures = [asset for asset in inventory.assets if asset.type != "table"]
    tables = [asset for asset in inventory.assets if asset.type == "table"]
    declared = {
        "f": _declared_numbers(figures, "figure"),
        "t": _declared_numbers(tables, "table"),
    }
    edges: list[tuple[str, str, str]] = []
    for page in inventory.pages:
        number = page.page_number
        for index, block in enumerate(page.blocks):
            if (number, block.bbox) in asset_boxes or _CAPTION.match(block.text):
                continue
            for label, digits in _REFERENCE.findall(block.text):
                kind = "f" if label.lower().startswith("f") else "t"
                candidates = figures if kind == "f" else tables
                target = declared[kind].get(int(digits))
                if target is None and 0 < int(digits) <= len(candidates):
                    target = candidates[int(digits) - 1]
                if target is None:
                    continue
                predicate = kg.REFERS_TO_FIGURE if kind == "f" else kg.REFERS_TO_TABLE
                source = f"{base}block/p{number}-{index}"
                edges.append((source, predicate, _asset_iri(base, target)))
    return edges
