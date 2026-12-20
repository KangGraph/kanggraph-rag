from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import count

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

from kanggraph_rag.types import DocumentAsset, DocumentInventory, InventoryBBox, InventoryTextBlock

KG = Namespace("https://kanggraph.example/ns#")
ID = "https://kanggraph.example/id/"

_CAPTION_LABEL = re.compile(r"^\s*(Figure|Fig\.|Table)\s+(\d+)", re.IGNORECASE)
_CAPTION_TEXT = re.compile(r"^\s*(Figure|Fig\.|Table)\s+\d+\s*[:.]", re.IGNORECASE)
_LABEL_ANY = re.compile(r"\b(Figure|Fig\.|Table)\s+(\d+)\b", re.IGNORECASE)
_ASSET_CLASSES = {
    "figure": KG.Figure,
    "image": KG.Image,
    "chart": KG.Chart,
    "diagram": KG.Diagram,
    "table": KG.Table,
}
# The inventory also keeps a text block for each table and picture. The DocumentAsset
# already represents those, so only text-like blocks become kg:TextBlock.
_NON_TEXT_BLOCKS = {"table", "image", "figure", "chart", "diagram", "picture"}
_EDGES = {"mentions": KG.mentions, "depicts": KG.depicts, "explains": KG.explains}


@dataclass(frozen=True)
class Claim:
    """One extracted edge and where it came from, the shape K3 would produce.

    References are ``block:p<page>-<index>``, ``asset:<asset_id>`` or ``entity:<slug>``.
    """

    subject: str
    predicate: str
    object: str
    page: int
    source: str
    snippet: str
    method: str = "llm-extraction"
    model_id: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class SameAs:
    """This document's entity names the same thing as an entity of an earlier document."""

    slug: str
    other_doc_id: str
    other_slug: str
    confidence: float
    method: str
    snippet: str
    model_id: str | None = None


@dataclass
class Semantic:
    entities: dict[str, str] = field(default_factory=dict)
    claims: list[Claim] = field(default_factory=list)
    same_as: list[SameAs] = field(default_factory=list)


def doc_iri(doc_id: str) -> URIRef:
    return URIRef(f"{ID}doc/{doc_id}")


def graph_iri(doc_id: str) -> URIRef:
    return URIRef(f"{ID}graph/{doc_id}")


def page_iri(doc_id: str, page: int) -> URIRef:
    return URIRef(f"{ID}doc/{doc_id}/page/{page}")


def section_iri(doc_id: str, index: int) -> URIRef:
    return URIRef(f"{ID}doc/{doc_id}/section/{index}")


def block_iri(doc_id: str, block_id: str) -> URIRef:
    return URIRef(f"{ID}doc/{doc_id}/block/{block_id}")


def asset_iri(doc_id: str, asset_id: str) -> URIRef:
    return URIRef(f"{ID}doc/{doc_id}/asset/{asset_id}")


def entity_iri(doc_id: str, slug: str) -> URIRef:
    return URIRef(f"{ID}doc/{doc_id}/entity/{slug}")


def ref_iri(doc_id: str, ref: str) -> URIRef:
    kind, _, key = ref.partition(":")
    makers = {"block": block_iri, "asset": asset_iri, "entity": entity_iri}
    if kind not in makers or not key:
        raise ValueError(f"bad reference {ref!r}")
    return makers[kind](doc_id, key)


def _decimal(value: float, places: int) -> Literal:
    # Canonical xsd:decimal form, so every store prints the same text for the value.
    text = f"{value:.{places}f}".rstrip("0")
    return Literal(Decimal(text + "0" if text.endswith(".") else text))


def _points(value: float) -> Literal:
    return _decimal(value, 2)


def _score(value: float) -> Literal:
    return _decimal(value, 3)


def _label(word: str, number: str) -> str:
    return f"{'Table' if word.lower() == 'table' else 'Figure'} {number}"


def _add_bbox(g: Graph, node: URIRef, bbox: InventoryBBox | None) -> None:
    if bbox is None:
        return
    for name in ("x0", "y0", "x1", "y1"):
        g.add((node, KG[f"bbox{name.upper()}"], _points(getattr(bbox, name))))


class _Evidence:
    def __init__(self, g: Graph, doc_id: str) -> None:
        self.g, self.doc_id, self.ids = g, doc_id, count(1)

    def add(
        self,
        s: URIRef,
        p: URIRef,
        o: URIRef,
        *,
        method: str,
        snippet: str,
        page: int | None = None,
        source: URIRef | None = None,
        model_id: str | None = None,
        confidence: float | None = None,
    ) -> URIRef:
        g = self.g
        node = URIRef(f"{ID}doc/{self.doc_id}/evidence/{next(self.ids)}")
        g.add((node, RDF.type, KG.Evidence))
        g.add((node, RDF.subject, s))
        g.add((node, RDF.predicate, p))
        g.add((node, RDF.object, o))
        g.add((node, KG.inDocument, doc_iri(self.doc_id)))
        g.add((node, KG.method, Literal(method)))
        g.add((node, KG.snippet, Literal(snippet[:280])))
        if page is not None:
            g.add((node, KG.onPage, page_iri(self.doc_id, page)))
        if source is not None:
            g.add((node, KG.source, source))
        if model_id is not None:
            g.add((node, KG.modelId, Literal(model_id)))
        if confidence is not None:
            g.add((node, KG.confidence, _score(confidence)))
        return node


def _page_items(
    blocks: list[InventoryTextBlock], assets: list[DocumentAsset]
) -> list[tuple[str, InventoryTextBlock | DocumentAsset]]:
    """Text blocks in inventory order, with each asset placed before the first block below it."""
    items: list[tuple[str, InventoryTextBlock | DocumentAsset]] = [
        (f"{i}", b) for i, b in enumerate(blocks) if b.kind.lower() not in _NON_TEXT_BLOCKS
    ]
    for asset in sorted(assets, key=lambda a: a.bbox.y0 if a.bbox else float("inf")):
        position = len(items)
        if asset.bbox is not None:
            for i, (_, item) in enumerate(items):
                box = item.bbox
                if isinstance(item, InventoryTextBlock) and box and box.y0 > asset.bbox.y0:
                    position = i
                    break
        items.insert(position, (asset.asset_id, asset))
    return items


def build_document_graph(inventory: DocumentInventory, semantic: Semantic | None = None) -> Graph:
    """One document as an RDF graph, meant to be stored in its own named graph."""
    semantic = semantic or Semantic()
    d = inventory.doc_id
    g = Graph()
    g.bind("kg", KG)
    evidence = _Evidence(g, d)
    doc = doc_iri(d)

    g.add((doc, RDF.type, KG.Document))
    g.add((doc, KG.docId, Literal(d)))
    g.add((doc, KG.sha256, Literal(inventory.sha256)))
    g.add((doc, KG.filename, Literal(inventory.filename)))
    g.add((doc, KG.numPages, Literal(inventory.num_pages)))
    g.add((doc, KG.parser, Literal(inventory.parser_identity)))

    levels = [(s.page_number, s.title, s.level) for s in inventory.sections]
    labels: dict[str, URIRef] = {}
    stack: list[tuple[int, URIRef]] = []
    sections = count(1)
    text_blocks: list[tuple[int, URIRef, str]] = []

    for page in inventory.pages:
        page_node = page_iri(d, page.page_number)
        g.add((doc, KG.contains, page_node))
        g.add((page_node, RDF.type, KG.Page))
        g.add((page_node, KG.pageNumber, Literal(page.page_number)))
        if page.width_points:
            g.add((page_node, KG.pageWidth, _points(page.width_points)))
        if page.height_points:
            g.add((page_node, KG.pageHeight, _points(page.height_points)))

        on_page = [a for a in inventory.assets if a.page_number == page.page_number]
        for order, (key, item) in enumerate(_page_items(page.blocks, on_page)):
            if isinstance(item, DocumentAsset):
                node = asset_iri(d, item.asset_id)
                g.add((node, RDF.type, _ASSET_CLASSES[item.type]))
                g.add((node, KG.assetId, Literal(item.asset_id)))
                text = item.caption or (item.table.markdown if item.table else None)
                if text:
                    g.add((node, KG.text, Literal(text)))
                if item.source_caption:
                    g.add((node, KG.sourceCaption, Literal(item.source_caption)))
                    match = _CAPTION_LABEL.match(item.source_caption)
                    if match:
                        label = _label(*match.groups())
                        g.add((node, KG.label, Literal(label)))
                        labels[label] = node
            else:
                block_id = f"p{page.page_number}-{key}"
                node = block_iri(d, block_id)
                g.add((node, RDF.type, KG.TextBlock))
                g.add((node, KG.blockId, Literal(block_id)))
                g.add((node, KG.blockKind, Literal(item.kind)))
                g.add((node, KG.text, Literal(item.text)))
                if item.kind.lower() == "heading":
                    level = next(
                        (lv for p, t, lv in levels if p == page.page_number and t == item.text),
                        1,
                    )
                    while stack and stack[-1][0] >= level:
                        stack.pop()
                    section = section_iri(d, next(sections))
                    g.add((stack[-1][1] if stack else doc, KG.contains, section))
                    g.add((section, RDF.type, KG.Section))
                    g.add((section, KG.title, Literal(item.text)))
                    g.add((section, KG.level, Literal(level)))
                    stack.append((level, section))
                else:
                    text_blocks.append((page.page_number, node, item.text))
            g.add((page_node, KG.contains, node))
            g.add((node, KG.readingOrder, Literal(order)))
            _add_bbox(g, node, item.bbox)
            # A section runs on across page breaks until the next heading.
            if stack:
                g.add((stack[-1][1], KG.contains, node))

    for page_number, node, text in text_blocks:
        if _CAPTION_TEXT.match(text):
            continue
        for word, number in _LABEL_ANY.findall(text):
            label = _label(word, number)
            target = labels.get(label)
            if target is None:
                continue
            edge = KG.refersToTable if label.startswith("Table") else KG.refersToFigure
            g.add((node, edge, target))
            evidence.add(
                node,
                edge,
                target,
                method="label-regex",
                snippet=text,
                page=page_number,
                source=node,
            )

    for slug, name in semantic.entities.items():
        entity = entity_iri(d, slug)
        g.add((entity, RDF.type, KG.Entity))
        g.add((entity, RDFS.label, Literal(name)))
        g.add((entity, KG.inDocument, doc))

    per_source: dict[str, set[str]] = {}
    for claim in semantic.claims:
        s, o = ref_iri(d, claim.subject), ref_iri(d, claim.object)
        edge = _EDGES[claim.predicate]
        g.add((s, edge, o))
        evidence.add(
            s,
            edge,
            o,
            method=claim.method,
            snippet=claim.snippet,
            page=claim.page,
            source=ref_iri(d, claim.source),
            model_id=claim.model_id,
            confidence=claim.confidence,
        )
        if claim.predicate in ("mentions", "depicts") and claim.object.startswith("entity:"):
            per_source.setdefault(claim.subject, set()).add(claim.object)

    pages_of = {c.subject: c.page for c in semantic.claims}
    for source, refs in sorted(per_source.items()):
        ordered = sorted(refs)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                ea, eb = ref_iri(d, a), ref_iri(d, b)
                g.add((ea, KG.coOccursWith, eb))
                g.add((eb, KG.coOccursWith, ea))
                evidence.add(
                    ea,
                    KG.coOccursWith,
                    eb,
                    method="co-occurrence",
                    snippet=f"{a} and {b} in {source}",
                    page=pages_of[source],
                    source=ref_iri(d, source),
                )

    for link in semantic.same_as:
        here, there = entity_iri(d, link.slug), entity_iri(link.other_doc_id, link.other_slug)
        g.add((here, KG.sameAs, there))
        evidence.add(
            here,
            KG.sameAs,
            there,
            method=link.method,
            snippet=link.snippet,
            model_id=link.model_id,
            confidence=link.confidence,
        )
    return g
