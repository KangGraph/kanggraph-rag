"""Turn extraction results into entities, semantic edges and their evidence nodes.

Entities are per document and identified *inside* one document by their deterministic normalised
name. Two documents are linked only by an explicit ``kg:sameAs`` edge between two entities of the
same owner whose normalised names are equal, and that edge is written once, in the graph of the
document added later, with its own evidence node. No embeddings, no fuzzy matching and no model
take part in that decision; ownership is filtered in code here, never in a prompt.

A ``coOccursWith`` pair is derived from two entities extracted from the same unit, where each
mention carries its own evidence and the pair adds none: it cannot exist without one of its
mentions, and one node per pair would multiply a dense document's triples past the store's cap for
no new fact.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pyoxigraph import RdfFormat, parse

from ..types import DocumentInventory
from . import ontology as kg
from .build import document_iri
from .extract import (
    METHOD,
    DocumentExtraction,
    UnitExtraction,
    normalise_name,
    slug_for,
)

MAX_CO_OCCURRENCES = 20_000
"""Directed derived pairs written for one document; a denser document keeps the first pairs."""

LINK_METHOD = "exact-normalised-name"
"""Evidence method of a ``sameAs`` edge: deterministic name equality, not a model's judgement."""


class SemanticEntity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    iri: str
    label: str
    normalized_name: str
    aliases: tuple[str, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)


class SemanticEvidence(BaseModel):
    """Why an extracted edge is asserted: the unit it came from and who read that unit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page: int = Field(ge=1)
    source: Literal["text", "visual", "normalizedName"]
    snippet: str = ""
    method: str = METHOD
    model_id: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class SemanticEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subject: str
    predicate: str
    object: str
    evidence: SemanticEvidence


class SemanticPayload(BaseModel):
    """One document's semantic layer, ready for ``build_turtle`` to validate and serialize."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entities: tuple[SemanticEntity, ...] = ()
    edges: tuple[SemanticEdge, ...] = ()
    co_occurrences: tuple[tuple[str, str], ...] = ()
    skipped_co_occurrences: int = 0


class EntityRef(BaseModel):
    """One entity of an already stored document, as the cross-document index sees it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_iri: str
    entity_iri: str
    normalized_name: str


def entity_iri(inventory: DocumentInventory, slug: str) -> str:
    return f"{document_iri(inventory.doc_id)}entity/{slug}"


def _unit_iri(inventory: DocumentInventory, unit: UnitExtraction) -> str:
    return f"{document_iri(inventory.doc_id)}{unit.unit}"


def _merge(
    extraction: DocumentExtraction,
) -> list[tuple[str, str, str, list[str], float, UnitExtraction]]:
    """Entities by normalised name in first-appearance order, each with its slug and confidence."""
    merged: dict[str, tuple[str, list[str], float, UnitExtraction]] = {}
    taken: set[str] = set()
    order: list[tuple[str, str]] = []
    for unit in extraction.units:
        for entity in unit.entities:
            normalized = normalise_name(entity.name)
            if not normalized:
                continue
            aliases = [text.strip() for text in entity.aliases if normalise_name(text)]
            current = merged.get(normalized)
            if current is None:
                slug = slug_for(normalized, taken)
                taken.add(slug)
                merged[normalized] = (slug, aliases, entity.confidence, unit)
                order.append((normalized, slug))
                continue
            slug, known_aliases, confidence, first = current
            merged[normalized] = (
                slug,
                _unique(known_aliases + aliases, normalized),
                max(confidence, entity.confidence),
                first,
            )
    return [
        (
            normalized,
            slug,
            _label(merged[normalized][3], normalized),
            _unique(merged[normalized][1], normalized),
            merged[normalized][2],
            merged[normalized][3],
        )
        for normalized, slug in order
    ]


def _label(unit: UnitExtraction, normalized: str) -> str:
    """The first surface form this document used for the entity, which is its human label."""
    for entity in unit.entities:
        if normalise_name(entity.name) == normalized:
            return entity.name.strip()
    return normalized


def _unique(values: Iterable[str], normalized_name: str) -> list[str]:
    seen = {normalized_name}
    keep: list[str] = []
    for value in values:
        key = normalise_name(value)
        if key and key not in seen:
            seen.add(key)
            keep.append(value)
    return keep


def semantic_payload(
    inventory: DocumentInventory, extraction: DocumentExtraction
) -> SemanticPayload:
    """Write every extracted relation as an edge plus evidence; derive co-occurrence from them."""
    entities: list[SemanticEntity] = []
    iri_by_name: dict[str, str] = {}
    for normalized, slug, label, aliases, confidence, _ in _merge(extraction):
        iri = entity_iri(inventory, slug)
        iri_by_name[normalized] = iri
        entities.append(
            SemanticEntity(
                iri=iri,
                label=label,
                normalized_name=normalized,
                aliases=tuple(aliases),
                confidence=confidence,
            )
        )

    edges: list[SemanticEdge] = []
    for unit in extraction.units:
        subject = _unit_iri(inventory, unit)
        for entity in unit.entities:
            iri = iri_by_name.get(normalise_name(entity.name))
            if iri is None:
                continue
            evidence = SemanticEvidence(
                page=unit.page,
                source="text" if unit.kind == "text" else "visual",
                snippet=unit.excerpt,
                model_id=unit.model_id,
                confidence=entity.confidence,
            )
            predicates = [kg.DEPICTS] if unit.kind == "visual" else [kg.MENTIONS]
            if unit.kind == "text" and entity.explained:
                predicates.append(kg.EXPLAINS)
            edges.extend(
                SemanticEdge(subject=subject, predicate=predicate, object=iri, evidence=evidence)
                for predicate in predicates
            )

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for unit in extraction.units:
        unit_iris: list[str] = []
        for entity in unit.entities:
            iri = iri_by_name.get(normalise_name(entity.name))
            if iri is not None and iri not in unit_iris:
                unit_iris.append(iri)
        for index, first in enumerate(unit_iris):
            for second in unit_iris[index + 1 :]:
                pair = (min(first, second), max(first, second))
                if pair in seen:
                    continue
                seen.add(pair)
                if len(pairs) + 2 <= MAX_CO_OCCURRENCES:
                    pairs.extend(((first, second), (second, first)))
    return SemanticPayload(
        entities=tuple(entities),
        edges=tuple(edges),
        co_occurrences=tuple(pairs),
        skipped_co_occurrences=2 * len(seen) - len(pairs),
    )


def owner_entity_index(
    graphs: Mapping[str, str], owner_id: str
) -> dict[str, tuple[EntityRef, ...]]:
    """Entity index of one owner's stored graphs, keyed by normalised name.

    ``graphs`` must already be the documents that owner owns; the ``kg:ownerId`` check repeats it
    in code so a caller that hands over a foreign graph still cannot link to it.
    """
    found: dict[str, list[EntityRef]] = {}
    for text in graphs.values():
        entity_iris: list[str] = []
        normalized: dict[str, str] = {}
        owners: dict[str, str] = {}
        for quad in parse(input=text.encode("utf-8"), format=RdfFormat.TURTLE):
            subject, predicate, obj = quad.subject, quad.predicate, quad.object
            if not isinstance(subject.value, str):
                continue
            if predicate.value == kg.RDF_TYPE and obj.value == kg.ENTITY:
                entity_iris.append(subject.value)
            elif predicate.value == kg.NORMALIZED_NAME:
                normalized[subject.value] = obj.value
            elif predicate.value == kg.OWNER_ID:
                owners[subject.value] = obj.value
        for iri in entity_iris:
            name, owner = normalized.get(iri), owners.get(iri)
            if not name or owner != owner_id:
                continue
            found.setdefault(name, []).append(
                EntityRef(
                    document_iri=iri.rsplit("entity/", 1)[0],
                    entity_iri=iri,
                    normalized_name=name,
                )
            )
    return {
        name: tuple(sorted(refs, key=lambda ref: (ref.document_iri, ref.entity_iri)))
        for name, refs in sorted(found.items())
    }


def link_same_as(payload: SemanticPayload, index: Mapping[str, tuple[EntityRef, ...]]):
    """Add one ``kg:sameAs`` edge per identically named entity of the same owner.

    Only this document's graph receives the edge, so an expired older document simply stops
    matching it; the confidence is this document's extraction confidence, not a name similarity.
    """
    edges: list[SemanticEdge] = []
    for entity in payload.entities:
        for ref in index.get(entity.normalized_name, ()):
            if ref.entity_iri == entity.iri:
                continue
            edges.append(
                SemanticEdge(
                    subject=entity.iri,
                    predicate=kg.SAME_AS,
                    object=ref.entity_iri,
                    evidence=SemanticEvidence(
                        page=_entity_page(payload, entity.iri),
                        source="normalizedName",
                        snippet=entity.normalized_name,
                        method=LINK_METHOD,
                        model_id=None,
                        confidence=entity.confidence,
                    ),
                )
            )
    return payload.model_copy(update={"edges": payload.edges + tuple(edges)})


def _entity_page(payload: SemanticPayload, iri: str) -> int:
    """The page of this document's first evidence for the entity, so the link names a real page."""
    for edge in payload.edges:
        if edge.object == iri:
            return edge.evidence.page
    return 1
