"""Scope-checked competency queries over the document graph.

Five stored, parameterized SPARQL templates from :mod:`graph.query` are wrapped with the
deterministic checks a caller needs before a result can be trusted:

- the selected document graphs are verified against their own ``kg:ownerId`` and ``kg:docId``;
- an entity is named by its normalised name or by its IRI, and resolved only inside the visible
  documents;
- every IRI returned by a template must belong to one of those documents (fail closed on a
  malicious cross-document edge);
- CQ4 additionally requires the source entity in the named source document, the target entity and
  evidence in the named target document, and an evidenced ``kg:sameAs`` link between two entities
  with the same normalised name;
- every call is bounded by the template cap and the caller's ``max_rows``/``max_nodes``.

No model call and no production retrieval behaviour are involved. The returned rows are plain
JSON-serialisable dictionaries with the columns listed in ``RESULT_COLUMNS``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pyoxigraph import Store

from .build import document_iri
from .extract import normalise_name
from .query import (
    CQ1_VISUAL_ELEMENTS,
    CQ2_SECTION_REFERENCES,
    CQ3_CO_OCCURRING_ENTITIES,
    CQ4_CROSS_DOCUMENT_EVIDENCE,
    CQ5_MULTIMODAL_SUBGRAPH,
    DOCUMENT_OWNERS,
    ENTITY_NAMES,
    Template,
    run_query,
)
from .question import content_words

MAX_SEEDS = 4
_GENERIC_QUESTION_TERMS = frozenset(
    """answer answers compare compares document documents evidence explain explains figure figures
    page pages question questions section sections show shows table tables text""".split()
)

RESULT_COLUMNS: Mapping[str, tuple[str, ...]] = {
    CQ1_VISUAL_ELEMENTS.name: (
        "entity",
        "entityLabel",
        "normalizedName",
        "asset",
        "assetType",
        "assetId",
        "relation",
        "page",
        "caption",
        "chunkId",
    ),
    CQ2_SECTION_REFERENCES.name: (
        "entity",
        "entityLabel",
        "normalizedName",
        "section",
        "sectionTitle",
        "block",
        "text",
        "chunkId",
        "page",
        "asset",
        "assetType",
        "assetId",
        "caption",
        "assetChunkId",
        "relation",
    ),
    CQ3_CO_OCCURRING_ENTITIES.name: (
        "entity",
        "entityLabel",
        "normalizedName",
        "other",
        "label",
        "otherNormalizedName",
        "context",
        "unit",
        "unitType",
        "page",
        "chunkId",
    ),
    CQ4_CROSS_DOCUMENT_EVIDENCE.name: (
        "sourceDoc",
        "targetDoc",
        "sourceUnit",
        "sourcePage",
        "sourceEntity",
        "sourceLabel",
        "targetEntity",
        "targetLabel",
        "normalizedName",
        "evidence",
        "evidenceType",
        "evidenceId",
        "evidenceCaption",
        "page",
        "chunkId",
        "section",
        "sectionTitle",
        "evidenceRole",
    ),
    CQ5_MULTIMODAL_SUBGRAPH.name: (
        "entity",
        "entityLabel",
        "normalizedName",
        "node",
        "nodeType",
        "relation",
        "page",
        "chunkId",
        "caption",
        "section",
        "sectionTitle",
        "evidence",
        "confidence",
        "method",
        "snippet",
    ),
}

_SCOPE_COLUMNS: Mapping[str, tuple[str, ...]] = {
    CQ1_VISUAL_ELEMENTS.name: ("entity", "asset"),
    CQ2_SECTION_REFERENCES.name: ("entity", "section", "block", "asset"),
    CQ3_CO_OCCURRING_ENTITIES.name: ("entity", "other", "unit"),
    CQ4_CROSS_DOCUMENT_EVIDENCE.name: (
        "sourceDoc",
        "targetDoc",
        "sourceUnit",
        "sourceEntity",
        "targetEntity",
        "evidence",
        "section",
    ),
    CQ5_MULTIMODAL_SUBGRAPH.name: ("entity", "node", "section", "evidence"),
}

_RELATION_RANK = {
    "depicts": 0,
    "refersToTable": 0,
    "refersToFigure": 0,
    "explains": 1,
    "mentions": 2,
}


class CompetencyScopeError(ValueError):
    """A document, entity, or returned node is outside the requested owner or selection."""


def _value(row, name: str) -> str | None:
    term = row[name]
    return None if term is None else term.value


def verify_scope(store: Store, *, owner_id: str, documents: Sequence[str]) -> dict[str, str]:
    """Verify every selected graph's own document node and return ``doc_id -> document IRI``."""
    if not isinstance(owner_id, str) or not owner_id.strip():
        raise CompetencyScopeError("an owner id is required")
    if isinstance(documents, str):
        documents = [documents]
    selected = list(dict.fromkeys(documents))
    if not selected:
        raise CompetencyScopeError("at least one document is required")
    scope: dict[str, str] = {}
    for doc_id in selected:
        try:
            doc_iri = document_iri(doc_id)
        except ValueError:
            raise CompetencyScopeError("document id is not a safe document identifier") from None
        rows = run_query(store, DOCUMENT_OWNERS, {"doc": doc_iri}, graphs=[doc_iri])
        declared = {(_value(row, "owner"), _value(row, "docId")) for row in rows}
        if declared != {(owner_id, doc_id)}:
            raise CompetencyScopeError(
                "document graph is outside the requested owner or document identifier"
            )
        scope[doc_id] = doc_iri
    return scope


def _document_for(iri: str, scope: Mapping[str, str]) -> str:
    for doc_id, base in scope.items():
        if iri.startswith(base):
            return doc_id
    raise CompetencyScopeError("graph node is outside the requested documents")


def _entity_records(
    store: Store, owner_id: str, scope: Mapping[str, str]
) -> dict[str, dict[str, object]]:
    """Read each selected document's owned entity names, one graph at a time to avoid the cap."""
    records: dict[str, dict[str, object]] = {}
    for doc_id, base in scope.items():
        rows = run_query(store, ENTITY_NAMES, {"owner": owner_id}, graphs=[base])
        for row in rows:
            iri, normalized = _value(row, "entity"), _value(row, "normalizedName")
            if iri is None or normalized is None:
                continue
            if not iri.startswith(base) or _document_for(iri, scope) != doc_id:
                raise CompetencyScopeError("entity is outside its requested document")
            record = records.setdefault(
                iri,
                {
                    "normalized_name": normalized,
                    "label": _value(row, "label") or normalized,
                    "aliases": set(),
                },
            )
            alias = _value(row, "alias")
            if alias:
                record["aliases"].add(alias)
    return records


def _resolve_entity_iris(
    store: Store,
    owner_id: str,
    scope: Mapping[str, str],
    entity: str,
    *,
    document_id: str | None = None,
) -> list[str]:
    value = entity.strip() if isinstance(entity, str) else ""
    if not value:
        return []
    if value.startswith(("http://", "https://")):
        doc_id = _document_for(value, scope)
        if document_id is not None and doc_id != document_id:
            raise CompetencyScopeError("entity IRI is outside the requested document")
        return [value]
    needle = normalise_name(value)
    if not needle:
        return []
    records = _entity_records(store, owner_id, scope)
    matches = []
    for iri, record in sorted(records.items()):
        if record["normalized_name"] != needle:
            continue
        if document_id is not None and _document_for(iri, scope) != document_id:
            continue
        matches.append(iri)
    return matches


def resolve_entity_iris(
    store: Store, *, owner_id: str, documents: Sequence[str], entity: str
) -> list[str]:
    """Resolve a normalised name or IRI to owned entity IRIs inside the selected documents."""
    scope = verify_scope(store, owner_id=owner_id, documents=documents)
    return _resolve_entity_iris(store, owner_id, scope, entity)


def _bounded(template: Template, max_rows: int) -> int:
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 0:
        raise ValueError("max_rows must be a non-negative integer")
    return min(max_rows, template.max_rows)


def _run_checked(
    store: Store,
    template: Template,
    values: Mapping[str, str | int],
    scope: Mapping[str, str],
    *,
    limit: int,
) -> list[dict[str, str | None]]:
    columns = RESULT_COLUMNS[template.name]
    scope_columns = _SCOPE_COLUMNS[template.name]
    if limit <= 0:
        return []
    result = run_query(store, template, values, graphs=list(scope.values()), max_rows=limit)
    rows: list[dict[str, str | None]] = []
    for solution in result:
        row = {column: _value(solution, column) for column in columns}
        for column in scope_columns:
            value = row[column]
            if value is not None:
                _document_for(value, scope)
        rows.append(row)
    return rows


def cq1_visual_elements(
    store: Store,
    *,
    owner_id: str,
    documents: Sequence[str],
    entity: str,
    max_rows: int = 50,
) -> list[dict[str, str | None]]:
    """CQ1: visual elements depicting or explaining an entity."""
    scope = verify_scope(store, owner_id=owner_id, documents=documents)
    limit = _bounded(CQ1_VISUAL_ELEMENTS, max_rows)
    rows: list[dict[str, str | None]] = []
    for entity_iri in _resolve_entity_iris(store, owner_id, scope, entity):
        remaining = limit - len(rows)
        if remaining <= 0:
            break
        rows.extend(
            _run_checked(
                store,
                CQ1_VISUAL_ELEMENTS,
                {"owner": owner_id, "entity": entity_iri},
                scope,
                limit=remaining,
            )
        )
    return rows


def cq2_section_references(
    store: Store,
    *,
    owner_id: str,
    documents: Sequence[str],
    entity: str,
    max_rows: int = 50,
) -> list[dict[str, str | None]]:
    """CQ2: section text linked to a table or figure by ``refersToTable``/``refersToFigure``."""
    scope = verify_scope(store, owner_id=owner_id, documents=documents)
    limit = _bounded(CQ2_SECTION_REFERENCES, max_rows)
    rows: list[dict[str, str | None]] = []
    for entity_iri in _resolve_entity_iris(store, owner_id, scope, entity):
        remaining = limit - len(rows)
        if remaining <= 0:
            break
        rows.extend(
            _run_checked(
                store,
                CQ2_SECTION_REFERENCES,
                {"owner": owner_id, "entity": entity_iri},
                scope,
                limit=remaining,
            )
        )
    return rows


def cq3_co_occurring_entities(
    store: Store,
    *,
    owner_id: str,
    documents: Sequence[str],
    entity: str,
    max_rows: int = 50,
) -> list[dict[str, str | None]]:
    """CQ3: entities co-occurring with an entity in its text and visual units."""
    scope = verify_scope(store, owner_id=owner_id, documents=documents)
    limit = _bounded(CQ3_CO_OCCURRING_ENTITIES, max_rows)
    rows: list[dict[str, str | None]] = []
    for entity_iri in _resolve_entity_iris(store, owner_id, scope, entity):
        remaining = limit - len(rows)
        if remaining <= 0:
            break
        rows.extend(
            _run_checked(
                store,
                CQ3_CO_OCCURRING_ENTITIES,
                {"owner": owner_id, "entity": entity_iri},
                scope,
                limit=remaining,
            )
        )
    return rows


def _dedupe(
    rows: Sequence[dict[str, str | None]], columns: Sequence[str]
) -> list[dict[str, str | None]]:
    seen: set[tuple[str | None, ...]] = set()
    kept: list[dict[str, str | None]] = []
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def cq4_cross_document_evidence(
    store: Store,
    *,
    owner_id: str,
    source_document: str,
    target_document: str,
    entity: str,
    max_rows: int = 50,
) -> list[dict[str, str | None]]:
    """CQ4: concept A in source document to visual/table evidence B in target document.

    ``entity`` is the source entity's normalised name or its IRI. Both documents must be owned by
    ``owner_id`` and explicitly selected; only those two named graphs are visible to the query.
    """
    scope = verify_scope(store, owner_id=owner_id, documents=[source_document, target_document])
    limit = _bounded(CQ4_CROSS_DOCUMENT_EVIDENCE, max_rows)
    if source_document == target_document or limit <= 0:
        return []
    source_iri = scope[source_document]
    target_iri = scope[target_document]
    rows: list[dict[str, str | None]] = []
    for source_entity in _resolve_entity_iris(
        store, owner_id, scope, entity, document_id=source_document
    ):
        remaining = limit - len(rows)
        if remaining <= 0:
            break
        part = _run_checked(
            store,
            CQ4_CROSS_DOCUMENT_EVIDENCE,
            {
                "owner": owner_id,
                "sourceDoc": source_iri,
                "targetDoc": target_iri,
                "sourceEntity": source_entity,
            },
            scope,
            limit=remaining,
        )
        for row in part:
            if row["sourceDoc"] != source_iri or row["targetDoc"] != target_iri:
                raise CompetencyScopeError("cross-document row names another document")
            if not (row["sourceEntity"] or "").startswith(source_iri):
                raise CompetencyScopeError("cross-document source entity is outside its document")
            if not (row["targetEntity"] or "").startswith(target_iri):
                raise CompetencyScopeError("cross-document target entity is outside its document")
            if not (row["evidence"] or "").startswith(target_iri):
                raise CompetencyScopeError("cross-document evidence is outside the target document")
        rows.extend(part)
    return _dedupe(
        rows, ("sourceUnit", "sourceEntity", "targetEntity", "evidence", "evidenceRole")
    )[:limit]


def _question_seeds(
    store: Store, owner_id: str, scope: Mapping[str, str], question: str
) -> list[tuple[int, str]]:
    terms = set(content_words(question))
    qnorm = normalise_name(question)
    phrase_text = " ".join(content_words(question))
    padded = f" {qnorm} {phrase_text} "
    scored: list[tuple[int, str]] = []
    for iri, record in _entity_records(store, owner_id, scope).items():
        primary = str(record["normalized_name"])
        names = [primary]
        names.extend(normalise_name(alias) for alias in record["aliases"])
        best = 0
        for index, name in enumerate(names):
            if not name or (name in _GENERIC_QUESTION_TERMS):
                continue
            exact = name == qnorm or f" {name} " in padded
            if index == 0:
                if exact:
                    best = max(best, 2000 + len(name))
                else:
                    overlap = len(set(name.split()) & (terms - _GENERIC_QUESTION_TERMS))
                    if overlap:
                        best = max(best, 100 + overlap * 10 + len(name))
            elif exact:
                best = max(best, 1000 + len(name))
        if best > 0:
            scored.append((best, iri))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[:MAX_SEEDS]


def _page_key(page: str | None) -> int:
    return int(page) if page and page.isdecimal() and len(page) <= 10 else 10**9


def cq5_multimodal_subgraph(
    store: Store,
    *,
    owner_id: str,
    documents: Sequence[str],
    question: str,
    max_nodes: int = 20,
) -> list[dict[str, str | None]]:
    """CQ5: the most relevant grounded multimodal subgraph for a complex question."""
    scope = verify_scope(store, owner_id=owner_id, documents=documents)
    limit = _bounded(CQ5_MULTIMODAL_SUBGRAPH, max_nodes)
    if limit <= 0:
        return []
    seeds = _question_seeds(store, owner_id, scope, question)
    collected: list[tuple[int, dict[str, str | None]]] = []
    for score, entity_iri in seeds:
        part = _run_checked(
            store,
            CQ5_MULTIMODAL_SUBGRAPH,
            {"owner": owner_id, "entity": entity_iri},
            scope,
            limit=limit,
        )
        collected.extend((score, row) for row in part)

    def key(item: tuple[int, dict[str, str | None]]):
        score, row = item
        return (
            -score,
            0 if row["evidence"] else 1,
            _RELATION_RANK.get(row["relation"] or "", 3),
            _page_key(row["page"]),
            row["entity"] or "",
            row["node"] or "",
            row["relation"] or "",
            row["section"] or "",
            row["evidence"] or "",
        )

    ordered = [row for _, row in sorted(collected, key=key)]
    deduped = _dedupe(ordered, ("entity", "node", "relation", "evidence"))
    return deduped[:limit]
