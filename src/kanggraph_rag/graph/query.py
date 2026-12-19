"""Guarded SPARQL templates over the document graph: fixed query text, bound values only.

Every template declares the parameters it accepts and injects them as one ``VALUES`` row (the
spike measured it ~50x faster than pyoxigraph ``substitutions`` on a property path). The query
text is code, never a model. The caller chooses the visible graphs; no template names ``FROM``,
``GRAPH``, ``SERVICE`` or ``LOAD``, and only ``SELECT`` bodies are accepted.

KAN-17 adds the five competency query templates (``cq1`` to ``cq5``) below the KAN-16
retrieval templates; their scope checks and name/IRI resolution live in ``graph.competency``.

``mentioned_units``, ``entity_names``, ``document_owners`` and ``document_assets`` exist for
KAN-16's retrieval: the existing set can reach units from an asset or a section but cannot go from
an entity to the units that mention it, cannot list a document's entity names (indexed and owned in
Python, never fuzzy matched in SPARQL), cannot read a document's ``kg:ownerId`` so that the
retriever checks scope in code instead of trusting the caller, and cannot resolve the "Figure 3" a
question names to the asset whose own caption declares that number. ``page_entities`` is KAN-38's
reverse direction: the same-owner entities a page mentions or explains, used when selected PDFs
have derived cross-PDF links.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice

from pyoxigraph import (
    BlankNode,
    DefaultGraph,
    NamedNode,
    QuerySolution,
    QuerySolutions,
    RdfFormat,
    Store,
)

from . import ontology as kg

MAX_ROWS = 1000
_VALUES = "{values}"
_FORBIDDEN = ("FROM", "GRAPH", "SERVICE", "LOAD")
_IRI = re.compile(r"^https?://[^\s<>\"{}|^`\\]+$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_INTEGER = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_DECIMAL = re.compile(r"^(?:0(?:\.[0-9]+)?|1(?:\.0+)?)$")
_XSD_DECIMAL = "http://www.w3.org/2001/XMLSchema#decimal"
_PREFIXES = re.compile(r"^\s*(?:PREFIX\s+[A-Za-z][\w-]*:\s*<[^<>]*>\s*)+", re.IGNORECASE)
# A comment starts at the line start or after whitespace, so a '#' inside an IRI is kept.
_COMMENT = re.compile(r"(?:^|(?<=\s))#[^\n]*", re.MULTILINE)


class QueryError(ValueError):
    """A template, parameter or query form the guard refuses."""


@dataclass(frozen=True)
class Template:
    """A fixed SPARQL body plus the parameter names it accepts and their RDF term kinds."""

    name: str
    parameters: Mapping[str, str]
    body: str
    max_rows: int = MAX_ROWS

    def __post_init__(self) -> None:
        if set(self.parameters.values()) - {"iri", "literal", "integer", "decimal"}:
            raise QueryError(f"template {self.name} declares an unsupported parameter kind")
        if _VALUES not in self.body:
            raise QueryError(f"template {self.name} has no {_VALUES} placeholder")
        text = _COMMENT.sub("", self.body).upper()
        for keyword in _FORBIDDEN:
            if re.search(rf"\b{keyword}\b", text):
                raise QueryError(f"template {self.name} must not name {keyword}")
        form = _PREFIXES.sub("", text).split(None, 1)
        if not form or form[0].upper() != "SELECT":
            raise QueryError(f"template {self.name} must be a read-only SELECT")

    def render(self, values: Mapping[str, str | int]) -> str:
        """Bind ``values`` as one VALUES row; reject unknown and missing parameters."""
        unknown = sorted(set(values) - set(self.parameters))
        if unknown:
            raise QueryError(f"template {self.name} does not accept {', '.join(unknown)}")
        missing = sorted(set(self.parameters) - set(values))
        if missing:
            raise QueryError(f"template {self.name} requires {', '.join(missing)}")
        names = list(self.parameters)
        terms = [_term(self.parameters[name], str(values[name])) for name in names]
        row = f"VALUES ({' '.join('?' + name for name in names)}) {{ ({' '.join(terms)}) }}"
        return self.body.replace(_VALUES, row)


def _term(kind: str, value: str) -> str:
    if kind == "iri":
        if not _IRI.fullmatch(value):
            raise QueryError("parameter is not a valid absolute IRI")
        return f"<{value}>"
    if kind == "integer":
        if not _INTEGER.fullmatch(value):
            raise QueryError("parameter is not an integer")
        return value
    if kind == "decimal":
        # A confidence threshold is a number, and a bound number cannot close the VALUES row.
        if not _DECIMAL.fullmatch(value):
            raise QueryError("parameter is not a confidence between 0 and 1")
        return f'"{value}"^^<{_XSD_DECIMAL}>'
    if _CONTROL.search(value):
        raise QueryError("parameter contains a control character")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run_query(
    store: Store,
    template: Template,
    values: Mapping[str, str | int],
    *,
    graphs: Sequence[str] | None = None,
    max_rows: int = MAX_ROWS,
) -> list[QuerySolution]:
    """Run one template read-only; ``graphs`` are the named graphs visible as the default graph."""
    query = template.render(values)
    visible: list[NamedNode | BlankNode | DefaultGraph] | None = None
    if graphs is not None:
        visible = [NamedNode(graph) for graph in graphs]
    try:
        result = store.query(query, default_graph=visible, named_graphs=[])
    except Exception:
        raise QueryError(f"template {template.name} could not be executed") from None
    if not isinstance(result, QuerySolutions):
        raise QueryError(f"template {template.name} did not return solutions")
    return list(islice(result, min(max_rows, template.max_rows)))


def load_document_graph(store: Store, graph_iri: str, turtle: str) -> int:
    """Load one single-graph Turtle document into its own named graph; returns new triples."""
    before = len(store)
    store.load(input=turtle.encode("utf-8"), format=RdfFormat.TURTLE, to_graph=NamedNode(graph_iri))
    return len(store) - before


ASSETS_ON_PAGE = Template(
    name="assets_on_page",
    parameters={"doc": "iri", "page": "integer"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?node ?type ?readingOrder ?text ?chunkId WHERE {{
  {_VALUES}
  ?doc kg:contains ?pageNode .
  ?pageNode kg:pageNumber ?page ;
            kg:contains ?node .
  ?node a ?type .
  OPTIONAL {{ ?node kg:readingOrder ?readingOrder }}
  OPTIONAL {{ ?node kg:text ?text }}
  OPTIONAL {{ ?node kg:chunkId ?chunkId }}
}}
ORDER BY ?readingOrder ?node
""",
)

ADJACENT_PAGES = Template(
    name="adjacent_pages",
    parameters={"doc": "iri", "page": "integer"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?node ?pageNumber WHERE {{
  {_VALUES}
  ?doc kg:contains ?node .
  ?node a kg:Page ;
        kg:pageNumber ?pageNumber .
  FILTER(?pageNumber = ?page - 1 || ?pageNumber = ?page + 1)
}}
ORDER BY ?pageNumber ?node
""",
)

TEXT_REFERRING_TO = Template(
    name="text_referring_to",
    parameters={"asset": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?block ?text ?chunkId WHERE {{
  {_VALUES}
  ?block (kg:refersToFigure|kg:refersToTable) ?asset .
  ?block kg:text ?text .
  OPTIONAL {{ ?block kg:chunkId ?chunkId }}
}}
ORDER BY ?block
""",
)

SECTION_ITEMS = Template(
    name="section_items",
    parameters={"section": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?node ?type ?text ?chunkId WHERE {{
  {_VALUES}
  ?section kg:contains+ ?node .
  ?node a ?type .
  OPTIONAL {{ ?node kg:text ?text }}
  OPTIONAL {{ ?node kg:chunkId ?chunkId }}
}}
ORDER BY ?node
""",
)

SECTION_TRAIL = Template(
    name="section_trail",
    parameters={"asset": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?section ?title ?level WHERE {{
  {_VALUES}
  ?section kg:contains+ ?asset .
  ?section a kg:Section ;
           kg:title ?title ;
           kg:level ?level .
}}
ORDER BY DESC(?level) ?section
""",
)

DEPICTS_OR_EXPLAINS = Template(
    name="depicts_or_explains",
    parameters={"entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?node ?nodeType ?relation ?page ?caption WHERE {{
  {_VALUES}
  {{
    ?node kg:depicts ?entity .
    BIND("depicts" AS ?relation)
  }} UNION {{
    ?node kg:explains ?entity .
    BIND("explains" AS ?relation)
  }}
  ?node a ?nodeType .
  OPTIONAL {{ ?node kg:pageNumber ?page }}
  OPTIONAL {{ ?node kg:sourceCaption ?caption }}
}}
ORDER BY ?relation ?node
""",
)

CO_OCCURRING = Template(
    name="co_occurring",
    parameters={"entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?other ?label ?normalizedName WHERE {{
  {_VALUES}
  ?entity kg:coOccursWith ?other .
  ?other kg:label ?label ;
         kg:normalizedName ?normalizedName .
}}
ORDER BY ?label ?other
""",
)

EVIDENCE_FOR = Template(
    name="evidence_for",
    parameters={"subject": "iri", "object": "iri", "minConfidence": "decimal"},
    body=f"""PREFIX kg: <{kg.KG}>
PREFIX rdf: <{kg.RDF}>
SELECT DISTINCT ?evidence ?predicate ?page ?method ?modelId ?confidence ?snippet WHERE {{
  {_VALUES}
  ?evidence rdf:subject ?subject ;
            rdf:predicate ?predicate ;
            rdf:object ?object ;
            kg:onPage ?pageNode ;
            kg:method ?method ;
            kg:confidence ?confidence .
  FILTER(?confidence >= ?minConfidence)
  OPTIONAL {{ ?pageNode kg:pageNumber ?page }}
  OPTIONAL {{ ?evidence kg:modelId ?modelId }}
  OPTIONAL {{ ?evidence kg:snippet ?snippet }}
}}
ORDER BY ?page ?evidence
""",
)

MENTIONED_UNITS = Template(
    name="mentioned_units",
    parameters={"entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?node ?nodeType ?relation ?page ?chunkId WHERE {{
  {_VALUES}
  {{
    ?node kg:mentions ?entity .
    BIND("mentions" AS ?relation)
  }} UNION {{
    ?node kg:depicts ?entity .
    BIND("depicts" AS ?relation)
  }} UNION {{
    ?node kg:explains ?entity .
    BIND("explains" AS ?relation)
  }}
  ?node a ?nodeType .
  OPTIONAL {{ ?node kg:pageNumber ?page }}
  OPTIONAL {{ ?node kg:chunkId ?chunkId }}
}}
ORDER BY ?relation ?node
""",
)

PAGE_ENTITIES = Template(
    name="page_entities",
    parameters={"unit": "iri", "owner": "literal"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?entity ?relation WHERE {{
  {_VALUES}
  {{
    ?unit kg:mentions ?entity .
    BIND("mentions" AS ?relation)
  }} UNION {{
    ?unit kg:explains ?entity .
    BIND("explains" AS ?relation)
  }}
  ?entity a kg:Entity ;
          kg:ownerId ?owner .
}}
ORDER BY ?relation ?entity
""",
)

ENTITY_NAMES = Template(
    name="entity_names",
    parameters={"owner": "literal"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?entity ?label ?normalizedName ?alias WHERE {{
  {_VALUES}
  ?entity a kg:Entity ;
          kg:ownerId ?owner ;
          kg:normalizedName ?normalizedName .
  OPTIONAL {{ ?entity kg:label ?label }}
  OPTIONAL {{ ?entity kg:alias ?alias }}
}}
ORDER BY ?entity ?alias
""",
)

DOCUMENT_OWNERS = Template(
    name="document_owners",
    parameters={"doc": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT ?owner ?docId WHERE {{
  {_VALUES}
  ?doc a kg:Document ;
       kg:ownerId ?owner ;
       kg:docId ?docId .
}}
""",
)

CHUNK_NODES = Template(
    name="chunk_nodes",
    parameters={"doc": "iri", "chunkId": "literal"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?node WHERE {{
  {_VALUES}
  ?doc kg:contains ?page .
  ?page kg:contains ?node .
  ?node kg:chunkId ?chunkId .
}}
ORDER BY ?node
""",
)

DOCUMENT_ASSETS = Template(
    name="document_assets",
    parameters={"doc": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?asset ?assetId ?type ?readingOrder ?sourceCaption ?chunkId WHERE {{
  {_VALUES}
  ?doc kg:contains ?page .
  ?page kg:contains ?asset .
  ?asset kg:assetId ?assetId ;
         a ?type .
  OPTIONAL {{ ?asset kg:readingOrder ?readingOrder }}
  OPTIONAL {{ ?asset kg:sourceCaption ?sourceCaption }}
  OPTIONAL {{ ?asset kg:chunkId ?chunkId }}
}}
ORDER BY ?readingOrder ?asset
""",
)

CQ1_VISUAL_ELEMENTS = Template(
    name="cq1_visual_elements",
    parameters={"owner": "literal", "entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?entity ?entityLabel ?normalizedName ?asset ?assetType ?assetId
       ?relation ?page ?caption ?chunkId WHERE {{
  {_VALUES}
  ?entity a kg:Entity ;
          kg:ownerId ?owner ;
          kg:label ?entityLabel ;
          kg:normalizedName ?normalizedName .
  {{
    ?asset kg:depicts ?entity .
    BIND("depicts" AS ?relation)
  }} UNION {{
    ?asset kg:explains ?entity .
    BIND("explains" AS ?relation)
  }}
  ?asset a ?assetType ;
         kg:ownerId ?owner .
  VALUES ?assetType {{ kg:Table kg:Figure kg:Image kg:Diagram kg:Chart }}
  OPTIONAL {{ ?asset kg:assetId ?assetId }}
  OPTIONAL {{ ?asset kg:pageNumber ?page }}
  OPTIONAL {{ ?asset kg:sourceCaption ?caption }}
  OPTIONAL {{ ?asset kg:chunkId ?chunkId }}
}}
ORDER BY ?relation ?page ?asset
""",
)

CQ2_SECTION_REFERENCES = Template(
    name="cq2_section_references",
    parameters={"owner": "literal", "entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?entity ?entityLabel ?normalizedName ?section ?sectionTitle ?block ?text
       ?chunkId ?page ?asset ?assetType ?assetId ?caption ?assetChunkId ?relation WHERE {{
  {_VALUES}
  ?entity a kg:Entity ;
          kg:ownerId ?owner ;
          kg:label ?entityLabel ;
          kg:normalizedName ?normalizedName .
  ?pageNode kg:ownerId ?owner ;
            kg:pageNumber ?page ;
            (kg:mentions|kg:explains) ?entity ;
            kg:contains ?block .
  ?block kg:text ?text .
  {{
    ?block kg:refersToFigure ?asset .
    BIND("refersToFigure" AS ?relation)
  }} UNION {{
    ?block kg:refersToTable ?asset .
    BIND("refersToTable" AS ?relation)
  }}
  ?asset a ?assetType ;
         kg:ownerId ?owner .
  ?section a kg:Section ;
           kg:ownerId ?owner ;
           kg:title ?sectionTitle ;
           kg:contains+ ?block .
  OPTIONAL {{ ?asset kg:assetId ?assetId }}
  OPTIONAL {{ ?asset kg:sourceCaption ?caption }}
  OPTIONAL {{ ?asset kg:chunkId ?assetChunkId }}
  OPTIONAL {{ ?block kg:chunkId ?chunkId }}
}}
ORDER BY ?section ?block ?relation ?asset
""",
)

CQ3_CO_OCCURRING_ENTITIES = Template(
    name="cq3_co_occurring_entities",
    parameters={"owner": "literal", "entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
SELECT DISTINCT ?entity ?entityLabel ?normalizedName ?other ?label ?otherNormalizedName
       ?context ?unit ?unitType ?page ?chunkId WHERE {{
  {_VALUES}
  ?entity a kg:Entity ;
          kg:ownerId ?owner ;
          kg:label ?entityLabel ;
          kg:normalizedName ?normalizedName .
  ?entity kg:coOccursWith ?other .
  ?other a kg:Entity ;
         kg:ownerId ?owner ;
         kg:label ?label ;
         kg:normalizedName ?otherNormalizedName .
  {{
    ?unit (kg:mentions|kg:explains) ?entity ;
          a ?unitType ;
          kg:ownerId ?owner .
    BIND("text" AS ?context)
  }} UNION {{
    ?unit kg:depicts ?entity ;
          a ?unitType ;
          kg:ownerId ?owner .
    BIND("visual" AS ?context)
  }}
  ?unit (kg:mentions|kg:explains|kg:depicts) ?other .
  OPTIONAL {{ ?unit kg:pageNumber ?page }}
  OPTIONAL {{ ?unit kg:chunkId ?chunkId }}
}}
ORDER BY ?context ?label ?unit
""",
)

CQ4_CROSS_DOCUMENT_EVIDENCE = Template(
    name="cq4_cross_document_evidence",
    parameters={
        "owner": "literal",
        "sourceDoc": "iri",
        "targetDoc": "iri",
        "sourceEntity": "iri",
    },
    body=f"""PREFIX kg: <{kg.KG}>
PREFIX rdf: <{kg.RDF}>
SELECT DISTINCT ?sourceDoc ?targetDoc ?sourceUnit ?sourcePage ?sourceEntity ?sourceLabel
       ?targetEntity ?targetLabel
       ?normalizedName ?evidence ?evidenceType ?evidenceId ?evidenceCaption ?page ?chunkId
       ?section ?sectionTitle ?evidenceRole WHERE {{
  {_VALUES}
  ?sourceDoc a kg:Document ;
             kg:ownerId ?owner ;
             kg:docId ?sourceDocId .
  ?targetDoc a kg:Document ;
             kg:ownerId ?owner ;
             kg:docId ?targetDocId .
  ?sourceEntity a kg:Entity ;
                kg:ownerId ?owner ;
                kg:label ?sourceLabel ;
                kg:normalizedName ?normalizedName .
  ?sourceUnit kg:ownerId ?owner ;
              kg:pageNumber ?sourcePage ;
              (kg:mentions|kg:explains|kg:depicts) ?sourceEntity .
  FILTER(STRSTARTS(STR(?sourceUnit), STR(?sourceDoc)))
  ?sourceEntity (kg:sameAs|^kg:sameAs) ?targetEntity .
  ?targetEntity a kg:Entity ;
                kg:ownerId ?owner ;
                kg:label ?targetLabel ;
                kg:normalizedName ?normalizedName .
  FILTER(STRSTARTS(STR(?sourceEntity), STR(?sourceDoc)))
  FILTER(STRSTARTS(STR(?targetEntity), STR(?targetDoc)))
  FILTER(
    EXISTS {{
      ?sameEvidence rdf:subject ?sourceEntity ;
                    rdf:predicate kg:sameAs ;
                    rdf:object ?targetEntity ;
                    kg:ownerId ?owner .
    }} || EXISTS {{
      ?sameEvidence rdf:subject ?targetEntity ;
                    rdf:predicate kg:sameAs ;
                    rdf:object ?sourceEntity ;
                    kg:ownerId ?owner .
    }}
  )
  {{
    ?evidence (kg:depicts|kg:explains) ?targetEntity .
    BIND("depicts_or_explains" AS ?evidenceRole)
  }} UNION {{
    ?pageNode (kg:mentions|kg:explains) ?targetEntity ;
              kg:ownerId ?owner ;
              kg:contains ?block .
    ?block kg:ownerId ?owner ;
           (kg:refersToFigure|kg:refersToTable) ?evidence .
    BIND("referenced_by_text" AS ?evidenceRole)
  }}
  FILTER(!BOUND(?pageNode) || (STRSTARTS(STR(?pageNode), STR(?targetDoc)) &&
                              STRSTARTS(STR(?block), STR(?targetDoc))))
  ?evidence a ?evidenceType ;
            kg:ownerId ?owner .
  VALUES ?evidenceType {{ kg:Table kg:Figure kg:Image kg:Diagram kg:Chart }}
  FILTER(STRSTARTS(STR(?evidence), STR(?targetDoc)))
  OPTIONAL {{ ?evidence kg:assetId ?evidenceId }}
  OPTIONAL {{ ?evidence kg:sourceCaption ?evidenceCaption }}
  OPTIONAL {{ ?evidence kg:pageNumber ?page }}
  OPTIONAL {{ ?evidence kg:chunkId ?chunkId }}
  OPTIONAL {{
    ?section a kg:Section ;
             kg:ownerId ?owner ;
             kg:title ?sectionTitle ;
             kg:contains+ ?evidence .
  }}
}}
ORDER BY ?evidenceRole ?page ?evidence ?sourcePage ?sourceUnit ?section
""",
)

CQ5_MULTIMODAL_SUBGRAPH = Template(
    name="cq5_multimodal_subgraph",
    parameters={"owner": "literal", "entity": "iri"},
    body=f"""PREFIX kg: <{kg.KG}>
PREFIX rdf: <{kg.RDF}>
SELECT DISTINCT ?entity ?entityLabel ?normalizedName ?node ?nodeType ?relation ?page
       ?chunkId ?caption ?section ?sectionTitle ?evidence ?confidence ?method ?snippet
WHERE {{
  {_VALUES}
  ?entity a kg:Entity ;
          kg:ownerId ?owner ;
          kg:label ?entityLabel ;
          kg:normalizedName ?normalizedName .
  {{
    VALUES ?pred {{ kg:mentions kg:explains kg:depicts }}
    ?node ?pred ?entity ;
          a ?nodeType ;
          kg:ownerId ?owner .
    BIND(
      IF(?pred = kg:depicts, "depicts",
        IF(?pred = kg:explains, "explains", "mentions")) AS ?relation
    )
    ?evidence rdf:subject ?node ;
              rdf:predicate ?pred ;
              rdf:object ?entity ;
              kg:ownerId ?owner ;
              kg:method ?method ;
              kg:confidence ?confidence .
    OPTIONAL {{ ?evidence kg:snippet ?snippet }}
  }} UNION {{
    ?pageNode (kg:mentions|kg:explains) ?entity ;
              kg:ownerId ?owner ;
              kg:contains ?block .
    {{
      ?block kg:refersToFigure ?node .
      BIND("refersToFigure" AS ?relation)
    }} UNION {{
      ?block kg:refersToTable ?node .
      BIND("refersToTable" AS ?relation)
    }}
    ?node a ?nodeType ;
          kg:ownerId ?owner .
  }}
  OPTIONAL {{ ?node kg:pageNumber ?page }}
  OPTIONAL {{ ?node kg:chunkId ?chunkId }}
  OPTIONAL {{ ?node kg:sourceCaption ?caption }}
  OPTIONAL {{
    ?section a kg:Section ;
             kg:ownerId ?owner ;
             kg:title ?sectionTitle ;
             kg:contains+ ?node .
  }}
}}
ORDER BY ?relation ?page ?node ?evidence ?section
""",
)

TEMPLATES = {
    template.name: template
    for template in (
        ADJACENT_PAGES,
        ASSETS_ON_PAGE,
        TEXT_REFERRING_TO,
        SECTION_ITEMS,
        SECTION_TRAIL,
        DEPICTS_OR_EXPLAINS,
        CO_OCCURRING,
        EVIDENCE_FOR,
        MENTIONED_UNITS,
        PAGE_ENTITIES,
        ENTITY_NAMES,
        DOCUMENT_OWNERS,
        CHUNK_NODES,
        DOCUMENT_ASSETS,
        CQ1_VISUAL_ELEMENTS,
        CQ2_SECTION_REFERENCES,
        CQ3_CO_OCCURRING_ENTITIES,
        CQ4_CROSS_DOCUMENT_EVIDENCE,
        CQ5_MULTIMODAL_SUBGRAPH,
    )
}
