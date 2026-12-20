from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rdflib import Literal, URIRef

from .stores import GraphStore, Row, Term, to_oxigraph

PREFIXES = """PREFIX kg: <https://kanggraph.example/ns#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

# The caller picks the graphs through the store API. A query that names graphs itself
# could reach documents of another user, so templates may not.
_DATASET_KEYWORDS = re.compile(r"\b(FROM|GRAPH|SERVICE|LOAD)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Query:
    name: str
    question: str
    body: str
    params: tuple[str, ...]

    @property
    def sparql(self) -> str:
        return PREFIXES + self.body


def values_block(bindings: dict[str, Term]) -> str:
    """Bindings as a VALUES row. Each value is validated and escaped by Oxigraph's term types."""
    names = " ".join(f"?{k}" for k in bindings)
    terms = " ".join(str(to_oxigraph(v)) for v in bindings.values())
    return f"VALUES ({names}) {{ ({terms}) }}"


def run(
    store: GraphStore,
    query: Query,
    graphs: Sequence[str],
    max_rows: int | None = 1000,
    style: str = "values",
    **params: str | int | float | URIRef | Literal,
) -> list[Row]:
    """Run a template with typed parameters over the given graphs only.

    ``values`` puts the parameters in a VALUES row at the top of the WHERE clause, so both
    engines start from them. ``native`` hands them to Oxigraph ``substitutions`` or rdflib
    ``initBindings`` instead, which the spike measured as slower on property paths.
    """
    if set(params) != set(query.params):
        raise ValueError(f"{query.name} takes {sorted(query.params)}, got {sorted(params)}")
    if _DATASET_KEYWORDS.search(query.body):
        raise ValueError(f"{query.name} names graphs or services in its text")
    bindings: dict[str, Term] = {
        k: v if isinstance(v, URIRef | Literal) else Literal(v) for k, v in params.items()
    }
    if style == "native":
        return store.query(query.sparql, graphs, bindings, max_rows)
    if style != "values":
        raise ValueError(f"unknown style {style!r}")
    sparql = query.sparql.replace("WHERE {", "WHERE {\n  " + values_block(bindings), 1)
    return store.query(sparql, graphs, None, max_rows)


ASSETS_ON_PAGE = Query(
    "assets_on_page",
    "Which text blocks and assets are on page N of a document, in reading order? (K2)",
    """SELECT ?doc ?pageNumber ?order ?item ?type ?label WHERE {
  ?doc kg:contains ?page .
  ?page a kg:Page ; kg:pageNumber ?pageNumber ; kg:contains ?item .
  ?item a ?type ; kg:readingOrder ?order .
  OPTIONAL { ?item kg:label ?label }
}
ORDER BY ?order""",
    ("doc", "pageNumber"),
)

TEXT_REFERRING_TO = Query(
    "text_referring_to",
    "Which text blocks refer to Figure N or Table N? (K2)",
    """SELECT DISTINCT ?doc ?label ?block ?pageNumber ?text WHERE {
  ?doc kg:contains ?page .
  ?page a kg:Page ; kg:pageNumber ?pageNumber ; kg:contains ?block .
  ?block (kg:refersToFigure|kg:refersToTable) ?target ; kg:text ?text .
  ?target kg:label ?label .
}
ORDER BY ?pageNumber ?block""",
    ("doc", "label"),
)

SECTION_ITEMS = Query(
    "section_items",
    "Which blocks and assets sit under a section, subsections included? (kg:contains+)",
    """SELECT DISTINCT ?section ?item ?type WHERE {
  ?section kg:contains+ ?item .
  ?item a ?type .
  FILTER(?type != kg:Section)
}
ORDER BY ?item""",
    ("section",),
)

SECTION_TRAIL = Query(
    "section_trail",
    "Which sections hold an item, outermost first? (inverse kg:contains+)",
    """SELECT DISTINCT ?item ?level ?title WHERE {
  ?section a kg:Section ; kg:contains+ ?item ; kg:level ?level ; kg:title ?title .
}
ORDER BY ?level""",
    ("item",),
)

DEPICTS_OR_EXPLAINS = Query(
    "depicts_or_explains",
    "CQ1: Which assets depict or explain an entity, or the same entity in another of the "
    "user's documents, with page and provenance?",
    """SELECT DISTINCT ?concept ?filename ?pageNumber ?asset ?edge ?method ?confidence WHERE {
  ?concept (kg:sameAs|^kg:sameAs)? ?entity .
  ?asset ?p ?entity .
  VALUES ?p { kg:depicts kg:explains }
  ?ev rdf:subject ?asset ; rdf:predicate ?p ; rdf:object ?entity ;
      kg:method ?method ; kg:onPage ?page .
  OPTIONAL { ?ev kg:confidence ?confidence }
  ?page kg:pageNumber ?pageNumber .
  ?doc a kg:Document ; kg:filename ?filename ; kg:contains ?page .
  BIND(STRAFTER(STR(?p), "#") AS ?edge)
}
ORDER BY ?filename ?pageNumber ?asset""",
    ("concept",),
)

CO_OCCURRING = Query(
    "co_occurring",
    "CQ3: Which entities appear together with an entity, in text and in visuals?",
    """SELECT DISTINCT ?concept ?filename ?other ?modality WHERE {
  ?concept (kg:sameAs|^kg:sameAs)? ?entity .
  ?entity kg:inDocument/kg:filename ?filename .
  ?item (kg:mentions|kg:depicts) ?entity, ?entity2 ; a ?type .
  FILTER(?entity2 != ?entity)
  ?entity2 rdfs:label ?other .
  BIND(IF(?type = kg:TextBlock, "text", IF(?type = kg:Table, "table", "visual")) AS ?modality)
}
ORDER BY ?filename ?other ?modality""",
    ("concept",),
)

_CROSS_DOC = """SELECT DISTINCT ?concept ?minConfidence ?fromFile ?fromBlock ?via ?linkConfidence
       ?toFile ?toPage ?toAsset ?toType WHERE {
  ?fromNode kg:mentions ?concept ; kg:blockId ?fromBlock .
  ?concept kg:inDocument ?docA .
  ?docA kg:filename ?fromFile .
  ?concept COOCCURS ?a .
  ?a (kg:sameAs|^kg:sameAs) ?b .
  ?link rdf:predicate kg:sameAs ; kg:confidence ?linkConfidence ;
        (rdf:subject|rdf:object) ?a, ?b .
  FILTER(?a != ?b && ?linkConfidence >= ?minConfidence)
  ?b COOCCURS ?e .
  ?e rdfs:label ?via .
  ?visual kg:depicts ?e ; kg:assetId ?toAsset ; a ?toType .
  ?pageB a kg:Page ; kg:contains ?visual ; kg:pageNumber ?toPage .
  ?docB a kg:Document ; kg:filename ?toFile ; kg:contains ?pageB .
  FILTER(?docA != ?docB)
}
ORDER BY ?fromBlock ?via ?toFile ?toAsset"""

CROSS_DOC_PATH = Query(
    "cross_doc_path",
    "CQ4: From text in document A that mentions a concept, which visual evidence in document "
    "B is reachable through at most one co-occurrence hop on each side of a SAME_AS link?",
    _CROSS_DOC.replace("COOCCURS", "kg:coOccursWith?"),
    ("concept", "minConfidence"),
)

CROSS_DOC_UNBOUNDED = Query(
    "cross_doc_unbounded",
    "CQ4 with kg:coOccursWith* instead of kg:coOccursWith?, to show what the hop limit saves.",
    _CROSS_DOC.replace("COOCCURS", "kg:coOccursWith*"),
    ("concept", "minConfidence"),
)

EVIDENCE_FOR = Query(
    "evidence_for",
    "Where does an edge between two nodes come from: method, model, confidence, page, text?",
    """SELECT ?s ?o ?edge ?method ?modelId ?confidence ?pageNumber ?snippet WHERE {
  ?ev a kg:Evidence ; rdf:subject ?s ; rdf:predicate ?p ; rdf:object ?o ;
      kg:method ?method ; kg:snippet ?snippet .
  OPTIONAL { ?ev kg:modelId ?modelId }
  OPTIONAL { ?ev kg:confidence ?confidence }
  OPTIONAL { ?ev kg:onPage/kg:pageNumber ?pageNumber }
  BIND(STRAFTER(STR(?p), "#") AS ?edge)
}
ORDER BY ?edge""",
    ("s", "o"),
)

ALL = [
    ASSETS_ON_PAGE,
    TEXT_REFERRING_TO,
    SECTION_ITEMS,
    SECTION_TRAIL,
    DEPICTS_OR_EXPLAINS,
    CO_OCCURRING,
    CROSS_DOC_PATH,
    EVIDENCE_FOR,
]
