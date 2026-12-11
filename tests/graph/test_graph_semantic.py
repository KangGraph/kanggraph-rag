"""Semantic-layer tests: extraction to entities, edges, evidence and cross-document links."""

import pytest
from pyoxigraph import QuerySolutions, RdfFormat, Store

from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph import semantic
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import (
    DocumentExtraction,
    ExtractedEntity,
    UnitExtraction,
)
from kanggraph_rag.graph.semantic import (
    SemanticEdge,
    SemanticEntity,
    SemanticEvidence,
    SemanticPayload,
    link_same_as,
    owner_entity_index,
    semantic_payload,
)
from kanggraph_rag.types import DocumentInventory


def text_unit(page: int, *entities: ExtractedEntity) -> UnitExtraction:
    return UnitExtraction(
        unit=f"page/{page}",
        page=page,
        kind="text",
        excerpt=f"page {page} text",
        entities=entities,
        model_id="test/model-returned",
    )


def visual_unit(asset_id: str, page: int, *entities: ExtractedEntity) -> UnitExtraction:
    return UnitExtraction(
        unit=f"asset/{asset_id}",
        page=page,
        kind="visual",
        excerpt=f"Figure on page {page}",
        entities=entities,
        model_id="test/model-returned",
    )


def name(
    value: str, confidence: float = 0.8, *, explained: bool = False, aliases=()
) -> ExtractedEntity:
    return ExtractedEntity(
        name=value, aliases=list(aliases), confidence=confidence, explained=explained
    )


def extraction(inventory: DocumentInventory, *units: UnitExtraction) -> DocumentExtraction:
    return DocumentExtraction(doc_id=inventory.doc_id, units=units)


def load(turtle: str) -> Store:
    graph = Store()
    graph.load(input=turtle.encode("utf-8"), format=RdfFormat.TURTLE)
    return graph


def triples(graph: Store) -> set[tuple[str, str, str]]:
    rows = graph.query("SELECT ?s ?p ?o WHERE { ?s ?p ?o }")
    assert isinstance(rows, QuerySolutions)
    return {(row["s"].value, row["p"].value, row["o"].value) for row in rows}


def objects(graph: set[tuple[str, str, str]], subject: str, predicate: str) -> list[str]:
    return sorted(object_ for s, p, object_ in graph if (s, p) == (subject, predicate))


def test_semantic_merges_one_entity_by_normalised_name_and_keeps_its_aliases(
    inventory: DocumentInventory,
):
    payload = semantic_payload(
        inventory,
        extraction(
            inventory,
            text_unit(1, name("KangGraph Router", 0.6, aliases=["KGR", "the router"])),
            text_unit(2, name("kanggraph  router!", 0.9, aliases=["KGR Service"])),
        ),
    )

    assert len(payload.entities) == 1
    entity = payload.entities[0]
    assert entity.normalized_name == "kanggraph router"
    assert entity.iri == f"{document_iri(inventory.doc_id)}entity/kanggraph-router"
    assert entity.label == "KangGraph Router"
    assert entity.aliases == ("KGR", "the router", "KGR Service")
    assert entity.confidence == 0.9


def test_semantic_edges_name_the_unit_that_produced_them(inventory: DocumentInventory):
    base = document_iri(inventory.doc_id)
    payload = semantic_payload(
        inventory,
        extraction(
            inventory,
            text_unit(1, name("Adaptive Retrieval", explained=True), name("BGE-M3")),
            visual_unit("asset-0002", 2, name("Adaptive Retrieval", 0.7)),
        ),
    )

    edges = {(edge.subject, edge.predicate, edge.object) for edge in payload.edges}
    entity = f"{base}entity/adaptive-retrieval"
    assert (f"{base}page/1", kg.MENTIONS, entity) in edges
    assert (f"{base}page/1", kg.EXPLAINS, entity) in edges
    assert (f"{base}asset/asset-0002", kg.DEPICTS, entity) in edges
    # Only the explained entity gets an explains edge; a merely named one does not.
    assert (f"{base}page/1", kg.EXPLAINS, f"{base}entity/bge-m3") not in edges
    assert all(edge.evidence.method == "llm" for edge in payload.edges)


def test_semantic_derives_two_way_co_occurrence_from_the_mentions(
    inventory: DocumentInventory,
):
    payload = semantic_payload(
        inventory,
        extraction(inventory, text_unit(1, name("Alpha"), name("Beta"), name("Gamma"))),
    )

    base = document_iri(inventory.doc_id)
    pairs = set(payload.co_occurrences)
    assert (f"{base}entity/alpha", f"{base}entity/beta") in pairs
    assert (f"{base}entity/beta", f"{base}entity/alpha") in pairs
    assert len(payload.co_occurrences) == 6
    assert payload.skipped_co_occurrences == 0


def test_semantic_caps_co_occurrence_and_counts_what_it_dropped(
    inventory: DocumentInventory, monkeypatch
):
    monkeypatch.setattr(semantic, "MAX_CO_OCCURRENCES", 4)
    payload = semantic_payload(
        inventory,
        extraction(inventory, text_unit(1, name("Alpha"), name("Beta"), name("Gamma"))),
    )

    assert len(payload.co_occurrences) == 4
    assert payload.skipped_co_occurrences == 2


def test_semantic_build_writes_one_evidence_node_per_extracted_edge(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    payload = semantic_payload(
        inventory,
        extraction(inventory, text_unit(1, name("Adaptive Retrieval", 0.75, explained=True))),
    )
    graph = triples(load(build_turtle(inventory, owner, payload)))

    entity = f"{base}entity/adaptive-retrieval"
    assert objects(graph, entity, kg.RDF_TYPE) == [kg.ENTITY]
    assert objects(graph, entity, kg.LABEL) == ["Adaptive Retrieval"]
    assert objects(graph, entity, kg.NORMALIZED_NAME) == ["adaptive retrieval"]
    assert objects(graph, entity, kg.OWNER_ID) == [owner]
    assert objects(graph, entity, kg.DOC_ID) == [inventory.doc_id]
    assert objects(graph, f"{base}page/1", kg.MENTIONS) == [entity]
    assert objects(graph, f"{base}page/1", kg.EXPLAINS) == [entity]

    evidence = sorted(node for node in {s for s, _, _ in graph} if "/evidence/" in node)
    assert evidence == [f"{base}evidence/1", f"{base}evidence/2"]
    described = {
        (object_, objects(graph, node, kg.RDF_PREDICATE)[0])
        for node in evidence
        for object_ in objects(graph, node, kg.RDF_SUBJECT)
    }
    assert described == {(f"{base}page/1", kg.MENTIONS), (f"{base}page/1", kg.EXPLAINS)}

    first = evidence[0]
    assert objects(graph, first, kg.RDF_TYPE) == [kg.EVIDENCE]
    assert objects(graph, first, kg.RDF_OBJECT) == [entity]
    assert objects(graph, first, kg.IN_DOCUMENT) == [base]
    assert objects(graph, first, kg.ON_PAGE) == [f"{base}page/1"]
    assert objects(graph, first, kg.SOURCE) == ["text"]
    assert objects(graph, first, kg.METHOD) == ["llm"]
    assert objects(graph, first, kg.SNIPPET) == ["page 1 text"]
    assert objects(graph, first, kg.CONFIDENCE) == ["0.75"]
    assert objects(graph, first, kg.OWNER_ID) == [owner]
    assert objects(graph, first, kg.DOC_ID) == [inventory.doc_id]


def test_semantic_build_is_byte_identical_when_the_same_payload_is_rebuilt(
    inventory: DocumentInventory, owner: str
):
    payload = semantic_payload(
        inventory, extraction(inventory, text_unit(1, name("Alpha"), name("Beta")))
    )

    assert build_turtle(inventory, owner, payload) == build_turtle(inventory, owner, payload)


def test_semantic_build_refuses_a_node_of_another_document(
    inventory: DocumentInventory, owner: str
):
    foreign = SemanticEntity(
        iri="https://kanggraph.example/id/doc/someone-else/entity/alpha",
        label="Alpha",
        normalized_name="alpha",
        confidence=0.5,
    )
    payload = SemanticPayload(entities=(foreign,))
    with pytest.raises(ValueError, match="outside this document"):
        build_turtle(inventory, owner, payload)

    base = document_iri(inventory.doc_id)
    edge = SemanticEdge(
        subject=f"{base}page/1",
        predicate=kg.MENTIONS,
        object=foreign.iri,
        evidence=SemanticEvidence(page=1, source="text", confidence=0.5),
    )
    with pytest.raises(ValueError, match="outside this document"):
        build_turtle(inventory, owner, SemanticPayload(edges=(edge,)))
    with pytest.raises(ValueError, match="not an extracted relation"):
        build_turtle(
            inventory,
            owner,
            SemanticPayload(edges=(edge.model_copy(update={"predicate": kg.CONTAINS}),)),
        )
    outside = edge.model_copy(update={"object": "https://kanggraph.example/id/doc/x/entity/alpha"})
    with pytest.raises(ValueError, match="outside this document"):
        build_turtle(inventory, owner, SemanticPayload(edges=(outside,)))


def two_documents(inventory: DocumentInventory, other_inventory: DocumentInventory):
    first = semantic_payload(
        inventory, extraction(inventory, text_unit(1, name("Adaptive Retrieval", 0.9)))
    )
    second = semantic_payload(
        other_inventory, extraction(other_inventory, text_unit(1, name("adaptive retrieval", 0.6)))
    )
    return first, second


def test_semantic_same_as_links_one_entity_across_the_same_owners_documents(
    inventory: DocumentInventory, other_inventory: DocumentInventory, owner: str
):
    first, second = two_documents(inventory, other_inventory)
    index = owner_entity_index(
        {document_iri(inventory.doc_id): build_turtle(inventory, owner, first)}, owner
    )
    linked = link_same_as(second, index)

    base = document_iri(other_inventory.doc_id)
    target = f"{document_iri(inventory.doc_id)}entity/adaptive-retrieval"
    same_as = [edge for edge in linked.edges if edge.predicate == kg.SAME_AS]
    assert len(same_as) == 1
    assert (same_as[0].subject, same_as[0].object) == (
        f"{base}entity/adaptive-retrieval",
        target,
    )
    # The confidence is this document's extraction confidence, not a name similarity.
    assert same_as[0].evidence.confidence == 0.6
    assert same_as[0].evidence.method == "exact-normalised-name"
    assert same_as[0].evidence.snippet == "adaptive retrieval"

    turtle = build_turtle(other_inventory, owner, linked)
    graph = triples(load(turtle))
    assert objects(graph, f"{base}entity/adaptive-retrieval", kg.SAME_AS) == [target]
    # The older document keeps no back edge: the link lives once, in the newer graph.
    assert objects(graph, target, kg.SAME_AS) == []


def test_semantic_same_as_never_reaches_another_owners_document(
    inventory: DocumentInventory, other_inventory: DocumentInventory
):
    mine, mine_again = two_documents(inventory, other_inventory)
    their_turtle = build_turtle(other_inventory, "owner-b", mine_again)
    their_index = owner_entity_index(
        {document_iri(other_inventory.doc_id): their_turtle}, "owner-a"
    )
    assert their_index == {}

    # Even when the caller hands over the foreign graph, ownership is filtered in code.
    index = owner_entity_index(
        {
            document_iri(inventory.doc_id): build_turtle(inventory, "owner-a", mine),
            document_iri(other_inventory.doc_id): their_turtle,
        },
        "owner-a",
    )
    assert list(index) == ["adaptive retrieval"]
    assert [ref.document_iri for ref in index["adaptive retrieval"]] == [
        document_iri(inventory.doc_id)
    ]

    theirs = link_same_as(mine_again, owner_entity_index({}, "owner-a"))
    graph = triples(load(build_turtle(other_inventory, "owner-b", theirs)))
    assert not [triple for triple in graph if triple[1] == kg.SAME_AS]


def test_semantic_payload_of_a_visual_unit_uses_the_asset_iri(inventory: DocumentInventory):
    payload = semantic_payload(
        inventory, extraction(inventory, visual_unit("asset-0002", 2, name("Router")))
    )

    base = document_iri(inventory.doc_id)
    assert [edge.subject for edge in payload.edges] == [f"{base}asset/asset-0002"]
    assert payload.edges[0].evidence.source == "visual"
    assert payload.edges[0].evidence.page == 2
