"""KAN-17 competency queries: five stored templates, deterministic scope and negative edges."""

import pytest
from pyoxigraph import NamedNode, RdfFormat, Store

from graph.conftest import structure_document
from kanggraph_rag.graph import competency
from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import (
    CQ1_VISUAL_ELEMENTS,
    CQ2_SECTION_REFERENCES,
    CQ3_CO_OCCURRING_ENTITIES,
    CQ4_CROSS_DOCUMENT_EVIDENCE,
    CQ5_MULTIMODAL_SUBGRAPH,
    TEMPLATES,
    load_document_graph,
)
from kanggraph_rag.graph.semantic import (
    LINK_METHOD,
    SemanticEdge,
    SemanticEvidence,
    SemanticPayload,
    link_same_as,
    owner_entity_index,
    semantic_payload,
)
from kanggraph_rag.types import DocumentInventory

OWNER = "owner-a"


def unit(page: int, *names: str, kind: str = "text", unit_id: str | None = None):
    entities = tuple(
        ExtractedEntity(name=name, confidence=0.9, explained=kind == "text") for name in names
    )
    identifier = unit_id or f"page/{page}"
    return UnitExtraction(
        unit=identifier,
        page=page,
        kind=kind,
        excerpt=f"{identifier} excerpt",
        entities=entities,
        model_id="test/model-returned",
    )


def semantic(inventory: DocumentInventory, *units: UnitExtraction) -> SemanticPayload:
    return semantic_payload(
        inventory, DocumentExtraction(doc_id=inventory.doc_id, units=tuple(units))
    )


def store_with(inventories: list[tuple[DocumentInventory, SemanticPayload]], owner: str = OWNER):
    store = Store()
    for inventory, payload in inventories:
        base = document_iri(inventory.doc_id)
        load_document_graph(store, base, build_turtle(inventory, owner, payload))
    return store


def inject(store: Store, graph_iri: str, turtle: str) -> None:
    store.load(
        input=turtle.encode("utf-8"),
        format=RdfFormat.TURTLE,
        to_graph=NamedNode(graph_iri),
    )


def test_competency_templates_are_registered_and_guarded():
    assert TEMPLATES["cq1_visual_elements"] is CQ1_VISUAL_ELEMENTS
    assert TEMPLATES["cq2_section_references"] is CQ2_SECTION_REFERENCES
    assert TEMPLATES["cq3_co_occurring_entities"] is CQ3_CO_OCCURRING_ENTITIES
    assert TEMPLATES["cq4_cross_document_evidence"] is CQ4_CROSS_DOCUMENT_EVIDENCE
    assert TEMPLATES["cq5_multimodal_subgraph"] is CQ5_MULTIMODAL_SUBGRAPH
    for template in (
        CQ1_VISUAL_ELEMENTS,
        CQ2_SECTION_REFERENCES,
        CQ3_CO_OCCURRING_ENTITIES,
        CQ4_CROSS_DOCUMENT_EVIDENCE,
        CQ5_MULTIMODAL_SUBGRAPH,
    ):
        assert template.body.lstrip().startswith("PREFIX kg:")
        assert "SELECT DISTINCT" in template.body
        words = set(template.body.upper().split())
        assert not words & {"INSERT", "DELETE", "LOAD", "GRAPH", "SERVICE"}


def test_cq1_returns_the_visual_asset_depicting_an_entity(inventory, owner):
    payload = semantic(
        inventory,
        unit(2, "Pipeline", kind="visual", unit_id="asset/asset-0002"),
        unit(2, "Pipeline"),
    )
    store = store_with([(inventory, payload)])
    base = document_iri(inventory.doc_id)

    rows = competency.cq1_visual_elements(
        store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline"
    )

    assert [(row["assetId"], row["relation"], row["page"], row["entityLabel"]) for row in rows] == [
        ("asset-0002", "depicts", "2", "Pipeline")
    ]
    same = competency.cq1_visual_elements(
        store,
        owner_id=owner,
        documents=[inventory.doc_id],
        entity=f"{base}entity/pipeline",
    )
    assert same == rows


def test_cq2_returns_section_text_referring_to_a_figure_or_table(inventory, owner):
    payload = semantic(inventory, unit(1, "Pipeline"))
    store = store_with([(inventory, payload)])
    base = document_iri(inventory.doc_id)

    rows = competency.cq2_section_references(
        store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline"
    )

    assert {(row["relation"], row["assetId"]) for row in rows} == {
        ("refersToFigure", "asset-0002"),
        ("refersToTable", "asset-0001"),
    }
    assert {row["sectionTitle"] for row in rows} == {"Introduction", "Method"}
    assert {row["block"] for row in rows} == {
        f"{base}block/p1-1",
        f"{base}block/p1-4",
    }
    assert all(row["text"] for row in rows)


def test_cq3_returns_co_occurring_entities_with_text_and_visual_context(inventory, owner):
    payload = semantic(
        inventory,
        unit(1, "Pipeline", "Router"),
        unit(2, "Pipeline", "Router", kind="visual", unit_id="asset/asset-0002"),
    )
    store = store_with([(inventory, payload)])

    rows = competency.cq3_co_occurring_entities(
        store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline"
    )

    assert {(row["label"], row["context"]) for row in rows} == {
        ("Router", "text"),
        ("Router", "visual"),
    }
    assert {row["normalizedName"] for row in rows} == {"pipeline"}


def test_cq4_follows_same_as_to_visual_and_table_evidence_by_name_or_iri(inventory, owner):
    target_inventory = structure_document("other.pdf")
    source = semantic(inventory, unit(1, "Pipeline"))
    target = semantic(
        target_inventory,
        unit(1, "Pipeline"),
        unit(2, "Pipeline", kind="visual", unit_id="asset/asset-0002"),
    )
    index = owner_entity_index(
        {document_iri(inventory.doc_id): build_turtle(inventory, owner, source)}, owner
    )
    linked = link_same_as(target, index)
    store = store_with([(inventory, source), (target_inventory, linked)])

    rows = competency.cq4_cross_document_evidence(
        store,
        owner_id=owner,
        source_document=inventory.doc_id,
        target_document=target_inventory.doc_id,
        entity="pipeline",
    )
    by_iri = competency.cq4_cross_document_evidence(
        store,
        owner_id=owner,
        source_document=inventory.doc_id,
        target_document=target_inventory.doc_id,
        entity=f"{document_iri(inventory.doc_id)}entity/pipeline",
    )

    assert by_iri == rows
    assert {(row["sourceUnit"], row["sourcePage"]) for row in rows} == {
        (f"{document_iri(inventory.doc_id)}page/1", "1")
    }
    assert {(row["evidenceId"], row["evidenceRole"]) for row in rows} == {
        ("asset-0002", "depicts_or_explains"),
        ("asset-0002", "referenced_by_text"),
        ("asset-0001", "referenced_by_text"),
    }
    assert all(row["targetDoc"] == document_iri(target_inventory.doc_id) for row in rows)
    assert all(row["normalizedName"] == "pipeline" for row in rows)


def test_cq4_is_empty_when_source_and_target_are_the_same_document(inventory, owner):
    payload = semantic(inventory, unit(1, "Pipeline"))
    store = store_with([(inventory, payload)])

    assert (
        competency.cq4_cross_document_evidence(
            store,
            owner_id=owner,
            source_document=inventory.doc_id,
            target_document=inventory.doc_id,
            entity="pipeline",
        )
        == []
    )


def test_cq5_returns_a_deterministic_bounded_grounded_subgraph(inventory, owner):
    payload = semantic(
        inventory,
        unit(1, "Pipeline", "Router"),
        unit(2, "Pipeline", kind="visual", unit_id="asset/asset-0002"),
    )
    store = store_with([(inventory, payload)])
    question = "Which text and figure evidence explains the Pipeline Router?"

    first = competency.cq5_multimodal_subgraph(
        store, owner_id=owner, documents=[inventory.doc_id], question=question, max_nodes=4
    )
    second = competency.cq5_multimodal_subgraph(
        store, owner_id=owner, documents=[inventory.doc_id], question=question, max_nodes=4
    )

    assert first == second
    assert 0 < len(first) <= 4
    assert "depicts" in {row["relation"] for row in first}
    assert all(row["evidence"] is not None for row in first)
    assert (
        competency.cq5_multimodal_subgraph(
            store, owner_id=owner, documents=[inventory.doc_id], question="unrelated zebra"
        )
        == []
    )


def test_competency_scope_refuses_a_foreign_owner_and_foreign_entity_iri(inventory, owner):
    payload = semantic(inventory, unit(1, "Pipeline"))
    store = store_with([(inventory, payload)])
    foreign = document_iri(structure_document("other.pdf").doc_id)

    with pytest.raises(competency.CompetencyScopeError, match="owner"):
        competency.cq1_visual_elements(
            store, owner_id="owner-b", documents=[inventory.doc_id], entity="pipeline"
        )
    with pytest.raises(competency.CompetencyScopeError, match="outside"):
        competency.resolve_entity_iris(
            store,
            owner_id=owner,
            documents=[inventory.doc_id],
            entity=f"{foreign}entity/pipeline",
        )
    with pytest.raises(competency.CompetencyScopeError, match="outside"):
        competency.cq1_visual_elements(
            store,
            owner_id=owner,
            documents=[inventory.doc_id],
            entity=f"{foreign}entity/pipeline",
        )


def test_competency_scope_refuses_foreign_owner_target_and_unselected_documents(inventory, owner):
    other_inventory = structure_document("other.pdf")
    store = store_with([(inventory, semantic(inventory, unit(1, "Pipeline")))], owner=owner)
    other_base = document_iri(other_inventory.doc_id)
    load_document_graph(
        store,
        other_base,
        build_turtle(other_inventory, "owner-b", semantic(other_inventory, unit(1, "Pipeline"))),
    )

    with pytest.raises(competency.CompetencyScopeError, match="owner"):
        competency.cq4_cross_document_evidence(
            store,
            owner_id=owner,
            source_document=inventory.doc_id,
            target_document=other_inventory.doc_id,
            entity="pipeline",
        )
    assert (
        competency.cq1_visual_elements(
            store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline"
        )
        == []
    )
    with pytest.raises(competency.CompetencyScopeError, match="outside"):
        competency.resolve_entity_iris(
            store,
            owner_id=owner,
            documents=[inventory.doc_id],
            entity=f"{other_base}entity/pipeline",
        )


def test_competency_rejects_a_malicious_visual_edge_returned_from_a_selected_graph(
    inventory, owner
):
    payload = semantic(inventory, unit(1, "Pipeline"))
    store = store_with([(inventory, payload)])
    base = document_iri(inventory.doc_id)
    foreign_asset = "https://kanggraph.example/id/doc/foreign/asset/asset-0001"
    inject(
        store,
        base,
        f"""@prefix kg: <{kg.KG}> .
<{foreign_asset}> a kg:Figure ; kg:ownerId "{owner}" ; kg:depicts <{base}entity/pipeline> .
""",
    )

    with pytest.raises(competency.CompetencyScopeError, match="outside"):
        competency.cq1_visual_elements(
            store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline"
        )


def test_cq4_rejects_a_raw_same_as_edge_without_evidence(inventory, owner):
    target_inventory = structure_document("other.pdf")
    source = semantic(inventory, unit(1, "Pipeline"))
    target = semantic(target_inventory, unit(1, "Pipeline"))
    store = store_with([(inventory, source), (target_inventory, target)])
    source_base = document_iri(inventory.doc_id)
    target_base = document_iri(target_inventory.doc_id)
    inject(
        store,
        target_base,
        f"""@prefix kg: <{kg.KG}> .
<{target_base}entity/pipeline> kg:sameAs <{source_base}entity/pipeline> .
""",
    )

    assert (
        competency.cq4_cross_document_evidence(
            store,
            owner_id=owner,
            source_document=inventory.doc_id,
            target_document=target_inventory.doc_id,
            entity="pipeline",
        )
        == []
    )


def test_cq4_rejects_a_same_as_edge_between_different_normalized_names(inventory, owner):
    target_inventory = structure_document("other.pdf")
    source = semantic(inventory, unit(1, "Pipeline"))
    target = semantic(
        target_inventory,
        unit(1, "Router"),
        unit(2, "Router", kind="visual", unit_id="asset/asset-0002"),
    )
    source_base = document_iri(inventory.doc_id)
    target_base = document_iri(target_inventory.doc_id)
    bad_edge = SemanticEdge(
        subject=f"{target_base}entity/router",
        predicate=kg.SAME_AS,
        object=f"{source_base}entity/pipeline",
        evidence=SemanticEvidence(
            page=1,
            source="normalizedName",
            snippet="router",
            method=LINK_METHOD,
            confidence=0.5,
        ),
    )
    forged = target.model_copy(update={"edges": target.edges + (bad_edge,)})
    store = store_with([(inventory, source), (target_inventory, forged)])

    assert (
        competency.cq4_cross_document_evidence(
            store,
            owner_id=owner,
            source_document=inventory.doc_id,
            target_document=target_inventory.doc_id,
            entity="pipeline",
        )
        == []
    )


def test_competency_bounds_and_rejects_bad_limits(inventory, owner):
    payload = semantic(
        inventory,
        unit(1, "Pipeline", "Router"),
        unit(2, "Pipeline", "Router", kind="visual", unit_id="asset/asset-0002"),
    )
    store = store_with([(inventory, payload)])

    assert (
        len(
            competency.cq3_co_occurring_entities(
                store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline", max_rows=1
            )
        )
        == 1
    )
    assert (
        competency.cq3_co_occurring_entities(
            store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline", max_rows=0
        )
        == []
    )
    with pytest.raises(ValueError, match="max_rows"):
        competency.cq1_visual_elements(
            store, owner_id=owner, documents=[inventory.doc_id], entity="pipeline", max_rows=-1
        )
