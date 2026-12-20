import random
from decimal import Decimal
from pathlib import Path

from rdflib import OWL, RDF, Graph, Literal

from k1.build import (
    KG,
    asset_iri,
    block_iri,
    build_document_graph,
    entity_iri,
    page_iri,
    section_iri,
)
from k1.sample import battery_report, sample_corpus, solar_study
from k1.synthetic import synthetic_document

ONTOLOGY = Path(__file__).resolve().parent.parent / "ontology" / "kanggraph.ttl"


def solar_graph() -> tuple[str, Graph]:
    inventory, semantic = solar_study()
    return inventory.doc_id, build_document_graph(inventory, semantic)


def test_every_class_and_property_used_is_declared_in_the_ontology():
    ontology = Graph().parse(ONTOLOGY, format="turtle")
    declared = set(ontology.subjects(RDF.type, OWL.Class))
    declared |= set(ontology.subjects(RDF.type, OWL.ObjectProperty))
    declared |= set(ontology.subjects(RDF.type, OWL.DatatypeProperty))
    for inventory, semantic in sample_corpus():
        g = build_document_graph(inventory, semantic)
        used = {p for p in g.predicates() if str(p).startswith(str(KG))}
        used |= {o for o in g.objects(None, RDF.type) if str(o).startswith(str(KG))}
        assert used - declared == set()


def test_sections_nest_and_run_on_across_a_page_break():
    d, g = solar_graph()
    results, seasonal = section_iri(d, 2), section_iri(d, 3)
    assert g.value(results, KG.title) == Literal("2 Results")
    assert (results, KG.contains, seasonal) in g
    assert g.value(seasonal, KG.level) == Literal(2)
    # Page 3 starts with text that belongs to Results, before the 2.1 heading.
    assert (results, KG.contains, block_iri(d, "p3-0")) in g
    assert (seasonal, KG.contains, block_iri(d, "p3-0")) not in g
    assert (seasonal, KG.contains, asset_iri(d, "asset-0003")) in g


def test_assets_take_their_reading_position_from_the_bbox():
    d, g = solar_graph()
    order = {
        int(g.value(node, KG.readingOrder)): node for node in g.objects(page_iri(d, 1), KG.contains)
    }
    assert [order[i] for i in sorted(order)] == [
        block_iri(d, "p1-0"),
        block_iri(d, "p1-1"),
        block_iri(d, "p1-2"),
        asset_iri(d, "asset-0001"),
        block_iri(d, "p1-4"),
    ]
    assert (asset_iri(d, "asset-0001"), RDF.type, KG.Diagram) in g


def test_references_skip_caption_blocks_and_carry_evidence():
    d, g = solar_graph()
    assert set(g.subject_objects(KG.refersToFigure)) == {
        (block_iri(d, "p1-2"), asset_iri(d, "asset-0001")),
        (block_iri(d, "p2-1"), asset_iri(d, "asset-0002")),
    }
    assert set(g.subject_objects(KG.refersToTable)) == {
        (block_iri(d, "p3-2"), asset_iri(d, "asset-0003")),
    }
    evidence = next(g.subjects(RDF.predicate, KG.refersToTable))
    assert g.value(evidence, KG.method) == Literal("label-regex")
    assert g.value(evidence, KG.onPage) == page_iri(d, 3)


def test_every_semantic_edge_has_one_evidence_node():
    d, g = solar_graph()
    for predicate in (KG.mentions, KG.depicts, KG.explains, KG.coOccursWith):
        for s, o in g.subject_objects(predicate):
            nodes = [
                ev
                for ev in g.subjects(RDF.predicate, predicate)
                if {g.value(ev, RDF.subject), g.value(ev, RDF.object)} == {s, o}
            ]
            assert len(nodes) == 1, (s, predicate, o)
            assert g.value(nodes[0], KG.method) is not None
            assert g.value(nodes[0], KG.onPage) is not None
            assert g.value(nodes[0], KG.source) is not None


def test_entities_belong_to_their_document():
    d, g = solar_graph()
    entity = entity_iri(d, "efficiency")
    assert (entity, RDF.type, KG.Entity) in g
    assert str(entity).startswith(f"https://kanggraph.example/id/doc/{d}/")


def test_same_as_links_the_later_document_with_evidence_and_confidence():
    inventory, semantic = battery_report()
    g = build_document_graph(inventory, semantic)
    here = entity_iri(inventory.doc_id, "efficiency")
    there = entity_iri("a1b2c3d4e5f6", "efficiency")
    assert (here, KG.sameAs, there) in g
    evidence = next(g.subjects(RDF.predicate, KG.sameAs))
    assert g.value(evidence, RDF.subject) == here
    assert g.value(evidence, RDF.object) == there
    assert g.value(evidence, KG.confidence) == Literal(Decimal("0.91"))
    assert g.value(evidence, KG.method) == Literal("name-embedding-match")


def test_co_occurrence_is_stored_in_both_directions():
    inventory, semantic = battery_report()
    g = build_document_graph(inventory, semantic)
    battery = entity_iri(inventory.doc_id, "battery")
    efficiency = entity_iri(inventory.doc_id, "efficiency")
    assert (battery, KG.coOccursWith, efficiency) in g
    assert (efficiency, KG.coOccursWith, battery) in g


def test_decimals_are_written_in_canonical_form(tmp_path):
    _, g = solar_graph()
    path = tmp_path / "doc.ttl"
    g.serialize(path, format="turtle")
    text = path.read_text()
    assert "kg:confidence 0.9 ;" in text
    assert "kg:bboxX0 72.0 ;" in text


def test_turtle_round_trip_keeps_every_triple(tmp_path):
    _, g = solar_graph()
    path = tmp_path / "doc.ttl"
    g.serialize(path, format="turtle")
    assert len(Graph().parse(path, format="turtle")) == len(g)


def test_synthetic_documents_validate_and_link_only_shared_names():
    rng = random.Random(1)
    first, first_semantic = synthetic_document(0, 6, 30, rng)
    second, second_semantic = synthetic_document(
        1, 6, 30, rng, link_to=(first.doc_id, set(first_semantic.entities))
    )
    assert second_semantic.same_as
    for link in second_semantic.same_as:
        assert link.other_slug in first_semantic.entities
        assert link.slug in second_semantic.entities
    assert len(build_document_graph(second, second_semantic)) > 0
