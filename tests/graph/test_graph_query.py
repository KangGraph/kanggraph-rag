import pytest
from pyoxigraph import NamedNode, RdfFormat, Store

from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import (
    ADJACENT_PAGES,
    ASSETS_ON_PAGE,
    CO_OCCURRING,
    DEPICTS_OR_EXPLAINS,
    DOCUMENT_ASSETS,
    DOCUMENT_OWNERS,
    ENTITY_NAMES,
    EVIDENCE_FOR,
    MENTIONED_UNITS,
    PAGE_ENTITIES,
    SECTION_ITEMS,
    SECTION_TRAIL,
    TEMPLATES,
    TEXT_REFERRING_TO,
    QueryError,
    Template,
    load_document_graph,
    run_query,
)
from kanggraph_rag.graph.semantic import link_same_as, owner_entity_index, semantic_payload
from kanggraph_rag.types import DocumentInventory

PLACEHOLDER = "{values}"


def graph_with(inventories: list[DocumentInventory], owner: str) -> Store:
    store = Store()
    for inventory in inventories:
        load_document_graph(store, document_iri(inventory.doc_id), build_turtle(inventory, owner))
    return store


def visible(inventory: DocumentInventory) -> list[str]:
    return [document_iri(inventory.doc_id)]


def probe(name: str, where: str) -> Template:
    return Template(
        name=name,
        parameters={"asset": "iri", "needle": "literal"},
        body="PREFIX kg: <"
        + kg.KG
        + ">\nSELECT DISTINCT ?node WHERE {\n  "
        + PLACEHOLDER
        + "\n  "
        + where
        + "\n}",
    )


def test_only_the_provable_templates_ship():
    # KAN-16 added the four retrieval genuinely lacked: entity to its mentioning units, a
    # document's entity names, a document's declared owner, and its assets with their own captions.
    # KAN-32 adds canonical graph nodes for vector-seeded retrieval, and KAN-38 adds the reverse
    # page-to-mentioned-entity lookup used only when derived cross-PDF links exist.
    assert sorted(TEMPLATES) == [
        "adjacent_pages",
        "assets_on_page",
        "chunk_nodes",
        "co_occurring",
        "cq1_visual_elements",
        "cq2_section_references",
        "cq3_co_occurring_entities",
        "cq4_cross_document_evidence",
        "cq5_multimodal_subgraph",
        "depicts_or_explains",
        "document_assets",
        "document_owners",
        "entity_names",
        "evidence_for",
        "mentioned_units",
        "page_entities",
        "section_items",
        "section_trail",
        "text_referring_to",
    ]


def test_assets_on_page_returns_the_blocks_and_the_asset_in_reading_order(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    rows = run_query(
        graph_with([inventory], owner),
        ASSETS_ON_PAGE,
        {"doc": base, "page": 1},
        graphs=[base],
    )

    assert [row["node"].value for row in rows] == [
        f"{base}block/p1-0",
        f"{base}block/p1-1",
        f"{base}asset/asset-0001",
        f"{base}block/p1-3",
        f"{base}block/p1-4",
    ]
    assert [row["type"].value for row in rows] == [
        kg.TEXT_BLOCK,
        kg.TEXT_BLOCK,
        kg.TABLE,
        kg.TEXT_BLOCK,
        kg.TEXT_BLOCK,
    ]
    assert [row["readingOrder"].value for row in rows] == ["1", "2", "3", "4", "5"]
    assert rows[0]["chunkId"].value == f"{inventory.doc_id}-p1-0"


def test_text_referring_to_returns_the_paragraphs_that_name_the_figure(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    rows = run_query(
        graph_with([inventory], owner),
        TEXT_REFERRING_TO,
        {"asset": f"{base}asset/asset-0002"},
        graphs=[base],
    )

    assert [row["text"].value for row in rows] == [
        "The pipeline is shown in Figure 1.",
        "Figure 1 is repeated here.",
    ]
    assert [row["chunkId"].value for row in rows] == [
        f"{inventory.doc_id}-p1-0",
        f"{inventory.doc_id}-p2-0",
    ]


def test_section_items_includes_the_subsections_and_both_pages(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    rows = run_query(
        graph_with([inventory], owner),
        SECTION_ITEMS,
        {"section": f"{base}section/1"},
        graphs=[base],
    )

    assert {row["node"].value for row in rows} == {
        f"{base}section/2",
        f"{base}page/1",
        f"{base}page/2",
        f"{base}block/p1-0",
        f"{base}block/p1-1",
        f"{base}block/p1-3",
        f"{base}block/p1-4",
        f"{base}block/p2-0",
        f"{base}asset/asset-0001",
        f"{base}asset/asset-0002",
    }


def test_section_trail_returns_the_wrapping_sections_deepest_first(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    rows = run_query(
        graph_with([inventory], owner),
        SECTION_TRAIL,
        {"asset": f"{base}asset/asset-0002"},
        graphs=[base],
    )

    assert [(row["title"].value, row["level"].value) for row in rows] == [
        ("Method", "2"),
        ("Introduction", "1"),
    ]


def test_a_value_that_tries_to_close_the_string_matches_nothing(
    inventory: DocumentInventory, owner: str
):
    store = graph_with([inventory], owner)
    before = len(store)
    template = probe("text_probe", "?node kg:text ?needle .")

    graphs = visible(inventory)
    asset = f"{document_iri(inventory.doc_id)}asset/asset-0002"
    values = {"asset": asset, "needle": 'x" } DROP ALL # .'}

    assert run_query(store, template, values, graphs=graphs) == []
    assert len(store) == before
    other = {"asset": asset, "needle": "Unrelated text elsewhere"}
    assert run_query(store, template, other, graphs=graphs) == []
    found = {"asset": asset, "needle": "The pipeline is shown in Figure 1."}
    assert len(run_query(store, template, found, graphs=graphs)) == 1


def test_an_invalid_iri_parameter_is_refused(inventory: DocumentInventory, owner: str):
    store = graph_with([inventory], owner)
    with pytest.raises(QueryError, match="absolute IRI"):
        run_query(store, ASSETS_ON_PAGE, {"doc": 'https://x/" } ; DROP ALL #', "page": 1})
    with pytest.raises(QueryError, match="absolute IRI"):
        run_query(store, ASSETS_ON_PAGE, {"doc": "not-a-url", "page": 1})


def test_unknown_and_missing_parameters_are_refused(inventory: DocumentInventory, owner: str):
    store = graph_with([inventory], owner)
    asset = f"{document_iri(inventory.doc_id)}asset/asset-0002"

    with pytest.raises(QueryError, match="does not accept text"):
        run_query(store, TEXT_REFERRING_TO, {"asset": asset, "text": "Figure 1"})
    with pytest.raises(QueryError, match="requires asset"):
        run_query(store, TEXT_REFERRING_TO, {})
    with pytest.raises(QueryError, match="not an integer"):
        run_query(store, ASSETS_ON_PAGE, {"doc": document_iri(inventory.doc_id), "page": "one"})


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("DELETE WHERE { " + PLACEHOLDER + " ?s ?p ?o }", "read-only SELECT"),
        ("INSERT DATA { " + PLACEHOLDER + " <urn:s> <urn:p> <urn:o> }", "read-only SELECT"),
        ("SELECT * WHERE { " + PLACEHOLDER + " GRAPH ?g { ?s ?p ?o } }", "must not name GRAPH"),
        ("SELECT * WHERE { " + PLACEHOLDER + " SERVICE ?s { ?s ?p ?o } }", "SERVICE"),
        ("SELECT * FROM <urn:g> WHERE { " + PLACEHOLDER + " ?s ?p ?o }", "must not name FROM"),
        ("SELECT * WHERE { " + PLACEHOLDER + " ?s ?p ?o } LOAD <urn:g>", "must not name LOAD"),
    ],
)
def test_a_write_or_a_caller_chosen_graph_is_refused(body: str, message: str):
    with pytest.raises(QueryError, match=message):
        Template(name="refused", parameters={}, body=body)


def test_the_row_cap_bounds_the_output(inventory: DocumentInventory, owner: str):
    store = graph_with([inventory], owner)
    asset = f"{document_iri(inventory.doc_id)}asset/asset-0002"

    graphs = visible(inventory)
    rows = run_query(store, TEXT_REFERRING_TO, {"asset": asset}, graphs=graphs, max_rows=1)
    assert len(rows) == 1
    assert run_query(store, TEXT_REFERRING_TO, {"asset": asset}, graphs=graphs, max_rows=0) == []


def test_a_bounded_chain_stops_at_its_bound(inventory: DocumentInventory, owner: str):
    store = graph_with([inventory], owner)
    section = f"{document_iri(inventory.doc_id)}section/2"
    two_hops = probe("two_hops", "?asset kg:contains/kg:contains ?node .")
    three_hops = probe("three_hops", "?asset kg:contains/kg:contains/kg:contains ?node .")

    values = {"asset": section, "needle": ""}
    # Section -> page -> its blocks and assets is exactly two hops; a third hop finds nothing.
    assert len(run_query(store, two_hops, values, graphs=visible(inventory))) == 7
    assert run_query(store, three_hops, values, graphs=visible(inventory)) == []


def test_each_document_stays_in_its_own_named_graph(
    inventory: DocumentInventory, other_inventory: DocumentInventory, owner: str
):
    store = graph_with([inventory, other_inventory], owner)
    base = document_iri(inventory.doc_id)
    other = document_iri(other_inventory.doc_id)

    rows = run_query(store, ASSETS_ON_PAGE, {"doc": base, "page": 1}, graphs=[base])
    assert all(row["node"].value.startswith(base) for row in rows)
    # the same page number in the other document is invisible while only this graph is visible
    assert run_query(store, ASSETS_ON_PAGE, {"doc": other, "page": 1}, graphs=[base]) == []
    # nothing is visible until the caller names the graphs
    assert run_query(store, ASSETS_ON_PAGE, {"doc": base, "page": 1}) == []


def semantic_graph(
    inventories: list[DocumentInventory],
    owner: str,
    entities: dict[str, list[tuple[str, float, bool]]],
) -> Store:
    """One store whose every named graph carries entities extracted from its own page 1."""
    store = Store()
    for inventory in inventories:
        base = document_iri(inventory.doc_id)
        found = entities.get(base, [])
        extraction = DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt="page 1 text",
                    entities=tuple(
                        ExtractedEntity(name=name, confidence=confidence, explained=explained)
                        for name, confidence, explained in found
                    ),
                    model_id="test/model-returned",
                ),
            ),
        )
        payload = semantic_payload(inventory, extraction)
        load_document_graph(store, base, build_turtle(inventory, owner, payload))
    return store


def test_depicts_or_explains_returns_the_asset_that_depicts_and_the_text_that_explains(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    store = Store()
    extraction = DocumentExtraction(
        doc_id=inventory.doc_id,
        units=(
            UnitExtraction(
                unit="page/2",
                page=2,
                kind="text",
                excerpt="page 2 text",
                entities=(ExtractedEntity(name="Pipeline", confidence=0.9, explained=True),),
                model_id="test/model-returned",
            ),
            UnitExtraction(
                unit="asset/asset-0002",
                page=2,
                kind="visual",
                excerpt="Figure on page 2",
                entities=(ExtractedEntity(name="Pipeline", confidence=0.8),),
                model_id="test/model-returned",
            ),
        ),
    )
    payload = semantic_payload(inventory, extraction)
    load_document_graph(store, base, build_turtle(inventory, owner, payload))

    rows = run_query(
        store,
        DEPICTS_OR_EXPLAINS,
        {"entity": f"{base}entity/pipeline"},
        graphs=[base],
    )

    assert [(row["node"].value.rsplit("/", 1)[0], row["relation"].value) for row in rows] == [
        (f"{base}asset", "depicts"),
        (f"{base}page", "explains"),
    ]
    assert [row["page"].value for row in rows] == ["2", "2"]
    assert rows[0]["caption"].value == "Figure 1: pipeline overview"


def test_co_occurring_returns_the_entities_mentioned_with_it(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    store = semantic_graph(
        [inventory],
        owner,
        {base: [("Pipeline", 0.9, False), ("Router", 0.8, False), ("BGE-M3", 0.7, False)]},
    )

    rows = run_query(store, CO_OCCURRING, {"entity": f"{base}entity/router"}, graphs=[base])

    assert [row["label"].value for row in rows] == ["BGE-M3", "Pipeline"]
    assert [row["normalizedName"].value for row in rows] == ["bge-m3", "pipeline"]


def test_evidence_for_returns_the_page_method_model_and_confidence(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    store = semantic_graph([inventory], owner, {base: [("Pipeline", 0.9, False)]})

    rows = run_query(
        store,
        EVIDENCE_FOR,
        {
            "subject": f"{base}page/1",
            "object": f"{base}entity/pipeline",
            "minConfidence": "0.5",
        },
        graphs=[base],
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["evidence"].value == f"{base}evidence/1"
    assert row["predicate"].value == kg.MENTIONS
    assert row["page"].value == "1"
    assert row["method"].value == "llm"
    assert row["modelId"].value == "test/model-returned"
    assert row["confidence"].value == "0.9"
    assert row["snippet"].value == "page 1 text"


def test_a_min_confidence_above_the_edge_confidence_returns_nothing(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    store = semantic_graph([inventory], owner, {base: [("Pipeline", 0.4, False)]})
    values = {"subject": f"{base}page/1", "object": f"{base}entity/pipeline"}

    assert run_query(store, EVIDENCE_FOR, {**values, "minConfidence": "0.5"}, graphs=[base]) == []
    assert (
        len(run_query(store, EVIDENCE_FOR, {**values, "minConfidence": "0.4"}, graphs=[base])) == 1
    )


@pytest.mark.parametrize("threshold", ["0.5) } DROP ALL #", "1.5", "-0.1", "many", ""])
def test_a_min_confidence_that_is_not_a_bound_number_is_refused(threshold: str):
    with pytest.raises(QueryError, match="confidence"):
        EVIDENCE_FOR.render(
            {"subject": "https://k/x", "object": "https://k/y", "minConfidence": threshold}
        )


def test_a_min_confidence_is_bound_and_never_interpolated():
    query = EVIDENCE_FOR.render(
        {"subject": "https://k/x", "object": "https://k/y", "minConfidence": "0.5"}
    )

    row = "VALUES (?subject ?object ?minConfidence) { (<https://k/x> <https://k/y> "
    assert row in query.replace("\n", " ")
    assert '"0.5"^^<http://www.w3.org/2001/XMLSchema#decimal>' in query
    assert "FILTER(?confidence >= ?minConfidence)" in query


def test_an_injection_attempt_through_a_semantic_entity_iri_is_refused(
    inventory: DocumentInventory, owner: str
):
    store = semantic_graph([inventory], owner, {})
    before = len(store)

    with pytest.raises(QueryError, match="absolute IRI"):
        run_query(store, DEPICTS_OR_EXPLAINS, {"entity": 'https://k/" } DROP ALL #'})
    with pytest.raises(QueryError, match="absolute IRI"):
        run_query(store, CO_OCCURRING, {"entity": "entity/pipeline"})
    assert len(store) == before


def test_a_same_as_link_is_visible_only_while_both_graphs_are(
    inventory: DocumentInventory, other_inventory: DocumentInventory, owner: str
):
    base, other = document_iri(inventory.doc_id), document_iri(other_inventory.doc_id)
    first = semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt="page 1 text",
                    entities=(ExtractedEntity(name="Pipeline", confidence=0.9),),
                    model_id="test/model-returned",
                ),
            ),
        ),
    )
    second = semantic_payload(
        other_inventory,
        DocumentExtraction(
            doc_id=other_inventory.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt="other page",
                    entities=(ExtractedEntity(name="pipeline", confidence=0.7),),
                    model_id="test/model-returned",
                ),
            ),
        ),
    )
    index = owner_entity_index({base: build_turtle(inventory, owner, first)}, owner)
    linked = link_same_as(second, index)

    store = Store()
    load_document_graph(store, base, build_turtle(inventory, owner, first))
    load_document_graph(store, other, build_turtle(other_inventory, owner, linked))

    rows = run_query(
        store,
        EVIDENCE_FOR,
        {
            "subject": f"{other}entity/pipeline",
            "object": f"{base}entity/pipeline",
            "minConfidence": "0",
        },
        graphs=[base, other],
    )
    assert len(rows) == 1

    # The link is stored once, so an expired older graph stops resolving: following it into the
    # older entity's label needs the older graph to be visible.
    follow = Template(
        name="follow_same_as",
        parameters={"entity": "iri"},
        body="PREFIX kg: <"
        + kg.KG
        + ">\nSELECT DISTINCT ?label WHERE {\n  "
        + PLACEHOLDER
        + "\n  ?entity kg:sameAs ?other .\n  ?other kg:label ?label .\n}",
    )
    values = {"entity": f"{other}entity/pipeline"}
    assert [
        row["label"].value for row in run_query(store, follow, values, graphs=[base, other])
    ] == ["Pipeline"]
    assert run_query(store, follow, values, graphs=[other]) == []


def test_mentioned_units_returns_the_page_that_mentions_and_the_asset_that_depicts(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    store = Store()
    extraction = DocumentExtraction(
        doc_id=inventory.doc_id,
        units=(
            UnitExtraction(
                unit="page/2",
                page=2,
                kind="text",
                excerpt="page 2 text",
                entities=(ExtractedEntity(name="Pipeline", confidence=0.9),),
                model_id="test/model-returned",
            ),
            UnitExtraction(
                unit="asset/asset-0002",
                page=2,
                kind="visual",
                excerpt="Figure on page 2",
                entities=(ExtractedEntity(name="Pipeline", confidence=0.8),),
                model_id="test/model-returned",
            ),
        ),
    )
    load_document_graph(
        store, base, build_turtle(inventory, owner, semantic_payload(inventory, extraction))
    )

    rows = run_query(store, MENTIONED_UNITS, {"entity": f"{base}entity/pipeline"}, graphs=[base])

    assert [(row["node"].value, row["relation"].value) for row in rows] == [
        (f"{base}asset/asset-0002", "depicts"),
        (f"{base}page/2", "mentions"),
    ]
    # A page has no chunk of its own; the asset carries its caption's canonical chunk.
    assert [row["chunkId"] is None for row in rows] == [False, True]
    assert rows[0]["chunkId"].value == f"{inventory.doc_id}-p2-1"


def test_page_entities_returns_only_the_pages_own_owner_entities(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    other = document_iri("other-doc")
    extraction = DocumentExtraction(
        doc_id=inventory.doc_id,
        units=(
            UnitExtraction(
                unit="page/1",
                page=1,
                kind="text",
                excerpt="page 1 text",
                entities=(
                    ExtractedEntity(name="Pipeline", confidence=0.9, explained=True),
                    ExtractedEntity(name="Router", confidence=0.9),
                ),
                model_id="test/model-returned",
            ),
        ),
    )
    store = Store()
    load_document_graph(
        store, base, build_turtle(inventory, owner, semantic_payload(inventory, extraction))
    )
    foreign_turtle = (
        f"@prefix kg: <{kg.KG}> .\n"
        f"<{base}page/1> kg:mentions <{other}entity/pipeline> .\n"
        f'<{other}entity/pipeline> a kg:Entity ; kg:ownerId "owner-b" .\n'
    )
    store.load(
        input=foreign_turtle.encode("utf-8"),
        format=RdfFormat.TURTLE,
        to_graph=NamedNode(base),
    )

    rows = run_query(store, PAGE_ENTITIES, {"unit": f"{base}page/1", "owner": owner}, graphs=[base])

    assert [(row["entity"].value, row["relation"].value) for row in rows] == [
        (f"{base}entity/pipeline", "explains"),
        (f"{base}entity/pipeline", "mentions"),
        (f"{base}entity/router", "mentions"),
    ]
    assert all(not row["entity"].value.startswith(other) for row in rows)


def test_entity_names_lists_only_one_owners_normalised_names_and_aliases(
    inventory: DocumentInventory, other_inventory: DocumentInventory, owner: str
):
    store = Store()
    for document, document_owner, names in (
        (inventory, owner, ("Pipeline",)),
        (other_inventory, "owner-b", ("Router",)),
    ):
        extraction = DocumentExtraction(
            doc_id=document.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt="page 1 text",
                    entities=tuple(
                        ExtractedEntity(name=name, aliases=["KG-Pipe"], confidence=0.9)
                        for name in names
                    ),
                    model_id="test/model-returned",
                ),
            ),
        )
        base = document_iri(document.doc_id)
        load_document_graph(
            store,
            base,
            build_turtle(document, document_owner, semantic_payload(document, extraction)),
        )

    rows = run_query(
        store,
        ENTITY_NAMES,
        {"owner": owner},
        graphs=[document_iri(inventory.doc_id), document_iri(other_inventory.doc_id)],
    )

    # The owner filter is in the query: owner-b's entity is absent even though its graph is visible.
    assert [
        (row["normalizedName"].value, row["label"].value, row["alias"].value) for row in rows
    ] == [("pipeline", "Pipeline", "KG-Pipe")]


def test_document_owners_reports_the_stored_owner_and_document_id(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)

    rows = run_query(graph_with([inventory], owner), DOCUMENT_OWNERS, {"doc": base}, graphs=[base])

    assert [(row["owner"].value, row["docId"].value) for row in rows] == [(owner, inventory.doc_id)]
    assert run_query(graph_with([inventory], owner), DOCUMENT_OWNERS, {"doc": base}) == []


def test_document_assets_returns_each_asset_with_its_own_caption_in_reading_order(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)

    rows = run_query(graph_with([inventory], owner), DOCUMENT_ASSETS, {"doc": base}, graphs=[base])

    assert [(row["assetId"].value, row["type"].value) for row in rows] == [
        ("asset-0001", kg.TABLE),
        ("asset-0002", kg.FIGURE),
    ]
    assert [row["sourceCaption"].value for row in rows] == [
        "Table 1: accuracy per split",
        "Figure 1: pipeline overview",
    ]
    assert [row["chunkId"].value for row in rows] == [
        f"{inventory.doc_id}-p1-1",
        f"{inventory.doc_id}-p2-1",
    ]


def test_adjacent_pages_returns_the_pages_before_and_after(
    inventory: DocumentInventory, owner: str
):
    base = document_iri(inventory.doc_id)
    rows = run_query(
        graph_with([inventory], owner),
        ADJACENT_PAGES,
        {"doc": base, "page": 2},
        graphs=[base],
    )

    assert [row["node"].value for row in rows] == [f"{base}page/1", f"{base}page/3"]
    assert [row["pageNumber"].value for row in rows] == ["1", "3"]
