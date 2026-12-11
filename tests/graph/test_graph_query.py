import pytest
from pyoxigraph import Store

from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.query import (
    ASSETS_ON_PAGE,
    SECTION_ITEMS,
    SECTION_TRAIL,
    TEMPLATES,
    TEXT_REFERRING_TO,
    QueryError,
    Template,
    load_document_graph,
    run_query,
)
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


def test_only_the_four_provable_templates_ship():
    assert sorted(TEMPLATES) == [
        "assets_on_page",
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
