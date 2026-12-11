from pyoxigraph import QuerySolutions, RdfFormat, Store

from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.types import DocumentInventory
from kanggraph_rag.worker_storage import chunks_from_inventory

##### helpers


def load(turtle: str) -> Store:
    graph = Store()
    graph.load(input=turtle.encode("utf-8"), format=RdfFormat.TURTLE)
    return graph


def triples(graph: Store) -> set[tuple[str, str, str]]:
    rows = graph.query("SELECT ?s ?p ?o WHERE { ?s ?p ?o }")
    assert isinstance(rows, QuerySolutions)
    return {(row["s"].value, row["p"].value, row["o"].value) for row in rows}


def values(tripleset: set[tuple[str, str, str]], subject: str, predicate: str) -> list[str]:
    return sorted(object_ for s, p, object_ in tripleset if (s, p) == (subject, predicate))


def nodes_with_type(tripleset: set[tuple[str, str, str]], rdf_class: str) -> set[str]:
    return {s for s, p, object_ in tripleset if (p, object_) == (kg.RDF_TYPE, rdf_class)}


def test_graph_build_is_byte_identical_when_the_same_inventory_is_rebuilt(
    inventory: DocumentInventory, owner: str
):
    assert build_turtle(inventory, owner) == build_turtle(inventory, owner)


def test_loading_the_same_document_twice_adds_no_triples(inventory: DocumentInventory, owner: str):
    graph = Store()
    graph_iri = document_iri(inventory.doc_id)
    turtle = build_turtle(inventory, owner)

    load_document_graph(graph, graph_iri, turtle)
    count = len(graph)

    assert load_document_graph(graph, graph_iri, turtle) == 0
    assert len(graph) == count


def test_the_hierarchy_holds_every_page_block_and_asset(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    base = document_iri(inventory.doc_id)

    assert values(graph, base, kg.RDF_TYPE) == [kg.DOCUMENT]
    assert values(graph, base, kg.NUM_PAGES) == ["3"]
    assert nodes_with_type(graph, kg.PAGE) == {f"{base}page/{n}" for n in (1, 2, 3)}
    assert nodes_with_type(graph, kg.SECTION) == {f"{base}section/{n}" for n in (1, 2, 3)}
    assert values(graph, f"{base}page/1", kg.CONTAINS) == [
        f"{base}asset/asset-0001",
        f"{base}block/p1-0",
        f"{base}block/p1-1",
        f"{base}block/p1-3",
        f"{base}block/p1-4",
    ]


def test_a_block_repeating_an_asset_is_not_a_second_node(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    base = document_iri(inventory.doc_id)

    # page 1's table block and page 2's image block carry the bbox of their own asset
    assert values(graph, f"{base}block/p1-2", kg.RDF_TYPE) == []
    assert values(graph, f"{base}block/p2-1", kg.RDF_TYPE) == []
    assert nodes_with_type(graph, kg.TABLE) == {f"{base}asset/asset-0001"}
    assert nodes_with_type(graph, kg.FIGURE) == {f"{base}asset/asset-0002"}


def test_every_node_carries_its_owner_and_document(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    subjects = {subject for subject, _, _ in graph}

    # document, 3 sections, 3 pages, 7 emitted blocks (2 repeat their asset) and 2 assets
    assert len(subjects) == 16
    for subject in subjects:
        assert values(graph, subject, kg.OWNER_ID) == [owner]
        assert values(graph, subject, kg.DOC_ID) == [inventory.doc_id]


def test_chunk_ids_match_chunks_from_inventory(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    base = document_iri(inventory.doc_id)
    chunks = chunks_from_inventory(inventory)
    page_chunks = {chunk.page: chunk.id for chunk in chunks if chunk.asset_id is None}
    asset_chunks = {chunk.asset_id: chunk.id for chunk in chunks if chunk.asset_id is not None}

    asset_prefix = f"{base}asset/"
    chunked = {subject for subject, predicate, _ in graph if predicate == kg.CHUNK_ID}
    assert chunked == {node for node in chunked if node.startswith((asset_prefix, f"{base}block/"))}
    assert nodes_with_type(graph, kg.TEXT_BLOCK) <= chunked
    for subject in chunked:
        chunk = values(graph, subject, kg.CHUNK_ID)[0]
        if subject.startswith(asset_prefix):
            assert chunk == asset_chunks[subject[len(asset_prefix) :]]
        else:
            page = int(subject[len(base) + len("block/p") :].split("-")[0])
            assert chunk == page_chunks[page]


def test_a_section_continues_across_a_page_boundary(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    base = document_iri(inventory.doc_id)

    # "Method" is a level-2 section that starts on page 1 and keeps going on page 2.
    assert values(graph, f"{base}section/2", kg.CONTAINS) == [
        f"{base}page/1",
        f"{base}page/2",
    ]
    # "Introduction" wraps "Method" and both pages below it; "Conclusion" starts a new branch.
    assert values(graph, f"{base}section/1", kg.CONTAINS) == [
        f"{base}page/1",
        f"{base}page/2",
        f"{base}section/2",
    ]
    assert values(graph, f"{base}section/3", kg.CONTAINS) == [f"{base}page/3"]


def test_a_reference_links_to_its_asset_and_an_unresolvable_one_does_not(
    inventory: DocumentInventory, owner: str
):
    graph = triples(load(build_turtle(inventory, owner)))
    base = document_iri(inventory.doc_id)
    figure = f"{base}asset/asset-0002"
    table = f"{base}asset/asset-0001"

    figure_references = {
        (subject, object_)
        for subject, predicate, object_ in graph
        if predicate == kg.REFERS_TO_FIGURE
    }
    assert figure_references == {
        (f"{base}block/p1-1", figure),
        (f"{base}block/p2-0", figure),
    }
    assert values(graph, f"{base}block/p1-4", kg.REFERS_TO_TABLE) == [table]
    # the caption block of the figure is not itself a reference, and Figure 9 has no asset
    assert values(graph, f"{base}block/p1-2", kg.REFERS_TO_TABLE) == []
    assert values(graph, f"{base}block/p3-1", kg.REFERS_TO_FIGURE) == []


def test_an_asset_keeps_its_page_number_and_bbox(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    asset = f"{document_iri(inventory.doc_id)}asset/asset-0002"

    assert values(graph, asset, kg.PAGE_NUMBER) == ["2"]
    assert values(graph, asset, kg.READING_ORDER) == ["7"]
    # pyoxigraph normalises a decimal's lexical form, so "72.0000" reads back as "72"
    assert values(graph, asset, kg.BBOX_X0) == ["72"]
    assert values(graph, asset, kg.BBOX_Y1) == ["600"]
    assert values(graph, asset, kg.SOURCE_CAPTION) == ["Figure 1: pipeline overview"]


def test_quoted_text_survives_the_turtle_round_trip(inventory: DocumentInventory, owner: str):
    graph = triples(load(build_turtle(inventory, owner)))
    block = f"{document_iri(inventory.doc_id)}block/p3-1"

    assert values(graph, block, kg.TEXT) == ['Nothing is shown in Figure 9, called "final".']
    assert values(graph, block, kg.BLOCK_KIND) == ["text"]
    assert values(graph, block, kg.READING_ORDER) == ["9"]
