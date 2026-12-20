from pathlib import Path

import pytest
from pyparsing import ParseException
from rdflib import Graph, Literal
from rdflib.plugins.parsers.notation3 import BadSyntax

from k1 import queries as q
from k1.build import doc_iri
from k1.demo import demo_runs, write_sample_turtle
from k1.stores import OxigraphStore, RdflibStore

SOLAR = "a1b2c3d4e5f6"
BATTERY = "f6e5d4c3b2a1"
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def loaded(cls, files):
    store = cls()
    for graph, path in files:
        store.load_turtle(path, graph)
    return store


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return write_sample_turtle(tmp_path_factory.mktemp("ttl"))


@pytest.fixture(scope="module", params=[RdflibStore, OxigraphStore], ids=["rdflib", "oxigraph"])
def store(request, files):
    return loaded(request.param, files)


@pytest.fixture(scope="module")
def results(store, files):
    graphs = [graph for graph, _ in files]
    return {query.name: q.run(store, query, visible, **params)
            for query, visible, params in demo_runs(graphs)}  # fmt: skip


def short(value: str) -> str:
    return value.rsplit("/", 1)[1]


def test_assets_on_page_follow_reading_order(results):
    rows = results["assets_on_page"]
    assert [short(r["item"]) for r in rows] == ["p1-0", "p1-1", "p1-2", "asset-0001", "p1-4"]
    assert rows[3]["type"].endswith("#Diagram") and rows[3]["label"] == "Figure 1"


def test_text_referring_to_figure_two(results):
    assert [(short(r["block"]), r["pageNumber"]) for r in results["text_referring_to"]] == [
        ("p2-1", "2")
    ]


def test_section_items_include_the_subsection_and_the_next_page(results):
    items = {short(r["item"]) for r in results["section_items"]}
    assert {"p2-1", "asset-0002", "p3-0", "asset-0003"} <= items
    assert len(items) == 7


def test_section_trail_goes_outermost_first(results):
    assert [r["title"] for r in results["section_trail"]] == [
        "2 Results",
        "2.1 Seasonal comparison",
    ]


def test_cq1_follows_same_as_into_the_other_document(results):
    rows = {(r["filename"], short(r["asset"]), r["edge"]) for r in results["depicts_or_explains"]}
    assert rows == {
        ("solar-study.pdf", "asset-0002", "depicts"),
        ("battery-report.pdf", "asset-0001", "depicts"),
    }


def test_cq3_reports_modality(results):
    assert {(r["filename"], r["other"], r["modality"]) for r in results["co_occurring"]} == {
        ("battery-report.pdf", "battery", "text"),
        ("battery-report.pdf", "battery", "visual"),
        ("solar-study.pdf", "temperature", "visual"),
    }


def test_cq4_crosses_two_named_graphs_through_same_as(results):
    rows = results["cross_doc_path"]
    assert {(r["fromFile"], r["toFile"], r["toAsset"]) for r in rows} == {
        ("solar-study.pdf", "battery-report.pdf", "asset-0001")
    }
    assert {r["via"] for r in rows} == {"efficiency", "battery"}
    assert {r["linkConfidence"] for r in rows} == {"0.91"}


def test_cq4_respects_the_confidence_threshold(store, files):
    graphs = [graph for graph, _ in files]
    query, _, params = next(r for r in demo_runs(graphs) if r[0] is q.CROSS_DOC_PATH)
    assert q.run(store, query, graphs, **{**params, "minConfidence": Literal(0.95)}) == []


def test_evidence_for_an_edge(results):
    rows = {r["edge"]: r for r in results["evidence_for"]}
    assert rows["explains"]["method"] == "llm-extraction"
    assert rows["explains"]["modelId"] == "fixture-model"
    assert rows["explains"]["confidence"] == "0.86"
    assert rows["refersToFigure"]["method"] == "label-regex"
    assert rows["refersToFigure"]["confidence"] is None


def test_both_stores_return_identical_rows(files):
    graphs = [graph for graph, _ in files]
    outputs = []
    for cls in (RdflibStore, OxigraphStore):
        store = loaded(cls, files)
        outputs.append([q.run(store, query, visible, **params)
                        for query, visible, params in demo_runs(graphs)])  # fmt: skip
    assert outputs[0] == outputs[1]


def test_a_value_cannot_change_the_query(store, files):
    graphs = [graph for graph, _ in files]
    before = store.triple_count()
    rows = q.run(
        store,
        q.TEXT_REFERRING_TO,
        graphs,
        doc=doc_iri(SOLAR),
        label='Figure 2" } ; DROP ALL ; #',
    )
    assert rows == []
    assert store.triple_count() == before


def test_run_rejects_missing_parameters_and_graph_clauses(store, files):
    graphs = [graph for graph, _ in files]
    with pytest.raises(ValueError):
        q.run(store, q.TEXT_REFERRING_TO, graphs, doc=doc_iri(SOLAR))
    sneaky = q.Query("sneaky", "", "SELECT ?doc WHERE { GRAPH ?g { ?doc ?p ?o } }", ("doc",))
    with pytest.raises(ValueError):
        q.run(store, sneaky, graphs, doc=doc_iri(SOLAR))


def test_updates_are_refused(store, files):
    graphs = [graph for graph, _ in files]
    with pytest.raises((SyntaxError, ParseException)):
        store.query("DELETE WHERE { ?s ?p ?o }", graphs)
    assert store.triple_count() > 0


def test_oxigraph_api_graphs_win_over_from_in_the_text(files):
    store = loaded(OxigraphStore, files)
    solar = [g for g, _ in files if g.endswith(SOLAR)]
    battery = next(g for g, _ in files if g.endswith(BATTERY))
    sparql = f"SELECT ?f FROM <{battery}> WHERE {{ ?d <https://kanggraph.example/ns#filename> ?f }}"
    assert [r["f"] for r in store.query(sparql, solar)] == ["solar-study.pdf"]


def test_optional_steps_bound_the_number_of_hops(tmp_path):
    chain = "@prefix : <https://x.example/> .\n:n0 :p :n1 . :n1 :p :n2 . :n2 :p :n3 . :n3 :p :n4 ."
    path = tmp_path / "chain.ttl"
    path.write_text(chain)
    graph = "https://x.example/g"
    p = "<https://x.example/p>"
    sparql = "SELECT DISTINCT ?y WHERE { <https://x.example/n0> HOPS ?y }"
    for cls in (RdflibStore, OxigraphStore):
        store = cls()
        store.load_turtle(path, graph)
        two = store.query(sparql.replace("HOPS", f"{p}?/{p}?"), [graph])
        star = store.query(sparql.replace("HOPS", f"{p}*"), [graph])
        assert sorted(short(r["y"]) for r in two) == ["n0", "n1", "n2"]
        assert len(star) == 5


def test_rdf_star_example_loads_in_oxigraph_only():
    path = EXAMPLES / "provenance-rdf-star.ttl"
    store = OxigraphStore()
    store.load_turtle(path, "https://x.example/star")
    rows = store.query(
        "PREFIX kg: <https://kanggraph.example/ns#> "
        "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> "
        "SELECT ?c WHERE { ?r rdf:reifies <<( ?s kg:explains ?o )>> ; kg:confidence ?c }",
        ["https://x.example/star"],
    )
    assert [r["c"] for r in rows] == ["0.86"]
    with pytest.raises(BadSyntax):
        Graph().parse(path, format="turtle")
