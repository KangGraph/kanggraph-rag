"""Configuration C retrieval: seeds, expansion, ranking, caps and owner isolation, with no model."""

import json
import re
from collections.abc import Mapping, Sequence

import pytest
from pyoxigraph import Store

from fakes import FakeLLM
from graph.conftest import OWNER, heading, make_inventory, structure_document
from kanggraph_rag.config import Config, GraphConfig, RetrievalConfig
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import MENTIONED_UNITS, load_document_graph
from kanggraph_rag.graph.semantic import semantic_payload
from kanggraph_rag.retrieval import graph as graph_module
from kanggraph_rag.retrieval.graph import GraphRetriever, GraphScopeError
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import Chunk, DocumentInventory, InventoryPage, RetrievedChunk
from kanggraph_rag.worker_storage import WorkerDocument, chunks_from_inventory, evidence_chunks

ANALYSIS = '{"entities": [], "aliases": [], "question_type": "factual", "relations": []}'


def entity(name, aliases=(), confidence=0.9):
    return ExtractedEntity(name=name, aliases=list(aliases), confidence=confidence)


def mentions(inventory: DocumentInventory, page: int, *entities):
    return UnitExtraction(
        unit=f"page/{page}",
        page=page,
        kind="text",
        excerpt=f"page {page}",
        entities=entities,
        model_id="test/model-returned",
    )


def graph_store(
    inventories: Sequence[DocumentInventory], owner: str = OWNER, semantic=None
) -> Store:
    store = Store()
    for inventory in inventories:
        turtle = build_turtle(
            inventory,
            owner,
            semantic(inventory) if semantic is not None else None,
        )
        load_document_graph(store, document_iri(inventory.doc_id), turtle)
    return store


def canonical(inventory: DocumentInventory):
    """The canonical chunks of one document, as Configuration B ranks and prints them."""
    worker = WorkerDocument(
        owner_id=OWNER,
        document_id=inventory.sha256,
        num_pages=inventory.num_pages,
        chunks=tuple(chunks_from_inventory(inventory)),
        expires_at=inventory.expires_at,
        inventory=inventory,
    )
    return evidence_chunks(worker)


def retriever(
    tmp_path,
    store: Store,
    documents: Mapping[str, Sequence[Chunk]],
    *,
    owner: str = OWNER,
    llm=None,
    **graph,
) -> GraphRetriever:
    config = Config(graph=GraphConfig(**graph), retrieval=RetrievalConfig(top_k=5))
    tracker = Tracker.create(tmp_path / "runs")
    return GraphRetriever(store, documents, owner_id=owner, config=config, tracker=tracker, llm=llm)


def chunks(retrieved: list[RetrievedChunk]) -> list[str]:
    return [item.chunk.id for item in retrieved]


def pipeline_mentions(inventory: DocumentInventory):
    return semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(mentions(inventory, 1, entity("Pipeline")),),
        ),
    )


def test_exact_entity_name_seeds_the_page_chunk_of_its_text_unit(tmp_path):
    inventory = structure_document()
    page_chunk = inventory.doc_id + "-p1-0"
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What does the pipeline do?")

    assert retrieved[0].chunk.id == page_chunk
    assert retrieved[0].rank == 1
    assert runner.trace["question_analysis"]["mode"] == "llm"
    entity_iri = f"{document_iri(inventory.doc_id)}entity/pipeline"
    assert runner.trace["seeds"]["name"] == [entity_iri]
    # A text unit's mention starts at the page node, whose blocks carry the page's chunk.
    assert runner.trace["ranked"][0]["node"] == entity_iri
    assert runner.trace["ranked"][0]["chunk_id"] is None
    by_hop = {(entry["hop"], entry["template"]) for entry in runner.trace["expansions"]}
    # The entity expands to the units that mention it, and that page expands to its blocks.
    assert (1, "mentioned_units") in by_hop
    assert (2, "assets_on_page") in by_hop


def test_keyword_search_seeds_the_asset_chunk_no_entity_names(tmp_path):
    inventory = structure_document()
    table_chunk = inventory.doc_id + "-p1-1"
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve("Which split reports accuracy 0.81?")

    assert retrieved[0].chunk.id == table_chunk
    assert runner.trace["seeds"]["name"] == []
    assert runner.trace["seeds"]["keyword"]
    assert runner.trace["seed_sources"]["keyword"]["matches"] >= 1


def test_named_page_and_figure_are_structural_anchors(tmp_path):
    inventory = structure_document()
    figure = f"{document_iri(inventory.doc_id)}asset/asset-0002"
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=ANALYSIS),
    )

    runner.retrieve("What does Figure 1 on page 2 show?")

    assert runner.trace["anchors"] == ["figure 1", "page 2"]
    anchored = runner.trace["seeds"]["anchor"]
    assert figure in anchored
    # The text that refers to the figure answers the same question, so it is anchored too.
    assert f"{document_iri(inventory.doc_id)}block/p1-1" in anchored
    assert runner.trace["seed_sources"]["anchor"]["seeds"] == len(anchored)


def test_ranking_is_a_total_order_that_repeats_exactly(tmp_path):
    inventory = structure_document()
    documents = {inventory.doc_id: canonical(inventory)}
    first = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        documents,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )
    second = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        documents,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )
    question = "What does the pipeline show about accuracy?"

    assert chunks(first.retrieve(question)) == chunks(second.retrieve(question))
    assert first.trace["ranked"] == second.trace["ranked"]
    # An exactly named entity outranks a keyword-only hit, whatever the bm25 order was.
    qualities = [entry["quality"] for entry in first.trace["ranked"]]
    assert qualities == sorted(qualities)
    assert first.trace["ranked"][0]["quality"] == 0


def test_a_user_cannot_retrieve_another_users_entity_or_asset(tmp_path):
    mine, theirs = structure_document(), structure_document("other-owner.pdf")
    store = graph_store([mine], "owner-a", pipeline_mentions)
    load_document_graph(
        store,
        document_iri(theirs.doc_id),
        build_turtle(theirs, "owner-b", pipeline_mentions(theirs)),
    )
    runner = retriever(
        tmp_path,
        store,
        {mine.doc_id: canonical(mine)},
        owner="owner-a",
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("Tell me about Pipeline")

    # Only owner-a's document is visible, so nothing of owner-b's graph can reach the context.
    assert retrieved
    assert all(item.chunk.doc_id == mine.doc_id for item in retrieved)
    assert all(
        node.startswith(document_iri(mine.doc_id))
        for source in runner.trace["seeds"].values()
        for node in source
    )


def test_a_graph_of_another_owner_or_document_is_refused_in_code(tmp_path):
    theirs = structure_document("other-owner.pdf")
    store = graph_store([theirs], "owner-b")
    # The caller authenticates as owner-a and asks for its own document id, but the stored graph of
    # that id belongs to owner-b: the owner check refuses it before any node is emitted.
    with pytest.raises(GraphScopeError, match="owner"):
        retriever(
            tmp_path,
            store,
            {theirs.doc_id: canonical(theirs)},
            owner="owner-a",
            llm=FakeLLM(text=ANALYSIS),
        ).retrieve("anything")


def test_a_node_from_an_unrequested_document_is_refused(tmp_path):
    mine, extra = structure_document(), structure_document("extra.pdf")
    store = graph_store([mine, extra], semantic=pipeline_mentions)
    runner = retriever(
        tmp_path,
        store,
        {mine.doc_id: canonical(mine)},
        # The extra document is loaded in the same store but was never requested.
        llm=FakeLLM(text=ANALYSIS),
    )

    assert runner.retrieve("accuracy")  # only mine.doc_id is visible to every query
    with pytest.raises(GraphScopeError, match="outside"):
        runner._document_of(f"{document_iri(extra.doc_id)}entity/pipeline")


def test_the_context_is_capped_by_the_node_count_and_the_chunk_budget(tmp_path):
    inventory = structure_document()
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        max_nodes=2,
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve("accuracy Figure 1 Introduction Conclusion")

    assert len(retrieved) == 2
    assert runner.trace["context_chunk_cap"] == 2
    assert len(runner.trace["context_chunk_ids"]) == 2


def test_an_empty_seed_set_explains_every_source(tmp_path):
    empty = make_inventory(
        "blank.pdf",
        pages=[InventoryPage(page_number=1, markdown="x", blocks=[heading("Only", 40.0)])],
    )
    runner = retriever(
        tmp_path,
        graph_store([empty]),
        {empty.doc_id: canonical(empty)},
        question_analysis="deterministic",
    )

    assert runner.retrieve("Why?") == []
    reason = runner.trace["empty_reason"]
    assert reason is not None
    assert "name:" in reason and "keyword:" in reason and "anchor:" in reason


def test_a_failed_or_empty_analysis_falls_back_to_the_content_words(tmp_path):
    inventory = structure_document()
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text="not json at all"),
    )

    assert runner.retrieve("Which split reports accuracy?")
    assert runner.trace["question_analysis"]["mode"] == "deterministic"
    assert runner.trace["question_analysis"]["entities"] == ("split", "reports", "accuracy")


def test_deterministic_mode_spends_no_call_and_no_embedding(tmp_path):
    inventory = structure_document()
    llm = FakeLLM(text=ANALYSIS)
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=llm,
        question_analysis="deterministic",
    )

    runner.retrieve("Which split reports accuracy?")

    assert llm.calls == []
    assert runner.trace["question_analysis"]["mode"] == "deterministic"


def test_a_derived_co_occurring_edge_is_flagged_as_carrying_no_evidence(tmp_path):
    inventory = structure_document()
    semantic = semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(mentions(inventory, 1, entity("Pipeline"), entity("Accuracy")),),
        ),
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=lambda _inventory: semantic),
        {inventory.doc_id: canonical(inventory)},
        hops=2,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    runner.retrieve("Pipeline")

    expanded = {
        entry["node"]: entry for entry in runner.trace["ranked"] if entry["source"] == "expansion"
    }
    co_occurring = f"{document_iri(inventory.doc_id)}entity/accuracy"
    assert co_occurring in expanded
    assert expanded[co_occurring]["evidence_edge"] is False


def test_a_depicting_figure_outranks_a_plain_mention_and_both_carry_evidence(tmp_path):
    """``mentioned_units`` labels its edges with plain words; the ranking must still read them.

    The template returns "mentions" / "depicts" / "explains" while the ranking tables are keyed by
    predicate IRI, so a lookup that skipped the translation scored every such edge as the weakest
    relation with no evidence node, and the two edges below tied on everything but their ids.
    """
    inventory = structure_document()
    semantic = semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(
                mentions(inventory, 1, entity("Pipeline")),
                UnitExtraction(
                    unit="asset/asset-0002",
                    page=2,
                    kind="visual",
                    excerpt="A pipeline diagram.",
                    entities=(entity("Pipeline"),),
                    model_id="test/model-returned",
                ),
            ),
        ),
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=lambda _inventory: semantic),
        {inventory.doc_id: canonical(inventory)},
        hops=1,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    # The entity comes from the analysis; the question text has no word any chunk contains, so no
    # keyword seed can put the figure in the context by another route (a seed is always evidenced).
    runner.retrieve("What is zorblax?")

    base = document_iri(inventory.doc_id)
    figure, page = f"{base}asset/asset-0002", f"{base}page/1"
    assert runner.trace["seeds"]["keyword"] == []
    assert {entry["node"]: entry["source"] for entry in runner.trace["ranked"]}[figure] == (
        "expansion"
    )
    order = [entry["node"] for entry in runner.trace["ranked"]]
    ranked = {entry["node"]: entry for entry in runner.trace["ranked"]}
    assert ranked[figure]["evidence_edge"] is True
    assert ranked[page]["evidence_edge"] is True
    # depicts is a stronger relation than a plain mention, whatever the two IRIs sort like.
    assert order.index(figure) < order.index(page)


def test_every_relation_label_of_mentioned_units_translates_to_a_ranked_predicate():
    labels = set(re.findall(r'BIND\("(\w+)" AS \?relation\)', MENTIONED_UNITS.body))

    assert labels == {"mentions", "depicts", "explains"}
    assert labels == set(graph_module._MENTION_PREDICATES)
    for label in labels:
        predicate = graph_module._MENTION_PREDICATES[label]
        # A label that missed the ranking tables would rank as the weakest edge with no evidence.
        assert predicate in graph_module._RELATION_RANK
        assert predicate in graph_module._EVIDENCED_PREDICATES


def test_the_trace_records_every_hop_and_the_final_context(tmp_path):
    inventory = structure_document()
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What does the pipeline do?")

    assert runner.trace["documents"] == [inventory.doc_id]
    assert runner.trace["context_chunk_ids"] == chunks(retrieved)
    assert {entry["hop"] for entry in runner.trace["ranked"]} == {0, 1, 2}
    assert runner.trace["node_count"] == len(runner.trace["ranked"])
    # The trace survives a JSON round trip: it is what the evaluation adapter records.
    assert json.loads(json.dumps(runner.trace))["context_chunk_ids"] == chunks(retrieved)


def test_expansion_at_the_node_cap_records_no_edge_to_a_missing_node(tmp_path):
    inventory = structure_document()
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: canonical(inventory)},
        max_nodes=3,
        hops=2,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What does the pipeline show about accuracy?")

    assert isinstance(retrieved, list)
    assert len(retrieved) <= runner.trace["context_chunk_cap"] == 3
    # Every child an edge points at from a materialised node is itself a node: the cap may drop a
    # target, but then nothing records an edge to it, so resolution cannot meet a missing node.
    assert set(runner._children) <= set(runner._nodes)
    for children in runner._children.values():
        assert set(children) <= set(runner._nodes)
    # Should an edge ever point at a node that is not there, resolution skips it and the node is
    # reported unresolved instead of the question dying on a KeyError.
    entity = f"{document_iri(inventory.doc_id)}entity/pipeline"
    assert entity in runner.trace["unresolved_nodes"]
    runner._children[entity].append(f"{document_iri(inventory.doc_id)}page/9")
    assert runner._chunk_for(runner._nodes[entity]) is None
