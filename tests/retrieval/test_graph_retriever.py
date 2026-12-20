"""Configuration C retrieval: seeds, expansion, ranking, caps and owner isolation, with no model."""

import json
from collections.abc import Mapping, Sequence

import pytest
from pyoxigraph import Store

from fakes import FakeLLM
from graph.conftest import OWNER, heading, make_inventory, structure_document
from kanggraph_rag.config import Config, GraphConfig, RetrievalConfig
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.graph.semantic import semantic_payload
from kanggraph_rag.retrieval.graph import GraphRetriever, GraphScopeError
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    Chunk,
    DocumentAsset,
    DocumentInventory,
    InventoryPage,
    RetrievedChunk,
)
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
    top_k=5,
    **graph,
) -> GraphRetriever:
    config = Config(graph=GraphConfig(**graph), retrieval=RetrievalConfig(top_k=top_k))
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


def test_vector_hits_seed_the_same_bounded_graph_expansion_without_analysis(tmp_path):
    inventory = structure_document()
    chunks_for_doc = canonical(inventory)
    page_chunk = next(chunk for chunk in chunks_for_doc if chunk.kind == "text")
    table_chunk = next(chunk for chunk in chunks_for_doc if chunk.kind == "table")
    llm = FakeLLM(text=ANALYSIS)
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: chunks_for_doc},
        llm=llm,
        hops=1,
        max_seeds=1,
        max_nodes=3,
    )

    results = runner.retrieve(
        "A question unrelated to the page",
        vector_seeds=[
            RetrievedChunk(chunk=page_chunk, score=0.91, rank=1),
            RetrievedChunk(chunk=table_chunk, score=0.72, rank=2),
        ],
    )

    assert llm.calls == []
    assert results[0].chunk.id == page_chunk.id
    assert len(results) <= 3
    assert runner.trace["question_analysis"] == {
        "mode": "deterministic",
        "entities": ("question", "unrelated", "page"),
        "aliases": (),
        "question_type": "",
        "relations": (),
    }
    assert runner.trace["seed_sources"]["vector"]["seed_chunks"] == [
        {"chunk_id": page_chunk.id, "rank": 1, "score": 0.91}
    ]
    assert {"name", "keyword", "anchor", "vector"} <= set(runner.trace["seed_sources"])
    assert runner.trace["fusion"]["method"] == "deduplicated_best_rank"
    assert runner.trace["fusion"]["vector"][0]["chunk_id"] == page_chunk.id
    assert runner.trace["expansions"]
    assert all(entry["hop"] == 1 for entry in runner.trace["expansions"])
    assert runner.trace["node_count"] <= 3
    assert runner.trace["context_chunk_ids"] == chunks(results)


def test_hybrid_preserves_vector_order_when_graph_only_expands_vector_seeds(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    pages = [chunk for chunk in evidence if chunk.kind == "text"]
    runner = retriever(
        tmp_path, graph_store([inventory]), {inventory.doc_id: evidence}, top_k=2, hops=1
    )
    results = runner.retrieve(
        "What does the table show?",
        vector_seeds=[
            RetrievedChunk(chunk=pages[0], score=0.9, rank=1),
            RetrievedChunk(chunk=pages[1], score=0.8, rank=2),
        ],
    )

    assert [item.chunk.id for item in results] == [pages[0].id, pages[1].id]
    assert runner.trace["context_chunk_ids"] == chunks(results)
    assert runner.trace["fusion"]["graph"]
    assert all(
        seed_source["seeds"] == 0
        for source, seed_source in runner.trace["seed_sources"].items()
        if source != "vector"
    )
    assert [entry["chunk_id"] for entry in runner.trace["fusion"]["vector"]] == [
        pages[0].id,
        pages[1].id,
    ]


def test_hybrid_graph_neighbour_of_vector_seed_ranks_and_resolves_its_chunk(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    page1 = next(chunk for chunk in evidence if chunk.kind == "text" and chunk.page == 1)
    page2 = next(chunk for chunk in evidence if chunk.kind == "text" and chunk.page == 2)
    table = next(chunk for chunk in evidence if chunk.kind == "table")
    runner = retriever(
        tmp_path, graph_store([inventory]), {inventory.doc_id: evidence}, top_k=2, hops=1
    )

    results = runner.retrieve(
        "Which page follows the table?",
        vector_seeds=[
            RetrievedChunk(chunk=page1, score=0.9, rank=1),
            RetrievedChunk(chunk=table, score=0.8, rank=2),
        ],
    )

    assert [item.chunk.id for item in results] == [page1.id, page2.id]
    assert [item.rank for item in results] == [1, 2]
    assert runner.trace["context_chunk_ids"] == [page1.id, page2.id]
    page2_iri = f"{document_iri(inventory.doc_id)}page/2"
    ranked = {entry["node"]: entry for entry in runner.trace["ranked"]}
    assert ranked[page2_iri]["chunk_id"] is None
    assert runner.trace["resolved_chunks"] == {page2_iri: page2.id}
    fused = {entry["chunk_id"]: entry for entry in runner.trace["fusion"]["ranked"]}
    assert fused[page2.id]["vector_rank"] is None
    assert fused[page2.id]["graph_rank"] == 1
    assert fused[page2.id]["best_rank"] == 1


def test_hybrid_reserves_cross_page_vector_neighbour_when_graph_native_fills_cap(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    pages = [chunk for chunk in evidence if chunk.kind == "text"]
    table = next(chunk for chunk in evidence if chunk.kind == "table")
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: evidence},
        top_k=2,
        hops=1,
    )

    results = runner.retrieve(
        "What does Pipeline show?",
        vector_seeds=[
            RetrievedChunk(chunk=table, score=0.9, rank=1),
            RetrievedChunk(chunk=pages[2], score=0.8, rank=2),
        ],
    )

    assert [item.chunk.page for item in results] == [1, 2]
    assert [item.rank for item in results] == [1, 2]
    assert runner.trace["seed_sources"]["name"]["seeds"] > 0
    assert runner.trace["context_chunk_ids"] == chunks(results)
    assert [entry["chunk_id"] for entry in runner.trace["fusion"]["ranked"][:2]] == chunks(results)
    assert results[-1].chunk.id not in {
        hit["chunk_id"] for hit in runner.trace["seed_sources"]["vector"]["seed_chunks"]
    }


def test_hybrid_vector_seed_keeps_adjacent_page_reach_when_keyword_merges_it(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    table = next(chunk for chunk in evidence if chunk.kind == "table")
    page2 = next(chunk for chunk in evidence if chunk.kind == "text" and chunk.page == 2)
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: evidence},
        top_k=2,
        hops=1,
    )

    runner.retrieve(
        "What does Pipeline show accuracy?",
        vector_seeds=[RetrievedChunk(chunk=table, score=0.9, rank=1)],
    )

    page2_iri = f"{document_iri(inventory.doc_id)}page/2"
    assert runner.trace["seed_sources"]["vector"]["seeds"] == 0
    assert page2_iri in {entry["node"] for entry in runner.trace["ranked"]}
    assert runner.trace["resolved_chunks"][page2_iri] == page2.id


def test_hybrid_explicit_anchor_wins_equal_rank_tie_and_ranks_first(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    pages = [chunk for chunk in evidence if chunk.kind == "text"]
    runner = retriever(
        tmp_path, graph_store([inventory]), {inventory.doc_id: evidence}, top_k=3, hops=1
    )

    results = runner.retrieve(
        "What does Figure 1 show?",
        vector_seeds=[
            RetrievedChunk(chunk=pages[2], score=0.9, rank=1),
            RetrievedChunk(chunk=pages[0], score=0.8, rank=2),
        ],
    )

    assert runner.trace["anchors"] == ["figure 1"]
    assert runner.trace["seed_sources"]["anchor"]["seeds"] > 0
    first = runner.trace["fusion"]["ranked"][0]
    assert first["chunk_id"] == pages[0].id
    assert first["explicit_anchor"] is True
    assert first["vector_rank"] == 2
    assert first["graph_rank"] == 1
    assert first["best_rank"] == 1
    assert results[0].chunk.id == pages[0].id
    assert results[1].chunk.id == pages[2].id


def test_hybrid_deduplicates_chunk_present_in_vector_and_graph_rankings(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    pages = [chunk for chunk in evidence if chunk.kind == "text"]
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: evidence},
        top_k=2,
        hops=1,
    )

    results = runner.retrieve(
        "What does Pipeline show?",
        vector_seeds=[
            RetrievedChunk(chunk=pages[1], score=0.9, rank=1),
            RetrievedChunk(chunk=pages[0], score=0.8, rank=2),
        ],
    )

    assert [item.chunk.id for item in results] == [pages[1].id, pages[0].id]
    assert runner.trace["seed_sources"]["name"]["seeds"] == 1
    fused = runner.trace["fusion"]["ranked"]
    assert [entry["chunk_id"] for entry in fused[:2]] == [pages[1].id, pages[0].id]
    assert len({entry["chunk_id"] for entry in fused}) == len(fused)
    shared = next(entry for entry in fused if entry["chunk_id"] == pages[0].id)
    assert shared["vector_rank"] == 2
    assert shared["graph_rank"] == 1
    assert shared["best_rank"] == 1


def test_hybrid_vector_order_and_caps_ignore_chunk_id_order(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    pages = [chunk for chunk in evidence if chunk.kind == "text"]
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: evidence},
        top_k=2,
        hops=0,
        max_seeds=2,
    )
    seeds = [
        RetrievedChunk(chunk=pages[2], score=0.9, rank=1),
        RetrievedChunk(chunk=pages[0], score=0.8, rank=2),
        RetrievedChunk(chunk=pages[1], score=0.7, rank=3),
    ]

    results = runner.retrieve("Which order wins?", vector_seeds=seeds)

    assert [item.chunk.id for item in results] == [pages[2].id, pages[0].id]
    assert [item.rank for item in results] == [1, 2]
    assert runner.trace["seed_sources"]["vector"]["seeds"] == 2
    assert runner.trace["seed_sources"]["vector"]["limit"] == 2
    single = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: evidence},
        top_k=1,
        hops=1,
        max_seeds=2,
    )
    assert [item.chunk.id for item in single.retrieve("Which order wins?", vector_seeds=seeds)] == [
        pages[2].id
    ]


def test_hybrid_refuses_vector_seeds_outside_the_requested_documents(tmp_path):
    inventory = structure_document()
    extra = structure_document("extra.pdf")
    store = graph_store([inventory, extra])
    evidence = canonical(inventory)
    foreign = next(chunk for chunk in canonical(extra) if chunk.kind == "text")
    runner = retriever(tmp_path, store, {inventory.doc_id: evidence}, top_k=2, hops=1)

    with pytest.raises(GraphScopeError, match="outside"):
        runner.retrieve(
            "Which page is visible?",
            vector_seeds=[RetrievedChunk(chunk=foreign, score=0.9, rank=1)],
        )


def test_hybrid_kg_seeds_and_expansion_stay_inside_the_requested_document(tmp_path):
    mine, extra = structure_document(), structure_document("extra.pdf")
    store = graph_store([mine, extra], semantic=pipeline_mentions)
    evidence = canonical(mine)
    page = next(chunk for chunk in evidence if chunk.kind == "text")
    runner = retriever(tmp_path, store, {mine.doc_id: evidence}, top_k=3, hops=1)

    results = runner.retrieve(
        "What does Pipeline show?",
        vector_seeds=[RetrievedChunk(chunk=page, score=0.9, rank=1)],
    )

    assert results
    assert all(item.chunk.doc_id == mine.doc_id for item in results)
    assert all(
        node.startswith(document_iri(mine.doc_id))
        for seed_source in runner.trace["seeds"].values()
        for node in seed_source
    )
    assert all(
        entry["node"].startswith(document_iri(mine.doc_id)) for entry in runner.trace["ranked"]
    )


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
    assert "fusion" not in runner.trace
    assert "vector" not in runner.trace["seed_sources"]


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


def cross_document_pair():
    """Two documents whose unlinked graphs share one exact-normalised entity name."""
    first = make_inventory(
        "first.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Zephyr manual mentions the launch window in a note.",
                blocks=[heading("Zephyr manual", 40.0)],
            )
        ],
    )
    second = make_inventory(
        "second.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Unrelated weather notes.",
                blocks=[heading("Weather", 40.0)],
            )
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="figure",
                page_number=1,
                caption="Figure 1: launch window chart.",
            )
        ],
    )

    def semantic(document):
        if document.doc_id == first.doc_id:
            units = (mentions(first, 1, entity("Launch Window", aliases=["LW"])),)
        else:
            units = (
                UnitExtraction(
                    unit="asset/asset-0001",
                    page=1,
                    kind="visual",
                    excerpt="Figure 1: launch window chart.",
                    entities=(entity("launch window"),),
                    model_id="test/model-returned",
                ),
            )
        return semantic_payload(
            document,
            DocumentExtraction(doc_id=document.doc_id, units=units),
        )

    return first, second, semantic


def cross_asset_chunk(inventory: DocumentInventory) -> str:
    return next(
        chunk.id for chunk in chunks_from_inventory(inventory) if chunk.asset_id == "asset-0001"
    )


def test_cross_pdf_alias_bridge_reaches_the_second_pdfs_visual_evidence(tmp_path):
    first, second, semantic = cross_document_pair()
    runner = retriever(
        tmp_path,
        graph_store([first, second], semantic=semantic),
        {first.doc_id: canonical(first), second.doc_id: canonical(second)},
        llm=FakeLLM(
            text='{"entities": ["LW"], "aliases": [], "question_type": "factual", "relations": []}'
        ),
    )

    retrieved = runner.retrieve("What does LW label?")

    ids = chunks(retrieved)
    target_chunk = cross_asset_chunk(second)
    assert ids[0] == f"{first.doc_id}-p1-0"
    assert target_chunk in ids
    assert retrieved[[item.chunk.id for item in retrieved].index(target_chunk)].chunk.page == 1
    target_iri = f"{document_iri(second.doc_id)}entity/launch-window"
    steps = runner.trace["derived_cross_pdf_steps"]
    assert steps == [
        {
            "entity": target_iri,
            "normalized_name": "launch window",
            "source_entity": f"{document_iri(first.doc_id)}entity/launch-window",
            "source_document": first.doc_id,
            "target_document": second.doc_id,
            "derived": True,
            "hop": 1,
        }
    ]
    derived_expansion = next(
        entry for entry in runner.trace["expansions"] if entry["template"] == "derived_same_as"
    )
    assert derived_expansion["derived"] is True
    assert derived_expansion["source_document"] == first.doc_id
    assert derived_expansion["target_documents"] == [second.doc_id]
    ranked = {entry["node"]: entry for entry in runner.trace["ranked"]}
    assert ranked[target_iri]["derived"] is True
    assert ranked[target_iri]["cross_document"] is True
    assert ranked[target_iri]["cross_document_weight"] == 1
    assert runner.trace["ranking_weights"] == {"cross_document": 1}


def test_cross_pdf_keyword_page_match_bridges_through_a_page_mention(tmp_path):
    first, second, semantic = cross_document_pair()
    runner = retriever(
        tmp_path,
        graph_store([first, second], semantic=semantic),
        {first.doc_id: canonical(first), second.doc_id: canonical(second)},
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve("What does zephyr describe?")

    ids = chunks(retrieved)
    target_chunk = cross_asset_chunk(second)
    assert f"{first.doc_id}-p1-0" in ids
    assert target_chunk in ids
    assert runner.trace["seeds"]["keyword"] == [f"{document_iri(first.doc_id)}page/1"]
    assert runner.trace["derived_cross_pdf_steps"][0]["source_document"] == first.doc_id
    assert runner.trace["derived_cross_pdf_steps"][0]["target_document"] == second.doc_id
    assert any(entry["template"] == "page_entities" for entry in runner.trace["expansions"])


def test_unselected_and_foreign_graphs_add_nothing_and_raise_nothing(tmp_path):
    first, second, semantic = cross_document_pair()
    extra = make_inventory(
        "extra.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Extra document mentions the launch window.",
            )
        ],
    )
    foreign = make_inventory(
        "foreign.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Foreign document mentions the launch window.",
            )
        ],
    )

    def scoped_semantic(document):
        if document.doc_id in {first.doc_id, second.doc_id}:
            return semantic(document)
        return semantic_payload(
            document,
            DocumentExtraction(
                doc_id=document.doc_id,
                units=(mentions(document, 1, entity("Launch Window")),),
            ),
        )

    store = graph_store([first, second, extra], semantic=scoped_semantic)
    load_document_graph(
        store,
        document_iri(foreign.doc_id),
        build_turtle(
            foreign,
            "owner-b",
            semantic_payload(
                foreign,
                DocumentExtraction(
                    doc_id=foreign.doc_id,
                    units=(mentions(foreign, 1, entity("launch window")),),
                ),
            ),
        ),
    )
    runner = retriever(
        tmp_path,
        store,
        {first.doc_id: canonical(first), second.doc_id: canonical(second)},
        llm=FakeLLM(
            text='{"entities": ["LW"], "aliases": [], "question_type": "factual", "relations": []}'
        ),
    )

    retrieved = runner.retrieve("What does LW label?")

    assert {item.chunk.doc_id for item in retrieved} <= {first.doc_id, second.doc_id}
    assert runner.trace["documents"] == sorted([first.doc_id, second.doc_id])
    assert all(
        step["source_document"] in {first.doc_id, second.doc_id}
        and step["target_document"] in {first.doc_id, second.doc_id}
        for step in runner.trace["derived_cross_pdf_steps"]
    )
    selected_iris = tuple(document_iri(doc) for doc in (first.doc_id, second.doc_id))
    assert all(
        iri.startswith(selected_iris) and peer.startswith(selected_iris)
        for iri, (_name, peers) in runner._derived_links.items()
        for peer in peers
    )
    extra_iri = document_iri(extra.doc_id)
    foreign_iri = document_iri(foreign.doc_id)
    assert all(
        not entry["node"].startswith((extra_iri, foreign_iri)) for entry in runner.trace["ranked"]
    )


def test_cross_pdf_neighbour_cannot_displace_a_stronger_same_pdf_match(tmp_path):
    first, second, semantic = cross_document_pair()
    documents = {first.doc_id: canonical(first), second.doc_id: canonical(second)}
    alias = '{"entities": ["LW"], "aliases": [], "question_type": "factual", "relations": []}'
    capped = retriever(
        tmp_path,
        graph_store([first, second], semantic=semantic),
        documents,
        max_nodes=2,
        llm=FakeLLM(text=alias),
    )

    retrieved = capped.retrieve("What does LW label?")

    assert chunks(retrieved) == [f"{first.doc_id}-p1-0"]
    assert capped.trace["node_count"] <= 2
    assert cross_asset_chunk(second) not in chunks(retrieved)
    assert capped.trace["derived_cross_pdf_steps"] == []
    ranked = capped.trace["ranked"]
    assert [entry["node"].split("/doc/")[-1] for entry in ranked[:2]] == [
        f"{first.doc_id}/entity/launch-window",
        f"{first.doc_id}/page/1",
    ]
    assert all(entry["cross_document"] is False for entry in ranked)

    expanded = retriever(
        tmp_path,
        graph_store([first, second], semantic=semantic),
        documents,
        llm=FakeLLM(text=alias),
    )
    results = expanded.retrieve("What does LW label?")
    assert cross_asset_chunk(second) in chunks(results)
    ranked_nodes = [entry["node"] for entry in expanded.trace["ranked"]]
    source_entity = f"{document_iri(first.doc_id)}entity/launch-window"
    target_entity = f"{document_iri(second.doc_id)}entity/launch-window"
    target_asset = f"{document_iri(second.doc_id)}asset/asset-0001"
    assert ranked_nodes.index(source_entity) < ranked_nodes.index(target_entity)
    assert ranked_nodes.index(target_entity) < ranked_nodes.index(target_asset)
    by_node = {entry["node"]: entry for entry in expanded.trace["ranked"]}
    assert by_node[target_asset]["cross_document"] is True
    assert by_node[target_asset]["cross_document_weight"] == 1
    assert by_node[source_entity]["cross_document_weight"] == 0


def test_single_document_retrieval_is_unchanged_by_cross_pdf_derivation(tmp_path):
    inventory = structure_document()
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=pipeline_mentions),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(
            text=(
                '{"entities": ["Pipeline"], "aliases": [], '
                '"question_type": "factual", "relations": []}'
            )
        ),
    )

    retrieved = runner.retrieve("What does the pipeline show about accuracy?")

    assert [item.chunk.id for item in retrieved] == [
        f"{inventory.doc_id}-p1-0",
        f"{inventory.doc_id}-p2-1",
        f"{inventory.doc_id}-p2-0",
        f"{inventory.doc_id}-p1-1",
    ]
    assert [item.rank for item in retrieved] == [1, 2, 3, 4]
    assert runner.trace["derived_cross_pdf_steps"] == []
    assert runner._derived_links == {}
    assert all(
        entry["derived"] is False
        and entry["cross_document"] is False
        and entry["cross_document_weight"] == 0
        for entry in runner.trace["ranked"]
    )
    assert all(
        entry["template"] not in {"derived_same_as", "page_entities"}
        for entry in runner.trace["expansions"]
    )


def test_hybrid_follows_the_same_derived_cross_pdf_link(tmp_path):
    first, second, semantic = cross_document_pair()
    first_chunks = canonical(first)
    second_chunks = canonical(second)
    seed = next(chunk for chunk in first_chunks if chunk.kind == "text")
    runner = retriever(
        tmp_path,
        graph_store([first, second], semantic=semantic),
        {first.doc_id: first_chunks, second.doc_id: second_chunks},
        top_k=5,
    )

    retrieved = runner.retrieve(
        "What does LW label?",
        vector_seeds=[RetrievedChunk(chunk=seed, score=0.9, rank=1)],
    )

    ids = chunks(retrieved)
    target_chunk = cross_asset_chunk(second)
    assert seed.id in ids
    assert target_chunk in ids
    assert runner.trace["question_analysis"]["mode"] == "deterministic"
    assert runner.trace["derived_cross_pdf_steps"][0]["target_document"] == second.doc_id
    assert any(entry["chunk_id"] == target_chunk for entry in runner.trace["fusion"]["graph"])
    ranked_target = next(
        entry for entry in runner.trace["ranked"] if entry["chunk_id"] == target_chunk
    )
    assert ranked_target["cross_document"] is True
    assert ranked_target["cross_document_weight"] == 1


def test_derived_links_compare_normalised_primary_names_not_aliases(tmp_path):
    first = make_inventory(
        "aliased.pdf",
        pages=[InventoryPage(page_number=1, markdown="First mentions the launch window.")],
    )
    second = make_inventory(
        "alias-only.pdf",
        pages=[InventoryPage(page_number=1, markdown="Second mentions LW.")],
    )

    def semantic(document):
        name = entity("Launch Window", aliases=["LW"]) if document is first else entity("LW")
        return semantic_payload(
            document,
            DocumentExtraction(
                doc_id=document.doc_id,
                units=(mentions(document, 1, name),),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([first, second], semantic=semantic),
        {first.doc_id: canonical(first), second.doc_id: canonical(second)},
        llm=FakeLLM(
            text='{"entities": ["LW"], "aliases": [], "question_type": "factual", "relations": []}'
        ),
    )

    runner.retrieve("What does LW mean?")

    assert runner._derived_links == {}
    assert runner.trace["derived_cross_pdf_steps"] == []
    assert all(entry["template"] != "derived_same_as" for entry in runner.trace["expansions"])


def two_documents_with_one_entity_each(tmp_path, *, top_k):
    """Document A mentions Pipeline and Widget, B mentions Zebra; the vector hits all sit in A."""
    # Seeds of equal quality tie-break on the document identifier, so A is the one that sorts first.
    a, b = sorted(
        (structure_document("a.pdf"), structure_document("b.pdf")), key=lambda i: i.doc_id
    )

    def semantic(inventory):
        if inventory.doc_id == a.doc_id:
            units = (
                mentions(inventory, 1, entity("Pipeline")),
                mentions(inventory, 2, entity("Widget")),
            )
        else:
            units = (mentions(inventory, 1, entity("Zebra")),)
        return semantic_payload(inventory, DocumentExtraction(doc_id=inventory.doc_id, units=units))

    evidence = {a.doc_id: canonical(a), b.doc_id: canonical(b)}
    runner = retriever(
        tmp_path, graph_store([a, b], semantic=semantic), evidence, top_k=top_k, hops=1
    )
    a_pages = [chunk for chunk in evidence[a.doc_id] if chunk.kind == "text"]
    b_first = next(chunk for chunk in evidence[b.doc_id] if chunk.kind == "text")
    seeds = [
        RetrievedChunk(chunk=chunk, score=0.9 - 0.1 * index, rank=index + 1)
        for index, chunk in enumerate(a_pages)
    ]
    return runner, seeds, b_first


def test_hybrid_gives_a_document_the_graph_reached_a_slot_the_vector_hits_would_fill(tmp_path):
    runner, seeds, b_first = two_documents_with_one_entity_each(tmp_path, top_k=3)

    results = runner.retrieve("How do Pipeline, Widget and Zebra compare?", vector_seeds=seeds)

    fusion = runner.trace["fusion"]
    # The vector hits and the graph's first chunks fill the fused cap with document A alone.
    assert b_first.id not in [entry["chunk_id"] for entry in fusion["ranked"][:3]]
    # Document B, which the graph's own context reaches, takes the lowest slot A can spare.
    assert b_first.id in chunks(results)
    assert fusion["document_reserve"]["added"] == [b_first.id]
    assert {item.chunk.doc_id for item in results} == {seeds[0].chunk.doc_id, b_first.doc_id}
    assert chunks(results)[0] == seeds[0].chunk.id


def test_hybrid_over_one_document_adds_nothing_for_document_coverage(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    pages = [chunk for chunk in evidence if chunk.kind == "text"]
    runner = retriever(
        tmp_path, graph_store([inventory], semantic=pipeline_mentions), {inventory.doc_id: evidence}
    )

    runner.retrieve(
        "What does Pipeline show?",
        vector_seeds=[RetrievedChunk(chunk=pages[1], score=0.9, rank=1)],
    )

    assert runner.trace["fusion"]["document_reserve"]["added"] == []


def test_reserving_documents_never_drops_the_only_chunk_of_a_covered_document(tmp_path):
    a, b, c = structure_document("a.pdf"), structure_document("b.pdf"), structure_document("c.pdf")
    evidence = {item.doc_id: canonical(item) for item in (a, b, c)}
    runner = retriever(tmp_path, graph_store([a, b, c]), evidence)
    a_pages = [chunk.id for chunk in evidence[a.doc_id] if chunk.kind == "text"]
    b_page = next(chunk.id for chunk in evidence[b.doc_id] if chunk.kind == "text")
    c_page = next(chunk.id for chunk in evidence[c.doc_id] if chunk.kind == "text")

    # A free slot takes the missing document without moving anything.
    assert runner._reserve_documents(a_pages[:1], [b_page], 2) == [a_pages[0], b_page]
    # With no free slot, the lowest slot whose document keeps another chunk is replaced.
    assert runner._reserve_documents(a_pages[:2], [b_page], 2) == [a_pages[0], b_page]
    # B now holds the last slot and is the only chunk of its document, so C cannot take it.
    assert runner._reserve_documents([a_pages[0], b_page], [c_page], 2) == [a_pages[0], b_page]
    # Documents already covered, and an empty graph context, leave the context unchanged.
    assert runner._reserve_documents(a_pages[:2], [a_pages[2]], 2) == a_pages[:2]
    assert runner._reserve_documents(a_pages[:2], [], 2) == a_pages[:2]
