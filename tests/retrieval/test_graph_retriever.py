"""Configuration C retrieval: seeds, expansion, ranking, caps and owner isolation, with no model."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace

import pytest
from pyoxigraph import Store

from fakes import FakeLLM
from graph.conftest import OWNER, block, box, heading, make_inventory, structure_document
from kanggraph_rag.config import Config, GraphConfig, RetrievalConfig
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.graph.semantic import semantic_payload
from kanggraph_rag.retrieval import graph as graph_module
from kanggraph_rag.retrieval.graph import GraphRetriever, GraphScopeError
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    Chunk,
    DocumentAsset,
    DocumentInventory,
    InventoryPage,
    InventoryTextBlock,
    RetrievedChunk,
    StructuredTable,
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


PIPELINE_ANALYSIS = '{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'


def numbered_document(
    name: str,
    texts: Mapping[int, str],
    assets: Sequence[DocumentAsset] = (),
    repeats: Mapping[int, InventoryTextBlock] | None = None,
) -> DocumentInventory:
    """One text block per page, so the page nodes and the canonical chunks follow the numbers.

    ``repeats`` adds a block to a page, as the parser does when it repeats a table as page text.
    """
    repeats = repeats or {}
    pages = [
        InventoryPage(
            page_number=number,
            width_points=612.0,
            height_points=792.0,
            markdown=text,
            blocks=[block("text", text, 100.0), *([repeats[number]] if number in repeats else [])],
        )
        for number, text in sorted(texts.items())
    ]
    return make_inventory(name, pages=pages, assets=list(assets))


def pipeline_on_pages(inventory: DocumentInventory, pages: Sequence[int]):
    return semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=tuple(mentions(inventory, page, entity("Pipeline")) for page in pages),
        ),
    )


def context_pages(retrieved: list[RetrievedChunk]) -> list[int]:
    return [item.chunk.page for item in retrieved]


def test_equally_ranked_pages_follow_page_order_not_string_order(tmp_path):
    """Eleven pages mention the entity and nothing tells them apart: take 2 to 6, not 10 to 12."""
    texts = {n: f"Notes number {n} discuss assorted housekeeping topics." for n in range(1, 13)}
    inventory = numbered_document("ties.pdf", texts)
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=lambda _i: pipeline_on_pages(inventory, range(2, 13))),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=PIPELINE_ANALYSIS),
    )

    retrieved = runner.retrieve("What is zorblax?")

    assert runner.trace["seeds"]["keyword"] == []
    # ``page/10`` sorts before ``page/2`` as text, so a string tie-break picked 10, 11, 12, 2, 3.
    assert context_pages(retrieved) == [2, 3, 4, 5, 6]


def test_a_page_whose_text_matches_the_question_leads_its_equally_ranked_peers(tmp_path):
    texts = {n: f"Notes number {n} discuss assorted housekeeping topics." for n in range(1, 13)}
    texts[7] = "Notes number 7 explain the calibration procedure in detail."
    inventory = numbered_document("relevance.pdf", texts)
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=lambda _i: pipeline_on_pages(inventory, range(2, 13))),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=PIPELINE_ANALYSIS),
    )

    retrieved = runner.retrieve("What about calibration?")

    # Page 7 is the only mentioning page the question's word reaches; it used to lose to 10, 11, 12.
    assert context_pages(retrieved)[0] == 7
    ranks = {entry["node"]: entry["keyword_rank"] for entry in runner.trace["ranked"]}
    base = document_iri(inventory.doc_id)
    assert ranks[f"{base}page/7"] == 0
    assert ranks[f"{base}page/8"] is None


def test_equal_keyword_matches_break_by_page_order_after_the_best_match(tmp_path):
    texts = {n: f"Section {n} reviews margins briefly among unrelated words." for n in range(1, 15)}
    texts[9] = "margins margins margins margins"
    inventory = numbered_document("keywords.pdf", texts)
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve("margins?")

    # Page 9 is the best match. Pages 1 to 14 match about equally; the SQL ordered those by chunk
    # id as text, which put 10, 11 and 12 ahead of 2, 3 and 4.
    assert context_pages(retrieved) == [9, 1, 2, 3, 4]


def test_keyword_relevance_does_not_outrank_a_stronger_relation(tmp_path):
    figure = DocumentAsset(
        asset_id="asset-0001",
        type="figure",
        page_number=2,
        bbox=box(300.0, 340.0),
        source_caption="Figure 1: layout",
        caption="A layout diagram.",
    )
    texts = {
        1: "Notes on the calibration procedure.",
        2: "Unrelated housekeeping topics.",
        3: "More housekeeping topics.",
    }
    inventory = numbered_document("relation.pdf", texts, assets=[figure])
    semantic = semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(
                mentions(inventory, 1, entity("Pipeline")),
                UnitExtraction(
                    unit="asset/asset-0001",
                    page=2,
                    kind="visual",
                    excerpt="A layout diagram.",
                    entities=(entity("Pipeline"),),
                    model_id="test/model-returned",
                ),
            ),
        ),
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=lambda _i: semantic),
        {inventory.doc_id: canonical(inventory)},
        hops=1,
        llm=FakeLLM(text=PIPELINE_ANALYSIS),
    )

    # Only page 1 holds the question's word, so it matches and the figure does not.
    runner.retrieve("What about calibration?")

    base = document_iri(inventory.doc_id)
    ranked = {entry["node"]: entry for entry in runner.trace["ranked"]}
    order = [entry["node"] for entry in runner.trace["ranked"]]
    assert ranked[f"{base}page/1"]["source"] == "expansion"
    assert ranked[f"{base}page/1"]["keyword_rank"] == 0
    assert ranked[f"{base}asset/asset-0001"]["keyword_rank"] is None
    # depicts outranks a plain mention, and relation is judged before keyword relevance.
    assert order.index(f"{base}asset/asset-0001") < order.index(f"{base}page/1")


def cited_table_document(extra_pages: int = 0) -> DocumentInventory:
    """Page 1 cites Table 1, which sits on page 3; ``extra_pages`` more pages also match."""
    markdown = "| quarter | value |\n| Q1 | 12 |"
    table = DocumentAsset(
        asset_id="asset-0001",
        type="table",
        page_number=3,
        bbox=box(300.0, 340.0),
        source_caption="Table 1: quarterly figures",
        table=StructuredTable(rows=[["quarter", "value"], ["Q1", "12"]], markdown=markdown),
    )
    repeat = InventoryTextBlock(kind="table", text=markdown, bbox=box(300.0, 340.0))
    texts = {
        1: "Profit margins are summarised in Table 1.",
        2: "An unrelated page about travel plans.",
        3: "Closing remarks about travel plans.",
    }
    for number in range(4, 4 + extra_pages):
        texts[number] = f"Profit margins are summarised again in appendix {number}."
    return numbered_document("cites.pdf", texts, assets=[table], repeats={3: repeat})


def test_a_paragraph_found_by_keyword_brings_the_table_it_cites(tmp_path):
    inventory = cited_table_document()
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve("Where are profit margins summarised?")

    # The paragraph is on page 1 and the table on page 3, so only the citation connects them.
    assert context_pages(retrieved) == [1, 3]
    assert "Q1" in retrieved[1].chunk.text
    assert (1, "referred_assets") in {
        (entry["hop"], entry["template"]) for entry in runner.trace["expansions"]
    }


def test_a_cited_table_is_read_right_after_its_paragraph_even_when_many_pages_match(tmp_path):
    inventory = cited_table_document(extra_pages=8)
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve("Where are profit margins summarised?")

    # Nine paragraphs match, more than the five-chunk context holds. The table is one hop from its
    # paragraph, so ranked by hop alone it would sit behind all nine and never be read.
    ids = chunks(retrieved)
    paragraph, table = f"{inventory.doc_id}-p1-0", f"{inventory.doc_id}-p3-1"
    assert len(ids) == 5
    assert ids.index(table) == ids.index(paragraph) + 1


def test_a_cited_exhibit_sorts_between_its_paragraph_and_the_next_one():
    def seed(name: str, rank: int) -> graph_module._Node:
        return graph_module._Node(
            iri=f"https://x.example/id/doc/d/block/{name}",
            doc_id="d",
            source="keyword",
            quality=3,
            hop=0,
            relation=-1,
            bare_edge=0,
            chunk_id=f"d-p{rank + 1}-0",
            seed_order=rank,
        )

    first, second = seed("p1-0", 0), seed("p2-0", 1)
    exhibit = graph_module._Node(
        iri="https://x.example/id/doc/d/asset/a",
        doc_id="d",
        source="expansion",
        quality=3,
        hop=1,
        relation=0,
        bare_edge=1,
        chunk_id="d-p9-1",
        seed_order=first.seed_order,
        anchor=first.key,
    )

    assert first.key < exhibit.key < second.key
    # Any other hop-1 node still ranks behind every seed: only a citation is read together.
    assert second.key < replace(exhibit, anchor=None).key
