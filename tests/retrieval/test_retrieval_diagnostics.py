"""Read-only candidate and context-selection diagnostics on retrieval traces."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from pyoxigraph import Store

from fakes import FakeEmbedder, FakeLLM
from graph.conftest import OWNER, block, make_inventory, structure_document
from kanggraph_rag.config import Config, GraphConfig, RetrievalConfig
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.graph.semantic import semantic_payload
from kanggraph_rag.retrieval.graph import GraphRetriever
from kanggraph_rag.retrieval.llamaindex import LlamaIndexVectorRetriever
from kanggraph_rag.retrieval.vector import VectorRetriever
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    Chunk,
    DocIndex,
    DocumentInventory,
    InventoryPage,
    RetrievedChunk,
)
from kanggraph_rag.worker_storage import WorkerDocument, chunks_from_inventory, evidence_chunks

ANALYSIS = '{"entities": [], "aliases": [], "question_type": "factual", "relations": []}'


def graph_store(inventories: Sequence[DocumentInventory], semantic=None) -> Store:
    store = Store()
    for inventory in inventories:
        turtle = build_turtle(
            inventory,
            OWNER,
            semantic(inventory) if semantic is not None else None,
        )
        load_document_graph(store, document_iri(inventory.doc_id), turtle)
    return store


def canonical(inventory: DocumentInventory) -> list[Chunk]:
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
    llm=None,
    top_k=5,
    **graph,
) -> GraphRetriever:
    config = Config(
        graph=GraphConfig(question_analysis="llm", **graph),
        retrieval=RetrievalConfig(top_k=top_k),
    )
    tracker = Tracker.create(tmp_path / "runs")
    return GraphRetriever(store, documents, owner_id=OWNER, config=config, tracker=tracker, llm=llm)


def mentions(inventory: DocumentInventory, page: int):
    return UnitExtraction(
        unit=f"page/{page}",
        page=page,
        kind="text",
        excerpt=f"page {page}",
        entities=(ExtractedEntity(name="Pipeline", aliases=[], confidence=0.9),),
        model_id="test/model-returned",
    )


def test_vector_trace_records_bounded_candidates_beyond_top_k(tmp_path):
    chunks = [
        Chunk(f"d-p{(i % 7) + 1}-{i}", "d", (i % 7) + 1, "text", f"unique{i} secretrawtext")
        for i in range(60)
    ]
    embedder = FakeEmbedder()
    index = DocIndex(
        "d",
        "x.pdf",
        7,
        chunks,
        embedder.embed([chunk.text for chunk in chunks]),
        embedder.model_name,
    )
    with Tracker.create(tmp_path / "runs") as tracker:
        runner = VectorRetriever(index, embedder, tracker, top_k=3)
        retrieved = runner.retrieve("unique0 secretrawtext")

    trace = runner.trace
    assert [item.chunk.id for item in retrieved] == [
        entry["chunk_id"] for entry in trace["candidates"][:3]
    ]
    assert [entry["rank"] for entry in trace["candidates"]] == list(range(1, 51))
    assert trace["candidate_limit"] == 50
    assert trace["chunks_total"] == 60
    assert trace["truncated"] is True
    assert trace["beyond_top_k"] is True
    assert trace["deeper_ranks"] == "included_truncated"
    assert all(
        set(entry) == {"chunk_id", "page", "kind", "rank", "score"} for entry in trace["candidates"]
    )
    assert "secretrawtext" not in json.dumps(trace)
    assert json.loads(json.dumps(trace))["candidates"][0]["chunk_id"] == retrieved[0].chunk.id


def test_vector_trace_reports_a_small_index_has_no_deeper_ranks(tmp_path):
    chunks = [Chunk(f"d-p1-{i}", "d", 1, "text", f"text {i}") for i in range(2)]
    embedder = FakeEmbedder()
    index = DocIndex(
        "d",
        "x.pdf",
        1,
        chunks,
        embedder.embed([chunk.text for chunk in chunks]),
        embedder.model_name,
    )
    with Tracker.create(tmp_path / "runs") as tracker:
        runner = VectorRetriever(index, embedder, tracker, top_k=5)
        runner.retrieve("text")

    assert len(runner.trace["candidates"]) == 2
    assert runner.trace["truncated"] is False
    assert runner.trace["beyond_top_k"] is False
    assert runner.trace["deeper_ranks"] == "none_available"


def test_llamaindex_trace_reports_the_explicit_depth_limit(tmp_path):
    chunks = [
        Chunk("d-p1-0", "d", 1, "text", "alpha"),
        Chunk("d-p2-0", "d", 2, "text", "beta"),
    ]
    embedder = FakeEmbedder()
    index = DocIndex(
        "d",
        "x.pdf",
        2,
        chunks,
        embedder.embed([chunk.text for chunk in chunks]),
        embedder.model_name,
    )
    with Tracker.create(tmp_path / "runs") as tracker:
        runner = LlamaIndexVectorRetriever(index, embedder, tracker, top_k=1)
        retrieved = runner.retrieve("alpha")

    trace = runner.trace
    assert [item.chunk.id for item in retrieved] == [
        entry["chunk_id"] for entry in trace["candidates"]
    ]
    assert trace["candidate_limit"] == 1
    assert trace["chunks_total"] == 2
    assert trace["beyond_top_k"] is False
    assert trace["deeper_ranks"] == "unavailable"
    assert "similarity_top_k" in trace["reason"]


def test_graph_trace_records_keyword_candidates_beyond_the_seed_cap_and_limits(tmp_path):
    pages = [
        InventoryPage(
            page_number=page,
            markdown=f"alpha beta target page {page}",
            blocks=[block("text", f"alpha beta target page {page}", 100.0)],
        )
        for page in range(1, 6)
    ]
    inventory = make_inventory("keywords.pdf", pages=pages)
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        max_seeds=2,
        fts_limit=4,
        llm=FakeLLM(text=ANALYSIS),
    )

    runner.retrieve("alpha beta target")

    keyword = runner.trace["seed_sources"]["keyword"]
    assert keyword["matches"] == 4
    assert keyword["candidate_limit"] == 4
    assert keyword["seed_cap"] == 2
    assert keyword["hit_limit_reached"] is True
    assert [entry["rank"] for entry in keyword["candidates"]] == [1, 2, 3, 4]
    assert [entry["within_seed_cap"] for entry in keyword["candidates"]] == [
        True,
        True,
        False,
        False,
    ]
    assert len(keyword["seeded_chunk_ids"]) <= 2
    assert runner.trace["limits"] == {
        "top_k": 5,
        "context_chunk_cap": 5,
        "max_nodes": 40,
        "max_seeds": 2,
        "hops": 2,
        "fts_limit": 4,
    }


def test_graph_trace_records_expansion_candidates_refused_at_the_node_cap(tmp_path):
    inventory = structure_document()

    def semantic(document: DocumentInventory):
        return semantic_payload(
            document,
            DocumentExtraction(doc_id=document.doc_id, units=(mentions(document, 1),)),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic),
        {inventory.doc_id: canonical(inventory)},
        max_nodes=1,
        max_seeds=3,
        hops=1,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    runner.retrieve("What does Pipeline show?")

    cutoff = runner.trace["expansion_cutoff"]
    assert cutoff["node_cap"] == 1
    assert cutoff["cap_reached"] is True
    assert cutoff["refused_count"] >= 1
    assert cutoff["refused_truncated"] is False
    refused = cutoff["refused"]
    assert len(refused) == cutoff["refused_count"]
    assert {"node", "hop", "template", "source", "parent", "derived", "reason"} <= set(refused[0])
    assert all(entry["reason"] == "max_nodes" for entry in refused)
    assert json.loads(json.dumps(cutoff)) == cutoff


def test_graph_context_selection_records_rank_and_cutoff_reasons(tmp_path):
    inventory = structure_document()

    def semantic(document: DocumentInventory):
        return semantic_payload(
            document,
            DocumentExtraction(doc_id=document.doc_id, units=(mentions(document, 1),)),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic),
        {inventory.doc_id: canonical(inventory)},
        top_k=1,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What does the pipeline show about accuracy?")

    selection = runner.trace["context_selection"]
    assert selection["cap"] == 1
    assert selection["candidate_count"] >= 2
    assert selection["selected_count"] == len(retrieved) == 1
    assert selection["cutoff_count"] == selection["candidate_count"] - len(retrieved)
    assert selection["candidates_truncated"] is False
    entries = selection["candidates"]
    assert len(entries) == selection["candidate_count"]
    assert all(
        {"node", "node_rank", "chunk_id", "source", "selected", "reason"} <= set(entry)
        for entry in entries
    )
    assert any(entry["selected"] and entry["reason"] is None for entry in entries)
    assert any(
        not entry["selected"] and entry["reason"] in {"context_cap", "same_page_replacement"}
        for entry in entries
    )
    assert json.loads(json.dumps(selection)) == selection


def test_hybrid_trace_records_vector_depth_and_fusion_cutoff_reasons(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    page1 = next(chunk for chunk in evidence if chunk.kind == "text" and chunk.page == 1)
    table = next(chunk for chunk in evidence if chunk.kind == "table")
    vector_trace = {
        "method": "vector",
        "requested_top_k": 1,
        "candidate_limit": 50,
        "chunks_total": 7,
        "candidates": [
            {
                "chunk_id": page1.id,
                "page": page1.page,
                "kind": page1.kind,
                "rank": 1,
                "score": 0.9,
            }
        ],
        "truncated": False,
        "beyond_top_k": True,
        "deeper_ranks": "included_all",
    }
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: evidence},
        top_k=1,
        hops=1,
        llm=FakeLLM(text=ANALYSIS),
    )

    retrieved = runner.retrieve(
        "Which split reports accuracy?",
        vector_seeds=[
            RetrievedChunk(chunk=page1, score=0.9, rank=1),
            RetrievedChunk(chunk=table, score=0.8, rank=2),
        ],
        vector_trace=vector_trace,
    )

    trace = runner.trace
    assert trace["vector_candidates"] == vector_trace
    assert trace["limits"]["top_k"] == 1
    fusion = trace["fusion"]
    assert fusion["cap"] == 1
    assert (
        fusion["selected_chunk_ids"]
        == trace["context_chunk_ids"]
        == [item.chunk.id for item in retrieved]
    )
    assert any(
        entry["rank"] > 1 and entry["selected"] is False and entry["cutoff_reason"] == "fusion_cap"
        for entry in fusion["ranked"]
    )
    assert {entry["selected"] for entry in fusion["vector"]} == {True, False}
    assert any(
        entry["selected"] is False and entry["cutoff_reason"] == "fusion_cap"
        for entry in fusion["vector"]
    )
    assert all(
        set(entry) >= {"chunk_id", "rank", "selected", "cutoff_reason"}
        for entry in fusion["ranked"]
    )
    assert json.loads(json.dumps(trace))["fusion"]["cap"] == 1


def test_hybrid_without_a_vector_trace_marks_deeper_vector_ranks_unavailable(tmp_path):
    inventory = structure_document()
    evidence = canonical(inventory)
    page1 = next(chunk for chunk in evidence if chunk.kind == "text" and chunk.page == 1)
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: evidence},
        top_k=2,
        hops=1,
        llm=FakeLLM(text=ANALYSIS),
    )

    runner.retrieve(
        "Which split reports accuracy?",
        vector_seeds=[RetrievedChunk(chunk=page1, score=0.9, rank=1)],
    )

    candidates = runner.trace["vector_candidates"]
    assert candidates["method"] == "vector"
    assert candidates["deeper_ranks"] == "unavailable"
    assert candidates["candidates"] == [
        {
            "chunk_id": page1.id,
            "page": page1.page,
            "kind": page1.kind,
            "rank": 1,
            "score": 0.9,
        }
    ]


def test_hybrid_document_reserve_updates_final_selection_metadata(tmp_path):
    a, b = sorted(
        (structure_document("a.pdf"), structure_document("b.pdf")),
        key=lambda item: item.doc_id,
    )

    def mention(page: int, name: str):
        return UnitExtraction(
            unit=f"page/{page}",
            page=page,
            kind="text",
            excerpt=f"page {page}",
            entities=(ExtractedEntity(name=name, aliases=[], confidence=0.9),),
            model_id="test/model-returned",
        )

    def semantic(inventory: DocumentInventory):
        units = (
            (mention(1, "Pipeline"), mention(2, "Widget"))
            if inventory.doc_id == a.doc_id
            else (mention(1, "Zebra"),)
        )
        return semantic_payload(inventory, DocumentExtraction(doc_id=inventory.doc_id, units=units))

    evidence = {a.doc_id: canonical(a), b.doc_id: canonical(b)}
    runner = retriever(
        tmp_path,
        graph_store([a, b], semantic=semantic),
        evidence,
        top_k=3,
        hops=1,
        llm=FakeLLM(text=ANALYSIS),
    )
    a_pages = [chunk for chunk in evidence[a.doc_id] if chunk.kind == "text"]
    b_first = next(chunk for chunk in evidence[b.doc_id] if chunk.kind == "text")
    seeds = [
        RetrievedChunk(chunk=chunk, score=0.9 - 0.1 * index, rank=index + 1)
        for index, chunk in enumerate(a_pages)
    ]

    retrieved = runner.retrieve("How do Pipeline, Widget and Zebra compare?", vector_seeds=seeds)

    fusion = runner.trace["fusion"]
    assert fusion["document_reserve"]["added"] == [b_first.id]
    assert (
        fusion["selected_chunk_ids"]
        == runner.trace["context_chunk_ids"]
        == [item.chunk.id for item in retrieved]
    )
    reselected = next(entry for entry in fusion["ranked"] if entry["chunk_id"] == b_first.id)
    assert reselected["selected"] is True
    assert reselected["cutoff_reason"] is None
    assert any(
        entry["selected"] is False and entry["cutoff_reason"] == "document_reserve"
        for entry in fusion["ranked"]
    )
