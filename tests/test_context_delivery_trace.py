"""Bounded actual context-delivery trace at the shared prepare_answer boundary."""

from __future__ import annotations

import json

import pytest

from conftest import read_events
from fakes import FakeLLM
from kanggraph_rag.answering import prompt
from kanggraph_rag.config import Config, RetrievalConfig
from kanggraph_rag.pipeline import ask, prepare_answer
from kanggraph_rag.retrieval.base import PrecomputedRetriever
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import NOT_ANSWERABLE, Chunk, RetrievedChunk


@pytest.fixture
def tracker(tmp_path):
    with Tracker.create(tmp_path / "runs") as active:
        yield active


def delivery_event(tracker):
    events = [
        event
        for event in read_events(tracker.path)
        if event.get("type") == "stage" and event.get("name") == "context_delivery"
    ]
    assert len(events) == 1
    return events[0]["meta"]


def chunk(chunk_id, page, kind="text", length=100, prefix=""):
    return Chunk(chunk_id, "doc", page, kind, prefix + "x" * (length - len(prefix)))


def test_delivery_trace_records_pre_and_post_budget_chunks_and_images(tracker):
    config = Config(retrieval=RetrievalConfig(top_k=5))
    first = RetrievedChunk(chunk("doc-p1-0", 1, length=100, prefix="FIRSTTEXT"), 0.9, 1)
    second = RetrievedChunk(chunk("doc-p2-0", 2, length=100, prefix="DROPPEDTEXT"), 0.8, 2)
    third = RetrievedChunk(
        chunk("doc-p3-0", 3, kind="table", length=100, prefix="THIRDTEXT"), 0.7, 3
    )
    pre = [first, second, third]
    budget = len(prompt.format_excerpt(first)) + 100
    images = [
        ("doc-p1-0", b"SECRETIMAGEBYTES1", "image/png"),
        ("doc-p2-0", b"SECRETIMAGEBYTES2", "image/png"),
        ("doc-p3-0", b"SECRETIMAGEBYTES3", "image/png"),
    ]

    prepared = prepare_answer(
        None,
        "question",
        config=config,
        tracker=tracker,
        retriever=PrecomputedRetriever(pre),
        max_context_chars=budget,
        images=images,
    )

    trace = delivery_event(tracker)
    assert trace["budget"] == {
        "max_context_chars": budget,
        "query_excerpt": False,
        "applied": True,
    }
    assert trace["pre_budget_count"] == 3
    assert trace["post_budget_count"] == len(prepared.retrieved)
    assert trace["pre_budget_chunk_ids"] == ["doc-p1-0", "doc-p2-0", "doc-p3-0"]
    assert trace["post_budget_chunk_ids"] == [item.chunk.id for item in prepared.retrieved]
    rows = {row["chunk_id"]: row for row in trace["chunks"]}
    assert rows["doc-p1-0"]["status"] == "kept"
    assert rows["doc-p1-0"]["original_chars"] == rows["doc-p1-0"]["retained_chars"] == 100
    assert rows["doc-p2-0"]["status"] == "dropped"
    assert rows["doc-p2-0"]["retained_chars"] == 0
    assert rows["doc-p2-0"]["post_rank"] is None
    assert rows["doc-p2-0"]["reason"] == "context_budget"
    assert rows["doc-p3-0"]["status"] == "shortened"
    assert rows["doc-p3-0"]["original_chars"] == 100
    assert 0 < rows["doc-p3-0"]["retained_chars"] < 100
    assert rows["doc-p3-0"]["post_rank"] == 3
    assert rows["doc-p3-0"]["page"] == 3
    assert rows["doc-p3-0"]["kind"] == "table"

    image_trace = trace["images"]
    assert image_trace["provided_count"] == 3
    assert image_trace["attached_count"] == 2
    assert image_trace["attached_chunk_ids"] == ["doc-p1-0", "doc-p3-0"]
    assert image_trace["dropped_chunk_ids"] == ["doc-p2-0"]
    assert [item["chunk_id"] for item in image_trace["items"]] == [
        "doc-p1-0",
        "doc-p2-0",
        "doc-p3-0",
    ]
    assert [item["attached"] for item in image_trace["items"]] == [True, False, True]
    assert image_trace["items"][1]["reason"] == "not_in_context"
    assert [image[0] for image in prepared.images] == ["doc-p1-0", "doc-p3-0"]
    serialized = json.dumps(trace)
    assert "SECRETIMAGEBYTES" not in serialized
    assert "FIRSTTEXT" not in serialized and "THIRDTEXT" not in serialized
    assert json.loads(serialized)["images"]["attached_chunk_ids"] == ["doc-p1-0", "doc-p3-0"]


def test_delivery_trace_records_empty_preparation_and_no_answer_without_raw_images(tracker):
    config = Config(retrieval=RetrievalConfig(top_k=5))
    llm = FakeLLM()
    result = ask(
        None,
        "anything",
        config=config,
        tracker=tracker,
        retriever=PrecomputedRetriever([]),
        llm=llm,
        max_context_chars=100,
        images=[("missing-p1-0", b"SECRETCROP", "image/png")],
    )

    trace = delivery_event(tracker)
    assert result.answer == NOT_ANSWERABLE
    assert result.retrieved == []
    assert result.extra == {"reason": "no_chunks"}
    assert llm.calls == []
    assert trace["pre_budget_count"] == 0
    assert trace["post_budget_count"] == 0
    assert trace["pre_budget_chunk_ids"] == []
    assert trace["post_budget_chunk_ids"] == []
    assert trace["chunks"] == []
    assert trace["images"]["provided_chunk_ids"] == ["missing-p1-0"]
    assert trace["images"]["attached_chunk_ids"] == []
    assert trace["images"]["dropped_chunk_ids"] == ["missing-p1-0"]
    assert trace["images"]["items"] == [
        {"chunk_id": "missing-p1-0", "attached": False, "reason": "not_in_context"}
    ]
    assert "SECRETCROP" not in json.dumps(trace)


def test_delivery_trace_reproduces_the_saved_1045_budget_drop_shape(tracker):
    config = Config(retrieval=RetrievalConfig(top_k=5))
    lengths = [
        ("f8af08ff6c41-p37-0", 37, "text", 11794),
        ("f8af08ff6c41-p23-0", 23, "text", 6764),
        ("f8af08ff6c41-p1-0", 1, "text", 4082),
        ("f8af08ff6c41-p40-1", 40, "table", 3419),
        ("f8af08ff6c41-p18-1", 18, "table", 5784),
    ]
    pre = [
        RetrievedChunk(chunk(chunk_id, page, kind, length), 1.0 / rank, rank)
        for rank, (chunk_id, page, kind, length) in enumerate(lengths, start=1)
    ]

    prepared = prepare_answer(
        None,
        "question",
        config=config,
        tracker=tracker,
        retriever=PrecomputedRetriever(pre),
        max_context_chars=12000,
    )

    trace = delivery_event(tracker)
    assert [item.chunk.id for item in prepared.retrieved] == [
        "f8af08ff6c41-p37-0",
        "f8af08ff6c41-p40-1",
        "f8af08ff6c41-p18-1",
    ]
    assert trace["pre_budget_chunk_ids"] == [entry[0] for entry in lengths]
    assert trace["post_budget_chunk_ids"] == [
        "f8af08ff6c41-p37-0",
        "f8af08ff6c41-p40-1",
        "f8af08ff6c41-p18-1",
    ]
    rows = {row["chunk_id"]: row for row in trace["chunks"]}
    assert rows["f8af08ff6c41-p37-0"]["status"] == "kept"
    assert rows["f8af08ff6c41-p23-0"]["status"] == "dropped"
    assert rows["f8af08ff6c41-p1-0"]["status"] == "dropped"
    assert rows["f8af08ff6c41-p40-1"]["status"] == "shortened"
    assert rows["f8af08ff6c41-p18-1"]["status"] == "shortened"
    assert rows["f8af08ff6c41-p40-1"]["original_chars"] == 3419
    assert 0 < rows["f8af08ff6c41-p40-1"]["retained_chars"] < 3419


def test_delivery_trace_reproduces_the_saved_0647_query_excerpt_table_shape(tracker):
    config = Config(retrieval=RetrievalConfig(top_k=5))
    selected = [
        ("40b3ef43cd3a-p4-0", 4, "text", 4097),
        ("40b3ef43cd3a-p2-1", 2, "figure", 1297),
        ("40b3ef43cd3a-p7-0", 7, "text", 4183),
        ("40b3ef43cd3a-p6-1", 6, "table", 8909),
        ("40b3ef43cd3a-p5-0", 5, "text", 10032),
    ]
    pre = [
        RetrievedChunk(
            chunk(chunk_id, page, kind, length, prefix="secretraw" if kind == "table" else ""),
            1.0 / rank,
            rank,
        )
        for rank, (chunk_id, page, kind, length) in enumerate(selected, start=1)
    ]

    prepared = prepare_answer(
        None,
        "What is the revenue in the table?",
        config=config,
        tracker=tracker,
        retriever=PrecomputedRetriever(pre),
        max_context_chars=12000,
        query_excerpt=True,
    )

    trace = delivery_event(tracker)
    assert trace["budget"]["query_excerpt"] is True
    rows = {row["chunk_id"]: row for row in trace["chunks"]}
    assert [item.chunk.id for item in prepared.retrieved] == rows.keys() or set(
        item.chunk.id for item in prepared.retrieved
    ) == {row["chunk_id"] for row in trace["chunks"] if row["status"] != "dropped"}
    assert trace["pre_budget_chunk_ids"] == [entry[0] for entry in selected]
    table = rows["40b3ef43cd3a-p6-1"]
    assert table["kind"] == "table" and table["page"] == 6
    assert table["status"] == "shortened"
    assert table["original_chars"] == 8909
    assert 0 < table["retained_chars"] < 8909
    assert "secretraw" not in json.dumps(trace)
    for row in trace["chunks"]:
        post = [item for item in prepared.retrieved if item.chunk.id == row["chunk_id"]]
        if row["status"] == "dropped":
            assert post == []
            assert row["retained_chars"] == 0
        else:
            assert post and len(post[0].chunk.text) == row["retained_chars"]
