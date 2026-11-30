import json

from kanggraph_rag.types import AskResult, BBox, Chunk, RetrievedChunk, ranked_pages


def chunk(id_, page, text="t"):
    return Chunk(
        id=id_,
        doc_id="d",
        page=page,
        kind="text",
        text=text,
        bbox=BBox(0, 0, 10, 10),
        page_width=612,
        page_height=792,
    )


def test_ranked_pages_are_best_first_and_deduplicated():
    retrieved = [
        RetrievedChunk(chunk("d-p7-0", 7), score=0.2, rank=3),
        RetrievedChunk(chunk("d-p3-1", 3), score=0.9, rank=1),
        RetrievedChunk(chunk("d-p7-2", 7), score=0.5, rank=2),
    ]
    assert ranked_pages(retrieved) == [3, 7]


def test_ask_result_is_json_serialisable_with_nested_chunks():
    retrieved = [RetrievedChunk(chunk("d-p3-1", 3), score=0.9, rank=1)]
    result = AskResult(
        question="q",
        answer="a [d-p3-1]",
        cited_chunk_ids=["d-p3-1"],
        cited_pages=[3],
        retrieved=retrieved,
        retrieved_pages=ranked_pages(retrieved),
        model_id="provider/real-model-v2",
        run_log_path="runs/x.jsonl",
    )
    data = json.loads(json.dumps(result.to_dict()))
    assert data["retrieved"][0]["chunk"]["bbox"] == {"x0": 0, "y0": 0, "x1": 10, "y1": 10}
    assert data["retrieved_pages"] == [3]
    assert data["question_id"] is None
