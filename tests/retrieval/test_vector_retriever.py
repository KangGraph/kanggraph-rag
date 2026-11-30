import pytest

from conftest import read_events
from fakes import FakeEmbedder
from kanggraph_rag.retrieval.vector import VectorRetriever
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import Chunk, DocIndex

TEXTS = [
    "The shuttle bus runs between campus and the station",
    "Photosynthesis converts light into chemical energy",
    "Ticket prices for the shuttle are set each semester",
]


@pytest.fixture
def tracker(tmp_path):
    with Tracker.create(tmp_path / "runs") as t:
        yield t


@pytest.fixture
def index():
    embedder = FakeEmbedder()
    chunks = [Chunk(f"d-p{n}-0", "d", n, "text", text) for n, text in enumerate(TEXTS, start=1)]
    return DocIndex("d", "x.pdf", 3, chunks, embedder.embed(TEXTS), embedder.model_name)


def test_most_similar_chunk_comes_first_and_ranks_start_at_one(index, tracker):
    retriever = VectorRetriever(index, FakeEmbedder(), tracker, top_k=2)
    hits = retriever.retrieve("when does the shuttle bus run")

    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].chunk.id == "d-p1-0"
    assert hits[0].score >= hits[1].score


def test_top_k_larger_than_the_document_returns_everything(index, tracker):
    hits = VectorRetriever(index, FakeEmbedder(), tracker, top_k=10).retrieve("shuttle")
    assert len(hits) == 3


def test_retrieval_is_logged_with_the_question_id(index, tracker):
    VectorRetriever(index, FakeEmbedder(), tracker, top_k=2).retrieve("shuttle", question_id="q9")
    (event,) = read_events(tracker.path)
    assert (event["name"], event["question_id"]) == ("retrieve", "q9")
    assert event["meta"] == {"top_k": 2, "hits": 2}
