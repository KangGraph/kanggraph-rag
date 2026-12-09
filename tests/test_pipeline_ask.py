import json

import pytest

from conftest import read_events
from fakes import FakeConverter, FakeEmbedder, FakeLLM, item, make_pdf
from kanggraph_rag.answering import prompt
from kanggraph_rag.config import Config, EmbeddingConfig, PathsConfig, RetrievalConfig
from kanggraph_rag.pipeline import ask, index_pdf
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import NOT_ANSWERABLE


@pytest.fixture
def tracker(tmp_path):
    with Tracker.create(tmp_path / "runs") as t:
        yield t


@pytest.fixture
def config(tmp_path):
    return Config(
        paths=PathsConfig(cache_dir=str(tmp_path / "cache")),
        embedding=EmbeddingConfig(model="fake-embedder"),
        retrieval=RetrievalConfig(top_k=2),
    )


@pytest.fixture
def index(tmp_path, tracker, config):
    items = [
        item("text", "The campus shuttle bus runs every hour", pages=(1,)),
        item("text", "Photosynthesis converts light into energy", pages=(2,)),
        item("text", "Shuttle ticket prices are set each semester", pages=(2,)),
    ]
    return index_pdf(
        make_pdf(tmp_path),
        config,
        tracker=tracker,
        embedder=FakeEmbedder(),
        converter=FakeConverter(items, pages=2),
    )


def run(index, config, tracker, llm, **kwargs):
    return ask(
        index, "How often does the shuttle bus run?", config=config, tracker=tracker,
        embedder=FakeEmbedder(), llm=llm, **kwargs,
    )  # fmt: skip


def test_cited_pages_come_from_chunk_ids_that_were_in_the_context(index, config, tracker):
    first = index.chunks[0].id
    llm = FakeLLM(text=f"Every hour [{first}].", model_id="router/real-id")
    result = run(index, config, tracker, llm, question_id="q1")

    assert result.answer == f"Every hour [{first}]."
    assert result.cited_chunk_ids == [first]
    assert result.cited_pages == [1]
    assert result.model_id == "router/real-id"
    assert result.question_id == "q1"
    assert result.run_log_path == str(tracker.path)


def test_retrieved_pages_are_ranked_and_separate_from_cited_pages(index, config, tracker):
    result = run(index, config, tracker, FakeLLM(text="Not sure."))
    assert result.cited_pages == []
    assert result.retrieved_pages[0] == 1  # the shuttle-hours chunk is the best match
    assert [r.rank for r in result.retrieved] == [1, 2]
    json.dumps(result.to_dict())  # the whole result stays serialisable


def test_a_made_up_chunk_id_is_not_cited(index, config, tracker):
    result = run(index, config, tracker, FakeLLM(text="It runs hourly [zzz-p9-9]."))
    assert result.cited_chunk_ids == []
    assert result.cited_pages == []


def test_not_answerable_is_normalised_and_cites_nothing(index, config, tracker):
    result = run(index, config, tracker, FakeLLM(text="not answerable."))
    assert result.answer == NOT_ANSWERABLE
    assert result.cited_chunk_ids == []


def test_the_model_sees_the_excerpts_and_the_question_id_reaches_the_log(index, config, tracker):
    llm = FakeLLM(text="ok")
    run(index, config, tracker, llm, question_id="q5")

    (call,) = llm.calls
    assert call["purpose"] == "answer"
    assert call["question_id"] == "q5"
    assert index.chunks[0].id in call["messages"][1]["content"]
    retrieve = [e for e in read_events(tracker.path) if e["name"] == "retrieve"]
    assert retrieve[0]["question_id"] == "q5"


def test_a_document_without_text_is_not_answerable_and_the_model_is_not_called(
    tmp_path, config, tracker
):
    empty = index_pdf(
        make_pdf(tmp_path),
        config,
        tracker=tracker,
        embedder=FakeEmbedder(),
        converter=FakeConverter([item("picture", None)]),
    )
    llm = FakeLLM()
    result = ask(
        empty, "Anything?", config=config, tracker=tracker, embedder=FakeEmbedder(), llm=llm
    )

    assert result.answer == NOT_ANSWERABLE
    assert result.extra == {"reason": "no_chunks"}
    assert llm.calls == []


def test_the_context_budget_admits_whole_excerpts_in_rank_order(index, config, tracker):
    full = run(index, config, tracker, FakeLLM(text="ok"), max_context_chars=10_000)
    assert len(full.retrieved) == 2
    first = prompt.format_excerpt(full.retrieved[0])
    tight = run(index, config, tracker, FakeLLM(text="ok"), max_context_chars=len(first))
    assert [item.chunk.id for item in tight.retrieved] == [full.retrieved[0].chunk.id]
    with pytest.raises(ValueError, match="positive integer"):
        run(index, config, tracker, FakeLLM(text="ok"), max_context_chars=0)


def test_a_budget_below_one_excerpt_skips_the_model_and_abstains(index, config, tracker):
    llm = FakeLLM()
    result = run(index, config, tracker, llm, max_context_chars=1)
    assert result.retrieved == []
    assert result.answer == NOT_ANSWERABLE
    assert llm.calls == []
