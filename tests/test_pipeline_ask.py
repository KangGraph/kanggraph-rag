import json

import pytest

from conftest import read_events
from fakes import FakeConverter, FakeEmbedder, FakeLLM, item, make_pdf
from kanggraph_rag import retry
from kanggraph_rag.answering import prompt
from kanggraph_rag.config import Config, EmbeddingConfig, PathsConfig, RetrievalConfig
from kanggraph_rag.llm import LLMRequestError, LLMResponse
from kanggraph_rag.pipeline import (
    AnswerComplete,
    AnswerDelta,
    ask,
    index_pdf,
    prepare_answer,
    stream_prepared,
    within_budget,
)
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import NOT_ANSWERABLE, Chunk, RetrievedChunk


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


def test_an_oversized_excerpt_is_shortened_so_later_excerpts_fit():
    chunks = [
        RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "text", "x" * 500), 1.0, 1),
        RetrievedChunk(Chunk("doc-p2-0", "doc", 2, "text", "y" * 100), 0.9, 2),
        RetrievedChunk(Chunk("doc-p3-0", "doc", 3, "text", "z" * 100), 0.8, 3),
    ]

    selected = within_budget(chunks, 500)

    assert [item.chunk.page for item in selected] == [1, 2, 3]
    assert selected[0].chunk.text.endswith("…")
    assert selected[1].chunk.text == "y" * 100
    assert selected[2].chunk.text == "z" * 100
    rendered = "\n\n".join(prompt.format_excerpt(item) for item in selected)
    assert len(rendered) <= 500


class ScriptedAnswerLLM:
    """An answer client that raises from ``script``, then answers; it records each attempt."""

    def __init__(self, script=(), text="Every hour [fake-chunk]."):
        self.script, self.text, self.attempts = list(script), text, []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        self.attempts.append(attempt)
        if self.script:
            raise self.script.pop(0)
        return LLMResponse(text=self.text, model_id="router/real-id", usage={})


@pytest.fixture
def retry_hooks(monkeypatch):
    """Inject the retry wait and jitter, so assertions are deterministic and nothing sleeps."""
    sleeps = []
    monkeypatch.setattr(retry, "sleep", sleeps.append)
    monkeypatch.setattr(retry, "jitter", lambda: 0.5)
    return sleeps


def answer_error(retryable):
    return LLMRequestError("Answer provider request failed", retryable=retryable)


def test_a_transient_answer_failure_is_retried_and_each_attempt_is_numbered(
    index, config, tracker, retry_hooks
):
    llm = ScriptedAnswerLLM([answer_error(True)])

    result = run(index, config, tracker, llm, question_id="q1")

    assert result.answer == "Every hour [fake-chunk]."
    assert llm.attempts == [1, 2]
    assert retry_hooks == [1.5]  # jitter 0.5 of the 1-2 s window before the second attempt


def test_a_bad_answer_request_is_fatal_on_the_first_attempt(index, config, tracker, retry_hooks):
    llm = ScriptedAnswerLLM([answer_error(False)])

    with pytest.raises(LLMRequestError, match="^Answer provider request failed$"):
        run(index, config, tracker, llm, question_id="q1")

    assert llm.attempts == [1]
    assert retry_hooks == []


def test_the_answer_retry_stops_at_four_attempts_and_keeps_the_message(
    index, config, tracker, retry_hooks
):
    llm = ScriptedAnswerLLM([answer_error(True) for _ in range(5)])

    with pytest.raises(LLMRequestError, match="^Answer provider request failed$"):
        run(index, config, tracker, llm, question_id="q1")

    assert llm.attempts == [1, 2, 3, 4]
    assert retry_hooks == [1.5, 6.0, 12.0]


def test_a_crop_for_an_excerpt_the_budget_dropped_never_reaches_the_model(index, config, tracker):
    captured = {}

    class Recorder(FakeLLM):
        def complete(self, messages, *, purpose, question_id=None, attempt=1):
            captured["content"] = messages[1]["content"]
            return super().complete(
                messages, purpose=purpose, question_id=question_id, attempt=attempt
            )

    kept = index.chunks[0].id
    dropped = index.chunks[1].id
    images = [(kept, b"kept", "image/png"), (dropped, b"dropped", "image/png")]

    ask(
        index,
        "How often does the shuttle bus run?",
        config=config,
        tracker=tracker,
        embedder=FakeEmbedder(),
        llm=Recorder(text=f"Every hour [{kept}]."),
        # One excerpt fits; the second would exceed the budget and is dropped with its crop.
        max_context_chars=len(prompt.format_excerpt(RetrievedChunk(index.chunks[0], 1.0, 1))) + 1,
        images=images,
    )

    parts = captured["content"]
    assert [part for part in parts if part["type"] == "image_url"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,a2VwdA=="}}
    ]


def test_ask_needs_an_index_or_a_retriever(config, tracker):
    with pytest.raises(ValueError, match="index to rank"):
        ask(None, "anything", config=config, tracker=tracker, llm=FakeLLM())


class ScriptedStreamLLM:
    def __init__(self, script=(), chunks=("Every ", "hour [fake-chunk].")):
        self.script, self.chunks, self.attempts = list(script), list(chunks), []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        raise AssertionError("streaming must not call complete")

    def stream(self, messages, *, purpose, question_id=None, attempt=1):
        self.attempts.append(attempt)
        if self.script:
            failure = self.script.pop(0)
            raise failure
        for chunk in self.chunks:
            from kanggraph_rag.llm import LLMStreamDelta

            yield LLMStreamDelta(chunk)
        from kanggraph_rag.llm import LLMStreamDone

        yield LLMStreamDone(
            LLMResponse(text="".join(self.chunks), model_id="router/real-id", usage={})
        )


def test_stream_retries_a_transient_failure_before_the_first_token(
    index, config, tracker, retry_hooks
):
    llm = ScriptedStreamLLM([answer_error(True)])
    prepared = prepare_answer(
        index,
        "How often does the shuttle bus run?",
        config=config,
        tracker=tracker,
        embedder=FakeEmbedder(),
    )

    events = list(stream_prepared(prepared, config=config, tracker=tracker, llm=llm))

    assert llm.attempts == [1, 2]
    assert retry_hooks == [1.5]
    assert [event.text for event in events if isinstance(event, AnswerDelta)] == [
        "Every ",
        "hour [fake-chunk].",
    ]
    complete = [event for event in events if isinstance(event, AnswerComplete)]
    assert len(complete) == 1
    assert complete[0].result.answer == "Every hour [fake-chunk]."


def test_stream_does_not_retry_after_a_token_was_emitted(index, config, tracker, retry_hooks):
    class PartialFailure(ScriptedStreamLLM):
        def stream(self, messages, *, purpose, question_id=None, attempt=1):
            from kanggraph_rag.llm import LLMStreamDelta

            self.attempts.append(attempt)
            yield LLMStreamDelta("partial ")
            raise answer_error(True)

    llm = PartialFailure()
    prepared = prepare_answer(
        index,
        "How often does the shuttle bus run?",
        config=config,
        tracker=tracker,
        embedder=FakeEmbedder(),
    )
    stream = stream_prepared(prepared, config=config, tracker=tracker, llm=llm)
    assert next(stream) == AnswerDelta("partial ")
    with pytest.raises(LLMRequestError):
        next(stream)
    assert llm.attempts == [1]
    assert retry_hooks == []


def test_query_aware_excerpt_keeps_the_matching_line_and_header():
    text = "Page heading\n" + ("filler " * 80) + "revenue target 42\n"
    item = RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "text", text), 1.0, 1)

    default = within_budget([item], 260)
    query = within_budget([item], 260, query="What is the revenue target?")

    assert "revenue" not in default[0].chunk.text
    assert "Page heading" in query[0].chunk.text
    assert "revenue" in query[0].chunk.text
    rendered = prompt.format_excerpt(query[0])
    assert len(rendered) <= 260


def test_query_aware_excerpt_keeps_a_table_header_and_matching_row():
    table = (
        "| metric | value |\n| --- | --- |\n"
        + "\n".join(f"| row {i} | {i} |" for i in range(40))
        + "\n| revenue | 42 |"
    )
    item = RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "table", table), 1.0, 1)

    default = within_budget([item], 260)
    query = within_budget([item], 260, query="What is the revenue figure?")

    assert "revenue" not in default[0].chunk.text
    assert "| metric | value |" in query[0].chunk.text
    assert "| --- | --- |" in query[0].chunk.text
    assert "| revenue | 42 |" in query[0].chunk.text
    assert len(prompt.format_excerpt(query[0])) <= 260


def test_query_aware_budget_redistributes_short_excerpt_room_to_a_long_one():
    from kanggraph_rag.retrieval.base import PrecomputedRetriever

    long_text = "Heading\n" + ("filler " * 80) + "revenue target 42\n"
    chunks = [
        RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "text", long_text), 1.0, 1),
        RetrievedChunk(Chunk("doc-p2-0", "doc", 2, "text", "Tiny"), 0.9, 2),
    ]

    default = within_budget(chunks, 400)
    query = within_budget(chunks, 400, query="What is the revenue target?")

    assert "revenue" not in default[0].chunk.text
    assert "revenue" in query[0].chunk.text
    assert [item.chunk.id for item in query] == ["doc-p1-0", "doc-p2-0"]
    assert len("\n\n".join(prompt.format_excerpt(item) for item in query)) <= 400
    assert PrecomputedRetriever(chunks).retrieve("question") == chunks


def test_prepare_answer_query_excerpt_opt_in_keeps_matching_evidence(config, tracker):
    from kanggraph_rag.retrieval.base import PrecomputedRetriever

    text = "Heading\n" + ("filler " * 80) + "revenue target 42\n"
    item = RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "text", text), 1.0, 1)
    retriever = PrecomputedRetriever([item])

    plain = prepare_answer(
        None,
        "What is the revenue target?",
        config=config,
        tracker=tracker,
        retriever=retriever,
        max_context_chars=260,
    )
    windowed = prepare_answer(
        None,
        "What is the revenue target?",
        config=config,
        tracker=tracker,
        retriever=retriever,
        max_context_chars=260,
        query_excerpt=True,
    )

    plain_excerpts = plain.messages[-1]["content"].split("\n\nQuestion:", 1)[0]
    windowed_excerpts = windowed.messages[-1]["content"].split("\n\nQuestion:", 1)[0]
    assert "revenue" not in plain_excerpts
    assert "revenue" in windowed_excerpts
    assert windowed.retrieved[0].chunk.id == "doc-p1-0"


def _table_chunks(budget_queries=None):
    table = "| Metric | Value |\n| --- | --- |\n| alpha | 1 |\n| beta | 2 |\n| gamma | 3 |"
    other = "| Metric | Value |\n| --- | --- |\n| delta | 4 |"
    page_text = f"Intro prose before the table.\n\n{table}\n\n{other}\n\nAfter prose."
    return [
        RetrievedChunk(Chunk("doc-p3-0", "doc", 3, "text", page_text), 1.0, 1),
        RetrievedChunk(Chunk("doc-p3-1", "doc", 3, "table", table), 0.9, 2),
    ]


def test_table_dedup_suppresses_only_the_duplicate_same_page_table():
    chunks = _table_chunks()

    selected = within_budget(chunks, 10_000)

    assert [item.chunk.id for item in selected] == ["doc-p3-0", "doc-p3-1"]
    assert [(item.rank, item.score) for item in selected] == [(1, 1.0), (2, 0.9)]
    by_id = {item.chunk.id: item.chunk.text for item in selected}
    assert "Intro prose before the table." in by_id["doc-p3-0"]
    assert "After prose." in by_id["doc-p3-0"]
    assert "| alpha | 1 |" not in by_id["doc-p3-0"]
    assert "| delta | 4 |" in by_id["doc-p3-0"]
    assert "| alpha | 1 |" in by_id["doc-p3-1"]
    assert len("\n\n".join(prompt.format_excerpt(item) for item in selected)) <= 10_000


def test_table_dedup_runs_for_query_and_ranked_policies():
    for query in (None, "What is beta?"):
        selected = within_budget(_table_chunks(), 10_000, query=query)
        by_id = {item.chunk.id: item.chunk.text for item in selected}
        assert "| alpha | 1 |" not in by_id["doc-p3-0"]
        assert "| alpha | 1 |" in by_id["doc-p3-1"]
        assert "| delta | 4 |" in by_id["doc-p3-0"]


def test_standalone_or_other_page_table_is_not_deduplicated():
    table = "| Metric | Value |\n| --- | --- |\n| alpha | 1 |\n| beta | 2 |"
    text = RetrievedChunk(
        Chunk("doc-p3-0", "doc", 3, "text", f"Lead prose.\n\n{table}\n\nTail prose."), 1.0, 1
    )
    other_page = RetrievedChunk(Chunk("doc-p4-1", "doc", 4, "table", table), 0.9, 2)
    standalone = within_budget([text], 10_000, query="What is alpha?")
    different_page = within_budget([text, other_page], 10_000, query="What is alpha?")

    assert "| alpha | 1 |" in standalone[0].chunk.text
    assert "| alpha | 1 |" in different_page[0].chunk.text
    assert "| beta | 2 |" in different_page[0].chunk.text


def test_table_dedup_keeps_rows_when_dedicated_table_is_not_delivered():
    table = "| Metric | Value |\n| --- | --- |\n| alpha | 1 |\n| beta | 2 |"
    text = RetrievedChunk(
        Chunk("doc-p3-0", "doc", 3, "text", f"Lead prose.\n\n{table}\n\nTail prose."), 1.0, 1
    )
    table_chunk = RetrievedChunk(Chunk("doc-p3-1", "doc", 3, "table", table), 0.9, 2)
    budget = len(prompt.format_excerpt(text))

    selected = within_budget([text, table_chunk], budget)

    assert [item.chunk.id for item in selected] == ["doc-p3-0"]
    assert "| alpha | 1 |" in selected[0].chunk.text
    assert "| beta | 2 |" in selected[0].chunk.text
    assert len(prompt.format_excerpt(selected[0])) <= budget


def test_table_dedup_keeps_undelivered_rows_under_tight_budget():
    rows = "\n".join(f"| row {i} | value {i} |" for i in range(1, 13))
    table = f"| Item | Value |\n| --- | --- |\n{rows}"
    text = RetrievedChunk(
        Chunk("doc-p3-0", "doc", 3, "text", f"Lead prose.\n\n{table}\n\nTail prose."), 1.0, 1
    )
    table_chunk = RetrievedChunk(Chunk("doc-p3-1", "doc", 3, "table", table), 0.9, 2)
    budget = len(prompt.format_excerpt(text)) + 120

    selected = within_budget([text, table_chunk], budget)
    delivered = [item.chunk.text for item in selected]
    joined = "\n".join(delivered)

    assert len("\n\n".join(prompt.format_excerpt(item) for item in selected)) <= budget
    for line in table.splitlines():
        assert line in joined
    assert not ("| row 1 | value 1 |" in delivered[0] and "| row 1 | value 1 |" in delivered[-1])


def test_query_table_excerpt_prefers_intact_header_and_matching_row():
    header = "| " + " | ".join(f"column {i} label" for i in range(1, 9)) + " |"
    separator = "|" + "-" * (len(header) - 2) + "|"
    answer_row = "| revenue | " + " | ".join(["42"] * 8) + " |"
    table = f"{header}\n{separator}\n" + "\n".join(
        f"| item {i} | " + " | ".join([str(i)] * 8) + " |" for i in range(20)
    )
    table += f"\n{answer_row}"
    item = RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "table", table), 1.0, 1)
    overhead = len(prompt.format_excerpt(RetrievedChunk(item.chunk, 1.0, 1)))
    budget = overhead + len(header) + len(separator) + len(answer_row) + 30
    assert len(header) + len(separator) > (budget - overhead) // 2

    selected = within_budget([item], budget, query="What is the revenue figure?")
    text = selected[0].chunk.text

    assert header in text
    assert separator in text
    assert answer_row in text
    assert len(prompt.format_excerpt(selected[0])) <= budget


def test_query_table_excerpt_keeps_header_and_row_over_huge_separator():
    header = "| " + " | ".join(f"column {i} label" for i in range(1, 9)) + " |"
    separator = "|" + "-" * (len(header) - 2) + "|"
    answer_row = "| revenue | " + " | ".join(["42"] * 8) + " |"
    table = f"{header}\n{separator}\n{answer_row}\n" + "\n".join(
        f"| item {i} | " + " | ".join([str(i)] * 8) + " |" for i in range(20)
    )
    item = RetrievedChunk(Chunk("doc-p1-0", "doc", 1, "table", table), 1.0, 1)
    overhead = len(prompt.format_excerpt(RetrievedChunk(item.chunk, 1.0, 1)))
    budget = overhead + len(header) + len(answer_row) + 15
    assert len(header) + len(separator) > budget - overhead

    selected = within_budget([item], budget, query="What is the revenue figure?")
    text = selected[0].chunk.text

    assert header in text
    assert answer_row in text
    assert len(prompt.format_excerpt(selected[0])) <= budget
