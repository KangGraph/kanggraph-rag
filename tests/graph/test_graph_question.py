"""Question analysis: one paid JSON call, strict validation, and a deterministic fallback."""

import pytest

from fakes import FakeLLM
from kanggraph_rag.config import Config, GraphConfig
from kanggraph_rag.graph.question import (
    QuestionAnalysis,
    analyse_question,
    anchors,
    content_words,
    deterministic_analysis,
    parse_analysis,
)
from kanggraph_rag.tracker import Tracker

VALID = (
    '{"entities": ["GLM-5.3"], "aliases": ["GLM"], "question_type": "factual",'
    ' "relations": ["mentions"]}'
)


def analyse(tmp_path, text="ok", mode="llm"):
    config = Config(graph=GraphConfig(question_analysis=mode))
    tracker = Tracker.create(tmp_path / "runs")
    return analyse_question(
        "Which model does the pipeline use?", config, tracker, llm=FakeLLM(text=text)
    )


def test_a_valid_reply_is_parsed_as_the_paid_analysis(tmp_path):
    analysis, mode = analyse(tmp_path, VALID)

    assert mode == "llm"
    assert analysis.entities == ("GLM-5.3",)
    assert analysis.aliases == ("GLM",)
    assert analysis.question_type == "factual"
    assert analysis.names() == ("GLM-5.3", "GLM")


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        "",
        '{"entities": ["x"], "unexpected": 1}',
        '{"entities": [], "aliases": []}',
        '{"entities": "a string"}',
    ],
)
def test_an_unusable_reply_falls_back_to_the_question_s_content_words(tmp_path, reply):
    analysis, mode = analyse(tmp_path, reply)

    assert mode == "deterministic"
    assert analysis.entities == ("model", "pipeline", "use")


def test_a_failed_call_degrades_retrieval_and_never_loses_the_question(tmp_path):
    class FailingLLM:
        def complete(self, messages, *, purpose, question_id=None, attempt=1):
            del messages, purpose, question_id, attempt
            raise RuntimeError("provider is down")

    config = Config()
    tracker = Tracker.create(tmp_path / "runs")
    analysis, mode = analyse_question(
        "Which model does the pipeline use?", config, tracker, llm=FailingLLM()
    )

    assert mode == "deterministic"
    assert analysis.entities == ("model", "pipeline", "use")


def test_the_deterministic_mode_spends_no_call(tmp_path):
    llm = FakeLLM(text=VALID)
    config = Config(graph=GraphConfig(question_analysis="deterministic"))
    tracker = Tracker.create(tmp_path / "runs")

    analysis, mode = analyse_question(
        "Which model does the pipeline use?", config, tracker, llm=llm
    )

    assert mode == "deterministic"
    assert llm.calls == []
    assert analysis.entities == ("model", "pipeline", "use")


def test_content_words_drop_stopwords_short_tokens_and_repeats():
    assert content_words("Which pipeline uses the model, and which pipeline uses it?") == (
        "pipeline",
        "uses",
        "model",
    )


def test_deterministic_analysis_caps_long_questions_at_the_schema_limit():
    question = " ".join(f"term{index}" for index in range(20))

    analysis = deterministic_analysis(question)

    assert len(analysis.entities) == 12
    assert analysis.entities[0] == "term0"
    assert analysis.entities[-1] == "term11"
    assert content_words(question)[-1] == "term19"


def test_anchors_are_read_in_the_order_the_question_names_them():
    assert anchors("Compare Figure 3 with Table 2 on page 12 and page 4") == [
        ("figure", 3),
        ("table", 2),
        ("page", 12),
        ("page", 4),
    ]
    assert anchors("What is shown?") == []


def test_an_analysis_without_a_name_is_empty():
    assert QuestionAnalysis().empty()
    assert not parse_analysis(VALID).empty()
