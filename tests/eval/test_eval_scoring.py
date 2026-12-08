import json
from pathlib import Path

import pytest

from kanggraph_rag.eval.extraction import parse_extraction
from kanggraph_rag.eval.scoring import accuracy_f1, score_answer

GOLDEN = json.loads((Path(__file__).parent / "fixtures/upstream_scores.json").read_text())
KINDS = {
    "Int": "integer",
    "Float": "float",
    "Str": "string",
    "List": "list",
    "None": "unanswerable",
}


@pytest.mark.parametrize("case", GOLDEN["cases"])
def test_pinned_official_scorer_parity(case):
    assert score_answer(
        case["reference"], case["prediction"], KINDS[case["source_kind"]]
    ) == pytest.approx(case["expected"])


def test_benchmark_f1_is_abstention_aware_not_token_f1():
    metrics = accuracy_f1(
        [(1, False, "8"), (0, False, "3"), (1, True, "Not answerable"), (0, True, "42")]
    )
    assert metrics["accuracy"] == 0.5
    assert metrics["answer_recall"] == 0.5
    assert metrics["answer_precision"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(0.4)


def test_zero_denominators_and_exact_abstention_case():
    assert accuracy_f1([(1, True, "Not answerable")])["f1"] == 0
    assert accuracy_f1([])["accuracy"] is None
    assert accuracy_f1([(1, False, "a"), (1, True, "not answerable")])["f1"] == pytest.approx(2 / 3)


def test_malicious_list_is_not_executed(tmp_path):
    destination = tmp_path / "bad"
    payload = f"[__import__('pathlib').Path({str(destination)!r}).touch()]"
    assert score_answer(["a"], payload, "list") == 0
    assert not destination.exists()
    assert score_answer([], "[]", "list") == 0


def test_extraction_preserves_distinct_failure_and_abstention():
    for value in ("Not answerable", "Fail to answer"):
        parsed = parse_extraction(f"Extracted answer: {value}\nAnswer format: String")
        assert parsed.answer == value
    with pytest.raises(ValueError):
        parse_extraction("The answer is 8")
