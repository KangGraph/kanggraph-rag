"""Parsing tolerance for semantically correct replies with cosmetic differences."""

from pathlib import Path

import pytest

from kanggraph_rag.eval.extraction import parse_extraction

FIXTURE = Path(__file__).parent / "fixtures/raw_extractor_reply.txt"

ACCEPTED = [
    pytest.param("Extracted answer: 10\nAnswer format: Integer", "10", "Integer", id="official"),
    pytest.param(
        "Here is the extraction you asked for.\n\n"
        "Extracted answer: 10\n"
        "Answer format: Integer\n"
        "That is the total in the report.",
        "10",
        "Integer",
        id="surrounding-prose",
    ),
    pytest.param(
        "```text\nExtracted answer: 10\nAnswer format: Integer\n```",
        "10",
        "Integer",
        id="fenced-block",
    ),
    pytest.param("EXTRACTED ANSWER: 10\nANSWER FORMAT: Integer", "10", "Integer", id="label-case"),
    pytest.param(
        "**Extracted answer:** 10\n**Answer format:** Integer",
        "10",
        "Integer",
        id="bold-labels",
    ),
    pytest.param(
        "*Extracted answer*: 10\n_Answer format_: Integer",
        "10",
        "Integer",
        id="emphasis-labels",
    ),
    pytest.param(
        "The analysis gives the count. Extracted answer: 10\nAnswer format: Integer",
        "10",
        "Integer",
        id="answer-label-after-sentence",
    ),
    pytest.param(
        "Final.Extracted answer: 10\nAnswer format: Integer",
        "10",
        "Integer",
        id="answer-label-glued-to-sentence",
    ),
    pytest.param(
        "Final. **Extracted answer:** 10\n**Answer format:** Integer",
        "10",
        "Integer",
        id="bold-answer-label-after-sentence",
    ),
    pytest.param(
        'The report calls it "8." Extracted answer: 10\nAnswer format: Integer',
        "10",
        "Integer",
        id="answer-label-after-quoted-sentence",
    ),
    pytest.param(
        "1. Extracted answer: 10\n2. Answer format: Integer",
        "10",
        "Integer",
        id="numbered-labels",
    ),
    pytest.param(
        "\n\nExtracted answer: 10   \n\n\nAnswer format: Integer   \n\n",
        "10",
        "Integer",
        id="blank-lines-and-trailing-space",
    ),
    pytest.param(
        "Preamble.\r\n\r\nExtracted answer: 10\r\nAnswer format: Integer\r\n",
        "10",
        "Integer",
        id="crlf",
    ),
    pytest.param("Extracted answer:\n10\nAnswer format: Integer", "10", "Integer", id="next-line"),
    pytest.param("Extracted answer: 10\nAnswer format: integer", "10", "Integer", id="format-case"),
    pytest.param(
        "Extracted answer: 10\nAnswer format: Integer.",
        "10",
        "Integer",
        id="format-punctuation",
    ),
    pytest.param(
        "Extracted answer: 10\nAnswer format: Integer\n\nExtracted answer: 10",
        "10",
        "Integer",
        id="repeated-identical",
    ),
    # The pinned upstream parser splits on the format label and takes the first answer, so a
    # restated pair is accepted there. One answer plus one recognized literal is enough.
    pytest.param(
        "Extracted answer: 10\nAnswer format: Integer\n\n"
        "Extracted answer: 10\nAnswer format: String",
        "10",
        "Integer",
        id="repeated-pair-both-recognized-first-wins",
    ),
    pytest.param(
        "Extracted answer: 10\nAnswer format: String\n\n"
        "Extracted answer: 10\nAnswer format: The value is a piece of plain text",
        "10",
        "String",
        id="repeated-pair-one-unrecognized",
    ),
    pytest.param(
        "Extracted answer: Not answerable\nAnswer format: String",
        "Not answerable",
        "String",
        id="abstention",
    ),
    pytest.param(
        "Extracted answer: ...\nAnswer format: String",
        "...",
        "String",
        id="punctuation-only-answer",
    ),
]

REJECTED = [
    pytest.param("The answer is 8", "expected official two-field format", id="no-labels"),
    pytest.param(
        'The prompt says "Extracted answer: 10" and "Answer format: Integer".',
        "expected official two-field format",
        id="labels-quoted-in-prose",
    ),
    pytest.param(
        'The prompt says. "Extracted answer: 10" and "Answer format: Integer".',
        "expected official two-field format",
        id="labels-quoted-after-sentence",
    ),
    pytest.param(
        'The model wrote "The answer is 8. Extracted answer: 9. Answer format: Integer".',
        "expected official two-field format",
        id="labels-quoted-inside-sentence",
    ),
    pytest.param("Extracted answer: 8", "answer format is missing", id="missing-format"),
    pytest.param("Answer format: Integer", "extracted answer is missing", id="missing-answer"),
    pytest.param(
        "Extracted answer: 8\nAnswer format: Array",
        "unsupported answer format 'Array'",
        id="unsupported-format",
    ),
    pytest.param(
        "Extracted answer: 8\nAnswer format: String or Integer",
        "unsupported answer format 'String or Integer'",
        id="ambiguous-format",
    ),
    pytest.param(
        "Extracted answer:\nAnswer format: Integer",
        "extracted answer is empty",
        id="empty-answer",
    ),
    pytest.param(
        "Extracted answer: 8\nExtracted answer: 9\nAnswer format: Integer",
        "conflicting answers",
        id="conflicting-answers",
    ),
    pytest.param(
        "The analysis says 8. Extracted answer: 8. Extracted answer: 9\nAnswer format: Integer",
        "conflicting answers",
        id="conflicting-answers-after-sentence",
    ),
    pytest.param(
        "Extracted answer: 8\nAnswer format: Integer\nThe total is 8. Extracted answer: 9",
        "conflicting answers",
        id="multiline-pair-followed-by-glued-conflicting-answer",
    ),
    pytest.param(
        "Extracted answer: 8\nAnswer format: Array\n\n"
        "Extracted answer: 8\nAnswer format: The value is a piece of plain text",
        "unsupported answer format 'Array'",
        id="only-unrecognized-formats",
    ),
    pytest.param(
        "Extracted answer: ...\nAnswer format: String\n\n"
        "Extracted answer: A complete sentence answer (left/right).\nAnswer format: String",
        "conflicting answers",
        id="punctuation-only-answer-conflicts-with-substantive-answer",
    ),
    pytest.param(
        "Extracted answer: ...\nAnswer format: String\n\n"
        "Extracted answer: ?\nAnswer format: String",
        "conflicting answers",
        id="distinct-punctuation-answers-conflict",
    ),
]


@pytest.mark.parametrize(("text", "answer", "answer_format"), ACCEPTED)
def test_parse_extraction_accepts_harmless_presentation_variance(text, answer, answer_format):
    parsed = parse_extraction(text)
    assert parsed.answer == answer
    assert parsed.answer_format == answer_format
    assert parsed.raw_response == text


@pytest.mark.parametrize(("text", "reason"), REJECTED)
def test_parse_extraction_still_refuses_ambiguous_or_incomplete_replies(text, reason):
    with pytest.raises(ValueError, match=reason):
        parse_extraction(text)


def test_raw_extractor_reply_fixture_extracts_the_intended_answer():
    raw = FIXTURE.read_text(encoding="utf-8")
    assert "Extracted answer: 10" in raw and "Answer format: Integer" in raw
    parsed = parse_extraction(raw)
    assert parsed.answer == "10"
    assert parsed.answer_format == "Integer"
    assert parsed.raw_response == raw
