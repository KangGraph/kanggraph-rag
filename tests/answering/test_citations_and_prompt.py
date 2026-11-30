from kanggraph_rag.answering.citations import is_not_answerable, parse_citations
from kanggraph_rag.answering.prompt import SYSTEM_PROMPT, build_messages
from kanggraph_rag.types import NOT_ANSWERABLE, Chunk, RetrievedChunk

CONTEXT = {"d-p3-1": 3, "d-p7-0": 7, "d-p3-2": 3}


def test_ids_and_pages_are_taken_from_brackets_in_order_of_first_mention():
    ids, pages = parse_citations("It runs hourly [d-p7-0] and daily [d-p3-1].", CONTEXT)
    assert ids == ["d-p7-0", "d-p3-1"]
    assert pages == [3, 7]


def test_several_ids_in_one_bracket_and_repeats_are_handled():
    ids, pages = parse_citations("Yes [d-p3-1, d-p3-2]; again [d-p3-1].", CONTEXT)
    assert ids == ["d-p3-1", "d-p3-2"]
    assert pages == [3]


def test_made_up_ids_and_model_written_page_numbers_are_not_citations():
    ids, pages = parse_citations("See [d-p9-9] and [page 3] and (d-p3-1).", CONTEXT)
    assert (ids, pages) == ([], [])


def test_not_answerable_is_recognised_with_loose_punctuation_and_case():
    assert is_not_answerable("Not answerable")
    assert is_not_answerable("  not answerable.\n")
    assert not is_not_answerable("Not answerable, but the shuttle runs hourly [d-p3-1]")


def test_messages_list_excerpts_by_rank_with_ids_pages_and_the_question():
    low = RetrievedChunk(Chunk("d-p5-0", "d", 5, "text", "less relevant"), score=0.1, rank=2)
    high = RetrievedChunk(Chunk("d-p2-1", "d", 2, "table", "| a | b |"), score=0.9, rank=1)
    system, user = build_messages("What is a?", [low, high])

    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert NOT_ANSWERABLE in SYSTEM_PROMPT
    body = user["content"]
    assert body.index("[d-p2-1] (page 2, table)") < body.index("[d-p5-0] (page 5, text)")
    assert "| a | b |" in body
    assert body.endswith("Question: What is a?")
