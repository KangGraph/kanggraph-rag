import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "m3docvqa_30" / "gold_pages.py"
SPEC = importlib.util.spec_from_file_location("m3docvqa_gold_pages", SCRIPT)
gold = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gold)

CONFIDENCE = {"exact", "checked", "manual", "probable", "ambiguous", "weak", "table-level"}


def test_names_and_text_ignore_citation_marks_and_punctuation():
    assert gold.document_name("Young & Crazy") == "Young_Crazy"
    assert gold.document_name("Whitney (film)") == "Whitney_film"
    assert gold.document_name("2003–04 Persepolis F.C. season") == "2003_04_Persepolis_F_C_season"
    assert gold.norm("Daei was born[2] in Ardabil, Iran.[3][a]") == "daei was born in ardabil iran"


def test_a_table_row_is_found_on_the_page_that_holds_its_cells_together():
    row = ["2015", "Young & Crazy", "Sunshine & Whiskey"]
    prose = "In 2015 the single Young & Crazy was released. " + "filler " * 200
    table = "Year Single Album 2014 Other 2015 Young & Crazy Sunshine & Whiskey 2016 More"
    holders, primary, confidence, _method, _score = gold.locate_row([[prose, table]], row)
    assert (holders, primary, confidence) == ([2], 2, "exact")


def test_a_row_cell_that_is_only_a_link_does_not_pull_the_match_to_the_references():
    row = ["David Beckham", "Paris Saint-Germain", "http://example.org/news/beckham"]
    table = "No. Pos. Player Transferred To 23 MF David Beckham Paris Saint-Germain 14 FW Edson"
    references = (
        "13 http://example.org/news/beckham David Beckham final game 14 http://example.org/x"
    )
    holders, primary, _confidence, _method, _score = gold.locate_row([[table, references]], row)
    assert (holders, primary) == ([1], 1)


def test_neighbouring_rows_pick_between_two_pages_that_hold_the_same_row():
    row = ["Grand Funk", "Grand Funk Railroad"]
    above = ["Jackson 5", "Diana Ross"]
    prose = "The album Grand Funk by Grand Funk Railroad was released that year."
    table = "20 Diana Ross Jackson 5 Stevie 29 Grand Funk Grand Funk Railroad 30 Okie from Muskogee"
    holders, primary, confidence, method, _score = gold.locate_row([[prose, table]], row, [above])
    assert (holders, primary, confidence) == ([2], 2, "exact")
    assert "neighbours" in method


def test_an_answer_is_found_by_its_neighbours_when_the_passage_was_reworded():
    passage = "Ali Daei (born 21 March 1969) is an Iranian former footballer and coach."
    start = len(passage[: passage.index("1969")].encode())
    pages = [
        "Contents history other " * 30,
        "Ali Daei (Template:Lang-fa; born 21 March 1969) is an Iranian professional footballer",
    ]
    holders, primary, confidence, method, _score = gold.locate_passage(
        pages, passage, start, "1969"
    )
    assert (holders, primary, method) == ([2], 2, "answer in context")
    assert confidence in {"exact", "probable"}


def test_the_committed_annotation_covers_every_selected_question():
    selection = json.loads((gold.HERE / "selection.json").read_text(encoding="utf-8"))
    annotation = json.loads((gold.HERE / "gold_pages.json").read_text(encoding="utf-8"))
    questions = annotation["questions"]
    assert set(questions) == {q["sample_id"] for q in selection["questions"]}
    assert set(annotation["pdf_sha256"]) <= set(selection["pages"])
    picked = {q["sample_id"]: q for q in selection["questions"]}
    for sample_id, question in questions.items():
        documents = set(picked[sample_id]["gold_documents"])
        assert question["hops"]["1"] and question["hops"]["2"], sample_id
        assert question["gold_pages"], sample_id
        for document, page in question["gold_pages"]:
            assert document in documents and isinstance(page, int) and page >= 1
        for item in question["items"]:
            assert item["document_id"] in documents
            assert item["confidence"] in CONFIDENCE
            assert item["modality"] in {"text", "table", "image"}


def test_the_committed_annotation_holds_no_question_answer_or_page_text():
    annotation = json.loads((gold.HERE / "gold_pages.json").read_text(encoding="utf-8"))
    assert set(annotation) == {"pdf_sha256", "questions"}
    for question in annotation["questions"].values():
        assert set(question) == {"qid", "type", "hops", "items", "gold_pages"}
        for item in question["items"]:
            assert set(item) == {
                "modality",
                "document_id",
                "roles",
                "pages",
                "primary_page",
                "candidate_pages",
                "confidence",
                "method",
                "score",
            }
