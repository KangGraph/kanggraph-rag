import pytest

from kanggraph_rag.eval.io import inside
from kanggraph_rag.eval.loaders.mmlongbench_doc import REVISION, MMLongBenchDocLoader, literal_list
from kanggraph_rag.eval.schemas import Document


def normalize(tmp_path, rows):
    loader = MMLongBenchDocLoader({}, tmp_path)
    loader.rows = rows
    loader.docs = {
        "x.pdf": Document(
            document_id="x.pdf", pdf_path="x.pdf", source_revision=REVISION, page_count=20
        )
    }
    return loader._dataset().samples


def source(**kwargs):
    return dict(
        doc_id="x.pdf",
        question="Which value?",
        doc_type="report",
        answer="8",
        answer_format="Int",
        evidence_sources="['Table', 'Figure']",
        evidence_pages="[1, 1, 2]",
        **kwargs,
    )


def test_duplicate_questions_have_distinct_ids_and_pages_deduplicate(tmp_path):
    samples = normalize(tmp_path, [source(), {**source(), "answer": "9"}])
    assert samples[0].sample_id != samples[1].sample_id
    assert len(samples[0].gold_pages) == 2
    assert samples[0].evidence_types == ["image", "table"]
    assert "duplicate_document_question_pair" in samples[1].validation_issues


def test_empty_pages_are_not_unanswerable(tmp_path):
    sample = normalize(tmp_path, [{**source(), "evidence_pages": "[]"}])[0]
    assert not sample.is_unanswerable
    assert sample.evidence_status == "missing"
    assert sample.page_scope == "unknown"


@pytest.mark.parametrize("pages", ["[0]", "[1, 1418]", "[True]", "[1.5]", "not a list"])
def test_bad_pages_invalidate_entire_recall_label(tmp_path, pages):
    sample = normalize(tmp_path, [{**source(), "evidence_pages": pages}])[0]
    assert sample.evidence_status == "invalid"
    assert sample.page_scope == "unknown"
    assert sample.reference_answer == "8"


def test_unanswerable_with_labels_is_preserved_for_audit(tmp_path):
    sample = normalize(
        tmp_path, [{**source(), "answer": "Not answerable", "answer_format": "None"}]
    )[0]
    assert sample.is_unanswerable
    assert sample.evidence_status == "not_applicable"
    assert "unanswerable_with_evidence" in sample.validation_issues


def test_unknown_types_are_not_silently_text(tmp_path):
    sample = normalize(tmp_path, [{**source(), "evidence_sources": "['new-type']"}])[0]
    assert sample.evidence_types == []
    assert "unknown_evidence_type" in sample.validation_issues


def test_scalar_labelled_list_follows_official_one_item_rule(tmp_path):
    sample = normalize(tmp_path, [{**source(), "answer": "92", "answer_format": "List"}])[0]
    assert sample.reference_answer == ["92"]
    assert "list_answer_scalar_wrapped" in sample.validation_issues


def test_literal_parser_rejects_code_and_escaping_paths(tmp_path):
    with pytest.raises((ValueError, SyntaxError)):
        literal_list("__import__('os').getcwd()")
    with pytest.raises(ValueError):
        inside(tmp_path, "../outside.pdf")


def test_pinned_local_metadata_rejects_modified_content(tmp_path):
    (tmp_path / "samples.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        MMLongBenchDocLoader({"source_path": "samples.json"}, tmp_path).load()
