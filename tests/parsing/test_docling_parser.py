from conftest import read_events
from fakes import PAGE_H, PAGE_W, FakeConverter, item, make_pdf
from kanggraph_rag.config import ParserConfig
from kanggraph_rag.parsing.docling_parser import parse_pdf, pdf_sha256
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import ParsedDocument


def test_chunks_get_stable_ids_one_based_pages_and_top_left_bboxes(tmp_path):
    pdf = make_pdf(tmp_path)
    converter = FakeConverter(
        [
            item("section_header", "Intro", pages=(1,)),
            item("text", "Body one", pages=(1,)),
            item("list_item", "A bullet", pages=(2,)),
            item("table", "ignored", pages=(2,), markdown="| a | b |"),
        ]
    )
    parsed = parse_pdf(pdf, ParserConfig(), converter=converter)

    assert parsed.doc_id == pdf_sha256(pdf)[:12]
    assert parsed.num_pages == 2
    assert [c.id for c in parsed.chunks] == [
        f"{parsed.doc_id}-p1-0",
        f"{parsed.doc_id}-p1-1",
        f"{parsed.doc_id}-p2-0",
        f"{parsed.doc_id}-p2-1",
    ]
    assert [c.kind for c in parsed.chunks] == ["text", "text", "text", "table"]
    assert parsed.chunks[3].text == "| a | b |"
    first = parsed.chunks[0]
    assert (first.page_width, first.page_height) == (PAGE_W, PAGE_H)
    # Bottom-left (t=700, b=680) becomes top-left (y0=92, y1=112): y0 < y1.
    assert (first.bbox.x0, first.bbox.y0, first.bbox.x1, first.bbox.y1) == (72, 92, 200, 112)


def test_pictures_and_charts_are_kept_as_figures_with_a_bbox_and_no_text(tmp_path):
    converter = FakeConverter(
        [item("picture", None, bbox=(50, 600, 300, 400)), item("chart", None, pages=(2,))]
    )
    parsed = parse_pdf(make_pdf(tmp_path), ParserConfig(), converter=converter)

    assert [(c.kind, c.page, c.text) for c in parsed.chunks] == [
        ("figure", 1, ""),
        ("figure", 2, ""),
    ]
    first = parsed.chunks[0]
    # Bottom-left (t=600, b=400) becomes top-left (y0=192, y1=392).
    assert (first.bbox.x0, first.bbox.y0, first.bbox.x1, first.bbox.y1) == (50, 192, 300, 392)


def test_empty_text_and_unlocated_items_are_dropped_and_counted(tmp_path):
    converter = FakeConverter(
        [
            item("picture", None),
            item("text", "   "),
            item("text", "no position", prov=False),
            item("text", "kept"),
        ]
    )
    with Tracker.create(tmp_path / "runs") as tracker:
        parsed = parse_pdf(make_pdf(tmp_path), ParserConfig(), tracker=tracker, converter=converter)

    assert [c.kind for c in parsed.chunks] == ["figure", "text"]
    (event,) = read_events(tracker.path)
    assert event["name"] == "parse"
    assert event["meta"]["figures"] == 1
    assert event["meta"]["empty"] == 1
    assert event["meta"]["no_provenance"] == 1
    assert event["meta"]["chunks"] == 2


def test_an_item_spanning_pages_is_attributed_to_its_first_page_and_counted(tmp_path):
    converter = FakeConverter([item("text", "split paragraph", pages=(1, 2))])
    with Tracker.create(tmp_path / "runs") as tracker:
        parsed = parse_pdf(make_pdf(tmp_path), ParserConfig(), tracker=tracker, converter=converter)
    assert [c.page for c in parsed.chunks] == [1]
    assert read_events(tracker.path)[0]["meta"]["multi_page_items"] == 1


def test_second_parse_hits_the_cache_and_skips_the_converter(tmp_path):
    pdf, cache = make_pdf(tmp_path), tmp_path / "cache"
    converter = FakeConverter([item("text", "hello")])
    first = parse_pdf(pdf, ParserConfig(), cache_dir=cache, converter=converter)

    with Tracker.create(tmp_path / "runs") as tracker:
        second = parse_pdf(
            pdf, ParserConfig(), tracker=tracker, cache_dir=cache, converter=converter
        )

    assert converter.calls == 1
    assert second == first
    assert isinstance(second, ParsedDocument)
    assert read_events(tracker.path)[0]["meta"]["cache_hit"] is True


def test_the_parser_format_version_is_part_of_the_cache_key(monkeypatch, tmp_path):
    pdf, cache = make_pdf(tmp_path), tmp_path / "cache"
    converter = FakeConverter([item("text", "hello")])
    parse_pdf(pdf, ParserConfig(), cache_dir=cache, converter=converter)

    monkeypatch.setattr("kanggraph_rag.parsing.docling_parser.FORMAT_VERSION", 99)
    parse_pdf(pdf, ParserConfig(), cache_dir=cache, converter=converter)
    assert converter.calls == 2


def test_changed_parser_settings_or_pdf_content_do_not_reuse_the_cache(tmp_path):
    pdf, cache = make_pdf(tmp_path), tmp_path / "cache"
    converter = FakeConverter([item("text", "hello")])
    parse_pdf(pdf, ParserConfig(ocr=False), cache_dir=cache, converter=converter)

    parse_pdf(pdf, ParserConfig(ocr=True), cache_dir=cache, converter=converter)
    assert converter.calls == 2

    pdf.write_bytes(b"%PDF-fake two")
    parse_pdf(pdf, ParserConfig(ocr=False), cache_dir=cache, converter=converter)
    assert converter.calls == 3
