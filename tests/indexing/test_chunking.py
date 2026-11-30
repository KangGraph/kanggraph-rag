from kanggraph_rag.indexing.chunking import merge_chunks
from kanggraph_rag.types import BBox, Chunk


def chunk(page, index, text, kind="text", bbox=None):
    return Chunk(
        id=f"d-p{page}-{index}",
        doc_id="d",
        page=page,
        kind=kind,
        text=text,
        bbox=bbox,
        page_width=612,
        page_height=792,
    )


def test_consecutive_same_page_text_is_merged_and_ids_are_renumbered_per_page():
    merged = merge_chunks(
        [chunk(1, 0, "Intro"), chunk(1, 1, "Body"), chunk(2, 0, "Next page")], max_chars=100
    )
    assert [(c.id, c.page, c.text) for c in merged] == [
        ("d-p1-0", 1, "Intro\nBody"),
        ("d-p2-0", 2, "Next page"),
    ]


def test_a_group_closes_before_it_would_exceed_max_chars():
    items = [chunk(1, i, "x" * 40) for i in range(3)]
    merged = merge_chunks(items, max_chars=90)
    # 40 + 1 + 40 = 81 fits; adding a third (81 + 1 + 40) does not.
    assert [len(c.text) for c in merged] == [81, 40]
    assert [c.id for c in merged] == ["d-p1-0", "d-p1-1"]


def test_one_item_longer_than_max_chars_is_kept_whole():
    merged = merge_chunks([chunk(1, 0, "y" * 500)], max_chars=100)
    assert len(merged) == 1
    assert len(merged[0].text) == 500


def test_tables_stay_on_their_own_and_split_the_text_around_them():
    merged = merge_chunks(
        [chunk(1, 0, "before"), chunk(1, 1, "| a |", kind="table"), chunk(1, 2, "after")],
        max_chars=100,
    )
    assert [(c.kind, c.text) for c in merged] == [
        ("text", "before"),
        ("table", "| a |"),
        ("text", "after"),
    ]


def test_merged_bbox_is_the_union_and_missing_boxes_are_ignored():
    merged = merge_chunks(
        [
            chunk(1, 0, "a", bbox=BBox(10, 20, 100, 40)),
            chunk(1, 1, "b", bbox=BBox(5, 50, 120, 70)),
            chunk(1, 2, "c"),
        ],
        max_chars=100,
    )
    assert merged[0].bbox == BBox(5, 20, 120, 70)
    assert merge_chunks([chunk(1, 0, "no box")], max_chars=100)[0].bbox is None


def test_nothing_in_nothing_out():
    assert merge_chunks([], max_chars=100) == []
