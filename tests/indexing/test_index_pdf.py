import numpy as np
import pytest

from conftest import read_events
from fakes import FakeConverter, FakeEmbedder, item, make_pdf
from kanggraph_rag.config import Config, EmbeddingConfig, PathsConfig
from kanggraph_rag.indexing.store import load_index, save_index
from kanggraph_rag.parsing.docling_parser import parse_pdf
from kanggraph_rag.pipeline import index_pdf
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import BBox, Chunk, DocIndex


@pytest.fixture
def tracker(tmp_path):
    with Tracker.create(tmp_path / "runs") as t:
        yield t


def config_for(tmp_path, model="fake-embedder"):
    return Config(
        paths=PathsConfig(cache_dir=str(tmp_path / "cache")),
        embedding=EmbeddingConfig(model=model),
    )


def two_items():
    return [item("text", "alpha beta"), item("text", "gamma", pages=(2,))]


def test_index_embeds_the_merged_chunks(tmp_path, tracker):
    embedder = FakeEmbedder()
    index = index_pdf(
        make_pdf(tmp_path),
        config_for(tmp_path),
        tracker=tracker,
        embedder=embedder,
        converter=FakeConverter(two_items()),
    )
    assert [c.page for c in index.chunks] == [1, 2]
    assert index.vectors.shape == (2, embedder.dim)
    assert index.embedding_model == "fake-embedder"
    assert embedder.texts_seen == ["alpha beta", "gamma"]


def test_second_call_loads_the_cache_and_skips_parsing_and_embedding(tmp_path, tracker):
    pdf, config = make_pdf(tmp_path), config_for(tmp_path)
    embedder, converter = FakeEmbedder(), FakeConverter(two_items())
    first = index_pdf(pdf, config, tracker=tracker, embedder=embedder, converter=converter)
    second = index_pdf(pdf, config, tracker=tracker, embedder=embedder, converter=converter)

    assert (embedder.calls, converter.calls) == (1, 1)
    assert second.chunks == first.chunks
    np.testing.assert_array_equal(second.vectors, first.vectors)
    lookups = [e for e in read_events(tracker.path) if e["name"] == "index_cache_lookup"]
    assert [e["meta"]["hit"] for e in lookups] == [False, True]


def test_a_different_embedding_model_or_pdf_does_not_reuse_the_cache(tmp_path, tracker):
    pdf = make_pdf(tmp_path)
    embedder, converter = FakeEmbedder(), FakeConverter(two_items())
    index_pdf(pdf, config_for(tmp_path), tracker=tracker, embedder=embedder, converter=converter)

    other_model = config_for(tmp_path, model="another-model")
    index_pdf(pdf, other_model, tracker=tracker, embedder=embedder, converter=converter)
    assert embedder.calls == 2

    pdf.write_bytes(b"%PDF-fake two")
    index_pdf(pdf, config_for(tmp_path), tracker=tracker, embedder=embedder, converter=converter)
    assert embedder.calls == 3


def test_figures_keep_their_bbox_in_the_parse_but_are_not_indexed(tmp_path, tracker):
    pdf, config = make_pdf(tmp_path), config_for(tmp_path)
    embedder = FakeEmbedder()
    items = [item("text", "alpha"), item("picture", None, bbox=(10, 300, 90, 200))]
    index = index_pdf(
        pdf, config, tracker=tracker, embedder=embedder, converter=FakeConverter(items)
    )

    assert [c.kind for c in index.chunks] == ["text"]
    assert index.vectors.shape[0] == len(index.chunks)
    assert embedder.texts_seen == ["alpha"]

    parsed = parse_pdf(
        pdf, config.parser, cache_dir=config.paths.cache_dir, converter=FakeConverter(items)
    )
    (figure,) = [c for c in parsed.chunks if c.kind == "figure"]
    assert figure.bbox is not None


def test_a_document_with_no_text_is_indexed_without_calling_the_embedder(tmp_path, tracker):
    embedder = FakeEmbedder()
    index = index_pdf(
        make_pdf(tmp_path),
        config_for(tmp_path),
        tracker=tracker,
        embedder=embedder,
        converter=FakeConverter([item("picture", None)]),
    )
    assert index.chunks == []
    assert embedder.calls == 0
    assert index.search(np.zeros(4, dtype=np.float32), 3) == []


def test_saved_index_round_trips_including_missing_bboxes(tmp_path):
    chunks = [
        Chunk("d-p1-0", "d", 1, "text", "hi", BBox(1, 2, 3, 4), 612, 792),
        Chunk("d-p1-1", "d", 1, "table", "| a |"),
    ]
    original = DocIndex("d", "x.pdf", 1, chunks, np.eye(2, dtype=np.float32), "fake-embedder")
    save_index(tmp_path / "entry", original)

    loaded = load_index(tmp_path / "entry")
    assert loaded is not None
    assert loaded.chunks == chunks
    np.testing.assert_array_equal(loaded.vectors, original.vectors)
    assert (loaded.doc_id, loaded.filename, loaded.num_pages) == ("d", "x.pdf", 1)


def test_an_incomplete_cache_entry_is_not_loaded(tmp_path):
    (tmp_path / "entry").mkdir()
    (tmp_path / "entry" / "vectors.npy").write_bytes(b"partial")
    assert load_index(tmp_path / "entry") is None
