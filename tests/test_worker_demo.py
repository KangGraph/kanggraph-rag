from pathlib import Path

import pypdfium2 as pdfium
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeConverter, FakeEmbedder, FakeLLM, item
from kanggraph_rag.config import (
    ChunkingConfig,
    Config,
    EmbeddingConfig,
    PathsConfig,
    RetrievalConfig,
)
from kanggraph_rag.pipeline import ask, index_pdf
from kanggraph_rag.tracker import Tracker


def _synthetic_pdf(path: Path) -> None:
    document = canvas.Canvas(str(path), pagesize=letter)
    document.drawString(72, 720, "Synthetic page one: photosynthesis uses light.")
    document.showPage()
    document.drawString(72, 720, "Synthetic page two: the shuttle arrives every hour.")
    document.showPage()
    document.save()


def test_synthetic_pdf_runs_through_index_retrieval_and_page_citation(tmp_path):
    pdf = tmp_path / "synthetic.pdf"
    _synthetic_pdf(pdf)
    page_two_text = "Synthetic page two: the shuttle arrives every hour."
    config = Config(
        embedding=EmbeddingConfig(model="fake-embedder"),
        retrieval=RetrievalConfig(top_k=1, backend="llamaindex"),
        chunking=ChunkingConfig(max_chars=1200),
        paths=PathsConfig(cache_dir=str(tmp_path / "cache")),
    )
    embedder = FakeEmbedder()
    converter = FakeConverter(
        [
            item("text", "Synthetic page one: photosynthesis uses light.", pages=(1,)),
            item("text", page_two_text, pages=(2,)),
        ],
        pages=2,
    )

    with Tracker.create(tmp_path / "runs", label="synthetic-demo") as tracker:
        index = index_pdf(pdf, config, tracker=tracker, embedder=embedder, converter=converter)
        cited_chunk = next(chunk for chunk in index.chunks if chunk.page == 2)
        result = ask(
            index,
            "How often does the shuttle arrive?",
            config=config,
            tracker=tracker,
            embedder=embedder,
            llm=FakeLLM(text=f"It arrives every hour [{cited_chunk.id}]."),
        )

    source = pdfium.PdfDocument(str(pdf))
    first_page = source[0].get_textpage().get_text_range()
    second_page = source[1].get_textpage().get_text_range()
    assert page_two_text in second_page
    assert page_two_text not in first_page
    assert result.retrieved_pages == [2]
    assert result.cited_pages == [2]
    assert result.cited_chunk_ids == [cited_chunk.id]
