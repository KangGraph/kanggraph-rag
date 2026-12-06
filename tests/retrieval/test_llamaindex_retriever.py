import numpy as np

from fakes import FakeEmbedder
from kanggraph_rag.indexing.store import load_index, save_index
from kanggraph_rag.retrieval.llamaindex import (
    INDEX_DIR,
    LlamaIndexVectorRetriever,
    persist_vector_index,
)
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import Chunk, DocIndex


def test_llamaindex_retrieves_citable_chunks_from_persisted_vectors(tmp_path):
    chunks = [
        Chunk("doc-p1-0", "doc", 1, "text", "Photosynthesis uses light energy."),
        Chunk("doc-p2-0", "doc", 2, "text", "The shuttle arrives every hour."),
    ]
    embedder = FakeEmbedder()
    vectors = embedder.embed([chunk.text for chunk in chunks])
    index = DocIndex("doc", "sample.pdf", 2, chunks, vectors, embedder.model_name)
    directory = tmp_path / "index"
    save_index(directory, index)
    persist_vector_index(index, directory / INDEX_DIR)
    loaded = load_index(directory)
    assert loaded is not None

    with Tracker.create(tmp_path / "runs") as tracker:
        (result,) = LlamaIndexVectorRetriever(loaded, embedder, tracker, 1).retrieve(
            "How often does the shuttle arrive?"
        )

    assert result.chunk.id == "doc-p2-0"
    assert result.chunk.page == 2
    assert result.rank == 1
    assert result.score > 0
    assert np.isclose(np.linalg.norm(loaded.vectors[1]), 1.0)
