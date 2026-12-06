import sys
from types import SimpleNamespace

import numpy as np

from kanggraph_rag.config import EmbeddingConfig
from kanggraph_rag.indexing.embedder import _cached_fastembedder, load_embedder
from kanggraph_rag.tracker import Tracker

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def test_fastembed_uses_cpu_and_normalizes_output(monkeypatch, tmp_path):
    calls = {}

    class FakeTextEmbedding:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def embed(self, texts, *, batch_size):
            calls["embed"] = (texts, batch_size)
            return iter(([3.0, 4.0], [0.0, 2.0]))

    monkeypatch.setitem(
        sys.modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=FakeTextEmbedding),
    )
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "models"))
    _cached_fastembedder.cache_clear()
    config = EmbeddingConfig(
        provider="fastembed", model=MODEL, version="fastembed-0.9.1", batch_size=2
    )

    with Tracker.create(tmp_path / "runs") as tracker:
        vectors = load_embedder(config, tracker).embed(["one", "two"])

    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])
    assert calls["init"] == {
        "model_name": MODEL,
        "cache_dir": str(tmp_path / "models"),
        "threads": 1,
        "providers": ["CPUExecutionProvider"],
    }
    assert calls["embed"] == (["one", "two"], 2)
    _cached_fastembedder.cache_clear()
