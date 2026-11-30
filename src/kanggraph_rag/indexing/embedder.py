"""Local embeddings. The model is loaded lazily and once per process."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from ..config import EmbeddingConfig
from ..tracker import Tracker
from ..types import Embedder


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbeddingConfig) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = config.model
        self._model = SentenceTransformer(config.model, device=config.device)
        self._model.max_seq_length = config.max_seq_length
        self._batch_size = config.batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=2)
def _cached_embedder(config: EmbeddingConfig) -> Embedder:
    return SentenceTransformerEmbedder(config)


def load_embedder(config: EmbeddingConfig, tracker: Tracker) -> Embedder:
    """Load (or reuse) the configured embedder; the load time shows up in the run log."""
    with tracker.stage("load_embedder", model=config.model, device=config.device):
        return _cached_embedder(config)
