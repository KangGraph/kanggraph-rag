"""Local and hosted embeddings, loaded lazily and tracked per provider call."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from openai import OpenAI

from ..config import ConfigError, EmbeddingConfig
from ..tracker import Tracker
from ..types import Embedder


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbeddingConfig) -> None:
        from importlib import import_module

        SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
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


class FastEmbedder:
    """CPU ONNX embeddings with a persistent disk cache and bounded runtime threads."""

    def __init__(self, config: EmbeddingConfig) -> None:
        from importlib import import_module

        TextEmbedding = import_module("fastembed").TextEmbedding
        self.model_name = config.model
        self._batch_size = config.batch_size
        self._model = TextEmbedding(
            model_name=config.model,
            cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"),
            threads=1,
            providers=["CPUExecutionProvider"],
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = np.asarray(
            list(self._model.embed(list(texts), batch_size=self._batch_size)), dtype=np.float32
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class OpenAICompatibleEmbedder:
    """Hosted embeddings through the OpenAI-compatible embeddings API."""

    def __init__(
        self,
        config: EmbeddingConfig,
        tracker: Tracker,
        *,
        client: Any | None = None,
    ) -> None:
        self.model_name = config.model
        self._tracker = tracker
        self._batch_size = config.batch_size
        self._client = client or OpenAI(base_url=config.base_url, api_key=config.api_key())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            started = time.perf_counter()
            try:
                response = self._client.embeddings.create(model=self.model_name, input=batch)
            except Exception as exc:
                self._tracker.embedding_call(
                    provider="openai-compatible",
                    model_requested=self.model_name,
                    model_id=None,
                    usage_raw=None,
                    latency_s=time.perf_counter() - started,
                    status="error",
                    error=type(exc).__name__,
                )
                raise RuntimeError("Embedding provider request failed") from None

            usage = response.usage.model_dump() if response.usage is not None else None
            self._tracker.embedding_call(
                provider="openai-compatible",
                model_requested=self.model_name,
                model_id=getattr(response, "model", None),
                usage_raw=usage,
                latency_s=time.perf_counter() - started,
            )
            vectors = np.asarray(
                [item.embedding for item in sorted(response.data, key=lambda item: item.index)],
                dtype=np.float32,
            )
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            batches.append(vectors / norms)
        return np.concatenate(batches, axis=0)


@lru_cache(maxsize=2)
def _cached_embedder(config: EmbeddingConfig) -> Embedder:
    return SentenceTransformerEmbedder(config)


@lru_cache(maxsize=2)
def _cached_fastembedder(config: EmbeddingConfig) -> Embedder:
    return FastEmbedder(config)


def load_embedder(config: EmbeddingConfig, tracker: Tracker) -> Embedder:
    """Load (or reuse) the configured embedder; the load time shows up in the run log."""
    with tracker.stage("load_embedder", provider=config.provider, model=config.model):
        if config.provider == "sentence-transformers":
            return _cached_embedder(config)
        if config.provider == "fastembed":
            return _cached_fastembedder(config)
        if config.provider == "openai":
            return OpenAICompatibleEmbedder(config, tracker)
        raise ConfigError(f"Unsupported embedding provider: {config.provider}")
