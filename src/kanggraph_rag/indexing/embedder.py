"""Local and hosted embeddings, loaded lazily and tracked per provider call."""

from __future__ import annotations

import json
import os
import random
import re
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_ERROR_BODY_BYTES = 4096
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9_.-]{1,40}")


@dataclass(frozen=True)
class _FailureDetail:
    """Sanitized classification of one failed route call: no URL, body text or input text."""

    status: int | None
    code: str | None
    error_type: str

    def summary(self, inputs: int, input_chars: int) -> str:
        status = "none" if self.status is None else self.status
        return (
            f"status={status}, code={self.code or 'none'}, type={self.error_type}, "
            f"inputs={inputs}, input_chars={input_chars}"
        )


class _EmbeddingFailure(Exception):
    """Carries a sanitized classification without exposing the provider response."""

    def __init__(self, detail: _FailureDetail) -> None:
        super().__init__(detail.error_type)
        self.detail = detail


def _safe_token(value: Any) -> str | None:
    """A short numeric or string provider code, or None when it is not safe to log."""
    if type(value) is int and 0 <= value < 10**9:
        return str(value)
    if isinstance(value, str) and _SAFE_TOKEN.fullmatch(value):
        return value
    return None


def _provider_failure(payload: Any) -> _FailureDetail:
    """Classify a body the provider marked unsuccessful, ignoring its message text."""
    errors = payload.get("errors") if isinstance(payload, dict) else None
    first = errors[0] if isinstance(errors, list) and errors else None
    if not isinstance(first, dict):
        return _FailureDetail(200, None, "provider_error")
    return _FailureDetail(
        200, _safe_token(first.get("code")), _safe_token(first.get("type")) or "provider_error"
    )


def _http_failure(error: urllib.error.HTTPError) -> _FailureDetail:
    """Classify an HTTP error response without keeping its body."""
    status = error.code if type(error.code) is int and 100 <= error.code <= 599 else None
    try:
        payload = json.loads(error.read(_ERROR_BODY_BYTES))
    except Exception:
        payload = None
    if not isinstance(payload, dict):
        return _FailureDetail(status, None, "http_error")
    detail = _provider_failure(payload)
    return _FailureDetail(status, detail.code, detail.error_type)


# The caption path's rule, applied to the second paid stage that fans out across a document: four
# attempts in total, and only a transient failure earns another, so the two fanned-out paid paths
# agree on the ceiling. Run 08 lost preparation to a single Workers AI transport failure after
# 40.9 s because this path retried nothing; the extra window costs 8-16 s and keeps four 30 s
# requests plus waits well inside a bounded preparation step.
_EMBED_ATTEMPTS = 4
_EMBED_RETRY_DELAYS = ((1.0, 2.0), (4.0, 8.0), (8.0, 16.0))
_EMBED_SLEEP: Callable[[float], None] = time.sleep
_EMBED_JITTER: Callable[[], float] = random.random


def _retryable_failure(detail: _FailureDetail) -> bool:
    """Whether the failed route call is transient enough for another attempt.

    No status means the request never got an answer (transport or timeout), a 5xx means the
    provider was momentarily unable to serve, and a 429 asks for a slower pace; all three can clear
    on their own. Every other status, and a 200 with an unusable body, is the request's own fault.
    """
    status = detail.status
    return status is None or status == 429 or 500 <= status < 600


def _embed_backoff(attempt: int) -> float:
    """Jittered seconds to wait before the next attempt, given the attempt that just failed."""
    low, high = _EMBED_RETRY_DELAYS[attempt - 1]
    return low + (high - low) * _EMBED_JITTER()


class CloudflareWorkersAIEmbedder:
    """Embeddings from the native Workers AI ``/ai/run/{model}`` route.

    Uses ``urllib`` rather than ``httpx`` because httpx logs each request URL at INFO, and this
    URL contains the account ID.

    A transient failure - a timeout, a dropped connection, a 5xx, or a 429 - is retried at most
    three times, four attempts in total, with a jittered 1-2 s wait before the second attempt, 4-8 s
    before the third and 8-16 s before the fourth. Any other 4xx, and a 200 whose body is unusable,
    fails immediately: those repeat on a retry. This is the caption path's rule and ceiling, so the
    two paid stages that fan out across a document - captions and embeddings - share one retry
    policy; every attempt is its own tracked ``embedding_call`` with its own usage, and a
    first-attempt success never waits.
    """

    _REQUEST_TIMEOUT_S = 30
    _MAX_RESPONSE_BYTES = 8 * 1024 * 1024
    _ACCOUNT_ID = re.compile(r"[0-9a-fA-F]{32}")
    _MODEL_ID = re.compile(r"@[a-z0-9_-]+/[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*")
    _ERROR = "Cloudflare Workers AI embedding call failed"

    def __init__(
        self,
        config: EmbeddingConfig,
        tracker: Tracker,
        *,
        opener: Any | None = None,
    ) -> None:
        if not self._MODEL_ID.fullmatch(config.model):
            raise ConfigError("embedding.model is not a Cloudflare model identifier")
        if config.batch_size < 1:
            raise ConfigError("embedding.batch_size must be positive")
        account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        if not self._ACCOUNT_ID.fullmatch(account_id):
            raise ConfigError("CLOUDFLARE_ACCOUNT_ID is not set or invalid")

        self.model_name = config.model
        self._tracker = tracker
        self._batch_size = config.batch_size
        self._token = config.api_key()
        self._url = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{config.model}"
        )
        self._opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirect(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )

    def _request(self, texts: list[str]) -> dict[str, Any]:
        request = urllib.request.Request(
            self._url,
            data=json.dumps({"input": texts}, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self._REQUEST_TIMEOUT_S) as response:
                body = response.read(self._MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            raise _EmbeddingFailure(_http_failure(error)) from None
        except Exception:
            raise _EmbeddingFailure(_FailureDetail(None, None, "transport")) from None
        if len(body) > self._MAX_RESPONSE_BYTES:
            raise _EmbeddingFailure(_FailureDetail(200, None, "invalid_response"))
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise _EmbeddingFailure(_FailureDetail(200, None, "invalid_response")) from None
        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise _EmbeddingFailure(_provider_failure(payload))
        result = payload.get("result")
        if not isinstance(result, dict):
            raise _EmbeddingFailure(_FailureDetail(200, None, "invalid_response"))
        return result

    @staticmethod
    def _vectors(result: dict[str, Any], count: int) -> np.ndarray:
        """One ``{object, index, embedding}`` per request input, reordered by ``index``."""
        data = result.get("data")
        if not isinstance(data, list) or len(data) != count:
            raise ValueError
        ordered: list[list[Any] | None] = [None] * count
        for item in data:
            if not isinstance(item, dict) or item.get("object") != "embedding":
                raise ValueError
            index, vector = item.get("index"), item.get("embedding")
            if (
                type(index) is not int
                or not 0 <= index < count
                or ordered[index] is not None
                or not isinstance(vector, list)
                or not vector
            ):
                raise ValueError
            ordered[index] = vector
        if any(vector is None for vector in ordered):
            raise ValueError
        vectors = [vector for vector in ordered if vector is not None]
        if len(vectors) != count or any(
            type(value) is not int and type(value) is not float
            for vector in vectors
            for value in vector
        ):
            raise ValueError
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError):
            raise ValueError from None
        if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
            raise ValueError
        if not np.isfinite(matrix).all():
            raise ValueError
        wide = matrix.astype(np.float64)
        norms = np.linalg.norm(wide, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return np.asarray(wide / norms, dtype=np.float32)

    @classmethod
    def _reported_model(cls, value: Any) -> str | None:
        return value if isinstance(value, str) and cls._MODEL_ID.fullmatch(value) else None

    @staticmethod
    def _reported_usage(value: Any) -> dict[str, int] | None:
        if not isinstance(value, dict):
            return None
        usage = {
            key: value[key]
            for key in ("prompt_tokens", "total_tokens")
            if type(value.get(key)) is int and value[key] >= 0
        }
        return usage or None

    @staticmethod
    def _failure_detail(error: Exception) -> _FailureDetail:
        """Classify whatever escaped one request: the route, the response shape or transport."""
        if isinstance(error, _EmbeddingFailure):
            return error.detail
        if isinstance(error, ValueError):
            return _FailureDetail(200, None, "invalid_response")
        return _FailureDetail(None, None, "transport")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Cloudflare Workers AI accepts text strings only")

        batches: list[np.ndarray] = []
        width: int | None = None
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            attempt = 1
            while True:
                started = time.perf_counter()
                model_id, usage_raw = None, None
                try:
                    result = self._request(batch)
                    model_id = self._reported_model(result.get("model"))
                    usage_raw = self._reported_usage(result.get("usage"))
                    vectors = self._vectors(result, len(batch))
                    # A width change must fail here, inside this request's sanitized error path.
                    if width is None:
                        width = vectors.shape[1]
                    elif vectors.shape[1] != width:
                        raise ValueError
                except Exception as error:
                    detail = self._failure_detail(error)
                    message = (
                        f"{self._ERROR} "
                        f"({detail.summary(len(batch), sum(len(text) for text in batch))})"
                    )
                    self._tracker.embedding_call(
                        provider="cloudflare",
                        model_requested=self.model_name,
                        model_id=model_id,
                        usage_raw=usage_raw,
                        latency_s=time.perf_counter() - started,
                        status="error",
                        error=message,
                        attempt=attempt,
                    )
                    if not _retryable_failure(detail) or attempt >= _EMBED_ATTEMPTS:
                        raise RuntimeError(message) from None
                    _EMBED_SLEEP(_embed_backoff(attempt))
                    attempt += 1
                    continue

                self._tracker.embedding_call(
                    provider="cloudflare",
                    model_requested=self.model_name,
                    model_id=model_id,
                    usage_raw=usage_raw,
                    latency_s=time.perf_counter() - started,
                    attempt=attempt,
                )
                batches.append(vectors)
                break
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
        if config.provider == "cloudflare":
            return CloudflareWorkersAIEmbedder(config, tracker)
        raise ConfigError(f"Unsupported embedding provider: {config.provider}")
