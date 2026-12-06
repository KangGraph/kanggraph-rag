"""Measure a local synthetic worker start/index path without provider credentials."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeConverter, FakeLLM, FakeObjectStore, item
from kanggraph_rag import service
from kanggraph_rag.config import (
    ChunkingConfig,
    Config,
    EmbeddingConfig,
    PathsConfig,
    RetrievalConfig,
    WorkerConfig,
)
from kanggraph_rag.pipeline import ask, index_pdf


def _synthetic_pdf() -> bytes:
    stream = BytesIO()
    document = canvas.Canvas(stream, pagesize=letter)
    document.drawString(72, 720, "Synthetic page one: solar panels use sunlight.")
    document.showPage()
    document.drawString(72, 720, "Synthetic page two: the train arrives hourly.")
    document.save()
    return stream.getvalue()


def _cache_size_mb(path: Path) -> float:
    seen: set[tuple[int, int]] = set()
    total = 0
    for file in path.rglob("*"):
        if file.is_file():
            stat = file.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity not in seen:
                seen.add(identity)
                total += stat.st_size
    return round(total / 1024**2, 1)


def main() -> None:
    source = _synthetic_pdf()
    config = Config(
        embedding=EmbeddingConfig(
            provider="fastembed",
            model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            version="fastembed-0.9.1",
            batch_size=32,
            max_seq_length=128,
        ),
        retrieval=RetrievalConfig(backend="numpy", top_k=1),
        chunking=ChunkingConfig(max_chars=400),
        paths=PathsConfig(cache_dir="/tmp/kanggraph-rag-probe-cache"),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10, heartbeat_interval_s=1),
    )
    object_prefix = (
        f"rag/{uuid.uuid4()}/{hashlib.sha256(source).hexdigest()}/"
        f"{service.config_fingerprint(config)}/{uuid.uuid4()}"
    )
    store = FakeObjectStore()
    store.put(f"{object_prefix}/source.pdf", source, content_type="application/pdf")
    converter = FakeConverter(
        [
            item("text", "Synthetic page one: solar panels use sunlight.", pages=(1,)),
            item("text", "Synthetic page two: the train arrives hourly.", pages=(2,)),
        ],
        pages=2,
    )

    indexed: dict[str, str | int] = {}
    page_two_chunk_id = ""

    def fake_backends(pdf_path, run_config, *, tracker, progress):
        nonlocal page_two_chunk_id
        index = index_pdf(
            pdf_path, run_config, tracker=tracker, converter=converter, progress=progress
        )
        indexed["model"] = index.embedding_model
        indexed["dimension"] = int(index.vectors.shape[1])
        page_two_chunk_id = next(chunk.id for chunk in index.chunks if chunk.page == 2)
        return index

    def fake_ask(index, question, *, config, tracker):
        return ask(
            index,
            question,
            config=config,
            tracker=tracker,
            llm=FakeLLM(text=f"It arrives hourly [{page_two_chunk_id}]."),
        )

    token = "local-synthetic-worker-token"
    cache_path = Path(os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/kanggraph-fastembed-cache"))
    original_cache = os.environ.get("FASTEMBED_CACHE_PATH")
    os.environ["FASTEMBED_CACHE_PATH"] = str(cache_path)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    service.app.dependency_overrides[service.get_object_store] = lambda: store
    original_index_pdf = service.index_pdf
    original_ask = service.ask
    original_token = service.os.environ.get(service.SERVICE_TOKEN_ENV)
    service.index_pdf = fake_backends
    service.ask = fake_ask
    service.os.environ[service.SERVICE_TOKEN_ENV] = token
    try:
        started = time.perf_counter()
        with TestClient(service.app) as client:
            startup_ms = round((time.perf_counter() - started) * 1000, 1)
            health = client.get("/healthz")
            baseline = client.get(
                "/v1/metrics", headers={"Authorization": f"Bearer {token}"}
            ).json()
            index_started = time.perf_counter()
            response = client.post(
                "/v1/index",
                headers={"Authorization": f"Bearer {token}"},
                json={"object_prefix": object_prefix, "max_pages": 10},
            )
            index_ms = round((time.perf_counter() - index_started) * 1000, 1)
            events = [json.loads(line) for line in response.text.splitlines()]
            ask_started = time.perf_counter()
            answer = client.post(
                "/v1/ask",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "object_prefix": object_prefix,
                    "question": "How often does the train arrive?",
                },
            )
            ask_ms = round((time.perf_counter() - ask_started) * 1000, 1)
            metrics = client.get("/v1/metrics", headers={"Authorization": f"Bearer {token}"}).json()
        terminal = events[-1]
        if (
            health.status_code != 200
            or response.status_code != 200
            or terminal["status"] != "ready"
            or answer.status_code != 200
            or answer.json()["citations"] != [{"chunk_id": page_two_chunk_id, "page": 2}]
        ):
            raise SystemExit("Synthetic worker probe failed")
        print(
            json.dumps(
                {
                    "mode": "synthetic PDF; local ONNX embedding; in-process TestClient",
                    "startup_ms": startup_ms,
                    "index_ms": index_ms,
                    "ask_ms": ask_ms,
                    "embedding_model": indexed["model"],
                    "embedding_dimension": indexed["dimension"],
                    "model_cache_mb": _cache_size_mb(cache_path),
                    "pages": terminal["total_pages"],
                    "baseline_rss_mb": baseline["current_rss_mb"],
                    "post_index_rss_mb": metrics["current_rss_mb"],
                    "peak_rss_mb": metrics["peak_rss_mb"],
                },
                sort_keys=True,
            )
        )
    finally:
        service.app.dependency_overrides.clear()
        service.index_pdf = original_index_pdf
        service.ask = original_ask
        if original_token is None:
            service.os.environ.pop(service.SERVICE_TOKEN_ENV, None)
        else:
            service.os.environ[service.SERVICE_TOKEN_ENV] = original_token
        if original_cache is None:
            os.environ.pop("FASTEMBED_CACHE_PATH", None)
        else:
            os.environ["FASTEMBED_CACHE_PATH"] = original_cache


if __name__ == "__main__":
    main()
