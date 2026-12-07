import hashlib
import json
import logging
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeObjectStore
from kanggraph_rag import service
from kanggraph_rag.config import Config, PathsConfig, WorkerConfig
from kanggraph_rag.indexing.store import save_index
from kanggraph_rag.types import AskResult, BBox, Chunk, DocIndex

TOKEN = "test-only-worker-token"


def _pdf_bytes() -> bytes:
    buffer = BytesIO()
    document = canvas.Canvas(buffer, pagesize=letter)
    document.drawString(72, 720, "Private worker synthetic source")
    document.save()
    return buffer.getvalue()


def _prefix(content: bytes, config: Config) -> str:
    sha256 = hashlib.sha256(content).hexdigest()
    fingerprint = service.config_fingerprint(config)
    return f"rag/{uuid.uuid4()}/{sha256}/{fingerprint}/{uuid.uuid4()}"


def test_private_worker_streams_index_and_serves_cited_crop_and_answer(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(cache_dir=str(tmp_path / "cache"), runs_dir=str(tmp_path / "runs")),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10, heartbeat_interval_s=0.05),
    )
    source = _pdf_bytes()
    object_prefix = _prefix(source, config)
    store = FakeObjectStore()
    store.put(f"{object_prefix}/source.pdf", source, content_type="application/pdf")
    chunk_id = f"{hashlib.sha256(source).hexdigest()[:12]}-p1-0"

    def fake_index_pdf(pdf_path, scoped_config, *, tracker, progress):
        progress("parse", 1, 1)
        chunk = Chunk(chunk_id, chunk_id[:12], 1, "text", "test", BBox(72, 72, 200, 150))
        index = DocIndex(chunk_id[:12], Path(pdf_path).name, 1, [chunk], np.zeros((1, 2)), "fake")
        save_index(Path(scoped_config.paths.cache_dir) / "synthetic-index", index)
        progress("embed", None, 1)
        return index

    def fake_ask(index, question, *, config, tracker):
        chunk = index.chunks[0]
        return AskResult(
            question=question,
            answer="Synthetic answer",
            cited_chunk_ids=[chunk.id],
            cited_pages=[chunk.page],
            retrieved=[],
            retrieved_pages=[],
            model_id="fake/model",
            run_log_path=str(tracker.path),
        )

    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    monkeypatch.setattr(service, "index_pdf", fake_index_pdf)
    monkeypatch.setattr(service, "ask", fake_ask)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    service.app.dependency_overrides[service.get_object_store] = lambda: store
    try:
        with TestClient(service.app) as client:
            response = client.post(
                "/v1/index",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json={"object_prefix": object_prefix, "max_pages": 10},
            )
            events = [json.loads(line) for line in response.text.splitlines()]
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("application/x-ndjson")
            assert events[-1] == {
                "status": "ready",
                "stage": "ready",
                "page": 1,
                "total_pages": 1,
                "error": None,
            }
            assert events[0]["status"] == "indexing"

            answer = client.post(
                "/v1/ask",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json={"object_prefix": object_prefix, "question": "What is in the source?"},
            )
            assert answer.json() == {
                "answer": "Synthetic answer",
                "citations": [{"chunk_id": chunk_id, "page": 1}],
            }

            crop = client.post(
                "/v1/crop",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json={"object_prefix": object_prefix, "chunk_id": chunk_id},
            )
            assert crop.status_code == 200
            assert crop.headers["content-type"] == "image/png"
            assert crop.headers["cache-control"] == "private, no-store"
            assert crop.content.startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        service.app.dependency_overrides.clear()


def test_worker_auth_health_and_openapi_are_private(monkeypatch, tmp_path):
    config = Config(paths=PathsConfig(cache_dir=str(tmp_path / "cache")))
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    try:
        with TestClient(service.app) as client:
            assert client.get("/healthz").json() == {"ok": True}
            assert client.get("/v1/config").status_code == 401
            assert client.get("/docs").status_code == 401
            schema = client.get(
                "/openapi.json", headers={"Authorization": f"Bearer {TOKEN}"}
            ).json()
            index = schema["paths"]["/v1/index"]["post"]
            assert index["security"] == [{"BearerAuth": []}]
            assert set(index["responses"]["200"]["content"]) == {"application/x-ndjson"}
            config_response = client.get("/v1/config", headers={"Authorization": f"Bearer {TOKEN}"})
            assert config_response.status_code == 200
    finally:
        service.app.dependency_overrides.clear()


def test_worker_index_failure_logs_only_stage_and_exception_class(monkeypatch, tmp_path, caplog):
    config = Config(
        paths=PathsConfig(cache_dir=str(tmp_path / "cache"), runs_dir=str(tmp_path / "runs")),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10, heartbeat_interval_s=0.05),
    )
    source = _pdf_bytes()
    object_prefix = _prefix(source, config)
    store = FakeObjectStore()
    store.put(f"{object_prefix}/source.pdf", source, content_type="application/pdf")

    def fail_index(pdf_path, scoped_config, *, tracker, progress):
        raise RuntimeError("raw provider error with source text and secret sentinel")

    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    monkeypatch.setattr(service, "index_pdf", fail_index)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    service.app.dependency_overrides[service.get_object_store] = lambda: store
    caplog.set_level(logging.ERROR, logger="kanggraph_rag.service")
    try:
        with TestClient(service.app) as client:
            response = client.post(
                "/v1/index",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json={"object_prefix": object_prefix, "max_pages": 10},
            )
        event = json.loads(response.text.splitlines()[-1])
    finally:
        service.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert event["status"] == "failed"
    assert event["error"] == "PDF indexing failed. Retry later."
    assert "stage=parse" in caplog.text
    assert "exception_class=RuntimeError" in caplog.text
    assert "raw provider error" not in caplog.text
    assert "source text" not in caplog.text
    assert "secret sentinel" not in caplog.text
    assert TOKEN not in caplog.text
    assert object_prefix not in caplog.text


def test_index_rejects_stale_fingerprint_and_oversized_pdf(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(cache_dir=str(tmp_path / "cache")),
        worker=WorkerConfig(max_pdf_bytes=1, max_pages=2),
    )
    source = _pdf_bytes()
    object_prefix = _prefix(source, config)
    store = FakeObjectStore()
    store.put(f"{object_prefix}/source.pdf", source, content_type="application/pdf")
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    service.app.dependency_overrides[service.get_object_store] = lambda: store
    try:
        with TestClient(service.app) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            oversized = client.post(
                "/v1/index", headers=auth, json={"object_prefix": object_prefix, "max_pages": 2}
            )
            assert oversized.status_code == 413
            stale = object_prefix.replace(service.config_fingerprint(config), "0" * 64)
            stale_response = client.post(
                "/v1/index", headers=auth, json={"object_prefix": stale, "max_pages": 2}
            )
            assert stale_response.status_code == 409
    finally:
        service.app.dependency_overrides.clear()
