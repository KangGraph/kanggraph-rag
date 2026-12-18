import asyncio
import base64
import hashlib
import json
from io import BytesIO

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeConverter, FakeEmbedder, FakeLLM, item
from kanggraph_rag import pipeline, service
from kanggraph_rag.config import (
    Config,
    LLMConfig,
    ParserConfig,
    PathsConfig,
    WorkerConfig,
)

TOKEN = "test-only-worker-token"


def _pdf_bytes(pages: int = 1) -> bytes:
    buffer = BytesIO()
    document = canvas.Canvas(buffer, pagesize=letter)
    for page in range(pages):
        document.drawString(72, 720, f"Synthetic private worker page {page + 1}")
        if page < pages - 1:
            document.showPage()
    document.save()
    return buffer.getvalue()


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def worker_config(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    try:
        yield config
    finally:
        service.app.dependency_overrides.clear()


def test_private_worker_roundtrips_index_and_skips_document_parse_and_embedding(
    worker_config, monkeypatch, caplog
):
    source = _pdf_bytes(pages=2)
    doc_id = hashlib.sha256(source).hexdigest()[:12]
    first_chunk_id, second_chunk_id = f"{doc_id}-p1-0", f"{doc_id}-p2-0"
    first_text = "Synthetic facts about photosynthesis and light."
    second_text = "The shuttle arrives once every hour."
    converter = FakeConverter(
        [
            item("text", first_text, pages=(1,)),
            item("text", second_text, pages=(2,)),
        ],
        pages=2,
    )
    embedder = FakeEmbedder()
    llm = FakeLLM(text=f"Evidence [{first_chunk_id}] [{first_chunk_id}] [{second_chunk_id}].")
    index_calls = []

    def index_pdf_with_fake_pipeline(pdf_path, config, *, tracker):
        index_calls.append(pdf_path)
        return pipeline.index_pdf(
            pdf_path,
            config,
            tracker=tracker,
            embedder=embedder,
            converter=converter,
        )

    def ask_with_fake_provider(index, question, *, config, tracker):
        return pipeline.ask(
            index,
            question,
            config=config,
            tracker=tracker,
            embedder=embedder,
            llm=llm,
        )

    monkeypatch.setattr(service, "index_pdf", index_pdf_with_fake_pipeline)
    monkeypatch.setattr(service, "ask", ask_with_fake_provider)
    caplog.set_level("INFO", logger="kanggraph_rag.service")

    with TestClient(service.app) as client:
        first = client.post(
            "/v1/answer",
            headers=_auth(),
            json={"question": "What happens?", "pdf_base64": base64.b64encode(source).decode()},
        )
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["answer"].startswith("Evidence")
        assert first_body["citations"] == [{"page": 1}, {"page": 2}]
        assert isinstance(first_body["index"], str)

        artifact_text = first_body["index"]
        artifact = json.loads(artifact_text)
        assert artifact["version"] == 1
        assert artifact["fingerprint"] == service.config_fingerprint(worker_config)
        assert "storage_dir" not in artifact["index"]
        assert "/tmp/" not in artifact_text
        assert base64.b64encode(source).decode() not in artifact_text

        followup = client.post(
            "/v1/answer",
            headers=_auth(),
            json={"question": "How often?", "index": artifact_text},
        )
        assert followup.status_code == 200
        assert followup.json() == {
            "answer": first_body["answer"],
            "citations": [{"page": 1}, {"page": 2}],
        }

    assert len(index_calls) == 1
    assert converter.calls == 1
    assert embedder.texts_seen.count(first_text) == 1
    assert embedder.texts_seen.count(second_text) == 1
    assert embedder.calls == 3  # one document embedding plus one query embedding per answer
    assert len(llm.calls) == 2
    assert "worker answer input=pdf" in caplog.text
    assert "worker answer input=index" in caplog.text
    assert "What happens?" not in caplog.text
    assert "Synthetic private worker page" not in caplog.text
    assert TOKEN not in caplog.text


@pytest.mark.parametrize(
    "config",
    [
        Config(worker=WorkerConfig(max_pdf_bytes=5 * 1024 * 1024 + 1)),
        Config(worker=WorkerConfig(max_pages=51)),
        Config(parser=ParserConfig(timeout_s=float("inf"))),
        Config(llm=LLMConfig(timeout_s=float("inf"))),
        Config(llm=LLMConfig(max_output_tokens=2049)),
    ],
)
def test_worker_rejects_unsafe_resource_budgets(monkeypatch, config):
    monkeypatch.setattr(service, "load_config", lambda _path: config)

    with pytest.raises(HTTPException) as error:
        service.get_runtime()

    assert error.value.status_code == 503


def test_worker_auth_health_and_openapi(worker_config):
    with TestClient(service.app) as client:
        assert client.get("/healthz").json() == {"ok": True}
        assert client.get("/v1/config").status_code == 401
        assert client.get("/openapi.json").status_code == 401
        assert client.get("/docs").status_code == 404

        schema = client.get("/openapi.json", headers=_auth()).json()
        assert set(schema["paths"]) == {
            "/healthz",
            "/v1/config",
            "/v1/answer",
            "/v1/index",
            "/v1/index/progress",
            "/v1/pages",
            "/v1/ask",
            "/v1/crop",
        }
        assert schema["paths"]["/v1/answer"]["post"]["security"] == [{"BearerAuth": []}]
        assert client.get("/v1/config", headers=_auth()).json() == {
            "fingerprint": service.config_fingerprint(worker_config)
        }
        assert client.post("/v1/answer", headers=_auth(), json={"question": "q"}).status_code == 422


def test_worker_rejects_oversized_pdf_and_too_many_pages_before_provider(monkeypatch, tmp_path):
    index_calls = []
    monkeypatch.setattr(service, "index_pdf", lambda *args, **kwargs: index_calls.append(args))
    source = _pdf_bytes()
    byte_config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        worker=WorkerConfig(max_pdf_bytes=10, max_pages=10),
    )
    page_config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=1),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)

    def post(client, config, content):
        service.app.dependency_overrides[service.get_runtime] = lambda: config
        return client.post(
            "/v1/answer",
            headers=_auth(),
            json={"question": "q", "pdf_base64": base64.b64encode(content).decode()},
        )

    try:
        with TestClient(service.app) as client:
            byte_response = post(client, byte_config, source)
            page_response = post(client, page_config, _pdf_bytes(pages=2))
    finally:
        service.app.dependency_overrides.clear()

    assert byte_response.status_code == 413
    assert page_response.status_code == 413
    assert index_calls == []


def test_worker_returns_429_without_queueing_another_pdf(worker_config, monkeypatch):
    index_calls = []
    monkeypatch.setattr(service, "index_pdf", lambda *args, **kwargs: index_calls.append(args))
    service._INDEX_GATE.acquire()
    try:
        with TestClient(service.app) as client:
            response = client.post(
                "/v1/answer",
                headers=_auth(),
                json={
                    "question": "q",
                    "pdf_base64": base64.b64encode(_pdf_bytes()).decode(),
                },
            )
    finally:
        service._INDEX_GATE.release()

    assert response.status_code == 429
    assert index_calls == []


def test_worker_rejects_stale_and_invalid_index_without_answer_call(worker_config, monkeypatch):
    answer_calls = []
    monkeypatch.setattr(service, "ask", lambda *args, **kwargs: answer_calls.append(args))
    stale = json.dumps({"version": 1, "fingerprint": "0" * 64, "index": {}}, separators=(",", ":"))
    with TestClient(service.app) as client:
        stale_response = client.post(
            "/v1/answer", headers=_auth(), json={"question": "q", "index": stale}
        )
        invalid_response = client.post(
            "/v1/answer", headers=_auth(), json={"question": "q", "index": "{}"}
        )
        both_sources = client.post(
            "/v1/answer",
            headers=_auth(),
            json={"question": "q", "index": "{}", "pdf_base64": "JVBERg=="},
        )
        blank_question = client.post(
            "/v1/answer", headers=_auth(), json={"question": " ", "index": "{}"}
        )
        invalid_payload = client.post(
            "/v1/answer",
            headers=_auth(),
            json={"question": "q", "pdf_base64": {"sentinel": "private"}},
        )

    assert stale_response.status_code == 409
    assert invalid_response.status_code == 422
    assert both_sources.status_code == 422
    assert blank_question.status_code == 422
    assert invalid_payload.status_code == 422
    assert "private" not in invalid_payload.text
    assert answer_calls == []


def test_answer_body_middleware_bounds_requests_with_and_without_content_length():
    bounded = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @bounded.post("/v1/answer")
    async def read_body(request: Request):
        return {"size": len(await request.body())}

    bounded.add_middleware(service.BoundedAnswerBodyMiddleware, max_bytes=4)
    with TestClient(bounded) as client:
        assert client.post("/v1/answer", content=b"1234").json() == {"size": 4}
        assert client.post("/v1/answer", content=b"12345").status_code == 413

    async def check_streamed_body():
        sent = []
        messages = iter(
            [
                {"type": "http.request", "body": b"123", "more_body": True},
                {"type": "http.request", "body": b"45", "more_body": False},
            ]
        )

        async def receive():
            return next(messages)

        async def send(message):
            sent.append(message)

        async def inner(_scope, _receive, _send):
            raise AssertionError("oversized streamed request reached the handler")

        middleware = service.BoundedAnswerBodyMiddleware(inner, max_bytes=4)
        await middleware(
            {"type": "http", "path": "/v1/answer", "headers": []},
            receive,
            send,
        )
        return sent

    response = asyncio.run(check_streamed_body())
    assert response[0]["status"] == 413
