import json

import httpx
import pytest

from kanggraph_rag.eval.backend_smoke import backend_smoke
from kanggraph_rag.eval.pipelines.backend import BackendPipeline
from kanggraph_rag.eval.schemas import PipelineRequest

IDENTITY = "12345678-1234-4234-8234-123456789012"


class Server:
    def __init__(self):
        self.calls = []
        self.answer_status = 200
        self.timeout = False
        self.enabled = True
        self.max_pages = 10
        self.max_bytes = 5 * 1024 * 1024
        self.citation_page = 2
        self.http_status = 200

    def __call__(self, request):
        self.calls.append(request)
        assert request.headers["cookie"] == "kg_session=secret-session"
        path = request.url.path
        if path.endswith("auth/session"):
            return httpx.Response(self.http_status, json={"user": {"id": "user-1"}})
        if path.endswith("documents/config"):
            return httpx.Response(
                200,
                json={
                    "enabled": self.enabled,
                    "maxUploadBytes": self.max_bytes,
                    "maxPages": self.max_pages,
                },
            )
        if request.method == "POST" and path.endswith("documents"):
            assert b'name="acceptProcessing"\r\n\r\ntrue' in request.content
            assert b"%PDF-" in request.content
            assert "idempotency-key" not in request.headers
            return httpx.Response(201, json={"id": IDENTITY, "name": "document.pdf"})
        if path.endswith("chats"):
            return httpx.Response(201, json={"chat": {"id": IDENTITY, "modelId": "catalog-model"}})
        assert path == f"/api/v1/chats/{IDENTITY}/stream"
        payload = json.loads(request.content)
        assert set(payload) == {"messages", "modelId", "ragDocumentId", "acceptProcessing"}
        assert payload["ragDocumentId"] == IDENTITY and payload["acceptProcessing"] is True
        assert payload["modelId"] == "catalog-model"
        assert payload["messages"][0]["role"] == "user"
        assert set(payload["messages"][0]["parts"][0]) == {"type", "text"}
        if self.timeout:
            raise httpx.ReadTimeout("secret provider body should not leak")
        return httpx.Response(
            self.answer_status,
            headers={"content-type": "text/event-stream"},
            content=stream_bytes(self.citation_page),
        )


def stream_events(page=2):
    return [
        {"type": "start"},
        {
            "type": "source-url",
            "sourceId": f"{IDENTITY}:page:{page}",
            "url": f"/api/v1/files/{IDENTITY}#page={page}",
        },
        {"type": "text-start", "id": "rag-answer"},
        {"type": "text-delta", "id": "rag-answer", "delta": "Answer on page 2."},
        {"type": "text-end", "id": "rag-answer"},
        {"type": "finish", "finishReason": "stop"},
    ]


def encode_events(events, done=True):
    return (
        "".join("data: " + json.dumps(e, ensure_ascii=False) + "\n\n" for e in events)
        + ("data: [DONE]\n\n" if done else "")
    ).encode()


def stream_bytes(page=2):
    return encode_events(stream_events(page))


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("KG_EVAL_BACKEND_URL", "http://localhost:3001")
    monkeypatch.setenv("KG_EVAL_BACKEND_SESSION", "secret-session")
    return Server()


def adapter(server, workspace, **options):
    return BackendPipeline(
        {"accept_processing": True, **options},
        workspace,
        client=httpx.Client(transport=httpx.MockTransport(server)),
    )


def test_upload_chat_stream_maps_citations_without_fabricating_usage(server, workspace, dataset):
    pipeline = adapter(server, workspace)
    try:
        assert pipeline.prepare(dataset.documents) == []
        result = pipeline.answer(
            PipelineRequest(
                sample_id="example", question="What happened?", documents=dataset.documents
            )
        )
        assert result.response_text == "Answer on page 2."
        assert result.citations[0].document_id == dataset.documents[0].document_id
        assert result.citations[0].page_number == 2
        assert result.retrieved_pages is None
        assert result.usage == []
        assert result.timings_ms["index_and_answer_request"] >= 0
        assert [r.method for r in server.calls] == ["GET", "GET", "POST", "POST", "POST"]
    finally:
        pipeline.client.close()


@pytest.mark.parametrize("failure", ["consent", "disabled", "pages", "bytes", "auth"])
def test_preflight_failures_never_upload(server, workspace, dataset, failure):
    if failure == "disabled":
        server.enabled = False
    if failure == "pages":
        server.max_pages = 1
    if failure == "bytes":
        server.max_bytes = 1
    if failure == "auth":
        server.http_status = 401
    pipeline = adapter(server, workspace, accept_processing=failure != "consent")
    with pipeline.client:
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.prepare(dataset.documents)
    assert all(r.method == "GET" for r in server.calls)


@pytest.mark.parametrize("failure", ["failed", "timeout", "bad_citation"])
def test_indexing_and_citation_failures_are_not_answers(server, workspace, dataset, failure):
    pipeline = adapter(server, workspace)
    if failure == "failed":
        server.answer_status = 503
    if failure == "timeout":
        server.timeout = True
    if failure == "bad_citation":
        server.citation_page = 999
    with pipeline.client:
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.prepare(dataset.documents)
            pipeline.answer(
                PipelineRequest(sample_id="example", question="What?", documents=dataset.documents)
            )


def test_smoke_logs_once_without_gold_or_session_and_refuses_reused_run(
    server, workspace, config, monkeypatch
):
    import kanggraph_rag.eval.backend_smoke as smoke_module

    config.pipeline = None
    client = httpx.Client(transport=httpx.MockTransport(server))
    monkeypatch.setattr(
        smoke_module,
        "BackendPipeline",
        lambda options, root, **kw: BackendPipeline(options, root, client=client, **kw),
    )
    with client:
        path, result = backend_smoke(config, workspace, "demo-0", "backend-test", True)
        assert result["status"] == "complete"
        assert result["backend_chat_ids"] == {"demo-0": IDENTITY}
        assert "no ranked retrieved pages" in result["metric_availability"]["recall_at_k"]
        assert result["accuracy"] is None and result["cost_usd"] is None
        journal = (path / "tracker.jsonl").read_text()
        assert "secret-session" not in journal
        assert "reference_answer" not in journal
        assert (
            sum(
                json.loads(line)["event"] == "backend_smoke_result" for line in journal.splitlines()
            )
            == 1
        )
        calls = len(server.calls)
        with pytest.raises(ValueError, match="already exists"):
            backend_smoke(config, workspace, "demo-0", "backend-test", True)
        assert len(server.calls) == calls


def test_remote_plain_http_and_missing_consent_are_rejected(server, workspace, config, monkeypatch):
    monkeypatch.setenv("KG_EVAL_BACKEND_URL", "http://example.com")
    with pytest.raises(ValueError, match="HTTPS"):
        adapter(server, workspace)
    with pytest.raises(ValueError, match="consent|accept-processing"):
        backend_smoke(config, workspace, "demo-0", "no-consent", False)
    assert server.calls == []
