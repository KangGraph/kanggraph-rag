import base64
import hashlib
import json
import secrets
from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import cast

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from kanggraph_rag import service
from kanggraph_rag.config import Config, ParserConfig, PathsConfig, WorkerConfig
from kanggraph_rag.graph.extract import DocumentExtraction
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.types import DocumentInventory, InventoryPage
from kanggraph_rag.worker_retrieval import WorkerAnswer, WorkerCitation
from kanggraph_rag.worker_storage import WorkerChunk, WorkerDocument

TOKEN = secrets.token_urlsafe(24)
OWNER = "owner-test"


def _pdf_bytes(pages: int = 1, padding: int = 0) -> bytes:
    buffer = BytesIO()
    document = canvas.Canvas(buffer, pagesize=letter)
    for page in range(pages):
        document.drawString(72, 720, f"Synthetic page {page + 1}")
        if page < pages - 1:
            document.showPage()
    document.save()
    return buffer.getvalue() + b" " * padding


def _inventory(
    source: bytes, owner: str = OWNER, parser_identity: str = "hosted-parser-test"
) -> DocumentInventory:
    del owner
    digest = hashlib.sha256(source).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic.pdf",
        num_pages=1,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[InventoryPage(page_number=1, markdown="Synthetic grounded evidence.")],
    )


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


class MemoryWorkerStore:
    def __init__(self):
        self.documents = {}
        self.inventories = {}
        self.graphs = {}
        self.save_calls = 0
        self.graph_loads = 0
        self.loaded_owners = []

    def load_inventory(self, owner_id, sha256, parser_identity):
        return self.inventories.get((owner_id, sha256, parser_identity))

    def save_inventory(self, owner_id, sha256, parser_identity, inventory, images):
        self.inventories[(owner_id, sha256, parser_identity)] = inventory
        return inventory

    def load_document(self, owner_id, document_id, parser_identity=None):
        self.loaded_owners.append(owner_id)
        document = self.documents.get((owner_id, document_id))
        if document is not None and parser_identity is not None:
            if document.inventory.parser_identity != parser_identity:
                return None
        return document

    def save_document(self, owner_id, document_id, source, inventory, chunks):
        assert hashlib.sha256(source).hexdigest() == document_id
        self.save_calls += 1
        document = WorkerDocument(
            owner_id=owner_id,
            document_id=document_id,
            num_pages=inventory.num_pages,
            chunks=tuple(chunks),
            expires_at=inventory.expires_at,
            inventory=inventory,
        )
        self.documents[(owner_id, document_id)] = document
        return document

    def load_graph(self, owner_id, document_id):
        self.graph_loads += 1
        return self.graphs.get((owner_id, document_id))

    def save_graph(self, owner_id, document_id, turtle_text):
        from pyoxigraph import RdfFormat, Store, parse

        graph = Store()
        for quad in parse(input=turtle_text.encode("utf-8"), format=RdfFormat.TURTLE):
            graph.add(quad)
        self.graphs[(owner_id, document_id)] = graph


class GroundedStrategy:
    def __init__(self):
        self.calls = []

    def answer(self, question, documents):
        self.calls.append((question, documents))
        citations = [
            WorkerCitation(
                document_id=document.document_id,
                page=document.chunks[0].page,
                chunk_id=document.chunks[0].id,
            )
            for document in documents
        ]
        return WorkerAnswer("Evidence-backed synthetic answer.", citations)


@pytest.fixture
def worker_context(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        parser=ParserConfig(provider="llamaparse"),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    store = MemoryWorkerStore()
    monkeypatch.setattr(service, "_worker_store", lambda _config: store)
    try:
        yield config, store
    finally:
        service.app.dependency_overrides.clear()


def _seed_document(store, source: bytes, owner: str = OWNER) -> str:
    inventory = _inventory(source)
    digest = inventory.sha256
    chunks = [
        WorkerChunk(
            id=f"{digest[:12]}-p1-0",
            page=1,
            kind="text",
            text="Synthetic grounded evidence.",
        )
    ]
    store.save_document(owner, digest, source, inventory, chunks)
    return digest


def test_health_auth_openapi_and_legacy_routes_are_preserved(worker_context):
    config, _store = worker_context
    with TestClient(service.app) as client:
        assert client.get("/healthz").json() == {"ok": True}
        assert client.post("/v1/index").status_code == 401
        assert client.post("/v1/ask").status_code == 401
        assert client.get("/openapi.json").status_code == 401
        assert client.get("/v1/config", headers=_auth()).json() == {
            "fingerprint": service.config_fingerprint(config)
        }
        schema = client.get("/openapi.json", headers=_auth()).json()
        assert set(schema["paths"]) == {
            "/healthz",
            "/v1/config",
            "/v1/answer",
            "/v1/index",
            "/v1/ask",
        }
        for path in ("/v1/index", "/v1/ask"):
            assert schema["paths"][path]["post"]["security"] == [{"BearerAuth": []}]
        ask_schema = schema["paths"]["/v1/ask"]["post"]["responses"]["200"]
        assert "application/x-ndjson" in ask_schema["content"]
        assert (
            "anyOf" in ask_schema["content"]["application/x-ndjson"]["schema"]
            or "oneOf" in ask_schema["content"]["application/x-ndjson"]["schema"]
        )


def test_index_checks_digest_before_provider_then_reuses_artifacts(worker_context, monkeypatch):
    _config, store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    process_calls = []

    def process(path, owner_id, config, *, tracker, store):
        process_calls.append((path, owner_id))
        inventory = _inventory(path.read_bytes(), owner_id, _inventory_parser_identity(config))
        store.save_inventory(owner_id, digest, inventory.parser_identity, inventory, {})
        return inventory

    monkeypatch.setattr(service, "process_document", process)
    extractions = []

    def extract(inventory, images, config, tracker):
        del images, config, tracker
        extractions.append(inventory.doc_id)
        return DocumentExtraction(doc_id=inventory.doc_id)

    monkeypatch.setattr(service, "extract_semantics", extract)
    payload = {
        "owner_id": OWNER,
        "document_id": digest,
        "strategy": "kg",
        "pdf_base64": base64.b64encode(source).decode(),
    }
    with TestClient(service.app) as client:
        mismatch = client.post(
            "/v1/index", headers=_auth(), json={**payload, "document_id": "0" * 64}
        )
        assert mismatch.status_code == 422
        assert mismatch.json()["error"]["code"] == "document_id_mismatch"
        assert process_calls == []

        first = client.post("/v1/index", headers=_auth(), json=payload)
        second = client.post("/v1/index", headers=_auth(), json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json() == {
        "strategy": "kg",
        "owner_id": OWNER,
        "document_id": digest,
        "pages": 1,
        "indexed": True,
        "cached": False,
    }
    assert second.json()["cached"] is True
    assert len(process_calls) == store.save_calls == 1
    # The kg index wrote the graph, and the second request found it instead of extracting again.
    assert extractions == [digest[:12]]
    assert (OWNER, digest) in store.graphs


def test_private_index_rejects_local_parser_configuration(worker_context, monkeypatch):
    config, _store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    process_calls = []
    monkeypatch.setattr(
        service, "process_document", lambda *args, **kwargs: process_calls.append(args)
    )
    service.app.dependency_overrides[service.get_runtime] = lambda: Config(
        paths=config.paths,
        parser=ParserConfig(provider="docling"),
        worker=config.worker,
    )
    with TestClient(service.app) as client:
        response = client.post(
            "/v1/index",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_id": digest,
                "strategy": "kg",
                "pdf_base64": base64.b64encode(source).decode(),
            },
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "hosted_parser_required"
    assert process_calls == []


def test_ask_streams_typed_grounded_citations_for_multiple_documents(worker_context, monkeypatch):
    _config, store = worker_context
    first = _seed_document(store, _pdf_bytes())
    second = _seed_document(store, _pdf_bytes(pages=1, padding=7))
    strategy = GroundedStrategy()
    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", lambda store, config, tracker: strategy)
    monkeypatch.setattr(
        service,
        "process_document",
        lambda *args, **kwargs: pytest.fail("asking must not parse the PDF"),
    )
    payload = {
        "owner_id": OWNER,
        "document_ids": [first, second],
        "strategy": "kg",
        "question": "What does the source say?",
    }

    with TestClient(service.app) as client:
        responses = [client.post("/v1/ask", headers=_auth(), json=payload) for _ in range(2)]

    assert all(response.status_code == 200 for response in responses)
    assert all(
        response.headers["content-type"].startswith("application/x-ndjson")
        for response in responses
    )
    events = [json.loads(response.text) for response in responses]
    assert all(event["type"] == "answer" for event in events)
    assert all(event["data"]["strategy"] == "kg" for event in events)
    assert all(event["data"]["document_ids"] == [first, second] for event in events)
    assert [item["document_id"] for item in events[0]["data"]["citations"]] == [first, second]
    assert [item["page"] for item in events[0]["data"]["citations"]] == [1, 1]
    assert store.graph_loads == 4
    assert len(strategy.calls) == 2


def test_default_kg_strategy_fails_closed_and_unsupported_strategies_are_refused(worker_context):
    _config, store = worker_context
    digest = _seed_document(store, _pdf_bytes())
    payload = {
        "owner_id": OWNER,
        "document_ids": [digest],
        "strategy": "kg",
        "question": "Unanswerable question?",
    }
    with TestClient(service.app) as client:
        # A document without a stored graph is an error, never a quiet vector lookup.
        response = client.post("/v1/ask", headers=_auth(), json=payload)
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "artifact_invalid"
        for strategy, status, code in (
            ("vector", 503, "hosted_embedding_required"),
            ("hybrid", 501, "strategy_unavailable"),
            ("other", 422, "unsupported_strategy"),
        ):
            rejected = client.post(
                "/v1/ask", headers=_auth(), json={**payload, "strategy": strategy}
            )
            assert rejected.status_code == status
            assert rejected.json()["error"]["code"] == code


def test_invalid_strategy_citations_return_structured_error(worker_context, monkeypatch):
    _config, store = worker_context
    digest = _seed_document(store, _pdf_bytes())

    class InvalidStrategy:
        def answer(self, question, documents):
            del question, documents
            return WorkerAnswer("Unsupported answer", cast(list[WorkerCitation], [object()]))

    class InvalidStrategyFactory:
        def __call__(self, store, config, tracker):
            del store, config, tracker
            return InvalidStrategy()

    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", InvalidStrategyFactory())
    with TestClient(service.app) as client:
        response = client.post(
            "/v1/ask",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_ids": [digest],
                "strategy": "kg",
                "question": "Question?",
            },
        )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "invalid_strategy_result"


def test_invalid_keys_cross_owner_missing_docs_and_empty_lists(worker_context):
    _config, store = worker_context
    digest = _seed_document(store, _pdf_bytes(), owner="owner-one")
    with TestClient(service.app) as client:
        malformed = client.post(
            "/v1/ask",
            headers=_auth(),
            json={
                "owner_id": "../owner-one",
                "document_ids": [digest],
                "strategy": "kg",
                "question": "q",
            },
        )
        empty = client.post(
            "/v1/ask",
            headers=_auth(),
            json={"owner_id": "owner-one", "document_ids": [], "strategy": "kg", "question": "q"},
        )
        bad_digest = client.post(
            "/v1/ask",
            headers=_auth(),
            json={
                "owner_id": "owner-one",
                "document_ids": ["../other"],
                "strategy": "kg",
                "question": "q",
            },
        )
        cross_owner = client.post(
            "/v1/ask",
            headers=_auth(),
            json={"owner_id": OWNER, "document_ids": [digest], "strategy": "kg", "question": "q"},
        )

    assert malformed.status_code == empty.status_code == bad_digest.status_code == 422
    assert all(
        response.json()["error"]["code"] == "invalid_request"
        for response in (malformed, empty, bad_digest)
    )
    assert cross_owner.status_code == 404
    assert cross_owner.json()["error"]["code"] == "document_not_found"
    assert store.loaded_owners[-1] == OWNER


def test_bad_payload_oversize_actual_pages_and_shared_concurrency_gate(worker_context, monkeypatch):
    config, _store = worker_context
    process_calls = []
    monkeypatch.setattr(
        service, "process_document", lambda *args, **kwargs: process_calls.append(args)
    )
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    payload = {
        "owner_id": OWNER,
        "document_id": digest,
        "strategy": "kg",
        "pdf_base64": base64.b64encode(source).decode(),
    }
    oversized = b"%PDF-" + b"x" * config.worker.max_pdf_bytes
    oversized_payload = {
        **payload,
        "document_id": hashlib.sha256(oversized).hexdigest(),
        "pdf_base64": base64.b64encode(oversized).decode(),
    }
    too_many_pages = _pdf_bytes(pages=11)
    too_many_payload = {
        **payload,
        "document_id": hashlib.sha256(too_many_pages).hexdigest(),
        "pdf_base64": base64.b64encode(too_many_pages).decode(),
    }
    with TestClient(service.app) as client:
        malformed = client.post("/v1/index", headers=_auth(), json={**payload, "pdf_base64": "%%%"})
        too_large = client.post("/v1/index", headers=_auth(), json=oversized_payload)
        page_limit = client.post("/v1/index", headers=_auth(), json=too_many_payload)
        service._INDEX_GATE.acquire()
        try:
            busy = client.post("/v1/index", headers=_auth(), json=payload)
        finally:
            service._INDEX_GATE.release()

    assert malformed.status_code == 422
    assert malformed.json()["error"]["code"] == "invalid_pdf_base64"
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "pdf_too_large"
    assert page_limit.status_code == 413
    assert page_limit.json()["error"]["code"] == "too_many_pages"
    assert busy.status_code == 429
    assert busy.json()["error"]["code"] == "worker_busy"
    assert process_calls == []


def test_auth_errors_and_logs_never_echo_credentials_or_question(worker_context, caplog):
    token = secrets.token_urlsafe(24)
    with TestClient(service.app) as client:
        response = client.post(
            "/v1/ask",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "owner_id": OWNER,
                "document_ids": ["a" * 64],
                "strategy": "kg",
                "question": "private question",
            },
        )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert token not in response.text
    assert TOKEN not in caplog.text
    assert "private question" not in caplog.text
