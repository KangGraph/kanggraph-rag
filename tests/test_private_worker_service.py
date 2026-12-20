import base64
import hashlib
import json
import secrets
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeEmbedder, FakeLLM
from kanggraph_rag import pipeline, service
from kanggraph_rag.answering.prompt import format_excerpt
from kanggraph_rag.config import (
    MAX_WORKER_PAGES,
    MAX_WORKER_PDF_BYTES,
    Config,
    EmbeddingConfig,
    ParserConfig,
    PathsConfig,
    RetrievalConfig,
    WorkerConfig,
)
from kanggraph_rag.graph.extract import DocumentExtraction
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.retrieval.base import PrecomputedRetriever
from kanggraph_rag.retry import RetryableError
from kanggraph_rag.types import Chunk, DocumentInventory, InventoryPage, RetrievedChunk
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
        self.vectors = {}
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

    def load_vectors(self, owner_id, document_id):
        return self.vectors.get((owner_id, document_id))

    def save_vectors(self, owner_id, document_id, artifact):
        self.vectors[(owner_id, document_id)] = artifact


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
        assert client.post("/v1/pages").status_code == 401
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
            "/v1/index/progress",
            "/v1/pages",
            "/v1/ask",
            "/v1/crop",
        }
        for path in ("/v1/index", "/v1/index/progress", "/v1/pages", "/v1/ask"):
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


def _with_context_budget(worker_context, max_chars: int):
    config, store = worker_context
    updated = replace(config, retrieval=RetrievalConfig(top_k=10, context_max_chars=max_chars))
    service.app.dependency_overrides[service.get_runtime] = lambda: updated
    return updated, store


def _seed_chunks(store, source: bytes, chunks: list[WorkerChunk]) -> str:
    inventory = _inventory(source)
    digest = inventory.sha256
    store.save_document(OWNER, digest, source, inventory, chunks)
    return digest


def _prepared_strategy_factory(retrieved, *, query_excerpt: bool = False):
    class PreparedStrategy:
        def __init__(self, config, tracker):
            self.config = config
            self.tracker = tracker

        def prepare(self, question, documents):
            del documents
            return pipeline.prepare_answer(
                None,
                question,
                config=self.config,
                tracker=self.tracker,
                retriever=PrecomputedRetriever(retrieved),
                max_context_chars=self.config.retrieval.context_max_chars,
                query_excerpt=query_excerpt,
            )

    return lambda store, config, tracker: PreparedStrategy(config, tracker)


def _stream_ask(client, digest: str, question: str):
    return client.post(
        "/v1/ask",
        headers=_auth(),
        json={
            "owner_id": OWNER,
            "document_ids": [digest],
            "strategy": "kg",
            "question": question,
            "stream": True,
        },
    )


def test_stream_valid_table_dedup_uses_canonical_sources_and_prompt(worker_context, monkeypatch):
    _config, store = _with_context_budget(worker_context, 1000)
    source = _pdf_bytes(padding=11)
    digest = hashlib.sha256(source).hexdigest()
    prefix = digest[:12]
    table_text = "| metric | value |\n| --- | --- |\n| mass | 17 |"
    text_text = f"Intro caption.\n{table_text}\nClosing note."
    chunks = [
        WorkerChunk(id=f"{prefix}-p1-0", page=1, kind="table", text=table_text),
        WorkerChunk(id=f"{prefix}-p1-1", page=1, kind="text", text=text_text),
    ]
    _seed_chunks(store, source, chunks)
    llm = FakeLLM(
        text=f"Mass is 17 kilograms [{prefix}-p1-0].",
        chunks=[f"Mass is 17 kilograms [{prefix}-p1-0]."],
    )
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    retrieved = [
        RetrievedChunk(
            Chunk(chunk.id, prefix, chunk.page, chunk.kind, chunk.text),
            1.0 / index,
            index,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]
    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", _prepared_strategy_factory(retrieved))

    with TestClient(service.app) as client:
        response = _stream_ask(client, digest, "What is the mass?")

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["type"] == "retrieval"
    assert events[0]["data"]["sources"] == [
        {"document_id": digest, "page": 1, "chunk_id": f"{prefix}-p1-0", "asset_id": None},
        {"document_id": digest, "page": 1, "chunk_id": f"{prefix}-p1-1", "asset_id": None},
    ]
    prompt = llm.stream_calls[0]["messages"][1]["content"]
    assert "Intro caption." in prompt and "Closing note." in prompt
    assert prompt.count("| mass | 17 |") == 1
    assert events[-1]["type"] == "answer"
    assert events[-1]["data"]["citations"][0]["chunk_id"] == f"{prefix}-p1-0"


def test_stream_shortened_excerpt_keeps_canonical_citation(worker_context, monkeypatch):
    _config, store = _with_context_budget(worker_context, 220)
    source = _pdf_bytes(padding=12)
    digest = hashlib.sha256(source).hexdigest()
    prefix = digest[:12]
    stored = (
        "Summary line.\n"
        + "\n".join(f"detail row {index}" for index in range(60))
        + "\nZZUNIQUEEND"
    )
    chunk = WorkerChunk(id=f"{prefix}-p1-0", page=1, kind="text", text=stored)
    _seed_chunks(store, source, [chunk])
    llm = FakeLLM(
        text=f"The summary is grounded [{chunk.id}].",
        chunks=[f"The summary is grounded [{chunk.id}]."],
    )
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    retrieved = [
        RetrievedChunk(Chunk(chunk.id, prefix, chunk.page, chunk.kind, chunk.text), 1.0, 1)
    ]
    monkeypatch.setitem(
        service._STRATEGY_FACTORIES,
        "kg",
        _prepared_strategy_factory(retrieved, query_excerpt=True),
    )

    with TestClient(service.app) as client:
        response = _stream_ask(client, digest, "What is the payload mass?")

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["type"] == "retrieval"
    assert events[0]["data"]["sources"] == [
        {"document_id": digest, "page": 1, "chunk_id": chunk.id, "asset_id": None}
    ]
    prompt = llm.stream_calls[0]["messages"][1]["content"]
    assert "Summary line." in prompt
    assert "ZZUNIQUEEND" not in prompt
    assert "…" in prompt
    assert events[-1]["type"] == "answer"
    assert events[-1]["data"]["citations"][0]["chunk_id"] == chunk.id


def test_stream_retrieval_sources_omit_budget_dropped_chunks(worker_context, monkeypatch):
    source = _pdf_bytes(padding=13)
    digest = hashlib.sha256(source).hexdigest()
    prefix = digest[:12]
    kept = WorkerChunk(id=f"{prefix}-p1-0", page=1, kind="text", text="Kept evidence.")
    dropped = WorkerChunk(id=f"{prefix}-p1-1", page=1, kind="text", text="Dropped evidence " * 30)
    kept_chunk = RetrievedChunk(Chunk(kept.id, prefix, kept.page, kept.kind, kept.text), 1.0, 1)
    dropped_chunk = RetrievedChunk(
        Chunk(dropped.id, prefix, dropped.page, dropped.kind, dropped.text), 0.9, 2
    )
    _config, store = _with_context_budget(worker_context, len(format_excerpt(kept_chunk)))
    _seed_chunks(store, source, [kept, dropped])
    llm = FakeLLM(
        text=f"Kept answer [{kept.id}].",
        chunks=[f"Kept answer [{kept.id}]."],
    )
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    monkeypatch.setitem(
        service._STRATEGY_FACTORIES,
        "kg",
        _prepared_strategy_factory([kept_chunk, dropped_chunk]),
    )

    with TestClient(service.app) as client:
        response = _stream_ask(client, digest, "What is kept?")

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["type"] == "retrieval"
    assert events[0]["data"]["sources"] == [
        {"document_id": digest, "page": 1, "chunk_id": kept.id, "asset_id": None}
    ]
    prompt = llm.stream_calls[0]["messages"][1]["content"]
    assert "Kept evidence." in prompt
    assert "Dropped evidence" not in prompt
    assert events[-1]["data"]["citations"][0]["chunk_id"] == kept.id


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("text", "Forged evidence text."),
        ("id", "forged-chunk-id"),
        ("doc_id", "00000000dead"),
        ("page", 2),
        ("kind", "table"),
    ],
)
def test_stream_rejects_forged_retrieved_source(worker_context, monkeypatch, field, value):
    _config, store = worker_context
    source = _pdf_bytes(padding=20)
    digest = _seed_document(store, source)
    prefix = digest[:12]
    valid = Chunk(f"{prefix}-p1-0", prefix, 1, "text", "Synthetic grounded evidence.")
    forged = replace(valid, **{field: value})
    llm = FakeLLM(text=f"Forged answer [{valid.id}].", chunks=[f"Forged answer [{valid.id}]."])
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    monkeypatch.setitem(
        service._STRATEGY_FACTORIES,
        "kg",
        _prepared_strategy_factory([RetrievedChunk(forged, 1.0, 1)]),
    )

    with TestClient(service.app) as client:
        response = _stream_ask(client, digest, "What does the source say?")

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "invalid_strategy_result"
    assert llm.stream_calls == []


def test_five_document_ask_limit_defaults_to_kg_and_rejects_six(worker_context, monkeypatch):
    _config, store = worker_context
    digests = [_seed_document(store, _pdf_bytes(padding=index)) for index in range(6)]
    strategy = GroundedStrategy()
    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", lambda store, config, tracker: strategy)
    payload = {
        "owner_id": OWNER,
        "document_ids": digests[:5],
        "question": "What does the source say?",
    }

    with TestClient(service.app) as client:
        accepted = client.post("/v1/ask", headers=_auth(), json=payload)
        loaded_after_five = len(store.loaded_owners)
        six = client.post("/v1/ask", headers=_auth(), json={**payload, "document_ids": digests})
        duplicate = client.post(
            "/v1/ask",
            headers=_auth(),
            json={**payload, "document_ids": [digests[0], digests[0]]},
        )

    assert accepted.status_code == 200
    event = json.loads(accepted.text)
    assert event["type"] == "answer"
    assert event["data"]["strategy"] == "kg"
    assert event["data"]["document_ids"] == digests[:5]
    assert [item["document_id"] for item in event["data"]["citations"]] == digests[:5]
    assert [item["page"] for item in event["data"]["citations"]] == [1] * 5
    assert loaded_after_five == 5
    assert six.status_code == duplicate.status_code == 422
    assert six.json()["error"]["code"] == duplicate.json()["error"]["code"] == "invalid_request"
    assert len(store.loaded_owners) == loaded_after_five
    assert len(strategy.calls) == 1


def test_single_document_default_kg_ask_remains_supported(worker_context, monkeypatch):
    _config, store = worker_context
    digest = _seed_document(store, _pdf_bytes())
    strategy = GroundedStrategy()
    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", lambda store, config, tracker: strategy)
    payload = {
        "owner_id": OWNER,
        "document_ids": [digest],
        "question": "What does the source say?",
    }

    with TestClient(service.app) as client:
        response = client.post("/v1/ask", headers=_auth(), json=payload)

    assert response.status_code == 200
    event = json.loads(response.text)
    assert event["data"]["strategy"] == "kg"
    assert event["data"]["document_ids"] == [digest]
    assert event["data"]["citations"] == [
        {"document_id": digest, "page": 1, "chunk_id": f"{digest[:12]}-p1-0", "asset_id": None}
    ]
    assert len(strategy.calls) == 1


def test_multi_document_ask_rejects_missing_or_cross_owner_documents_without_partial_answer(
    worker_context, monkeypatch
):
    _config, store = worker_context
    own = _seed_document(store, _pdf_bytes())
    other_owner = _seed_document(store, _pdf_bytes(padding=5), owner="owner-other")
    strategy = GroundedStrategy()
    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", lambda store, config, tracker: strategy)
    base = {
        "owner_id": OWNER,
        "document_ids": [own, other_owner],
        "strategy": "kg",
        "question": "What does the source say?",
    }

    with TestClient(service.app) as client:
        cross_after_ready = client.post("/v1/ask", headers=_auth(), json=base)
        cross_before_ready = client.post(
            "/v1/ask",
            headers=_auth(),
            json={**base, "document_ids": [other_owner, own]},
        )
        missing = client.post(
            "/v1/ask",
            headers=_auth(),
            json={**base, "document_ids": [own, "0" * 64]},
        )

    for response in (cross_after_ready, cross_before_ready, missing):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "document_not_found"
    assert strategy.calls == []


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


def _inventory_for_pages(source: bytes, parser_identity: str, pages: int = 2) -> DocumentInventory:
    digest = hashlib.sha256(source).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic.pdf",
        num_pages=pages,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[
            InventoryPage(page_number=number, markdown=f"Synthetic page {number} evidence.")
            for number in range(1, pages + 1)
        ],
    )


def _index_payload(source: bytes, **extra: object) -> dict:
    return {
        "owner_id": OWNER,
        "document_id": hashlib.sha256(source).hexdigest(),
        "strategy": "kg",
        "pdf_base64": base64.b64encode(source).decode(),
        **extra,
    }


def test_private_index_request_max_pages_validated_and_enforced_before_provider(
    worker_context, monkeypatch
):
    config, _store = worker_context
    source = _pdf_bytes(pages=2)
    process_calls = []

    def process(*args, **kwargs):
        process_calls.append(args)
        raise RuntimeError("provider should not be reached")

    monkeypatch.setattr(service, "process_document", process)
    with TestClient(service.app) as client:
        invalid = [
            client.post("/v1/index", headers=_auth(), json=_index_payload(source, max_pages=value))
            for value in (0, 51, True, "2", 1.5)
        ]
        limited = client.post(
            "/v1/index", headers=_auth(), json=_index_payload(source, max_pages=1)
        )
        allowed = client.post(
            "/v1/index", headers=_auth(), json=_index_payload(source, max_pages=2)
        )
        assert all(response.status_code == 422 for response in invalid)
        assert all(response.json()["error"]["code"] == "invalid_request" for response in invalid)
        assert limited.status_code == 413
        assert limited.json()["error"]["code"] == "too_many_pages"
        assert len(process_calls) == 1
        assert allowed.status_code == 502

        service.app.dependency_overrides[service.get_runtime] = lambda: Config(
            paths=config.paths,
            parser=config.parser,
            worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=1),
        )
        capped = client.post(
            "/v1/index", headers=_auth(), json=_index_payload(source, max_pages=10)
        )
        assert capped.status_code == 413
        assert capped.json()["error"]["code"] == "too_many_pages"
        assert len(process_calls) == 1


def test_private_index_conservative_five_mebibyte_cap_applies_before_decoding(
    worker_context, monkeypatch
):
    config, _store = worker_context
    service.app.dependency_overrides[service.get_runtime] = lambda: Config(
        paths=config.paths,
        parser=config.parser,
        worker=WorkerConfig(max_pdf_bytes=MAX_WORKER_PDF_BYTES + 1024, max_pages=10),
    )
    source = b"%PDF-" + b"x" * (MAX_WORKER_PDF_BYTES + 1 - len(b"%PDF-"))
    process_calls = []
    monkeypatch.setattr(
        service, "process_document", lambda *args, **kwargs: process_calls.append(args)
    )
    with TestClient(service.app) as client:
        response = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "pdf_too_large"
    assert process_calls == []


def test_private_index_progress_reports_real_active_parse_and_clears(worker_context, monkeypatch):
    _config, store = worker_context
    source = _pdf_bytes(pages=2)
    payload = _index_payload(source)
    started, release = threading.Event(), threading.Event()

    def process(path, owner_id, config, *, tracker, store):
        del tracker, store
        started.set()
        assert release.wait(5)
        return _inventory_for_pages(source, _inventory_parser_identity(config), pages=2)

    monkeypatch.setattr(service, "process_document", process)
    monkeypatch.setattr(
        service,
        "extract_semantics",
        lambda inventory, images, config, tracker: DocumentExtraction(doc_id=inventory.doc_id),
    )
    outcome = {}

    def run_index():
        with TestClient(service.app) as client:
            outcome["response"] = client.post("/v1/index", headers=_auth(), json=payload)

    thread = threading.Thread(target=run_index)
    thread.start()
    assert started.wait(5)
    with TestClient(service.app) as client:
        assert (
            client.post(
                "/v1/index/progress",
                json={"owner_id": OWNER, "document_id": payload["document_id"]},
            ).status_code
            == 401
        )
        current = client.post(
            "/v1/index/progress",
            headers=_auth(),
            json={"owner_id": OWNER, "document_id": payload["document_id"]},
        )
        assert current.status_code == 200
        assert current.json() == {
            "stage": "parse",
            "processed_pages": None,
            "total_pages": 2,
        }
        wrong_owner = client.post(
            "/v1/index/progress",
            headers=_auth(),
            json={"owner_id": "other-owner", "document_id": payload["document_id"]},
        )
        wrong_document = client.post(
            "/v1/index/progress",
            headers=_auth(),
            json={"owner_id": OWNER, "document_id": "0" * 64},
        )
        invalid = client.post(
            "/v1/index/progress", headers=_auth(), json={"owner_id": "../bad", "document_id": "x"}
        )
        assert wrong_owner.status_code == wrong_document.status_code == 404
        assert wrong_owner.json()["error"]["code"] == "index_not_active"
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "invalid_request"
    release.set()
    thread.join(5)
    assert not thread.is_alive()
    response = outcome["response"]
    assert response.status_code == 200
    assert response.json()["pages"] == 2
    assert (OWNER, payload["document_id"]) in store.documents
    with TestClient(service.app) as client:
        after = client.post(
            "/v1/index/progress",
            headers=_auth(),
            json={"owner_id": OWNER, "document_id": payload["document_id"]},
        )
    assert after.status_code == 404
    assert after.json()["error"]["code"] == "index_not_active"


def test_private_vector_index_progress_reports_embed_stage_after_parse(worker_context, monkeypatch):
    config, _store = worker_context
    source = _pdf_bytes(pages=2)
    payload = _index_payload(source, strategy="vector")
    service.app.dependency_overrides[service.get_runtime] = lambda: Config(
        paths=config.paths,
        parser=config.parser,
        worker=config.worker,
        vector_embedding=EmbeddingConfig(provider="cloudflare", model="fake-embedder"),
    )

    def process(path, owner_id, config, *, tracker, store):
        del tracker, store
        return _inventory_for_pages(source, _inventory_parser_identity(config), pages=2)

    monkeypatch.setattr(service, "process_document", process)
    started, release = threading.Event(), threading.Event()

    class BlockingEmbedder(FakeEmbedder):
        def embed(self, texts):
            started.set()
            assert release.wait(5)
            return super().embed(texts)

    monkeypatch.setattr(service, "load_embedder", lambda embedding, tracker: BlockingEmbedder())
    outcome = {}

    def run_index():
        with TestClient(service.app) as client:
            outcome["response"] = client.post("/v1/index", headers=_auth(), json=payload)

    thread = threading.Thread(target=run_index)
    thread.start()
    assert started.wait(5)
    with TestClient(service.app) as client:
        current = client.post(
            "/v1/index/progress",
            headers=_auth(),
            json={"owner_id": OWNER, "document_id": payload["document_id"]},
        )
    assert current.status_code == 200
    assert current.json() == {
        "stage": "embed",
        "processed_pages": 2,
        "total_pages": 2,
    }
    release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert outcome["response"].status_code == 200


def test_private_index_provider_quota_is_distinct_from_busy_and_tracked_safely(
    worker_context, monkeypatch, caplog
):
    config, _store = worker_context
    source = _pdf_bytes(pages=1)
    payload = _index_payload(source)

    class ProviderQuotaError(Exception):
        status_code = 429

    def process(path, owner_id, cfg, *, tracker, store):
        del path, owner_id, cfg, store
        with tracker.stage(
            "asset_inventory",
            parser_reported_cost=None,
            caption_cost_usd=None,
            caption_reported_cost=None,
        ):
            raise RuntimeError("LlamaParse could not parse this PDF") from ProviderQuotaError(
                "private provider body and secret token"
            )

    monkeypatch.setattr(service, "process_document", process)
    caplog.set_level("WARNING", logger="kanggraph_rag.service")
    with TestClient(service.app) as client:
        quota = client.post("/v1/index", headers=_auth(), json=payload)
        progress = client.post(
            "/v1/index/progress",
            headers=_auth(),
            json={"owner_id": OWNER, "document_id": payload["document_id"]},
        )
        assert service._INDEX_GATE.acquire(blocking=False)
        try:
            busy = client.post("/v1/index", headers=_auth(), json=payload)
        finally:
            service._INDEX_GATE.release()
    assert quota.status_code == 429
    assert quota.json()["error"]["code"] == "provider_quota_exceeded"
    assert "provider body" not in quota.text
    assert busy.status_code == 429
    assert busy.json()["error"]["code"] == "worker_busy"
    assert busy.json()["error"]["code"] != quota.json()["error"]["code"]
    assert progress.status_code == 404
    assert "private provider body" not in caplog.text
    assert TOKEN not in caplog.text

    logs = list(Path(config.paths.runs_dir).glob("*.jsonl"))
    assert len(logs) == 1
    assert OWNER in logs[0].name
    assert payload["document_id"][:12] in logs[0].name
    events = [json.loads(line) for line in logs[0].read_text().splitlines()]
    run_ids = {event["run_id"] for event in events}
    assert len(run_ids) == 1
    assert all(
        event["owner_id"] == OWNER and event["document_id"] == payload["document_id"]
        for event in events
    )
    stage = next(event for event in events if event.get("name") == "asset_inventory")
    assert stage["status"] == "error"
    assert stage["latency_s"] >= 0
    assert stage["meta"]["parser_reported_cost"] is None
    assert stage["meta"]["caption_cost_usd"] is None
    assert stage["meta"]["caption_reported_cost"] is None
    text = logs[0].read_text()
    assert "private provider body" not in text
    assert "secret token" not in text
    assert TOKEN not in text


def test_private_vector_index_provider_429_maps_to_quota(worker_context, monkeypatch):
    config, _store = worker_context
    source = _pdf_bytes(pages=1)
    payload = _index_payload(source, strategy="vector")
    service.app.dependency_overrides[service.get_runtime] = lambda: Config(
        paths=config.paths,
        parser=config.parser,
        worker=config.worker,
        vector_embedding=EmbeddingConfig(provider="cloudflare", model="fake-embedder"),
    )

    def process(path, owner_id, config, *, tracker, store):
        del tracker, store
        return _inventory_for_pages(source, _inventory_parser_identity(config), pages=1)

    class QuotaEmbedder:
        model_name = "fake-embedder"

        def embed(self, texts):
            del texts
            raise RetryableError(
                "Cloudflare Workers AI embedding call failed (status=429, code=none, "
                "type=provider_error, inputs=1, input_chars=16)",
                retryable=True,
                status_code=429,
            )

    monkeypatch.setattr(service, "process_document", process)
    monkeypatch.setattr(service, "load_embedder", lambda embedding, tracker: QuotaEmbedder())
    with TestClient(service.app) as client:
        response = client.post("/v1/index", headers=_auth(), json=payload)
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "provider_quota_exceeded"
    logs = list(Path(config.paths.runs_dir).glob("*.jsonl"))
    assert len(logs) == 1
    assert "Cloudflare Workers AI embedding call failed" in logs[0].read_text()


def test_private_index_tracker_keeps_missing_provider_values_null_and_correlated(
    worker_context, monkeypatch
):
    config, _store = worker_context
    source = _pdf_bytes(pages=2)
    payload = _index_payload(source)

    def process(path, owner_id, cfg, *, tracker, store):
        del path, owner_id, store
        with tracker.stage(
            "asset_inventory",
            parser_reported_cost=None,
            caption_cost_usd=None,
            caption_reported_cost=None,
        ):
            tracker.llm_call(
                purpose="asset_caption",
                model_requested="test-model",
                model_id=None,
                usage_raw=None,
                latency_s=0.01,
            )
            return _inventory_for_pages(source, _inventory_parser_identity(cfg), pages=2)

    monkeypatch.setattr(service, "process_document", process)
    monkeypatch.setattr(
        service,
        "extract_semantics",
        lambda inventory, images, config, tracker: DocumentExtraction(doc_id=inventory.doc_id),
    )
    with TestClient(service.app) as client:
        response = client.post("/v1/index", headers=_auth(), json=payload)
    assert response.status_code == 200
    logs = list(Path(config.paths.runs_dir).glob("*.jsonl"))
    assert len(logs) == 1
    events = [json.loads(line) for line in logs[0].read_text().splitlines()]
    assert len({event["run_id"] for event in events}) == 1
    assert all(
        event["owner_id"] == OWNER and event["document_id"] == payload["document_id"]
        for event in events
    )
    stage = next(event for event in events if event.get("name") == "asset_inventory")
    assert stage["latency_s"] >= 0
    assert stage["meta"]["parser_reported_cost"] is None
    assert stage["meta"]["caption_cost_usd"] is None
    assert stage["meta"]["caption_reported_cost"] is None
    call = next(event for event in events if event["type"] == "llm_call")
    assert call["latency_s"] >= 0
    for field in (
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "cost_usd",
        "reported_cost",
        "model_id",
    ):
        assert call[field] is None
    stages = [event for event in events if event["type"] == "stage"]
    assert all(event["latency_s"] >= 0 for event in stages)


def _use_default_demo_worker_limits(service_config: Config) -> Config:
    return Config(
        paths=service_config.paths,
        parser=service_config.parser,
        worker=WorkerConfig(
            max_pdf_bytes=MAX_WORKER_PDF_BYTES,
            max_pages=MAX_WORKER_PAGES,
        ),
    )


def test_private_pages_returns_only_actual_page_count_without_provider_or_storage(
    worker_context, monkeypatch
):
    config, store = worker_context
    source = _pdf_bytes(pages=2)
    forbidden_calls = []

    def forbidden(*args, **kwargs):
        forbidden_calls.append((args, kwargs))
        raise AssertionError("preflight must not touch providers, storage or indexing")

    monkeypatch.setattr(service, "process_document", forbidden)
    monkeypatch.setattr(service, "extract_semantics", forbidden)
    monkeypatch.setattr(service, "_worker_store", forbidden)
    monkeypatch.setattr(service, "_worker_tracker", forbidden)
    with TestClient(service.app) as client:
        response = client.post("/v1/pages", headers=_auth(), json=_index_payload(source))

    assert response.status_code == 200
    assert response.json() == {"pages": 2}
    assert response.headers["cache-control"] == "private, no-store"
    assert forbidden_calls == []
    assert store.save_calls == 0
    assert not list(Path(config.paths.runs_dir).glob("*.jsonl"))


def test_private_pages_enforces_requested_config_and_default_50_page_limit(
    worker_context, monkeypatch
):
    config, _store = worker_context
    service.app.dependency_overrides[service.get_runtime] = lambda: _use_default_demo_worker_limits(
        config
    )
    monkeypatch.setattr(
        service, "process_document", lambda *args, **kwargs: pytest.fail("no provider call")
    )
    with TestClient(service.app) as client:
        for pages in (10, 11, 50):
            response = client.post(
                "/v1/pages", headers=_auth(), json=_index_payload(_pdf_bytes(pages=pages))
            )
            assert response.status_code == 200
            assert response.json() == {"pages": pages}

        too_many = client.post(
            "/v1/pages", headers=_auth(), json=_index_payload(_pdf_bytes(pages=51))
        )
        limited = client.post(
            "/v1/pages",
            headers=_auth(),
            json=_index_payload(_pdf_bytes(pages=11), max_pages=10),
        )
        capped = client.post(
            "/v1/pages",
            headers=_auth(),
            json=_index_payload(_pdf_bytes(pages=11), max_pages=50),
        )
        invalid_request = client.post(
            "/v1/pages",
            headers=_auth(),
            json=_index_payload(_pdf_bytes(pages=1), max_pages=51),
        )

        service.app.dependency_overrides[service.get_runtime] = lambda: config
        lower_config_ten = client.post(
            "/v1/pages", headers=_auth(), json=_index_payload(_pdf_bytes(pages=10))
        )
        lower_config_eleven = client.post(
            "/v1/pages", headers=_auth(), json=_index_payload(_pdf_bytes(pages=11))
        )

    assert too_many.status_code == 413
    assert too_many.json()["error"]["code"] == "too_many_pages"
    assert limited.status_code == 413
    assert limited.json()["error"]["code"] == "too_many_pages"
    assert capped.status_code == 200
    assert capped.json() == {"pages": 11}
    assert invalid_request.status_code == 422
    assert invalid_request.json()["error"]["code"] == "invalid_request"
    assert lower_config_ten.status_code == 200
    assert lower_config_ten.json() == {"pages": 10}
    assert lower_config_eleven.status_code == 413
    assert lower_config_eleven.json()["error"]["code"] == "too_many_pages"


def test_private_pages_enforces_five_mebibyte_upload_cap(worker_context):
    config, _store = worker_context
    service.app.dependency_overrides[service.get_runtime] = lambda: _use_default_demo_worker_limits(
        config
    )
    source = _pdf_bytes(pages=1)
    at_limit = source + b" " * (MAX_WORKER_PDF_BYTES - len(source))
    over_limit = at_limit + b" "
    with TestClient(service.app) as client:
        accepted = client.post("/v1/pages", headers=_auth(), json=_index_payload(at_limit))
        rejected = client.post("/v1/pages", headers=_auth(), json=_index_payload(over_limit))

    assert len(at_limit) == MAX_WORKER_PDF_BYTES
    assert accepted.status_code == 200
    assert accepted.json() == {"pages": 1}
    assert rejected.status_code == 413
    assert rejected.json()["error"]["code"] == "pdf_too_large"


def test_private_pages_matches_private_pdf_errors_without_side_effects(worker_context, monkeypatch):
    _config, _store = worker_context
    source = _pdf_bytes(pages=1)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("preflight must not touch providers, storage or indexing")

    monkeypatch.setattr(service, "process_document", forbidden)
    monkeypatch.setattr(service, "_worker_store", forbidden)
    monkeypatch.setattr(service, "_worker_tracker", forbidden)
    with TestClient(service.app) as client:
        bad_base64 = client.post(
            "/v1/pages",
            headers=_auth(),
            json={**_index_payload(source), "pdf_base64": "%%%"},
        )
        mismatch = client.post(
            "/v1/pages",
            headers=_auth(),
            json={**_index_payload(source), "document_id": "0" * 64},
        )
        not_pdf = client.post("/v1/pages", headers=_auth(), json=_index_payload(b"not a pdf"))
        unreadable = client.post(
            "/v1/pages", headers=_auth(), json=_index_payload(b"%PDF-not-a-real-pdf")
        )
        unsupported = client.post(
            "/v1/pages",
            headers=_auth(),
            json={**_index_payload(source), "strategy": "other"},
        )
        hybrid = client.post(
            "/v1/pages",
            headers=_auth(),
            json={**_index_payload(source), "strategy": "hybrid"},
        )

    assert bad_base64.status_code == 422
    assert bad_base64.json()["error"]["code"] == "invalid_pdf_base64"
    assert mismatch.status_code == 422
    assert mismatch.json()["error"]["code"] == "document_id_mismatch"
    assert not_pdf.status_code == 422
    assert not_pdf.json()["error"]["code"] == "invalid_pdf"
    assert unreadable.status_code == 422
    assert unreadable.json()["error"]["code"] == "invalid_pdf"
    assert unsupported.status_code == 422
    assert unsupported.json()["error"]["code"] == "unsupported_strategy"
    assert hybrid.status_code == 501
    assert hybrid.json()["error"]["code"] == "strategy_unavailable"
    assert calls == []


def test_private_pages_preflight_runs_during_indexing_and_is_bounded(worker_context):
    _config, _store = worker_context
    payload = _index_payload(_pdf_bytes(pages=1))
    assert service._INDEX_GATE.acquire(blocking=False)
    try:
        with TestClient(service.app) as client:
            during_index = client.post("/v1/pages", headers=_auth(), json=payload)
            index_busy = client.post("/v1/index", headers=_auth(), json=payload)
    finally:
        service._INDEX_GATE.release()
    assert during_index.status_code == 200
    assert during_index.json() == {"pages": 1}
    assert index_busy.status_code == 429
    assert index_busy.json()["error"]["code"] == "worker_busy"

    assert service._PAGES_GATE.acquire(blocking=False)
    try:
        with TestClient(service.app) as client:
            concurrent = client.post("/v1/pages", headers=_auth(), json=payload)
    finally:
        service._PAGES_GATE.release()
    assert concurrent.status_code == 429
    assert concurrent.json()["error"]["code"] == "worker_busy"
