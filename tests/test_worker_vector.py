"""Configuration B through the worker boundary: index, persist, reload, retrieve, cite."""

import base64
import hashlib
import json
import secrets
from datetime import UTC, datetime, timedelta
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeEmbedder, FakeLLM, wide_vector_document
from kanggraph_rag import pipeline, service
from kanggraph_rag.config import (
    MAX_WORKER_INDEX_BYTES,
    Config,
    EmbeddingConfig,
    ParserConfig,
    PathsConfig,
    RetrievalConfig,
    WorkerConfig,
)
from kanggraph_rag.graph import question as question_module
from kanggraph_rag.graph.build import build_turtle
from kanggraph_rag.graph.extract import DocumentExtraction
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    StructuredTable,
)
from kanggraph_rag.worker_storage import (
    WorkerArtifactTooLarge,
    WorkerChunk,
    WorkerDocument,
    chunks_from_inventory,
)
from kanggraph_rag.worker_vector import (
    WorkerVectorError,
    build_vector_artifact,
    decode_vector_artifact,
)

TOKEN = secrets.token_urlsafe(24)
OWNER = "owner-vector"
CHART_BBOX = InventoryBBox(x0=36.0, y0=120.0, x1=300.0, y1=260.0)


def _pdf_bytes(label: str = "Synthetic vector") -> bytes:
    buffer = BytesIO()
    document = canvas.Canvas(buffer, pagesize=letter)
    document.drawString(72, 720, f"{label} page one")
    document.showPage()
    document.drawString(72, 720, f"{label} page two")
    document.save()
    return buffer.getvalue()


def _inventory(source: bytes, parser_identity: str) -> DocumentInventory:
    digest = hashlib.sha256(source).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic-vector.pdf",
        num_pages=2,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[
            InventoryPage(page_number=1, markdown="Quarterly overview text."),
            InventoryPage(page_number=2, markdown="Operations summary text."),
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="table",
                page_number=1,
                table=StructuredTable(rows=[["region", "sales"]], markdown="| region | sales |"),
            ),
            DocumentAsset(
                asset_id="asset-0002",
                type="chart",
                page_number=2,
                bbox=CHART_BBOX,
                caption="Revenue chart shows growth from ten to forty million.",
                object_key="parsers/synthetic/asset-0002.png",
                content_type="image/png",
            ),
            DocumentAsset(
                asset_id="asset-0003",
                type="image",
                page_number=2,
                bbox=InventoryBBox(x0=36.0, y0=300.0, x1=200.0, y1=420.0),
                caption="A photo of the factory floor.",
                object_key="parsers/synthetic/asset-0003.png",
                content_type="image/png",
            ),
            DocumentAsset(
                asset_id="asset-0004",
                type="diagram",
                page_number=1,
                bbox=InventoryBBox(x0=36.0, y0=440.0, x1=260.0, y1=560.0),
                caption="Process diagram with four stages.",
                object_key="parsers/synthetic/asset-0004.png",
                content_type="image/png",
            ),
        ],
    )


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


class MemoryWorkerStore:
    def __init__(self):
        self.documents = {}
        self.inventories = {}
        self.vectors = {}
        self.graphs = {}
        self.vector_saves = 0
        self.graph_loads = 0

    def load_inventory(self, owner_id, sha256, parser_identity):
        return self.inventories.get((owner_id, sha256, parser_identity))

    def save_inventory(self, owner_id, sha256, parser_identity, inventory, images):
        del images
        self.inventories[(owner_id, sha256, parser_identity)] = inventory
        return inventory

    def load_document(self, owner_id, document_id, parser_identity=None):
        document = self.documents.get((owner_id, document_id))
        if document is not None and parser_identity is not None:
            if document.inventory.parser_identity != parser_identity:
                return None
        return document

    def save_document(self, owner_id, document_id, source, inventory, chunks):
        assert hashlib.sha256(source).hexdigest() == document_id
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

    def load_asset(self, owner_id, document_id, object_key):
        document = self.documents.get((owner_id, document_id))
        if document is not None and any(
            asset.object_key == object_key for asset in document.inventory.assets
        ):
            return b"synthetic-image"
        raise AssertionError("test asset key was not in the stored inventory")

    def save_vectors(self, owner_id, document_id, artifact):
        self.vector_saves += 1
        self.vectors[(owner_id, document_id)] = artifact


@pytest.fixture
def worker_context(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        parser=ParserConfig(provider="llamaparse"),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10),
        embedding=EmbeddingConfig(provider="fastembed", model="legacy-local-embedder"),
        vector_embedding=EmbeddingConfig(provider="cloudflare", model="fake-embedder"),
        retrieval=RetrievalConfig(top_k=2),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    store = MemoryWorkerStore()
    monkeypatch.setattr(service, "_worker_store", lambda _config: store)
    try:
        yield config, store
    finally:
        service.app.dependency_overrides.clear()


def _route_process_document(monkeypatch, store):
    calls = []

    def process(path, owner_id, config, *, tracker, store):
        del tracker
        calls.append(owner_id)
        inventory = _inventory(path.read_bytes(), _inventory_parser_identity(config))
        store.save_inventory(owner_id, inventory.sha256, inventory.parser_identity, inventory, {})
        return inventory

    monkeypatch.setattr(service, "process_document", process)
    return calls


def _index_payload(source: bytes, owner: str = OWNER) -> dict:
    return {
        "owner_id": owner,
        "document_id": hashlib.sha256(source).hexdigest(),
        "strategy": "vector",
        "pdf_base64": base64.b64encode(source).decode(),
    }


def _ask_payload(document_id: str, owner: str = OWNER) -> dict:
    return {
        "owner_id": owner,
        "document_ids": [document_id],
        "strategy": "vector",
        "question": "Which visual shows revenue growth?",
    }


def _seed_document(store, source: bytes, owner: str = OWNER) -> WorkerDocument:
    inventory = _inventory(source, "hosted-parser-test")
    chunks = [
        WorkerChunk(
            id=f"{inventory.sha256[:12]}-p1-0",
            page=1,
            kind="text",
            text="Synthetic grounded evidence.",
        )
    ]
    return store.save_document(owner, inventory.sha256, source, inventory, chunks)


def test_vector_strategy_indexes_shared_inventory_and_cites_the_chart(worker_context, monkeypatch):
    _config, store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    _route_process_document(monkeypatch, store)

    with TestClient(service.app) as client:
        indexed = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
        assert indexed.status_code == 200
        assert indexed.json() == {
            "strategy": "vector",
            "owner_id": OWNER,
            "document_id": digest,
            "pages": 2,
            "indexed": True,
            "cached": False,
        }
        document = store.documents[(OWNER, digest)]
        chart = next(chunk for chunk in document.chunks if chunk.asset_id == "asset-0002")
        artifact = json.loads(store.vectors[(OWNER, digest)])
        assert artifact["embedding_model"] == "fake-embedder"
        assert artifact["dimension"] == embedder.dim
        assert [entry["chunk_id"] for entry in artifact["entries"]] == [
            chunk.id for chunk in document.chunks
        ]
        assert {entry["asset_id"] for entry in artifact["entries"]} == {
            None,
            "asset-0001",
            "asset-0002",
            "asset-0003",
            "asset-0004",
        }
        assert any(
            text.startswith("title: synthetic-vector.pdf | text: ") for text in embedder.texts_seen
        )
        assert any("Revenue chart shows growth" in text for text in embedder.texts_seen)
        assert any("| region | sales |" in text for text in embedder.texts_seen)

        llm = FakeLLM(text=f"The revenue chart shows growth [{chart.id}].")
        monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
        payload = _ask_payload(digest)
        responses = [client.post("/v1/ask", headers=_auth(), json=payload) for _ in range(2)]

    assert all(response.status_code == 200 for response in responses)
    assert all(
        response.headers["content-type"].startswith("application/x-ndjson")
        for response in responses
    )
    events = [json.loads(response.text) for response in responses]
    assert events[0] == events[1]
    event = events[0]
    assert event["type"] == "answer"
    assert event["data"] == {
        "strategy": "vector",
        "document_ids": [digest],
        "answer": llm.text,
        "citations": [
            {
                "document_id": digest,
                "page": 2,
                "chunk_id": chart.id,
                "asset_id": "asset-0002",
            }
        ],
    }
    assert store.graph_loads == 0
    prompt = json.dumps(llm.calls[0]["messages"])
    assert chart.id in prompt
    assert "Which visual shows revenue growth?" in prompt
    assert [text for text in embedder.texts_seen if text.startswith("task: search result | ")] == [
        "task: search result | query: Which visual shows revenue growth?"
    ] * 2
    asset = next(
        asset
        for asset in store.documents[(OWNER, digest)].inventory.assets
        if asset.asset_id == "asset-0002"
    )
    assert asset.page_number == 2
    assert asset.bbox == CHART_BBOX
    assert asset.object_key is not None
    assert "parsers/" not in responses[0].text
    assert "http" not in responses[0].text


def test_vector_ask_merges_multiple_documents_without_loading_graphs(worker_context, monkeypatch):
    _config, store = worker_context
    sources = [_pdf_bytes("First synthetic"), _pdf_bytes("Second synthetic")]
    digests = [hashlib.sha256(source).hexdigest() for source in sources]
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    _route_process_document(monkeypatch, store)

    with TestClient(service.app) as client:
        for source in sources:
            response = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
            assert response.status_code == 200
        charts = [
            next(
                chunk
                for chunk in store.documents[(OWNER, digest)].chunks
                if chunk.asset_id == "asset-0002"
            )
            for digest in digests
        ]
        llm = FakeLLM(text=f"Growth appears in [{charts[0].id}] and [{charts[1].id}].")
        monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
        response = client.post(
            "/v1/ask",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_ids": digests,
                "strategy": "vector",
                "question": "Which visual shows revenue growth?",
            },
        )

    assert response.status_code == 200
    event = json.loads(response.text)
    assert event["data"]["document_ids"] == digests
    assert [citation["document_id"] for citation in event["data"]["citations"]] == digests
    assert [citation["chunk_id"] for citation in event["data"]["citations"]] == [
        chart.id for chart in charts
    ]
    assert [citation["page"] for citation in event["data"]["citations"]] == [2, 2]
    assert store.graph_loads == 0


@pytest.mark.parametrize("strategy", ["kg", "vector"])
@pytest.mark.parametrize("stream", [False, True])
def test_multi_document_ask_fails_closed_when_one_document_lacks_its_required_index(
    worker_context, monkeypatch, strategy, stream
):
    config, store = worker_context
    embedder = FakeEmbedder()
    embedder_loads = []
    monkeypatch.setattr(
        service,
        "load_embedder",
        lambda embedding, tracker: embedder_loads.append(embedding) or embedder,
    )
    llm = FakeLLM()
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    documents = [
        _seed_document(store, _pdf_bytes("First")),
        _seed_document(store, _pdf_bytes("Second")),
    ]
    for document in documents:
        store.save_graph(OWNER, document.document_id, build_turtle(document.inventory, OWNER))
        store.save_vectors(
            OWNER,
            document.document_id,
            build_vector_artifact(document, config, embedder),
        )
    second = documents[1]
    if strategy == "kg":
        store.graphs.pop((OWNER, second.document_id))
    else:
        store.vectors.pop((OWNER, second.document_id))
    payload = {
        "owner_id": OWNER,
        "document_ids": [document.document_id for document in documents],
        "strategy": strategy,
        "question": "Which visual shows revenue growth?",
        "stream": stream,
    }

    with TestClient(service.app) as client:
        response = client.post("/v1/ask", headers=_auth(), json=payload)

    assert response.status_code == 502
    expected_code = "artifact_invalid" if strategy == "kg" else "vector_data_unavailable"
    assert response.json()["error"]["code"] == expected_code
    assert embedder_loads == []
    assert llm.calls == llm.stream_calls == []


def test_vector_ask_fails_closed_when_stored_vectors_are_missing_or_inconsistent(
    worker_context, monkeypatch
):
    _config, store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    _route_process_document(monkeypatch, store)
    llm = FakeLLM(text="This answer must never be produced.")
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)

    with TestClient(service.app) as client:
        assert (
            client.post("/v1/index", headers=_auth(), json=_index_payload(source)).status_code
            == 200
        )
        good = store.vectors[(OWNER, digest)]
        chart = next(
            chunk
            for chunk in store.documents[(OWNER, digest)].chunks
            if chunk.asset_id == "asset-0002"
        )
        llm.text = f"Revenue grows [{chart.id}]."

        def mutated(change) -> str:
            data = json.loads(good)
            change(data)
            return json.dumps(data)

        def non_finite(data) -> None:
            data["entries"][0]["vector"][0] = float("inf")

        def zero_norm(data) -> None:
            data["entries"][0]["vector"] = [0.5] * len(data["entries"][0]["vector"])

        broken = {
            "stale model": mutated(lambda data: data.update(embedding_model="other-model")),
            "stale fingerprint": mutated(lambda data: data.update(embedding_fingerprint="0" * 64)),
            "wrong dimension": mutated(lambda data: data.update(dimension=data["dimension"] + 1)),
            "missing chunk": mutated(lambda data: data["entries"].pop()),
            "wrong page": mutated(lambda data: data["entries"][0].update(page=2)),
            "wrong asset": mutated(lambda data: data["entries"][1].update(asset_id="asset-9999")),
            "non finite": mutated(non_finite),
            "not unit norm": mutated(zero_norm),
            "invalid json": "{",
            "duplicate key": good.replace(
                '{"schema_version":1', '{"schema_version":1,"schema_version":1', 1
            ),
        }
        baseline = (embedder.calls, len(llm.calls))
        for label, artifact in broken.items():
            store.vectors[(OWNER, digest)] = artifact
            response = client.post("/v1/ask", headers=_auth(), json=_ask_payload(digest))
            assert response.status_code == 502, label
            assert response.json()["error"] == {
                "code": "vector_data_unavailable",
                "message": "Stored document vectors are unavailable",
            }, label
            assert (embedder.calls, len(llm.calls)) == baseline, label
            store.vectors.pop((OWNER, digest), None)
            missing = client.post("/v1/ask", headers=_auth(), json=_ask_payload(digest))
            assert missing.json()["error"]["code"] == "vector_data_unavailable"
            assert (embedder.calls, len(llm.calls)) == baseline, label
            store.vectors[(OWNER, digest)] = good

        restored = client.post("/v1/ask", headers=_auth(), json=_ask_payload(digest))
    assert restored.status_code == 200
    assert json.loads(restored.text)["data"]["citations"][0]["chunk_id"] == chart.id
    assert len(llm.calls) == 1


def test_vector_vectors_stay_scoped_to_owner_and_document(worker_context, monkeypatch):
    _config, store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: FakeEmbedder())
    _route_process_document(monkeypatch, store)

    with TestClient(service.app) as client:
        assert (
            client.post(
                "/v1/index", headers=_auth(), json=_index_payload(source, owner="owner-one")
            ).status_code
            == 200
        )
        assert set(store.vectors) == {("owner-one", digest)}
        cross_owner = client.post("/v1/ask", headers=_auth(), json=_ask_payload(digest))
        assert cross_owner.status_code == 404
        assert cross_owner.json()["error"]["code"] == "document_not_found"
        assert (
            client.post("/v1/index", headers=_auth(), json=_index_payload(source)).status_code
            == 200
        )
    assert set(store.vectors) == {("owner-one", digest), (OWNER, digest)}
    assert store.vector_saves == 2


def test_vector_strategy_requires_hosted_embeddings_and_kg_stays_unchanged(
    worker_context, monkeypatch
):
    config, store = worker_context
    legacy = EmbeddingConfig(provider="fastembed", model="legacy-local-embedder")
    load_calls = []

    def fail_load(*args):
        load_calls.append(args)
        pytest.fail("vector must not load an embedder without hosted settings")

    monkeypatch.setattr(service, "load_embedder", fail_load)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    source = _pdf_bytes()
    document = _seed_document(store, source)
    process_calls = []
    monkeypatch.setattr(
        service, "process_document", lambda *args, **kwargs: process_calls.append(args)
    )
    runtimes = [
        # No [vector_embedding] stanza: the local default must not be used for vector.
        Config(
            paths=config.paths,
            parser=config.parser,
            worker=config.worker,
            retrieval=config.retrieval,
            embedding=legacy,
        ),
        # A wrong stanza must fail closed too, never fall back to the legacy provider.
        Config(
            paths=config.paths,
            parser=config.parser,
            worker=config.worker,
            retrieval=config.retrieval,
            embedding=legacy,
            vector_embedding=legacy,
        ),
    ]

    with TestClient(service.app) as client:
        for runtime in runtimes:
            service.app.dependency_overrides[service.get_runtime] = lambda runtime=runtime: runtime
            indexed = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
            assert indexed.status_code == 503
            assert indexed.json()["error"]["code"] == "hosted_embedding_required"
            asked = client.post("/v1/ask", headers=_auth(), json=_ask_payload(document.document_id))
            assert asked.status_code == 503
            assert asked.json()["error"]["code"] == "hosted_embedding_required"
        service.app.dependency_overrides[service.get_runtime] = lambda: runtimes[0]
        kg = client.post(
            "/v1/ask",
            headers=_auth(),
            json={**_ask_payload(document.document_id), "strategy": "kg"},
        )
    assert process_calls == []
    # kg never reaches an embedder either: it reads the graph, and there is none here.
    assert load_calls == []
    assert kg.status_code == 502
    assert kg.json()["error"]["code"] == "artifact_invalid"


def test_vector_strategy_loads_only_the_cloudflare_stanza_from_the_worker_profile(
    worker_context, monkeypatch
):
    config, store = worker_context
    legacy = EmbeddingConfig(provider="fastembed", model="legacy-local-embedder")
    hosted = EmbeddingConfig(
        provider="cloudflare",
        model="@cf/google/embeddinggemma-2",
        api_key_env="CLOUDFLARE_API_TOKEN",
    )
    runtime = Config(
        paths=config.paths,
        parser=config.parser,
        worker=config.worker,
        retrieval=config.retrieval,
        embedding=legacy,
        vector_embedding=hosted,
    )
    service.app.dependency_overrides[service.get_runtime] = lambda: runtime
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    embedder = FakeEmbedder()
    loaded = []

    def fake_load(embedding, tracker):
        del tracker
        loaded.append(embedding)
        return embedder

    monkeypatch.setattr(service, "load_embedder", fake_load)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    _route_process_document(monkeypatch, store)

    with TestClient(service.app) as client:
        indexed = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
        assert indexed.status_code == 200
        chart = next(
            chunk
            for chunk in store.documents[(OWNER, digest)].chunks
            if chunk.asset_id == "asset-0002"
        )
        llm = FakeLLM(text=f"Revenue grows [{chart.id}].")
        monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
        asked = client.post("/v1/ask", headers=_auth(), json=_ask_payload(digest))
        assert asked.status_code == 200
        kg = client.post(
            "/v1/ask", headers=_auth(), json={**_ask_payload(digest), "strategy": "kg"}
        )

    assert loaded == [hosted, hosted]
    assert legacy.provider == "fastembed"
    assert loaded[0] != legacy
    # The kg strategy reads a stored graph, and this document has none: it fails closed.
    assert kg.status_code == 502
    assert kg.json()["error"]["code"] == "artifact_invalid"


def test_vector_index_reuses_current_vectors_and_rebuilds_when_missing(worker_context, monkeypatch):
    _config, store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    _route_process_document(monkeypatch, store)

    with TestClient(service.app) as client:
        first = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
        second = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
        assert first.json()["cached"] is False
        assert second.json()["cached"] is True
        assert (store.vector_saves, embedder.calls) == (1, 1)
        store.vectors.pop((OWNER, digest))
        rebuilt = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
    assert rebuilt.json()["cached"] is False
    assert (store.vector_saves, embedder.calls) == (2, 2)
    assert (OWNER, digest) in store.vectors


def test_vector_codec_checks_identity_shape_norms_and_size(worker_context):
    config, _store = worker_context
    source = _pdf_bytes()
    inventory = _inventory(source, "hosted-parser-test")
    chunks = chunks_from_inventory(inventory)
    document = WorkerDocument(
        owner_id=OWNER,
        document_id=inventory.sha256,
        num_pages=inventory.num_pages,
        chunks=tuple(chunks),
        expires_at=inventory.expires_at,
        inventory=inventory,
    )
    embedder = FakeEmbedder()
    encoded = build_vector_artifact(document, config, embedder)
    vectors = decode_vector_artifact(encoded, document, config)
    assert vectors.shape == (len(chunks), embedder.dim)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)

    def mutated(change) -> str:
        data = json.loads(encoded)
        change(data)
        return json.dumps(data)

    def non_finite(data) -> None:
        data["entries"][0]["vector"][1] = float("nan")

    broken = {
        "owner": mutated(lambda data: data.update(owner_id="other-owner")),
        "document": mutated(lambda data: data.update(document_id="0" * 64)),
        "parser": mutated(lambda data: data.update(parser_identity="other-parser")),
        "model": mutated(lambda data: data.update(embedding_model="other-model")),
        "fingerprint": mutated(lambda data: data.update(embedding_fingerprint="1" * 64)),
        "expiry": mutated(
            lambda data: data.update(
                expires_at=(document.expires_at + timedelta(hours=1)).isoformat()
            )
        ),
        "dimension": mutated(lambda data: data.update(dimension=data["dimension"] + 1)),
        "chunk set": mutated(lambda data: data["entries"].pop()),
        "page": mutated(lambda data: data["entries"][0].update(page=9)),
        "non finite": mutated(non_finite),
        "not unit norm": mutated(
            lambda data: data["entries"][0].update(vector=[2.0] * data["dimension"])
        ),
        "duplicate key": encoded.replace(
            '{"schema_version":1', '{"schema_version":1,"schema_version":1', 1
        ),
        "oversized": " " * (MAX_WORKER_INDEX_BYTES + 1),
    }
    for label, artifact in broken.items():
        with pytest.raises(WorkerVectorError) as error:
            decode_vector_artifact(artifact, document, config)
        assert "document vectors" in str(error.value), label

    empty_inventory = DocumentInventory(
        doc_id=inventory.doc_id,
        sha256=inventory.sha256,
        filename=inventory.filename,
        num_pages=1,
        parser_identity=inventory.parser_identity,
        expires_at=inventory.expires_at,
        pages=[InventoryPage(page_number=1)],
    )
    empty = WorkerDocument(
        owner_id=OWNER,
        document_id=empty_inventory.sha256,
        num_pages=1,
        chunks=(),
        expires_at=empty_inventory.expires_at,
        inventory=empty_inventory,
    )
    empty_vectors = decode_vector_artifact(
        build_vector_artifact(empty, config, embedder), empty, config
    )
    assert empty_vectors.shape == (0, 0)


def test_vector_build_rejects_invalid_provider_vectors(worker_context):
    config, _store = worker_context
    source = _pdf_bytes()
    inventory = _inventory(source, "hosted-parser-test")
    document = WorkerDocument(
        owner_id=OWNER,
        document_id=inventory.sha256,
        num_pages=inventory.num_pages,
        chunks=tuple(chunks_from_inventory(inventory)),
        expires_at=inventory.expires_at,
        inventory=inventory,
    )

    class NonFiniteEmbedder:
        model_name = "fake-embedder"

        def embed(self, texts):
            return np.full((len(texts), 4), np.nan, dtype=np.float32)

    class ShortEmbedder:
        model_name = "fake-embedder"

        def embed(self, texts):
            return np.ones((max(len(texts) - 1, 0), 4), dtype=np.float32)

    for embedder in (NonFiniteEmbedder(), ShortEmbedder()):
        with pytest.raises(WorkerVectorError):
            build_vector_artifact(document, config, embedder)


def test_vector_artifact_size_bound_defaults_to_the_worker_cap(
    worker_context, tmp_path, monkeypatch
):
    config, store = worker_context
    document, embedder = wide_vector_document(OWNER, "hosted-parser-test")

    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        build_vector_artifact(document, config, embedder)
    larger = 8 * MAX_WORKER_INDEX_BYTES
    artifact = build_vector_artifact(document, config, embedder, larger)
    assert len(artifact.encode("utf-8")) > MAX_WORKER_INDEX_BYTES
    vectors = decode_vector_artifact(artifact, document, config, larger)
    assert vectors.shape == (len(document.chunks), embedder.dim)
    with pytest.raises(WorkerVectorError, match="document vectors"):
        decode_vector_artifact(artifact, document, config)

    # The private worker's own call site passes no bound, so it keeps failing closed.
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    with Tracker.create(tmp_path / "runs") as tracker:
        with pytest.raises(service.WorkerAPIError) as error:
            service._store_document_vectors(store, document, config, tracker)
    assert (error.value.status_code, error.value.code) == (413, "vector_too_large")
    assert store.vector_saves == 0


def test_vector_missing_cloudflare_credentials_fail_closed(worker_context, monkeypatch):
    config, store = worker_context
    runtime = Config(
        paths=config.paths,
        parser=config.parser,
        worker=config.worker,
        retrieval=config.retrieval,
        embedding=EmbeddingConfig(provider="fastembed", model="legacy-local-embedder"),
        vector_embedding=EmbeddingConfig(
            provider="cloudflare",
            model="@cf/google/embeddinggemma-2",
            api_key_env="CLOUDFLARE_API_TOKEN",
        ),
    )
    service.app.dependency_overrides[service.get_runtime] = lambda: runtime
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    _route_process_document(monkeypatch, store)
    source = _pdf_bytes()

    with TestClient(service.app) as client:
        response = client.post("/v1/index", headers=_auth(), json=_index_payload(source))

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "embedding_unavailable"
    assert store.vector_saves == 0


def test_hybrid_private_ask_seeds_graph_with_vectors_for_sync_and_stream(
    worker_context, monkeypatch
):
    _config, store = worker_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    _route_process_document(monkeypatch, store)
    monkeypatch.setattr(
        service,
        "extract_semantics",
        lambda inventory, images, config, tracker: DocumentExtraction(doc_id=inventory.doc_id),
    )
    monkeypatch.setattr(
        question_module,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("hybrid must not run KG question analysis"),
    )

    with TestClient(service.app) as client:
        kg_index = client.post(
            "/v1/index", headers=_auth(), json={**_index_payload(source), "strategy": "kg"}
        )
        vector_index = client.post("/v1/index", headers=_auth(), json=_index_payload(source))
        assert kg_index.status_code == vector_index.status_code == 200
        document = store.documents[(OWNER, digest)]
        chart = next(chunk for chunk in document.chunks if chunk.asset_id == "asset-0002")
        llm = FakeLLM(
            text=f"Revenue grows [{chart.id}].",
            chunks=[f"Revenue grows [{chart.id}]."],
        )
        monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
        payload = {
            "owner_id": OWNER,
            "document_ids": [digest],
            "strategy": "hybrid",
            "question": "Which visual shows revenue growth?",
        }
        sync = client.post("/v1/ask", headers=_auth(), json=payload)
        streamed = client.post("/v1/ask", headers=_auth(), json={**payload, "stream": True})
        hybrid_index = client.post(
            "/v1/index", headers=_auth(), json={**_index_payload(source), "strategy": "hybrid"}
        )

    assert sync.status_code == streamed.status_code == 200
    sync_event = json.loads(sync.text)
    stream_events = [json.loads(line) for line in streamed.text.splitlines()]
    assert sync_event["data"]["strategy"] == "hybrid"
    assert sync_event["data"]["citations"] == [
        {
            "document_id": digest,
            "page": chart.page,
            "chunk_id": chart.id,
            "asset_id": "asset-0002",
        }
    ]
    assert [event["type"] for event in stream_events] == ["retrieval", "delta", "answer"]
    assert any(source["chunk_id"] == chart.id for source in stream_events[0]["data"]["sources"])
    assert stream_events[-1]["data"]["strategy"] == "hybrid"
    assert stream_events[-1]["data"]["citations"][0]["asset_id"] == "asset-0002"
    assert hybrid_index.status_code == 501
    assert hybrid_index.json()["error"]["code"] == "strategy_unavailable"
    query_texts = [
        text for text in embedder.texts_seen if text.startswith("task: search result | ")
    ]
    assert query_texts == ["task: search result | query: Which visual shows revenue growth?"] * 2
    assert store.graph_loads == 2


@pytest.mark.parametrize("stream", [False, True])
def test_hybrid_validates_both_artifacts_for_every_document_before_embedding(
    worker_context, monkeypatch, stream
):
    config, store = worker_context
    embedder_loads, llm = [], FakeLLM()
    monkeypatch.setattr(
        service,
        "load_embedder",
        lambda embedding, tracker: embedder_loads.append(embedding) or FakeEmbedder(),
    )
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    monkeypatch.setattr(
        question_module,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("hybrid must not run KG question analysis"),
    )
    embedder = FakeEmbedder()
    documents = [
        _seed_document(store, _pdf_bytes("First")),
        _seed_document(store, _pdf_bytes("Second")),
    ]
    for document in documents:
        store.save_graph(
            OWNER,
            document.document_id,
            build_turtle(document.inventory, OWNER),
        )
        store.save_vectors(
            OWNER,
            document.document_id,
            build_vector_artifact(document, config, embedder),
        )
    payload = {
        "owner_id": OWNER,
        "document_ids": [document.document_id for document in documents],
        "strategy": "hybrid",
        "question": "Which visual shows revenue growth?",
        "stream": stream,
    }

    with TestClient(service.app) as client:
        second = documents[1]
        missing_graph = store.graphs.pop((OWNER, second.document_id))
        graph_error = client.post("/v1/ask", headers=_auth(), json=payload)
        store.graphs[(OWNER, second.document_id)] = missing_graph
        store.vectors.pop((OWNER, second.document_id))
        vector_error = client.post("/v1/ask", headers=_auth(), json=payload)

    assert graph_error.status_code == 502
    assert graph_error.json()["error"]["code"] == "artifact_invalid"
    assert vector_error.status_code == 502
    assert vector_error.json()["error"]["code"] == "vector_data_unavailable"
    assert embedder_loads == []
    assert llm.calls == []
