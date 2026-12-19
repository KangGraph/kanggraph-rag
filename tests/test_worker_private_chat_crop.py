"""KAN-19 private worker: real KG/vector retrieval, streaming, crops and index reuse."""

import base64
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pyoxigraph import RdfFormat, Store, parse
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeEmbedder, FakeLLM
from kanggraph_rag import pipeline, service
from kanggraph_rag.config import (
    Config,
    EmbeddingConfig,
    GraphConfig,
    ParserConfig,
    PathsConfig,
    RetrievalConfig,
    WorkerConfig,
)
from kanggraph_rag.graph import question as question_module
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.llm import LLMResponse, LLMStreamDelta, LLMStreamDone
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.worker_storage import (
    WorkerArtifactError,
    WorkerDocument,
    chunks_from_inventory,
)
from kanggraph_rag.worker_vector import build_vector_artifact

TOKEN = "kan19-test-token"
OWNER = "owner-kan19"
PAGE_ONE = "The launch window opens at dawn."
PAGE_TWO = "The payload mass is 17 kilograms."


def _pdf_bytes(label: str | None = None) -> bytes:
    buffer = io.BytesIO()
    document = canvas.Canvas(buffer, pagesize=letter)
    document.setFont("Helvetica", 12)
    document.drawString(72, 720, PAGE_ONE)
    if label:
        document.drawString(72, 700, label)
    document.showPage()
    document.drawString(72, 720, PAGE_TWO)
    document.showPage()
    document.save()
    return buffer.getvalue()


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def _png_bytes(color=(240, 100, 20)) -> bytes:
    image = Image.new("RGB", (16, 16), color)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _inventory(source: bytes, parser_identity: str, assets=None):
    digest = hashlib.sha256(source).hexdigest()
    from kanggraph_rag.types import (
        DocumentInventory,
        InventoryBBox,
        InventoryPage,
        InventoryTextBlock,
    )

    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic-kan19.pdf",
        num_pages=2,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[
            InventoryPage(
                page_number=1,
                width_points=612.0,
                height_points=792.0,
                markdown=PAGE_ONE,
                blocks=[
                    InventoryTextBlock(
                        kind="text",
                        text=PAGE_ONE,
                        bbox=InventoryBBox(x0=72.0, y0=50.0, x1=540.0, y1=90.0),
                    )
                ],
            ),
            InventoryPage(
                page_number=2,
                width_points=612.0,
                height_points=792.0,
                markdown=PAGE_TWO,
                blocks=[
                    InventoryTextBlock(
                        kind="text",
                        text=PAGE_TWO,
                        bbox=InventoryBBox(x0=72.0, y0=50.0, x1=540.0, y1=90.0),
                    )
                ],
            ),
        ],
        assets=list(assets or []),
    )


class MemoryWorkerStore:
    def __init__(self):
        self.documents = {}
        self.inventories = {}
        self.graphs = {}
        self.graph_turtle = {}
        self.vectors = {}
        self.sources = {}
        self.assets = {}
        self.save_document_calls = 0
        self.save_graph_calls = 0
        self.save_vector_calls = 0

    def load_inventory(self, owner_id, sha256, parser_identity):
        return self.inventories.get((owner_id, sha256, parser_identity))

    def save_inventory(self, owner_id, sha256, parser_identity, inventory, images):
        prefix = (
            f"docs/{owner_id}/{sha256}/parsers/"
            f"{hashlib.sha256(parser_identity.encode()).hexdigest()[:16]}/assets"
        )
        assets = []
        for asset in inventory.assets:
            image = images.get(asset.asset_id)
            if image is None:
                assets.append(asset)
                continue
            content, content_type = image
            digest = hashlib.sha256(content).hexdigest()
            extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(
                content_type, "img"
            )
            key = f"{prefix}/{asset.asset_id}-{digest}.{extension}"
            self.assets[(owner_id, sha256, key)] = content
            assets.append(
                asset.model_copy(
                    update={
                        "object_key": key,
                        "content_type": content_type,
                        "image_sha256": digest,
                        "image_size_bytes": len(content),
                    }
                )
            )
        stored = inventory.model_copy(update={"assets": assets})
        self.inventories[(owner_id, sha256, parser_identity)] = stored
        return stored

    def save_document(self, owner_id, document_id, source, inventory, chunks):
        self.save_document_calls += 1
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
        self.sources[(owner_id, document_id)] = bytes(source)
        return document

    def load_document(self, owner_id, document_id, parser_identity=None):
        document = self.documents.get((owner_id, document_id))
        if document is not None and parser_identity is not None:
            if document.inventory.parser_identity != parser_identity:
                return None
        return document

    def load_source(self, owner_id, document_id):
        if (owner_id, document_id) not in self.sources:
            raise WorkerArtifactError("Stored source document is missing")
        return self.sources[(owner_id, document_id)]

    def load_asset(self, owner_id, document_id, object_key):
        prefix = f"docs/{owner_id}/{document_id}/"
        if not object_key.startswith(prefix):
            raise WorkerArtifactError("Stored asset key is outside the requested document")
        if (owner_id, document_id, object_key) not in self.assets:
            raise WorkerArtifactError("Stored asset is missing")
        return self.assets[(owner_id, document_id, object_key)]

    def load_graph(self, owner_id, document_id):
        return self.graphs.get((owner_id, document_id))

    def save_graph(self, owner_id, document_id, turtle_text):
        self.save_graph_calls += 1
        graph = Store()
        for quad in parse(input=turtle_text.encode("utf-8"), format=RdfFormat.TURTLE):
            graph.add(quad)
        self.graphs[(owner_id, document_id)] = graph
        self.graph_turtle[(owner_id, document_id)] = turtle_text

    def load_vectors(self, owner_id, document_id):
        return self.vectors.get((owner_id, document_id))

    def save_vectors(self, owner_id, document_id, artifact):
        self.save_vector_calls += 1
        self.vectors[(owner_id, document_id)] = artifact


class WorkerLLM:
    """Fake provider: JSON for question analysis, streamed tokens for answer generation."""

    def __init__(self, chunks, *, analysis=None, fail_after=None, stream_hook=None):
        self.chunks = list(chunks)
        self.analysis = analysis or {"entities": [], "aliases": [], "question_type": "factual"}
        self.fail_after = fail_after
        self.stream_hook = stream_hook
        self.complete_calls = []
        self.stream_calls = []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        self.complete_calls.append({"messages": messages, "purpose": purpose, "attempt": attempt})
        if purpose == "question_analysis":
            return LLMResponse(text=json.dumps(self.analysis), model_id="fake/model")
        if purpose == "answer":
            return LLMResponse(text="".join(self.chunks), model_id="fake/model")
        raise AssertionError(f"unexpected call purpose={purpose}")

    def stream(self, messages, *, purpose, question_id=None, attempt=1):
        if self.stream_hook is not None:
            self.stream_hook()
        self.stream_calls.append(
            {"messages": messages, "purpose": purpose, "question_id": question_id}
        )
        for index, chunk in enumerate(self.chunks):
            if self.fail_after is not None and index == self.fail_after:
                raise RuntimeError("secret provider failure text")
            yield LLMStreamDelta(chunk)
        yield LLMStreamDone(
            LLMResponse(
                text="".join(self.chunks),
                model_id="fake/router-model",
                usage={"prompt_tokens": 12, "completion_tokens": 4},
            )
        )


@pytest.fixture
def context(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        parser=ParserConfig(provider="llamaparse"),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10),
        vector_embedding=EmbeddingConfig(provider="cloudflare", model="fake-embedder"),
        retrieval=RetrievalConfig(top_k=1),
        graph=GraphConfig(question_analysis="llm"),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    store = MemoryWorkerStore()
    monkeypatch.setattr(service, "_worker_store", lambda _config: store)
    try:
        yield config, store
    finally:
        service.app.dependency_overrides.clear()


def _route_parser(monkeypatch, store, *, assets=None):
    calls = []

    def process(path, owner_id, config, *, tracker, store):
        del tracker
        calls.append(owner_id)
        inventory = _inventory(path.read_bytes(), _inventory_parser_identity(config), assets=assets)
        return store.save_inventory(
            owner_id, inventory.sha256, inventory.parser_identity, inventory, {}
        )

    monkeypatch.setattr(service, "process_document", process)
    return calls


def _route_kg(monkeypatch):
    calls = []

    def extract(inventory, images, config, tracker):
        del images, config, tracker
        calls.append(inventory.doc_id)
        return DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt=PAGE_ONE,
                    entities=(ExtractedEntity(name="launch window", confidence=0.9),),
                    model_id="fake/model",
                ),
                UnitExtraction(
                    unit="page/2",
                    page=2,
                    kind="text",
                    excerpt=PAGE_TWO,
                    entities=(
                        ExtractedEntity(name="payload mass", confidence=0.9, explained=True),
                    ),
                    model_id="fake/model",
                ),
            ),
        )

    monkeypatch.setattr(service, "extract_semantics", extract)
    return calls


def _index(client, source, strategy, owner=OWNER):
    return client.post(
        "/v1/index",
        headers=_auth(),
        json={
            "owner_id": owner,
            "document_id": hashlib.sha256(source).hexdigest(),
            "strategy": strategy,
            "pdf_base64": base64.b64encode(source).decode(),
        },
    )


def _ask_payload(document_id, strategy, *, stream=False, owner=OWNER):
    return {
        "owner_id": owner,
        "document_ids": [document_id],
        "strategy": strategy,
        "question": "What is the payload mass?",
        "stream": stream,
    }


def _install_llm(monkeypatch, llm):
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)
    monkeypatch.setattr(question_module, "OpenAICompatibleClient", lambda _config, _tracker: llm)


def _lines(response):
    return [json.loads(line) for line in response.text.splitlines()]


@pytest.mark.parametrize("first,second", [("kg", "vector"), ("vector", "kg")])
def test_kg_and_vector_share_one_parse_and_preserve_each_others_artifacts(
    context, monkeypatch, first, second
):
    _config, store = context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    parser_calls = _route_parser(monkeypatch, store)
    extraction_calls = _route_kg(monkeypatch)
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)

    with TestClient(service.app) as client:
        first_response = _index(client, source, first)
        second_response = _index(client, source, second)
        graph_after_first = store.graph_turtle[(OWNER, digest)]
        vector_after_first = store.vectors[(OWNER, digest)]
        first_repeat = _index(client, source, first)
        second_repeat = _index(client, source, second)

    assert first_response.status_code == second_response.status_code == 200
    assert first_response.json()["cached"] is False
    assert second_response.json()["cached"] is False
    assert first_repeat.json()["cached"] is True
    assert second_repeat.json()["cached"] is True
    assert parser_calls == [OWNER]
    assert store.save_document_calls == 1
    assert extraction_calls == [digest[:12]]
    assert store.save_graph_calls == 1
    assert store.save_vector_calls == 1
    assert embedder.calls == 1
    assert store.graph_turtle[(OWNER, digest)] == graph_after_first
    assert store.vectors[(OWNER, digest)] == vector_after_first


@pytest.mark.parametrize("strategy", ["kg", "vector"])
def test_synthetic_pdf_graph_and_citations_match_the_actual_pdf(context, monkeypatch, strategy):
    _config, store = context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    parser_calls = _route_parser(monkeypatch, store)
    _route_kg(monkeypatch)
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    chunk_id = f"{digest[:12]}-p2-0"
    llm = WorkerLLM(
        [f"The payload mass is 17 kilograms [{chunk_id}]."],
        analysis={"entities": ["payload mass"], "aliases": [], "question_type": "numeric"},
    )
    _install_llm(monkeypatch, llm)
    pdf = pdfium.PdfDocument(source)
    page_two_text = pdf[1].get_textpage().get_text_range()
    page_one_text = pdf[0].get_textpage().get_text_range()
    pdf.close()
    assert PAGE_TWO in page_two_text and PAGE_TWO not in page_one_text

    with TestClient(service.app) as client:
        indexed = _index(client, source, strategy)
        assert indexed.status_code == 200
        response = client.post("/v1/ask", headers=_auth(), json=_ask_payload(digest, strategy))
        # A missing document and cross-owner request stay isolated on the stream path too.
        missing = client.post(
            "/v1/ask",
            headers=_auth(),
            json=_ask_payload("0" * 64, strategy, stream=True),
        )
        cross_owner = client.post(
            "/v1/ask",
            headers=_auth(),
            json=_ask_payload(digest, strategy, stream=True, owner="other-owner"),
        )

    assert response.status_code == 200
    events = _lines(response)
    assert [event["type"] for event in events] == ["answer"]
    answer = events[0]["data"]
    assert answer["answer"] == f"The payload mass is 17 kilograms [{chunk_id}]."
    assert answer["citations"] == [
        {"document_id": digest, "page": 2, "chunk_id": chunk_id, "asset_id": None}
    ]
    assert answer["document_ids"] == [digest]
    assert parser_calls == [OWNER]
    assert missing.status_code == cross_owner.status_code == 404
    assert (
        missing.json()["error"]["code"]
        == cross_owner.json()["error"]["code"]
        == "document_not_found"
    )
    if strategy == "kg":
        assert llm.complete_calls  # real graph question analysis path was exercised
    else:
        assert embedder.calls == 2  # document vectors plus one query embedding


@pytest.mark.parametrize("strategy", ["kg", "vector"])
def test_stream_true_emits_retrieval_then_provider_deltas_then_validated_answer(
    context, monkeypatch, strategy
):
    _config, store = context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    _route_parser(monkeypatch, store)
    _route_kg(monkeypatch)
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    chunk_id = f"{digest[:12]}-p2-0"
    chunks = ["The payload ", "mass is ", f"17 kilograms [{chunk_id}]."]
    encoded_events = []
    stream_started = []

    def stream_hook():
        stream_started.append(True)
        assert encoded_events == ["retrieval"]

    llm = WorkerLLM(
        chunks,
        analysis={"entities": ["payload mass"], "aliases": [], "question_type": "numeric"},
        stream_hook=stream_hook,
    )
    _install_llm(monkeypatch, llm)
    original_encode = service._encode_event

    def record(event):
        encoded_events.append(event.type)
        return original_encode(event)

    monkeypatch.setattr(service, "_encode_event", record)
    with TestClient(service.app) as client:
        assert _index(client, source, strategy).status_code == 200
        response = client.post(
            "/v1/ask", headers=_auth(), json=_ask_payload(digest, strategy, stream=True)
        )

    assert response.status_code == 200
    events = _lines(response)
    assert events[0] == {
        "type": "retrieval",
        "data": {
            "sources": [
                {
                    "document_id": digest,
                    "page": 2,
                    "chunk_id": chunk_id,
                    "asset_id": None,
                }
            ]
        },
    }
    deltas = [event["data"]["text"] for event in events if event["type"] == "delta"]
    assert deltas == chunks
    assert events[-1]["type"] == "answer"
    assert events[-1]["data"]["answer"] == "".join(chunks)
    assert events[-1]["data"]["citations"][0]["chunk_id"] == chunk_id
    assert encoded_events == ["retrieval", "delta", "delta", "delta", "answer"]
    assert stream_started
    assert len(llm.stream_calls) == 1
    assert llm.stream_calls[0]["purpose"] == "answer"


def test_stream_true_ungrounded_answer_is_a_terminal_typed_error(context, monkeypatch):
    _config, store = context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    _route_parser(monkeypatch, store)
    monkeypatch.setattr(service, "load_embedder", lambda _e, _t: FakeEmbedder())
    _install_llm(monkeypatch, WorkerLLM(["No citation here."]))
    with TestClient(service.app) as client:
        assert _index(client, source, "vector").status_code == 200
        response = client.post(
            "/v1/ask", headers=_auth(), json=_ask_payload(digest, "vector", stream=True)
        )
    events = _lines(response)
    assert response.status_code == 200
    assert events[0]["type"] == "retrieval"
    assert any(event["type"] == "delta" for event in events)
    assert events[-1] == {
        "type": "error",
        "error": {
            "code": "ungrounded_answer",
            "message": "Retrieval returned an answer without evidence",
        },
    }
    assert all(event["type"] != "answer" for event in events)


def test_stream_true_provider_failure_after_delta_is_safe_terminal_error(context, monkeypatch):
    _config, store = context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    _route_parser(monkeypatch, store)
    monkeypatch.setattr(service, "load_embedder", lambda _e, _t: FakeEmbedder())
    llm = WorkerLLM(["partial ", "more"], fail_after=1)
    _install_llm(monkeypatch, llm)
    with TestClient(service.app) as client:
        assert _index(client, source, "vector").status_code == 200
        response = client.post(
            "/v1/ask", headers=_auth(), json=_ask_payload(digest, "vector", stream=True)
        )
    events = _lines(response)
    assert events[0]["type"] == "retrieval"
    assert events[1] == {"type": "delta", "data": {"text": "partial "}}
    assert events[-1]["type"] == "error"
    assert events[-1]["error"]["code"] == "retrieval_failed"
    assert "secret provider failure text" not in response.text


def test_stream_false_keeps_the_single_legacy_answer_event(context, monkeypatch):
    _config, store = context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    _route_parser(monkeypatch, store)
    monkeypatch.setattr(service, "load_embedder", lambda _e, _t: FakeEmbedder())
    chunk_id = f"{digest[:12]}-p2-0"
    text = f"The payload mass is 17 kilograms [{chunk_id}]."
    llm = _FakeCompleteLLM([text])
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _c, _t: llm)
    with TestClient(service.app) as client:
        assert _index(client, source, "vector").status_code == 200
        explicit_false = client.post(
            "/v1/ask", headers=_auth(), json=_ask_payload(digest, "vector", stream=False)
        )
        omitted = client.post(
            "/v1/ask",
            headers=_auth(),
            json={k: v for k, v in _ask_payload(digest, "vector").items() if k != "stream"},
        )
    assert [event["type"] for event in _lines(explicit_false)] == ["answer"]
    assert _lines(explicit_false) == _lines(omitted)
    assert _lines(omitted)[0]["data"]["answer"] == text


class _FakeCompleteLLM:
    def __init__(self, chunks):
        self.text = "".join(chunks)

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        return LLMResponse(text=self.text, model_id="fake/model", usage={})


def _crop_context(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        parser=ParserConfig(provider="llamaparse"),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10),
        vector_embedding=EmbeddingConfig(provider="cloudflare", model="fake-embedder"),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    store = MemoryWorkerStore()
    monkeypatch.setattr(service, "_worker_store", lambda _config: store)
    return config, store


def _crop_document(
    store,
    *,
    asset_key_override=None,
    owner=OWNER,
    source=None,
    color=(240, 100, 20),
):
    from kanggraph_rag.types import (
        DocumentAsset,
        InventoryBBox,
        StructuredTable,
    )

    source = source or _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    parser_identity = "hosted-parser-crop"
    png = _png_bytes(color)
    png_sha = hashlib.sha256(png).hexdigest()
    key = f"docs/{owner}/{digest}/parsers/crop/assets/asset-0001-{png_sha}.png"
    inventory = _inventory(source, parser_identity)
    image_asset = DocumentAsset(
        asset_id="asset-0001",
        type="figure",
        page_number=1,
        bbox=InventoryBBox(x0=72.0, y0=200.0, x1=300.0, y1=360.0),
        caption="Synthetic figure.",
        object_key=asset_key_override or key,
        content_type="image/png",
        image_sha256=png_sha,
        image_size_bytes=len(png),
    )
    table_asset = DocumentAsset(
        asset_id="asset-0002",
        type="table",
        page_number=2,
        bbox=InventoryBBox(x0=72.0, y0=100.0, x1=300.0, y1=300.0),
        table=StructuredTable(rows=[["metric", "value"], ["mass", "17"]], markdown="| m | v |"),
    )
    stored = store.save_inventory(
        owner,
        digest,
        parser_identity,
        inventory.model_copy(update={"assets": [image_asset, table_asset]}),
        {"asset-0001": (png, "image/png")},
    )
    chunks = chunks_from_inventory(stored)
    # The saved image asset's key must match the one referenced by the stored inventory.
    stored_asset = next(asset for asset in stored.assets if asset.asset_id == "asset-0001")
    if asset_key_override is not None:
        stored_asset = stored_asset.model_copy(update={"object_key": asset_key_override})
        stored = stored.model_copy(
            update={
                "assets": [stored_asset, *[a for a in stored.assets if a.asset_id != "asset-0001"]]
            }
        )
    store.save_document(owner, digest, source, stored, chunks)
    return digest, source, stored, png


def test_crop_requires_bearer_and_returns_png_for_text_and_asset_chunks(monkeypatch, tmp_path):
    _config, store = _crop_context(monkeypatch, tmp_path)
    try:
        digest, _source, inventory, png = _crop_document(store)
        text_chunk = next(
            chunk for chunk in store.documents[(OWNER, digest)].chunks if chunk.asset_id is None
        )
        image_chunk = next(
            chunk
            for chunk in store.documents[(OWNER, digest)].chunks
            if chunk.asset_id == "asset-0001"
        )
        table_chunk = next(
            chunk
            for chunk in store.documents[(OWNER, digest)].chunks
            if chunk.asset_id == "asset-0002"
        )
        with TestClient(service.app) as client:
            assert (
                client.post(
                    "/v1/crop",
                    json={
                        "owner_id": OWNER,
                        "document_id": digest,
                        "page": 1,
                        "chunk_id": text_chunk.id,
                    },
                ).status_code
                == 401
            )
            text_crop = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 1,
                    "chunk_id": text_chunk.id,
                },
            )
            image_crop = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 1,
                    "chunk_id": image_chunk.id,
                },
            )
            table_crop = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 2,
                    "chunk_id": table_chunk.id,
                },
            )
            wrong_page = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 2,
                    "chunk_id": text_chunk.id,
                },
            )
            missing_chunk = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 1,
                    "chunk_id": "deadbeef-p1-9",
                },
            )
            cross_owner = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": "other-owner",
                    "document_id": digest,
                    "page": 1,
                    "chunk_id": text_chunk.id,
                },
            )
            monkeypatch.setattr(service, "MAX_WORKER_CROP_BYTES", 1)
            too_large = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 1,
                    "chunk_id": text_chunk.id,
                },
            )
    except Exception:
        service.app.dependency_overrides.clear()
        raise
    service.app.dependency_overrides.clear()

    for response in (text_crop, image_crop, table_crop):
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.headers["cache-control"] == "private, no-store"
        assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(response.content) <= 4 * 1024 * 1024
        with Image.open(io.BytesIO(response.content)) as image:
            assert image.format == "PNG"
    assert image_crop.content == png
    with Image.open(io.BytesIO(table_crop.content)) as image:
        assert image.size == (456, 400)
    assert wrong_page.status_code == 422
    assert wrong_page.json()["error"]["code"] == "crop_mismatch"
    assert missing_chunk.status_code == 404
    assert missing_chunk.json()["error"]["code"] == "chunk_not_found"
    assert cross_owner.status_code == 404
    assert cross_owner.json()["error"]["code"] == "document_not_found"
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "crop_too_large"


def test_crop_rejects_unscoped_stored_asset_key(monkeypatch, tmp_path):
    _config, store = _crop_context(monkeypatch, tmp_path)
    try:
        digest, _source, _inventory, _png = _crop_document(
            store, asset_key_override=f"docs/other-owner/{'0' * 64}/assets/asset-0001.png"
        )
        asset_chunk = next(
            chunk
            for chunk in store.documents[(OWNER, digest)].chunks
            if chunk.asset_id == "asset-0001"
        )
        with TestClient(service.app) as client:
            response = client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 1,
                    "chunk_id": asset_chunk.id,
                },
            )
    finally:
        service.app.dependency_overrides.clear()
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "artifact_invalid"


def test_kg_index_loads_scoped_parser_asset_crops_for_extraction(context, monkeypatch):
    _config, store = context
    from kanggraph_rag.types import DocumentAsset, InventoryBBox

    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    png = _png_bytes()
    seen_crops = []

    def process(path, owner_id, config, *, tracker, store):
        del tracker
        inventory = _inventory(path.read_bytes(), _inventory_parser_identity(config))
        asset = DocumentAsset(
            asset_id="asset-0001",
            type="figure",
            page_number=1,
            bbox=InventoryBBox(x0=72.0, y0=200.0, x1=300.0, y1=360.0),
            source_caption="Figure 1: synthetic.",
        )
        stored = inventory.model_copy(update={"assets": [asset]})
        return store.save_inventory(
            owner_id,
            stored.sha256,
            stored.parser_identity,
            stored,
            {"asset-0001": (png, "image/png")},
        )

    def extract(inventory, images, config, tracker):
        del config, tracker
        seen_crops.append((inventory.doc_id, images))
        return DocumentExtraction(doc_id=inventory.doc_id)

    monkeypatch.setattr(service, "process_document", process)
    monkeypatch.setattr(service, "extract_semantics", extract)
    with TestClient(service.app) as client:
        response = _index(client, source, "kg")
    assert response.status_code == 200
    assert len(seen_crops) == 1
    doc_id, images = seen_crops[0]
    assert doc_id == store.documents[(OWNER, digest)].inventory.doc_id
    assert images == {"asset-0001": (png, "image/png")}


def test_multi_document_same_page_streaming_citations_and_crops_stay_document_scoped(
    context, monkeypatch
):
    config, store = context
    config = replace(config, retrieval=RetrievalConfig(top_k=8))
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    first_digest, _first_source, _first_inventory, first_png = _crop_document(
        store,
        source=_pdf_bytes("First document"),
        color=(240, 100, 20),
    )
    second_digest, _second_source, _second_inventory, second_png = _crop_document(
        store,
        source=_pdf_bytes("Second document"),
        color=(20, 100, 240),
    )
    assert first_png != second_png
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    for digest in (first_digest, second_digest):
        document = store.documents[(OWNER, digest)]
        store.save_vectors(OWNER, digest, build_vector_artifact(document, config, embedder))
    first_document = store.documents[(OWNER, first_digest)]
    second_document = store.documents[(OWNER, second_digest)]
    first_chunk = next(chunk for chunk in first_document.chunks if chunk.asset_id == "asset-0001")
    second_chunk = next(chunk for chunk in second_document.chunks if chunk.asset_id == "asset-0001")
    assert first_chunk.page == second_chunk.page == 1
    assert first_chunk.id != second_chunk.id
    llm = FakeLLM(
        text=f"First [{first_chunk.id}] and second [{second_chunk.id}].",
        chunks=[f"First [{first_chunk.id}] ", f"and second [{second_chunk.id}]."],
    )
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)

    with TestClient(service.app) as client:
        response = client.post(
            "/v1/ask",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_ids": [first_digest, second_digest],
                "strategy": "vector",
                "question": "What do both figures show?",
                "stream": True,
            },
        )
        events = _lines(response)
        answer = events[-1]["data"]

        def crop(citation):
            return citation["document_id"], client.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": citation["document_id"],
                    "page": citation["page"],
                    "chunk_id": citation["chunk_id"],
                },
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            crops = dict(pool.map(crop, answer["citations"]))
        cross_document = client.post(
            "/v1/crop",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_id": first_digest,
                "page": 1,
                "chunk_id": second_chunk.id,
            },
        )

    assert response.status_code == 200
    assert "synthetic-kan19.pdf" not in response.text
    assert "synthetic-kan19.pdf" not in json.dumps(llm.stream_calls)
    assert [event["type"] for event in events][0] == "retrieval"
    assert [event["type"] for event in events][-1] == "answer"
    assert any(event["type"] == "delta" for event in events)
    assert (
        "".join(event["data"]["text"] for event in events if event["type"] == "delta") == llm.text
    )
    assert answer["document_ids"] == [first_digest, second_digest]
    assert answer["citations"] == [
        {
            "document_id": first_digest,
            "page": 1,
            "chunk_id": first_chunk.id,
            "asset_id": "asset-0001",
        },
        {
            "document_id": second_digest,
            "page": 1,
            "chunk_id": second_chunk.id,
            "asset_id": "asset-0001",
        },
    ]
    sources = events[0]["data"]["sources"]
    assert all(citation in sources for citation in answer["citations"])
    assert crops[first_digest].status_code == crops[second_digest].status_code == 200
    assert crops[first_digest].content == first_png
    assert crops[second_digest].content == second_png
    assert cross_document.status_code == 404
    assert cross_document.json()["error"]["code"] == "chunk_not_found"


def _cross_pdf_documents(store):
    """Two stored documents with separate graphs but one same-name entity and no stored link."""
    from kanggraph_rag.graph.build import build_turtle
    from kanggraph_rag.graph.semantic import semantic_payload
    from kanggraph_rag.types import (
        DocumentAsset,
        DocumentInventory,
        InventoryBBox,
        InventoryPage,
        InventoryTextBlock,
    )

    parser_identity = "hosted-parser-cross-pdf"
    first_source = _pdf_bytes("First cross-pdf manual")
    second_source = _pdf_bytes("Second cross-pdf report")
    first_digest = hashlib.sha256(first_source).hexdigest()
    second_digest = hashlib.sha256(second_source).hexdigest()
    expires_at = datetime.now(UTC) + timedelta(hours=1)
    first_inventory = DocumentInventory(
        doc_id=first_digest[:12],
        sha256=first_digest,
        filename="first-manual.pdf",
        num_pages=1,
        parser_identity=parser_identity,
        expires_at=expires_at,
        pages=[
            InventoryPage(
                page_number=1,
                width_points=612.0,
                height_points=792.0,
                markdown="Zephyr manual mentions the launch window in a note.",
                blocks=[
                    InventoryTextBlock(
                        kind="text",
                        text="Zephyr manual mentions the launch window in a note.",
                        bbox=InventoryBBox(x0=72.0, y0=50.0, x1=540.0, y1=90.0),
                    )
                ],
            )
        ],
    )
    second_pages = []
    for number in range(1, 11):
        text = "Unrelated weather notes." if number != 10 else "Closing weather notes."
        second_pages.append(
            InventoryPage(
                page_number=number,
                width_points=612.0,
                height_points=792.0,
                markdown=text,
                blocks=[
                    InventoryTextBlock(
                        kind="text",
                        text=text,
                        bbox=InventoryBBox(x0=72.0, y0=50.0, x1=540.0, y1=90.0),
                    )
                ],
            )
        )
    second_inventory = DocumentInventory(
        doc_id=second_digest[:12],
        sha256=second_digest,
        filename="second-report.pdf",
        num_pages=10,
        parser_identity=parser_identity,
        expires_at=expires_at,
        pages=second_pages,
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="figure",
                page_number=10,
                bbox=InventoryBBox(x0=72.0, y0=200.0, x1=300.0, y1=360.0),
                caption="Figure 1: launch window chart.",
            )
        ],
    )
    first_semantic = semantic_payload(
        first_inventory,
        DocumentExtraction(
            doc_id=first_inventory.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt="Zephyr manual mentions the launch window in a note.",
                    entities=(
                        ExtractedEntity(name="Launch Window", aliases=["LW"], confidence=0.9),
                    ),
                    model_id="fake/model",
                ),
            ),
        ),
    )
    second_semantic = semantic_payload(
        second_inventory,
        DocumentExtraction(
            doc_id=second_inventory.doc_id,
            units=(
                UnitExtraction(
                    unit="asset/asset-0001",
                    page=10,
                    kind="visual",
                    excerpt="Figure 1: launch window chart.",
                    entities=(ExtractedEntity(name="launch window", confidence=0.9),),
                    model_id="fake/model",
                ),
            ),
        ),
    )
    first_chunks = chunks_from_inventory(first_inventory)
    second_chunks = chunks_from_inventory(second_inventory)
    store.save_document(OWNER, first_digest, first_source, first_inventory, first_chunks)
    store.save_document(OWNER, second_digest, second_source, second_inventory, second_chunks)
    store.save_graph(OWNER, first_digest, build_turtle(first_inventory, OWNER, first_semantic))
    store.save_graph(OWNER, second_digest, build_turtle(second_inventory, OWNER, second_semantic))
    target = next(chunk for chunk in second_chunks if chunk.asset_id == "asset-0001")
    return first_digest, second_digest, target


def _cross_ask_payload(first_digest, second_digest, strategy, *, stream=True):
    return {
        "owner_id": OWNER,
        "document_ids": [first_digest, second_digest],
        "strategy": strategy,
        "question": "What does zephyr describe?",
        "stream": stream,
    }


def test_worker_kg_ask_cites_second_pdf_through_a_derived_cross_pdf_link(context, monkeypatch):
    config, store = context
    config = replace(config, retrieval=RetrievalConfig(top_k=5))
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    first_digest, second_digest, target_chunk = _cross_pdf_documents(store)
    llm = WorkerLLM(
        [f"The launch window is shown [{target_chunk.id}]."],
        analysis={"entities": ["LW"], "aliases": [], "question_type": "factual"},
    )
    _install_llm(monkeypatch, llm)

    with TestClient(service.app) as client:
        response = client.post(
            "/v1/ask",
            headers=_auth(),
            json=_cross_ask_payload(first_digest, second_digest, "kg"),
        )

    assert response.status_code == 200
    events = _lines(response)
    sources = events[0]["data"]["sources"]
    expected = {
        "document_id": second_digest,
        "page": target_chunk.page,
        "chunk_id": target_chunk.id,
        "asset_id": "asset-0001",
    }
    assert expected in sources
    answer = events[-1]["data"]
    assert answer["document_ids"] == [first_digest, second_digest]
    assert answer["citations"] == [expected]
    stored = store.documents[(OWNER, second_digest)]
    assert stored.inventory.filename == "second-report.pdf"
    assert target_chunk.page == expected["page"] == 10
    assert store.graph_turtle[(OWNER, second_digest)].count("sameAs") == 0


def test_worker_hybrid_ask_follows_the_same_derived_cross_pdf_link(context, monkeypatch):
    config, store = context
    config = replace(config, retrieval=RetrievalConfig(top_k=5))
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    first_digest, second_digest, target_chunk = _cross_pdf_documents(store)
    embedder = FakeEmbedder()
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: embedder)
    for digest in (first_digest, second_digest):
        store.save_vectors(
            OWNER,
            digest,
            build_vector_artifact(store.documents[(OWNER, digest)], config, embedder),
        )
    llm = WorkerLLM([f"The launch window is shown [{target_chunk.id}]."])
    _install_llm(monkeypatch, llm)
    monkeypatch.setattr(
        question_module,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("hybrid must not run KG question analysis"),
    )

    with TestClient(service.app) as client:
        response = client.post(
            "/v1/ask",
            headers=_auth(),
            json=_cross_ask_payload(first_digest, second_digest, "hybrid"),
        )

    assert response.status_code == 200
    events = _lines(response)
    sources = events[0]["data"]["sources"]
    expected = {
        "document_id": second_digest,
        "page": target_chunk.page,
        "chunk_id": target_chunk.id,
        "asset_id": "asset-0001",
    }
    assert expected in sources
    assert events[-1]["data"]["citations"] == [expected]
    assert events[-1]["data"]["strategy"] == "hybrid"
    stored = store.documents[(OWNER, second_digest)]
    assert stored.inventory.filename == "second-report.pdf"
