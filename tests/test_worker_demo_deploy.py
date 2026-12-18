"""KAN-20: durable 24h worker artifacts reload after restart, expire, and share one gate."""

import base64
import hashlib
import json
import logging
import os
import threading
import time
import tomllib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from fakes import FakeEmbedder, FakeLLM
from kanggraph_rag import pipeline, service
from kanggraph_rag.config import (
    Config,
    EmbeddingConfig,
    LLMConfig,
    ParserConfig,
    PathsConfig,
    Pricing,
    RetrievalConfig,
    WorkerConfig,
)
from kanggraph_rag.graph.extract import DocumentExtraction
from kanggraph_rag.llm import LLMResponse, LLMStreamDelta, LLMStreamDone
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
)
from kanggraph_rag.worker_retrieval import WorkerAnswer, WorkerCitation
from kanggraph_rag.worker_storage import S3WorkerStore, WorkerArtifactExpired

TOKEN = "kan20-test-token"
OWNER = "owner-kan20"
PAGE_ONE = "The launch window opens at dawn."
PAGE_TWO = "The payload mass is 17 kilograms."


class MemoryS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, ContentType, Metadata=None):
        self.objects[(Bucket, Key)] = {
            "body": bytes(Body),
            "content_type": ContentType,
            "metadata": Metadata or {},
        }

    def get_object(self, *, Bucket, Key):
        value = self.objects.get((Bucket, Key))
        if value is None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "GetObject",
            )
        return {"Body": BytesIO(value["body"]), "ContentLength": len(value["body"])}

    def head_object(self, *, Bucket, Key):
        value = self.objects.get((Bucket, Key))
        if value is None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "HeadObject",
            )
        return {"ContentLength": len(value["body"]), "Metadata": value["metadata"]}


def _auth():
    return {"Authorization": f"Bearer {TOKEN}"}


def _pdf_bytes(label: str | None = None):
    buffer = BytesIO()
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


def _png_bytes():
    image = Image.new("RGB", (16, 16), (240, 100, 20))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _inventory(source, parser_identity):
    digest = hashlib.sha256(source).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename="synthetic-kan20.pdf",
        num_pages=2,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=24),
        pages=[
            InventoryPage(
                page_number=1,
                width_points=612.0,
                height_points=792.0,
                markdown=PAGE_ONE,
            ),
            InventoryPage(
                page_number=2,
                width_points=612.0,
                height_points=792.0,
                markdown=PAGE_TWO,
            ),
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="figure",
                page_number=2,
                bbox=InventoryBBox(x0=72.0, y0=200.0, x1=300.0, y1=360.0),
                caption="Payload chart.",
            )
        ],
    )


class GraphCheckingStrategy:
    def __init__(self):
        self.calls = []

    def answer(self, question, documents):
        self.calls.append(question)
        document = documents[0]
        assert document.graph is not None
        assert len(document.graph) > 0
        chunk = next(item for item in document.chunks if item.page == 2 and item.kind == "text")
        return WorkerAnswer(
            "Reloaded graph answer.",
            [
                WorkerCitation(
                    document_id=document.document_id,
                    page=chunk.page,
                    chunk_id=chunk.id,
                    asset_id=chunk.asset_id,
                )
            ],
        )


@pytest.fixture
def deploy_context(monkeypatch, tmp_path):
    config = Config(
        paths=PathsConfig(str(tmp_path / "cache"), str(tmp_path / "runs")),
        parser=ParserConfig(provider="llamaparse"),
        worker=WorkerConfig(max_pdf_bytes=1_000_000, max_pages=10),
        vector_embedding=EmbeddingConfig(provider="cloudflare", model="fake-embedder"),
        retrieval=RetrievalConfig(top_k=2),
    )
    monkeypatch.setenv(service.SERVICE_TOKEN_ENV, TOKEN)
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    client = MemoryS3()
    current = {"store": S3WorkerStore("private-test-bucket", client)}
    monkeypatch.setattr(service, "_worker_store", lambda _config: current["store"])
    parser_calls = []
    png = _png_bytes()

    def process(path, owner_id, cfg, *, tracker, store):
        parser_calls.append(owner_id)
        inventory = _inventory(path.read_bytes(), _inventory_parser_identity(cfg))
        with tracker.stage("asset_inventory"):
            return store.save_inventory(
                owner_id,
                inventory.sha256,
                inventory.parser_identity,
                inventory,
                {"asset-0001": (png, "image/png")},
            )

    monkeypatch.setattr(service, "process_document", process)
    monkeypatch.setattr(
        service,
        "extract_semantics",
        lambda inventory, images, config, tracker: DocumentExtraction(doc_id=inventory.doc_id),
    )
    monkeypatch.setattr(service, "load_embedder", lambda _embedding, _tracker: FakeEmbedder())
    strategy = GraphCheckingStrategy()
    monkeypatch.setitem(service._STRATEGY_FACTORIES, "kg", lambda store, config, tracker: strategy)
    try:
        yield config, client, current, png, parser_calls, strategy
    finally:
        service.app.dependency_overrides.clear()


def _index_payload(source, strategy):
    return {
        "owner_id": OWNER,
        "document_id": hashlib.sha256(source).hexdigest(),
        "strategy": strategy,
        "pdf_base64": base64.b64encode(source).decode(),
    }


def _ask_payload(digest, strategy):
    return {
        "owner_id": OWNER,
        "document_ids": [digest],
        "strategy": strategy,
        "question": "What is the payload mass?",
    }


def test_runtime_artifacts_reload_from_shared_storage_after_restart(deploy_context, monkeypatch):
    _config, client, current, png, parser_calls, strategy = deploy_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    llm = FakeLLM(text=f"Evidence [{digest[:12]}-p2-0] [{digest[:12]}-p2-1].")
    monkeypatch.setattr(pipeline, "OpenAICompatibleClient", lambda _config, _tracker: llm)

    with TestClient(service.app) as app:
        for strategy_name in ("kg", "vector"):
            response = app.post(
                "/v1/index", headers=_auth(), json=_index_payload(source, strategy_name)
            )
            assert response.status_code == 200
        assert parser_calls == [OWNER]

        # A fresh store instance is an app restart: no local state survives.
        current["store"] = S3WorkerStore("private-test-bucket", client)
        kg_ask = app.post("/v1/ask", headers=_auth(), json=_ask_payload(digest, "kg"))
        vector_ask = app.post("/v1/ask", headers=_auth(), json=_ask_payload(digest, "vector"))
        text_crop = app.post(
            "/v1/crop",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_id": digest,
                "page": 1,
                "chunk_id": f"{digest[:12]}-p1-0",
            },
        )
        asset_crop = app.post(
            "/v1/crop",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_id": digest,
                "page": 2,
                "chunk_id": f"{digest[:12]}-p2-1",
            },
        )

    assert kg_ask.status_code == 200
    assert json.loads(kg_ask.text)["type"] == "answer"
    assert strategy.calls == ["What is the payload mass?"]
    assert vector_ask.status_code == 200
    answer = json.loads(vector_ask.text)["data"]
    assert answer["answer"].startswith("Evidence")
    cited = {event["chunk_id"] for event in answer["citations"]}
    assert f"{digest[:12]}-p2-0" in cited
    assert parser_calls == [OWNER]  # asks and crops never re-parse the PDF
    assert text_crop.status_code == asset_crop.status_code == 200
    assert text_crop.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert asset_crop.content == png
    keys = {key for _bucket, key in client.objects}
    prefix = f"docs/{OWNER}/{digest}"
    assert {
        f"{prefix}/source.pdf",
        f"{prefix}/chunks.json",
        f"{prefix}/worker.json",
        f"{prefix}/graph.ttl",
        f"{prefix}/vectors.json",
    } <= keys
    assert any("/parsers/" in key and "/assets/" in key for key in keys)


def test_expired_runtime_artifacts_fail_closed_and_reindex_renews_them(deploy_context):
    _config, client, current, _png, parser_calls, _strategy = deploy_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    with TestClient(service.app) as app:
        for strategy_name in ("kg", "vector"):
            assert (
                app.post(
                    "/v1/index", headers=_auth(), json=_index_payload(source, strategy_name)
                ).status_code
                == 200
            )
        manifest_key = ("private-test-bucket", f"docs/{OWNER}/{digest}/worker.json")
        manifest = json.loads(client.objects[manifest_key]["body"])
        manifest["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
        client.objects[manifest_key]["body"] = json.dumps(manifest).encode()

        store = current["store"]
        asset_key = next(key for _bucket, key in client.objects if "/assets/" in key)
        for read in (
            lambda: store.load_document(OWNER, digest),
            lambda: store.load_graph(OWNER, digest),
            lambda: store.load_vectors(OWNER, digest),
            lambda: store.load_source(OWNER, digest),
            lambda: store.load_asset(OWNER, digest, asset_key),
        ):
            with pytest.raises(WorkerArtifactExpired):
                read()
        with pytest.raises(WorkerArtifactExpired):
            store.save_graph(OWNER, digest, "@prefix kg: <https://kanggraph.example/ns#> .\n")
        with pytest.raises(WorkerArtifactExpired):
            store.save_vectors(OWNER, digest, "{}")

        for strategy_name in ("kg", "vector"):
            response = app.post(
                "/v1/ask", headers=_auth(), json=_ask_payload(digest, strategy_name)
            )
            assert response.status_code == 410
            assert response.json()["error"]["code"] == "document_expired"
        crop = app.post(
            "/v1/crop",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_id": digest,
                "page": 1,
                "chunk_id": f"{digest[:12]}-p1-0",
            },
        )
        assert crop.status_code == 410
        assert crop.json()["error"]["code"] == "document_expired"

        renewed = app.post("/v1/index", headers=_auth(), json=_index_payload(source, "kg"))
    assert renewed.status_code == 200
    assert renewed.json()["cached"] is False
    assert parser_calls == [OWNER, OWNER]
    loaded = current["store"].load_document(OWNER, digest)
    assert loaded is not None
    assert loaded.expires_at > datetime.now(UTC)


def test_multi_document_ask_fails_closed_when_one_document_expired(deploy_context):
    _config, client, _current, _png, _parser_calls, strategy = deploy_context
    first_source = _pdf_bytes("First")
    second_source = _pdf_bytes("Second")
    first_digest = hashlib.sha256(first_source).hexdigest()
    second_digest = hashlib.sha256(second_source).hexdigest()
    assert first_digest != second_digest
    with TestClient(service.app) as app:
        for source in (first_source, second_source):
            indexed = app.post("/v1/index", headers=_auth(), json=_index_payload(source, "kg"))
            assert indexed.status_code == 200
        manifest_key = ("private-test-bucket", f"docs/{OWNER}/{second_digest}/worker.json")
        manifest = json.loads(client.objects[manifest_key]["body"])
        manifest["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
        client.objects[manifest_key]["body"] = json.dumps(manifest).encode()
        payload = {
            "owner_id": OWNER,
            "document_ids": [first_digest, second_digest],
            "strategy": "kg",
            "question": "What is the payload mass?",
        }
        combined = app.post("/v1/ask", headers=_auth(), json=payload)
        streamed = app.post("/v1/ask", headers=_auth(), json={**payload, "stream": True})
        expired_crop = app.post(
            "/v1/crop",
            headers=_auth(),
            json={
                "owner_id": OWNER,
                "document_id": second_digest,
                "page": 1,
                "chunk_id": f"{second_digest[:12]}-p1-0",
            },
        )
        first_only = app.post(
            "/v1/ask",
            headers=_auth(),
            json={**payload, "document_ids": [first_digest]},
        )

    assert combined.status_code == streamed.status_code == 410
    assert (
        combined.json()["error"]["code"] == streamed.json()["error"]["code"] == "document_expired"
    )
    assert expired_crop.status_code == 410
    assert expired_crop.json()["error"]["code"] == "document_expired"
    assert strategy.calls == ["What is the payload mass?"]
    assert first_only.status_code == 200


def test_streaming_ask_and_crop_share_one_heavy_job_gate(deploy_context, monkeypatch):
    _config, client, current, _png, _parser_calls, _strategy = deploy_context
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    current["store"] = S3WorkerStore("private-test-bucket", client)
    started, release = threading.Event(), threading.Event()
    answer_text = f"Evidence [{digest[:12]}-p2-0]."

    class BlockingStreamLLM(FakeLLM):
        def stream(self, messages, *, purpose, question_id=None, attempt=1):
            del messages, purpose, question_id, attempt
            yield LLMStreamDelta("Evidence ")
            started.set()
            assert release.wait(5)
            yield LLMStreamDone(LLMResponse(text=answer_text, model_id="fake/model", usage={}))

    monkeypatch.setattr(
        pipeline, "OpenAICompatibleClient", lambda _config, _tracker: BlockingStreamLLM()
    )
    outcome = {}

    def run_stream():
        with TestClient(service.app) as stream_app:
            outcome["response"] = stream_app.post(
                "/v1/ask",
                headers=_auth(),
                json={**_ask_payload(digest, "vector"), "stream": True},
            )

    with TestClient(service.app) as app:
        indexed = app.post("/v1/index", headers=_auth(), json=_index_payload(source, "vector"))
        assert indexed.status_code == 200
        thread = threading.Thread(target=run_stream)
        thread.start()
        assert started.wait(5)
        try:
            busy_crop = app.post(
                "/v1/crop",
                headers=_auth(),
                json={
                    "owner_id": OWNER,
                    "document_id": digest,
                    "page": 2,
                    "chunk_id": f"{digest[:12]}-p2-1",
                },
            )
            busy_index = app.post(
                "/v1/index", headers=_auth(), json=_index_payload(source, "vector")
            )
        finally:
            release.set()
        thread.join(10)
        assert not thread.is_alive()

    assert busy_crop.status_code == busy_index.status_code == 429
    assert busy_crop.json()["error"]["code"] == busy_index.json()["error"]["code"] == "worker_busy"
    response = outcome["response"]
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]["type"] == "answer"
    assert events[-1]["data"]["answer"] == answer_text


def test_worker_telemetry_aggregates_index_and_ask_without_content_or_credentials(
    deploy_context, monkeypatch, caplog
):
    config, _client, _current, _png, _parser_calls, _strategy = deploy_context
    config = replace(
        config,
        llm=LLMConfig(pricing=Pricing(input=1.0, output=2.0)),
        vector_embedding=EmbeddingConfig(
            provider="cloudflare", model="fake-embedder", pricing=Pricing(input=0.5)
        ),
    )
    service.app.dependency_overrides[service.get_runtime] = lambda: config
    source = _pdf_bytes()
    digest = hashlib.sha256(source).hexdigest()
    answer_text = f"Evidence [{digest[:12]}-p2-0] [{digest[:12]}-p2-1]."
    question = "What is the payload mass?"

    class TrackedEmbedder(FakeEmbedder):
        def __init__(self, tracker):
            super().__init__()
            self.tracker = tracker

        def embed(self, texts):
            started = time.perf_counter()
            vectors = super().embed(texts)
            self.tracker.embedding_call(
                provider="cloudflare",
                model_requested="fake-embedder",
                model_id="fake-embedder",
                usage_raw={"prompt_tokens": 1000},
                latency_s=time.perf_counter() - started,
            )
            return vectors

    class TrackedLLM(FakeLLM):
        def __init__(self, tracker):
            super().__init__(text=answer_text)
            self.tracker = tracker

        def complete(self, messages, *, purpose, question_id=None, attempt=1):
            started = time.perf_counter()
            response = super().complete(
                messages, purpose=purpose, question_id=question_id, attempt=attempt
            )
            self.tracker.llm_call(
                purpose=purpose,
                model_requested="fake/model",
                model_id=response.model_id,
                usage_raw={"prompt_tokens": 100, "completion_tokens": 50},
                latency_s=time.perf_counter() - started,
                question_id=question_id,
                attempt=attempt,
            )
            return response

    monkeypatch.setattr(
        service, "load_embedder", lambda _embedding, tracker: TrackedEmbedder(tracker)
    )
    monkeypatch.setattr(
        pipeline, "OpenAICompatibleClient", lambda _config, tracker: TrackedLLM(tracker)
    )
    caplog.set_level(logging.INFO, logger="kanggraph_rag.service")

    with TestClient(service.app) as app:
        indexed = app.post("/v1/index", headers=_auth(), json=_index_payload(source, "vector"))
        asked = app.post(
            "/v1/ask",
            headers=_auth(),
            json=_ask_payload(digest, "vector"),
        )
    assert indexed.status_code == asked.status_code == 200

    files = sorted(Path(config.paths.runs_dir).glob("*-worker-private-*.jsonl"))
    assert len(files) == 2
    summaries = {}
    texts = []
    for path in files:
        text = path.read_text()
        texts.append(text)
        events = [json.loads(line) for line in text.splitlines()]
        summary = events[-1]
        assert summary["type"] == "worker_telemetry"
        summaries[summary["route"]] = (events, summary)
    assert set(summaries) == {"index", "ask"}

    index_events, index_summary = summaries["index"]
    assert index_summary["strategy"] == "vector"
    assert index_summary["status"] == "ok"
    assert index_summary["error_code"] is None
    assert index_summary["latency_s"] >= 0
    assert index_summary["billable_calls"] == 1
    assert index_summary["input_tokens"] == 1000
    assert index_summary["output_tokens"] is None
    assert index_summary["cached_tokens"] is None
    assert index_summary["reasoning_tokens"] is None
    assert index_summary["cost_usd"] == pytest.approx(0.0005)
    assert index_summary["owner_id"] == OWNER
    assert index_summary["document_id"] == digest
    assert all(event["owner_id"] == OWNER for event in index_events)

    ask_events, ask_summary = summaries["ask"]
    assert ask_summary["strategy"] == "vector"
    assert ask_summary["status"] == "ok"
    assert ask_summary["error_code"] is None
    assert ask_summary["latency_s"] >= 0
    assert ask_summary["billable_calls"] == 2
    assert ask_summary["input_tokens"] == 1100
    assert ask_summary["output_tokens"] == 50
    assert ask_summary["cached_tokens"] is None
    assert ask_summary["reasoning_tokens"] is None
    assert ask_summary["cost_usd"] == pytest.approx(0.0007)
    assert ask_summary["owner_id"] == OWNER
    assert ask_summary["document_ids"] == [digest]
    assert all(event["document_ids"] == [digest] for event in ask_events)

    records = [
        record
        for record in caplog.records
        if record.name == "kanggraph_rag.service"
        and record.getMessage().startswith("worker telemetry ")
    ]
    assert len(records) == 2
    logged = {
        json.loads(record.getMessage().removeprefix("worker telemetry "))["route"]: json.loads(
            record.getMessage().removeprefix("worker telemetry ")
        )
        for record in records
    }
    assert logged["index"]["cost_usd"] == pytest.approx(0.0005)
    assert logged["ask"]["cost_usd"] == pytest.approx(0.0007)
    assert logged["ask"]["input_tokens"] == 1100
    assert logged["index"]["output_tokens"] is None
    for payload in logged.values():
        for field in (
            "run_id",
            "owner_id",
            "route",
            "strategy",
            "status",
            "error_code",
            "latency_s",
            "cost_usd",
            "billable_calls",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "reasoning_tokens",
        ):
            assert field in payload

    combined = "\n".join([*texts, caplog.text])
    for forbidden in (TOKEN, PAGE_ONE, PAGE_TWO, question, answer_text):
        assert forbidden not in combined


def test_worker_run_files_are_bounded_and_expired_files_are_pruned(tmp_path):
    now = time.time()
    old = tmp_path / "run-worker-private-expired.jsonl"
    old.write_text("{}\n")
    os.utime(old, (now - service.WORKER_RUN_MAX_AGE_S - 60,) * 2)
    unrelated = tmp_path / "other-run.jsonl"
    unrelated.write_text("{}\n")
    os.utime(unrelated, (now - service.WORKER_RUN_MAX_AGE_S - 60,) * 2)
    for index in range(service.WORKER_RUN_FILE_LIMIT + 5):
        path = tmp_path / f"run-worker-private-{index:03d}.jsonl"
        path.write_text("{}\n")
        os.utime(path, (now + index, now + index))
    protected = tmp_path / "run-worker-private-protected.jsonl"
    protected.write_text("{}\n")
    os.utime(protected, (now + 1000,) * 2)

    service._prune_worker_runs(tmp_path, protected=protected)

    remaining = {path.name for path in tmp_path.glob("*-worker-private-*.jsonl")}
    assert protected.name in remaining
    assert old.name not in remaining
    assert len(remaining) == service.WORKER_RUN_FILE_LIMIT
    assert unrelated.exists()


def test_streaming_ask_telemetry_records_preparation_failure_and_releases_gate(
    deploy_context, monkeypatch
):
    config, _client, _current, _png, _parser_calls, _strategy = deploy_context
    digest = hashlib.sha256(_pdf_bytes()).hexdigest()

    def unavailable(_config):
        raise service.WorkerAPIError(
            503, "storage_unavailable", "Private artifact storage is unavailable"
        )

    monkeypatch.setattr(service, "_worker_store", unavailable)
    with TestClient(service.app) as app:
        response = app.post(
            "/v1/ask",
            headers=_auth(),
            json={**_ask_payload(digest, "vector"), "stream": True},
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "storage_unavailable"
    assert service._INDEX_GATE.acquire(blocking=False)
    service._INDEX_GATE.release()

    logs = list(Path(config.paths.runs_dir).glob("*-worker-private-*.jsonl"))
    assert len(logs) == 1
    events = [json.loads(line) for line in logs[0].read_text().splitlines()]
    summary = events[-1]
    assert summary["type"] == "worker_telemetry"
    assert summary["route"] == "ask"
    assert summary["strategy"] == "vector"
    assert summary["status"] == "error"
    assert summary["error_code"] == "storage_unavailable"
    assert summary["latency_s"] >= 0
    assert summary["cost_usd"] is None
    assert summary["billable_calls"] == 0


def test_private_worker_deploy_config_stays_lightweight_private_and_health_checked():
    root = Path(__file__).parents[1]
    dockerfile = (root / "Dockerfile").read_text()
    assert "uv sync --locked --no-dev" in dockerfile
    assert "COPY src ./src" in dockerfile
    assert "COPY kanggraph-rag.worker-glm-5.3-flash.toml ./" in dockerfile
    assert "COPY ." not in dockerfile
    assert "USER 10001:10001" in dockerfile

    ignore = (root / ".dockerignore").read_text()
    for pattern in (".env", "tests", "data", "runs", "*.pdf"):
        assert pattern in ignore

    fly = tomllib.loads((root / "fly.toml").read_text())
    assert fly["app"] == "kanggraph-rag-worker-private"
    assert fly["http_service"]["internal_port"] == 8080
    assert fly["http_service"]["force_https"] is False
    check = fly["http_service"]["checks"][0]
    assert check["method"] == "GET"
    assert check["path"] == "/healthz"
    assert fly["env"]["KANGGRAPH_RAG_CONFIG"] == "/app/kanggraph-rag.worker-glm-5.3-flash.toml"
    assert fly["env"]["RAG_BIND_HOST"] == "0.0.0.0"
    assert fly["vm"][0]["memory"] == "1gb"
