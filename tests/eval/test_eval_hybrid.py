"""Hybrid retrieval reuses B's vectors and C's graph expansion, with no paid calls."""

import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from kanggraph_rag.eval.pipelines import config_b, config_c
from kanggraph_rag.eval.pipelines.config_b import ConfigBPipeline
from kanggraph_rag.eval.pipelines.config_hybrid import ConfigHybridPipeline
from kanggraph_rag.eval.schemas import Document, PipelineRequest
from kanggraph_rag.graph import extract as extract_module
from kanggraph_rag.graph.extract import DocumentExtraction
from kanggraph_rag.llm import LLMResponse
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryPage,
    InventoryTextBlock,
    StructuredTable,
)
from kanggraph_rag.worker_vector import WorkerVectorError

PLATFORM = Path(__file__).parents[2] / "eval"
SOURCE = b"%PDF-synthetic-config-hybrid"
DIGEST = hashlib.sha256(SOURCE).hexdigest()
CHART_ID = f"{DIGEST[:12]}-p1-2"


def _inventory(parser_identity: str) -> DocumentInventory:
    return DocumentInventory(
        doc_id=DIGEST[:12],
        sha256=DIGEST,
        filename="hybrid.pdf",
        num_pages=1,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Revenue increased through the year.",
                blocks=[
                    InventoryTextBlock(kind="text", text="Revenue increased through the year.")
                ],
            )
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="table",
                page_number=1,
                table=StructuredTable(
                    rows=[["metric", "value"], ["revenue", "8"]],
                    markdown="| metric | value |\n| --- | --- |\n| revenue | 8 |",
                ),
            ),
            DocumentAsset(
                asset_id="asset-0002",
                type="chart",
                page_number=1,
                caption="Revenue chart shows growth from ten to forty million.",
            ),
        ],
    )


class MemoryJournal:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.events = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def append(self, event_type, question_id=None, **payload):
        self.events.append({"event": event_type, "sample_id": question_id, "data": payload})


class TrackingEmbedder:
    model_name = "fake-cloudflare-embedder"

    def __init__(self, tracker):
        self.tracker = tracker
        self.delegate = FakeEmbedder()

    def embed(self, texts):
        vectors = self.delegate.embed(texts)
        self.tracker.embedding_call(
            provider="cloudflare",
            model_requested=self.model_name,
            model_id=self.model_name,
            usage_raw={"prompt_tokens": len(texts) * 1000},
            latency_s=0.001,
        )
        return vectors


class Harness:
    def __init__(self):
        self.embedder = None
        self.answer_messages = []

    def answer_client(self, tracker):
        harness = self

        class Answerer:
            def complete(self, messages, *, purpose, question_id=None, attempt=1):
                del attempt
                harness.answer_messages.append(messages)
                user = messages[1]["content"]
                text = user[0]["text"] if isinstance(user, list) else user
                assert CHART_ID in text
                tracker.llm_call(
                    purpose=purpose,
                    question_id=question_id,
                    model_requested="answer-requested",
                    model_id="answer-actual",
                    usage_raw={"prompt_tokens": 100, "completion_tokens": 10},
                    latency_s=0.001,
                )
                return LLMResponse(text=f"Revenue grew [{CHART_ID}].", model_id="answer-actual")

        return Answerer()


def _workspace(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    for name in ("config-b-eval.toml", "config-c-eval.toml"):
        shutil.copyfile(PLATFORM / "configs" / name, tmp_path / "configs" / name)
    (tmp_path / "hybrid.pdf").write_bytes(SOURCE)
    return tmp_path


@pytest.fixture
def harness(monkeypatch, tmp_path):
    state = Harness()
    workspace = _workspace(tmp_path)

    def process(path, owner_id, config, *, tracker, store, **kwargs):
        del path, tracker, kwargs
        inventory = _inventory(_inventory_parser_identity(config))
        crops = {"asset-0002": (b"synthetic-crop", "image/png")}
        return store.save_inventory(
            owner_id, inventory.sha256, inventory.parser_identity, inventory, crops
        )

    monkeypatch.setattr(config_c, "process_document", process)
    monkeypatch.setattr(
        config_c,
        "extract_semantics",
        lambda inventory, images, config, tracker: DocumentExtraction(doc_id=inventory.doc_id),
    )
    monkeypatch.setattr(
        config_c,
        "OpenAICompatibleClient",
        lambda config, tracker: state.answer_client(tracker),
    )
    monkeypatch.setattr(
        config_b,
        "load_embedder",
        lambda embedding, tracker: TrackingEmbedder(tracker),
    )
    return state, workspace


def _document() -> Document:
    return Document(
        document_id="doc-hybrid",
        pdf_path="hybrid.pdf",
        source_revision="v1",
        sha256=DIGEST,
        page_count=1,
    )


def _request() -> PipelineRequest:
    return PipelineRequest(
        sample_id="hybrid-q1",
        question="Which chart shows revenue growth?",
        documents=[_document()],
    )


def _pipeline(workspace: Path) -> ConfigHybridPipeline:
    return ConfigHybridPipeline(
        {"rag_config_path": "configs/config-c-eval.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )


def _bind(adapter, workspace, run_id="hybrid"):
    journal = MemoryJournal(workspace / "runs" / f"{run_id}.jsonl")
    adapter.bind_tracker(
        journal,
        run_id=run_id,
        strategy="config-hybrid",
        manifest_hash="frozen-manifest",
    )
    return journal


def test_hybrid_reuses_b_artifacts_and_records_ranked_graph_trace_and_costs(harness):
    state, workspace = harness
    adapter = _pipeline(workspace)
    journal = _bind(adapter, workspace)

    adapter.prepare([_document()])
    result = adapter.answer(_request())

    b = ConfigBPipeline(
        {"rag_config_path": "configs/config-b-eval.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )
    b.bind_tracker(
        MemoryJournal(workspace / "runs" / "b.jsonl"),
        run_id="b",
        strategy="config-b",
        manifest_hash="frozen-manifest",
    )
    assert b.artifacts.root == adapter.artifacts.root
    assert adapter.describe()["comparison_settings"]["retrieval"] == (
        "vector-and-knowledge-graph-fusion"
    )
    assert adapter.describe()["comparison_settings"]["fusion"] == (
        "deduplicated best-rank chunk ranking across vector and graph streams"
    )
    assert adapter.describe()["comparison_settings"]["rerank"] == "none"
    assert result.metadata["cited_asset_ids"] == ["asset-0002"]
    assert result.metadata["answer_context_images"] == 1

    trace = result.metadata["kg_trace"]
    assert trace["rerank"] == "none"
    assert trace["question_analysis"]["mode"] == "deterministic"
    assert trace["fusion"]["method"] == "deduplicated_best_rank"
    assert any(
        hit["chunk_id"] == CHART_ID for hit in trace["seed_sources"]["vector"]["seed_chunks"]
    )
    assert trace["fusion"]["vector"]
    assert trace["fusion"]["graph"]
    assert trace["seed_sources"]["keyword"]["seeds"] > 0
    assert trace["context_chunk_ids"] == [
        entry["chunk_id"] for entry in result.metadata["retrieved_evidence"]
    ]
    assert json.loads(json.dumps(trace))["context_chunk_ids"] == trace["context_chunk_ids"]
    assert any(usage.cost_usd is not None for usage in result.usage)
    assert any(usage.stage == "retrieval" for usage in result.usage)
    assert any(usage.stage == "generation" for usage in result.usage)
    assert journal.events
    assert state.answer_messages


def test_hybrid_uses_the_same_excerpt_policy_as_the_hybrid_worker(harness, monkeypatch):
    _, workspace = harness
    adapter = _pipeline(workspace)
    _bind(adapter, workspace)
    adapter.prepare([_document()])
    queries = []
    fit = config_c.pipeline.within_budget

    def capture(items, limit, *, query=None):
        queries.append(query)
        return fit(items, limit, query=query)

    monkeypatch.setattr(config_c.pipeline, "within_budget", capture)
    adapter.answer(_request())
    assert queries == [None]


def test_hybrid_resume_fails_closed_on_missing_or_invalid_vectors(harness):
    _state, workspace = harness
    adapter = _pipeline(workspace)
    _bind(adapter, workspace)
    adapter.prepare([_document()])
    assert isinstance(adapter.embedder, TrackingEmbedder)
    embedder = adapter.embedder
    before = embedder.delegate.calls
    vector_file = next(adapter.artifacts.root.rglob("vectors.json"))
    encoded = vector_file.read_text(encoding="utf-8")
    vector_file.unlink()

    resumed = _pipeline(workspace)
    _bind(resumed, workspace, run_id="hybrid-missing-vectors")
    with pytest.raises(WorkerVectorError, match="vectors are missing"):
        resumed.restore([_document()])
    assert embedder.delegate.calls == before

    vector_file.write_text(encoded, encoding="utf-8")
    graph_file = next(adapter.artifacts.root.rglob("graph.ttl"))
    graph_file.unlink()
    resumed_graph = _pipeline(workspace)
    _bind(resumed_graph, workspace, run_id="hybrid-missing-graph")
    with pytest.raises(ValueError, match="document graph missing on resume"):
        resumed_graph.restore([_document()])


def test_hybrid_frozen_extraction_cache_reuses_c_results_with_residual_skip(harness, monkeypatch):
    _state, workspace = harness
    adapter = ConfigHybridPipeline(
        {
            "rag_config_path": "configs/config-c-eval.toml",
            "artifact_dir": "data/artifacts",
            "frozen_extraction_cache": True,
        },
        workspace,
    )
    journal = _bind(adapter, workspace, run_id="hybrid-frozen-extraction")
    monkeypatch.setattr(config_c, "extract_semantics", extract_module.extract_semantics)
    monkeypatch.setattr(
        extract_module,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("frozen extraction constructed a model client"),
    )
    inventory = _inventory(_inventory_parser_identity(adapter.config))
    skip = "asset/asset-0002 page 1: unparseable reply (residual skip)"
    unit = extract_module.UnitExtraction(
        unit="page/1",
        page=1,
        kind="text",
        excerpt="Revenue increased through the year.",
        entities=(extract_module.ExtractedEntity(name="Revenue", confidence=0.9),),
        model_id="c-extraction-model",
    )
    key = extract_module.extraction_key(inventory, adapter.config)
    cache_dir = Path(adapter.config.paths.cache_dir) / "graph-extraction"
    extract_module.ExtractionCache(cache_dir).save(
        key,
        extract_module.DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(unit,),
            skipped=(skip,),
            model_ids=("c-extraction-model",),
        ),
    )
    cache_file = cache_dir / f"{key}.json"
    before = cache_file.read_bytes()

    adapter.prepare([_document()])

    assert cache_file.read_bytes() == before
    graph = adapter.artifacts.load_graph(adapter.owner_id, DIGEST)
    assert graph is not None and "Revenue" in graph
    stages = [
        event["data"]["pipeline_event"]
        for event in journal.events
        if event["event"] == "pipeline_event"
        and event["data"]["pipeline_event"].get("type") == "stage"
        and event["data"]["pipeline_event"].get("name") == "graph_extraction"
    ]
    assert len(stages) == 1
    meta = stages[0]["meta"]
    assert meta["cache_hit"] is True
    assert meta["unit_count"] == 1
    assert meta["skipped_count"] == 1
    assert meta["skipped"] == [skip]
    assert meta["call_count"] == 0
    assert meta["model_ids"] == ["c-extraction-model"]
