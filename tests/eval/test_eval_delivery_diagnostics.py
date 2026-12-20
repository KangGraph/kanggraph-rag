"""Offline adapter checks for bounded candidate and context-delivery diagnostics."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from fakes import FakeEmbedder, FakeLLM
from kanggraph_rag.config import Config, GraphConfig, RetrievalConfig
from kanggraph_rag.eval.pipelines import config_b, config_c
from kanggraph_rag.eval.pipelines.config_b import ConfigBPipeline
from kanggraph_rag.eval.pipelines.config_c import ConfigCPipeline
from kanggraph_rag.eval.pipelines.config_hybrid import ConfigHybridPipeline
from kanggraph_rag.eval.pipelines.rag import ContextRetriever
from kanggraph_rag.eval.schemas import Document, PipelineRequest
from kanggraph_rag.graph.extract import DocumentExtraction
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.pipeline import prepare_answer
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    Chunk,
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    InventoryTextBlock,
    RetrievedChunk,
    StructuredTable,
)
from kanggraph_rag.worker_storage import WorkerArtifactTooLarge

EXPIRY = datetime(2030, 1, 1, tzinfo=UTC)


class MemoryJournal:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.events = []

    def append(self, event_type, question_id=None, **payload):
        self.events.append({"type": event_type, "question_id": question_id, **payload})


def _text_page(number: int, text: str) -> InventoryPage:
    return InventoryPage(
        page_number=number,
        width_points=612.0,
        height_points=792.0,
        markdown=text,
        blocks=[
            InventoryTextBlock(
                kind="text",
                text=text,
                bbox=InventoryBBox(x0=20.0, y0=20.0, x1=500.0, y1=120.0),
            )
        ],
    )


def _inventory(source: bytes, filename: str, pages, assets=(), parser_identity="test-parser"):
    digest = hashlib.sha256(source).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename=filename,
        num_pages=len(pages),
        parser_identity=parser_identity,
        expires_at=EXPIRY,
        pages=list(pages),
        assets=list(assets),
    )


def _document(document_id: str, pdf: str, inventory: DocumentInventory) -> Document:
    return Document(
        document_id=document_id,
        pdf_path=pdf,
        source_revision="v1",
        sha256=inventory.sha256,
        page_count=inventory.num_pages,
    )


def _bind(adapter, workspace: Path, strategy: str, run_id: str):
    journal = MemoryJournal(workspace / "runs" / f"{run_id}.ndjson")
    adapter.bind_tracker(journal, run_id=run_id, strategy=strategy, manifest_hash="manifest-hash")
    return journal


def _c_inventory(
    source: bytes, filename: str, config, *, extra_page: bool = False
) -> DocumentInventory:
    table_text = "| metric | value |\n| --- | --- |\n| revenue | 8 |"
    table = DocumentAsset(
        asset_id="asset-0001",
        type="table",
        page_number=1,
        bbox=InventoryBBox(x0=40.0, y0=200.0, x1=500.0, y1=400.0),
        source_caption="Table 1: revenue per quarter",
        table=StructuredTable(rows=[["metric", "value"], ["revenue", "8"]], markdown=table_text),
    )
    figure = DocumentAsset(
        asset_id="asset-0002",
        type="figure",
        page_number=1,
        bbox=InventoryBBox(x0=40.0, y0=420.0, x1=500.0, y1=700.0),
        source_caption="Figure 1: revenue chart",
        caption="A revenue chart from 3 to 9 units.",
    )
    pages = [
        InventoryPage(
            page_number=1,
            width_points=612.0,
            height_points=792.0,
            markdown="Revenue grows over the year.",
            blocks=[
                InventoryTextBlock(
                    kind="text",
                    text="Revenue grows over the year.",
                    bbox=InventoryBBox(x0=20.0, y0=20.0, x1=500.0, y1=100.0),
                )
            ],
        )
    ]
    if extra_page:
        pages.append(
            InventoryPage(
                page_number=2,
                width_points=612.0,
                height_points=792.0,
                markdown="Revenue chart or table shows growth on page two.",
                blocks=[
                    InventoryTextBlock(
                        kind="text",
                        text="Revenue chart or table shows growth on page two.",
                        bbox=InventoryBBox(x0=20.0, y0=20.0, x1=500.0, y1=100.0),
                    )
                ],
            )
        )
    return _inventory(
        source,
        filename,
        pages,
        [table, figure],
        parser_identity=_inventory_parser_identity(config),
    )


def _install_c_fakes(monkeypatch, source: bytes, filename: str, *, extra_page: bool = False):
    def process(path, owner_id, config, *, tracker, store, **kwargs):
        inventory = _c_inventory(source, filename, config, extra_page=extra_page)
        crops = {"asset-0002": (b"SECRETCROPBYTES", "image/png")}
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
        lambda config, tracker: FakeLLM(text="Revenue is 8.", model_id="fake-answer"),
    )
    monkeypatch.setattr(config_b, "load_embedder", lambda config, tracker: FakeEmbedder())


def test_config_b_adapter_records_vector_depth_and_budget_delivery(workspace, monkeypatch):
    source = b"%PDF-synthetic-b-delivery"
    (workspace / "b.pdf").write_bytes(source)
    inventory = _inventory(
        source,
        "b.pdf",
        [
            _text_page(page, f"Page {page} shuttle target " + ("detail " * 80))
            for page in range(1, 7)
        ],
    )
    monkeypatch.setattr(config_b, "process_document", lambda *args, **kwargs: inventory)
    monkeypatch.setattr(config_b, "load_embedder", lambda config, tracker: FakeEmbedder())
    monkeypatch.setattr(
        config_b,
        "OpenAICompatibleClient",
        lambda config, tracker: FakeLLM(text="8", model_id="fake-answer"),
    )
    profile = (workspace / "configs/config-b-eval.toml").read_text(encoding="utf-8")
    (workspace / "configs/test-b-delivery.toml").write_text(
        profile.replace("context_max_chars = 12000", "context_max_chars = 700"),
        encoding="utf-8",
    )
    adapter = ConfigBPipeline(
        {"rag_config_path": "configs/test-b-delivery.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )
    _bind(adapter, workspace, "config-b", "b-delivery")
    document = _document("doc-b", "b.pdf", inventory)
    adapter.prepare([document])

    result = adapter.answer(
        PipelineRequest(sample_id="b-q1", question="shuttle target", documents=[document])
    )

    metadata = result.metadata
    retrieval = metadata["retrieval_trace"]
    assert retrieval["method"] == "vector"
    assert retrieval["chunks_total"] == 6
    assert [entry["rank"] for entry in retrieval["candidates"]] == [1, 2, 3, 4, 5, 6]
    assert retrieval["beyond_top_k"] is True
    assert retrieval["candidate_limit"] == 6
    assert retrieval["truncated"] is False
    delivery = metadata["context_delivery"]
    assert delivery["budget"] == {
        "max_context_chars": 700,
        "query_excerpt": False,
        "applied": True,
    }
    assert delivery["pre_budget_count"] == 5
    assert len(delivery["pre_budget_chunk_ids"]) == 5
    assert delivery["post_budget_chunk_ids"] == [
        entry["chunk_id"] for entry in metadata["retrieved_evidence"]
    ]
    assert any(row["status"] in {"dropped", "shortened"} for row in delivery["chunks"])
    assert metadata["answer_context_image_ids"] == []
    assert delivery["images"]["provided_count"] == 0


def test_config_c_adapter_records_kg_limits_selection_and_image_traces(workspace, monkeypatch):
    source = b"%PDF-synthetic-c-delivery"
    (workspace / "c.pdf").write_bytes(source)
    _install_c_fakes(monkeypatch, source, "c.pdf")
    profile = (workspace / "configs/config-c-eval.toml").read_text(encoding="utf-8")
    (workspace / "configs/test-c-delivery.toml").write_text(
        profile.replace('question_analysis = "llm"', 'question_analysis = "deterministic"'),
        encoding="utf-8",
    )
    adapter = ConfigCPipeline(
        {"rag_config_path": "configs/test-c-delivery.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )
    _bind(adapter, workspace, "config-c", "c-delivery")
    inventory = _c_inventory(source, "c.pdf", adapter.config)
    document = _document("doc-c", "c.pdf", inventory)
    adapter.prepare([document])

    result = adapter.answer(
        PipelineRequest(
            sample_id="c-q1",
            question="Which revenue chart or table shows growth?",
            documents=[document],
        )
    )

    metadata = result.metadata
    trace = metadata["kg_trace"]
    assert trace["limits"]["top_k"] == 5
    assert trace["seed_sources"]["keyword"]["seed_cap"] == 12
    assert "candidates" in trace["seed_sources"]["keyword"]
    assert "candidate_count" in trace["context_selection"]
    assert trace["expansion_cutoff"]["node_cap"] == 40
    assert "refused_count" in trace["expansion_cutoff"]
    image_trace = metadata["answer_context_image_trace"]
    assert image_trace["cap"] == 3
    assert "candidate_chunk_ids" in image_trace
    delivery = metadata["context_delivery"]
    assert delivery["budget"]["max_context_chars"] == 12000
    assert metadata["answer_context_image_ids"] == delivery["images"]["attached_chunk_ids"]
    assert "SECRETCROPBYTES" not in str(metadata)


def test_config_c_tiny_budget_reports_dropped_context_and_no_images(workspace, monkeypatch):
    source = b"%PDF-synthetic-c-delivery"
    (workspace / "c.pdf").write_bytes(source)
    _install_c_fakes(monkeypatch, source, "c.pdf")
    profile = (workspace / "configs/config-c-eval.toml").read_text(encoding="utf-8")
    (workspace / "configs/test-c-tiny.toml").write_text(
        profile.replace('question_analysis = "llm"', 'question_analysis = "deterministic"').replace(
            "context_max_chars = 12000", "context_max_chars = 1"
        ),
        encoding="utf-8",
    )
    adapter = ConfigCPipeline(
        {"rag_config_path": "configs/test-c-tiny.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )
    _bind(adapter, workspace, "config-c", "c-tiny")
    inventory = _c_inventory(source, "c.pdf", adapter.config)
    document = _document("doc-c", "c.pdf", inventory)
    adapter.prepare([document])

    result = adapter.answer(
        PipelineRequest(
            sample_id="c-q1",
            question="Which revenue chart or table shows growth?",
            documents=[document],
        )
    )

    assert result.response_text == "Not answerable"
    assert result.retrieved_pages == []
    metadata = result.metadata
    assert metadata["answer_context_images"] == 0
    assert metadata["answer_context_image_ids"] == []
    delivery = metadata["context_delivery"]
    assert delivery["post_budget_count"] == 0
    assert delivery["post_budget_chunk_ids"] == []
    assert any(row["status"] == "dropped" for row in delivery["chunks"])
    assert delivery["images"]["attached_chunk_ids"] == []
    assert delivery["images"]["dropped_chunk_ids"]
    assert metadata["answer_context_image_trace"]["dropped_by_cap_chunk_ids"] == []


def test_config_c_context_images_trace_records_cap_and_too_large_drops():
    class Assets:
        def load_bytes(self, key):
            if key == "too-big":
                raise WorkerArtifactTooLarge("too large")
            return b"image"

    assets = [
        SimpleNamespace(asset_id="asset-0001", object_key="one", content_type="image/png"),
        SimpleNamespace(asset_id="asset-0002", object_key="too-big", content_type="image/png"),
        SimpleNamespace(asset_id="asset-0003", object_key="three", content_type="image/png"),
        SimpleNamespace(asset_id="asset-0004", object_key="four", content_type="image/png"),
    ]
    chunks = [
        SimpleNamespace(id=f"d-p1-{i}", asset_id=asset.asset_id) for i, asset in enumerate(assets)
    ]
    worker = SimpleNamespace(inventory=SimpleNamespace(assets=assets), chunks=chunks)
    retrieved = [
        RetrievedChunk(Chunk(chunk.id, "d", 1, "figure", "x"), 1.0 / rank, rank)
        for rank, chunk in enumerate(chunks, start=1)
    ]
    pipeline = SimpleNamespace(
        config=Config(graph=GraphConfig(max_image_assets=2)),
        artifacts=Assets(),
    )
    trace = {}

    images = ConfigCPipeline._context_images(
        cast(Any, pipeline), retrieved, [cast(Any, worker)], trace=trace
    )

    assert [image[0] for image in images] == ["d-p1-0", "d-p1-2"]
    assert trace == {
        "cap": 2,
        "candidate_chunk_ids": ["d-p1-0", "d-p1-1", "d-p1-2", "d-p1-3"],
        "selected_chunk_ids": ["d-p1-0", "d-p1-2"],
        "dropped_by_cap_chunk_ids": ["d-p1-3"],
        "dropped_too_large_chunk_ids": ["d-p1-1"],
    }


def test_config_hybrid_adapter_records_vector_candidates_and_fusion_cutoff(workspace, monkeypatch):
    source = b"%PDF-synthetic-h-delivery"
    (workspace / "h.pdf").write_bytes(source)
    _install_c_fakes(monkeypatch, source, "h.pdf", extra_page=True)
    profile = (workspace / "configs/config-c-eval.toml").read_text(encoding="utf-8")
    (workspace / "configs/test-h-delivery.toml").write_text(
        profile.replace('question_analysis = "llm"', 'question_analysis = "deterministic"').replace(
            "top_k = 5", "top_k = 1"
        ),
        encoding="utf-8",
    )
    adapter = ConfigHybridPipeline(
        {"rag_config_path": "configs/test-h-delivery.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )
    _bind(adapter, workspace, "config-hybrid", "h-delivery")
    inventory = _c_inventory(source, "h.pdf", adapter.config, extra_page=True)
    document = _document("doc-h", "h.pdf", inventory)
    adapter.prepare([document])

    result = adapter.answer(
        PipelineRequest(
            sample_id="h-q1",
            question="Which revenue chart or table shows growth?",
            documents=[document],
        )
    )

    metadata = result.metadata
    trace = metadata["kg_trace"]
    vector = trace["vector_candidates"]
    assert vector["method"] == "vector"
    assert vector["chunks_total"] == 4
    assert len(vector["candidates"]) == 4
    assert vector["beyond_top_k"] is True
    assert trace["limits"]["top_k"] == 1
    fusion = trace["fusion"]
    assert fusion["cap"] == 1
    assert fusion["selected_chunk_ids"] == trace["context_chunk_ids"]
    assert len(fusion["ranked"]) >= 2
    assert any(
        entry["rank"] > 1 and entry["selected"] is False and entry["cutoff_reason"] == "fusion_cap"
        for entry in fusion["ranked"]
    )
    assert "context_delivery" in metadata
    assert (
        metadata["answer_context_image_ids"]
        == metadata["context_delivery"]["images"]["attached_chunk_ids"]
    )


def test_rag_context_retriever_exposes_candidates_and_merges_budget_delivery(tmp_path):
    chunks = [
        RetrievedChunk(Chunk(f"d-p1-{i}", "d", 1, "text", "x" * 100), 1.0 / (i + 1), i + 1)
        for i in range(4)
    ]

    class Delegate:
        def __init__(self):
            self.trace = {
                "method": "vector",
                "candidates": [{"chunk_id": chunks[0].chunk.id}],
            }

        def retrieve(self, question, *, question_id=None):
            return chunks

    delegate = Delegate()
    budget = len("x" * 100) + len(f"[{chunks[0].chunk.id}] (page 1, text)\n") + 1
    retriever = ContextRetriever(delegate, 2, budget, "d", 1)
    with Tracker.create(tmp_path / "runs") as tracker:
        prepared = prepare_answer(
            None,
            "question",
            config=Config(retrieval=RetrievalConfig(top_k=2)),
            tracker=tracker,
            retriever=retriever,
            images=[
                (chunks[0].chunk.id, b"SECRET", "image/png"),
                (chunks[1].chunk.id, b"SECRET", "image/png"),
            ],
        )
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    assert [item.chunk.id for item in prepared.retrieved] == [chunks[0].chunk.id]
    trace = retriever.trace
    assert trace["method"] == "context_retriever"
    assert trace["returned_count"] == 4
    assert [entry["selected_by_top_k"] for entry in trace["candidates"]] == [
        True,
        True,
        False,
        False,
    ]
    assert trace["delegate_trace"] == delegate.trace
    delivery = retriever.delivery
    assert delivery["pre_budget_chunk_ids"] == [chunks[0].chunk.id, chunks[1].chunk.id]
    assert delivery["post_budget_chunk_ids"] == [chunks[0].chunk.id]
    assert [row["status"] for row in delivery["chunks"]] == ["kept", "dropped"]
    event = next(
        event
        for event in events
        if event.get("type") == "stage" and event.get("name") == "context_delivery"
    )
    logged = event["meta"]
    assert logged["pre_budget_chunk_ids"] == [chunks[0].chunk.id, chunks[1].chunk.id]
    assert logged["post_budget_chunk_ids"] == [chunks[0].chunk.id]
    assert logged["images"]["attached_chunk_ids"] == [chunks[0].chunk.id]
    assert logged["images"]["dropped_chunk_ids"] == [chunks[1].chunk.id]
