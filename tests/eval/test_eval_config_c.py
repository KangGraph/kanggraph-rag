"""Configuration C through its adapter, with local fakes: shared preparation, graph, crops, resume.

C must reuse Configuration B's prepared scope (so no document is captioned twice), retrieve from the
graph instead of vectors, persist one graph per document, fail closed when that graph is missing on
resume, and report every setting a reader needs to see its advantages and its one context deviation.

The adapter is driven directly - ``bind_tracker``, ``prepare``, ``restore``, ``answer`` and
``describe`` - in a temporary workspace that holds copies of the real evaluation profiles, so the
same relative paths are resolved as in a run and nothing is written outside it. Every paid path is a
fake, so no call leaves the machine: extraction, question analysis and the answer model are counted,
which is what proves what a resume does and does not re-buy.
"""

import hashlib
import json
import re
import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kanggraph_rag.config import load_config as load_rag_config
from kanggraph_rag.eval.pipelines import config_b, config_c
from kanggraph_rag.eval.pipelines.config_b import ConfigBPipeline
from kanggraph_rag.eval.pipelines.config_c import ConfigCPipeline, LocalGraphStore
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.schemas import Document, PipelineRequest
from kanggraph_rag.graph import extract as extract_module
from kanggraph_rag.graph import question as question_module
from kanggraph_rag.llm import LLMResponse
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    InventoryTextBlock,
    StructuredTable,
)
from kanggraph_rag.worker_storage import (
    MAX_WORKER_GRAPH_BYTES,
    MAX_WORKER_GRAPH_TRIPLES,
    WorkerArtifactError,
    WorkerArtifactTooLarge,
)

PLATFORM = Path(__file__).parents[2] / "eval"
SOURCE = b"%PDF-synthetic-config-c"
DIGEST = hashlib.sha256(SOURCE).hexdigest()
TABLE_TEXT = "| metric | value |\n| --- | --- |\n| revenue | 8 |"
ANALYSIS = '{"entities": ["Revenue"], "aliases": [], "question_type": "chart", "relations": []}'
ENTITIES = '{"entities": [{"name": "Revenue", "confidence": 0.9}]}'


def _inventory(parser_identity: str) -> DocumentInventory:
    table = DocumentAsset(
        asset_id="asset-0001",
        type="table",
        page_number=1,
        bbox=InventoryBBox(x0=40.0, y0=200.0, x1=500.0, y1=400.0),
        source_caption="Table 1: revenue per quarter",
        table=StructuredTable(rows=[["metric", "value"], ["revenue", "8"]], markdown=TABLE_TEXT),
    )
    figure = DocumentAsset(
        asset_id="asset-0002",
        type="figure",
        page_number=1,
        bbox=InventoryBBox(x0=40.0, y0=420.0, x1=500.0, y1=700.0),
        source_caption="Figure 1: revenue chart",
        caption="A revenue chart from 3 to 9 units.",
    )
    return DocumentInventory(
        doc_id=DIGEST[:12],
        sha256=DIGEST,
        filename="config-c.pdf",
        num_pages=1,
        parser_identity=parser_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[
            InventoryPage(
                page_number=1,
                width_points=612.0,
                height_points=792.0,
                markdown="Revenue grows over the year.",
                blocks=[InventoryTextBlock(kind="text", text="Revenue grows over the year.")],
            )
        ],
        assets=[table, figure],
    )


class MemoryJournal:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.events = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def append(self, event_type, question_id=None, **payload):
        self.events.append({"type": event_type, "question_id": question_id, **payload})


class Harness:
    """Fakes for every paid path, counting what was bought."""

    def __init__(self) -> None:
        self.extractions = 0
        self.analyses = 0
        self.answer_messages: list[list[dict]] = []

    def extraction_client(self, tracker):
        harness = self

        class Extractor:
            def complete(self, messages, *, purpose, question_id=None, attempt=1):
                del messages, attempt
                harness.extractions += 1
                tracker.llm_call(
                    purpose=purpose,
                    question_id=question_id,
                    model_requested="extraction-requested",
                    model_id="extraction-actual",
                    usage_raw={"prompt_tokens": 40, "completion_tokens": 4},
                    latency_s=0.001,
                )
                return LLMResponse(text=ENTITIES, model_id="extraction-actual")

        return Extractor()

    def analysis_client(self, tracker):
        harness = self

        class Analyser:
            def complete(self, messages, *, purpose, question_id=None, attempt=1):
                del messages, attempt
                harness.analyses += 1
                tracker.llm_call(
                    purpose=purpose,
                    question_id=question_id,
                    model_requested="analysis-requested",
                    model_id="analysis-actual",
                    usage_raw={"prompt_tokens": 30, "completion_tokens": 4},
                    latency_s=0.001,
                )
                return LLMResponse(text=ANALYSIS, model_id="analysis-actual")

        return Analyser()

    def answer_client(self):
        harness = self

        class Answerer:
            def complete(self, messages, *, purpose, question_id=None, attempt=1):
                del purpose, question_id, attempt
                harness.answer_messages.append(messages)
                parts = messages[1]["content"]
                text = parts[0]["text"] if isinstance(parts, list) else parts
                cited = re.search(r"\[([^]]+)\]", text)
                assert cited is not None
                return LLMResponse(text=f"Revenue is 8 [{cited[1]}].", model_id="answer-actual")

        return Answerer()


def _workspace(tmp_path: Path) -> Path:
    """A run workspace with the real profiles copied in, plus this document's PDF."""
    (tmp_path / "configs").mkdir()
    for name in ("config-b-eval.toml", "config-c-eval.toml"):
        shutil.copyfile(PLATFORM / "configs" / name, tmp_path / "configs" / name)
    (tmp_path / "config-c.pdf").write_bytes(SOURCE)
    return tmp_path


@pytest.fixture
def harness(monkeypatch, tmp_path):
    state = Harness()
    workspace = _workspace(tmp_path)

    def process(path, owner_id, config, *, tracker, store, **kwargs):
        # The shared inventory path captions and stores crops; this fake stores the same shape
        # without a parser or a caption call, and never gives a table an image.
        del path, tracker, kwargs
        inventory = _inventory(_inventory_parser_identity(config))
        crops = {
            asset.asset_id: (b"png", "image/png")
            for asset in inventory.assets
            if asset.type != "table"
        }
        return store.save_inventory(
            owner_id, inventory.sha256, inventory.parser_identity, inventory, crops
        )

    monkeypatch.setattr(config_c, "process_document", process)
    monkeypatch.setattr(
        extract_module,
        "OpenAICompatibleClient",
        lambda config, tracker: state.extraction_client(tracker),
    )
    monkeypatch.setattr(
        question_module,
        "OpenAICompatibleClient",
        lambda config, tracker: state.analysis_client(tracker),
    )
    monkeypatch.setattr(
        config_c, "OpenAICompatibleClient", lambda config, tracker: state.answer_client()
    )
    monkeypatch.setattr(
        "kanggraph_rag.indexing.embedder.load_embedder",
        lambda *args, **kwargs: pytest.fail("Configuration C must never load an embedder"),
    )
    return state, workspace


def _document() -> Document:
    return Document(
        document_id="doc-c",
        pdf_path="config-c.pdf",
        source_revision="v1",
        sha256=DIGEST,
        page_count=1,
    )


def _question(sample_id="c-0") -> PipelineRequest:
    return PipelineRequest(
        sample_id=sample_id,
        question="Which visual shows revenue growth?",
        documents=[_document()],
    )


def pipeline(workspace, *, config_path="configs/config-c-eval.toml", artifact_dir="data/artifacts"):
    return ConfigCPipeline(
        {"rag_config_path": config_path, "artifact_dir": artifact_dir}, workspace
    )


def bind(instance, workspace, run_id="config-c"):
    journal = MemoryJournal(workspace / "runs" / f"{run_id}.ndjson")
    instance.bind_tracker(
        journal, run_id=run_id, strategy="config-c", manifest_hash="manifest-hash"
    )
    return journal


def test_config_c_shares_configuration_b_s_prepared_scope(harness):
    _state, workspace = harness
    prepared_c = pipeline(workspace)
    bind(prepared_c, workspace)
    prepared_b = ConfigBPipeline(
        {"rag_config_path": "configs/config-b-eval.toml", "artifact_dir": "data/artifacts"},
        workspace,
    )
    prepared_b.bind_tracker(
        MemoryJournal(workspace / "runs/config-b.ndjson"),
        run_id="config-b",
        strategy="config-b",
        manifest_hash="manifest-hash",
    )

    # One prepared directory for both configurations: inventories and crops are read, not re-bought.
    assert prepared_c.artifacts.root == prepared_b.artifacts.root
    assert prepared_c.artifacts.root.name.startswith("prep-")


def test_config_c_prepares_graphs_answers_with_crops_and_records_the_trace(harness):
    state, workspace = harness
    adapter = pipeline(workspace)
    journal = bind(adapter, workspace)

    adapter.prepare([_document()])
    result = adapter.answer(_question())

    graph_file = next(adapter.artifacts.root.rglob("graph.ttl"))
    assert "kg:Entity" in graph_file.read_text(encoding="utf-8")
    # One page unit and one visual unit, bought exactly once each, then one analysis call.
    assert state.extractions == 2
    assert state.analyses == 1

    assert result.retrieved_pages is not None
    pages = [(page.document_id, page.page_number) for page in result.retrieved_pages]
    assert pages == [("doc-c", 1)]
    assert [(page.document_id, page.page_number) for page in result.citations] == [("doc-c", 1)]
    assert result.metadata["model_id"] == "answer-actual"
    assert result.metadata["context_max_chars"] == 12000
    assert result.metadata["top_k_chunks"] == 5

    # The per-question trace: what the analysis named, where each seed came from, every hop, and the
    # final context by canonical chunk id.
    trace = result.metadata["kg_trace"]
    entity = f"https://kanggraph.example/id/doc/{DIGEST[:12]}/entity/revenue"
    assert trace["question_analysis"]["mode"] == "llm"
    assert trace["seeds"]["name"] == [entity]
    assert [entry["template"] for entry in trace["expansions"]][0] == "mentioned_units"
    assert trace["context_chunk_ids"] == [
        entry["chunk_id"] for entry in result.metadata["retrieved_evidence"]
    ]
    assert json.loads(json.dumps(trace))["context_chunk_ids"] == trace["context_chunk_ids"]

    # The figure excerpt and its original crop reached the answer model, named by chunk ID.
    parts = state.answer_messages[-1][1]["content"]
    assert isinstance(parts, list)
    assert {"type": "text", "text": f"[{trace['context_chunk_ids'][0]}] original image"} in parts
    assert any(part["type"] == "image_url" for part in parts)
    assert any("revenue chart" in part.get("text", "") for part in parts)
    assert journal.events


def test_config_c_caps_the_images_it_attaches(harness):
    state, workspace = harness
    profile = (PLATFORM / "configs/config-c-eval.toml").read_text(encoding="utf-8")
    (workspace / "configs/no-images.toml").write_text(
        profile.replace("max_image_assets = 3", "max_image_assets = 0"), encoding="utf-8"
    )
    adapter = pipeline(workspace, config_path="configs/no-images.toml")
    bind(adapter, workspace)

    adapter.prepare([_document()])
    result = adapter.answer(_question())

    assert result.metadata["answer_context_images"] == 0
    assert isinstance(state.answer_messages[-1][1]["content"], str)


def test_config_c_reports_zero_images_when_the_budget_drops_every_excerpt(harness):
    state, workspace = harness
    profile = (PLATFORM / "configs/config-c-eval.toml").read_text(encoding="utf-8")
    (workspace / "configs/tiny.toml").write_text(
        profile.replace("context_max_chars = 12000", "context_max_chars = 1"),
        encoding="utf-8",
    )
    adapter = pipeline(workspace, config_path="configs/tiny.toml")
    bind(adapter, workspace)

    adapter.prepare([_document()])
    result = adapter.answer(_question())

    assert result.retrieved_pages == []
    assert result.response_text == "Not answerable"
    assert result.metadata["answer_context_images"] == 0
    assert state.answer_messages == []


def test_config_c_resume_reopens_the_inventory_and_graph_without_extracting(harness):
    state, workspace = harness
    adapter = pipeline(workspace)
    bind(adapter, workspace)
    adapter.prepare([_document()])
    bought = state.extractions

    resumed = pipeline(workspace)
    bind(resumed, workspace, run_id="config-c-resume")
    resumed.restore([_document()])
    result = resumed.answer(_question())

    assert state.extractions == bought
    assert result.retrieved_pages


def test_config_c_resume_fails_closed_when_the_graph_is_missing(harness):
    state, workspace = harness
    adapter = pipeline(workspace)
    bind(adapter, workspace)
    adapter.prepare([_document()])
    for graph_file in adapter.artifacts.root.rglob("graph.ttl"):
        graph_file.unlink()

    resumed = pipeline(workspace)
    bind(resumed, workspace, run_id="config-c-missing")
    with pytest.raises(ValueError, match="document graph missing on resume"):
        resumed.restore([_document()])
    # The failure is not a quiet re-buy: nothing was extracted again.
    assert state.extractions == 2


def test_a_local_graph_store_keeps_the_bounded_atomic_write_and_path_guard(tmp_path):
    store = LocalGraphStore(tmp_path / "artifacts")
    store.save_graph("eval", DIGEST, "<https://k/a> <https://k/b> <https://k/c> .")

    assert store.load_graph("eval", DIGEST) is not None
    assert store.load_graph("eval", "0" * 64) is None
    with pytest.raises(WorkerArtifactError, match="escapes the cache directory"):
        store.load_bytes("../escape.png")


def test_a_local_graph_store_bounds_are_larger_than_the_worker_limits(tmp_path):
    # The worker caps uploads at ten pages; the benchmark's documents are hundreds of pages long,
    # so inheriting the worker's 4 MiB / 100,000-triple ceiling fails a gate on real graphs.
    store = LocalGraphStore(tmp_path / "artifacts")

    assert store.max_graph_bytes > MAX_WORKER_GRAPH_BYTES
    assert store.max_graph_triples > MAX_WORKER_GRAPH_TRIPLES


def test_a_local_graph_store_accepts_a_graph_just_over_the_worker_size_limit(tmp_path):
    triple = "<https://k/a> <https://k/b> <https://k/c> .\n"
    turtle = "# " + "z" * (MAX_WORKER_GRAPH_BYTES + 1 - len(triple)) + "\n" + triple
    assert len(turtle.encode("utf-8")) > MAX_WORKER_GRAPH_BYTES
    store = LocalGraphStore(tmp_path / "artifacts")

    store.save_graph("eval", DIGEST, turtle)

    assert store.load_graph("eval", DIGEST) == turtle


def test_a_local_graph_store_still_refuses_a_graph_over_its_own_ceiling(tmp_path):
    store = LocalGraphStore(tmp_path / "artifacts")
    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        store.save_graph("eval", DIGEST, "x" * (store.max_graph_bytes + 1))

    triples_capped = LocalGraphStore(tmp_path / "capped", max_graph_triples=0)
    with pytest.raises(WorkerArtifactTooLarge, match="triple limit"):
        triples_capped.save_graph("eval", DIGEST, "<https://k/a> <https://k/b> <https://k/c> .")


def test_config_c_describe_reports_every_field_b_reports_plus_its_differences(harness):
    _state, workspace = harness
    described_c = pipeline(workspace).describe()
    described_b = ConfigBPipeline(
        {"rag_config_path": "configs/config-b-eval.toml", "artifact_dir": "data/artifacts"},
        workspace,
    ).describe()

    assert described_c["strategy"] == "config-c"
    assert described_c["recall_k_unit"] == described_b["recall_k_unit"]
    # Shared comparison settings carry the same values, so a report can diff the two directly.
    shared = described_b["comparison_settings"]
    differences = {
        "retrieval",
        "embedding_calls",
        "extraction",
        "question_analysis",
        "answer_context_includes_images",
        "answer_context_image_cap",
        "answer_context_deviation",
        "hops",
        "max_nodes",
        "max_seeds",
        "fts_limit",
        "rerank",
    }
    assert set(described_c["comparison_settings"]) == set(shared) | differences
    for key, value in shared.items():
        assert described_c["comparison_settings"][key] == value, key
    # C's one deviation from a pure-retrieval comparison is stated, not left to be discovered.
    settings = described_c["comparison_settings"]
    assert settings["answer_context_includes_images"] is True
    assert settings["answer_context_image_cap"] == 3
    assert "B is text-only" in settings["answer_context_deviation"]
    assert settings["retrieval"] == "knowledge-graph"
    assert settings["embedding_calls"] == 0
    assert settings["question_analysis"] == "llm"
    assert settings["hops"] == 2
    assert settings["max_seeds"] == 12
    assert settings["rerank"] == "none"
    assert settings["extraction"]["max_output_tokens"] == 8192


def test_config_c_refuses_a_strategy_that_is_not_its_own(harness):
    _state, workspace = harness
    adapter = pipeline(workspace)
    with pytest.raises(ValueError, match="Configuration C requires strategy"):
        adapter.bind_tracker(
            MemoryJournal(workspace / "runs/x.ndjson"), run_id="x", strategy="config-b"
        )


def test_config_c_preparation_identity_is_b_s_and_forks_only_with_preparation():
    profile_c = load_rag_config(PLATFORM / "configs/config-c-eval.toml")
    profile_b = load_rag_config(PLATFORM / "configs/config-b-eval.toml")
    scope = config_b._preparation_scope(config_b._preparation_identity(profile_c, "m"))

    assert scope == config_b._preparation_scope(config_b._preparation_identity(profile_b, "m"))
    # A graph-only change alters retrieval, not prepared content, so it cannot fork the scope.
    graph_only = replace(profile_c, graph=replace(profile_c.graph, hops=1, max_nodes=5))
    assert config_b._preparation_scope(config_b._preparation_identity(graph_only, "m")) == scope
    # A change to what decides prepared text does fork it.
    rechunked = replace(profile_c, chunking=replace(profile_c.chunking, max_chars=800))
    assert config_b._preparation_scope(config_b._preparation_identity(rechunked, "m")) != scope


def test_frozen_inventory_is_read_only_and_scoped_to_manifest(harness, monkeypatch):
    _, workspace = harness
    original = pipeline(workspace)
    bind(original, workspace)
    original.prepare([_document()])
    frozen = {
        "parser_identity": _inventory_parser_identity(original.config),
        "source_run": "vector-baseline",
        "caption_model": "original-captioner",
        "manifest_hash": "manifest-hash",
    }
    adapter = ConfigCPipeline(
        {
            "rag_config_path": "configs/config-c-eval.toml",
            "artifact_dir": "data/artifacts",
            "frozen_inventory": frozen,
        },
        workspace,
    )
    with pytest.raises(ValueError, match="manifest mismatch"):
        adapter.bind_tracker(None, run_id="wrong", strategy="config-c", manifest_hash="different")
    bind(adapter, workspace, "frozen")
    assert adapter.artifacts.root != original.artifacts.root
    assert adapter.describe()["comparison_settings"]["frozen_inventory"] == frozen
    monkeypatch.setattr(config_c, "process_document", lambda *a, **k: pytest.fail("recaptioned"))
    with pytest.raises(ValueError, match="missing or invalid"):
        adapter._inventory(_document())
    shutil.copytree(original.artifacts.root, adapter.artifacts.root, dirs_exist_ok=True)
    adapter.prepare([_document()])
    adapter.restore([_document()])


def test_config_c_frozen_extraction_cache_reuses_residual_skip_without_model_calls(
    harness, monkeypatch
):
    state, workspace = harness
    adapter = ConfigCPipeline(
        {
            "rag_config_path": "configs/config-c-eval.toml",
            "artifact_dir": "data/artifacts",
            "frozen_extraction_cache": True,
        },
        workspace,
    )
    journal = bind(adapter, workspace, "config-c-frozen")
    inventory = _inventory(_inventory_parser_identity(adapter.config))
    skip = "asset/asset-0002 page 1: unparseable reply (residual skip)"
    unit = extract_module.UnitExtraction(
        unit="page/1",
        page=1,
        kind="text",
        excerpt="Revenue grows over the year.",
        entities=(extract_module.ExtractedEntity(name="Revenue", confidence=0.9),),
        model_id="extract-actual",
    )
    key = extract_module.extraction_key(inventory, adapter.config)
    cache_dir = Path(adapter.config.paths.cache_dir) / "graph-extraction"
    extract_module.ExtractionCache(cache_dir).save(
        key,
        extract_module.DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(unit,),
            skipped=(skip,),
            model_ids=("extract-actual",),
        ),
    )
    cache_file = cache_dir / f"{key}.json"
    before = cache_file.read_bytes()
    monkeypatch.setattr(
        extract_module,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("frozen extraction constructed a model client"),
    )

    adapter.prepare([_document()])

    assert state.extractions == 0
    assert cache_file.read_bytes() == before
    assert adapter.describe()["comparison_settings"]["extraction_cache"].startswith("frozen")
    graph = next(adapter.artifacts.root.rglob("graph.ttl")).read_text(encoding="utf-8")
    assert "Revenue" in graph
    stages = [
        event["pipeline_event"]
        for event in journal.events
        if event["type"] == "pipeline_event"
        and event["pipeline_event"].get("type") == "stage"
        and event["pipeline_event"].get("name") == "graph_extraction"
    ]
    assert len(stages) == 1
    meta = stages[0]["meta"]
    assert meta["cache_hit"] is True
    assert meta["unit_count"] == 1
    assert meta["skipped_count"] == 1
    assert meta["skipped"] == [skip]
    assert meta["call_count"] == 0
    assert meta["cost_usd"] == 0.0 and meta["reported_cost"] == 0.0
    assert meta["model_ids"] == ["extract-actual"]


def test_config_c_frozen_extraction_cache_fails_closed_when_cache_is_absent(harness):
    state, workspace = harness
    adapter = ConfigCPipeline(
        {
            "rag_config_path": "configs/config-c-eval.toml",
            "artifact_dir": "data/artifacts",
            "frozen_extraction_cache": True,
        },
        workspace,
    )
    bind(adapter, workspace, "config-c-frozen-absent")

    with pytest.raises(StageError, match="frozen graph extraction cache is missing"):
        adapter.prepare([_document()])

    assert state.extractions == 0
    cache_dir = Path(adapter.config.paths.cache_dir) / "graph-extraction"
    assert not cache_dir.exists() or not list(cache_dir.glob("*.json"))
    assert not list(adapter.artifacts.root.rglob("graph.ttl"))


def test_config_c_frozen_extraction_cache_is_an_explicit_boolean_option(harness):
    _state, workspace = harness
    with pytest.raises(ValueError, match="frozen_extraction_cache must be a boolean"):
        ConfigCPipeline(
            {
                "rag_config_path": "configs/config-c-eval.toml",
                "artifact_dir": "data/artifacts",
                "frozen_extraction_cache": "yes",
            },
            workspace,
        )
    normal = pipeline(workspace)
    assert "extraction_cache" not in normal.describe()["comparison_settings"]
