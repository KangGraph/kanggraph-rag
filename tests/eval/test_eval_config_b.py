"""Configuration B through the evaluator's plugin/runner boundary, with local fakes only.

Covers the shared worker inventory path (text, table and captioned figure chunks with asset IDs
and crops), hosted-vector configuration and pricing, a synthetic PDF above the private worker's
page cap, recall from the ranked retrieved list rather than citations, and resume reuse.
"""

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

from fakes import FakeBBox, FakeEmbedder, item, wide_vector_document
from kanggraph_rag.config import (
    MAX_WORKER_INDEX_BYTES,
    MAX_WORKER_PAGES,
    Config,
    ParserConfig,
    WorkerConfig,
)
from kanggraph_rag.config import load_config as load_rag_config
from kanggraph_rag.eval.config import load_config
from kanggraph_rag.eval.io import read_json
from kanggraph_rag.eval.pipelines import config_b
from kanggraph_rag.eval.pipelines.config_b import ConfigBPipeline, LocalArtifactStore
from kanggraph_rag.eval.runner import run
from kanggraph_rag.eval.schemas import Extraction
from kanggraph_rag.llm import LLMResponse
from kanggraph_rag.parsing import inventory as inventory_module
from kanggraph_rag.parsing.inventory import process_document
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.worker_storage import WorkerArtifactTooLarge
from kanggraph_rag.worker_vector import (
    WorkerVectorError,
    build_vector_artifact,
    decode_vector_artifact,
)

PAGE_COUNT = 12
PICTURE_BYTES = b"synthetic-caption-png"
FIGURE_BBOX = {"x0": 40.0, "y0": 192.0, "x1": 240.0, "y1": 492.0}
CAPTION = "Revenue chart from 3 to 9 units."


def _write_pdf(path, pages=PAGE_COUNT):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as stream:
        writer.write(stream)
    return path


def _converter(page_count=PAGE_COUNT):
    def picture(page):
        provenance = [SimpleNamespace(page_no=page, bbox=FakeBBox(40, 600, 240, 300))]

        def save(output, format=None):
            output.write(PICTURE_BYTES)

        return SimpleNamespace(
            label=SimpleNamespace(value="picture"),
            text="",
            prov=provenance,
            get_image=lambda document: SimpleNamespace(save=save),
        )

    items = [
        item("text", "beta metric table", pages=(1,)),
        item("text", "delta", pages=(2,)),
        item("text", "alpha alpha", pages=(3,)),
        item(
            "table",
            "",
            pages=(1,),
            markdown="| metric | value |\n| --- | --- |\n| revenue | 8 |",
        ),
        picture(3),
    ]
    pages = {
        page: SimpleNamespace(size=SimpleNamespace(width=612.0, height=792.0))
        for page in range(1, page_count + 1)
    }
    document = SimpleNamespace(pages=pages, iterate_items=lambda: iter((i, 0) for i in items))
    return SimpleNamespace(convert=lambda path: SimpleNamespace(document=document))


class FakeLiveExtractor:
    mode = "live"

    def __init__(self, options, root):
        pass

    def extract(self, question, response):
        return Extraction(answer="8", answer_format="Integer", raw_response=response)


class Harness:
    def __init__(self):
        self.converter_calls = 0
        self.embedded = []
        self.caption_calls = 0
        self.answer_calls = []

    def converter(self):
        converter = _converter()
        original = converter.convert

        def convert(path):
            self.converter_calls += 1
            return original(path)

        converter.convert = convert
        return converter

    def embedder(self, tracker, model):
        harness = self

        class LoggingEmbedder:
            model_name = model

            def embed(self, texts):
                texts = list(texts)
                harness.embedded.extend(texts)
                tracker.embedding_call(
                    provider="cloudflare",
                    model_requested=model,
                    model_id=model,
                    usage_raw={"prompt_tokens": 12 * len(texts)},
                    latency_s=0.001,
                )
                return FakeEmbedder().embed(texts)

        return LoggingEmbedder()

    def captioner(self, tracker):
        harness = self

        class Captioner:
            def __init__(self, config, tracker):
                self.tracker = tracker

            def complete(self, messages, *, purpose, question_id=None, attempt=1):
                harness.caption_calls += 1
                self.tracker.llm_call(
                    purpose=purpose,
                    question_id=question_id,
                    model_requested="caption-requested",
                    model_id="caption-actual",
                    usage_raw={"prompt_tokens": 50, "completion_tokens": 5},
                    latency_s=0.001,
                )
                return LLMResponse(text=CAPTION, model_id="caption-actual")

        return Captioner

    def answerer(self, tracker):
        harness = self

        class Answerer:
            def __init__(self, config, tracker):
                self.tracker = tracker

            def complete(self, messages, *, purpose, question_id=None, attempt=1):
                harness.answer_calls.append(question_id)
                match = re.search(r"\[([^]]+)\]", messages[1]["content"])
                assert match is not None
                self.tracker.llm_call(
                    purpose=purpose,
                    question_id=question_id,
                    model_requested="answer-requested",
                    model_id="answer-actual",
                    usage_raw={"prompt_tokens": 100, "completion_tokens": 10},
                    latency_s=0.002,
                )
                return LLMResponse(text=f"8 [{match[1]}]", model_id="answer-actual")

        return Answerer


def _dataset():
    def sample(number, question, page, evidence_type):
        return {
            "sample_id": f"b-{number}",
            "dataset_id": "config-b-synthetic",
            "dataset_revision": "v1",
            "source_row_id": str(number),
            "document_ids": ["doc-b"],
            "question": question,
            "reference_answer": 8,
            "answer_kind": "integer",
            "is_unanswerable": False,
            "gold_pages": [{"document_id": "doc-b", "page_number": page}],
            "evidence_types": [evidence_type],
            "evidence_status": "valid",
            "page_scope": "single",
        }

    return {
        "dataset_id": "config-b-synthetic",
        "revision": "v1",
        "source_sha256": "filled-by-loader",
        "mode": "benchmark",
        "samples": [
            sample(0, "alpha", 1, "text"),
            sample(1, "delta", 2, "table"),
            sample(2, "revenue", 3, "image"),
        ],
        "documents": [
            {
                "document_id": "doc-b",
                "pdf_path": "examples/config-b-12-page.pdf",
                "source_revision": "v1",
            }
        ],
    }


def _write_config(workspace):
    (workspace / "examples/config-b-dataset.json").write_text(
        json.dumps(_dataset()), encoding="utf-8"
    )
    _write_pdf(workspace / "examples/config-b-12-page.pdf")
    (workspace / "configs/test-config-b.toml").write_text(
        """
[llm]
model = "approved-answer-model"
api_key_env = "AI_API_KEY"
temperature = 0.0
max_output_tokens = 256

[embedding]
provider = "sentence-transformers"
model = "BAAI/bge-m3"

[vector_embedding]
provider = "cloudflare"
model = "@cf/google/embeddinggemma-2"
api_key_env = "CLOUDFLARE_API_TOKEN"
batch_size = 8

[vector_embedding.pricing]
input = 0.0017

[retrieval]
backend = "numpy"
top_k = 2
context_max_chars = 12000

[chunking]
max_chars = 1200

[parser]
provider = "docling"
ocr = false

[paths]
cache_dir = ".cache"
runs_dir = "runs"

[worker]
max_pdf_bytes = 1048576
max_pages = 20
""",
        encoding="utf-8",
    )
    (workspace / "configs/test-config-b.yaml").write_text(
        """workspace: ..
strategy: config-b
dataset:
  factory: kanggraph_rag.eval.loaders.canonical:CanonicalLoader
  options:
    source_path: examples/config-b-dataset.json
manifest_dir: data/manifests/config-b
sampling:
  size: 3
  seed: 42
pipeline:
  factory: kanggraph_rag.eval.pipelines.config_b:ConfigBPipeline
  options:
    rag_config_path: configs/test-config-b.toml
    artifact_dir: data/config-b-artifacts
extractor:
  factory: test_eval_config_b:FakeLiveExtractor
recall_k: [1, 2]
run:
  mode: live
  output_dir: runs
  max_questions: 3
  max_attempts_per_stage: 1
""",
        encoding="utf-8",
    )
    return load_config(workspace / "configs/test-config-b.yaml")[0]


def test_config_b_local_vector_store_bound_lifts_the_worker_cap(workspace):
    config = load_rag_config(Path(__file__).parents[2] / "eval/configs/config-b-eval.toml")
    document, embedder = wide_vector_document("eval", "hosted-parser-test")

    with pytest.raises(WorkerArtifactTooLarge):
        build_vector_artifact(document, config, embedder)
    artifact = build_vector_artifact(document, config, embedder, config_b._VECTOR_LIMIT)
    size = len(artifact.encode("utf-8"))
    assert MAX_WORKER_INDEX_BYTES < size <= config_b._VECTOR_LIMIT
    assert decode_vector_artifact(artifact, document, config, config_b._VECTOR_LIMIT).shape == (
        len(document.chunks),
        embedder.dim,
    )
    with pytest.raises(WorkerVectorError):
        decode_vector_artifact(artifact, document, config)

    root = workspace / "artifacts"
    lifted = LocalArtifactStore(root, max_vector_bytes=config_b._VECTOR_LIMIT)
    lifted.save_vectors("eval", document.document_id, artifact)
    assert lifted.load_vectors("eval", document.document_id) == artifact
    default = LocalArtifactStore(root)
    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        default.load_vectors("eval", document.document_id)
    with pytest.raises(WorkerArtifactTooLarge, match="size limit"):
        default.save_vectors("eval", document.document_id, artifact)

    # The adapter itself binds the lifted bound, so prepare and restore use it end to end.
    (workspace / "configs/bound.toml").write_text(
        '[vector_embedding]\nprovider = "cloudflare"\nmodel = "fake-embedder"\n', encoding="utf-8"
    )
    (workspace / "data/artifacts").mkdir(parents=True)
    pipeline = ConfigBPipeline(
        {"rag_config_path": "configs/bound.toml", "artifact_dir": "data/artifacts"}, workspace
    )
    pipeline.bind_tracker(
        SimpleNamespace(path=workspace / "runs/bound.ndjson", events=[]),
        run_id="bound",
        strategy="config-b",
    )
    assert pipeline.artifacts.max_vector_bytes == config_b._VECTOR_LIMIT


@pytest.fixture
def config_b_run(workspace, monkeypatch):
    config = _write_config(workspace)
    harness = Harness()
    monkeypatch.setattr(inventory_module, "build_converter", lambda config: harness.converter())
    monkeypatch.setattr(
        inventory_module,
        "OpenAICompatibleClient",
        lambda config, tracker: harness.captioner(tracker)(config, tracker),
    )
    monkeypatch.setattr(
        config_b,
        "load_embedder",
        lambda config, tracker: harness.embedder(tracker, config.model),
    )
    monkeypatch.setattr(
        config_b,
        "OpenAICompatibleClient",
        lambda config, tracker: harness.answerer(tracker)(config, tracker),
    )
    return config, workspace, harness


def _events(directory):
    return [json.loads(line) for line in (directory / "tracker.jsonl").read_text().splitlines()]


def test_config_b_run_uses_shared_evidence_hosted_vectors_and_worker_ranking(config_b_run):
    config, workspace, harness = config_b_run
    directory, metrics = run(config, workspace, run_id="config-b")

    assert harness.converter_calls == 1
    assert harness.caption_calls == 1
    assert metrics["status"] == "complete"
    assert metrics["strategy"] == "config-b"
    assert metrics["pipeline_metadata"]["strategy"] == "config-b"
    # The synthetic document is longer than the private worker's 10-page demo cap.
    manifest = read_json(directory / "manifest.json")
    assert manifest["dataset"]["documents"][0]["page_count"] == PAGE_COUNT

    # Document and query prefixes come from the shared B path, not a local copy.
    document_texts = [text for text in harness.embedded if text.startswith("title: ")]
    assert all(text.startswith("title: config-b-12-page.pdf | text: ") for text in document_texts)
    assert any(CAPTION in text for text in document_texts)
    assert any("| revenue | 8 |" in text for text in document_texts)
    query_texts = [text for text in harness.embedded if text.startswith("task: ")]
    assert sorted(query_texts) == [
        "task: search result | query: alpha",
        "task: search result | query: delta",
        "task: search result | query: revenue",
    ]

    events = _events(directory)
    outputs = {e["sample_id"]: e["data"]["output"] for e in events if e["event"] == "pipeline_done"}
    b0, b2 = outputs["b-0"], outputs["b-2"]
    # Ranked retrieved pages stay distinct from what the answer model cited.
    assert [(p["document_id"], p["page_number"]) for p in b0["retrieved_pages"]] == [
        ("doc-b", 3),
        ("doc-b", 1),
    ]
    assert [(p["document_id"], p["page_number"]) for p in b0["citations"]] == [("doc-b", 3)]
    # The figure chunk carries its asset ID, crop provenance and caption into the evidence.
    figure = b2["metadata"]["retrieved_evidence"][1]
    assert figure["asset_id"] == "asset-0002"
    assert figure["bbox"] == FIGURE_BBOX
    assert figure["crop_key"].endswith(f"asset-0002-{figure['image_sha256']}.png")
    # Stable worker chunk IDs use the PDF digest prefix, not the evaluator's document ID.
    assert re.fullmatch(r"[0-9a-f]{12}-p3-1", figure["chunk_id"])
    assert b2["metadata"]["retrieved_evidence"][0]["asset_id"] == "asset-0001"
    assert b2["metadata"]["model_id"] == "answer-actual"
    assert b2["metadata"]["context_max_chars"] == 12000
    assert b2["timings_ms"]["retrieve"] > 0

    # Recall@k uses the ranked retrieved list: gold pages 1/2/3 are all inside their top 2,
    # while the citation-only top 2 would score 1/3.
    assert metrics["overall"]["page_recall"]["2"]["value"] == 1.0
    assert metrics["overall"]["page_recall"]["1"]["value"] == pytest.approx(1 / 3)
    embedding_usage = (
        next(
            e["data"]["usage"][0]
            for e in events
            if e["event"] == "pipeline_event"
            and e["data"]["pipeline_event"]["type"] == "embedding_call"
        )
        if any(
            e["event"] == "pipeline_event"
            and e["data"]["pipeline_event"]["type"] == "embedding_call"
            for e in events
        )
        else None
    )
    assert embedding_usage is not None
    assert embedding_usage["provider"] == "cloudflare"
    assert embedding_usage["model"] == "@cf/google/embeddinggemma-2"
    assert embedding_usage["cost_basis"] == "token_rates"
    assert embedding_usage["cost_usd"] == pytest.approx(12 * 5 * 0.0017 / 1_000_000)

    # Hosted Cloudflare embedding cost is priced; the unpriced caption call keeps costs honest.
    cost = metrics["cost"]
    assert cost["by_stage"]["retrieval"]["known_cost_usd"] == pytest.approx(3 * 12 * 0.0017 / 1e6)
    assert cost["by_stage"]["preparation"]["known_cost_usd"] == pytest.approx(60 * 0.0017 / 1e6)
    assert cost["by_stage"]["preparation"]["unknown_calls"] == 1
    assert cost["total_cost_usd"] is None
    assert {
        "provider": "cloudflare",
        "requested": "@cf/google/embeddinggemma-2",
        "reported": "@cf/google/embeddinggemma-2",
    } in cost["models"]


def test_config_b_resume_reuses_inventory_and_vectors_without_provider_calls(config_b_run):
    config, workspace, harness = config_b_run

    def interrupt(stage):
        if stage == "pipeline_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="config-b-resume", _checkpoint=interrupt)
    assert harness.converter_calls == 1
    assert harness.caption_calls == 1
    assert len(harness.answer_calls) == 1
    prepared_documents = [text for text in harness.embedded if text.startswith("title: ")]
    assert len(prepared_documents) == 5

    _, metrics = run(config, workspace, resume="config-b-resume")
    assert metrics["overall"]["completed"] == 3
    assert harness.converter_calls == 1
    assert harness.caption_calls == 1
    assert [text for text in harness.embedded if text.startswith("title: ")] == prepared_documents
    assert harness.answer_calls == ["b-0", "b-1", "b-2"]


def test_identical_preparation_identity_reuses_artifacts_across_run_ids(config_b_run):
    config, workspace, harness = config_b_run

    def interrupt(stage):
        if stage == "pipeline_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="scoped-a", _checkpoint=interrupt)
    assert harness.caption_calls == 1
    first_run_documents = [text for text in harness.embedded if text.startswith("title: ")]
    assert len(first_run_documents) == 5

    # A fresh run ID with an unchanged preparation identity reuses the paid captions, crops and
    # vectors: no caption or embedding call, and the questions still complete.
    _, metrics = run(config, workspace, run_id="scoped-b")
    assert metrics["overall"]["completed"] == 3
    assert harness.caption_calls == 1
    assert [text for text in harness.embedded if text.startswith("title: ")] == first_run_documents

    # Resume of the same run ID still reopens those artifacts without preparation calls.
    _, resumed = run(config, workspace, resume="scoped-a")
    assert resumed["overall"]["completed"] == 3
    assert harness.caption_calls == 1
    scopes = sorted(path.name for path in (workspace / "data/config-b-artifacts").iterdir())
    assert len(scopes) == 1
    assert scopes[0].startswith("prep-")


def test_preparation_identity_forks_on_manifest_caption_temperature_or_embedding_model():
    root = Path(__file__).parents[2]
    config = load_rag_config(root / "eval/configs/config-b-eval.toml")
    scope = config_b._preparation_scope(config_b._preparation_identity(config, "manifest-hash"))

    assert (
        config_b._preparation_scope(config_b._preparation_identity(config, "manifest-hash"))
        == scope
    )
    altered = {
        "manifest": config_b._preparation_identity(config, "other-manifest"),
        "llm provider": config_b._preparation_identity(
            replace(config, llm=replace(config.llm, provider="opencode-go")),
            "manifest-hash",
        ),
        "llm endpoint": config_b._preparation_identity(
            replace(
                config,
                llm=replace(config.llm, base_url="https://opencode.ai/inference/go/openai/v1"),
            ),
            "manifest-hash",
        ),
        "caption temperature": config_b._preparation_identity(
            replace(config, asset_caption=replace(config.asset_caption, temperature=0.5)),
            "manifest-hash",
        ),
        "embedding model": config_b._preparation_identity(
            replace(
                config,
                vector_embedding=replace(config.vector_embedding, model="@cf/google/other-model"),
            ),
            "manifest-hash",
        ),
    }
    for change, identity in altered.items():
        assert config_b._preparation_scope(identity) != scope, change


def test_preparation_identity_ignores_prices_and_timeouts():
    """Learning what a call costs must not force re-preparing the documents."""
    root = Path(__file__).parents[2]
    config = load_rag_config(root / "eval/configs/config-b-eval.toml")
    scope = config_b._preparation_scope(config_b._preparation_identity(config, "manifest-hash"))

    priced = replace(
        config,
        llm=replace(config.llm, pricing=replace(config.llm.pricing, input=99.0, output=99.0)),
        asset_caption=replace(config.asset_caption, timeout_s=5.0),
    )
    repriced = config_b._preparation_identity(priced, "manifest-hash")
    assert config_b._preparation_scope(repriced) == scope


def test_config_b_resume_fails_closed_when_vectors_are_missing(config_b_run):
    config, workspace, harness = config_b_run

    def interrupt(stage):
        if stage == "pipeline_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="config-b-missing", _checkpoint=interrupt)
    for vector_file in (workspace / "data/config-b-artifacts").rglob("vectors.json"):
        vector_file.unlink()
    with pytest.raises(ValueError, match="document vectors missing"):
        run(config, workspace, resume="config-b-missing")
    assert harness.converter_calls == 1
    assert harness.caption_calls == 1


def test_in_process_inventory_needs_an_explicit_worker_limit_lift(tmp_path, monkeypatch):
    page_count = MAX_WORKER_PAGES + 1
    pdf = _write_pdf(tmp_path / "bounded.pdf", pages=page_count)
    monkeypatch.setattr(inventory_module, "build_converter", lambda config: _converter(page_count))
    harness = Harness()
    monkeypatch.setattr(
        inventory_module,
        "OpenAICompatibleClient",
        lambda config, tracker: harness.captioner(tracker)(config, tracker),
    )
    config = Config(
        parser=ParserConfig(provider="docling"),
        worker=WorkerConfig(max_pdf_bytes=8 * 1024 * 1024, max_pages=MAX_WORKER_PAGES + 10),
    )
    store = LocalArtifactStore(tmp_path / "artifacts")
    with Tracker.create(tmp_path / "runs") as tracker:
        with pytest.raises(ValueError, match="page limit"):
            process_document(pdf, "eval", config, tracker=tracker, store=store)
        inventory = process_document(
            pdf, "eval", config, tracker=tracker, store=store, enforce_worker_limits=False
        )
    assert inventory.num_pages == page_count
    assert harness.caption_calls == 1


def test_config_b_profile_keeps_worker_answer_settings_and_its_own_caption_budget():
    root = Path(__file__).parents[2]
    benchmark = load_rag_config(root / "eval/configs/config-b-eval.toml")
    worker = load_rag_config(root / "kanggraph-rag.worker-glm-5.3-flash.toml")
    # B and C share the private worker's answer model and sampling width, frozen in this file;
    # temperature differs deliberately because the benchmark samples deterministically.
    assert benchmark.llm.model == worker.llm.model
    assert benchmark.llm.max_output_tokens == worker.llm.max_output_tokens
    assert benchmark.llm.extra_body == worker.llm.extra_body
    # The worker prefers the router-reported USD cost; the eval profile keeps its own policy.
    assert worker.llm.reported_cost_policy == "usd_verified"
    assert benchmark.llm.reported_cost_policy == "unknown"
    assert benchmark.llm == replace(worker.llm, temperature=0.0, reported_cost_policy="unknown")
    # The deployed worker logs cost from these same published rates.
    assert worker.llm.pricing == benchmark.llm.pricing
    assert benchmark.llm.model == "z-ai/glm-5.3-flash"
    assert benchmark.llm.temperature == 0.0
    assert benchmark.llm.max_output_tokens == 2048
    # Rates come from the router's published price list, in USD per 1M tokens.
    assert benchmark.llm.pricing.input == 0.01
    assert benchmark.llm.pricing.output == 0.125
    assert benchmark.llm.pricing.cached_input == 0.002
    # Captions differ deliberately: GLM-5.3-Flash cannot disable reasoning, so the worker's
    # thinking switch is ignored and B uses the documented lowest depth with its own budget.
    assert benchmark.asset_caption.extra_body == {"reasoning_effort": "low"}
    # A heavy real crop spent 4096 tokens entirely on reasoning and returned no caption, so the
    # benchmark budget must exceed what reasoning alone can consume.
    assert benchmark.asset_caption.max_output_tokens == 8192
    # Captions are deterministic in the benchmark; the worker keeps its own sampling settings.
    assert benchmark.asset_caption.temperature == 0.0
    assert worker.asset_caption.temperature is None
    assert worker.asset_caption.extra_body == {"thinking": {"type": "disabled"}}
    # The evaluation parser stays the explicit local Docling path.
    assert benchmark.parser.provider == "docling"
    assert benchmark.parser.ocr is False
    assert benchmark.vector_embedding.provider == "cloudflare"
    assert benchmark.vector_embedding.model == worker.vector_embedding.model
    assert benchmark.vector_embedding.pricing == worker.vector_embedding.pricing
    assert benchmark.retrieval.top_k == 5
    assert benchmark.retrieval.context_max_chars == 12000
    smoke, _ = load_config(root / "eval/configs/mmlongbench-doc-config-b.yaml")
    assert smoke.pipeline is not None
    assert smoke.pipeline.options["rag_config_path"] == "configs/config-b-eval.toml"
    # The extractor is KAN-11's separate calibrated model, not the answer/caption model.
    assert smoke.extractor is not None
    assert smoke.extractor.options["model"] == "deepseek-ai/deepseek-v4.1-flash"
    assert smoke.extractor.options["model"] != benchmark.llm.model
    assert smoke.run.max_questions == 20


def test_b_profiles_give_the_extractor_room_for_reasoning_and_the_reply():
    root = Path(__file__).parents[2]
    profiles = [
        load_config(root / "eval/configs/mmlongbench-doc-config-b.yaml")[0],
        load_config(root / "eval/configs/mmlongbench-doc-config-b-full.yaml")[0],
    ]
    for profile in profiles:
        assert profile.extractor is not None
        parameters = profile.extractor.options["request_parameters"]
        # Run 08 lost 10 of 200 questions to replies truncated at 256, because the model's
        # reasoning alone filled that cap before the two-field reply was written. The cap is a
        # ceiling rather than a charge, so it must fit reasoning plus the reply.
        assert parameters["max_tokens"] == 2048
        assert parameters["temperature"] == 0


def test_preparation_scope_is_a_stable_path_safe_name_for_the_identity():
    root = Path(__file__).parents[2]
    config = load_rag_config(root / "eval/configs/config-b-eval.toml")
    identity = config_b._preparation_identity(config, "manifest-hash")
    scope = config_b._preparation_scope(identity)

    assert scope == config_b._preparation_scope(
        config_b._preparation_identity(config, "manifest-hash")
    )
    # The name comes only from the identity digest, so it is path-safe and carries no run ID.
    assert re.fullmatch(r"prep-[0-9a-f]{16}", scope)


def test_config_b_refuses_a_local_embedding_profile(workspace):
    (workspace / "configs/local-vector.toml").write_text(
        '[vector_embedding]\nprovider = "sentence-transformers"\nmodel = "BAAI/bge-m3"\n',
        encoding="utf-8",
    )
    (workspace / "data/artifacts").mkdir(parents=True)
    with pytest.raises(ValueError, match="Cloudflare embedding provider"):
        ConfigBPipeline(
            {
                "rag_config_path": "configs/local-vector.toml",
                "artifact_dir": "data/artifacts",
            },
            workspace,
        )


def test_config_b_preparation_skips_a_truncated_empty_caption_and_counts_it(
    config_b_run, monkeypatch
):
    config, workspace, harness = config_b_run

    class TruncatedCaptioner:
        """The full-05 failure: the whole caption budget went to reasoning, no text came back."""

        def __init__(self, config, tracker):
            self.tracker = tracker

        def complete(self, messages, *, purpose, question_id=None, attempt=1):
            harness.caption_calls += 1
            self.tracker.llm_call(
                purpose=purpose,
                question_id=question_id,
                model_requested="caption-requested",
                model_id="caption-actual",
                usage_raw={
                    "prompt_tokens": 1195,
                    "completion_tokens": 8191,
                    "completion_tokens_details": {"reasoning_tokens": 8191},
                },
                latency_s=0.001,
            )
            return LLMResponse(
                text="",
                model_id="caption-actual",
                finish_reason="length",
                usage={
                    "prompt_tokens": 1195,
                    "completion_tokens": 8191,
                    "completion_tokens_details": {"reasoning_tokens": 8191},
                },
            )

    monkeypatch.setattr(
        inventory_module,
        "OpenAICompatibleClient",
        lambda config, tracker: TruncatedCaptioner(config, tracker),
    )

    # The evaluation adapter opts in, so the document prepares instead of aborting the run.
    directory, metrics = run(config, workspace, run_id="truncated-caption")
    assert metrics["status"] == "complete"
    assert harness.caption_calls == 1

    stage = next(
        event["data"]["pipeline_event"]
        for event in _events(directory)
        if event["event"] == "pipeline_event"
        and event["data"]["pipeline_event"]["type"] == "stage"
        and event["data"]["pipeline_event"]["name"] == "asset_inventory"
    )
    assert stage["status"] == "ok"
    assert stage["meta"]["skipped_caption_count"] == 1
    assert stage["meta"]["skipped_captions"] == [
        "asset-0002 page 3: Caption provider returned an empty caption, output truncated "
        "(finish_reason=length, reasoning_tokens=8191, content_chars=0)"
    ]
    # The figure kept its asset and lost only its caption; the run was still charged for the call.
    assert stage["meta"]["asset_count"] == 2
    assert stage["meta"]["caption_count"] == 0
    assert stage["meta"]["caption_reported_cost"] is None
    assert stage["meta"]["caption_cost_usd"] is None  # this profile prices no caption tokens
