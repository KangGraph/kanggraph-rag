"""Exercise index_pdf -> ask -> extraction -> report using local fakes only."""

import json
import re
from types import SimpleNamespace

import pytest

from fakes import FakeConverter, FakeEmbedder, item
from kanggraph_rag import pipeline
from kanggraph_rag.eval.config import PluginConfig
from kanggraph_rag.eval.io import read_json, write_json
from kanggraph_rag.eval.metrics import costs
from kanggraph_rag.eval.pipelines import rag
from kanggraph_rag.eval.pipelines.rag_tracker import JournalTracker
from kanggraph_rag.eval.runner import run
from kanggraph_rag.eval.schemas import Extraction, Usage
from kanggraph_rag.eval.tracker import Tracker
from kanggraph_rag.llm import LLMResponse
from kanggraph_rag.parsing import docling_parser
from kanggraph_rag.types import Chunk, RetrievedChunk


class FakeLiveExtractor:
    mode = "live"

    def __init__(self, options, root):
        pass

    def extract(self, question, response):
        return Extraction(answer="8", answer_format="Integer", raw_response=response)


def fixed_retriever(*, index, config, tracker, options):
    class Fixed:
        def retrieve(self, question, *, question_id=None):
            with tracker.stage("retrieve", question_id=question_id):
                return [
                    RetrievedChunk(chunk=c, score=1 / (i + 1), rank=i + 1)
                    for i, c in enumerate(index.chunks)
                ]

    return Fixed()


@pytest.fixture
def live_setup(config, workspace, dataset, monkeypatch):
    source_path = workspace / "examples/dataset.json"
    source = read_json(source_path)
    source["mode"] = "benchmark"
    write_json(source_path, source)
    config.run.mode = "live"
    config.run.max_attempts_per_stage = 1
    config.run.max_questions = 2
    config.pipeline = PluginConfig(
        factory="kanggraph_rag.eval.pipelines.rag:RagPipeline",
        options={"rag_config_path": "configs/test-rag.toml"},
    )
    config.extractor = PluginConfig(factory="test_eval_rag:FakeLiveExtractor")
    config.strategy = "vector"
    (workspace / "configs/test-rag.toml").write_text(
        "[llm.pricing]\ninput=1.0\noutput=2.0\ncached_input=0.5\n[retrieval]\ntop_k=5\n"
    )
    converter = FakeConverter(
        [
            item("text", "apples eight", pages=(1,)),
            item("table", "", pages=(1,), markdown="apples 8"),
            item("text", "oranges", pages=(2,)),
            item("text", "pears", pages=(3,)),
        ],
        pages=dataset.documents[0].page_count,
    )
    embedder = FakeEmbedder()
    monkeypatch.setattr(docling_parser, "build_converter", lambda config: converter)
    monkeypatch.setattr(pipeline, "load_embedder", lambda config, tracker: embedder)
    monkeypatch.setattr(rag, "load_embedder", lambda config, tracker: embedder)
    clients, calls = [], []

    class LoggingLLM:
        def __init__(self, config, tracker):
            self.tracker = tracker
            clients.append(self)

        def complete(self, messages, *, purpose, question_id=None, attempt=1):
            calls.append(question_id)
            self.tracker.llm_call(
                purpose=purpose,
                question_id=question_id,
                model_requested="requested-model",
                model_id="actual-model",
                usage_raw={
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
                latency_s=0.01,
            )
            match = re.search(r"\[([^]]+)\]", messages[1]["content"])
            assert match is not None
            return LLMResponse(text=f"8 [{match[1]}]", model_id="actual-model")

    monkeypatch.setattr(rag, "OpenAICompatibleClient", LoggingLLM)
    return config, workspace, converter, clients, calls


def test_direct_pipeline_keeps_one_journal_client_and_actual_model(live_setup):
    config, workspace, converter, clients, calls = live_setup
    directory, metrics = run(config, workspace, run_id="python-smoke")
    assert converter.calls == 1
    assert len(clients) == 1
    assert len(calls) == 2
    assert metrics["mode"] == "live"
    assert metrics["strategy"] == "vector"
    assert metrics["status"] == "partial"
    assert metrics["overall"]["completed"] == 2
    assert len(list((workspace / "runs").rglob("tracker.jsonl"))) == 1
    assert not list((workspace / "runs").glob("*.jsonl"))
    events = [json.loads(line) for line in (directory / "tracker.jsonl").read_text().splitlines()]
    outputs = [e["data"]["output"] for e in events if e["event"] == "pipeline_done"]
    assert outputs[0]["metadata"]["model_id"] == "actual-model"
    assert len(outputs[0]["citations"]) == 1
    assert len(outputs[0]["retrieved_pages"]) == 3
    assert metrics["cost"]["known_cost_usd"] == pytest.approx(0.00022)
    assert metrics["cost"]["by_stage"]["generation"]["calls"] == 2
    assert "Synthetic fixture verification only" not in (directory / "report.md").read_text()
    run(config, workspace, resume="python-smoke")
    assert len(calls) == 2
    assert converter.calls == 1


def test_resume_restores_index_and_does_not_repeat_answer(live_setup):
    config, workspace, converter, clients, calls = live_setup

    def interrupt(stage):
        if stage == "pipeline_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="restore", _checkpoint=interrupt)
    assert calls == ["demo-0"]
    _, metrics = run(config, workspace, resume="restore")
    assert calls == ["demo-0", "demo-1"]
    assert converter.calls == 1
    assert metrics["overall"]["completed"] == 2
    assert metrics["cost"]["by_stage"]["generation"]["calls"] == 2


def test_missing_resume_index_fails_without_new_paid_calls(live_setup):
    config, workspace, converter, clients, calls = live_setup

    def interrupt(stage):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="missing-cache", _checkpoint=interrupt)
    for meta in (workspace / ".cache/index").rglob("index.json"):
        meta.unlink()
    with pytest.raises(ValueError, match="prepared index missing"):
        run(config, workspace, resume="missing-cache")
    assert converter.calls == 1
    assert len(calls) == 1


def test_different_strategy_uses_same_contract_and_comparison_settings(live_setup):
    config, workspace, *_ = live_setup
    _, vector = run(config, workspace, run_id="vector")
    config.strategy = "test-kg"
    config.pipeline.options["retriever_factory"] = "test_eval_rag:fixed_retriever"
    _, graph = run(config, workspace, run_id="graph")
    assert graph["strategy"] == "test-kg"
    assert graph["comparison_hash"] == vector["comparison_hash"]
    assert graph["fingerprint"] != vector["fingerprint"]
    config.pipeline.options["context_max_chars"] = 6000
    _, changed = run(config, workspace, run_id="changed-budget")
    assert changed["comparison_hash"] != graph["comparison_hash"]


def test_no_silent_vector_fallback_or_paid_stage_retries(live_setup):
    config, workspace, converter, *_ = live_setup
    config.strategy = "kg"
    with pytest.raises(ValueError, match="requires a retriever_factory"):
        run(config, workspace, run_id="no-fallback")
    assert converter.calls == 0
    config.run.max_attempts_per_stage = 2
    with pytest.raises(ValueError, match="max_attempts_per_stage"):
        run(config, workspace, run_id="no-retries")


def test_resume_rejects_changed_pipeline_toml(live_setup):
    config, workspace, *_ = live_setup
    run(config, workspace, run_id="config-hash")
    path = workspace / "configs/test-rag.toml"
    path.write_text(path.read_text().replace("top_k=5", "top_k=4"))
    with pytest.raises(ValueError, match="mismatch"):
        run(config, workspace, resume="config-hash")


def test_budget_is_shared_and_rejects_foreign_chunks_before_answering():
    chunks = [
        RetrievedChunk(Chunk(f"doc-p{p}-{i}", "doc", p, "text", "x" * 20), 1, i + 1)
        for i, p in enumerate([1, 1, 2, 3, 4])
    ]
    delegate = SimpleNamespace(retrieve=lambda *args, **kwargs: chunks)
    retriever = rag.ContextRetriever(delegate, 5, 10000, "doc", 4)
    assert len(retriever.retrieve("q")) == 5
    limited = rag.ContextRetriever(delegate, 5, len(rag.prompt.format_excerpt(chunks[0])), "doc", 4)
    assert limited.retrieve("q") == chunks[:1]
    with pytest.raises(ValueError, match="outside the allowed"):
        rag.ContextRetriever(delegate, 5, 10000, "other", 4).retrieve("q")


def test_remote_parse_unknown_cost_and_embedding_attribution_survive_failure(tmp_path):
    config = rag.load_config()
    with Tracker(tmp_path / "tracker.jsonl") as journal:
        bridge = JournalTracker(journal, "cost-audit", config)
        with bridge.scope("preparation"):
            with bridge.stage("parse", provider="llamaparse", cache_hit=False):
                pass
            with bridge.stage("parse", provider="llamaparse", cache_hit=True):
                pass
        with bridge.scope("question", "q1"):
            bridge.embedding_call(
                provider="openai-compatible",
                model_requested="requested",
                model_id=None,
                usage_raw=None,
                latency_s=0.01,
                status="error",
            )
        summary = costs(journal.events, {}, "live")
        assert summary["total_cost_usd"] is None
        assert summary["by_stage"]["preparation"]["unknown_calls"] == 1
        assert summary["by_stage"]["retrieval"]["unknown_calls"] == 1
        assert bridge.usage[-1].model is None
        assert bridge.usage[-1].cached_input_tokens is None
        assert journal.events[-1]["sample_id"] == "q1"


def test_usage_clamps_cached_tokens_above_input_tokens_instead_of_raising():
    """The exact run-08 shape: one answer usage row reported more cached than input tokens."""
    usage = Usage(
        call_id="run:pipeline:1",
        stage="generation",
        provider="https://router.invalid/v1",
        model="reported",
        input_tokens=900,
        cached_input_tokens=1024,
        output_tokens=40,
    )
    assert (usage.input_tokens, usage.cached_input_tokens) == (900, 900)
    # Consistent numbers are never reduced: the clamp touches the cached count only.
    consistent = usage.model_copy(update={"cached_input_tokens": 100})
    assert (consistent.input_tokens, consistent.cached_input_tokens) == (900, 100)
    uncached = usage.model_copy(update={"cached_input_tokens": None})
    assert (uncached.input_tokens, uncached.cached_input_tokens) == (900, None)


def test_the_journal_records_the_clamped_cached_count_and_the_reported_one(tmp_path):
    config = rag.load_config()
    raw = {
        "prompt_tokens": 900,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 1024},
    }
    with Tracker(tmp_path / "tracker.jsonl") as journal:
        bridge = JournalTracker(journal, "usage-clamp", config)
        with bridge.scope("question", "q1"):
            bridge.llm_call(
                purpose="answer",
                model_requested="requested",
                model_id="reported",
                usage_raw=raw,
                latency_s=0.01,
            )
        usage = bridge.usage[-1]
        assert (usage.input_tokens, usage.cached_input_tokens) == (900, 900)
        event = journal.events[-1]["data"]["pipeline_event"]
        assert event["cached_tokens"] == 900
        # The provider's own report stays visible next to the clamped count.
        assert event["usage_raw"]["cached_tokens_clamped"] == 1024
        assert event["usage_raw"]["prompt_tokens_details"] == {"cached_tokens": 1024}
