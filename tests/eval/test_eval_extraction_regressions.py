"""Runner-level extraction checks, with synthetic documents and mocked HTTP only."""

import json

import httpx
import pytest

from kanggraph_rag.eval.config import PluginConfig
from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor
from kanggraph_rag.eval.io import read_json, write_json
from kanggraph_rag.eval.pipelines.fixture import FixturePipeline
from kanggraph_rag.eval.reporting import regenerate
from kanggraph_rag.eval.runner import run
from kanggraph_rag.eval.schemas import Usage


@pytest.fixture
def extraction_run(config, workspace, monkeypatch):
    # Exercise the live runner without network or real document/model processing.
    path = workspace / "examples/dataset.json"
    source = read_json(path)
    source["mode"] = "benchmark"
    write_json(path, source)
    monkeypatch.setattr(FixturePipeline, "mode", "live")
    path = workspace / "examples/responses.json"
    responses = read_json(path)
    for sample_id, response in responses.items():
        response["usage"] = [
            Usage(
                call_id=f"answer:{sample_id}",
                stage="generation",
                provider="mock",
                model="mock-answer",
                cost_usd=0.01,
                status="reported",
            ).model_dump()
        ]
    write_json(path, responses)
    config.run.mode = "live"
    config.run.max_attempts_per_stage = 1
    config.run.max_questions = 1
    config.extractor = PluginConfig(
        factory="kanggraph_rag.eval.extraction:OpenAICompatibleExtractor",
        options={
            "model": "requested-extractor",
            "provider": "mock",
            "base_url_env": "TEST_EXTRACTOR_URL",
            "api_key_env": "TEST_EXTRACTOR_KEY",
        },
    )
    config.pricing = {
        "mock/actual-extractor": {
            "as_of": "2026-12-09",
            "input_per_million": 1,
            "output_per_million": 2,
        }
    }
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://first.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-first-key")
    state = {
        "requests": [],
        "response": {
            "model": "actual-extractor",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "choices": [{"message": {"content": "Extracted answer: 8\nAnswer format: Integer"}}],
        },
    }

    def handler(request):
        state["requests"].append(request)
        return httpx.Response(
            200,
            json={"id": f"extract-{len(state['requests'])}", **state["response"]},
        )

    original = OpenAICompatibleExtractor.__init__
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:

        def initialize(self, options, root):
            original(self, options, root, client=client)

        monkeypatch.setattr(OpenAICompatibleExtractor, "__init__", initialize)
        yield config, workspace, state


@pytest.mark.parametrize(
    "bad_usage",
    [
        {"prompt_tokens": -1, "completion_tokens": 20},
        {"prompt_tokens": 100, "completion_tokens": "twenty"},
        {"prompt_tokens": True, "completion_tokens": 20},
        # Cached tokens above input tokens is not malformed enough to fail a question: the usage
        # record clamps the cached count to the input instead (see test_eval_rag).
        {"completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 21}},
        {"prompt_tokens": 100, "prompt_tokens_details": []},
        {"completion_tokens": 20, "completion_tokens_details": "invalid"},
        [],
        "invalid",
    ],
)
def test_malformed_usage_keeps_run_cost_incomplete(extraction_run, bad_usage):
    config, workspace, state = extraction_run
    state["response"]["usage"] = bad_usage
    directory, metrics = run(config, workspace, run_id="invalid-usage")
    assert metrics["overall"]["failures"] == 1
    assert metrics["overall"]["accuracy"] == 0
    cost = metrics["cost"]
    assert cost["status"] == "incomplete"
    assert cost["total_cost_usd"] is None
    assert cost["known_cost_usd"] == pytest.approx(0.01)
    assert cost["by_stage"]["extraction"]["unknown_calls"] == 1
    events = [json.loads(line) for line in (directory / "tracker.jsonl").read_text().splitlines()]
    failure = next(e for e in events if e["event"] == "extraction_failed")
    usage = failure["data"]["usage"][0]
    assert usage["call_id"] == "mock:extract-1"
    assert usage["model"] == "actual-extractor"
    assert usage["cost_usd"] is None
    assert "synthetic-first-key" not in json.dumps(events)
    assert regenerate(directory) == metrics
    _, resumed = run(config, workspace, resume="invalid-usage")
    assert len(state["requests"]) == 1
    assert resumed["cost"] == cost


@pytest.mark.parametrize(
    "changed_url",
    [
        "https://second.invalid/v1",
        "https://first.invalid/v2",
    ],
)
def test_resume_rejects_changed_endpoint_but_allows_key_rotation(
    extraction_run,
    monkeypatch,
    changed_url,
):
    config, workspace, state = extraction_run
    config.run.max_questions = 2

    def interrupt(stage):
        if stage == "extraction_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="endpoint-check", _checkpoint=interrupt)
    assert len(state["requests"]) == 1
    directory = workspace / "runs/endpoint-check"
    tracker_path = directory / "tracker.jsonl"
    original_journal = tracker_path.read_bytes()
    first_report = read_json(directory / "metrics.json")
    monkeypatch.setenv("TEST_EXTRACTOR_URL", changed_url)
    with pytest.raises(ValueError, match="mismatch"):
        run(config, workspace, resume="endpoint-check")
    assert len(state["requests"]) == 1
    assert tracker_path.read_bytes() == original_journal
    assert read_json(directory / "metrics.json") == first_report

    # Starting a separate run is allowed, and comparison metadata distinguishes its endpoint.
    _, other = run(config, workspace, run_id="other-endpoint")
    assert other["comparison_hash"] != first_report["comparison_hash"]
    assert other["fingerprint"] != first_report["fingerprint"]
    assert other["extractor_metadata"] != first_report["extractor_metadata"]
    calls_before_resume = len(state["requests"])

    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://first.invalid/v1/")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-rotated-key")
    _, resumed = run(config, workspace, resume="endpoint-check")
    assert len(state["requests"]) == calls_before_resume + 1
    assert state["requests"][-1].headers["Authorization"] == "Bearer synthetic-rotated-key"
    assert resumed["fingerprint"] == first_report["fingerprint"]
    assert resumed["overall"]["completed"] == 2
    for path in directory.iterdir():
        content = path.read_text()
        assert "synthetic-first-key" not in content
        assert "synthetic-rotated-key" not in content
        assert "https://first.invalid" not in content


def test_extractor_description_covers_effective_settings_without_secrets(
    extraction_run,
    monkeypatch,
):
    config, workspace, _ = extraction_run
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://user:secret@first.invalid/v1?key=hidden")
    extractor = OpenAICompatibleExtractor(config.extractor.options, workspace)
    original = extractor.describe()
    assert original["request_parameters"] == {"max_tokens": 256, "temperature": 0}
    assert original["model_requested"] == "requested-extractor"
    serialized = json.dumps(original)
    for secret in ("synthetic-first-key", "secret", "hidden", "https://"):
        assert secret not in serialized
    extractor.parameters = {"max_tokens": 512, "temperature": 0}
    assert extractor.describe() != original
    extractor.parameters = original["request_parameters"]
    extractor.prompt += "\nDifferent extraction instruction."
    assert extractor.describe() != original
