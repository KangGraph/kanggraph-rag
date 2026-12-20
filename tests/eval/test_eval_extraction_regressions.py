"""Runner-level extraction checks, with synthetic documents and mocked HTTP only."""

import json

import httpx
import pytest

from kanggraph_rag import retry
from kanggraph_rag.eval import extraction as extraction_module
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
        "responses": [],
        "response": {
            "model": "actual-extractor",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "choices": [{"message": {"content": "Extracted answer: 8\nAnswer format: Integer"}}],
        },
    }

    def handler(request):
        state["requests"].append(request)
        response = state["responses"].pop(0) if state["responses"] else state["response"]
        return httpx.Response(
            200,
            json={"id": f"extract-{len(state['requests'])}", **response},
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


def extractor_reply(content, *, finish_reason="stop"):
    return {
        "model": "actual-extractor",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
    }


def test_extractor_description_includes_stable_policy_version(extraction_run):
    config, workspace, _ = extraction_run
    extractor = OpenAICompatibleExtractor(config.extractor.options, workspace)
    metadata = extractor.describe()
    assert metadata["policy_version"] == extraction_module.POLICY_VERSION
    assert metadata == OpenAICompatibleExtractor(config.extractor.options, workspace).describe()


def test_policy_version_changes_fingerprint_and_blocks_resume(extraction_run, monkeypatch):
    config, workspace, state = extraction_run
    _, baseline = run(config, workspace, run_id="policy-v1")
    assert baseline["extractor_metadata"]["policy_version"] == extraction_module.POLICY_VERSION
    calls_before_resume = len(state["requests"])

    monkeypatch.setattr(extraction_module, "POLICY_VERSION", "extractor-policy-next")
    with pytest.raises(ValueError, match="mismatch"):
        run(config, workspace, resume="policy-v1")
    assert len(state["requests"]) == calls_before_resume

    _, changed = run(config, workspace, run_id="policy-v2")
    assert changed["extractor_metadata"]["policy_version"] == "extractor-policy-next"
    assert changed["extractor_metadata"] != baseline["extractor_metadata"]
    assert changed["fingerprint"] != baseline["fingerprint"]
    assert changed["comparison_hash"] != baseline["comparison_hash"]


def test_recovered_response_retry_keeps_usage_totals_and_resume(extraction_run, monkeypatch):
    config, workspace, state = extraction_run
    monkeypatch.setattr(retry, "sleep", lambda _: None)
    state["responses"] = [
        extractor_reply("The answer is 8"),
        extractor_reply("Extracted answer: 8\nAnswer format: Integer"),
    ]
    directory, metrics = run(config, workspace, run_id="recovered-response")
    assert len(state["requests"]) == 2
    assert metrics["overall"]["completed"] == 1
    assert metrics["overall"]["failures"] == 0
    assert metrics["overall"]["accuracy"] == 1.0
    stage = metrics["cost"]["by_stage"]["extraction"]
    assert stage["calls"] == 2
    assert stage["unknown_calls"] == 0
    assert stage["known_cost_usd"] == pytest.approx(2 * 0.00014)
    assert metrics["cost"]["status"] == "complete"
    events = [json.loads(line) for line in (directory / "tracker.jsonl").read_text().splitlines()]
    done = next(event for event in events if event["event"] == "extraction_done")
    usage = done["data"]["usage"]
    assert [row["call_id"] for row in usage] == ["mock:extract-1", "mock:extract-2"]
    assert [row["model"] for row in usage] == ["actual-extractor", "actual-extractor"]
    assert [(row["input_tokens"], row["output_tokens"]) for row in usage] == [
        (100, 20),
        (100, 20),
    ]

    before_resume = len(state["requests"])
    _, resumed = run(config, workspace, resume="recovered-response")
    assert len(state["requests"]) == before_resume
    assert resumed["overall"] == metrics["overall"]
    assert resumed["cost"] == metrics["cost"]
    assert resumed["fingerprint"] == metrics["fingerprint"]


@pytest.mark.parametrize(
    ("content", "finish_reason", "expected"),
    [
        pytest.param("The answer is SENTINEL", "stop", "refusal=no_label", id="malformed"),
        pytest.param("", "stop", "content_chars=0", id="empty"),
        pytest.param(
            "Extracted answer: SENTINEL\nAnswer format: String",
            "length",
            "finish_reason=length",
            id="length-parseable",
        ),
        pytest.param(
            "Extracted answer: SENTINEL\nAnswer format: String",
            "max_tokens",
            "finish_reason=max_tokens",
            id="max-tokens-parseable",
        ),
    ],
)
def test_terminal_response_retry_keeps_usage_totals_and_resume(
    extraction_run, monkeypatch, content, finish_reason, expected
):
    config, workspace, state = extraction_run
    monkeypatch.setattr(retry, "sleep", lambda _: None)
    state["responses"] = [
        extractor_reply(content, finish_reason=finish_reason),
        extractor_reply(content, finish_reason=finish_reason),
    ]
    directory, metrics = run(config, workspace, run_id="terminal-response")
    assert len(state["requests"]) == 2
    assert metrics["overall"]["completed"] == 1
    assert metrics["overall"]["failures"] == 1
    assert metrics["overall"]["accuracy"] == 0
    stage = metrics["cost"]["by_stage"]["extraction"]
    assert stage["calls"] == 2
    assert stage["unknown_calls"] == 0
    assert stage["known_cost_usd"] == pytest.approx(2 * 0.00014)
    events = [json.loads(line) for line in (directory / "tracker.jsonl").read_text().splitlines()]
    failed = next(event for event in events if event["event"] == "extraction_failed")
    assert expected in failed["data"]["error"]
    assert "SENTINEL" not in failed["data"]["error"]
    usage = failed["data"]["usage"]
    assert [row["call_id"] for row in usage] == ["mock:extract-1", "mock:extract-2"]
    assert [row["model"] for row in usage] == ["actual-extractor", "actual-extractor"]
    assert [(row["input_tokens"], row["output_tokens"]) for row in usage] == [
        (100, 20),
        (100, 20),
    ]
    assert "SENTINEL" not in (directory / "tracker.jsonl").read_text()

    before_resume = len(state["requests"])
    _, resumed = run(config, workspace, resume="terminal-response")
    assert len(state["requests"]) == before_resume
    assert resumed["overall"] == metrics["overall"]
    assert resumed["cost"] == metrics["cost"]
