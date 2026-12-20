import json

import pytest

from kanggraph_rag.eval.io import read_json, write_json
from kanggraph_rag.eval.manifest import prepare, read_manifest
from kanggraph_rag.eval.pipelines.fixture import FixturePipeline
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.reporting import regenerate
from kanggraph_rag.eval.runner import run
from kanggraph_rag.eval.schemas import Page, Usage
from kanggraph_rag.eval.tracker import Tracker


def test_resume_after_generation_does_not_repeat_pipeline_or_results(
    config, workspace, monkeypatch
):
    calls = []
    original = FixturePipeline.answer

    def spy(self, request):
        assert set(request.model_dump()) == {"sample_id", "question", "documents"}
        calls.append(request.sample_id)
        return original(self, request)

    monkeypatch.setattr(FixturePipeline, "answer", spy)

    def interrupt(stage):
        if stage == "pipeline_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="resume-test", _checkpoint=interrupt)
    assert calls == ["demo-0"]
    directory, metrics = run(config, workspace, resume="resume-test")
    assert len(calls) == 8
    assert len(set(calls)) == 8
    assert metrics["overall"]["completed"] == 8
    assert metrics["overall"]["accuracy"] == 0.75
    assert metrics["cost"]["total_cost_usd"] is None
    run(config, workspace, resume="resume-test")
    assert len(calls) == 8
    records = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    assert len(records) == 8
    before = read_json(directory / "metrics.json")
    (directory / "metrics.json").unlink()
    assert regenerate(directory) == before


def test_resume_after_extraction_skips_both_stages(config, workspace, monkeypatch):
    def interrupt(stage):
        if stage == "extraction_done":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="extracted", _checkpoint=interrupt)
    original = FixturePipeline.answer

    def reject_repeat(self, request):
        assert request.sample_id != "demo-0"
        return original(self, request)

    monkeypatch.setattr(FixturePipeline, "answer", reject_repeat)
    _, metrics = run(config, workspace, resume="extracted")
    assert metrics["status"] == "complete"


def test_interrupted_inflight_attempt_is_explicit_not_silently_free(config, workspace, monkeypatch):
    calls = []
    original = FixturePipeline.answer

    def interrupted(self, request):
        calls.append(request.sample_id)
        if len(calls) == 1:
            raise KeyboardInterrupt()
        return original(self, request)

    monkeypatch.setattr(FixturePipeline, "answer", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="inflight")
    _, metrics = run(config, workspace, resume="inflight")
    assert calls.count("demo-0") == 2
    assert metrics["overall"]["completed"] == 8
    assert metrics["cost"]["unknown_attempts"] == 1
    assert metrics["cost"]["total_cost_usd"] is None


def test_interrupted_export_counts_open_attempt_as_unknown(config, workspace, monkeypatch):
    calls = []
    original = FixturePipeline.answer

    def interrupted(self, request):
        calls.append(request.sample_id)
        if len(calls) == 1:
            raise KeyboardInterrupt()
        return original(self, request)

    monkeypatch.setattr(FixturePipeline, "answer", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(config, workspace, run_id="open-attempt")
    metrics = read_json(workspace / config.run.output_dir / "open-attempt" / "metrics.json")
    assert metrics["cost"]["unknown_attempts"] == 1
    assert metrics["cost"]["status"] == "synthetic"
    assert metrics["cost"]["total_cost_usd"] is None
    _, resumed = run(config, workspace, resume="open-attempt")
    assert resumed["cost"]["unknown_attempts"] == 1


def test_resume_rejects_changed_config_and_fixture_content(config, workspace):
    run(config, workspace, run_id="immutable")
    changed = config.model_copy(deep=True)
    changed.recall_k = [1]
    with pytest.raises(ValueError, match="mismatch"):
        run(changed, workspace, resume="immutable")
    response_path = workspace / "examples/responses.json"
    values = read_json(response_path)
    values["demo-0"]["response_text"] = "changed"
    write_json(response_path, values)
    with pytest.raises(ValueError, match="mismatch"):
        run(config, workspace, resume="immutable")


def test_operational_failure_zero_score_and_terminal_skip(config, workspace, monkeypatch):
    calls = []

    def fail(self, request):
        calls.append(request.sample_id)
        raise RuntimeError("synthetic service unavailable")

    monkeypatch.setattr(FixturePipeline, "answer", fail)
    config.run.retry_delay_seconds = 0
    _, metrics = run(config, workspace, run_id="failed")
    assert len(calls) == 24
    assert metrics["overall"]["failures"] == 8
    assert metrics["overall"]["accuracy"] == 0
    assert metrics["overall"]["page_recall"]["1"]["value"] == 0
    run(config, workspace, resume="failed")
    assert len(calls) == 24


def test_partial_run_is_not_reported_complete(config, workspace):
    config.run.max_questions = 2
    _, metrics = run(config, workspace, run_id="partial")
    assert metrics["status"] == "partial"
    assert metrics["overall"]["completed"] == 2
    assert metrics["overall"]["planned"] == 8


def test_out_of_range_response_preserves_known_usage_for_each_retry(config, workspace, monkeypatch):
    original = FixturePipeline.answer
    calls = []

    def invalid_response(self, request):
        calls.append(request.sample_id)
        value = original(self, request)
        value.citations = [Page(document_id=request.documents[0].document_id, page_number=999)]
        value.usage = [
            Usage(
                call_id=f"bad-page-{len(calls)}",
                stage="generation",
                provider="mock",
                model="mock",
                cost_usd=0.01,
                status="reported",
            )
        ]
        return value

    monkeypatch.setattr(FixturePipeline, "answer", invalid_response)
    config.run.max_questions = 1
    config.run.retry_delay_seconds = 0
    _, metrics = run(config, workspace, run_id="bad-page")
    assert len(calls) == 3
    assert metrics["overall"]["failures"] == 1
    assert metrics["overall"]["accuracy"] == 0
    assert metrics["cost"]["known_cost_usd"] == pytest.approx(0.03)


def test_preparation_retries_keep_usage_and_resume_does_not_prepare_again(
    config, workspace, monkeypatch
):
    calls = []

    def prepare_with_retry(self, documents):
        calls.append(len(documents))
        usage = [
            Usage(
                call_id=f"prep-{len(calls)}",
                stage="preparation",
                provider="mock",
                model="mock",
                cost_usd=0.02,
                status="reported",
            )
        ]
        if len(calls) == 1:
            raise StageError("failed after billed preparation", usage=usage)
        return usage

    monkeypatch.setattr(FixturePipeline, "prepare", prepare_with_retry)
    config.run.retry_delay_seconds = 0
    _, metrics = run(config, workspace, run_id="preparation-retry")
    assert metrics["cost"]["by_stage"]["preparation"]["known_cost_usd"] == pytest.approx(0.04)
    assert len(calls) == 2
    run(config, workspace, resume="preparation-retry")
    assert len(calls) == 2


def test_manifest_detects_tampering_and_pdf_changes(config, workspace):
    prepare(config, workspace)
    path = workspace / config.manifest_dir / "manifest.json"
    value = read_json(path)
    value["dataset"]["samples"][0]["reference_answer"] = "100"
    write_json(path, value)
    with pytest.raises(ValueError, match="hash"):
        read_manifest(path)


def test_tracker_recovers_partial_tail_but_rejects_middle_corruption(tmp_path):
    path = tmp_path / "tracker.jsonl"
    with Tracker(path) as tracker:
        tracker.append("header", value=1)
    with path.open("ab") as stream:
        stream.write(b'{"seq":1,"eve')
    with Tracker(path) as tracker:
        assert len(tracker.events) == 1
        tracker.append("next")
    assert len(path.read_text().splitlines()) == 2
    path.write_bytes(b"not-json\n" + path.read_bytes())
    with pytest.raises(ValueError, match="corrupt"):
        with Tracker(path):
            pass


def test_tracker_rejects_second_writer(tmp_path):
    path = tmp_path / "tracker.jsonl"
    with Tracker(path) as tracker:
        tracker.append("header")
        with pytest.raises(RuntimeError, match="locked"):
            with Tracker(path):
                pass


def test_a_run_can_name_the_questions_it_answers(config, workspace, monkeypatch):
    answered = []
    original = FixturePipeline.answer

    def spy(self, request):
        answered.append(request.sample_id)
        return original(self, request)

    monkeypatch.setattr(FixturePipeline, "answer", spy)
    config.run.question_ids = ["demo-5", "demo-2"]
    directory, metrics = run(config, workspace, run_id="named")

    # The manifest is unchanged, the named questions run in manifest order, nothing else does.
    assert answered == ["demo-2", "demo-5"]
    assert metrics["overall"]["completed"] == 2
    assert metrics["overall"]["planned"] == 8
    assert metrics["status"] == "partial"
    records = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    assert [record["sample_id"] for record in records] == ["demo-2", "demo-5"]


def test_naming_questions_changes_the_comparison_only_for_that_run(config, workspace):
    config.run.max_questions = 2
    plain, _ = run(config, workspace, run_id="first-two")
    config.run.question_ids = ["demo-0", "demo-1"]
    named, _ = run(config, workspace, run_id="same-two-named")

    def comparison(directory):
        header = json.loads((directory / "tracker.jsonl").read_text().splitlines()[0])
        return header["data"]["comparison_hash"]

    # The same two questions, but one run says which, so the two are not silently comparable.
    assert comparison(plain) != comparison(named)


def test_an_unknown_question_id_is_refused_before_anything_is_written(config, workspace):
    config.run.question_ids = ["demo-1", "no-such-question"]
    with pytest.raises(ValueError, match="not in the frozen manifest"):
        run(config, workspace, run_id="unknown")
    assert not (workspace / "runs" / "unknown").exists()


def test_question_ids_must_not_repeat():
    from kanggraph_rag.eval.config import RunConfig

    with pytest.raises(ValueError, match="must not repeat"):
        RunConfig(question_ids=["demo-1", "demo-1"])
    with pytest.raises(ValueError):
        RunConfig(question_ids=[])
