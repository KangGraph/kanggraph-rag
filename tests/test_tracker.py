import pytest

from conftest import read_events
from kanggraph_rag.config import Pricing
from kanggraph_rag.tracker import Tracker, Usage, compute_cost, parse_usage


def test_stage_logs_one_json_line_with_latency_and_meta(tmp_path):
    with Tracker.create(tmp_path) as tracker:
        with tracker.stage("parse", question_id="q1", pages=3):
            pass
    (event,) = read_events(tracker.path)
    assert event["type"] == "stage"
    assert event["name"] == "parse"
    assert event["status"] == "ok"
    assert event["question_id"] == "q1"
    assert event["meta"] == {"pages": 3}
    assert event["run_id"] == tracker.run_id
    assert event["latency_s"] >= 0


def test_stage_body_can_add_meta_known_only_afterwards(tmp_path):
    with Tracker.create(tmp_path) as tracker:
        with tracker.stage("parse", file="a.pdf") as meta:
            meta["pages"] = 12
    (event,) = read_events(tracker.path)
    assert event["meta"] == {"file": "a.pdf", "pages": 12}


def test_failing_stage_is_logged_and_reraised(tmp_path):
    with Tracker.create(tmp_path) as tracker:
        with pytest.raises(ValueError, match="boom"):
            with tracker.stage("embed"):
                raise ValueError("boom")
    (event,) = read_events(tracker.path)
    assert event["status"] == "error"
    assert event["error"] == "ValueError: boom"


def test_create_makes_one_file_per_run_and_sanitises_the_label(tmp_path):
    first = Tracker.create(tmp_path / "runs", label="B config/final")
    second = Tracker.create(tmp_path / "runs")
    try:
        assert first.path != second.path
        assert first.path.parent == tmp_path / "runs"
        assert first.path.name.endswith("-B-config-final.jsonl")
        assert first.run_id in first.path.name
    finally:
        first.close()
        second.close()


def test_parse_usage_handles_openai_and_deepseek_cache_fields():
    openai_style = parse_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 1},
        }
    )
    assert openai_style == Usage(10, 2, 4, 1)
    assert parse_usage({"prompt_tokens": 10, "prompt_cache_hit_tokens": 6}).cached_tokens == 6


def test_parse_usage_reports_missing_fields_as_none():
    assert parse_usage(None) == Usage(None, None, None, None)
    assert parse_usage({"prompt_tokens_details": None}).cached_tokens is None


def test_cost_uses_cached_price_for_cached_tokens():
    pricing = Pricing(input=1.0, output=2.0, cached_input=0.1)
    usage = Usage(input_tokens=1000, output_tokens=100, cached_tokens=200, reasoning_tokens=None)
    # (800 * 1.0 + 200 * 0.1 + 100 * 2.0) / 1e6
    assert compute_cost(pricing, usage) == pytest.approx(0.00102)


def test_cost_falls_back_to_input_price_when_cached_price_is_unknown():
    usage = Usage(1000, 0, 500, None)
    assert compute_cost(Pricing(input=2.0, output=1.0), usage) == pytest.approx(0.002)


def test_cost_is_none_when_prices_or_tokens_are_unknown_not_zero():
    usage = Usage(10, 10, None, None)
    assert compute_cost(None, usage) is None
    assert compute_cost(Pricing(input=1.0), usage) is None
    assert compute_cost(Pricing(input=1.0, output=1.0), Usage(None, None, None, None)) is None
