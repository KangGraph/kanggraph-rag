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


_USAGE = {"prompt_tokens": 100, "completion_tokens": 10}
_PRICE_TABLE_COST = 0.00012  # (100 * 1.0 + 10 * 2.0) / 1e6


def _llm_call(tracker, usage_raw):
    tracker.llm_call(
        purpose="answer",
        model_requested="requested/model",
        model_id="provider/model",
        usage_raw=usage_raw,
        latency_s=0.01,
    )


@pytest.mark.parametrize(
    ("policy", "basis"),
    [("usd_verified", "provider_usd"), ("usd_assumed", "provider_usd_assumed")],
)
def test_reported_cost_is_used_under_an_explicit_usd_policy(tmp_path, policy, basis):
    with Tracker.create(
        tmp_path,
        pricing=Pricing(input=1.0, output=2.0),
        reported_cost_policy=policy,
    ) as tracker:
        _llm_call(tracker, {**_USAGE, "cost": 0.00005})
        total = tracker.telemetry()["cost_usd"]
    (event,) = read_events(tracker.path)
    assert event["cost_usd"] == pytest.approx(0.00005)
    assert event["cost_basis"] == basis
    assert event["reported_cost"] == 0.00005
    assert total == pytest.approx(0.00005)


def test_reported_cost_absent_falls_back_to_the_price_table(tmp_path):
    with Tracker.create(
        tmp_path,
        pricing=Pricing(input=1.0, output=2.0),
        reported_cost_policy="usd_verified",
    ) as tracker:
        _llm_call(tracker, _USAGE)
        total = tracker.telemetry()["cost_usd"]
    (event,) = read_events(tracker.path)
    assert event["cost_usd"] == pytest.approx(_PRICE_TABLE_COST)
    assert event["cost_basis"] == "price_table"
    assert event["reported_cost"] is None
    assert total == pytest.approx(_PRICE_TABLE_COST)


@pytest.mark.parametrize("cost", [None, -1, True, False, float("nan"), float("inf"), "0.1"])
def test_invalid_reported_cost_is_ignored_and_price_table_is_used(tmp_path, cost):
    usage = dict(_USAGE) if cost is None else {**_USAGE, "cost": cost}
    with Tracker.create(
        tmp_path,
        pricing=Pricing(input=1.0, output=2.0),
        reported_cost_policy="usd_verified",
    ) as tracker:
        _llm_call(tracker, usage)
        total = tracker.telemetry()["cost_usd"]
    (event,) = read_events(tracker.path)
    assert event["cost_usd"] == pytest.approx(_PRICE_TABLE_COST)
    assert event["cost_basis"] == "price_table"
    assert total == pytest.approx(_PRICE_TABLE_COST)


def test_cost_is_null_when_neither_reported_cost_nor_prices_are_known(tmp_path):
    with Tracker.create(tmp_path, reported_cost_policy="usd_verified") as tracker:
        _llm_call(tracker, _USAGE)
        total = tracker.telemetry()["cost_usd"]
    (event,) = read_events(tracker.path)
    assert event["cost_usd"] is None
    assert event["cost_basis"] is None
    assert event["reported_cost"] is None
    assert total is None


def test_default_unknown_policy_ignores_reported_cost(tmp_path):
    with Tracker.create(tmp_path, pricing=Pricing(input=1.0, output=2.0)) as tracker:
        _llm_call(tracker, {**_USAGE, "cost": 0.5})
        total = tracker.telemetry()["cost_usd"]
    (event,) = read_events(tracker.path)
    assert event["cost_usd"] == pytest.approx(_PRICE_TABLE_COST)
    assert event["cost_basis"] == "price_table"
    assert event["reported_cost"] == 0.5
    assert total == pytest.approx(_PRICE_TABLE_COST)


def test_telemetry_sums_each_calls_chosen_cost(tmp_path):
    with Tracker.create(
        tmp_path,
        pricing=Pricing(input=1.0, output=2.0),
        reported_cost_policy="usd_verified",
    ) as tracker:
        _llm_call(tracker, {**_USAGE, "cost": 0.00005})
        _llm_call(tracker, _USAGE)
        total = tracker.telemetry()["cost_usd"]
    assert total == pytest.approx(0.00005 + _PRICE_TABLE_COST)
