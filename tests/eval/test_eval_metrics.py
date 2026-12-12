import pytest

from kanggraph_rag.eval.metrics import costs, page_recall, usage_cost
from kanggraph_rag.eval.schemas import Page, Usage


def test_recall_uses_unique_pages_and_document_identity(dataset):
    sample = dataset.samples[2]
    ranking = [
        Page(document_id="other", page_number=1),
        Page(document_id="demo", page_number=1),
        Page(document_id="demo", page_number=1),
        Page(document_id="demo", page_number=3),
    ]
    values, reason = page_recall(sample, ranking, [1, 2, 3, 10])
    assert values == {"1": 0, "2": 0.5, "3": 1, "10": 1}
    assert reason is None


def test_missing_unsupported_empty_and_failure_are_distinct(dataset):
    sample = dataset.samples[0]
    assert page_recall(sample, [], [1])[0]["1"] == 0
    assert page_recall(sample, None, [1])[1] == "unsupported"
    assert page_recall(sample, None, [1], pipeline_failed=True)[0]["1"] == 0
    assert page_recall(dataset.samples[6], [], [1])[1] == "unanswerable"
    invalid = sample.model_copy(update={"evidence_status": "invalid"})
    assert page_recall(invalid, sample.gold_pages, [1])[0]["1"] is None


def test_cost_handles_cache_and_reasoning_without_double_counting():
    usage = Usage(
        call_id="one",
        stage="generation",
        provider="p",
        model="m",
        input_tokens=1000,
        cached_input_tokens=200,
        output_tokens=400,
        reasoning_tokens=300,
    )
    pricing = {
        "p/m": {
            "as_of": "2026-12-01",
            "input_per_million": 1,
            "cached_input_per_million": 0.5,
            "output_per_million": 2,
        }
    }
    assert usage_cost(usage, pricing) == pytest.approx(0.0017)
    assert usage_cost(usage, {}) is None
    usage.cost_usd = 0.003
    assert usage_cost(usage, pricing) == 0.003


def test_cost_falls_back_to_the_requested_model_when_the_router_renames_it():
    usage = Usage(
        call_id="renamed",
        stage="extraction",
        provider="evaluation-extractor",
        model="cb/deepseek-v4.1-flash",
        model_requested="deepseek-ai/deepseek-v4.1-flash",
        input_tokens=1000,
        output_tokens=400,
    )
    pricing = {
        "evaluation-extractor/deepseek-ai/deepseek-v4.1-flash": {
            "as_of": "2026-12-10",
            "input_per_million": 0.0126,
            "output_per_million": 0.0378,
        }
    }
    # The reported alias is unknown, so the requested id prices the call.
    assert usage_cost(usage, pricing) == pytest.approx((1000 * 0.0126 + 400 * 0.0378) / 1e6)
    # A reported id that is itself priced wins over the requested id.
    reported = {
        **pricing,
        "evaluation-extractor/cb/deepseek-v4.1-flash": {
            "as_of": "2026-12-10",
            "input_per_million": 1.0,
            "output_per_million": 1.0,
        },
    }
    assert usage_cost(usage, reported) == pytest.approx((1000 + 400) / 1e6)


def test_cached_rate_row_prices_hits_and_still_refuses_unknown_cache_detail():
    pricing = {
        "evaluation-extractor/deepseek-ai/deepseek-v4.1-flash": {
            "as_of": "2026-12-10",
            "input_per_million": 0.0126,
            "output_per_million": 0.0378,
            "cached_input_per_million": 0.00252,
        }
    }

    def cost(cached):
        return usage_cost(
            Usage(
                call_id="extraction",
                stage="extraction",
                provider="evaluation-extractor",
                model="deepseek-ai/deepseek-v4.1-flash",
                input_tokens=1000,
                cached_input_tokens=cached,
                output_tokens=400,
            ),
            pricing,
        )

    # 488 uncached input at $0.0126 + 512 cache reads at $0.00252 + 400 output at $0.0378.
    assert cost(512) == pytest.approx(0.00002255904)
    # A reported zero is a count, not an unknown quantity, so it bills the full input rate.
    assert cost(0) == pytest.approx(0.00002772)
    # Absent cache detail stays refused even with a cache rate present: the guard is unchanged.
    assert cost(None) is None


def test_retry_costs_sum_but_duplicate_events_do_not():
    def event(call_id, cost):
        return {
            "event": "generation_done",
            "data": {
                "usage": [
                    Usage(
                        call_id=call_id, stage="generation", provider="p", model="m", cost_usd=cost
                    ).model_dump()
                ]
            },
        }

    result = costs([event("a", 0.1), event("a", 0.1), event("b", 0.2)], {}, "live")
    assert result["total_cost_usd"] == pytest.approx(0.3)
    assert costs([], {}, "fixture")["total_cost_usd"] is None
    unknown = {"event": "attempt_outcome_unknown", "data": {}}
    assert costs([event("a", 0.1), unknown], {}, "live")["status"] == "incomplete"


def attempt_events(attempt_id, terminal=None):
    usage = Usage(
        call_id=f"call-{attempt_id}", stage="generation", provider="p", model="m", cost_usd=0.1
    )
    events = [
        {"event": "pipeline_started", "sample_id": "q", "data": {"attempt_id": attempt_id}},
        {"event": "pipeline_event", "sample_id": "q", "data": {"usage": [usage.model_dump()]}},
    ]
    if terminal:
        events.append(
            {
                "event": f"pipeline_{terminal}",
                "sample_id": "q",
                "data": {"attempt_id": attempt_id},
            }
        )
    return events


def test_interrupted_live_attempt_is_unknown_before_and_after_resume():
    journal = attempt_events("open")
    interrupted = costs(journal, {}, "live")
    assert interrupted["status"] == "incomplete"
    assert interrupted["total_cost_usd"] is None
    assert interrupted["known_cost_usd"] == pytest.approx(0.1)
    assert interrupted["unknown_attempts"] == 1
    assert interrupted["by_stage"]["generation"]["known_cost_usd"] == pytest.approx(0.1)
    unknown = {
        "event": "attempt_outcome_unknown",
        "sample_id": "q",
        "data": {"attempt_id": "open", "stage": "pipeline"},
    }
    materialized = costs([*journal, unknown], {}, "live")
    assert materialized["unknown_attempts"] == 1
    assert materialized["status"] == "incomplete"
    assert materialized["known_cost_usd"] == pytest.approx(0.1)


def test_known_done_and_failed_attempts_do_not_add_unknown():
    report = costs(attempt_events("done", "done") + attempt_events("failed", "failed"), {}, "live")
    assert report["unknown_attempts"] == 0
    assert report["status"] == "complete"
    assert report["total_cost_usd"] == pytest.approx(0.2)
    assert report["pipeline_cost_usd"] == pytest.approx(0.2)
