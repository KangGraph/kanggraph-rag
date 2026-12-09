import httpx
import pytest

from kanggraph_rag.config import Config
from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor
from kanggraph_rag.eval.metrics import costs
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.pipelines.rag_tracker import JournalTracker
from kanggraph_rag.eval.provider_cost import provider_cost_fields
from kanggraph_rag.eval.tracker import Tracker


@pytest.mark.parametrize("value", [None, -1, True, "0.01", float("inf"), float("nan")])
def test_invalid_cost_is_not_converted(value):
    assert provider_cost_fields(value, "usd_assumed") == {}


@pytest.mark.parametrize("policy", ["unknown", "usd_assumed", "usd_verified"])
@pytest.mark.parametrize("amount", [0, 0.001])
def test_pipeline_report_preserves_cost_model_and_currency_policy(tmp_path, policy, amount):
    with Tracker(tmp_path / "tracker.jsonl") as journal:
        bridge = JournalTracker(journal, "cost", Config(), policy)
        with bridge.scope("question", "q1"):
            bridge.llm_call(
                purpose="answer",
                model_requested="alias",
                model_id="actual",
                usage_raw={"cost": amount},
                latency_s=0.1,
            )
        usage = bridge.usage[0]
        assert usage.model_requested == "alias"
        assert usage.model == "actual"
        assert usage.reported_cost == amount
        report = costs(journal.events, {}, "live")
        assert report["total_cost_usd"] == (None if policy == "unknown" else amount)
        assert report["usd_currency_assumed"] == (policy == "usd_assumed")
        assert report["models"][0]["reported"] == "actual"


@pytest.mark.parametrize("bad_tokens,bad_answer", [(False, False), (True, False), (False, True)])
def test_extractor_retains_reported_charge_even_on_failure(
    tmp_path,
    monkeypatch,
    bad_tokens,
    bad_answer,
):
    monkeypatch.setenv("COST_TEST_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("COST_TEST_KEY", "fake-key")
    body = {
        "id": "one",
        "model": "actual",
        "usage": {"cost": 0.002, "prompt_tokens": -1 if bad_tokens else 100},
        "choices": [
            {
                "message": {
                    "content": "bad"
                    if bad_answer
                    else "Extracted answer: 8\nAnswer format: Integer"
                }
            }
        ],
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "alias",
                "provider": "test",
                "base_url_env": "COST_TEST_URL",
                "api_key_env": "COST_TEST_KEY",
                "reported_cost_policy": "usd_assumed",
            },
            tmp_path,
            client=client,
        )
        if bad_tokens or bad_answer:
            with pytest.raises(StageError) as failure:
                extractor.extract("q", "8")
            usage = failure.value.usage[0]
        else:
            usage = extractor.extract("q", "8").usage[0]
        assert usage.reported_cost == usage.cost_usd == 0.002
        assert usage.cost_basis == "provider_usd_assumed"
        assert usage.model_requested == "alias"
        assert usage.model == "actual"


def test_answer_currency_policy_does_not_apply_to_other_providers(tmp_path):
    with Tracker(tmp_path / "tracker.jsonl") as journal:
        bridge = JournalTracker(journal, "cost", Config(), "usd_assumed")
        bridge.embedding_call(
            provider="different-provider",
            model_requested="embed",
            model_id="embed",
            usage_raw={"cost": 5},
            latency_s=0.1,
        )
        assert bridge.usage[0].reported_cost == 5
        assert bridge.usage[0].cost_usd is None
