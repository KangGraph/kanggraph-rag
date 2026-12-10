import threading
import time
from dataclasses import replace

import httpx
import pytest

from kanggraph_rag.config import AssetCaptionConfig, Config, LLMConfig, Pricing
from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor
from kanggraph_rag.eval.metrics import costs
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.pipelines.rag_tracker import JournalTracker
from kanggraph_rag.eval.provider_cost import provider_cost_fields
from kanggraph_rag.eval.tracker import Tracker
from kanggraph_rag.llm import LLMResponse
from kanggraph_rag.parsing.inventory import _caption_inventory
from kanggraph_rag.types import DocumentAsset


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


def _priced_config():
    return Config(llm=LLMConfig(pricing=Pricing(input=0.5, output=2.0)))


def test_concurrent_logging_mints_unique_ids_that_costs_can_price(tmp_path):
    """A caption pool logs from many threads: ids stay unique and the journal stays priceable."""
    total = 0
    with Tracker(tmp_path / "tracker.jsonl") as journal:
        bridge = JournalTracker(journal, "pool", _priced_config())

        def log_many():
            for _ in range(25):
                bridge.llm_call(
                    purpose="asset_caption",
                    model_requested="router/caption",
                    model_id="router/caption",
                    usage_raw={"prompt_tokens": 100, "completion_tokens": 10},
                    latency_s=0.001,
                )

        threads = [threading.Thread(target=log_many) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        total = len(bridge.usage)
        report = costs(journal.events, {}, "live")

    assert total == 200
    # The defect: len(journal.events) let two threads mint the same id, so costs() raised and the
    # run wrote no metrics. Every logged call now owns an id.
    assert len({usage.call_id for usage in bridge.usage}) == total
    assert report["by_stage"]["preparation"]["calls"] == total
    assert report["by_stage"]["preparation"]["unknown_calls"] == 0
    assert report["total_cost_usd"] == pytest.approx(total * (100 * 0.5 + 10 * 2.0) / 1_000_000)
    # The append is serialised too, so a resumed journal still validates its sequence.
    assert [event["seq"] for event in journal.events] == list(range(len(journal.events)))


class ThreadedCaptionClient:
    """Caption client that logs each attempt like the real one and yields the thread."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.calls = 0

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        self.calls += 1
        time.sleep(0.005)
        self.tracker.llm_call(
            purpose=purpose,
            model_requested="router/caption",
            model_id="router/caption",
            usage_raw={"prompt_tokens": 100, "completion_tokens": 10},
            latency_s=0.005,
            question_id=question_id,
            attempt=attempt,
        )
        return LLMResponse(
            text="A synthetic caption.",
            model_id="router/caption",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
        )


def test_concurrent_caption_run_through_the_pool_produces_a_priceable_journal(tmp_path):
    config = _priced_config()
    assets = [
        DocumentAsset(asset_id=f"asset-{index:04d}", type="figure", page_number=1)
        for index in range(12)
    ]
    images = {asset.asset_id: (asset.asset_id.encode(), "image/png") for asset in assets}
    with Tracker(tmp_path / "tracker.jsonl") as journal:
        bridge = JournalTracker(journal, "pool", config)
        captioned, cost, _, _ = _caption_inventory(
            assets,
            images,
            replace(config, asset_caption=AssetCaptionConfig(concurrency=4)),
            bridge,
            ThreadedCaptionClient(bridge),
        )
        report = costs(journal.events, {}, "live")

    assert [asset.caption for asset in captioned] == ["A synthetic caption."] * 12
    assert cost == pytest.approx(12 * (100 * 0.5 + 10 * 2.0) / 1_000_000)
    assert report["by_stage"]["preparation"]["calls"] == 12
    assert report["by_stage"]["preparation"]["unknown_calls"] == 0
    assert report["total_cost_usd"] == pytest.approx(cost)
