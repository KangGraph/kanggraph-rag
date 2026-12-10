import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from conftest import read_events
from kanggraph_rag.config import LLMConfig, Pricing
from kanggraph_rag.llm import LLMRequestError, OpenAICompatibleClient
from kanggraph_rag.tracker import Tracker

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture
def tracker(tmp_path):
    with Tracker.create(tmp_path, pricing=Pricing(input=1.0, output=2.0)) as t:
        yield t


def test_returns_model_id_from_the_response_and_logs_the_call(tracker, make_sdk):
    sdk, _ = make_sdk(
        text="hello",
        model="provider/real-model-v2",
        usage={"prompt_tokens": 100, "completion_tokens": 10},
    )
    client = OpenAICompatibleClient(LLMConfig(model="requested/model"), tracker, sdk_client=sdk)

    response = client.complete(MESSAGES, purpose="answer", question_id="q7")

    assert response.text == "hello"
    assert response.model_id == "provider/real-model-v2"
    assert response.finish_reason == "stop"
    (event,) = read_events(tracker.path)
    assert event["type"] == "llm_call"
    assert event["purpose"] == "answer"
    assert event["question_id"] == "q7"
    assert event["model_requested"] == "requested/model"
    assert event["model_id"] == "provider/real-model-v2"
    assert (event["input_tokens"], event["output_tokens"]) == (100, 10)
    assert event["cost_usd"] == pytest.approx(0.00012)
    assert event["usage_raw"] == {"prompt_tokens": 100, "completion_tokens": 10}


def test_hidden_reasoning_is_visible_in_the_log(tracker, make_sdk):
    sdk, _ = make_sdk(
        usage={
            "prompt_tokens": 1,
            "completion_tokens": 50,
            "completion_tokens_details": {"reasoning_tokens": 40},
        },
        message_extra={"reasoning_content": "thinking..."},
    )
    OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk).complete(
        MESSAGES, purpose="answer"
    )
    (event,) = read_events(tracker.path)
    assert event["reasoning_chars"] == len("thinking...")
    assert event["reasoning_tokens"] == 40


def test_router_reported_cost_is_logged_verbatim_and_kept_apart_from_computed_cost(
    tracker, make_sdk
):
    sdk, _ = make_sdk(usage={"prompt_tokens": 1, "completion_tokens": 1, "cost": 1e-05})
    OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk).complete(
        MESSAGES, purpose="answer"
    )
    (event,) = read_events(tracker.path)
    assert event["reported_cost"] == 1e-05
    assert event["cost_usd"] == pytest.approx(0.000003)  # from our prices, not the router's


def test_missing_usage_is_logged_as_null(tracker, make_sdk):
    sdk, _ = make_sdk(usage=None)
    OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk).complete(
        MESSAGES, purpose="answer"
    )
    (event,) = read_events(tracker.path)
    assert event["input_tokens"] is None
    assert event["cost_usd"] is None


def test_extra_body_is_only_sent_when_configured(tracker, make_sdk):
    sdk, calls = make_sdk()
    config = LLMConfig(extra_body={})
    OpenAICompatibleClient(config, tracker, sdk_client=sdk).complete(MESSAGES, purpose="a")
    assert "extra_body" not in calls[0]

    sdk, calls = make_sdk()
    config = LLMConfig(extra_body={"thinking": {"type": "disabled"}})
    OpenAICompatibleClient(config, tracker, sdk_client=sdk).complete(MESSAGES, purpose="a")
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_provider_errors_are_safely_logged_and_reraised(tracker, make_sdk):
    sdk, _ = make_sdk(error=TimeoutError("slow"))
    client = OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk)
    with pytest.raises(RuntimeError, match="Answer provider request failed"):
        client.complete(MESSAGES, purpose="answer")
    (event,) = read_events(tracker.path)
    assert event["status"] == "error"
    assert event["error"] == "TimeoutError"
    assert event["model_id"] is None


def test_empty_choices_are_an_error_not_an_index_error(tracker, make_sdk):
    sdk, _ = make_sdk(choices=False)
    client = OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk)
    with pytest.raises(RuntimeError, match="Answer provider request failed"):
        client.complete(MESSAGES, purpose="answer")
    assert read_events(tracker.path)[0]["status"] == "error"


def test_client_is_constructed_with_implicit_sdk_retries_disabled(monkeypatch, tracker):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("kanggraph_rag.llm.OpenAI", FakeOpenAI)
    monkeypatch.setenv("AI_API_KEY", "test-key")

    OpenAICompatibleClient(LLMConfig(), tracker)

    assert captured["max_retries"] == 0


def test_only_transport_failures_are_marked_retryable(tracker, make_sdk):
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")

    for failure, retryable in (
        (APITimeoutError(request=request), True),
        (APIConnectionError(request=request), True),
        (
            APIStatusError("bad request", response=httpx.Response(400, request=request), body=None),
            False,
        ),
    ):
        sdk, _ = make_sdk(error=failure)
        client = OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk)
        with pytest.raises(LLMRequestError) as raised:
            client.complete(MESSAGES, purpose="answer")
        assert raised.value.retryable is retryable, type(failure).__name__
        # The user-facing message and the event field stay as they were.
        assert str(raised.value) == "Answer provider request failed"
    events = read_events(tracker.path)
    assert [event["error"] for event in events] == [
        "APITimeoutError",
        "APIConnectionError",
        "APIStatusError",
    ]
    assert [event["attempt"] for event in events] == [1, 1, 1]
