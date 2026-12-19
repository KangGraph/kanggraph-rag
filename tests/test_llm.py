import json

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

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


def test_transient_failures_are_retryable_and_client_errors_are_not(tracker, make_sdk):
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")

    def status(error_class, code):
        return error_class(
            "provider says no", response=httpx.Response(code, request=request), body=None
        )

    cases = (
        # A stall or a dropped connection never reached the model.
        (APITimeoutError(request=request), True, "APITimeoutError"),
        (APIConnectionError(request=request), True, "APIConnectionError"),
        # A 429 is the provider asking for a slower pace and a 5xx that it cannot serve right now.
        (status(RateLimitError, 429), True, "RateLimitError:429"),
        (status(InternalServerError, 503), True, "InternalServerError:503"),
        (status(APIStatusError, 500), True, "APIStatusError:500"),
        # Every other client error is the request's own fault, so a retry would repeat it.
        (status(APIStatusError, 400), False, "APIStatusError:400"),
        (status(APIStatusError, 401), False, "APIStatusError:401"),
        (status(APIStatusError, 403), False, "APIStatusError:403"),
        (status(APIStatusError, 404), False, "APIStatusError:404"),
    )
    for failure, retryable, error_name in cases:
        sdk, _ = make_sdk(error=failure)
        client = OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk)
        with pytest.raises(LLMRequestError) as raised:
            client.complete(MESSAGES, purpose="answer")
        assert raised.value.retryable is retryable, error_name
        # The user-facing message stays sanitized and unchanged in shape.
        assert str(raised.value) == "Answer provider request failed"
    events = read_events(tracker.path)
    # The event field carries the failing class and numeric status, so a retry names its trigger.
    assert [event["error"] for event in events] == [error_name for _, _, error_name in cases]
    assert [event["attempt"] for event in events] == [1] * len(cases)


def _stream_chunk(content=None, *, model=None, usage=None, finish_reason=None):
    from types import SimpleNamespace

    delta = SimpleNamespace(content=content, model_extra={})
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(
        model=model,
        choices=[choice] if content is not None or finish_reason is not None else [],
        usage=_Usage(usage) if usage is not None else None,
    )


class _Usage:
    def __init__(self, data):
        self._data = data

    def model_dump(self):
        return dict(self._data)


def test_stream_yields_provider_deltas_lazily_and_logs_one_completed_call(tracker):
    from types import SimpleNamespace

    from kanggraph_rag.llm import LLMStreamDelta, LLMStreamDone

    progressed = []

    def chunks():
        progressed.append("first")
        yield _stream_chunk("Hello ", model="provider/real-model-v2")
        progressed.append("second")
        yield _stream_chunk(finish_reason="stop")
        progressed.append("usage")
        yield _stream_chunk(
            usage={"prompt_tokens": 100, "completion_tokens": 10}, model="provider/real-model-v2"
        )

    sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: chunks()))
    )
    client = OpenAICompatibleClient(LLMConfig(model="requested/model"), tracker, sdk_client=sdk)
    stream = client.stream(MESSAGES, purpose="answer", question_id="q9")

    first = next(stream)
    assert first == LLMStreamDelta("Hello ")
    assert progressed == ["first"]
    rest = list(stream)
    assert len(rest) == 1 and isinstance(rest[0], LLMStreamDone)
    assert rest[0].response.text == "Hello "
    assert rest[0].response.model_id == "provider/real-model-v2"
    assert rest[0].response.finish_reason == "stop"
    assert rest[0].response.usage == {"prompt_tokens": 100, "completion_tokens": 10}
    (event,) = read_events(tracker.path)
    assert event["type"] == "llm_call"
    assert event["purpose"] == "answer"
    assert event["question_id"] == "q9"
    assert event["model_id"] == "provider/real-model-v2"
    assert event["input_tokens"] == 100 and event["output_tokens"] == 10
    assert "Hello" not in json.dumps(event)


def test_stream_error_logs_safe_class_and_does_not_log_provider_body(tracker):
    from types import SimpleNamespace

    from kanggraph_rag.llm import LLMStreamDelta

    def chunks():
        yield _stream_chunk("partial", model="provider/real-model-v2")
        raise RuntimeError("secret provider body token=xyz")

    sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: chunks()))
    )
    client = OpenAICompatibleClient(LLMConfig(model="requested/model"), tracker, sdk_client=sdk)
    stream = client.stream(MESSAGES, purpose="answer")
    assert next(stream) == LLMStreamDelta("partial")
    with pytest.raises(LLMRequestError) as raised:
        next(stream)
    assert str(raised.value) == "Answer provider request failed"
    assert raised.value.retryable is False
    (event,) = read_events(tracker.path)
    assert event["status"] == "error"
    assert event["error"] == "RuntimeError"
    assert "secret provider body" not in json.dumps(event)


def test_stream_requests_usage_and_prefers_verified_reported_cost(tmp_path):
    from types import SimpleNamespace

    from kanggraph_rag.llm import LLMStreamDone

    calls = []

    def create(**kwargs):
        calls.append(kwargs)

        def chunks():
            yield _stream_chunk("Hello ", model="provider/real-model-v2")
            yield _stream_chunk(finish_reason="stop", model="provider/real-model-v2")
            yield _stream_chunk(
                usage={"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.00005},
                model="provider/real-model-v2",
            )

        return chunks()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with Tracker.create(
        tmp_path,
        pricing=Pricing(input=1.0, output=2.0),
        reported_cost_policy="usd_verified",
    ) as tracker:
        events = list(
            OpenAICompatibleClient(
                LLMConfig(model="requested/model"), tracker, sdk_client=sdk
            ).stream(MESSAGES, purpose="answer")
        )
        (event,) = read_events(tracker.path)

    assert isinstance(events[-1], LLMStreamDone)
    assert calls[0]["stream"] is True
    assert calls[0]["stream_options"] == {"include_usage": True}
    assert event["cost_usd"] == pytest.approx(0.00005)
    assert event["cost_basis"] == "provider_usd"
    assert event["reported_cost"] == pytest.approx(0.00005)
    assert event["usage_raw"]["cost"] == pytest.approx(0.00005)


def _go_config():
    return LLMConfig(
        provider="opencode-go",
        base_url="https://opencode.ai/inference/go/openai/v1",
        model="glm-5.3-flash",
        api_key_env="OPENCODE_API_KEY",
        extra_body={"reasoning_effort": "low"},
    )


def test_opencode_go_client_identifies_itself_and_uses_a_stable_session(monkeypatch, tracker):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("kanggraph_rag.llm.OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")
    OpenAICompatibleClient(_go_config(), tracker, session_id="conversation-1")

    headers = captured["default_headers"]
    assert headers["User-Agent"] == "kanggraph-rag/0.1.0"
    assert headers["x-opencode-session"] == "conversation-1"
    assert captured["max_retries"] == 0


def test_default_client_keeps_kiyara_headers_unchanged(monkeypatch, tracker, make_sdk):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("kanggraph_rag.llm.OpenAI", FakeOpenAI)
    monkeypatch.setenv("AI_API_KEY", "test-key")
    OpenAICompatibleClient(LLMConfig(), tracker)
    assert "default_headers" not in captured

    sdk, calls = make_sdk()
    OpenAICompatibleClient(LLMConfig(), tracker, sdk_client=sdk).complete(MESSAGES, purpose="a")
    assert "extra_headers" not in calls[0]


def test_opencode_go_requests_are_truthful_and_session_stable_per_conversation(tracker, make_sdk):
    sdk, calls = make_sdk()
    client = OpenAICompatibleClient(_go_config(), tracker, sdk_client=sdk, session_id="session-1")

    client.complete(MESSAGES, purpose="answer", question_id="q1", attempt=1)
    client.complete(MESSAGES, purpose="answer", question_id="q1", attempt=2)
    client.complete(MESSAGES, purpose="answer", question_id="q2", attempt=1)
    client.complete(MESSAGES, purpose="asset_caption")

    first, retry, other, no_question = (call["extra_headers"] for call in calls)
    assert first["User-Agent"] == "kanggraph-rag/0.1.0"
    assert first["x-opencode-session"] != ""
    assert retry == first
    assert other["x-opencode-session"] != first["x-opencode-session"]
    assert other["User-Agent"] == first["User-Agent"]
    assert no_question["x-opencode-session"] == "session-1"


def test_opencode_go_stream_uses_the_same_truthful_headers(tracker):
    from types import SimpleNamespace

    calls = []

    def create(**kwargs):
        calls.append(kwargs)

        def chunks():
            yield _stream_chunk('{"ok": true}', model="glm-5.3-flash")
            yield _stream_chunk(finish_reason="stop", model="glm-5.3-flash")
            yield _stream_chunk(usage={"prompt_tokens": 5, "completion_tokens": 2})

        return chunks()

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = OpenAICompatibleClient(_go_config(), tracker, sdk_client=sdk, session_id="session-1")
    list(client.stream(MESSAGES, purpose="answer", question_id="q1"))

    headers = calls[0]["extra_headers"]
    assert headers["User-Agent"] == "kanggraph-rag/0.1.0"
    assert (
        headers == client._request_kwargs(MESSAGES, stream=True, question_id="q1")["extra_headers"]
    )
    assert calls[0]["stream_options"] == {"include_usage": True}


def test_opencode_go_subscription_usage_is_not_misreported_as_cash_cost(tmp_path, make_sdk):
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "cost": 0,
        "opencode": {
            "billing_source": "go",
            "list_cost": 0.00001,
            "allowance": 0.00001,
        },
    }
    sdk, _ = make_sdk(usage=usage)
    with Tracker.create(tmp_path) as tracker:
        OpenAICompatibleClient(_go_config(), tracker, sdk_client=sdk).complete(
            MESSAGES, purpose="answer"
        )
        (event,) = read_events(tracker.path)
    assert event["cost_usd"] is None
    assert event["cost_basis"] is None
    assert event["reported_cost"] == 0
    assert event["usage_raw"]["opencode"]["billing_source"] == "go"
    assert event["usage_raw"]["opencode"]["allowance"] == 0.00001
