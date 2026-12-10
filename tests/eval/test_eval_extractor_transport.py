import json

import httpx
import pytest

from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor
from kanggraph_rag.eval.pipelines.protocol import StageError


@pytest.mark.parametrize("valid", [True, False])
def test_llm_transport_uses_only_question_response_and_preserves_usage(
    monkeypatch, tmp_path, valid
):
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")

    def handler(request):
        assert str(request.url) == "https://fixture.invalid/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "configured-cheap-model"
        assert (
            payload["messages"][1]["content"]
            == "\n\nQuestion:Which value?\nAnalysis:The value is 8.\n"
        )
        assert "reference_answer" not in request.content.decode()
        return httpx.Response(
            200,
            json={
                "id": "request-1",
                "model": "configured-cheap-model",
                "choices": [
                    {
                        "message": {
                            "content": "Extracted answer: 8\nAnswer format: Integer"
                            if valid
                            else "invalid"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 30},
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "configured-cheap-model",
                "provider": "mock",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "TEST_EXTRACTOR_KEY",
            },
            tmp_path,
            client=client,
        )
        if valid:
            parsed = extractor.extract("Which value?", "The value is 8.")
            assert parsed.answer == "8"
            usage = parsed.usage[0]
        else:
            with pytest.raises(StageError) as error:
                extractor.extract("Which value?", "The value is 8.")
            usage = error.value.usage[0]
        assert usage.call_id == "mock:request-1"
        assert usage.input_tokens == 100
        assert usage.cached_input_tokens == 30
        assert usage.cost_usd is None


def test_missing_model_and_usage_are_not_invented(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Extracted answer: 8\nAnswer format: Integer"}}
                    ]
                },
            )
        )
    ) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "requested",
                "provider": "mock",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "TEST_EXTRACTOR_KEY",
            },
            tmp_path,
            client=client,
        )
        usage = extractor.extract("q", "8").usage[0]
        assert usage.model is None
        assert usage.input_tokens is None
        assert usage.cached_input_tokens is None


def test_failed_extractor_request_records_unknown_cost(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(503))) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "requested",
                "provider": "mock",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "TEST_EXTRACTOR_KEY",
            },
            tmp_path,
            client=client,
        )
        with pytest.raises(StageError) as error:
            extractor.extract("q", "8")
        assert error.value.usage[0].stage == "extraction"
        assert error.value.usage[0].cost_usd is None
        assert "synthetic-key" not in str(error.value)


def extraction_failure(monkeypatch, tmp_path, body):
    """Run one paid call whose 200 reply cannot be parsed and return the StageError."""
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    with httpx.Client(transport=transport) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "requested",
                "provider": "mock",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "TEST_EXTRACTOR_KEY",
            },
            tmp_path,
            client=client,
        )
        with pytest.raises(StageError) as error:
            extractor.extract("Which value?", "The value is 8.")
    return error.value


@pytest.mark.parametrize(
    ("finish_reason", "content", "truncated"),
    [
        pytest.param("length", "", True, id="truncated-empty"),
        pytest.param("max_tokens", "", True, id="truncated-vendor-spelling"),
        pytest.param("length", "Extracted answer: 10", True, id="truncated-partial"),
        pytest.param("stop", "Extracted answer: 10", False, id="formatting-partial"),
        pytest.param("stop", "The answer is eighty SENTINEL", False, id="formatting-prose"),
    ],
)
def test_unparseable_reply_distinguishes_truncation_from_formatting(
    monkeypatch, tmp_path, finish_reason, content, truncated
):
    body = {
        "id": "replay-1",
        "model": "requested",
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 400,
            "completion_tokens": 226,
            "completion_tokens_details": {"reasoning_tokens": 213},
        },
    }
    error = extraction_failure(monkeypatch, tmp_path, body)
    prefix = "LLM extraction output was not parseable"
    if truncated:
        prefix += ", output truncated"
    assert str(error) == (
        f"{prefix} (finish_reason={finish_reason}, reasoning_tokens=213, "
        f"content_chars={len(content)})"
    )
    assert error.usage[0].reasoning_tokens == 213
    assert not content or content not in str(error)
    assert "The value is 8" not in str(error)


@pytest.mark.parametrize(
    "choice",
    [
        pytest.param({"message": {"content": "invalid"}}, id="absent"),
        pytest.param({"message": {"content": "invalid"}, "finish_reason": None}, id="null"),
        pytest.param({"message": {"content": "invalid"}, "finish_reason": 7}, id="non-string"),
        pytest.param(
            {"message": {"content": "invalid"}, "finish_reason": "STOP\nFORGED SENTINEL"},
            id="unsafe-text",
        ),
    ],
)
def test_unparseable_reply_without_a_usable_finish_reason_does_not_crash(
    monkeypatch, tmp_path, choice
):
    error = extraction_failure(monkeypatch, tmp_path, {"choices": [choice]})
    assert str(error) == (
        "LLM extraction output was not parseable "
        "(finish_reason=unknown, reasoning_tokens=unknown, content_chars=7)"
    )
    for leaked in ("FORGED", "SENTINEL"):
        assert leaked not in str(error)


UNPARSEABLE_REPLY = "Extracted answer: 10"


def unparseable_body(content=UNPARSEABLE_REPLY):
    return {
        "id": "replay-1",
        "model": "requested",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 400,
            "completion_tokens": 73,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def test_unparseable_reply_is_not_captured_unless_the_debug_path_is_set(monkeypatch, tmp_path):
    monkeypatch.delenv("KANGGRAPH_EVAL_DEBUG_EXTRACT", raising=False)
    error = extraction_failure(monkeypatch, tmp_path, unparseable_body())
    assert str(error).startswith("LLM extraction output was not parseable")
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


def test_unparseable_reply_is_captured_only_at_the_debug_path_and_never_leaks(
    monkeypatch, tmp_path
):
    capture = tmp_path / "capture" / "reply.txt"
    monkeypatch.setenv("KANGGRAPH_EVAL_DEBUG_EXTRACT", str(capture))
    error = extraction_failure(monkeypatch, tmp_path, unparseable_body())

    # The reply reaches the operator's file, and the failure itself is unchanged.
    assert capture.read_text(encoding="utf-8") == UNPARSEABLE_REPLY
    assert str(error) == (
        "LLM extraction output was not parseable "
        f"(finish_reason=stop, reasoning_tokens=0, content_chars={len(UNPARSEABLE_REPLY)})"
    )
    # Only the sanitized message and usage records can reach the journal, metrics or a report.
    journal_ready = json.dumps([record.model_dump() for record in error.usage], default=str)
    for surface in (str(error), journal_ready):
        assert UNPARSEABLE_REPLY not in surface
        assert "Extracted answer" not in surface
