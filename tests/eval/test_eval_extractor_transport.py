import json
from pathlib import Path

import httpx
import pytest

from kanggraph_rag import retry
from kanggraph_rag.eval.config import load_config
from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor, parse_extraction
from kanggraph_rag.eval.pipelines.protocol import StageError

SUCCESS_BODY = {
    "id": "request-2",
    "model": "configured-cheap-model",
    "choices": [{"message": {"content": "Extracted answer: 8\nAnswer format: Integer"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
}

# Captured from Configuration C: the router's DeepSeek moderation preamble returned as the whole
# completion, with no field a parser can read.
SAFETY_PREAMBLE = (
    "<ds_safety>[用户未成年]否\n"
    "[分类]其他\n"
    "[判定]模型回答仅客观提取遥感卫星星座的用途，不涉及政治或色情内容。\n"
    "[规则]无</ds_safety>Safe"
)


def preamble_body():
    return {
        "id": "preamble",
        "model": "configured-cheap-model",
        "choices": [
            {"message": {"content": SAFETY_PREAMBLE}, "finish_reason": "stop"},
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }


@pytest.fixture
def retry_hooks(monkeypatch):
    """Inject the retry wait and jitter, so assertions are deterministic and nothing sleeps."""
    waits: list[float] = []
    monkeypatch.setattr(retry, "sleep", waits.append)
    monkeypatch.setattr(retry, "jitter", lambda: 0.5)
    return waits


def scripted_extractor(monkeypatch, tmp_path, steps):
    """An extractor whose client plays ``steps``, then one valid reply; returns the request log."""
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")
    requests = []

    def handler(request):
        requests.append(request)
        step = steps.pop(0) if steps else None
        if isinstance(step, BaseException):
            raise step
        return step if step is not None else httpx.Response(200, json=SUCCESS_BODY)

    client = httpx.Client(transport=httpx.MockTransport(handler))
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
    return extractor, client, requests


def test_transport_failure_is_retried_and_each_attempt_is_a_usage_row(
    monkeypatch, tmp_path, retry_hooks
):
    extractor, client, requests = scripted_extractor(
        monkeypatch, tmp_path, [httpx.ConnectError("connection reset")]
    )
    with client:
        parsed = extractor.extract("Which value?", "The value is 8.")

    assert parsed.answer == "8"
    assert len(requests) == 2
    # The failed attempt keeps its own unknown-cost row, so a retry cannot hide a call.
    assert [record.stage for record in parsed.usage] == ["extraction", "extraction"]
    assert parsed.usage[0].cost_usd is None
    assert parsed.usage[0].input_tokens is None
    assert parsed.usage[0].call_id != parsed.usage[1].call_id
    assert retry_hooks == [1.5]


@pytest.mark.parametrize("status", [503, 429])
def test_transient_provider_status_is_retried(monkeypatch, tmp_path, retry_hooks, status):
    extractor, client, requests = scripted_extractor(
        monkeypatch, tmp_path, [httpx.Response(status)]
    )
    with client:
        parsed = extractor.extract("q", "8")

    assert parsed.answer == "8"
    assert len(requests) == 2
    assert len(parsed.usage) == 2
    assert retry_hooks == [1.5]


def test_client_error_is_fatal_with_one_attempt_and_no_wait(monkeypatch, tmp_path, retry_hooks):
    extractor, client, requests = scripted_extractor(monkeypatch, tmp_path, [httpx.Response(400)])
    with client, pytest.raises(StageError) as error:
        extractor.extract("q", "8")

    # A 400 repeats on a retry, so it fails immediately and is never delayed.
    assert len(requests) == 1
    assert len(error.value.usage) == 1
    assert retry_hooks == []
    assert str(error.value) == "Extraction provider request failed; usage is unknown"


def test_retry_is_capped_at_four_attempts(monkeypatch, tmp_path, retry_hooks):
    steps = [httpx.ConnectError("reset") for _ in range(4)]
    extractor, client, requests = scripted_extractor(monkeypatch, tmp_path, steps)
    with client, pytest.raises(StageError) as error:
        extractor.extract("q", "8")

    # The ceiling is four attempts in total: the scripted fifth call that would succeed never runs.
    assert len(requests) == 4
    assert len(error.value.usage) == 4
    assert {record.stage for record in error.value.usage} == {"extraction"}
    assert retry_hooks == [1.5, 6.0, 12.0]
    assert str(error.value) == "Extraction provider request failed; usage is unknown"


def test_first_attempt_success_never_waits(monkeypatch, tmp_path, retry_hooks):
    extractor, client, requests = scripted_extractor(monkeypatch, tmp_path, [])
    with client:
        parsed = extractor.extract("q", "8")

    assert parsed.answer == "8"
    assert len(requests) == 1
    assert len(parsed.usage) == 1
    assert retry_hooks == []


def test_router_safety_preamble_is_retried_and_the_retry_recovers(
    monkeypatch, tmp_path, retry_hooks
):
    extractor, client, requests = scripted_extractor(
        monkeypatch, tmp_path, [httpx.Response(200, json=preamble_body())]
    )
    with client:
        parsed = extractor.extract("Which value?", "The value is 8.")

    # The artefact is random per call, so one retry recovers the answer instead of losing it.
    assert parsed.answer == "8"
    assert len(requests) == 2
    assert [record.stage for record in parsed.usage] == ["extraction", "extraction"]
    assert parsed.usage[0].call_id != parsed.usage[1].call_id
    assert retry_hooks == [1.5]


def test_router_safety_preamble_on_every_attempt_is_terminal_with_per_attempt_usage(
    monkeypatch, tmp_path, retry_hooks
):
    steps = [httpx.Response(200, json=preamble_body()) for _ in range(4)]
    extractor, client, requests = scripted_extractor(monkeypatch, tmp_path, steps)
    with client, pytest.raises(StageError) as error:
        extractor.extract("Which value?", "The value is 8.")

    assert len(requests) == 4
    assert len(error.value.usage) == 4
    assert {record.stage for record in error.value.usage} == {"extraction"}
    assert len({record.call_id for record in error.value.usage}) == 4
    assert retry_hooks == [1.5, 6.0, 12.0]
    # The journal can tell this apart from an ordinary malformed reply, and never sees the text.
    assert "router safety preamble" in str(error.value)
    assert "ds_safety" not in str(error.value)


def test_ordinary_malformed_reply_is_terminal_on_the_first_attempt(
    monkeypatch, tmp_path, retry_hooks
):
    malformed = dict(SUCCESS_BODY, choices=[{"message": {"content": "The answer is 8"}}])
    extractor, client, requests = scripted_extractor(
        monkeypatch, tmp_path, [httpx.Response(200, json=malformed)]
    )
    with client, pytest.raises(StageError) as error:
        extractor.extract("q", "8")

    # Without a safety marker the reply is the model's own fault, so it costs exactly one call.
    assert len(requests) == 1
    assert len(error.value.usage) == 1
    assert retry_hooks == []
    assert error.value.retryable is False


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


def test_failed_extractor_request_records_unknown_cost(monkeypatch, tmp_path, retry_hooks):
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
        # A 503 is transient, so every attempt keeps its own unknown-cost row.
        assert len(error.value.usage) == 4
        assert {record.stage for record in error.value.usage} == {"extraction"}
        assert {record.cost_usd for record in error.value.usage} == {None}
        assert retry_hooks == [1.5, 6.0, 12.0]
        assert "synthetic-key" not in str(error.value)


def test_unparseable_message_carries_the_refusal_code_and_not_the_reply(monkeypatch, tmp_path):
    reply = "The answer is SENTINEL"
    error = extraction_failure(monkeypatch, tmp_path, unparseable_body(reply))

    assert "refusal=no_label" in str(error)
    assert "SENTINEL" not in str(error)


def test_glued_conflicting_reply_is_refused_without_echoing_it(monkeypatch, tmp_path):
    reply = (
        "Extracted answer: 8\nAnswer format: Integer\nThe total is SENTINEL. Extracted answer: 9"
    )
    error = extraction_failure(monkeypatch, tmp_path, unparseable_body(reply))

    assert "refusal=conflicting_answers" in str(error)
    assert "SENTINEL" not in str(error)
    assert "Extracted answer" not in str(error)


def test_unsupported_format_names_itself_only_from_the_format_vocabulary(monkeypatch, tmp_path):
    error = extraction_failure(
        monkeypatch, tmp_path, unparseable_body("Extracted answer: 8\nAnswer format: None")
    )
    assert "refusal=unsupported_format:None" in str(error)

    # A literal that is really prose is not echoed, and a recognized literal still parses.
    prose = extraction_failure(
        monkeypatch,
        tmp_path,
        unparseable_body("Extracted answer: 8\nAnswer format: String or Integer"),
    )
    assert str(prose).endswith("refusal=unsupported_format)")
    assert parse_extraction("Extracted answer: 8\nAnswer format: Integer").answer == "8"


def test_b_and_c_profiles_share_the_extractor_and_parse_a_glued_answer(monkeypatch, tmp_path):
    root = Path(__file__).parents[2]
    configs = [
        load_config(root / "eval/configs" / name)[0]
        for name in (
            "mmlongbench-doc-config-b.yaml",
            "mmlongbench-doc-config-b-full.yaml",
            "mmlongbench-doc-config-c.yaml",
            "mmlongbench-doc-config-c-full.yaml",
        )
    ]
    extractors = [config.extractor for config in configs]
    assert all(extractor is not None for extractor in extractors)
    assert all(extractor == extractors[0] for extractor in extractors)
    options = extractors[0].options
    monkeypatch.setenv(options["base_url_env"], "https://fixture.invalid/v1")
    monkeypatch.setenv(options["api_key_env"], "synthetic-key")
    reply = "The total is 8. Extracted answer: 8\nAnswer format: Integer"
    body = dict(SUCCESS_BODY, choices=[{"message": {"content": reply}}])
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    ) as client:
        parsed = OpenAICompatibleExtractor(options, tmp_path, client=client).extract("q", "8")

    assert parsed.answer == "8"
    assert parsed.answer_format == "Integer"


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
    ("finish_reason", "content", "truncated", "refusal"),
    [
        pytest.param("length", "", True, "no_label", id="truncated-empty"),
        pytest.param("max_tokens", "", True, "no_label", id="truncated-vendor-spelling"),
        pytest.param(
            "length", "Extracted answer: 10", True, "missing_format", id="truncated-partial"
        ),
        pytest.param(
            "stop", "Extracted answer: 10", False, "missing_format", id="formatting-partial"
        ),
        pytest.param(
            "stop", "The answer is eighty SENTINEL", False, "no_label", id="formatting-prose"
        ),
    ],
)
def test_unparseable_reply_distinguishes_truncation_from_formatting(
    monkeypatch, tmp_path, finish_reason, content, truncated, refusal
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
        f"content_chars={len(content)}, refusal={refusal})"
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
        "(finish_reason=unknown, reasoning_tokens=unknown, content_chars=7, refusal=no_label)"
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
        f"(finish_reason=stop, reasoning_tokens=0, content_chars={len(UNPARSEABLE_REPLY)}, "
        "refusal=missing_format)"
    )
    # Only the sanitized message and usage records can reach the journal, metrics or a report.
    journal_ready = json.dumps([record.model_dump() for record in error.usage], default=str)
    for surface in (str(error), journal_ready):
        assert UNPARSEABLE_REPLY not in surface
        assert "Extracted answer" not in surface


def extraction_usage(monkeypatch, tmp_path, usage):
    """One priced call reporting ``usage``; returns the record the run would journal."""
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")
    body = dict(SUCCESS_BODY, usage=usage)
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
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
        return extractor.extract("q", "8").usage[0]


def test_absent_cache_detail_with_reported_prompt_tokens_means_no_cache_hits(monkeypatch, tmp_path):
    usage = extraction_usage(
        monkeypatch, tmp_path, {"prompt_tokens": 1000, "completion_tokens": 400}
    )
    assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (1000, 0, 400)
    assert usage.cost_basis == "token_rates"


def test_reported_cache_hits_survive_the_usage_record(monkeypatch, tmp_path):
    usage = extraction_usage(
        monkeypatch,
        tmp_path,
        {
            "prompt_tokens": 1000,
            "completion_tokens": 400,
            "prompt_tokens_details": {"cached_tokens": 512},
        },
    )
    assert usage.cached_input_tokens == 512
    assert usage.cost_basis == "token_rates"


def test_usage_without_token_counts_stays_unknown_including_the_cost_basis(monkeypatch, tmp_path):
    usage = extraction_usage(monkeypatch, tmp_path, None)
    assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (
        None,
        None,
        None,
    )
    assert usage.status == "unknown"


def test_opencode_go_extractor_sends_truthful_stable_session_headers(
    monkeypatch, tmp_path, retry_hooks
):
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://opencode.ai/inference/go/openai/v1")
    monkeypatch.setenv("OPENCODE_API_KEY", "synthetic-key")
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=SUCCESS_BODY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "deepseek-v4.1-flash",
                "provider": "opencode-go",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "OPENCODE_API_KEY",
                "request_parameters": {"temperature": 0, "max_tokens": 2048},
            },
            tmp_path,
            client=client,
        )
        first = extractor.extract("Which value?", "The value is 8.")
        assert len(requests) == 2
        first_headers = requests[0].headers
        retry_headers = requests[1].headers
        assert first_headers["user-agent"] == "kanggraph-rag/0.1.0"
        session = first_headers["x-opencode-session"]
        assert session and retry_headers["x-opencode-session"] == session
        assert first.answer == "8"

        extractor.extract("Another question?", "The value is 9.")
        assert requests[2].headers["x-opencode-session"] != session
        assert requests[2].headers["user-agent"] == "kanggraph-rag/0.1.0"


def test_non_go_extractor_keeps_kiyara_headers_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("TEST_EXTRACTOR_KEY", "synthetic-key")
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=SUCCESS_BODY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "configured-cheap-model",
                "provider": "evaluation-extractor",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "TEST_EXTRACTOR_KEY",
            },
            tmp_path,
            client=client,
        )
        extractor.extract("q", "8")
    assert "x-opencode-session" not in requests[0].headers
    assert not requests[0].headers["user-agent"].startswith("kanggraph-rag/")


def test_opencode_go_extractor_does_not_report_subscription_allowance_as_cash(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("TEST_EXTRACTOR_URL", "https://opencode.ai/inference/go/openai/v1")
    monkeypatch.setenv("OPENCODE_API_KEY", "synthetic-key")
    body = {
        **SUCCESS_BODY,
        "model": "deepseek-v4.1-flash",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cost": 0,
            "opencode": {
                "billing_source": "go",
                "list_cost": 0.00001,
                "allowance": 0.00001,
            },
        },
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    ) as client:
        extractor = OpenAICompatibleExtractor(
            {
                "model": "deepseek-v4.1-flash",
                "provider": "opencode-go",
                "base_url_env": "TEST_EXTRACTOR_URL",
                "api_key_env": "OPENCODE_API_KEY",
                "request_parameters": {"temperature": 0, "max_tokens": 2048},
            },
            tmp_path,
            client=client,
        )
        parsed = extractor.extract("q", "8")
    usage = parsed.usage[0]
    assert usage.cost_usd is None
    assert usage.reported_cost == 0
    assert usage.status == "unknown"
