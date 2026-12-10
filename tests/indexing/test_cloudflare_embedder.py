"""Native Cloudflare Workers AI embeddings, exercised through a transport fake (no network)."""

import io
import json
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pytest

import kanggraph_rag.indexing.embedder as embedder_module
from kanggraph_rag.config import ConfigError, EmbeddingConfig, Pricing
from kanggraph_rag.indexing.embedder import CloudflareWorkersAIEmbedder, load_embedder
from kanggraph_rag.tracker import Tracker

ACCOUNT_ID = "0123456789abcdef0123456789abcdef"
MODEL = "@cf/google/embeddinggemma-2"
GENERIC_ERROR = "Cloudflare Workers AI embedding call failed"


def envelope(embeddings, *, model: str | None = MODEL, usage=None):
    """A native success body: ``result`` wraps the model output, as the Run API documents."""
    result = {
        "object": "list",
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in embeddings
        ],
    }
    if model is not None:
        result["model"] = model
    if usage is not None:
        result["usage"] = usage
    return {"result": result, "success": True, "errors": [], "messages": []}


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class FakeOpener:
    """Answers each urllib request with ``payload`` and records the requests made."""

    def __init__(self, payload):
        self._payload = payload
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        payload = self._payload(request) if callable(self._payload) else self._payload
        return FakeResponse(json.dumps(payload).encode())


class FakeHTTPErrorOpener:
    """Refuses every request with an HTTP error and the given raw body bytes."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self.body = body

    def open(self, request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url,
            self.status,
            "refused",
            # urllib accepts None headers; only a thrown-away body is kept.
            None,  # type: ignore[arg-type]
            io.BytesIO(self.body),
        )


class RawOpener:
    """Answers with exactly ``raw`` bytes, so a malformed success body can be exercised."""

    def __init__(self, raw: bytes) -> None:
        self.raw = raw

    def open(self, request, timeout=None):
        return FakeResponse(self.raw)


class ScriptedOpener:
    """Plays ``script`` one request at a time, then answers with the golden success envelope.

    A script entry is an int (refuse with that HTTP status), an exception instance (raise it) or a
    payload dict (answer with it), so a transient failure can be followed by a success.
    """

    def __init__(self, script: list[Any], payload: Any | None = None) -> None:
        self.script = list(script)
        self.payload = payload or envelope([(0, [3.0, 4.0]), (1, [0.0, 2.0])])
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        step = self.script.pop(0) if self.script else None
        if isinstance(step, int):
            raise urllib.error.HTTPError(
                request.full_url,
                step,
                "refused",
                # urllib accepts None headers; only a thrown-away body is kept.
                None,  # type: ignore[arg-type]
                io.BytesIO(b"<html>unavailable</html>"),
            )
        if isinstance(step, BaseException):
            raise step
        return FakeResponse(json.dumps(step if step is not None else self.payload).encode())


@pytest.fixture(autouse=True)
def retry_hooks(monkeypatch):
    """Inject the retry wait and jitter, so assertions are deterministic and nothing sleeps."""
    waits: list[float] = []
    monkeypatch.setattr(embedder_module, "_EMBED_SLEEP", waits.append)
    monkeypatch.setattr(embedder_module, "_EMBED_JITTER", lambda: 0.5)
    return waits


def make_config(**overrides):
    values = dict(
        provider="cloudflare",
        model=MODEL,
        batch_size=2,
        api_key_env="CLOUDFLARE_API_TOKEN",
    )
    return EmbeddingConfig(pricing=Pricing(input=0.0017), **{**values, **overrides})


@pytest.fixture
def cloudflare_env(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", ACCOUNT_ID)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")


def test_native_request_batching_order_and_tracker_fields(tmp_path, cloudflare_env, retry_hooks):
    def payload_for(request):
        texts = json.loads(request.data)["input"]
        items = [(index, [float(len(text)), 3.0, 4.0]) for index, text in enumerate(texts)]
        items.reverse()  # the provider may list embeddings in any order; index names the input
        return envelope(items, usage={"prompt_tokens": 11, "total_tokens": 11})

    opener = FakeOpener(payload_for)
    config = make_config()
    with Tracker.create(tmp_path / "runs", embedding_pricing=config.pricing) as tracker:
        vectors = CloudflareWorkersAIEmbedder(config, tracker, opener=opener).embed(
            ["a", "bb", "ccc", "dddd", "eeeee"]
        )

    assert [json.loads(request.data) for request, _ in opener.requests] == [
        {"input": ["a", "bb"]},
        {"input": ["ccc", "dddd"]},
        {"input": ["eeeee"]},
    ]
    for request, timeout in opener.requests:
        assert request.get_method() == "POST"
        assert request.full_url == (
            f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/{MODEL}"
        )
        assert request.get_header("Authorization") == "Bearer test-token"
        assert request.headers["Content-type"] == "application/json"
        assert timeout == 30

    assert vectors.dtype == np.float32
    assert vectors.shape == (5, 3)
    raw = np.stack([np.arange(1, 6), np.full(5, 3.0), np.full(5, 4.0)], axis=1)
    np.testing.assert_allclose(vectors, raw / np.linalg.norm(raw, axis=1, keepdims=True))

    events = [json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()]
    assert [(event["provider"], event["status"]) for event in events] == [("cloudflare", "ok")] * 3
    assert {event["attempt"] for event in events} == {1}
    # A first-attempt success never waits, in the pool or anywhere else.
    assert retry_hooks == []
    assert {event["model_requested"] for event in events} == {MODEL}
    assert {event["model_id"] for event in events} == {MODEL}
    assert {event["input_tokens"] for event in events} == {11}
    for event in events:
        assert event["cost_usd"] == pytest.approx(11 * 0.0017 / 1_000_000)


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": "11", "total_tokens": False}])
def test_missing_or_malformed_model_and_usage_are_logged_as_null(tmp_path, cloudflare_env, usage):
    opener = FakeOpener(envelope([(0, [3.0, 4.0]), (1, [0.0, 2.0])], model=None, usage=usage))
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs", embedding_pricing=config.pricing) as tracker:
        vectors = CloudflareWorkersAIEmbedder(config, tracker, opener=opener).embed(
            ["first", "second"]
        )

    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])
    event = json.loads(tracker.path.read_text(encoding="utf-8"))
    assert event["model_id"] is None
    assert event["input_tokens"] is None
    assert event["cost_usd"] is None
    assert event["usage_raw"] is None


BAD_PAYLOADS = {
    "provider_error": {
        "success": False,
        "errors": [{"message": "raw provider says no"}],
        "result": {},
    },
    "wrong_count": {"success": True, "result": envelope([(0, [987654.0, 2.0])])["result"]},
    "duplicate_index": envelope([(0, [1.0, 2.0]), (0, [3.0, 4.0])]),
    "array_embeddings": {"success": True, "result": {"object": "list", "data": [[1.0], [2.0]]}},
    "not_finite": envelope([(0, [1.0, float("nan")]), (1, [2.0, 3.0])]),
    "result_not_object": {"success": True, "result": "no"},
}


@pytest.mark.parametrize("payload", BAD_PAYLOADS.values(), ids=BAD_PAYLOADS.keys())
def test_malformed_or_failed_response_is_a_safe_error(tmp_path, cloudflare_env, payload):
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(config, tracker, opener=FakeOpener(payload))
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        logged = tracker.path.read_text(encoding="utf-8")

    assert str(excinfo.value).startswith(GENERIC_ERROR)
    event = json.loads(logged)
    assert event["status"] == "error"
    assert event["error"] == str(excinfo.value)
    assert "inputs=2, input_chars=11" in event["error"]
    for leaked in (
        ACCOUNT_ID,
        "test-token",
        "Bearer",
        "api.cloudflare.com",
        "987654",
        "raw provider says no",
        "Traceback",
    ):
        assert leaked not in logged


SECRETS = (ACCOUNT_ID, "test-token", "Bearer", "api.cloudflare.com")


def test_bad_request_status_code_and_type_are_recorded(tmp_path, cloudflare_env):
    body = json.dumps(
        {
            "success": False,
            "errors": [
                {"code": 5006, "type": "invalid_request_error", "message": "raw provider text"}
            ],
            "result": None,
        }
    ).encode()
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(
            config, tracker, opener=FakeHTTPErrorOpener(400, body)
        )
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        event = json.loads(tracker.path.read_text(encoding="utf-8"))

    message = str(excinfo.value)
    assert message.startswith(GENERIC_ERROR)
    assert "status=400" in message
    assert "code=5006" in message
    assert "type=invalid_request_error" in message
    assert "inputs=2, input_chars=11" in message
    assert (event["status"], event["error"]) == ("error", message)
    for leaked in (*SECRETS, "raw provider text", "first", "second"):
        assert leaked not in message


def test_server_error_status_is_recorded_without_a_json_body(tmp_path, cloudflare_env, retry_hooks):
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(
            config, tracker, opener=FakeHTTPErrorOpener(503, b"<html>upstream unavailable</html>")
        )
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    message = str(excinfo.value)
    assert message.startswith(GENERIC_ERROR)
    assert "status=503" in message
    assert "code=none" in message
    assert "type=http_error" in message
    assert "inputs=2, input_chars=11" in message
    # A 503 is transient: four attempts, each its own event, three spaced waits, same final message.
    assert [(event["attempt"], event["status"]) for event in events] == [
        (1, "error"),
        (2, "error"),
        (3, "error"),
        (4, "error"),
    ]
    assert {event["error"] for event in events} == {message}
    assert retry_hooks == [1.5, 6.0, 12.0]
    for leaked in (*SECRETS, "upstream unavailable", "first", "second"):
        assert leaked not in message


def test_rate_limit_status_and_code_are_recorded(tmp_path, cloudflare_env, retry_hooks):
    body = json.dumps(
        {"success": False, "errors": [{"code": 971, "message": "slow down"}], "result": None}
    ).encode()
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(
            config, tracker, opener=FakeHTTPErrorOpener(429, body)
        )
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    message = str(excinfo.value)
    assert message.startswith(GENERIC_ERROR)
    assert "status=429" in message
    assert "code=971" in message
    assert "type=provider_error" in message
    assert "inputs=2, input_chars=11" in message
    # A 429 asks for a slower pace, so it is retried on the same schedule as a 5xx.
    assert [(event["attempt"], event["status"]) for event in events] == [
        (1, "error"),
        (2, "error"),
        (3, "error"),
        (4, "error"),
    ]
    assert {event["error"] for event in events} == {message}
    assert retry_hooks == [1.5, 6.0, 12.0]
    for leaked in (*SECRETS, "slow down", "first", "second"):
        assert leaked not in message


TRANSIENT_STEPS = {
    "transport": OSError("connection reset"),
    "server_error": 503,
    "rate_limit": 429,
}


@pytest.mark.parametrize("step", TRANSIENT_STEPS.values(), ids=TRANSIENT_STEPS.keys())
def test_transient_failure_is_retried_once_and_still_succeeds(
    tmp_path, cloudflare_env, retry_hooks, step
):
    opener = ScriptedOpener([step])
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        vectors = CloudflareWorkersAIEmbedder(config, tracker, opener=opener).embed(
            ["first", "second"]
        )
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])
    assert len(opener.requests) == 2
    assert [(event["attempt"], event["status"]) for event in events] == [(1, "error"), (2, "ok")]
    assert events[0]["error"].startswith(GENERIC_ERROR)
    assert events[1]["error"] is None
    # Exactly one wait, the jittered 1-2 s window before the second attempt.
    assert retry_hooks == [1.5]


def test_client_error_is_fatal_with_one_attempt_and_no_wait(tmp_path, cloudflare_env, retry_hooks):
    opener = ScriptedOpener([400])
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(config, tracker, opener=opener)
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    # A 400 repeats on a retry, so it fails immediately and is never delayed.
    assert len(opener.requests) == 1
    assert [(event["attempt"], event["status"]) for event in events] == [(1, "error")]
    assert retry_hooks == []
    assert "status=400" in str(excinfo.value)
    assert str(excinfo.value).startswith(GENERIC_ERROR)


def test_retry_is_capped_at_four_attempts(tmp_path, cloudflare_env, retry_hooks):
    opener = ScriptedOpener(
        [OSError("reset"), OSError("reset"), OSError("reset"), OSError("reset"), None]
    )
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(config, tracker, opener=opener)
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    # The ceiling is four attempts in total: the fifth scripted call is never made.
    assert len(opener.requests) == 4
    assert [event["attempt"] for event in events] == [1, 2, 3, 4]
    assert retry_hooks == [1.5, 6.0, 12.0]
    message = str(excinfo.value)
    # The sanitized classification survives the retry chain unchanged in shape.
    assert message.startswith(GENERIC_ERROR)
    assert "status=none, code=none, type=transport, inputs=2, input_chars=11" in message
    assert {event["error"] for event in events} == {message}


def test_malformed_success_body_is_classified_without_leaking_it(tmp_path, cloudflare_env):
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(
            config, tracker, opener=RawOpener(b'{"success": true, "result": "truncated')
        )
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        event = json.loads(tracker.path.read_text(encoding="utf-8"))

    message = str(excinfo.value)
    assert message.startswith(GENERIC_ERROR)
    assert "status=200" in message
    assert "code=none" in message
    assert "type=invalid_response" in message
    assert "inputs=2, input_chars=11" in message
    assert event["error"] == message
    for leaked in (*SECRETS, "truncated", "first", "second"):
        assert leaked not in message


@pytest.mark.parametrize("vector", [["1.0", 2.0], [True, 2.0]], ids=["numeric_string", "boolean"])
def test_non_json_numbers_are_rejected_before_coercion(tmp_path, cloudflare_env, vector):
    opener = FakeOpener(envelope([(0, vector), (1, [3.0, 4.0])]))
    config = make_config(batch_size=2)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(config, tracker, opener=opener)
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        event = json.loads(tracker.path.read_text(encoding="utf-8"))

    assert str(excinfo.value).startswith(GENERIC_ERROR)
    assert event["status"] == "error"
    assert event["error"] == str(excinfo.value)
    assert "type=invalid_response" in event["error"]


def test_a_later_batch_changing_vector_width_fails_in_that_request(tmp_path, cloudflare_env):
    calls = []

    def payload_for(request):
        calls.append(request)
        texts = json.loads(request.data)["input"]
        width = 2 if len(calls) == 1 else 3
        return envelope([(index, [1.0] * width) for index, _ in enumerate(texts)])

    opener = FakeOpener(payload_for)
    config = make_config(batch_size=1)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(config, tracker, opener=opener)
        with pytest.raises(RuntimeError) as excinfo:
            embedder.embed(["first", "second"])
        events = [
            json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()
        ]

    assert str(excinfo.value).startswith(GENERIC_ERROR)
    assert [event["status"] for event in events] == ["ok", "error"]
    assert events[-1]["error"] == str(excinfo.value)
    assert "type=invalid_response" in events[-1]["error"]
    assert len(opener.requests) == len(events) == 2


@pytest.mark.parametrize(
    ("env", "model"),
    [
        ({}, MODEL),
        ({"CLOUDFLARE_ACCOUNT_ID": "abc"}, MODEL),
        ({"CLOUDFLARE_ACCOUNT_ID": "0" * 31 + "/"}, MODEL),
        ({"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID}, "@cf/../embeddinggemma-2"),
        ({"CLOUDFLARE_ACCOUNT_ID": ACCOUNT_ID}, "BAAI/bge-m3"),
    ],
)
def test_invalid_account_or_model_is_rejected(tmp_path, monkeypatch, env, model):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")

    with Tracker.create(tmp_path / "runs") as tracker:
        with pytest.raises(ConfigError):
            CloudflareWorkersAIEmbedder(make_config(model=model), tracker)


def test_loader_selects_the_native_cloudflare_embedder(tmp_path, cloudflare_env, monkeypatch):
    opener = FakeOpener(envelope([(0, [3.0, 4.0])], usage={"prompt_tokens": 5}))
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args, **kwargs: opener)
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = load_embedder(make_config(batch_size=1), tracker)
        vectors = embedder.embed(["hello"])

    assert isinstance(embedder, CloudflareWorkersAIEmbedder)
    np.testing.assert_allclose(vectors, [[0.6, 0.8]])
    assert len(opener.requests) == 1


def test_text_only_input_and_empty_batch(cloudflare_env, tmp_path):
    opener = FakeOpener(envelope([]))
    with Tracker.create(tmp_path / "runs") as tracker:
        embedder = CloudflareWorkersAIEmbedder(make_config(), tracker, opener=opener)
        assert embedder.embed([]).shape == (0, 0)
        bad_texts: Any = [b"bytes"]
        with pytest.raises(TypeError):
            embedder.embed(bad_texts)
        bad_items: Any = [{"text": "chunk"}]
        with pytest.raises(TypeError):
            embedder.embed(bad_items)

    assert opener.requests == []
