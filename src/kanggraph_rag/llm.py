"""LLM client for any OpenAI-compatible endpoint. Every call goes through the tracker."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from . import __version__
from .config import LLMConfig
from .retry import RetryableError
from .tracker import Tracker

OPENCODE_GO_PROVIDER = "opencode-go"
USER_AGENT = f"kanggraph-rag/{__version__}"
SESSION_HEADER = "x-opencode-session"


def provider_headers(
    provider: str, session_id: str, question_id: str | None = None
) -> dict[str, str]:
    """Identify KangGraph truthfully to OpenCode Go, with one stable session per conversation."""
    if provider != OPENCODE_GO_PROVIDER:
        return {}
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("opencode-go requires a non-empty session identifier")
    conversation = (
        uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{question_id}").hex
        if question_id is not None
        else session_id
    )
    return {"User-Agent": USER_AGENT, SESSION_HEADER: conversation}


class LLMRequestError(RetryableError):
    """A failed provider request; a transient failure is worth another attempt, a bad one is not."""


def _retryable_failure(exc: BaseException) -> bool:
    """Whether the provider failure is transient enough for another attempt.

    A timeout or a dropped connection never reached the model, a 5xx means the provider was
    transiently unable to serve, and a 429 is the provider asking for a slower pace; all three can
    clear on their own. Every other status is the request's own fault (bad parameters, auth, an
    unknown model), so retrying would only repeat it.
    """
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    return isinstance(exc, APIStatusError) and (
        exc.status_code == 429 or 500 <= exc.status_code < 600
    )


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model_id: str | None  # from the API response, not from config
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None


@dataclass(frozen=True)
class LLMStreamDelta:
    """One provider token as it arrives from a streaming chat completion."""

    text: str


@dataclass(frozen=True)
class LLMStreamDone:
    """The provider stream's terminal metadata with the complete assistant text."""

    response: LLMResponse


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        question_id: str | None = None,
        attempt: int = 1,
    ) -> LLMResponse: ...

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        question_id: str | None = None,
        attempt: int = 1,
    ) -> Iterator[LLMStreamDelta | LLMStreamDone]: ...


class OpenAICompatibleClient:
    def __init__(
        self,
        config: LLMConfig,
        tracker: Tracker,
        *,
        sdk_client: Any | None = None,
        session_id: str | None = None,
    ) -> None:
        self._config = config
        self._tracker = tracker
        self.session_id = session_id or uuid.uuid4().hex
        self._default_headers = provider_headers(config.provider, self.session_id)
        if sdk_client is not None:
            self._sdk = sdk_client
        else:
            sdk_options: dict[str, Any] = {
                "base_url": config.base_url,
                "api_key": config.api_key(),
                "timeout": config.timeout_s,
                # One logical call is one HTTP attempt: a stage counts one paid call, so
                # implicit SDK retries must not multiply spend or hide inside one latency.
                "max_retries": 0,
            }
            if self._default_headers:
                sdk_options["default_headers"] = self._default_headers
            self._sdk = OpenAI(**sdk_options)

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        *,
        stream: bool = False,
        question_id: str | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_output_tokens,
        }
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
        if self._config.extra_body:
            kwargs["extra_body"] = self._config.extra_body
        headers = provider_headers(self._config.provider, self.session_id, question_id)
        if headers:
            kwargs["extra_headers"] = headers
        return kwargs

    def _provider_error(
        self,
        exc: Exception,
        *,
        purpose: str,
        question_id: str | None,
        attempt: int,
        start: float,
        model_id: str | None = None,
        usage_raw: dict[str, Any] | None = None,
        reasoning_chars: int = 0,
    ) -> LLMRequestError:
        status_code = getattr(exc, "status_code", None)
        self._tracker.llm_call(
            purpose=purpose,
            model_requested=self._config.model,
            model_id=model_id,
            usage_raw=usage_raw,
            latency_s=time.perf_counter() - start,
            question_id=question_id,
            reasoning_chars=reasoning_chars,
            attempt=attempt,
            status="error",
            # Class plus numeric status, so the journal names which failure triggered a retry.
            error=(
                f"{type(exc).__name__}:{status_code}"
                if isinstance(status_code, int)
                else type(exc).__name__
            ),
        )
        return LLMRequestError(
            "Answer provider request failed",
            retryable=_retryable_failure(exc),
            status_code=(
                status_code if type(status_code) is int and 100 <= status_code <= 599 else None
            ),
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        question_id: str | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        kwargs = self._request_kwargs(messages, question_id=question_id)
        start = time.perf_counter()
        try:
            response = self._sdk.chat.completions.create(**kwargs)
            if not response.choices:
                raise RuntimeError("The provider returned no choices")
        except Exception as exc:
            raise self._provider_error(
                exc,
                purpose=purpose,
                question_id=question_id,
                attempt=attempt,
                start=start,
            ) from None

        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason
        extra = getattr(message, "model_extra", None) or {}
        reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
        usage = response.usage.model_dump() if response.usage is not None else {}
        self._tracker.llm_call(
            purpose=purpose,
            model_requested=self._config.model,
            model_id=response.model,
            usage_raw=usage,
            latency_s=time.perf_counter() - start,
            question_id=question_id,
            reasoning_chars=len(reasoning),
            attempt=attempt,
        )
        return LLMResponse(
            text=message.content or "",
            model_id=response.model,
            usage=usage,
            finish_reason=finish_reason,
        )

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        question_id: str | None = None,
        attempt: int = 1,
    ) -> Iterator[LLMStreamDelta | LLMStreamDone]:
        """Yield each provider delta as it arrives, then one final response with metadata."""
        kwargs = self._request_kwargs(messages, stream=True, question_id=question_id)
        start = time.perf_counter()
        model_id: str | None = None
        usage_raw: dict[str, Any] | None = None
        finish_reason: str | None = None
        reasoning_chars = 0
        parts: list[str] = []
        saw_choice = False
        try:
            response = self._sdk.chat.completions.create(**kwargs)
            for chunk in response:
                chunk_model = getattr(chunk, "model", None)
                if model_id is None and isinstance(chunk_model, str) and chunk_model:
                    model_id = chunk_model
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    if hasattr(chunk_usage, "model_dump"):
                        usage_raw = chunk_usage.model_dump()
                    elif isinstance(chunk_usage, dict):
                        usage_raw = chunk_usage
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                saw_choice = True
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    extra = getattr(delta, "model_extra", None) or {}
                    if isinstance(extra, dict):
                        reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
                        if isinstance(reasoning, str):
                            reasoning_chars += len(reasoning)
                    content = getattr(delta, "content", None)
                    if isinstance(content, str) and content:
                        parts.append(content)
                        yield LLMStreamDelta(content)
                choice_finish = getattr(choice, "finish_reason", None)
                if isinstance(choice_finish, str) and choice_finish:
                    finish_reason = choice_finish
            if not saw_choice:
                raise RuntimeError("The provider returned no choices")
        except Exception as exc:
            raise self._provider_error(
                exc,
                purpose=purpose,
                question_id=question_id,
                attempt=attempt,
                start=start,
                model_id=model_id,
                usage_raw=usage_raw,
                reasoning_chars=reasoning_chars,
            ) from None

        usage = usage_raw or {}
        self._tracker.llm_call(
            purpose=purpose,
            model_requested=self._config.model,
            model_id=model_id,
            usage_raw=usage_raw,
            latency_s=time.perf_counter() - start,
            question_id=question_id,
            reasoning_chars=reasoning_chars,
            attempt=attempt,
        )
        yield LLMStreamDone(
            LLMResponse(
                text="".join(parts),
                model_id=model_id,
                usage=usage,
                finish_reason=finish_reason,
            )
        )
