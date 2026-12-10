"""LLM client for any OpenAI-compatible endpoint. Every call goes through the tracker."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import APIConnectionError, APITimeoutError, OpenAI

from .config import LLMConfig
from .tracker import Tracker


class LLMRequestError(RuntimeError):
    """A failed provider request; only a stall or a dropped connection is worth one more try."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model_id: str | None  # from the API response, not from config
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        question_id: str | None = None,
        attempt: int = 1,
    ) -> LLMResponse: ...


class OpenAICompatibleClient:
    def __init__(
        self, config: LLMConfig, tracker: Tracker, *, sdk_client: Any | None = None
    ) -> None:
        self._config = config
        self._tracker = tracker
        self._sdk = sdk_client or OpenAI(
            base_url=config.base_url,
            api_key=config.api_key(),
            timeout=config.timeout_s,
            # One logical call is one HTTP attempt: a stage counts one paid call, so implicit SDK
            # retries must not multiply spend or hide inside a single latency.
            max_retries=0,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        question_id: str | None = None,
        attempt: int = 1,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_output_tokens,
        }
        if self._config.extra_body:
            kwargs["extra_body"] = self._config.extra_body

        start = time.perf_counter()
        try:
            response = self._sdk.chat.completions.create(**kwargs)
            if not response.choices:
                raise RuntimeError("The provider returned no choices")
        except Exception as exc:
            self._tracker.llm_call(
                purpose=purpose,
                model_requested=self._config.model,
                model_id=None,
                usage_raw=None,
                latency_s=time.perf_counter() - start,
                question_id=question_id,
                attempt=attempt,
                status="error",
                error=type(exc).__name__,
            )
            raise LLMRequestError(
                "Answer provider request failed",
                retryable=isinstance(exc, (APITimeoutError, APIConnectionError)),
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
