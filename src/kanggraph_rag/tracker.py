"""Run tracker: one JSONL file per run, one line per stage or LLM call.

The eval harness reads these files for cost, latency and token counts, so every
line carries ``run_id`` and an optional ``question_id``. Fields a provider does not report
are logged as ``null``, never guessed.

Thread-safe: every event goes through :meth:`Tracker.log`, which serialises the write behind a lock,
so threads calling it concurrently (a caption pool) never interleave or corrupt a line.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Pricing

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    reasoning_tokens: int | None


def parse_usage(raw: dict[str, Any] | None) -> Usage:
    raw = raw or {}
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    cached = raw.get("prompt_cache_hit_tokens")  # DeepSeek-style
    if cached is None:
        cached = prompt_details.get("cached_tokens")  # OpenAI-style
    return Usage(
        input_tokens=raw.get("prompt_tokens"),
        output_tokens=raw.get("completion_tokens"),
        cached_tokens=cached,
        reasoning_tokens=completion_details.get("reasoning_tokens"),
    )


def compute_cost(pricing: Pricing | None, usage: Usage) -> float | None:
    """USD cost of one call, or ``None`` when prices or token counts are unknown."""
    if pricing is None or pricing.input is None or pricing.output is None:
        return None
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    cached = min(usage.cached_tokens or 0, usage.input_tokens)
    cached_price = pricing.cached_input if pricing.cached_input is not None else pricing.input
    total = (
        (usage.input_tokens - cached) * pricing.input
        + cached * cached_price
        + usage.output_tokens * pricing.output
    )
    return total / 1_000_000


def reported_cost(raw: dict[str, Any] | None) -> float | None:
    """The ``cost`` some routers add to ``usage``, verbatim. Its unit is the provider's."""
    value = (raw or {}).get("cost")
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _max_rss_mb() -> float | None:
    if resource is None:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # KiB on Linux


class Tracker:
    def __init__(
        self,
        path: str | Path,
        run_id: str,
        pricing: Pricing | None = None,
        embedding_pricing: Pricing | None = None,
        correlation: Mapping[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.pricing = pricing
        self.embedding_pricing = embedding_pricing
        self.correlation = dict(correlation or {})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    @classmethod
    def create(
        cls,
        runs_dir: str | Path,
        pricing: Pricing | None = None,
        label: str | None = None,
        embedding_pricing: Pricing | None = None,
        correlation: Mapping[str, Any] | None = None,
    ) -> Tracker:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{secrets.token_hex(3)}"
        name = f"{run_id}-{re.sub(r'[^A-Za-z0-9._-]+', '-', label)}" if label else run_id
        return cls(
            Path(runs_dir) / f"{name}.jsonl",
            run_id,
            pricing,
            embedding_pricing=embedding_pricing,
            correlation=correlation,
        )

    def log(self, event_type: str, **fields: Any) -> dict[str, Any]:
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            **self.correlation,
            "type": event_type,
            **fields,
        }
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()
        return event

    @contextmanager
    def stage(
        self, name: str, *, question_id: str | None = None, **meta: Any
    ) -> Iterator[dict[str, Any]]:
        """Time one pipeline stage (parse, embed, ...). Errors are logged, then re-raised.

        Yields the meta dict, so the body can add facts only known afterwards (page counts, ...).
        """
        start = time.perf_counter()
        status, error = "ok", None
        try:
            yield meta
        except BaseException as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.log(
                "stage",
                name=name,
                question_id=question_id,
                status=status,
                error=error,
                latency_s=round(time.perf_counter() - start, 4),
                max_rss_mb=_max_rss_mb(),
                meta=meta,
            )

    def embedding_call(
        self,
        *,
        provider: str,
        model_requested: str,
        model_id: str | None,
        usage_raw: dict[str, Any] | None,
        latency_s: float,
        attempt: int = 1,
        status: str = "ok",
        error: str | None = None,
    ) -> dict[str, Any]:
        usage = parse_usage(usage_raw)
        cost_usd = None
        if (
            self.embedding_pricing is not None
            and self.embedding_pricing.input is not None
            and usage.input_tokens is not None
        ):
            cached = min(usage.cached_tokens or 0, usage.input_tokens)
            cached_price = (
                self.embedding_pricing.cached_input
                if self.embedding_pricing.cached_input is not None
                else self.embedding_pricing.input
            )
            cost_usd = (
                (usage.input_tokens - cached) * self.embedding_pricing.input + cached * cached_price
            ) / 1_000_000
        return self.log(
            "embedding_call",
            provider=provider,
            attempt=attempt,
            status=status,
            error=error,
            model_requested=model_requested,
            model_id=model_id,
            latency_s=round(latency_s, 4),
            input_tokens=usage.input_tokens,
            cached_tokens=usage.cached_tokens,
            cost_usd=cost_usd,
            reported_cost=reported_cost(usage_raw),
            usage_raw=usage_raw,
        )

    def llm_call(
        self,
        *,
        purpose: str,
        model_requested: str,
        model_id: str | None,
        usage_raw: dict[str, Any] | None,
        latency_s: float,
        question_id: str | None = None,
        reasoning_chars: int = 0,
        attempt: int = 1,
        status: str = "ok",
        error: str | None = None,
    ) -> dict[str, Any]:
        usage = parse_usage(usage_raw)
        return self.log(
            "llm_call",
            purpose=purpose,
            question_id=question_id,
            attempt=attempt,
            status=status,
            error=error,
            model_requested=model_requested,
            model_id=model_id,
            latency_s=round(latency_s, 4),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            reasoning_chars=reasoning_chars,
            cost_usd=compute_cost(self.pricing, usage),
            reported_cost=reported_cost(usage_raw),
            usage_raw=usage_raw,
        )

    def close(self) -> None:
        with self._lock:
            self._file.close()

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
